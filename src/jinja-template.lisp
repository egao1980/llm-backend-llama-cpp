(in-package #:llm-backend-llama-cpp)

;;; Jinja chat templates (egao1980/llama-cpp#16, step 2).
;;;
;;; A GGUF carries its model's own Jinja chat template (tokenizer.chat_template,
;;; read by LLAMA-CPP:MODEL-CHAT-TEMPLATE). It is rendered here with
;;; template-backend-jinja's :hf-chat environment, which renders byte for byte
;;; as transformers' apply_chat_template. The context is what transformers
;;; passes:
;;;
;;;   messages               CHAT-TEMPLATE-MESSAGES of the turns (below)
;;;   tools                  CHAT-TEMPLATE-TOOLS, or None without tools
;;;   add_generation_prompt  true / false
;;;   bos_token, eos_token   the vocabulary's (LLAMA-CPP:MODEL-BOS-TOKEN /
;;;                          MODEL-EOS-TOKEN), when it has them
;;;   anything else          llama-cpp-settings :chat-template-kwargs
;;;                          (enable_thinking, ...), as llama-server's
;;;                          chat_template_kwargs
;;;
;;; llm-protocol turns → transformers messages (dicts, in this key order):
;;;
;;;   :system / :user  {role, content}        content = the turn's text
;;;   :assistant       {role, content[, reasoning_content][, tool_calls]}
;;;                    content "" when the turn only calls tools (transformers'
;;;                    docs and the corpus do the same); reasoning_content is
;;;                    the thinking text (Qwen3, DeepSeek-R1 read it);
;;;                    tool_calls #({id, type "function",
;;;                                  function {name, arguments}}) with the
;;;                    arguments decoded to a dict (transformers' convention,
;;;                    templates `tojson` them), kept as the string when they
;;;                    are not a JSON object
;;;   :tool            one {role "tool", tool_call_id, name, content} per tool
;;;                    result; NAME falls back to the name of the earlier tool
;;;                    call with the same id
;;;
;;; Tools become transformers' JSON-schema form,
;;;   {type "function", function {name, description, parameters}}.
;;;
;;; Templates come from model files, so they are untrusted: rendered under
;;; template-protocol's :untrusted profile (template-backend-jinja's
;;; environments always are) with template-backend-jinja's *DEFAULT-LIMITS*;
;;; *CHAT-TEMPLATE-LIMITS* (default NIL) overrides them key by key per render.
;;;
;;; As llama.cpp does, a BOS that the template writes first is dropped when the
;;; tokenizer adds one itself (COMPLETE tokenizes with add_special = true), and
;;; likewise an EOS at the end.

(defvar *chat-template-limits* nil
  "NIL (template-backend-jinja's *DEFAULT-LIMITS* apply) or a template-protocol
limits plist whose keys replace those defaults key by key for each chat
template render, e.g. (:output-size 4000000). A render that crosses a limit
signals LLAMA-CPP-TEMPLATE-ERROR.")

(defun %dict (&rest kvs)
  "An EQUAL hash table of KVS in order (the template data model; insertion
order is what tojson writes)."
  (let ((h (make-hash-table :test 'equal)))
    (loop for (k v) on kvs by #'cddr
          do (setf (gethash k h) v))
    h))

(defun %json-data (value)
  "VALUE (a JSON value in json-protocol's Lisp mapping, or an alist / hash
table that encodes to one) as template data: hash tables, vectors, T / NIL,
:NULL."
  (stack-json:decode (stack-json:encode value)))

(defun %tool-arguments (arguments)
  (let ((obj (and (stringp arguments)
                  (handler-case (stack-json:decode arguments)
                    (stack-json:json-parse-error () nil)))))
    (cond
      ((hash-table-p obj) obj)
      ((null arguments) (%dict))
      ((stringp arguments) arguments)
      (t (%json-data arguments)))))

(defun %tool-call-dict (part)
  (%dict "id" (or (llm-tool-call-part-id part) :null)
         "type" "function"
         "function" (%dict "name" (llm-tool-call-part-name part)
                           "arguments" (%tool-arguments
                                        (llm-tool-call-part-arguments part)))))

(defun %thinking-text (turn)
  (let ((texts (loop for p in (llm-turn-parts turn)
                     when (and (llm-thinking-part-p p)
                               (plusp (length (llm-thinking-part-text p))))
                       collect (llm-thinking-part-text p))))
    (and texts (format nil "~{~a~}" texts))))

(defun %assistant-message (turn)
  (let ((calls (remove-if-not #'llm-tool-call-part-p (llm-turn-parts turn)))
        (thinking (%thinking-text turn))
        (m (%dict "role" "assistant" "content" (or (turn-text turn) ""))))
    (when thinking
      (setf (gethash "reasoning_content" m) thinking))
    (when calls
      (setf (gethash "tool_calls" m) (map 'vector #'%tool-call-dict calls)))
    m))

(defun %tool-messages (turn call-names)
  (loop for p in (llm-turn-parts turn)
        when (llm-tool-result-part-p p)
          collect (let* ((id (llm-tool-result-part-id p))
                         (name (or (llm-tool-result-part-name p)
                                   (and id (gethash id call-names)))))
                    (let ((m (%dict "role" "tool" "tool_call_id" (or id :null))))
                      (when name
                        (setf (gethash "name" m) name))
                      (setf (gethash "content" m)
                            (let ((c (llm-tool-result-part-content p)))
                              (if (stringp c) c (%str c))))
                      m))))

(defun chat-template-messages (turns)
  "TURNS (anything COERCE-TURNS takes) as the messages vector a chat template
reads (transformers' format; mapping in this file's header)."
  (let ((call-names (make-hash-table :test 'equal))
        (out '()))
    (dolist (turn (coerce-turns turns))
      (ecase (llm-turn-role turn)
        ((:system :user)
         (push (%dict "role" (string-downcase (symbol-name (llm-turn-role turn)))
                      "content" (or (turn-text turn) ""))
               out))
        (:assistant
         (dolist (p (llm-turn-parts turn))
           (when (and (llm-tool-call-part-p p) (llm-tool-call-part-id p))
             (setf (gethash (llm-tool-call-part-id p) call-names)
                   (llm-tool-call-part-name p))))
         (push (%assistant-message turn) out))
        (:tool
         (dolist (m (%tool-messages turn call-names))
           (push m out)))))
    (coerce (nreverse out) 'vector)))

(defun chat-template-tools (tools)
  "TOOLS (LLM-TOOLs or tool plists) in transformers' JSON-schema form, a
vector, or :NULL (Python None) when there are none."
  (if (null tools)
      :null
      (map 'vector
           (lambda (tool)
             (let* ((tool (%as-llm-tool tool))
                    (fn (%dict "name" (llm-tool-name tool))))
               (when (llm-tool-description tool)
                 (setf (gethash "description" fn) (llm-tool-description tool)))
               (setf (gethash "parameters" fn)
                     (if (llm-tool-parameters tool)
                         (%json-data (llm-tool-parameters tool))
                         (%dict "type" "object" "properties" (%dict))))
               (%dict "type" "function" "function" fn)))
           tools)))

(defun %kwarg-name (key)
  (if (symbolp key)
      (substitute #\_ #\- (string-downcase (symbol-name key)))
      (string key)))

(defun %template-kwargs (kwargs)
  "KWARGS (a hash table, plist or alist; keyword keys become snake_case) as a
hash table of template variables."
  (let ((h (make-hash-table :test 'equal)))
    (flet ((put (k v) (setf (gethash (%kwarg-name k) h) v)))
      (cond
        ((null kwargs))
        ((hash-table-p kwargs) (maphash #'put kwargs))
        ((and (consp kwargs) (consp (first kwargs)))
         (dolist (cell kwargs) (put (car cell) (cdr cell))))
        ((consp kwargs)
         (loop for (k v) on kwargs by #'cddr do (put k v)))
        (t (error 'llm-error
                  :message (format nil "chat-template-kwargs must be a hash table, plist or alist, got ~s"
                                   kwargs)))))
    h))

(defun make-chat-template-environment ()
  "A template-backend-jinja :hf-chat environment (untrusted, with the
backend's default limits). It caches compiled templates; a backend keeps one.
*CHAT-TEMPLATE-LIMITS* applies per render, so it need not be bound here."
  (template-backend-jinja:make-hf-chat-environment))

(defun %strip-special (text bos eos strip-bos strip-eos)
  (let ((start (if (and strip-bos bos (plusp (length bos))
                        (>= (length text) (length bos))
                        (string= bos text :end2 (length bos)))
                   (length bos)
                   0))
        (end (if (and strip-eos eos (plusp (length eos))
                      (>= (length text) (length eos))
                      (string= eos text :start2 (- (length text) (length eos))))
                 (- (length text) (length eos))
                 (length text))))
    (if (and (zerop start) (= end (length text)))
        text
        (subseq text start (max start end)))))

(defun render-jinja-chat-template (template turns &key tools (add-generation-prompt t)
                                                    bos-token eos-token
                                                    strip-bos strip-eos
                                                    kwargs env
                                                    (limits *chat-template-limits*))
  "Render TEMPLATE (Jinja source, a Hugging Face chat template) over TURNS as
transformers does (file header). TOOLS: LLM-TOOLs; BOS-TOKEN / EOS-TOKEN:
strings or NIL; KWARGS: more template variables (hash table or plist).
STRIP-BOS / STRIP-EOS drop a leading BOS-TOKEN / trailing EOS-TOKEN, for a
tokenizer that adds them itself. ENV: from MAKE-CHAT-TEMPLATE-ENVIRONMENT
(default: a new one). LIMITS (default *CHAT-TEMPLATE-LIMITS*): NIL for the
environment's limits, or a plist replacing them key by key for this render.
A template error (syntax, render, raise_exception, limit) signals
LLAMA-CPP-TEMPLATE-ERROR with the template-protocol condition as its cause
and restarts USE-HEURISTIC-TEMPLATE (the caller's fallback, when it set one
up) and USE-VALUE."
  (let ((extra (%template-kwargs kwargs)))
    (when bos-token
      (unless (nth-value 1 (gethash "bos_token" extra))
        (setf (gethash "bos_token" extra) bos-token)))
    (when eos-token
      (unless (nth-value 1 (gethash "eos_token" extra))
        (setf (gethash "eos_token" extra) eos-token)))
    (%strip-special
     (with-template-errors
       (apply #'template-backend-jinja:render-chat-template
              template (chat-template-messages turns)
              :tools (chat-template-tools tools)
              :add-generation-prompt add-generation-prompt
              :extra extra
              :env (or env (make-chat-template-environment))
              (and limits (list :limits limits))))
     bos-token eos-token strip-bos strip-eos)))
