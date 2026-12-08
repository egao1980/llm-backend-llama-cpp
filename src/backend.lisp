(in-package #:llm-backend-llama-cpp)

(defvar *complete-fn* #'llama-cpp:complete
  "Injected for tests. (lambda (engine prompt &key max-tokens temperature
    grammar grammar-root on-token) → (values text prompt-tokens completion-tokens)).
   ON-TOKEN is (lambda (piece)); non-NIL return stops.")

(defvar *embed-fn* #'llama-cpp:embed
  "Injected for tests. (lambda (engine texts) → (values vectors dim prompt-tokens)).")

(defun %env (name)
  (let ((v (uiop:getenv name)))
    (and v (plusp (length v)) v)))

(defclass llama-cpp-backend (llm-backend)
  ((model-path :initarg :model-path :accessor llama-cpp-model-path :initform nil)
   (n-ctx :initarg :n-ctx :accessor llama-cpp-n-ctx :initform 2048)
   (engine :initarg :engine :accessor llama-cpp-engine :initform nil)
   (chat-template :initarg :chat-template :accessor llama-cpp-chat-template
                  :initform :auto)
   (lock :initform (bt:make-recursive-lock "llama-cpp-backend") :reader %backend-lock
         :documentation "One call at a time on the engine (a llama_context is
not thread safe): loading, generating, embedding and closing hold it.")
   (template-env :initform nil :accessor %template-env
                 :documentation "MAKE-CHAT-TEMPLATE-ENVIRONMENT, made on first use;
it caches the compiled chat template.")))

(defun make-llama-cpp-backend (&key model-path n-ctx engine (chat-template :auto))
  (make-instance 'llama-cpp-backend
                 :model-path (or model-path (%env "LLAMA_MODEL_PATH")
                                 (%env "LLAMA_CPP_MODEL"))
                 :n-ctx (or n-ctx 2048)
                 :engine engine
                 :chat-template chat-template))

(defun use-llama-cpp-backend (&rest args &key &allow-other-keys)
  (setf *llm-backend* (apply #'make-llama-cpp-backend args)))

(defmacro %with-engine-lock ((backend) &body body)
  `(bt:with-recursive-lock-held ((%backend-lock ,backend)) ,@body))

(defun close-llama-cpp-backend (backend)
  (%with-engine-lock (backend)
   (when (and (llama-cpp-engine backend)
             (llama-cpp:llama-engine-p (llama-cpp-engine backend)))
    (llama-cpp:free-engine (llama-cpp-engine backend))
    (setf (llama-cpp-engine backend) nil)))
  backend)

(defun ensure-llama-cpp-engine (backend)
  "BACKEND's engine, loaded on first use. A failed load signals a
LLAMA-CPP-MISSING-BACKEND (conditions.lisp)."
  (%with-engine-lock (backend)
   (or (llama-cpp-engine backend)
      (with-llama-cpp-errors
        (setf (llama-cpp-engine backend)
              (llama-cpp:load-engine :model-path (llama-cpp-model-path backend)
                                     :n-ctx (llama-cpp-n-ctx backend)))))))

(defmethod backend-model ((backend llama-cpp-backend))
  (or (llama-cpp-model-path backend)
      (and (llama-cpp-engine backend)
           (llama-cpp:llama-engine-p (llama-cpp-engine backend))
           (llama-cpp:engine-model-path (llama-cpp-engine backend)))))

(defmethod backend-supports-p ((backend llama-cpp-backend) (feature (eql :embeddings)))
  t)

(defmethod backend-supports-p ((backend llama-cpp-backend) (feature (eql :stream)))
  t)

(defmethod backend-supports-p ((backend llama-cpp-backend) (feature (eql :tools)))
  t)

(defmethod backend-supports-p ((backend llama-cpp-backend) (feature (eql :responses)))
  nil)

(defmethod backend-supports-p ((backend llama-cpp-backend) (feature (eql :grammar)))
  t)

(defmethod backend-supports-p ((backend llama-cpp-backend)
                               (feature (eql :structured-output)))
  t)

(defun %wire-name (key)
  "KEY's wire name: :chat-template-kwargs → \"chat_template_kwargs\"."
  (substitute #\_ #\- (string-downcase (string key))))

(defun %extra-get (extra key)
  "KEY (a keyword) in EXTRA: a plist or hash table keyed by the keyword, or by
its wire name (\"chat_template_kwargs\", as cl-stack-code's modelParams and the
OpenAI-style backends write extras)."
  (let ((wire (%wire-name key)))
    (cond
      ((null extra) nil)
      ((hash-table-p extra)
       (or (gethash key extra)
           (gethash wire extra)
           (gethash (string-downcase (string key)) extra)
           (and (keywordp key) (gethash (symbol-name key) extra))))
      ((consp extra)
       (loop for (k v) on extra by #'cddr
             when (or (eq k key)
                      (and (stringp k)
                           (or (string= k wire)
                               (string-equal k (string key)))))
               return v))
      (t nil))))

(defun %js (&rest kvs)
  (let ((h (make-hash-table :test 'equal)))
    (loop for (k v) on kvs by #'cddr
          unless (or (null k) (eq v :omit) (null v))
            do (setf (gethash k h) v))
    h))

(defun %str (x)
  (cond
    ((or (null x) (eq x :null)) "")
    ((stringp x) x)
    (t (princ-to-string x))))

(defun %as-llm-tool (tool)
  (cond
    ((llm-tool-p tool) tool)
    ((and (consp tool) (keywordp (car tool)))
     (make-llm-tool :name (getf tool :name)
                    :description (getf tool :description)
                    :parameters (getf tool :parameters)))
    (t (error 'llm-error :message (format nil "not a tool: ~s" tool)))))

(defun %effective-tools (tools tool-choice)
  (and tools (not (eq tool-choice :none))
       (mapcar #'%as-llm-tool (llm-protocol::%as-list tools))))

(defun %generic-object ()
  (%js "type" "object"))

(defun %tool-arguments-schema (tool)
  "TOOL's parameters schema when it compiles to GBNF on its own, else any
object (a schema the converter does not cover, a $ref outside it)."
  (let ((params (llm-tool-parameters tool)))
    (if (and (hash-table-p params)
             (ignore-errors (json-schema-to-gbnf params)))
        params
        (%generic-object))))

(defun %tools-output-schema (tools tool-choice)
  "The reply with tools (#18): {content, tool_calls} (text, then calls),
{tool_calls} alone, or (unless TOOL-CHOICE is :REQUIRED) {content} alone.
Each call is {name, arguments}, ARGUMENTS constrained by that tool's own
parameters schema. Text and calls in one reply let a model that starts with
its plan still call."
  (let* ((call-objs (mapcar (lambda (tool)
                              (%js "type" "object"
                                   "properties"
                                   (%js "name" (%js "const" (llm-tool-name tool))
                                        "arguments" (%tool-arguments-schema tool))
                                   "required" #("name" "arguments")
                                   "additionalProperties" :false))
                            tools))
         (calls (%js "type" "array"
                     "items" (if (rest call-objs)
                                 (%js "anyOf" (coerce call-objs 'vector))
                                 (first call-objs))
                     "minItems" 1))
         (text (%js "type" "string")))
    (flet ((reply (&rest required)
             (%js "type" "object"
                  "properties" (%js "content" text "tool_calls" calls)
                  ;; the GBNF keeps this order: content, then tool_calls
                  "required" (coerce required 'vector)
                  "additionalProperties" :false)))
      (%js "anyOf" (coerce (append (list (reply "content" "tool_calls")
                                         (reply "tool_calls"))
                                   (unless (eq tool-choice :required)
                                     (list (reply "content"))))
                           'vector)))))

;;; Thinking. A chat template that opens a reasoning block in its generation
;;; prompt (Qwen3, Nemotron with enable_thinking: "...assistant\n<think>\n")
;;; leaves the model inside it. The reply is then "reasoning</think>answer":
;;; the reasoning becomes an LLM-THINKING-PART, and a grammar (tools,
;;; :output) applies only after "</think>".

(defparameter +think-open+ "<think>")
(defparameter +think-close+ "</think>")

(defun %open-think-p (prompt)
  "True when PROMPT ends inside an unclosed <think> block."
  (let* ((trimmed (string-right-trim '(#\Space #\Tab #\Newline #\Return) prompt))
         (open (search +think-open+ trimmed :from-end t)))
    (and open
         (= (length trimmed) (+ open (length +think-open+)))
         t)))

(defparameter +gbnf-think-prefix+
  "think ::= think-c* \"</think>\" space
think-c ::= [^<] | \"<\" think-1
think-1 ::= [^/] | \"/\" think-2
think-2 ::= [^t] | \"t\" think-3
think-3 ::= [^h] | \"h\" think-4
think-4 ::= [^i] | \"i\" think-5
think-5 ::= [^n] | \"n\" think-6
think-6 ::= [^k] | \"k\" [^>]
"
  "GBNF for reasoning text up to and including \"</think>\".")

(defun %with-think-prefix (gbnf root)
  "→ (values gbnf' root'): GBNF's ROOT behind a reasoning block."
  (let ((new-root "think-root"))
    (values (format nil "~a ::= think ~a~%~a~a" new-root root +gbnf-think-prefix+ gbnf)
            new-root)))

(defun %split-thinking (text)
  "→ (values thinking rest): TEXT split at the first </think> (thinking NIL
when there is none)."
  (let ((end (search +think-close+ text)))
    (if end
        (values (string-trim '(#\Space #\Tab #\Newline #\Return) (subseq text 0 end))
                (string-left-trim '(#\Space #\Tab #\Newline #\Return)
                                  (subseq text (+ end (length +think-close+)))))
        (values nil text))))

(defun %grammar-from-settings (settings &optional tools tool-choice)
  "→ (values gbnf root). EXTRA :grammar wins over :output schema, then tools."
  (let* ((extra (and settings (llm-settings-extra settings)))
         (raw (%extra-get extra :grammar))
         (root (or (%extra-get extra :grammar-root) "root"))
         (output (and settings (llm-settings-output settings))))
    (cond
      ((and (stringp raw) (plusp (length raw)))
       (values raw root))
      (output
       (values (json-schema-to-gbnf (structured-output-json-schema output))
               root))
      (tools
       (values (json-schema-to-gbnf (%tools-output-schema tools tool-choice))
               "root"))
      (t (values nil nil)))))

;;; Chat template resolution. The spec comes from the settings' extra
;;; :chat-template, else the backend's. Then:
;;;   :none                 raw text for a lone user turn, else :plain
;;;   :auto                 the GGUF's own template when it has one, else the
;;;                         heuristic: a lone user turn (no tools) raw, else
;;;                         INFER-CHAT-TEMPLATE of the model path
;;;   :gguf, (:gguf NAME)   the GGUF's (named) template, else
;;;                         LLAMA-CPP-TEMPLATE-MISSING
;;;   Jinja source string   that template
;;;   a family keyword      that family; a lone user turn stays raw unless
;;;                         the settings asked for the family
;;; Rendering a Jinja template is wrapped in a USE-HEURISTIC-TEMPLATE restart.

(defun %requested-chat-template (backend settings)
  "→ (values spec from-settings-p)"
  (let* ((extra (and settings (llm-settings-extra settings)))
         (raw (%extra-get extra :chat-template))
         (from-extra (if (null raw) :auto (%normalize-chat-template raw))))
    (if (eq from-extra :auto)
        (values (%normalize-chat-template (or (llama-cpp-chat-template backend) :auto))
                nil)
        (values from-extra t))))

(defun %heuristic-prompt (backend turns tools)
  (apply-chat-template turns
                       :template (if (%lone-user-p turns tools)
                                     :none
                                     (infer-chat-template (backend-model backend)))
                       :tools tools))

(defun %real-engine (backend)
  (let ((engine (ensure-llama-cpp-engine backend)))
    (and (llama-cpp:llama-engine-p engine) engine)))

(defun %gguf-template (backend name)
  "The GGUF's chat template (NAME: a named one), or NIL. NIL too for an engine
that is not a LLAMA-CPP:LLAMA-ENGINE (tests inject those)."
  (let ((engine (%real-engine backend)))
    (and engine
         (with-llama-cpp-errors
           (llama-cpp:model-chat-template engine :name name)))))

(defun %render-jinja (backend source turns tools settings)
  "SOURCE rendered over TURNS with the model's special tokens, under the
USE-HEURISTIC-TEMPLATE restart."
  (let ((engine (%real-engine backend))
        (kwargs (%extra-get (and settings (llm-settings-extra settings))
                            :chat-template-kwargs)))
    (restart-case
        (multiple-value-bind (bos eos adds-bos adds-eos)
            (if engine
                (with-llama-cpp-errors
                  (values (llama-cpp:model-bos-token engine)
                          (llama-cpp:model-eos-token engine)
                          (llama-cpp:model-adds-bos-p engine)
                          (llama-cpp:model-adds-eos-p engine)))
                (values nil nil nil nil))
          (render-jinja-chat-template
           source turns
           :tools tools
           :bos-token bos :eos-token eos
           :strip-bos adds-bos :strip-eos adds-eos
           :kwargs kwargs
           :env (or (%template-env backend)
                    (setf (%template-env backend)
                          (make-chat-template-environment)))))
      (use-heuristic-template ()
        :report "Use the heuristic chat template (:chatml / :llama3 / :plain) instead"
        (%heuristic-prompt backend turns tools)))))

(defun %prompt (backend turns tools settings)
  (multiple-value-bind (spec from-settings) (%requested-chat-template backend settings)
    (cond
      ((eq spec :none) (apply-chat-template turns :template :none :tools tools))
      ((eq spec :auto)
       (let ((source (%gguf-template backend nil)))
         (if source
             (%render-jinja backend source turns tools settings)
             (%heuristic-prompt backend turns tools))))
      ((%gguf-spec-p spec)
       (let* ((name (%gguf-spec-name spec))
              (source (%gguf-template backend name)))
         (if source
             (%render-jinja backend source turns tools settings)
             (restart-case
                 (%signal-with-use-value
                  (make-condition
                   'llama-cpp-template-missing
                   :message (format nil "~a has no chat template~@[ named ~s~] (tokenizer.chat_template~@[.~a~])"
                                    (or (backend-model backend) "the model")
                                    name name)))
               (use-heuristic-template ()
                 :report "Use the heuristic chat template (:chatml / :llama3 / :plain) instead"
                 (%heuristic-prompt backend turns tools))))))
      ((stringp spec) (%render-jinja backend spec turns tools settings))
      ((and (not from-settings) (%lone-user-p turns tools))
       (apply-chat-template turns :template :none :tools tools))
      (t (apply-chat-template turns :template spec :tools tools)))))

(defvar *tool-call-counter* 0)

(defun %tool-call-id ()
  (format nil "call_~36r~36r" (get-universal-time)
          (setf *tool-call-counter* (mod (1+ *tool-call-counter*) 1679616))))

(defun %parse-complete-text (text tools &optional thinking-open)
  "→ (values finish parts). THINKING-OPEN: the prompt left the model inside
<think>, so the text up to </think> is reasoning."
  (multiple-value-bind (thinking text)
      (if thinking-open (%split-thinking (or text "")) (values nil text))
    (let ((think-parts (and thinking (plusp (length thinking))
                            (list (make-llm-thinking-part :text thinking)))))
      (multiple-value-bind (finish parts) (%parse-reply-text text tools)
        (values finish (append think-parts parts))))))

(defun %named-p (obj)
  (and (hash-table-p obj)
       (let ((name (gethash "name" obj)))
         (and name (not (eq name :null)) (plusp (length (%str name)))))))

(defun %tool-call-part (obj)
  "An LLM-TOOL-CALL-PART for OBJ, a decoded {name, arguments}."
  (make-llm-tool-call-part
   :id (%tool-call-id)
   :name (%str (gethash "name" obj))
   :arguments (let ((a (gethash "arguments" obj)))
                (cond
                  ((or (null a) (eq a :null)) "{}")
                  ((stringp a) a)
                  (t (stack-json:encode a))))))

(defun %parse-reply-text (text tools)
  "→ (values finish parts) of a reply: {content?, tool_calls} (#18), the
older {name, arguments}, {content}, or else the raw text."
  (if (null tools)
      (values :stop (list (make-llm-text-part :text (or text ""))))
      (let* ((obj (ignore-errors
                    (stack-json:decode
                     (string-trim '(#\Space #\Tab #\Newline #\Return)
                                  (or text "")))))
             (calls (and (hash-table-p obj)
                         (let ((c (gethash "tool_calls" obj)))
                           (and (typep c 'sequence) (not (stringp c))
                                (remove-if-not #'%named-p (coerce c 'list))))))
             (content (and (hash-table-p obj) (%str (gethash "content" obj)))))
        (cond
          (calls
           (values :tool-use
                   (append (and (plusp (length content))
                                (list (make-llm-text-part :text content)))
                           (mapcar #'%tool-call-part calls))))
          ((%named-p obj)
           (values :tool-use (list (%tool-call-part obj))))
          ((and (hash-table-p obj) (nth-value 1 (gethash "content" obj)))
           (values :stop (list (make-llm-text-part :text content))))
          (t (values :stop (list (make-llm-text-part :text (or text "")))))))))

(defun %max-tokens (backend settings)
  "The settings' max tokens (the slot, or extra max_tokens), else the context
size: COMPLETE stops at end-of-generation or a full context."
  (or (and settings (llm-settings-max-tokens settings))
      (let ((m (%extra-get (and settings (llm-settings-extra settings)) :max-tokens)))
        (and (integerp m) (plusp m) m))
      (llama-cpp-n-ctx backend)
      2048))

(defun %invoke-complete (backend turns settings &key on-token tools tool-choice prompt)
  "→ (values text prompt-tokens completion-tokens thinking-open). PROMPT: the
rendered prompt when the caller has it."
  (let* ((prompt (or prompt (%prompt backend turns tools settings)))
         (thinking-open (%open-think-p prompt)))
    (multiple-value-bind (grammar grammar-root)
        (%grammar-from-settings settings tools tool-choice)
      (when (and grammar thinking-open)
        (multiple-value-setq (grammar grammar-root)
          (%with-think-prefix grammar grammar-root)))
      (multiple-value-bind (text pt ct)
          (apply *complete-fn* (ensure-llama-cpp-engine backend)
                 prompt
                 :max-tokens (%max-tokens backend settings)
                 :temperature (or (and settings (llm-settings-temperature settings)) 0.0)
                 (append (and on-token (list :on-token on-token))
                         (and grammar
                              (list :grammar grammar :grammar-root grammar-root))))
        (values text pt ct thinking-open)))))

(defun %make-complete-response (backend model text pt ct parts &optional finish)
  (make-llm-response
   :parts (or parts (list (make-llm-text-part :text (or text ""))))
   :model (or model (backend-model backend))
   :finish-reason (or finish :stop)
   :usage (make-llm-usage :input-tokens pt :output-tokens ct
                          :total-tokens (and pt ct (+ pt ct)))))

(defmethod generate ((backend llama-cpp-backend) turns &key model settings tools
                                                         tool-choice output)
  (declare (ignore output))
  (%with-engine-lock (backend)
  (with-llama-cpp-errors
    (let* ((settings (coerce-settings settings))
           (tools (%effective-tools tools tool-choice)))
      (multiple-value-bind (text pt ct thinking-open)
          (%invoke-complete backend turns settings
                            :tools tools :tool-choice tool-choice)
        (multiple-value-bind (finish parts)
            (%parse-complete-text text tools thinking-open)
          (%make-complete-response backend model text pt ct parts finish)))))))

;;; Streaming. Pieces go through a splitter: inside an open <think> block
;;; they come out as LLM-THINKING-PARTs (holding back a tail that may be
;;; the start of "</think>"), after it as LLM-TEXT-PARTs, except with tools:
;;; the reply after </think> is the {name, arguments} / {content} JSON, so
;;; nothing of it streams, and the parsed parts come out at the end.

(defun %make-stream-splitter (on-part thinking-open stream-text)
  "→ (values on-token finish). ON-TOKEN takes each piece (→ NIL, keep going);
FINISH flushes what is held back."
  (let ((in-think thinking-open)
        (held "")
        (lstrip nil))                   ; whitespace after </think> is dropped
    (labels ((emit (part) (when on-part (funcall on-part part)))
             (emit-text (s)
               (when lstrip
                 (setf s (string-left-trim '(#\Space #\Tab #\Newline #\Return) s))
                 (when (plusp (length s)) (setf lstrip nil)))
               (when (and stream-text (plusp (length s)))
                 (emit (make-llm-text-part :text s))))
             (feed (piece)
               (if (not in-think)
                   (emit-text piece)
                   (let* ((buf (concatenate 'string held piece))
                          (end (search +think-close+ buf)))
                     (if end
                         (progn
                           (when (plusp end)
                             (emit (make-llm-thinking-part :text (subseq buf 0 end))))
                           (setf in-think nil held "" lstrip t)
                           (emit-text (subseq buf (+ end (length +think-close+)))))
                         ;; Keep the longest tail that is a prefix of </think>.
                         (let ((keep (loop for k from (min (1- (length +think-close+))
                                                           (length buf))
                                             downto 0
                                           when (string= buf +think-close+
                                                         :start1 (- (length buf) k)
                                                         :end2 k)
                                             return k)))
                           (when (< keep (length buf))
                             (emit (make-llm-thinking-part
                                    :text (subseq buf 0 (- (length buf) keep)))))
                           (setf held (subseq buf (- (length buf) keep)))))))
               nil)
             (finish ()
               (when (plusp (length held))
                 (emit (make-llm-thinking-part :text held))
                 (setf held ""))))
      (values #'feed #'finish))))

(defmethod stream-generate ((backend llama-cpp-backend) turns &key model settings
                                                                tools tool-choice on-part output)
  (declare (ignore output))
  ;; A llama-error after some tokens (a grammar dead end mid-stream) comes back
  ;; from COMPLETE inside this extent, so it is translated like any other.
  (%with-engine-lock (backend)
  (with-llama-cpp-errors
    (let* ((settings (coerce-settings settings))
           (tools (%effective-tools tools tool-choice))
           (prompt (%prompt backend turns tools settings))
           (thinking-open (%open-think-p prompt)))
      (multiple-value-bind (feed finish)
          (%make-stream-splitter on-part thinking-open (null tools))
        (multiple-value-bind (text pt ct)
            (%invoke-complete backend turns settings
                              :tools tools :tool-choice tool-choice
                              :prompt prompt :on-token feed)
          (funcall finish)
          (multiple-value-bind (finish-reason parts)
              (%parse-complete-text text tools thinking-open)
            (when (and tools on-part)
              (dolist (p parts)
                (unless (llm-thinking-part-p p)
                  (funcall on-part p))))
            (%make-complete-response backend model text pt ct parts finish-reason))))))))

(defmethod list-models ((backend llama-cpp-backend) &key)
  (list (make-llm-model-info
         :id (or (backend-model backend) "llama.cpp")
         :owned-by "llama.cpp")))

(defun %slice-embedding (vec dimensions)
  (cond
    ((null dimensions) vec)
    ((> dimensions (length vec))
     (error 'llm-error
            :message (format nil "requested dimensions ~a > model dim ~a"
                             dimensions (length vec))))
    (t (subseq vec 0 dimensions))))

(defmethod embed ((backend llama-cpp-backend) inputs &key model dimensions
                                                       encoding-format)
  (when (and encoding-format
             (not (member encoding-format '(:float "float") :test #'equal)))
    (error 'llm-unsupported
           :message (format nil "llama.cpp embeddings are float-only, got ~s"
                            encoding-format)))
  (%with-engine-lock (backend)
  (with-llama-cpp-errors
    (let* ((texts (coerce-embed-inputs inputs))
           (engine (ensure-llama-cpp-engine backend)))
      (multiple-value-bind (vecs dim tokens)
          (funcall *embed-fn* engine texts)
        (declare (ignore dim))
        (make-llm-embed-result
         :embeddings (loop for v in vecs for i from 0
                           collect (make-llm-embedding
                                    :vector (%slice-embedding v dimensions)
                                    :index i))
         :model (or model (backend-model backend))
         :usage (make-llm-usage :input-tokens tokens :total-tokens tokens)))))))

(defmethod context-window ((backend llama-cpp-backend) model)
  "The n-ctx the engine loads with (#20); MODEL is this backend's one model."
  (declare (ignore model))
  (or (llama-cpp-n-ctx backend) (call-next-method)))
