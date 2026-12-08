(in-package #:llm-backend-llama-cpp)

;;; Hand-written family templates (the heuristic): :chatml, :llama3, :plain,
;;; :none. The model's own Jinja template (:gguf) and Jinja source strings go
;;; through jinja-template.lisp.
;;; llama_tokenize(..., add_special=true) already prepends BOS — do not emit
;;; <|begin_of_text|> in the Llama-3 template.

(defun %trim-right-nl (s)
  (string-right-trim '(#\Newline #\Return) (or s "")))

(defun %lone-user-p (turns tools)
  (and (null tools)
       (let ((ts (coerce-turns turns)))
         (and ts
              (null (rest ts))
              (eq (llm-turn-role (first ts)) :user)))))

(defun %gguf-spec-p (spec)
  (or (eq spec :gguf) (and (consp spec) (eq (car spec) :gguf))))

(defun %gguf-spec-name (spec)
  "The template name of a (:gguf NAME) spec, NIL for the default template."
  (and (consp spec) (second spec)))

(defun %normalize-chat-template (value)
  "VALUE as :auto, :none, :plain, :chatml, :llama3, :gguf, (:gguf NAME) or a
Jinja source string."
  (cond
    ((null value) :auto)
    ((and (consp value) (member (car value) '(:gguf "gguf") :test #'equalp)
          (null (cddr value))
          (or (null (second value)) (stringp (second value))))
     (if (second value) (list :gguf (second value)) :gguf))
    ((or (keywordp value) (stringp value))
     (let ((s (string-downcase (if (keywordp value) (symbol-name value) value))))
       (cond
         ((string= s "auto") :auto)
         ((string= s "none") :none)
         ((string= s "plain") :plain)
         ((string= s "chatml") :chatml)
         ((or (string= s "llama3") (string= s "llama-3")) :llama3)
         ((string= s "gguf") :gguf)
         ((keywordp value) value)
         (t value))))
    (t (error 'llm-error
              :message (format nil "chat-template must be a keyword, a string or (:gguf name), got ~s"
                               value)))))

(defun infer-chat-template (model)
  "Guess :chatml / :llama3 / :plain from a GGUF path or model id."
  (let ((path (string-downcase (or model ""))))
    (cond
      ((or (search "llama-3" path) (search "llama3" path)) :llama3)
      ((or (search "qwen" path)
           (search "chatml" path)
           (search "yi-" path)
           (search "internlm" path))
       :chatml)
      (t :plain))))

(defun %assistant-template-text (turn)
  (let ((calls (remove-if-not #'llm-tool-call-part-p (llm-turn-parts turn))))
    (if calls
        (%trim-right-nl
         (with-output-to-string (o)
           (dolist (c calls)
             (format o "{\"name\":~a,\"arguments\":~a}~%"
                     (stack-json:encode (or (llm-tool-call-part-name c) "")
                                        :ensure-ascii nil)
                     (or (llm-tool-call-part-arguments c) "{}")))))
        (or (turn-text turn) ""))))

(defun %tool-template-text (turn)
  (%trim-right-nl
   (with-output-to-string (o)
     (dolist (p (llm-turn-parts turn))
       (when (llm-tool-result-part-p p)
         (format o "tool ~a: ~a~%"
                 (or (llm-tool-result-part-id p) "")
                 (or (llm-tool-result-part-content p) "")))))))

(defun %turn-template-text (turn)
  (ecase (llm-turn-role turn)
    ((:system :user) (or (turn-text turn) ""))
    (:assistant (%assistant-template-text turn))
    (:tool (%tool-template-text turn))))

(defun %template-role (role)
  (ecase role
    (:system "system")
    (:user "user")
    (:assistant "assistant")
    (:tool "user")))

(defun %tools-preamble (tools)
  (when tools
    (with-output-to-string (o)
      (write-line "Available tools. Reply with JSON: {\"content\":\"...\",\"tool_calls\":[{\"name\":\"...\",\"arguments\":{...}}]} to call tools (content optional), or {\"content\":\"...\"} to answer." o)
      (dolist (tool tools)
        (format o "- ~a~@[: ~a~]~%"
                (llm-tool-name tool)
                (llm-tool-description tool))
        (when (llm-tool-parameters tool)
          (format o "  parameters: ~a~%"
                  (stack-json:encode (llm-tool-parameters tool))))))))

(defun %turns-with-tools (turns tools)
  (let ((ts (coerce-turns turns))
        (preamble (%trim-right-nl (%tools-preamble tools))))
    (if (zerop (length preamble))
        ts
        (if (and ts (eq (llm-turn-role (first ts)) :system))
            (cons (system-turn (format nil "~a~%~a" preamble
                                       (or (turn-text (first ts)) "")))
                  (rest ts))
            (cons (system-turn preamble) ts)))))

(defun %format-plain-prompt (turns)
  (with-output-to-string (o)
    (dolist (turn turns)
      (let ((role (llm-turn-role turn))
            (tx (%turn-template-text turn)))
        (ecase role
          (:system
           (when (plusp (length tx))
             (format o "system: ~a~%" tx)))
          (:user (format o "user: ~a~%" tx))
          (:assistant (format o "assistant: ~a~%" tx))
          (:tool
           (dolist (p (llm-turn-parts turn))
             (when (llm-tool-result-part-p p)
               (format o "tool ~a: ~a~%"
                       (or (llm-tool-result-part-id p) "")
                       (or (llm-tool-result-part-content p) ""))))))))))

(defun %format-chatml-prompt (turns add-generation-prompt)
  (with-output-to-string (o)
    (dolist (turn turns)
      (let ((tx (%turn-template-text turn)))
        (when (or (not (eq (llm-turn-role turn) :system))
                  (plusp (length tx)))
          (format o "<|im_start|>~a~%~a<|im_end|>~%"
                  (%template-role (llm-turn-role turn))
                  tx))))
    (when add-generation-prompt
      (format o "<|im_start|>assistant~%"))))

(defun %format-llama3-prompt (turns add-generation-prompt)
  (with-output-to-string (o)
    (dolist (turn turns)
      (let ((tx (%turn-template-text turn)))
        (when (or (not (eq (llm-turn-role turn) :system))
                  (plusp (length tx)))
          (format o "<|start_header_id|>~a<|end_header_id|>~%~%~a<|eot_id|>"
                  (%template-role (llm-turn-role turn))
                  tx))))
    (when add-generation-prompt
      (format o "<|start_header_id|>assistant<|end_header_id|>~%~%"))))

(defun apply-chat-template (turns &key (template :plain) tools (add-generation-prompt t)
                                       bos-token eos-token kwargs)
  "Render TURNS with TEMPLATE: a family (:none | :plain | :chatml | :llama3,
   TOOLS merged into the system turn) or Jinja source (a string that is not a
   family name), rendered as transformers does with BOS-TOKEN, EOS-TOKEN and
   KWARGS (RENDER-JINJA-CHAT-TEMPLATE). :auto and :gguf need the model:
   GENERATE resolves them."
  (let ((spec (%normalize-chat-template template)))
    (when (stringp spec)
      (return-from apply-chat-template
        (render-jinja-chat-template spec turns
                                    :tools tools
                                    :add-generation-prompt add-generation-prompt
                                    :bos-token bos-token :eos-token eos-token
                                    :kwargs kwargs)))
    (when (or (eq spec :auto) (%gguf-spec-p spec))
      (error 'llm-error
             :message (format nil "apply-chat-template ~s needs the model: use generate"
                              template)))
    (ecase spec
      (:none
       (if (%lone-user-p turns tools)
           (or (turn-text (first (coerce-turns turns))) "")
           (%format-plain-prompt (%turns-with-tools turns tools))))
      (:plain
       (%format-plain-prompt (%turns-with-tools turns tools)))
      (:chatml
       (%format-chatml-prompt (%turns-with-tools turns tools) add-generation-prompt))
      (:llama3
       (%format-llama3-prompt (%turns-with-tools turns tools) add-generation-prompt)))))
