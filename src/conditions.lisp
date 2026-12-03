(in-package #:llm-backend-llama-cpp)

;;; llama-error → llm-protocol conditions (egao1980/llm-backend-llama-cpp#9).
;;;
;;; Every public entry point (GENERATE, STREAM-GENERATE, EMBED,
;;; ENSURE-LLAMA-CPP-ENGINE) runs its llama-cpp calls under
;;; CALL-WITH-LLAMA-CPP-ERRORS, so a LLAMA-CPP:LLAMA-ERROR never leaves the
;;; backend as itself: it is resignalled as a LLAMA-CPP-ERROR, an LLM-ERROR
;;; whose CAUSE (LLM-ERROR-CAUSE, llm-protocol 0.9.0) is the original condition
;;; and whose message is its report.
;;;
;;;   cause                                       → signalled (also an …)
;;;   llama-missing-model (no model path)         → llama-cpp-missing-backend (llm-missing-backend)
;;;   llama-not-loaded (no libllamastack)         → llama-cpp-missing-backend (llm-missing-backend)
;;;   status :model-load (bad / unreadable GGUF)  → llama-cpp-missing-backend (llm-missing-backend)
;;;   text says the prompt exceeds n_ctx          → llama-cpp-context-overflow (llm-context-overflow)
;;;   "requires libllamastack ABI n" (old native) → llama-cpp-unsupported (llm-unsupported)
;;;   anything else (:invalid, :runtime: grammar
;;;   dead ends, decode failures, ...)            → llama-cpp-error (llm-error)
;;;
;;; The new condition is signalled with ERROR inside RESTART-CASE, so it has
;;; two restarts: RETRY (llm-protocol's name) runs the entry point again, and
;;; USE-VALUE returns a supplied value (an LLM-RESPONSE, an LLM-EMBED-RESULT,
;;; an engine) from it.

(define-condition llama-cpp-error (llm-error) ()
  (:documentation "An LLM-ERROR from llama.cpp. LLM-ERROR-CAUSE is the
LLAMA-CPP:LLAMA-ERROR that the backend caught; LLM-ERROR-MESSAGE is its report."))

(defun llama-cpp-error-cause (condition)
  "Deprecated since 0.2.0, removed in 0.3.0: use LLM-PROTOCOL:LLM-ERROR-CAUSE.
The cause of CONDITION, an LLM-ERROR."
  (llm-error-cause condition))

(defun llama-cpp-error-status (condition)
  "The libllamastack status (:INVALID, :MODEL-LOAD, :RUNTIME, or NIL for a
Lisp-side check) of CONDITION's cause."
  (let ((cause (llm-error-cause condition)))
    (and (typep cause 'llama-cpp:llama-error)
         (llama-cpp:llama-error-status cause))))

(define-condition llama-cpp-missing-backend (llm-missing-backend llama-cpp-error) ()
  (:documentation "No usable llama.cpp engine: no model path, no native library,
or the GGUF failed to load."))

(define-condition llama-cpp-context-overflow (llm-context-overflow llama-cpp-error) ()
  (:documentation "The prompt does not fit the engine's n_ctx."))

(define-condition llama-cpp-unsupported (llm-unsupported llama-cpp-error) ()
  (:documentation "The loaded libllamastack is too old for the request (grammar,
streaming, parsed grammars)."))

(defun %llama-context-overflow-text-p (text)
  (and (stringp text)
       (or (context-overflow-text-p text)
           (and (search "n_ctx" text) t))))

(defun llama-cpp-error-class (cause)
  "The class of the LLM condition that wraps CAUSE, a LLAMA-CPP:LLAMA-ERROR
(table: this file's header)."
  (let ((status (llama-cpp:llama-error-status cause))
        (text (llama-cpp:llama-error-message cause)))
    (cond
      ((or (typep cause 'llama-cpp:llama-missing-model)
           (typep cause 'llama-cpp:llama-not-loaded)
           (eq status :model-load))
       'llama-cpp-missing-backend)
      ((%llama-context-overflow-text-p text) 'llama-cpp-context-overflow)
      ((and (stringp text) (search "libllamastack ABI" text))
       'llama-cpp-unsupported)
      (t 'llama-cpp-error))))

(defun llama-cpp-llm-error (cause)
  "The LLAMA-CPP-ERROR (made, not signalled) for CAUSE."
  (make-condition (llama-cpp-error-class cause)
                  :cause cause
                  :message (let ((*print-pretty* nil))
                             (princ-to-string cause))))

(defun call-with-llama-cpp-errors (thunk)
  "THUNK's values. A LLAMA-CPP:LLAMA-ERROR from THUNK unwinds (HANDLER-CASE:
llama-cpp establishes no restarts) and its LLAMA-CPP-LLM-ERROR is signalled
with RETRY (call THUNK again) and USE-VALUE (return VALUE). Other conditions,
LLM-ERRORs included, pass through untouched."
  (tagbody
   :retry
     (let ((condition (handler-case (return-from call-with-llama-cpp-errors
                                      (funcall thunk))
                        (llama-cpp:llama-error (cause)
                          (llama-cpp-llm-error cause)))))
       (return-from call-with-llama-cpp-errors
         (restart-case (error condition)
           (retry ()
             :report "Retry the llama.cpp call"
             (go :retry))
           (use-value (value)
             :report "Use a supplied value instead"
             :interactive (lambda ()
                            (format *query-io* "Value to use: ")
                            (force-output *query-io*)
                            (list (read *query-io*)))
             value))))))

(defmacro with-llama-cpp-errors (&body body)
  "Run BODY under CALL-WITH-LLAMA-CPP-ERRORS."
  `(call-with-llama-cpp-errors (lambda () ,@body)))

;;; Chat templates (jinja-template.lisp). A Jinja chat template that cannot be
;;; rendered (syntax error, render error, the template's own raise_exception,
;;; a sandbox limit) signals LLAMA-CPP-TEMPLATE-ERROR whose LLM-ERROR-CAUSE is
;;; the TEMPLATE-PROTOCOL:TEMPLATE-ERROR. :chat-template :gguf on a model
;;; without that template signals LLAMA-CPP-TEMPLATE-MISSING (no cause).
;;; Restarts: USE-HEURISTIC-TEMPLATE (GENERATE / STREAM-GENERATE: render with
;;; the :chatml / :llama3 / :plain guess instead, as before 0.3.0) and
;;; USE-VALUE (the prompt string to use).

(define-condition llama-cpp-template-error (llama-cpp-error) ()
  (:documentation "A chat template could not be rendered. LLM-ERROR-CAUSE is
the TEMPLATE-PROTOCOL:TEMPLATE-ERROR, or NIL for LLAMA-CPP-TEMPLATE-MISSING."))

(define-condition llama-cpp-template-missing (llm-unsupported llama-cpp-template-error) ()
  (:documentation ":chat-template :gguf, but the GGUF has no such chat template."))

(defun use-heuristic-template (&optional condition)
  "Invoke the USE-HEURISTIC-TEMPLATE restart (for CONDITION), if there is one;
else return NIL."
  (let ((restart (find-restart 'use-heuristic-template condition)))
    (when restart
      (invoke-restart restart))))

(defun %signal-with-use-value (condition)
  (restart-case (error condition)
    (use-value (value)
      :report "Use a supplied prompt string instead"
      :interactive (lambda ()
                     (format *query-io* "Prompt to use: ")
                     (force-output *query-io*)
                     (list (read-line *query-io*)))
      value)))

(defun call-with-template-errors (thunk)
  "THUNK's values. A TEMPLATE-PROTOCOL:TEMPLATE-ERROR from THUNK unwinds and is
resignalled as a LLAMA-CPP-TEMPLATE-ERROR with a USE-VALUE restart."
  (let ((condition (handler-case (return-from call-with-template-errors
                                   (funcall thunk))
                     (template-protocol:template-error (cause)
                       (make-condition 'llama-cpp-template-error
                                       :cause cause
                                       :message (let ((*print-pretty* nil))
                                                  (format nil "chat template: ~a"
                                                          cause)))))))
    (%signal-with-use-value condition)))

(defmacro with-template-errors (&body body)
  "Run BODY under CALL-WITH-TEMPLATE-ERRORS."
  `(call-with-template-errors (lambda () ,@body)))
