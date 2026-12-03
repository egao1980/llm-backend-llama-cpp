(in-package #:llm-backend-llama-cpp/tests)

;;; Jinja chat templates (llama-cpp#16 step 2). tests/jinja-cases.sexp holds
;;; four real chat templates (tests/templates/) rendered by transformers over
;;; the conversations below, written there in transformers' form
;;; (tools/gen_chat_template_cases.py; no Python at test time). Each case
;;; checks the message mapping and the rendered text byte for byte.

(defparameter *tests-dir*
  (asdf:system-relative-pathname "llm-backend-llama-cpp" "tests/"))

(defun %read-forms (path)
  (with-open-file (in path :external-format :utf-8)
    (let ((*read-eval* nil)
          (*package* (find-package :llm-backend-llama-cpp/tests)))
      (loop for form = (read in nil in)
            until (eq form in)
            collect form))))

(defun %template-source (name)
  (uiop:read-file-string (merge-pathnames (format nil "templates/~a.jinja" name)
                                          *tests-dir*)
                         :external-format :utf-8))

(defun %data (x)
  "Case data → template data: (:dict (K V)...) an ordered EQUAL hash table,
#(...) a vector, :true T, :false NIL, :null :null."
  (cond ((and (consp x) (eq (car x) :dict))
         (let ((h (make-hash-table :test 'equal)))
           (loop for (k v) in (cdr x) do (setf (gethash k h) (%data v)))
           h))
        ((and (vectorp x) (not (stringp x))) (map 'vector #'%data x))
        ((eq x :true) t)
        ((eq x :false) nil)
        (t x)))

(defun %data-equal (a b)
  "Equal template data, dict keys in the same order."
  (cond ((and (hash-table-p a) (hash-table-p b))
         (let ((ka '()) (kb '()))
           (maphash (lambda (k v) (declare (ignore v)) (push k ka)) a)
           (maphash (lambda (k v) (declare (ignore v)) (push k kb)) b)
           (and (equal ka kb)
                (every (lambda (k) (%data-equal (gethash k a) (gethash k b))) ka))))
        ((and (vectorp a) (vectorp b) (not (stringp a)) (not (stringp b)))
         (and (= (length a) (length b)) (every #'%data-equal a b)))
        (t (equal a b))))

(defparameter *weather-tool*
  (make-llm-tool
   :name "get_weather"
   :description "Get the current weather in a city."
   ;; An alist keeps transformers' key order (json-protocol encodes alists in
   ;; order, hash tables sorted).
   :parameters '(("type" . "object")
                 ("properties"
                  . (("city" . (("type" . "string") ("description" . "The city name")))
                     ("unit" . (("type" . "string") ("enum" . #("celsius" "fahrenheit"))))))
                 ("required" . #("city")))))

(defun %case-conversation (name)
  "→ (values turns tools): the llm-protocol form of the case NAME."
  (cond
    ((string= name "system-user")
     (list (system-turn "You are a helpful assistant.") (user-turn "What is 2+2?")))
    ((string= name "lone-user") (list (user-turn "Hello!")))
    ((string= name "multi-turn")
     (list (system-turn "You are terse.") (user-turn "Hi")
           (assistant-turn "Hello.") (user-turn "Another?")))
    ((string= name "tools")
     (values (list (system-turn "You can call tools.") (user-turn "Weather in Paris?"))
             (list *weather-tool*)))
    ((string= name "tool-call-round")
     (values
      (list (user-turn "Weather in Paris?")
            (assistant-turn "" :tool-calls
                            (list (make-llm-tool-call-part
                                   :id "call12345" :name "get_weather"
                                   :arguments "{\"city\":\"Paris\",\"unit\":\"celsius\"}")))
            ;; No :name: the mapping takes it from the call with this id.
            (tool-turn "call12345" "{\"temperature\": 22, \"unit\": \"celsius\"}")
            (assistant-turn "It is 22 °C in Paris.")
            (user-turn "Thanks!"))
      (list *weather-tool*)))
    ((string= name "thinking")
     (list (user-turn "What is 2+2?")
           (assistant-turn "4" :thinking "Two plus two is four.")
           (user-turn "And 3+3?")))
    ((string= name "bad-roles") (list (user-turn "a") (user-turn "b")))
    (t (error "unknown case ~a" name))))

(defun %render-case (template turns tools bos eos &rest keys)
  (apply #'llm-backend-llama-cpp:render-jinja-chat-template
         template turns :tools tools
                        :bos-token (if (eq bos :null) nil bos)
                        :eos-token (if (eq eos :null) nil eos)
                        keys))

(deftest jinja-chat-template-cases
  (let ((forms (%read-forms (merge-pathnames "jinja-cases.sexp" *tests-dir*))))
    (ok (= 28 (length forms)) "4 templates x 7 conversations")
    (dolist (form forms)
      (destructuring-bind (&key ((:case name)) template bos-token eos-token messages
                                (expected nil expected-p) error)
          form
        (testing (format nil "~a / ~a" template name)
          (multiple-value-bind (turns tools) (%case-conversation name)
            (ok (%data-equal (%data messages)
                             (llm-backend-llama-cpp:chat-template-messages turns))
                "messages as transformers has them")
            (let ((source (%template-source template)))
              (if expected-p
                  (let ((got (%render-case source turns tools bos-token eos-token)))
                    (ok (equal expected got)
                        (format nil "expected ~s~%  got ~s" expected got)))
                  (let ((c (handler-case
                               (progn (%render-case source turns tools bos-token eos-token)
                                      nil)
                             (llm-error (c) c))))
                    (ok (typep c 'llm-backend-llama-cpp:llama-cpp-template-error))
                    (ok (typep (llm-error-cause c) 'template-protocol:template-render-error))
                    (ok (search error (llm-error-message c))))))))))))

(deftest jinja-tools-schema
  (let ((tools (llm-backend-llama-cpp:chat-template-tools (list *weather-tool*))))
    (ok (= 1 (length tools)))
    (ok (equal "function" (gethash "type" (aref tools 0))))
    (ok (equal "get_weather" (gethash "name" (gethash "function" (aref tools 0))))))
  (ok (eq :null (llm-backend-llama-cpp:chat-template-tools nil))))

(deftest jinja-strips-bos-the-tokenizer-adds
  (let* ((turns (%case-conversation "system-user"))
         (source (%template-source "mistral-v0.3"))
         (full (%render-case source turns nil "<s>" "</s>"))
         (stripped (%render-case source turns nil "<s>" "</s>" :strip-bos t)))
    (ok (eql 0 (search "<s>" full)))
    (ok (equal (subseq full 3) stripped))))

(deftest jinja-kwargs
  (ok (equal "hi/x"
             (llm-backend-llama-cpp:render-jinja-chat-template
              "{{ greeting }}/{{ extra_flag }}" (list (user-turn "q"))
              :kwargs '(:greeting "hi" :extra-flag "x")))))

(defun %template-error-cause (thunk)
  (handler-case (progn (funcall thunk) nil)
    (llm-backend-llama-cpp:llama-cpp-template-error (c)
      (llm-error-cause c))))

(deftest jinja-errors-carry-the-template-condition
  (ok (typep (%template-error-cause
              (lambda ()
                (llm-backend-llama-cpp:render-jinja-chat-template
                 "{% for %}" (list (user-turn "q")))))
             'template-protocol:template-syntax-error))
  (ok (typep (%template-error-cause
              (lambda ()
                (llm-backend-llama-cpp:render-jinja-chat-template
                 "{% for i in range(1000) %}{% for j in range(1000) %}{% endfor %}{% endfor %}" (list (user-turn "q")))))
             'template-protocol:template-limit-exceeded)
      "untrusted limits")
  (ok (equal "fallback"
             (handler-bind ((llm-backend-llama-cpp:llama-cpp-template-error
                              (lambda (c) (use-value "fallback" c))))
               (llm-backend-llama-cpp:render-jinja-chat-template
                "{{ raise_exception('no') }}" (list (user-turn "q")))))
      "USE-VALUE"))

(deftest chat-template-limits-default-and-override
  (ok (null llm-backend-llama-cpp:*chat-template-limits*)
      "NIL by default: template-backend-jinja's limits")
  (let ((loop-200 "{% for i in range(200) %}x{% endfor %}"))
    (ok (typep (%template-error-cause
                (lambda ()
                  (llm-backend-llama-cpp:render-jinja-chat-template
                   "{% for i in range(1000) %}{% for j in range(1000) %}{% endfor %}{% endfor %}"
                   (list (user-turn "q")))))
               'template-protocol:template-limit-exceeded)
        "runaway loop under the default limits")
    (ok (= 200 (length (llm-backend-llama-cpp:render-jinja-chat-template
                        loop-200 (list (user-turn "q")))))
        "a small loop renders under the defaults")
    (ok (typep (%template-error-cause
                (lambda ()
                  (let ((llm-backend-llama-cpp:*chat-template-limits*
                          '(:loop-iterations 100)))
                    (llm-backend-llama-cpp:render-jinja-chat-template
                     loop-200 (list (user-turn "q"))))))
               'template-protocol:template-limit-exceeded)
        "*chat-template-limits* overrides a default")
    (ok (typep (%template-error-cause
                (lambda ()
                  (llm-backend-llama-cpp:render-jinja-chat-template
                   loop-200 (list (user-turn "q")) :limits '(:output-size 50))))
               'template-protocol:template-limit-exceeded)
        ":limits overrides a default for one render")
    (let ((env (llm-backend-llama-cpp:make-chat-template-environment)))
      (ok (typep (%template-error-cause
                  (lambda ()
                    (llm-backend-llama-cpp:render-jinja-chat-template
                     loop-200 (list (user-turn "q"))
                     :env env :limits '(:loop-iterations 100))))
                 'template-protocol:template-limit-exceeded)
          "override applies with a cached environment")
      (ok (= 200 (length (llm-backend-llama-cpp:render-jinja-chat-template
                          loop-200 (list (user-turn "q")) :env env)))
          "and only to that render"))))

(deftest apply-renders-jinja-string
  (ok (equal "[user]hi"
             (llm-backend-llama-cpp:apply-chat-template
              (user-turn "hi")
              :template "{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}"))))

;;; --- through GENERATE with the fake engine (backend-test.lisp) ----------------

(deftest generate-jinja-string-template
  (%with-fake
    (let ((r (generate (%backend) (list (system-turn "s") (user-turn "hi"))
                       :settings (llm-backend-llama-cpp:llama-cpp-settings
                                  :chat-template
                                  "{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}"))))
      (ok (equal "ok:[system]s[user]hi" (llm-response-text r))))))

(deftest generate-gguf-without-template
  ;; The fake engine has no GGUF, so no template: :gguf signals, the restart
  ;; falls back to the heuristic (:plain for /models/fake).
  (%with-fake
    (let ((settings (llm-backend-llama-cpp:llama-cpp-settings :chat-template :gguf)))
      (ok (signals (generate (%backend) (list (system-turn "s") (user-turn "hi"))
                             :settings settings)
                   'llm-backend-llama-cpp:llama-cpp-template-missing))
      (let ((r (handler-bind ((llm-backend-llama-cpp:llama-cpp-template-missing
                                #'llm-backend-llama-cpp:use-heuristic-template))
                 (generate (%backend) (list (system-turn "s") (user-turn "hi"))
                           :settings settings))))
        (ok (search "system: s" (llm-response-text r)))))))

(deftest generate-named-gguf-spec
  (%with-fake
    (let ((c (handler-case
                 (generate (%backend) (list (user-turn "hi"))
                           :settings (llm-backend-llama-cpp:llama-cpp-settings
                                      :chat-template '(:gguf "tool_use")))
               (llm-error (c) c))))
      (ok (typep c 'llm-backend-llama-cpp:llama-cpp-template-missing))
      (ok (typep c 'llm-unsupported))
      (ok (search "tool_use" (llm-error-message c))))))

;;; --- native ---------------------------------------------------------------

(defun %test-model-path (var)
  (let ((p (uiop:getenv var)))
    (and p (plusp (length p)) (probe-file p) p)))

(defun %captured-prompt (backend turns &optional (settings (make-llm-settings :max-tokens 2)))
  "The prompt GENERATE hands to llama.cpp for TURNS (one real completion)."
  (let* ((prompt nil)
         (llm-backend-llama-cpp:*complete-fn*
           (lambda (engine p &rest keys)
             (setf prompt p)
             (apply #'llama-cpp:complete engine p keys))))
    (generate backend turns :settings settings)
    prompt))

;;; stories260K (LLAMA_CPP_TEST_MODEL, CI): no chat template.
(deftest gguf-template-absent
  (let ((path (%test-model-path "LLAMA_CPP_TEST_MODEL")))
    (if (null path)
        (skip "LLAMA_CPP_TEST_MODEL not set (stories260K.gguf)")
        (let ((b (llm-backend-llama-cpp:make-llama-cpp-backend :model-path path :n-ctx 256)))
          (unwind-protect
               (progn
                 (ok (equal (format nil "system: s~%user: hi~%")
                            (%captured-prompt b (list (system-turn "s") (user-turn "hi"))))
                     ":auto falls back to the heuristic")
                 (let ((c (handler-case
                              (generate b (list (user-turn "hi"))
                                        :settings (llm-backend-llama-cpp:llama-cpp-settings
                                                   :chat-template :gguf :max-tokens 2))
                            (llm-error (c) c))))
                   (ok (typep c 'llm-backend-llama-cpp:llama-cpp-template-missing))
                   (ok (search "has no chat template" (llm-error-message c)))))
            (llm-backend-llama-cpp:close-llama-cpp-backend b))))))

;;; SmolLM2-135M-Instruct (LLAMA_CPP_TEST_CHAT_MODEL, local only): its own
;;; ChatML template, as transformers renders it.
(deftest gguf-template-smollm2
  (let ((path (%test-model-path "LLAMA_CPP_TEST_CHAT_MODEL")))
    (if (null path)
        (skip "LLAMA_CPP_TEST_CHAT_MODEL not set (SmolLM2-135M-Instruct)")
        (let ((b (llm-backend-llama-cpp:make-llama-cpp-backend :model-path path :n-ctx 512))
              (expected (getf (find-if (lambda (f)
                                         (and (equal (getf f :case) "system-user")
                                              (equal (getf f :template) "smollm2")))
                                       (%read-forms (merge-pathnames "jinja-cases.sexp"
                                                                     *tests-dir*)))
                              :expected)))
          (unwind-protect
               (let ((turns (%case-conversation "system-user")))
                 (ok (equal expected (%captured-prompt b turns)) ":auto")
                 (ok (equal expected
                            (%captured-prompt
                             b turns
                             (llm-backend-llama-cpp:llama-cpp-settings
                              :chat-template :gguf :max-tokens 2)))
                     ":gguf"))
            (llm-backend-llama-cpp:close-llama-cpp-backend b))))))
