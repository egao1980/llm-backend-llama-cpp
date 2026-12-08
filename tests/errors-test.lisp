(in-package #:llm-backend-llama-cpp/tests)

;;; llama-error → llm-protocol conditions (#9). The stubbed tests need no
;;; model; the native ones need libllamastack only (bad / missing model path),
;;; except the grammar dead end, which needs LLAMA_CPP_TEST_CHAT_MODEL.

(defun %failing-complete (status message &key (tokens '()))
  "A *COMPLETE-FN* that streams TOKENS, then signals a LLAMA-ERROR."
  (lambda (engine prompt &key max-tokens temperature grammar grammar-root on-token)
    (declare (ignore engine prompt max-tokens temperature grammar grammar-root))
    (when on-token
      (dolist (tok tokens) (funcall on-token tok)))
    (error 'llama-cpp:llama-error :status status :message message)))

(defun %failing-embed (engine texts)
  (declare (ignore engine texts))
  (error 'llama-cpp:llama-error :status :runtime
                                :message "llama_stack_embed: llama_decode/encode failed (-1)"))

(defmacro %with-complete ((fn) &body body)
  `(let ((llm-backend-llama-cpp:*complete-fn* ,fn)
         (llm-backend-llama-cpp:*embed-fn* #'%failing-embed))
     ,@body))

(defun %caught (thunk)
  "The LLM-ERROR THUNK signals, caught the way a caller would, or NIL."
  (handler-case (progn (funcall thunk) nil)
    (llm-error (c) c)))

(defparameter +grammar-dead-end+
  "llama_stack_complete_ex: C++ exception: Unexpected empty grammar stack after accepting piece: x")

(deftest generate-runtime-error-is-llm-error
  (%with-complete ((%failing-complete :runtime +grammar-dead-end+))
    (let ((c (%caught (lambda () (generate (%backend) "hi")))))
      (ok (typep c 'llm-backend-llama-cpp:llama-cpp-error))
      (ok (not (typep c 'llm-missing-backend)))
      (ok (not (typep c 'llm-context-overflow)))
      (ok (typep (llm-error-cause c)
                 'llama-cpp:llama-error))
      (ok (eq :runtime (llm-backend-llama-cpp:llama-cpp-error-status c)))
      (ok (search "Unexpected empty grammar stack" (llm-error-message c)))
      (ok (search "Unexpected empty grammar stack" (princ-to-string c))))))

(deftest generate-original-is-the-cause
  (let ((original nil))
    (%with-complete ((lambda (&rest args)
                       (declare (ignore args))
                       (setf original (make-condition 'llama-cpp:llama-error
                                                      :status :invalid
                                                      :message "grammar parse failed"))
                       (error original)))
      (let ((c (%caught (lambda () (generate (%backend) "hi")))))
        (ok (eq original (llm-error-cause c)))))))

(deftest generate-n-ctx-is-context-overflow
  (%with-complete ((%failing-complete :invalid
                                      "llama_stack_complete_ex: prompt longer than n_ctx"))
    (ok (signals (generate (%backend) "hi") 'llm-context-overflow))
    (let ((c (%caught (lambda () (generate (%backend) "hi")))))
      (ok (typep c 'llm-backend-llama-cpp:llama-cpp-context-overflow))
      (ok (eq :context-overflow (llm-retry-class c))))))

(deftest generate-old-abi-is-unsupported
  (%with-complete ((%failing-complete
                    nil "grammar requires libllamastack ABI 2 (rebuild native)"))
    (ok (signals (generate (%backend) "hi") 'llm-unsupported))))

(deftest grammar-paths-translate
  ;; :output schema and tools both go through the grammar-constrained path.
  (%with-complete ((%failing-complete :runtime +grammar-dead-end+))
    (ok (signals (generate (%backend) "hi"
                           :tools (list (list :name "sum" :description "add"
                                              :parameters (let ((h (make-hash-table :test 'equal)))
                                                            (setf (gethash "type" h) "object")
                                                            h))))
                 'llm-backend-llama-cpp:llama-cpp-error))
    (ok (signals (generate (%backend) "hi"
                           :settings (llm-backend-llama-cpp:llama-cpp-settings
                                      :grammar "root ::= \"\\x00\""))
                 'llm-error))))

(deftest stream-error-mid-stream-is-llm-error
  (let ((seen '()))
    (%with-complete ((%failing-complete :runtime +grammar-dead-end+
                                        :tokens '("a" "b")))
      (let ((c (%caught (lambda ()
                          (stream-generate (%backend) "hi"
                                           :on-part (lambda (p) (push p seen)))))))
        (ok (typep c 'llm-backend-llama-cpp:llama-cpp-error))
        (ok (= 2 (length seen)))
        (ok (typep (llm-error-cause c)
                   'llama-cpp:llama-error))))))

(deftest embed-error-is-llm-error
  (%with-complete ((%failing-complete :runtime "unused"))
    (let ((c (%caught (lambda () (embed (%backend) "hi")))))
      (ok (typep c 'llm-backend-llama-cpp:llama-cpp-error))
      (ok (search "llama_decode/encode failed" (llm-error-message c))))))

(deftest llm-errors-pass-through-untouched
  (let ((original (make-condition 'llm-error :message "from a nested call")))
    (%with-complete ((lambda (&rest args)
                       (declare (ignore args))
                       (error original)))
      (ok (eq original (%caught (lambda () (generate (%backend) "hi"))))))))

(deftest use-value-restart
  (%with-complete ((%failing-complete :runtime +grammar-dead-end+))
    (let* ((fallback (make-llm-response :parts (list (make-llm-text-part :text "fallback"))))
           (r (handler-bind ((llm-error (lambda (c) (use-value fallback c))))
                (generate (%backend) "hi"))))
      (ok (eq fallback r)))))

(deftest retry-restart
  (let ((calls 0))
    (%with-complete ((lambda (engine prompt &rest args)
                       (declare (ignore engine args))
                       (if (= 1 (incf calls))
                           (error 'llama-cpp:llama-error :status :runtime
                                                         :message "transient")
                           (values (format nil "ok:~a" prompt) 1 1))))
      (let ((r (handler-bind ((llm-backend-llama-cpp:llama-cpp-error
                                (lambda (c)
                                  (invoke-restart (find-restart 'llm-protocol:retry c)))))
                 (generate (%backend) "hi"))))
        (ok (= 2 calls))
        (ok (equal "ok:hi" (llm-response-text r)))))))

;;; --- native: libllamastack, no model ----------------------------------------

(deftest bad-model-path-is-missing-backend
  (let* ((b (make-instance 'llm-backend-llama-cpp:llama-cpp-backend
                           :model-path "/nonexistent/llm-backend-llama-cpp-9.gguf"))
         (c (%caught (lambda () (generate b "hi")))))
    (ok (typep c 'llm-backend-llama-cpp:llama-cpp-missing-backend))
    (ok (typep c 'llm-missing-backend))
    (ok (typep (llm-error-cause c) 'llama-cpp:llama-error))
    (ok (eq :model-load (llm-backend-llama-cpp:llama-cpp-error-status c)))
    (ok (signals (llm-backend-llama-cpp:ensure-llama-cpp-engine b) 'llm-missing-backend))
    (ok (signals (embed b "hi") 'llm-missing-backend))))

(deftest no-model-path-is-missing-backend
  (if (or (uiop:getenv "LLAMA_MODEL_PATH") (uiop:getenv "LLAMA_CPP_MODEL"))
      (skip "LLAMA_MODEL_PATH / LLAMA_CPP_MODEL is set")
      (let ((c (%caught (lambda ()
                          (generate (make-instance 'llm-backend-llama-cpp:llama-cpp-backend)
                                    "hi")))))
        (ok (typep c 'llm-missing-backend))
        (ok (typep (llm-error-cause c)
                   'llama-cpp:llama-missing-model)))))

;;; --- native: needs a model --------------------------------------------------

(defun %chat-model-path ()
  (let ((p (uiop:getenv "LLAMA_CPP_TEST_CHAT_MODEL")))
    (and p (plusp (length p)) (probe-file p) p)))

(deftest unsatisfiable-grammar-is-llm-error
  (let ((path (%chat-model-path)))
    (if (null path)
        (skip "needs LLAMA_CPP_TEST_CHAT_MODEL (a GGUF)")
        (let ((b (llm-backend-llama-cpp:make-llama-cpp-backend :model-path path)))
          (unwind-protect
               (ok (signals (generate b "The cat"
                                      :settings (llm-backend-llama-cpp:llama-cpp-settings
                                                 :grammar "root ::= \"\\x00\""
                                                 :max-tokens 4))
                            'llm-error))
            (llm-backend-llama-cpp:close-llama-cpp-backend b))))))

(deftest llama-cpp-error-cause-alias
  ;; Deprecated alias (0.2.0, removed in 0.3.0) reads the llm-error slot.
  (let* ((original (make-condition 'llama-cpp:llama-error :status :runtime
                                                          :message "boom"))
         (c (llm-backend-llama-cpp::llama-cpp-llm-error original)))
    (ok (eq original (llm-error-cause c)))
    (ok (eq original (llm-backend-llama-cpp:llama-cpp-error-cause c)))))

(deftest tools-grammar-runs-in-llama-cpp
  ;; #18: llama.cpp takes the {content, tool_calls} grammar, and a reply under
  ;; it parses to text and / or calls of the given tools.
  (let ((path (or (%chat-model-path)
                  (let ((p (uiop:getenv "LLAMA_CPP_TEST_MODEL")))
                    (and p (plusp (length p)) (probe-file p) p)))))
    (if (null path)
        (skip "needs LLAMA_CPP_TEST_CHAT_MODEL or LLAMA_CPP_TEST_MODEL (a GGUF)")
        (let ((b (llm-backend-llama-cpp:make-llama-cpp-backend :model-path path :n-ctx 1024))
              (tools (list (make-llm-tool
                            :name "read"
                            :description "Read a file"
                            :parameters (let ((h (make-hash-table :test 'equal))
                                              (props (make-hash-table :test 'equal))
                                              (s (make-hash-table :test 'equal)))
                                          (setf (gethash "type" s) "string"
                                                (gethash "path" props) s
                                                (gethash "type" h) "object"
                                                (gethash "properties" h) props
                                                (gethash "required" h) #("path"))
                                          h))
                           (make-llm-tool :name "run_tests" :description "Run the tests"))))
          (unwind-protect
               (let ((r (generate b "The tests fail. Find out why."
                                  :tools tools
                                  :settings (llm-backend-llama-cpp:llama-cpp-settings
                                             :max-tokens 400))))
                 (ok (typep r 'llm-response))
                 (ok (every (lambda (c) (member (llm-tool-call-part-name c) '("read" "run_tests")
                                                :test #'string=))
                            (llm-response-tool-calls r))
                     (format nil "finish ~s, parts ~s" (llm-response-finish-reason r)
                             (llm-response-parts r))))
            (llm-backend-llama-cpp:close-llama-cpp-backend b))))))
