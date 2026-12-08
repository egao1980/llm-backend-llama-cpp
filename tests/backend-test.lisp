(in-package #:llm-backend-llama-cpp/tests)

(defun %fake-complete (engine prompt &key max-tokens temperature grammar grammar-root
                       on-token)
  (declare (ignore engine max-tokens temperature))
  (let ((text (if (search "Available tools" prompt)
                  "{\"name\":\"sum\",\"arguments\":{\"a\":1}}"
                  (format nil "ok:~a~@[:~a~]~@[:~a~]" prompt grammar grammar-root))))
    (when on-token
      (loop for i from 0 below (length text)
            until (funcall on-token (string (char text i)))))
    (values text 3 2)))

(defun %fake-embed (engine texts)
  (declare (ignore engine))
  (values (loop for s in texts
                collect (let ((v (make-array 3 :element-type 'single-float
                                             :initial-element 0f0)))
                          (setf (aref v 0) (float (length s) 1f0))
                          v))
          3
          (reduce #'+ texts :key #'length)))

(defmacro %with-fake (&body body)
  `(let ((llm-backend-llama-cpp:*complete-fn* #'%fake-complete)
         (llm-backend-llama-cpp:*embed-fn* #'%fake-embed))
     ,@body))

(defun %backend ()
  (llm-backend-llama-cpp:make-llama-cpp-backend
   :model-path "/models/fake"
   :engine :fake))

(deftest generate-mock
  (%with-fake
    (let* ((b (%backend))
           (r (generate b "hi" :model "local")))
      (ok (equal "ok:hi" (llm-response-text r)))
      (ok (equal "local" (llm-response-model r)))
      (ok (eq :stop (llm-response-finish-reason r)))
      (ok (= 5 (llm-usage-total-tokens (llm-response-usage r)))))))

(deftest generate-keeps-system-turn
  (%with-fake
    (let ((r (generate (%backend)
                       (list (system-turn "Always cite.")
                             (user-turn "hi")))))
      (ok (search "system: Always cite." (llm-response-text r)))
      (ok (search "user: hi" (llm-response-text r))))))

(deftest generate-chatml-settings
  (%with-fake
    (let ((r (generate (%backend)
                       (list (system-turn "Always cite.")
                             (user-turn "hi"))
                       :settings (llm-backend-llama-cpp:llama-cpp-settings
                                  :chat-template :chatml))))
      (ok (search "<|im_start|>system" (llm-response-text r)))
      (ok (search "Always cite." (llm-response-text r)))
      (ok (search "<|im_start|>user" (llm-response-text r))))))

(deftest generate-lone-user-stays-raw
  (%with-fake
    (let ((r (generate (%backend) "hi"
                       :settings (llm-backend-llama-cpp:llama-cpp-settings
                                  :chat-template :auto))))
      (ok (equal "ok:hi" (llm-response-text r))))))

(deftest generate-explicit-chatml-wraps-lone-user
  (%with-fake
    (let ((r (generate (%backend) "hi"
                       :settings (llm-backend-llama-cpp:llama-cpp-settings
                                  :chat-template :chatml))))
      (ok (search "<|im_start|>user" (llm-response-text r)))
      (ok (search "hi<|im_end|>" (llm-response-text r))))))

(deftest generate-infers-qwen-chatml
  (%with-fake
    (let* ((b (llm-backend-llama-cpp:make-llama-cpp-backend
               :model-path "/models/Qwen3.5-2B-Q4_K_M.gguf"
               :engine :fake))
           (r (generate b (list (system-turn "Be brief.")
                                (user-turn "hi")))))
      (ok (search "<|im_start|>system" (llm-response-text r)))
      (ok (search "<|im_start|>assistant" (llm-response-text r))))))

(deftest generate-infers-llama3
  (%with-fake
    (let* ((b (llm-backend-llama-cpp:make-llama-cpp-backend
               :model-path "/models/Meta-Llama-3.1-8B-Instruct.gguf"
               :engine :fake))
           (r (generate b (list (system-turn "Be brief.")
                                (user-turn "hi")))))
      (ok (search "<|start_header_id|>system<|end_header_id|>"
                  (llm-response-text r)))
      (ng (search "<|begin_of_text|>" (llm-response-text r))))))

(deftest list-models
  (let ((models (list-models (%backend))))
    (ok (equal "/models/fake" (llm-model-info-id (first models))))
    (ok (equal "llama.cpp" (llm-model-info-owned-by (first models))))))

(deftest embed-mock
  (%with-fake
    (let* ((b (%backend))
           (r (embed b "hi")))
      (ok (llm-embed-result-p r))
      (ok (equal "/models/fake" (llm-embed-result-model r)))
      (let ((v (llm-embedding-vector (first (llm-embed-result-embeddings r)))))
        (ok (= 3 (length v)))
        (ok (= 2f0 (aref v 0))))
      (ok (= 2 (llm-usage-total-tokens (llm-embed-result-usage r)))))))

(deftest embed-many-and-dimensions
  (%with-fake
    (let* ((r (embed (%backend) '("aa" "bbb") :dimensions 1))
           (embs (llm-embed-result-embeddings r)))
      (ok (= 2 (length embs)))
      (ok (= 1 (length (llm-embedding-vector (first embs)))))
      (ok (= 2f0 (aref (llm-embedding-vector (first embs)) 0)))
      (ok (= 3f0 (aref (llm-embedding-vector (second embs)) 0))))))

(deftest embed-rejects-base64
  (%with-fake
    (ok (signals (embed (%backend) "hi" :encoding-format :base64)
                 'llm-unsupported))))

(deftest catalogue
  (let* ((cat (make-llm-catalogue (%backend)))
         (gen (capability-protocol:get-capability cat :llm-generation)))
    (ok (capability-protocol:capability-supported-p cat :llm-embeddings))
    (ok (capability-protocol:capability-supported-p cat :llm-structured-output))
    (ok (capability-protocol:capability-supported-p cat :llm-tools))
    (ok (find 'capability-protocol:stream-complete
              (capability-protocol:capability-operations gen)
              :key #'capability-protocol:capability-operation-name))))

(deftest supports-grammar
  (let ((b (%backend)))
    (ok (backend-supports-p b :grammar))
    (ok (backend-supports-p b :structured-output))
    (ok (backend-supports-p b :stream))
    (ok (backend-supports-p b :tools))))

(deftest stream-generate-mock
  (%with-fake
    (let* ((seen '())
           (r (stream-generate (%backend) "hi" :model "local"
                               :on-part (lambda (p)
                                          (push (llm-text-part-text p) seen)))))
      (ok (equal "ok:hi" (llm-response-text r)))
      (ok (equal "ok:hi" (apply #'concatenate 'string (reverse seen))))
      (ok (equal "local" (llm-response-model r)))
      (ok (eq :stop (llm-response-finish-reason r))))))

(deftest stream-generate-raw-grammar
  (%with-fake
    (let* ((seen '())
           (r (stream-generate
               (%backend) "hi"
               :settings (llm-backend-llama-cpp:llama-cpp-settings
                          :grammar "root ::= \"x\""
                          :grammar-root "root")
               :on-part (lambda (p)
                          (push (llm-text-part-text p) seen)))))
      (ok (equal "ok:hi:root ::= \"x\":root" (llm-response-text r)))
      (ok (equal "ok:hi:root ::= \"x\":root"
                 (apply #'concatenate 'string (reverse seen)))))))

(deftest generate-raw-grammar
  (%with-fake
    (let* ((b (%backend))
           (r (generate b "hi"
                        :settings (llm-backend-llama-cpp:llama-cpp-settings
                                   :grammar "root ::= \"x\""
                                   :grammar-root "root"))))
      (ok (equal "ok:hi:root ::= \"x\":root" (llm-response-text r))))))

(deftest generate-output-schema-to-grammar
  (%with-fake
    (let* ((schema (%js "type" "object"
                        "properties" (%js "name" (%js "type" "string"))
                        "required" #("name")))
           (r (generate (%backend) "city" :output schema)))
      (ok (search "root ::=" (llm-response-text r)))
      (ok (search "name" (llm-response-text r))))))

(deftest extra-grammar-wins-over-output
  (%with-fake
    (let ((r (generate (%backend) "x"
                       :output (%js "type" "string")
                       :settings (llm-backend-llama-cpp:llama-cpp-settings
                                  :grammar "root ::= \"z\""))))
      (ok (equal "ok:x:root ::= \"z\":root" (llm-response-text r))))))

(deftest generate-tools-mock
  (%with-fake
    (let ((r (generate (%backend) "add"
                       :tools (list (make-llm-tool :name "sum")))))
      (ok (eq :tool-use (llm-response-finish-reason r)))
      (ok (equal "sum" (llm-tool-call-part-name
                        (first (llm-response-tool-calls r)))))
      (ok (search "\"a\":1" (llm-tool-call-part-arguments
                             (first (llm-response-tool-calls r))))))))

(deftest tools-inject-gbnf-and-prompt
  (let ((seen-prompt nil)
        (seen-grammar nil))
    (%with-fake
      (let ((llm-backend-llama-cpp:*complete-fn*
              (lambda (engine prompt &key grammar &allow-other-keys)
                (declare (ignore engine))
                (setf seen-prompt prompt
                      seen-grammar grammar)
                (values "{\"name\":\"sum\",\"arguments\":{}}" 1 1))))
        (generate (%backend) "add"
                  :tools (list (make-llm-tool :name "sum"
                                              :description "add numbers")))
        (ok (search "Available tools" seen-prompt))
        (ok (search "sum" seen-prompt))
        (ok (search "user: add" seen-prompt))
        (ok (search "name" seen-grammar))
        (ok (search "sum" seen-grammar))))))

(deftest extra-grammar-wins-over-tools
  (let ((seen-grammar nil))
    (%with-fake
      (let ((llm-backend-llama-cpp:*complete-fn*
              (lambda (engine prompt &key grammar &allow-other-keys)
                (declare (ignore engine prompt))
                (setf seen-grammar grammar)
                (values "z" 1 1))))
        (generate (%backend) "x"
                  :tools (list (make-llm-tool :name "sum"))
                  :settings (llm-backend-llama-cpp:llama-cpp-settings
                             :grammar "root ::= \"z\""))
        (ok (equal "root ::= \"z\"" seen-grammar))))))

(deftest stream-generate-tools
  (%with-fake
    (let ((r (stream-generate (%backend) "add"
                              :tools (list (make-llm-tool :name "sum")))))
      (ok (eq :tool-use (llm-response-finish-reason r)))
      (ok (equal "sum" (llm-tool-call-part-name
                        (first (llm-response-tool-calls r))))))))

;;; 0.4.0: what an agent loop needs (cl-stack-code's llama-cpp provider).

(defun %capture-complete (reply &optional (box (list nil)))
  "A *COMPLETE-FN* that answers REPLY and records its arguments in BOX's car."
  (lambda (engine prompt &rest args &key on-token &allow-other-keys)
    (declare (ignore engine))
    (setf (car box) (list* :prompt prompt args))
    (when on-token
      (loop for i from 0 below (length reply)
            until (funcall on-token (string (char reply i)))))
    (values reply 5 (length reply))))

(defparameter +think-template+
  "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}<|assistant|><think>
"
  "A chat template whose generation prompt opens a reasoning block.")

(deftest extra-wire-names
  (let ((box (list nil)))
    (%with-fake
      (let ((llm-backend-llama-cpp:*complete-fn* (%capture-complete "ok" box))
            (kwargs (make-hash-table :test 'equal)))
        (setf (gethash "enable_thinking" kwargs) nil)
        (generate (%backend) "hi"
                  :settings (make-llm-settings
                             :extra (list "max_tokens" 7
                                          "chat_template" "{{ messages[0].content }}!{{ enable_thinking }}"
                                          "chat_template_kwargs" kwargs)))
        (ok (eql 7 (getf (car box) :max-tokens)) "max_tokens from extra")
        (ok (equal "hi!False" (getf (car box) :prompt))
            "chat_template and chat_template_kwargs by wire name")))))

(deftest max-tokens-defaults-to-context
  (let ((box (list nil)))
    (%with-fake
      (let ((llm-backend-llama-cpp:*complete-fn* (%capture-complete "ok" box)))
        (generate (llm-backend-llama-cpp:make-llama-cpp-backend
                   :model-path "/models/fake" :engine :fake :n-ctx 4096)
                  "hi")
        (ok (eql 4096 (getf (car box) :max-tokens)))
        (generate (%backend) "hi" :settings '(:max-tokens 9))
        (ok (eql 9 (getf (car box) :max-tokens)))))))

(deftest tools-grammar-uses-each-tools-parameters
  (let ((box (list nil)))
    (%with-fake
      (let ((llm-backend-llama-cpp:*complete-fn*
              (%capture-complete "{\"name\":\"read\",\"arguments\":{\"path\":\"a\"}}" box)))
        (generate (%backend) "go"
                  :tools (list (make-llm-tool
                                :name "read"
                                :parameters (%js "type" "object"
                                                 "properties" (%js "path" (%js "type" "string"))
                                                 "required" #("path")))
                               (make-llm-tool :name "bash")))
        (let ((g (getf (car box) :grammar)))
          (ok (search "\\\"path\\\"" g) "the read tool's parameter is in the grammar")
          (ok (search "\\\"read\\\"" g))
          (ok (search "\\\"bash\\\"" g))
          (ok (search "content" g) "a text reply stays possible"))))))

(deftest tool-call-ids-are-unique
  (%with-fake
    (let* ((tools (list (make-llm-tool :name "sum")))
           (a (first (llm-response-tool-calls (generate (%backend) "add" :tools tools))))
           (b (first (llm-response-tool-calls (generate (%backend) "add" :tools tools)))))
      (ok (string/= (llm-tool-call-part-id a) (llm-tool-call-part-id b))))))

(deftest thinking-before-a-tool-call
  (let ((box (list nil))
        (seen '()))
    (%with-fake
      (let* ((llm-backend-llama-cpp:*complete-fn*
               (%capture-complete
                "I should add.</think>
{\"name\":\"sum\",\"arguments\":{}}" box))
             (r (stream-generate (%backend) "add"
                                 :tools (list (make-llm-tool :name "sum"))
                                 :settings (llm-backend-llama-cpp:llama-cpp-settings
                                            :chat-template +think-template+)
                                 :on-part (lambda (p) (push p seen)))))
        (ok (search "think-root ::= think root" (getf (car box) :grammar))
            "the grammar starts after </think>")
        (ok (equal "think-root" (getf (car box) :grammar-root)))
        (ok (eq :tool-use (llm-response-finish-reason r)))
        (ok (equal "sum" (llm-tool-call-part-name (first (llm-response-tool-calls r)))))
        (ok (equal "I should add."
                   (llm-thinking-part-text (find-if #'llm-thinking-part-p (llm-response-parts r)))))
        (ok (notany #'llm-text-part-p seen) "no raw JSON streams as text")
        (ok (equal "I should add."
                   (apply #'concatenate 'string
                          (mapcar #'llm-thinking-part-text
                                  (remove-if-not #'llm-thinking-part-p (reverse seen))))))
        (ok (find-if #'llm-tool-call-part-p seen))))))

(deftest thinking-then-text-streams
  (let ((seen '()))
    (%with-fake
      (let* ((llm-backend-llama-cpp:*complete-fn*
               (%capture-complete "hmm </thin</think>
Hello"))
             (r (stream-generate (%backend) "hi"
                                 :settings (llm-backend-llama-cpp:llama-cpp-settings
                                            :chat-template +think-template+)
                                 :on-part (lambda (p) (push p seen)))))
        (ok (equal "Hello" (llm-response-text r)))
        (ok (equal "hmm </thin"
                   (apply #'concatenate 'string
                          (mapcar #'llm-thinking-part-text
                                  (remove-if-not #'llm-thinking-part-p (reverse seen))))))
        (ok (equal "Hello"
                   (apply #'concatenate 'string
                          (mapcar #'llm-text-part-text
                                  (remove-if-not #'llm-text-part-p (reverse seen))))))))))

(deftest tools-without-thinking-stream-no-json
  (let ((seen '()))
    (%with-fake
      (let ((r (stream-generate (%backend) "add"
                                :tools (list (make-llm-tool :name "sum"))
                                :on-part (lambda (p) (push p seen)))))
        (ok (eq :tool-use (llm-response-finish-reason r)))
        (ok (= 1 (length seen)))
        (ok (llm-tool-call-part-p (first seen)))))))

(deftest calls-are-serialized
  (let* ((b (%backend))
         (inside 0) (overlap nil)
         (fake (lambda (engine prompt &rest args)
                 (declare (ignore engine prompt args))
                 (when (> (incf inside) 1) (setf overlap t))
                 (sleep 0.05)
                 (decf inside)
                 (values "ok" 1 1)))
         ;; special bindings are per thread: bind in each one
         (threads (loop repeat 4
                        collect (bt:make-thread
                                 (lambda ()
                                   (let ((llm-backend-llama-cpp:*complete-fn* fake))
                                     (generate b "hi")))))))
    (mapc #'bt:join-thread threads)
    (ok (not overlap) "no two completions at once on one backend")))

;;; #18: a reply may carry text and then calls, so a small model that starts
;;; with its plan can still call: {"content": ..., "tool_calls": [...]}.

(defun %grammar-for (tools &optional tool-choice)
  (let ((box (list nil)))
    (%with-fake
      (let ((llm-backend-llama-cpp:*complete-fn* (%capture-complete "{\"content\":\"x\"}" box)))
        (generate (%backend) "go" :tools tools :tool-choice tool-choice)
        (getf (car box) :grammar)))))

(deftest tools-grammar-allows-text-then-calls
  (let ((g (%grammar-for (list (make-llm-tool :name "sum") (make-llm-tool :name "bash")))))
    (ok (search "tool_calls" g) "the grammar has a calls list")
    ;; the object with both: the text comes first, so narration can lead to calls
    (let ((rule (find-if (lambda (line)
                           (and (search "-content-kv" line) (search "-tool-calls-kv" line)))
                         (uiop:split-string g :separator '(#\Newline)))))
      (ok rule "one object holds content and tool_calls")
      (ok (and rule (< (search "-content-kv" rule) (search "-tool-calls-kv" rule)))
          "content before tool_calls"))))

(deftest tools-required-grammar-has-no-text-only-reply
  (let* ((tools (list (make-llm-tool :name "sum")))
         (auto (llm-backend-llama-cpp::%tools-output-schema tools :auto))
         (required (llm-backend-llama-cpp::%tools-output-schema tools :required)))
    (flet ((alts (s) (coerce (gethash "anyOf" s) 'list))
           (requires (o) (coerce (gethash "required" o) 'list)))
      (ok (= 3 (length (alts auto))))
      (ok (= 2 (length (alts required))))
      (ok (find '("content") (alts auto) :key #'requires :test #'equal))
      (ok (notany (lambda (o) (equal '("content") (requires o))) (alts required))))))

(deftest text-then-calls-reply-parses-to-parts
  (%with-fake
    (let* ((llm-backend-llama-cpp:*complete-fn*
             (%capture-complete "{\"content\": \"Running tests\", \"tool_calls\": [{\"name\": \"sum\", \"arguments\": {\"a\": 1}}, {\"name\": \"bash\", \"arguments\": {}}]}"))
           (r (generate (%backend) "go" :tools (list (make-llm-tool :name "sum")
                                                     (make-llm-tool :name "bash"))))
           (calls (llm-response-tool-calls r)))
      (ok (eq :tool-use (llm-response-finish-reason r)))
      (ok (equal "Running tests" (llm-response-text r)))
      (ok (equal '("sum" "bash") (mapcar #'llm-tool-call-part-name calls)))
      (ok (search "\"a\":1" (llm-tool-call-part-arguments (first calls))))
      (ok (equal "{}" (llm-tool-call-part-arguments (second calls))))
      (ok (string/= (llm-tool-call-part-id (first calls)) (llm-tool-call-part-id (second calls))))
      (ok (llm-text-part-p (first (llm-response-parts r))) "text first"))))

(deftest calls-only-reply-parses
  (%with-fake
    (let* ((llm-backend-llama-cpp:*complete-fn*
             (%capture-complete "{\"tool_calls\":[{\"name\":\"sum\",\"arguments\":{\"a\":2}}]}"))
           (r (generate (%backend) "go" :tools (list (make-llm-tool :name "sum")))))
      (ok (eq :tool-use (llm-response-finish-reason r)))
      (ok (= 1 (length (llm-response-tool-calls r))))
      (ok (notany #'llm-text-part-p (llm-response-parts r))))))

(deftest stream-text-then-calls
  (let ((seen '()))
    (%with-fake
      (let* ((llm-backend-llama-cpp:*complete-fn*
               (%capture-complete "{\"content\":\"ok\",\"tool_calls\":[{\"name\":\"sum\",\"arguments\":{}}]}"))
             (r (stream-generate (%backend) "go" :tools (list (make-llm-tool :name "sum"))
                                 :on-part (lambda (p) (push p seen)))))
        (setf seen (reverse seen))
        (ok (eq :tool-use (llm-response-finish-reason r)))
        (ok (and (llm-text-part-p (first seen)) (equal "ok" (llm-text-part-text (first seen)))))
        (ok (llm-tool-call-part-p (second seen)))))))

;;; #20: the context window is the engine's n-ctx.

(deftest context-window-is-n-ctx
  (ok (eql 8192 (context-window
                 (llm-backend-llama-cpp:make-llama-cpp-backend :model-path "/m" :n-ctx 8192)
                 nil)))
  (ok (eql 2048 (context-window
                 (llm-backend-llama-cpp:make-llama-cpp-backend :model-path "/m")
                 "/m"))
      "the default n-ctx the engine loads with"))
