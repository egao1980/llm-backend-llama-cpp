(defsystem "llm-backend-llama-cpp"
  :version "0.4.2"
  :description "llm-protocol backend over llama-cpp (ggml-org/llama.cpp)"
  :author "Nikolai Matiushev"
  :license "MIT"
  :depends-on ((:version "llm-protocol" "0.9.0")
               ;; 0.3.0: whole UTF-8 stream pieces, non-local exit from :on-token
               (:version "llama-cpp" "0.3.0")
               (:version "template-backend-jinja" "0.2.0")
               (:version "template-protocol" "0.2.4")
               "json-protocol"
               "json-backend-jzon"
               ;; 0.4.0: one call at a time on the engine
               "bordeaux-threads")
  :properties
  (:cl-repo
   (:ci (:with ("capability-protocol"))))
  :serial t
  :pathname "src"
  :components ((:file "package")
               (:file "conditions")
               (:file "grammar")
               (:file "chat-template")
               (:file "jinja-template")
               (:file "backend"))
  :in-order-to ((test-op (test-op "llm-backend-llama-cpp/tests"))))

(defsystem "llm-backend-llama-cpp/tests"
  :depends-on ("llm-backend-llama-cpp" "llm-protocol/capability"
               (:version "rove" "0.15.1") (:version "rove-fixtures" "0.1.2"))
  :pathname "tests"
  :serial t
  :components ((:file "package")
               (:file "grammar-test")
               (:file "chat-template-test")
               (:file "backend-test")
               (:file "jinja-template-test")
               (:file "errors-test"))
  :perform (test-op (o c)
             (unless (symbol-call :rove :run c)
               (error "tests failed for ~A" (component-name c)))))
