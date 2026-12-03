(defpackage #:llm-backend-llama-cpp
  (:use #:cl #:llm-protocol)
  (:nicknames #:stack-llm-llama-cpp)
  (:export #:llama-cpp-backend
           #:make-llama-cpp-backend
           #:use-llama-cpp-backend
           #:llama-cpp-model-path
           #:llama-cpp-engine
           #:llama-cpp-chat-template
           #:ensure-llama-cpp-engine
           #:close-llama-cpp-backend
           #:llama-cpp-settings
           #:apply-chat-template
           #:infer-chat-template
           #:render-jinja-chat-template
           #:chat-template-messages
           #:chat-template-tools
           #:make-chat-template-environment
           #:*chat-template-limits*
           #:use-heuristic-template
           #:json-schema-to-gbnf
           #:*complete-fn*
           #:*embed-fn*
           ;; conditions
           #:llama-cpp-error
           #:llama-cpp-error-cause        ; deprecated 0.2.0: llm-error-cause
           #:llama-cpp-error-status
           #:llama-cpp-missing-backend
           #:llama-cpp-context-overflow
           #:llama-cpp-unsupported
           #:llama-cpp-template-error
           #:llama-cpp-template-missing
           #:call-with-llama-cpp-errors
           #:with-llama-cpp-errors))

(in-package #:llm-backend-llama-cpp)
