# llm-backend-llama-cpp

[`llm-protocol`](https://github.com/egao1980/llm-protocol) backend over native [`llama-cpp`](https://github.com/egao1980/llama-cpp) 0.1.6 (`ggml-org/llama.cpp`). Not HTTP.

`generate` / `stream-generate` → `llama_stack_complete` / `_ex` / `_stream`. A lone user turn is still raw text (`generate b "hi"`). Chat turns (`:system`, multi-turn, `:tools`) go through `apply-chat-template`. Extra / slot `:chat-template` is `:auto` (default) | `:none` | `:plain` | `:chatml` | `:llama3`. `:auto` infers from the GGUF path (`qwen` → ChatML, `llama3` → Llama-3 headers) and falls back to `system:` / `user:` / `assistant:` (`:plain`). Raw GGUF Jinja is not parsed — that needs llama-stack ABI 5. Explicit `:chatml` wraps a lone user turn; `:none` never does. With `:tools`, the tool list is merged into the system turn and GBNF-constrains `{name,arguments}` / `{content}` (llama.cpp ABI has no tool API). Extra `:grammar` still wins over `:output` and over tools. `stream-generate` calls `on-part` with each detok `llm-text-part` (and the parsed tool call at the end). `respond` falls back to `generate`. `embed` → `llama_stack_embed` (GGUF families llama.cpp actually loads — `bert`, `qwen3`, …).

Structured output is `:output` (JSON Schema / `schema-protocol` designator) → GBNF. Raw GBNF is backend-local via `extra` or `llama-cpp-settings` — not an `llm-protocol` field.

```lisp
(generate b "Oslo" :output schema)   ; schema → GBNF
(generate b "move"
          :settings (stack-llm-llama-cpp:llama-cpp-settings
                     :grammar "root ::= [a-h] [1-8]"))
(generate b (list (system-turn "Be brief.") (user-turn "hi"))
          :settings (stack-llm-llama-cpp:llama-cpp-settings
                     :chat-template :chatml))
```

`backend-supports-p` reports `:structured-output`, `:grammar`, `:stream`, and `:tools`.

```lisp
(asdf:load-system "llm-backend-llama-cpp")
(let ((b (stack-llm-llama-cpp:make-llama-cpp-backend
          :model-path (uiop:getenv "LLAMA_MODEL_PATH"))))
  (stack-llm:embed-query b "ping"))
```

`LLAMA_MODEL_PATH` fills an omitted `:model-path`. Live embed canary is [`cl-stack-llm-demo`](https://github.com/egao1980/cl-stack-llm-demo) `scripts/smoke-embed.lisp`.

Part of [cl-stack](https://github.com/egao1980/cl-stack).

## Errors

A `llama-cpp:llama-error` never leaves the backend as itself. `generate`,
`stream-generate`, `embed` and `ensure-llama-cpp-engine` resignal it as a
`llama-cpp-error` (an `llm-error`; the original is `llm-error-cause`, llm-protocol
0.9.0; `llama-cpp-error-cause` is a deprecated alias, removed in 0.3.0):
`llama-cpp-missing-backend` (`llm-missing-backend`: no model path, no native
library, model load failed), `llama-cpp-context-overflow`
(`llm-context-overflow`: prompt longer than n_ctx), `llama-cpp-unsupported`
(`llm-unsupported`: libllamastack ABI too old), else `llama-cpp-error`
(grammar dead ends, decode failures). Restarts: `retry`, `use-value`.
Set `LLAMA_CPP_TEST_CHAT_MODEL` to a GGUF to run the model-backed test.

## License

MIT — see [LICENSE](LICENSE).
