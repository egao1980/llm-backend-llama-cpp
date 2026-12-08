# llm-backend-llama-cpp

[`llm-protocol`](https://github.com/egao1980/llm-protocol) backend over native [`llama-cpp`](https://github.com/egao1980/llama-cpp) 0.2.4 (`ggml-org/llama.cpp`). Not HTTP.

`generate` / `stream-generate` → `llama_stack_complete` / `_ex` / `_stream`. Turns go through a chat template, chosen by extra / slot `:chat-template` (see [Chat templates](#chat-templates)). With `:tools`, GBNF constrains the reply to `{content, tool_calls}` / `{tool_calls}` / `{content}` (the llama.cpp ABI has no tool API). Extra `:grammar` still wins over `:output` and over tools. `stream-generate` calls `on-part` with each detok `llm-text-part` (and the parsed tool call at the end). `respond` falls back to `generate`. `embed` → `llama_stack_embed` (GGUF families llama.cpp actually loads — `bert`, `qwen3`, …).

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

## Agent loops (0.4.0)

- **Extras by wire name.** `llm-settings-extra` keys are read as keywords (`:chat-template-kwargs`) or wire names (`"chat_template_kwargs"`, `"max_tokens"`, `"chat_template"`, `"grammar"`), so a `modelParams`-style plist works as written.
- **Max tokens.** The settings' `max-tokens`, else extra `max_tokens`, else the context size (generation stops at end-of-generation or a full context). 0.3 cut every reply without `max-tokens` at 32 tokens.
- **Tool grammar per tool.** With `:tools` the reply is `{"content": ..., "tool_calls": [...]}` (text, then one or more calls), `{"tool_calls": [...]}`, or `{"content": ...}` (not with `:tool-choice :required`). Each call is `{"name": <tool>, "arguments": <that tool's parameters schema>}`. Text and calls in one reply let a small model that starts with its plan still call (0.4.1, #18). A parameters schema the GBNF converter does not cover falls back to any object for that tool. The older single `{name, arguments}` reply still parses.
- **Streaming with tools.** Nothing of the JSON reply streams as text: `on-part` gets the thinking parts as they come and the parsed text part and tool calls at the end. Tool call ids are unique (`call_…`).
- **One call at a time.** A backend holds a lock around loading, `generate`, `stream-generate`, `embed` and `close-llama-cpp-backend` (a `llama_context` is not thread safe), so threads may share one backend (new dependency: bordeaux-threads).
- **Thinking.** When the rendered prompt ends inside an open `<think>` (Nemotron, Qwen3 with `enable_thinking`), the model may reason up to `</think>` before any grammar (tools, `:output`) applies; the reasoning is an `llm-thinking-part` (streamed as thinking parts), the rest the reply. `(:chat-template-kwargs (:enable-thinking nil))` turns it off where the template supports it.
- **Context window.** `llm:context-window` returns the `:n-ctx` the engine loads with (default 2048) (0.4.2, #20).
- **Grammar literals are JSON.** `const` / `enum` values in a schema are written by json-protocol, so reals are `1.5` and `false` is `false` (0.4.2, #8).

## Chat templates

`:chat-template` (backend slot, or `llama-cpp-settings :chat-template`) is one of:

| Value | Prompt |
|-------|--------|
| `:auto` (default) | the model's own template from the GGUF when it has one; otherwise the heuristic below |
| `:gguf`, `'(:gguf "tool_use")` | the GGUF's (named) template; a model without it signals `llama-cpp-template-missing` |
| a Jinja string | that template |
| `:chatml`, `:llama3`, `:plain`, `:none` | the hand-written family formats |

The heuristic (`:auto` without a GGUF template): a lone user turn without tools is sent as raw text, otherwise the family comes from the model path (`qwen` → ChatML, `llama3` → Llama-3 headers, else `system:` / `user:` / `assistant:`) and the tool list is merged into the system turn.

**0.3.0 changes `:auto`'s output for models whose GGUF has a chat template**: the prompt is now that template rendered as transformers' `apply_chat_template` renders it, where 0.2 sent a guessed format (and a lone user turn as raw text). The new prompt is the one the model was trained on. Pass `:chat-template :none` (or a family) to get the old behaviour.

Templates are rendered by [template-backend-jinja](https://github.com/egao1980/template-backend-jinja)'s `:hf-chat` environment, which matches transformers byte for byte. The context is what transformers passes: `messages`, `tools`, `add_generation_prompt` (true), `bos_token` / `eos_token` (from the vocabulary, llama-cpp's `model-bos-token` / `model-eos-token`), plus `llama-cpp-settings :chat-template-kwargs` (`'(:enable-thinking nil)` → `enable_thinking`). As in llama.cpp, a BOS the template writes first is dropped when the tokenizer adds one itself.

Turns map to transformers' messages: `:system` / `:user` → `{role, content}`; `:assistant` → `{role, content, reasoning_content (thinking), tool_calls: [{id, type: "function", function: {name, arguments}}]}` with the arguments decoded to an object; each tool result → `{role: "tool", tool_call_id, name, content}` (the name comes from the matching tool call when the result has none). Tools → `{type: "function", function: {name, description, parameters}}`. `chat-template-messages`, `chat-template-tools` and `render-jinja-chat-template` are exported.

A GGUF template is untrusted input: it renders under template-protocol's `:untrusted` profile with template-backend-jinja's default limits (`template-backend-jinja:*default-limits*`: loop iterations, recursion, output and value size, integer digits). To change them, bind `*chat-template-limits*` (default `nil`) to a plist such as `'(:output-size 4000000)`, or pass `:limits` to `render-jinja-chat-template`; its keys replace the defaults key by key for each render. A template that fails (syntax, render error, its own `raise_exception`, a limit) signals `llama-cpp-template-error`, an `llm-error` whose `llm-error-cause` is the template-protocol condition. Restarts: `use-heuristic-template` (the function of that name invokes it) and `use-value` (a prompt string).

```lisp
(handler-bind ((llama-cpp-template-error #'use-heuristic-template))
  (generate b turns))
```

**0.3.1**: `*chat-template-limits*` defaults to `nil`, so the template-backend-jinja 0.2.0 defaults apply (output size 16M characters where 0.3.0 capped it at 4M; value size and integer digits are now limited too).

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
Model-backed tests: `LLAMA_CPP_TEST_MODEL` (stories260K, no chat template; CI fetches it) and `LLAMA_CPP_TEST_CHAT_MODEL` (SmolLM2-135M-Instruct, local only); each skips when unset. The expected template outputs in `tests/jinja-cases.sexp` come from transformers via `tools/gen_chat_template_cases.py`; the tests never run Python. The chat templates in `tests/templates/` keep their Apache-2.0 licence (`tests/templates/NOTICE`).

## License

MIT — see [LICENSE](LICENSE).
