# Migrating to AILLM v1.3.0-rc.1

## Required changes

1. Build with Go 1.26.0 or later. Go 1.26.12 is the verified toolchain.
2. Remove any `replace` directive that points `github.com/tmc/langchaingo` at `github.com/RezaArani/langchaingo`.
3. Rebuild dependent applications. No public type or method from v1.2.18 was removed.
4. Convert unkeyed `LLMConfig{...}` literals to keyed literals. `LLMConfig` now includes `MaxTokensField`.

## Behavior changes to review

- `WithMaxTokens` now changes the provider request. If a compatible host requires a specific field, set `LLMConfig.MaxTokensField`.
- Tool execution now fails when the model requests an unknown, undeclared, or duplicate tool call.
- Reaching `WithMaxToolCallIteration` while the model still requests tools returns an error.
- Embedding or search against an existing Redis index with a different vector size returns an error. Rebuild that index yourself if the embedding configuration changed.
- Fallback-language search now queries the same index naming scheme as the original request, using `FallbackLanguage`.
- Changing the embedding model can require reindexing even when the vector dimension stays the same. Redis indexes currently store dimension, not provider or model identity.
- `Close()` releases the container Redis client. Create a new container or call `Init()` again before reuse.
- `LLMContainer` is still copied by value in existing call patterns. Call `Close` on the original container, not on a copy.
- Tool handlers still use `func(interface{}) (string, error)` and cannot observe request cancellation.
- Streaming uses official LangChainGo. Malformed SSE JSON can be skipped, and premature connection termination can return partial content as a successful response.

## Redis

Existing key prefixes, index names, metadata, and memory records remain compatible when the embedding dimension and embedding model are unchanged.

Do not point automated tests at production Redis. Use the disposable environment in `testdata/redis`.

## Security

Prompt-based `IsQuerySafe` checks are guardrails only. Applications remain responsible for authorization, permission checks, and approval of side-effecting tools.

## Validation status

This release candidate was validated with mocked providers and disposable Redis Stack. Live OpenAI, DeepInfra, OpenRouter, and Ollama checks remain opt-in and were not executed without credentials.
