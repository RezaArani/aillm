# Changelog

## v1.3.4 - 2026-12-21

### Fixed
- Redis lexical search now escapes remaining FT.SEARCH syntax characters in user tokens, including `<` and `>`.
- User queries may include `<`, `>`, and other punctuation. Lexical search treats those characters as token separators so the surrounding words can still match.
- Hybrid and semantic search fall back to vector results when lexical search fails.

## v1.3.3 - 2026-12-20

### Added
- `LLMContainer.SecurityModel` to override the model used for security checks.
- `LLMContainer.MemoryModel` to override the model used for persistent-memory summarization.
- `LLMContainer.IsQuerySafeWithContext` to run the existing security check with a caller-supplied context.

### Changed
- Security checks use `SecurityModel` when it is set.
- Persistent-memory summarization uses `MemoryModel` when it is set.
- Language detection continues to use `HelperModel`.
- Empty `SecurityModel` and `MemoryModel` values fall back to `HelperModel`, then to the helper or main client model.

### Compatibility
- Existing `LLMContainer` keyed literals keep compiling. The new fields are optional.
- If `SecurityModel` and `MemoryModel` are unset, helper tasks keep the v1.3.2 `HelperModel` behavior.
- If no helper client or model is configured, helper tasks continue to use the main `LLMClient` and its configured model.
- `WithHelperModel` still overrides helper tasks on a single `AskLLM` call, including security checks and memory summarization.
- `WithCustomModel` still affects the user-facing answer call only.
- `IsQuerySafe` remains available and keeps the same return values.
- Helper-model failures are returned to the caller. AILLM does not fall back to the answer model.
- Redis formats, embedding behavior, search ranking, and answer streaming are unchanged.

## v1.3.2 - 2026-12-20

### Added
- `LLMContainer.HelperLLMClient` and `LLMContainer.HelperModel` for internal helper tasks.
- `LLMContainer.WithHelperModel` to override the helper model on a single `AskLLM` call.

### Changed
- Security checks, language detection, and persistent-memory summarization use the helper client/model when configured.
- If no helper client or model is configured, helper tasks continue to use the main `LLMClient` and its configured model.

### Compatibility
- Existing `LLMContainer` and `LLMConfig` keyed literals keep compiling. New helper fields are optional and default to the previous single-model behavior.
- `WithCustomModel` still affects the user-facing answer call only.
- Helper-model failures are returned to the caller. AILLM does not fall back to the answer model.
- Redis formats, embedding behavior, search ranking, and answer streaming are unchanged.

## v1.3.1 - 2026-12-20

### Fixed
- Hybrid and semantic search now convert Redis cosine distance to similarity and normalize lexical scores onto a higher-is-better `[0, 1]` scale before ranking.

## v1.3.0-rc.1 - 2026-12-20

### Migration
- Replaced the custom `github.com/RezaArani/langchaingo` fork with official `github.com/tmc/langchaingo` v0.1.18.
- Minimum Go version is now 1.26.0. The recommended toolchain is go1.26.12.

### Added
- `LLMContainer.AskLLMWithContext`
- `LLMContainer.WithStreamingReasoningFunc`
- `LLMContainer.Close`
- `LLMConfig.MaxTokensField`
- Redis embedding-dimension checks before writes and searches
- Isolated Redis integration tests and CI jobs for race detection, coverage, and Redis

### Changed
- `WithMaxTokens` is now applied. Official OpenAI hosts use `max_completion_tokens`; other hosts default to `max_tokens`.
- Unknown tools, undeclared tools, malformed tool arguments, duplicate tool-call IDs, and exhausted tool-iteration limits now return errors.
- Embedding initialization failures are returned to the caller.
- Empty model responses return an error.
- Negative `EmbeddingDimension` values are rejected.
- Redis URLs percent-encode special characters in usernames and passwords.
- The first in-memory session turn is now stored. Previously the first `AskLLM` call created an empty session record.
- Adding `LLMConfig.MaxTokensField` changes the field count of `LLMConfig`. Unkeyed composite literals must be updated or converted to keyed literals.
- Fallback-language RAG search now uses the same Redis index prefix rules as the primary search path.
- Session language caching is synchronized for concurrent `AskLLM` calls on the same container.
- `AskLLMWithContext` returns immediately when the supplied context is already cancelled.

### Compatibility
- Existing exported type, method, and functional-option names from v1.2.18 remain available.
- Redis key formats, index names, and stored memory layouts are unchanged.
- AILLM does not automatically delete, rebuild, or migrate Redis indexes.
- Identical vector dimensions do not prove that two embedding models are semantically compatible. Existing Redis indexes do not store the embedding provider or model name.
- `LLMContainer` remains copyable by value, matching existing examples. `Close` must be called on the instance that owns the Redis client. Closing a copy closes the shared Redis client without marking the original container closed.
- Live provider compatibility has not been verified in this release candidate. Standard tests use mocks and disposable Redis.

### Known limitations
- Official LangChainGo may return accumulated streaming content after malformed SSE JSON or premature connection termination. AILLM currently reports that result as a successful response, may store the partial assistant text in session memory, and cannot reliably detect incompleteness through the public upstream API.
- A complete tool-call payload received before premature stream termination can still execute.
- Concurrent `Close` and `AskLLM` is unsupported.
- Legacy tool handlers cannot observe request cancellation.
- Prompt-based `IsQuerySafe` checks are guardrails, not authorization.

## v1.2.18
- Optional OpenAI embedding dimension support.
