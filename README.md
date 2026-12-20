# **Golang RAG/LLM framework with Memory and Transcriber - All-in-One Platform**
  

This project is an easy to use **RAG (Retrieval-Augmented Generation)** system that combines an **LLM client with memory**, **text embedding**, and **document transcription** in a single easy-to-configure platform framework over the official [LangChain Go](https://github.com/tmc/langchaingo) library.

It supports **Ollama**, **OpenAI**, and **OpenAI-compatible** HTTP APIs such as DeepInfra. Compatibility depends on the provider implementing the endpoints and streaming format used by the selected client.

**Minimum Go version:** 1.26.0. Use Go 1.26.12 or a later 1.26 patch when building.

  

## **Features**
 

1.  **LLM Client - Sync and Stream with High Compatibility**

- Supports both synchronous and streaming interactions with LLMs.

- Compatible with **Ollama**, **OpenAI**, and OpenAI-compatible providers that implement chat completions, embeddings, and SSE streaming.

  

2.  **Text Embedding & Similarity Search**

- Efficient document embedding and retrieval using **Cosine Similarity** and **K-Nearest Neighbors (KNN)**.

- Powered by **Redis Vector Store** for fast lookups.

- **Advanced Hybrid Search** combining vector and lexical search for improved accuracy.

- **Multiple Search Algorithms** including semantic, lexical, and hybrid search with configurable weights.


3.  **Document Transcription and Image description generation**
- Internet content downloader
- Processes files such as PDFs, Word, Excel, and HTML using **Apache Tika**.
- Extracts structured data, including OCR-based transcription for scanned documents.
- Ability to call multimodal models for describing images.
  

4.  **Multilingual Support**

- Process and analyze content in multiple languages with AI-powered detection and response customization.

  

5.  **Memory Management**

- Leverages Redis and efficient text processing pipelines to scale with large datasets.
- **Memory Summarization** for condensing long conversation histories.
- Vector search for retrieving relevant past interactions.

6.  **Tool Calling & Function Integration**

- **Smart Tool Execution** with automatic vector search bypass when tools are available.
- **Intelligent Fallback** to RAG/vector search when no tools can handle the query.
- **Security-First Approach** maintaining all security checks during tool operations.
- **Performance Optimized** reducing unnecessary computation and token usage during tool calls.

  

## **Configuration**
Configure environment variables in `.env` file:
```env
APITOKEN=your-openai-api-token //not mandatory for Ollama
REDIS_HOST=localhost:6379
REDIS_USERNAME=your_redis_username //optional, for Redis ACL
REDIS_PASSWORD=your_redis_password
TIKA_URL=http://localhost:9998/tika //not mandatory for text, html or multimodal model usage and should be used just for PDF,MS-Word, MS-Excel & ...
```

### Embedding dimension
OpenAI-compatible embedding providers can request a custom vector size through `LLMConfig.EmbeddingDimension`. Leave the field unset or `0` to keep the provider/model default. When a value is set, embedding requests include `"dimensions": <n>`. Chat/completions are unchanged.

```go
embeddingClient := &aillm.OpenAIController{
	Config: aillm.LLMConfig{
		Apiurl:             "https://api.openai.com/v1",
		AiModel:            "text-embedding-3-small",
		APIToken:           "your-openai-api-token",
		EmbeddingDimension: 256, // optional; 0 uses the model default
	},
}
```

If you change the embedding dimension, rebuild the Redis/vector indexes. Existing stored vectors keep the previous size and will not match newly generated embeddings. AILLM now compares the current embedding length with an existing index dimension and returns an error instead of writing or searching mixed vectors. AILLM does not automatically delete, rebuild, or migrate Redis indexes.

Identical vector dimensions do not guarantee semantic compatibility between embedding models. Existing Redis indexes store vector dimension, not the embedding provider or model name. Changing the embedding model can require reindexing even when dimensions remain unchanged.

Negative `EmbeddingDimension` values are rejected. A zero value omits the `dimensions` parameter.

### OpenAI-compatible providers
`OpenAIController` is the shared client for OpenAI and OpenAI-compatible hosts. Set `LLMConfig.Apiurl` to the provider base URL, `APIToken` to the provider key, and `AiModel` to the chat or embedding model. Chat and embedding models can be configured independently by using two controller instances, as shown in `examples/22.DeepInfra`.

Empty `Apiurl` keeps the default OpenAI base URL. Custom base URLs are passed through to LangChainGo. Streaming uses the official LangChainGo SSE parser, which ignores comment lines that begin with `:`.

Official LangChainGo may skip malformed SSE JSON and may return accumulated content if the stream ends before `[DONE]`. AILLM currently treats that accumulated content as a successful response. Applications that require complete generations should treat streaming completions as provider-dependent and should not assume AILLM can detect every truncated stream through the public upstream API.

Not every OpenAI-compatible provider implements every OpenAI parameter. When `WithMaxTokens` is used, official OpenAI hosts receive `max_completion_tokens` and other hosts default to `max_tokens`. Set `LLMConfig.MaxTokensField` to `max_tokens` or `max_completion_tokens` when a provider needs an explicit field.

### Helper model for internal tasks
`LLMContainer` can use a separate model for internal helper tasks: security checks, language detection, and persistent-memory summarization. The user-facing answer still uses `LLMClient`, unless the caller sets `WithCustomModel`.

If `HelperLLMClient`, `HelperModel`, `SecurityModel`, and `MemoryModel` are unset, helper tasks keep using the main `LLMClient` and its configured model. That preserves existing behavior.

```go
answerClient := &aillm.OpenAIController{
	Config: aillm.LLMConfig{
		Apiurl:   "https://api.deepinfra.com/v1/openai",
		AiModel:  "deepseek-ai/DeepSeek-R1",
		APIToken: "your-deepinfra-api-token",
	},
}
helperClient := &aillm.OpenAIController{
	Config: aillm.LLMConfig{
		Apiurl:   "https://api.deepinfra.com/v1/openai",
		AiModel:  "meta-llama/Meta-Llama-3.1-8B-Instruct",
		APIToken: "your-deepinfra-api-token",
	},
}
embeddingClient := &aillm.OpenAIController{
	Config: aillm.LLMConfig{
		Apiurl:   "https://api.deepinfra.com/v1/openai",
		AiModel:  "Qwen/Qwen3-Embedding-8B",
		APIToken: "your-deepinfra-api-token",
	},
}

llm := aillm.LLMContainer{
	LLMClient:       answerClient,
	HelperLLMClient: helperClient, // optional dedicated helper client
	HelperModel:     "meta-llama/Meta-Llama-3.1-8B-Instruct", // optional model-name override
	SecurityModel:   "meta-llama/Meta-Llama-3.1-8B-Instruct", // optional security-check model
	MemoryModel:     "meta-llama/Meta-Llama-3.1-8B-Instruct", // optional memory-summarization model
	Embedder:        embeddingClient,
}
```

`HelperModel` can also be set without a second client. In that case helper tasks reuse `LLMClient` and send the helper model name on those requests. This works with OpenAI-compatible providers, including DeepInfra, so a smaller non-reasoning chat model can handle helper tasks while the answer model remains a larger reasoning model.

`SecurityModel` and `MemoryModel` are optional per-task overrides. When `SecurityModel` is set, security checks use that model name. When `MemoryModel` is set, persistent-memory summarization uses that model name. Language detection continues to use `HelperModel`. Empty `SecurityModel` or `MemoryModel` values fall back to `HelperModel`, then to the helper or main client model.

Model selection for security checks and memory summarization is:

1. `WithHelperModel` on the current `AskLLM` call
2. `SecurityModel` or `MemoryModel`
3. `HelperModel`
4. The helper client model, or the main `LLMClient` model when no helper client is set

`IsQuerySafe` and `IsQuerySafeWithContext` use the same security-model fallback. They do not take a per-call `WithHelperModel` value. Use `IsQuerySafeWithContext` when cancellation or deadlines are required.

`WithCustomModel` continues to override the answer call only. Use `WithHelperModel` when a single `AskLLM` call needs a different helper model. If a helper-model call fails, AILLM returns that error and does not fall back to the answer model.



## **Usage**

  
Refer to the [examples](https://github.com/RezaArani/aillm/tree/master/examples) folder in the repository for more details. Below is a simple usage example:



  

```go
package main

import (
	"context"
	"fmt"
	"log"

	aillm "github.com/RezaArani/aillm/controller"
)

func main() {
	log.Println("Testing aillm framework:")
	// locally hosted ollama
	llmclient := &aillm.OllamaController{
		Config: aillm.LLMConfig{
			Apiurl:  "http://127.0.0.1:11434",
			AiModel: "llama3.1",
		},
	}
	// Create an LLM instance with OllamaClient
	llm := aillm.LLMContainer{
		Embedder:  llmclient,
		LLMClient: llmclient,
		RedisClient: aillm.RedisClient{
			Host: "localhost:6379",
		},
	}
	
	llm.Init()
	// asking question without context
	askKLLM(llm, "What is SemMapas?")
	// let's embed some data
	log.Println("Embedding:")
	embedd(llm)
	
	// Time for asking some questions
	askKLLM(llm, "What is SemMapas?")
	askKLLM(llm, "Where did it launched?")
	// Now removing embedded data and asking the same question, result should be I'm unable to provide a specific location regarding the launch of SemMapas as I don't have sufficient information on this topic.
	llm.RemoveEmbedding("")
	// Asking the same question again
	
}

func askKLLM(llm aillm.LLMContainer,query string) {
	log.Println("LLM Reply to " + query + ":")
	_, err := llm.AskLLM(query, llm.WithStreamingFunc(print))
 	if err != nil {
		log.Fatal(err)
	}
}
 
func embedd(llm aillm.LLMContainer) {
	// Text Embedding
	contents := aillm.LLMEmbeddingContent{
		Text: enRawText,
	}
	llm.EmbeddText("", contents)
}

func print(ctx context.Context, chunk []byte) error {
	fmt.Print(string(chunk))
	return nil
}

const enRawText = `Welcome to SemMapas, your strategic partner in enhancing local engagement and tourism development. Designed specifically for businesses and municipalities, SemMapas offers a powerful platform to connect with residents and visitors alike, driving growth and prosperity in your community.
With SemMapas, you can effortlessly map out venues, highlight points of interest, and provide real-time updates to ensure smooth navigation for attendees. Our user-friendly interface and customizable options make it easy to tailor the experience to your specific event or business requirements.
Our platform goes beyond traditional mapping services, offering a comprehensive suite of features tailored to meet the diverse needs of event organizers and businesses alike. From tourism guides to event navigation, SemMapas empowers you to create immersive experiences that captivate your audience and enhance their journey.
Our project has been launched since 2023 in Portugal.
`
```

## **Advanced Search Usage**

The framework now supports multiple search algorithms for improved accuracy:

```go
// Traditional vector search
result, err := llm.AskLLM("machine learning", llm.WithSimilaritySearch())

// Hybrid search for better accuracy (recommended)
result, err := llm.AskLLM("machine learning", llm.WithHybridSearch())

// Lexical search for exact keyword matching
result, err := llm.AskLLM("machine learning", llm.WithLexicalSearch())

// Semantic search (auto-optimized)
result, err := llm.AskLLM("machine learning", llm.WithSemanticSearch())
```

## **Tool Calling Example**

The framework supports intelligent tool calling with automatic fallback to vector search:

```go
package main

import (
	"context"
	"fmt"
	"log"

	aillm "github.com/RezaArani/aillm/controller"
	"github.com/tmc/langchaingo/llms"
)

func main() {
	// Initialize LLM client
	llmclient := &aillm.OpenAIController{
		Config: aillm.LLMConfig{
			Apiurl:   "https://api.openai.com/v1",
			AiModel:  "gpt-4o",
			APIToken: "your-openai-api-token",
		},
	}
	
	llm := aillm.LLMContainer{
		LLMClient: llmclient,
		Embedder:  llmclient,
		RedisClient: aillm.RedisClient{
			Host: "localhost:6379",
		},
	}
	
	llm.Init()
	
	// Define tools
	weatherTool := llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        "get_weather",
			Description: "Get current weather for a location",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"location": map[string]any{"type": "string"},
				},
				"required": []string{"location"},
			},
		},
	}

	// Tools will be used if applicable, otherwise falls back to RAG
	result, err := llm.AskLLM(
		"What's the weather like in Tokyo?",
		llm.WithTools(aillm.AillmTools{
			Tools: []llms.Tool{weatherTool},
			Handlers: map[string]func(interface{}) (string, error){
				"get_weather": handleWeatherRequest,
			},
		}),
	)
	
	if err != nil {
		log.Fatal(err)
	}
	
	fmt.Println("Response:", result.Response.Choices[0].Content)
}

func handleWeatherRequest(params interface{}) (string, error) {
	// Tool implementation
	return "Sunny, 25°C in Tokyo", nil
}
```

## **Image Description Example**

```go
package main

import (
	"fmt"
	"log"

	aillm "github.com/RezaArani/aillm/controller"
)

func main() {
	// Initialize with a vision-capable model
	llmclient := &aillm.OpenAIController{
		Config: aillm.LLMConfig{
			Apiurl:   "https://api.openai.com/v1",
			AiModel:  "gpt-4o",
			APIToken: "your-openai-api-token",
		},
	}
	
	llm := aillm.LLMContainer{
		VisionClient: llmclient,
	}
	
	llm.Init()
	
	// Describe an image from a file
	response, err := llm.DescribeImageFromFile("path/to/your/image.jpg", "What can you see in this image?")
	if err != nil {
		log.Fatalf("Error: %v", err)
	}
	
	fmt.Println("Image Description:", response.Choices[0].Message.Content)
}
```

## **Security limitations**
- Query safety checks are prompt-based guardrails. They are not a substitute for deterministic authorization.
- Tool handlers execute only when the tool is declared and a matching handler is registered. Model-generated tool requests are not treated as trusted commands.
- A registered handler is not an authorization mechanism. Downstream applications must enforce permissions and approve side-effecting actions.
- Retrieved documents are inserted into the prompt as context and can still contain prompt-injection text.
- Redis credentials in connection URLs are encoded, but Redis passwords and API tokens must still be kept out of logs.
- `AskLLM` uses `context.Background()`. Use `AskLLMWithContext` when cancellation or deadlines are required.
- `IsQuerySafe` uses `context.Background()`. Use `IsQuerySafeWithContext` when cancellation or deadlines are required.
- Legacy tool handlers use `func(interface{}) (string, error)` and cannot observe context cancellation.
- Call `Close` only after in-flight work has stopped. Concurrent `Close` and `AskLLM` is not supported.
- `LLMContainer` is copied by value in existing examples. Call `Close` on the original container. Closing a copy closes the shared Redis client.
- Live provider compatibility has not been verified for this release candidate. Standard tests use mocks and disposable Redis.

## **Testing**
Unit tests use `httptest` servers and mocked LLM responses. They do not call paid providers.

Real-provider checks are opt-in and must use environment variables such as `APITOKEN`, `DEEPINFRA_API_KEY`, `OPENAIAPITOKEN`, and `REDIS_HOST`. Redis integration tests require an isolated Redis Stack instance and are not part of the default unit-test run. See `testdata/redis/README.md`.

## **TODO**
- Implement **parallelism** to optimize processing efficiency.
- Enhance the chatbot integration by supporting additional LLM models.
- Dockerized version with Reset Service and Websocket web server.

### 📢 Recent Updates in v1.3.3
* **Independent helper models** - `SecurityModel` and `MemoryModel` can override the model used for security checks and memory summarization
* **Helper fallback preserved** - Empty `SecurityModel` and `MemoryModel` values still use `HelperModel`, then the helper or main client model
* **Context-aware safety check** - `IsQuerySafeWithContext` runs the same prompt-based security check with a caller-supplied context

### 📢 Recent Updates in v1.3.2
* **Helper model** - `HelperLLMClient`, `HelperModel`, and `WithHelperModel` let security checks, language detection, and memory summarization run on a smaller model while answers keep using the main or custom answer model
* **Default preserved** - If no helper model is configured, helper tasks still use the main `LLMClient`

### 📢 Recent Updates in v1.3.0-rc.1
* **Official LangChainGo** - Migrated from the custom `github.com/RezaArani/langchaingo` fork to `github.com/tmc/langchaingo` v0.1.18
* **Go 1.26** - Minimum Go version is now 1.26.0, with toolchain go1.26.12
* **DeepInfra streaming** - SSE comments such as `: ping`, `: keep-alive`, and `: OPENROUTER PROCESSING` are ignored by the official upstream parser
* **Reliability fixes** - Embedding initialization errors, empty model responses, malformed tool arguments, and tool iteration limits are now returned to the caller
* **Dimension protection** - Existing Redis indexes are checked against newly generated embedding lengths before writes or searches
* **Additive APIs** - `AskLLMWithContext`, `WithStreamingReasoningFunc`, `Close`, and `LLMConfig.MaxTokensField` were added without removing existing public API names
* **Compatibility notes** - Unkeyed `LLMConfig` literals, `Close` ownership, embedding-model reindexing, and upstream streaming truncation are documented in `MIGRATION.md`

### 📢 Recent Updates in v1.2.18
* **Optional embedding dimension** - `LLMConfig.EmbeddingDimension` lets OpenAI-compatible providers request a custom vector size through the `dimensions` parameter
* **Provider default preserved** - A zero or unset value omits `dimensions` and keeps the model default
* **Index rebuild note** - Changing the embedding dimension requires rebuilding Redis/vector indexes

### 📢 Recent Updates in v1.2.17
* **Redis ACL username** - Optional `RedisClient.Username` and `REDIS_USERNAME` support for Redis connections
* **Password-only compatibility** - Existing host/password Redis setups keep the previous `redis://:password@host` connection format

### 📢 Recent Updates in v1.2.16
* **OpenAI-compatible embedding init** - `InitEmbedding()` now passes the configured API base URL and embedding model, so providers such as DeepInfra use the configured host and embedding model
* **DeepInfra example** - Added `examples/22.DeepInfra` showing chat and embeddings against the DeepInfra OpenAI-compatible API
* **Backward Compatibility** - Existing OpenAI and Ollama callers keep the same public APIs; empty `Apiurl` still falls back to the default OpenAI host

### 📢 Recent Updates in v1.2.14
* **Smart Tool Calling Optimization** - 🚀 Revolutionary tool calling system that bypasses vector search when tools are available, reducing unnecessary computation and token usage
* **Intelligent Fallback System** - 🔄 Automatic fallback to RAG/vector search when no tools can handle the query, ensuring queries are always answered
* **Security-First Tool Integration** - 🔒 All security checks are preserved during tool operations, maintaining system integrity
* **Performance Optimized Tool Workflow** - ⚡ Eliminated redundant vector searches during tool calling, significantly improving response times and reducing costs
* **Enhanced Memory Management** - 🧠 Tool interactions are now properly tracked and stored in conversation memory
* **Backward Compatibility** - ✅ All existing functionality preserved with seamless tool integration

### 📢 Recent Updates in v1.2.13
* **Fixed Redis FT.SEARCH Special Characters** - 🔧 Resolved critical issue with special characters like colons (:) and slashes (/) in search queries that caused "Syntax error at offset" errors
* **Enhanced Query Escaping** - 🛡️ Proper escaping of special Redis FT.SEARCH characters including @, (), [], {}, *, +, ?, |, ^, $, -, =, ~, :, ;, !, #, %, &, ', ", \ and /
* **Improved Search Reliability** - ✅ URLs, email addresses, and other text with special characters now work correctly with Redis FT.SEARCH
* **Better Error Handling** - 🚀 Added safety checks to prevent empty queries and improved error messaging

### 📢 Recent Updates in v1.2.10
* **Advanced Hybrid Search** - 🚀 Revolutionary hybrid search system combining vector similarity and lexical search with Reciprocal Rank Fusion (RRF) algorithm for up to 17% improved accuracy
* **Multiple Search Algorithms** - 🔍 New search options: Hybrid Search, Lexical Search, and Semantic Search with automatic algorithm selection
* **Enhanced Search Performance** - ⚡ Up to 28% improvement for keyword queries and 5% for semantic queries over traditional vector-only search
* **Configurable Search Weights** - ⚖️ Customizable weights for vector vs lexical search results with advanced scoring methods
* **Comprehensive Search Examples** - 📚 New example demonstrating all search algorithms with performance comparisons
* **Backward Compatibility** - ✅ All existing code continues to work unchanged with gradual migration support

### 📢 Recent Updates in v.1.2.8
* **Guard prompt** - 🔐 A lightweight guard‑prompt toolkit that prepends a security layer to block jailbreaks, prompt injection, unauthorized code execution, and data leaks before processing user input.


### 📢 Updates in v1.2.7
* **Llama-4-Maverick** - Llama-4-Maverick compatibility 
* **Memory Summarization** - Conversations are now automatically summarized for more efficient context management
* **Vision Support Improvements** - Enhanced image description capabilities with better error handling and mime type detection
* **User Memory Management** - Improved persistent memory with Redis TTL and vector similarity search for related conversations
* **Performance Optimizations** - Reduced token usage and improved response times

## **License**
This project is licensed under the **Apache License, Version 2.0**.
 

## **Contact**
For inquiries or support, reach out via:

- 📧 Email: reza.arani@gmail.com
- 🌐 Website: [semmapas.com](https://semmapas.com)
- 🐦 Twitter: [@RezaArani2](https://twitter.com/RezaArani2)


### 🙌 Special Thanks to OVHCloud  

A huge thanks to **[OVHCloud](https://www.ovh.cloud/)** for their fantastic **AI Endpoints**, which power our model with high-performance and scalable infrastructure. Their support has been instrumental in making AI-driven image description **fast, efficient, and reliable**.  

![OVHCloud](https://upload.wikimedia.org/wikipedia/commons/thumb/2/26/Logo-OVH.svg/110px-Logo-OVH.svg.png)  

🔗 Learn more about OVHCloud AI Endpoints: [OVHCloud AI](https://endpoints.ai.cloud.ovh.net/) 🚀
