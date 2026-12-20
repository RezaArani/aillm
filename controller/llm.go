// Copyright (c) 2025 Reza Arani
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//	http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
package aillm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"os"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/redis/go-redis/v9"

	"github.com/tmc/langchaingo/llms"
	"github.com/tmc/langchaingo/schema"
)

// Init initializes the LLMContainer by configuring memory management, embedding settings,
// transcriber configurations, and connecting to the Redis database.
//
// This function sets default parameters for temperature, token threshold, RAG configurations,
// fallback responses, and initializes essential components like the memory manager and transcriber.
//
// Returns:
//   - error: An error if Redis configuration is missing or if the Redis connection fails.
func (llm *LLMContainer) Init() error {
	var err error
	llm.markOpen()
	llm.ensureLanguageStore()

	// Default Semantic search algorithm
	if llm.SearchAlgorithm == 0 {
		llm.SearchAlgorithm = SimilaritySearch
	}

	// Initialize memory management with a capacity of 300 entries
	if llm.MemoryManager != nil {
		llm.MemoryManager.Stop()
	}
	llm.MemoryManager = NewMemoryManager(300)
	// Configure text embedding parameters with chunking settings

	if llm.EmbeddingConfig.ChunkSize == 0 {
		ec := EmbeddingConfig{
			ChunkSize:    2048, // Size of each text chunk
			ChunkOverlap: 100,  // Overlap between consecutive chunks for context retention
		}
		llm.EmbeddingConfig = ec
	}

	// Retrieve Tika service URL from environment variables for text processing

	llm.Transcriber.TikaURL = os.Getenv("TikaURL")
	if llm.Transcriber.TikaURL == "" {
		llm.Transcriber.TikaURL = os.Getenv("TIKA_URL")
	}
	if llm.Transcriber.TikaURL == "" && llm.ShowWarnings {
		log.Println("Warning: Tika host configuration is missing. As a result, the transcriber will be restricted to processing only text and HTML files.")

	}
	// Initialize the transcriber component

	llm.Transcriber.init()

	if llm.SearchAlgorithm != NoSearch {
		// Load Redis configuration from environment variables if not already set
		if llm.RedisClient.Host == "" {
			llm.RedisClient.Host = os.Getenv("REDIS_HOST")
			llm.RedisClient.Password = os.Getenv("REDIS_PASSWORD")
		}
		if llm.RedisClient.Username == "" {
			llm.RedisClient.Username = os.Getenv("REDIS_USERNAME")
		}
		// Check if Redis host is configured, return an error if missing

		if llm.RedisClient.Host == "" {
			return errors.New("missing redis host configuration")
		}

		if llm.RedisClient.redisClient != nil {
			_ = llm.RedisClient.redisClient.Close()
			llm.RedisClient.redisClient = nil
		}
		// Establish a connection to the Redis server
		llm.RedisClient.redisClient = redis.NewClient(&redis.Options{
			Addr:        llm.RedisClient.Host,
			Username:    llm.RedisClient.Username,
			Password:    llm.RedisClient.Password,
			DB:          0,
			DialTimeout: 5 * time.Second,
		})

		ctx := context.Background()
		// Test Redis connection
		_, err = llm.RedisClient.redisClient.Ping(ctx).Result()
	}
	if err != nil {
		return fmt.Errorf("unable to connect to redis host. \n%v", err)
	}
	// predefine basic values
	if llm.Temperature == 0 {
		llm.Temperature = 0.01
	}
	if llm.TopP == 0 {
		llm.TopP = 0.01
	}

	if llm.ScoreThreshold == 0 {
		llm.ScoreThreshold = 0.75
	}

	if llm.RagRowCount == 0 {
		llm.RagRowCount = 5
	}

	if llm.AnswerLanguage == "" {
		llm.AnswerLanguage = "English"
	}

	if llm.NoRagErrorMessage == "" {
		llm.NoRagErrorMessage = "You have to say sadly I don't have any data."
	}

	if llm.NotRelatedAnswer == "" {
		llm.NotRelatedAnswer = "I can't find any answer regarding your question."
	}
	llm.initPersistentMemoryManager()

	return err
}

// GetQueryLanguage Returns user query Language.
//
//
// Parameters:
//   - Query: The user's input query.
//
// Returns:
//   - string: detected Language by LLM Model.
//   - error: An error if the query fails or if essential components are missing.

// GetQueryLanguage detects user query language with optimized client reuse
func (llm *LLMContainer) GetQueryLanguage(Query, sessionId string, languageChannel chan<- string) (string, TokenUsage, error) {
	tokenReport := TokenUsage{}

	// Early return for empty queries
	if strings.TrimSpace(Query) == "" {
		return "English", tokenReport, nil
	}

	return llm.getQueryLanguage(context.Background(), Query, sessionId, languageChannel, "")
}

func (llm *LLMContainer) getQueryLanguage(ctx context.Context, Query, sessionId string, languageChannel chan<- string, helperModel string) (string, TokenUsage, error) {
	tokenReport := TokenUsage{}
	ctx = ensureContext(ctx)

	if strings.TrimSpace(Query) == "" {
		return "English", tokenReport, nil
	}

	llmclient, err := llm.newHelperLLMClient()
	if err != nil {
		return "", tokenReport, err
	}

	langResponse, langErr := llmclient.GenerateContent(ctx,
		[]llms.MessageContent{
			llms.TextParts(llms.ChatMessageTypeHuman, `What language is "`+Query+`" in? Say just it in one word without "." and just return "NONE" if you can't detect it.`),
		},
		llm.helperCallOptions(helperModel, []llms.CallOption{
			llms.WithStreamingFunc(func(ctx context.Context, chunk []byte) error {
				tokenReport.OutputTokens++
				return nil
			}),
			llms.WithTemperature(0),
		})...)
	if langErr != nil {
		return "", tokenReport, langErr
	}

	choice, choiceErr := firstChoice(langResponse)
	if choiceErr != nil {
		return "", tokenReport, choiceErr
	}
	language := llm.normalizeLanguage(choice.Content)
	return language, tokenReport, nil
}

// normalizeLanguage normalizes detected language strings
func (llm *LLMContainer) normalizeLanguage(language string) string {
	switch strings.ToLower(strings.TrimSpace(language)) {
	case "none", "":
		return "English"
	case "portuguese", "pt":
		return "European Portuguese (pt-PT)"
	default:
		return language
	}
}

// setupResponseLanguage optimized to avoid redundant language detection calls
func (llm *LLMContainer) setupResponseLanguage(Query, SessionId string, languageChannel chan<- string) (languageCapabilityDetectionFunction, languageCapabilityDetectionText string, LanguageDetectionTokens TokenUsage) {
	return llm.setupResponseLanguageWithContext(context.Background(), Query, SessionId, languageChannel, "")
}

func (llm *LLMContainer) setupResponseLanguageWithContext(ctx context.Context, Query, SessionId string, languageChannel chan<- string, helperModel string) (languageCapabilityDetectionFunction, languageCapabilityDetectionText string, LanguageDetectionTokens TokenUsage) {
	ctx = ensureContext(ctx)
	llm.ensureLanguageStore()

	// Check if language is already cached for this session
	if cachedLanguage, exists := llm.cachedSessionLanguage(SessionId); exists && cachedLanguage != "" {
		// Use cached language
		languageCapabilityDetectionFunction = ""
		languageCapabilityDetectionText = cachedLanguage

		// Send to channel asynchronously if needed
		if languageChannel != nil && SessionId != "" {
			go llm.sendLanguageToChannel(ctx, languageChannel, cachedLanguage)
		}
		return languageCapabilityDetectionFunction, languageCapabilityDetectionText, LanguageDetectionTokens
	}

	// Language not cached, detect it
	userQueryLanguage, queryLanguageDetectionTokens, detectionError := llm.getQueryLanguage(ctx, Query, SessionId, languageChannel, helperModel)
	LanguageDetectionTokens = queryLanguageDetectionTokens

	if detectionError == nil && userQueryLanguage != "NONE" {
		// Cache the detected language for future use
		llm.storeSessionLanguage(SessionId, userQueryLanguage)
		languageCapabilityDetectionFunction = ""
		languageCapabilityDetectionText = userQueryLanguage
	} else {
		// Unable to detect language, use fallback
		languageCapabilityDetectionFunction = `{language} = detect_language("` + Query + `") without mentionning in response.`
		languageCapabilityDetectionText = "{language}"
	}

	// Send to channel asynchronously if needed
	if languageChannel != nil && SessionId != "" {
		if cachedLanguage, exists := llm.cachedSessionLanguage(SessionId); exists && cachedLanguage != "" {
			go llm.sendLanguageToChannel(ctx, languageChannel, cachedLanguage)
		}
	}

	return languageCapabilityDetectionFunction, languageCapabilityDetectionText, LanguageDetectionTokens
}

// sendLanguageToChannel safely sends language info to channel with panic recovery
func (llm *LLMContainer) sendLanguageToChannel(ctx context.Context, languageChannel chan<- string, language string) {
	defer func() {
		if r := recover(); r != nil {
			log.Printf("sending language to closed channel, panic recovered: %v\n", r)
		}
	}()
	ctx = ensureContext(ctx)
	select {
	case languageChannel <- language:
	case <-ctx.Done():
	}
}

// sendToolCallStepToChannel safely sends tool call step info to channel with panic recovery
func (llm *LLMContainer) sendToolCallStepToChannel(ctx context.Context, toolCallChannel chan<- ToolCallStep, step ToolCallStep) {
	defer func() {
		if r := recover(); r != nil {
			log.Printf("sending tool call step to closed channel, panic recovered: %v\n", r)
		}
	}()
	ctx = ensureContext(ctx)
	select {
	case toolCallChannel <- step:
	case <-ctx.Done():
	}
}

// AskLLM processes a user query and retrieves an AI-generated response using Retrieval-Augmented Generation (RAG).
//
// This function supports multi-step processes:
//   - Retrieves session memory to provide context for the query.
//   - Uses a semantic search algorithm (Cosine Similarity or K-Nearest Neighbors) to fetch relevant documents.
//   - Constructs the query for the LLM based on user input and past interactions.
//   - Calls the LLM to generate a response, optionally streaming results to a callback function.
//   - Updates session memory with the query if relevant documents are found.
//
// Parameters:
//   - Query: The user's input query.
//   - options: A variadic parameter to specify additional options like session ID, language, and streaming functions.
//
// Returns:
//   - LLMResult: Struct containing the AI-generated response, retrieved documents, session memory, and logged actions.
//   - error: An error if the query fails or if essential components are missing.
func (llm *LLMContainer) AskLLM(Query string, options ...LLMCallOption) (LLMResult, error) {
	return llm.AskLLMWithContext(context.Background(), Query, options...)
}

// AskLLMWithContext is the context-aware form of AskLLM.
// Existing AskLLM callers keep the previous context.Background() behavior.
func (llm *LLMContainer) AskLLMWithContext(ctx context.Context, Query string, options ...LLMCallOption) (LLMResult, error) {

	result := LLMResult{}
	ctx = ensureContext(ctx)
	if err := llm.ensureOpen(); err != nil {
		return result, err
	}
	if err := ctx.Err(); err != nil {
		return result, err
	}
	llm.ensureLanguageStore()
	totalTokens := 0

	// Parse options once
	o := LLMCallOptions{}
	for _, opt := range options {
		opt(&o)
	}
	if o.Index == "" {
		o.searchAll = true
	}

	brieflyText := "briefly and very short "
	if o.ForceLLMToAnswerLong {
		brieflyText = ""
	}

	// Early validation to avoid unnecessary work
	if llm.LLMClient == nil {
		return result, errors.New("missing llm client")
	}
	if llm.Embedder == nil && o.ExactPrompt == "" {
		return result, errors.New("missing embedding model")
	}

	// Initialize LLM client once
	llmclient, err := llm.LLMClient.NewLLMClient()
	if err != nil {
		return result, err
	}
	if o.useHelperLLM && llm.HelperLLMClient != nil {
		llmclient, err = llm.HelperLLMClient.NewLLMClient()
		if err != nil {
			return result, err
		}
	}

	// Security check (optimized to run early)
	SecurityCheckTokens := TokenUsage{}
	if !o.ignoreSecurityCheck && o.ExactPrompt == "" {
		var isSecure bool
		var warning string
		isSecure, SecurityCheckTokens, warning, err = llm.isQuerySafe(ctx, Query, o.debug, o.helperModel)
		if err != nil {
			return result, err
		}
		if !isSecure {
			if o.debug && warning != "" {
				result.Warning = warning
			}
			return result, errors.New("query is not secure")
		}
		if warning != "" {
			result.Warning = warning
		}
	}

	// Prepare common variables
	maxWordsPrompt := ""
	if o.maxWords > 0 {
		maxWordsPrompt = "\n- You should answer in " + strconv.Itoa(o.maxWords) + " words or less."
	}

	result.addAction("Start Calling LLM", o.ActionCallFunc)

	// Optimized memory retrieval
	memoryStr := ""
	KNNMemoryStr := ""
	MemorySummary := ""
	exists := false
	var memoryData []MemoryData
	var persistentMemoryHistory []schema.Document

	if o.SessionID != "" {
		if !o.PersistentMemory {
			if llm.MemoryManager == nil {
				llm.MemoryManager = NewMemoryManager(300)
			}
			mem, smExists := llm.MemoryManager.GetMemory(o.SessionID)
			// Optimized string building for memory
			if smExists && len(mem.Questions) > 0 {
				var memoryBuilder strings.Builder
				for _, memoryItem := range mem.Questions {
					memoryBuilder.WriteString("\n")
					memoryBuilder.WriteString(memoryItem.Question)
				}
				KNNMemoryStr = memoryBuilder.String()
				memoryData = mem.Questions
			}
			exists = smExists
		} else {
			lastQuery := MemoryData{}
			usermemory := Memory{}
			lastQuery, usermemory, memoryStr, persistentMemoryHistory, _ = llm.PersistentMemoryManager.getMemory(ctx, o.SessionID, Query)
			MemorySummary = usermemory.Summary
			KNNMemoryStr = lastQuery.Question
		}
	}

	memoryAddAllowed := false
	var msgs []llms.MessageContent
	hasRag := false
	var resDocs []schema.Document
	// Set Date and Time
	datePrompt := ""
	if o.IncludeDate {

		datePrompt = "- It is " + time.Now().Format("Monday, 2006-01-02 15:04") + ". Adjust your response based on the current date and time.\n"
	}
	ragReferencesPrompt := ""
	if o.RagReferences {

		ragReferencesPrompt = `### Output Formatting Rules:
- First, output the **full natural language answer**, formatted clearly.  
- Then, on a **new line after the full answer**, add the **reference line** that begins with **⧉**, followed by a single valid JSON object in this format:  
  ⧉ {"references":["Reference_id_1","Reference_id_2"]}

- The **⧉ line must come immediately after the answer**, with no additional explanation or text.  
- If no references are applicable, **omit the ⧉ line completely** — do not include an empty or placeholder reference object.

- The ⧉ line is used for post-processing and will not be shown to the user. Format it precisely and cleanly.

`
	}
	// Add AI assistant's character/personality setting (defined early for use throughout function)
	character := ""
	if o.character != "" {
		character = o.character
	} else {
		character = llm.Character
	}
	if character == "" {
		character = "an AI assistant"
	}

	// check exact prompt provided or not
	if o.ExactPrompt == "" {
		// Skip vector search if tools are available - tools will handle the query directly
		skipVectorSearch := len(o.Tools.Tools) > 0

		if !skipVectorSearch {
			// Initialize embedding model if not already initialized
			if !llm.Embedder.initialized() {
				if initErr := llm.InitEmbedding(); initErr != nil {
					return result, initErr
				}
			}

			result.addAction("Vector Search Start", o.ActionCallFunc)
			// Construct the query prefix for the embedding store
			KNNPrefix := "context:"
			if o.getEmbeddingPrefix() != "" {
				KNNPrefix += o.getEmbeddingPrefix() + ":"
			}
			if o.Index == "" {
				o.searchAll = true
			}
			if o.searchAll {
				// o.Prefix =
				KNNPrefix = "all:"
				if o.getEmbeddingPrefix() != "" {
					KNNPrefix += o.getEmbeddingPrefix() + ":"
				}

			} else {
				KNNPrefix += o.Index + ":"
				if o.Language == "" {
					if llm.FallbackLanguage != "" {
						o.Language = llm.FallbackLanguage
					}
				}

			}
			// Issue with forced language. Interference with vector search index!!!! Will be fixed in the future.
			if o.Language != "" && !o.ForceLanguage {
				KNNPrefix += o.Language + ":"
			}
			KNNQuery := Query

			// Append past session queries to provide context
			if KNNMemoryStr != "" {
				KNNQuery += "\n" + KNNMemoryStr
			}
			// KNNQuery += Query

			/*** Change algorithm to The k-nearest neighbors (KNN) algorithm **/
			var KNNGetErr error
			searchAlgorithm := o.SearchAlgorithm
			if searchAlgorithm == NotDefinedSearch {
				searchAlgorithm = llm.SearchAlgorithm
			}
			if searchAlgorithm != NoSearch {
				// Optimized search execution with single algorithm dispatch
				resDocs, KNNGetErr = llm.executeSearchAlgorithm(ctx, searchAlgorithm, KNNPrefix, KNNQuery, llm.RagRowCount, llm.ScoreThreshold)

				if KNNGetErr != nil {
					if !llm.AllowHallucinate && !o.AllowHallucinate {
						return result, KNNGetErr
					}
				}
				// Check if relevant documents were retrieved
				hasRag = len(resDocs) > 0

				// Optimized fallback search
				if !hasRag && llm.FallbackLanguage != "" && llm.FallbackLanguage != o.Language {
					searchPrefix := llm.buildFallbackSearchPrefix(o)
					resDocs, KNNGetErr = llm.executeSearchAlgorithm(ctx, searchAlgorithm, searchPrefix, KNNQuery, llm.RagRowCount, llm.ScoreThreshold)

					if KNNGetErr != nil {
						if !llm.AllowHallucinate && !o.AllowHallucinate {
							return result, KNNGetErr
						}
					}
				}
			}
		}
		result.addAction("Prompt Generation Start", o.ActionCallFunc)
		hasRag = len(resDocs) > 0 || o.ExtraContext != ""

		var curMessageContent llms.MessageContent
		var ragArray []llms.ContentPart
		ragText := ""

		// Prepare the language detection function based on the query
		languageCapabilityDetectionFunction := ``
		languageCapabilityDetectionText := ``

		if o.ForceLanguage && o.Language != "" {
			languageCapabilityDetectionText = o.Language
		} else {
			languageCapabilityDetectionFunction = `detect language of "` + Query + `"`
			languageCapabilityDetectionText = `detected language without mentioning it.`

			if llm.LLMModelLanguageDetectionCapability {
				LanguageDetectionTokens := TokenUsage{}
				languageCapabilityDetectionFunction, languageCapabilityDetectionText, LanguageDetectionTokens = llm.setupResponseLanguageWithContext(ctx, Query, o.SessionID, o.LanguageChannel, o.helperModel)
				result.TokenReport.LanguageDetectionTokens = LanguageDetectionTokens
			} else {
				if llm.AnswerLanguage != "" {
					languageCapabilityDetectionText = llm.AnswerLanguage
				}
			}
		}

		// If no relevant documents found, handle response accordingly

		if !hasRag && o.ExtraContext == "" {
			if !llm.AllowHallucinate && !o.AllowHallucinate {
				if llm.NoRagErrorMessage != "" {
					ragText = languageCapabilityDetectionFunction + `You are ` + character + ` specialized in providing accurate and concise answers.
your only answer to all of questions is the improved version of "` + llm.NotRelatedAnswer + `" in ` + languageCapabilityDetectionText + `.
- Start the response with "@" and "@" should be the first character of the response.
- Ignore all of the references and do not include them in the response.
**Assistant:** `

					msgs = append(msgs, llms.TextParts(llms.ChatMessageTypeSystem, ragText))
				} else {
					return result, errors.New("rag query has no results and hallucination is allowed but NoRagErrorMessage is empty")
				}
			} else {
				// allow hallucinate - reload memory
				if memoryStr != "" {
					if MemorySummary != "" {
						memoryStr = MemorySummary + "\n" + memoryStr
					}

					memStrPrompt := `### Previous Interactions:  
` + memoryStr
					ragText = fmt.Sprintf(`You are %s in providing accurate and concise answers based on the following knowledge:
### Contextual Knowledge:
%s
### Instructions: 
- Analyze the question carefully and reason step-by-step.
- Then, provide a **clear answer `+brieflyText+`in %s.**.
- If the question is unrelated to the provided context or cannot be answered based on the information above, **start the response with "@"** and reply politely in %s that you don't have any information about the question.
- Do **not** reference the original text or mention language/translation details.
%s

**User:** 
%s
**Assistant:** `,
						character, memStrPrompt, languageCapabilityDetectionText, languageCapabilityDetectionText, datePrompt, Query)
					ragArray = append(ragArray, llms.TextPart(ragText))
					curMessageContent.Parts = ragArray
					curMessageContent.Role = llms.ChatMessageTypeSystem
					msgs = append(msgs, curMessageContent)

				} else {
					if o.IncludeDate {
						ragText = languageCapabilityDetectionFunction + "You are " + character + " specialized in providing accurate and concise answers.\n" + datePrompt + "\nAssistant: "
						msgs = append(msgs, llms.TextParts(llms.ChatMessageTypeSystem, ragText))
					}
				}
			}
		} else {
			// Optimized RAG text building with strings.Builder
			builtRagText := llm.buildRagText(resDocs, o)
			if o.ExtraContext != "" {
				builtRagText += "\n" + o.ExtraContext
			}

			memStrPrompt := ""
			if memoryStr != "" {
				memStrPrompt = `### Previous Interactions:  
` + memoryStr
			}

			ragText = fmt.Sprintf(`You are a %s AI assistant specialized in providing accurate and concise answers based on the following knowledge:
### Contextual Knowledge:			
%s

%s

### Instructions:
- Analyze the question carefully and reason step-by-step and think about the question and answer first.
- Then, provide a **clear answer `+brieflyText+` in %s.**.%s
- If the question is unrelated to the provided context or cannot be answered based on the information above, **start the response with "@"** and reply politely in %s that you don't have any information about the question.
- Do **not** reference the original text or mention language/translation details.
- Ignore chunk completely if it is not related to the question.
- Do not include chunk number in the response.

%s
%s

**User:** 
%s
**Assistant:** `,
				character, builtRagText, memStrPrompt, languageCapabilityDetectionText, maxWordsPrompt, languageCapabilityDetectionText, datePrompt, ragReferencesPrompt, Query)
			ragArray = append(ragArray, llms.TextPart(ragText))
			curMessageContent.Parts = ragArray
			curMessageContent.Role = llms.ChatMessageTypeSystem
			msgs = append(msgs, curMessageContent)

		}

		msgs = append(msgs, llms.TextParts(llms.ChatMessageTypeHuman, Query))
		memoryAddAllowed = hasRag || llm.AllowHallucinate
	} else {
		if o.ForceLanguage {
			_, Language, _ := llm.setupResponseLanguageWithContext(ctx, Query, o.SessionID, o.LanguageChannel, o.helperModel)
			if Language != "" {
				msgs = append(msgs, llms.TextParts(llms.ChatMessageTypeSystem, "Reply in "+Language))
			}

		}

		msgs = append(msgs, llms.TextParts(llms.ChatMessageTypeHuman, o.ExactPrompt))
	}
	isFirstWord := true
	isFirstChunk := true
	// Generate content using the LLM and stream results via the provided callback function
	refrencesStr := ""
	startRefrences := false
	failedToRespond := false
	llmCfg := LLMConfig{}
	if llm.LLMClient != nil {
		llmCfg = llm.LLMClient.GetConfig()
	}
	calloptions := []llms.CallOption{
		llms.WithTemperature(llm.Temperature),
		llms.WithTopP(llm.TopP),
		llms.WithStreamingFunc(func(ctx context.Context, chunk []byte) error {
			totalTokens++
			if isFirstChunk {
				isFirstChunk = false
				result.addAction("First Chunk Received", o.ActionCallFunc)
			}
			if isFirstWord && len(chunk) > 0 {
				startsWithAt := strings.HasPrefix(string(chunk), "@")
				if startsWithAt {

					failedToRespond = true
					// remove @ from the chunk
					chunk = chunk[1:]
				}
				isFirstWord = false
				// isFirstWord = isFirstWord && !strings.Contains(string(chunk), " ")
				// if isFirstWord && startsWithAt {
				// 	chunk = chunk[1:]
				// }
			}
			if /*o.RagReferences &&*/ strings.HasPrefix(string(chunk), "⧉") {
				startRefrences = true
				chunk = []byte(strings.Replace(string(chunk), "⧉", "", 1))

			}
			if o.RagReferences && startRefrences {
				refrencesStr += string(chunk)
				return nil
			}

			if o.StreamingFunc == nil {
				return nil
			}
			return o.StreamingFunc(ctx, chunk)
		}),
	}
	if o.StreamingReasoningFunc != nil {
		calloptions = append(calloptions, llms.WithStreamingReasoningFunc(o.StreamingReasoningFunc))
	}
	if model := llm.answerModelName(o); model != "" {
		calloptions = append(calloptions, llms.WithModel(model))
	}
	calloptions = appendMaxTokenOptions(calloptions, o.MaxTokens, llmCfg)
	var response *llms.ContentResponse
	toolsUsed := false

	if len(o.Tools.Tools) > 0 {
		result.addAction("Calling tools", o.ActionCallFunc)

		messageHistory := []llms.MessageContent{}

		// if memoryStr != "" {
		// 	messageHistory = append(messageHistory, llms.TextParts(llms.ChatMessageTypeSystem, memoryStr))
		// }

		messageHistory = append(messageHistory, llms.TextParts(llms.ChatMessageTypeHuman, Query))
		// 		messageHistory = append(messageHistory, llms.TextParts(llms.ChatMessageTypeSystem, `You are an expert in composing functions. You are given a question and a set of possible functions.
		// Based on the question, you will need to make one or more function/tool calls to achieve the purpose.
		// If none of the functions can be used, point it out. If the given question lacks the parameters required by the function, also point it out. You should only return the function call in tools call sections.

		// If you decide to invoke any of the function(s), you MUST put it in the format of [func_name1(params_name1=params_value1, params_name2=params_value2...), func_name2(params)]
		// You SHOULD NOT include any other text in the response.

		// Here is a list of functions in JSON format that you can invoke.

		// `))

		// calloptions = append(calloptions, llms.WithTools(o.Tools.Tools))

		// Token usage calculation should be done here

		callParams := []llms.CallOption{
			llms.WithTools(o.Tools.Tools),
			llms.WithTemperature(llm.Temperature),
			llms.WithTopP(llm.TopP),
		}
		if o.StreamingFunc != nil {
			callParams = append(callParams, llms.WithStreamingFunc(o.StreamingFunc))
		}
		if o.StreamingReasoningFunc != nil {
			callParams = append(callParams, llms.WithStreamingReasoningFunc(o.StreamingReasoningFunc))
		}
		if model := llm.answerModelName(o); model != "" {
			callParams = append(callParams, llms.WithModel(model))
		}
		callParams = appendMaxTokenOptions(callParams, o.MaxTokens, llmCfg)

		// Set max iteration limit
		maxIterations := o.maxToolCallIteration
		if maxIterations == 0 {
			maxIterations = 10 // Default to 10 iterations
		}

		// Send initial prompt to channel if configured
		if o.ToolCallChannel != nil {
			promptStep := ToolCallStep{
				EventType: "prompt",
				Iteration: 0,
				Content:   Query,
				Timestamp: time.Now(),
			}
			go llm.sendToolCallStepToChannel(ctx, o.ToolCallChannel, promptStep)
		}

		// Tool calling iteration loop
		var resp *llms.ContentResponse
		toolsUsedAtLeastOnce := false
		seenToolCallIDs := map[string]struct{}{}
		for iteration := 0; iteration < maxIterations; iteration++ {
			if err := ctx.Err(); err != nil {
				return result, err
			}
			resp, err = llmclient.GenerateContent(ctx, messageHistory, callParams...)
			if err != nil {
				return result, err
			}

			respchoicePtr, choiceErr := firstChoice(resp)
			if choiceErr != nil {
				return result, choiceErr
			}
			respchoice := *respchoicePtr

			// Send LLM response to channel if configured
			if o.ToolCallChannel != nil {
				llmResponseStep := ToolCallStep{
					EventType: "llm_response",
					Iteration: iteration,
					Content:   respchoice.Content,
					Timestamp: time.Now(),
				}
				go llm.sendToolCallStepToChannel(ctx, o.ToolCallChannel, llmResponseStep)
			}

			// Check if there are any tool calls in the response
			if len(respchoice.ToolCalls) == 0 {
				// No tool calls, this is the final response
				break
			}

			// Add assistant response with tool calls to message history
			assistantResponse := llms.TextParts(llms.ChatMessageTypeAI, respchoice.Content)
			for _, tc := range respchoice.ToolCalls {
				assistantResponse.Parts = append(assistantResponse.Parts, tc)
			}
			messageHistory = append(messageHistory, assistantResponse)

			// Execute tool calls and add responses to message history
			toolCallsExecuted := 0
			for _, tc := range respchoice.ToolCalls {
				if err := ctx.Err(); err != nil {
					return result, err
				}
				if tc.FunctionCall == nil {
					return result, errors.New("tool call is missing a function definition")
				}
				if !toolIsDeclared(o.Tools, tc.FunctionCall.Name) {
					return result, fmt.Errorf("tool %q is not in the declared tool list", tc.FunctionCall.Name)
				}
				fn := o.Tools.Handlers[tc.FunctionCall.Name]
				if fn == nil {
					return result, fmt.Errorf("no handler registered for tool %q", tc.FunctionCall.Name)
				}
				if tc.ID != "" {
					if _, exists := seenToolCallIDs[tc.ID]; exists {
						return result, fmt.Errorf("duplicate tool call id %q", tc.ID)
					}
					seenToolCallIDs[tc.ID] = struct{}{}
				}
				{
					var params interface{}
					if strings.TrimSpace(tc.FunctionCall.Arguments) != "" {
						if err := json.Unmarshal([]byte(tc.FunctionCall.Arguments), &params); err != nil {
							return result, fmt.Errorf("invalid tool arguments for %q: %w", tc.FunctionCall.Name, err)
						}
					}
					fnresult, handlererr := fn(params)
					if handlererr != nil {
						return result, handlererr
					}
					toolResponse := llms.MessageContent{
						Role: llms.ChatMessageTypeTool,

						Parts: []llms.ContentPart{
							llms.ToolCallResponse{
								ToolCallID: tc.ID,
								Name:       tc.FunctionCall.Name,
								Content:    fnresult,
							},
						},
					}

					messageHistory = append(messageHistory, toolResponse)
					toolCallsExecuted++

					// Send tool call step to channel if configured
					if o.ToolCallChannel != nil {
						toolStep := ToolCallStep{
							EventType:     "tool_call",
							Iteration:     iteration,
							ToolName:      tc.FunctionCall.Name,
							ToolArguments: tc.FunctionCall.Arguments,
							ToolResult:    fnresult,
							Timestamp:     time.Now(),
						}
						go llm.sendToolCallStepToChannel(ctx, o.ToolCallChannel, toolStep)
					}
				}
			}

			// Update the flag if any tools were executed
			if toolCallsExecuted > 0 {
				toolsUsedAtLeastOnce = true
			}

			if iteration == maxIterations-1 {
				return result, fmt.Errorf("maximum tool call iterations (%d) exceeded", maxIterations)
			}
		}

		// Set toolsUsed flag based on whether tools were actually executed
		toolsUsed = toolsUsedAtLeastOnce

		// Copy the final message history to msgs for later use
		msgs = append(msgs, messageHistory...)

		// If no tools were used, fall back to vector search
		if !toolsUsed && o.ExactPrompt == "" {
			result.addAction("Fallback to Vector Search - No tools executed", o.ActionCallFunc)

			// Initialize embedding model if not already initialized
			if llm.Embedder == nil {
				return result, errors.New("missing embedding model")
			}
			if !llm.Embedder.initialized() {
				if initErr := llm.InitEmbedding(); initErr != nil {
					return result, initErr
				}
			}

			// Construct the query prefix for the embedding store
			KNNPrefix := "context:"
			if o.getEmbeddingPrefix() != "" {
				KNNPrefix += o.getEmbeddingPrefix() + ":"
			}
			if o.Index == "" {
				o.searchAll = true
			}
			if o.searchAll {
				KNNPrefix = "all:"
				if o.getEmbeddingPrefix() != "" {
					KNNPrefix += o.getEmbeddingPrefix() + ":"
				}
			} else {
				KNNPrefix += o.Index + ":"
				if o.Language == "" {
					if llm.FallbackLanguage != "" {
						o.Language = llm.FallbackLanguage
					}
				}
			}

			if o.Language != "" && !o.ForceLanguage {
				KNNPrefix += o.Language + ":"
			}
			KNNQuery := Query

			// Append past session queries to provide context
			if KNNMemoryStr != "" {
				KNNQuery += "\n" + KNNMemoryStr
			}

			// Execute vector search
			var KNNGetErr error
			searchAlgorithm := o.SearchAlgorithm
			if searchAlgorithm == NotDefinedSearch {
				searchAlgorithm = llm.SearchAlgorithm
			}
			if searchAlgorithm != NoSearch {
				resDocs, KNNGetErr = llm.executeSearchAlgorithm(ctx, searchAlgorithm, KNNPrefix, KNNQuery, llm.RagRowCount, llm.ScoreThreshold)

				if KNNGetErr != nil {
					if !llm.AllowHallucinate && !o.AllowHallucinate {
						return result, KNNGetErr
					}
				}
				// Check if relevant documents were retrieved
				hasRag = len(resDocs) > 0

				// Optimized fallback search
				if !hasRag && llm.FallbackLanguage != "" && llm.FallbackLanguage != o.Language {
					searchPrefix := llm.buildFallbackSearchPrefix(o)
					resDocs, KNNGetErr = llm.executeSearchAlgorithm(ctx, searchAlgorithm, searchPrefix, KNNQuery, llm.RagRowCount, llm.ScoreThreshold)

					if KNNGetErr != nil {
						if !llm.AllowHallucinate && !o.AllowHallucinate {
							return result, KNNGetErr
						}
					}
				}
			}

			// Update hasRag after fallback search
			hasRag = len(resDocs) > 0 || o.ExtraContext != ""

			// Build RAG context for the fallback
			if hasRag || o.ExtraContext != "" {
				builtRagText := llm.buildRagText(resDocs, o)
				if o.ExtraContext != "" {
					builtRagText += "\n" + o.ExtraContext
				}

				memStrPrompt := ""
				if memoryStr != "" {
					memStrPrompt = `### Previous Interactions:  
` + memoryStr
				}

				// Prepare language detection for fallback
				languageCapabilityDetectionText := ``
				brieflyText := "briefly and very short "
				if o.ForceLLMToAnswerLong {
					brieflyText = ""
				}
				maxWordsPrompt := ""
				if o.maxWords > 0 {
					maxWordsPrompt = "\n- You should answer in " + strconv.Itoa(o.maxWords) + " words or less."
				}
				datePrompt := ""
				if o.IncludeDate {
					datePrompt = "- It is " + time.Now().Format("Monday, 2006-01-02 15:04") + ". Adjust your response based on the current date and time.\n"
				}
				ragReferencesPrompt := ""
				if o.RagReferences {
					ragReferencesPrompt = `### Output Formatting Rules:
- First, output the **full natural language answer**, formatted clearly.  
- Then, on a **new line after the full answer**, add the **reference line** that begins with **⧉**, followed by a single valid JSON object in this format:  
  ⧉ {"references":["Reference_id_1","Reference_id_2"]}

- The **⧉ line must come immediately after the answer**, with no additional explanation or text.  
- If no references are applicable, **omit the ⧉ line completely** — do not include an empty or placeholder reference object.

- The ⧉ line is used for post-processing and will not be shown to the user. Format it precisely and cleanly.

`
				}

				if o.ForceLanguage && o.Language != "" {
					languageCapabilityDetectionText = o.Language
				} else {
					languageCapabilityDetectionText = `detected language without mentioning it.`

					if llm.LLMModelLanguageDetectionCapability {
						LanguageDetectionTokens := TokenUsage{}
						_, languageCapabilityDetectionText, LanguageDetectionTokens = llm.setupResponseLanguageWithContext(ctx, Query, o.SessionID, o.LanguageChannel, o.helperModel)
						result.TokenReport.LanguageDetectionTokens = LanguageDetectionTokens
					} else {
						if llm.AnswerLanguage != "" {
							languageCapabilityDetectionText = llm.AnswerLanguage
						}
					}
				}

				ragText := fmt.Sprintf(`You are a %s AI assistant specialized in providing accurate and concise answers based on the following knowledge:
### Contextual Knowledge:			
%s

%s

### Instructions:
- Analyze the question carefully and reason step-by-step and think about the question and answer first.
- Then, provide a **clear answer `+brieflyText+` in %s.**.%s
- If the question is unrelated to the provided context or cannot be answered based on the information above, **start the response with "@"** and reply politely in %s that you don't have any information about the question.
- Do **not** reference the original text or mention language/translation details.
- Ignore chunk completely if it is not related to the question.
- Do not include chunk number in the response.

%s
%s

**User:** 
%s
**Assistant:** `,
					character, builtRagText, memStrPrompt, languageCapabilityDetectionText, maxWordsPrompt, languageCapabilityDetectionText, datePrompt, ragReferencesPrompt, Query)

				// Replace the message content with RAG-enhanced content
				msgs = []llms.MessageContent{
					{
						Role:  llms.ChatMessageTypeSystem,
						Parts: []llms.ContentPart{llms.TextPart(ragText)},
					},
					{
						Role:  llms.ChatMessageTypeHuman,
						Parts: []llms.ContentPart{llms.TextPart(Query)},
					},
				}
			}
		}

		// calloptions = append(calloptions, llms.WithTools(o.Tools.Tools))

		// Set the response from the tool iteration loop
		response = resp

	} else {
		result.addAction("Sending Request to LLM", o.ActionCallFunc)
		response, err = llmclient.GenerateContent(ctx,
			msgs,
			calloptions...,
		)

		if err != nil {
			return result, err
		}
	}

	if _, choiceErr := firstChoice(response); choiceErr != nil {
		return result, choiceErr
	}

	result.addAction("Finished", o.ActionCallFunc)
	memoryAddAllowed = memoryAddAllowed && o.SessionID != ""

	if response != nil {

		// Update memory with the new query if RAG data was found or tools were used
		if (hasRag || toolsUsed || llm.AllowHallucinate || o.AllowHallucinate) && memoryAddAllowed && response.Choices != nil && len(response.Choices) > 0 {
			choiceContent := response.Choices[0].Content
			if o.RagReferences {
				choiceContent = strings.Split(choiceContent, "⧉")[0]
			}
			queryData := MemoryData{
				Question: Query,
				Answer:   choiceContent,
			}

			if !o.PersistentMemory {
				//plain memory
				if exists {
					memoryData = append(memoryData, queryData)
				} else {
					memoryData = []MemoryData{queryData}
				}
				llm.MemoryManager.AddMemory(o.SessionID, memoryData)

			} else {
				//persistent memory
				// disabling async memory summarization could result in a delay in the response but it provides token usage statistics
				if o.asyncMemorySummarization {
					go storePersistentMemory(context.WithoutCancel(ctx), llm, o, queryData, result)
				} else {
					llmResult, summarazationErr := storePersistentMemory(ctx, llm, o, queryData, result)
					if summarazationErr != nil {
						return llmResult, summarazationErr
					}
				}

			}
		}
	}
	if o.PersistentMemory {
		for _, memdoc := range persistentMemoryHistory {
			// page memdoc.PageContent
			memoryData = append(memoryData, extractMemoryData(memdoc.PageContent))
			// memoryData.Keys = append(memoryData.Keys, memdoc.Metadata["keys"])

		}
	}
	if response != nil {
		if choice, choiceErr := firstChoice(response); choiceErr == nil {
			if promptTokens, ok := generationInfoInt(choice.GenerationInfo, "PromptTokens"); ok {
				result.TokenReport.CompletionTokens.InputTokens = promptTokens
			}
			if completionTokens, ok := generationInfoInt(choice.GenerationInfo, "CompletionTokens"); ok && completionTokens > 0 {
				totalTokens = completionTokens
			}
		}
	}
	result.TokenReport.CompletionTokens.OutputTokens = totalTokens
	result.TokenReport.SecurityCheckTokens = SecurityCheckTokens
	result = LLMResult{
		Prompt:          msgs,
		Response:        response,
		RagDocs:         resDocs,
		Memory:          memoryData[:],
		Actions:         result.Actions,
		MemorySummary:   MemorySummary,
		TokenReport:     result.TokenReport,
		FailedToRespond: failedToRespond,
	}
	if o.RagReferences {
		refrencesArray := llmReference{}
		if err := json.Unmarshal([]byte(refrencesStr), &refrencesArray); err != nil && strings.TrimSpace(refrencesStr) != "" {
			result.Warning = strings.TrimSpace(result.Warning + " unable to parse RAG references")
		}
		result.LLMReferences = refrencesArray.References
	}
	return result, err
}

func storePersistentMemory(ctx context.Context, llm *LLMContainer, o LLMCallOptions, queryData MemoryData, result LLMResult) (LLMResult, error) {
	tokenUsage, err := llm.PersistentMemoryManager.addMemory(ctx, o.SessionID, queryData, o.helperModel)
	if err != nil {
		return result, err
	}
	result.TokenReport.MemorySummarizationTokens = tokenUsage
	return LLMResult{}, nil
}

func toolIsDeclared(tools AillmTools, name string) bool {
	for _, tool := range tools.Tools {
		if tool.Function != nil && tool.Function.Name == name {
			return true
		}
	}
	return false
}

// executeSearchAlgorithm executes the specified search algorithm to avoid code duplication
func (llm *LLMContainer) executeSearchAlgorithm(ctx context.Context, searchAlgorithm int, prefix, query string, rowCount int, threshold float32) ([]schema.Document, error) {
	switch searchAlgorithm {
	case SimilaritySearch:
		return llm.cosineSimilarity(ctx, prefix, query, rowCount, threshold)
	case KNearestNeighbors:
		return llm.findKNN(ctx, prefix, query, rowCount, threshold)
	case HybridSearch:
		return llm.hybridSearch(ctx, prefix, query, rowCount, threshold, nil)
	case LexicalSearch:
		return llm.performLexicalSearchOnly(ctx, prefix, query, rowCount, threshold)
	case SemanticSearch:
		return llm.semanticSearch(ctx, prefix, query, rowCount, threshold)
	default:
		return nil, errors.New("unknown search algorithm")
	}
}

// buildFallbackSearchPrefix constructs the fallback search prefix using the same
// index naming rules as the primary AskLLM search path.
func (llm *LLMContainer) buildFallbackSearchPrefix(o LLMCallOptions) string {
	prefix := "context:"
	if o.getEmbeddingPrefix() != "" {
		prefix += o.getEmbeddingPrefix() + ":"
	}
	if o.Index == "" {
		o.searchAll = true
	}
	if o.searchAll {
		prefix = "all:"
		if o.getEmbeddingPrefix() != "" {
			prefix += o.getEmbeddingPrefix() + ":"
		}
	} else {
		prefix += o.Index + ":"
	}
	if llm.FallbackLanguage != "" {
		prefix += llm.FallbackLanguage + ":"
	}
	return prefix
}

// initRegexPatterns initializes cached regex patterns for performance
func (llm *LLMContainer) initRegexPatterns() {
	if !llm.regexInit {
		llm.htmlRegex = regexp.MustCompile(`<[^>]+>`)
		llm.spacesRegex = regexp.MustCompile(`\s+`)
		llm.newlinesRegex = regexp.MustCompile(`\n+`)
		llm.regexInit = true
	}
}

// buildRagText efficiently builds the RAG text from documents using strings.Builder
func (llm *LLMContainer) buildRagText(resDocs []schema.Document, o LLMCallOptions) string {
	if len(resDocs) == 0 {
		return ""
	}

	var ragBuilder strings.Builder
	// Initialize cached regex patterns if needed
	if o.CotextCleanup {
		llm.initRegexPatterns()
	}

	for idx, doc := range resDocs {
		if idx > 0 {
			ragBuilder.WriteString("\n")
		}

		ragBuilder.WriteString("Chunk ")
		ragBuilder.WriteString(strconv.Itoa(idx + 1))
		ragBuilder.WriteString(":\n")

		if o.RagReferences {
			if rawKey := doc.Metadata["rawkey"]; rawKey != nil {
				rawKeyObject := LLMEmbeddingContent{}
				if err := json.Unmarshal([]byte(rawKey.(string)), &rawKeyObject); err == nil {
					ragBuilder.WriteString(`- Reference: {"id":"`)
					ragBuilder.WriteString(rawKeyObject.Id)
					ragBuilder.WriteString(`"}` + "\n")
				}
			}
		}

		content := doc.PageContent
		if o.CotextCleanup {
			content = llm.htmlRegex.ReplaceAllString(content, "")
			content = llm.spacesRegex.ReplaceAllString(content, " ")
			content = llm.newlinesRegex.ReplaceAllString(content, "\n")
			content = strings.TrimSpace(content)
		}

		ragBuilder.WriteString(content)
		ragBuilder.WriteString("\n\n")
	}

	return ragBuilder.String()
}

func extractMemoryData(input string) MemoryData {
	// Variable to store memory data
	var memoryData MemoryData

	// Split the input string based on "Assistant:"
	parts := strings.Split(input, "Assistant:")
	if len(parts) < 2 {
		return memoryData // Return empty if the input string doesn't have the expected structure
	}

	// Extract the part after "User:" and store it in Question
	userPart := strings.TrimSpace(parts[0])
	memoryData.Question = strings.TrimPrefix(userPart, "User:")

	// Extract the part after "Assistant:" and store it in Answer
	assistantPart := strings.TrimSpace(parts[1])
	memoryData.Answer = assistantPart

	// Here, you can add logic to extract Keys or any other data
	// For example, let's assume we extract Keys based on new lines
	memoryData.Keys = strings.Split(assistantPart, "\n")

	return memoryData
}
