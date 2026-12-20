package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"strings"

	aillm "github.com/RezaArani/aillm/controller"
)

const (
	embeddingPrefix = "deepinfraexample"
	embeddingIndex  = "SemMapas"
)

// DeepInfra exposes an OpenAI-compatible API.
// Chat and embeddings use different models, so this example configures two OpenAIController clients.
//
// Environment variables:
//
//	DEEPINFRA_API_KEY or LLM_API_KEY or APITOKEN
//	LLM_API_URL     optional, defaults to https://api.deepinfra.com/v1/openai
//	LLM_MODEL       optional, defaults to meta-llama/Llama-4-Scout-17B-16E-Instruct
//	REDIS_HOST      optional, defaults to localhost:6379
//	REDIS_PASSWORD  optional
//
// This example writes only under the isolated prefix "deepinfraexample".
// It does not delete Redis keys or indexes.
func main() {
	log.Println("DeepInfra example:")

	apiToken := firstEnv("DEEPINFRA_API_KEY", "LLM_API_KEY", "APITOKEN")
	if apiToken == "" {
		log.Fatal("set DEEPINFRA_API_KEY, LLM_API_KEY, or APITOKEN")
	}

	apiURL := firstEnv("LLM_API_URL")
	if apiURL == "" {
		apiURL = "https://api.deepinfra.com/v1/openai"
	}

	chatModel := firstEnv("LLM_MODEL")
	if chatModel == "" {
		chatModel = "meta-llama/Llama-4-Scout-17B-16E-Instruct"
	}

	redisHost := strings.TrimSpace(os.Getenv("REDIS_HOST"))
	if redisHost == "" {
		redisHost = "localhost:6379"
	}

	embeddingClient := &aillm.OpenAIController{
		Config: aillm.LLMConfig{
			Apiurl:   apiURL,
			AiModel:  "Qwen/Qwen3-Embedding-8B",
			APIToken: apiToken,
		},
	}

	llmClient := &aillm.OpenAIController{
		Config: aillm.LLMConfig{
			Apiurl:   apiURL,
			AiModel:  chatModel,
			APIToken: apiToken,
		},
	}

	llm := aillm.LLMContainer{
		Embedder:       embeddingClient,
		LLMClient:      llmClient,
		ScoreThreshold: 0.1,
		RedisClient: aillm.RedisClient{
			Host:     redisHost,
			Password: os.Getenv("REDIS_PASSWORD"),
		},
	}

	if err := llm.Init(); err != nil {
		log.Fatal(err)
	}

	log.Println("Embedding:")
	if err := embedd(llm); err != nil {
		log.Fatal(err)
	}

	askKLLM(llm, "What is SemMapas?")
	askKLLM(llm, "Where did it launch?")
}

func askKLLM(llm aillm.LLMContainer, query string) {
	log.Println("LLM Reply to " + query + ":")
	result, err := llm.AskLLM(
		query,
		llm.WithStreamingFunc(printChunk),
		llm.WithEmbeddingPrefix(embeddingPrefix),
		llm.WithEmbeddingIndex(embeddingIndex),
	)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println()
	log.Println("Reference Documents:", len(result.RagDocs))
	for i, doc := range result.RagDocs {
		preview := doc.PageContent
		if len(preview) > 80 {
			preview = preview[:80]
		}
		log.Printf("  %d. score=%.4f %s\n", i+1, doc.Score, preview)
	}
}

func embedd(llm aillm.LLMContainer) error {
	contents := aillm.LLMEmbeddingContent{
		Text: enRawText,
	}
	result, err := llm.EmbeddText(
		embeddingIndex,
		contents,
		llm.WithEmbeddingPrefix(embeddingPrefix),
		llm.WithLimitGeneralEmbedding(true),
	)
	if err != nil {
		return err
	}
	stored := 0
	for _, content := range result.Contents {
		stored += len(content.Keys)
	}
	log.Println("Stored embedding chunks:", stored)
	return nil
}

func printChunk(ctx context.Context, chunk []byte) error {
	fmt.Print(string(chunk))
	return nil
}

func firstEnv(keys ...string) string {
	for _, key := range keys {
		if value := strings.TrimSpace(os.Getenv(key)); value != "" {
			return value
		}
	}
	return ""
}

const enRawText = `Welcome to SemMapas, your strategic partner in enhancing local engagement and tourism development. Designed specifically for businesses and municipalities, SemMapas offers a powerful platform to connect with residents and visitors alike, driving growth and prosperity in your community.
With SemMapas, you can effortlessly map out venues, highlight points of interest, and provide real-time updates to ensure smooth navigation for attendees. Our user-friendly interface and customizable options make it easy to tailor the experience to your specific event or business requirements.
Our platform goes beyond traditional mapping services, offering a comprehensive suite of features tailored to meet the diverse needs of event organizers and businesses alike. From tourism guides to event navigation, SemMapas empowers you to create immersive experiences that captivate your audience and enhance their journey.
Our project has been launched since 2023 in Portugal.
`
