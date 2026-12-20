package aillm

import (
	"context"
	"net/http"
	"strings"
	"testing"

	"github.com/tmc/langchaingo/llms"
)

func TestOpenAICompatibleSynchronousGeneration(t *testing.T) {
	var got capturedRequest
	server := newOpenAICompatServer(t, func(w http.ResponseWriter, r *http.Request, req capturedRequest) {
		got = req
		if r.URL.Path != "/chat/completions" {
			t.Errorf("unexpected path %s", r.URL.Path)
		}
		writeJSON(w, chatCompletionJSON("sync-ok"))
	})
	defer server.Close()

	controller := &OpenAIController{
		Config: LLMConfig{
			Apiurl:   server.URL,
			AiModel:  "custom-chat-model",
			APIToken: "secret-token",
		},
	}
	client, err := controller.NewLLMClient()
	if err != nil {
		t.Fatalf("NewLLMClient() error = %v", err)
	}
	resp, err := client.GenerateContent(context.Background(), []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "hello"),
	})
	if err != nil {
		t.Fatalf("GenerateContent() error = %v", err)
	}
	choice, err := firstChoice(resp)
	if err != nil {
		t.Fatalf("empty response: %v", err)
	}
	if choice.Content != "sync-ok" {
		t.Fatalf("content = %q", choice.Content)
	}
	if got.Authorization != "Bearer secret-token" {
		t.Fatalf("authorization header was not passed")
	}
	if got.Body["model"] != "custom-chat-model" {
		t.Fatalf("model = %#v", got.Body["model"])
	}
}

func TestOpenAICompatibleProviderErrorDoesNotLeakToken(t *testing.T) {
	server := newOpenAICompatServer(t, func(w http.ResponseWriter, r *http.Request, req capturedRequest) {
		http.Error(w, `{"error":{"message":"invalid request"}}`, http.StatusUnauthorized)
	})
	defer server.Close()

	controller := &OpenAIController{
		Config: LLMConfig{Apiurl: server.URL, AiModel: "test", APIToken: "super-secret-token"},
	}
	client, err := controller.NewLLMClient()
	if err != nil {
		t.Fatalf("NewLLMClient() error = %v", err)
	}
	_, err = client.GenerateContent(context.Background(), []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "hello"),
	})
	if err == nil {
		t.Fatal("expected provider error")
	}
	if containsSensitive(err.Error(), "super-secret-token") {
		t.Fatalf("error leaked API token: %v", err)
	}
}

func TestOpenAICompatibleCustomModelOverride(t *testing.T) {
	var gotModel any
	server := newOpenAICompatServer(t, func(w http.ResponseWriter, r *http.Request, req capturedRequest) {
		gotModel = req.Body["model"]
		writeChatResponse(w, req, "ok")
	})
	defer server.Close()

	controller := &OpenAIController{Config: LLMConfig{Apiurl: server.URL, AiModel: "default-model", APIToken: "token"}}
	llm := newAskLLMContainer(controller)
	_, err := llm.AskLLM("hello", llm.WithExactPrompt("hello"), llm.WithCustomModel("override-model"))
	if err != nil {
		t.Fatalf("AskLLM() error = %v", err)
	}
	if gotModel != "override-model" {
		t.Fatalf("model = %#v, want override-model", gotModel)
	}
}

func TestOpenAICompatibleMaxTokensUsesLegacyFieldForCompatibleProviders(t *testing.T) {
	var gotBody map[string]any
	server := newOpenAICompatServer(t, func(w http.ResponseWriter, r *http.Request, req capturedRequest) {
		gotBody = req.Body
		writeChatResponse(w, req, "ok")
	})
	defer server.Close()

	controller := &OpenAIController{Config: LLMConfig{Apiurl: server.URL, AiModel: "compat-model", APIToken: "token"}}
	llm := newAskLLMContainer(controller)
	_, err := llm.AskLLM("hello", llm.WithExactPrompt("hello"), llm.WithMaxTokens(32))
	if err != nil {
		t.Fatalf("AskLLM() error = %v", err)
	}
	if _, hasLegacy := gotBody["max_tokens"]; !hasLegacy {
		t.Fatalf("expected max_tokens for OpenAI-compatible provider, body=%#v", gotBody)
	}
	if _, hasModern := gotBody["max_completion_tokens"]; hasModern {
		t.Fatalf("did not expect max_completion_tokens for compatible provider, body=%#v", gotBody)
	}
}

func TestAskLLMTokenAccountingUsesProviderUsage(t *testing.T) {
	server := newOpenAICompatServer(t, func(w http.ResponseWriter, r *http.Request, req capturedRequest) {
		writeChatResponse(w, req, "counted")
	})
	defer server.Close()

	controller := &OpenAIController{Config: LLMConfig{Apiurl: server.URL, AiModel: "test", APIToken: "token"}}
	llm := newAskLLMContainer(controller)
	result, err := llm.AskLLM("hello", llm.WithExactPrompt("hello"))
	if err != nil {
		t.Fatalf("AskLLM() error = %v", err)
	}
	if result.TokenReport.CompletionTokens.InputTokens != 4 {
		t.Fatalf("input tokens = %d, want 4", result.TokenReport.CompletionTokens.InputTokens)
	}
	if result.TokenReport.CompletionTokens.OutputTokens != 2 {
		t.Fatalf("output tokens = %d, want 2", result.TokenReport.CompletionTokens.OutputTokens)
	}
}

func TestAskLLMEmptyChoicesReturnsError(t *testing.T) {
	client := &mockLLMClient{
		responses: []*llms.ContentResponse{{Choices: []*llms.ContentChoice{}}},
	}
	llm := newAskLLMContainer(client)
	_, err := llm.AskLLM("hello", llm.WithExactPrompt("hello"))
	if err == nil {
		t.Fatal("expected empty response error")
	}
}

func TestReasoningTokensAreNotMixedIntoDefaultStream(t *testing.T) {
	server := newOpenAICompatServer(t, func(w http.ResponseWriter, r *http.Request, req capturedRequest) {
		writeSSE(w, strings.Join([]string{
			`data: {"id":"1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"reasoning_content":"secret-thought"},"finish_reason":null}]}`,
			"",
			sseChunk("final-answer"),
			"data: [DONE]",
			"",
		}, "\n"))
	})
	defer server.Close()

	controller := &OpenAIController{Config: LLMConfig{Apiurl: server.URL, AiModel: "test", APIToken: "token"}}
	llm := newAskLLMContainer(controller)

	var contentChunks []string
	var reasoningChunks []string
	result, err := llm.AskLLM(
		"hello",
		llm.WithExactPrompt("hello"),
		llm.WithStreamingFunc(collectStream(&contentChunks)),
		llm.WithStreamingReasoningFunc(func(ctx context.Context, reasoningChunk, chunk []byte) error {
			if len(reasoningChunk) > 0 {
				reasoningChunks = append(reasoningChunks, string(reasoningChunk))
			}
			return nil
		}),
	)
	if err != nil {
		t.Fatalf("AskLLM() error = %v", err)
	}
	if strings.Contains(strings.Join(contentChunks, ""), "secret-thought") {
		t.Fatalf("reasoning leaked into default stream: %#v", contentChunks)
	}
	if strings.Join(contentChunks, "") != "final-answer" {
		t.Fatalf("content chunks = %#v", contentChunks)
	}
	if strings.Join(reasoningChunks, "") != "secret-thought" {
		t.Fatalf("reasoning chunks = %#v", reasoningChunks)
	}
	choice, choiceErr := firstChoice(result.Response)
	if choiceErr != nil {
		t.Fatalf("empty response: %v", choiceErr)
	}
	if choice.Content != "final-answer" {
		t.Fatalf("content = %q", choice.Content)
	}
}
