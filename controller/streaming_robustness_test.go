package aillm

import (
	"context"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/tmc/langchaingo/llms"
)

func TestStreamingFragmentedWritesAndEmptyChunks(t *testing.T) {
	server := newOpenAICompatServer(t, func(w http.ResponseWriter, r *http.Request, req capturedRequest) {
		flusher, _ := w.(http.Flusher)
		w.Header().Set("Content-Type", "text/event-stream")
		parts := []string{
			": ping - 2026-01-01T10:00:00Z\n\n",
			"data: {\"id\":\"1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hel",
			"lo\"},\"finish_reason\":null}]}\n\n",
			"data: {\"id\":\"1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":null}]}\n\n",
			sseChunk(" world"),
			"data: [DONE]\n\n",
		}
		for _, part := range parts {
			_, _ = io.WriteString(w, part)
			if flusher != nil {
				flusher.Flush()
			}
			time.Sleep(5 * time.Millisecond)
		}
	})
	defer server.Close()

	controller := &OpenAIController{Config: LLMConfig{Apiurl: server.URL, AiModel: "test", APIToken: "token"}}
	client, err := controller.NewLLMClient()
	if err != nil {
		t.Fatalf("NewLLMClient() error = %v", err)
	}
	var chunks []string
	resp, err := client.GenerateContent(context.Background(), []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "hello"),
	}, llms.WithStreamingFunc(collectStream(&chunks)))
	if err != nil {
		t.Fatalf("GenerateContent() error = %v", err)
	}
	choice, choiceErr := firstChoice(resp)
	if choiceErr != nil {
		t.Fatalf("empty response: %v", choiceErr)
	}
	if choice.Content != "Hello world" {
		t.Fatalf("content = %q", choice.Content)
	}
	if strings.Join(chunks, "") != "Hello world" {
		t.Fatalf("chunks = %#v", chunks)
	}
}

func TestStreamingMalformedJSONIsSkippedByUpstreamParser(t *testing.T) {
	server := newOpenAICompatServer(t, func(w http.ResponseWriter, r *http.Request, req capturedRequest) {
		writeSSE(w, sseChunk("good")+"data: {not-json\n\n"+sseChunk(" end")+"data: [DONE]\n\n")
	})
	defer server.Close()

	controller := &OpenAIController{Config: LLMConfig{Apiurl: server.URL, AiModel: "test", APIToken: "token"}}
	client, err := controller.NewLLMClient()
	if err != nil {
		t.Fatalf("NewLLMClient() error = %v", err)
	}
	resp, err := client.GenerateContent(context.Background(), []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "hello"),
	}, llms.WithStreamingFunc(func(ctx context.Context, chunk []byte) error { return nil }))
	if err != nil {
		t.Fatalf("upstream parser currently skips malformed JSON, error = %v", err)
	}
	choice, choiceErr := firstChoice(resp)
	if choiceErr != nil {
		t.Fatalf("empty response: %v", choiceErr)
	}
	if choice.Content != "good end" {
		t.Fatalf("content = %q, want good end", choice.Content)
	}
}

func TestStreamingToolCallDeltasAndUsage(t *testing.T) {
	server := newOpenAICompatServer(t, func(w http.ResponseWriter, r *http.Request, req capturedRequest) {
		writeSSE(w, strings.Join([]string{
			`data: {"id":"1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"location\":"}}]},"finish_reason":null}]}`,
			"",
			`data: {"id":"1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"Paris\"}"}}]},"finish_reason":null}]}`,
			"",
			`data: {"id":"1","object":"chat.completion.chunk","choices":[],"usage":{"prompt_tokens":9,"completion_tokens":4,"total_tokens":13}}`,
			"",
			"data: [DONE]",
			"",
		}, "\n"))
	})
	defer server.Close()

	controller := &OpenAIController{Config: LLMConfig{Apiurl: server.URL, AiModel: "test", APIToken: "token"}}
	client, err := controller.NewLLMClient()
	if err != nil {
		t.Fatalf("NewLLMClient() error = %v", err)
	}
	resp, err := client.GenerateContent(context.Background(), []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "weather"),
	}, llms.WithTools([]llms.Tool{{Type: "function", Function: &llms.FunctionDefinition{Name: "get_weather"}}}), llms.WithStreamingFunc(func(ctx context.Context, chunk []byte) error {
		return nil
	}))
	if err != nil {
		t.Fatalf("GenerateContent() error = %v", err)
	}
	choice, choiceErr := firstChoice(resp)
	if choiceErr != nil {
		t.Fatalf("empty response: %v", choiceErr)
	}
	if len(choice.ToolCalls) != 1 {
		t.Fatalf("tool calls = %#v", choice.ToolCalls)
	}
	if choice.ToolCalls[0].ID != "call_1" || choice.ToolCalls[0].FunctionCall == nil || choice.ToolCalls[0].FunctionCall.Arguments != `{"location":"Paris"}` {
		t.Fatalf("reconstructed tool call = %#v", choice.ToolCalls[0])
	}
}

func TestAskLLMMaxTokensOverrideUsesModernField(t *testing.T) {
	var gotBody map[string]any
	server := newOpenAICompatServer(t, func(w http.ResponseWriter, r *http.Request, req capturedRequest) {
		gotBody = req.Body
		writeChatResponse(w, req, "ok")
	})
	defer server.Close()

	controller := &OpenAIController{Config: LLMConfig{Apiurl: server.URL, AiModel: "compat-model", APIToken: "token", MaxTokensField: MaxTokensFieldModern}}
	llm := newAskLLMContainer(controller)
	if _, err := llm.AskLLM("hello", llm.WithExactPrompt("hello"), llm.WithMaxTokens(16)); err != nil {
		t.Fatalf("AskLLM() error = %v", err)
	}
	if _, hasModern := gotBody["max_completion_tokens"]; !hasModern {
		t.Fatalf("expected max_completion_tokens override, body=%#v", gotBody)
	}
	if _, hasLegacy := gotBody["max_tokens"]; hasLegacy {
		t.Fatalf("did not expect max_tokens with modern override, body=%#v", gotBody)
	}
}

func TestAskLLMTemperatureIsSent(t *testing.T) {
	var gotBody map[string]any
	server := newOpenAICompatServer(t, func(w http.ResponseWriter, r *http.Request, req capturedRequest) {
		gotBody = req.Body
		writeChatResponse(w, req, "ok")
	})
	defer server.Close()

	controller := &OpenAIController{Config: LLMConfig{Apiurl: server.URL, AiModel: "test", APIToken: "token"}}
	llm := newAskLLMContainer(controller)
	llm.Temperature = 0.2
	if _, err := llm.AskLLM("hello", llm.WithExactPrompt("hello")); err != nil {
		t.Fatalf("AskLLM() error = %v", err)
	}
	if gotBody["temperature"] != 0.2 {
		t.Fatalf("temperature = %#v", gotBody["temperature"])
	}
}
