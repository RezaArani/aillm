package aillm

import (
	"context"
	"errors"
	"net/http"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tmc/langchaingo/llms"
)

func TestDeepInfraStreamingSSEComments(t *testing.T) {
	streamBody := strings.Join([]string{
		": ping - 2026-01-01T10:00:00Z",
		"",
		sseChunk("Hello"),
		": keep-alive",
		"",
		":comment-without-space",
		"",
		": OPENROUTER PROCESSING",
		"",
		"event: message",
		"id: 12345",
		"retry: 1000",
		sseChunk(" DeepInfra"),
		"data: [DONE]",
		"",
	}, "\n")

	var mu sync.Mutex
	var callbacks []string
	server := newOpenAICompatServer(t, func(w http.ResponseWriter, r *http.Request, req capturedRequest) {
		if r.URL.Path != "/chat/completions" {
			t.Errorf("unexpected path %s", r.URL.Path)
			http.NotFound(w, r)
			return
		}
		writeSSE(w, streamBody)
	})
	defer server.Close()

	controller := &OpenAIController{
		Config: LLMConfig{
			Apiurl:   server.URL,
			AiModel:  "deepinfra-chat",
			APIToken: "test-token",
		},
	}
	client, err := controller.NewLLMClient()
	if err != nil {
		t.Fatalf("NewLLMClient() error = %v", err)
	}

	resp, err := client.GenerateContent(context.Background(), []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "hello"),
	}, llms.WithStreamingFunc(func(ctx context.Context, chunk []byte) error {
		mu.Lock()
		defer mu.Unlock()
		if len(chunk) > 0 {
			callbacks = append(callbacks, string(chunk))
		}
		return nil
	}))
	if err != nil {
		t.Fatalf("GenerateContent() error = %v", err)
	}
	choice, err := firstChoice(resp)
	if err != nil {
		t.Fatalf("empty response: %v", err)
	}
	if choice.Content != "Hello DeepInfra" {
		t.Fatalf("content = %q, want %q", choice.Content, "Hello DeepInfra")
	}
	joined := strings.Join(callbacks, "")
	if joined != "Hello DeepInfra" {
		t.Fatalf("callback content = %q, want %q", joined, "Hello DeepInfra")
	}
	for _, chunk := range callbacks {
		if strings.Contains(chunk, "ping") || strings.Contains(chunk, "keep-alive") || strings.Contains(chunk, "OPENROUTER") || strings.HasPrefix(chunk, ":") {
			t.Fatalf("SSE comment reached user callback: %q", chunk)
		}
	}
}

func TestStreamingCallbackErrorIsPropagated(t *testing.T) {
	server := newOpenAICompatServer(t, func(w http.ResponseWriter, r *http.Request, req capturedRequest) {
		writeSSE(w, sseChunk("partial")+"data: [DONE]\n\n")
	})
	defer server.Close()

	controller := &OpenAIController{Config: LLMConfig{Apiurl: server.URL, AiModel: "test", APIToken: "token"}}
	client, err := controller.NewLLMClient()
	if err != nil {
		t.Fatalf("NewLLMClient() error = %v", err)
	}

	wantErr := errors.New("callback failed")
	_, err = client.GenerateContent(context.Background(), []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "hello"),
	}, llms.WithStreamingFunc(func(ctx context.Context, chunk []byte) error {
		return wantErr
	}))
	if err == nil {
		t.Fatal("expected callback error")
	}
	if !strings.Contains(err.Error(), wantErr.Error()) {
		t.Fatalf("error = %v, want to contain %q", err, wantErr.Error())
	}
}

func TestStreamingContextCancellation(t *testing.T) {
	started := make(chan struct{})
	server := newOpenAICompatServer(t, func(w http.ResponseWriter, r *http.Request, req capturedRequest) {
		flusher, _ := w.(http.Flusher)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(sseChunk("one")))
		if flusher != nil {
			flusher.Flush()
		}
		close(started)
		select {
		case <-r.Context().Done():
			return
		case <-time.After(5 * time.Second):
		}
		_, _ = w.Write([]byte(sseChunk("two") + "data: [DONE]\n\n"))
	})
	defer server.Close()

	controller := &OpenAIController{Config: LLMConfig{Apiurl: server.URL, AiModel: "test", APIToken: "token"}}
	client, err := controller.NewLLMClient()
	if err != nil {
		t.Fatalf("NewLLMClient() error = %v", err)
	}

	before := runtime.NumGoroutine()
	ctx, cancel := context.WithCancel(context.Background())
	errCh := make(chan error, 1)
	go func() {
		_, genErr := client.GenerateContent(ctx, []llms.MessageContent{
			llms.TextParts(llms.ChatMessageTypeHuman, "hello"),
		}, llms.WithStreamingFunc(func(ctx context.Context, chunk []byte) error {
			return nil
		}))
		errCh <- genErr
	}()

	select {
	case <-started:
	case <-time.After(2 * time.Second):
		t.Fatal("stream did not start")
	}
	cancel()

	select {
	case <-errCh:
		// Cancellation must terminate the in-flight stream promptly.
	case <-time.After(2 * time.Second):
		t.Fatal("cancelled stream did not return")
	}

	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if runtime.NumGoroutine() <= before+2 {
			return
		}
		time.Sleep(50 * time.Millisecond)
	}
	t.Fatalf("possible goroutine leak: before=%d after=%d", before, runtime.NumGoroutine())
}

func TestStreamingPrematureTermination(t *testing.T) {
	server := newOpenAICompatServer(t, func(w http.ResponseWriter, r *http.Request, req capturedRequest) {
		writeSSE(w, sseChunk("partial"))
	})
	defer server.Close()

	controller := &OpenAIController{Config: LLMConfig{Apiurl: server.URL, AiModel: "test", APIToken: "token"}}
	client, err := controller.NewLLMClient()
	if err != nil {
		t.Fatalf("NewLLMClient() error = %v", err)
	}

	resp, err := client.GenerateContent(context.Background(), []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "hello"),
	}, llms.WithStreamingFunc(func(ctx context.Context, chunk []byte) error {
		return nil
	}))
	if err != nil {
		t.Fatalf("premature stream should return accumulated content, error = %v", err)
	}
	choice, choiceErr := firstChoice(resp)
	if choiceErr != nil {
		t.Fatalf("empty response: %v", choiceErr)
	}
	if choice.Content != "partial" {
		t.Fatalf("content = %q, want partial", choice.Content)
	}
}

func TestAskLLMStreamingDoesNotDuplicateCallbacks(t *testing.T) {
	server := newOpenAICompatServer(t, func(w http.ResponseWriter, r *http.Request, req capturedRequest) {
		writeSSE(w, sseChunk("Hello")+sseChunk(" world")+"data: [DONE]\n\n")
	})
	defer server.Close()

	controller := &OpenAIController{Config: LLMConfig{Apiurl: server.URL, AiModel: "test", APIToken: "token"}}
	llm := newAskLLMContainer(controller)

	var chunks []string
	result, err := llm.AskLLM("hello", llm.WithExactPrompt("hello"), llm.WithIgnoreSecurityCheck(true), llm.WithStreamingFunc(collectStream(&chunks)))
	if err != nil {
		t.Fatalf("AskLLM() error = %v", err)
	}
	if strings.Join(chunks, "") != "Hello world" {
		t.Fatalf("chunks = %#v", chunks)
	}
	choice, choiceErr := firstChoice(result.Response)
	if choiceErr != nil {
		t.Fatalf("empty response: %v", choiceErr)
	}
	if choice.Content != "Hello world" {
		t.Fatalf("content = %q", choice.Content)
	}
}
