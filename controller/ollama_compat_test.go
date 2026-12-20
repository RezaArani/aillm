package aillm

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/tmc/langchaingo/llms"
)

func TestOllamaChatCompatibility(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/chat" {
			t.Errorf("unexpected path %s", r.URL.Path)
			http.NotFound(w, r)
			return
		}
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decode body: %v", err)
		}
		if body["model"] != "llama3.1" {
			t.Errorf("model = %#v", body["model"])
		}
		w.Header().Set("Content-Type", "application/x-ndjson")
		_, _ = w.Write([]byte(`{"model":"llama3.1","message":{"role":"assistant","content":"ollama-ok"},"done":true}` + "\n"))
	}))
	defer server.Close()

	controller := &OllamaController{
		Config: LLMConfig{
			Apiurl:  server.URL,
			AiModel: "llama3.1",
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
	if choice.Content != "ollama-ok" {
		t.Fatalf("content = %q", choice.Content)
	}
}

func TestOllamaInvalidURL(t *testing.T) {
	controller := &OllamaController{
		Config: LLMConfig{Apiurl: "://bad-url", AiModel: "llama3.1"},
	}
	if _, err := controller.NewLLMClient(); err == nil {
		t.Fatal("expected invalid URL error")
	}
}
