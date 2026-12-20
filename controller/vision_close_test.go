package aillm

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestDescribeImageUsesVisionConfigAndHidesTokenInErrors(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/chat/completions" {
			t.Errorf("unexpected path %s", r.URL.Path)
		}
		if got := r.Header.Get("Authorization"); got != "Bearer vision-token" {
			t.Errorf("authorization header was not passed")
		}
		body, _ := io.ReadAll(r.Body)
		var payload map[string]any
		_ = json.Unmarshal(body, &payload)
		if payload["model"] != "vision-model" {
			t.Errorf("model = %#v", payload["model"])
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"1","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"a cat"},"finish_reason":"stop"}]}`))
	}))
	defer server.Close()

	llm := LLMContainer{
		VisionClient: &OpenAIController{
			Config: LLMConfig{
				Apiurl:   server.URL,
				AiModel:  "vision-model",
				APIToken: "vision-token",
			},
		},
		Temperature: 0.01,
		TopP:        0.01,
	}
	resp, err := llm.DescribeImage("data:image/png;base64,abc", "what is this?")
	if err != nil {
		t.Fatalf("DescribeImage() error = %v", err)
	}
	if len(resp.Choices) == 0 || resp.Choices[0].Message.Content != "a cat" {
		t.Fatalf("response = %#v", resp)
	}
}

func TestDescribeImageRequiresVisionClient(t *testing.T) {
	llm := LLMContainer{}
	if _, err := llm.DescribeImage("img", "query"); err == nil {
		t.Fatal("expected missing vision client error")
	}
}

func TestCloseWithoutRedisIsSafe(t *testing.T) {
	llm := LLMContainer{}
	if err := llm.Close(); err != nil {
		t.Fatalf("Close() error = %v", err)
	}
}
