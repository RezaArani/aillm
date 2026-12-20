package aillm

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
)

func TestDescribeImageFromFile(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var payload map[string]any
		_ = json.Unmarshal(body, &payload)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"1","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"pixel"},"finish_reason":"stop"}]}`))
	}))
	defer server.Close()

	png := []byte{
		0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d,
		0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
		0x08, 0x06, 0x00, 0x00, 0x00, 0x1f, 0x15, 0xc4, 0x89, 0x00, 0x00, 0x00,
		0x0a, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x00, 0x01, 0x00, 0x00,
		0x05, 0x00, 0x01, 0x0d, 0x0a, 0x2d, 0xb4, 0x00, 0x00, 0x00, 0x00, 0x49,
		0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
	}
	path := filepath.Join(t.TempDir(), "pixel.png")
	if err := os.WriteFile(path, png, 0o644); err != nil {
		t.Fatal(err)
	}

	llm := LLMContainer{
		VisionClient: &OpenAIController{Config: LLMConfig{Apiurl: server.URL, AiModel: "vision-model", APIToken: "vision-token"}},
		Temperature:  0.01,
		TopP:         0.01,
	}
	resp, err := llm.DescribeImageFromFile(path, "what is this?")
	if err != nil {
		t.Fatalf("DescribeImageFromFile() error = %v", err)
	}
	if len(resp.Choices) == 0 || resp.Choices[0].Message.Content != "pixel" {
		t.Fatalf("response = %#v", resp)
	}
}

func TestCleanEmbeddingsRequiresConfirmation(t *testing.T) {
	llm := LLMContainer{}
	if err := llm.CleanEmbeddings("no", "prefix"); err != nil {
		t.Fatalf("CleanEmbeddings() error = %v", err)
	}
}
