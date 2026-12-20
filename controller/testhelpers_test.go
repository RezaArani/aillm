package aillm

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/tmc/langchaingo/embeddings"
	"github.com/tmc/langchaingo/llms"
)

type stubEmbedder struct{}

func (s *stubEmbedder) NewEmbedder() (embeddings.Embedder, error) {
	return nil, nil
}

func (s *stubEmbedder) initialized() bool {
	return true
}

type capturedRequest struct {
	Path          string
	Authorization string
	Body          map[string]any
	RawBody       []byte
}

type mockLLMClient struct {
	mu        sync.Mutex
	responses []*llms.ContentResponse
	errs      []error
	calls     [][]llms.MessageContent
	options   [][]llms.CallOption
	config    LLMConfig
}

func (m *mockLLMClient) NewLLMClient() (llms.Model, error) {
	return m, nil
}

func (m *mockLLMClient) GetConfig() LLMConfig {
	return m.config
}

func (m *mockLLMClient) Call(ctx context.Context, prompt string, options ...llms.CallOption) (string, error) {
	resp, err := m.GenerateContent(ctx, []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, prompt)}, options...)
	if err != nil {
		return "", err
	}
	choice, choiceErr := firstChoice(resp)
	if choiceErr != nil {
		return "", choiceErr
	}
	return choice.Content, nil
}

func (m *mockLLMClient) GenerateContent(ctx context.Context, messages []llms.MessageContent, options ...llms.CallOption) (*llms.ContentResponse, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.calls = append(m.calls, messages)
	m.options = append(m.options, options)

	opts := llms.CallOptions{}
	for _, opt := range options {
		opt(&opts)
	}

	idx := len(m.calls) - 1
	if idx < len(m.errs) && m.errs[idx] != nil {
		return nil, m.errs[idx]
	}
	if idx >= len(m.responses) {
		return nil, fmt.Errorf("unexpected mock LLM call %d", idx+1)
	}
	resp := m.responses[idx]
	if opts.StreamingFunc != nil && resp != nil {
		if choice, err := firstChoice(resp); err == nil && choice.Content != "" {
			if streamErr := opts.StreamingFunc(ctx, []byte(choice.Content)); streamErr != nil {
				return nil, streamErr
			}
		}
	}
	return resp, nil
}

func textResponse(content string) *llms.ContentResponse {
	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{{
			Content: content,
			GenerationInfo: map[string]any{
				"PromptTokens":     3,
				"CompletionTokens": 5,
				"TotalTokens":      8,
			},
		}},
	}
}

func toolCallResponse(id, name, args string) *llms.ContentResponse {
	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{{
			ToolCalls: []llms.ToolCall{{
				ID:   id,
				Type: "function",
				FunctionCall: &llms.FunctionCall{
					Name:      name,
					Arguments: args,
				},
			}},
		}},
	}
}

func newAskLLMContainer(client LLMClient) LLMContainer {
	return LLMContainer{
		LLMClient:        client,
		SearchAlgorithm:  NoSearch,
		AllowHallucinate: true,
		Temperature:      0.01,
		TopP:             0.01,
	}
}

func decodeJSONBody(t *testing.T, r *http.Request) map[string]any {
	t.Helper()
	raw, err := io.ReadAll(r.Body)
	if err != nil {
		t.Fatalf("read body: %v", err)
	}
	var body map[string]any
	if len(raw) == 0 {
		return body
	}
	if err := json.Unmarshal(raw, &body); err != nil {
		t.Fatalf("decode body: %v body=%s", err, raw)
	}
	return body
}

func writeJSON(w http.ResponseWriter, payload string) {
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write([]byte(payload))
}

func writeSSE(w http.ResponseWriter, payload string) {
	w.Header().Set("Content-Type", "text/event-stream")
	_, _ = w.Write([]byte(payload))
}

func newOpenAICompatServer(t *testing.T, handler func(http.ResponseWriter, *http.Request, capturedRequest)) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		req := capturedRequest{
			Path:          r.URL.Path,
			Authorization: r.Header.Get("Authorization"),
			RawBody:       nil,
		}
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("read request: %v", err)
			http.Error(w, "read error", http.StatusInternalServerError)
			return
		}
		req.RawBody = raw
		if len(raw) > 0 {
			_ = json.Unmarshal(raw, &req.Body)
		}
		handler(w, r, req)
	}))
}

func chatCompletionJSON(content string) string {
	return fmt.Sprintf(`{"id":"chatcmpl-test","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":%q},"finish_reason":"stop"}],"usage":{"prompt_tokens":4,"completion_tokens":2,"total_tokens":6}}`, content)
}

func writeChatResponse(w http.ResponseWriter, req capturedRequest, content string) {
	stream, _ := req.Body["stream"].(bool)
	if stream {
		writeSSE(w, sseChunk(content)+"data: {\"id\":\"1\",\"object\":\"chat.completion.chunk\",\"choices\":[],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":2,\"total_tokens\":6}}\n\ndata: [DONE]\n\n")
		return
	}
	writeJSON(w, chatCompletionJSON(content))
}

func sseChunk(content string) string {
	return fmt.Sprintf("data: {\"id\":\"1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":%q},\"finish_reason\":null}]}\n\n", content)
}

func collectStream(chunks *[]string) func(context.Context, []byte) error {
	return func(ctx context.Context, chunk []byte) error {
		if len(chunk) == 0 {
			return nil
		}
		*chunks = append(*chunks, string(chunk))
		return nil
	}
}

func containsSensitive(value, secret string) bool {
	return secret != "" && strings.Contains(value, secret)
}
