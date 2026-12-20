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
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/tmc/langchaingo/llms"
)

func TestOpenAIEmbeddingDimensionRequests(t *testing.T) {
	tests := []struct {
		name           string
		dimension      int
		initPath       string
		wantDimensions bool
	}{
		{
			name:           "init embedding omits dimensions when unset",
			dimension:      0,
			initPath:       "InitEmbedding",
			wantDimensions: false,
		},
		{
			name:           "init embedding includes configured dimensions",
			dimension:      256,
			initPath:       "InitEmbedding",
			wantDimensions: true,
		},
		{
			name:           "openai controller omits dimensions when unset",
			dimension:      0,
			initPath:       "NewLLMClient",
			wantDimensions: false,
		},
		{
			name:           "openai controller includes configured dimensions",
			dimension:      512,
			initPath:       "NewLLMClient",
			wantDimensions: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var gotBody map[string]any
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != "/embeddings" {
					t.Errorf("unexpected path %s", r.URL.Path)
					http.NotFound(w, r)
					return
				}
				body, err := io.ReadAll(r.Body)
				if err != nil {
					t.Errorf("read request body: %v", err)
					http.Error(w, err.Error(), http.StatusInternalServerError)
					return
				}
				if err := json.Unmarshal(body, &gotBody); err != nil {
					t.Errorf("decode request body: %v", err)
					http.Error(w, err.Error(), http.StatusBadRequest)
					return
				}
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"object":"list","data":[{"object":"embedding","embedding":[0.1,0.2],"index":0}],"model":"test-embedding-model","usage":{"prompt_tokens":1,"total_tokens":1}}`))
			}))
			defer server.Close()

			controller := &OpenAIController{
				Config: LLMConfig{
					Apiurl:             server.URL,
					AiModel:            "test-embedding-model",
					APIToken:           "test-token",
					EmbeddingDimension: tt.dimension,
				},
			}

			switch tt.initPath {
			case "InitEmbedding":
				llm := LLMContainer{Embedder: controller}
				if err := llm.InitEmbedding(); err != nil {
					t.Fatalf("InitEmbedding() error = %v", err)
				}
			case "NewLLMClient":
				if _, err := controller.NewLLMClient(); err != nil {
					t.Fatalf("NewLLMClient() error = %v", err)
				}
			default:
				t.Fatalf("unknown init path %s", tt.initPath)
			}

			embedder, err := controller.NewEmbedder()
			if err != nil {
				t.Fatalf("NewEmbedder() error = %v", err)
			}
			if _, err := embedder.EmbedQuery(context.Background(), "hello"); err != nil {
				t.Fatalf("EmbedQuery() error = %v", err)
			}

			if gotBody == nil {
				t.Fatal("embedding request was not captured")
			}
			rawDimensions, hasDimensions := gotBody["dimensions"]
			if tt.wantDimensions {
				if !hasDimensions {
					t.Fatalf("request omitted dimensions, body = %#v", gotBody)
				}
				gotDimension, ok := rawDimensions.(float64)
				if !ok {
					t.Fatalf("dimensions type = %T, want number", rawDimensions)
				}
				if int(gotDimension) != tt.dimension {
					t.Fatalf("dimensions = %v, want %d", rawDimensions, tt.dimension)
				}
			} else if hasDimensions {
				t.Fatalf("request included dimensions = %#v, want omitted", rawDimensions)
			}
		})
	}
}

func TestOpenAIChatRequestIgnoresEmbeddingDimension(t *testing.T) {
	var gotBody map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/chat/completions" {
			t.Errorf("unexpected path %s", r.URL.Path)
			http.NotFound(w, r)
			return
		}
		body, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("read request body: %v", err)
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		if err := json.Unmarshal(body, &gotBody); err != nil {
			t.Errorf("decode request body: %v", err)
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"chatcmpl-test","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`))
	}))
	defer server.Close()

	controller := &OpenAIController{
		Config: LLMConfig{
			Apiurl:             server.URL,
			AiModel:            "test-chat-model",
			APIToken:           "test-token",
			EmbeddingDimension: 256,
		},
	}
	client, err := controller.NewLLMClient()
	if err != nil {
		t.Fatalf("NewLLMClient() error = %v", err)
	}
	if _, err := client.GenerateContent(context.Background(), []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "hello"),
	}); err != nil {
		t.Fatalf("GenerateContent() error = %v", err)
	}
	if gotBody == nil {
		t.Fatal("chat request was not captured")
	}
	if _, hasDimensions := gotBody["dimensions"]; hasDimensions {
		t.Fatalf("chat request included dimensions, body = %#v", gotBody)
	}
	if gotBody["model"] != "test-chat-model" {
		t.Fatalf("chat model = %#v, want test-chat-model", gotBody["model"])
	}
}

func TestOpenAIEmbeddingUsesConfiguredModelAndBaseURL(t *testing.T) {
	var gotBody map[string]any
	var gotPath string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		body, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("read request body: %v", err)
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		if err := json.Unmarshal(body, &gotBody); err != nil {
			t.Errorf("decode request body: %v", err)
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"object":"list","data":[{"object":"embedding","embedding":[0.1,0.2],"index":0}],"model":"custom-embed","usage":{"prompt_tokens":1,"total_tokens":1}}`))
	}))
	defer server.Close()

	controller := &OpenAIController{
		Config: LLMConfig{
			Apiurl:   server.URL + "/v1",
			AiModel:  "custom-embed",
			APIToken: "test-token",
		},
	}
	if _, err := controller.NewLLMClient(); err != nil {
		t.Fatalf("NewLLMClient() error = %v", err)
	}
	embedder, err := controller.NewEmbedder()
	if err != nil {
		t.Fatalf("NewEmbedder() error = %v", err)
	}
	if _, err := embedder.EmbedQuery(context.Background(), "hello"); err != nil {
		t.Fatalf("EmbedQuery() error = %v", err)
	}
	if gotPath != "/v1/embeddings" {
		t.Fatalf("path = %q, want /v1/embeddings", gotPath)
	}
	if gotBody["model"] != "custom-embed" {
		t.Fatalf("model = %#v, want custom-embed", gotBody["model"])
	}
}
