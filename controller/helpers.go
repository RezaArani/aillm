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
	"errors"
	"fmt"
	"net/url"
	"strings"

	"github.com/tmc/langchaingo/llms"
	"github.com/tmc/langchaingo/llms/openai"
)

func ensureContext(ctx context.Context) context.Context {
	if ctx == nil {
		return context.Background()
	}
	return ctx
}

func firstChoice(resp *llms.ContentResponse) (*llms.ContentChoice, error) {
	if resp == nil || len(resp.Choices) == 0 || resp.Choices[0] == nil {
		return nil, errors.New("empty response from model")
	}
	return resp.Choices[0], nil
}

func generationInfoInt(info map[string]any, key string) (int, bool) {
	if info == nil {
		return 0, false
	}
	switch v := info[key].(type) {
	case int:
		return v, true
	case int32:
		return int(v), true
	case int64:
		return int(v), true
	case float64:
		return int(v), true
	default:
		return 0, false
	}
}

func isOfficialOpenAIURL(apiURL string) bool {
	trimmed := strings.TrimSpace(apiURL)
	if trimmed == "" {
		return true
	}
	parsed, err := url.Parse(trimmed)
	if err != nil {
		return strings.Contains(strings.ToLower(trimmed), "api.openai.com")
	}
	host := strings.ToLower(parsed.Host)
	return host == "api.openai.com" || strings.HasSuffix(host, ".openai.com")
}

const (
	MaxTokensFieldLegacy = "max_tokens"
	MaxTokensFieldModern = "max_completion_tokens"
)

func useLegacyMaxTokens(cfg LLMConfig) bool {
	switch strings.ToLower(strings.TrimSpace(cfg.MaxTokensField)) {
	case MaxTokensFieldLegacy:
		return true
	case MaxTokensFieldModern:
		return false
	default:
		return !isOfficialOpenAIURL(cfg.Apiurl)
	}
}

func appendMaxTokenOptions(opts []llms.CallOption, maxTokens int, cfg LLMConfig) []llms.CallOption {
	if maxTokens <= 0 {
		return opts
	}
	opts = append(opts, llms.WithMaxTokens(maxTokens))
	if useLegacyMaxTokens(cfg) {
		opts = append(opts, openai.WithLegacyMaxTokensField())
	}
	return opts
}

func joinAPIURL(baseURL, suffix string) string {
	baseURL = strings.TrimSpace(baseURL)
	if baseURL == "" {
		baseURL = "https://api.openai.com/v1"
	}
	return strings.TrimRight(baseURL, "/") + "/" + strings.TrimLeft(suffix, "/")
}

func redisURLWithAuth(host, username, password string) string {
	if username != "" && password != "" {
		return "redis://" + url.UserPassword(username, password).String() + "@" + host
	}
	if password != "" {
		return "redis://" + url.UserPassword("", password).String() + "@" + host
	}
	return "redis://" + host
}

func wrapInitEmbeddingError(err error) error {
	if err == nil {
		return nil
	}
	return fmt.Errorf("embedding initialization failed: %w", err)
}

func isIndexAlreadyExists(err error) bool {
	if err == nil {
		return false
	}
	return strings.Contains(strings.ToLower(err.Error()), "index already exists")
}
