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
	"fmt"
	"strconv"
	"strings"

	"github.com/redis/go-redis/v9"
	"github.com/tmc/langchaingo/embeddings"
)

func embeddingDimensionMismatchError(indexName string, indexDim, embeddingDim int) error {
	return fmt.Errorf("embedding dimension mismatch for index %q: index has %d dimensions, current embeddings have %d; rebuild the index with a user-controlled migration before mixing vectors", indexName, indexDim, embeddingDim)
}

func (llm *LLMContainer) currentEmbeddingDimension(ctx context.Context, embedder embeddings.Embedder) (int, error) {
	ctx = ensureContext(ctx)
	vector, err := embedder.EmbedQuery(ctx, "aillm-dimension-probe")
	if err != nil {
		return 0, fmt.Errorf("unable to determine embedding dimension: %w", err)
	}
	if len(vector) == 0 {
		return 0, fmt.Errorf("embedding provider returned an empty vector")
	}
	if llm != nil {
		if cfg := embeddingConfig(llm); cfg.EmbeddingDimension > 0 && cfg.EmbeddingDimension != len(vector) {
			return 0, fmt.Errorf("configured EmbeddingDimension %d does not match generated embedding length %d", cfg.EmbeddingDimension, len(vector))
		}
	}
	return len(vector), nil
}

func embeddingConfig(llm *LLMContainer) LLMConfig {
	if llm == nil || llm.Embedder == nil {
		return LLMConfig{}
	}
	if cfgClient, ok := llm.Embedder.(interface{ GetConfig() LLMConfig }); ok {
		return cfgClient.GetConfig()
	}
	return LLMConfig{}
}

func (llm *LLMContainer) ensureIndexDimension(ctx context.Context, indexName string, embeddingDim int) error {
	if llm == nil || llm.RedisClient.redisClient == nil {
		return errorsRedisUnavailable()
	}
	indexDim, exists, err := redisIndexVectorDimension(ctx, llm.RedisClient.redisClient, indexName)
	if err != nil {
		return err
	}
	if !exists {
		return nil
	}
	if indexDim <= 0 {
		return fmt.Errorf("unable to read vector dimension for existing index %q", indexName)
	}
	if indexDim != embeddingDim {
		return embeddingDimensionMismatchError(indexName, indexDim, embeddingDim)
	}
	return nil
}

func errorsRedisUnavailable() error {
	return fmt.Errorf("redis client is not initialized")
}

func redisIndexVectorDimension(ctx context.Context, rdb *redis.Client, indexName string) (int, bool, error) {
	ctx = ensureContext(ctx)
	info, err := rdb.Do(ctx, "FT.INFO", indexName).Result()
	if err != nil {
		if isMissingRedisIndex(err) {
			return 0, false, nil
		}
		return 0, false, fmt.Errorf("unable to inspect redis index %q: %w", indexName, err)
	}
	dim, ok := parseFTInfoDimension(info)
	if !ok {
		return 0, true, fmt.Errorf("unable to read vector dimension for existing index %q", indexName)
	}
	return dim, true, nil
}

func isMissingRedisIndex(err error) bool {
	if err == nil {
		return false
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "no such index") ||
		strings.Contains(msg, "unknown index name") ||
		strings.Contains(msg, "index not found")
}

func parseFTInfoDimension(info any) (int, bool) {
	switch typed := info.(type) {
	case map[any]any:
		return findDimensionInValue(typed)
	case map[string]any:
		converted := make(map[any]any, len(typed))
		for k, v := range typed {
			converted[k] = v
		}
		return findDimensionInValue(converted)
	case []any:
		return findDimensionInArray(typed)
	default:
		return 0, false
	}
}

func findDimensionInArray(values []any) (int, bool) {
	for i := 0; i < len(values); i++ {
		key := stringifyRedisValue(values[i])
		if strings.EqualFold(key, "dim") && i+1 < len(values) {
			if dim, ok := redisValueToInt(values[i+1]); ok {
				return dim, true
			}
		}
		if dim, ok := parseFTInfoDimension(values[i]); ok {
			return dim, true
		}
	}
	return 0, false
}

func findDimensionInValue(value any) (int, bool) {
	switch typed := value.(type) {
	case map[any]any:
		for k, v := range typed {
			if strings.EqualFold(stringifyRedisValue(k), "dim") {
				if dim, ok := redisValueToInt(v); ok {
					return dim, true
				}
			}
			if dim, ok := findDimensionInValue(v); ok {
				return dim, true
			}
		}
	case map[string]any:
		for k, v := range typed {
			if strings.EqualFold(k, "dim") {
				if dim, ok := redisValueToInt(v); ok {
					return dim, true
				}
			}
			if dim, ok := findDimensionInValue(v); ok {
				return dim, true
			}
		}
	case []any:
		return findDimensionInArray(typed)
	}
	return 0, false
}

func stringifyRedisValue(value any) string {
	switch typed := value.(type) {
	case string:
		return typed
	case []byte:
		return string(typed)
	default:
		return fmt.Sprintf("%v", value)
	}
}

func redisValueToInt(value any) (int, bool) {
	switch typed := value.(type) {
	case int:
		return typed, true
	case int64:
		return int(typed), true
	case float64:
		return int(typed), true
	case string:
		n, err := strconv.Atoi(typed)
		return n, err == nil
	case []byte:
		n, err := strconv.Atoi(string(typed))
		return n, err == nil
	default:
		return 0, false
	}
}
