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

import "errors"

var errContainerClosed = errors.New("llm container is closed")

func (llm *LLMContainer) isClosed() bool {
	if llm == nil {
		return true
	}
	return llm.closed
}

func (llm *LLMContainer) ensureOpen() error {
	if llm == nil {
		return errors.New("missing llm container")
	}
	if llm.closed {
		return errContainerClosed
	}
	return nil
}

func (llm *LLMContainer) markOpen() {
	if llm == nil {
		return
	}
	llm.closed = false
}

// Close releases Redis resources owned by the container.
//
// Close is safe to call multiple times and on partially initialized containers.
// It does not close caller-owned HTTP clients, embedders, or channels.
// Closing one container does not close Redis clients owned by other containers.
//
// After Close, AskLLM, search, embedding, and persistent-memory operations return
// an error until Init is called again. Concurrent Close and AskLLM calls are not
// supported; callers should stop in-flight work before closing the container.
// LLMContainer is copied by value in existing examples, so Close should be called
// on the same instance that owns the Redis client.
func (llm *LLMContainer) Close() error {
	if llm == nil {
		return nil
	}
	if llm.closed && llm.RedisClient.redisClient == nil {
		return nil
	}
	llm.closed = true
	var err error
	if llm.RedisClient.redisClient != nil {
		err = llm.RedisClient.redisClient.Close()
		llm.RedisClient.redisClient = nil
	}
	llm.PersistentMemoryManager.redisClient = nil
	if llm.MemoryManager != nil {
		llm.MemoryManager.Stop()
	}
	return err
}
