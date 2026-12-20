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

	"github.com/tmc/langchaingo/llms"
)

// helperLLMClient returns the client used for internal helper tasks.
// When HelperLLMClient is unset, helper tasks keep using the main LLMClient.
func (llm *LLMContainer) helperLLMClient() LLMClient {
	if llm != nil && llm.HelperLLMClient != nil {
		return llm.HelperLLMClient
	}
	if llm == nil {
		return nil
	}
	return llm.LLMClient
}

// resolvedHelperModel returns the model name override for helper tasks.
// A per-call WithHelperModel value wins over the container HelperModel.
// An empty result means the helper client keeps its configured model.
func (llm *LLMContainer) resolvedHelperModel(callHelperModel string) string {
	if callHelperModel != "" {
		return callHelperModel
	}
	if llm == nil {
		return ""
	}
	return llm.HelperModel
}

func (llm *LLMContainer) helperCallOptions(callHelperModel string, opts []llms.CallOption) []llms.CallOption {
	if model := llm.resolvedHelperModel(callHelperModel); model != "" {
		opts = append(opts, llms.WithModel(model))
	}
	return opts
}

// resolvedSecurityModel returns the model override for security checks.
// SecurityModel wins over HelperModel. An empty result keeps the helper client model.
func (llm *LLMContainer) resolvedSecurityModel(callHelperModel string) string {
	if callHelperModel != "" {
		return callHelperModel
	}
	if llm != nil && llm.SecurityModel != "" {
		return llm.SecurityModel
	}
	return llm.resolvedHelperModel("")
}

// resolvedMemoryModel returns the model override for memory summarization.
// MemoryModel wins over HelperModel. An empty result keeps the helper client model.
func (llm *LLMContainer) resolvedMemoryModel(callHelperModel string) string {
	if callHelperModel != "" {
		return callHelperModel
	}
	if llm != nil && llm.MemoryModel != "" {
		return llm.MemoryModel
	}
	return llm.resolvedHelperModel("")
}

func (llm *LLMContainer) securityCallOptions(callHelperModel string, opts []llms.CallOption) []llms.CallOption {
	if model := llm.resolvedSecurityModel(callHelperModel); model != "" {
		opts = append(opts, llms.WithModel(model))
	}
	return opts
}

func (llm *LLMContainer) newHelperLLMClient() (llms.Model, error) {
	client := llm.helperLLMClient()
	return client.NewLLMClient()
}

// answerModelName returns the model override for a user-facing AskLLM call.
// Helper-task calls use the helper model and ignore WithCustomModel.
func (llm *LLMContainer) answerModelName(o LLMCallOptions) string {
	if o.useHelperLLM {
		return llm.resolvedHelperModel(o.helperModel)
	}
	return o.customModel
}

// withHelperLLMTask marks an AskLLM call as an internal helper task so it uses
// the helper client/model instead of the answer model.
func (llm *LLMContainer) withHelperLLMTask(helperModel string) LLMCallOption {
	return func(o *LLMCallOptions) {
		o.useHelperLLM = true
		if helperModel != "" {
			o.helperModel = helperModel
		}
	}
}

const persistentMemorySummarizePrompt = "You are a helpful assistant that summarizes conversations as short as possible with details for future use of LLM memory.\n"

// summarizeConversation runs persistent-memory summarization on the helper model.
// Failures are returned to the caller; the answer model is not used as a fallback.
func (llm *LLMContainer) summarizeConversation(ctx context.Context, prevConversation, helperModel string, streamingFunc func(ctx context.Context, chunk []byte) error) (string, error) {
	options := []LLMCallOption{
		llm.WithExactPrompt(persistentMemorySummarizePrompt + prevConversation),
		llm.WithAllowHallucinate(true),
		llm.withHelperLLMTask(llm.resolvedMemoryModel(helperModel)),
	}
	if streamingFunc != nil {
		options = append(options, llm.WithStreamingFunc(streamingFunc))
	}
	resp, err := llm.AskLLMWithContext(ctx, "", options...)
	if err != nil {
		return "", err
	}
	choice, choiceErr := firstChoice(resp.Response)
	if choiceErr != nil {
		return "", choiceErr
	}
	return choice.Content, nil
}
