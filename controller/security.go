package aillm

import (
	"context"
	"strings"

	"github.com/tmc/langchaingo/llms"
)

func (llm *LLMContainer) IsQuerySafe(Query string, debug bool) (bool, TokenUsage, string, error) {
	return llm.isQuerySafe(context.Background(), Query, debug, "")
}

func (llm *LLMContainer) IsQuerySafeWithContext(ctx context.Context, Query string, debug bool) (bool, TokenUsage, string, error) {
	return llm.isQuerySafe(ctx, Query, debug, "")
}

func (llm *LLMContainer) isQuerySafe(ctx context.Context, Query string, debug bool, helperModel string) (bool, TokenUsage, string, error) {
	ctx = ensureContext(ctx)
	llmclient, err := llm.newHelperLLMClient()
	warning := ""
	tokenReport := TokenUsage{}
	if err != nil {
		return false, tokenReport, warning, err
	}
	prompt := standAloneSecurityCheckPrompt
	if debug {
		prompt = standAloneSecurityCheckPromptForDebugging
	}
	securityResponse, securityErr := llmclient.GenerateContent(ctx,
		[]llms.MessageContent{

			llms.TextParts(llms.ChatMessageTypeHuman,
				strings.Replace(prompt, "{{User query}}", Query, 1),
			),
		},
		llm.securityCallOptions(helperModel, []llms.CallOption{
			llms.WithStreamingFunc(func(ctx context.Context, chunk []byte) error {
				tokenReport.OutputTokens++
				return nil
			}),
			llms.WithTemperature(0.01),
		})...)
	if securityErr != nil {
		return false, tokenReport, warning, securityErr
	}

	choice, choiceErr := firstChoice(securityResponse)
	if choiceErr != nil {
		return false, tokenReport, warning, choiceErr
	}

	isSecure := strings.HasPrefix(choice.Content, "1")
	if !isSecure && debug {
		warning = choice.Content
	}
	return isSecure, tokenReport, warning, nil
}
