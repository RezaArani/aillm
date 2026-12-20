package aillm

import (
	"errors"
	"strings"
	"testing"

	"github.com/tmc/langchaingo/llms"
)

func weatherTools(handler func(interface{}) (string, error)) AillmTools {
	return AillmTools{
		Handlers: map[string]func(interface{}) (string, error){
			"get_weather": handler,
		},
		Tools: []llms.Tool{{
			Type: "function",
			Function: &llms.FunctionDefinition{
				Name:        "get_weather",
				Description: "Get weather",
				Parameters:  map[string]any{"type": "object"},
			},
		}},
	}
}

func TestAskLLMSingleToolCall(t *testing.T) {
	called := 0
	client := &mockLLMClient{
		responses: []*llms.ContentResponse{
			toolCallResponse("call_1", "get_weather", `{"location":"Paris"}`),
			textResponse("It is sunny"),
		},
	}
	llm := newAskLLMContainer(client)
	result, err := llm.AskLLM("weather?", llm.WithExactPrompt("weather?"), llm.WithTools(weatherTools(func(params interface{}) (string, error) {
		called++
		return "sunny", nil
	})))
	if err != nil {
		t.Fatalf("AskLLM() error = %v", err)
	}
	if called != 1 {
		t.Fatalf("tool called %d times, want 1", called)
	}
	choice, choiceErr := firstChoice(result.Response)
	if choiceErr != nil {
		t.Fatalf("empty response: %v", choiceErr)
	}
	if choice.Content != "It is sunny" {
		t.Fatalf("content = %q", choice.Content)
	}
	if len(client.calls) != 2 {
		t.Fatalf("llm calls = %d, want 2", len(client.calls))
	}
	toolMsg := client.calls[1][len(client.calls[1])-1]
	if toolMsg.Role != llms.ChatMessageTypeTool {
		t.Fatalf("last message role = %v, want tool", toolMsg.Role)
	}
	part, ok := toolMsg.Parts[0].(llms.ToolCallResponse)
	if !ok {
		t.Fatalf("tool response part type = %T", toolMsg.Parts[0])
	}
	if part.ToolCallID != "call_1" {
		t.Fatalf("tool call id = %q", part.ToolCallID)
	}
}

func TestAskLLMMultipleToolCalls(t *testing.T) {
	var names []string
	client := &mockLLMClient{
		responses: []*llms.ContentResponse{
			{
				Choices: []*llms.ContentChoice{{
					ToolCalls: []llms.ToolCall{
						{ID: "call_1", Type: "function", FunctionCall: &llms.FunctionCall{Name: "get_weather", Arguments: `{"location":"Paris"}`}},
						{ID: "call_2", Type: "function", FunctionCall: &llms.FunctionCall{Name: "get_time", Arguments: `{}`}},
					},
				}},
			},
			textResponse("done"),
		},
	}
	llm := newAskLLMContainer(client)
	tools := AillmTools{
		Handlers: map[string]func(interface{}) (string, error){
			"get_weather": func(params interface{}) (string, error) {
				names = append(names, "get_weather")
				return "sunny", nil
			},
			"get_time": func(params interface{}) (string, error) {
				names = append(names, "get_time")
				return "noon", nil
			},
		},
		Tools: []llms.Tool{
			{Type: "function", Function: &llms.FunctionDefinition{Name: "get_weather"}},
			{Type: "function", Function: &llms.FunctionDefinition{Name: "get_time"}},
		},
	}
	if _, err := llm.AskLLM("both", llm.WithExactPrompt("both"), llm.WithTools(tools)); err != nil {
		t.Fatalf("AskLLM() error = %v", err)
	}
	if strings.Join(names, ",") != "get_weather,get_time" {
		t.Fatalf("executed tools = %#v", names)
	}
}

func TestAskLLMMalformedToolArguments(t *testing.T) {
	client := &mockLLMClient{
		responses: []*llms.ContentResponse{
			toolCallResponse("call_1", "get_weather", `{bad json`),
		},
	}
	llm := newAskLLMContainer(client)
	_, err := llm.AskLLM("weather?", llm.WithExactPrompt("weather?"), llm.WithTools(weatherTools(func(params interface{}) (string, error) {
		t.Fatal("handler should not run for malformed arguments")
		return "", nil
	})))
	if err == nil || !strings.Contains(err.Error(), "invalid tool arguments") {
		t.Fatalf("error = %v", err)
	}
}

func TestAskLLMUnknownToolName(t *testing.T) {
	client := &mockLLMClient{
		responses: []*llms.ContentResponse{
			toolCallResponse("call_1", "unknown_tool", `{}`),
		},
	}
	llm := newAskLLMContainer(client)
	_, err := llm.AskLLM("weather?", llm.WithExactPrompt("weather?"), llm.WithTools(weatherTools(func(params interface{}) (string, error) {
		return "sunny", nil
	})))
	if err == nil || (!strings.Contains(err.Error(), "no handler registered") && !strings.Contains(err.Error(), "not in the declared tool list")) {
		t.Fatalf("error = %v", err)
	}
}

func TestAskLLMToolHandlerError(t *testing.T) {
	client := &mockLLMClient{
		responses: []*llms.ContentResponse{
			toolCallResponse("call_1", "get_weather", `{"location":"Paris"}`),
		},
	}
	llm := newAskLLMContainer(client)
	_, err := llm.AskLLM("weather?", llm.WithExactPrompt("weather?"), llm.WithTools(weatherTools(func(params interface{}) (string, error) {
		return "", errors.New("handler failed")
	})))
	if err == nil || err.Error() != "handler failed" {
		t.Fatalf("error = %v", err)
	}
}

func TestAskLLMMaxToolCallIteration(t *testing.T) {
	client := &mockLLMClient{
		responses: []*llms.ContentResponse{
			toolCallResponse("call_1", "get_weather", `{"location":"Paris"}`),
			toolCallResponse("call_2", "get_weather", `{"location":"Paris"}`),
		},
	}
	llm := newAskLLMContainer(client)
	_, err := llm.AskLLM("weather?", llm.WithExactPrompt("weather?"), llm.WithMaxToolCallIteration(1), llm.WithTools(weatherTools(func(params interface{}) (string, error) {
		return "sunny", nil
	})))
	if err == nil || !strings.Contains(err.Error(), "maximum tool call iterations") {
		t.Fatalf("error = %v", err)
	}
}

func TestAskLLMNoToolFallbackWithoutEmbedderUsesExactPrompt(t *testing.T) {
	client := &mockLLMClient{
		responses: []*llms.ContentResponse{
			textResponse("no tools needed"),
		},
	}
	llm := newAskLLMContainer(client)
	result, err := llm.AskLLM("hello", llm.WithExactPrompt("hello"), llm.WithTools(weatherTools(func(params interface{}) (string, error) {
		t.Fatal("handler should not run")
		return "", nil
	})))
	if err != nil {
		t.Fatalf("AskLLM() error = %v", err)
	}
	choice, choiceErr := firstChoice(result.Response)
	if choiceErr != nil {
		t.Fatalf("empty response: %v", choiceErr)
	}
	if choice.Content != "no tools needed" {
		t.Fatalf("content = %q", choice.Content)
	}
}
