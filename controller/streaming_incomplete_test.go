package aillm

import (
	"context"
	"net/http"
	"strings"
	"testing"

	"github.com/tmc/langchaingo/llms"
)

func TestAskLLMPrematureStreamReportsPartialContentAsSuccess(t *testing.T) {
	server := newOpenAICompatServer(t, func(w http.ResponseWriter, r *http.Request, req capturedRequest) {
		writeSSE(w, sseChunk("partial-answer"))
	})
	defer server.Close()

	controller := &OpenAIController{Config: LLMConfig{Apiurl: server.URL, AiModel: "test", APIToken: "token"}}
	llm := newAskLLMContainer(controller)
	llm.Embedder = &stubEmbedder{}
	llm.MemoryManager = NewMemoryManager(300)
	defer llm.MemoryManager.Stop()

	result, err := llm.AskLLM("hello", llm.WithIgnoreSecurityCheck(true), llm.WithAllowHallucinate(true), llm.WithSessionID("incomplete-session"))
	if err != nil {
		t.Fatalf("AskLLM() error = %v; upstream currently returns accumulated content after premature EOF", err)
	}
	choice, choiceErr := firstChoice(result.Response)
	if choiceErr != nil {
		t.Fatalf("empty response: %v", choiceErr)
	}
	if choice.Content != "partial-answer" {
		t.Fatalf("content = %q, want partial-answer", choice.Content)
	}
	if result.TokenReport.CompletionTokens.InputTokens != 0 || result.TokenReport.CompletionTokens.OutputTokens == 0 {
		t.Fatalf("token report = %#v; incomplete streams currently omit provider usage and fall back to chunk counts", result.TokenReport.CompletionTokens)
	}

	mem, exists := llm.MemoryManager.GetMemory("incomplete-session")
	if !exists || len(mem.Questions) != 1 {
		t.Fatalf("expected incomplete assistant response to be stored in session memory, got %#v exists=%v", mem, exists)
	}
	if mem.Questions[0].Answer != "partial-answer" {
		t.Fatalf("stored answer = %q", mem.Questions[0].Answer)
	}
}

func TestAskLLMMalformedJSONStreamKeepsSurroundingContent(t *testing.T) {
	server := newOpenAICompatServer(t, func(w http.ResponseWriter, r *http.Request, req capturedRequest) {
		writeSSE(w, sseChunk("good")+"data: {not-json\n\n"+sseChunk(" end")+"data: [DONE]\n\n")
	})
	defer server.Close()

	controller := &OpenAIController{Config: LLMConfig{Apiurl: server.URL, AiModel: "test", APIToken: "token"}}
	llm := newAskLLMContainer(controller)
	result, err := llm.AskLLM("hello", llm.WithExactPrompt("hello"))
	if err != nil {
		t.Fatalf("AskLLM() error = %v", err)
	}
	choice, choiceErr := firstChoice(result.Response)
	if choiceErr != nil {
		t.Fatalf("empty response: %v", choiceErr)
	}
	if choice.Content != "good end" {
		t.Fatalf("content = %q, want good end", choice.Content)
	}
}

func TestAskLLMIncompleteToolCallArgumentsAreRejected(t *testing.T) {
	called := 0
	server := newOpenAICompatServer(t, func(w http.ResponseWriter, r *http.Request, req capturedRequest) {
		writeSSE(w, `data: {"id":"1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"location\":"}}]},"finish_reason":null}]}`+"\n\n")
	})
	defer server.Close()

	controller := &OpenAIController{Config: LLMConfig{Apiurl: server.URL, AiModel: "test", APIToken: "token"}}
	llm := newAskLLMContainer(controller)
	_, err := llm.AskLLM("weather?", llm.WithExactPrompt("weather?"), llm.WithStreamingFunc(func(ctx context.Context, chunk []byte) error {
		return nil
	}), llm.WithTools(weatherTools(func(params interface{}) (string, error) {
		called++
		return "sunny", nil
	})))
	if err == nil {
		t.Fatal("expected incomplete tool arguments to fail JSON validation")
	}
	if !strings.Contains(err.Error(), "invalid tool arguments") {
		t.Fatalf("error = %v", err)
	}
	if called != 0 {
		t.Fatalf("handler executed %d times with incomplete arguments", called)
	}
}

func TestAskLLMCompleteToolCallWithoutDoneStillExecutes(t *testing.T) {
	called := 0
	server := newOpenAICompatServer(t, func(w http.ResponseWriter, r *http.Request, req capturedRequest) {
		stream, _ := req.Body["stream"].(bool)
		if !stream {
			writeJSON(w, chatCompletionJSON("unused"))
			return
		}
		if _, hasTools := req.Body["tools"]; hasTools && called == 0 {
			writeSSE(w, `data: {"id":"1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"location\":\"Paris\"}"}}]},"finish_reason":null}]}`+"\n\n")
			return
		}
		writeSSE(w, sseChunk("sunny in Paris"))
	})
	defer server.Close()

	controller := &OpenAIController{Config: LLMConfig{Apiurl: server.URL, AiModel: "test", APIToken: "token"}}
	llm := newAskLLMContainer(controller)
	result, err := llm.AskLLM("weather?", llm.WithExactPrompt("weather?"), llm.WithStreamingFunc(func(ctx context.Context, chunk []byte) error {
		return nil
	}), llm.WithTools(weatherTools(func(params interface{}) (string, error) {
		called++
		return "sunny", nil
	})))
	if err != nil {
		t.Fatalf("AskLLM() error = %v", err)
	}
	if called != 1 {
		t.Fatalf("handler calls = %d, want 1; a complete tool-call payload without [DONE] is currently treated as finished", called)
	}
	choice, choiceErr := firstChoice(result.Response)
	if choiceErr != nil {
		t.Fatalf("empty response: %v", choiceErr)
	}
	if choice.Content != "sunny in Paris" {
		t.Fatalf("content = %q", choice.Content)
	}
}

func TestStreamingFinishReasonIsNotExposedForIncompleteDetection(t *testing.T) {
	server := newOpenAICompatServer(t, func(w http.ResponseWriter, r *http.Request, req capturedRequest) {
		writeSSE(w, sseChunk("partial-answer"))
	})
	defer server.Close()

	controller := &OpenAIController{Config: LLMConfig{Apiurl: server.URL, AiModel: "test", APIToken: "token"}}
	client, err := controller.NewLLMClient()
	if err != nil {
		t.Fatalf("NewLLMClient() error = %v", err)
	}
	resp, err := client.GenerateContent(context.Background(), []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "hello"),
	}, llms.WithStreamingFunc(func(ctx context.Context, chunk []byte) error { return nil }))
	if err != nil {
		t.Fatalf("GenerateContent() error = %v", err)
	}
	choice, choiceErr := firstChoice(resp)
	if choiceErr != nil {
		t.Fatalf("empty response: %v", choiceErr)
	}
	if _, ok := choice.GenerationInfo["FinishReason"]; ok {
		t.Fatalf("unexpected finish reason in GenerationInfo: %#v", choice.GenerationInfo)
	}
	if choice.StopReason != "" {
		t.Fatalf("StopReason = %q, want empty for premature EOF", choice.StopReason)
	}
}
