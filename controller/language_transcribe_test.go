package aillm

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/langchaingo/llms"
)

func TestGetQueryLanguageAndNormalization(t *testing.T) {
	client := &mockLLMClient{responses: []*llms.ContentResponse{textResponse("Portuguese")}}
	llm := newAskLLMContainer(client)
	lang, tokens, err := llm.GetQueryLanguage("Onde fica Lisboa?", "session-lang", nil)
	if err != nil {
		t.Fatalf("GetQueryLanguage() error = %v", err)
	}
	if lang != "European Portuguese (pt-PT)" {
		t.Fatalf("language = %q", lang)
	}
	if tokens.OutputTokens == 0 {
		t.Fatal("expected language detection token accounting")
	}
	if llm.normalizeLanguage("NONE") != "English" {
		t.Fatal("NONE should normalize to English")
	}
	empty, _, err := llm.GetQueryLanguage("  ", "session-lang", nil)
	if err != nil || empty != "English" {
		t.Fatalf("empty query language = %q err=%v", empty, err)
	}
}

func TestAskLLMUsesSessionMemoryAndActions(t *testing.T) {
	client := &mockLLMClient{responses: []*llms.ContentResponse{textResponse("1"), textResponse("stored")}}
	llm := newAskLLMContainer(client)
	llm.Embedder = &stubEmbedder{}
	llm.MemoryManager = NewMemoryManager(300)
	defer llm.MemoryManager.Stop()

	var actions []string
	_, err := llm.AskLLM("hello", llm.WithSessionID("mem-1"), llm.WithActionCallFunc(func(action LLMAction) {
		if text, ok := action.Action.(string); ok {
			actions = append(actions, text)
		}
	}))
	if err != nil {
		t.Fatalf("AskLLM() error = %v", err)
	}
	if len(actions) == 0 {
		t.Fatal("expected action callbacks")
	}
	mem, ok := llm.MemoryManager.GetMemory("mem-1")
	if !ok || len(mem.Questions) == 0 {
		t.Fatalf("session memory = %#v exists=%v", mem, ok)
	}
}

func TestTranscribeLocalHTMLAndTextFiles(t *testing.T) {
	dir := t.TempDir()
	htmlPath := filepath.Join(dir, "page.html")
	textPath := filepath.Join(dir, "notes.txt")
	if err := os.WriteFile(htmlPath, []byte("<html><body><h1>Porto</h1><p>Archive note</p></body></html>"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(textPath, []byte("plain archive note"), 0o644); err != nil {
		t.Fatal(err)
	}

	ts := Transcriber{TempFolder: dir}
	htmlText, _, err := ts.transcribeFile(htmlPath, "", TranscribeConfig{})
	if err != nil {
		t.Fatalf("html transcribe: %v", err)
	}
	if !strings.Contains(htmlText, "Porto") {
		t.Fatalf("html text = %q", htmlText)
	}
	plain, _, err := ts.transcribeFile(textPath, "text/plain", TranscribeConfig{})
	if err != nil {
		t.Fatalf("text transcribe: %v", err)
	}
	if !strings.Contains(plain, "plain archive note") {
		t.Fatalf("plain text = %q", plain)
	}
}

func TestExtractMemoryDataAndFallbackPrefix(t *testing.T) {
	got := extractMemoryData("User: hello\nAssistant: world")
	if strings.TrimSpace(got.Question) != "hello" || got.Answer != "world" {
		t.Fatalf("memory data = %#v", got)
	}
	llm := LLMContainer{FallbackLanguage: "en"}
	prefix := llm.buildFallbackSearchPrefix(LLMCallOptions{searchAll: true, Prefix: "ctx"})
	if prefix != "all:ctx:en:" {
		t.Fatalf("fallback prefix = %q", prefix)
	}
	indexed := llm.buildFallbackSearchPrefix(LLMCallOptions{Prefix: "ctx", Index: "docs"})
	if indexed != "context:ctx:docs:en:" {
		t.Fatalf("indexed fallback prefix = %q", indexed)
	}
}

func TestToolCallChannelReceivesSteps(t *testing.T) {
	client := &mockLLMClient{
		responses: []*llms.ContentResponse{
			toolCallResponse("call_1", "get_weather", `{"location":"Paris"}`),
			textResponse("It is sunny"),
		},
	}
	llm := newAskLLMContainer(client)
	ch := make(chan ToolCallStep, 8)
	_, err := llm.AskLLM("weather?", llm.WithExactPrompt("weather?"), llm.WithTools(weatherTools(func(params interface{}) (string, error) {
		return "sunny", nil
	})), llm.WithToolCallChannel(ch))
	if err != nil {
		t.Fatalf("AskLLM() error = %v", err)
	}
	deadline := time.After(2 * time.Second)
	var events []string
	for len(events) < 2 {
		select {
		case step := <-ch:
			events = append(events, step.EventType)
		case <-deadline:
			t.Fatalf("timed out waiting for tool call events, got %#v", events)
		}
	}
}
