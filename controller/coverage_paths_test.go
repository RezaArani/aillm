package aillm

import (
	"strings"
	"testing"

	"github.com/tmc/langchaingo/schema"
)

func TestInitRequiresRedisWhenSearchEnabled(t *testing.T) {
	llm := LLMContainer{SearchAlgorithm: SimilaritySearch}
	if err := llm.Init(); err == nil {
		t.Fatal("expected missing redis host error")
	}
}

func TestInitNoSearchSkipsRedis(t *testing.T) {
	llm := LLMContainer{SearchAlgorithm: NoSearch}
	if err := llm.Init(); err != nil {
		t.Fatalf("Init() error = %v", err)
	}
	defer llm.Close()
	if llm.MemoryManager == nil {
		t.Fatal("expected memory manager")
	}
}

func TestSplitTextProducesChunks(t *testing.T) {
	emb := LLMTextEmbedding{ChunkSize: 40, ChunkOverlap: 5, Text: strings.Repeat("SemMapas launched in Portugal. ", 8)}
	docs, err := emb.SplitText()
	if err != nil {
		t.Fatalf("SplitText() error = %v", err)
	}
	if len(docs) == 0 {
		t.Fatal("expected chunks")
	}
}

func TestHybridSearchRejectsInvalidWeights(t *testing.T) {
	llm := LLMContainer{}
	_, err := llm.HybridSearch("prefix:", "query", 3, 0.1, &HybridSearchConfig{VectorWeight: 1.5, LexicalWeight: 0.3})
	if err == nil {
		t.Fatal("expected invalid vector weight error")
	}
}

func TestCleanupTextAndHTMLHelpers(t *testing.T) {
	ts := Transcriber{}
	cleaned := ts.cleanupText("<p>Hello</p>\n\nWorld", true)
	if !strings.Contains(cleaned, "Hello") || strings.Contains(cleaned, "<p>") {
		t.Fatalf("cleanupText() = %q", cleaned)
	}
}

func TestUnsupportedEmbeddingProvider(t *testing.T) {
	llm := LLMContainer{Embedder: &stubEmbedder{}}
	if err := llm.InitEmbedding(); err == nil {
		t.Fatal("expected unsupported provider error")
	}
}

func TestBuildRagTextIncludesReferences(t *testing.T) {
	llm := LLMContainer{}
	text := llm.buildRagText([]schema.Document{{
		PageContent: "Lisbon harbor",
		Metadata:    map[string]any{"rawkey": `{"Id":"doc-1"}`},
	}}, LLMCallOptions{RagReferences: true})
	if !strings.Contains(text, "Lisbon harbor") {
		t.Fatalf("rag text = %q", text)
	}
}
