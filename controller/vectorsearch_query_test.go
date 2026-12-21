package aillm

import (
	"context"
	"errors"
	"strings"
	"testing"
)

func TestLexicalQueryEscapesAngleBracketsInUserText(t *testing.T) {
	llm := LLMContainer{}
	query := llm.buildLexicalSearchQuery("find hello> and <world please")
	if query == "" {
		t.Fatal("expected a lexical FT.SEARCH expression")
	}
	if strings.ContainsAny(query, "<>") {
		t.Fatalf("lexical query left raw angle brackets: %s", query)
	}
	if !strings.Contains(query, "(@content:*hello*)") {
		t.Fatalf("lexical query = %q, want hello token from hello>", query)
	}
	if !strings.Contains(query, "(@content:*world*)") {
		t.Fatalf("lexical query = %q, want world token from <world", query)
	}
	if !strings.Contains(query, "(@content:*") || !strings.Contains(query, "*)") {
		t.Fatalf("lexical query lost FT.SEARCH wrappers: %s", query)
	}
}

func TestLexicalQueryUsesWordsAroundPunctuation(t *testing.T) {
	llm := LLMContainer{}
	got := llm.buildLexicalSearchQuery(`price>100 (foo-bar) "user@example.com"`)
	want := "(@content:*price*) | (@content:*100*) | (@content:*foo*) | (@content:*bar*) | (@content:*user*) | (@content:*example*) | (@content:*com*)"
	if got != want {
		t.Fatalf("lexical query = %q, want %q", got, want)
	}
}

func TestHybridSearchFallsBackToVectorResultsWhenLexicalFails(t *testing.T) {
	origVector := hybridVectorSearchFn
	origLexical := hybridLexicalSearchFn
	t.Cleanup(func() {
		hybridVectorSearchFn = origVector
		hybridLexicalSearchFn = origLexical
	})

	hybridVectorSearchFn = func(llm *LLMContainer, ctx context.Context, prefix, searchQuery string, maxResults int, minScore float32) ([]HybridSearchResult, error) {
		return []HybridSearchResult{vectorHit("vector-doc", 0.08)}, nil
	}
	hybridLexicalSearchFn = func(llm *LLMContainer, ctx context.Context, prefix, searchQuery string, maxResults int, minScore float32) ([]HybridSearchResult, error) {
		return nil, errors.New("Syntax error at offset 12 near hello")
	}

	llm := LLMContainer{}
	docs, err := llm.hybridSearch(context.Background(), "prefix:", "hello>", 5, 0, nil)
	if err != nil {
		t.Fatalf("hybridSearch() error = %v, want vector fallback", err)
	}
	if len(docs) != 1 {
		t.Fatalf("hybridSearch() returned %d documents, want 1", len(docs))
	}
	if docs[0].Metadata["id"] != "vector-doc" {
		t.Fatalf("hybridSearch() document id = %v, want vector-doc", docs[0].Metadata["id"])
	}
}

func TestHybridSearchReturnsVectorError(t *testing.T) {
	origVector := hybridVectorSearchFn
	origLexical := hybridLexicalSearchFn
	t.Cleanup(func() {
		hybridVectorSearchFn = origVector
		hybridLexicalSearchFn = origLexical
	})

	hybridVectorSearchFn = func(llm *LLMContainer, ctx context.Context, prefix, searchQuery string, maxResults int, minScore float32) ([]HybridSearchResult, error) {
		return nil, errors.New("vector unavailable")
	}
	hybridLexicalSearchFn = func(llm *LLMContainer, ctx context.Context, prefix, searchQuery string, maxResults int, minScore float32) ([]HybridSearchResult, error) {
		return nil, errors.New("lexical unavailable")
	}

	llm := LLMContainer{}
	_, err := llm.hybridSearch(context.Background(), "prefix:", "hello>", 5, 0, nil)
	if err == nil {
		t.Fatal("expected vector search error")
	}
	if !strings.Contains(err.Error(), "vector search failed") {
		t.Fatalf("hybridSearch() error = %v, want vector search failed", err)
	}
}

func TestLexicalSearchOnlyReturnsLexicalError(t *testing.T) {
	llm := LLMContainer{}
	_, err := llm.performLexicalSearchOnly(context.Background(), "prefix:", "hello>", 5, 0)
	if err == nil {
		t.Fatal("expected lexical search error")
	}
	if !strings.Contains(err.Error(), "lexical search failed") {
		t.Fatalf("performLexicalSearchOnly() error = %v, want lexical search failed", err)
	}
}
