package aillm

import (
	"math"
	"testing"

	"github.com/tmc/langchaingo/schema"
)

func almostEqual(got, want float64) bool {
	return math.Abs(got-want) < 1e-6
}

func searchDoc(id, content string, score float32) schema.Document {
	return schema.Document{
		PageContent: content,
		Score:       score,
		Metadata:    map[string]interface{}{"id": id},
	}
}

func vectorHit(id string, distance float64) HybridSearchResult {
	return HybridSearchResult{
		Document:    searchDoc(id, id+" content", float32(distance)),
		VectorScore: distance,
		SearchType:  "vector",
	}
}

func lexicalHit(id string, score float64) HybridSearchResult {
	return HybridSearchResult{
		Document:     searchDoc(id, id+" content", float32(score)),
		LexicalScore: score,
		SearchType:   "lexical",
	}
}

func rankedIDs(results []HybridSearchResult) []string {
	ids := make([]string, len(results))
	for i, result := range results {
		ids[i] = result.Document.Metadata["id"].(string)
	}
	return ids
}

func TestCloserVectorDistanceRanksAboveFartherMatch(t *testing.T) {
	llm := LLMContainer{}
	config := DefaultHybridSearchConfig()
	ranked := llm.rankHybridResults([]HybridSearchResult{
		vectorHit("far", 0.62),
		vectorHit("near", 0.08),
	}, nil, &config)

	if len(ranked) != 2 {
		t.Fatalf("ranked %d results, want 2", len(ranked))
	}
	if got := rankedIDs(ranked); got[0] != "near" || got[1] != "far" {
		t.Fatalf("rank order = %v, want [near far]", got)
	}
	if ranked[0].VectorScore <= ranked[1].VectorScore {
		t.Fatalf("closer similarity %v should be greater than farther similarity %v", ranked[0].VectorScore, ranked[1].VectorScore)
	}
	if !almostEqual(ranked[0].VectorScore, vectorDistanceToSimilarity(0.08)) {
		t.Fatalf("near VectorScore = %v, want similarity %v", ranked[0].VectorScore, vectorDistanceToSimilarity(0.08))
	}
}

func TestStrongVectorHitOutranksWeakLexicalOnlyHit(t *testing.T) {
	llm := LLMContainer{}
	config := DefaultHybridSearchConfig()
	ranked := llm.rankHybridResults(
		[]HybridSearchResult{vectorHit("vector-best", 0.05)},
		[]HybridSearchResult{lexicalHit("lexical-weak", 12.0)},
		&config,
	)

	if len(ranked) != 2 {
		t.Fatalf("ranked %d results, want 2", len(ranked))
	}
	if ranked[0].Document.Metadata["id"] != "vector-best" {
		t.Fatalf("top hit = %v, want vector-best; scores hybrid=%v vector=%v lexical=%v",
			ranked[0].Document.Metadata["id"], ranked[0].HybridScore, ranked[0].VectorScore, ranked[0].LexicalScore)
	}
	if ranked[0].HybridScore <= ranked[1].HybridScore {
		t.Fatalf("strong vector HybridScore %v should beat lexical-only HybridScore %v", ranked[0].HybridScore, ranked[1].HybridScore)
	}
}

func TestDocumentFoundByBothSearchesRanksAboveSingleWeakSignal(t *testing.T) {
	llm := LLMContainer{}
	config := DefaultHybridSearchConfig()
	ranked := llm.rankHybridResults(
		[]HybridSearchResult{
			vectorHit("both", 0.10),
			vectorHit("vector-only", 0.55),
		},
		[]HybridSearchResult{
			lexicalHit("both", 4.0),
			lexicalHit("lexical-only", 1.0),
		},
		&config,
	)

	if len(ranked) < 2 {
		t.Fatalf("ranked %d results, want at least 2", len(ranked))
	}
	if ranked[0].Document.Metadata["id"] != "both" {
		t.Fatalf("top hit = %v, want both; order=%v", ranked[0].Document.Metadata["id"], rankedIDs(ranked))
	}
	if ranked[0].SearchType != "hybrid" {
		t.Fatalf("top search type = %q, want hybrid", ranked[0].SearchType)
	}
	if ranked[0].HybridScore <= ranked[1].HybridScore {
		t.Fatalf("combined HybridScore %v should beat single-signal HybridScore %v", ranked[0].HybridScore, ranked[1].HybridScore)
	}
}

func TestRRFRanksByRankPosition(t *testing.T) {
	llm := LLMContainer{}
	config := DefaultHybridSearchConfig()
	config.UseRRF = true

	ranked := llm.rankHybridResults(
		[]HybridSearchResult{
			vectorHit("far", 0.70),
			vectorHit("near", 0.05),
		},
		[]HybridSearchResult{
			lexicalHit("mid", 3.0),
			lexicalHit("near", 9.0),
		},
		&config,
	)

	if len(ranked) != 3 {
		t.Fatalf("ranked %d results, want 3", len(ranked))
	}
	if ranked[0].Document.Metadata["id"] != "near" {
		t.Fatalf("RRF top hit = %v, want near; order=%v", ranked[0].Document.Metadata["id"], rankedIDs(ranked))
	}

	nearRRF := llm.calculateRRF(1, 1, config.RRFConstant, config.VectorWeight, config.LexicalWeight)
	if !almostEqual(ranked[0].HybridScore, nearRRF) {
		t.Fatalf("near RRF score = %v, want %v from rank positions", ranked[0].HybridScore, nearRRF)
	}

	farRRF := llm.calculateRRF(2, 0, config.RRFConstant, config.VectorWeight, config.LexicalWeight)
	var far HybridSearchResult
	for _, result := range ranked {
		if result.Document.Metadata["id"] == "far" {
			far = result
		}
	}
	if !almostEqual(far.HybridScore, farRRF) {
		t.Fatalf("far RRF score = %v, want %v from rank position, not raw distance", far.HybridScore, farRRF)
	}
	if ranked[0].HybridScore <= far.HybridScore {
		t.Fatalf("rank-1 document score %v should beat worse-ranked score %v", ranked[0].HybridScore, far.HybridScore)
	}
}

func TestSemanticSearchReturnsNormalizedHigherIsBetterScores(t *testing.T) {
	llm := LLMContainer{}
	config := DefaultHybridSearchConfig()
	config.MaxResults = 6

	ranked := llm.rankHybridResults(
		[]HybridSearchResult{
			vectorHit("near", 0.12),
			vectorHit("far", 0.48),
		},
		[]HybridSearchResult{
			lexicalHit("near", 5.0),
			lexicalHit("lexical-only", 2.0),
		},
		&config,
	)
	docs := documentsFromHybridResults(ranked, 3)
	if len(docs) == 0 {
		t.Fatal("expected semantic ranking documents")
	}

	for i, doc := range docs {
		if doc.Score < 0 || doc.Score > 1 {
			t.Fatalf("docs[%d].Score = %v, want a normalized [0, 1] score", i, doc.Score)
		}
		if i > 0 && docs[i-1].Score < doc.Score {
			t.Fatalf("scores are not sorted higher-is-better: %v then %v", docs[i-1].Score, doc.Score)
		}
		vectorScore, _ := metadataFloat(doc.Metadata["vector_score"])
		lexicalScore, _ := metadataFloat(doc.Metadata["lexical_score"])
		hybridScore, _ := metadataFloat(doc.Metadata["hybrid_score"])
		if vectorScore < 0 || vectorScore > 1 {
			t.Fatalf("vector_score = %v, want [0, 1]", vectorScore)
		}
		if lexicalScore < 0 || lexicalScore > 1 {
			t.Fatalf("lexical_score = %v, want [0, 1]", lexicalScore)
		}
		if hybridScore != float64(doc.Score) && float32(hybridScore) != doc.Score {
			t.Fatalf("hybrid_score %v does not match Document.Score %v", hybridScore, doc.Score)
		}
	}

	if docs[0].Metadata["id"] != "near" {
		t.Fatalf("top semantic document = %v, want near", docs[0].Metadata["id"])
	}
	nearVector, _ := metadataFloat(docs[0].Metadata["vector_score"])
	if !almostEqual(nearVector, vectorDistanceToSimilarity(0.12)) {
		t.Fatalf("near vector_score = %v, want similarity %v", nearVector, vectorDistanceToSimilarity(0.12))
	}
	if docs[0].Score <= docs[len(docs)-1].Score {
		t.Fatalf("best Document.Score %v should be greater than weaker Document.Score %v", docs[0].Score, docs[len(docs)-1].Score)
	}
}

func TestVectorDistanceToSimilarityClampsRange(t *testing.T) {
	if got := vectorDistanceToSimilarity(0.25); got != 0.75 {
		t.Fatalf("similarity = %v, want 0.75", got)
	}
	if got := vectorDistanceToSimilarity(1.4); got != 0 {
		t.Fatalf("clamped low similarity = %v, want 0", got)
	}
	if got := vectorDistanceToSimilarity(-0.2); got != 1 {
		t.Fatalf("clamped high similarity = %v, want 1", got)
	}
}

func TestVectorSearchResultFromDocumentUsesSimilarity(t *testing.T) {
	result := vectorSearchResultFromDocument(searchDoc("near", "near content", 0.2))
	if !almostEqual(result.VectorScore, 0.8) {
		t.Fatalf("VectorScore = %v, want 0.8", result.VectorScore)
	}
	if !almostEqual(float64(result.Document.Score), 0.8) {
		t.Fatalf("Document.Score = %v, want 0.8", result.Document.Score)
	}
	distance, ok := metadataFloat(result.Document.Metadata[vectorDistanceMetadataKey])
	if !ok || !almostEqual(distance, 0.2) {
		t.Fatalf("vector_distance = %v ok=%v, want 0.2", distance, ok)
	}
}

func TestConvertedVectorResultsAreNotConvertedTwice(t *testing.T) {
	llm := LLMContainer{}
	config := DefaultHybridSearchConfig()
	ranked := llm.rankHybridResults([]HybridSearchResult{
		vectorSearchResultFromDocument(searchDoc("near", "near content", 0.1)),
		vectorSearchResultFromDocument(searchDoc("far", "far content", 0.6)),
	}, nil, &config)

	if ranked[0].Document.Metadata["id"] != "near" {
		t.Fatalf("rank order = %v, want near first", rankedIDs(ranked))
	}
	if !almostEqual(ranked[0].VectorScore, vectorDistanceToSimilarity(float64(float32(0.1)))) {
		t.Fatalf("near VectorScore = %v, want similarity derived from stored distance", ranked[0].VectorScore)
	}
}

func TestWeightedHybridScoreUsesNormalizedComponents(t *testing.T) {
	llm := LLMContainer{}
	config := DefaultHybridSearchConfig()
	ranked := llm.rankHybridResults(
		[]HybridSearchResult{vectorHit("both", 0.2)},
		[]HybridSearchResult{lexicalHit("both", 8.0), lexicalHit("other", 4.0)},
		&config,
	)

	var both HybridSearchResult
	for _, result := range ranked {
		if result.Document.Metadata["id"] == "both" {
			both = result
		}
	}
	want := config.VectorWeight*vectorDistanceToSimilarity(0.2) + config.LexicalWeight*1.0
	if !almostEqual(both.HybridScore, want) {
		t.Fatalf("HybridScore = %v, want %v", both.HybridScore, want)
	}
	if !almostEqual(both.LexicalScore, 1) {
		t.Fatalf("normalized lexical score = %v, want 1", both.LexicalScore)
	}
}
