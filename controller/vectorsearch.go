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
	"errors"
	"fmt"
	"log"
	"sort"
	"strconv"
	"strings"
	"unicode"

	"github.com/tmc/langchaingo/embeddings"
	"github.com/tmc/langchaingo/schema"
	"github.com/tmc/langchaingo/vectorstores"
	"github.com/tmc/langchaingo/vectorstores/redisvector"
)

const vectorDistanceMetadataKey = "vector_distance"

// HybridSearchResult represents a result from hybrid search with combined scores
type HybridSearchResult struct {
	Document     schema.Document
	VectorScore  float64
	LexicalScore float64
	HybridScore  float64
	SearchType   string
}

// HybridSearchConfig contains configuration for hybrid search
type HybridSearchConfig struct {
	VectorWeight    float64 // Weight for vector similarity (0.0 to 1.0)
	LexicalWeight   float64 // Weight for lexical search (0.0 to 1.0)
	MinVectorScore  float32 // Minimum vector similarity score
	MinLexicalScore float32 // Minimum lexical relevance score
	UseRRF          bool    // Use Reciprocal Rank Fusion instead of weighted scoring
	RRFConstant     float64 // Constant for RRF calculation (default 60)
	MaxResults      int     // Maximum number of results to return
}

// DefaultHybridSearchConfig returns default configuration for hybrid search
func DefaultHybridSearchConfig() HybridSearchConfig {
	return HybridSearchConfig{
		VectorWeight:    0.7,
		LexicalWeight:   0.3,
		MinVectorScore:  0.0,
		MinLexicalScore: 0.0,
		UseRRF:          false,
		RRFConstant:     60.0,
		MaxResults:      50,
	}
}

// CosineSimilarity searches for similar documents in the vector store using cosine similarity.
//
// This function initializes the embedding model, sets up a Redis-based vector store,
// and performs a similarity search based on the provided query.
//
// Parameters:
//   - prefix: A string prefix used to organize and identify related vector entries.
//   - Query: The query string to search for similar documents.
//   - rowCount: The number of results to retrieve from the vector store.
//   - ScoreThreshold: The minimum similarity score threshold for the results.
//
// Returns:
//   - interface{}: The search results containing the most similar documents.
//   - error: An error if the search fails or the embedding model is missing.
func (llm *LLMContainer) CosineSimilarity(prefix, Query string, rowCount int, ScoreThreshold float32) ([]schema.Document, error) {
	return llm.cosineSimilarity(context.Background(), prefix, Query, rowCount, ScoreThreshold)
}

func (llm *LLMContainer) cosineSimilarity(ctx context.Context, prefix, Query string, rowCount int, ScoreThreshold float32) ([]schema.Document, error) {
	var result []schema.Document
	ctx = ensureContext(ctx)
	if err := llm.ensureOpen(); err != nil {
		return nil, err
	}
	if llm.Embedder == nil {
		return nil, errors.New("missing embedding model")
	} else {
		if !llm.Embedder.initialized() {
			if initErr := llm.InitEmbedding(); initErr != nil {
				return nil, initErr
			}
		}
	}

	// Get the embedder from the client
	embedder, err := llm.Embedder.NewEmbedder()
	if err != nil {
		return result, err
	}
	if err := llm.validateSearchDimension(ctx, prefix+"aillm_vector_idx", embedder); err != nil {
		return result, err
	}

	// Setup Redis vector store
	redisVector := redisvector.WithIndexName(prefix+"aillm_vector_idx", true)
	embedderVector := redisvector.WithEmbedder(embedder)

	redisHostURL, redisConnectionErr := llm.getRedisHost()
	if redisConnectionErr != nil {
		return result, redisConnectionErr
	}
	store, err := redisvector.New(ctx, redisvector.WithConnectionURL(redisHostURL), redisVector, embedderVector)
	if err != nil {
		return result, err
	}
	optionsVector := []vectorstores.Option{
		vectorstores.WithScoreThreshold(ScoreThreshold),
		vectorstores.WithEmbedder(embedder),
	}
	results, err := store.SimilaritySearch(ctx, Query, rowCount, optionsVector...)
	if err != nil && !strings.Contains(err.Error(), "no such index") {
		return result, fmt.Errorf("search error: %v", err)
	}
	return results, nil
}

func (llm *LLMContainer) validateSearchDimension(ctx context.Context, indexName string, embedder embeddings.Embedder) error {
	if llm.RedisClient.redisClient == nil {
		return nil
	}
	embeddingDim, err := llm.currentEmbeddingDimension(ctx, embedder)
	if err != nil {
		return err
	}
	return llm.ensureIndexDimension(ctx, indexName, embeddingDim)
}

// FindKNN performs a K-Nearest Neighbors (KNN) search on the stored vector embeddings.
//
// This function retrieves the most relevant documents based on the provided query,
// using the KNN algorithm to rank them according to their proximity in the vector space.
//
// Parameters:
//   - prefix: A string prefix used to identify relevant vector entries.
//   - searchQuery: The query string to find the nearest neighbors for.
//   - rowCount: The number of closest neighbors to retrieve.
//   - ScoreThreshold: The minimum similarity score for considering results.
//
// Returns:
//   - []schema.Document: The retrieved relevant documents.
//   - error: An error if the search fails or the embedding model is missing.
func (llm *LLMContainer) FindKNN(prefix, searchQuery string, rowCount int, ScoreThreshold float32) ([]schema.Document, error) {
	return llm.findKNN(context.Background(), prefix, searchQuery, rowCount, ScoreThreshold)
}

func (llm *LLMContainer) findKNN(ctx context.Context, prefix, searchQuery string, rowCount int, ScoreThreshold float32) ([]schema.Document, error) {
	var result []schema.Document
	ctx = ensureContext(ctx)
	if err := llm.ensureOpen(); err != nil {
		return nil, err
	}

	if llm.Embedder == nil {
		return nil, errors.New("missing embedding model")
	}
	if !llm.Embedder.initialized() {
		if initErr := llm.InitEmbedding(); initErr != nil {
			return nil, initErr
		}
	}

	embedder, err := llm.Embedder.NewEmbedder()
	if err != nil {
		return result, err
	}
	if err := llm.validateSearchDimension(ctx, prefix+"aillm_vector_idx", embedder); err != nil {
		return result, err
	}

	redisVector := redisvector.WithIndexName(prefix+"aillm_vector_idx", true)
	embedderVector := redisvector.WithEmbedder(embedder)
	redisHostURL, redisConnectionErr := llm.getRedisHost()
	if redisConnectionErr != nil {
		return result, redisConnectionErr
	}

	store, err := redisvector.New(ctx, redisvector.WithConnectionURL(redisHostURL), redisVector, embedderVector)
	if err != nil {
		return result, err
	}

	optionsVector := []vectorstores.Option{
		vectorstores.WithScoreThreshold(ScoreThreshold),
		vectorstores.WithEmbedder(embedder),
	}

	retriever := vectorstores.ToRetriever(store, rowCount, optionsVector...)

	resDocs, err := retriever.GetRelevantDocuments(ctx, searchQuery)
	if err != nil {
		return result, err
	}
	return resDocs, nil
}

// HybridSearch performs a hybrid search combining vector similarity and lexical search for improved accuracy.
//
// This function combines the power of semantic vector search with traditional keyword-based search
// to provide more accurate and comprehensive results. It uses techniques like Reciprocal Rank Fusion (RRF)
// to merge results from both search methods.
//
// Parameters:
//   - prefix: A string prefix used to identify relevant vector entries.
//   - searchQuery: The query string to search for.
//   - rowCount: The number of results to retrieve.
//   - ScoreThreshold: The minimum similarity score threshold for results.
//   - config: Configuration for hybrid search behavior.
//
// Returns:
//   - []schema.Document: The retrieved relevant documents with hybrid scores.
//   - error: An error if the search fails or required components are missing.
func (llm *LLMContainer) HybridSearch(prefix, searchQuery string, rowCount int, ScoreThreshold float32, config *HybridSearchConfig) ([]schema.Document, error) {
	return llm.hybridSearch(context.Background(), prefix, searchQuery, rowCount, ScoreThreshold, config)
}

func (llm *LLMContainer) hybridSearch(ctx context.Context, prefix, searchQuery string, rowCount int, ScoreThreshold float32, config *HybridSearchConfig) ([]schema.Document, error) {
	ctx = ensureContext(ctx)
	if config == nil {
		defaultConfig := DefaultHybridSearchConfig()
		config = &defaultConfig
	}

	// Validate configuration
	if config.VectorWeight < 0 || config.VectorWeight > 1 {
		return nil, errors.New("vector weight must be between 0 and 1")
	}
	if config.LexicalWeight < 0 || config.LexicalWeight > 1 {
		return nil, errors.New("lexical weight must be between 0 and 1")
	}
	if config.VectorWeight+config.LexicalWeight != 1.0 {
		// Normalize weights
		total := config.VectorWeight + config.LexicalWeight
		config.VectorWeight = config.VectorWeight / total
		config.LexicalWeight = config.LexicalWeight / total
	}

	// Perform vector similarity search
	vectorResults, err := hybridVectorSearchFn(llm, ctx, prefix, searchQuery, config.MaxResults, config.MinVectorScore)
	if err != nil {
		return nil, fmt.Errorf("vector search failed: %v", err)
	}

	// Perform lexical search. A lexical failure must not discard successful vector hits.
	lexicalResults, err := hybridLexicalSearchFn(llm, ctx, prefix, searchQuery, config.MaxResults, config.MinLexicalScore)
	if err != nil {
		log.Printf("lexical search failed, continuing with vector results: %v", err)
		lexicalResults = nil
	}

	hybridResults := llm.rankHybridResults(vectorResults, lexicalResults, config)
	return documentsFromHybridResults(hybridResults, rowCount), nil
}

// hybridVectorSearchFn and hybridLexicalSearchFn default to the production search
// methods. Tests may replace them to simulate search outcomes without Redis.
var hybridVectorSearchFn = (*LLMContainer).performVectorSearch
var hybridLexicalSearchFn = (*LLMContainer).performLexicalSearch

// rankHybridResults converts distances to similarities, normalizes lexical scores,
// combines the two result sets, and sorts by HybridScore descending.
func (llm *LLMContainer) rankHybridResults(vectorResults, lexicalResults []HybridSearchResult, config *HybridSearchConfig) []HybridSearchResult {
	if config == nil {
		defaultConfig := DefaultHybridSearchConfig()
		config = &defaultConfig
	}

	hybridResults := llm.combineSearchResults(vectorResults, lexicalResults, config)
	sort.Slice(hybridResults, func(i, j int) bool {
		return hybridResults[i].HybridScore > hybridResults[j].HybridScore
	})
	return hybridResults
}

// documentsFromHybridResults writes higher-is-better scores onto returned documents.
func documentsFromHybridResults(hybridResults []HybridSearchResult, rowCount int) []schema.Document {
	limit := rowCount
	if limit > len(hybridResults) {
		limit = len(hybridResults)
	}
	if limit < 0 {
		limit = 0
	}

	finalResults := make([]schema.Document, 0, limit)
	for i := 0; i < limit; i++ {
		doc := hybridResults[i].Document
		if doc.Metadata == nil {
			doc.Metadata = make(map[string]interface{})
		}
		doc.Metadata["hybrid_score"] = hybridResults[i].HybridScore
		doc.Metadata["vector_score"] = hybridResults[i].VectorScore
		doc.Metadata["lexical_score"] = hybridResults[i].LexicalScore
		doc.Metadata["search_type"] = hybridResults[i].SearchType
		doc.Score = float32(hybridResults[i].HybridScore)
		finalResults = append(finalResults, doc)
	}
	return finalResults
}

// performVectorSearch executes vector similarity search
func (llm *LLMContainer) performVectorSearch(ctx context.Context, prefix, searchQuery string, maxResults int, minScore float32) ([]HybridSearchResult, error) {
	ctx = ensureContext(ctx)
	if llm.Embedder == nil {
		return nil, errors.New("missing embedding model")
	}

	if !llm.Embedder.initialized() {
		if initErr := llm.InitEmbedding(); initErr != nil {
			return nil, initErr
		}
	}

	// Get the embedder from the client
	embedder, err := llm.Embedder.NewEmbedder()
	if err != nil {
		return nil, err
	}
	if err := llm.validateSearchDimension(ctx, prefix+"aillm_vector_idx", embedder); err != nil {
		return nil, err
	}

	// Setup Redis vector store
	redisVector := redisvector.WithIndexName(prefix+"aillm_vector_idx", true)
	embedderVector := redisvector.WithEmbedder(embedder)

	redisHostURL, redisConnectionErr := llm.getRedisHost()
	if redisConnectionErr != nil {
		return nil, redisConnectionErr
	}

	store, err := redisvector.New(ctx, redisvector.WithConnectionURL(redisHostURL), redisVector, embedderVector)
	if err != nil {
		return nil, err
	}

	optionsVector := []vectorstores.Option{
		vectorstores.WithScoreThreshold(minScore),
		vectorstores.WithEmbedder(embedder),
	}

	results, err := store.SimilaritySearch(ctx, searchQuery, maxResults, optionsVector...)
	if err != nil && !strings.Contains(err.Error(), "no such index") {
		return nil, fmt.Errorf("vector search error: %v", err)
	}

	hybridResults := make([]HybridSearchResult, 0, len(results))
	for _, doc := range results {
		hybridResults = append(hybridResults, vectorSearchResultFromDocument(doc))
	}

	return hybridResults, nil
}

// vectorSearchResultFromDocument converts Redis/langchaingo cosine distance into a
// higher-is-better similarity score. The original distance is kept in metadata.
func vectorSearchResultFromDocument(doc schema.Document) HybridSearchResult {
	distance := float64(doc.Score)
	similarity := vectorDistanceToSimilarity(distance)
	doc.Metadata = cloneMetadata(doc.Metadata)
	doc.Metadata[vectorDistanceMetadataKey] = distance
	doc.Score = float32(similarity)
	return HybridSearchResult{
		Document:     doc,
		VectorScore:  similarity,
		LexicalScore: 0.0,
		HybridScore:  0.0,
		SearchType:   "vector",
	}
}

// performLexicalSearch executes lexical/keyword search using Redis FT.SEARCH
func (llm *LLMContainer) performLexicalSearch(ctx context.Context, prefix, searchQuery string, maxResults int, minScore float32) ([]HybridSearchResult, error) {
	ctx = ensureContext(ctx)
	rdb := llm.RedisClient.redisClient
	if rdb == nil {
		return nil, errors.New("redis client is not initialized")
	}

	// Create a text index name for lexical search
	textIndexName := prefix + "aillm_text_idx"

	// Ensure text index exists
	err := llm.createTextIndex(ctx, textIndexName, prefix)
	if err != nil {
		return nil, fmt.Errorf("failed to create text index: %v", err)
	}

	// Perform FT.SEARCH query for lexical search
	finalSearchQuery := llm.buildLexicalSearchQuery(searchQuery)

	// If no valid keywords found, return empty results
	if finalSearchQuery == "" {
		return []HybridSearchResult{}, nil
	}

	// if strings.Contains(searchQuery, "\n") {
	// 	// convert each line to a separate redis "OR" query
	// 	lines := strings.Split(searchQuery, "\n")
	// 	query := ""
	// 	for idx, line := range lines {
	// 		searchExpression := fmt.Sprintf("(@content:*%s*)", llm.escapeRedisSearchQuery(line))
	// 		if idx > 0 {
	// 			query += " | "
	// 		}
	// 		query += searchExpression
	// 	}
	// 	searchQuery = query
	// } else {
	// 	searchQuery = fmt.Sprintf("(@content:*%s*)", llm.escapeRedisSearchQuery(searchQuery))
	// }

	searchResults, err := rdb.Do(ctx,
		"FT.SEARCH", textIndexName,
		finalSearchQuery,
		"LIMIT", 0, maxResults,
		"WITHSCORES").Result()

	if err != nil {
		return nil, fmt.Errorf("lexical search error: %v", err)
	}

	// Parse Redis FT.SEARCH results
	return llm.parseRedisSearchResults(searchResults, "lexical")
}

// createTextIndex creates a text index for lexical search if it doesn't exist
func (llm *LLMContainer) createTextIndex(ctx context.Context, indexName, prefix string) error {
	ctx = ensureContext(ctx)
	rdb := llm.RedisClient.redisClient
	if rdb == nil {
		return errors.New("redis client is not initialized")
	}

	// Check if index exists
	_, err := rdb.Do(ctx, "FT.INFO", indexName).Result()
	if err == nil {
		return nil // Index already exists
	}

	// Create text index for lexical search
	_, err = rdb.Do(ctx,
		"FT.CREATE", indexName,
		"ON", "HASH",
		"PREFIX", "1", "doc:"+prefix,
		"SCHEMA",
		"content", "TEXT").Result()
	if isIndexAlreadyExists(err) {
		return nil
	}

	return err
}

// buildLexicalSearchQuery turns user text into a Redis FT.SEARCH expression.
// Punctuation in the user text is treated as a token separator so characters such
// as < and > can appear in the query without becoming Redis syntax. Remaining
// token text is escaped, and the field wrappers and OR joiners stay intact.
func (llm *LLMContainer) buildLexicalSearchQuery(searchQuery string) string {
	keywords := []string{}
	for _, word := range lexicalSearchTokens(searchQuery) {
		if len(word) > 2 {
			keywords = append(keywords, llm.escapeRedisSearchQuery(word))
		}
	}

	finalSearchQuery := ""
	for i, keyword := range keywords {
		if i > 0 {
			finalSearchQuery += " | "
		}
		finalSearchQuery += fmt.Sprintf("(@content:*%s*)", keyword)
	}
	return finalSearchQuery
}

// lexicalSearchTokens keeps letters, digits, and underscores, matching Redis TEXT
// tokenization more closely than leaving punctuation inside wildcard terms.
func lexicalSearchTokens(searchQuery string) []string {
	var token strings.Builder
	tokens := make([]string, 0)
	flush := func() {
		if token.Len() == 0 {
			return
		}
		tokens = append(tokens, token.String())
		token.Reset()
	}
	for _, r := range searchQuery {
		if isLexicalSearchTokenRune(r) {
			token.WriteRune(r)
			continue
		}
		flush()
	}
	flush()
	return tokens
}

func isLexicalSearchTokenRune(r rune) bool {
	return r == '_' || unicode.IsLetter(r) || unicode.IsDigit(r)
}

// escapeRedisSearchQuery escapes special characters for Redis FT.SEARCH
func (llm *LLMContainer) escapeRedisSearchQuery(query string) string {
	// Replace special characters that have meaning in Redis FT.SEARCH
	// We need to escape these characters to prevent syntax errors
	replacements := map[string]string{
		"\\": "\\\\", // Backslash must be escaped first
		",":  "\\,",
		".":  "\\.",
		"<":  "\\<",
		">":  "\\>",
		"@":  "\\@",
		"(":  "\\(",
		")":  "\\)",
		"[":  "\\[",
		"]":  "\\]",
		"{":  "\\{",
		"}":  "\\}",
		"*":  "\\*",
		"+":  "\\+",
		"?":  "\\?",
		"|":  "\\|",
		"^":  "\\^",
		"$":  "\\$",
		"-":  "\\-",
		"=":  "\\=",
		"~":  "\\~",
		":":  "\\:",
		";":  "\\;",
		"!":  "\\!",
		"#":  "\\#",
		"%":  "\\%",
		"&":  "\\&",
		"'":  "\\'",
		"\"": "\\\"",
		"/":  "\\/", // Forward slash should also be escaped
		"`":  "\\`",
	}

	escaped := query
	// Process backslash first to avoid double escaping
	escaped = strings.ReplaceAll(escaped, "\\", "\\\\")

	// Then process all other special characters
	for old, new := range replacements {
		if old != "\\" { // Skip backslash as it's already processed
			escaped = strings.ReplaceAll(escaped, old, new)
		}
	}

	return escaped
}

// parseRedisSearchResults parses Redis FT.SEARCH results into HybridSearchResult format
func (llm *LLMContainer) parseRedisSearchResults(results interface{}, searchType string) ([]HybridSearchResult, error) {
	var hybridResults []HybridSearchResult

	// Handle the new Redis response format
	resultMap, ok := results.(map[interface{}]interface{})
	if !ok {
		return hybridResults, nil
	}

	// Extract the results array from the new format
	resultsArray, ok := resultMap["results"]
	if !ok {
		return hybridResults, nil
	}

	resultsSlice, ok := resultsArray.([]interface{})
	if !ok {
		return hybridResults, nil
	}

	// Parse each result in the results array
	for _, resultItem := range resultsSlice {
		// Each result item should be a map with "id", "score", and "values" fields
		resultMap, ok := resultItem.(map[interface{}]interface{})
		if !ok {
			continue
		}

		// Extract document ID
		docKey, ok := resultMap["id"].(string)
		if !ok {
			continue
		}

		// Extract score
		var score float64
		if scoreVal, ok := resultMap["score"]; ok {
			switch v := scoreVal.(type) {
			case string:
				score = llm.parseFloat(v)
			case float64:
				score = v
			case int64:
				score = float64(v)
			}
		}

		// Extract document values/fields
		values, ok := resultMap["extra_attributes"].(map[interface{}]interface{})
		if !ok {
			continue
		}

		// Extract document content
		doc := schema.Document{
			Metadata: make(map[string]interface{}),
		}
		doc.Metadata["id"] = docKey

		// Parse field-value pairs from the values map
		for fieldName, fieldValue := range values {
			fieldNameStr, ok := fieldName.(string)
			if !ok {
				continue
			}

			fieldValueStr, ok := fieldValue.(string)
			if !ok {
				continue
			}

			switch fieldNameStr {
			case "content":
				doc.PageContent = fieldValueStr
			case "rawkey":
				doc.Metadata["rawkey"] = fieldValueStr
			case "Keywords":
				doc.Metadata["keywords"] = fieldValueStr
			case "sources":
				doc.Metadata["sources"] = fieldValueStr
			}
		}

		hybridResults = append(hybridResults, HybridSearchResult{
			Document:     doc,
			VectorScore:  0.0,
			LexicalScore: score,
			HybridScore:  0.0,
			SearchType:   searchType,
		})
	}

	return hybridResults, nil
}

// parseFloat safely parses a string to float64
func (llm *LLMContainer) parseFloat(s string) float64 {
	if val, err := strconv.ParseFloat(s, 64); err == nil {
		return val
	}
	return 0.0
}

// combineSearchResults combines vector and lexical search results using hybrid scoring.
// Vector distances are converted to similarities and lexical scores are normalized
// onto a higher-is-better [0, 1] scale before fusion.
func (llm *LLMContainer) combineSearchResults(vectorResults, lexicalResults []HybridSearchResult, config *HybridSearchConfig) []HybridSearchResult {
	if config == nil {
		defaultConfig := DefaultHybridSearchConfig()
		config = &defaultConfig
	}

	vectorResults = normalizeVectorSearchResults(vectorResults, config.MinVectorScore)
	lexicalResults = normalizeLexicalSearchResults(lexicalResults, config.MinLexicalScore)

	resultMap := make(map[string]HybridSearchResult)

	for i, result := range vectorResults {
		docID := llm.getDocumentID(result.Document)
		if config.UseRRF {
			result.HybridScore = llm.calculateRRF(i+1, 0, config.RRFConstant, config.VectorWeight, config.LexicalWeight)
		} else {
			result.HybridScore = config.VectorWeight * result.VectorScore
		}
		result.SearchType = "vector"
		resultMap[docID] = result
	}

	for i, result := range lexicalResults {
		docID := llm.getDocumentID(result.Document)
		if existing, exists := resultMap[docID]; exists {
			if config.UseRRF {
				vectorRank := llm.findRank(docID, vectorResults)
				lexicalRank := i + 1
				existing.HybridScore = llm.calculateRRF(vectorRank, lexicalRank, config.RRFConstant, config.VectorWeight, config.LexicalWeight)
			} else {
				existing.HybridScore = config.VectorWeight*existing.VectorScore + config.LexicalWeight*result.LexicalScore
			}
			existing.LexicalScore = result.LexicalScore
			existing.SearchType = "hybrid"
			resultMap[docID] = existing
		} else {
			if config.UseRRF {
				result.HybridScore = llm.calculateRRF(0, i+1, config.RRFConstant, config.VectorWeight, config.LexicalWeight)
			} else {
				result.HybridScore = config.LexicalWeight * result.LexicalScore
			}
			result.SearchType = "lexical"
			resultMap[docID] = result
		}
	}

	finalResults := make([]HybridSearchResult, 0, len(resultMap))
	for _, result := range resultMap {
		finalResults = append(finalResults, result)
	}

	return finalResults
}

// normalizeVectorSearchResults converts cosine distance into similarity, filters by
// MinVectorScore, and sorts remaining hits from strongest to weakest.
func normalizeVectorSearchResults(results []HybridSearchResult, minScore float32) []HybridSearchResult {
	normalized := make([]HybridSearchResult, 0, len(results))
	for _, result := range results {
		similarity, distance := vectorResultSimilarity(result)
		if similarity < float64(minScore) {
			continue
		}
		result.Document.Metadata = cloneMetadata(result.Document.Metadata)
		result.Document.Metadata[vectorDistanceMetadataKey] = distance
		result.Document.Score = float32(similarity)
		result.VectorScore = similarity
		normalized = append(normalized, result)
	}
	sort.SliceStable(normalized, func(i, j int) bool {
		return normalized[i].VectorScore > normalized[j].VectorScore
	})
	return normalized
}

// vectorResultSimilarity returns a higher-is-better similarity and the original distance.
// Stored vector_distance is preferred so already converted results are not converted twice.
// Otherwise VectorScore is treated as Redis/langchaingo cosine distance.
func vectorResultSimilarity(result HybridSearchResult) (similarity float64, distance float64) {
	if result.Document.Metadata != nil {
		if raw, ok := metadataFloat(result.Document.Metadata[vectorDistanceMetadataKey]); ok {
			return vectorDistanceToSimilarity(raw), raw
		}
	}
	distance = result.VectorScore
	return vectorDistanceToSimilarity(distance), distance
}

func vectorDistanceToSimilarity(distance float64) float64 {
	return clamp01(1 - distance)
}

func clamp01(value float64) float64 {
	if value < 0 {
		return 0
	}
	if value > 1 {
		return 1
	}
	return value
}

// normalizeLexicalSearchResults scales lexical scores by the maximum score in the
// current result set so they share the vector similarity [0, 1] range.
func normalizeLexicalSearchResults(results []HybridSearchResult, minScore float32) []HybridSearchResult {
	maxScore := 0.0
	for _, result := range results {
		if result.LexicalScore > maxScore {
			maxScore = result.LexicalScore
		}
	}

	normalized := make([]HybridSearchResult, 0, len(results))
	for _, result := range results {
		score := 0.0
		if maxScore > 0 {
			score = result.LexicalScore / maxScore
		}
		score = clamp01(score)
		if score < float64(minScore) {
			continue
		}
		result.Document.Metadata = cloneMetadata(result.Document.Metadata)
		result.Document.Score = float32(score)
		result.LexicalScore = score
		normalized = append(normalized, result)
	}
	sort.SliceStable(normalized, func(i, j int) bool {
		return normalized[i].LexicalScore > normalized[j].LexicalScore
	})
	return normalized
}

func cloneMetadata(metadata map[string]interface{}) map[string]interface{} {
	cloned := make(map[string]interface{}, len(metadata)+1)
	for key, value := range metadata {
		cloned[key] = value
	}
	return cloned
}

func metadataFloat(value interface{}) (float64, bool) {
	switch n := value.(type) {
	case float64:
		return n, true
	case float32:
		return float64(n), true
	case int:
		return float64(n), true
	case int64:
		return float64(n), true
	case string:
		parsed, err := strconv.ParseFloat(n, 64)
		if err != nil {
			return 0, false
		}
		return parsed, true
	default:
		return 0, false
	}
}

// calculateRRF calculates the Reciprocal Rank Fusion score
func (llm *LLMContainer) calculateRRF(vectorRank, lexicalRank int, constant, vectorWeight, lexicalWeight float64) float64 {
	score := 0.0

	if vectorRank > 0 {
		score += vectorWeight * (1.0 / (constant + float64(vectorRank)))
	}

	if lexicalRank > 0 {
		score += lexicalWeight * (1.0 / (constant + float64(lexicalRank)))
	}

	return score
}

// getDocumentID extracts a unique identifier from a document
func (llm *LLMContainer) getDocumentID(doc schema.Document) string {
	if id, exists := doc.Metadata["id"]; exists {
		return fmt.Sprintf("%v", id)
	}

	// Fallback to content hash if no ID
	return fmt.Sprintf("%x", hash(doc.PageContent))
}

// findRank finds the rank of a document in a result set
func (llm *LLMContainer) findRank(docID string, results []HybridSearchResult) int {
	for i, result := range results {
		if llm.getDocumentID(result.Document) == docID {
			return i + 1
		}
	}
	return 0
}

// hash generates a simple hash for a string
func hash(s string) uint32 {
	h := uint32(0)
	for _, c := range s {
		h = h*31 + uint32(c)
	}
	return h
}

// performLexicalSearchOnly performs lexical search only and returns results in standard format
//
// This function performs only lexical/keyword search without vector similarity.
//
// Parameters:
//   - prefix: A string prefix used to identify relevant vector entries.
//   - searchQuery: The query string to search for.
//   - rowCount: The number of results to retrieve.
//   - ScoreThreshold: The minimum similarity score threshold for results.
//
// Returns:
//   - []schema.Document: The retrieved relevant documents.
//   - error: An error if the search fails.
func (llm *LLMContainer) performLexicalSearchOnly(ctx context.Context, prefix, searchQuery string, rowCount int, ScoreThreshold float32) ([]schema.Document, error) {
	// Perform lexical search
	hybridResults, err := llm.performLexicalSearch(ctx, prefix, searchQuery, rowCount, ScoreThreshold)
	if err != nil {
		return nil, fmt.Errorf("lexical search failed: %v", err)
	}

	// Sort by lexical score (descending)
	sort.Slice(hybridResults, func(i, j int) bool {
		return hybridResults[i].LexicalScore > hybridResults[j].LexicalScore
	})

	// Convert to schema.Document slice
	var finalResults []schema.Document
	limit := rowCount
	if limit > len(hybridResults) {
		limit = len(hybridResults)
	}

	for i := 0; i < limit; i++ {
		doc := hybridResults[i].Document
		// Add lexical score to metadata
		if doc.Metadata == nil {
			doc.Metadata = make(map[string]interface{})
		}
		doc.Metadata["lexical_score"] = hybridResults[i].LexicalScore
		doc.Metadata["search_type"] = "lexical"
		doc.Score = float32(hybridResults[i].LexicalScore)
		finalResults = append(finalResults, doc)
	}

	return finalResults, nil
}

// SemanticSearch performs enhanced semantic search using the best available algorithm
//
// This function automatically selects the most appropriate search algorithm based on
// the system configuration and query characteristics.
//
// Parameters:
//   - prefix: A string prefix used to identify relevant vector entries.
//   - searchQuery: The query string to search for.
//   - rowCount: The number of results to retrieve.
//   - ScoreThreshold: The minimum similarity score threshold for results.
//
// Returns:
//   - []schema.Document: The retrieved relevant documents.
//   - error: An error if the search fails.
func (llm *LLMContainer) SemanticSearch(prefix, searchQuery string, rowCount int, ScoreThreshold float32) ([]schema.Document, error) {
	return llm.semanticSearch(context.Background(), prefix, searchQuery, rowCount, ScoreThreshold)
}

func (llm *LLMContainer) semanticSearch(ctx context.Context, prefix, searchQuery string, rowCount int, ScoreThreshold float32) ([]schema.Document, error) {
	// Use hybrid search for better accuracy. Returned scores are higher-is-better.
	config := DefaultHybridSearchConfig()
	config.MaxResults = rowCount * 2 // Get more results for better fusion

	return llm.hybridSearch(ctx, prefix, searchQuery, rowCount, ScoreThreshold, &config)
}
