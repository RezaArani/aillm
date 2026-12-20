package aillm

import (
	"context"
	"fmt"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/uuid"
	"github.com/redis/go-redis/v9"
	"github.com/tmc/langchaingo/embeddings"
	"github.com/tmc/langchaingo/llms"
)

type deterministicEmbedClient struct {
	mu    sync.Mutex
	dim   int
	ready bool
}

func (d *deterministicEmbedClient) NewLLMClient() (llms.Model, error) {
	d.mu.Lock()
	d.ready = true
	d.mu.Unlock()
	return &mockLLMClient{responses: []*llms.ContentResponse{textResponse("1"), textResponse("ok")}}, nil
}

func (d *deterministicEmbedClient) NewEmbedder() (embeddings.Embedder, error) {
	d.mu.Lock()
	d.ready = true
	d.mu.Unlock()
	return d, nil
}

func (d *deterministicEmbedClient) initialized() bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.ready
}

func (d *deterministicEmbedClient) GetConfig() LLMConfig {
	return LLMConfig{AiModel: "deterministic-embed", EmbeddingDimension: d.dim}
}

func (d *deterministicEmbedClient) EmbedDocuments(ctx context.Context, texts []string) ([][]float32, error) {
	out := make([][]float32, len(texts))
	for i, text := range texts {
		vec, err := d.EmbedQuery(ctx, text)
		if err != nil {
			return nil, err
		}
		out[i] = vec
	}
	return out, nil
}

func (d *deterministicEmbedClient) EmbedQuery(ctx context.Context, text string) ([]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	dim := d.dim
	if dim <= 0 {
		dim = 8
	}
	vec := make([]float32, dim)
	for i := 0; i < dim; i++ {
		vec[i] = float32((int(text[i%len(text)])+i+1)%17) / 17
	}
	var norm float32
	for _, v := range vec {
		norm += v * v
	}
	if norm == 0 {
		vec[0] = 1
		return vec, nil
	}
	return vec, nil
}

func redisIntegrationAddr(t *testing.T) string {
	t.Helper()
	if os.Getenv("AILLM_REDIS_INTEGRATION") != "1" {
		t.Skip("set AILLM_REDIS_INTEGRATION=1 to run Redis integration tests")
	}
	addr := os.Getenv("REDIS_TEST_ADDR")
	if addr == "" {
		addr = "127.0.0.1:16379"
	}
	return addr
}

func newIntegrationContainer(t *testing.T, dim int, redisClient RedisClient) (*LLMContainer, string) {
	t.Helper()
	prefix := "itest" + strings.ReplaceAll(uuid.NewString(), "-", "")[:12]
	embedder := &deterministicEmbedClient{dim: dim, ready: true}
	llm := &LLMContainer{
		Embedder:         embedder,
		LLMClient:        &mockLLMClient{config: LLMConfig{AiModel: "mock-chat"}, responses: manySafeResponses(20)},
		RedisClient:      redisClient,
		SearchAlgorithm:  SimilaritySearch,
		AllowHallucinate: true,
		ScoreThreshold:   0.01,
		RagRowCount:      5,
		EmbeddingConfig:  EmbeddingConfig{ChunkSize: 2048, ChunkOverlap: 100},
		Temperature:      0.01,
		TopP:             0.01,
	}
	if err := llm.Init(); err != nil {
		t.Fatalf("Init() error = %v", err)
	}
	t.Cleanup(func() {
		cleanupIntegrationPrefix(llm, prefix)
		_ = llm.Close()
	})
	return llm, prefix
}

func manySafeResponses(n int) []*llms.ContentResponse {
	out := make([]*llms.ContentResponse, 0, n)
	for i := 0; i < n; i++ {
		out = append(out, textResponse("1"))
		out = append(out, textResponse("integration-answer"))
		out = append(out, textResponse("memory-summary"))
	}
	return out
}

func cleanupIntegrationPrefix(llm *LLMContainer, prefix string) {
	if llm == nil || llm.RedisClient.redisClient == nil {
		return
	}
	ctx := context.Background()
	keys, err := llm.RedisClient.redisClient.Keys(ctx, "*"+prefix+"*").Result()
	if err == nil && len(keys) > 0 {
		_ = llm.RedisClient.redisClient.Del(ctx, keys...).Err()
	}
	indexes, err := llm.RedisClient.redisClient.Do(ctx, "FT._LIST").Result()
	if err != nil {
		return
	}
	list, ok := indexes.([]any)
	if !ok {
		return
	}
	for _, item := range list {
		name := fmt.Sprintf("%v", item)
		if strings.Contains(name, prefix) {
			_, _ = llm.RedisClient.redisClient.Do(ctx, "FT.DROPINDEX", name, "DD").Result()
		}
	}
}

func TestRedisIntegrationAuthAndSearch(t *testing.T) {
	addr := redisIntegrationAddr(t)
	password := "p@ss:word"
	username := "acluser"
	admin := redis.NewClient(&redis.Options{Addr: addr})
	defer admin.Close()
	ctx := context.Background()
	if err := admin.Ping(ctx).Err(); err != nil {
		t.Fatalf("admin ping: %v", err)
	}
	_ = admin.Do(ctx, "ACL", "SETUSER", username, "on", ">"+password, "~*", "&*", "+@all").Err()

	llm, prefix := newIntegrationContainer(t, 8, RedisClient{
		Host:     addr,
		Username: username,
		Password: password,
	})

	contents := LLMEmbeddingContent{
		Text:    "SemMapas launched in Portugal in 2023 near Lisbon harbor.",
		Title:   "SemMapas",
		Sources: "integration",
		Id:      "doc-1",
	}
	embedded, err := llm.EmbeddText("semmapas", contents, llm.WithEmbeddingPrefix(prefix), llm.WithLanguage("en"))
	if err != nil {
		t.Fatalf("EmbeddText() error = %v", err)
	}
	if len(embedded.Contents) == 0 {
		t.Fatal("expected embedded contents")
	}

	reused, err := llm.EmbeddText("semmapas-2", LLMEmbeddingContent{
		Text:  "Lisbon harbor hosts the SemMapas launch event.",
		Title: "Harbor",
		Id:    "doc-2",
	}, llm.WithEmbeddingPrefix(prefix), llm.WithLanguage("en"))
	if err != nil {
		t.Fatalf("second EmbeddText() error = %v", err)
	}
	if len(reused.Contents) == 0 {
		t.Fatal("expected reused index write to succeed")
	}

	searchPrefix := "context:" + prefix + ":semmapas:en:"
	docs, err := llm.CosineSimilarity(searchPrefix, "Where was SemMapas launched?", 5, 0.01)
	if err != nil {
		t.Fatalf("CosineSimilarity() error = %v", err)
	}
	if len(docs) == 0 {
		t.Fatal("expected similarity search hits")
	}

	knnDocs, err := llm.FindKNN(searchPrefix, "SemMapas Portugal", 5, 0.01)
	if err != nil {
		t.Fatalf("FindKNN() error = %v", err)
	}
	if len(knnDocs) == 0 {
		t.Fatal("expected KNN hits")
	}

	lexical, err := llm.performLexicalSearchOnly(context.Background(), searchPrefix, "Portugal Lisbon", 5, 0)
	if err != nil {
		t.Fatalf("lexical search error = %v", err)
	}
	if len(lexical) == 0 {
		t.Fatal("expected lexical hits")
	}

	hybrid, err := llm.HybridSearch(searchPrefix, "SemMapas Portugal", 5, 0.01, nil)
	if err != nil {
		t.Fatalf("HybridSearch() error = %v", err)
	}
	if len(hybrid) == 0 {
		t.Fatal("expected hybrid hits")
	}

	rrf := DefaultHybridSearchConfig()
	rrf.UseRRF = true
	rrfDocs, err := llm.HybridSearch(searchPrefix, "SemMapas Portugal", 5, 0.01, &rrf)
	if err != nil {
		t.Fatalf("RRF HybridSearch() error = %v", err)
	}
	if len(rrfDocs) == 0 {
		t.Fatal("expected RRF hits")
	}

	if docs[0].Metadata["rawkey"] == nil && docs[0].Metadata["sources"] == nil {
		t.Logf("document metadata = %#v", docs[0].Metadata)
	}

	indexName := searchPrefix + "aillm_vector_idx"
	info, err := llm.RedisClient.redisClient.Do(context.Background(), "FT.INFO", indexName).Result()
	if err != nil {
		t.Fatalf("FT.INFO() error = %v", err)
	}
	encoded := strings.ToLower(fmt.Sprintf("%v", info))
	if strings.Contains(encoded, "deterministic-embed") || strings.Contains(encoded, "embedding_model") || strings.Contains(encoded, "provider") {
		t.Fatalf("index metadata unexpectedly identified the embedding model: %s", encoded)
	}
	dim, exists, dimErr := redisIndexVectorDimension(context.Background(), llm.RedisClient.redisClient, indexName)
	if dimErr != nil || !exists || dim != 8 {
		t.Fatalf("index dimension = %d exists=%v err=%v", dim, exists, dimErr)
	}
}

func TestRedisIntegrationPasswordOnlyAndNamespaceIsolation(t *testing.T) {
	addr := redisIntegrationAddr(t)
	password := os.Getenv("REDIS_TEST_PASSWORD")
	llmA, prefixA := newIntegrationContainer(t, 8, RedisClient{Host: addr, Password: password})
	llmB, prefixB := newIntegrationContainer(t, 8, RedisClient{Host: addr, Password: password})

	if _, err := llmA.EmbeddText("alpha", LLMEmbeddingContent{Text: "alpha namespace unique phrase", Id: "a1"}, llmA.WithEmbeddingPrefix(prefixA), llmA.WithLanguage("en")); err != nil {
		t.Fatalf("embed A: %v", err)
	}
	if _, err := llmB.EmbeddText("beta", LLMEmbeddingContent{Text: "beta namespace unique phrase", Id: "b1"}, llmB.WithEmbeddingPrefix(prefixB), llmB.WithLanguage("en")); err != nil {
		t.Fatalf("embed B: %v", err)
	}

	docsA, err := llmA.CosineSimilarity("context:"+prefixA+":alpha:en:", "alpha namespace unique phrase", 5, 0.01)
	if err != nil {
		t.Fatalf("search A: %v", err)
	}
	for _, doc := range docsA {
		if strings.Contains(doc.PageContent, "beta namespace") {
			t.Fatalf("namespace leak into A: %q", doc.PageContent)
		}
	}
}

func TestRedisIntegrationDimensionMismatch(t *testing.T) {
	addr := redisIntegrationAddr(t)
	llm, prefix := newIntegrationContainer(t, 8, RedisClient{Host: addr})
	if _, err := llm.EmbeddText("dims", LLMEmbeddingContent{Text: "dimension eight document", Id: "d1"}, llm.WithEmbeddingPrefix(prefix), llm.WithLanguage("en")); err != nil {
		t.Fatalf("EmbeddText() error = %v", err)
	}

	mismatch := &deterministicEmbedClient{dim: 4, ready: true}
	llm.Embedder = mismatch
	_, err := llm.EmbeddText("dims", LLMEmbeddingContent{Text: "dimension four document", Id: "d2"}, llm.WithEmbeddingPrefix(prefix), llm.WithLanguage("en"))
	if err == nil || !strings.Contains(err.Error(), "embedding dimension mismatch") {
		t.Fatalf("write mismatch error = %v", err)
	}
	_, err = llm.CosineSimilarity("context:"+prefix+":dims:en:", "dimension eight document", 3, 0.01)
	if err == nil || !strings.Contains(err.Error(), "embedding dimension mismatch") {
		t.Fatalf("search mismatch error = %v", err)
	}
}

func TestRedisIntegrationPersistentMemoryTTLAndSessions(t *testing.T) {
	addr := redisIntegrationAddr(t)
	llm, _ := newIntegrationContainer(t, 8, RedisClient{Host: addr})
	llm.PersistentMemoryManager.MemoryTTL = 2 * time.Second

	if _, err := llm.PersistentMemoryManager.AddMemory("session-a", MemoryData{Question: "hello", Answer: "world"}); err != nil {
		t.Fatalf("AddMemory session-a: %v", err)
	}
	if _, err := llm.PersistentMemoryManager.AddMemory("session-b", MemoryData{Question: "other", Answer: "session"}); err != nil {
		t.Fatalf("AddMemory session-b: %v", err)
	}
	if _, err := llm.PersistentMemoryManager.AddMemory("session-a", MemoryData{Question: "again", Answer: "second"}); err != nil {
		t.Fatalf("AddMemory session-a second: %v", err)
	}

	_, memA, promptA, _, err := llm.PersistentMemoryManager.GetMemory("session-a", "hello")
	if err != nil {
		t.Fatalf("GetMemory session-a: %v", err)
	}
	if len(memA.Questions) != 2 {
		t.Fatalf("session-a questions = %d", len(memA.Questions))
	}
	if memA.Summary == "" {
		t.Fatal("expected memory summarization after two turns")
	}
	if !strings.Contains(promptA, "hello") && !strings.Contains(promptA, "again") {
		t.Fatalf("session-a prompt = %q", promptA)
	}

	_, memB, _, _, err := llm.PersistentMemoryManager.GetMemory("session-b", "other")
	if err != nil {
		t.Fatalf("GetMemory session-b: %v", err)
	}
	if len(memB.Questions) != 1 || memB.Questions[0].Question != "other" {
		t.Fatalf("session-b memory leaked or missing: %#v", memB)
	}

	ttl, err := llm.RedisClient.redisClient.TTL(context.Background(), "rawMemory:Memory:session-a").Result()
	if err != nil {
		t.Fatalf("TTL: %v", err)
	}
	if ttl <= 0 {
		t.Fatalf("expected positive TTL, got %v", ttl)
	}
}

func TestRedisIntegrationAskLLMDocumentLifecycleAndPassword(t *testing.T) {
	_ = redisIntegrationAddr(t)
	passAddr := os.Getenv("REDIS_TEST_PASSWORD_ADDR")
	if passAddr == "" {
		passAddr = "127.0.0.1:16380"
	}
	password := os.Getenv("REDIS_TEST_PASSWORD")
	if password == "" {
		password = "only-secret"
	}
	passClient := redis.NewClient(&redis.Options{Addr: passAddr, Password: password})
	if err := passClient.Ping(context.Background()).Err(); err != nil {
		_ = passClient.Close()
		t.Skip("password-protected Redis is not available: " + err.Error())
	}
	_ = passClient.Close()

	llm, prefix := newIntegrationContainer(t, 8, RedisClient{Host: passAddr, Password: password})
	embedded, err := llm.EmbeddText("lifecycle", LLMEmbeddingContent{
		Text:    "The archive mentions a bronze compass stored in Porto.",
		Title:   "Archive",
		Sources: "lifecycle",
		Id:      "life-1",
	}, llm.WithEmbeddingPrefix(prefix), llm.WithLanguage("en"))
	if err != nil {
		t.Fatalf("EmbeddText() error = %v", err)
	}

	listed, err := llm.ListEmbeddings("rawDocs:"+prefix, 0, 10)
	if err != nil {
		t.Fatalf("ListEmbeddings() error = %v", err)
	}
	if listed["Total"] == 0 {
		t.Fatal("expected listed embeddings")
	}

	docs, err := llm.SemanticSearch("context:"+prefix+":lifecycle:en:", "bronze compass Porto", 3, 0.01)
	if err != nil {
		t.Fatalf("SemanticSearch() error = %v", err)
	}
	if len(docs) == 0 {
		t.Fatal("expected semantic search hits")
	}
	if _, err := llm.GetRagIndexs(docs, llm.WithEmbeddingPrefix(prefix)); err != nil {
		t.Logf("GetRagIndexs() error = %v", err)
	}

	result, err := llm.AskLLM("Where is the bronze compass?", llm.WithIgnoreSecurityCheck(true), llm.WithEmbeddingPrefix(prefix), llm.WithEmbeddingIndex("lifecycle"), llm.WithLanguage("en"), llm.WithSessionID("rag-session"))
	if err != nil {
		t.Fatalf("AskLLM() error = %v", err)
	}
	choice, choiceErr := firstChoice(result.Response)
	if choiceErr != nil {
		t.Fatalf("empty AskLLM response: %v", choiceErr)
	}
	if choice.Content == "" {
		t.Fatal("expected AskLLM content")
	}

	if err := llm.RemoveEmbedding("lifecycle", llm.WithEmbeddingPrefix(prefix)); err != nil {
		t.Fatalf("RemoveEmbedding() error = %v", err)
	}
	if err := llm.PersistentMemoryManager.DeleteMemory("missing-session"); err == nil {
		t.Log("DeleteMemory on missing session returned nil or redis.Nil depending on stored state")
	}
	_ = embedded
}

func TestRedisIntegrationConcurrentEmbedAndClose(t *testing.T) {
	addr := redisIntegrationAddr(t)
	llm, prefix := newIntegrationContainer(t, 8, RedisClient{Host: addr})

	var wg sync.WaitGroup
	errCh := make(chan error, 4)
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			_, err := llm.EmbeddText(fmt.Sprintf("conc-%d", i), LLMEmbeddingContent{
				Text: fmt.Sprintf("concurrent document %d about redis search", i),
				Id:   fmt.Sprintf("c%d", i),
			}, llm.WithEmbeddingPrefix(prefix), llm.WithLanguage("en"))
			errCh <- err
		}(i)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		if err != nil {
			t.Fatalf("concurrent embed error = %v", err)
		}
	}
	if err := llm.Close(); err != nil {
		t.Fatalf("Close() error = %v", err)
	}
	if err := llm.Close(); err != nil {
		t.Fatalf("second Close() error = %v", err)
	}
}

func TestRedisIntegrationFallbackLanguageSearch(t *testing.T) {
	addr := redisIntegrationAddr(t)
	llm, prefix := newIntegrationContainer(t, 8, RedisClient{Host: addr})
	llm.FallbackLanguage = "en"
	llm.AllowHallucinate = false
	llm.ScoreThreshold = 0.01

	if _, err := llm.EmbeddText("fallback", LLMEmbeddingContent{Text: "The fallback archive stores a silver lantern in Braga.", Id: "fb-1"}, llm.WithEmbeddingPrefix(prefix), llm.WithLanguage("en")); err != nil {
		t.Fatalf("EmbeddText() error = %v", err)
	}

	result, err := llm.AskLLM("Where is the silver lantern?", llm.WithIgnoreSecurityCheck(true), llm.WithEmbeddingPrefix(prefix), llm.WithEmbeddingIndex("fallback"), llm.WithLanguage("pt"))
	if err != nil {
		t.Fatalf("AskLLM() fallback error = %v", err)
	}
	if len(result.RagDocs) == 0 {
		t.Fatal("expected fallback language search to retrieve documents")
	}
}

func TestRedisIntegrationCancelledEmbed(t *testing.T) {
	addr := redisIntegrationAddr(t)
	llm, prefix := newIntegrationContainer(t, 8, RedisClient{Host: addr})
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, _, _, _, err := llm.embedTextWithContext(ctx, prefix, "en", "cancel", "Cancel", "cancelled embedding document", "cancel", LLMEmbeddingContent{Id: "c1"}, true, false, false)
	if err == nil {
		t.Fatal("expected cancelled embedding to fail")
	}
}

func TestRedisIntegrationConcurrentAskLLMLanguageCache(t *testing.T) {
	addr := redisIntegrationAddr(t)
	llm, prefix := newIntegrationContainer(t, 8, RedisClient{Host: addr})
	llm.LLMModelLanguageDetectionCapability = true
	llm.AllowHallucinate = true

	if _, err := llm.EmbeddText("lang", LLMEmbeddingContent{Text: "concurrent language cache document", Id: "lang-1"}, llm.WithEmbeddingPrefix(prefix), llm.WithLanguage("en")); err != nil {
		t.Fatalf("EmbeddText() error = %v", err)
	}

	var wg sync.WaitGroup
	errCh := make(chan error, 8)
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			_, err := llm.AskLLM("hello", llm.WithIgnoreSecurityCheck(true), llm.WithAllowHallucinate(true), llm.WithEmbeddingPrefix(prefix), llm.WithEmbeddingIndex("lang"), llm.WithLanguage("en"), llm.WithSessionID(fmt.Sprintf("lang-session-%d", i)))
			errCh <- err
		}(i)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		if err != nil {
			t.Fatalf("concurrent AskLLM error = %v", err)
		}
	}
}
