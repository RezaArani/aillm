package aillm

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/redis/go-redis/v9"
	"github.com/tmc/langchaingo/llms"
)

func TestCloseIsIdempotentAndSafeWhenPartial(t *testing.T) {
	var llm *LLMContainer
	if err := llm.Close(); err != nil {
		t.Fatalf("nil Close() error = %v", err)
	}

	partial := LLMContainer{}
	if err := partial.Close(); err != nil {
		t.Fatalf("partial Close() error = %v", err)
	}
	if err := partial.Close(); err != nil {
		t.Fatalf("second Close() error = %v", err)
	}
}

func TestCloseDoesNotAffectUnrelatedContainer(t *testing.T) {
	first := LLMContainer{RedisClient: RedisClient{redisClient: redis.NewClient(&redis.Options{Addr: "127.0.0.1:1"})}}
	secondClient := redis.NewClient(&redis.Options{Addr: "127.0.0.1:1"})
	second := LLMContainer{RedisClient: RedisClient{redisClient: secondClient}}
	defer second.Close()

	if err := first.Close(); err != nil {
		t.Fatalf("first Close() error = %v", err)
	}
	if second.RedisClient.redisClient == nil {
		t.Fatal("closing one container cleared another container redis client")
	}
}

func TestAskLLMAfterCloseReturnsError(t *testing.T) {
	client := &mockLLMClient{responses: []*llms.ContentResponse{textResponse("ok")}}
	llm := newAskLLMContainer(client)
	if err := llm.Close(); err != nil {
		t.Fatalf("Close() error = %v", err)
	}
	_, err := llm.AskLLM("hello", llm.WithExactPrompt("hello"))
	if !errors.Is(err, errContainerClosed) {
		t.Fatalf("error = %v, want closed container", err)
	}
}

func TestAskLLMWithContextHonorsCancellation(t *testing.T) {
	started := make(chan struct{})
	client := &mockLLMClient{
		responses: []*llms.ContentResponse{textResponse("late")},
	}
	clientWrap := &blockingLLMClient{inner: client, started: started}
	llm := newAskLLMContainer(clientWrap)

	ctx, cancel := context.WithCancel(context.Background())
	errCh := make(chan error, 1)
	go func() {
		_, err := llm.AskLLMWithContext(ctx, "hello", llm.WithExactPrompt("hello"))
		errCh <- err
	}()

	select {
	case <-started:
	case <-time.After(2 * time.Second):
		t.Fatal("AskLLMWithContext did not start")
	}
	cancel()

	select {
	case err := <-errCh:
		if err == nil {
			t.Fatal("expected cancellation error")
		}
	case <-time.After(2 * time.Second):
		t.Fatal("cancelled AskLLMWithContext did not return")
	}
}

func TestAskLLMWithContextAlreadyCanceled(t *testing.T) {
	client := &mockLLMClient{responses: []*llms.ContentResponse{textResponse("ok")}}
	llm := newAskLLMContainer(client)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := llm.AskLLMWithContext(ctx, "hello", llm.WithExactPrompt("hello"))
	if err == nil {
		t.Fatal("expected canceled context error")
	}
}

func TestInitReopensClosedContainer(t *testing.T) {
	llm := LLMContainer{SearchAlgorithm: NoSearch}
	if err := llm.Init(); err != nil {
		t.Fatalf("Init() error = %v", err)
	}
	if err := llm.Close(); err != nil {
		t.Fatalf("Close() error = %v", err)
	}
	if err := llm.Init(); err != nil {
		t.Fatalf("re-Init() error = %v", err)
	}
	defer llm.Close()
	client := &mockLLMClient{responses: []*llms.ContentResponse{textResponse("ok")}}
	llm.LLMClient = client
	if _, err := llm.AskLLM("hello", llm.WithExactPrompt("hello")); err != nil {
		t.Fatalf("AskLLM() after re-Init error = %v", err)
	}
}

func TestAskLLMWithContextDeadline(t *testing.T) {
	client := &blockingLLMClient{inner: &mockLLMClient{responses: []*llms.ContentResponse{textResponse("late")}}, started: make(chan struct{})}
	llm := newAskLLMContainer(client)
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	_, err := llm.AskLLMWithContext(ctx, "hello", llm.WithExactPrompt("hello"))
	if err == nil {
		t.Fatal("expected deadline error")
	}
}

func TestCloseAfterAskLLM(t *testing.T) {
	client := &mockLLMClient{responses: []*llms.ContentResponse{textResponse("ok")}}
	llm := newAskLLMContainer(client)
	if _, err := llm.AskLLM("hello", llm.WithExactPrompt("hello")); err != nil {
		t.Fatalf("AskLLM() error = %v", err)
	}
	if err := llm.Close(); err != nil {
		t.Fatalf("Close() error = %v", err)
	}
}

func TestCloseOnCopiedContainerClosesSharedRedisClient(t *testing.T) {
	original := LLMContainer{RedisClient: RedisClient{redisClient: redis.NewClient(&redis.Options{Addr: "127.0.0.1:1"})}}
	copied := original
	if err := copied.Close(); err != nil {
		t.Fatalf("copied Close() error = %v", err)
	}
	if original.RedisClient.redisClient == nil {
		t.Fatal("copy should share the redis client pointer with the original")
	}
	if err := original.RedisClient.redisClient.Ping(context.Background()).Err(); err == nil {
		t.Fatal("closing a copied container currently closes the shared Redis client")
	}
	if original.isClosed() {
		t.Fatal("closing a copy does not mark the original container closed")
	}
}

type blockingLLMClient struct {
	inner   *mockLLMClient
	started chan struct{}
	once    sync.Once
}

func (b *blockingLLMClient) NewLLMClient() (llms.Model, error) { return b, nil }
func (b *blockingLLMClient) GetConfig() LLMConfig              { return LLMConfig{} }
func (b *blockingLLMClient) Call(ctx context.Context, prompt string, options ...llms.CallOption) (string, error) {
	resp, err := b.GenerateContent(ctx, []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, prompt)}, options...)
	if err != nil {
		return "", err
	}
	choice, choiceErr := firstChoice(resp)
	if choiceErr != nil {
		return "", choiceErr
	}
	return choice.Content, nil
}
func (b *blockingLLMClient) GenerateContent(ctx context.Context, messages []llms.MessageContent, options ...llms.CallOption) (*llms.ContentResponse, error) {
	b.once.Do(func() { close(b.started) })
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-time.After(2 * time.Second):
		return b.inner.GenerateContent(ctx, messages, options...)
	}
}
