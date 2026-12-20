package aillm

import "sync"

type sessionLanguageStore struct {
	mu     sync.Mutex
	values map[string]string
}

func (llm *LLMContainer) ensureLanguageStore() {
	if llm == nil || llm.userLanguage != nil {
		return
	}
	llm.userLanguage = &sessionLanguageStore{values: make(map[string]string)}
}

func (llm *LLMContainer) cachedSessionLanguage(sessionID string) (string, bool) {
	if llm == nil {
		return "", false
	}
	llm.ensureLanguageStore()
	llm.userLanguage.mu.Lock()
	defer llm.userLanguage.mu.Unlock()
	language, exists := llm.userLanguage.values[sessionID]
	return language, exists
}

func (llm *LLMContainer) storeSessionLanguage(sessionID, language string) {
	if llm == nil || sessionID == "" {
		return
	}
	llm.ensureLanguageStore()
	llm.userLanguage.mu.Lock()
	defer llm.userLanguage.mu.Unlock()
	llm.userLanguage.values[sessionID] = language
}
