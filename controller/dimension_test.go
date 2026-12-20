package aillm

import "testing"

func TestParseFTInfoDimension(t *testing.T) {
	tests := []struct {
		name string
		info any
		want int
		ok   bool
	}{
		{
			name: "resp2 array",
			info: []any{"index_name", "idx", "attributes", []any{[]any{"identifier", "content_vector", "attribute", "content_vector", "type", "VECTOR", "dim", "8"}}},
			want: 8,
			ok:   true,
		},
		{
			name: "resp3 map",
			info: map[any]any{
				"attributes": []any{
					map[any]any{"attribute": "content_vector", "type": "VECTOR", "dim": int64(16)},
				},
			},
			want: 16,
			ok:   true,
		},
		{
			name: "missing dim",
			info: map[any]any{"index_name": "idx"},
			ok:   false,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, ok := parseFTInfoDimension(tt.info)
			if ok != tt.ok {
				t.Fatalf("ok = %v, want %v", ok, tt.ok)
			}
			if ok && got != tt.want {
				t.Fatalf("dim = %d, want %d", got, tt.want)
			}
		})
	}
}

func TestUseLegacyMaxTokensHonorsExplicitField(t *testing.T) {
	if !useLegacyMaxTokens(LLMConfig{Apiurl: "https://api.openai.com/v1", MaxTokensField: MaxTokensFieldLegacy}) {
		t.Fatal("explicit max_tokens should force the legacy field")
	}
	if useLegacyMaxTokens(LLMConfig{Apiurl: "https://api.deepinfra.com/v1/openai", MaxTokensField: MaxTokensFieldModern}) {
		t.Fatal("explicit max_completion_tokens should disable the legacy field")
	}
	if useLegacyMaxTokens(LLMConfig{}) {
		t.Fatal("empty official OpenAI URL should keep max_completion_tokens")
	}
	if !useLegacyMaxTokens(LLMConfig{Apiurl: "http://127.0.0.1:8080"}) {
		t.Fatal("compatible hosts should default to max_tokens")
	}
}
