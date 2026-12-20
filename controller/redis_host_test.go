package aillm

import "testing"

func TestGetRedisHostConnectionFormats(t *testing.T) {
	tests := []struct {
		name     string
		client   RedisClient
		wantHost string
	}{
		{
			name: "no auth",
			client: RedisClient{
				Host: "localhost:6379",
			},
			wantHost: "redis://localhost:6379",
		},
		{
			name: "password only",
			client: RedisClient{
				Host:     "localhost:6379",
				Password: "secret",
			},
			wantHost: "redis://:secret@localhost:6379",
		},
		{
			name: "username and password",
			client: RedisClient{
				Host:     "localhost:6379",
				Username: "acluser",
				Password: "secret",
			},
			wantHost: "redis://acluser:secret@localhost:6379",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			llm := LLMContainer{RedisClient: tt.client}
			got, err := llm.getRedisHost()
			if err != nil {
				t.Fatalf("getRedisHost() error = %v", err)
			}
			if got != tt.wantHost {
				t.Fatalf("getRedisHost() = %q, want %q", got, tt.wantHost)
			}
		})
	}
}
