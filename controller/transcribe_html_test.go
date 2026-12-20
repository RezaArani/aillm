package aillm

import (
	"strings"
	"testing"
)

func TestExtractHTMLContent(t *testing.T) {
	ts := Transcriber{}
	got := ts.extractHTMLContent([]byte(`<html><head><title>SemMapas</title></head><body><h1>Welcome</h1><p>Launched in Portugal.</p></body></html>`))
	if !strings.Contains(got, "SemMapas") {
		t.Fatalf("missing title in %q", got)
	}
	if !strings.Contains(got, "Welcome") {
		t.Fatalf("missing heading in %q", got)
	}
	if !strings.Contains(got, "Launched in Portugal.") {
		t.Fatalf("missing paragraph in %q", got)
	}
}
