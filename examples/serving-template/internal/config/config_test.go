package config_test

import (
	"testing"
	"time"

	"github.com/example/leaves-serving/internal/config"
)

func TestFromEnvValidationAndDefaults(t *testing.T) {
	t.Setenv("LEAVES_MODEL", "/models/m.leaves.json")
	cfg, err := config.FromEnv()
	if err != nil {
		t.Fatalf("FromEnv defaults: %v", err)
	}
	if cfg.MaxBodyBytes != 4<<20 || cfg.ReadHeaderTimeout != 5*time.Second || cfg.IdleTimeout != 60*time.Second {
		t.Fatalf("unexpected defaults: %+v", cfg)
	}

	// Malformed integer and duration env vars must fail explicitly rather than falling back silently.
	t.Setenv("LEAVES_MAX_BATCH", "not-an-int")
	if _, err := config.FromEnv(); err == nil {
		t.Fatal("expected error for malformed LEAVES_MAX_BATCH")
	}
	t.Setenv("LEAVES_MAX_BATCH", "128")

	t.Setenv("LEAVES_MAX_BODY_BYTES", "512")
	if _, err := config.FromEnv(); err == nil {
		t.Fatal("expected error for LEAVES_MAX_BODY_BYTES < 1024")
	}
	t.Setenv("LEAVES_MAX_BODY_BYTES", "65536")

	t.Setenv("LEAVES_READ_HEADER_TIMEOUT", "bad-duration")
	if _, err := config.FromEnv(); err == nil {
		t.Fatal("expected error for malformed LEAVES_READ_HEADER_TIMEOUT")
	}
	t.Setenv("LEAVES_READ_HEADER_TIMEOUT", "2s")

	cfg, err = config.FromEnv()
	if err != nil || cfg.MaxBatch != 128 || cfg.MaxBodyBytes != 65536 || cfg.ReadHeaderTimeout != 2*time.Second {
		t.Fatalf("expected parsed overrides, got %+v err=%v", cfg, err)
	}

	// Unbounded MaxBatch or short AdminToken rejected explicitly.
	t.Setenv("LEAVES_MAX_BATCH", "2000000")
	if _, err := config.FromEnv(); err == nil {
		t.Fatal("expected error for LEAVES_MAX_BATCH > 1000000")
	}
	t.Setenv("LEAVES_MAX_BATCH", "128")

	t.Setenv("LEAVES_ADMIN_TOKEN", "too-short")
	if _, err := config.FromEnv(); err == nil {
		t.Fatal("expected error for short LEAVES_ADMIN_TOKEN")
	}

	t.Setenv("LEAVES_ADMIN_TOKEN", "0123456789abcdef")
	if _, err := config.FromEnv(); err == nil {
		t.Fatal("expected error when LEAVES_ADMIN_TOKEN is set without LEAVES_MODEL_ALLOW_DIR")
	}
	t.Setenv("LEAVES_MODEL_ALLOW_DIR", "/models")
	if _, err := config.FromEnv(); err != nil {
		t.Fatal(err)
	}
}
