package config

import (
	"fmt"
	"os"
	"strconv"
	"strings"
	"time"
)

const maxAllowedBatch = 1_000_000

// Config holds serving configuration loaded from environment variables.
type Config struct {
	// Addr listen address (default :8080)
	Addr string
	// ModelPath path to model file (leaves.json / XGB JSON / ...)
	ModelPath string
	// MaxBatch maximum rows per /predict request
	MaxBatch int
	// MaxBodyBytes maximum HTTP request body size in bytes (default 4 MiB)
	MaxBodyBytes int64
	// AdminToken Bearer token protecting /admin/reload (empty disables reload)
	AdminToken string
	// ModelAllowDir directory that /admin/reload may load from.
	// Required when AdminToken is set. An empty value does not mean "allow any path".
	ModelAllowDir string
	// ReadHeaderTimeout / ReadTimeout / WriteTimeout / IdleTimeout HTTP timeouts
	ReadHeaderTimeout time.Duration
	ReadTimeout       time.Duration
	WriteTimeout      time.Duration
	IdleTimeout       time.Duration
	// ShutdownGrace graceful shutdown wait timeout
	ShutdownGrace time.Duration
}

// FromEnv loads and strictly validates environment configuration.
func FromEnv() (Config, error) {
	maxBatch, err := envInt("LEAVES_MAX_BATCH", 4096)
	if err != nil {
		return Config{}, err
	}
	maxBodyBytes, err := envInt64("LEAVES_MAX_BODY_BYTES", 4<<20)
	if err != nil {
		return Config{}, err
	}
	readHeaderTimeout, err := envDuration("LEAVES_READ_HEADER_TIMEOUT", 5*time.Second)
	if err != nil {
		return Config{}, err
	}
	readTimeout, err := envDuration("LEAVES_READ_TIMEOUT", 10*time.Second)
	if err != nil {
		return Config{}, err
	}
	writeTimeout, err := envDuration("LEAVES_WRITE_TIMEOUT", 30*time.Second)
	if err != nil {
		return Config{}, err
	}
	idleTimeout, err := envDuration("LEAVES_IDLE_TIMEOUT", 60*time.Second)
	if err != nil {
		return Config{}, err
	}
	shutdownGrace, err := envDuration("LEAVES_SHUTDOWN_GRACE", 10*time.Second)
	if err != nil {
		return Config{}, err
	}

	cfg := Config{
		Addr:              envOr("LEAVES_HTTP_ADDR", ":8080"),
		ModelPath:         strings.TrimSpace(envOr("LEAVES_MODEL", "")),
		MaxBatch:          maxBatch,
		MaxBodyBytes:      maxBodyBytes,
		AdminToken:        strings.TrimSpace(os.Getenv("LEAVES_ADMIN_TOKEN")),
		ModelAllowDir:     strings.TrimSpace(os.Getenv("LEAVES_MODEL_ALLOW_DIR")),
		ReadHeaderTimeout: readHeaderTimeout,
		ReadTimeout:       readTimeout,
		WriteTimeout:      writeTimeout,
		IdleTimeout:       idleTimeout,
		ShutdownGrace:     shutdownGrace,
	}
	if cfg.ModelPath == "" {
		return cfg, fmt.Errorf("LEAVES_MODEL is required (path to leaves.json / XGB JSON / ...)")
	}
	if cfg.MaxBatch < 1 || cfg.MaxBatch > maxAllowedBatch {
		return cfg, fmt.Errorf("LEAVES_MAX_BATCH must be in [1, %d]", maxAllowedBatch)
	}
	if cfg.MaxBodyBytes < 1024 {
		return cfg, fmt.Errorf("LEAVES_MAX_BODY_BYTES must be >= 1024")
	}
	if cfg.AdminToken != "" && len(cfg.AdminToken) < 16 {
		return cfg, fmt.Errorf("LEAVES_ADMIN_TOKEN must be at least 16 characters when configured")
	}
	if cfg.AdminToken != "" && cfg.ModelAllowDir == "" {
		return cfg, fmt.Errorf("LEAVES_MODEL_ALLOW_DIR is required when LEAVES_ADMIN_TOKEN is set")
	}
	return cfg, nil
}

func envOr(k, def string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return def
}

func envInt(k string, def int) (int, error) {
	v := os.Getenv(k)
	if v == "" {
		return def, nil
	}
	n, err := strconv.Atoi(v)
	if err != nil {
		return 0, fmt.Errorf("invalid %s=%q: %w", k, v, err)
	}
	return n, nil
}

func envInt64(k string, def int64) (int64, error) {
	v := os.Getenv(k)
	if v == "" {
		return def, nil
	}
	n, err := strconv.ParseInt(v, 10, 64)
	if err != nil {
		return 0, fmt.Errorf("invalid %s=%q: %w", k, v, err)
	}
	return n, nil
}

func envDuration(k string, def time.Duration) (time.Duration, error) {
	v := os.Getenv(k)
	if v == "" {
		return def, nil
	}
	d, err := time.ParseDuration(v)
	if err != nil {
		return 0, fmt.Errorf("invalid %s=%q: %w", k, v, err)
	}
	if d <= 0 {
		return 0, fmt.Errorf("invalid %s=%q: must be > 0", k, v)
	}
	return d, nil
}
