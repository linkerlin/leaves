// leaves HTTP serving 模板（LIB-30）。
//
// 设计目标：可整目录复制为独立仓库；本仓 examples/http 仍为最小 embed demo。
// leaves 库本身不做官方 serving 框架。
//
//	LEAVES_MODEL=../../testdata/xgboost_smoke.json go run .
package main

import (
	"context"
	"log"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/example/leaves-serving/internal/config"
	"github.com/example/leaves-serving/internal/handler"
	"github.com/example/leaves-serving/internal/modelhost"
)

// Version / Commit / BuildDate may be populated at link time via -ldflags.
var (
	Version   = "dev"
	Commit    = "unknown"
	BuildDate = "unknown"
)

func main() {
	cfg, err := config.FromEnv()
	if err != nil {
		log.Fatalf("config: %v", err)
	}

	host, err := modelhost.Load(cfg.ModelPath)
	if err != nil {
		log.Fatalf("model: %v", err)
	}
	defer host.Close()

	api := &handler.API{
		Host:          host,
		MaxBatch:      cfg.MaxBatch,
		MaxBodyBytes:  cfg.MaxBodyBytes,
		AdminToken:    cfg.AdminToken,
		ModelAllowDir: cfg.ModelAllowDir,
		StartedAt:     time.Now(),
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/health", api.Health)
	mux.HandleFunc("/ready", api.Ready)
	mux.HandleFunc("/meta", api.Meta)
	mux.HandleFunc("/metrics", api.Metrics)
	mux.HandleFunc("/predict", api.Predict)
	mux.HandleFunc("/admin/reload", api.Reload)

	srv := &http.Server{
		Addr:              cfg.Addr,
		Handler:           mux,
		ReadHeaderTimeout: cfg.ReadHeaderTimeout,
		ReadTimeout:       cfg.ReadTimeout,
		WriteTimeout:      cfg.WriteTimeout,
		IdleTimeout:       cfg.IdleTimeout,
	}

	go func() {
		log.Printf("leaves-serving version=%s commit=%s built=%s addr=%s model=%s max_batch=%d max_body=%d reload_enabled=%v",
			Version, Commit, BuildDate, cfg.Addr, cfg.ModelPath, cfg.MaxBatch, cfg.MaxBodyBytes, cfg.AdminToken != "")
		if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Fatalf("listen: %v", err)
		}
	}()

	stop := make(chan os.Signal, 1)
	signal.Notify(stop, syscall.SIGINT, syscall.SIGTERM)
	<-stop
	api.Draining.Store(true)
	log.Printf("draining traffic and shutting down (grace=%s)...", cfg.ShutdownGrace)
	ctx, cancel := context.WithTimeout(context.Background(), cfg.ShutdownGrace)
	defer cancel()
	if err := srv.Shutdown(ctx); err != nil {
		log.Printf("graceful shutdown timed out (%v); forcing connection close", err)
		_ = srv.Close()
	}
}
