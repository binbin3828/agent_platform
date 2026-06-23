package main

import (
	"context"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/redis/go-redis/v9"

	"github.com/binbin3828/agent-platform/gateway-service/internal/config"
	"github.com/binbin3828/agent-platform/gateway-service/internal/handler"
	"github.com/binbin3828/agent-platform/gateway-service/internal/mcp"
	"github.com/binbin3828/agent-platform/gateway-service/internal/middleware"
	"github.com/binbin3828/agent-platform/gateway-service/internal/proxy"
	"github.com/binbin3828/agent-platform/gateway-service/internal/session"
)

func main() {
	cfg := config.Load()

	// Redis
	rdb := redis.NewClient(&redis.Options{
		Addr:     cfg.Redis.Host + ":" + cfg.Redis.Port,
		Password: cfg.Redis.Password,
		DB:       cfg.Redis.DB,
	})
	if err := rdb.Ping(context.Background()).Err(); err != nil {
		panic("Redis connection failed: " + err.Error())
	}

	// MCP Registry
	registry := mcp.NewRegistry()
	mcp.RegisterTools(registry)

	// Session Manager
	sessionMgr := session.NewManager(rdb, cfg.Session.TTL)

	// Proxy
	restProxy := proxy.NewRESTProxy(cfg.Upstream.Orchestrator.URL)
	sseProxyHandler := proxy.NewSSEProxy(cfg.Upstream.Orchestrator.URL + "/stream")

	// Handlers
	mcpHandler := handler.NewMCPHandler(registry, restProxy, sseProxyHandler, sessionMgr, cfg)

	// Gin router
	r := gin.New()
	r.Use(middleware.Logging())
	r.Use(middleware.Recovery())
	r.Use(middleware.TraceID())

	// MCP endpoints
	mcpGroup := r.Group("/mcp/v1")
	mcpGroup.Use(middleware.JWTAuth(cfg.Auth.JWTSecret))
	{
		mcpGroup.GET("/tools", mcpHandler.ListTools)
		mcpGroup.POST("/tools/call", mcpHandler.CallTool)
		mcpGroup.POST("/tools/call/stream", mcpHandler.CallToolStream)
	}

	// Health
	r.GET("/health", handler.Health())
	r.GET("/ready", handler.Ready(rdb, cfg.Upstream.Orchestrator.URL))

	// Graceful shutdown
	srv := &http.Server{
		Addr:    ":" + cfg.Service.Port,
		Handler: r,
	}

	go func() {
		if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			panic("listen: " + err.Error())
		}
	}()

	quit := make(chan os.Signal, 1)
	signal.Notify(quit, syscall.SIGINT, syscall.SIGTERM)
	<-quit

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	if err := srv.Shutdown(ctx); err != nil {
		panic("Server shutdown error: " + err.Error())
	}
	rdb.Close()
}
