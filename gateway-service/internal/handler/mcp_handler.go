package handler

import (
	"net/http"

	"github.com/gin-gonic/gin"
	"github.com/redis/go-redis/v9"

	"github.com/binbin3828/agent-platform/gateway-service/internal/config"
	"github.com/binbin3828/agent-platform/gateway-service/internal/mcp"
	"github.com/binbin3828/agent-platform/gateway-service/internal/proxy"
	"github.com/binbin3828/agent-platform/gateway-service/internal/session"
)

type MCPHandler struct {
	registry    *mcp.Registry
	restProxy   *proxy.RESTProxy
	sseProxy    *proxy.SSEProxy
	sessionMgr  *session.Manager
	cfg         *config.Config
}

func NewMCPHandler(registry *mcp.Registry, restProxy *proxy.RESTProxy, sseProxy *proxy.SSEProxy, sessionMgr *session.Manager, cfg *config.Config) *MCPHandler {
	return &MCPHandler{
		registry:   registry,
		restProxy:  restProxy,
		sessionMgr: sessionMgr,
		cfg:        cfg,
	}
}

func (h *MCPHandler) ListTools(c *gin.Context) {
	tools := h.registry.List()
	result := make([]gin.H, 0, len(tools))
	for _, t := range tools {
		result = append(result, gin.H{
			"name":        t.Name,
			"description": t.Description,
			"inputSchema": t.InputSchema,
			"streamable":  t.Streamable,
		})
	}
	c.JSON(http.StatusOK, gin.H{"tools": result})
}

func (h *MCPHandler) CallTool(c *gin.Context) {
	var req struct {
		Tool  string         `json:"tool"`
		Input map[string]any `json:"input"`
	}
	if err := c.ShouldBindJSON(&req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"code": 10008, "message": "invalid request"})
		return
	}

	tool := h.registry.Get(req.Tool)
	if tool == nil {
		c.JSON(http.StatusNotFound, gin.H{"code": 10008, "message": "tool not found: " + req.Tool})
		return
	}

	query, _ := req.Input["query"].(string)
	topK := 5
	if v, ok := req.Input["top_k"].(float64); ok {
		topK = int(v)
	}
	enableGraph := true
	if v, ok := req.Input["enable_graph"].(bool); ok {
		enableGraph = v
	}

	projectID := c.GetString("project_id")
	if projectID == "" {
		projectID = "default"
	}
	templateName := c.GetString("template_name")
	if templateName == "" {
		templateName = "it_ops"
	}

	sessionID := c.GetString("session_id")
	if sessionID == "" {
		sess, _ := h.sessionMgr.Create(c.Request.Context(), projectID)
		if sess != nil {
			sessionID = sess.ID
		}
	}

	result, err := h.restProxy.ForwardOrchestrate(c, query, sessionID, topK, enableGraph, projectID, templateName)
	if err != nil {
		c.JSON(http.StatusBadGateway, gin.H{
			"code":    10006,
			"message": "upstream error: " + err.Error(),
		})
		return
	}

	c.JSON(http.StatusOK, gin.H{
		"tool": req.Tool,
		"output": gin.H{
			"answer":     result.Data.Answer,
			"sources":    result.Data.Sources,
			"confidence": result.Data.Confidence,
			"trace_id":   result.Data.TraceID,
		},
	})
}

func (h *MCPHandler) CallToolStream(c *gin.Context) {
	// MVP: 非流式转流式，后续实现真正的 SSE 透传
	h.CallTool(c)
}

func Health() gin.HandlerFunc {
	return func(c *gin.Context) {
		c.JSON(http.StatusOK, gin.H{
			"status":  "healthy",
			"service": "gateway-service",
		})
	}
}

func Ready(rdb *redis.Client, orchestratorURL string) gin.HandlerFunc {
	return func(c *gin.Context) {
		if err := rdb.Ping(c.Request.Context()).Err(); err != nil {
			c.JSON(http.StatusServiceUnavailable, gin.H{"status": "unhealthy", "redis": "down"})
			return
		}
		resp, err := http.Get(orchestratorURL + "/health")
		if err != nil || resp.StatusCode != http.StatusOK {
			c.JSON(http.StatusServiceUnavailable, gin.H{"status": "unhealthy", "orchestrator": "down"})
			return
		}
		c.JSON(http.StatusOK, gin.H{"status": "ready"})
	}
}
