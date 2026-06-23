package mcp

import (
	"github.com/gin-gonic/gin"
)

type ToolHandlerFunc func(ctx *gin.Context, input map[string]any) (any, error)

type Tool struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	InputSchema map[string]any `json:"inputSchema"`
	Handler     ToolHandlerFunc
	Streamable  bool `json:"streamable"`
}

type Registry struct {
	tools map[string]*Tool
}

func NewRegistry() *Registry {
	return &Registry{
		tools: make(map[string]*Tool),
	}
}

func (r *Registry) Register(tool *Tool) {
	r.tools[tool.Name] = tool
}

func (r *Registry) Get(name string) *Tool {
	return r.tools[name]
}

func (r *Registry) List() []*Tool {
	result := make([]*Tool, 0, len(r.tools))
	for _, t := range r.tools {
		result = append(result, t)
	}
	return result
}

func RegisterTools(registry *Registry) {
	registry.Register(&Tool{
		Name:        "knowledge_search",
		Description: "基于知识库和图谱检索信息，支持多策略改写和混合召回",
		Streamable:  false,
		InputSchema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"query": map[string]any{
					"type":        "string",
					"description": "用户查询内容",
				},
				"top_k": map[string]any{
					"type":        "integer",
					"description": "返回结果数量",
					"default":     5,
				},
				"enable_graph": map[string]any{
					"type":        "boolean",
					"description": "是否启用图谱检索",
					"default":     true,
				},
			},
			"required": []string{"query"},
		},
	})

	registry.Register(&Tool{
		Name:        "knowledge_search_stream",
		Description: "基于知识库和图谱检索信息，流式返回生成结果",
		Streamable:  true,
		InputSchema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"query": map[string]any{
					"type":        "string",
					"description": "用户查询内容",
				},
			},
			"required": []string{"query"},
		},
	})

	registry.Register(&Tool{
		Name:        "health_check",
		Description: "平台健康检查",
		Streamable:  false,
		InputSchema: map[string]any{
			"type":       "object",
			"properties": map[string]any{},
		},
	})
}
