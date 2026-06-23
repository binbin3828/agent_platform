package proxy

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"time"

	"github.com/gin-gonic/gin"
)

type RESTProxy struct {
	orchestratorURL string
	client          *http.Client
}

func NewRESTProxy(orchestratorURL string) *RESTProxy {
	return &RESTProxy{
		orchestratorURL: orchestratorURL,
		client: &http.Client{
			Timeout: 30 * time.Second,
		},
	}
}

type OrchestrateRequest struct {
	Query       string `json:"query"`
	SessionID   string `json:"session_id"`
	TopK        int    `json:"top_k"`
	EnableGraph bool   `json:"enable_graph"`
	ProjectID   string `json:"project_id"`
	TemplateName string `json:"template_name"`
}

type OrchestrateResponse struct {
	Code    int         `json:"code"`
	Message string      `json:"message"`
	Data    OrchestrateData `json:"data"`
}

type OrchestrateData struct {
	Answer     string  `json:"answer"`
	Sources    []Source `json:"sources"`
	Confidence float64 `json:"confidence"`
	TraceID    string  `json:"trace_id"`
	SessionID  string  `json:"session_id"`
}

type Source struct {
	DocID   string  `json:"doc_id"`
	Source  string  `json:"source"`
	Score   float64 `json:"score"`
}

func (p *RESTProxy) ForwardOrchestrate(c *gin.Context, query string, sessionID string, topK int, enableGraph bool, projectID string, templateName string) (*OrchestrateResponse, error) {
	req := OrchestrateRequest{
		Query:       query,
		SessionID:   sessionID,
		TopK:        topK,
		EnableGraph: enableGraph,
		ProjectID:   projectID,
		TemplateName: templateName,
	}

	body, err := json.Marshal(req)
	if err != nil {
		return nil, err
	}

	httpReq, err := http.NewRequestWithContext(c.Request.Context(), "POST",
		p.orchestratorURL+"/api/v1/orchestrate", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("X-Trace-ID", c.GetString("trace_id"))
	httpReq.Header.Set("X-Session-ID", sessionID)

	resp, err := p.client.Do(httpReq)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	respBody, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}

	var orchResp OrchestrateResponse
	if err := json.Unmarshal(respBody, &orchResp); err != nil {
		return nil, err
	}

	return &orchResp, nil
}
