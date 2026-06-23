package proxy

import (
	"net/http"
	"time"

	"github.com/gin-gonic/gin"
)

var upstreamClient = &http.Client{
	Timeout: 120 * time.Second,
	Transport: &http.Transport{
		MaxIdleConns:        100,
		MaxIdleConnsPerHost: 20,
		IdleConnTimeout:     90 * time.Second,
	},
}

func NewSSEProxy(upstreamURL string) gin.HandlerFunc {
	return func(c *gin.Context) {
		req, err := http.NewRequestWithContext(c.Request.Context(), "POST", upstreamURL, c.Request.Body)
		if err != nil {
			c.JSON(502, gin.H{"code": 10003, "message": "upstream error"})
			return
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Trace-ID", c.GetString("trace_id"))
		req.Header.Set("X-Session-ID", c.GetString("session_id"))
		req.Header.Set("X-Project-ID", c.GetString("project_id"))

		resp, err := upstreamClient.Do(req)
		if err != nil {
			c.JSON(502, gin.H{"code": 10003, "message": "upstream error"})
			return
		}
		defer resp.Body.Close()

		c.Header("Content-Type", "text/event-stream")
		c.Header("Cache-Control", "no-cache")
		c.Header("Connection", "keep-alive")
		c.Header("X-Accel-Buffering", "no")

		flusher, ok := c.Writer.(http.Flusher)
		if !ok {
			c.JSON(500, gin.H{"code": 50000, "message": "streaming not supported"})
			return
		}

		buf := make([]byte, 4096)
		for {
			n, err := resp.Body.Read(buf)
			if n > 0 {
				c.Writer.Write(buf[:n])
				flusher.Flush()
			}
			if err != nil {
				break
			}
		}
	}
}
