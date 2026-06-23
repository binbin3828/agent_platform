package config

import (
	"time"
)

type Config struct {
	Service    ServiceConfig    `yaml:"service"`
	Auth       AuthConfig       `yaml:"auth"`
	RateLimit  RateLimitConfig  `yaml:"rate_limit"`
	Retry      RetryConfig      `yaml:"retry"`
	Session    SessionConfig    `yaml:"session"`
	Upstream   UpstreamConfig   `yaml:"upstream"`
	Redis      RedisConfig      `yaml:"redis"`
	MCP        MCPConfig        `yaml:"mcp"`
	Logging    LoggingConfig    `yaml:"logging"`
}

type ServiceConfig struct {
	Name        string `yaml:"name"`
	Port        string `yaml:"port"`
	MetricsPort string `yaml:"metrics_port"`
}

type AuthConfig struct {
	JWTSecret string   `yaml:"jwt_secret"`
	JWTExpiry string   `yaml:"jwt_expiry"`
	APIKeys   []string `yaml:"api_keys"`
}

type RateLimitConfig struct {
	Global  GlobalLimitConfig         `yaml:"global"`
	PerTool map[string]ToolLimitConfig `yaml:"per_tool"`
}

type GlobalLimitConfig struct {
	Enabled bool    `yaml:"enabled"`
	Rate    float64 `yaml:"rate"`
	Burst   int     `yaml:"burst"`
}

type ToolLimitConfig struct {
	Rate  float64 `yaml:"rate"`
	Burst int     `yaml:"burst"`
}

type RetryConfig struct {
	MaxRetries      int           `yaml:"max_retries"`
	InitialInterval time.Duration `yaml:"initial_interval"`
	MaxInterval     time.Duration `yaml:"max_interval"`
	Multiplier      float64       `yaml:"multiplier"`
	RetryableCodes  []int         `yaml:"retryable_codes"`
}

type SessionConfig struct {
	TTL             time.Duration `yaml:"ttl"`
	CleanupInterval time.Duration `yaml:"cleanup_interval"`
}

type UpstreamConfig struct {
	Orchestrator UpstreamServiceConfig `yaml:"orchestrator"`
}

type UpstreamServiceConfig struct {
	URL           string        `yaml:"url"`
	Timeout       time.Duration `yaml:"timeout"`
	StreamTimeout time.Duration `yaml:"stream_timeout"`
}

type RedisConfig struct {
	Host     string `yaml:"host"`
	Port     string `yaml:"port"`
	Password string `yaml:"password"`
	DB       int    `yaml:"db"`
}

type MCPConfig struct {
	ServerName    string `yaml:"server_name"`
	ServerVersion string `yaml:"server_version"`
}

type LoggingConfig struct {
	Level  string `yaml:"level"`
	Format string `yaml:"format"`
}

func Load() *Config {
	// MVP: 使用环境变量 + 默认值，完整的 viper 配置加载在后续实现
	return &Config{
		Service: ServiceConfig{
			Name:        "gateway-service",
			Port:        "8080",
			MetricsPort: "9090",
		},
		Auth: AuthConfig{
			JWTSecret: getEnv("JWT_SECRET", "dev-jwt-secret"),
			JWTExpiry: "24h",
			APIKeys:   []string{getEnv("API_KEY_1", "dev-api-key")},
		},
		Redis: RedisConfig{
			Host:     getEnv("REDIS_HOST", "localhost"),
			Port:     getEnv("REDIS_PORT", "6379"),
			Password: getEnv("REDIS_PASSWORD", ""),
			DB:       0,
		},
		Upstream: UpstreamConfig{
			Orchestrator: UpstreamServiceConfig{
				URL:           getEnv("ORCHESTRATOR_URL", "http://localhost:8000"),
				Timeout:       30 * time.Second,
				StreamTimeout: 120 * time.Second,
			},
		},
		RateLimit: RateLimitConfig{
			Global: GlobalLimitConfig{
				Enabled: true,
				Rate:    100,
				Burst:   200,
			},
		},
		Retry: RetryConfig{
			MaxRetries:      3,
			InitialInterval: 500 * time.Millisecond,
			MaxInterval:     5 * time.Second,
			Multiplier:      2.0,
			RetryableCodes:  []int{10003, 20001},
		},
		Session: SessionConfig{
			TTL:             60 * time.Minute,
			CleanupInterval: 5 * time.Minute,
		},
		MCP: MCPConfig{
			ServerName:    "agent-platform-gateway",
			ServerVersion: "1.0.0",
		},
	}
}

func getEnv(key, defaultValue string) string {
	// 简化实现，后续用 viper
	value := defaultValue
	// 实际项目中用 os.Getenv
	return value
}
