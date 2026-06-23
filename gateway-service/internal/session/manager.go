package session

import (
	"context"
	"encoding/json"
	"time"

	"github.com/google/uuid"
	"github.com/redis/go-redis/v9"
)

type Session struct {
	ID         string    `json:"id"`
	Subject    string    `json:"subject"`
	CreatedAt  time.Time `json:"created_at"`
	LastActive time.Time `json:"last_active"`
}

type Manager struct {
	rdb *redis.Client
	ttl time.Duration
}

func NewManager(rdb *redis.Client, ttl time.Duration) *Manager {
	return &Manager{rdb: rdb, ttl: ttl}
}

func (m *Manager) Create(ctx context.Context, subject string) (*Session, error) {
	session := &Session{
		ID:         uuid.New().String(),
		Subject:    subject,
		CreatedAt:  time.Now(),
		LastActive: time.Now(),
	}
	data, err := json.Marshal(session)
	if err != nil {
		return nil, err
	}
	return session, m.rdb.Set(ctx, "session:"+session.ID, data, m.ttl).Err()
}

func (m *Manager) Get(ctx context.Context, sessionID string) (*Session, error) {
	data, err := m.rdb.Get(ctx, "session:"+sessionID).Bytes()
	if err != nil {
		return nil, err
	}
	var session Session
	if err := json.Unmarshal(data, &session); err != nil {
		return nil, err
	}
	m.rdb.Expire(ctx, "session:"+sessionID, m.ttl)
	return &session, nil
}

func (m *Manager) Delete(ctx context.Context, sessionID string) error {
	return m.rdb.Del(ctx, "session:"+sessionID).Err()
}
