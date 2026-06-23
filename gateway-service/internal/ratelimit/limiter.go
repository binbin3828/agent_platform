package ratelimit

import (
	"sync"

	"golang.org/x/time/rate"
)

type Limiter struct {
	globalLimiter *rate.Limiter
	toolLimiters  map[string]*rate.Limiter
	mu            sync.RWMutex
}

func NewLimiter(globalRate float64, globalBurst int, toolLimits map[string][2]float64) *Limiter {
	l := &Limiter{
		globalLimiter: rate.NewLimiter(rate.Limit(globalRate), globalBurst),
		toolLimiters:  make(map[string]*rate.Limiter),
	}
	for tool, limits := range toolLimits {
		l.toolLimiters[tool] = rate.NewLimiter(rate.Limit(limits[0]), int(limits[1]))
	}
	return l
}

func (l *Limiter) Allow(tool string) bool {
	if !l.globalLimiter.Allow() {
		return false
	}
	l.mu.RLock()
	tl, ok := l.toolLimiters[tool]
	l.mu.RUnlock()
	if ok && !tl.Allow() {
		return false
	}
	return true
}
