package fsatomic

import (
	"path/filepath"
	"strings"
	"sync"
)

type procLockEntry struct {
	mu   sync.Mutex
	refs int
}

var (
	inProcLocksMu sync.Mutex
	inProcLocks   = make(map[string]*procLockEntry)
)

func lockMapKey(lockPath string, caseInsensitive bool) string {
	clean := filepath.Clean(lockPath)
	if abs, err := filepath.Abs(clean); err == nil {
		clean = abs
	}
	if caseInsensitive {
		return strings.ToLower(clean)
	}
	return clean
}

func acquireProcLock(key string) func() {
	inProcLocksMu.Lock()
	entry, ok := inProcLocks[key]
	if !ok {
		entry = &procLockEntry{}
		inProcLocks[key] = entry
	}
	entry.refs++
	inProcLocksMu.Unlock()

	entry.mu.Lock()
	return func() {
		entry.mu.Unlock()
		inProcLocksMu.Lock()
		entry.refs--
		if entry.refs <= 0 {
			delete(inProcLocks, key)
		}
		inProcLocksMu.Unlock()
	}
}
