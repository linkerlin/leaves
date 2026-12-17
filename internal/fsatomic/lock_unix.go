//go:build unix

package fsatomic

import (
	"fmt"
	"os"
	"path/filepath"
	"syscall"
)

// WithFileLock executes fn while holding both an in-process mutex and an exclusive POSIX flock.
func WithFileLock(lockPath string, fn func() error) error {
	if lockPath == "" {
		return fmt.Errorf("fsatomic: empty lock path")
	}
	if fn == nil {
		return nil
	}
	dir := filepath.Dir(lockPath)
	if dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return fmt.Errorf("fsatomic: mkdir lock dir %s: %w", dir, err)
		}
	}

	release := acquireProcLock(lockMapKey(lockPath, false))
	defer release()

	f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return fmt.Errorf("fsatomic: open lock %s: %w", lockPath, err)
	}
	defer f.Close()

	fd := int(f.Fd())
	for {
		err = syscall.Flock(fd, syscall.LOCK_EX)
		if err == syscall.EINTR {
			continue
		}
		if err != nil {
			return fmt.Errorf("fsatomic: flock %s: %w", lockPath, err)
		}
		break
	}
	defer func() {
		_ = syscall.Flock(fd, syscall.LOCK_UN)
	}()

	return fn()
}
