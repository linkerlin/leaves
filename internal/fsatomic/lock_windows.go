//go:build windows

package fsatomic

import (
	"fmt"
	"os"
	"path/filepath"

	"golang.org/x/sys/windows"
)

// WithFileLock executes fn while holding both an in-process mutex and a Windows LockFileEx exclusive lock.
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

	release := acquireProcLock(lockMapKey(lockPath, true))
	defer release()

	f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return fmt.Errorf("fsatomic: open lock %s: %w", lockPath, err)
	}
	defer f.Close()

	h := windows.Handle(f.Fd())
	var ol windows.Overlapped
	if err := windows.LockFileEx(h, windows.LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &ol); err != nil {
		return fmt.Errorf("fsatomic: LockFileEx %s: %w", lockPath, err)
	}
	defer func() {
		var uol windows.Overlapped
		_ = windows.UnlockFileEx(h, 0, 1, 0, &uol)
	}()

	return fn()
}
