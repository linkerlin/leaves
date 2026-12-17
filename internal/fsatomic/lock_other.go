//go:build !windows && !unix

package fsatomic

import "fmt"

// WithFileLock serializes fn within the current process on platforms without OS file locking (e.g. js/wasm).
func WithFileLock(lockPath string, fn func() error) error {
	if lockPath == "" {
		return fmt.Errorf("fsatomic: empty lock path")
	}
	if fn == nil {
		return nil
	}
	release := acquireProcLock(lockMapKey(lockPath, false))
	defer release()
	return fn()
}
