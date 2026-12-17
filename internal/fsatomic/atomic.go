// Package fsatomic provides crash-safe atomic file replacement, staged directory
// deployment, locked append-only line writing, and safe shell argument quoting.
package fsatomic

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"time"
)

// WriteFileAtomic writes data to a unique temporary file in the same directory
// as path, fsyncs it, and atomically replaces path via rename.
// On failure, no partial target is left behind and temporary files are removed.
func WriteFileAtomic(path string, data []byte, perm fs.FileMode) error {
	if path == "" {
		return fmt.Errorf("fsatomic: empty target path")
	}
	if perm == 0 {
		perm = 0o644
	}
	dir := filepath.Dir(path)
	if dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return fmt.Errorf("fsatomic: mkdir %s: %w", dir, err)
		}
	}

	tmp, err := os.CreateTemp(dir, ".tmp-*")
	if err != nil {
		return fmt.Errorf("fsatomic: create temp in %s: %w", dir, err)
	}
	tmpName := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = tmp.Close()
			_ = os.Remove(tmpName)
		}
	}()

	if err := writeFull(tmp, data); err != nil {
		return fmt.Errorf("fsatomic: write temp %s: %w", tmpName, err)
	}
	if err := tmp.Chmod(perm); err != nil && runtime.GOOS != "windows" {
		return fmt.Errorf("fsatomic: chmod %s: %w", tmpName, err)
	}
	if err := tmp.Sync(); err != nil {
		return fmt.Errorf("fsatomic: sync %s: %w", tmpName, err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("fsatomic: close %s: %w", tmpName, err)
	}
	if err := renameWithRetry(tmpName, path); err != nil {
		return fmt.Errorf("fsatomic: rename %s -> %s: %w", tmpName, path, err)
	}
	cleanup = false
	if err := syncDir(dir); err != nil {
		return fmt.Errorf("fsatomic: sync dir %s: %w", dir, err)
	}
	return nil
}

// WriteJSONAtomic marshals v as indented JSON with a trailing newline and writes it atomically.
func WriteJSONAtomic(path string, v any, perm fs.FileMode) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return fmt.Errorf("fsatomic: marshal json for %s: %w", path, err)
	}
	b = append(b, '\n')
	return WriteFileAtomic(path, b, perm)
}

// AppendLineLocked appends a single line (without internal CR/LF) to path under an
// inter-process exclusive file lock and in-process mutex, followed by fsync.
func AppendLineLocked(path string, line []byte, perm fs.FileMode) error {
	return AppendLinesLocked(path, [][]byte{line}, perm)
}

// AppendLinesLocked appends zero or more lines under a single file lock.
// The lines are durable only after Sync returns. A failed write or sync truncates
// back to the previous size and fsyncs that truncation.
func AppendLinesLocked(path string, lines [][]byte, perm fs.FileMode) error {
	payload, err := encodeAppendPayload(path, lines)
	if err != nil || payload == nil {
		return err
	}
	return WithFileLock(path+".lock", func() error {
		return appendPayloadUnlocked(path, payload, perm)
	})
}

// AppendLinesUnlocked is AppendLinesLocked without taking the file lock.
// The caller must already hold path+".lock".
func AppendLinesUnlocked(path string, lines [][]byte, perm fs.FileMode) error {
	_, err := AppendLinesUnlockedN(path, lines, perm)
	return err
}

// AppendLinesUnlockedN appends lines without taking path+".lock" and returns the
// exact synced byte payload length written to disk.
func AppendLinesUnlockedN(path string, lines [][]byte, perm fs.FileMode) (int64, error) {
	payload, err := encodeAppendPayload(path, lines)
	if err != nil || payload == nil {
		return 0, err
	}
	if err := appendPayloadUnlocked(path, payload, perm); err != nil {
		return 0, err
	}
	return int64(len(payload)), nil
}

func encodeAppendPayload(path string, lines [][]byte) ([]byte, error) {
	if path == "" {
		return nil, fmt.Errorf("fsatomic: empty append path")
	}
	if len(lines) == 0 {
		return nil, nil
	}
	var buf bytes.Buffer
	for i, line := range lines {
		trimmed := bytes.TrimRight(line, "\r\n")
		if bytes.ContainsAny(trimmed, "\r\n") {
			return nil, fmt.Errorf("fsatomic: line %d for %s contains embedded newline", i, path)
		}
		buf.Write(trimmed)
		buf.WriteByte('\n')
	}
	return buf.Bytes(), nil
}

func appendPayloadUnlocked(path string, payload []byte, perm fs.FileMode) error {
	if perm == 0 {
		perm = 0o644
	}
	dir := filepath.Dir(path)
	if dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return fmt.Errorf("fsatomic: mkdir %s: %w", dir, err)
		}
	}
	_, statErr := os.Stat(path)
	var existed bool
	switch {
	case statErr == nil:
		existed = true
	case errors.Is(statErr, os.ErrNotExist):
		existed = false
	default:
		return fmt.Errorf("fsatomic: stat %s: %w", path, statErr)
	}

	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, perm)
	if err != nil {
		return fmt.Errorf("fsatomic: open append %s: %w", path, err)
	}
	origSize, err := f.Seek(0, io.SeekEnd)
	if err != nil {
		_ = f.Close()
		return fmt.Errorf("fsatomic: seek append %s: %w", path, err)
	}
	if err := writeFull(f, payload); err != nil {
		return abortAppend(f, path, origSize, existed, fmt.Errorf("fsatomic: write append %s: %w", path, err))
	}
	if err := f.Sync(); err != nil {
		return abortAppend(f, path, origSize, existed, fmt.Errorf("fsatomic: sync append %s: %w", path, err))
	}
	// Sync succeeded, so the new bytes are durable. A later Close error must not
	// look like a failed append: the caller would retry and write the line twice.
	if err := f.Close(); err != nil {
		return nil
	}
	if !existed && dir != "" {
		if err := syncDir(dir); err != nil {
			// The file bytes are synced, but the directory entry is not.
			// Remove the new file so a retry creates it again instead of
			// observing a durable line that this call reported as failed.
			if rmErr := os.Remove(path); rmErr != nil {
				return fmt.Errorf("fsatomic: sync dir %s: %w (remove: %v)", dir, err, rmErr)
			}
			return fmt.Errorf("fsatomic: sync dir %s: %w", dir, err)
		}
	}
	return nil
}

func abortAppend(f *os.File, path string, origSize int64, existed bool, cause error) error {
	rbErr := rollbackAppend(f, origSize)
	_ = f.Close()
	if !existed && origSize == 0 {
		_ = os.Remove(path)
	}
	if rbErr != nil {
		return fmt.Errorf("%w (rollback: %v)", cause, rbErr)
	}
	return cause
}

func rollbackAppend(f *os.File, origSize int64) error {
	if err := f.Truncate(origSize); err != nil {
		return err
	}
	return f.Sync()
}

func writeFull(f *os.File, data []byte) error {
	for len(data) > 0 {
		n, err := f.Write(data)
		if err != nil {
			return err
		}
		data = data[n:]
	}
	return nil
}

func renameWithRetry(src, dst string) error {
	var err error
	backoff := []time.Duration{0, 5 * time.Millisecond, 15 * time.Millisecond, 35 * time.Millisecond}
	for i, d := range backoff {
		if d > 0 {
			time.Sleep(d)
		}
		err = os.Rename(src, dst)
		if err == nil {
			return nil
		}
		if runtime.GOOS != "windows" && i == 0 {
			break
		}
	}
	return err
}

// syncDir flushes directory entries on platforms that can open a directory and
// Sync it. Windows has no portable directory fsync; file contents are flushed
// with File.Sync before this is called, and a nil return there is that limit,
// not a claim that the directory entry itself was flushed.
func syncDir(dir string) error {
	// "." is the parent of a relative target such as "release". Skipping it
	// would report the swap as durable and then delete the only backup.
	if dir == "" || runtime.GOOS == "windows" || runtime.GOOS == "js" {
		return nil
	}
	d, err := os.Open(dir)
	if err != nil {
		return err
	}
	syncErr := d.Sync()
	closeErr := d.Close()
	if syncErr != nil {
		return syncErr
	}
	return closeErr
}
