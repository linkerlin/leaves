//go:build linux

package handler

import (
	"fmt"
	"os"
	"syscall"
)

// fileFinalPath resolves the real path of the already-opened file descriptor via /proc/self/fd.
func fileFinalPath(f *os.File) (string, error) {
	if f == nil {
		return "", fmt.Errorf("nil file")
	}
	proc := fmt.Sprintf("/proc/self/fd/%d", f.Fd())
	target, err := os.Readlink(proc)
	if err != nil {
		return "", fmt.Errorf("readlink opened file: %w", err)
	}
	if target == "" {
		return "", fmt.Errorf("empty final path")
	}
	return target, nil
}

func openReadNonBlock(path string) (*os.File, error) {
	return os.OpenFile(path, os.O_RDONLY|syscall.O_NONBLOCK, 0)
}
