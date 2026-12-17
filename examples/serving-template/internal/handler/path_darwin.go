//go:build darwin

package handler

import (
	"bytes"
	"fmt"
	"os"
	"syscall"
	"unsafe"
)

const darwinFcntlGetPath = 0x32 // F_GETPATH on macOS

// fileFinalPath resolves the real path of the already-opened file descriptor via fcntl(F_GETPATH).
func fileFinalPath(f *os.File) (string, error) {
	if f == nil {
		return "", fmt.Errorf("nil file")
	}
	var buf [4096]byte
	_, _, errno := syscall.Syscall(syscall.SYS_FCNTL, f.Fd(), uintptr(darwinFcntlGetPath), uintptr(unsafe.Pointer(&buf[0])))
	if errno != 0 {
		return "", fmt.Errorf("fcntl F_GETPATH: %w", errno)
	}
	if n := bytes.IndexByte(buf[:], 0); n >= 0 {
		if n == 0 {
			return "", fmt.Errorf("empty final path")
		}
		return string(buf[:n]), nil
	}
	return "", fmt.Errorf("unterminated path from F_GETPATH")
}

func openReadNonBlock(path string) (*os.File, error) {
	return os.OpenFile(path, os.O_RDONLY|syscall.O_NONBLOCK, 0)
}
