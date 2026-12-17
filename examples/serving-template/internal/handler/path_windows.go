//go:build windows

package handler

import (
	"fmt"
	"os"
	"strings"

	"golang.org/x/sys/windows"
)

func fileFinalPath(f *os.File) (string, error) {
	if f == nil {
		return "", fmt.Errorf("nil file")
	}
	h := windows.Handle(f.Fd())
	buf := make([]uint16, 32768)
	n, err := windows.GetFinalPathNameByHandle(h, &buf[0], uint32(len(buf)), 0)
	if err != nil {
		return "", err
	}
	if n == 0 || int(n) > len(buf) {
		return "", fmt.Errorf("final path length %d", n)
	}
	s := windows.UTF16ToString(buf[:n])
	const unc = `\\?\UNC\`
	const ext = `\\?\`
	switch {
	case strings.HasPrefix(s, unc):
		s = `\\` + s[len(unc):]
	default:
		s = strings.TrimPrefix(s, ext)
	}
	if s == "" {
		return "", fmt.Errorf("empty final path")
	}
	return s, nil
}

func openReadNonBlock(path string) (*os.File, error) {
	return os.Open(path)
}
