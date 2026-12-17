//go:build !linux && !darwin && !windows

package handler

import (
	"fmt"
	"os"
)

func fileFinalPath(_ *os.File) (string, error) {
	return "", fmt.Errorf("fd path verification is unsupported on this OS")
}

func openReadNonBlock(_ string) (*os.File, error) {
	return nil, fmt.Errorf("safe non-blocking model open is unsupported on this OS")
}
