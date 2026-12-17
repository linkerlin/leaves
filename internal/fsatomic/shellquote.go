package fsatomic

import (
	"strings"
)

func isShellSafeBare(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch {
		case c >= 'a' && c <= 'z',
			c >= 'A' && c <= 'Z',
			c >= '0' && c <= '9',
			c == '_', c == '-', c == '.', c == '/', c == ':', c == '=':
		default:
			return false
		}
	}
	return true
}

// QuotePOSIX quotes an argument safely for POSIX sh / bash using single quotes.
// Embedded single quotes are escaped as '\” and NUL bytes are stripped.
func QuotePOSIX(arg string) string {
	arg = strings.ReplaceAll(arg, "\x00", "")
	if isShellSafeBare(arg) {
		return arg
	}
	return "'" + strings.ReplaceAll(arg, "'", "'\\''") + "'"
}

// QuotePowerShell quotes an argument safely for PowerShell using single quotes.
// Inside PowerShell single-quoted strings, all characters (including $, `, ", ;) are literal,
// and literal single quotes are doubled (”). NUL bytes are stripped.
func QuotePowerShell(arg string) string {
	arg = strings.ReplaceAll(arg, "\x00", "")
	if isShellSafeBare(arg) {
		return arg
	}
	return "'" + strings.ReplaceAll(arg, "'", "''") + "'"
}

// FormatCommandPOSIX joins argv into a safely quoted POSIX shell command line.
func FormatCommandPOSIX(argv []string) string {
	quoted := make([]string, len(argv))
	for i, a := range argv {
		quoted[i] = QuotePOSIX(a)
	}
	return strings.Join(quoted, " ")
}

// FormatCommandPowerShell joins argv into a safely quoted PowerShell command line.
func FormatCommandPowerShell(argv []string) string {
	quoted := make([]string, len(argv))
	for i, a := range argv {
		quoted[i] = QuotePowerShell(a)
	}
	return strings.Join(quoted, " ")
}
