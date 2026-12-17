package fsatomic

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"strings"
)

const (
	stagePrepared = "prepared"
	stageBackedUp = "backed_up"
	stagePromoted = "promoted"
)

// stageJournal is the crash record for a directory swap.
// A kill between renaming the live directory aside and renaming the stage
// into its place leaves the target missing. The next StageDir or
// RecoverPendingStage reads this file and finishes or restores that swap.
type stageJournal struct {
	Target string `json:"target"`
	Stage  string `json:"stage"`
	Backup string `json:"backup,omitempty"`
	Phase  string `json:"phase"`
}

func stageJournalPath(target string) string {
	return target + ".stage.json"
}

// RecoverPendingStage finishes or rolls back a directory swap that was
// interrupted after its journal was written.
func RecoverPendingStage(targetDir string) error {
	clean, err := cleanStageTarget(targetDir)
	if err != nil {
		return err
	}
	return WithFileLock(clean+".stage.lock", func() error {
		return recoverJournal(stageJournalPath(clean))
	})
}

// StageDir builds outputs in an isolated sibling directory, fsyncs them, and
// swaps the directory into targetDir. An existing target is renamed aside
// first. The journal makes a crash in that window recoverable.
func StageDir(targetDir string, populate func(stageDir string) error) error {
	if populate == nil {
		return fmt.Errorf("fsatomic: nil populate callback")
	}
	cleanTarget, err := cleanStageTarget(targetDir)
	if err != nil {
		return err
	}
	parent := filepath.Dir(cleanTarget)
	if parent != "" && parent != "." {
		ancestor := deepestExistingDir(parent)
		if _, err := os.Stat(parent); errors.Is(err, os.ErrNotExist) {
			if err := os.MkdirAll(parent, 0o755); err != nil {
				return fmt.Errorf("fsatomic: mkdir parent %s: %w", parent, err)
			}
			if ancestor != "" {
				if err := syncDir(ancestor); err != nil {
					return fmt.Errorf("fsatomic: sync ancestor dir %s: %w", ancestor, err)
				}
			}
		}
	}

	stageDir, err := os.MkdirTemp(parent, ".stage-*")
	if err != nil {
		return fmt.Errorf("fsatomic: create stage dir in %s: %w", parent, err)
	}
	keepStage := false
	defer func() {
		if !keepStage {
			_ = os.RemoveAll(stageDir)
		}
	}()

	if err := populate(stageDir); err != nil {
		return err
	}
	if err := fsyncTree(stageDir); err != nil {
		return err
	}

	return WithFileLock(cleanTarget+".stage.lock", func() error {
		if err := recoverJournal(stageJournalPath(cleanTarget)); err != nil {
			return err
		}
		journalPath := stageJournalPath(cleanTarget)
		j := stageJournal{Target: cleanTarget, Stage: stageDir, Phase: stagePrepared}
		if err := writeStageJournal(journalPath, j); err != nil {
			return err
		}
		committed := false
		defer func() {
			if !committed {
				_ = os.Remove(journalPath)
			}
		}()

		info, statErr := os.Lstat(cleanTarget)
		if statErr != nil && !errors.Is(statErr, os.ErrNotExist) {
			return fmt.Errorf("fsatomic: stat target %s: %w", cleanTarget, statErr)
		}
		if statErr == nil && info.Mode()&fs.ModeSymlink != 0 {
			return fmt.Errorf("fsatomic: refusing symlink target %s", cleanTarget)
		}
		if statErr == nil && !info.IsDir() {
			return fmt.Errorf("fsatomic: target %s exists and is not a directory", cleanTarget)
		}

		backupDir := ""
		if statErr == nil {
			reserved, err := os.MkdirTemp(parent, ".backup-*")
			if err != nil {
				return fmt.Errorf("fsatomic: reserve backup dir in %s: %w", parent, err)
			}
			if err := os.Remove(reserved); err != nil {
				_ = os.RemoveAll(reserved)
				return fmt.Errorf("fsatomic: prepare backup slot %s: %w", reserved, err)
			}
			backupDir = reserved
			j.Backup = backupDir
			if err := writeStageJournal(journalPath, j); err != nil {
				return err
			}
			if err := renameWithRetry(cleanTarget, backupDir); err != nil {
				return fmt.Errorf("fsatomic: backup existing %s -> %s: %w", cleanTarget, backupDir, err)
			}
			// The live directory is no longer at target. Keep the stage tree
			// until target is restored or the promote finishes.
			committed = true
			keepStage = true
			j.Phase = stageBackedUp
			if err := writeStageJournal(journalPath, j); err != nil {
				if rbErr := renameWithRetry(backupDir, cleanTarget); rbErr != nil {
					return fmt.Errorf("fsatomic: write backed-up journal: %v; restore %s failed: %v", err, cleanTarget, rbErr)
				}
				if sErr := syncDir(parent); sErr != nil {
					return fmt.Errorf("fsatomic: write backed-up journal: %v; sync restored %s failed: %v", err, cleanTarget, sErr)
				}
				committed = false
				keepStage = false
				return err
			}
		}

		if err := renameWithRetry(stageDir, cleanTarget); err != nil {
			if backupDir != "" {
				if rbErr := renameWithRetry(backupDir, cleanTarget); rbErr != nil {
					committed = true // leave the journal so the next open can restore
					return fmt.Errorf("fsatomic: promote %s failed (%v) and rollback failed (%v); backup preserved at %s",
						cleanTarget, err, rbErr, backupDir)
				}
				if sErr := syncDir(parent); sErr != nil {
					committed = true // preserve journal because directory entry flush failed
					return fmt.Errorf("fsatomic: promote %s failed (%v) and rollback sync failed (%v); journal preserved", cleanTarget, err, sErr)
				}
				committed = false
				keepStage = false
			}
			return fmt.Errorf("fsatomic: promote stage dir %s -> %s: %w", stageDir, cleanTarget, err)
		}
		keepStage = true
		committed = true
		// The rename is visible. Flush it before the journal says promoted
		// and before the backup, the only other copy, is deleted.
		if err := syncDir(parent); err != nil {
			return fmt.Errorf("fsatomic: sync dir %s: %w", parent, err)
		}
		j.Phase = stagePromoted
		if err := writeStageJournal(journalPath, j); err != nil {
			return err
		}
		return dropReplacedTrees(cleanTarget, backupDir, "", journalPath)
	})
}

func cleanStageTarget(targetDir string) (string, error) {
	if strings.TrimSpace(targetDir) == "" {
		return "", fmt.Errorf("fsatomic: empty target directory")
	}
	for _, seg := range strings.Split(filepath.ToSlash(targetDir), "/") {
		if seg == ".." {
			return "", fmt.Errorf("fsatomic: refusing path traversal in target %q", targetDir)
		}
	}
	clean := filepath.Clean(targetDir)
	if clean == "." || clean == ".." {
		return "", fmt.Errorf("fsatomic: refusing relative current/parent directory %q", targetDir)
	}
	abs, err := filepath.Abs(clean)
	if err != nil {
		return "", fmt.Errorf("fsatomic: resolve target %q: %w", targetDir, err)
	}
	if filepath.Dir(abs) == abs {
		return "", fmt.Errorf("fsatomic: refusing to stage filesystem root %q", targetDir)
	}
	return abs, nil
}

func writeStageJournal(path string, j stageJournal) error {
	if err := WriteJSONAtomic(path, j, 0o644); err != nil {
		return fmt.Errorf("fsatomic: write stage journal %s: %w", path, err)
	}
	return nil
}

func recoverJournal(path string) error {
	b, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("fsatomic: read stage journal %s: %w", path, err)
	}
	var j stageJournal
	if err := json.Unmarshal(b, &j); err != nil {
		return fmt.Errorf("fsatomic: corrupt stage journal %s: %w", path, err)
	}
	expectedParent := filepath.Dir(path)
	for label, p := range map[string]string{"target": j.Target, "stage": j.Stage, "backup": j.Backup} {
		if p == "" {
			continue
		}
		if filepath.Clean(filepath.Dir(p)) != filepath.Clean(expectedParent) {
			return fmt.Errorf("fsatomic: journal %s path %q escapes stage parent %q", label, p, expectedParent)
		}
	}
	switch j.Phase {
	case stagePrepared:
		targetExists, err := pathState(j.Target)
		if err != nil {
			return err
		}
		backupExists := false
		if j.Backup != "" {
			backupExists, err = pathState(j.Backup)
			if err != nil {
				return err
			}
		}
		if !targetExists && backupExists {
			return finishSwappedJournal(path, j)
		}
		if j.Stage != "" && j.Stage != j.Target {
			if rmErr := os.RemoveAll(j.Stage); rmErr != nil && !errors.Is(rmErr, os.ErrNotExist) {
				return fmt.Errorf("fsatomic: remove aborted stage %s: %w", j.Stage, rmErr)
			}
		}
		return removeJournal(path)
	case stageBackedUp:
		return finishSwappedJournal(path, j)
	case stagePromoted:
		return finishPromotedJournal(path, j)
	default:
		return fmt.Errorf("fsatomic: unknown stage phase %q in %s", j.Phase, path)
	}
}

func finishSwappedJournal(journalPath string, j stageJournal) error {
	targetExists, err := pathState(j.Target)
	if err != nil {
		return err
	}
	if !targetExists {
		stageExists := false
		if j.Stage != "" {
			stageExists, err = pathState(j.Stage)
			if err != nil {
				return err
			}
		}
		if stageExists {
			if err := renameWithRetry(j.Stage, j.Target); err != nil {
				return fmt.Errorf("fsatomic: recover promote %s -> %s: %w", j.Stage, j.Target, err)
			}
		} else {
			backupExists := false
			if j.Backup != "" {
				backupExists, err = pathState(j.Backup)
				if err != nil {
					return err
				}
			}
			if !backupExists {
				return fmt.Errorf("fsatomic: stage crash at %s left neither stage nor backup", j.Target)
			}
			if err := renameWithRetry(j.Backup, j.Target); err != nil {
				return fmt.Errorf("fsatomic: recover restore %s -> %s: %w", j.Backup, j.Target, err)
			}
		}
	}
	return dropReplacedTrees(j.Target, j.Backup, j.Stage, journalPath)
}

// finishPromotedJournal runs after the journal says the new tree was published.
// A missing target is put back from the backup. The backup is deleted only
// after the parent directory has been flushed.
func finishPromotedJournal(journalPath string, j stageJournal) error {
	targetExists, err := pathState(j.Target)
	if err != nil {
		return err
	}
	if !targetExists && j.Backup != "" {
		backupExists, err := pathState(j.Backup)
		if err != nil {
			return err
		}
		if backupExists {
			if err := renameWithRetry(j.Backup, j.Target); err != nil {
				return fmt.Errorf("fsatomic: recover promoted %s -> %s: %w", j.Backup, j.Target, err)
			}
		}
	}
	exists, err := pathState(j.Target)
	if err != nil {
		return err
	}
	if !exists {
		return fmt.Errorf("fsatomic: promoted stage at %s left no directory", j.Target)
	}
	return dropReplacedTrees(j.Target, j.Backup, j.Stage, journalPath)
}

// dropReplacedTrees deletes every tree that is not the live target.
// The parent is flushed first so those deletes cannot become durable
// while the rename that published target is still sitting in a cache.
func dropReplacedTrees(target, backup, stage, journalPath string) error {
	parent := filepath.Dir(target)
	if err := syncDir(parent); err != nil {
		return fmt.Errorf("fsatomic: sync dir %s: %w", parent, err)
	}
	if backup != "" && backup != target {
		if err := os.RemoveAll(backup); err != nil && !errors.Is(err, os.ErrNotExist) {
			return fmt.Errorf("fsatomic: remove backup %s: %w", backup, err)
		}
	}
	if stage != "" && stage != target {
		if err := os.RemoveAll(stage); err != nil && !errors.Is(err, os.ErrNotExist) {
			return fmt.Errorf("fsatomic: remove stage %s: %w", stage, err)
		}
	}
	if err := removeJournal(journalPath); err != nil {
		return err
	}
	if err := syncDir(parent); err != nil {
		return fmt.Errorf("fsatomic: sync dir %s: %w", parent, err)
	}
	return nil
}

func removeJournal(path string) error {
	if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("fsatomic: remove stage journal %s: %w", path, err)
	}
	return nil
}

func deepestExistingDir(dir string) string {
	cur := filepath.Clean(dir)
	for cur != "" {
		if st, err := os.Stat(cur); err == nil && st.IsDir() {
			return cur
		}
		next := filepath.Dir(cur)
		if next == cur {
			break
		}
		cur = next
	}
	return ""
}

func pathState(path string) (bool, error) {
	if path == "" {
		return false, nil
	}
	info, err := os.Lstat(path)
	if err == nil {
		if info.Mode()&fs.ModeSymlink != 0 {
			return false, fmt.Errorf("fsatomic: unexpected symlink at stage path %s", path)
		}
		return true, nil
	}
	if errors.Is(err, os.ErrNotExist) {
		return false, nil
	}
	return false, fmt.Errorf("fsatomic: lstat %s: %w", path, err)
}

func fsyncTree(root string) error {
	return filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.Type()&fs.ModeSymlink != 0 {
			return nil
		}
		if d.IsDir() && (runtime.GOOS == "windows" || runtime.GOOS == "js") {
			return nil
		}
		// Windows rejects FlushFileBuffers on a read-only handle; POSIX allows O_RDONLY.
		flag := os.O_RDONLY
		if !d.IsDir() && runtime.GOOS == "windows" {
			flag = os.O_RDWR
		}
		var restoreMode *fs.FileMode
		f, err := os.OpenFile(path, flag, 0)
		if err != nil && !d.IsDir() && runtime.GOOS == "windows" && errors.Is(err, fs.ErrPermission) {
			if st, sErr := os.Stat(path); sErr == nil {
				origPerm := st.Mode().Perm()
				if chErr := os.Chmod(path, origPerm|0o200); chErr == nil {
					restoreMode = &origPerm
					f, err = os.OpenFile(path, os.O_RDWR, 0)
				}
			}
		}
		if err != nil {
			if restoreMode != nil {
				_ = os.Chmod(path, *restoreMode)
			}
			return fmt.Errorf("fsatomic: open %s: %w", path, err)
		}
		syncErr := f.Sync()
		closeErr := f.Close()
		var chmodErr error
		if restoreMode != nil {
			chmodErr = os.Chmod(path, *restoreMode)
		}
		if syncErr != nil {
			return fmt.Errorf("fsatomic: sync %s: %w", path, syncErr)
		}
		if closeErr != nil {
			return fmt.Errorf("fsatomic: close %s: %w", path, closeErr)
		}
		if chmodErr != nil {
			return fmt.Errorf("fsatomic: restore mode %s: %w", path, chmodErr)
		}
		return nil
	})
}
