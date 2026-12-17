package fsatomic

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

func TestWriteFileAtomic_ReplacesAndLeavesNoTemps(t *testing.T) {
	dir := t.TempDir()
	target := filepath.Join(dir, "sub", "data.json")

	if err := WriteFileAtomic(target, []byte("first\n"), 0o644); err != nil {
		t.Fatalf("first write: %v", err)
	}
	if err := WriteFileAtomic(target, []byte("second\n"), 0o644); err != nil {
		t.Fatalf("second write: %v", err)
	}

	got, err := os.ReadFile(target)
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != "second\n" {
		t.Fatalf("got %q, want %q", string(got), "second\n")
	}

	entries, err := os.ReadDir(filepath.Dir(target))
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 1 || entries[0].Name() != "data.json" {
		t.Fatalf("unexpected directory entries after atomic write: %+v", entries)
	}
}

func TestStageDir_RollbackPreservesExistingOnFailure(t *testing.T) {
	dir := t.TempDir()
	outDir := filepath.Join(dir, "release")
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		t.Fatal(err)
	}
	oldFile := filepath.Join(outDir, "manifest.json")
	if err := os.WriteFile(oldFile, []byte(`{"v":1}`), 0o644); err != nil {
		t.Fatal(err)
	}

	boom := errors.New("verification failed")
	err := StageDir(outDir, func(stage string) error {
		if err := os.WriteFile(filepath.Join(stage, "manifest.json"), []byte(`{"v":2}`), 0o644); err != nil {
			return err
		}
		return boom
	})
	if !errors.Is(err, boom) {
		t.Fatalf("expected %v, got %v", boom, err)
	}

	got, err := os.ReadFile(oldFile)
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != `{"v":1}` {
		t.Fatalf("existing release dir corrupted: got %q", string(got))
	}

	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), ".stage-") || strings.HasPrefix(e.Name(), ".backup-") {
			t.Fatalf("leftover staging/backup dir %q", e.Name())
		}
	}
}

func TestStageDirInCurrentDirectory(t *testing.T) {
	dir := t.TempDir()
	t.Chdir(dir)
	if err := StageDir("release", func(stage string) error {
		return os.WriteFile(filepath.Join(stage, "fresh.txt"), []byte("new"), 0o644)
	}); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(filepath.Join("release", "fresh.txt"))
	if err != nil || string(got) != "new" {
		t.Fatalf("fresh.txt = %q, err=%v", got, err)
	}
	if _, err := os.Stat("release.stage.json"); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("journal still present: %v", err)
	}
}

func TestPromotedJournalRestoresBackupWhenTargetMissing(t *testing.T) {
	dir := t.TempDir()
	target := filepath.Join(dir, "release")
	backup := filepath.Join(dir, "backup-held")
	if err := os.MkdirAll(backup, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(backup, "old.txt"), []byte("old"), 0o644); err != nil {
		t.Fatal(err)
	}
	journal := stageJournal{Target: target, Backup: backup, Phase: stagePromoted}
	if err := writeStageJournal(stageJournalPath(target), journal); err != nil {
		t.Fatal(err)
	}
	if err := RecoverPendingStage(target); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(filepath.Join(target, "old.txt"))
	if err != nil || string(got) != "old" {
		t.Fatalf("restored target = %q, err=%v", got, err)
	}
	if _, err := os.Stat(backup); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("backup still present: %v", err)
	}
}

func TestStageDir_ReplacesExistingOnSuccess(t *testing.T) {
	dir := t.TempDir()
	outDir := filepath.Join(dir, "release")
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(outDir, "stale.txt"), []byte("old"), 0o644); err != nil {
		t.Fatal(err)
	}

	err := StageDir(outDir, func(stage string) error {
		return os.WriteFile(filepath.Join(stage, "fresh.txt"), []byte("new"), 0o644)
	})
	if err != nil {
		t.Fatalf("StageDir: %v", err)
	}

	if _, err := os.Stat(filepath.Join(outDir, "stale.txt")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected stale.txt removed, err=%v", err)
	}
	got, err := os.ReadFile(filepath.Join(outDir, "fresh.txt"))
	if err != nil || string(got) != "new" {
		t.Fatalf("fresh.txt mismatch: got=%q err=%v", string(got), err)
	}
}

func TestRollbackAppendRestoresPreviousBytes(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "log.jsonl")
	if err := os.WriteFile(path, []byte("ok\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	f, err := os.OpenFile(path, os.O_RDWR, 0o644)
	if err != nil {
		t.Fatal(err)
	}
	orig, err := f.Seek(0, 2)
	if err != nil {
		t.Fatal(err)
	}
	if err := writeFull(f, []byte("TORN")); err != nil {
		t.Fatal(err)
	}
	if err := rollbackAppend(f, orig); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != "ok\n" {
		t.Fatalf("rollback left %q", got)
	}
}

func TestRecoverPendingStagePromotesFinishedStage(t *testing.T) {
	dir := t.TempDir()
	target := filepath.Join(dir, "release")
	if err := os.MkdirAll(target, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(target, "old.txt"), []byte("old"), 0o644); err != nil {
		t.Fatal(err)
	}
	backup := filepath.Join(dir, "backup-held")
	if err := os.Rename(target, backup); err != nil {
		t.Fatal(err)
	}
	stage := filepath.Join(dir, "stage-held")
	if err := os.MkdirAll(stage, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(stage, "new.txt"), []byte("new"), 0o644); err != nil {
		t.Fatal(err)
	}
	journal := stageJournal{
		Target: target,
		Stage:  stage,
		Backup: backup,
		Phase:  stageBackedUp,
	}
	if err := writeStageJournal(stageJournalPath(target), journal); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(target); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("crash window should leave the target missing, stat err=%v", err)
	}

	if err := RecoverPendingStage(target); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(filepath.Join(target, "new.txt"))
	if err != nil || string(got) != "new" {
		t.Fatalf("recovered target = %q, err=%v", got, err)
	}
	if _, err := os.Stat(backup); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("backup still present: %v", err)
	}
	if _, err := os.Stat(stageJournalPath(target)); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("journal still present: %v", err)
	}
}

func TestAppendLineLocked_ConcurrentNoInterleaving(t *testing.T) {
	dir := t.TempDir()
	logPath := filepath.Join(dir, "sub", "ledger.jsonl")

	const workers = 12
	const perWorker = 40
	// Large payload (> 4KB) increases probability of partial-write interleaving without locking.
	pad := strings.Repeat("x", 4500)

	var wg sync.WaitGroup
	errs := make(chan error, workers*perWorker)
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(wid int) {
			defer wg.Done()
			for i := 0; i < perWorker; i++ {
				line := fmt.Sprintf(`{"worker":%d,"seq":%d,"pad":"%s"}`, wid, i, pad)
				if err := AppendLineLocked(logPath, []byte(line), 0o644); err != nil {
					errs <- err
				}
			}
		}(w)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatalf("concurrent AppendLineLocked error: %v", err)
	}

	raw, err := os.ReadFile(logPath)
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSuffix(string(raw), "\n"), "\n")
	if len(lines) != workers*perWorker {
		t.Fatalf("expected %d lines, got %d", workers*perWorker, len(lines))
	}
	for i, l := range lines {
		if !strings.HasPrefix(l, `{"worker":`) || !strings.HasSuffix(l, `"}`) {
			t.Fatalf("corrupted/interleaved line %d: len=%d", i, len(l))
		}
	}
}

func TestAppendLineLocked_RejectsEmbeddedNewline(t *testing.T) {
	dir := t.TempDir()
	err := AppendLineLocked(filepath.Join(dir, "a.jsonl"), []byte("line1\nline2"), 0o644)
	if err == nil {
		t.Fatal("expected error for embedded newline")
	}
}

func TestShellQuote_InjectionSafe(t *testing.T) {
	payloads := []string{
		"plain_col",
		"path with spaces/file (1).csv",
		`$(whoami); rm -rf /`,
		"`id` && echo pwn",
		`O'Reilly"s $ENV{PATH}`,
		"a;b|c&d>e<f",
	}
	for _, p := range payloads {
		pq := QuotePOSIX(p)
		psq := QuotePowerShell(p)
		if p != "plain_col" {
			if !strings.HasPrefix(pq, "'") || !strings.HasSuffix(pq, "'") {
				t.Fatalf("QuotePOSIX(%q) = %q not single-quoted", p, pq)
			}
			if !strings.HasPrefix(psq, "'") || !strings.HasSuffix(psq, "'") {
				t.Fatalf("QuotePowerShell(%q) = %q not single-quoted", p, psq)
			}
		}
	}
	if got := QuotePOSIX("a'b"); got != `'a'\''b'` {
		t.Fatalf("QuotePOSIX single quote = %q", got)
	}
	if got := QuotePowerShell("a'b"); got != `'a''b'` {
		t.Fatalf("QuotePowerShell single quote = %q", got)
	}
}

func TestStageDirRejectsTraversalAndRoots_SymlinkAndReadOnlySafe(t *testing.T) {
	if err := StageDir("..", func(string) error { return nil }); err == nil {
		t.Fatal("expected StageDir to reject '..'")
	}
	if err := StageDir(t.TempDir()+string(filepath.Separator)+".."+string(filepath.Separator)+"escape", func(string) error { return nil }); err == nil {
		t.Fatal("expected StageDir to reject '..' traversal")
	}
	vol := filepath.VolumeName(t.TempDir())
	rootPath := vol + string(filepath.Separator)
	if err := StageDir(rootPath, func(string) error { return nil }); err == nil {
		t.Fatalf("expected StageDir to reject root path %q", rootPath)
	}

	parent := t.TempDir()
	target := filepath.Join(parent, "live")
	err := StageDir(target, func(stageDir string) error {
		ro := filepath.Join(stageDir, "weights.bin")
		if err := os.WriteFile(ro, []byte("abc"), 0o444); err != nil {
			return err
		}
		_ = os.Symlink(filepath.Join(parent, "nonexistent-target"), filepath.Join(stageDir, "dangling-link"))
		return nil
	})
	if err != nil {
		t.Fatalf("StageDir with readonly file and dangling symlink failed: %v", err)
	}

	realDir := filepath.Join(parent, "real")
	if err := os.MkdirAll(realDir, 0o755); err != nil {
		t.Fatal(err)
	}
	symTarget := filepath.Join(parent, "symlink_target")
	if err := os.Symlink(realDir, symTarget); err == nil {
		if sErr := StageDir(symTarget, func(string) error { return nil }); sErr == nil {
			t.Fatal("expected StageDir to reject symlink target directory")
		}
	}
}
