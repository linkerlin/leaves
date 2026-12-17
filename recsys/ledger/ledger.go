// Package ledger 决策/曝光/反馈 JSONL 账本（演进方案 §17.3 / RC-05）。
//
// DecisionEvent 是审计真源（DealRow 仅为展示行）；曝光可回链决策、
// 反馈可回链曝光；结构只含匿名键与版本，不泄漏原始 PII。
// 账本只追加（append-only）。
package ledger

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/linkerlin/leaves/v2/internal/fsatomic"
	"github.com/linkerlin/leaves/v2/recsys"
	"github.com/linkerlin/leaves/v2/recsys/contract"
	"github.com/linkerlin/leaves/v2/recsys/deal"
)

// 行类型标签（同一 JSONL 文件内三种事件的信封）。
const (
	KindDecision = "decision"
	KindExposure = "exposure"
	KindFeedback = "feedback"
)

type envelope struct {
	Kind string          `json:"kind"`
	Data json.RawMessage `json:"data"`
}

// OpenOptions 控制 OpenWithOptions 打开账本的行为。
type OpenOptions struct {
	// RecoverTruncatedTail 当为 true 时，若文件末尾最后一行因崩溃产生半截残破行，
	// 自动将文件截断回上一个完整合法行的结尾并恢复已持久化记录；文件中间行的损坏仍报错。
	RecoverTruncatedTail bool
}

// Ledger 内存索引 + 追加写账本。
type Ledger struct {
	mu        sync.Mutex
	path      string
	decisions map[string]*contract.DecisionEvent
	exposures map[string]*contract.ExposureEvent
	feedback  map[string]*contract.FeedbackEvent
	// 按决策聚合的曝光/反馈（audit 快路径）
	expByDecision map[string][]string
	// 最近一次打开是否修复了尾部残破行
	recoveredTail        bool
	recoverTruncatedTail bool
	// applied 是已回放到内存的文件偏移。只统计以换行结束的字节。
	applied    int64
	totalLines int
}

func cleanLedgerPath(path string) (string, error) {
	cleaned := filepath.Clean(strings.TrimSpace(path))
	if cleaned == "" || cleaned == "." {
		return "", fmt.Errorf("ledger: empty path")
	}
	return cleaned, nil
}

func checkLedgerRegularOrAbsent(path string) (exists bool, err error) {
	info, lErr := os.Lstat(path)
	if lErr != nil {
		if errors.Is(lErr, os.ErrNotExist) {
			return false, nil
		}
		return false, fmt.Errorf("ledger: lstat %s: %w", path, lErr)
	}
	if info.Mode()&fs.ModeSymlink != 0 {
		return false, fmt.Errorf("ledger: refusing symlink path %s", path)
	}
	if !info.Mode().IsRegular() {
		return false, fmt.Errorf("ledger: path %s is not a regular file", path)
	}
	return true, nil
}

// Open 打开（或创建）账本文件并回放已有行。
// 末尾没有换行的字节是未完成的追加，会截断掉。换行结束但 JSON 非法的行仍是损坏，直接失败。
func Open(path string) (*Ledger, error) {
	return OpenWithOptions(path, OpenOptions{RecoverTruncatedTail: true})
}

// OpenWithOptions 按指定选项打开（或创建）账本文件并流式回放已有行。
func OpenWithOptions(path string, opts OpenOptions) (*Ledger, error) {
	cleanPath, err := cleanLedgerPath(path)
	if err != nil {
		return nil, err
	}
	l := &Ledger{
		path:                 cleanPath,
		decisions:            map[string]*contract.DecisionEvent{},
		exposures:            map[string]*contract.ExposureEvent{},
		feedback:             map[string]*contract.FeedbackEvent{},
		expByDecision:        map[string][]string{},
		recoverTruncatedTail: opts.RecoverTruncatedTail,
	}
	if _, lErr := checkLedgerRegularOrAbsent(cleanPath + ".lock"); lErr != nil {
		return nil, lErr
	}
	err = fsatomic.WithFileLock(cleanPath+".lock", func() error {
		return l.openLocked()
	})
	if err != nil {
		return nil, err
	}
	return l, nil
}

func (l *Ledger) openLocked() error {
	exists, cErr := checkLedgerRegularOrAbsent(l.path)
	if cErr != nil {
		return cErr
	}
	if !exists {
		return nil
	}
	newApplied, newLine, recovered, err := l.replayStream(0, 0, nil)
	if err != nil {
		return err
	}
	if recovered {
		l.recoveredTail = true
	}
	l.applied = newApplied
	l.totalLines = newLine
	return nil
}

// RecoveredTail 返回最近一次打开或增量恢复期间是否截断修复了尾部残破行。
func (l *Ledger) RecoveredTail() bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.recoveredTail
}

func (l *Ledger) withDisk(fn func() error) error {
	if _, err := checkLedgerRegularOrAbsent(l.path + ".lock"); err != nil {
		return err
	}
	return fsatomic.WithFileLock(l.path+".lock", func() error {
		if err := l.catchUp(); err != nil {
			return err
		}
		return fn()
	})
}

// catchUp 在已持有账本文件锁时，把其他进程写进文件、本进程还没看见的完整行流式回放进内存。
// 没有换行的尾部会在关闭只读句柄后截断，避免下一次追加把两段 JSON 粘成一行。
func (l *Ledger) catchUp() error {
	exists, cErr := checkLedgerRegularOrAbsent(l.path)
	if cErr != nil {
		return cErr
	}
	if !exists {
		if l.applied > 0 {
			return fmt.Errorf("ledger: %s missing after %d committed bytes", l.path, l.applied)
		}
		return nil
	}
	stage := newReplayStage()
	newApplied, newLine, recovered, err := l.replayStream(l.applied, l.totalLines, stage)
	if err != nil {
		return err
	}
	l.commitStage(stage)
	if recovered {
		l.recoveredTail = true
	}
	l.applied = newApplied
	l.totalLines = newLine
	return nil
}

func (l *Ledger) replayStream(startOffset int64, startLine int, stage *replayStage) (int64, int, bool, error) {
	f, err := os.Open(l.path)
	if err != nil {
		return 0, 0, false, fmt.Errorf("ledger: open %s: %w", l.path, err)
	}
	closeDone := false
	defer func() {
		if !closeDone {
			_ = f.Close()
		}
	}()
	if startOffset > 0 {
		fi, sErr := f.Stat()
		if sErr != nil {
			return 0, 0, false, fmt.Errorf("ledger: stat %s: %w", l.path, sErr)
		}
		if fi.Size() < startOffset {
			return 0, 0, false, fmt.Errorf("ledger: %s shrank from %d to %d", l.path, startOffset, fi.Size())
		}
		if fi.Size() == startOffset {
			return startOffset, startLine, false, nil
		}
		if _, sErr := f.Seek(startOffset, io.SeekStart); sErr != nil {
			return 0, 0, false, fmt.Errorf("ledger: seek %s: %w", l.path, sErr)
		}
	}

	r := bufio.NewReaderSize(f, 64*1024)
	validEndOffset := startOffset
	var tornLen int64
	lineNo := startLine
	for {
		chunk, rErr := r.ReadBytes('\n')
		if len(chunk) > 0 {
			if chunk[len(chunk)-1] != '\n' {
				tornLen = int64(len(chunk))
				break
			}
			trimmed := bytes.TrimSpace(chunk[:len(chunk)-1])
			if len(trimmed) > 0 {
				lineNo++
				var env envelope
				if uErr := json.Unmarshal(trimmed, &env); uErr != nil {
					return 0, 0, false, fmt.Errorf("ledger: line %d: %w", lineNo, uErr)
				}
				if repErr := l.stageEnvelope(stage, env, lineNo); repErr != nil {
					return 0, 0, false, repErr
				}
			}
			validEndOffset += int64(len(chunk))
		}
		if rErr != nil {
			if errors.Is(rErr, io.EOF) {
				break
			}
			return 0, 0, false, fmt.Errorf("ledger: read %s: %w", l.path, rErr)
		}
	}
	closeDone = true
	if cErr := f.Close(); cErr != nil {
		return 0, 0, false, fmt.Errorf("ledger: close %s: %w", l.path, cErr)
	}
	recovered := false
	if tornLen > 0 {
		if !l.recoverTruncatedTail {
			return 0, 0, false, fmt.Errorf("ledger: torn tail in %s (%d bytes after the last newline)", l.path, tornLen)
		}
		if recErr := truncateTailUnlocked(l.path, validEndOffset); recErr != nil {
			return 0, 0, false, recErr
		}
		recovered = true
	}
	return validEndOffset, lineNo, recovered, nil
}

type replayStage struct {
	decisions map[string]*contract.DecisionEvent
	exposures map[string]*contract.ExposureEvent
	feedback  map[string]*contract.FeedbackEvent
	decOrder  []string
	expOrder  []string
	fbOrder   []string
}

func newReplayStage() *replayStage {
	return &replayStage{
		decisions: make(map[string]*contract.DecisionEvent),
		exposures: make(map[string]*contract.ExposureEvent),
		feedback:  make(map[string]*contract.FeedbackEvent),
	}
}

func (l *Ledger) commitStage(s *replayStage) {
	for _, id := range s.decOrder {
		l.commitDecision(s.decisions[id])
	}
	for _, id := range s.expOrder {
		l.commitExposure(s.exposures[id])
	}
	for _, id := range s.fbOrder {
		l.commitFeedback(s.feedback[id])
	}
}

func (l *Ledger) stageDecisionLookup(s *replayStage, id string) (*contract.DecisionEvent, bool) {
	if s != nil {
		if d, ok := s.decisions[id]; ok {
			return d, true
		}
	}
	d, ok := l.decisions[id]
	return d, ok
}

func (l *Ledger) stageExposureLookup(s *replayStage, id string) (*contract.ExposureEvent, bool) {
	if s != nil {
		if e, ok := s.exposures[id]; ok {
			return e, true
		}
	}
	e, ok := l.exposures[id]
	return e, ok
}

func (l *Ledger) stageFeedbackLookup(s *replayStage, id string) (*contract.FeedbackEvent, bool) {
	if s != nil {
		if f, ok := s.feedback[id]; ok {
			return f, true
		}
	}
	f, ok := l.feedback[id]
	return f, ok
}

func (l *Ledger) stageEnvelope(s *replayStage, env envelope, lineNo int) error {
	switch env.Kind {
	case KindDecision:
		var d contract.DecisionEvent
		if err := json.Unmarshal(env.Data, &d); err != nil {
			return fmt.Errorf("ledger: decision line %d: %w", lineNo, err)
		}
		if prev, ok := l.stageDecisionLookup(s, d.DecisionID); ok {
			if sameDecision(prev, &d) {
				return nil
			}
			return fmt.Errorf("ledger: conflicting decision_id %s", d.DecisionID)
		}
		if err := contract.ValidateDecision(&d); err != nil {
			return err
		}
		cp := cloneDecision(d)
		if s == nil {
			l.commitDecision(&cp)
		} else {
			s.decisions[cp.DecisionID] = &cp
			s.decOrder = append(s.decOrder, cp.DecisionID)
		}
		return nil
	case KindExposure:
		var e contract.ExposureEvent
		if err := json.Unmarshal(env.Data, &e); err != nil {
			return fmt.Errorf("ledger: exposure line %d: %w", lineNo, err)
		}
		if prev, ok := l.stageExposureLookup(s, e.ExposureID); ok {
			if sameExposure(prev, &e) {
				return nil
			}
			return fmt.Errorf("ledger: conflicting exposure_id %s", e.ExposureID)
		}
		dec, ok := l.stageDecisionLookup(s, e.DecisionID)
		if !ok {
			return fmt.Errorf("ledger: exposure %s references unknown decision %s", e.ExposureID, e.DecisionID)
		}
		if err := contract.ValidateExposure(&e, dec); err != nil {
			return err
		}
		cp := e
		if s == nil {
			l.commitExposure(&cp)
		} else {
			s.exposures[cp.ExposureID] = &cp
			s.expOrder = append(s.expOrder, cp.ExposureID)
		}
		return nil
	case KindFeedback:
		var f contract.FeedbackEvent
		if err := json.Unmarshal(env.Data, &f); err != nil {
			return fmt.Errorf("ledger: feedback line %d: %w", lineNo, err)
		}
		if prev, ok := l.stageFeedbackLookup(s, f.EventID); ok {
			if sameFeedback(prev, &f) {
				return nil
			}
			return fmt.Errorf("ledger: conflicting feedback event_id %s", f.EventID)
		}
		if err := l.validateFeedbackWithLookup(&f, s); err != nil {
			return err
		}
		cp := f
		if s == nil {
			l.commitFeedback(&cp)
		} else {
			s.feedback[cp.EventID] = &cp
			s.fbOrder = append(s.fbOrder, cp.EventID)
		}
		return nil
	default:
		return fmt.Errorf("ledger: unknown kind %q line %d", env.Kind, lineNo)
	}
}

func truncateTailUnlocked(path string, offset int64) (err error) {
	if _, cErr := checkLedgerRegularOrAbsent(path); cErr != nil {
		return cErr
	}
	f, err := os.OpenFile(path, os.O_RDWR, 0o644)
	if err != nil {
		return fmt.Errorf("ledger: open for tail recovery %s: %w", path, err)
	}
	defer func() {
		if cErr := f.Close(); cErr != nil && err == nil {
			err = fmt.Errorf("ledger: close after tail recovery %s: %w", path, cErr)
		}
	}()
	if err := f.Truncate(offset); err != nil {
		return fmt.Errorf("ledger: truncate tail %s to %d: %w", path, offset, err)
	}
	if err := f.Sync(); err != nil {
		return fmt.Errorf("ledger: sync tail recovery %s: %w", path, err)
	}
	return nil
}

func sameDecision(a, b *contract.DecisionEvent) bool {
	if a == nil || b == nil {
		return a == b
	}
	if a.DecisionID != b.DecisionID || a.RequestID != b.RequestID || a.SubjectID != b.SubjectID ||
		!a.OccurredAt.Equal(b.OccurredAt) || a.ModelVersion != b.ModelVersion ||
		a.FeatureSchemaHash != b.FeatureSchemaHash || a.CandidateSetID != b.CandidateSetID ||
		a.PolicyVersion != b.PolicyVersion || len(a.Items) != len(b.Items) {
		return false
	}
	for i := range a.Items {
		if a.Items[i] != b.Items[i] {
			return false
		}
	}
	return true
}

// AppendDecision 校验、落盘并提交单条决策事件（严格拒绝重复 ID；先持久化再提交内存状态）。
func (l *Ledger) AppendDecision(d contract.DecisionEvent) error {
	l.mu.Lock()
	defer l.mu.Unlock()
	line, err := encodeEnvelopeLine(KindDecision, &d)
	if err != nil {
		return err
	}
	return l.withDisk(func() error {
		if err := l.validateDecision(&d); err != nil {
			return err
		}
		written, err := fsatomic.AppendLinesUnlockedN(l.path, [][]byte{line}, 0o644)
		if err != nil {
			return fmt.Errorf("ledger: append decision %s: %w", d.DecisionID, err)
		}
		copyD := cloneDecision(d)
		l.commitDecision(&copyD)
		l.applied += written
		l.totalLines++
		return nil
	})
}

// AppendDecisions 整批校验、原子落盘并提交决策事件（同内容重试幂等跳过；全成功或全拒绝）。
// 多行写入通过单次载荷写+失败截断恢复确保批次级全有或全无。
func (l *Ledger) AppendDecisions(rows []contract.DecisionEvent) error {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.withDisk(func() error {
		seenIDs := make(map[string]struct{}, len(rows))
		pending := make([]contract.DecisionEvent, 0, len(rows))
		lines := make([][]byte, 0, len(rows))
		for i := range rows {
			d := rows[i]
			if _, dup := seenIDs[d.DecisionID]; dup {
				return fmt.Errorf("row %d: ledger: duplicate decision_id %s", i+1, d.DecisionID)
			}
			seenIDs[d.DecisionID] = struct{}{}
			if prev, ok := l.decisions[d.DecisionID]; ok {
				if sameDecision(prev, &d) {
					continue
				}
				return fmt.Errorf("row %d: ledger: duplicate decision_id %s", i+1, d.DecisionID)
			}
			if err := l.validateDecision(&d); err != nil {
				return fmt.Errorf("row %d: %w", i+1, err)
			}
			line, err := encodeEnvelopeLine(KindDecision, &d)
			if err != nil {
				return fmt.Errorf("row %d: %w", i+1, err)
			}
			pending = append(pending, d)
			lines = append(lines, line)
		}
		if len(lines) == 0 {
			return nil
		}
		written, err := fsatomic.AppendLinesUnlockedN(l.path, lines, 0o644)
		if err != nil {
			return fmt.Errorf("ledger: append decisions batch (%d): %w", len(rows), err)
		}
		for i := range pending {
			copyD := cloneDecision(pending[i])
			l.commitDecision(&copyD)
		}
		l.applied += written
		l.totalLines += len(lines)
		return nil
	})
}

// AppendExposure 校验（回链决策）、落盘并提交单条曝光事件（严格拒绝重复 ID）。
func (l *Ledger) AppendExposure(e contract.ExposureEvent) error {
	l.mu.Lock()
	defer l.mu.Unlock()
	line, err := encodeEnvelopeLine(KindExposure, &e)
	if err != nil {
		return err
	}
	return l.withDisk(func() error {
		if err := l.validateExposure(&e); err != nil {
			return err
		}
		written, err := fsatomic.AppendLinesUnlockedN(l.path, [][]byte{line}, 0o644)
		if err != nil {
			return fmt.Errorf("ledger: append exposure %s: %w", e.ExposureID, err)
		}
		copyE := e
		l.commitExposure(&copyE)
		l.applied += written
		l.totalLines++
		return nil
	})
}

// AppendExposures 整批校验、原子落盘并提交曝光事件（同内容重试幂等跳过；全成功或全拒绝）。
func (l *Ledger) AppendExposures(rows []contract.ExposureEvent) error {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.withDisk(func() error {
		seenIDs := make(map[string]struct{}, len(rows))
		pending := make([]contract.ExposureEvent, 0, len(rows))
		lines := make([][]byte, 0, len(rows))
		for i := range rows {
			e := rows[i]
			if _, dup := seenIDs[e.ExposureID]; dup {
				return fmt.Errorf("row %d: ledger: duplicate exposure_id %s", i+1, e.ExposureID)
			}
			seenIDs[e.ExposureID] = struct{}{}
			if prev, ok := l.exposures[e.ExposureID]; ok {
				if sameExposure(prev, &e) {
					continue
				}
				return fmt.Errorf("row %d: ledger: duplicate exposure_id %s", i+1, e.ExposureID)
			}
			if err := l.validateExposure(&e); err != nil {
				return fmt.Errorf("row %d: %w", i+1, err)
			}
			line, err := encodeEnvelopeLine(KindExposure, &e)
			if err != nil {
				return fmt.Errorf("row %d: %w", i+1, err)
			}
			pending = append(pending, e)
			lines = append(lines, line)
		}
		if len(lines) == 0 {
			return nil
		}
		written, err := fsatomic.AppendLinesUnlockedN(l.path, lines, 0o644)
		if err != nil {
			return fmt.Errorf("ledger: append exposures batch (%d): %w", len(rows), err)
		}
		for i := range pending {
			copyE := pending[i]
			l.commitExposure(&copyE)
		}
		l.applied += written
		l.totalLines += len(lines)
		return nil
	})
}

// AppendFeedback 校验（回链曝光）、落盘并提交单条反馈事件（严格拒绝重复 ID）。
func (l *Ledger) AppendFeedback(f contract.FeedbackEvent) error {
	l.mu.Lock()
	defer l.mu.Unlock()
	line, err := encodeEnvelopeLine(KindFeedback, &f)
	if err != nil {
		return err
	}
	return l.withDisk(func() error {
		if err := l.validateFeedback(&f); err != nil {
			return err
		}
		written, err := fsatomic.AppendLinesUnlockedN(l.path, [][]byte{line}, 0o644)
		if err != nil {
			return fmt.Errorf("ledger: append feedback %s: %w", f.EventID, err)
		}
		copyF := f
		l.commitFeedback(&copyF)
		l.applied += written
		l.totalLines++
		return nil
	})
}

// AppendFeedbacks 整批校验、落盘并提交反馈事件（同内容重试幂等跳过；全成功或全拒绝）。
func (l *Ledger) AppendFeedbacks(rows []contract.FeedbackEvent) error {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.withDisk(func() error {
		seenIDs := make(map[string]struct{}, len(rows))
		pending := make([]contract.FeedbackEvent, 0, len(rows))
		lines := make([][]byte, 0, len(rows))
		for i := range rows {
			f := rows[i]
			if _, dup := seenIDs[f.EventID]; dup {
				return fmt.Errorf("row %d: ledger: duplicate feedback event_id %s", i+1, f.EventID)
			}
			seenIDs[f.EventID] = struct{}{}
			if prev, ok := l.feedback[f.EventID]; ok {
				if sameFeedback(prev, &f) {
					continue
				}
				return fmt.Errorf("row %d: ledger: duplicate feedback event_id %s", i+1, f.EventID)
			}
			if err := l.validateFeedback(&f); err != nil {
				return fmt.Errorf("row %d: %w", i+1, err)
			}
			line, err := encodeEnvelopeLine(KindFeedback, &f)
			if err != nil {
				return fmt.Errorf("row %d: %w", i+1, err)
			}
			pending = append(pending, f)
			lines = append(lines, line)
		}
		if len(lines) == 0 {
			return nil
		}
		written, err := fsatomic.AppendLinesUnlockedN(l.path, lines, 0o644)
		if err != nil {
			return fmt.Errorf("ledger: append feedbacks batch (%d): %w", len(rows), err)
		}
		for i := range pending {
			copyF := pending[i]
			l.commitFeedback(&copyF)
		}
		l.applied += written
		l.totalLines += len(lines)
		return nil
	})
}

func (l *Ledger) validateDecision(d *contract.DecisionEvent) error {
	if err := contract.ValidateDecision(d); err != nil {
		return err
	}
	if _, dup := l.decisions[d.DecisionID]; dup {
		return fmt.Errorf("ledger: duplicate decision_id %s", d.DecisionID)
	}
	return nil
}

func cloneDecision(d contract.DecisionEvent) contract.DecisionEvent {
	cp := d
	if len(d.Items) > 0 {
		cp.Items = append([]contract.DecisionItem(nil), d.Items...)
	}
	return cp
}

func (l *Ledger) commitDecision(d *contract.DecisionEvent) {
	cp := cloneDecision(*d)
	l.decisions[cp.DecisionID] = &cp
}

func (l *Ledger) validateExposure(e *contract.ExposureEvent) error {
	d, ok := l.decisions[e.DecisionID]
	if !ok {
		return fmt.Errorf("ledger: exposure %s references unknown decision %s", e.ExposureID, e.DecisionID)
	}
	if err := contract.ValidateExposure(e, d); err != nil {
		return err
	}
	if _, dup := l.exposures[e.ExposureID]; dup {
		return fmt.Errorf("ledger: duplicate exposure_id %s", e.ExposureID)
	}
	return nil
}

func (l *Ledger) commitExposure(e *contract.ExposureEvent) {
	cp := *e
	l.exposures[cp.ExposureID] = &cp
	l.expByDecision[cp.DecisionID] = append(l.expByDecision[cp.DecisionID], cp.ExposureID)
}

func sameExposure(a, b *contract.ExposureEvent) bool {
	return a.ExposureID == b.ExposureID &&
		a.DecisionID == b.DecisionID &&
		a.ItemID == b.ItemID &&
		a.Position == b.Position &&
		a.OccurredAt.Equal(b.OccurredAt) &&
		a.Status == b.Status
}

func (l *Ledger) validateFeedback(f *contract.FeedbackEvent) error {
	return l.validateFeedbackWithLookup(f, nil)
}

func (l *Ledger) validateFeedbackWithLookup(f *contract.FeedbackEvent, s *replayStage) error {
	var exp *contract.ExposureEvent
	if f.ExposureID != "" {
		var ok bool
		exp, ok = l.stageExposureLookup(s, f.ExposureID)
		if !ok {
			// 关联缺失：不构成 supervised 正样本，但也拒绝入账本（可审计性要求先有曝光）。
			return fmt.Errorf("ledger: feedback %s references unknown exposure %s", f.EventID, f.ExposureID)
		}
	}
	if f.DecisionID != "" {
		if _, ok := l.stageDecisionLookup(s, f.DecisionID); !ok {
			return fmt.Errorf("ledger: feedback %s references unknown decision %s", f.EventID, f.DecisionID)
		}
		if exp != nil && exp.DecisionID != f.DecisionID {
			return fmt.Errorf("ledger: feedback %s decision %s != exposure decision %s", f.EventID, f.DecisionID, exp.DecisionID)
		}
	}
	if _, ok := l.stageFeedbackLookup(s, f.EventID); ok {
		return fmt.Errorf("ledger: duplicate feedback event_id %s", f.EventID)
	}
	return contract.ValidateFeedback(f, exp)
}

func (l *Ledger) commitFeedback(f *contract.FeedbackEvent) {
	cp := *f
	l.feedback[cp.EventID] = &cp
}

func sameFeedback(a, b *contract.FeedbackEvent) bool {
	return a.EventID == b.EventID &&
		a.ExposureID == b.ExposureID &&
		a.DecisionID == b.DecisionID &&
		a.OccurredAt.Equal(b.OccurredAt) &&
		a.EventType == b.EventType &&
		a.Value == b.Value &&
		a.Attribution == b.Attribution
}

func encodeEnvelopeLine(kind string, v any) ([]byte, error) {
	env, err := envelopeOf(kind, v)
	if err != nil {
		return nil, err
	}
	b, err := json.Marshal(env)
	if err != nil {
		return nil, fmt.Errorf("ledger: marshal envelope %s: %w", kind, err)
	}
	return b, nil
}

func envelopeOf(kind string, v any) (envelope, error) {
	b, err := json.Marshal(v)
	if err != nil {
		return envelope{}, fmt.Errorf("ledger: marshal %s: %w", kind, err)
	}
	return envelope{Kind: kind, Data: b}, nil
}

// Decisions / Exposures / Feedback 快照视图（按 ID 排序，确定性；先与磁盘增量对齐）。
func (l *Ledger) Decisions() []contract.DecisionEvent {
	l.mu.Lock()
	defer l.mu.Unlock()
	_ = l.withDisk(func() error { return nil })
	out := make([]contract.DecisionEvent, 0, len(l.decisions))
	for _, id := range sortedKeys(l.decisions) {
		out = append(out, cloneDecision(*l.decisions[id]))
	}
	return out
}

func (l *Ledger) Exposures() []contract.ExposureEvent {
	l.mu.Lock()
	defer l.mu.Unlock()
	_ = l.withDisk(func() error { return nil })
	out := make([]contract.ExposureEvent, 0, len(l.exposures))
	for _, id := range sortedKeys(l.exposures) {
		out = append(out, *l.exposures[id])
	}
	return out
}

func (l *Ledger) Feedback() []contract.FeedbackEvent {
	l.mu.Lock()
	defer l.mu.Unlock()
	_ = l.withDisk(func() error { return nil })
	out := make([]contract.FeedbackEvent, 0, len(l.feedback))
	for _, id := range sortedKeys(l.feedback) {
		out = append(out, *l.feedback[id])
	}
	return out
}

func sortedKeys[T any](m map[string]*T) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

// DecisionFromDeal 把一个用户的发牌终稿 + 日志映射为 DecisionEvent
// （补位条目带 tag_overflow 原因码）。deck 未满、recent 过滤等排除性
// 原因由 deal.LogEntry 计数承载，进入 monitor 指标。
func DecisionFromDeal(
	user string, deck []recsys.DealRow, log deal.LogEntry,
	meta DecisionMeta,
) (contract.DecisionEvent, error) {
	if user == "" || strings.ContainsAny(user, " \t\r\n@") {
		return contract.DecisionEvent{}, fmt.Errorf("ledger: invalid user %q", user)
	}
	if len(deck) == 0 {
		return contract.DecisionEvent{}, fmt.Errorf("ledger: empty deck for %s", user)
	}
	if meta.SubjectID == "" {
		meta.SubjectID = user
	} else if meta.SubjectID != user {
		return contract.DecisionEvent{}, fmt.Errorf("ledger: subject_id %q != user %q", meta.SubjectID, user)
	}
	items := make([]contract.DecisionItem, 0, len(deck))
	for i, d := range deck {
		if d.User != "" && d.User != user {
			return contract.DecisionEvent{}, fmt.Errorf("ledger: deck[%d] user %q != %q", i, d.User, user)
		}
		if d.Rank < 1 {
			return contract.DecisionEvent{}, fmt.Errorf("ledger: deck[%d] rank %d < 1", i, d.Rank)
		}
		reason := contract.ReasonOK
		if log.Overflow && i >= log.AfterTagFilter {
			reason = contract.ReasonTagOverflow
		}
		items = append(items, contract.DecisionItem{ItemID: d.Item, Rank: d.Rank, Reason: reason})
	}
	ev := contract.DecisionEvent{
		DecisionID:        meta.DecisionID,
		RequestID:         meta.RequestID,
		SubjectID:         meta.SubjectID,
		OccurredAt:        meta.OccurredAt,
		ModelVersion:      meta.ModelVersion,
		FeatureSchemaHash: meta.FeatureSchemaHash,
		CandidateSetID:    meta.CandidateSetID,
		PolicyVersion:     meta.PolicyVersion,
		Items:             items,
	}
	if err := contract.ValidateDecision(&ev); err != nil {
		return contract.DecisionEvent{}, err
	}
	return ev, nil
}

// DecisionMeta 决策引用元数据。
type DecisionMeta struct {
	DecisionID        string
	RequestID         string
	SubjectID         string
	OccurredAt        time.Time
	ModelVersion      string
	FeatureSchemaHash string
	CandidateSetID    string
	PolicyVersion     string
}
