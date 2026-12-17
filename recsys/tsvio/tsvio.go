package tsvio

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"

	"github.com/linkerlin/leaves/v2/internal/fsatomic"
	"github.com/linkerlin/leaves/v2/recsys"
)

func writeLines(path string, lines []string) error {
	var buf bytes.Buffer
	for _, ln := range lines {
		buf.WriteString(ln)
		buf.WriteByte('\n')
	}
	return fsatomic.WriteFileAtomic(path, buf.Bytes(), 0o644)
}

func readDataLines(path string) ([]string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var lines []string
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64*1024), 16*1024*1024)
	for sc.Scan() {
		line := strings.TrimRight(sc.Text(), "\r\n")
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		lines = append(lines, line)
	}
	return lines, sc.Err()
}

func parseFiniteTSVFloat(s string) (float64, error) {
	v, err := strconv.ParseFloat(strings.TrimSpace(s), 64)
	if err != nil {
		return 0, err
	}
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return 0, fmt.Errorf("non-finite float %q", s)
	}
	return v, nil
}

// WriteInteractions 写四元 samples TSV。
func WriteInteractions(path string, rows []recsys.Interaction) error {
	lines := []string{"User\tItem\tScore\tTag"}
	for _, r := range rows {
		lines = append(lines, fmt.Sprintf("%s\t%s\t%s\t%s", r.User, r.Item, strconv.FormatFloat(r.Score, 'g', -1, 64), r.Tag))
	}
	return writeLines(path, lines)
}

// ReadInteractions 读四元 samples TSV。
func ReadInteractions(path string) ([]recsys.Interaction, error) {
	raw, err := readDataLines(path)
	if err != nil {
		return nil, err
	}
	out := make([]recsys.Interaction, 0, len(raw))
	for i, line := range raw {
		if i == 0 && strings.HasPrefix(line, "User\t") {
			continue
		}
		parts := strings.Split(line, "\t")
		if len(parts) < 4 {
			return nil, fmt.Errorf("tsvio: bad interaction row %d", i+1)
		}
		score, err := parseFiniteTSVFloat(parts[2])
		if err != nil {
			return nil, fmt.Errorf("tsvio: bad score row %d: %w", i+1, err)
		}
		out = append(out, recsys.Interaction{
			User:  parts[0],
			Item:  parts[1],
			Score: score,
			Tag:   parts[3],
		})
	}
	return out, nil
}

// WriteCatalog 写物品目录 TSV。
func WriteCatalog(path string, featNames []string, items []recsys.CatalogItem) error {
	header := "Item\tTag"
	for _, n := range featNames {
		header += "\t" + n
	}
	lines := []string{header}
	for _, it := range items {
		var b strings.Builder
		b.WriteString(it.Item)
		b.WriteByte('\t')
		b.WriteString(it.Tag)
		for _, v := range it.Feats {
			b.WriteByte('\t')
			b.WriteString(strconv.FormatFloat(v, 'g', -1, 64))
		}
		lines = append(lines, b.String())
	}
	return writeLines(path, lines)
}

// ReadCatalog 读物品目录。
func ReadCatalog(path string) (featNames []string, items []recsys.CatalogItem, err error) {
	raw, err := readDataLines(path)
	if err != nil {
		return nil, nil, err
	}
	if len(raw) == 0 {
		return nil, nil, fmt.Errorf("tsvio: empty catalog")
	}
	header := strings.Split(raw[0], "\t")
	if len(header) < 3 || header[0] != "Item" || header[1] != "Tag" {
		return nil, nil, fmt.Errorf("tsvio: bad catalog header")
	}
	featNames = header[2:]
	for _, line := range raw[1:] {
		parts := strings.Split(line, "\t")
		if len(parts) != len(header) {
			return nil, nil, fmt.Errorf("tsvio: catalog column mismatch for %s", parts[0])
		}
		feats := make([]float64, len(featNames))
		for i := range feats {
			feats[i], err = parseFiniteTSVFloat(parts[2+i])
			if err != nil {
				return nil, nil, fmt.Errorf("tsvio: bad feat %s: %w", parts[0], err)
			}
		}
		items = append(items, recsys.CatalogItem{Item: parts[0], Tag: parts[1], Feats: feats})
	}
	return featNames, items, nil
}

// WriteUserQIDs 写 user_qid 映射。
func WriteUserQIDs(path string, rows []recsys.UserQID) error {
	lines := []string{"User\tqid\tsplit"}
	for _, r := range rows {
		lines = append(lines, fmt.Sprintf("%s\t%d\t%s", r.User, r.QID, r.Split))
	}
	return writeLines(path, lines)
}

// ReadUserQIDs 读 user_qid 映射。
func ReadUserQIDs(path string) ([]recsys.UserQID, error) {
	raw, err := readDataLines(path)
	if err != nil {
		return nil, err
	}
	var out []recsys.UserQID
	for i, line := range raw {
		if i == 0 && strings.HasPrefix(line, "User\t") {
			continue
		}
		parts := strings.Split(line, "\t")
		if len(parts) < 3 {
			return nil, fmt.Errorf("tsvio: bad user_qid row")
		}
		qid, err := strconv.Atoi(parts[1])
		if err != nil {
			return nil, err
		}
		out = append(out, recsys.UserQID{User: parts[0], QID: qid, Split: parts[2]})
	}
	return out, nil
}

// WriteRecall 写召回 TSV。
func WriteRecall(path string, featNames []string, rows []recsys.RecallRow) error {
	header := "User\tItem\tTag\trecall_score"
	for _, n := range featNames {
		header += "\t" + n
	}
	lines := []string{header}
	for _, r := range rows {
		var b strings.Builder
		b.WriteString(r.User)
		b.WriteByte('\t')
		b.WriteString(r.Item)
		b.WriteByte('\t')
		b.WriteString(r.Tag)
		b.WriteByte('\t')
		b.WriteString(strconv.FormatFloat(r.RecallScore, 'g', -1, 64))
		for _, v := range r.Feats {
			b.WriteByte('\t')
			b.WriteString(strconv.FormatFloat(v, 'g', -1, 64))
		}
		lines = append(lines, b.String())
	}
	return writeLines(path, lines)
}

// ReadRecall 读召回 TSV。
func ReadRecall(path string) (featNames []string, rows []recsys.RecallRow, err error) {
	raw, err := readDataLines(path)
	if err != nil {
		return nil, nil, err
	}
	if len(raw) == 0 {
		return nil, nil, fmt.Errorf("tsvio: empty recall")
	}
	header := strings.Split(raw[0], "\t")
	if len(header) < 5 {
		return nil, nil, fmt.Errorf("tsvio: bad recall header")
	}
	featNames = header[4:]
	for _, line := range raw[1:] {
		parts := strings.Split(line, "\t")
		if len(parts) != len(header) {
			return nil, nil, fmt.Errorf("tsvio: recall column mismatch")
		}
		rs, err := parseFiniteTSVFloat(parts[3])
		if err != nil {
			return nil, nil, err
		}
		feats := make([]float64, len(featNames))
		for i := range feats {
			feats[i], err = parseFiniteTSVFloat(parts[4+i])
			if err != nil {
				return nil, nil, err
			}
		}
		rows = append(rows, recsys.RecallRow{
			User: parts[0], Item: parts[1], Tag: parts[2],
			RecallScore: rs, Feats: feats,
		})
	}
	return featNames, rows, nil
}

// WriteManifestJSONL 写 manifest（原子写）。
func WriteManifestJSONL(path string, rows []recsys.ManifestRow) error {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	for _, r := range rows {
		if err := enc.Encode(r); err != nil {
			return err
		}
	}
	return fsatomic.WriteFileAtomic(path, buf.Bytes(), 0o644)
}

// ReadManifestJSONL 读 manifest。
func ReadManifestJSONL(path string) ([]recsys.ManifestRow, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var out []recsys.ManifestRow
	dec := json.NewDecoder(f)
	for dec.More() {
		var r recsys.ManifestRow
		if err := dec.Decode(&r); err != nil {
			return nil, err
		}
		out = append(out, r)
	}
	return out, nil
}

// WriteDeal 写发牌终稿。
func WriteDeal(path string, rows []recsys.DealRow) error {
	lines := []string{"User\tItem\tTag\tScore\trank"}
	for _, r := range rows {
		lines = append(lines, fmt.Sprintf("%s\t%s\t%s\t%s\t%d", r.User, r.Item, r.Tag, strconv.FormatFloat(r.Score, 'g', -1, 64), r.Rank))
	}
	return writeLines(path, lines)
}

// ReadDeal 读发牌终稿 TSV。
func ReadDeal(path string) ([]recsys.DealRow, error) {
	raw, err := readDataLines(path)
	if err != nil {
		return nil, err
	}
	var out []recsys.DealRow
	for i, line := range raw {
		if i == 0 && strings.HasPrefix(line, "User\t") {
			continue
		}
		parts := strings.Split(line, "\t")
		if len(parts) < 5 {
			return nil, fmt.Errorf("tsvio: bad deal row %d", i+1)
		}
		score, err := parseFiniteTSVFloat(parts[3])
		if err != nil {
			return nil, fmt.Errorf("tsvio: deal score row %d: %w", i+1, err)
		}
		rank, err := strconv.Atoi(strings.TrimSpace(parts[4]))
		if err != nil {
			return nil, fmt.Errorf("tsvio: deal rank row %d: %w", i+1, err)
		}
		out = append(out, recsys.DealRow{
			User: parts[0], Item: parts[1], Tag: parts[2], Score: score, Rank: rank,
		})
	}
	return out, nil
}

// WriteJSON 写 JSON 文件（原子写）。
func WriteJSON(path string, v any) error {
	return fsatomic.WriteJSONAtomic(path, v, 0o644)
}
