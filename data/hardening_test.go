package data_test

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/linkerlin/leaves/v2/data"
)

func TestCSVMixedNumericAndStringCategoryEncoding(t *testing.T) {
	csvText := strings.Join([]string{
		"cat_col,num_col,label",
		"10,1.5,0",
		"2,2.5,1",
		"alpha,3.5,0",
	}, "\n")
	d, err := data.FromCSVReader(strings.NewReader(csvText), data.CSVOptions{
		HasHeader:      true,
		HasLabelColumn: true,
		LabelColName:   "label",
		AutoEncodeCats: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if !data.IsCategorical(d, 0) {
		t.Fatal("expected col 0 to be marked FeatureCategorical")
	}
	if data.IsCategorical(d, 1) {
		t.Fatal("expected numeric col 1 not to be FeatureCategorical")
	}
	// Sorted lexicographically: "10" -> 0, "2" -> 1, "alpha" -> 2
	row := make([]float64, 2)
	for r, wantCat := range []float64{0, 1, 2} {
		if err := d.Row(r, row); err != nil {
			t.Fatal(err)
		}
		if row[0] != wantCat {
			t.Fatalf("row %d encoded cat=%v want %v (category map=%v)", r, row[0], wantCat, d.CategoryMaps)
		}
	}
}

func TestSplitDropColsBeforeNACheckAndTimeTiePreservation(t *testing.T) {
	dir := t.TempDir()
	csvPath := filepath.Join(dir, "events.csv")
	// Dropped 'notes' column has empty cells; must NOT trigger NA error.
	// Identical timestamps at the 50% boundary must NOT split across train and val.
	content := strings.Join([]string{
		"ts,notes,x,y",
		"2024-01-01,,1.0,0",
		"2024-01-02,ok,2.0,1",
		"2024-01-02,,3.0,0",
		"2024-01-02,hi,4.0,1",
		"2024-01-03,,5.0,1",
		"2024-01-04,x,6.0,0",
	}, "\n")
	if err := os.WriteFile(csvPath, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	outDir := filepath.Join(dir, "split")
	rep, err := data.SplitDataset(data.SplitOptions{
		DataPath: csvPath,
		OutDir:   outDir,
		Ratios:   []float64{0.5, 0.5},
		Strategy: "time",
		LabelCol: "y",
		TimeCol:  "ts",
		DropCols: []string{"notes"},
		NAPolicy: "error",
	})
	if err != nil {
		t.Fatalf("SplitDataset failed: %v", err)
	}
	if !rep.LeakageOK {
		t.Fatalf("expected LeakageOK=true after equal-timestamp tie preservation, got false")
	}
	if rep.TrainRows+rep.ValRows != 6 {
		t.Fatalf("rows=%d+%d want 6", rep.TrainRows, rep.ValRows)
	}
}

func TestRowBufferTooSmallReturnsError(t *testing.T) {
	d, err := data.NewDense([]float64{1, 2, 3, 4}, 2, 2, []float64{0, 1}, nil)
	if err != nil {
		t.Fatal(err)
	}
	small := make([]float64, 1)
	if err := d.Row(0, small); err == nil {
		t.Fatal("expected error when Row buffer capacity < cols")
	}
}

func TestBatchedMatrixBinarySearchLookup(t *testing.T) {
	d, err := data.NewDense([]float64{10, 20, 30, 40, 50, 60, 70, 80, 90, 100}, 5, 2, []float64{0, 1, 2, 3, 4}, nil)
	if err != nil {
		t.Fatal(err)
	}
	bm, err := data.SplitDense(d, 2)
	if err != nil {
		t.Fatal(err)
	}
	row := make([]float64, 2)
	for r := 0; r < 5; r++ {
		if err := bm.Row(r, row); err != nil {
			t.Fatal(err)
		}
		want0 := float64(r*20 + 10)
		if row[0] != want0 {
			t.Fatalf("row %d got %v want %v", r, row[0], want0)
		}
	}
	if err := bm.Row(5, row); err == nil {
		t.Fatal("expected out-of-range error")
	}
}

func TestNewBatchedMatrixRejectsNilFirstBatchAndBatchRowOOB(t *testing.T) {
	if _, err := data.NewBatchedMatrix([]*data.ExternalBatch{nil}, []float64{1}, nil); err == nil {
		t.Fatal("expected error for nil first batch")
	}
	d, err := data.NewDense([]float64{1, 2, 3, 4, 5, 6}, 3, 2, []float64{0, 1, 2}, nil)
	if err != nil {
		t.Fatal(err)
	}
	bm, err := data.SplitDense(d, 2)
	if err != nil {
		t.Fatal(err)
	}
	b0, err := bm.Batch(0)
	if err != nil {
		t.Fatal(err)
	}
	buf := make([]float64, 2)
	if err := b0.RowAt(2, buf); err == nil {
		t.Fatal("expected OOB error when reading row 2 from batch of size 2")
	}
}

func TestNewCSRRejectsInvalidShapesAndIndices(t *testing.T) {
	if _, err := data.NewCSR([]int{0, 1}, []int{0}, []float64{1, 2}, 2, []float64{1}, nil); err == nil {
		t.Fatal("expected error on cols/vals len mismatch")
	}
	if _, err := data.NewCSR([]int{2, 1}, []int{0, 1}, []float64{1, 2}, 2, []float64{1}, nil); err == nil {
		t.Fatal("expected error on non-monotonic indptr")
	}
	if _, err := data.NewCSR([]int{0, 1}, []int{5}, []float64{1}, 2, []float64{1}, nil); err == nil {
		t.Fatal("expected error on out-of-bounds csr col")
	}
	if _, err := data.NewCSR([]int{0, 1}, []int{-1}, []float64{1}, 2, []float64{1}, nil); err == nil {
		t.Fatal("expected error on negative csr col")
	}
}

func TestSplitDatasetValidatesBeforeDiskWriteAndPreservesNanoseconds(t *testing.T) {
	dir := t.TempDir()
	csvPath := filepath.Join(dir, "nano.csv")
	content := strings.Join([]string{
		"ts,x,y",
		"2024-01-01T00:00:00.000000001Z,1.0,0",
		"2024-01-01T00:00:00.000000002Z,2.0,1",
		"2024-01-01T00:00:00.000000003Z,3.0,0",
		"2024-01-01T00:00:00.000000004Z,4.0,1",
	}, "\n")
	if err := os.WriteFile(csvPath, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	badOut := filepath.Join(dir, "bad_out")
	if _, err := data.SplitDataset(data.SplitOptions{
		DataPath: csvPath,
		OutDir:   badOut,
		Ratios:   []float64{0.5, 0.5},
		Strategy: "time",
		LabelCol: "y",
		// Missing TimeCol -> must fail BEFORE creating OutDir/files
	}); err == nil {
		t.Fatal("expected error when time col missing")
	}
	if _, err := os.Stat(badOut); err == nil {
		t.Fatalf("expected OutDir %s not to be created on validation failure", badOut)
	}

	okOut := filepath.Join(dir, "ok_out")
	rep, err := data.SplitDataset(data.SplitOptions{
		DataPath: csvPath,
		OutDir:   okOut,
		Ratios:   []float64{0.5, 0.5},
		Strategy: "time",
		LabelCol: "y",
		TimeCol:  "ts",
	})
	if err != nil {
		t.Fatal(err)
	}
	if rep.TrainRows != 2 || rep.ValRows != 2 || !rep.LeakageOK {
		t.Fatalf("nanosecond timestamps lost precision: train=%d val=%d leakage_ok=%v", rep.TrainRows, rep.ValRows, rep.LeakageOK)
	}
}

func TestCSVRejectsNonFiniteStringsAndCaseInsensitiveCategoryMaps(t *testing.T) {
	for _, tok := range []string{"+nan", "inf", "-inf"} {
		csvText := "a,label\n" + tok + ",1\n"
		if _, err := data.FromCSVReader(strings.NewReader(csvText), data.CSVOptions{
			HasHeader:      true,
			HasLabelColumn: true,
			LabelColName:   "label",
			NAPolicy:       data.NAPolicyError,
		}); err == nil {
			t.Fatalf("expected error for non-finite token %q", tok)
		}
		if _, err := data.FromCSVReader(strings.NewReader(csvText), data.CSVOptions{
			HasHeader:      true,
			HasLabelColumn: true,
			LabelColName:   "label",
			NAPolicy:       data.NAPolicyNaN,
		}); err == nil && (tok == "inf" || tok == "-inf") {
			t.Fatalf("expected error for non-finite inf token %q even under NAPolicyNaN", tok)
		}
	}

	// Case-insensitive feature key matching in CategoryMaps
	catCSV := "Color,Num,label\nred,1.0,0\nblue,2.0,1\n"
	d, err := data.FromCSVReader(strings.NewReader(catCSV), data.CSVOptions{
		HasHeader:      true,
		HasLabelColumn: true,
		LabelColName:   "label",
		CategoryMaps: map[string]map[string]float64{
			"color": {"red": 3, "blue": 7},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !data.IsCategorical(d, 0) {
		t.Fatal("expected Color col to be marked categorical via case-insensitive CategoryMaps")
	}
	row := make([]float64, 2)
	if err := d.Row(1, row); err != nil || row[0] != 7 {
		t.Fatalf("got row=%v err=%v, want [7 2]", row, err)
	}
	_ = math.NaN()
}

func TestSniffHandlesLargeLinesQuotedCSVAndUnlabeled3ColNumeric(t *testing.T) {
	dir := t.TempDir()

	// 1. Wide line > 64KB header
	cols := 8000
	headers := make([]string, cols+1)
	vals1 := make([]string, cols+1)
	vals2 := make([]string, cols+1)
	for i := 0; i < cols; i++ {
		headers[i] = "long_feature_name_" + string(rune('a'+i%26))
		vals1[i] = "1.5"
		vals2[i] = "2.5"
	}
	headers[cols] = "label"
	vals1[cols] = "0"
	vals2[cols] = "1"
	widePath := filepath.Join(dir, "wide.csv")
	wideContent := strings.Join(headers, ",") + "\n" + strings.Join(vals1, ",") + "\n" + strings.Join(vals2, ",") + "\n"
	if err := os.WriteFile(widePath, []byte(wideContent), 0o644); err != nil {
		t.Fatal(err)
	}
	srWide, err := data.SniffFileFormat(widePath)
	if err != nil {
		t.Fatal(err)
	}
	if !srWide.CSV.HasHeader || !srWide.CSV.HasLabelColumn || srWide.CSV.LabelCol != cols {
		t.Fatalf("wide CSV sniff failed: %+v", srWide.CSV)
	}

	// 2. Quoted CSV with embedded commas in fields
	quotedPath := filepath.Join(dir, "quoted.csv")
	quotedContent := "\"name,full\",\"val,1\",label\n\"a,b\",1.0,0\n\"c,d\",2.0,1\n"
	if err := os.WriteFile(quotedPath, []byte(quotedContent), 0o644); err != nil {
		t.Fatal(err)
	}
	srQ, err := data.SniffFileFormat(quotedPath)
	if err != nil {
		t.Fatal(err)
	}
	if !srQ.CSV.HasHeader || !srQ.CSV.HasLabelColumn || srQ.CSV.LabelCol != 2 {
		t.Fatalf("quoted CSV sniff failed: %+v", srQ.CSV)
	}

	// 3. Unlabeled 3-column continuous numeric matrix must NOT be misclassified as labeled
	numPath := filepath.Join(dir, "unlabeled.csv")
	numContent := "0.123,0.456,0.789\n-1.234,2.345,-3.456\n4.567,-5.678,6.789\n"
	if err := os.WriteFile(numPath, []byte(numContent), 0o644); err != nil {
		t.Fatal(err)
	}
	srNum, err := data.SniffFileFormat(numPath)
	if err != nil {
		t.Fatal(err)
	}
	if srNum.CSV.HasLabelColumn {
		t.Fatalf("unlabeled 3-col numeric matrix misclassified as labeled: %+v", srNum.CSV)
	}
}
