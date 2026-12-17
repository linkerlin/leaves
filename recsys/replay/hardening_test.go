package replay

import (
	"testing"
	"time"

	"github.com/linkerlin/leaves/v2/recsys/contract"
)

func TestReplayAsOfRightCensoringAndZeroThreshold(t *testing.T) {
	f := newFixture(t)
	at := utc("2026-08-20T10:00:00Z")
	f.seed(t, "d1", "u1", at, "i1", "i2")
	// x1 is shown at 10:00:01 -> closed before AsOf=10:15 if window=10m
	f.expose(t, "x1", "d1", "i1", at.Add(time.Second), contract.ExposureShown, 1)
	// x2 is shown at 10:10:00 -> open window [10:10, 10:20) at AsOf=10:15 (right-censored!)
	f.expose(t, "x2", "d1", "i2", at.Add(10*time.Minute), contract.ExposureShown, 2)
	// Feedback on x2 arrives at 10:18 (after AsOf=10:15) -> unseen as of 10:15
	f.feedback(t, "f2", "x2", at.Add(18*time.Minute), contract.EventClick, 1)

	// 1. Check AsOf right-censoring excludes open-window x2 from negatives and ignores future f2.
	cfg := Config{
		AttributionWindow: 10 * time.Minute,
		NegativePolicy:    NegativeImpressedNoFeed,
		AsOf:              at.Add(15 * time.Minute),
	}
	samples, rep, err := BuildSamples(f.l, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if rep.Positives != 0 || rep.Negatives != 1 || rep.RightCensored != 1 {
		t.Fatalf("unexpected as-of replay report: %+v", rep)
	}
	if len(samples) != 1 || samples[0].ExposureID != "x1" || samples[0].Label != 0 {
		t.Fatalf("expected only closed-window negative x1, got %+v", samples)
	}

	// 2. Check PositiveThreshold <= 0 NEVER marks zero-feedback x1 as positive!
	zeroThr := 0.0
	cfg2 := Config{
		AttributionWindow: 10 * time.Minute,
		NegativePolicy:    NegativeImpressedNoFeed,
		PositiveThreshold: &zeroThr,
		AsOf:              at.Add(15 * time.Minute),
	}
	samples2, rep2, err := BuildSamples(f.l, cfg2)
	if err != nil {
		t.Fatal(err)
	}
	if rep2.Positives != 0 || rep2.Negatives != 1 || samples2[0].Label != 0 {
		t.Fatalf("PositiveThreshold=0 with zero feedback must not label positive: rep=%+v samples=%+v", rep2, samples2)
	}
}

func TestReplayHalfOpenWindowNonUTCExplicitNegativesAndSuppressedCount(t *testing.T) {
	f := newFixture(t)
	at := utc("2026-08-20T10:00:00Z")
	f.seed(t, "d1", "u1", at, "i1", "i2", "i3")
	// x1: feedback arrives strictly at windowEnd -> must be LateFeedback under [start, end)
	f.expose(t, "x1", "d1", "i1", at.Add(time.Second), contract.ExposureShown, 1)
	f.feedback(t, "f-edge", "x1", at.Add(time.Second+10*time.Minute), contract.EventClick, 1)
	// x2: explicit negative feedback in-window (value 1.0 < positive_threshold 3.0) even under NegativeNone
	f.expose(t, "x2", "d1", "i2", at.Add(2*time.Second), contract.ExposureShown, 2)
	f.feedback(t, "f-neg", "x2", at.Add(time.Minute), contract.EventRating, 1.0)
	// x3: suppressed exposure with 2 feedbacks -> SuppressedFeedback must count 2
	f.expose(t, "x3", "d1", "i3", at.Add(3*time.Second), contract.ExposureSuppressed, 3)
	f.feedback(t, "f-sup1", "x3", at.Add(time.Minute), contract.EventClick, 1)
	f.feedback(t, "f-sup2", "x3", at.Add(2*time.Minute), contract.EventClick, 1)

	thr := 3.0
	cfg := Config{
		AttributionWindow: 10 * time.Minute,
		NegativePolicy:    NegativeNone,
		PositiveThreshold: &thr,
		AsOf:              at.Add(time.Hour),
	}
	samples, rep, err := BuildSamples(f.l, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if rep.LateFeedback != 1 {
		t.Fatalf("feedback at exact windowEnd must be LateFeedback=1, got %+v", rep)
	}
	if rep.SuppressedFeedback != 2 {
		t.Fatalf("SuppressedFeedback=%d, want 2", rep.SuppressedFeedback)
	}
	if rep.Negatives != 1 || len(samples) != 1 || samples[0].ExposureID != "x2" {
		t.Fatalf("explicit negative feedback must be distinguished from missing feedback under NegativeNone: rep=%+v samples=%+v", rep, samples)
	}

	nonUTC := Config{
		AttributionWindow: 10 * time.Minute,
		NegativePolicy:    NegativeImpressedNoFeed,
		AsOf:              at.In(time.FixedZone("UTC+8", 8*3600)),
	}
	if _, _, err := BuildSamples(f.l, nonUTC); err == nil {
		t.Fatal("expected error for non-UTC AsOf")
	}
}
