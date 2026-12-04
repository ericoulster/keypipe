"""BPM class-label fix: old pipeline vs new, both backends, vs stored labels.

The old pipeline labelled TempoCNN's 256 classes with np.linspace(30, 286, 256)
(class i -> 30 + 1.0039 i) and patched the drift with a weighted peak plus an
onset-autocorrelation tiebreak. The papers define class i = 30 + i exactly.
This harness re-implements the OLD pipeline inline (so it still runs after the
fix) and compares it with the CURRENT production code on the same network
output per track.

Checks:
  1. Production picking == an independent "30 + argmax in range" on every
     track, for both backends (the fix does what it says).
  2. The inline old essentia pipeline reproduces the BPMs keydup stored in its
     library DB (the instrument is right), when --db is given.
  3. Octave-aware exact-match accuracy vs the filename tags, old vs new.

Usage (needs essentia + onnxruntime, e.g. the keydup venv):
    python experiments/bpm_bin_label_probe.py --out /tmp/probe.csv \
        [--db ~/.local/share/keydup/library.db] [--per-bucket 24] [--seed 7]
"""

import argparse
import csv
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import librosa  # noqa: E402
from bpm_wide_benchmark import harvest, octave_match, stratify  # noqa: E402
from keypipe.inference import SAMPLE_RATE, BPMDetector  # noqa: E402
from keypipe.inference_onnx import OnnxBPMDetector  # noqa: E402

OLD_LABELS = np.linspace(30, 286, 256)
OLD_ONSET_PARAMS = dict(pre_max=3, post_max=10, pre_avg=100, post_avg=30, delta=0.0, wait=10)
AUTOCORR_FS = 100


# ---- old pipeline, verbatim logic from keypipe before 2026-12-01 ----------
def old_weighted_pick(avg, lo, hi):
    def peak(p):
        i = int(np.argmax(p))
        a, b = max(0, i - 1), min(len(p), i + 2)
        w = p[a:b]
        return float(np.dot(w, OLD_LABELS[a:b]) / w.sum()) if w.sum() > 0 else float(OLD_LABELS[i])

    mask = (OLD_LABELS >= lo) & (OLD_LABELS <= hi)
    masked = avg.copy()
    masked[~mask] = 0.0
    if masked.sum() == 0:
        t = peak(avg)
        for m in (2.0, 0.5, 4.0, 0.25):
            if lo <= t * m <= hi:
                return t * m
        return t
    return peak(masked)


def old_onset_bpm(onsets, lo, hi):
    if len(onsets) < 8:
        return None
    sig = np.zeros(int((onsets[-1] + 1.0) * AUTOCORR_FS))
    for t in onsets:
        i = int(t * AUTOCORR_FS)
        if 0 <= i < len(sig):
            sig[i] = 1.0
    corr = np.correlate(sig, sig, mode="full")[len(sig) - 1:]
    min_lag, max_lag = int(60.0 / hi * AUTOCORR_FS), int(60.0 / lo * AUTOCORR_FS)
    max_lag = min(max_lag, len(corr) - 1)
    search = corr[min_lag:max_lag + 1]
    if len(search) == 0:
        return None
    return 60.0 * AUTOCORR_FS / (min_lag + int(np.argmax(search)))


def old_correct(raw, onset_est, lo):
    if onset_est is None or raw < lo:
        return int(round(raw))
    r = int(round(raw))
    aligned = onset_est
    for m in (1.0, 2.0, 0.5, 4.0, 0.25):
        if abs(onset_est * m - raw) < 10:
            aligned = onset_est * m
            break
    o = int(round(aligned))
    if r == o or abs(raw - r) < 0.3:
        return r
    return int(np.floor(raw)) if o < r else int(np.ceil(raw))
# ---------------------------------------------------------------------------


def independent_new_pick(avg, lo, hi):
    """30 + argmax over classes in range (no production code involved)."""
    labels = 30 + np.arange(256)
    in_range = (labels >= lo) & (labels <= hi)
    if avg[in_range].sum() > 0:
        return int(labels[in_range][np.argmax(avg[in_range])])
    return None  # half-time fold path: compared via production only


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--db")
    ap.add_argument("--per-bucket", type=int, default=24)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    ess, onnx = BPMDetector(), OnnxBPMDetector()
    lo, hi = onnx._min_bpm, onnx._max_bpm
    sample = stratify(harvest(), args.per_bucket, args.seed)
    stored = {}
    if args.db:
        con = sqlite3.connect(f"file:{Path(args.db).expanduser()}?mode=ro", uri=True)
        stored = dict(con.execute("SELECT path, bpm FROM tracks WHERE bpm IS NOT NULL"))
        con.close()
    print(f"sample {len(sample)} tracks; {sum(str(p) in stored for p, _ in sample)} in DB", flush=True)

    def work(item):
        path, tag = item
        audio = onnx._load_mono(path)
        a11 = librosa.resample(audio, orig_sr=SAMPLE_RATE, target_sr=onnx.TEMPOCNN_SR)
        avg_e = np.mean(np.array(ess._predictor(a11)), axis=0)
        avg_o = np.mean(np.array(onnx._predictor(a11)), axis=0)
        from essentia.standard import OnsetRate
        ess_onsets = np.asarray(OnsetRate()(audio)[0])  # fresh instance: stateful
        lib_onsets = librosa.onset.onset_detect(y=audio, sr=SAMPLE_RATE, units="time", **OLD_ONSET_PARAMS)
        new_e = int(round(ess._pick_bpm(avg_e)[0]))
        new_o = int(round(onnx._pick_bpm(avg_o)[0]))
        return {
            "path": str(path), "tag": tag, "stored": stored.get(str(path)),
            "old_essentia": old_correct(old_weighted_pick(avg_e, lo, hi), old_onset_bpm(ess_onsets, lo, hi), lo),
            "old_onnx": old_correct(old_weighted_pick(avg_o, lo, hi), old_onset_bpm(lib_onsets, lo, hi), lo),
            "new_essentia": new_e, "new_onnx": new_o,
            "indep_essentia": independent_new_pick(avg_e, lo, hi),
            "indep_onnx": independent_new_pick(avg_o, lo, hi),
        }

    # end-to-end spot check: production detect() == the harness's new values
    for p, tag in sample[:5]:
        r = work((p, tag))
        assert ess.detect(str(p)) == r["new_essentia"] and onnx.detect(str(p)) == r["new_onnx"], p
    print("spot check: detect() == harness new values on 5 tracks (both backends)", flush=True)

    rows, errors, t0 = [], [], time.time()
    with ThreadPoolExecutor(4) as ex:
        futs = {ex.submit(work, it): it for it in sample}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                rows.append(f.result())
            except Exception as e:  # report, never drop silently
                errors.append((str(futs[f][0]), repr(e)))
            if i % 50 == 0:
                print(f"{i}/{len(sample)} {time.time() - t0:.0f}s", flush=True)

    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    print(f"\nscored {n}, errors {len(errors)}")
    for p, e in errors:
        print("  ERROR", p, e)

    for be in ("essentia", "onnx"):
        comparable = [r for r in rows if r[f"indep_{be}"] is not None]
        bad = [r for r in comparable if r[f"new_{be}"] != r[f"indep_{be}"]]
        print(f"check 1 [{be}]: production == independent 30+argmax on "
              f"{len(comparable) - len(bad)}/{len(comparable)} (fold-path tracks: {n - len(comparable)})")

    in_db = [r for r in rows if r["stored"] is not None]
    if in_db:
        same = sum(r["old_essentia"] == r["stored"] for r in in_db)
        print(f"check 2: inline old essentia pipeline == stored DB BPM on {same}/{len(in_db)}")

    print("\ncheck 3: octave-aware exact match vs filename tags")
    for k in ("old_essentia", "new_essentia", "old_onnx", "new_onnx"):
        print(f"  {k:13s} {sum(octave_match(r[k], r['tag']) for r in rows):4d}/{n}")
    for be in ("essentia", "onnx"):
        a = [octave_match(r[f"old_{be}"], r["tag"]) for r in rows]
        b = [octave_match(r[f"new_{be}"], r["tag"]) for r in rows]
        print(f"  {be}: new-only right {sum(y and not x for x, y in zip(a, b))}, "
              f"old-only right {sum(x and not y for x, y in zip(a, b))}")
    if in_db:
        st = sum(octave_match(r["stored"], r["tag"]) for r in in_db)
        nw = sum(octave_match(r["new_essentia"], r["tag"]) for r in in_db)
        ch = sum(r["stored"] != r["new_essentia"] for r in in_db)
        print(f"  stored DB labels {st}/{len(in_db)} -> new essentia {nw}/{len(in_db)}; "
              f"labels that change: {ch}/{len(in_db)}")
    agree = sum(r["new_essentia"] == r["new_onnx"] for r in rows)
    print(f"  new backends agree on {agree}/{n}")


if __name__ == "__main__":
    main()
