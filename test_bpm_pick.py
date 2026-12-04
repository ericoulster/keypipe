"""BPM class labelling and peak picking (no model or audio needed).

TempoCNN's 256 output classes are the whole-number tempi 30..285
(Schreiber & Mueller, ISMIR 2018). These tests pin that mapping and the
in-range / half-time picking that sits on top of it.
"""

import numpy as np
import pytest

from keypipe.inference import BPMDetector


def make_detector(min_bpm=55, max_bpm=215):
    det = BPMDetector.__new__(BPMDetector)  # skip __init__: no essentia/model
    det._min_bpm, det._max_bpm = min_bpm, max_bpm
    return det


def one_hot(**bpm_to_prob):
    probs = np.zeros(BPMDetector.NUM_BINS)
    for key, p in bpm_to_prob.items():
        probs[int(key[1:]) - 30] = p  # keys like b171 -> class 141
    return probs


def test_classes_are_whole_numbers_30_to_285():
    bins = BPMDetector.BPM_BINS
    assert len(bins) == 256
    assert bins[0] == 30 and bins[-1] == 285
    assert np.all(np.diff(bins) == 1.0)


@pytest.mark.parametrize("bpm", [55, 120, 128, 170, 171, 174, 175, 215])
def test_peak_class_maps_to_exact_bpm(bpm):
    det = make_detector()
    probs = one_hot(**{f"b{bpm}": 0.8, f"b{bpm + 1}": 0.15, f"b{bpm - 1}": 0.05})
    tempo, conf = det._pick_bpm(probs)
    assert tempo == bpm  # neighbours never pull the answer off the peak
    assert conf == pytest.approx(0.8)


def test_out_of_range_peak_loses_to_in_range_class():
    det = make_detector()
    probs = one_hot(b230=0.6, b115=0.3)  # 230 is above max_bpm=215
    assert det._pick_bpm(probs) == (115.0, pytest.approx(0.3))


def test_half_time_folds_into_range_when_range_is_empty():
    det = make_detector()
    probs = one_hot(b40=1.0)  # all mass below min_bpm
    tempo, _ = det._pick_bpm(probs)
    assert tempo == 80.0


def test_detect_rounds_to_int(monkeypatch):
    det = make_detector()
    monkeypatch.setattr(det, "_load_mono", lambda path: np.zeros(10))
    monkeypatch.setattr(det, "_predict_bpm_raw", lambda audio: (171.0, 0.7))
    assert det.detect("x.wav") == 171
    assert det.detect_with_confidence("x.wav") == (171, 0.7)
