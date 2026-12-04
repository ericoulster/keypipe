"""
Audio inference pipeline for KeyPipe.

Handles:
- Audio file loading (multi-format support via librosa)
- CQT spectrogram extraction
- Model inference
- Key detection
- BPM detection (via librosa beat tracking)
"""

from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
import librosa

from .model import KeyNet, load_model
from .utils import index_to_camelot, load_audio_mono


# Audio preprocessing constants (from MusicalKeyCNN)
SAMPLE_RATE = 44100
N_BINS = 105
HOP_LENGTH = 8820
BINS_PER_OCTAVE = 24
FMIN = 65  # Hz

# KeyNet's three MaxPool2d(2) stages collapse the time axis; below ~8
# frames (~1.6 s) the last pool produces a zero-width output and the
# forward pass raises. Tile short clips up to this floor so samples,
# stems and loops get a (necessarily lower-confidence) key instead of a
# crash. Full tracks are far longer and never hit this path.
MIN_TIME_FRAMES = 16


class KeyDetector:
    """
    Musical key detector using KeyNet CNN.

    Usage:
        detector = KeyDetector('/path/to/keynet.pt', device='cuda')
        key = detector.detect('/path/to/song.mp3')
        print(key)  # e.g., '4A'
    """

    def __init__(
        self,
        model_path: Union[str, Path],
        device: str = 'cpu'
    ):
        """
        Initialize the key detector.

        Args:
            model_path: Path to the KeyNet model checkpoint (.pt file)
            device: 'cpu' or 'cuda' for GPU inference
        """
        self.device = torch.device(device)
        self.model = load_model(str(model_path), self.device)
        self.model.eval()

    def preprocess(self, audio_path: Union[str, Path]) -> torch.Tensor:
        """
        Load and preprocess audio file to CQT spectrogram.

        Args:
            audio_path: Path to audio file (mp3, wav, flac, etc.)

        Returns:
            Tensor of shape (1, 1, freq_bins, time_frames)
        """
        # Load audio (mono, resampled); tolerant of corrupt file headers
        waveform_np = load_audio_mono(audio_path, SAMPLE_RATE)
        return self._spec_tensor(waveform_np)

    def _spec_tensor(self, waveform_np: np.ndarray) -> torch.Tensor:
        """CQT log-spectrogram tensor for a mono waveform array."""
        cqt = librosa.cqt(
            waveform_np,
            sr=SAMPLE_RATE,
            hop_length=HOP_LENGTH,
            n_bins=N_BINS,
            bins_per_octave=BINS_PER_OCTAVE,
            fmin=FMIN
        )
        spec = np.log1p(np.abs(cqt))
        # Remove last two time frames (as in original MusicalKeyCNN)
        spec = spec[:, :-2] if spec.shape[1] > 2 else spec
        n_time = spec.shape[1]
        if n_time == 0:
            raise ValueError("audio too short to analyze (no spectrogram frames)")
        if n_time < MIN_TIME_FRAMES:
            # tile (not zero-pad): repeating the clip's content keeps a real
            # periodic signal for the CNN rather than injecting silence
            reps = -(-MIN_TIME_FRAMES // n_time)  # ceil division
            spec = np.tile(spec, (1, reps))[:, :MIN_TIME_FRAMES]
        spec_tensor = torch.tensor(spec, dtype=torch.float32)
        return spec_tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, freq, time)

    def _key_of_array(self, waveform_np: np.ndarray) -> tuple:
        """(camelot, confidence) for a mono waveform array."""
        spec = self._spec_tensor(waveform_np).to(self.device)
        with torch.no_grad():
            probs = torch.softmax(self.model(spec), dim=1)[0]
        idx = int(probs.argmax().cpu().item())
        return index_to_camelot(idx), float(probs[idx].cpu().item())

    def predict_index(self, spec_tensor: torch.Tensor) -> int:
        """
        Run model inference on preprocessed spectrogram.

        Args:
            spec_tensor: Preprocessed spectrogram tensor

        Returns:
            Predicted class index (0-23)
        """
        spec_tensor = spec_tensor.to(self.device)

        with torch.no_grad():
            outputs = self.model(spec_tensor)
            pred_idx = int(torch.argmax(outputs, dim=1).cpu().item())

        return pred_idx

    def detect(self, audio_path: Union[str, Path]) -> str:
        """
        Detect the musical key of an audio file.

        Args:
            audio_path: Path to audio file

        Returns:
            Camelot key string (e.g., '4A', '11B')
        """
        spec = self.preprocess(audio_path)
        pred_idx = self.predict_index(spec)
        return index_to_camelot(pred_idx)

    def detect_with_confidence(
        self,
        audio_path: Union[str, Path]
    ) -> tuple:
        """
        Detect key with confidence score.

        Args:
            audio_path: Path to audio file

        Returns:
            Tuple of (camelot_key, confidence)
        """
        spec = self.preprocess(audio_path)
        spec = spec.to(self.device)

        with torch.no_grad():
            outputs = self.model(spec)
            probs = torch.softmax(outputs, dim=1)
            pred_idx = int(torch.argmax(outputs, dim=1).cpu().item())
            confidence = float(probs[0, pred_idx].cpu().item())

        return index_to_camelot(pred_idx), confidence

    def detect_segments(
        self,
        audio_path: Union[str, Path],
        window_s: float = 30.0,
        hop_s: float = 15.0,
        conf_floor: float = 0.35,
        min_segment_s: float = 45.0,
    ) -> list:
        """Per-section key detection for tracks that modulate.

        Slides a window across the track, detects a key per window, then
        collapses the sequence into segments: weak windows (below
        ``conf_floor``) inherit the previous confident key, runs of the
        same key merge, and segments shorter than ``min_segment_s`` are
        absorbed into a neighbour - so breakdowns don't read as key
        changes. Returns a list of dicts with start_s/end_s/key/confidence.
        A single-key track yields one segment.
        """
        y = load_audio_mono(audio_path, SAMPLE_RATE)
        duration = len(y) / SAMPLE_RATE
        windows = []
        t = 0.0
        while t < duration:
            chunk = y[int(t * SAMPLE_RATE):int((t + window_s) * SAMPLE_RATE)]
            if len(chunk) < SAMPLE_RATE * 5:  # ignore a tiny trailing sliver
                break
            key, conf = self._key_of_array(chunk)
            windows.append((t, min(t + window_s, duration), key, conf))
            t += hop_s
        if not windows:
            return []
        return self._collapse_windows(windows, conf_floor, min_segment_s)

    @staticmethod
    def _collapse_windows(windows: list, conf_floor: float, min_segment_s: float) -> list:
        # weak windows inherit the last confident key (don't invent keys)
        cleaned = []
        last_key = None
        for start, end, key, conf in windows:
            if conf < conf_floor and last_key is not None:
                cleaned.append((start, end, last_key, conf))
            else:
                cleaned.append((start, end, key, conf))
                last_key = key

        # merge consecutive equal keys into runs
        runs = []
        for start, end, key, conf in cleaned:
            if runs and runs[-1]["key"] == key:
                runs[-1]["end_s"] = end
                runs[-1]["_confs"].append(conf)
            else:
                runs.append({"start_s": start, "end_s": end, "key": key, "_confs": [conf]})

        # absorb too-short runs into the longer adjacent run
        changed = True
        while changed and len(runs) > 1:
            changed = False
            for i, run in enumerate(runs):
                if run["end_s"] - run["start_s"] >= min_segment_s:
                    continue
                neighbours = [r for r in (runs[i - 1] if i > 0 else None,
                                          runs[i + 1] if i + 1 < len(runs) else None) if r]
                target = max(neighbours, key=lambda r: r["end_s"] - r["start_s"])
                target["start_s"] = min(target["start_s"], run["start_s"])
                target["end_s"] = max(target["end_s"], run["end_s"])
                target["_confs"].extend(run["_confs"])
                runs.pop(i)
                changed = True
                break

        # re-merge any now-adjacent equal keys, finalize confidence
        merged = []
        for run in runs:
            if merged and merged[-1]["key"] == run["key"]:
                merged[-1]["end_s"] = run["end_s"]
                merged[-1]["_confs"].extend(run["_confs"])
            else:
                merged.append(run)
        return [
            {
                "start_s": round(r["start_s"], 1),
                "end_s": round(r["end_s"], 1),
                "key": r["key"],
                "confidence": round(sum(r["_confs"]) / len(r["_confs"]), 3),
            }
            for r in merged
        ]


class BPMDetector:
    """
    BPM detector using TempoCNN.

    Uses essentia's TensorflowPredictTempoCNN with the deepsquare-k16 model.
    The CNN outputs per-patch probability distributions over 256 tempo
    classes; class i is exactly 30 + i BPM (30-285, Schreiber & Mueller,
    ISMIR 2018). We average the probabilities across patches and take the
    highest class inside the requested BPM range, as the paper does.

    Usage:
        detector = BPMDetector()
        bpm = detector.detect('/path/to/song.mp3')
        print(bpm)  # e.g., 128
    """

    TEMPOCNN_SR = 11025  # TempoCNN expects 11025 Hz input
    BPM_MIN_BIN = 30
    NUM_BINS = 256
    # Whole-number class labels 30..285. An earlier np.linspace(30, 286, 256)
    # stretched these by ~0.4% (+0.55 BPM at 171), which the removed onset
    # tiebreaker was compensating for (experiments/EXPERIMENT_LOG.md, 2026-12-01).
    BPM_BINS = BPM_MIN_BIN + np.arange(NUM_BINS, dtype=np.float64)

    def __init__(self, min_bpm: int = 55, max_bpm: int = 215):
        """
        Initialize the BPM detector.

        Args:
            min_bpm: Minimum expected BPM (default: 55)
            max_bpm: Maximum expected BPM (default: 215)
        """
        from essentia.standard import TensorflowPredictTempoCNN
        self._min_bpm = min_bpm
        self._max_bpm = max_bpm

        model_path = self._find_model()
        self._predictor = TensorflowPredictTempoCNN(graphFilename=str(model_path))
        self._available = True

    @staticmethod
    def _find_model() -> Path:
        """Find the TempoCNN model file."""
        candidates = [
            Path(__file__).parent.parent / 'models' / 'deepsquare-k16-3.pb',
            Path(__file__).parent / 'models' / 'deepsquare-k16-3.pb',
            Path.home() / '.keypipe' / 'deepsquare-k16-3.pb',
        ]
        for p in candidates:
            if p.exists():
                return p
        raise FileNotFoundError(
            'TempoCNN model not found. Place deepsquare-k16-3.pb in models/ '
            'or ~/.keypipe/'
        )

    @property
    def available(self) -> bool:
        """Check if BPM detection is available."""
        return self._available

    def _load_mono(self, audio_path: Union[str, Path]) -> np.ndarray:
        """Load audio as mono float32 at 44100 Hz (corrupt-header safe)."""
        return load_audio_mono(audio_path, SAMPLE_RATE)

    def _pick_bpm(self, probs: np.ndarray) -> tuple:
        """Pick the BPM from patch-averaged class probabilities.

        Takes the highest-probability class inside [min_bpm, max_bpm]
        (whole-number BPM). If no probability falls inside the range, the
        overall peak is doubled/halved into range (half- or double-time).

        Returns:
            (bpm, confidence) - bpm as a float (x.5 is possible after
            halving an odd class), confidence = that class's probability.
        """
        in_range = (self.BPM_BINS >= self._min_bpm) & (self.BPM_BINS <= self._max_bpm)
        masked = np.where(in_range, probs, 0.0)
        if masked.sum() > 0:
            idx = int(np.argmax(masked))
            return float(self.BPM_BINS[idx]), float(probs[idx])

        idx = int(np.argmax(probs))
        tempo, confidence = float(self.BPM_BINS[idx]), float(probs[idx])
        for mult in (2.0, 0.5, 4.0, 0.25):
            if self._min_bpm <= tempo * mult <= self._max_bpm:
                return tempo * mult, confidence
        return tempo, confidence

    def _predict_bpm_raw(self, audio_44k: np.ndarray) -> tuple:
        """Run TempoCNN over the whole track; return (bpm, confidence) unrounded."""
        audio_11k = librosa.resample(
            audio_44k, orig_sr=SAMPLE_RATE, target_sr=self.TEMPOCNN_SR
        )
        predictions = np.array(self._predictor(audio_11k))
        if predictions.size == 0:
            return 0.0, 0.0
        return self._pick_bpm(np.mean(predictions, axis=0))

    def detect(self, audio_path: Union[str, Path]) -> int:
        """
        Detect the BPM of an audio file.

        Args:
            audio_path: Path to audio file

        Returns:
            BPM as integer
        """
        bpm, _ = self.detect_with_confidence(audio_path)
        return bpm

    def detect_with_confidence(
        self,
        audio_path: Union[str, Path]
    ) -> tuple:
        """
        Detect BPM with confidence score.

        Args:
            audio_path: Path to audio file

        Returns:
            Tuple of (bpm, confidence)
        """
        audio = self._load_mono(audio_path)
        tempo, confidence = self._predict_bpm_raw(audio)
        return int(round(tempo)), confidence


def find_model_path(model_arg: Optional[str] = None) -> Path:
    """
    Find the model checkpoint file.

    Search order:
    1. Explicit model_arg if provided
    2. ./checkpoints/keynet.pt
    3. ../MusicalKeyCNN/checkpoints/keynet.pt
    4. ~/.keypipe/keynet.pt

    Args:
        model_arg: Explicitly specified model path

    Returns:
        Path to model file

    Raises:
        FileNotFoundError: If no model found
    """
    if model_arg:
        path = Path(model_arg)
        if path.exists():
            return path
        raise FileNotFoundError(f'Model not found: {model_arg}')

    # Search paths
    search_paths = [
        Path('./checkpoints/keynet.pt'),
        Path('./keynet.pt'),
        Path(__file__).parent / 'checkpoints' / 'keynet.pt',  # Inside package
        Path(__file__).parent.parent / 'MusicalKeyCNN' / 'checkpoints' / 'keynet.pt',
        Path.home() / '.keypipe' / 'keynet.pt',
    ]

    for path in search_paths:
        if path.exists():
            return path

    raise FileNotFoundError(
        'No model found. Please specify with --model or place keynet.pt in:\n'
        '  - ./checkpoints/keynet.pt\n'
        '  - ./keynet.pt\n'
        '  - ~/.keypipe/keynet.pt\n'
        'Or download from the MusicalKeyCNN repository.'
    )
