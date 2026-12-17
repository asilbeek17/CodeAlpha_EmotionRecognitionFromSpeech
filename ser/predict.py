"""Inference with a trained ensemble."""
from pathlib import Path

import numpy as np
import torch

from . import audio, features, models
from .config import CLIP_SAMPLES, EMOTIONS, MODEL_DIR, SAMPLE_RATE

MIN_RMS = 0.003          # anything quieter is treated as silence
MIN_SPEECH_SECONDS = 0.4
MIN_WINDOW_SPEECH_SECONDS = 1.0   # stricter for timeline windows
UNSURE_BELOW = 0.40      # top probability under this is reported as uncertain


class NoSpeechError(ValueError):
    """The recording is silent or too short to judge."""


def default_arch(model_dir=MODEL_DIR):
    marker = Path(model_dir) / "best.txt"
    return marker.read_text().strip() if marker.exists() else "cnn"


class Recogniser:
    """Averages the probabilities of the five cross-validation models."""

    def __init__(self, arch=None, model_dir=MODEL_DIR):
        self.arch = arch or default_arch(model_dir)
        paths = sorted((Path(model_dir) / self.arch).glob("fold*.pt"))
        if not paths:
            raise FileNotFoundError(f"No trained models in {Path(model_dir) / self.arch}")

        self.members = []
        for path in paths:
            saved = torch.load(path, map_location="cpu", weights_only=True)
            model = models.build(saved["arch"])
            model.load_state_dict(saved["state"])
            self.members.append((model.eval(), saved["temperature"]))

    @torch.no_grad()
    def _probabilities(self, batch):
        x = torch.from_numpy(batch)
        return torch.stack([(m(x) / t).softmax(1) for m, t in self.members]).mean(0).numpy()

    @staticmethod
    def _features(wave, min_speech=MIN_SPEECH_SECONDS):
        if len(wave) == 0 or np.sqrt(np.mean(wave**2)) < MIN_RMS:
            raise NoSpeechError("The recording is silent. Check the microphone and try again.")
        clean = audio.prepare(wave)
        if len(clean) < min_speech * SAMPLE_RATE:
            raise NoSpeechError("Too little speech. Say a full sentence and try again.")
        return features.mfcc(clean)

    def predict(self, wave):
        """Classify a waveform sampled at SAMPLE_RATE.

        The networks see three seconds at a time, so longer recordings are
        split into overlapping windows whose probabilities are averaged.
        """
        mfcc = self._features(wave)
        windows = self.timeline(wave)
        if windows:
            probs = np.mean([list(w["probabilities"].values()) for w in windows], axis=0)
        else:
            probs = self._probabilities(mfcc[None])[0]

        result = self._describe(probs)
        result["duration"] = len(wave) / SAMPLE_RATE
        result["timeline"] = windows
        result["mfcc"] = mfcc[0]
        return result

    def timeline(self, wave, hop_seconds=1.5):
        """Predictions for successive windows. Silent windows are skipped.

        Recordings with only a few seconds between the first and last sound
        fit in a single window and get no timeline.
        """
        if len(audio.trim_silence(wave)) <= CLIP_SAMPLES * 1.25:
            return []
        hop = int(hop_seconds * SAMPLE_RATE)
        starts = list(range(0, len(wave) - CLIP_SAMPLES + 1, hop))
        if starts[-1] + CLIP_SAMPLES < len(wave):
            starts.append(len(wave) - CLIP_SAMPLES)

        kept, batch = [], []
        for start in starts:
            try:
                batch.append(self._features(wave[start:start + CLIP_SAMPLES],
                                            MIN_WINDOW_SPEECH_SECONDS))
            except NoSpeechError:
                continue
            kept.append(start)
        if not batch:
            return []

        out = []
        for start, probs in zip(kept, self._probabilities(np.stack(batch))):
            window = self._describe(probs)
            window["start"] = start / SAMPLE_RATE
            window["end"] = (start + CLIP_SAMPLES) / SAMPLE_RATE
            out.append(window)
        return out

    @staticmethod
    def _describe(probs):
        best = int(np.argmax(probs))
        return {
            "emotion": EMOTIONS[best],
            "confidence": float(probs[best]),
            "uncertain": bool(probs[best] < UNSURE_BELOW),
            "probabilities": {e: float(p) for e, p in zip(EMOTIONS, probs)},
        }
