"""Loading and cleaning waveforms."""
import librosa
import numpy as np
import soundfile as sf

from .config import CLIP_SAMPLES, SAMPLE_RATE


def load(source):
    """Read a file (path or file object) as mono float32 at SAMPLE_RATE."""
    wave, sr = sf.read(source, dtype="float32", always_2d=True)
    wave = wave.mean(axis=1)
    if sr != SAMPLE_RATE:
        wave = librosa.resample(wave, orig_sr=sr, target_sr=SAMPLE_RATE)
    return wave


def trim_silence(wave, top_db=30):
    """Cut leading and trailing silence. The corpora pad their clips very
    differently, and the model should not learn that."""
    if len(wave) == 0:
        return wave
    trimmed, _ = librosa.effects.trim(wave, top_db=top_db)
    return trimmed


def normalise(wave, target_rms=0.08):
    """Bring every clip to a similar level, since microphone gain says more
    about the recording setup than about the speaker's mood."""
    rms = float(np.sqrt(np.mean(wave**2))) if len(wave) else 0.0
    if rms < 1e-6:
        return wave
    wave = wave * (target_rms / rms)
    return np.clip(wave, -1.0, 1.0).astype(np.float32)


def fit_length(wave, length=CLIP_SAMPLES, offset=None):
    """Crop or zero-pad to exactly `length` samples. Centred unless an offset
    fraction between 0 and 1 is given."""
    offset = 0.5 if offset is None else offset
    extra = len(wave) - length
    if extra >= 0:
        start = int(extra * offset)
        return wave[start:start + length]
    left = int(-extra * offset)
    return np.pad(wave, (left, -extra - left))


def prepare(wave):
    return normalise(trim_silence(wave))
