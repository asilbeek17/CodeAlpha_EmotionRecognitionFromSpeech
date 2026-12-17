"""MFCC features."""
import librosa
import numpy as np

from .audio import fit_length
from .config import HOP_LENGTH, N_FFT, N_MELS, N_MFCC, SAMPLE_RATE, WIN_LENGTH


def mfcc(wave):
    """Return a (3, N_MFCC, frames) array: MFCCs, their first derivative and
    their second derivative.

    `wave` should already have been through audio.prepare(). Each coefficient
    is normalised over the frames that contain speech, which removes most of
    the fixed colouring added by a particular microphone or room. Padding is
    left at zero so that it looks the same for every clip.
    """
    voiced = len(wave)
    clip = fit_length(wave)
    base = librosa.feature.mfcc(
        y=clip, sr=SAMPLE_RATE, n_mfcc=N_MFCC, n_mels=N_MELS, n_fft=N_FFT,
        win_length=WIN_LENGTH, hop_length=HOP_LENGTH,
    )
    stack = np.stack([
        base,
        librosa.feature.delta(base),
        librosa.feature.delta(base, order=2),
    ])

    frames = stack.shape[-1]
    speech = np.ones(frames, dtype=bool)
    if voiced < len(clip):
        first = (len(clip) - voiced) // 2 // HOP_LENGTH
        last = min(frames, first + voiced // HOP_LENGTH + 1)
        speech[:] = False
        speech[first:last] = True

    mean = stack[..., speech].mean(axis=-1, keepdims=True)
    std = stack[..., speech].std(axis=-1, keepdims=True)
    stack = (stack - mean) / (std + 1e-5)
    stack[..., ~speech] = 0.0
    return stack.astype(np.float32)


def summary_vector(features, wave):
    """Fixed-length statistics for the classical baseline."""
    speech = np.abs(features).sum(axis=(0, 1)) > 0
    raw = librosa.feature.mfcc(
        y=wave, sr=SAMPLE_RATE, n_mfcc=N_MFCC, n_mels=N_MELS, n_fft=N_FFT,
        win_length=WIN_LENGTH, hop_length=HOP_LENGTH,
    )
    x = features[..., speech]
    return np.concatenate([
        raw.mean(axis=1), raw.std(axis=1),
        x[1:].std(axis=-1).ravel(),
        np.percentile(x[0], [10, 50, 90], axis=-1).ravel(),
        [len(wave) / SAMPLE_RATE],
    ]).astype(np.float32)
