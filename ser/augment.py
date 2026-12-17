"""Data augmentation.

Waveform changes are applied once, when the feature cache is built. The
spectrogram masking is applied fresh to every training batch.
"""
import librosa
import numpy as np
import torch
from scipy.signal import fftconvolve, lfilter

from .config import SAMPLE_RATE


def change_speed(wave, rng):
    """Resampling shifts pitch and tempo together, which behaves a lot like
    hearing a different speaker."""
    rate = rng.choice([0.85, 0.9, 1.1, 1.15])
    return librosa.resample(wave, orig_sr=int(SAMPLE_RATE * rate), target_sr=SAMPLE_RATE)


def add_noise(wave, rng):
    snr_db = rng.uniform(12, 35)
    noise = rng.standard_normal(len(wave)).astype(np.float32)
    if rng.random() < 0.5:                      # low-pass: closer to room hum
        noise = lfilter([1.0], [1.0, -0.9], noise).astype(np.float32)
    power = np.mean(wave**2) / (10 ** (snr_db / 10))
    noise *= np.sqrt(power / (np.mean(noise**2) + 1e-12))
    return wave + noise


def add_reverb(wave, rng):
    """A crude room: exponentially decaying noise as the impulse response."""
    length = int(SAMPLE_RATE * rng.uniform(0.08, 0.35))
    ir = rng.standard_normal(length) * np.exp(-6.9 * np.arange(length) / length)
    ir *= rng.uniform(0.1, 0.4) / (np.abs(ir).max() + 1e-9)
    ir[0] = 1.0
    return fftconvolve(wave, ir)[: len(wave)].astype(np.float32)


def tilt(wave, rng):
    """Boost or cut high frequencies, as different microphones do."""
    a = rng.uniform(-0.6, 0.6)
    return lfilter([1.0, a], [1.0], wave).astype(np.float32)


def random_variant(wave, rng):
    wave = change_speed(wave, rng)
    if rng.random() < 0.5:
        wave = tilt(wave, rng)
    if rng.random() < 0.4:
        wave = add_reverb(wave, rng)
    if rng.random() < 0.7:
        wave = add_noise(wave, rng)
    return wave.astype(np.float32)


def spec_augment(batch, max_time=30, max_freq=6):
    """Zero out a random band of time steps and of coefficients in each
    example, then shift it a little in time."""
    batch = batch.clone()
    n, _, n_coef, frames = batch.shape
    for i in range(n):
        shift = int(torch.randint(-15, 16, (1,)))
        batch[i] = torch.roll(batch[i], shift, dims=-1)
        t = int(torch.randint(0, max_time + 1, (1,)))
        t0 = int(torch.randint(0, frames - t, (1,)))
        batch[i, :, :, t0:t0 + t] = 0
        f = int(torch.randint(0, max_freq + 1, (1,)))
        f0 = int(torch.randint(0, n_coef - f, (1,)))
        batch[i, :, f0:f0 + f, :] = 0
    return batch
