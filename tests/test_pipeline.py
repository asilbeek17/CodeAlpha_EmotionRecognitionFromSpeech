import io

import numpy as np
import pytest
import soundfile as sf
import torch

from ser import audio, datasets, features, models, splits
from ser.config import CLIP_SAMPLES, EMOTIONS, MODEL_DIR, N_FOLDS, SAMPLE_RATE
from ser.metrics import scores


def tone(seconds, freq=220.0, sr=SAMPLE_RATE):
    t = np.arange(int(seconds * sr)) / sr
    return (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


@pytest.mark.parametrize("name, emotion, speaker", [
    ("03-01-05-01-02-01-12.wav", "angry", "ravdess_12"),
    ("03-01-02-01-01-01-03.wav", "neutral", "ravdess_03"),   # calm
    ("OAF_back_ps.wav", "surprised", "tess_OAF"),
    ("YAF_dog_fear.wav", "fearful", "tess_YAF"),
    ("OA_bite_neutral.wav", "neutral", "tess_OAF"),
    ("16a01Wa.wav", "angry", "emodb_16"),
])
def test_labels_come_from_file_names(name, emotion, speaker):
    clip = datasets.parse_filename(name)
    assert (clip.emotion, clip.speaker) == (emotion, speaker)


@pytest.mark.parametrize("name", ["16a01La.wav", "03-02-05-01-02-01-12.wav", "notes.wav"])
def test_unlabelled_or_unused_files_are_ignored(name):
    assert datasets.parse_filename(name) is None


def fake_corpus():
    clips = [datasets.Clip("", "happy", f"ravdess_{i:02d}", "ravdess") for i in range(1, 25)]
    emodb = ["03", "08", "09", "10", "11", "12", "13", "14", "15", "16"]
    clips += [datasets.Clip("", "sad", f"emodb_{i}", "emodb") for i in emodb]
    clips += [datasets.Clip("", "sad", f"tess_{i}", "tess") for i in ("OAF", "YAF")]
    return clips


def test_no_speaker_is_shared_between_splits():
    clips = fake_corpus()
    tested = []
    for fold in range(N_FOLDS):
        parts = splits.fold_indices(clips, fold)
        speakers = [{clips[i].speaker for i in part} for part in parts]
        assert not speakers[0] & speakers[1]
        assert not speakers[0] & speakers[2]
        assert not speakers[1] & speakers[2]
        assert sum(len(p) for p in parts) == len(clips)
        tested += [clips[i].speaker for i in parts[2]]
    # every acted-corpus speaker is tested exactly once, TESS never
    assert sorted(tested) == sorted(c.speaker for c in clips if c.corpus != "tess")


def test_loading_resamples_and_mixes_to_mono():
    stereo = np.stack([tone(1, sr=48_000), tone(1, sr=48_000)], axis=1)
    buffer = io.BytesIO()
    sf.write(buffer, stereo, 48_000, format="WAV")
    buffer.seek(0)
    wave = audio.load(buffer)
    assert wave.ndim == 1
    assert len(wave) == SAMPLE_RATE


@pytest.mark.parametrize("seconds", [0.7, 3.0, 5.0])
def test_feature_shape_does_not_depend_on_length(seconds):
    out = features.mfcc(audio.prepare(tone(seconds)))
    assert out.shape == (3, 40, CLIP_SAMPLES // 256 + 1)
    assert np.isfinite(out).all()


def test_volume_does_not_change_the_features():
    rng = np.random.default_rng(0)
    wave = tone(2) + 0.02 * rng.standard_normal(2 * SAMPLE_RATE).astype(np.float32)
    quiet = features.mfcc(audio.prepare(wave * 0.1))
    loud = features.mfcc(audio.prepare(wave))
    assert np.allclose(quiet, loud, atol=0.05)


@pytest.mark.parametrize("name", sorted(models.MODELS))
def test_models_return_one_score_per_emotion(name):
    model = models.build(name).eval()
    with torch.no_grad():
        assert model(torch.zeros(2, 3, 40, 188)).shape == (2, len(EMOTIONS))


def test_uar_is_not_fooled_by_class_imbalance():
    result = scores([0] * 9 + [1], [0] * 10)
    assert result["accuracy"] == pytest.approx(0.9)
    assert result["uar"] == pytest.approx(0.5)


trained = pytest.mark.skipif(not any(MODEL_DIR.glob("*/fold*.pt")), reason="no trained models")


@trained
def test_silence_is_rejected():
    from ser.predict import NoSpeechError, Recogniser
    with pytest.raises(NoSpeechError):
        Recogniser().predict(np.zeros(SAMPLE_RATE * 2, dtype=np.float32))


@trained
def test_probabilities_sum_to_one_and_long_audio_gets_a_timeline():
    from ser.predict import Recogniser
    rng = np.random.default_rng(0)
    wave = (0.05 * rng.standard_normal(SAMPLE_RATE * 9)).astype(np.float32)
    result = Recogniser().predict(wave)
    assert sum(result["probabilities"].values()) == pytest.approx(1, abs=1e-4)
    assert len(result["timeline"]) > 1
    assert result["timeline"][-1]["end"] == pytest.approx(9.0)
