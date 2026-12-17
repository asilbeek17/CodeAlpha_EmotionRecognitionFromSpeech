import io

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.server import SAMPLES, app
from ser.config import MODEL_DIR

pytestmark = pytest.mark.skipif(not any(MODEL_DIR.glob("*/fold*.pt")), reason="no trained models")
client = TestClient(app)


def post(payload):
    return client.post("/api/predict", files={"file": ("clip.wav", payload, "audio/wav")})


def test_page_and_info_load():
    assert client.get("/").status_code == 200
    assert client.get("/api/info").json()["members"] == 5


def test_sample_is_classified():
    response = post((SAMPLES / "angry_ravdess.wav").read_bytes())
    assert response.status_code == 200
    body = response.json()
    assert body["emotion"] in body["probabilities"]
    assert len(body["mfcc"]) == 20


def test_bad_input_gets_a_readable_error():
    assert post(b"this is not audio").status_code == 415

    silent = io.BytesIO()
    sf.write(silent, np.zeros(16_000), 16_000, format="WAV")
    response = post(silent.getvalue())
    assert response.status_code == 422
    assert "silent" in response.json()["detail"]
