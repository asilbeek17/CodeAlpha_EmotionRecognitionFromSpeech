"""Web demo.

    python -m app.server            then open http://127.0.0.1:8000
"""
import argparse
import io
import json

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ser import audio
from ser.config import REPORT_DIR, ROOT, SAMPLE_RATE
from ser.predict import NoSpeechError, Recogniser

STATIC = ROOT / "app" / "static"
SAMPLES = ROOT / "samples"
MAX_BYTES = 25 * 1024 * 1024
MAX_SECONDS = 120

app = FastAPI(title="Speech emotion recognition")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
app.mount("/samples", StaticFiles(directory=SAMPLES), name="samples")

_recogniser = None


def recogniser():
    global _recogniser
    if _recogniser is None:
        _recogniser = Recogniser()
    return _recogniser


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/info")
def info():
    results = REPORT_DIR / "results.json"
    return {
        "arch": recogniser().arch,
        "members": len(recogniser().members),
        "samples": sorted(p.name for p in SAMPLES.glob("*.wav")),
        "results": json.loads(results.read_text()) if results.exists() else None,
    }


@app.post("/api/predict")
def predict(file: UploadFile):
    raw = file.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "That file is over 25 MB. Use a shorter recording.")
    try:
        header = sf.info(io.BytesIO(raw))
        if header.duration > MAX_SECONDS:
            raise HTTPException(413, "Recordings can be at most two minutes long.")
        wave = audio.load(io.BytesIO(raw))
    except (sf.LibsndfileError, RuntimeError) as err:
        raise HTTPException(415, "Could not read that audio. Try a WAV or MP3 file.") from err

    try:
        result = recogniser().predict(wave)
    except NoSpeechError as err:
        raise HTTPException(422, str(err)) from err

    # thin the time axis so the response stays small
    mfcc = result.pop("mfcc")
    speech = np.flatnonzero(np.abs(mfcc).sum(axis=0))
    mfcc = mfcc[1:21, speech.min():speech.max() + 1]   # c0 is just loudness
    result["mfcc"] = np.round(np.clip(mfcc, -3, 3), 2).tolist()
    result["sample_rate"] = SAMPLE_RATE
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    recogniser()   # fail early if the models are missing
    print(f"Open http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
