from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

# The seven emotions that RAVDESS and TESS share. EMO-DB covers six of them
# (it has no "surprised").
EMOTIONS = ["neutral", "happy", "sad", "angry", "fearful", "disgust", "surprised"]

SAMPLE_RATE = 16_000
CLIP_SECONDS = 3.0
CLIP_SAMPLES = int(SAMPLE_RATE * CLIP_SECONDS)

N_MFCC = 40
N_MELS = 64
N_FFT = 512
WIN_LENGTH = 400     # 25 ms
HOP_LENGTH = 256     # 16 ms

SEED = 42
N_FOLDS = 5
