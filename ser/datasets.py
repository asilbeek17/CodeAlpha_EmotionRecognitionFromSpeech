"""Find audio files and read their labels from the file names.

All three corpora encode the emotion and the speaker in the file name, so the
folder layout does not matter. Drop the files anywhere under data/.
"""
import re
from dataclasses import dataclass
from pathlib import Path

from .config import DATA_DIR, EMOTIONS


@dataclass(frozen=True)
class Clip:
    path: str
    emotion: str
    speaker: str     # unique across corpora, e.g. "ravdess_07"
    corpus: str

    @property
    def label(self):
        return EMOTIONS.index(self.emotion)


# modality-channel-emotion-intensity-statement-repetition-actor
RAVDESS_NAME = re.compile(r"^03-01-(\d\d)-\d\d-\d\d-\d\d-(\d\d)\.wav$", re.I)
# "calm" is folded into neutral: the two are very close and the other corpora
# have no calm class.
RAVDESS_CODES = {
    "01": "neutral", "02": "neutral", "03": "happy", "04": "sad",
    "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised",
}

# OAF_back_angry.wav   ("ps" = pleasant surprise). One file in the official
# release is misnamed "OA_bite_neutral.wav", hence the optional F.
TESS_NAME = re.compile(r"^(OAF?|YAF)_[a-z]+_([a-z]+)\.wav$", re.I)
TESS_CODES = {
    "neutral": "neutral", "happy": "happy", "sad": "sad", "angry": "angry",
    "fear": "fearful", "disgust": "disgust", "ps": "surprised",
}

# 16a01Wa.wav: speaker, sentence, emotion (German initials), version
EMODB_NAME = re.compile(r"^(\d\d)[ab]\d\d([WLEAFTN])[a-z]\.wav$")
# L (boredom) has no counterpart in the other two sets, so it is skipped.
EMODB_CODES = {
    "N": "neutral", "F": "happy", "T": "sad",
    "W": "angry", "A": "fearful", "E": "disgust",
}


def parse_filename(path):
    """Return a Clip for a recognised file name, otherwise None."""
    path = Path(path)
    name = path.name

    if m := RAVDESS_NAME.match(name):
        code, actor = m.groups()
        if code in RAVDESS_CODES:
            return Clip(str(path), RAVDESS_CODES[code], f"ravdess_{actor}", "ravdess")

    if m := TESS_NAME.match(name):
        who, code = m.groups()
        if code.lower() in TESS_CODES:
            who = "YAF" if who.upper() == "YAF" else "OAF"
            return Clip(str(path), TESS_CODES[code.lower()], f"tess_{who}", "tess")

    if m := EMODB_NAME.match(name):
        speaker, code = m.groups()
        if code in EMODB_CODES:
            return Clip(str(path), EMODB_CODES[code], f"emodb_{speaker}", "emodb")

    return None


def scan(data_dir=DATA_DIR):
    """All labelled clips under data_dir, sorted so runs are repeatable."""
    seen = {}
    # Path.rglob does not follow a symlinked data/ folder unless it is resolved.
    for path in sorted(Path(data_dir).resolve().rglob("*.wav")):
        clip = parse_filename(path)
        # several mirrors ship the same files twice in different folders
        if clip and path.name not in seen:
            seen[path.name] = clip
    return sorted(seen.values(), key=lambda c: (c.corpus, Path(c.path).name))
