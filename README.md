# Emotion recognition from speech

CodeAlpha machine learning internship, task 2.

Given a short recording, the model says whether the speaker sounds **neutral,
happy, sad, angry, fearful, disgusted or surprised**. It uses MFCC features and
neural networks written in PyTorch, and is trained on RAVDESS, TESS and EMO-DB
(4,694 clips, 36 speakers).

The main scores come from speakers the model **did not hear during
training**.

## Try it

You need Python 3.10 or newer (built and tested on 3.13). Trained models are included, so nothing has to be
downloaded or trained first.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m app.server               # then open http://127.0.0.1:8000
```

In the page you can record from the microphone, open an audio file, or click one
of the samples. It shows the probability of every emotion, a timeline for long
recordings and the MFCCs the model was given.

From the terminal:

```bash
python predict.py samples/*.wav
python predict.py my_interview.wav --timeline
python predict.py samples/happy_ravdess.wav --arch cnn_lstm --json
```

Measure it on your own voice: record files named `happy_1.wav`, `sad_1.wav` and
so on into a folder, then

```bash
python scripts/test_my_voice.py my_recordings/
```

Run the tests:

```bash
pytest
```

## Results

Five-fold cross-validation with speakers kept apart, seven classes (chance is
14%). UAR is the average recall over the emotions.

| Model | Accuracy | UAR | Macro F1 | Validation UAR |
|---|---|---|---|---|
| CNN | 65.4% | 65.2% ± 4.1% | 65.0% | 66.6% |
| CNN + LSTM | 63.8% | 63.6% ± 2.1% | 63.4% | 64.0% |
| LSTM | 55.0% | 54.2% ± 3.9% | 54.5% | 57.5% |
| SVM baseline | 54.0% | 52.5% ± 2.8% | 53.0% | - |

![model comparison](reports/model_comparison.png)

![confusion matrix](reports/confusion_matrix.png)

![training curves](reports/training_curves.png)

What these show:

* The CNN and the CNN + LSTM are effectively tied: the gap is smaller than the
  variation between folds. The CNN is the default because it scored higher on
  validation data, and it is also the smallest.
* Both beat the SVM baseline by more than 10 points. The plain LSTM barely does.
* **Sad** and **happy** are the weak spots (44% and 48% recall). Sad is often
  heard as neutral, and happy as angry or fearful.
* The CNN does better on EMO-DB (73% accuracy) than on RAVDESS (63%).

The test folds contain only RAVDESS and EMO-DB speakers. TESS has just two, so
it is used for training and for the cross-corpus experiment below. The app
averages the five fold models; the table scores them one at a time.

## Why not 99%?

Same CNN, same features, three ways of testing it:

| Test data | UAR |
|---|---|
| Random clips (the same people also appear in training) | 88.1% |
| New speakers, same data sets (the headline result) | 65.2% |
| A different data set altogether (train RAVDESS + EMO-DB, test TESS) | 47.2% |

A random split looks about 23 points better, yet says little about how the
model treats someone new. The last row is the closest to what happens with an
unfamiliar microphone and room, so expect your own recordings to be harder than
the headline number suggests. (The three rows train on somewhat different
amounts of data, so read the gaps as approximate.)

## Train it yourself

```bash
python scripts/download_data.py      # about 1.3 GB, needs git
python scripts/prepare_features.py   # about a minute
python scripts/train.py --model cnn
python scripts/train.py --model lstm
python scripts/train.py --model cnn_lstm
python scripts/baseline.py
python scripts/experiments.py
python scripts/report.py             # tables, figures, picks the default model
```

On a two-core CPU with no GPU, a fold takes roughly 4 to 12 minutes, so allow a
few hours for all three networks. `--folds 0` trains a single fold. Training
overwrites the files in `models/`. Results will differ by a point or two between
machines.

## Method

Audio is resampled to 16 kHz, trimmed, loudness-normalised and fixed to three
seconds. From it come 40 MFCCs with their first and second differences. Three
networks are compared (CNN, bidirectional LSTM with attention, CNN followed by
LSTM) against an SVM baseline. [docs/how_it_works.md](docs/how_it_works.md)
explains each step and the choices behind it.

## Project layout

```
ser/            the library: data, features, augmentation, models, training, inference
scripts/        download, features, training, baseline, experiments, report
app/            FastAPI server and the web page
models/         trained weights, five folds per network
reports/        metrics, figures and per-fold logs
samples/        a few clips to try
tests/          pytest suite
predict.py      command line prediction
```

## Limitations

* The voices are **actors** performing fixed sentences. Real emotion is usually
  quieter and more mixed.
* Only English and German. Other languages may work noticeably worse.
* Happy, angry, fearful and surprised are all high-energy and easy to confuse.
* A different microphone or a noisy room lowers accuracy.
* The output is a guess about how a voice sounds, not about what a person feels.
  It should not be used to make decisions about anyone.

## Data

| Set | Speakers | Licence | Official source |
|---|---|---|---|
| RAVDESS (speech) | 24 actors, English | CC BY-NC-SA 4.0 | https://zenodo.org/records/1188976 |
| TESS | 2 actresses, English | CC BY-NC-ND 4.0 | https://doi.org/10.5683/SP2/E8H2MF |
| EMO-DB | 10 actors, German | free for research | http://emodb.bilderbar.info |

These licences are non-commercial (RAVDESS, TESS), so the trained weights should
be treated as for study use only.

"Calm" (RAVDESS) is merged into neutral. "Boredom" (EMO-DB) is not used.

The download script fetches public GitHub copies of the three sets. If you use
files from the official sources instead, put them anywhere under `data/`: labels
are read from the file names.

On an Intel Mac, use Python 3.11 or 3.12, since newer PyTorch is not built for
that hardware.

## References

* Livingstone and Russo (2018). The Ryerson Audio-Visual Database of Emotional
  Speech and Song. *PLOS ONE* 13(5).
* Burkhardt et al. (2005). A database of German emotional speech. *Interspeech*.
* Dupuis and Pichora-Fuller (2010). Toronto Emotional Speech Set.
