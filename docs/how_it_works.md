# How it works

## 1. From sound to numbers

A recording is mixed to mono, resampled to 16 kHz, trimmed of silence at both
ends, scaled to a fixed loudness and cut or padded to 3 seconds.

It is then turned into MFCCs:

1. Cut the signal into 25 ms frames, one every 16 ms.
2. Take the spectrum of each frame (FFT).
3. Group the frequencies into 64 mel bands, which are narrow at low pitch and
   wide at high pitch, roughly as we hear.
4. Take the logarithm, then a cosine transform, and keep 40 coefficients.

The first and second differences over time are stacked on top, giving an array
of shape 3 x 40 x 188. Each coefficient is normalised over the clip, which
removes much of the colour that a particular microphone adds.

## 2. The networks

* **CNN**: four convolution blocks over the MFCC "image", then average and
  maximum pooling over time.
* **LSTM**: a two layer bidirectional LSTM over the frames with attention
  pooling.
* **CNN + LSTM**: convolutions first, then an LSTM over what they found.

## 3. Training

* AdamW with a one-cycle learning rate, label smoothing, gradient clipping.
* Augmentation: speed change, added noise, synthetic reverb, tone tilt
  (before feature extraction), then time and frequency masking and mixup
  (during training).
* Class-balanced sampling. TESS clips are down-weighted because 2,800 of them
  come from just two speakers.
* The epoch with the best validation UAR is kept.

## 4. Evaluation

Speakers are divided into five groups. For each round one group is the test
set, another is used to pick the best epoch, and the rest are for training. So
every RAVDESS and EMO-DB speaker is tested once by a model that never heard
them.

**UAR** (unweighted average recall) is the recall of each emotion averaged with
equal weight, so a model cannot look good by favouring common classes.

The app averages the five models. Each one's output is first divided by a
"temperature" fitted on validation data so that the percentages are less
overconfident.

## Questions worth being able to answer

**Why not a random train/test split?** The network can recognise the voice and
recording session and use them as a shortcut. See the random split experiment
in the results.

**Why MFCCs and not the raw waveform?** They are compact and keep the shape of
the vocal tract and its movement. With only a few thousand clips, learning that
from raw audio is much harder.

**What do they throw away?** Most pitch information, which matters for emotion.
Adding pitch and energy contours would be a sensible next experiment.

**Why is "calm" merged into "neutral"?** They sound nearly the same, and only
RAVDESS has "calm".

**What would improve it most?** A pretrained speech model (wav2vec 2.0 or
HuBERT) in place of MFCCs, and more natural, non-acted recordings.
