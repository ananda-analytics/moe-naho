# Preprocessing

This directory contains the full data pipeline for the MOE-NAHO audio dataset: Spotify scraping, vocal separation, mel-spectrogram feature extraction, and train/val/test splitting.

---

## Spotify Playlists

One playlist per target language, each containing ~100 songs.

| Language | Playlist |
|---|---|
| Jamaican Patois | [open.spotify.com/playlist/54AaUsgTHhmsdfhT5lMMdl](https://open.spotify.com/playlist/54AaUsgTHhmsdfhT5lMMdl) |
| Ghanaian Pidgin | [open.spotify.com/playlist/74Nm56ijqC9O9Z2qF3kC5X](https://open.spotify.com/playlist/74Nm56ijqC9O9Z2qF3kC5X) |
| American English | [open.spotify.com/playlist/4WjFFH3mIMD6EEpDmPZKc3](https://open.spotify.com/playlist/4WjFFH3mIMD6EEpDmPZKc3) |
| European Spanish | [open.spotify.com/playlist/38hpr6Usrjtey7IkdNHlaN](https://open.spotify.com/playlist/38hpr6Usrjtey7IkdNHlaN) |
| Chinese Mandarin | [open.spotify.com/playlist/76XEwiwfRRtg3QDeB2ttCD](https://open.spotify.com/playlist/76XEwiwfRRtg3QDeB2ttCD) |
| Indian Hindi | [open.spotify.com/playlist/4m9VYOmySJiM7wv14um6lZ](https://open.spotify.com/playlist/4m9VYOmySJiM7wv14um6lZ) |

---

## Pipeline Overview

```
Spotify playlists
      ↓  spotdl
Raw MP3s (per language folder)
      ↓  audio-separator
Isolated vocal tracks
      ↓  librosa
Center 120s segment → 10s clips → 1D waveform arrays
      ↓  librosa.feature.melspectrogram
Log-scaled mel-spectrograms (96 bins, 12kHz, hop=256, fft=512)
      ↓  sklearn
Stratified 60/20/20 train/val/test split
      ↓
language_dataset.npz
```

---

## Usage

**Step 1 — Download audio**

Songs must be downloaded manually using [spotdl](https://github.com/spotDL/spotify-downloader) into the `dataset/` directory, organized by language:

```
dataset/
├── english/
├── hindi/
├── mandarin/
├── patois/
├── pidgin/
└── spanish/
```

**Step 2 — Run the pipeline**

```bash
python preprocessing/scraping.py
```

This will:
- Separate vocals from instrumentals for every MP3 in each language folder
- Extract the center 120-second segment and split into 10-second clips
- Downsample to 12 kHz and compute log-scaled mel-spectrograms
- Stratify and split into train (60%), validation (20%), and test (20%) sets
- Save the processed dataset to `language_dataset.npz`

---

## Output Format

The pipeline saves a compressed NumPy archive with the following keys:

| Key | Shape | Description |
|---|---|---|
| `labels_inorder` | `(6,)` | Class names in one-hot encoding order (alphabetical) |
| `train_features` | `(3495, 469, 96)` | Training mel-spectrograms |
| `train_labels` | `(3495, 6)` | One-hot encoded training labels |
| `val_features` | `(1166, 469, 96)` | Validation mel-spectrograms |
| `val_labels` | `(1166, 6)` | One-hot encoded validation labels |
| `test_features` | `(1165, 469, 96)` | Test mel-spectrograms |
| `test_labels` | `(1165, 6)` | One-hot encoded test labels |

Load with:

```python
import numpy as np
data = np.load("language_dataset.npz", allow_pickle=True)
```

---

## Feature Extraction Details

| Parameter | Value |
|---|---|
| Original sample rate | 22,050 Hz |
| Downsampled rate | 12,000 Hz |
| Mel frequency bins | 96 |
| FFT window size | 512 |
| Hop length | 256 |
| Scaling | Log (dB, power-to-dB) |
| Input shape per sample | (469 timesteps, 96 features) |

Mel-spectrograms are transposed to `(timesteps, features)` for compatibility with recurrent architectures.

---

## Notes

- Vocal separation is computationally expensive. Expect several hours of runtime for the full dataset on CPU.
- Songs shorter than 2 minutes or producing fewer than 1 usable clip are skipped silently — check logs for per-file errors.
- Class balancing is applied after processing: the clip count of the smallest class (971, Hindi) is used as the target for all languages.