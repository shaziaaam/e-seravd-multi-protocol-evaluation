"""Canonical configuration for the E-SERAVD multi-protocol evaluation.

These constants define the re-standardization pipeline and MFCC feature
extraction used by every experiment (E1-E8). The values are identical to the
inline configuration block shared across the four protocol notebooks; this
module is the single source imported by the figure tooling (e.g. the MFCC
pipeline figure) so figures provably use the model's exact feature settings.
"""
from pathlib import Path

# Reproducibility
SEED = 42

# Dataset location (Kaggle default; adjust for your environment)
DATASET_ROOT = Path(
    "/kaggle/input/datasets/ahmadnafibudianto/"
    "e-seravd-speech-emotion-recognition-av-dataset/"
    "E-SERAVD 1.1/E-SERAVD/02_Audio-Only"
)

# Audio re-standardization
SR        = 16000   # target sample rate (Hz)
DURATION  = 3.0     # target clip length (s)
TARGET_DB = -3.0    # peak-normalization target (dBFS)

# MFCC feature extraction
N_MFCC       = 20
N_MELS       = 24
N_FFT        = 512
FRAME_LENGTH = int(0.025 * SR)    # 25 ms window  = 400 samples
HOP_LENGTH   = int(0.0125 * SR)   # 12.5 ms hop   = 200 samples (50% overlap)
PRE_EMPHASIS = 0.95
FMIN         = 300                # speech band lower bound (Hz)
FMAX         = 3000               # speech band upper bound (Hz)
N_FRAMES     = 1 + int((SR * DURATION) // HOP_LENGTH)   # = 241

# Labels
EMOTION_FOLDERS = ['01_Angry', '02_Sad', '03_Neutral', '04_Happy']
EMOTION_MAP     = {name: idx for idx, name in enumerate(EMOTION_FOLDERS)}
EMOTION_NAMES   = ['Angry', 'Sad', 'Neutral', 'Happy']
N_CLASSES       = 4
FILMS = ['AADC', 'D1990', 'DHB', 'HA3', 'HSL', 'TAOL']

# Training
BATCH_SIZE              = 32
EPOCHS                  = 100
LEARNING_RATE           = 0.001
EARLY_STOPPING_PATIENCE = 15
VALIDATION_SPLIT        = 0.1
