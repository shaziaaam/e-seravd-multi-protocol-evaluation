"""Preprocessing and MFCC feature extraction for E-SERAVD.

The function bodies here are identical to the preprocessing block shared
byte-for-byte across all four protocol notebooks, so anything that imports this
module (e.g. the MFCC pipeline figure) uses the exact features the models see.
"""
import numpy as np
import librosa

from config import (
    SR, DURATION, TARGET_DB, N_MFCC, N_MELS, N_FFT,
    FRAME_LENGTH, HOP_LENGTH, PRE_EMPHASIS, FMIN, FMAX, N_FRAMES,
)


def normalize_audio_peak(audio, target_db=TARGET_DB):
    """Peak-normalize a waveform to target_db (dBFS)."""
    peak = np.max(np.abs(audio))
    if peak < 1e-10:
        return audio
    target_peak = 10 ** (target_db / 20.0)
    return audio * (target_peak / peak)


def load_and_preprocess(audio_path, sr=SR, duration=DURATION):
    """Load -> resample to sr -> mono -> pad/truncate to duration -> peak-normalize."""
    audio, _ = librosa.load(str(audio_path), sr=sr, mono=True)
    target_length = int(sr * duration)
    if len(audio) >= target_length:
        audio = audio[:target_length]
    else:
        audio = np.pad(audio, (0, target_length - len(audio)), mode='constant')
    return normalize_audio_peak(audio)


def extract_mfcc(audio):
    """Pre-emphasis + Hamming window + band-limited (300-3000 Hz) MFCC, fixed (N_MFCC, N_FRAMES)."""
    audio_pe = np.append(audio[0], audio[1:] - PRE_EMPHASIS * audio[:-1])
    mfcc = librosa.feature.mfcc(
        y=audio_pe, sr=SR,
        n_mfcc=N_MFCC, n_mels=N_MELS, n_fft=N_FFT,
        hop_length=HOP_LENGTH, win_length=FRAME_LENGTH,
        window='hamming', fmin=FMIN, fmax=FMAX,
    )
    if mfcc.shape[1] < N_FRAMES:
        mfcc = np.pad(mfcc, ((0, 0), (0, N_FRAMES - mfcc.shape[1])), mode='constant')
    else:
        mfcc = mfcc[:, :N_FRAMES]
    return mfcc.astype(np.float32)


def time_stretch_audio(audio, rate):
    """Time-stretch then re-fit to the fixed clip length."""
    stretched = librosa.effects.time_stretch(audio, rate=rate)
    target_length = int(SR * DURATION)
    if len(stretched) >= target_length:
        stretched = stretched[:target_length]
    else:
        stretched = np.pad(stretched, (0, target_length - len(stretched)), mode='constant')
    return stretched
