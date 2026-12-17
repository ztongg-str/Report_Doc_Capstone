"""
detect_voice8.py - decide whether a speech recording is a real human voice or AI-generated,
using the 8-feature majority vote (the feature set left after weak-feature and duplicate removal).

Method (frozen): 8 acoustic features are compared with fixed thresholds read from model.json.
Each rule votes AI or Human. At least `min_ai_votes` AI votes (5 of 8, so a 4-4 tie counts as
Human) gives "AI (fake)", otherwise "Human (real)". Nothing is re-learned here.

Usage:
    python detect_voice8.py <file.wav | folder> [more files/folders ...] [--csv results.csv]
"""
import argparse
import csv
import json
import os
import sys

import librosa
import numpy as np
import parselmouth
import scipy.fft
import scipy.signal

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model.json")
FEATURES = ("lfcc1_std", "lfcc2_mean", "mfcc6_std", "syllable_rate",
            "spec_centroid_mean", "f0_std", "pause_mean", "silence_speech_ratio")
SHORT = {"lfcc1_std": "lfcc1", "lfcc2_mean": "lfcc2", "mfcc6_std": "mfcc6",
         "syllable_rate": "syl", "spec_centroid_mean": "centroid", "f0_std": "f0",
         "pause_mean": "pause", "silence_speech_ratio": "sil/sp"}

SR = 16000
N_FFT, WIN_LENGTH, HOP_LENGTH = 512, 400, 160
N_LFCC_FILTERS = 40
TOP_DB = 30
MIN_PAUSE_S = 0.16
MIN_SECONDS = 1.0

LIMITATIONS = """\
known limitations:
  - Trained on 4 human speakers and 5 Google Gemini voices only; other AI voice
    generators may not be caught.
  - On unseen speakers this 8-feature vote scores lower than the 3-feature vote
    (balanced accuracy 0.90 vs 0.94; 39 vs 28 false alarms out of 250 human tests).
  - Pause features fail on noisy recordings: no detected pause is stored as 0,
    which pushes a real voice towards "Human" for some speakers and "AI" for others.
  - Bright or high-pitched real voices can be called AI.
  - Treat the result as a hint, not proof. A vote within 1 of the cut-off (4/8 or
    5/8) is marked as a weak call.
"""


class TooShortError(Exception):
    """Audio is shorter than MIN_SECONDS after silence trimming."""


# ---------------------------------------------------------------- model
def load_model(path=MODEL_PATH):
    with open(path, encoding="utf-8") as fh:
        model = json.load(fh)
    for rule in model["rules"]:
        if rule["ai_if"] not in (">=", "<="):
            raise ValueError(f"Unknown rule direction in model.json: {rule['ai_if']!r}")
    return model


# ---------------------------------------------------------------- features
def _linear_filterbank(n_filt=N_LFCC_FILTERS, n_fft=N_FFT, sr=SR):
    """40 triangular filters with linearly spaced edges from 0 to sr/2."""
    freqs = np.linspace(0, sr / 2, 1 + n_fft // 2)
    pts = np.linspace(0, sr / 2, n_filt + 2)
    fb = np.zeros((n_filt, len(freqs)))
    for i in range(n_filt):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.maximum(0, np.minimum((freqs - lo) / (c - lo), (hi - freqs) / (hi - c)))
    return fb


FB = _linear_filterbank()  # built once, at import time


def extract(path):
    """Return the 8 features for one audio file (same settings as the training data)."""
    y, _ = librosa.load(path, sr=SR, mono=True)
    y, _ = librosa.effects.trim(y, top_db=TOP_DB)
    if len(y) < MIN_SECONDS * SR:
        raise TooShortError(f"{len(y) / SR:.2f} s of audio after trimming")
    f = {}

    # cepstral + spectral
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20)
    f["mfcc6_std"] = mfcc[5].std()
    S = np.abs(librosa.stft(y, n_fft=N_FFT, win_length=WIN_LENGTH, hop_length=HOP_LENGTH)) ** 2
    lfcc = scipy.fft.dct(librosa.power_to_db(FB @ S), type=2, axis=0, norm="ortho")
    f["lfcc1_std"], f["lfcc2_mean"] = lfcc[0].std(), lfcc[1].mean()
    f["spec_centroid_mean"] = librosa.feature.spectral_centroid(y=y, sr=SR).mean()

    # pauses: gaps >= 0.16 s between non-silent intervals; none found -> 0 (as in training)
    iv = librosa.effects.split(y, top_db=TOP_DB)
    gaps = (iv[1:, 0] - iv[:-1, 1]) / SR
    pauses = gaps[gaps >= MIN_PAUSE_S]
    speech = ((iv[:, 1] - iv[:, 0]) / SR).sum()
    f["pause_mean"] = pauses.mean() if len(pauses) else 0.0
    f["silence_speech_ratio"] = pauses.sum() / speech if len(pauses) else 0.0

    # syllable rate: peaks of the smoothed, max-normalised RMS envelope per second of speech
    e = librosa.feature.rms(y=y, frame_length=400, hop_length=160)[0]
    e = np.convolve(e, np.ones(5) / 5, mode="same")
    e = e / e.max()
    f["syllable_rate"] = len(scipy.signal.find_peaks(e, height=0.1, distance=12)[0]) / speech

    # pitch variation: Praat, 75-500 Hz, voiced frames only
    f0 = parselmouth.Sound(y, SR).to_pitch(pitch_floor=75, pitch_ceiling=500).selected_array["frequency"]
    voiced = f0[f0 > 0]
    if len(voiced) < 2:
        raise ValueError("no voiced speech found (pitch could not be measured)")
    f["f0_std"] = np.std(voiced)

    return {k: float(f[k]) for k in FEATURES}


# ---------------------------------------------------------------- decision
def _votes_ai(value, rule):
    if rule["ai_if"] == ">=":
        return value >= rule["threshold"]
    return value <= rule["threshold"]


def classify(features, model):
    """Return (verdict, n_ai_votes, {feature: True if it voted AI})."""
    votes = {r["feature"]: bool(_votes_ai(features[r["feature"]], r)) for r in model["rules"]}
    n_ai = sum(votes.values())
    verdict = "AI (fake)" if n_ai >= model["min_ai_votes"] else "Human (real)"
    return verdict, n_ai, votes


def label(verdict, n_ai, model):
    """Mark the call as weak when the vote is within 1 of the cut-off (4/8 or 5/8)."""
    k = model["min_ai_votes"]
    return f"{verdict} - weak" if n_ai in (k - 1, k) else verdict


# ---------------------------------------------------------------- CLI
def collect(inputs):
    files = []
    for p in inputs:
        if os.path.isdir(p):
            wavs = sorted(f for f in os.listdir(p) if f.lower().endswith(".wav"))
            if not wavs:
                sys.exit(f"error: folder has no .wav files: {p}")
            files += [os.path.join(p, f) for f in wavs]
        elif os.path.isfile(p):
            files.append(p)
        else:
            sys.exit(f"error: file or folder not found: {p}")
    return files


def analyse(path, model):
    n_rules = len(model["rules"])
    row = {"file": os.path.basename(path), **{k: None for k in FEATURES}}
    row.update({f"{r['feature']}_vote": "" for r in model["rules"]})
    try:
        feats = extract(path)
    except TooShortError:
        row.update(ai_votes="", verdict="too short")
        return row
    except Exception as exc:  # undecodable / corrupt file: keep going
        msg = str(exc).strip()
        row.update(ai_votes="", verdict=f"error: {msg.splitlines()[0] if msg else type(exc).__name__}")
        return row

    verdict, n_ai, votes = classify(feats, model)
    row.update(feats)
    row.update({f"{k}_vote": ("AI" if v else "Human") for k, v in votes.items()})
    row.update(ai_votes=f"{n_ai}/{n_rules}", verdict=label(verdict, n_ai, model))
    return row


def print_table(rows, model):
    print("Rules (fixed, from model.json):")
    for r in model["rules"]:
        print(f"  {r['feature']:<21} votes AI if {r['ai_if']} {r['threshold']:.4f}")
    print(f"  Verdict = AI (fake) if at least {model['min_ai_votes']} of "
          f"{len(model['rules'])} rules vote AI (a 4-4 tie = Human)\n")

    w = max(len("file"), *(len(r["file"]) for r in rows))
    widths = {k: max(len(SHORT[k]), 8) for k in FEATURES}
    print(f"{'file':<{w}}  " + "  ".join(f"{SHORT[k]:>{widths[k]}}" for k in FEATURES)
          + "  AI votes  verdict")
    for r in rows:
        cells = []
        for k in FEATURES:
            v = r[k]
            dec = 1 if k == "spec_centroid_mean" else 3 if k in ("pause_mean", "silence_speech_ratio") else 2
            cells.append(f"{v:>{widths[k]}.{dec}f}" if v is not None else f"{'-':>{widths[k]}}")
        print(f"{r['file']:<{w}}  " + "  ".join(cells) + f"  {r['ai_votes']:>8}  {r['verdict']}")
    print("\n(" + ", ".join(f"{SHORT[k]} = {k}" for k in FEATURES) + ")")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Human vs AI speech detector (frozen 8-feature majority vote).",
        epilog=LIMITATIONS,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("inputs", nargs="+", help=".wav files and/or folders of .wav files")
    ap.add_argument("--csv", help="also save the results to this CSV file")
    args = ap.parse_args(argv)

    model = load_model()
    rows = [analyse(fp, model) for fp in collect(args.inputs)]
    print_table(rows, model)

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        print(f"\nSaved {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
