"""
detect_voice.py - decide whether a speech recording is a real human voice or AI-generated.

Method (frozen): 3 acoustic features are compared with fixed thresholds read from
model.json. Each rule votes AI or Human; at least `min_ai_votes` AI votes (2 of 3)
gives the verdict "AI (fake)", otherwise "Human (real)". Nothing is re-learned here.

Usage:
    python detect_voice.py <file.wav | folder> [more files/folders ...] [--csv results.csv]
"""
import argparse
import csv
import json
import os
import sys

import librosa
import numpy as np
import scipy.fft

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model.json")
FEATURES = ("lfcc1_std", "lfcc2_mean", "mfcc6_std")

SR = 16000
N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 160
N_LFCC_FILTERS = 40
TOP_DB = 30
MIN_SECONDS = 1.0

LIMITATIONS = """\
known limitations:
  - Trained on 4 human speakers and 5 Google Gemini voices only; other AI voice
    generators may not be caught.
  - Bright or high-pitched real voices can be called AI.
  - Recording conditions (studio-clean audio, a different microphone) can push a
    real voice towards "AI".
  - Treat the result as a hint, not proof. A 2/3 or 1/3 vote is a weak call.
"""


class TooShortError(Exception):
    """Audio is shorter than MIN_SECONDS after silence trimming."""


# ---------------------------------------------------------------- model
def load_model(path=MODEL_PATH):
    """Read the frozen rules from model.json."""
    with open(path, encoding="utf-8") as fh:
        model = json.load(fh)
    for rule in model["rules"]:
        if rule["ai_if"] not in (">=", "<="):
            raise ValueError(f"Unknown rule direction in model.json: {rule['ai_if']!r}")
    return model


# ---------------------------------------------------------------- features
def _linear_filterbank(n_filt=N_LFCC_FILTERS, n_fft=N_FFT, sr=SR):
    """40 triangular filters with linearly spaced edges from 0 to sr/2."""
    freqs = np.linspace(0, sr / 2, 1 + n_fft // 2)       # 257 bins
    pts = np.linspace(0, sr / 2, n_filt + 2)             # 42 edge points
    fb = np.zeros((n_filt, len(freqs)))
    for i in range(n_filt):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.maximum(0, np.minimum((freqs - lo) / (c - lo), (hi - freqs) / (hi - c)))
    return fb


FB = _linear_filterbank()  # built once, at import time


def extract(path):
    """Return {"lfcc1_std", "lfcc2_mean", "mfcc6_std"} for one audio file."""
    y, _ = librosa.load(path, sr=SR, mono=True)
    y, _ = librosa.effects.trim(y, top_db=TOP_DB)
    if len(y) < MIN_SECONDS * SR:
        raise TooShortError(f"{len(y) / SR:.2f} s of audio after trimming")

    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20)
    S = np.abs(librosa.stft(y, n_fft=N_FFT, win_length=WIN_LENGTH, hop_length=HOP_LENGTH)) ** 2
    lfcc = scipy.fft.dct(librosa.power_to_db(FB @ S), type=2, axis=0, norm="ortho")
    return {
        "lfcc1_std": float(lfcc[0].std()),
        "lfcc2_mean": float(lfcc[1].mean()),
        "mfcc6_std": float(mfcc[5].std()),
    }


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


def label(verdict, n_ai, n_rules):
    """Add ' - weak' when the vote is not unanimous (e.g. 2/3 or 1/3)."""
    return verdict if n_ai in (0, n_rules) else f"{verdict} - weak"


# ---------------------------------------------------------------- CLI
def collect(inputs):
    """Expand folders into their .wav files (sorted by name). Exit on missing input."""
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
    """Return one result row for a file; errors are reported in the row."""
    n_rules = len(model["rules"])
    row = {"file": os.path.basename(path), **{k: None for k in FEATURES}}
    row.update({f"{r['feature']}_vote": "" for r in model["rules"]})
    try:
        feats = extract(path)
    except TooShortError:
        row.update(ai_votes="", verdict="too short")
        return row
    except Exception as exc:  # undecodable / corrupt file: keep going
        reason = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
        row.update(ai_votes="", verdict=f"error: {reason}")
        return row

    verdict, n_ai, votes = classify(feats, model)
    row.update(feats)
    row.update({f"{k}_vote": ("AI" if v else "Human") for k, v in votes.items()})
    row.update(ai_votes=f"{n_ai}/{n_rules}", verdict=label(verdict, n_ai, n_rules))
    return row


def print_table(rows, model):
    print("Rules (fixed, from model.json):")
    for r in model["rules"]:
        print(f"  {r['feature']:<11} votes AI if {r['ai_if']} {r['threshold']:.4f}")
    print(f"  Verdict = AI (fake) if at least {model['min_ai_votes']} of "
          f"{len(model['rules'])} rules vote AI\n")

    w = max(len("file"), *(len(r["file"]) for r in rows))
    print(f"{'file':<{w}}  lfcc1_std  lfcc2_mean  mfcc6_std  AI votes  verdict")
    fmt = lambda v, n: f"{v:>{n}.2f}" if v is not None else f"{'-':>{n}}"
    for r in rows:
        print(f"{r['file']:<{w}}  {fmt(r['lfcc1_std'], 9)}  {fmt(r['lfcc2_mean'], 10)}  "
              f"{fmt(r['mfcc6_std'], 9)}  {r['ai_votes']:>8}  {r['verdict']}")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Human vs AI speech detector (frozen 3-feature majority vote).",
        epilog=LIMITATIONS,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("inputs", nargs="+", help=".wav files and/or folders of .wav files")
    ap.add_argument("--csv", help="also save the results to this CSV file")
    args = ap.parse_args(argv)

    model = load_model()
    files = collect(args.inputs)
    rows = [analyse(fp, model) for fp in files]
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
