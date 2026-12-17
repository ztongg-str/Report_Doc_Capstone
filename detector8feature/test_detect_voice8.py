"""Acceptance tests for detect_voice8.py.  Run:  python -m pytest -q   (or  python test_detect_voice8.py)

Expected feature values come from three_vs_ten_features/independent_results/new_file_features.csv
(the extraction that reproduces features.csv on tong's original clips)."""
import os
import subprocess
import sys

import numpy as np
import soundfile as sf

import detect_voice8 as dv

HERE = os.path.dirname(os.path.abspath(__file__))
AUDIO = os.path.join(HERE, "test_audio")
SCRIPT = os.path.join(HERE, "detect_voice8.py")
MODEL = dv.load_model()

EXPECTED = {
    "01_independ.wav": dict(lfcc1_std=85.64717, lfcc2_mean=47.18247, mfcc6_std=19.27498,
                            syllable_rate=4.547214, spec_centroid_mean=1577.5322, f0_std=30.0512,
                            pause_mean=0.2752, silence_speech_ratio=0.133127),
    "independ01tong.wav": dict(lfcc1_std=49.03125, lfcc2_mean=65.95365, mfcc6_std=13.45363,
                               syllable_rate=4.118724, spec_centroid_mean=987.9932, f0_std=21.7397,
                               pause_mean=0.32, silence_speech_ratio=0.125523),
}


def _check(name, votes, verdict):
    f = dv.extract(os.path.join(AUDIO, name))
    for k, v in EXPECTED[name].items():
        tol = max(0.05, abs(v) * 0.001) if k not in ("pause_mean", "silence_speech_ratio", "syllable_rate") else 0.005
        assert abs(f[k] - v) <= tol, f"{name}: {k}={f[k]:.5f}, expected {v} +/- {tol}"
    got, n_ai, _ = dv.classify(f, MODEL)
    assert (n_ai, got) == (votes, verdict), (name, n_ai, got)


def test_1_ai_file():
    _check("01_independ.wav", 7, "AI (fake)")          # only f0_std votes Human


def test_2_human_file():
    _check("independ01tong.wav", 2, "Human (real)")    # only the 2 pause rules vote AI


def _feats(ai_mask):
    """Made-up values that sit just on the AI or Human side of every rule."""
    out = {}
    for r, ai in zip(MODEL["rules"], ai_mask):
        t, up = r["threshold"], r["ai_if"] == ">="
        out[r["feature"]] = t if ai else (t - 1 if up else t + 1)   # exactly t = AI (inclusive)
    return out


def test_3_decision_logic():
    for n in range(9):
        mask = [i < n for i in range(8)]
        got, n_ai, _ = dv.classify(_feats(mask), MODEL)
        assert n_ai == n
        assert got == ("AI (fake)" if n >= 5 else "Human (real)"), (n, got)   # 4-4 tie = Human
    assert dv.label("Human (real)", 4, MODEL).endswith("weak")
    assert dv.label("AI (fake)", 5, MODEL).endswith("weak")
    assert not dv.label("AI (fake)", 7, MODEL).endswith("weak")


def test_4_folder_sorted():
    out = subprocess.run([sys.executable, SCRIPT, AUDIO], capture_output=True, text=True, check=True).stdout
    rows = [l for l in out.splitlines() if l.endswith(("AI (fake)", "Human (real)"))]
    assert len(rows) == 2 and rows[0].startswith("01_independ.wav") and rows[1].startswith("independ01tong.wav"), out


def test_5_errors(tmp_path):
    assert subprocess.run([sys.executable, SCRIPT, str(tmp_path / "nope.wav")], capture_output=True).returncode != 0
    empty = tmp_path / "empty"; empty.mkdir()
    assert subprocess.run([sys.executable, SCRIPT, str(empty)], capture_output=True).returncode != 0
    (tmp_path / "bad.wav").write_bytes(b"not audio")
    sf.write(tmp_path / "short.wav", 0.5 * np.sin(np.arange(8000) / 5), 16000)   # 0.5 s
    out = subprocess.run([sys.executable, SCRIPT, str(tmp_path)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "error:" in out.stdout and "too short" in out.stdout, out.stdout


if __name__ == "__main__":
    import pathlib, tempfile
    test_1_ai_file(); test_2_human_file(); test_3_decision_logic(); test_4_folder_sorted()
    with tempfile.TemporaryDirectory() as d:
        test_5_errors(pathlib.Path(d))
    print("All acceptance tests passed.")
