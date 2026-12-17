"""Acceptance tests for detect_voice.py.  Run:  python -m pytest -q   (or  python test_detect_voice.py)"""
import os
import subprocess
import sys

import numpy as np
import soundfile as sf

import detect_voice as dv

HERE = os.path.dirname(os.path.abspath(__file__))
AUDIO = os.path.join(HERE, "test_audio")
MODEL = dv.load_model()
TOL = 0.05


def _check(name, expected, votes, verdict):
    f = dv.extract(os.path.join(AUDIO, name))
    for k, v in expected.items():
        assert abs(f[k] - v) <= TOL, f"{name}: {k}={f[k]:.4f}, expected {v} +/- {TOL}"
    got_verdict, n_ai, _ = dv.classify(f, MODEL)
    assert (n_ai, got_verdict) == (votes, verdict), (name, n_ai, got_verdict)


def test_1_ai_file():
    _check("01_independ.wav", {"lfcc1_std": 85.65, "lfcc2_mean": 47.18, "mfcc6_std": 19.27}, 3, "AI (fake)")


def test_2_human_file():
    _check("independ01tong.wav", {"lfcc1_std": 49.03, "lfcc2_mean": 65.95, "mfcc6_std": 13.45}, 0, "Human (real)")


def test_3_decision_logic():
    cases = [
        ((80, 50, 18), 3, "AI (fake)"),
        ((80, 60, 10), 1, "Human (real)"),
        ((74.06718444824219, 53.74476623535156, 10), 2, "AI (fake)"),  # inclusive boundaries
    ]
    for vals, n, verdict in cases:
        feats = dict(zip(dv.FEATURES, vals))
        got, n_ai, _ = dv.classify(feats, MODEL)
        assert (n_ai, got) == (n, verdict), (vals, n_ai, got)


def test_4_folder_sorted():
    out = subprocess.run([sys.executable, os.path.join(HERE, "detect_voice.py"), AUDIO],
                         capture_output=True, text=True, check=True).stdout
    rows = [l for l in out.splitlines() if l.endswith(("AI (fake)", "Human (real)"))]
    assert len(rows) == 2 and rows[0].startswith("01_independ.wav") and rows[1].startswith("independ01tong.wav"), out


def test_5_errors(tmp_path):
    script = os.path.join(HERE, "detect_voice.py")
    # missing file -> non-zero exit
    assert subprocess.run([sys.executable, script, str(tmp_path / "nope.wav")], capture_output=True).returncode != 0
    # empty folder -> non-zero exit
    empty = tmp_path / "empty"; empty.mkdir()
    assert subprocess.run([sys.executable, script, str(empty)], capture_output=True).returncode != 0
    # corrupt + too-short files are reported in their rows; run continues
    (tmp_path / "bad.wav").write_bytes(b"not audio")
    sf.write(tmp_path / "short.wav", 0.5 * np.sin(np.arange(8000) / 5), 16000)  # 0.5 s
    out = subprocess.run([sys.executable, script, str(tmp_path)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "error:" in out.stdout and "too short" in out.stdout, out.stdout


if __name__ == "__main__":
    import tempfile, pathlib
    test_1_ai_file(); test_2_human_file(); test_3_decision_logic(); test_4_folder_sorted()
    with tempfile.TemporaryDirectory() as d:
        test_5_errors(pathlib.Path(d))
    print("All acceptance tests passed.")
