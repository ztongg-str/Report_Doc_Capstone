# 05 – Prompt for building the detection script

Copy everything inside the box below and paste it into an AI coding assistant (Claude, ChatGPT, Copilot…). You can also follow it yourself as a checklist.

The prompt contains everything needed, so the assistant doesn't need this project. If it can see the project folder, `final_model/detect.py` is a working reference implementation.

---

````text
Build a Python command-line script, detect_voice.py, that decides whether a speech
recording is a real human voice or AI-generated (fake).

## Method (fixed - do not change or re-learn anything)

Extract 3 acoustic features from the audio and compare each one with a frozen threshold.
Each rule votes AI or Human. If at least 2 of the 3 rules vote AI, the verdict is
"AI (fake)"; otherwise it is "Human (real)".

| Feature    | Votes AI if        | Threshold (exact)    |
|------------|--------------------|----------------------|
| lfcc1_std  | value >= threshold | 74.06718444824219    |
| lfcc2_mean | value <= threshold | 53.74476623535156    |
| mfcc6_std  | value >= threshold | 17.088768005371094   |

Store these rules in a model.json file next to the script and read them at start-up.
Never recompute the thresholds.

model.json:
{
  "name": "Human vs AI speech detector - 3-feature vote",
  "rules": [
    {"feature": "lfcc1_std",  "ai_if": ">=", "threshold": 74.06718444824219},
    {"feature": "lfcc2_mean", "ai_if": "<=", "threshold": 53.74476623535156},
    {"feature": "mfcc6_std",  "ai_if": ">=", "threshold": 17.088768005371094}
  ],
  "min_ai_votes": 2
}

## Feature extraction (must match EXACTLY, or the thresholds are invalid)

Libraries: librosa==0.11.0, numpy, scipy, soundfile.

1. Load:  y, _ = librosa.load(path, sr=16000, mono=True)
2. Trim:  y, _ = librosa.effects.trim(y, top_db=30)
3. MFCC:  mfcc = librosa.feature.mfcc(y=y, sr=16000, n_mfcc=20)   (all other args default)
          mfcc6_std = mfcc[5].std()          # row index 5 = 6th coefficient
4. LFCC:
   - Power spectrum: S = abs(librosa.stft(y, n_fft=512, win_length=400, hop_length=160))**2
   - Filterbank FB: 40 triangular filters with LINEARLY spaced edges from 0 to 8000 Hz,
     n_fft=512 (257 frequency bins):
         freqs = np.linspace(0, 8000, 257)
         pts   = np.linspace(0, 8000, 42)          # 40 filters -> 42 edge points
         for i in range(40):
             lo, c, hi = pts[i], pts[i+1], pts[i+2]
             FB[i] = np.maximum(0, np.minimum((freqs-lo)/(c-lo), (hi-freqs)/(hi-c)))
   - lfcc = scipy.fft.dct(librosa.power_to_db(FB @ S), type=2, axis=0, norm="ortho")
   - lfcc1_std  = lfcc[0].std()             # row index 0
   - lfcc2_mean = lfcc[1].mean()            # row index 1

Do NOT use: 20/64/128 filters, natural log instead of power_to_db, n_fft=2048,
or a mel filterbank for LFCC. These were tested and do not match the training data.

## Command line

  python detect_voice.py <file.wav | folder> [more files/folders ...] [--csv results.csv]

- A folder means: every .wav file inside it, sorted by name.
- Print the rules first, then one row per file:

  file                lfcc1_std  lfcc2_mean  mfcc6_std  AI votes  verdict
  01_independ.wav         85.65       47.18      19.27       3/3  AI (fake)
  independ01tong.wav      49.03       65.95      13.45       0/3  Human (real)

- Mark a 2/3 or 1/3 vote as a weak call, for example "AI (fake) - weak" (optional but
  recommended).
- With --csv, also save: file, the 3 feature values, the vote of each rule,
  ai_votes, verdict.

## Error handling

- A missing file or an empty folder: print a clear message and exit with a non-zero code.
- A file that cannot be decoded: report it in its row as "error: <reason>" and continue
  with the other files.
- Audio shorter than 1 second after trimming: report "too short" instead of a verdict.

## Code structure

- load_model(path) -> dict
- extract(path) -> {"lfcc1_std": float, "lfcc2_mean": float, "mfcc6_std": float}
- classify(features, model) -> (verdict, n_ai_votes, votes_per_rule)
- main() with argparse
- Build the filterbank once at module level, not once per file.
- Add a requirements.txt: librosa==0.11.0, numpy, scipy, soundfile.

## Acceptance tests (the script is correct only if these pass)

1. 01_independ.wav     -> lfcc1_std ~ 85.65, lfcc2_mean ~ 47.18, mfcc6_std ~ 19.27,
                          3/3 votes, "AI (fake)"
2. independ01tong.wav  -> lfcc1_std ~ 49.03, lfcc2_mean ~ 65.95, mfcc6_std ~ 13.45,
                          0/3 votes, "Human (real)"
   (Tolerance: +/- 0.05 on each feature.)
3. Unit test of the decision logic with made-up values:
   - (80, 50, 18) -> 3 votes -> AI
   - (80, 60, 10) -> 1 vote  -> Human
   - (74.06718444824219, 53.74476623535156, 10) -> 2 votes -> AI (boundaries are inclusive)
4. Running on a folder containing both files prints 2 rows in sorted order.

## Known limitations (print these in --help or the README, not in every run)

- Trained on 4 human speakers and 5 Google Gemini voices only.
- Bright or high-pitched real voices can be called AI.
- Treat the result as a hint, not proof.
````

---

## How to use it

1. Paste the prompt into your coding assistant.
2. Put the two test files in a folder next to the script. They are in `three_vs_ten_features/indepent/`.
3. Run the acceptance tests.
4. If test 1 or 2 fails, compare your `extract()` line by line with `final_model/detect.py`. The usual causes are a different filterbank, `n_fft`, or a missing trim step.

## Source of every value in the prompt

| Value | Source |
|---|---|
| Thresholds | `final_model/model.json` (learned once from all 100 clips with Youden's J) |
| Extraction settings | `final_model/detect.py`; checked against tong's 10 original WAVs |
| Expected test values | `final_model/README.md`, `three_vs_ten_features/independent_results/` |
| Why these 3 features | `02_STORY_how_we_got_here.md`, chapter 11 |
