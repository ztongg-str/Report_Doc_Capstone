# 01 – LOSO results, confusion matrices and the spec for the detection script

Last updated 2026-12-15. Use this file as the reference when you write or finalise the script that decides whether a recording is **Human (real)** or **AI (fake)**.

Related files in this folder:

- `02_STORY_how_we_got_here.md`: why the solution looks like this.
- `03_STATISTICS.md`: every statistic, explained.
- `04_QA_LOG.md`: questions and answers.

---

## 1. What LOSO is and why we use it

**Leave-one-speaker-out (LOSO)** tests the detector on voices it has never heard.

- The data has 4 human speakers (devit, limhak, meng, tong) and 5 AI voices (Gemini V1–V5).
- In each round, **1 human speaker and 1 AI voice are removed completely** from training.
- Thresholds are learned on the other 7 speakers, then tested on the 2 held-out speakers.
- 4 × 5 = **20 rounds**. Every test decision from every round is pooled: **450 decisions** (250 human, 200 AI).
  - Each human clip is tested 5 times (once per AI voice).
  - Each AI clip is tested 4 times (once per human speaker).

**Why not a random train/test split?** With a random split, clips from the same person land in both training and test. The model can then recognise *the person* instead of *human vs AI*, and the score looks better than it really is.

**Rule:** anything learned from data (direction, threshold, feature choice) is learned **inside the training part of each round only**. Nothing from the test speakers is used.

Code: `improved_model/common.py` → `speaker_folds()`, `run_speaker_cv()`. The same test is in `voice_features_decision.ipynb`, part 4.

---

## 2. How to read a confusion matrix

AI is the **positive** class.

|  | Predicted Human | Predicted AI |
|---|---|---|
| **Actually Human** | TN: correct | FP: false alarm (a real person called AI) |
| **Actually AI** | FN: miss (AI called human) | TP: correct |

| Metric | Formula | Meaning |
|---|---|---|
| Accuracy | (TP + TN) / all | How often it is right |
| Sensitivity (recall) | TP / (TP + FN) | Share of AI clips caught |
| Specificity | TN / (TN + FP) | Share of human clips cleared |
| Precision | TP / (TP + FP) | When it says AI, how often it is AI |
| Balanced accuracy | (Sensitivity + Specificity) / 2 | Fair score even when classes are unequal (250 vs 200 here) |

---

## 3. The three models compared (LOSO, 450 pooled decisions)

All three use the same method: one Youden-J threshold per feature and a majority vote (a tie counts as Human). Pause zeros are kept as 0. Only the feature list changes.

### 3.1 Confusion matrices

**10 features** (before duplicate removal)

|  | Pred Human | Pred AI |
|---|---|---|
| Real Human (250) | 200 (80%) | 50 (20%) |
| Real AI (200) | 11 (6%) | 189 (94%) |

**8 features** (after duplicate removal)

|  | Pred Human | Pred AI |
|---|---|---|
| Real Human (250) | 211 (84%) | 39 (16%) |
| Real AI (200) | 8 (4%) | 192 (96%) |

**3 features** (final model)

|  | Pred Human | Pred AI |
|---|---|---|
| Real Human (250) | **222 (89%)** | **28 (11%)** |
| Real AI (200) | **2 (1%)** | **198 (99%)** |

### 3.2 Summary metrics

| Model | Accuracy | Sensitivity | Specificity | Precision | Balanced acc. | In-sample bal. acc. |
|---|---|---|---|---|---|---|
| 10 features | 0.86 | 0.94 | 0.80 | 0.79 | 0.87 | 0.93 |
| 8 features | 0.90 | 0.96 | 0.84 | 0.83 | 0.90 | 0.97 |
| **3 features** | **0.93** | **0.99** | **0.89** | **0.88** | **0.94** | **0.98** |

"In-sample" means trained and tested on the same 100 clips. It is always too optimistic; the LOSO column is the number to report.

### 3.3 Accuracy per held-out speaker

| Speaker | 10 features | 8 features | 3 features |
|---|---|---|---|
| tong | 1.00 | 1.00 | 1.00 |
| devit | 0.92 | 1.00 | 1.00 |
| limhak | 0.64 | 0.68 | 0.94 |
| **meng** | **0.52** | **0.54** | **0.50** |
| Gemini V1 | 0.92 | 0.94 | 1.00 |
| Gemini V2 | 0.83 | 0.85 | 0.98 |
| Gemini V3 | 0.98 | 1.00 | 0.98 |
| Gemini V4 | 1.00 | 1.00 | 1.00 |
| Gemini V5 | 1.00 | 1.00 | 1.00 |

- **meng stays near 0.50 in every model.** Clips 21–25 are called AI in every round; clips 26–30 are always correct. Clips 21–25 have about twice the pitch and a much brighter spectrum, so they may be a different person. See `../three_vs_ten_features/LIMITATIONS.md`.
- **limhak improves the most with 3 features** (0.64 → 0.94), because the pause rules were calling limhak's normal pauses "AI".

### 3.4 Baselines

| Baseline | LOSO balanced accuracy |
|---|---|
| Best single feature, `lfcc1_std` alone | 0.89 |
| 3 features, logistic regression (notebook part 6) | accuracy 0.94 |
| 6 features, logistic regression (notebook part 6) | accuracy 0.94 |
| 6 features, threshold vote (notebook part 6) | accuracy 0.88 |
| **3 features, threshold vote (final)** | **0.94** (accuracy 0.93) |

Logistic regression is no better than the 3-feature vote, and the vote is easier to explain, so the vote is the final model.

---

## 4. The final rule for the script

Thresholds were learned once from all 100 clips and are **frozen** in `../final_model/model.json`. The script must not re-learn them.

| Feature | Says AI if | Threshold (exact) | Threshold (rounded) |
|---|---|---|---|
| `lfcc1_std` | value **≥** threshold | 74.06718444824219 | 74.07 |
| `lfcc2_mean` | value **≤** threshold | 53.74476623535156 | 53.74 |
| `mfcc6_std` | value **≥** threshold | 17.088768005371094 | 17.09 |

**Verdict:** count the AI votes.

- 2 or 3 AI votes → **AI (fake)**
- 0 or 1 AI votes → **Human (real)**

**Confidence wording** (suggested):

- 3/3 or 0/3 → clear call.
- 2/3 or 1/3 → weak call. Say so in the output.

---

## 5. Feature extraction recipe (must match exactly)

This recipe reproduces `features.csv` on tong's 10 original WAV files. If you change any setting, the thresholds stop being valid.

| Step | Setting |
|---|---|
| Load | `librosa.load(path, sr=16000, mono=True)` |
| Trim silence at start and end | `librosa.effects.trim(y, top_db=30)` |
| MFCC | `librosa.feature.mfcc(y=y, sr=16000, n_mfcc=20)` (librosa defaults otherwise) |
| `mfcc6_std` | standard deviation of MFCC row **index 5** (the 6th coefficient) |
| LFCC power spectrum | `abs(librosa.stft(y, n_fft=512, win_length=400, hop_length=160))**2` |
| LFCC filterbank | **40 linear triangular filters** from 0 to 8000 Hz, `n_fft = 512` |
| LFCC | `scipy.fft.dct(librosa.power_to_db(FB @ S), type=2, axis=0, norm="ortho")` |
| `lfcc1_std` | standard deviation of LFCC row **index 0** |
| `lfcc2_mean` | mean of LFCC row **index 1** |

Reference implementation: `../final_model/detect.py`, functions `_linear_filterbank()` and `extract()`.

Settings that were tried and **do not** match `features.csv` (don't use them): 20, 64 or 128 LFCC filters; natural log instead of `power_to_db`; `n_fft = 2048`.

---

## 6. What the script should take in and print

**Input:** one `.wav` file, or a folder of `.wav` files. Optional `--csv results.csv`.

**Output, per file:**

| Column | Example |
|---|---|
| file | `01_independ.wav` |
| lfcc1_std, lfcc2_mean, mfcc6_std | 85.65, 47.18, 19.27 |
| vote of each rule | AI / AI / AI |
| AI votes | 3/3 |
| verdict | AI (fake) |

**Expected results on the two independent test files** (`../three_vs_ten_features/indepent/`). Use these to check your script:

| File | lfcc1_std | lfcc2_mean | mfcc6_std | AI votes | Verdict |
|---|---|---|---|---|---|
| `01_independ.wav` | 85.65 | 47.18 | 19.27 | 3/3 | AI (fake) |
| `independ01tong.wav` | 49.03 | 65.95 | 13.45 | 0/3 | Human (real) |

**Install:** `pip install -r ../final_model/requirements.txt` (librosa 0.11.0, numpy, scipy, soundfile).

---

## 7. Checklist before trusting a result

- [ ] The audio is speech, longer than a few seconds, and not mostly silence.
- [ ] Extraction settings match section 5 exactly.
- [ ] Thresholds come from `model.json` and are not re-learned.
- [ ] A 2/3 or 1/3 vote is reported as a weak call.
- [ ] Remember the known blind spots:
  - bright or high-pitched real voices can be called AI;
  - the model only saw one AI system (Gemini);
  - a very clean studio recording can lean towards AI.
