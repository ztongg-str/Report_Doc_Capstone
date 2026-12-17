# 02 – The story: how we got to the final detector

Last updated 2026-12-15. This file tells the project as a journey: what we tried, what we found, and why each decision was made. The statistics are explained in detail in `03_STATISTICS.md`. The numbers for the script are in `01_LOSO_and_confusion_matrix.md`.

---

## The one-paragraph version

We wanted to tell real human speech from AI-generated speech using sounds we can measure and explain. We started from a long list of possible acoustic features and narrowed it to 14. We dropped 4 that were no better than guessing (14 → 10). We then removed 2 duplicate features (10 → 8). Finally, we tested every option on speakers the system had never heard, and found that just 3 cepstral features did best (0.94 balanced accuracy). The final detector calls a clip AI when at least 2 of those 3 features say so.

```
Acoustic_feature.md   5 groups of planned features
        ↓  extract
features.csv          100 clips × 101 numeric columns
        ↓  select
14 features
        ↓  drop the 4 that are no better than guessing
10 features
        ↓  drop the 2 duplicates (Spearman |r| ≥ 0.85)
 8 features
        ↓  test on unseen speakers (LOSO); keep the best
 3 features           lfcc1_std, lfcc2_mean, mfcc6_std  →  final detector
```

---

## Chapter 1 – The question

**Can simple, explainable acoustic measurements tell a real voice from an AI voice?**

We chose simple threshold rules over a black-box model for three reasons:

- **Small data.** 100 clips is too few for a complex model; it would memorise them.
- **Explainable.** Every decision can be read out, for example "lfcc1_std is 85.6, above 74.07, so this rule says AI".
- **A fair baseline.** If simple rules already work, that is a strong finding. If not, they are a baseline for more complex models later.

---

## Chapter 2 – The feature plan (`Acoustic_feature.md`)

The team listed 5 groups of features that might differ between human and AI speech:

| Group | Examples | Why it might work |
|---|---|---|
| 1. Pitch and intonation | mean F0, F0 std, F0 range, slope | AI may sound flatter or over-regular |
| 2. Silence and rhythm | pauses, silence ratio, speaking rate | AI reads at a fixed pace with planned pauses |
| 3. Voice quality | jitter, shimmer, HNR | Real voices have natural micro-irregularities |
| 4. Spectral | MFCC, LFCC, centroid, roll-off, bandwidth | Vocoders leave traces in the spectrum |
| 5. Articulation | formants, VOT, phoneme duration | Pronunciation details |

Groups 1–4 were extracted. **Group 5 was not extracted**; it needs phoneme alignment, which is harder.

---

## Chapter 3 – The data (`features.csv`)

- **100 clips:** 50 human and 50 AI.
- **Human:** 4 speakers. devit has 20 clips; limhak, meng and tong have 10 each.
- **AI:** Google Gemini, 5 voices (V1–V5), about 10 clips each.
- **101 numeric columns** per clip: pitch, pauses, voice quality, MFCC 1–20 (mean and std), LFCC 1–20 (mean and std), and spectral features.
- The speaker is read from the file name. There is no speaker column.

---

## Chapter 4 – From 101 columns to 14 features

The 14 features analysed are written in `feature_analysis.py`.

**What the project records:** only the list itself. No note says why these 14 were chosen.

**What the data suggests (reconstructed, not a recorded decision):**

- The 3 cepstral features (`lfcc1_std`, `lfcc2_mean`, `mfcc6_std`) are the **3 best columns out of all 101** by AUC (0.968, 0.951, 0.936).
- The other 11 cover feature groups 1–3 and the spectral group with one easy-to-explain feature each: pitch, pauses, rhythm, voice quality, centroid and bandwidth. Some of them are weak, but they cover the team's plan.
- Some strong columns were **not** included, for example mfcc10_std (0.914), lfcc4_std (0.903) and spec_rolloff_std (0.855).

> **To do for the team:** if the real reason is different (for example, each member was given one group), write it here.

---

## Chapter 5 – Step 1: test each feature alone (14 features)

For each feature we asked: **does it separate human from AI, and how strongly?** (`feature_analysis.py`)

- **ROC curve and AUC.** How well the feature ranks AI above human. 0.5 = guessing, 1.0 = perfect.
- **Mann-Whitney U test.** Is the difference real, or could it be chance?
- **Cliff's δ.** How big the difference is (effect size).
- **Benjamini-Hochberg (BH).** We tested 14 features at once, so the p-values are corrected for that.

**Decision rule:**

- AUC ≥ 0.75 → **Keep**
- Weaker but still significant → **Borderline**
- AUC near 0.5 and not significant → **Drop**

| Feature | AUC | BH p | Decision |
|---|---|---|---|
| lfcc1_std | 0.968 | < 0.001 | Keep |
| lfcc2_mean | 0.951 | < 0.001 | Keep |
| mfcc6_std | 0.936 | < 0.001 | Keep |
| spec_bandwidth_mean | 0.815 | < 0.001 | Keep |
| syllable_rate | 0.815 | < 0.001 | Keep |
| pause_mean | 0.785 | < 0.001 | Keep |
| pause_max | 0.772 | < 0.001 | Keep |
| silence_speech_ratio | 0.764 | < 0.001 | Keep |
| spec_centroid_mean | 0.755 | < 0.001 | Keep |
| f0_std | 0.667 | 0.006 | Borderline (kept) |
| hnr_mean | 0.593 | 0.139 | **Drop** |
| jitter_local | 0.569 | 0.255 | **Drop** |
| f0_range | 0.569 | 0.255 | **Drop** |
| shimmer_local | 0.561 | 0.296 | **Drop** |

---

## Chapter 6 – 14 → 10: drop the features that are no better than guessing

hnr_mean, jitter_local, f0_range and shimmer_local all have AUC between 0.56 and 0.59, which is close to a coin flip. None is significant after BH correction (p 0.14–0.30). Keeping them would add noise to the vote, so they were removed.

**Interesting finding:** the "voice quality" group (jitter, shimmer, HNR) was expected to work, because synthetic voices are often described as "too clean". In this data it did not: modern Gemini voices have human-like micro-irregularity.

---

## Chapter 7 – A problem appears: zero pauses

19 human clips have `pause_mean = 0`, but no AI clip does.

| Speaker | Clips with no pause |
|---|---|
| devit | 15 of 20 |
| limhak | 3 of 10 |
| tong | 1 of 10 |
| meng | 0 of 10 |
| AI (all voices) | 0 of 50 |

- **0 does not mean "a pause lasting 0 seconds".** It means the detector found no pause. All 19 clips have `n_pauses = 0`.
- The pause detector uses a 30 dB threshold relative to the loudest part. That fails on noisier recordings such as devit's.
- **Consequence:** the pause features partly learn "is this devit?" instead of "is this human?". A human who pauses normally (like limhak) then looks like AI.

This is the first warning that some features measure **the speaker or the recording** rather than **human vs AI**.

---

## Chapter 8 – 10 → 8: remove duplicate features

Two features that rise and fall together carry the same information. In a majority vote, that information would get **two votes**. We used the **Spearman rank correlation** and treated |r| ≥ 0.85 as a duplicate.

Duplicate pairs found:

| Pair | r |
|---|---|
| pause_mean – pause_max | 0.91 |
| spec_centroid_mean – spec_bandwidth_mean | 0.89 |
| lfcc2_mean – spec_bandwidth_mean | −0.86 |
| pause_max – silence_speech_ratio | 0.85 |

**Rule:** remove one feature per pair. Once a feature is removed, its other pairs no longer count.

- Removing **pause_max** solves both pause pairs. After it is gone, pause_mean vs silence_speech_ratio is only 0.77.
- Removing **spec_bandwidth_mean** solves both spectral pairs. After it is gone, lfcc2_mean vs spec_centroid_mean is only −0.71.

**Result: 8 features.** lfcc1_std, lfcc2_mean, mfcc6_std, syllable_rate, spec_centroid_mean, f0_std, pause_mean, silence_speech_ratio.

> **Mistake we made and fixed:** an early script removed pairs from strongest to weakest. It dropped spec_centroid_mean (r = 0.89) before it reached bandwidth, leaving 7 features. That was unnecessary, because removing bandwidth already solves both spectral pairs. A hand-written list also removed silence_speech_ratio, which was wrong too: its only strong partner was pause_max, which had already gone.

---

## Chapter 9 – Building the rules

Each feature gets **one threshold rule**:

1. **Direction** from the AUC: is AI higher or lower?
2. **Threshold** from **Youden's J** = sensitivity + specificity − 1. We pick the cut-off where J is largest, which weighs catching AI and clearing humans equally.
3. **Majority vote:** a clip is AI if more than half of the rules say AI. A tie counts as Human, because when unsure we don't accuse a real person.

---

## Chapter 10 – The honest test: LOSO

Up to here, every score was **in-sample**: the thresholds were learned and tested on the same 100 clips. That flatters the model.

**Leave-one-speaker-out:** hold out 1 human speaker and 1 AI voice, learn the thresholds on the other 7 speakers, and test on the 2 held out. Repeat for all 20 pairs (450 test decisions in total).

| Model | In-sample | LOSO (unseen speakers) |
|---|---|---|
| 10 features | 0.93 | 0.87 |
| 8 features | 0.97 | 0.90 |
| 3 features | 0.98 | **0.94** |

**The drop is a good sign.** It shows LOSO is doing its job: part of the in-sample score came from memorising the speakers. The LOSO number is the one we report.

---

## Chapter 11 – 8 → 3: choosing the best detector

This is a **different question** from duplicate removal. Duplicate removal asks *"which features repeat each other?"* This step asks *"which set detects best on new speakers?"*

What LOSO showed:

| Feature alone (LOSO bal. acc.) | Score |
|---|---|
| lfcc1_std | 0.89 |
| mfcc6_std | 0.85 |
| lfcc2_mean | 0.84 |
| syllable_rate | 0.72 |
| silence_speech_ratio | 0.71 |
| spec_centroid_mean | 0.69 |
| pause_mean | 0.68 |
| f0_std | 0.60 |

The 3 cepstral features are far ahead. The other 5 are weak on unseen speakers.

- **3-feature vote: 0.94.** Fewest false alarms (28) and fewest misses (2) of any model.
- **8-feature vote: 0.90.**
- In the notebook, a 6-feature vote (the 3 cepstral features plus syllable rate, centroid and f0_std) scored lower than the 3-feature vote: 0.88 vs 0.93 accuracy.
- Logistic regression did not beat the 3-feature vote (0.94 either way), so we kept the simpler, explainable rule.

**Final detector:** lfcc1_std ≥ 74.07, lfcc2_mean ≤ 53.74, mfcc6_std ≥ 17.09. AI if at least 2 of the 3 rules say AI. It is frozen in `final_model/`.

---

## Chapter 12 – Checking on new files

Two recordings that were never in the training data were classified without looking at their names:

| File | Votes | Verdict |
|---|---|---|
| `01_independ.wav` | 3 of 3 AI | AI (fake), correct |
| `independ01tong.wav` | 0 of 3 AI | Human (real), correct |

The extraction code was rebuilt and checked against tong's 10 original recordings. It matches `features.csv` (largest differences: 0.5 Hz on bandwidth, 0.05 on lfcc1_std).

---

## Chapter 13 – What still doesn't work

- **meng is right only half the time.** Clips 21–25 are called AI in every round. They have about twice the pitch of clips 26–30 and a brighter sound: they may be a different person.
- **The features partly measure voice brightness, not synthesis.** In this data every human voice is darker than every AI voice. A bright or high-pitched real voice can therefore be called AI.
- **Small and narrow data.** 4 human speakers and 1 AI system (Gemini).
- **The 3 features were chosen using all 100 clips**, so the 0.94 is slightly optimistic.

---

## Important questions

### Why did we end with 8 features, and not just the 3 strongest?

Because these are **two different steps that answer two different questions**.

- **Step A, duplicate removal (→ 8)** follows a fixed statistical rule (|Spearman r| ≥ 0.85, remove one per pair). It removes only *repeated* information. It never removes a feature for being weak. That rule leaves 8.
- **Step B, best detector (→ 3)** asks which features work best on new speakers. That is a performance question, answered by LOSO.

If we had jumped straight to the 3 strongest, we could not show that the other features were tested fairly. We also could not show that the 3 are the best *after* duplicates were handled. Reporting both steps, labelled separately, makes the method honest and repeatable.

### So why not use all 8 in the final detector?

On unseen speakers the 8-feature vote scores **0.90** and the 3-feature vote **0.94**. Three reasons:

1. **Equal votes.** In a majority vote, 5 weaker rules (0.60–0.72 alone) can outvote 3 strong ones (0.84–0.89).
2. **The pause rules partly learn speaker identity** (the zero-pause problem). They raise false alarms on humans who pause normally.
3. **Weaker rules don't add new information** beyond the 3 cepstral features. They add noise.

### Why not just one feature, `lfcc1_std`?

Alone it scores 0.89. The 3-feature vote scores 0.94. Each of the three makes different mistakes, so the vote cancels some of them out.

### Why did accuracy go down after LOSO? Is the model worse?

No. The model is the same; the **test is harder and more honest**. In-sample testing uses the same speakers for learning and testing, so the model can recognise the people. LOSO only tests on new people, which is the real use case.

### Why is a tie counted as Human?

Calling a real person "fake" is the more harmful mistake. When the rules disagree evenly, we don't accuse.

### Why did the voice-quality features (jitter, shimmer, HNR) fail?

Their AUC was 0.56–0.59, close to guessing. Modern TTS such as Gemini reproduces human-like micro-variation in pitch and amplitude, so these classic cues no longer separate the classes.

### Is 0.94 the accuracy we can expect in real life?

No. It is the best estimate for **new speakers who are similar to ours**, with audio from **Gemini**. Other AI tools, other microphones, or bright and high-pitched voices could score lower. Testing on new speakers and other AI tools is the next step.
