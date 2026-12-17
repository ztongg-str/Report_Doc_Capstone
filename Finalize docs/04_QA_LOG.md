# 04 – Question and answer log

Started 2026-12-15. Add new questions at the bottom with the next number.

Earlier questions Q1–Q9 (2026-12-04 to 2026-12-07) are in `../three_vs_ten_features/QA_LOG.md`. That log covers FN/TN, the negative correlations and the duplicate-removal correction. This log continues from Q10.

---

## Q10. After LOSO we have thresholds and we narrowed down to 8 features. What are they?

Duplicate removal (|Spearman r| ≥ 0.85) removes only **pause_max** and **spec_bandwidth_mean**, which leaves 8. Thresholds were learned from all 100 clips with Youden's J:

| # | Feature | Says AI if | Threshold | AUC |
|---|---|---|---|---|
| 1 | lfcc1_std | ≥ | 74.07 | 0.968 |
| 2 | lfcc2_mean | ≤ | 53.74 | 0.951 |
| 3 | mfcc6_std | ≥ | 17.09 | 0.936 |
| 4 | syllable_rate | ≥ | 4.53 syll/s | 0.815 |
| 5 | spec_centroid_mean | ≥ | 1421.9 Hz | 0.755 |
| 6 | f0_std | ≥ | 33.31 Hz | 0.667 |
| 7 | pause_mean | ≥ | 0.256 s | 0.79 |
| 8 | silence_speech_ratio | ≥ | 0.061 | 0.764 |

- **Decision:** AI if at least 5 of 8 rules say AI. A 4–4 tie counts as Human.
- **LOSO balanced accuracy:** 0.90 (FP 39, FN 8 out of 450 decisions).
- **If clips with no pause are treated as missing instead of 0:**
  - pause_mean ≥ 0.405 s;
  - silence_speech_ratio ≥ 0.141;
  - balanced accuracy 0.91 (FP 17, FN 21).

The final detector is a later, separate step that uses only features 1–3 (0.94).

---

## Q11. What statistics are we using?

| Statistic | What it does |
|---|---|
| ROC curve and AUC | Ranks each feature and decides whether higher or lower values point to AI |
| Mann-Whitney U, Cliff's δ, Benjamini-Hochberg | Step 1 checks: is the AI vs Human difference real (U test), how big is it (δ), and p-values corrected for testing 14 features |
| Spearman rank correlation, \|r\| ≥ 0.85 | Finds duplicate features |
| Youden's J (sensitivity + specificity − 1) | Picks each feature's threshold |
| Majority vote | Combines the rules into one verdict |
| Leave-one-speaker-out (LOSO) | The honest test: hold out 1 human speaker and 1 AI voice, train on the rest, repeat for all 20 pairs |
| Confusion-matrix metrics, mainly balanced accuracy | Reports how well it works |

Full explanation with formulas, examples and our numbers: `03_STATISTICS.md`.

---

## Q12. What does `voice_features_decision.ipynb` show?

- The root copy and `LOSO/voice_features_decision.ipynb` have the **same code**; only the saved outputs differ.
- **It never tests the 8-feature set.** It drops all three pause features (many zeros, and duplicates of each other), keeps spec_centroid_mean instead of bandwidth, and compares **3 vs 6 features**.
- **LOSO confusion matrix for the 3-feature model:** TN 222, FP 28, FN 2, TP 198.
  - Accuracy 0.933, sensitivity 0.99, specificity 0.888.
- **3 vs 6 features:**
  - Threshold vote: 0.933 vs 0.876.
  - Logistic regression: 0.94 for both.
- **Final rule:** lfcc1_std ≥ 74.0672, lfcc2_mean ≤ 53.7448, mfcc6_std ≥ 17.0888; AI if at least 2 of 3.
- **Weak spot:** meng (specificity 0.50 in every round).

**How it fits with the 8-feature list:** the notebook goes 10 → 6 → 3 by also dropping the pause features. The later, agreed method separates the two steps: duplicate removal (10 → 8), then best detector (8 → 3). Both routes end with the same 3 features.

---

## Q13. We go from features.csv → Acoustic_feature.md → 14 features → 8. How do we get from 14 to 10?

Step 1 tested each of the 14 features alone. The rule was:

- AUC ≥ 0.75 → **Keep**
- Weaker but still significant → **Borderline**
- AUC near 0.5 and not significant → **Drop**

| Dropped | AUC | BH p |
|---|---|---|
| hnr_mean | 0.593 | 0.139 |
| jitter_local | 0.569 | 0.255 |
| f0_range | 0.569 | 0.255 |
| shimmer_local | 0.561 | 0.296 |

All 4 are close to a coin flip and not significant after BH correction. **f0_std** (AUC 0.667, BH p 0.006) was borderline but significant, so it was kept. The code lists the 4 as `EXCLUDED` in `improved_model/common.py`, with the note "the 4 the user asked to exclude".

The full chain:

```
Acoustic_feature.md → features.csv (101 columns) → 14 → 10 → 8 → 3
```

---

## Q14. How did we get from the 101 columns in features.csv to 14?

**Not recorded.** The 14 are written directly in `feature_analysis.py` with no reason given.

**Reconstruction from the data** (not a recorded decision):

- The 3 cepstral features are the **top 3 of all 101 columns** by AUC (0.968, 0.951, 0.936).
- The other 11 give one explainable feature for each planned group (pitch, pauses and rhythm, voice quality, spectral).
- Some strong columns were left out: mfcc10_std 0.914, lfcc4_std 0.903, spec_rolloff_std 0.855.

> **Open:** the team should confirm the real reason (for example, features assigned per member or per group) and replace this answer.

---

## Q15. What does each statistic actually do? (the table in Q11, explained)

| Statistic | One-line idea | Our key number |
|---|---|---|
| AUC | Chance that a random AI clip scores higher than a random human clip | lfcc1_std 0.968 |
| Mann-Whitney U | Rank test: is the difference real? AUC = U / 2500 | lfcc1_std U = 2421, p = 7 × 10⁻¹⁶ |
| Cliff's δ | Effect size = 2·AUC − 1; > 0.474 is large | lfcc1_std +0.937 |
| Benjamini-Hochberg | Adjusts p-values for 14 tests | shimmer 0.296 → dropped |
| Spearman r | Rank correlation between two features | pause_mean–pause_max 0.91 → duplicate |
| Youden's J | Best cut-off = max(sensitivity + specificity − 1) | lfcc1_std ≥ 74.07, J = 0.84 |
| Majority vote | AI if more than half of the rules say AI; tie = Human | 2 of 3 |
| LOSO | Test on speakers never seen in training | 0.94 (3 features) |
| Balanced accuracy | (sensitivity + specificity) / 2 | (0.99 + 0.888) / 2 = 0.939 |

Details: `03_STATISTICS.md`.

---

## Q16. Why 8 features and not just the 3 strongest? Why does the final model use only 3?

- **8 comes from duplicate removal.** It is a fixed rule that removes only repeated information, never weak features.
- **3 comes from a separate performance step.** On unseen speakers, 3 features score 0.94 and 8 score 0.90.
- **Why fewer is better here:**
  - The 5 extra rules are weak alone (0.60–0.72) and can outvote the strong 3 in an equal vote.
  - The pause rules partly learn speaker identity (the zero-pause problem).

Full answer: `02_STORY_how_we_got_here.md`, "Important questions".

---

## Q17. Where is everything now?

The scattered notes were reorganised on 2026-12-15.

| Path | What it is |
|---|---|
| `PROJECT_SUMMARY.md` | One-page summary of the whole project |
| `Finalize docs/01–04` | Script spec, story, statistics, this Q&A log |
| `Finalize docs/Capstone_Report.docx` | The written report (9 sections) |
| `final_model/` | Frozen 3-feature detector (`detect.py`, `model.json`) |
| `docs/archive/` | Old notes: PROJECT_CONTEXT, handoff, RULE_BASED_ALGORITHM_GUIDE, INITIAL_RESULTS_README, Member2_findings, Member2_summary |

---

## Q18. Can the report follow the CADT capstone structure (Presentation of Capstone, Project Analysis, Detail Concept, Implementation…) instead of our own 9 chapters? (2026-12-16)

Yes. A new version was made: `../Capstone_Report_AI_Voice_Detector.docx` (41 pages). The old `../Capstone_Report_CADT.docx` was **not changed**.

**How it was built:** from a copy of `Capstone_Report_CADT.docx`, so the cover, Khmer pages, abstracts, fonts, footers and the 4 existing figures stay the same. The body was rebuilt in the structure of another CADT capstone report, with our project as the content. Chapter numbers changed from I, II… to 1, 2… to match that structure. The table of contents and the lists of figures and tables were refreshed in Word.

**Old chapter → new place:**

| Old chapter (`Capstone_Report_CADT.docx`) | New place |
|---|---|
| I. Introduction | 1. Presentation of Capstone I; 2.1–2.3 Background, Problematic, Objectives |
| Team and Roles | 2.4.1 Team Member Roles |
| II. Literature Review | 3. Literature Review (3.1–3.7) |
| III. Dataset | 6.2.1–6.2.4 Data collection, labelling, preprocessing, feature extraction |
| IV. Methodology | 5. Detail Concept (concepts) + 6.2.5–6.2.8 (steps and results) |
| V. System and Tech Stack | 4.3 Tools; 6.1 Environment Setup; 6.3 Features Development |
| VI. Results and Evaluation | 6.2.5–6.2.9 |
| VII. Limitations | 7.3 Challenges |
| VIII. Conclusion | 7. Conclusion, 7.1 Completed/Incomplete Tasks, 7.2 Lessons Learned |
| IX. Next Steps for Capstone 2 | 7.4 Future Work & Perspective |
| References, Appendices | 8. References, 9. Appendices |

**New content (not in the old report):**

- 2.4.2 Project timeline (7 phases) and 2.4.3 development methodology, with a new figure.
- 3.2 Khmer speech challenges, 3.3 review of the problem, 3.4 comparison of detection approaches (Table 3).
- 4.1 Functional requirements (FR1–FR9, taken from `detect_voice.py`) and 4.2 non-functional requirements.
- 5. Detail Concept: Python, digital audio and the spectrum, MFCC and LFCC, threshold rules and vote, LOSO.
- New figures: feature funnel (101 → 14 → 10 → 8 → 3), use case diagram, system architecture.
- Spearman (1904) added to References; CLI, GMM, JSON, UML, WAV added to the abbreviations.

**Numbers:** every number is copied from `01_LOSO_and_confusion_matrix.md` and `03_STATISTICS.md`. No number was recomputed.

**Gaps marked in yellow (still to fill):**

- 1.2: start and end dates, number of weeks, meeting frequency.
- Table 2: the period of each phase.
- 4.2: detector speed (about 1 s per clip, not measured yet).
- 6.2.1: recording details for each speaker.
- 6.2.5: why these 14 features were chosen (see Q14).

**Assumptions to confirm:**

- The report says **Capstone I** (the task division calls this the Capstone 1 report).
- The human clips are **Khmer** speech (from the literature-review files).
- Tools: Visual Studio Code; the Gemini clips came from **Google AI Studio**.
- The cover still says "1st Internship report on", as in the template. Ask the advisor whether it should say "Capstone".

---

## Q19. Who does what in the new report? (2026-12-16)

New file: `../Report_Task_Division_AI_Voice_Detector.docx`. The old `../Report_Task_Division.docx` was not changed. Each member keeps the same area of work; only the section numbers follow the new report.

| Member | Sections | Gaps they fill |
|---|---|---|
| Him Zhiangtong (lead editor) | 4, 5, 6.1, 6.3, 6.4, 9; merge, TOC, PDF | Speed in 4.2; cover wording (ask advisor) |
| Hong Limhak | 6.2.5–6.2.8 | Reason for the 14 features (6.2.5) |
| Veng Devit | 6.2.1–6.2.4, 6.2.9 | Recording details (6.2.1); confirm Khmer and Google AI Studio |
| Seng Mengseang | 1, 2.1–2.3, 7.3, English abstract | Dates in 1.2; meng clips 21–25 |
| Ngoun Sovichet | 2.4, 7 (except 7.3), 8, Acknowledgment, Abbreviations | Phase dates in Table 2 |

**Literature review (Chapter 3), one part each:** Mengseang 3.1 + 3.4; Zhiangtong 3.5 cepstral part; Devit 3.2 + 3.5 prosodic part; Limhak 3.6; Sovichet 3.3 + 3.7 first part. The lead editor writes the last paragraph of 3.7.

Peer-review order is unchanged: Zhiangtong → Limhak → Devit → Mengseang → Sovichet → Zhiangtong. The Deadline column is still empty.

---

## Q20. Where is everything now? (update of Q17, 2026-12-16)

| Path | What it is |
|---|---|
| `Capstone_Report_AI_Voice_Detector.docx` | **Current report**, CADT capstone structure (9 chapters, 41 pages) |
| `Report_Task_Division_AI_Voice_Detector.docx` | **Current task division** for that report |
| `Capstone_Report_CADT.docx` / `.pdf` | Previous version of the report (old chapter structure) |
| `Report_Task_Division.docx` | Previous task division (old chapter numbers) |
| `Finalize docs/01–04` | Script spec, story, statistics, this Q&A log |
| `detector3feature/`, `detector8feature/` | Final 3-feature detector and the 8-feature comparison version |
