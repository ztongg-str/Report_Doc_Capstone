# 03 – The statistics we used

Last updated 2026-12-15. One section per statistic. Each section covers: **what it is**, the formula, a small example, **our real numbers**, why we chose it, and its limits.

| # | Statistic | What it does in this project | Step |
|---|---|---|---|
| 1 | ROC curve and AUC | Ranks each feature and decides whether higher or lower values point to AI | Step 1 |
| 2 | Mann-Whitney U test | Checks whether the AI vs Human difference is real | Step 1 |
| 3 | Cliff's δ | Measures how big the difference is | Step 1 |
| 4 | Benjamini-Hochberg (BH) | Corrects p-values for testing 14 features at once | Step 1 |
| 5 | Spearman rank correlation | Finds duplicate features (\|r\| ≥ 0.85) | Step 2 |
| 6 | Youden's J | Picks each feature's threshold | Step 3 |
| 7 | Majority vote | Combines the rules into one verdict | Step 4 |
| 8 | Leave-one-speaker-out (LOSO) | The honest test on unseen speakers | Step 5 |
| 9 | Confusion matrix and its metrics | Reports how well it works | Step 5 |
| 10 | Wilcoxon signed-rank test | Compares two models round by round | Extra |

**Convention used everywhere:** AI = positive class (1), Human = negative class (0).

---

## 1. ROC curve and AUC

**What it is.** Pick one feature and a cut-off t: "AI if value ≥ t". Every possible t gives two rates:

- **TPR** (true positive rate) = share of AI clips caught.
- **FPR** (false positive rate) = share of human clips wrongly flagged.

The **ROC curve** plots TPR against FPR for every t. The **AUC** is the area under that curve.

**How to read AUC:** the probability that a random AI clip has a higher value than a random human clip.

| AUC | Meaning |
|---|---|
| 0.5 | Useless (coin flip) |
| 0.7–0.8 | Fair |
| 0.8–0.9 | Good |
| > 0.9 | Excellent |
| < 0.5 | Works in the opposite direction (lower = AI) |

**Small example.** Human values 1, 2, 3, 6; AI values 4, 5, 7, 8. Compare every AI value with every human value (16 pairs). AI is higher in 14 of them, so AUC = 14/16 = **0.875**.

**Our numbers.**

| Feature | AUC | Direction |
|---|---|---|
| lfcc1_std | 0.968 | AI higher |
| lfcc2_mean | 0.951 | AI lower (we flip it, then use 1 − AUC) |
| mfcc6_std | 0.936 | AI higher |
| shimmer_local | 0.561 | near chance |

**Why we used it.** It doesn't depend on any threshold, so we can compare features fairly before choosing cut-offs. It also gives the **direction** of each rule.

**Limits.** It looks at one feature at a time. A feature with AUC near 0.5 alone could still help in combination with others (we didn't find that here).

**Code:** `sklearn.metrics.roc_auc_score`, `roc_curve`; `fit_rule()` in `improved_model/common.py`.

---

## 2. Mann-Whitney U test

**What it is.** A test of whether one group tends to have larger values than the other. It uses **ranks**, not raw values, so it doesn't assume a normal (bell-shaped) distribution.

- **U** counts how many (AI, Human) pairs have the AI value higher (ties count ½).
- **p-value:** how likely a difference this large would be if there were really no difference. Below 0.05 is significant.

**Link with AUC:** AUC = U / (n_AI × n_Human) = U / (50 × 50).

**Our numbers.**

| Feature | U | AUC = U/2500 | p |
|---|---|---|---|
| lfcc1_std | 2421 | 0.968 | 7.1 × 10⁻¹⁶ |
| syllable_rate | 2036.5 | 0.815 | 6.0 × 10⁻⁸ |
| shimmer_local | 1098 | 0.439 → 0.561 flipped | 0.30 (not significant) |

**Why we used it.** Several features are skewed or full of zeros (the pause features), so a t-test would be wrong. Mann-Whitney is the standard rank-based alternative.

**Limits.** It says *whether* the groups differ, not *by how much*. That is what Cliff's δ is for.

---

## 3. Cliff's δ (effect size)

**What it is.** How much the two groups overlap, from −1 to +1.

```
δ = P(AI > Human) − P(AI < Human) = 2 × AUC − 1
```

| \|δ\| (Romano et al. 2006) | Effect |
|---|---|
| < 0.147 | Negligible |
| 0.147 – 0.33 | Small |
| 0.33 – 0.474 | Medium |
| > 0.474 | **Large** |

**Our numbers.**

| Feature | δ | Effect |
|---|---|---|
| lfcc1_std | +0.937 | Large |
| lfcc2_mean | −0.902 | Large (AI lower) |
| syllable_rate | +0.629 | Large |
| f0_std | +0.334 | Medium |
| shimmer_local | −0.122 | Negligible |

**Why we used it.** With enough data, even a tiny difference becomes "significant". δ shows whether it is big enough to matter.

---

## 4. Benjamini-Hochberg (BH) correction

**What it is.** When you run many tests, some look significant by luck. If you test 14 features at the 5% level, about 1 could pass by chance. BH adjusts the p-values to control the **false discovery rate**: the expected share of "significant" results that are false.

**How it works:**

1. Sort the m p-values from smallest to largest; give each a rank k = 1 … m.
2. Adjusted p = p × m / k.
3. Make the adjusted values non-decreasing from the largest rank down.

**Our numbers (m = 14):**

| Feature | Raw p | Rank k | p × 14 / k | BH p |
|---|---|---|---|---|
| hnr_mean | 0.109 | 11 | 0.139 | 0.139 |
| jitter_local | 0.234 | 12 | 0.273 | 0.255 (lowered to the next value) |
| f0_range | 0.237 | 13 | 0.255 | 0.255 |
| shimmer_local | 0.296 | 14 | 0.296 | 0.296 |

All 10 kept features stay significant after correction (BH p ≤ 0.006).

**Why we used it.** It is less strict than Bonferroni (p × 14), which would throw away real effects, but it still guards against luck.

---

## 5. Spearman rank correlation

**What it is.** How well the **ranking** of one feature matches the ranking of another, from −1 to +1.

- +1: same order.
- −1: exactly reversed order.
- 0: no relationship.

It is the ordinary (Pearson) correlation calculated on ranks instead of raw values.

**Our rule:** |r| ≥ 0.85 means the two features are duplicates; remove one of them.

**Our numbers:**

| Pair | r | Action |
|---|---|---|
| pause_mean – pause_max | 0.91 | remove pause_max |
| spec_centroid_mean – spec_bandwidth_mean | 0.89 | remove spec_bandwidth_mean |
| lfcc2_mean – spec_bandwidth_mean | −0.86 | (already solved) |
| pause_max – silence_speech_ratio | 0.85 | (already solved) |

**Why Spearman and not Pearson?** The pause features are full of zeros and several features are skewed. Spearman uses ranks, so it isn't thrown off by outliers or curved (non-straight-line) relationships.

**Why 0.85?** It is a common, fairly strict choice (0.8–0.9 is typical). It removes clear duplicates without throwing away features that are only loosely related. It is a judgement call; say so if asked.

**Code:** `df[features].corr(method="spearman")`.

---

## 6. Youden's J (choosing the threshold)

**What it is.** The ROC curve shows every cut-off; we need to pick one.

```
J = Sensitivity + Specificity − 1 = TPR − FPR
```

We pick the threshold with the **largest J**. It weighs catching AI and clearing humans equally. J ranges from 0 (useless) to 1 (perfect).

**Small example.** Human 1, 2, 3, 6; AI 4, 5, 7, 8; rule "AI if value ≥ t":

| t | TPR | FPR | J |
|---|---|---|---|
| 7 | 0.50 | 0.00 | 0.50 |
| 5 | 0.75 | 0.25 | 0.50 |
| **4** | **1.00** | **0.25** | **0.75 ← best** |
| 3 | 1.00 | 0.50 | 0.50 |

**Our numbers (learned on all 100 clips):**

| Feature | Threshold | Sensitivity | Specificity | J |
|---|---|---|---|---|
| lfcc1_std | ≥ 74.07 | 0.98 | 0.86 | 0.84 |
| lfcc2_mean | ≤ 53.74 | 0.84 | 0.94 | 0.78 |
| mfcc6_std | ≥ 17.09 | 0.88 | 0.88 | 0.76 |

The Youden threshold gave equal or higher balanced accuracy than the simple "midpoint between medians" threshold for all 14 features.

**Limits.** It treats both errors as equally bad. If false alarms on real people are worse, pick a threshold at a fixed false-alarm rate instead (future work).

---

## 7. Majority vote

**What it is.** Each rule votes AI (1) or Human (0).

```
AI if (AI votes) / (rules that voted) > 0.5
```

- A tie counts as **Human**.
- A missing value doesn't vote (it abstains).

| Model | AI if |
|---|---|
| 3 features | at least 2 of 3 |
| 8 features | at least 5 of 8 |
| 10 features | at least 6 of 10 |

**Why we used it.** It is simple, explainable, and more stable than any single rule. Each rule makes different mistakes, and voting can cancel some out.

**Limits.** Every rule has an equal say, so many weak rules can outvote a few strong ones. That is exactly why 8 features (0.90) lost to 3 (0.94). Weighted votes are possible future work.

---

## 8. Leave-one-speaker-out cross-validation (LOSO)

**What it is.** Hold out **whole speakers**, train on the rest, and test on the held-out ones. Here each round holds out **1 human speaker + 1 AI voice**: 4 × 5 = 20 rounds and 450 pooled test decisions.

**Why.** Training and testing on the same speakers lets the model learn *who* is speaking instead of *human vs AI*. LOSO tests the real use case: a voice it has never heard.

**Key rule:** directions, thresholds and feature choices are all learned **inside each training part**. Learning them on all the data first is called *data leakage*.

**Our numbers:**

| Model | In-sample | LOSO |
|---|---|---|
| 10 features | 0.93 | 0.87 |
| 8 features | 0.97 | 0.90 |
| 3 features | 0.98 | 0.94 |

**Limits.**

- The rounds share speakers, so they are not independent.
- There are only 4 human speakers.
- The 3 final features were chosen using all 100 clips, so their LOSO score is slightly optimistic.

---

## 9. Confusion matrix and its metrics

**What it is.** A 2 × 2 table of correct and wrong answers.

|  | Pred Human | Pred AI |
|---|---|---|
| Real Human | TN | FP (false alarm) |
| Real AI | FN (miss) | TP |

| Metric | Formula | 3-feature model (LOSO) |
|---|---|---|
| Accuracy | (TP + TN) / N | (198 + 222) / 450 = **0.933** |
| Sensitivity | TP / (TP + FN) | 198 / 200 = **0.990** |
| Specificity | TN / (TN + FP) | 222 / 250 = **0.888** |
| Precision | TP / (TP + FP) | 198 / 226 = **0.876** |
| F1 | 2PR / (P + R) | **0.930** |
| Balanced accuracy | (Sens + Spec) / 2 | (0.990 + 0.888) / 2 = **0.939** |

**Why balanced accuracy is the headline number.** The LOSO test pool has 250 human and 200 AI decisions, so the classes are not equal. Balanced accuracy gives both classes the same weight.

**Always look at sensitivity and specificity separately.** Our model almost never misses AI (0.99), but it flags some real people (specificity 0.89). One accuracy number hides that.

---

## 10. Wilcoxon signed-rank test (extra)

**What it is.** A test for **paired** results: the same 20 LOSO rounds scored by two models. It checks whether one model is consistently better.

**Our numbers.** The 3-feature model was better in 12 rounds, equal in 7 and worse in 1 compared with the 10-feature model; p = 0.003.

**Limit.** The rounds share speakers and are not independent, so treat the p-value as a rough guide only.

---

## References

- Mann, H. B., & Whitney, D. R. (1947). On a test of whether one of two random variables is stochastically larger than the other. *Annals of Mathematical Statistics*, 18(1), 50–60.
- Youden, W. J. (1950). Index for rating diagnostic tests. *Cancer*, 3(1), 32–35.
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society, Series B*, 57(1), 289–300.
- Romano, J., Kromrey, J. D., Coraggio, J., & Skowronek, J. (2006). Appropriate statistics for ordinal level data: Should we really be using t-test and Cohen's d for evaluating group differences on the NSSE and other surveys? Annual meeting of the Florida Association of Institutional Research.
- Spearman, C. (1904). The proof and measurement of association between two things. *American Journal of Psychology*, 15(1), 72–101.
