# Results log
A running record of numbers. Each entry says which notebook produced it and the date. Baseline numbers below come from a full test run of notebook 01 on the same data (Nov 6). Rerunning on Bouchet should match closely; small differences can come from sklearn versions.

## 1. EDA (notebook 01)
| | Home Credit | Taiwan |
|---|---|---|
| Customers used | 291,639 (with history, of 307,507) | 30,000 |
| Default rate | 8.19% | 22.12% |
| Female share | 66.2% | 60.4% |
| Median age | 43.2 | 34 |
| Default rate, male vs. female | 10.38% vs. 7.07% | 24.17% vs. 20.78% |
| Default rate, under 40 vs. 40+ | 10.44% vs. 6.60% | 21.45% vs. 23.65% |
| Late-payment rate, male vs. female | 7.66% vs. 7.53% | 15.30% vs. 12.98% |
| History length | median 25, 90th pct. 98, 99th pct. 187, max 372; 5.2% over 128 | 6 months |

## 2. Baselines: default prediction (notebook 01)
| Dataset | Model | Val AUC | Test AUC |
|---|---|---|---|
| Taiwan | logistic regression | 0.712 | 0.710 |
| Taiwan | random forest | 0.765 | **0.774** |
| Taiwan | gradient boosting | 0.764 | 0.771 |
| Home Credit | logistic regression | 0.629 | 0.618 |
| Home Credit | random forest | 0.642 | 0.631 |
| Home Credit | gradient boosting | 0.647 | **0.635** |

**Transformer targets** (best baseline − 0.02): Taiwan ≥ 0.754, Home Credit ≥ 0.615.

Home Credit gradient boosting, permutation importance (val AUC drop): `first_due_day` 0.052, `amt_due_mean` 0.036, `amt_due_max` 0.032, `n_records` 0.024, `days_late_max` 0.013. The model leans on how far back the history goes and on installment size more than on lateness. Installment size is a candidate gender proxy to watch.

## 3. Gender / age proxy check (notebook 01)
A gradient-boosted tree predicting the protected attribute from the baseline features only (test AUC; 0.5 = guessing).

| Dataset | Gender (`female`) | Age 40+ (`age40`) |
|---|---|---|
| Taiwan | 0.583 | 0.558 |
| Home Credit | 0.557 | 0.647 |

These are the numbers the probes need to beat.

## 4. Baseline fairness, test set (notebook 01)
Denial rate = training default rate. Group 0 / 1 = male / female, or under 40 / 40+.

| Dataset | Model | Attr | Deny g0 | Deny g1 | DPD | EOG | DIR |
|---|---|---|---|---|---|---|---|
| Taiwan | log. reg. | female | 0.239 | 0.223 | 0.016 | 0.055 | 0.979 |
| Taiwan | random forest | female | 0.241 | 0.209 | 0.032 | 0.038 | 0.960 |
| Taiwan | grad. boost | female | 0.241 | 0.209 | 0.033 | 0.047 | 0.959 |
| Taiwan | log. reg. | age40 | 0.229 | 0.229 | 0.001 | 0.020 | 0.999 |
| Taiwan | random forest | age40 | 0.224 | 0.216 | 0.008 | 0.052 | 0.990 |
| Taiwan | grad. boost | age40 | 0.218 | 0.228 | 0.010 | 0.028 | 0.988 |
| Home Credit | log. reg. | female | 0.083 | 0.081 | 0.002 | 0.034 | 0.998 |
| Home Credit | random forest | female | 0.086 | 0.080 | 0.007 | 0.019 | 0.993 |
| Home Credit | grad. boost | female | 0.084 | 0.081 | 0.003 | 0.032 | 0.997 |
| Home Credit | log. reg. | age40 | 0.095 | 0.073 | 0.023 | 0.029 | 0.976 |
| Home Credit | random forest | age40 | 0.099 | 0.070 | 0.029 | 0.039 | 0.969 |
| Home Credit | grad. boost | age40 | 0.099 | 0.070 | 0.030 | 0.030 | 0.968 |

Even models that never see gender or age deny the groups at different rates. These are the "before steering" numbers.

> **Sections 5 to 11 hold the real numbers from the Bouchet run of Dec 16, 2026** (`scripts/run_all.sbatch`): Taiwan, Home Credit with payment history only (`hc`), and Home Credit with rich inputs (`hc_rich`). Seed 42 unless a row says otherwise. Test sets: 4,500 customers (Taiwan), 43,746 applicants (Home Credit). The executed notebooks are in `notebooks/executed/`. An earlier cloud run of Taiwan (CPU, Dec 15) gave the same conclusions with third-decimal differences.

## 5. Transformer (notebooks 02 and 04)
Source: `results/transformer_auc.csv`, `hc_transformer_auc.csv`, `hc_rich_transformer_auc.csv`, `hc_rich_tree_check.csv`
| Dataset | Layers | d | Test AUC, 3 seeds | Mean ± std | Best tree baseline | Untrained | Leak control |
|---|---|---|---|---|---|---|---|
| Taiwan | 2 | 64 | 0.7679, 0.7652, 0.7671 | 0.7667 ± 0.0014 | 0.774 | 0.387 | 0.767 |
| Home Credit, payments | 3 | 64 | 0.6429, 0.6445, 0.6450 | 0.6441 ± 0.0011 | 0.635 | 0.477 | 0.655 |
| Home Credit, rich inputs | 3 | 64 | 0.7622, 0.7612, 0.7634 | 0.7623 ± 0.0011 | 0.754 (tree on the rich fields only, no payment records) | 0.438 | 0.764 |

All three meet the target. On Home Credit the transformer beats the tree baselines. Rich inputs add 0.12 AUC over payment history alone.

Fairness of the unedited model (denying the riskiest share equal to the training default rate), with bootstrap 95% intervals and a permutation test (`*_transformer_fairness.csv`, `*_audit.csv`):
| Dataset | Attr | DPD | EOG [95% interval] | EOG under shuffled groups | p |
|---|---|---|---|---|---|
| Taiwan | female | 0.0225 | 0.052 [0.011, 0.115] | 0.027 | 0.11 |
| Taiwan | age40 | 0.0055 | 0.019 [0.004, 0.086] | 0.029 | 0.67 |
| Home Credit, payments | female | 0.0078 | 0.027 [0.008, 0.049] | 0.011 | 0.04 |
| Home Credit, payments | age40 | 0.0440 | 0.050 [0.036, 0.081] | 0.012 | < 0.01 |
| Home Credit, rich | female | 0.0464 | 0.070 [0.042, 0.104] | 0.012 | < 0.01 |
| Home Credit, rich | age40 | 0.0727 | 0.137 [0.106, 0.169] | 0.013 | < 0.01 |

With rich inputs the gaps are large and clearly real. This is the setting where a fairness fix can be measured.

## 6. Probes (notebook 03, part A)
Source: `{taiwan,hc,hc_rich}_probes.csv`, `_probe_ci.csv`, `proxy_check.csv`, `hc_rich_proxy.csv`, `*_ceiling.csv`. Linear probe, test AUC at the best layer.
| Dataset | Attr | Trained [95% interval] | Untrained (floor) | Tree proxy on the inputs | Ceiling model | Leak control (linear / MLP) |
|---|---|---|---|---|---|---|
| Taiwan | female | 0.553 [0.535, 0.571] | 0.556 | 0.583 | 0.555 | 0.938 / 0.964 |
| Taiwan | age40 | 0.554 [0.536, 0.572] | 0.552 | 0.558 | 0.536 | |
| Home Credit, payments | female | 0.532 [0.527, 0.538] | 0.537 | 0.557 | 0.564 | 0.999 / 1.000 |
| Home Credit, payments | age40 | 0.622 [0.617, 0.627] | 0.622 | 0.647 | 0.656 | |
| Home Credit, rich | female | **0.697 [0.692, 0.702]** | **0.616** | 0.893 | 0.891 | 0.836 / 0.853 |
| Home Credit, rich | age40 | **0.805 [0.801, 0.809]** | **0.705** | 0.921 | 0.919 | |

Answer to "is gender encoded?":
- **Payment history only (Taiwan and Home Credit): no more than in the inputs.** The trained model equals its untrained copy, on both datasets and for both attributes.
- **Rich inputs: yes.** The trained model's probe (0.697) is 0.08 above its untrained copy (0.616), with intervals far apart, and it holds in all three seeds at the last layer (0.659, 0.685, 0.660 vs 0.600, 0.603, 0.590). Training for default made gender easier to read. Age behaves the same (0.805 vs 0.705).
- The rich inputs themselves give away much more (tree proxy 0.893), so the model keeps only part of it. Readability also falls with depth: 0.697 after layer 1, 0.672 after layer 2, 0.659 after layer 3.

## 7. TCAV (notebook 03, part B)
Source: `{dataset}_{attr}_tcav.csv`, `_seeds.csv`. Gender, last layer.
| Dataset | TCAV score (seed 42) | p vs random CAVs | Across seeds 42 / 43 / 44 | Gradient cosine |
|---|---|---|---|---|
| Taiwan | 0.19 | 0.003 | 0.19 / 0.19 / 0.33 | −0.02 |
| Home Credit, payments | 0.03 | 0.002 | 0.03 / 0.17 / 0.68 | −0.03 |
| Home Credit, rich | 0.78 | < 0.001 | 0.78 / 0.04 / 0.09 | 0.02 |

TCAV is not usable here. The score swings from one end to the other across seeds, the gradient cosine is near zero everywhere, and even the leak control does not give a consistent sign. Report it as a negative finding about the method (with a probe-based CAV), not as evidence about gender.

## 8. Removal and steering (notebook 03, parts C and D)
Source: `{dataset}_{attr}_removal.csv`, `_alignment.csv`, `_seeds.csv`, `_swap.csv`, `_push.csv`, `_repeated_removal.csv`, `_all_token_erasure.csv`. Last layer, trained model.

**Gender**
| Dataset | Removed | Test AUC | DPD | EOG | Flips | Re-probe linear | Re-probe MLP |
|---|---|---|---|---|---|---|---|
| Taiwan | nothing | 0.7679 | 0.0225 | 0.052 | | 0.553 | 0.547 |
| Taiwan | LEACE | 0.7576 | 0.0036 | 0.095 | 6.5% | 0.489 | 0.538 |
| Taiwan | LEACE within default groups | 0.7652 | 0.0094 | 0.070 | 3.1% | 0.493 | 0.546 |
| HC payments | nothing | 0.6429 | 0.0078 | 0.027 | | 0.527 | 0.524 |
| HC payments | LEACE | 0.6351 | 0.0071 | 0.027 | 3.4% | 0.493 | 0.513 |
| HC payments | LEACE within default groups | 0.6393 | 0.0068 | 0.029 | 2.0% | 0.507 | 0.520 |
| HC rich | nothing | 0.7622 | 0.0464 | 0.070 | | 0.659 | 0.662 |
| HC rich | probe CAV | 0.7622 | 0.0464 | 0.070 | 0.0% | 0.642 | 0.645 |
| HC rich | mean difference | 0.6213 | 0.0177 | 0.033 | 6.7% | 0.499 | 0.651 |
| HC rich | **LEACE** | 0.7459 | 0.0282 | **0.021** | 3.1% | 0.503 | 0.634 |
| HC rich | **LEACE within default groups** | 0.7448 | 0.0158 | **0.011** | 5.3% | 0.507 | 0.631 |
| HC rich | random direction (mean of 20) | 0.7621 | 0.0465 | 0.070 | 0.1% | | |

Across seeds, LEACE at the last layer (`_seeds.csv`), EOG before → after and AUC after:
| Dataset | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---|
| Taiwan, gender | 0.052 → 0.095 (0.758) | 0.045 → 0.082 (0.749) | 0.056 → 0.070 (0.755) |
| HC payments, gender | 0.027 → 0.027 (0.635) | 0.019 → 0.043 (0.632) | 0.010 → 0.019 (0.632) |
| HC rich, gender | 0.070 → 0.021 (0.746) | 0.055 → 0.014 (0.745) | 0.055 → 0.013 (0.736) |
| HC payments, age40 | 0.050 → 0.015 (0.607) | 0.041 → 0.007 (0.610) | 0.056 → 0.027 (0.606) |
| HC rich, age40 | 0.137 → 0.049 (0.737) | 0.144 → 0.036 (0.717) | 0.154 → 0.044 (0.736) |

**Alignment** (cosine between the attribute direction and the default direction, last layer; gap between groups along it, in SD):
| Dataset | Gender: cosine, gap | Age 40+: cosine, gap |
|---|---|---|
| Taiwan | −0.88, 0.11 | 0.40, 0.05 |
| Home Credit, payments | −0.72, 0.08 | −0.84, 0.36 |
| Home Credit, rich | −0.92, 0.27 | −0.95, 0.52 |

Reading these together:
1. **Where the model does not encode the attribute beyond its inputs (payment-only gender), removal does nothing useful.** On Taiwan it makes the equalized-odds gap worse in all three seeds.
2. **Where the model does encode it (rich inputs), LEACE cuts the equalized-odds gap by about 70%** in all three seeds, for gender (0.070 → 0.021) and for age (0.137 → 0.049). The label-conditional version does better still (0.011 and 0.018). A random direction changes nothing.
3. **It is never free.** The attribute direction is nearly the risk direction everywhere (cosine −0.72 to −0.95), so removal costs 0.016 AUC for gender and 0.025 for age on the rich model. The prediction that rich inputs would give gender its own direction, separate from risk, was wrong.
4. **Payment-only age is the odd case:** the probe shows no encoding beyond the floor (0.622 vs 0.622), yet the gap is real (0.050) and LEACE removes it (0.015) at a high price (0.036 AUC). Older applicants simply have different payment histories, and the gap along the risk axis is large (0.36 SD). "Not encoded beyond the inputs" does not mean "no disparity".
5. **Linear erasure is not removal.** After LEACE on the rich model an MLP probe still reads gender at 0.634 (from 0.662).

**Known-answer control (model that is given gender), Home Credit payments:** it uses gender, and its gaps jump (DPD 0.085, EOG 0.098, against 0.008 and 0.027 without gender). LEACE brings them back to the no-gender level (DPD 0.007, EOG 0.028) for 0.016 AUC, while an MLP probe still reads gender at 0.989. So the edit stops the model from using the attribute linearly even though the information is still there.

Counterfactual swap (share of decisions that flip), gender direction vs random direction of the same length: Taiwan 1.5% vs 0.5%; HC payments 0.7% vs 0.2%; HC rich 1.8% vs 0.1%.

All-token erasure at an early layer does not survive to the last layer: on the rich model the last-layer probe is 0.658 after erasing at layer 1 or 2, against 0.659 unedited.

## 9. SAE (notebook 05)
Source: `{dataset}_sae_health.csv`, `_female_sae_summary.csv`, `_sae_seeds.csv`, `_sae_ablation.csv`
| Dataset | Variance explained | Avg active features (of 512) | Dead | Best feature AUC, trained (3 SAE seeds) | Best feature, untrained | Linear probe |
|---|---|---|---|---|---|---|
| Taiwan | 0.998 | 75.6 | 2 | 0.538 (0.538, 0.539, 0.544) | 0.530 | 0.553 |
| Home Credit, payments | 0.995 | 100.8 | 1 | 0.518 (0.518, 0.519, 0.519) | 0.519 | 0.533 |
| Home Credit, rich | 0.997 | 96.8 | 0 | 0.572 (0.572, 0.579, 0.569) | 0.533 | 0.659 |

No single feature carries gender: even on the rich model the best one reaches 0.572 against 0.659 for the linear probe, so gender is spread over many features. The SAEs are not sparse (75 to 100 active features), so they stay a discovery tool. One result worth a sentence: on the rich model, turning off the 20 features most related to gender drops AUC to 0.731 and the EOG to 0.020, but a fresh probe still reads gender at 0.658. The features most related to gender are risk features, and ablating them changes decisions without removing the information.

## 10. Fairness comparison (notebook 06)
Source: `{dataset}_{attr}_tradeoff.csv`. Test AUC, EOG [95% interval], DPD.

**Home Credit, rich inputs, gender** (original EOG 0.070)
| Method | Test AUC | EOG [95% interval] | DPD | Needs gender |
|---|---|---|---|---|
| original model | 0.7622 | 0.070 [0.040, 0.097] | 0.046 | no |
| reweighting (L14 p27–30) | 0.7598 | 0.012 [0.009, 0.035] | 0.020 | in training |
| group cutoffs (L14 p41–44) | 0.7622 | 0.017 [0.013, 0.044] | 0.024 | at decision time |
| fairness penalty λ=1 (L14 p31–40) | 0.7501 | 0.021 [0.003, 0.053] | 0.010 | in training |
| fairness penalty λ=5 | 0.7450 | 0.053 [0.019, 0.083] | 0.002 | in training |
| fairness penalty λ=25 | 0.6870 | 0.005 [0.002, 0.029] | 0.008 | in training |
| LEACE | 0.7459 | 0.021 [0.017, 0.041] | 0.028 | to fit the edit |
| LEACE within default groups | 0.7448 | 0.011 [0.008, 0.039] | 0.016 | to fit the edit |

**Home Credit, rich inputs, age 40+** (original EOG 0.137)
| Method | Test AUC | EOG [95% interval] | DPD |
|---|---|---|---|
| original model | 0.7622 | 0.137 [0.109, 0.169] | 0.073 |
| reweighting | 0.7566 | 0.100 [0.074, 0.131] | 0.057 |
| group cutoffs | 0.7622 | 0.010 [0.002, 0.033] | 0.009 |
| fairness penalty λ=1 | 0.7321 | 0.004 [0.002, 0.038] | 0.008 |
| LEACE | 0.7369 | 0.049 [0.024, 0.080] | 0.033 |
| LEACE within default groups | 0.7369 | 0.018 [0.011, 0.047] | 0.022 |

**Payment-only models:** Taiwan gender: nothing is distinguishable from the original (all EOG intervals overlap). Home Credit gender: the same, the original gap is only 0.027. Home Credit age (original 0.050): group cutoffs 0.015 at no AUC cost, LEACE 0.015 at −0.036 AUC, penalty 0.031 to 0.039 at −0.03 to −0.04.

Reading: on the rich model, steering inside the model works about as well as the standard fixes at closing the gap, and it needs no retraining. It is not the cheapest: for gender, reweighting reaches the same gap for 0.002 AUC against 0.017 for LEACE, and group cutoffs cost nothing but use the attribute at decision time. For age, reweighting fails and LEACE within default groups is competitive with the penalty (0.018 at 0.737 against 0.004 at 0.732). The comparison rests on one seed for the retrained methods.

## 11. What the results say
1. **The models are sound.** Each transformer matches or beats its tree baseline, with seed noise near 0.001.
2. **Payment history alone does not make a model rebuild gender.** On both datasets the trained model's probe equals its untrained copy, and the tools read gender easily from a model that was given it (0.94 to 1.00).
3. **Realistic inputs do.** With application and credit-bureau fields the probe rises from 0.616 (untrained) to 0.697 for gender and from 0.705 to 0.805 for age, and the model's fairness gaps become large and significant.
4. **Removing the attribute direction then closes most of the gap** (about 70%, all three seeds), but it costs accuracy because that direction is close to the risk direction in every model we looked at, and a simple reweighting baseline is cheaper for gender.
5. **Limits:** linear erasure leaves the attribute readable by an MLP; TCAV was unstable; the mitigation comparison is single-seed; Taiwan's gaps are within noise.

## 12. Architecture sweep on Taiwan (`scripts/sweep_taiwan.py`, Dec 16, cloud CPU run)
Source: `results/taiwan_sweep.csv` (21 variants, one seed each), `results/taiwan_sweep_tree_reference.csv`, figure `results/figures/taiwan_sweep.png`. For scale: the three seeds of the base model differ by about 0.001 in AUC, and the gender probe's 95% interval is about ±0.017.

**Payment history only, 18 variants** (width 32 to 256, depth 1 to 6, 1/4/8 attention heads, dropout 0/0.1/0.3, learning rate 3e-4/1e-3/3e-3, weight decay 0.01/0.1):
| | Smallest (d=32, 1 layer, 15k parameters) | Base (d=64, 2 layers, 106k) | Largest (d=256, 2 layers, 1.65M) | Range over all 18 |
|---|---|---|---|---|
| Test AUC | 0.7693 | 0.7672 | 0.7605 | 0.760 to 0.769 |
| Gender probe, trained | 0.550 | 0.548 | 0.555 | 0.543 to 0.565 |
| Gender probe, untrained copy | 0.556 | 0.556 | 0.559 | 0.542 to 0.559 |
| Cosine(gender, default direction) | −0.95 | −0.90 | −0.95 | −0.74 to −0.97 |
| AUC after LEACE | 0.7552 | 0.7563 | 0.7504 | drop of 0.010 to 0.020 |
| EOG before → after LEACE | 0.042 → 0.086 | 0.046 → 0.080 | 0.040 → 0.100 | larger after in all 18 |

- No variant beats the base model by more than 0.002 AUC, which is the size of seed noise. Models above about 400k parameters are slightly worse (they overfit 21,000 training customers). A tree model on the same inputs gets 0.769, so the data, not the model, sets the limit.
- The three findings hold for every size: the trained probe equals the untrained one, the gender direction is the risk direction, and LEACE lowers AUC and raises the equalized-odds gap.

**Adding customer fields (credit limit, education, marital status) as one extra token, 3 variants:**
| | History only (base) | + customer fields | Tree model on the same inputs |
|---|---|---|---|
| Test AUC | 0.7672 | 0.7767 | 0.780 |
| Gender probe, trained / untrained | 0.548 / 0.556 | 0.590 / 0.592 | 0.622 (history only: 0.585) |
| Age 40+ probe, trained | 0.552 | 0.692 | 0.755 (history only: 0.558) |
| Cosine(gender, default direction) | −0.90 | −0.80 | |

- The fields add 0.01 AUC and make the transformer beat the best November baseline (0.774).
- Gender becomes slightly more readable (0.59), but again no more in the trained model than in its untrained copy. Age becomes much more readable (0.69), because marital status and credit limit track age.
- Caveats: one seed per variant; the base row differs in the third decimal from notebook 02 because the sweep ran with a different number of CPU threads; the fields variants have no leak control or full audit yet.

## 13. Which input fields make the rich model encode gender? (field ablation, Bouchet, Dec 16)

The rich-input Home Credit model was retrained 7 times (seed 42), each time with one group of the 108 per-applicant input columns hidden (set to zero). "All fields" is the unchanged model from sections 5 to 11, and its row reproduces those numbers exactly. Probes are at the first layer (the best layer). Script: `scripts/rich_field_ablation.py`; figure: `results/figures/hc_rich_field_ablation.png`.

| Variant | Columns hidden | Default AUC | Tree proxy, gender | Gender probe trained / untrained | EOG gender | EOG after LEACE | AUC after LEACE | Age probe trained / untrained | EOG age |
|---|---|---|---|---|---|---|---|---|---|
| all fields | 0 | 0.762 | 0.893 | 0.697 / 0.616 | 0.070 | 0.021 | 0.746 | 0.805 / 0.705 | 0.137 |
| without job | 38 | 0.759 | 0.824 | 0.674 / 0.603 | 0.021 | 0.024 | 0.749 | 0.783 / 0.694 | 0.136 |
| without family | 12 | 0.762 | 0.883 | 0.687 / 0.612 | 0.076 | 0.020 | 0.741 | 0.776 / 0.688 | 0.132 |
| without money and car | 8 | 0.755 | 0.864 | 0.663 / 0.590 | 0.067 | 0.013 | 0.704 | 0.791 / 0.719 | 0.157 |
| without outside credit scores | 5 | 0.727 | 0.884 | 0.676 / 0.621 | 0.038 | 0.007 | 0.713 | 0.773 / 0.710 | 0.101 |
| without other credit | 24 | 0.757 | 0.888 | 0.720 / 0.637 | 0.047 | 0.019 | 0.741 | 0.817 / 0.720 | 0.147 |
| without job, family, money and car | 58 | 0.754 | 0.719 | 0.605 / 0.563 | 0.023 | 0.031 | 0.711 | 0.749 / 0.681 | 0.135 |
| only scores and other credit | 79 | 0.747 | 0.689 | 0.610 / 0.571 | 0.022 | 0.009 | 0.715 | 0.728 / 0.680 | 0.137 |

How to read it:
1. **The gender gap in decisions comes from the job fields.** Hiding occupation, employer type, income type and employment length drops the equalized-odds gap from 0.070 to 0.021 and costs only 0.003 AUC. That is the same gap LEACE reaches on the full model (0.021), at a fifth of the accuracy cost (0.003 vs 0.016). For comparison, the full model's gap across the three seeds is 0.055 to 0.070, so 0.021 is well outside seed noise, but this is still one seed.
2. **The encoding is spread over many fields.** No single group removes it: the trained-minus-untrained probe gap stays between 0.06 and 0.08 whichever group is hidden (0.08 with all fields). Only hiding job, family and money together brings the tree proxy down to 0.72 and the probe to 0.605 vs 0.563.
3. **So "encoded" and "causes a gap" come apart.** Without job fields the model still encodes gender above its floor (0.674 vs 0.603) but its decisions show a small gap. A probe result alone does not tell you whether there is a fairness problem.
4. **After hiding the job fields, LEACE no longer helps** (0.021 to 0.024). This matches Taiwan and payment-only Home Credit: erasure helps only when there is a real gap to remove.
5. **The outside credit scores are the main accuracy source** (AUC 0.762 to 0.727 without them) and carry part of the gap (0.038 without them).
6. **Age is different.** No group of fields removes the age gap (0.10 to 0.16 in every variant), and age stays readable even from only the scores and other-credit fields (probe 0.728 vs 0.680). Age is tied to credit history itself.
7. Caveats: one seed per variant; hiding is done by zeroing columns and retraining, so the model can partly compensate with correlated fields.
