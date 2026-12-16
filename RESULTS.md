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

> **Sections 5 to 10 below hold real Taiwan numbers** (run Dec 15, 2026, seed 42 unless a row says otherwise; test set = 4,500 customers). The Home Credit rows are empty until notebooks 01-B and 04 are run on a GPU. The executed notebooks with all outputs are in `notebooks/executed/`.

## 5. Transformer (notebooks 02 and 04)
Source: `results/transformer_auc.csv`, `results/hc_transformer_auc.csv`, `results/*_ceiling.csv`
| Dataset | Layers | d | Val AUC | Test AUC (mean ± std, 3 seeds) | Best baseline | Untrained | Leak control |
|---|---|---|---|---|---|---|---|
| Taiwan | 2 | 64 | 0.764 | 0.7672 ± 0.0006 (0.7672, 0.7667, 0.7678) | 0.774 | 0.387 | 0.770 |
| Home Credit | 3 | 64 | not run | not run | 0.635 | | |

The transformer is within 0.007 AUC of the best baseline (random forest), inside the 0.02 target in `PLAN.md`. Giving the model gender (leak control) adds 0.003 AUC, so gender carries almost no extra signal about default once the payment history is known.

Transformer fairness before any edit (`results/transformer_fairness.csv`):
| Dataset | Attr | DPD | EOG [95% interval] | DIR |
|---|---|---|---|---|
| Taiwan | female | 0.0225 | 0.0466 [0.014, 0.115] | 0.971 |
| Taiwan | age40 | 0.0034 | 0.0142 [0.005, 0.082] | 0.996 |
| Home Credit | female | not run | | |

## 6. Probes (notebook 03, part A)
Source: `results/taiwan_probes.csv`, `results/taiwan_probe_ci.csv`. Test AUC at the best layer.
| Dataset | Attr | Probe | Trained [95% interval] | Untrained (floor) | Ceiling | Proxy check | Leak control |
|---|---|---|---|---|---|---|---|
| Taiwan | female | linear | 0.556 [0.539, 0.573] | 0.556 | 0.550 | 0.583 | 0.878 |
| Taiwan | female | MLP | 0.555 | 0.565 | 0.550 | 0.583 | 0.954 |
| Taiwan | age40 | linear | 0.549 [0.531, 0.567] | 0.552 | 0.541 | 0.558 | n/a |
| Home Credit | female | linear | not run | | | 0.557 | |

Answer to "is gender encoded?": **only as much as in the raw inputs.** The trained model's probe AUC (0.556) equals the untrained copy (0.556) and sits below what a tree model reads from summary features (0.583). Training for default did not make gender easier to read. The tools do work: on the leak control, which really is given gender, the same probes read 0.88 (linear) and 0.95 (MLP).

Note on the ceiling: the same-architecture model trained to predict gender only reaches 0.550, below the tree proxy check (0.583). So use the larger of the two (0.583) as the "how much could be read" reference.

## 7. TCAV (notebook 03, part B)
Source: `results/taiwan_{attr}_tcav.csv`
| Dataset | Attr | Model | Layer | TCAV score | Attribute CAVs (mean ± std) | Random CAVs (mean ± std) | p-value | Gradient cosine |
|---|---|---|---|---|---|---|---|---|
| Taiwan | female | trained | 1 | 0.108 | 0.167 ± 0.108 | 0.440 ± 0.279 | 1.9e-5 | −0.063 |
| Taiwan | female | trained | 2 | 0.467 | 0.409 ± 0.239 | 0.544 ± 0.290 | 0.059 | −0.007 |
| Taiwan | female | leak control | 1 | 0.830 | 0.813 ± 0.026 | 0.643 ± 0.279 | 0.0028 | 0.052 |
| Taiwan | female | leak control | 2 | 0.331 | 0.253 ± 0.054 | 0.498 ± 0.294 | 1.1e-4 | −0.014 |
| Taiwan | age40 | trained | 1 | 0.165 | 0.170 ± 0.103 | 0.440 ± 0.279 | 2.1e-5 | −0.049 |
| Taiwan | age40 | trained | 2 | 0.302 | 0.491 ± 0.265 | 0.544 ± 0.290 | 0.47 | −0.005 |

TCAV is the weakest tool here. At the last layer the trained model's score is not different from random directions (p = 0.059), and across the three seeds it is 0.47, 0.15 and 0.78. The gradient cosine is near zero everywhere (at most 0.06 in size), so the probe direction is almost at right angles to what the output is sensitive to. Report TCAV with this caveat, not as a headline.

## 8. Removal and steering (notebook 03, parts C and D)
Source: `results/taiwan_{attr}_removal.csv`, `_swap.csv`, `_push.csv`, `_repeated_removal.csv`, `_seeds.csv`, `_alignment.csv`, `_all_token_erasure.csv`. Last layer, gender.
| Dataset | Model | Removed | Test AUC | DPD | EOG | Decision flips | Re-probe linear | Re-probe MLP |
|---|---|---|---|---|---|---|---|---|
| Taiwan | trained | nothing | 0.7672 | 0.0225 | 0.0466 | 0 | 0.549 | 0.555 |
| Taiwan | trained | probe CAV | 0.7672 | 0.0225 | 0.0466 | 0 | 0.550 | 0.546 |
| Taiwan | trained | mean difference | 0.7240 | 0.0055 | 0.0530 | 15.9% | 0.496 | 0.548 |
| Taiwan | trained | LEACE | 0.7563 | 0.0017 | 0.0667 | 6.3% | 0.495 | 0.544 |
| Taiwan | trained | LEACE within default groups | 0.7626 | 0.0178 | 0.0596 | 2.8% | 0.495 | 0.547 |
| Taiwan | trained | random direction (mean of 20) | 0.7673 | 0.0227 | 0.0467 | 0.04% | | |
| Taiwan | leak control | LEACE | 0.7677 | 0.0113 | 0.0651 | 0.9% | 0.530 | 0.952 |

Across seeds (LEACE, last layer): AUC after = 0.756, 0.751, 0.755. EOG before → after = 0.047 → 0.067, 0.062 → 0.109, 0.051 → 0.110. The equalized-odds gap got larger in all three seeds.

**Why (the alignment check, `taiwan_female_alignment.csv`):** the direction that separates women from men in the last-layer `[CLS]` vector is almost the same as the direction that separates defaulters from repayers.
| Model | Layer | Cosine(gender direction, default direction) | Group gap along it (in SD) |
|---|---|---|---|
| trained | 1 | −0.72 | 0.12 |
| trained | 2 | −0.90 | 0.11 |
| leak control | 2 | −0.69 | 0.35 |
| trained, age40 | 2 | 0.04 | 0.05 |

Other seeds at layer 2: −0.96 and −0.84. So in this model "gender" is not a separate feature. Women default less (20.8% vs 24.2%), so on average they sit slightly lower on the model's risk axis, and that small shift (0.11 SD) is all a linear tool can find. Removing it removes part of the risk score. That is why LEACE costs 0.011 AUC, flips 6.3% of decisions, equalizes denial rates (DPD 0.0225 → 0.0017) and does not help equalized odds.

Counterfactual swap (move a customer's `[CLS]` vector to the other gender's mean along the direction): mean absolute change in predicted default 0.0089, 0.96% of decisions flip. A random direction of the same length gives 0.0016 and 0.27%. Leak control: 0.0193 and 1.84%.

Push (add α × direction): mean predicted default goes from about 0.66 (α = −4) to 0.07 (α = +4) for both groups alike. Again, the direction acts as the risk axis.

Repeated removal of probe directions (INLP-style, `_repeated_removal.csv`): trained model unchanged after 8 rounds (AUC 0.7672, re-probe about 0.55). Leak control: linear re-probe falls 0.878 → 0.736, MLP re-probe stays about 0.94.

All-token erasure at layer 1 (`_all_token_erasure.csv`): trained AUC 0.7586, last-layer re-probe 0.551 (unedited 0.549). Leak control re-probe 0.874 (unedited 0.878): later layers rebuild gender from what is left, so a one-layer linear edit does not remove a strongly present attribute.

Age 40+: nothing to remove. LEACE leaves AUC at 0.768 and EOG at 0.013 (from 0.014).

Answer to "is it used, and what does removing it cost?": the model's output does move with the gender direction, but only because that direction is the risk direction. Removing it buys demographic parity at a cost of 0.011 AUC and a larger equalized-odds gap. There is no evidence of a gender signal the model uses apart from risk.

## 9. SAE (notebook 05)
Source: `results/taiwan_sae_health.csv`, `taiwan_female_sae_summary.csv`, `_sae_features.csv`, `_sae_seeds.csv`, `_sae_ablation.csv`
| Dataset | Variance explained | Avg active features | Dead features | Best feature AUC (trained) | Best feature AUC (untrained) | Linear probe AUC |
|---|---|---|---|---|---|---|
| Taiwan | 0.998 | 73.5 of 512 | 5 | 0.547 (0.543 ± 0.005 over 3 SAE seeds) | 0.529 | 0.549 |

Top features in plain words: the features most related to gender are risk features, for example one that fires on customers with clean recent payment status (default rate 10.5% among its top 200 customers). No feature is a "gender feature". Turning off the top 20 leaves AUC at 0.7648 and the re-probe at 0.544, the same as turning off 20 random features (0.7672, 0.550). The SAE is not very sparse (73 active features on average), so treat it as a discovery tool only.

## 10. Fairness audit and comparison (notebook 06)
Source: `results/taiwan_{attr}_audit.csv`, `_tradeoff.csv`
| Dataset | Gap | Value [95% interval] | Chance level | p-value |
|---|---|---|---|---|
| Taiwan, female | EOG | 0.0466 [0.013, 0.113] | 0.027 | 0.149 |
| Taiwan, female | DPD | 0.0225 [0.003, 0.051] | 0.021 | 0.456 |
| Taiwan, female | TPR gap | 0.0466 [0.004, 0.113] | 0.025 | 0.149 |
| Taiwan, female | FPR gap | 0.0158 [0.001, 0.043] | 0.009 | 0.211 |
| Taiwan, age40 | EOG | 0.0142 [0.005, 0.086] | 0.029 | 0.797 |

The transformer's gaps before any edit are not distinguishable from what shuffled group labels give. This sets the framing: on Taiwan there is little unfairness to remove, so the report's Taiwan claim is about what the tools show, not about a fairness gain.

AUC by group: 0.751 (men), 0.779 (women). xAUC: 0.762 and 0.768.

| Dataset | Method | Test AUC | EOG [95% interval] | DPD | Uses gender at decision time? |
|---|---|---|---|---|---|
| Taiwan | original model | 0.7672 | 0.047 [0.014, 0.115] | 0.0225 | no |
| Taiwan | group cutoffs | 0.7672 | 0.079 [0.020, 0.144] | 0.0049 | yes |
| Taiwan | reweighting | 0.7657 | 0.038 [0.009, 0.104] | 0.0253 | training only |
| Taiwan | fairness penalty λ=1 | 0.7619 | 0.072 [0.018, 0.130] | 0.0197 | training only |
| Taiwan | fairness penalty λ=5 | 0.7589 | 0.054 [0.012, 0.119] | 0.0206 | training only |
| Taiwan | fairness penalty λ=25 | 0.7534 | 0.045 [0.010, 0.108] | 0.0216 | training only |
| Taiwan | LEACE | 0.7563 | 0.067 [0.016, 0.140] | 0.0017 | fit only |
| Taiwan | LEACE within default groups | 0.7626 | 0.060 [0.015, 0.128] | 0.0178 | fit only |

Every EOG interval overlaps every other. No method is distinguishable from the original model on equalized odds. LEACE and group cutoffs do reduce DPD (denial-rate gap), LEACE at a cost of 0.011 AUC and group cutoffs at no AUC cost.

## 11. What the Taiwan results say, in four sentences
1. The transformer matches the tabular baselines (0.767 vs 0.774).
2. Gender is no more readable from the trained model than from an untrained copy or the raw features, while the same tools read it clearly from a model that was given gender.
3. The only gender-related direction is the risk direction (cosine −0.90), so removing it trades accuracy for equal denial rates and does not improve equalized odds.
4. The baseline gaps are within noise on 4,500 test customers, so Taiwan cannot show a fairness gain; Home Credit (about 43,700 test applicants, larger gaps in section 4) is the dataset that can.

## 12. Architecture sweep on Taiwan (`scripts/sweep_taiwan.py`, Dec 16)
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
