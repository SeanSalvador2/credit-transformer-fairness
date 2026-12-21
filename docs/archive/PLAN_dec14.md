# Project plan
Last updated: Dec 14, 2026 (rewritten for the Dec 20 deadline). The Nov 7 version is in git history / the old zip.

**Scope (Sean, Dec 14): both datasets, full pipeline.** Taiwan runs first because it needs no GPU and gives a complete result early. Home Credit follows as soon as a GPU is available.

## Where things stand
| Piece | Notebook | Status |
|---|---|---|
| Data, EDA, baselines, proxy check | 01 | built and tested in November; ☐ run on Bouchet |
| Taiwan transformer + controls | 02 | ☑ run on real Taiwan data Dec 15 (cloud run) |
| Probes, TCAV, steering (either dataset) | 03 | ☑ Taiwan (gender and age) Dec 15; ☐ `"hc"` |
| Home Credit transformer + controls, payment history only | 04, `INPUTS = "payments"` | ☑ run on Bouchet Dec 16 (3 seeds) |
| Home Credit transformer + controls, **rich inputs** (application form, bureau, cards, earlier applications) | 04, `INPUTS = "rich"` | ☑ run on Bouchet Dec 16 (3 seeds) |
| SAE (either dataset) | 05 | ☑ Taiwan, Home Credit payments, Home Credit rich (Bouchet, Dec 16) |
| Fairness audit + standard mitigations (either dataset) | 06 | ☑ all three models, gender and age (Bouchet, Dec 16) |
| Field ablation on the rich-input model (which inputs make it encode gender) | `scripts/rich_field_ablation.py` via `scripts/run_extras.sbatch` | written Dec 16, code-tested on stand-in; ☐ run on GPU |
| Report | `docs/report/` | draft with all three models written in (Dec 16); ☐ related work, field ablation subsection, compile on Overleaf, your own wording |

### Added Dec 15: the rich-input Home Credit model
**Why.** Taiwan showed that payment history alone carries almost no gender signal, so the tools had little to find. A real lender's model also sees the application form and the applicant's other credit. Those fields (occupation, employer type, family status, income) say much more about who the applicant is, so this is the realistic place for gender to leak in.

**What.** Notebook 04 now has an `INPUTS` switch. `"payments"` is the original model. `"rich"` adds one extra token built from `application_train.csv` plus summaries of `bureau.csv`, `credit_card_balance.csv` and `previous_application.csv`. Gender and date of birth are never inputs. Both models are kept, and notebooks 03, 05 and 06 run on either (`DATASET = "hc"` or `"hc_rich"`).

**What it tests.** Three predictions, each of which can fail:
1. The tree proxy check on the rich inputs reads gender much better than 0.557.
2. The trained rich model's gender probe rises above its untrained floor (on Taiwan it did not).
3. The gender direction is less aligned with the risk direction than on Taiwan (cosine −0.90), so LEACE is cheaper and may reduce the gaps.

Whatever the outcome, the side-by-side of payment-only and rich inputs is the paper's main comparison. Run order: `SETUP.md`, last section.

"Code-tested on stand-in data" means every cell ran without errors on made-up data with the same columns. **Update Dec 15:** notebooks 02, 03, 05 and 06 have now been run on the real Taiwan data; the numbers are in `RESULTS.md` sections 5 to 11 and the notebooks with outputs are in `notebooks/executed/`. **Update Dec 16:** the whole pipeline ran on Bouchet for all three models (`scripts/run_all.sbatch`); `RESULTS.md` sections 5 to 11 quote that run. Still to run: `scripts/run_extras.sbatch` (field ablation on the rich-input model).

## Day by day
| Day | Goal | Notebooks | Needs |
|---|---|---|---|
| **Mon Dec 14** (tonight) | Fix the `tdl` env. Run 01 part A (Taiwan). | 01 | CPU |
| **Tue Dec 15** | Taiwan end to end: 02 → 03 → 05 → 06. Copy numbers into `RESULTS.md`. Read the results against the "how to read" notes in each notebook. Start the Kaggle download for Home Credit and run 01 part B. | 02, 03, 05, 06, 01-B | CPU (about 15 min total for Taiwan) |
| **Wed Dec 16** | Home Credit transformer. Tune if below target (steps are listed in notebook 04). | 04 | **GPU**, 32 GB RAM |
| **Thu Dec 17** | Home Credit analysis: 03, 05, 06 with `DATASET = "hc"`. Rerun 03 parts B–D with `ATTR = "age40"` on both datasets. | 03, 05, 06 | GPU |
| **Fri Dec 18** | Figures and tables final. Write Method + Experiments. Stretch goal only if everything above is done. | — | — |
| **Sat Dec 19** | Write Results, Discussion, Limitations, Related Work. Full draft by end of day. | — | — |
| **Sun Dec 20** | Proofread, check every number against `results/*.csv`, check citations, submit. | — | — |

### Bouchet outage (banner, Dec 14)
Half of the compute nodes are down for a chiller problem, with a fix expected around Wed Dec 16. Plan around it:
- **Taiwan needs no GPU.** It can run on a CPU node, or on a laptop, in minutes. Do all of Taiwan while the queue is slow.
- **Home Credit data prep (01 part B) is CPU only** and can be done before a GPU frees up.
- **Submit the Home Credit training as a batch job early** (`scripts/run_notebook.sbatch`), so it waits in the queue while you work on Taiwan.
- **If no GPU by Thu Dec 17 morning:** run notebook 04 on Google Colab (free T4 is enough; upload `hc_sequences.parquet`, `hc_splits.csv`, `application_train.csv`), or set `QUICK = True` for a 20,000-applicant version on CPU and say so in the report.
- **If Home Credit cannot be finished at all:** the report is Taiwan as the full study, Home Credit as far as it got, and the gap is stated plainly.

## Run order and what each notebook needs
```
01 (both parts) ──► 02 ──► 03 [taiwan] ──► 05 [taiwan] ──► 06 [taiwan]
        │
        └────────► 04 ──► 03 [hc] ──────► 05 [hc] ──────► 06 [hc]
```
03, 05 and 06 have `DATASET = "taiwan"` in their first code cell. Change it to `"hc"` for Home Credit. Outputs are saved with the dataset name in front, so the two runs do not overwrite each other.

## What changed from the November plan, and why
| Change | Why |
|---|---|
| **Positive control**: a twin model that is given gender as an input (02 §7, 04 §6) | Raw history predicts gender weakly, so a null result is likely. The control shows the tools find gender when it is there. (Glocker et al. 2023) |
| **Ceiling**: the same architecture trained to predict gender directly (02 §7b, 04 §6b) | A probe can't find more than the inputs contain. Probes are read between the untrained floor and this ceiling. (Pimentel et al. 2020) |
| **Main removal method is LEACE-style**, with plain projection and repeated removal (INLP) as comparisons | Projecting out the probe direction leaves gender linearly readable; projecting out the mean difference removes default signal that lies along it. LEACE avoids both. (Belrose et al. 2023; Kumar et al. 2022) |
| **Label-conditional removal** (within repayers and within defaulters) | Plain removal targets equal denial rates. Our main metric is the equalized-odds gap. (Hardt et al. 2016) |
| **Random-direction control, MLP re-probe, counterfactual swap** for every intervention | Separates "removing gender" from "removing anything"; linear removal only blocks linear readers. (Elazar et al. 2021) |
| **Bootstrap intervals, permutation test, 3 seeds** | Baseline gaps are 0.02–0.05 on about 4,500 test customers and may not differ from zero. (L14 p46–51; Hurlin et al. 2024) |
| **Notebook 06**: group cutoffs and a fairness penalty as comparison methods | Steering needs something to be compared with. (L14 p25, p31–44) |
| **SAE is a discovery tool**, trained on the untrained model too | SAE features lose to simple directions for steering and can look interpretable on random networks. (Wu et al. 2025; Heap et al. 2026) |
| One analysis notebook for both datasets instead of one per dataset | Same code, same definitions, half the places for bugs |
| No `pos_weight` | It does not change AUC and it distorts predicted probabilities |

## Success criteria (restated Dec 14)
1. **Model quality.** Transformer within about 0.02 AUC of the best tree baseline on each dataset.
2. **Encoded?** A clear answer: the trained model's gender probe compared with the untrained floor, the ceiling, and the proxy check, with bootstrap intervals; and the leak control near 1.0.
3. **Used, and at what cost?** *If* the baseline equalized-odds gap is distinguishable from zero (notebook 06 part A): at least one edit that does not use gender at decision time lowers the gap with non-overlapping bootstrap intervals at an AUC cost of at most 0.02, and its place on the accuracy–fairness plot is compared with the Lecture 14 methods. *If the baseline gap is not distinguishable from zero*, this criterion does not apply and the report says so; the result is then the encoded/used analysis and the leak control.

## Claims to avoid in the report
- "Gender is removed." Linear removal blocks linear probes only; report the MLP re-probe.
- "The model does not use gender" on TCAV alone. Use the removal, swap, and random-direction results.
- "First TCAV on tabular data" or "first steering for fairness in a tabular transformer." Both exist (see `docs/literature/`).

## Stretch goals (only after the full draft exists)
- Truncated histories: probe after only the first $k$ records (Home Credit).
- Label budget: fit the LEACE direction with 1%, 5%, 25% of gender labels.
- Erase at every token of a layer instead of only `[CLS]`.
- TabCBM-style concept model on Taiwan (the paper Prof. Ying recommended) as a by-design comparison.

## Risks and fallbacks
| Risk | Fallback |
|---|---|
| No GPU because of the outage | See "Bouchet outage" above |
| Home Credit transformer below the AUC target | Tuning steps in notebook 04; otherwise report the gap honestly |
| Probes near the floor (gender not rebuilt) | A real finding. The leak control and ceiling make it credible. Shift emphasis to age (proxy AUC 0.65 on Home Credit) |
| Baseline fairness gap not distinguishable from zero | Say so. Criterion 3 does not apply. The leak control still demonstrates the intervention |
| SAE finds no clean gender feature | Report as a negative result; directions carry the analysis |
| Out of time | Cut in this order: stretch goals, age on Home Credit, SAE on Home Credit, notebook 06 on Home Credit. Keep probes + TCAV + LEACE on both datasets |
