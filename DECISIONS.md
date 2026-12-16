# Decision log
Every design choice and why. Use this when writing the milestone and final report. Add new entries at the bottom of each section with the date.

## Research scope
| Decision | Why | When |
|---|---|---|
| Gender is the primary protected attribute; age is secondary | ECOA / Reg B bans sex in credit decisions outright. Age may be used in validated scoring systems as long as applicants 62+ aren't disadvantaged, so it's a less clean case. | Oct 2026 (proposal) |
| Age as a binary label: `age40` = 40 or older | gives probes and fairness metrics a simple two-group split, matching gender | Nov 7 |
| Methods: probes, TCAV, SAE, steering (no LEACE / concept erasure) | stick to methods covered in class (L06, L07) | Oct 2026 |
| Framed as applying + evaluating, with steering as a fairness intervention as the small extension | these tools haven't been tested on credit-sequence models; novelty isn't graded | Oct 2026 |

## Data
| Decision | Why | When |
|---|---|---|
| Home Credit = main, Taiwan = pilot | Home Credit has real payment sequences + gender/age + default. Taiwan is small and clean for debugging, and gives a second setting (cards vs. installment loans, 6 steps vs. long histories). | Oct 2026 |
| No synthetic dataset | kept the scope small | Oct 2026 |
| **Inputs = payment history only** | matches the proposal and keeps the question clean. Application fields (income, occupation, family) are likely gender proxies themselves, and `EXT_SOURCE` scores are black boxes. Cost: lower AUC (Home Credit history-only ≈ 0.64 vs. ≈ 0.76 with application fields + `EXT_SOURCE`). | Nov 7 |
| Home Credit history = `installments_payments.csv` only | simplest table with clear per-payment records (due, paid, days late). Other history tables are the fallback if the model is too weak. | Nov 7 |
| Keep the most recent `MAX_LEN = 128` records | median history is 25 and the 99th percentile is 187; only 5.2% of applicants are truncated | Nov 7 |
| Drop applicants with no installment history (5.2%) and `CODE_GENDER = XNA` (4) | nothing to model / unknown label | Nov 7 |
| Missing payments: paid amount → 0, days late → 0, plus a `missing_payment` flag | keeps every record numeric without hiding that it was missing | Nov 7 |
| Partial payments kept as separate records | simplest; the model sees every payment row | Nov 7 |
| Taiwan: `PAY_0` renamed to `PAY_1`; index 1 = Sep 2005 (newest), 6 = Apr 2005 | the original skips `PAY_1`, which is confusing next to `BILL_AMT1` | Nov 7 |
| Taiwan: no recoding of `EDUCATION` / `MARRIAGE` | they aren't model inputs | Nov 7 |

## Splits and evaluation
| Decision | Why | When |
|---|---|---|
| 70 / 15 / 15 train / val / test, stratified on the label, `SEED = 42`, saved by customer ID | every notebook uses the same customers in each split, so results are comparable | Nov 7 |
| Performance metric = AUC | default is rare (8% in Home Credit), so accuracy is misleading | Oct 2026 |
| Decision rule for fairness: deny the riskiest applicants, with denial rate = training default rate | turns scores into decisions consistently across models | Oct 2026 |
| **Main fairness metric = EOG**; also report DPD and DIR | men default more in both datasets, so even a perfect model has DPD ≠ 0; EOG compares errors instead | Oct 2026 |
| Gender-proxy check = gradient-boosted tree predicting gender from the baseline features | the "raw history" reference the probes must beat | Oct 2026 |

## Models
| Decision | Why | When |
|---|---|---|
| Baselines: logistic regression, random forest, gradient boosting on 16 summary features of the same 128 records | the proposal promised tree baselines; using the same records keeps the comparison fair | Nov 7 |
| Transformer: TabBERT-style, one token per record, `[CLS]` token, 2–4 layers, d = 64–128 | small enough to train fast and inspect; follows Padhi et al. 2021 | Oct 2026 |
| **2-layer MLP head instead of a linear head** | with a linear head, the gradient of the output with respect to the final `[CLS]` vector is the same for every customer, so TCAV at that layer can only score 0 or 1 | Nov 6 |
| **Probe control = untrained (random-init) model, not shuffled labels** | a shuffled-label probe scores ~0.5 on held-out data no matter what, so it tests nothing. The random-init model separates gender that passes straight through from the inputs from gender the model learned. | Oct 2026 |
| Save the random-init model right after creating it (same seed) | the control has to be the exact same architecture and initialization | Nov 6 |

## Write-up
| Decision | Why | When |
|---|---|---|
| 7 references in the proposal | the long list read as obviously AI-assisted | Oct 2026 |
| AI use is allowed in the course (L01 p9), but mistakes from not understanding the material are penalized more | be able to explain every number and method in your own words | Oct 2026 |

## Added Dec 14, 2026 (full pass before the final report)
| Decision | Why | When |
|---|---|---|
| Scope: both datasets, full pipeline; Taiwan first | Sean's choice. Taiwan needs no GPU, so it gives a complete result while Bouchet is short of nodes | Dec 14 |
| LEACE is now in scope (reverses the October "no LEACE" decision) | Sean: going beyond the lectures is encouraged. Plain projection, which is what the lectures' steering amounts to, either leaves gender linearly readable (probe direction) or removes default signal (mean-difference direction) | Dec 14 |
| Positive control = same model given `female` as an extra input token | Known-answer test for every tool; makes a null result on the real model believable | Dec 14 |
| Ceiling = same architecture trained to predict the attribute | The proxy check uses summary features and may understate what the raw sequence holds | Dec 14 |
| Taiwan tokens: status is categorical (embedding), bill and paid are signed-log + standardized; order oldest → newest | Status codes −2/−1/0 are kinds of month, not a scale; money columns span six orders of magnitude | Dec 14 |
| Home Credit tokens: 11 numeric features per record (how the payment went + where it sits in the history); padding in front so the newest record is always last | The baselines' top features were history span and installment size, so the transformer needs the same raw information | Dec 14 |
| Taiwan model: 2 layers, d = 64, 4 heads. Home Credit: 3 layers, d = 64 | Small enough to inspect; more layers for the longer sequence | Dec 14 |
| Pre-norm transformer layers, final LayerNorm before the head | Keeps the `[CLS]` vector a clean running sum that later layers add to, which is what we edit | Dec 14 |
| No `pos_weight` in the loss | Does not change AUC; keeps predicted probabilities calibrated | Dec 14 |
| Probing starts at layer 1 | Before layer 1 the `[CLS]` vector is the same for every customer | Dec 14 |
| Linear probes fit with our own Newton solver (`LinearProbe` in `src/utils.py`) | Same model as sklearn's logistic regression, about 100× faster; TCAV and steering need hundreds of fits | Dec 14 |
| TCAV significance: 30 CAVs for the attribute (random halves of train) vs. 30 random-label CAVs, two-sided t-test; also report the gradient cosine | Random directions give TCAV scores far from 0.5, so the score alone means little | Dec 14 |
| Edits are applied to the `[CLS]` vector at one layer; the main results use the last layer | An earlier-layer `[CLS]` edit leaves gender in the record tokens, which later layers can re-read | Dec 14 |
| Every intervention is compared with removing random unit directions (mean of 20) | Separates the effect of removing gender from the effect of removing anything | Dec 14 |
| On Home Credit, probes and directions are fit on a random 30,000 training applicants and evaluated on all test applicants | Keeps hundreds of fits fast; 30,000 is plenty for 64 dimensions | Dec 14 |
| Fairness uncertainty: bootstrap 95% intervals (1,000 resamples; 300 on Home Credit) and a permutation test that shuffles group labels within default / repay | Gaps are small relative to test-set noise | Dec 14 |
| Comparison methods: group-specific cutoffs (post-processing) and a mean-logit-gap penalty (in-processing) | The two families from Lecture 14 that fit an already-defined model. Group cutoffs use gender at decision time, so they are a reference point, not a deployable option | Dec 14 |
| SAE: width 8×d, L1 penalty, unit-norm decoder columns, on the last-layer `[CLS]`; also trained on the untrained model | Discovery tool; the untrained-model SAE is the control | Dec 14 |
| Report template: NeurIPS style (same as the proposal) until Canvas says otherwise | The proposal rubric pointed to the NeurIPS Overleaf template; switching style files later is a two-line change | Dec 14 |

## Added Dec 15, 2026 (first real Taiwan run)
| Decision | Why | When |
|---|---|---|
| Taiwan data for the cloud run came from the `ethicml` PyPI package's bundled copy of the UCI file | The UCI site is blocked from the cloud workspace. Verified: 30,000 rows, default rate 0.2212, and notebook 01 reproduces the November baselines to four decimals. On Bouchet, keep using the UCI `.xls` | Dec 15 |
| Reference for "how much gender could be read" = the larger of the proxy check and the ceiling model | The ceiling transformer (0.550) came out below the tree proxy check (0.583) | Dec 15 |
| Added a gender-vs-risk alignment check (cosine between the gender and default mean-difference directions) | It explains every removal result: cosine is −0.90 at the last layer | Dec 15 |
| Report TPR gap and FPR gap after every edit, not just EOG | Shows which error rate an edit moves | Dec 15 |
| Added all-token erasure, 3 SAE seeds, a reweighting baseline (L14 p27-30) and xAUC | From the literature review's list | Dec 15 |
| Taiwan framing: a tools-and-controls result, not a fairness gain | The baseline EOG (0.047) has permutation p = 0.149 | Dec 15 |
| TCAV is reported with a stability caveat | Last-layer score is 0.47, 0.15, 0.78 across seeds and p = 0.059 against random directions | Dec 15 |

## Added Dec 15, 2026 (rich-input Home Credit model)
| Decision | Why | When |
|---|---|---|
| Add a second Home Credit model with rich inputs, next to the payment-only model | Sean: make it realistic, so gender has a real chance to be picked up. Comparing the two is a finding in itself | Dec 15 |
| Rich inputs enter as one extra token (features → 2-layer MLP, hidden 128 → d) | Smallest change to the model; `[CLS]` stays the thing we probe and edit, so notebooks 03, 05, 06 work unchanged | Dec 15 |
| Other credit tables are summarized to one row per applicant, not fed as sequences | Keeps one sequence type; a second sequence per table is a later extension | Dec 15 |
| `CODE_GENDER` and `DAYS_BIRTH` are excluded; occupation, employer type, family status, children are kept | Gender and age are the audited attributes. The others are allowed inputs in public Home Credit models and are the likely proxies, which is the point of the test. `EXCLUDE_AGE = False` adds age back | Dec 15 |
| Building-description columns (`*_AVG`, `*_MODE`, `*_MEDI`) skipped | Missing for most applicants | Dec 15 |
| Missing numbers: training median plus a "was missing" flag if more than 5% missing; rare categories (under 1%) merged | Standard handling; keeps the feature count near 100 | Dec 15 |
| Rich model's reference numbers come from a tree model on the rich inputs (`hc_rich_tree_check.csv`, `hc_rich_proxy.csv`) | The notebook 01 baselines and proxy check only use payment summaries | Dec 15 |
| Report tables are generated from the CSVs by `scripts/make_report_assets.py` | No hand-copied numbers; Home Credit rows appear when the results do | Dec 15 |

## Added Dec 16, 2026 (architecture sweep)
| Decision | Why | When |
|---|---|---|
| Keep the base Taiwan model (d = 64, 2 layers) | 18 variants in width, depth, heads, dropout, learning rate and weight decay all land between 0.760 and 0.769 test AUC; none beats the base by more than seed noise, and the three findings hold for every one | Dec 16 |
| Architecture follows TabFormer/CoLES (one token per record) with FT-Transformer-style record embedding and a `[CLS]` readout; no pretraining, no field-level hierarchy | Small and easy to inspect; say this plainly in the paper | Dec 16 |
| Taiwan with customer fields (credit limit, education, marital status) is reported as a side experiment, not the main model | It reaches 0.777 AUC and makes age readable (probe 0.69), a small preview of the rich-input Home Credit question; it has no leak control or full audit yet | Dec 16 |

## Open questions (Dec 14)
- [ ] Final report rubric and required template (check Canvas).
- [x] Is the baseline equalized-odds gap distinguishable from zero? Taiwan: no (p = 0.149). Home Credit: not run yet.
- [x] SAE health on Taiwan: variance explained 0.998, 5 dead features, but 73 active features on average, so not very sparse. A larger `lam` is worth one try.

## Dec 16 (after the Bouchet run)

- The Bouchet GPU run of Dec 16 (all notebooks, three datasets: taiwan, hc, hc_rich) is the canonical set of
  results. RESULTS.md sections 5 to 11 now quote it. The architecture sweep (section 12) is still the cloud CPU run.
- `results/transformer_auc.csv`, `transformer_fairness.csv` and `taiwan_ceiling.csv` in the uploaded results were
  still the older cloud copies (the Bouchet versions were lost in a git stash). They were restored by hand from
  the Bouchet notebook 02 output. The numbers differ from the cloud run only in the fourth decimal.
- Prediction that failed: we expected rich inputs to give gender its own direction, separate from risk. Instead
  the gender direction lines up with the risk direction even more (cosine -0.92), so erasing gender still costs AUC.
- TCAV scores at the last layer change sign across seeds on every dataset. We report this as a negative finding
  and do not use TCAV for conclusions.
- Follow-up added: field ablation on the rich model (`scripts/rich_field_ablation.py`), one seed per variant.
  The mitigation comparison (notebook 06) is also one seed; only LEACE has three seeds.
