# Project walkthrough

*Snapshot from Dec 16, before the report was finished. Section 19 lists what was left at that point; all of it has since been done, and the final report is `docs/report/report.pdf`.*

*What we asked, what we built, what we tried and why, and what came out. Slide version: `walkthrough.pdf` in this folder.*

## 0. Do credit-history transformers rebuild gender?

A walkthrough of the whole project: what we asked, what we built, what we tried and why, and what came out.

- Course project, Trustworthy Deep Learning (CPSC 4710/5710), December 2026
- Everything here comes from the Bouchet GPU run of Dec 16 unless a slide says otherwise
- Lecture pointers are written as L07 p7 = Lecture 7, page 7

## 1. The question

A lender may not use gender, so gender is left out of the inputs. But a flexible model can rebuild it from other inputs (L14 p26).

- **Q1 Encoded:** can gender be read from the model's internal summary of an applicant?
- **Q2 Sensitive:** does the predicted risk change when that summary moves in the gender direction?
- **Q3 Used, and at what cost:** if we remove the gender direction, what happens to accuracy and to fairness gaps?
- Gender is the main protected attribute. Age 40+ is the second one.
- The usual fairness audit only looks at outputs (L14). The interpretability tools (L06, L07) let us look inside.

## 2. The data

Two public datasets. Gender and age are never model inputs. They are only used as labels for probes and for fairness metrics.

|  | Taiwan credit cards | Home Credit |
|---|---|---|
| Customers | 30,000 | 291,639 |
| History per customer | 6 monthly records | up to 128 payment records |
| Default rate | 22.1% | 8.2% |
| Share of women | 60.4% | 66.2% |
| Default rate, women vs men | 20.8% vs 24.2% | 7.1% vs 10.4% |
| Test set | 4,500 | 43,746 |

- Women default less often in both datasets. Keep this in mind: it explains most of what follows.
- Split 70/15/15, fixed for every experiment.

## 3. The model

A small transformer that reads the payment history like a sentence: one token per payment record.

- Each record becomes a vector (embedding of its categories + linear map of its numbers + position).
- A learned [CLS] token is added in front. After 2 layers (Taiwan) or 3 layers (Home Credit), the [CLS] vector is the model's summary of the customer.
- A small MLP head turns that summary into a default probability.
- Width 64, no pretraining. The design follows TabFormer / CoLES (record tokens) and FT-Transformer ([CLS] readout).
- Kept small on purpose so we can inspect it. A sweep of 21 variants later showed size does not matter here (slide 15).

## 4. Three models, from clean to realistic

The same pipeline was run on three models. The third one was added halfway through, and it is where the main result is.

| Model | Inputs | Transformer AUC | Best tree baseline |
|---|---|---|---|
| Taiwan | 6 months of payment history | 0.767 | 0.774 |
| Home Credit, payments only | installment payment records | 0.644 | 0.635 |
| Home Credit, rich inputs | payments + application form + other credit (108 columns as one extra token) | 0.762 | 0.754 |

- AUC = chance that the model ranks a defaulter above a non-defaulter (0.5 = guessing). Mean of 3 training seeds.
- The transformer ties with trees, which is the normal result on tabular data.
- In the rich model, gender and date of birth are still excluded. Occupation, employer type and family status are kept.

## 5. The controls (why any of the numbers mean something)

Every tool gives some number on any model. So each result is read next to a control built for it.

| Control | What it is | What it protects against |
|---|---|---|
| Untrained copy (floor) | same model, random weights | a probe can score above chance on a random network |
| Tree proxy / ceiling | a model trained to predict gender from the inputs | knowing how much gender the inputs contain at all |
| Leak control (twin) | same model, but given gender as an input | a tool that finds nothing because it is broken |
| Random direction | remove a random direction instead | any edit changes predictions a little |
| 3 seeds, bootstrap intervals, permutation test | repeat and resample | reading noise as a finding (L14 p46-51) |

## 6. How the project went (and why each step)

| When | What | Why |
|---|---|---|
| November | Tree baselines, proxy check | reference AUCs; first sign that payment history carries little gender |
| Dec 14 | Notebooks 01-06 scaffold; scope set to both datasets | full pipeline end to end |
| Dec 15 | Literature review, then 8 design changes built in as v2 | add floor/ceiling/leak controls, LEACE, uncertainty, alignment diagnostic |
| Dec 15 | Taiwan run end to end (cloud CPU) | first real result: gender not encoded, erasure makes things worse |
| Dec 15 | Rich-input Home Credit model designed | Taiwan gave the tools nothing to find; real lenders use application data |
| Dec 16 | Architecture sweep on Taiwan (21 variants) | check the result is not an artifact of one model size |
| Dec 16 | Full run on Bouchet GPU, all three models | canonical results |
| Dec 16 | Field ablation on the rich model | find which inputs cause the gap |

## 7. Q1 on Taiwan: gender is not encoded

A probe is a small classifier that tries to read gender from the [CLS] vector (L07 p7). Trained model and untrained copy give the same answer.

- Gender probe: 0.553 trained vs 0.556 untrained. A tree on the raw inputs gets 0.583.
- The probe is not broken: on the twin model that is given gender it reads 0.94.
- Home Credit with payments only repeats this with 10 times more data: 0.532 vs 0.537.
- Conclusion: training on payment history does not make gender easier to read.

![taiwan_probe_auc.png](figures/taiwan_probe_auc.png)

## 8. Q1 with rich inputs: now it is encoded

With the application form and other-credit fields, training does make gender readable.

- Gender: 0.697 trained vs 0.616 untrained. Age 40+: 0.805 vs 0.705. Holds in all 3 seeds.
- The inputs contain much more (tree proxy 0.893), so the model keeps only part of it.
- This is the comparison the whole project turns on: what a model leaks depends on what it is fed.

![compare_gender_probe.png](figures/compare_gender_probe.png)

## 9. Q2: TCAV did not work here

TCAV (L06 p20-26) asks how often the prediction goes up when the summary moves in the gender direction. Its answer flipped between training seeds.

| Model | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---|
| Taiwan | 0.19 | 0.19 | 0.33 |
| Home Credit, payments | 0.03 | 0.17 | 0.68 |
| Home Credit, rich | 0.78 | 0.04 | 0.09 |

- A score above 0.5 means 'gender direction raises risk', below means 'lowers'. The rich model says both.
- Reason: the probe direction is almost at a right angle to what the output responds to (cosine at most 0.06), so TCAV counts the signs of near-zero numbers.
- We report this as a negative finding and rely on the interventions instead.

## 10. Q3 on Taiwan: erasing gender makes fairness worse

LEACE (a method beyond the lectures) removes everything a linear probe can read about gender, with the smallest possible change.

| Taiwan, seed 42 | AUC | Denial-rate gap | Equalized-odds gap |
|---|---|---|---|
| Original | 0.768 | 0.023 | 0.052 |
| After LEACE | 0.758 | 0.004 | 0.095 |
| Random direction removed | 0.768 | 0.022 | 0.052 |

- Equalized-odds gap (EOG, L14 p18-19) = the larger of the gaps in true-positive and false-positive rates between groups.
- The gap went up in all 3 seeds. And the original gap was not significant to begin with (p = 0.11).
- Why: the gender direction and the default-risk direction nearly coincide (cosine -0.88). Women default less, so they sit slightly lower on the risk axis. Erasing that removes risk information.

## 11. Q3 with rich inputs: erasure works, at a price

Here there is a real gap to remove (EOG 0.070, p < 0.01), and LEACE removes most of it in every seed.

- EOG before and after LEACE: 0.070 to 0.021, 0.055 to 0.014, 0.055 to 0.013.
- Cost: AUC 0.762 to 0.746.
- Our prediction was wrong: we expected rich inputs to give gender its own direction, apart from risk. Instead the two line up even more (cosine -0.92). That is why it costs accuracy.
- Age 40+: EOG 0.137 to 0.049, AUC cost 0.025.

![compare_leace_cost.png](figures/compare_leace_cost.png)

## 12. Limits of the edit

Three checks that keep the claim honest. We say 'linearly erased', never 'removed'.

- A nonlinear (MLP) probe still reads gender at 0.634 after LEACE (0.662 before).
- Removing the probe's own direction, even 8 times in a row, changes no decisions. The direction that best reads gender is not the one the output uses.
- Erasing at every token of an early layer is undone by later layers.
- Sparse autoencoder (L07 p15-32): no single feature carries gender (best feature 0.572 vs probe 0.659). The top 'gender' features are risk features.

## 13. Compared with the standard fixes (L14)

On the rich model, for gender, plain reweighting is the best trade.

| Method (rich model, gender) | AUC | EOG | Lecture |
|---|---|---|---|
| Original | 0.762 | 0.070 |  |
| Reweighting the training data | 0.760 | 0.012 | L14 p27-30 |
| Group cutoffs (uses gender at decision time) | 0.762 | 0.017 | L14 p41-44 |
| Fairness penalty, lambda = 1 | 0.750 | 0.021 | L14 p31-40 |
| LEACE | 0.746 | 0.021 | beyond lectures |
| LEACE within default groups | 0.745 | 0.011 | beyond lectures |

- Erasure's advantage: no retraining, and no gender needed at decision time.
- Caveat: one training seed per method here. Only the LEACE rows have 3 seeds.

![hc_rich_female_tradeoff.png](figures/hc_rich_female_tradeoff.png)

## 14. Which inputs cause the gap? (field ablation)

The rich model retrained 7 times, each time hiding one group of input fields.

- Hiding the job fields (occupation, employer type, income type, employment length): EOG 0.070 to 0.021 at only -0.003 AUC.
- That equals LEACE's gap at a fifth of the accuracy cost.
- But the model still encodes gender without job fields (probe 0.674 vs 0.603 untrained).
- So 'encoded' and 'causes a gap' are different things. A probe result alone does not show a fairness problem.
- The age gap survives every variant (0.10 to 0.16). One seed per variant.

![hc_rich_field_ablation.png](figures/hc_rich_field_ablation.png)

## 15. Things we tried that changed nothing, or failed

These are worth a line each in the paper, because they rule out easy objections.

- **Architecture sweep (Taiwan, 21 variants):** width 32-256, depth 1-6, heads, dropout, learning rate. AUC stays 0.760-0.769 and every finding holds for every variant.
- **TCAV:** unstable across seeds (slide 9).
- **SAE:** reconstructs well but is not sparse (76-101 active features of 512) and finds no gender feature.
- **Projecting out the probe direction:** no effect on decisions.
- **Prediction that rich inputs separate gender from risk:** wrong (slide 11).
- **Practical:** the Jupyter kernel died at 4 GB (memory is per core on Bouchet), fixed by 8 cores x 8 GB and lighter data packing; then everything moved to one resumable batch script.

![taiwan_sweep.png](figures/taiwan_sweep.png)

## 16. The findings in four lines

- **1.** From payment history alone (two datasets), the model does not rebuild gender, and erasing it does not help.
- **2.** With realistic application inputs, it does encode gender and age, and its decisions show significant gaps.
- **3.** Erasure then cuts the gender gap by about 70% in all three seeds, but costs accuracy, because the gender direction is nearly the risk direction.
- **4.** Simpler fixes do as well for gender: reweighting, or leaving out the job fields.
- **What carries over to a real audit:** the controls. Untrained floor, known-answer twin, random directions, the alignment cosine, repeated seeds.

*Caveats: field ablation and mitigation comparison are one seed; TCAV unusable; linear erasure leaves nonlinear signal; public data, one binary gender variable, one decision rule.*

## 17. Where to look

Everything is in the GitHub repo (credit-transformer-fairness) and in your Bouchet clone.

| If you want... | Open |
|---|---|
| All numbers with a plain reading of each | RESULTS.md (sections 5-11 main results, 12 sweep, 13 field ablation) |
| Why each design choice was made | DECISIONS.md (old plan: docs/archive/PLAN_dec14.md) |
| The paper draft | docs/report/report.tex (tables in docs/report/tables/) |
| Every plot | results/figures/ (named dataset_attribute_what.png) |
| Related work | docs/literature/literature_review_short.md |
| How to rerun | SETUP.md, scripts/run_all.sbatch, scripts/run_extras.sbatch |

## 18. The code, in reading order

Each notebook explains what it does and how to read its output before the code. Run versions with outputs are in notebooks/executed/.

| Notebook / script | What it does | Question |
|---|---|---|
| 01 data and baselines | builds the data, tree baselines, proxy check | setup |
| 02 Taiwan transformer | trains the model, untrained copy, twin, ceiling | setup |
| 04 Home Credit transformer | same, with INPUTS = payments or rich | setup |
| 03 probes, TCAV, removal, steering | the main analysis | Q1, Q2, Q3 |
| 05 sparse autoencoder | looks for a gender feature | Q3 |
| 06 fairness audit and mitigations | gaps with intervals; reweighting, penalty, cutoffs vs LEACE | Q3 |
| scripts/sweep_taiwan.py | 21 architecture variants | robustness |
| scripts/rich_field_ablation.py | hide one field group at a time | which inputs |
| src/model.py, src/interp.py, src/utils.py | the transformer; probes and LEACE; metrics | shared code |

## 19. What is left before Dec 20

No more runs are needed. The rest is writing.

- Compile the paper on Overleaf (it has never been compiled, so expect small LaTeX fixes).
- Fill the red placeholders: five related-work paragraphs, the data table and figure from your proposal, the AI-use statement.
- Rewrite the prose in your own words and make sure you can explain every number.
- Check the report against the Canvas rubric or template.
- Before submitting: verify the reference entries tagged MEMORY in references.bib.
