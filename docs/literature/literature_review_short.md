# Literature review, short version

Project: a small transformer reads credit payment histories and never sees gender. We ask three things. Is gender encoded inside it? Does it use that to predict default? What does removing it cost?

Full version: `literature_review_full.md` (same folder) and the Claude Doc at https://claude.ai/artifact/Mt5YGmnKkonpmBo9QkBcN7. Citations: `references.bib`.

## 1. The one-paragraph answer

Nobody has published this exact study. Credit fairness papers look at inputs and outputs. Papers that look inside models work on text and images. Bank papers on transaction transformers report accuracy and say nothing about fairness. So the project fills a real gap, but five recent papers come close and must be cited, and the literature says the current plan needs a few more controls to be convincing.

## 2. Findings in plain terms

| What the literature says | Plain meaning | What to do |
|---|---|---|
| A probe finding gender does not mean the model learned or uses it (Glocker 2023, Ravichander 2021) | Gender can be read off even a random, untrained network, because it is already in the inputs | Keep the untrained-model control. Add a "ceiling" model trained directly to predict gender, and a "positive control" model that is given gender |
| A layer cannot hold more gender information than the input (Pimentel 2020) | The real question is how much of the available signal survives, not whether any exists | Plot every probe between the untrained floor and the ceiling |
| Directions found by a probe pick up anything correlated with gender (Kumar, Tan, Sharma 2022) | Men default more here, so a "gender direction" partly points along "risk". Deleting it can delete real signal | Use LEACE or mean-difference projection as the main removal method. Compare against random directions |
| Linear removal only blocks linear readers (Elazar and Goldberg 2018) | A small neural net can often still recover what was "removed" | Re-probe with the MLP probe after every edit. Never write "gender is removed" |
| Removing gender information targets equal approval rates, not equal error rates (Hardt 2016, Zhao and Gordon 2019) | Our main metric is the equal opportunity gap, which is a different goal when base rates differ | Also remove a direction fitted separately within defaulters and non-defaulters |
| SAEs lose to simple baselines on known concepts and look "interpretable" even on random networks (AxBench 2025, Heap 2026) | The SAE is good for discovering what the model builds, weak as the fairness fix | Use it for a case study. Train it on the untrained model too, with 3 seeds |
| On Taiwan, few fairness tests reject once gender is not an input (Hurlin 2024) | Our baseline gaps (0.02 to 0.055) may be noise | Put confidence intervals on the baseline gap before claiming any reduction |
| US law bars using sex at decision time (Kumar, Hines, Dickerson 2022) | Group thresholds from Lecture 14 work best but a lender cannot use them | Frame steering as the fix that is blind at decision time. Cite Lipton 2018 for the counterargument |

## 3. The papers closest to ours

| Paper | What they did | How we differ |
|---|---|---|
| Navya et al. 2026 | Taiwan data. Predicted gender from the other features at AUC 0.65 | Input level only. We look inside a neural model and intervene. Our 0.583 is lower because we exclude age and marital status |
| Tripathy and Buckmann 2026 (Bank of England) | LLMs making mortgage decisions look fair on outputs, yet steering a hidden race direction flips decisions | LLMs reading names, not a model trained on payments |
| Anderson et al. 2026 | Steering for fairness in a tabular transformer (TabPFN) on COMPAS | The attribute is an input there. No probes, TCAV, SAE or credit data |
| Glocker et al. 2023 | Framework for "encoded" versus "used", on chest X-rays | Same logic, different field |
| Pendyala and Choi 2022; Mincu et al. 2021 | TCAV already applied to tabular data and to time series | We cannot claim that step as new |

## 4. TabCBM, the paper Prof. Ying recommended

**Citation.** Espinosa Zarlenga, Shams, Nelson, Kim, Jamnik. "TabCBM: Concept-based Interpretable Neural Networks for Tabular Data." Transactions on Machine Learning Research, 2023. Code: https://github.com/mateoespinosa/tabcbm (TensorFlow/Keras).

**The idea in one sentence.** Instead of explaining a black box afterwards, build the network so every prediction must pass through a small set of "concepts" that a person can inspect and correct.

**What a concept is for a table.** Images have obvious concepts (stripes, wheels). Tables do not. TabCBM defines a concept as a nonlinear function of a small group of related features. Toy example for us: "pays late in winter months" would be a concept built from a few payment-status columns.

**How it works.**

1. Each concept learns a mask that picks which input features it looks at.
2. A small network per concept turns the masked features into a score between 0 and 1.
3. The final predictor sees only the concept scores.

**What it is trained to do.** The loss has the task loss plus three regularisers: coherence (similar rows get similar concept scores), diversity (concepts use different features) and specificity (each mask uses few features). Concept labels are optional; it works with none, some or all.

**Interventions.** A person can overwrite a concept score at test time and the prediction updates. This is the built-in version of what we do by steering.

**Why it matters for our project.**

- It is the opposite design choice to ours. We audit a normal model after training (post hoc). TabCBM makes the model interpretable by construction. The report should say this and name TabCBM as the alternative.
- It suggests a clean experiment if time allows: train a TabCBM-style model on the Taiwan features and check whether any learned concept's mask and score track gender. That gives a third view next to probes and SAE features.
- Known weakness to mention: bottleneck concepts leak extra information (Mahinpei 2021, Havasi 2022). So a bottleneck does not guarantee gender-free concepts, which is the same problem we study.
- Its masks work on a fixed set of columns. Our Home Credit input is a variable-length sequence, so TabCBM fits Taiwan directly and Home Credit only through summary features.

**What I could not verify.** The full paper PDF sits on OpenReview, which this workspace cannot reach, so the points above come from the abstract, the code repository's documentation and a 2024 survey. I did not confirm the list of datasets, baselines or accuracy numbers. From memory, one of its real datasets is FICO HELOC, a credit dataset, which would make it even more relevant; check this in the paper before citing it.

## 5. What changes in the plan

1. Add the gender ceiling model and the positive-control model.
2. Main removal method: LEACE or whitened mean-difference; INLP as comparison; random directions as control.
3. Fit a label-conditional direction as well as the plain one.
4. Edit at the final [CLS] vector before the head, or at every token of a layer.
5. SAE for discovery only, with untrained-model and seed controls.
6. Confidence intervals and a fairness test on the baseline gap first.
7. New "is it used" measure: move each customer's gender component to the other group's mean and report how much predicted default changes.
8. Report calibration by group and a threshold-free gap next to the equal opportunity gap.

## 6. If the effect turns out small

This is the likeliest outcome and it is still a result. It would mean payment histories alone carry little gender signal, in contrast to rich card-transaction data (gender predicted at AUC 0.86) and to Taiwan with demographic fields included (0.65). The plan's fallback to age still applies.

## 7. Reference check status

133 BibTeX entries. Those tagged OPENED were read on 15 Dec 2026. Those tagged MEMORY are standard references whose pages and author lists need a check against DBLP before submission.
