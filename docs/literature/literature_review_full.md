# Literature review: is gender encoded in a gender-blind credit transformer?

Dec 15, 2026 · @Sean Salvador

## Summary

No published work audits a payment-sequence credit transformer with probes, TCAV, SAEs and concept erasure together, so the project has a real gap to fill. Five recent papers come close and must be cited, and the literature points to eight changes to the design.

### Changes to the design

| # | Change | Why | Key sources |
| --- | --- | --- | --- |
| 1 | Add a **gender ceiling**: the same transformer trained end to end to predict gender from the raw sequences. Report every probe between the untrained floor and this ceiling. | A representation cannot hold more gender information than its input. The current proxy check (boosted trees on 16 summary features, AUC 0.583 Taiwan and 0.557 Home Credit) understates what the raw sequence carries, so a probe can beat it without the model having learned anything about gender. | Pimentel et al. 2020; Hewitt and Liang 2019; Glocker et al. 2023 |
| 2 | Add a **positive control**: a copy of the model that is given gender (as an input token or an auxiliary prediction head). Run the whole pipeline on it. | If probes, TCAV and erasure do not light up on a model known to use gender, a null result on the blind model means nothing. | Glocker et al. 2023; Ravichander et al. 2021 |
| 3 | Erase a **label-conditional** direction as well as the plain one. | Plain erasure makes the representation independent of gender, which targets demographic parity. The main metric is the equal opportunity gap, and men default more in both datasets, so the two goals differ. Fit the direction within defaulters and within non-defaulters. | Hardt et al. 2016; Madras et al. 2018; Zhao and Gordon 2019 |
| 4 | Use **LEACE or whitened mean-difference projection** as the main erasure method and keep INLP as a comparison. | Probe-weight directions pick up features that merely correlate with gender, here default risk itself. LEACE is closed form, provably blocks every linear probe, and changes the representation least. | Kumar et al. 2022; Belrose et al. 2023; Haghighatkhah et al. 2022 |
| 5 | Erase at the **final \[CLS\] vector before the head**, or at every token position of a layer. | Erasing only \[CLS\] at a middle layer lets later attention layers rebuild gender from the other tokens. | Belrose et al. 2023 (concept scrubbing); Elazar et al. 2021 |
| 6 | Treat the **SAE as a discovery tool**, not the erasure method. Train it on the untrained model too, and on 3 seeds. | Simple baselines beat SAEs for steering and probing on known concepts. SAEs on random transformers score about as well on standard metrics as SAEs on trained ones. | Wu et al. 2025; Kantamneni et al. 2025; Heap et al. 2026; Peng et al. 2025 |
| 7 | Put **bootstrap intervals and a fairness test on the baseline gap first**. Rewrite success criterion 3. | Baseline equal opportunity gaps are 0.02 to 0.055. Hurlin et al. find few fairness rejections on Taiwan once gender is excluded. Halving a gap that is not distinguishable from zero is not a result. | Hurlin et al. 2024; Taskesen et al. 2021 (L14 p46-51) |
| 8 | Add a **random-direction control** for every intervention, with matched rank and norm. | It separates the effect of removing gender from the effect of removing any direction. This is the amnesic-probing control. | Elazar et al. 2021 |

### Papers the report must cite

| Paper | Why it is unavoidable |
| --- | --- |
| [Navya et al. 2026, Structural gender bias in credit scoring: proxy leakage](https://arxiv.org/html/2601.18342v1) | Same Taiwan data, same question at the input level: gender is reconstructed at AUC 0.65 from the remaining features. No neural representations. |
| [Tripathy and Buckmann 2026, Fair outputs, biased internals](https://arxiv.org/html/2605.15217v1) | Bank of England. Mortgage decisions by LLMs look fair, yet a race direction inside the model flips decisions when steered. SAEs fail to localise it. |
| [Anderson et al. 2026, MICF](https://arxiv.org/html/2611.00298) | Activation steering for counterfactual fairness in a tabular transformer (TabPFN v2) on COMPAS. Closest method overlap. |
| [Glocker et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10025760) | The framework for "encoded" versus "used", with the random-init control this project already has. |
| [Karvonen and Marks 2025](https://arxiv.org/abs/2506.10922v1) | Removing race and gender directions at inference time fixes hiring bias in LLMs where prompting fails. |
| [Kumar, Hines and Dickerson 2022](https://arxiv.org/pdf/2210.02516) | US fair lending law bars use of the protected attribute at decision time, which rules out the group-threshold baseline in practice. |
| [Kelley et al. 2022](https://econpapers.repec.org/RePEc:inm:ormsom:v:24:y:2022:i:6:p:3039-3059) | Barring gender from non-mortgage credit models increases discrimination against women. The empirical case against unawareness in this exact domain. |
| [Pendyala and Choi 2022](https://arxiv.org/abs/2209.05690) and [Mincu et al. 2021](https://arxiv.org/abs/2012.02308) | TCAV has already been taken to tabular data (with a fairness score) and to time series, so the report cannot claim that step as new. |
| [Espinosa Zarlenga et al. 2023, TabCBM](https://mlanthology.org/tmlr/2023/zarlenga2023tmlr-tabcbm) | Prof. Ying's recommendation. The by-design alternative to this project's post hoc audit. |
| Lipton, Chouldechova and McAuley 2018 | The standard objection to any method that uses gender in training and is blind at test time. Steering is such a method. |

## Positioning

The project sits where three literatures meet and none of them has covered the meeting point: fairness in credit scoring works on inputs and outputs, representation-level fairness works on text and images, and transaction transformers are evaluated on accuracy alone.

| Closest work | Model and data | What it does | What it leaves open |
| --- | --- | --- | --- |
| [Navya et al. 2026](https://arxiv.org/html/2601.18342v1) | Logistic regression and XGBoost, Taiwan | Trains attacker models to predict gender from the other features (AUC up to 0.65) and compares SHAP by gender | Input level only. No hidden representations, no test of whether the model uses the signal, no intervention |
| [Hurlin, Pérignon and Saurin 2024](https://arxiv.org/pdf/2205.10200) | Several classifiers, German Credit and Taiwan | Formal tests of group fairness and a plot that finds the feature driving a violation | Output level only |
| [Tripathy and Buckmann 2026](https://arxiv.org/html/2605.15217v1) | Gemma, Qwen and Llama on synthetic mortgage files | Shows fair outputs with a causally potent race direction inside; steering flips approvals | LLMs reading names, not a model trained on payment data. SAEs could not localise the signal |
| [Anderson, Wang and Visweswaran 2026](https://arxiv.org/html/2611.00298) | TabPFN v2 on COMPAS and a clinical dataset | Localises the layer carrying race, then steers along a factual-minus-counterfactual direction | The model sees the attribute as an input. No probing, TCAV, SAE or erasure comparison, no credit data |
| [Cyberey, Ji and Evans 2026](https://arxiv.org/pdf/2601.16398) | LLMs, including South German Credit rewritten as text | Uses steering vectors as an audit: the slope of the output along a gender direction | Audit only, text models only |
| [Pendyala and Choi 2022](https://arxiv.org/abs/2209.05690) | MLPs on tabular data | TCAV for tabular data with a TCAV-based fairness score tied to demographic parity | No sequences, no removal |
| [Glocker et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10025760) | Chest X-ray CNNs | Framework separating "features contain race" from "model uses race" | Different modality; the logic transfers directly |

The honest contribution statement is narrow: the first representation-level audit of a gender-blind payment-sequence model, with a head-to-head of representation edits against the Lecture 14 baselines. The report should say "to our knowledge" and cite the table above.

The literature also supplies the motivating fact. Gender is predicted from card transaction sequences at ROC-AUC about 0.86 on the public Sber dataset ([Yugay and Zaytsev 2024](https://arxiv.org/html/2408.09995v3), using CoLES from Babaev et al. 2022). Rich transaction data carries gender strongly; whether sparse payment records do is the open question this project answers.

## Fairness through unawareness, proxies and credit scoring

Dropping the protected attribute is what credit law requires and what the fairness literature says does not work; the project tests that tension inside one model. Lecture 14 p26 states the problem with COMPAS and zip codes.

**Definitions.** Fairness through unawareness is named and criticised in Dwork et al. 2012 and Kusner et al. 2017. Pedreschi et al. 2008 gave the first formal treatment of indirect discrimination through correlated attributes (redlining). Barocas and Selbst 2016 is the legal account of how data mining produces disparate impact without intent.

**Proxy discrimination.** Prince and Schwarcz 2020 define it for AI: a model uses a neutral feature because it predicts the protected one. Datta et al. 2017 and Yeom et al. 2018 give tests for proxy use inside a model, which is the tabular ancestor of the probing question here. Gillis 2022 calls input exclusion "the input fallacy" and argues for outcome-based testing. Kilbertus et al. 2017 give the causal version (proxy versus resolving variables), which matters because payment behaviour is arguably a legitimate "resolving" variable even where it correlates with gender.

**Evidence from lending.**

- [Kelley et al. 2022](https://econpapers.repec.org/RePEc:inm:ormsom:v:24:y:2022:i:6:p:3039-3059): on a fintech lender's data, regimes that bar gender increase discrimination against women and slightly lower profit.
- Andreeva and Matuszyk 2019: removing gender from an EU car-loan scorecard hurts women, who default less.
- Fuster et al. 2022 and Bartlett et al. 2022: machine learning and fintech pricing shift outcomes across racial groups in US mortgages without using race.
- [Kozodoi, Jacob and Lessmann 2022](https://arxiv.org/pdf/2103.01907v3): seven credit datasets including Taiwan and Home Credit, protected attribute age under 25. They recommend separation (equalized odds) as the criterion and find that cutting separation below 0.2 costs about 4.9% of profit on average. This supports the choice of the equal opportunity gap as the main metric.
- [Hurlin et al. 2024](https://arxiv.org/pdf/2205.10200): on Taiwan, few fairness tests reject once gender is not a feature.

**Law.** ECOA and Regulation B bar sex as a factor in any credit decision. [Kumar, Hines and Dickerson 2022](https://arxiv.org/pdf/2210.02516) conclude that methods needing the attribute at decision time "are unlikely to gain traction", that using it at training time is legally unsettled, and that the search for a less discriminatory alternative is the practical lever. Group thresholds (Lecture 14 p41-44) fall in the first category. A representation edit fitted offline and applied blind falls in the second. This is the strongest practical argument for the project, and it needs the counterargument beside it: Lipton et al. 2018 show that train-aware, test-blind methods reach parity by leaning on proxies, can reorder people within a group, and are less accurate than open group thresholds at the same parity level. Chen et al. 2019 cover the related problem of auditing when the attribute is not recorded at all.

## Probing

A probe shows that gender can be read from a layer, not that the model learned it or uses it; the literature's answer is controls on both sides, and the plan has only one of them. Lecture 7 p7 lists probing in the toolset.

**Method.** Alain and Bengio 2017 introduced linear classifier probes per layer. Belinkov 2022 is the survey to cite for the method and its limits.

**What a probe score means.**

- Hewitt and Liang 2019: a strong probe can memorise. They propose control tasks and "selectivity", and favour simple probes. Report the linear probe as the headline and the MLP probe as the upper bound, which the plan already does.
- Pimentel et al. 2020: probing estimates mutual information, and by the data processing inequality a layer cannot hold more information about gender than the input does. The question "is gender encoded" is therefore really "how much of the available gender signal is kept, and how linearly". This is the basis for the gender ceiling in change 1.
- Voita and Titov 2020: minimum description length probing measures how easy the information is to extract, a sturdier quantity than accuracy. One line in related work is enough.
- Ravichander et al. 2021: probes find properties the model demonstrably does not use. Encoded does not imply used.

**Controls.**

- [Glocker et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10025760) found high probe accuracy for race on a randomly initialised backbone. They call the probe "necessary but not sufficient" evidence, a test with high sensitivity and unknown specificity. This supports the decision to use the untrained model rather than shuffled labels as the control.
- The same paper uses a multitask model that is trained to predict the attribute as the reference point. That is the positive control in change 2.
- Gichoya et al. 2022 is the well-known finding that medical-imaging models recover race that clinicians cannot see. It is the standard citation for "models learn protected attributes nobody gave them".
- [Gupta, Sethi and Kumar 2026](https://arxiv.org/html/2601.08181) probe TabPFN with linear and MLP probes. It is the nearest probing study on a tabular transformer and has no fairness angle.

**Reporting.** With probe AUCs expected near 0.55 to 0.60, three reference lines are needed on every probe plot: chance, the untrained model, and the gender ceiling. Use the same train and test customers for all three, and bootstrap the test AUC.

## Concept-based interpretability: TCAV, concept bottlenecks, TabCBM

TCAV answers "does the prediction move when the representation moves toward female", which is closer to use than a probe is, but its score inherits whatever the gender direction is entangled with. Lecture 6 p20-26 covers the method.

**TCAV.** Kim et al. 2018 define the concept activation vector as the normal of a linear classifier and the score as the share of inputs with a positive directional derivative. They require a two-sided t-test against many random CAVs with a multiple-comparison correction; the plan's 20 random CAVs match this.

**TCAV beyond images.** [Mincu et al. 2021](https://arxiv.org/abs/2012.02308) adapt it to RNNs on health-record time series. [Pendyala and Choi 2022](https://arxiv.org/abs/2209.05690) adapt it to tabular data and define a TCAV-based fairness score that they relate to demographic parity. Both are direct precedents for notebook 03.

**Known weaknesses.**

- The sign-count score ignores magnitude. Kim et al. also define a magnitude version; report the mean directional derivative beside the score.
- Pfau et al. 2021 and Crabbé and van der Schaar 2022 show that a concept need not be linear in activation space and propose nonlinear variants. If the MLP probe beats the linear probe by a wide margin, say that TCAV understates sensitivity.
- Nicolson et al. 2024 show CAVs are inconsistent across layers and entangled with correlated concepts. Here the correlated concept is default risk: men default more in both datasets, so a gender CAV partly points along the risk direction and the TCAV score will be non-zero even for a model that ignores gender.
- Ghorbani et al. 2019 (already in the course readings) show gradient-based attributions are fragile to small perturbations.

The practical fix for the entanglement is to fit a second CAV on gender within each outcome class, and to report both.

**Concept bottlenecks and TabCBM.** Koh et al. 2020 force predictions through named concepts so a user can intervene on them. Concept embedding models (Espinosa Zarlenga et al. 2022) relax the bottleneck to keep accuracy. [TabCBM](https://mlanthology.org/tmlr/2023/zarlenga2023tmlr-tabcbm) (Espinosa Zarlenga et al. 2023) brings the idea to tabular data and works with partial or no concept labels by learning concepts as feature masks. Two points connect it to this project:

- It is the by-design alternative: a TabCBM-style credit model would expose whether a learned concept tracks gender, and intervening on a concept is the bottleneck analogue of steering.
- Mahinpei et al. 2021 and Havasi et al. 2022 show that bottleneck concepts leak information beyond their labels. This is the same failure as gender leaking through payment features, and it means a bottleneck would not by itself guarantee gender-free concepts.

TabCBM belongs in related work and as a named future-work comparison. Building one is not needed to answer the project's question. [XNNTab](https://arxiv.org/pdf/2512.13442) (Elhadri et al. 2025) is a related by-design model that puts an SAE inside a tabular network.

## Concept erasure

Linear erasure can be done exactly and in closed form, but it only blocks linear readers, and removing a direction found by a probe can remove task signal instead of the concept. This literature was outside the original plan and is the part that changes the design most.

| Method | Idea | Guarantee | Cost | Source |
| --- | --- | --- | --- | --- |
| Hard debiasing | Project out a gender direction from word embeddings | None | 1 direction | Bolukbasi et al. 2016 |
| INLP | Train a linear probe, project onto its null space, repeat until probes fail | Linear probes fail after enough rounds | Removes many directions, damages the representation | Ravfogel et al. 2020 |
| RLACE | Minimax game for the best rank-k projection | Optimal rank-k linear adversary defence | Iterative optimisation | Ravfogel et al. 2022 |
| Mean projection | Remove the class-mean difference direction | Equal class means | 1 direction | Haghighatkhah et al. 2022 |
| SAL | Remove top singular directions of the representation-attribute cross-covariance | None formal | k directions | Shao et al. 2023 |
| LEACE | Whiten, project out the cross-covariance subspace, unwhiten | No linear classifier beats a constant predictor; smallest possible change | Closed form, rank 1 for a binary attribute | [Belrose et al. 2023](https://proceedings.neurips.cc/paper_files/paper/2023/file/d066d21c619d0a78c5b557fa3291a8f4-Paper-Conference.pdf) |

For a binary attribute, LEACE reduces to removing one direction, the whitened mean difference:

```latex
r(x) = x - \Sigma_{xx}^{1/2}\, P\, \Sigma_{xx}^{-1/2}\,(x - \mu_x), \qquad P = \text{projection onto } \mathrm{span}\big(\Sigma_{xx}^{-1/2}\,\Sigma_{xz}\big)
```

The plan's "project out the mean difference" is therefore LEACE without the whitening. Adding the whitening costs a few lines and buys the guarantee.

**Limits the report must state.**

- [Kumar, Tan and Sharma 2022](https://arxiv.org/abs/2207.04153v3) prove that probe-based removal (INLP, adversarial) can fail to remove the concept and can destroy task features, because the probe uses any feature correlated with the concept. They advise caution for fairness uses.
- Ravfogel et al. 2023 (log-linear guardedness) show what linear erasure does and does not imply for a downstream classifier. The project's head is a 2-layer MLP, so linear erasure before it does not bound what the head can recover.
- Elazar and Goldberg 2018 and Gonen and Goldberg 2019 show removed attributes stay recoverable by a fresh nonlinear classifier. Re-probe with the MLP probe after every edit, as the plan does.
- Chowdhury et al. 2025 give the theoretical trade-off between perfect erasure and retained utility. Zhao and Gordon 2019 give the parity version: when base rates differ, a representation independent of gender must lose accuracy. Male and female default rates differ in both datasets (10.4% vs 7.1% and 24.2% vs 20.8%), so some AUC loss under full erasure is expected and is not a bug.
- [Kenfack et al. 2025](https://arxiv.org/pdf/2505.09503) find that a linear correlation remover applied to tabular foundation models can increase unfairness, because the model rebuilds the attribute nonlinearly.

**Amnesic probing.** Elazar et al. 2021 remove a property with INLP and measure the change in the model's own behaviour, with a control that removes the same number of random directions. This is the right template for the question "does the model use gender": the outcome is the change in default predictions, not the change in probe accuracy.

**Related fair-representation work.** Zemel et al. 2013, Edwards and Storkey 2016, Madras et al. 2018 and Zhang et al. 2018 learn gender-independent representations by training. Madras et al. condition the adversary on the label to target equalized odds, which is the idea behind change 3. [Shao et al. 2026](https://arxiv.org/pdf/2606.12088) erase attributes without labels using proxy text; it relates to the stretch goal on how few gender labels the audit needs.

## Steering, activation patching and causal interventions

Moving a customer's activation along the gender direction and reading the change in predicted default is the cleanest available measure of use, and recent fairness papers report exactly this quantity. Lecture 7 p28-30 introduces steering through SAE features.

**Steering methods.** Turner et al. 2023 add a fixed activation difference at inference. Rimsky et al. 2024 average differences over contrast pairs (contrastive activation addition). Zou et al. 2023 frame the family as representation engineering, and Li et al. 2023 shift along probe-found directions. Arditi et al. 2024 remove a single mean-difference direction to disable refusal, which is the same operation as the projection planned here. Marks and Tegmark 2024 find mean-difference directions are more causally effective than logistic-probe directions, so the plan's comparison of the two is well motivated and the expected winner is mean difference.

**Reliability.** Tan et al. 2024 show steering effects vary widely across inputs and can reverse for some of them. Report the distribution of per-customer effects, not only the mean.

**Causal analysis.** Vig et al. 2020 introduced causal mediation analysis for gender bias in language models. Geiger et al. 2021 give the formal account (causal abstraction). Zhang and Nanda 2024 and Heimersheim and Nanda 2024 set out how to run and read activation patching, including the choice between zero, mean and resample ablation. Mean ablation of the gender component is the variant that applies here, because gender is not an input and there is no clean and corrupted input pair to patch between.

**Fairness applications.**

| Paper | Intervention | Reported effect |
| --- | --- | --- |
| [Karvonen and Marks 2025](https://arxiv.org/abs/2506.10922v1) | Affine edit removing race and gender directions in LLM hiring decisions | Bias of up to 12% in interview rates falls to under 2.5% in every case, with performance largely kept |
| [Tripathy and Buckmann 2026](https://arxiv.org/html/2605.15217v1) | Add a race difference vector in mortgage decisions | Approval gap is 27.27% vs 27.13% at the output, yet steering flips nearly all approvals. The effect is asymmetric and model dependent |
| [Anderson et al. 2026](https://arxiv.org/html/2611.00298) | Layer-10 steering in TabPFN v2 | Counterfactual effect falls significantly in 7 of 8 settings; it rises in one, so a direction that helps on one dataset can hurt on another |
| [Cyberey et al. 2026](https://arxiv.org/pdf/2601.16398) | Steering as audit | White-box sensitivity finds about 5% gender effect on credit decisions where black-box tests find under 1% |
| [Kalnāre et al. 2025](https://arxiv.org/html/2511.21514v1) | Activation patching and SAEs on a time-series transformer | Method precedent for non-text sequences; no fairness content |

**Implication.** Add a counterfactual steering measurement: set each customer's gender component to the other group's mean and report the mean absolute change in predicted default probability and the share of decisions that flip. This is in probability units, compares directly with the counterfactual score of Anderson et al., and is easier to defend than the TCAV sign count.

## Sparse autoencoders

Since 2025 the evidence says SAEs are good for finding concepts nobody named and weak for acting on a concept already known, such as gender; the report should use the SAE to describe what the model builds from payment data and should not rest the fairness result on it. Lecture 7 p15-32 covers SAEs, and p32 lists the same weaknesses.

**Foundations.** Elhage et al. 2022 explain superposition. Cunningham et al. 2024 and Bricken et al. 2023 introduce SAEs for language-model activations, and Templeton et al. 2024 scale them. Gao et al. 2024 (TopK) and Rajamanoharan et al. 2024 (JumpReLU) replace the L1 penalty to avoid shrinkage and dead features. Lieberum et al. 2024 is Gemma Scope, shown on Lecture 7 p26-27.

**SAEs for removing a spurious attribute.** Marks et al. 2025 (sparse feature circuits) introduce SHIFT: ablate the SAE features a human judges to be gender-related in a profession classifier trained on biased Bias in Bios data. [Karvonen et al. 2024](https://arxiv.org/pdf/2411.18895) automate it as an SAE benchmark. This is the direct precedent for "zero the top gender features" in notebook 05. [Bărbălau et al. 2025](https://arxiv.org/pdf/2509.10809v2) argue projection along selected encoder directions debiases better than masking decoder features.

**Negative and cautionary results.**

| Finding | Source |
| --- | --- |
| For steering, difference-in-means and other simple baselines beat SAEs | Wu et al. 2025 (AxBench, ICML); partial rebuttal in [Jørgensen and Hansen 2026](https://arxiv.org/abs/2605.31183) |
| For probing, SAE features do not beat plain linear probes | Kantamneni et al. 2025 (ICML) |
| Google DeepMind deprioritised SAE work after negative downstream results | Smith et al. 2025; the point made on Lecture 7 p32 |
| SAEs trained on randomly initialised transformers score about as well on reconstruction and auto-interpretability as SAEs on trained ones | [Heap et al. 2026](https://arxiv.org/abs/2501.17727v2) |
| Frozen random baselines match trained SAEs on interpretability (0.87 vs 0.90), sparse probing (0.69 vs 0.72) and causal editing (0.73 vs 0.72) | [Korznikov et al. 2026](https://arxiv.org/html/2602.14111) |
| Different seeds learn different dictionaries | Paulo and Belrose 2025 |
| Use SAEs to discover unknown concepts, not to act on known ones | [Peng et al. 2025](https://arxiv.org/html/2506.23845v1) |

**SAEs on tabular and small models.** [XNNTab](https://arxiv.org/pdf/2512.13442) puts an SAE on an MLP's penultimate layer across seven tabular datasets (Adult, German Credit and others) and labels features with rules. [Kalnāre et al. 2025](https://arxiv.org/html/2511.21514v1) train one on a time-series transformer. No paper trains an SAE on a credit-sequence model.

**Implications.**

- Train the SAE on the untrained model as well. A gender-separating feature that also appears there reflects the input, not learning.
- Train on 3 seeds and report only features that recur.
- Train on activations at all token positions, not only \[CLS\]. Taiwan has 21,000 training customers, too few for a 256 to 512 feature dictionary on \[CLS\] alone.
- Use the SAE for the case study the other tools cannot give: which payment patterns the top gender-separating features respond to (installment size is the candidate flagged in the baseline results).
- Report SAE-feature ablation in the trade-off plot as one more method, and expect it to lose to mean-difference projection.

## Transformers on tabular data and transaction sequences

Banks now deploy transformers on raw transaction sequences for credit decisions and publish accuracy gains without a fairness analysis, which is the practical motivation for the project. Lecture 3 covers the architecture.

**Tabular transformers.** TabTransformer (Huang et al. 2020), FT-Transformer (Gorishniy et al. 2021), SAINT (Somepalli et al. 2021) and TabNet (Arik and Pfister 2021) treat each feature as a token. TabPFN (Hollmann et al. 2025) is the tabular foundation model used by Anderson et al. Grinsztajn et al. 2022 and Shwartz-Ziv and Armon 2022 show tree ensembles still match or beat deep models on medium tabular data. Cite them for success criterion 1: a transformer within 0.02 AUC of boosted trees is the expected outcome, not a shortfall.

**Sequence models on transactions.**

| Paper | Model | Relevance |
| --- | --- | --- |
| Padhi et al. 2021 (TabFormer, TabBERT) | Hierarchical BERT over transaction rows | The architecture template the project follows |
| Babaev et al. 2019 (E.T.-RNN) | RNN on card transactions for credit scoring | First large-scale result that raw transaction sequences beat hand features for default prediction |
| Babaev et al. 2022 (CoLES) | Contrastive pretraining on event sequences | Its embeddings predict gender at ROC-AUC 0.856 on the Sber data ([Yugay and Zaytsev 2024](https://arxiv.org/html/2408.09995v3)) |
| Luetto et al. 2023 (UniTTab) | Transformer for heterogeneous transaction series | Handles mixed field types, the issue with Home Credit records |
| Skalski et al. 2023 | Generative pretraining on purchases | Foundation-model framing in payments |
| [Braithwaite et al. 2025 (nuFormer)](https://arxiv.org/html/2507.23267) | GPT-style model on Nubank transactions, fused with tabular features | Deployed for credit default with +1.25% relative AUC over LightGBM across 100M+ users. No fairness discussion in the text reviewed |

Two gaps follow. None of these papers examines what demographic information the learned representations hold, although CoLES-style embeddings are known to predict gender well. And the interpretability work on tabular transformers ([Gupta et al. 2026](https://arxiv.org/html/2601.08181), [Anderson et al. 2026](https://arxiv.org/html/2611.00298)) uses TabPFN on static rows, not sequences.

## Datasets

Both datasets are established in the credit fairness literature, mostly with age as the protected attribute, and prior results on Taiwan predict a small gender effect.

|  | Taiwan credit card default | Home Credit Default Risk |
| --- | --- | --- |
| Source to cite | Yeh and Lien 2009; UCI repository | Home Credit Group 2018 (Kaggle competition) |
| Gender in prior fairness work | [Le Quy et al. 2022](https://arxiv.org/pdf/2110.00530): sex, marriage and education are the protected attributes; 24.2% of men and 20.8% of women default; their Bayesian network links the label to repayment status and credit limit, with no direct edge from sex. [Hurlin et al. 2024](https://arxiv.org/pdf/2205.10200): few fairness rejections without gender. [Navya et al. 2026](https://arxiv.org/html/2601.18342v1): gender recoverable at AUC 0.65 when age and marital status are included | [Ying and Thomas 2024](https://arxiv.org/pdf/2403.10652): group thresholds by gender on a 134,158-row subset cut a PPV-based disparity by 91.7% |
| Other fairness use | [Kozodoi et al. 2022](https://arxiv.org/pdf/2103.01907v3), protected attribute age under 25 | Kozodoi et al. 2022, same attribute |
| This project's proxy AUC for gender | 0.583 from payment features alone | 0.557 |

The project's 0.583 on Taiwan sits below Navya et al.'s 0.65 because age, marital status and education are excluded from the inputs. State this comparison in the report: it shows how much of the published "proxy leakage" comes from demographic fields and how little from payment behaviour.

**Caveats to state.**

- Convenience data. Lecture 14 p54 notes that fairness work leans on UCI datasets with little context. Ding et al. 2021 and Bao et al. 2021 make the same point for Adult and COMPAS, and Fabris et al. 2022 survey the datasets and their documentation gaps.
- Selective labels. Both datasets contain only approved applicants, so default is observed for a filtered population (Lakkaraju et al. 2017). Fairness measured here is fairness among people a lender already accepted.
- Label bias. Recorded default can itself reflect unequal treatment; Lecture 14 p27-30 and Jiang and Nachum 2020 cover this.
- Gender is a recorded binary field in both datasets (`SEX`, `CODE_GENDER`), and Home Credit's four `XNA` rows are dropped.
- Taiwan is one bank in 2005, and several of its categorical codes are undocumented.

## Fairness baselines and metrics

Group-specific thresholds are the strongest baseline in the literature and the one a lender cannot legally use, which makes the comparison with decision-time-blind edits the centre of the results section.

| Baseline | Lecture 14 | Primary source | Uses gender at decision time | Note |
| --- | --- | --- | --- | --- |
| Unawareness (the unedited model) | p26 | Dwork et al. 2012; Kusner et al. 2017 | No | The starting point |
| Reweighting | p27-30 | Kamiran and Calders 2012; Jiang and Nachum 2020 | No | Cheap to add: sample weights in the training loss |
| Fairness penalty | p31-40 | Donini et al. 2018; Zafar et al. 2017; Agarwal et al. 2018 | No | The slide's relaxed equal opportunity term is the one to implement |
| Adversarial debiasing | not covered | Zhang et al. 2018; Madras et al. 2018 | No | The training-time counterpart of erasure; optional |
| Group thresholds | p41-44 | Hardt et al. 2016 | Yes | Cruz and Hardt 2024 find that post-processing an unconstrained model matches or beats in-processing methods across many datasets |

**Metrics.**

- Equal opportunity and equalized odds come from Hardt et al. 2016 (p18-19). The 80% rule behind the disparate impact ratio is formalised by Feldman et al. 2015.
- Kleinberg et al. 2017 and Chouldechova 2017 prove calibration and equal error rates cannot both hold when base rates differ (p21). Base rates differ here, so report calibration by group next to the equal opportunity gap; Pleiss et al. 2017 cover the tension.
- A gap at one threshold is noisy. Kallus and Zhou 2019 define xAUC, a threshold-free measure of ranking disparity between groups. Reporting it beside the equal opportunity gap protects the result from the choice of denial rate.
- Corbett-Davies et al. 2023 argue that parity metrics can harm the groups they protect and that calibrated scores with one threshold are often the defensible policy. This is the main objection a reviewer will raise and belongs in the discussion.
- Taskesen et al. 2021 (p39, p46-51) and Hurlin et al. 2024 give hypothesis tests for group fairness. Either can test whether the baseline gap differs from zero.

**Toolkits.** Fairlearn (Bird et al. 2020) implements threshold optimisation and reductions; AIF360 (Bellamy et al. 2019) covers reweighing and adversarial debiasing. Citing one justifies not re-deriving the baselines. Caton and Haas 2024 is the survey cited on the lecture slides.

## Design implications

The literature turns the project's three questions into three experiments with fixed controls, and each maps to one figure.

| Question | Experiment the literature supports | Controls | Figure |
| --- | --- | --- | --- |
| Is gender encoded? | Linear and MLP probes per layer on \[CLS\] | Untrained model (floor), gender-trained model (ceiling), positive-control model, bootstrap intervals | Probe AUC by layer with floor and ceiling bands, one panel per dataset |
| Is it used? | Counterfactual steering: move the gender component to the other group's mean; report mean absolute change in predicted default and share of flipped decisions. TCAV score and magnitude as the second view | Random directions of equal norm; label-conditional direction; positive-control model | Dose-response curve of predicted risk against steering strength, gender direction against random directions; TCAV score against the random-CAV distribution |
| What does removal cost? | LEACE, mean-difference projection, INLP, SAE-feature ablation, each plain and label-conditional, against reweighting, fairness penalty and group thresholds | Random rank-matched removal; re-probe with linear and MLP probes; 3 seeds | Test AUC against equal opportunity gap, one point per method with intervals, marking which methods use gender at decision time; re-probe AUC before and after each edit |
| What does the model build from payments? | SAE on all token positions; rank features by gender separation; inspect top-activating payment records | SAE on the untrained model; 3 seeds | Histogram of per-feature gender AUC, trained against untrained; top records for two or three features |

**Reading a weak or null result.** Proxy AUCs of 0.56 to 0.58 and baseline gaps of 0.02 to 0.055 make a small effect the likeliest outcome. The literature gives it a clear meaning:

- If the probe sits near the ceiling and the ceiling is low, payment histories carry little gender signal. That contrasts with the 0.86 reported for card-transaction embeddings and with the 0.65 reported on Taiwan when demographic fields are included, and it is a finding about which inputs leak.
- If the probe is well above the floor but steering changes predictions no more than random directions do, the model encodes gender without using it. Ravichander et al. 2021 and Glocker et al. 2023 report the same pattern.
- If steering changes predictions while output metrics look fair, the result matches Tripathy and Buckmann 2026 and argues that output audits miss latent dependence.

The plan already moves to age if gender is weak (age proxy AUC is 0.647 on Home Credit). Age is also the attribute used by Kozodoi et al. 2022 on both datasets, so results would be comparable.

**Success criterion 3, restated.** "At least one decision-time-blind edit reaches a lower equal opportunity gap than the unedited model, with non-overlapping bootstrap intervals, at an AUC loss of at most 0.02, and its position on the AUC-gap plot is compared with reweighting, the fairness penalty and group thresholds." If the baseline gap is not significantly different from zero, the criterion is void and the report says so.

**Claims the report should avoid.**

- "Gender is removed." Linear erasure blocks linear readers only.
- "The model does not use gender" on the strength of a low TCAV score alone.
- "First application of TCAV to tabular data" or "first steering for fairness in a tabular transformer". Both exist.
- "SAE features are the model's gender features" without the untrained-model and seed controls.

## Course lectures

Every method in the project except concept erasure is on a lecture slide, and erasure is a two-line extension of the projection steering that is.

| Lecture and pages | Content | Where the project uses it |
| --- | --- | --- |
| L01 p52-56 | Bias versus discrimination; fair representation learning | Motivation |
| L03 p44 | \[CLS\] token | Where activations are read and edited |
| L04 p10 | Fairness as a reason for explainability | Framing |
| L06 p20-26 | TCAV: concept activation vector, directional derivative, score | Notebook 03 |
| L07 p7 | Toolset: SAEs, activation patching, probing | Method overview |
| L07 p15-25 | Polysemanticity and the SAE objective | Notebook 04 |
| L07 p28-30 | Intervening on SAE features (steering) | Notebook 05 |
| L07 p31-32 | Pros and cons of SAEs: seed dependence, incompleteness | Limits section; matches the 2025-26 negative results |
| L14 p15-20 | Statistical parity, equal opportunity, equalized odds, calibration | Metrics |
| L14 p21 | Impossibility theorem | Why the gap and calibration are both reported |
| L14 p26 | Removing the sensitive attribute fails (COMPAS, zip code) | The project's premise |
| L14 p27-30 | Reweighting | Baseline |
| L14 p31-40 | In-processing penalty, probabilistic equal opportunity | Baseline |
| L14 p41-44 | Group thresholds from ROC curves | Baseline |
| L14 p46-51 | Fairness verification as a hypothesis test | Test on the baseline gap |
| L14 p54 | Trade-offs, incompatible definitions, convenience datasets | Limitations |

## Verification and BibTeX

The BibTeX file holds 133 entries at `course_project/literature/references.bib` in the project files, grouped by the sections of this review.

- **Opened on 15 Dec 2026.** Every paper that carries a link in this review was opened and its title, authors and the facts quoted here were read from the page. These entries are marked `[OPENED]` in the file.
- **From memory.** Papers named without a link are standard references. Their title, first author, venue and year are reliable; page numbers, volumes and long author lists are not checked. These entries are marked `[MEMORY]` and need a pass against DBLP or the publisher before submission. Five entries marked \[SEARCH\] had title and venue confirmed in search results only. LEACE was read through the arXiv HTML mirror, which confirmed the guardedness theorem and concept scrubbing; the closed-form expression in this review is written from memory and should be checked against the paper before it goes into the report.
- **Preprints.** Navya et al., Tripathy and Buckmann, Anderson et al., Cyberey et al., Korznikov et al. and Jørgensen and Hansen are 2026 arXiv preprints without a confirmed venue. Tripathy and Buckmann is labelled a preliminary draft.
- **One slide discrepancy.** Lecture 14 p27 gives Jiang and Nachum as ICML 2020. The paper appeared at AISTATS 2020; the file uses AISTATS and flags it.
- **Unchecked statements.** The Taiwan dataset's undocumented categorical codes and the journal version of Hurlin et al. were not confirmed against a source in this pass.
- **Search coverage.** Searches covered probing of protected attributes in credit models, SAEs on tabular models, steering for fairness, transaction transformers, concept erasure on tabular data, TCAV on tabular and time-series data, and fairness studies on both datasets. No paper was found that probes, steers or erases gender in a credit model trained on payment sequences.
