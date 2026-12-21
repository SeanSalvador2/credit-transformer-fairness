# Milestone outline (due Fri Nov 13, 11:59pm ET)
**First:** paste the milestone requirements from Canvas here, and reshape the sections below to match them. This outline is a placeholder built from the proposal structure.

> Canvas requirements: _paste here_

## 1. Recap (short)
- Problem and research questions, in 2–3 sentences (reuse the proposal's problem definition)
- What changed since the proposal: dates slipped; untrained-model probe control instead of shuffled labels; MLP head for TCAV; history-only inputs confirmed (see `DECISIONS.md`)

## 2. Data
- Final preprocessing: installments → per-record features, the latest 128 records, applicants with no history dropped (5.2%)
- Table 1 and Figure 1 from the proposal, or updated versions
- Splits: 70/15/15 stratified, seed 42

## 3. Baselines
- AUC table (`RESULTS.md` §2)
- Proxy check (§3): gender is barely predictable from summaries (0.56–0.58)
- Baseline fairness (§4): the "before" numbers

## 4. Transformer
- Architecture: tokens, layers, d, MLP head, training setup (loss, `pos_weight`, early stopping)
- AUC vs. best baseline, on both datasets

## 5. Probing (+ TCAV if done)
- Figure: probe AUC by layer, with reference lines (0.5, proxy check, untrained model)
- One or two sentences answering "is gender encoded?"
- TCAV score vs. random CAVs (if done)

## 6. Next steps
- SAE → steering + fairness → ablations / seeds → stretch goals
- Updated timeline (from `PLAN.md`)
- Risks and how you'll handle them (from `PLAN.md`)
