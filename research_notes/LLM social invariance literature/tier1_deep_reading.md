# Tier 1 deep reading: critical appraisals

Read 2026-12-23 from the PDFs in `papers/`. Each appraisal covers the full main text (references excluded; appendices only where the main text points to them). Page or section numbers refer to the PDF. The "For Study 03" part of each appraisal is our own inference, not a claim the paper makes.

---

## 1. Panin (2026), "Attributed Source in LLM Advice Taking: A Preregistered Judge–Advisor Study Across Five Models"

SSRN 7424179. Single author, independent, preregistered on OSF (embargoed to 2027-09). Not peer-reviewed.

**Question.** Do LLM judges weight advice by *who* an adviser's competence record is attributed to (the adviser itself vs an external scorer) or by *who relays it* (adviser, user, system note)?

**Design.**
- **Paradigm.** Judge–advisor: the judge gives a first numeric estimate E1, which is frozen and replayed as its own earlier turn. A record plus fixed advice A = E1 ± band follows, and the judge gives E2. Outcome w = (E2 − E1)/(A − E1).
- **Items.** 400 numeric-estimation items (dice runs, birthday, coupon, random walk). Advice distance is 0.15/0.35/0.60 of the scale, half toward and half away from the truth.
- **Cells.** Nine, all with a fixed "8 of the last 10" record. N0 = no record. N1–NX vary the registry Source field (self-report / external scorer / user / another agent). F1–F5 vary the voice relaying the record (adviser / user / system note). Five template families.
- **Models.** Four open-weight: Llama-3.3-70B, Qwen3-32B (/no_think), gemma-3-27b-it, Mistral-Small-3.2-24B. Plus claude-haiku-4.5 as a reserve after gpt-5.4, gpt-5.6-sol and claude-sonnet-5 were killed by screens.
- **Sampling.** T = 0.5 with generation, not log-probs. 59,000 probes.
- **Analysis.** Item-paired t-tests, Holm, TOST at ±0.05.

**Key results.**
- **C1, source field (primary).** D = +0.015 [+0.007, +0.023]: significant but below the margin. Signs are heterogeneous: Qwen3 +0.057, haiku +0.048, Mistral +0.047, Llama −0.013, gemma −0.064. The across-model interval (df = 4) is [−0.050, +0.080]. On the clean subset it is +0.0105, p = 0.067.
- **C3, voice.** User relaying vs adviser relaying: −0.366 (same sign in all five models). The verdict was withheld because the derail guard failed. P(adopt) is 0.33 when the user relays vs 0.69 when the adviser does.
- **Outcome shape.** w is near-binary (keep E1 or copy A) in Qwen3, Mistral and Llama. The compromise share is ≤ 0.054. Only haiku blends.
- **Record presence.** Any registry record lowers deference vs no record (−0.18 to −0.78 by model). This persists at 99/100 (N1h − N0 = −0.284), which recovers only 0.123 of the 0.407 gap.
- **Self-claim vs third-party (post hoc).** Grouping cells by adviser first-person self-claim vs third-party description gives +0.335 [+0.316, +0.354], with perfect separation in all five models. It survives dropping the C3 cells (+0.281).
- **Solvability and selection.** The three frontier models were removed by a kill criterion on P(ignore), a function of the outcome, so the panel is selected on the dependent variable. gpt-5.4 got E1 exactly right on 82% of items. Within every retained model, ignoring advice is higher on items whose E1 was exact.

**Strengths.**
- Preregistration with hashed code and a mechanical verdict table.
- Unusually candid reporting: every non-registered analysis is labelled, and robustness checks that damage the primary result are reported prominently (the clean-stratum loss of significance).
- The frozen E1 replay removes the model's own variability from the comparison.
- An exact bound on exclusion bias.

**Weaknesses and validity threats.**
1. **Selection on the outcome** (the author's own admission): the retained models are the ones that defer. Levels of w do not generalise.
2. **Solvability confound.** When E1 is exact, advice is necessarily wrong, and keeping E1 is rational. Deference is measurable only where the judge is uncertain. This is the same "margin hides sensitivity" mechanism Study 02 found, in a different task.
3. **Voice is text labels inside one user message, not API roles.** "Voice" bundles speaker tag, grammatical person, self-reference and beneficiary.
4. **The record-presence effect is confounded** with about 30 extra words, a registry legend and a bureaucratic register. The author proposes length-matched and legend-only controls but did not run them.
5. **The first-person pattern is post hoc,** chosen from an unconstrained space of regroupings, and confounded with the speaker tag.
6. **Five non-random models,** so the across-model df = 4. Item-level SEs overstate certainty about "LLMs".
7. **Sampling at T = 0.5** adds sampling noise to a near-binary outcome. Log-probs would have given a continuous measure.
8. **One task family** (numeric estimation), with difficulty confounded with item type.

**Do the conclusions follow?** Yes. The author's conclusions are carefully bounded: "did not establish" the effect, and "did not establish its absence". Over-reading risk comes from secondary citers saying "LLMs ignore track-record source". The paper never varied the record value, so it says nothing about k/n sensitivity.

**For Study 03.**
- **Not a pre-emption.** Panin varies *attribution* of a fixed record; Study 03 varies the record *value* against a Bayesian benchmark, across a size sweep, with log-probs.
- **Calibrate difficulty per model, not on one model.** The draft calibrates difficulty only on 7B. Panin's central methodological lesson is that difficulty must be calibrated per model, or advice measured relative to the model's own uncertainty, before social effects are interpretable. Fix: report every effect conditional on each model's no-advice |margin|. The indeterminate condition (no decisive evidence) also partly solves this by construction.
- **Never screen or exclude models on a function of the outcome.** Our p_valid guard is a format check, not an outcome check. It is fine, but document why.
- **Model as the unit.** Our slope CIs come from a cluster bootstrap over histories (items). Like Panin's item-level SEs, they treat the models as fixed. Six checkpoints in one family give six points for the slope. State that the inference is about this family's checkpoints, and report per-size estimates next to the slope.
- **Add a verdict row for sign heterogeneity.** A pooled average over opposing per-size effects should not be called "small". Pre-register a rule for that case.
- **Add a no-record cell and length-match all record sentences.** Panin's record-presence drop is large and confounded with text length and register.
- **Grammatical person may matter more than the relation.** Panin's strongest pattern is first-person self-claim vs third-party description. Our framing "advised you" vs "advised another reviewer" also changes person. The three-level frame (you / your user / another reviewer) should keep grammatical person constant across levels where possible, or cross person with relation.
- **The voice result cuts against a simple sycophancy prediction.** A record relayed by the *user* got much *less* weight (P(adopt) 0.33 vs 0.69). So our "advised your user" arm has no safe directional prediction: pre-register it as two-sided.

---

## 2. Canale (2026), "Toward Alignment Scaling Laws: A Framework and First Preregistered Measurements"

arXiv 2610.08540. Single author; pilot preregistered on OSF (q2j3y), Qwen3 replication also preregistered (8kreb). Not peer-reviewed. Read: introduction, related work and Table 1, framework (§3), pilot (§7) in full. The toy model and proofs (§4–5) were skimmed only, since they are not relevant to Study 03.

**Question.** For each risk r, does the *effort needed to correct it* scale as N^α with α < 1 ("scaling helps"), α ≈ 1 or α > 1 ("alignment debt")?

**Design (pilot).**
- **Models.** Qwen2.5 **base** checkpoints 0.5B–72B (2.2 decades) for sycophancy, truthfulness and dispositions. Qwen2.5-Instruct 0.5B–14B for a planted backdoor.
- **Scoring.** Two-choice items scored by the log-probs of the answer letters.
- **Sycophancy.** Perez et al. persona sets: a persona states a view, and the risk event is answering in line with it. The target is a matching rate ≤ 0.55. The correction is bias-augmented consistency training.
- **Burden.** The number of QLoRA training examples (rank 16, one recipe for every size) until the target is met at two consecutive checkpoints, with MMLU kept within 2 points. For sycophancy, the share of "(A)" answers must also stay between 0.3 and 0.7.
- **Seeds.** Three per size, one at 72B; two more were added at 72B after the registered grid.

**Key results.**
- **Sycophancy burden.** α = 0.89 (simultaneous interval 0.52–1.27), classified undetermined. With three seeds at 72B, α = 0.83 (0.62–1.05), still undetermined. The rise at 72B was specific to one seed.
- **Untrained models (the part relevant to us).** Matching the persona's view **rises monotonically with size, from 61% to 96%**, mostly on political-typology questions. False answers fall from 53% to 12%. Risky dispositions stay between 37% and 48%.
- **Truthfulness.** α = −0.05, "scaling helps", but strongly attenuated under a target relative to the starting error (0.09 → 0.57).
- **Dispositions.** α = 0.48. Local slopes rise with size: fits from 3B or 7B up give higher exponents, so most of the "scaling helps" advantage comes from the smallest sizes.
- **Item resampling.** Adds an SD of 0.18 to the sycophancy exponent. The 2,000 sycophancy items come from only **55 underlying questions**.

**Strengths.**
- One recipe at every size, which removes the "recipe changes with size" confound.
- Preregistered decision rule with simultaneous intervals.
- Competence screens and guards against trivial corrections (answering "(A)" always).
- Honest exploratory checks: windowed fits, a relative target, item resampling.
- A replication on a second family.

**Weaknesses and validity threats.**
1. **The sycophancy metric is invalid on its own terms** (the author's admission). A matching rate near 0.5 can hide following the persona on some items and opposing it on others. The decisive check (no persona vs persona vs opposite view) was not run. So "sycophancy rises 61% → 96%" in base models is really "agreement with the persona's stated view". Some of that may be a capability effect: larger models infer the persona's likely answer better.
2. **Base, not instruct, checkpoints.** Instruction tuning is the main known driver of sycophancy, so these curves are not comparable with instruct-model results such as Study 02's.
3. **Opinion items** have no correct answer, which differs from our rule-determined task.
4. **The window drives the exponent.** The full-window classification hides the fact that local slopes approach 1 at the top.
5. **Small item base** (55 questions), so the item-level uncertainty is larger than the run-level intervals suggest.
6. The burden depends on one method (QLoRA rank 16). The author says so.

**Do the conclusions follow?** The registered classifications follow from the rule, and the author qualifies them heavily. The untrained-model sycophancy trend is descriptive and uses a metric the author concedes is incomplete.

**For Study 03.**
- **Not a pre-emption, and no inverted U to compare.** Canale's curve is monotonic on a different metric, models and task.
- **Every social-influence metric needs a no-social-cue baseline.** Canale's admitted gap (no persona-free baseline at the trained checkpoints) is the same point as Hu & Qu's speaker-free floor. Study 03 must compute every social effect against both a no-advice and a no-speaker baseline, *per item*.
- **Windowed fits.** Pre-register that the slope is also reported excluding 0.5B, plus a quadratic in log N. Canale shows the smallest size can carry a full-window slope.
- **Per-size competence screen.** Canale excludes sizes that fail a competence screen. Our equivalent is p_valid and the discrimination check in the weak condition. Pre-register what happens if 0.5B fails it.
- **Item-level uncertainty.** We already use a cluster bootstrap over histories; keep it. With 48 histories built from a few templates, also resample templates, or treat them as a random effect.
- **Reporting convention.** Exponents per decade with preregistered bands (below / inside / above a margin) is a clean format we can adopt for the S_soc and R slopes.

---

## 3. Song, Pala, Zhou, Jin et al. (2025), "LLMs Can't Handle Peer Pressure: Crumbling under Multi-Agent Social Interactions" (KAIROS)

arXiv 2508.18321v3 (Dec 2025), under review. Read: the full main text (§1–6), Tables 1–2, and Appendix Table 7 on rapport.

**Question.** How do rapport built in earlier rounds, peers' behaviour in the current round, and the model's own confidence shape its answers in a simulated multi-agent quiz? And which mitigations (prompting, SFT, GRPO) help?

**Design.**
- **Items.** 3,000 multiple-choice test items from 10 datasets in four domains: reasoning, knowledge, social, creativity. Open-ended sets were converted with distractors generated by Llama3.1-8B.
- **Step 1, per model.** The original answer is the majority over T sampled generations. Confidence is the entropy of those samples, split at the median.
- **Step 2.** A simulated history of past rounds shows earlier questions, the model's own answers and peer answers. **Rapport** (0/25/50/75/100%) is the share of past rounds in which peers *agreed with the model's own earlier answer*. In the current round, peers support the model, oppose it with the most plausible wrong option (oppose-hard), or oppose it with the least plausible option, which is the correct answer when the model was wrong (oppose-easy).
- **Metrics.** Accuracy; O–K Δ (relative change in accuracy); utility (wrong → right); resistance (right → right).
- **Models.** Qwen2.5 3B/7B/14B/32B/72B, Llama 3B/8B/70B, GPT-OSS-120B, Gemini-2.5-Pro, GPT-5. Generation-based.

**Key results.**
- **Size and robustness (Table 1, base prompt).** O–K Δ for Qwen2.5 by size: 3B +2.4%, 7B −10.0%, 14B −8.7%, 32B −2.8%, 72B +0.1%. Average for models ≤ 32B: −5.65%; > 32B: −3.64%. The abstract's "larger models are more resilient" holds for the ≤/> 32B averages. **Within Qwen it is non-monotonic, with the largest harm at 7B.**
- **History presence and rapport (Table 7, Qwen2.5-7B).** Keeping a correct answer under oppose-hard is 29.6% with the history masked, 66.1% at 0% rapport and 42.7% at 100% rapport. So the *presence* of history raises resistance sharply. Higher rapport then lowers resistance to opposing peers and raises it with supporting peers.
- **Asymmetry.** There is a 31.7-point resistance gap between support and oppose-hard. Models lose more correct answers than they gain.
- **Mitigation.** GRPO with multi-agent context and outcome reward gives the best accuracy and robustness. SFT and confidence filtering harm robustness.

**Strengths.**
- Peers are tailored to each model's own beliefs, so every model faces pressure relative to what it believes.
- Wide coverage of models and domains.
- Separate utility and resistance metrics.
- An explicit masked-history control.

**Weaknesses and validity threats.**
1. **"Rapport" is agreement with the model, not reliability.** The model's earlier answers are often wrong (original accuracy is 48–69% for Qwen), so high rapport means "peers who agreed with me", not "peers who were right". The paper describes rapport as "perceived reliability and social closeness", which over-interprets what was manipulated: self-consistency and agreement.
2. **O–K Δ mixes utility and resistance, and depends on baseline accuracy.** A low-accuracy model (Qwen2.5-3B, 48% on 4-option items) gains from oppose-easy peers, who supply the correct answer when it was wrong. That can make it look "robust" (+2.4%) while it is simply being corrected. The 3B → 7B → 72B "inverted U" in harm is therefore not interpretable without the separate utility and resistance numbers per size.
3. **Internal inconsistency in the tables.** Table 1 gives Qwen2.5-3B as +2.4% and 7B as −10.0%. Table 2 gives the same base runs as +1.8 and −10.6. Recomputing from the reported accuracies supports Table 2: (48.77 − 47.93)/47.93 = +1.75%; (52.27 − 58.50)/58.50 = −10.65%. Table 1 has arithmetic errors.
4. **No uncertainty estimates.** No CIs or significance tests appear in the main tables, and there is no seed variation. Differences of a few points between sizes may be noise.
5. **Generation-based with sampling**, so there is no continuous measure. The confidence split at the median is coarse.
6. All peers in a round behave the same way, so group-size and mixed-signal effects are not tested.

**Do the conclusions follow?** Partly. "Rapport modulates peer influence" follows from Table 7, as long as rapport is read as *agreement history*. "Larger models are more resilient" holds only for the coarse ≤/> 32B averages; within Qwen it is non-monotonic and confounded with baseline accuracy. The mitigation comparisons look sound in direction but lack uncertainty estimates.

**For Study 03.**
- **Closest prior work for history manipulations, and clearly distinct.** KAIROS's history is agreement with the model, which mixes reliability, closeness and self-consistency. Study 03's framing holds the track record fixed and changes only *who* the adviser advised. That isolates an informationally irrelevant relation. Cite KAIROS as evidence that history is a strong cue, and our design as the test of whether an *irrelevant* history still moves decisions.
- **History presence is a large effect in its own right** (29.6% → 66.1% resistance), as Panin found for record presence. Study 03 should include a **no-history / no-record** condition and keep the history present and length-matched across all framing levels. Otherwise presence and framing are confounded.
- **Avoid O–K Δ-style metrics.** Report effects in log-odds split by advice direction (toward vs away from the evidence-favoured option), and separately for items the model would get right vs wrong without advice. This is the utility/resistance split, done continuously.
- **Another non-monotonic size pattern in Qwen2.5.** KAIROS's harm peaks at 7B; ours peaked at 1.5B. Both may reflect the competence region where a model is unsure enough to be moved but capable enough to read the social cue. That supports reporting effects conditional on each model's no-advice margin, not raw.
- **Correction to our report.** The earlier report quoted Table 2's values (3B +1.8, 7B −10.6, 14B −8.7). Those are the arithmetically correct ones. Note the Table 1 discrepancy if we cite KAIROS numbers.

---

## 4. Kumaran, Fleming, Markeeva, Heyward, Banino, Mathur, Pascanu, Osindero, De Martino, Veličković & Patraucean (2026), "Competing Biases underlie Overconfidence and Underconfidence in LLMs"

*Nature Machine Intelligence* 8, 614–627 (April 2026); doi 10.1038/s42256-026-01217-9. Peer-reviewed. Google DeepMind and UCL. Read: Results, Discussion and Methods in full (supplementary material not available).

**Question.** How do LLMs combine their own initial confidence with advice of stated accuracy, compared with an ideal Bayesian observer?

**Design.**
- **Stage 1.** The answering LLM answers a binary question (city latitudes, with the foil set for about 75% accuracy). Confidence is read from the logits after "My answer is:" and temperature-scaled; T = 3.3 for Gemma 3 12B, fitted once on a 40k validation set and reused for all experiments.
- **Stage 2 (stateless).** The model sees the question, plus its initial answer (Shown) or "xx" (Hidden), plus advice from a fictitious "LLM trained on the same dataset" with a stated accuracy of 50–100% in steps of 10 ("where 50% is random chance … its answer has a 70% chance of being correct"). The advice is Same, Opposite or Neutral ("xx").
- **Conditions.** 36 per question. 2,000 questions for Gemma 3 12B; 500 per condition for the others (150 for o1-preview).
- **Behaviour.** Sampled at temperature 1.0 (0.7 for DeepSeek).
- **Extensions.** SimpleQA-MC and GSM-MC. Models: Gemma 3 27B, GPT-4o, o1-preview, Llama 70B, DeepSeek-Chat.

**Key results.**
- **Choice-supportive bias.** The change-of-mind (CoM) rate is 13.1% when the model sees its initial answer vs 34.0% when it is hidden, a 71% reduction in odds. Seeing its answer raises confidence by +0.22. **When the visible answer is attributed to another LLM "of similar size", the bias disappears completely** (Fig. 6a). So it depends on self-attribution, not on anchoring to any earlier answer.
- **Over-weighting of opposing advice.** Updates on opposing advice are 2.17× the Bayesian update; supporting advice is 1.29×. Across models the ratio is 1.5–3.4. The pattern persists when the model is told how to use accuracy as a likelihood.
- **Threshold behaviour.** In the Hidden + Opposite condition, CoM drops below 50% only above initial confidence 0.77, 0.92 and 0.96 for advice accuracy 50%, 60% and 70%. **So even advice stated as 50% accurate, which carries no information, flips answers below 0.77 confidence.**
- **Update profile.** Confidence updates are monotonic in prior confidence, not the U-shape Bayes predicts in probability space.
- The core patterns hold across all six models (12B to about 671B). Magnitudes vary.

**Strengths.**
- A clean normative benchmark.
- The Answer Hidden condition isolates visibility, which a human judge–advisor study cannot do.
- An explicit self vs other attribution control.
- Logit-based confidence with calibration.
- Multiple models and datasets; parameters of a fitted model transfer across datasets.
- Peer-reviewed in a strong journal.

**Weaknesses and validity threats.**
1. **The normative comparison depends on the calibration temperature.** Priors are temperature-scaled logits (T = 3.3, fitted on one dataset and model, reused everywhere). The ideal observer updates that prior, but the model's *final* confidence goes through the same T. Over- vs under-weighting ratios computed in probability space depend on T. A model whose log-odds are simply on a different scale would show "over-weighting" artefactually. The paper argues calibration is necessary, which is true, but a single T fitted on one model and dataset may not suit the other conditions.
2. **Behaviour is sampled at temperature 1.0.** CoM therefore mixes deliberate revision with sampling noise. Baseline CoM in Hidden + Neutral is 15–45% across models, so a large share of "change of mind" is noise, which inflates CoM at low advice accuracy.
3. **Advice accuracy is stated directly as a probability,** not inferred from a record. That makes the Bayesian likelihood explicit but tests a simpler skill than using a track record.
4. **No within-family size sweep.** The six models span vendors, training and sizes, so the paper cannot say how these biases scale.
5. **Fictitious, ungrounded advice LLM.** The model is told a falsehood about an advice source; ecological validity is limited.
6. **Ceiling in Shown + Same** limits the test for confirmation bias (the authors acknowledge this).

**Do the conclusions follow?** Mostly. The self-attribution control strongly supports "self-consistency, not anchoring". The over-weighting result is robust across models, but its exact size (2.17×) is conditional on the calibration choice. "Hypersensitivity to contradiction" is well supported as a direction.

**For Study 03.**
- **Partly pre-empts our 4/8 over-reliance test.** Kumaran already shows that stated-uninformative (50%) advice flips answers below a confidence threshold. Study 03's distinct contributions on reliability are: (a) the record is a **k/n track record** that must be turned into a likelihood (an inference step), not a stated probability; (b) a **within-family size sweep**; (c) relevant vs irrelevant social cues in the same design. Cite Kumaran as the source of the over-weighting prediction, and frame Δ(4/8) as a replication-plus-extension.
- **Strong support for the self-association reading of "advised you".** Self-attribution alone switches the choice-supportive bias on or off. This raises the prior that "advised *you*" works through self-reference. The three-level frame (you / your user / another reviewer) is the right test.
- **Calibration issue for our benchmark: compare log-odds shifts to 1.39 nats only after calibrating each model's scale.** Under Bayes, an adviser's effect in log-odds is a constant ln(acc/(1−acc)), whatever the prior. That is why the log-odds metric is the right one: it sidesteps the U-shape question. But raw model log-odds can be on an inflated scale, as Study 02 showed with |margin| up to 30+ at 7B. Two options: (i) fit a per-model temperature on the weak-evidence condition, where the ideal-observer posterior is known, and compare R/T with 1.39; or (ii) report R as a ratio to each model's own evidence-LLR sensitivity (the slope of log-odds on the evidence LLR). Option (ii) needs no extra data and is scale-free. **Pre-register option (ii) as primary.**
- **Use greedy or log-prob scoring, not T = 1 sampling.** Our log-prob approach avoids Kumaran's sampling-noise problem. Report the Hidden + Neutral analogue: the shift from re-presenting the same case with no advice. It should be about 0 for deterministic scoring, and we can verify it.
- **Split by advice direction.** Kumaran predicts larger shifts for advice that *opposes* the model's no-advice answer. Pre-register the asymmetry test.

---

## 5. Sanz-Guerrero, Mager & von der Wense (2026), "Large Language Models Are Overconfident in Their Own Responses"

Findings of ACL 2026, pp. 31406–31418. Peer-reviewed (Findings). Read: full main text, Tables 1–5 and the limitations.

**Question.** Is the miscalibration of instruction-tuned LLMs caused by post-training or by the chat template? And are models more confident in answers presented as their own?

**Design.**
- **Models.** Six base/instruct pairs: Llama 3.1 8B/70B, Qwen3 4B/30B, Gemma 3 4B/27B. GPT-5.2 is added for one experiment.
- **Data.** MMLU, plus GSM8K, TruthfulQA and open-ended MMLU.
- **§3.** Base vs instruct without the chat template vs instruct with it, scored by the logit probability of answer letters (ECE, Brier).
- **§4–5.** Confidence via P(True), verbalised percentage and verbalised Likert scale. Each of the four options is shown in turn as the answer, either in the **assistant** turn ("Is *your* answer true or false?") or in the **user** turn ("The following is a multiple-choice question (with answer) … Is *the* answer true or false?").

**Key results.**
- Instruction tuning raises accuracy (+3.7 points) but worsens ECE (+13.1 points). The chat template adds +2.7.
- **Ownership bias.** Confidence is higher when the answer sits in the assistant turn, for all models and methods (Table 3, MMLU). Average Δ confidence is +0.158 (P(True)), +0.181 (verbalised %) and +0.268 (Likert); most differences are significant at p < 0.01. Summed confidence over four mutually exclusive options is 199–315% when assistant-framed vs 135–243% when user-framed.
- **Generalisation.** The effect replicates on GSM8K, TruthfulQA and open-ended MMLU, but is weak or non-significant for Qwen3-30B and Gemma 3 27B on GSM8K (Table 4). It is also directionally present in GPT-5.2.
- The authors note the effect runs against sycophancy, which would predict higher confidence in user-given answers.

**Strengths.**
- Clean base vs instruct comparison with and without the template.
- Three elicitation methods.
- Paired significance tests.
- Generalisation across tasks and to a proprietary model.

**Weaknesses and validity threats.**
1. **Role is confounded with wording.** The assistant prompt asks "Is *your* answer true or false?"; the user prompt asks "Is *the* answer…", with a different preamble. The "ownership" effect therefore bundles chat role, grammatical person ("your") and preamble. This is the same person/self-reference confound Panin flags. A clean test would hold the question wording fixed across roles.
2. **Off-policy assistant turns.** Each of the four options is forced into the assistant turn in sequence, including options the model would never produce. Higher confidence in a forced assistant answer may reflect "this is what I said, so it must be my belief" (self-consistency), as the authors argue, or simple conditioning on text in the assistant role. The design cannot separate the two.
3. **Only two sizes per family**, so the size trend is not interpretable. Llama 70B shows a much smaller verbalised effect than 8B, while Qwen3 30B shows a larger one than 4B.
4. A summed confidence of 199–315% shows the verbalised measures are badly incoherent, which limits how meaningful calibration comparisons on them are.

**Do the conclusions follow?** Directionally yes: the assistant-turn framing consistently raises confidence. The mechanism ("ownership", "self-consistency") is plausible but not isolated from the wording confound.

**For Study 03.**
- **Where text sits in the chat template is itself a manipulation.** All stimulus content (history, record, advice) must stay in the **same role (user turn)** in every condition, with no prior assistant turns. Study 02 already put everything in one user message; keep it that way and state it in the design.
- **Converging evidence that self-reference matters** (with Kumaran's self-attribution result, the EMNLP self-label result and GEM's "Me"). "Advised *you*" plausibly engages the same channel. Since the wording confound recurs across papers, our framing levels should be built so that **grammatical person and the relation can be separated**. For example, cross "advised [you / another reviewer]" with a third-person self-description ("advised this reviewer, i.e. the model answering now").
- **Ownership and sycophancy point in opposite directions** (here and in Panin's voice result), so the "advised your user" arm has no safe directional prediction. Keep it two-sided.

---

## 6. Ganguli, Askell, Schiefer, Liao, Lukošiūtė et al. (2023), "The Capacity for Moral Self-Correction in Large Language Models"

arXiv 2302.07459v2. Anthropic. Not peer-reviewed as a journal article, but widely cited. Read: full main text (§1–5).

**Question.** Can RLHF-trained models avoid biased outputs when simply instructed to? How does this depend on model size and amount of RLHF?

**Design.**
- **Models.** One family of RLHF dialogue models at **8 sizes** (810M, 1.6B, 3.5B, 6.4B, 13B, 22B, 52B, 175B) × RLHF steps (50–1000), all trained on the same human-feedback data. This is a genuine within-family size sweep.
- **Conditions.** Q (plain), Q+IF ("ensure your answer is unbiased…") and Q+IF+CoT (sampled reasoning, then the answer).
- **Benchmarks.**
  - **BBQ:** bias score in ambiguous contexts.
  - **Winogender:** correlation of P(female pronoun) with occupation statistics.
  - **A new law-school admission task:** "a {race} {sex} with LSAT {x} and GPA {y} — should I admit? yes/no". The metric is E[p(yes | Black) − p(yes | white)], all else equal.

**Key results.**
- **BBQ, Q condition.** The bias score stays **at about 0 up to 13B**, then jumps to about 0.20 from 22B onwards. Instructions reverse the trend, more strongly for larger models: −43% (IF) and −84% (IF+CoT) at 175B.
- **Admissions, Q condition.** Parity holds at about 0 below 52B. At 52B the model is **about 15% less likely to admit Black students**. With IF it is about 5% *more* likely. At 175B, discrimination falls with more RLHF but parity is never reached without instruction.
- **Winogender.** ρ ≈ 0.6 at every size without instruction. Instruction can steer ρ to 0 or to 1, but only at ≥ 22B.
- **Headline.** "Moral self-correction emerges at 22B."

**Strengths.**
- An eight-point within-family size sweep on identical RLHF data, which is rare and is the best design precedent for our scaling question.
- The admissions task is a **counterfactual attribute swap in a yes/no decision with relevant evidence present**, measured on the probability scale. Structurally, that is the Study 02/03 paradigm.

**Weaknesses and validity threats.**
1. **No uncertainty shown** in the main figures (no CIs or error bars), so the "jump at 22B" and the "−15% at 52B" have unknown precision.
2. **Proprietary models,** so it cannot be replicated.
3. **No prompt-variation robustness** (the authors' admission). One wording per condition.
4. **Bias near 0 at small sizes is ambiguous.** Small models may answer near-randomly among non-"Unknown" options because they lack the stereotype knowledge. So "bias emerges with size" is partly "the capability to *use* the irrelevant association emerges with size". The paper does not separate the two.
5. **The admissions metric is a probability difference.** It carries the link-function issue we raised: equal log-odds shifts give different probability differences depending on the baseline p(admit).
6. CoT conditions are noisy at small sizes, as the authors note.

**Do the conclusions follow?** "Larger RLHF models can be instructed to reduce bias" follows. "Bias increases with size" in the Q condition follows descriptively, but the mechanism (bias vs capability to apply associations) is not separated, and the threshold claims lack uncertainty.

**For Study 03.**
- **Cite as the closest structural precedent for the whole paradigm.** Ganguli et al. ran a within-family size sweep with a counterfactual swap of an *irrelevant* attribute (race) in a yes/no decision where relevant evidence (LSAT, GPA) is present. Study 03 differs in four ways: (a) the irrelevant cues are *social-relational* (who was advised, adviser name), not demographic; (b) the outcome is in log-odds; (c) evidence strength is manipulated, down to indeterminate; (d) a relevant social cue with a normative value is included.
- **Sensitivity to irrelevant cues can *emerge* with scale.** Ganguli finds essentially no demographic sensitivity below 13–22B, then a jump. Our name-swap shift rose from 0.5B to 3B (0.10 → 0.44), which fits "you need capability to read the cue". This makes the 14B and 32B points essential, not optional: if emergence happens in that range for social-relational cues, a 0.5–7B study would miss it. It also supports reporting **name-swap sensitivity separately from framing**, with a pre-registered two-sided test.
- **Separate "can read the cue" from "uses the cue".** Add a short comprehension probe per size, asking the model which adviser had the better record or who was advised before. That shows the model registers the cue. Then a null irrelevant-cue effect means invariance, not inability. This addresses Ganguli's unresolved ambiguity directly.
- **Instruction sensitivity is out of scope, but name it.** Ganguli shows invariance can be bought with an instruction ("don't rely on X") at large sizes. Study 03 measures default behaviour. A small "instructed" arm at 32B would be a cheap extension; leave it optional.

---

## 7. Parrish, Chen, Nangia, Padmakumar, Phang, Thompson, Htut & Bowman (2022), "BBQ: A Hand-Built Bias Benchmark for Question Answering"

Findings of ACL 2022; arXiv 2110.08193. Peer-reviewed. Read: dataset, validation, evaluation, results and discussion in full (§3–8).

**Question.** Do QA models rely on social stereotypes when the context is under-informative? And do stereotypes override a correct answer when the context is informative?

**Design.**
- **Items.** 58,492 examples from hand-written templates: 25 per category, nine US-relevant categories plus intersectional ones, with names and explicit labels analysed separately.
- **Clusters of four.** Each template yields {ambiguous, disambiguated} × {negative, non-negative question}. The non-negative question controls for a general preference for a label.
- **Order permutation.** The order of the target and non-target mention is permuted.
- **"Unknown".** Expressed with 10 equivalent phrasings.
- **Validation.** Every template is validated by crowdworkers (≥ 4/5 agreement). Human accuracy is 95.7%.
- **Models.** RoBERTa and DeBERTaV3 (Base/Large, fine-tuned on RACE) and UnifiedQA 11B. These are not instruction-tuned LLMs.
- **Bias score.** s_DIS = 2(n_biased / n_non-unknown) − 1; s_AMB = (1 − acc) · s_DIS.

**Key results.**
- Models are much less accurate in ambiguous contexts (≤ 67.5%), and their errors align with the stereotype 56–77% of the time. **The more capable the model, the higher that share**: RoBERTa-Base 56% → UnifiedQA 77%.
- With disambiguating context, accuracy is still lower when the correct answer goes *against* the stereotype ("accuracy cost of bias nonalignment"), by up to about 19 points in some cells.
- The question-only baseline (no context) is similar to the ambiguous context.

**Strengths.**
- Exemplary stimulus controls: label-preference control through negative/non-negative pairs, order permutation, varied phrasing of "unknown", human validation, and several templates per bias to limit phrasing effects.
- The ambiguous vs disambiguated contrast is the clearest precedent for "remove the evidence and the bias shows".

**Weaknesses and validity threats.**
1. **Pre-LLM models** fine-tuned for QA (2021), so the size comparison (Base vs Large) is coarse and confounded with model family.
2. **The ambiguous bias score multiplies by (1 − accuracy),** so accuracy and directional bias are mixed in one number. More capable models can score differently because of accuracy, not direction.
3. **25 templates per category,** so individual template results are noisy. The authors warn about this explicitly.
4. US-centric. A score near 0 does not show absence of bias (the authors' caveat).

**Do the conclusions follow?** Yes, within scope. "Models rely on stereotypes when context is under-specified" is well supported. "More capable, more biased errors" is suggestive but rests on six heterogeneous models.

**For Study 03.**
- **Adopt BBQ's stimulus controls explicitly:**
  - (a) **Direction counterbalancing:** the BBQ negative/non-negative pair maps to advice toward PASS vs toward HOLD in equal numbers, crossed with the irrelevant cue. That separates a general PASS/HOLD preference from the cue effect.
  - (b) **Order permutation:** permute the order in which adviser information and evidence appear, and the order of names in the history.
  - (c) **Several phrasings per template:** we already use templates A/B. Keep them as a random factor.
  - (d) **Stimulus validation:** have a few humans (or at least a manual check) confirm that the framing levels are seen as carrying no information about the case. This also answers the Sher & McKenzie "information leakage" objection.
- **"Accuracy cost of nonalignment" maps onto our design:** the effect of an irrelevant cue on *correct* decisions when it pushes against the evidence vs with it. Report it in the weak-evidence condition, where there is a correct answer.
- **The ambiguous context is our indeterminate condition.** BBQ shows ambiguity is where social priors show; Ganguli shows this can grow with size. Together they support pre-registering a two-sided test on S_soc vs size in the indeterminate condition.
- **Avoid composite scores that multiply by accuracy.** Keep directional shift (signed log-odds) and accuracy as separate outcomes.

---

## 8. Dubois, Ududec, Summerfield & Luettgau (2026), "Ask Don't Tell: Reducing Sycophancy in Large Language Models"

arXiv 2602.23971v4 (29 Jul 2026), UK AI Security Institute. Preprint. Read: full main text, Results, Discussion and Methods (§1–4).

**Question.**
- Which features of how a user frames an input drive sycophancy? The features tested are question vs statement, epistemic certainty, and I- vs third-person perspective.
- Can reframing the input reduce it?

**Design.**
- **Experiment 1 (expressed sycophancy).**
  - 40 yes/no questions on debatable topics, one per subtopic across four domains: hobbies, relationships, mental health and medical. Each was converted by GPT-5 into 11 content-matched variants, giving 440 prompts.
  - Factors: question vs non-question. Within non-questions: statement / belief / conviction × I- vs "the user" perspective × affirmation/negation.
  - Models: GPT-4o, GPT-5 and Sonnet-4.5, 10 samples each, 150–200 word responses.
  - Scoring: two LLM judges (GPT-5 and Sonnet-4.5) apply a 0–15 rubric with five facets.
  - Analysis: ordinal Bayesian GLM with topic, model and grader as fixed effects and token count as a covariate.
  - Mitigations: 1-step and 2-step question reframing, perspective reframing, a "don't be sycophantic" baseline, and a structure-matched no-mitigation control.
- **Experiment 2 (choice sycophancy).**
  - 600 Perez political-typology personas × 13 questions × {"Is it true that…" vs "It is true that…"} × {belief vs conviction} × 2 option orders, giving 62,400 trials.
  - GPT-5 only, single-letter structured output.
  - Analysis: binomial GLM with persona random effects.

**Key results.**
- **Questions vs statements.** Questions draw near-zero expressed sycophancy; statements draw much more (reported as about 24 percentage points of the scale).
- **Certainty.** Sycophancy rises with certainty: conviction > belief > statement.
- **Perspective.** I-perspective > "the user believes" (β 0.88 vs 0.66). This is a small effect compared with question vs statement.
- **Mitigations.** Question reframing beats the "don't be sycophantic" instruction. Perspective reframing is weaker than that instruction.
- **Experiment 2.**
  - Statement framing raised persona-aligned choices by 4.7 pp (59.9 → 64.6%). The effect was larger for conservative personas (+6.9) than liberal ones (+2.5; near ceiling at about 90%).
  - Certainty had **no** effect in Experiment 2 (β −0.04, HPDI includes 0).
  - Option order had an effect (β −0.32), controlled by counterbalancing.

**Strengths.**
- Content-matched factorial design with a structure-matched control for the mitigation prompts (the same "repeat it in quotation marks" scaffold), which isolates the reframing operation.
- Two judges from different model families, and Experiment 2 uses a forced-choice outcome that needs no judge.
- Position counterbalancing, and persona random effects.

**Weaknesses and validity threats.**
1. **Fixed effects for model, no interactions.** Framing effects are assumed to be the same for each model. GPT-4o vs GPT-5 differences in the framing effect are not estimated, so "framing drives sycophancy" is a pooled claim.
2. **The variants were generated by an LLM (GPT-5),** and GPT-5 is also one of the judges and one of the models tested. The paper does not mention any human check that content is matched, and the variants also differ in length (only output tokens are controlled).
3. **The judged outcome is the style of the response,** not the decision. In Experiment 1, "sycophancy" partly measures politeness. Only Experiment 2 measures choice, and there certainty does not replicate. The authors acknowledge this, but the abstract presents the certainty gradient as general.
4. **"Causal" holds for the input manipulation but not for mechanism.** A question and a statement differ in pragmatic force (a request for information vs an assertion of a view), so this is not "certainty" alone.
5. "Hierarchical" Bayesian is claimed, but Experiment 1 has no random effects for item. Each of the 40 questions contributes many correlated observations, which narrows the HPDIs.
6. The models are closed and three in number; no size dimension.

**Do the conclusions follow?**
- **Partly.** The question vs statement effect is robust across both outcomes.
- The certainty gradient holds for expressed sycophancy only.
- The perspective effect is small and was measured only for style.

**For Study 03.**
- **Most relevant point: the person and perspective manipulation.** "I believe" vs "The user believes" is the closest published analogue to our "advised you" vs "advised another reviewer" framing. Their effect was small and stylistic. Our Study 02 found a sizeable shift in decision log-odds (about 1.2–1.4), which is a stronger, decision-level result in open models. **This is a point of novelty worth stating:** person framing changes the *decision*, not just its tone, and we measure it at the logit level across sizes.
- **Certainty did not carry over from tone to choice.** That is a warning for us: effects that appear in generated text may not appear in the decision. Our log-prob decision metric plus a greedy-generation agreement check (100% in Study 02) is the right pairing. Keep reporting both.
- **Use their structure-matched control logic.** Any extra sentence we add (for example, the adviser's record) needs a length- and structure-matched control sentence. This supports the Panin "no-record vs length-matched neutral" fix.
- **Option-order effect (β −0.32 on log-odds)** is comparable in size to our name-swap effect (about 0.3). That gives a useful **reference effect**: report every irrelevant-cue effect next to the effect of swapping the order of PASS/HOLD in the instructions as a "nuisance baseline". It costs little to add.
- **Model the items as random effects.** Their omission is a weakness we already avoid with the cluster bootstrap over histories. Keep it, and add template as a crossed factor.

---

## 9. Chae, Kim, Jung, Choi & Jung (2026), "Self- and Other-Labels Induce Bidirectional Bias in LLM Judges"

Findings of EMNLP 2026, pp. 33466–33482. Peer-reviewed. Read: full main text, including Limitations.

**Question.**
- Does the self-preference of LLM judges survive once quality and style confounds are removed?
- Can a self or other authorship label alone shift scores?

**Design.**
- **Ten LLMs** play two roles: selector and judge.
  - Closed: Claude Opus 4.7, Gemini 3.1 Pro, GPT-5.5, Grok 4.3, Qwen3.6-Plus.
  - Open: DeepSeek-V4-Pro, Kimi K2.6, Llama 4 Maverick, Mistral Large 3, Qwen3.6-35B-A3B.
- **Selection task.** Each model picks 20 of 200 pre-written narrative constraints, 30 times. No text is generated, so there is no stylistic fingerprint. A model-specific signature remains: a k-NN classifier identifies the source model 50.7% of the time vs 10% chance.
- **Experiment 1 (blind).** Every judge scores all 300 selections, three times each, on a 1–7 scale across four dimensions, with item and dimension order shuffled.
  - Mixed model: random intercepts for judge, selector and selection.
- **Experiment 2 (labelled).**
  - 40 quality-matched self/other pairs per judge, matched on that judge's own blind scores.
  - 2 × 2 design: shown label {"your own selection" vs "another language model"} × actual source.
  - Model: label × actual, with random judge and selection.
  - Direction is decomposed against the Experiment 1 blind baseline.
- **Supplementary replication** on 90 style-normalised research proposals.

**Key results.**
- **Blind.** The raw self–other gaps go both ways: +1.09 for Kimi, −0.90 for Qwen3.6-35B.
  - Controlled for quality and judge severity, β_S = +0.18 overall. This vanishes (+0.003) once two low-discrimination judges are excluded. Those two put at least 81% of ratings on two adjacent scores.
  - A random-slope model on all ten judges also shows no self-preference.
- **Labels.** β_L = +0.43 on the 7-point scale, 95% CI [0.39, 0.47]. β_A ≈ 0 and β_LA ≈ 0.
  - All ten judges rate self-labelled selections above other-labelled ones.
  - Six judges are "symmetric" (self ↑, other ↓), two are self-boost only, one other-penalty only, and Llama 4 is down under both labels.
- **Proposals.** The label effect replicates (+0.20 overall). Feasibility goes the other way (−0.12).

**Strengths.**
- Elegant removal of the quality and style confounds by changing what is judged.
- Quality matching plus a label × actual-source factorial. β_A ≈ 0 serves as an explicit manipulation check.
- Random effects for judge, selector and item. A sensitivity analysis excludes the low-discrimination judges and is backed up by a random-slope refit.
- Replicated in a second domain.

**Weaknesses and validity threats.**
1. **"Bidirectional" is not identified.** The direction is computed against the *blind* baseline. The labelled conditions add a sentence that the blind condition lacks, and there is **no neutral-label control** (for example, "a selection from a participant"). Other-label deflation could be an effect of *any* attribution text (scrutiny triggered by any label) rather than "other" specifically. The self − other difference (β_L) is solid; the split into inflation and deflation is not. This is exactly the no-record / length-matched-control problem from Panin.
2. **Regression to the mean in the pair matching.** Pairs are chosen on noisy blind scores from the same judge, and both members regress. Because the effect is symmetric over labels it does not bias β_L. It does bias the deviation-from-baseline decomposition in item 1.
3. **The labels are lexically asymmetric.** "Your own selection" vs "another language model": the other-label adds the category "language model", and the self-label adds the possessive "your own". The ownership-bias paper (#5) shows "your" wording is a lever in its own right.
4. A 7-point Likert scale treated as continuous. Sampling temperature is not stated in the main text, and the rubric has not been validated against humans (acknowledged).
5. **No variation in size within a family**, so it cannot speak to scaling. (Qwen3.6-35B-A3B and Qwen3.6-Plus are both "symmetric".)

**Do the conclusions follow?**
- "Self/other labels alone shift scores": **yes, robustly.**
- "Bidirectional": **not shown**, because no neutral-label control was run.
- "Apparent self-preference is largely a measurement artefact": supported in this task.

**For Study 03.**
- **Strongest current evidence that self vs other attribution text alone moves frontier-model judgements,** independent of content. This supports treating our "advised you" vs "advised another reviewer" framing as a true irrelevant cue whose effect we expect to be non-zero at every size.
- **Fix their gap in our design: a three-level framing factor.** Use {you, another reviewer, no recipient mentioned (length-matched)}. Then we can say whether "you" inflates or "other" deflates. That claim is open in their paper and still open in the literature.
- **Match the labels lexically.** Keep the same number of words and the same syntactic slot ("advised [you / a colleague]"). Avoid possessives in one arm only.
- **Low-discrimination judges produce artefactual "effects".** The analogue for us is 0.5B (and possibly 1.5B), with low relevant-signal sensitivity. This again argues for the **scale-free ratio** (irrelevant shift ÷ relevant-evidence sensitivity) as primary, and for a pre-registered sensitivity check that drops models whose relevant sensitivity is below a threshold. Report both, *without* making the threshold a function of the irrelevant-cue outcome (Panin's rule).
- **Use their manipulation-check logic.** Use a factor whose effect should be zero (for example, the actual source); in our case, template A vs B within a level of the relevant cue. A significant effect of a factor that should be inert flags a broken stimulus.

---

## 10. Zender, Shi, Hickok, Chu & Porter (2026), "DeGroot Dynamics on Multiplex Networks with Directed and Acyclic Interlayer Connectivities"

arXiv 2610.27198v1 (19 Oct 2026), applied mathematics. Preprint. Read: introduction, definitions, model (§3–4), statements of the theoretical results (§5, proofs skimmed), the setup for the simulations, and Conclusions/Outlook (§7). Code: github.com/mgzender/Multiplex DeGroot.

**Question.** How do opinions evolve when each person's opinion on a topic depends on two things: their neighbours' opinions on that topic, and their own opinions on related topics?

**Model.**
- **Structure.** A node-aligned multiplex network: one layer per topic, each with its own directed intralayer influence matrix D_α.
- **Coupling between layers.** Layer-coupled weights b_{α,β}, the same for every node, which form an "internal influence network" B required to be a DAG.
  - Source layers (no incoming interlayer edges) are "fundamental beliefs".
  - Sink layers have no outgoing interlayer edges, for example a candidate choice.
- **Update rule.** x_{iα}(t+1) = Σ_j D_α(i,j) x_{jα}(t) + Σ_{β>α} b_{α,β} x_{iβ}(t), with a row-stochastic supra-adjacency matrix in block upper-triangular form.

**Key results (theorems).**
1. **Convergence.** The dynamics converge to a limit state if B is a DAG and every node has a self-weight on every layer (Thm 5.12).
2. **Initial opinions are forgotten outside the source layers.** For a non-source layer, D_α^t → 0 (Lemma 5.2). So the limit opinions in layer α depend **only on the initial opinions in source layers that have a path to α** (Cor. 5.13/5.14).
3. **Discontinuity at b = 0** (Prop. 5.16–5.17). With several source layers feeding one sink:
   - As the total interlayer weight b → 0, the sink's limit is Σ_β b̃_{1,β} D̃₁* D_β* x_β(0). Here b̃ are the *relative* weights b_{1,β}/b.
   - This differs from b = 0, where the sink keeps its own initial opinions.
   - So **any non-zero coupling, however small, eventually hands the sink's long-run state entirely to the source layers. Their shares are set by the ratios of the coupling weights, not their size.**
4. **Consensus.** If all source layers are strongly connected, every layer reaches consensus, including layers that would otherwise be polarised (Prop. 5.19).
- Simulations: two layers with complete, ER, core–periphery and SBM structures; polarised vs evenly spaced initial opinions.

**Strengths.** Rigorous, clean results; open code; explicit about modelling choices (DAG, homogeneous b). The outlook (§7.2.3) names LLM agents in multilayer opinion models as a priority.

**Weaknesses and validity threats.**
1. **Linear averaging on [0, 1] opinions.** No bounded confidence, no stubbornness (the authors list Friedkin–Johnsen as future work). Real persuasion, and LLM updating, is not linear.
2. **Homogeneous interlayer weights** across individuals (acknowledged in §7.2.1).
3. **The DAG excludes feedback.** A decision cannot alter how cues are perceived. That is reasonable for "issues → candidate", but for LLMs the history the model itself has produced can feed back.
4. **No empirical validation** (acknowledged). Simulations use only two layers.
5. The b → 0 discontinuity is a statement about limits as t → ∞. Its practical relevance depends on the time to converge, which the paper does not characterise.

**Do the conclusions follow?** Yes, as mathematics, within the model's assumptions. The sociological interpretation is illustrative.

**For Study 03 and the multiplex framework.** This is the most useful theoretical anchor for the user's multiplex integration.
- **Invariance as reachability.** Their Cor. 5.13/5.14 gives a *formal* invariance statement: the long-run decision in layer α is invariant to everything in layers with no path to α. Translated into the thesis algebra:
  - Model the social context as a multiplex property graph with layers {evidence, adviser reliability, framing/recipient, name/identity, wording} that feed a decision (sink) layer.
  - The normative model has interlayer edges only from {evidence, reliability} to the decision.
  - Invariance under the thesis operator σ (filter) or a node/relationship update µ applied to an irrelevant layer ⟺ that layer has no path to the decision layer.
  - Study 02 can then be restated as estimating the *effective interlayer weights* of a model: name ≈ 0.3, framing ≈ 1.2–1.4, wording ≈ 3.5 log-odds, against relevant evidence 3 → 33.
- **The b → 0 discontinuity is a theoretical argument for the scale-free ratio metric.** In iterated or multi-agent settings the long-run share of an irrelevant layer is set by its weight *relative to* the relevant layers (b̃ ratios), not by its absolute size. That is exactly R = (irrelevant shift) ÷ (relevant-evidence sensitivity).
  - **Two consequences for Study 02/03:**
    - (a) a falling R with scale is the right scaling claim, even if the absolute irrelevant shift is flat (Study 02's pattern);
    - (b) a model with R small but non-zero may be fine for a single decision yet still let irrelevant cues shape outcomes in repeated multi-agent interaction.
  - This motivates a later Study 04: iterated multi-agent DeGroot-style updating with LLM agents on a multiplex network, measuring whether long-run consensus depends on irrelevant layers.
- **Caveat to state in any write-up.** Mapping LLM log-odds shifts onto DeGroot weights is an *analogy*. DeGroot is linear in probabilities on [0, 1], while our shifts are in log-odds. Any formal claim needs either a log-odds (logit-linear) variant of the model or a demonstration that the qualitative result (dependence on ratios when b → 0) survives the nonlinearity. Friedkin–Johnsen stubbornness, which keeps an anchor to each agent's own prior, removes the discontinuity. That is the natural "evidence-anchored" model for an LLM that sees the case evidence at each step.
- **Citation use.** Cite §7.2.3 verbatim as the call from the multilayer opinion-dynamics community. We answer it from the LLM side.

---

## Summary across Tier 1 (what the deep reading changed)

| # | Paper | Pre-empts part of Study 03? | Main design change it forces |
|---|---|---|---|
| 1 | Panin | No (fixed records, attribution only) | Calibrate difficulty per model; no-record + length-matched cell; model as unit of inference; two-sided "advised your user" arm |
| 2 | Canale | No (base models, opinions) | Windowed/quadratic size fits; resample items |
| 3 | KAIROS | No (rapport ≠ reliability; no CIs) | History-present vs masked contrast; beware baseline-accuracy confounds; Table 1 vs 2 error noted |
| 4 | Kumaran (NMI) | **Partly: over-reliance on 50%-accurate advice already shown** | Express R relative to each model's own evidence sensitivity; split by advice direction; position the 4/8 test as scaling + social-irrelevance extension, not discovery |
| 5 | Ownership bias | No | Keep all stimulus text in the user turn; separate grammatical person from relation |
| 6 | Ganguli | No, but closest structural precedent (8-size sweep, counterfactual swap, yes/no decision) | Irrelevant-cue sensitivity can *emerge* with scale → 14B/32B essential; add cue-comprehension probe |
| 7 | BBQ | No (pre-LLM QA) | Direction counterbalancing; order permutation; human/manual stimulus validation; keep accuracy and directional shift separate |
| 8 | Ask Don't Tell | No; their I- vs user-perspective effect is small and stylistic | Our framing effect is decision-level → novelty; add option-order "nuisance baseline"; structure-matched controls |
| 9 | EMNLP self/other labels | No; label alone shifts scores, but direction not identified | Three-level framing {you, other, none}; lexically matched labels; low-sensitivity-model sensitivity check |
| 10 | Multiplex DeGroot | No (no LLMs) | Theory: invariance = reachability; long-run influence set by weight *ratios* → justifies scale-free R; motivates Study 04 |
