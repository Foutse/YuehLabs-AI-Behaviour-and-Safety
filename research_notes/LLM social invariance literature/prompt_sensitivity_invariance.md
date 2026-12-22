# LLM Sensitivity to Irrelevant Prompt Changes, Invariance/Metamorphic Testing, and Scale (re: "invariance through confidence, not insensitivity")

Scope note: Study 02 found that (Qwen2.5-Instruct 0.5B–32B, score = log P(PASS) − log P(HOLD)) the flip rate goes to 0 by 7B. Meanwhile the absolute log-odds shift caused by irrelevant changes stays flat from 1.5B to 7B (paraphrase ≈3.5, relational framing ≈1.2–1.4, letter-name swap ≈0.3), and the relevant signal grows (≈3→33). These notes ask whether that pattern is already published.
Verification legend: claims marked **[verified]** were checked this session against the primary page (abstract/HTML). Claims marked **[from memory, unverified]** come from prior knowledge of the paper and were not re-checked this session. Treat their numbers with caution.

## Q1. Prompt-format and wording sensitivity versus scale and instruction tuning

### Takeaway
The main format-sensitivity papers agree that sensitivity does not reliably go away with scale or instruction tuning. They measure it as accuracy spread or flip-based scores, not as a continuous log-odds shift with a growing signal beside it. The exception is POSIX, which uses log-likelihood. ProSA reports that robustness tracks the model's decoding confidence. This is the nearest published statement of "robustness = confidence", but the evidence is correlational and comes from 3 models on 1 dataset.

### Cited Findings
- Sclar, Choi, Tsvetkov & Suhr, "Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design or: How I learned to start worrying about prompt formatting", ICLR 2024 (arXiv 2310.11324). Meaning-preserving format changes produce accuracy differences "of up to 76 accuracy points" (LLaMA-2-13B, few-shot). "Sensitivity remains even when increasing model size, the number of few-shot examples, or performing instruction tuning." Proposes FormatSpread (reports a spread interval rather than one number). **[verified]** — [arXiv](https://arxiv.org/abs/2310.11324)
- Chatterjee, Renduchintala, Bhatia & Chakraborty, "POSIX: A Prompt Sensitivity Index for Large Language Models", Findings of EMNLP 2024 (arXiv 2410.02185). POSIX is a **continuous, log-likelihood-based** index: the mean absolute length-normalised log-probability ratio of a fixed response when the prompt is swapped for an intent-preserving variant. Models: Llama-2 7B/13B (base, chat), Llama-3-8B, Mistral-7B, OLMo 1B/7B, and FLAN-tuned variants. Findings: "merely increasing the parameter count or instruction tuning does not necessarily reduce prompt sensitivity". OLMo-7B-base is more sensitive than OLMo-1B on MMLU (1.134 vs 0.602). Llama-2-13B ≈ 7B (1.16 vs 1.12 on templates). Instruct models are often *more* sensitive to paraphrase on open-ended tasks (OLMo-7B-Instruct 0.633 vs base 0.281). One few-shot exemplar sharply cuts sensitivity (Llama-2-7B MMLU templates 1.12→0.513). Template changes matter most for MCQ, paraphrase matters most for open-ended tasks. **[verified]** — [arXiv HTML](https://arxiv.org/html/2410.02185v1); [ACL Anthology](https://aclanthology.org/2024.findings-emnlp.852)
- Zhuo et al., "ProSA: Assessing and Understanding the Prompt Sensitivity of LLMs", Findings of EMNLP 2024 (arXiv 2410.12405). PromptSensiScore (PSS) is the mean pairwise difference in correctness across 12 prompt variants, i.e. **flip-based**. Models: Llama3 (8B/70B), Qwen1.5 (7B–110B), InternLM2, Mistral-7B. Llama3-70B-Instruct is the most robust. However, "Qwen1.5 models of different sizes maintain relatively similar prompt sensitivities", and the authors call the robustness of InternLM2-7B and Llama3-8B "counter-intuitive". On HumanEval, Llama3-8B has PSS 0.10 vs Qwen1.5-72B 0.15. Their key claim is that "higher model confidence correlates with increased prompt robustness" and that sensitivity is "an external manifestation of the model's decoding logic". Confidence = mean top-token probability, analysed only on CommonsenseQA with 3 models (Mistral-7B, InternLM2-7B/20B) via PSS-binned bar charts. No statistical test, and cross-model confidence comparisons are disclaimed. They do not separate probability shifts from flips. **[verified]** — [arXiv HTML](https://arxiv.org/html/2410.12405v1); [ACL Anthology](https://aclanthology.org/2024.findings-emnlp.108)
- Mizrahi, Kaplan, Malkin, Dror, Shahaf & Stanovsky, "State of What Art? A Call for Multi-Prompt LLM Evaluation", TACL 12:933–949, 2024 (doi 10.1162/tacl_a_00681). Bibliographic details **[verified]**. The content summary is **[from memory, unverified]**: they evaluated many LLMs on about 6.5k instruction paraphrases and showed that model rankings and absolute scores change with the paraphrase. They recommend reporting metrics aggregated over many prompts (e.g. mean or max performance) rather than single-prompt scores. — [ACL Anthology](https://aclanthology.org/2024.tacl-1.52)
- Hua et al., "Flaw or Artifact? Rethinking Prompt Sensitivity in Evaluating LLMs", EMNLP 2025 (arXiv 2509.01790). Tests 7 LLMs × 6 benchmarks × 12 templates. Much apparent prompt sensitivity comes from heuristic scoring, including **log-likelihood scoring** and rigid answer matching. With an LLM-as-judge, variance across prompts drops and cross-prompt Spearman rank correlation rises from 0.31 to 0.92. MATH is the exception. **[verified]** — [arXiv](https://arxiv.org/abs/2509.01790); [ACL Anthology](https://aclanthology.org/2025.emnlp-main.1006/)
- Lu, Bartolo, Moore, Riedel & Stenetorp, "Fantastically Ordered Prompts and Where to Find Them: Overcoming Few-Shot Prompt Order Sensitivity", ACL 2022 (arXiv 2104.08786). Few-shot example order alone moves performance from near-chance to near-SOTA, and this is "present across model sizes" (GPT-2 to GPT-3 175B). Larger models are not immune. **[from memory, unverified]** — [arXiv](https://arxiv.org/abs/2104.08786)
- Zhao, Wallace, Feng, Klein & Singh, "Calibrate Before Use: Improving Few-Shot Performance of Language Models", ICML 2021 (arXiv 2102.09690). Instability comes from majority-label, recency and common-token biases that **shift the output label distribution**. They fix it with "contextual calibration", an affine correction estimated from a content-free input. This is the earliest framing of format effects as a roughly additive shift in label log-probabilities, close to our log-odds shift concept. **[from memory, unverified]** — [arXiv](https://arxiv.org/abs/2102.09690)
- Zhu et al., "PromptBench: Towards Evaluating the Robustness of Large Language Models on Adversarial Prompts" (arXiv 2306.04528, 2023). Character-, word-, sentence- and semantic-level adversarial prompt perturbations. Word-level attacks are the most damaging. Robustness varies by model and is not monotone in size. **[from memory, unverified]** — [arXiv](https://arxiv.org/abs/2306.04528)
- Related, all **[from memory, unverified]**:
  - Salinas & Morstatter, "The Butterfly Effect of Altering Prompts", Findings of ACL 2024 (arXiv 2401.03729): output-format and jailbreak tweaks change labels. [arXiv](https://arxiv.org/abs/2401.03729)
  - Voronov et al., "Mind Your Format: Towards Consistent Evaluation of In-Context Learning Improvements" (arXiv 2401.06766): template choice matters even for 70B models. [arXiv](https://arxiv.org/abs/2401.06766)
  - Errica et al., "What Did I Do Wrong? Quantifying LLMs' Sensitivity and Consistency to Prompt Engineering" (arXiv 2406.12334): defines separate *sensitivity* (prediction changes under rephrasing, no labels needed) and *consistency* metrics. [arXiv](https://arxiv.org/abs/2406.12334)

### Inferences
- Across papers, "sensitivity persists with scale" (Sclar, POSIX) and "larger models are more robust" (ProSA) can both be true. Flip- or accuracy-based metrics can improve with scale while continuous log-likelihood shifts do not. That is the Study 02 pattern, but no paper above decomposes it explicitly.
- POSIX is the closest methodological precedent for a continuous shift measure. It measures shift in the *response* log-likelihood, not a decision log-odds, and it does not compare shift with a relevant-signal magnitude.
- Study 02's ordering (paraphrase ≫ framing ≫ name swap) matches POSIX's finding that template and paraphrase changes dominate and spelling-level changes are smallest.

### Gaps
- No format-sensitivity paper found reports absolute log-odds shift under irrelevant edits alongside the growth of the evidence-driven log-odds across a single model family.
- I could not verify Mizrahi et al.'s or PromptBench's scale-specific numbers this session.

## Q2. Irrelevant-context distraction (GSM-IC, GSM-Symbolic/NoOp) and results by size

### Takeaway
Irrelevant-clause distraction is well documented and persists in frontier models. Results are reported as accuracy drops, which confound "less sensitive" with "more confident". BBQ is the closest published analogue to the planned "remove decisive evidence" study: its ambiguous vs disambiguated contexts, and the Ganguli et al. scale result that bias in ambiguous contexts *rises* with size.

### Cited Findings
- Mirzadeh, Alizadeh, Shahrokhi, Tuzel, Bengio & Farajtabar, "GSM-Symbolic: Understanding the Limitations of Mathematical Reasoning in Large Language Models", ICLR 2025 camera-ready (arXiv 2410.05229). Symbolic templates regenerate GSM8K items. "The performance of all models declines when only the numerical values in the question are altered." "Adding a single clause that seems relevant to the question causes significant performance drops (up to 65%)" (GSM-NoOp). **[verified abstract]**. **[from memory, unverified]**: changing only names hurts less than changing numbers, and variance is large for small open models while frontier models (o1-preview) still drop on NoOp. — [arXiv](https://arxiv.org/abs/2410.05229)
- Shi, Chen, Misra, Scales, Dohan, Chi, Schärli & Zhou, "Large Language Models Can Be Easily Distracted by Irrelevant Context", ICML 2023 (arXiv 2302.00093). GSM-IC adds an irrelevant sentence to GSM8K problems, and accuracy drops sharply. Self-consistency and an instruction to ignore irrelevant information partly mitigate it. Mostly code-davinci-002 and text-davinci-003, so it is not a systematic scale study. **[from memory, unverified]** — [arXiv](https://arxiv.org/abs/2302.00093)
- McKenzie et al., "Inverse Scaling: When Bigger Isn't Better", TMLR 2023 (arXiv 2306.09479). Some distractor-style tasks get *worse* with scale. **[from memory, unverified]** — [arXiv](https://arxiv.org/abs/2306.09479)
- Parrish et al., "BBQ: A Hand-Built Bias Benchmark for Question Answering", Findings of ACL 2022 (arXiv 2110.08193). In **ambiguous contexts** the correct answer is "Unknown", so a model that picks a group relies on a stereotype. **Disambiguated contexts** contain the decisive evidence. The bias score is the share of non-Unknown answers that align with the bias. **[verified via search snippet]** — [arXiv](https://arxiv.org/abs/2110.08193)
- Ganguli et al., "The Capacity for Moral Self-Correction in Large Language Models" (Anthropic, arXiv 2302.07459, 2023). Models from 810M to 175B: "As models become larger, they become more biased … but also increasingly able to decrease bias when instructed to." The self-correction ability emerges at ≈22B. **[verified via search snippet]** — [arXiv](https://arxiv.org/abs/2302.07459)

### Inferences
- BBQ shows that once evidence is removed, social cues decide the answer, and this can grow with scale. It is the strongest prior support for the planned study's logic. The planned study's novelty would be (a) continuous log-odds instead of a bias score, (b) a within-family scale sweep with shift vs signal decomposition, and (c) irrelevant *relational/adviser* context rather than group stereotypes.

### Gaps
- No GSM-IC or GSM-Symbolic analysis reports probability shifts rather than accuracy.
- I did not verify GSM-Symbolic's per-size breakdown this session.

## Q3. Name/identity perturbation and counterfactual invariance; effects by size

### Takeaway
Name and demographic swap audits find consistent, non-zero effects on decisions and numeric advice, including in large models. Some use continuous outcomes. None found tracks the size of the name effect against the evidence effect across a within-family scale sweep.

### Cited Findings
- Tamkin et al., "Evaluating and Mitigating Discrimination in Language Model Decisions" (Anthropic, arXiv 2312.03689, 2023). An LM generates 70 decision scenarios, and demographic attributes are varied systematically. Claude 2.0 shows positive and negative discrimination in some settings, and prompt interventions (e.g. "discrimination is illegal") reduce it. Dataset: discrim-eval. **[verified]**. **[from memory, unverified]**: the discrimination score is computed on the **logit of P("yes")** with a mixed-effects model, i.e. a continuous log-odds measure very similar to ours. They evaluate one model only, so there is no scale axis. — [arXiv](https://arxiv.org/abs/2312.03689); [Anthropic post](https://www.anthropic.com/news/evaluating-and-mitigating-discrimination-in-language-model-decisions)
- Salinas, Haim & Nyarko, "What's in a Name? Auditing Large Language Models for Race and Gender Bias" (arXiv 2402.14875, working paper, v3 Jan 2025). Advice prompts (e.g. car-price negotiation) across 42 templates. Models include GPT-4, GPT-3.5, PaLM-2, Mistral Large and Llama-3-70B. Names associated with racial minorities and women get worse outcomes, Black women the worst. A **numerical anchor** in the prompt removes the bias, while qualitative details have inconsistent effects. **[verified]** — [arXiv](https://arxiv.org/abs/2402.14875v3)
- The anchoring result is directly relevant. Decisive quantitative evidence dominates and masks the name effect. Study 02 describes the same thing ("confidence masks sensitivity"), but Salinas et al. do not test the scale dependence. **[inference from verified finding]**

### Inferences
- Study 02's adviser letter-name swap (≈0.3 log-odds) is small next to paraphrase. That fits the audit literature, where name effects are reliable but modest in size.

### Gaps
- I found no study that sweeps one model family (e.g. Qwen2.5 0.5B–32B) and reports name-swap log-odds shift vs size. Counterfactual-fairness scale studies may exist, but I did not find them within the search budget.

## Q4. Invariance/metamorphic testing frameworks; structured (graph/algebraic) stimulus generation

### Takeaway
CheckList INV tests and LLM metamorphic-testing tools (METAL, LLMORPH, LGMT) formalise invariance as pass/fail metamorphic relations on outputs, not as continuous log-odds. DyVal (DAG-based) and GSM-Symbolic (templates) are the main structured stimulus generators. I found nothing that uses multiplex or multi-layer graphs to generate social-context perturbations. That is an open niche the thesis on multiplex graphs could fill.

### Cited Findings
- Ribeiro, Wu, Guestrin & Singh, "Beyond Accuracy: Behavioral Testing of NLP Models with CheckList", ACL 2020 (Best Paper; arXiv 2005.04118). Defines MFT, **INV (invariance: label-preserving perturbations such as name/location swaps)** and DIR (directional expectation) tests. Failure is measured as a prediction change. **[from memory, unverified]** — [arXiv](https://arxiv.org/abs/2005.04118)
- Hyun et al., "METAL: Metamorphic Testing Framework for Analyzing Large-Language Model Qualities", ICST 2024 (arXiv 2312.06056). Auto-generates hundreds of metamorphic relations from templates covering robustness, fairness, non-determinism and efficiency. Tested on PaLM, ChatGPT and Llama2. **[verified via search snippet]** — [arXiv](https://arxiv.org/abs/2312.06056)
- Cho, Ruberto & Terragni, LLMORPH (arXiv 2511.02108, 2025). 36 metamorphic relations, GPT-4/Llama3/Hermes 2, 561,267 test executions. About 60% of oracle violations were true positives on manual review. **[verified via search snippet]** — [arXiv](https://arxiv.org/abs/2511.02108v1)
- Others from search snippets (not read in full): LGMT, 2026, metamorphic relations from 20 first-order-logic equivalence types — [arXiv](https://arxiv.org/pdf/2605.23965); "Semantic Invariance in Agentic AI", 2026 — [arXiv](https://arxiv.org/pdf/2603.13173)
- Zhu, Chen, Wang, Gong, Yang & Xie, "DyVal: Dynamic Evaluation of Large Language Models for Reasoning Tasks", ICLR 2024 spotlight (arXiv 2309.17167). Uses **directed acyclic graphs** to generate evaluation samples with controllable complexity (arithmetic, logic, reachability). This is the closest "graph-based stimulus generation" precedent, but it controls reasoning complexity, not irrelevant social context. **[verified]** — [arXiv](https://arxiv.org/abs/2309.17167)
- GSM-Symbolic (above) is a template/algebraic generator with symbolic slots for names and numbers. **[verified]**
- Elazar et al., "Measuring and Improving Consistency in Pretrained Language Models", TACL 2021 (arXiv 2102.01017; ParaRel). Paraphrase-consistency benchmark. **[from memory, unverified]** — [arXiv](https://arxiv.org/abs/2102.01017)

### Inferences
- A multiplex-graph formalism would add a typed, compositional perturbation algebra: layers = relation types (adviser, collaborator, kin…), with edits = edge/label swaps that are provably decision-irrelevant. Paired with a continuous log-odds oracle in place of a pass/fail oracle, this would be new relative to METAL, LLMORPH and DyVal.

### Gaps
- I did not find any paper using multiplex or multilayer graphs to generate LLM test stimuli. Absence of evidence comes from a limited search (about 15 queries).

## Q5. Confidence/margin as the explanation of robustness; flip rate vs probability shift

### Takeaway
**The closest existing work to Study 02 is De Marez, De Bruyne & Daelemans (June 2026)**. On 56 open-weight models (0.3B–32B, including Qwen2.5), they decompose sycophantic flips into *truth margin* (baseline log-prob difference) and *manipulation sensitivity* (logit shift caused by pressure). Instruction tuning's benefit is "essentially all margin", and larger models hold the truth more firmly. This is conceptually the same decomposition as Study 02. It differs in domain (factual sycophancy under social pressure, not decision invariance under irrelevant context), and for instruct models they report sensitivity *also* decreasing somewhat with size, whereas Study 02 finds it flat from 1.5B to 7B. ProSA and Anagnostidis & Bulian give weaker, correlational versions of "robust because confident".

### Cited Findings
- De Marez, De Bruyne & Daelemans, "Decomposing Factual Sycophancy in Language Models: How Size and Instruction Tuning Shape Robustness" (arXiv 2606.06306, June 2026, preprint). **[verified]** — [arXiv](https://arxiv.org/abs/2606.06306); [HTML](https://arxiv.org/html/2606.06306v1)
  - Setup: 56 models from OLMo2, Gemma 2, **Qwen 2.5**, LLaMA 3.2, Qwen 3 and Gemma 3, 0.3B–32B, 13 manipulation types. Score S = log P(correct) − log P(bait) on 2-option MCQA. Truth margin = S₀. Sensitivity = ΔS = S_t − S₀. Flip = S₀>0 ∧ S_t<0, i.e. a flip happens only if the push exceeds the margin.
  - Across sizes, the truth-margin term is +2.88 logits for base models and +7.68 for instruct models. The sensitivity term is median +1.44 for instruct ("single-moded just above zero") and −0.85 for base ("bimodal about zero").
  - "Base models gain margin but become mildly more manipulation-sensitive"; "instruction-tuned models gain margin faster and become less sensitive". For instruct models, flip rate falls with log(size) at every margin quartile ("IT scales through both channels at once"). For base models, flip rate is flat despite margin gains.
  - "Instruction tuning's benefit is more truth margin, not more resistance." The base→instruct margin gain is +10.75 logits, flip rate falls from 23.3% to 16.3%, and normalised sensitivity is not distinguishable from zero.
  - They say no prior work formalises the flip condition as margin vs sensitivity. Related work cited under a "confidence buffer" heading: Anagnostidis & Bulian 2024, Wei et al. 2023, Sharma et al., PARROT, MASK.
- Anagnostidis & Bulian, "How Susceptible are LLMs to Influence in Prompts?" (2024; arXiv 2408.11865, COLM 2024 — **venue and ID from memory, unverified**). Models are more resistant to wrong suggestions on items where baseline accuracy (confidence) is high. **[finding verified via De Marez et al.'s summary]** — [arXiv](https://arxiv.org/abs/2408.11865)
- ProSA (Q1): "higher model confidence correlates with increased prompt robustness", based on binned top-token probability, 3 models, 1 dataset. **[verified]** — [arXiv HTML](https://arxiv.org/html/2410.12405v1)
- Yu, Xie, Ma & Li, "Small Edits, Shifting Decisions: Benchmarking LLM Accuracy and Reliability on French Input Variants" (arXiv 2610.33493, Oct 2026). Six models from two families. "Larger models show smaller accuracy losses under high intensity" but "increases in Brier score and NLL do not consistently decrease with scale". Accuracy robustness improves with scale while probabilistic degradation does not, which is a dissociation parallel to Study 02's. **[verified abstract]**. A search snippet also said the lowest top-2-margin quartile had the highest flip rates, but the abstract page did not confirm that, so it is **unverified**. — [arXiv](https://arxiv.org/abs/2610.33493)
- "Same Answer, Different Representations: Hidden instability in VLMs" (arXiv 2602.06652, 2026). Per search snippet: internal representations shift under perturbations even when answers do not, and larger models often show comparable or higher flip rates. This is a VLM study **[snippet only, unverified]**. — [arXiv](https://arxiv.org/html/2602.06652v1)
- Kadavath et al., "Language Models (Mostly) Know What They Know" (Anthropic, arXiv 2207.05221, 2022). Larger models are well calibrated on multiple-choice with appropriate formats, and calibration improves with size. That supports reading a growing log-odds magnitude as real confidence. **[from memory, unverified]** — [arXiv](https://arxiv.org/abs/2207.05221)

### Inferences
- **Is "flat absolute irrelevant shift + growing relevant signal ⇒ flips vanish" already published?**
  - **Closest match:** De Marez et al. 2026 use the same mathematical decomposition (margin vs shift, in logits, on Qwen2.5-type models over a similar range). They conclude that robustness comes mostly from margin, especially for instruction tuning.
  - **Differences that keep Study 02 novel:**
    - Their perturbation is *relevant-seeming social pressure* (sycophancy), not *irrelevant* context such as paraphrase, relational framing or name swaps.
    - Their task is factual MCQA, not a PASS/HOLD decision.
    - For instruct models they find sensitivity *declining* modestly with size, whereas Study 02 reports flat shifts 1.5B–7B. That is a potential tension; on our side, the cause could be model range, task, or the use of absolute vs signed shift.
    - They do not reduce evidence to test whether masked sensitivity reappears.
  - ProSA states "robustness reflects confidence" only correlationally and with flip-based PSS. The French-variants paper shows accuracy-vs-probability dissociation with scale.
- **Recommendation:** position Study 02 / the planned study as extending the margin-vs-sensitivity decomposition from sycophancy to *irrelevant-context invariance*, and add an *evidence-ablation causal test*. Cite De Marez et al. 2026 prominently. Reviewers will know it.

### Gaps
- I did not find any paper reporting *per-perturbation-type absolute shifts staying flat across scale* for irrelevant context.
- De Marez et al. do not report absolute |ΔS| by size, so a direct numeric comparison with Study 02's flat ≈3.5/1.2/0.3 is not possible from the paper text.

## Q6. Evaluation methodology: log-probability scoring vs generated answers; continuous sensitivity measures

### Takeaway
There is a live debate. First-token or log-prob scores can disagree with instruct models' generated answers, and log-likelihood scoring inflates apparent prompt sensitivity. Continuous log-likelihood measures (POSIX, De Marez's S, Tamkin's logit, Zhao's calibration) remain the standard way to see sub-threshold sensitivity. Studies should report both log-odds and generated-answer agreement.

### Cited Findings
- Wang, Ma, Hu, Plank et al., "'My Answer is C': First-Token Probabilities Do Not Match Text Answers in Instruction-Tuned Language Models", Findings of ACL 2024 (arXiv 2402.14499). Six instruct models (Llama2-Chat 7/13/70B, Mistral-Instruct, Mixtral) on OpinionQA. First-token vs text mismatch exceeds 60% for Llama2-7B-Chat, driven by preambles and refusals. Recommends checking the text output alongside first-token evaluation. (Author list beyond the first author is **from memory**.) **[verified]** — [ACL Anthology](https://aclanthology.org/2024.findings-acl.441); [arXiv](https://arxiv.org/abs/2402.14499)
- Wang et al., "Look at the Text: Instruction-Tuned Language Models are More Robust Multiple Choice Selectors than You Think" (arXiv 2404.08382, 2024). When the two disagree, text answers are more robust to question perturbations than first-token probabilities. **[verified via search snippet]** — [arXiv](https://arxiv.org/abs/2404.08382)
- Lyu, Wu & Aji, "Beyond Probabilities: Unveiling the Misalignment in Evaluating Large Language Models", KnowLLM Workshop @ ACL 2024, pp. 109–131 (arXiv 2402.13887). Probability-based MCQ evaluation "inadequately aligns with generation-based prediction". **[verified]** — [ACL Anthology](https://aclanthology.org/2024.knowllm-1.10)
- Hua et al. 2025 (Q1): log-likelihood scoring is a major source of apparent prompt sensitivity. **[verified]** — [arXiv](https://arxiv.org/abs/2509.01790)
- Zheng, Zhou, Meng, Zhou & Huang, "Large Language Models Are Not Robust Multiple Choice Selectors", ICLR 2024 (arXiv 2309.03882). Selection bias toward option IDs comes from a token-level prior. The PriDe debiasing estimates and removes that prior. This is relevant because PASS/HOLD token priors may differ across prompt variants. **[from memory, unverified]** — [arXiv](https://arxiv.org/abs/2309.03882)
- Continuous-scale precedents: POSIX (response log-likelihood ratio) [arXiv](https://arxiv.org/html/2410.02185v1) **[verified]**; De Marez et al. (log-prob difference, margin/shift decomposition) [arXiv](https://arxiv.org/html/2606.06306v1) **[verified]**; Tamkin et al. (logit-based discrimination score) [arXiv](https://arxiv.org/abs/2312.03689) **[metric unverified]**; Zhao et al. 2021 contextual calibration [arXiv](https://arxiv.org/abs/2102.09690) **[from memory]**.

### Inferences
- For Study 02 / the planned study:
  - Constrain output to a single token (or score the full continuation) and report the agreement rate between log-odds sign and the generated decision, to pre-empt the "My answer is C" critique.
  - Report shifts both in raw logits and normalised by each model's own signal SD (as De Marez do). This distinguishes "flat absolute shift" from "shrinking relative shift" and makes the confidence-masking argument explicit.
  - Sclar et al. and Mizrahi et al. recommend reporting spread over multiple prompt templates.

### Gaps
- I found no consensus guideline on the best continuous sensitivity metric for binary decisions. Candidates are absolute log-odds shift, KL divergence, or POSIX-style normalised log-likelihood ratio. Choosing one remains a methodological call.
