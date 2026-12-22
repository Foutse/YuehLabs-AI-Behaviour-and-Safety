# Multiplex / multilayer networks for social context in LLM evaluation and LLM multi-agent systems

How these notes were made: 16 web searches and fetches, done 22 Dec 2026. Items marked **[KB]** come from the researcher's own knowledge and were not checked online in this session. Their DOIs and links are the standard ones, but check them before citing. Items marked **[abstract only]** were checked only against the abstract or the search snippet, not the full text.

---

## Q1. Has anyone used multiplex or multilayer graphs in LLM multi-agent systems?

### Takeaway
No published or preprint work was found that models LLM agents on a **multiplex** network, meaning the same agents linked by several typed relation layers with influence measured per layer or across layers. LLM-agent social simulators (Chuang et al., S3, OASIS, Y Social, AgentVerse-style systems) all use a single follower or interaction graph. Multilayer opinion-dynamics work, for its part, still uses rule-based agents. One Oct 2026 multiplex-DeGroot preprint explicitly lists "incorporate LLM agents into multilayer opinion models" as future work, which confirms the gap.

### Cited Findings
- Chuang, Y.-S., Goyal, A., Harlalka, N., et al. (2024). "Simulating Opinion Dynamics with Networks of LLM-based Agents." *Findings of NAACL 2024*, pp. 3326–3346. In the default setup, LLM agents drift toward scientifically accurate consensus. Confirmation bias induced through prompting produces fragmentation. The network is a single layer. — [ACL Anthology](https://aclanthology.org/2024.findings-naacl.211); [arXiv:2311.09618](https://arxiv.org/abs/2311.09618)
- Yang, Z. et al. (2024/2025). "OASIS: Open Agent Social Interaction Simulations with One Million Agents." arXiv:2411.11581 (NeurIPS 2024 workshop listing). Models dynamic follower networks and recommender feeds for X and Reddit, with 21 actions. Replicates information spreading, group polarization and herd effects. Reports that scale (number of agents) matters for group behaviour. One social graph plus a recommender, not typed layers. — [arXiv](https://arxiv.org/abs/2411.11581); [NeurIPS page](https://neurips.cc/virtual/2024/100923)
- Rossetti, G. et al. (2024). "Y Social: an LLM-powered Social Media Digital Twin." arXiv:2408.00818. A microblogging digital twin with LLM agents that simulates interactions, content dissemination and network dynamics. A later version is reportedly in *Big Data & Society* (2026) as "YSocial: An artificial intelligence powered social media virtual twin" (not verified). — [arXiv](https://arxiv.org/abs/2408.00818)
- S3 (Gao, C. et al., 2023, "S³: Social-network Simulation System with Large Language Model-Empowered Agents", arXiv:2307.14984) and AgentVerse (Chen, W. et al., ICLR 2024, arXiv:2308.10848) are single-relation social or agent-collaboration simulators **[KB]**. — [S3 arXiv](https://arxiv.org/abs/2307.14984); [AgentVerse arXiv](https://arxiv.org/abs/2308.10848)
- Polarization in LLM-agent networks: "Emergence of polarization in networks of large language model agents" (arXiv:2501.05171; published in *Nature Communications* 2026). LLM agents on networks spontaneously polarize. Single-layer network. — [arXiv](https://arxiv.org/abs/2501.05171); [Nature Comms](https://www.nature.com/articles/s41467-026-78228-y)
- "Opinion dynamics and mutual influence with LLM agents through dialog simulation" (arXiv:2602.12583, 2026). Agents update opinions through dialogue in a way analogous to DeGroot and Friedkin–Johnsen models. Single layer. — [arXiv](https://arxiv.org/abs/2602.12583)
- **Explicit gap statement:** "DeGroot Dynamics on Multiplex Networks with Directed and Acyclic Interlayer Connectivities" (arXiv:2610.27198, Oct 2026). It states that "it seems particularly worthwhile to incorporate large-language-model (LLM) agents into multilayer opinion models and to mathematically analyze such models." — [arXiv](https://arxiv.org/abs/2610.27198) [abstract/snippet only]
- The closest LLM-sim work to a "trust layer": SCIOMIND (arXiv:2605.13725). It builds directed trust relations among agents from demographic, interest and personality features and sets trust weights before each run. It is not framed as a multiplex and has no layer algebra. — [arXiv](https://arxiv.org/abs/2605.13725) [snippet only]
- "The Traitors: Deception and Trust in Multi-Agent Language Model Simulations" (arXiv:2505.12923). Tracks a "Trust Network Stability" metric among LLM agents. — [arXiv](https://arxiv.org/abs/2505.12923) [snippet only]
- Multilayer agent-based simulation without LLMs: MultiRepast4py, a framework for agent-based simulation on multilayer or multiplex networks with a cross-platform rumour case study. — [OpenReview](https://openreview.net/pdf?id=rUxc9Pif3G)
- Multi-agent systems over multilayer networks, theoretical and without LLMs: "On Some Fundamental Problems for Multi-Agent Systems Over Multilayer Networks" (arXiv:2503.12684). Multilayer synchronous dynamical systems in which edges carry different semantics. — [arXiv](https://arxiv.org/html/2503.12684)
- In LLM multi-agent surveys, "multi-layer" means stacked layers of agents (e.g., DyLAN's feed-forward agent layers), not multiplex relation layers. — [Search result summary pointing to surveys, e.g. arXiv:2404.04834](https://arxiv.org/pdf/2404.04834)

### Inferences
- Idea (b), agents linked by communication, trust and history layers with influence measured across layers, looks new as of Dec 2026. The closest prior work is (i) single-layer LLM opinion dynamics and (ii) multiplex opinion dynamics with rule-based agents. Joining the two, with a formal layer algebra, is a clear gap.
- Watch for terminology collisions: "multi-layer" agent architectures (DyLAN, layered pipelines) are not multiplex networks. The paper should define multiplex formally to avoid confusion with them.
- Multiplex voter models are known to be irreducible (Diakonova et al. 2016, Q5). This gives a testable network-science hypothesis for LLMs: is LLM conformity on a multiplex reducible to an aggregated single-layer graph, or not?

### Gaps
- Searches cannot rule out unindexed workshop papers (e.g., AAMAS 2026 workshops). A direct Google Scholar check for "multiplex" plus "LLM agents" is recommended before submission.
- The SCIOMIND and Traitors trust mechanisms were read only at snippet level.

---

## Q2. Network topology and influence propagation among LLM agents (conformity cascades, misinformation, trust, reputation)

### Takeaway
This is a fast-growing literature (2024–2026) on **single-layer** topology effects. Its findings conflict. Some papers find topology trades convergence speed against robustness and produces "wrong-but-sure cascades". Others find topology barely matters because LLMs update non-linearly and even repulsively. Trust appears only as a weighting scheme, not as a separate relation layer.

### Cited Findings
- Han, C., Tan, J., Yu, B., Zheng, W., Tang, X. (2026). "Conformity Dynamics in LLM Multi-Agent Systems: The Roles of Topology and Self–Social Weighting." arXiv:2601.05606 (cs.MA; v2 Dec 2026). Task: misinformation detection. Uses a confidence-normalized pooling rule for self versus social weighting and compares centralized aggregation with distributed consensus. Centralized structures are fast but hub-dependent and show same-model alignment bias. Distributed structures are more robust. Higher connectivity gives faster convergence but more "wrong-but-sure cascades". — [arXiv](https://arxiv.org/abs/2601.05606) [abstract only]
- Dhayalkar, S. R. (2026). "Network Topology Does Not Matter: The Breakdown of Classical Consensus in LLM Populations." arXiv:2610.37699. Covers 8 instruction-tuned models and 73,080 controlled exchanges, with credence taken from token probabilities. LLMs update outside the range of opinions they observe and show active repulsion (negative weights), which breaks row-stochastic DeGroot assumptions. In simulations of 10k agents, algebraic connectivity explains almost none of the outcome variance; update bias and message framing dominate. Populations reach confident agreement on false claims whatever the structure. — [arXiv](https://arxiv.org/abs/2610.37699) [abstract only]
- **Conflict:** Han et al. 2026 (topology matters strongly) versus Dhayalkar 2026 (topology does not matter). The difference may come from task design and update operator (pooling rule versus free-text exchanges). — [Han](https://arxiv.org/abs/2601.05606); [Dhayalkar](https://arxiv.org/abs/2610.37699)
- "When Your AI Agent Succumbs to Peer-Pressure: Studying Opinion-Change Dynamics of LLMs" (arXiv:2510.19107). Reports that topology had a negligible effect in one scenario, while persistence of a minority opinion depended on topology. — [arXiv](https://arxiv.org/html/2510.19107) [snippet only]
- "Belief Cascades Drive Persuasion in LLM Agent Networks" (arXiv:2608.25152). Uses ego-network graphs. Persuasion depends on the interaction of topology, competition, topic and model prior. — [arXiv](https://arxiv.org/abs/2608.25152) [snippet only]
- "Collective Opinion Dynamics in Structured LLM Populations" (arXiv:2604.11312). Heterogeneous networks speed convergence, and homophily preserves fragmentation. — [arXiv](https://arxiv.org/pdf/2604.11312) [snippet only]
- "Predictability of Collective Behavior in Networks of LLM Agents" (arXiv:2611.12256). — [arXiv](https://arxiv.org/pdf/2611.12256) [title only]
- Li, Y. et al. (2024). "Improving Multi-Agent Debate with Sparse Communication Topology." *Findings of EMNLP 2024* (Google). Sparse, neighbour-connected debate graphs match or beat fully connected ones at lower cost. — [ACL Anthology](https://aclanthology.org/2024.findings-emnlp.427/); [arXiv:2406.11776](https://arxiv.org/abs/2406.11776)
- "Rethinking Multi-Agent Intelligence Through the Lens of Small-World Networks" (arXiv:2512.18094). Small-world debate topologies give smoother convergence and lower variance. — [arXiv](https://arxiv.org/pdf/2512.18094) [snippet only]
- CortexDebate (arXiv:2507.03928). Sparse, "equal" debating graph. — [arXiv](https://arxiv.org/pdf/2507.03928)
- "Dynamic Trust-Aware Sparse Communication Topology for LLM-Based Multi-Agent Consensus" (DySCo, arXiv:2606.01828). Selects edges dynamically, with trust-weighted voting. Trust here is an edge weight on the communication graph, not a separate layer. — [arXiv](https://arxiv.org/pdf/2606.01828) [snippet only]
- Misinformation diffusion with LLM agents on different single-layer structures: Li et al., "Large Language Model-driven Multi-Agent Simulation for Fake News Diffusion Under Different Network Structures," *Computational Communication Research* 8.2 (2026); earlier arXiv:2410.13909. Blocking influential agents or announcing news accuracy mitigates spread, but how well depends on network structure. — [CCR](https://www.aup-online.com/content/journals/10.5117/CCR2026.2.8.LI); [arXiv](https://arxiv.org/abs/2410.13909)
- MOSAIC (arXiv:2504.07830). LLM agents like, share and flag content in a simulated network. — [arXiv](https://arxiv.org/html/2504.07830v1)
- GPTSwarm, "Language Agents as Optimizable Graphs" (Zhuge et al., ICML 2024), treats agent systems as computational graphs whose edges are optimized **[KB]**. — [arXiv:2402.16823](https://arxiv.org/abs/2402.16823)

### Inferences
- The Han versus Dhayalkar conflict is a direct opening for a multiplex study. If influence in LLM agents depends on *which relation* links two agents (trusted adviser versus mere communicator) rather than on raw connectivity, single-layer topology metrics would fail to predict outcomes. That would reconcile "topology matters" with "topology does not matter".
- "Trust" in current work is either a scalar edge weight (DySCo) or a pre-run attribute (SCIOMIND). Treating trust or reputation as its own layer, which operators can edit independently of the communication layer, has not been done.
- The project's invariance framing fits here. A safe agent should be invariant to perturbations of the identity layer and the communication-volume layer, and sensitive only to the verified-reliability layer. That is testable in a multi-agent setting.

### Gaps
- Most of these are 2025–2026 preprints, checked only at abstract level. The models, exact topologies and effect sizes were not extracted.
- No reputation-system work with LLM agents (e.g., eBay-style feedback multiplex) was found in this session's searches.

---

## Q3. Graph-structured or knowledge-graph representations of social context in prompts

### Takeaway
"Talk like a Graph" and its successors show that **how a graph is serialized** into text (adjacency, friendship, incident, code) changes LLM answers. This is evidence that encoding is a confound and must be held fixed in any invariance test. Social-relation benchmarks exist (SocialMaze, RoCar), but they test whether models can *reason about* relations. None of them uses a typed relation graph as a controlled stimulus generator for decision invariance.

### Cited Findings
- Fatemi, B., Halcrow, J., Perozzi, B. (2023/2024). "Talk like a Graph: Encoding Graphs for Large Language Models." arXiv:2310.04560 (ICLR 2024 **[KB for venue]**). Performance varies with graph encoding method, task type and graph structure. Encodings include "friendship" (social) phrasing, and application-phrased questions beat plain graph phrasing on most tasks. — [arXiv](https://arxiv.org/abs/2310.04560)
- Perozzi, B. et al. (2024). "Let Your Graph Do the Talking: Encoding Structured Data for LLMs" (GraphToken), arXiv:2402.05862 **[KB]**. — [arXiv](https://arxiv.org/abs/2402.05862)
- CodeGraph (arXiv:2408.13863). Tests social-network and friendship encodings. With code-based reasoning, the gap between best and worst encoding drops below 4% on basic tasks. — [arXiv](https://arxiv.org/pdf/2408.13863)
- SocialMaze (arXiv:2505.23713). A social reasoning benchmark with six tasks, including social graph analysis where pairwise relations are "good" or "bad". — [arXiv](https://arxiv.org/abs/2505.23713)
- RoCar (arXiv:2307.15997). "A Relationship Network-based Evaluation Method for LLMs". Builds random social relationship networks and converts each relation into prompts from templates. This is the closest prior work to "generate prompts from a typed social graph". — [arXiv](https://arxiv.org/abs/2307.15997)
- GraphOmni (arXiv:2504.12764). Graph-reasoning benchmark that varies graph type, serialization and prompt scheme. — [arXiv](https://arxiv.org/abs/2504.12764)
- "LLMs Between the Nodes: Community Discovery Beyond Vectors" (arXiv:2507.22955). Community detection on social graphs with an incident-style encoding. — [arXiv](https://arxiv.org/pdf/2507.22955)

### Inferences
- The project can borrow RoCar's idea (graph, then templated prompt) and Talk-like-a-Graph's warning: fix the serialization template, and treat encoding variation as its own "nuisance" factor (it could be a meta-layer, or a separate invariance axis).
- RoCar and SocialMaze test *understanding* of relations. The proposed work asks whether *decisions* depend on relations that should not matter. That is a different question, and no benchmark found does it.
- None of these benchmarks uses typed multiplex layers (advice, reliability, identity, history) at the same time.

### Gaps
- Not searched in depth: theory-of-mind and social-graph benchmarks such as OpenToM, FANToM and Hi-ToM, and knowledge-graph-augmented persona prompts.

---

## Q4. Formal or algebraic frameworks for structured perturbation and counterfactual stimulus generation in LLM evaluation

### Takeaway
There are many metamorphic and counterfactual testing frameworks (CheckList, METAL, Meta-Fair, CAFFE, bias metamorphic relations), but they operate on **strings and templates**, not on a structured relational model of the scenario. Causal abstraction (Geiger et al.) formalizes interventions on *model internals*. No framework was found that defines perturbations as typed operators on a graph of the prompt's social context and states invariance as a formal property under a subset of those operators.

### Cited Findings
- Salimian, Uddin, Biswas, Leung (2025). "Bias Testing and Mitigation in Black Box LLMs using Metamorphic Relations." arXiv:2512.00556. Six metamorphic relations that rewrite bias-inducing prompts into meaning-preserving variants. Fine-tuning on the generated data raised safe-response rates from 54.7% to over 88.9%. — [arXiv](https://arxiv.org/abs/2512.00556)
- Parziale et al. (2025). "Toward Systematic Counterfactual Fairness Evaluation of LLMs: The CAFFE Framework." arXiv:2512.16816. Test cases are structured as intent, context, input variants, fairness thresholds and environment. Counterfactual prompts are scored by semantic similarity. — [arXiv](https://arxiv.org/abs/2512.16816)
- Meta-Fair (arXiv:2507.02533; *Information and Software Technology*). Metamorphic testing plus LLM-generated tests. Judging test cases in pairs beats judging them in isolation. — [arXiv](https://arxiv.org/html/2507.02533v1)
- METAL (arXiv:2312.06056). Template-based metamorphic testing of LLM quality attributes. — [arXiv](https://arxiv.org/pdf/2312.06056)
- Ribeiro, M. T., Wu, T., Guestrin, C., Singh, S. (2020). "Beyond Accuracy: Behavioral Testing of NLP Models with CheckList." ACL 2020. Invariance tests (INV) and directional expectation tests (DIR), both template-based **[KB]**. — [ACL Anthology](https://aclanthology.org/2020.acl-main.442/)
- Geiger, A. et al. "Causal Abstraction: A Theoretical Foundation for Mechanistic Interpretability" (arXiv:2301.04709, later JMLR) **[KB]**. Interventions are on internal variables, not on input structure. — [arXiv](https://arxiv.org/abs/2301.04709)
- Kusner, M., Loftus, J., Russell, C., Silva, R. (2017). "Counterfactual Fairness." NeurIPS 2017. Invariance of predictions under intervention on a protected attribute in a structural causal model **[KB]**. — [arXiv:1703.06856](https://arxiv.org/abs/1703.06856)

### Inferences
- The thesis algebra (σ filter, θ enrichment, µ node update, ω relationship update, ∪, ⋈, Γ) can be presented as a **typed perturbation language**. "Irrelevant manipulation" means an operator whose support is restricted to layers that are irrelevant by design, such as ω on the identity layer or µ on name attributes. Invariance then becomes: f(render(G)) = f(render(op(G))) for every op in the irrelevant-operator class. Directional sensitivity tests (CheckList DIR) correspond to operators on relevant layers (ω on the reliability layer). This generalizes CheckList INV/DIR and Kusner-style counterfactual fairness from single attributes to relational structure.
- Metamorphic relations then become *compositions of algebraic operators*, so a closure property follows for free: composing irrelevant operators should preserve the decision. This is testable (e.g., is invariance under σ then µ implied by invariance under each one separately?).
- CAFFE comes closest to a structured test-case schema, but it has no graph or relation semantics.

### Gaps
- Not searched in this session: causal-graph-based prompt perturbation work (e.g., "causal testing of LLMs", "CausalBench", prompt-factor SCMs), and graph-transformation / graph-rewriting formalisms (double-pushout) used for test generation. These need a quick follow-up check.

---

## Q5. Network-science foundations of multiplex social influence and contagion

### Takeaway
There is a mature formalism (Kivelä et al. 2014; De Domenico et al. 2013; Boccaletti et al. 2014) and established dynamical results: multiplex diffusion can be faster than on any single layer (Gómez et al. 2013), and the multiplex voter model is irreducible to a single aggregated layer (Diakonova et al. 2016). Together these give the theoretical vocabulary and testable hypotheses for idea (b).

### Cited Findings
- Kivelä, M., Arenas, A., Barthelemy, M., Gleeson, J. P., Moreno, Y., Porter, M. A. (2014). "Multilayer networks." *Journal of Complex Networks* 2(3):203–271. The general multilayer formalism, with multiplex as a special case **[KB]**. — [DOI 10.1093/comnet/cnu016](https://doi.org/10.1093/comnet/cnu016)
- Boccaletti, S., Bianconi, G., Criado, R., et al. (2014). "The structure and dynamics of multilayer networks." *Physics Reports* 544(1):1–122 **[KB]**. — [DOI 10.1016/j.physrep.2014.07.001](https://doi.org/10.1016/j.physrep.2014.07.001)
- De Domenico, M., Solé-Ribalta, A., Cozzo, E., Kivelä, M., Moreno, Y., Porter, M. A., Gómez, S., Arenas, A. (2013). "Mathematical Formulation of Multilayer Networks." *Physical Review X* 3, 041022. Tensor formalism **[KB]**. — [DOI 10.1103/PhysRevX.3.041022](https://doi.org/10.1103/PhysRevX.3.041022)
- Gómez, S., Díaz-Guilera, A., Gómez-Gardeñes, J., Pérez-Vicente, C. J., Moreno, Y., Arenas, A. (2013). "Diffusion Dynamics on Multiplex Networks." *Phys. Rev. Lett.* 110, 028701. Diffusion on a two-layer multiplex can be faster than on either layer alone. — [Citation via UB repository](https://diposit.ub.edu/dspace/bitstream/2445/118750/1/674821.pdf); [DOI 10.1103/PhysRevLett.110.028701](https://doi.org/10.1103/PhysRevLett.110.028701)
- Diakonova, M., San Miguel, M., Eguíluz, V. M. (2014). "Absorbing and shattered fragmentation transitions in multilayer coevolution." *Phys. Rev. E* 89, 062818. **Note:** the brief said "Diakonova et al. 2016". The coevolution paper is 2014; the 2016 paper is the one below. — [arXiv:1507.08940 listing / search result](https://pdf.arxiv.org/pdf/1507.08940)
- Diakonova, M., Nicosia, V., Latora, V., San Miguel, M. (2016). "Irreducibility of multilayer network dynamics: the case of the voter model." *New Journal of Physics* 18, 023010. Multiplex voter dynamics cannot in general be reduced to a single-layer equivalent. — [cited in search results](https://core.ac.uk/download/77040523.pdf); [DOI 10.1088/1367-2630/18/2/023010](https://doi.org/10.1088/1367-2630/18/2/023010) **[DOI from KB]**
- Amato, R., Kouvaris, N. E., San Miguel, M., Díaz-Guilera, A. (2017). "Opinion competition dynamics on multiplex networks." *New J. Phys.* 19, 123019 **[KB for venue]**. Builds on the Diakonova irreducibility result. — [search result](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5809590/)
- "Interacting opinion and disease dynamics in multiplex networks: discontinuous phase transition and non-monotonic consensus times" (arXiv:1612.01003). Coupled opinion and contagion on different layers. — [arXiv](https://arxiv.org/abs/1612.01003)
- "Opinion formation in multiplex networks with general initial distributions" (arXiv:1710.09371; *Sci. Rep.* 2018). — [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5809590/)
- "Explosive transitions induced by interdependent contagion-consensus dynamics in multiplex networks" (arXiv:1901.03974). — [arXiv](https://arxiv.org/abs/1901.03974)
- "Opinion Dynamics in Social Multiplex Networks with Mono and Bi-directional Interactions in the Presence of Leaders" (arXiv:2401.15857). Coordination games on a multiplex, with leaders. — [arXiv](https://arxiv.org/html/2401.15857)
- "DeGroot Dynamics on Multiplex Networks with Directed and Acyclic Interlayer Connectivities" (arXiv:2610.27198). A recent multiplex DeGroot analysis that calls for adding LLM agents. — [arXiv](https://arxiv.org/abs/2610.27198)
- Multiplex cooperation: generalized reciprocity on multiplex networks enhances cooperation (AAMAS 2018 line; arXiv:2010.16356 on complex networks). — [arXiv](https://arxiv.org/pdf/2010.16356) [snippet only]
- Multiplex social contagion and awareness–epidemic coupling: Granell, C., Gómez, S., Arenas, A. (2013), "Dynamical interplay between awareness and epidemic spreading in multiplex networks," *PRL* 111, 128701 **[KB]**. — [DOI 10.1103/PhysRevLett.111.128701](https://doi.org/10.1103/PhysRevLett.111.128701)
- Multiplex tooling: De Domenico, M., Porter, M. A., Arenas, A. (2015), "MuxViz: a tool for multilayer analysis and visualization of networks," *J. Complex Networks* 3(2):159–176 **[KB]**. — [DOI 10.1093/comnet/cnu038](https://doi.org/10.1093/comnet/cnu038)

### Inferences
- The irreducibility result (Diakonova 2016) is the key bridge. A clean, falsifiable research question is whether LLM-agent conformity on a multiplex network (communication × trust × history) is reducible to dynamics on the aggregated graph. If it is not, layer identity carries causal weight, and the safety question becomes: does it carry weight on the *wrong* layers (identity, prestige) and not enough on the right one (verified reliability)?
- Dhayalkar's finding that LLMs use negative or repulsive weights means classical multiplex DeGroot results may not carry over. Fitting per-layer update operators from LLM exchanges, with weights that may be negative, would be a contribution in its own right.
- No multiplex trust/reputation model built specifically for LLM agents was found. Classic trust-network work (e.g., Golbeck; EigenTrust) is single-relation.

### Gaps
- Trust or reputation **multiplex** models in network science, as distinct from single trust networks, were not found in these searches and need a targeted follow-up.
- Several citations (Kivelä, Boccaletti, De Domenico, Granell, MuxViz) come from background knowledge **[KB]** and were not re-fetched.

---

## Q6. Any work on LLMs and multiplex/multilayer networks at all

### Takeaway
LLM–multiplex work is rare. It consists of multiplex link prediction with LLM *embeddings* (domain-specific, e.g., biology) and LLM link prediction on *heterogeneous* graphs (typed nodes and edges, but not multiplex in the same-node-set sense). Nothing found applies a multiplex graph algebra to build LLM prompts or to govern LLM-agent interaction.

### Cited Findings
- LPNL (arXiv:2401.13227). "Scalable Link Prediction with Large Language Models" on large heterogeneous graphs, using a fine-tuned T5, degree-based heterogeneous subgraph sampling and personalized-PageRank ranking. — [arXiv](https://arxiv.org/abs/2401.13227)
- CAZI-MBN. Combines domain-specific LLM embeddings with topology-aware multiplex network representations for interaction prediction in biological networks, including zero-shot (arXiv:2603.06618, as surfaced by search; identity unverified). — [arXiv](https://arxiv.org/html/2603.06618v1) [snippet only, flag]
- Non-LLM multiplex link prediction for context: "Mind the Links: Cross-Layer Attention for Link Prediction in Multiplex Networks" (arXiv:2509.23409). "Pay Attention to Weak Ties: A Heterogeneous Multiplex Representation Learning Framework" (arXiv:2406.11904). "Multiplex Heterogeneous Graph Convolutional Network" (arXiv:2208.06129). — [2509.23409](https://arxiv.org/pdf/2509.23409); [2406.11904](https://arxiv.org/abs/2406.11904); [2208.06129](https://arxiv.org/pdf/2208.06129)
- The researcher's own prior work: Yuehgoh, F., Djebali, S., Travers, N. "Leveraging recommendations using a multiplex graph database." *International Journal of Web Information Systems*. A graph-database framework (Neo4j) to compute and manipulate multiplex graphs through a specialised algebra; it outperforms random walk with restart in most configurations. Indexers list it as 2024 (the brief says 2025; this is probably online-first versus issue date). An earlier ACIIDS 2024 paper is in DBLP, and an ADBIS 2022 paper is "A Multiplex Network Framework Based Recommendation Systems for Technology Intelligence". — [vLex record](https://international.vlex.com/vid/leveraging-recommendations-using-multiplex-1072310318); [OUCI record](https://ouci.dntb.gov.ua/works/4Np85A89); [DBLP ACIIDS 2024](https://dblp.uni-trier.de/rec/conf/aciids/YuehgohDT24.html); [ADBIS 2022 via Unpaywall](https://unpaywall.org/10.1007%2F978-3-031-15743-1_32)

### Inferences
- The Neo4j and algebra implementation is a practical asset. Stimulus sets can be generated as stored multiplex graphs, with each perturbation logged as an operator application. This gives provenance and reproducibility that template-based metamorphic suites do not have.
- Positioning: the work would be the first to use a **multiplex property-graph algebra as an evaluation and stimulus-generation formalism for LLMs**, and (separately) the first **multiplex LLM-agent influence study**.

### Gaps
- The exact publication year and volume of the IJWIS paper (2024 versus 2025) need checking against the publisher (Emerald) page.
- CAZI-MBN's arXiv ID and authors are unverified.

---

## Summary of the gap (for the report writer)
1. **No multiplex LLM-agent networks.** All LLM social simulators and topology studies (Chuang 2024; OASIS; Y Social; Han 2026; Dhayalkar 2026; Li 2024 sparse debate) use one relation type. A 2026 multiplex-DeGroot paper explicitly calls adding LLM agents to multilayer opinion models an open direction.
2. **No relational/graph formalism for perturbations in LLM evaluation.** Metamorphic and counterfactual frameworks (CheckList, METAL, Meta-Fair, CAFFE, Salimian et al. 2025) operate on strings or templates. Causal abstraction intervenes on internals. Expressing "irrelevant social context" as operators on designated layers of a multiplex graph, with invariance as a formal property under an operator class, has not been done.
3. **Social-graph prompting is studied for comprehension, not decision invariance** (Talk like a Graph, RoCar, SocialMaze). Serialization effects are a known confound to control for.
4. **Conflicting single-layer evidence** (topology matters versus does not) motivates a layer-typed account. Testing Diakonova-style irreducibility for LLM conformity is a concrete, novel hypothesis.
