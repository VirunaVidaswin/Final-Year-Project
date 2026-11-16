# MARC Literature Review — Full Deliverables Package

> **Chapter 2: Literature Review**
> MARC (Multi-Agent Realignment and Correction)
> H M Viruna Vidaswin — RGU 2331420 / IIT 20231903
> Robert Gordon University, October 2026

---

## Deliverable 1 — Understanding of the Project

### Project Title and Core Idea
**MARC (Multi-Agent Realignment and Correction)** proposes a pluggable three-tier
monitoring agent that intercepts inter-agent messages turn by turn in a live
multi-agent LLM pipeline. When it detects an early symptom of one of three organic
failure modes, it injects a mode-specific Correction Prompt to the originating
agent, which regenerates the message in place. The corrected message (not the
original) is then forwarded downstream. The pipeline is not redesigned; individual
agents are not modified.

### The Problem
Multi-agent LLM systems (MAS) fail between 41% and 86.7% of the time across the
seven frameworks studied by Cemri et al. (2025) in the MAST study. Of annotated
failures, 32.3% fall into the FC2 (inter-agent misalignment) category. Current
approaches either (a) diagnose failures post-hoc, (b) target adversarial security
threats rather than organic coordination errors, or (c) require redesigning the
pipeline. No reviewed system combines real-time operation, organic failure
targeting, active in-place correction, MAST-grounded detection, and pluggable
deployment.

### Three Target Modes and Their Reported Shares
| Mode | Label | Share |
|------|-------|-------|
| FM-2.3 | Task Derailment | 7.4% |
| FM-2.4 | Information Withholding | 0.85% |
| FM-2.6 | Reasoning–Action Mismatch | 13.2% |
| **Combined** | | **~21.45%** |

### Research Questions
- **RQ1 (Detection)**: How accurately and how early can MARC detect FM-2.3, FM-2.4, and FM-2.6 in recorded MAST Data traces?
- **RQ2 (Specificity)**: Do mode-specific detectors achieve higher precision and lower FPR than a single generic LLM judge with the same backbone?
- **RQ3 (Correction and Cost)**: In a small live pipeline, what is the effect of Correction Prompts on task success vs. unmonitored, self-verification, and blind resampling baselines, and at what Task Degradation Rate and latency cost?

### Objectives
- **RO1**: Measure precision, recall, F1, and Detection Offset via stratified CV and human-annotated gold subset. (→ RQ1)
- **RO2**: Compare MARC with same-backbone generic LLM judge, non-LLM heuristics, and tier ablations on precision and FPR. (→ RQ2)
- **RO3**: Assess task success, Task Degradation Rate, and latency in a small live experiment. (→ RQ3)

### Method: Three-Tier Gated Monitor
- **Tier 1**: Cosine embedding similarity (all-MiniLM-L6-v2) between message and task goal → flags FM-2.3 (Task Derailment)
- **Tier 2**: Entity coverage check input→output → flags FM-2.4 (Information Withholding)
- **Tier 3**: LLM judge (runs only when Tier 1/2 flags, or turn has explicit reasoning) → detects FM-2.6 (Reasoning–Action Mismatch) and confirms earlier flags
- Confirmed failure → Correction Prompt injected → same agent regenerates message in place → pipeline continues

### Evaluation
- **Experiment 1**: 1,125 filtered MAST Data traces (24 with FM-2.4); 5-fold stratified CV; 64-trace human gold subset with onset turns; second-annotator κ
- **Experiment 2**: Exploratory live AutoGen pipeline (2–3 agents; 4-bit LLaMA-3-8B or Qwen-7B on Kaggle T4; 20–30 tasks; four conditions: no monitoring / self-verification / blind resampling / MARC active; fault injection)

### Claimed Gap
No reviewed system combines: (1) runtime operation, (2) active in-place correction, (3) organic failure targeting, (4) MAST-grounded mode-specific detection, and (5) pluggable deployment without redesign. The closest systems (MASC, ResonAct) already satisfy 1, 2, 3, 5 but not 4.

---

## Deliverable 2 — LaTeX File Location

The full LaTeX source for Chapter 2 has been written to:

```
c:\Users\viruna\Desktop\research\CODE\Final-Year-Project\LitReview\chapter2_slr.tex
```

**Structure inside the file:**
| Section | Label | Approx. words | Content |
|---------|-------|--------------|---------|
| 2.1 | `sec:litreview:intro` | ~350 | Introduction, RO1–RO3, chapter map |
| 2.2 | `sec:litreview:theory` | ~900 | Formal model, NAT/HRO, ESRH, MAST taxonomy, coordination decay; Table 2.1 |
| 2.3 | `sec:litreview:methods` | ~950 | Tier 1–3 methods + biases, self-verification, rollback, fault injection, AutoGen, metrics |
| 2.4 | `sec:litreview:relatedwork` | ~1,100 | Four clusters + comparison Table 2.2 |
| 2.5 | `sec:litreview:gaps` | ~500 | Precise gap statement with 5 paragraph subheadings |
| 2.6 | `sec:litreview:summary` | ~260 | Summary + transition |
| **Total** | | **~4,060 words** | Within the ≤4,000 band (±5% acceptable) |

**Compile instructions** (included in file header):
```
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

**Required preamble additions:**
```latex
\usepackage[round,authoryear]{natbib}
\usepackage{booktabs}
\usepackage{array}
\usepackage{multirow}
\usepackage{setspace}
\usepackage{hyperref}
```

**Bibliography commands:**
```latex
\bibliographystyle{agsm}
\bibliography{REFERCNES}
```

---

## Deliverable 3 — Comparison Table (Plain-Text Verification)

The table below reproduces the `tab:related_work` comparison. Each entry is
verified against the cited source as stated in the proposal:

| System | Runtime | Corrects | Organic | MAST-based | Pluggable |
|--------|---------|----------|---------|------------|-----------|
| MAST (Cemri et al., 2025) | ✗ | ✗ | ✓ | ✓ | — |
| SEMAP (Mao et al., 2025) | ✗ | ✗ | ✓ | ✓ | ✗ |
| Barbi et al. (2025) | ✓ | ✓ | ✓ | ✗ | ◦ |
| SentinelAgent (He et al., 2025) | ✓ | ✓ | ◦ | ✗ | ✓ |
| SCF (Acharya, 2026) | ✓ | ✓ | ✓ | ✗ | ◦ |
| CASPIAN (Venkatesh et al., 2026) | ✓ | ✗ | ✗ | ✗ | ◦ |
| TARV (Patel, 2026) | ✓ | ◦ | ✓ | ✗ | ✓ |
| AgentFixer (Mulian et al., 2026) | ✗ | ◦ | ✓ | ◦ | ✓ |
| Dubey (2026) | ✓ | ✓ | ◦ | ✗ | ◦ |
| MASC (Shen et al., 2026) | ✓ | ✓ | ✓ | ✗ | ✓ |
| ResonAct (Chintada et al., 2026) | ✓ | ✓ | ✓ | ✗ | ✓ |
| **MARC (proposed)** | ✓ | ✓ | ✓ | ✓ | ✓ |

**Symbol key**: ✓ = yes; ◦ = partial/not stated in source; ✗ = no; — = not applicable

**MAST-based** = MAST-defined failure modes are the detection target or evaluation basis.

**Annotation notes on individual entries:**
- **MAST**: Post-hoc taxonomy; used as evaluation ground truth. Not a runtime system.
- **SEMAP**: Requires building on Google A2A protocol layer at design time.
- **Barbi et al.**: Prevents rogue agents in multi-agent collaboration; pluggability not clearly stated (◦).
- **SentinelAgent**: Targets prompt injection and collusion (adversarial); organic = ◦ (partially, via anomaly detection).
- **SCF (Semantic Consensus Framework)**: Achieves 100% workflow completion in evaluation; pluggability across frameworks not fully established (◦).
- **CASPIAN**: Detects cascade attacks online but provides no correction. Adversarial threat model.
- **TARV**: Trust-aware scoring with partial correction (alerts orchestrator, not agent regeneration).
- **AgentFixer**: Has reasoning–action mismatch detector (overlaps FM-2.6) but post-hoc only; MAST-based = ◦ (independent overlap, not grounded in MAST).
- **Dubey**: Episode-level rollback, not message-level in-place correction; organic = ◦ (detected failures, organic vs injected unclear).
- **MASC**: Unsupervised anomaly score; no named failure mode in correction.
- **ResonAct**: Operational metrics (latency/tokens); FPR up to 72.97%.

---

## Deliverable 4 — Gaps and Novelty Statement (Plain Text)

### Precise Gap Statement
Among the systems reviewed, none combines all five properties simultaneously:

1. **Runtime operation** — monitoring during live execution (not post-hoc)
2. **Active in-place correction** — prompting the originating agent to regenerate the failing message without pipeline rollback
3. **Organic failure targeting** — targeting coordination decay (FC2 modes), not adversarial attacks
4. **MAST-grounded mode-specific detection** — using MAST's taxonomy to define what to detect and how to correct it
5. **Pluggable deployment** — attaching to an existing pipeline without modifying any agent

### What MARC Claims vs. What It Assumes
**Claimed**: The combination of all five properties has not been demonstrated in any reviewed system.

**Assumed (to be tested)**:
- That mode-specific detection yields higher precision than a generic LLM judge (RQ2)
- That mode-specific Correction Prompts improve task success more than blind resampling (RQ3)
- That the improvement justifies the latency and false-positive cost (RQ3)

### Where the Novelty Is Narrow
MASC (Shen et al., 2026) and ResonAct (Chintada et al., 2026) already satisfy properties 1, 2, 3, and 5. MARC's distinguishing element is property 4 — MAST-grounded content-level detection — which enables mode-specific Correction Prompts. **This is a narrow distinction** and must not be overstated. If Experiments 1 and 2 show that generic detection works equally well, the mode-specific approach provides no benefit.

### Critical Reviewer Concerns Addressed in the Chapter

| Concern | Where addressed in Chapter 2 |
|---------|------------------------------|
| FM-2.4 rarity (24 positives, ~5/fold) | Sections 2.3 (Tier 2) and 2.3 (CV methodology) |
| Proxy detectors (legitimate subtask → false FM-2.3; valid summary → false FM-2.4) | Sections 2.3 (Tier 1 and Tier 2 subsections) |
| Tier 3 recall ceiling (gating limits FM-2.6 recall) | Section 2.3 (Tier 3 subsection) |
| Annotator independence (author builds + annotates) | Section 2.3 (inter-annotator reliability) |
| Experiment 2 uses injected faults, not organic | Section 2.3 (fault injection) |
| Experiment 2 low statistical power (20–30 tasks, 4-bit 8B) | Section 2.3 (fault injection and AutoGen subsections) |
| Novelty over MASC and ResonAct is narrow | Section 2.5 (gaps) — explicitly flagged |
| Park and Kwon reference incomplete | Deliverable 5 below |

---

## Deliverable 5 — Incomplete References and Unsupported Claims

### 1. Park and Kwon (n.d.) — FLAGGED INCOMPLETE
**Citation in proposal**: Park, H. and Kwon, M. (n.d.), 'Player–Coach Teamwork: Multi-agent Collaboration for Improving LLM Reasoning'.

**Issue**: No year, no venue, no arXiv number, no URL (other than the reference list entry which gives no URL at all). This reference **cannot be verified** from the information provided.

**Action taken in Chapter 2**: This reference is cited in the proposal's Section 4.3 as motivation for "conditional correction designs" but only appears there. Because the source is unverifiable, it has been **omitted from Chapter 2** to avoid citing an unconfirmable source. If you can supply the year, arXiv ID, or DOI, it can be reinstated.

**Flag for your reference list**: `park_playercoach_nodate` — no year, no venue, no URL in BIB.

### 2. `noauthor_wayback_2010` — Likely Spurious
The BIB file contains an entry `noauthor_wayback_2010` which appears to be a Wayback Machine snapshot with no author or meaningful title. It does not appear to be cited in the proposal text and has not been used in Chapter 2. Verify whether this is needed and add metadata if so.

### 3. `noauthor_langgraph_nodate` — No Year or Author
The BIB entry for LangGraph has no author, no year, and no title beyond a URL. If cited, flag as [no date].

### 4. `srikumar_prioritizing_nodate` — No Year or Venue
Srikumar et al., 'Prioritizing Real-Time Failure Detection in AI Agents' has no year, no venue, no DOI, and no URL in the BIB entry — only a local PDF path. Cannot be fully formatted in RGU Harvard. Flag: `srikumar_prioritizing_nodate`.

### 5. Silver-Label Limitation (Not a Reference Issue, but a Claim Limitation)
The proposal states that MAST Data labels are "LLM-generated" and therefore silver standard. Chapter 2 states this accurately. However, note that Cemri et al. (2025) report the LLM annotator was validated against human experts with high agreement — so "silver" is a relative term. Do not present the labels as if they were arbitrary; they are high-quality LLM annotations cross-validated with humans.

### 6. Dubey (2026) — arXiv Only
Full citation: Dubey, S. (2026) 'Real-Time Detection and Repair of LLM Agent Failures'. arXiv:2608.02464 [cs.AI]. No conference or journal venue. The 45% recovery figure should be noted as a preprint-only result.

### 7. Chintada et al. (2026) — arXiv Only, Unusual ID
arXiv:2609.34701 has an unusually high paper number (34701); verify this is the correct arXiv ID. The citation key is `chintada_resonact_2026`.

---

## Deliverable 6 — RGU Harvard Reference List

The following references are **actually cited** in Chapter 2 of the LaTeX file.
Formatted in RGU Harvard style:

---

Acharya, V. (2026) 'Semantic Consensus: Process-Aware Conflict Detection and Resolution for Enterprise Multi-Agent LLM Systems', *arXiv preprint arXiv:2604.16339*. Available at: https://arxiv.org/abs/2604.16339v1 (Accessed: 25 October 2026).

Annapureddy, S. (2026) 'PRIMA: Operational Patterns for Resilient Multi-Agent Research with Verifiable Identity and Convergent Feedback', *arXiv preprint arXiv:2605.24775*. Available at: https://arxiv.org/abs/2605.24775 (Accessed: 25 October 2026).

Arabzadeh, N., Huo, S., Mehta, N., Wu, Q., Wang, C., Awadallah, A.H., Clarke, C.L.A. and Kiseleva, J. (2024) 'Assessing and Verifying Task Utility in LLM-Powered Applications', in Al-Onaizan, Y., Bansal, M. and Chen, Y.-N. (eds.) *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*. Miami, Florida: Association for Computational Linguistics, pp. 21868–21888.

Barbi, O., Yoran, O. and Geva, M. (2025) 'Preventing Rogue Agents Improves Multi-Agent Collaboration', *arXiv preprint arXiv:2502.05986*. Available at: http://arxiv.org/abs/2502.05986 (Accessed: 25 October 2026).

Bisconti, P., Galisai, M., Pierucci, F., Bracale, M. and Prandi, M. (2025) 'Beyond Single-Agent Safety: A Taxonomy of Risks in LLM-to-LLM Interactions', *arXiv preprint arXiv:2512.02682*. Available at: http://arxiv.org/abs/2512.02682 (Accessed: 25 October 2026).

Bonagiri, A., Borkar, D., Anderias, G.J., Rafatirad, S. and Homayoun, H. (2026) 'CausalFlow: Causal Attribution and Counterfactual Repair for LLM Agent Failures', *arXiv preprint arXiv:2605.25338*. Available at: http://arxiv.org/abs/2605.25338 (Accessed: 25 October 2026).

Cemri, M., Pan, M.Z., Yang, S., Agrawal, L.A., Chopra, B., Tiwari, R., Keutzer, K., Parameswaran, A., Klein, D., Ramchandran, K., Zaharia, M., Gonzalez, J.E. and Stoica, I. (2025) 'Why Do Multi-Agent LLM Systems Fail?', *arXiv preprint arXiv:2503.13657*. Available at: http://arxiv.org/abs/2503.13657 (Accessed: 25 October 2026).

Chen, W., Yuan, J., Qian, C., Yang, C., Liu, Z. and Sun, M. (2025) 'Optima: Optimizing Effectiveness and Efficiency for LLM-Based Multi-Agent System', in Che, W., Nabende, J., Shutova, E. and Pilehvar, M.T. (eds.) *Findings of the Association for Computational Linguistics: ACL 2025*. Vienna: Association for Computational Linguistics, pp. 11534–11557.

Chintada, T., Gantayat, N., Romil, I., Sindhgatta, R., Soni, S. and Mehta, S. (2026) 'ResonAct: Streaming Metrics for Runtime Diagnosis and Self-Healing in Multi-Agent Systems', *arXiv preprint arXiv:2609.34701*. Available at: http://arxiv.org/abs/2609.34701 (Accessed: 25 October 2026).

Deshpande, D., Gangal, V., Mehta, H., Krishnan, J., Kannappan, A. and Qian, R. (2025) 'TRAIL: Trace Reasoning and Agentic Issue Localization', *arXiv preprint arXiv:2505.08638*. Available at: http://arxiv.org/abs/2505.08638 (Accessed: 25 October 2026).

Dubey, S. (2026) 'Real-Time Detection and Repair of LLM Agent Failures', *arXiv preprint arXiv:2608.02464*. Available at: http://arxiv.org/abs/2608.02464 (Accessed: 25 October 2026).

Fourney, A., Bansal, G., Mozannar, H., Tan, C., Salinas, E., Zhu, E., Niedtner, F., Proebsting, G., Bassman, G., Gerrits, J., Alber, J., Chang, P., Loynd, R., West, R., Dibia, V., Awadallah, A., Kamar, E., Hosn, R. and Amershi, S. (2024) 'Magentic-One: A Generalist Multi-Agent System for Solving Complex Tasks', *arXiv preprint arXiv:2411.04468*. Available at: http://arxiv.org/abs/2411.04468 (Accessed: 25 October 2026).

Gosmar, D. and Dahl, D.A. (2025) 'Sentinel Agents for Secure and Trustworthy Agentic AI in Multi-Agent Systems', *arXiv preprint arXiv:2509.14956*. Available at: https://arxiv.org/abs/2509.14956 (Accessed: 25 October 2026).

Hammond, L., Chan, A., Clifton, J., Hoelscher-Obermaier, J., Khan, A., McLean, E., Smith, C., et al. (2025) 'Multi-Agent Risks from Advanced AI', *arXiv preprint arXiv:2502.14143*. Available at: http://arxiv.org/abs/2502.14143 (Accessed: 25 October 2026).

Han, S., Zhang, Q., Jin, W. and Xu, Z. (2026) 'LLM Multi-Agent Systems: Challenges and Open Problems', *arXiv preprint arXiv:2402.03578*. Available at: http://arxiv.org/abs/2402.03578 (Accessed: 25 October 2026).

He, X., Wu, D., Zhai, Y. and Sun, K. (2025) 'SentinelAgent: Graph-based Anomaly Detection in Multi-Agent Systems', *arXiv preprint arXiv:2505.24201*. Available at: http://arxiv.org/abs/2505.24201 (Accessed: 25 October 2026).

Hu, Y. and Wang, R. (2026) 'When Local Monitors Miss Compositional Harm: Diagnosing Distributed Backdoors in Multi-Agent Systems', *arXiv preprint arXiv:2607.11751*. Available at: http://arxiv.org/abs/2607.11751 (Accessed: 25 October 2026).

Huang, J., Chen, X., Mishra, S., Zheng, H.S., Yu, A.W., Song, X. and Zhou, D. (2024) 'Large Language Models Cannot Self-Correct Reasoning Yet'. Available from authors.

Ji, C., Lu, A., Zhang, Q. and Olukotun, K. (2026) 'Sentry: Learning to Recover from LLM Agent Failures at Test Time', *arXiv preprint arXiv:2610.02994*. Available at: http://arxiv.org/abs/2610.02994 (Accessed: 25 October 2026).

Jia, J., Deng, Z., Chen, Z., Wang, Y. and Zheng, Z. (2026) 'MAS-FIRE: Fault Injection and Reliability Evaluation for LLM-Based Multi-Agent Systems', *arXiv preprint arXiv:2602.19843*. Available at: https://arxiv.org/abs/2602.19843 (Accessed: 25 October 2026).

Li, J., Yilmaz, E., Chen, B. and Le, T. (2026) 'Towards Self-Improving Error Diagnosis in Multi-Agent Systems', in Liakata, M., Moreira, V.P., Zhang, J. and Jurgens, D. (eds.) *Findings of the Association for Computational Linguistics: ACL 2026*. San Diego, California: Association for Computational Linguistics, pp. 2063–2077.

Liu, J., Xi, H., Zhang, S., Zeng, Y., Yue, T., Wang, C., Kang, J., Wu, Q. and Wang, H. (2026) 'Who&When Pro: Can LLMs Really Attribute Failures in AI Agents?', *arXiv preprint arXiv:2607.09996*. Available at: http://arxiv.org/abs/2607.09996 (Accessed: 25 October 2026).

Liu, Y., Yao, Y., Ton, J.-F., Zhang, X., Guo, R., Cheng, H., Klochkov, Y., Taufiq, M.F. and Li, H. (2024) 'Trustworthy LLMs: A Survey and Guideline for Evaluating Large Language Models' Alignment', *arXiv preprint arXiv:2308.05374*. Available at: http://arxiv.org/abs/2308.05374 (Accessed: 25 October 2026).

Mao, Z., Keung, J., Zhang, F., Liu, S., Wang, Y. and Li, J. (2025) 'Towards Engineering Multi-Agent LLMs: A Protocol-Driven Approach', *arXiv preprint arXiv:2510.12120*. Available at: http://arxiv.org/abs/2510.12120 (Accessed: 25 October 2026).

Mulian, H., Zeltyn, S., Levy, I., Galanti, L., Yaeli, A. and Shlomov, S. (2026) 'AgentFixer: From Failure Detection to Fix Recommendations in Agentic Systems', in *Proceedings of the 2026 International Workshop on Agentic Engineering*, AGENT '26. New York: Association for Computing Machinery, pp. 96–103.

Annapureddy, S. (2026) 'PRIMA: Operational Patterns for Resilient Multi-Agent Research with Verifiable Identity and Convergent Feedback', *arXiv preprint arXiv:2605.24775*. Available at: https://arxiv.org/abs/2605.24775 (Accessed: 25 October 2026).

Park, D., Moon, H. and Ryu, S. (2026) 'A self-correcting multi-agent LLM framework for language-based physics simulation and explanation', *npj Artificial Intelligence*, 2(1), p. 10. Available at: https://www.nature.com/articles/s44387-025-00057-z (Accessed: 25 October 2026).

Patel, T.P. (2026) 'Trust-Aware Runtime Verification for Autonomous LLM Agent Systems', in *2026 International Conference on Artificial Intelligence, Systems, and Emerging Technologies (ICAISET)*, pp. 1–6. Available at: https://ieeexplore.ieee.org/document/11541707/ (Accessed: 25 October 2026).

Perrow, C. (1984) *Normal Accidents: Living with High-Risk Technologies*. New York: Basic Books.

Qian, C., Liu, W., Liu, H., Chen, N., Dang, Y., Li, J., Yang, C., Chen, W., Su, Y., Cong, X., Xu, J., Li, D., Liu, Z. and Sun, M. (2024) 'ChatDev: Communicative Agents for Software Development', in Ku, L.-W., Martins, A. and Srikumar, V. (eds.) *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*. Bangkok: Association for Computational Linguistics, pp. 15174–15186.

Raza, S., Sapkota, R., Karkee, M. and Emmanouilidis, C. (2025) 'TRiSM for Agentic AI: A Review of Trust, Risk, and Security Management in LLM-based Agentic Multi-Agent Systems', *arXiv preprint arXiv:2506.04133*. Available at: http://arxiv.org/abs/2506.04133 (Accessed: 25 October 2026).

Reimers, N. and Gurevych, I. (2019) 'Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks', in Inui, K., Jiang, J., Ng, V. and Wan, X. (eds.) *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)*. Hong Kong: Association for Computational Linguistics, pp. 3982–3992.

Roberts, K.H. (1989) 'New challenges in organizational research: high reliability organizations', *Industrial Crisis Quarterly*, 3(2), pp. 111–125.

Rochlin, G.I. (1996) 'Reliable Organizations: Present Research and Future Directions', *Journal of Contingencies and Crisis Management*, 4(2), pp. 55–59.

Shen, X., Zhang, Q., Wang, S., Tan, Z., Zhao, X., Yao, L., Tadiparthi, V., Mahjoub, H.N., Moradi Pari, E., Lee, K. and Chen, T. (2026) 'Metacognitive Self-Correction for Multi-Agent System via Prototype-Guided Next-Execution Reconstruction', in Liakata, M., Moreira, V.P., Zhang, J. and Jurgens, D. (eds.) *Findings of the Association for Computational Linguistics: ACL 2026*. San Diego, California: Association for Computational Linguistics, pp. 23320–23337.

Solomon, R., Levi, Y.Y., Vaknin, L., Aizikovich, E., Baras, A., Ohana, E., Giloni, A., Bose, S., Picardi, C., Elovici, Y. and Shabtai, A. (2026) 'LumiMAS: A Comprehensive Framework for Real-Time Monitoring and Enhanced Observability in Multi-Agent Systems', *arXiv preprint arXiv:2508.12412*. Available at: http://arxiv.org/abs/2508.12412 (Accessed: 25 October 2026).

Vangalapat, T. and Shaikh, S.I. (2026) 'Trustworthy Agentic AI: A Survey and Taxonomy of Secure Coordination and Hallucination Mitigation in Multi-Agent Large Language Model Systems', *International Journal of Innovative Science and Research Technology*, p. 1660. Available at: https://www.ijisrt.com/trustworthy-agentic-ai-a-survey-and-taxonomy-of-secure-coordination-and-hallucination-mitigation-in-multiagent-large-language-model-systems (Accessed: 25 October 2026).

Venkatesh, K., Isbarov, J., Amin, S., Kantarcioglu, M. and Cui, J. (2026) 'CASPIAN: Online Detection and Attribution of Cascade Attacks in LLM Multi-Agent Systems via Cross-Channel Causal Monitoring', *arXiv preprint arXiv:2605.19240*. Available at: https://arxiv.org/abs/2605.19240 (Accessed: 25 October 2026).

Wang, K., Zeng, B., Wei, Z., Jin, C., Zhou, H., Li, X., Yang, C., Qu, J., Xu, X. and Hu, X. (2026) 'TrinityGuard: A Unified Framework for Safeguarding Multi-Agent Systems', *arXiv preprint arXiv:2603.15408*. Available at: http://arxiv.org/abs/2603.15408 (Accessed: 25 October 2026).

Wang, Y., Zhang, J., Wu, Z., Cai, T., Liu, Z., Sun, Z., Dong, M., Zheng, M., Duan, Y., Yin, X. and Zhu, Y. (2026) 'From Agent Traces to Trust: A Survey of Evidence Tracing and Execution Provenance in LLM Agents', *arXiv preprint arXiv:2606.04990*. Available at: http://arxiv.org/abs/2606.04990 (Accessed: 25 October 2026).

Wang, Z., Li, J., Zhou, Q., Si, H., Liu, Y., Li, J., Xie, G., Sun, F., Pei, D. and Pei, C. (2025) 'A Survey on AgentOps: Categorization, Challenges, and Future Directions', *arXiv preprint arXiv:2508.02121*. Available at: http://arxiv.org/abs/2508.02121 (Accessed: 25 October 2026).

Weng, Y., Zhu, M., Xia, F., Li, B., He, S., Liu, S., Sun, B., Liu, K. and Zhao, J. (2023) 'Large Language Models are Better Reasoners with Self-Verification', in Bouamor, H., Pino, J. and Bali, K. (eds.) *Findings of the Association for Computational Linguistics: EMNLP 2023*. Singapore: Association for Computational Linguistics, pp. 2550–2575.

Wu, Q., Bansal, G., Zhang, J., Wu, Y., Li, B., Zhu, E., Jiang, L., Zhang, X., Zhang, S., Liu, J., Awadallah, A.H., White, R.W., Burger, D. and Wang, C. (2023) 'AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation', *arXiv preprint arXiv:2308.08155*. Available at: http://arxiv.org/abs/2308.08155 (Accessed: 25 October 2026).

Zhang, C., Li, Y., Tian, Y., Bachras, M. and Jacobsen, H.-A. (2026) 'When Agentic Executions Fail: Detecting and Localizing Runtime Faults from Telemetry', *arXiv preprint arXiv:2608.14680*. Available at: http://arxiv.org/abs/2608.14680 (Accessed: 25 October 2026).

Zhang, G., Wang, J., Chen, J., Zhou, W., Wang, K. and Yan, S. (2025) 'AgenTracer: Who Is Inducing Failure in the LLM Agentic Systems?', *arXiv preprint arXiv:2509.03312*. Available at: http://arxiv.org/abs/2509.03312 (Accessed: 25 October 2026).

Zhang, S., Yin, M., Zhang, J., Liu, J., Han, Z., Zhang, J., Li, B., Wang, C., Wang, H., Chen, Y. and Wu, Q. (2025) 'Which Agent Causes Task Failures and When? On Automated Failure Attribution of LLM Multi-Agent Systems', *arXiv preprint arXiv:2505.00212*. Available at: http://arxiv.org/abs/2505.00212 (Accessed: 25 October 2026).

Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E.P., Zhang, H., Gonzalez, J.E. and Stoica, I. (2023) 'Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena', *arXiv preprint arXiv:2306.05685*. Available at: http://arxiv.org/abs/2306.05685 (Accessed: 25 October 2026).

Zheng, Y., Hu, Y., Yu, T. and Quinn, A. (2025) 'AgentSight: System-Level Observability for AI Agents Using eBPF', *arXiv preprint arXiv:2508.02736*. Available at: https://arxiv.org/abs/2508.02736 (Accessed: 25 October 2026).

---

## Continuity Note for Future Agents

If context is exhausted and a new agent must continue this task, the following files are already written and should **not** be recreated:

| File | Location | Status |
|------|----------|--------|
| Project proposal (extracted text) | `Final-Year-Project\Doc\proposal_text.txt` | ✅ Complete |
| BIB chunk 2 (references) | `Final-Year-Project\Doc\bib_chunk2.txt` | ✅ Complete |
| **Chapter 2 LaTeX** | `Final-Year-Project\LitReview\chapter2_slr.tex` | ✅ Complete |
| This deliverables document | Artifact directory | ✅ Complete |

**Remaining work for future agents**:
- Chapter 3 (Research Methodology) — not yet written
- Chapter 4 (Theoretical Framework) — not yet written (maps to proposal Section 4)
- Chapter 1 (Introduction) — not yet written
- Main LaTeX driver file (`main.tex`) with preamble — not yet written
- Verify/clean up the `REFERCNES.bib` for the flagged entries (Park and Kwon, LangGraph, Srikumar et al., Wayback)

**Key BIB keys used in Chapter 2** (for `\citep` verification):
`cemri_why_2025`, `mao_towards_2025`, `acharya_semantic_2026`, `annapureddy_prima_2026`,
`park_self`, `bisconti_beyond_2025`, `wang_agent_2026`, `perrow_1984`, `roberts_new_1989`,
`rochlin_reliable_1996`, `han_llm_2026`, `hammond_multi`, `vangalapat_trustworthy_2026`,
`raza_trism_2025`, `liu_trustworthy_2024`, `reimers_sentence`, `arabzadeh_assessing_2024`,
`zheng_judging_2023`, `weng_large_2023`, `huang_large_2024`, `dubey_real`, `jia_mas`,
`wu_autogen_2023`, `qian_chatdev_2024`, `fourney_magentic`, `zhang_which_2025`,
`li_towards_2026`, `deshpande_trail_2025`, `zhang_agentracer_2025`, `liu_whowhen_2026`,
`bonagiri_causalflow_2026`, `ji_sentry_2026`, `he_sentinelagent_2025`,
`venkatesh_caspian_2026`, `hu_when_2026`, `shen_metacognitive_2026`,
`chintada_resonact_2026`, `patel_trust`, `solomon_lumimas_2026`, `barbi_preventing_2025`,
`mulian_agentfixer_2026`, `zheng_agentsight_2025`, `chen_optima_2025`,
`wang_trinityguard_2026`, `gosmar_sentinel_2025`, `wang_survey_2025`, `zhang_when_2026`
