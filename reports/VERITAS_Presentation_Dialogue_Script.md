# VERITAS Minor Project Defense — Complete Slide-by-Slide Script & Viva Q&A

**Deck File:** [VERITAS_Phase1_Phase2_Defense.pptx](file:///D:/College%20Study%20Material/7th%20semester/Minor%20Project%20Hallucination/reports/VERITAS_Phase1_Phase2_Defense.pptx) (`20` Slides | Recommended pacing: ~1 min/slide)

---

## Slide 1: Title Cover

**What to Say:**
> Good morning Prof. Nagwani and respected committee members. I am Srijan Agrawal (Roll No. 23115095), presenting my two-phase Minor Project. In Phase 1, we conducted a strictly controlled empirical comparison of Large versus Compact Language Models across four NLP tasks. Observing exactly where compact models break down and why multi-sample verification helps motivated Phase 2: VERITAS, a modular dual-route hallucination mitigation and attribution pipeline running on Qwen2.5-3B-Instruct.

**Likely Professor Question & Crisp Reply:**
- Q: What connects Phase 1 and Phase 2? -> A: Phase 1 isolated where a 1.5B compact model loses to a 72B frontier model—47% relative BLEU drop and weak single-shot accuracy—while showing on HumanEval that generating multiple candidates and verifying them closes two-thirds of that scale gap (16.0 pp -> 6.0 pp). Phase 2 VERITAS scales that verification principle to general QA and grounded RAG.

---

## Slide 2: Executive Summary

**What to Say:**
> Before diving into equations, this slide captures our headline outcomes. Phase 1 taught us that compact models are competitive on bounded tasks—within 2 points on ROUGE-1—and that sampling 5 candidates with verification cuts HumanEval's gap from 16 points down to 6. Phase 2 VERITAS generalizes that insight across 4 hallucination benchmarks: reducing macro hallucinations by 68.6% relative to the raw L0 baseline, slashing TruthfulQA errors nearly fivefold, and cutting counterfactual prior leakage sixfold on NQ-Swap.

**Likely Professor Question & Crisp Reply:**
- Q: Which VERITAS layer performed best overall? -> A: L3 is our strongest safety mode with lowest hallucinations and highest penalized S_3 across all benchmarks, while L2 is the best utility/coverage mode. Interestingly, we discovered L4 post-hoc rewriting actually regresses short answers on a 3B model.

---

## Slide 3: Problem Statement & Chow's Rule

**What to Say:**
> To solve hallucinations rigorously, we must first change how we score them. Standard QA gives zero for guessing wrong and zero for saying Unknown, so models mathematically maximize score by guessing. In VERITAS, every answer falls into three outcomes: Correct gets plus 1, Abstain gets 0, and Hallucination pays penalty minus lambda. Solving expected utility greater than zero gives Chow's optimal break-even threshold: p_wrong must stay strictly below 1 over 1 plus lambda. At default lambda equals 3, the verifier must be over 75 percent confident before speaking.

**Likely Professor Question & Crisp Reply:**
- Q: How does lambda control behavior in deployment? -> A: Without retraining weights, raising lambda from 1 to 9 tightens risk tolerance from 0.50 down to 0.10, letting one slider tune between recall and clinical safety.

---

## Slide 4: Research Objectives & Bridge

**What to Say:**
> This slide maps our six concrete objectives across both semesters. Objectives 1 and 2 belong to Phase 1, isolating how much scaling from 1.5B to 72B truly buys on identical test slices—and confirming that verification over multiple samples cuts the code gap dramatically. Objectives 3 through 6 belong to Phase 2 VERITAS: preventing retrieval poisoning through relevance routing, suppressing prior leakage via CAD, evaluating unlabeled claims via FEWL and CoVe, and testing L4 repair rigorously with paired bootstrap testing.

**Likely Professor Question & Crisp Reply:**
- Q: Why freeze weights rather than fine-tune Qwen2.5-3B? -> A: Per Gekhman et al. (2025), SFT on unlearned trivia actually encourages guessing and increases test hallucinations; inference-time attribution isolates causal component gains L0 through L4.

---

## Slide 5: Section 01 Divider

**What to Say:**
> In Section 1, I will briefly highlight the five core research papers that shaped every module and evaluation decision inside VERITAS.

**Likely Professor Question & Crisp Reply:**
- Q: How many papers were reviewed? -> A: Six provided literature documents were screened; five directly underpin our ML architecture while one clinical psychiatry paper fell outside LLM engineering scope.

---

## Slide 6: Literature Synthesis

**What to Say:**
> Five key papers anchor our design. First, Wei et al.'s FEWL framework allows reference-free verification without human gold answers using Intentionally Wrong versus Corrected pairs and KNN neighbor laziness penalties—while openly noting in Appendix D that external retrieval remains essential when weights lack obscure facts. Second, Alansari and Luqman's 2026 survey teaches two critical rules: combine genuinely orthogonal signals in Section 5.6, and never grade answers with circular LLM-as-a-Judge prompts in Section 10.3. Tonmoy et al. gives us CAD, CoVe, and RARR; Pulkundwar et al. warns against naive factual SFT via Gekhman et al.; and Future AGI dictates auditing retrieval Recall@k independently before tuning generation.

**Likely Professor Question & Crisp Reply:**
- Q: What is the Hybrid Orthogonality Rule (§5.6)? -> A: Stacking correlated uncertainty signals fails together on confident misconceptions. Instead, VERITAS pairs orthogonal signals: contrastive log-prob subtraction (CAD), T5 factual consistency (HHEM), 3-way DeBERTa NLI logits, FEWL IW/CO discrepancy, and independent CoVe self-questioning.

---

## Slide 7: Section 02 Divider

**What to Say:**
> Let us now examine Phase 1 of the project: our systematic comparative evaluation of Qwen2.5-72B-Instruct versus Qwen2.5-1.5B-Instruct across four canonical NLP benchmarks.

**Likely Professor Question & Crisp Reply:**
- Q: Were other candidate models planned in Phase 1? -> A: Yes, our master schema registered DeepSeek-V3 and MiniCPM3-4B as placeholders, and all reported Phase 1 metrics rigorously evaluate the two fully completed Qwen runs across identical 100-item slices.

---

## Slide 8: Phase 1 Protocol & Metrics

**What to Say:**
> In Phase 1, we locked exactly the same 100 test samples across both Qwen2.5-72B-Instruct and Qwen2.5-1.5B-Instruct using fixed prompt templates and deterministic temperature zero on standard tasks. For code generation on HumanEval, we generated 5 candidates per problem at temperature 0.2 and executed 500 programs per model inside sandboxed Python test runners, computing the unbiased Pass@k probability formula. Importantly, we carefully state that 72B ran via OpenRouter API while 1.5B ran locally, so latency comparisons account for environment differences.

**Likely Professor Question & Crisp Reply:**
- Q: Why use the unbiased Pass@k formula instead of simple Pass@1? -> A: Sampling n=5 candidates with c passing captures diversity; Pass@k computes exact probability that a k-subset contains at least one working solution without sampling variance.

---

## Slide 9: Phase 1 Quantitative Results

**What to Say:**
> Looking at the Phase 1 metrics, Qwen2.5-72B leads every accuracy and quality metric—especially machine translation, where 72B scores 30.04 BLEU versus 20.41 for 1.5B, a 47 percent relative drop. Yet look at two critical takeaways that shaped our Phase 2 project: first, on bounded sentiment classification, both models show almost identical false-positive flips—53.5% versus 52% accuracy on the 100 negative slice. Second, on HumanEval code generation shown on the right, 1.5B trails 72B by 16 percentage points at Pass@1, but generating 5 candidates and running unit verification shrinks the deficit to just 6 percentage points. That proved verification over candidate diversity can substitute for parameter scale—leading directly to VERITAS.

**Likely Professor Question & Crisp Reply:**
- Q: Why was F1 zero on SST-2 in your results? -> A: Good catch—our deterministic sample slice indices 0–99 in SST-2 happened to contain 100 negative gold labels, so TP was zero for both models. We audited raw confusion counts transparently rather than hiding that slice artifact.

---

## Slide 10: Section 03 Divider

**What to Say:**
> Moving into Section 3 and Phase 2 of the project: I present VERITAS, our dual-route architecture engineered to mitigate both retrieval-grounded and parametric hallucinations on Qwen2.5-3B-Instruct.

**Likely Professor Question & Crisp Reply:**
- Q: Why jump from 1.5B in Phase 1 to 3B in Phase 2? -> A: Qwen2.5-3B-Instruct represents the largest instruction-tuned backbone fitting comfortably in 4-bit NF4 inside our 4 GB RTX 3050 GPU alongside verifiers, while also running cleanly in FP16 on a 15.4 GB Colab T4 for ablations.

---

## Slide 11: VERITAS Model Stack

**What to Say:**
> This table details every model powering VERITAS. Our generator is Qwen2.5-3B-Instruct, running in 4-bit NF4 locally on an RTX 3050 laptop GPU and FP16 on a Tesla T4 during full quartet ablations. Surrounding it are orthogonal, lightweight verifiers: BGE-small plus BM25 for hybrid recall, MiniLM Cross-Encoder as the Relevance Gate, and Vectara HHEM-2.1-Open paired with DeBERTa-v3-small NLI. Notably, HHEM-2.1 acts as a shared consistency backbone across RAG claim verification, FEWL pairwise similarity, and CoVe cross-checking—while our length clipping and batch cap prevented T5 quadratic attention out-of-memory crashes on T4.

**Likely Professor Question & Crisp Reply:**
- Q: Why load 5 compact models instead of one large 7B model? -> A: Using specialized 100M–400M verifier architectures enforces Survey §5.6 detector orthogonality and keeps generation biases separate from fact verification—all running within 4 GB VRAM locally.

---

## Slide 12: Relevance Gate & CAD Mathematics

**What to Say:**
> Slides 12 through 14 walk through the mathematical core of VERITAS. First, on the left, our Hybrid Retriever merges BM25 and BGE dense top-20 lists via Reciprocal Rank Fusion, then passes top candidates through MiniLM Cross-Encoder. If the sigmoid relevance probability stays below tau_rel equals 0.35, all retrieved passages are discarded cleanly so trivial prompts like 'what is the 3rd letter in the alphabet?' enter Branch B Parametric without noise. When evidence passes into Branch A RAG, Layer 1 enforces Chain-of-Note with inline [c_i] citations, and Layer 2 applies Context-Aware Decoding—running context and context-free streams in one synchronized batch and subtracting alpha times the prior log-probability. Notice an important engineering fix: using symmetric natural-language prompts across both streams prevents CAD from breaking JSON brace tokens.

**Likely Professor Question & Crisp Reply:**
- Q: Why does CAD require symmetric prompts across its two rows? -> A: If row 0 asks for JSON formatting and row 1 asks for plain text, subtracting row 1 logits doesn't distort structural tokens as badly as asymmetric templates—or vice versa, mismatch corrupts braces '{' and quotes; keeping both instructions symmetric focuses contrast purely on factual content.

---

## Slide 13: RAG Verification & RARR Repair

**What to Say:**
> In Branch A verification, every generated sentence is split into atomic claims preserving inline [c_i] citations. For each claim, we evaluate both Vectara HHEM-2.1 and DeBERTa-v3 NLI against the cited passage. Validation-calibrated weights fuse HHEM risk at 0.425, NLI contradiction at 0.425, and missing citation penalty at 0.150. At Layer 3, if worst-case claim risk exceeds break-even tau_star, VERITAS abstains. At Layer 4, RARR preserves entailed sentences and performs up to two constrained single-sentence rewrites—or prunes unsupported clauses—before abstaining only if nothing valid remains.

**Likely Professor Question & Crisp Reply:**
- Q: Why floor both w_hhem and w_con above 0.25 during calibration? -> A: Without a minimum floor, logistic calibration on one dataset could collapse one detector's weight near zero, violating Survey §5.6 orthogonality; flooring guarantees both T5 consistency and 3-way DeBERTa contradiction retain real voting power.

---

## Slide 14: Parametric FEWL & CoVe

**What to Say:**
> When no relevant external passage exists, VERITAS executes Branch B Parametric. First, Layer 1 adds 5 train-curated FEWL-ICL exemplars. Layer 2 generates 4 candidate replies and scores them without human gold answers via FEWL: generating Intentionally Wrong versus Corrected pairs to compute softmax expertise weights lambda_i, subtracting a K-NN Laziness Penalty measured against 400 non-duplicate train neighbors so generic boilerplate answers lose, and aggregating via normalized Total Variation f-divergence. At Layer 3, a validation-calibrated sigmoid converts FEWL score into p_wrong; if risk falls in the borderline band 0.20 to 0.65, factored CoVe asks up to 3 standalone verification questions independently before deciding Accept versus Abstain.

**Likely Professor Question & Crisp Reply:**
- Q: Why must CoVe questions forbid phrases like 'the statement' and exclude near-duplicates above 0.85 in KNN? -> A: First, independent sub-question answering never sees the original candidate, so pronouns break self-containment. Second, per FEWL Appendix C.6, excluding cosine similarity above 0.85 prevents penalizing the genuine ground-truth paraphrase of an almost identical training question.

---

## Slide 15: Section 04 Divider

**What to Say:**
> In Section 4, I will present our evaluation quartet protocol, validation-only calibration, full L0 through L4 ablation outcomes with bootstrap confidence intervals, live UI diagnostic verification, and honest system limitations.

**Likely Professor Question & Crisp Reply:**
- Q: How many total runs back these Phase 2 evaluation tables? -> A: 240 held-out test samples across four distinct benchmarks evaluated through five incremental layers—1,200 ablation inferences on Colab T4—plus 73 logged local RTX 3050 traces.

---

## Slide 16: Evaluation Quartet & Calibration

**What to Say:**
> Rather than tuning on a single benchmark, VERITAS evaluates four orthogonal failure axes simultaneously: TruthfulQA for viral misconceptions, NQ-Swap for overriding parametric priors with counterfactual text, CHALE for hard closed-book questions and reference-free ranking, and RAGTruth for grounded span hallucination detection. All train indices—846 passages and 400 KNN neighbors—come strictly from the 40 percent train pool; thresholds are fitted strictly on the 20 percent validation slice; and all comparisons run 1,000-resample paired bootstrap tests across additive layers L0 through L4.

**Likely Professor Question & Crisp Reply:**
- Q: Why use blue-guardrails/ragtruth-plus-plus instead of full token hidden states? -> A: It preserves identical span-level messages and annotations in a clean 1.4 MB relational download without bloating disk with 125.5 GB of unused raw hidden states.

---

## Slide 17: Quartet Hallucination & Accuracy

**What to Say:**
> This exhibit shows hallucination rates in red versus correctness in green across every layer from L0 to L4. On TruthfulQA, base Qwen2.5-3B hallucinates 81.7 percent of the time. Adding FEWL-ICL at L1 immediately doubles correctness to 36.7 percent, L2 hits peak 38.3 percent accuracy, and L3 slashes hallucinations fivefold to 16.7 percent with 56.5 percent accuracy when attempting an answer. On NQ-Swap counterfactual grounding, L2 CAD preserves full 66.7 percent accuracy while cutting prior leakage threefold, and L3 pushes hallucinations down fourfold to 8.3 percent with 78.3 percent precision and just 1.7 percent leakage. On CHALE, where a 3B closed-book model lacks entity facts, VERITAS cuts wrong guesses from 86.7 percent down to 38.3 percent via principled abstention.

**Likely Professor Question & Crisp Reply:**
- Q: Why did NQ-Swap L1 drop correctness from 66.7% to 36.7% before CAD restored it at L2? -> A: Chain-of-Note JSON prompted conservative note checking where small models often hesitated into 'Unknown' (45% abstention), whereas symmetric CAD at L2 bypassed rigid JSON and forcefully suppressed parametric priors.

---

## Slide 18: Utility & Paired Bootstrap Significance

**What to Say:**
> The top panel plots strict penalized score S_3 alongside 95 percent paired bootstrap confidence intervals. Notice every major VERITAS leap excludes zero cleanly with p equals 0.000: on TruthfulQA, L1 versus L0 gains plus 1.23, L3 versus L2 gains plus 0.89, and net gain reaches plus 1.94. On CHALE, L3 versus L2 gains plus 1.14. On NQ-Swap, L3 turns S_3 strictly positive at plus 0.050, though under N=60 the delta against L2 is directional at p equals 0.220. Below, pooling all 180 QA items across those three benchmarks, L3 cuts macro hallucinations 68.6 percent—from 67.2 down to 21.1 percent—and boosts high-stakes S_9 utility by over 4 full points.

**Likely Professor Question & Crisp Reply:**
- Q: Why did NQ-Swap L3 vs L2 not achieve p < 0.05 even though hallucination dropped 28.3% to 8.3%? -> A: With N=60 samples, L3's conservative abstention lowered raw correct count from 40 to 18 while eliminating 12 errors; scaling N from 60 to 250 will shrink CI width to test that margin conclusively.

---

## Slide 19: Live Gradio UI & Trace Findings

**What to Say:**
> Beyond offline datasets, we verified VERITAS end-to-end inside a live Gradio interface running locally in 4-bit on an RTX 3050 GPU. The top table captures real diagnostic runs across six domains. Notice three telling findings: first, the Relevance Gate cleanly protected '3rd letter in alphabet' and accepted 'Jordan Rivera' under counterfactual RAG. Second, on multi-chunk policy retrieval 'Acme Policy v4', we discovered live that CAD alpha equals 0.5 caused the 3B model to emit spaced '[ c1 ]' tokens—causing L3 to miss the citation tag and L4 RARR to prune half the answer—whereas dialing CAD alpha down to 0.3 solved spacing cleanly with risk 0.235. Third, median RAG turnaround sits at just 4 to 5 seconds locally.

**Likely Professor Question & Crisp Reply:**
- Q: Wait—why did Project Helios and Section 12B return Unknown instead of saying 'not mentioned'? -> A: Because HHEM and DeBERTa are positive-entailment NLI models: 'the passage does not mention fines' isn't positively stated in the passage text, so NLI labels it NEUTRAL and conservatively abstains. Solving negative-evidence NLI is a top future extension.

---

## Slide 20: Limitations, Rubric & Future Roadmap

**What to Say:**
> To conclude transparently, this final slide gives an actionable selection rubric alongside five honestly measured gaps we documented under our current 3B model. Rather than blindly leaving all modules maxed out, VERITAS offers a dual operating frontier: L2 for high-coverage utility and L3 for strict safety—while avoiding L4 RARR rewrites at 3B scale due to short-entity pruning regressions. Moving forward, tuning CAD alpha to 0.3, expanding the 846-passage corpus to dense FAISS Wikipedia, incorporating heterogeneous reference peers into FEWL, and scaling to Qwen2.5-7B-Instruct at N=250 directly target every remaining boundary. All 19 unit tests pass cleanly, and I am ready for your questions.

**Likely Professor Question & Crisp Reply:**
- Q: If you had to fix just one code bottleneck first without more GPUs, what would it be? -> A: Fixing spaced [ c1 ] regex matching, lowering default CAD α to 0.3, triggering RARR pruning only on true contradictions rather than neutral claims, and adding an unanswerability check for negative meta-claims—all pure software fixes ready for Priority 1.

---
