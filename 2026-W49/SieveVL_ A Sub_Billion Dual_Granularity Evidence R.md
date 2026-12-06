# SieveVL: A Sub-Billion Dual-Granularity Evidence Reranker and Localizer for Multimodal Retrieval-Augmented Generation

**Authors**: Haoyue Peng, Yuan Liu, Fanliang Hu, Lei Huang, Wenli Cai

**Published**: 2026-11-30 04:30:07

**PDF URL**: [https://arxiv.org/pdf/2611.40413v1](https://arxiv.org/pdf/2611.40413v1)

## Abstract
Multimodal retrieval-augmented generation (MRAG) degrades when coarse retrievers pass visually similar distractors, redundant pages, and unpruned forms to strong readers. Existing 2B-8B rerankers perform coarse ordering only without calibration, while visual citation frameworks restrict scope to documents or couple grounding to heavy autoregressive decoding. We propose SieveVL-0.8B, a unified 0.873B evidence sieve (23.68M trainable parameters across unfrozen visual.merger, language-model LoRA, a Yes-No-initialized support head, and a bilinear pointer head) that executes candidate reranking, intra-page region localization, and hierarchical six-strip pruning in decoupled, non-autoregressive forward passes before a frozen 27B reader. Trained under a six-stratum listwise-citation objective with stripped image titles, one frozen SieveVL-0.8B (Main) checkpoint reaches 58.98% 27B accuracy on MRAG-Bench (+1.85 pp over CLIP, 95% CI [+0.07, +3.67]; ahead of a 2.44 times larger ACL 2026 canonical selector and an 8B reranker in point accuracy at 1.51-3.13 times lower latency, reversing CLIP's no-gold distraction drop by +3.02 pp) and outperforms the 2B baseline on 5/6 metrics across all 374 Visual-RAG Section 5.1 pools (62.57% Hit@5; 19.09% Recall@10), cuts 50.9%-84.5% of reader visual tokens across XFUND, MP-DocVQA, and zero-shot English FUNSD given OCR/layout boxes (96.43% Band Hit@1; 0.0% wrong-field recovery), and attains 0.8755 ANLS and 81.83% isolated answer-page accuracy on the 5,019-question ICDAR RRC MP-DocVQA hidden test server (2026-11-26 snapshot, numerically placing #5). Furthermore, its null-anchored listwise calibration variant (Null-Cal) enables zero-tuning $τ=0$ abstention on MRAG-Bench (57.58% accuracy, -12.5% visual tokens) and reaches 0.8714 Top-2 ANLS on MP-DocVQA val.

## Full Text


<!-- PDF content starts -->

SieveVL: A Sub-Billion Dual-Granularity Evidence Reranker and
Localizer for Multimodal Retrieval-Augmented Generation
Haoyue Peng,Yuan Liu,Fanliang Hu,Lei Huang,Wenli Cai∗
Medical Artificial Intelligence Laboratory, Chongqing University Cancer Hospital,
Chongqing University, Chongqing 400030, China
∗Corresponding author:wenli.cai@cqu.edu.cn
Preprint | November 30, 2026
Abstract
Multimodal retrieval-augmented generation (MRAG) degrades when coarse retrievers pass visually similar
distractors, redundant pages, and unpruned forms to strong readers. Existing 2B–8B rerankers perform coarse
ordering only without calibration, while visual citation frameworks restrict scope to documents or couple
grounding to heavy autoregressive decoding. We proposeSieveVL-0.8B, a unified 0.873B evidence sieve
(23.68M trainable parameters across unfrozen visual.merger , language-model LoRA, a Yes–No-initialized
support head, and a bilinear pointer head) that executes candidate reranking, intra-page region localization,
and hierarchical six-strip pruning in decoupled, non-autoregressive forward passes before a frozen 27B reader.
Trained under a six-stratum listwise–citation objective with stripped image titles, one frozenSieveVL-0.8B
(Main)checkpoint reaches 58.98% 27B accuracy on MRAG-Bench ( +1.85 pp over CLIP , 95% CI [+0.07,+3.67];
ahead of a 2.44 ×larger ACL 2026 canonical selector and an 8B reranker in point accuracy at 1.51 ×–3.13×
lower latency, reversing CLIP’s no-gold distraction drop by +3.02 pp) and outperforms the 2B baseline on
5/6 metrics across all 374 Visual-RAG §5.1 pools (62.57% Hit@5; 19.09% Recall@10), cuts 50.9%–84.5% of
reader visual tokens across XFUND, MP-DocVQA, and zero-shot English FUNSD given OCR/layout boxes
(96.43% Band Hit@1; 0.0% wrong-field recovery), and attains 0.8755 ANLS and 81.83% isolated answer-page
accuracy on the 5,019-question ICDAR RRC MP-DocVQA hidden test server (2026-11-26 snapshot, numerically
placing #5). Furthermore, its null-anchored listwise calibration variant ( Null-Cal ) enables zero-tuning τ=0
abstention on MRAG-Bench (57.58% accuracy, −12.5% visual tokens) and reaches 0.8714 Top-2 ANLS on
MP-DocVQAval.
Keywords:Multimodal retrieval-augmented generation ·Evidence reranking ·Fine-grained visual localization ·Visual
token pruning·Selective abstention·Document VQA
1 Introduction
Retrieval-augmented generation (RAG) [ 1] mitigates parametric knowledge gaps by conditioning
language models on retrieved evidence. Extending RAG to natural images, tables, and visually rich
documents—multimodal RAG (MRAG) [ 2–5]—exposes a dual-granularity mismatch between coarse
retrieval and downstream reading. At thecandidate level, contrastive dual encoders such as CLIP [ 6]
rank items by global visual similarity rather than answer utility, frequently admitting wrong-entity
distractors. On MRAG-Bench [ 3], 597 of 1,353 test queries have no gold image in the retrieved CLIP
1
arXiv:2611.40413v1  [cs.CV]  30 Nov 2026

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
Top-5 pool; passing CLIP Top-3 images to a frozen 27B reader ( qwen3.8-27b-fp8 ) lowers accuracy on
these queries from 50.08% (query-only) to 48.07% ( −2.01 pp). At theintra-document level, unpruned
multi-page documents and dense scanned forms inflate visual tokens and distract strong readers: on
4–10 page MP-DocVQA [ 7] documents, feeding all pages consumes 4,700.2 visual tokens per query
and drops 27B ANLS from 0.9490 (gold page) to 0.8589 (−9.01 pp).
Existing peer-reviewed methods address these two bottlenecks in isolation. Multimodal rerankers,
including LamRA [ 8], EviRank [ 9], miniReranker [ 10], and training-free Utility-VES [ 11], improve
coarse ordering with 2B–8B vision–language models (VLMs), yet they neither pinpoint answer-bearing
sub-regions inside dense pages nor calibrate unnormalized scores against cross-query drift for absten-
tion. Conversely, visual-document and grounding frameworks—such as RegionRAG [ 12], iterative
RL agents (VRAG-RL [ 13]), and autoregressive citation models (MCite-RL [ 14], Doc-CoB [ 15])—either
specialize solely to documents, incur multi-turn latency, or couple grounding to heavy autoregressive
decoding, sacrificing the modularity and speed needed to screen heterogeneous pools before a strong
reader.
This paper asks whether asingle sub-billionVLM can unify both granularities in one decou-
pled, non-autoregressive pass. We presentSieveVL-0.8B, built on Qwen3.5-0.8B (0.873B parame-
ters; 23.68M trainable across unfrozen visual.merger layers, language-model LoRA [ 16], and two
lightweight task heads). In a single forward pass over a query and candidate image, page, table,
or region-indexed form, the final token state feeds a Yes–No-initialized support head for item/page
reranking and selective abstention, while dedicated unit-marker states interact with it through a
bilinear pointer head to score fine-grained regions without rewriting source text. For dense full-page
forms exceeding single-window length, the same frozen checkpoint runs a layout-agnostic hierar-
chical six-strip pass to select the evidence band and optionally refine it into a tight crop. To stabilize
abstention across empty pools, we further introduce a null-anchored listwise calibration extension
(Null-Cal) anchored at zero.
We evaluate one frozen checkpoint across five peer-reviewed benchmarks under identical candi-
date pools, same-GPU timing (NVIDIA A100 MIG 3g.40gb ), and a shared frozen 27B reader, directly
comparing against reproduced ACL 2026 Utility-VES (2.13B) and Qwen3-VL-Reranker-8B (8.77B).
Our main contributions are fourfold:
1.Unified sub-billion dual-granularity design.SieveVL-0.8B unifies candidate/page reranking
and non-generative intra-page pointer localization in one 0.873B forward pass, trained with
a balanced six-stratum listwise–BCE–citation objective and stripped image titles for pixel-
grounded discrimination.
2.Pareto-superior natural-image and multi-page reranking.At 1.46 ×–3.57×lower latency than
2B–8B baselines, SieveVL-0.8B reaches 58.98% MRAG-Bench 27B accuracy ( +1.85 pp over CLIP ,
95% CI [+0.07,+3.67]; beating canonical ACL 2026 true_logit at 58.31% and 8B at 57.65%,
while statistically tying p_true at 59.20%) and surpasses ACL 2026 Utility-VES on five of six
metrics across all 374 Visual-RAG §5.1 pools (62.57% Hit@5; 19.09% Recall@10). On zero-
shot MP-DocVQA, it beats Utility-VES in Page Hit@1 (76.47% vs. 74.79%) and attains 0.8755
ANLS and 81.83% isolated page accuracy on the 5,019-question ICDAR RRC hidden test server
(2026-11-26 snapshot, numerically placing #5).
3.Zero-shot cross-lingual localization and visual-token pruning.Trained solely on Chinese form
regions, SieveVL-0.8B transfers zero-shot to English FUNSD forms given OCR/layout entity
boxes (0.9461 panel Citation F1; 96.43% full-page Band Hit@1 across 42 eligible pages) and
2

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
cuts 50.9%–84.5% of real 27B reader visual tokens across XFUND, MP-DocVQA, and full-page
FUNSD, while counterfactual wrong-field cropping yields 0.0% accuracy (>94% abstention).
4.Null-anchored calibration and empirical scope boundaries.Our Null-Cal objective enables
zero-tuning τ=0 abstention ( −12.5% visual tokens on MRAG-Bench) while improving doc-
ument cropping and Top-2 ANLS; our ablations further characterize sub-billion cross-query
AUROC saturation alongside negative distillation and cross-corpus hard-negative findings.
The remainder of this paper is organized as follows. Section 2 reviews related work and positions
SieveVL-0.8B against 2025–2026 peer-reviewed systems. Section 3 details the architecture, objectives,
and hierarchical full-page inference. Sections 4 and 5 present the experimental protocols and results
across all five benchmarks, and Section 6 discusses limitations and concludes.
2 Related Work
2.1 Multimodal Retrieval-Augmented Generation
Early multimodal QA datasets such as MultiModalQA [ 17] and WebQA [ 18] established multi-hop
reasoning over mixed text, tables, and images, followed by open-domain generative architectures like
MuRAG [ 2]. Recent knowledge-guided multimodal retrieval research has emphasized structured
knowledge aggregation, cross-modal retrieval efficiency, and answer robustness: Pythia-RAG [ 4]
builds a unified multimodal knowledge graph for QA, Flow-RAG [ 19] introduces gated flow prop-
agation over knowledge graphs, ACRA [ 5] designs an adaptive chain retrieval architecture for
knowledge-augmented VQA, and Yang et al. [ 20] propose evidence-chain-driven lightweight re-
trieval to improve precision and cost over LLM-guided selection. Complementary studies address
bilingual hierarchical knowledge linking in HiLINK [ 21], visual QA robustness under challenging
inputs in R-VQA [ 22], and fast cross-modal indexing via online prototype hashing in LPGOH [ 23].
On the evaluation side, vision-centric benchmarks have exposed sharp retrieval-side failure modes:
MRAG-Bench [ 3] demonstrates that visual evidence helps only when fine-grained visual perspectives
match the query, and Visual-RAG [ 24] highlights severe retrieval degradation across dense same-
species pools of 200–300 visually similar images. Our study evaluates directly on these peer-reviewed
benchmarks under realistic fixed-retriever pools without leaking ground-truth images into candidate
sets.
2.2 Multimodal Evidence Reranking and Utility Selection
To bridge coarse bi-encoders [ 6] and late-interaction multimodal retrievers [ 25,26] with expensive
generators, several 2025–2026 peer-reviewed multimodal rerankers adapt large vision–language
models. LamRA [ 8] inserts LoRA adapters into 7B–8B LMMs for universal retrieval and reranking,
while Progressive Re-ranking [27] applies multi-stage curriculum learning for MRAG ordering. Evi-
Rank [ 9] recasts image reranking as structured constraint verification via typed evidence frames,
and miniReranker [ 10] accelerates multimodal reranking through inference-time visual cache reuse
and interaction sparsity. Region-R1 [ 28] applies reinforcement learning to learnquery-sideregion
cropping before reranking, rather than localizing answer-bearing evidence on candidate documents.
Most closely related to our coarse-ranking stage, Utility-VES [ 11] formulates visual evidence se-
lection as latent answer-space information gain, using a training-free 2.1B–2.6B surrogate VLM
(Qwen3-VL-2B-Instruct ) to score candidates by first-step True -token logits on MRAG-Bench and
Visual-RAG. SieveVL-0.8B differs in three concrete respects: (i) it trains a native sub-billion (0.873B)
scorer that is 2.44 ×smaller and 1.46 ×–1.65×faster than 2B surrogates without relying on inference-
only cache approximations; (ii) it unifies candidate/page reranking withcandidate-sideintra-page
3

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
region pointer localization in the same non-autoregressive pass, a capability absent in LamRA, Pro-
gressive Re-ranking, EviRank, miniReranker, Region-R1, and Utility-VES; and (iii) we benchmark
Utility-VES directly under identical natural CLIP/embedding pools and a shared 27B reader.
2.3 Visual Document Retrieval, Grounded Citations, and Context Pruning
Layout-aware document pre-training such as LayoutLMv3 [ 29], OCR-free visual document re-
trieval [ 26], and multi-page DocVQA [ 7] show that raw page images preserve layout cues lost
in text-only pipelines, yet incur steep visual-token costs when multiple high-resolution pages enter
an MLLM reader. Recent peer-reviewed document RAG pipelines tackle this trade-off along three
trajectories. First, page-selection and document-level systems such as AVIR [ 30] perform adaptive
visual in-document retrieval over a frozen LVLM (e.g., 7B) to prune irrelevant pages on MP-DocVQA,
while VDocRAG [ 31], mPLUG-DocOwl2 [ 32], Docopilot [ 33], and DocVLM [ 34] compress or encode
multi-page contexts inside dedicated multi-billion document models; these remain page-level or
document-specific rather than unified across natural-image MRAG and sub-page form grounding.
Second, region-level and agentic document systems—including RegionRAG [ 12] for patch-grouped
visual document retrieval, ViDoRAG [ 35] for dynamic multi-agent iterative reasoning, and VRAG-
RL [ 13] for reinforcement-learned multi-turn visual perception—either restrict scope to document
retrieval or incur multi-turn iterative calls. Third, grounded generation frameworks such as MCite-
RL [ 14] and visual chain-of-boxes reasoning in Doc-CoB [ 15] align visual citations with generated
answers, but tightly couple grounding to heavy autoregressive decoding. Form understanding
benchmarks—FUNSD [36] in English and XFUND [37] across seven additional languages—provide
human-verified key–value bounding boxes ideal for verifying spatial grounding fidelity. By contrast,
SieveVL-0.8B decouples localization from generation: a single 0.873B front-end selects natural images,
document pages, layout strips, or tight entity crops in one non-autoregressive pass, cutting real visual
tokens by 50.9%–84.5% before any frozen strong reader executes.
2.4 Selective Prediction and Abstention in RAG
Adaptive retrieval frameworks such as Self-RAG [ 38] train generators to emit reflection tokens con-
trolling whether retrieved context should be used. In decoupled MRAG pipelines with frozen strong
readers, abstention must instead rely on the external reranker’s cross-query confidence calibration, a
classic challenge in modern neural classifiers [ 39]. Our evaluation systematically compares gold-in-
pool AUROC, query-grouped 5-fold cross-validated abstention, and a null-anchored listwise objective
across 0.87B, 2.13B, and 8.77B models, revealing both practical token savings and the capacity bound-
ary of sub-billion cross-query calibration. Table 1 positions SieveVL-0.8B against the closest 2025–2026
peer-reviewed multimodal reranking, document retrieval, and visual grounding systems.
3 Methodology
3.1 Dual-Granularity Problem Formulation
Given a multimodal query q(optionally accompanied by a query image Iq, as in MRAG-Bench) and a
candidate pool C={c 1,. . .,cM}returned by a coarse retriever or obtained from pages/layout strips
of a document, each candidate cimay optionally expose an ordered list of Kiindexable sub-units
Ui={u i,1,. . .,ui,Ki}(such as table cells or document bounding boxes). A dual-granularity evidence
sieve must produce two coupled outputs in a single forward pass:
fθ(q,c i)7→
si∈R,p i= (p i,1, . . . ,p i,Ki)∈[0, 1]Ki
, (1)
4

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
System (venue) Scale / paradigmSingle-pass
non-ARItem/page
rerankIntra-page
localizeDecoupled
readerZero-tune
abstain
LamRA [8] (CVPR’25) 7B–8B LMM Yes Yes No Yes No
AVIR [30] (MMAsia’25) Frozen LVLM (7B) Adaptive Pages only No Yes No
ViDoRAG [35], VRAG-RL [13] (’25) Agent / RL No (turns) Docs only Iterative No No
RegionRAG [12] (AAAI’26) Region VLM Yes Docs only Doc regions Yes No
Utility-VES [11] (ACL’26) 2.1B Free Yes Yes No Yes No
Region-R1 [28] (ACL’26 Find.) RL Crop VLM No (RL) Yes Query-side Yes No
Progressive [27] (ACL’26 Find.) Curriculum VLM No (2-stage) Yes No Yes No
miniReranker [10] (EMNLP’26 Find.) Sparse VLM Yes Yes No Yes No
EviRank [9] (EMNLP’26) Evidence VLM No (gen.) Yes No Yes No
MCite-RL [14], Doc-CoB [15] (’26) Citation / CoB No (AR) No AR-coupled No No
SieveVL-0.8B (Ours) 0.873B (23.7M) Yes Yes Yes (Ptr) Yes Yes (Null)
Table 1.Capability positioning ofSieveVL-0.8Brelative to closely related 2025–2026 peer-reviewed multimodal
reranking, visual document retrieval, and grounded citation systems (“Find.” denotes ACL/EMNLP Findings).
SieveVL-0.8B uniquely combines sub-billion scale, single-pass non-autoregressive scoring, dual-granularity
candidate reranking and intra-page localization, reader decoupling, and zero-tuning abstention.
where siis the candidate-level support logit indicating whether ciprovides useful evidence for q,
and pi,kis the probability that sub-unit ui,ksupports the answer. At inference time, top- kcandidates
ranked by siare retained (or abstained when max isi<τ), and for region-indexed documents, units
with pi,k≥γ are mapped deterministically back to source pixel coordinates to form a tight crop
passed to a frozen downstream reader R. Crucially, SieveVL-0.8B never generates or paraphrases
citation text; localization selects input indices directly.
3.2 Unified Single-Pass Architecture
Figure 1 illustrates the architecture of SieveVL-0.8B. We build on the post-trained native vision–
language backbone Qwen3.5-0.8B (873,438,784 total parameters, hidden size d=1024) and remove
autoregressive decoding entirely during scoring.
Modality-Aware Serialization without Shortcut LeakageAll inputs share one concise prompt
prefix (“Decide whether the current candidate provides useful evidence for the question. Answer only ‘Yes’
or ‘No’.”) followed by the question and candidate payload. For natural images and document
pages, raw pixels are fed directly withall image titles strippedduring training so the model cannot
exploit lexical title shortcuts instead of visual evidence. For region-indexed documents of size
(W,H), each candidate unit box (x1,y1,x2,y2)is normalized to [0, 1000 ]coordinates and serialized
as<|box_start|>(a,b),(c,d)<|box_end|><M> , where <M>is a single dedicated marker token whose
position indexes uk(unit order is randomly permuted per training step to eliminate positional bias).
Tables serialize cells asheader: value<M>.
Selective Parameter AdaptationFreezing the vision encoder while adapting only language-model
projections limits fine-grained visual discrimination (confirmed in our Round-1 ablation). We there-
fore jointly optimize three parameter groups totaling 23 ,675,394 trainable parameters (2.71% of the
backbone): (i)unfrozen visual.merger (12,588,544 parameters, learning rate 5 ×10−5) to align vi-
sual patch tokens with evidence-relevance semantics; (ii)LoRA adapters[ 16] (r=16,α=32, dropout
0.05, learning rate 1.5 ×10−4; 10,822,656 parameters) across all language-model self-attention, linear-
attention, and MLP projections; and (iii)dual scoring heads(264 ,194 parameters, learning rate
2×10−4).
5

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
Dual-Granularity Inputs
Candidate Pool
𝒞={c1, … , cM}
Image Pages 6 strips
One candidate ci / pass
Multimodal Query
q optional Iq
Region-Indexed
Candidate
ID 42u1,…,uKi
optional
<|box_start|>…
<|box_end|><M>
Indexed source boxesUnified Single-Pass Backbone
Qwen3.5-0.8B
0.873B   ·   d=1024
Vision
EncoderCandidate pixels
visual.merger
12.59M
Query Visual Box / <M>
LM Layers
LM Block
LoRA  r=16
10.82M+
H
Last token   hlast
Markers   {huk}
No Autoregressive Decoding
SieveVL-0.8BDual-Granularity Heads 0.26M total
Candidate Support Head
Linear si
si=wsuphlast+bsup
Yes − No init.   w(0)
sup=eYes−eNo
Bilinear Pointer Head
WQ
128-D
WK
128-D
Unit Bias
wbhuk+bu∙+ σ1/√128 pi,k
∈[0,1]
Indexed units onlyDecoupled Downstream Reading
Top-k Rerank
Images / Pages
Best of 6 strips → bandNull-Cal
max
isi<0
Query-Only
Deterministic
Box Crop
ID 42 ID 42
pi,k≥γ
Band / Tight CroporFrozen 27B
Reader
qwen3.8-27b-fp8q
Final Answer
Training Objectives (Train Only)
ℒmain=ℒlist+0.30ℒbce+0.25ℒcite
ℒcite masked
Null-Cal   ·   virtual anchor s0=0 in ℒnull
Frozen Learnable (23.68M, 2.71%) +Add ∙Scaled Dot σSigmoid hlast huk  (<M>)
Figure 1.Overview ofSieveVL-0.8B. A single non-autoregressive forward pass through Qwen3.5-0.8B (frozen
vision encoder, unfrozen visual.merger , and language-model LoRA) extracts hlastfor the Yes–No-initialized
support head and marker states {huk}for the bilinear pointer head, pruning images, pages, bands, or tight
regions before the decoupled 27B reader.
Support Head with Yes–NoInitializationLet hlast∈Rddenote the final-layer hidden state at the
last non-padding token. Rather than random initialization, we initialize the support linear projection
wsup∈R1×dfrom the difference between the base language-modeling head’s Yes and Notoken
embeddings:
w(0)
sup=e Yes−e No,b(0)
sup=0,s(q,c) =w suphlast+b sup. (2)
This initialization preserves zero-shot discriminative geometry from step 0 (yielding 91.93% Gold@3
on MRAG-Bench even before fine-tuning) and accelerates convergence within a single epoch.
Bilinear Pointer Head for Region GroundingFor region- or cell-indexed candidates, leth uk∈Rd
be the hidden state at the k-th marker token <M>from thesameforward pass. A query-conditioned
bilinear scorer with learned projections WQ,WK∈R128×dand unit bias wb∈R1×dcomputes per-unit
evidence logits:
zk= 
WQhlast⊤ 
WKhuk
√
128+w bhuk+b u,p k=σ(z k). (3)
Conditioning on hlastensures that changing the question over an identical document image im-
mediately shifts attention to the newly queried field, which we validate via paired same-panel
question-switching and counterfactual cropping.
3.3 Grouped Multi-Granularity Training Objectives
We organize training instances into query-grouped mini-batches G, where each group g= (q ,Cg)
withCg={(c j,yj,rj)}m
j=1pairs candidates sharing query q, with candidate support label yj∈ {0, 1}
6

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
and gold unit membershipr j∈ {0, 1}Kjwhenever fine-grained annotations exist.
Main Objective ( SieveVL-0.8B )Within each group containing a verified positive candidate p
alongside native distractors, we optimize a joint loss combining listwise InfoNCE [ 40,41], candidate-
level binary cross-entropy, and granularity-masked region citation loss:
Lmain=L list+λ bceLbce+λ citeLcite, (4)
whereλ bce=0.3,λ cite=0.25, temperatureτ=1.0, and
Llist(g) =−logexp(s p/τ)
∑m
j=1exp(s j/τ), (5)
Lbce(g) =1
mm
∑
j=1BCE 
σ(s j),y j
, (6)
Lcite(g) =1
|Vg|∑
j∈V g1
KjKj
∑
k=1BCE 
σ(z j,k),rj,k
. (7)
HereVgindexes only candidates with verified fine-grained annotations (tables and document regions),
masking Lciteon image-level and passage-level samples so coarse supervision never corrupts pointer
weights. Negative document regions confirmed to contain no supporting field are supervised with
all-zero targetsr j=0.
Null-Anchored Calibration Extension ( SieveVL-0.8B (Null-Cal) )Standard listwise InfoNCE is
shift-invariant: adding any query-dependent offset b(q) to all sjleaves Llistunchanged, weakening
cross-query score calibration when a retrieved pool containsnogold evidence. To study cross-
query calibration directly, we formulate anull-anchored listwise lossby prepending a fixed virtual
abstention anchors 0=0 to every group, yielding extended logits ˜s= (0,s 1, . . . ,s m):
Lnull(g) =

−logexp(s p/τ)
1+∑m
j=1exp(s j/τ), if∑m
j=1yj>0,
log
1+∑m
j=1exp(s j/τ)
, if∑m
j=1yj=0.(8)
For positive-containing groups, Lnulljointly maximizes sp−s jand pushes sp>0. For empty (all-
negative) pools, its gradient concentrates automatically on the highest-scoring distractor, driving
max jsjbelow the universal zero anchor 0. In the Null-Cal variant, we train with λbce=0.5,λcite=
0.35, and adaptive per-row positive unit weighting w+=min( 3.0,Kneg/ max( 1,Kpos))for dense
multi-entity strips (remaining 1.0 ×on 4-unit panels). The full six-stratum granularity-masked
training pipeline and shift-invariant vs. null-anchored logit geometry are illustrated in Appendix C
(Figure C.1).
3.4 Hierarchical Strip-to-Region Inference for Full-Page Documents
Scanned forms often contain 35–105 entities on a full page (e.g., 754 ×1000 in FUNSD), far beyond the
4–14 unit context of localized panels. Feeding all page entities at once degrades zero-shot localization
sharply (0.0323 F1 in our preliminary check). Algorithm 1 resolves this without changing model
weights: a full page is partitioned into S=6 overlapping horizontal layout strips (30% vertical overlap),
every entity intersecting a strip is indexed inside that strip, and the frozen SieveVL-0.8B executes
7

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
Algorithm 1Hierarchical Band-to-Region Pruning with Frozen SieveVL-0.8B
Require: Full document page image Iof size (W,H), OCR/layout boxes B, query q, strips S=6,
overlapρ=0.30, mode∈ {band,tight}, paddingδ=8 px.
1:Partition vertical heightHintoSoverlapping intervals{[y(s)
1,y(s)
2]}S
s=1with overlapρ.
2:fors=1 . . .Sdo
3:Collect entitiesB s⊆ Bwhose vertical center lies in[y(s)
1,y(s)
2]; compute bounding unionB s.
4: Expand Bsto include all boxes intersecting Bs(ensuring zero unindexed text); update Bsand
crop stripI s=Crop(I,B s).
5:Run single forward pass(s(s),p(s))←SieveVL-0.8B(q,I s,Bs).
6:end for
7:Select winning strips⋆=arg max ss(s).
8:ifmode isbandthen
9:returnI s⋆ ▷Band-level crop (∼84.5% visual token reduction)
10:else
11:Select ˆB={b k∈ B s⋆:p(s⋆)
k≥0.5}(fallback: top-2 units if empty).
12:returnTightCrop(I, Union( ˆB),δ)▷Region-level tight crop
13:end if
one non-autoregressive pass per strip to score each strip via its support head while simultaneously
producing sub-band pointer probabilities. Passing the winning strip ( band_crop ) or its pointer-
selected union box ( tight_crop ) to the 27B reader scales fine-grained pruning to arbitrary full-page
forms.
4 Experimental Setup
4.1 Training Corpus and Zero-Leakage Protocol
The main SieveVL-0.8B checkpoint is trained for 1 epoch (395 optimizer steps, 2,080.6 s on one A100
GPU) on 9,430 query groups drawn strictly from official training splits across five sources: MMQA [ 17]
(2,500 en/image + 804 en/table ), WebQA [ 18] (1,851 en/image + 548 en/text ), XFUND zh.train [37]
(1,511 zh/document_region paired panels), Chinese TableQA (1,500 zh/table , downsampled to
prevent table dominance), and T2Ranking [ 42] (716 zh/text ). From the raw 30,965-candidate pool,
the 8B teacher filters native distractors to at most 3 hard negatives per image/text group prior to
training, yielding23,892 effective training candidates(in the Main no_kd run, the KL distillation
weight is set to zero while preserving this hard-negative filtered input). We enforce strict page-
level (SHA-256), template-level, and source-document deduplication against the 583-pair internal
validation split and all evaluation benchmarks (with question-text overlap explicitly audited on
XFUND-zh in Section 5); every natural image has its textual title removed.
For the SieveVL-0.8B (Null-Cal) ablation (813 steps, 6,545.4 s, max length 2,816 tokens), we initialize
from the base backbone, retain the full unfiltered 9,430-group (30,965-candidate) pool, and add 2,300
all-negative empty-pool groups (800 native MMQA distractor pools, 800 CLIP cross-question pools
with mean cosine 0.2542, 400 non-image pools, 300 XFUND strip empty pools) plus 1,200 positive
Chinese XFUND 6-strip groups (4–24 entities/strip) built exclusively from 105 clean train-only pages
disjoint from both v2/validation and XFUND/zh.val . No English document region ever enters
training (exact corpus manifests, hyperparameters, and prompt templates appear in Appendix C,
Figure C.1 and Tables C.2–C.3).
8

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
Benchmark / Venue Granularity Lang. Transfer Frozen Scope Primary Metrics
MRAG-Bench [ 3] (ICLR’25) Image rerank +
abstainEN Zero-shot 1,353 Qs (CLIP Top-5→3) 27B Acc, CI, Gold@3,
MRR
Visual-RAG §5.1 [24]
(SIGIR’26)Same-species rerank EN Zero-shot Full 374 Qs, 98,345 imgs H@1/3/5/10, NDCG,
Rec@10
MP-DocVQA [7]
(ICDAR’23)Multi-page selection EN Zero-shot 238valdocs; 5,019testPage H@1/2, ANLS, Tok
XFUNDzh.val[37]
(ACL’22)Intra-page tight-crop ZH Page held-out 47 pages, 94 paired Qs Cite F1, EM, ANLS, Tok
FUNSDtest[36]
(ICDAR’19)Panel & full-page
cropEN 0-shot
(cross-ling.)42 pages, 84 paired Qs Band H@1, F1, ANLS, Tok
Table 2.Overview of the five peer-reviewed evaluation benchmarks spanning natural-image retrieval, multi-
page visual document selection, and intra-page fine-grained evidence localization. All downstream generation
experiments share the frozen localqwen3.8-27b-fp8reader.
4.2 Peer-Reviewed Benchmarks and Frozen Evaluation Protocols
Table 2 summarizes our five evaluation benchmarks, all published at peer-reviewed venues (full
provenance and published peer-reviewed reference anchors are cataloged in Appendix B (Table B.1)).
Crucially, we testzero-shot transferon MRAG-Bench, Visual-RAG, MP-DocVQA, and English
FUNSD using the exact same 0.873B checkpoint without dataset-specific tuning.
•MRAG-Bench [ 3] (ICLR 2025): All 1,353 official test multiple-choice questions using the
dataset’s native CLIP-retrieved 5-image candidate pool (756 queries contain ≥1 gold image in
the pool; 597 contain none). Every reranker selects Top-3 images without injecting ground-truth
images.
•Visual-RAG §5.1 [ 24] (SIGIR 2026): All 374 official v2 biology attribute questions evaluated
over same-species pools of 152–300 raw iNaturalist 2021 images (98,345 unique images, 98,945
candidate pairs, mean 264.6/query; 373 complete official pools plus 1 documented source
exception on query v2-19 where one negative path is absent from iNat21 train.tar.gz ).
Rerankers re-order CLIP-ViT-L-336 Top-20 candidates under exact SIGIR 2026 Table 2 metrics
(Hit@ k, NDCG@10, Recall@10), supplemented by a 50-question (12,818-image) multi-retriever
(CLIP andQwen3-VL-Embedding-8B ),Null-Cal , and uninterrupted same-GPU timing diagnostic.
•MP-DocVQA [ 7] (ICDAR 2023 / Pattern Recognition): For controlled multi-selector compar-
isons with accessible gold page labels, we deterministically freeze 1 question per unique 4–10
page document from official val(238 distinct documents, 1,459 pages, mean 6.13 pages/doc;
all VLM selectors receive identical 768 px inputs and the 27B reader receives 1024 px inputs).
To verify external generalization at full scale without label access, we additionally evaluate
the exact frozen zero-shot SieveVL-0.8B (Top-2) + 27B pipeline on all 5,019 official hidden test
questions (959 documents, 25,630 question–page pairs, 1–20 pages) via the official ICDAR RRC
Task 4 evaluation server (Appendix A).
•XFUND ( zh.val ) [37] (ACL 2022 Findings): 47 unseen Chinese form pages (94 paired field
questions, zero page or template overlap with training).
•FUNSD ( test ) [36] (ICDARW 2019): Official first-author release ( testing_data , excluding
macOS metadata), yielding 42 eligible English form pages (84 paired questions). We evaluate
both paired panels and uncroppedfull pages (754 ×1000)under zero-shot cross-lingual transfer.
9

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
Method ParamsFull
(%)∆vs. CLIP
(pp, 95% CI)Gold
(756)No-gold
(597)Gold@3
(756) MRRScore
time
Query-Only (no ret.) – 54.99−2.14 ([−4.34,+0.15]) 58.86 50.08 – – –
CLIP Native Order 0.43B 57.13 0.00 64.29 48.07 88.76 0.4141 –
Utility-VES (tl) [11] 2.13B 58.31+1.18 ([−0.29,+2.88]) 65.74 48.91 94.58 0.4553 1028s (1.51×)
Utility-VES (p_true) [11] 2.13B59.20+2.07 ([+0.43,+3.79])66.5349.92 94.58 0.4624 1028s (1.51×)
Qwen3-VL-Reranker-8B 8.77B 57.65+0.52 ([−1.12,+2.19]) 64.95 48.4197.75 0.48282136s (3.13×)
SieveVL-0.8B (+KD) 0.87B 56.76−0.37 ([−1.98,+1.27]) 64.15 47.40 94.05 0.4491 –
SieveVL-0.8B (Null-Cal)†0.87B 58.09+0.96 ([−0.66,+2.60]) 65.48 48.74 93.92 0.4410571s(0.84×)
SieveVL-0.8B (Main) 0.87B 58.98 +1.85([+0.07,+3.67]) 65.21 51.09 92.99 0.4443 683s (1.00×)
Table 3.End-to-end evaluation on MRAG-Bench (full N=1,353, fixed CLIP Top-5 →Top-3) with the frozen
qwen3.8-27b-fp8 reader scored by upstream MRAG-Bench/eval/score.py (zero length-truncated replies; tl
denotes canonical true_logit ). Confidence intervals are 95% paired cluster-bootstrap CIs grouped by query
image;†one normal-stop R4 reply omitting an explicit A–D letter is counted wrong. Gold@3 is computed over
the 756 gold-in-pool queries (703/756 for Main). Wall-clock scoring times span all 6,765 pairs on the same
NVIDIA A100 MIG3g.40gbslice.
4.3 Baselines, Reader Configuration, and Statistical Testing
To ensure peer-reviewed comparability, we exclude unreviewed preprints and compare directly
against: (1)CLIP-ViT-L-336[ 6] (0.43B) andQwen3-VL-Embedding-8B(8.77B); (2)ACL 2026 Utility-
VES[ 11], reproduced verbatim from the official open-source prompts and single-step True /False
logit extraction using Qwen3-VL-2B-Instruct (2.13B, 2.44 ×larger than SieveVL-0.8B), reporting
both its paper-default true_logit score and its softmax-normalized p_true variant; (3)Qwen3-VL-
Reranker-8B(8.77B, 10.04 ×larger, yes–nologit); and (4)Query-Only,All-Pages,Gold Oracle, and
Counterfactual Other-Field Cropbounds. All downstream generation runs use the identical local
qwen3.8-27b-fp8 reader (deterministic decoding, temperature =0.0, thinking disabled), with exact
API-reported image_tokens recorded per request. All timing comparisons are measured on the same
dedicated NVIDIA A100 MIG 3g.40gb slice. Document and form QA answers are evaluated via
strict Exact Match (EM) and Average Normalized Levenshtein Similarity (ANLS) [ 43]. Statistical
significance is assessed via 2,000-replicate paired cluster-bootstrap 95% confidence intervals grouped
by query image ID (MRAG-Bench), document ID (MP-DocVQA), or page ID (FUNSD).
5 Results and Analysis
5.1 Natural-Image RAG Reranking on MRAG-Bench
Table 3 reports full MRAG-Bench results with the 27B reader, while Figure 2(A, B) and Figure 3(A–C)
visualize the same-GPU efficiency–effectiveness frontier, six-axis multi-benchmark capability profile,
nine-scenario accuracy, and stratified no-gold performance.
Three findings stand out. First,SieveVL-0.8B (Main) achieves 58.98% 27B accuracy (798/1,353),
delivering a statistically significant +1.85 pp gain over CLIP native ordering (57.13%, 95% CI [+0.07,
+3.67]; 85 wins vs. 60 losses) and +3.99 pp over Query-Only (54.99%, CI [+1.65,+6.37]). It outperforms
ACL 2026 Utility-VES’s canonical true_logit score by +0.67 pp (58.31%, +9 questions; CI vs. CLIP
crosses zero; paired CI of SieveVL vs. true_logit[− 0.97,+2.33]), surpasses the 10.04 ×larger Qwen3-
VL-Reranker-8B by +1.33 pp (57.65%, +18 questions; paired CI [−0.37,+2.98]), and statistically ties
the 2.44 ×larger softmax-normalized p_true variant (59.20%, 801/1,353; −0.22 pp, 3 questions, paired
CI[−1.91,+1.45]). Second, on identical hardware, SieveVL-0.8B scores all 6,765 pairs in 682.6 s (1.51 ×
faster than Utility-VES 2B at 1,028.4 s and 3.13 ×faster than 8B at 2,136.2 s). Third, the stratified
breakdown in Figure 3(B) and Top-1 hit-change decomposition in Figure 3(C) explain why higher
10

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
ASame-GPU efficiency–effectiveness Pareto frontiers (bubble area ∝ parameters; A100 MIG 3g.40gb)
SieveVL-0.8B (Main) SieveVL-0.8B (Null-Cal) Utility-VES 2B (tl) Utility-VES 2B (p_true) Qwen3-VL-8B (8.77B)
(a1) MRAG-Bench (N = 1,353)
500 1000 1500 2000555657585960
Scoring time (s)27B accuracy (%)CLIP (57.1%)
Query-Only (55.0%)
SieveVL (59.0%)
NC (58.1)
2B-pt (59.2)
2B-tl (58.3)
8B (57.6)(a2) Visual-RAG §5.1 (Full N = 374)
40 80 120 16052566064
Latency (ms / candidate)Hit@5 (%)
CLIP Base (53.5%)
SieveVL (62.6%)
2B-tl (59.9)
8B (64.2)(a3) MP-DocVQA val (238 docs)
100 200 300 4004555657585
Latency (ms / page)Page Hit@1 (%)
CLIP Base (44.1%)
SieveVL (76.5%)
NC (72.3)
2B-tl (74.8)
2B-pt (76.5)
8B (79.0)
BMulti-benchmark capability profile (normalized)
MRAG 27B
(58.98%)
MRAG No-Gold
(51.09%)
Visual-RAG H@5
(62.57%)
MP-Doc H@1
(76.47%)Speed (1/lat)
(1.00×)Param Eff.
(0.87B)
SieveVL-0.8B (0.87B) Utility-VES 2B (tl) Qwen3-VL-8BCVisual-RAG §5.1 full-set summary (N = 374, 98k imgs) & speed
Method (CLIP Top-20) H@1 H@3 H@5 H@10 NDCG Rec@10 ms/cand
CLIP-ViT-L-336 (Base) 24.1 40.1 53.5 65.5 22.2 15.9 —
+ Utility-VES 2B (tl) 36.1 53.7 59.9 69.0 28.3 17.967.6
+ Qwen3-VL-8B (8.77B)40.6 59.4 64.270.131.6 20.2161.6
+ SieveVL-0.8B (Main) 34.2 55.1 62.6 70.6 29.1 19.146.2
Figure 2.Cross-benchmark efficiency–effectiveness synthesis on identical hardware (NVIDIA A100 MIG
3g.40gb ).(A)Same-GPU Pareto frontiers with bubble area proportional to parameter count across (a1) MRAG-
Bench ( N=1,353, 27B accuracy), (a2) full Visual-RAG §5.1 ( N=374, Hit@5), and (a3) zero-shot MP-DocVQA val
(238 docs, Page Hit@1).(B)Normalized six-axis multi-benchmark capability radar (scaled to [0.18, 0.96 ]per axis
relative to baseline-to-frontier bounds; SieveVL-0.8B raw values in parentheses) contrasting accuracy, no-gold
robustness, speed, and parameter efficiency.(C)Full 374-question Visual-RAG §5.1 retrieval summary paired
with uninterrupted same-GPU latency bars:SieveVL-0.8B(0.87B) outperforms the 2.44 ×larger ACL 2026
Utility-VES ( tl) on 5/6 metrics at 1.46 ×–1.65×lower latency than 2B and 3.13 ×–3.57×lower latency than 8B.
retrieval MRR alone does not guarantee higher 27B accuracy: although 8B reaches 97.75% Gold@3, it
still suffers a −1.67 pp distraction drop on the 597 no-gold queries (48.41% vs. 50.08% Query-Only,
comparable to CLIP’s −2.01 pp drop to 48.07%), whereasSieveVL-0.8B reverses CLIP’s −2.01pp
no-gold distraction drop, reaching51.09%( +3.02 pp over CLIP , 95% CI [+0.50,+5.51];+2.68 pp over
8B; and +1.01 pp vs. Query-Only, CI [−2.45,+4.62]) while lifting gold-in-pool accuracy to 65.21%.
The nine-scenario breakdown in Figure 3(A) (full numerical table in Table B.2) localizes this gain
to transformative queries (455 questions), where SieveVL-0.8B leads all methods outright at55.82%
(+3.73 pp over 8B at 52.09%, +3.07 pp over Utility-VES true_logit , and +1.53 pp over p_true ),
ranking first on Temporal (66.44%), Biological (61.76%), and Incomplete (35.29%) while beating 8B
by+7.84 pp onDeformation(54.90% vs. 47.06%).
Upstream Official-Script VerificationEvery arm in Table 3 was scored directly using the official
upstream MRAG-Bench/eval/score.py evaluator after ensuring all 8,093 unique reader requests com-
pleted naturally with finish_reason=stop (zero length-truncated replies across all 1,353 queries;
identical prompt fingerprints, selected images, ordering, and input visual tokens). Only one normal-
stop response in the R4 Null-Cal ablation omitted an explicit A–D option letter and is counted as
11

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
APer-scenario 27B reader accuracy on MRAG-Bench (fixed CLIP Top-5 → Top-3) Original CLIP order SieveVL-0.8B (Main)
02040608027B accuracy (%)Perspective (n = 778)
CLIP 60.2% → SieveVL 62.3%Transformative (n = 455)
CLIP 53.2% → SieveVL 55.8% (leads all)Other (120)
Angle Partial Scope Obstruction+3.7
Temporal+2.7
Deformation+3.9
Biological+3.9
Incomplete OthersAll 1,353 questions
57.13 58.98p = 0.0459
Δ +1.85 pp (85W / 60L)
BStratified accuracy by pool status (no-gold distraction tax) C27B accuracy by Top-1 hit change
4050607027B accuracy (%)Query-Only CLIP Util-2B (tl) 8B Rerank SieveVL-0.8B
Gold in pool (n = 756)58.964.365.7 65.0 65.2
No gold in pool (n = 597)50.148.148.9 48.451.1CLIP: −2.01 pp SieveVL: +1.01 pp
4050607080Top-1 hit gained
n = 180
66.168.9
13 fixes · 8 regr.
Δ +2.78 ppHit status unchanged
n = 1,047
55.0 56.9
63 fixes · 43 regr.
Δ +1.91 ppTop-1 hit lost
n = 126
61.9 61.9
9 fixes · 9 regr.
Δ 0.00 pp
DLeakage-free adaptive abstention risk–coverage frontier (21 points) ECalibration & abstention summary
200 300 400 500 600 7005556575859
Mean reader visual tokens per query27B accuracy (%)CLIP Native (57.13%)
τ = 0 (57.6%)58.98%
SieveVL (Main)
SieveVL (Null-Cal)
Utility-VES 2B (tl)
Qwen3-VL-8BScorer (policy) AUROC AUPRC Always AbstainΔ Tok
SieveVL Main (CV-5) 0.713 0.760 58.98 58.39 −5.3%
SieveVL NC (τ=0, 0-tune) 0.707 0.776 58.09 57.58 −12.5%
SieveVL NC (top3, CV-5) 0.706 0.787 58.09 56.84−14.0%
Utility-VES 2B (tl, CV-5) 0.748 0.815 58.31 57.87−8.0%
Utility-VES 2B (margin) 0.785 0.841 59.20 59.20 0.0%
Qwen3-VL-8B (CV-5) 0.792 0.805 57.65 58.24−27.1%
Figure 3.End-to-end MRAG-Bench panorama on the frozen 27B reader ( N=1,353, fixed CLIP Top-5 →Top-3).
(A)Per-scenario 27B accuracy across all nine official scenarios with 95% paired cluster-bootstrap whiskers
(grouped by query image; 4,000 resamples for per-scenario/stratified bars, 2,000 in Table 3) and two-sided
exact McNemar bracket, highlighting SieveVL-0.8B’s lead on Transformative queries (55.82%).(B)Stratified
accuracy by pool status exposing CLIP’s −2.01 pp no-gold distraction tax and SieveVL-0.8B’s reversal of that
drop (51.09%, +3.02 pp over CLIP , +1.01 pp vs. Query-Only).(C)27B accuracy grouped by Top-1 evidence-hit
change (gained, unchanged, lost).(D)21-point leakage-free adaptive abstention risk–coverage frontier against
mean reader visual tokens.(E)Embedded cross-query calibration and abstention summary under query-image-
disjoint 5-fold CV and zero-tuningτ=0 (zero length truncations; complete table in Table B.4).
incorrect in its 58.09% score (full completion verification and pairwise significance CIs appear in
Table B.3).
5.2 Fine-Grained Same-Species Retrieval on Visual-RAG §5.1
Table 4 and Figure 2(A, C) report zero-shot reranking across thefull 374-question Visual-RAG §5.1
benchmark(98,345 unique iNat21 images, 98,945 candidate pairs, mean 264.6 images/query; Panel A),
together with our 50-question cross-retriever transfer check on Qwen3-VL-Embedding-8B (Panel B;
complete 12-row 50-question CLIP/Emb-8B/ p_true /Null-Cal diagnostic and 4-split verification
appear in Table B.5). On the full 374-question set, our CLIP-ViT-L-336 base closely aligns with the
12

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
A. Full Visual-RAG §5.1 (N=374, 98,345 imgs; CLIP Top-20) and same-GPU latency
Method Params H@1 H@3 H@5 H@10 NDCG@10 Rec@10 ms/cand
CLIP-ViT-L-336 (Base) 0.43B 24.06 40.11 53.48 65.51 22.24 15.92 –
+ Utility-VES (tl) [11] 2.13B 36.10 53.74 59.89 68.98 28.27 17.85 67.6 (1.46×)
+ Qwen3-VL-Reranker-8B 8.77B40.64 59.36 64.1770.0531.57 20.18161.6 (3.50×)
+SieveVL-0.8B (Main) 0.87B 34.22 55.08 62.57 70.59 29.06 19.09 46.2(1.00×)
B. Cross-retriever transfer check (N=50, Qwen3-VL-Emb-8B Top-20; full 50-Q diagnostic in Table B.5)
Qwen3-VL-Emb-8B (Base) 8.77B 14.0 34.0 46.0 58.0 16.61 – –
+ Utility-VES (tl) [11] 2.13B32.044.0 52.0 64.0 23.55 – 67.6
+ Qwen3-VL-Reranker-8B 8.77B32.0 58.0 64.0 68.0 27.76– 161.6
+SieveVL-0.8B (Main) 0.87B 24.0 44.0 58.0 66.0 23.74 – 46.2
Note: Panel A evaluates all 374 official queries (98,945 pairs, binary nDCG normalized by all pool positives; tldenotes
canonical true_logit ); same-GPU timing (ms/cand) is measured uninterrupted on the 1,875-pair MIG timing union. On the
373 complete official pools (excluding v2-19 with 1 absent iNat21 negative), SieveVL-0.8B attains 34.32/55.23/62.47/70.51%
Hit@1/3/5/10, 29.09% NDCG@10, and 19.13% Recall@10 (complete 4-split, p_true , and Null-Cal diagnostics in Table B.5).
Table 4.Zero-shot reranking on the Visual-RAG §5.1 same-species retrieval benchmark: (A) full official 374-
question set (98,345 unique images, mean pool 264.6) with uninterrupted same-GPU latency, and (B) 50-question
cross-retriever transfer onQwen3-VL-Embedding-8B.
published SIGIR 2026 Table 2 anchor (Hit@1/5/10 = 24.06/53.48/65.51%, Recall@10 = 15.92% vs.
published 24.33/53.74/67.65%, 16.70%). Reranking CLIP Top-20 candidates withSieveVL-0.8B
(Main)delivers large, statistically significant gains on every cutoff: Hit@1 rises from 24.06% to34.22%
(+10.16 pp, 95% CI [+5.08,+15.78 ]), Hit@3 from 40.11% to55.08%( +14.97 pp, [+10.16, +20.05 ]),
Hit@5 from 53.48% to62.57%( +9.09 pp, [+4.01,+14.17 ]), Hit@10 from 65.51% to70.59%( +5.08 pp,
[+1.34,+8.56]), NDCG@10 from 22.24% to29.06%( +6.81 pp, [+5.12,+8.79]), and Recall@10 from
15.92% to19.09%(+3.17 pp,[+1.74,+4.67]).
Crucially, scaling from the initial 50-question probe to all 374 official pools reveals a much
stronger sub-billion result:SieveVL-0.8B (0.87B) outperforms the 2.44 ×larger ACL 2026 Utility-VES
true_logit (2.13B) on five of six metrics—Hit@3 (55.08% vs. 53.74%, +1.34 pp), Hit@5 (62.57% vs.
59.89%, +2.67 pp), Hit@10 (70.59% vs. 68.98%, +1.60 pp), NDCG@10 (29.06% vs. 28.27%, +0.79 pp),
and a statistically significant +1.24pp gain in Recall@10(19.09% vs. 17.85%, 95% CI [+0.04,+2.46])—
while narrowing the Hit@1 gap to −1.87 pp (34.22% vs. 36.10%, CI [−6.95,+2.94]crosses zero).
Compared with the 10.04 ×larger Qwen3-VL-Reranker-8B , SieveVL-0.8B edges 8B on Hit@10 (70.59%
vs. 70.05%) and is statistically indistinguishable on Hit@5 ( −1.60 pp, CI [−5.08,+1.60]), while running
1.46×faster than 2B(46.23 vs. 67.63 ms/cand) and3.50 ×faster than 8B(161.64 ms/cand) in uninter-
rupted same-GPU MIG timing. Restricting strictly to the 373 pools without the single missing iNat21
archive path (v2-19) shifts every metric by≤0.14 pp (complete 4-split verification in Table B.5).
We note two honest boundaries on Visual-RAG. First, while SieveVL-0.8B outperforms 2B across
Hit@3, Hit@5, Hit@10, NDCG@10, and Recall@10 on all 374 queries and edges 8B at Hit@10, the
10.04×larger 8B reranker retains a statistically significant +6.42 pp advantage at strict Hit@1 (40.64%
vs. 34.22%, 95% CI [+1.34,+11.50]), reflecting finer species-level visual capacity at 8B scale. Second,
in a supplementary 27B open-ended LLM-as-Judge check on the 50-question diagnostic subset, all
three rerankers trailed CLIP Top-3 (44% CLIP vs. 40% 8B, 34% Utility-VES 2B, 34% SieveVL-0.8B, and
34% Query-Only; 95% CIs ±14–22 pp). Because N=50 open-ended biology QA lacks statistical power,
we treat Visual-RAG §5.1 strictly as a fine-grained retrieval benchmark consistent with the original
SIGIR 2026 Table 2 evaluation [ 24] (full 4-split retrieval breakdown and N=50 QA audit appear in
Tables B.5 and B.6).
13

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
Selector / arm Params H@1 H@2 MRR ms/p ANLS∆All (95% CI) Img Tok (Red.)
All-Pages (4–10p) – – – – – 0.8589 0.00 4,700 (0.0%)
CLIP-ViT-L-336 (Top-1) 0.43B 44.12 63.03 0.6307 27.4 0.5375−32.13 ([−38.3,−25.6]) 758 (−83.9%)
Utility-VES (tl, Top-1) [11] 2.13B 74.79 86.97 0.8460 207.6 0.8482−1.07 ([−5.46,+3.20]) 763 (−83.8%)
Utility-VES (tl, Top-2) [11] 2.13B 74.79 86.97 0.8460 207.6 0.8758+1.69 ([−1.55,+4.91]) 1,525 (−67.6%)
Qwen3-VL-Reranker-8B (Top-1) 8.77B78.99 91.18 0.8738448.30.9040+4.51([+0.37,+8.72]) 766 (−83.7%)
SieveVL-0.8B (Main, Top-1) 0.87B 76.47 84.87 0.8467 125.6 0.8275 −3.14 ([−7.48,+1.23]) 761 (−83.8%)
SieveVL-0.8B (Main, Top-2) 0.87B 76.47 84.87 0.8467 125.6 0.8642 +0.53 ([−2.51,+3.47]) 1,528 (−67.5%)
SieveVL-0.8B (Null-Cal, Top-2) 0.87B 72.27 85.29 0.8273 131.6 0.8714+1.25 ([−1.64,+4.25]) 1,529 (−67.5%)
Gold Page (Oracle) – 100.0 100.0 1.0000 – 0.9490+9.01 ([+4.99,+13.6]) 764 (−83.7%)
Table 5.Zero-shot multi-page document evidence selection and visual-token pruning on MP-DocVQA val
(238 unique 4–10 page documents, 1,459 total pages). All VLM selectors receive identical 768 px inputs on the
same GPU; theqwen3.8-27b-fp8reader receives 1024 px inputs.
5.3 Multi-Page Document Evidence Selection and Pruning on MP-DocVQA
Table 5, Figure 2(A), and Figure 4(A) present zero-shot multi-page document selection across 238
unique 4–10 page documents (1,459 pages). Even though SieveVL-0.8B was never trained on
MP-DocVQA or multi-page English business documents, it reaches76.47% Page Hit@1(182/238)
and0.8467 MRR, outperforming CLIP (44.12% Hit@1) by +32.35 pp and surpassing ACL 2026
Utility-VES official true_logit (74.79% Hit@1, 0.8460 MRR) while running1.65 ×faster(125.61 vs.
207.57 ms/page) and3.57×fasterthan 8B (448.34 ms/page).
Downstream 27B reading reveals a major practical payoff: sending all 4–10 pages consumes
4,700.2 visual tokens (6.02 s/query) and yields 0.8589 ANLS, whereas selecting onlyTop-2 pages with
SieveVL-0.8Bcuts visual tokens by67.5%(to 1,528.2 tokens, 4.92 s) whileexceedingfull-document
ANLS at0.8642( +0.53 pp; Null-Cal reaches0.8714, +1.25 pp). At Top-1, SieveVL-0.8B slashes visual
tokens by83.8%(to 761.0) with 0.8275 ANLS (CI vs. All-Pages crosses zero: [−7.48,+1.23]), vastly
outperforming CLIP Top-1 (0.5375 ANLS). Comparing against Gold Page Oracle (0.9490) and 8B Top-1
(0.9040) confirms that pruning noisy pages both reduces compute and directly relieves distraction
in strong readers. Table B.7 decomposes why SieveVL-0.8B edges Utility-VES true_logit in Page
Hit@1 (76.47% vs. 74.79%) while trailing by 2.07 pp in Top-1 ANLS: on the 27 queries hit only by 0.8B,
Utility-VES still averages 0.6527 ANLS from redundant non-gold pages, whereas on the 23 queries hit
only by 2B, 0.8B averages 0.3758; Top-2 reading resolves this asymmetry.
Official Hidden Test Leaderboard Verification (5,019 Questions)Submitting the exact frozen
zero-shot SieveVL-0.8B (Top-2) + qwen3.8-27b-fp8 pipeline to the official ICDAR RRC MP-DocVQA
Task 4 evaluation server (all 5,019 hidden test questions, 959 documents, 25,630 question–page pairs;
66.68% overall page pruning and 76.64% pruning on ≥3-page documents) yields0.8755 ANLS
(numerically placing#5 overallin our November 26, 2026 server snapshot) and81.83% (4,107/5,019)
Answer-Page Prediction Accuracy. Crucially, Answer-Page Prediction Accuracy is produced strictly
by the frozen 0.873B reranker alone without invoking the 27B reader, surpassing supervised task-
specific models such as Hi-VT5 [ 7] (79.64%) and peer-reviewed adaptive page-retrieval pipelines
such as AVIR-Qwen2.5-VL-7B [ 30] (81.63%), whereas ANLS reflects the complete decoupled 0.8B
+ 27B pipeline. Full leaderboard rankings, per-page-position ANLS trajectories (Pages 0–19), and
comparability caveats are documented in Figure 4(B), Appendix A, and Table B.8.
14

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
Benchmark / Arm Loc. metricEM
(%) ANLSAbst.
(%)Img
TokTok
Red.Area
Red.
A. XFUND-zh (Panel, 47 unseen pages, 94 Qs)
Full Panel – 94.68 0.9635 0.00 158.7 0.0% 0.0%
SieveVL-0.8B (Pred Crop) F1 0.9892(90/94) 90.43 0.9113 5.32 77.9 −50.9% –
Gold Tight-Crop (Oracle) 1.0000 94.68 0.9539 1.06 78.8−50.3% –
Other Tight-Crop (CF) – 0.00 0.0000 96.81 78.8−50.3% –
B. FUNSD-en (Panel, 42 pages, 84 Qs, zero-shot cross-lingual transfer)
Full Panel – 60.71 0.8779 4.76 76.4†0.0% 0.0%
SieveVL-0.8B (Pred Crop) F1 0.9461(70/84) 57.14 0.8398 8.33 76.5†+0.2%†−64.9%
Gold/Other Crop 1.00/– 63.10/0.00 0.8932/0.0000 3.57/94.05 76.5†+0.1%†−67.8%
C. FUNSD-en (Uncropped Full Page,754×1000, 42 pages, 84 Qs, zero-shot)
Full Page (Uncropped) – 61.90 0.8676 2.38 748.4 0.0% 0.0%
SieveVL-0.8B (Band Crop) Band@1 96.43% 57.14 0.8288 4.76 116.1 −84.5% −84.9%
SieveVL-0.8B (Tight Sub-Band) F1 0.4169 28.57 0.4485 40.48 75.6−89.9%−97.6%
Gold/Other Tight-Crop 1.00/– 63.10/0.00 0.8932/0.0000 3.57/94.05 76.5−89.8%−98.7%
†Pre-cropped FUNSD panels ( ∼31k px2) already sit at the qwen3.8-27b-fp8 vision encoder’s min_pixels floor (≈76 tokens);
uncropped full-page evaluation (Panel C) removes this floor and reveals −84.5% real visual-token reduction. CF denotes
counterfactual wrong-field cropping;Null-Calvariants, scorer latencies, and 95% CIs appear in Table B.9.
Table 6.Core intra-page region grounding and evidence-cropped reading withqwen3.8-27b-fp8on XFUND
(zh.val , 94 Qs, page-held-out) and FUNSD ( test , 84 Qs, zero-shot cross-lingual transfer from Chinese-only
region training; full-page evaluation in Panel C operates on dataset OCR/layout entity boxes). Counterfactual
Other Cropyields 0.0% accuracy and>94% abstention across every setting.
5.4Intra-Page Region Grounding, Full-Page Hierarchical Pruning, and Counterfactual Faithful-
ness
Unlike 2B–8B whole-image rerankers, SieveVL-0.8B localizes fine-grained visual evidence inside a
page in the same forward pass. Table 6 and Figure 4(A) summarize core results on Chinese XFUND
(zh.val ) and zero-shot cross-lingual English FUNSD ( test ); full Null-Cal rows, scorer runtimes, 27B
latencies, and 95% confidence intervals are archived in Table B.9.
Held-Out Chinese Grounding (XFUND-zh)On 47 page- and template-disjoint unseen pages (94
paired field questions), SieveVL-0.8B attains 94/94 support accuracy, 90/94 joint exact region-set
match (44/47 pages exact on both questions; 38/38 on common field question texts shared with
Chinese training forms and 52/56 on strictly unseen question texts), and0.9892 Citation F1in 20.75 s.
Feeding only predicted tight crops to the 27B reader cuts real visual tokens by50.9%(158.7 →77.9)
while retaining 90.43% Exact Match ( Null-Cal improves 27B EM to91.49%, 86/94), compared with
94.68% for both Full Panel and Gold Tight-Crop. Counterfactual Other Tight-Crop drops accuracy
to0.00%(96.81% abstention), proving that reader answers depend causally on the localized pixels.
Zero-Shot Cross-Lingual Transfer and Full-Page Pruning (FUNSD-en)Despite zero English region
supervision during training, SieveVL-0.8B achieves 84/84 support accuracy, 70/84 joint exact match,
and0.9461 Citation F1on English FUNSD panels ( Null-Cal improves this to0.9521 F1, 71/84 exact).
Because pre-cropped FUNSD panels average only 31,184 px2, cropping by 64.9% pixel area hits the
27B encoder’s minimum-token floor ( ≈76 tokens). Moving touncropped full pages (754 ×1000,
748.4 visual tokens)eliminates this floor: given page OCR/layout entity boxes, Algorithm 1 selects
the correct layout band containing both key and value boxes on96.43% (81/84)of questions with
SieveVL-0.8B, slashing real 27B visual tokens by84.5%(748.4 →116.1, reader latency 1.106 →0.888 s)
while holding 27B ANLS at0.8288(CI vs. Full Page [−8.78,+0.73], statistically indistinguishable
15

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
AMulti-scale visual-token pruning vs. frozen 27B reader fidelity (real tokens & counterfactual leakage)
XFUND-zh (Panel → Tight Crop)
−50.9% real tokens · 0.0% CF leak
025507510027B EM (%)94.7
159 tok
Full
Panel90.4
−50.9%
SieveVL
Main91.5
−50.8%
NC
Crop94.7
−50.3%
Gold
Tight0.0
0% leak
Other
(CF)MP-DocVQA val (4–10p → Top-k)
−67.5% Top-2 (> All) · −83.8% Top-1
025507510027B ANLS (×100)85.9
4700 tok
All
Pages53.8
−83.9%
CLIP
Top-187.6
−67.6%
Util-2B
Top-286.4
−67.5%
SieveVL
Top-287.1
−67.5%
NC
Top-282.8
−83.8%
SieveVL
Top-1FUNSD-en Full Page (Zero-Shot)
−84.5% Band Crop · 96.4% Band Hit@1
025507510027B ANLS (×100)86.8
748 tok
Full
Page82.9
−84.5%
SieveVL
Band82.9
−84.6%
NC
Band53.5
−89.9%
NC
Tight89.3
−89.8%
Gold
Tight0.0
0% leak
Other
(CF)
BMP-DocVQA hidden test (N = 5,019): ANLS by page depth (P0–P19) RRC Top-5 & Published SOTA
0.50.60.70.80.91.0Server ANLSP18: 0.885 (#1 of Top-5)
P11: 0.840 (Zero-Shot)#1 PEREA #2 RealDoc #3 INF #4 AVIR-7B #5 SieveVL-0.8B (Ours)
Ours .93
P0.85
P1.84
P2.82
P3.77
P4.82
P5.74
P6.82
P7.83
P8.69
P9.73
P10.84
P11.72
P12.73
P13.65
P14.61
P15.72
P16.69
P17.88
P18.68
P19# System (RRC / Venue) ANLS Page% FT
1 PEREA DocAnalyst 0.906 86.6 Unk.
2 RealDoc-PageTree 0.882 82.5 Sup.
3 INF-InfoExtractor 0.880 51.1 Sup.
4 AVIR-Qwen2.5-7B 0.876 81.6 Frz.
5 SieveVL-0.8B + 27B 0.876 81.8 0-Shot
-- DocVLM (CVPR'25) 0.845 -- MT/0S
-- Docopilot (CVPR'25) 0.813 -- Sup.
CWeak (4B) vs. strong (27B) reader scaling DTraining evolution & negative ablations (config matrix + Δ bars)
Qwen3.5-4B reader qwen3.8-27b-fp8 reader
45505560MRAG-Bench acc. (%)47.955.0
Query
Only48.357.1
CLIP
Native49.356.8
SieveVL
(+KD)48.657.6
Rerank
8B49.559.0
SieveVL
(Main)Variant Mrg List NoTtl Mod 27B / 4BΔ Visual-RAG AUC vs 0-Shot (pp)
Zero-Shot (Yes−No) – – – — — / 49.2 73.6% base
R1 Joint (frozen) – – – BCE — / 48.1 -3.2
R2 Main (SieveVL) ✓✓✓Main 59.0 / 49.5 +4.5
R2 +KD (8B neg.) ✓✓✓+KD 56.8 / 49.3 +4.4 (−2.2 27B)
R3 Cross-HN (neg.) ✓✓✓CHN — / 48.7 +3.5 (−6.7 Tbl)
R4 Null-Cal (s₀=0) ✓✓✓s₀=0 58.1 / — Val Doc: 100% / 1.00 F1
-4 -2 0 +2 +4
Figure 4.Document pruning, official hidden-test deep-page scaling, reader transfer, and ablation synthesis.
(A)Multi-scale visual-token compression vs. frozen 27B reader fidelity (95% paired cluster-bootstrap whiskers
vs. uncropped input for all logged CIs; XFUND-zh NC Crop omits a whisker as no paired CI was recorded)
across XFUND-zh ( −50.9% tokens), MP-DocVQA ( −67.5% at Top-2 exceeding All-Pages; −83.8% at Top-1),
and zero-shot full-page English FUNSD ( −84.5% real tokens, 0.0% counterfactual leakage).(B)Official ICDAR
RRC MP-DocVQA Task 4 hidden test ( N=5,019, snapshot 2026-11-26) server-verified ANLS across page depths
P0–P19 with heatmap strip and Top-5 / published SOTA summary (66.7% overall page pruning; 81.83% isolated
0.873B Top-1 Page Acc.; full matrix in Table B.8).(C)Weak ( Qwen3.5-4B ) vs. strong ( qwen3.8-27b-fp8 ) reader
scaling on MRAG-Bench.(D)Training evolution and retained negative ablation matrix with ∆Visual-RAG
AUC bars ( Mrg: unfrozen visual.merger ;List : grouped InfoNCE; NoTtl : stripped image titles; R2 +KD drops
27B accuracy by−2.22 pp; full 10-row table in Table C.1).
16

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
from full-page reading; Gold Tight-Crop achieves 0.8932, +2.56 pp over full page). Sub-band tight
cropping inside 15-entity full-width English strips remains weaker (0.4485 ANLS for Main, improved
by+8.69 pp to 0.5354 with Null-Cal after adding Chinese training strips), establishing band-level
pruning as the optimal zero-shot full-page operating point (complete Null-Cal rows, scorer runtimes,
27B latencies, and 95% CIs appear in Table B.9).
5.5 Cross-Query Calibration and Leakage-Free Adaptive Abstention
Figure 3(D, E) (with complete numerical metrics archived in Table B.4) evaluates whether confidence-
based abstention (falling back to Query-Only when max isi<τ) improves the accuracy–visual-token
trade-off on MRAG-Bench without test-set leakage.
The comparison exposes a clear structural distinction across model scales and objectives:
•High retrieval utility raises the abstention bar.With complete zero-truncation decoding,
SieveVL-0.8B outperforms Query-Only by+3.99 pp (58.98% vs. 54.99%) and already exceeds
Query-Only on no-gold pools (51.09% vs. 50.08%). Consequently, falling back to Query-Only
trades modest accuracy for visual-token savings: unnormalized ACL 2026 true_logit drops
−0.44 pp under 5-fold CV (58.31% →57.87%, −8.0% tokens), while margin selects 0% abstention
(preserving 59.20%).
•Null-anchored calibration enables zero-tuning abstention and strong low-coverage precision.
SieveVL-0.8B (Null-Cal) abstains directly at τ=0 without any validation tuning, cutting 12.5%
of visual tokens (16.6% abstention) at 57.58% accuracy ( −0.52 pp vs. always-retrieve; still
+0.44 pp above CLIP , CI [−1.26,+2.19]). At just 25% retrieval coverage ( −56.8% visual tokens,
Figure 3(D)), Null-Cal already reaches 57.06%, essentially matching full CLIP retrieval (57.13%)
at less than half the visual tokens; meanwhile, Main SieveVL-0.8B retains 58.76% at 90% coverage
(−6.9% tokens) and 58.54% at 85% coverage (−10.5% tokens).
•Honest 0.8B vs. 8B calibration gap.Under strict 5-fold CV , 8B’s higher gold-in-pool AUROC
(0.7915 vs. 0.7127/0.7065 for 0.8B) makes it the only scorer to improve over its own always-
retrieve baseline (57.65% →58.24%, +0.59 pp, −27.1% tokens; Pareto peak 58.54% at 60%
coverage, −30.1% tokens)—yet even 8B’s best Pareto peak (58.54%) remains below SieveVL-0.8B
(Main)’s always-retrieve accuracy (58.98%). Adding off-topic empty training pools (mean CLIP
cosine 0.2542) raised 0.8B AUPRC (0.7597 →0.7759, top3 0.7866) without lifting AUROC toward
8B, because MRAG-Bench no-gold pools consist of fine-grained same-category distractors rather
than off-topic negatives.
5.6 Training Evolution, Retained Negative Ablations, and Reader Scaling
Figure 4(C, D) traces every design choice from zero-shot initialization through four training rounds
across a weak ( Qwen3.5-4B ) and strong ( qwen3.8-27b-fp8 ) reader, alongside the 583-pair five-stratum
internal validation split (complete 10-row numerical summary in Table C.1; per-stratum internal
validation in Table C.2).
Three ablation lessons directly inform practical system design:
1.Unfreezing visual.merger , stripping image titles, and grouped listwise training are essential.
Moving from Round 1 (frozen visual merger, pairwise BCE, table-heavy mix) to Round 2
(SieveVL-0.8B ) raises MRAG 4B accuracy from 48.12% to 49.52% and boosts Visual-RAG 12-
image Pair AUC from 0.7045 to 0.7813 ( +7.68 pp), while reaching 100% pair accuracy on four of
five internal strata (zh/text: 95.56%, Brier 0.0031–0.0440).
17

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
2.Distilling 8B logits (+KD) improves ranking metrics but hurts downstream 27B accuracy.
Adding KL distillation from Qwen3-VL-Reranker-8B raises MRAG Gold@3 (92.99% →94.05%)
and MRR (0.4443 →0.4491), yet significantly drops 27B end-to-end accuracy from 58.98%
to 56.76% ( −2.22 pp, 95% CI [−3.67,−0.81], falling below CLIP at 57.13%), inheriting the 8B
teacher’s higher distraction on no-gold pools (47.40% vs. 51.09%).
3.Replacing native hard negatives with weak cross-corpus negatives ( Cross-HN ) degrades all
tasks.Substituting one native distractor with two embedding-mined cross-corpus negatives
(mean cosine 0.5256 over 8,791 training images) lowers MRAG 4B accuracy (49.52% →48.71%),
Visual-RAG Hit@3 (66.0% →60.0%), and internal table exactness (82.95% →76.30%). Native
in-query distractors must be preserved intact.
5.7 Qualitative End-to-End Walkthrough on Real Benchmarks
Figure 5 traces two unmodified benchmark instances end-to-end through the frozen SieveVL-0.8B
checkpoint and the decoupled qwen3.8-27b-fp8 reader, illustrating both granularities in practice.
On MRAG-Bench test case #124 ( Biological , Figure 5(a)), CLIP places the sole gold image at rank 5
(outside its Top-3), causing both Query-Only andCLIP Top-3 to predict the wrong option ( C); SieveVL-
0.8B assigns the gold image the highest support logit ( +1.47 vs. +0.42– +0.99), promoting it from
rank 5 to rank 1 so the 27B reader answers Dcorrectly. On uncropped zero-shot English FUNSD test
form 86263525 (780×1000, 744 image tokens; Figure 5(b)), hierarchical band selection isolates Band 0
(96 tokens, −87.1%) and sub-band pointer crops prune inputs further to 72 and 84 tokens ( −90.3%
and−88.7%) while yielding exact answers ( 141 and SCIENCE & TECHNOLOGY ); paired same-page
pointer diagnostics confirm sharp query-conditioned shifts across regions R1–R4, and counterfactual
cross-field cropping producesUNANSWERABLE(0.0% leakage).
6 Discussion, Limitations, and Conclusion
6.1 Scope Boundaries and Limitations
To maintain strict evidence boundaries, we highlight five limitations of the present study:
1.Second-stage reranker, not an ANN replacement.SieveVL-0.8B is designed to rerank coarse
candidate sets (Top-5 to Top-20 images, 4–10 document pages, or 6 layout strips). Exhaustively
scanning a 1,728-image corpus in an earlier probe incurred 55.9 s P95 latency, confirming that
dense indexing remains necessary for first-stage recall.
2.Cross-query calibration capacity.While SieveVL-0.8B excels at within-query MRAG-Bench
reranking (58.98%) and Null-Cal enables zero-tuning τ=0 abstention, 0.8B gold-in-pool AU-
ROC plateaus near 0.71 versus 0.79 for 8B. Closing this gap likely requires mining fine-grained
same-category empty-pool negatives rather than generic cross-question pools.
3.Vision-encoder min_pixels floor and dense sub-band grounding.Visual-token savings ma-
terialize only when source images exceed the reader’s minimum token floor (76 tokens on
qwen3.8-27b-fp8 ), as shown by comparing FUNSD panels (31k px2, 0% token drop despite
−64.9% area) against full FUNSD pages (764k px2,−84.5% real tokens). Inside dense 15-entity
zero-shot English strips, sub-band tight cropping still trails band cropping (0.4485 Main / 0.5354
Null-Cal vs. 0.8288 ANLS), and our full-page FUNSD evaluation relies on dataset-provided
OCR/layout entity boxes with serial scorer and reader timings logged separately; integrating
automated layout detectors and measuring end-to-end concurrent pipeline latency remain
natural next steps.
18

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
(a) Candidate-level evidence reranking MRAG-Bench · Biological · #124
(b) Hierarchical strip selection and question-conditioned grounding FUNSD test · Form 86263525
Query image and question
“Among the listed characteristics, which one
is least likely to occur to this fruit following
oxidation?”
Candidate pool in original CLIP order
#1
 #2
 #3
 #4
 #5 · GoldFrozen SieveVL-0.8B
Support head · candidate logits
#1 +0.97
#2 +0.99
#3 +0.98
#4 +0.42
#5 +1.47
Gold rank #5 → #1Frozen 27B reader
qwen3.8-27b-fp8
Query only C
CLIP Top-3 #1, #2, #3 C
“White mold starts to grow …”
SieveVL Top-3 #5, #2, #3 D
“… a green-bluish color.”
Full-page input
780 × 1000 · 744 img tok
0
1
2
3
4
5
6 windows · 30% overlap
q1COST CENTER NUMBER?
q2DEPARTMENT NAME?Frozen SieveVL-0.8B Zero-shot EN · one pass per stripFrozen 27B reader qwen3.8-27b-fp8
1 Support head
Band 0 · first of 6 by score
515 × 178 · 96 tok (−87.1%)2 Bilinear pointer
q1311 × 36 · 72 tok (−90.3%)
q2434 × 36 · 84 tok (−88.7%)
q1  +  tight crop EM = 1
“141”
q2  +  tight crop EM = 1
“SCIENCE & TECHNOLOGY”
Paired pointer diagnostic · separate four-region input
Same pixels, two questions
R1 R2
R3 R4R1 R2 R3 R4
q10.020 0.002 0.990 0.986
q20.980 0.995 0.001 0.001Counterfactual · other tight crop
q1  +  department field from q 2
“UNANSWERABLE”
Wrong-field control · all 84 questions
0 / 84 gold answers recovered (0.0%)
Figure 5.End-to-end real-data walkthrough through frozenSieveVL-0.8Band the decoupled 27B reader
(qwen3.8-27b-fp8 ).(a)Candidate-level reranking on MRAG-Bench case #124 ( Biological ): SieveVL-0.8B
elevates the sole gold image from CLIP rank 5 to rank 1 ( +1.47 support logit), flipping the 27B reader from
incorrect ( Cunder both Query-Only and CLIP Top-3 ) to correct ( D).(b)Zero-shot intra-page hierarchical
pruning and causal verification on FUNSD test form 86263525 : support scoring selects Band 0 (744→96
image tokens), pointer cropping trims to 72 and 84 tokens with exact answers (“141” and “SCIENCE &
TECHNOLOGY”), paired four-region diagnostics ( R1–R4) shift cleanly with the query, and counterfactual
cross-field cropping yields “UNANSWERABLE”.
4.Visual-RAG open-ended QA power.While our Visual-RAG §5.1 retrieval evaluation now
spans all 374 official questions (98,345 unique images; 373 complete official pools plus one
missing iNat21 source path on v2-19 ), full-set 374-question end-to-end open-ended QA remains
future work beyond our 50-question diagnostic audit.
5.Single-reader focus for primary tables.Although Figure 4(C) (Table C.1) validates consistent
gains across both 4B and 27B readers on MRAG-Bench (with all 27B responses completing
cleanly at finish_reason=stop and verified by upstream score.py ), extending downstream
pruning evaluations to additional closed- and open-weight MLLM families is a natural next
step.
6.2 Conclusion
We introducedSieveVL-0.8B, a unified 0.873B vision–language evidence reranker and localizer that
operates in a single non-autoregressive forward pass ahead of decoupled strong multimodal readers.
By combining unfrozen visual-merger adaptation, language-model LoRA, Yes–No-initialized support
scoring, and a marker-indexed bilinear pointer head under a balanced six-stratum grouped objective,
one frozen sub-billion checkpoint spans natural-image RAG, multi-page visual documents, and
zero-shot cross-lingual scanned forms. Across five peer-reviewed benchmarks with a frozen 27B
19

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
reader, SieveVL-0.8B outperforms a 2.44 ×larger ACL 2026 canonical utility reranker (58.31%) and
a 10.04 ×larger 8B reranker (57.65%) on MRAG-Bench (58.98%, +1.85 pp over CLIP , 1.51 ×–3.13×
faster, while statistically tying the 2B p_true variant at 59.20%), surpasses the 2B baseline across all
374 Visual-RAG §5.1 retrieval pools (62.57% vs. 59.89% Hit@5; 19.09% vs. 17.85% Recall@10) and
zero-shot MP-DocVQA Page Hit@1 (76.47%, 1.65 ×faster), and cuts 50.9%–84.5% of real 27B visual
tokens across XFUND, MP-DocVQA, and full-page FUNSD with verified counterfactual faithfulness
(0.0% leakage). On the official 5,019-question MP-DocVQA hidden test server (2026-11-26 snapshot),
the exact same frozen zero-shot Top-2 pipeline achieves 0.8755 ANLS (numerically placing #5 overall)
and 81.83% isolated 0.873B page accuracy while pruning 66.68% of pages. These results demonstrate
that compact, dual-granularity evidence sieving is a practical and modular alternative to scaling
monolithic rerankers or feeding unpruned visual context to strong multimodal generators.
Reproducibility and Acknowledgements
All evaluation benchmarks (MRAG-Bench, Visual-RAG, MP-DocVQA, XFUND, and FUNSD) and
base pretrained weights are publicly available from their original sources. Training manifests, evalua-
tion scripts, and per-query audit receipts will be released upon publication. This work was supported
by local high-performance GPU computing infrastructure.
References
[1]Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman
Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, Sebastian Riedel, and
Douwe Kiela. Retrieval-augmented generation for knowledge-intensive NLP tasks. InAdvances
in Neural Information Processing Systems (NeurIPS), volume 33, pages 9459–9474, 2020.
[2]Wenhu Chen, Hexiang Hu, Xi Chen, Pat Verga, and William W. Cohen. MuRAG: Multimodal
retrieval-augmented generator for open question answering over images and text. InProceedings
of the 2022 Conference on Empirical Methods in Natural Language Processing (EMNLP), pages 5558–
5570, 2022.
[3]Wenbo Hu, Jia-Chen Gu, Zi-Yi Dou, Mohsen Fayyaz, Pan Lu, Kai-Wei Chang, and Nanyun
Peng. MRAG-Bench: Vision-centric evaluation for retrieval-augmented multimodal models.
InProceedings of the Thirteenth International Conference on Learning Representations (ICLR), pages
95558–95581, 2025.
[4]Zafar Ali, Yi Huang, Asad Khan, Guilin Qi, Yuxin Zhang, Junlan Feng, Chao Deng, and Pavlos
Kefalas. Pythia-RAG: Retrieval-augmented generation over a unified multimodal knowledge
graph for enhanced QA.Knowledge-Based Systems, 335:115200, 2026. doi: 10.1016/j.knosys.2025.
115200.
[5]Zihao Zhang, Shuwen Yang, Xingjiao Wu, Jiabao Zhao, Qin Chen, Jing Yang, and Liang He.
ACRA: An adaptive chain retrieval architecture for multi-modal knowledge-augmented visual
question answering.Knowledge-Based Systems, 334:115136, 2026. doi: 10.1016/j.knosys.2025.1151
36.
[6]Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal,
Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, and Ilya Sutskever.
Learning transferable visual models from natural language supervision. InProceedings of the 38th
International Conference on Machine Learning (ICML), volume 139, pages 8748–8763, 2021.
20

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
[7]Rubèn Tito, Dimosthenis Karatzas, and Ernest Valveny. Hierarchical multimodal transformers
for multipage DocVQA.Pattern Recognition, 144:109834, 2023.
[8]Yikun Liu, Yajie Zhang, Jiayin Cai, Xiaolong Jiang, Yao Hu, Jiangchao Yao, Yanfeng Wang, and
Weidi Xie. LamRA: Large multimodal model as your advanced retrieval assistant. InProceedings
of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 4015–4025,
2025.
[9]Enjun Du, Siyi Liu, Zirong Chen, Xinyu Zuo, Jinwen Luo, Ruiwen Tao, Lisheng Duan, Haijin
Liang, Jin Ma, Junfu Pu, and Yongqi Zhang. EviRank: Structured relevance evidence for
multimodal image re-ranking. InProceedings of the 2026 Conference on Empirical Methods in Natural
Language Processing (EMNLP), pages 7640–7666, 2026. doi: 10.18653/2026.emnlp-main.332.
[10] Yingqi Fan, Xuan Lu, Anhao Zhao, Junlong Tong, Ping Nie, Kai Zou, Yunpu Ma, Wei Zhang,
and Xiaoyu Shen. miniReranker: Efficient multimodal reranking through visual cache reuse
and interaction sparsity. InFindings of the Association for Computational Linguistics: EMNLP 2026,
pages 39488–39505, 2026. doi: 10.18653/2026.findings-emnlp.1849.
[11] Weiqing Luo, Zongye Hu, Xiao Wang, Zhiyuan Yu, Haofeng Zhang, and Ziyi Huang. Utility-
oriented visual evidence selection for multimodal retrieval-augmented generation. InProceedings
of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers),
pages 35091–35124, 2026. doi: 10.18653/v1/2026.acl-long.1620.
[12] Yinglu Li, Zhiying Lu, Zhihang Liu, Yiwei Sun, Chuanbin Liu, and Hongtao Xie. RegionRAG:
Region-level retrieval-augmented generation for visual document understanding. InProceedings
of the AAAI Conference on Artificial Intelligence (AAAI), volume 40, pages 6662–6670, 2026. doi:
10.1609/aaai.v40i8.37597.
[13] Qiuchen Wang, Ruixue Ding, Yu Zeng, Zehui Chen, Lin Chen, Shihang Wang, Pengjun Xie, Fei
Huang, and Feng Zhao. VRAG-RL: Empower vision-perception-based RAG for visually rich
information understanding via iterative reasoning with reinforcement learning. InAdvances in
Neural Information Processing Systems (NeurIPS), volume 38, pages 63692–63719, 2025.
[14] Suifeng Zhao, Zida Liu, Xinyu Lei, Lei Sun, Jun Gao, and Sujian Li. MCite-RL: Towards reliable
multimodal RAG via citation-enhanced agentic reinforcement learning. InProceedings of the 2026
Conference on Empirical Methods in Natural Language Processing (EMNLP), pages 32172–32187, 2026.
doi: 10.18653/2026.emnlp-main.1408.
[15] Ye Mo, Kai Ye, Xianwei Mao, Zirui Shao, Gang Huang, Bo Zhang, Hangdi Xing, Kehan Chen,
Zhou Huan, Zixu Yan, Jiajun Bu, and Sheng Zhou. Doc-CoB: Enhancing document understanding
with visual chain-of-boxes reasoning. InFindings of the Association for Computational Linguistics:
EMNLP 2026, pages 18744–18761, 2026. doi: 10.18653/2026.findings-emnlp.887.
[16] Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang,
and Weizhu Chen. LoRA: Low-rank adaptation of large language models. InProceedings of the
Tenth International Conference on Learning Representations (ICLR), 2022.
[17] Alon Talmor, Ori Yoran, Amnon Catav, Dan Lahav, Yizhong Wang, Akari Asai, Gabriel Ilharco,
Hannaneh Hajishirzi, and Jonathan Berant. MultiModalQA: Complex question answering
over text, tables and images. InProceedings of the Ninth International Conference on Learning
Representations (ICLR), 2021.
[18] Yingshan Chang, Mridu Narang, Hisami Suzuki, Guihong Cao, Jianfeng Gao, and Yonatan Bisk.
WebQA: Multihop and multimodal QA. InProceedings of the IEEE/CVF Conference on Computer
Vision and Pattern Recognition (CVPR), pages 16495–16504, 2022.
21

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
[19] Weina Zhang, Junsheng Huang, Zhongqin Bi, and Baonan Wang. Flow-RAG: Retrieval-
augmented generation for knowledge graph question answering via gated flow propagation.
Knowledge-Based Systems, 348:116400, 2026. doi: 10.1016/j.knosys.2026.116400.
[20] Shuwen Yang, Anran Wu, Xingjiao Wu, Jiabao Zhao, Linlin Wang, and Liang He. Evidence-
chain-driven multimodal retrieval question answering.Knowledge-Based Systems, 348:116358,
2026. doi: 10.1016/j.knosys.2026.116358.
[21] Hyeonki Jeong, Taehyeong Kim, Wooseok Shin, and Sung Won Han. HiLINK: Hierarchical
linking of context-aware knowledge prediction and prompt tuning for bilingual knowledge-
based visual question answering.Knowledge-Based Systems, 319:113556, 2025. doi: 10.1016/j.knos
ys.2025.113556.
[22] Souvik Chowdhury and Badal Soni. R-VQA: A robust visual question answering model.
Knowledge-Based Systems, 309:112827, 2025. doi: 10.1016/j.knosys.2024.112827.
[23] Shu-Juan Peng, Xueting Jiang, Xin Liu, Ji-Xiang Du, and Jianjia Cao. LPGOH: Label-prototype
guided online hashing for efficient cross-modal retrieval.Knowledge-Based Systems, 327:114159,
2025. doi: 10.1016/j.knosys.2025.114159.
[24] Yin Wu, Quanyu Long, Jing Li, Jianfei Yu, and Wenya Wang. Visual-RAG: Benchmarking text-to-
image retrieval augmented generation for visual knowledge intensive queries. InProceedings of
the 49th International ACM SIGIR Conference on Research and Development in Information Retrieval
(SIGIR), pages 3473–3480, 2026. doi: 10.1145/3805712.3808615.
[25] Weizhe Lin, Jingbiao Mei, Jinghong Chen, and Bill Byrne. PreFLMR: Scaling up fine-grained
late-interaction multi-modal retrievers. InProceedings of the 62nd Annual Meeting of the Association
for Computational Linguistics (Volume 1: Long Papers), pages 5294–5316, 2024. doi: 10.18653/v1/20
24.acl-long.289.
[26] Manuel Faysse, Hugues Sibille, Tony Wu, Bilel Omrani, Gautier Viaud, Céline Hudelot, and
Pierre Colombo. ColPali: Efficient document retrieval with vision language models. InProceedings
of the Thirteenth International Conference on Learning Representations (ICLR), 2025.
[27] Zhu Min, Yanchao Hao, Jian Liu, Shizhu He, and Xi Chen. Progressive re-ranking for multimodal
retrieval-augmented generation via curriculum learning. InFindings of the Association for Compu-
tational Linguistics: ACL 2026, pages 41135–41147, 2026. doi: 10.18653/v1/2026.findings-acl.2045.
[28] Chan-Wei Hu and Zhengzhong Tu. Region-R1: Reinforcing query-side region cropping for
multi-modal re-ranking. InFindings of the Association for Computational Linguistics: ACL 2026,
pages 10492–10505, 2026. doi: 10.18653/v1/2026.findings-acl.510.
[29] Yupan Huang, Tengchao Lv, Lei Cui, Yutong Lu, and Furu Wei. LayoutLMv3: Pre-training for
document AI with unified text and image masking. InProceedings of the 30th ACM International
Conference on Multimedia (ACM MM), pages 4083–4091, 2022. doi: 10.1145/3503161.3548112.
[30] Zongmin Li, Yachuan Li, Lei Kang, Dimosthenis Karatzas, and Wenkang Ma. AVIR: Adaptive
visual in-document retrieval for efficient multi-page document question answering. InProceedings
of the 7th ACM International Conference on Multimedia in Asia (MMAsia), pages 1–7, 2025. doi:
10.1145/3743093.3771020.
[31] Ryota Tanaka, Taichi Iki, Taku Hasegawa, Kyosuke Nishida, Kuniko Saito, and Jun Suzuki.
VDocRAG: Retrieval-augmented generation over visually-rich documents. InProceedings of the
IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 24827–24837, 2025.
[32] Anwen Hu, Haiyang Xu, Liang Zhang, Jiabo Ye, Ming Yan, Ji Zhang, Qin Jin, Fei Huang, and
Jingren Zhou. mPLUG-DocOwl2: High-resolution compressing for OCR-free multi-page docu-
22

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
ment understanding. InProceedings of the 63rd Annual Meeting of the Association for Computational
Linguistics (Volume 1: Long Papers), pages 5817–5834, 2025. doi: 10.18653/v1/2025.acl-long.291.
[33] Yuchen Duan, Zhe Chen, Yusong Hu, Weiyun Wang, Shenglong Ye, Botian Shi, Lewei Lu, Qibin
Hou, Tong Lu, Hongsheng Li, Jifeng Dai, and Wenhai Wang. Docopilot: Improving multimodal
models for document-level understanding. InProceedings of the IEEE/CVF Conference on Computer
Vision and Pattern Recognition (CVPR), pages 4026–4037, 2025.
[34] Mor Shpigel Nacson, Aviad Aberdam, Roy Ganz, Elad Ben Avraham, Alona Golts, Yair Kitten-
plon, Shai Mazor, and Ron Litman. DocVLM: Make your VLM an efficient reader. InProceedings
of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 29005–29015,
2025.
[35] Qiuchen Wang, Ruixue Ding, Zehui Chen, Weiqi Wu, Shihang Wang, Pengjun Xie, and Feng Zhao.
ViDoRAG: Visual document retrieval-augmented generation via dynamic iterative reasoning
agents. InProceedings of the 2025 Conference on Empirical Methods in Natural Language Processing
(EMNLP), pages 9113–9134, 2025. doi: 10.18653/v1/2025.emnlp-main.464.
[36] Guillaume Jaume, Hazim Kemal Ekenel, and Jean-Philippe Thiran. FUNSD: A dataset for form
understanding in noisy scanned documents. InProceedings of the 2nd International Workshop on
Open Services and Tools for Document Analysis (OST, ICDARW), pages 1–6, 2019.
[37] Yiheng Xu, Tengchao Lv, Lei Cui, Guoxin Wang, Yijuan Lu, Dinei Florencio, Cha Zhang, and
Furu Wei. XFUND: A benchmark dataset for multilingual visually rich form understanding. In
Findings of the Association for Computational Linguistics: ACL 2022, pages 3214–3224, 2022.
[38] Akari Asai, Zeqiu Wu, Yizhong Wang, Avirup Sil, and Hannaneh Hajishirzi. Self-RAG: Learning
to retrieve, generate, and critique through self-reflection. InProceedings of the Twelfth International
Conference on Learning Representations (ICLR), pages 9112–9141, 2024.
[39] Chuan Guo, Geoff Pleiss, Yu Sun, and Kilian Q. Weinberger. On calibration of modern neural
networks. InProceedings of the 34th International Conference on Machine Learning (ICML), volume 70,
pages 1321–1330, 2017.
[40] Zhe Cao, Tao Qin, Tie-Yan Liu, Ming-Feng Tsai, and Hang Li. Learning to rank: From pairwise
approach to listwise approach. InProceedings of the 24th International Conference on Machine
Learning (ICML), pages 129–136, 2007.
[41] Aaron van den Oord, Yazhe Li, and Oriol Vinyals. Representation learning with contrastive
predictive coding.arXiv preprint arXiv:1807.03748, 2018.
[42] Xiaohui Xie, Qian Dong, Bingning Wang, Feiyang Lv, Ting Yao, Weinan Gan, Zhijing Wu,
Xiangsheng Li, Haitao Li, Yiqun Liu, and Jin Ma. T2Ranking: A large-scale Chinese benchmark
for passage ranking. InProceedings of the 46th International ACM SIGIR Conference on Research and
Development in Information Retrieval (SIGIR), pages 2681–2690, 2023.
[43] Ali Furkan Biten, Rubèn Tito, Andrés Mafla, Lluís Gómez, Marçal Rusiñol, Ernest Valveny, C. V .
Jawahar, and Dimosthenis Karatzas. Scene text visual question answering. InProceedings of
the IEEE/CVF International Conference on Computer Vision (ICCV), pages 4290–4300, 2019. doi:
10.1109/ICCV.2019.00439.
[44] Tsachi Blau, Sharon Fogel, Roi Ronen, Alona Golts, Roy Ganz, Elad Ben Avraham, Aviad
Aberdam, Shahar Tsiper, and Ron Litman. GRAM: Global reasoning for multi-page VQA. In
Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages
15598–15607, 2024.
23

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
A Official MP-DocVQA Hidden Test Leaderboard Evaluation (Task 4,N=5,019)
To complement our controlled 238-document multi-selector comparison on MP-DocVQA val(Table 5),
we executed the exact frozen zero-shotSieveVL-0.8B (Main, Top-2) +qwen3.8-27b-fp8pipeline on
all 5,019 hidden official test questions (959 unique documents, 25,630 question–page pairs spanning
1–20 pages; mean 5.11 pages/question: 1,497 single-page, 918 two-page, and 2,604 questions on
≥3-page documents averaging 8.56 pages) and uploaded the verified submission to the official
ICDAR Robust Reading Competition (RRC) Task 4 evaluation server ( https://rrc.cvc.uab.cat/?c
h=17&com=evaluation&task=4&f=1&e=1; recorded November 26, 2026).
Page Compression and Strict AttributionRetaining at most Top-2 pages per question reduces
the total pages read by the 27B model from 25,630 to 8,541 (mean 1.70 pages/question), achieving
a66.68% overall page reductionand a76.64% reduction on ≥3-page documents(22,297 →5,208
pages). Two strict evidence boundaries govern Table A.1:
1.Isolated 0.873B page-selection attribution.The submitted answer-page index ( answer_page )
is purely the Top-1 prediction of frozen zero-shot SieveVL-0.8B; the 27B reader is never con-
sulted for page selection. Thus, the server-verified81.83% Answer-Page Prediction Accuracy
(4,107/5,019)measures zero-shot SieveVL-0.8B in isolation, ranking#3 among the Top-5 ANLS
systems(and #4 across all public leaderboard entries) despite zero MP-DocVQA fine-tuning.
2.Heterogeneous end-to-end ANLS comparison.Our server-verified0.8755 ANLS(numerically
placing#5 overallin the November 26, 2026 snapshot) reflects the complete decoupled 0.873B
+ 27B reader pipeline. Because leaderboard entries vary widely in generator size (0.3B–27B+),
OCR pipelines, task-specific MP-DocVQA supervision, and peer-review status (several top
entries are anonymous or unreviewed), Table A.1 serves as external hidden-test validation
alongside peer-reviewed published anchors rather than a controlled same-reader comparison
(which is preserved in Table 5).
Deep-Page Generalization (Pages 0–19)Despite zero MP-DocVQA fine-tuning and 66.68% overall
page pruning, Figure 4(B) shows that our frozen pipeline remains competitive across deep document
positions (e.g., Page 2: 0.8430, Page 11: 0.8400, Page 17: 0.6850, and Page 18: 0.8846, leading all Top-5
entries on Page 18). The complete 20-position server-verified Top-5 numerical matrix is archived in
Appendix B (Table B.8).
24

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
Rank System / method ANLS Page (%) Source / venue MP-DocVQA FT
1 PEREA DocAnalyst 0.9063 86.63 RRC (2026-10-09, anon.) Unknown
2 RealDoc-PageTreeIndex 0.8823 82.49 RRC (2025-11-13, unrev.) Supervised
3 INF-InfoExtractor 0.8801 51.07 RRC (2025-06-20, unrev.) Multi-stage 7B
4 AVIR-Qwen2.5-VL-7B [30] 0.8763 81.63 ACM MMAsia’25 (RRC) Frozen LVLM§
5 SieveVL-0.8B (Top-2) + 27B 0.8755 81.83 Ours (RRC, 2026-11-26) Zero-Shot
6 Qwen2.5-VL-7B-AWQ-lite 0.8752 50.79 RRC (2025-02-27, unrev.) Supervised
Peer-Reviewed Published SOTA Reference Systems on MP-DocVQA
– DocVLM (Qwen2-VL-7B) [34] 0.8450 – CVPR 2025 (E2E) Zero-Shot / MT
– Docopilot (InternVL2-8B) [33] 0.8130 – CVPR 2025 (E2E) Supervised
12 GRAM (Large) [44] 0.8032 19.98 CVPR 2024 (RRC) Supervised
13 GRAM C-Former [44] 0.7812 19.98 CVPR 2024 (RRC) Supervised
19 mPLUG-DocOwl2 (8B) [32] 0.6942†50.79 ACL 2025 (OCR-free) Supervised
– VDocRAG (Phi3-Vision-4B) [31] 0.6260 – CVPR 2025 (RAG) Supervised
21 Hi-VT5 (316M) [7] 0.6184‡79.64 Pattern Recog. 2023 (RRC) Supervised
22 Longformer-base concat [7] 0.5287 71.17 Pattern Recog. 2023 (RRC) Supervised
25 LayoutLMv3-base concat [7, 29] 0.4538 51.94 Pattern Recog. 2023 (RRC) Supervised
Note: Submitted on RRC under 0.8B Page Reranker with a 27B Reader (2026-11-26) using frozen SieveVL-0.8B
(Main) (r2_listwise_no_kd ).†Paper reports 0.6942 (RRC lists 0.6932 as mPLUG-DocOwls ).‡Paper reports 0.6201 (RRC lists
0.6184).§Li et al. [ 30] report 0.8458 ANLS with a 3B reader in ACM MMAsia 2025 Table 1; the RRC server entry uses the 7B
configuration (AVIR-Qwen2.5-VL-7B, 0.8763 ANLS, 81.63% Page Acc.).
Table A.1.Official ICDAR RRC MP-DocVQA Task 4 hidden test leaderboard snapshot (5,019 questions,
recorded November 26, 2026) combined with peer-reviewed published SOTA systems. “MP-DocVQA FT”
denotes whether MP-DocVQA training labels were used.
BComplete SOTA Benchmark Catalog, Fine-Grained Breakdowns, and Published Refer-
ence Context
This section consolidates full specifications, peer-reviewed reference anchors, and fine-grained error
diagnostics across all five SOTA evaluation benchmarks. Table B.1 summarizes each benchmark’s
official provenance, our frozen evaluation scope, and published peer-reviewed anchors with explicit
protocol-comparability boundaries.
B.1 MRAG-Bench Nine-Scenario and Aspect Breakdown
Table B.2 disaggregates the full 1,353-question MRAG-Bench 27B accuracy from Table 3 across all
nine official visual scenarios and three top-level aspects [ 3]. OnPerspectivequeries (778 ques-
tions: Angle ,Partial ,Scope ,Obstruction ), all learned and utility rerankers lift CLIP (60.15%)
by+2.1–+3.5 pp (SieveVL-0.8B 62.34%, 8B 62.21%, Utility-VES 63.11%–63.62%). The decisive sep-
aration occurs onTransformativequeries (455 questions: Temporal ,Deformation ,Incomplete ,
Biological ):SieveVL-0.8B leads every method outright at 55.82%(ranking first on Temporal at
66.44%, Biological at 61.76%, and Incomplete at 35.29%, and reaching 54.90% on Deformation ),
whereas Qwen3-VL-Reranker-8B drops to 52.09% ( −3.73 pp behind SieveVL-0.8B) and canonical
Utility-VES true_logit falls to 52.75% ( −3.07 pp), largely due to severe distraction on Deformation
(47.06% and 46.08%, respectively).
Table B.4 archives the complete numerical calibration and leakage-free adaptive abstention metrics
accompanying Section 5 and Figure 3(D, E).
B.2 Visual-RAG §5.1 Full-Split Retrieval Audit and Open-Ended QA Diagnostics
Table B.5 verifies our full 374-question Visual-RAG §5.1 retrieval evaluation across all four diagnostic
slices—373 complete official pools (excluding query v2-19 , whose pool lists one negative path Darm
era_peltata/e787b9e1-...jpgabsent from official iNaturalist 2021train.tar.gzandtrain.json,
25

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
Benchmark / Venue Official split & scale SieveVL-0.8B frozen result Published anchors & note
MRAG-Bench [3]
(ICLR 2025)Fulltest: 1,353 MCQs, 16,130
corpus imgs, 9 scenarios, CLIP
Top-5 pool58.98%27B Acc ( +1.85 pp vs. CLIP , 0
trunc.), 682.6 s (1.51–3.13×faster);
Transformative55.82%LLaVA-OV 50.11%/58.98%, GPT-4o
68.68%/74.50% [3]; ACL 2026
Utility-VES [11] reproduced
verbatim on 27B (Table B.3).
Visual-RAG §5.1 [24]
(SIGIR 2026)Full v2: 374 Qs, 98,345 unique
imgs (98,945 pairs, 152–300/Q;
373 complete + 1 missing neg.
v2-19)Full 374 CLIP Top-20: H@1/3/5/10 =
34.22/55.08/62.57/70.59%,
NDCG@10 29.06%, Rec@1019.09%
(beats 2B on 5/6 metrics)Table 2 (374 Qs) [24]: CLIP
24.3/53.7/67.7%, Rec@10 16.70%,
BGE 26.7/58.6/69.0%, Rec@10
18.81%. 4-split check in Table B.5,
N=50 QA in Table B.6.
MP-DocVQA [7]
(PR 2023 / ICDAR)val: 238 unique 4–10p docs
(1,459p);test: 5,019 Qs, 959
docs, 25,630p (1–20p)val: 76.47% H@1, 0.8642 Top-2
ANLS (−67.5% tok);test:0.8755
ANLS(snap. #5),81.83%Page AccHi-VT5 0.6201 (79.6% Page), GRAM
0.8032, DocOwl2 0.6942, Docopilot
0.813, DocVLM 0.845, AVIR 0.8458
(RRC 0.8763). Same-readervalin
Table 5; RRC in Appendix A.
XFUNDzh.val[37]
(ACL 2022 Find.)47 unseen Chinese form pages,
94 paired key–value Qs (zero
template overlap)Cite F10.9892(90/94 exact), 27B
EM/ANLS 90.43% / 0.9113 (Null-Cal
91.49% / 0.9220),−50.9% tok, 0.0%
counterfactualXu et al. [37] benchmarks token
SER/RE (LayoutXLM); here
evaluates visual crop faithfulness
before a frozen 27B reader.
FUNSDtest[36]
(ICDARW 2019)42 eligible English form pages,
84 paired Qs (36–105
entities/page; 754×1000)0-shot Panel F1 0.9461; Full-Page
Band@196.43%, 0.8288 ANLS,
−84.5%tok, 0.0% counterfactualJaume et al. [36] benchmarks OCR
entity linking; here tests zero-shot
Chinese-to-English spatial cropping
transfer.
Table B.1.Consolidated SOTA benchmark catalog across all five peer-reviewed datasets, linking frozen zero-
shot/held-out results to published peer-reviewed reference anchors and explicit comparability notes.
Scenario / aspectNQuery-
Only CLIPUtil-VES
(tl)Util-VES
(pt)Rerank-
8BSieveVL
0.8BNull-
Cal
Angle 322 63.35 63.35 65.8467.3964.91 65.22 66.46
Partial 246 58.94 59.35 61.3864.2362.20 61.38 60.98
Scope 102 57.84 54.9059.8053.92 56.86 56.86 54.90
Obstruction 108 55.56 57.4162.0460.19 59.26 61.11 56.48
Temporal 149 57.72 63.76 65.77 62.42 63.7666.44 66.44
Deformation 102 46.08 50.98 46.0856.8647.06 54.90 49.02
Incomplete 102 29.4135.2933.33 34.31 33.3335.2934.31
Biological 102 57.84 57.84 59.80 59.80 58.8261.7660.78
Others 120 45.0052.5048.33 49.17 49.17 49.17 49.17
Aspect: Perspective778 60.15 60.15 63.1163.6262.21 62.34 61.83
Aspect: Transformative455 48.79 53.19 52.75 54.29 52.0955.8254.07
Aspect: Others120 45.0052.5048.33 49.17 49.17 49.17 49.17
Overall (Full Test) 1,35354.99 57.13 58.3159.2057.65 58.98 58.09
Table B.2.Per-scenario and per-aspect 27B reader accuracy (%) on the full MRAG-Bench test set ( N=1,353,
fixed CLIP Top-5→Top-3, zero length truncations). Bold marks the best retrieval-augmented arm per row.
26

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
A. Upstreamscore.pycompletion audit (N=1,353, 0 length truncations)
Arm Correct Acc. (%) Trunc. No-opt.
Query-Only 744 54.99 0 0
CLIP Native Order 773 57.13 0 0
Utility-VES (tl) 789 58.31 0 0
Utility-VES (p_true)801 59.200 0
Reranker-8B 780 57.65 0 0
SieveVL-0.8B (+KD) 768 56.76 0 0
SieveVL-0.8B (Null-Cal) 786 58.09 0 1
SieveVL-0.8B (Main) 798 58.98 0 0
B. Pairwise comparisons: SieveVL-0.8B (Main) vs. baselines
Comparator arm∆(pp / Qs) Win / Loss 95% CI (pp)
vs. Query-Only+3.99 (+54) 147 / 93[+1.65,+6.37]
vs. CLIP Native Order+1.85 (+25) 85 / 60[+0.07,+3.67]
vs. Utility-VES (tl)+0.67 (+9) 65 / 56[−0.97,+2.33]
vs. Utility-VES (p_true)−0.22 (−3) 62 / 65[−1.91,+1.45]
vs. Reranker-8B+1.33 (+18) 70 / 52[−0.37,+2.98]
vs. SieveVL-0.8B (Null-Cal)+0.89 (+12) 51 / 39[−0.52,+2.30]
vs. SieveVL-0.8B (+KD)+2.22 (+30) 64 / 34[+0.81,+3.67]
Note: All 8,093 unique MRAG-Bench 27B reader requests completed with finish_reason=stop (zero length-truncated
replies after re-running all 502 originally length-capped payloads with identical prompt fingerprints, image order, and
input token counts) and were verified directly by upstream MRAG-Bench/eval/score.py . One normal-stop R4 Null-Cal
response omitted an explicit A–D letter and is counted wrong (not used by SieveVL-0.8B Main). Confidence intervals use
2,000-replicate paired cluster-bootstrap grouped by query image ID.
Table B.3.Complete MRAG-Bench upstream official-script verification and pairwise significance summary
(N=1,353, 27B reader).
Scorer (signal / policy) AUROC AUPRC Always Abstain (∆) Abst. Tok Red. Pareto highlight
SieveVL-0.8B (max, CV-5) 0.7127 0.7597 58.98 58.39 (−0.59) 7.8% −5.3% 90% cov:58.76(−6.9%)
SieveVL-0.8B (NC,τ=0 0-tune) 0.7065 0.7759 58.09 57.58 (−0.52) 16.6%−12.5% 25% cov: 57.06 (−56.8%)
SieveVL-0.8B (NC,top3, CV-5) 0.7056 0.7866 58.09 56.84 (−1.26) 18.8%−14.0% 65% cov: 57.95 (−26.4%)
Utility-VES 2B (tl, CV-5) 0.7477 0.8153 58.31 57.87 (−0.44) 11.0%−8.0% 90% cov: 58.46 (−7.3%)
Utility-VES 2B (margin, CV-5) 0.78460.8412 59.20 59.20(+0.00) 0.0% 0.0% 95% cov: 58.46 (−3.4%)
Qwen3-VL-8B (max, CV-5)0.79150.8048 57.65 58.24 (+0.59) 35.8%−27.1% 60% cov: 58.54 (−30.1%)
Table B.4.Complete cross-query gold-in-pool detection and leakage-free adaptive abstention (fallback to
Query-Only below threshold) on MRAG-Bench ( N=1,353, 27B reader; NC denotes Null-Cal ), accompanying
Section 5 and Figure 3(D, E). Five-fold CV thresholds are selected strictly on query-image-disjoint training
folds;τ=0 requires zero validation tuning.
27

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
A. Four-split full-set verification (98,345 unique raw images; CLIP-ViT-L-336 Top-20)
Split Method (CLIP Top-20) H@1 H@3 H@5 H@10 NDCG Rec@10
373 FullCLIP-L-336 (Base) 23.86 39.95 53.35 65.42 22.21 15.94
+ Util-VES (tl) 36.19 53.62 59.79 68.90 28.28 17.87
+ Reranker-8B40.75 59.25 64.0869.9731.56 20.20
+SieveVL-0.8B 34.32 55.23 62.47 70.51 29.09 19.13
324 NewCLIP-L-336 (Base) 24.38 38.89 52.47 63.58 22.09 16.95
+ Util-VES (tl) 34.26 51.54 57.72 66.67 27.40 18.67
+ Reranker-8B39.81 58.33 62.0468.2130.90 21.19
+SieveVL-0.8B 33.64 53.40 61.11 68.83 28.54 20.20
50 Orig.CLIP-L-336 (Base) 22.00 48.00 60.00 78.00 23.28 9.26
+ Util-VES (tl)48.00 68.0074.0084.0033.89 12.55
+ Reranker-8B 46.00 66.0078.0082.0035.89 13.65
+SieveVL-0.8B 38.00 66.00 72.00 82.00 32.42 11.93
B. 50-Q multi-retriever (CLIP & Emb-8B),p_true,Null-Cal, and MIG timing (12,818 imgs)
Method H@1 H@3 H@5 H@10 NDCG@10 ms/cand
CLIP-ViT-L-336 (Base) 22.0 48.0 60.0 78.0 23.28 –
+ Utility-VES (tl) [11]48.066.0 76.084.034.14 67.6 (1.46×)
+ Utility-VES (p_true) [11]48.0 68.0 78.0 84.0 37.1067.6 (1.46×)
+ Qwen3-VL-Reranker-8B 46.0 66.0 76.084.035.62 161.6 (3.50×)
+ SieveVL-0.8B (Null-Cal) 42.0 58.0 68.0 82.0 32.36 64.3 (1.39×)
+SieveVL-0.8B (Main) 38.0 66.0 74.0∗82.0 32.10∗46.2(1.00×)
Qwen3-VL-Emb-8B (Base) 14.0 34.0 46.0 58.0 16.61 –
+ Utility-VES (tl) [11] 32.0 44.0 52.0 64.0 23.55 67.6
+ Utility-VES (p_true) [11]38.056.0 62.068.026.91 67.6
+ Qwen3-VL-Reranker-8B 32.058.0 64.0 68.0 27.76161.6
+ SieveVL-0.8B (Null-Cal) 30.0 48.0 60.0 66.0 25.27 64.3
+SieveVL-0.8B (Main) 24.0 44.0 58.0 66.0 23.74 46.2
Note:∗Panel B scores the 1,875-pair union of CLIP and Emb-8B Top-20 in one uninterrupted MIG pass; scoring CLIP-only
Top-20 in the full-set run (Panel A, 50 Orig.) yields 72.0% Hit@5 and 32.42% NDCG@10 on the same 50 queries (1 near-tied
image flip under bfloat16 batch padding). On the 324-question out-of-sample expansion, SieveVL-0.8B outperforms
ACL 2026 Utility-VES true_logit on Hit@3/5/10, NDCG@10, and Recall@10 ( +1.53 pp) and edges 8B on Hit@10. Full
374-question summary appears in Table 4.
Table B.5.Full-split Visual-RAG §5.1 retrieval verification (Panel A) and complete 50-question multi-retriever
(CLIP vs. Qwen3-VL-Embedding-8B),p_true,Null-Cal, and same-GPU MIG timing diagnostic (Panel B).
whereas the identical UUID appears as a positive under Teucrium in the same query), all 374 available
pools, the 324 newly expanded questions, and the original 50-question subset—confirming consistent
sub-billion gains over CLIP and ACL 2026 Utility-VES true_logit on the 324-question out-of-sample
expansion as well as the full set.
For completeness, Table B.6 reports the full supplementary 27B open-ended LLM-as-Judge QA
audit on the 50 Visual-RAG §5.1 questions alongside the published SIGIR 2026 Table 2 full-set (374-
question) dense retrieval baselines (CLIP Hit@1/5/10 = 24.33/53.74/67.65%, Recall@10 = 16.70%,
NDCG@10 = 30.98%; BGE = 26.74/58.56/68.98%, Recall@10 = 18.81%, NDCG@10 = 33.40%; VLM2Vec
= 24.87/51.87/62.83%, NDCG@10 = 30.09%) [ 24]. Note that our binary nDCG normalizes by the ideal
ranking of all pool positives (yielding 22.24% for CLIP vs. 30.98% in the paper’s multi-level/cutoff
convention), whereas Hit@ kand Recall@ kare directly comparable and confirm that SieveVL-0.8B
(19.09% Recall@10, 70.59% Hit@10) surpasses all published single-stage baselines including BGE-
VL-large (18.81%, 68.98%). On the 50-question QA subset, every reranker yields wide confidence
intervals ( ±14–22 pp) and trails CLIP Top-3 (44%) in open-ended judge accuracy, confirming that
statistically powered open-ended QA comparisons require full-set 374-question generation.
28

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
A. Judge accuracy (Visual-RAG §5.1,N=50)
Reader arm Judge correct Judge acc. (%)∆vs. CLIP (95% CI)
Query-Only (no image) 17/50 34.0−10.0 ([−26.0,+4.0])
CLIP-ViT-L-336 Top-3 22/50 44.0 0.0
CLIP + Utility-VES 2B (true_logit) 17/50 34.0−10.0 ([−20.0, 0.0])
CLIP + SieveVL-0.8B (Main) 17/50 34.0−10.0 ([−22.0,+2.0])
CLIP + Qwen3-VL-Reranker-8B 20/50 40.0−4.0 ([−14.0,+6.0])
B. Answer overlap and reader cost
Reader arm Token F1 Mean img tok 27B latency (s)
Query-Only (no image) 0.1320 0.0 1.449
CLIP-ViT-L-336 Top-3 0.0718 558.0 2.217
CLIP + Utility-VES 2B (true_logit) 0.0681 541.1 2.289
CLIP + SieveVL-0.8B (Main) 0.0666 560.8 2.434
CLIP + Qwen3-VL-Reranker-8B 0.0673 566.1 2.324
Table B.6.Supplementary open-ended 27B LLM-as-Judge QA audit on Visual-RAG §5.1 ( N=50, CLIP Top-3
input), transparently documenting the underpowered negative QA outcome noted in Section 5.
B.3 MP-DocVQAvalExtended Diagnostics and Form Latency Summary
Table B.7 provides the remaining MP-DocVQA valmetrics omitted from Table 5 for space (Hit@3,
strict Exact Match, and 27B wall-clock latency), together with the paired Top-1 Hit@1 vs. ANLS
decomposition between SieveVL-0.8B and Utility-VES ( true_logit ). Table B.8 archives the complete
server-verified ANLS matrix by ground-truth page depth (Pages 0–19) for the Top-5 ICDAR RRC
MP-DocVQA Task 4 hidden-test entries accompanying Figure 4(B) and Appendix A. Table B.9 archives
allNull-Cal variants, localization metrics, abstention rates, area reductions, scorer runtimes, 27B
latencies, and 95% confidence intervals across XFUND-zh and FUNSD-en (panel and full-page).
29

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
A. MP-DocVQA validation
Reader arm Hit@3 27B EM 27B ANLS Img Tok Lat. (s)
All-Pages (4–10p) – 77.73% 0.8589 4,700.2 6.023
CLIP Top-1 76.05 47.90% 0.5375 758.4 4.902
Utility-VES (tl, Top-1) 94.12 76.05% 0.8482 763.4 4.769
Utility-VES (tl, Top-2) 94.12 79.41% 0.8758 1,524.9 5.057
Qwen3-VL-Reranker-8B (Top-1) 94.96 80.67% 0.9040 766.0 4.582
SieveVL-0.8B (Main, Top-1)91.60 75.21% 0.8275 761.0 4.724
SieveVL-0.8B (Main, Top-2)91.60 77.31% 0.8642 1,528.2 4.922
SieveVL-0.8B (Null-Cal, Top-2) 92.02 78.57% 0.8714 1,529.0 4.833
Gold Page (Oracle) 100.0 86.55% 0.9490 763.9 4.647
B. Paired Top-1 error decomposition
Top-1 paired subsetN0.8B ANLS 2B ANLS
Both Hit@1 155 0.9669 0.9669
Only 0.8B Hit@1 27 0.8790 0.6527
Only 2B Hit@1 23 0.3758 0.8605
Neither Hit@1 33 0.4453 0.4422
All 238 Docs 238 0.8275 0.8482
Note: First-page heuristic Hit@1 = 28.57% (68/238). Utility-VES ( p_true ) Hit@1/2/3 = 76.47/87.39/92.44%, MRR = 0.8524;
paired Top-1 CI (0.8B vs. 2Btl):−2.07 pp ([−6.51,+2.29], crosses zero).
Table B.7.Extended MP-DocVQA valmetrics (238 unique 4–10 page docs) and paired Top-1 error decomposi-
tion between SieveVL-0.8B (76.47% Hit@1, 0.8275 ANLS) and Utility-VES true_logit (74.79% Hit@1, 0.8482
ANLS).
Page #1 #2 #3 #4 #5 Page #1 #2 #3 #4 #5
P0 0.9477 0.9407 0.9342 0.92590.9273P10 0.8520 0.7023 0.8089 0.75960.7348
P1 0.8984 0.8627 0.8619 0.86180.8540P11 0.8800 0.9400 0.9200 0.77000.8400
P2 0.8688 0.8115 0.8178 0.81620.8430P12 0.7243 0.7621 0.6886 0.75290.7229
P3 0.8656 0.8346 0.8158 0.81860.8225P13 0.7310 0.7667 0.7464 0.72190.7274
P4 0.8239 0.7811 0.7716 0.81200.7706P14 0.6578 0.6515 0.7619 0.57140.6457
P5 0.8885 0.8326 0.8408 0.83060.8223P15 0.7902 0.6538 0.7203 0.54550.6084
P6 0.7869 0.6787 0.7120 0.75580.7440P16 0.7883 0.8225 0.8225 0.78990.7181
P7 0.8667 0.8163 0.8329 0.82250.8218P17 0.6550 0.6144 0.6600 0.58840.6850
P8 0.8105 0.8477 0.8147 0.87400.8259P18 0.8462 0.7308 0.8077 0.80770.8846
P9 0.8466 0.5966 0.6875 0.81520.6875P19 0.7500 1.0000 1.0000 0.67500.6750
Table B.8.Server-verified ANLS by ground-truth answer page position (Pages 0–19) for the Top-5 ICDAR RRC
MP-DocVQA Task 4 hidden-test entries (2026-11-26), accompanying Figure 4(B) and Appendix A: #1 PEREA
DocAnalyst, #2 RealDoc-PageTreeIndex, #3 INF-InfoExtractor, #4 AVIR-Qwen2.5-VL-7B, and#5 SieveVL-0.8B
(Top-2) + 27B (Ours). Despite zero MP-DocVQA fine-tuning and 66.68% page pruning, our frozen pipeline
remains competitive on deep positions (e.g., Page 2: 0.8430, Page 11: 0.8400, Page 18: 0.8846).
30

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
Benchmark / Arm Loc. EM/ANLSAbst.
(%)∆ANLS
(95% CI)Scorer
(s / ms)27B
(s)Img tok
(Red.)
XFUND-zh Panel (47 unseen pages, 94 paired Qs)
Full Panel – 94.7/.964 0.0 0.00 – .596 158.7 (0%)
SieveVL (Pred) .9892 90.4/.911 5.3 −5.2 ([−9.6,−1.1]) 20.8/221 .506 77.9 (−50.9%)
Null-Cal (Pred) .986691.5/.922 4.3−4.2 (–) 14.4/153 .589 78.1 (−50.8%)
Gold Tight-Crop 1.000 94.7/.954 1.1−1.0 ([−4.2,+2.2]) – .518 78.8 (−50.3%)
Other Crop (CF) – 0.0/.000 96.8−96.4 ([−99.8,−91.1]) – .457 78.8 (−50.3%)
FUNSD-en Panel (42 pages, 84 Qs, zero-shot; Area Red.−64.9%/−67.8%)
Full Panel – 60.7/.878 4.8 0.00 – .615 76.4 (0%)
SieveVL (Pred) .9461 57.1/.840 8.3 −3.8 ([−8.8,+0.9]) 12.2/146 .544 76.5 (+0.2%)
Null-Cal (Pred).952158.3/.840 8.3−3.8 (–) 12.1/144 .671 76.1 (−0.4%)
Gold/Other Crop 1.0/– 63.1/.00 3.6/94+1.5/−87.8 – .56/.50 76.5/76.5
FUNSD-en Full Page (754×1000, 42 pages, 84 Qs, 0-shot; Area−84.9/−85.0/−97.7%)
Full Page – 61.9/.868 2.4 0.00 – 1.11 748.4 (0%)
SieveVL (Band) 96.4% 57.1/.829 4.8 −3.9 ([−8.8,+0.7]) 74.5/887 .888 116.1 (−84.5%)
Null-Cal (Band) 94.1% 57.1/.8294.8−3.9 ([−8.8,+0.7]) 70.8/843 .903 115.3 (−84.6%)
SieveVL (Tight) .4169 28.6/.449 40.5−41.9 ([−52.0,−31.7]) shared .693 75.6 (−89.9%)
Null-Cal (Tight) .4674 34.5/.535 34.5−33.2 ([−43.7,−23.9]) shared .722 75.6 (−89.9%)
Gold/Other Tight 1.0/– 63.1/.00 3.6/94+2.6/−86.8 – .78/.71 76.5 (−89.8%)
Table B.9.Complete intra-page grounding, Null-Cal variants, abstention rates, scorer runtimes, 27B reader
latencies (s), and 95% cluster-bootstrap confidence intervals (vs. uncropped input) on XFUND ( zh.val , 94 Qs)
and FUNSD (test, 84 Qs, zero-shot cross-lingual), complementing Table 6.
C Internal Validation, Training Manifest, Hyperparameters, and Prompts
Figure C.1 illustrates the six-stratum granularity-masked training pipeline, selective three-group
optimization, and null-anchored calibration geometry ( Null-Cal ,s0=0) accompanying Section 3.
Table C.1 archives the complete 10-row training evolution, retained negative ablation, weak-vs-
strong reader scaling, and Visual-RAG 12-image Pair AUC summary visualized in Figure 4(C, D).
Table C.2 reports complete performance across all five strata of the 583-pair internal validation split
(v2/validation.jsonl , strictly group-disjoint from all training splits). Table C.3 details exact corpus
composition and optimization settings forSieveVL-0.8B (Main)andSieveVL-0.8B (Null-Cal).
Exact Scoring and Reader Prompt TemplatesTo ensure full reproducibility, all evaluations use
deterministic prompts without task-specific post-hoc engineering:
Model / variantMRAG
4BMRAG
27BGold@3
(%) MRRVRAG-12
AUCVal Doc
(Ex. / F1)Val Table
Exact
Query-Only 47.89 54.99 – – – – –
CLIP Native Order 48.34 57.13 88.76 0.4141 – – –
Qwen3.5-0.8B (Zero-Shot) 49.22 – 91.93 0.4382 0.7361 (Pair 91.4%) (95.5%)
SieveVL-0.8B (R1 Score-Only) 49.22 – 92.99 – – – –
SieveVL-0.8B (R1 Joint, frozen) 48.12 – 93.65 – 0.7045 – –
SieveVL-0.8B (R2 Main, no KD) 49.52 58.98 92.99 0.4443 0.7813 98.1% / 0.993 82.95%
SieveVL-0.8B (+KD, neg. e2e) 49.30 56.76 94.05 0.4491 0.7803 95.2% / 0.98683.24%
SieveVL-0.8B (R3 Cross-HN, neg.) 48.71 – 92.72 0.4325 0.7715 96.2% / 0.986 76.30%
SieveVL-0.8B (R4 Null-Cal) – 58.09 93.92 0.4410 –100% / 1.00080.35%
Qwen3-VL-Reranker-8B (10.0×) 48.56 57.6597.75 0.4828 0.8077– –
Table C.1.Complete training evolution, retained negative ablations, weak-vs-strong reader scaling on MRAG-
Bench, Visual-RAG 12-image same-species Pair AUC, and internal 583-pair validation ( zh/doc_reg and
zh/table), accompanying Section 5 and Figure 4(C, D).
31

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
(a) Six-stratum training (b) Cross-query score calibration Illustrative logit axes
9,430 groups · 23,892 Main / 30,965 raw
Coarse labels
en/image MMQA, WebQA 4,351
zh/text T2Ranking 716
en/text WebQA 548Indexed <M> · boxes / cells
zh/doc_region XFUND zh.train 1,511
zh/table TableQA 1,500
en/table MMQA 804
Leakage and shortcut controls
Train/eval dedup · page SHA-256 · document ID · template
Strip image titles · Randomly permute <M> units.Query-grouped mini-batch → SieveVL-0.8B 1 epoch · 3 LRs
visual.merger
12.59M · LR 5e−5LoRA (r = 16)
10.82M · LR 1.5e−4Dual heads
0.26M · LR 2e−4
Support head · all six strata
Candidate supervision
ℒlist  +  0.30 ℒ bcePointer mask  𝒱 g
Verified document regions / tables only
0.25 ℒ cite Image / text masked
Null-Cal (R4) extension 0 English region groups
+2,300 all-negative pools
800 MMQA · 800 CLIP cross-query · 400 non-image · 300 XFUND strips
+1,200 positive six-strip groups from XFUND zh.train
R4 loss   ℒ null + 0.50 ℒ bce + 0.35 ℒ cite
Dense strips   w + = min(3.0, K neg / max(1, K pos))    (floor 1.0)Standard listwise InfoNCE Shift-invariant
sj ↦ sj + b(q)    leaves ℒ list unchanged on positive pools.
Query A
Gold in pool
Query B
All-negative poolτ
Cross-query drift · one threshold can retrieve an empty pool.
Gold Distractor Empty pools have no standard positive target.
Null-anchored loss  ℒ null s̃ = (0, s 1, …, s m)
s0 = 0 Universal abstention pivot
Query A
Σ yj > 0
Query B
Σ yj = 0Push gold right
sp > 0  →  retrieve top-k
Push hardest left
max jsj < 0  →  zero-tune abstention  →  query only (τ = 0)
On empty pools, the highest logit gets the largest softmax gradient.
MRAG-Bench measurements Token Δ vs. always-retrieve R4
τ = 0 16.6% abstain · 57.58% accuracy · −12.5% visual tokens
25% coverage 57.06% ≈ CLIP (57.13%) · −56.8% visual tokens
Figure C.1.Six-stratum granularity-masked training and null-anchored calibration mechanism accompanying
Sections 3 and 5.(a)Six training strata (9,430 groups, 30,965 raw candidates filtered to 23,892 effective candidates
for R2 Main via 8B native hard-negative selection; plus Null-Cal R4’s full 30,965 pool, 2,300 all-negative empty
pools, and 1,200 Chinese 6-strip groups, zero English regions) pass through zero-leakage deduplication,
image-title stripping, and random <M>unit permutation into three-group differential optimization; granularity
masking restricts Lciteto fine-grained region/table strata Vgso coarse supervision never corrupts pointer
weights.(b)Standard listwise InfoNCE is invariant to query-dependent offsets +b(q) , inducing cross-query
drift, whereas prepending the fixed virtual abstention anchor s0=0 inLnullaligns positive pools above zero and
drives the highest-scoring empty-pool distractor below zero, enabling zero-tuning abstention on MRAG-Bench
(τ=0: 16.6% abstention, −12.5% visual tokens, 57.58% accuracy; 25% coverage: 57.06% vs. CLIP 57.13% at
−56.8% tokens).
•SieveVL-0.8B Scoring Prefix:“Decide whether the current candidate provides useful evidence for
the question. Answer only ‘Yes’ or ‘No’.”followed by Question: {q} and Current candidate:
(raw image, page, table cells, or coordinate-indexed region payload).
•Reproduced ACL 2026 Utility-VES [ 11] Prompt:Verbatim from Hcnaeg/utility-mrag (“Based
on the images provided, does the retrieved image provide helpful visual or factual information that
could assist in answering the question correctly? Answer with True or False.”for MRAG-Bench;
single-image variants for Visual-RAG and MP-DocVQA).
•Decoupled 27B Reader Prompts (temperature 0.0, thinking disabled):MRAG-Bench:“Choose
the correct option for the query image. The retrieved examples, if any, may be irrelevant. Reply with
only A, B, C, or D.”MP-DocVQA:“Read the provided document page(s) and answer the question
directly. Reply with ONLY the exact short answer string (no explanation or full sentence).”XFUND
/ FUNSD: direct field-value extraction with explicit abstention instruction ( UNANSWERABLE )
when the cropped image does not contain the queried field, enabling causal verification under
counterfactual cropping.
32

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
Zero-shot baseline
Stratum (pairs) Zero-shot pair acc.
zh/document_region(104) 91.35%
zh/table(346) 95.52%
en/table(52) 88.46%
zh/text(45) 73.33%
en/text(36) 94.44%
SieveVL-0.8B (Main)
Stratum (pairs) Pair / Brier / Cite F1 (Exact)
zh/document_region(104) 100.0% / 0.0031 / 0.9927 (98.08%)
zh/table(346) 100.0% / 0.0081 / 0.9485 (82.95%)
en/table(52) 100.0% / 0.0152 / 0.9474 (80.77%)
zh/text(45) 95.56% / 0.0440 / –
en/text(36) 100.0% / 0.0165 / –
SieveVL-0.8B (+KD)
Stratum (pairs) Pair / Brier / Cite F1 (Exact)
zh/document_region(104) 100.0% / 0.0060 / 0.9856 (95.19%)
zh/table(346) 100.0% / 0.0026 / 0.9501 (83.24%)
en/table(52) 100.0% / 0.0106 / 0.9484 (82.69%)
zh/text(45) 100.0%/ 0.0641 / –
en/text(36) 100.0% / 0.0301 / –
SieveVL-0.8B (Null-Cal)
Stratum (pairs) Pair / Brier / Cite F1 (Exact)
zh/document_region(104)100.0% / 0.0100 / 1.0000 (100.0%)
zh/table(346) 100.0% / 0.0050 / 0.9442 (80.35%)
en/table(52) 100.0% / 0.0135 / 0.9569 (86.54%)
zh/text(45) 97.78% / 0.0674 / –
en/text(36) 100.0% / 0.0008/ –
Table C.2.Complete five-stratum internal validation results (583 paired examples, strictly source- and question-
disjoint from training).
33

SieveVL: Sub-Billion Evidence Reranker and Localizer for MRAG Preprint
SieveVL-0.8B (Main,r2_listwise_no_kd)
Setting / stratum Value
Total groups / candidates 9,430 groups / 23,892 filtered candidates (from 30,965 raw pool via 8B native
hard-negative filtering to≤3 distractors on image/text strata; KL weight=0)
Positive strata (groups)en/image4,351 (MMQA 2,500, WebQA 1,851);zh/doc_reg1,511;zh/table1,500;
en/table804;zh/text716;en/text548
Empty-pool groups None
Trainable modules LoRA (r=16,α=32, drop 0.05, 10.82M) +visual.merger(12.59M) + Heads (0.26M)
Learning rates LoRA 1.5×10−4, Merger 5×10−5, Heads 2×10−4(5% warmup)
Loss weightsL list+0.30L bce+0.25L cite(τ=1.0)
Batching / Length / Stepsmax_cands=8, accum=8,max_tokens=2,304, 395 steps (2,080.6 s)
SieveVL-0.8B (Null-Cal,r4_null_calibrated)
Setting / stratum Value
Total groups / candidates 12,930 groups (10,630 pos + 2,300 empty) / 42,365 cands
Positive strata (groups) Full unfiltered 9,430-group (30,965-candidate) pool + 1,200 XFUNDzh.train6-strip
positive groups (105 clean train-only pages)
Empty-pool groups 800 MMQA native + 800 CLIP cross-Q (cos 0.2542) + 400 non-img + 300 strip
Trainable modules Identical (23,675,394 trainable / 873,438,784 total)
Learning rates Identical
Loss weightsL null(s0=0) +0.50L bce+0.35L cite(w+≤3.0)
Batching / Length / Stepsmax_cands=8, accum=8,max_tokens=2,816, 813 steps (6,545.4 s)
Table C.3.Exact training corpus manifest and optimization hyperparameters for SieveVL-0.8B (Main) and
SieveVL-0.8B (Null-Cal). Both runs train for 1 epoch on a single NVIDIA A100 MIG 3g.40gb slice with stripped
image titles and verified zero page, document, or template overlap against all evaluation benchmarks.
34