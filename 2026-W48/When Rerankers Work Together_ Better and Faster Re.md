# When Rerankers Work Together: Better and Faster Reranking without Joint Training

**Authors**: Yanqiao Chen, Dongsheng Hou, Yuhan Rui

**Published**: 2026-11-25 06:15:15

**PDF URL**: [https://arxiv.org/pdf/2611.33844v1](https://arxiv.org/pdf/2611.33844v1)

## Abstract
Standalone reranker quality does not determine its value in a multistage RAG pipeline. We systematically study heterogeneous rerankers composed without joint training, spanning lexical, single-vector, late-interaction, and joint query-context scoring. Two lightweight semantic coarse scorers, Cache-Pointwise and Cache-Shapley, learn from passage relevance labels and share cacheable representations and linear-time singleton inference. Under matched candidates and budgets, we compare cascades with stage-removal references to measure evidence retention, repair and breakage, reader accuracy, and online pruning cost. On NoLiMa 32K with Gemma, inserting these scorers before CrossEncoder or Provence improves answer accuracy by 4.02-9.43 percentage points while accelerating online pruning by 1.57-1.88x relative to the corresponding reranker alone. Cache-Pointwise composed with ColBERTv2 through reciprocal rank fusion improves accuracy by 4.60 points at 1.36x speedup over direct ColBERTv2. The stage-removal comparisons reveal an asymmetry: a cascade can outperform its final reranker alone while underperforming its coarse selector alone. Two readers, a second multi-hop dataset, and three-stage extensions show that the gains depend on the reader, reranker pairing, and stage configuration. These findings demonstrate a practical route to better and faster reranking without joint training and motivate studying stage order, candidate budgets, and rank fusion as determinants of composition quality.

## Full Text


<!-- PDF content starts -->

Preprint.
WHENRERANKERSWORKTOGETHER: BETTER AND
FASTERRERANKING WITHOUTJOINTTRAINING
Yanqiao Chen∗†, Dongsheng Hou∗, Yuhan Rui∗
Southern University of Science and Technology
{12412115, 12410421}@mail.sustech.edu.cn,ruiyuhan0110@gmail.com
∗Equal contribution.†Corresponding author.
ABSTRACT
Standalone reranker quality does not determine its value in a multistage RAG
pipeline. We systematically study heterogeneous rerankers composed without joint
training, spanning lexical, single-vector, late-interaction, and joint query–context
scoring. Two lightweight semantic coarse scorers, Cache-Pointwise and Cache-
Shapley, learn from passage relevance labels and share cacheable representations
and linear-time singleton inference. Under matched candidates and budgets, we
compare cascades with stage-removal references to measure evidence retention,
repair and breakage, reader accuracy, and online pruning cost. On NoLiMa 32K
with Gemma, inserting these scorers before CrossEncoder or Provence improves
answer accuracy by 4.02–9.43 percentage points while accelerating online pruning
by 1.57–1.88 ×relative to the corresponding reranker alone. Cache-Pointwise
composed with ColBERTv2 through reciprocal rank fusion improves accuracy
by 4.60 points at 1.36 ×speedup over direct ColBERTv2. The stage-removal
comparisons reveal an asymmetry: a cascade can outperform its final reranker
alone while underperforming its coarse selector alone. Two readers, a second multi-
hop dataset, and three-stage extensions show that the gains depend on the reader,
reranker pairing, and stage configuration. These findings demonstrate a practical
route to better and faster reranking without joint training and motivate studying
stage order, candidate budgets, and rank fusion as determinants of composition
quality.
1 INTRODUCTION
Retrieval-Augmented Generation (RAG) (Lewis et al., 2020) depends on which retrieved items reach
the reader. Large candidate pools improve coverage. They also increase irrelevant text and reranker
computation, motivating intermediate selection that preserves required evidence.
RAG commonly combines BM25 or dual-encoder retrieval (Robertson & Zaragoza, 2009; Karpukhin
et al., 2020; Reimers & Gurevych, 2019) with a CrossEncoder (Nogueira & Cho, 2019). Multi-stage
systems already establish the coarse-to-fine topology and its quality–cost trade-off: Feature-based
learning-to-rank reduces BERT load (Zhang et al., 2021), CMC reranks cached embeddings before a
CrossEncoder (Song et al., 2024), and FunnelRAG varies granularity, scale, and capacity (Zhao et al.,
2025). Matched-token evaluations show that DOS RAG can match or outperform more complex
RAG pipelines (Laitenberger et al., 2025).
We study how rerankers with different scoring mechanisms behave when composed without joint
training. On NoLiMa (Modarressi et al., 2025) 32K with Gemma, Cache-Pointwise before CrossEn-
coder raises answer accuracy from 21.49% to 28.51% and accelerates online pruning by 1.58 ×. Yet
Cache-Pointwise alone reaches 31.49% under the same 30% token cap (Tables 1–2). This contrast
motivates two questions: when does coarse selection improve an existing reranker, and when does
subsequent reranking improve the coarse selector? We test lexical, single-vector, late-interaction, and
joint query–context scoring under a shared evaluation protocol.
To instantiate lightweight semantic coarse selection, our weakly supervised scorer encodes corpus
units independently and each query once, then applies a compact set model to reusable pair features.
MS MARCO (Bajaj et al., 2016) provides passage-level labels, so each passage remains one training
player. We train the coarse scorer separately and compose it with fixed downstream checkpoints,
1
arXiv:2611.33844v1  [cs.CL]  25 Nov 2026

Preprint.
(a) Compose the stages(b) Compare stage removals(c) Stage-dependent valueWhich character cannotdrink milk?
A QUIET MORNINGThe café openedearly. Rain tappedon the windows.Friends gatheredfor breakfast.A MESSAGEA message camein from Yukisaying, “I’mlactose intolerant,”and nothing more.Illustrative NoLiMainputCoarse scorer trainingSame architecture / labels · separate weightsCache-PointwiseCache-ShapleysIndividual score+sampled set+ sentenceMean marginal gainDeployment: either scorersssO(n)Singleton scoresControls: BM25 / MiniLMAggregate QA (%)31.5Coarse only
Reader28.5Cascade
Reader21.5Precise only
ReadergCache-PWgCache-PW
hCrossEncoderhCrossEncoder50% admittedAdd precise−3.0 ppAdd coarse+7.0 pp1.58×speed02040Example pairing: Cache-PW ×CrossEncoderEvidence transitions between final selectionsRepairvs.evidenceh-only misscascade hitBreakageevidencevs.h-only hitcascade miss
Quality
Pruning latency
Memory+ CoarseFour-pairing rangesvs. h-onlyΔ QA (pp)0+4.02+9.43Δ Ret. (pp)0+19.89+26.78Speed1×1.57×1.88×+ Precisevs. g-onlyΔ Ret. (pp)0−5.86−13.56QA+≈−Reader ×pairingCache-PW transitionsCommon / WorldCrossEncoderProvence44.4–49.3%65.5–88.6%repairrepair0–1.5%4.1–22.0%breakagebreakageNo joint trainingFixed candidates, reader, budgets and timing boundary
Figure 1: Studying heterogeneous rerankers composed without joint training. (A) Lightweight
semantic coarse scorers feed a fixed precise reranker under controlled candidates and budgets. (B)
Both stage-removal references separate the effects of coarse selection and subsequent reranking, with
evidence repair and breakage reported alongside quality and cost. (C) Coarse selection improves
precise-only quality and speed together, while the value of subsequent stages depends on the reader
and pairing.
including CrossEncoder and Provence (Chirkova et al., 2025). No downstream scores, reader feedback,
or gradients across stages enter coarse training. This setup tests whether separately developed scoring
mechanisms can work effectively together through candidate selection alone.
The matched models differ only in credit training.Cache-Pointwiseuses singleton scores in the
pairwise loss.Cache-Shapleyis a Shapley-trained singleton scorer: it compares sampled-coalition
marginal credits during training, then uses the same O(n) singleton readout. Together they test
whether composition gains hold across two training objectives under a shared deployment interface.
Their matched comparison also isolates how coalition-derived supervision affects coarse-scorer
quality and stability.
We cross no filtering, BM25, frozen MiniLM, Cache-Pointwise, and Cache-Shapley with fixed
CrossEncoder and Provence stages, and extend the study to ColBERTv2 endpoints and three-stage
cascades. Two open-weight readers, knowledge slices, a second multi-hop dataset, Monte-Carlo
sweeps, and three seeds establish where these effects persist and where they change.
Our contributions are:
1.A systematic study of heterogeneous rerankers composed without joint training, spanning
lexical, single-vector, late-interaction, and joint scoring in two- and three-stage pipelines.
2.Two cacheable semantic coarse rerankers with matched architectures and O(n) singleton
deployment, demonstrating that lightweight coarse selection can improve precise-only
evidence retention, answer quality, and speed simultaneously.
3.Controlled stage-removal and evidence-transition analyses that identify improvement, preser-
vation, and degradation across compositions, and establish stage interactions as a design
consideration for multistage pruning.
The central finding is that independently trained rerankers can improve quality and speed together,
but each stage’s value depends on its specific composition.
2 RELATEDWORK
Multi-stage retrieval and evaluation.BM25, dual encoders, ColBERTv2 late interaction, and
CrossEncoders provide lexical, single-vector, token-level, and joint scoring (Robertson & Zaragoza,
2

Preprint.
2009; Karpukhin et al., 2020; Reimers & Gurevych, 2019; Santhanam et al., 2022; Nogueira &
Cho, 2019). Feature-based learning-to-rank filters candidates before BERT (Zhang et al., 2021);
CMC, CODER, and EBCAR rerank cached embeddings (Song et al., 2024; Zerveas et al., 2022;
Yuan et al., 2026); and FunnelRAG varies granularity and capacity (Zhao et al., 2025). Evaluations
with matched token budgets find strong performance from source-order-preserving RAG relative to
summarization-based pipelines (Laitenberger et al., 2025). Our protocol compares the same cascade
with both stage-removal references at fixed budget and reader.
RAG reranking and context selection.RECOMP selects or summarizes evidence (Xu et al.,
2024); Selective Context prunes redundant lexical units (Li et al., 2023), while LLMLingua and
LLMLingua-2 compress prompts (Jiang et al., 2023; Pan et al., 2024); and Provence and EXIT prune
sentences (Chirkova et al., 2025; Hwang et al., 2025). LooComp learns sentence-removal scores
from evidence annotations (Do et al., 2026). Other methods optimize masks or budgets (Huang et al.,
2025; Taguchi et al., 2025; Meng et al., 2025). Unlike direct selection, our coarse output feeds a fixed
precise stage, exposing both admitted work and downstream compatibility.
Context value and generator feedback.Leave-one-out attribution and influence-based selection
quantify context utility relative to a target generator (Liu et al., 2025; Deng et al., 2025); attention-
based attribution learns to approximate ablation effects (Cohen-Wang et al., 2025). DynamicRAG
and BAR-RAG optimize evidence selection using generator feedback (Sun et al., 2025; 2026). Our
training uses passage relevance for reader-independent reuse, and fixed LLMs supply downstream
evaluation.
RAG evaluation frameworks.RAGAS and RAGVUE decompose RAG outputs into retrieval,
answer, and grounding dimensions (Es et al., 2024; Murugaraj et al., 2026). RAG Playground
compares retrieval strategies and prompting choices (Papadimitriou et al., 2024); Simon et al. (2024)
propose a systematic evaluation methodology with a configuration-dependency case study. SCARF
evaluates deployed RAG configurations through a black-box interface (Rengo et al., 2025). These
frameworks assess pipeline outputs or compare complete configurations. Our protocol attributes
changes inside a reranking cascade through matched stage-removal references, conditional evidence
transitions, and explicit online cost coordinates.
3 COMPOSINGHETEROGENEOUSRERANKERS
We compose stages with different scoring mechanisms while keeping their parameters fixed during
cascade execution. Learned coarse scorers are trained separately from the downstream rerankers and
reader; the cascade has no joint training objective. The stages interact through the candidates and
rankings passed between them. This design lets us study how composition changes quality and cost
using existing reranking components.
3.1 EVALUATION
For a query qand retrieved candidate units C= (c 1, . . . , c n), a cascade is specified by F=
(g, α, h, B,R) : coarse ranker g, admitted fraction α, precise reranker h, final context budget B,
and reader R. Candidate granularity follows the dataset: MS MARCO passages during training,
HotpotQA (Yang et al., 2018) and 2WikiMultiHopQA (Ho et al., 2020) sentences, MuSiQue (Trivedi
et al., 2022) paragraphs, and NoLiMa sentences. NoLiMa measures Bin tokens; 2WikiMultiHopQA
measures it in sentences. The execution path is
C1= Topk(C;g), C 2= BudgetTopB(C1;h),ˆa=R(q, C 2).
Herek= min(n,max(1,round(αn))) for nonempty inputs. We record both the evidence surviving
inC1and the candidate load processed by h. Direct coarse deployment applies BudgetTopB(C;g)
to the full candidate pool. Selected sentence-level units return to source order before generation.
For each cascade, we record the outcomes y(F) = (Rank,Ret 1,Ret 2,QA, T online, Mpeak). These
measure candidate ordering, coarse and final evidence survival, reader behavior, synchronized latency,
and memory. Within each cascade panel, we hold (α, h, B,R) fixed and vary g. BM25 supplies
a lexical control, frozen MiniLM a cacheable semantic control, and the learned scorers test weak
supervision under the same interface.
3

Preprint.
Two stage-removal comparisons.Let Ym(g→h;α, B,R) denote the paired mean of outcome m
for the cascade, Ym(h;B,R) the precise-only reference, and Ym(g;B,R) the coarse-only reference.
We report
∆m
g=Ym(g→h)−Y m(h),∆m
h=Ym(g→h)−Y m(g).
∆m
gmeasures coarse-stage insertion relative to precise-only deployment; ∆m
hmeasures subsequent
reranking relative to coarse-only deployment. Ret denotes final evidence survival under budget
B; positive retention or QA contrasts indicate improvement. For cost, we report speedup ρT=
T(h)/ T(g→h) , the ratio of mean online latencies, and memory saving ∆M=M(h)−M(g→h) ,
where Mis the maximum allocated GPU-memory peak across requests. We collect these comparisons
in
σ(g, h,R) = (∆Ret
g,∆Ret
h,∆QA
g,∆QA
h, ρT,∆M)
and report each quantity separately. Rank and Ret1remain stage diagnostics; CERR and CEBR
below describe paired evidence transitions.
Cascade evidence repair and breakage.For binary final evidence survival Eand a reference
system b, we further report the cascade evidence repair rate (CERR) and cascade evidence breakage
rate (CEBR):
CERR b= Pr(E g→h=1|E b=0),CEBR b= Pr(E g→h=0|E b=1).
CERR measures the fraction of reference misses repaired by the cascade—an operational evidence-
complementarity rate; CEBR measures damaged reference hits. They satisfy ∆Ret
b= (1−
Retb)CERR b−Ret bCEBR b. We report the pair to expose both evidence recovery and disrup-
tion. Section 4.5 uses the precise-only referenceb=h.
3.2 CACHEABLESEMANTICSCORER
We use a frozen SentenceTransformer as the encoder E. Corpus units are encoded independently and
stored as normalized vectors zi=E(c i). The online query is encoded once as zq=E(q) . For each
pair we construct xi= [z q;zi;zq⊙zi;|zq−zi|; cos(z q, zi)], 1,537-dimensional for the MiniLM
encoder (Wang et al., 2020) used in our experiments. A learned transformation ψ:R1537→R448
maps xito a latent vector. For a nonempty candidate set S, a Deep Sets scorer (Zaheer et al., 2017;
Wagstaff et al., 2019) computes
vθ(S) =ρ X
i∈Sψ(xi)!
, v θ(∅) = 0,
where ρ:R448→R is a scalar-output multilayer perceptron. The two networks contain 3,394,497
trainable parameters in total. The encoder remains frozen. The corpus cache stores ziand permits
reuse across queries; query-dependent features xiare assembled online. This design learns query-
dependent relevance scores while reusing the same frozen corpus representations across queries.
3.3 POINTWISE ANDSHAPLEYCREDITTRAINING
Each training context provides relevant-passage indices Pand nonselected-passage indices D. Both
objectives optimize a pairwise marginϵbetween positive and negative candidate credits:
L(θ) =1
|P||D|X
i∈PX
j∈Dmax{0, ϵ−(r i−rj)}.
Pointwise credit.Cache-Pointwise sets ri=vθ({ci}). This objective learns an independent score
for each query–candidate feature under the shared scorer.
Shapley credit.Following SCP (Chen et al., 2026), Cache-Shapley views the candidate set as a
cooperative game with scalar characteristic function vθ(Shapley, 1953). The exact Shapley credit of
candidate unitiis
ϕi(vθ) =X
S⊆C\{i}|S|!(n− |S| −1)!
n![vθ(S∪ {i})−v θ(S)].
4

Preprint.
(a) Coarse-to-precise execution
Which character cannot drink milk?No joint trainingIllustrative trace
Candidate sentencesc₁The café opened early.c₂Yuki: “I’m lactose intolerant.”c₃Rain tapped on the windows.c₄A waiter carried a tray.c₅Friends met for breakfast.c₆Her message arrived.c₇Steam rose from the cups.c₈They sat by the window.⋮cₙC = (c₁, …, cₙ)1Coarse selection
Cache-PW/ Cache-ShTop-k · k ≈ αnqC₁c₆c₂lactose…c₈c₄⋮k admittedc₁c₃c₅c₇2Precise selection
CrossEncoder/ ProvenceSelect within budget BqC₂c₆c₂lactose…Token budget Bc₈c₄3Source order
c₂lactose…c₆Restore indicesLLM readerc₂c₆
qReader ℛYukikeepdrop(b) Inside g: cacheable scoringShared inference · separate weightsEncode & reuseSentencescᵢQueryq
Frozen MiniLM
E
Eshared weights
Sentence cache⋯z₁zᵢzₙ384-D
reusezᵢzq384-D · once per query
Feature fusionzq384-Dzi384-Dzq⊙zi384-D|zq−zi|384-D1-Dcos(zq,zi)xᵢ · 1537-DSingleton scoringψMLP1537 →448ρMLP448 →1sᵢ = ρ(ψ(xᵢ))Score each sentenceAll n candidates · O(n)
Figure 2: Execution path of the evaluated cascade. The cacheable semantic coarse ranker scores the
complete retrieved context, the precise stage receives a budgeted candidate set, and the final context
is restored to source order for the reader.
We estimate ϕifrom Muniformly sampled permutations (Castro et al., 2009). Each candidate unit
receives the average marginal score observed when it enters a permutation prefix. Cache-Shapley
uses these estimates as riduring training, with M= 10 ; its name refers to this supervision rule. The
matched objectives therefore isolate training-credit choice while holding the representation, scorer
architecture, and passage labels fixed.
3.4 SINGLETONDEPLOYMENT ANDONLINECOST
Both cacheable models deploy through singleton scores ri=vθ({ci}). Each query requires one
query encoding, nfeature constructions, and ncompact scorer evaluations; corpus-unit encoding
occurs once when the cache is populated. The precise reranker then processes the admitted candidates
together with the query. Cache-Shapley uses Shapley credits exclusively as its training supervision
rule; deployment uses the learned singleton valuev θ({ci})as a relevance score.
3.5 FIXED-BUDGETSELECTION
The experiments sort candidates by singleton score, apply the dataset’s count or token budget, and
restore source order. Count selection retains round(rn) units, clipped to [1, n] for nonempty inputs,
with ties rounded to even. NoLiMa greedily scans descending scores, skips units that do not fit the
remaining token budget, and continues to lower-ranked units. It then counts the joined context exactly
and removes the lowest-scored selected units if needed to meet the cap. Appendix A.2 gives complete
pseudocode for matched training and semantic cascade inference.
4 EXPERIMENTS
4.1 EXPERIMENTALSETUP
Cache-Pointwise and Cache-Shapley share a frozen MiniLM-L6-v2 encoder, scorer architecture, MS
MARCO passage supervision, optimization, and singleton deployment; only the training credit differs.
We evaluate passage ranking, zero-shot sentence and paragraph ranking, NoLiMa 32K selection with
Gemma 3 (Gemma Team et al., 2025) and Llama 3.1 (Grattafiori et al., 2024) readers, and cascades
ending in CrossEncoder, ColBERTv2, or Provence. Every cascade uses matched examples, fixed
stage loads, and a common final budget. We report ranking, exact evidence retention, reader quality,
synchronized online latency, and memory.
The experiments test coarse-scorer transfer (Section 4.2), coarse-only reader outcomes (Section 4.3),
and heterogeneous cascades (Section 4.4). Sections 4.5–4.6 examine variation across knowledge
5

Preprint.
types and datasets. Appendix A gives the full evaluation and execution setup. Appendix B.2 reports
training-credit, readout, and multi-seed diagnostics.
4.2 PRE-COMPOSITIONTRANSFERACROSSCANDIDATEGRANULARITIES
Passage supervision transfers across candidate granularities.This experiment evaluates the
coarse scorer before any precise reranker or reader is introduced. Frozen cosine and the learned
heads share the same candidate embeddings, so their difference isolates the learned query–candidate
feature fusion and its weak supervision. Both learned scorers improve frozen MiniLM cosine on MS
MARCO, HotpotQA, and 2WikiMultiHopQA across NPRS and standard ranking metrics. Frozen
cosine leads on MuSiQue. A matched BGE control reproduces the same three-positive/one-negative
transfer pattern.
Appendix Tables 9–11 contain the complete NPRS, MAP, nDCG, evidence-recall, and paired results.
Passage labels thus support transfer to sentence candidates, while MuSiQue shows that this advantage
varies across target tasks.
4.3 COARSE-ONLYREFERENCESSEPARATEEVIDENCE FROMREADERRESPONSE
Retained evidence and surrounding text jointly shape reader input.NoLiMa removes literal
question–evidence overlap and evaluates semantic selection under identical 32K contexts and token
budgets. A selector determines whether the annotated evidence survives and which surrounding
sentences reach the reader; every method restores source order before generation. Table 1 presents
evidence-preserving reader anchors alongside key direct and cascade results. Appendix Table 12
supplies the complete direct reference panel.
Both anchors retain all gold evidence, yet removing the surrounding book raises QA from 22.18% to
95.06%. Evidence retention therefore leaves substantial variation in reader accuracy unexplained. An
evidence-fixed distractor control in Appendix A.9 further examines this effect.
Among direct selectors, Cache-Pointwise achieves the strongest aggregate retention and QA for
both readers; Cache-Shapley improves the shared frozen representation with Gemma. The Cache-
PW–Provence cascade reaches 31.72% QA with Gemma but 21.84% with Llama, below direct
Cache-PW’s 26.55% for that reader. Appendix Tables 12 and 20–21 give complete method, book,
and uncertainty results.
4.4 HETEROGENEOUSCASCADESIMPROVEQUALITY ANDSPEED
Table 2 reports both stage-removal contrasts defined in Section 3.1. Appendix Table 13 gives absolute
outcomes, and Appendix Tables 15–19 provide uncertainty, timing, and budget decompositions.
Every learned coarse stage improves evidence retention, QA, and speed relative to its precise-only
endpoint. This positive ∆gmeans that semantic coarse selection gives the precise reranker a smaller
and more useful candidate distribution. The simple pointwise scorer raises CrossEncoder retention
by 21.84 points and QA by 7.01 points at 1.58 ×speed, with both models trained separately. Thus,
coarse pruning can improve what a fixed downstream reranker selects while reducing how much it
processes. BM25 reduces computation and lowers final quality, demonstrating that effective coarse
selection requires candidate quality.
The reverse comparison is significantly negative in retention for every precise stage. Both CrossEn-
coder pairings also show significantly negative QA contrasts, while the Provence QA contrasts do not
differ significantly from zero. A negative ∆Ret
hmeans that the precise reranker removes evidence
preserved by the coarse ranker under the same final budget. A negative ∆QA
hadditionally captures
changes in retained distractors and reader response. The same cascade can therefore improve a
precise-only system while its later stage reduces coarse-only quality. These comparisons support
both improving an existing precise system and deciding which stages to retain when the architecture
is flexible (Appendix C.2). Llama reproduces the positive coarse-stage result and changes the precise-
stage ordering. Because the selected contexts stay fixed across readers, this change isolates reader
identity as a component of the composition.
6

Preprint.
Table 1: Reader anchors and core NoLiMa 32K results over 870 matched contexts. Ret. is exact
evidence retention; Tok. is the fraction of original tokens delivered to the reader. QA-G/L denote
Gemma/Llama answer accuracy; – denotes unreported anchor results. Selection rows share a 30%
token cap.
Reader input / selector Ret. Tok. QA-G QA-L
Full 32K context 1.0000 1.0000 0.2218 –
Oracle evidence only 1.0000 0.0008 0.9506 –
CrossEncoder 0.5069 0.2752 0.2149 0.1966
Provence 0.5034 0.2840 0.2230 0.1644
Frozen MiniLM 0.7218 0.2850 0.2770 0.2149
Cache-Shapley 0.7644 0.2844 0.3034 0.2069
Cache-Pointwise0.86090.2849 0.31490.2655
Cache-PW→CrossEncoder 0.7253 0.2814 0.2851 0.2448
Cache-PW→Provence 0.7713 0.28450.31720.2184
Table 2: Stage-removal comparisons on NoLiMa with Gemma, in percentage points except ρTand
GiB. ∆gcompares the cascade with the precise-only row; ∆hcompares it with the coarse-only row.
Positive retention/QA contrasts, speedup above one, and positive ∆M are favorable. Values use
unrounded paired outcomes;ρ Tis the ratio of mean latencies.
g h∆Ret
g ∆Ret
h ∆QA
g ∆QA
h ρT ∆M
Cache-PW CrossEncoder +21.84−13.56+7.01−2.991.58−0.56
Cache-Sh. CrossEncoder +19.89−5.86+4.02−4.831.57−0.56
Cache-PW Provence +26.78−8.97+9.43 +0.23 1.86 +12.28
Cache-Sh. Provence +19.89−6.21+6.67−1.381.88 +12.43
Extending the cascade to ColBERTv2.CrossEncoder jointly encodes each query–sentence pair;
Provence scores sentences within the supplied query-conditioned context. ColBERTv2 scores query–
sentence pairs through token-level matching, using sentence representations that can be cached and
reused. We instantiate it as a final endpoint and as a middle stage before the two joint rerankers. Hard
fusion uses the ColBERTv2 order inside the admitted set; Reciprocal rank fusion (RRF) (Cormack
et al., 2009) combines upstream and ColBERTv2 ranks. This comparison tests whether the framework
applies across scoring interfaces and whether upstream rank information should be discarded or
fused. Table 3 reports the endpoint comparison. Appendix Tables 24–27 report the complete two-
and three-stage panel with matched removal references and paired intervals.
Learned coarse selection improves ColBERTv2.Random and BM25 coarse selection reduce
ColBERTv2 retention and QA. Frozen MiniLM improves both retention and QA, and the learned
stages provide the strongest candidate distributions. Cache-Pointwise with RRF reaches 0.9230
retention and 0.3414 QA and runs 1.36 ×faster than direct ColBERTv2. Cache-Shapley with RRF
reaches similar QA with lower retention. Hard and RRF fusion produce the same Cache-Pointwise
QA through different final rankings. The gains with both Hard and RRF show that learned coarse
selection can improve ColBERTv2 under either ranking strategy.
Depth extension at a fixed load reveals composition-specific value.At the tested 70% Col-
BERTv2 and 50% endpoint loads, ColBERTv2 before CrossEncoder or Provence improves both
direct precise endpoints. A preceding Cache-Pointwise stage raises the ColBERTv2–Provence QA
from 0.2747 to 0.3218 and leaves the ColBERTv2–CrossEncoder QA essentially unchanged. The
third stage therefore adds reader value in one chain and primarily changes workload and evidence
flow in the other. The matched removal panel identifies these roles by deleting one stage at a time.
These roles do not transfer across rerankers or operating points.
7

Preprint.
Table 3: ColBERTv2 as the final reranker on NoLiMa 32K. Load is the fraction of the original
sentence pool scored by ColBERTv2. Retention and Gemma QA use the same 870 contexts and
common 30% final token cap; speedup is the ratio of mean latencies relative to direct ColBERTv2.
RRF usesk=60.
Upstream stage Fusion Load p50 ms Speedup Retention QA
None (direct ColBERTv2) – 100% 97.7 1.00×0.7897 0.2954
Random Hard 50% 59.9 1.71×0.4701 0.1943
BM25 Hard 50% 72.6 1.40×0.5805 0.2563
Frozen MiniLM Hard 50% 68.0 1.43×0.8149 0.3172
Cache-Shapley Hard 50% 72.6 1.35×0.8391 0.3230
Cache-Pointwise Hard 50% 83.8 1.18×0.91490.3414
Cache-Pointwise Hard 70% 87.6 1.13×0.8667 0.3310
Cache-Shapley RRF 50% 73.1 1.35×0.8529 0.3368
Cache-Pointwise RRF 50% 72.7 1.36×0.9230 0.3414
4.5 COMPATIBILITYVARIESACROSSKNOWLEDGEREGIMES
Commonsense and world knowledge reward different candidate distributions.An aggregate
score can hide a gain on one reasoning regime and a loss on another. Table 4 therefore separates
NoLiMa outcomes by knowledge type under identical inputs and budgets. Accuracy measures reader
response and retention measures evidence survival. Repair/breakage (R/B) compares each cascade
with its precise-only reference: repair is the fraction of reference misses recovered by the cascade,
and breakage is the fraction of reference hits lost by the cascade. These conditional transitions explain
how the net retention difference is formed. Appendix Tables 16 and 17 provide complete intervals
and denominators.
Repair and breakage localize evidence complementarity.The learned cascades repair precise-
reranker misses in both knowledge regimes. Provence after Cache-Pointwise repairs 237 of 362 prior
misses on world knowledge and 62 of 70 on commonsense: world knowledge has more repaired
misses in absolute terms but a lower repair rate and a higher breakage rate. Commonsense QA
improves over direct Cache-Pointwise; world-knowledge QA decreases slightly. Both cascade slices
exceed direct Provence.
The transition rates show how recovered and newly lost evidence contribute to aggregate retention
gains, while QA identifies where the reader benefits from the resulting context.
4.6 A SECONDDATASETSEPARATESIMPROVEMENT FROMPRESERVATION
Table 5 evaluates 600 2WikiMultiHopQA questions, admitting 70% and finally retaining 50% of
the original sentences. Cache-Pointwise raises Provence’s F1 by 0.0411 (95% CI [0.0037, 0.0780]);
Cache-Shapley attains the highest Provence evidence recall. Semantic coarse stages do not signifi-
cantly change CrossEncoder F1, whereas BM25 lowers both F1 and evidence recall. Appendix A.8
gives additional paired statistics.
Training-seed sensitivity.Appendix Table 34 reports NoLiMa retention across three training seeds.
Pointwise has the higher mean and maximum; Shapley has the smaller observed range. These
diagnostics cover retention only; the reader results above use seed 42.
5 LIMITATIONS ANDFUTUREWORK
Limitation: scope of the current evidence.The experiments cover a limited set of scenarios
and configurations. Establishing broader generality requires more languages, context lengths, and
candidate granularities.
Adaptive pipeline design.Future pipelines should jointly choose stage order, candidate budgets,
and how upstream rankings are passed to later stages. Our three-stage results motivate query-
8

Preprint.
Table 4: NoLiMa 32K knowledge-type results with Gemma 3 12B, in percent. Common and World
contain 240 and 630 outcomes. Acc. is answer accuracy; Ret. is exact evidence retention; R/B is
CERR/CEBR against the corresponding precise-only system.
Method Common
Acc.Common
Ret.World Acc. World Ret. Common R/B World R/B
Baselines and precise rerankers
Random 20.00 27.08 11.27 29.05 – –
BM25 37.50 49.17 7.14 24.92 – –
LLMLingua2 27.92 – 11.59 – – –
CrossEncoder 45.42 70.42 12.38 43.17 – –
Provence 42.92 70.83 14.44 42.54 – –
Cacheable direct methods and cascades
Cache-Shapley 51.25 95.00 22.38 69.37 – –
Cache-Pointwise 49.1795.42 24.76 82.54– –
Cache-Sh.→CE 46.67 85.42 17.46 64.92 50.70/0.00 43.30/6.62
Cache-PW→CE 47.92 85.00 21.11 67.78 49.30/0.00 44.41/1.47
Cache-Sh.→Prov. 54.17 88.33 19.37 63.33 77.14/7.06 55.25/25.75
Cache-PW→Prov.54.5893.75 23.02 70.7988.57/4.12 65.47/22.01
Table 5: 2WikiMultiHopQA cascade results with Gemma 3 12B. F1 is best-alias token multiset F1
after answer normalization; EvR is supporting-evidence recall. Best values in each precise-reranker
panel are bold.
CrossEncoder Provence
Coarse stage F1 EvR F1 EvR
None 0.5584 0.8817 0.5269 0.7800
BM25 0.5053 0.7692 0.5066 0.7308
MiniLM0.56580.8817 0.5545 0.8321
Cache-Shapley 0.5458 0.8850 0.55480.8642
Cache-Pointwise 0.55210.8879 0.56800.8571
dependent routing: a controller could stop after coarse selection, invoke a further reranker, or
preserve upstream scores through rank fusion. Budget allocation should account for both evidence
loss and downstream workload, with the reader included in the quality objective. Independently
trained compositions also provide a reference for evaluating joint training. Appendix C.2 illustrates
deployment choices, and Appendix C.3 develops these directions.
Pipelined serving at corpus scale.The experiment results show that pipelined reranking is a
promising serving design. A serving pipeline must also coordinate encoding, coarse selection, precise
reranking, and generation. Stage-local queues could overlap these operations across requests, using
separate batch sizes and service rates. Candidate budgets would then affect queueing, accelerator
utilization, and tail latency as well as evidence survival. Future studies should jointly measure
end-to-end latency, throughput, buffer and cache memory, and QA, including index maintenance and
data transfer.
6 CONCLUSION
We systematically studied heterogeneous RAG rerankers composed without joint training across
stages. Lightweight semantic coarse selection improves the evidence retention and answer quality
of fixed precise rerankers while accelerating online pruning. The gains demonstrate that separately
developed scoring mechanisms can form effective cascades through candidate selection and rank
fusion. The stage-removal comparisons also show why these gains depend on composition: a cascade
can improve its precise-only endpoint while a later stage reduces coarse-only quality. Reader identity,
knowledge type, and reranker pairing change this balance. These findings motivate multistage pruning
as a research direction, with stage order, candidate budgets, rank fusion, and interactions among
scoring mechanisms as central design choices. The evaluation protocol provides a common basis for
developing and testing such pipelines.
9

Preprint.
AI USESTATEMENT
Generative AI tools assisted with language editing, presentation refinement, preliminary discovery
and organization of potentially relevant literature, and limited drafting and debugging of experiment-
support code. The authors manually inspected the cited sources, defined the methodology and
evaluation protocol, checked implementations and data provenance, executed the experiments, and
verified the reported numbers and claims. No AI-assisted material or technical output was accepted
without author review. The authors take responsibility for the complete content of this work.
ETHICSSTATEMENT
This study evaluates retrieval, reranking, and question-answering systems on released research
benchmarks and introduces no new human-subject study or collection of private user data. RAG
cascades can omit relevant evidence, amplify biases in retrieved corpora, and produce unsupported
answers when deployed beyond the evaluated settings. We therefore report evidence loss together
with answer quality, restrict our conclusions to the declared datasets, readers, budgets, and rerankers,
and recommend application-specific validation and data governance before deployment.
REPRODUCIBILITYSTATEMENT
Appendix A specifies datasets, splits, candidate granularity, model versions, training settings, stage
budgets, evaluation metrics, statistical units, and timing boundaries. Appendix A.2 provides the
training and inference algorithms. The accompanying artifact contains entry points for training,
ranking, NoLiMa, QA, cascade, timing, bootstrap, and result summarization; its records retain
per-example identifiers, selected indices, evidence survival, reader outputs, synchronization flags, and
random seeds. These materials map each reported result to its configuration and evaluation procedure.
REFERENCES
Payal Bajaj, Daniel Campos, Nick Craswell, Li Deng, Jianfeng Gao, Xiaodong Liu, Rangan Ma-
jumder, Andrew McNamara, Bhaskar Mitra, Tri Nguyen, Mir Rosenberg, Xia Song, Alina Stoica,
Saurabh Tiwary, and Tong Wang. MS MARCO: A human generated machine reading compre-
hension dataset.arXiv preprint arXiv:1611.09268, 2016. URL https://arxiv.org/abs/
1611.09268.
Beijing Academy of Artificial Intelligence. bge-small-en-v1.5 model card. Hugging Face, 2023. URL
https://huggingface.co/BAAI/bge-small-en-v1.5. Accessed: 2026-09-24.
Javier Castro, Daniel Gómez, and Juan Tejada. Polynomial calculation of the Shapley value based on
sampling.Computers & Operations Research, 36(5):1726–1730, 2009. doi: 10.1016/j.cor.2008.
04.004.
Yanqiao Chen, Dongsheng Hou, Yuhan Rui, Zhen Cao, and Yepang Liu. Shapley context pruning: A
cooperative game perspective for context reranking and pruning, 2026. URL https://arxiv.
org/abs/2607.16209.
Nadezhda Chirkova, Thibault Formal, Vassilina Nikoulina, and Stéphane Clinchant. Provence: Effi-
cient and robust context pruning for retrieval-augmented generation. InInternational Conference
on Learning Representations (ICLR), 2025. URL https://openreview.net/forum?id=
TDy5Ih78b4. arXiv:2501.16214.
Benjamin Cohen-Wang, Yung-Sung Chuang, and Aleksander Madry. Learning to attribute with
attention, 2025. URLhttps://arxiv.org/abs/2504.13752.
Gordon V . Cormack, Charles L. A. Clarke, and Stefan Büttcher. Reciprocal rank fusion outperforms
Condorcet and individual rank learning methods. InProceedings of the 32nd International ACM
SIGIR Conference on Research and Development in Information Retrieval, pp. 758–759. Associa-
tion for Computing Machinery, 2009. URL https://plg.uwaterloo.ca/~gvcormac/
cormacksigir09-rrf.pdf.
10

Preprint.
Jiale Deng, Yanyan Shen, Ziyuan Pei, Youmin Chen, and Linpeng Huang. Influ-
ence guided context selection for effective retrieval-augmented generation. In
Advances in Neural Information Processing Systems, volume 38, 2025. URL
https://proceedings.neurips.cc/paper_files/paper/2025/hash/
2a07497c94cd24b20faa3fd14d847037-Abstract-Conference.html.
Thao Do, Dinh Phu Tran, An V o, Seon Kwon Kim, and Daeyoung Kim. LooComp: Leverage
leave-one-out strategy to encoder-only transformer for efficient query-aware context compression,
2026. URLhttps://arxiv.org/abs/2603.09222.
Shahul Es, Jithin James, Luis Espinosa Anke, and Steven Schockaert. RAGAs: Automated evaluation
of retrieval augmented generation. InProceedings of the 18th Conference of the European
Chapter of the Association for Computational Linguistics: System Demonstrations, pp. 150–158.
Association for Computational Linguistics, 2024. doi: 10.18653/v1/2024.eacl-demo.16. URL
https://aclanthology.org/2024.eacl-demo.16/.
Gemma Team, Aishwarya Kamath, Johan Ferret, et al. Gemma 3 technical report, 2025. URL
https://arxiv.org/abs/2503.19786.
Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, et al. The Llama 3 herd of models, 2024.
URLhttps://arxiv.org/abs/2407.21783v3.
Xanh Ho, Anh-Khoa Duong Nguyen, Saku Sugawara, and Akiko Aizawa. Constructing a multi-
hop QA dataset for comprehensive evaluation of reasoning steps. InProceedings of the 28th
International Conference on Computational Linguistics, pp. 6609–6625. International Committee
on Computational Linguistics, 2020. doi: 10.18653/v1/2020.coling-main.580. URL https:
//aclanthology.org/2020.coling-main.580/.
Siyuan Huang, Zhiyuan Ma, Jintao Du, Changhua Meng, Weiqiang Wang, Jingwen Leng, Minyi
Guo, and Zhouhan Lin. Gumbel reranking: Differentiable end-to-end reranker optimization. In
Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume
1: Long Papers), pp. 7142–7161. Association for Computational Linguistics, 2025. doi: 10.18653/
v1/2025.acl-long.354. URLhttps://aclanthology.org/2025.acl-long.354/.
Taeho Hwang, Sukmin Cho, Soyeong Jeong, Hoyun Song, SeungYoon Han, and Jong C. Park.
EXIT: Context-aware extractive compression for enhancing retrieval-augmented generation. In
Findings of the Association for Computational Linguistics: ACL 2025, pp. 4895–4924. Association
for Computational Linguistics, 2025. doi: 10.18653/v1/2025.findings-acl.253. URL https:
//aclanthology.org/2025.findings-acl.253/.
Huiqiang Jiang, Qianhui Wu, Chin-Yew Lin, Yuqing Yang, and Lili Qiu. LLMLingua: Compressing
prompts for accelerated inference of large language models. InProceedings of the 2023 Conference
on Empirical Methods in Natural Language Processing (EMNLP), pp. 13358–13376. Association
for Computational Linguistics, 2023. doi: 10.18653/v1/2023.emnlp-main.825. URL https:
//aclanthology.org/2023.emnlp-main.825/.
Vladimir Karpukhin, Barlas Oguz, Sewon Min, Patrick Lewis, Ledell Wu, Sergey Edunov, Danqi
Chen, and Wen tau Yih. Dense passage retrieval for open-domain question answering. In
Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing
(EMNLP), pp. 6769–6781. Association for Computational Linguistics, 2020. doi: 10.18653/v1/
2020.emnlp-main.550. URL https://aclanthology.org/2020.emnlp-main.550/ .
Alex Laitenberger, Christopher D. Manning, and Nelson F. Liu. Stronger baselines for retrieval-
augmented generation with long-context language models. InProceedings of the 2025 Con-
ference on Empirical Methods in Natural Language Processing, pp. 32559–32569. Associa-
tion for Computational Linguistics, 2025. doi: 10.18653/v1/2025.emnlp-main.1656. URL
https://aclanthology.org/2025.emnlp-main.1656/.
Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal,
Heinrich Küttler, Mike Lewis, Wen tau Yih, Tim Rocktäschel, Sebastian Riedel, and Douwe Kiela.
Retrieval-augmented generation for knowledge-intensive NLP tasks. InAdvances in Neural Infor-
mation Processing Systems, volume 33, 2020. URL https://proceedings.neurips.cc/
paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html.
11

Preprint.
Yucheng Li, Bo Dong, Frank Guerin, and Chenghua Lin. Compressing context to enhance in-
ference efficiency of large language models. InProceedings of the 2023 Conference on Em-
pirical Methods in Natural Language Processing (EMNLP), pp. 6342–6353. Association for
Computational Linguistics, 2023. doi: 10.18653/v1/2023.emnlp-main.391. URL https:
//aclanthology.org/2023.emnlp-main.391/.
Fengyuan Liu, Nikhil Kandpal, and Colin Raffel. AttriBoT: A bag of tricks for efficiently approxi-
mating leave-one-out context attribution. InThe Thirteenth International Conference on Learning
Representations, 2025. URLhttps://openreview.net/forum?id=9kJperA2a4.
Siyuan Meng, Junming Liu, Yirong Chen, Song Mao, Pinlong Cai, Guohang Yan, Botian Shi, and
Ding Wang. From ranking to selection: A simple but efficient dynamic passage selector for
retrieval augmented generation, 2025. URLhttps://arxiv.org/abs/2508.09497.
Ali Modarressi, Hanieh Deilamsalehy, Franck Dernoncourt, Trung Bui, Ryan A. Rossi, Se-
unghyun Yoon, and Hinrich Schuetze. NoLiMa: Long-context evaluation beyond literal match-
ing. InProceedings of the 42nd International Conference on Machine Learning, volume
267 ofProceedings of Machine Learning Research, pp. 44554–44570. PMLR, 2025. URL
https://proceedings.mlr.press/v267/modarressi25a.html.
Keerthana Murugaraj, Salima Lamsiyah, and Martin Theobald. RAGVUE: A diagnostic view
for explainable and automated evaluation of retrieval-augmented generation. InProceedings of
the 19th Conference of the European Chapter of the Association for Computational Linguistics
(Volume 3: System Demonstrations), pp. 512–526. Association for Computational Linguistics,
2026. doi: 10.18653/v1/2026.eacl-demo.35. URL https://aclanthology.org/2026.
eacl-demo.35/.
Rodrigo Nogueira and Kyunghyun Cho. Passage re-ranking with BERT, 2019. URL https:
//arxiv.org/abs/1901.04085.
Zhuoshi Pan, Qianhui Wu, Huiqiang Jiang, Menglin Xia, Xufang Luo, Jue Zhang, Qingwei Lin, Victor
Rühle, Yuqing Yang, Chin-Yew Lin, H. Vicky Zhao, Lili Qiu, and Dongmei Zhang. LLMLingua-2:
Data distillation for efficient and faithful task-agnostic prompt compression. InFindings of the
Association for Computational Linguistics: ACL 2024, pp. 963–981. Association for Computational
Linguistics, 2024. doi: 10.18653/v1/2024.findings-acl.57. URL https://aclanthology.
org/2024.findings-acl.57/.
Ioannis Papadimitriou, Ilias Gialampoukidis, Stefanos Vrochidis, and Ioannis Kompatsiaris. RAG
Playground: A framework for systematic evaluation of retrieval strategies and prompt engineering
in RAG systems, 2024. URLhttps://arxiv.org/abs/2412.12322.
Nils Reimers and Iryna Gurevych. Sentence-BERT: Sentence embeddings using siamese BERT-
networks. InProceedings of the 2019 Conference on Empirical Methods in Natural Language
Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-
IJCNLP), pp. 3982–3992. Association for Computational Linguistics, 2019. doi: 10.18653/v1/
D19-1410. URLhttps://aclanthology.org/D19-1410/.
Mattia Rengo, Senad Beadini, Domenico Alfano, and Roberto Abbruzzese. A system for comprehen-
sive assessment of RAG frameworks, 2025. URL https://arxiv.org/abs/2504.07803 .
Stephen Robertson and Hugo Zaragoza. The probabilistic relevance framework: BM25 and beyond.
Foundations and Trends in Information Retrieval, 3(4):333–389, 2009. doi: 10.1561/1500000019.
URLhttps://www.nowpublishers.com/article/DownloadEBook/INR-019.
Keshav Santhanam, Omar Khattab, Jon Saad-Falcon, Christopher Potts, and Matei Zaharia. Col-
BERTv2: Effective and efficient retrieval via lightweight late interaction. InProceedings of the
2022 Conference of the North American Chapter of the Association for Computational Linguis-
tics: Human Language Technologies, pp. 3715–3734. Association for Computational Linguistics,
2022. doi: 10.18653/v1/2022.naacl-main.272. URL https://aclanthology.org/2022.
naacl-main.272/.
12

Preprint.
Lloyd S. Shapley. A value for n-person games. In Harold W. Kuhn and Albert W. Tucker (eds.),
Contributions to the Theory of Games, Volume II, pp. 307–317. Princeton University Press, 1953.
doi: 10.1515/9781400881970-018.
Sebastian Simon, Alina Mailach, Johannes Dorn, and Norbert Siegmund. A methodology for
evaluating RAG systems: A case study on configuration dependency validation, 2024. URL
https://arxiv.org/abs/2410.08801.
Jonghyun Song, Cheyon Jin, Wenlong Zhao, Andrew McCallum, and Jay-Yoon Lee. Compar-
ing neighbors together makes it easy: Jointly comparing multiple candidates for efficient and
effective retrieval. InProceedings of the 2024 Conference on Empirical Methods in Natu-
ral Language Processing, pp. 22255–22269. Association for Computational Linguistics, 2024.
doi: 10.18653/v1/2024.emnlp-main.1242. URL https://aclanthology.org/2024.
emnlp-main.1242/.
Jiashuo Sun, Xianrui Zhong, Sizhe Zhou, and Jiawei Han. DynamicRAG: Leverag-
ing outputs of large language model as feedback for dynamic reranking in retrieval-
augmented generation. InAdvances in Neural Information Processing Systems, volume 38,
2025. URL https://proceedings.neurips.cc/paper_files/paper/2025/
hash/f69d2246a85e28c3e63dee3daf8d4af8-Abstract-Conference.html.
Jiashuo Sun, Pengcheng Jiang, Saizhuo Wang, Jiajun Fan, Heng Wang, Siru Ouyang, Ming Zhong,
Yizhu Jiao, Chengsong Huang, Xueqiang Xu, Pengrui Han, Peiran Li, Jiaxin Huang, Ge Liu,
Heng Ji, and Jiawei Han. Rethinking the reranker: Boundary-aware evidence selection for robust
retrieval-augmented generation, 2026. URLhttps://arxiv.org/abs/2602.03689.
Chihiro Taguchi, Seiji Maekawa, and Nikita Bhutani. Efficient context selection for long-context
QA: No tuning, no iteration, just adaptive- k. InProceedings of the 2025 Conference on Empirical
Methods in Natural Language Processing, pp. 20105–20130. Association for Computational
Linguistics, 2025. doi: 10.18653/v1/2025.emnlp-main.1017. URL https://aclanthology.
org/2025.emnlp-main.1017/.
Yuichi Tateno. OpenProvence: An open-source implementation of efficient and robust context prun-
ing for retrieval-augmented generation, 2025. URL https://github.com/hotchpotch/
open_provence.
Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot, and Ashish Sabharwal. MuSiQue: Mul-
tihop questions via single-hop question composition.Transactions of the Association for
Computational Linguistics (TACL), 10:539–554, 2022. doi: 10.1162/tacl_a_00475. URL
https://aclanthology.org/2022.tacl-1.31/.
Edward Wagstaff, Fabian Fuchs, Martin Engelcke, Ingmar Posner, and Michael A. Osborne. On the
limitations of representing functions on sets. InProceedings of the 36th International Conference
on Machine Learning, volume 97 ofProceedings of Machine Learning Research, pp. 6487–6494.
PMLR, 2019. URLhttps://proceedings.mlr.press/v97/wagstaff19a.html.
Wenhui Wang, Furu Wei, Li Dong, Hangbo Bao, Nan Yang, and Ming Zhou. MiniLM:
Deep self-attention distillation for task-agnostic compression of pre-trained transform-
ers. InAdvances in Neural Information Processing Systems, volume 33, pp. 5776–
5788, 2020. URL https://proceedings.neurips.cc/paper/2020/hash/
3f5ee243547dee91fbd053c1c4a845aa-Abstract.html.
Fangyuan Xu, Weijia Shi, and Eunsol Choi. RECOMP: Improving retrieval-
augmented LMs with context compression and selective augmentation. InThe
Twelfth International Conference on Learning Representations, 2024. URL
https://proceedings.iclr.cc/paper_files/paper/2024/hash/
bda88ed2892f5e61c9a9bf215c566913-Abstract-Conference.html.
Zhilin Yang, Peng Qi, Saizheng Zhang, Yoshua Bengio, William Cohen, Ruslan Salakhutdinov,
and Christopher D. Manning. HotpotQA: A dataset for diverse, explainable multi-hop question
answering. InProceedings of the 2018 Conference on Empirical Methods in Natural Language
Processing (EMNLP), pp. 2369–2380. Association for Computational Linguistics, 2018. doi:
10.18653/v1/D18-1259. URLhttps://aclanthology.org/D18-1259/.
13

Preprint.
Ye Yuan, Mohammad Amin Shabani, and Siqi Liu. Embedding-based context-aware reranker. In
The Fourteenth International Conference on Learning Representations, 2026. URL https:
//openreview.net/forum?id=OBMcxeSK5U.
Manzil Zaheer, Satwik Kottur, Siamak Ravanbakhsh, Barnabas Poczos, Ruslan Salakhutdinov,
and Alexander J. Smola. Deep sets. InAdvances in Neural Information Processing Systems,
volume 30, 2017. URL https://proceedings.neurips.cc/paper/2017/hash/
f22e4747da1aa27e363d86d40ff442fe-Abstract.html.
George Zerveas, Navid Rekabsaz, Daniel Cohen, and Carsten Eickhoff. CODER: An efficient
framework for improving retrieval through COntextual Document Embedding Reranking. In
Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing,
pp. 10626–10644. Association for Computational Linguistics, 2022. doi: 10.18653/v1/2022.
emnlp-main.727. URLhttps://aclanthology.org/2022.emnlp-main.727/.
Yue Zhang, Chengcheng Hu, Yuqi Liu, Hui Fang, and Jimmy Lin. Learning to rank in the age
of Muppets: Effectiveness–efficiency tradeoffs in multi-stage ranking. InProceedings of the
Second Workshop on Simple and Efficient Natural Language Processing, pp. 64–73. Association
for Computational Linguistics, 2021. doi: 10.18653/v1/2021.sustainlp-1.8. URL https://
aclanthology.org/2021.sustainlp-1.8/.
Xinping Zhao, Yan Zhong, Zetian Sun, Xinshuo Hu, Zhenyu Liu, Dongfang Li, Baotian Hu, and
Min Zhang. FunnelRAG: A coarse-to-fine progressive retrieval paradigm for RAG. InFindings
of the Association for Computational Linguistics: NAACL 2025, pp. 3029–3046. Association
for Computational Linguistics, 2025. doi: 10.18653/v1/2025.findings-naacl.165. URL https:
//aclanthology.org/2025.findings-naacl.165/.
14

Preprint.
A EXPERIMENTRESULTS ANDREPRODUCIBILITYDETAILS
A.1 DATASETS, MODELS,ANDTRAININGMETADATA
Table 6: Dataset roles and evaluation units.
Dataset Examples Role Primary metrics
MS MARCO v2.1 452,644 / 25,147 / 25,147 Passage-level train / validation / held-out ranking NPRS, MAP, nDCG, recall
HotpotQA 612 Zero-shot sentence ranking NPRS, MAP, nDCG, recall
2WikiMultiHopQA 7,737 / 600 Zero-shot sentence ranking / cascade QA Ranking, evidence recall, EM/F1
MuSiQue 997 Zero-shot paragraph ranking NPRS, MAP, nDCG, recall
NoLiMa 870 per method/reader 32K sentence-level direct and cascade evaluation Exact retention, answer accuracy, latency
Table 7: Cacheable model and execution metadata.
Component Setting
Frozen encoder MiniLM-L6-v2, 384-dimensional normalized candidate embeddings
Late-interaction endpoint ColBERTv2 MS MARCO checkpoint, 128-dimensional token matrices, exact fixed-pool MaxSim
Feature schema[q, s, q⊙s,|q−s|,cos(q, s)], normalized embeddings, 1,537 dimensions
Learned scorerψ: 1537–896–896–448;ρ: 448–896–448–1; LayerNorm, ReLU, dropout 0.1; 3,394,497 parameters
Training seed 42, 10 epochs, learning rate10−3, weight decay10−4, margin 0.15
Shapley objective 10 sampled permutations per training context; singleton validation/deployment
Pointwise objective singleton credit training; singleton validation
Readersunsloth/gemma-3-12b-it;meta-llama/Llama-3.1-8B-Instruct; bfloat16, greedy decoding
Timing A800 GPU, isolated processes, explicit CUDA synchronization; 50 warm-ups for the unified CE/Provence panel, 3 for ColBERTv2
Validation NPRS selects epoch 5 for Cache-Shapley and epoch 4 for Cache-Pointwise. Both models
use the same split, encoder, feature schema, optimization budget, and validation rule. Primary results
use seed 42; robustness runs repeat both objectives with seeds 123 and 2026. The BGE-small-en-v1.5
control (Beijing Academy of Artificial Intelligence, 2023) retains singleton pointwise training and
tests the learned fusion with a stronger frozen representation.
Reranker implementations.CrossEncoder uses cross-encoder/
ms-marco-MiniLM-L-6-v2 . Provence denotes the OpenProvence checkpoint
hotchpotch/open-provence-reranker-v1-gte-modernbert-base (Tateno,
2025). CrossEncoder scores query–sentence pairs independently. OpenProvence receives the
entire admitted, pre-split context and returns aligned sentence scores. Within a cascade this
context follows coarse-score order; the final reader input returns to source order. ColBERTv2 uses
colbert-ir/colbertv2.0 , exact MaxSim, and CPU-cached fp16 document-token matrices.
The single-vector cache stores normalized float32 sentence embeddings on CPU.
MS MARCO training-context construction.The loader reads the Hugging Face
microsoft/ms_marco v2.1 training split in release order and retains every nonempty
passage_text longer than ten stripped characters as one candidate ci. Its released
is_selected flag supplies yi∈ {0,1} . All retained yi=1passages form P, and all re-
tained yi=0passages form D. Training negatives consist exclusively of released within-context
yi=0passages. Passage granularity follows the release’s passage-level annotation; sentence-level
propagation would introduce unverified supervision. We keep contexts with at least one positive and
2–50 retained candidates. The pairwise loss averages all within-context pairs in P × D ; a context
with an empty side contributes zero loss. Filtering yields 502,938 contexts, deterministically sliced in
release order into 452,644/25,147/25,147 training/validation/held-out contexts. The unchanged scorer
is then evaluated in zero-shot mode on dataset-native units, yielding passage-to-sentence transfer on
HotpotQA, 2WikiMultiHopQA, NoLiMa, and the sentence-level cascades, and passage-to-paragraph
transfer on MuSiQue.
Evaluation protocols and statistical units.Ranking uses the complete 25,147-query MS MARCO
held-out split and the fixed HotpotQA, 2WikiMultiHopQA, and MuSiQue splits in Table 6. NoLiMa
crosses all 58 official tests with five book haystacks and three insertion depths at 32K, yielding 870
matched outcomes per method and reader. Direct selection and every final cascade output obey the
same 30% token cap. Extractive methods reuse fixed selections across readers and reproduce identical
15

Preprint.
retention, so only the reader changes in their cross-reader comparisons. The primary cascades admit
50% of sentences to CrossEncoder or Provence; the auxiliary CrossEncoder sweep compares 50%
and 70%. The ColBERTv2 extension uses the released MS MARCO checkpoint and exact MaxSim
over the fixed sentence pool. Its two-stage panel admits 50% or 70% to ColBERTv2; its three-stage
panel admits 70% to ColBERTv2 and 50% to CrossEncoder or Provence. This evaluation covers
fixed-pool reranking and does not include corpus-scale PLAID indexing. The 2Wiki experiment fixes
600 validation questions, admits 70% of the original sentences to the precise stage, and retains 50%
of the original sentence count after that stage.
Full-ranking metrics are macro-averaged over contexts. NPRS is 1−1
n|P|P
i∈Prank(i) for zero-
indexed descending ranks; MAP, nDCG, nDCG@10, and evidence recall provide standard ranking
views. Reader metrics are computed after restoring selected units to source order. Paired intervals
resample queries. NoLiMa resamples 290 haystack–test clusters and keeps all three depths of a
cluster together. Timing runs each method in an isolated process on the same A800 GPU model,
uses the warm-up counts in Table 7, explicitly synchronizes CUDA, and includes query encoding,
cache-miss candidate encoding, coarse scoring, Top- K, precise reranking, budget selection, and
context materialization. Model loading and shared input parsing precede the timed region. Candidate
embeddings are cached lazily; aggregate timing includes initial corpus-indexing requests, while
warm-cache statistics exclude cache misses. Speedups divide mean latencies; p50 and p95 are
reported separately.
Table 8: QA prompt design and decoding settings. Max is the maximum number of generated tokens.
Evaluation Prompt instruction Max Temp.
2WikiMH, Gemma Answer from the retained context with a concise 1–5 word
response; return only “yes” or “no” for binary questions.64 0.0
NoLiMa, Gemma Follow the official test prompt and return a concise answer used
by answer-containment scoring.192 0.0
NoLiMa, Llama The same official test prompt and answer-containment scoring
used for Gemma.192 0.0
These settings define reproducible comparisons with explicit data, model, budget, decoding, and
timing choices.
A.2 ALGORITHMICPROCEDURES
The procedures below separate three reusable operations: context-unit credit computation, matched
cacheable training under a specified credit objective, and deployment in a coarse-to-precise cascade.
Training-credit computation is the only objective-specific step; both learned models enter the same
cacheable cascade with singleton scores.
Algorithm 1Shapley or Singleton Credit Readout
Require:Value functionv θ, candidatesC={c i}n
i=1, permutationsM, moder
1:ifr= Singletonthen
2:return[v θ({c1}), . . . , v θ({cn})]
3:end if
4:ϕ i←0for everyi
5:form= 1, . . . , Mdo
6: sample a uniform permutationπof{1, . . . , n};S← ∅;u←v θ(∅)
7:foriin the orderπdo
8:u′←vθ(S∪ {c i});ϕ i←ϕ i+ (u′−u)/M
9:S←S∪ {c i};u←u′
10:end for
11:end for
12:return[ϕ 1, . . . , ϕ n]
16

Preprint.
Algorithm 2Matched Pointwise or Shapley Credit Training
Require:Training contexts(q, C,P,D), frozen encoderE, objectiveo, marginϵ
1:foreach minibatchdo
2:foreach context(q, C,P,D)do
3: encodeqonce and retrieve cached candidate vectors; construct pair featuresx i
4: build the set valuev θ(S) =ρ(P
i∈Sψ(xi))
5:ifo= Pointwisethen
6:r i←vθ({ci})for everyi
7:else
8:r←CREDITREADOUT(v θ, C, M,Shapley)
9:end if
10:if|P||D|>0then
11:L ←1
|P||D|P
i∈PP
j∈Dmax{0, ϵ−r i+rj}
12:else
13:L ←0
14:end if
15:end for
16: updateθwith the minibatch mean loss
17:end for
18:returnvalidation-selected parametersθ
Algorithm 3Cacheable Semantic Cascade Inference
Require: Query q, candidates C, cached vectors {zi}, coarse model vθ, precise reranker h, coarse fraction α,
final budgetB
1: encodeqonce; constructx i= [z q;zi;zq⊙zi;|zq−zi|; cos(z q, zi)]
2:si←vθ({ci})for every candidate
3:C 1←Topmin(n,max(1,round(αn))) (C;s)
4: evaluate precise scorest←h(q, C 1)for the admitted candidates
5:C 2←BudgetTopB(C1;t)
6: restore the source order ofC 2andreturnC 2
A.3 STANDARDRANKINGMETRICS
For contexts containing only positive or only negative labels, the evaluator assigns NPRS 0.5. Ranking
recall at fraction rusesmax(1,⌊rn⌋) candidates; the sentence-count reader budgets use rounding as
specified in Section 3.
Table 9: Held-out MS MARCO metrics for the cacheable models and frozen MiniLM cosine.
Method NPRS MAP nDCG@10 R@30%
Frozen MiniLM cosine 0.8352 0.6085 0.7058 0.7448
Cache-Pointwise0.84790.6303 0.72250.7689
Cache-Shapley 0.84770.6314 0.72330.7681
Table 10: Zero-shot ranking metrics for cacheable models. Values use fixed dataset splits and no
target-dataset tuning.
Dataset Method NPRS MAP nDCG@10 R@30%
HotpotQAMiniLM 0.8109 0.5097 0.5960 0.7328
Cache-PW 0.83210.5406 0.63360.7683
Cache-Sh.0.83270.5367 0.62960.7739
2WikiMHMiniLM 0.8253 0.6134 0.7017 0.7462
Cache-PW 0.8388 0.6331 0.7211 0.7622
Cache-Sh.0.8389 0.6335 0.7212 0.7637
MuSiQueMiniLM0.7478 0.5465 0.6449 0.6459
Cache-PW 0.7305 0.5122 0.6092 0.6275
Cache-Sh. 0.7285 0.5066 0.6050 0.6140
17

Preprint.
Across the reported ranking metrics, both learned scorers improve on frozen MiniLM on MS MARCO,
HotpotQA, and 2WikiMultiHopQA, while MuSiQue consistently favors frozen cosine.
A.4 STRONGER-ENCODERCONTROL
Table 11: Seed-42 BGE-small-en-v1.5 control. The frozen cosine and learned pointwise head share
the revision-locked encoder and query prefix. ∆is learned minus cosine. NoLiMa uses the same 32K
inputs, 30% token cap, and Gemma 3 12B reader as the main evaluation.
Evaluation Metric BGE cosine BGE-PW∆
MS MARCO NPRS 0.84720.8598+0.0126
HotpotQA NPRS 0.86210.8665+0.0044
2WikiMH NPRS 0.86380.8731+0.0093
MuSiQue NPRS0.78590.7395−0.0464
NoLiMa Retention (%) 72.5378.28+5.75
NoLiMa QA (%)29.3128.28−1.03
The learned BGE head improves held-out MS MARCO NPRS by 0.0126 [0.0113, 0.0140] and
2WikiMultiHopQA by 0.0093 [0.0081, 0.0105]. Its HotpotQA NPRS difference is 0.0044 [ −0.0001 ,
0.0090], and MuSiQue favors frozen cosine by 0.0464 [0.0399, 0.0529]. On NoLiMa, the learned
head raises exact retention by 5.75 points and changes reader accuracy by −1.03 points. We do not
evaluate a matched BGE Shapley model. This control shows that the learned head’s benefit depends
on the target task and that higher evidence retention need not improve reader accuracy.
A.5 NOLIMADIRECTREFERENCES ANDCASCADEDECOMPOSITION
Table 12: Direct NoLiMa 32K performance under a 30% token cap. Retention is reader-independent;
QA is answer accuracy over the same 870 outcomes with Gemma 3 12B (G) and Llama 3.1 8B (L).
LLMLingua2 performs token-level compression, and QC-SCP from Chen et al. (2026) was evaluated
only with Gemma.
Method Retention QA-G QA-L
Random 28.51 13.68 11.38
BM25 31.61 15.52 6.44
LLMLingua2 – 16.09 12.76
CrossEncoder 50.69 21.49 19.66
Provence 50.34 22.30 16.44
Frozen MiniLM cosine 72.18 27.70 21.49
QC-SCP-Singleton 58.05 27.59 –
Cache-Shapley 76.44 30.34 20.69
Cache-Pointwise 86.09 31.49 26.55
Table 13: Complete NoLiMa 32K cascade panel with Gemma 3 12B. Latency is synchronized
p50 online pruning time; speedup divides the corresponding direct reranker’s mean latency by the
cascade’s mean latency. Peak memory is the maximum per-request allocated GPU-memory peak.
Retention and QA use the same 870 paired contexts.
Precise stage Coarse stage p50 ms Speedup Peak GiB Retention QA
CrossEncoderNone 237.0 1.00×0.27 0.5069 0.2149
BM25 152.1 1.55×0.27 0.4471 0.1931
MiniLM 183.0 1.27×0.81 0.6655 0.2609
Cache-Shapley 151.3 1.57×0.82 0.7057 0.2552
Cache-Pointwise 149.6 1.58×0.820.7253 0.2851
ProvenceNone 755.0 1.00×32.17 0.5034 0.2230
BM25 482.0 1.68×23.74 0.4069 0.1966
MiniLM 456.5 1.74×19.290.6897 0.2736
Cache-Shapley421.9 1.88×19.73 0.7023 0.2897
Cache-Pointwise428.5 1.86×19.890.7713 0.3172
18

Preprint.
Table 14: Detailed NoLiMa cascade timing and evidence decomposition. Coarse retention is evidence
survival after the first stage. Final-given-coarse is the conditional survival rate through the precise
stage.
Precise Coarse p95 ms Coarse ret. Final ret. Final given coarse Token load
CrossEncoderBM25 173.9 0.6230 0.4471 0.7177 0.585
MiniLM 245.5 0.8632 0.6655 0.7710 0.493
Cache-PW 166.20.9713 0.72530.7467 0.515
Cache-Sh. 166.9 0.8874 0.70570.79530.504
ProvenceBM25 532.4 0.6230 0.4069 0.6531 0.585
MiniLM 484.8 0.8632 0.68970.79890.493
Cache-PW 448.10.9713 0.77130.7941 0.515
Cache-Sh.445.30.8874 0.7023 0.7915 0.504
The five initial corpus-indexing requests are included in aggregate means and excluded by the warm-
cache definition. Candidate encoding on cache misses is timed; model loading remains outside the
online timing boundary. Direct CrossEncoder and Provence p95 latencies are 267.8 and 980.4 ms.
Their cacheable pointwise cascades reduce p95 latency to 166.2 and 448.1 ms.
Table 15: Paired NoLiMa stage contrasts with Gemma. Entries are percentage-point difference [95%
cluster-bootstrap interval] over 870 matched contexts. Coarse contrasts compare with the precise-only
system; precise contrasts compare with the corresponding coarse-only system.
g h∆Ret
g ∆Ret
h ∆QA
g ∆QA
h
Cache-PW CrossEncoder +21.84 [18.39, 25.29]−13.56[−17.13,−10.11] +7.01 [4.37, 9.77]−2.99[−5.86,−0.11]
Cache-Sh. CrossEncoder +19.89 [16.32, 23.68]−5.86[−9.20,−2.53] +4.02 [1.15, 6.90]−4.83[−7.70,−2.07]
Cache-PW Provence +26.78 [22.53, 30.92]−8.97[−12.18,−5.75] +9.43 [6.44, 12.41] +0.23 [−2.30, 2.87]
Cache-Sh. Provence +19.89 [15.29, 24.25]−6.21[−9.66,−2.87] +6.67 [3.79, 9.54]−1.38[−3.80, 1.15]
Table 16: Complete NoLiMa knowledge-type answer accuracy with 95% haystack–test cluster-
bootstrap intervals, in percent. Ret. is exact evidence retention. Common and World contain 240 and
630 outcomes.
Method Common Acc. [95% CI] Common Ret. World Acc. [95% CI] World Ret.
Random 20.00 [14.58, 25.83] 27.08 11.27 [8.73, 13.81] 29.05
BM25 37.50 [33.33, 41.67] 49.17 7.14 [5.08, 9.52] 24.92
LLMLingua2 27.92 [21.67, 34.58] – 11.59 [9.05, 14.29] –
CrossEncoder 45.42 [37.50, 53.75] 70.42 12.38 [9.52, 15.40] 43.17
Provence 42.92 [35.42, 50.42] 70.83 14.44 [11.59, 17.62] 42.54
Cache-Shapley 51.25 [44.58, 57.92] 95.00 22.38 [18.57, 26.19] 69.37
Cache-Pointwise 49.17 [42.92, 55.83]95.42 24.76 [20.63, 28.89] 82.54
Cache-Sh.→CE 46.67 [40.42, 52.92] 85.42 17.46 [14.13, 20.95] 64.92
Cache-PW→CE 47.92 [40.42, 55.00] 85.00 21.11 [17.46, 24.92] 67.78
Cache-Sh.→Prov. 54.17 [46.67, 61.67] 88.33 19.37 [15.87, 23.02] 63.33
Cache-PW→Prov.54.58 [47.92, 61.25]93.75 23.02 [19.05, 26.98] 70.79
Table 17: NoLiMa evidence-transition rates by knowledge type. CERR and CEBR use the correspond-
ing precise-only reranker as reference; all entries are percent [95% haystack–test cluster-bootstrap
interval]. The net column is the resulting final-retention contrast in percentage points.
Coarse Precise Slice Miss/HitnCERR CEBR Net∆Ret
g
Cache-PW CrossEncoder Common 71/169 49.30 [37.88, 61.43] 0.00 [0.00, 0.00] +14.58 [10.00, 19.58]
Cache-PW CrossEncoder World 358/272 44.41 [38.04, 50.99] 1.47 [0.34, 3.10] +24.60 [20.48, 29.05]
Cache-Sh. CrossEncoder Common 71/169 50.70 [38.89, 62.82] 0.00 [0.00, 0.00] +15.00 [10.00, 20.00]
Cache-Sh. CrossEncoder World 358/272 43.30 [37.01, 49.71] 6.62 [3.64, 10.00] +21.75 [17.30, 26.35]
Cache-PW Provence Common 70/170 88.57 [81.82, 95.00] 4.12 [1.60, 7.27] +22.92 [16.25, 30.00]
Cache-PW Provence World 362/268 65.47 [60.16, 70.64] 22.01 [16.73, 27.59] +28.25 [23.02, 33.33]
Cache-Sh. Provence Common 70/170 77.14 [68.06, 86.30] 7.06 [2.76, 12.57] +17.50 [10.42, 24.17]
Cache-Sh. Provence World 362/268 55.25 [49.36, 61.26] 25.75 [19.62, 32.44] +20.79 [15.24, 26.19]
19

Preprint.
020406080100Rate (%)Precise reference: CrossEncoder Precise reference: Provence
49.30
0.00
Cache-PW
Common
Miss/Hit n: 71/169
Net Delta Ret: +14.58
[10.00, 19.58]44.41
1.47
Cache-PW
World
Miss/Hit n: 358/272
Net Delta Ret: +24.60
[20.48, 29.05]50.70
0.00
Cache-Sh.
Common
Miss/Hit n: 71/169
Net Delta Ret: +15.00
[10.00, 20.00]43.30
6.62
Cache-Sh.
World
Miss/Hit n: 358/272
Net Delta Ret: +21.75
[17.30, 26.35]88.57
4.12
Cache-PW
Common
Miss/Hit n: 70/170
Net Delta Ret: +22.92
[16.25, 30.00]65.47
22.01
Cache-PW
World
Miss/Hit n: 362/268
Net Delta Ret: +28.25
[23.02, 33.33]77.14
7.06
Cache-Sh.
Common
Miss/Hit n: 70/170
Net Delta Ret: +17.50
[10.42, 24.17]55.25
25.75
Cache-Sh.
World
Miss/Hit n: 362/268
Net Delta Ret: +20.79
[15.24, 26.19]
CERR: repaired reference misses CEBR: broken reference hits
Figure 3: NoLiMa evidence-transition rates by knowledge type. Blue bars show CERR, the fraction
of precise-only reference misses repaired by the cascade; purple bars show CEBR, the fraction of
reference hits broken by the cascade. Error bars denote 95% haystack–test cluster-bootstrap intervals.
Labels below each group report the Miss/Hit denominator and the resulting net retention contrast.
Table 18: Unified NoLiMa component timing in milliseconds. S1 and S2 are mean coarse- and precise-
stage times; p50 and p95 cover the complete synchronized online pruning boundary. Cacheable
semantic methods store 1,536 bytes per sentence; BM25 has no dense-vector cache.
Precise Coarse S1 mean S2 mean p50 p95
CrossEncoderBM25 13.7 124.4 152.1 173.9
MiniLM 10.6 162.7 183.0 245.5
Cache-PW 16.3 119.3149.6 166.2
Cache-Sh. 16.5 120.5 151.3 166.9
ProvenceBM25 14.7 433.6 482.0 532.4
MiniLM 10.9 418.6 456.5 484.8
Cache-PW 16.9 383.9 428.5 448.1
Cache-Sh. 17.0 378.9421.9 445.3
The 10.6–17.0 ms first-stage means are small relative to the precise stage. The speedup arises from
reducing the candidate context processed by the precise reranker, after accounting for online query
encoding, cached-feature fusion, selection, and context construction. The 1,536-byte sentence cache
equals 1.536 GB per million sentences in decimal units. The reported aggregate latency includes lazy
cache construction on first use; warm-cache latency measures reuse of those stored embeddings.
Table 19: CrossEncoder coarse-load sensitivity on the same 870 NoLiMa contexts. The final token
cap remains 30%. These measurements come from one matched operating-point sweep; the unified
50% rerun in Table 13 supplies the headline timing.
Coarse objective Admitted Retention p50 ms p95 ms
Cache-Pointwise 50%0.7253 150.4 161.9
Cache-Pointwise 70% 0.6276 191.0 205.6
Cache-Shapley 50%0.7057 147.1 159.6
Cache-Shapley 70% 0.6333 187.6 201.7
20

Preprint.
Sending more candidates to CrossEncoder increases precise-stage mean time from 119.1 to 161.5
ms for Cache-Pointwise and from 116.4 to 158.3 ms for Cache-Shapley. Final evidence retention
simultaneously falls by 9.77 and 7.24 points. The precise stage can reorder an enlarged candidate set
in a way that removes evidence under the same final token cap. The reported operating point uses the
fixed 50% load; we do not optimize this budget.
Across the two tested loads, admitting fewer candidates to CrossEncoder improves both final evidence
retention and online pruning latency.
A.6 COMPLETEFIVE-HAYSTACKNOLIMARESULTS
Table 20: Complete NoLiMa 32K results by book with Gemma 3 12B. Each entry is answer accuracy
/ exact evidence retention in percent under the matched 30% token cap; exact sentence retention
is undefined for LLMLingua2’s token-compressed text and marked “–”. Sh., PW, CE, and Prov.
abbreviate Shapley, pointwise, CrossEncoder, and Provence. All rows use the same 58 tests, five
books, and three insertion depths.
Method Book 1 Book 2 Book 3 Book 4 Book 5 All Tok.
Baselines and precise rerankers
Random 11.49/24.71 13.79/29.89 12.64/29.31 15.52/28.74 14.94/29.89 13.68/28.51 28.41
BM25 12.07/33.33 13.79/31.61 14.37/24.14 16.09/31.03 21.26/37.93 15.52/31.61 28.69
LLMLingua2 21.26/– 16.67/– 13.22/– 13.79/– 15.52/– 16.09/– 27.84
CrossEncoder 21.84/52.87 22.41/54.02 16.67/44.83 26.44/60.92 20.11/40.80 21.49/50.69 27.52
Provence 22.99/39.08 20.11/42.53 20.11/43.10 26.44/85.63 21.84/41.38 22.30/50.34 28.40
Cacheable direct rerankers and cascades
Frozen MiniLM 25.29/73.56 28.16/70.11 27.01/72.41 24.71/68.97 33.33/75.86 27.70/72.18 28.50
Cache-Sh. 31.61/87.36 33.33/67.24 27.59/69.54 29.89/75.86 29.31/82.18 30.34/76.44 28.44
Cache-PW 33.33/94.83 31.61/83.91 28.16/82.18 28.74/81.03 35.63/88.51 31.49/86.09 28.49
Cache-Sh.→CE 29.31/81.61 21.84/66.09 21.84/63.79 26.44/74.14 28.16/67.24 25.52/70.57 28.12
Cache-PW→CE 31.61/83.33 32.18/75.29 24.14/66.67 29.31/77.01 25.29/60.34 28.51/72.53 28.14
Cache-Sh.→Prov. 33.33/78.74 26.44/62.07 26.44/67.24 25.29/75.29 33.33/67.82 28.97/70.23 28.42
Cache-PW→Prov. 34.48/83.91 29.89/74.14 32.18/71.84 28.74/83.33 33.33/72.41 31.72/77.13 28.45
The book-level results separate isolated outliers from systematic behavior. Direct Provence reaches
85.63% retention on Book 4 and 39.08–43.10% on four other books. Frozen MiniLM already
provides a strong semantic control at 27.70% aggregate QA and 72.18% retention. Cache-Pointwise
improves its QA point estimate on every book by 1.15–8.04 points, retains 81.03–94.83% of exact
evidence across the five books, and supplies the highest aggregate direct result. Cache-Shapley
has higher direct QA than Cache-Pointwise on Books 2 and 4; Cache-Pointwise leads on Books 1,
3, and 5 and retains more evidence on every book. Its Provence cascade raises aggregate QA to
31.72% and gains on Books 1 and 3, leaves Book 4 unchanged, and loses on Books 2 and 5 relative
to direct Cache-Pointwise. The exact ranking and reader outcomes depend on the haystack and the
second-stage reranker. Across these variations, the cacheable coarse stage provides broad evidence
coverage.
Table 21: Complete NoLiMa 32K results by book with Llama 3.1 8B as reader. Each entry is answer
accuracy / exact evidence retention in percent under the same 30% token cap; extractive methods
reuse the Gemma selections. LLMLingua2 retention is undefined because it compresses within
sentences. Tok. is the realized reader-context token ratio.
Method Book 1 Book 2 Book 3 Book 4 Book 5 All Tok.
Random 9.77/24.71 12.64/29.89 8.62/29.31 10.92/28.74 14.94/29.89 11.38/28.51 28.41
BM25 4.60/33.33 5.75/31.61 4.60/24.14 6.32/31.03 10.92/37.93 6.44/31.61 28.69
LLMLingua2 15.52/– 9.77/– 17.24/– 7.47/– 13.79/– 12.76/– 27.84
CrossEncoder 21.26/52.87 19.54/54.02 14.94/44.8324.71/60.92 17.82/40.80 19.66/50.69 27.52
Provence 13.22/39.08 16.67/42.53 16.09/43.10 18.97/85.63 17.24/41.38 16.44/50.34 28.40
Frozen MiniLM 24.71/73.56 22.99/70.11 17.24/72.41 13.79/68.97 28.74/75.86 21.49/72.18 28.50
Cache-Sh. 26.44/87.36 21.26/67.24 13.22/69.54 17.24/75.86 25.29/82.18 20.69/76.44 28.44
Cache-PW33.33/94.8328.74/83.91 19.54/82.18 18.97/81.0332.18/88.5126.55/86.09 28.49
Cache-Sh.→CE 24.14/81.61 18.97/66.09 17.24/63.79 19.54/74.14 26.44/67.24 21.26/70.57 28.12
Cache-PW→CE 31.03/83.33 24.14/75.2921.84/66.67 20.11/77.01 25.29/60.34 24.48/72.53 28.14
Cache-Sh.→Prov. 21.26/78.74 16.67/62.07 15.52/67.24 20.11/75.29 28.16/67.82 20.34/70.23 28.42
Cache-PW→Prov. 24.14/83.91 20.69/74.14 13.79/71.84 20.69/83.33 29.89/72.41 21.84/77.13 28.45
21

Preprint.
The reader substitution preserves the central coarse-stage result. Direct Cache-Pointwise remains
the strongest aggregate method and improves over frozen MiniLM by 5.06 points [2.41, 7.70]. Its
CrossEncoder and Provence cascades improve their direct precise stages by 4.83 [1.95, 7.93] and
5.40 points [2.64, 8.16], respectively. Relative to direct Cache-Pointwise, CrossEncoder changes
QA by −2.07 points [ −4.94 , 0.80], and Provence by −4.71 [−7.47 ,−1.95 ]. Book 3 favors the
CrossEncoder cascade and Book 4 favors direct CrossEncoder; Cache-Pointwise leads on Books 1, 2,
and 5. Cross-reader agreement therefore supports the coarse scorer, and cross-reader and cross-book
variation localizes compatibility to the downstream pairing.
A.7 COMPLETEQUESTION-TYPERESULTS
Table 22: Cacheable NoLiMa results by question structure with Gemma 3 12B. Each cell is answer
accuracy / exact evidence retention in percent. One-hop, two-hop, and two-hop2 contain 480, 300,
and 90 outcomes.
Method One-hop Two-hop Two-hop2
Cache-Shapley 38.13 / 83.75 22.00 / 79.33 16.67 / 27.78
Cache-Pointwise39.17 / 93.33 23.00 / 86.00 18.89 / 47.78
Cache-Sh.→CE 33.54 / 80.83 15.67 / 63.67 15.56 / 38.89
Cache-PW→CE37.92 / 84.58 16.67/ 61.6717.78 / 44.44
Cache-Sh.→Prov. 37.29 / 78.33 19.67 / 68.00 15.56 / 34.44
Cache-PW→Prov.41.46 / 83.96 20.67 / 73.67 16.67 / 52.22
Cache-Pointwise retains more evidence than Cache-Shapley for every question structure. The margin
is largest on two-hop2, where direct retention rises from 27.78% to 47.78%. After Cache-Pointwise,
Provence raises one-hop answer accuracy from 39.17% to 41.46%, lowers two-hop accuracy from
23.00% to 20.67%, and retains fewer needles than the direct coarse reranker. Question structure
therefore exposes the same division observed by knowledge type: the coarse objective controls
coverage, and the precise stage reshapes the surviving context for the reader.
A.8 ADDITIONAL2WIKIMULTIHOPQA PAIREDSTATISTICS
Cache-Pointwise followed by Provence improves F1 by 0.0411 [0.0037, 0.0780] and evidence recall
by 0.0771 [0.0512, 0.1025] relative to direct Provence. Cache-Shapley improves evidence recall by
0.0842 [0.0600, 0.1087]. Relative to MiniLM followed by Provence, Cache-Pointwise improves
evidence recall by 0.0250 [0.0083, 0.0421], and Cache-Shapley improves it by 0.0321 [0.0138,
0.0500].
For CrossEncoder, MiniLM, Cache-Pointwise, and Cache-Shapley all have F1 intervals that overlap
direct CrossEncoder. BM25 reduces F1 by 0.0532 [ −0.0837 ,−0.0234 ] and evidence recall by 0.1125
[−0.1317 ,−0.0933 ]. The mean selected-set Jaccard with direct CrossEncoder is 0.871 for MiniLM,
0.855 for Cache-Pointwise, and 0.845 for Cache-Shapley.
Semantic coarse selection therefore improves the Provence evidence set, while it does not significantly
change CrossEncoder F1 at the tested budget.
22

Preprint.
A.9 EVIDENCE-FIXEDREADERDIAGNOSTIC
Table 23: HotpotQA reader diagnostic on 612 held-out examples. Every selector receives all annotated
evidence; distractors are selected under a 50% token cap. Three examples whose evidence alone
exceeds the cap retain evidence only. Across selectors, only the selected distractors differ. ∆is
answer accuracy relative to evidence-only context, with a paired 95% bootstrap interval. QC denotes
the query-conditioned SCP models from Chen et al. (2026).
Context construction Accuracy (%)∆[95% CI]
Evidence only67.650.00
Random distractors 62.25−5.39[−8.01,−2.78]
BM25 distractors 62.58−5.07[−7.84,−2.29]
MiniLM distractors 61.76−5.88[−8.99,−2.94]
QC-SCP-Shapley distractors 62.09−5.56[−8.50,−2.78]
QC-SCP-Singleton distractors 63.24−4.41[−7.03,−1.80]
QC-Pointwise distractors 63.40−4.25[−7.03,−1.63]
CrossEncoder distractors 61.76−5.88[−8.82,−3.10]
Provence distractors 62.25−5.39[−8.01,−2.78]
The control changes reader input after fixing evidence recall. Every distractor-augmented context
lowers answer accuracy relative to evidence alone, establishing a 4.25–5.88 point distractor cost in
this protocol. QC-Pointwise and QC-SCP-Singleton differ by 0.16 points [ −1.80 , 2.12], so selector
choice has no significant effect in this diagnostic. The experiment establishes the gap between fixed
evidence recall and reader accuracy.
B SUPPLEMENTARYEXPERIMENTS
B.1 LATE-INTERACTIONENDPOINT ANDTHREE-STAGECASCADES
Table 24: ColBERTv2 endpoint and depth-extension panel on NoLiMa 32K. Speedup divides the
direct endpoint’s mean latency by each composition’s mean latency. Direct ColBERTv2 comes from
this panel; the CrossEncoder and Provence references use the unified timing run in Table 13. Latency
includes cache-miss document-token encoding and online selection. Ret. is exact evidence retention
under the common 30% token cap. PW and Sh. abbreviate Cache-Pointwise and Cache-Shapley.
Composition Fusion Col. loadhload p50 ms Speedup Ret.
ColBERTv2 as the final endpoint
Direct ColBERTv2 – 100% – 97.7 1.00×0.7897
Random 50→ColBERTv2 Hard 50% – 59.9 1.71×0.4701
BM25 50→ColBERTv2 Hard 50% – 72.6 1.40×0.5805
MiniLM 50→ColBERTv2 Hard 50% – 68.0 1.43×0.8149
PW50→ColBERTv2 Hard 50% – 83.8 1.18×0.9149
Sh.50→ColBERTv2 Hard 50% – 72.6 1.35×0.8391
PW70→ColBERTv2 Hard 70% – 87.6 1.13×0.8667
Sh.70→ColBERTv2 Hard 70% – 87.7 1.13×0.8460
PW50→ColBERTv2 RRF 50% – 72.7 1.36×0.9230
Sh.50→ColBERTv2 RRF 50% – 73.1 1.35×0.8529
ColBERTv2 before a joint precise reranker
ColBERTv2 50→CrossEncoder Hard 100% 50% 212.7 1.12×0.6690
PW70→ColBERTv2 50→CrossEncoder Hard 70% 50% 203.2 1.18×0.6885
Sh.70→ColBERTv2 50→CrossEncoder Hard 70% 50% 203.1 1.17×0.6977
ColBERTv2 50→Provence Hard 100% 50% 505.3 1.57×0.7138
PW70→ColBERTv2 50→Provence Hard 70% 50% 497.4 1.59×0.7437
Sh.70→ColBERTv2 50→Provence Hard 70% 50% 493.6 1.62×0.7310
23

Preprint.
ColBERTv2 supplies a multi-vector semantic interface between reusable single-vector scoring and
joint query–candidate encoding. Table 24 evaluates it first as the final reranking endpoint and then
as a middle stage. Every row uses the same 870 NoLiMa contexts and 30% final token cap. Hard
cascades retain the final-stage ordering within the admitted set; RRF combines the upstream and
ColBERTv2 ranks with k= 60 . The percentages under “Col. load” and “ hload” are fractions of the
original sentence pool scored by ColBERTv2 and the final CrossEncoder or Provence stage.
Table 25: Paired ColBERTv2 endpoint contrasts on NoLiMa 32K. Entries are percentage-point
differences [95% haystack–test cluster-bootstrap interval] over the same 870 outcomes.
Comparison∆Retention [95% CI]∆QA [95% CI]
PW Hard−Direct ColBERTv2 +12.53 [9.31, 15.75] +4.60 [2.07, 7.24]
PW RRF−Direct ColBERTv2 +13.33 [9.77, 16.90] +4.60 [1.95, 7.24]
Sh. RRF−Direct ColBERTv2 +6.32 [2.30, 10.34] +4.14 [1.26, 7.01]
Sh. RRF−Sh. Hard +1.38 [−0.34, 3.22] +1.38 [−0.34, 3.10]
PW RRF−PW Hard +0.80 [−1.15, 2.76] 0.00 [−1.95, 2.07]
Sh. RRF−PW RRF−7.01[−9.31,−4.83]−0.46[−2.76, 1.72]
Table 26 organizes each row by the removed stage and exposes every directional contrast. Each
three-stage Cache-Pointwise chain has three matched references: ColBERTv2 50→h removes Cache-
Pointwise; Cache-Pointwise 50→h removes ColBERTv2 while preserving the 50% endpoint load;
and Cache-Pointwise 70→ColBERTv2 removes the endpoint while preserving the 70% ColBERTv2
load. Repeating each chain outcome across these rows makes every directional contrast explicit.
Table 26: Key Gemma outcomes and matched stage-removal contrasts for the ColBERTv2 extension.
Ret./QA are the chain’s absolute exact retention and answer accuracy. Each ∆subtracts the named
removal reference from the chain. All systems use the same 870 examples and 30% final token cap.
Evaluated chain Removed Reference chain Ret. QA∆Ret.∆QA
Direct ColBERTv2 – – 0.7897 0.2954 – –
PW50→ColBERTv2 PW Direct ColBERTv2 0.9149 0.3414 +0.1253 +0.0460
PW70→ColBERTv2 – – 0.8667 0.3310 – –
ColBERTv2 50→CrossEncoder ColBERTv2 Direct CrossEncoder 0.6690 0.2724 +0.1621 +0.0575
ColBERTv2 50→CrossEncoder CrossEncoder Direct ColBERTv2 0.6690 0.2724−0.1207−0.0230
PW70→ColBERTv2 50→CrossEncoder PW ColBERTv2 50→CrossEncoder 0.6885 0.2678 +0.0195−0.0046
PW70→ColBERTv2 50→CrossEncoder ColBERTv2 PW 50→CrossEncoder 0.6885 0.2678−0.0368−0.0172
PW70→ColBERTv2 50→CrossEncoder CrossEncoder PW 70→ColBERTv2 0.6885 0.2678−0.1782−0.0632
ColBERTv2 50→Provence ColBERTv2 Direct Provence 0.7138 0.2747 +0.2103 +0.0517
ColBERTv2 50→Provence Provence Direct ColBERTv2 0.7138 0.2747−0.0759−0.0207
PW70→ColBERTv2 50→Provence PW ColBERTv2 50→Provence 0.7437 0.3218 +0.0299 +0.0471
PW70→ColBERTv2 50→Provence ColBERTv2 PW 50→Provence 0.7437 0.3218−0.0276+0.0046
PW70→ColBERTv2 50→Provence Provence PW 70→ColBERTv2 0.7437 0.3218−0.1230−0.0092
Table 27: Key paired depth-extension contrasts on NoLiMa 32K. Entries are percentage-point
differences [95% haystack–test cluster-bootstrap interval] over the same 870 outcomes.
Comparison∆Retention [95% CI]∆QA [95% CI]
ColBERTv2 50→CE−Direct CE +16.21 [13.10, 19.43] +5.75 [3.33, 8.16]
PW70→ColBERTv2 50→CE−ColBERTv2 50→CE +1.95 [0.92, 3.10]−0.46[−2.41, 1.49]
ColBERTv2 50→Prov.−Direct Prov. +21.03 [16.78, 25.29] +5.17 [2.30, 8.05]
PW70→ColBERTv2 50→Prov.−ColBERTv2 50→Prov. +2.99 [−0.46, 6.67] +4.71 [1.95, 7.47]
PW70→ColBERTv2 50→Prov.−PW 50→Prov.−2.76[−6.78, 1.26] +0.46 [−2.30, 3.22]
Learned coarse selection improves direct ColBERTv2, whereas the benefit of an additional stage
depends on the downstream reranker and the chain used as reference.
24

Preprint.
B.2 OBJECTIVE, READOUT,ANDMULTI-SEEDDIAGNOSTICS
Cache-Pointwise and Cache-Shapley share representations and singleton deployment and differ in
independent versus sampled-coalition training credit. Table 28 measures the Monte-Carlo credit
noise of the Shapley-trained scorer on 256 validation contexts: credit standard deviation scales
close to1/√
M, the sign-disagreement rate of pairwise margins falls from 2.43% to 0.46%, and the
rank correlation to the high-budget reference credit exceeds 0.97 already at M=1 . The estimator
supplies effective gradients at the tested training budgets (Table 29). Deployment averaging over
more permutations dilutes exact-needle ranking (Table 32), making linear-time singleton scoring the
strongest tested readout. Across three seeds, Pointwise achieves the higher mean and peak retention;
Shapley has the higher minimum and smaller range (Table 34). These diagnostics separate the effects
of training credit from the cost and quality of deployment readout.
Table 28: Monte-Carlo credit-noise diagnostics for the Shapley-trained scorer (256 validation con-
texts). “Sign disagreement” is the fraction of positive–negative margin flips relative to the high-budget
reference; the last column is the Spearman correlation to that reference credit.
MCredit SD Margin SD Sign disagreement (%) Spearman to ref.
1 0.0181 0.0265 2.43 0.9752
5 0.0081 0.0118 1.16 0.9899
10 0.0057 0.0083 0.88 0.9935
25 0.0036 0.0052 0.59 0.9958
50 0.0025 0.0037 0.46 0.9971
Table 29: Training-time Monte-Carlo budget sweep (NPRS). All checkpoints share the encoder, data,
and optimization budget and are evaluated on the same frozen embeddings. The budget curve is
non-monotonic; MAP shows the same pattern.
Method MS MARCO HotpotQA MuSiQue 2WikiMH
Frozen cosine 0.8352 0.81090.74780.8253
Pointwise 0.8479 0.8321 0.7305 0.8388
ShapleyM=10.84760.83380.72900.8423
ShapleyM=50.84810.8332 0.7296 0.8422
ShapleyM=100.8477 0.8327 0.7285 0.8389
ShapleyM=250.8480 0.8323 0.7258 0.8417
Table 30: NoLiMa 32K exact retention of the training-budget checkpoints (30% token cap, 870 out-
comes). Retention is non-monotonic across Mtrain;Mtrain=25 is the best tested seed-42 checkpoint,
and standard ranking remains nearly flat (Table 29).
Checkpoint Retention (%)
ShapleyM=174.94
ShapleyM=571.61
ShapleyM=1076.44
ShapleyM=2579.08
Table 31: NoLiMa 32K exact retention under one Shapley checkpoint with varying deployment-time
readout (30% token cap, 870 paired outcomes). Singleton is both the strongest and the cheapest
readout; larger Monte-Carlo budgets dilute exact-needle retention.
Readout Retention (%) 95% CI Scoring (ms)
Singleton76.44[72.41, 80.23]16.87
M=570.23 [66.55, 73.79] 20.21
M=1068.51 [64.94, 71.84] 21.51
M=2062.18 [58.74, 65.63] 23.57
M=5049.77 [46.32, 53.33] 30.15
25

Preprint.
Table 32: Paired retention comparisons for the deployment-time readout sweep of Table 31 (870
paired outcomes, cluster bootstrap over haystack–test clusters).
Comparison Retention diff. (pt) [95% CI] Top-KJaccard
Singleton−M=5 +6.21[+2.87,+9.54] 0.4905
Singleton−M=10 +7.93[+4.25,+11.61] 0.4307
Singleton−M=20 +14.25[+10.23,+18.16] 0.3639
Singleton−M=50 +26.67[+22.18,+30.92] 0.2793
M=5−M=10 +1.72[−0.92,+4.37] 0.6351
M=10−M=20 +6.32[+3.68,+8.97] 0.5480
M=20−M=50 +12.41[+8.97,+15.86] 0.4053
M=5−M=50 +20.46[+16.55,+24.25] 0.3038
Table 33: Per-seed NPRS of the multi-seed cacheable training. Every cell uses the same frozen
embeddings and evaluation split.
Objective Seed MS MARCO HotpotQA MuSiQue 2WikiMH
Pointwise 42 0.8479 0.8321 0.7305 0.8388
Pointwise 123 0.8476 0.8330 0.7312 0.8411
Pointwise 2026 0.8473 0.8281 0.7301 0.8438
Shapley 42 0.8477 0.8327 0.7285 0.8389
Shapley 123 0.8480 0.8313 0.7266 0.8405
Shapley 2026 0.8475 0.8311 0.7220 0.8404
Table 34: NoLiMa 32K exact retention (%) across three training seeds (30% token cap, 870 outcomes
per seed). Pointwise attains the higher mean and maximum; Shapley has the smaller observed range
and higher minimum.
Objective seed 42 seed 123 seed 2026 Range
Pointwise 86.09 78.74 68.51 17.59
Shapley 76.44 72.41 73.454.02
Singleton remains the strongest tested Shapley readout; Pointwise attains higher mean NoLiMa
retention, while Shapley shows less variation across the three training seeds.
C DESIGNJUSTIFICATION ANDRESEARCHOUTLOOK
This appendix states the computational distinction behind cacheable coarse ranking and records the
system and objective questions opened by the experiments.
C.1 WHYCACHEABLECOARSERANKINGREDUCESPRECISE-STAGECOST
An independently encoded corpus vector is computed once and reused across queries. Online query
encoding and feature fusion scale linearly with the number of candidates. CrossEncoder and Provence
process query–candidate token interactions for every candidate they receive. A cacheable coarse
stage therefore reduces the number of expensive joint evaluations. Table 13 measures the complete
online pruning boundary and includes the additional first-stage work. A complete computational
account tracks indexing cost alongside the measured query encoding, feature scoring, precise-stage
candidates, synchronized latency, memory, and reader input.
In the measured cascades, the reduction in precise-stage work exceeds the added coarse-stage cost,
producing a net online pruning speedup.
26

Preprint.
C.2 IMPLICATIONS FORMULTISTAGEPRUNING
Stage-removal comparisons support insertion and removal under an application’s quality and cost
constraints. Declare (h, α, B,R) and compare h,g, and g→h on matched examples. For Cache-
PW→CrossEncoder (Table 2), the contrast with direct CrossEncoder gives +21.84 retention points,
+7.01 QA points, and 1.58 ×speed at 0.56 GiB additional memory, favoring the cascade when that
memory is feasible. The reverse contrast shows that CrossEncoder reduces direct Cache-PW retention
by 13.56 and QA by 2.99 points, favoring coarse-only deployment when the endpoint is optional.
The three-stage panel in Appendix B.1 extends this choice to pipeline depth: adding coarse selection
has different reader effects before ColBERTv2–CrossEncoder and ColBERTv2–Provence. Stage
type, order, candidate load, and rank fusion therefore provide concrete variables for choosing which
stages to combine and how much work to assign to each.
C.3 RESEARCHOUTLOOK
Training credit and deployment readout.The matched objectives show distinct peak and stability
behavior, with singleton deployment as the strongest tested readout. Controlled evidence relations,
multi-seed QA, and matched stronger encoders can connect pointwise or coalition-derived training
credit to reader outcomes. Sweeps over Mtrain,Mreadout , evidence density, and context length can
identify when a learned set score transfers to singleton ranking.
Objective–representation interaction.The BGE pointwise control confirms that representation
choice changes transfer and the relation between retention and QA. A matched BGE Shapley model
and multi-seed cascade evaluation can separate the contribution of the frozen representation from the
training-credit objective.
Relation-specific interaction analysis.Controlled examples with duplicated, complementary,
conflicting, and individually insufficient evidence can connect conditional marginal patterns to reader
behavior. Interaction indices can then analyze a specified learned game with relation labels and paired
reader outcomes.
Multistage pruning and interactions among rerankers.The quality and speed gains from
separately trained stages motivate a broader study of heterogeneous pipelines. Varying stage order,
candidate loads, and rank fusion can reveal which scoring mechanisms complement one another and
when further pruning removes useful evidence. Our two- and three-stage panels provide starting
points for adaptive routing, early exit, and joint quality–latency optimization. Joint training can
then be compared with independently trained compositions under the same stage-removal references.
Large-corpus experiments should report indexing, cache memory, throughput, synchronized latency,
and answer quality together.
Broader long-context evaluation.FictionLiveBench and other non-literal narrative benchmarks
can test transfer beyond NoLiMa. A complete evaluation should cover multiple lengths, token
budgets, stories, readers, and insertion positions with cluster-level uncertainty.
These directions aim to identify which pruning stages preserve or improve reader quality at an
acceptable computational cost across datasets and serving conditions.
27