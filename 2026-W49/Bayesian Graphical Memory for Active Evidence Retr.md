# Bayesian Graphical Memory for Active Evidence Retrieval in Large Language Models

**Authors**: Haowen Wan, Wenqing Zhou, Zhaoyang Li, Qianqian Yang

**Published**: 2026-12-01 11:50:48

**PDF URL**: [https://arxiv.org/pdf/2612.01614v1](https://arxiv.org/pdf/2612.01614v1)

## Abstract
Equipping large language models (LLMs) with external knowledge through retrieval-augmented generation (RAG) has become standard for knowledge-intensive reasoning. Yet prevailing vector- and graph-based retrieval pipelines organize external corpora via semantic similarity or deterministic entity-relation links. Lacking an explicit joint probability distribution over task variables, such systems struggle to exploit statistical dependencies across historical records or to judge which missing observations matter most under partial observability. In this paper, we introduce a retrieval-augmented reasoning framework grounded in updatable Bayesian graphical memory. Our approach abstracts recurring task variables and discrete states from historical records into a Bayesian network that explicitly captures conditional dependencies. Given a query with incomplete evidence, the framework performs Bayesian inference to estimate target posteriors, measures predictive uncertainty via posterior entropy, and prioritizes unobserved candidate evidence by expected information gain. Observed evidence, inferred posteriors, and uncertainty summaries are then fused with the textual input to guide LLM prediction. Evaluations across six LLMs demonstrate consistent improvements over vector- and graph-based baselines in predictive accuracy, retrieval efficiency, and continual memory updating.

## Full Text


<!-- PDF content starts -->

Bayesian Graphical Memory for Active Evidence
Retrieval in Large Language Models
Haowen Wan, Wenqing Zhou, Zhaoyang Li, Qianqian Yang
Zhejiang University, Hangzhou, China
Abstract—Equipping large language models (LLMs) with ex-
ternal knowledge through retrieval-augmented generation (RAG)
has become standard for knowledge-intensive reasoning. Yet
prevailing vector- and graph-based retrieval pipelines organize
external corpora via semantic similarity or deterministic entity-
relation links. Lacking an explicit joint probability distribution
over task variables, such systems struggle to exploit statisti-
cal dependencies across historical records or to judge which
missing observations matter most under partial observability.
In this paper, we introduce a retrieval-augmented reasoning
framework grounded in updatable Bayesian graphical memory.
Our approach abstracts recurring task variables and discrete
states from historical records into a Bayesian network that
explicitly captures conditional dependencies. Given a query with
incomplete evidence, the framework performs Bayesian inference
to estimate target posteriors, measures predictive uncertainty via
posterior entropy, and prioritizes unobserved candidate evidence
by expected information gain. Observed evidence, inferred poste-
riors, and uncertainty summaries are then fused with the textual
input to guide LLM prediction. Evaluations across six LLMs
demonstrate consistent improvements over vector- and graph-
based baselines in predictive accuracy, retrieval efficiency, and
continual memory updating.
Index Terms—Bayesian Network, Large Language Model,
Probabilistic Memory, Active Retrieval
I. INTRODUCTION
External knowledge retrieval enables large language mod-
els (LLMs) to ground predictions beyond static parametric
memory, offering a strong foundation for knowledge-intensive
tasks [1], [2]. Recent advances in retrieval-augmented lan-
guage modeling further underscore the benefits of maintaining
external, refreshable knowledge stores [3], [4]. In record-
centric reasoning, however, valuable knowledge lies not only
inside individual documents but also in statistical regularities
emerging across historical records. Under partial observability,
dependable inference requires both determining how observed
variables constrain target outcomes and identifying which
missing observations would be most informative.
Prevailing RAG systems organize external corpora primarily
through dense vectors or knowledge graphs. Vector-based
pipelines fetch text chunks by learned semantic relevance [5]–
[7], whereas graph-based pipelines link entities and relations
This work is partly supported by the National Key R&D Program of China
under Grant No. 2025YFF0514602, and by the National Natural Science
Foundation of China (NSFC) under Grant No. 62571487. This preprint
presents the conceptual framework and preliminary empirical findings of our
approach; full algorithmic specifications, implementation details, and extended
analyses will be detailed in an upcoming full version.via neighborhoods, paths, and community summaries [8]–[11].
Although effective for locating related facts, neither paradigm
defines a joint probability distribution over task variables.
Consequently, they offer limited explicit support for calibrating
predictive confidence or measuring how unobserved evidence
would shift a target prediction given currently available obser-
vations.
Effective evidence selection must therefore evaluate candi-
date observations by their expected contribution to resolving
predictive uncertainty. Self-reflective and corrective retrieval
methods critique retrieval necessity and context sufficiency
[12], [13], while long-context studies show that extra text does
not necessarily improve evidence utilization [14]. Embedding-
level Bayesian retrieval introduces uncertainty into relevance
scoring [15], yet relevance alone cannot distinguish redundant
facts from evidence that resolves remaining target ambiguity.
Probabilistic graphical models (PGMs) naturally address
this gap by encoding conditional dependencies and supporting
principled inference under partial evidence [16]. While recent
studies pair LLMs with Bayesian networks for single-query
reasoning or expert-assisted modeling [17]–[22], we investi-
gate PGMs as reusable, updatable external memory within
RAG, shifting retrieval from similarity matching to active
uncertainty reduction.
In this paper, we present an active retrieval-augmented
framework centered on Bayesian graphical memory (Fig. 1).
Our approach abstracts historical records into a Bayesian
network capturing statistical dependencies across task vari-
ables. At inference time, Bayesian inference yields posterior
distributions over target variables, average posterior entropy
quantifies predictive uncertainty, and expected information
gain prioritizes supplementary observations [23]. The resulting
probabilistic summaries and acquired evidence are then fused
with the original text to guide LLM prediction. Our main
contributions are threefold:
•We propose a retrieval-augmented paradigm that orga-
nizes historical records into updatable Bayesian graphical
memory to support evidence-conditioned LLM inference.
•We formulate an active evidence selection mechanism
that measures predictive uncertainty via posterior entropy
and ranks unobserved candidate evidence by expected
information gain.
•We validate the framework across six LLMs against
vector- and graph-based baselines, demonstrating con-
sistent gains in predictive accuracy, efficiency, targeted
arXiv:2612.01614v1  [cs.AI]  1 Dec 2026

PGM Construction InferenceHistorical
DocumentsSchema Discovery
Entity States
X1 s1, s2, s3
X2 s1, s2
... ...Sample
State
ExtractionStructured
Observations
Entity State
X1 s2
X2 s2
X3 s5
... ...Missing
Value FilterPGM Learning
PGM Structure
Bayesian
ParametersProbabilistic
Memory
X10
X4X7
X5
X6
Y4
X9
Y1X1
Y3
X2
X3Y2
X8
CPDs s1 s2
X1 0.12 0.88
New Document
+ Query
?Evidence Extraction
X1 = s2
X2 = s2Probabilistic
Inference
P( Y | E )Posteriors
Y1 0.88
Y2 0.70
Y3 0.63
Entropy  CalculationPrompt
Input
Evidence
Posteriors
UncertaintyLLM
Answer
Uncertainty-Aware Evidence Retrieval
Additional EvidenceAcquire Available
EvidenceInformation Gain
RankingUncertainty CheckOriginal input
...
Fig. 1. The overall architecture of the proposed Bayesian graphical memory framework.
evidence supplementation, and incremental memory up-
dating.
II. RELATEDWORKS
A. Retrieval-Augmented Generation
Dense vector RAG pipelines such as DPR [5] match queries
and passages in embedding space. To reduce noise from
irrelevant contexts, Self-RAG [12] uses self-reflection tokens
to critique retrieved segments, while Bayesian RAG [15] ac-
counts for embedding-level uncertainty during retrieval. How-
ever, indexing isolated chunks limits cross-record statistical
modeling and often surfaces redundant context.
Graph-based RAG organizes external corpora into explicit
entity-relation topologies. GraphRAG [8] constructs hierar-
chical community summaries for global sensemaking, Ligh-
tRAG [9] pairs dual-level graph indexing with vector search,
and HyperGraphRAG [24] employs hyperedges to represent
higher-ordern-ary entity relations. Despite richer connectivity,
these frameworks rely on deterministic topology or semantic
proximity rather than a joint probability distribution over task
variables, leaving target uncertainty and the value of missing
evidence unquantified.
B. Probabilistic Reasoning for LLMs
Integrating LLMs with Bayesian networks (BNs) [16] has
developed along two main lines. One uses LLM semantic
priors or retrieved text to support BN structure discovery and
expert modeling [19], [20], [22]. Another employs probabilis-
tic scaffolds to improve LLM inference under uncertainty:
BIRD [17] maps textual inputs to abductive BNs for trustwor-
thy probability estimation, BayesAgent [18] verbalizes latent
conditional distributions for agentic reasoning, and Bayesianteaching [21] aligns LLM belief updating with probabilistic
rules.
Rather than building static expert graphs or single-query
reasoning scaffolds, our framework learns an updatable BN
directly from historical records as reusable external memory
within RAG, using Bayesian inference and expected informa-
tion gain to actively govern both evidence retrieval and LLM
prediction.
III. PROPOSEDMETHOD
As shown in Fig. 1, our framework operates in two coupled
stages: constructing an external probabilistic graphical mem-
ory from historical records and performing active evidence
retrieval and LLM inference at query time.
A. Probabilistic Memory Construction
Given historical recordsD={d n}N
n=1, the framework
builds a structured probabilistic memory capturing statistical
dependencies among task-relevant variables. An LLM-assisted
abstraction stage identifies recurring entities and attributes
across the corpus under a unified schemaS={(X i,Ωi)}K
i=1
specifying candidate variables and their discrete state spaces,
and converts each recordd ninto structured assignments along-
side available structured attributes and recorded outcomes.
To ensure compact, reliable modeling, sparsity-aware vari-
able filtering removes highly sparse variables prior to graph
learning, yielding a structured dataset overmretained vari-
ablesX= (X 1, . . . , X m). Reusing the same schema at
query time aligns offline memory with online evidence extrac-
tion. From these structured observations, our method learns
a compact directed acyclic dependency graph bGbalancing
data fit and structural complexity, and estimates regularized
conditional probability distributions bΘ. The learned structure

TABLE I
OVERALL PERFORMANCE ONSIMSUM.T KB DENOTES RECORDEDKBCONSTRUCTION TIME;T retANDT gen DENOTE MEAN PER-QUERY RETRIEVAL
AND FINAL GENERATION LATENCIES. BOLD AND UNDERLINE INDICATE THE BEST AND SECOND-BEST RESULTS WITHIN EACHLLMGROUP,
RESPECTIVELY.
LLM MethodAccuracy (%)↑Time (s)↓
Inf. Pneu. Anti. DaysT KB Tret Tgen
DeepSeek-
V4-FlashVector RAG 75.10 97.20 78.40 8.4073.440 0.0541.280
LightRAG 73.50 97.10 71.90 21.50 57118.598 2.109 1.755
HyperGraphRAG 68.2098.30 79.3020.10 48445.971 11.5181.212
Ours79.1098.10 77.8027.3033390.140 4.430 1.244
Qwen3.8-
FlashVector RAG 73.10 98.00 79.20 21.8040.440 0.0481.586
LightRAG 73.00 98.70 78.40 24.90 103093.289 3.315 2.135
HyperGraphRAG 72.20 99.00 79.40 22.70 70102.339 16.743 1.819
Ours86.10 99.10 80.10 28.5040715.749 3.4391.332
MiMo-
V2.5-ProVector RAG 76.60 97.10 79.80 7.7543.061 0.0481.456
LightRAG 78.20 98.60 78.80 25.30 129535.384 5.839 5.868
HyperGraphRAG 75.2099.00 80.0022.90 60849.487 26.106 2.733
Ours81.8098.80 79.90 29.3035770.304 2.661 1.222
Claude
Haiku 5.5Vector RAG 76.60 95.80 79.25 11.9540.707 0.051 1.533
LightRAG 76.4098.0578.70 21.70 71132.976 1.872 1.541
HyperGraphRAG79.6597.75 79.5520.05 24430.501 5.806 2.273
Ours 75.50 96.75 79.2027.0520655.963 2.108 1.568
GPT-6
LunaVector RAG 74.50 97.6079.6522.1538.831 0.050 1.423
LightRAG 74.35 98.50 79.30 26.50 54286.615 2.359 2.513
HyperGraphRAG80.2598.05 79.45 25.45 61946.395 11.419 2.564
Ours 80.05 98.5579.50 28.3543019.457 4.396 1.458
Gemini 3.5
Flash-LiteVector RAG 74.45 96.20 78.20 14.2564.553 0.0521.117
LightRAG 76.50 99.1079.55 21.85 31671.572 1.488 1.284
HyperGraphRAG 70.05 98.00 77.90 20.35 30145.061 3.723 1.663
Ours81.80 99.10 81.00 28.0525583.993 1.387 1.043
and parameters form the updatable probabilistic memoryM=
(bG,bΘ), supporting exact inference and continual refreshing as
new records arrive.
B. Uncertainty-Guided Evidence Retrieval
Given a new documentdand queryq, our framework
identifies the target variablesY={Y j}L
j=1and extracts initial
evidenceE={X i=x i:i∈ O}over observed non-
target variables using the memory schema. Conditioning onE,
Bayesian inference overMcomputes the posterior distribution
of each targetY j:
pj(y| E) =PM(Yj=y,E)X
y′∈ΩYjPM(Yj=y′,E),(1)
whereΩ Yjis the state space ofY jand unobserved variables
are marginalized out. Predictive uncertainty is quantified by
the average marginal posterior entropy across targets:
U(E) =−1
LLX
j=1X
y∈Ω Yjpj(y| E) log2pj(y| E).(2)
When inferred target posteriors exhibit substantial ambigu-
ity, our approach activates supplementary evidence retrieval.
For each unobserved non-target candidateX i∈ C, it evaluatesthe expected value of information before querying the actual
state via expected information gain:
IG(X i;E) =U(E)
−X
s∈Ω iPM(Xi=s| E)U(E ∪ {X i=s}),(3)
where predictive state probabilitiesP M(Xi=s| E)are
inferred fromMunderE. Conditioning onEdown-ranks
redundant variables and prioritizes candidates offering the
largest expected entropy reduction for acquisition from avail-
able sources. Incorporating newly acquired observations yields
an updated evidence setE+, upon which target posteriors and
uncertainty are refreshed prior to generation.
C. Memory-Augmented LLM Inference
Finally, our framework combines the original document
and query with structured probabilistic context inferred from
M—summarizing the active evidenceE+, updated target
posteriors, and remaining predictive uncertainty—to condi-
tion LLM reasoning. Combining textual context with explicit
probabilistic beliefs enables the LLM to synthesize document-
level cues with corpus-level statistical regularities in its final
prediction.

TABLE II
PERFORMANCE OF ABLATION STUDY. BOLD INDICATES THE BETTER
RESULT WITHIN EACHLLMGROUP.
LLM SettingAccuracy (%)↑
Inf. Pneu. Anti. Days
DeepSeek-
V4-Flashw/o Memory 72.95 95.9578.0512.45
w/ Memory79.10 98.1077.8027.30
Qwen3.8-
Flashw/o Memory 73.90 97.45 79.00 23.45
w/ Memory86.10 99.10 80.10 28.50
GPT-6 Lunaw/o Memory 73.65 96.6579.8025.10
w/ Memory80.05 98.5579.5028.35
IV. EXPERIMENTS
A. Experimental Setup
We evaluate our framework on SimSUM [25], a simulated
benchmark pairing structured clinical variables with unstruc-
tured notes. Using 8,000 records for knowledge base (KB)
construction and 2,000 held-out records for testing, we predict
infection, pneumonia, antibiotic use, and days at home across
six API-accessed LLMs [26]–[31].
We compare our method against Vector RAG, LightRAG
[9], and HyperGraphRAG [24] under identical splits within
each LLM group. Performance is evaluated by per-target
accuracy alongside recorded KB construction time (T KB) and
mean per-query retrieval (T ret) and generation (T gen) latencies.
For our framework,T retcovers both query-time evidence
extraction and PGM inference; API timings include service
overhead.
B. Overall Performance
Table I reports accuracy and efficiency across all six LLMs.
Our framework achieves the highest days-at-home accuracy on
every backbone, exceeding the strongest baseline by 1.85–6.20
percentage points. This consistent advantage on the multi-class
days-at-home target highlights the benefit of modeling joint
cross-record dependencies rather than relying solely on local
semantic similarity. Strong gains also extend to binary targets:
on Qwen3.8-Flash and Gemini 3.5 Flash-Lite, our method
leads on all four targets simultaneously, reaching 86.10% in-
fection accuracy on Qwen3.8-Flash (+13.00 percentage points
over the strongest baseline), while individual binary targets
exhibit modest backbone dependence.
Our approach also delivers strong efficiency advantages over
graph-based baselines, reducingT KBby 72.4% vs. LightRAG
and 41.2% vs. HyperGraphRAG on MiMo-V2.5-Pro while
accelerating retrieval by 2.60–9.81×over HyperGraphRAG
across all six LLMs even when query preprocessing is in-
cluded. Furthermore, because concise probabilistic summaries
avoid lengthy, noisy passages, our method attains the fastest
or second-fastestT genon five of six backbones. Crucially,
the probabilistic memory is learned purely on CPU without
requiring local GPU acceleration, unlike neural embedding
pipelines, reducing hardware dependence while preserving
strong predictive performance.C. Ablation Study
Table II isolates the contribution of Bayesian graphical
memory by comparing standalone LLM prediction (w/o Mem-
ory) against the memory-augmented pipeline (w/ Memory)
across DeepSeek-V4-Flash, Qwen3.8-Flash, and GPT-6 Luna.
Incorporating probabilistic graphical memory improves in-
fection accuracy by 6.15–12.20 percentage points and days-
at-home accuracy by 3.25–14.85 percentage points, while
consistently lifting pneumonia accuracy across all three back-
bones. Antibiotic-use accuracy improves on Qwen3.8-Flash
with minor variation on the other two models, confirming that
explicit probabilistic posteriors provide valuable complemen-
tary reasoning signals across targets.
D. Evidence Selection and Interpretability
We evaluate active evidence selection with DeepSeek-V4-
Flash across the 2,000 test records under controlled partial
observability, masking subsets of observed non-target evidence
and their textual mentions while keeping the memory fixed.
We compareMasked Evidence(without acquisition) against
With Supplementation, where ambiguous posteriors trigger
expected-information-gain ranking to recover available miss-
ing observations and refresh posteriors before regenerating the
prediction.
As summarized in Table III, targeted supplementation im-
proves all four targets over the full test set by +1.00, +0.20,
+2.00, and +0.65 percentage points, while acquiring supple-
mentary observations for only 697 records (34.85%). This
demonstrates that entropy-guided prioritization concentrates
retrieval effort on ambiguous cases and translates directly into
higher predictive accuracy under incomplete evidence.
E. Incremental Memory Updating
To examine continual updating without LLM fine-tuning,
we scale historical records from 2,000 to 8,000 in increments
of 2,000 and refresh the probabilistic memory at each scale
while keeping the extraction schema, DeepSeek-V4-Flash
backbone, and 2,000-record test split fixed.
As reported in Table IV, infection and antibiotic-use ac-
curacy rise monotonically from 73.90% to 79.10% and from
76.10% to 77.80%, respectively, while pneumonia and days-
at-home accuracy peak at 6,000 records before stabilizing at
8,000 records, demonstrating effective non-parametric memory
refreshing without updating LLM weights.
TABLE III
PERFORMANCE OF EVIDENCE SELECTION AND INTERPRETABILITY.
SettingAccuracy (%)↑
Inf. Pneu. Anti. Days
Masked Evidence 65.90 91.85 67.00 23.60
With Supplementation66.90 92.05 69.00 24.25
Improvement +1.00 +0.20 +2.00 +0.65

TABLE IV
PERFORMANCE OF INCREMENTAL MEMORY UPDATING.
RecordsAccuracy (%)↑
Inf. Pneu. Anti. Days
2,000 73.90 97.90 76.10 26.00
4,000 76.70 98.30 76.30 26.10
6,000 77.1098.6077.4028.50
8,00079.1098.1077.8027.30
V. CONCLUSION
This paper presented an active retrieval-augmented frame-
work built upon updatable Bayesian graphical memory.
By combining Bayesian posterior inference with expected-
information-gain evidence selection, our approach quantifies
target uncertainty, prioritizes informative missing observations,
and supplies concise probabilistic context for LLM prediction.
Experiments on SimSUM across six LLM backbones confirm
consistent accuracy gains, CPU-efficient memory construction,
effective evidence supplementation, and continual updating
without LLM fine-tuning. Beyond clinical records, this graphi-
cal memory paradigm naturally extends to broader knowledge-
intensive domains involving structured-unstructured historical
records and partial observability, such as financial risk analy-
sis, industrial diagnostics, and multi-turn interactive decision
support. Comprehensive algorithmic specifications, theoretical
analyses, and broader multi-domain evaluations will be pre-
sented in the upcoming full version of this work.
REFERENCES
[1] P. Lewis, E. Perez, A. Piktus, F. Petroni, V . Karpukhin, N. Goyal,
H. K ¨uttler, M. Lewis, W.-t. Yih, T. Rockt ¨aschel, S. Riedel, and D. Kiela,
“Retrieval-augmented generation for knowledge-intensive NLP tasks,” in
Adv. Neural Inf. Process. Syst., 2020, vol. 33, pp. 9459–9474.
[2] K. Guu, K. Lee, Z. Tung, P. Pasupat, and M. Chang, “Retrieval
augmented language model pre-training,” inProc. Int. Conf. Mach.
Learn., 2020, vol. 119, pp. 3929–3938.
[3] S. Borgeaud, A. Mensch, J. Hoffmann, T. Cai, E. Rutherford, K. Mil-
lican, G. B. Van Den Driessche, J.-B. Lespiau, B. Damoc, A. Clark,
D. De Las Casas, A. Guy, J. Menick, R. Ring, T. Hennigan, S. Huang,
L. Maggiore, C. Jones, A. Cassirer, A. Brock, M. Paganini, G. Irving,
O. Vinyals, S. Osindero, K. Simonyan, J. Rae, E. Elsen, and L. Sifre,
“Improving language models by retrieving from trillions of tokens,” in
Proc. Int. Conf. Mach. Learn., 2022, vol. 162, pp. 2206–2240.
[4] G. Izacard, P. Lewis, M. Lomeli, L. Hosseini, F. Petroni, T. Schick,
J. Dwivedi-Yu, A. Joulin, S. Riedel, and E. Grave, “Atlas: Few-shot
learning with retrieval augmented language models,”J. Mach. Learn.
Res., vol. 24, no. 251, pp. 1–43, 2023.
[5] V . Karpukhin, B. Oguz, S. Min, P. Lewis, L. Wu, S. Edunov, D. Chen,
and W.-t. Yih, “Dense passage retrieval for open-domain question
answering,” inProc. Conf. Empir. Methods Nat. Lang. Process., 2020,
pp. 6769–6781.
[6] O. Khattab and M. Zaharia, “ColBERT: Efficient and effective passage
search via contextualized late interaction over BERT,” inProc. Int. ACM
SIGIR Conf. Res. Dev. Inf. Retr., 2020, pp. 39–48.
[7] G. Izacard, M. Caron, L. Hosseini, S. Riedel, P. Bojanowski, A. Joulin,
and E. Grave, “Unsupervised dense information retrieval with contrastive
learning,”Trans. Mach. Learn. Res., 2022.
[8] D. Edge, H. Trinh, N. Cheng, J. Bradley, A. Chao, A. Mody, S. Truitt,
D. Metropolitansky, R. O. Ness, and J. Larson, “From local to global:
A graph RAG approach to query-focused summarization,” 2025.[9] Z. Guo, L. Xia, Y . Yu, T. Ao, and C. Huang, “LightRAG: Simple and fast
retrieval-augmented generation,” inFindings Assoc. Comput. Linguist.:
EMNLP, 2025, pp. 10746–10761.
[10] B. J. Guti ´errez, Y . Shu, W. Qi, S. Zhou, and Y . Su, “From RAG to
memory: Non-parametric continual learning for large language models,”
inProc. Int. Conf. Mach. Learn., 2025, vol. 267, pp. 21497–21515.
[11] X. Zhu, Y . Xie, Y . Liu, Y . Li, and W. Hu, “Knowledge graph-guided
retrieval augmented generation,” inProc. Conf. Nations Am. Chapter
Assoc. Comput. Linguist.: Hum. Lang. Technol., 2025, pp. 8912–8924.
[12] A. Asai, Z. Wu, Y . Wang, A. Sil, and H. Hajishirzi, “Self-RAG: Learning
to retrieve, generate, and critique through self-reflection,” inProc. Int.
Conf. Learn. Represent., 2024.
[13] S.-Q. Yan, J.-C. Gu, Y . Zhu, and Z.-H. Ling, “Corrective retrieval
augmented generation,” inFindings Assoc. Comput. Linguist.: IJCNLP-
AACL, 2026, pp. 2991–3003.
[14] N. F. Liu, K. Lin, J. Hewitt, A. Paranjape, M. Bevilacqua, F. Petroni, and
P. Liang, “Lost in the middle: How language models use long contexts,”
Trans. Assoc. Comput. Linguist., vol. 12, pp. 157–173, 2024.
[15] L. Ngartera, S. Nadarajah, and R. Koina, “Bayesian RAG: Uncertainty-
aware retrieval for reliable financial question answering,”Front. Artif.
Intell., vol. 8, pp. 1668172, 2026.
[16] D. Koller and N. Friedman,Probabilistic Graphical Models: Principles
and Techniques, 2009.
[17] Y . Feng, B. Zhou, W. Lin, and D. Roth, “BIRD: A trustworthy Bayesian
inference framework for large language models,” inProc. Int. Conf.
Learn. Represent., 2025.
[18] H. Huang, X. Shen, G.-Y . Hao, S. Wang, L. Meng, D. Liu, D. A. Duch-
ene, H. Wang, and S. Bhatt, “BayesAgent: Bayesian agentic reasoning
under uncertainty via verbalized probabilistic graphical modeling,” in
Proc. AAAI Conf. Artif. Intell., 2026, vol. 40, pp. 21939–21947.
[19] N. Babakov, E. Reiter, and A. Bugar ´ın-Diz, “Scalability of Bayesian
network structure elicitation with large language models: a novel
methodology and comparative analysis,” inProc. Int. Conf. Comput.
Linguist., 2025, pp. 10685–10711.
[20] Y . Zhang, Y . Zhang, P. Kordjamshidi, and Z. Cui, “Bayesian network
structure discovery using large language models,”Trans. Mach. Learn.
Res., 2026.
[21] L. Qiu, F. Sha, K. Allen, Y . Kim, T. Linzen, and S. van Steenkiste,
“Bayesian teaching enables probabilistic reasoning in large language
models,”Nat. Commun., vol. 17, pp. 1238, 2026.
[22] M. A. Cypko, M. A. Salim, A. Kumar, L. Berliner, A. Dietz, M. Stoehr,
and O. Amft, “Large language models with retrieval-augmented genera-
tion enhance expert modelling of Bayesian network for clinical decision
support,”Int. J. Comput. Assist. Radiol. Surg., vol. 21, pp. 211–222,
2026.
[23] A. Krause and C. Guestrin, “Near-optimal nonmyopic value of informa-
tion in graphical models,” inProc. Conf. Uncertain. Artif. Intell., 2005,
pp. 324–331.
[24] H. Luo, H. E, G. Chen, Y . Zheng, X. Wu, Y . Guo, Q. Lin, Y . Feng,
Z. Kuang, M. Song, Y . Zhu, and L. A. Tuan, “HyperGraphRAG:
Retrieval-augmented generation via hypergraph-structured knowledge
representation,” inAdv. Neural Inf. Process. Syst., 2025.
[25] P. Rabaey, S. Heytens, and T. Demeester, “SimSUM—simulated bench-
mark with structured and unstructured medical records,”J. Biomed.
Semant., vol. 16, pp. 20, 2025.
[26] DeepSeek-AI, “DeepSeek-V4-Flash-0731,” Hugging Face model card,
2026, Accessed: 2026-11-09.
[27] Qwen Team, “Qwen3.8-Flash,” Hugging Face model card, 2026,
Accessed: 2026-11-09.
[28] Xiaomi, “MiMo-V2.5-Pro,” Official documentation, 2026, Accessed:
2026-11-09.
[29] Anthropic, “Claude Haiku 5.5,” Official documentation, 2026, Accessed:
2026-11-09.
[30] OpenAI, “Introducing GPT-6 sol and luna,” Official documentation,
2026, Accessed: 2026-11-09.
[31] Google DeepMind, “Gemini 3.5 Flash-Lite model card,” Official model
card, 2026, Accessed: 2026-11-09.