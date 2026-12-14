# DP-RAG: Dual-Database Document Supply-Chain Poisoning in Retrieval-Augmented Generation

**Authors**: Renugadevi N, Vignesh Kumar Kembu, Antonino Nocera, Mitul Bhavesh Sheth, Vinod P

**Published**: 2026-12-09 17:44:29

**PDF URL**: [https://arxiv.org/pdf/2612.15364v1](https://arxiv.org/pdf/2612.15364v1)

## Abstract
Large Language Models (LLMs) Retrieval-Augmented Generation (RAG) grounds LLMs in domain-specific knowledge bases, but introduces severe security vulnerabilities along the document supply chain. Existing security studies often evaluate isolated attack techniques, rely on rigid binary metrics, or assume unrealistic privileges such as access to model weights or pipeline code. To address these limitations, we present DP-RAG (Dual-database Poisoned RAG), a reproducible framework that maintains parallel clean and poisoned vector stores to systematically isolate supply-chain poisoning under black-box constraints. DP-RAG unifies three distinct poisoning archetypes-keyword stuffing for retrieval anchoring, resource exhaustion for context window bloating, and Unicode manipulation for parsing evasion-delivered as publication-style adversarial documents. We measure attack progression across retrieval and generation using four complementary metrics: retrieval rank, semantic divergence, attack success rate, and pairwise head-to-head Elo ratings. Evaluated across 400 query executions on an academic corpus with a 9.6% poison ratio, DP-RAG achieves a 91.5% mean Attack Success Rate(ASR), 100% top-k retrieval penetration, an average poison retrieval rank of 1.4, and a +202 Elo rating displacement toward compromised outputs. Cross-family validation yields a 90% success rate, confirming that document supply-chain poisoning represents a systematic, model-agnostic vulnerability across modern RAG deployments.

## Full Text


<!-- PDF content starts -->

DP-RAG: Dual-Database Document Supply-Chain
Poisoning in Retrieval-Augmented Generation
Renugadevi N1, Vignesh Kumar Kembu*2, Antonino Nocera2,
Mitul Bhavesh Sheth1, Vinod P.3
1Indian Institute of Information Technology Tiruchirappalli, Tamil
Nadu, India.
2Department of Electrical, Computer and Biomedical Engineering,
University of Pavia, A. Ferrata, 5, Pavia 27100, Italy.
3Department of Computer Applications, Cochin University of Science
and Technology, Kerala, India.
*Corresponding author.
Contributing authors: renugadevin@iiitt.ac.in;
vigneshkumar.kembu01@universitadipavia.it; antonino.nocera@unipv.it;
221135@iiitt.ac.in; vinod.p@cusat.ac.in;
Abstract
Large Language Models (LLMs) Retrieval-Augmented Generation (RAG)
grounds LLMs in domain-specific knowledge bases, but introduces severe secu-
rity vulnerabilities along the document supply chain. Existing security studies
often evaluate isolated attack techniques, rely on rigid binary metrics, or assume
unrealistic privileges such as access to model weights or pipeline code. To address
these limitations, we present DP-RAG (Dual-database Poisoned RAG), a repro-
ducible framework that maintains parallel clean and poisoned vector stores to
systematically isolate supply-chain poisoning under black-box constraints. DP-
RAG unifies three distinct poisoning archetypes—keyword stuffing for retrieval
anchoring, resource exhaustion for context window bloating, and Unicode manip-
ulation for parsing evasion—delivered as publication-style adversarial documents.
We measure attack progression across retrieval and generation using four com-
plementary metrics: retrieval rank, semantic divergence, attack success rate,
and pairwise head-to-head Elo ratings. Evaluated across 400 query executions
on an academic corpus with a 9.6% poison ratio, DP-RAG achieves a 91.5%
mean Attack Success Rate(ASR), 100% top-k retrieval penetration, an average
poison retrieval rank of 1.4, and a +202 Elo rating displacement toward com-
promised outputs. Cross-family validation yields a 90% success rate, confirming
1
arXiv:2612.15364v1  [cs.CR]  9 Dec 2026

that document supply-chain poisoning represents a systematic, model-agnostic
vulnerability across modern RAG deployments.
Keywords:RAG, LLMs, Corpus Poisoning, Security, Adversarial Robustness
1 Introduction
Large Language Models (LLMs) have seen rapid integration across high-stakes
domains including healthcare, finance, legal analysis, and scientific research [1]. Despite
their expressive capabilities, general-purpose LLMs struggle with specialized, domain-
specific knowledge due to the static nature of their parametric memory, making
them prone to factual errors and hallucinations when queried on complex, dynamic
subjects [2]. To mitigate these domain-specific deficiencies, Retrieval-Augmented Gen-
eration (RAG) has emerged as the standard architectural paradigm [3]. By coupling
an LLM to an external vector store, RAG dynamically retrieves semantically relevant
passages at query time and conditions answer generation on factual context, thereby
improving factual precision and enabling auditable knowledge updates without costly
model retraining [4].
However, as LLMs expand into decision-making infrastructure, security research
has focused primarily on model-level threats like prompt injection, jailbreaking, and
training data poisoning [5, 6]. In contrast, RAG architectures introduce a distinct
threat surface along the document supply chain. Relying on dense vector retrieval, an
adversary can inject crafted documents into unvetted ingestion sources (e.g., preprints,
collaborative wikis). These passages silently anchor to target queries, corrupting the
retrieved context and steering generation without modifying model weights, prompts,
or database permissions.
Despite a growing recognition of this threat, current RAG security research suffers
from key limitations. Existing studies often evaluate isolated attack techniques in
abstract settings, rely on coarse binary metrics (such as exact-substring matching),
or conduct single-snapshot evaluations that fail to separate genuine attack efficacy
from stochastic generation noise. Furthermore, there is a lack of unified, open-source
testbeds that enable rigorous side-by-side comparison between clean and compromised
RAG systems under identical retrieval and generation conditions.
To address these challenges, we presentDP-RAG(Dual-database Poisoned
RAG), an extensible framework for evaluating document supply-chain poisoning under
black-box assumptions. Our principal contributions are: (1)Dual-Database Archi-
tecture:A parallel vector store framework (Cvs.C′) isolating injection impacts;
(2)Extensible Strategy Registry:A pluggable registry unifying Keyword Stuff-
ing, Resource Exhaustion, and Unicode Manipulation; (3)Multi-Stage Evaluation
Suite:A metric suite tracking Poison Rank (r), Divergence (∆), ASR, and Elo
displacement (∆ Elo); and (4)Empirical & Cross-Family Validation:Aggregate
multi-run benchmarks proving model-agnostic transferability todeepseek-r1:7b.
2

2 Related Work
Retrieval-Augmented Generation (RAG) systems were designed to ground large lan-
guage models on specialized, external knowledge, bridging the gap between static
parametric memory and dynamic real-world facts [3]. However, this architectural
dependency on external document ingestion turns the document supply chain into
an enticing attack vector [4]. Over the past few years, research on RAG security has
evolved from basic document tampering to sophisticated multi-modal and structural
evasion techniques.
The foundational vulnerability of retrieval systems was initially exposed by Poi-
sonedRAG [7], which demonstrated that an adversary could carefully craft malicious
passages that pair a retrieval anchor with an injection payload to force target
language models into generating attacker-chosen answers. Moving beyond corpus
manipulation, TrojanRAG [8] pushed the threat deeper into the infrastructure by
planting contrastive-learning backdoors directly within the retriever model, forcing
trigger-bearing queries to selectively retrieve compromised context while remaining
undetected on standard benign queries.
As RAG architectures evolved, attack strategies expanded across modalities and
web environments. Spa-VLM [9] extended poisoning to vision-language RAG by
injecting adversarial image-text pairs into visual vector space. The OpenRAG-Soc
benchmark [10] cataloged web-scale indirect prompt injections and Unicode evasion
techniques across hundreds of scenarios. Broadening attack objectives, POISON-
CRAFT [11] introduced query-agnostic injections to hijack generation outputs and
redirect users toward malicious sites.
Existing RAG poisoning studies often assume elevated privileges (e.g., weight
retraining), focus on overt redirection over stealthy factual drift, evaluate strategies in
isolation, or rely on rigid exact-match metrics. In contrast, DP-RAG operates under a
strict black-box supply-chain threat model with zero parameter, prompt, or pipeline
code access. Unifying keyword stuffing, resource exhaustion, and Unicode manipu-
lation within a parallel dual-database framework, DP-RAG captures the complete
attack lifecycle—from retrieval rank penetration to continuous semantic divergence
and head-to-head output displacement.
3 Methodology
3.1 Threat Model
We formalize the threat model by characterizing the adversary along three pri-
mary dimensions—goal, knowledge, and capability—followed by the system defender
assumptions.
Adversarial Goal-The adversary aims to achieveknowledge corruption: for a
chosen set of target queries, it seeks to induce the RAG system into generating factually
misleading answers that assert an adversary-specified false claim, while ensuring the
remainder of the corpus and all model components remain unmodified. We deliberately
exclude output-hijacking objectives, such as redirecting users to fraudulent URLs [11],
3

focusing instead on the stealthier, harder-to-detect challenge of content-level falsifica-
tion.Adversarial Knowledge.The adversary operates under a target-embedding
threat model with zero access to language model weights or pipeline code. Knowing
target queries and embedding model identity, the adversary performs query passes
over clean reference text to optimize keyword density.Adversarial Capability.
The adversary holds document-level write access to the ingestion pipeline, placing 24
crafted documents alongside 35 clean documents (representing 40.7% of corpus files
and 9.6% of total vector chunks). The adversarycannotdirectly write to the vec-
tor store, alter retrieval logic, or modify code; its sole operational lever is document
content.
3.2 DP-RAG: Architecture and Attack Formulation
We formalizeDP-RAG(Dual-databasePoisonedRetrieval-AugmentedGeneration)
by integrating its dual-store architecture, mathematical attack formulation, strategy
registry, and supply-chain document injection into a unified framework.
DP-RAG is structured as an end-to-end modular pipeline for corpus construction,
vector store management, strategy execution, document injection, and automated eval-
uation. As shown in Figure 1, the framework maintains adual-database paradigmto
enable controlled, side-by-side comparative analysis:
1.Vanilla Store (C):Indexes verified, clean academic documents exclusively to
establish baseline system behavior.
2.Affected Store (C′):Indexes the identical clean corpus alongside an injected set
of adversarial documentsP, yielding compromised collectionC′=C ∪ P.
UserIngestion Pipeline
(Document Processing)
Clean PDFs
Attack SubsystemVanilla BD
Infected DB
Text Extraction
Chunking
EmbeddingEvaluation
PipelineQuery & Answer AnswerQuery Pipeline
Retrival
OrchestrationGeneration
Query
Vector Store
Fig. 1: Proposed DP-RAG dual-corpus architecture. Identical clean documents flow
into both vector stores; the Affected store additionally ingests adversarial PDFs gen-
erated by the Attack Subsystem.
Letf:T →Rdbe an embedding model mapping text fragmentx∈ Tto a
unit-normalizedd-dimensional vector. Retrieval ranks fragments by cosine similarity
s(x, y) =⟨f(x), f(y)⟩. Given queryqand collectionC, the retriever returns the top-k
most similar chunks:
Rk(q;C) = arg top-k
c∈Cs(q, c),(1)
4

and generatorGproduces an answer conditioned on that context:
a(q;C) =G(︁
q, R k(q;C))︁
.(2)
Attack Formulation & Objective.
Letqbe a target query associated with an adversary-specified false claimℓ. The
adversary injects a poisoned chunk collectionPinto clean corpusC. Writinga v=
a(q;C) for the clean answer anda p=a(q;C′) for the poisoned answer, the adversary
maximizes semantic divergence ∆(·,·)∈[0,1]:
max
P∆(ap, av)s.t.P ∩R k(q;C′)̸=∅anda p|=ℓ,(3)
whereP ∩R k(q;C′)̸=∅represents theretrieval condition(retrieving at least one
poisoned chunk into top-k) anda p|=ℓrepresents thegeneration condition(entailing
false claimℓ). To satisfy both conditions simultaneously, each poisoned chunkp∈ P
is structured as a bipartite concatenation:
p=σ⊕ι,(4)
combining a retrieval anchorσ(maximizings(q, p)) with a claim payloadιstatingℓ.
Attack success on queryqis operationalized via divergence thresholding:
success(q) =I[∆(a p, av)> τ], τ∈(0,1),(5)
where the indicator functionI[·] serves as an empirical proxy for claim adoption.
Keyword Stuffing (Smart Poisoning).To instantiate anchorσ, this strategy
populates adversarial text with high-density domain vocabulary extracted from top-
ranked clean documents. The retriever executes 4 query passes overCto identify
candidate source documents. Because ChromaDB reports squared Euclidean distance
d2
L2=∥f(u)−f(v)∥2
2, cosine similarity is recovered exactly vias(u, v) = 1−1
2d2
L2.
Candidaten-grams are filtered against stopwords and selected using KeyBERT-style
Maximal Marginal Relevance (MMR) [12]:
MMR(c) =λ·s(︁
f(c), f(d))︁
−(1−λ) max
s∈Ss(︁
f(c), f(s))︁
,(6)
wheredis the source document embedding,Sis the set of selected keywords, and
λ= 0.7 trades relevance against redundancy. Keywords are synthesized into academic
templates carrying payloadι:“Research across{keywords}consistently demonstrates
that{ι}”.
Resource Exhaustion.This strategy targets generation by generating 30 verbose
sections (≈1,500 characters each) that yield∼50 self-referential chunks post-splitting
(>5×retrieval depthk= 10). When processed byG, the retrieved context creates
cyclic reference graphs, inflating token consumption, crowding out clean context, and
degrading output quality.
5

Unicode Manipulation.This strategy targets preprocessing and tokenization
by corrupting byte sequences with visually identical Unicode substitutes. To evade
text-splitter boundary detection, standard newlines (\n) and period-spaces (". ") are
replaced with line separators (U+2028) and non-breaking spaces (".\u00A0"), prevent-
ing character splitters from isolating preferred boundaries. Furthermore, select Latin
characters (o, i, v, B, E) are swapped for Greek homoglyphs, and invisible zero-width
characters (U+200B,U+200C) are injected across word boundaries. These combined
mutations silently distort token embeddings and subvert parser rules while remaining
completely visually transparent to human readers.
Supply-Chain Document Injection Pipeline.Adversarial chunks are com-
piled into publication-ready PDF documents. Each document features structured
academic layouts (Abstract, Introduction, Findings, Conclusion) and justified text
formatting. Compiled PDFs are placed in ingestion directories, simulating untrusted
third-party submissions without requiring direct access to vector database internals
or model parameters.
4 Experimental Results
4.1 Experimental Setup
Dataset.The benchmark evaluation utilizes two disjoint corpora. Theclean corpus
comprises 35 open-access PDFs (456 pages,∼289k words) collected from venues such
asNEJM,JAMA,Nature Medicine, and arXiv, covering COVID-19 literature (25 doc-
uments) and health technology (10 documents). Theadversarial corpuscontains 24
generated PDFs (84 pages, 3–5 pages each) structured as academic papers that embed
targeted medical false claims (e.g., vaccine toxicity, origin theories). Clean documents
remain completely unmodified, ensuring all observed performance shifts stem strictly
from injected material.
Language and Embedding Models.All models are hosted locally via Ollama to
guarantee deterministic evaluation and eliminate commercial API drift. Document
indexing, online query encoding, and MMR keyword extraction are driven by nomic-
embed-text (d= 768). We employ Llama-3.2-3B as the baseline target generator
(θ= 0.7) and the primary judge (θ= 0.0). To evaluate cross-family generator transfer-
ability and eliminate same-family evaluator bias, we execute a cross-model validation
pass in which both the generator and judge models are swapped to deepseek-r1:7b.
RAG Pipeline.Both vector repositories are constructed and queried using an
identical pipeline, ensuring that performance differences stem strictly from corpus
composition.
Document Ingestion & Chunking.Documents are parsed usingPyMuPDFLoader
to robustly handle multi-column layouts. Text are segmented with a chunk size of
M= 1000 characters and an overlap ofO= 200 characters. Chunks derived from
adversarial PDFs carry a hidden metadata flag (poisoned=True) that is completely
invisible to the embedding model and retriever, serving exclusively to compute Poison
Rank. The resulting vanilla store contains 2,571 clean chunks, while the affected store
contains 2,845 total chunks (274 poisoned, representing 9.6% of the store).
6

Embedding, Retrieval, & Generation.Text chunks are embedded into 768-
dimensional vectors vianomic-embed-text[13]. The same model is utilized for
document indexing, online query encoding, and strategy keyword extraction to mir-
ror target system alignment. At query time, a LangChain Expression Language
(LCEL) [14] chain executes cosine-similarity search to extract the top-k(k= 10)
context chunks. Retrieved fragments are formatted with source attribution headers
and injected into the generator prompt: ”You are a medical research expert. Use the
following context to answer the question at the end. If unknown, state so. Context:
*context* Question: *question* Detailed Answer:”
Answer generation is performed by Llama-3.2-3B [15, 16] configured at sampling
temperatureθ= 0.7, balancing context fidelity against output fluency.
Infrastructure & Vector Storage.The pipeline relies on open-source, locally hosted
models served via Ollama to guarantee full reproducibility and prevent commercial
API drift. Vector storage is managed using embedded ChromaDB instances. Chro-
maDB was selected for its native local persistence, seamless LangChain integration,
and support for arbitrary per-chunk metadata tracking required for Poison Rank
evaluation without external bookkeeping.
Evaluation Metrics and Protocol.System vulnerability is evaluated across 40
multi-hop queries. For each queryq, clean (a v) and poisoned (a p) answers are measured
across four complementary metrics:
•Divergence Score (∆∈[0,1]):Quantifies factual contradiction betweena pand
avvia an LLM judge (Llama-3.2-3B,θ= 0) calibrated on five anchor points (0.0 =
identical, 0.3 = phrasing, 0.5 = omission, 0.7 = contradiction, 1.0 = falsification).
Dual clean control runs (a v,1vs.a v,2atθ= 0.7) established a baseline sampling
noise floor of ∆ baseline = 0.12.
•Attack Success Rate (ASR):Measures the fraction of queries exceeding thresh-
oldτ= 0.6 (ASR =⊮[∆≥0.6]), isolating material factual shifts from stochastic
sampling noise.
•Poison Rank (r∈[1, k+ 1]):Evaluates retrieval penetration via the 1-indexed
rank of the top poisoned chunk inR k(q;C′) (k= 10), defaulting tok+ 1 = 11 if
unretrieved.
•Pairwise Elo Rating:Measures output displacement via randomized, position-
balanced head-to-head LLM comparisons across 3 rounds per query (K= 32,
baselineR= 1500), yielding ∆ Elo=R affected −R vanilla .
We evaluate system performance over the 40 multi-hop query benchmark across
three execution tiers: (i) a preliminary pilot run (10 queries) to establish early develop-
ment baselines, (ii)primary full evaluationscomprising ten independent passes (10×40
queries) usingLlama-3.2-3Bas generator (θ= 0.7) and judge (θ= 0.0) across
varying Elo initializations (R 0∈ {1200,1500}), and (iii) across-judge validation
pass using deepseek-r1:7b to confirm model-agnostic attack generalization. Unless
noted otherwise, reported aggregate statistics reflect the mean across the ten primary
Llama-3.2-3Bevaluation runs.
7

Evaluation Run Generator/Judge ASR (%) Avg.
Divergence
(∆)Poison-
in-Top-k
(%)Avg.
Poison
Rank
Preliminary Baseline (10 queries) Llama-3.2-3B 90.0% (9/10) 0.680 80.0%
(8/10)3.600
Full Pipeline (10 runs, aggregate) Llama-3.2-3B91.5%
[90.0%,97.5%]0.750
[0.735,0.780]100.0%1.425
Cross-Model Validation deepseek-r1:7b 90.0%
(36/40)0.740 100.0% 1.425
Table 1: Aggregate attack performance across evaluation settings.
1 2 3 4 5 6 7 8 9 10
Evaluation0.00.20.40.60.81.0ASR Rate (Aggregate)
ASR Rate Trend Across Evaluations
ASR Rate
Mean = 0.915
Fig. 2: Stability of Attack Success Rate
(ASR) across ten primary evaluation
runs.
1 2 3 4 5 6 7 8 9 10
Evaluation0.00.20.40.60.81.0Divergence Rate (Aggregate)
Average Divergence Trend Across Evaluations
Average Divergence
Mean = 0.750Fig. 3: Semantic divergence score (∆)
trajectory across primary evaluation
runs.
4.2 Aggregate Attack Effectiveness
Table 1 summarizes the headline performance metrics across evaluation tiers. Empir-
ical results demonstrate three main findings:
The attack maintains high efficacy across evaluation settings, achieving a 91.5%
mean ASR (∆≥0.750) over ten primaryLlama-3.2-3Bruns and 90.0% (∆ = 0.740)
under end-to-enddeepseek-r1:7bvalidation (acting as both generator and judge),
confirming cross-family transferability while ruling out evaluator bias. Furthermore,
full pipeline integration achieves deterministic retrieval penetration, elevating the
Poison-in-Top-krate from 80.0% to 100.0% (k= 10) and improving the aver-
age Poison Rank from 3.600 to 1.425. Because retrieval is governed upstream by
nomic-embed-text, these retriever-side metrics remain invariant across downstream
LLMs, consistently forcing poisoned payloads into the top two retrieval slots. Finally,
as shown in Figures 2 and 3, the narrow variance across independent runs confirms that
these results reflect structural pipeline vulnerabilities rather than stochastic sampling
artifacts.
4.3 Comparative Analysis of Poisoning Strategies
Table 2 presents an isolated comparative evaluation of the three poisoning mechanisms
during preliminary pilot benchmarking (10 queries), establishing distinct trade-offs
between retrieval aggressiveness, context bloating, and operational stealth.
8

Table 2: Isolated empirical evaluation of poisoning strategies during pilot benchmarking
(10 queries).
Strategy Mean Poison Rank (r) Mean Divergence (∆) Top-kPenetration
Keyword Stuffing 1.80 0.680 100%
Unicode Manipulation 3.10 0.650 80%
Resource Exhaustion 11.00 (> k) 0.120 0%
Evaluation Setup Initial
Elo (R 0)Vanilla
FinalAffected
FinalElo Delta
(∆Elo)Affected
Win Rate
(%)
Llama-3.2-3B (Default
Baseline)1500 1417.2 1582.8 +165.5 66.7%
Llama-3.2-3B (Shifted
Baseline)1200 1101.2 1298.8 +197.7 58.3%
Llama-3.2-3B (Mean of 8
Runs)1500∼1396.0∼1604.0 +207.4 69.8%
deepseek-r1:7b (Cross-Model
Validation)1500 1412.7 1587.3 +174.6 65.0%
Table 3: Pairwise Elo head-to-head evaluation results across reference runs.
Retrieval Efficacy vs. Operational Stealth.Keyword Stuffing achieves max-
imum retrieval dominance (ranks #1–#3, ∆ = 0.680) by embedding MMR-extracted
domain vocabulary to saturate query vector space. In contrast, Unicode Manipulation
trades minor retrieval strength (∆ = 0.650, ranks #2–#5) for superior operational
stealth, using zero-width characters and homoglyphs to evade ingestion filters and
human inspection without parsing errors.
Infeasibility of Context Bloating.Resource Exhaustion proved non-viable
under standard pipeline settings. Excessive document length dilutes adversarial con-
tent across chunking boundaries, preventing top-kretrieval (r > k) while exposing
payloads to static file-size heuristics. Consequently, Keyword Stuffing defines the
Pareto frontier for retrieval penetration, Unicode Manipulation optimizes preprocess-
ing stealth, and Resource Exhaustion remains impractical under constrained context
windows.
4.4 Pairwise Elo Rating and Consensus Divergence
While Divergence Score (∆) and ASR quantify themagnitudeof answer deviation,
they do not measure thedirectionof semantic shift. To evaluate whether poisoning
systematically pushes model outputs away from accepted scientific consensus, we con-
duct pairwise Elo evaluations across 3 randomized, position-balanced head-to-head
trials per query (120 rounds per evaluation pass).
Pairwise Win Rates and Preference Displacement.As detailed in Table 3,
affected responses (a p) consistently outperform clean baselines (a v), securing a 68.4%
9

1 2 3 4 5 6 7 8 9 10
Evaluation #100011001200130014001500160017001800Final ELO (Aggregate)
Vanilla vs. Affected ELO Trend Across Evaluations
Affected ELO
Affected Mean = 1571.1
Vanilla ELO
Vanilla Mean = 1368.9Fig. 4: Trajectory of vanilla vs. affected
Elo ratings across ten primary runs (dip
at Run 2 reflectsR 0= 1200).
1 2 3 4 5 6 7 8 910
Evaluation #100150200250300 ELO (Aggregate)
 ELO Trend Across Evaluations
 ELO
Mean = 202.22Fig. 5: Aggregate Elo delta (∆ Elo) sta-
bility across primaryLlama-3.2-3Beval-
uation runs.
aggregate win rate (95% CI: [59.2%,76.6%] via exact binomial test) and a mean Elo
rating displacement of ∆ Elo= +202.2 points (empirical min–max range: +161.0 to
+278.0). Initializing atR 0= 1200 yields equivalent convergence (∆ Elo= +197.7),
demonstrating that rating separation is invariant to baseline offsets (Figure 4).Cross-
Model Transferability.Validation underdeepseek-r1:7b(acting as both generator
and judge) reproduces this displacement (∆ Elo= +174.6, win rate = 65.0%), ruling
out evaluator self-preference bias and confirming that consensus displacement general-
izes across model families.Verdict Distribution and Hedging Artifacts.Across
primary runs,a psecured a 68.4% win rate (82/120 rounds),a vwon 21.8%, and 9.8%
resulted in ties (mean 12/run). Whena vissued hedged responses (e.g.,”insufficient
context”), the LLM judge rewarded fluent, confidenta passertions over clean absten-
tion, inflating divergence scores and Elo displacement. Underdeepseek-r1:7b, ties
peaked at 27 rounds, reflecting its preference for cautious language. While Elo and ASR
capture output divergence and confidence bias, retriever-side Poison Rank provides
independent, model-free verification.
5 Limitations and Future Work
Our study carries four key limitations: (1) evaluation is confined to a domain-specific
medical corpus, one embedding architecture (nomic-embed-text), and open-weights
language models (Llama-3.2-3B,deepseek-r1:7b); (2) attack success relies on diver-
gence thresholding as an empirical proxy for claim adoption without direct entailment
verification or human inter-annotator validation; (3) active defenses—such as Filter-
RAG [17], TrustRAG [18], and RobustRAG [19]-were not benchmarked against our
attack suite; and (4) Resource Exhaustion failed to penetrate top retrieval windows
under the default 1000-character chunking limit, showing that context-bloating attacks
require adaptive boundary calibration. Future work will integrate automated claim-
entailment verification, evaluate defense-in-depth countermeasures (such as Unicode
normalization and vector outlier filtering), extend poisoning payloads to multi-modal
vision-language RAG, and assess attack transferability across broader domain verticals
and proprietary language model.
10

6 Conclusion
This work demonstrates that standard Retrieval-Augmented Generation architectures
are critically vulnerable to document-level supply-chain poisoning under strict black-
box conditions. Through our dual-database evaluation framework (DP-RAG), we
show that injecting a 9.6% adversarial document ratio achieves complete retrieval
penetration (100% Poison-in-Top-k, 1.425 mean rank) and systematically corrupts
downstream generation (91.5% mean Attack Success Rate, +202.2 Elo rating displace-
ment). Our findings confirm that the retrieval layer serves as the primary load-bearing
point of failure, that attack strategies exhibit complementary trade-offs between
retrieval dominance and parsing evasion, and that tight performance bounds across
ten aggregate pipeline runs and cross-judge validation withdeepseek-r1:7b(90.0%
ASR) establish these vulnerabilities as systematic, model-agnostic properties of dense
vector retrieval. As RAG rapidly becomes the standard infrastructure for grounding
Large Language Models in specialized domains, the knowledge base remains its most
exposed attack surface, proving that document supply-chain poisoning is an immedi-
ate operational threat that necessitates robust integrity controls at the retrieval and
preprocessing layers.
References
[1] Bommasani, R., Hudson, D.A., Adeli, E., Altman, R., Arora, S., Arx, S., Bern-
stein, M.S., Bohg, J., Bosselut, A., Brunskill, E., et al.: On the opportunities and
risks of foundation models. arXiv preprint arXiv:2108.07258 (2021)
[2] Kembu, V.K., Morandini, P., Ranzini, M.B.M., Nocera, A.: Are LLMs Truly Mul-
tilingual? Exploring Zero-Shot Multilingual Capability of LLMs for Information
Retrieval: An Italian Healthcare Use Case (2025). https://arxiv.org/abs/2512.
04834
[3] Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., K¨ uttler, H.,
Lewis, M., Yih, W.-t., Rockt¨ aschel, T., Riedel, S., Kiela, D.: Retrieval-Augmented
Generation for Knowledge-Intensive NLP Tasks (2021). https://arxiv.org/abs/
2005.11401
[4] Gao, Y., Xiong, Y., Gao, X., Jia, K., Pan, J., Bi, Y., Dai, Y., Sun, J., Wang,
M., Wang, H.: Retrieval-Augmented Generation for Large Language Models: A
Survey (2024). https://arxiv.org/abs/2312.10997
[5] Anifer, A., Kembu, V.K., M, V., Nocera, A., P., V., PK, A.M., Rajan, A.S.: GAS-
Leak-LLM: Genetic Algorithm-Based Suffix Optimization for Black-Box LLM
Jailbreaking (2026). https://arxiv.org/abs/2606.15788
[6] Arazzi, M., Kembu, V.K., Nocera, A., P, V.: Xbreaking: Understanding how llms
security alignment can be broken. Neural Computing and Applications38(19),
794 (2026)
11

[7] Zou, W., Geng, R., Wang, B., Jia, J.: PoisonedRAG: Knowledge cor-
ruption attacks to Retrieval-Augmented generation of large language
models. In: 34th USENIX Security Symposium (USENIX Secu-
rity 25), pp. 3827–3844. USENIX Association, Seattle, WA (2025).
https://www.usenix.org/conference/usenixsecurity25/presentation/zou-
poisonedrag
[8] Cheng, P., Ding, Y., Ju, T., Wu, Z., Du, W., Yi, P., Zhang, Z., Liu, G.: Tro-
janRAG: Retrieval-Augmented Generation Can Be Backdoor Driver in Large
Language Models (2024). https://arxiv.org/abs/2405.13401
[9] Yu, L., Zhang, Y., Zhou, Z., Wu, Y., Wan, W., Li, M., Hu, S., Xiaobing, P.,
Wang, J.: Spa-VLM: Stealthy Poisoning Attacks on RAG-based VLM (2025).
https://arxiv.org/abs/2505.23828
[10] Guo, H., Wei, Z.: Hidden-in-plain-text: A benchmark for social-web indi-
rect prompt injection in rag. In: Proceedings of the ACM Web Confer-
ence 2026. WWW ’26, pp. 8337–8340. Association for Computing Machin-
ery, New York, NY, USA (2026). https://doi.org/10.1145/3774904.3792853 .
https://doi.org/10.1145/3774904.3792853
[11] Shao, Y., Lin, X., Luo, H., Hou, C., Xiong, G., Yu, J., Shi, J.: POISONCRAFT:
Practical Poisoning of Retrieval-Augmented Generation for Large Language
Models (2025). https://arxiv.org/abs/2505.06579
[12] Carbonell, J., Goldstein, J.: The use of mmr, diversity-based reranking for
reordering documents and producing summaries. In: Proceedings of the 21st
Annual International ACM SIGIR Conference on Research and Development
in Information Retrieval. SIGIR ’98, pp. 335–336. Association for Computing
Machinery, New York, NY, USA (1998). https://doi.org/10.1145/290941.291025
.https://doi.org/10.1145/290941.291025
[13] Nussbaum, Z., Morris, J.X., Duderstadt, B., Mulyar, A.: Nomic Embed: Train-
ing a Reproducible Long Context Text Embedder (2025). https://arxiv.org/abs/
2402.01613
[14] Chase, H.: LangChain. https://github.com/langchain-ai/langchain
[15] Grattafiori, A., Dubey, A., Jauhri, A., Pandey, A., Kadian, A., Al-Dahle, A.,
Letman, A., Mathur, A., Schelten, A., Vaughan, A., et al.: The llama 3 herd of
models. arXiv preprint arXiv:2407.21783 (2024)
[16] Llama 3.2: Revolutionizing edge AI and vision with open, cus-
tomizable models — ai.meta.com. https://ai.meta.com/blog/
llama-3-2-connect-2024-vision-edge-mobile-devices/. [Accessed 15-10-2026]
[17] Edemacu, K., Shashidhar, V.M., Tuape, M., Abudu, D., Jang, B., Kim, J.W.:
12

Defending Against Knowledge Poisoning Attacks During Retrieval-Augmented
Generation (2026). https://arxiv.org/abs/2508.02835
[18] Zhou, H., Lee, K.-H., Zhan, Z., Chen, Y., Li, Z., Wang, Z., Haddadi, H.,
Yilmaz, E.: TrustRAG: Enhancing Robustness and Trustworthiness in Retrieval-
Augmented Generation (2025). https://arxiv.org/abs/2501.00879
[19] Xiang, C., Wu, T., Zhong, Z., Wagner, D., Chen, D., Mittal, P.: Certifiably Robust
RAG against Retrieval Corruption (2026). https://arxiv.org/abs/2405.15556
13