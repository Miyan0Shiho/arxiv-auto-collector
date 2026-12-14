# A Four-Layer Neurosymbolic Hyperontology Architecture for Local Retrieval-Augmented Generation: Integrating Syntactic n-Grams, Soft Cosine Similarity, Meaning-Text Lexical Functions, and Arithmetic Congruence Indexing

**Authors**: Christian Efraín Maldonado-Sifuentes, Olga Kolesnikova, Grigori Sidorov, Alexander Gelbukh, Ildar Batyrshin

**Published**: 2026-12-10 03:47:35

**PDF URL**: [https://arxiv.org/pdf/2612.16054v1](https://arxiv.org/pdf/2612.16054v1)

## Abstract
Retrieval-Augmented Generation (RAG) with local language models faces a structural trade-off: flat lexical chunking preserves surface wording on single-document lookup but loses n-ary clinical co-occurrence and cross-study synthesis, whereas pairwise knowledge graphs fragment multi-argument mechanisms and conflate opposite polarities. We present a Four-Layer Neurosymbolic Hyperontology Architecture (auto-hyperontology v0.5.0) governed by a formal Orthogonality Invariant partitioning four symbolic representational tiers (not neural network layers): (i) Layer 1, dependency-based syntactic n-grams (sn-grams) serialized via bifurcated bracket-and-comma metalanguage and scored with a Positive Semi-Definite (PSD) Soft Cosine Measure; (ii) Layer 2, canonicalization via 65 Simple Standard Meaning-Text Theory (MTT) Lexical Functions (LFs) with bilingual support-verb promotion, polarity tagging, and symbolic-domain bypass; (iii) Layer 3, attributed n-ary hyperedges with polarity-preserving canonical merging; and (iv) Layer 4, lossless Chinese Remainder Theorem (CRT) congruence keys over coprime moduli (997, 97, 31, 13), prime-jump traversal, normalized scoring R_lambda, and token-budgeted attribute pruning. We evaluate on PubMedQA across two teacher compilers (qwen38flash and medgemma2:26b) and run a five-system ablation across standard PubMedQA, multi-hop synthesis, and adversarial refusal using independent model families (Teacher: medgemma2:26b, Student: intuyt:macro, Blind Judge: qwen3:30b-a3b). On standard PubMedQA, the full four-layer model achieves ~94% Faithfulness, ~96% Correctness, and 100% Decision Accuracy, outperforming BM25 (~82%/82%/83%) and v0.4.0 (~76%/77%/100%) while collapsing 95% bootstrap CIs from +/-25% to +/-3%, reaching 91.7% multi-hop correctness (+10.0 pts over BM25) and Pareto-dominating v0.4.0 and the cosine-only (S=I) ablation at ~96% composite quality.

## Full Text


<!-- PDF content starts -->

arXiv Preprint— December 2026 Code: https://github.com/christianemaldonadomti/auto-hyperontology
A Four-Layer Neurosymbolic Hyperontology Architecture for
Local Retrieval-Augmented Generation:
Integrating Syntacticn-Grams, Soft Cosine Similarity, Meaning-Text Lexical Functions, and
Arithmetic Congruence Indexing
Christian Efraín Maldonado-Sifuentes1,2,3,*, Olga Kolesnikova1, Grigori Sidorov1,
Alexander Gelbukh1, and Ildar Batyrshin1
1Centro de Investigación en Computación, Instituto Politécnico Nacional (CIC-IPN), Mexico City, Mexico
2Secretaría de Ciencia, Humanidades, Tecnología e Innovación (SECIHTI), Mexico City, Mexico
3Transdisciplinary Research for Augmented Innovation Laboratory (TRAI-L), Mexico
*Corresponding author:cmaldonados2018@cic.ipn.mx
Abstract
Retrieval-Augmented Generation (RAG) with local and sovereign language models faces a structural
trade-off: flat lexical chunk retrieval preserves surface wording on single-document lookup but loses n-ary
clinical co-occurrence and cross-study synthesis, whereas pairwise knowledge graphs fragment multi-
argument mechanisms and conflate opposite predicate polarities. We present aFour-Layer Neurosymbolic
Hyperontology Architecture( auto-hyperontology v0.5.0, released on main under tag v0.5.0 ) gov-
erned by a formalOrthogonality Invariantthat strictly partitions: (i)Layer 1 ( Πsyn), dependency-based
syntactic n-grams (sn-grams) serialized via bifurcated bracket-and-comma metalanguage and scored with
a Positive Semi-Definite (PSD)Soft Cosine Measure; (ii)Layer 2 ( Πlf), canonicalization via 65 Simple
Standard Meaning-Text Theory (MTT)Lexical Functions(LFs) with bilingual support-verb promotion,
operator polarity tagging, and symbolic-domain bypass; (iii)Layer 3 ( Πord/card ), attributed n-ary hyper-
edges with polarity-preserving canonical merging; and (iv)Layer 4 ( Πarith), lossless Chinese Remainder
Theorem (CRT) congruence keys over pairwise-coprime moduli (997,97,31,13) , prime-jump traver-
sal, normalized retrieval scoring Rλ, and token-budgeted peripheral attribute pruning. We evaluate our
architecture on PubMedQA across two teacher compilers ( qwen38flash:latest andmedgemma2:26b )
and conduct a controlled five-system ablation across three test suites—standard PubMedQA , multi-hop
cross-study synthesis, and adversarial out-of-scope refusal—using strictly independent model families
(Teacher: medgemma2:26b ,Student: intuyt:macro ,Blind Judge: qwen3:30b-a3b ). On
standard PubMedQA , the full four-layer model achieves ≈94% Blind Judge Faithfulness, ≈96% Clinical
Correctness, and 100% Decision Accuracy, outperforming both Okapi BM25 ( ≈82%/82%/83% ) and the
prior v0.4.0 hyperontology ( ≈76%/77%/100% ) while collapsing 95% bootstrap confidence intervals
from±25% to±3%. On multi-hop cross-study synthesis, four-layer retrieval reaches 91.7% correctness
(+10.0 points over BM25) and strictly Pareto-dominates both v0.4.0 and the cosine-only ( S=I ) ablation
at≈96% composite quality with fewer prompt tokens thanv0.4.0.
Keywords:Neurosymbolic AI, Hyperontology, Retrieval-Augmented Generation, Syntactic n-Grams, Soft
Cosine Similarity, Meaning-Text Theory, Lexical Functions, Chinese Remainder Theorem, Biomedical
Question Answering.
1 Introduction
Local and sovereign deployment of Large Language Models (LLMs) in high-stakes scientific and biomedical
settings requires grounding mechanisms that are simultaneously transparent, auditable, and computationally
tractable on modest hardware. Standard Retrieval-Augmented Generation (RAG) [ 11] mitigates parametric
hallucination by conditioning generation on retrieved text passages, yet flat chunking treats scientific prose as
an unordered bag of isolated windows. When clinical reasoning requires integrating n-ary relations—such as
an intervention, target pathway, dosage constraint, cohort condition, and statistical outcome—or synthesizing
evidence across multiple studies, flat chunk retrieval either truncates linked clauses or retrieves lexically
overlapping but semantically discordant passages.
1
arXiv:2612.16054v1  [cs.CL]  10 Dec 2026

Four-Layer Neurosymbolic Hyperontology Architecture (Hyper-RAGv0.5.0)2
Graph-structured RAG frameworks such as Microsoft GraphRAG [ 5], RAPTOR [ 16], and LightRAG [ 7]
address global context organization through entity-relation graphs or hierarchical summaries. However,
conventional binary triples (h,r,t) suffer from two fundamental representational deficits in scientific discourse:
(1) they decompose irreducible n-ary clinical events into disconnected dyadic edges, losing joint constraints;
and (2) they treat surface predicate verbs as opaque strings, failing to normalize semantically equivalent
collocations (e.g.,“performs a biopsy”vs.“biopsy”) or distinguish opposite causal polarities (“induces”vs.
“inhibits”).
In our prior work ( auto-hyperontology v0.4.0), we introduced attributed n-ary hyperontologies grounded
in hypergraph theory [ 4], Basic Formal Ontology (BFO) [ 1], and OEIS A320228 ordinal-cardinal mixing.
Whilev0.4.0 improved concept recall over flat BM25, empirical error analysis revealed three remaining
bottlenecks: (i) topological cardinality ranking ( FOC) could over-promote large but off-topic hyperedges; (ii)
surface syntactic paraphrases caused duplicate hyperedges and missed query alignments; and (iii) unpruned
node attributes inflated prompt token budgets above 7,600 tokens.
To resolve these limitations without sacrificing symbolic auditability, we formulate aFour-Layer Neurosym-
bolic Hyperontology Architecture( v0.5.0 ). Crucially, the termlayerhere denotes a modular symbolic
representational tier—analogous to network protocol layers or database indexing strata—rather than a neural
network layer in the deep-learning sense; the underlying LLM remains completely frozen and unedited.
The architecture synthesizes four mature mathematical and computational-linguistic traditions developed at
CIC-IPN and in formal linguistics:
1.Dependency-Based Syntactic n-Grams (sn-grams)[ 17,18,20], capturing non-linear syntactic paths
via bifurcated bracket-and-comma serializationµ(τ).
2.Soft Similarity and Soft Cosine Measure[ 19,2], generalizing vector-space cosine similarity through a
symmetric Positive Semi-Definite (PSD) feature similarity matrix Sthat smoothly bridges morphological
and structural paraphrases and collapses identically to standard cosine whenS=I.
3.Meaning-Text Theory (MTT) Lexical Functions[ 13,6,9], providing a finite, cross-lingual inventory
of 65 Simple Standard Lexical Functions (LFs) for support-verb promotion, causal/liquidation polarity
tagging, and polarity-safe canonical hyperedge merging.
4.Orthogonal Arithmetic Congruence Indexing, packing vertex prime signatures (OEIS A000040), LF
identifiers, hyperedge cardinality, and abstraction tier losslessly via the Chinese Remainder Theorem
(CRT) without overloading a single prime coordinate, paired with normalized retrieval scoring Rλand
budget-bounded peripheral attribute pruning.
Our empirical contributions are threefold: (a) an open-source, zero-heavy-dependency Python imple-
mentation ( auto-hyperontology v0.5.0) verified by 13 automated unit tests; (b) a live multi-teacher,
cross-version benchmark on PubMedQA [8] comparing generalist ( qwen38flash:latest ) and biomedical
(medgemma2:26b ) compilers across v0.4.0 andv0.5.0 ; and (c) a rigorous five-system ablation across
single-document QA, multi-hop cross-study synthesis, and adversarial out-of-scope refusal using strictly
independent Teacher, Student, and Blind Judge model families.
2 Related Work and Justification of Baseline Selection
2.1 Hypergraph Ontologies and Graph-Structured RAG
Formally, a hypergraph H= (X,E) generalizes an ordinary graph by allowing each hyperedge e∈E⊆
P(X)\ {/ 0} to connect an arbitrary finite subset of vertices k=|e| ≥2 [4]. In biomedical knowledge
representation, Basic Formal Ontology (BFO) [ 1] distinguishes continuants (entities, molecules, anatomical
structures) from occurrents (processes, clinical interventions, outcomes), providing a principled upper-level
typing discipline for domain ontologies.

Four-Layer Neurosymbolic Hyperontology Architecture (Hyper-RAGv0.5.0)3
Recent RAG literature has moved beyond flat dense/sparse retrieval [ 11] toward structured memory. RAP-
TOR [ 16] constructs recursive abstractive trees to retrieve across abstraction levels; Microsoft GraphRAG [ 5]
builds entity graphs with Leiden community summaries for global sensemaking; and LightRAG [ 7] introduces
dual-level key-value graph indexing. While effective for broad thematic summarization, these systems rely
on binary edges and unstructured predicate strings, leaving them vulnerable to relational fragmentation and
polarity conflation in clinical evidence synthesis.
2.2 Meaning-Text Theory, Syntacticn-Grams, and Soft Similarity
Within Meaning-Text Theory (MTT), Igor Mel’ ˇcuk [ 12,13,14] formalizedLexical Functions(LFs) as univer-
sal semantic-syntactic mappings f(W) =V capturing both paradigmatic relations ( Syn,Anti ,Gener ,S0) and
syntagmatic collocations—including light support verbs ( Oper 1,Oper 2,Func 0,Labor 12), phasal operators
(Incep ,Cont ,Fin), causation/liquidation ( CausFunc 0,LiquFunc 0), fulfillment ( Fact 0,AntiFact 0), and
intensification ( Magn ,AntiMagn ). Gelbukh and Kolesnikova [ 6,9,10] demonstrated that verbal collocations
and LFs can be extracted and classified computationally across English and Spanish corpora, serving as a
cross-lingual semantic interlingua.
Independently, Sidorov et al. [ 17,18,20] introducedsyntactic n-grams(sn-grams), which follow paths in
syntactic dependency trees rather than linear surface word order, serializing non-continuous bifurcations
via bracket-and-comma notation. Recognizing that distinct surface or syntactic features still share partial
similarity, Sidorov, Gelbukh, Gómez-Adorno, and Pinto [ 19] proposed theSoft Cosine Measurein the
Vector Space Model, replacing the orthogonal identity assumption ( S=I ) with a feature similarity matrix S
derived from edit distance or lexical semantics. Batyrshin [ 2,3] further established axiomatic foundations for
similarity, dissimilarity, and correlation measures, highlighting the mathematical necessity of symmetry and
positive semi-definiteness for coherent geometric inner products. Our architecture unifies these three lines
directly inside ann-ary hyperontology RAG engine.
2.3 Principled Justification of Baseline Selection
Evaluating a neurosymbolic hyperontology architecture requires baselines that isolaterepresentationand
retrievalgains without confounding them with backbone LLM size or proprietary APIs. We anchor our
evaluation on three strictly justified baselines:
1.Okapi BM25 Flat Text RAG ( RealFlatTextRAG ,k1=1.5,b=0.75 )[15]: In the BEIR zero-shot
retrieval benchmark [ 21], Okapi BM25 consistently proves to be a highly competitive—and frequently
superior—baseline in specialized biomedical domains characterized by rare clinical terminology, gene
symbols, and exact statistical terms where generic dense bi-encoders suffer from domain shift. On
PubMedQA [8], where each question corresponds to a concise structured abstract ( ≈250 –300words),
BM25 over 75-word overlapping chunks represents a strong, deterministic, zero-training lexical upper
bound for single-document lookup.
2.Auto-Hyperontology v0.4.0 (prior release): Comparing v0.5.0 directly against our own prior
v0.4.0 release holds the Ollama inference backend, BFO-typed extraction schema, and forensic ReAct
prompting protocol ( [THINK]/[REF]/[NAT] ) strictly invariant. Any delta between the prior v0.4.0
release andv0.5.0is therefore attributable purely to the four-layer neurosymbolic stack.
3.Cosine-Only Ablation ( MTT v0.5.0 ,S=I ): Because the Soft Cosine Measure collapses identically to
standard cosine similarity when S=I [19], evaluating v0.5.0 with S=I over theexact same compiled
hyperontologycleanly isolates the marginal contribution of Layer 1 (sn-grams + PSD Soft Cosine) from
Layer 2 (Mel’ ˇcuk LFs) and Layer 3/4.
Furthermore, following Zheng et al. [ 22], we evaluate answers with ablind, randomized, independent LLM-
as-a-Judge( Teacher̸=Student̸=Judge , temperature 0.0) alongside strict symmetric lexical overlap and
goldPubMedQA decision accuracy ( yes/no/maybe ), preventing both self-judging bias and the lexical-overlap
penalty against valid biomedical paraphrasing.

Four-Layer Neurosymbolic Hyperontology Architecture (Hyper-RAGv0.5.0)4
3 The Four-Layer Neurosymbolic Hyperontology Architecture
3.1 The Orthogonality Invariant
A recurring pitfall in neurosymbolic graph indexing is overloading a single numerical coordinate (e.g., a vertex
prime index or embedding dimension) to encode syntactic surface form, semantic polarity, and structural arity
simultaneously. We enforce a strict partitioning principle:
Definition 3.1(Orthogonality Invariant).A four-layer hyperontology H4= (X,E,Π syn,Πlf,Πord/card ,Πarith)
satisfies theOrthogonality Invariantif the four representational subspaces are maintained as disjoint, non-
interfering projections:
Πsyn(e)⊥Π lf(e)⊥Π ord/card (e)⊥Π arith(e),∀e∈E,(1)
coupled exclusively through explicit, lossless algebraic composition at retrieval ( Rλ) and indexing ( KCRT)
time.
In plain terms, each layer acts as an independent mathematicalprojection( Π, the standard notation for
extracting one coordinate from a composite space): every clinical claim is recorded along four separate
dimensions—surface wording ( Πsyn), canonical meaning and polarity ( Πlf), entity structure ( Πord/card ), and
a compact numeric index ( Πarith)—so refining one tier never corrupts another. Figure 1 summarizes the
end-to-end data flow across these four symbolic tiers.
Layer 1 (Π syn): Surface Syntactic–Semantic Subspace
Dependency sn-grams Φsn(x)in Sidorov metalanguage µ(τ) (e.g.,
inhibits[metformin,gluconeogenesis] )−→ Symmetric PSD similarity matrix SPSDvia nor-
malized Gram projection−→Gelbukh–Sidorov Soft Cosine soft_cos S(a,b)(collapses to cosine atS=I).
Layer 2 (Π lf): Meaning-Text Lexical Function Subspace (Kolesnikova / Mel’ ˇcuk)
65 Simple Standard LFs ( ID∈ {1,...,65} ,Neutral=0 ): bilingual support-verb promotion ( Oper 1,
Oper 2,Func 0,Labor 12), polarity operator tagging ( CausFunc 0,LiquFunc 0,Fact 0,AntiFact 0,
Incep/Cont/Fin ), intensity modifiers ( Magn ,AntiMagn ), and symbolic bypass (SMILES / equations
/ tables).
Layer 3 (Π ord/card ): Attributedn-Ary Hyperedges & Canonical Merging
Hyperedge tuple e=⟨rel(e),LF(e),[(i,c i,ωi)]k
i=1,κ(e),ρ(e)⟩ . Polarity-preserving canonical merge iff
Jacc(e 1,e2)≥0.75∧CompatLF(e1,e2)∧soft_cos S(ve1,ve2)≥τ merge .
Layer 4 (Π arith): Coprime Prime Signatures, CRT Keys & Budgeted Retrieval
OEIS A000040 prime labels pv; lossless CRT key KCRT≡(σ(e)mod 997,lf_id,κ(e),ρ(e)) (modM)
with Mset= (997,97,31,13) ; prime-jump stride ∆s=p s; normalized scoring Rλ(e,q) + greedy token-
budgeted slice selection & peripheral attribute pruning.
Figure 1: Four-Layer Neurosymbolic Hyperontology Architecture ( auto-hyperontology v0.5.0), strictly
enforcing the Orthogonality Invariant across syntactic, lexical-functional, ordinal-cardinal, and arithmetic
subspaces.
3.2 Layer 1 (Π syn): Bifurcated Syntacticn-Grams and PSD Soft Cosine
Given a clause or hyperedge description x, we extract dependency-inspired syntactic n-grams Φsn(x)
(nmax=3) following Sidorov’s bifurcated bracket-and-comma metalanguage µ(τ) [17,20]. Linear

Four-Layer Neurosymbolic Hyperontology Architecture (Hyper-RAGv0.5.0)5
head-dependent chains are serialized as head[dep] andhead[dep1[dep2]] , whereas non-continuous
bifurcations around prepositions, conjunctions, or central predicates are serialized as head[arg1,arg2] (e.g.,
inhibits[metformin,gluconeogenesis]).
LetF={f 1,...,f m}denote the union of sn-gram and content-lemma features for two objectsa ,b∈Rm
≥0.
We first compute a raw pairwise feature similarity matrix Sraw∈[0,1]m×mcombining normalized Levenshtein
structural similarity on serialized sn-grams with morphological/lexical overlapσ sem:
(Sraw)i j=α(︁
1−˜dedit(µ(f i),µ(f j)))︁
+(1−α)σ sem(fi,fj),α∈[0,1].(2)
Intuitively, whereas standard cosine similarity treats distinct clinical phrases such as“reduces glucose”and
“lowers blood sugar”as completely unrelated ( 0exact-word overlap), the Soft Cosine Measure uses a feature-
similarity table Sto award partial credit across related terms. Because a raw heuristic similarity table Srawcan
occasionally violate geometric distance rules—producing negative squared lengthsa⊤Sa<0and undefined
square roots [ 2]—we project Srawonto the Positive Semi-Definite (PSD) cone via normalized Gram projection:
Proposition 3.1(Guaranteed PSD Soft Cosine Metric).Let G=S⊤
rawSrawand define (SPSD)i j=G i j/√︁GiiGj j
(with (SPSD)ii=1). Then SPSDis symmetric and positive semi-definite (u⊤SPSDu≥0for allu ∈Rm), and the
resulting Gelbukh–Sidorov Soft Cosine Measure [19],
soft_cos SPSD(a,b) =a⊤SPSDb√︁
a⊤SPSDa√︁
b⊤SPSDb∈[0,1],(3)
is well-defined for all non-zeroa ,b∈Rm
≥0and reduces identically to standard cosine similarity when SPSD=I.
Proof. For anyu ∈Rm, letD=diag(G−1/2
11,...,G−1/2
mm). Thenu⊤SPSDu=u⊤DS⊤
rawSrawDu=∥S rawDu∥2
2≥0.
Symmetry follows immediately from G⊤=G, and unit diagonal normalization follows from Gii>0since
(Sraw)ii=1.
3.3 Layer 2 (Π lf): Mel’ ˇcuk–Kolesnikova Lexical Function Canonicalization
To normalize predicate surface variation across clinical prose, Layer 2 implements a deterministic catalog
of65 Simple Standard Mel’ ˇcuk Lexical Functions( ID∈ {1,...,65} , plus0forNeutral ) spanning
paradigmatic LFs ( Syn,Anti ,Conv 21,Gener ,S0–S3,A0–A2), syntagmatic support verbs ( Oper 1,Oper 2,
Oper 3,Func 0–Func 2,Labor 12), phasals ( Incep ,Cont ,Fin), causation/liquidation ( CausFunc 0,LiquFunc 0,
Perm ), fulfillment ( Fact 0,AntiFact 0,Real 1), manifestation/instrumentation ( Manif ,Sympt ,Instr ,Propt ),
and intensity/evaluation modifiers (Magn,AntiMagn,Plus,Minus,Ver,AntiVer,Bon,AntiBon) [13, 6].
During ingestion,LexicalFunctionCanonicalizerexecutes three rules:
1.Symbolic-Domain Bypass: Inputs matching purely formal strings (chemical SMILES notation, raw
algebraic equations without natural-language lexemes, or numeric CSV/TSV rows) bypass Layer 2
untouched (lf_operator = Neutral) to avoid distorting non-linguistic tokens.
2.Bilingual Support-Verb Promotion: Light-verb collocations in English and Spanish (e.g.,“per-
forms a biopsy”/“realiza una biopsia” ↦→Oper 1,“undergoes surgery” ↦→Oper 2) promote the
predicative noun to the canonical relation ( biopsy ,surgery ) while recording the LF tag and setting
support_verb_promoted = True.
3.Operator Polarity & Compatibility Predicate: Each hyperedge receives a primary operator class
LF(e)and modifier set. Crucially, we define an explicit polarity incompatibility set
ILF={︁
{CausFunc 0,LiquFunc0},{Fact 0,AntiFact 0},{Ver,AntiVer},
{Bon,AntiBon},{Magn,AntiMagn},{Incep,Fin}}︁
,
so that CompatLF(e1,e2) =False whenever {LF(e 1),LF(e 2)} ∈I LF. In clinical practice, this acts as
a hard semantic guardrail: two claims sharing the exact same drug and disease are never merged if
one states that the interventioncausesan effect ( CausFunc 0) while the other states that itprevents or
eliminatesit (LiquFunc 0).

Four-Layer Neurosymbolic Hyperontology Architecture (Hyper-RAGv0.5.0)6
3.4 Layer 3 (Π ord/card ): Attributedn-Ary Hyperedges and Canonical Merging
Each hyperedge is stored as an attributed tuple preserving backwards compatibility with the Proto-AGI
v4.0JSON schema:
e=⟨︁
rel(e),LF(e),[(i,c i,ωi)]k
i=1,κ(e),ρ(e)⟩︁
,(4)
where (i,c i,ωi)records ordinal slot i, participating concept ci∈X, and normalized weight ωi;κ(e) =|e| is
cardinality; andρ(e)∈ {0,1,2}is the RAPTOR abstraction tier. To eliminate near-duplicate hyperedges ex-
tracted across overlapping chunks without collapsing contradictory clinical claims, canonical_merge_edges
merges(e 1,e2)if and only if:
|X(e 1)∩X(e 2)|
|X(e 1)∪X(e 2)|≥0.75∧CompatLF(e1,e2)∧soft_cos SPSD(ve1,ve2)≥τ merge,(5)
with defaultτ merge=0.72.
3.5 Layer 4 (Π arith): Lossless CRT Keys, NormalizedR λ, and Budget Pruning
Every vertex v∈X receives a distinct prime label pvfrom OEIS A000040 ordered by connectivity degree,
yielding edge signature σ(e) =(︁
∏v∈epv)︁
mod 997 . To index all four layers in a single 32-bit integer without
coordinate collision, we select four pairwise-coprime prime moduli Mset= (m 1,m2,m3,m4) = (997,97,31,13)
with productM=38,973,727:
Proposition 3.2(Lossless CRT Congruence Key).For any hyperedge ewith lf_id(e)<97 ,κ(e)<31 , and
ρ(e)<13 , the Chinese Remainder Theorem guarantees a unique congruence key KCRT(e)∈ {0,...,M−1}
satisfying
KCRT(e)≡σ(e) (mod 997),K CRT(e)≡lf_id(e) (mod 97),
KCRT(e)≡κ(e) (mod 31),K CRT(e)≡ρ(e) (mod 13),(6)
from which all four coordinates are recovered exactly in O(1)modular operations.
Intuitively, KCRT(e)functions as a lossless numeric barcode: rather than maintaining four separate lookup ta-
bles, a single 32-bit integer packs all four layer coordinates so any coordinate can be read back instantaneously
with one integer remainder operation (% 997,% 97,% 31, or% 13).
At query time, candidate hyperedges incident to seed nodes are ranked by a weighted balance of semantic
relevance (55%) and structural connectivity (45%), formalized as the convex normalized score
Rλ(e,q) =λ ˆ︁Ssem(e,q)+(1−λ) ˆ︁Stopo(e,q),λ=0.55,(7)
whereˆ︁Ssem(e,q) min-max normalizes min(︁
1,soft_cos SPSD(vq,ve)+δ LF(q,e))︁
(with +0.15 intent boost when
query LF intent matches LF(e) ) andˆ︁Stopo(e,q) normalizes seed coverage combined with log(1+F OC(e)).
Finally, when a strict prompt token budget Bis specified (e.g., B=1,600 ),ProtoAGIReasoner strips internal
metadata ( ordinal_slots ,crt_key ) from the LLM prompt slice, prioritizes nodes incident to top-ranked
edges, and applies compact attribute pruning to peripheral non-seed nodes.
4 Experimental Protocol
All experiments were executed in isolated Google Colab subprocesses comparing the prior v0.4.0 baseline
against the four-layer v0.5.0 release (now merged on main , tagv0.5.0 ) against a live local/remote Ollama
server, persisting hyperontology JSON caches, manifests, per-question logs, and figures to Google Drive.
To handle reasoning traces emitted by modern local LLMs (e.g., <think>...</think> and Ollama’s
Thinking... ...done thinking. blocks),sanitize_json_payload strips reasoning wrappers prior
to JSON parsing and logs fallback counts to ensure genuine LLM compilation.
We conduct two complementary empirical studies on qiaojin/PubMedQA (pqa_labeled ,N=6 pilot corpus,
max_edges = 4):

Four-Layer Neurosymbolic Hyperontology Architecture (Hyper-RAGv0.5.0)7
•Study 1 (Multi-Teacher & Cross-Version Comparison): Compares two distinct Teacher compilers—
qwen38flash:latest (generalist) and medgemma2:26b (biomedical specialist)—across main
v0.4.0 ,MTT v0.5.0 (full), and MTT v0.5.0 (1,600-token budget) against Okapi BM25, using
qwen3:30b-a3b-instruct-2507-q8_0 as Student and Judge, reporting both semantic evaluation
and strict symmetric lexical overlap against the raw abstract.
•Study 2 (Rigorous Five-System Ablation & Three-Suite Stress Test): Eliminates self-judging
bias completely by using three independent model families:Teacher = medgemma2:26b ,Stu-
dent =intuyt:macro , andBlind Randomized Judge = qwen3:30b-a3b-instruct-2507-q8_0
(temperature = 0.0 ). Five systems—(1) Flat Text RAG (BM25) , (2)Hyper-RAG main (v0.4.0) ,
(3)MTT v0.5.0 (Ablation:S=I) , (4)MTT v0.5.0 (Full 4-Layer) , and (5) MTT v0.5.0
(Budget 1600t) —are evaluated across 14 tasks per system (70 blind-judged outputs):Suite A(6
standardPubMedQA clinical questions),Suite B(5 adversarial out-of-scope biomedical refusal questions
absent from the corpus: CRISPR-Cas9 sickle cell, lecanemab ARIA-E, semaglutide MACE, H5N1
oseltamivir, CAR-T lupus nephritis), andSuite C(3 multi-hop cross-study synthesis tasks spanning
pairs of indexed PMIDs). Uncertainty is quantified via B=2,000 nonparametric 95% bootstrap
confidence intervals.
5 Experimental Results and Ablation Analysis
5.1 Study 1: Multi-Teacher and Cross-Version Performance
Table 1 and Figure 2 present the head-to-head results across both Teacher compilers and both architecture
versions (v0.4.0vs.v0.5.0).
Table 1: Study 1: Multi-Teacher and Cross-Version PubMedQA Benchmark ( N=6 ,max_edges = 4 , Stu-
dent/Judge: qwen3:30b-a3b-instruct-2507-q8_0 ). Semantic scores vs. strict symmetric lexical overlap
against raw abstracts.
System [Teacher] Judge Faith. Judge Corr. Dec. Acc. Lex. Supp. Lex. Recall Prompt Tok. Latency
Flat Text RAG (BM25) 92% 91% 83%72%48%519 2.3 s
mainv0.4.0 [qwen38flash] 73% 72% 83% 53%54%7,648 16.2 s
MTTv0.5.0 [qwen38flash] 84% 86%100%54% 48% 8,246 14.4 s
MTT1600t [qwen38flash] 83% 79% 83% 50% 43% 1,576 14.7 s
mainv0.4.0 [medgemma2] 77% 79%100%42% 43% 2,592 9.3 s
MTTv0.5.0 [medgemma2] 82% 84%100%48% 50% 2,780 13.6 s
MTT1600t [medgemma2]89% 92% 100%40% 37% 1,575 12.1 s
Figure 2: Study 1: Three-panel comparison across semantic evaluation (left), strict symmetric lexical overlap
against raw abstracts (center), and context footprint / latency (right) for qwen38flash andmedgemma2
teachers.

Four-Layer Neurosymbolic Hyperontology Architecture (Hyper-RAGv0.5.0)8
Three findings stand out from Study 1:
1.Consistent Gains of v0.5.0 overv0.4.0 Across Both Teachers: With qwen38flash ,MTT v0.5.0
improves Judge Faithfulness by +11 points ( 73%→84% ), Correctness by +14 points ( 72%→86% ),
and Decision Accuracy by +17 points ( 83%→100% ). Withmedgemma2 ,MTT v0.5.0 improves both
Faithfulness and Correctness by +5points, while MTT 1600t [medgemma2] reaches the highest overall
correctness ( 92%, surpassing BM25’s 91%) and 100% Decision Accuracy ( +17 points over BM25)
while cutting context footprint by 39% relative to main v0.4.0 [medgemma2] and79% relative to
main v0.4.0 [qwen38flash].
2.Methodological Finding on Lexical vs. Semantic Evaluation: Comparing the left and center panels of
Figure 2 reveals a striking divergence: MTT 1600t [medgemma2] registers the lowest strict 5-character
lexical term support ( 40%), yet achieves the highest semantic clinical correctness ( 92%) and 100%
decision accuracy. Because a biomedical specialist compiler ( medgemma2 ) normalizes raw abstract
phrasing into canonical clinical terminology, naive stem-overlap metrics systematically penalize valid
ontological abstraction while rewarding BM25 for verbatim copying (72%).
3.Why BM25 Retains Advantages on Single-Doc Latency and Tokens: On a 6-abstract single-
document lookup corpus, BM25 fits nearly the entire target abstract inside 519tokens in a single
LLM call ( 2.3s), whereas ProtoAGIReasoner performs two calls (Semantic Bridge + ReAct forensic
synthesis) and incurs JSON structural overhead.
5.2 Study 2: Controlled Five-System Ablation with Independent Blind Judge
Table 2 and Figure 3 report the blinded independent-judge ablation ( Teacher: medgemma2 ,Student:
intuyt:macro,Blind Judge: qwen3:30b-a3b) across all three stress-test suites.
Table 2: Study 2: Rigorous Five-System Ablation and Three-Suite Stress Test ( Teacher: medgemma2:26b ,
Student: intuyt:macro ,Blind Judge: qwen3:30b-a3b , temperature 0.0). Values show means
across suites from Figure 3.
System PQA Faith. PQA Corr. PQA Dec. Acc. Multi-Hop Corr. Adv. Refusal Mean Tokens
Flat Text RAG (BM25)≈82%≈82% 83% 81.7% 100%≈540
Hyper-RAG main(v0.4.0)≈76%≈77%100% 85.0% 100%≈3,600
MTT v0.5.0(Ablation:S=I)≈83%≈72%100%93.3% 100%≈3,410
MTT v0.5.0(Full 4-Layer)≈94%≈96%100% 91.7%100%≈3,360
MTT v0.5.0(Budget 1600t)≈87%≈90%100% 46.7% 100%≈1,530
Core Ablation Takeaway:Enabling Layer 1 PSD Soft Cosine ( S) over Sidorov sn-grams alongside Layer 2
Mel’ ˇcuk Lexical Functions lifts single-document clinical correctness from ≈72% (S=I ) to≈96% (Full
4-Layer), collapses 95% bootstrap CI error bars from ±25% to±3% , achieves 91.7% multi-hop synthesis
(+10.0 pts over BM25), and strictly Pareto-dominates both main v0.4.0 andMTT (S=I) at≈96%
composite quality with fewer tokens thanv0.4.0.
Detailed analysis of the four panels in Figure 3 yields four mechanistic insights:
•Panel A (Isolating Layer 1 Soft Cosine vs. Layer 2 LFs): Removing Soft Cosine ( S=I ) preserves
100% decision accuracy and improves faithfulness over v0.4.0 (≈83% vs.76%), but leaves high
question-to-question variance (wide black error bars spanning ≈45% –99%, mean correctness ≈72% ).
Restoring the PSD Soft Cosine similarity matrix SPSDover bifurcated sn-grams ( Full 4-Layer ) lifts
Faithfulness to ≈94% and Correctness to ≈96% while collapsing the 95% bootstrap CI to roughly
±3% , directly confirming the synergy between Layer 1 syntactic-semantic matching and Layer 2 LF
operator alignment.

Four-Layer Neurosymbolic Hyperontology Architecture (Hyper-RAGv0.5.0)9
Figure 3: Study 2: Four-panel rigorous ablation and stress-test evaluation ( Teacher: medgemma2 ,Student:
intuyt:macro ,Blind Judge: qwen3:30b-a3b ). Error bars show 95% bootstrap confidence intervals
(B=2,000).

Four-Layer Neurosymbolic Hyperontology Architecture (Hyper-RAGv0.5.0)10
•Panel B (Multi-Hop Cross-Study Synthesis and Adaptive Budgeting): On multi-hop cross-study
synthesis, both MTT (S=I) (93.3% ) andMTT Full 4-Layer (91.7% ) outperform BM25 ( 81.7% )
by+10.0 to+11.6 points with tightly bounded variance, whereas BM25 exhibits severe instability
(95% CI spanning 57%–107% ). Critically, MTT Budget 1600t drops to 46.7% on two-study synthesis
despite achieving ≈90% on single-study PubMedQA (Panel A). This exposes a clear design law: static
token caps suffice for single-study lookup ( L0/L1), whereas multi-hop synthesis ( L2) requires scaling
the budget proportionally to the RAPTOR cardinality gate (e.g.,B(L 2)≈2×1,600=3,200 tokens).
•Panel C (Adversarial Out-of-Scope Refusal): All five systems achieve 100% correct refusal and
0%hallucination. Because our five out-of-scope biomedical topics share zero lexical overlap with the
six indexed abstracts and RealFlatTextRAG explicitly instructs refusal when chunks lack evidence, a
strong instruction-following Student ( intuyt:macro ) refuses cleanly under both BM25 and Hyper-
RAG. Differentiating hallucination resistance at the retrieval layer therefore requiresnear-domain,
entity-confusableadversarial queries that share corpus entities while probing unstated dosages or
inverted causal polarities.
•Panel D (Pareto Frontier): Across all three suites combined, MTT v0.5.0 (Full 4-Layer) occupies
the unique top Pareto point ( ≈96% composite clinical quality at ≈3,360 tokens), standing +8.5 points
above BM25 ( ≈87.8% ),MTT (S=I) (≈88.3% ), andmain v0.4.0 (≈87.4% ) while using fewer
prompt tokens thanv0.4.0(≈3,600).
6 Limitations, Threats to Validity, and Future Work
First, while our three-suite evaluation spans 70 blind-judged outputs across five controlled systems, the
underlying PubMedQA pilot corpus comprises N=6 articles; scaling the exact medgemma2 +intuyt:macro +
qwen3:30b-a3b pipeline to N∈ {30,50,200} is necessary to establish formal paired Wilcoxon significance
(p<0.05 ) on single-document subsets. Second, our current sn-gram extractor employs lightweight clause-
structure heuristics to remain zero-dependency; integrating full neural dependency parsers (e.g., Universal
Dependencies via Stanza/spaCy) as an optional backend is expected to strengthen Layer 1 on deeply nested
clinical syntax. Third, replacing raw JSON serialization of CURRENT GRAPH SLICE with a compact linear
typed-edge notation can reduce token overhead by an estimated 35%–45% without losing structural fidelity.
Finally, we plan to implement RAPTOR-adaptive token budgeting, evaluate near-domain entity-confusable
adversarial queries, and extend Layer 2 Mel’ ˇcuk Lexical Functions to cross-lingual retrieval across Spanish
and Mexican Indigenous languages (P’urhépecha and Náhuatl).
7 Conclusion
We introduced a Four-Layer Neurosymbolic Hyperontology Architecture ( auto-hyperontology v0.5.0) that
integrates Sidorov’s bifurcated syntactic n-grams, Gelbukh–Sidorov–Batyrshin PSD Soft Cosine Similarity,
Kolesnikova–Mel’ ˇcuk Meaning-Text Lexical Functions, attributed n-ary hyperedge canonical merging, and
lossless CRT arithmetic congruence indexing under a strict Orthogonality Invariant. Empirical evaluation
onPubMedQA across multiple teacher compilers and a blinded, model-independent five-system ablation
demonstrates that unifying all four layers delivers substantial gains over both flat Okapi BM25 and our prior
v0.4.0 hyperontology—achieving ≈94% faithfulness, ≈96% clinical correctness, 100% decision accuracy
with collapsed bootstrap variance ( ±3% ),91.7% multi-hop cross-study synthesis, and strict Pareto dominance
at lower token cost than v0.4.0 . All source code, unit tests, and reproducible Google Colab evaluation
notebooks are openly released under the Apache-2.0 license at https://github.com/christianemaldonadomti/
auto-hyperontology (branchmain, release tagv0.5.0).

Four-Layer Neurosymbolic Hyperontology Architecture (Hyper-RAGv0.5.0)11
References
[1] R. Arp, B. Smith, and A. D. Spear,Building Ontologies with Basic Formal Ontology. Cambridge, MA:
MIT Press, 2015.
[2]I. Batyrshin, “Towards a general theory of similarity and association measures: Similarity, dissimilarity
and correlation functions,”Journal of Intelligent & Fuzzy Systems, vol. 36, no. 4, pp. 2977–3004, 2019.
[3]I. Z. Batyrshin, “Data science: Similarity, dissimilarity and correlation functions,” inArtificial Intelli-
gence (LNAI 11866), G. S. Osipov et al., Eds. Cham: Springer, 2019, pp. 13–28.
[4] C. Berge,Hypergraphs: Combinatorics of Finite Sets. Amsterdam: North-Holland, 1989.
[5]D. Edge, H. Trinh, N. Cheng, J. Bradley, A. Chao, A. Mody, S. Truitt, and J. Larson, “From Local to
Global: A Graph RAG Approach to Query-Focused Summarization,”arXiv preprint arXiv:2404.16130,
2024.
[6]A. Gelbukh and O. Kolesnikova,Semantic Analysis of Verbal Collocations with Lexical Functions,
Studies in Computational Intelligence, vol. 414. Berlin, Heidelberg: Springer, 2013.
[7]Z. Guo, L. Xia, Y . Yu, T. Ao, and C. Huang, “LightRAG: Simple and Fast Retrieval-Augmented
Generation,”arXiv preprint arXiv:2410.05779, 2024/2025.
[8]Q. Jin, B. Dhingra, Z. Liu, W. W. Cohen, and X. Lu, “PubMedQA: A Dataset for Biomedical Research
Question Answering,” inProc. 2019 Conference on Empirical Methods in Natural Language Processing
(EMNLP-IJCNLP), Hong Kong, China, 2019, pp. 2567–2577.
[9]O. Kolesnikova and A. Gelbukh, “Semantic relations between collocations: A Spanish case study,”
Revista Signos, vol. 45, no. 78, pp. 44–59, 2012.
[10] O. Kolesnikova and A. Gelbukh, “Dictionary and Corpus-Based Study of Lexical Functions in Spanish,”
Polibits, no. 60, pp. 5–14, 2019.
[11] P. Lewis, E. Perez, A. Piktus, F. Petroni, V . Karpukhin, N. Goyal, H. Küttler, M. Lewis, W.-t. Yih,
T. Rocktäschel, S. Riedel, and D. Kiela, “Retrieval-Augmented Generation for Knowledge-Intensive
NLP Tasks,” inAdvances in Neural Information Processing Systems (NeurIPS), vol. 33, pp. 9459–9474,
2020.
[12] I. Mel’ ˇcuk,Opyt teorii lingvistiˇ ceskix modelej “Smysl ⇔Tekst” [Outline of a Theory of Linguistic
Models “Meaning⇔Text”]. Moscow: Nauka, 1974.
[13] I. Mel’ ˇcuk, “Lexical Functions: A Tool for the Description of Lexical Relations in a Lexicon,” inLexical
Functions in Lexicography and Natural Language Processing, L. Wanner, Ed. Amsterdam/Philadelphia:
John Benjamins, 1996, pp. 37–102.
[14] I. Mel’ ˇcuk,Semantics: From Meaning to Text, vol. 1. Amsterdam/Philadelphia: John Benjamins, 2012.
[15] S. Robertson and H. Zaragoza, “The Probabilistic Relevance Framework: BM25 and Beyond,”Founda-
tions and Trends in Information Retrieval, vol. 3, no. 4, pp. 333–389, 2009.
[16] P. Sarthi, S. Abdullah, A. Tuli, S. Khanna, A. Goldie, and C. D. Manning, “RAPTOR: Recursive
Abstractive Processing for Tree-Organized Retrieval,” inProc. Twelfth International Conference on
Learning Representations (ICLR), 2024.
[17] G. Sidorov, “Syntactic Dependency Based N-grams in Rule Based Automatic English as Second
Language Grammar Correction,”International Journal of Computational Linguistics and Applications
(IJCLA), vol. 4, no. 2, pp. 169–188, 2013.

Four-Layer Neurosymbolic Hyperontology Architecture (Hyper-RAGv0.5.0)12
[18] G. Sidorov, F. Velasquez, E. Stamatatos, A. Gelbukh, and L. Chanona-Hernández, “Syntactic N-grams
as machine learning features for natural language processing,”Expert Systems with Applications, vol. 41,
no. 3, pp. 853–860, 2014.
[19] G. Sidorov, A. Gelbukh, H. Gómez-Adorno, and D. Pinto, “Soft Similarity and Soft Cosine Measure:
Similarity of Features in Vector Space Model,”Computación y Sistemas, vol. 18, no. 3, pp. 491–504,
2014.
[20] G. Sidorov,Syntactic n-grams in Computational Linguistics, SpringerBriefs in Computer Science. Cham:
Springer Nature, 2019.
[21] N. Thakur, N. Reimers, A. Rücklé, A. Srivastava, and I. Gurevych, “BEIR: A Heterogeneous Benchmark
for Zero-shot Evaluation of Information Retrieval Models,” inProc. NeurIPS Datasets and Benchmarks
Track, 2021.
[22] L. Zheng, W.-L. Chiang, Y . Sheng, S. Zhuang, Z. Wu, Y . Zhuang, Z. Lin, Z. Li, D. Li, E. P. Xing,
H. Zhang, J. E. Gonzalez, and I. Stoica, “Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena,”
inAdvances in Neural Information Processing Systems (NeurIPS), vol. 36, 2023.