# Ontology-RAG: Zero-LLM-Index Subject-Document Ontologies and Receiver-Typed VirtualSet Traversal for Multi-Hop Reasoning

**Authors**: Qunhui Zhang

**Published**: 2026-12-03 10:18:10

**PDF URL**: [https://arxiv.org/pdf/2612.05414v1](https://arxiv.org/pdf/2612.05414v1)

## Abstract
Multi-hop retrieval-augmented generation confronts a sharp cost-accuracy dilemma: flat retrieval misses cross-document bridges, OpenIE Graph-RAG invokes tens of thousands of indexing LLM calls, parent-boosted containment trees monopolize single documents, and standard cross-encoders demote unstated second-hop passages. We present Ontology-RAG, a generic retrieval architecture built purely on Entitir's executable OntologyWorld and receiver-typed Outline VirtualSet algebra. With zero offline LLM calls, raw repositories compile into a normalized 12-definition subject-document ontology whose sentence-scoped SubjectMention incidences raise complete gold-chain connectivity to 88.1%, 69.1%, and 88.9% on MuSiQue, 2WikiMultiHopQA, and HotpotQA. Over this single ontology, Ontology-RAG exposes two modes: Light Mode evaluates one fixed VirtualSet expression across every corpus with zero query LLM calls via residual-gated bipartite propagation and lazy edge-sentence provenance in VirtualSet.rerank; Heavy Mode performs multi-round receiver-typed VirtualSet traversal with pre-execution Generic Constraints Projection (GCP) self-type (~this) inference and member-guided repair. Across 3,000 Wikipedia queries, Light Mode reaches 86.48% macro Recall@5 (+12.64 pp EM / +13.98 F1 in same-reader QA) and Heavy Mode reaches 94.81% Recall@5 (74.36 F1, 1,000 queries); on 2,255 MultiHop-RAG news queries, Light Mode transfers zero-shot at 78.45% Hits@4 (leading Inference at 83.33%) while ontology-free Entitir Hybrid+Rerank+Div. leads explicit-clause queries at 80.71%.

## Full Text


<!-- PDF content starts -->

IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING 1
Ontology-RAG: Zero-LLM-Index
Subject–Document Ontologies and
Receiver-TypedVirtualSetTraversal for
Multi-Hop Reasoning
Qunhui Zhang
Abstract—Multi-hop retrieval-augmented generation confronts a sharp cost–accuracy dilemma: flat retrieval misses cross-document
bridges, OpenIE Graph-RAG invokes tens of thousands of indexing LLM calls, parent-boosted containment trees monopolize single
documents, and standard cross-encoders demote unstated second-hop passages. We presentOntology-RAG, a generic retrieval
architecture built purely on Entitir’s executableOntologyWorldand receiver-typedOutline VirtualSetalgebra. Withzero offline
LLM calls, raw repositories compile into a normalized 12-definition subject–document ontology whose sentence-scoped
SubjectMention incidences raise complete gold-chain connectivity to 88.1%, 69.1%, and 88.9% on MuSiQue, 2WikiMultiHopQA, and
HotpotQA. Over this single ontology, Ontology-RAG exposes two modes:Light Modeevaluatesone fixedVirtualSetexpression
across every corpus with zero query LLM calls via residual-gated bipartite propagation and lazy edge-sentence provenance in
VirtualSet.rerank ;Heavy Modeperforms multi-round receiver-typed VirtualSet traversal with pre-execution Generic Constraints
Projection (GCP) self-type (~this) inference and member-guided repair. Across 3,000 Wikipedia queries, Light Mode reaches 86.48%
macro Recall@5 (+12.64 pp EM / +13.98 F1 in same-reader QA) and Heavy Mode reaches 94.81% Recall@5 (74.36 F1, 1,000 queries);
on 2,255 MultiHop-RAG news queries, Light Mode transfers zero-shot at 78.45%Hits@4(leadingInferenceat 83.33%) while
ontology-free EntitirHybrid+Rerank+Div.leads explicit-clause queries at 80.71%.
Index Terms—Multi-hop retrieval-augmented generation, executable ontology, hybrid graph-vector query processing, receiver-preserving
self-types, zero-LLM graph indexing, provenance-aware reranking.
✦
1 INTRODUCTION
RETRIEVAL-AUGMENTEDgeneration (RAG) grounds large
language models (LLMs) in external document reposito-
ries by retrieving supporting passages prior to answer synthe-
sis [1], [2], [3]. While single-step dense retrieval performs well
when one self-contained passage answers a query, scientific,
enterprise, and encyclopedic workloads routinely demand
multi-hop reasoning: aggregating comparative or temporal
facts across disparate sources, or resolving sequential chains
of unstated intermediate bridge entities [4], [5], [6], [7].
Existing multi-hop RAG architectures face four structural
bottlenecks:
1) Topological blindness in flat chunk retrieval.Stan-
dard RAG slices documents into isolated chunks
ranked in a single vector space [2], [8], [9]. Flat
chunking severs document hierarchy and cross-
document entity links: on cross-source comparison
and temporal queries in MultiHop-RAG [6], flat
dense retrieval captures the lexically dominant entity
while missing its counterpart; on 4-hop chains in
MuSiQue [4], where bridge entities in hops 2–4 never
appear in the surface question, flat dense retrieval
achieves0.00%complete-chain recall (AllGold@5).
2) The tree-monopolization trap in parent-boosted
hierarchies.A seemingly natural remedy is to or-
•Q. Zhang is with the School of Software, Shanghai Jiao Tong University,
800 Dongchuan Road, Shanghai 200240, China.
E-mail: will_zhang@sjtu.edu.cnganize chunks into a containment tree ( Folder
→Document→Chunk ) and propagate parent-
document relevance onto child chunks. Counter-
intuitively, we prove analytically (Proposition 1)
that linear parent-score propagationwithoutlateral
cross-document edges and per-document diversity
control degrades multi-document recall below flat
retrieval: sibling chunks of a top-scoring parent
document monopolize the top- Kwindow and crowd
out complementary evidence documents.
3) Prohibitive offline LLM indexing in OpenIE Graph-
RAG.Recent Graph-RAG architectures—including
GraphRAG [10], LightRAG [11], HippoRAG [12],
HippoRAG 2 [13], SubgraphRAG [14], and Ho-
pRAG [15]—extract entity–relation triples by prompt-
ing an LLM offline across every passage (e.g., 27,586
Llama-3.3-70B calls across the 3-benchmark Hip-
poRAG 2 suite, paired with a 7B dense encoder [16]).
Even recent relation-free bipartite graph indexing
such as LinearRAG [17] eliminates offline LLM
extraction at the cost of trailing 70B OpenIE retrieval
when unstated second-hop bridges require joint
semantic verification. Meanwhile, coarse non-LLM
title wikilinks connect only15.0%of complete gold
chains on MuSiQue (18.5% even with document-level
DocumentLinkchannels).
4) Cross-encoder hidden-bridge inversion.Sim-
ply appending a standard neural cross-encoder
arXiv:2612.05414v1  [cs.IR]  3 Dec 2026

IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING 2
fCE(q, c) [18] onto graph-expanded candidates back-
fires on sequential multi-hop chains: because second-
hop target passages ctanswer an unstated intermedi-
ate entity u∗/∈Tokens(q) rather than sharing surface
entities with q, unconditioned cross-attention system-
atically demotes ctbelow single-hop distractors that
mention a query entity (Lemma 1).
We address all four challenges withOntology-RAG,
a generic two-mode retrieval architecture built100% on
Entitir’s executable OntologyWorld and receiver-typed
Outline VirtualSet query engine[19], [20], with zero
dataset-specific branches and zero external scoring scripts. At
indexing time, Ontology-RAG compiles raw document repos-
itories withzero LLM callsinto a normalized12-definition
executable ontology spine( Folder ,FolderLink ,Document ,
DocumentLink ,Chunk ,Subject ,SubjectMention , plus
five typed enumerations). Fine-grained Subject←
SubjectMention→Chunk incidence edges separate
canonical defining passages ( PRIMARY ,salience≥1.9 )
from sentence-scoped in-prose references ( EXPLICIT ), lifting
complete gold-chain connectivity on MuSiQue from 15.0%
to88.1%(69.1%on 2WikiMultiHopQA and88.9%on Hot-
potQA).
At query time, every retrieval operation executes na-
tively inside Entitir’s Outline interpreter over receiver-
preserving VirtualSet<T> collections ( future-this self-
type ~this ), combining relational SQL pushdown and
batched 400-ID foreign-key hydration ( LazySetValue )
with lazy ID-stub scoring and edge-sentence provenance
streams ( StreamSetValue ). Over this single generic engine,
Ontology-RAG exposesonly two generic modes:
•Light Mode (0 indexing LLM, 0 query LLM):
Evaluatesone fixed Outline VirtualSet ex-
pressionacross every corpus (Listing 1): hybrid
nearest /fts + query- Subject seeds verified
by Pass-1 rerank , 2–3-hop SubjectMention
(gather /reweight /scatter ) and lateral
DocumentLink expansion gated by orthogonal
vector/lexical residuals ( nearest_residual ,
fts_residual ,gate ),mmr, and Pass-2 provenance-
conditioned rerank (bge-reranker-v2-m3 ,
568M) +diversify.
•Heavy Mode (0 indexing LLM, free multi-
round VirtualSet traversal):An agent
(deepseek-v4.1-flash-1017 , temp 0.0) executes
up to B=5 rounds of pure VirtualSet queries
over the identical OntologyWorld from the auto-
introspected schema and Listing 1, with compile-time
GCP member-guided repair and grounded QA. A
zero-oracle confidence router ( auto /dual RRF)
interpolates between modes under any budget.
Our main contributions are fourfold:
•Zero-LLM 12-definition OntologyWorld and struc-
tural diagnosis of multi-hop failure modes.We
formalize explicit multi-clause vs. hidden-bridge
multi-hop retrieval, prove the parent-boost tree-
monopolization condition (Proposition 1) and batched
FK / lazy-stream I/O complexity bounds (Propo-
sition 2), characterize cross-encoder hidden-bridgeinversion (Lemma 1), and compile four multi-hop
benchmarks into generic 12-definition Entitir ontology
worlds (793,490relational-vector tuples) with zero
offline LLM calls.
•Receiver-preserving VirtualSet algebra with na-
tive residual gating and lazy provenance streams.
We specify GCP self-type ( ~this ) typing rules and
dual LazySetValue /StreamSetValue execution
inside Entitir, propagating edge-specific bridging
sentences across gather ,scatter ,blend ,gate ,
union , and mmr soVirtualSet.rerank cures
Hop-2 cross-encoder inversion natively inside the
query runtime.
•Zero-query-LLM Light Mode across 3,000
Wikipedia and 2,255 MultiHop-RAG queries.
Executing theexact same VirtualSet expres-
sion with 109M bge-base-en-v1.5 + 568M
bge-reranker-v2-m3 andzero LLM calls, Light
Mode reaches86.48%macro Recall@5 (86.39% on the
disjoint 2,850 held-out split;83.49%without rerank
at 109M alone; +13.06 pp over Flat+Rerank )—
surpassing 7B NV-Embed-v2 (80.2%), LinearRAG
(79.6%), and 70B HippoRAG (73.6%), matching
70B+7B HippoRAG 2 (87.1%) within 0.6 pp at
zero LLM cost, and lifting same-reader QA by
+12.64 pp EM / +13.98 F1( p≤0.0001 ). On all 2,255
MultiHop-RAG news queries, ontology-free Entitir
Hybrid+Rerank+Div. leads explicit-clause recall
(80.71% Hits@4 , 66.34% AD@10 ), while unmodified
Light Mode transfers zero-shot at 78.45% Hits@4
and leads implicitInference(83.33%SF@4).
•Multi-round Heavy Mode, controlled same-LLM
&pgvector validation, and reproducible arti-
fact.Across 1,000 paired queries, Heavy Mode
reaches94.81%R@5 (74.36 F1, 62.71% EM)—
outperforming an untruncated same-LLM multi-
round Hybrid+Rerank agent on paired n=300
under both non-thinking (+8.94 pp R@5) and
thinking-enabled (+2.67 pp R@5, p=0.0012 ; +6.00 pp
AllGold@5 ,p=0.0008 ; +15.00 pp on MuSiQue, at
34.1K vs. 8.4K tok/q) controls—while a single global
router ( τ=0.75 , 40% budget, 14.8K tok/q) reaches
92.46%R@5. Normal Heavy Mode compiles 85.8%–
99.6% of expressions on attempt 1 ( <10 ms pre-
DB check); on schema-blind cold-start stress audits
vs. opaque errors ( n=150 ),ExpressionDiagnosis
lifts syntax repair to99.5%( p=0.0001 ) and gated
R@5 to61.7%( p=0.0001 );pgvector HNSW sus-
tains 209.8 ms nearest on a 100K-chunk synthetic
haystack.
The remainder of this paper covers related work (Sec-
tion 2), data model and VirtualSet runtime (Section 3),
Light/Heavy retrieval and routing (Section 4), evaluation
(Section 5), and conclusions (Section 6).
2 RELATEDWORK
2.1 Dense, Cross-Encoder Reranked, and Agentic Multi-
Hop RAG
Dense retrieval encodes passages and queries into shared
or late-interaction vector spaces such as DPR [2], Con-

IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING 3
triever [21], ColBERTv2 [22], BGE [8], BGE-M3 [9], and
7B decoder-backed embedders such as NV-Embed-v2 [16],
frequently paired with neural cross-encoder rerankers [18]
or LLM listwise rerankers such as RankGPT [23]. Query-
rewriting, metadata-filtering, and corrective pipelines—
including HyDE [3], CRAG [24], Multi-Meta-RAG [25],
and query decomposition with reranking ( QD+RR ) [26]—
transform the surface question or extract database fil-
ters prior to retrieval. On MultiHop-RAG [6], QD+RR
improves Hits@4 from 66.25% to 76.30% at an online
LLM latency of 18.9 s/query, while Multi-Meta-RAG
prompts an online LLM to extract publisher/date filters
followed by bge-reranker-large reranking, reaching
76.72% Hits@4 ( bge-large ) and 79.20% Hits@4 / 90.42%
Hits@10 ( voyage-02 ). Both published systems require on-
line LLM calls and still cannot predict unstated intermedi-
ate entities in hidden-bridge chains. Iterative and agentic
reasoning frameworks—from IRCoT [27], ReAct [28], and
Self-RAG [29] to reasoning-trained search agents such as
Search-o1 [30] and Search-R1 [31]—interleave multi-step
LLM generation with untyped keyword or vector search
calls. While effective under generous multi-round token bud-
gets, untyped text search lacks direct entity-incidence hops,
whereas zero-LLM bi-encoders and standard cross-encoders
fCE(q, c) fail on hidden-bridge benchmarks—HotpotQA [32],
2WikiMultiHopQA [5], and MuSiQue [4]—whenever Hop-
2/Hop-3 passages share zero surface entities withq.
2.2 Hierarchical Tree RAG, KG-QA, and OpenIE vs. Zero-
LLM Graph-RAG
Hierarchical RAG methods such as RAPTOR [33] recur-
sively cluster and LLM-summarize leaf chunks into tree
nodes pooled alongside leaves during retrieval, while Struc-
tRAG [34] routes queries across hybrid structured views.
Although effective for single-document abstraction, pure con-
tainment trees lack lateral edges across distinct documents;
moreover, as we prove in Section 3, linearly propagating
parent-document scores onto child chunks induces single-
document monopolization on multi-document queries.
In the knowledge-engineering literature, entity link-
ing [35], relational graph embeddings [36], and subgraph-
driven question answering over curated knowledge
graphs [7], [37], [38]—including recent LLM–KG reasoning
methods such as Think-on-Graph [39], G-Retriever [40],
SubgraphRAG [14], Graph-Constrained Reasoning [41], KEL-
GOP [42], and KGFR [43]—assume a pre-existing structured
knowledge graph. To synthesize graphs over raw text cor-
pora, first-generation OpenIE Graph-RAG systems prompt
an LLM across every passage during indexing: on the 11,656-
passage MuSiQue corpus alone, GraphRAG [10] consumes
151.6M LLM indexing tokens (277 min) and LightRAG [11]
consumes 86.8M tokens (235 min) [13]; HippoRAG [12] and
HippoRAG 2 [13] pair passage-node Personalized PageRank
(PPR) with a 7B embedder ( NV-Embed-v2 ) and 12.2M LLM
OpenIE indexing tokens (27,586 Llama-3.3-70B calls across
the 3-benchmark suite), reaching 87.1% macro-average Re-
call@5 across MuSiQue, 2WikiMultiHopQA, and HotpotQA;
HopRAG [15] similarly uses offline LLMs to synthesize
pseudo-query passage edges.
Very recently, cost-efficient Graph-RAG architec-
tures have sought to curb OpenIE indexing overhead:LazyGraphRAG [44] builds noun-phrase co-occurrence
graphs and defers LLM synthesis to query time;
KET-RAG [45] restricts triple extraction to PageRank
skeleton chunks; NodeRAG [46] constructs heterogeneous
graphs via LLM decomposition plus K-core augmen-
tation; LinearRAG [17] indexes a relation-free entity–
passage bipartite graph via lightweight NER without
indexing LLMs (using MPNet/dense encoders); and
SAG2 [47] scores BM25-expanded candidates online
with a dedicated decision model. Ontology-RAG shares
zero-LLM indexing while advancing the stack along
three axes: (i) a generic 12-definition executable ontol-
ogy inside Entitir unifying Folder /Document /Chunk
containment, lateral DocumentLink s, and sentence-
scoped PRIMARY /EXPLICIT SubjectMention incidences;
(ii)Light Mode, executingone fixed VirtualSet expression
with zero query LLM calls and lazy edge-sentence prove-
nance inside VirtualSet.rerank ; and (iii)Heavy Mode,
enabling agentic multi-round receiver-typed VirtualSet
traversal with compile-time GCP self-type diagnostics.
2.3 Hybrid Relational-Vector Query Processing and
Typed Ontology Algebras
Modern vector data management increasingly co-optimizes
nearest-neighbor search [48], [49], [50], [51] with rela-
tional predicates and full-text search, spanning AnalyticDB-
V [52], PASE [53], Milvus [54], Filtered-DiskANN [55],
VBASE [56], ACORN [57], and selectivity-adaptive relational-
vector planning [58]. Concurrently, ontology-based data
access (OBDA) [59], [60], [61], language-integrated query [62],
[63], constrained decoding [64], and Generic Constraints
Projection (GCP) with structural self-type future-this
(~this ) in Entitir’s Outline language [19], [20] provide
static receiver-preserving type guarantees over composed
entity-set queries. Ontology-RAG unifies these threads (Ta-
ble 1): building on Entitir’s GCP ~this type system [19]
andVirtualSet runtime [20],this papercontributes (i) the
zero-LLM 12-definition RAG ontology spine, (ii) analytical
monopolization, I/O-complexity, and hidden-bridge analy-
ses with residual-gated and lazy provenance operators, and
(iii) the generic Light/Heavy/Router architecture evaluated
across four benchmarks.
3 PROBLEMTAXONOMY, TREE-MONOPOLIZATION
ANALYSIS,ANDEXECUTABLEENTITIRONTOLOGY
3.1 Two Structural Regimes of Multi-Hop Retrieval
Let a document repository D={d 1, . . . , d M}be parti-
tioned into contiguous passages (chunks) C=S
d∈DC(d)
with parent mapping doc :C → D and empirical mean
document granularity ¯Ldoc≜|C|/|D| . Given a natural-
language query q, multi-hop retrieval seeks a top- Ksubset
S⊆ C (|S|=K ) covering the minimal gold evidence set
Gq={c∗
1, . . . , c∗
H} ⊆ C across H≥2 passages (typically
spanning distinct documents D∗
q={doc(c∗) :c∗∈G q}
with|D∗
q| ≥2 ). Multi-hop workloads exhibit two distinct
structural regimes:
Definition 1(Explicit Multi-Clause vs. Sequential Hid-
den-Bridge Regimes).A multi-hop query qwith gold evi-
denceG q={c∗
1, . . . , c∗
H}belongs to:

IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING 4
TABLE 1
Architectural comparison across multi-hop retrieval families. Ontology-RAG eliminatesO(|P|)offline OpenIE LLM indexing (0tokens vs.
12.2M–151.6M) and exposesLight Mode(one fixed VirtualSet expression, 0 query LLMs) andHeavy Mode(free multi-round traversal) over the
identical 12-definition world.
Architecture familyIndex
LLMQuery
LLM RerankerLateral
linksStatic type
inferenceHidden
bridgesDiversity
control
Flat Dense + Standard CE [8], [18]0 0(q, c)No No Blind No
Parent-Boosted Containment Tree0 0No No No No Monop.
Collapsed Tree Summary (RAPTOR [33])O(|P|)0No No No No None
Query Decomp. / Meta-Filter (QD+RR[26],
Multi-Meta-RAG [25])01+ (q i, c)No SQL filter Shallow Partial
OpenIE + PPR (HippoRAG / 2 [12], [13])O(|P|)1 (NER) No OpenIE No PPR Indirect
Cost-Reduced Graph-RAG (KET-RAG [45],
NodeRAG [46], LazyGraphRAG [44])Reduced / 0 1–many No Mixed No Graph Indirect
Relation-Free Graph-RAG (LinearRAG [17])0 0No Bipartite No 2-hop Indirect
IRCoT + KG [12], [27]O(|P|) 3–8No OpenIE No Multi No
Ontology-RAG Light Mode (GenericVirtualSet
Expression)0 0 ProvenancererankTyped GCP~this2–3 hopmmr+diversify
Ontology-RAG Heavy Mode (Generic Agentic
VirtualSetWalk)0≤5rds OptionalrerankTyped GCP~this(≤5diag) 2–4+ hopmmr/diversify
1) Explicit Multi-Clause Aggregation: qdecomposes
syntactically into sub-clauses {q(1), . . . , q(m)}such
that each target document d∗∈D∗
qhas lexical,
publisher/section, temporal, or semantic anchor
terms stated in q(exemplified by cross-article com-
parison, inference, and temporal tracking over multi-
chunk news articles with ¯Ldoc= 10.94 in MultiHop-
RAG [6]).
2) Sequential Hidden-Bridge Composition: Gqforms
an ordered chain (c∗
1→c∗
2→ ··· →c∗
H)in
which hop h≥2 depends on an intermediate
bridge entity eh−1 disclosed inside c∗
h−1 satisfying
eh−1 /∈Tokens(q) (exemplified by encyclopedic
passages with ¯Ldoc∈[1.00,1.18] in HotpotQA [32],
2WikiMultiHopQA [5], and MuSiQue [4]).
Definition 1 exposes why single-mechanism retriev-
ers break across workloads: upfront query decomposition
(QD+RR ) handles explicit multi-clause queries when an online
LLM is available, yet cannot guess unstated bridge entities
eh−1/∈Tokens(q) in sequential chains; conversely, flat vector
search lacks both cross-document entity bridges and per-
document diversity control. A genuinely generic ontology
retriever must handlebothregimes through a single schema
and a single declarative query expression without corpus-
specific switches.
3.2 Why Linear Parent-Boosted Hierarchies Fail: Tree
Monopolization
Unlike collapsed-tree abstraction methods such as RAP-
TOR [33] (which require O(|P|) offline LLM summarization
calls), a common zero-LLM baseline organizes chunks into
a strict containment tree ( Folder→Document→Chunk )
without lateral cross-document edges, scoring each chunk
c∈ C(d)via convex parent propagation:
˜sα(q, c) = (1−α)s chunk(q, c)+α s doc(q,doc(c)), α∈(0,1).
(1)
Proposition 1(Analytical Tree-Monopolization Condition).
Consider a query qrequiring gold chunks c∗
1∈ C(d 1)and
c∗
2∈ C(d 2)from distinct documents d1̸=d 2, where
|C(d 1)| ≥K with K-th highest local score schunk(q, c 1,(K))ind1. Let ∆intra(d1, c∗
2)≜s chunk(q, c∗
2)−s chunk(q, c 1,(K)).
Under Eq.(1):
sdoc(q, d 1)−s doc(q, d 2)>1−α
α∆intra(d1, c∗
2)
=⇒c∗
2/∈TopK ˜sα(q,·).(2)
Even when flat retrieval ( α= 0 ) ranks c∗
2above d1’s non-
gold chunks ( ∆intra>0), parent boosting evicts c∗
2whenever
sdoc(q, d 1)−s doc(q, d 2)>1−α
α∆intra.
Proof. For all 1≤j≤K ,schunk(q, c 1,(j))≥s chunk(q, c 1,(K)),
so Eq. (1)gives ˜sα(q, c 1,(j))−˜s α(q, c∗
2)≥α(s doc(q, d 1)−
sdoc(q, d 2))−(1−α)∆ intra(d1, c∗
2)>0 under Eq. (2); thus
Ksibling chunks ofd 1outscorec∗
2.
Proposition 1 motivates two core architectural decisions
in our ontology and operator algebra: (i) replacing uncon-
strained parent-score addition withtyped lateral and bipar-
tite incidence edges( SubjectMention andDocumentLink )
gated by uncovered query residuals, and (ii) embedding
native submodular query-coverage and per-document di-
versity operators ( mmr and diversify ) directly inside
VirtualSet.
3.3 The Zero-LLM 12-Definition Entitir Ontology Spine
We represent a compiled corpus inside Entitir as an ex-
ecutable OntologyWorldO=⟨C, F, E, K, λ⟩ , where C
denotes entity and enumeration types, Ftyped scalar
andVector attributes (with declarative ~embed source
bindings), Enavigable forward ( edge ) and reverse ( <edge )
foreign-key relations, Kidentity keys, and λphysical
mapping onto an EntitirRepository . A key structural
observation drives our schema design:document-level links
alone leave most hidden-bridge chains disconnected. On the
11,656-passage MuSiQue corpus, raw exact title-mention
links connect all gold passages in only15.0%of queries
(85.0% disconnected), and adding all six document-level
DocumentLink channels raises complete-chain connectivity
only to18.5%, because bridge entities occur inside prose
sentences rather than target document titles and coarse
document links cannot localizewhichsentence introduces the
bridge.
To resolve this bottleneck withzero offline LLM calls,
our generic 12-definition ontology spine (Table 2) pairs hier-
archical/lateral document classes ( Folder ,FolderLink ,

IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING 5
Document ,DocumentLink ,Chunk ) with sub-chunk
Subject entities and sentence-scoped SubjectMention
incidences (plus five typed enumerations, maintaining ≤10
declared attributes per entity class).
3.3.1 Zero-LLM Deterministic World Compilation
Given raw documents or passages, our deterministic world
builder populates all seven entity tables, full-text indexes,
composite B-tree foreign-key indexes, and 768d BAAI/
bge-base-en-v1.5 (109M) [8] vector columns withzero
LLM callsand zero query leakage:
1)Folder hierarchy and extractive
Document.summary :On directory- or publisher-
structured corpora (e.g., MultiHop-RAG’s 65
publisher/category folders), Folder mirrors native
categories and Document.summary concatenates
[Title | folder_path | updated_date |
author | tags] with the lead 360 characters; on
flat passage collections without directory metadata
(MuSiQue, 2WikiMultiHopQA, HotpotQA), pas-
sages mount under a single ROOT folder ( /wiki )
while Chunk.section_path stores passage-title
metadata.
2) Header-contextualized Chunk.embed_text :Multi-
chunk articles prepend [Title | Folder |
Date] and a 160-character tail of prev_chunk
toChunk.embed_text (single-passage encyclo-
pedic items format "Title: body" ), while
Chunk.content preserves verbatim text for exact
span extraction.
3) Deterministic Subject & sentence-scoped
SubjectMention incidences:A rule-based ex-
tractor harvests document titles, parenthetical disam-
biguators, section headings, inline Phrase (ACR)
acronym definitions, quoted identifiers, capitalized
multi-token spans, and a static 60-entry nationali-
ty/demonym lexicon (e.g., "polish"7→"Poland" ,
"soviet"7→"Soviet Union" , shared between
our Python builder and Java ingestion extractor).
Mentions in a passage’s title, heading, or defining
lead clause receive MentionRole::PRIMARY
(salience= 2.0 ), whereas prose occurrences
atsentence_idx receive EXPLICIT (1.0–1.5)
orCOREF (0.8) (salience<1.9 ). This induces
a directed 2-hop bipartite bridge Chunk src→
SubjectMention(salience<1.9)→Subject
→SubjectMention(PRIMARY)→Chunk defthat
raises complete gold-chain connectivity from15.0%
(raw titles) /18.5%( DocumentLink only) to88.1%
on MuSiQue,44.0% →69.1%on 2WikiMultiHopQA,
and60.2%→88.9%on HotpotQA.
4) IDF-calibrated DocumentLink channels:
Document-level edges (da→d b)combine
title/entity anchoring weighted by inverse document
frequency (filtering corpus-wide hub subjects
exceeding a document-frequency ceiling)
wref(da, db) = min
0.95,1
log2(df + 2.2)
(3)
with intra-folder entity overlap ( SHARED_
ENTITY ), cross-publisher topic overlap ( SAME_TOPIC_CROSS_FOLDER ), author continuity
(SAME_AUTHOR_TOPIC ), chronological succession
(TEMPORAL_SEQUENCE ), and reciprocal summary
neighbors (SEMANTIC_COMPANION).
3.4 Entitir Outline Self-Type VirtualSet Algebra and
Lazy Stream Execution
In Entitir’s Outline query language—type-checked via
Generic Constraints Projection (GCP) with structural self-
type future-this (~this ) [19], [20], [63]—every entity
collection C⟨A⟩ (folders ,documents ,documentLinks ,
chunks ,subjects ,subjectMentions ) is a subtype of
VirtualSet<A> whose ranking, residual, fusion, and di-
versity operators return the polymorphic receiver self-type
~this (C⟨A⟩ ). LetFO(A) andEO(A) denote the declared
attributes and foreign-key edges of entity Ain Table 2.
Composed lexical, vector, residual, and graph expressions
satisfy four core typing judgments:
(T-FTS):Γ⊢Oe:C⟨A⟩Γ, x:A⊢π(x) :TextProjΓ⊢q:Str
Γ⊢Oe.fts(x→π(x))(q) :C⟨A⟩,
(T-RES):Γ⊢Oe, s:C⟨A⟩v∈ Fvec
O(A) Γ⊢q:Str
Γ⊢Oe.nearest_residual(x→x.v)(q)(s) :C⟨A⟩,
(T-NAV):Γ⊢Oe:C⟨A⟩(Ar− →B)∈ E O(A)
Γ⊢Oe.r() :C′⟨B⟩,
(T-SCAT):Γ⊢Ot:C⟨B⟩Γ⊢ Om:C′⟨M⟩Γ, y:M⊢fk(y) :IntΓ⊢µ:Num
Γ⊢Ot.scatter(m)(y→fk(y))(µ) :C⟨B⟩.
Remark 1(Concrete Receiver Retention ( ~this ), Zero-An-
notation Lambda Projection, and Lazy Streams).Two static
GCP mechanisms safeguard multi-hop retrieval accuracy
before any SQL scan runs: (i)concrete receiver retention
(~this ): (T-FTS), (T-RES), (T-SCAT), filter ,blend ,gate ,
mmr,rerank , and diversify return the concrete subtype
C⟨A⟩ rather than erasing to VirtualSet<A> , keeping
downstream edges EO(A) (e.g., subject_mentions() ,
outgoing_doc_links() ) visible to (T-NAV); and (ii)zero-
annotation lambda projection: ExpressionEffectAnalyzer
projects unannotated binders ( x→x.v ,y→fk(y) )
against Aprior to execution, intercepting invalid fields
(e.g., x.text forx.content , which dynamically eval-
uates to empty strings and silently returns []) with
receiver ExpressionDiagnosis (members ,signature ,
collections ). At runtime (Fig. 1), Entitir evaluates type-
clean pipelines across pluggable EntitirRepository
backends ( SQLiteRepository with FTS5/B-tree FK in-
dexes and PostgreSQLRepository with pgvector <=>
pushdown):
1)LazySetValue SQL pushdown and batched FK
hydration:Filters, reverse edges, and FK lookups
compile into parameterized SQL ( GCPToSQL );
reverse-edge fan-outs and gather /scatter batch
FK lookups into chunked id IN (...) queries
(≤400 IDs/batch via warmSingleFkCache ), elimi-
natingN+ 1round-trips.
2)StreamSetValue lazy ID-stub scoring
and provenance propagation:Intermediate
sets propagate as lightweight (entityId,
intrinsicScore, provenanceClue) streams
(createLazyScoredIds ), deferring row hydration
until top- Ktruncation while carrying edge-level
textual provenance intoVirtualSet.rerank.
Proposition 2(Batched FK Hydration and Lazy Stream I/O
Complexity).Let a bipartite VirtualSet traversal expand

IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING 6
TABLE 2
The generic 12-definition Ontology-RAG spine (spine_v3_subject_definitions.json) compiled into an EntitirOntologyWorld. Every
entity class satisfies the≤10declared-field bound (scalar/vector attributes plus forward foreign keys; reverse edges<edgeare virtual SQL joins).
Concept / Enum Fields Declared scalar & vector attributes (F) Declared forward & reverse edges (E)
Folder7/10folder_key,name,folder_path,kind,summary,folder_
vectorparent;<children,<documents,<outgoing_folder_links,
<incoming_folder_links
FolderLink5/10link_kind,weight,shared_tags source_folder,target_folder
Document10/10doc_key,title,file_path,summary,summary_vector,
author,updated_date,updated_at,tagsfolder;<chunks,<outgoing_doc_links,<incoming_doc_
links
DocumentLink6/10link_kind,weight,shared_tags,temporal_gap_days source_doc,target_doc
Chunk10/10chunk_key,content,embed_text,chunk_vector,chunk_
index,start_char,end_char,section_pathdocument,prev_chunk;<next_chunks,<subject_mentions
Subject6/10subject_key,canonical_name,aliases,kind,summary,
subject_vector<mentions
SubjectMention5/10role,sentence_idx,salience subject,chunk
Enumerations (5):FolderKind:ROOT,CATEGORY,SOURCE,TOPIC_HUB;FolderLinkKind:SHARED_ENTITY_HUB,CROSS_DOMAIN_TOPIC,CROSS_REFERENCE,
TEMPORAL_CORRELATED;DocLinkKind:EXPLICIT_REFERENCE,SHARED_ENTITY,SAME_TOPIC_CROSS_FOLDER,SAME_AUTHOR_TOPIC,TEMPORAL_
SEQUENCE,SEMANTIC_COMPANION;SubjectKind:CONCEPT,PERSON,ORGANIZATION,LOCATION,PRODUCT_OR_SYSTEM,POLICY_OR_CLAUSE,EVENT;
MentionRole:PRIMARY(salience= 2.0),EXPLICIT(1.0≤salience≤1.5),COREF(salience= 0.8).
Raw Repository
News / Wiki / Docs
(0 LLM Indexing)12-Definition EntitirOntologyWorld
Folder↔Document↔Chunk
Subject←SubjectMention+ VectorsGCPOutline+~thisRuntime
LazySetValue&StreamSetValue
SQL Pushdown + Batched FK Hydration
Generic Light Mode (0 Query LLM)
One FixedOutline VirtualSetExpression
gather/scatter+ Residuals + ProvenancererankGeneric Heavy Mode (≤5Rounds)
Free AgenticVirtualSetTraversal
GCP Member-Guided Type Repair + Grounded QA
Zero-Oracle Confidence Router (mode="auto") & Dual RRF Fusion (mode="dual")
Pure-Entitir Execution Across Explicit Multi-Clause and Sequential Hidden-Bridge WorkloadsDeterministic
Builder + BGE
Fig. 1. Overview of Ontology-RAG built purely on Entitir’s executable OntologyWorld andOutline VirtualSet runtime. BothLight Mode
(one fixed VirtualSet expression across all corpora, 0 LLM calls) andHeavy Mode(free multi-round agentic VirtualSet synthesis with GCP
self-type diagnostics) execute directly over the identical 12-definition ontology.
from seed set S⊆ C across Lforeign-key join stages with
distinct-key cardinalities {Nℓ}L
ℓ=1(N1=|S| ,N2≤ |S| ¯dfor mean
outgoing incidence degree ¯d), accumulate |Scand|scored stubs of
dimension d, and materialize top- Mpassages ( M≪ |S cand|)
viammr under FK batch size Bfk(400 in Entitir). Then:
(i) SQL round-trips:batched FK cache warming issues at mostPL
ℓ=1⌈Nℓ/Bfk⌉parameterized IN (...) queries, reducing
naive O(P
ℓNℓ)N+1 round-trips by up to Bfk×;(ii) row
hydrations:lazy StreamSetValue ID-stub propagation across
gather /scatter /blend /gate /union performs O(M) full-
row text reads instead of O(|S cand|); and(iii) diversity selection:
incremental-cache mmr runs in O(M· |S cand| ·d) time and
O(|S cand|)memory rather thanO(|S cand|2d).
Proof. At stage ℓ, partitioning at most Nℓdeduplicated
keys into slices of width ≤B fkrequires ⌈Nℓ/Bfk⌉
SQL queries. Algebraic combinators operate purely on
(id, score, clue) stubs inside StreamSetValue , de-
ferring Chunk.content fetches until terminal top- M
truncation ( ≤M hydrations). Greedy mmr caches each
candidate’s running maximum cosine similarity mi=
max c′∈Rcos(e i, ec′)and updates it in O(|S cand|d)per pick,
totalingO(M|S cand|d).
4 GENERICLIGHTMODE, HEAVYMODE,ANDCON-
FIDENCEROUTING ONENTITIR
Ontology-RAG exposesonly two generic retrieval modes—
Light ModeandHeavy Mode—both implemented purely
in Entitir’s Outline +VirtualSet runtime over the 12-
definition OntologyWorld of Section 3, with zero dataset-specific code paths, zero per-benchmark weight tuning, and
zero Python/NumPy side-scorers.
4.1 Generic Light Mode: One Declarative VirtualSet
Expression Across All Worlds
Light Mode ( mode="light" ) invokeszeroLLMs at in-
dexing time andzeroLLMs at query time. Every world
executes theexact samedeclarative Outline VirtualSet
expression (Listing 1), parameterized solely by the query
string qand output budget K. Each algebraic stage inside
Listing 1 addresses a specific failure mode of multi-hop
retrieval:
4.1.1 Hybrid Hop-1 Seeding and Pass-1 rerank Verifica-
tion
Light Mode initializes three complementary retrieval
streams over OntologyWorld : dense cosine similarity
s_vec (VectorRank ,max(0,cos(q,v c))), disjunctive IDF-
weighted Okapi BM25 [65] s_lex (FtsRank ,k1=
1.5, b= 0.75 over [section_path, content] ), and
query-matched SubjectMention incidence q_chunk ,
weighted by a four-tier mention-frequency specificity
factor spec(m)∈ {1.05,0.88,0.72,0.52} computed na-
tively from m.subject().mentions().count() . Score-
preserving linear combination blend (s(x) =s self(x) +
w sother(x)) merges these streams into hop1_raw , and Pass-
1rerank verifies the top-14 union with s_vec.take(8)
so the four multi-hop expansion anchors ( seeds4 =
hop1_ce.take(4) ) are clean Hop-1 evidence passages
rather than surface-lexical false positives. All fixed operator

IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING 7
Listing 1. The single generic Outline VirtualSet expression executed by Light Mode across every Entitir OntologyWorld (abridged; complete
verbatim expression in Appendix A (Supplemental Material); zero dataset-specific branches, zero LLM calls).
letql = q.to_lower();letzc = chunks.take(0);
lets_vec = chunks.nearest(c -> c.chunk_vector)(q);
lets_lex = chunks.fts(c -> [c.section_path, c.content])(q);
// 1. Hop-1 hybrid blend + Pass-1 cross-encoder seed verification
letq_subjs = subjects.fts(s -> [s.canonical_name, s.aliases])(q).take(150)
.filter(s -> s.mentions().count() <= 160 && ql.contains(s.canonical_name.to_lower())).take(12);
letq_chunk = chunks.scatter(subjectMentions.gather(q_subjs)(m -> m.subject_id)(0.0)
.reweight(m ->if(m.salience >= 1.9) { 0.90 *spec(m) }else{ ... }))(m -> m.chunk_id)(0.0);
lethop1_raw = zc.blend(s_vec)(0.75).blend(s_lex)(0.25).blend(q_chunk)(0.32);
lethop1_ce = hop1_raw.take(10).union(s_vec.take(8)).take(14).rerank(c -> [c.section_path, c.content])(q)(0.55)(0.65);
lethop1 = hop1_ce.union(hop1_raw.take(24));letseeds4 = hop1_ce.take(4);
// 2. Hop-2 & Hop-3 bipartite SubjectMention gather/reweight/scatter + residual gating
letsubjs1 = subjects.scatter(subjectMentions.gather(seeds4)(m -> m.chunk_id)(1.0)
.reweight(m -> ...))(m -> m.subject_id)(1.0).take(48);
lethop2_sat = chunks.scatter(subjectMentions.gather(subjs1)(m -> m.subject_id)(0.0)
.reweight(m ->if(m.salience >= 1.9) { 0.78 }else{ ... }))(m -> m.chunk_id)(0.0);
letsig2 = zc.blend(hop2_sat.nearest_residual(c -> c.chunk_vector)(q)(seeds4.take(3)))(0.85)
.blend(hop2_sat.fts_residual(c -> [c.section_path, c.content])(q)(seeds4.take(2)))(0.95);
lethop2 = hop2_sat.gate(sig2)(0.20);// iterated once from hop2.except(seeds4.take(2)).take(2) -> hop3
// 3. Lateral DocumentLink hop + MMR + Pass-2 provenance-conditioned rerank + diversify
letlat = seeds4.document().outgoing_doc_links().filter(l -> l.weight >= 0.5).target_doc().chunks()
.fts_residual(c -> [c.section_path, c.content])(q)(seeds4.take(2))
.nearest_residual(c -> c.chunk_vector)(q)(seeds4.take(3)).take(6);
letcand = hop1.blend(hop2)(1.0).blend(hop3)(0.50).blend(lat)(0.18).take(32)
.mmr(c -> c.chunk_vector)(c -> [c.section_path, c.content])(c -> c.document_id)(q).take(14);
cand.rerank(c -> [c.section_path, c.content])(q)(0.50)(1.00).diversify(c -> c.document_id)(0.12).take(K)
weights and pool caps in Listing 1 were set once on a 150-
query calibration slice ( 3×50 leading Wikipedia queries) and
frozen across the remaining 2,850 held-out Wikipedia queries
and all 2,255 MultiHop-RAG news queries (Section 5).
4.1.2 Bipartite gather /reweight /scatter and Residual
Gating
To traverse Chunk→SubjectMention→Subject→
SubjectMention→Chunk without N+ 1 queries or hub
explosion, Entitir decomposes each relational hop into three
composableVirtualSetoperators (SetOpSupport):
•edgeSet.gather(srcSet)(fkFn)(µ) : resolves
all incidence rows referencing srcSet in a single
batched SQL fk IN (...) query, assigning each
edge row source mass s0(xi)/(1 +µi) when µ >0
(rank-decayed max-pooling for selective bridge ex-
traction) ors 0(xi)whenµ≤0.
•reweight(m -> w(m)) : multiplies each incidence
edge’s score by a typed Outline lambda w(m) that
down-weights subjects already stated in q(0.15× )
while promoting unstated intermediate bridge sub-
jects ( 1.0× –1.15× ) whose target mention is canonical
(m.salience≥1.9).
•targetSet.scatter(edgeSet)(fkFn)(µ) : ag-
gregates weighted edge mass onto target entities
via max-pooling ( µ >0 ) or saturating multi-path
accumulation (µ≤0):
sscatter (t) =(
max e→ts(e), µ >0,
1−exp −P
e→ts(e), µ≤0,(4)
emitting a lazy ID-stub StreamSetValue without
hydrating non-top target rows.
Because high-degree hub subjects still connect Hop-1
seeds to hundreds of topically related but question-irrelevant
target chunks ( hop2_sat ), Light Mode gates hop2_satagainst theuncoveredportion of qusing two native residual
operators over seed setS 0:
Qrem(q, S 0)≜Tokens(q)\
Wstop∪[
ca∈S0Tokens(π(c a))
,
ri(q, ci)≜normalize
ˆq−α ⊥max(0,⟨ ˆq,ˆvci⟩)ˆvci
,(5)
where fts_residual (FtsRank.residualQuery )
scores BM25 strictly on uncovered predi-
cate tokens Qrem(q, S 0), nearest_residual
(VectorRank.residualQueries ,α⊥= 0.55 ) ranks each
candidate by max ci∈S0cos(v c,ri(q, ci)), and multiplicative
gatecomputes:
sgate(c) =s sat(c) 0.20 + 0.85s orth(c) + 0.95s rbm(c).(6)
Iterating this gated bipartite step once
from top Hop-2 discoveries ( h2_win =
hop2.except(seeds4.take(2)).take(2) ) reaches
3- and 4-hop evidence ( hop3 ), complemented by lateral
DocumentLinkresidual expansion (lat).
4.2 Provenance-Carrying VirtualSet.rerank ,mmr,
anddiversify
After merging multi-hop candidates ( merged.take(32) ),
VirtualSet.mmr [66] greedily selects M= 14 diverse can-
didates by trading intrinsic ontology score sonto(c)against
uncovered query-term IDF gain, vector redundancy, and
per-document group count (SetOpSupport.mmr):
Ummr(c|S) =s onto(c) + 0.24P
t∈(Tok(c)∩Q 0)\Tok(S) idf(t)
P
t∈Q 0idf(t)
−0.22 max
0,max
c′∈S⟨ˆvc,ˆvc′⟩ −0.55
−0.14{c′∈S: doc(c′) = doc(c)}.(7)
Applying a standard cross-encoder fCE(q, c) =
σ(zCE(q, c)) directly to this multi-hop pool exposes a funda-
mental failure mode on sequential hidden-bridge queries:
Lemma 1(Cross-Encoder Hidden-Bridge Inversion Thresh-
old).Let qbe a hidden-bridge query whose Hop-2 gold passage c∗
2

IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING 8
links to Hop-1 gold passage c∗
1solely via an unstated bridge subject
u∗∈ U(c∗
1)∩U PRIMARY (c∗
2)withEntities(q)∩Entities(c∗
2) =
∅, while a non-gold Hop-1 distractor cdist/∈Gqshares surface
entity e0∈Entities(q)∩Entities(c dist). For any entity-
masked query x\ent, write zbase(x, c)≜z CE(x\ent, c)and
∆ent(x, c)≜z CE(x, c)−z CE(x\ent, c). If∆ent(q, c∗
2)≤
0and∆ent(q, c dist)> z base(q, c∗
2)−z base(q, c dist), then
fCE(q, c dist)> f CE(q, c∗
2), inverting c∗
2below cdist. Con-
versely, any augmented query qprov satisfying ∆ent(qprov, c∗
2)−
∆ent(qprov, cdist)> z base(qprov, cdist)−z base(qprov, c∗
2)re-
storesf CE(qprov, c∗
2)> f CE(qprov, cdist).
Proof. By definition, zCE(x, c) =z base(x, c) + ∆ ent(x, c) .
Under ∆ent(q, c∗
2)≤0 and the stated bound on ∆ent(q, c dist),
zCE(q, c dist)−z CE(q, c∗
2)≥∆ ent(q, c dist)−(z base(q, c∗
2)−
zbase(q, c dist))>0 . Since σ(z) = (1 +e−z)−1is strictly in-
creasing, fCE(q, c dist)> f CE(q, c∗
2); reversing the inequality
underq prov yieldsf CE(qprov, c∗
2)> f CE(qprov, cdist).
Lemma 1 motivates conditioning Pass-2 cross-attention
on the exact bridging sentence s∗(c∗
1, u∗)sou∗∈
Entities(q prov)∩Entities(c∗
2), an empirical prediction we test
directly by toggling wce=−1.00→+1.00 in Section 5. Enti-
tir implements this natively inside StreamSetValue : when-
ever gather andscatter traverse a SubjectMention
edge out of source passage catoward subject u,
SetOpSupport.refineEdgeSpecificProvenance
extracts the sentence in ca.content mention-
ing u.canonical_name and attaches π(ct) =
"Title(c a): <bridge sentence>" to target ct
in StreamSetValue.provenanceClues() (propa-
gated across blend ,gate ,union , and mmr). When
Pass-2 cand.rerank(tf)(q)(w onto)(w ce) executes
(wonto = 0.50, w ce= 1.00 ), Entitir’s TextReranker
(BAAI/bge-reranker-v2-m3 ) scores both (q, ct)
and—whenever π(ct)is non-self— qprov(ct) =q⊕
" [Bridge context -- "⊕π(c t)⊕"]":
srerank (q, ct) =w ontosonto(ct)
max jsonto(cj)+|w ce|gCE(q, ct),
gCE(q, ct) =(
max 
fCE(q, ct),0.95f CE(qprov, ct)
, w ce≥0,
fCE(q, ct), w ce<0,
(8)
followed by per-document .diversify(c ->
c.document_id)(0.12) to guarantee multi-document
coverage in the final top- Klist. Notice that passing
wce=−1.00 inside the identical Outline expression
disables provenance conditioning while keeping every
candidate, weight, and model fixed—providing an exact,
single-parameter ablation of Lemma 1 inside Entitir
(Section 5).
4.3 Generic Heavy Mode: Free Multi-Round
VirtualSetTraversal
When deeper reasoning or 4-hop entity resolution warrants
an online LLM budget, Heavy Mode ( mode="heavy" ,
Algorithm 1) executespure free agentic traver-
sal( skipped_light_mode = true ) over the exact
same OntologyWorld . Rather than pre-executing Light
Mode or relying on dataset-specific prompt templates,
OntologyRagRetriever.retrieveHeavy supplies the
planner LLM ( deepseek-v4.1-flash-1017 , temperature
0.0) with only: (i) the live world’s auto-introspected schemaAlgorithm 1Generic Heavy Mode: Free Agentic
VirtualSetTraversal
Require: Query q, Entitir OntologyWorldO , outer cap Rmax=5, static GCP
capK gcp=5, top-K
1:Σ←INTROSPECTSCHEMA(O);e ref←BUILDPURELIGHTEXPR(q, K)
2:Initialize observation logH ← ∅, discovered chunksB ←[],ˆa←""
3:forr= 1. . . R max do
4:(E r, Pr,ˆar,done)←PLANNERLLM(q,Σ, e ref,H)
5: ifPr̸=∅ thenP∗←Pr;if ˆar̸="" thenˆa←ˆa r;if Er=∅ then
break
6:for alle∈E rdo
7:fork= 1. . . K gcpdo▷Pre-DB static GCP~thischeck (<10ms, 0
SQL)
8:diag←O.STATICGCPDIAGNOSE(e) ;if diag.typeClean then
break
9:e←REPAIRLLM(q, e,diag.members,diag.collections)
10:end for
11: ifdiag.typeClean thenappend O.EVALCLEAN(e) toBand summary
toH
12:end for
13:ifdone∧ B ̸=∅then break
14:end for
15: ifnot stopped cleanly ∧ B ̸=∅ then(P∗,ˆa)←SYNTHESIZEFINAL(q,Σ,H)
16:returnASSEMBLETOPK(B, P∗, K)and grounded short answerˆa
summary ( FO,EO), and (ii) Listing 1’s generic Light expres-
sion as a syntacticVirtualSetreference.
Across outer rounds r= 1. . . R max, the plan-
ner freely composes VirtualSet expressions—jumping
viasubjects.fts(...) orsubject_mentions() to
salience >= 1.9 passages, filtering documents by pub-
lisher/date, or invoking nearest_residual /rerank . Be-
fore any SQL or vector scan runs, an inner static GCP
loop ( k≤K gcp=5,<10 ms/check, zero DB I/O) val-
idates concrete ~this receivers and lambda projections,
feeding ExpressionDiagnosis (members ,signature ,
collections ) back to repair malformed chains without
wasting outer rounds or returning silent[]results.
4.4 Zero-Oracle Confidence Routing ( auto ) and Dual
RRF (dual)
Because Light Mode and Heavy Mode operate over the iden-
ticalOntologyWorld and return uniform chunk payloads,
OntologyRagRetriever natively supports cost-adaptive
serving:
•Zero-Oracle Confidence Router ( mode="auto" ):
Executes Light Mode first (0LLM calls) and computes
a deterministic confidence score cconf(q, S 5)∈[0,1]
over non-stopword query tokens Q0from top-2 /
top-5 lexical coverage ( cov2,cov 5), unique-document
diversity d5= min(1,|{doc(c) :c∈S 5}|/2) , and a
compositional length factor h(|Q 0|) = max(0.65,1−
0.03 max(0,|Q 0| −8)):
cconf(q, S 5) = min 1,(0.45 cov 2+ 0.35 cov 5
+ 0.20d 5)h(|Q 0|).(9)
Under a single corpus-agnostic threshold τ, queries
withcconf(q, S 5)≥τ return immediately at zero LLM
cost while uncertain queries ( cconf< τ) escalate to
Heavy Mode.
•Dual-Mode Reciprocal Rank Fusion
(mode="dual" ):Combines Light rankings Llight
and Heavy rankingsL heavy via weighted RRF [67]:
Sdual(c) =1
k0+ rank light(c)+wheavy
k0+ rank heavy(c),
(10)

IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING 9
with k0= 60 andwheavy = 1.35 . Section 5 traces the
exact per-query cost–accuracy Pareto frontier across
all1,000paired Light/Heavy queries.
5 EXPERIMENTALEVALUATIONACROSSFOUR
MULTI-HOPBENCHMARKS
We evaluate Ontology-RAG acrossfour canonical multi-hop
RAG benchmarks—MuSiQue,2WikiMultiHopQA,Hot-
potQA, andMultiHop-RAG—executing100% inside Enti-
tir’sOntologyWorld andOutline VirtualSet runtime,
with zero dataset-specific query branches and zero external
scoring code. All worlds share the identical 12-definition
schema ( spine_v3_subject_definitions.json ), lo-
cal loopback BAAI/bge-base-en-v1.5 (109M, 768d)
embeddings, local BAAI/bge-reranker-v2-m3 (568M,
ONNX int8) cross-encoding inside VirtualSet.rerank ,
anddeepseek-v4.1-flash-1017 at temperature 0.0for
Heavy Mode traversal and controlled single-turn Reader QA.
Our evaluation addresses four research questions:
•RQ1 (Generic Light Mode vs. 7B dense, LinearRAG ,
and 70B OpenIE):With one fixed expression (List-
ing 1) and zero LLMs across 3,000 Wikipedia (2,850
held-out) and N=2,255 MultiHop-RAG queries, how
does Light Mode compare to Flat+Rerank , 7B en-
coders, LinearRAG [17], and 70B HippoRAG 2 [13]?
•RQ2 (8-stage ablation & Proposition 1 / Lemma 1):
What does each VirtualSet stage add across 3,000
queries, does parent-boosting cause tree monopoliza-
tion across 2,255 news queries, and what is the causal
provenance gain (w ce=−1→+1)?
•RQ3 (Heavy Mode vs. controlled same-LLM search
& hop scaling):How much does receiver-typed
OntologyWorld traversal gain over ontology-free
same-LLM multi-round Hybrid+Rerank , and how
does it scale to 3–4 hops?
•RQ4 (Latencies, GCP typing, 100K pgvector , &
global- τrouting):What are physical operator laten-
cies, GCP cold-start repair rates, 100K-chunk HNSW
pushdown latency, and global- τcost–accuracy fron-
tiers?
5.1 Benchmarks and Four Zero-LLM Entitir
OntologyWorldInstances (793,490 Tuples)
Table 3 summarizes the four zero-LLM 12-definition Entitir
worlds (793,490total relational-vector tuples):
1) Official HippoRAG / HippoRAG 2 Wikipedia
Suite ( 3×1,000 = 3,000 Light queries; 1,000
Heavy queries) [12], [13]:Uses the official cor-
pora, 1,000-query splits, get_gold_docs mapping,
Recall@2/5/10 , complete-chain AllGold@5 , and
normalized SQuAD EM/F1acrossMuSiQue( 1,000
queries: 518 2-hop, 316 3-hop, 166 4-hop; 11,656
passages / 9,838 docs) [4],2WikiMultiHopQA
(1,000 queries; 6,119 passages) [5], andHot-
potQA( 1,000 queries; 9,811 passages) [32]. Heavy
Mode evaluates the deterministic leading 1,000
queries ( 334+333+333 ). Separating dense encod-
ing from deterministic graph construction: 109MTABLE 3
Zero-LLM 12-definition Entitir OntologyWorld instances (793,490total
tuples; identical schema and unmodified Light expression across all
worlds).
DimensionMultiHop MuSiQue 2Wiki HotpotQA
Light / Heavy queries2,255/300 1,000/334 1,000/333 1,000/333
Avg chunks/doc ( ¯Ldoc)10.941.18 1.00 1.00
Indexing LLM calls0 0 0 0
Doc/Chunk609 / 6.7K 9.8K / 11.7K 6.1K / 6.1K 9.8K / 9.8K
Subject/Mention23.3K / 98.8K 51.6K / 102.8K 30.7K / 50.9K 53.8K / 96.5K
DocumentLink14,067 75,739 43,530 90,965
Gold chain conn. Pub.+Date15.0→88.1% 44.0→69.1% 60.2→88.9%
12-class world tuples143,471 251,794 137,384 260,841
bge-base-en-v1.5 embeds passages at4.8 pas-
sages/sover unbatched loopback HTTP on 8-
vCPU CPU ( ∼21–41 min CPU, or <15 s
batched on one GPU), after which zero-LLM
Subject /SubjectMention compilation finishes
in10–49 s(0 LLM tokensvs. 12.2M–151.6M in
OpenIE Graph-RAG) and lifts complete gold-chain
connectivity from15.0% →88.1%(MuSiQue),44.0%
→69.1%(2Wiki), and60.2%→88.9%(HotpotQA).
2) Full MultiHop-RAG Cross-Domain News Bench-
mark ( N= 2,255 answerable Light queries;
n= 300 Heavy queries) [6]:Spans 609 news
articles (6,660 sentence-aligned ∼100-word chunks
across 65 folders, ¯Ldoc=10.94 ) evaluated across
allN=2,255 answerable multi-hop queries (856
Comparison, 816Inference, 583Temporal) under
both chunk-overlap Hits@4/10 (45-char gold-fact
overlap; published reference rows retrieve 256-
token LlamaIndex chunks) and verbatim exact-
substring StrictFact@4/10 + complete-article
AllDocs@10 , plus Heavy Mode on a stratified
n=300slice (seed=42).
5.2 RQ1 & RQ3: Master Comparison on the 3,000-Query
Multi-Hop Suite
Table 4 establishes two primary findings (because published
rows use Llama-3.3-70B or GPT-4o-mini readers without
a 568M cross-encoder whereas our controlled block uses
deepseek-v4.1-flash-1017 , cross-system comparisons
rest on reader-independent R@2/R@5—with Light w/o
rerank at 109M providing the direct encoder-only point—
while F1/EM comparisons hold strictly within our controlled
block):
1) Zero-LLM Light Mode outperforms Flat+Rerank ,
7B encoders, and LinearRAG , matching
70B+7B HippoRAG 2 within 0.6 pp.Adding
bge-reranker-v2-m3 to flat dense retrieval with-
out ontology structure ( Flat Dense + Rerank )
reaches 73.42% macro Recall@5—still missing
unstated Hop-2/3 bridges. Conversely, Light
Mode w/o rerank (109M bi-encoder alone, zero
cross-encoder) reaches83.49%macro Recall@5,
surpassing 7B NV-Embed-v2 (80.2% ),LinearRAG
(79.6% ), and 70B HippoRAG (73.6% ). FullLight
Modereaches86.48%macro Recall@5 (+13.06 pp
over Flat+Rerank ;86.39%on the disjoint 2,850
held-out test split, ruling out calibration overfitting),
surpassing 70B+7B HippoRAG 2 on 2Wiki R@5
(93.90% vs. 90.4%) and HotpotQA R@2 (86.85% vs.

IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING 10
TABLE 4
Master retrieval (Recall@2,Recall@5) and end-to-end QA (F1,EM) acrossMuSiQue,2WikiMultiHopQA, andHotpotQA. Published rows are
verbatim from HippoRAG 2 [13] and LinearRAG [17] (readers: Llama-3.3-70B or GPT -4o-mini⋄; neither includes a 568M cross-encoder). Pure-Entitir
Zero-Query-LLM rows evaluate all3,000queries (on the disjoint2,850held-out split excluding the3×50calibration slice,Flat,Light w/o
rerank, andLight Modescore 69.08%, 83.51%, and86.39%macro R@5).
MuSiQue 2WikiMultiHopQA HotpotQA 3-Bench Macro
System / Mode Enc. Idx/Qry R@2 R@5 F1 R@2 R@5 F1 R@2 R@5 F1R@2 R@5 F1 (EM)
Published single-step dense, tree, zero-LLM graph, and OpenIE Graph-RAG baselines (Llama-3.3-70B or GPT-4o-mini⋄)
BM25 / Contriever (best) [13] 110M 0 / 0 37.4 49.1 – 60.2 67.9 – 59.3 75.3 – 52.3 63.6 –
GTE-Qwen2 / GritLM (best) [13]7B0 / 0 49.7 65.9 – 67.3 76.0 – 79.2 92.4 – 65.4 78.1 –
NV-Embed-v2 [13], [16]7B0 / 0 52.7 69.7 45.7 67.1 76.5 61.5 84.1 94.5 75.3 68.0 80.2 60.8 (51.7)
RAPTOR [13], [33]7BO(|P|)/0 49.1 61.0 39.2⋄58.4 66.0 48.4⋄78.6 90.2 64.7⋄62.0 72.4 50.8⋄(39.3)
LightRAG / GraphRAG [10], [11] API 152M tok – – 38.5 – – 58.6 – – 68.6 – – 55.2 (44.6)
HippoRAG (Llama-70B) [12], [13]7B27.6K / 1 41.2 53.2 35.1 71.9 90.4 71.8 60.4 77.3 63.5 57.8 73.6 56.8 (47.9)
LinearRAG (ICLR’26) [17] MPNet0/ 0 – 58.7 45.1⋄– 89.2 67.3⋄– 90.8 72.0⋄– 79.6 61.5⋄(51.2)
HippoRAG 2 (GPT-4o-mini) [13]7B27.6K / 1 53.5 74.2 49.3⋄74.6 90.2 69.7⋄80.5 95.7 71.1⋄69.5 86.7 63.4⋄(50.6)
HippoRAG 2 (Llama-70B) [13]7B27.6K / 1 56.1 74.7 48.6 76.2 90.4 71.0 83.5 96.3 75.5 71.9 87.1 65.0 (55.0)
Published multi-round iterative / agentic Graph-RAG baselines
IRCoT + HippoRAG [12], [27]7B27.6K / 3–8 – 59.9 39.8 – 93.0 74.9 – 89.8 68.5 – 80.9 61.1 (49.7)
IRCoT + LinearRAG [17] MPNet0/ 3–5 – 67.2 53.7⋄– 92.6 76.4⋄– 93.4 75.8⋄– 84.4 68.6⋄(57.9)
Pure-Entitir Zero-Query-LLMVirtualSet+ Controlled Fixed-Top-5 Reader QA (N=3,000;0idx LLM,0qry LLM)
Flat Dense(chunks.nearest) 109M0 / 042.19 54.98 39.01†59.17 68.27 53.31†66.75 83.70 66.66†56.04 68.98 52.99 (44.83)†
Hybrid(nearest+fts) 109M0 / 043.21 55.93 – 61.68 69.70 – 67.10 84.00 – 57.33 69.88 –
Flat Dense + Rerank109+568M0 / 047.74 59.72 – 66.15 71.03 – 81.35 89.50 – 65.08 73.42 –
Light Mode w/o rerank109M0 / 046.26 62.27 45.30†75.00 94.65 73.99†79.50 93.55 76.15†66.92 83.49 65.15 (55.60)†
Light Mode(Listing 1)109+568M 0 / 0 50.64 69.45 49.53†76.45 93.90 73.50†86.85 96.10 77.87†71.31 86.48 66.97 (57.47)†
Pure-Entitir Multi-Round Traversal, Same-LLM Flat-Agent Controls (n=300‡), & Global-τRouting (1,000paired;0idx LLM)
Light Mode(paired1,000, 0% esc.) 109+568M0 / 0– 69.84 49.88†– 95.95 75.00†– 96.85 78.05†– 87.55 67.64 (58.42)†
Same-LLM Hyb+RR(No Think)‡109+568M0/≤5r – 67.50 61.19†– 92.50 77.88†– 97.00 80.78†– 85.67 73.28 (64.67)†
Same-LLM Hyb+RR(Thinking)‡109+568M0/≤5r – 77.8370.17†– 100.00 74.67†– 98.00 79.94†– 91.94 74.93 (66.33)†
Heavy Mode(pairedn=300‡)109+568M 0/≤5r –84.3368.87⋆–100.00 84.07⋆–99.50 81.85⋆–94.61 78.26 (68.67)⋆
Auto Router(40%,τ=0.75) 109+568M0/0.4×– 82.26 61.40 – 97.07 74.96 – 98.05 78.61 –92.46 71.66 (61.61)
Dual Router(40%, RRF) 109+568M0/0.4×– 72.46 – – 96.47 – – 97.45 – –88.79–
Heavy Mode(Alg. 1,1,000)109+568M 0/≤5r67.12 85.40 64.52⋆87.61 99.62 79.87⋆96.10 99.40 78.68⋆83.61 94.81 74.36 (62.71)⋆
†Controlled Single-Turn Fixed-Top-5 Reader QA (deepseek-v4.1-flash-1017, temp0.0,thinking: disabled,∼0.9K tok/q, 0 rds; Light
beats Flat on all 3 datasets,p=0.0001).⋆Heavy Mode thinking-planner grounded QA F1/EM.‡Pairedn=300(100×3) full-passage multi-round
controls without ontology edges: non-thinking (6.2K tok/q; 60.42 raw / 73.28 Reader†F1) and thinking-enabled (8.4K tok/q, 12.7K MuSiQue; 67.16
raw / 74.93 Reader†F1; 82.33% AG@5) vs. paired Heavy (34.1K tok/q, 49.8K MuSiQue; 88.33% AG@5; 78.26 planner⋆F1): Heavy gains+2.67 pp
R@5( p=0.0012 ) and+6.00 pp AG@5( p=0.0008 ) over thinking-enabled search, beating raw agent F1 ( p=0.0001 ) while the gap over Reader†F1 is
not significant atα=0.05(p=0.0807).
83.5%) and matching its macro R@5 (87.1%) within
0.6pp atzeroLLM cost, while lifting controlled
same-reader QA from 52.99 F1 (44.83% EM) to66.97
F1 (57.47% EM).
2) Thinking-matched multi-round ablation isolates
where OntologyWorld edges are irreplaceable—
and discloses token/F1 trade-offs.Across 1,000
queries, Heavy Mode lifts macro Recall@5 from
87.55% to94.81%(74.36 F1, 62.71% EM). On paired
n=300 ,deepseek-v4.1-flash-1017 without
ontology edges ( ≤5 rounds, full untruncated
passages) scores 85.67% R@5 (73.28 Reader F1)
with thinking: disabled and 91.94% R@5 /
82.33% AllGold@5 (67.16 raw / 74.93 Reader
F1 at 8.4K tok/q, 12.7K on MuSiQue) with
thinking: enabled , saturating 2-hop search
on 2Wiki (100.00%) and HotpotQA (98.00%) yet
stalling on hidden-bridgeMuSiQue(77.83% R@5,
51.00% AllGold@5 ). PairedHeavy Modelifts
MuSiQue to84.33%R@5 (+6.50 pp, p=0.0031 )
and66.00% AllGold@5 (+15.00 pp, p=0.0007 ),
raising macro R@5 to94.61%( p=0.0012 ) and
AllGold@5 to88.33%( p=0.0008 ). Two caveats war-
rant transparency: (i) paired Heavy Mode consumes
34.1K tok/q (49.8K on MuSiQue, ∼4× the flat base-
line due to schema/Listing 1 context and multi-hop
graph observations), making theGlobal- τRouter(14.8K tok/q at 40% budget, 92.46% R@5) the cost-
controlled operating point; and (ii) Heavy Mode’s
planner F1 (78.26) significantly beats the baseline’s
raw agent F1 (67.16, p=0.0001 ), whereas against the
baseline’s single-turn Fixed-Top-5 Reader F1 (74.93,
including 70.17 vs. 68.87 on MuSiQue) the macro
difference is not statistically significant (p=0.0807).
5.3 RQ2: Granular 8-Stage VirtualSet Ablation ( N=
3,000) and Paired Lemma 1 Verification
Fig. 2 decomposes Listing 1 step-by-step across all 3,000
queries (per-dataset rows in Appendix A (Supplemental
Material)):
1) 8-stage algebraic progression (Fig. 2 left):
Starting from nearest (68.98%) and +fts
(69.88%), Hop-1 query-subject matching ( +Hop1 )
reaches 69.85%, and 2-hop SubjectMention
gather /reweight /scatter (+Hop2 ) drives the
largest topological jump to 80.89%. Adding orthog-
onal nearest_residual +fts_residual gate
(83.41%), Hop-3 + lateral DocumentLink (83.75%),
andmmr reaches83.49%at 109M alone (86.48%with
full Light Mode).
2) Paired verification of Lemma 1 & candidate-pool
sizing (Fig. 2 right):Toggling wce=−1.00→
+1.00 inside SetOpSupport.rerank with identi-
cal upstream pools across n=300 paired queries

IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING 11
nearest+fts +Hop1 +Hop2 +Gate+Hop3/Doc+mmr+ProvCE708090
68.98 69.88 69.8580.8983.41 83.75 83.4986.483-Bench Macro R@5 (%,N=3,000)MuSiQue R@52Wiki R@5 Hotpot R@5 Macro R@5 Macro AG@56080100120
66.5
95.2
95.5
85.8
71.767.7
98.2
98.0
88.0
76.3Score (%,n=300)Unconditioned (w ce=−1) Provenance (w ce= + 1)
Fig. 2. Granular Pure-Entitir VirtualSet decomposition:(left)incremental 8-stage operator progression acrossall N= 3,000 Wikipedia queries
isolating each algebraic layer inside Listing 1;(right)paired n= 300 (100×3 ) single-parameter verification of Lemma 1 ( wce=−1.00→+1.00 ,
p= 0.0016on R@5 andp= 0.0018onAllGold@5).
TABLE 5
Cross-domain evaluation acrossallN= 2,255answerable
MultiHop-RAG queries(856Comparison, 816Inference, 583Temporal)
plus Proposition 1 tree-monopolization check and Heavy Mode ( n=300 ).
System / PipelineQry
LLMHits
@4Hits
@10SF
@4SF
@10AD
@10MAP
@10
Published MultiHop-RAG chunk-overlap baselines (N= 2,255)
COLM’24bge-large/voyage+CE[6] 0 66.25 74.67 – – – –
ACL’25QD+RR(18.9s decomp.) [26]1+76.30 87.20 – – – –
Multi-Meta-RAG (bge/voyage) [25]179.20 90.42 – – – 33.88
Pure-Entitir Generic Execution across AllN= 2,255Answerable Queries (0LLM)
Entitir Flat Dense(nearest)054.06 74.24 53.39 73.79 24.75 23.82
Parent-Boosted Tree(α=0.35, Prop. 1)051.22 69.76 50.69 69.18 16.76 21.46
Entitir Hybrid(nearest+fts)077.8790.5177.8790.4741.15 44.21
Entitir Hybrid+Rerank+Div.(No Onto.)0 80.7188.4780.5888.3866.34 48.62
Light Mode w/o rerank(109M)064.52 80.44 64.48 80.40 47.98 30.33
Ontology-RAG Light Mode(Lst. 1)078.45 87.36 78.23 87.32 53.57 43.58
Stratifiedn=300slice (seed=42; paired Light: 76.67%SF@4, 54.67%AD@10)
Heavy + Dual RRF(Eq. (10),n=300)⋆≤477.33 87.67 77.33 87.67 51.00 43.06
⋆News-world Heavy planner (≤4rds, raw Heavy 65.67%Hits@4,
80.00%DocHits@4) fused with Light via Eq. (10) (94.00%
DocHits@4).
(100×3 ) lifts macro R@5 from 85.75% to87.97%
(+2.22 pp, p=0.0016 ) and AllGold@5 from 71.67%
to76.33%(+4.66 pp, p=0.0018 ; MuSiQue R@5:
66.50% →67.67%). On the strictly held-out half ( idx
50..99 ,n=150 ), provenance reranking gains even
more:+3.06 ppR@5 (84.61% →87.67%) and+6.00 pp
AllGold@5 (68.67% →74.67%), ruling out calibration
overlap. On 2Wiki ( n=300 ), widening pre-rerank
mmr from .take(14) (95.83%) to .take(24)
(95.67%, vs. 94.92% non-reranked) yields virtually
identical recall, showing .take(14) preserves gold
bridges.
5.4 Full MultiHop-RAG Evaluation ( N= 2,255 ), Proposi-
tion 1 Validation, and Hop-Depth Scaling
Tables 5 and 6 reveal three structural behaviors:
•Empirical validation of Proposition 1 on multi-
chunk news ( ¯Ldoc=10.94 , Table 5):Linearly blend-
ing parent Document.summary_vector into child
chunks without lateral links or diversity opera-
tors (Parent-Boosted Tree ,α=0.35 ) pulls sibling
chunks of the dominant article into Top-4, shrinking
distinct Top-4 articles from 2.18 ( Flat ) to1.81(vs.
3.03in Light Mode) and degrading complete multi-
article AllDocs@10 from 24.75% to16.76%( α=0.50
degrades further to 13.84%).
•Cross-domain transfer across all N=2,255
MultiHop-RAG queries & explicit-clause vs.
hidden-bridge boundary:With zero LLM callsacross all 2,255 queries, unmodifiedLight Mode
transfers zero-shot at 78.45% Hits@4 (78.23%
SF@4 , 53.57% AD@10 ), surpassing voyage+CE
(66.25% ) and QD+RR (76.30% ) and approaching
1-LLM Multi-Meta-RAG (79.20% ). Ontology-
free Entitir Hybrid+Rerank+Div. achieves
the highest overall MultiHop-RAG scores (80.71%
Hits@4 ,66.34% AD@10 ,48.62 MAP@10 —surpassing
Multi-Meta-RAG at zero LLM cost), validating
both halves of Definition 1: on implicitInference
queries,Light Modeleads (83.33% SF@4 vs.
82.60% for Hybrid+Rerank+Div. ), whereas on
Comparison/Temporalqueries that explicitly name
every target entity in q, Wikipedia-calibrated Hop-
2/3 SubjectMention expansion injects entity-
sharing distractors into .take(14) (Appendix A
(Supplemental Material)). On the n=300 slice, raw
Heavy Mode drops to 65.67% Hits@4 because multi-
chunk news articles ( ¯Ldoc=10.94 ) allow the planner
to locate the right article (80.00% DocHits@4 ) yet
select an adjacent non-fact sibling chunk without
terminal cross-encoder reranking; Dual RRF fusion
with Light Mode restores chunk precision to 77.33%
Hits@4and 94.00%DocHits@4.
•Hop-depth scaling on MuSiQue (Table 6):Zero-LLM
Light Mode boosts 2-hop R@5 from 64.58% to81.08%
and 3-hop R@5 from 51.27% to63.29%, while multi-
roundHeavy Moderesolves 3–4 sequential hidden
bridges, lifting 3-hop R@5 to82.48%(58.76 F1) and
4-hop R@5 to66.23%(26.32%AllGold@5, 55.72 F1).
5.5 RQ4: Latencies, GCP Self-Types, 100K pgvector
Scale-Up, and Global-τRouting
Table 7 and Figs. 3–4 confirm four systems properties:
1) Physical operator latencies (Panel A):Sequential
fts,nearest ,blend , and Light w/o rerank
take 149.2, 26.2, 257.4, and634.1 msmedian latency;
two-pass CPU ONNX cross-encoding inFull Light
Modetakes7294.6 ms(an analytical GPU FLOPs es-
timate forbge-reranker-v2-m3is∼80–150ms).
2) GCP self-type ( ~this ) validation & schema-blind
cold-start stress audits (Panel B):Normal schema-
prompted Heavy Mode compiles 85.8% –99.6% of
expressions on attempt 1 with <10 ms zero-SQL
pre-DB validation. To stress-test member discovery
when schema fields are withheld (root collections

IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING 12
TABLE 6
Hop-depth breakdown across 2-hop, 3-hop, and 4-hop chains onMuSiQue: Pure-Entitir Zero-Query-LLM pipelines + Single-Turn Reader QA
(N= 1,000: 518 2-hop, 316 3-hop, 166 4-hop) vs. Heavy Mode (N= 334).
Overall 2-Hop(518/180)3-Hop(316/97)4-Hop(166/57)
Pure-Entitir Pipeline R@5 EM (F1) R@5 AG@5 EM F1 R@5 AG@5 EM F1 R@5 AG@5 EM F1
Entitir Flat Dense(1,000, 0 qry LLM) 54.98 29.80 (39.01) 64.58 34.94 37.07 44.23 51.27 6.65 25.32 36.79 32.08 0.00 15.66 26.97
Light Mode w/o rerank(1,000, 0 qry LLM) 62.27 35.40 (45.30) 73.26 53.47 45.56 53.81 55.59 12.03 27.22 39.84 40.66 2.41 19.28 29.11
Ontology-RAG Light Mode(1,000, 0 qry LLM)69.45 40.20 (49.53) 81.08 66.22 50.97 58.67 63.29 21.20 34.49 45.89 44.88 3.61 17.47 27.94
Ontology-RAG Heavy Mode(334,≤5rds)85.40 53.29 (64.52) 93.06 88.33 58.33 70.41 82.48 53.61 47.42 58.76 66.23 26.32 47.37 55.72
0 20 40 60 80 100859095
Overall Escalation Budget to Heavy Mode (%, Single Globalτ)Macro R@5 (%)autoRouter (Single Globalτ) dualRouter (Light + Heavy RRF)
IRCoT+LinearRAG (84.4%) 70B+7B HippoRAG 2 (87.1%)
Fig. 3. Confidence Router Pareto frontier across all 1,000 pooled queries
under asingle corpus-agnostic threshold τ: at 40% overall budget
(τ=0.75 ), Eq. (9)automatically escalates 69.2% of MuSiQue, 29.7% of
HotpotQA, and 21.0% of 2Wiki queries, reaching92.46%macro R@5.10210310410510−1101103
Cumulative Query VolumeQ(log scale)LLM Cost (USD, log)Light Mode (1-Turn QA) Global-τRouter (40% esc.)
Heavy Mode (100%) HippoRAG 2 (Static 70B Idx)
HippoRAG 2 (10%/mo Churn)
Fig. 4. Amortized LLM API cost on MuSiQue (11,656 passages;
pricing: $0.25/1M blended tokens for deepseek-v4.1-flash-1017
vs. published $0.88/1M Llama-3.3-70B pricing in HippoRAG 2 [13],
conservatively excluding 7B encoder GPU hosting): Light Mode is strictly
cheaper across all Q∈[1,∞) —including under identical per-token
pricing (pure token volume).
TABLE 7
Physical VirtualSet latencies (30 sequential trials, MuSiQue), Heavy
Mode runtime (N=1,000) & cold-start GCP stress audit (n=150), and
livePostgreSQL + pgvectorHNSW vs.SQLitescale-up to 100K
chunks.
Panel A: SequentialVirtualSetLatency (30Trials, 8-vCPU Xeon CPU)
Outline VirtualSetExpression Mean (ms)p50 (ms)p95 (ms) LLM
chunks.fts(...)(q).take(10)157.6149.2237.0 0
chunks.nearest(...)(q).take(10)§27.426.234.2 0
zc.blend(nearest)(0.75).blend(fts)(0.25)260.9257.4287.5 0
Light Mode w/o rerank(2–3 hop +mmr)§646.8634.1735.3 0
Full Light Mode(2-pass CPU ONNXrerank)6638.97294.69902.0 0
Panel B: Heavy (N=1,000) & Cold-Start GCP Stress Audit (n=150¶: 0.0%→61.7% R@5)
Benchmark (N) Avg Rds p50 (s) Avg Tok/q R@5 / F1
MuSiQue (334) 3.64 96.5 42.9K85.40/64.52
2WikiMultiHopQA (333) 2.69 56.0 26.2K99.62/79.87
HotpotQA (333) 2.40 50.7 21.0K99.40/78.68
3-Bench Macro (1,000, 3.83 expr/q) 2.91 67.7 30.0K 94.81/74.36
Panel C: Vector Pushdown Scale-Up (PostgreSQL 15 + pgvector HNSWvs. UncachedSQLite)
Haystack Scale (Chunkrows, 768d) HNSW BldPG p50SQLite p50 PG R@5
11,656chunks (MuSiQue base) 2.5 s37.0 ms937.8 ms 51.17
34,246chunks (3×synth. haystack) 7.9 s133.6 ms2770.4 ms 51.17
100,000chunks (100K synth. haystack)27.9 s209.8 ms8179.6 ms48.83
§Panel A uses warm in-RAM vector matrices (2.6–3.3s/q under
6-worker batching).¶Schema-blind cold-start member-discovery stress
audits ( n=150 , vs. opaque runtime errors): (i) syntax repair (202 errors):
99.5%(201/202, mean 1.59 rds) vs. 87.6% (p=0.0001); (ii) strict pre-DB
RAG gating (450 chains): compiled chains rise5.6%→52.4%and R@5
rises 0.0% (k=0) / 0.0% (opaque)→61.7%(p=0.0001; AG@5:
0.0%→32.0%).
only, n=150 ), two audits contrast receiver-typed
ExpressionDiagnosis against opaque runtime
errors: (i) syntax repair (300 expressions, 202 natural
errors) reaches99.5%(201/202, mean 1.59 rds) vs.
87.6% ( p=0.0001 ; Round-1 opaque repair briefly
leads at 76.2% vs. 55.9% by retreating to trivial
1-hop scans, whereas GCP repairs the multi-hop
chain by Round 5); (ii) under strict pre-DB gat-
ing (450 chains, strict_gcp=true ),k=0 leaves
60.4% silently returning [](0.0% R@5) and opaque
repair compiles only 5.6% (0.0% R@5), whereas
ExpressionDiagnosis (paired with a multi-hop
preservation instruction) compiles52.4%(236/450),
preserves multi-hop edges on22.0%of compiledchains, and lifts R@5 to61.7%( p=0.0001 ; 32.0%
AG@5).
3) 100K-chunk pgvector HNSW pushdown
(Panel C):Scaling MuSiQue via synthetic vector-
perturbed replication to 100K 768d chunks,
uncached SQLiteRepository linear scans grow
O(N) from 937.8 ms to 8179.6 ms, whereas
PostgreSQLRepository pgvector HNSW
(m=16, ef_construction=64 , built in 27.9 s
alongside idx_chunk_doc_fk ) sustains209.8 ms
median nearest latency (48.83% vs. 51.17% HNSW
R@5). Because the scale benchmark script omits a
GIN to_tsvector index on content , unindexed
hybrid nearest+fts rises to 2,194.8 ms at 100K;
full 100K GIN-indexed multi-hop SubjectMention
join scaling remains future work.
4) Global- τrouting & amortized cost (Figs. 3–4):A sin-
gle threshold τ=0.75 across all 1,000 pooled queries
(40% budget, 14.8K tok/q) concentrates Heavy Mode
on harder corpora (69.2% MuSiQue vs. 21.0% 2Wiki;
93.0% 4-hop vs. 53.3% 2-hop), reaching92.46%R@5
(71.66 F1; +1.01 pp over per-dataset quantiles). In
Fig. 3, auto outperforms dual RRF on Wikipedia
(94.81% vs. 89.76% at 100%) because w=1.0 Light
blending re-injects Hop-1 distractors on sequential
chains, whereas dual stabilizes explicit-clause news
queries (Table 5). Light Mode remains strictly cheaper
than 70B OpenIE across all Q∈[1,∞) even on a
price-normalized token basis.
6 DISCUSSION, METHODOLOGICALBOUNDARIES,
ANDCONCLUSION
6.1 Architectural Takeaways and Methodological Bound-
aries
Our Pure-Entitir evaluations across 3,000 Light queries, all
2,255 MultiHop-RAG queries, 1,300 Heavy queries, 9,600

IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING 13
Reader QA calls, and 100K-chunk storage benchmarks clarify
architectural strengths and boundaries:
1) Hidden-bridge chains vs. explicit news queries:
Zero-LLM Subject /SubjectMention compila-
tion lifts gold-chain connectivity to69.1%–88.9%,
achieving83.49%R@5 at 109M alone (the encoder-
only baseline matching LinearRAG /HippoRAG 2
without a 568M cross-encoder) and86.48%with
provenance rerank (Lemma 1: +2.22 pp R@5,
p=0.0016 ; +3.06 pp on held-out idx 50..99 ).
On MultiHop-RAG, Light Mode leadsInference
(83.33% SF@4 ; 78.45% Hits@4 ) while Hop-1
Hybrid+Rerank+Div. leads explicit-clause over-
all recall (80.71% Hits@4 ,66.34% AD@10 ). Noisy
OCR, CJK, or biomedical corpora can plug non-
generative NER taggers (e.g., GLiNER) into the same
12-definition spine at zero LLM cost.
2) CPU latency, pool sizing, and pgvector push-
down:On 8-vCPU Xeon, Light w/o rerank takes
634.1 msmedian vs.7294.6 msfor CPU ONNX
two-pass reranking (analytical GPU FLOPs estimate:
∼80 –150 ms). Compact .take(14) preserves
bridge recall (95.83% vs. 95.67% at .take(24) on
2Wiki n=300 ). On a 100K-chunk synthetic haystack,
pgvector HNSW cuts uncached SQLite linear
scans (8179.6 ms) to209.8 ms; GIN-indexed 100K
multi-hop SubjectMention join scaling remains
future work.
3) Selective escalation and static GCP typing:Heavy
Mode reaches94.81%R@5 (74.36 F1, 30.0K tok/q
across 1,000 queries) and beats thinking-enabled flat
search on paired n=300 (+2.67 pp R@5, +6.00 pp
AllGold@5 ; +15.00 pp on MuSiQue at 34.1K vs. 8.4K
tok/q). Normal Heavy Mode compiles 85.8%–99.6%
on attempt 1; schema-blind cold-start stress audits
vs. opaque errors show 99.5% repair and 61.7% gated
R@5. Global- τrouting ( τ=0.75 ,92.46%R@5 at 14.8K
tok/q) keeps Light Mode cheaper than 70B OpenIE
across allQ∈[1,∞).
6.2 Conclusion
We presentedOntology-RAG, a generic multi-hop RAG
architecture built purely on Entitir’s zero-LLM 12-
definition OntologyWorld and receiver-typed Outline
VirtualSet engine. With zero dataset-specific branches
and zero offline LLM calls,Light Modereaches 86.48% R@5
across 3,000 Wikipedia queries (+12.64 pp EM / +13.98 F1)
and 78.45% Hits@4 on MultiHop-RAG (while ontology-
freeHybrid+Rerank+Div. leads explicit-clause news at
80.71%), andHeavy Modereaches 94.81% R@5 (74.36 F1)
across 1,000 queries.
DATA ANDCODEAVAILABILITY
Release v1.1.0 (github.com/WillCaptain/Ontology-RAG ;
Zenodo DOI 10.5281/zenodo.24773623 , Con-
cept 24768576 ) includes spine_v3_subject_
definitions.json , four zero-LLM world snapshots,
complete JSON logs for every experiment, and standalone
verifiers ( reproduce.sh ,verify_paper_tables.py ,
reproduce_from_raw_trajectories.py).REFERENCES
[1] P . Lewis, E. Perez, A. Piktus, F. Petroni, V . Karpukhin, N. Goyal,
H. Küttler, M. Lewis, W.-t. Yih, T. Rocktäschel, S. Riedel, and
D. Kiela, “Retrieval-augmented generation for knowledge-intensive
NLP tasks,” inAdvances in Neural Information Processing Systems
(NeurIPS), vol. 33, 2020, pp. 9459–9474.
[2] V . Karpukhin, B. Oguz, S. Min, P . Lewis, L. Wu, S. Edunov, D. Chen,
and W.-t. Yih, “Dense passage retrieval for open-domain question
answering,” inProceedings of the 2020 Conference on Empirical
Methods in Natural Language Processing (EMNLP), 2020, pp. 6769–
6781.
[3] L. Gao, X. Ma, J. Lin, and J. Callan, “Precise zero-shot dense retrieval
without relevance labels,” inProceedings of the 61st Annual Meeting
of the Association for Computational Linguistics (ACL), 2023, pp. 1762–
1777.
[4] H. Trivedi, N. Balasubramanian, T. Khot, and A. Sabharwal,
“MuSiQue: Multihop questions via single-hop question compo-
sition,”Transactions of the Association for Computational Linguistics
(TACL), vol. 10, pp. 539–554, 2022.
[5] X. Ho, A.-K. Duong Nguyen, S. Sugawara, and A. Aizawa, “Con-
structing a multi-hop QA dataset for comprehensive evaluation of
reasoning steps,” inProceedings of the 28th International Conference
on Computational Linguistics (COLING), 2020, pp. 6609–6625.
[6] Y. Tang and Y. Yang, “MultiHop-RAG: Benchmarking retrieval-
augmented generation for multi-hop queries,” inFirst Conference
on Language Modeling (COLM), 2024.
[7] S. Pan, L. Luo, Y. Wang, C. Chen, J. Wang, and X. Wu, “Unifying
large language models and knowledge graphs: A roadmap,”IEEE
Transactions on Knowledge and Data Engineering, vol. 36, no. 7, pp.
3580–3599, 2024.
[8] S. Xiao, Z. Liu, P . Zhang, N. Muennighoff, D. Lian, and J.-Y. Nie,
“C-Pack: Packed resources for general Chinese embeddings,” in
Proceedings of the 47th International ACM SIGIR Conference on Research
and Development in Information Retrieval, 2024, pp. 641–649.
[9] J. Chen, S. Xiao, P . Zhang, K. Luo, D. Lian, and Z. Liu, “BGE M3-
Embedding: Multi-lingual, multi-functionality, multi-granularity
text embeddings through self-knowledge distillation,” inFindings
of the Association for Computational Linguistics: ACL 2024, 2024, pp.
2318–2335.
[10] D. Edge, H. Trinh, N. Cheng, J. Bradley, A. Chao, A. Mody, S. Truitt,
and J. Larson, “From local to global: A graph RAG approach to
query-focused summarization,”arXiv preprint arXiv:2404.16130,
2024.
[11] Z. Guo, L. Xia, Y. Yu, T. Ao, and C. Huang, “LightRAG:
Simple and fast retrieval-augmented generation,”arXiv preprint
arXiv:2410.05779, 2024.
[12] B. J. Gutiérrez, Y. Shu, Y. Gu, M. Yasunaga, and Y. Su, “HippoRAG:
Neurobiologically inspired long-term memory for large language
models,” inAdvances in Neural Information Processing Systems
(NeurIPS), vol. 37, 2024.
[13] B. J. Gutiérrez, Y. Shu, W. Qi, S. Zhou, and Y. Su, “From RAG to
memory: Non-parametric continual learning for large language
models,” inProceedings of the 42nd International Conference on
Machine Learning (ICML), 2025.
[14] M. Li, S. Miao, and P . Li, “Simple is effective: The roles of graphs
and large language models in knowledge-graph-based retrieval-
augmented generation,” inInternational Conference on Learning
Representations (ICLR), 2025.
[15] H. Liu, Z. Wang, X. Chen, Z. Li, F. Xiong, Q. Yu, and W. Zhang, “Ho-
pRAG: Multi-hop reasoning for logic-aware retrieval-augmented
generation,” inFindings of the Association for Computational Linguis-
tics: ACL 2025, 2025.
[16] C. Lee, R. Roy, M. Xu, J. Raiman, M. Shoeybi, B. Catanzaro, and
W. Ping, “NV-Embed: Improved techniques for training LLMs
as generalist embedding models,” inInternational Conference on
Learning Representations (ICLR), 2025.
[17] L. Zhuang, S. Chen, Y. Xiao, H. Zhou, Y. Zhang, H. Chen, Q. Zhang,
and X. Huang, “LinearRAG: Linear graph retrieval augmented
generation on large-scale corpora,” inInternational Conference on
Learning Representations (ICLR), 2026.
[18] R. Nogueira and K. Cho, “Passage re-ranking with BERT,”arXiv
preprint arXiv:1901.04085, 2019.
[19] Q. Zhang, “Generic constraints projection: Four-dimensional type
inference for dynamic languages,”arXiv preprint arXiv:2607.19693v4,
2026.

IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING 14
[20] Q. Zhang, J. Yao, and Y. Zhang, “VirtualSet: Receiver-indexed
authority compilation for query-to-action continuity in executable
ontologies,”arXiv preprint arXiv:2607.18821, 2026.
[21] G. Izacard, M. Caron, L. Hosseini, S. Riedel, P . Bojanowski, A. Joulin,
and E. Grave, “Unsupervised dense information retrieval with
contrastive learning,”Transactions on Machine Learning Research,
2022.
[22] K. Santhanam, O. Khattab, J. Saad-Falcon, C. Potts, and M. Zaharia,
“ColBERTv2: Effective and efficient retrieval via lightweight late
interaction,” inProceedings of the 2022 Conference of the North
American Chapter of the Association for Computational Linguistics
(NAACL), 2022, pp. 3715–3734.
[23] W. Sun, L. Yan, X. Ma, S. Wang, P . Ren, Z. Chen, D. Yin, and
Z. Ren, “Is ChatGPT good at search? Investigating large language
models as re-ranking agents,” inProceedings of the 2023 Conference
on Empirical Methods in Natural Language Processing (EMNLP), 2023,
pp. 14 918–14 937.
[24] S.-Q. Yan, J.-C. Gu, Y. Zhu, and Z.-H. Ling, “Corrective retrieval
augmented generation,”arXiv preprint arXiv:2401.15884, 2024.
[25] M. Poliakov and N. Shvai, “Multi-Meta-RAG: Improving RAG
for multi-hop queries using database filtering with LLM-extracted
metadata,”arXiv preprint arXiv:2406.13213, 2024.
[26] L. Ammann, J. Golde, and A. Akbik, “Question decomposition
and reranking for multi-hop retrieval-augmented generation,”
inProceedings of the 63rd Annual Meeting of the Association for
Computational Linguistics (ACL), 2025.
[27] H. Trivedi, N. Balasubramanian, T. Khot, and A. Sabharwal, “Inter-
leaving retrieval with chain-of-thought reasoning for knowledge-
intensive multi-step questions,” inProceedings of the 61st Annual
Meeting of the Association for Computational Linguistics (ACL), 2023,
pp. 10 014–10 037.
[28] S. Yao, J. Zhao, D. Yu, N. Du, I. Shafran, K. Narasimhan, and Y. Cao,
“ReAct: Synergizing reasoning and acting in language models,” in
International Conference on Learning Representations (ICLR), 2023.
[29] A. Asai, Z. Wu, Y. Wang, A. Sil, and H. Hajishirzi, “Self-RAG:
Learning to retrieve, generate, and critique through self-reflection,”
inInternational Conference on Learning Representations (ICLR), 2024.
[30] X. Li, G. Dong, J. Jin, Y. Zhang, Y. Zhou, Y. Zhu, P . Zhang,
and Z. Dou, “Search-o1: Agentic search-enhanced large reasoning
models,”arXiv preprint arXiv:2501.05366, 2025.
[31] B. Jin, H. Zeng, Z. Yue, D. Wang, H. Zamani, and J. Han, “Search-
R1: Training LLMs to reason and leverage search engines with
reinforcement learning,”arXiv preprint arXiv:2503.09516, 2025.
[32] Z. Yang, P . Qi, S. Zhang, Y. Bengio, W. W. Cohen, R. Salakhutdinov,
and C. D. Manning, “HotpotQA: A dataset for diverse, explainable
multi-hop question answering,” inProceedings of the 2018 Conference
on Empirical Methods in Natural Language Processing (EMNLP), 2018,
pp. 2369–2380.
[33] P . Sarthi, S. Abdullah, A. Tuli, S. Khanna, A. Goldie, and C. D.
Manning, “RAPTOR: Recursive abstractive processing for tree-
organized retrieval,” inInternational Conference on Learning Repre-
sentations (ICLR), 2024.
[34] Z. Li, X. Chen, H. Yu, H. Lin, Y. Lu, Q. Tang, F. Huang, X. Han,
L. Sun, and Y. Li, “StructRAG: Boosting knowledge intensive
reasoning of LLMs via inference-time hybrid information struc-
turization,” inInternational Conference on Learning Representations
(ICLR), 2025.
[35] W. Shen, J. Wang, and J. Han, “Entity linking with a knowledge
base: Issues, techniques, and solutions,”IEEE Transactions on
Knowledge and Data Engineering, vol. 27, no. 2, pp. 443–460, 2015.
[36] Q. Wang, Z. Mao, B. Wang, and L. Guo, “Knowledge graph
embedding: A survey of approaches and applications,”IEEE
Transactions on Knowledge and Data Engineering, vol. 29, no. 12,
pp. 2724–2743, 2017.
[37] S. Hu, L. Zou, J. X. Yu, H. Wang, and D. Zhao, “Answering natural
language questions by subgraph matching over knowledge graphs,”
IEEE Transactions on Knowledge and Data Engineering, vol. 30, no. 5,
pp. 824–837, 2018.
[38] S. Zheng, H. Yin, T. Chen, Q. V . H. Nguyen, W. Chen, and L. Zhao,
“Do as I can, not as I get: Topology-aware multi-hop reasoning on
multi-modal knowledge graphs,”IEEE Transactions on Knowledge
and Data Engineering, 2025, early Access.
[39] J. Sun, C. Xu, L. Tang, S. Wang, C. Lin, Y. Gong, L. M. Ni, H.-
Y. Shum, and J. Guo, “Think-on-graph: Deep and responsible
reasoning of large language model on knowledge graph,” in
International Conference on Learning Representations (ICLR), 2024.
[40] X. He, Y. Tian, Y. Sun, N. V . Chawla, T. Laurent, Y. LeCun, X. Bres-son, and B. Hooi, “G-Retriever: Retrieval-augmented generation for
textual graph understanding and question answering,” inAdvances
in Neural Information Processing Systems (NeurIPS), vol. 37, 2024.
[41] L. Luo, Z. Zhao, C. Gong, G. Haffari, and S. Pan, “Graph-
constrained reasoning: Faithful reasoning on knowledge graphs
with large language models,” inProceedings of the 42nd International
Conference on Machine Learning (ICML), 2025.
[42] Y. Li, D. Song, Y. Tian, H. Wang, C. Zhou, and S. Zhang, “A
framework of knowledge graph-enhanced large language model
based on global planning,”IEEE Transactions on Knowledge and Data
Engineering, vol. 38, no. 2, pp. 736–748, 2026.
[43] Y. Cui, Z. Sun, W. Hu, and Z. Fu, “KGFR: A foundation retriever
for generalized knowledge graph question answering,”IEEE
Transactions on Knowledge and Data Engineering, 2026, early Access.
[44] D. Edge, H. Trinh, and J. Larson, “LazyGraphRAG: Setting a new
standard for quality and cost,” Microsoft Research Technical Blog,
Nov. 2024.
[45] Y. Huang, S. Zhang, and X. Xiao, “KET-RAG: A cost-efficient
multi-granular indexing framework for Graph-RAG,”arXiv preprint
arXiv:2502.09304, 2025.
[46] T. Xu, H. Zheng, C. Li, H. Chen, Y. Liu, R. Chen, and L. Sun,
“NodeRAG: Structuring graph-based RAG with heterogeneous
nodes,”arXiv preprint arXiv:2504.11544, 2025.
[47] Y. Wu, X. Liang, and G. Li, “SAG2: Embedding-free multi-
hop retrieval with BM25 and decision models,”arXiv preprint
arXiv:2610.22588, 2026.
[48] J. Johnson, M. Douze, and H. Jégou, “Billion-scale similarity search
with GPUs,”IEEE Transactions on Big Data, vol. 7, no. 3, pp. 535–547,
2019.
[49] Y. A. Malkov and D. A. Yashunin, “Efficient and robust approxi-
mate nearest neighbor search using hierarchical navigable small
world graphs,”IEEE Transactions on Pattern Analysis and Machine
Intelligence, vol. 42, no. 4, pp. 824–836, 2020.
[50] W. Li, Y. Zhang, Y. Sun, W. Wang, M. Li, W. Zhang, and X. Lin,
“Approximate nearest neighbor search on high dimensional data
— experiments, analyses, and improvement,”IEEE Transactions on
Knowledge and Data Engineering, vol. 32, no. 8, pp. 1475–1488, 2020.
[51] J. J. Pan, J. Wang, and G. Li, “Survey of vector database management
systems,”The VLDB Journal, vol. 33, no. 5, pp. 1591–1615, 2024.
[52] C. Wei, B. Wu, S. Wang, R. Lou, C. Zhan, F. Li, and Y. Cai,
“AnalyticDB-V: A hybrid analytical engine towards query fusion
for structured and unstructured data,”Proceedings of the VLDB
Endowment, vol. 13, no. 12, pp. 3152–3165, 2020.
[53] W. Yang, T. Li, G. Fang, and H. Wei, “PASE: PostgreSQL ultra-high-
dimensional approximate nearest neighbor search extension,” in
Proceedings of the 2020 ACM SIGMOD International Conference on
Management of Data, 2020, pp. 2241–2253.
[54] J. Wang, X. Yi, R. Guo, H. Jin, P . Xu, S. Li, X. Wang, X. Guo, C. Li,
X. Xuet al., “Milvus: A purpose-built vector data management
system,” inProceedings of the 2021 International Conference on
Management of Data (SIGMOD), 2021, pp. 2614–2627.
[55] S. Gollapudi, N. Karia, V . Sivashankar, R. Krishnaswamy, N. Beg-
wani, S. Raz, Y. Lin, Y. Zhang, N. Mahapatra, P . Srinivasanet al.,
“Filtered-DiskANN: Graph algorithms for approximate nearest
neighbor search with filters,” inProceedings of the ACM Web
Conference 2023 (WWW), 2023, pp. 3406–3416.
[56] Q. Zhang, S. Xu, Q. Chen, G. Sui, J. Xie, Z. Cai, Y. Chen, Y. He,
Y. Yang, F. Yanget al., “VBASE: Unifying online vector similarity
search and relational queries via relaxed monotonicity,” in17th
USENIX Symposium on Operating Systems Design and Implementation
(OSDI), 2023, pp. 377–395.
[57] L. Patel, P . Kraft, C. Guestrin, and M. Zaharia, “ACORN: Perfor-
mant and predicate-agnostic search over vector embeddings and
structured data,”Proceedings of the ACM on Management of Data
(P ACMMOD), vol. 2, no. 3, pp. 1–27, 2024.
[58] Y. Chronis, H. Caminal, Y. Papakonstantinou, F. Özcan, and
A. Ailamaki, “Filtered vector search: State-of-the-art and research
opportunities,”Proceedings of the VLDB Endowment, vol. 18, no. 12,
pp. 5488–5492, 2025.
[59] T. R. Gruber, “A translation approach to portable ontology specifi-
cations,”Knowledge Acquisition, vol. 5, no. 2, pp. 199–220, 1993.
[60] A. Poggi, D. Lembo, D. Calvanese, G. De Giacomo, M. Lenzerini,
and R. Rosati, “Linking data to ontologies,”Journal on Data
Semantics, vol. 10, pp. 133–173, 2008.
[61] D. Calvanese, B. Cogrel, S. Komla-Ebri, R. Kontchakov, D. Lanti,
M. Rezk, M. Rodriguez-Muro, and G. Xiao, “Ontop: Answering
SPARQL queries over relational databases,”Semantic Web, vol. 8,

IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING 15
no. 3, pp. 471–487, 2017.
[62] E. Meijer, B. Beckman, and G. M. Bierman, “LINQ: Reconciling
object, relations and XML in the .NET framework,” inProceedings
of the 2006 ACM SIGMOD International Conference on Management of
Data, 2006, p. 706.
[63] C. Saito and A. Igarashi, “Self type constructors,” inProceedings of
the 24th ACM SIGPLAN Conference on Object-Oriented Programming
Systems, Languages, and Applications (OOPSLA), 2009, pp. 263–282.
[64] G. Poesia, O. Polozov, V . Le, A. Tiwari, G. Soares, C. Meek, and
S. Gulwani, “Synchromesh: Reliable code generation from pre-
trained language models,” inInternational Conference on Learning
Representations (ICLR), 2022.
[65] S. Robertson and H. Zaragoza, “The probabilistic relevance frame-
work: BM25 and beyond,”Foundations and Trends in Information
Retrieval, vol. 3, no. 4, pp. 333–389, 2009.
[66] J. Carbonell and J. Goldstein, “The use of MMR, diversity-based
reranking for reordering documents and producing summaries,” in
Proceedings of the 21st Annual International ACM SIGIR Conference on
Research and Development in Information Retrieval, 1998, pp. 335–336.
[67] G. V . Cormack, C. L. A. Clarke, and S. Buettcher, “Reciprocal
rank fusion outperforms condorcet and individual rank learning
methods,” inProceedings of the 32nd International ACM SIGIR
Conference on Research and Development in Information Retrieval, 2009,
pp. 758–759.
Qunhui Zhangis a Ph.D. candidate in the School of Software at Shang-
hai Jiao Tong University, Shanghai, China. His research interests include
executable ontologies, type-safe relational–vector query processing,
multi-hop retrieval-augmented generation, and programming language
support for database-backed AI systems.