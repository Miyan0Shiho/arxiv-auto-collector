# Living, Governed Agent Memory in PostgreSQL (post-graph-rag) - Continuous-Time Decaying Signals, Concept Overlays, and Self-Auditing Ontologies

**Authors**: Chandan Rajah

**Published**: 2026-12-08 23:36:31

**PDF URL**: [https://arxiv.org/pdf/2612.14093v1](https://arxiv.org/pdf/2612.14093v1)

## Abstract
Long-lived agent memory fails after indexing, not only during retrieval: sources go stale or get retracted, shared entities bridge conflicting eras, flat entity graphs lose thematic structure, and schemas drift unchecked. Destructive overwrites erase historical recall, while SQL DELETE breaks least-privilege audit databases.
  post-graph-rag (v1.23-v1.27) adds three strictly additive lifecycle layers inside one PostgreSQL database. Continuous-time Signals store unbounded latent direct and propagated accumulators with exact half-life decay, bounded tanh readout, bi-temporal and hub-safe ripples, and zero-residual retraction. A three-layer Concept overlay builds acyclic taxonomic DAGs and risk-tiered self-auditing ontologies. UPDATE-only tombstoning and batched provenance enforce least-privilege governance.
  Across seven paired PostgreSQL 18 suites (frontier gemini-3.6-flash with an independent three-judge panel plus local models), we isolate each mechanism on fixed graphs. On all 78 LongMemEval knowledge-update instances, relation signals reach 97.44 percent accuracy with 100 percent rank neutrality, while hard chunk filtering reveals a destructive-overwrite cliff on historical/comparative queries (100.0 percent to 28.6 percent, McNemar p = 0.0020). Across five Boeing 10-K filings, naive retraction poisons 63.9 percent of shared hubs and cuts relations by 91.0 percent; hub-safe protection spares 36/36 hubs, and pre-top-k UPDATE-only tombstoning reaches 100.0 percent unanimous accuracy with 1.0000 provenance accuracy and zero deletes. Concept overlays add +12.5 points on thematic synthesis (64.9 percent blind pairwise win rate) with 100 percent dossier suppression, safe-tier ontology promotion flags 12 signature violations, and six-partition retrieval sustains 14.62 QPS with 0.0 percent leakage.
  Code: https://github.com/crajah/post-graph-rag, https://github.com/crajah/post-graph

## Full Text


<!-- PDF content starts -->

Living, Governed Agent Memory in PostgreSQL:
Continuous-Time Decaying Signals, Concept Overlays,
and Self-Auditing Ontologies
Chandan Rajah∗
Independent Researcher
Long-lived agent memory fails after indexing, not only during retrieval: sources go stale
or get retracted, shared entities bridge conflicting eras, flat entity graphs lose thematic
structure, and schemas drift unchecked. Destructive overwrites erase historical recall, while
SQL DELETE breaks least-privilege audit databases.
post-graph-rag (v1.23–v1.27) adds three strictly additive lifecycle layers inside one
PostgreSQL database. Continuous-time Signals store unbounded latent direct and prop-
agated accumulators with exact half-life decay, bounded tanh readout, bi-temporal and
hub-safe ripples, and zero-residual retraction. A three-layer Concept overlay builds acyclic
taxonomic DAGs and risk-tiered self-auditing ontologies. UPDATE-only tombstoning and
batched provenance enforce least-privilege governance.
Across seven paired PostgreSQL 18 suites (frontier gemini-3.6-flash with an indepen-
dent three-judge panel plus local models), we isolate each mechanism on fixed graphs. On
all 78 LongMemEval knowledge-update instances, relation signals reach 97.44% accuracy
with 100% rank neutrality, while hard chunk filtering reveals a destructive-overwrite cliff
on historical/comparative queries (100.0% to 28.6%, McNemar p = 0.0020). Across five
Boeing 10-K filings, naive retraction poisons 63.9% of shared hubs and cuts relations by
91.0%; hub-safe protection spares 36/36 hubs, and pre-top-k UPDATE-only tombstoning
reaches 100.0% unanimous accuracy with 1.0000 provenance accuracy and zero deletes.
Concept overlays add +12.5 points on thematic synthesis (64.9% blind pairwise win rate)
with 100% dossier suppression, safe-tier ontology promotion flags 12 signature violations,
and six-partition retrieval sustains 14.62 QPS with 0.0% leakage.
Code.post-graph-rag is the engine; post-graph is the PostgreSQL graph layer it
builds on. Both are Apache 2.0 licensed and on PyPI.
1 Introduction
In our companion paper (Rajah, 2026), we described the core architecture of post-graph-rag (v1.3–
v1.22): a single-store PostgreSQL Graph RAG engine combining pgvector approximate nearest-
neighbour search (pgvector, 2024; Malkov and Yashunin, 2020), fail-closed extraction validation,
bi-temporal relation supersession driven by document order, three-channel hybrid retrieval with
validity-grounded synthesis, and an optional multi-step agentic_query() search loop. That work
established strong end-to-end retrieval accuracy across LongMemEval (94.0%), full 10-conversation
LoCoMo (91.39% across all five categories over 1,986 questions), and ECT-QA (0.807).
However, production agent memory does not stop at initial ingestion and question answering. Once
an agent memory graph operates continuously across months of evolving filings, conversations,
∗chandan.rajah@gmail.com
arXiv:2612.14093v1  [cs.AI]  8 Dec 2026

Living, Governed Agent Memory in PostgreSQL
architectural decisions, or multi-tenant workspaces, four post-indexing lifecycle failures dominate
operational correctness:
1. Continuous-time relevance and trust drift.Facts extracted from a corpus do not remain equally
trustworthy, salient, or operationally relevant forever. Static vector similarity treats a newly corrob-
orated alert and an outdated speculative note identically. Yet naive score mutation or background
cron-driven decay introduces write amplification, loses reversibility, and breaks determinism when a
deployment inspects or retracts an earlier judgement.
2. Source contamination, cross-era hub bleed, and destructive retraction.When an upstream
document is superseded, discredited, or recalled (for example, four older SEC Form 10-K filings
beside a current FY2024 filing), two opposite failure modes appear. Deleting or overwriting old
rows destroys audit trails, breaks least-privilege PostgreSQL roles that intentionally prohibit SQL
DELETE , and catastrophically degrades historical or comparative questions that legitimately ask what
held previously. Conversely, propagating a negative source signal blindly across doc_mentions
poisons high-degree cross-era hub entities (such as Boeing Commercial Airplanes orBoeing
737 MAX ) that are still actively corroborated by current filings, collapsing graph traversal across the
entire workspace.
3. Thematic fragmentation and historical dossier leakage.Entity-level graphs excel at concrete
multi-hop linkage, and Leiden communities (Traag et al., 2019) capture structural density, but neither
provides explicit domain abstractions with canonical inclusion/exclusion boundaries ( scope_in /
scope_out ), acyclic taxonomic inheritance ( is_a ,part_of ), or cross-cutting conceptual dossiers.
Moreover, if an LLM synthesises a rich dossier for a concept across five years of filings, injecting
that dossier blindly into a point-in-time historical query ( as_of="2006" ) leaks future events (such
as 2024 safety groundings) straight into the synthesis prompt.
4. Unaudited schema drift.Even with extraction-time validation, open-ended corpora accumulate
overloaded predicates, inverted triples, synonym sprawl, and incomplete entity descriptions. Au-
tomatically rewriting a production graph via unconstrained LLM schema edits is unsafe, whereas
leaving the ontology unmonitored allows structural defects to compound silently.
This paper presents the living, governed memory extensions introduced in post-graph-rag v1.23.0–
v1.27.0 and post-graph v1.19.0–v1.20.0. Our unifying architectural principle is toseparate
non-destructive PostgreSQL storage from reversible, query-time lifecycle governance. Every
layer lives strictly inside the same PostgreSQL database ( schema_per_realm=True with two-level
realm/space isolation), preserves full auditability with zero destructive mutations, and degrades
gracefully to strict identity when disabled.
Our specific contributions are:
1.Continuous-Time Decaying Signals (Section 4):First-class named signal channels stored as
compact JSONB latent accumulators ( direct_z ,propagated_z ) with exact continuous-time ex-
ponential half-life decay evaluated at read and write time in SQL, bounded tanh /softsign /clamp
readout, bi-temporal/dormancy/space-safe ripple propagation, negation sign-inversion semantics,
built-in cross-era hub protection ( exclude_shared_hubs=True ), exact0.000000 -residual re-
traction, read-time cold-start inference, and an opt-in auto_demote_superseded_signals
bridge.
2.Three-Layer Semantic Concept Overlay and Self-Auditing Ontology (Section 5):An additive
concepts layer separating timeless definitions, zero-LLM deterministic telemetry, and opt-in
evidence-cited dossiers over an acyclic concept_hierarchy DAG with mandatory historical
dossier suppression under as_of /as_believed_at ; paired with a three-tier ( low/medium /high )
ontology discovery, dry-run reconciliation preview, versioned persistence ( ontology_specs ),
and structural+semantic auditing loop.
3.Least-Privilege Governance and Agent Tooling (Section 6):Strictly UPDATE -only
tombstone_document() (zero SQL DELETE s) with pre- top_kpgvector exclusion, two-query
batchedsource_doc_keys provenance, normalised cosine similarity, explicit doc_key content-
hash deduplication, and a 22-tool Model Context Protocol (MCP) server ( post-graph-rag-mcp ).
2

Living, Governed Agent Memory in PostgreSQL
4.Paired, Seven-Suite Empirical Evaluation (Section 7):Controlled evaluations on fixed Post-
greSQL 18 graphs combining frontier google/gemini-3.6-flash (graded by an independent
three-judge majority panel excluding Gemini) with local zero-cost suites. Alongside positive gains,
we report three critical negative and mechanistic findings: (i) the destructive-overwrite cliff on
historical/comparative LongMemEval queries (100.0% down to 28.6%, McNemar p= 0.0020 ),
(ii) the failure mode of passive auto-salience on topic-shuffled frontier benchmarks ( −0.5 pts
across 1,157 LoCoMo QAs despite +4.5 pts on local 8B), and (iii) residual unfiltered entity-vertex
exposure (32.5%) uncovered by forensic bi-temporal leakage instrumentation.
As in Rajah (2026), we are explicit about scope: every number reported traces verbatim to repro-
ducible harnesses in post-graph-rag/evaluation/ , and Section 8 bounds what single-run corpus
ablations and benchmark subsets support.
2 Related Work
Long-horizon agent memory and temporal knowledge graphs.Agent memory systems have
moved rapidly from sliding-window buffers and flat vector logs (Packer et al., 2023) toward structured
episodic and semantic graphs. GraphRAG (Edge et al., 2024) and LightRAG (Guo et al., 2024) pair
entity extraction with community summaries or dual-level keyword retrieval, RAPTOR (Sarthi et al.,
2024) constructs recursive abstractive trees without an explicit graph, and HippoRAG (Gutiérrez
et al., 2024) together with HippoRAG 2 (Gutiérrez et al., 2025) run personalised PageRank over
passage-linked graphs for non-parametric continual learning. For conversational and streaming
agents, Mem0 (Chhikara et al., 2025), A-MEM (Xu et al., 2025), Zep/Graphiti (Rasmussen et al.,
2025), TG-RAG (Han et al., 2025), and selective-forgetting graph architectures (Rusu et al., 2026)
introduce dynamic note linking, bi-level temporal hierarchies, or bi-temporal edge invalidation. A
recurring tension across these systems is how conflicting updates are handled: destructive in-place
consolidation (common in LLM-driven memory-editing pipelines that overwrite or prune prior facts)
removes stale passages for current-state questions but silently breaks historical, comparative, and
cumulative queries. Our paired 78-instance LongMemEval ablation (Section 7.2) quantifies this trade-
off directly on identical graphs and motivates separating non-destructive storage from query-time
opt-in governance.
Continuous-time decay and spreading activation.Cognitive architectures such as ACT-R (An-
derson et al., 2004) model memory activation as a decaying function of access history, and classical
spreading-activation networks (Collins and Loftus, 1975) propagate salience across semantic links.
Recent LLM agent frameworks adapt these ideas directly: Generative Agents (Park et al., 2023)
combine recency decay, importance, and relevance over flat reflection streams; MemoryBank (Zhong
et al., 2024) schedules memory reinforcement and decay using an Ebbinghaus forgetting curve; and
SYNAPSE (Jiang et al., 2026) unifies episodic-semantic agent memory through spreading activation
with lateral inhibition and temporal decay. Our Signals layer differs in four database-engineering
respects: we store unbounded additive latent accumulators ( direct_z ,propagated_z ) inside
PostgreSQL JSONB so exponential half-life decay evaluates lazily in SQL with zero background
sweeps; we gate propagation strictly on bi-temporal edge validity and dormancy; we enforce polar-
ity sign-inversion on negated edges per channel; and we provide built-in cross-era hub protection
(exclude_shared_hubs=True ) alongside exact algebraic cancellation ( 0.000000 residual) upon
retraction.
Concept taxonomies, ontology induction, and graph auditing.Formal Semantic Web stacks
enforce constraints through OWL/RDFS and SHACL shapes (Knublauch and Kontokostas, 2017),
whereas LLM knowledge-graph pipelines (Trajanoska et al., 2023; Zhu et al., 2024) typically ex-
tract schemaless triples. Recent work bridges open extraction and schema induction: LLMs4OL
(Babaei Giglou et al., 2023) benchmarks LLM term typing, taxonomy discovery, and non-taxonomic
relation learning; EDC (Zhang and Soh, 2024) introduces a three-phase extract-define-canonicalize
pipeline to align open triples with a target schema; and AutoSchemaKG (Bai et al., 2025) dynamically
induces entity, event, and concept schemas at web scale. In production agent memory, however,
fully autonomous schema mutation risks silently corrupting live graphs. We complement dynamic
induction with an explicit three-layer Concept overlay (separating timeless definitions, deterministic
telemetry, and historical-safe dossiers over an acyclic DAG), partition discovered ontology proposals
3

Living, Governed Agent Memory in PostgreSQL
Single PostgreSQL 18 Database  (post-graph, pgvector HNSW, schema_per_realm=True, realm/space isolation)
Layer 4: Least-Privilege Governance & Agent Surface (v1.27)
UPDATE-only tombstone_document() (zero SQL DELETE; pre-top_k exclusion)  |  Batched source_doc_keys (2 queries)
Normalized cosine similarity (1 - distance)  |  post-graph-rag-mcp: 22 tools, 6 resources, 3 prompts (stdio / HTTP)
Layer 3: Concepts & Ontology (v1.23-v1.24)
Three-layer concepts: schema, telemetry, dossiers
Acyclic concept_hierarchy DAG (is_a / part_of)
Versioned ontology_specs (history=True)
Risk-tiered discover -> apply(low) -> audit
Historical as_of / as_believed_at suppressionLayer 2: Decaying Signals (v1.25-v1.26)
JSONB signals (direct_z, propagated_z) + specs
Exact half-life decay 2^(-dt/H) & tanh readout
Bi-temporal, dormant, space & hub-safe ripples
Exact 0.000000 retraction & cold-start inference
Opt-in auto_demote_superseded_signals bridge
Layer 1: Base Bi-Temporal Graph RAG Substrate (Paper #1, v1.3-v1.22)
Vertices: documents (HNSW), entities (canonical + aliases), communities (Leiden hierarchy)
Edges: bi-temporal relations (valid_from/to, t_created/expired, superseded_by, negated), doc_mentions
Three-channel hybrid retrieval + validity-grounded synthesis + multi-step agentic_query()auto-demote
bridge
Figure 1: Layered architecture of living, governed agent memory inside one PostgreSQL 18 database. Layers 2
through 4 are strictly additive over the Paper #1 bi-temporal substrate (Layer 1): disabling signals, concepts, or
ontology imposes zero schema breakage and exact 100% retrieval rank neutrality.
into explicit risk tiers ( low,medium ,high ) with exact dry-run reconciliation previews, and persist
versionedontology_specsfor continuous structural and semantic self-auditing.
Database-native provenance, bi-temporal governance, and agent protocols.Bi-temporal data
management separating valid time from transaction (belief) time is well established in relational
database theory (Jensen and Snodgrass, 1999), as is the distinction between why-provenance
and where-provenance for tracing query outputs back to source records (Buneman et al., 2001).
Co-locating pgvector indexes (pgvector, 2024), graph tables (Apache AGE, 2024), signals,
concept overlays, and versioned ontologies in a single PostgreSQL database with per-realm
schemas (schema_per_realm=True ) allowsUPDATE -only tombstoning, batched where-provenance
(source_doc_keys ), and multi-tenant isolation to inherit standard ACID transactions and least-
privilege SQL grants. Exposing these governance operations via the Model Context Protocol (An-
thropic, 2024) gives autonomous agents a uniform JSON-RPC interface over tools, resources, and
prompts.
3 Single-PostgreSQL Living Memory Data Model
Figure 1 illustrates how the v1.23–v1.27 extensions layer cleanly over the base bi-temporal
Graph RAG substrate inside one PostgreSQL 18 database managed through post-graph
(schema_per_realm=True, two-levelrealm/spacepartitioning).
Table 1 enumerates the tables provisioned per realm. Base vertices ( documents ,entities ,
communities ) and the additive concepts vertex table each carry a vector(d) column in-
dexed with pgvector HNSW and an optional JSONB signals column. Overlay edge tables
(concept_hierarchy ,concept_associations ,entity_concepts ,relation_concepts ,
community_concepts ) are deliberately lean ( temporal_keys=() ,history=False ) so foreign
keys cascade automatically on endpoint cleanup while avoiding redundant shadow-table overhead.
Conversely, ontology_specs enableshistory=True so every promoted ontology version is pre-
served automatically. All signal specifications persist in _pg_signal_specs within the same realm.
4

Living, Governed Agent Memory in PostgreSQL
Table 1: PostgreSQL tables provisioned per realm across the base substrate (Paper #1) and the v1.23–v1.27
living-memory overlays. Every table is partitioned byrealmandspaceviapost-graph.
Layer Table Kind Vec / Sig Role
Base (v1.3)documentsVertex HNSW /
JSONBChunk text,doc_key,
content_hash,
tombstoned
Base (v1.3)entitiesVertex HNSW /
JSONBCanonical entities, aliases,
dormant_since
Base (v1.3)communitiesVertex HNSW /
JSONBHierarchical Leiden
summaries
Base (v1.3)relationsEdge HNSW /
JSONBBi-temporal triples
(valid_from/to,
t_created/expired,
superseded_by,
negated)
Base (v1.3)doc_mentionsEdge None / None Chunk-to-entity provenance
links
Base (v1.3)community_members/childrenEdge None / None Community membership
and hierarchy
Concepts (v1.23)conceptsVertex HNSW /
JSONBThree-layer concepts
(depth,origin,kind,
dirty)
Concepts (v1.23)concept_hierarchyEdge None /
JSONBAcyclic taxonomic DAG
(is_a,part_of)
Concepts (v1.23)concept_associationsEdge None /
JSONBLateral links (depends_on,
contrasts_with,
relates_to)
Concepts (v1.23)entity_conceptsEdge None /
JSONBEntity grounding
(instance_of,
exemplifies,
implements)
Concepts (v1.23)relation_/community_conceptsEdge None / None Claim
(supports/contradicts)
and community bridges
Ontology (v1.24)ontology_specsVertex None / None Versioned promoted rules
(history=True)
Signals (v1.25)_pg_signal_specsMeta None / None PersistedSignalSpecand
RipplePolicydefinitions
4 Continuous-Time Decaying Signals
4.1 Unbounded Latent Accumulators and Exact Continuous-Time Decay
A naive way to attach trust or salience scores to graph nodes is to store a bounded scalar s∈[−1,1]
and run a periodic background job that multiplies every row by a decay constant. That design fails
three ways in a transactional database: periodic full-table rewrites cause write amplification, clamping
loses commutativity and prevents exact retraction after saturation, and direct assertions become
indistinguishable from neighbour-propagated influence.
post-graph (post_graph/signals.py ) resolves all three by storing, per named channel cinside
a row’s JSONB signals map, two unbounded latent accumulators (zd, zp)(direct and propagated),
a UTC timestamp t0=updated_at , a self-describing half-life H∈(0,∞)∪ {None} , and a
squash function σ∈ {tanh,softsign,clamp} . At any evaluation or write instant t≥t 0, the exact
continuous-time exponential decay factor is:
λ(t0, t;H) =⎧
⎨
⎩1ifH=None ort≤t 0,
0if(t−t 0)/H≥1000,
2−(t−t 0)/Hotherwise.(1)
5

Living, Governed Agent Memory in PostgreSQL
Upon applying an additive impulse (∆d,∆p)at time t, both latent accumulators decay atomically in
SQL (sql_atomic_signal_jsonb_expr) before adding the impulse:
zd(t) =z d(t0)·λ(t 0, t;H) + ∆ d, z p(t) =z p(t0)·λ(t 0, t;H) + ∆ p,(2)
and the bounded readout in[−1,1]evaluated at query time (sql_signal_value_expr) is:
s(t) =σ(︁
zd(t) +z p(t))︁
,wheretanh(z) =e2z−1
e2z+ 1(clamped to±1for|z|>20). (3)
Because exponential decay distributes over addition ( λ(t1, t2)λ(t 0, t1) =λ(t 0, t2)), lazy evaluation
at read/write time is mathematically identical to continuous background decay with zero cron jobs
andO(1) JSONB storage per active channel. Setting a bounded target value v∈[−1,1] maps back
to latent space via σ−1(clamping smooth endpoints to ±(1−10−6)so latent accumulators remain
finite).
4.2 Bi-Temporal, Dormant, Space-Safe, and Polarity-Aware Ripples
When an impulse ∆dis emitted on an origin vertex (entity, concept, or document chunk),
_compute_vertex_wave() propagates attenuated impulses into propagated_z of neighbouring
vertices up to max_hops (default 2) and max_targets (default 250 in RAG policies), pruning
steps whose |impulse|<min_magnitude (default 0.01). Aforbidden_origins set guaran-
tees zero self-echo back to the origin. Two wave-aggregation modes are supported: strongest-
path Dijkstra expansion ( path_aggregation="max" , default) and cycle-free simple-path diffusion
(path_aggregation="sum").
For a candidate hop htraversing edge efrom vertex uto vertex v, the RAG attenuation metric
(make_rag_attenuation_metric()) computes:
α(u, e, v, h) =⎧
⎨
⎩0ifeis expired, superseded, or dormant,
0ifvis dormant, oru/vis excluded,
γ·˜w(e)·p(e)·c(u, v)·d(u)otherwise,(4)
where γ=hop_decay∈(0,1] ,˜w(e)∈(0,1] normalises edge affinity (either confidence
∈[0,1] on concept links or min(1,weight/10) on extracted relations, or a live edge_signal ),
c(u, v) = cos(e u,ev)whenuse_embedding_similarity=True (else1), and d(u) = deg(u)−1/2
whendegree_damping=True (else1). Crucially, scope="space" (the default) restricts neighbour
fetches strictly to the origin tenant partition so shared entity names in sibling spaces or foreign realms
receive zero ripple.
Polarity on explicitly negated relations ( payload.negated=True ) is controlled per channel by
allow_sign_inversion:
p(e) =⎧
⎨
⎩−1ife.negatedandallow_sign_inversion=True,
0ife.negatedandallow_sign_inversion=False,
+1otherwise.(5)
Table 2 summarises the three built-in overridable RAG channels. On trust andrelevance , a
negated relation flips sign (distrusting a claim connected via a denial propagates opposite polarity); on
salience ,allow_sign_inversion=False blocks propagation across denials rather than creating
negative recency.
4.3 Hub-Safe Source Retraction, Exact Cancellation, and Cold-Start Inference
Cross-era hub bleed and exclude_shared_hubs=True .Source-level signals
(emit_source_signal(doc_key_or_source, channel, delta, propagate=True) ) apply
an impulse to every chunk of a document and ripple across doc_mentions into entities mentioned
by that source. On multi-year corpora, however, high-degree domain hubs (such as Boeing
Commercial Airplanes orBoeing 737 MAX ) appear in both obsolete filings and the current
authoritative filing. Naively propagating negative trust from obsolete chunks into shared hubs
drives those hubs toward −1.0 , severing graph traversal for live queries (Section 7.3). Setting
exclude_shared_hubs=True queriesdoc_mentions to identify every entity mentioned by at
least one other active (non-tombstoned) document chunk in the same scope and wraps the active
RipplePolicy non-mutably via with_excluded_entity_ids() , blocking propagation into or
out of shared hubs while still demoting every sole-source entity exclusive to the retracted filing.
6

Living, Governed Agent Memory in PostgreSQL
Table 2: Built-in overridable RAG signal channels defined in post_graph_rag/signals.py . Callers may
register and persist arbitrary custom channels in_pg_signal_specs.
Channel Half-Lifehop_decayDegree Damp Sign Invert Intended Memory Role
trust90 days 0.5 Yes Yes Verification, factual confidence, and
supersession auto-demotion
salience14 days 0.6 Yes No Recency and passive retrieval-access
activation
relevance30 days 0.5 Yes Yes Task-scoped usefulness feedback across
sessions
Exact algebraic retraction.Because direct_z andpropagated_z are unbounded and decay
identically under Eq. (1), calling clear_vertex_signal() orclear_source_signal() com-
putes the exact decayed negative delta ∆clear=−z d(t)and ripples the exact negated wave through
the same policy, restoring both origin and affected neighbours to 0.000000 residual without disturbing
any independent signals emitted from other origins.
Retrieval modulation, cold-start inference, and supersession bridge.During query_data() ,
whenenable_signals=True and a channel cis active with weight w∈[0,1] , positive retrieval
scores (chunks, entities, relations, and concepts) are modulated multiplicatively:
r′(x) =r(x)·(︁
1 +w·s c(x, t))︁
.(6)
When sc(x, t) = 0 orw= 0 , Eq. (6) equals r(x) identically, guaranteeing strict zero-signal rank
neutrality. Callers may additionally pass an opt-in query-time floor min_signal∈[−1,1] to exclude
items with strongly negative signals, and include_signals_in_context=True appends compact
tags such as [signals: trust=+0.82] to retrieved prompt items. For newly ingested entities
that have never received a direct signal, infer_vertex_signal() reverses the ripple direction on
read, pulling attenuated direct_z values from active neighbours without mutating storage. Finally,
enablingauto_demote_superseded_signals=True bridges bi-temporal supersession (Paper #1)
to the Signals layer: whenever a functional predicate or exclusive predicate group closes an older
relation edge, the store automatically emits a non-propagating trust impulse ( ∆ =−0.75 , yielding
tanh(−0.75) =−0.635149 ) directly on the superseded edge while leaving the winning edge and
endpoint entities untouched.
5 Semantic Concept Overlay and Self-Auditing Ontologies
5.1 Three-Layer Semantic Concepts and Acyclic DAG Construction
Leiden communities (Traag et al., 2019) partition an entity graph by structural modularity, which
is useful for broad corpus summaries but lacks stable domain semantics: community boundaries
shift whenever new documents are indexed, and two thematically identical entities in disconnected
components never land in the same cluster. post-graph-rag v1.23.0 introduces a strictly additive
conceptsoverlay organised into three clean layers on eachConceptvertex:
1.Timeless semantic schema:canonical name ,aliases ,kind (taxonomic ,thematic ,
mechanism ,risk ,metric ,principle ), domain definition , explicit scope_in and
scope_out boundaries, and a locked flag protecting user-seeded concepts ( seed_concepts() )
from automatic renaming or merge-away.
2.Deterministic zero-LLM telemetry ( ConceptTelemetry ):entity count, active/negated/su-
perseded relation counts, community count, document count, earliest/latest validity dates, and
structural salience computed deterministically from linked edges.
3.Opt-in evidence-grounded dossiers ( ConceptDossier ):synthesised when
build_concepts(synthesize_dossiers=True) is enabled, containing a corpus-grounded
summary ,key_claims citing concrete entity/relation IDs, explicit tensions pairing supporting
and contradicting IDs, and a temporal_evolution narrative tracing validity and supersession
shifts.
7

Living, Governed Agent Memory in PostgreSQL
Induction ( build_concepts() ) runs in three stages. First, cluster_by_embedding() per-
forms deterministic greedy centroid clustering (default cosine threshold 0.72, max cluster size
16) over entities and relations sorted canonically by kind, name, and ID, grouping semantically
related items even when they never co-occurred in one document or community. Second, an
LLM (role="concept" ) induces generalisable concepts (reusing locked/existing concepts when-
everscope_in matches), grounds entities ( instance_of ,exemplifies ,implements ) and rela-
tions (supports ,contradicts ) with calibrated confidence, and proposes inter-concept edges.
Third, hierarchical edges ( is_a ,part_of ) are written into concept_hierarchy under cycle
enforcement ( CyclicReferenceError rejection, guaranteeing a strict DAG verifiable by Kahn
topological sort), while lateral edges ( depends_on ,contrasts_with ,relates_to ) populate
concept_associations , andcommunity_concepts bridges Leiden clusters to overlapping con-
cepts.
5.2 Point-in-Time Historical Dossier Suppression
Synthesised concept dossiers intentionally integrate evidence across the full temporal span of a
corpus (for instance, summarising Boeing’s aviation safety trajectory from FY2006 through the
FY2024 737-9 door-plug grounding). Consequently, injecting a pre-computed dossier during a point-
in-time historical query ( as_of="2006" oras_believed_at ) would leak post-cutoff knowledge
straight into the prompt. query_data() enforces a deterministic safety invariant: whenever either
as_of oras_believed_at is specified, all concept dossiers ( summary ,key_claims ,tensions ,
temporal_evolution ) are stripped from retrieved concept context, leaving only timeless concept
definitions and temporally filtered base relations and chunks. Section 7.5 empirically verifies 100%
dossier suppression while revealing an important secondary leakage vector in unfiltered entity-vertex
descriptions.
5.3 Risk-Tiered Ontology Discovery, Safe Promotion, and Self-Auditing
post-graph-rag v1.24.0 pairs the Concept overlay with a unified ontology lifecycle
(post_graph_rag/ontology.py) comprising three operations:
Discovery ( discover_ontology() ).Deterministic graph analysis computes predicate subject fan-
out, distinct subject counts, chronological replacement patterns, domain/range concept co-occurrence
matrices, entity/relation Jaccard overlap, vector dispersion for broad concepts, and outbound slot
fill rates. Targeted LLM verification ( role="concept" ) filters statistical candidates against domain
semantics (preventing naturally multi-valued predicates like works_with from being misclassified
as functional on small samples) and emits an OntologyProposal partitioned into three explicit risk
tiers:
•Low risk (non-mutating schema additions): predicate_signatures (domain concept →
predicate →range concept), expected ConceptSlot declarations (required/optional), and concept
disjointnessrules.
•Medium risk (taxonomic restructuring): concept_merges (never placing a locked=True
concept as the merge source) andconcept_splitsof overly broad concepts.
•High risk (graph-reconciling rules): functional_predicates ,predicate_aliases , and
exclusive_groups . Before promotion, _compute_reconciliation_preview() runs an exact
dry-run chronological simulation over active non-negated relations to report the exact edge IDs that
would be superseded.
Promotion ( apply_ontology() ).Callers promote proposals selec-
tively via allowed_risk_tiers (default safe tier ("low",) , matching
discover_ontology(auto_apply="safe") ). Accepted rules increment the monotonic
version counter and persist in the ontology_specs vertex table ( history=True ), ensuring new
GraphRAGclient instances reload the active specification automatically.
Self-Auditing ( audit_ontology() ).Deterministic checks validate every active relation against
promoted domain/range signatures (with taxonomic ancestor closure over concept_hierarchy ),
test grounded entities for missing required ConceptSlot predicates, check for disjointness
8

Living, Governed Agent Memory in PostgreSQL
violations, and compute a composite coverage_completeness score. Optional LLM analysis
(include_llm_analysis=True ) interprets structural findings, flags benign false positives, detects
semantic defects such as overloaded predicates or inverted triples, and generates prioritised follow-up
questions.
6 Least-Privilege Governance, Provenance, and Agent Surface
Enterprise deployments frequently run application agents under PostgreSQL roles granted SELECT ,
INSERT , andUPDATE , deliberately withholding DELETE to prevent accidental or prompt-injected data
destruction. Furthermore, regulated domains require exact document lineage on every retrieved entity
and relation so downstream auditors can trace every synthesised claim back to authoritative filings.
post-graph-ragv1.27.0 introduces four governance primitives:
UPDATE -onlytombstone_document() .Unlike hard deletion, tombstone_document(doc_key,
space=..., reason=...) executes strictly SELECT andUPDATE statements: (1) it patches match-
ing live chunks in documents withtombstoned=True ,tombstoned_at=<utc_iso> , and optional
tombstone_reason ; (2) it withdraws those chunk IDs from relations.payload->’sources’ ,
marking sole-source relations dormant; and (3) it refreshes dormancy on affected entities and con-
cepts by counting only non-tombstoned mentions. Crucially, unlike post-retrieval signal filtering
(which filtersafter pgvector returnstop_k candidates), tombstoned chunks are excluded inside
thepgvector SQLWHERE clausebefore LIMIT top_k . As Section 7.3 proves, pushing exclusion
pre-top_k multiplies live authoritative chunk recall by 2.64× on heavily contaminated corpora
while keeping 100% of historical rows intact in PostgreSQL and guaranteeing idempotent repeat
invocations.
Batched source_doc_keys provenance and normalised similarity.Passing
include_provenance=True toquery_data() resolves the sorted distinct list of non-tombstoned
doc_key values backing every returned entity and relation in exactly two batched SQL queries
(get_entity_source_doc_keys() andget_relation_source_doc_keys() ), avoiding N+ 1
lookups and respecting space isolation. When omitted ( include_provenance=False , default),
zero extra queries run. All vector-retrieved chunks and entities also expose raw cosine distance
alongside bounded similarity= 1−distance (exact to machine precision) for downstream
confidence gating. Explicit doc_key ingestion further supports content-hash deduplication:
unchanged documents return immediately without LLM or embedding calls, while modified
documents rotate chunks atomically under the same key.
Agent MCP surface ( post-graph-rag-mcp ).To expose living, governed memory di-
rectly to coding and research agents, post-graph-rag-mcp packages the full v1.27 lifecy-
cle over Model Context Protocol ( stdio andstreamable-http ) with 22 tools spanning
core memory ( remember ,recall ,recall_as_of ,trace_history ,ingest_documents ,
changes_since ,configure_memory_rules ,tombstone_document ), semantic con-
cepts (seed_concepts ,ground_to_concept ,build_concepts ,list_concepts ,
inspect_concept ,get_concept_hierarchy ), self-auditing ontology ( get_ontology ,
discover_ontology ,apply_ontology ,audit_ontology ), and continuous-time sig-
nals (emit_signal with entity/concept/relation/source targets and exclude_shared_hubs ,
clear_signal ,get_top_by_signal ,infer_signals ), alongside 6 read-only status resources
and 3 workflow prompts.
7 Empirical Evaluation
We evaluate every mechanism across seven real PostgreSQL 18
suites ( post-graph==1.19.0–1.20.0 , post-graph-rag==1.25.0–1.27.0 ,
schema_per_realm=True , zero raw SQL). Following the paired-ablation protocol estab-
lished in Rajah (2026), every multi-arm comparison freezes a single indexed PostgreSQL graph and
pre-extracted query keywords across arms so measured deltas isolate the mechanism rather than
re-indexing variance.
9

Living, Governed Agent Memory in PostgreSQL
Table 3: Overview of the seven empirical evaluation suites reported in Section 7. Local suites run at $0.00 API
cost via Ollama ( qwen3:8b /nomic-embed-text ); frontier suites use google/gemini-3.6-flash with an
independent 3-judge majority panel excluding Gemini.
# Benchmark / Corpus Model Spend Key Finding
1 Wikipedia 4-article core
signalsqwen3:8b$0.00 100% rank neutrality; 0.0 decay/retraction err; 76.2%
cold-start sign acc
2 LongMemEval KU
(78/78)g3.6-flash$4.01 97.44% rel-only; 78/78 neutral; hard filter drops
hist/comp 100%→28.6% (p=0.002)
3Boeing 5 ×10-K (20 Qs,
4 arms)g3.6-flash$2.69 Naive bleed poisons 63.9% hubs (-91% rels); hub-safe
36/36; tombstone 100% (2.64×live)
4 LoCoMo salience (44 /
1,157 Qs)qwen3/g3.6$24.57 Local +4.5 pts (72.7%→77.3%); frontier−0.5pts
(86.5%→86.0%, Adv +1.5 pts)
5 v1.27 provenance &
tombstonenomic-emb$0.00 5/5 PASS; 1.0000 P/R provenance; 0.00e+00 cosine err;
0.63 ms dedup; 0 mirror leak
6 Multi-tenant 6-partition
stressnomic-emb$0.00 14.62 QPS; 0.0% tenant leak; 100% R@5; 0.000000
residual across 465 vertices
7 Boeing 5×10-K
Concepts/Ont.g3.6-flash$1.67 +12.5 pts (87.5%, 64.9% pair win); 100% dossier
suppress; 12 sig violations; 0.0 auto-demote
For all frontier cloud suites (Suites 2, 3, 4b, and 7), extraction and answer syn-
thesis use google/gemini-3.6-flash (unlimited context tokens, full reasoning) with
google/gemini-embedding-001 (1536-d) and openai/gpt-oss-120b auxiliary keyword extrac-
tion via OpenRouter/LiteLLM. Every answer is graded by an independent three-judge majority panel
(openai/gpt-oss-120b ,deepseek/deepseek-v4.1-flash-1017 ,qwen/qwen3.8-flash )
that strictly excludes the answering model family. Table 3 summarises all seven suites and ex-
act API spend.
7.1 Suite 1: Core Signal Invariants, Continuous-Time Decay, and Cold-Start Inference
Over four Wikipedia articles ( Ada Lovelace ,Charles Babbage ,Analytical Engine ,
Difference Engine ; 47 entities, 58 relations; local Ollama qwen3:8b +nomic-embed-text ,
$0.00 cost), all five core signal invariants passed:
•Zero-signal neutrality:With enable_signals=True and no emitted signals, retrieved entity
and relation rankings matched baseline identically (100% entity order, 100% relation order, median
latency overhead−54.2ms within noise).
•Monotonic ripple, bi-temporal/space safety, and retraction:Emitting a seed signal on
Analytical engine (degree 10) updated 28 targets with strict monotonic attenuation: hop-
00.7616> hop-1 mean 0.4621 (n= 9 )>hop-2 mean 0.2449 (n= 19 ). Leakage
across bi-temporally expired relations was 0.0; leakage into an isolated sibling space was 0;
clear_entity_signal()restored all 28 targets with maximum residual0.0.
•Exact continuous-time decay:Auto-salience ( H= 14 days) on top entity Augusta Ada King,
Countess of Lovelace measured 0.6351 att0,0.3584 at+14 d (exact analytical tanh(z 0·
2−1) = 0.3584 ), and 0.0935 at+42 d (exact 0.0935 ), with maximum absolute error 0.000000
(Figure 5a).
•Cold-start inference:Holding out 35 unlabelled entities across two promoted/demoted clus-
ters yielded 60.0% neighbourhood inference coverage (21/35) and 76.2% sign accuracy (mean
+0.5357 on positive cluster members such as Lord Byron+0.5368 ,William King+0.5777 ,
andTuring-complete+0.5638).
7.2 Suite 2: Full 78/78 LongMemEvalknowledge-updatePaired Signals Ablation
To test whether signals improve knowledge-update resolution at scale without breaking non-
current questions, we indexed all 78knowledge-updateinstances from LongMemEval (Wu et al.,
2024) (oracle.json : 156 sessions, 156 chunks, 1,005 entities, 1,007 relations) into isolated per-
instance PostgreSQL realms and evaluated four paired arms over each frozen graph ( mode="mix" ,
top_k=14 , unlimited tokens, signal_channel="recency_trust" ,signal_weight=0.65 ,
10

Living, Governed Agent Memory in PostgreSQL
Table 4: Suite 2: Paired 4-arm ablation over all 78 LongMemEval knowledge-update instances
(google/gemini-3.6-flash , independent 3-judge majority panel, 98.40% unanimous 3/3 agreement). Exact
two-sided McNemarp-values compare each arm againstbaseline.
Arm All 78∆pStale Current (58) Hist/Comp (14) Abstain (6)
baseline75/78 (96.2%) – – 50.0% 56/58 (96.5%) 14/14 (100%) 5/6 (83.3%)
signals_neutral75/78 (96.2%) +0.0 1.000 50.0% 55/58 (94.8%) 14/14 (100%) 6/6 (100%)
relation_only
(v1.25)76/78 (97.4%) +1.31.000 50.0%57/58 (98.3%) 14/14 (100%)5/6 (83.3%)
full_chunk+rel
(v1.26)66/78 (84.6%)−11.50.0230.0%56/58 (96.5%)4/14 (28.6%) 6/6 (100%)
0 25 50 75 100
Percentage (%)Full Hard Floor
(v1.26, min=-0.2)Relation-Only
(v1.25)Signals Neutral
(78/78 rank match)Baseline
(signals o ff)
84.6%97.4%96.2%96.2%
0.0%50%50%50%(a) All 78 instances: accuracy vs. stale rate
3-Judge Accuracy Stale Chunk Rate0 25 50 75 100
3-Judge Accuracy (%)Abstention
(N = 6)Historical / Comp.
(N = 14)Current-State
(N = 58)
83.3%100.0%98.3%
83.3%100.0%96.5%
100.0%28.6%  (4/14, p=0.002)96.5%(b) Question-intent diagnostic slice (N = 78)
Relation-Only Baseline Full Hard Floor
Figure 2: Suite 2 (78/78 LongMemEval knowledge-update ): (a) Overall 4-arm accuracy against stale-session
chunk contamination, confirming 100.0% (78/78) exact rank neutrality across chunks, entities, and relations; (b)
Question-intent diagnostic slice revealing the destructive-overwrite cliff on historical/comparative questions
(100.0% down to 28.6%, McNemarp= 0.0020) when hard chunk suppression is applied unconditionally.
min_signal=-0.2 ; 312 graded answers, $4.0093 total spend). Older sessions received negative
recency_trustsignals while the newest session received positiverecency_trust.
The independent three-judge panel achieved98.40% unanimous 3/3 agreement
(307/312 answers; per-judge majority agreement: qwen/qwen3.8-flash 100.00%,
deepseek/deepseek-v4.1-flash-1017 99.36%, openai/gpt-oss-120b 99.04%). Ta-
ble 4 and Figure 2 present both the unfiltered 78-instance results and the diagnostic breakdown by
question intent.
Three findings stand out from Suite 2:
1.Exact zero-signal neutrality at scale:Comparing signals_neutral againstbaseline across
all 78 instances produced100.00% (78/78) identical orderingacross all three retrieval channels
(chunks 78/78, entities 78/78, relations 78/78); the single +1/−1 answer swap reflects non-zero
LLM sampling variance on identical prompts.
2.Relation-level ranking peak:Weighting relations with recency_trust while keeping histor-
ical chunks accessible ( signals_relation_only ) achieved the highest overall score (76/78,
97.44%), hitting 98.3% (57/58) on current-state updates and 100.0% (14/14) on historical/com-
parative questions.
3.The destructive-overwrite cliff (and small-model contrast):Applying hard chunk-level sup-
pression ( min_signal=-0.2 ) drove stale-session chunk contamination from 50.0% to0.00%
and raised abstention accuracy to100.0% (6/6), while holding current-state accuracy at 96.5%
(56/58). Yet on the 14 historical/comparative questions (e.g., “What was mypreviousper-
sonal best time for the charity 5K run?” or “Did I switch to more water?”), suppressing older
chunks collapsed accuracy from14/14 (100.0%) down to 4/14 (28.6%)(exact two-sided Mc-
Nemar p= 0.0020 ; head-to-head vs signals_relation_only−12.82 pts,p= 0.0063 ), plus
one cumulative counting question requiring both sessions. Contrasting this with our local Ol-
11

Living, Governed Agent Memory in PostgreSQL
Table 5: Suite 3: Paired 4-arm ablation over all five Boeing SEC 10-K filings (20 verbatim-verified FY2024
questions,google/gemini-3.6-flash, independent 3-judge majority panel).
Arm Accuracy Stale % Live FY24/Q Ents/Q Rels/Q Hubs/Q Poisoned Hubs
Arm 1: Baseline
(contaminated)19/20 (95%) 71.38% 3.85 8.00 280.3 3.20 0 / 36 (0%)
Arm 2: Naive ripple
(hub bleed)18/20 (90%) 0.00% 3.85 2.65 25.3 1.5023 / 36 (63.9%)
Arm 3: Hub-safe
(exclude_hubs)19/20 (95%) 0.00% 3.85 5.40 197.0 3.200 / 36 (0%)
Arm 4: Tombstoned
(zeroDELETE)20/20 (100%) 0.00% 10.15 8.0098.05.75 0 / 36 (0%)
0 50 100
Percentage (%)Arm 4: T ombstone
(zero DELETE)Arm 3: Hub-Safe
(exclude hubs)Arm 2: Naive Ripple
(hub bleed)Arm 1: Baseline
(contaminated)
100%95%90%95%
0%0%0%71.4%(a) Accuracy & stale rate
FY2024 Accuracy Stale Chunk Rate0 5 10
Chunks / query10.15 (2.64x)3.853.853.85(b) Live FY24 chunks
0 150 300
Avg surviving relations / query98  (5.75 hubs, 0 poisoned)197  (3.20 hubs, 0 poisoned)25  (1.50 hubs; 23 poisoned)280  (3.20 hubs)(c) Relations & shared-hub survival
Figure 3: Suite 3 (5 Boeing 10-K filings, 20 FY2024 questions): (a) FY2024 accuracy and stale chunk
contamination across all four paired arms; (b) Live FY2024 chunk recall per query, showing pre- top_k UPDATE -
only tombstoning multiplying live chunks by 2.64× (3.85→10.15 ) to reach 100.0% unanimous accuracy;
(c) Surviving relations and shared-hub counts per query, showing naive hub-bleed collateral damage in Arm 2
(23/36 hubs poisoned,−91.0%relations) eliminated completely byexclude_shared_hubs=Truein Arm 3.
lamaqwen3:8b 4-instance probe ( reports/signals_longmemeval_qwen3_8b.md ), where
hard chunk suppression boosted current-state accuracy from2/4 (50.0%) to 4/4 (100.0%, +50.0
pts), clarifies the exact role of chunk filtering: smaller models benefit sharply from removing
conflicting stale text on current-state queries, whereas unconditionally deleting or overwriting
history destroys retrospective reasoning. Making min_signal a non-destructive, query-time
opt-in resolves both regimes on the same store.
7.3 Suite 3: Multi-Year Boeing 10-K Hub-Bleed, Retraction Recovery, and Zero-DELETE
Tombstoning
To stress-test source governance on dense multi-year corporate disclosures, we indexed all five Boeing
SEC Form 10-K filings ( FY2006 ,FY2012 ,FY2018 ,FY2020 ,FY2024 ; 139,169 chars →73 chunks
atchunk_chars=2400 ,gleaning_passes=1 , 180 entities, 402 relations, 36 shared cross-era hubs
appearing in FY2024 and at least one stale filing). We authored 20 current-state FY2024 questions
(all 59 gold key phrases programmatically verified verbatim in 05_Boeing_10K_FY2024.txt ) and
ran four paired arms over the same frozen graph and frozen query keywords ( mode="mix" ,top_k=8 ,
unlimited context, $2.6915 total spend). Between Arms 2 →3 and Arms 3 →4 we retracted all source
signals via clear_source_signal() and audited residuals. Table 5 and Figure 3 summarise the
results.
Every governance mechanism behaves exactly as predicted mathematically:
•Quantifying naive hub bleed (Arm 2):Emitting negative source_trust across the four
stale filings with exclude_shared_hubs=False cleared stale chunks (71.38% →0.00%)
but poisoned23 of 36 (63.9%)shared cross-era hubs below the −0.2 retrieval floor (e.g.,
Boeing Shareholders−1.000000 ,Boeing Commercial Airplanes−1.000000 ,Boeing
12

Living, Governed Agent Memory in PostgreSQL
Defense, Space & Security−0.999329 ,Boeing KC-46 Tanker−0.999753 ,Boeing 737
MAX−0.986614 ). Surviving relations collapsed by91.0%( 280.3→25.3 /Q), shared hub-
s/Q fell by 53.1% ( 3.20→1.50 ), and answer accuracy dropped −5.0 pts to 18/20 (failing
q10_backlog_figures).
•Built-in hub protection and exact retraction (Arm 3):After retracting Arm 2 via
clear_source_signal() (verified max residual0.000000across all 73 document chunks and
180 entities), re-emitting with exclude_shared_hubs=True held all36/36 (100.0%)shared hubs
at exactly +0.000000 , restored shared hubs/Q to 3.20 and surviving relations to 197.0 /Q, kept
stale chunks at 0.00%, and recovered accuracy to 19/20 (95.0%).
•Why pre- top_k UPDATE -only tombstoning beats post- top_k filtering (Arm 4):Notice that
Arms 1, 2, and 3 all delivered only3.85live FY2024 chunks per query because stale chunks
still consumed slots inside pgvector ’s initialtop_k=8 retrieval before signal filtering ran. After
clearing Arm 3 signals (again0.000000residual) and soft-tombstoning the four stale filings via
tombstone_document() (59 chunks tombstoned across 4 calls in 258.6–441.5 ms each; repeat call
verified idempotent with all counts 0;73/73 document rows preserved with zero SQL DELETE s),
pre-top_k vector exclusion lifted live FY2024 chunks/Q by2.64 ×(3.85→10.15 ) and shared
hubs/Q to 5.75, unlocking the final missed question ( q16_spirit_aerosystems_acquisition )
to reach20/20 (100.0%) unanimous 3/3 accuracyacross all three independent judges. Batched
include_provenance=True achieved1.0000 accuracyacross every retrieved item (160/160
entities and 1,960/1,960 relations; 0 staledoc_keyleaks).
7.4 Suite 4: Paired Auto-Salience Across Model Scales on LoCoMo
Passive access-driven reinforcement ( auto_reinforce_salience=True , 14-day half-life) boosts
entities and relations as they are retrieved across queries. We tested it paired on official Snap Research
LoCoMo (Maharana et al., 2024) at two model scales:
•Local 8B ( qwen3:8b , Conv 0, 8 sessions, 57 entities, 52 relations, 44 QAs across all 5 categories,
$0.00):Baseline scored 32/44 (72.7%); enabling auto_reinforce_salience=True with context
tags rose+4.5 pts to 34/44 (77.3%, +4/ −2/=38), gaining on Multi-Hop ( 50%→60% ), Temporal
(60%→70%), and Single-Hop (90%→100%).
•Frontier gemini-3.6-flash (6 conversations, 156 sessions, 1,157 QAs ×2 arms = 2,314
answers, independent 3-judge majority agreement 96.2%–99.4%, $24.57):Baseline scored
1,001/1,157 (86.5%)across all 5 categories (84.0% Cat 1–4), whereas passive auto-salience scored
995/1,157 (86.0%, −0.5 pts, +22/ −28/=1,107; 82.8% Cat 1–4). Notably, Adversarial abstention
improved+1.5 pts( 94.8%→96.3% ,+7/−3 ), while Multi-Hop ( −1.7 pts) and Temporal ( −1.7
pts) edged down slightly.
This cross-scale contrast is an informative boundary condition: passive retrieval salience helps
capacity-constrained local models stay anchored on core conversational entities and aids adversarial
calibration, but on topic-shuffled benchmark evaluation where consecutive questions jump arbitrarily
across 30+ sessions (unlike temporally clustered human sessions), reinforcing entities from question
islightly perturbs ranking for unrelated question i+ 1 . Accordingly, auto_reinforce_salience
remains opt-in rather than default.
7.5 Suite 7: Semantic Concept Overlay, Historical Leakage Safety, and Self-Auditing
Ontology
We evaluated the full v1.23 Concept overlay, v1.24 Self-Auditing Ontology, and v1.26/v1.27 super-
session auto-demote bridge end-to-end on real chronological excerpts from all five Boeing 10-K
filings (FY2006 –FY2024 ; 16 chunks, 48 entities, 77 relations with 98.7% carrying explicit validity
intervals, 6 Leiden communities; $1.6670 total spend).
Part A1: Structural overlay telemetry.Seeding 5 locked domain concepts and running
build_concepts(synthesize_dossiers=True) produced30 active concepts(5/5 locked pre-
served + 25 induced, 7 alias merges), 3 hierarchy DAG edges ( is_a =1,part_of =2, max depth
1) with0 cycles verified by Kahn topological sort, 49 lateral associations ( relates_to =43,
depends_on =5,contrasts_with =1),47/48 (97.9%)entity grounding, 69 grounded relations, 29
13

Living, Governed Agent Memory in PostgreSQL
Table 6: Suite 7: End-to-end frontier evaluation of the Semantic Concept Overlay (Part A), Bi-Temporal Dossier
Suppression (Part A3), Self-Auditing Ontology (Part B1), and Supersession Auto-Demote Bridge (Part B2) over
five Boeing SEC 10-K filings (google/gemini-3.6-flash, independent 3-judge panel).
Part Metric Baseline / Before Treatment / After
A2: Synthesis
(N=16)3-judge accuracy (All / Cross-Era /
Thematic)75.0 / 71.4 / 77.8%87.5 / 85.7 / 88.9%
(+12.5)
A2: Pairwise (48
pairs)Panel majority / Consistent pair non-tie
win42.9% / 35.1%57.1% (8W/6L) /
64.9% (24W/13L)
A3: Point-in-Time Concept dossier suppression (as_of&
bi-temp)0/7 control (leaks
2024)77/77 (100.0%)
A3: Point-in-Time Bi-temp future rels / future chunks 80/116 (69.0%
valid-only)0/200 (0.0%) / 0/36
(0.0%)
A3: Channel Audit Unfiltered entity vertices / Answer leak
flag– 52/160 (32.5%) / 1/10
(10%)†
B1: Safe Apply Persisted version / Low-tier rules
promotedv0 / 0v1 / 11(0 med/high)
B1: Audit Signature-checked rels / Violations
surfaced0 / 0 (100%
vacuous)18 / 12(33.3%
compliant)
B1: Audit Required slot checks / Gaps / Coverage 0/0 / 0 / 0.99273/5 (60.0%) / 3 / 0.6527
B2: Auto-Demote Superseded Edge 78 / Winning Edge
79trust0.000 / 0.000−0.635149(err 0.0) /
0.000
†Zero answers (0/10) named any specific post-cutoff event; 5/5 as_of="2006" and 4/5 as_of="2012" answers were completely clean. One
as_of="2012"answer (bt09) added a caveat referencing “2024” entity descriptions exposed through the unfiltered entity-vertex channel.
community-concept bridges, and 23 synthesised dossiers (54 evidence-cited claims, 1 tension, 23/23
temporal evolution narratives).
Part A2: Paired thematic and cross-era synthesis (16 questions).Over the frozen graph and
frozen query keywords ( mode="mix" ,top_k=8 , unlimited tokens), we evaluated 16 verbatim-
grounded questions (7 cross_era_trajectory , 9thematic_synthesis ) with both absolute 3-
judge correctness and blind position-swapped pairwise preference (each pair judged twice with labels
reversed; order-dependent contradictions discarded as inconsistent). As Table 6 and Figure 4a show,
enablinguse_concepts=True lifted absolute 3-judge accuracy by+12.5 pts(12/16 = 75.0% →
14/16 = 87.5%, +2/ −0/=14, zero regressions: cross-era 71.4%→85.7% , thematic 77.8%→88.9% ).
On blind position-swapped comparisons, with_concepts won8 vs 6(2 ties, 0 inconsistent;57.1%
non-tie win rate, with 6 of 8 wins unanimous 3–0) at the panel-majority level and24 vs 13(3 ties,
8 inconsistent;64.9%non-tie win rate) across consistent judge-pairs, with all three independent
judges individually favouring with_concepts (deepseek-v4.1-flash 9–5,qwen3.8-flash 8–6,
gpt-oss-120b7–2).
Part A3: Bi-temporal historical dossier suppression and forensic discovery.Across 10 point-
in-time queries (5 at as_of="2006" and 5 atas_of="2012" ), a current-state control confirmed
that 7/8 retrieved concepts carry post-2012 markers ( Alaska Airlines ,door plug ,IAM 751 ,
COVID-19 ,737 MAX ,737-9 ,777X ). Enabling historical mode suppressed77/77 (100.0%)eligible
concept dossiers, leaked0/200 (0.0%)future relations, and leaked0/36 (0.0%)bi-temporal future
chunks (whereas valid-time-only without as_believed_at leaked80/116 = 69.0%future chunks,
confirming why both temporal axes are needed). Crucially, our forensic instrumentation uncov-
ered an open secondary channel: query_data() does not yet filter the entities vertex list by
as_believed_at , exposing 52/160 (32.5%) post-cutoff entity vertices and 1 concept schema marker.
While 0/10 answers named any specific post-cutoff event (5/5 CLEAN at 2006, 4/5 CLEAN at 2012),
one 2012 answer ( bt09 ) added a meta-caveat referencing “2024” entity descriptions. Reporting this
honestly pinpoints belief-time entity filtering as an immediate hardening target.
Part B1 & B2: Self-auditing ontology and supersession auto-demote bridge.
discover_ontology(auto_apply="none") proposed 1 high -risk predicate alias, 1 high -
risk exclusive group ( [decreased_revenues_at, increased_revenues_at] , dry-run preview
= 1 superseded edge), 1 medium -risk concept split ( Commercial Aircraft Programs→
14

Living, Governed Agent Memory in PostgreSQL
0 25 50 75 100
3-Judge Accuracy (%)Thematic
(N = 9)Cross-Era
(N = 7)All Questions
(N = 16)
88.9%85.7%87.5%
77.8%71.4%75.0%(a) Paired thematic & cross-era synthesis
With Concepts (+2/-0) Baseline0 25 50 75 100
Non-Tie Preference Share (%)Consistent Judge-
Pairs (37 non-tie)Panel Majority
(14 non-tie Qs)
24W (64.9%) 13L8W (57.1%) 6L(b) Blind position-swapped preference
With Concepts Win Baseline Win
0 25 50 75 100
Future-Era Exposure (%)Valid-Only Chunks
(no as_believed_at)Unfiltered Entities
(open gap)Bi-T emp ChunksBi-T emp RelationsConcept Dossiers
69.0%  (80/116 leaked)32.5%  (52/160 exposed)0.0%  (0/36 leaked)0.0%  (0/200 leaked)0.0%  (77/77 suppressed)(c) Point-in-time historical leakage audit (N = 10)
0 5 10 15 20
Audited Items / Findings (v1 vs. 0 at v0)Slot Gaps SurfacedRequired Slot ChecksSignature ViolationsRelations Checked
3  (from 0 at v0)5  (3/5 = 60% filled)12  (overloaded/inverted)18  (from 0 at v0)(d) Self-auditing ontology after safe apply (v1)
Figure 4: Suite 7 (Boeing 5 ×10-K): (a) Paired thematic/cross-era accuracy gain (+12.5 pts, zero regressions);
(b) Blind position-swapped preference showing 57.1% panel majority (8W/6L) and 64.9% consistent judge-pair
win rate (24W/13L); (c) Bi-temporal historical leakage audit confirming 100% dossier suppression (77/77), 0%
future relations (0/200), and 0% bi-temporal future chunks (0/36 vs. 69.0% valid-time-only) while exposing
the open entity-vertex gap (32.5%); (d) Ontology self-audit transition from vacuous v0(0 checks) to active v1
structural enforcement (12 signature violations and 3 required slot gaps).
Narrow-Body / Wide-Body), and 11 low-risk rules (3 predicate signatures, 6 concept slots, 2
disjointness rules). Safe-tier promotion ( allowed_risk_tiers=("low",) ) applied strictly the 11
low-risk rules (0 medium/high promoted), bumped ontology_specs tov1(fresh-client reload
verifiedpassed=True ), and turned audit_ontology() from vacuous 0-check compliance (0.9927)
into active enforcement: checking 18 relations surfaced12 real signature violations(including an
overloaded operates predicate and an inverted extraction error Defense, Space & Security
–[recorded_charges_on]–> Boeing ), while required slot checks surfaced 3 concrete gaps (60.0%
filled, coverage 0.6527). Finally, Part B2 confirmed the auto_demote_superseded_signals
bridge with zero manual signal calls: real gemini-3.6-flash ingestion of two verbatim FY2024
737-9 excerpts (grounding →return to service) superseded Edge 78 with Edge 79 and automatically
set Edge 78’s trust to−0.635149 (tanh(−0.75) , absolute error0.000000), leaving Edge 79 and
both endpoints strictly at0.000000.
7.6 Suites 5 & 6: Provenance Invariants and Multi-Tenant Concurrency Stress
Suite 5 (v1.27 5-invariant governance verification, $0.00, 7.85 s):Across real Boeing
FY2006/FY2018/FY2020/FY2024 excerpts and Wikipedia dedup probes (local nomic-embed-text ,
0 LLM calls), all five invariants passed: (1) batched include_provenance=True achieved1.0000
precision and recallacross 13/13 entities and 12/12 relations (+13.6 ms latency overhead, 125.38 ms
→138.96 ms; absent by default); (2) vector distance andsimilarity over 40 chunks and 65
entities verified max |similarity−(1−distance)|=0.00×100with 100% monotonic ordering; (3)
explicitdoc_key dedup skipped unchanged FY2024 in0.63 ms(0 embed calls) and rotated vertex
IDs cleanly on modification; (4) stepwise UPDATE -only tombstoning dropped stale chunk leak from
75.0% (15/20) to 0.0% (0/5), shrank Boeing ’s provenance strictly from 4 filings to 1 ( FY2024 ),
preserved 4/4 document rows (0 DELETE s), and ran idempotently in 0.36 ms; and (5) a mirror space
(boeing_mirror) experienced 0/4 tombstones and 0/13 dormant entities.
Suite 6 (6-partition multi-tenant concurrency and ripple stress, $0.00):We provisioned 2 dispos-
able realms ( schema_per_realm=True )×3 spaces = 6 tenant partitions containing 150 real chunks,
315 entities, 527 relations, and 807 doc_mentions edges (indexed at 2.49 chunks/s). Launching 24
15

Living, Governed Agent Memory in PostgreSQL
0 10 20 30 40 50
Elapsed time since reinforcement (days)0.00.20.40.6Decayed salience readoutt = 0d: 0.6351
t = 14d: 0.3584
t = 42d: 0.0935(a) Continuous-time half-life decay (H = 14d)
Analytical tanh(z0⋅2−Δt/14)
Measured readouts (max err 0.0)0.00 0.25 0.50 0.75 1.00
Active signal value (r1/boeing_legacy origin)Foreign Realms (3)Sibling Spaces (2)Hop 3 (n = 6)Hop 2 (n = 19)Hop 1 (n = 8)Hop 0 origin (n = 1)
0.000  (0 leaks)0.000  (0 leaks)0.2220.4110.6610.905(b) 3-hop ripple decay & tenant isolation
Figure 5: (a) Suite 1 continuous-time exponential decay curve ( H= 14 days) overlaid with exact mea-
sured readouts at t= 0,14,42 d (max error 0.000000 ); (b) Suite 6 multi-tenant 3-hop ripple attenuation in
r1/boeing_legacy (bars show hop means with min–max whiskers) alongside strict 0.000000 isolation in
sibling spaces and foreign realms sharing the same entity name.
simultaneous query_data(mode="mix", top_k=10, include_provenance=True) coroutines
viaasyncio.gather() across all 6 partitions sustained14.62 queries/s(1.642 s wall time, p50
1,441.2 ms, p95 1,615.0 ms) with0/0/0 (0.0%)cross-realm and cross-space leakage,24/24 (100.0%)
pgvector HNSW Recall@5 and Recall@10, and 0 missing or cross-tenant provenance entries
across 240 entities and 2,108 relations. Emitting a 3-hop entity ripple on shared entity Commercial
Airplanes insider1/boeing_legacy (118.4 ms, 33 targets) exhibited strict monotonic attenuation
across hops (Figure 5b: hop-0 0.9051> hop-1 0.6606> hop-2 0.4114> hop-3 0.2218 ), while
sibling spaces ( r1/boeing_modern ) and foreign realms ( r2/boeing_pandemic ) sharing the exact
same entity name stayed strictly at0.000000(0 leaked vertices across 5 other partitions). Retracting
both entity and source ripples (184.9 ms) left a maximum residual of0.000000across all 465 audited
vertices.
8 Limitations and Future Work
Our empirical findings establish both what works today and where open boundaries remain:
1.Sample sizes and single-run variance:While Suite 2 covers all 78 LongMemEval
knowledge-update instances and Suite 4 covers 1,157 LoCoMo questions, the Boeing 10-
K suites test 20 current-state questions (Suite 3), 16 thematic/cross-era questions (Suite 7 Part A2),
and 10 historical probes (Suite 7 Part A3) in single indexed runs. Larger multi-domain regulatory
and legal corpora remain necessary to confirm effect-size stability.
2.Belief-time filtering on entity vertices:Suite 7 Part A3 demonstrated that while concept dossiers
(77/77), relations (0/200), and bi-temporal chunks (0/36) achieve zero future leakage, unfiltered
entity-vertex descriptions still surfaced post-cutoff text on 32.5% (52/160) of retrieved entity slots.
Addingt_created /as_believed_at gating (and per-epoch entity summaries) to the entity
channel will close that final gap.
3.Workload-dependent auto-salience:Suite 4 showed that unconstrained passive access-salience
hurts topic-shuffled benchmarks slightly ( −0.5 pts on frontier LoCoMo) even while helping local
8B models ( +4.5 pts). Future work should scope passive salience to explicit session windows
rather than global cross-topic evaluations.
4.Two formal next-generation extensions:Two architectural specifications build directly on the
living-memory substrate presented here and are tracked openly in our repositories:
•Probabilistic Factor Graph Inference( post-graph#14 ,post-graph-rag#20 ): layering dis-
crete factor graphs and damped log-space Loopy Belief Propagation (Kschischang et al., 2001)
over PostgreSQL to perform joint latent source-reliability truth-finding (Yin et al., 2008) and
expose calibrated marginal uncertainty ( [p=..., entropy=..., conflict=...] ) during
synthesis, composing with Signals via bounded logit priors.
16

Living, Governed Agent Memory in PostgreSQL
•Predicted vs. Actual Value Learning( post-graph#15 ,post-graph-rag#21 ): attaching an
append-only outcome ledger, time-decayed EWMA realised-value estimates, zero-LLM three-
factor value prediction ( ˆV), and attribution-weighted prediction-error credit backpropagation
(Sutton and Barto, 2018) directly onto Signals so agent memory learns which sources and
concepts deliver real downstream utility.
9 Conclusion
An agent memory graph that only ingests and queries is incomplete: real deployments accumulate out-
dated filings, conflicting updates, shared cross-era entities, shifting domain abstractions, and schema
defects while operating under strict audit and permission boundaries. By extending post-graph-rag
andpost-graph inside a single PostgreSQL database with continuous-time decaying Signals, three-
layer acyclic Concept overlays, risk-tiered self-auditing ontologies, batched provenance, and strictly
UPDATE -only document tombstoning, we demonstrate that non-destructive storage and reversible,
query-time governance need not trade off against retrieval quality. Paired evaluations across seven
suites show exact zero-signal neutrality (78/78), exact zero-residual retraction (0.000000 across 465
vertices), 100% shared-hub protection against 91% relation collapse, 100% unanimous FY2024
accuracy under zero- DELETE pre-top_k tombstoning, +12.5-point thematic synthesis gains from
concepts with 100% historical dossier suppression, and 14.62 QPS zero-leak multi-tenant concur-
rency, all while honestly documenting the destructive-overwrite cliff ( p= 0.0020 ), topic-shuffled
salience trade-offs, and entity-channel temporal leakage that guide the next iteration of governed
agent memory.
References
John R. Anderson, Daniel Bothell, Michael D. Byrne, Scott Douglass, Christian Lebiere, and Yulin
Qin. An integrated theory of the mind.Psychological Review, 111(4):1036–1060, 2004.
Anthropic. Model Context Protocol (MCP) specification. https://modelcontextprotocol.io/ ,
2024.
Apache Software Foundation. Apache AGE: A PostgreSQL extension that provides graph database
functionality.https://age.apache.org/, 2024.
Hamed Babaei Giglou, Jennifer D’Souza, and Sören Auer. LLMs4OL: Large language models for
ontology learning. InProceedings of the 22nd International Semantic Web Conference (ISWC),
2023.https://arxiv.org/abs/2307.16648.
Jiaxin Bai, Wei Fan, Qi Hu, Qing Zong, Chunyang Li, Hong Ting Tsang, Hongyu Luo, Yauwai Yim,
Haoyu Huang, Xiao Zhou, Feng Qin, Tianshi Zheng, Xi Peng, Xin Yao, Huiwen Yang, Leijie Wu,
Yi Ji, Gong Zhang, Renhai Chen, and Yangqiu Song. AutoSchemaKG: Autonomous knowledge
graph construction through dynamic schema induction from web-scale corpora.arXiv preprint
arXiv:2505.23628, 2025.
Peter Buneman, Sanjeev Khanna, and Wang-Chiew Tan. Why and where: A characterization of
data provenance. InProceedings of the 8th International Conference on Database Theory (ICDT),
pages 316–330, 2001.
Prateek Chhikara, Dev Khant, Saket Aryan, Taranjeet Singh, and Deshraj Yadav. Mem0: Building
production-ready AI agents with scalable long-term memory.arXiv preprint arXiv:2504.19413,
2025.
Allan M. Collins and Elizabeth F. Loftus. A spreading-activation theory of semantic processing.
Psychological Review, 82(6):407–428, 1975.
Darren Edge, Ha Trinh, Newman Cheng, Joshua Bradley, Alex Chao, Apurva Mody, Steven Truitt, and
Jonathan Larson. From local to global: A Graph RAG approach to query-focused summarization.
arXiv preprint arXiv:2404.16130, 2024.
Zirui Guo, Lianghao Xia, Yanhua Yu, Tu Ao, and Chao Huang. LightRAG: Simple and fast retrieval-
augmented generation.arXiv preprint arXiv:2410.05779, 2024.
17

Living, Governed Agent Memory in PostgreSQL
Bernal Jiménez Gutiérrez, Yiheng Shu, Yu Gu, Michihiro Yasunaga, and Yu Su. HippoRAG:
Neurobiologically inspired long-term memory for large language models. InAdvances in Neural
Information Processing Systems (NeurIPS), 2024.
Bernal Jiménez Gutiérrez, Yiheng Shu, Weijian Qi, Sizhe Zhou, and Yu Su. From RAG to memory:
Non-parametric continual learning for large language models. InProceedings of the 42nd Interna-
tional Conference on Machine Learning (ICML), 2025. https://arxiv.org/abs/2502.14802 .
Jiale Han, Austin Cheung, Yubai Wei, Zheng Yu, Xusheng Wang, Bing Zhu, and Yi Yang. RAG
meets temporal graphs: Time-sensitive modeling and retrieval for evolving knowledge.arXiv
preprint arXiv:2510.13590, 2025.
Christian S. Jensen and Richard T. Snodgrass. Temporal data management.IEEE Transactions on
Knowledge and Data Engineering, 11(1):36–44, 1999.
Hanqi Jiang, Junhao Chen, Yi Pan, Ling Chen, Weihang You, Yifan Zhou, Ruidong Zhang, Alexander
Sikora, Lizhou Zhao, Yohannes Abate, and Tianming Liu. SYNAPSE: Empowering LLM agents
with episodic-semantic memory via spreading activation.arXiv preprint arXiv:2601.02744, 2026.
Holger Knublauch and Dimitris Kontokostas. Shapes Constraint Language (SHACL). W3C Recom-
mendation,https://www.w3.org/TR/shacl/, 2017.
Frank R. Kschischang, Brendan J. Frey, and Hans-Andrea Loeliger. Factor graphs and the sum-
product algorithm.IEEE Transactions on Information Theory, 47(2):498–519, 2001.
Adyasha Maharana, Dong-Ho Lee, Sergey Tulyakov, Mohit Bansal, Francesco Barbieri, and Yuwei
Fang. Evaluating very long-term conversational memory of LLM agents. InProceedings of the
62nd Annual Meeting of the Association for Computational Linguistics (ACL), 2024.
Yu. A. Malkov and D. A. Yashunin. Efficient and robust approximate nearest neighbor search using
hierarchical navigable small world graphs.IEEE Transactions on Pattern Analysis and Machine
Intelligence, 42(4):824–836, 2020.
Charles Packer, Sarah Wooders, Kevin Lin, Vivian Fang, Shishir G. Patil, Ion Stoica, and Joseph E.
Gonzalez. MemGPT: Towards LLMs as operating systems.arXiv preprint arXiv:2310.08560,
2023.
Joon Sung Park, Joseph C. O’Brien, Carrie J. Cai, Meredith Ringel Morris, Percy Liang, and
Michael S. Bernstein. Generative agents: Interactive simulacra of human behavior. InProceedings
of the 36th Annual ACM Symposium on User Interface Software and Technology (UIST), 2023.
Andrew Kane. pgvector: Open-source vector similarity search for Postgres. https://github.com/
pgvector/pgvector, 2024.
Chandan Rajah. post-graph-rag: A PostgreSQL-native bi-temporal Graph RAG engine with temporal
grounding at synthesis.arXiv preprint arXiv:2608.24921, 2026.
Preston Rasmussen, Pavlo Paliychuk, Travis Beauvais, Jack Ryan, and Daniel Chalef. Zep: A
temporal knowledge graph architecture for agent memory.arXiv preprint arXiv:2501.13956, 2025.
Theo Rusu, Sourena Khanzadeh, and Manar Alalfi. Selective forgetting: A graph-based memory
framework for long-term LLM agents.arXiv preprint arXiv:2608.28978, 2026.
Parth Sarthi, Salman Abdullah, Aditi Tuli, Shubh Khanna, Anna Goldie, and Christopher D. Manning.
RAPTOR: Recursive abstractive processing for tree-organized retrieval. InInternational Confer-
ence on Learning Representations (ICLR), 2024.https://arxiv.org/abs/2401.18059.
Richard S. Sutton and Andrew G. Barto.Reinforcement Learning: An Introduction. MIT Press, 2nd
edition, 2018.
V . A. Traag, L. Waltman, and N. J. van Eck. From Louvain to Leiden: Guaranteeing well-connected
communities.Scientific Reports, 9(1):5233, 2019.
Milena Trajanoska, Riste Stojanov, and Dimitar Trajanov. Enhancing knowledge graph construction
using large language models.arXiv preprint arXiv:2305.04676, 2023.
18

Living, Governed Agent Memory in PostgreSQL
Di Wu, Hongwei Wang, Wenhao Yu, Yuwei Zhang, Kai-Wei Chang, and Dong Yu. LongMemEval:
Benchmarking chat assistants on long-term interactive memory.arXiv preprint arXiv:2410.10813,
2024.
Wujiang Xu, Zujie Liang, Kai Mei, Hang Gao, Juntao Tan, and Yongfeng Zhang. A-MEM: Agentic
memory for LLM agents.arXiv preprint arXiv:2502.12110, 2025.
Xiaoxin Yin, Jiawei Han, and Philip S. Yu. Truth discovery with multiple conflicting information
providers on the web.IEEE Transactions on Knowledge and Data Engineering, 20(6):796–808,
2008.
Bo-Wen Zhang and Harold Soh. Extract, define, canonicalize: An LLM-based framework for
knowledge graph construction. InProceedings of the 2024 Conference on Empirical Methods in
Natural Language Processing (EMNLP), 2024.https://arxiv.org/abs/2404.03868.
Wanjun Zhong, Lianghong Guo, Qiqi Gao, He Ye, and Yanlin Wang. MemoryBank: Enhancing large
language models with long-term memory. InProceedings of the AAAI Conference on Artificial
Intelligence (AAAI), 2024.https://arxiv.org/abs/2305.10250.
Yuqi Zhu, Xiaohan Wang, Jing Chen, Shuofei Qiao, Yixin Ou, Yunzhi Yao, Shumin Deng, Huajun
Chen, and Ningyu Zhang. LLMs for knowledge graph construction and reasoning: Recent
capabilities and future opportunities.World Wide Web, 27(5):58, 2024.
19