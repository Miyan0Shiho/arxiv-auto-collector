# What Did You Retrieve? Recovering Query Routing from Shared RAG Vector Indices

**Authors**: Hongming Fei, Zeming Fei, Siddhant Dash, Ankit Garg, Xiaoyang Wang, Ying Zhang, Biplab Sikdar

**Published**: 2026-12-16 21:12:25

**PDF URL**: [https://arxiv.org/pdf/2612.27538v1](https://arxiv.org/pdf/2612.27538v1)

## Abstract
Production retrieval-augmented generation (RAG) systems may share read-only vector indices across co-located workers to reduce memory duplication. We show that this sharing exposes query-dependent approximate nearest neighbor (ANN) routing through shared physical pages. A co-resident process with read access to the same index can use Flush+Reload to recover retrieval identity without observing the query, embedding, retrieved text, or generated response.
  We uncover a granularity hierarchy with a consistent spatial-temporal asymmetry. \textbf{Set narrowing} recovers the spatial footprint, identifying the active partition or unordered IVF probe set, and is the more robust channel: on unmodified Qdrant and Milvus deployments, it recovers routed partitions or shards at 0.98 to 1.00 top-1 accuracy, and on an enterprise corpus it recovers query department at 0.97 from a single retrieval. In contrast, \textbf{order pinning} uses first-touch timing to identify the winning IVF cell, reaching 0.33 top-1 from a single traversal, but degrades under co-resident concurrency and serving parallelism. Without a synchronized query window, spatial region decoding remains possible, while designated-victim attribution closely tracks traffic share.
  The same asymmetry governs defense cost. Randomizing IVF scan order suppresses the temporal order signal at 2.5\% latency overhead while preserving the returned top-$k$. Hiding spatial routing instead requires query-independent coverage, incurring 14$\times$ to 69$\times$ end-to-end latency in our measurements. Shared ANN indices therefore create an access-pattern privacy boundary that must be considered alongside the memory savings of physical index sharing.

## Full Text


<!-- PDF content starts -->

What Did You Retrieve?
Recovering Query Routing from Shared RAG Vector Indices
Hongming Fei1Zeming Fei2Siddhant Dash3Ankit Garg3
Xiaoyang Wang4Ying Zhang2Biplab Sikdar1
1National University of Singapore2University of Technology Sydney
3Cisco Systems4University of New South Wales
fei.hongming@u.nus.edu, feizeming@outlook.com, dashs@cisco.com, agarg3@cisco.com,
xiaoyang.wang1@unsw.edu.au, Ying.Zhang@uts.edu.au, bsikdar@nus.edu.sg
Abstract
Production retrieval-augmented generation (RAG) systems
may share read-only vector indices across co-located workers
to reduce memory duplication. We show that this sharing ex-
poses query-dependent approximate nearest neighbor (ANN)
routing through shared physical pages. A co-resident process
with read access to the same index can use Flush+Reload to
recover retrieval identity without observing the query, embed-
ding, retrieved text, or generated response.
We uncover a granularity hierarchy with a consistent
spatial-temporal asymmetry.Set narrowingrecovers the spa-
tial footprint, identifying the active partition or unordered
IVF probe set, and is the more robust channel: on unmodified
Qdrant and Milvus deployments, it recovers routed partitions
or shards at 0.98 to 1.00 top-1 accuracy, and on an enterprise
corpus it recovers query department at 0.97 from a single
retrieval. In contrast,order pinninguses first-touch timing to
identify the winning IVF cell, reaching 0.33 top-1 from a sin-
gle traversal, but degrades under co-resident concurrency and
serving parallelism. Without a synchronized query window,
spatial region decoding remains possible, while designated-
victim attribution closely tracks traffic share.
The same asymmetry governs defense cost. Randomizing
IVF scan order suppresses the temporal order signal at 2.5%
latency overhead while preserving the returned top- k. Hiding
spatial routing instead requires query-independent coverage,
incurring 14 ×to 69×end-to-end latency in our measure-
ments. Shared ANN indices therefore create an access-pattern
privacy boundary that must be considered alongside the mem-
ory savings of physical index sharing.
1 Introduction
Retrieval-Augmented Generation (RAG) [18] is widely used
to deploy large language models (LLMs) over private or pro-
prietary knowledge. A user query is embedded, anapproxi-
mate nearest neighbor(ANN) index retrieves the most rele-
vant documents, and the retrieved text is supplied to the LLMas context. The ANN index is typically an inverted-file (IVF)
or graph-based (HNSW) structure served by systems such as
Faiss [7] and Milvus [33]. At production scale, these indices
can be expensive to duplicate in memory, so multiple retrieval
workers over the same knowledge base commonly share a
read-only mapping of one on-disk index (Section 2). This
optimization creates an unusual security boundary: mutually
distrusted processes can share the same physical index pages
even when the query, its embedding, the retrieved text, and
the generated response remain private to the retrieval worker.
Retrieval is fast because it routes.Rather than scan the en-
tire corpus, a retrieval system uses query-dependent decisions
to prune most of the search space. A metadata partition key
may restrict a filtered query to one physical segment; an IVF
coarse quantizer selects only nprobe ofnlistinverted lists; and
an HNSW traversal descends into a query-dependent neigh-
borhood of the graph. These decisions occur at different layers
of the retrieval stack, but they share one property: they are
functions of the query and are realized as memory accesses
to the underlying index. When that index is physically shared,
the optimization that makes retrieval efficient therefore cre-
ates a query-dependent footprint on pages that a co-resident
process may also map.
That footprint matters becausewhere retrieval goes can
itself be sensitive. Enterprise knowledge bases are often orga-
nized around customers, projects, vulnerabilities, legal mat-
ters, or medical topics. Learning which part of such a corpus a
query reaches can reveal user intent even if none of the query
contents or retrieved text is exposed. In a law firm’s RAG
deployment, for example, learning that a query was routed to
theAcme Corp.matter can reveal that Acme is under active
work; in a clinical assistant, learning that retrieval entered
a disease-specific region can reveal the condition being in-
vestigated. We refer to such information, e.g., the partition,
semantic region, ANN cell, or document reached by retrieval,
asretrieval identity.
Prior work has shown that query-dependent behavior in the
LLMgenerationpipeline can leak prompt attributes through
1
arXiv:2612.27538v1  [cs.CR]  16 Dec 2026

shared caches, expert routing, and encrypted traffic patterns
(Section 1.1). RAG privacy work, meanwhile, has focused
largely on the content exposed through embeddings, retrieved
passages, or generated outputs [1]. Oblivious ANN construc-
tions already treat access-pattern privacy as necessary [27,37],
but it has remained unclear what a real ANN traversal actu-
ally reveals in a deployed system. In particular, three practical
questions remain unanswered: can a co-resident process re-
cover the routing footprint of an unmodified ANN search;
what retrieval identity does that footprint reveal, from coarse
partitions to individual results; and which parts of the leakage
survive realistic serving conditions, at what cost to hide?
We answer these questions by measuring retrieval routing
as a side channel on real hardware and served vector stores.
Our central finding is agranularity hierarchy: the coarser
the routing decision, the more robust its leakage, while finer-
grained leakage increasingly depends on temporal correspon-
dence in the traversal. At the coarsest level, metadata routing
selects a physical partition or shard, directly exposing the
routed object when its pages are distinguishable. Below that,
the unordered set of IVF cells probed by a coarse quantizer
identifies a semantic region of the corpus. Finer still, the order
in which those cells are first touched carries information about
the winning ANN cell; when cells contain only a few docu-
ments, traversal order can further narrow the retrieved result.
This ordering is counterintuitive but consistent throughout
our evaluation:coarse spatial routing is the easiest signal to
recover and the most expensive to hide, whereas fine temporal
routing carries more precise identity but is substantially more
fragile(Table 1).
The distinction is visible directly in the memory trace. A co-
resident process with a read-only mapping of the shared index
uses Flush+Reload [36] to observe accesses to the index struc-
tures (Fig. 1). We separate the leakage into two mechanisms.
First,set narrowingreads thespatial footprint: by monitoring
the shared inverted-list code arrays, the attacker learns which
IVF cells were probed and narrows the retrieved region to
that candidate set. This signal does not require reconstructing
the traversal timeline; a touched line can remain observable
after the retrieval completes, which makes the set channel
comparatively robust to scheduling noise and concurrent ac-
tivity. Second,order pinningreads thetemporal footprint:
IVF scans its selected cells in increasing centroid distance,
and in our builds the nearest probed cell contains the win-
ning result for roughly 0.6of queries. A timed Flush+Reload
probe that recovers the order of first touches can therefore
pin the winning cell substantially better than an unordered
set alone. The price is a much stronger timing requirement:
concurrent accesses, serving parallelism, batching, core mi-
gration, compressed layouts, and probe timing all degrade this
correspondence (Section 4.7).
This hierarchy also determines the defense trade-off. De-
stroying first-touch order is cheap: randomizing the IVF scanorder removes the temporal signal at 2.5% latency overhead
while preserving the returned top- k. In contrast, removing
the spatial signal poses a fundamentally different challenge.
As long as mutually distrusted components share the same
physical index pages, hiding which region was routed requires
making the accessed region query-independent (in the limit,
scanning all candidate regions), which costs 14× to69× in
our measurements. Alternatively, the system must remove the
sharing prerequisite itself by separating index pages or cache
domains across trust boundaries.
We make three contributions:
•Routing leakage spans multiple granularities.We
characterize retrieval access-pattern leakage from coarse
metadata routing to fine-grained ANN traversal, using a
co-resident Flush+Reload monitor against native Faiss
and against unmodified Milvus and Qdrant deployments.
•The leakage reveals semantic retrieval identity.We
calibrate recovered access patterns against label tax-
onomies defined outside the embedding pipeline, obtain-
ing metadata partitions, semantic regions, and multi-hop
retrieval trajectories. We then remove the synchronized
query window and measure what attribution to a desig-
nated victim costs without it.
•Leakage robustness dictates the cost of defense.We
evaluate which signals persist across vector stores, index
families, microarchitectures, and serving conditions, and
we implement the corresponding defenses and measure
what each one costs.
1.1 Related Work
Side channels in LLM serving.Early Bird [26] and prompt-
cache audits [11] exploit shared prefix or semantic KV caches
to infer other users’ prompts. MoEcho [6] recovers input
attributes from mixture-of-experts routing decisions, while
Gao et al. [9] extract tokens from a local LLM through token
embedding cache accesses. SpliceLeak [28] is the closest
RAG-specific precedent. It attacks the non-prefix KV cache
formed after retrieved chunks are spliced into a prompt and
infers chunk residency from subsequent cache reuse. Our
channel appears earlier in the pipeline, observing routing de-
cisions from a memory mapping of the retrieval index before
retrieved text reaches the LLM, and therefore remains ap-
plicable when generation is remote or when KV caches are
isolated per tenant.
At the network layer, Whisper Leak [21] infers conversation
topics from packet sizes and timing. Such exterior signals
reveal retrieval metadata only when response size or timing
correlates with the target label, which Section 4.6 quantifies
against index-side leakage at every granularity.
2

1Normal RAG serving
Victim retrieval worker
Confidential query q
“ … ”
Query embedding e(q)
Retrieved text
LLM responseUsersearch( q)2
Shard 0 Shard 1 Shard 2 Shard 3 Shard S−1
•••
routing selects one partition / shard  
C0 C1 C2 C3 C4 C5 C6 C7 CM−1
•••
= probed cell(s)
First-touch order  (example): C4 C2 C5 → ···3Retrieval output
Retrieved top- k / LLM
Top- k documents
(passages / chunks)
LLM
generation
Response to usertop-k
Co-resident observer
read-only mmap
Flush+Reloadsame physical pages   +   shared LLC
▦   Spatial footprint    →   SET NARROWING
●―●   First-touch order    →   ORDER PINNINGSpatial (set-based) leakage
Temporal (order-based)
leakageWhat the observer can recover
1 Routed partition
2 Semantic region
3 Winning ANN cell
4 Retrieved documentcoarse /
robust
fine /
conditional...Shared vector index (co­located components)
(1) Explicit routing: metadata filter / shard key
(2) ANN pruning: IVF cells / candidate regionsmetadata
group Ametadata
group Bmetadata
group Cmetadata
group Dmetadata
group ZFigure 1: System overview. A co-resident observer sharing the vector index recovers query-dependent retrieval routing from the
spatial footprint and first-touch order of the index traversal.
Access-pattern leakage.The observation that search ac-
cess patterns can compromise query confidentiality under-
lies the leakage-abuse literature on encrypted search. Prior
attacks show that observed identifiers can enable query re-
covery [3, 12], while volume and range leakage can en-
able database reconstruction [15]. These studies consider en-
crypted databases whose interfaces expose logical access pat-
terns, primarily for exact-match or range queries. Our setting
differs at two levels. First, the index is not encrypted, so the
physical access pattern must itself be recovered from microar-
chitectural state. Second, the query predicate is approximate
nearest-neighbor search, whose pruning mechanisms expose
a distinct hierarchy of routing information. At the metadata
partition layer, the monitored object is the memory-mapped
segment selected during routing, which is the segment-level
analogue of page-cache attacks [10]. Across all evaluated
granularities, our channel targets retrieval identity rather than
document contents, making it distinct from embedding inver-
sion [23].
Cache side channels and private retrieval.
Flush+Reload [36] and Prime+Probe [19] are foun-
dational last-level cache side-channel primitives, with
Prime+Probe additionally requiring eviction-set construc-
tion [32]. Shared-memory cache attacks become possible
when processes map the same physical pages, including
through page deduplication or shared read-only mappings [2].
Cache Telepathy [35] provides the closest structural analogy
by recovering DNN architectures from victim accesses to a
shared GEMM library. There, the shared object is code and
its access pattern identifies the model. Here, the shared objectis the ANN index and its access pattern reveals properties of
the query.
Existing oblivious ANN designs based on Path ORAM [27,
37] treat ANN traversal patterns as sensitive and hide them
cryptographically at substantial cost. We supply the measure-
ment that assumption lacks, on deployed ANN systems. Other
defenses protect adjacent components: SecEmb [31] protects
embedding lookups, KV-Cloak [20] protects KV caches, and
Obelix [34] provides a generic ORAM abstraction. None char-
acterizes or suppresses the query-dependent traversal footprint
of the shared ANN index studied here.
2 Background and Threat Model
Figure 1 summarizes our operational setting. The side channel
relies on three conditions: retrieval makes query-dependent
routing decisions, mutually distrusted processes share the
physical pages backing the index, and a co-resident observer
can infer accesses to those pages through shared system state.
We first describe the IVF routing properties that create the sig-
nal, then explain how shared index pages make these accesses
observable, and finally define the deployment and adversary
assumptions used throughout the paper.
2.1 Query-Dependent Routing in IVF
A standard RAG knowledge base indexes Ndocument em-
beddings in Rdfor fast similarity search. An inverted file
(IVF) index partitions the embedding space into nlistV oronoi
cells via k-means clustering. Each cell cstores the document
3

codes, either raw or quantized, in a contiguousinverted list Lc.
During query execution, the query embedding qis compared
against all cell centroids. The retrieval engine then selects
thenprobe nearest centroids and scans their inverted lists in
increasing centroid distance to score candidate documents
and return the top results.
Three properties of this traversal govern the information
exposed by its physical access pattern:
•Sparsity:Only a small subset, nprobe≪n list, of inverted
lists is scanned, and their identities depend onq.
•Coverage:The returned top-1 document must reside in
one of the scanned candidate lists.
•Ordering:Selected lists are processed in increasing cen-
troid distance, so lists closer to the query are accessed
earlier and the returned top-1 document tends to reside
in one of these early cells.
Sparsity and coverage make the unordered probe set informa-
tive, whereas scan ordering introduces an additional temporal
signal that can further distinguish cells within that set.
We define theretrieved cell Yas the IVF cell containing
the returned top-1 result. Recovering Ytherefore localizes the
returned document to one of the nlistIVF cells. Section 4.3
evaluates when these geometric cells also correspond to mean-
ingful semantic regions of the corpus. We focus on IVF be-
cause its probe-set and scan-order structure makes the spatial
and temporal components explicit. Section 4.10 later evalu-
ates analogous access-pattern leakage in graph-based ANN
search.
2.2 Observability through a Shared Index
The fundamental prerequisite for the channel is that the ad-
versary and victim map the same physical index pages. When
multiple local processes memory-map the same read-only
file, the operating system can back their virtual mappings
with the same file-cache pages, without requiring memory
deduplication. Kernel Samepage Merging (KSM) provides an
alternative path to page sharing, but it is unnecessary in our
threat model [2]. Our validation confirms this prerequisite:
mappings of the same inode produce a measurable signal,
whereas byte-identical private copies produce no detectable
hits in our experiment.
The shared mapping exposes two distinct forms of observ-
able state, which we keep separate throughout the paper.
Cache-line presencecaptures recent fine-grained accesses
to the shared index structure. A co-resident adversary uses
Flush+Reload [36]: it flushes a targeted cache line in its own
mapping with clflush , allows the victim to execute, and
then times a reload. A low reload latency indicates that the
victim accessed the same physical cache line. In IVF indices,
monitoring the initial cache line of each nonempty inverted listprovides a direct signal of which lists were accessed. Lines
touched during retrieval can remain resident in the cache
hierarchy after the search completes until subsequent activity
evicts them, allowing the attacker to recover the spatial probe
set without reconstructing the complete traversal timeline.
Page residencyrecords whether file-backed index pages
are currently resident in the operating-system page
cache. When the adversary can open the corresponding
files, operating-system interfaces such as mincore and
preadv2(RWF_NOWAIT) expose this coarser state without
LLC timing. Page residency is sufficient to reveal metadata
routing when distinct partitions or shards occupy distinguish-
able files or segments, as evaluated in Section 4.2.
Cache-line observation also depends on processor cache
topology. On AMD Zen architectures, the LLC is shared
within a Core Complex (CCX), so adversary and victim must
execute within the same LLC domain. On processors with a
socket-wide shared LLC, this placement constraint is corre-
spondingly weaker. We evaluate the placement requirement
directly in Appendix H.1.
2.3 Threat Model
Deployment and protected asset.We consider mutually dis-
trusted software components within a single administrative
tenant that legitimately share a read-only knowledge-base in-
dex, such as retrieval workers, serving replicas, and auxiliary
jobs. Figure 1 illustrates this trust boundary. These compo-
nents share index pages for efficiency but need not be trusted
with one another’s query activity. Faiss supports memory-
mapped on-disk IVF indexes [8], and Kubernetes defines the
ReadOnlyMany access mode for mounting a volume read-
only by many nodes [17]. We do not assume that unrelated
cloud customers share an index.
The protected asset isretrieval identity, meaning which
portion of the shared index a victim query reaches. Under
explicit metadata routing, this may correspond to a partition,
shard, or filter value. Under ANN pruning, it may correspond
to an emergent semantic region, an exact ANN cell, or a small
candidate set of documents. The adversary does not observe
the raw query, query embedding, retrieved text, or generated
response.
Adversary capabilities.The adversary is an unprivileged
or compromised component within the same administrative
tenant but outside the retrieval worker’s trust domain, such as
a compromised sidecar or a co-scheduled auxiliary job. It can
execute native code on the same host and has read access to
the index pages through a shared volume or memory-mapped
file.
Following Kerckhoffs’s principle, the adversary may know
the index format and retrieval algorithm, derive offsets of
relevant index structures from its own mapping, and issue its
own calibration queries. During victim execution, it measures
4

only its own mapping to infer which lists, segments, or graph
structures the victim accessed. It does not inspect or modify
the victim’s address space and does not observe the query,
embedding, retrieved text, generated response, network traffic,
or service logs.
The attack does not require a shared PID namespace,
CAP_SYS_PTRACE , kernel tracing, or any equivalent mecha-
nism for inspecting the retrieval process. Such capabilities
would provide a substantially stronger observation path and
make the side channel unnecessary. File-read permissions
remain deployment specific, as described below. The victim
may execute in a separate process or container. Cross-VM
scenarios are in scope only when the same physical index
pages are explicitly shared across VMs.
Access permissions in evaluated systems.The required file
permissions depend on the target deployment. In our Qdrant
configuration, the relevant vector_storage files are mode
0644 , so an ordinary unprivileged host account can map them.
In our Milvus configuration, segment files are mode 0600 and
owned by the serving file owner. Access therefore requires
that identity; in our Docker setup without user-namespace
remapping, this corresponds to host UID 0. In the shared
Faiss setting, the adversary requires read access to the same
inode mapped by the worker, as provided to components that
mount the same read-only index volume. None of these cases
requires ptrace , kernel tracing, or access to the victim pro-
cess itself. We verify this for the container deployment: with
every capability dropped and a separate PID namespace, the
adversary still maps the mode- 0600 index while ptrace at-
taches fail with ESRCH and the victim’s /proc entries remain
invisible, so access follows the file owner’s identity rather
than privilege (Appendix H.1). Table 2 summarizes the ac-
cess prerequisite for each evaluated system.
Operating conditions and channel asymmetry.The spa-
tial and temporal channels have different operational require-
ments. Recovering a spatial routing footprint requires shared
physical pages and, for cache-line monitoring, execution
within the same LLC domain. The attacker does not need
prior knowledge of the victim’s LLC placement. When its
own CPU affinity is unrestricted, it can sweep available LLC
domains to locate the one carrying victim activity. Placing at-
tacker and victim on disjoint LLC domains through exclusive
CPU allocation removes this prerequisite on our evaluated
AMD system.
Recovering the unordered spatial probe set is substantially
more robust because it does not require reconstruction of
fine-grained traversal timing. Recovering first-touch order
additionally requires sufficiently stable execution and low
interference. Request concurrency, intra-query parallelism,
batching, and scheduling variation can degrade both channels
to different degrees, but the temporal signal generally fails
earlier. Section 4.7 measures these boundaries explicitly.
Prior knowledge and offline calibration.The amount ofsemantic calibration depends on the target granularity:
•Partition level:The physical routing object is directly
observable. If the system exposes or otherwise makes
known the mapping from physical partitions to logi-
cal metadata values, the attacker can also identify the
corresponding filter value. Without this mapping, the
observation identifies only the physical partition or hash
bucket.
•Semantic-region level:The adversary maps observed
IVF probe sets to application labels using its own known-
label calibration queries. Section 4.3.1 measures the
required calibration data using labels defined outside
the embedding pipeline.
•Exact-cell level:Recovering the specific IVF cell re-
quires no semantic labels. Assigning application-level
meaning to that cell, however, requires an analogous
mapping from cells to labels.
Scope and deployment boundaries.Our threat model targets
infrastructure in which physical index pages are intentionally
shared among co-located components within a single tenant.
It does not cover arbitrary cross-customer co-location in man-
aged vector services. Deployments that separate customers
into distinct physical index pages, processes without shared
mappings, or separate hardware do not satisfy the shared-page
prerequisite considered here.
We also exclude Prime+Probe attacks on nonshared index
pages. Such attacks could remove the shared-page require-
ment, but they introduce a different observation primitive,
including eviction-set construction and different noise charac-
teristics. This paper instead isolates and measures the leakage
that arises when retrieval components intentionally share the
index itself.
3 Attack Methodology
This section formalizes our side-channel attack on query-
dependent ANN traversals, focusing on IVF as the primary
example. Metadata-partition recovery relies on the coarse
physical-routing signal described in Section 2 and is evalu-
ated separately in Section 4.2. Graph-based ANN search is
analyzed in Section 4.10. In IVF, traversal leakage manifests
through two complementary mechanisms.Set narrowingre-
constructs the spatial footprint of a retrieval by identifying
which inverted lists were traversed.Order pinningfurther
recovers their first-touch order, using temporal information to
refine the candidate set toward the retrieved cell.
3.1 Set Narrowing
The adversary monitors the leading cache line of each
nonempty inverted-list code array, deriving the correspond-
5

ing offsets from the known index structure. For each victim
retrieval, the attacker first flushes all monitored lines, allows
the victim query to execute, and then measures the reload
latency of each target against a calibrated cache-hit threshold.
A fast reload is classified as evidence that the corresponding
inverted list was scanned during the query.
LetHdenote the set of cells whose monitored lines pro-
duce cache hits, representing the adversary’s estimate of the
probed IVF cells. By sparsity, only a small fraction of popu-
lated cells should appear in H. By coverage, the retrieved cell
Ybelongs to the true probe set. An accurate observation there-
fore reduces the candidate space for Yfrom the full support
of populated cells to approximately nprobe candidates. With
full set recall and ideal sparsity,
Y∈Hwith full set recall,
|H| ≈n probe in the ideal sparse case.
The recovered candidate set serves two purposes. First,
its composition forms a query-dependent spatial fingerprint
that can be calibrated to application-level semantic labels, as
evaluated in Section 4.3.1 using labels defined outside the
embedding pipeline. Second, Hbounds the search space for
finer exact-cell recovery. Semantic-region recovery relies only
on unordered set membership and requires no reconstruction
of the traversal timeline.
3.2 Order Pinning
Set narrowing identifies the active probe set but leaves traver-
sal rank within that set unobserved. Conditioned on Y∈H ,
a uniform random guess within Hsucceeds with probability
1/|H| . IVF exposes additional rank information because the
selected cells are scanned in increasing centroid distance.
Let the ideal IVF traversal sequence for queryqbe
π(q) =(︂
c(1),c(2),...,c (nprobe))︂
,
where c(1)denotes the probed cell whose centroid is closest
to the query embedding q. We define the traversal rank of the
retrieved cell as
RY=rifY=c (r).
Under ideal rank observation, predicting the first probed cell
succeeds with probability Pr[R Y=1], while selecting the first
kprobed cells contains the retrieved cell with probability
Pr[R Y≤k]. These quantities define the ideal rank-based re-
covery ceiling available from traversal ordering, independent
of measurement noise. Section 4.4 measures this rank distri-
bution and the corresponding ceiling across our evaluated IVF
configurations.
In practice, the adversary does not observe π(q) directly.
Instead, it estimates the first observed cache-hit time of each
VICTIM TOUCHES
ATTACKER RELOADSc(1) c(2) c(3) c(4) c(5)
Trounds; reflush after each
τ1 τ2 τ3 τ4 τ5
time ( µs)
0 50 100 150
earliest first hit τ1=min cτc=⇒/hatwideY=c(1)Figure 2: Set narrowing and order pinning during a representa-
tive IVF search. Victim inverted-list accesses induce attacker
cache hits.
monitored list. Let τcdenote the earliest polling round in
which candidate cell cproduces a cache hit. The baseline
order-pinning estimator predicts
ˆY=argmin
c∈Hτc.
More generally, sorting the candidates in Hby ascending τc
yields an estimated traversal ranking that can be evaluated
using top- krecovery. Figure 2 illustrates the correspondence
between victim list accesses and attacker first hits.
3.3 Recovering First-Touch Order
To estimate τc, the adversary replaces the single post-
execution measurement with timed Flush+Reload polling that
runs concurrently with the victim. After flushing all mon-
itored targets, the attacker repeatedly sweeps them during
query execution. In each polling round, it reloads and times
every target that has not yet produced a hit, then immediately
flushes that line again. This re-flush removes the cache state
introduced by the attacker’s own reload, so a hit in a later
round reflects a subsequent victim access. The first round in
which target creloads below the cache-hit threshold defines
its observed first-hit timeτ c.
When the monitoring set is small, all targets can be swept
repeatedly during a single victim execution. In our compact
IVF configuration with nlist≤128 , this single-phase probe
observes one traversal directly, allowing exact-cell recovery
to be evaluated from a single execution of the victim query.
Asnlistgrows, a polling round over all monitored lists can
become longer than the temporal separation between succes-
sive victim list scans. We therefore use a two-phase strategy to
characterize fine-grained order leakage at larger scales. An ini-
tial execution performs set narrowing and obtains H. Subse-
quent executions of the same query monitor only the surviving
candidates in H, reducing the duration of each polling round.
In our large-scale experiments, this narrowed loop reaches
approximately 0.8µ s per round. This replay requirement ap-
plies only to the large-scale order-pinning characterization.
Set narrowing and the compact single-traversal configuration
require only one victim execution.
Set narrowing recovers a post-query spatial footprint; or-
der pinning must reconstruct transient temporal relationships,
6

which is why it imposes the stricter timing and execution
requirements that Section 4.7 evaluates under serving noise.
3.4 Evaluation Metrics and Measurement
Noise
We evaluate set narrowing using two metrics. First,set recall,
Pr[Y∈H],
measures whether the recovered candidate set retains the re-
trieved cell. Second, the residual candidate support |H|mea-
sures how far the observation narrows the prior support over
populated cells. Expressed as log2|H|, this quantity repre-
sents uniform-within-set ambiguity rather than a Shannon-
entropy estimate.
We do not estimate mutual information over the probe-set
output: individual probe patterns are frequently unique, so
held-out discrete estimators are dominated by output sparsity.
For order pinning, we report empirical top- krecovery of Y
and compare it with the ideal rank ceiling Pr[R Y≤k]. The gap
between measured recovery and this ceiling quantifies how
much of the ideal ordering signal survives the measurement
pipeline.
Timed recovery is affected by missed detections, false
hits on idle lines, and timing jitter, so order reconstruction
needs high per-line detection, a low false-positive rate, and
jitter below the separation between successive list scans. Ap-
pendix A.1 models these effects and gives the probe-quality
regime in which order recovery remains viable.
4 Evaluation
We systematically evaluate the four granularities summarized
in Table 1, progressing from coarse spatial partitions to fine
temporal sequences. The first four subsections examine what
identity each routing signal exposes: an explicit physical route,
a calibrated semantic region, an exact IVF cell, and individual
documents under low cell occupancy. We then investigate
three orthogonal dimensions:
•How much information index-side observation exposes
beyond external response metadata such as size and la-
tency.
•Which side-channel signals withstand realistic serving
concurrency and unsynchronized observation.
•How consistently these observations persist across serv-
ing frameworks, CPU microarchitectures, and ANN in-
dex families.4.1 Experimental Setup
Our primary testbed is a dual-socketAMD EPYC 7742server
featuring Zen 2 cores. Each four-core CCX shares a 16 MiB,
16-way L3 cache. Unless otherwise specified, the attacker
and victim threads are pinned to separate physical cores
within the same CCX. The host reflects a shared, unhardened
deployment with dynamic frequency scaling and hardware
prefetchers enabled, without isolcpus or huge-page isola-
tion. Flush+Reload reliably distinguishes cache hits from
misses on this platform, with median reload latencies of 45
and540CPU cycles over 8,000 calibration samples per class.
We use a conservative timing threshold chosen to suppress
false positives.
Our default knowledge base comprises 5,459 machine
learning security paper abstracts embedded with a 384-
dimensional sentence encoder [25], using the corresponding
paper titles as queries. Unless noted otherwise, the default
IVF index uses nlist=128 andnprobe=8, yielding approx-
imately 120populated cells with a random exact-cell base-
line of 0.8% . All default IVF experiments use inner-product
search over normalized embeddings. Experimental results
use100to300independent trials per configuration unless
stated otherwise. To verify that title-to-abstract semantic sim-
ilarity does not introduce an artificial rank-ordering effect,
we repeat the exact-cell experiment on 300diffuse questions
generated by a local 3B Llama 3.2 model served through Ol-
lama ( llama3.2:latest ) [22,24]; the empirical rank ceiling
remains statistically indistinguishable from that of the title
workload.
The required observation budget depends on the targeted
granularity. Spatial set recovery operates on a single victim
retrieval. For compact configurations with nlist≤128 , the
single-phase timed probe of Section 3 captures one traver-
sal directly. Larger temporal experiments use the two-phase
replay protocol described in Section 3. We explicitly report
replay budgets and treat those measurements as characteriza-
tion of recoverable temporal leakage under repeated execution
rather than as deployment-robust headlines.
4.2 Partition Recovery: Explicit Routing
We begin with coarse-grained partition leakage, where re-
trieval identity is established explicitly through metadata rout-
ing rather than emergent vector geometry. Production vector
databases commonly partition collections using structured
attributes such as customer ,department , ormatter_id to
constrain filtered queries to a discrete physical partition or
shard. When these routes map to distinct shared files or mem-
ory segments, monitoring physical access patterns reveals
the selected physical route. If the mapping from physical
segments to logical filter values is known to the adversary,
observing the segment also identifies the corresponding filter
value. If multiple keys hash into a shared partition, the attack
7

Table 1: The four retrieval routing granularities, ordered from coarse spatial routing to fine temporal recovery.
Granularity Observed Routing Decision Recovered Identity Headline
RecoveryObservation Requirements Mitigation Cost
PartitionMetadata filter→physical
segmentPhysical partition or
shard1.00§Single retrieval;
unsynchronized; set basedScan all Psegments
Region Unordered set of probed IVF
cellsCalibrated semantic
region or domain0.38 to 0.97∗Single retrieval;
unsynchronized; more robust
under concurrent load14×to 69×full
coverage
Exact CellFirst-touch order of probed
cellsRetrieved IVF cell 0.33‡Single traversal or replay;
synchronized; fragile+2.5% scan-order
randomization
DocumentFine-grained traversal
structureRetrieved document 0.66†top-5 Replay characterization;
bounded by cell densityCorpus and layout
dependent
§P=12 routes in the live-store benchmark. If the physical-to-logical mapping is known, the corresponding logical routing key is also identified; where multiple
keys hash to one partition, the observation identifies only the bucket.∗Range spans same-genre and cross-domain classification tasks.‡Single traversal at
nlist=128 on the title workload; larger-scale temporal characterization uses replay.†Evaluated at 1.3 documents per cell and reported as a mechanism-level
bound rather than a deployment-robust headline.
Table 2: Partition and shard recovery on native Faiss and
unmodified vector stores.
System Routed Object Index Type Queries Top-1
Faiss 1.7.2†Partition mmap IVF 1 1.000
Qdrant 1.18.3 Custom shard Flat 1 1.000
Custom shard HNSW 1 1.000
20×shard HNSW 1 0.995
Milvus 2.5.27 Partition key IVF 1 0.983
15 1.000
†Per-partition segment model using native Faiss over a 100,000 chunk corpus. Other
rows represent unmodified deployments over twelve routes. Access prerequisites follow
Section 2.
instead identifies the hash bucket.
Unmodified vector stores.Table 2 evaluates partition recov-
ery across native Faiss and unmodified Qdrant and Milvus
deployments. In Qdrant, custom sharding exposes the target
shard from a single victim query under both Flat and HNSW
index backends, achieving top-1 recovery of 1.000 in the de-
fault configuration and 0.995 when shard capacity is increased
by20×. Milvus partition-key routing achieves top-1 recov-
ery of 0.983 from a single retrieval and 1.000 when fifteen
retrievals are aggregated. In Qdrant, the routed-shard signal
therefore persists under both evaluated inner-index backends,
showing that coarse shard recovery does not depend on the
traversal details of those two backends.
Scaling route cardinality.To isolate routing leakage from
the specific twelve-route configurations, we scale a native per-
partition Faiss index across P∈ {128,256,512,1018} over a
100,000 chunk corpus. A single query isolates the physical
partition with top-1 accuracy of 1.00 across all values of P,
including P=1018 , where random guessing yields approxi-
mately 0.1%.
Page residency as a passive cold-start channel.An adver-
sary with file read permissions can query OS page-cache
residency through nonblocking interfaces such as mincore or
preadv2(RWF_NOWAIT) . Although this approach identifies
recently accessed segments without fine-grained cache tim-ing, page residency is monotonic and cannot be reset by an
unprivileged observer. It therefore succeeds during cold start
but rapidly loses discriminative power as additional segments
become resident. Flush+Reload provides the reset that page
residency lacks and serves as our primary partition measure-
ment primitive.
These findings establish the strongest exposure in our threat
model. When an application explicitly routes sensitive meta-
data to distinguishable shared physical objects, the physical
route is recoverable from a single retrieval without semantic
calibration or fine temporal precision. Recovering the corre-
sponding logical filter value additionally requires the physical-
to-logical mapping described in Section 2.
4.3 Region Recovery: Semantic Routing
When a vector store does not perform explicit metadata rout-
ing, the unordered IVF probe set can still reveal a high-level
semantic region. The relevant property is not whether an indi-
vidual V oronoi cell has an intrinsic human-readable interpre-
tation, but whether the query-dependent probe pattern aligns
with an application-relevant label taxonomy. We therefore
evaluate both the end-to-end cache attack and the structural
alignment between labels and ANN routing.
As an initial baseline, geometric IVF cells capture topical
structure in our default corpus. A retrieved cell predicts a
TF-IDF topic with top-1 accuracy of 0.56 at42.6 documents
per cell, rising to 0.90 as the cells become finer at nlist=4096 .
Against author-assigned OpenReview primary_area labels
with 53classes, defined independently of both embedding
and clustering, cell identity achieves 0.33 accuracy against
approximately 2%random. The central security question is
whether unordered probe sets expose application labels in
realistic knowledge bases.
8

4.3.1 Enterprise Taxonomies and Single-Genre Controls
We construct a multi-domain enterprise knowledge base com-
prising 3,660 chunks from three distinct sources: PubMedQA
biomedical literature [13], ECtHR legal proceedings [4], and
Enron corporate communications [16]. Department labels
are defined entirely outside the embedding pipeline. The ad-
versary calibrates observed probe sets using labeled queries
and is evaluated on held-out queries through stratified cross-
validation.
From a single retrieval per query, the measured cache-hit
set recovers the target department with top-1 accuracy of 0.97
and a 95% confidence interval of [0.94,0.98] , against a 0.33
random baseline. Relying only on the transient first-touch
temporal feature reduces label recovery to 0.80. Exact-cell
isolation is unnecessary for this task because neighboring
V oronoi cells frequently share the same departmental label. A
balanced 4,500 chunk replication achieves 0.973 accuracy at
set recall 0.993.
The measurements above run native in-process Faiss. On
an unmodified Milvus v2.5.27 deployment serving the same
balanced knowledge base, a co-located container recovers
the department at 0.969[0.935,0.982] from one retrieval and
one probe round, against 0.964 for a paired native-Faiss arm
replaying the identical query sequence over Milvus’ own
inverted lists. The serving stack does attenuate the spatial
channel, lowering set recall from 0.943 to0.830 and preci-
sion against the true probe set to 0.53, but a department is a
majority vote over roughly thirteen observed cells and absorbs
both the missing and the spurious ones (Appendix H.2).
To verify that recovery does not arise purely from cross-
genre stylistic differences, we evaluate finer taxonomies
within single-source corpora. We divide the LEDGAR le-
gal contract corpus [5,30] into its ten most frequent provision
types, partition ECtHR legal facts by the ECHR article at
issue, and group PubMedQA abstracts by MeSH topic. End-
to-end classification within a single source ranges from 0.38
to0.68. The LEDGAR deployment reaches 0.68 against a
0.125 majority baseline, while the eight-class ECtHR bench-
mark reaches0.38at set recall 0.997.
These differences reflect label-to-index alignment rather
than corpus genre alone. LEDGAR cells are more strongly
aligned with contract provision labels than ECtHR cells are
with article labels. Similarly, relabeling one fixed index from
five coarse Usenet groups to eighteen finer subclasses reduces
perfect-probe recovery from 0.79 to0.60, while corpus con-
tents, embeddings, and index structure remain unchanged.
Figure 3 makes this relationship explicit. Across twelve
label and index configurations, held-out recovery using the
true probe set closely matches the corresponding full-corpus
oracle map, with a ratio of 0.94 to1.01 and Pearson r=0.999 .
The oracle is a full-corpus reference that captures the label-to-
index alignment available to this mapping procedure. It is not
an attacker capability. The adversary instead estimates this
0.4 0.6 0.8 1.0
offline oracle recovery0.40.60.81.0held-out calibrated recoveryy=x
r=0.999
ratio ∈[0.94,1.01]3-genre department
legal-8 article
legal-6 article
medical-12 MeSH
nlist
128
256
512Figure 3: Held-out calibration using the true IVF probe set
versus the corresponding full-corpus cell-to-label oracle.
mapping using known-label queries. Five labeled calibration
queries from a target department yield 0.71 to0.87 recovery,
while 10to20queries restore 0.95 to0.97. Without calibra-
tion examples for a held-out department, the classifier cannot
name that department.
Semantic-region recovery also scales to larger indices.
On a 100,000 chunk PubMedQA index with nlist=2048 ,
Flush+Reload narrows the 2,048 IVF cells to an average of
8.5candidate cells with set recall 0.997 . Temporal order re-
covery on the same index falls to top-1 0.257 because shorter
inter-list scan intervals are harder for the timed probe to re-
solve. This contrast reinforces the central distinction between
the two channels: spatial set recovery depends primarily on
membership in a sparse probe footprint, whereas exact-cell
recovery depends on transient timing precision.
4.4 Exact-Cell Recovery: Temporal Refine-
ment
Unordered set narrowing bounds the candidate space but does
not identify the retrieved cell. In our default index, a perfect
probe set contains nprobe=8candidates, so uniform within-
set guessing succeeds at 0.125 . Measured Flush+Reload nar-
rows approximately 120populated cells to an average of 13.3
candidates at set recall 0.92, while uniform within-set guess-
ing reaches only 0.04 top-1. Exact-cell recovery therefore
requires the traversal-order signal formalized in Section 3.
The rank distribution defines an algorithmic recovery ceil-
ing independent of cache measurement. On the replay build,
the first probed cell contains the retrieved result with proba-
bility 0.61, while the first three probed cells contain it with
probability 0.86. Against a controlled replay of the exact or-
dered access sequence, timed Flush+Reload reaches top-1
0.56 and top-3 0.76, showing that the probe can recover most
of the available ordering signal under favorable timing.
9

Table 3: Recovery of the retrieved IVF cell from unordered
spatial and ordered temporal observations.
Observation Mode Set Recall Mean|C|Cell Top-1 Cell Top-3
Unordered Footprint Only
Perfect probed set 1.000 8.0 0.125†N/A
Measured Flush+Reload set 0.920 13.3 0.040†N/A
First-Touch Temporal Order
Analytical rank ceiling 1.000 N/A 0.610 0.860
Measured replayed sequence 0.995 N/A 0.560 0.760
Native Faiss (R=200) 0.990 8.3 0.450 0.760
Native Faiss (single traver-
sal)1.000N/A0.330N/A
Observable Baseline
Response size and latency N/A N/A 0.027 N/A
K≈120 populated cells with random exact-cell baseline 0.8%.†Uniform within-set
guess. Replay and native Faiss benchmarks use separate index builds with
corresponding rank ceilings. The single-traversal row is the primary threat-model result;
R=200 characterizes temporal recovery when the same victim query is executed
repeatedly.
Against native in-process IndexIVFFlat.search() with
Faiss OnDiskInvertedLists , a single retrieval recovers the
retrieved cell with top-1 accuracy of 0.33, approximately
41× above random guessing. Repeating the same query with
R=200 permits denser temporal sampling and raises recovery
to0.45, corresponding to approximately 76% of that build’s
rank ceiling. Querying abstracts with their own titles is a near-
duplicate mapping, so we repeat the measurement on diffuse
LLM-written questions over the same index. A paired cam-
paign covering both workloads at both repeat widths shows
that the diffuse penalty falls on the rank ceiling rather than on
the probe: the ceiling drops from 0.5953 to0.520 (p=0.011 ),
while end-to-end recovery is statistically indistinguishable be-
tween workloads at either width, and each workload retains
the same fraction of its own ceiling (Appendix D.1).
Query replay should not be conflated with the operational
requirements of spatial set recovery. A repeat-width sweep
shows that a single traversal is the most efficient operating
point in terms of victim executions, while repeated execution
is useful for characterizing recoverable temporal capacity at
higher sampling resolution. Exact-cell recovery is therefore
possible from a single execution, but it remains substantially
more timing-sensitive than semantic-region recovery.
4.5 Document Recovery and Structural
Bounds
The finest target granularity is the identity of the retrieved
document. We treat document recovery as a mechanism limit
rather than a primary deployment headline because identify-
ing a cell approaches identifying a document only when cell
occupancy approaches one.
Across controlled IVF configurations spanning 128to4096
cells and 5,459 to36,708 documents, spatial set recovery re-
mains stable, with recall between 0.99 and1.00 and candidate
counts close to nprobe. Order pinning remains between 0.42and0.56 across most configurations, degrading when very
short inverted lists compress multiple successive accesses into
one polling interval.
All ranking inputs are attacker-computable: the cache trace
supplies the recovered cell order, while the mapped index
supplies the centroids and stored vectors. We use the centroid
of the earliest-touched cell as a surrogate for the unavail-
able query embedding; no victim query embedding or victim-
computed query-to-document score is used (Appendix D.2).
Under this ranking, top-5 document recovery improves as
mean cell occupancy declines, rising from 0.06 at approxi-
mately 43documents per cell to 0.66 at1.3documents per
cell. Holding nlist=4096 fixed while expanding the corpus
to36,708 chunks raises mean occupancy to 9.0documents
per cell and reduces top-5 recovery to 0.34. When nlistscales
with corpus size according to the standard Faiss sizing heuris-
tic, document top-5 recovery remains between 0.19 and0.25
across the evaluated corpus sizes.
These results establish a structural boundary. Spatial region
leakage persists as the corpus grows because the probe set
remains sparse, whereas document recovery depends on how
closely cell occupancy approaches document-level granular-
ity. We therefore report the 0.66 result as a mechanism-level
bound in an unusually sparse-cell regime rather than as a
general production vulnerability.
4.6 Comparison with Observable Outputs
A hardware side channel is most consequential when it adds
information beyond what ordinary service outputs already
reveal. We therefore compare our attack with a deliberately
strong response-side baseline that combines execution latency
with output-correlated size features. We train two models
using query-disjoint validation splits: anisolatedobserver
given the byte and token length of the top-1 retrieved chunk,
and aresponseobserver given aggregate size features over the
ten returned chunks. These models provide an upper reference
for output-correlated leakage without assuming that every
deployment exposes these quantities directly to a passive
network observer.
The response baseline is already strong for coarse labels
when document lengths correlate with class. In the enter-
prise corpus, response features recover department at 0.915 ,
compared with 0.97 from the cache channel. Across twelve
MeSH categories, the baseline reaches 0.365 , while on the
more length-uniform ECtHR task it reaches 0.248 , compared
with 0.38 from cache monitoring.
The gap becomes substantially larger at finer granularities.
From a single retrieval, exact-cell recovery reaches 0.33 from
the cache trace but only 0.027 from response size and timing.
At document granularity, the response observer reaches top-5
accuracy of only 0.003 . Coarse semantic labels can therefore
correlate strongly with ordinary outputs, while the cache trace
10

adds substantially more distinguishing signal at finer routing
granularities.
Partition recovery presents an even clearer contrast. The
physical partition is recovered at or near 1.00 from a single
query, while size-and-latency inference degrades substantially
as route cardinality grows. Suppressing response-correlated
size leakage would address this baseline, but it would not
remove the independent index access-pattern channel.
4.7 Robustness under Serving Conditions
Production execution effects degrade temporal correspon-
dence earlier than they erase spatial set membership. Figure 4
summarizes the boundaries this imposes.
Concurrent co-resident load.We evaluate concurrent query
execution with N∈ {0,1,2,4} background processes query-
ing the same shared index on separate cores of one CCX.
A single concurrent worker removes much of the first-touch
temporal signal because accesses from multiple processes
become indistinguishable in the shared cache state. The un-
ordered spatial set remains substantially more stable, although
heavier concurrent activity enlarges the observed candidate
set and reduces classification precision.
Thread placement and execution parallelism.Order pin-
ning relies on a stable correspondence between traversal rank
and first-touch timing. We evaluate OpenMP thread count,
victim core placement, Faiss parallel_mode , and request
batching over a fixed index. Increasing the worker thread
count while keeping execution on one core produces negli-
gible change. Allowing a serving thread to execute across
three physical cores removes roughly half of the temporal
signal, while intra-query list parallelism and request batching
degrade it further. Under combined batching and list-parallel
execution, spatial set recall eventually falls to 0.21. Tempo-
ral recovery therefore benefits from execution paths in which
memory accesses retain a stable relationship to traversal order.
Vector compression and memory layout.Production sys-
tems frequently apply vector quantization. Across a 32×
range of list sizes, spatial set narrowing remains comparatively
stable across raw and compressed layouts. Order pinning sur-
vives raw and scalar-quantized representations but degrades
under Product Quantization because shorter list scans reduce
the temporal separation between successive first touches. The
rank ceiling remains strong and even increases slightly, so
the lost recovery reflects reduced temporal separability rather
than weaker algorithmic ordering.
These findings refine the hierarchy in Table 1. Spatial rout-
ing footprints are not immune to operational noise, but they
remain observable under conditions that remove useful tem-
poral ordering. The set channel itself degrades once sufficient
parallel activity substantially densifies the monitored foot-
print.4.8 Free-Running Observation and Attribu-
tion
The preceding evaluations synchronize the monitoring win-
dow with victim execution. Removing that assumption and
letting the adversary poll continuously separates two objec-
tives: decoding the semantic region of observed retrieval ac-
tivity, and attributing that activity to a designated victim when
multiple query streams share the index.
Unsynchronized arrival detection.The adversary continu-
ously sweeps all nlistlist heads, recording timestamps and hit
counts per iteration, while the victim independently records
execution windows for evaluation only. Without background
traffic, the detector identifies 96.9% of victim queries at
99.0% precision. Detection occurs approximately 321µ s after
query start, which is later than the approximately 0.19 ms
native IVF traversal. A free-running detector therefore cannot
retroactively arm a high-resolution temporal probe for the
same one-shot query, although it remains useful for persistent
activity and post-query spatial observation.
Asynchronous region decoding.We evaluate the free-
running spatial probe against a 4,500 chunk enterprise in-
dex, requiring one department prediction per detected event.
Without background traffic, the adversary identifies the de-
partment of 0.94 to0.95 of victim retrievals without query-
window synchronization, compared with approximately 0.96
in the synchronized setting. With four concurrent background
workers querying the same index, victim-query department
recovery remains 0.921 , while stream-level recovery remains
0.956 . Although the attacker observes only part of the active
probe set in free-running mode, region classification aggre-
gates evidence across multiple cells and therefore tolerates an
incomplete spatial footprint.
Victim attribution under concurrent traffic.Decoding an
observed retrieval does not identify who issued it. Under
N=0,1,2,4 background streams, the fraction of attacker
outputs that both belong to the designated victim and carry the
correct semantic class falls from 0.97 to0.48,0.32, and 0.20.
These values closely track the victim’s share of aggregate
retrieval traffic, 1.00,0.47,0.31, and 0.19, multiplied by the
event-level decoding rate. Varying the background request
rate causes attribution accuracy to track the resulting traffic
share. Once several indistinguishable query streams share the
same index structures, blind free-running timing therefore
carries little ownership information beyond that share.
Persistent structure can provide an association cue when
the victim differs from background streams in partition coher-
ence or request rate, but equally persistent workloads remain
ambiguous (Appendix G.3).
4.9 Session-Level Trajectory Reconstruction
Per-query region leakage can compound when retrievals form
a coherent multi-hop reasoning session. We evaluate trajec-
11

0 1 2 4N noise processes0.000.250.500.751.00top-1 / recallset narrowing
order pinning
within-set guess(a) Co-residents
1t/1c 3t/1c 1t/3c 3t/3c list-
parbatch
8both(b) Victim serving
1 2 4 816
queries per call(c) Batch size
1 4 16 200victim repetitions R (log scale)(d) Probe phase
all obs.
clean start
Flat
1536 BSQ8
384 BPQ96
96 BPQ48
48 B(e) Code layout
Figure 4: Impact of serving conditions on spatial and temporal side-channel evidence. Circular markers denote spatial set metrics,
square markers denote temporal order recovery, and dotted lines indicate uniform within-set baselines. Each subplot is evaluated
against its own index configuration and rank ceiling.
tory reconstruction assuming that the observations have al-
ready been associated with one session, complementing the
attribution limits measured above.
We evaluate 150six-hop IRCoT [29] trajectories, generated
by the same local Llama 3.2 model served through Ollama
(llama3.2:latest ) [22,24] that writes each follow-up query
from the retrieved context, across 12semantic regions of the
enterprise corpus. We compare independent per-hop decoding
with a Viterbi sequence decoder whose transition probabilities
come from the geometry of the shared index.
Without background traffic, one spatial observation per
retrieval reconstructs the complete trajectory at 0.99 exact
match. Under four concurrent query streams, independent
decoding falls to 0.007 because moderate per-hop error com-
pounds across six decisions, while the sequence decoder
reaches 0.39 to0.43 with one observation per hop and 0.61 to
0.63 with nine. Appendix G.4 shows that uniform, coherence-
only, prior-only and shuffled controls do not explain the gain,
so session structure amplifies noisy region observations with-
out removing the attribution limit established above.
4.10 Generality across Stacks, Hardware, and
Algorithms
We finally examine which aspects of access-pattern leakage
persist across software stacks, microarchitectures, and ANN
structures.
Physical memory sharing is the prerequisite.Mappings
through the same pathname, hardlinks to the same inode, and
hardlinks retained after unlinking the original pathname all
produce measurable leakage, whereas byte-identical private
copies produce no detectable hits, including across separate
containers (Appendix H.1). The channel requires physical
index sharing rather than matching file contents.
A second serving stack and microarchitecture.Against a
standalone Milvus deployment, which serves serialized Faiss
IVF indices through Knowhere, spatial set monitoring nar-rows 101cells to 10.9 candidates at recall 0.75, while use-
ful first-touch ordering disappears behind the approximately
400ms serving stack (Appendix H.2). On an Intel Core i9-
14900K, spatial recovery again remains near perfect while
temporal recovery reaches about half of the corresponding
rank ceiling, against roughly three quarters on AMD Zen 2
(Appendix H.3).
Generalization to graph-based ANN search.Na-
tive Faiss HNSW leaks a semantic region from live
IndexHNSWFlat.search() at top-1 0.375 , rising to 0.525
once a Faiss-matching traversal exposes the graph adjacency
that Faiss does not memory-map (Appendices H.4 and H.5).
Because graph nodes are documents, expansion order can
reach document identity directly, but only under a padded
adjacency layout. Faiss’ native packing places several
node adjacency records on one page, prefetching merges
their observations, and document recovery falls from top-5
0.433 to0.049 while region recovery is nearly unchanged
(Appendix H.6).
Across every serving stack, index family, microarchitecture,
corpus scale and code layout we evaluate, query-dependent
routing produces a sparse spatial footprint that outlives fine
temporal ordering. This asymmetry is the evaluation’s central
result.
5 Discussion and Defenses
The computational cost of defense mirrors the robustness
hierarchy of the side channel. Because traversal ordering can
be disrupted without altering the set of evaluated candidates,
fine-grained temporal leakage is comparatively inexpensive to
suppress. Spatial membership presents a different challenge.
As long as a query traverses a query-dependent subset of
shared physical index pages, the touched memory footprint
continues to reveal routing information. Hiding this spatial
footprint therefore requires either reducing the dependence
12

1× 2× 4× 8× 16×
scan overhead (log scale)0.20.40.60.81.0label top-1
department
ECHR articleFigure 5: Semantic-label recovery under increasing query-
independent coverage, read with an ideal observer so that what
remains is the information carried by the defended routing
pattern.
between memory access patterns and the query or eliminating
physical observability across trust boundaries.
5.1 Defenses
Disrupting temporal correspondence.Randomizing the or-
der of the selected IVF cells preserves the returned top- kand
adds only 2.5% latency, while reducing calibrated exact-cell
recovery from 0.437 to0.147 , approximately the set-only
level. Batching and parallel execution can create similar in-
cidental temporal disruption but are not formal defenses. In-
dex dynamics are not a defense either: appending documents
leaves the calibrated cell-to-label map intact, and retraining
the coarse quantizer forces a recalibration that about 30la-
beled queries restore (Appendix C.2).
Masking spatial routing.Reordering cannot hide the un-
ordered probe set. Figure 5 shows that partial query-
independent coverage leaves substantial semantic leakage,
while full coverage approaches the majority baseline at 14×
to69× end-to-end latency (Appendix I.1). Explicit metadata
routing has the same structure: hiding the selected partition
requires querying all partitions, a fixed query-independent
superset, or an oblivious traversal [27, 37].
Removing the observation prerequisite.Private index pages,
or access controls that prevent the adversary from mapping the
serving inode, remove the shared-page Flush+Reload channel.
Separating attacker and victim into disjoint LLC domains
removes the tested cache observation on our AMD system,
although file-based page-residency leakage remains possible
when the attacker can still open the index. Appendix H.1 gives
the deployment controls and Appendix I.2 their measured
costs, including retrieval-parameter tuning and the limits of
victim-side detection.5.2 Limitations and Scope
Attribution.The channel identifies retrieval activity more
readily than its owner. Without an external query window or a
distinguishing workload feature, designated-victim attribution
follows traffic mixing among concurrent streams; persistent
structure helps only when competing workloads differ.
Fine-grained recovery.Exact-cell recovery requires stable
first-touch timing and degrades under concurrency, migration,
parallelism, batching, and compact layouts. Document recov-
ery additionally requires low cell occupancy; under Faiss-
style corpus sizing its top-5 recovery remains 0.19 to0.25,
so we treat the 0.66 sparse-cell result as a mechanism-level
bound.
Coverage.Our IVF experiments primarily exercise Faiss di-
rectly and through Milvus’ Knowhere/Faiss serving path;
Qdrant validates coarse partition routing and native Faiss
HNSW provides a second ANN family. We evaluate AMD
Zen 2 and Intel Raptor Lake CPUs and corpora up to 100,000
chunks; ARM, GPU-resident indices [14], and additional vec-
tor engines remain future work.
5.3 Conclusion
Vector retrieval derives its performance from query-dependent
pruning, and in shared-index deployments this pruning leaves
query-dependent physical access patterns whose privacy im-
plications follow a clear hierarchy. Coarse spatial routing is
the most robust leakage we observe: explicit metadata rout-
ing exposes physical partitions from a single retrieval, while
unordered ANN probe sets can reveal calibrated semantic
regions and remain observable without synchronized query
windows. Fine temporal routing can expose finer retrieval
identity, including exact IVF cells and, under favorable lay-
outs, document-level information, but degrades much earlier
under concurrency, thread migration, compact layouts, and
serving noise.
This empirical asymmetry also determines defense cost.
Scan order can be randomized at only 2.5% latency over-
head because retrieval correctness depends on which cells
are searched rather than their evaluation order. Hiding spatial
routing is substantially more expensive because it requires
reducing the dependence between the query and the accessed
set, incurring 14× to69× latency under full coverage in our
experiments, or removing shared physical observability across
trust domains. Shared-index deployments should therefore
treat access-pattern privacy as part of the security cost of
sharing one physical ANN index.
References
[1]Andreea-Elena Bodea, Stephen Meisenbacher, Alexan-
dra Klymenko, and Florian Matthes. SoK: Privacy risks
13

and mitigations in retrieval-augmented generation sys-
tems. InIEEE Conference on Secure and Trustworthy
Machine Learning (SaTML), 2026.
[2]Erik Bosman, Kaveh Razavi, Herbert Bos, and Cristiano
Giuffrida. Dedup est machina: Memory deduplication
as an advanced exploitation vector. InIEEE Symposium
on Security and Privacy (S&P), 2016.
[3]David Cash, Paul Grubbs, Jason Perry, and Thomas Ris-
tenpart. Leakage-abuse attacks against searchable en-
cryption. InACM SIGSAC Conference on Computer
and Communications Security (CCS), 2015.
[4]Ilias Chalkidis, Ion Androutsopoulos, and Nikolaos Ale-
tras. Neural legal judgment prediction in English. In
Annual Meeting of the Association for Computational
Linguistics (ACL), 2019.
[5]Ilias Chalkidis, Abhik Jana, Dirk Hartung, Michael Bom-
marito, Ion Androutsopoulos, Daniel Martin Katz, and
Nikolaos Aletras. LexGLUE: A benchmark dataset for
legal language understanding in English. InAnnual
Meeting of the Association for Computational Linguis-
tics (ACL), 2022.
[6]Ruyi Ding, Tianhong Xu, Xinyi Shen, Aidong Adam
Ding, and Yunsi Fei. MoEcho: Exploiting side-channel
attacks to compromise user privacy in mixture-of-
experts LLMs. InACM Conference on Computer and
Communications Security (CCS), 2025.
[7]Matthijs Douze, Alexandr Guzhva, Chengqi Deng, Jeff
Johnson, Gergely Szilvasy, Pierre-Emmanuel Mazaré,
Maria Lomeli, Lucas Hosseini, and Hervé Jégou. The
Faiss library.arXiv preprint arXiv:2401.08281, 2024.
[8]Faiss developers. Indexes that do not fit in RAM. Faiss
Wiki, https://github.com/facebookresearch/
faiss/wiki/Indexes-that-do-not-fit-in-RAM ,
2024. Accessed August 26, 2026.
[9]Zibo Gao, Junjie Hu, Feng Guo, Yixin Zhang, Yinglong
Han, Siyuan Liu, Haiyang Li, and Zhiqiang Lv. I know
what you said: Unveiling hardware cache side-channels
in local large language model inference. InUSENIX
Security Symposium, 2025.
[10] Daniel Gruss, Erik Kraft, Trishita Tiwari, Michael
Schwarz, Ari Trachtenberg, Jason Hennessey, Alex
Ionescu, and Anders Fogh. Page cache attacks. InACM
SIGSAC Conference on Computer and Communications
Security (CCS), 2019.
[11] Chenchen Gu, Xiang Lisa Li, Rohith Kuditipudi, Percy
Liang, and Tatsunori Hashimoto. Auditing prompt
caching in language model APIs. InInternational Con-
ference on Machine Learning (ICML), 2025.[12] Mohammad Saiful Islam, Mehmet Kuzu, and Murat
Kantarcioglu. Access pattern disclosure on search-
able encryption: Ramification, attack and mitigation. In
Network and Distributed System Security Symposium
(NDSS), 2012.
[13] Qiao Jin, Bhuwan Dhingra, Zhengping Liu, William W.
Cohen, and Xinghua Lu. PubMedQA: A dataset for
biomedical research question answering. InConference
on Empirical Methods in Natural Language Processing
(EMNLP-IJCNLP), 2019.
[14] Jeff Johnson, Matthijs Douze, and Hervé Jégou. Billion-
scale similarity search with GPUs.IEEE Transactions
on Big Data, 7(3):535–547, 2021.
[15] Georgios Kellaris, George Kollios, Kobbi Nissim, and
Adam O’Neill. Generic attacks on secure outsourced
databases. InACM SIGSAC Conference on Computer
and Communications Security (CCS), 2016.
[16] Bryan Klimt and Yiming Yang. The Enron corpus: A
new dataset for email classification research. InEuro-
pean Conference on Machine Learning (ECML), 2004.
[17] Kubernetes Authors. Persistent volumes. Kubernetes
Documentation, https://kubernetes.io/docs/
concepts/storage/persistent-volumes/ , 2026.
Last modified June 17, 2026; accessed August 26, 2026.
[18] Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio
Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich
Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, Se-
bastian Riedel, and Douwe Kiela. Retrieval-augmented
generation for knowledge-intensive NLP tasks. In
Advances in Neural Information Processing Systems
(NeurIPS), 2020.
[19] Fangfei Liu, Yuval Yarom, Qian Ge, Gernot Heiser, and
Ruby B. Lee. Last-level cache side-channel attacks are
practical. InIEEE Symposium on Security and Privacy
(S&P), 2015.
[20] Zhifan Luo, Shuo Shao, Su Zhang, Lijing Zhou, Yuke
Hu, Chenxu Zhao, Zhihao Liu, and Zhan Qin. Shadow in
the cache: Unveiling and mitigating privacy risks of KV-
cache in LLM inference. InNetwork and Distributed
System Security Symposium (NDSS), 2026.
[21] Geoff McDonald and Jonathan Bar Or. Whisper Leak:
A side-channel attack on large language models.arXiv
preprint arXiv:2511.03675, 2025.
[22] Meta. Llama 3.2 Model Card. https:
//github.com/meta-llama/llama-models/blob/
main/models/llama3_2/MODEL_CARD.md , 2024.
Accessed August 26, 2026.
14

[23] John X. Morris, V olodymyr Kuleshov, Vitaly Shmatikov,
and Alexander M. Rush. Text embeddings reveal (al-
most) as much as text. InProceedings of the 2023
Conference on Empirical Methods in Natural Language
Processing (EMNLP), pages 12448–12460, 2023.
[24] Ollama. Llama 3.2. Ollama Model Library, https:
//ollama.com/library/llama3.2 , 2024. Model tag
llama3.2:latest; accessed August 26, 2026.
[25] Nils Reimers and Iryna Gurevych. Sentence-BERT:
Sentence embeddings using siamese BERT-networks. In
Conference on Empirical Methods in Natural Language
Processing (EMNLP-IJCNLP), 2019.
[26] Linke Song, Zixuan Pang, Wenhao Wang, Zihao Wang,
XiaoFeng Wang, Hongbo Chen, Wei Song, Yier Jin, Dan
Meng, and Rui Hou. The early bird catches the leak:
Unveiling timing side channels in LLM serving sys-
tems.IEEE Transactions on Information Forensics and
Security (TIFS), 2025.
[27] Emil Stefanov, Marten van Dijk, Elaine Shi, Christo-
pher Fletcher, Ling Ren, Xiangyao Yu, and Srinivas De-
vadas. Path ORAM: An extremely simple oblivious
RAM protocol. InACM Conference on Computer and
Communications Security (CCS), 2013.
[28] He Sun, Shinan Liu, Siyuan Ma, Junhao Li, Mingjun
Xiao, and Wenhao Jiang. Agent-assisted side-channel
attacks on non-prefix KV cache in RAG.arXiv preprint
arXiv:2606.21842, 2026.
[29] Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot,
and Ashish Sabharwal. Interleaving retrieval with chain-
of-thought reasoning for knowledge-intensive multi-step
questions. InAnnual Meeting of the Association for
Computational Linguistics (ACL), 2023.
[30] Don Tuggener, Pius von Däniken, Thomas Peetz, and
Mark Cieliebak. LEDGAR: A large-scale multi-label
corpus for text classification of legal provisions in con-
tracts. InLanguage Resources and Evaluation Confer-
ence (LREC), 2020.
[31] Muhammad Umar, Akhilesh Parag Marathe, Mon-
ami Dutta Gupta, Shubham Jogprakash Ghosh, G. Ed-
ward Suh, and Wenjie Xiong. Efficient memory side-
channel protection for embedding generation in machine
learning. InIEEE International Symposium on High-
Performance Computer Architecture (HPCA), 2025.
[32] Pepe Vila, Boris Köpf, and José F. Morales. Theory and
practice of finding eviction sets. InIEEE Symposium on
Security and Privacy (S&P), 2019.[33] Jianguo Wang, Xiaomeng Yi, Rentong Guo, Hai Jin,
Peng Xu, Shengjun Li, Xiangyu Wang, Xiangzhou Guo,
Chengming Li, Xiaohai Xu, Kun Yu, Yuxing Yuan,
Yinghao Zou, Jiquan Long, Yudong Cai, Zhenxiang Li,
Zhifeng Zhang, Yihua Mo, Jun Gu, Ruiyi Jiang, Yi Wei,
and Charles Xie. Milvus: A purpose-built vector data
management system. InACM SIGMOD International
Conference on Management of Data, pages 2614–2627,
2021.
[34] Jan Wichelmann, Anja Rabich, Anna Pätschke, and
Thomas Eisenbarth. Obelix: Mitigating side-channels
through dynamic obfuscation. InIEEE Symposium on
Security and Privacy (S&P), pages 4182–4199, 2024.
[35] Mengjia Yan, Christopher W. Fletcher, and Josep Tor-
rellas. Cache telepathy: Leveraging shared resource
attacks to learn DNN architectures. In29th USENIX
Security Symposium (USENIX Security), pages 2003–
2020, 2020.
[36] Yuval Yarom and Katrina Falkner. FLUSH+RELOAD:
A high resolution, low noise, L3 cache side-channel
attack. InUSENIX Security Symposium, 2014.
[37] Mingxun Zhou, Elaine Shi, and Giulia Fanti. Pacmann:
Efficient private approximate nearest neighbor search.
Cryptology ePrint Archive, Paper 2024/1600, 2024.
Open Science
All code and data for this paper are open source and avail-
able at https://osf.io/qz92m/overview?view_only=
9b81f7c5002541bf82391471e865dcf8 : the Flush+Reload
probes, the victim drivers for Faiss, Milvus, Qdrant and the
partitioned-segment model, the index builders, and the analy-
sis scripts behind the reported tables, together with the mea-
surement data we retain from these runs. All evaluation cor-
pora derive from public datasets; no artifact is withheld, and
none requires confidential data.
ATemporal Probe Calibration and Measure-
ment Details
This appendix collects the measurement details needed to in-
terpret temporal order recovery. We first model the effect
of detection error and timing jitter, then explain the non-
monotonic repeat-width result, and finally quantify why larger
IVF configurations require repeated victim executions for or-
der characterization even though spatial set recovery remains
single-retrieval.
15

A.1 Measurement-Noise Model
A real timed probe observes the first-hit time τcimperfectly.
An accessed line is detected with probability pdet, an idle line
produces a false positive with probability pfp, and observed
timing is perturbed by jitter. We model the observed access
time of the rank-kcandidate as
tk=kg+N(0,σ),
where gis the temporal gap between successive list scans
andσcaptures probe jitter. We independently inject false
positives among the nlist−n probe idle cells and apply the same
earliest-observed-candidate estimator used by the attack.
The ratio σ/gdetermines how much of the ideal traversal
order survives measurement. When jitter approaches or ex-
ceeds the separation between successive list scans, distinct
traversal ranks become difficult to distinguish even if individ-
ual accesses remain detectable. False positives are particularly
damaging because the attack selects the earliest observed can-
didate from a large set of otherwise idle targets.
Across this model, approaching the rank-based recovery
ceiling requires approximately pfp≲1% ,pdet≳0.8 , and
σ≲g . These conditions are not universal thresholds for
Flush+Reload. They characterize the measurement regime
in which the ordering signal available in our IVF configura-
tions remains recoverable and motivate the serving-condition
experiments in Section 4.7.
A.2 Repeat Width and Probe Phase
Each arm of the repeat-width sweep in Section 4.4 uses a
native single-phase timed Flush+Reload capture on the same
rebuilt 5,459 -document index with nlist=128 ,nprobe=8, and
an idle CCX. Each arm contains 150trials and uses an index
whose exact-cell rank ceiling is 0.561 . Only the victim’s back-
to-back repetition countRchanges.
The pooled result is non-monotonic in R, but the effect
is explained by probe phase rather than by repetition itself.
Every trace contains an attacker-visible indicator of this phase:
the polling round in which its first cache hit appears. A first
hit in round 0indicates that the initial flush sweep overlapped
a traversal already in progress. Such overlap produces an
enlarged candidate set, many lines tied at polling round 0, and
the retrieved cell displaced behind that tied group. A later
first hit indicates a cleaner start in which the attacker observes
more of the traversal after arming the probe.
Table 4 separates these cases. The phase analysis pools the
R∈ {4,16} arms with three additional 300-trial captures of
each width on an idle CCX, yielding 2,094 trials at nlist=128 .
The poor overlap cases do not simply reverse the traver-
sal order. A mirrored estimator that selects the latest first hit
reaches only 0.02, while a query-disjoint rank-calibrated esti-
mator that learns the winner’s most likely observed positionTable 4: Repeat width, probe phase, and the balanced-
enterprise replication in a common schema.
ScopeR/ Phase Set Top-1 95% CI|C|Share
native 1 / all 1.000 0.325[.252,.408]13.0 —
4 / all 1.000 0.041[.015,.085]13.3 —
16 / all 1.000 0.068[.032,.119]12.4 —
200 / all 1.000 0.354[.277,.435]9.3 —
phase 1 / clean — 0.292[.21,.39]13.2 100%
4,16 / overlap — 0.010 — 13.1 73%
4,16 / clean —0.394[.35,.44]8.4 27%
200 / overlap — 0.027 — 12.3 25%
200 / clean — 0.496[.40,.59]8.3 75%
enterprise 1 / all 0.993 0.973[.935,.982]13.8 —
200 / all 0.987 0.988[.966,.996]9.8 —
Note.Native and phase top-1 denote exact-cell recovery; enterprise top-1 denotes
department recovery. “Overlap” indicates the first hit occurs in round 0; “clean”
indicates round≥4. Intervals are binomial 95% CIs, and|C|denotes mean candidate
count.
reaches 0.10 against an approximately 0.08 within-set guess.
In overlap traces, the retrieved cell is instead displaced toward
the middle of the observed ranking. Its mean normalized rank
is 0.52 atR=4, compared with 0.16 atR=1.
Filtering on the attacker-visible phase indicator is more
effective. The clean subset reaches 0.394 for the pooled R∈
{4,16} traces and 0.496 atR=200 . Because only 27% of
the intermediate-width observations are clean, this filtering
increases the number of victim executions required for one
useful order observation. Explicitly arming the probe on a
query boundary moves the clean fraction from 0.17 to0.32
and pooled top-1 from 0.080 to0.137 atR=16 , consistent
with the same explanation.
The enterprise rows provide the single-query replication
used in Section 4.3.1. They use a rebuilt balanced 4,500 -
chunk knowledge base, 300trials, and the same observation
protocol. Their purpose is to show that region recovery does
not depend on the repeated execution used to characterize fine
order leakage.
A.3 Probe Budget at Larger Index Scales
The two-phase probe is used only once nlist≥256 . Its mea-
surement budget is determined by how long the attacker needs
to detect and order the monitored candidates, not by the dura-
tion of one native search.
Atnlist=128 , the single-phase probe sweeps all 128tar-
gets in 38.8µ s when measured without a victim. First hits
within one trial span a mean of 4.8polling rounds, so a traver-
sal is observed over approximately 0.19 ms, comparable to
the duration of one native search on this build. This is the
configuration used for the single-traversal exact-cell result in
Section 4.4.
At larger nlist, phase A first recovers the candidate set and
phase B polls only the approximately nprobe surviving can-
didates. A phase-B round takes approximately 0.8µs, but
detecting every traversed list requires 2,700 to 3,900 rounds,
16

or approximately 2.1to3.2ms. The reason is that detection
is lossy: a list missed during one traversal can be observed on
a later repetition of the same query.
A phase B of only a few tens of rounds, approximately
30µs, typically observes one or two lists and cannot recon-
struct a useful ranking. At nlist≥512 , such short captures
remain near the within-set guessing level even while set recall
remains 1.00. High set recall therefore does not imply that
the temporal ordering has been measured accurately.
We use 4096 phase-B rounds, approximately 3.3ms, with a
minimum count of 2and the monitored line placed at half list
depth. Phase A uses 20counting rounds below nlist=1024
and6rounds at or above it, balancing under-sampling against
consuming too much of the victim’s activity window. Because
the resulting phase B lasts more than an order of magnitude
longer than one traversal, every exact-cell measurement at
nlist≥256 uses a repeating victim with R=200 . Set narrow-
ing does not inherit this requirement.
B Partition-Recovery Details
This appendix collects three controls for explicit physical
routing. The first asks whether OS page residency provides an
alternative observation channel. The second tests whether the
cache probe remains usable as route cardinality approaches
one thousand partitions. The third validates that Qdrant shard
recovery persists under both a flat scan and an HNSW-backed
shard.
B.1 The Page-Residency Syscall Observer
The partition adversary of Section 4.2 can also observe page
residency through the kernel rather than through cache timing.
We run native Faiss searches over P=12 per-partition seg-
ments while a forked observer maps every segment read-only
and uses mincore to identify pages that have become resident
since its previous observation.
This signal works only while the index is cold. The ob-
server identifies the routed partition on approximately half of
the first ten queries. Over queries 10to50, accuracy falls to
0.075 against a 0.083 random baseline, and over the remain-
ing queries it reaches 0.00. By that point, 94% of observations
contain no newly resident page and mean segment residency
has risen from 0.35 to 1.00.
The observer also lacks a reliable reset mechanism. Calling
posix_fadvise(POSIX_FADV_DONTNEED) over all twelve
segments between queries makes only approximately 0.4%
of their pages nonresident because the victim continues to
hold the mappings. Accuracy over 200queries with this reset
attempt is 0.01.
Page residency therefore records accumulated segment
use but cannot provide the repeated reset required for long-
running observation. Flush+Reload supplies that reset andmakes the routed partition observable after the index has al-
ready become warm.
B.2 Probing at Customer-ScaleP
The large- Pexperiment in Section 4.2 uses offsets from the
exact served index. OnDiskInvertedLists offsets need not
be reproduced across an independently rebuilt index, but this
does not add an attacker requirement: the attacker maps the
same served file, so its monitored offsets are consistent with
the victim mapping by construction. Logical labels are used
only to establish evaluation ground truth.
At large route cardinality, OS readahead becomes the main
probe artifact. With many small segments, touching one mon-
itored line can fault neighboring segment pages into memory
through readahead [10]. Under the naive sequential probe at
approximately 103partitions, this artifact leaves 398parti-
tions apparently active and reduces top-1 recovery to 0.00.
We suppress this observer-induced artifact by mapping the
segments with MADV_RANDOM and probing them in a victim-
independent order. Top-1 partition recovery returns to 1.00.
The two probe variants agree for P≤256 and diverge only
near P≈103. Readahead therefore bounds the scale of the
naive measurement procedure, not the underlying physical-
routing signal.
B.3 Qdrant under Flat and HNSW Backends
Qdrant’s optimizer builds a vector index for a segment once
it crosses the configured indexing_threshold . With vec-
tor indexing disabled in our tested deployment, each shard
is searched through the populated prefix of a preallocated
vector_storage/vectors/chunk_0.mmap . This configura-
tion is favorable to a set observer because a flat scan touches
the populated vector range.
We therefore repeat the shard-key experiment af-
ter forcing HNSW indexing. The on-disk layout then
changes: an indexed segment stores vectors in an ex-
actly sized vector_storage/matrix.dat together with
vector_index/graph.bin and links_compressed.bin .
The attacker monitors the file containing the shard’s vec-
tors in the corresponding layout. In the tested Qdrant 1.18.3
deployment, these files are mode 0644.
Table 5 reports 200observations per configuration over 12
custom shard keys, with one victim retrieval per observation
and random top-1 accuracy 0.083 . The final row enlarges each
shard so that HNSW prunes aggressively and touches only a
subset of its vector storage.
The route-to-file observation is effectively diagonal in all
three tested configurations. The coarse signal therefore iden-
tifies the routed shard independently of whether these two
evaluated Qdrant configurations use a flat scan or HNSW
inside that shard. This result concerns the physical shard. In-
17

Table 5: Shard-key recovery on Qdrant 1.18.3 with and with-
out an HNSW vector index.
index points/shard top-1 top-3 set recall
disabled 110 to 209 1.000 1.000 1.000
HNSW 110 to 209 1.000 1.000 1.000
HNSW 2000 to 4200 0.995 0.995 1.000
Each row contains 200observations over 12shard keys. The monitored vector files are
chunk_0.mmapwithout indexing andmatrix.datwith HNSW.
Table 6: Semantic and rank-ceiling measurements underlying
Fig. 6.
metricn list=128 1024 4096
documents/cell 42.6 5.3 1.3
cell purity.54.65.90
topic accuracy.56.67.90
topic information 3.40 b (65%) 4.30 b (82%) 5.08 b (97%)
order top-1 ceiling.60.62.85
order top-3 ceiling.86.86.96
Topic information is H(T)−H(T|Y) , reported in bits and as a fraction of H(T) . Order
entries are ideal rank-based recovery ceilings rather than measured cache accuracy.
terpreting it as a logical shard key additionally requires the
physical-to-logical mapping described in Section 2.
CSemantic-Region Calibration and Align-
ment
The region attack depends on a different property from ex-
plicit metadata routing. IVF cells need not possess intrinsic se-
mantic labels. What matters is whether their query-dependent
probe patterns align with an application label vocabulary.
We therefore separate two questions: whether IVF geometry
carries semantic structure at all, and how closely held-out at-
tacker calibration approaches the semantic structure available
from the full corpus.
C.1 Semantic Content of IVF Cells
Table 6 sweeps the IVF granularity underlying the topic-
recovery measurements in Section 4.3. Topic labels are inde-
pendent TF-IDF clusters over title and abstract text and are
not used to train the embedding model or construct the ANN
index. “Topic acc.” predicts the retrieved top-1 document’s
topic from the majority topic of its retrieved cell, while the
information-gain column reportsH(T)−H(T|Y).
The purpose of this experiment is diagnostic rather than
attacker-facing. It quantifies how the semantic content of a
physical IVF cell changes as nlistincreases, before adding
either known-label calibration or cache-measurement noise.
C.2 Calibration under Index Churn
A deployed index is not static. We separate the two regimes
production stores actually exercise, appending documents to
1.3 5.3 42.6
documents per cell (log scale)0.50.60.70.80.91.0fraction
cell purity
topic accuracy
topic informationorder ceiling top-1
order ceiling top-3Figure 6: Semantic content and ideal rank-based exact-cell
ceilings as IVF cells become finer. Semantic structure in-
creases with finer cells, while the available traversal-order
signal remains strong across the evaluated granularities.
an existing index and retraining the coarse quantizer, and
evaluate both at the coarse-quantizer level without a cache
probe, because the question concerns the calibrated map rather
than the measurement. Offsets are taken from a live memory-
mapped index and resolved against the new file’s byte extents.
Appending documents changes nothing.Adding 5,10and
20% more documents without retraining leaves department
recovery at 0.987 against a base of 0.9867 , whether the ad-
versary reuses its stale offsets, re-derives them from its own
mapping, or recalibrates from scratch. A relocated list’s old
offset falls into free space rather than inside another list, so
no observation is mis-attributed and the adversary loses cov-
erage, from 8.0to5.4observed cells, without losing accuracy.
The appended documents win 13,25and56of600retrievals
while changing the retrieveddepartmentin none of them. This
holds for documents drawn from departments the map already
covers; a genuinely new department is a different question
that our corpus cannot pose.
Retraining forces recalibration.Retraining the quantizer
collapses recovery to the majority baseline, 0.383 . Re-
deriving offsets without recalibrating is then worse than leav-
ing them alone, because 67to76of128offsets point inside a
different cell. The cost is attributable to renumbering rather
than to churn: retraining withzeronew documents reproduces
0.9867 at the original seed, which yields a bit-identical build,
and gives 0.205 to0.408 at four other seeds. Recalibration is
inexpensive, with five labeled queries per department restor-
ing 0.936 to 0.954 and ten restoring 0.971 to 0.976.
Index dynamics therefore impose a resynchronization cost
on the adversary rather than acting as a defense. Which regime
a given store exercises depends on whether its compaction
path retrains the coarse quantizer, which we do not measure.
18

C.3 Recovery against the Full-Corpus Oracle
Map
Table 7 gives the twelve points underlying Fig. 3. We compare
held-out calibration with a full-corpus cell-to-label majority
map across four label axes and three IVF granularities. The
experiment uses the true probe sets produced by the coarse
quantizer, so cache-measurement noise is excluded. Its pur-
pose is to isolate the relationship between label-to-index align-
ment and the semantic recovery available from the routing
structure.
Theoraclecolumn is an evaluation-only full-corpus ref-
erence constructed using the complete labeled corpus. It is
not an attacker capability. Theheld-outcolumn uses the same
calibration procedure as the attack, evaluated with 20repeats
of stratified 5-fold query-disjoint cross-validation in which
no test-query label is included in calibration.
One possible confound is chunk-level leakage across folds.
The enterprise-building pipeline can create up to three chunks
from one source document, so sibling chunks may otherwise
appear on opposite sides of a split. Re-keying the folds by
the source document of the retrieved chunk leaves the three-
department result at 0.9874 , compared with 0.9875 under
chunk-keyed splitting; the clause library moves from 0.8195
to0.8181 ; and the two Usenet labelings move from 0.7853
and0.6016 to0.7825 and0.5991 . The largest change is 0.003 .
A stricter variant that also holds out the query chunk’s source
document produces no further meaningful change.
The stability is consistent with what the classifier learns.
Calibration constructs a cell-to-label map over the IVF routing
structure rather than a per-document classifier, so the pres-
ence of one sibling chunk does not directly determine a test
document’s prediction.
Across the twelve configurations, held-out recovery divided
by the full-corpus reference remains in [0.94,1.01] over abso-
lute recovery levels from approximately 0.42 to0.99. Pearson
correlation between the two is r=0.999 . Normalized mutual
information between cell and label assignments does not show
the same clear monotonic relationship with recoverability,
with Spearmanρ=0.41,p=0.19, andn=12.
These controls support the interpretation used in Sec-
tion 4.3.1: the routing structure determines how much se-
mantic alignment is available, while the attacker estimates
that structure from known-label observations and incurs an
additional loss when the probe itself is noisy.
D Exact-Cell and Document Scaling
This appendix separates two scaling axes that affect the finest
leakage granularities. First, we vary IVF granularity at a fixed
corpus size to reduce the mean number of documents per
cell. Second, we grow the corpus under both a fixed fine-
grained index and an index whose nlistscales with corpus size.The temporal probe-budget issue associated with these larger
configurations is reported separately above.
D.1 Query Workload and the Rank Ceiling
Section 4.4’s headline workload queries each abstract with its
own title, a near-duplicate mapping. We therefore ran a paired
campaign covering both workloads at both repeat widths on
one index, with the diffuse arm drawn from LLM-written
questions over the same corpus. Absolute levels are specific
to a build and a query set, as elsewhere in this paper, so each
cell is also expressed as a fraction of its own query set’s rank
ceiling, which is the comparable quantity.
The only difference that reaches significance is the ceiling
itself, 0.5953 against 0.520 (Fisher p=0.011 ). End to end the
two workloads are indistinguishable, at p=0.32 for a single
traversal and p=0.93 atR=200 , and the diffuse workload
retains at least as large a fraction of its own ceiling. A diffuse
query is therefore harder to align with the index partition, not
harder to observe.
D.2 Document-Level Narrowing versus Cell
Granularity
Every row of Table 9 is a native timed Flush+Reload capture
on the same CCX, allowing comparisons across configura-
tions without changing cache placement. Each row contains
300trials at nprobe=8. “Ceiling” denotes the build-specific
ideal rank-based exact-cell ceiling, while “order top-1” and
“order top-3” report measured cell recovery.
The “doc top-5” column ranks documents using only
attacker-computable inputs. The cache trace supplies the re-
covered cell order, while the mapped index supplies the cen-
troids and stored vectors. We use the centroid of theearliest-
touchedcell as a surrogate for the unavailable query embed-
ding; no victim query embedding or victim-computed query-
to-document score is used. The column is therefore an attack
result rather than an oracle bound.
The current “doc top-5” column reports the document-level
metric used in Section 4.5. Corpus samples in the scaling
experiment are nested and anchored on the original 5,459 -
document corpus. Across the order measurements, top-1 con-
fidence intervals are within approximately±0.05.
At fixed corpus size, set recovery remains near perfect while
reducing mean cell occupancy from 42.6 to1.3documents per
cell. Exact-cell order recovery remains between 0.42 and0.46
through nlist=2048 , then falls to 0.28 at4096 , where very
short lists reduce temporal separability. The current document-
level metric moves in the opposite direction, increasing from
top-5 0.06 to0.66 as cells approach single-document occu-
pancy.
Two independent captures of the N=5,459 ,nlist=4096
configuration yield document top-5 values of 0.663 and0.660 .
19

Table 7: Full-corpus alignment reference and held-out semantic calibration underlying Fig. 3.
label axis (classes)n list majority NMI oracle held-out held./oracle
3-source dept. (3) 128 0.34 0.37 0.99 0.99 1.00
256 0.34 0.34 0.99 0.99 1.00
512 0.33 0.30 0.99 0.99 1.00
legal-8 article (8) 128 0.18 0.32 0.48 0.46 0.96
256 0.18 0.32 0.52 0.52 1.00
512 0.19 0.34 0.54 0.54 1.01
legal-6 article (6) 128 0.23 0.30 0.56 0.53 0.96
256 0.24 0.29 0.56 0.57 1.01
512 0.23 0.30 0.62 0.60 0.98
medical-12 MeSH (12) 128 0.09 0.27 0.45 0.42 0.95
256 0.09 0.29 0.47 0.45 0.96
512 0.09 0.31 0.50 0.47 0.94
“Majority” is the label-frequency baseline. “Oracle” uses the full labeled corpus to construct the cell-to-label majority map, while “held-out” uses query-disjoint calibration. NMI is
reported as a comparator and is not the fitted quantity.
1.3 2.7 5.3 10.7 21.3 42.6
documents per cell (log scale)0.000.250.500.751.00recovery
document top-5order top-1analytical ceiling(a) Fixed corpus: cell granularity
5.5k 12k 24k 36.7k
corpus size (documents, log scale)0.000.250.500.751.00
set recall
fixed nlist = 4096
Faiss-sized nlist(b) Growing corpus: index sizing
Figure 7: Document-level narrowing across IVF granularity and corpus scale. Panel (a) varies mean cell occupancy at fixed
corpus size. Panel (b) compares a fixed fine-grained index with indices whosen listscales with corpus size.
Table 8: Exact-cell recovery for title and diffuse workloads
at two repeat widths, measured on one index in a single cam-
paign.
workloadRtop-1 95% CI top-3 % of ceiling
title 1 0.423[.367,.481]0.747 71
200 0.410[.354,.468]0.767 69
diffuse 1 0.380[.325,.438]0.720 73
200 0.417[.360,.475]0.707 80
n=300 per cell atn list=128. The rank ceiling is 0.595 for the title workload and
0.520 for the diffuse workload on this index.
The difference across the rows is therefore dominated by the
index configuration rather than repeat-capture variation.
D.3 Corpus-Scale Measurements
The remaining two blocks of Table 9 separate fixed index
granularity from index sizing that grows with the corpus.
Holding nlist=4096 fixed while increasing the corpus from
5,459 to36,708 documents raises mean occupancy from 1.3
to9.0documents per cell. The current document top-5 metric
correspondingly decreases from 0.66 to0.34, while set recallremains 1.00.
The more representative scaling experiment grows nlist
with corpus size using the Faiss√
Nsizing rule. Mean cell
occupancy then remains substantially above one document
per cell, increasing from 10.7 to23.9 across the evaluated
corpus sizes. Under these configurations, document top-5
remains between 0.19 and0.25, while measured exact-cell
top-1 remains between 0.43 and 0.54.
These measurements separate the two fine-grained leakage
mechanisms. Sparse set recovery remains stable across both
scaling axes. Exact-cell recovery is primarily limited by tem-
poral measurement fidelity, while document-level narrowing
additionally depends on how far cell occupancy approaches
one document per cell.
E Observable-Output Baseline
This appendix specifies the response-side baselines used in
Section 4.6. The purpose is not to assume that every deploy-
ment exposes the same quantities to a passive observer, but to
compare the index-side channel against deliberately informa-
20

Table 9: Exact measurements underlying Fig. 7. Each row contains 300 native trials.
configuration docs/cell ceiling set recall candidates order top-1 order top-3 doc top-5
Fixed corpus N=5,459; vary n list
n=128 42.6 0.56 0.99 8.3 0.42 0.76 0.06
n=256 21.3 0.54 0.99 8.0 0.46 0.76 0.17
n=512 10.7 0.54 1.00 8.0 0.46 0.80 0.27
n=1024 5.3 0.55 1.00 8.1 0.46 0.74 0.38
n=2048 2.7 0.59 1.00 8.8 0.45 0.77 0.56
n=4096 1.3 0.78 1.00 11.6 0.28 0.68 0.66
Growing corpus; hold n list=4096fixed
N=5,459 1.3 0.78 1.00 11.5 0.35 0.66 0.66
N=12,000 2.9 0.64 1.00 8.6 0.48 0.81 0.55
N=24,000 5.9 0.56 1.00 8.1 0.52 0.74 0.40
N=36,708 9.0 0.53 1.00 8.1 0.56 0.81 0.34
Growing corpus; size n listusing the Faiss√
N rule
N=5,459 (n=512) 10.7 0.54 1.00 8.0 0.43 0.72 0.25
N=12,000 (n=872) 13.8 0.53 1.00 8.0 0.54 0.76 0.24
N=24,000 (n=1239) 19.4 0.53 1.00 8.0 0.52 0.79 0.21
N=36,708 (n=1533) 23.9 0.53 1.00 8.0 0.51 0.80 0.19
Table 10: Exact response-side baseline measurements under-
lying Fig. 8.
metric dept. MeSH ECHR
classes 3 12 8
majority.335.093.177
isolated length.798.201.377
isolated + latency.745.140.316
response length.915.365.248
response + latency.878.203.223
Length denotes the corresponding length feature. “+ latency” adds the 5µs-jitter
scan-volume proxy. All entries use the same queries, folds, and classifier.
tive output-correlated features under identical queries, folds,
and classifiers.
E.1 Observation Model and Classifier
We evaluate two response-side feature sets. Theisolatedob-
server receives length features associated with the top-1 re-
trieved chunk, while theresponseobserver aggregates length
information across the ten returned chunks. For each fea-
ture set, the “+ latency” variant additionally includes a scan-
volume latency proxy with 5µs of jitter. All models use iden-
tical query-disjoint folds and the same gradient-boosted clas-
sifier, so differences reflect the observation model rather than
the train-test split.
Aggregation helps when class identity shifts the mean
retrieved-chunk length. The three-source enterprise corpus
and twelve-class MeSH task exhibit this property, so aggre-
gating multiple returned chunks averages away part of the per-
chunk variation. The ECHR corpus is more length-uniform,
and aggregation instead dilutes the weaker information avail-
able in one chunk.
3-genre department
medical-12 MeSH
legal-8 ECHR article(a) Length features
0 .25 .50 .75 13-genre department
medical-12 MeSH
legal-8 ECHR article(b) + noisy latency proxy
label recoveryisolated winning chunk
returned responsemajority baselineFigure 8: Response-side baselines evaluated on identical
query-disjoint folds. Open and filled markers denote theiso-
latedandresponsefeature sets of Section 4.6; gray ticks
denote the majority-class baseline.
The distinction becomes important at document granular-
ity. An observer explicitly handed the winning chunk’s own
length can exploit document-specific length variation, reach-
ing top-5 0.834 on the 5,459 -document corpus. That feature
is stronger than the aggregate response observation used for
our passive baseline. When the attacker instead simulates
each candidate’s complete top- kresponse and predicts docu-
ment identity from the resulting response length, top-5 falls
to0.003 over 5,459 documents and 0.001 over 36,708 . We
therefore report the response aggregate, rather than direct ac-
21

cess to the winning chunk’s private length, as the relevant
comparison in Section 4.6.
F Robustness under Serving Conditions
This appendix provides the measurements underlying Fig. 4.
The experiments vary co-resident activity, victim thread place-
ment, list-level parallelism, request batching, stored-code lay-
out, and probe phase. Because exact-cell recovery depends on
build-specific rank ceilings, each comparison is interpreted
within its own index build rather than by comparing absolute
recovery across independently constructed indices.
F.1 Conditions That Break Temporal Corre-
spondence
Figure 4 combines measurements from Appendices A.2, F.3,
and F.2. Error bars are 95% bootstrap confidence intervals
where available. The paired serving experiment reports un-
certainty through paired differences in Table 12, while the
remaining panels use their own capture-specific baselines.
The dotted reference in each temporal panel is the uniform
within-set guessing rate 1/|C| . Falling below this reference
does not necessarily imply absence of signal because a system-
atically reversed or displaced ranking can remain informative.
The repeat-width experiment in Appendix A.2 is the main
example, which is why we evaluate attacker-visible probe
phase separately rather than interpreting raw top-1 alone.
F.2 Concurrent Co-Resident Load
We repeat the timed attack at nlist=128 while N∈ {0,1,2,4}
background processes continuously query the same shared
index on separate cores of the attacker’s CCX. Each row
contains 300trials. The background processes are not syn-
chronized with the timed probe.
The two channels respond differently. Set recall remains at
least 0.977 , although the observed candidate set expands from
8.2to34.6 as background retrievals touch additional lists that
cannot be assigned to one query. Temporal order degrades
much earlier: top-1 falls from 0.42 without background traffic
to0.12 with one co-resident and to 0.04 to0.07 with two or
four. The cache trace merges first touches from all processes
sharing the monitored lines, weakening the correspondence
between the designated victim’s traversal rank and observed
first-hit time.
F.3 Paired Serving-Parallelism Design
Changes in temporal recovery caused by thread placement
are small enough that an unpaired comparison can be con-
founded by build and placement variation. We therefore use a
paired design for the serving-parallelism experiment. VictimTable 11: Concurrent-load measurements underlying Fig. 4a.
Nset/|C|order top-1 order top-3
0.98/8.2.42[.37,.48].82[.76,.85]
1.98/17.9.12[.08,.15].26[.21,.31]
2.98/26.3.04[.02,.06].10[.07,.14]
4.99/34.6.07[.04,.09].13[.09,.17]
Each row contains 300 trials atn list=128. Brackets denote 95% bootstrap confidence
intervals.
and attacker remain on fixed cores of one CCX, every con-
figuration uses a bit-identical index, and replicate rpresents
the same query sequence to every serving configuration. A
fixed k-means seed with single-threaded training and inser-
tion preserves centroid assignments and per-list offsets across
rebuilds. Configuration order is rotated across replicates.
Differences are bootstrapped over paired queries and ad-
ditionally tested with an exact McNemar test. The princi-
pal unbatched configurations use twelve replicates of 300
paired trials, giving 3,600 paired observations. More expen-
sive batched configurations use two or three replicates.
The paired contrasts separate thread count from core place-
ment. Moving from one to three worker threads while retain-
ing one victim core produces almost no change, with 432
discordant trials favoring one thread and 407favoring three
out of 3,600 . Expanding the victim from one to three physical
cores produces a much larger shift, with 985discordant trials
favoring the single-core configuration and 239favoring the
three-core configuration. Three threads on three cores simi-
larly produce 626versus 164discordant pairs relative to one
thread on one core.
These comparisons should be interpreted within the same
build. The paired index has an exact-cell rank ceiling of 0.561 ,
while the independent build used elsewhere has a ceiling near
0.595 . The independently captured nlist=128 row in Table 9,
constructed from the same index as this paired experiment,
agrees at approximately 0.42.
The stored-code experiment isolates a different effect. Set
recall remains approximately 0.98 as vector representations
shrink from 1536 to48bytes per vector, while order top-1
falls from 0.473 to0.147 . The corresponding rank ceiling
remains strong and increases slightly across the evaluated
code layouts, so the loss is consistent with shorter per-list
scans reducing temporal separation rather than with weaker
algorithmic rank bias.
F.4 Request Batching
Table 13 isolates batching with three victim threads on three
cores, parallel_mode=0 , and nlist=128 . Because a batch
contains several independent retrievals, the reference set itself
expands with batch size. Set recall and candidate count must
therefore be interpreted together rather than treating recall
alone as a fixed-denominator leakage metric.
22

Table 12: Exact-cell recovery under serving parallelism and stored-code layout. Panel (a) uses a paired serving experiment; panel
(b) is an independent code-layout capture.
(a) Serving parallelism and batching
thr. corespmbatch set cand. top-1 % ceil. paired drop
1 1 0 1 0.99 8.30.42676 N/A
3 1 0 1 0.98 8.2 0.419 75 0.007[−0.01,0.02]
1 3 0 1 1.00 13.0 0.218 39 0.207[0.19,0.23]
3 3 0 1 1.00 13.0 0.225 40 0.193[0.17,0.22]
3 3 1 1 0.90 7.8 0.183 33 0.235[0.21,0.26]
3 3 1 8 0.21 20.7 0.009 2 0.402[0.37,0.44](b) Stored vector code
code B/vec KB/list set cand. top-1 % ceil.
IVFFlat1536 65.4 0.98 8.4 0.473 79
IVF_SQ8384 16.4 0.98 8.7 0.470 N/A
IVF_PQ 96 96 4.1 0.98 9.7 0.280 N/A
IVF_PQ 48 48 2.0 0.98 11.1 0.147 23
Table 13: Order and set recovery across batch sizes in the
paired serving experiment.
batch reps set/|C|order throughput paired drop
1 8.998/13.0.225 1.00×N/A
2 3.438/11.9.087 1.61×.324[.29,.36]
4 3.610/16.4.074 1.91×.337[.30,.37]
8 3.764/19.7.111 2.65×.300[.27,.33]
16 2.703/45.6.072 2.71×.345[.30,.39]
All rows use three threads, three cores,parallel_mode=0, andn list=128. Paired
drops are relative to batch 1with 95% bootstrap intervals. Median per-call latency rises
from 216µs at batch 1 to 1.27 ms at batch 16, while amortized per-query latency falls
from 216 to 79µs.
Temporal recovery drops sharply after the first batching
step and remains low thereafter. The spatial interpretation
is different. Candidate count grows from 13.0 to45.6 as ac-
cesses from batch members are merged into one footprint, so
the observed set is diluted rather than simply erased. Combin-
ing batching with list-level parallelism produces the stronger
set degradation reported in Table 12, where recall falls to 0.21.
These serving configurations are therefore useful robustness
stress tests, not formal access-pattern defenses.
GUnsynchronized Observation and Session
Composition
This appendix supports the free-running experiments in Sec-
tion 4.8 and the session-level analysis in Section 4.9. The
order is deliberate. We first measure whether retrieval activity
can be detected without an orchestration channel, then sep-
arate semantic decoding from designated-victim attribution,
and only afterward evaluate what session structure adds once
observations have been associated with one trajectory.
G.1 Query-Arrival Detection
Table 14 reports one 60s free-running capture per
background-load configuration, covering approximately
2,800 victim queries per row. The threshold shown for each
row is the best operating point for that load.
Without background traffic, arrival detection reaches re-
call0.969 at precision 0.990 . Its median delay is approxi-Table 14: Free-running query-arrival detection at the best
threshold for each background load.
Nhit threshold detection recall victim-window precision delay false positives/s
0 10.969 0.990321µs 0.44
1 2 0.667 0.090 432µs 311
2 2 0.335 0.057 406µs 253
4 2 0.171 0.066 569µs 115
Each row is one 60 s capture. Delay is measured from victim-query start. With
background traffic, victim-window precision additionally depends on whether an
unlabeled event belongs to the designated victim and should not be interpreted as pure
event-detection precision.
mately 321µ s, however, which is longer than the approxi-
mately 0.19 ms native IVF search measured in our default
build. A free-running arrival detector therefore cannot arm
the high-resolution temporal probe early enough for the same
one-shot retrieval. Spatial observations do not require this
retroactive synchronization.
Once concurrent retrieval streams are present, the table
mixes two effects: detecting index activity and determining
whether that activity belongs to the designated victim. The
following experiment separates semantic decoding from this
ownership problem.
G.2 Free-Running Region Recovery
We evaluate one shared 4,500 -chunk enterprise index with
nlist=128 . Victim and background workers occupy separate
cores of the same CCX and issue Poisson-spaced queries with
a mean 20ms gap. Each row is one 60s capture over one
bit-identical index. The victim’sshareis its fraction of all
retrievals.
Theoracle-windowmeasurement selects polling rounds us-
ing the victim’s logged execution interval and is used only as a
reference. All free-running columns instead use the attacker’s
own event segmentation with an eight-round window and a
two-hit threshold selected on a separate attacker-controlled
calibration capture.
The victim uses Faiss OnDiskInvertedLists with the
prefetch pool disabled, giving a median single-call latency of
approximately 181µ s on this machine, of which about 126µ s
is the scan itself. This narrower execution window is more
23

Table 15: Free-running region-recovery measurements under-
lying Fig. 9.
background share recovery: O/D/Q/S victim
none 1.00.965/.982/.951/.966.966
none 1.00.955/.978/.938/.959.959
N=1.47.956/.983/.938/.960.477
N=1.47.955/.984/.939/.955.469
N=2.31.952/.979/.927/.951.322
N=2.31.957/.981/.934/.957.315
N=4.19.955/.985/.929/.957.200
N=4.18.948/.985/.921/.956.191
N=1, half rate.63.957/.977/.936/.957.625
N=1, half rate.63.959/.975/.939/.959.622
N=1, coherent.47.957/.976/.933/.947.471
O/D/Q/S = oracle-window / detected-window / victim-query / stream recovery. “Victim”
additionally requires the event to belong to the designated victim.
difficult for free-running observation than the approximately
650µ s path produced by the server’s 32-thread dispatch. Run-
ning the probe changes victim median latency by at most
1.6µ s over 400paired queries, under either a windowed or a
free-running probe.
The free-running spatial decoder remains accurate at the
stream level. Even with four concurrent background workers,
victim-query semantic recovery remains approximately 0.92
to0.93, while stream recovery remains approximately 0.96.
By contrast, the designated-victim metric tracks traffic share
closely: approximately 0.47 at share 0.47,0.32 at share 0.31,
and 0.20 at share 0.19.
Two controls clarify this distinction. Replacing semantic
decoding with either a uniform three-class draw or the cali-
bration prior gives stream accuracy of approximately 0.336
to0.352 , while designated-victim correctness tracks approxi-
mately 0.34 times the victim’s share. Under this blind event-
association procedure, the semantic channel therefore remains
useful while ownership information does not exceed the traffic
mixture by much.
A single-round detector is also insufficient for this spa-
tial operating point. One 21µs sweep over an approximately
180µ s retrieval captures only about one hit per round. A
threshold of two hits reaches detection recall 0.508 , and a
threshold of three reaches 0.093 , compared with 0.982 for
the sliding-window segmentation used above. The attacker
selects this window using queries it issues itself rather than
victim labels.
G.3 Attribution against Coherent Background
Traffic
Persistent activity can provide an additional association fea-
ture when one workload repeatedly favors the same physical
partition. We evaluate this case using a native Faiss victim
and co-resident background workers over P=16 shared seg-
ments. The attacker runs the multi-file set probe continuouslyTable 16: Designated-victim and active-set measurements
underlying Fig. 10.
backgroundNvictim / set victim
1 obs. 50 obs. 200 obs.
scattered 1.34/.34.92/.92.99
scattered 2.33/.33.97/.97 1.00
scattered 4.25/.25.90/.90.99
coherent 1.50/.56.56/1.00.57
coherent 2.34/.49.44/1.00.46
coherent 4.21/.47.43/1.00.51
coherent, 1/2 rate 4.35/.44.96/1.00 1.00
coherent, 1/4 rate 4.51/.43 1.00/.97 1.00
Each slash-separated entry is designated-victim top-1 / top- (N+1) active-set coverage.
Windows are non-overlapping. Active-set coverage at 200 observations was not
measured.
without a victim query window.
Each trace is divided into non-overlapping windows of n
active probe cycles. At the measured rates of approximately
4.3k active cycles and 1.7k victim searches per second, 50
observations span roughly 20victim searches. Results are
pooled across eight designated victim partitions per configu-
ration.
We compare two background models.Scatteredco-
residents choose a fresh random partition for every query.
Coherentco-residents each retain one partition of their own,
matching the victim’s persistence. The final two configura-
tions reduce the coherent background rate to one half and one
quarter of the victim’s rate.
Persistence separates the victim from scattered traffic
because only one partition accumulates consistently. With
equally persistent background sessions, however, the attacker
recovers the set of active persistent partitions much more re-
liably than it identifies which persistent peak belongs to the
designated victim. Rate differences restore a distinguishing
feature, as shown by the reduced-rate controls. Persistence
should therefore be interpreted as a session-association cue
when workloads differ, not as general tenant ownership meta-
data.
G.4 Agentic Decoder Controls
The trajectory experiment of Section 4.9 assumes that the
observations being decoded have already been associated
with one session. Every decoder is evaluated offline on the
same dumped per-hop Flush+Reload observations from 150
real six-hop trajectories, so decoder comparisons never cross
captures.
Table 17 reports two independent capture sets using the
same protocol but different background utilization. Here mis
the number of victim retrieval observations available per hop
andNis the number of concurrent co-resident streams. The
observed trajectories are highly coherent, with self-transition
probability 0.86.
24

0.2 0.4 0.6 0.8 1.0
victim share of all searches.90.925.95.9751.0region recovery
(a) Region decoding remains stable
oracle window
detected windowvictim-query coverage
stream precision
0.2 0.4 0.6 0.8 1.0
victim share of all searches0.20.40.60.81.0victim attribution(b) Attribution is share-boundedFigure 9: Free-running semantic-region recovery without a victim query window. Panel (a) reports oracle-window and attacker-
segmented recovery metrics. Panel (b) compares designated-victim recovery with the victim’s share of aggregate traffic.
1 50 2000.000.250.500.751.00attribution top-1 / set coverage
(a) Scattered background
1 50 200
(b) Coherent, equal rate
1 50 200
(c) Coherent, N=4
equal 1/2 rate 1/4 rate
active probe observations per windowN=1N=2N=4 active-set coverage
Figure 10: Persistent-partition inference under scattered, equal-rate coherent, and reduced-rate coherent background traffic. Filled
markers report designated-victim top-1; open markers report recovery of the complete set of active persistent partitions.
Four controls separate the contribution of sequence struc-
ture from prior-only prediction. A uniform transition ma-
trix reduces the Viterbi decoder exactly to the independent
decoder. A coherence-only prior, which retains the self-
transition rate but discards the index geometry, remains below
the full model at every m. Ignoring the cache observations
altogether yields an exact-match floor of 0.13, and shuffled
observations score below that floor. The gain is therefore
attributable to the observations and to the index-derived tran-
sition structure together, not to either alone.
The uniform-transition control reproduces the independent
decoder, as expected: with a flat transition matrix, Viterbi
maximization decomposes into independent per-hop deci-
sions. The improvement of the semantic-prior decoder there-
fore comes from trajectory transition structure rather than
from dynamic programming itself. The coherence-only and
prior-only controls further show that sequence structure is
useful but does not account for the full result without cache
observations.
The same qualitative relationships hold in both indepen-
dent captures. This supports the interpretation in Section 4.9:
session structure can amplify noisy semantic observationsafter session association, but it does not solve the attribution
problem measured above.
H Generality and Deployment Boundaries
This appendix examines the prerequisites and transferability
of the measured channel. We first isolate physical page and
LLC-domain sharing, then evaluate a second serving stack
and x86 microarchitecture, and finally characterize analogous
leakage in HNSW. These experiments distinguish properties
of query-dependent pruning from implementation-specific
temporal recoverability.
H.1 Physical Page and Cache-Domain Sharing
We first verify that Flush+Reload depends on shared physical
index pages rather than byte-identical contents. A victim re-
peatedly accesses one cache line of an index-like file while
an unprivileged attacker maps a candidate file and probes
the same offset. Across 10,000 iterations on the same CCX
used for the main experiments, the tested same-inode map-
25

0.0 0.5 1.0independent
sequence + semantic
uniform prior
coherence prior
prior only
modal region
shuffled obs.N=0, m=1
0.0 0.5 1.0N=4, m=1
0.0 0.5 1.0N=4, m=5
0.0 0.5 1.0N=4, m=9
full six-hop exact matchcapture A  ●    capture B  □ modal baseline: 0.13Figure 11: Six-hop trajectory recovery for decoder controls in two independent captures. Filled circles denote capture A, open
squares denote capture B, and the dotted reference is the modal-region baseline.
Table 17: Capture-A/capture-B trajectory exact-match accuracy underlying Fig. 11.
decoderN=0
m=1N=4
m=1N=4
m=5N=4
m=9
independent (per-hop argmax).99/.99.01/.00.01/.01.01/.01
sequence, semantic prior.98/.97.39/.43.57/.49.61/.63
ctrl:uniform prior.99/.99.01/.00.01/.01.01/.01
ctrl:coherence prior.95/.94.32/.35.49/.45.51/.49
prior only (constant emission).13/.13.13/.13.13/.13.13/.13
always modal region.13/.13.13/.13.13/.13.13/.13
ctrl:shuffled observations.04/.04.07/.06.03/.03.03/.03
pings produce hit fractions between 0.2501 and0.2503 . A
no-victim control and a byte-identical private copy backed by
a different inode produce no detected hits.
The implication is specific to physical sharing. Reusing the
same pathname, a hardlink to the same inode, or another ref-
erence to that inode preserves the Flush+Reload prerequisite.
Unlinking the original pathname after the attacker has already
obtained a hardlink does not remove the signal: the retained
hardlink continues to expose the same shared pages. This
control produces a hit fraction within the 0.2501 to0.2503
range of the other same-inode configurations. Copying the
same bytes into an independent file does not. This distinc-
tion motivates the threat-model requirement that attacker and
victim access the same physical index pages.
Container-level validation.We repeat the experiment with
the serving stack split across two containers. A Faiss
IndexIVFFlat worker using OnDiskInvertedLists serves
from a read-only mount in one container, while the free-
running set probe executes in another container on a different
core of the same CCX. The containers use separate mount,
PID, and network namespaces.
Across 60s and approximately 3,300 victim queries per
arm, exposing the same inode to both containers yields 2.46
hits per polling round within victim query windows and0.0002 outside them, recovering an average of 4.6of the
8probed cells. Pointing the attacker at a byte-identical pri-
vate copy instead produces zero hits across 1,763,072 probe
rounds. Container separation therefore does not remove the
channel when both containers map the same backing pages.
What the container adversary holds.The container that
mounts the shared index runs with every capability dropped.
Its effective, permitted and bounding capability sets are
identical and contain no CAP_SYS_PTRACE , so the capabil-
ity cannot be regained from inside. It occupies a sepa-
rate PID namespace in which the victim is not visible:
ptrace(PTRACE_ATTACH) against the victim’s host pid re-
turns ESRCH , and /proc/<pid>/mem returns ENOENT . It
nonetheless opens and MAP_SHARED -maps the mode- 0600 in-
dex, whereas the same container started as an ordinary user
is refused with EACCES . Access here follows the file owner’s
identity rather than privilege, and the uid separation of Sec-
tion 5.1 is what removes it.
Two controls show that both conditions are required rather
than either alone. Sharing the victim’s PID namespace with-
out the capability still fails, and granting CAP_SYS_PTRACE
without the shared namespace also fails; only both together
read victim memory. The kernel’s ptrace_scope setting is
therefore not a free variable in this configuration. On the
26

network side the container holds CAP_NET_RAW and opens an
AF_PACKET socket, yet captures none of 1,973 marker pack-
ets from its own network namespace, against 1,973 of1,976
when it shares the victim’s.
Locating the victim’s LLC domain.The attacker must also
execute in the victim’s last-level cache domain. On the AMD
EPYC testbed, an attacker that is not told the victim’s place-
ment can search the machine by probing one core from each
of the 32CCXs for 1.5s and selecting the domain with the
largest hit count. The sweep identifies the victim’s CCX in
approximately 48to49s. In one placement, the victim do-
main produces 537hits while every other domain produces
zero; with the victim on the other socket, the correct domain
produces 460hits and the next-highest domain produces one.
This measurement is specific to the tested AMD topology.
It shows that hidden initial placement is a search cost rather
than an automatic defense when the untrusted workload re-
tains broad CPU affinity.
Restricting the untrusted container to an exclusive cpuset
on a different CCX removes the tested cache observation. The
kernel rejects placement attempts outside the assigned set, and
the attacker’s sweep observes zero hits. This result establishes
physical LLC-domain separation in our testbed; it should
not be interpreted as a measurement of generic cache-way
partitioning.
Read-only mappings.Faiss opens OnDiskInvertedLists
with write access by default. A worker serving from
a genuinely read-only mount instead loads the index
using IO_FLAG_READ_ONLY , which creates a read-only
MAP_SHARED mapping of the backing inode. Read-only access
therefore does not by itself remove Flush+Reload sharing.
We do not measure higher-level Kubernetes volume plumb-
ing. Whether a particular ReadOnlyMany volume, sidecar con-
figuration, or storage plugin exposes the same host inode to
mutually untrusted containers is a deployment property out-
side this experiment.
H.2 A Milvus Serving Stack
We evaluate Milvus as a second serving stack rather
than as an independent IVF implementation. Milvus uses
Knowhere [33], which serializes and serves a Faiss IVF in-
dex in this configuration, and ground-truth offsets are derived
from the exact serialized index the server uses. Two deploy-
ments are reported here and their versions differ: the cell-level
measurement below runs on v2.5.3, and the label-level mea-
surement that follows on v2.5.27, the version Table 2 also
uses.
Cell recovery on the default corpus.We insert the same
5,459 -document corpus and issue victim queries through na-
tivecollection.search() calls over gRPC. The build’s
ideal rank ceiling is 0.595 top-1 and 0.860 top-3, close to
the native Faiss configuration. The realized side channelsdiffer substantially, however. Across 300trials, the spatial
probe narrows 101populated cells to an average of 10.9 can-
didates at set recall 0.75. Useful first-touch ordering does
not survive the complete serving path: a request takes ap-
proximately 400ms including gRPC and server coordination,
and the traversal is no longer synchronized with the exter-
nally driven microsecond-scale probe. Single-pass top-1 falls
to0.06, while the two-phase result reaches 0.125 , near the
corresponding set-only level.
Semantic region end to end.The measurement above scores
cells rather than labels. We therefore repeat it on an un-
modified milvusdb/milvus:v2.5.27 deployment serving
the balanced 4,500-chunk enterprise knowledge base of Sec-
tion 4.3.1, with the adversary in a second co-located container
mapping the same host volume read-only. Knowhere retains
115non-empty lists, and the served segment file is mode 0600
and owned byroot.
Over 300trials, one victim retrieval read through one probe
round recovers the department at 0.969[0.935,0.982] , and
five aggregation rounds give 0.971 . A paired native-Faiss arm
replaying the identical query sequence over Milvus’ own in-
verted lists, copied list by list into an OnDiskInvertedLists
file, reaches 0.964 . Both arms report the same rank ceiling and
agree on the retrieved cell and the department in every trial,
so the two serving stacks retrieve the same object. Reading
the true probe set instead of the cache trace gives 0.997.
The serving stack attenuates the spatial channel without
reaching the label. Set recall falls from 0.943 to0.830 , the ob-
served set grows from 9.7to12.9 cells, and precision against
the true probe set falls from 0.78 to0.53, so roughly half of
the cells the querynode’s co-resident roles touch are not in the
probe set at all. A department is a majority vote over that set,
and both the missing and the spurious cells are diffuse with
respect to a three-way label. Two controls separate this signal
from probe noise: with the victim idle the adversary records
no hits in 100rounds, and mapping a byte-identical private
copy at a different inode while Milvus serves records none
either.
This is the most favorable point on the alignment axis. The
gap between the true probe set and the cache trace costs about
3%here, against roughly 17% on the single-genre builds of
Appendix C.3, because three separately sourced departments
are the easiest labels this channel has to read. The result
bounds what a served store gives up at this granularity and
does not transfer to finer label classes, which we did not ingest
into Milvus.
The Milvus experiment therefore supports a narrower gen-
eralization than an independent implementation comparison.
Query-dependent spatial access survives a heavier serving
runtime, while the temporal correspondence visible in native
in-process Faiss is substantially attenuated.
27

H.3 Intel Raptor Lake
We repeat the native-Faiss attack on an Intel Core i9-14900K
system with a 36MB shared L3 cache. The knowledge base
and IVF construction match the primary experiment, with an
ideal rank ceiling of 0.595 top-1 and 0.860 top-3.
Spatial set recall remains 1.000 , compared with approxi-
mately 0.99 on the primary AMD Zen 2 system. Temporal
recovery transfers less cleanly, reaching approximately 0.30
top-1 and 0.64 top-3, or about half of the top-1 rank ceiling
rather than roughly three quarters on Zen 2.
The additional candidates are consistent with prefetch be-
havior on the Intel system. Sequential attacker probing creates
severe self-prefetch: a no-victim control reads 104of128
lines as hits. Randomizing the attacker’s probe order removes
this artifact, reducing the no-victim result to 0of128, but the
victim’s own sequential scans still pull neighboring list heads
into the shared cache and increase the measured candidate set
from approximately 8.6 to 15.
A virtualized experiment on another Raptor Lake system
produces top-1 recovery in the same range, and a matched-
ceiling synthetic corpus reproduces the qualitative gap. These
controls support the conclusion that temporal fidelity is more
microarchitecture-sensitive than set membership, without re-
quiring the stronger claim that the channel is microarchitec-
ture invariant.
Two calibrations are required when moving the probe to
this second architecture. First, the reload threshold must be
derived from the measured cross-core LLC-hit and DRAM
distributions. On the Intel system these medians are approx-
imately 150and234cycles, substantially closer than the 45
and540cycle separation on Zen 2. Second, probe order must
be randomized to suppress attacker-induced prefetch.
H.4 HNSW’s Coarse Routing Decision
HNSW does not contain the same intermediate cell hierar-
chy as IVF. Before the level-0 beam search begins, however,
greedy descent from the fixed global entry point terminates at
a query-dependent level-0 seed. We separately measure how
much information this coarse graph decision contains.
The probe monitors level-1 neighbor records only for the
148nodes that possess an upper level. The touched upper-
layer set contains approximately the same region information
as the final seed, so a set-cadence probe is sufficient and no
fine timing is required. Table 18 compares a perfect software
trace over 1,500 queries with two independent 200-query
cache captures on the padded graph layout.
The seed is readable but substantially weaker than the ex-
panded graph footprint used for region recovery. Its observed
set reaches approximately 0.14 to0.18 region top-1, while
the broader adjacency footprint reaches about 0.52 in the
corresponding HNSW experiment. The seed itself predicts a
document at only about 0.03.Table 18: Information in HNSW’s level-0 seed and its recov-
ery through the measured cache channel.
perfect software trace measured cache channel
quantity value quantity value
level-1 nodes 148 monitored targets 148
distinct seeds 124 observed nodes 4.1
seed entropy 6.2 b true descent nodes 2.9
nodes touched 2.98 descent recall.73
seed→region.264 seed observed.82/.99
set→region.233 observed set→region.144/.176
seed→document.029 perfect-trace ref..219
seed in answer region.303 majority / random.055/.008
N/A N/A shuffled set / labels.040/.030
The software trace contains 1,500 queries. Cache values are two independent 200-query
captures A/B. Shuffled sets and labels are permutation controls.
This difference follows from HNSW construction. Faiss
assigns upper graph levels probabilistically, so the 148upper-
level nodes form a sparse sample of the corpus rather than
a semantic partition. The terminal descent seed lies in the
answer’s semantic region only about 30% of the time. This
structure differs from an IVF coarse quantizer, which clusters
the same vector space, and from metadata partitioning, where
routing is defined by an explicit application key.
The seed is also nearly unaffected by efSearch , with region
values 0.261 ,0.267 , and 0.262 atefSearch=16 ,32, and 64.
Greedy upper-level descent completes before the level-0 beam
width takes effect.
H.5 Timed HNSW Adjacency Probing
Fine HNSW timing targets a different structure. A node’s
level-0 adjacency record is accessed when that node is ex-
panded, so first-touch order over adjacency records corre-
sponds to graph expansion order. Flat vector storage does not
provide the same temporal signal because vectors are read
on every distance computation. In a perfect software trace,
modal-position document top-1 from vector visit order is only
0.012, compared with 0.242 from expansion order.
Because native Faiss does not expose its graph storage
through the same mmap interface used for flat vectors, the
timed adjacency experiment uses a Faiss-matching graph
traversal over the same graph structure. Set narrowing and
order measurement use separate victim executions.
Probing all 5,459 nodes continuously would slow the vic-
tim by approximately 170× and alter the traversal being mea-
sured. We therefore first recover an unordered candidate set,
then time only approximately 31surviving nodes. The first
pass uses the set cadence, while the second pass polls the
survivors at approximately 2µs per round against an approx-
imately 48µs per-expansion gap. One complete observation
consumes 80 victim executions.
Table 19 compares two layouts at M=32 andefSearch=
32. Thenativelayout uses Faiss-style packed adjacency with
256bytes per node and approximately 16nodes per page. The
28

Table 19: HNSW document recovery from expansion order
under padded and native graph layouts.
metric padded native
observed candidates 29.8 114.8
set recall.858.944
answer in set.935.985
within-set guess 1/|C|.034.009
document top-1.130.008
document top-5.433.049
region top-1.520.505
Both layouts use 200 queries atM=32 andefSearch=32. Document predictions use
a query-disjoint calibrated position model.
paddedlayout stores one otherwise identical node record per
page to isolate the mechanism.
Naive endpoint rules do not explain the padded-layout re-
sult. The retrieved document is the last expanded node in
none of the measured trials and the first in only 0.015 . A per-
fect expansion-order trace reaches document top-1 0.242 and
top-5 0.690 , so the padded cache probe recovers part of the
available temporal information.
The native packed layout preserves the spatial signal while
largely eliminating document-level recovery. Its candidate set
is larger and set recall is higher, but multiple node records
share pages and hardware prefetching merges their observ-
able accesses. Region top-1 remains approximately 0.52 to
0.51, while document top-5 falls from 0.433 to0.049 . This
is the HNSW counterpart of the spatial-temporal asymmetry
observed in IVF.
H.6 HNSW under Load and Wider Search
Table 20 evaluates two additional HNSW dimensions on the
padded layout. The first varies concurrent HNSW query pro-
cesses accessing the same adjacency structure at efSearch=
32. The second varies efSearch without background traffic
and reports search cost and recall separately from the cache
measurement.
The load sweep is not monotonic because N=4 oversub-
scribes the free cores available on the test CCX, slowing the
victim and increasing the temporal window available to the
probe. The recovery at N=4 should therefore not be inter-
preted as evidence that additional interference improves the
underlying channel.
Increasing efSearch enlarges the observed expansion set
and reduces practical document recovery, while simultane-
ously improving retrieval recall@1 from 0.949 to0.998 . Re-
gion recovery also decreases from 0.58 to0.44. A perfect
trace retains substantially more fine-grained information, so
this parameter should be interpreted as reducing measured
recoverability rather than making traversal oblivious. It is
therefore a favorable privacy-quality tradeoff in the evaluated
configuration, but not a formal defense.Table 20: HNSW load and beam-width measurements under-
lying Fig. 12b and Fig. 12c.
(a) Co-resident load
Nobserved 1/|C|doc top-1 doc top-5 region top-1
0 29.1 0.035 0.1020.4550.580
1 71.0 0.019 0.038 0.157 0.407
2 119.5 0.013 0.074 0.115 0.360
4 68.8 0.024 0.101 0.369 0.500
(b) Beam width
efSearchobserved 1/|C|doc top-1 doc top-5 region top-1 cost / recall@1
16 15.4 0.066 0.1760.5970.580 1.00×/0.949
32 29.1 0.035 0.102 0.455 0.580 1.57×/0.986
64 56.0 0.018 0.124 0.321 0.493 2.43×/0.995
128 105.1 0.010 0.0630.1920.440 3.90×/0.998
exhaustive N/A N/A N/A N/A N/A 13.47×/1.000
Both sweeps use the padded layout and 150 trials per row. The load sweep fixes
efSearch=32. The beam sweep fixesN=0 and measures search cost and recall on
native Faiss.
I Defense Measurements
This appendix provides the exact measurements supporting
Section 5.1. We first report the privacy-cost curve for increas-
ing query-independent spatial coverage, then summarize the
measured mitigation and serving-condition results in one ta-
ble. The rows use different leakage metrics and should be
interpreted within each experiment rather than compared as
one common accuracy scale.
I.1 Leakage and Cost under Query-
Independent Coverage
The coverage defense widens the IVF scan beyond the cells
selected by the original coarse quantizer. At nlist=128 and
nprobe=8, thenearest-cellsstrategy scans the mnprobe nearest
cells, whilefixed-group coverageaugments every selected cell
with a predetermined group formed by clustering centroids
independently of the query.
Leakage is evaluated using a perfect observer of the re-
sulting accessed set. This removes cache-measurement noise
and measures only the semantic information remaining in the
defended routing pattern. The department task has random
accuracy 0.33 and majority accuracy 0.37; the eight-article
ECHR task has random accuracy 0.125 and majority accuracy
0.18.
Expanding the scan can change the returned nearest neigh-
bor because the system searches more of the index. Across
the evaluated partial-coverage configurations, changed results
correspond to a better neighbor under the underlying simi-
larity metric rather than a worse one. The defense therefore
trades computation for reduced routing dependence without
intentionally degrading retrieval quality.
Nearest-cell expansion reduces the legal-task signal pro-
gressively but leaves the coarse department signal high even
29

padded native0.000.250.500.751.00recovery
(a) Adjacency layout
0 1 2 4co-residents N
(b) Shared-index load
16 32 64 128
ef-search  (cost shown inside panel)
1.00× 1.57× 2.43× 3.90×(c) Beam widthdocument top-1 document top-5 region top-1 search recall@1Figure 12: HNSW recovery under graph layout, co-resident load, and beam width. Panels (a), (b), and (c) report the layout, load,
andefSearchsweeps, respectively.
Table 21: Coverage-cost measurements underlying Fig. 5. Leakage is evaluated from the defended access set using an ideal
observer.
three-source: department legal-8: article
coverage strategymcells cost top-1 cells cost top-1
none 1 8 1.0×0.985 8 1.0×0.464
nearest cells 2 16 1.9×0.982 16 1.8×0.434
nearest cells 4 32 3.4×0.974 32 3.8×0.362
nearest cells 8 64 6.5×0.947 64 7.4×0.242
fixed-group cover 4 46 4.8×0.921 82 8.1×0.225
fixed-group cover 8 75 7.5×0.623 110 12.3×0.178
full coverage 128 128 12.7×0.369128 11.9×0.169
after scanning half of all cells, where top-1 remains 0.947 at
6.5× scan cost. Fixed-group coverage removes more query
dependence because each selected cell expands to a query-
independent group, but the department task still reaches 0.623
at approximately 7.5× cost. Full coverage reduces both tasks
to their corresponding majority-class levels.
The cost values in Table 21 are single-threaded microbench-
marks over exactly the scanned cells. The 14× to69× range
reported in Section 5.1 is measured end to end across the
evaluated full-coverage index configurations and is therefore
not identical to the 11.9× to12.7× microbenchmark in this
table.
I.2 Summary of Measured Mitigations
Table 22 separates targeted mitigation, incidental serving ef-
fects, prerequisite removal, and attacker-induced overhead.
Not every row is a formal defense. Randomized scan order
directly targets temporal ordering; coverage targets spatial
routing; exclusive CPU placement removes the tested LLC-
sharing prerequisite; batching, parallelism, and wider HNSW
search instead reduce measured recoverability as side effects
of serving configuration.
Victim-side performance monitoring is a weak detector of
this attack. High-frequency probing reduces persistent victimthroughput by 0.6% , from 1,743 to1,732 searches per second
across paired runs, within the approximately ±5% run-to-run
variation we observe. The probe itself is more distinctive,
executing clflush and high-frequency reload timing contin-
uously, so host-side monitoring of co-resident activity is the
more promising detection point.
Randomized scan order is the clearest targeted mitigation
in this table. It leaves the selected IVF cells and returned re-
sult unchanged while reducing exact-cell recovery to approx-
imately the level available from the unordered set alone. Its
low cost follows from the fact that IVFFlat correctness does
not depend on the order in which selected lists are scanned.
Spatial coverage exhibits the opposite tradeoff. Partial cov-
erage leaves substantial semantic information in the accessed
set, while full query-independent coverage reaches the class
prior only after most or all of the pruning benefit is removed.
This distinction is why Section 5.1 treats temporal and spatial
leakage separately.
The remaining rows should not be interpreted as formal
privacy guarantees. Batching and parallel execution disrupt
measurement through interleaving; increasing efSearch broad-
ens HNSW traversal and reduces practical recoverability; ex-
clusive cpuset allocation prevents the tested shared-LLC ob-
servation by separating trust domains. None of these results
establishes generic access-pattern obliviousness outside the
30

Table 22: Measured mitigation and serving-condition effects, separated by target, leakage effect, retrieval effect, and system cost.
mechanism targeted granular-
itymeasured leakage effect retrieval effect system cost / condition
random scan order order / exact cell calibrated recovery 0.437→0.147 , close to
its set-only level 0.153 ; naive earliest-hit falls
to 0.087returned top- kun-
changed+2.5% execution time
batch 16 primarily temporal
orderorder 0.225→0.072 ; set recall 0.998→0.703
while candidate count grows 13.0→45.6unchanged serving al-
gorithm2.71× throughput; higher
per-call latency
batch + list parallelism spatial and tempo-
ralset recall 1.00→0.21 ; exact-cell top-1
0.426→0.009 in paired configurationunchanged serving al-
gorithmincremental cost not isolated
partial coverage,m=8 set / region department 0.985→0.947 can improve nearest-
neighbor result by
searching more cells6.5× scanned-set mi-
crobenchmark
full coverage set / region department 0.985→0.369 , near majority 0.37 exhaustive search over
indexed vectors12.7× scanned-set mi-
crobenchmark; 14× to69×
end-to-end latency
efSearch=128 HNSW document /
regiondocument top-5 0.597→0.192 ; region
0.58→0.44recall@1 0.949→
0.9983.9×execution time
exclusive cpuset LLC-domain pre-
requisiteattacker cannot enter victim CCX; tested cache
sweep observes no hitsno search-algorithm
changededicates CPU placement
across trust domains
index churn calibrated map append: department 0.987 unchanged; quan-
tizer retrain: 0.987→0.383 , restored to 0.971 –
0.976 by 30 labeled queriesunchanged serving al-
gorithmnot a mitigation; resynchro-
nization cost only
attacker probe load measurement over-
headnot a mitigation no retrieval change in-
tendedapproximately 0.6% victim-
throughput reduction
Before/after values should be compared only within one row because configurations and leakage metrics differ. “Incremental cost not isolated” means that the additional cost of list
parallelism and batching was not measured independently. The final row reports attack-induced victim overhead and is included only to support the detection discussion.
measured configuration.
Victim-side detection cost.The attack itself reduces
persistent-victim throughput from approximately 1,743 to
1,732 searches per second across five paired 3s measure-
ments, a change of about 0.6% . This is smaller than the ap-
proximately ±5% run-to-run spread measured on the same
system. Victim slowdown alone is therefore a weak signal
in our testbed. The attacker’s repeated clflush and reload
behavior may offer a more direct host-side detection target,
but we do not evaluate such a detector.
31