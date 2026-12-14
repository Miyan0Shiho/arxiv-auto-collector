# Aldebaran: Algorithm-system Co-design via Micro-cluster Balancing and Adaptive Query Searching for Retrieval-Augmented Generation

**Authors**: Sanjali Yadav, Udit Gupta, Tom Goldstein, Bahar Asgari

**Published**: 2026-12-08 20:52:19

**PDF URL**: [https://arxiv.org/pdf/2612.13965v1](https://arxiv.org/pdf/2612.13965v1)

## Abstract
The proliferation of Retrieval-Augmented Generation (RAG) systems has driven distributed vector datastores to unprecedented scales, where retrieval latency and throughput become critical bottlenecks. Prior work has shown that partitioning datastores and routing queries to relevant shards can reduce retrieval overheads, but leaves significant performance on the table due to load imbalance across partitions and fixed search parameters that waste compute on easy queries.
  To further improve retrieval efficiency and system throughput, we present Aldebaran, an algorithm-system co-design framework that addresses these bottlenecks through two key contributions. First, we introduce a micro-cluster balancing approach, which decouples semantic grouping from physical sharding to create equal-capacity partitions, eliminating the straggler effect that forces GPU idle time at synchronization barriers. Second, we propose an adaptive per-query nprobe selection technique via a lightweight ML model that tailors search depth to query difficulty, reducing unnecessary computation without sacrificing retrieval quality. Across diverse datastore configurations and LLM architectures, Aldebaran reduces end-to-end retrieval latency by up to 1.61x over the strongest distributed baseline and over 8x over monolithic systems, while improving recall on difficult queries from 77.5% to 91%.

## Full Text


<!-- PDF content starts -->

Aldebaran: Algorithm-system Co-design via Micro-cluster
Balancing and Adaptive Query Searching for
Retrieval-Augmented Generation
Sanjali Yadav1Udit Gupta2Tom Goldstein1Bahar Asgari1
1University of Maryland, College Park2Cornell University
Abstract
The proliferation of Retrieval-Augmented Generation (RAG) sys-
tems has driven distributed vector datastores to unprecedented
scales, where retrieval latency and throughput become critical bot-
tlenecks. Prior work has shown that partitioning datastores and
routing queries to relevant shards can reduce retrieval overheads,
but leaves significant performance on the table due to load im-
balance across partitions and fixed search parameters that waste
compute on easy queries.
To further improve retrieval efficiency and system throughput,
we present Aldebaran, an algorithm-system co-design framework
that addresses these bottlenecks through two key contributions.
First, we introduce a micro-cluster balancing approach, which de-
couples semantic grouping from physical sharding to create equal-
capacity partitions, eliminating the straggler effect that forces GPU
idle time at synchronization barriers. Second, we propose an adap-
tive per-query nprobe selection technique via a lightweight ML
model that tailors search depth to query difficulty, reducing unnec-
essary computation without sacrificing retrieval quality. Across di-
verse datastore configurations and LLM architectures, Aldebaran re-
duces end-to-end retrieval latency by up to 1.61 ×over the strongest
distributed baseline and over 8 ×over monolithic systems, while
improving recall on difficult queries from 77.5% to 91%.
Keywords
Efficient Distributed Retrieval-Augmented Generation, Adaptive
Query Searching
1 Introduction
Large Language Models (LLMs) have become integral to modern
society, powering everything from consumer chat interfaces to
complex industrial and academic workflows. As demand scales,
a primary challenge remains of ensuring these models provide
accurate, up-to-date information while minimizing hallucinations.
While architectural optimizations such as Mixture of Experts (MoE)
[1] and FlashAttention [ 2] improve inference efficiency, they do
not inherently solve the problem of static training data.
Among the techniques that address this limitation, Retrieval-
Augmented Generation (RAG) stands out by directly coupling LLMs
with a dynamic external knowledge source. RAG stores informa-
tion as vectorized documents in an external datastore, enabling the
model to retrieve relevant, real-time context before generating a
response. This architecture shifts the burden of knowledge acquisi-
tion away from the model parameters, allowing the LLM to function
as a reasoning engine that treats retrieved data as a source of truth.
Consequently, RAG improves factual accuracy and eliminates the
need for frequent, computationally expensive fine-tuning.However, as RAG systems scale, they encounter a significant
bottleneck caused by the linear growth of the vector datastore.
While a larger knowledge base improves accuracy and depth, it
introduces substantial storage and retrieval overhead. Because GPU
memory (VRAM) is fully utilized by model weights and KV caches,
large document indices are hosted in CPU memory. RAG systems
exploit this by introducing a search phase that runs on the CPU
in parallel with the GPU’s token decoding stage, amortizing re-
trieval latency within inference time [ 11]. However, as datastores
expand to millions or billions of vectors, search time eventually
exceeds decoding time, breaking this pipeline efficiency. When the
index further exceeds the memory capacity of a single node, disk
offloading creates unacceptable latency, requiring a transition to a
distributed RAG model in which the datastore is sharded across a
cluster of CPUs for parallel search.
The first challenge with scaling distributed RAG systems is man-
aging the load imbalance inherent in massive distributed datas-
tores [ 23,32]. As these datastores reach a cardinality of millions or
billions of tokens, the memory footprint exceeds the capacity of
high-bandwidth GPU VRAM, which is already saturated by model
weights. Consequently, the standard is to offload these documents
to host-managed CPU memory. This setup enables a pipelined exe-
cution model where retrieval is decoupled from generation; while
the GPU is occupied with the decode stage of the current token
sequence, the CPU concurrently searches the datastore for rele-
vant context to be injected into subsequent decoding steps. This
asynchrony allows the system to overlap I/O-heavy retrieval with
compute-heavy generation, hiding the search latency within the
GPU’s execution time.
However, for this pipeline to remain efficient, partitioning strate-
gies must be strictly architecture-aware. To exploit spatial locality,
datastores are typically partitioned by grouping semantically sim-
ilar documents into clusters. Because the natural distribution of
high-dimensional vectors is non-uniform, this leads to significant
data skew and imbalanced cluster densities [ 32]. In a parallel search
model, the overall retrieval latency is governed by the straggler,
which is the most heavily loaded cluster. Since the system must
wait at a synchronization barrier for all shards to return results, a
single over-loaded cluster forces the GPU to remain idle, negating
the throughput gains of the distributed setup. Therefore, a robust ar-
chitecture must implement load-balance-aware sharding to ensure
near-uniform search latency across all parallel clusters.
The second challenge of a distributed RAG system lies in address-
ing the static execution overhead of current retrieval models. While
prior studies [ 3,12,18,23,27] provide varying search topologies
for large-scale indices, they typically treat all queries as computa-
tionally equivalent. This lack of workload awareness results in poor
resource utilization. If a query lacks complexity, for instance, by not
1
arXiv:2612.13965v1  [cs.AI]  8 Dec 2026

Yadav et al.
requiring cross-domain data aggregation, it should not necessitate
the same hardware budget or interconnect bandwidth as a multifac-
eted request. Over-provisioning resources for such straightforward
queries leads to significant computational waste and increased tail
latency.
To combat these two challenges, we introduce Aldebaran which
leverages algorithm system co-design to first create a balanced
partioning of datastores via a micro-clustering technique to alle-
viate the load imbalance among the datastore partitions and then
introduces a way of defining query difficulty and trains a machine
learning model to take the query difficulty and predict the optimal
hardware budget to search that query. Aldebaran also introduces a
way to setup the cluster topology of cpu nodes such that it naturally
helps with the adaptive query implementation efficiently.
To address the dual challenges of load imbalance and static exe-
cution, we introduce Aldebaran, a framework leveraging algorithm-
system co-design to optimize distributed RAG performance. The
core components of Aldebaran include:
•Micro-Clustering for Load Balancing:We propose a
micro-clustering technique that creates fine-grained, bal-
anced partitions of the datastore. By decoupling semantic
grouping from physical shard size, Aldebaran alleviates
data skew and ensures near-uniform search latency across
distributed nodes, reducing the latency differential between
the slowest and fastest clusters from 4.37 ×to 1.17×on real-
world web-scale data.
•Predictive Resource Allocation:We define a metric for
query difficulty and utilize a trained machine learning model
to predict the optimal hardware budget for each request.
This allows the system to dynamically scale compute cycles,
preventing over-provisioning for easy queries while scaling
search depth for hard ones, improving recall on difficult
queries from 77.5% to 91% with up to 8 ×lower predictor
overhead than sampling-based alternatives.
•Co-designed Cluster Topology:Aldebaran utilizes a clus-
ter organization of CPU nodes designed to facilitate the
efficient implementation of our adaptive search, delivering
end-to-end speedups of up to 1.61 ×over Hermes [ 23] and
8.86×over monolithic RAG pipelines across diverse LLM
architectures and retrieval configurations.
GPU: LLM INFERENCE ENGINE
CPU: RETRIEVAL PIPELINE 
Cluster 
RoutingParallel 
Search
Merge 
Documents
Tokenize + 
EmbedAugment 
ContextQuery Token 
Sequence
Embeddings
Search 
DepthTop-k docs 
per clusterTop-k docs 
across all cluster
Tokenize 
+ Embed
0.5 -0.3….. 0.7Output 
TokensLLM 
Inference
Augment 
Context
Embeddings
1
2 3 45 6
Figure 1: Heterogeneous CPU-GPU Pipeline for Distributed
Retrieval.2 Background
The end-to-end efficiency of a RAG system depends on the seam-
less integration of high-dimensional vector similarity search with
the LLM inference pipeline. This process begins with an embed-
ding model that transforms raw document chunks into vectorized
representations stored within a specialized datastore. During the
inference phase, the system performs a k-Nearest Neighbor (k-NN)
search to identify documents semantically similar to the query
embedding [17]. To maintain high throughput in production envi-
ronments, modern architectures must avoid sequential bottlenecks
by overlapping this CPU-bound retrieval with GPU-bound token
decoding.
2.1 Vector Indexing and FAISS
The FAISS framework [ 3] serves as the industry standard for man-
aging large-scale vector indices by utilizing Inverted File Indexes
(IVF) [ 34] to bypass the exhaustive 𝑂(𝑁) cost of flat searching.
The framework partitions the high-dimensional vector space into
numerous Voronoi cells, each defined by a central centroid. This
index construction is performed as an offline preprocessing step,
as the computational intensity of clustering large-scale datastores
makes online indexing impractical. During the inference phase,
a coarse quantizer identifies a subset of these centroids that are
closest to the query based on the Inner Product (IP) distance metric.
The search depth, determined by the 𝑛𝑝𝑟𝑜𝑏𝑒 parameter, restricts
distance calculations to a specific fraction of the total datastore.
While a higher 𝑛𝑝𝑟𝑜𝑏𝑒 increases retrieval accuracy, it linearly scales
the computational overhead and memory traffic.
To mitigate the massive DRAM footprint and memory band-
width bottlenecks inherent in large-scale indices, vectors are typi-
cally compressed using quantization techniques. While more ag-
gressive formats such as SQ4 (4-bit scalar quantization) or PQ256
(Product Quantization with 256 centroids per subspace) [ 8] offer
superior memory reduction, they often introduce significant quanti-
zation error that degrades retrieval recall. Prior work [ 23] has estab-
lished that SQ8 Scalar Quantization provides the optimal tradeoff
between retrieval accuracy and hardware latency. By converting
32-bit floating-point values into 8-bit integers, SQ8 provides a4 ×
reduction in memory pressure and allows the CPU to leverage
SIMD instructions, such as AVX-512, to accelerate parallel Inner
Product computations while maintaining the precision necessary
for effective RAG performance [22].
Despite these optimizations, a fundamental limitation remains
in the structural load imbalance inherent to IVF-based indexing.
Because real-world semantic distributions are non-uniform and
often contain hotspots, the resulting IVF lists vary significantly in
length. In a distributed environment, this non-uniformity manifests
as computational skew, where certain nodes process significantly
more vectors than others and become the bottleneck for the entire
system. Addressing this skew requires understanding how retrieval
fits into the broader CPU-GPU pipeline.
2.2 CPU-GPU Pipelined Inference
Efficient execution requires an asynchronous pipelining model
where GPU-managed tokenization and embedding generation are
decoupled from CPU-managed retrieval. This process is initiated at
2

Aldebaran: Algorithm-system Co-design via Micro-cluster Balancing and Adaptive Query Searching for RAG
00.20.40.60.81
1 2 3 4 5 6 7 8 9 10Normalized Metric Value 
Cluster IDNo. of vectors Avg. IVF list size Search Latency
00.20.40.60.81
1 2 3 4 5 6 7 8 9 10
Cluster ID00.20.40.60.81
1 2 3 4 5 6 7 8 9 10
Cluster ID00.20.40.60.81
1 2 3 4 5 6 7 8 910
Cluster ID
SPHERE DATASET (a) LOW UNIFORMITY (b) MEDIUM UNIFORMITY (c) HIGH UNIFORMITY (d)
Figure 2: Load imbalance across CPU clusters for SPHERE (a) and synthetic datasets (b-d). Metrics are normalized to the
maximum observed value within each dataset. High skew in vector distribution leads to significant latency variance.
a fixed interval, or retrieval stride, which dictates how frequently
the system seeks external context during long sequence generation
[11]. As illustrated in the execution flow in Figure 1, the GPU
first tokenizes and embeds the query. These embeddings are then
offloaded to the CPU retrieval pipeline, which performs cluster
routing to identify relevant segments of the datastore.
The CPU cluster then executes a parallel search across docu-
ment shards. The search depth, the number of IVF lists or centroids
explored, directly influences the latency of this stage. Once each
cluster identifies its local top-k documents, the results are consoli-
dated during the merge phase to identify the most relevant context
across the entire distributed system. These documents are then
returned to the GPU to augment the context, allowing the LLM to
finish the inference cycle and generate the final output tokens.
020406080100Retrieval (%) Embedding (%) Prefill(%) Decode(%)Llama
Gemma
Opt
Llama
Gemma
Opt
Llama
Gemma
Opt
10M 50M 100M
Figure 3: End-to-end RAG latency breakdown between CPU-
bound retrieval and GPU-bound LLM inference across vary-
ing datastore scales and model architectures.
The efficiency of this pipeline is highly sensitive to the interac-
tion between the retrieval stride, embedding dimensionality, and
total document cardinality. While prior work achieves efficient
CPU-GPU overlap on smaller datastores, aretrieval wallemerges as
the corpus scales. To characterize it, Figure 3 profiles the baseline
RAG pipeline, comparing the CPU retrieval phase against GPU-side
LLM inference, which we further decompose into its embedding,
prefill, and decode phases. We sweep the datastore size at a batch
size of 32 with 512 input and 256 output tokens, across three ar-
chitectures spanning a range of model sizes: Llama-3.2-3B [ 26],
Gemma-2-9B [25], and OPT-13B [33].
As the datastore grows, CPU retrieval consumes a steadily larger
share of end-to-end latency. This balance also shifts with model
scale as smaller, faster models spend a higher proportion of time inretrieval, whereas larger models partially mask retrieval overhead
behind slower decoding phases. Pairing a small-to-midsize model
with a large corpus to rival the performance of a much larger model
is a common, cost-efficient deployment strategy [ 7,28]. As corpora
scale toward billions of vectors and serving shifts to throughput-
oriented batched regimes, where GPU decoding cost is amortized
across a batch but retrieval is paid per request, the search phase
increasingly dominates end-to-end latency, making it imperative
to optimize it.
3 Motivation
The motivation for Aldebaran stems from two fundamental limita-
tions we observe in systems employing distributed CPU datastores
and/or the FAISS framework for large-scale retrieval [ 11,12,23]:(1)
load imbalance among clusters arising from semantic partitioning
and(2)a rigid, query-agnostic search budget. This section examines
each in detail.
3.1 Not All Clusters Are Created Equal
To quantify the severity of load imbalance, we present Figure 2,
which considers a deployment with 10 CPU clusters across which
document vectors are distributed. The vectors are drawn from
SPHERE, a pre-encoded, web-scale subset of Common Crawl [ 21],
and partitioned using k-means to assign vectors to clusters. Within
each cluster, an IVF coarse quantizer further organizes vectors into
inverted lists, following the methodology of recent work in this
space [ 23]. To isolate the effect of data distribution, we evaluate
synthetic datasets ranging from high to low uniformity. We observe
that as skew increases, load imbalance intensifies and the search
latency gap between the slowest and fastest clusters widens.
Figure 2 reports normalized values for vector count, average IVF
list size, and search latency at a fixed search depth across all clusters.
Search latency is strongly correlated with both vector count and
average IVF list size, as the cluster with the largest vector count and
longest average IVF list consistently exhibits the highest latency.
Because retrieval across clusters proceeds in parallel, the slowest
cluster becomes the bottleneck for the entire search, making load
imbalance a first-order determinant of end-to-end retrieval latency.
3.2 One Size Does Not Fit All Queries
A second limitation of existing systems is their treatment of all
queries uniformly, regardless of intrinsic difficulty. Consider the
query"What band recorded the album Abbey Road?"The answer is
3

Yadav et al.
00.20.40.60.81
4 8 16 32 64 128 256NDCG
nprobeQuery 1 Query 2 Query 3
00.20.40.60.81
4 8 16 32 64 128 256Search Latency (normalized) 
nprobe
Figure 4: Impact of query difficulty on the accuracy-latency
trade-off. The left plot shows retrieval accuracy (NDCG) vs.
nprobe for queries of varying difficulty levels. The right plot
shows the corresponding search latency, normalized to the
maximum latency, as nprobe increases.
highly concentrated in embedding space:"Abbey Road"and"The
Beatles"co-occur so frequently and distinctively that the relevant
document almost certainly resides within one or two nearby IVF
clusters, requiring only a small nprobe to retrieve correctly. In
contrast, the query"Which US President signed the legislation that
created the Interstate Highway System?"requires matching across
semantically adjacent but distinct concepts like"Interstate Highway
System","Federal Aid Highway Act","Eisenhower", and"1956", which
may be distributed across several clusters depending on corpus
chunking and embedding geometry. Retrieving the correct docu-
ment with high confidence demands a significantly larger nprobe .
Figure 4 plots retrieval accuracy as a function of nprobe for
queries of varying difficulty (left) and illustrates the search latency
associated with those nprobe settings (right). Using queries from
TriviaQA [14], retrieval accuracy is measured via Normalized Dis-
counted Cumulative Gain (NDCG) against ground-truth rankings
from an exhaustive brute-force search. The right plot specifically
shows that search latency scales with nprobe , with values normal-
ized to the maximum observed latency. Queries that achieve high
accuracy at low nprobe values can be served with substantially
less computation; as shown in the figure, reducing the nprobe size
directly reduces search latency. Consequently, allocating these easy
queries the same search budget as harder ones wastes resources and
unnecessarily inflates latency. This observation motivates a query-
adaptive search budget that dynamically allocates nprobe based on
per-query difficulty to improve both efficiency and retrieval quality.
While prior works have explored adaptivity in related contexts,
none address the same problem as Aldebaran. PipeRAG [ 11] does
dynamically adjust nprobe across retrieval calls, but this adaptivity
operates at the system scheduling level as the search budget is
determined by how much pipeline slack exists between the CPU
retrieval and GPU inference stages at a given moment, with no
consideration of whether the query itself is inherently easy or hard
to answer. Quake [ 20], on the other hand, does adapt nprobe on
a per-query basis using a recall estimation model, making it the
closest prior work in spirit to our approach. However, Quake oper-
ates on a single partitioned index on one node, and its adaptivity is
driven by changes in index structure over time rather than intrinsic
query difficulty. Aldebaran takes a different stance, as we argue
that the search budget should be a function of the query itself, and
K-means clustering K-means micro -clustering
CLUSTER 1
CLUSTER 2
CLUSTER  3CLUSTER 1 CLUSTER 2 CLUSTER 3
IVF List
Parallel Search Time
CLUSTER 1
CLUSTER 2
CLUSTER 3Active Time Idle TimeParallel Search Time
CLUSTER 1
CLUSTER 2
CLUSTER 3Active Time Idle TimeCorpusFigure 5: Comparison of standard K-means (left) vs. Alde-
baran’s micro-clustering (right) on a given corpus. Standard
K-means conflates semantic grouping with physical shard-
ing, leading to significant load imbalance and idle time at
the synchronization barrier. Aldebaran decouples these ob-
jectives, packing fine-grained micro-clusters into balanced
cluster shards to equalize parallel search time and eliminate
the straggler effect.
that a well-designed distributed retrieval system can determine this
budget efficiently.
4 Aldebaran
Aldebaran is an algorithm-system co-design framework engineered
to mitigate the scalability and efficiency bottlenecks inherent in
large-scale distributed RAG. To surpass the limitations of static
retrieval models, Aldebaran introduces inference-time adaptivity
to the retrieval pipeline, optimizing for both latency and energy
efficiency. Our framework achieves these goals through three inte-
grated contributions. First, we propose a micro-clustering algorithm
that enables fine-grained partitioning of the vector datastore. By
decoupling semantic grouping from physical shard size, this tech-
nique provides granular control over data distribution, alleviating
the impact of load imbalance and computational skew across dis-
tributed nodes. Second, we formalize a metric for query difficulty,
which serves as the foundation for training a lightweight machine
learning model. This model predicts the optimal hardware budget
on a per-query basis, allowing the system to dynamically scale
compute cycles and prevent resource over-provisioning for low-
complexity requests. Finally, we implement a specialized cluster
topology designed to facilitate the seamless execution of our adap-
tive search logic. This organization allows the system to allocate
hardware budgets at a finer scale while maintaining transparency
to concurrent system processes. By tightly coupling these data-
sharding and resource-allocation strategies, Aldebaran transforms
distributed retrieval into a workload-aware, scalable architecture.
4.1 Micro-Clustering Algorithm
Standard K-means for distributed index construction conflates two
competing objectives: semantic coherence, which requires group-
ing similar vectors into the same shard to ensure high retrieval
recall, and load balance, which requires uniform shard sizes to pre-
vent stragglers from dominating search latency. As illustrated in
Figure 5 (left), vanilla K-means produces shards governed by the
natural non-uniform density of the dataset. Thus, the largest shard
becomes a persistent bottleneck while smaller shards sit idle at
the synchronization barrier. Prior work, Hermes [ 23], addresses
4

Aldebaran: Algorithm-system Co-design via Micro-cluster Balancing and Adaptive Query Searching for RAG
this heuristically by reseeding K-means and selecting the lowest-
imbalance result, which lacks a rigorous mathematical guarantee
and often may sacrifice semantic coherence in the process.
Aldebaran resolves this tension by decoupling the two objectives
into independent optimization steps. Rather than forcing K-means
to satisfy both constraints simultaneously, we treat sharding as
a two-stage process: a geometric stage that clusters purely for
semantic coherence, followed by a combinatorial stage that assigns
clusters to shards purely for balance.
Stage 1: Micro-cluster construction.We train a K-means quan-
tizer with𝑀centroids over the full datastore, where 𝑀represents
a large number of micro-clusters and 𝐾represents the total number
of physical shards ( 𝑀≫𝐾 ), producing fine-grained micro-clusters
that tile the vector space semantically (see Stage 1 of Algorithm 1).
The condition 𝑀≫𝐾 is architecturally critical as it provides the
load balancer with sufficientatomic unitsto achieve tight balance
while ensuring each micro-cluster covers a semantically tight re-
gion so that any grouping of micro-clusters into a shard remains
meaningful.
Stage 2: Load-balanced shard assignment.Given the micro-
cluster sizes, we assign micro-clusters to 𝐾shards to minimize
the size of the largest shard, which serves as the primary syn-
chronization bottleneck. We apply the Longest Processing Time
(LPT) heuristic [ 5] in Algorithm 1, which sorts micro-clusters by
descending size and greedily assigns each to the currently least-
loaded shard. As shown in Figure 5 (right), this produces shards
that are composites of multiple micro-clusters with nearly iden-
tical total vector counts and IVF list sizes. Unlike prior reseeding
approaches, LPT provides a formal guarantee that the resulting
maximum shard size will never exceed the theoretical optimum
by more than approximately one-third. This ensures that search
latency remains predictable and near-optimal regardless of how
skewed the underlying vector distribution may be.
We evaluate the structural impact of micro-clustering on the
SPHERE dataset [ 21] compared to standard K-means partitioning.
As illustrated in Figure 6, Aldebaran’s micro-clustering achieves
significantly more uniform vector counts and average IVF list sizes
across shards. While standard K-means exhibits high variance in
cluster density, our approach ensures that parallel search opera-
tions are balanced. The critical takeaway is the reduction in com-
putational skew; the latency gap between the straggler and the
fastest cluster is substantially narrower with micro-clustering than
in vanilla K-means. As detailed in Section 6.1, this load-balanced
00.20.40.60.81
12345678910Normalized Metric Value 
Cluster IDNo. of vectors Avg. IVF list size Search Latency
00.20.40.60.81
12345678910Normalized Metric Value
Cluster ID
K-Means Clustering K-Means Micro -Clustering
Figure 6: Compared to standard K-means (left), Aldebaran’s
micro-clustering (right) produces near-uniform cluster shard
capacities on SPHERE dataset [ 21]. This structural balance
minimizes search latency variance across distributed nodes,
ensuring that parallel retrieval is not throttled by slower
shards.architecture eliminates the search-time bottleneck without sacrific-
ing retrieval accuracy, facilitating higher throughput by reducing
idle time at the synchronization barrier.
Unlike traditional hot-partition replication, which duplicates
frequently accessed IVF lists across clusters to mitigate runtime
skew, micro-clustering achieves balance while remaining workload-
agnostic and memory-neutral. Replication suffers from three pri-
mary limitations that our approach avoids. First, it leaves individual
IVF list sizes large, preserving data imbalance at the list granular-
ity; micro-clustering directly alleviates this while preventing hot-
partition co-location. Second, shifting query distributions requires
significant orchestration overhead to dynamically track and repli-
cate shifting "hot" lists on the fly. Third, replication is inherently
memory additive, a critical constraint for massive vector datasets,
whereas micro-clustering introduces no memory overhead.
Furthermore, this data-side load balancing via micro-clustering
is orthogonal to compute-side load balancing, which dynamically
schedules thread workers to distribute computational tasks within a
cluster. While micro-clustering ensures that each cluster is allocated
a balanced data footprint, compute-side scheduling guarantees that
threads process that data efficiently within the node. In fact, libraries
like FAISS inherently handle this intra-node dynamic worker sched-
uling, allowing both techniques to be applied concurrently and
orthogonally to maximize efficiency.
Stage 3: Construction Phase and Metadata.This index con-
struction is performed offline in both Aldebaran and prior works.
While the initial K-means training represents the primary com-
putational cost, the micro-clustering approach adds only a negli-
gible overhead; specifically, the Stage 2 assignment requires just
𝑂(𝑀log𝑀) operations, which is insignificant relative to the overall
build time. The offline finalization of the index and the preservation
of metadata (centroids 𝐶and mapping 𝜙) are formalized in Stage 3
of Algorithm 1.
Importantly, the micro-cluster centroids computed in Stage 1
are retained and reused at query time. They provide a complete
relevance profile over the shard structure without requiring an
expensive index traversal or an additional sampling phase. These
centroids form the foundation of Aldebaran’s adaptive search frame-
work.
4.2 Adaptive Query Search
To effectively navigate the trade-offs between retrieval accuracy
and system throughput, Aldebaran moves beyond query-agnostic
search configurations. We observe thatdifficultyin a distributed
RAG context is not a monolithic query property but a localized
phenomenon. We define query difficulty as a local density estima-
tion problem. For a global query 𝑞∈R𝑑and a partitioned datastore
D={𝐶 1,𝐶2,...,𝐶𝐾}, we define the local ground truth G(𝑞,𝐶𝑖)as
the set of vectors in cluster 𝐶𝑖that belong to the global top- 𝑘near-
est neighbors.The target label for our model, 𝑦𝑞,𝑖, is the minimum
𝑛𝑝𝑟𝑜𝑏𝑒such that:
𝑅𝑒𝑐𝑎𝑙𝑙(𝑞,𝐶 𝑖,𝑛𝑝𝑟𝑜𝑏𝑒)=|R(𝑞,𝐶𝑖,𝑛𝑝𝑟𝑜𝑏𝑒)∩G(𝑞,𝐶 𝑖)|
|G(𝑞,𝐶𝑖)|≥𝜏
whereRis the set of retrieved vectors and 𝜏is the recall threshold.
This formulation treats each cluster as an independent retrieval
unit, allowing the model to learn that irrelevant clusters (where
5

Yadav et al.
Algorithm 1Aldebaran: Micro-clustering Algorithm
Require: DatasetD={𝑣𝑖}𝑁
𝑖=1, # of micro-clusters 𝑀, # of shards
𝐾(𝑀≫𝐾), iterations𝑇
Ensure: Shard indices{I𝑘}𝐾
𝑘=1, centroids𝐶∈R𝑀×𝑑, assignment
map𝜙:[𝑀]→[𝐾]
// Stage 1: Micro-cluster Construction (Semantic)
1:𝐶←KMeans(D,𝑀,𝑇)⊲Primary computational cost
(Offline)
2:foreach𝑣 𝑖∈Ddo
3:𝜇(𝑖)←argmax 𝑚∈[𝑀]⟨𝑣𝑖,𝑐𝑚⟩⊲Semantic tiling
4:end for
5:{𝑠𝑚}𝑀
𝑚=1←count_vectors(𝜇)⊲Micro-cluster sizes
// Stage 2: Load-Balanced Shard Assignment
6:𝜋←ArgSort({𝑠 𝑚},descending)⊲𝑂(𝑀log𝑀)overhead
7:𝐻←MinPriorityQueue({(0,𝑘):𝑘∈[𝐾]})
8:for𝑗=1to𝑀do
9:(𝑙𝑜𝑎𝑑,𝑘∗)←𝐻.Pop()
10:𝜙(𝜋(𝑗))←𝑘∗⊲Combinatorial assignment
11:𝐻.Push(𝑙𝑜𝑎𝑑+𝑠 𝜋(𝑗),𝑘∗)
12:end for
// Stage 3: Construction Phase and Metadata
13:foreach shard𝑘∈[𝐾]do
14:V𝑘←{𝑣𝑖∈D:𝜙(𝜇(𝑖))=𝑘}
15:I𝑘←BuildIVF(V 𝑘)⊲Offline shard finalization
16:end for
17:retain𝐶,𝜙⊲Reused at query time for relevance profiling
18:return{I 𝑘}𝐾
𝑘=1,𝐶,𝜙
0.0 0.1 0.2 0.3
Feature importanceQuery Vector
L2 NormCluster Centroid
SimilarityIVF Score Gap
(d1−d2 peakedness, per cluster)Min T op IVF Centroid Sim
(across clusters)IVF Score
Entropy (per cluster)Mean T op IVF Centroid Sim
(across clusters)Std Dev T op IVF Centroid Sim
(across clusters)T op IVF Centroid
Similarity (per cluster)
0.0180.0210.0300.0630.0910.1850.2700.322
Figure 7: Feature Importance for GBR Search Depth Predic-
tion.
G(𝑞,𝐶𝑖)=∅ ) can be processed with a minimal 𝑛𝑝𝑟𝑜𝑏𝑒 , effectively
pruning them from the critical path of the parallel search.
To quantify query difficulty, Aldebaran leverages a three-tiered
feature extraction process that operates on the query embedding,
cluster-level centroids, and local index quantizers. As shown in Fig-
ure 7, the model prioritizes features that characterize both global
alignment and local cluster geometry to differentiate between glob-
ally ambiguous and locally concentrated requests. We discuss each
tier below:
Centroid Relevance Features:At the first tier, centroid rele-
vance features identify which physical shards are likely to contain
relevant document subsets by computing the relevance of query
𝑞against the set of 𝐾cluster centroids{𝜇1,...,𝜇𝐾}. Specifically,thecentroid similarityis calculated as the inner product ⟨𝑞,𝜇𝑐⟩,
yielding a scalar where values closer to 1.0 indicate high semantic
alignment with the documents in shard𝑐.
Intra-Cluster IVF:The second tier involves intra-cluster IVF
features that probe the internal geometry of each shard’s IVF list
by querying its internal coarse quantizer. Thenearest centroid
distancemeasures the maximum inner product between the query
and the nearest internal IVF centroid, where a low value indicates
the query isoff-distributionfor that specific cluster.
Thenormalized gapis formulated as (𝑑1−𝑑2)/(|𝑑 1|+𝜖) , where
𝑑1and𝑑2are the inner product similarity scores between the query
vector𝑞and the cluster’s internal Inverted File (IVF) centroids.
Specifically, 𝑑1represents the similarity to the nearest internal IVF
centroid, indicating how well the query aligns with the primary
local Voronoi cell, while 𝑑2represents the similarity to the second-
nearest internal centroid. This feature identifies queries uniquely
aligned with a specific inverted list; a small gap indicates high am-
biguity between multiple lists. Additionally, thesoftmax entropy
feature provides a broader measure of ambiguity across all probed
IVF lists within the shard, designating a cluster as hard if relevance
is diffused across many local centroids.
Query-Level Aggregates:Finally, query-level aggregates pro-
vide the model with global context by characterizing the overall
complexity of the query across the entire index. These statistics
include theglobal structural fit, which determines if the query
fits the total index structure, and thehard cluster count, which
discretely counts shards where the local gap falls below a critical
threshold (e.g.,0 .02). By aggregating these local entropy and dis-
tance metrics into global signals, the model can distinguish between
queries that are globally ambiguous and those that are locally con-
centrated, allowing for precise, topology-aware𝑛𝑝𝑟𝑜𝑏𝑒allocation.
Crucially, this feature extraction process is extremely lightweight,
occupying only a fraction of a millisecond at inference time. The
system performs a handful of fast flat searches over small centroid
quantizers containing approximately 2,000 centroids, rather than
traversing the millions or billions of vectors in the primary datas-
tore. This minimal overhead ensures that the logic for adaptivity
remains off the critical path, never becoming a bottleneck for the
broader retrieval pipeline.
To effectively map multidimensional feature vectors to actionable
search budgets, Aldebaran utilizes a Gradient Boosting Regressor
(GBR) operating within a specifically engineered logarithmic learn-
ing space. Rather than predicting 𝑛𝑝𝑟𝑜𝑏𝑒 as a raw linear integer, the
model is trained on a log-transformed target, ˆ𝑦𝑞,𝑖=log2(𝑛𝑝𝑟𝑜𝑏𝑒𝑞,𝑖).
This transformation is mathematically critical because the oper-
ational cost of a search is defined by relative scale rather than
additive increments. In a linear coordinate system, standard loss
functions (like MSE) disproportionately penalize errors at the high
end of the range, for example, like treating a 10-unit deviation at
𝑛𝑝𝑟𝑜𝑏𝑒= 1000as significantly worse than a 1-unit deviation at
𝑛𝑝𝑟𝑜𝑏𝑒=1. However, in the search system, the latter represents a
2×increase in workload, while the former is a negligible1%vari-
ance.
By regressing in log2space, the model treats every doubling
of the search budget as an equivalent unit of error, ensuring pro-
portional sensitivity across the entire 𝑛𝑝𝑟𝑜𝑏𝑒 dynamic range. This
approach provides a more stable gradient signal, preventing the
6

Aldebaran: Algorithm-system Co-design via Micro-cluster Balancing and Adaptive Query Searching for RAG
IVF
IVF
IVF
IVF
IVF
IVFHOST CPU
ENCODER 
INFERENCE 
ENCODER 
INFERENCE 
ENCODER 
INFERENCE GPUs
Feature Collection
QUERY = FEATURES
Search Depth Prediction
FEATURES
Aggregate Documents
=NPROBE 
LIST
CENTROID 
METADATA
QUANTIZER 
METADATA𝒇CPU CLUSTER ……2
QUERY to CPUS
FEATURES from CPUS3      
4
5
6
Search Outputs 
from CPUS8
79
NPROBES to CPUS
Figure 8: The Aldebaran Execution Pipeline: Upon query encoding, the root node orchestrates a two-phase dispatch. In Phase 1,
the query is propagated to all clusters to extract local features, which are aggregated at the root to drive the GBR-based 𝑛𝑝𝑟𝑜𝑏𝑒
prediction. In Phase 2, the root dispatches these personalized search budgets to each cluster’s IVF index. Retrieved candidates
are then merged through the tree topology, where internal nodes perform intermediate 𝑘-selection to distribute aggregation
costs before the final top-𝑘results are streamed to the GPU.
model from sacrificing accuracy in low-latency regimes to satisfy
large-magnitude outliers. Finally, the continuous log-space predic-
tion is snapped to the nearest valid discrete bucket during inference;
this ensures that predicted search depths are natively executable by
the underlying FAISS-based indices without requiring a separate
translation layer.
By integrating asymmetric sample weighting with this loga-
rithmic loss, the model moves beyond simple value prediction to
effectively determine the required search depth for each query.
This unified formulation ensures the learning process is governed
by the relative impact of errors, while the asymmetric penalty
enforces a safety margin against under-retrieval. The result is a
workload-aware engine that pursues computational efficiency while
maintaining the accuracy standards.
4.3 Clustering Topology
The structural foundation of Aldebaran is a tree-based topology that
physically partitions the corpus into independent cluster indices,
each equipped with its own locally-trained IVF coarse quantizer.
Unlike a monolithic index where a single configuration governs the
entire search space, this partitioned structure enables per-cluster
search budget allocation. Because each cluster functions as an inde-
pendent FAISS index, the Gradient Boosting Regressor can modulate
the𝑛𝑝𝑟𝑜𝑏𝑒 parameter for each (query, cluster) pair. This decoupling
allows the system to invest computational effort only in shards
where relevant documents are likely to reside, whereas a mono-
lithic architecture is forced to apply a conservative, worst-case
search depth across the entire dataset to maintain recall.
The tree’s internal nodes serve as natural semantic checkpoints
and aggregation points, mirroring the intrinsic hierarchy of the
embedding manifold. Each cluster’s centroid acts as a geometric
summary of the specific region it covers, allowing a single matrix
multiplication at query time to immediately rank clusters by likely
relevance. This alignment ensures that sharding is never arbitrary;rather, it provides a lightweight relevance signal that is only math-
ematically meaningful because the partitioning assigns a coherent
geometric identity to each cluster. Furthermore, by delegating par-
tial top-𝑘aggregation to internal nodes, Aldebaran eliminates the
single-coordinator bottleneck, ensuring that merge costs scale sub-
linearly as𝑂(log𝑁)rather than linearly as𝑂(𝑁)[4].
As illustrated in Figure 8, the execution flow begins when 1
the host CPU receives the encoded query from the GPU. To initiate
2feature collection, the host 3broadcasts the query to all CPUs
in the cluster. Subsequently, 4each CPU computes and returns
its local feature set to the host. Utilizing these features, the host 5
predicts the optimal 𝑛𝑝𝑟𝑜𝑏𝑒 values and 6dispatches these person-
alized search depths back to the CPUs. Each CPU then executes a
parallel search within its local index based on the assigned budget.
The retrieval phase concludes as 7the CPUs transmit their
local top-𝑘results back toward the host. Unlike a flat search where
a single coordinator handles all merging, Aldebaran utilizes its tree
topology to distribute the computational load; internal nodes per-
form intermediate 𝑘-selection to ensure only the top- 𝑘documents
are stored at any given time. Once the host receives the refined
candidates from its immediate children, 8it performs the final
aggregation and 9streams the consolidated top- 𝑘documents back
to the GPU to complete the inference cycle.
5 Experimental Setup
Baselines:We evaluate Aldebaran against three state-of-the-art
distributed RAG frameworks: Hermes [ 23], PipeRAG [ 11], and RAG-
Cache [ 12], as well as a standard unoptimized RAG pipeline. For
multi-node simulation, we utilize the open-source simulation tool
provided by Hermes [23].
Models and Datasets:Query embeddings are generated at run-
time using the BGE-Large encoder [ 29]. For the generation stage,
we utilize a diverse suite of Large Language Models (LLMs), in-
cluding Llama-3.2-3B [ 26], and Gemma-2 (9B) [ 25]. Similar to prior
7

Yadav et al.
00.20.40.60.81
1 2 3 4 5 6 7 8 9 10Normalized Metric Value
Cluster IDNo. of vectors Avg. IVF list size Search Latency
00.20.40.60.81
1 2 3 4 5 6 7 8 9 10
Cluster ID00.20.40.60.81
1 2 3 4 5 6 7 8 9 10
Cluster ID
SPHERE DATASET (a) LOW UNIFORMITY (b) MEDIUM UNIFORMITY (c) HIGH UNIFORMITY (d)00.20.40.60.81
1 2 3 4 5 6 7 8 9 10
Cluster ID
Figure 9: Load imbalance across CPU clusters for SPHERE (a) and synthetic datasets (b-d) with Aldebaran’s micro-clustering.
Metrics are normalized to the maximum observed value within each dataset. High skew in vector distribution leads to significant
latency variance.
work [ 23], our baseline configuration assumes an input sequence
length of 512 tokens and a generated output of 256 tokens. We em-
ploy a retrieval stride length of 16 tokens, which means we retrieve
documents every 16 tokens.
Retrieval Indices:Our primary evaluations are conducted on
the SPHERE dataset [ 21], providing a real-world, web-scale bench-
mark for vector retrieval. To explore extreme-scale scenarios, we
supplement these with synthetic indices modeled after the distri-
bution characteristics similar to Hermes [ 23]. Unless otherwise
specified, all results refer to the SPHERE dataset. We set the num-
ber of CPU clusters to 10 for all distributed index experiments,
maintaining parity with the experimental configuration established
by Hermes [23].
Accuracy Metrics:We evaluate retrieval performance using
query sets from TriviaQA-test [ 14] and HotpotQA [ 31]. Ground-
truth rankings are established via exhaustive brute-force search.
We measure accuracy using normalized discounted cumulative gain
(NDCG), which accounts for both the relevance and the precise
ranking order of the top-𝑘results. We set the number of retrieved
documents to 𝑘=5by default, mirroring the setup used in Hermes.
Hardware and Software Environment:Retrieval experiments
are executed on an Intel(R) Xeon(R) w5-2565X (16 cores) using the
FAISS library [ 3] for accelerated ANN search. Inference tasks are
performed on an NVIDIA RTX PRO 6000 Blackwell GPU using the
vLLM engine [ 16] under FP16 precision. Energy consumption is
profiled via the Intel RAPL interface [ 15] for CPU-based retrieval
and the NVML (nvidia-smi) library for GPU-based inference.
Model Training: The Gradient Boosting Regressor (GBR) is
trained using a combined dataset of 10,000 queries, with half from
TriviaQA [ 14] and the other half from HotpotQA [ 31]. To ensure
robust performance across varying search conditions, the model
is trained on diverse retrieval configurations. The combined query
set is partitioned into an 80/20 split for training and validation,
respectively, to prevent overfitting and ensure the generalizability
of the search budget predictions.
6 Evaluation
Our evaluation addresses four objectives. First, we demonstrate
that micro-clustering alleviates load imbalance across CPU clus-
ters and that adaptive querying reduces search latency, yielding
end-to-end gains in both speed and energy efficiency. Second, we
establish that these gains do not compromise retrieval accuracy.Third, we compare the overhead of our budget prediction model
against sampling-based baselines. Finally, we conduct an ablation
study to characterize the trade-offs in our design.
6.1 Load Distribution Analysis
We begin by addressing our main motivation: the critical challenge
of load imbalance in traditional 𝑘-means-based datastore parti-
tioning. As load imbalance is primarily a function of both data
uniformity and dataset scale, we evaluate our approach through
both lenses by first varying the distribution uniformity (Figure 9)
and subsequently scaling the datastore size (Figure 10). While Fig-
ure 2 exposes the severe latency bottlenecks inherent in existing
techniques, Figure 9 demonstrates the impact of Aldebaran’s micro-
clustering in achieving a more equitable distribution of vectors
across IVF list. Even in the worst-case scenario, the low-uniformity
distribution (Figure 9b), Aldebaran achieves a significant speedup,
reducing the latency differential to 1.43 ×compared to the 5.26 ×
imbalance observed in Hermes. While the extreme non-uniformity
of this data can cause localized latency variations due to inher-
ent outliers, the overall performance remains more stable than the
baseline. For the medium (c) and high-uniformity (d) cases, the
plots demonstrate that Aldebaran consistently maintains a lower
imbalance than Hermes. This trend is further evidenced by the
SPHERE dataset (a), where the imbalance is reduced from 4.37 ×to
1.17×. These improvements are corroborated across varying datas-
tore sizes in Figure 10, confirming that micro-clustering effectively
mitigates the load imbalance bottleneck. These gains provide the
foundation for the end-to-end performance improvements in the
RAG system discussed in the following section.
01234
10M 50M 100MLoad Imbalance
Datastore SizeHermes Aldebaran
Figure 10: Load imbalance across Hermes and Aldebaran for
various SPHERE datastore sizes [ 21]. Imbalance is quantified
as the average latency differential between the slowest and
fastest clusters during the searching phase.
8

Aldebaran: Algorithm-system Co-design via Micro-cluster Balancing and Adaptive Query Searching for RAG
0246810
1 16 32 64 128PipeRAG RAGCache Hermes Aldebaran
02468
10M 50M 100M024681012
4 8 16 32Latency Speedup 
(over Baseline) 
Batch Sizes (a) Datastore Sizes (b) Stride Lengths (c)
Figure 11: Comparative performance of Aldebaran against state-of-the-art RAG acceleration techniques. Speedup is measured
relative to an unoptimized RAG baseline across varying batch sizes, datastore scales, and retrieval frequencies (stride lengths).
6.2 End-to-End Performance Analysis
To understand how load imbalance alleviation and adaptive search-
ing translate to real-world performance, we evaluate Aldebaran’s
impact on the full LLM processing pipeline. As vector datastore
sizes increase, the retrieval phase becomes the dominant bottle-
neck, a phenomenon established by prior work [ 23]. Consequently,
the end-to-end latency of the system is highly sensitive to the
efficiency of the search phase; any optimization that accelerates re-
trieval should yield a proportional speedup in total processing time.
Figure 11 visualizes this impact across varying variable settings,
including query batch sizes, datastore scales, and retrieval frequen-
cies, comparing Aldebaran against a baseline RAG implementation
and several state-of-the-art acceleration techniques.
Impact of Batch Size:In Figure 11(a), we observe the perfor-
mance across different batch sizes for the 100M dataset. On average,
Aldebaran achieves a speedup of 1.52 ×over Hermes, 8.39×over
PipeRAG, and 8.72×over RAGCache. The substantial gap between
Aldebaran and the latter two systems stems from their use of mono-
lithic indices. PipeRAG and RAGCache must search across CPU
clusters without semantic partitioning, making distributed search-
ing tedious and inefficient.
While Hermes utilizes a two-tier semantic searching system, it
suffers from two significant overheads that Aldebaran addresses.
(1)Hermes relies on vanilla k-means clustering, which leads to the
load imbalances discussed in Section 3.1. Furthermore,(2)Hermes
requires a dedicated sampling phase to determine which clusters
to search deeply; thissearch before the searchadds a latency tax
that grows alongside the datastore. In contrast, Aldebaran’s micro-
clustering allows us to parallelize work across all 10 available CPU
clusters effectively. Rather than searching only a few clusters deeply,
we distribute the workload evenly so that every cluster contributes
to the result, finishing the parallel task significantly faster.
Scalability with Datastore Size:Figure 11(b) illustrates the
speedup across different datastore sizes (10M to 100M) taken from
the SPHERE [ 21] datasets. We observe higher latency speedups for
the 50M and 100M datasets compared to the 10M baseline. This is
because search effort increases naturally with dataset cardinality;
as the IVF list sizes grow, the retrieval phase becomes a more severe
bottleneck in the end-to-end pipeline.
By applying Aldebaran’s acceleration, the relative benefit in-
creases as the search phase occupies a larger portion of the exe-
cution time. Across all batch sizes, Aldebaran achieves speedups
of 1.26×and 1.61×over Hermes for the 10M and 100M datasets,respectively. Compared to PipeRAG, these speedups reach 3.36 ×
and 8.48×, and against RAGCache, 3.84×and 8.86×.
1 16 32 64 128
Batch Size0.00.51.01.52.02.5Normalized Energy
(vs Baseline, lower = better)Baseline Hermes Aldebaran
Figure 12: Energy consumption comparison between Alde-
baran and Hermes across varying batch sizes on the 100M
datastore.
Retrieval Frequency:. We further vary the retrieval frequency
in Figure 11(c) for the 100M dataset. A lower stride length implies
more frequent retrieval, which intensifies the pressure on the re-
trieval pipeline. Across varying stride lengths, Aldebaran achieves
an average speedup of 1.42 ×over Hermes, 11.56 ×over PipeRAG,
and 11.68×over RAGCache. All experiments in this section were
conducted using the Llama-3.2-3B model, and we provide additional
ablation studies on various other model architectures in the follow-
ing sections to demonstrate the generalizability of our framework.
End-to-End Energy Consumption:We performed an energy
consumption analysis on our largest datastore (100M entries). Since
energy is a function of both power and time, we evaluated the
trade-offs between our two systems. While Aldebaran completes
its computations faster than Hermes, it must search all 10 clusters
simultaneously. In contrast, Hermes spends more time searching a
subset of clusters deeply, allowing the remaining clusters to operate
012345678
10M 50M 100MSpeedup of Predictor Over Sampling
Datastore SizeBS=1 BS=16 BS=32 BS=64 BS=128
Figure 13: Speedup of model inference over the sampling
phase of prior work [ 23] across varying batch sizes (BS) for
different datastores.
9

Yadav et al.
0 50 100 150 200 250 300 350
Retrieval latency (ms)0%20%40%60%80%100%Recall per query
10M
0 100 200 300 400 500 600 700
Retrieval latency (ms)
50M
0 200 400 600 800
Retrieval latency (ms)
100MAldebaran Hermes
Figure 14: Recall vs. latency for Aldebaran’s GBR-based adaptive search and Hermes’ static selection on the HotpotQA [ 31]
validation set across different datastore setups.
in a lower power state, thereby reducing overall energy consump-
tion. As shown in Figure 12, the relative efficiency depends on
the workload as Aldebaran is more energy-efficient at batch sizes
of 16 and 32, whereas Hermes outperforms it at larger batch sizes.
Both systems were compared against a baseline single-cluster index,
which represents the theoretical maximum efficiency as it avoids
the overhead of distribution.
This crossover stems from a fundamental difference in cluster
utilization. Aldebaran actively engages all 10 CPU clusters in par-
allel, completing retrieval faster and yielding net energy savings
at moderate batch sizes despite higher instantaneous power draw.
Hermes, by contrast, searches only 3 of 10 clusters while placing the
remaining 7 under DVFS, reducing peak power but extending the
retrieval window and sacrificing parallelism. At large batch sizes,
this selective activation gives Hermes a lower power-time product
as the latency gap narrows. However, this energy difference is a
direct consequence of Aldebaran’s full-cluster parallelism, which
is precisely what enables its superior recall and lower end-to-end
latency, making the tradeoff favorable for any deployment where
response time and retrieval quality are the primary constraints.
6.3 Adaptive Query Budget Prediction
To justify replacing the traditional sampling-based approach with
a learned predictor, we must evaluate the relative overhead in-
troduced to the retrieval pipeline. We define our predictor’s total
latency as the sum of feature collection and model inference, com-
paring it directly against the sampling stage overhead in Hermes
[23]. Our objective is to demonstrate that replacing a heuristic-
based search with a predictive model does not merely trade one
computational bottleneck for another.
As illustrated in Figure 13, the predictor overhead is consistently
lower than that of the sampling phase, particularly at scale. In a
sampling-based approach, a fixed nprobe (e.g., 8) is required to
identify candidate clusters; as the datastore scales, the resulting
traversal of increasingly deep IVF lists incurs a linear growth in
latency. In contrast, our feature computation is decoupled from
list depth, operating instead on a fixed set of centroids. This archi-
tectural shift yields up to an 8 ×speedup, with the performance
advantage widening as dataset size increases.Interestingly, we observe a non-linear relationship between
speedup and batch size. At Batch Size (BS) = 1, the speedup is quite
pronounced because the overhead of a small-scale FAISS search
(used for sampling) is dominated by instruction-level latency and
poor data locality. At moderate batch sizes (e.g., BS = 32), the un-
derlying FAISS implementation achieves higher SIMD efficiency
and better amortizes fixed costs, slightly narrowing the speedup
gap. However, as we scale to BS = 128, the increased memory traffic
and computational demand of searching large IVF lists begin to
saturate the available memory bandwidth, causing the sampling
overhead to resurge. Consequently, our predictive approach, which
maintains a significantly lower and more stable computational foot-
print, demonstrates superior scalability across both dataset volume
and batch dimensionality.
6.4 Retrieval Accuracy and Latency Trade-offs
0 200 400 600 800
Retrieval latency (ms)0%20%40%60%80%100%Recall per query
Aldebaran Hermes
Figure 15: A focused view of the 100M datastore queries from
Figure 14 exhibiting high intrinsic difficulty. Aldebaran pri-
oritizes accuracy by scaling search depth.
To evaluate Aldebaran in a real-world setting, we performed re-
trieval across 1,000 queries from the HotpotQA dataset [ 31] across
various datastore configurations. Figure 14 illustrates the relation-
ship between retrieval recall, defined as the fraction of top-k docu-
ments matching the brute-force ground truth, and the correspond-
ing retrieval latency. The primary objective of our model is to
simultaneously maximize recall while minimizing latency, ensuring
10

Aldebaran: Algorithm-system Co-design via Micro-cluster Balancing and Adaptive Query Searching for RAG
that the LLM receives the most relevant context without incurring
a performance penalty.
Across all configurations, the majority of Aldebaran’s data points
are concentrated in the lower-latency area compared to Hermes.
While some data points in the 50M and 100M datastores appear on
the higher-latency side, this is a deliberate result of our adaptive
search ensuring high recall for intrinsically difficult queries. Our
framework is designed to satisfy a baseline recall threshold before
optimizing for speed, as sacrificing accuracy for latency would
undermine the factual reliability of the RAG system.
To further analyze the high-latency instances, Figure 15 zooms
in on queries characterized by high difficulty that require greater
search depth. In such specific cases, Aldebaran successfully adapts
its search budget to achieve 91% recall, whereas Hermes remains
limited to 77.5%. While our system may not offer a significant
speedup over Hermes in these high-difficulty instances, it ensures
that retrieval accuracy is strictly maintained where static methods
fail.
On average, the performance gains across datastore scales re-
main robust. At the 10M scale, Aldebaran achieves 91.19% recall
versus 90.33% for Hermes, while delivering a 3.29 ×retrieval latency
speedup. This trend continues at 50M, where Aldebaran maintains
91.2% recall compared to 88% for Hermes with a 2.74 ×speedup,
and at 100M, where Aldebaran reaches 90% recall against 89% for
Hermes while providing a 1.84 ×improvement in retrieval latency.
To understand why Aldebaran achieves these performance gains,
we conduct an atomic analysis of the trade-offs between search
depth and accuracy. Figure 16 illustrates the relationship between
the𝑛𝑝𝑟𝑜𝑏𝑒 parameter and Normalized Discounted Cumulative Gain
(NDCG) using TriviaQA queries. Two primary factors drive Alde-
baran’s superiority over the static approach used in Hermes. First, at
any given𝑛𝑝𝑟𝑜𝑏𝑒 , Aldebaran achieves significantly lower retrieval
latency because it eliminates the sampling overhead and leverages
load-balanced clusters to prevent stragglers from throttling parallel
execution. In contrast, Hermes relies on a static search depth that
often results inoverpayingcomputational costs for easy queries or
underpayingfor complex ones, which directly degrades NDCG.
Second, Aldebaran achieves higher NDCG at lower search depths;
at𝑛𝑝𝑟𝑜𝑏𝑒= 32, Aldebaran nears 90% recall, whereas Hermes re-
mains closer to 80%. This accuracy stems from our micro-clustering
strategy, which decouples semantic grouping from physical shard-
ing. By scattering semantic groups across all available CPU clusters,
Aldebaran ensures that every node performs a shallow, high-speed
00.040.080.120.16
8 16 32 64 128Retrieval Latency (s)
Probe DepthHermes Aldebaran
0.60.70.80.91
8 16 32 64 128NDCG
Probe Depth
Figure 16: Latency-Accuracy Trade-off. A comparison of re-
trieval latency versus NDCG for Hermes and Aldebaran
across varying nprobe configurations.
0123456789
0 100 200 300 400 500Load Imbalance
Micro -cluster No.BaselineFigure 17: Impact of Micro-cluster Count on Load Imbalance
search in parallel. This maximized parallelism allows the system
to capture relevant documents across the entire embedding space
much faster than a deep search restricted to a few unbalanced
shards.
6.5 Ablation Studies
Impact of Micro-cluster Count on Load Imbalance. We con-
ducted an ablation study to evaluate how the number of micro-
clusters affects load distribution. This analysis was performed using
a synthetic low-uniformity dataset to represent our worst-case sce-
nario. As shown in Figure 17, when the number of micro-clusters
is set to 10, the system defaults to vanilla 𝑘-means, serving as our
baseline. As we increase the count, we observe that the load bal-
ance plateaus starting at approximately 200 micro-clusters. Beyond
this point, the distribution of vectors becomes highly equitable,
resulting in nearly equivalent average list sizes across the clusters.
Generalizability Across LLM Architectures:To ensure that
our performance gains are not model-specific, we evaluate the end-
to-end speedup of Aldebaran using the Gemma-2 (9B) model [ 25].
As illustrated in Figure 18, the system exhibits performance trends
consistent with those observed in Figure 11. Despite the increased
computational load of the 9B parameter generation stage, Aldebaran
yields superior performance gains over the baselines, demonstrating
robust scalability across varying batch sizes, datastore scales, and
stride lengths.
CPU Cores Scaling:Figure 19 varies the CPU core count to
isolate its effect on end-to-end latency (100M datastore, Gemma-
2 9B, batch size 32). Aldebaran’s performance advantage is most
pronounced at low core counts where retrieval dominates, before
stabilizing at a1 .6×margin as both systems saturate at roughly
16 cores due to fixed generation costs and irreducible retrieval
floors. Notably, Hermes plateaus higher because its data layout
creates an imbalanced bottleneck shard with an irreducible scan cost
3×that of Aldebaran’s balanced shards. While provisioning more
cores cannot overcome this structural layout constraint, rebalancing
shards via micro-clustering allows Aldebaran to match Hermes’
best performance using just a third of the cores
Network Sensitivity Analysis: To evaluate how network con-
gestion impacts Aldebaran, we inject up to 100ms of jitter into
the retrieval phase of a single node, well exceeding typical intra-
datacenter tail RTTs. We report retrieval 𝑝99rather than end-to-end
𝑝99because the congestion targets the distributed retrieval phase,
making this the most exposed view of its impact. As shown in Fig-
ure 20, single-node congestion does not disproportionately degrade
Aldebaran as its retrieval latency remains flat across the realistic
11

Yadav et al.
02468
1 16 32 64 128PipeRAG RAGCache Hermes Aldebaran
02468
10M 50M 100M0246810
4 8 16 32
Batch Sizes Datastore Sizes Stride LengthsLatency Speedup 
(over Baseline) 
Figure 18: Comparative performance of Aldebaran against state-of-the-art RAG acceleration techniques on Gemma-2 (9B).
Speedup is measured relative to an unoptimized RAG baseline across varying batch sizes, datastore scales, and retrieval
frequencies (stride lengths).
010203040506070
0 5 10 15E2E Latency (s)
Number of CPU coresHermes Aldebaran
Figure 19: Performance comparison of Aldebaran and Her-
mes against the RAG baseline across varying CPU core
counts.
regime (≤10ms of RTTs) and rises only gradually under pathologi-
cal congestion, maintaining a20 ×advantage over Hermes within
the realistic range and ∼7×at 100ms. Conversely, Hermes’ appar-
ent insensitivity reflects masking rather than structural resilience;
its severe data-skew straggler already dominates retrieval, hiding
the network slowdown beneath an architectural bottleneck that
Aldebaran eliminates.
7 Related Works
Lewis et al. introduced RAG as a general-purpose framework com-
bining parametric and non-parametric memory for language gener-
ation [ 17], establishing the dense vector index as the backbone of
modern knowledge-intensive NLP systems. Subsequent work has
accelerated the RAG pipeline through pipelining [ 11], caching [ 12],
systematic serving optimization [ 10], and co-optimization of gener-
ation and retrieval [ 6]. On the retrieval side, ANN search methods
01002003004005006007008009001000
0 1 5 10 25 50 100Retrieval p99 ( ms)
Jitter ( ms)Hermes Aldebaran
Figure 20: Network sensitivity of Aldebaran and Hermes to
transient congestion injected on a cluster.form the foundation of large-scale vector datastores: FAISS [ 13]
provides efficient IVF-based search with optional product quanti-
zation, HNSW [ 19] achieves strong recall-throughput trade-offs
through hierarchical graph traversal, and DiskANN [ 24] extends
billion-scale search to SSD-resident indices. Distributing these in-
dices across nodes introduces fundamental bottlenecks: sharding
graph-based indexes causes cross-node access to constitute over
80% of search steps [ 30], while standard k-means partitioning pro-
duces unbalanced cluster sizes that create straggler bottlenecks
at scale [ 9]. Aldebaran closes this gap through micro-clustering,
decoupling semantic grouping from physical sharding to enforce
balanced load distribution without sacrificing retrieval accuracy.
8 Conclusions
Large-scale RAG systems face two fundamental and compounding
bottlenecks: load imbalance across distributed CPU datastores, and
static search budgets that treat all queries as equally expensive.
Aldebaran addresses both through a tightly integrated algorithm-
system co-design. Our micro-clustering algorithm decouples se-
mantic grouping from physical sharding, providing a load-balanced
partitioning that eliminates the straggler effect without sacrificing
retrieval coherence. Our adaptive query search leverages a light-
weight Gradient Boosting Regressor to predict per-query search
depth from cheap centroid-level features, ensuring that compu-
tational effort is proportional to query difficulty rather than uni-
formly over-provisioned. Together, these contributions transform
distributed RAG retrieval from a rigid, imbalance-prone pipeline
into a workload-aware architecture that scales gracefully with data-
store size and query diversity.
Our evaluation demonstrates that these gains are robust and
practical. Aldebaran consistently outperforms state-of-the-art dis-
tributed RAG systems across varying batch sizes, datastore scales,
and retrieval frequencies, achieving up to 1.61 ×speedup over the
strongest distributed baseline and over 8 ×over monolithic systems.
Critically, these latency improvements do not come at the cost
of accuracy as Aldebaran reaches 91% recall on difficult queries
where static baselines plateau at 77.5%, and our adaptive predictor
introduces less overhead than the sampling phase it replaces. As
RAG systems continue to scale toward billion-vector datastores, the
principles underlying Aldebaran, balanced partitioning, workload-
aware search, and co-designed cluster topology provide a principled
foundation for efficient, accurate retrieval at scale.
12

Aldebaran: Algorithm-system Co-design via Micro-cluster Balancing and Adaptive Query Searching for RAG
References
[1] Damai Dai, Chengqi Deng, Chenggang Zhao, R. X. Xu, Huazuo Gao, Deli Chen,
Jiashi Li, Wangding Zeng, Xingkai Yu, Y. Wu, Zhenda Xie, Y. K. Li, Panpan Huang,
Fuli Luo, Chong Ruan, Zhifang Sui, and Wenfeng Liang. 2024. DeepSeekMoE:
Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models.
arXiv:2401.06066 [cs.CL] https://arxiv.org/abs/2401.06066
[2]Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. 2022.
FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.
arXiv:2205.14135 [cs.LG] https://arxiv.org/abs/2205.14135
[3] Matthijs Douze, Alexandr Guzhva, Chengqi Deng, Jeff Johnson, Gergely Szilvasy,
Pierre-Emmanuel Mazaré, Maria Lomeli, Lucas Hosseini, and Hervé Jégou. 2024.
The Faiss library. arXiv:2401.08281 [cs.LG]
[4]Ronald Fagin, Amnon Lotem, and Moni Naor. 2003. Optimal aggregation al-
gorithms for middleware.J. Comput. Syst. Sci.66, 4 (June 2003), 614–656.
https://doi.org/10.1016/S0022-0000(03)00026-6
[5]R. L. Graham. 1969. Bounds on Multiprocessing Timing Anomalies.SIAM
J. Appl. Math.17, 2 (1969), 416–429. https://doi.org/10.1137/0117039
arXiv:https://doi.org/10.1137/0117039
[6] Zhengding Hu, Vibha Murthy, Zaifeng Pan, Wanlu Li, Xiaoyi Fang, Yufei Ding,
and Yuke Wang. 2025. HedraRAG: Coordinating LLM Generation and Database
Retrieval in Heterogeneous RAG Serving. arXiv:2507.09138 [cs.DB] https:
//arxiv.org/abs/2507.09138
[7]Gautier Izacard, Patrick Lewis, Maria Lomeli, Lucas Hosseini, Fabio Petroni,
Timo Schick, Jane Dwivedi-Yu, Armand Joulin, Sebastian Riedel, and Edouard
Grave. 2022. Atlas: Few-shot Learning with Retrieval Augmented Language
Models. arXiv:2208.03299 [cs.CL] https://arxiv.org/abs/2208.03299
[8] Herve Jegou, Matthijs Douze, and Cordelia Schmid. 2011. Product Quantization
for Nearest Neighbor Search.IEEE Trans. Pattern Anal. Mach. Intell.33, 1 (Jan.
2011), 117–128. https://doi.org/10.1109/TPAMI.2010.57
[9] Wenqi Jiang. 2025. RAG-Stack: Co-Optimizing RAG Quality and Performance
From the Vector Database Perspective. arXiv:2510.20296 [cs.DB] https://arxiv.
org/abs/2510.20296
[10] Wenqi Jiang, Suvinay Subramanian, Cat Graves, Gustavo Alonso, Amir Yaz-
danbakhsh, and Vidushi Dadu. 2025. RAGO: Systematic Performance Opti-
mization for Retrieval-Augmented Generation Serving. InProceedings of the
52nd Annual International Symposium on Computer Architecture (ISCA ’25). As-
sociation for Computing Machinery, New York, NY, USA, 974–989. https:
//doi.org/10.1145/3695053.3731093
[11] Wenqi Jiang, Shuai Zhang, Boran Han, Jie Wang, Bernie Wang, and Tim Kraska.
2024. PipeRAG: Fast Retrieval-Augmented Generation via Algorithm-System
Co-design. arXiv:2403.05676 [cs.CL] https://arxiv.org/abs/2403.05676
[12] Chao Jin, Zili Zhang, Xuanlin Jiang, Fangyue Liu, Xin Liu, Xuanzhe Liu, and Xin
Jin. 2024. RAGCache: Efficient Knowledge Caching for Retrieval-Augmented
Generation. arXiv:2404.12457 [cs.DC] https://arxiv.org/abs/2404.12457
[13] Jeff Johnson, Matthijs Douze, and Hervé Jégou. 2017. Billion-scale similarity
search with GPUs. arXiv:1702.08734 [cs.CV] https://arxiv.org/abs/1702.08734
[14] Mandar Joshi, Eunsol Choi, Daniel S. Weld, and Luke Zettlemoyer. 2017. TriviaQA:
A Large Scale Distantly Supervised Challenge Dataset for Reading Comprehen-
sion. arXiv:1705.03551 [cs.CL] https://arxiv.org/abs/1705.03551
[15] Kashif Nizam Khan, Mikael Hirki, Tapio Niemi, Jukka K. Nurminen, and
Zhonghong Ou. 2018. RAPL in Action: Experiences in Using RAPL for Power
Measurements.ACM Trans. Model. Perform. Eval. Comput. Syst.3, 2, Article 9
(March 2018), 26 pages. https://doi.org/10.1145/3177754
[16] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng,
Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. 2023. Efficient
Memory Management for Large Language Model Serving with PagedAtten-
tion. InProceedings of the ACM SIGOPS 29th Symposium on Operating Systems
Principles.
[17] Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir
Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen tau Yih, Tim
Rocktäschel, Sebastian Riedel, and Douwe Kiela. 2021. Retrieval-Augmented
Generation for Knowledge-Intensive NLP Tasks. arXiv:2005.11401 [cs.CL]
https://arxiv.org/abs/2005.11401
[18] Shangyu Liu, Zhenzhe Zheng, Xiaoyao Huang, Fan Wu, Guihai Chen, and Jie Wu.
2025. DRAGON: Enhancing On-Device Model Performance with Distributed
Retrieval-Augmented Generation. InProceedings of the Twenty-Sixth International
Symposium on Theory, Algorithmic Foundations, and Protocol Design for Mobile
Networks and Mobile Computing(Rice University, Houston, TX, USA)(MobiHoc
’25). Association for Computing Machinery, New York, NY, USA, 221–230. https:
//doi.org/10.1145/3704413.3764419
[19] Yu. A. Malkov and D. A. Yashunin. 2018. Efficient and robust approximate
nearest neighbor search using Hierarchical Navigable Small World graphs.
arXiv:1603.09320 [cs.DS] https://arxiv.org/abs/1603.09320
[20] Jason Mohoney, Devesh Sarda, Mengze Tang, Shihabur Rahman Chowdhury,
Anil Pacaci, Ihab F. Ilyas, Theodoros Rekatsinas, and Shivaram Venkataraman.
2025. Quake: adaptive indexing for vector search. InProceedings of the 19th
USENIX Conference on Operating Systems Design and Implementation(Boston,MA, USA)(OSDI ’25). USENIX Association, USA, Article 9, 17 pages.
[21] Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Dmytro Okhonko, Samuel
Broscheit, Gautier Izacard, Patrick Lewis, Barlas Oğuz, Edouard Grave, Wen
tau Yih, and Sebastian Riedel. 2022. The Web Is Your Oyster - Knowledge-
Intensive NLP against a Very Large Web Corpus. arXiv:2112.09924 [cs.CL]
https://arxiv.org/abs/2112.09924
[22] Michael Shen, Muhammad Umar, Kiwan Maeng, G. Edward Suh, and Udit Gupta.
2024. Towards Understanding Systems Trade-offs in Retrieval-Augmented Gener-
ation Model Inference. arXiv:2412.11854 [cs.AR] https://arxiv.org/abs/2412.11854
[23] Michael Shen, Muhammad Umar, Kiwan Maeng, G. Edward Suh, and Udit Gupta.
2025. Hermes: Algorithm-System Co-design for Efficient Retrieval-Augmented
Generation At-Scale. InProceedings of the 52nd Annual International Symposium
on Computer Architecture (ISCA ’25). Association for Computing Machinery, New
York, NY, USA, 958–973. https://doi.org/10.1145/3695053.3731076
[24] Harsha Vardhan Simhadri, Ravishankar Krishnaswamy, Gopal Srinivasa,
Suhas Jayaram Subramanya, Andrija Antonijevic, Dax Pryce, David Kaczyn-
ski, Shane Williams, Siddarth Gollapudi, Varun Sivashankar, Neel Karia, Aditi
Singh, Shikhar Jaiswal, Neelam Mahapatro, Philip Adams, Bryan Tower, and
Yash Patel. [n. d.].
[25] Gemma Team, Thomas Mesnard, Cassidy Hardin, Robert Dadashi, Surya Bhu-
patiraju, Shreya Pathak, Laurent Sifre, Morgane Rivière, Mihir Sanjay Kale,
Juliette Love, Pouya Tafti, Léonard Hussenot, Pier Giuseppe Sessa, Aakanksha
Chowdhery, Adam Roberts, Aditya Barua, Alex Botev, Alex Castro-Ros, Ambrose
Slone, Amélie Héliou, Andrea Tacchetti, Anna Bulanova, Antonia Paterson, Beth
Tsai, Bobak Shahriari, Charline Le Lan, Christopher A. Choquette-Choo, Clé-
ment Crepy, Daniel Cer, Daphne Ippolito, David Reid, Elena Buchatskaya, Eric
Ni, Eric Noland, Geng Yan, George Tucker, George-Christian Muraru, Grigory
Rozhdestvenskiy, Henryk Michalewski, Ian Tenney, Ivan Grishchenko, Jacob
Austin, James Keeling, Jane Labanowski, Jean-Baptiste Lespiau, Jeff Stanway,
Jenny Brennan, Jeremy Chen, Johan Ferret, Justin Chiu, Justin Mao-Jones, Kather-
ine Lee, Kathy Yu, Katie Millican, Lars Lowe Sjoesund, Lisa Lee, Lucas Dixon,
Machel Reid, Maciej Mikuła, Mateo Wirth, Michael Sharman, Nikolai Chinaev,
Nithum Thain, Olivier Bachem, Oscar Chang, Oscar Wahltinez, Paige Bailey,
Paul Michel, Petko Yotov, Rahma Chaabouni, Ramona Comanescu, Reena Jana,
Rohan Anil, Ross McIlroy, Ruibo Liu, Ryan Mullins, Samuel L Smith, Sebastian
Borgeaud, Sertan Girgin, Sholto Douglas, Shree Pandya, Siamak Shakeri, So-
ham De, Ted Klimenko, Tom Hennigan, Vlad Feinberg, Wojciech Stokowiec, Yu
hui Chen, Zafarali Ahmed, Zhitao Gong, Tris Warkentin, Ludovic Peran, Minh
Giang, Clément Farabet, Oriol Vinyals, Jeff Dean, Koray Kavukcuoglu, Demis
Hassabis, Zoubin Ghahramani, Douglas Eck, Joelle Barral, Fernando Pereira, Eli
Collins, Armand Joulin, Noah Fiedel, Evan Senter, Alek Andreev, and Kathleen
Kenealy. 2024. Gemma: Open Models Based on Gemini Research and Technology.
arXiv:2403.08295 [cs.CL] https://arxiv.org/abs/2403.08295
[26] Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne
Lachaux, Timothée Lacroix, Baptiste Rozière, Naman Goyal, Eric Hambro,
Faisal Azhar, Aurelien Rodriguez, Armand Joulin, Edouard Grave, and Guil-
laume Lample. 2023. LLaMA: Open and Efficient Foundation Language Models.
arXiv:2302.13971 [cs.CL] https://arxiv.org/abs/2302.13971
[27] Jianguo Wang, Xiaomeng Yi, Rentong Guo, Hai Jin, Peng Xu, Shengjun Li, Xi-
angyu Wang, Xiangzhou Guo, Chengming Li, Xiaohai Xu, et al .2021. Milvus:
A Purpose-Built Vector Data Management System. InProceedings of the 2021
International Conference on Management of Data. 2614–2627.
[28] Tianxia Wang, Zhuofu Chen, Xingda Wei, Jinyu Gu, Rong Chen, and Haibo
Chen. 2024. Characterizing Network Requirements for GPU API Remoting in AI
Applications. arXiv:2401.13354 [cs.OS] https://arxiv.org/abs/2401.13354
[29] Shitao Xiao, Zheng Liu, Peitian Zhang, and Niklas Muennighoff. 2023.
C-Pack: Packaged Resources To Advance General Chinese Embedding.
arXiv:2309.07597 [cs.CL]
[30] Yuming Xu, Qianxi Zhang, Qi Chen, Baotong Lu, Menghao Li, Philip Adams,
Mingqin Li, Zengzhong Li, Jing Liu, Cheng Li, and Fan Yang. 2025. Scal-
able Distributed Vector Search via Accuracy Preserving Index Construction.
arXiv:2512.17264 [cs.DC] https://arxiv.org/abs/2512.17264
[31] Zhilin Yang, Peng Qi, Saizheng Zhang, Yoshua Bengio, William W. Cohen, Ruslan
Salakhutdinov, and Christopher D. Manning. 2018. HotpotQA: A Dataset for
Diverse, Explainable Multi-hop Question Answering. arXiv:1809.09600 [cs.CL]
https://arxiv.org/abs/1809.09600
[32] Qianxi Zhang, Shuotao Xu, Qi Chen, Guoxin Sui, Jiadong Xie, Zhizhen Cai,
Yaoqi Chen, Yinxuan He, Yuqing Yang, Fan Yang, Mao Yang, and Lidong Zhou.
2023. VBASE: Unifying Online Vector Similarity Search and Relational Queries
via Relaxed Monotonicity. In17th USENIX Symposium on Operating Systems
Design and Implementation (OSDI 23). USENIX Association, Boston, MA, 377–395.
https://www.usenix.org/conference/osdi23/presentation/zhang-qianxi
[33] Susan Zhang, Stephen Roller, Naman Goyal, Mikel Artetxe, Moya Chen, Shuohui
Chen, Christopher Dewan, Mona Diab, Xian Li, Xi Victoria Lin, Todor Mihaylov,
Myle Ott, Sam Shleifer, Kurt Shuster, Daniel Simig, Punit Singh Koura, Anjali
Sridhar, Tianlu Wang, and Luke Zettlemoyer. 2022. OPT: Open Pre-trained
Transformer Language Models. arXiv:2205.01068 [cs.CL]
13

Yadav et al.
[34] Justin Zobel and Alistair Moffat. 2006. Inverted files for text search engines.ACM
Comput. Surv.38, 2 (July 2006), 6–es. https://doi.org/10.1145/1132956.1132959
14