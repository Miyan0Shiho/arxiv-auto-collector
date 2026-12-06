# Adapting Graph Construction with Learned Matrices for Cross-Modal Vector Search

**Authors**: Zekai Wu, Rong-Hua Li, Junjie Yao, Qiangqiang Dai, Guoren Wang, Xiaowei Zhu, Kai Zeng

**Published**: 2026-11-30 08:58:26

**PDF URL**: [https://arxiv.org/pdf/2611.40712v2](https://arxiv.org/pdf/2611.40712v2)

## Abstract
Recent advances in multimodal retrieval-augmented generation (RAG) have increased the demand for efficient out-of-distribution (OOD) vector search, in which query and base vectors follow different distributions. Mainstream graph-based indexes perform well for in-distribution (ID) queries but often require substantially more distance computations for OOD queries to achieve the same recall. Despite using historical queries to improve graph construction, existing OOD indexes still lead to inefficient search paths. In this paper, we propose Matrix, a graph-based index that calibrates construction distances by matching the second moments of distance differences induced by base vectors and OOD queries. We derive a unique symmetric positive definite solution and prove that paired transformations preserve the original distances between queries and base vectors. To efficiently reach scattered nearest neighbors, we learn a binary tree from historical OOD queries and their nearest neighbors to quickly select suitable entry vertices. Extensive experiments on four real-world OOD datasets show that, at matched Recall@100, Matrix achieves up to 2.97x the throughput of the fastest state-of-the-art OOD index and up to 43% fewer distance computations than the baseline with the lowest count, while maintaining a modest index cost. With only 1/40 as many historical queries, Matrix outperforms all evaluated baselines on LAION.

## Full Text


<!-- PDF content starts -->

Adapting Graph Construction with Learned Matrices for
Cross-Modal Vector Search
Zekai Wu
Rong-Hua Li
Beijing Institute of
Technology
Beijing, China
zekaiwu@bit.edu.cn
lironghuabit@126.comJunjie Yao
East China Normal
University
Shanghai, China
junjie.yao@sei.ecnu.edu.cnQiangqiang Dai
Guoren Wang
Beijing Institute of
Technology
Beijing, China
qiangd66@gmail.com
wanggrbit@126.comXiaowei Zhu
Kai Zeng
Huawei Technologies Co.,
Ltd.
Beijing, China
zhuxiaowei15@huawei.com
kai.zeng@huawei.com
ABSTRACT
Recent advances in multimodal retrieval-augmented generation
(RAG) have increased the demand for efficient out-of-distribution
(OOD) vector search, in which query and base vectors follow dif-
ferent distributions. Mainstream graph-based indexes perform well
for in-distribution (ID) queries but often require substantially more
distance computations for OOD queries to achieve the same recall.
Despite using historical queries to improve graph construction,
existing OOD indexes still lead to inefficient search paths. In this
paper, we proposeMatrix, a graph-based index that calibrates con-
struction distances by matching the second moments of distance
differences induced by base vectors and OOD queries. We derive a
unique symmetric positive definite solution and prove that paired
transformations preserve the original distances between queries
and base vectors. To efficiently reach scattered nearest neighbors,
we learn a binary tree from historical OOD queries and their nearest
neighbors to quickly select suitable entry vertices. Extensive ex-
periments on four real-world OOD datasets show that, at matched
Recall@100,Matrixachieves up to2 .97×the throughput of the
fastest state-of-the-art OOD index and up to43%fewer distance
computations than the baseline with the lowest count, while main-
taining a modest index cost. With only1 /40as many historical
queries,Matrixoutperforms all evaluated baselines on LAION.
PVLDB Reference Format:
Zekai Wu, Rong-Hua Li, Junjie Yao, Qiangqiang Dai, Guoren Wang,
Xiaowei Zhu, and Kai Zeng. Adapting Graph Construction with Learned
Matrices for Cross-Modal Vector Search. PVLDB, 20(1): XXX-XXX, 2027.
doi:XX.XX/XXX.XX
PVLDB Artifact Availability:
The source code, data, and/or other artifacts have been made available at
https://github.com/Mingle-2012/matrix-ood.
1 INTRODUCTION
With the growing use of large language models (LLMs) in retrieval-
augmented generation (RAG), efficient retrieval from large multime-
dia datasets containing text, images, audio, and video [ 3,32,36,39]
This work is licensed under the Creative Commons BY-NC-ND 4.0 International
License. Visit https://creativecommons.org/licenses/by-nc-nd/4.0/ to view a copy of
this license. For any use beyond those covered by this license, obtain permission by
emailing info@vldb.org. Copyright is held by the owner/author(s). Publication rights
licensed to the VLDB Endowment.
Proceedings of the VLDB Endowment, Vol. 20, No. 1 ISSN 2150-8097.
doi:XX.XX/XXX.XX
Search
Assets
Knowledge
Text Query
urban
transportation
Text
Encoder
Image
Encoder
Video
Encoder
Audio
Encoder
Image
Video
Audio
Query
Embedding
Content
Embeddings
Index es
Embedding Space
Relevant
Content
Image
Video
Audio
• Scale
• Recall
• LatencyGraphFigure 1: Multimodal content retrieval. A text query searches
images, videos, and audio through a graph-based index.
has become increasingly important. AI applications retrieve rele-
vant content by encoding both stored items and queries as vectors
in a shared embedding space [ 7,14,21,33], as illustrated in Fig-
ure 1. To avoid scanning the full dataset, retrieval systems build in-
dexes over the stored vectors to find approximate nearest neighbors
(ANN) efficiently [ 1,10]. Graph-based indexes [ 12,17,22,26,40]
offer a strong balance of accuracy and query efficiency in public
benchmarks [ 1,2,38,46] and are widely used in vector database
systems [5, 30, 42, 45, 55, 57].
In a graph-based index, each vertex represents a base vector, and
its outgoing edges are selected based on distances between base vec-
tors during construction. During retrieval, the search follows these
edges according to distances between the query and base vectors.
Existing graph-based indexes [ 12,26,31,40] are typically designed
for retrieval within a single modality, assuming that query and base
vectors follow the same distribution. However, many AI applica-
tions now require retrieval across modalities. For example, recent
RAG methods [ 7,47,48] retrieve images to answer text questions.
Although multimodal encoders map related content into a shared
embedding space, vectors from different modalities often follow
different distributions [ 23,33], giving rise to out-of-distribution
(OOD) queries [ 6,19,20,52]. This distribution gap can be quantified
by Mahalanobis distance [ 6,52], which accounts for the mean and
covariance of base vectors. On WebVid [ 3], the median Mahalanobis
distance to the fitted video distribution is 21 for video queries versus
322 for text queries.
This distribution shift creates two challenges [ 52] for graph
search. First, OOD queries may struggle to reach their nearest
neighbors from the entry vertex. Since graph edges are selected
arXiv:2611.40712v2  [cs.DB]  1 Dec 2026

Entry Vertex
Longer Search PathqIDqOOD
Base Data Vertex
Entry Vertex
ID Query ( qID)
OOD Query ( qOOD)
ID Nearest Neighbor
Discovered OOD Neighbor
Missed OOD Neighbor
ID Search Path
OOD Search Path
True ID NeighborsFigure 2: Graph search for ID and OOD queries. The ID query
reaches nearby answers along a short path. The OOD query
follows a longer path and discovers only some of its nearest
neighbors.
based on distances between base vectors, OOD queries may rank
vertices on useful search paths poorly. With a limited search width,
these vertices may be discarded before their neighbors are explored,
leading to longer search paths or missed answers. On WebVid, at
a search width of 32, HNSW [ 26], Vamana [ 40], and PiPNN [ 35]
graphs built from video vectors retrieve no exact nearest neighbors
for11.4%–13.6%of text queries (see §3.1 for details). Second, the
nearest neighbors of an OOD query may be scattered across graph
regions [ 6,19,52]. For example, videos of the same action may lie
in separate regions due to differences in background or viewpoint.
Even after reaching one region, its candidate queue can fill with
nearby vertices, leaving other regions unexplored. As shown in
Figure 2, the in-distribution (ID) query reaches its neighbors along
a short path within one region, whereas the OOD query follows a
longer path to one of its neighbors and misses another region.
Several graph-based methods have been proposed to improve
OOD search by incorporating sampled OOD queries into graph con-
struction or repair. RobustVamana [ 20] connects base vectors that
appear together among the exact nearest neighbors of OOD queries.
RoarGraph [ 6] takes this idea further by constructing a bipartite
graph between OOD queries and their nearest neighbors and pro-
jecting these connections onto the base vertices. More recently, two
state-of-the-art approaches have addressed OOD search through
different strategies. CDMG [ 52] focuses on improving search paths
across distributions, and its variant CDMG+ constructs the graph
by combining each base vector with the mean of its nearby OOD
queries. In contrast, NGFix and RFix [19] improve existing graphs
through edge repair. NGFix adds connections among the exact near-
est neighbors of OOD queries, while RFix adds edges from vertices
where searches stop before reaching their nearest neighbors.
Despite the progress made by these methods, finding all the
nearest neighbors of an OOD query can still require a substantially
wider search. RoarGraph and NGFix introduce connections based
on OOD queries, but a fundamental limitation is that neighbor
selection during graph construction remains largely governed by
distances between vectors from the original data modality. CDMG+
incorporates OOD queries into distance computations during con-
struction, but averaging nearby queries may cancel distance dif-
ferences when individual queries favor different neighbors. On
CC3M [ 37], we evaluate 2,048 text queries at a search width of 32.RoarGraph, CDMG+, and NGFix each find at least one exact nearest
neighbor for approximately 99% of the queries, yet nearly half of
the queries on each graph still miss at least one of their ten exact
nearest neighbors. Doubling the search width for CDMG+ reduces
the fraction of queries with incomplete results from 47.4% to 28.4%,
at the cost of 54% more distance computations. The remaining chal-
lenge is therefore not merely to reach an exact nearest neighbor,
but to recover the full set efficiently. To address this challenge, we
adapt graph construction to the distribution of OOD queries and
learn where to start the search.
Our Contributions.We presentMatrix, a graph-based index
for OOD search that uses historical OOD queries to improve both
graph construction and entry vertex selection.Matrixlearns a
matrix to align the distance differences induced by base vectors with
those induced by OOD queries, thereby adjusting edge selection
during construction. We derive a unique positive definite metric
by matching the second moments of these distance differences
and introduce paired transformations that preserve the original
distance between queries and base vectors. Guided by the learned
metric,Matrixconstructs the graph and repairs its connections
using historical OOD queries. To reduce the cost of reaching the
nearest neighbors,Matrixlearns a binary tree that groups queries
according to the regions containing their nearest neighbors. A new
query traverses the tree to quickly select suitable entry vertices
and performs a single graph search using the original distance. We
summarize our contributions as follows.
•We analyze how base vectors and OOD queries differ in neighbor
preferences and how a fixed entry vertex affects nearest neighbor
recovery (§3).
•We derive a unique positive definite metric that matches the
second moments of distance differences and prove that the paired
transformations preserve the original distance between queries
and base vectors (§4.1).
•We proposeMatrix, which constructs and repairs a graph using
the learned metric and historical OOD queries. We further design
a query entry tree that efficiently selects suitable entry vertices
learned from historical OOD queries (§4.2 and §4.3).
•Extensive experiments on real-world OOD datasets demonstrate
the superior efficiency and effectiveness ofMatrixwith modest
index construction costs (§5).
2 PRELIMINARIES
2.1 Approximate Nearest Neighbor Search
Let𝑋={𝑥𝑖}𝑛
𝑖=1be a dataset of 𝑛vectors, where each vector 𝑥𝑖∈
R1×𝑑has an identifier 𝑖. Given a query vector 𝑞∈R1×𝑑, the objective
of vector similarity search is to find the 𝑘base vectors in 𝑋closest
to𝑞. We use the inner product distance 𝛿(𝑞,𝑥𝑖)= 1−𝑞𝑥⊤
𝑖, so
ranking vectors by increasing distance is equivalent to ranking
them by decreasing inner product. For cosine similarity search, we
normalize both query and base vectors to unit length, in which case
𝛿is equivalent to the cosine distance.
Definition 2.1 (Exact vector similarity search).Given a dataset 𝑋,
a query𝑞, and1≤𝑘≤𝑛 , exact vector similarity search returns an
ordered list 𝑇𝑘(𝑞)containing the identifiers of the 𝑘base vectors
2

with the smallest distances to𝑞, satisfying
𝛿(𝑞,𝑥𝑖)≤𝛿(𝑞,𝑥 𝑗)for all𝑖∈𝑇 𝑘(𝑞)and𝑗∉𝑇 𝑘(𝑞).
Exhaustive search computes distances to all 𝑛base vectors, re-
quiring𝑂(𝑛𝑑) time. Approximate nearest neighbor search (ANNS)
uses an index to retrieve a result list 𝑅𝑘(𝑞)without scanning the
full dataset [ 8,10,26]. Its objective is to recover as many exact near-
est neighbors as possible while reducing the search cost. Search
accuracy is measured by
Recall@𝑘(𝑞)=|𝑅𝑘(𝑞)∩𝑇𝑘(𝑞)|
𝑘.(1)
The recall of a query set is the average recall over all its queries.
Search efficiency is measured by queries per second (QPS) and
the number of distance computations (NDC), which reflect query
throughput and computational cost, respectively.
2.2 Graph-based ANNS Methods
Graph-based indexes [ 12,26,31,35] connect base vectors through
edges, allowing a search to explore promising candidates without
comparing the query with every base vector.
Definition 2.2 (Graph-based index).A graph-based index on 𝑋
maintains a directed graph 𝐺=(𝑉,𝐸) , where each vertex 𝑣𝑖∈𝑉
corresponds to a base vector 𝑥𝑖. An edge(𝑣𝑖,𝑣𝑗)∈𝐸 allows the
search to evaluate the distance to 𝑥𝑗when expanding 𝑣𝑖. The search
typically starts from a fixed or randomly selected entry vertex and
traverses the graph to find the nearest neighbors of a query.
Graph construction.Many graph-based methods [ 11,18,25,40]
first identify candidate neighbors for each vertex and then select
outgoing edges from these candidates. Incremental methods [ 26]
query the current graph with the vector being inserted and may
add reverse edges after selecting its outgoing edges. These meth-
ods bound the outgoing degree and prune redundant edges based
on distances between candidates. Partition-based methods (e.g.,
PiPNN [ 35]) generate candidate edges within overlapping parti-
tions and merge the final candidate lists. Construction distances
thus determine both candidate generation and edge selection.
Beam search.Given a query 𝑞, the search starts from an entry
vertex and maintains up to 𝐿candidates, where 𝐿≥𝑘 and𝐿denotes
the search width. At each step, the search expands the closest
candidate that has not yet been expanded, computes the distances
to its unvisited neighbors, and retains the closest 𝐿candidates from
the combined set. The search terminates when no unexpanded
candidate remains in the retained set and returns the closest 𝑘
candidates. A larger search width 𝐿allows more candidates to be
retained and explored, generally improving recall at the cost of
more distance computations.
2.3 Out-of-Distribution Queries
Definition 2.3 (ID and OOD queries).Let 𝑃𝑋and𝑃𝑄denote the
distributions of base vectors and query vectors, respectively, in
a shared embedding space. Queries are in-distribution (ID) when
𝑃𝑄=𝑃𝑋and out-of-distribution (OOD) when𝑃 𝑄≠𝑃𝑋[6, 20, 52].
10 100 500050100Cumulative queries (%)CC3M
10 100 500WebVid
10 100 500LAION
Mahalanobis distance (log scale)Same modality (ID) Text (OOD)
10 100 500050100Cumulative queries (%)CC3M
10 100 500WebVid
10 100 500LAION
Mahalanobis distance (log scale)Same modality (ID) Text (OOD)Figure 3: Cumulative distributions of Mahalanobis distances
from ID and OOD queries to the dataset distribution.
In many traditional vector search applications, query and base
vectors are drawn from the same distribution. However, in multi-
modal retrieval, queries and dataset items may be encoded by differ-
ent encoders. For example, CLIP [ 33] uses separate text and image
encoders to map text and images into a shared embedding space.
Although embeddings from different modalities can be directly
compared in this space, they may follow different distributions [ 23].
This distribution gap makes graph search more challenging.
3 PROBLEM ANALYSIS AND MOTIVATION
OOD queries may rank candidate neighbors differently from the
base vectors used during graph construction. We analyze how this
difference affects edge selection and how the choice of entry vertices
affects the nearest neighbors found during search.
3.1 Problem Analysis
Problem definition.Given a dataset 𝑋, a set of historical OOD
queries𝐻={ℎ𝑗}𝑚
𝑗=1drawn from 𝑃𝑄, and their exact nearest neigh-
bor lists𝑇𝐾(ℎ𝑗)with𝐾≥𝑘 , our goal is to construct a graph 𝐺
under a given edge budget and design an entry selection rule 𝐹for
new OOD queries. For each query 𝑞,𝐹(𝑞) specifies a nonempty set
of entry vertices in 𝐺. Let𝐷𝐺,𝐹,𝐿(𝑞)denote the number of distance
computations for query 𝑞at search width 𝐿. Given a target mean
recall𝜏, our objective is to minimize E𝑞∼𝑃𝑄[𝐷𝐺,𝐹,𝐿(𝑞)] subject to
E𝑞∼𝑃𝑄[Recall@𝑘(𝑞)]≥𝜏 . All searches use the original distance
𝛿(𝑞,𝑥𝑖). We evaluate query throughput and recall on a separate set
of OOD queries not included in𝐻.
Limitations of ID methods.Conventional graph-based indexes
select neighbors based on distances between base vectors. However,
these vectors may follow a substantially different distribution from
that of OOD queries. We use Mahalanobis distance [ 6,52] to mea-
sure how far a query deviates from the dataset distribution, whose
mean and covariance are estimated from 100,000 sampled vectors
per dataset. We evaluate 2,048 additional base vectors as ID queries
and 2,048 independent text queries as OOD queries on each dataset.
As shown in Figure 3, the median Mahalanobis distance on WebVid
increases from 21 for ID queries to 322 for OOD queries. Across all
three datasets, even the fifth percentile for OOD queries exceeds
the 95th percentile for ID queries.This substantial distribution gap
raises the question of whether distances between base vectors provide
an effective basis for selecting neighbors for OOD search.
Observation 1. Base vectors and OOD queries may rank can-
didate neighbors differently.Consider two candidate neighbors
𝑢and𝑣for a base vector 𝑥, and let𝑤=(𝑢−𝑣)⊤. The distance
3

0.5 1 2 4 8050100Cumulative queries (%)CC3M
0.5 1 2 4 8WebVid
0.5 1 2 4 8LAION
Construction RMS / text RMS (log scale)Original vectors Calibrated vectors
0.5 1 2 4 8050100Cumulative queries (%)CC3M
0.5 1 2 4 8WebVid
0.5 1 2 4 8LAION
Construction RMS / text RMS (log scale)Original vectors Calibrated vectorsFigure 4: Cumulative distributions of the ratio of RMS dis-
tance differences for base vectors to those for OOD queries.
difference𝛿(𝑥,𝑣)−𝛿(𝑥,𝑢)=𝑥𝑤 determines which candidate is
closer to𝑥, whereas the corresponding difference for a query 𝑞
is𝑞𝑤. When𝑥𝑤and𝑞𝑤have opposite signs, graph construction
and query search prefer different candidates. As a result, an edge
selected during construction may lead to a vertex that is less promis-
ing for an OOD query. With a limited search width, such a vertex
may be discarded before its neighbors are explored, preventing the
search from reaching an exact nearest neighbor.
Example 3.1 (An edge choice changes the search path).Suppose
the vertex corresponding to 𝑥=( 0.6,0.6)can retain only one of
two candidate neighbors 𝑢=( 1,0)and𝑣=( 0,2). Both candidates
have an outgoing edge to 𝑡=( 2,0), the exact nearest neighbor of
𝑞=( 3,1). Since𝑥𝑢⊤=0.6and𝑥𝑣⊤=1.2, construction selects 𝑣
as the neighbor of 𝑥. However,𝑞𝑣⊤=2is smaller than 𝑞𝑥⊤=2.4,
so a search starting from 𝑥with width one discards 𝑣and returns
𝑥. If construction instead connects 𝑥to𝑢, the search reaches 𝑡
because𝑞𝑢⊤=3and𝑞𝑡⊤=6. Example 4.4 revisits this example and
illustrates how the learned metric changes the edge choice while
preserving the original query distances.
Beyond the ranking of candidates, we examine whether base
vectors and OOD queries produce distance differences of similar
magnitudes. For each of 1,024 independent text queries, we form
the column difference 𝑤between its first and tenth exact nearest
neighbors. We then compute the distance differences along each 𝑤
using another 1,024 text queries and 2,048 base vectors. For vectors
𝑝drawn from a distribution 𝑃, the second moment matrix is defined
as𝑀𝑃=E𝑝∼𝑃[𝑝⊤𝑝], which is the average outer product of the vec-
tors without subtracting their mean. The root mean square (RMS)
of the distance differences is√︁
E𝑝∼𝑃[(𝑝𝑤)2]=√𝑤⊤𝑀𝑃𝑤. Let𝑟
denote the ratio of the RMS for base vectors to that for text queries.
Figure 4 reports the median of max(𝑟, 1/𝑟)over all sampled direc-
tions, which is1 .18,2.03, and1.84on CC3M, WebVid, and LAION,
respectively. The 90th percentile of 𝑟is1.90,2.37, and2.25times
its 10th percentile on the three datasets, respectively. These results
show that matching the RMS values requires different adjustments
across directions, since uniform rescaling leaves the percentile ratio
unchanged.This motivates adjusting the scale of distance differences
along different directions during graph construction.
We further examine how many exact nearest neighbors conven-
tional graph-based indexes can recover for OOD queries. Figure 5
shows the results of HNSW, Vamana, and PiPNN at a search width
of 32 using 2,048 text queries per dataset. On WebVid,11 .4%to
13.6%of queries fail to find any of their ten exact nearest neighbors.
Reaching an exact nearest neighbor is much easier on CC3M, where
0 50 100HNSW
Vamana
PiPNN
RoarGraph
CDMG+
NGFixCC3M
0 50 100WebVid
0 50 100LAION
Queries (%)
0 1 to 9 10
0 50 100HNSW
Vamana
PiPNN
RoarGraph
CDMG+
NGFixCC3M
0 50 100WebVid
0 50 100LAION
Queries (%)
0 1 to 9 10
0 50 100HNSW
Vamana
PiPNN
RoarGraph
CDMG+
NGFixCC3M
0 50 100WebVid
0 50 100LAION
Queries (%)
0 1 to 9 10Figure 5: Number of exact nearest neighbors retrieved at a
search width of 32.
fewer than1%of queries miss all ten neighbors. Yet only24 .4%to
40.7%of queries recover all ten. These results reveal two difficulties
of OOD search on conventional graph-based indexes. Reaching an
exact nearest neighbor can be difficult, and finding the remaining
nearest neighbors can still require substantial search effort even
after one has been found. An effective OOD index must therefore
address both difficulties.
Limitations of OOD methods.RobustVamana [ 20] and Roar-
Graph [ 6] use historical OOD queries to establish connections be-
tween base vectors that appear together among the exact nearest
neighbors of OOD queries, even when these vectors are far apart in
the original space. More recently, NGFix and RFix [ 19] improve ex-
isting graphs through edge repair. NGFix adds connections among
the exact nearest neighbors of OOD queries, while RFix adds edges
from vertices where searches stop before reaching their nearest
neighbors. Although these methods introduce connections based
on OOD queries, neighbor selection still relies on distances between
base vectors. Therefore, introducing additional connections does
not fully address the difference in neighbor preferences between
base vectors and OOD queries identified in Observation 1.
Unlike these methods, CDMG [ 52] aims to improve search paths
across distributions, and its variant CDMG+ directly changes the
distances used during graph construction. Specifically, CDMG+
adds the mean of nearby OOD queries ¯𝑞𝑖to each base vector 𝑥𝑖and
uses the resulting fusion vector 𝑓𝑖=𝑥𝑖+¯𝑞𝑖for candidate acquisi-
tion and neighbor selection. Although this approach incorporates
information from OOD queries into graph construction, averaging
queries may lose information about their individual neighbor pref-
erences. Consider a set of 𝑚′historical OOD queries with mean
¯ℎand two candidate vectors whose column difference is 𝑤. The
second moment of their distance differences can be expressed as
1
𝑚′𝑚′∑︁
𝑗=1(ℎ𝑗𝑤)2=(¯ℎ𝑤)2+1
𝑚′𝑚′∑︁
𝑗=1((ℎ𝑗−¯ℎ)𝑤)2.
When different queries prefer different candidates, their distance
differences may cancel when averaged. Thus, the second term can
be large even when (¯ℎ𝑤)2is close to zero.Rather than averaging
OOD queries, we propose matching the second moments of distance
differences to calibrate the distances used during graph construction.
Observation 2. A fixed entry vertex can limit OOD search
even after graph repair.As shown in Figure 5, at a search width
4

Metric CalibrationGraph Construction and RepairQuery Entry LearningImage libraryvectors XText trainingset Qx1x2⋮q1q2⋮Estimate 𝑪𝒙, 𝑪𝒒→𝑺𝑪𝒙S = 𝑪𝒒	S= AATxxAqqA−TqxT= (qA−T)(xA)TInner Product Preservation
1Build CalibratedVectorsAll vectorsXMatrix Atransformedx'= xACalibrated Vectors X'
x1x2⋮x'2⋮
3Navigability & Reachability RepairGraph-based Indexexact truth neighborsRepaired graphx'1Build GraphApply In-Distribution Indexq1q2⋮
GG'Historical Queries2
Online OOD SearchChoose Entry VerticesAdaptive Entry Selectionfor OOD queriesLearn Routing TreeHistoricalQueriesExact TopNeighborsRoutingTreeq1q2⋮
Entry VertexFigure 6: Overview ofMatrix, consisting of metric calibration, graph construction and repair, and query entry learning.
of 32, RoarGraph, CDMG+, and NGFix recover all ten exact nearest
neighbors for only19 .9%to24.8%of WebVid queries. Increasing
the search width to 64 raises this range to29 .9%to37.5%, with a
similar trend on LAION. While existing OOD methods primarily
focus on improving graph connections, the search process also
depends on where it starts. Since the nearest neighbors of different
OOD queries may lie in different regions of the graph, a fixed entry
vertex may not provide an efficient starting point for every query.
Example 3.2 (Effect of entry selection).To examine the effect of
entry selection, we keep the NGFix graph and search procedure un-
changed at𝐿=32. For each of the 2,048 test queries per dataset, we
identify the most similar query among 25,000 sampled OOD queries
using cosine similarity and use its first exact nearest neighbor as
the entry vertex. Compared with the default entry, the proportion
of queries recovering all ten exact nearest neighbors remains nearly
unchanged, while the mean NDC during graph search decreases
by19.4%,21.0%, and22.0%on CC3M, WebVid, and LAION, respec-
tively. We exclude the distance computations required to identify
the most similar sampled query from the NDC.
These results demonstrate that the nearest neighbors of similar
OOD queries can provide effective entry vertices. However, finding
the most similar sampled query itself incurs additional overhead.
This motivates an efficient method for selecting entry vertices without
explicitly searching for the most similar sampled query.
3.2 Overview of the Proposed Method
In Figure 6, we illustrate the three stages ofMatrix.
a) Metric calibration (§4.1).Matrixlearns a matrix 𝐴from sam-
pled base vectors and OOD queries to match the second moments of
distance differences during graph construction with those inducedAlgorithm 1Build and serve aMatrixindex
1InputDataset𝑋, history𝐻, exact lists𝑇 𝐾(ℎ𝑗), sampleI
2Estimate𝐶 𝑥and𝐶𝑞and solve𝑆𝐶 𝑥𝑆=𝐶𝑞
3Set𝐴=𝑆1/2and form𝑧 𝑖=𝑥𝑖𝐴andℎ′
𝑗=ℎ𝑗𝐴−⊤
4Build𝐺 0on the calibrated vectors𝑧 𝑖
5Apply NGFix and RFix to𝐺 0usingℎ′
𝑗and𝑇𝐾(ℎ𝑗)to obtain𝐺
6Fit the entry tree𝐹on𝐺using the history and exact lists
7Search𝐺from𝐹(𝑞)using the original distances𝛿(𝑞,𝑥 𝑖)
by OOD queries. It also derives a corresponding query transforma-
tion that preserves the original distances between queries and base
vectors during graph repair.
b) Graph construction and repair (§4.2).Using the learned met-
ric,Matrixconstructs the full graph by adjusting the distances
used for candidate acquisition and neighbor selection. It then re-
pairs the graph using historical OOD queries and their exact nearest
neighbors to further improve search paths for OOD queries.
c) Query entry learning (§4.3).Matrixlearns a binary tree that
groups historical OOD queries according to the regions of the graph
containing their nearest neighbors. Each leaf selects entry vertices
based on the accuracy and cost of graph searches. For a new query,
the tree quickly selects suitable entry vertices to initialize a single
beam search using the original distance𝛿(𝑞,𝑥 𝑖).
4MatrixFOR OOD VECTOR SEARCH
This section introduces the proposedMatrix. Algorithm 1 outlines
the overall procedure. We next describe metric calibration, graph
construction and repair, and entry selection in detail.
5

4.1 Metric Calibration
Distance differences.As discussed in Observation 1, base vec-
tors and OOD queries can rank candidate neighbors differently.
They also differ in how strongly they distinguish candidates along
different directions. To account for this variation during graph con-
struction, we learn a matrix that adjusts the magnitudes of distance
differences across directions.
Definition 4.1 (Distance difference).Given a vector 𝑝and two
candidate vectors 𝑢and𝑣, let𝑤=(𝑢−𝑣)⊤. Under the inner product
distance𝛿defined in §2.1, the distance difference is
Δ(𝑝,𝑢,𝑣)=𝛿(𝑝,𝑣)−𝛿(𝑝,𝑢)=𝑝𝑤.(2)
A positive difference indicates that𝑢is closer to𝑝than𝑣.
We use the mean squared distance difference to measure how
strongly a set of vectors distinguishes two candidates along 𝑤.
Squaring the distance differences before averaging prevents the
differences from queries that prefer opposite candidates from can-
celing each other. For vectors drawn from a distribution 𝑃with
mean𝜇and covariance Σ, the second moment matrix is 𝑀𝑃=
E𝑝∼𝑃[𝑝⊤𝑝]=Σ+𝜇⊤𝜇. The mean squared distance difference is
therefore𝑤⊤𝑀𝑃𝑤, which accounts for the contributions of both
the mean and covariance of the vectors.
Estimating second moments.Let Ibe a uniformly sampled set
of𝑛𝑠base vector identifiers. Using the corresponding base vectors
and𝑚sampled OOD queries, we estimate their second moment
matrices as
b𝐶𝑥=1
𝑛𝑠∑︁
𝑖∈I𝑥⊤
𝑖𝑥𝑖,b𝐶𝑞=1
𝑚𝑚∑︁
𝑗=1ℎ⊤
𝑗ℎ𝑗.(3)
To ensure positive definiteness, for each moment estimate 𝑀, we
addmax{ 0,𝜖−𝜆 min(𝑀)}𝐼𝑑, where𝜆min(𝑀) is the smallest eigen-
value of𝑀and𝜖=10−10tr(𝑀)/𝑑 . This ensures that all eigenvalues
are at least𝜖>0when the sample contains a nonzero vector. We
denote these matrices by𝐶 𝑥and𝐶𝑞.
Learning the metric.Let 𝐴∈R𝑑×𝑑be a matrix that transforms
each base vector 𝑥into𝑥𝐴, and let𝑆=𝐴𝐴⊤. The distance difference
between two transformed candidates 𝑢𝐴and𝑣𝐴with respect to 𝑥𝐴
becomes
Δ(𝑥𝐴,𝑢𝐴,𝑣𝐴)=𝑥𝐴𝐴⊤(𝑢−𝑣)⊤=𝑥𝑆𝑤.
Using the estimated second moment matrices, the mean squared
distance differences for transformed base vectors and original OOD
queries are 𝑤⊤𝑆𝐶𝑥𝑆𝑤and𝑤⊤𝐶𝑞𝑤, respectively. Our goal is to
match these two quantities for every direction 𝑤, which requires
𝑤⊤(𝑆𝐶𝑥𝑆−𝐶𝑞)𝑤= 0for all𝑤. Since𝑆𝐶𝑥𝑆−𝐶𝑞is symmetric, this
condition holds if and only if
𝑆𝐶𝑥𝑆=𝐶𝑞.(4)
The following lemma establishes the existence and uniqueness of a
symmetric positive definite solution through the matrix geometric
mean [4, 53].
Lemma 4.2 (Existence and uniqeness of the learned met-
ric).For symmetric positive definite matrices 𝐶𝑥and𝐶𝑞, Equation (4)
has a unique symmetric positive definite solution
𝑆=𝐶−1/2
𝑥 𝐶1/2
𝑥𝐶𝑞𝐶1/2
𝑥1/2𝐶−1/2
𝑥.(5)Proof. Let𝐷=𝐶1/2
𝑥𝑆𝐶1/2
𝑥. Multiplying both sides of Equa-
tion (4) on the left and right by𝐶1/2
𝑥gives
𝐷2=𝐶1/2
𝑥𝐶𝑞𝐶1/2
𝑥.
Since𝐶𝑥and𝐶𝑞are symmetric positive definite, the matrix on the
right is also symmetric positive definite and has a unique sym-
metric positive definite square root. Substituting this root into
𝑆=𝐶−1/2
𝑥𝐷𝐶−1/2
𝑥 gives Equation (5). The matrix 𝑆is symmetric
positive definite and satisfies Equation (4). The uniqueness of 𝐷
ensures the uniqueness of𝑆.□
We choose the symmetric positive definite square root 𝐴=𝑆1/2.
The inner product between two transformed base vectors becomes
(𝑥𝑖𝐴)(𝑥ℓ𝐴)⊤=𝑥𝑖𝑆𝑥⊤
ℓ. By adjusting the relative contributions of
different directions to distance differences, the learned matrix can
change the ordering of candidate neighbors during graph construc-
tion. Graph construction still uses ordinary inner product compu-
tations on the transformed vectors. If 𝐶𝑥=𝐶𝑞, Lemma 4.2 gives
𝑆=𝐼𝑑and hence𝐴=𝐼𝑑, leaving the original construction distances
unchanged.
Preserving query distances.After constructing the graph using
transformed base vectors,Matrixrepairs its connections using
sampled OOD queries and their exact nearest neighbors. To ensure
that these nearest neighbors remain valid in the transformed space,
we introduce a corresponding transformation for OOD queries.
Lemma 4.3 (Preservation of inner products).For any invert-
ible matrix𝐴, base vector 𝑥, and query vector 𝑞, the transformations
𝑥′=𝑥𝐴and𝑞′=𝑞𝐴−⊤satisfy
𝑞′(𝑥′)⊤=𝑞𝑥⊤.(6)
Proof. By direct substitution, (𝑞𝐴−⊤)(𝑥𝐴)⊤=𝑞𝐴−⊤𝐴⊤𝑥⊤=
𝑞𝑥⊤.□
Lemma 4.3 ensures that the transformations preserve the orig-
inal query distances and the ordering of base vectors, including
ties. Therefore, the original exact nearest neighbor lists can be di-
rectly used for graph repair in the transformed space. Moreover,
substituting𝑆=𝐴𝐴⊤into Equation (4) gives
𝐴−1𝐶𝑞𝐴−⊤=𝐴⊤𝐶𝑥𝐴.(7)
The left and right sides are the corresponding second moment
matrices after transforming the OOD queries and base vectors,
respectively. Thus, the paired transformations match their second
moment matrices while preserving the original inner products
between queries and base vectors.
Example 4.4 (Changing an insertion preference).We revisit Ex-
ample 3.1 to illustrate how the learned metric changes neighbor
selection. As shown in Figure 7, the candidates are 𝑢=( 1,0)and
𝑣=( 0,2), the OOD query is 𝑞=( 3,1), and the vector being inserted
is𝑥=( 0.6,0.6). In panel (a), the query prefers 𝑢because𝑞𝑢⊤=3
and𝑞𝑣⊤=2, whereas the original construction in panel (b) prefers
𝑣because𝑥𝑢⊤=0.6and𝑥𝑣⊤=1.2.
We use{𝑢,𝑣} as the sampled base vectors and (3,0)and(0,2)as
the sampled OOD queries. Their second moment matrices are 𝐶𝑥=
diag( 1/2,2)and𝐶𝑞=diag( 9/2,2). Equation (4)gives𝑆=diag( 3,1)
and𝐴=diag(√
3,1). In panel (c), the calibrated inner products
become𝑥𝑆𝑢⊤=1.8and𝑥𝑆𝑣⊤=1.2, so construction now selects
6

vuqOOD query qprefers u
vxuxprefers v
vxuxprefers uqyTxyTxSyT(a) Text Query Preference(b) Image Similarity Preference(c) Matrix Adjusted Preferenceinserting new vector xqqFigure 7: Inner product comparisons before and after cali-
bration, with background lines showing contours. 𝑦denotes
either candidate𝑢or𝑣.
𝑢, allowing the search to reach 𝑡in Example 3.1. During graph
repair, the transformed query 𝑞𝐴−⊤=(√
3,1)has inner products
of3and2with 𝑢𝐴and𝑣𝐴, respectively. Thus, the learned metric
changes neighbor selection during construction while preserving
the original query distances during graph repair.
Numerical solution and complexity.We compute the second
moment matrices in double precision and obtain their Cholesky fac-
torizations𝐶𝑥=𝐿𝑥𝐿⊤
𝑥and𝐶𝑞=𝐿𝑞𝐿⊤
𝑞. From Equation (4), we have
(𝐿⊤
𝑥𝑆𝐿𝑥)2=𝐿⊤
𝑥𝐶𝑞𝐿𝑥. We compute the singular value decomposition
𝐿⊤
𝑞𝐿𝑥=𝑈Σ𝑉⊤. Since𝐿⊤
𝑥𝐶𝑞𝐿𝑥=𝑉Σ2𝑉⊤, we obtain𝐿⊤
𝑥𝑆𝐿𝑥=𝑉Σ𝑉⊤
and solve for 𝑆using triangular systems. We then obtain 𝐴and𝐴−⊤
from the eigendecomposition of 𝑆by taking the square roots and
reciprocal square roots of its eigenvalues. None of the four datasets
in §5 requires an additional diagonal correction, and the maximum
relative residual∥𝑆𝐶 𝑥𝑆−𝐶𝑞∥𝐹/∥𝐶𝑞∥𝐹is3.05×10−11.
Estimating the second moment matrices takes 𝑂((𝑛𝑠+𝑚)𝑑2)
time, while solving for the transformation matrices takes 𝑂(𝑑3)
time. Both steps require 𝑂(𝑑2)additional space. Applying the trans-
formations once to all base vectors and sampled OOD queries takes
𝑂((𝑛+𝑚)𝑑2)time. We transform vectors in batches and retain only
the original base vectors for retrieval.
4.2 Graph Construction and Repair
Graph construction.During graph construction,Matrixrepre-
sents each base vector 𝑥𝑖as𝑧𝑖=𝑥𝑖𝐴without changing its identifier.
During insertion, for example, 𝑧𝑖serves as the query for candidate
acquisition, followed by neighbor selection and reverse edge up-
dates. The learned metric therefore guides both which candidates
are discovered and which edges are retained.Matrixcan construct
the graph𝐺0using existing state-of-the-art graph construction
methods [12, 26, 35, 40].
For cosine similarity search, we normalize the original vectors
before fitting and applying the transformations, but not afterward,
to preserve the distance differences established in (4).
Graph repair.Matrixextends metric calibration to graph repair
through NGFix and RFix [ 19]. For each sampled OOD query ℎ𝑗, we
useℎ′
𝑗=ℎ𝑗𝐴−⊤and its original exact nearest neighbor list 𝑇𝐾(ℎ𝑗).
Lemma 4.3 ensures that 𝛿(ℎ′
𝑗,𝑧𝑖)=𝛿(ℎ𝑗,𝑥𝑖), allowing repair to
preserve query distances while selecting connections using the
learned metric.
NGFix improves connections among the exact nearest neighbors
of OOD queries. It identifies vertex pairs that lack a directed pathwithin a specified prefix of the exact nearest neighbor list.Matrix
processes these pairs in increasing order of their calibrated dis-
tances, adding edges where the required paths are still missing and
updating reachability accordingly.
RFix helps searches reach the nearest neighbors of OOD queries.
If a search with a small width fails to reach an exact nearest neigh-
bor within a specified rank, RFix performs a wider search from the
vertex where the first search stops.Matrixprunes the closer can-
didates discovered by the wider search using calibrated distances
and adds the selected outgoing edges to that vertex.
Through metric calibration,Matrixguides both the construction
and repair of graph connections using the distance differences
of OOD queries. The constructed graph 𝐺is then used with the
original base vectors for entry tree learning and retrieval.
Construction cost.Let 𝐷conand𝐷repdenote the numbers of dis-
tance computations during graph construction and repair, respec-
tively. These distance computations take 𝑂(𝑑(𝐷 con+𝐷 rep))time.
Obtaining the exact nearest neighbor lists for sampled OOD queries
by exhaustive search takes 𝑂(𝑛𝑚𝑑) time for distance computations.
4.3 Query Entry Learning
Adaptive entry selection has been applied to graph search [ 27,34]
for better efficiency. As shown in Observation 2, the nearest neigh-
bors of similar OOD queries can provide effective entry vertices
and reduce graph search cost. However, finding the most similar
sampled query also incurs additional distance computations. To
address this issue,Matrixlearns a binary tree that groups sam-
pled OOD queries according to their nearest neighbors, allowing a
new query to quickly locate a suitable region of the graph without
searching the sampled queries.
Definition 4.5 (Query entry tree).A query entry tree is a binary
tree learned from sampled OOD queries ℎ𝑗and their exact nearest
neighbor lists 𝑇𝑘𝑒(ℎ𝑗), where𝑘𝑒≤𝐾. Each internal node stores a
projection vector 𝑏∈R𝑑×1and a threshold 𝜃. A query𝑞descends
to the left child if 𝑞𝑏≤𝜃 and to the right child otherwise. Each
leaf stores a nonempty set of up to two entry vertex identifiers. We
denote this set for the leaf reached by𝑞as𝐹(𝑞).
Representing nearest neighbors.To guide a query toward its
nearest neighbors, we first represent the locations of these neigh-
bors in the space used for graph construction. For each sampled
OOD query ℎ𝑗, we compute the sum of its first 𝑘𝑒exact near-
est neighbors as 𝑐𝑗=Í
𝑖∈𝑇𝑘𝑒(ℎ𝑗)𝑧𝑖and normalize it to obtain
𝑟𝑗=𝑐𝑗/∥𝑐𝑗∥2if𝑐𝑗≠0. We set𝑟𝑗=0if𝑐𝑗=0and use𝑘𝑒=10. We
use the direction 𝑟𝑗to learn tree splits and retain the exact nearest
neighbor lists for selecting entry vertices.
Learning tree splits.Instead of partitioning queries solely based
on their similarity, we aim to group queries whose nearest neighbors
lie in similar directions. Let Σ𝐻be the covariance matrix of the
sampled OOD queries with positive trace. To reduce the influence
of directions with large query variance, we compute 𝑃=(Σ𝐻+
𝜂𝐼𝑑)−1/2, where𝜂=tr(Σ𝐻)/𝑑, and transform each query into 𝜓𝑗=
ℎ𝑗𝑃. For a tree node containing a set of query identifiers 𝐽, let¯𝜓𝐽and
¯𝑟𝐽denote the means of their transformed query vectors and nearest
neighbor directions, respectively. We compute the cross-covariance
7

matrix
𝑀𝐽=1
|𝐽|∑︁
𝑗∈𝐽(𝜓𝑗−¯𝜓𝐽)⊤(𝑟𝑗−¯𝑟𝐽).(8)
For a unit projection direction 𝑎, the covariance between the pro-
jected queries 𝜓𝑗𝑎and their nearest neighbor directions is 𝑎⊤𝑀𝐽.
To find a projection that best reflects the differences in nearest
neighbor directions, we maximize the sum of squared covariances,
max
∥𝑎∥2=1∥𝑎⊤𝑀𝐽∥2
2=max
∥𝑎∥2=1𝑎⊤𝑀𝐽𝑀⊤
𝐽𝑎.
The solution is a leading left singular vector of 𝑀𝐽. We approximate
it using eight power iterations on 𝑀⊤
𝐽𝑀𝐽, followed by multiplication
by𝑀𝐽and normalization. Since 𝜓𝑗𝑎=ℎ𝑗𝑃𝑎, we store a projection
vector𝑏proportional to 𝑃𝑎, allowing new queries to be projected
directly without computing the transformed query vectors.
We partition the queries at the median of their projections and
assign equal projections to the same child. To limit partitioning
and retain enough queries to propose and evaluate entries, a node
becomes a leaf if no split direction is found or either child would
contain fewer than𝑚 minqueries.
Candidate entry selection.We divide the sampled OOD queries
in each leaf into two groups for candidate selection and evaluation,
respectively. Candidate entries are drawn from the union of the
exact nearest neighbor lists of the first group. Starting with the
default entry vertex, we iteratively select vertices that reduce the
distances from these queries to their closest candidate entries. Let
𝐽propdenote the first group, bℎ𝑗the normalized query vector, and 𝐸ℓ
the current set of candidate entries. The distance from a query to
its closest candidate entry is 𝑑𝑗(𝐸ℓ)=min𝑣𝑎∈𝐸ℓ𝛿(bℎ𝑗,𝑥𝑎). The gain
of adding vertex𝑣 𝑖is
𝑔(𝑣𝑖)=∑︁
𝑗∈𝐽propmax{0,𝑑𝑗(𝐸ℓ)−𝛿(bℎ𝑗,𝑥𝑖)}.
We select the vertex with the largest positive gain and repeat until
eight additional vertices have been selected or no positive gain
remains. This allows us to consider entry vertices for queries that
are far from the previously selected candidates.
Choosing entry vertices.An entry vertex close to a query does
not necessarily provide efficient paths to its nearest neighbors.
We therefore evaluate candidate entries through graph searches
using the remaining queries in each leaf at two search widths, 𝐿low
and𝐿high, so that entry selection accounts for search performance
at different search costs. For a set of entry vertices E, let𝐶(E)
denote the total number of exact top- 𝑘𝑒nearest neighbors recovered
across these searches and 𝐷(E) denote the total NDC, including the
distances to the entry vertices. To account for both search accuracy
and cost, we define
𝑈(E)=𝐶(E)−𝜌𝐷(E).(9)
To estimate 𝜌, we compare searches at 𝐿lowand𝐿highfrom the
default entry using a subset of the sampled OOD queries. Let Δ𝐶
andΔ𝐷denote the increases in the number of recovered nearest
neighbors and NDC, respectively. We set 𝜌=Δ𝐶/Δ𝐷 when both
increases are positive and 𝜌= 0otherwise. The value of 𝜌thus
reflects how many additional exact nearest neighbors are recovered
per additional distance computation.
Each leaf first selects the single entry with the highest utility
and then evaluates its combination with each remaining candidate.
v1
v2
v4
v3
v6
v7
v12
v11
v10
v8
v13
v14
v15
qood
v1
v4
v7
v12
v11
v10
v13
v15
qoodlocal optimum
longersearch path
Entry tree selects v1, v14
short search paths(a) Fixed entry(b) Entry tree guided search
v14
v8
v2
v9
v5
v6
v9
v5
v3
missednearest neighbor
search starterEntry VertexNeighbors of qood
Figure 8: Graph search with fixed and learned entry vertices.
We favor fewer distance computations when utilities are equal and
retain a second entry only if it improves the utility over the best
single entry. Both entries share the same candidate queue, so an
additional entry may be discarded before expansion.
Query processing.Given a new query 𝑞, we traverse the entry
tree using the projection vectors and thresholds until reaching a
leaf. The selected entry vertices initialize a single beam search using
the original distance 𝛿(𝑞,𝑥𝑖). All entries share the same candidate
queue and visited set, so each vertex is evaluated at most once.
Figure 8 illustrates the effect of entry selection on graph search.
Starting from the default entry 𝑣1, the search traverses several
intermediate vertices to reach 𝑣9and misses 𝑣8. In contrast, the
entry tree identifies 𝑣14near the region containing these nearest
neighbors, allowing the search to access both 𝑣8and𝑣9directly. By
learning where to start the search,Matrixreduces unnecessary
exploration before reaching the nearest neighbors.
Complexity analysis.Computing the nearest neighbor direc-
tions takes𝑂(𝑚𝑘𝑒𝑑)time, while computing and applying 𝑃takes
𝑂(𝑚𝑑2+𝑑3)time. At each tree depth, computing the cross co-
variance matrices takes 𝑂(𝑚𝑑2)time because the query sets of
different nodes are disjoint. The remaining training cost comes
from candidate entry selection and graph searches in each leaf.
For a tree with 𝑝nodes, the entry tree requires 𝑂(𝑝𝑑) space, and
the entire index with base vectors requires 𝑂(𝑛𝑑+|𝐸|+𝑑2+𝑝𝑑)
space. For a query that performs ℓtree projections and 𝐷graph
distance computations, these operations take𝑂(𝑑(ℓ+𝐷))time.
4.4 Incremental Insertion
When new base vectors arrive,Matrixupdates the learned matrix
without recomputing the second moments of previously sampled
base vectors. LetBdenote the batch of new base vectors and B𝑠⊆
Bthe vectors used for moment estimation. Given the previous
empirical second moment b𝐶𝑥and sample size 𝑛𝑠, we compute b𝐶+
𝑥=
(𝑛𝑠b𝐶𝑥+Í
𝑥∈B𝑠𝑥⊤𝑥)/(𝑛𝑠+|B𝑠|), which is identical to the second
moment computed from the combined sample. If the sampled OOD
queries remain unchanged, we reuse 𝐶𝑞and solve (4)with the
updated base vector moment to obtain the new𝐴.
Rather than reconstructing the entire graph,Matrixinserts all
vectors inBinto the existing graph and updates the affected reverse
edges using the updated metric. For each sampled OOD query, we
obtain its updated exact nearest neighbors by merging the previous
top-𝐾list with the top- 𝐾neighbors inBand retaining the closest
𝐾neighbors.
8

05k10kQPSCC3M 1M
08001.6kWebVid 2.5M
08001.6kLAION 10M
02.5k5kWIT 1M
.85 .90 .95 1.0002k4kNDC
.85 .90 .95 1.00010k20k
.85 .90 .95 1.00010k20k
.85 .90 .95 1.0008k16k
Recall@10MATRIX NGFix RoarGraph CDMG+
05k10kQPSCC3M 1M
08001.6kWebVid 2.5M
08001.6kLAION 10M
02.5k5kWIT 1M
.85 .90 .95 1.0002k4kNDC
.85 .90 .95 1.00010k20k
.85 .90 .95 1.00010k20k
.85 .90 .95 1.0008k16k
Recall@10MATRIX NGFix RoarGraph CDMG+
05k10kQPSCC3M 1M
08001.6kWebVid 2.5M
08001.6kLAION 10M
02.5k5kWIT 1M
.85 .90 .95 1.0002k4kNDC
.85 .90 .95 1.00010k20k
.85 .90 .95 1.00010k20k
.85 .90 .95 1.0008k16k
Recall@10MATRIX NGFix RoarGraph CDMG+
05k10kQPSCC3M 1M
08001.6kWebVid 2.5M
08001.6kLAION 10M
02.5k5kWIT 1M
.85 .90 .95 1.0002k4kNDC
.85 .90 .95 1.00010k20k
.85 .90 .95 1.00010k20k
.85 .90 .95 1.0008k16k
Recall@10MATRIX NGFix RoarGraph CDMG+
01.5k3kQPSCC3M 1M
0400800WebVid 2.5M
05001kLAION 10M
06001.2kWIT 1M
.85 .90 .95 1.0003k6kNDC
.85 .90 .95 1.00015k30k
.85 .90 .95 1.00010k20k
.85 .90 .95 1.0008k16k
Recall@100MATRIX NGFix RoarGraph CDMG+
01.5k3kQPSCC3M 1M
0400800WebVid 2.5M
05001kLAION 10M
06001.2kWIT 1M
.85 .90 .95 1.0003k6kNDC
.85 .90 .95 1.00015k30k
.85 .90 .95 1.00010k20k
.85 .90 .95 1.0008k16k
Recall@100MATRIX NGFix RoarGraph CDMG+
01.5k3kQPSCC3M 1M
0400800WebVid 2.5M
05001kLAION 10M
06001.2kWIT 1M
.85 .90 .95 1.0003k6kNDC
.85 .90 .95 1.00015k30k
.85 .90 .95 1.00010k20k
.85 .90 .95 1.0008k16k
Recall@100MATRIX NGFix RoarGraph CDMG+Figure 9: QPS and NDC at Recall@10 and Recall@100.
After insertion, NGFix and RFix can be reapplied using the sam-
pled OOD queries, and the entry tree can be retrained on the ex-
panded graph. To further reduce update costs, graph repair could
prioritize queries whose nearest neighbors or previously explored
connections have changed, while the entry tree could retain its
splits and reselect entries in affected leaves.
5 EXPERIMENTS
In this section, we present the evaluation ofMatrixagainst state-
of-the-art OOD methods.
5.1 Experimental Setup
Datasets.We use four public datasets for OOD search, all with text
queries. CC3M [ 37] contains 1M image vectors of 256 dimensions
encoded by UForm. WebVid [ 3] and LAION [ 36] contain 2.505M
video vectors and 10.004M image vectors, respectively, encoded by
CLIP ViT-B/32 [ 6,33]. WIT [ 39] contains 1M image vectors and
uses CLIP ViT-B/32 with a multilingual text encoder [ 43]. The latter
three datasets have 512 dimensions.
Query sets.All methods that use historical OOD queries for index
construction receive thesame 25,000 queries per dataset, unless
otherwise specified. We obtain their exact nearest neighbors by
exhaustive inner product search [ 10]. The independent test sets
contain 2,048 queries each for CC3M, WebVid, and LAION, and
1,000 queries for WIT.
Algorithms and parameters.We compareMatrixwith three
state-of-the-art graph-based methods for OOD search.•NGFix[ 19] uses a base degree of 16, construction width of 500,
and repair capacity of 48. We set (𝑁𝑞,𝐾ℎ)∈{( 100,100),(10,10)}
and use search widths of 10 and 1,500 for RFix.
•RoarGraph[ 6] uses 100 exact nearest neighbors per sampled
OOD query, projection degree 𝑀= 35, and construction width
𝐿=500.
•CDMG+[ 52] adds the mean of the 𝑆= 15nearest sampled
OOD queries to each base vector and uses the same projection
parameters as RoarGraph.
•Matrixuses the same graph construction and repair parameters
as NGFix. For the entry tree, we set 𝑘𝑒=10,𝑚min=64,𝐿low=24,
and𝐿high=128. We use eight power iterations per split and at
most eight additional candidate entries per leaf, and estimate 𝜌
at both widths using 2,048 sampled OOD queries.
To evaluate the applicability ofMatrix, we also consider four
mainstream graph-based methods. HNSW [ 26] uses𝑀= 16and
construction width 𝑒𝑓𝑐=500. PiPNN [ 35] uses a partition threshold
of 1,024, fanout(10,3), and pruning degree 64. Vamana [ 40] uses
maximum degree 100, construction width 200, and 𝛼=1.0over two
passes. NSG [ 12] starts from a 64-NN graph and uses maximum
degree 32, construction width 64, and candidate limit 132. We do
not use quantization [ 13,54], as it is an orthogonal optimization
applicable to all evaluated indexes.
Evaluation metrics.We evaluate search accuracy using Recall@ 𝑘
and search efficiency using QPS and NDC, as defined in §2.1. For
each method, we repeat measurements three times at each search
width and report the Pareto frontier of each metric.
9

Table 1: Search efficiency and mean outdegree under different construction metrics and entry selection methods. QPS and NDC
pairs correspond to 0.95 and 0.99 Recall@10. NDC is in thousands, and·indicates an unreached recall target.
CC3M WebVid LAION WIT
Metric Entry QPS NDC Degree QPS NDC Degree QPS NDC Degree QPS NDC Degree
Original Fixed 3711/1374 1.27/3.17 20.8 435/92 6.15/27.24 19.5 254/40 9.31/57.78 19.8 1935/481 1.90/6.54 10.2
Diagonal Fixed 4062/1621 1.18/2.73 21.5 607/156 5.07/18.57 20.3 454/95 5.65/24.93 21.9 2132/863 1.71/3.89 19.9
Centered Fixed 3321/1188 1.40/3.61 18.4 411/7 7.05/295.37 9.8 93/·22.93/·13.7 1030/·3.14/·5.2
Full Fixed 4531/1838 1.07/2.44 21.7 717/192 4.34/15.73 21.4 592/133 4.41/18.44 22.6 2290/933 1.64/3.64 19.4
Original Entry Tree 3873/1389 1.16/3.04 20.8 483/103 5.88/26.12 19.5 266/42 9.24/57.27 19.8 1979/499 1.80/6.46 10.2
Full Clustering 4824/1815 0.98/2.48 21.7 733/195 4.33/15.64 21.4 611/139 4.23/18.94 22.6 2318/934 1.58/3.61 19.4
Full Entry Tree 4959/1858 0.96/2.38 21.7 748/198 4.29/15.33 21.4 629/141 4.20/17.53 22.6 2330/939 1.54/3.52 19.4
Experimental environment.All experiments are conducted on
a server running Ubuntu 22.04.5 LTS with two AMD EPYC 9654
processors, each with 96 cores, and 1 TiB of memory.Matrixuses
Eigen [ 16] and OpenBLAS [ 29] for matrix operations and OpenMP
for parallel index construction. All indexes are constructed using
128 threads, and search is evaluated using a single thread.
5.2 Experimental Results
Exp 1. Overall search performance.We evaluate the search
efficiency and accuracy ofMatrixagainst existing graph-based
methods designed for OOD search. Figure 9 presents the results for
Recall@10 and Recall@100. A higher QPS and a lower NDC at the
same recall indicate better search efficiency.
Matrixoutperforms all baselines across the four datasets for
both retrieval depths, achieving up to2 .02×and1.46×the through-
put of the fastest baseline for Recall@10=0 .95and Recall@100=0 .95,
respectively. On some datasets,Matrixachieves larger speedups at
higher recall. Notably, on LAION,Matrixachieves up to1 .70×the
throughput of the fastest baseline with43%fewer distance compu-
tations. At high Recall@100 on WIT,Matrixachieves up to2 .97×
the throughput of NGFix while reducing NDC by62%.
The differences in search performance can be understood from
how these methods use OOD queries during index construction.
RoarGraph and NGFix introduce connections based on sampled
OOD queries but still rely largely on distances between base vec-
tors for neighbor selection. CDMG+ changes construction distances
through local query averages, which may lose information about
individual distance differences. In contrast,Matrixmatches the
second moments of distance differences to guide graph construc-
tion and repair, and further reduces search cost through query
entry learning.Overall,Matrixachieves superior search ef-
ficiency over existing OOD graph-based methods across all
four datasets.
Exp 2. Effect of metric calibration.We evaluate four construc-
tion metrics under the same graph construction and repair settings,
using the default entry vertex of each graph. Original uses the
original inner product distances. Diagonal restricts 𝑆to a diago-
nal matrix with 𝑆𝑖𝑖=√︁
𝐶𝑞,𝑖𝑖/𝐶𝑥,𝑖𝑖. Centered replaces the second
moments in (4)with centered covariances, while Full solves the
original equation.
As shown in Table 1, Diagonal improves QPS over Original across
all four datasets, while Full further increases QPS over Diagonal by
CC3M WebVid LAION WIT0153045Reachability@10 (%)Before repair
CC3M WebVid LAION WITAfter repairOriginal Diagonal Centered FullFigure 10: Reachability@10 before and after graph repair.
up to30.4%and40.0%at 0.95 and 0.99 Recall@10, respectively.The
mean outdegrees of Full and Diagonal differ by at most 1.1
across the four datasets, showing that the improvement is
not simply due to retaining more edges.In contrast, Centered
achieves lower QPS than Original at matched recall and fails to
reach 0.99 Recall@10 on LAION and WIT. These results demon-
strate the value of matching full second moments to guide graph
construction using distance differences induced by OOD queries
across directions rather than base vector distances alone.
We further examine graph connectivity using Reachability@10,
defined as the fraction of ordered pairs of distinct exact top-10
nearest neighbors connected by directed paths within their induced
subgraph, averaged over test queries. As shown in Figure 10, Full
improves reachability over Original on LAION by 5.6 and 5.5 per-
centage points before and after repair, respectively, while reducing
NDC by52.6%at 0.95 Recall@10. The improvement before repair
demonstrates the benefit of metric calibration during graph con-
struction. On WebVid, Centered achieves higher reachability after
repair but requires14 .6%more distance computations than Original
at the same recall, highlighting the importance of paths leading to
the exact nearest neighbors as well as paths among them.
Exp 3. Effect of entry selection.We evaluate query entry learn-
ing by comparing three entry selection methods on the graph con-
structed and repaired using Full. Fixed uses the default entry vertex.
Clustering splits queries along their principal directions, while En-
try Tree learns splits using their exact nearest neighbors. Both
trees use the same query preprocessing, median splits, stopping
condition, and procedure for selecting entries within each leaf.
Figure 11 shows the fraction of exact nearest neighbors discov-
ered and the fraction of queries finding at least one exact nearest
10

050100Recall@10 (%)WebVid 2.5M
050100LAION 10M
0 16 32 48 64050100First neighbor (%)
0 16 32 48 64050100
Expanded verticesFixed Clustering Entry Tree
050100Recall@10 (%)WebVid 2.5M
050100LAION 10M
0 16 32 48 64050100First neighbor (%)
0 16 32 48 64050100
Expanded verticesFixed Clustering Entry Tree
050100Recall@10 (%)WebVid 2.5M
050100LAION 10M
0 16 32 48 64050100First neighbor (%)
0 16 32 48 64050100
Expanded verticesFixed Clustering Entry TreeFigure 11: Exact nearest neighbor discovery over the first 64
expansions (𝐿=128).
CC3MWebVid LAION WIT0.51251020MinutesConstruction Time
CC3MWebVid LAION WIT0.10.20.512GiBIndex SizeMATRIX NGFix RoarGraph CDMG+
CC3MWebVid LAION WIT0.51251020MinutesConstruction Time
CC3MWebVid LAION WIT0.10.20.512GiBIndex SizeMATRIX NGFix RoarGraph CDMG+
Figure 12: Construction time and index size.
neighbor as searches proceed at 𝐿=128. Exact nearest neighbors
used as entries are counted at zero expansions. After 16 expansions,
Entry Tree increases the proportion of queries finding at least one
exact nearest neighbor by 6.6 and 9.1 percentage points over Fixed
and by 3.4 and 3.7 percentage points over Clustering on WebVid
and LAION, respectively. As searches proceed, the discovery curves
converge, showing that entry learning primarily improves the early
stage of graph search.
As shown in Table 1, Entry Tree achieves the highest QPS and
lowest NDC among the three entry selection methods across all four
datasets at both recall targets. It also improves QPS on the Original
graph across all four datasets at both0 .95and0.99Recall@10.
The discovery curves converge as searches proceed, explaining the
smaller gains at high recall, where recovering the remaining nearest
neighbors requires further exploration. These results demonstrate
that learning tree splits from nearest neighbor information helps
searches reach suitable regions earlier than partitioning queries
solely based on their vectors.
We further examine parameter sensitivity on WebVid by varying
one parameter at a time. We test 𝑚minof 32 and 128, evaluation
widths of(16,64)and(32,256)with fixed𝜌, and sample sizes of
1,024 and 4,096 for estimating 𝜌. QPS varies by less than3%and0 .4%
at 0.95 and 0.99 Recall@10, respectively. Moreover, all three sample
sizes for estimating 𝜌produce identical entry trees, demonstrating
the robustness of query entry learning to parameter variations.
04k8kQPSCC3M 1M
06001.2kWebVid 2.5M
06001.2kLAION 10M
.85.90.951.0005k10kQPS
.85.90.951.0008001.6k
.85.90.951.0008001.6k
Recall@10HNSW MATRIX-HNSW Vamana MATRIX-Vamana
PiPNN MATRIX-PiPNN NSG MATRIX-NSG
04k8kQPSCC3M 1M
06001.2kWebVid 2.5M
06001.2kLAION 10M
.85.90.951.0005k10kQPS
.85.90.951.0008001.6k
.85.90.951.0008001.6k
Recall@10HNSW MATRIX-HNSW Vamana MATRIX-Vamana
PiPNN MATRIX-PiPNN NSG MATRIX-NSG
04k8kQPSCC3M 1M
06001.2kWebVid 2.5M
06001.2kLAION 10M
.85.90.951.0005k10kQPS
.85.90.951.0008001.6k
.85.90.951.0008001.6k
Recall@10HNSW MATRIX-HNSW Vamana MATRIX-Vamana
PiPNN MATRIX-PiPNN NSG MATRIX-NSGFigure 13: Search performance of four graph-based methods
with and without Matrix on OOD datasets.
25K 50K 100K06001.2k1.8kQPSCC3M 1M
25K 50K 250K0100200300WebVid 2.5M
25K 50K 1M080160240LAION 10M
Number of Sampled OOD QueriesMATRIX NGFix RoarGraph CDMG+
Figure 14: QPS at 0.99 Recall@10 by query set size.
Exp 4. Construction cost and index size.We evaluate the in-
dex construction time and space cost (excluding base vectors) of
Matrixto examine whether its search performance gains come
at a reasonable index cost. As shown in Figure 12, despite the ad-
ditional steps of metric calibration and entry tree learning, the
construction time ofMatrixremains comparable to that of the
baselines. With efficient matrix operations supported by Eigen and
OpenBLAS, matrix fitting accounts for less than8%of the total
construction time across all four datasets. Together with entry tree
learning, it accounts for only7 .7%on the largest dataset LAION.
AlthoughMatrixstores the learned matrix 𝐴and the query entry
tree in addition to the graph, these components occupy only a small
fraction of the overall index space, resulting in an index size com-
parable to those of existing methods.Together with the search
performance results, these results demonstrate thatMatrix
achieves superior search efficiency at a modest index cost.
Exp 5. Applicability.We evaluate the applicability ofMatrix
to HNSW [ 26], Vamana [ 40], NSG [ 12], and PiPNN [ 35] on CC3M,
WebVid, and LAION. For each method, we compare OOD search
performance with and withoutMatrixusing the same graph con-
struction parameters. Figure 13 shows improvements across the
four methods, with the speedup reaching6 .15×for NSG on WebVid.
These results demonstrate thatMatrixcan improve OOD search
across different graph construction methods.
Exp 6. Impact of historical OOD queries.We evaluate how the
number of historical OOD queries affects the search performance
ofMatrixand the three OOD baselines. For each dataset, we pro-
gressively increase the number of historical queries from 25,000 to
11

.85.90.951.0004k8kQPSCC3M 1M
.85.90.951.0008001.6kWebVid 2.5M
.85.90.951.0008001.6kLAION 10M
Recall@1070% 80% 90%Figure 15: Search performance after batch insertion.
70% 80% 90% 70% 80% 90% 70% 80% 90%102050100200500Time (s)
CC3M WebVid LAIONInitial construction Update stages
70% 80% 90% 70% 80% 90% 70% 80% 90%102050100200500Time (s)
CC3M WebVid LAIONInitial construction Update stages
70% 80% 90% 70% 80% 90% 70% 80% 90%102050100200500Time (s)
CC3M WebVid LAIONInitial construction Update stages
Figure 16: Initial construction time and incremental insertion
time.
50,000 and then to10%of the base vector count. Figure 14 compares
the QPS of these methods at 0.99 Recall@10.
Matrixconsistently achieves the highest QPS across all three
datasets and query set sizes. On CC3M,Matrixalready achieves
superior performance with only 25,000 historical OOD queries,
while the baselines benefit from larger query sets. On WebVid
and LAION, additional OOD queries further improve the search
performance ofMatrix, reducing NDC by up to45%. Notably,
on CC3M and LAION,Matrixwith only 25,000 historical queries
outperforms all baselines using queries amounting to10%of the
base vector count.By learning a shared metric for the entire
graph,Matrixoutperforms state-of-the-art OOD methods
using only a fraction of their historical queries.
Exp 7. Incremental insertion.We evaluate the ability ofMatrix
to accommodate new base vectors by first constructing indexes on
70%,80%, and90%of each dataset and then inserting the remaining
vectors using the method described in §4.4. As shown in Figure 15,
Matrixmaintains high search stability after incremental insertion.
Moreover, Figure 16 shows that incremental insertion requires only
a fraction of the time needed to rebuild the index from scratch.
These results demonstrate thatMatrixaccommodates growing
datasets at a modest update cost while maintaining stable search
performance.
Exp 8. Parallel construction.We evaluate the parallel construc-
tion performance ofMatrixusing 2 to 32 threads, measuring
speedup relative to single-threaded construction. As shown in Fig-
ure 17, graph construction continues to benefit from additional
threads, whereas the speedup of metric calibration saturates at
smaller thread counts. Since metric calibration accounts for only
a small fraction of the total construction time, the effective paral-
lelization of graph construction allowsMatrixto scale well with
increasing thread counts.
2 4 8 16 3201.53SpeedupMetric Calibration
2 4 8 16 32061218SpeedupGraph Construction
Graph construction threadsCC3M WebVid LAION
2 4 8 16 3201.53SpeedupMetric Calibration
2 4 8 16 32061218SpeedupGraph Construction
Graph construction threadsCC3M WebVid LAION
2 4 8 16 3201.53SpeedupMetric Calibration
2 4 8 16 32061218SpeedupGraph Construction
Graph construction threadsCC3M WebVid LAIONFigure 17: Parallel construction speedup.
6 RELATED WORK
Graph-based ANN indexes.Graph-based indexes for ANNS have
been extensively studied, covering graph construction [ 9,12,15,26,
28,31,35,40,50,51] and dynamic updates [ 24,49,56]. HNSW [ 26]
uses a hierarchy to facilitate graph search, while NSG [ 12] and
Vamana [ 40] design neighbor selection rules to improve search
paths. PiPNN [ 35] constructs graphs through overlapping partitions.
Recent studies improve entry selection through clustering [ 27] or
learned representations of candidate entries [ 34].Matrixlearns a
query entry tree that uses exact nearest neighbors of sampled OOD
queries to guide searches toward suitable regions of the graph.
Graph-based indexes for OOD search.RobustVamana [ 20] uses
sampled OOD queries to connect base vectors that appear together
among their nearest neighbors. RoarGraph [ 6] further improves
upon this idea by constructing a bipartite graph between OOD
queries and their nearest neighbors and projecting its connec-
tions onto the base vertices to achieve more efficient OOD search.
CDMG [ 52] analyzes monotonic paths across the two distributions,
while CDMG+ combines each base vector with the mean of nearby
OOD queries during construction. NGFix and RFix [ 19] repair graph
connections using sampled OOD queries.
Vector transformations.LeanVec [ 43] and GleanVec [ 44] use lin-
ear and nonlinear projections to accelerate vector search through
dimensionality reduction. In machine learning, CORAL [ 41] aligns
covariances for domain adaptation, while GMML [ 53] learns a Ma-
halanobis metric using the matrix geometric mean [ 4].Matrix
instead learns a metric for graph construction by matching the
second moments of distance differences induced by base vectors
and OOD queries. Its paired transformations preserve the original
query distances, and search uses the original vectors.
7 CONCLUSION
We proposeMatrix, a graph-based index for efficient OOD search.
Matrixcalibrates graph construction by matching the second mo-
ments of distance differences induced by base vectors and OOD
queries. We derive a unique symmetric positive definite solution
and prove that paired transformations preserve the original query
distances. We further design a query entry tree to guide searches
toward the regions containing their nearest neighbors. Extensive
experiments on four real-world OOD datasets demonstrate that
Matrixachieves superior search efficiency over state-of-the-art
OOD methods at a modest index cost, even with far fewer historical
queries.
12

REFERENCES
[1]Martin Aumüller, Erik Bernhardsson, and Alexander Faithfull. 2020. ANN-
Benchmarks: A Benchmarking Tool for Approximate Nearest Neighbor Algo-
rithms.Information Systems87 (2020), 101374. https://doi.org/10.1016/j.is.2019.
02.006
[2]Ilias Azizi, Karima Echihabi, and Themis Palpanas. 2025. Graph-Based Vector
Search: An Experimental Evaluation of the State-of-the-Art.Proceedings of the
ACM on Management of Data3, 1, Article 43 (2025), 31 pages. https://doi.org/10.
1145/3709693
[3]Max Bain, Arsha Nagrani, Gül Varol, and Andrew Zisserman. 2021. Frozen in
Time: A Joint Video and Image Encoder for End-to-End Retrieval. InProceed-
ings of the IEEE/CVF International Conference on Computer Vision. IEEE, 1728–
1738. https://openaccess.thecvf.com/content/ICCV2021/html/Bain_Frozen_in_
Time_A_Joint_Video_and_Image_Encoder_for_ICCV_2021_paper.html
[4] Rajendra Bhatia, Tanvi Jain, and Yongdo Lim. 2019. On the Bures–Wasserstein
distance between positive definite matrices.Expositiones Mathematicae37, 2
(June 2019), 165–191. https://doi.org/10.1016/j.exmath.2018.01.002
[5]Cheng Chen, Chenzhe Jin, Yunan Zhang, Sasha Podolsky, Chun Wu, Szu-
Po Wang, Eric Hanson, Zhou Sun, Robert Walzer, and Jianguo Wang. 2024.
SingleStore-V: An Integrated Vector Database System in SingleStore.Proceedings
of the VLDB Endowment17, 12 (2024), 3772–3785. https://doi.org/10.14778/
3685800.3685805
[6]Meng Chen, Kai Zhang, Zhenying He, Yinan Jing, and X. Sean Wang. 2024.
RoarGraph: A Projected Bipartite Graph for Efficient Cross-Modal Approximate
Nearest Neighbor Search.Proceedings of the VLDB Endowment17, 11 (July 2024),
2735–2749. https://doi.org/10.14778/3681954.3681959
[7] Wenhu Chen, Hexiang Hu, Xi Chen, Pat Verga, and William Cohen. 2022. MuRAG:
Multimodal Retrieval-Augmented Generator for Open Question Answering over
Images and Text. InProceedings of the 2022 Conference on Empirical Methods in
Natural Language Processing. Association for Computational Linguistics, Abu
Dhabi, United Arab Emirates, 5558–5570. https://doi.org/10.18653/v1/2022.
emnlp-main.375
[8]Mayur Datar, Nicole Immorlica, Piotr Indyk, and Vahab S. Mirrokni. 2004.
Locality-sensitive hashing scheme based on p-stable distributions. InProceedings
of the 20th ACM Symposium on Computational Geometry, Brooklyn, New York,
USA, June 8-11, 2004, Jack Snoeyink and Jean-Daniel Boissonnat (Eds.). ACM,
253–262. https://doi.org/10.1145/997817.997857
[9]Wei Dong, Moses Charikar, and Kai Li. 2011. Efficient k-Nearest Neighbor
Graph Construction for Generic Similarity Measures. InProceedings of the 20th
International Conference on World Wide Web. ACM, Hyderabad, India, 577–586.
https://doi.org/10.1145/1963405.1963487
[10] Matthijs Douze, Alexandr Guzhva, Chengqi Deng, Jeff Johnson, Gergely Szilvasy,
Pierre-Emmanuel Mazaré, Maria Lomeli, Lucas Hosseini, and Hervé Jégou. 2026.
The Faiss Library.IEEE Transactions on Big Data12, 2 (2026), 346–361. https:
//doi.org/10.1109/TBDATA.2025.3618474
[11] Cong Fu, Changxu Wang, and Deng Cai. 2022. High Dimensional Similarity
Search With Satellite System Graph: Efficiency, Scalability, and Unindexed Query
Compatibility.IEEE Transactions on Pattern Analysis and Machine Intelligence44,
8 (2022), 4139–4150. https://doi.org/10.1109/TPAMI.2021.3067706
[12] Cong Fu, Chao Xiang, Changxu Wang, and Deng Cai. 2019. Fast Approximate
Nearest Neighbor Search With The Navigating Spreading-out Graph.Proc. VLDB
Endow.12, 5 (2019), 461–474. https://doi.org/10.14778/3303753.3303754
[13] Jianyang Gao and Cheng Long. 2024. RaBitQ: Quantizing High-Dimensional
Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor
Search.Proceedings of the ACM on Management of Data2, 3, Article 167 (2024),
27 pages. https://doi.org/10.1145/3654970
[14] Rohit Girdhar, Alaaeldin El-Nouby, Zhuang Liu, Mannat Singh, Kalyan Vasudev
Alwala, Armand Joulin, and Ishan Misra. 2023. ImageBind: One Embedding
Space To Bind Them All. InProceedings of the IEEE/CVF Conference on Computer
Vision and Pattern Recognition. IEEE, Piscataway, NJ, USA, 15180–15190. https:
//doi.org/10.1109/CVPR52729.2023.01457
[15] Zengyang Gong, Yuxiang Zeng, and Lei Chen. 2025. Accelerating Approximate
Nearest Neighbor Search in Hierarchical Graphs: Efficient Level Navigation
with Shortcuts.Proceedings of the VLDB Endowment18, 10 (2025), 3518–3530.
https://doi.org/10.14778/3748191.3748212
[16] Gaël Guennebaud, Benoît Jacob, et al. [n.d.]. Eigen. https://libeigen.gitlab.io/.
[17] Hao Guo and Youyou Lu. 2026. OdinANN: Direct Insert for Consistently Stable
Performance in Billion-Scale Graph-Based Vector Search. In24th USENIX Confer-
ence on File and Storage Technologies (FAST 26). USENIX Association, Santa Clara,
CA, 133–147. https://www.usenix.org/conference/fast26/presentation/guo
[18] Ben Harwood and Tom Drummond. 2016. FANNG: Fast Approximate Nearest
Neighbour Graphs. InProceedings of the IEEE Conference on Computer Vision and
Pattern Recognition. IEEE, Las Vegas, NV, USA, 5713–5722. https://doi.org/10.
1109/CVPR.2016.616
[19] Zhiyuan Hua, Qiji Mo, Zebin Yao, Lixiao Cui, Xiaoguang Liu, Gang Wang, Zijing
Wei, Xinyu Liu, Tianxiao Tang, Shaozhi Liu, and Lin Qu. 2025. Dynamically
Detect and Fix Hardness for Efficient Approximate Nearest Neighbor Search.Proceedings of the ACM on Management of Data3, 6, Article 318 (Dec. 2025),
28 pages. https://doi.org/10.1145/3769783
[20] Shikhar Jaiswal, Ravishankar Krishnaswamy, Ankit Garg, Harsha Vardhan
Simhadri, and Sheshansh Agrawal. 2022. OOD-DiskANN: Efficient and Scal-
able Graph ANNS for Out-of-Distribution Queries. arXiv:2211.12850 [cs.LG]
https://arxiv.org/abs/2211.12850
[21] Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir
Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim
Rocktäschel, Sebastian Riedel, and Douwe Kiela. 2020. Retrieval-Augmented
Generation for Knowledge-Intensive NLP Tasks. InAdvances in Neural Infor-
mation Processing Systems, Vol. 33. 9459–9474. https://papers.neurips.cc/paper/
2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html
[22] Binhong Li, Xiao Yan, and Shangqi Lu. 2026. Fast-Convergent Proximity Graphs
for Approximate Nearest Neighbor Search.Proceedings of the ACM on Manage-
ment of Data4, 1, Article 36 (2026), 24 pages. https://doi.org/10.1145/3786650
[23] Victor Weixin Liang, Yuhui Zhang, Yongchan Kwon, Serena Yeung, and James Y
Zou. 2022. Mind the gap: Understanding the modality gap in multi-modal
contrastive representation learning.Advances in Neural Information Processing
Systems35 (2022), 17612–17625.
[24] Dawei Liu, Bolong Zheng, Ziyang Yue, Fuhao Ruan, Xiaofang Zhou, and Chris-
tian S Jensen. 2025. Wolverine: Highly Efficient Monotonic Search Path Repair
for Graph-Based ANN Index Updates.Proceedings of the VLDB Endowment18, 7
(2025), 2268–2280. https://doi.org/10.14778/3734839.3734860
[25] Xinran Ma, Zhaoqi Zhou, Chuan Zhou, Zaijiu Shang, Guoliang Li, and Zhiming
Ma. 2026. Sparse Neighborhood Graph-Based Approximate Nearest Neighbor
Search Revisited: Theoretical Analysis and Optimization.Proceedings of the VLDB
Endowment19, 10 (2026), 2817–2830. https://doi.org/10.14778/3828612.3828634
[26] Yu. A. Malkov and D. A. Yashunin. 2020. Efficient and Robust Approximate
Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs.
IEEE Transactions on Pattern Analysis and Machine Intelligence42, 4 (2020), 824–
836. https://doi.org/10.1109/TPAMI.2018.2889473
[27] Yutaro Oguri and Yusuke Matsui. 2024. Theoretical and Empirical Analy-
sis of Adaptive Entry Point Selection for Graph-based Approximate Nearest
Neighbor Search. arXiv preprint. https://doi.org/10.48550/arXiv.2402.04713
arXiv:2402.04713.
[28] Hiroyuki Ootomo, Akira Naruse, Corey Nolet, Ray Wang, Tamas Feher, and Yong
Wang. 2024. CAGRA: Highly Parallel Graph Construction and Approximate
Nearest Neighbor Search for GPUs. In2024 IEEE 40th International Conference
on Data Engineering (ICDE). IEEE, Utrecht, Netherlands, 4236–4247. https:
//doi.org/10.1109/ICDE60146.2024.00323
[29] OpenBLAS Project. [n.d.]. OpenBLAS: An Optimized BLAS Library. https:
//www.openblas.net/
[30] James Jie Pan, Jianguo Wang, and Guoliang Li. 2024. Survey of Vector Database
Management Systems.The VLDB Journal33, 5 (2024), 1591–1615. https://doi.
org/10.1007/s00778-024-00864-x
[31] Yun Peng, Byron Choi, Tsz Nam Chan, Jianye Yang, and Jianliang Xu. 2023.
Efficient approximate nearest neighbor search in multi-dimensional databases.
Proceedings of the ACM on Management of Data1, 1, Article 54 (2023), 27 pages.
https://doi.org/10.1145/3588908
[32] Samira Pouyanfar, Yimin Yang, Shu-Ching Chen, Mei-Ling Shyu, and S. S. Iyengar.
2018. Multimedia Big Data Analytics: A Survey.Comput. Surveys51, 1, Article
10 (2018), 34 pages. https://doi.org/10.1145/3150226
[33] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh,
Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark,
Gretchen Krueger, and Ilya Sutskever. 2021. Learning Transferable Visual Models
From Natural Language Supervision. InProceedings of the 38th International
Conference on Machine Learning (Proceedings of Machine Learning Research),
Vol. 139. PMLR, 8748–8763. https://proceedings.mlr.press/v139/radford21a.html
[34] Jiancheng Ruan, Tingyang Chen, Renchi Yang, Xiangyu Ke, and Yunjun Gao. 2025.
Empowering Graph-based Approximate Nearest Neighbor Search with Adaptive
Awareness Capabilities. InProceedings of the 31st ACM SIGKDD Conference on
Knowledge Discovery and Data Mining, Vol. 2. ACM, 2444–2454. https://doi.org/
10.1145/3711896.3736930
[35] Tobias Rubel, Richard Wen, Laxman Dhulipala, Lars Gottesbüren, Rajesh Jayaram,
and Jakub Łącki. 2026. PiPNN: Ultra-Scalable Graph-Based Nearest Neighbor
Indexing. InProceedings of the 32nd ACM SIGKDD Conference on Knowledge
Discovery and Data Mining, Vol. 2. ACM, 4092–4102. https://doi.org/10.1145/
3770855.3817891
[36] Christoph Schuhmann, Richard Vencu, Romain Beaumont, Robert Kaczmarczyk,
Clayton Mullis, Jenia Jitsev, and Aran Komatsuzaki. 2021. LAION-400M:
Open Dataset of CLIP-Filtered 400 Million Image-Text Pairs. InNeurIPS 2021
Workshop on Data-Centric AI. https://datacentricai.org/neurips21/papers/159_
CameraReady_Workshop_Submission_LAION_400M__Public_Dataset_with_
CLIP_Filtered_400M_Image_Text_Pairs.pdf
[37] Piyush Sharma, Nan Ding, Sebastian Goodman, and Radu Soricut. 2018. Concep-
tual Captions: A Cleaned, Hypernymed, Image Alt-text Dataset for Automatic
Image Captioning. InProceedings of the 56th Annual Meeting of the Association for
Computational Linguistics. Association for Computational Linguistics, 2556–2565.
13

https://doi.org/10.18653/v1/P18-1238
[38] Harsha Vardhan Simhadri, George Williams, Martin Aumüller, Matthijs Douze,
Artem Babenko, Dmitry Baranchuk, Qi Chen, Lucas Hosseini, Ravishankar Kr-
ishnaswamy, Gopal Srinivasa, Suhas Jayaram Subramanya, and Jingdong Wang.
2022. Results of the NeurIPS’21 Challenge on Billion-Scale Approximate Nearest
Neighbor Search. InProceedings of the NeurIPS 2021 Competitions and Demonstra-
tions Track (Proceedings of Machine Learning Research), Vol. 176. PMLR, Online,
177–189. https://proceedings.mlr.press/v176/simhadri22a.html
[39] Krishna Srinivasan, Karthik Raman, Jiecao Chen, Michael Bendersky, and Marc
Najork. 2021. WIT: Wikipedia-based Image Text Dataset for Multimodal Multi-
lingual Machine Learning. InProceedings of the 44th International ACM SIGIR
Conference on Research and Development in Information Retrieval. ACM, 2443–
2449. https://doi.org/10.1145/3404835.3463257
[40] Suhas Jayaram Subramanya, Fnu Devvrit, Harsha Vardhan Simhadri, Ravishankar
Krishnawamy, and Rohan Kadekodi. 2019. DiskANN: Fast Accurate Billion-point
Nearest Neighbor Search on a Single Node. InAdvances in Neural Information
Processing Systems, Vol. 32. https://papers.neurips.cc/paper_files/paper/2019/
hash/09853c7fb1d3f8ee67a61b6bf4a7f8e6-Abstract.html
[41] Baochen Sun, Jiashi Feng, and Kate Saenko. 2016. Return of Frustratingly Easy
Domain Adaptation.Proceedings of the AAAI Conference on Artificial Intelligence
30, 1 (March 2016), 2058–2065. https://doi.org/10.1609/aaai.v30i1.10306
[42] Ji Sun, Guoliang Li, James Pan, Jiang Wang, Yongqing Xie, Ruicheng Liu, and
Wen Nie. 2025. GaussDB-Vector: A Large-Scale Persistent Real-Time Vector
Database for LLM Applications.Proceedings of the VLDB Endowment18, 12
(2025), 4951–4963. https://doi.org/10.14778/3750601.3750619
[43] Mariano Tepper, Ishwar Singh Bhati, Cecilia Aguerrebere, Mark Hildebrand, and
Theodore L. Willke. 2024. LeanVec: Searching vectors faster by making them fit.
Transactions on Machine Learning Research. https://openreview.net/forum?id=
wczqrpOrIc
[44] Mariano Tepper, Ishwar Singh Bhati, Cecilia Aguerrebere, and Ted Willke. 2024.
GleanVec: Accelerating vector search with minimalist nonlinear dimensionality
reduction. https://doi.org/10.48550/arXiv.2410.22347 arXiv:2410.22347.
[45] Jianguo Wang, Xiaomeng Yi, Rentong Guo, Hai Jin, Peng Xu, Shengjun Li, Xi-
angyu Wang, Xiangzhou Guo, Chengming Li, Xiaohai Xu, Kun Yu, Yuxing Yuan,
Yinghao Zou, Jiquan Long, Yudong Cai, Zhenxiang Li, Zhifeng Zhang, Yihua
Mo, Jun Gu, Ruiyi Jiang, Yi Wei, and Charles Xie. 2021. Milvus: A Purpose-
Built Vector Data Management System. InProceedings of the 2021 International
Conference on Management of Data. ACM, New York, NY, USA, 2614–2627.
https://doi.org/10.1145/3448016.3457550
[46] Mengzhao Wang, Xiaoliang Xu, Qiang Yue, and Yuxiang Wang. 2021. A Com-
prehensive Survey and Experimental Comparison of Graph-Based Approximate
Nearest Neighbor Search.Proceedings of the VLDB Endowment14, 11 (2021),
1964–1978. https://doi.org/10.14778/3476249.3476255
[47] Di Wu, Yixin Wan, and Kai-Wei Chang. 2026. VisRet: Visualization Improves
Knowledge-Intensive Text-to-Image Retrieval. InProceedings of the 64th Annual
Meeting of the Association for Computational Linguistics (Volume 1: Long Papers).
Association for Computational Linguistics, 25982–26001. https://doi.org/10.
18653/v1/2026.acl-long.1192
[48] Yin Wu, Quanyu Long, Jing Li, Jianfei Yu, and Wenya Wang. 2026. Visual-
RAG: Benchmarking Text-to-Image Retrieval Augmented Generation for Visual
Knowledge Intensive Queries. InProceedings of the 49th International ACM SIGIR
Conference on Research and Development in Information Retrieval. ACM, 3473–
3480. https://doi.org/10.1145/3805712.3808615
[49] Zekai Wu, Jiabao Jin, Peng Cheng, Xiaoyao Zhong, Lei Chen, Yongxin Tong,
Zhitao Shen, Jingkuan Song, Heng Tao Shen, and Xuemin Lin. 2026. FGIM: a Fast
Graph-based Indexes Merging Framework for Approximate Nearest Neighbor
Search.Proceedings of the ACM on Management of Data4, 1, Article 37 (Feb.
2026), 27 pages. https://doi.org/10.1145/3786651
[50] Jiadong Xie, Jeffrey Xu Yu, and Yingfan Liu. 2025. Graph Based K-Nearest
Neighbor Search Revisited.ACM Transactions on Database Systems50, 4, Article
14 (2025), 30 pages. https://doi.org/10.1145/3736716
[51] Shuo Yang, Jiadong Xie, Yingfan Liu, Jeffrey Xu Yu, Xiyue Gao, Qianru Wang,
Yanguo Peng, and Jiangtao Cui. 2025. Revisiting the Index Construction of
Proximity Graph-Based Approximate Nearest Neighbor Search.Proceedings of
the VLDB Endowment18, 6 (2025), 1825–1838. https://doi.org/10.14778/3725688.
3725709
[52] Qiang Yue, Mengzhao Wang, Xiaoliang Xu, Cheng Long, Yuxiang Wang, and
Jiahui Wang. 2026. Efficient and Robust Out-Of-Distribution Vector Similarity
Search with Cross-Distribution Monotonic Graph.Proceedings of the ACM on
Management of Data4, 1, Article 29 (Feb. 2026), 29 pages. https://doi.org/10.
1145/3786643
[53] Pourya Zadeh, Reshad Hosseini, and Suvrit Sra. 2016. Geometric Mean Metric
Learning. InProceedings of the 33rd International Conference on Machine Learning
(Proceedings of Machine Learning Research), Vol. 48. PMLR, New York, New York,
USA, 2464–2471. https://proceedings.mlr.press/v48/zadeh16.html
[54] Amir Zandieh, Majid Daliri, Majid Hadian, and Vahab Mirrokni. 2026. Tur-
boQuant: Online Vector Quantization with Near-optimal Distortion Rate. In
International Conference on Learning Representations. https://proceedings.iclr.cc/paper_files/paper/2026/hash/5c802ef38ab6e366c2ea06eee554c088-Abstract-
Conference.html
[55] Qianxi Zhang, Shuotao Xu, Qi Chen, Guoxin Sui, Jiadong Xie, Zhizhen Cai,
Yaoqi Chen, Yinxuan He, Yuqing Yang, Fan Yang, Mao Yang, and Lidong Zhou.
2023. VBASE: Unifying Online Vector Similarity Search and Relational Queries
via Relaxed Monotonicity. In17th USENIX Symposium on Operating Systems
Design and Implementation (OSDI 23). USENIX Association, Boston, MA, 377–395.
https://www.usenix.org/conference/osdi23/presentation/zhang-qianxi
[56] Ziyu Zhang, Yuanhao Wei, Joshua Engels, and Julian Shun. 2026. CleanANN: Effi-
cient and Robust Full Dynamism in Graph-based Approximate Nearest Neighbor
Search. InProceedings of the 38th ACM Symposium on Parallelism in Algorithms
and Architectures (SPAA ’26). 247–260. https://doi.org/10.1145/3816782.3819219
[57] Xiaoyao Zhong, Haotian Li, Jiabao Jin, Mingyu Yang, Deming Chu, Xiangyu
Wang, Zhitao Shen, Wei Jia, George Gu, Yi Xie, Xuemin Lin, Heng Tao Shen,
Jingkuan Song, and Peng Cheng. 2025. VSAG: An Optimized Search Framework
for Graph-Based Approximate Nearest Neighbor Search.Proc. VLDB Endow.18,
12 (Aug. 2025), 5017–5030. https://doi.org/10.14778/3750601.3750624
14