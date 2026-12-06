# Ledger: Learned Budget Allocation For Approximate Nearest Neighbor Search

**Authors**: Raghav Mittal, Minghao Li, Nick Koudas, Gautam Das

**Published**: 2026-11-30 13:43:10

**PDF URL**: [https://arxiv.org/pdf/2611.41192v1](https://arxiv.org/pdf/2611.41192v1)

## Abstract
Approximate nearest neighbor (ANN) search is increasingly used to power retrieval-augmented generation (a.k.a. RAG) pipelines, which are used to ground LLMs in external data. To keep retrieval accurate, existing methods set the search effort of a query before it runs, with the goal of hitting a predefined "recall target" at any cost. For a growing class of compute- or time-constrained workloads, this is not possible. Instead, their goal is to maximize recall under a fixed budget. Recall gains are known to diminish with search effort, and spending a budget uniformly across a query workload either (i) overspends effort on easy queries whose recall has flattened, or (ii) underspends it on hard queries whose recall is climbing. Adaptive methods, meanwhile, remain tied to recall targets. Either way, downstream tasks that operate under tight budgets suffer.
  This paper presents the Learned Effort BuDGEting for Recall (a.k.a. Ledger) framework, which maximizes the total recall of a workload under a fixed budget of effort. Given a batch of queries, Ledger first executes a "probe" up to the sparse upper layer of a hierarchical graph (e.g., HNSW), where a sample of features tells us how hard a query is. Ledger then groups the queries with similar hardness feature points into hierarchical spherical clusters that are indexed by the Budget-Allocation tree, a.k.a. Ball-tree. The Ball-tree uses tables to record cost-recall growth across varying search efforts. With these tables, we show that our problem can be seen as an instance of the multiple-choice knapsack problem, which Ledger solves to allocate budgets across a mix of easy and hard queries in the workload. Ledger provides guarantees on the quality of budgets given and replaces both (a) fixed-effort searches and (b) recall-tuning methods (that are budget-agnostic) with fast and principled allocations.

## Full Text


<!-- PDF content starts -->

Ledger: Learned Budget Allocation For Approximate Nearest
Neighbor Search
Raghav Mittal
University Of Texas At Arlington
Arlington, Texas, USA
rxm0006@mavs.uta.eduMinghao Li
University Of Toronto
Toronto, Canada
mingh.li@mail.utoronto.ca
Nick Koudas
University Of Toronto
Toronto, Canada
koudas@cs.toronto.eduGautam Das
University Of Texas At Arlington
Arlington, Texas, USA
gdas@uta.edu
Abstract
Approximate nearest neighbor (ANN) search is increasingly used
to power retrieval-augmented generation (a.k.a.Rag) pipelines,
which are used to ground LLMs in external data. To keep retrieval
accurate, existing methods set the search effort of a query before it
runs, with the goal of hitting a predefined ‘recall target’at any cost.
For a growing class of compute- or time-constrained workloads,
this is not possible. Instead, their goal is to maximize recall under a
fixed budget. Recall gains are known to diminish with search effort,
and spending a budget uniformly across a query workload either
(i) overspends effort on easy queries whose recall has flattened,
or (ii) underspends it on hard queries whose recall is climbing.
Adaptive methods, meanwhile, remain tied to recall targets. Either
way, downstream tasks that operate under tight budgets suffer.
This paper presents the Learned Effort Bu DGE ting for Recall
(a.k.a. Ledger ) framework, which maximizes the total recall of a
workload under a fixed budget of effort. Given a batch of queries,
Ledgerfirst executes a ‘probe’ up to the sparse upper layer of a
hierarchical graph (e.g., HNSW), where a sample of features tells us
how hard a query is.Ledgerthen groups the queries with similar
hardness feature points into hierarchical spherical clusters that
are indexed by the Budget- Allocation tree, a.k.a.Ball-tree. The
Ball-tree uses tables to record cost-recall growth across varying
search efforts. With these tables, we show that our problem can
be seen as an instance of the multiple-choice knapsack problem,
whichLedgersolves to allocate budgets across a mix of easy and
hard queries in the workload.Ledgerprovides guarantees on the
quality of budgets given and replaces both (a) fixed-effort searches
and (b) recall-tuning methods (that are budget-agnostic) with fast
and principled allocations.
Keywords
Approximate Nearest Neighbors, Budget Allocation, Knapsack
1 Introduction
Approximate nearest neighbor (ANN) search over learned embed-
dings is increasingly used to power the retrieval layer of retrieval-
augmented generation (a.k.a.Rag), which grounds language models
in knowledge fetched from an external corpus [ 48]. In standard use,
these workloads run on proximity graph indexes such asHNSW
andACORN[ 53,58], which connect each vector to a handful ofits neighbors, and answer nearest neighbor queries by executing
a best-first walk that maintains a bounded set of candidates. The
size of that set, a.k.a. the ‘beam width’, is the price of a query,
which refers to the amount of search effort the index commits to it
before the search runs. What this effort actually consumes, can be
simply measured in terms of time, distance computations, memory,
and the like, which we refer to as the cost incurred by a query. In
graph-based methods, the price of a query is set before the search,
while a cost is incurred during the search, and the same price may
cost different queries different values. The share of the true nearest
neighbors of a query that the walk returns is its recall. Through a
set price, every graph index trades cost for recall, which existing
literature reports as a curve of recall against queries per second [ 4].
Meeting a predefined recall target with guarantees is a well-studied
problem, and existing systems work to meet it at any cost [2,51,72].
Figure 1: Overview Of TheLedgerFramework
Overview Of Adaptive Search: graph indexes with fixed beams
ignore a well-known and established fact, that queries in a work-
load may differ significantly in how much search effort they need.
ANNs of an easy query may form a tight, far-away cluster that a
narrow beam finds easily, while those of a hard query may sit in a
dense and crowded region where many candidates look alike, and
the beam must increase by a lot to reach them [ 15,49]. Adapting
effort per query has thus been the focus of existing work. The meth-
ods in [ 49,71] learn to predict - from search states or from static
features of queries - how much further a search must run to reach
a fixed accuracy, whileDarthandQuake[ 17,55] take a declared
recall target and tune each query’s effort to hit it.Auncel[ 73]
bounds a per-query error instead, while distance-adaptive beam
search [ 2] grows the beam by relative distances with an accuracy
proof.Whatever their merits, in these papers, a recall target is the
input, and the price that must be paid by search is the output.
The Case For Budgeted Search : for a growing class of time-
or compute-constrained workloads, the bottleneck is the total cost
an index is allowed to incur, which we refer to as its budget , and
arXiv:2611.41192v1  [cs.DB]  30 Nov 2026

Raghav Mittal, Minghao Li, Nick Koudas, and Gautam Das
the cost it has incurred so far from that budget is what we refer
to as its spend . When the budget is fixed in advance and spent
uniformly, the workload ends up both (a) wasting effort, on easy
queries, for recall italready had, and (b) missing, on hard queries,
recall itcould havecheaply and easily afforded when the budget
ran out. We argue that budgeted ANN search is a more meaningful
formulation, for two reasons. First, latency objectives, compute
allocations andRag-timeouts can only be expressed as a search
budget, and not as a recall target. Second , recall-target algorithms
manage latency with a limit on per-query effort, and this rigidity
fails where flexibility is in fact most needed. A bad query that is
required to exceed the limit is killed and its target is droppedsilently,
while the effort it needed sits unused on easy queries that already
met their target earlier. A recall target formulation helps little in
describing a budget or flexibly moving effort between queries. To
illustrate this, we present the reader with the following example.
Example 1(Agent on a Local Device).Consider a local agentic
system running on a laptop or a robot, where compute is limited.
It answers nearest neighbor queries from a graph index (such as
HNSW[ 53]). Every vector the search scores costs a distance compu-
tation, and the device can afford only a budgeted number of them
for the batch of queries the agent issues. The agent has to decide
how many distance computations each query of the batch receives.
Based on the above motivating example, it is intuitive now to
understand that an allocation should equalize themarginal recall per
unit of effortacross queries, and not the allocated effort itself. This
paper therefore poses and addresses the following question:given
a query workload and a budget, how should the budget be divided
across the workload such that its total recall is maximized?Note that
this idea has a precedent in the database and information retrieval
literature on query processing and ranking, where anytime and
early-exit algorithms [14, 52] are popularly known to exist.
Our Approach : Figure 1 depicts theLedgerframework, which
takes a user-defined budget (e.g., total number of distance computa-
tions, memory, execution time, and the like) as input. Our solution
works in two steps: (i) a training step that builds theBall-tree, and
(ii) a query step that utilizes it. Specifically, first, during training,
Ledgerconsiders a training dataset of queries (or a uniform sample
of the workload, if training data is unavailable), each of which is
‘probed’ (searched) at the base price, i.e., the smallest price of the list
(e.g., of candidate beam size values). This probe passes the sparse
upper layer thatHNSWand other indexes build and stops on the
base layer. From the upper layer nearest neighbors we get,Ledger
reads a set of user-defined hardness features. The values of these
features place each query as a point in a feature space, which we
refer to as its feature point. Each query of the training dataset is
then searched at the base layer at every price (a.k.a. audited), which
gives us an estimate of how its recall grows with cost.
The feature points retrieved from these ‘probes’ over the training
dataset are indexed by theBall-tree, where each node (ball) stores
the aggregated cost-recall growth across different values of price.
The cost-recall growth is (a) learned from a handful of audited
queries, (b) pooled from the nodes above when the audits in a child
node are few, and (c) refined as more queries in the workload are
seen. Each ball answers the question:for a query whose features
land in it, how much more recall does an additional unit of effort buy?Second , at query time,Ledgercomputes the feature values of
each query in the workload by probing it, and based on that, allo-
cates it to a ball in theBall-tree. Then, it uses a parameter derived
from the budget, which we refer to as tariff , to address the trade-
off between recall and cost. For each candidate price listed in the
ball of the query, a table provides an estimated recall that price
attains and the cost it incurs. The query is answered at the price
that maximizes recall minus tariff times cost. For the online mode,
our online method ‘OnliLedger’ tracks the tariff based on the cost
spent thus far. It raises the tariff when the spend runs ahead of the
budget and lowers it when the spend falls behind. For a batched
workload, our batched solution uses the probes of every query in
the workload before spending the rest of the budget. It reads the
cost-recall growth tables learned from the training dataset (or from
a uniform sample of the batch). It then spends the budget based on
marginal gain. Our core contributions in this paper are multi-fold :
First , we formally state and address the problem of workload-
adaptive budgeted approximate nearest-neighbor search on graph
indexes, for both streaming as well as batched workloads.
Second , we present theLedgerframework, which comprises (i)
a sparse upper layer probe on HNSW (and other similar indexes),
which helps estimate query hardness, (ii) theBall-tree with balls
and aggregated tables that turn a few audited queries into a recall
curve over the distribution, and (iii) a tariffed lookup whose spend
is monotone in the tariff (as described in Section 3).
Third , we presentOnliLedger, which solves the online problem
by utilizing a subgradient update of the tariff on realized spend. It
attains a guaranteed regret against the optimal allocation possible
on its tables, and further improves its tables with time (Section 4).
Fourth , we present the batched solution, which maps our prob-
lem to an instance of the multiple choice knapsack. It first serves the
batch at the base price then allocates the rest of the budget exactly,
greedily, or by the state of the walks, with guarantees based on
known tables and the budgets held on every run (Section 5).
Fifth , we extensively evaluateLedgeron multiple large scale
and heterogeneous datasets and workloads. To our knowledge, our
paper is the first to allocate a hard budget across a batch or a stream
of ANN queries on a graph index.
2 Data Model And Problem Statement
We consider a collection X={𝑥 1,...,𝑥𝑛}of𝑛vectors in R𝑑and
a distance function on R𝑑(smaller meaning closer). Aqueryis a
pair(𝑞,𝑘) with𝑞∈R𝑑and𝑘≥1. We write𝑞alone when 𝑘is clear
from context. Theexact answerof a query is a set N∗
𝑘(𝑞)⊆X of𝑘
vectors, with ties broken by a fixed rule. A workload Wis either a
predefined set or a stream of queries that share a budget𝐵.
Inputs : we consider any graph index over Xand its search
method Search(𝑞,𝑘,𝑝) , where𝑝is the price, or the effort com-
mitted to the query before the search runs. This paper consid-
ers that Search(𝑞,𝑘,𝑝) walks the graph in a best-first way and
returns the 𝑘nearest vectors it has visited, which we denote as
N𝑘(𝑞,𝑝) . Therecall( rec(𝑞,𝑝) ) of this search is the share of the ex-
act answer that it returns, that is, rec(𝑞,𝑝)=|N 𝑘(𝑞,𝑝)∩N∗
𝑘(𝑞)|/𝑘 .
This paper also considers that 𝑝is drawn from a predefinedprice
listP={𝑝 1<𝑝 2<···<𝑝 𝐺}which is finite. For state-of-the-
art methods including (but not limited to)HNSW[ 53],NSG[ 30],

Ledger: Learned Budget Allocation For Approximate Nearest Neighbor Search
DiskANN[ 40] as well asACORN[ 58], we consider the price to
be the beam width. However, one may set price as the number of
distance computations or the time at which the walk is cut off. As
such,Ledgeris agnostic to the price set by the application.
Definition 1(Price And Price List).Aprice 𝑝is the effort com-
mitted to a query before its search runs that the search procedure
Search(𝑞,𝑘,𝑝) takes other than the query. Aprice list P={𝑝 1<
𝑝2<···<𝑝 𝐺}is the set of prices at which a workload may be
served, which we consider as input to our problem statements. The
smallest price 𝑝1is thebase price, the cheapest search the index
runs, so no price lies below it. Every query is served at it at least,
and its search at the base price is itsprobe(Section 3.1).
Definition 2(Cost And Budget).Afunction cost(𝑞,𝑝)≥ 0denotes
the actual effort consumed while running Search(𝑞,𝑘,𝑝) for query
𝑞at price𝑝. We assume (a) the cost of a set of searches is sum of their
costs. (b) cost(𝑞,𝑝) can be known only once Search(𝑞,𝑘,𝑝) has
run. (c) cost(𝑞,𝑝)≤cost(𝑞,𝑝′)whenever𝑝≤𝑝′. (d)cost(𝑞,𝑝) is
the cost of the walk on the base layer at price 𝑝and that the upper
layer probe first costs 𝑐probe(𝑞). Abudgetis a number 𝐵≥ 0that
bounds the maximum cost a query workload may incur.
Why Allocate : the allocated effort at which a query can reach a
recall is very well known to vary significantly across a workload [ 17,
49,69]. A fixed query effort therefore wastes effort on easy queries
and misses out on hard queries. It is intuitive that the total recall
rises whenever effort moves from a query whose recall has flattened
to one whose recall is still rising. The two key problems addressed in
this paper (see below) ask for the best such transfer possible within
a given query workload. A solution may also choose toaudita
query, that is, search it at the top price 𝑝𝐺and then ‘replay’ the
search at every lower price (i.e., simulate the search without actually
computing distances again) relative to its answer at 𝑝𝐺(Section 5.2).
Its audit cost is 𝑐aud(𝑞)=𝑐 probe(𝑞)+cost(𝑞,𝑝 𝐺), which correspond
to the upper layer descent and the walk to the top price, which
contains the walk of its probe. The tables of the later sections
work with this relative recall, since an audit can observe it without
computing exact neighbors.
Definition 3(Spend).At a point in time, thespendon a query refers
to what it has consumed from the budget. A query 𝑞served at price
𝑝(𝑞) spends its probe cost 𝑐probe(𝑞)(Section 3.1) plus cost(𝑞,𝑝(𝑞)) ,
and a query that is audited instead spends its audit cost 𝑐aud(𝑞).
We write spend(𝑞) for either, and spend𝑡for the𝑡𝑡ℎquery𝑞𝑡in a
stream. The spend of a workloadWis simplyÍ
𝑞∈W spend(𝑞).
We now have all the necessary ingredients to state the two
workload-aware budget allocation ANN problems formally.
Problem 1(BatchLedgerProblem).Given a batched workload
Wof𝑚queries and a budget 𝐵, choose a price 𝑝(𝑞)∈P for
every query so as to maximize the total recall within the budget,
max
𝑝(·)∑︁
𝑞∈Wrec 𝑞,𝑝(𝑞)s.t.∑︁
𝑞∈Wspend(𝑞)≤𝐵(1)
Streaming Case : when queries come one by one, apolicy(de-
noted𝜋) must set a price for each one on the spot, without the
ability to change the price for a past query and with no knowledgeabout future queries. The budget is given as theaverage budget per
query𝑏, and when time horizon𝑇is known the budget is𝐵=𝑏𝑇.
Problem 2(OnlineLedgerProblem).Given a streaming work-
loadWof queries𝑞1,𝑞2,...,𝑞𝑇under a budget 𝐵=𝑏𝑇 , find the
policy𝜋that maximizes expected total recall within budget,
𝜋★=arg max
𝜋Eh𝑇∑︁
𝑡=1rec(𝑞𝑡,𝑝𝑡)i
s.t.𝑇∑︁
𝑡=1spend𝑡≤𝐵(2)
A policy is judged by itsregret, which is the recall it gives up rel-
ative to the best allocation (computed byLedger-exact, Section 5).
Knapsack Angle : consider that we take the budget (e.g., total
number of distance computations) as a knapsack and every query
as a group of items, one per price, with each weighing the query’s
cost, and with its worth equal to its recall. If these were known
exactly, Problem 1 could be trivially mapped to the multiple-choice
knapsack, which packs one item of every group (see Figure 2 for
intuition). We know that this problem is weakly NP-hard, like the
0-1 Knapsack[ 33]. In this paper, we only work with estimates
of them. Since a query’s value is at most 𝑘, a pseudo-polynomial
dynamic program solves it exactly with𝑂(𝑚2𝐺𝑘)operations.
Figure 2: Knapsack Items As Two-Price Queries
3 TheLedgerFramework
Overview : the problem solved byLedger( Learned Effort Bu DGE ting
forRecall) is to estimate, before a query runs, how its recall and
cost grow with each price of the price list, which, for a single query,
cannot be known beforehand.Ledgerestimates it from queries that
resemble it, in two steps that both our online solutionOnliLedger
and batched solutionLedgershare: (i) a training step that builds
theBall-tree, and (ii) a query step that reads it.
First, for training,Ledgerconsiders a training dataset of queries
(or a uniform sample of the workload queries, if training data is
unavailable), which we denote asprobed queries 𝑄p. Each of them
isprobed, that is, served at the base price ( 𝑝1), which is the smallest
price of the list (Section 3.1). This search passes the sparse upper
layer of the graph, where it records its 𝑘′nearest layer vectors
and their distances, and then runs on the base layer at 𝑝1. Every
method pays this cost, so the probe costs nothing apart from what
the cheapest search pays. From its output, a set of user-defined
hardnessfeatures(whichLedgeris agnostic to) are read, where
each feature is a function of what the probe recorded on the layer.
Layer 0Layer 1Layer 2
scale spreadprice recall cost
40 .88 .2
160 .98 .6
640 .99 2.3price recall cost
40 .72 .2
160 .93 .7
640 .99 2.5
price recall cost
40 .55 .2
160 .86 .8
640 .97 2.6
rows at the nodesQuery q
scale spreadc (q )
Figure 3: TheBall-tree Over Two Features With Its Tables
(Left); Placing A Query’s Feature Point (Right)

Raghav Mittal, Minghao Li, Nick Koudas, and Gautam Das
The values of these features place the query as a point in the
feature space, which we refer to as itsfeature point. Each query of
the training dataset is thenaudited, that is, searched at the base
layer at the top price and replayed at every lower price (below),
which records its cost-recall growth at every price of the list.
We denote the set ofaudited queriesas𝑄 a. For a batch, the tree
is built on the batch’s own probes and the audits are those of the
training dataset. The feature points are organized into theBall-tree,
which is constructed using the principle of hierarchical sampling,
in spirit of prior work [ 22], so that queries with similar feature
points (and correspondingly, similar hardness) fall into the same
ball. Every ball of theBall-tree (as we shall shortly describe) is
augmented with tables, which carry the mean recall and the mean
cost, at every price 𝑝∈P , of the audited queries that fall into it.
Higher levels of the tree hold bigger balls, whose tables are averaged
over a larger set of feature points. In theBall-tree, a ball with few
audited queries learns its tables from its ancestors in the tree, and
the tables are refined as more and more queries are audited.
Second , at query time, every new query is probed in the same
way, and the cost of its probe, its search at the base price, is spent
from the total budget. Its feature point lands in a specific ball (node)
of theBall-tree, and the query inherits the tables of that ball as
its estimate. When deciding what price to assign to it, a parameter
referred to as the ‘tariff’ turns the tables of the ball into a price
(Section 3.6). In essence, it captures the rate at which recall is traded
off for cost, and the query is served at the price that maximizes
estimated recall minus the tariff times estimated cost. The budget
fixes the tariff, which is how both solutions keep within it.
Search Once, Read Every Price : a best-first walk at a higher
beam visits a superset of the vectors it visits at a lower one, since
the beam enters the walk only through its stopping test , so recall
is monotone in the price. Two things can now be said. A search
stopped at𝑝can beresumedto 𝑝′at the marginal cost cost(𝑞,𝑝′)−
cost(𝑞,𝑝) instead of restarting, whichLedgeruses to serve a batch
in increasing order of price (Section 5). And a search at top price 𝑝𝐺
contains the search at every lower price, so anauditruns a query
once at𝑝𝐺, records the walk, andreplaysit to read the recall at
every lower price relative to the answer at𝑝 𝐺.
3.1 The Sparse Upper Layer Probe
Theprobeof a query is its search at the base price ( 𝑝1), the smallest
price of the list. Every query is served at it at least, under every
method, so it is basically free. The search descends the sparse navi-
gation layers of the graph. At one of the upper layers (subject to the
graph density), which we refer to as theprobe layer 𝐿≥1, which
is a sample𝑉𝐿⊂X of𝑛𝐿≈𝑛/𝑀𝐿vectors, it records the 𝑘′nearest
vectors it has visited with distances𝐷[0]≤···≤𝐷[𝑘′−1], with
𝑘′=min
max{round(𝑘𝑛 𝐿/𝑛),𝑘′
min},𝑛𝐿	
.(3)
The ball around 𝑞that holds its 𝑘nearest base vectors holds about
𝑘𝑛𝐿/𝑛layer vectors, so where this count reaches 𝑘′the𝑘′𝑡ℎnearest
layer vector sits at about the distance of the 𝑘𝑡ℎnearest base vector,
and the minimum 𝑘′
minkeeps enough layer vectors to read at a small
𝑘or on a sparse layer. These vectors seed its walk on the base layer,
which runs at 𝑝1and then pauses, with its candidate heap and its
visited set kept, so that a higher price resumes it instead of restarting.
The output of the probe is recorded on the layer, which the featuresread, and the state of its paused walk, which our anytime allocation
reads (as we shall shortly describe in Section 5.1). The probe layer is
the user’s choice, and M guides it. A higher layer makes the descent
cheaper and its records coarser. At a large M every vertex has many
links, so a higher layer still gives the probe enough vectors to read.
On a sparser graph the probe records on layer one, and may go
on into a part of the base layer. Our experiments, at M of 16 and
32, execute the probe on layer two. Note thatHNSWhas a sparse
upper layer by construction, and a flat graph index can get one by
sampling𝑛/𝑀 vectors and linking them as the base layer is linked.
In standard use, the upper layers stay in memory while the base
layer stays on disk, so the upper layer part of the probe is cheap.
The cost of the probe is 𝑐probe(𝑞)+cost(𝑞,𝑝 1), the descent through
the upper layers and the walk at the base price, and it is spent from
the total budget like that of any search.
3.2Ball-tree: Feature-Agnostic Construction
TheBall-tree is built in three steps. First, every query of the train-
ing dataset is probed, that is, served at the base price (Section 3.1),
in the same way as a query at run time. Second , a set of user-defined
hardness features turns their probe output into a point in the feature
space, which we refer to as theirfeature point. Third , the queries of
the training dataset are audited at the base layer, i.e., fully searched
at every price of the price list to get their recall and cost. The feature
points earlier obtained from the training dataset are then grouped
into balls, and every ball is augmented (using a pointer) with a table
of the mean recall and mean cost of its audited queries at every
price (see Figure 4 for an example). A query feature point that later
lands in a ball at query time reads this average cost-recall growth
as its estimate, before its own search runs. The features only need
to learn how hard the query is, and existing works propose many
heuristic features that can be easily plugged intoLedger, including
those proposed inLAET[ 49],Tao[ 71], andDARTH[ 17].Note :
As such, we do not restrict ourselves to any one of these. Instead, we
propose a broad framework that is easy to adopt. Figure 4 shows an
example of balls and how their augmented tables are computed, by
assuming two features, namely spread and scale.
0 101
scalespreadq
1q
2cell c
p ice  ecall cost (ms)
40 (.60+.70)/2 = .65 (.20+.30)/2 = .25
160 (.80+.90)/2 = .85 (.60+.80)/2 = .70
640 (.95+.97)/2 = .96 (2.0+2.4)/2 = 2.2 ow of c: the mean ove  its two audited que ies q
1, q
2
q
1:  ec (.60, .80, .95), cost (.20, .60, 2.0) ms
q
2:  ec (.70, .90, .97), cost (.30, .80, 2.4) ms
Figure 4: Example: One Ball With Two Audited Queries And
Its Table, Computed Entry By Entry For Illustration
The Feature Space : recall, that the probe of a query 𝑞records its
𝑘′nearest layer vectors and their distances 𝐷𝑞=(𝐷[ 0],...,𝐷[𝑘′−
1]). Afeatureis a function 𝑓of the layer records alone, so that it is
known before the base-layer walk begins and never depends on it,
and afeature map 𝜙=(𝑓 1,...,𝑓𝑑𝐹), with𝑑𝐹the number of features,
sends a query to the point 𝜙(𝑞)∈R𝑑𝐹. Thefeature space Φ⊆R𝑑𝐹,
of dimension 𝑑𝐹, is the set of such points over the workload.Ball-
tree is built over Φalone.Every point of Φis placed in exactly one
ball, through 𝜙(𝑞) alone, and adding or swapping a feature adds or
swaps a coordinate of the points the tree is built over, while nothing

Ledger: Learned Budget Allocation For Approximate Nearest Neighbor Search
else in the method changes. Table 3 lists the features used in our
experiments, that are all read from what the probe recorded on the
layer. The first two are computed in the following manner
scale(𝑞)=𝐷[𝑘′−1],(4)
spread(𝑞)=𝐷[𝑘′−1]−𝐷[0],(5)
with scale=∞ andspread= 0when the probe finds fewer than
𝑘′vectors. Scale is essentially the radius the search must reach,
and the price a query needs tends to rise with it. Spread measures
whether the nearest neighbor stands out or whether all 𝑘′neighbors
sit in one small cluster, where the beam may have many near-equal
candidates, so the price falls with spread. The others are defined in
Table 3, with the hardness measures of the literature among them
read on the probe instead of on the true neighbors.
3.3 Hierarchical Sampling Of Feature Points
The key idea behind theBall-tree is that queries with similar
feature points behave alike. For instance, for features spread and
scale, we assume that two queries whose neighbors are equally far
and spread, will show a similar cost-recall growth at every price.
With this insight,Ledgerclusters beforehand the feature points of
the probed training dataset (by the sampling described below), and
every later query that lands in that cluster inherits its estimates. In
Ledger, each feature is first rescaled to [0,1]by its rank among the
probed queries of the training dataset, so that no feature dominates
the distance between two points (𝜙(𝑞)∈[0,1]𝑑𝐹).
𝜀-Sampling On Feature Points : theBall-tree is built over the
training dataset, which must preserve how the feature points of
the workload spread over the feature space. We state this using the
concept of the𝜀-samples, in spirit of prior literature [22].
Definition 4( 𝜀-Sample).The probed queries 𝑄pare an𝜀-sample
of the workloadWif, for every ball 𝐴of the feature space, the
proportion of queries whose feature points lie in 𝐴is approximately
preserved in𝑄 p, that is,
|{𝑞∈W:𝜙(𝑞)∈𝐴}|
|W|−|{𝑞′∈𝑄 p:𝜙(𝑞′)∈𝐴}|
|𝑄p|≤𝜀.(6)
The VC dimension [ 64] of the balls is the size of the largest set
of points of which every subset is exactly the part that lies inside
some ball. Balls in R𝑑𝐹have VC dimension 𝑑𝐹+1[25], which gives
the following theorem.
Theorem 1( 𝜀-Sample Theorem [ 64]).For any 𝜀,𝛿∈( 0,1), a
random sample of the workload of size 𝑂 𝑑𝐹+1
𝜀2log𝑑𝐹+1
𝜀+1
𝜀2log1
𝛿
is an𝜀-sample of it with probability at least1−𝛿.
The theorem also holds for a sample drawn from the distribution
of the workload, as a training dataset is [64]. So a training dataset
of that size (or a uniform sample of the workload, if training data
is unavailable) is an 𝜀-sample with probability at least1 −𝛿, and
the size grows only with the number of features.
Building TheBall-tree : the tree is built over the feature points
of𝑄pby hierarchical sampling, in the spirit of prior literature [ 22]
that builds such a hierarchy over the vector database itself, with its
decay rate𝑟≥2as a parameter. In theBall-tree, layer0is all of 𝑄p,
𝑄(0)
p=𝑄 p, and every layer 𝑄(ℓ+1)
p is a uniform random subset ofAlgorithm 1Build-Ball-tree(𝑄 p,𝑄a,𝑟): the tree and its tables
Require: probed queries 𝑄p, audited queries 𝑄a, feature map 𝜙, price list
P, decay rate𝑟, cap𝑚 max
1:𝑄(0)
p←𝑄 p;ℓ←0⊲base layer
2:reg(𝑞)←{𝑞},∀𝑞∈𝑄 p ⊲regions
3:while|𝑄(ℓ)
p|>1do⊲log𝑟|𝑄p|layers
4:𝑄(ℓ+1)
p←sample 𝑄(ℓ)
p,⌈|𝑄(ℓ)
p|/𝑟⌉⊲uniform
5:par(𝑣)←arg min𝑢∈𝑄(ℓ+1)
p∥𝜙(𝑣)−𝜙(𝑢)∥ 2,∀𝑣∈𝑄(ℓ)
p
6:reg(𝑢)←Ð
𝑣: par(𝑣)=𝑢 reg(𝑣),∀𝑢∈𝑄(ℓ+1)
p
7:ball(𝑢)←MinSphere {𝜙(𝑞)}𝑞∈reg(𝑢),∀𝑢∈𝑄(ℓ+1)
p
8:ℓ←ℓ+1
9:end while
10:B←Ãℓ
𝑗=1𝑄(𝑗)
p ⊲balls
11:𝑐(𝑞)←arg min𝑐′∈𝑄(1)
p∥𝜙(𝑞)−𝜙(𝑐′)∥2,∀𝑞∈𝑄 a ⊲Eq. (7)
12:𝑄 a(𝑐)←{𝑞∈𝑄 a:𝑐(𝑞)∈reg(𝑐)};𝑚 𝑐←|𝑄 a(𝑐)|,∀𝑐∈B
13:( ¯𝑅𝑐,¯𝐶𝑐)←1
𝑚𝑐Í
𝑞∈𝑄 a(𝑐) rec(𝑞,·),cost(𝑞,·),∀𝑐∈B⊲Eq. (8)
14:(e𝑅𝑐,e𝐶𝑐)←( ¯𝑅𝑐,¯𝐶𝑐),∀𝑐∈𝑄(ℓ)
p ⊲root
15:for𝑗=ℓ−1,...,1do⊲top-down
16:𝑚 0←min{𝑚 max,ˆ𝜎2/ˆ𝜏2}
17:( e𝑅𝑐,e𝐶𝑐)←𝑚𝑐(¯𝑅𝑐,¯𝐶𝑐)+𝑚 0(e𝑅par(𝑐),e𝐶par(𝑐))
𝑚𝑐+𝑚0,∀𝑐∈𝑄(𝑗)
p ⊲Eq. (9)
18:end for
19:b𝐶𝑐←Isotonic( e𝐶𝑐);𝑅𝑐←Majorant( b𝐶𝑐,e𝑅𝑐),∀𝑐∈B
20:𝛾𝑐(𝑔)←𝑅𝑐(𝑝𝑔+1)−𝑅𝑐(𝑝𝑔)
b𝐶𝑐(𝑝𝑔+1)−b𝐶𝑐(𝑝𝑔),∀𝑐∈B, 𝑔<𝐺⊲Eq. (12)
21:return{(𝑅 𝑐,b𝐶𝑐)}𝑐∈B
𝑄(ℓ)
pthat is𝑟times smaller,|𝑄(ℓ+1)
p|=⌈|𝑄(ℓ)
p|/𝑟⌉, until a layer holds
only a single point (i.e., the root). Every point 𝑣of a lower layer is
linked to its nearest point of the layer above, that is, its parent. A
nodeis a point of a layer, itsregionis the set of points of 𝑄pthat
reach it through parent links, and itsballis the smallest sphere that
encloses the feature points of its region. In theBall-tree, regions
are nested, and so the ball of a node contains every probed query
below it. A query 𝑞is placed in the ball of layer1whose point is
nearest to its feature point. We call it theball of 𝑞, denoted as 𝑐(𝑞),
𝑐(𝑞)=arg min
𝑐′∈𝑄(1)
p∥𝜙(𝑞)−𝜙(𝑐′)∥2,(7)
which is found by descending from the root and skipping every
node whose ball is farther from 𝜙(𝑞) than the nearest point of layer
1found so far (Figure 3, right). A query whose feature point lies
outside the ball of 𝑐(𝑞) resembles no probed query. It still reads
the row of𝑐(𝑞), which our pooling method below takes from the
ancestors. Theballs Bare all nodes above the base layer (about
|𝑄p|/(𝑟− 1)in total) and every ball inBall-tree is augmented with
a table. The base layer, whose nodes are single queries, are only
there to form the regions and balls and is not kept. Once built, the
Ball-tree is static and not changed until it is rebuilt for a drifted
workload, so between rebuilds𝑐(𝑞)is a function of𝑞alone.
What Balls Give : layerℓhas|𝑄p|/𝑟ℓnodes (balls), and each of
them holds𝑟ℓprobed queries on average, so the balls of layer 1 are
the smallest, with∼|𝑄 p|/𝑟of them irrespective of what the number
of features is. Their tables are learned and pooled with those of their
parent balls (Section 3.5). If a ball has very few audits, it inherits
the rows of its ancestors and detaches from them as and when its
own audits arrive. By doing so, the resolution at which a query is

Raghav Mittal, Minghao Li, Nick Koudas, and Gautam Das
read is set by the audits themselves, which are finer in areas where
they are dense and coarser where they are sparse, andBall-tree
automatically decides which ball’s tables the query needs.
Proposition 1(Representativeness).Let 𝑄pbe an𝜀-sample of
the workloadW. Then every ball of the tree carries a share of W
within𝜀of its share of 𝑄p, and the region outside root’s ball, where
a query resembles no probed query, carries at most an 𝜀share of it.
Note that theBall-tree also works for a dynamic and drifting
workload. Specifically, when a new probed query enters 𝑄p, it is
promoted through the layers with probability1 /𝑟each, and is linked
to its nearest point above. When many queries fall outside the ball
of their node, the tree is rebuilt from𝑄 pand the tables from𝑄 a.
Why A Sampled Hierarchy : in principle, a quantile grid con-
structed over the hardness features would also work withLedger,
but its buckets multiply with every feature added. A kd-tree [ 12]
splits one feature at a time, so its cells are boxes set by the order
of the splits, and a query near a face of its box reads a cell that its
nearest probed queries do not share. Here the groups are nested by
construction, and as we have said, their number is set by 𝑟alone
whatever the number of features. A ball is set by the points it holds
and not by the axes. The hierarchy follows [ 22], where it is built
over the vectors themselves and, on range queries, keeps pruning
at dimensions where kd-trees and R-trees stop.
3.4 Maintaining TheBall-tree Under Drift
Remember theBall-tree is built once over the probed queries 𝑄p,
which is what makes 𝑐(𝑞) a fixed function of 𝑞. To maintain the
Ball-tree under drift, we perform two operations. Insert : a new
audited query enters the base layer and is promoted through the
layers with probability1 /𝑟each (one Bernoulli draw per layer [ 65]).
Correspondingly, it is linked to its nearest point of the layer above,
and the spheres of its parents node grow to include it. Delete : the
oldest audit beyond the window needs to be deleted. A node it owns
keeps its sphere until the next rebuild, and when the live points
of a layer fall below half the size it had at its last build, the layers
are rebuilt from the live points. A ‘monitor’reads this tree. For a
new batch, the monitor evaluates the share of the batch queries
whose feature points lie outside the sphere of their node. If a batch
exceeds1.5times that level it is flagged, and we perform audits on
a uniform sample of its queries after serving them. The audits join
𝑄aand the tree, and the oldest audits are asked to leave beyond a
predefined window. Then the tree is rebuilt from the live points.
3.5 Attaching Cost-Recall Tables ToBall-tree
Motivation : the benefit of constructing balls over the feature points
of the training dataset is that it tells us how the cost and recall of its
queries grow with price (e.g., beam width). InLedger, every query
of the training dataset that is audited (denoted 𝑄a) is searched at
the top price and replayed at every price 𝑝∈P , so its recall relative
to the top price (Section 2) and its cost at every price of the list are
known. For a ball 𝑐∈B with𝑚𝑐audits (the audited queries 𝑄a(𝑐)
in𝑐or below it), the raw tables are its mean recall ( ¯𝑅𝑐(𝑝)) and mean
cost ( ¯𝐶𝑐(𝑝)) at every price, which we simply denote as:¯𝑅𝑐(𝑝)=1
𝑚𝑐∑︁
𝑞∈𝑄 a(𝑐)rec(𝑞,𝑝),
¯𝐶𝑐(𝑝)=1
𝑚𝑐∑︁
𝑞∈𝑄 a(𝑐)cost(𝑞,𝑝).(8)
Note that in a stream the mean cost values additionally count
every query of the ball served at price 𝑝, irrespective of whether they
are audited or not, since cost is actually calculated for every search,
while recall cannot be known, and so it must wait for a full audit.
‘Learning’ The Tables : in theBall-tree, balls with few audits
have noisy and inaccurate tables. Further, in the online case, for
early queries in the stream, most balls have no tables at all, and so,
the tables must be learned. We do this in two steps. The first step
poolsthe tables down from the root node to the leaves. A ball’s own
row is weighted by its 𝑚𝑐audits. Its parent’s row counts as if it were
𝑚0more audits, for a given pseudo-count 𝑚0≥0. A ball with no
audits therefore only reads its parent’s row. A ball with 𝑚𝑐≫𝑚 0
audits reads its own. So 𝑚0sets how many audits a ball needs before
its own evidence outweighs its parent’s. At the root the pooled row
is the raw row, and at every other ball𝑐in a top-down order:
e𝑅𝑐=𝑚𝑐¯𝑅𝑐+𝑚 0e𝑅par(𝑐)
𝑚𝑐+𝑚 0,(9)
wheree𝑅𝑐is the pooled row. The cost tables are pooled in the same
way. We set 𝑚0=𝜎2/𝜏2, where𝜎2is the variance of one audited
recall value within a ball, and 𝜏2is the mean squared difference
between a ball’s true row and its parent’s true row. This ratio
sets the shrinkage weight of empirical Bayes, as in the James-Stein
estimator [ 27,54]. Both variances are measured from existing audits.
The pooled variance within the balls of a depth gives ˆ𝜎2. Over the
𝐽balls𝑐of that depth that hold an audit,
ˆ𝜏2=maxn
0,1
𝐽Í
𝑐 ¯𝑅𝑐−¯𝑅par(𝑐)2−1
𝐽Í
𝑐ˆ𝜎2 1/𝑚𝑐−1/𝑚 par(𝑐)o
averaged over the prices below 𝑝𝐺, with𝑚0capped at𝑚max. The
second step makes the pooled row concave (below) so the guarantee
of the batch greedy follows.
Making Rows Concave : allocating budgets based on marginal
gain needs rows in which every extra unit of effort buys less recall
than the one before it. A noisy row may break this. In Figure 5 the
step to price80buys0 .20recall per ms and the next step0 .67, so a
greedy stops at the poor step and never reaches the good one. We
fix it by raising the dented entry to the straight line between its
neighbors (0 .74to0.80), after which the gains become monotonic.
Such a row iscost-concave. The final rows (𝑅𝑐,b𝐶𝑐)of all balls are
theirtables, and a query𝑞reads the row of its ball𝑐(𝑞).
Figure 5: Lifting Dented Entry Makes Gains Nonincreasing
3.6 Tariff: The Cost-Recall Tradeoff
In our setting, note that cost and recall are inherently at odds,
since higher recall can only be bought at higher cost. To model this

Ledger: Learned Budget Allocation For Approximate Nearest Neighbor Search
tradeoff, we introduce atariff 𝜆≥0, which is measured in units of
recall per unit of cost, and fixes the rate at which one is exchanged
for the other. Under tariff 𝜆, a query𝑞is served at thetariffed price
𝑝𝜆(𝑞)=arg max
𝑝∈Pe𝑅𝑐(𝑞)(𝑝)−𝜆 b𝐶𝑐(𝑞)(𝑝)	
,(10)
with ties going to the lower price. The row e𝑅𝑐in Equation (10)is
the pooled row before the concave lift of Section 3.5, the row whose
error the online analysis bounds. The lifted row serves the batch
greedy alone. A higher tariff makes cost weigh more and moves
every ball to a lower price, which is how a budget is met (as we
shall shortly discuss). Based on the tariff, a ball whose cost-recall
growth has flattened stops at a cheap price and a ball whose row
is still rising keeps going, so every served query stops where its
marginal recall per unit of cost has dropped to 𝜆. Two properties of
the tariff carry the guarantees of the next two sections.
Lemma 1.For a set of tables, (a) predicted cost of every query
is nonincreasing in 𝜆, and (b) for any 𝜆≥ 0and any workload
W, allocations whose predicted cost does not exceed the tariff’s has
predicted recall no bigger than tariff’s [28].
4OnliLedger: The Online Solution
OnliLedgerserves each query of the stream at a tariffed price
(based on Equation (10)) and adjusts the tariff after every query so
that the spend tracks the budget rate. The tariff update strategy used
in this work is in the spirit of prior literature [ 10], which discusses
the concepts of random rewards and costs and per-query decision
errors. In the context of nearest neighbor search, we point out two
things: (a) in our setting, every query must be answered at least at
the base price, so there is no zero-cost action, which [ 10] assume,
and (b) the recall of each price is learned from audits paid from
the same budget. Sections 4.2 and 4.3 handle each, and Section 4.4
separates the approximation loss of the balls and the price list from
the overhead of learning the tables.
4.1 The Tariff Update
OnliLedgerinitializes the tariff 𝜆1∈ [0,𝜆max]on the training
dataset and, after serving 𝑞𝑡, takes a projected subgradient step on
the realized spend [10], which we simply write as
𝜆𝑡+1=min
𝜆max,max{0, 𝜆 𝑡+𝜂(spend 𝑡−𝑏)}	
,(11)
where spend𝑡is the spend of 𝑞𝑡, descent included (Definition 3).
The cap𝜆max≥1/(𝑏− ¯𝑓)bounds the tariff (Assumption 1). Over-
spending raises the tariff and moves later queries to lower prices.
4.2 The Base Price And The Reserve
Every query is served at least at the base price 𝑝1, and the tariff
prices only the upgrade above it. Recall and cost are measured
above the base price, as e𝑅𝑐(𝑝)−e𝑅𝑐(𝑝1)andb𝐶𝑐(𝑝)−b𝐶𝑐(𝑝1), which
makes𝑝1the zero-cost action of the upgrade and leaves the tar-
iffed price unchanged. As a safeguard, the search at the base price
stops before an expansion (of cost at most 𝑐ex) that could raise
the base spend 𝑐probe(𝑞)+cost(𝑞,𝑝 1)above a bound ¯𝑓, and the
query is then answered with the 𝑘nearest vectors visited. Under
Assumption 1 the cap never binds, so rec(𝑞,𝑝) andcost(𝑞,𝑝) al-
ways denote the uncapped search. Theresidual rate 𝜌=𝑏−𝛽 , with𝛽=E𝑞∼D[𝑐probe(𝑞)+cost(𝑞,𝑝 1)]the mean base spend and D
the distribution of the stream, from which its queries are drawn
independently, is the budget per query available for upgrades.
Assumption1 (Feasible Budget).Every base spend 𝑐probe(𝑞)+
cost(𝑞,𝑝 1)is at most ¯𝑓−𝑐 ex, and ¯𝑓<𝑏.
The assumption implies 𝛽≤ ¯𝑓, so𝜌≥𝑏− ¯𝑓>0, and that every
stream can be served in full at𝑝 1.
The Reserve Check : to keep the budget on every stream, not
only in expectation,OnliLedgerholds a reserve of ¯𝑓for every
query still to come. With 𝐵rem
𝑡=𝐵−Í
𝑠<𝑡spend𝑠, the search of 𝑞𝑡
always completes the base price 𝑝1, and above it starts an expansion
only if𝐵rem
𝑡−spend𝑡−𝑐ex≥(𝑇−𝑡) ¯𝑓(line 10 of Algorithm 2;
𝑐ex≤2𝑀when cost counts distance computations, and3 𝑀with
the 8-bit code test).
Proposition 2(Budget).Under Assumption 1, the total spend of
OnliLedgeris at most𝐵on every stream.
Example 2(Worked Tariff Example).Consider a price list with three
ef_search values 𝑝1<𝑝 2<𝑝 3, at which every query spends1,2and4units
(say, a unit is a thousand distance computations). A query in aneasyball
(E) has recall0 .90,0.94and0.95at these ef_search values, and a query in a
hardball (H) has recall values0 .50,0.80and0.90. The stream has 𝑇= 8
queries and a budget of 𝑏=1.5units per query ( 𝐵= 12, or 12k distance
computations). The step is𝜂=0.1, and the tariff starts at𝜆 1=0.26.
Query𝑡 1 2 3 4 5 6 7 8
Ball E H H H E E H E
Tariff𝜆𝑡0.26 0.21 0.26 0.31 0.26 0.21 0.16 0.21
Price𝑝𝑡𝑝1𝑝2𝑝2𝑝1𝑝1𝑝1𝑝2𝑝1
Spend 1 2 2 1 1 1 2 1
Using Equation 10, an easy query takes price 𝑝1at any tariff of0 .04or more,
since its upgrade to 𝑝2buys0.04recall for one unit. A hard query’s upgrade
to𝑝2buys0.30for one unit and its upgrade to 𝑝3buys0.10for two, so it
takes𝑝2at a tariff between0 .05and0.30, and𝑝1from0.30on. Query1is
easy and spends1, which is0 .5under the rate 𝑏, so Equation 11 lowers the
tariff by0.1·0.5=0.05. Queries2and3are hard and take 𝑝2. Each spends
0.5over the rate, and the tariff climbs to0 .31. The stream is now ahead of
its budget, so the tariff sends the third hard query in a row to 𝑝1. The easy
queries that follow bring the tariff down again, and the next hard query is
upgraded. The eight queries spend11of their budget of12and reach a total
recall of6.5. A fixed price (ef_search) for all eight queries would have used
𝑝1to keep cost within this budget, and its total recall would have been lower.
4.3 Audits And Tables
The tables start from the audited training queries 𝑄a. An audit
searches to 𝑝𝐺and records the expansions as a replay audit (Sec-
tion 3), which yields the recall and the cost at every price. Its spend
𝑐probe(𝑞)+cost(𝑞,𝑝 𝐺)is assumed at most a bound ¯𝑐aud, set from the
training dataset. Query 𝑞𝑡hasslackwhen 𝐵rem
𝑡−(𝑇−𝑡) ¯𝑓≥¯𝑐aud+𝑐ex,
where the𝑐excovers the one-expansion look-ahead of the reserve
check, and it is audited when it has slack and an independent coin
with probability 𝜃comes up heads. Both are decided before the
probe and depend only on the past, so every audit finishes within
the reserve and the audits of a ball are a uniform sample of that ball.
Every query with slack also records its cost cost(𝑞𝑡,𝑝)at every
price𝑝≤𝑝†, which updates b𝐶𝑐(the descent stays outside the row,
as in Equation (8)). A query without slack records nothing, since the

Raghav Mittal, Minghao Li, Nick Koudas, and Gautam Das
reserve may cut it where it is hard. An update re-pools and re-fits
only the rows on the path from the ball to the root, while the tree
itself is fixed.OnliLedgerevaluates Equation (10)on the pooled
rowse𝑅𝑐of Equation (9), not on the cost-concave lifts of Section 3.5,
for the reason given in Section 4.4. Algorithm 2 presents our overall
approach, where lines 3–4 decide the audit before the probe, line 6
sets the target price, lines 7–12 serve, where 𝑝𝑡is the highest price
whose search has completed, and lines 13–15 learn and re-price.
Algorithm 2OnliLedger
Require: price listP, pooled rows(e𝑅𝑐,b𝐶𝑐), budget𝐵=𝑏𝑇 , step𝜂, tariff
cap𝜆 max, audit rate𝜃, bounds ¯𝑓,𝑐ex,¯𝑐aud, tariff𝜆 1
1:𝐵rem←𝐵⊲remaining budget
2:for𝑡=1,...,𝑇do
3:𝑠𝑡←
𝐵rem−(𝑇−𝑡) ¯𝑓≥ ¯𝑐aud+𝑐ex
⊲slack
4:𝑎𝑡←𝑠𝑡·Bernoulli(𝜃)⊲audit coin, before probe
5:descend𝑞 𝑡;𝑐←𝑐(𝑞𝑡)⊲Sec. 3.1
6:𝑝†←𝑝𝐺if𝑎𝑡=1, else𝑝𝜆𝑡(𝑞𝑡)⊲target price
7:while𝑝†not reacheddo
8: if𝑎𝑡=0,𝑝1not reached, spend𝑡+𝑐ex>¯𝑓:break ⊲safeguard
9:if𝑝 1reached,𝐵rem−spend𝑡−𝑐ex<(𝑇−𝑡) ¯𝑓:break
10:expand next vertex ofSearch(𝑞 𝑡,𝑘,𝑝†)⊲cost≤𝑐 ex
11:end while
12:returnN 𝑘(𝑞𝑡,𝑝𝑡);𝐵rem←𝐵rem−spend𝑡
13:if𝑠 𝑡: update b𝐶𝑐withcost(𝑞 𝑡,𝑝),𝑝≤𝑝†⊲cost
14:if𝑎 𝑡=1: update e𝑅𝑐 ⊲replay audit
15:𝜆𝑡+1←min{𝜆 max,max{0,𝜆𝑡+𝜂(spend 𝑡−𝑏)}}
16:end for
4.4 Guarantees
Let𝑅★
𝑐(𝑝)=E[rec(𝑞,𝑝)|𝑐(𝑞)=𝑐] and𝐶★
𝑐(𝑝)=E[cost(𝑞,𝑝)|
𝑐(𝑞)=𝑐] be the true row of ball 𝑐,𝜓𝑐=P[𝑐(𝑞)=𝑐] its share of the
stream, and 𝜔𝑐=E[ 1−rec(𝑞,𝑝 𝐺)|𝑐(𝑞)=𝑐] the miss rate of 𝑝𝐺
in𝑐, so thatÍ
𝑐𝜓𝑐𝜔𝑐=¯𝜔. Regret is measured against the hindsight
optimum OPT, the largest total recall of any price assignment to
the realized stream within 𝐵, which pays the same descent cost
𝑐probe(𝑞)on every query asOnliLedger, since no policy can price
a query before probing it. Pricing a query from its ball rather than
from the query itself costs theresolution gap Δres≥0, the recall
per query that per-ball prices lose against per-query prices in the
fluid relaxation. It is zero when the queries of each ball share one
row, and does not grow as balls are refined. Thetable errors 𝜁𝑅
𝑐(𝑡)
and𝜁𝐶
𝑐(𝑡)bound, with probability at least1 −𝛿, how far the pooled
rowse𝑅𝑐andb𝐶𝑐of ball𝑐are from𝑅★
𝑐and𝐶★
𝑐when𝑞𝑡arrives. They
fall as𝑂(√︁
log(|B|𝐺𝑁/𝛿)/𝑚) in the number 𝑚of audits or cost
records of𝑐, with𝑁=|𝑄 a|+𝑇 , and𝜁𝑅
𝑐adds𝜔𝑐. They are stated
fore𝑅𝑐(the rowOnliLedgerprices on) since cost-concave lifts can
stay far from𝑅★
𝑐irrespective of audits.
Theorem 2(Regret).Let 𝑞1,...,𝑞𝑇be drawn i.i.d. from D, let
Assumption 1 hold, let 𝑄abe drawn fromDindependently of the
tree, and let𝜂=Θ(1/√
𝑇),𝜆 max≥1/(𝑏− ¯𝑓)and𝛿=1/𝑇. Then
E[OPT]−EÍ
𝑡rec(𝑞𝑡,𝑝𝑡)
≤𝑇Δ res+𝜃𝑇E[cost(𝑞,𝑝 𝐺)]/𝜌
+𝑂(√
𝑇)+2Í
𝑡E
𝜁𝑅
𝑐(𝑞𝑡)(𝑡)+𝜆𝑡𝜁𝐶
𝑐(𝑞𝑡)(𝑡)
.Corollary 1(Audit Rate).With 𝜓min=min𝑐:𝜓𝑐>0𝜓𝑐,𝜃=
min{ 1,(𝑇𝜓 min)−1/3}and𝑏≤ ¯𝑐aud, the regret of Theorem 2 is
e𝑂 (1+𝜆 max¯𝑐aud)𝑇2/3𝜓−1/3
min+𝑇Δ res+2𝑇 ¯𝜔.
The bound separates two kinds of loss. Theapproximation loss
𝑇Δres+2𝑇¯𝜔is set by the balls and price list, not byOnliLedger,
and is linear in 𝑇unless both gaps vanish. The rest is thelearning
overhead, which is sublinear, so the result bounds the overhead
above the approximation loss rather than giving sublinear regret
against OPT in general. With exact tables ( 𝜃=0,𝜁𝑅=𝜁𝐶=0) the
overhead reduces to the 𝑂(√
𝑇)of [10]. The𝑇2/3term is the cost of
learning recall online. At the horizons of Section 6 the 𝑂(√
𝑇)term
is of order of 𝑇, so our theorem is a statement of rates. The horizon
𝑇is known, as in [10], since reserve check and𝐵=𝑏𝑇use it.
5LedgerFor The Batch
Ledgersolves Problem 1 in three stages. First: it probes every
query of the batch, that is, serves it at the base price ( 𝑝1) and pauses
its walk there (Section 3.1). Second , it learns its tables from the
audited queries of the training dataset, as described in the previous
sections. Third , finally it spends the rest of the budget on resuming
the walks either exactly, greedily, or by using our anytime solution
(Section 5.1). Note that in the batched setting, the batch is known in
full, so the allocation can be solved at once rather than ‘tracking’it,
as we do for the online case.
The Budget Allocation : with the tables of theBall-tree known
exactly, the batch allocation can be mapped to an instance of the
multiple-choice knapsack problem [ 44,61]. Every query is allocated
exactly one price from the list, and the search costs at that price
must add up to at most the budget left after the probes and audits.
Ledger-brute : the simplest way is to try every assignment
of prices to queries and keep the best one whose predicted cost fits.
It is exact, but does not scale beyond a handful of queries.
Ledger-exact : when the rows are the true rows of the queries,
whose recalls are multiples of 1/k, the textbook dynamic program
solution solves the problem exactly in 𝑂(𝑚2𝐺𝑘) time [ 44]. This is
polynomial in m and G and pseudo-polynomial in k.
Ledger-greedy : the greedy rule starts every query at 𝑝1. It
repeatedly takes the query whose next price in the list buys the
most recall per unit of cost, applies that step, and stops when no
further step fits in the budget For a query in ball 𝑐at price𝑝𝑔, the
upgrademoves it to 𝑝𝑔+1, and itsmarginal gainis simply the recall
that step buys per unit of cost,
𝑅𝑐(𝑝𝑔+1)−𝑅𝑐(𝑝𝑔)
b𝐶𝑐(𝑝𝑔+1)−b𝐶𝑐(𝑝𝑔).(12)
Note that prices of equal predicted cost have equal recall on the
majorant, so the step between them is free and is taken together
with the next one, which basically keeps every gain defined. With
rows that are cost-concave and nondecreasing (as we have dis-
cussed), and assuming the values in them are known exactly, the
greedy is known to be within one upgrade of the optimum [ 44,61].
The greedy runs in 𝑂(𝑚𝐺log𝑚) time, and the searches then run in
increasing order of assigned price (Section 3). A search stops before
any expansion that could take the real spend of the batch above B,

Ledger: Learned Budget Allocation For Approximate Nearest Neighbor Search
and the query then answers with the k closest vectors found so far.
Any budget left goes to further upgrades in the same order.
Ledger-fptas : for any approximation factor 𝜀>0that a user
picks, the textbook FPTAS (fully polynomial-time approximation
scheme) solution [ 39,44,46] to the multiple-choice knapsack pro-
vides a budget allocation strategy within a factor1 −𝜀of the op-
timum in𝑂(𝑚2𝐺/𝜀) time. As such, the FPTAS solution for the
multiple-choice knapsack problem is well-known, and we point the
reader to prior literature for more details [39, 44, 46].
Proposition 3(Known Tables).Assume the rows of the tables of
theBall-tree are the true rows of the queries of the batch, and let
𝐵′be the budget left after the probes and the audits. ThenLedger-
exactreturns an optimal allocation of Problem 1 at budget 𝐵′,
Ledger-fptasone within a factor1 −𝜀of it, andLedger-greedy
one within one upgrade of it, based on known guarantees [ 44,46,61].
Note that these are the guarantees of the multiple-choice knap-
sack (Section 2).
5.1AnyLedger: Serving Batches Anytime
AnyLedgeris an adaptive budget allocator that monitors [ 34] the
whole batch under the budget. It looks at the current state of the
paused walks of queries, based on which it predicts what the next
price (i.e., a higher beam) would buy for this query. Based on this
prediction, it moves it up one price, and then reads the walk again,
and repeats, and thereby completes every query in one heap.
The State : thestate(𝑠) of a paused walk is based of seven fea-
tures that help predict whether the search can still be rewarding.
Table 1: State Features Of TheAnyLedgerWalk
State Definition Meaning
new answers # of the𝑘answers new since the price below still finding
shrink𝑑 𝑘over its value at𝑝 1 answers getting closer
frontier next candidate’s distance/𝑑 𝑘 close: more to find
staleness share of visits after the last answer found time without progress
LID [3, 47] mean𝑖<𝑘ln𝑑𝑘
𝑑𝑖−1intrinsic dimension
𝜖-hardness [15] # of visited vectors within1.1𝑑 𝑘 crowding
pool width𝑑 𝑝𝑗/𝑑𝑘 width of the beam’s pool
The Budget Predictor : for every audited query 𝑞′and price𝑝𝑗,
the replay of its audit gives its feature point, which we refer to its
‘state’ at𝑝𝑗and its row above 𝑝𝑗, which tells us the recall gained
and the cost paid to every higher price. A query 𝑞at price𝑝𝑗is
placed among them by rank. Every coordinate of its features and its
state is read as the fraction of audited values at 𝑝𝑗below it, so that
no coordinate dominates it, and its row is the mean row of the 𝜅
audited queries nearest to it in that rank space. The cost side is read
as a ratio, the mean ˆℓover those𝜅oflog(1+cost(𝑞′,𝑝ℎ))−log( 1+
cost(𝑞′,𝑝𝑗))which is the logarithm of the geometric mean of their
cost ratios. A ratio is used because a query that has cost less or
more than its neighbors so far tends to stay so in proportion. This is
applied to the cost the walk has actually spent ( 𝐶𝑗), which corrects
a query that turned out cheaper or dearer than its neighbors. Then,
the predicted cost at 𝑝ℎis simply computed as (1+𝐶𝑗)𝑒ˆℓ−1. The
predicted row is made nondecreasing over predicted cost (Figure 5).
Anytime Budget Allocation : remember that in theLedger,
every query is probed. The heap orders the queries by their best
ratio of the largest over ℎ>𝑗 of the predicted gain to 𝑝ℎover the
predicted cost to 𝑝ℎ. Then the procedure works as follows. First,(a) the query at the top moves up one price, (b) its state is read
again, (c) its row is predicted again, and then (d) it returns to the
heap. This repeats until no walk can move or the cut rule stops a
walk, which ends the batch. Our one step at a time approach lets
the walk’s own state confirm or deny a predicted gain before more
is spent on it. Every move is a resumption under the cut rule, so
the budget holds as forLedger-greedy.
Algorithm 3AnyLedger(W,𝐵)
Require: workloadW, budget𝐵, price listP, audited queries 𝑄aof the
training dataset, neighbors𝐾, bound𝑐 ex
1:probe every𝑞∈W;𝑗(𝑞)←1⊲Sec. 3.1
2:𝐻←{(𝑞, ˆ𝛾(𝑞))}𝑞∈W ⊲max-heap on best ratio
3:while𝐻≠∅do
4:𝑞←pop(𝐻);𝑝†←𝑝𝑗(𝑞)+1 ⊲one price up
5:resumeSearch(𝑞,𝑘,𝑝†)whileÍ
𝑞′∈Wspend(𝑞′)+𝑐 ex≤𝐵
6:if𝑝†not reached:break⊲cut rule
7:𝑗(𝑞)←𝑗(𝑞)+1
8:if𝑗(𝑞)<𝐺, candidates left: push(𝑞, ˆ𝛾(𝑞))⊲state re-read
9:end while
10:returnN 𝑘(𝑞,𝑝𝑗(𝑞))for𝑞∈W⊲cut walk: what it holds
5.2 Optimizations
Implemented: eight optimizations, besides the resumption and
the replay of Section 3, we have: (a) Cost updates : cost needs no
audit, so every served query updates the cost row of its table. (b)
Warm streams and batches : a stream after a batch starts from the
batch’s audits and tariff, and a batch after a stream from the stream’s.
(c)Learning while idle : between batches,Ledgeraudits queries of
the latest batch in the balls with the fewest audits, at no charge.
(d)Parallel audits : the audits are independent searches, run on all
cores. (e) Solvers in parallel : the knapsack solvers run the rows of
tables on all cores in the serial order (the allocation unchanged).
(f)8-bit code test : a candidate whose distance on the library’s 8-
bit scalar codes [ 24] clears the walk’s threshold by more than the
quantization bound is dropped without its exact distance, the deter-
ministic form of the cheap distance comparisons ofADSampling,
RaBitQandFinger[ 19,31,32], so every answer is unchanged and
a code distance is charged half a distance computation. (g) Restart :
AnyLedgermay search a query that has settled away from its
neighbors once more, at the base price from a random vertex of
an upper layer, and merge the answers into its paused walk, when
the predicted gain per cost of this restart beats the next price, in
the spirit of the restart policies of [ 43]. (h) Reuse : in the spirit of
Aker[ 57], every audited query’s top-price answer is cached under
the layer-one vertex its probe reached, and a new query pays one
distance per entry under its own vertex, takes the nearest, and seeds
its walk with that entry’s𝑘answers (charged from budget).
6 Experimental Evaluation
This section evaluatesLedger. In our study, we use distance com-
putations as a measure of budgets, and report recall against the
exact neighbors, so that our numbers are easy to compare with.
Ledgeris implemented on HNSW in C++ on FAISS and runs on an
Intel Core i7-13700H with 14 cores, 64 GB of memory and Ubuntu
26.04. We use the datasets of Table 2 and features described below.

Raghav Mittal, Minghao Li, Nick Koudas, and Gautam Das
Features : we remind the reader that the design ofLedgeris in-
herently feature-agnostic, and any of the heuristic features defined
in prior works [ 2,15,17,49,55,71,73] can be plugged in to our
framework. Nevertheless, based on calibrations performed on our
datasets, we present and use the features in Table 3 for our study.
TheBall-tree reads nine, and the predictor ofAnyLedgerreads
three more together with the seven state values of Section 5.1. Ta-
ble 2 lists our datasets, which differ in dimensionality and modality.
Table 2: Datasets
dataset𝑛 𝑑
DEEP-10M10796
SIFT-10M107128
SpaceV-10M107100
T2I-10M107200Table 3: Features (Last 3:AnyLedger)
feature definition what it captures
scale𝐷[𝑘′−1]radius to reach
spread𝐷[𝑘′−1]−𝐷[0]unevenness
median𝐷[⌊𝑘′/2⌋]where the bulk sits
LID [3, 47] mean𝑖ln𝐷[𝑘′−1]
𝐷[𝑖]−1intrinsic dimension
reach # vectors evaluated descent length
entry dist. entry point to𝑞remoteness
degree mean base degree of𝐷connectivity
RC [15, 36] ¯𝐷𝑞/𝐷[𝑘′−1]relative contrast
expansion [5, 15]𝐷 all[2𝑘′−1]/𝐷[𝑘′−1]expansion
𝜖-hardness [15] #𝐷 all≤1.1𝐷[𝑘′−1]crowding
in-degree mean base in-degree of𝐷hubness [59]
exact RC ¯𝑑𝑞/𝐷[𝑘′−1]relative contrast
𝐷: the𝑘′nearest of the layer vectors the descent evaluated, sorted;
𝐷all: all of them; ¯𝐷𝑞: their mean; ¯𝑑𝑞: RMS distance to the collection.
Workloads : adding Gaussian noise to seed vectors is the stan-
dard and most established way of generating vector workloads [ 6,7,
17,26,50,76]. In the spirit of prior literature, we pick a few vectors
as seeds, and every query of the workload is then one seed plus
noise. Our seeds are real queries, and we call themreference queries.
For a diverse query workload, our reference queries are the100real
queries with the lowest recall under plain search at ef= 40and the
100with the highest recall. Each workload has10 ,000queries in
total. Each query is adraw, i.e., a reference query picked uniformly
at random plus Gaussian noise. The noise has variance 𝜎2𝑠2/𝑑per
coordinate, where 𝑑= dimension and 𝑠= spread of reference queries
(their mean distance to their centroid), so its norm is about 𝜎𝑠. We
use𝜎of 10, 20, 30, 40 and 50%. The reference queries are split into
four folds of equal size. Each fold serves once as the test fold.
The test batch is every query drawn around the reference queries
of that fold. The training dataset is every query drawn around the
reference queries of the other three folds, so a test query never
shares its reference query with a training query. We useHNSW
under the Euclidean distance with 𝑀={ 16,32},efConstruction=
100and𝑘={ 10,50}, and the price list is ef∈{ 10,20,..., 300}, so
the base price is ef= 10. We set𝑟=8,𝑘′
min=8,𝑚max=50and
𝜅=300. If a price is below 𝑘, the search keeps 𝑘candidates from
the heap. Every batch is run at six budgets. The smallest is thebase
budget, the number of distance computations the plain search of
the library needs to serve every query of the batch at the base price,
rounded up to the next thousand. The other five add100,200,300,
400and500distance computations per query to it. Every variant of
theLedgerruns with the 8-bit code test of Section 5.2, in the batch
experiments also with its reuse andAnyLedgerwith its restart, and
a code distance counts half a distance computation in its budgets.
Baselines : we consider the following. (a) Plain is HNSW search
at the one ef whose cost on the training dataset fits the budget, what
a user withoutLedgerruns. (b) Best-fixed-ef is the best single ef
at each budget, chosen in hindsight on the test queries, an upperbound on the static setting. A query its budget does not reach
scores zero. (c) The target-based methods DARTH[ 17],LAET[ 49]
andQBAT[ 9] take a recall target, not a budget, and decide each
query alone. We sweep the target from0 .01to0.99in steps of0 .01
on the training dataset, keep the one whose spend there is the
closest to the budget from below, and report the recall the method
then reaches on the test batch, at matched budget spend . If its
spend on the test batch is above the budget, we step down to the
next lower target, so no reported value is over its budget. This is
the best such a method can do under a budget. All three are ported
to the same index and search under a beam of100candidates. A
method is reported only at the budgets that its lowest target fits on
the training dataset. (d) Ledger-greedy ,Ledger-exact(rounded
to10−3),Ledger-fptas with𝜀of0.1and of0.01, and AnyLedger
have been discussed earlier. (e) Brute-force is the exact program
on the true rows of the test queries, the most any allocation of these
prices can reach.
6.1 Results For Batched Workloads
Allocation Performance : Figure 6 evaluatesLedgeracross dif-
ferent workloads, and reports the average time per query against
recall. Notably, every budget is a point in Figure 6 along the curve
of each approach. Our results show that at equal budgetLedger-
greedybeats bothPlainandBest-fixed-efthat most practitioners
use, by about eight points of recall overBest-fixed-efon average.
AnyLedgeris above all three on every workload over the four folds,
and aboveLedger-greedyby1 .5points on average. The gain of
AnyLedgeroverLedger-greedyfalls as 𝜎grows. It is largest at
𝜎=10%, where the easy and the hard regions are sharpest, and at
𝜎=50%it is lower. The gain of every allocation overBest-fixed-
efstays about level across the noise levels, between seven and
ten points. In general, we are able to see thatAnyLedgerand the
otherLedger-based approaches offer significant gains over recall
target-based methods, due to their budget-aware nature.
Per-Query Recall : Figure 7 presents the spreads of the per-
query recall of every approach at our default settings, and Figure 8
the per-query gain overBest-fixed-efat the same budget. The
gains are pooled over the noise levels and the five budgets, with the
mean and its interval over the folds on every plot. Our results show
that the allocation does not buy high mean recall by starving hard
queries. Instead, the share of queries below half recall falls at every
step, from43%underBest-fixed-efto33%underLedger-greedy,
29%underAnyLedgerand22%underBrute-force. The fifth
percentile of the per-query recall rises with it, from0 .01underBest-
fixed-efto0 .05underLedger-greedyand0 .08underAnyLedger.
As𝜎grows, the boxes rise and widen, since the draws wander
off the hard spots, and the gap betweenAnyLedgerandLedger-
greedynarrows with them. Our results show that the gains over
existing baselines are significant, across multiple configurations
and heterogeneous datasets.
Comparison To Brute Force :Brute-forceperforms better
thanAnyLedgeron every workload, and stays above by about
six points of recall on average. This is because the rows are merely
estimates of cost-recall growth values with price, and a prediction
that is wrong can move a query one price too early or too late.
Time : our runs also report their serving time per query, which
is the allocation (the knapsack or the predictor) plus the probe and

Ledger: Learned Budget Allocation For Approximate Nearest Neighbor Search
0.1
0.050.2
DEEP-10MM16
DEEP-10MM32
SIFT-10MM16
SIFT-10MM32
SpaceV-10MM16
SpaceV-10MM32
T2I-10MM16
σ10%k10T2I-10MM32
0.1
0.050.2
 σ10%k50
0.1
0.050.2
 σ20%k10
0.1
0.050.2
 σ20%k50
0.1
0.050.2
 σ30%k10
0.1
0.050.2
 σ30%k50
0.1
0.050.2
 σ40%k10
0.1
0.050.2
 σ40%k50
0.1
0.050.2
 σ50%k10
.4 .60.1
0.050.2
.4 .6 .8
 .4 .6 .8
 .6 .8
 .2 .4 .6
recall@k
.4 .6 .8
 .2 .4 .6
 .2 .4 .6
σ50%k50average time per query (ms)
PLAIN BEST-FIXED-EF DARTH LAET QBAT LEDGER -GREEDY LEDGER -FPTAS ε=0.1 LEDGER -FPTAS ε=0.01 ANYLEDGER
Figure 6: Time Vs Recall; Every Budget Is A Point Along Each Approach’s Curve
0.00.51.0recall@10.54.44.52
.56.63.64
.63.69.75DEEP-10Mσ10%
.55.46.53
.59.68.68
.68.70.75DEEP-10Mσ50%
.56.50.54
.58.68.69
.68.71.76SIFT-10Mσ10%
.59.54.58
.62.73.73
.73.74.78SIFT-10Mσ50%
.52.38.49
.54.61.62
.61.66.76SpaceV-10Mσ10%
.56.35.52
.58.65.65
.65.67.76SpaceV-10Mσ50%
.47.22.39
.49.52.52
.52.55.63T2I-10Mσ10%
.44.23.37
.45.52.51
.52.52.61T2I-10Mσ50%
BEST-FIXED-EF DARTH LAET QBAT LEDGER-GREEDY LEDGER-FPTAS ε=0.1 LEDGER-FPTAS ε=0.01 ANYLEDGER BRUTE-FORCE
Figure 7: Per-Query Recall Spread At𝜎Of10%And50%,𝑀=16,𝑘=10,+300/Query
−0.50.00.5gain over Best-fixed-ef-0.11-0.03
+0.01+0.11
+0.11+0.11
+0.14+0.19DEEP-10M
-0.05-0.02
+0.01+0.12
+0.12+0.12
+0.14+0.19SIFT-10M
-0.04+0.00
+0.08+0.08
+0.08+0.11
+0.20SpaceV-10M
-0.08-0.00
+0.06+0.06
+0.06+0.07
+0.15T2I-10Mgain over  BEST-FIXED -EF
DARTH LAET QBAT LEDGER -GREEDY LEDGER -FPTAS  ε=0.1 LEDGER -FPTAS  ε=0.01 ANYLEDGER BRUTE -FORCE
Figure 8: Per-Query Gain OverBest-fixed-efAt Equal Budget, Pooled Over𝜎And The Five Budgets,𝑀=16,𝑘=10
the search. Every time is measured on one thread, andLedger-
exactandLedger-fptasalone run on eight. Our results indicatethatLedger-greedyreturns the allocation extremely fast with the

Raghav Mittal, Minghao Li, Nick Koudas, and Gautam Das
0.1
0.050.2
DEEP-10MM16
DEEP-10MM32
SIFT-10MM16
SIFT-10MM32
SpaceV-10MM16
SpaceV-10MM32
T2I-10MM16
σ10%k10T2I-10MM32
0.1
0.050.2
σ10%k50
0.1
0.050.2
σ20%k10
0.1
0.050.2
σ20%k50
0.1
0.050.2
σ30%k10
0.1
0.050.2
σ30%k50
0.1
0.050.2
σ40%k10
0.1
0.050.2
σ40%k50
0.1
0.050.2
σ50%k10
.4 .60.1
0.050.2
.4 .6
 .4 .6
 .6 .8
 .2 .4 .6
recall@k
.4 .6
 .2 .4
 .2 .4
σ50%k50average time per query (ms)
PLAIN BEST-FIXED-EF DARTH LAET QBAT ONLILEDGER  (cold) ONLILEDGER  (warm) LEDGER  (batch)
Figure 9: Time Against Recall On The Stream; Every Budget Rate Is A Point Along Each Approach’s Curve
tree and its tables, so its allocation adds little to the serving time.
AnyLedgeris slower per query asLedger-greedy, since it reads
every walk again after every move, and its predictions cost more
than its searches.
Ledger-exacttakes about0 .9milliseconds per query on eight
cores. The three solvers are the same framework at three price
points,Ledger-greedywhen the allocation must cost nothing,
Ledger-exactwhen the batch is worth an exact answer on its
tables,AnyLedgerwhen the walks’ own progress is worth reading.
All three improve on the fixed prices of the state of the art at equal
budget, and we leave the choice to the application. Our approaches
show huge improvements over the baselines while staying within
budget, and the extra time incurred is a small cost to pay for it. For
the same recallLedger-greedytherefore takes1 .4to2.1times the
time ofPlainat a larger ef on our datasets andAnyLedger3 .3
to4.1times. SoLedgerpays where a distance computation is the
expensive step, as in the settings of Section 1, and not where the
vectors sit in memory and time alone is counted.
6.2 Results For Online Workloads
Here the queries arrive one at a time in a random order, and
OnliLedgerserves them under a budget rate, which is simply set asthe budget per query of the batch experiments. It sets 𝜃=0.1𝑏/¯𝑐aud,
𝜆max=1/(𝑏− ¯𝑓)and𝜂=𝜆 max/(¯𝑐aud√
𝑇), with the bounds ¯𝑓and
¯𝑐audset from the training dataset and the rate. Every stream is
the test fold of a workload in a random order, about2 ,500queries,
and starts from the same training dataset as the batch run of that
fold.OnliLedgerruns warm, with its tables filled from the audited
queries of the training dataset (about7 ,500), and cold, with empty
tables (the tree, the bounds and the first tariff still come from the
training dataset).Ledgeron the same queries is the batch allocation
a stream can hope to match. Figure 9 shows the time-against-recall
view of the stream (every rate is a point). We see thatPlain,Best-
fixed-efand the target-based methods decide each query alone, so
a stream is the same as a batch to them, and their curves are the
batch runs on the same queries.OnliLedgeris the only method
that tracks a budget rate online. The warm stream starts from the
tables of the training dataset. The cold stream starts at the highest
price the rate affords for every query, since the root row holds the
only audits, and climbs as balls detach from the root one by one.
Figure 10 follows the recall of a stream as its queries arrive ( 𝜎=10%,
𝑀=16,𝑘=10).
Summary: (a) at equal budget every method ofLedgergains
overBest-fixed-ef,Ledger-greedyby about eight points of recall,

Ledger: Learned Budget Allocation For Approximate Nearest Neighbor Search
andAnyLedger, ahead on every workload, adds1 .5points over it,
(b) the gain ofAnyLedgeris largest where the workload is most
concentrated, (c) the state of the walk, read after every upgrade,
closes part of the gap toBrute-force, which stays well above
every method, (d) the allocation costs microseconds to a fraction
of a millisecond per query and the figures charge it, while in time
alonePlainstays ahead, and (e) every budgeted method holds its
budget, by the cut rule, where a target-based method’s spend is its
own.
0 1k 2k.58.60.62.64running recall@10DEEP-10M
0 1k 2k.62.64.66.68.70SIFT-10M
0 1k 2k.56.58.60.62SpaceV-10M
0 1k 2k.48.50.52T2I-10M
queries served
ONLILEDGER  (cold) ONLILEDGER  (warm) LEDGER  (batch)
Figure 10: Running Recall Along Streams At+300/Query
7 Related Work And Conclusion
Graph Indexes And Effort Tuning: proximity graphs rule over the
state-of-art in ANN search [ 30,40,53,67], and most if not all vector
databases expose the search beam as a per-query parameter of the
search call [24, 42, 66].Ledgertreats the index as a black box.
Adaptive Effort And Early Termination: queries differ in the ef-
fort they need, and every method that adapts it takes recall as the in-
putLaet[ 49] andTao[ 71] predict the remaining work,Darth[ 17],
Vader[ 16], andQuake[ 55] adapt effort to a target,ANNiE[ 68],
QASP[ 29] andSheaf[ 74] predict a query’s cost or recall curve, and
others bound the error [ 2,35,73] or repair a finished search [ 51].
All decide each query alone.Ledgerinverts the input: the budget
is given, recall is bought, and the saving on an easy query is spent
on a hard one. Top performing and latest works from the above list
constitute our baselines in this work.
Query Hardness And Budgeted Processing: hardness can be mea-
sured in many ways, including: offline by relative contrast [ 36],
expansion [ 5], local intrinsic dimensionality [ 3] and Steiner hard-
ness [ 15,69], and any of them can join the features of theBall-tree.
Spending a budget rather than reaching a target is old in information
retrieval [ 13,14,52,75]. In vector search a budget has traditionally
meant a per-query cap [ 11,60]. To our knowledge, no method in
vector search moves effortbetweenthe queries of the batch it serves
by their marginal recall gains under a hard budget. The same recipe
is known in web-search scheduling [ 37], recommender serving [ 41],
budgeted classification [ 38] and LLM inference [ 21], with indepen-
dent requests and nothing read from a running one.
Budgets, Learning And Anytime Algorithms: a budget with a knap-
sack behind it is old in databases, in index selection [ 18], approxi-
mate query processing [ 1], buffer allocation by marginal gain [ 56]
and load shedding [ 8], and theBall-tree is a novel learned structure
in works on learned indexes [ 45], with a model of recall against cost
in place of a fixed effort. The monitoring of anytime algorithms [ 62],
anytime nearest neighbor queries [ 20,70] and budget-limited ban-
dits [ 63] are ancestors ofAnyLedger. Online knapsacks and budget
pacing give the dual formOnliLedgeruses [10, 23].Conclusion And Future Work: this paper formally introduces
and addresses the problem of budgeted ANN search over a query
workload (streaming and batched), with the goal to maximize total
recall. Our key idea is to read the hardness of a query from the
sparse layer that its search at the base price passes, which we call its
probe, and to populate the tables ofBall-tree from it.Ledgeruses
these tables to quickly estimate cost-recall growth across prices,
and distributes the budget strategically across the workload. Our
future efforts will look at (a) dynamic indexes with insertions and
deletions, (b) scenarios where budgets and recall targets are traded
off on the fly, and (c) integration ofLedgerinto existing systems.
References
[1] Sameer Agarwal, Barzan Mozafari, Aurojit Panda, Henry Milner, Samuel Madden,
and Ion Stoica. 2013. BlinkDB: Queries with Bounded Errors and Bounded
Response Times on Very Large Data. InACM EuroSys. 29–42.
[2] Yousef Al-Jazzazi, Haya Diwan, Jinrui Gou, Cameron Musco, Christopher Musco,
and Torsten Suel. 2025. Distance Adaptive Beam Search for Provably Accurate
Graph-Based Nearest Neighbor Search. InNeurIPS. 110958–110987.
[3]Laurent Amsaleg, Oussama Chelly, Teddy Furon, Stéphane Girard, Michael E.
Houle, Ken-ichi Kawarabayashi, and Michael Nett. 2015. Estimating Local In-
trinsic Dimensionality. InACM SIGKDD. 29–38.
[4]Martin Aumüller, Erik Bernhardsson, and Alexander Faithfull. 2020. ANN-
Benchmarks: A benchmarking tool for approximate nearest neighbor algorithms.
Information Systems87 (2020), 101374.
[5]Martin Aumüller and Matteo Ceccarello. 2019. The Role of Local Intrinsic
Dimensionality in Benchmarking Nearest Neighbor Search. InSISAP. 113–127.
[6]Ilias Azizi, Karima Echihabi, and Themis Palpanas. 2023. ELPIS: Graph-Based
Similarity Search for Scalable Data Science.PVLDB16, 6 (2023), 1548–1559.
[7]Ilias Azizi, Karima Echihabi, and Themis Palpanas. 2025. Graph-Based Vector
Search: An Experimental Evaluation of the State-of-the-Art.PACMMOD3, 1
(2025), 43:1–43:31.
[8]Brian Babcock, Mayur Datar, and Rajeev Motwani. 2004. Load Shedding for
Aggregation Queries over Data Streams. InIEEE ICDE. 350–361.
[9]Jonghyun Bae, Tae Jun Ham, Alan Li, Supawit Chockchowwat, and Yannis
Papakonstantinou. 2026. QBAT: Model-based Query Budget Autotuner for
Clustering-based Approximate Nearest Neighbor Search.PVLDB19, 11 (2026),
3091–3104.
[10] Santiago R. Balseiro, Haihao Lu, and Vahab Mirrokni. 2023. The Best of Many
Worlds: Dual Mirror Descent for Online Allocation Problems.Operations Research
71, 1 (2023), 101–119.
[11] Dmitry Baranchuk, Dmitry Persiyanov, Anton Sinitsin, and Artem Babenko.
2019. Learning to Route in Similarity Graphs. InICML. 475–484.
[12] Jon Louis Bentley. 1975. Multidimensional binary search trees used for associative
searching.Commun. ACM18, 9 (1975), 509–517.
[13] Daniele Broccolo, Craig Macdonald, Salvatore Orlando, Iadh Ounis, Raffaele
Perego, Fabrizio Silvestri, and Nicola Tonellotto. 2013. Load-Sensitive Selective
Pruning for Distributed Search. InACM CIKM. 379–388.
[14] B. Barla Cambazoglu, Hugo Zaragoza, Olivier Chapelle, Jiang Chen, Ciya Liao,
Zhaohui Zheng, and Jon Degenhardt. 2010. Early Exit Optimizations for Additive
Machine Learned Ranking Systems. InACM WSDM. 411–420.
[15] Matteo Ceccarello, Alexandra Levchenko, Ioana Ileana, and Themis Palpanas.
2025. Evaluating and Generating Query Workloads for High Dimensional Vector
Similarity Search. InACM SIGKDD. 5299–5310.
[16] Manos Chatzakis, Duo Lu, Helena Caminal, Yannis Chronis, Fatma Özcan, Yannis
Papakonstantinou, Timofey Asyrkin, Sebastian Infante Murguia, Itai Rosenblatt,
and Themis Palpanas. 2026. VADER: Filtered Vector Search with Declarative
Recall.PVLDB20, 3 (2026), 927–940.
[17] Manos Chatzakis, Yannis Papakonstantinou, and Themis Palpanas. 2025. DARTH:
Declarative Recall Through Early Termination for Approximate Nearest Neighbor
Search.PACMMOD3, 4 (2025), 242:1–242:26.
[18] Surajit Chaudhuri and Vivek R. Narasayya. 1997. An Efficient, Cost-Driven Index
Selection Tool for Microsoft SQL Server. InVLDB. 146–155.
[19] Patrick H. Chen, Wei-Cheng Chang, Jyun-Yu Jiang, Hsiang-Fu Yu, Inderjit S.
Dhillon, and Cho-Jui Hsieh. 2023. FINGER: Fast Inference for Graph-based
Approximate Nearest Neighbor Search. InWWW. 3225–3235.
[20] Paolo Ciaccia and Marco Patella. 2000. PAC Nearest Neighbor Queries: Approx-
imate and Controlled Search in High-Dimensional and Metric Spaces. InIEEE
ICDE. 244–255.
[21] Mehul Damani, Idan Shenfeld, Andi Peng, Andreea Bobu, and Jacob Andreas.
2025. Learning How Hard to Think: Input-Adaptive Allocation of LM Computa-
tion. InICLR.

Raghav Mittal, Minghao Li, Nick Koudas, and Gautam Das
[22] Mohsen Dehghankar, Abolfazl Asudeh, Raghav Mittal, Suraj Shetiya, and Gautam
Das. 2026. Random-Access Ranked Retrieval and Similarity Search. InACM
SIGKDD. 791–802.
[23] Nikhil R. Devanur and Thomas P. Hayes. 2009. The Adwords Problem: Online
Keyword Matching with Budgeted Bidders under Random Permutations. InACM
EC. 71–78.
[24] Matthijs Douze, Alexandr Guzhva, Chengqi Deng, Jeff Johnson, Gergely Szilvasy,
Pierre-Emmanuel Mazaré, Maria Lomeli, Lucas Hosseini, and Hervé Jégou. 2026.
The Faiss Library.IEEE Transactions on Big Data12, 2 (2026), 346–361.
[25] R. M. Dudley. 1979. Balls in R𝑘Do Not Cut All Subsets of 𝑘+2Points.Advances
in Mathematics31, 3 (1979), 306–308.
[26] Karima Echihabi, Panagiota Fatourou, Kostas Zoumpatianos, Themis Palpanas,
and Houda Benbrahim. 2022. Hercules Against Data Series Similarity Search.
PVLDB15, 10 (2022), 2005–2018.
[27] Bradley Efron and Carl Morris. 1973. Stein’s Estimation Rule and Its Competitors—
An Empirical Bayes Approach.J. Amer. Statist. Assoc.68, 341 (1973), 117–130.
[28] Hugh Everett, III. 1963. Generalized Lagrange Multiplier Method for Solving
Problems of Optimum Allocation of Resources.Operations Research11, 3 (1963),
399–417.
[29] Hakan Ferhatosmanoglu, Kushal Kumar, Tal Wagner, and Andy Warfield. 2027.
QASP: Query-Adaptive Robust Vector Search Policy. InIEEE ICDE. To appear.
[30] Cong Fu, Chao Xiang, Changxu Wang, and Deng Cai. 2019. Fast approximate
nearest neighbor search with the navigating spreading-out graph.PVLDB12, 5
(2019), 461–474.
[31] Jianyang Gao and Cheng Long. 2023. High-Dimensional Approximate Nearest
Neighbor Search: with Reliable and Efficient Distance Comparison Operations.
PACMMOD1, 2 (2023), 137:1–137:27.
[32] Jianyang Gao and Cheng Long. 2024. RaBitQ: Quantizing High-Dimensional
Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor
Search.PACMMOD2, 3 (2024), 167:1–167:27.
[33] Michael R. Garey and David S. Johnson. 1979.Computers and Intractability: A
Guide to the Theory of NP-Completeness. W. H. Freeman.
[34] Eric A. Hansen and Shlomo Zilberstein. 2001. Monitoring and Control of Anytime
Algorithms: A Dynamic Programming Approach.Artificial Intelligence126, 1–2
(2001), 139–157.
[35] Shuang Hao, Xinxin Li, and Wei Zhang. 2026. Recall-Aware Early Termination
in Approximate Nearest Neighbor Search. InACM SIGKDD. 1578–1589.
[36] Junfeng He, Sanjiv Kumar, and Shih-Fu Chang. 2012. On the Difficulty of Nearest
Neighbor Search. InICML. 41–48.
[37] Yuxiong He, Sameh Elnikety, James R. Larus, and Chenyu Yan. 2012. Zeta:
Scheduling Interactive Services with Partial Execution. InACM SoCC. 12:1–
12:14.
[38] Gao Huang, Danlu Chen, Tianhong Li, Felix Wu, Laurens van der Maaten, and
Kilian Q. Weinberger. 2018. Multi-Scale Dense Networks for Resource Efficient
Image Classification. InICLR.
[39] Oscar H. Ibarra and Chul E. Kim. 1975. Fast Approximation Algorithms for the
Knapsack and Sum of Subset Problems.J. ACM22, 4 (1975), 463–468.
[40] Suhas Jayaram Subramanya, Devvrit, Harsha Vardhan Simhadri, Ravishankar
Krishnaswamy, and Rohan Kadekodi. 2019. DiskANN: Fast Accurate Billion-point
Nearest Neighbor Search on a Single Node. InNeurIPS. 13748–13758.
[41] Biye Jiang, Pengye Zhang, Rihan Chen, Binding Dai, Xinchen Luo, Yin Yang,
Guan Wang, Guorui Zhou, Xiaoqiang Zhu, and Kun Gai. 2020. DCAF: A Dynamic
Computation Allocation Framework for Online Serving System. InDLP-KDD
Workshop.
[42] Andrew Kane. 2024. pgvector: Open-source Vector Similarity Search for Postgres.
https://github.com/pgvector/pgvector.
[43] Henry Kautz, Eric Horvitz, Yongshao Ruan, Carla Gomes, and Bart Selman. 2002.
Dynamic Restart Policies. InAAAI. 674–681.
[44] Hans Kellerer, Ulrich Pferschy, and David Pisinger. 2004.Knapsack Problems.
Springer.
[45] Tim Kraska, Alex Beutel, Ed H. Chi, Jeffrey Dean, and Neoklis Polyzotis. 2018.
The Case for Learned Index Structures. InACM SIGMOD. 489–504.
[46] Eugene L. Lawler. 1979. Fast approximation algorithms for knapsack problems.
Mathematics of Operations Research4, 4 (1979), 339–356.
[47] Elizaveta Levina and Peter J. Bickel. 2004. Maximum Likelihood Estimation of
Intrinsic Dimension. InNeurIPS. 777–784.
[48] Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir
Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim
Rocktäschel, Sebastian Riedel, and Douwe Kiela. 2020. Retrieval-Augmented
Generation for Knowledge-Intensive NLP Tasks. InNeurIPS. 9459–9474.
[49] Conglong Li, Minjia Zhang, David G. Andersen, and Yuxiong He. 2020. Im-
proving Approximate Nearest Neighbor Search through Learned Adaptive Early
Termination. InACM SIGMOD. 2539–2554.
[50] Minghao Li, Nick Koudas, and Raghav Mittal. 2026. REWEAVE: Online Learning
for Workload-Adaptive HNSW Indexes.arXiv preprint arXiv:2611.16060(2026).
[51] Minghao Li, Raghav Mittal, Sanjivni Rana, Suraj Shetiya, Gautam Das, and Nick
Koudas. 2026. Graph-Based Nearest-Neighbor Search with Recall GuaranteesUsing Graph Spanners.arXiv preprint arXiv:2607.02338(2026).
[52] Joel Mackenzie, Matthias Petri, and Alistair Moffat. 2022. Anytime Ranking on
Document-Ordered Indexes.ACM Transactions on Information Systems40, 1
(2022), 13:1–13:32.
[53] Yury A. Malkov and Dmitry A. Yashunin. 2020. Efficient and Robust Approximate
Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs.IEEE
Transactions on Pattern Analysis and Machine Intelligence42, 4 (2020), 824–836.
[54] Andrew McCallum, Ronald Rosenfeld, Tom M. Mitchell, and Andrew Y. Ng. 1998.
Improving Text Classification by Shrinkage in a Hierarchy of Classes. InICML.
359–367.
[55] Jason Mohoney, Devesh Sarda, Mengze Tang, Shihabur Rahman Chowdhury,
Anil Pacaci, Ihab F. Ilyas, Theodoros Rekatsinas, and Shivaram Venkataraman.
2025. Quake: Adaptive Indexing for Vector Search. InUSENIX OSDI. 153–169.
[56] Raymond T. Ng, Christos Faloutsos, and Timos K. Sellis. 1991. Flexible Buffer
Allocation Based on Marginal Gains. InACM SIGMOD. 387–396.
[57] Sukjoon Oh, Minki Kang, Dohyun Kim, Baotong Lu, Jing Liu, Qianxi Zhang, Qi
Chen, and Youjip Won. 2026. Aker: Density-Aware Approximate Caching for
Vector Search.PVLDB19, 10 (2026), 2727–2740.
[58] Liana Patel, Peter Kraft, Carlos Guestrin, and Matei Zaharia. 2024. ACORN: Per-
formant and Predicate-Agnostic Search Over Vector Embeddings and Structured
Data.PACMMOD2, 3 (2024), 120:1–120:27.
[59] Miloš Radovanović, Alexandros Nanopoulos, and Mirjana Ivanović. 2010. Hubs
in Space: Popular Nearest Neighbors in High-Dimensional Data.Journal of
Machine Learning Research11, 86 (2010), 2487–2531.
[60] Parikshit Ram, Dongryeol Lee, and Alexander G. Gray. 2012. Nearest-Neighbor
Search on a Time Budget via Max-Margin Trees. InSIAM SDM. 1011–1022.
[61] Prabhakant Sinha and Andris A. Zoltners. 1979. The Multiple-Choice Knapsack
Problem.Operations Research27, 3 (1979), 503–515.
[62] Justin Svegliato, Kyle Hollins Wray, and Shlomo Zilberstein. 2018. Meta-Level
Control of Anytime Algorithms with Online Performance Prediction. InIJCAI.
1499–1505.
[63] Long Tran-Thanh, Archie Chapman, Alex Rogers, and Nicholas R. Jennings. 2012.
Knapsack Based Optimal Policies for Budget-Limited Multi-Armed Bandits. In
AAAI. 1134–1140.
[64] V. N. Vapnik and A. Ya. Chervonenkis. 1971. On the Uniform Convergence of
Relative Frequencies of Events to Their Probabilities.Theory of Probability and
Its Applications16, 2 (1971), 264–280.
[65] Jeffrey S. Vitter. 1985. Random Sampling with a Reservoir.ACM Trans. Math.
Software11, 1 (1985), 37–57.
[66] Jianguo Wang, Xiaomeng Yi, Rentong Guo, Hai Jin, Peng Xu, Shengjun Li, Xi-
angyu Wang, Xiangzhou Guo, Chengming Li, Xiaohai Xu, Kun Yu, Yuxing Yuan,
Yinghao Zou, Jiquan Long, Yudong Cai, Zhenxiang Li, Zhifeng Zhang, Yihua
Mo, Jun Gu, Ruiyi Jiang, Yi Wei, and Charles Xie. 2021. Milvus: A Purpose-Built
Vector Data Management System. InACM SIGMOD. 2614–2627.
[67] Mengzhao Wang, Xiaoliang Xu, Qiang Yue, and Yuxiang Wang. 2021. A Com-
prehensive Survey and Experimental Comparison of Graph-Based Approximate
Nearest Neighbor Search.PVLDB14, 11 (2021), 1964–1978.
[68] Zeyu Wang, Manos Chatzakis, Qitong Wang, Themis Palpanas, Peng Wang, and
Wei Wang. 2026. ANNiE: A Learned Query Cost Estimator for Graph-Based
Approximate Nearest Neighbor Search.PVLDB19, 11 (2026), 3820–3833.
[69] Zeyu Wang, Qitong Wang, Xiaoxing Cheng, Peng Wang, Themis Palpanas, and
Wei Wang. 2024. Steiner-Hardness: A Query Hardness Measure for Graph-Based
ANN Indexes.PVLDB17, 13 (2024), 4668–4682.
[70] Weijia Xu, Daniel P. Miranker, Rui Mao, and Smriti R. Ramakrishnan. 2008.
Anytime K-Nearest Neighbor Search for Database Applications. InSISAP. 139–
148.
[71] Kaixiang Yang, Hongya Wang, Bo Xu, Wei Wang, Yingyuan Xiao, Ming Du, and
Junfeng Zhou. 2021. Tao: A Learning Framework for Adaptive Nearest Neighbor
Search using Static Features Only.arXiv preprint arXiv:2110.00696(2021).
[72] Chao Zhang and Renée J. Miller. 2026. Distribution-Aware Exploration for
Adaptive HNSW Search.PACMMOD4, 1 (2026), 25:1–25:27.
[73] Zili Zhang, Chao Jin, Linpeng Tang, Xuanzhe Liu, and Xin Jin. 2023. Fast,
Approximate Vector Queries on Very Large Unstructured Datasets. InUSENIX
NSDI. 995–1011.
[74] Dongfang Zhao. 2026. SHEAF: Self-profiled Hardness Estimation from Answer-
set Flux for Predicting Query Hardness in Graph-based ANN Search.arXiv
preprint arXiv:2607.12229(2026).
[75] Shlomo Zilberstein. 1996. Using Anytime Algorithms in Intelligent Systems.AI
Magazine17, 3 (1996), 73–83.
[76] Kostas Zoumpatianos, Yin Lou, Ioana Ileana, Themis Palpanas, and Johannes
Gehrke. 2018. Generating data series query workloads.The VLDB Journal27, 6
(2018), 823–846.