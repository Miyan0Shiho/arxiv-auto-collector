# CompassRAG: Navigating Multi-Turn GraphRAG with Dynamic Evidence Memory and Retrieval

**Authors**: Yucan Guo, Saiping Guan, Miao Su, Long Bai, Zhongni Hou, Yufei Zhang, Xiaolong Jin, Jiafeng Guo, Xueqi Cheng

**Published**: 2026-12-09 13:47:08

**PDF URL**: [https://arxiv.org/pdf/2612.14996v1](https://arxiv.org/pdf/2612.14996v1)

## Abstract
Graph Retrieval-Augmented Generation (GraphRAG) facilitates multi-hop reasoning by exploiting relational structures among entities and passages. Recent advances in agentic RAG highlight the benefits of iterative retrieval and reasoning, motivating the extension of GraphRAG to multi-turn settings. However, existing multi-turn GraphRAG methods face two limitations: evidence from earlier turns is often left implicit in the reasoning context, and graph retrieval adapts weakly to evolving evidence needs across turns. To address these limitations, we introduce CompassRAG, a multi-turn GraphRAG framework with dynamic evidence memory and retrieval. CompassRAG maintains a Dynamic Evidence Graph (DEG) that records answer-relevant facts as source-linked triples, providing an explicit and traceable working memory across turns. For retrieval, it constructs a query-aware relation graph over the corpus, conditioning edge weights on the current query and leveraging the DEG to guide subsequent evidence acquisition. Experiments on three multi-hop question answering benchmarks demonstrate that CompassRAG consistently outperforms existing baselines. Further analysis shows that dynamic evidence memory compresses retrieval history without compromising reasoning, while dynamic retrieval improves evidence acquisition.

## Full Text


<!-- PDF content starts -->

CompassRAG: Navigating Multi-Turn GraphRAG with Dynamic Evidence
Memory and Retrieval
Yucan Guo1,2,3, Saiping Guan1,2,3†, Miao Su1,2,3, Long Bai1,2,3, Zhongni Hou4,
Yufei Zhang4,Xiaolong Jin1,2,3†,Jiafeng Guo1,2,3,Xueqi Cheng1,2,3,
1State Key Laboratory of AI Safety
2Institute of Computing Technology, Chinese Academy of Sciences
3School of Computer Science and Technology, University of Chinese Academy of Sciences
4Meituan
{guoyucan23z, guansaiping, jinxiaolong}@ict.ac.cn
Abstract
Graph Retrieval-Augmented Generation
(GraphRAG) facilitates multi-hop reasoning by
exploiting relational structures among entities
and passages. Recent advances in agentic
RAG highlight the benefits of iterative retrieval
and reasoning, motivating the extension of
GraphRAG to multi-turn settings. However, ex-
isting multi-turn GraphRAG methods face two
limitations: evidence from earlier turns is often
left implicit in the reasoning context, and graph
retrieval adapts weakly to evolving evidence
needs across turns. To address these limita-
tions, we introduce CompassRAG, a multi-turn
GraphRAG framework with dynamic evidence
memory and retrieval. CompassRAG main-
tains a Dynamic Evidence Graph (DEG) that
records answer-relevant facts as source-linked
triples, providing an explicit and traceable
working memory across turns. For retrieval,
it constructs a query-aware relation graph
over the corpus, conditioning edge weights on
the current query and leveraging the DEG to
guide subsequent evidence acquisition. Experi-
ments on three multi-hop question answering
benchmarks demonstrate that CompassRAG
consistently outperforms existing baselines.
Further analysis shows that dynamic evidence
memory compresses retrieval history without
compromising reasoning, while dynamic
retrieval improves evidence acquisition.1
1 Introduction
Retrieval-Augmented Generation (RAG) has be-
come a widely adopted paradigm for grounding
Large Language Models (LLMs) with external
knowledge (Lewis et al., 2020; Gao et al., 2023).
By providing LLMs with relevant external evidence
at inference time, RAG can reduce hallucinations
and improve the factuality and knowledge cover-
age of generated responses (Huang et al., 2025;
†Corresponding authors.
1The code is publicly available athttps://github.com/
YucanGuo/CompassRAG.Augenstein et al., 2024). However, conventional
retrieval largely treats retrieved passages as inde-
pendent pieces of evidence, making it difficult to
capture relational dependencies that span multiple
passages. Graph Retrieval-Augmented Generation
(GraphRAG) addresses this limitation by explicitly
modeling relations among entities and passages, en-
abling structured retrieval and multi-hop reasoning
over interconnected evidence (Edge et al., 2024a;
Gutiérrez et al., 2024). Recent GraphRAG systems
have demonstrated the effectiveness of graph-based
retrieval for knowledge-intensive Question Answer-
ing (QA) (Gutiérrez et al., 2025; Wu et al., 2026).
In parallel, recent advances in agentic RAG have
demonstrated the benefits of iterative interaction
with external knowledge (Jin et al., 2025; Song
et al., 2025). Instead of relying on a single retrieval
step, an agent can repeatedly reason over available
evidence, identify missing information, formulate
new queries, and retrieve additional knowledge. In
the context of GraphRAG, multi-turn reasoning has
recently been explored along two main directions.
Reinforcement Learning (RL)-based approaches
train LLMs to acquire multi-turn reasoning and
retrieval policies, enabling autonomous query gen-
eration and graph retrieval through dedicated pol-
icy optimization (Luo et al., 2025; Yu et al., 2026).
Learning-free approaches (Gutiérrez et al., 2024,
2025), on the other hand, obtain multi-turn behav-
ior without additional policy training by coupling
GraphRAG methods with existing iterative reason-
ing frameworks (Yao et al., 2023; Trivedi et al.,
2023).
Despite these advances, the evidence manage-
ment and retrieval mechanisms underlying multi-
turn GraphRAG remain comparatively underex-
plored. ❶Evidence discovered in earlier turns
is often left implicit and unstructured in the LLM
reasoning context. Although retrieved passages
can be carried across turns, the intermediate facts
established during reasoning are not explicitly rep-
1
arXiv:2612.14996v1  [cs.CL]  9 Dec 2026

resented, making it difficult to selectively retain
useful evidence, trace conclusions back to their
sources, and avoid accumulating redundant or irrel-
evant context. ❷Existing graph retrieval mecha-
nisms are not well suited to iterative evidence acqui-
sition across turns. While the agent may formulate
different queries across turns, existing GraphRAG
methods typically use propagation strengths that
are largely static. Consequently, the retriever may
repeatedly favor broadly relevant graph connec-
tions instead of adapting its exploration toward the
evidence currently being sought.
To address these limitations, we presentCom-
passRAG, a framework that serves as a compass
for navigating multi-turn GraphRAG with dynamic
evidence memory and retrieval. CompassRAG
maintains a Dynamic Evidence Graph (DEG) as an
explicit evidence memory that organizes answer-
relevant facts as source-linked triples and incremen-
tally consolidates them through evidence-update
operations across reasoning turns. To control con-
text growth during multi-turn reasoning, we intro-
duce memory folding strategies that progressively
replace raw retrieval observations with compact
evidence representations, reducing dependence on
the full retrieval history. CompassRAG further em-
ploys a query-aware graph retrieval mechanism,
where edge weights are conditioned on the current
query to adapt graph propagation to the evolving
reasoning objective. The retrieved candidates are
further refined using the current DEG, encouraging
the acquisition of complementary evidence across
turns. Together, these components form an itera-
tive loop in which the reasoner updates its evidence
memory, formulates the next query, retrieves new
evidence, and incorporates it into the DEG. Our
contributions are summarized as follows:
•We introduce CompassRAG, a multi-turn
GraphRAG framework centered on a Dynamic
Evidence Graph (DEG) that explicitly maintains
answer-relevant facts together with their support-
ing sources across reasoning turns.
•We propose a query-aware graph retrieval mech-
anism that adapts graph propagation to the evolv-
ing retrieval objective through query-conditioned
edge weighting, enabling more targeted evidence
acquisition across turns.
•Experiments on three standard multi-hop QA
benchmarks demonstrate that CompassRAG con-
sistently outperforms existing GraphRAG andmulti-turn RAG methods.
2 Related Work
2.1 Graph Retrieval-Augmented Generation
RAG grounds LLM generation in external evi-
dence, but flat passage retrieval struggles to cap-
ture cross-passage dependencies. GraphRAG ad-
dresses this limitation by organizing corpus knowl-
edge into explicit structures (Han et al., 2024;
Peng et al., 2025; Zhang et al., 2025). Existing
GraphRAG methods broadly follow two represen-
tative paradigms. Hierarchical methods organize
corpus knowledge at multiple levels of abstraction
through clustering or community detection (Sarthi
et al., 2024; Edge et al., 2024a,b). Another in-
creasingly prominent line organizes passages and
their relational facts into fine-grained graphs and
uses graph algorithms for retrieval (Gutiérrez et al.,
2024; Guo et al., 2025; Gutiérrez et al., 2025).
HippoRAG (Gutiérrez et al., 2024) first employs
Personalized PageRank (PPR) to propagate rele-
vance over an extracted relational graph for multi-
hop retrieval, while HippoRAG 2 (Gutiérrez et al.,
2025) extends graph propagation to passage nodes.
Recent work improves this PPR-based retrieval
from the perspective of graph construction. Lin-
earRAG (Zhuang et al., 2026) removes explicit
relations and constructs a lightweight entity-based
tri-graph, whereas MemGraphRAG (Wu et al.,
2026) employs memory-based multi-agent graph
construction to resolve conflicting facts. QAFD-
RAG (Zhou et al., 2026) introduces query-aware
flow diffusion through query–entity edge weight-
ing. Despite these advances, most existing methods
use relations primarily for graph connectivity, ig-
noring their semantic relevance to the query during
propagation.
2.2 Agentic Retrieval-Augmented Generation
Agentic RAG extends conventional retrieval into
an iterative process that interleaves LLM reasoning,
query formulation, and evidence retrieval (Singh
et al., 2025; Zhang et al., 2026). Learning-based
methods learn such interaction behaviors through
RL algorithms, often using compact open-source
LLMs to acquire multi-turn reasoning and retrieval
policies (Jin et al., 2025; Song et al., 2025). Rep-
resentative works such as Search-R1 (Jin et al.,
2025) and R1-Searcher (Song et al., 2025) train
LLMs to jointly learn reasoning and search be-
haviors, while Graph-R1 (Luo et al., 2025) and
2

Question Q
Observation 𝒪0
DEG Update
DEG Update
Final AnswerMemory Folding
Memory Folding
Reasoner LLMReasoner LLM
Query -Aware 
Graph RetrievalQuery -Aware 
Graph Retrieval
Observation 𝒪t
 Observation 𝒪t
CompassRAG Workflow Dynamic Evidence Memory
Query -Aware Graph RetrievalDEG Update Memory Folding
Turn 1 Turn t
weak medium heavy w/o𝒪i-1
(length)
 all
passages
all
passages
evidence
passages
evidence
passagesevidence
sentences
evidence
sentences
remove 
all
remove 
all
Δ2 Δt-1Δi
Δi
Δi
Corpus Relation 
Structure
Query -Conditioned 
PropagationDEG -Frontier Reranking Query -Aware Relation Graph
Query -Conditioned
Edge Weights
wqfact
wqsyn
wqepwqfact
wqsyn
wqepFrontier EntitiesFrontier Entities
PPR 
Scores
...0.32
0.61
0.73
0.39
...0.32
0.61
0.73
0.39
Reranked 
Scores
...0.40
0.92
0.73
0.49
...0.40
0.92
0.73
0.49
Reranked 
Scores
...0.40
0.92
0.73
0.49
frontier 
coverage......
Turn 2
Turn 2
Query qFigure 1: Overview of CompassRAG. The left panel illustrates the multi-turn workflow of CompassRAG.Dynamic
Evidence Memorymaintains source-grounded evidence across turns, whileQuery-Aware Graph Retrievaladapts
graph propagation to the current query.
GraphRAG-R1 (Yu et al., 2026) extend policy op-
timization to GraphRAG. These methods improve
agentic RAG by explicitly optimizing how LLMs
reason and formulate queries, but require dedicated
policy training. In parallel, learning-free meth-
ods directly leverage the reasoning capabilities of
strong LLMs and conduct agentic RAG through
inference-time reasoning and retrieval interleaving,
without additional policy optimization (Yao et al.,
2023; Trivedi et al., 2023; Li et al., 2025). Existing
GraphRAG retrievers (Gutiérrez et al., 2024, 2025;
Wu et al., 2026) can similarly be incorporated into
such iterative reasoning frameworks to perform re-
peated graph retrieval across turns. However, both
paradigms typically carry accumulated evidence as
raw observations and reasoning text, leaving inter-
mediate facts implicit and difficult to organize or
trace to their supporting sources.
3 CompassRAG
This section presents the technical design of Com-
passRAG. §3.1 provides a framework overview
of the multi-turn inference loop. §3.2 describes
dynamic evidence memory, and §3.3 introduces
query-aware graph retrieval.
3.1 Framework Overview
As illustrated in Figure 1, CompassRAG couples
dynamic evidence memory with query-aware graph
retrieval in a multi-turn reasoning loop. Givena question Q, CompassRAG maintains a query-
specific Dynamic Evidence Graph (DEG) Mtthat
records the evidence established up to turn t. Infer-
ence starts from an empty DEG, and query-aware
graph retrieval first retrieves an initial observation
O0using the original question. At each subsequent
turn, the reasoner LLM incorporates new source-
grounded facts into the DEG through evidence up-
dates ∆tand either produces the final answer or
formulates a focused retrieval query qt. Query-
aware graph retrieval then uses qttogether with
the current DEG Mtto acquire the next observa-
tionOt, after which previously processed retrieval
context is folded according to the accumulated evi-
dence. This process is repeated until the answer is
produced or the retrieval budget is reached.
3.2 Dynamic Evidence Memory
To preserve established evidence without retaining
the entire retrieval history, CompassRAG maintains
a DEG as a query-specific memory that records
source-grounded facts. The DEG is incrementally
updated with new observations, while memory fold-
ing progressively replaces processed passage text
with structured evidence retained in the DEG.
3.2.1 DEG Update
We represent the evidence accumulated up to turn
tas a query-specific DEG
Mt= (Vent
t∪ Vdoc
t,Erel
t),(1)
3

where Vent
tcontains entity nodes, Vdoc
tcontains
source-passage pointers, and each edge e=
(s, r, o)∈ Erel
trepresents a directed subject–
relation–object fact from entity sto entity owith
relation r. Each evidence edge is associated with its
supporting passage d∈ Vdoc
t, explicitly recording
which retrieved passage supports the fact.
At turn t, the reasoner LLM jointly considers the
question Q, the current DEG Mt−1, and the folded
reasoning context containing the latest retrieved
passages Ot−1, and then produces two types of
evidence updates:
∆t= ∆add
t∪∆merge
t,(2)
where
∆add
t={(s, r, o, d)|d∈ O t−1, d|= (s, r, o),
(s, r, o)is useful forQ}.(3)
∆add
tadds source-grounded facts extracted from
the latest retrieved passages, while ∆merge
t merges
entity aliases by retaining one canonical entity
and redirecting the edges of its alias to that en-
tity. These updates are applied to Mt−1to obtain
Mt. Only facts grounded in the latest retrieved pas-
sages are admitted, ensuring that every retained fact
remains explicitly linked to its supporting source.
The DEG is then carried forward together with the
reasoning history, while the amount of previously
retrieved passage text retained in that history is
controlled by the memory-folding mechanisms.
3.2.2 Memory Folding
As evidence accumulates in the DEG, retaining all
previously retrieved passages becomes increasingly
redundant. We therefore use memory folding to
replace processed retrieval history with compact
evidence representations. We call a retrieved pas-
sage a cited passage if it supports at least one fact
added to the DEG. After processing observation
Oi, the set of cited passages is
Si={d∈ O i| ∃(s, r, o, d)∈∆ i+1}.(4)
Memory folding is applied only after Oihas been
fully processed, so newly retrieved passages are
always available in full during the current reasoning
turn. To control context growth at different levels,
we introduce three folding strategies, namely weak,
medium, and heavy folding.
Weak Folding.Weak folding removes passages
that contribute no evidence to the DEG and retains
cited passages in full:
Fold weak(Oi) ={(d,Pass(d))|d∈ S i}.(5)Medium Folding.Medium folding further re-
duces each cited passage to sentences that mention
entities or relations recorded in the current DEG.
The folded observation is
Fold medium (Oi) ={(d,X i(d))|d∈ S i},(6)
where Xi(d)denotes the DEG-relevant sentences
retained from cited passaged:
Xi(d) ={x∈Sent(d)|m(x,M i+1) = 1},(7)
andm(x,M i+1)indicates whether sentence x
mentions a DEG entity or relation.
Heavy Folding.Heavy folding removes all pre-
viously retrieved passage text and retains only the
DEG and a lightweight retrieval trace recording
how many retrieved passages contribute evidence
to the DEG.
Across all three variants, only the latest DEG
state is retained, progressively shifting the reason-
ing context from raw retrieval history toward struc-
tured evidence memory.
3.3 Query-Aware Graph Retrieval
Given a retrieval query, CompassRAG first instan-
tiates a query-aware relation graph with query-
conditioned edge weights, and then performs PPR
over the resulting graph to retrieve candidate pas-
sages, which are further refined using the current
DEG through frontier-based reranking.
3.3.1 Query-Aware Relation Graph
Following prior GraphRAG methods (Gutiérrez
et al., 2024, 2025), we adopt OpenIE to extract
facts from corpus passages and construct a corpus
relation structureR= (V,E)offline:
V=Vent∪ Vpass,
E=Efact∪ Esyn∪ Eep,(8)
where VentandVpassdenote entity and passage
nodes, respectively. Each extracted fact f=
(s, r, o) induces a fact edge in Efactbetween entities
sando, with fretained as its semantic represen-
tation. Esynconnects semantically similar entities,
andEeplinks entities to passages they occur.
For each retrieval query q, CompassRAG instan-
tiates a query-aware relation graph
Gq= (V,E,W q),
Wq={wfact
q, wsyn
q, wep
q},(9)
where Wqassigns query-conditioned propagation
strengths to the three edge types.
4

3.3.2 Query-Conditioned Propagation
We next specify edge weights in Wqand perform
PPR over the resulting graph. Each fact edge f=
(s, r, o) is weighted by the semantic relevance of
the complete fact to the query:
wfact
q(f) = sim(q, f),(10)
where sim(q, x) denotes the nonnegative cosine
similarity between the embeddings of qandx. Con-
ditioning on the complete fact allows both its re-
lation semantics and entity context to influence
propagation strength.
Entity–passage edges are similarly weighted by
query–passage relevance:
wep
q(v, d) = sim(q, d).(11)
To place synonym edges on the same query-
dependent relevance scale as neighboring fact
edges, we first compute the mean fact-edge weight
incident to each entity:
µq(v) =⎧
⎪⎨
⎪⎩1
|Efact(v)|∑︂
e∈Efact(v)wfact
q(e),|Efact(v)|>0
0,otherwise,
(12)
whereEfact(v)is the set of fact edges connected to
entityv. A synonym edge(u, v)is then assigned
wsyn
q(u, v) =µq(u) +µ q(v)
2,(13)
so that its propagation strength adapts to the query-
dependent relevance of its local neighborhood.
With these query-conditioned edge weights, we
construct the PPR restart distribution following
prior work (Gutiérrez et al., 2025) by combining
fact-induced entity seeds with dense passage seeds:
ρq=sent
q+ηspass
q,(14)
where sent
qassigns relevance from the top query-
relevant facts to their endpoint entities, spass
qcon-
tains normalized dense passage scores, and η
weights passage seeds. The query–fact and query–
passage similarities in Eqs. (10) and(11) reuse the
underlying relevance scores used to construct these
restart seeds, introducing no additional embedding-
based similarity computation. Query-aware PPR
then computes the node relevance scores:
pq= (1−γ)ρq+γP⊤
qpq,(15)
where Pqis the row-normalized transition matrix
induced by Wqandγis the damping factor. Thus,the current query determines not only where propa-
gation restarts through ρq, but also how relevance
propagates across the graph through the query-
conditioned transition matrix Pq. Passage nodes
are ranked by their resulting PPR relevance scores.
3.3.3 DEG-Frontier Reranking
At turn t, query-aware PPR over Gqtassigns a rele-
vance score pqt(d)to each candidate passage d. We
then use the DEG to favor passages that extend the
most recently established evidence. The frontier
coverage of candidate passagedis
ct(d) =|Ft∩Ent(d)|
max(1,|F t|),(16)
where Ftcontains the subject and object entities
from the latest non-empty DEG update, and Ent(d)
contains the corpus entities linked to d. The PPR
passage score is then adjusted by
˜︁pt(d) =p qt(d)×{︄
1, d∈ Dcited
t
1 +λc t(d), d /∈ Dcited
t,(17)
whereDcited
t contains all source passages the DEG
has already cited, and λcontrols the strength of
DEG guidance. Cited passages receive no boost,
while uncited passages connected to the current
evidence frontier move upward in the ranking. The
topKpassages under ˜︁ptform the next observation.
Additional method and theoretical details are
provided in Appendix A.
4 Experiments
4.1 Experimental Setting
Evaluation Datasets.Following previous
works (Gutiérrez et al., 2024, 2025), we conduct
experiments on three multi-hop QA benchmarks:
MuSiQue (Trivedi et al., 2022), 2WikiMultiHopQA
(2Wiki) (Ho et al., 2020), and HotpotQA (Yang
et al., 2018). We evaluate QA performance us-
ing Exact Match (EM) and F1, retrieval perfor-
mance using Recall (R) and Complete Recall (CR),
and DEG quality using accuracy- and faithfulness-
based metrics.
Baselines.We compare against both single-
turn and multi-turn methods. For single-turn
comparison, we include two non-graph base-
lines: Direct Inference and Vanilla RAG (Lewis
et al., 2020), and compare with representative
GraphRAG methods, including RAPTOR (Sarthi
et al., 2024), MS-GraphRAG (Edge et al.,
2024a), HippoRAG (Gutiérrez et al., 2024),
5

Table 1: Performance comparison between CompassRAG and the baselines.Bolddenotes the best result, and
underlined values denote the second-best result. Weak, Medium, and Heavy denote the three memory-folding
variants. Some baseline results are taken from the published results of HippoRAG 2 (Gutiérrez et al., 2025).
MethodMuSiQue 2Wiki HotpotQA Average
EM F1 EM F1 EM F1 EM F1
Single-Turn Methods
Non-Graph Methods
Direct Inference 17.60 26.10 36.50 42.80 37.00 47.30 30.37 38.73
Vanilla RAG 34.70 45.70 57.50 61.50 62.80 75.30 51.67 60.83
GraphRAG Methods
RAPTOR 20.70 28.90 47.30 52.10 56.80 69.50 41.60 50.17
MS-GraphRAG 27.30 38.50 51.40 58.60 55.20 68.60 44.63 55.23
HippoRAG 26.20 35.10 65.00 71.80 52.60 63.50 47.93 56.80
HippoRAG 2 37.20 48.60 65.00 71.00 62.70 75.50 54.97 65.03
LinearRAG 30.10 39.79 59.70 66.27 53.60 65.95 47.80 57.34
QAFD-RAG 36.80 48.40 64.80 71.85 60.40 73.33 54.00 64.53
MemGraphRAG 40.40 51.22 64.70 72.19 61.70 74.14 55.60 65.85
Multi-Turn Methods
RL-based Methods
R1-Searcher 29.30 37.60 41.70 49.00 46.60 56.70 39.20 47.77
Search-R1 32.00 40.80 51.80 58.90 51.00 62.00 44.93 53.90
GraphRAG-R1 11.42 20.20 29.61 38.32 28.40 39.40 23.14 32.64
Learning-Free Methods
HippoRAG 2 + IRCoT 41.40 53.82 70.20 79.56 59.10 72.41 56.90 68.60
MemGraphRAG + IRCoT 43.80 55.06 70.30 79.44 58.70 72.08 57.60 68.86
HippoRAG 2 + Search-R1 34.70 47.22 71.50 80.04 56.10 70.01 54.10 65.76
MemGraphRAG + Search-R1 34.80 47.62 71.80 80.25 56.20 70.03 54.27 65.97
CompassRAG (Weak) 46.30 57.45 72.90 80.78 62.60 75.91 60.60 71.38
CompassRAG (Medium) 46.20 57.58 72.80 80.54 63.20 76.56 60.73 71.56
CompassRAG (Heavy) 45.90 57.72 73.20 81.32 63.20 76.46 60.77 71.83
HippoRAG 2 (Gutiérrez et al., 2025), Linear-
RAG (Zhuang et al., 2026), QAFD-RAG (Zhou
et al., 2026), and MemGraphRAG (Wu et al.,
2026). For multi-turn comparison, we include the
RL-based search agents R1-Searcher (Song et al.,
2025), Search-R1 (Jin et al., 2025), and GraphRAG-
R1 (Yu et al., 2026). We further evaluate graph
retrievers under two representative multi-turn in-
teraction frameworks, IRCoT (Trivedi et al., 2023)
and Search-R1 (Jin et al., 2025), by pairing each
framework with HippoRAG 2 and MemGraphRAG.
In these combinations, Search-R1 refers only to its
multi-turn interaction framework rather than its re-
leased policy LLMs.
Implementation Details.For CompassRAG and
other learning-free baselines, we use Llama-3.3-
70B-Instruct (Grattafiori et al., 2024) for OpenIE
and reasoning, while RL-based baselines use their
released Qwen2.5-7B (Yang et al., 2025) policy
LLMs. Search-R1 framework combinations use
Llama-3.3-70B-Instruct for consistency with the
other learning-free methods. We use NV-Embed-
v2 (Lee et al., 2025) as the embedding model. Allmulti-turn methods are allowed up to five inter-
action rounds, with five passages returned per re-
trieval request. Additional implementation details
are provided in Appendix B.
4.2 Main Results
The main experimental results are presented in Ta-
ble 1, and we have the following observations.
CompassRAG consistently outperforms all
single-turn and multi-turn baselines.The best
CompassRAG variant achieves the highest average
performance across the three benchmarks, surpass-
ing the strongest baseline by 3.17 EM points and
2.97 F1 points. The improvements are also consis-
tent across three benchmarks, demonstrating the
effectiveness of CompassRAG for multi-hop QA.
Multi-turn interaction does not uniformly im-
prove GraphRAG retrievers.Both multi-turn
interaction frameworks improve HippoRAG 2 and
MemGraphRAG on 2Wiki but degrade them on
HotpotQA, while only IRCoT yields consistent av-
erage gains in both EM and F1. The performance
differences are therefore related to both the interac-
6

Table 2: Ablation results of CompassRAG.
Method FoldingMuSiQue 2Wiki HotpotQA Average
EM F1 EM F1 EM F1 EM F1
CompassRAG Heavy 45.90 57.72 73.20 81.32 63.20 76.46 60.77 71.83
Evidence Memory Ablations
w/omemory folding None46.40 57.7972.50 80.64 62.90 76.17 60.60 71.53
w/oDEG-frontier rerankingWeak 45.40 56.50 72.10 79.90 62.60 75.83 60.03 70.74
Medium 45.50 56.52 72.50 80.43 63.30 76.8160.43 71.25
Heavy 45.30 56.84 73.10 81.19 62.80 76.06 60.40 71.36
w/oDEG – 45.00 57.69 71.60 80.03 61.70 74.85 59.43 70.86
Retrieval and Reasoning Ablations
w/omulti-turn – 37.50 48.29 68.00 74.7663.5076.20 56.33 66.42
w/omulti-turn & rel. weight. – 37.20 48.38 67.60 74.57 62.50 75.69 55.77 66.21
w/omulti-turn & syn. adapt. – 37.00 47.85 66.30 72.98 63.00 76.13 55.43 65.65
Table 3: Generalization of the CompassRAG multi-turn framework across retrieval backbones.
Retrieval BackboneMuSiQue 2Wiki HotpotQA Average
EM F1 EM F1 EM F1 EM F1
HippoRAG 2 44.90 57.3573.7081.57 61.80 75.10 60.13 71.34
MemGraphRAG 45.10 57.44 73.00 81.63 62.50 75.76 60.20 71.61
QAFD-RAG 43.80 55.84 73.5081.8561.20 74.75 59.50 70.81
Query-Aware Graph Retrieval (Ours) 45.90 57.72 73.20 81.32 63.20 76.46 60.77 71.83
tion framework and the question, which we further
analyze from a retrieval perspective in §4.4.
CompassRAG remains robust under increas-
ingly aggressive memory folding.The weak,
medium, and heavy variants achieve comparable
performance, even though heavy folding removes
all raw passage text. This suggests that the DEG
preserves the evidence most relevant to subsequent
reasoning, substantially reducing the need to retain
previously retrieved passage text.
4.3 Ablation Study
We conduct ablation studies to examine the con-
tributions of evidence memory and query-aware
graph retrieval, with results reported in Table 2.
Evidence Memory.Removing memory folding
yields comparable performance despite retaining
all passages, indicating that CompassRAG can
compress retrieval history with minimal loss. Re-
moving DEG-frontier reranking degrades average
performance across all folding variants, showing
the benefit of DEG-guided retrieval. Removing
DEG further reduces performance even with raw
retrieval history retained, suggesting that DEG fa-
cilitates reasoning beyond context compression.
Retrieval and Reasoning.We conduct retrieval-
specific ablations in the single-turn setting to iso-
late the effects of retrieval mechanisms from queryformulation and evolving evidence states in multi-
turn reasoning. Removing multi-turn reasoning
causes the largest performance drop, particularly
on MuSiQue and 2Wiki, while having little impact
on HotpotQA. Notably, the single-turn variant still
outperforms HippoRAG 2 and MemGraphRAG,
while removing query-aware retrieval reduces it
to HippoRAG 2 with a 1.39-point drop in average
F1, demonstrating the benefit of our retrieval de-
sign. We further ablate relation-aware fact weight-
ing (rel. weight.) by replacing fact relevance with
query–entity similarity, and synonym adaptation
(syn. adapt.) by reverting synonym edges to static
entity similarity as in HippoRAG 2. Both abla-
tions reduce average EM and F1, validating the
two weighting mechanisms.
4.4 Detailed Analysis
Retrieval Backbone Generalization.We integrate
HippoRAG 2, MemGraphRAG, and QAFD-RAG
into CompassRAG by replacing only the retrieval
backbone while retaining the reasoning workflow,
DEG, frontier reranking, and heavy folding. As
shown in Table 3, all three backbones improve sub-
stantially over their standalone single-turn coun-
terparts, with HippoRAG 2 and MemGraphRAG
also surpassing their IRCoT-based variants by 3.23
and 2.60 EM points, respectively. These results
7

Table 4: Budget-controlled retrieval comparison between single-turn and multi-turn retrieval.
MethodMuSiQue 2Wiki HotpotQA
R@10 CR@10 R@15 CR@15 R@10 CR@10 R@15 CR@15 R@10 CR@10 R@15 CR@15
Single-Turn 80.88 58.80 84.58 64.80 96.15 90.30 96.80 91.8098.50 97.10 98.85 97.80
Multi-Turn84.91 65.60 86.48 68.90 99.58 98.80 99.62 98.9098.30 96.80 98.35 96.90
Relative Gain (%)+4.98 +11.56 +2.25 +6.33 +3.57 +9.41 +2.91 +7.73 -0.20 -0.31 -0.51 -0.92
Figure 2: Folded-to-raw token ratios (left) and DEG
quality (right) across datasets.
demonstrate the generalizability of our multi-turn
framework across retrieval backbones.
Memory Folding Analysis.We measure the ef-
fect of memory folding using the token-length ra-
tio between each folded historical observation and
its raw counterpart. As shown in the left panel
of Figure 2, this ratio decreases consistently from
weak to medium and heavy folding across all three
benchmarks, with heavy folding reducing histor-
ical observations to only about 5% of their origi-
nal length while preserving comparable QA perfor-
mance. This reduction also translates into substan-
tial end-to-end inference token savings, reaching
37.95% for four-turn interactions under heavy fold-
ing. Detailed results across folding variants and
reasoning turns are provided in Appendix C.1.
DEG Quality Analysis.We assess DEG accu-
racy through Answer Coverage and Source Preci-
sion/Recall against gold answers and supporting
passages, and faithfulness through Source/Answer
Consistency with cited passages and final predic-
tions. As shown in the right panel of Figure 2,
both accuracy and faithfulness remain consistently
strong across datasets, with 2Wiki showing the
strongest overall quality and MuSiQue exhibiting
relatively lower evidence coverage.
Multi-Turn Retrieval Analysis.As shown in Fig-
ure 3, multi-turn retrieval improves both Recall (R)
and Complete Recall (CR) across datasets, with
CR gains of 23.4% and 14.1% on MuSiQue and
2Wiki, respectively. By contrast, HotpotQA al-
Figure 3: Retrieval performance across datasets.
ready achieves high initial coverage, and the re-
dundant passages induced by multi-turn interaction
may even hurt the QA performance. To isolate
these benefits from larger passage budgets, we com-
pare single-turn and multi-turn retrieval using the
same retriever under matched budgets. As shown
in Table 4, multi-turn retrieval still improves R and
CR on MuSiQue and 2Wiki despite often retrieving
fewer passages, while yielding slightly lower recall
on HotpotQA due to its already high initial cover-
age. This trend aligns with the proportion of ques-
tions requiring at least three gold passages, which
is48.2% for MuSiQue, 23.5% for 2Wiki, and 0%
for HotpotQA, suggesting that iterative retrieval
is particularly effective at recovering missing ev-
idence rather than simply increasing the passage
budget. Further analysis by the number of gold
supporting passages is provided in Appendix C.3.
5 Conclusions
In this work, we introduced CompassRAG, a “com-
pass” for multi-turn GraphRAG that tracks evi-
dence and guides retrieval. CompassRAG main-
tains a DEG as an explicit, source-aware working
memory, while its query-aware relation graph con-
ditions propagation on the evolving retrieval objec-
tive, allowing the retriever to prioritize edges that
are relevant to the evidence currently being sought.
Experiments on three multi-hop QA benchmarks
demonstrate that CompassRAG consistently out-
performs existing baselines while reducing reliance
on raw retrieval history, providing an effective and
traceable multi-turn GraphRAG solution.
8

Limitations
Like existing GraphRAG methods, CompassRAG
relies on the quality of the underlying graph for ef-
fective evidence acquisition. Although our experi-
ments with different retrieval backbones employing
distinct graph construction strategies demonstrate
the generalizability of CompassRAG, retrieval per-
formance may still be affected by the quality of
extracted knowledge. In particular, using less capa-
ble LLMs for OpenIE may introduce incomplete
or inaccurate facts into the graph, affecting subse-
quent graph-based retrieval. Another limitation is
that CompassRAG adopts a learning-free paradigm,
leveraging the inherent reasoning capabilities of
LLMs without additional policy training. While
this design avoids the need for dedicated training,
we have not explored how dynamic evidence mem-
ory and query-aware graph retrieval can benefit
from explicit policy optimization. Integrating these
mechanisms with reinforcement learning to jointly
optimize evidence management, query formulation,
and retrieval decisions represents a promising di-
rection for future research.
References
Isabelle Augenstein, Timothy Baldwin, Meeyoung Cha,
Tanmoy Chakraborty, Giovanni Luca Ciampaglia,
David Corney, Renee DiResta, Emilio Ferrara, Scott
Hale, Alon Halevy, Eduard Hovy, Heng Ji, Filippo
Menczer, Ruben Miguez, Preslav Nakov, Dietram
Scheufele, Shivam Sharma, and Giovanni Zagni.
2024. Factuality challenges in the era of large lan-
guage models and opportunities for fact-checking.
Nature Machine Intelligence, 6(8):852–863.
Darren Edge, Ha Trinh, Newman Cheng, Joshua
Bradley, Alex Chao, Apurva Mody, Steven Truitt,
Dasha Metropolitansky, Robert Osazuwa Ness, and
Jonathan Larson. 2024a. From local to global: A
graph rag approach to query-focused summarization.
arXiv preprint arXiv:2404.16130.
Darren Edge, Ha Trinh, and Jonathan Larson. 2024b.
Lazygraphrag: Setting a new standard for quality and
cost. Microsoft Research Blog.
Yunfan Gao, Yun Xiong, Xinyu Gao, Kangxiang Jia,
Jinliu Pan, Yuxi Bi, Yixin Dai, Jiawei Sun, Haofen
Wang, and Haofen Wang. 2023. Retrieval-augmented
generation for large language models: A survey.
arXiv preprint arXiv:2312.10997, 2(1).
Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri,
Abhinav Pandey, Abhishek Kadian, Ahmad Al-
Dahle, Aiesha Letman, Akhil Mathur, Alan Schel-
ten, Alex Vaughan, Amy Yang, Angela Fan, AnirudhGoyal, Anthony Hartshorn, Aobo Yang, Archi Mi-
tra, Archie Sravankumar, Artem Korenev, Arthur
Hinsvark, and 542 others. 2024. The llama 3 herd of
models.arXiv preprint arXiv:2407.21783.
Zirui Guo, Lianghao Xia, Yanhua Yu, Tu Ao, and Chao
Huang. 2025. LightRAG: Simple and fast retrieval-
augmented generation. InFindings of the Associa-
tion for Computational Linguistics: EMNLP 2025,
pages 10746–10761, Suzhou, China. Association for
Computational Linguistics.
Bernal Jiménez Gutiérrez, Yiheng Shu, Yu Gu, Michi-
hiro Yasunaga, and Yu Su. 2024. Hipporag: neu-
robiologically inspired long-term memory for large
language models. InProceedings of the 38th Interna-
tional Conference on Neural Information Processing
Systems, pages 59532–59569.
Bernal Jiménez Gutiérrez, Yiheng Shu, Weijian Qi,
Sizhe Zhou, and Yu Su. 2025. From RAG to memory:
Non-parametric continual learning for large language
models. InForty-second International Conference
on Machine Learning.
Haoyu Han, Yu Wang, Harry Shomer, Kai Guo, Ji-
ayuan Ding, Yongjia Lei, Mahantesh Halappanavar,
Ryan A. Rossi, Subhabrata Mukherjee, Xianfeng
Tang, Qi He, Zhigang Hua, Bo Long, Tong Zhao,
Neil Shah, Amin Javari, Yinglong Xia, and Jiliang
Tang. 2024. Retrieval-augmented generation with
graphs (graphrag).arXiv preprint arXiv:2501.00309.
Xanh Ho, Anh-Khoa Duong Nguyen, Saku Sugawara,
and Akiko Aizawa. 2020. Constructing a multi-hop
qa dataset for comprehensive evaluation of reasoning
steps. InProceedings of the 28th International Con-
ference on Computational Linguistics, pages 6609–
6625.
Lei Huang, Weijiang Yu, Weitao Ma, Weihong Zhong,
Zhangyin Feng, Haotian Wang, Qianglong Chen,
Weihua Peng, Xiaocheng Feng, Bing Qin, and Ting
Liu. 2025. A survey on hallucination in large lan-
guage models: Principles, taxonomy, challenges, and
open questions.ACM Trans. Inf. Syst., 43(2).
Bowen Jin, Hansi Zeng, Zhenrui Yue, Jinsung Yoon,
Sercan Arik, Dong Wang, Hamed Zamani, and Jiawei
Han. 2025. Search-r1: Training llms to reason and
leverage search engines with reinforcement learning.
arXiv preprint arXiv:2503.09516.
Chankyu Lee, Rajarshi Roy, Mengyao Xu, Jonathan
Raiman, Mohammad Shoeybi, Bryan Catanzaro, and
Wei Ping. 2025. NV-embed: Improved techniques
for training LLMs as generalist embedding models.
InThe Thirteenth International Conference on Learn-
ing Representations.
Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio
Petroni, Vladimir Karpukhin, Naman Goyal, Hein-
rich Küttler, Mike Lewis, Wen-tau Yih, Tim Rock-
täschel, Sebastian Riedel, and Douwe Kiela. 2020.
Retrieval-augmented generation for knowledge-
intensive nlp tasks.Advances in neural information
processing systems, 33:9459–9474.
9

Xiaoxi Li, Guanting Dong, Jiajie Jin, Yuyao Zhang, Yu-
jia Zhou, Yutao Zhu, Peitian Zhang, and Zhicheng
Dou. 2025. Search-o1: Agentic search-enhanced
large reasoning models. InProceedings of the 2025
Conference on Empirical Methods in Natural Lan-
guage Processing, pages 5420–5438, Suzhou, China.
Association for Computational Linguistics.
Haoran Luo, Guanting Chen, Qika Lin, Yikai Guo,
Fangzhi Xu, Zemin Kuang, Meina Song, Xiaobao
Wu, Yifan Zhu, Luu Anh Tuan, et al. 2025. Graph-
r1: Towards agentic graphrag framework via end-
to-end reinforcement learning.arXiv preprint
arXiv:2507.21892.
Boci Peng, Yun Zhu, Yongchao Liu, Xiaohe Bo,
Haizhou Shi, Chuntao Hong, Yan Zhang, and Siliang
Tang. 2025. Graph retrieval-augmented generation:
A survey.ACM Trans. Inf. Syst., 44(2).
Parth Sarthi, Salman Abdullah, Aditi Tuli, Shubh
Khanna, Anna Goldie, and Christopher D Manning.
2024. RAPTOR: Recursive abstractive processing
for tree-organized retrieval. InThe Twelfth Interna-
tional Conference on Learning Representations.
Aditi Singh, Abul Ehtesham, Saket Kumar, Tala Talaei
Khoei, and Athanasios V Vasilakos. 2025. Agentic
retrieval-augmented generation: A survey on agentic
rag.arXiv preprint arXiv:2501.09136.
Huatong Song, Jinhao Jiang, Yingqian Min, Jie Chen,
Zhipeng Chen, Wayne Xin Zhao, Lei Fang, and Ji-
Rong Wen. 2025. R1-searcher: Incentivizing the
search capability in llms via reinforcement learning.
arXiv preprint arXiv:2503.05592.
Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot,
and Ashish Sabharwal. 2022. Musique: Multi-
hop questions via single-hop question composition.
Transactions of the Association for Computational
Linguistics, 10:539–554.
Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot,
and Ashish Sabharwal. 2023. Interleaving retrieval
with chain-of-thought reasoning for knowledge-
intensive multi-step questions. InThe 61st Annual
Meeting Of The Association For Computational Lin-
guistics.
Chuanjie Wu, Zhishang Xiang, Yunbo Tang, Zerui
Chen, Qinggang Zhang, and Jinsong Su. 2026. Mem-
graphrag: Memory-based multi-agent system for
graph retrieval-augmented generation. InProceed-
ings of the 32nd ACM SIGKDD Conference on
Knowledge Discovery and Data Mining V. 2, pages
5407–5418.
An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui,
Bo Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu,
Fei Huang, Haoran Wei, Huan Lin, Jian Yang, Jian-
hong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang,
Jingren Zhou, Junyang Lin, Kai Dang, and 23 oth-
ers. 2025. Qwen2.5 technical report.arXiv preprint
arXiv:2412.15115.Zhilin Yang, Peng Qi, Saizheng Zhang, Yoshua Bengio,
William Cohen, Ruslan Salakhutdinov, and Christo-
pher D Manning. 2018. Hotpotqa: A dataset for
diverse, explainable multi-hop question answering.
InProceedings of the 2018 Conference on Empiri-
cal Methods in Natural Language Processing, pages
2369–2380.
Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak
Shafran, Karthik Narasimhan, and Yuan Cao. 2023.
React: Synergizing reasoning and acting in language
models. InThe Eleventh International Conference
on Learning Representations.
Chuanyue Yu, Kuo Zhao, Yuhan Li, Heng Chang,
Mingjian Feng, Xiangzhe Jiang, Yufei Sun, Jia Li,
Yuzhi Zhang, Qingyun Sun, et al. 2026. Graphrag-r1:
Graph retrieval-augmented generation with process-
constrained reinforcement learning. InProceedings
of the ACM Web Conference 2026, pages 1398–1409.
Guibin Zhang, Hejia Geng, Xiaohang Yu, Zhenfei Yin,
Zaibin Zhang, Zelin Tan, Heng Zhou, Zhong-Zhi
Li, Xiangyuan Xue, Yijiang Li, Yifan Zhou, Yang
Chen, Chen Zhang, Yutao Fan, Zihu Wang, Songtao
Huang, Francisco Piedrahita Velez, Yue Liao, Hon-
gru WANG, and 6 others. 2026. The landscape of
agentic reinforcement learning for LLMs: A survey.
Transactions on Machine Learning Research. Survey
Certification.
Qinggang Zhang, Shengyuan Chen, Yuanchen Bei,
Zheng Yuan, Huachi Zhou, Zijin Hong, Hao Chen,
Yilin Xiao, Chuang Zhou, Junnan Dong, Yi Chang,
and Xiao Huang. 2025. A survey of graph retrieval-
augmented generation for customized large language
models.arXiv preprint arXiv:2501.13958.
Zhuoping Zhou, Davoud Ataee Tarzanagh, Sima Di-
dari, Wenjun Hu, Baruch Gutow, Oxana Verkholyak,
Masoud Faraki, Heng Hao, Hankyu Moon, and Se-
ungjai Min. 2026. Query-aware flow diffusion for
graph-based rag with retrieval guarantees. InInter-
national Conference on Learning Representations,
volume 2026, pages 53808–53845.
Luyao Zhuang, Shengyuan Chen, Yilin Xiao, Huachi
Zhou, Yujing Zhang, Hao Chen, Qinggang Zhang,
and Xiao Huang. 2026. Linearrag: Linear graph re-
trieval augmented generation on large-scale corpora.
InInternational Conference on Learning Representa-
tions, volume 2026, pages 147053–147075.
10

Algorithm 1Multi-turn inference with CompassRAG
Input:questionQ, corpus relation structureR, and retrieval budgetT
Output:answerˆy
1:M 0← ∅, q 0←Q▷DEG initialization
2:O 0←QUERYAWAREGRAPHRETRIEVAL(R, q 0,M 0)
3:H 0←[Q,O 0,M 0], t←1
4:whilet < Tdo
5:(∆ t, at)←REASONER(Q,H t−1,Mt−1)
6:M t←UPDATEDEG(M t−1,∆t)▷DEG update
7:if<answer>∈a tthen
8:ˆy←PARSEANSWER(a t)
9:returnˆy
10:if<search>∈a tthen
11:q t←PARSESEARCH(a t)
12:O t←QUERYAWAREGRAPHRETRIEVAL(R, q t,Mt)
13:H t←FOLD(H t−1,Ot,∆t,Mt)
14:t←t+ 1
15:ˆy←FORCEANSWER(︂
Q,M t−1,⋃︁t−1
i=0Oi)︂
16:returnˆy
A Additional Method Details
A.1 Multi-Turn Inference Procedure
As summarized in Algorithm 1, given a question Q,
inference starts from an empty DEG with the origi-
nal question q0=Q. CompassRAG first performs
query-aware graph retrieval over Rto obtain the
initial observation O0and initializes the reasoning
history H0(Lines 1–3). At each subsequent turn,
a REASONERLLM takes the question, current his-
tory, and accumulated DEG as input and produces
a set of source-grounded evidence updates ∆tto-
gether with an action at(Line 5). The evidence
updates are first incorporated into Mt(Line 6), ex-
plicitly recording newly established facts before
the model decides whether to answer or retrieve
additional evidence. If atcontains an <answer> , in-
ference terminates, and the final answer is returned
(Lines 7–9). Otherwise, an <search> specifies a fo-
cused query qtfor the remaining information need.
Query-aware graph retrieval then uses qtand the
current DEG Mtto retrieve the next observation
Ot(Lines 10–12). After retrieval, the reasoning
history is folded according to the accumulated evi-
dence to control context growth while preserving
information useful for subsequent turns (Line 13).
The process alternates between explicit evidence
accumulation and targeted evidence acquisition un-
til an answer is produced or the retrieval budget
is exhausted. In the latter case, FORCEANSWERgenerates the final output from the accumulated
DEG and retrieved observations (Line 15).
A.2 Reasoner Prompt Template
Table 5 presents the Reasoner prompt we used.
Rather than directly generating an entire evidence
graph, the Reasoner incrementally maintains the
DEG through two operators. The two placeholders
following Rule 2 correspond to the operator def-
initions in Table 6 and the example in Listing 1,
respectively.
Listing 1: Example of the evidence-update operators in
the Reasoner prompt.
[
{
"op": "ADD_TRIPLE",
"subject": "Marie Curie",
"relation": "was born in",
"object": "Poland",
"doc_id": "chunk-a3f8b2"
},
{
"op": "MERGE_ENTITIES",
"primary": "Marie Curie",
"secondary": "M. Curie"
}
]
11

Table 5: Reasoner prompt template used by CompassRAG.
Reasoner Prompt Template
system
You are an evidence-driven reasoning agent solving multi-hop questions.
You maintain a Dynamic Evidence Graph (DEG), a set of (subject, relation, object) triples grounded in retrieved documents.
It starts empty and grows as you retrieve.
## Input structure
Each <observation>...</observation> block contains one or more retrieved documents. For every document you see:
[chunk-xxx]
<full passage text>
## Loop each turn
1. Check the question and current DEG, identifying what is known and what is missing.
2. If the latest <observation>...</observation> contains useful new facts for answering the question, record them into
the DEG via<update_evidence>...</update_evidence>.
3. Either issue a <search>...</search> for the missing piece, or provide an <answer>...</answer> if you already have
enough evidence.
## Response format(always in this order, omitting a block only if it is marked optional)
<think>concise reasoning: what is known, what is missing, next step</think>
<update_evidence>optional JSON array, see below</update_evidence>
<search>focused query for the missing information</search>
(or, instead of search)
<answer>direct final answer only, such as a name, date, number, or short phrase, with no explanation</answer>
## Rules
1.<think>...</think> is always required. Exactly one of <search>...</search> and<answer>...</answer> must
appear per response.
2. Use <update_evidence>...</update_evidence> to record facts from the latest <observation>...</observation>
into the DEG. Read the passage text yourself and extract only the (subject, relation, object) facts useful for answering the
question; never fabricate them.
{Evidence Update Operator Definitions}
{Evidence Update Operator Example}
user
Question:{question}
<evidence_graph>
Query:{question}
Evidence Triples (0):[]
</evidence_graph>
<observation>
{initial retrieval results}
</observation>
assistant
Table 6: Definitions of the evidence-update operators used by the Reasoner.
Operator Format and Description
ADD_TRIPLE {"op": "ADD_TRIPLE", "subject": "...", "relation": "...", "object": "...", "doc_id":
"chunk-xxx"}
doc_idis the exact chunk ID shown in brackets in the observation.
MERGE_ENTITIES {"op": "MERGE_ENTITIES", "primary": "...", "secondary": "..."}
primary is the name to keep, and secondary is the name to remove. The secondary entity must already be
in the DEG and is matched case-insensitively. All of its edges are moved to the primary entity.
12

A.3 Theoretical Analysis of Query-Aware
Graph Retrieval
We analyze the two weighting mechanisms that
make graph propagation query-aware. Relation-
aware fact weighting determines which extracted
facts should carry relevance for the current query,
while mean-adaptive synonym weighting calibrates
propagation strengths of synonym edges to the rel-
evance of their neighboring facts.
A.3.1 Relation-Aware Fact Weighting
For analytical clarity, we focus on the transition
distribution conditional on selecting a fact edge
and temporarily omit synonym and entity–passage
edges. This simplification is valid because the other
edge types affect only the total transition mass as-
signed to fact edges, not their relative allocation
among the fact edges incident to the same entity.
To isolate the information encoded by a fact-
edge weight, consider a query-independent con-
nectivity weight and a query-dependent endpoint
weight:
wconn(s, r, o) =c s,o,
went
q(s, r, o) =g q(s, o),(18)
where cs,ois independent of the query and gqde-
pends only on the endpoint entities. These two
forms represent connectivity-based propagation
as in HippoRAG 2 (Gutiérrez et al., 2025) and
endpoint-based query weighting such as the query–
entity alignment used by QAFD-RAG (Zhou et al.,
2026), respectively. In contrast, CompassRAG
conditions the edge weight on the complete fact
through Equation (10).
Both alternatives in Equation (18) are invariant
to the relation when the endpoints are fixed:
wconn(s, r 1, o) =wconn(s, r 2, o),
went
q(s, r 1, o) =went
q(s, r 2, o).(19)
They therefore cannot change their propagation
preference when two facts differ only in relation
semantics. Complete-fact weighting is not subject
to this invariance, as (s, r 1, o)and(s, r 2, o)will
receive different scores according to their semantic
similarity with q. It can similarly distinguish outgo-
ing edges whose endpoint entities are comparably
relevant to the query but whose relations are not.
This additional selectivity can be quantified lo-
cally. Let Efact(u)contain the dfact edges incident
to an entity u, and define its conditional fact-edgetransition distribution as
Pq(f|u) =wfact
q(f)∑︁
e∈Efact(u)wfactq(e).(20)
Suppose a query-relevant edge f+has weight at
least a >0 , while every competing edge has
weight at mostb < a. Then
Pq(f+|u)≥a
a+ (d−1)b>1
d.(21)
Uniform connectivity assigns only1/dof the fact-
edge transition mass to each edge. Endpoint
weighting can exceed this baseline when endpoint
relevance separates the candidates, but it returns
the same preference when their endpoint scores
are equal, regardless of their relations. Complete-
fact weighting can instead use a relevance margin
in the relation text to reduce propagation through
mismatched branches.
In our ablation study, complete-fact relevance
is replaced by query–entity similarity while the re-
maining retrieval components are fixed. As shown
in Table 2, its lower average performance (w/o
rel. weight.) empirically supports the benefits
of relation-aware fact weighting. Moreover, our
single-turn variant in Table 2 outperforms both Hip-
poRAG 2 and QAFD-RAG in Table 1, providing
evidence for the benefit of complete-fact weighting
relative to connectivity-based and endpoint-based
propagation, respectively.
A.3.2 Mean-Adaptive Synonym Weighting
The semantic similarity between two entities serves
two distinct purposes in a relation graph: deter-
mining whether a synonym edge should exist and
controlling how strongly relevance should propa-
gate through that edge. We retain entity similarity
for graph construction, but use the query-adaptive
mean in Equation (13) as the propagation weight.
This separates the semantic validity of a synonym
connection from its relevance to the current query.
To examine the effect of this design, let Efact(u)
andEsyn(u)denote the fact and synonym edges
incident to an entity u, with degrees df(u) =
|Efact(u)|andds(u) =|Esyn(u)|, respectively. Its
total fact-edge weight is
Aq(u) =∑︂
e∈Efact(u)wfact
q(e) =d f(u)µ q(u).(22)
Suppose that each synonym edge (u, v) instead
retains the static endpoint similarity sim(u, v) .
13

Among the fact and synonym edges incident to u,
the conditional share of outgoing weight assigned
to synonym edges is
πsim
q(u) =∑︁
(u,v)∈Esyn(u)sim(u, v)
df(u)µ q(u) +∑︁
(u,v)∈Esyn(u)sim(u, v).
(23)
By construction, a synonym edge is retained only
when sim(u, v)≥δ syn, where δsyn= 0.8 in our
experiments. Its conditional share therefore satis-
fies
πsim
q(u)≥δsynds(u)
df(u)µ q(u) +δ synds(u).(24)
Consequently, static synonym weights are all at
least δsyn, whereas query–fact similarities rarely
reach this level. This scale mismatch causes syn-
onym edges to receive disproportionate transition
mass, so relevance tends to circulate through syn-
onym connections instead of propagating along
evidence-bearing fact edges.
Mean-adaptive weighting removes this fixed
high-weight baseline by deriving synonym weights
from their neighboring query–fact similarities. The
corresponding share is
πmean
q(u) =Nq(u)
2df(u)µ q(u) +N q(u),(25)
where
Nq(u) =d s(u)µ q(u) +∑︂
(u,v)∈Esyn(u)µq(v).(26)
For two synonym edges (u, v 1)and(u, v 2)inci-
dent to the same entity u, their contributions to the
transition mass ofusatisfy
τq((u, v 1)|u)
τq((u, v 2)|u)=wsyn
q(u, v 1)
wsyn
q(u, v 2)=µq(u) +µ q(v1)
µq(u) +µ q(v2),(27)
where τq(e|u) denotes the transition mass con-
tributed by edge eatu. Consequently, if µq(v1)>
µq(v2), then more transition mass is routed from
ualong the edge to v1. Since a larger µq(v)in-
dicates that the facts incident to vare more rele-
vant to qon average, mean adaptation creates a
relevance-guided local routing effect toward syn-
onym neighbors connected to more relevant evi-
dence. Static similarity may distinguish neighbors
by semantic proximity, but it cannot adjust this pref-
erence according to their relevance to the current
query. Moreover,
min{µ q(u), µ q(v)} ≤wsyn
q(u, v)≤max{µ q(u), µ q(v)},
(28)which keeps each synonym edge on the relevance
scale of its endpoints. An edge is suppressed when
both neighborhoods are irrelevant. If only one end-
point has relevant incident facts, the edge remains
active with a reduced weight, allowing limited prop-
agation to the other endpoint. Thus, mean adapta-
tion provides query-aware scale calibration without
discarding the semantic connectivity established
during graph construction. The consistent improve-
ments over static similarity in Table 2 (w/osyn.
adapt.) further validate the effectiveness of this
query-adaptive weighting strategy.
B Implementation Details
B.1 Datasets
We evaluate all methods on the following three
multi-hop QA datasets:
•MuSiQue(Trivedi et al., 2022) is constructed by
composing connected single-hop questions in a
bottom-up manner, containing questions requir-
ing two to four reasoning hops.
•2WikiMultiHopQA(Ho et al., 2020) combines
Wikipedia text with Wikidata relations and uses
logical rules and question templates to ensure
that answering requires multiple reasoning steps.
•HotpotQA(Yang et al., 2018) is a Wikipedia-
based benchmark whose questions require locat-
ing and combining evidence from multiple doc-
uments, including bridge and comparison ques-
tions.
The statistics of the evaluation datasets are
shown in Table 7.
B.2 Evaluation Metrics
QA Performance.We use the standard normal-
ized Exact Match (EM) and token-level F1 metrics.
EM tests exact equality after normalization, while
F1 is the harmonic mean of token precision and
recall.
DEG Quality.We evaluate the final DEG along
accuracy and faithfulness dimensions. All met-
rics are reported as percentages, and we exclude
yes/no questions from the two answer-based met-
rics because a relational DEG may support a binary
conclusion without representing “yes” or “no” as
an entity.
14

Table 7: Statistics of the evaluation datasets.
Dataset # Questions # Passages Avg. # Gold Passages
MuSiQue 1,000 11,656 2.65
2WikiMultiHopQA 1,000 6,119 2.47
HotpotQA 1,000 9,811 2.00
For accuracy, given an evaluation set Q, Answer
Coverage (ACov) is defined as
ACov =1
|Q|∑︂
q∈Q1[︁
∃a∈ A q, v∈ Vent
q:mA(a, v) = 1]︁
,
(29)
whereAqis the set of gold answer aliases, and Vent
q
is the entity set in the final DEG. The matching
function mA(x, z) returns one when the normal-
ized token sequence of xoccurs contiguously in
z.
Source Precision (SP) measures how many pas-
sages cited by the final DEG are gold supporting
passages:
SP =1
|Q|∑︂
q∈Q|Cq∩ Dgold
q|
|Cq|,(30)
whereCqdenotes the unique source passages cited
by relation edges in the final DEG, and Dgold
qde-
notes the gold supporting passages. Conversely,
Source Recall (SR) measures how completely the
DEG covers the gold sources:
SR =1
|Q|∑︂
q∈Q|Cq∩ Dgold
q|
|Dgold
q|.(31)
For faithfulness, Source Consistency (SC) mea-
sures whether each DEG entity can be found in a
source attached to one of its incident relation edges:
SC =1
|Q|∑︂
q∈Q1
|Ventq|
∑︂
v∈Ventq1[∃d∈ D q(v) :m S(v, d) = 1],(32)
where Dq(v)contains the source passages asso-
ciated with the relation edges incident to v, and
mSis the normalized contiguous-token matching
function used for entity–source matching. Finally,
Answer Consistency (ACons) measures whether
the predicted answer is represented by a DEG en-
tity:
ACons =1
|Q|∑︂
q∈Q1[︁
∃v∈ Vent
q:mA(ˆyq, v) = 1]︁
,(33)
where ˆyqis the predicted answer. Both mAand
mSrequire a contiguous whole-token match.Retrieval Performance.We evaluate retrieval
quality using Recall and Complete Recall. For
each question q, letDretr
qdenote the set of unique
passages retrieved across all retrieval rounds and
Dgold
qthe gold supporting passages. Recall (R)
measures the fraction of gold supporting passages
successfully retrieved:
R =1
|Q|∑︂
q∈Q|Dretr
q∩ Dgold
q|
|Dgold
q|,(34)
while Complete Recall (CR) measures the fraction
of questions for which all gold supporting passages
are retrieved:
CR =1
|Q|∑︂
q∈Q1[︂
Dgold
q⊆ Dretr
q]︂
.(35)
B.3 Baselines
We compare CompassRAG with the following
single-turn and multi-turn baselines.
Single-Turn Methods.The single-turn baselines
include conventional non-graph methods as well as
representative GraphRAG approaches, all of which
answer the question without iterative reasoner-
driven query reformulation.
•Direct Inferencedirectly prompts the LLM to
answer the question without retrieving any exter-
nal evidence.
•Vanilla RAG(Lewis et al., 2020) follows the
standard RAG pipeline by retrieving passages
with dense semantic similarity and providing the
retrieved passages to the LLM for answer gener-
ation.
•RAPTOR(Sarthi et al., 2024) recursively em-
beds, clusters, and summarizes text chunks to
construct a tree with progressively coarser levels
of abstraction. At inference time, it retrieves rele-
vant nodes from this hierarchy, including original
chunks and higher-level summaries.
15

•MS-GraphRAG(Edge et al., 2024a) uses an
LLM to construct an entity–relation graph, de-
tects hierarchical communities, and generates a
summary report for each community. Its global-
search pipeline generates partial responses from
relevant community reports and aggregates them
into the final response.
•HippoRAG(Gutiérrez et al., 2024) constructs
a schemaless knowledge graph from OpenIE
triples and connects semantically similar phrase
nodes with synonym edges. Query named enti-
ties are linked to graph nodes to initialize Per-
sonalized PageRank (PPR), whose propagated
node scores are aggregated over their supporting
passages for retrieval.
•HippoRAG 2(Gutiérrez et al., 2025) extends
HippoRAG by introducing passage nodes and
linking them to phrase nodes extracted from
each passage. It filters query-relevant triples
through LLM-based recognition memory and ini-
tializes PPR with both fact-induced phrase seeds
and dense passage seeds before ranking passage
nodes.
•LinearRAG(Zhuang et al., 2026) avoids explicit
relation extraction and constructs a relation-free
Tri-Graph over entities, sentences, and passages
using lightweight entity extraction and semantic
linking. Retrieval first activates relevant entities
through local semantic bridging and then applies
PPR over the entity–passage graph for global
importance aggregation and passage ranking.
•QAFD-RAG(Zhou et al., 2026) performs query-
aware graph retrieval through flow diffusion over
a knowledge graph. It constructs a passage–entity
graph and dynamically reweights graph edges
according to the semantic alignment between
the query and endpoint nodes. It then propa-
gates flow from query-relevant seeds through the
reweighted graph and ranks passages according
to the accumulated flow scores.
•MemGraphRAG(Wu et al., 2026) organizes
corpus knowledge into a three-layer memory of
schemas, facts, and source passages, with a multi-
agent indexing process for knowledge extrac-
tion and conflict resolution. At retrieval time,
it retrieves candidates across the memory lay-
ers, projects them onto a hierarchical graph for
query-aware node initialization, and applies PPR
to rank relevant passages.Multi-Turn Methods.These baselines interleave
reasoning, retrieval, and answer generation, includ-
ing RL-trained search policies and learning-free
reasoning workflows instantiated with GraphRAG
retrievers.
•R1-Searcher(Song et al., 2025) trains a policy
LLM to autonomously invoke external retrieval
during multi-step reasoning through a two-stage
outcome-based RL procedure.
•Search-R1(Jin et al., 2025) trains a policy LLM
over multi-turn rollouts that interleave reasoning,
search actions, retrieved information, and final-
answer generation, using outcome-based RL with
retrieved-token masking.
•GraphRAG-R1(Yu et al., 2026) trains a policy
LLM to perform multi-turn graph retrieval and
reasoning through process-constrained RL, us-
ing process-level rewards to encourage effective
retrieval.
•IRCoT with GraphRAG Retrievers(Trivedi
et al., 2023; Gutiérrez et al., 2025; Wu et al.,
2026) instantiates the learning-free IRCoT work-
flow with either HippoRAG 2 or MemGraphRAG
as the retrieval backend. Starting from the orig-
inal question, the reasoner alternates between
generating an intermediate reasoning step and
using the newly generated step to guide the next
graph retrieval.
•Search-R1-style with GraphRAG Retriev-
ers(Jin et al., 2025; Gutiérrez et al., 2025;
Wu et al., 2026) adopts the multi-turn interac-
tion framework of Search-R1 with either Hip-
poRAG 2 or MemGraphRAG as the retrieval
backend. To ensure a fair comparison, these vari-
ants use only the Search-R1 interaction workflow
rather than its learned RL policy, with Llama-3.3-
70B-Instruct (Grattafiori et al., 2024) serving as
the reasoner throughout the interaction.
B.4 Hyperparameter Settings
Following HippoRAG 2, we set the PPR damping
factor γto0.5, the passage-seed weight ηto0.05,
the synonym threshold δsynto0.8and the decod-
ing temperature to 0. For DEG-frontier reranking,
when the DEG is non-empty, we over-retrieve 10
additional passages to form a 15-candidate pool
and set the reranking coefficient λ= 2.0 , selected
using 1,000 examples from the MuSiQue training
16

Table 8: End-to-end inference token savings (%) by
reasoning turns.
# Turns Weak Medium Heavy
1 0.00 0.00 0.00
2 13.23 15.95 18.97
3 21.72 24.84 30.43
431.16 34.10 37.95
set. All multi-turn methods use at most five in-
teraction rounds and return five passages for each
retrieval request.
C Additional Experiments
C.1 End-to-End Token Efficiency of Memory
Folding
To further quantify the efficiency benefits of mem-
ory folding, we evaluate end-to-end inference token
savings across different folding variants and rea-
soning lengths. Specifically, we group questions
by the number of reasoning turns and measure the
reduction in total inference tokens, including both
input and output tokens across all reasoning turns,
relative to retaining the full retrieval history.
As shown in Table 8, token savings consistently
increase with both folding aggressiveness and inter-
action length. For single-turn questions, no savings
are observed because there are no historical obser-
vations to fold. As more observations accumulate
over subsequent turns, memory folding provides
increasingly substantial savings. For three-turn
interactions, weak, medium, and heavy folding re-
duce total token consumption by 21.72% ,24.84% ,
and30.43% , respectively, with further reductions
of31.16% ,34.10% , and 37.95% for four-turn in-
teractions. Together with the comparable QA per-
formance across folding variants in Table 1, these
results demonstrate that memory folding effectively
translates historical context compression into prac-
tical inference token savings, particularly in longer
multi-turn interactions.
C.2 Retrieval Efficiency Analysis
To quantify the computational overhead of query-
aware graph retrieval, we compare our retriever
with HippoRAG 2, which shares a similar graph
construction and PPR-based retrieval pipeline. Un-
like HippoRAG 2, which uses static graph edge
weights, our retriever dynamically assigns edge
weights according to the current query before per-Table 9: Mean retrieval latency (ms/query).
DatasetHippoRAG 2 Query-Aware G. Ret.
PPR Total Weight PPR Total
MuSiQue 306.2 505.0 61.7 284.1 503.6
2Wiki 258.8 396.4 22.6 253.5 394.0
HotpotQA 305.3 488.2 56.6 284.2 487.3
forming PPR. We report the mean latency per re-
trieval query, including the time spent on query-
conditioned edge weighting (Weight), PPR prop-
agation (PPR), and the complete online retrieval
(Total), across all three benchmarks.
As shown in Table 9, query-conditioned edge
weighting introduces only 22.6 to 61.7 ms of com-
putational overhead, as it reuses the query–fact and
query–passage similarity scores already computed
for retrieval without requiring additional embed-
ding computations. Meanwhile, query-aware PPR
consistently takes less time than its counterpart in
HippoRAG 2 across all three datasets. Overall, the
total retrieval latency remains comparable to that
of HippoRAG 2, with a relative difference of at
most approximately 0.6% . Combined with the im-
proved QA performance of our single-turn variant
in Table 2, these results demonstrate that query-
aware graph retrieval improves retrieval effective-
ness without materially increasing online retrieval
latency.
C.3 Further Analysis of Multi-Turn Retrieval
Extending the analysis in Figure 3, we stratify each
benchmark by the number of gold passages re-
quired by a question. Single-turn retrieval uses
the initial observation, while multi-turn retrieval
uses the deduplicated union of passages retrieved
across all turns.
MuSiQue provides the clearest evidence-chain
trend. As the chain length increases from two
to four, single-turn R falls from 84.7% to42.0% ,
while single-turn CR falls more sharply from
70.3% to1.8% . Multi-turn retrieval consistently
recovers part of this missing evidence, and its R
improvement grows from 10.0% to21.6% . A simi-
lar distinction appears in 2Wiki. Single-turn R is
high for both the two- and four-passage groups, at
94.6% and92.2% , but single-turn CR decreases
from 89.3% to70.2% . Thus, individual gold pas-
sages are often retrievable, while obtaining the
complete four-passage set with one query is sub-
17

Figure 4: Single-turn and multi-turn retrieval performance across benchmarks, grouped by the number of gold
supporting passages.
Figure 5: Sensitivity of QA performance to the DEG-frontier reranking coefficientλ.
stantially harder. Multi-turn retrieval raises CR to
99.5% and97.0% for the two groups, showing that
focused follow-up queries are particularly effective
at completing the larger evidence set. HotpotQA
contains only two-passage questions and already
obtains 96.1% R and 92.6% CR from the initial
retrieval. With little missing gold evidence left to
recover, subsequent turns mainly introduce non-
gold passages, adding noise that can distract the
Reasoner and hurt QA performance. Overall, the
stratified results show that multi-turn retrieval is
most beneficial when answering requires a larger
set of passages that a single query is unlikely to re-
trieve completely. When the original query already
covers most of a small evidence set, as in Hot-
potQA, additional retrieval may introduce noise
rather than useful evidence.
C.4 Sensitivity to DEG-Frontier Reranking
To examine the robustness of DEG-frontier rerank-
ing, we conduct a sensitivity analysis with respect
to its coefficient λ, which controls the strength of
the frontier-coverage boost in Equation (17). A
larger λplaces greater emphasis on uncited pas-sages connected to the current evidence frontier,
whereas a smaller λmakes the ranking rely more
heavily on the original PPR scores. We vary λfrom
0.1to5.0while keeping all other experimental set-
tings fixed.
As shown in Figure 5, QA performance remains
stable across a wide range of λvalues, with varia-
tions of at most 0.6EM points and 0.9F1 points
on each benchmark. The selected value λ= 2.0
achieves the highest EM and F1 on MuSiQue
and 2Wiki, while maintaining near-optimal per-
formance on HotpotQA. These results indicate that
DEG-frontier reranking is robust to its coefficient
and does not rely on a narrowly tuned value.
C.5 Effect of Initial Retrieval
We examine whether retrieving with the original
question before the first Reasoner call provides a
useful initialization. In the variant without initial
retrieval, the Reasoner must first formulate a search
query without observing any external evidence.
The total retrieval budget remains unchanged be-
tween the two settings. As shown in Table 10, ini-
tial retrieval consistently benefits MuSiQue, whose
18

Table 10: Effect of initial retrieval on QA performance.
FoldingInitial
RetrievalMuSiQue 2Wiki HotpotQA Average
EM F1 EM F1 EM F1 EM F1
WeakYes 46.30 57.45 72.90 80.78 62.60 75.91 60.60 71.38
No 44.80 56.20 72.7081.36 64.00 76.6960.5071.42
MediumYes 46.20 57.58 72.80 80.54 63.20 76.56 60.73 71.56
No 44.90 55.66 72.1080.93 64.50 76.9860.50 71.19
HeavyYes 45.90 57.72 73.20 81.32 63.20 76.46 60.77 71.83
No 45.20 56.22 71.90 80.7063.4076.14 60.17 71.02
Table 11: Average number of Reasoner interaction turns per question.
FoldingInitialMuSiQue 2Wiki HotpotQA AverageTurn
Retrieval Increase
WeakYes 2.33 1.53 1.40 1.75 –
No 3.54 2.77 2.53 2.9568.6%↑
MediumYes 2.35 1.55 1.40 1.77 –
No 3.54 2.78 2.55 2.9667.2%↑
HeavyYes 2.42 1.53 1.42 1.79 –
No 3.56 2.77 2.54 2.9665.4%↑
Table 12: Single-turn and multi-turn answers to the same question.
Dataset Question Gold Single-turn Multi-turn
MuSiQue How many episodes are in season 5 of the series
with The Bag or the Bat?12 The information is not available for
“Ray Donovan”×12✓
longer compositional questions leave more room
for the original question to provide a useful starting
point. It also improves the average performance
under medium and heavy folding, while the two
weak-folding variants remain comparable on aver-
age. On HotpotQA, where retrieval with the orig-
inal question already has high coverage, allowing
the Reasoner to formulate the first query can occa-
sionally yield slightly higher performance.
The efficiency benefit is more consistent. As
reported in Table 11, initial retrieval reduces the
average number of Reasoner turns from approx-
imately 3.0to1.8across all folding levels. The
final column reports the relative increase caused
by removing this initialization, which ranges from
65.4% to68.6% . By supplying evidence before the
first Reasoner call, initial retrieval removes the oth-
erwise evidence-free query-formulation turn and
allows the Reasoner to begin directly from retrieved
information. It therefore reduces interaction costwhile improving average QA performance in most
settings.
C.6 Case Study
We use one MuSiQue example to illustrate two
aspects of CompassRAG. First, Tables 12 and 13
compare the single-turn result with the multi-turn
trajectory, showing how a focused follow-up query
completes a missing reasoning step. Second, Ta-
ble 14 compares how weak, medium, and heavy
folding represent the initial retrieval after it has
been processed in Turn 1. The trajectory displays
the DEG after every turn for clarity, although the
Reasoner receives only its latest state during actual
inference. For readability, we abbreviate the two
evidence-bearing passage identifiers as chunk-A
andchunk-B.
Multi-Turn Evidence Acquisition.The initial
retrieval identifies Ray Donovan as the bridge entity
but does not provide its fifth-season episode count.
19

As shown in Table 13, the Reasoner records this
relation in the DEG and converts the unresolved
step into a focused query. The next observation
supplies the missing value, allowing the Reasoner
to extend the DEG and answer correctly. In con-
trast, the single-turn variant only observes the first
half of the evidence chain among its top-ranked
passages and reports that the requested information
is unavailable.
Memory Folding.After Turn 1, the initial re-
trieval has been processed and becomes historical
context. Across all three folding variants, the Rea-
soner adds the same bridge fact, ( The Bag or the
Bat,is pilot episode of ,Ray Donovan ), to the
latest DEG and issues the same follow-up query.
Their only difference is how the processed initial
observation is represented in the next turn. As
shown in Table 14, weak folding removes the four
uncited passages but retains the cited passage in
full, medium folding keeps only its DEG-relevant
sentence, and heavy folding replaces all passage
text with a short retrieval trace. The evidence
needed for subsequent reasoning remains available
through the latest DEG in every variant.
20

Table 13: Multi-turn interaction example of CompassRAG.
Question.How many episodes are in season 5 of the series with The Bag or the Bat?
Gold answer.12.
[Initialization]
<observation>
Retrieved Documents (5):
[chunk-A] The Bag or the Bat.“The Bag or the Bat” is the pilot episode of the Showtime original series “Ray Donovan”, and
premiered on June 30, 2013. The series premiere was directed by Allen Coulter and written by series creator Ann Biderman.
Prior to the premiere television airing, the episode was uploaded to YouTube by Showtime and was previewed over 150,000
times.
[4 irrelevant passages omitted]
</observation>
<evidence_graph>
Query: How many episodes are in season 5 of the series with The Bag or the Bat?
Evidence Triples (0):[]
</evidence_graph>
[Turn 1]
<think> The question asks for the number of episodes in season 5 of the series with “The Bag or the Bat”. From the observation,
we can identify that “The Bag or the Bat” is the pilot episode of the series “Ray Donovan”. However, the number of episodes in
season 5 of “Ray Donovan” is not mentioned in the provided documents. We need to search for this information.</think>
<update_evidence>
[
{"op": "ADD_TRIPLE", "subject": "The Bag or the Bat", "relation": "is pilot episode of", "object": "Ray
Donovan", "doc_id": "chunk-A"}
]
</update_evidence>
<search>Ray Donovan season 5 episode count</search>
<observation>
Retrieved Documents (5):
[chunk-B] List of Ray Donovan episodes.Season Episodes Originally aired First aired Last aired 12 June 30, 2013 (2013 - 06
- 30) September 22, 2013 (2013 - 09 - 22) 12 July 13, 2014 (2014 - 07 - 13) September 28, 2014 (2014 - 09 - 28) 12 July 12,
2015 (2015 - 07 - 12) September 27, 2015 (2015 - 09 - 27) 12 June 26, 2016 (2016 - 06 - 26) September 18, 2016 (2016 - 09 -
18) 5 12 August 6, 2017 (2017 - 08 - 06) October 29, 2017 (2017 - 10 - 29)
[chunk-A]The Bag or the Bat.. . .
[3 irrelevant passages omitted]
</observation>
<evidence_graph>
Query: How many episodes are in season 5 of the series with The Bag or the Bat?
Evidence Triples (1): [(The Bag or the Bat, is pilot episode of, Ray Donovan)]
</evidence_graph>
[Turn 2]
<think> We have the evidence that “The Bag or the Bat” is the pilot episode of the series “Ray Donovan”. From the provided
documents, we can see that season 5 of “Ray Donovan” has 12 episodes, as listed in the table in chunk-B. We can now answer
the question.</think>
<update_evidence>
[
{"op": "ADD_TRIPLE", "subject": "Ray Donovan", "relation": "has number of episodes in season 5",
"object": "12", "doc_id": "chunk-B"}
]
</update_evidence>
<answer>12</answer>
<evidence_graph>
Query: How many episodes are in season 5 of the series with The Bag or the Bat?
Evidence Triples (2): [(The Bag or the Bat, is pilot episode of, Ray Donovan), (Ray Donovan, has number of episodes in season
5, 12)]
</evidence_graph>
21

Table 14: The initial observation after Turn 1 under the three memory-folding levels.
Folding Level Folded Historical Observation
Weak<observation>
Retrieved Documents (1):
[chunk-A]
The Bag or the Bat.“The Bag or the Bat” is the pilot episode of the Showtime original series “Ray
Donovan”, and premiered on June 30, 2013. The series premiere was directed by Allen Coulter and written
by series creator Ann Biderman. Prior to the premiere television airing, the episode was uploaded to
YouTube by Showtime and was previewed over 150,000 times.
</observation>
Medium<observation>
Retrieved Documents (1):
[chunk-A]
The Bag or the Bat.“The Bag or the Bat” is the pilot episode of the Showtime original series “Ray
Donovan”, and premiered on June 30, 2013.
</observation>
Heavy<observation>
[Searched “How many episodes are in season 5 of the series with The Bag or the Bat?” — 1 relevant doc(s)
found, evidence added to DEG]
</observation>
22