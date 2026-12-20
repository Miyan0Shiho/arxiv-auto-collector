# Retrieve, Read, or Reason? Dynamic Action Trajectory Optimization for Multimodal Document Understanding

**Authors**: Jiajun Pan, Qi Zhu, Xiaoling Gu, Jinpeng Chen, Haobo Wang, Binhui Yao, Huan Li

**Published**: 2026-12-14 09:46:54

**PDF URL**: [https://arxiv.org/pdf/2612.21852v1](https://arxiv.org/pdf/2612.21852v1)

## Abstract
Multimodal Document Understanding (MDU) requires grounding answers in documents spanning hundreds of pages with dense text and complex layouts. Current approaches, ranging from one-shot retrieval to iterative RAG, struggle to navigate this massive information space, often falling into a Paradox of Path Length: extending cross-modal reasoning chains to bridge semantic gaps leads to information dispersion and the propagation of local retrieval failures. To address this, we propose ATOM, a training-free framework for inference-time trajectory planning that reformulates MDU as an action trajectory optimization problem. To tackle information dispersion, ATOM introduces three Memory-Centric Atomic Actions (Retrieve, Read, Reason) that crystallize scattered evidence into a persistent unified memory. To mitigate propagated misguidance, we design a Visual-Semantic Lookahead Planner (VSLP). By simulating future steps in a latent belief space, VSLP evaluates intermediate actions via a hybrid value function, allowing the agent to prioritize promising trajectories and reduce further investment in low-value continuations. Extensive experiments on four benchmarks show that ATOM attains the best average accuracy under both tested backbones. Notably, average gains across the tested backbones (+3.81% on GLM and +3.62% on Qwen) indicate broad effectiveness across these backbones. The code is available at https://github.com/SuDIS-ZJU/ATOM.

## Full Text


<!-- PDF content starts -->

Retrieve, Read, or Reason? Dynamic Action Trajectory
Optimization for Multimodal Document Understanding
Jiajun Pan∗
The State Key Laboratory of
Blockchain and Data Security
Zhejiang University
Hangzhou, China
panjiaj@zju.edu.cnQi Zhu
The State Key Laboratory of
Blockchain and Data Security
Zhejiang University
Hangzhou, China
qi.zhu.ckc@gmail.comXiaoling Gu
Hangzhou Dianzi University
Hangzhou, China
guxl@hdu.edu.cn
Jinpeng Chen
School of Computer Science (National
Pilot Software Engineering School)
Beijing University of Posts and
Telecommunications
Beijing, China
jpchen@bupt.edu.cnHaobo Wang∗
The State Key Laboratory of
Blockchain and Data Security
Zhejiang University
Hangzhou, China
wanghaobo@zju.edu.cnBinhui Yao
College of Computer Science and
Technology
Zhejiang University
Hangzhou, China
12321292@zju.edu.cn
Huan Li∗†
The State Key Laboratory of
Blockchain and Data Security
Zhejiang University
Hangzhou, China
lihuan.cs@zju.edu.cn
Abstract
Multimodal Document Understanding (MDU) requires grounding
answers in documents spanning hundreds of pages with dense
text and complex layouts. Current approaches, ranging from one-
shot retrieval to iterative RAG, struggle to navigate this massive
information space, often falling into aParadox of Path Length: ex-
tending cross-modal reasoning chains to bridge semantic gaps leads
to information dispersion and the propagation of local retrieval
failures. To address this, we proposeAtom, a training-free frame-
work for inference-time trajectory planning that reformulates MDU
as anaction trajectory optimizationproblem. To tackle informa-
tion dispersion,Atomintroduces threeMemory-Centric Atomic Ac-
tions(Retrieve ,Read ,Reason ) that crystallize scattered evidence
into a persistent unified memory. To mitigate propagated misguid-
ance, we design aVisual-Semantic Lookahead Planner(VSLP). By
simulating future steps in a latent belief space, VSLP evaluates
intermediate actions via a hybrid value function, allowing the
agent to prioritize promising trajectories and reduce further in-
vestment in low-value continuations. Extensive experiments on
four benchmarks show thatAtomattains the best average accu-
racy under both tested backbones. Notably, average gains across
the tested backbones (+3.81% on GLMand +3.62% on Qwen ) indicate
∗Also with Hangzhou High-Tech Zone (Binjiang) Institute of Blockchain and Data
Security, Hangzhou, China.
†Corresponding author.
This work is licensed under a Creative Commons Attribution 4.0 International License.broad effectiveness across these backbones. The code is available
at https://github.com/SuDIS-ZJU/ATOM.
Keywords
Multimodal Document Understanding, Agentic Retrieval Augmented
Generation
1 Introduction
Multimodal Document Understanding (MDU) serves as the bedrock
for automating knowledge-intensive tasks in professional domains,
from identifying trends in long-form financial reports to extract-
ing specific technical specifications from complex user manuals.
Unlike general visual question answering, MDU requires ground-
ing answers in documents that typically span hundreds of pages,
containing dense text interleaved with complex charts and lay-
outs [ 5,26]. The core challenge lies not merely in reasoning over
visual information, but in how to locate the required evidence in
this massive information space.
To tackle this, early research adopted a static RAG (one-shot
retrieval) [ 4,13]. Building on the “Page-as-Image” retrieval tech-
nique [ 7], these methods fetch the top- 𝑘most semantically similar
pages and feed them into a Visual Language Model (VLM). While
effective for simple lookups, this approach falters when the query is
complex or multi-hop, leading the one-shot retrieval to fail in cap-
turing the full evidence chain. Recognizing this, the field has shifted
towarditerative RAG[ 9,16], where agents execute retrieval and
generation in a loop, aiming to progressively refine the context.
However, as shown in Figure 1, the evaluated one-shot and iterative
1
arXiv:2612.21852v1  [cs.AI]  14 Dec 2026

Jiajun Pan et al.
DocumentQuestionVisual-Semantic Lookahead Planner
Accumulating EvidencerSearch Constraints
Finer-Grained Retrieval
DocumentTop-k PagesQuestion
VLMAnswerRetrievalReading & Reasoning 
Distractor FloodingScattered Information
Alignment GapATOM (Our Method)RAG with Fixed Pipeline
ReadingReasoning
Reasoning History
Unified Memory
Retrieval
Memory-Centric ActionRetrieveReasonRead
Revenue 2011 
Revenue 2012 
RefinedIntent
0.3
0.7
Figure 1: Framework comparison: (a) Conventional RAG
with fixed pipeline. (b) The proposedAtomperforms visual-
semantic lookahead over memory-grounded actions.
systems follow a single execution trajectory without explicitly com-
paring branched future action sequences. This limitation motivates
our study of three recurring failure modes.
Example 1.Given the query: “Which mobile phone brand had
the highest revenue between 2011 and 2015 in this market?”, first, a
multi-modal retriever likely fetches semantically similar but uninfor-
mative pages, such as paragraphs analyzing a best-selling product in
a single year ( I1Distractor Flooding ). Second, correctly interpreting
the evidence requires synthesizing cross-modal elements: e.g., aligning
a revenue pie chart with a textual footnote specifying the unit as “10M
USD” ( I2Scattered Information ). Last but not least, direct retrieval
fails because documents rarely state the final answer explicitly; in-
stead requiring the aggregation of multiple evidences (e.g., sales data
across years) (I3Alignment Gap ).
Together, these issues expose a fundamental tension in complex
MDU: bridging theAlignment Gap(I3) requires a longer retrieval–
reasoning chain, yet extending that chain makesScattered Infor-
mation(I2) harder to preserve and givesDistractor Flooding(I1)
more opportunities to bias later decisions. We call this tension the
Paradox of Path Length, which creates two practical challenges:
(1)C1: Information Dispersion in Elongated Chains. As the
agent transforms a high-level question into successive retrieval
targets to bridge (I3Alignment Gap), the evidence required by
(I2Scattered Information) accumulates across distant pages andmodalities. When this evidence survives only as unstructured
reasoning history, relevant facts can be forgotten, mixed with
intermediate hypotheses.
(2)C2: Propagated Misguidance from Local Failure. Because
every follow-up action is conditioned on the current state, (I1
Distractors) can bias query reformulation and compound over
subsequent steps. A single-trajectory agent has no alternative
evidence state against which to compare or recover from such
locally plausible but globally misleading decisions.
To resolve these challenges, we argue that complex MDU de-
mands a shift from static retrieval pipelines to dynamic inference-
time compute. We proposeAtom(ActionTrajectoryOptimization
forMDU), a training-free MDU framework for memory-grounded
inference-time trajectory planning that addresses these failure
modes through two tightly coupled designs. Its central principle is
to organize each candidate trajectory around an explicit, branch-
local Unified Memory, turning partial multimodal observations into
grounded and comparable reasoning states.
As shown in Figure 1(b), to tackle Information Dispersion (C1),
we redesign the interaction paradigm around a set ofMemory-
Centric Atomic Actions. Whereas a free-form reasoning history
implicitly mixes observations and intermediate hypotheses,Atom
externalizes the evidence accumulated along each branch into a
persistent Unified Memory. Specifically, our Retrieve action de-
composes high-level intent into fine-grained sub-queries to fetch
precise evidence; the Read action writes the retrieved visual data
into structured items within the memory; and the Reason action
synthesizes the accumulated memory to identify missing evidence
and formulate the next retrieval intent. The Unified Memory is
therefore not a passive transcript, but the explicit interface connect-
ing evidence acquisition, action selection, and answer verification.
This cycle is designed to accumulate scattered evidence into a co-
herent state, reduce attention dispersion across reasoning steps,
and make partial trajectories comparable.
To mitigate Propagated Misguidance (C2), we introduce the
Visual-Semantic Lookahead Planner(VSLP). Built on these memory-
grounded states, VSLP explores alternative action continuations
and estimates their utility using a hybrid evidence-based reward.
Linear pipelines are prone to “blind commitment,” where a single
local error (e.g., retrieving a misleading chart) irreversibly corrupts
the subsequent reasoning. VSLP addresses this limitation by intro-
ducing aLookaheadmechanism. Under a finite inference budget,
VSLP uses trajectory-level value estimates to prioritize promising
evidence paths and reduce further investment in low-reward con-
tinuations. By evaluating sampled trajectories grounded in explicit
memory states, VSLP can reduce error propagation. The structured
memory makes partial trajectories comparable and thereby makes
lookahead meaningful.
We evaluateAtomon four challenging MDU benchmarks. Across
the two tested backbones,Atomachieves the best average accuracy
among strong one-shot and iterative baselines. Notably, the aver-
age improvements across the evaluated backbones (+3.81% on GLM
and +3.62% on Qwen ) support effectiveness across the tested back-
bones while reflecting dataset-dependent variance. In summary,
our contributions are:
2

Retrieve, Read, or Reason? Dynamic Action Trajectory Optimization for Multimodal Document Understanding
•We formulate MDU as a dynamic action trajectory optimization
problem, providing a task-specific objective for applying search-
based inference in multimodal contexts (Section 3).
•We propose a training-free frameworkAtomthat combines a
dual-layer Unified Memory and MDU-specific atomic actions
with a Visual-Semantic Lookahead Planner to navigate a latent
belief space and optimize action trajectories (Section 4).
•We demonstrate through extensive experiments thatAtomim-
proves average accuracy under noisy long-document evidence
chains across multiple benchmarks and backbones (Section 5).
2 Related Work
Multimodal Document Understanding. Multimodal Document
Understanding (MDU) aims to answer questions grounded in doc-
uments that typically contain dense text, complex layouts, and
diverse visual objects such as charts and figures [ 6,28,29,35]. Con-
currently, it has evolved from low-level perception to high-level
reasoning. Early works treated documents as static images, relying
on cascaded OCR pipelines [ 29,39] or captioning modules [ 10,30]
to serialize visual content into text. While effective for single-page
extraction, these methods sever the connection between layout
and semantics. The advent of Multimodal Large Language Models
(MLLMs) shifted the paradigm toward end-to-end reasoning, where
models directly process visual tokens to interpret complex layouts
and charts [11, 14, 24, 38, 44].
However, the transition to long-context MDU reveals thescala-
bility limitsof these architectures. Real-world documents (spanning
hundreds of pages with dense distractors) overwhelm the context
windows of standard MLLMs [ 5,26]. To address this, recent re-
search effectively reformulates MDU as an information retrieval
problem. ThePage-as-Imageparadigm, exemplified by DSE [ 25]
and ColPali [ 7], treats document pages as atomic visual units for
retrieval. Subsequent frameworks like VisRAG [ 43], SV-RAG [ 2],
and M3DocRAG [ 4] integrate these visual retrievers into standard
RAG pipelines. Yet, these systems largely rely on one-shot retrieval,
assuming that semantic similarity in the embedding space serves as
a perfect proxy for reasoning utility. This assumption that breaks
down under complex, multi-hop query logic.
Retrieval-Augmented Generation. RAG systems generally fall
into two strategic paradigms: Static Accumulation and Dynamic In-
teraction.One-shot RAG, the early paradigm in both text [ 8,18,19]
and multimodal domains [ 3,12], operates linearly: retrieve 𝑘chunks,
then generate. While computationally efficient in tasks such as
knowledge-intensive QA [ 27,33], it lacks the mechanism to correct
early retrieval failures. Even advanced late-interaction visual re-
trievers inspired by ColBERT [ 32], such as the FLMR series [ 20–22],
remain brittle againstsimilarity trapswhere semantically close but
factually irrelevant distractors crowd out true evidence. In MDU,
FRAG [ 13] follows this one-shot RAG pattern with a vector-less
MLLM page scorer.
Iterative RAGinterleaves retrieval and reasoning [ 17,34,36].
In MDU, this paradigm has permeated it with distinct strategies.
MDocAgent [ 9] employs a hybrid retrieval strategy combiningpage-level visual retrievers with textual retrievers to leverage com-
plementary signals, while SimpleDoc [ 16] extends this via multi-
turn retrieval, progressively refining candidate evidence using page-
level summaries. SLEUTH [ 23] sequentially records page-wise clues,
screens retrieved pages, and selects a difficulty-aware reasoning
mode to construct a evidence-dense context. While dynamic meth-
ods allow for course correction, these systems still execute a sin-
gle greedy chain conditioned on potentially noisy intermediate
evidence. However, in MDU setting, the retrieval environment is
notoriously noisy. A single retrieval step often yields incomplete
evidence. Since these agents lack global oversight, they treat this
noisy context as ground truth, generating biased follow-up queries.
Inference-time scaling methods such as Tree of Thoughts [ 41]
and LATS [ 45] compare multiple reasoning paths. Existing MDU
agents instead execute a single greedy trajectory, whereasAtom
evaluates branched action trajectories using explicit memory states.
Its contribution is the MDU-specific action space, state construction,
and hybrid value signal for such lookahead (Section 4.2).
3 Problem Formulation
We first formalize the MDU task and analyze its limitations in long-
context scenarios. We then reformulate MDU as an inference-time
sequential decision process to address these limitations, concluding
with our core trajectory optimization objective.
Definition 1 (Multimodal Document Understanding).Let
𝑞be a natural language query and D={𝑝 1,𝑝2,...,𝑝𝑁}be a multi-
modal document consisting of 𝑁pages. Each page 𝑝𝑖is a multimodal
unit containing dense text, complex layouts, and visual objects (e.g.,
charts, figures, and tables). The objective is to generate a textual
answer𝑦that is factually grounded inD.
In short-context scenarios, this problem is typically modeled as
a direct conditional generation task, maximizing 𝑃(𝑦|𝑞,D) . How-
ever, in long-context settings where 𝑁is large (typically, 𝑁> 100),
directly modeling this probability is computationally intractable
and prone to noise. Consequently, the problem is often factorized
into selecting a compactevidence set E⊂D (where|E|≪𝑁 ) that
contains sufficient information to derive 𝑦. Nevertheless, construct-
ingEis non-trivial and cannot be effectively solved by conventional
RAG pipelines (Figure 1).
To address these issues, we reformulate MDUnotas a static
mapping, but as anonline sequential decision-making process.
Under this framework, complex query resolution is decomposed
into a chain of atomic operations, allowing the model to dynamically
utilize distinct capabilities at each step. Unlike training-based Rein-
forcement Learning that optimizes policy weights, our approach
aims to identify a high-utility trajectory 𝑇under a finite inference
budget. The trajectory step-wise constructs the evidence set Eto-
ward generating a correct answer. We define the process as a tuple
(S,A,T,R):
•State SpaceS:Let𝑠𝑡∈Sdenote the state of the agent at step
𝑡. Crucially,𝑠𝑡is not merely a document index, but asemantic
snapshotof the reasoning progress. Formally, 𝑠𝑡={E𝑡,M𝑡,ℎ𝑡},
whereE𝑡represents the current evidence set, M𝑡represents
the unified memory (accumulated visual facts from E𝑡), andℎ𝑡
represents the reasoning history (the chain-of-thought generated
thus far).
3

Jiajun Pan et al.
•Action SpaceA:At each step 𝑡, the agent selects an action
𝑎𝑡∈A to interact with the environment. As detailed in Sec-
tion 4.1, actions are categorized into:Retrieve(retrieving pages),
Read(extracting new evidence into M𝑡), orReason(updating the
thought processℎ 𝑡).
•TransitionT:Executing action 𝑎𝑡on state𝑠𝑡transitions the
system to a new state 𝑠𝑡+1via a transition function: 𝑠𝑡+1←
F(𝑠𝑡,𝑎𝑡). A complete reasoning process forms a trajectory 𝑇=
(𝑠0,𝑎0,...,𝑠𝜏), which terminates when the agent determines suf-
ficient evidence has been gathered, yielding a final answer 𝑦
derived from𝑠 𝜏.
•RewardR:The environment provides feedback to evaluate tran-
sition quality. Since ground-truth labels for intermediate actions
are unavailable, the reward issparse and delayed: a non-zero
reward𝑅(𝑠 𝜏)is computed only at the terminal state𝑠 𝜏.
This formulation reveals the core difficulty: the space of possible
trajectories is combinatorial. For example, a simple 3-step reasoning
chain over 100 pages yields millions of potential [Retrieve →Read
→Reason] combinations. Greedy strategies can get stuck in local
optima (e.g., committing to the first “promising-looking” distractor).
We thus define the following ideal trajectory-selection objective:
Research Problem (Action Trajectory Optimization for
MDU,Atom).Given a query 𝑞and documentD, the ideal action
trajectory𝑇∗is defined as the trajectory that maximizes expected
reward:
𝑇∗=arg max𝑇∈TE[𝑅(𝑇)].(1)
MCTS-based Value Estimation forAtom.Directly solving this
objective is intractable due to the sparse, delayed reward 𝑅(𝑇) . We
cannot wait until the end of a trajectory to know if a retrieval step
was useful. Thus, the objective above should be read as an ideal
target for inference-time trajectory selection, while the practical
challenge is to estimate the utility of partial trajectories under a
finite budget. To bridge this gap,Atomadopts Monte Carlo Tree
Search (MCTS) as anonline value estimator. Unlike standard MCTS
in games where states are fully observable,Atomoperates in a
Latent Belief Space, a probabilistic manifold where the true “state”
(the answer location) is hidden. To make this search tractable, we
instantiate the search structure as follows.
Definition 2 (Semantic Belief Tree).We instantiate the search
space as aSemantic Belief Treewhere each node represents a cumu-
lative reasoning state. A node is defined as a tuple⟨𝑠,𝑁(𝑠),𝑉(𝑠)⟩:
(1)𝑠∈S is the reasoning state (encompassing current evidence E
and memoryM);
(2)𝑁(𝑠)is the visit count, tracking exploration density; and
(3)𝑉(𝑠)is𝑠’sestimated value, approximatingE[𝑅(𝑇|𝑠)].
Contextual variables 𝑞andDserve as global constants, and edges
represent atomic actions 𝑎∈A . The value estimates 𝑉(𝑠) are dy-
namically updated viabackpropagation, where the terminal reward
𝑅(𝑠𝜏)from a completed trajectory is propagated to all ancestor nodes
to refine the utility of the reasoning path.
4 TheAtomFramework
We proposeAtom, a training-free framework that reformulates
MDU as a dynamic trajectory optimization problem. The core in-
tuition stems from theSeparation of Concernsprinciple: complexvisual reasoning requires distinct modules for perception, memory
search, and executive function. Unlike standard end-to-end mod-
els that entangle these capabilities,Atomdecouples the reasoning
pipeline into a closed-loop system (see Figure 2) where a central
planner orchestrates a specialized action space:
•Atomic Action Space(Figure 2 Left) provides the executable
operators designed for the planner. The Retrieve module de-
composes high-level intent into targeted sub-queries to escape
local similarity traps. The Read module parses visual pages into
a structured, dual-layer unified memory (separating objective
visual facts from subjective conclusions). Finally, the Reason
module synthesizes insights from memory to update the global
reasoning plan, steering the agent toward the final answer.
•Visual-Semantic Lookahead Planner(Figure 2 Right) acts
as the central executive, navigating the probabilistic belief tree
to select a high-utility action sequence under a finite budget.
The planner operates through a dynamic, continuous cycle: ①
Selection & Expansionbalances exploration and exploitation
to identify the most promising next step; ②Simulation“looks
ahead” by hypothetically playing out future reasoning steps to
estimate a path’s potential success; and ③Backpropagation
propagates the estimated value, combining retrieval quality and
answer confidence, upward to refine the agent’s decision-making
strategy.
This architecture unlocks the latent reasoning power of off-the-
shelf MLLMs, allowing performance to benefit from the test-time
compute budget. In the remainder of this section, we detail the
specific design of actions in Section 4.1 and VSLP in Section 4.2.
4.1 Atomic Action Space Design
To navigate the complex document environment effectively, we
define three specialized operators that map high-level goals to exe-
cutable steps. These actions are designed to decouple the cognitive
load of retrieval, read and reasoning.
1.Retrieve Action. Standard retrieval often fails due toDistractor
Flooding, where pages sharing high lexical overlap crowd out true
evidence. To refresh the evidence set E𝑡+1,Retrieve executes the
following steps:
(1)Entity Split & Decomposition: The intent is parsed into fine-
grained sub-questions (e.g., “Revenue Table of 2011”, “Revenue
Table of 2012”). This design is intended to reduce competition
from superficial matches and improve coverage of multi-hop
constraints. We employ ColPali [ 7] to perform independent
retrieval for each sub-query.
(2)VLM Reranking & Adaptive Filtering: Retrieved candidates
are scored by a VLM reranker. To avoid the noise inherent in
fixed top-𝑘cutoffs, we apply adaptive max-spectral-gap thresh-
olding on the relevance scores. This adaptively separates the
high-confidence “signal” subset from the “noise” tail, keeping
the updated evidence setE 𝑡+1focused (see Appendix A.4).
2.Read Action. The challenge ofScattered Informationrequires the
agent to hold partial information without premature closure. Read
parses retrieved visual data into the unified memoryM 𝑡:
M𝑡+1←Read(ℎ 𝑡,E𝑡)∪M𝑡.(2)
4

Retrieve, Read, or Reason? Dynamic Action Trajectory Optimization for Multimodal Document Understanding
Node
Expanding NodeSimulated Node
SimulationTaken Action
Selected ActionEvidence
UnifiedMemoryDual-Layer Evidencer
VisualFact
VisualConclusionRead Action
…BackpropagationSimulation
Mem1:Applegetshighestin 2012-15Mem2:Applegetshighestin 2011
RolloutSelection & Expansion
Retrieve
Read
ReasonVF:Apple occupy 75%in2011
VC:Apple gets highest in 2011
<ans> Apple </ans>
Rp: 0.8Ro: 0.9R(𝑠𝜏): 0.85Terminal Node
Root NodeVisual-Semantic Lookahead Planner
Backpropagation
UpdateHistory LLM
InsightIntent
Reason Action
SearchConstraint
Question
Entity SplitRetrieveAction
IntentSub-query
Sub-query
Decomposition
VLMReranking
ReasoningHistoryATOM Action Space Design
VLMUpdateEvidenceUpdateMemory
Thought:In 2011-15, each year Apple accounts for the highest 
Intent:<ans> Apple </ans>
Figure 2:AtomFramework Overview: (Left) Retrieve ,Read, and Reason update a dual-layer Unified Memory along each trajectory.
(Right) VSLP selects, simulates, and backpropagates hybrid values over candidate trajectories.
Directly generating a high-level answer based on partial evidence
is hazardous. To this end, we design Read to produce aDual-Layer
Evidencer, conditioned on the current exploration intent:
(1)Visual Facts (Objective): Raw, verifiable extractions (e.g., spe-
cific cell values, axis labels, or OCR snippets). These serve as
immutable building blocks for downstream logic.
(2)Visual Conclusions (Subjective): Intent-conditioned synthe-
sis (e.g., “Apple had the highest revenue in 2011”).
By maintaining this duality, the planner can distinguish between
what the document explicitly states(Facts) andwhat the model infers
(Conclusions), robustly piecing together scattered evidence across
multiple reasoning steps. Our ablation studies in Section 5.3 show
that this combination performs better than using conclusions alone
in the evaluated setting.
3.Reason Action. This action functions as the “brain” of the agent.
It does not interact with the document but operates on theunified
memoryM𝑡to update the reasoning history ℎ𝑡. Its primary role
is to synthesize step-wise insights from collected evidence and
formulate precise next-step requirements (exploration intents):
ℎ𝑡+1←Reason(ℎ 𝑡,M𝑡)∪ℎ𝑡.(3)
Crucially, this action performsCross-Modal Query Transformation.
It translates high-level semantic gaps (e.g., “brand with highest
revenue”), which often fail in vector space, into structural Search
Constraints (e.g., “locate tables containing revenue information”),
effectively bridging theAlignment Gap.
Example 2.User Query ⇒“Which mobile phone brand had the
highest revenue between 2011 and 2015?”Alignment Gap ⇒The
document contains no single sentence stating the answer; relying on
semantic similarity yields irrelevant marketing text.Action Output
⇒Reasonsynthesizes a structural constraint as follows.
Insight: I need Revenue Data for each year. Intent:
“Revenue Table or Chart from 2011 to 2015”.4.2 Visual-Semantic Lookahead Planner
Building on the formulation in Section 3, we treat long-context
MDU as a dynamic action trajectory optimization problem over a
probabilistic belief space. The core challenge lies in the non-convex
nature of the search landscape: a greedy agent easily gravitates
toward local optima, i.e., the “similarity traps” where visual dis-
tractors mimic relevant evidence. To overcome this, we employ
a search-based inference strategy in our planner that estimates
the long-termValue of Information(VoI) for intermediate actions.
Unlike standard MCTS, which operates on fully observable game
states, our planner navigates a Semantic Belief Tree in which each
node𝑠={E,M,ℎ} represents a snapshot of the agent’s partial
understanding. The planner orchestrates the atomic action space
A={Retrieve,Read,Reason} via a three-phase optimization loop
(Figure 2 Right) that allocates a finite exploration budget across
candidate trajectories. A detailed description of the VSLP procedure
is provided in Appendix A.1.
①Selection & Expansion. The planner traverses the belief tree
from the root 𝑠0to identify the most promising frontier for ex-
ploration. To balance the exploitation of high-likelihood evidence
paths against the exploration of uncertain document sections, we
employ the Upper Confidence Bound for Trees (UCT) criterion. At
each node𝑠 𝑡, the planner selects the action𝑎∗that maximizes:
𝑎∗=arg max
𝑎∈A(︄
ˆ︁𝑄(𝑠𝑡,𝑎)+𝐶·√︄
ln max{1,𝑁(𝑠 𝑡)}
max{1,𝑁(𝑠 𝑡,𝑎)})︄
,(4)
where𝑄(𝑠𝑡,𝑎)estimates the expected solvability of the path, 𝐶is
the UCT exploration constant, and the second term provides an
exploration bonus inversely proportional to visit count 𝑁. For an
unvisited edge, ˆ︁𝑄(𝑠𝑡,𝑎)= 0.5; otherwise, ˆ︁𝑄(𝑠𝑡,𝑎)=𝑄(𝑠 𝑡,𝑎). The
max{ 1,·}terms define the zero-visit case without forcing unvisited
actions to be expanded first. This selection policy effectively con-
structs anasymmetric search tree, allocating computational budget
preferentially to trajectories that exhibit high semantic alignment
5

Jiajun Pan et al.
with the query intent. Upon reaching a leaf, the algorithm expands
by executing the selected atomic action (e.g., Retrieve ), instantiat-
ing the new child node𝑠 𝑡+1.
②Simulation. To estimate the reward of the newly expanded node
𝑠𝑡+1without the cost of exhaustive search, we execute aHypothesis
Verification Rollout. Unlike the tree search phase, this simulation
employs a lightweight Policy Model to perform a stochastic depth-
limited rollout. Specifically, the rollout policy 𝜋(𝑎|𝑠𝑡)is defined
as the normalized action distribution produced by the lightweight
policy model described in Appendix A.3. At each rollout state, the
model’s option-token probabilities are normalized over Retrieve ,
Read , andReason , and the next action is sampled from the resulting
categorical distribution. The policy autonomously predicts and
executes a sequence of actions until a Reason decision point or a
terminal state is reached.
Early Termination Design: We terminate a rollout when the policy
selectsReason , which synthesizes the current Unified Memory into
a provisional conclusion or next-step intent. This action provides a
natural “decision point” for evaluating the accumulated evidence,
rather than implying that the query has already been solved. The
resulting hybrid reward is immediately backpropagated, allowing
UCT to favor well-supported trajectories and deprioritize weak ones.
Thus, the rollout serves as a diagnostic probe:“If we commit to this
evidence path, how promising is it for producing a correct answer?”
Ablation studies in Section 5.3 show that this early-termination
strategy outperforms the greedy rolling out in the evaluated setting.
③Backpropagation. A critical bottleneck in open-ended reason-
ing is the Reward Sparsity Problem: intermediate actions (e.g., read-
ing a table) lack intrinsic ground truth. To provide dense supervi-
sion, we introduce aHybrid Value Functionthat combines evidence-
verification confidence with process quality. Upon terminating a
rollout at state𝑠 𝜏, we compute the trajectory reward𝑅(𝑠 𝜏):
𝑅(𝑠𝜏)←𝜂·𝑅𝑜+(1−𝜂)·𝑅𝑝,(5)
where the outcome reward 𝑅𝑜measures evidence-verification confi-
dence, whether the generated answer and reasoning are supported
by the accumulated visual evidence (set to 0 if no answer is derived);
and the process reward 𝑅𝑝is the average VLM Reranker relevance
score over all visual pages integrated into memory during the roll-
out (set to 0 for empty memory). The exact verification prompt and
its normalized option-token scoring are provided in Appendix A.2
and Equation (8). This composite formulation provides a heuristic
trajectory-level value signal: even if a trajectory fails to yield a
conclusive answer ( 𝑅𝑜=0),𝑅𝑝supplies evidence-quality feedback
intended to help distinguish irrelevant paths from promising but in-
complete paths. This reward is backpropagated to update 𝑄(𝑠,𝑎) for
all ancestor nodes, refining the search toward high VOI trajectories.
Search Termination. The procedure concludes upon accumulating
a preset quota of terminal trajectories. A trajectory terminates
when it either generates a conclusive answer <ans> (viaReason ) or
reaches the maximum allowable depth. A depth-limited trajectory
without an answer receives 𝑅𝑜=0. The final answer is selected
from the terminal node with the highest combined reward.4.3 Technical Discussions
MDU-Specific Search Design.Atombuilds on MCTS with three
design choices tailored to multimodal document reasoning. First,
we redefine thestate spacefrom static boards to a dynamicunified
memory, optimizing for Information Completeness rather than sim-
ple progression. Second, we replace stochastic simulation with a
Lookahead-as-Evaluationmechanism; by enforcing early termina-
tion, we create a “validity probe” that reduces additional free-form
generation after an answer first appears, aiming to limit Propa-
gated Misguidance. Third, we address sparserewardsvia ahybrid
value function, fusing evidence quality with outcome confidence to
provide a heuristic signal for navigating theParadox of Path Length.
Complexity Analysis. We formally analyze the inference cost,
lettingcdenote the average combined cost of retrieval, reading,
and reasoning, and c𝜋denote the lightweight policy cost (where
c𝜋≪c). Standard iterative RAG executes a linear chain. Given
a step limit ℓ, its complexity is O(ℓ·c) . In contrast,Atomcon-
structs a search tree with effective breadth𝐵(i.e., number of next-
step explores) and average search depth 𝑑, yieldingO(𝐵·𝑑·c) .
WhileAtomincurs a higher absolute cost, the experiments evaluate
whether this trade-off produces useful accuracy gains under the
tested budgets. As evidenced by the cost-effectiveness analysis in
Figure 4(b), higher token consumption by iterative RAG methods
such as MDocAgent [ 9] does not consistently produce proportional
performance gains in the evaluated setting. Our ablation study
(Section 5.3) compares VSLP with a planning-style greedy vari-
ant that retains the same action modules and default settings but
removes VSLP lookahead; VSLP improves accuracy by 5.04 per-
centage points in this experiment. Together, these results suggest
that explicit lookahead uses the additional inference budget more
effectively than greedy execution in this experiment.
5 Experiments
Our empirical study onAtomaims to address:
•RQ1: CanAtomoutperform SOTA one-shot and iterative RAG
baselines across diverse MDU benchmarks? (Section 5.2)
•RQ2: What is the individual contribution of the specialized
atomic actions and the Lookahead Planner? (Section 5.3)
•RQ3: How does performance scale with retrieval budget and
what is the cost-benefit analysis? (Section 5.4)
5.1 Experiment Setup
Baselines. We compareAtomagainst five SOTA MDU approaches
of two distinct RAG paradigms:
•One-shot RAG: (1)Frag[ 13] employs a VLM-based scorer to
rank document pages globally, while (2)M3DocRag[ 4] utilizes
dense visual retrieval.
•Iterative RAG: (3)MDocAgent[ 9] hybridizes visual and textual
retrieval within a multi-agent framework, whereas (4)Simple-
Doc[ 16] uses an LLM to iteratively plan and refine retrieval
queries based on page-level summaries. (5)Sleuth[ 23] per-
forms agentic MDU information extraction. As no official imple-
mentation ofSleuthwas available, we report our reproduction
under the same experimental setup (see Appendix B.1).
6

Retrieve, Read, or Reason? Dynamic Action Trajectory Optimization for Multimodal Document Understanding
Table 1: Comparison on four multimodal benchmarks and their averages using GLM-4.6V and Qwen2.5-VL backbones. We report
Accuracy (Acc., unit: %) and Retrieval Hit Rate (Hit, unit: %). Subscripts denote gaps vs. the best baseline (gain / decline). Bold
indicates best results. ForPaperTabandFetaTabdatasets without ground truth pages, Hit is omitted.
Backbone MethodMMLongBench LongDocURL PaperTab FetaTab Avg.
Acc. Hit Acc. Hit Acc. Acc. Acc.
Qwen-LongFullDoc53.75 100 58.57 100 38.42 73.76 56.13
GPT-5.2FullDoc61.96 100 66.11 100 55.73 77.78 65.40
Qwen3-30BZeroShot(text) 17.32 0 6.80 0 4.33 5.22 8.42
GLM-4.6VZeroShot17.23 0 10.06 0 3.31 5.02 8.91
Oracle63.18 100 71.10 100 - - -
Frag58.11 74.56 64.73 65.99 50.13 76.87 62.46
M3DocRag57.84 75.74 65.42 72.79 42.98 71.35 59.40
MDocAgent56.19 75.74 62.06 72.79 52.93 70.18 60.34
SimpleDoc56.65 61.89 63.44 59.01 47.07 69.78 59.24
Sleuth55.09 75.74 62.84 72.79 43.00 71.06 58.00
Atom(Ours) 63.06+4.95 78.58+2.84 68.77+3.35 74.34+1.55 55.97+3.04 77.26+0.39 66.27+3.81
Qwen2.5-VLZeroShot22.27 0 7.09 0 0.25 1.38 7.75
Oracle61.78 100 71.31 100 - - -
Frag50.8383.0860.77 73.1048.3572.34 58.07
M3DocRag44.91 75.74 62.80 72.79 39.19 70.18 54.27
MDocAgent51.33 75.74 67.96 72.79 41.48 73.84 58.65
SimpleDoc49.13 51.24 66.67 61.60 45.55 69.39 57.69
Sleuth46.93 75.74 64.30 72.79 45.04 66.73 55.75
Atom(Ours) 58.39+7.06 81.30−1.78 70.28+2.32 74.05+0.95 46.19−2.16 74.21+0.37 62.27+3.62
To bound performance capabilities, we also include: (6)ZeroShot
where the backbone answers solely via parametric knowledge, as-
sessing the base hallucination rate, and (7)Oracle, where the
backbone is provided with ground-truth evidence, establishing the
theoretical reasoning ceiling independent of retrieval. We further
include (8)FullDoc, a closed-source reference setting in which the
entire PDF is directly provided to either Qwen-Long orGPT-5.2 for
question answering, without an explicit retrieval stage. Its Hit Rate
is 100 by construction because every document page is included.
Datasets and Evaluation Protocols. Following established proto-
cols [ 16], we evaluate performance on four large-scale benchmarks
that stress-test distinct MDU capabilities:
•Long-Context Reasoning: We employMMLongBench[ 26] (Avg.
47.7 pages per document) andLongDocURL[ 5] (Avg. 86.6
pages), which challenge LLMs with extreme page lengths and
complex evidence across dense text, charts, and layouts.
•Table-Centric Question Answering: We utilizePaperTab[ 15]
(Avg. 11.0 pages) andFetaTab[ 15] (Avg. 14.9 pages), specialized
datasets focusing on structured data extraction from scientific
papers and open-domain tables, respectively.
We employ two rigorous metrics to assess reasoning and re-
trieval quality. (1)Answer Quality (Binary Accuracy)is judged
byGPT-5.2 at temperature 0; (2)Localization Quality (Hit Rate)
requiresallgold pages and is unavailable for the table datasets.
Since PaperTab and FetaTab do not provide page-level ground-truth
annotations, Hit Rate is not applicable to these datasets. Dataset
statistics remain in Appendix B.1, and the judge prompt and cross-
judge agreement analysis are in Appendix B.3.10.
Implementation Details.
All methods use ColQwen-2.5 for visual retrieval;MDocA-
gentadditionally retains ColBERTv2 [32]. ForRead , we use
GLM-4.6V(-Flash-9B) [37] orQwen2.5-VL(-Instruct-32B) [1],
whileQwen3-30B(-A3B-Thinking) [40] performs Reason and
Retrieve .Atomuses at most three terminal trajectories, depthsix, and validation-tuned 𝜂=0.5. All methods share a cap of 𝑘=9
unique pages unless stated otherwise.
For reproduction, we provide system prompts in Appendix A.2
and a detailed dataset and baseline description in Appendix B.1.
5.2 Overall Comparison (RQ1)
Table 1 presents a comprehensive evaluation ofAtomagainst state-
of-the-art across four benchmarks. By testing on two distinct back-
bones (GLM-4.6V andQwen2.5-VL ), we show that our trajectory op-
timization framework achieves strong average performance across
the tested model backbones. Clearly, the Qwen3-30B text-onlyZe-
roShotbaseline in Table 1 falters (Avg. Acc. <9%), illustrating the
importance of effective retrieval and grounding of visual evidence.
Average Performance Across Backbones.Atomachieves the
highest average accuracy in both controlled visual-backbone set-
tings, outperforming one-shot and iterative baselines. With GLM-4.6V ,
Atomreaches66.27%, exceeding the strongest baseline,Frag, by
+3.81%; with Qwen2.5-VL , it surpasses the best competitor,MDocA-
gent, by+3.62%. Moreover, our training-free system, which com-
bines a 9B GLM-4.6V visual backbone with a Qwen3-30B textual
backbone, outperforms theFullDocreferences based on strong
proprietary long-context models, despite the latter receiving the
entire PDF as input ( Qwen-Long : 56.13%; GPT-5.2 : 65.40%). This
comparison further demonstrates the effectiveness of our methods.
The accuracy gains are also supported by stronger evidence local-
ization: onMMLongBench,Atomimproves Hit Rate by+2.84%in
theGLM-4.6V setting, indicating more reliable evidence discovery
than the competing baselines.
Performance in Long-Context Settings. The advantages ofAtom
are most pronounced onMMLongBenchandLongDocURL, datasets
characterized by extreme length and high distractor density. On
MMLongBench,Atomoutperforms the best baselines by+4.95%
(GLM) and+7.06%( Qwen ). OnLongDocURL, our method achieves
accuracies (68.77% and 70.28%) close to theOracleupper bounds
(71.10% and 71.31%) in the evaluated setting. In complex multimodal
7

Jiajun Pan et al.
Table 2: Ablation analysis onMMLongBenchand GLM-4.6V .
Average token consumption is reported in thousands.
Variant Acc. (Δ) Tokens (k)
Atom(Full) 63.06(-) 308.0
————Ablation on Atomic Action Space————
w/oRetrieve(Entity Split & Decomposition) 58.94 (-4.12) 313.2
w/oRead(Visual Facts) 59.12 (-3.94) 290.6
w/oRead(Visual Conclusions) 56.19 (-6.87) 297.3
w/oReason(Search Constraints) 61.50 (-1.56) 305.4
————Ablation on Planning Policy————
w/o Visual-Semantic Lookahead (VSLP) 58.02 (-5.04) 212.0
w/o Early Termination (Rollout) 60.31 (-2.75) 317.5
documents, the lookahead and memory mechanisms ofAtommiti-
gate myopic retrieval decisions and the accumulation of irrelevant
evidence. This enables more reliable evidence localization and rea-
soning than the competing baselines.
Structured Data Reasoning. On table-centric datasets,Atom
achieves mixed but competitive results. For GLM,Atomoutperforms
MDocAgentonPaperTabby+3.04%. We acknowledge a slight
performance dip onPaperTabwith Qwen (-2.16% vs.Frag); this is
expected, asFrag’s brute-force scoring is effective for purely ex-
tractive tasks in smaller search spaces. However, onFetaTab, which
requires complex multi-hop reasoning over tables,Atomregains
the lead across both backbones. This suggests that while simple
scoring suffices for extraction, our dual-layer evidence (Facts + Con-
clusions) provides the necessary abstraction for complex reasoning.
Precision–Recall Trade-off. Iterative baselines such asSimple-
DocandMDocAgentoutperform the staticM3DocRagbaseline by
4.38% on average with Qwen2.5-VL , but show no comparable advan-
tage with GLM-4.6V . This backbone-dependent pattern suggests
a trade-off between retrieving broader evidence and preserving
relevance. By evaluating alternative trajectories,Atombetter bal-
ances exploration and exploitation, achieving the highest average
accuracy under both backbones. A detailed cost-benefit analysis is
provided in Section 5.4.
5.3 Ablation Studies (RQ2)
We analyzeAtom’s components onMMLongBench(Table 2), group-
ing variants intoAtomic Action SpaceandPlanning Policy. Refer to
Appendix B.2 for detailed definitions of the ablated variants.
Impact of Action Designs. The ablation results indicate that
Retrieve ,Read , andReason designs each contribute in this set-
ting. Notably, removing Visual Conclusions from Read produces
the largest performance decline ( −6.87%), suggesting that intent-
conditioned synthesis helps the reasoner bridge theSemantic Gap.
Removing Visual Facts leads to a3 .94%drop, suggesting that ob-
jective grounding contributes to answer accuracy by mitigating
hallucinatory artifacts. Furthermore, removing Entity Split & De-
composition in Retrieve reduces accuracy by4 .12%, suggesting
that fine-grained query decomposition helps mitigateDistractor
Floodingin this setting. Finally, Removing Search Constraints in
Reason (−1.56%) indicates a benefit from explicit sub-goal formula-
tion to translate high-level intent into actionable directives.
Impact of Planning Policy.We further investigate the contribu-
tion of our search-based inference framework. Replacing VSLP witha greedy action policy (w/o VSLP) reduces accuracy from 63.06%
to 58.02%. Both variants share the same maximum 18-step action
budget:Atomexplores up to three trajectories with six steps each,
whereas the greedy variant follows one trajectory until answering
or exhausting the budget. Their realized compute differs because
the greedy policy may commit to an answer before exhausting the
available steps, leaving part of the assigned exploration budget
unused. The 5.04-point gain therefore reflects how the matched
action budget is organized and utilized. The full-answer rollout
variant provides complementary evidence. It consumes slightly
more tokens than the full method (317.5k vs. 308.0k) but reaches
60.31% accuracy, 2.75 points lower. Together, these ablations high-
light trajectory-level compute allocation and intermediate-state
evaluation as key factors in effective inference scaling.
5.4 Sensitivity and Efficiency Analysis (RQ3)
Impact of Retrieval Budget 𝑘. To investigate scalability, we con-
duct a sensitivity analysis by varying the retrieval budget 𝑘∈
{3,6,9,12}. Figure 3 shows two trends: (1)Positive Scaling Trend:
Atomimproves over the tested range and peaks at63.24%( 𝑘=12).
Unlike static baselines (M3DocRag,Frag) that saturate or degrade
after𝑘=9, this trend suggests that unified memory and adaptive
filtering help use the larger evidence budget in this setting. (2)
High-Efficiency Recall: WhileFragachieves a marginally higher
Hit Rate at 𝑘= 12using all 12 pages,Atomobtains comparable
recall while processing fewer pages (9.07vs. 12.00), indicating that
the planner prunes some low-value evidence before answering.
Impact of Reward Balancing Factor 𝜂.We analyze the hyper-
parameter𝜂(Equation (5)), which balances outcome and process
rewards. Figure 4(a) shows a bell-shaped performance curve peak-
ing at𝜂=0.5. Relying exclusively on outcome rewards ( 𝜂=1.0)
reduces performance to 61.93%, indicating that the process signal is
useful for guiding search in this setting.Atomremains above 62%
accuracy over the tested range𝜂∈[0.25,0.75].
Cost-Benefit.Figure 4(b) reports token consumption together
with accuracy.Atomincurs higher inference overhead than stan-
dard baselines but improves average accuracy by 3.81 % over the
strongest controlled baseline. In the candidate-count-aligned com-
parison in Appendix B.3.7,Atomachieves 63.06% accuracy with
308k tokens, outperforming three-runFragwith an LLM selector
(59.12%, 331.8k tokens). This result suggests that the gain arises
from structured trajectory exploration and selection, rather than
token volume alone. Furthermore, the cost can be reduced through
KV caching because visual tokens dominate VLM reranking and
candidate pages remain fixed across sub-queries. We leave imple-
mentation and measurement of this optimization to future work.
We further report practical resource usage and measured runtime,
repeated-run stability, hybrid-reward reliability, judge robustness,
and full-dataset failure-mode validation in Appendix B.3.5–B.3.11.
6 Conclusion
We presentAtom, a training-free framework that reformulates
MDU as trajectory search over memory-centric actions. Its visual-
semantic lookahead planning with off-the-shelf MLLMs,Atom
improves evidence localization and reasoning in long multimodal
8

Retrieve, Read, or Reason? Dynamic Action Trajectory Optimization for Multimodal Document Understanding
3 6 9 12
k545658606264Accuracy (%)
(a) Accuracy
3 6 9 12
k0.550.600.650.700.750.800.85Hit Rate (%)
(b) Hit Rate
3 6 9 12
k024681012Used Page Num
(c) Used Page NumFRAG
M3DocRAG
MDocAgent
SimpleDoc
SLEUTH
Ours
Figure 3: Impact of Retrieval Budget 𝑘onMMLongBench( GLM-4.6V ): (a) Accuracy and (b) Hit Rate track generation and retrieval
quality, respectively; (c) Actual used pages processed by the VLM.Note:M3DocRag,MDocAgentandSleuthexhibit similar
trends due to shared retrieval components.
0.00 0.25 0.50 0.75 1.00
Hyperparameter η545658606264Accuracy (%)
(a) Sensitivity Analysis
FRAG
M3DocRAG MDocAgent SimpleDocSLEUTHOurs0100200300Avg. Tokens (k)(b) Cost-Benefit
Prompt Tokens
Compl. Tokens
Accuracy
545658606264
Accuracy (%)
Figure 4: Sensitivity and Efficiency: (a) Factor 𝜂vs. accuracy.
(b) Token consumption vs. performance trade-off.Prompt
andCompl.denote input and generated tokens, respectively.
documents. Experiments show that exploring alternative action
trajectories complements conventional RAG pipelines.
Our current study focuses on single-document MDU and pro-
vides empirical evidence under a finite inference budget; formal
convergence and regret guarantees remain open under dynamic
retrieval signals and perceptual errors. Future work will explore
more efficient search through caching and lightweight discrimi-
nators, strengthen execution consistency through deterministic
tools, and extend trajectory planning to broader multimodal and
multi-document QA settings.
Acknowledgments
This work was supported by the National Key Research and De-
velopment Program of China (Young Scientists Project, Grant No.
2025YFB4506800), the Fundamental and Interdisciplinary Disci-
plines Breakthrough Plan of the Ministry of Education of China
(JYB2025XDXM103), and Ant Group’s “Research on Memory-Aug-
mented, Personalized Medical Agents” project (AOR26081322771).
Huan Li is the corresponding author of this paper.
References
[1]Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai
Dang, Peng Wang, Shijie Wang, Jun Tang, et al .2025. Qwen2. 5-vl technical
report.arXiv preprint arXiv:2502.13923(2025).
[2]Jian Chen, Ruiyi Zhang, Yufan Zhou, Tong Yu, Franck Dernoncourt, Jiuxiang
Gu, Ryan A Rossi, Changyou Chen, and Tong Sun. 2024. SV-RAG: LoRA-
Contextualizing Adaptation of MLLMs for Long Document Understanding.arXiv
preprint arXiv:2411.01106(2024).
[3] Wenhu Chen, Hexiang Hu, Xi Chen, Pat Verga, and William Cohen. 2022. Murag:
Multimodal retrieval-augmented generator for open question answering over
images and text. InProceedings of the 2022 Conference on Empirical Methods in
Natural Language Processing. 5558–5570.[4]Jaemin Cho, Debanjan Mahata, Ozan Irsoy, Yujie He, and Mohit Bansal. 2024.
M3docrag: Multi-modal retrieval is what you need for multi-page multi-
document understanding.arXiv preprint arXiv:2411.04952(2024).
[5]Chao Deng, Jiale Yuan, Pi Bu, Peijie Wang, Zhong-Zhi Li, Jian Xu, Xiao-Hui
Li, Yuan Gao, Jun Song, Bo Zheng, et al .2025. Longdocurl: a comprehensive
multimodal long document benchmark integrating understanding, reasoning,
and locating. InProceedings of the 63rd Annual Meeting of the Association for
Computational Linguistics (Volume 1: Long Papers). 1135–1159.
[6] Yihao Ding, Zhe Huang, Runlin Wang, YanHang Zhang, Xianru Chen, Yuzhong
Ma, Hyunsuk Chung, and Soyeon Caren Han. 2022. V-doc: Visual questions
answers with documents. InProceedings of the IEEE/CVF conference on computer
vision and pattern recognition. 21492–21498.
[7] Manuel Faysse, Hugues Sibille, Tony Wu, Bilel Omrani, Gautier Viaud, Céline
Hudelot, and Pierre Colombo. 2024. Colpali: Efficient document retrieval with
vision language models.arXiv preprint arXiv:2407.01449(2024).
[8] Luyu Gao, Xueguang Ma, Jimmy Lin, and Jamie Callan. 2023. Precise Zero-Shot
Dense Retrieval without Relevance Labels. InProceedings of the 61st Annual
Meeting of the Association for Computational Linguistics (Volume 1: Long Papers).
Association for Computational Linguistics, 1762–1777.
[9] Siwei Han, Peng Xia, Ruiyi Zhang, Tong Sun, Yun Li, Hongtu Zhu, and Huaxiu
Yao. 2025. Mdocagent: A multi-modal multi-agent framework for document
understanding.arXiv preprint arXiv:2503.13964(2025).
[10] Ting-Yao Hsu, C Lee Giles, and Ting-Hao Huang. 2021. SciCap: Generating
captions for scientific figures. InFindings of the Association for Computational
Linguistics: EMNLP 2021. 3258–3264.
[11] Anwen Hu, Haiyang Xu, Liang Zhang, Jiabo Ye, Ming Yan, Ji Zhang, Qin Jin, Fei
Huang, and Jingren Zhou. 2024. mplug-docowl2: High-resolution compressing
for ocr-free multi-page document understanding.arXiv preprint arXiv:2409.03420
(2024).
[12] Ziniu Hu, Ahmet Iscen, Chen Sun, Zirui Wang, Kai-Wei Chang, Yizhou Sun,
Cordelia Schmid, David A Ross, and Alireza Fathi. 2023. Reveal: Retrieval-
augmented visual-language pre-training with multi-source multimodal knowl-
edge memory. InProceedings of the IEEE/CVF conference on computer vision and
pattern recognition. 23369–23379.
[13] De-An Huang, Subhashree Radhakrishnan, Zhiding Yu, and Jan Kautz. 2025.
FRAG: Frame Selection Augmented Generation for Long Video and Long Docu-
ment Understanding.arXiv preprint arXiv:2504.17447(2025).
[14] Yupan Huang, Tengchao Lv, Lei Cui, Yutong Lu, and Furu Wei. 2022. Layoutlmv3:
Pre-training for document ai with unified text and image masking. InProceedings
of the 30th ACM international conference on multimedia. 4083–4091.
[15] Yulong Hui, Yao Lu, and Huanchen Zhang. 2024. Uda: A benchmark suite for
retrieval augmented generation in real-world document analysis.Advances in
Neural Information Processing Systems37 (2024), 67200–67217.
[16] Chelsi Jain, Yiran Wu, Yifan Zeng, Jiale Liu, Zhenwen Shao, Qingyun Wu,
Huazheng Wang, et al .2025. SimpleDoc: Multi-Modal Document Understand-
ing with Dual-Cue Page Retrieval and Iterative Refinement.arXiv preprint
arXiv:2506.14035(2025).
[17] Zhouyu Jiang, Mengshu Sun, Lei Liang, and Zhiqiang Zhang. 2025. Retrieve,
summarize, plan: Advancing multi-hop question answering with an iterative
approach. InCompanion Proceedings of the ACM on Web Conference 2025. 1677–
1686.
[18] Vladimir Karpukhin, Barlas Oguz, Sewon Min, Patrick Lewis, Ledell Wu, Sergey
Edunov, Danqi Chen, and Wen-tau Yih. 2020. Dense Passage Retrieval for Open-
Domain Question Answering. InProceedings of the 2020 Conference on Empirical
Methods in Natural Language Processing (EMNLP). Association for Computational
Linguistics, 6769–6781. https://aclanthology.org/2020.emnlp-main.550/
[19] Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir
Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rock-
täschel, et al .2020. Retrieval-augmented generation for knowledge-intensive nlp
tasks.Advances in neural information processing systems33 (2020), 9459–9474.
9

Jiajun Pan et al.
[20] Weizhe Lin and Bill Byrne. 2022. Retrieval Augmented Visual Question Answer-
ing with Outside Knowledge. InProceedings of the 2022 Conference on Empirical
Methods in Natural Language Processing. 11238–11254.
[21] Weizhe Lin, Jinghong Chen, Jingbiao Mei, Alexandru Coca, and Bill Byrne. 2023.
Fine-grained late-interaction multi-modal retrieval for retrieval augmented visual
question answering.Advances in Neural Information Processing Systems36 (2023),
22820–22840.
[22] Weizhe Lin, Jingbiao Mei, Jinghong Chen, and Bill Byrne. 2024. PreFLMR: Scaling
Up Fine-Grained Late-Interaction Multi-modal Retrievers. InProceedings of the
62nd Annual Meeting of the Association for Computational Linguistics (Volume 1:
Long Papers). 5294–5316.
[23] Keliang Liu, Zizhi Chen, Mingcheng Li, Jingqun Tang, Dingkang Yang, and Lihua
Zhang. 2026. Resolving evidence sparsity: Agentic context engineering for long-
document understanding. InProceedings of the IEEE/CVF Conference on Computer
Vision and Pattern Recognition. 19452–19462.
[24] Jinghui Lu, Haiyang Yu, Yanjie Wang, Yongjie Ye, Jingqun Tang, Ziwei Yang,
Binghong Wu, Qi Liu, Hao Feng, Han Wang, et al .2024. A bounding box is worth
one token: Interleaving layout and text in a large language model for document
understanding.arXiv preprint arXiv:2407.01976(2024).
[25] Xueguang Ma, Sheng-Chieh Lin, Minghan Li, Wenhu Chen, and Jimmy Lin.
2024. Unifying Multimodal Retrieval via Document Screenshot Embedding. In
Proceedings of the 2024 Conference on Empirical Methods in Natural Language
Processing. 6492–6505.
[26] Yubo Ma, Yuhang Zang, Liangyu Chen, Meiqi Chen, Yizhu Jiao, Xinze Li, Xinyuan
Lu, Ziyu Liu, Yan Ma, Xiaoyi Dong, et al .2024. Mmlongbench-doc: Benchmarking
long-context document understanding with visualizations.Advances in Neural
Information Processing Systems37 (2024), 95963–96010.
[27] Kenneth Marino, Mohammad Rastegari, Ali Farhadi, and Roozbeh Mottaghi. 2019.
Ok-vqa: A visual question answering benchmark requiring external knowledge.
InProceedings of the IEEE/cvf conference on computer vision and pattern recognition.
3195–3204.
[28] Ahmed Masry, Xuan Long Do, Jia Qing Tan, Shafiq Joty, and Enamul Hoque.
2022. Chartqa: A benchmark for question answering about charts with visual
and logical reasoning. InFindings of the association for computational linguistics:
ACL 2022. 2263–2279.
[29] Minesh Mathew, Dimosthenis Karatzas, and CV Jawahar. 2021. Docvqa: A dataset
for vqa on document images. InProceedings of the IEEE/CVF winter conference on
applications of computer vision. 2200–2209.
[30] Jason Obeid and Enamul Hoque. 2020. Chart-to-Text: Generating Natural Lan-
guage Descriptions for Charts by Adapting the Transformer Model. InProceedings
of the 13th International Conference on Natural Language Generation. 138–147.
[31] Rui Pan, Yinwei Dai, Zhihao Zhang, Gabriele Oliaro, Zhihao Jia, and Ravi Ne-
travali. 2025. Specreason: Fast and accurate inference-time compute via specula-
tive reasoning.arXiv preprint arXiv:2504.07891(2025).
[32] Keshav Santhanam, Omar Khattab, Jon Saad-Falcon, Christopher Potts, and Matei
Zaharia. 2022. Colbertv2: Effective and efficient retrieval via lightweight late
interaction. InProceedings of the 2022 Conference of the North American Chapter
of the Association for Computational Linguistics: Human Language Technologies.
3715–3734.
[33] Dustin Schwenk, Apoorv Khandelwal, Christopher Clark, Kenneth Marino, and
Roozbeh Mottaghi. 2022. A-okvqa: A benchmark for visual question answering
using world knowledge. InEuropean conference on computer vision. Springer,
146–162.
[34] Zhihong Shao, Yeyun Gong, Yelong Shen, Minlie Huang, Nan Duan, and Weizhu
Chen. 2023. Enhancing Retrieval-Augmented Large Language Models with
Iterative Retrieval-Generation Synergy. InFindings of the Association for Compu-
tational Linguistics: EMNLP 2023. 9248–9274.
[35] Ryota Tanaka, Kyosuke Nishida, Kosuke Nishida, Taku Hasegawa, Itsumi Saito,
and Kuniko Saito. 2023. Slidevqa: A dataset for document visual question an-
swering on multiple images. InProceedings of the AAAI Conference on Artificial
Intelligence, Vol. 37. 13636–13645.
[36] Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot, and Ashish Sabharwal.
2023. Interleaving retrieval with chain-of-thought reasoning for knowledge-
intensive multi-step questions. InProceedings of the 61st annual meeting of the
association for computational linguistics (volume 1: long papers). 10014–10037.
[37] V-Team et al .2025. GLM-4.5V and GLM-4.1V-Thinking: Towards
Versatile Multimodal Reasoning with Scalable Reinforcement Learning.
arXiv:2507.01006 [cs.CV] https://arxiv.org/abs/2507.01006
[38] Dongsheng Wang, Natraj Raman, Mathieu Sibue, Zhiqiang Ma, Petr Babkin,
Simerjot Kaur, Yulong Pei, Armineh Nourbakhsh, and Xiaomo Liu. 2023. Docllm:
A layout-aware generative language model for multimodal document under-
standing.arXiv preprint arXiv:2401.00908(2023).
[39] Yiheng Xu, Minghao Li, Lei Cui, Shaohan Huang, Furu Wei, and Ming Zhou. 2020.
Layoutlm: Pre-training of text and layout for document image understanding.
InProceedings of the 26th ACM SIGKDD international conference on knowledge
discovery & data mining. 1192–1200.
[40] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng,
Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, et al .2025. Qwen3 technicalreport.arXiv preprint arXiv:2505.09388(2025).
[41] Shunyu Yao, Dian Yu, Jeffrey Zhao, Izhak Shafran, Tom Griffiths, Yuan Cao, and
Karthik Narasimhan. 2023. Tree of thoughts: Deliberate problem solving with
large language models.Advances in neural information processing systems36
(2023), 11809–11822.
[42] Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik R.
Narasimhan, and Yuan Cao. 2023. ReAct: Synergizing Reasoning and Acting in
Language Models. InThe Eleventh International Conference on Learning Represen-
tations, ICLR 2023, Kigali, Rwanda, May 1-5, 2023.
[43] Shi Yu, Chaoyue Tang, Bokai Xu, Junbo Cui, Junhao Ran, Yukun Yan, Zheng-
hao Liu, Shuo Wang, Xu Han, Zhiyuan Liu, et al .2024. Visrag: Vision-based
retrieval-augmented generation on multi-modality documents.arXiv preprint
arXiv:2410.10594(2024).
[44] Jiaxin Zhang, Wentao Yang, Songxuan Lai, Zecheng Xie, and Lianwen Jin. 2025.
Dockylin: A large multimodal model for visual document understanding with
efficient visual slimming. InProceedings of the AAAI Conference on Artificial
Intelligence, Vol. 39. 9923–9932.
[45] Andy Zhou, Kai Yan, Michal Shlapentokh-Rothman, Haohan Wang, and Yu-
Xiong Wang. 2024. Language agent tree search unifies reasoning, acting, and
planning in language models. InProceedings of the 41st International Conference
on Machine Learning. 62138–62160.
A Technical Details
A.1 Planner Algorithm and Default
Hyperparameters
Planner flow.Each iteration follows cached edges from the root
using UCT until it expands one previously unseen edge and, un-
less that edge is already a Reason evaluation boundary, samples a
depth-limited continuation with the policy model. The endpoint
receives the hybrid reward in Eq. (5), which is backpropagated as
a running-mean update along the visited path. Only a state that
emits a final answer or exhausts 𝑑maxis added to the terminal set
T; after𝑛terminal such trajectories are collected, the planner returns
the answer associated with the highest-reward terminal state.
Rollout boundary versus path termination.Selecting Reason
stops only the current rollout so that the provisional conclusion or
next-step intent can be evaluated and backpropagated immediately.
Unless that action emits the final-answer marker or reaches 𝑑max,
its resulting state is not terminal and does not count toward 𝑛terminal .
Because the transition is cached in the tree, a later UCT iteration
may revisit thisReasonstate and expand any legal child action.
The default 𝜂=0.5follows the validation trend in Figure 4(a),
where balancing evidence-verification confidence and process rel-
evance yields the best accuracy and remains robust over a broad
range of nearby values.
A.2 Prompt used inAtom
Entity Split & Decomposition Prompt ( Retrieve ). The core
mechanism of this prompt involves breaking down complex, multi-
entity user questions. By utilizingReasoning Historyto frame the
current retrieval intent andVisual Factsto discern entity correla-
tions within the document, this mechanism isolates retrieval targets.
Prompt for Entity Split & Decomposition
Role: Your task is to refine the original user question into
concise, retrieval-oriented sub-questions.
Input: - TheOriginal User Question. - TheLatest Rea-
soningthat may contain useful information for refinement.
-Visual Factthat may contain factual information directly
10

Retrieve, Read, or Reason? Dynamic Action Trajectory Optimization for Multimodal Document Understanding
Algorithm 1:Visual-Semantic Lookahead Planning
Require:Query𝑞, documentD,A={Retrieve,Read,Reason},
max depth𝑑 max, terminal quota𝑛 terminal ,𝐶uct,𝜂
Ensure:Selected answer𝑦∗
1Build root𝑠 0=⟨ℎ 0,E0,M 0⟩; init𝑁(𝑠)=𝑁(𝑠,𝑎)=0,𝑄(𝑠,𝑎)=0
2All three actions are legal at every nonterminal state (incl.𝑠 0)
3T←[]⊲path-terminal states in discovery order
4while|T|<𝑛 terminal do
5𝑠←𝑠 0;P←[];𝑏 eval←false
6while𝑠is nonterminal anddepth(𝑠)<𝑑 maxdo
7foreach𝑎∈Ado
8 ˆ︁𝑄(𝑠,𝑎)←0.5if𝑁(𝑠,𝑎)=0, else𝑄(𝑠,𝑎)
9𝑈(𝑠,𝑎)← ˆ︁𝑄(𝑠,𝑎)+𝐶 uct√︃
ln max{1,𝑁(𝑠)}
max{1,𝑁(𝑠,𝑎)}
10𝑎←arg max 𝑎∈A𝑈(𝑠,𝑎)⊲ties: larger𝜋(𝑎|𝑠)
11Append(𝑠,𝑎)toP
12ifchild(𝑠,𝑎)is undefinedthen
13𝑠′←F(𝑠,𝑎); cache𝑠′as child of(𝑠,𝑎)
14𝑠←𝑠′;𝑏eval←(𝑎=Reason);break⊲expand
15else
16𝑠←child(𝑠,𝑎)
17 whilenot𝑏evaland𝑠has no final answer and depth(𝑠)<𝑑 max
do
18 Obtain normalized action probabilities 𝜋(·|𝑠) from policy
19Sample𝑎∼Categorical(𝜋(·|𝑠))
20Append(𝑠,𝑎)toP;𝑠′←F(𝑠,𝑎); cache𝑠′aschild(𝑠,𝑎);
𝑠←𝑠′
21if𝑎=Reasonthen
22𝑏 eval←true⊲evaluate immediately
23𝑅𝑜←EvidenceVerify(𝑠)if an answer is produced, else0
24V 𝑠←{𝑝:𝑝is integrated intoM 𝑠}
25𝑅𝑝←|V 𝑠|−1∑︁
𝑝∈V 𝑠𝜎(𝑝,𝑞)if|V 𝑠|>0, else0
26𝑅←𝜂𝑅𝑜+(1−𝜂)𝑅𝑝
27foreach(𝑢,𝑎)∈Pdo
28𝑁(𝑢)←𝑁(𝑢)+1;𝑁(𝑢,𝑎)←𝑁(𝑢,𝑎)+1
29𝑄(𝑢,𝑎)←𝑄(𝑢,𝑎)+(︁𝑅−𝑄(𝑢,𝑎))︁/𝑁(𝑢,𝑎)
⊲undiscounted
30if𝑠has a final answer ordepth(𝑠)≥𝑑 maxthen
31Append(𝑠,𝑅,𝑅𝑜)toT
32returnanswer fromarg max (𝑠,𝑅,𝑅𝑜)∈T(𝑅,𝑅𝑜,−order(𝑠))
Table 3: Default planner hyperparameters. These values are
fixed across all datasets unless explicitly stated otherwise.
Component Default Setting
UCT exploration constant𝐶 uct=√
2
Max depth𝑑 max=6
Terminal trajectories𝑛 terminal =3
Reward mixing𝜂=0.5
Unvisited-edge value prior0.5
extracted from document images, which can be used for
entity splitting.Refinement Guidance: Follow these steps:
Step 1: Entity Identification & DecompositionIden-
tify all key entities (objects, keywords, visual elements, or
implicit concepts). Decompose the question if:
•Entities are in a parallel relationship.
•Entities likely appear in different document locations.
Step 2: Sub-question Generation & ValidationFor each
entity, generate a sub-question that:
•Focuses on a single retrieval target.
•Preserves essential constraints (time, scope, conditions).
Step 3: Reasoning-based RefinementUse the latest rea-
soning to further refine:
•Remove sub-questions already answered by the reason-
ing.
•Update sub-questions with new constraints or relation-
ships revealed by reasoning.
Strict Rules: 1. Split the question into multiple sub-
questions (max 3). 2. Keep rewritten questions concise
and optimized for search. 3. If refinement is impossible, use
the specified tag. 4. Donotoutput anything outside the
specified tags.
Output Format:
Single question:
<refined_question>...</refined_question>
Multiple sub-questions:
<refined_question>
<subparts>
<part id="1">...</part>
<part id="2">...</part>
<part id="3">...</part>
</subparts>
</refined_question>
If refinement is impossible:
<cannot_refine>...</cannot_refine>
Visual Fact Extraction Prompt ( Read). The core mechanism of
this prompt involves extracting verifiable data from visual elements.
Independent ofReasoning History, it solely responses with OCR-
extracted text or detailed descriptions of visual elements. The target
is to isolate objective factual content from images without the bias
of prior reasoning context.
Prompt For Visual Fact Extraction
Role: You are a Visual Information Extract Operator in a
multi-step decision procedure. You only need to do OCR
or provide detailed descriptions.
Objective: Analyze the provided document pages. Based
on the givenUser Question, do the following:
•ExtractVisual Facts, including OCR text paragraphs,
table contents, or detailed descriptions of figures/charts.
•You may first identify relevant regions in the pages, then
extract Visual Facts from those regions.
11

Jiajun Pan et al.
•Donotprovide the final answer. Only provide extracted
Visual Facts.
Required Output Format: Use Markdown format and use
###to separate the evidence section and the conclusion
section. Examples:
### From Table 1
<OCR of Table 1>
### From Paragraph
<OCR of the paragraph>
### From Figure 2
<detailed description of figure 2>
Visual Conclusion Generation Prompt ( Read). The core mecha-
nism of this prompt involves generating a visual conclusion based
on the intent derived fromReasoning History. It ensures that the
output synthesizes high-level semantic information conditioned on
current intents.
Read Action Prompt (Visual Conclusion)
Role: You are a helpful Visual Assistant.
Objective and Rules: Analyze the provided document
pages. Based on the givenUser Intent, do the following:
•Answer the user intent.
•If the current pages do not provide sufficient information,
stateINFORMATION IS INSUFFICIENT and specify what
information is needed.
Required Output Format: Use Markdown format and use
###to separate the evidence section and the conclusion
section. Example:
### Visual Conclusion
Your visual conclusion here, think step by step.
Update Reasoning History Prompt ( Reason ). The core mech-
anism of this prompt involves iteratively updating the reasoning
history. Drawing inspiration from the reasoning loop in ReAct [ 42],
this mechanism involves formulating “search constraints”, defined
as a combination of “Insight” (derived from current findings) and
“Intent” (for the next step), to construct and refine the reasoning
trajectory through iterative prompting.
Prompt for Updating Reasoning History
Role: You are a Step-wise Reasoning Operator in a complex
decision tree. Your goal is to solve the user’s question by
performing iterative reasoning steps.
Input: -Previous Reasoning: your past thinking steps. -
Visual Fact: newly returned tool output (e.g., visual lan-
guage model), which contains factual information directly
extracted from document images. You can always trust
these facts. -Visual Conclusion: reasoning information
produced by the visual language model. You should verifythese conclusions carefully based on the Visual Fact, as
they may contain errors.
Objective: Your task setting is multimodal document un-
derstanding. The document is visual; you cannot directly
see it, but you can obtain information from the tool. You op-
erate in an iterative loop ofInsight,Intent, andMemory.
- UseInsightto describe your thoughts about the question.
- UseIntentto describe what information you want. If you
have enough information to answer the question, provide
the answer inIntent. Otherwise, request more informa-
tion by describing your intent to the tool. -Memorywill
contain the current Visual Fact and Visual Conclusion.
Example:
•Question: What is the population of the capital of Aus-
tralia?
•Insight: I should find out the capital of Australia first,
then look up its population.
•Intent:<requirement> What is the capital of
Australia? </requirement>
You will be called again with:
•Memory: Australia is a country. The capital is Canberra.
You then output:
•Insight: The capital of Australia is Canberra. Now I need
to find out the population of Canberra.
•Intent:<requirement> What is the population of
Canberra? </requirement>
You will be called again with:
•Memory: The population of Canberra is 426,704 as of
2021.
You then output:
•Insight: The population of Canberra is 426,704 as of
2021. Therefore, the answer is 426,704.
•Intent:<answer> The population of the capital
of Australia is 426,704 as of 2021. </answer>
Output Format:
•Your action outputmustinclude either <requirement>
or<answer>tags.
Visual Scoring Prompt. The core mechanism of this prompt in-
volves constraining the LLM to generate a specific classification
token (see Section A.3). Consequently, we utilize the probability of
the predicted token as the final visual relevance score.
Prompt for Visual Scoring
Task: You will receive a question and an image. Review
the image and assess whether the image contains useful
information for the question.
Input:
Question: {question}
Instruction: Please answer withAorB:
•A: Yes, the image contains relevant information to the
question.
•B: No, the image does not contain relevant information.
12

Retrieve, Read, or Reason? Dynamic Action Trajectory Optimization for Multimodal Document Understanding
Constraint: Answer only with the option letterAorB.
Policy Model Prompt. The core mechanism of this prompt in-
volves constraining the LLM to generate a specific classification
token of action selection (see Section A.3). Thus we use the proba-
bility of each option token as the final selection probability.
Prompt for Policy Model
Task: You will receive a question, a reasoning history to the
question, and a unified memory as supplement information.
Review and select an action for future process.
Input:
Question: {question}
Reasoning History: {reasoning_history}
Memory: {memory}
Instruction: Please answer withAorBorC:
•A: Choose Retrieve action. This will refine the query
and finding new pages.
•B: Choose Read action. This will further anaylise current
selected pages.
•C: Choose Reason action. This will continue current
reasoning history and explore new intents.
Constraint: Answer only with option letterAorBorC.
Evidence Verification Prompt ( 𝑅𝑜). The visual-evidence field
is populated with the contents accumulated in unified memory
along the current trajectory (implemented as visual_insights ),
while the reasoning field contains the trajectory’s current reasoning
history.
Prompt for Evidence Verification
Please evaluate the reasoning process
based on the visual evidence.
Rate how well the reasoning process and :
A: Well Reasoned - The reasoning process
leads to a clear conclusion, and the
conclusion is strongly supported by the
visual evidence.
B: Partially Reasoned - The reasoning contains
some logical elements and partially addresses
the question,
but it may include gaps, minor inaccuracies,
unsupported assumptions, or incomplete analysis.
C: Poorly Reasoned - The reasoning is unclear,
illogical, or largely irrelevant.
Question: {state.question}
Visual Evidence Available:
{memory contents, one insight per line}
Reasoning and Conclusions:{reasoning_content}
Answer only with the letter (A, B or C).
A.3 LLM-based Probabilistic Scoring and Action
Selection
Inspired by FRAG [ 13] and speculative decoding works [ 31], we
employ a large language model (LLM) as a lightweight probabilistic
scorer. This module serves as the backbone for both visual relevance
assessment and the policy’s action selection.
Probabilistic Formulation. Instead of unconstrained generation,
we utilize the LLM as a calibrated classifier by restricting its output
vocabulary to a specific set of option tokens, denoted as O. For a
given input context 𝑥(e.g., a query-image pair or reasoning history),
we enforce the model to output a single token 𝑡∈O . We derive the
confidence score 𝜎or sampling probability based on the normalized
token-level logits:
𝑃(𝑡|𝑥)=exp(ℓ𝑡)∑︁
𝑡′∈Oexp(ℓ𝑡′),(6)
whereℓ𝑡is the logit for token𝑡.
Instance 1: Visual Relevance Scoring. To assess if a page 𝑝
contains information relevant to query 𝑞, we define the option set
asO={"A" (Yes),"B" (No)} . The relevance score is explicitly
defined as the probability of the positive class:
𝜎(𝑝,𝑞) :=𝑃("A"|𝑝,𝑞).(7)
Instance 2: Action Policy. For the policy 𝜋(𝑎|𝑠) defined in
Section 3, the option set corresponds to the action space O=
{"Retrieve","Read","Reason"} . Here, the probabilities calculated
in Equation (6) are used as weights to stochastically sample the
next action 𝑎𝑡. We impose no action-specific prior bias: the three
actions have equal priors, and the categorical sampling distribution
is therefore the normalized state-specific token probabilities.
Instance 3: Outcome Evidence Verification. For the outcome
reward, the option set is O={"A","B","C"} , mapped to support
scores{1,0.5,0}, respectively. Using the same option-token normal-
ization as Equation (6), we compute the expected support score
𝑅𝑜=𝑃("A"|𝑥)+0.5𝑃("B"|𝑥),(8)
where𝑥contains the question, unified-memory evidence, and rea-
soning history shown in the prompt above. As specified in Algo-
rithm 1,𝑅𝑜is set to0when the trajectory does not produce an
answer.
A.4 Details of VLM Reranking
Given a retrieved candidate page set D𝑐={𝑝 1,...,𝑝𝑛}⊂D , we
implement VLM Reranking by directly applying the scoring func-
tion𝜎(𝑝𝑖,𝑞)defined in Equation (7). This provides a relevance score
𝜎𝑖for each page, quantifying the semantic alignment between the
visual content and the query.
Adaptive Max-Spectral-Gap Filtering. To dynamically isolate
the high-confidence evidence set Efrom the long tail of irrelevant
distractors, we propose an adaptive thresholding strategy. First,
we sort the candidate pages by their scores in descending order:
13

Jiajun Pan et al.
𝜎(1)≥𝜎(2)≥···≥𝜎(𝑛). We then identify thedecision boundary
by locating the maximum spectral gap between consecutive scores,
which signifies the sharpest decline in model confidence:
𝑘∗=arg max
1≤𝑖<𝑛(︁𝜎(𝑖)−𝜎(𝑖+1))︁.(9)
The filtering threshold is naturally set at the score of the first ex-
cluded page, 𝜎(𝑘∗+1). Consequently, only the top- 𝑘∗pages are re-
tained for the subsequentReadphase:
E={𝑝(𝑖)∈D𝑐|𝑖≤𝑘∗}.(10)
This ensures that the agent’s context window is populated only with
information-dense visuals, effectively implementing the "Distractor
Pruning" strategy discussed in Section 4.2. This is the implemented
filtering rule used throughout the paper; it is not a 𝑘-means or
2-means clustering procedure.
B More Experimental Details
B.1 Details of Baselines and Benchmark
Datasets
Baselines. We compareAtomagainst eight baselines, compris-
ing five state-of-the-art MDU frameworks and three diagnostic or
reference settings:
•Frag[ 13], which uses an LVLM-based scorer to rank document
pages and generates answers from the static top- 𝑘selected pages.
•M3DocRag[ 4], which performs page-level dense visual retrieval
and applies the retrieved visual results for answer generation.
•MDocAgent[ 9], which integrates visual and textual retriev-
ers and synthesizes answers via parallel multi-step reasoning
pipelines.
•SimpleDoc[ 16], which iteratively updates questions and re-
trieves based on the updated question. Besides,SimpleDocaddi-
tionally uses a textual model to refine the retrieval pages based
on the pre-generated summaries of each pages.
•Sleuth[ 23], a training-free agentic information-extraction pipeline
that sequentially extracts and refines page-wise clues within a
fixed set returned by one initial retrieval. Our reproduction is
reconstructed from the paper’s method description and prompts
and uses the same visual retriever, page budget, generative back-
bones, and evaluator as the other baselines.
•Direct Generation (Zero-Shot), where the backbone model at-
tempts to answer the query directly using its parametric knowl-
edge, serving as a performance lower bound without explicit
retrieval mechanisms.
•Oracle, where the backbone model is provided with the ground-
truth evidence pages, serving as a performance upper bound to
assess the model’s reasoning capabilities.
•FullDoc, a closed-source reference that directly provides the
entire PDF to Qwen-Long orGPT-5.2 for question answering
without explicit retrieval.
We taxonomize the retrieval-based baselines into (1) one-shot RAG
methods (FragandM3DocRag), which retrieve a fixed evidence
set before a single generation stage, and (2) iterative RAG methods
(MDocAgent,SimpleDoc, andSleuth), which use intermediate
outputs to update evidence acquisition or context construction
progressively. ForSleuth, the iteration occurs through sequential
multi-agent clue extraction and context refinement within a fixedinitially retrieved candidate set, rather than through additional
retrieval rounds.FullDocis reported separately as a non-retrieval,
full-document reference.
Reproduction ofSleuth.Because no official code was available,
we independently reimplementedSleuthfrom the main paper, its
pseudocode, and the four agent prompts released in supplemental
Appendix F. We did not use unpublished preprocessing, serving, or
evaluation code; consequently, the reported values are results of
our non-official reproduction rather than an official rerun.
Our implementation preserves the published information flow.
A frozen late-interaction visual retriever first returns one top- 𝑘
page set. For every candidate page, Clue Discovery extracts struc-
tured textual, numerical, table, chart, and image evidence, while
Page Screening independently determines whether its visual con-
tent should be retained. All extracted clues, including those from
visually filtered pages, remain in the structured evidence mem-
ory; only retained page images enter the final visual context. A
Difficulty Assessment agent then predicts a binary difficulty label
and task-specific instructions, after which the Core Decision stage
produces the answer using the corresponding ordinary or reason-
ing configuration. The system does not issue additional retrieval
rounds.
We transcribed the released prompts with only format-level nor-
malization: Clue Discovery and Difficulty Assessment return strict
JSON, screening uses fixed fields, and each clue retains its page
number and source. If evidence is insufficient, the prescribed output
isNo answers found! ; parsing failures are logged without syn-
thesizing a replacement answer. Although the paper pseudocode
mentions region proposals, its released prompts operate on com-
plete pages and no official proposal implementation is specified.
We therefore make one whole-page VLM call per candidate page
and use the returned location field to record evidence position,
without adding a separate region detector.
Table 4: Configuration of our non-officialSleuthreproduc-
tion. The substitutions align the baseline with the controlled
setup used by the other methods.
Component Original default Our controlled reproduction
Visual retriever ColPali-v1.3 ColQwen-2.5
Visual backbone Qwen3VL-8B GLM-4.6V or Qwen2.5-VL
Initial retrieval size𝑘=5𝑘=9unless otherwise specified
Difficulty-conditioned reasoning Instruct/Thinking route Qwen3-30B(-A3B-Thinking)
Sampling temperature 0.1 0.1
These substitutions intentionally evaluateSleuth’s context-
construction strategy under the same retriever, page budget, back-
bone groups, and evaluator as the other baselines. The comparison
should therefore not be interpreted as reproducing the absolute
values reported underSleuth’s original default configuration.
Datasets and Evaluation Protocols. Following established pro-
tocols [ 16], we evaluate performance on four benchmarks that
stress-test long-context MDU capabilities across diverse modalities:
•MMLongBench[ 26]: A comprehensive benchmark comprising
1,091 queries over 135 long-form PDFs (Avg. 47.7 pages). It re-
quires complex evidence synthesis across dense text, charts, ta-
bles, and layouts.
14

Retrieve, Read, or Reason? Dynamic Action Trajectory Optimization for Multimodal Document Understanding
•LongDocURL[ 5]: Focuses on extreme context lengths, contain-
ing 2,325 queries over 396 documents (Avg. 86.6 pages). This
dataset poses severe challenges for long-range evidence localiza-
tion and aggregation.
•PaperTab[ 15]: A table-centric question-answering dataset de-
rived from scientific papers, consisting of 393 QA pairs across
307 PDFs (Avg. 11.0 pages).
•FetaTab[ 15]: Targets open-domain table-based reasoning, com-
prising 1,023 queries over 878 documents (Avg. 14.9 pages).
We employ two rigorous metrics to assess reasoning and retrieval
quality. (1)Answer Quality (Binary Accuracy): We utilize a LLM-
based evaluation protocol where GPT-5.2 acts as the judge. To
reduce sampling variance, the temperature is fixed at 0. The judge
evaluates the generated response conditioned on the ground truth,
assigning a binary score. (2)Localization Quality (Hit Rate): We
enforce a strict definition of retrieval success. A retrieval instance
is considered a “Hit” if and only ifallground-truth evidence pages
are successfully retrieved; otherwise, the score is 0.
B.2 Details of Ablated Variants
In this section, we provide precise definitions for the model variants
evaluated in the ablation study (Section 5.3 and Table 2). These
variants are designed to isolate the contributions of specific modules
within theAtomframework.
Variants on Action Mechanisms. These variants test the contri-
bution of the structured designs within our atomic action space.
•w/o Entity Split & Decomposition: In this variant, the Retrieve
action is stripped of its decomposition logic. Instead of parsing
the high-level intent 𝐼𝑡into fine-grained sub-queries {𝑞1,...,𝑞𝑘},
the agent uses the raw natural language query 𝐼𝑡directly for vec-
tor retrieval. This setting evaluates the system’s ability to handle
multi-hop retrieval tasks without explicit structural breakdown.
•w/o Visual Facts: This variant modifies the Read action to by-
pass the extraction of objective data. The agent is restricted from
outputting raw evidence (e.g., specific cell values, OCR snippets,
or axis labels) and must rely solely on generating high-level sub-
jective conclusions. This tests whether subjective synthesis alone
is sufficient for grounding.
•w/o Visual Conclusions: Conversely, this variant restricts the
Read action toonlyoutput raw visual facts. The agent is pre-
vented from synthesizing intent-conditioned insights (e.g., “Trend
is increasing”). The downstream Reason module must therefore
perform all high-level synthesis directly from the raw data. This
tests the cognitive load capacity of the reasoning module.
•w/o Search Constraints: In this variant, the Reason action
does not explicitly formulate structural search constraints (e.g.,
“Target: Table, Year: 2023”). Instead, it passes the implicit hidden
stateℎ𝑡directly to the retrieval module. This setting evaluates
the contribution of explicit structural query reformulation to
targeted retrieval.
Variants on Trajectory Planning Strategy. These variants assess
the contribution of the search-based inference engine compared to
standard linear or greedy approaches.
•w/o Visual-Semantic Lookahead Planning: This variant re-
moves the tree search mechanism entirely. The agent operatesin a standard “Greedy Agent” mode, where at each step 𝑡, it se-
lects the action with the highest immediate probability from the
policy model: 𝑎𝑡=arg max 𝑎𝜋(𝑎|𝑠𝑡). This serves as a baseline
to quantify the value of lookahead optimization versus linear
execution.
•w/o Early Termination Rollout: This variant alters the simu-
lation phase of the MCTS. Instead of ourEarly Termination
strategy (which halts simulation immediately upon answer gener-
ation to inspect evidence quality), this variant allows the rollout
to continue until the model autonomously decides to terminate
(generating a final answer token). The value 𝑉(𝑠) is then derived
solely from the model’s self-confidence in the final answer. This
tests whether separating “evidence quality” from “generative
confidence” is necessary for robust planning.
B.3 Extended Analyses on Parameter Sensitivity
and Computational Efficiency
In this section, we provide a deeper investigation into the hyper-
parameter sensitivity, retrieval robustness, and computational effi-
ciency ofAtom.
B.3.1 Detailed Analysis of Retrieval Budget Sensitivity.We provide
a granular breakdown of the sensitivity analysis presented in Fig-
ure 3, evaluating system performance across end-to-end accuracy,
evidence coverage (Hit Rate), and computational efficiency (Used
Page Num). To rigorously assess the trade-off between recall and
noise, we trackHit Rate(the percentage of queries where retrieved
context contains all ground-truth pages) andUsed Page Num(the
average number of unique visual pages processed).
Retrieval-Budget Behavior. The “Accuracy vs. 𝑘” plot (Figure 3(a))
highlights a fundamental divergence. Baselines likeM3DocRagand
Frageffectively cap their performance at 𝑘=9. Increasing the bud-
get to𝑘=12yields diminishing returns or degradation, indicating
a failure to manage the Precision-Recall Trade-off: while higher 𝑘
improves recall (Hit Rate increases by ≈2.6%), it introduces dispro-
portionate noise (“distractor flooding”), confusing the reasoning
module. In contrast,Atommaintains a monotonic increase over the
tested range, peaking at63.24%at 𝑘=12. By decouplingRetrieval
fromReading(via Value Function 𝑉(𝑠) ),Atomfilters candidate
evidence before reading, which may help use the expanded search
space while limiting information overload.
Efficiency vs. Brute Force. Comparing “Hit Rate” (Figure 3(b))
and “Used Page Num” (Figure 3(c)) reveals our efficiency.Brute
Force (Frag)creates a linear relationship between budget and
usage, maximizing recall at 𝑘=12but forcing the model to digest
maximum noise.Aggressive Filtering (SimpleDoc)maintains
low usage (≈2pages) but suffers from instability, with Hit Rate
fluctuating between 𝑘=9and12, suggesting rigid criteria fail on
long-tail evidence.Atomoffers a favorable balance in this setting.
At𝑘=12, it obtains similar recall while processing ≈25%fewer
pages (9.07vs. 12.00), suggesting that Entity Split & Decomposition
and adaptive filtering reduce some redundant evidence.
B.3.2 Shared-Visual-Retriever Controlled Comparison.The main
comparison retains each baseline’s published retrieval design: in
particular,MDocAgentcombines the ColQwen-2.5 visual retriever
15

Jiajun Pan et al.
with an additional ColBERTv2 textual retriever. To isolate the po-
tential effect of this extra retrieval channel, we constructMDocA-
gent-Visual, a controlled variant in which the ColBERTv2 chan-
nel is removed and all document retrieval is performed by the
same frozen ColQwen-2.5 visual retriever used byM3DocRag,
SimpleDoc,Sleuth, andAtom. The remaining agent, generation,
and evaluation settings follow the original comparison. All con-
trolled methods use the same page index and a unified budget of at
most𝑘=9unique pages.Hit-rate accounting for the original
MDocAgent.MDocAgentfirst applies OCR to the document
and divides the recognized text into chunks for its textual retrieval
channel, whereas both benchmarks with localization annotations
provide evidence labels only at page level. A textual chunk hit
therefore cannot be evaluated at its native granularity against the
available gold annotations. Mapping every retrieved chunk back
to its source page would instead form a heterogeneous page-level
union that is not directly comparable with methods that retrieve
page images. To preserve a common page-level evaluation unit, the
Hit Rate reported for the originalMDocAgentis computed from
its visual-retrieval branch only; textual-retrieval hits are excluded.
Its Accuracy nevertheless uses the complete original hybrid system,
including both visual and textual branches. Consequently, the re-
ported Hit Rate characterizes visual evidence localization and may
conservatively understate the coverage of the full hybrid retriever.
ForMDocAgent-Visual, this distinction disappears, so its Hit Rate
is directly comparable with the other visual-only methods.
Removing the textual retrieval channel changesMDocAgent’s
average accuracy from 60.34% to 58.83% ( −1.51points), with dataset-
dependent effects: the visual-only variant improves onMMLong-
Bench,LongDocURL, andFetaTab, but declines onPaperTab. The
identical Hit Rates of the twoMDocAgentvariants are expected
because, as described above, this metric covers their shared visual-
retrieval branch only. Under the strictly shared visual retriever,
Atomachieves 66.27% average accuracy, exceedingMDocAgent-
Visual by 7.44 points and remaining best on all four datasets. This
result reduces the retrieval-module confound, although the systems
continue to differ in reasoning architecture and inference cost.
B.3.3 Impact of Reward Balancing Factor ( 𝜂).The hyperparameter
𝜂controls the trade-off between evidence-verification confidence
(𝑅𝑜) and page relevance ( 𝑅𝑝) in our hybrid value function: 𝑉(𝑠)=
𝜂·𝑅𝑜+(1−𝜂)·𝑅𝑝. As shown in Figure 4(a), the performance
trajectory supports three observations within the tested range.
Complementarity of Hybrid Signals. The peak at 𝜂=0.5sug-
gests that combining the two signals is beneficial in this experiment.
Outcome reward represents answer confidence, while process re-
ward supplies evidence-relevance feedback during search.
Outcome-Only Reward. Setting 𝜂= 1.0removes the process-
relevance term. The drop to 61.93% is consistent with the process
signal helping distinguish between promising but incomplete paths
and low-relevance paths in this setting.
Sensitivity Range. The system maintains accuracy above 62%
across𝜂∈[ 0.25,0.75], indicating limited variation over this tested
interval.
B.3.4 Cost-Benefit Analysis and Optimization.Figure 4(b) presents
a comparative analysis of token consumption versus accuracy.Accuracy–Token Trade-off. A major critique of agentic systems
is efficiency, and we report token use together with accuracy. Base-
lines such asFragandMDocAgentconsume6 .4×and3.2×more
tokens than staticM3DocRag, while changing average accuracy
by+0.27%and−1.92%, respectively.Atomalso incurs substantial
token cost, but obtains the best average accuracy in the tested set-
ting. The following budget-aligned comparison examines whether
the gain can be explained by token volume alone.
Potential Optimization via KV Caching. The primary cost driver
is VLM-based reranking. This component may benefit from caching
because (1) the context is dominated by image tokens ( ≈20 : 1
visual-to-text ratio), and (2) candidate page images remain fixed
while textual sub-queries change. Reusing cached visual represen-
tations could reduce repeated encoding cost, but this optimization
is not implemented or measured in the current evaluation.
B.3.5 Practical Resource Profile.We report accuracy, average to-
ken use, and allocated GPU memory onMMLongBenchandLong-
DocURL. All LLMs are served with vllm serve ; each LLM instance
uses two NVIDIA A100 GPUs with approximately 110 GB allocated.
The serving configuration, and hence the allocated memory total
for a given method, is unchanged across the two datasets. The
allocations describe provisioned memory rather than measured per-
item peaks.Fraguses the VLM only;M3DocRaguses the VLM and
visual retriever;MDocAgentuses the LLM, VLM, and visual/text
retrievers; andSimpleDoc,Sleuth, andAtomuse the LLM, VLM,
and visual retriever.
Atomachieves the highest accuracy on both datasets but is not
the least expensive method: it uses substantially more tokens and
allocated model-serving memory than the lightest baselines. Its
token use is higher thanFragonMMLongBenchbut lower on
LongDocURL, while its memory allocation is similar toSimpleDoc.
We therefore interpret the result as an explicit, dataset-dependent
accuracy–resource trade-off rather than a claim of uniformly lower
deployment cost.
B.3.6 Measured Runtime on MMLongBench and LongDocURL.We
report mean wall-clock time per question under each method’s
serving configuration onMMLongBenchandLongDocURLin Ta-
ble 7.
B.3.7 Three-Run Budget-Aligned Evaluation.To compare against
baselines under an aligned candidate budget, we run each linear
baseline three times independently and select the final response us-
ingQwen3-30B(-A3B-Thinking) (the same textual LLM backbone).
Given only the question and the three candidate answers, the selec-
tor chooses the best candidate index without access to ground-truth
answers or external references. This matches the three terminal tra-
jectories explored byAtom, while all selector tokens are included
in the reported totals.
Prompt for Three-Run Answer Selection
Question:
{question}
Candidates:
16

Retrieve, Read, or Reason? Dynamic Action Trajectory Optimization for Multimodal Document Understanding
Table 5: Shared-visual-retriever controlled comparison with the GLM-4.6V backbone. The originalMDocAgentresult is included
as an original-protocol reference: its Accuracy uses the complete visual–textual system, while its Hit Rate covers only the
page-level visual-retrieval branch. All rows below the separator use only the same frozen ColQwen-2.5 visual retriever and
a maximum of 𝑘=9unique pages. We report Accuracy (Acc., unit: %) and strict Retrieval Hit Rate (Hit, unit: %); Hit Rate is
unavailable forPaperTabandFetaTab.
Method Retriever SetupMMLongBench LongDocURL PaperTab FetaTabAvg.
Acc. Hit Acc. Hit Acc. Acc. Acc.
Original-protocol reference
MDocAgent(Original) Visual + text 56.19 75.74 62.06 72.79 52.93 70.18 60.34
Shared-visual-retriever setting
MDocAgent-Visual Visual only 56.92 75.74 64.17 72.79 43.77 70.47 58.83
M3DocRagVisual only 57.84 75.74 65.42 72.79 42.98 71.35 59.40
SimpleDocVisual only 56.65 61.89 63.44 59.01 47.07 69.78 59.24
SleuthVisual only 55.09 75.74 62.84 72.79 43.00 71.06 58.00
Atom(Ours) Visual only 63.06 78.58 68.77 74.34 55.97 77.26 66.27
Table 6: Accuracy, average token consumption, and allocated
model-serving GPU memory onMMLongBenchandLong-
DocURL. Memory totals are shared across datasets.
MethodMMLongBench LongDocURLGPU Mem. (GB)
Acc. (%) Tokens (k) Acc. (%) Tokens (k)
Frag58.11 256.2 64.73 440.2 111
M3DocRag57.84 40.6 65.42 41.5 120
MDocAgent56.19 129.2 62.06 129.1 237
SimpleDoc56.65 22.9 63.44 24.7 232
Sleuth55.09 107.9 62.84 110.2 232
Atom63.06308.068.77301.6 232
Table 7: Mean end-to-end runtime per question onMMLong-
BenchandLongDocURL.
MethodMean Runtime (s/question)
MMLongBench LongDocURL
Frag86.5 143.3
M3DocRag20.1 21.2
MDocAgent52.9 52.0
SimpleDoc63.2 67.5
Sleuth38.4 38.8
Atom179.3 172.5
0) {answers[0]}
1) {answers[1]}
2) {answers[2]}
Task: choose the single best candidate answer
for this question. Use only question-answer
relevance, specificity, and internal
consistency. Do not use any ground-truth or
external references. If multiple areequivalent, prefer shorter and cleaner
wording. Return JSON only:
{"selected_index": 0 or 1 or 2}.
Table 8: Three-run budget-aligned comparison onMMLong-
Bench. The protocol aligns candidate count rather than exact
token consumption.
Method Setting Acc. Avg Tokens (k)
Frag3 runs + LLM selector 59.12 331.8
M3DocRag3 runs + LLM selector 58.48 128.1
MDocAgent3 runs + LLM selector 55.91 382.7
SimpleDoc3 runs + LLM selector 57.10 91.9
Sleuth3 runs + LLM selector 56.74 350.7
Atom1 planner run (3 terminals)63.06308.0
Atomachieves 63.06% with a single planner run (308k tokens),
whereas the three-runFragconfiguration with an LLM selector
reaches 59.12% using 331k tokens, suggestingAtom’s search-based
trajectory selection is more compute-efficient than independent
reranking. In particular,FragandMDocAgentconsume compara-
ble or larger token totals, suggesting that the gain is not explained
by token volume alone. Because token counts are not identical for
every method, this experiment should be interpreted as candidate-
count alignment rather than exact compute matching.
B.3.8 Repeated-Run Stability.BecauseAtomcontains stochastic
LLM calls and sampled rollouts, we perform three independent runs
under the same fixed default protocol.
Table 9 provides a descriptive estimate of run-to-run variability
from three independent runs. The largest reported standard devia-
tion across the four datasets is 1.69 percentage points. Because only
three runs are available, we treat these results as setting-specific
stability evidence rather than a broad statistical guarantee.
17

Jiajun Pan et al.
Table 9: Repeated-run stability ofAtomwith GLM-4.6V . We
use the fixed default planner setting across datasets.
Dataset Run-1 Run-2 Run-3 Mean±Std
MMLongBench 63.06 63.61 61.5962.75±1.04
LongDocURL 68.77 66.84 69.0868.23±1.21
PaperTab 55.97 52.67 53.6954.11±1.69
FetaTab 77.26 75.86 75.2976.14±1.01
B.3.9 Hybrid Reward Reliability.To directly evaluate the effec-
tiveness of our hybrid reward as a trajectory-selection signal on
MMLongBench, we measure selection accuracy over the termi-
nal candidate trajectories explored byAtom. Because 34.37% of all
questions contain no correct trajectory among the explored candi-
dates (where any selector must fail), we report selection accuracy
on two diagnostic subsets: (i) questions withat least one correct
candidate trajectory, and (ii)mixed correct/incorrectcandidate sets
containing both correct and incorrect trajectories, where the se-
lector directly determines final correctness. We compareAtom’s
hybrid-reward selection against random selection and LLM-based
candidate selection.
Table 10: Trajectory-selection accuracy (%) onMMLongBench
for candidate sets with at least one correct trajectory and
mixed correct/incorrect candidate sets.
Strategy At least one correct (%) Mixed correct/incorrect (%)
Random select 84.98 55.34
LLM select 94.41 81.40
Hybrid-reward (Atom)96.09 86.98
As shown in Table 10, hybrid-reward selection achieves 96.09%
accuracy when at least one correct trajectory is present and 86.98%
on mixed-correctness candidate sets, outperforming random selec-
tion and LLM selection by31.64and5.58percentage points on
mixed candidate sets, respectively. These results demonstrate the
effectiveness of our hybrid reward signal for trajectory selection.
B.3.10 Judge Robustness.To reduce dependence on a single eval-
uator, we reuse the original GPT-5.2 binary labels from the main
evaluation and re-evaluate the same saved method outputs with
Qwen-Max ; both judges use temperature 0. We use the following
prompt without dataset-specific matching rules:
Prompt for Answer Evaluation
The target question:
{question}
The ground truth answer:
{gold_answer}
The model response:
{pred_answer}
Please extract the final answer from the model
response and assign a binary score (0 or 1)
based on the ground truth answer.The evaluator is therefore responsible for extracting the final
answer and resolving aliases, formatting, and partial responses
under this general instruction. The cross-judge experiment tests
whether the evaluation conclusion is stable when the judge model
changes.
Table 11: Cross-judge robustness onMMLongBench. Δde-
notes Qwen-Max minus GPT-5.2 accuracy.
Method GPT-5.2 Acc. Qwen-Max Acc.ΔCohen’s𝜅
Frag0.5811 0.5600 -0.0211 0.9353
M3DocRag0.5784 0.5848 +0.0064 0.9654
MDocAgent0.5619 0.5451 -0.0165 0.9289
SimpleDoc0.5665 0.5527 -0.0138 0.9343
Sleuth0.5509 0.5472 -0.0037 0.9706
Atom0.6306 0.5976 -0.0330 0.9073
The score shifts are modest across methods, and Cohen’s 𝜅
remains above 0.90, indicating high inter-judge agreement. The
relative ordering is also stable, supporting the robustness of the
evaluation conclusion.
B.3.11 Failure-Mode Validation.We define a full-dataset audit
over all 1,091MMLongBenchquestions usingM3DocRagas the
naive visual-RAG reference system. The 244 questions whose gold
answer isNot answerableremain part of the benchmark evalua-
tion but are ineligible for I1–I3 annotation, leaving 847 answer-
able candidates. For each candidate, the gold evidence_pages and
evidence_sources metadata are used for deterministic routing,
after which the case is reviewed by a human annotator. Labels are
non-exclusive, and cases involving unresolved metadata issues or
annotation uncertainty are retained as uncertain rather than being
forced into a failure category.
•I1: Distractor Floodingis retrieval-side. For a single-hop ques-
tion, I1 is assigned when the retrieved pages have no overlap
with the gold evidence pages. For a multi-hop question, complete
evidence miss is I1; partial or full evidence coverage is assigned
I1 only when a concrete retrieved distractor can be identified as
misleading the answer process.
•I2: Scattered Informationis restricted to confirmed multi-hop
questions. It is assigned when the finite retrieval/context window
covers or preserves only part of the complementary evidence
chain, or when the system fails to combine the required multi-
page steps despite retrieving them.
•I3: Alignment Gapis generation-side and requires all three
conditions:M3DocRaganswers incorrectly; the query is multi-
source according to evidence_sources ; and at least one re-
trieved page overlaps evidence_pages , but the generated an-
swer misuses or incorrectly combines cross-modal information
on the overlapping page(s). I3 may co-occur with I1 or I2.
After the I1–I3 labels are frozen without access toAtomoutputs,
we joinAtom’s predictions on the same questions. For each label, an
unresolved failure is counted whenAtomstill answers the question
incorrectly; reduction is computed relative to the taggedM3DocRag
failures. The overall row counts unique questions rather than labels.
Atomrecovers 14.8–22.0% of the three attributed subsets. This
descriptive audit uses overlapping labels and one human verifier;
18

Retrieve, Read, or Reason? Dynamic Action Trajectory Optimization for Multimodal Document Understanding
Table 12: Full-dataset failure-mode audit on answerableMM-
LongBenchquestions. I1–I3 are multi-label;Not answerable
and unresolved labels are excluded from mode-specific de-
nominators.
Failure Mode Tagged M3DocRAG Failures ATOM Failures Reduction
I1: Distractor Flooding 115 98 14.8%
I2: Scattered Information 143 119 16.8%
I3: Alignment Gap 59 46 22.0%
Any attributed failure 263 216 17.9%
it does not support component-level causal attribution or inter-
annotator agreement estimates.
Figure 5 illustrates one representative example for each failure
mode, contrasting howM3DocRagfails with howAtomrecovers
the required evidence and produces the correct answer.
I1: Distractor Flooding (top).The query asks how many papers
listed in Tables 1 and 2 were proposed in 2021. Because bibliography
pages contain dense “2021” matches, they crowd outM3DocRag’s
retrieval window so that neither target page (pp. 5–6) is retrieved,causing the baseline to fail on the question. In contrast,Atom
detects that the target tables are missing and issues progressively
refined sub-queries that recover Table 2 (p. 6) and then Table 1 (p. 5),
allowing it to inspect both tables and identify the single 2021 entry
(1).
I2: Scattered Information (middle).Answering the query re-
quires combining two facts spread across separate pages: p. 3
states that Democrats make up 31% of the population, while p. 5
reports a 59% voting rate among Democrats. Even though both
pages are retrieved,M3DocRagfails to synthesize the two cross-
page facts into the joint percentage.Atompreserves both facts in
Unified Memory and combines them in a subsequent Reason step
(0.31×0.59=18.29%), matching the ground-truth answer.
I3: Alignment Gap (bottom).AlthoughM3DocRagranks the
sole relevant page first, it stops at the local layer definition and
outputs the symbolic expression num_classes + 1 without substi-
tuting the parameter value instantiated elsewhere on the same page
(num_classes=91 ). By retaining both the constructor argument
and the layer definition in memory,Atombinds the variable across
the code snippet and evaluates the final dimension as91 +1=92.
19

Jiajun Pan et al.
Question:  For all the papers that are listed in Table 1 
and Table 2, how many of them are proposed in 2021?
 Base Method:  
No Answer. (No Correct Pages! The 
retrieved window full of Bib. Entries )
Ours:  
Retrieve : “Find Table 1 and Table 2  
→ Table 2 recovered on p. 6; Table 1 missing  
Retrieve : “Find Table 1”
→ Table 1 recovered on p. 5 
Gold Answer: 1
Base Method:  
Line 15 defines the output width of 
linear_class  layer as 
`self.linear_class =nn.Linear (hidden_dim , 
num_classes  + 1)`.
So the answer is num_classes  + 1
Ours:  
Mem1 : Output deimension  is num_classes  + 1
Mem2 : num_classes  = 91
Reason : out_features  = 91 + 1 = 92Question:  According to the DETR PyTorch  inference 
code, what is the output dimension of the linear_class  
layer?
Gold Answer: 92Base Method:  
From Page 5, it states: "About half of 
Democratic -leaning independents (48%) said 
they voted, compared with 59% of 
Democrats.”
Answer is 59%.
Ours:  
Mem1 : 59% of Democrats voted for ...
Mem2 : 31% of the public is Democrats …
Reason : … 0.31 \times 0.59 = 0.1829 … So 
answer is 18.29% .
Question:  What's the percentage of people who are 
democrats and voted in the last election compared to 
the entire population in 2018?
Gold Answer: 18.29%
Figure 5: Representative examples from the failure-mode audit (top to bottom: I1–I3).
20