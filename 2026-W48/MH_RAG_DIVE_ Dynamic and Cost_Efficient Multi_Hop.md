# MH-RAG-DIVE: Dynamic and Cost-Efficient Multi-Hop RAG Evaluation via Tree-Cached Dialogue Simulation

**Authors**: Lorenz Brehme, Daniel Hillebrand, Thomas Ströhle, Ruth Breu

**Published**: 2026-11-23 09:13:07

**PDF URL**: [https://arxiv.org/pdf/2611.30335v1](https://arxiv.org/pdf/2611.30335v1)

## Abstract
Quality assessment is essential for determining whether changes to a Retrieval-Augmented Generation system improve or maintain its performance. However, existing evaluation approaches often rely on single-turn or single-hop interactions and therefore do not capture the complexity of multi-hop, multi-turn conversations. We introduce MH-RAG-DIVE, a dynamic interactive user simulation framework designed to evaluate RAG systems in more complex multi-hop and multi-turn settings. The framework extends RAG-DIVE with a Context Discoverer, which identifies documents that can be combined to generate multi-hop questions within an ongoing conversation. To address the high computational cost of dynamic user simulation, we further introduce a Conversation Cacher, which reuses turns from previous evaluation runs while preserving the dynamic nature of the evaluation. We evaluate the framework across six distinct RAG configurations and compare its results with the original RAG-DIVE evaluation and the static, human-created CLAPNQ dataset. Our experiments show consistent performance trends across the evaluation approaches, while the more complex multi-hop and multi-turn setting exposes additional challenges for RAG systems. Furthermore, the Conversation Cacher substantially reduces token consumption, demonstrating its potential to make dynamic evaluation more cost-efficient. Finally, we apply MH-RAG-DIVE to an industrial RAG system with domain-specific data, demonstrating its applicability to real-world evaluation scenarios. Overall, our results show that the proposed approach provides a more complex and cost-efficient framework for evaluating RAG systems. All code and experimental data are publicly available in our GitHub repository (https://github.com/Daniel-Innsbruck/MH-RAG-DIVE).

## Full Text


<!-- PDF content starts -->

MH-RAG-DIVE: Dynamic and Cost-Efficient Multi-Hop RAG
Evaluation via Tree-Cached Dialogue Simulation
Lorenz Brehme1,∗
 a, Daniel Hillebrand1,∗
 b, Thomas Str ¨ohle1
cand Ruth Breu1
d
1University of Innsbruck, Innsbruck, Austria
∗These authors contributed equally to this work.
{lorenz.brehme, daniel.hillebrand, thomas.stroehle, ruth.breu}@uibk.ac.at
Keywords: RAG, User Simulation, Multi-Hop Questions, Evaluation
Abstract: Quality assessment is essential for determining whether changes to a Retrieval-Augmented Generation system
improve or maintain its performance. However, existing evaluation approaches often rely on single-turn or
single-hop interactions and therefore do not capture the complexity of multi-hop, multi-turn conversations.
We introduce MH-RAG-DIVE, a dynamic interactive user simulation framework designed to evaluate RAG
systems in more complex multi-hop and multi-turn settings. The framework extends RAG-DIVE with a
Context Discoverer, which identifies documents that can be combined to generate multi-hop questions within
an ongoing conversation. To address the high computational cost of dynamic user simulation, we further
introduce a Conversation Cacher, which reuses turns from previous evaluation runs while preserving the
dynamic nature of the evaluation. We evaluate the framework across six distinct RAG configurations and
compare its results with the original RAG-DIVE evaluation and the static, human-created CLAPNQ dataset.
Our experiments show consistent performance trends across the evaluation approaches, while the more
complex multi-hop and multi-turn setting exposes additional challenges for RAG systems. Furthermore,
the Conversation Cacher substantially reduces token consumption, demonstrating its potential to make
dynamic evaluation more cost-efficient. Finally, we apply MH-RAG-DIVE to an industrial RAG system
with domain-specific data, demonstrating its applicability to real-world evaluation scenarios. Overall,
our results show that the proposed approach provides a more complex and cost-efficient framework for
evaluating RAG systems. All code and experimental data are publicly available in our GitHub repository
(https://github.com/Daniel-Innsbruck/MH-RAG-DIVE).
This preprint was accepted for presentation at the 19th International Conference on Agents and Artifi-
cial Intelligence (ICAART27).
1 Introduction
Retrieval-Augmented Generation (RAG) was devel-
oped to address the limitations of Large Language
Models (LLMs) in answering questions that require
knowledge beyond their training data (Lewis et al.,
2021). The RAG pipeline, including document index-
ing, retrieval, and the integration of external knowl-
edge into the generation process, offers numerous op-
portunities for customization (Kukreja et al., 2024;
Lyu et al., 2025; Brehme et al., 2025b).
Consequently, determining which parameter con-
a
https://orcid.org/0009-0009-4711-2564
b
https://orcid.org/0009-0000-8368-9138
c
https://orcid.org/0000-0002-1954-6412
d
https://orcid.org/0000-0001-7093-4341figurations yield the best performance for a spe-
cific domain becomes an important research chal-
lenge (Gao et al., 2024). Furthermore, these configu-
rations require a standardized and reliable evaluation
methodology to enable meaningful comparisons (Gao
et al., 2024).
To obtain meaningful evaluations of RAG sys-
tems, the experimental setup should reproduce the
characteristics of real-world information-seeking,
both in the formulation of search queries and in
human interactions with the system (Gao et al.,
2024; Brehme et al., 2025a). These interactions are
typically simulated using a question–answer (QA)
dataset, which can either be manually created by hu-
man experts or automatically generated by an LLM
(Schimanski et al., 2024; Cheng et al., 2024). In
arXiv:2611.30335v1  [cs.AI]  23 Nov 2026

practice, however, realistic information-seeking be-
haviour is difficult to capture because current eval-
uation methods often employ simplified settings, in-
cluding single-turn interactions (Es et al., 2025; Lee
et al., 2025; Tang and Yang, 2024) and questions
that require information from only a single document
(Chen et al., 2023; Liu et al., 2023; Brehme et al.,
2026a). In contrast, real-world applications often re-
quire multi-hop reasoning, where answers must be
synthesized from information distributed across mul-
tiple documents rather than retrieved from a single
source (Lee et al., 2025; Tang and Yang, 2024). Fur-
thermore, users frequently engage in multi-turn con-
versations, in which the context established through
previous interactions influences subsequent queries
and responses (Brehme et al., 2026a; Zheng et al.,
2023). Existing approaches, such as MultiHop-RAG
(Tang and Yang, 2024), which automatically gener-
ates multi-hop QA datasets, and RAG-DIVE (Brehme
et al., 2026a), which dynamically evaluates RAG sys-
tems in a multi-turn setting, already address these
requirements individually. However, they do not
combine these capabilities. Specifically, existing ap-
proaches lack a framework for automatically evaluat-
ing RAG systems in a multi-hop, multi-turn setting.
To bridge this gap, we introduce MH-RAG-DIVE,
which builds upon the RAG-DIVE framework and
extends it by incorporating multi-hop queries. This
is achieved through the introduction of the Con-
text Discoverer, which identifies connected document
chunks that are subsequently used to generate multi-
hop questions. Additionally, we optimize the com-
putational cost of dynamic interaction generation by
introducing a caching algorithm that reduces unnec-
essary regeneration of questions and only creates new
interactions when required.
2 Related Work
A comprehensive evaluation of a RAG system relies
on an appropriate dataset that provides the informa-
tion against which the system is evaluated (Brehme
et al., 2026a). Early approaches to RAG evalua-
tion predominantly used single-hop QA datasets, in-
cluding SQuAD (Rajpurkar et al., 2016). Single-hop
queries can be answered using information retrieved
from a single document or passage, requiring only one
retrieval and reasoning step.
However, as RAG systems are increasingly de-
ployed in knowledge-intensive domains, their evalu-
ation must also account for multi-hop queries (Tang
and Yang, 2024). In contrast to single-hop queries,
multi-hop queries require the model to retrieve and in-tegrate information from multiple documents or pas-
sages before generating the correct answer. Individual
retrieved contexts may appear irrelevant when con-
sidered in isolation, yet become essential when com-
bined to support the required reasoning process (Park
et al., 2025). Consequently, evaluating RAG systems
on multi-hop datasets provides a more realistic assess-
ment of their retrieval capabilities and reasoning per-
formance in complex, real-world applications (Tang
and Yang, 2024; Brehme et al., 2026b).
Multi-hop RAG evaluation has traditionally been
supported by specialised benchmarks, including Hot-
potQA and MuSiQue (Trivedi et al., 2022; Yang et al.,
2018). HotpotQA established a benchmark setting
in which answering a question requires the integra-
tion of evidence from multiple supporting documents,
while distractor documents are included to assess the
robustness of the retrieval process. MuSiQue builds
upon this concept by composing multi-hop questions
from simpler single-hop questions, thereby providing
greater control over the structure of the underlying
reasoning chains. Although such benchmarks have
substantially contributed to the evaluation of multi-
hop reasoning, their static nature introduces several
challenges for contemporary RAG evaluation. In par-
ticular, publicly available datasets may be susceptible
to data contamination resulting from their inclusion
in pre-training corpora, potentially enabling LLMs
to answer questions based on memorised knowledge
rather than retrieved evidence (Singh et al., 2024).
Moreover, fixed datasets provide limited opportuni-
ties to adapt evaluation scenarios to particular applica-
tion domains or changing system requirements (Gan
et al., 2025). To address these limitations, recent re-
search has explored more flexible dataset construction
methods, including domain-specific and synthetically
generated evaluation data (Gan et al., 2025; Saad-
Falcon et al., 2024; Tang and Yang, 2024). Neverthe-
less, these methods typically generate evaluation in-
stances independently of one another and therefore do
not capture the evolving state of a conversational in-
teraction, in which earlier retrieval outcomes and gen-
erated responses can affect subsequent dialogue states
(Brehme et al., 2026a).
Despite the availability of numerous metrics for
evaluating RAG systems, multi-hop capabilities are
still frequently measured through system performance
on multi-hop question answering benchmarks (Tang
and Yang, 2024; Brehme and Jatowt, 2026). Such
evaluations typically focus on the quality of the final
answer using general answer-level metrics, leaving
the intermediate reasoning and retrieval steps largely
unassessed. Recent work has therefore begun to ad-
dress the evaluation of these intermediate processes.

For example, (Nguyen et al., 2024) introduce a frame-
work that directly evaluates Chain-of-Thought rea-
soning in multi-hop question answering and show that
a correct final answer does not necessarily imply a
valid underlying reasoning process. From a comple-
mentary retrieval perspective, (Brehme et al., 2026b)
examine the assessment of retrieved information in
multi-hop scenarios. They highlight that conventional
retrieval metrics evaluate passages individually, even
though the relevance of retrieved information may de-
pend on the combination of multiple passages. To
account for this, they propose a context-aware evalu-
ation approach that assesses the retrieved context as
a whole and reports higher agreement with human
judgements than passage-level evaluation methods.
Whereas multi-hop evaluation has largely exam-
ined complex reasoning within individual queries,
practical RAG applications commonly operate
through ongoing conversational exchanges. This has
motivated a shift towards multi-turn evaluation, in
which the system is required not only to produce
accurate responses but also to incorporate infor-
mation from preceding interactions and maintain
conversational context over time (Brehme et al.,
2026a). Recent conversational benchmarks conse-
quently include a range of interaction patterns, such
as context-dependent follow-up questions, requests
for clarification, and user corrections (Sirdeshmukh
et al., 2025). Nevertheless, the majority of existing
multi-turn datasets remain static in their design
(Cheng et al., 2024; Katsis et al., 2025). Their prede-
fined conversational trajectories prevent subsequent
queries from being influenced by the system’s actual
responses or preceding errors. As a result, such
benchmarks provide only limited insight into the
adaptive behaviour that RAG systems need to exhibit
in realistic conversational settings (Brehme et al.,
2026a).
RAG-DIVE addresses the shortcomings of static
evaluation by replacing predefined test scenarios with
dynamic LLM-to-LLM interactions (Brehme et al.,
2026a). Its use of adaptive user personas enables
a more realistic assessment of multi-turn RAG be-
haviour. However, the framework is designed around
interactions with a single, isolated document (Brehme
et al., 2026a). Consequently, it does not support the
systematic evaluation of multi-hop reasoning across
multiple documents within an evolving conversation.
This limitation leaves room for evaluation frame-
works that combine dynamic conversational interac-
tions with the need to bridge information across mul-
tiple documents.
Although RAG-DIVE’s LLM-driven dialogue
generation allows conversational RAG systems to beevaluated under flexible and realistic interaction sce-
narios, generating these simulated dialogues intro-
duces additional LLM inference overhead and con-
sequently increases computational and financial costs
(Brehme et al., 2026a). Cost efficiency is therefore
an important factor in making LLM-based evaluation
approaches scalable. One strategy for addressing the
computational demands of repeated LLM inference is
inference caching, which stores previously generated
outputs for subsequent reuse (Liu et al., 2026). Con-
ventional caching mechanisms generally require an
exact match between a new request and a previously
cached request. Semantic caching relaxes this re-
quirement by identifying requests with similar mean-
ings and reusing the corresponding previously gener-
ated outputs (Liu et al., 2026).
3 MH-RAG-DIVE
To evaluate a RAG system in a multi-hop, multi-turn
setting, we developed MH-RAG-DIVE. The frame-
work extends the previously proposed RAG-DIVE
approach (Brehme et al., 2026a).
MH-RAG-DIVE extends this architecture with
two additional components and is composed of five
core components (cf. Figure 1): (1) the Context
Discoverer (CD), which identifies multiple relevant
context chunks used to construct multi-hop questions
requiring the integration of information from mul-
tiple sources; (2) the Conversation Generator (CG),
which generates synthetic conversations; (3) the Con-
versation Validator (CV), which validates the gener-
ated conversations to ensure their quality and consis-
tency; (4) the Conversation Cacher (CC), which re-
duces computational costs by caching previously gen-
erated conversations and regenerating only affected
conversation turns instead of recreating entire conver-
sations from scratch; and (5) the Conversation Eval-
uator (CE), which evaluates the responses generated
by the RAG system.
3.1 Context Discoverer
The CD is the first component of the MH-RAG-DIVE
framework. It initializes a dedicated vector database,
referred to as the Evaluation Vector Database (V eval).
This database is used to discover relevant context
chunks for multi-hop question generation and to sup-
port context expansion throughout the course of a
conversation.
Evaluation Vector DatabaseBy default, the eval-
uation setV evalis derived directly from the raw docu-

Conversation GeneratorConversation Cacher
Context DiscovererVe v a lVT a r g e tConversation Evaluator
RAG System 
to be tested
for validation: next turn, 
conversation history & context  
Conversation GeneratorLLM for conversation: Generates the 
next conversation turn Conversation V alidator
LLM for V alidation: Decides 
if next turn is valid Evaluate 
conversation
Conversations
Validation
Correct?valid input 
to RAG regenerate
 the InputLLM for Evaluation: evaluates
the RAG answers 
Conversation Generator
123
4a
4b5bStore 
conversation
turns > n
validation resultAnswer of RAG
q1
a1
q2
a2
...turn 2
...6b
RAG
answerGenerated
input
turn 1 add turn to history
turn n
for generation: chunks, bridging topicCaches Conversation and 
Selects next turn
next cached turn5a
Context6aG0
G1a
G2cG1b
G2a
G3b G3cG2b
G3a
Chunk sampling Candidate Search
Similarity
Search (Veval)
SaSbSaSource
Chunk Bridging Topic
SaSb
Find Bridging 
Topic TbridgeDialogue T ree:
Key: 
RAG Answer y t
Value: 
Bundle Gt+1
  - Next Question
  - Bridging Topic
  - MultiHop FlagFigure 1: Illustration of MH-RAG-DIVE
ment corpus. As part of the preprocessing pipeline,
the documents are divided into overlapping chunks
using recursive character-based splitting with fixed
chunk lengths. The overlap between consecutive
chunks helps maintain semantic continuity across
chunk boundaries. Each resulting chunkd iis sup-
plemented with descriptive metadata, such as docu-
ment headers and creation dates, thereby preserving
relevant contextual information from its source docu-
ment. In addition, structural metadata is attached to
the chunks to facilitate both multi-hop context selec-
tion and context management across multiple conver-
sational turns.
Specifically, each chunk stores the identifier of
its parent document,P(d i), which enables cross-
document filtering for true multi-hop context sam-
pling. Furthermore, each chunk is assigned its se-
quential position within the parent document,Idx(d i),
together with the total number of chunks in that docu-
ment,N(d i). These structural attributes enable deter-
ministic context expansion throughout a conversation
while preserving the original document order.
Finally, all chunks are embedded and stored in
Veval, ensuring that the preprocessing pipeline re-
mains independent of the downstream retrieval and
generation architecture.Two-Stage Multi-Hop Context DiscoveryTo es-
tablish the multi-hop context for the initial query,
a two-stage context discovery process is performed.
In the first stage, an arbitrary starting chunk,d A, is
sampled fromV eval, and a candidate pool is con-
structed by retrieving its top-knearest neighbours.
This retrieval is performed using a filtered semantic k-
nearest neighbours search that enforces the constraint
P(d j)̸=P(d A), ensuring that all candidate chunks
originate from different source documents and there-
fore enable cross-document reasoning.
The second stage selects a second chunk,d B, with
the objective of completing the initial multi-hop con-
text. To identify a suitable candidate, chunks are
sampled from the retrieved neighbourhood and as-
sessed by an LLM for their thematic relationship to
dA. For each candidate, the LLM produces a poten-
tially empty set of bridging topics,T bridge , as well as a
binary confidence score indicating whether the iden-
tified semantic relationship is adequate for generat-
ing a multi-hop question. Candidates receiving a con-
fidence score of 0 are rejected, after which another
candidate is sampled. This process continues until a
suitable pair is found or allkneighbours have been
considered. If none of the candidates satisfies the re-
quired criteria,d Ais discarded and the discovery pro-
cess is restarted using a newly sampled initial chunk.
Once a valid pair has been identified, the resulting

source set,S1 :={d A,dB}, together with the corre-
sponding bridging topics,T bridge , is forwarded to the
CG to generate the initial multi-hop query 1.
Deterministic Context ExpansionDuring the con-
versation, the CD incrementally expands the active
context by adding adjacent chunks from the same
source documents. This expansion is controlled by
two optional trigger parameters,αandβ(1<α,β≤
n, wherenis the total number of dialogue turns),
which specify the turns at which the contexts ofd A
andd Bare expanded, respectively. Consequently,
the context can be expanded either simultaneously
(α=β) or at different stages of the conversation. Be-
fore these trigger turns, the active context remains un-
changed (S t=S 1).
Context expansion follows a configurable traver-
sal direction,dir∈ {above,below}, which determines
whether the preceding or succeeding chunk in the
parent document is retrieved. If the selected direc-
tion reaches a document boundary, the traversal direc-
tion is automatically reversed. The retrieved adjacent
chunk is then added to the active context, i.e.,S t=
St−1∪{d ad j}, allowing the CG to produce follow-up
questions based on an expanded context while pre-
serving the multi-hop nature of the dialogue.
3.2 Conversation Generator
The CG is responsible for generating the conversa-
tion. As in the original RAG-DIVE approach, it per-
forms the same core tasks described by RAG-DIVE
(Brehme et al., 2026a). To process the new multi-
source input provided by the CD, the CG is prompted,
following (Tang and Yang, 2024), to formulate a
question that requires integrating information from
both context chunks based on the established seman-
tic links. The CG’s output schema is extended to
include a finalBridging Topic, which is synthesised
from the candidate setT bridge and the generatedQuery
Type. For this purpose, we used three types defined
by (Tang and Yang, 2024): inference, which refers
to cases where information from one document must
be retrieved and used as an intermediate step before
the final search query can be formulated to identify
the document containing the information required for
the final answer; comparison, where two entities are
compared; and temporal, where two items are re-
lated temporally. In the first turn, the question is re-
quired to involve multi-hop reasoning. In subsequent
turns, multi-hop reasoning is optional. Therefore,
only multi-hop questions in the first turn are classified
as multi-hop questions, as subsequent turns do not
introduce new documents but only extend the exist-ing chunks. Consequently, we cannot reliably deter-
mine whether these follow-up questions genuinely re-
quire multi-hop reasoning. The CG produces a com-
plete output bundle, denoted byG 1, containing the
RAG input,standalone question,query type,ground-
truth answer, binaryMulti-Hop Flag, and synthesised
bridging topic. This bundle is then passed from the
CG to the CV for subsequent processing 2.
3.3 Conversation Validator
The CV validates the output of the CG. As in the orig-
inal RAG-DIVE framework, it follows the validation
procedure proposed by RAG-DIVE 34(Brehme
et al., 2026a). In addition to the baseline pass/fail cri-
teria, the CV verifies two further aspects for the ini-
tial turn:Query Type Alignment, which determines
whether the generated question accurately reflects the
declared query type, andMulti-Hop Integrity, which
ensures that both context chunks are required to an-
swer the question. Queries that can be answered using
information from a single chunk are rejected.
3.4 Conversation Cacher
To avoid regenerating every conversation turn, we in-
troduce the CC. This component caches each gener-
ated turn and determines whether regeneration is re-
quired.
The cache is organized as a tree structure. Initially,
the source setS 1and the CG’s initial output bundle
G1are stored as the root node. In subsequent runs,
the framework retrieves these cached elements to in-
stantly initialize the dialogue and establish a shared
starting point. Since RAG systems can produce vari-
able responses, the cache tree grows dynamically by
creating new branches for divergent RAG outputs.
The CV and semantic similarity are used to navigate
the cache and determine whether existing conversa-
tion paths can be reused or whether new branches
must be generated.
At each turnt, a node corresponds to a specific di-
alogue state and maintains three primary components:
the target system responsey t, the cached output bun-
dleG t+1, and references to its child nodes. For termi-
nal states, the latter is an empty set. The hyperparam-
eters controlling the dialogue progression,α,β, and
dir, are stored together with the conversation nodes
to maintain a consistent tree structure across different
runs. Persisting these parameters ensures that the dy-
namic context expansion remains compatible with the
cached dialogue trajectories. In contrast, the active
source setS t+1is not stored as part of the cached state.
Since context expansion is deterministically governed

by the predefined triggers and remains synchronised
with the turn indext.
Once the target RAG system delivers its current
responsey t5a, the CC computes the semantic simi-
larity ofy tto all cached response keys ˜Ytat the current
node.
The conversation continues from the cached re-
sponse with the highest semantic similarity 6a. The
cached bundle ˜Gt+1is then validated by the CV
against the current conversation historyH t3. If the
CV accepts the cached bundle, the corresponding turn
is reused 4a. If no suitable cached branch is avail-
able, the current turn is regenerated 4b, and the re-
sulting sequence is added as a new branch to the cur-
rent node. The conversation is subsequently gener-
ated and cached through the final turnn, allowing the
dialogue tree to expand incrementally as new system
interactions are encountered.
3.5 Conversation Evaluator
The CE evaluates the RAG system’s responses us-
ing the same evaluation criteria as the original RAG-
DIVE framework 5b6b(Brehme et al., 2026a).
Specifically, it employs the four single-turn met-
rics—context recall, context precision, faithfulness,
and correctness—as well as the two multi-turn met-
rics, forgetfulness and context retention. To provide
a more fine-grained analysis, MH-RAG-DIVE ex-
tends this evaluation by filtering the single-turn met-
rics according to theMulti-Hop Flag, thereby report-
ing performance separately for single-hop and multi-
hop queries. This produces both an overall evaluation
score and a detailed overview of the RAG system’s
performance across different retrieval and reasoning
settings.
4 Experimental Setup
To validate MH-RAG-DIVE, we evaluate six differ-
ent RAG setups on a common knowledge dataset,
CLAPNQ (Rosenthal et al., 2024), and compare their
performance against both the static CLAPNQ dataset
and the original RAG-DIVE results. Additionally, we
evaluate MH-RAG-DIVE in an industrial setting us-
ing a RAG system developed by Kufgem GmbH, a
software company providing IT solutions for munici-
palities.
MH-RAG-DIVEFor the knowledge base, we used
the Wikipedia articles provided in the CLAPNQ
dataset to constructV eval. We chunked theWikipedia articles using aRecursiveCharacter-
TextSplitter(LangChain, 2025) with a chunk size of
3500 characters and an overlap of 525 characters, and
usedgemini-embedding-001as the embedding model
(Google, 2026). This configuration served as the base
Vevalfor all experiments. To run MH-RAG-DIVE,
we used different LLMs for the individual compo-
nents of the pipeline. For the CD, we usedgemini-
3.1-flash-lite(Google Cloud, 2026a). For the CG, we
usedgemini-3.1-pro-previewfor the first turn (Google
Cloud, 2026b), andgemini-3.1-flash-litein all subse-
quent turns (Google Cloud, 2026a). For the CV , we
usedgpt-5.6-luna(OpenAI, 2026), whilegpt-5-nano
was used as for the CE (OpenAI, 2025).
RAG SetupsTo run MH-RAG-DIVE, we config-
ured six different RAG setups. We defined one base
RAG system and varied a single parameter for each
of the other configurations to investigate its effect on
the evaluation results.
For theV target, we used the CLAPNQ dataset and
chunked the documents with a chunk size of 500 char-
acters and no overlap. This chunking configuration
was kept fixed across all RAG setups.
For the embedding model, we used three dif-
ferent configurations. The base setup usedgemini-
embedding-001(Google, 2026). For comparison,
we additionally usedBAAI/bge-small-en-v1.5(Xiao
et al., 2023) andsentence-transformers/all-MiniLM-
L6-v2(Reimers and Gurevych, 2020).
We also varied the number of retrieved chunks.
The base configuration retrieved five chunks per
query, while additional configurations retrieved either
one or eight chunks. Finally, we included an Agentic
RAG setup that allows the system to perform multiple
retrieval steps instead of relying on a single retrieval
step, as in the base configuration.
Across all setups, we usedgemma-4-31b-itas the
underlying LLM (Google DeepMind, 2026). The
RAG systems were implemented using LangChain
(LangChain, 2025).
We conducted the experiments using 100 conver-
sations with five turns each, resulting in a total of 500
QA pairs. Additionally, we performed a consistency
check by running MH-RAG-DIVE ten times on the
base RAG setup to assess the consistency and repro-
ducibility of the results.
Human ValidationTo assess the quality of the gen-
erated questions, we sampled 100 turns and manually
evaluated each turn and its corresponding conversa-
tion using the criteria proposed by (Lee et al., 2024).
The evaluation was conducted independently by two

individuals. At the turn level, we assessed correct-
ness, answerability, and plausibility, while at the dia-
logue level, we evaluated diversity and coherence. To
additionally assess whether the multi-hop questions
correctly capture the intended multi-hop structure, we
introduced a new metric, multi-hop integrity. This
metric measures whether all retrieved chunks are nec-
essary to answer the question, thereby verifying that
the question genuinely requires the intended multi-
hop reasoning process.
Industrial Use CaseTo assess whether our ap-
proach generalizes to a domain-specific setting, we
evaluated MH-RAG-DIVE on the RAG system of
Kufgem GmbH, which is based on their k5|Next plat-
form (Kufgem GmbH, 2026). The k5|Next platform
provides digital administration solutions for munici-
palities. For this evaluation, we used the platform’s
documentation as the document base and constructed
Vevalusing the same parameters as in our other exper-
iments.
We applied MH-RAG-DIVE to their RAG sys-
tem and evaluated its performance using the synthetic
dataset provided by them. We then compared the re-
sults obtained with MH-RAG-DIVE against the per-
formance measured using the existing synthetic eval-
uation dataset and the RAG-DIVE baseline.
To facilitate reproducibility, all code and exper-
imental data are publicly available in our GitHub
repository1.
5 Validation of MH-RAG-DIVE
In this section, we evaluate the performance of MH-
RAG-DIVE by comparing it with two baseline ap-
proaches, validating the results through human evalu-
ation, and demonstrating its applicability in an indus-
trial setting.
5.1 Question Quality
First, we validated the quality of the generated ques-
tions. The human evaluation showed that the ques-
tion quality exceeded 90% across all evaluated met-
rics, except for plausibility, where one reviewer rated
only 89% of the turns as plausible. 93% of the ques-
tions were assessed as correct, meaning that both the
ground-truth answer and the standalone question were
generated correctly. Furthermore, 93% of the ques-
tions were answerable using the provided chunks.
1https://github.com/Daniel-Innsbruck/MH-RAG-DIVEThe multi-hop integrity metric showed that 95%
of the multi-hop questions in the first turn were gen-
uine multi-hop questions that required combining in-
formation from both chunks to derive the answer,
thereby providing the intended challenge for the RAG
system. At the conversation level, 90% of the conver-
sations were assessed as coherent and diverse. Over-
all, these results demonstrate the high quality of both
the generated questions and the resulting conversa-
tions.
5.2 Conversation Cacher
To validate the usefulness of the CC, we evaluated the
acceptance rate of the CV for an existing turn. This
acceptance rate is used as the cache hit rate. In the first
turn, we observed a hit rate of 100%, since the initial
turn is reused for every new conversation, followed by
71.4% in the second turn, 50% in the third turn, 35%
in the fourth turn, and 23.7% in the fifth turn. These
results demonstrate how frequently a generated turn
can be reused.
To evaluate the impact on token consumption, we
compared the token usage of MH-RAG-DIVE with
and without caching and also compared it with the
original RAG-DIVE framework. Table 1 shows that
the CC reduces the number of CG tokens by 45%.
At the same time, it increases the number of CV to-
kens by approximately 11%, resulting in an overall
reduction of around 28% in token consumption. Ad-
ditionally, RAG-DIVE uses more than twice as many
tokens, with a total of 233,330 tokens, indicating that
MH-RAG-DIVE is less computationally expensive in
terms of token usage.
Both approaches require the same number of to-
kens for the CE, which amounts to 480,000 tokens.
Table 1: Comparison of Average Token Usage Across MH-
RAG-DIVE With and Without Caching and RAG-DIVE.
MH-RD* denotes MH-RAG-DIVE without caching.
Approach CG CV CD Total
MH-RD 30009 34618 0 64627
MH-RD* 54801 31218 4671 90690
RAG-DIVE 116731 116599 0 233330
5.3 Consistency
To assess whether the results remain consistent when
additional context is introduced, we ran the approach
10 times. We measured how often the CC reused a
turn successfully and examined the variation in per-

Table 2: Evaluation Consistency (n=10)
Metric Mean Std Min Max
Context Retention 0.87 0.04 0.79 0.93
Forgetfulness 0.30 0.05 0.21 0.41
Correctness 0.63 0.02 0.60 0.66
Faithfulness 0.71 0.01 0.7 0.73
Context Precision 0.59 0.02 0.56 0.61
Context Recall 0.67 0.01 0.64 0.69
formance across runs for each setup.
Overall, we observed very low variance for the
single-turn metrics, with a maximum standard devi-
ation of 0.02 and a largest difference of 0.06 in total
correctness. In contrast, the multi-turn metrics exhib-
ited slightly higher variance, with values of 0.04 for
context retention and 0.05 for forgetfulness. The sam-
ple size for these metrics is smaller, as they are based
on 100 conversations rather than the 500 individual
turns used for the single-turn evaluation. Looking at
the multi-hop turns, which consist only of the initial
turn, we observed similar performance, with a maxi-
mum variance of 0.02.
5.4 Evaluation Sensitivity
1 2 3 4 5 6
Setup0.00.20.40.60.81.0Context Retention
1 2 3 4 5 6
Setup0.00.20.40.60.81.0Forgetfulness
1 2 3 4 5 6
Setup0.00.20.40.60.81.0Correctness
1 2 3 4 5 6
Setup0.00.20.40.60.81.0Faithfulness
1 2 3 4 5 6
Setup0.00.20.40.60.81.0Context Precision
1 2 3 4 5 6
Setup0.00.20.40.60.81.0Context Recall
Figure 2: All metrics across six RAG configurations: (1)
baseline, (2) one chunk, (3) eight chunks, (4) all-MiniLM
embeddings, (5) BGE-small embeddings, and (6) agentic
RAG.—•— MH-RAG-DIVE(all turns);- -♦- - MH-
RAG-DIVE(root turns only);—■— RAG-DIVE; and—
▲— CLAPNQ.
To assess the sensitivity of our approach, we
evaluated MH-RAG-DIVE across six different se-
tups and compared its performance with the originalRAG-DIVE and the human-generated questions from
CLAPNQ (cf. Figure 2).
For the single-turn evaluation, we considered
three question-generation settings. Overall, the
RAG system achieved the best performance on the
CLAPNQ questions across all metrics, except for
Context Recall in the one-chunk setup, where all ap-
proaches achieved comparable results. Comparing
MH-RAG-DIVE with RAG-DIVE, the latter gener-
ally achieved higher Faithfulness and Context Preci-
sion. The two approaches performed comparably in
Faithfulness for the Agentic and eight-chunk setups.
For Correctness, both approaches achieved similar re-
sults in the Base, BGE-small, and Agentic setups,
while RAG-DIVE performed better in the remaining
setups. Context Recall remained comparable between
MH-RAG-DIVE and RAG-DIVE across all evaluated
setups.
Looking at the performance trends, all three ap-
proaches exhibit broadly similar patterns across the
evaluated setups. Correctness is highest for the Agen-
tic setup, followed by the eight-chunk configura-
tion, while the one-chunk configuration consistently
achieves the lowest correctness. For MH-RAG-DIVE
and CLAPNQ, the one-chunk setup is followed by the
All-MiniLM and then the BGE-small configurations.
In contrast, for RAG-DIVE, BGE-small achieved bet-
ter performance than All-MiniLM.
Faithfulness follows a similar trend. For Context
Precision, however, the two embedding-based config-
urations generally perform worse than the one-chunk
setup. For both CLAPNQ and RAG-DIVE, increas-
ing the context to eight chunks does not improve Con-
text Precision compared to the one-chunk configu-
ration. In contrast, MH-RAG-DIVE benefits from
the larger context, achieving higher Context Precision
with eight chunks than with one chunk.
The trends for Context Recall largely resemble
those observed for Correctness, with one notable
difference: the eight-chunk configuration achieves
higher Context Recall than the Agentic setup.
Overall, MH-RAG-DIVE exhibits larger perfor-
mance differences across the evaluated setups than
RAG-DIVE. For example, Correctness in the one-
chunk setup is approximately 15 percentage points
lower for MH-RAG-DIVE than for RAG-DIVE,
whereas both approaches achieve comparable perfor-
mance with eight chunks. In contrast, the CLAPNQ
results remain relatively consistent across setups, with
little variation in most metrics, except for Context Re-
call, which shows more pronounced differences.
The multi-turn metrics are available only for MH-
RAG-DIVE and RAG-DIVE, as CLAPNQ consists
exclusively of single-turn interactions. For Con-

text Retention, RAG-DIVE achieves equal or better
performance than MH-RAG-DIVE across all evalu-
ated setups. In contrast, MH-RAG-DIVE performs
equally well or better than RAG-DIVE on Forget-
fulness. The overall performance trends are simi-
lar across the two approaches, with the main differ-
ences again observed between the two embedding-
based configurations, consistent with the single-turn
results.
5.4.1 MultiHop Questions
In addition to the overall scores, MH-RAG-DIVE
provides a separate score for multi-hop questions by
labeling the initial turn as a multi-hop question. This
enables a more fine-grained analysis of RAG perfor-
mance specifically on multi-hop questions (cf. Fig-
ure 2). The results indicate that the RAG systems
generally struggle more with multi-hop questions, as
reflected by their lower scores. This effect is par-
ticularly pronounced for the one-chunk configuration
and the setup using the BGE-small embedding model.
For the remaining setups, the differences are gener-
ally smaller, with multi-hop questions yielding mostly
lower or comparable performance. The only notable
exception is Context Precision, where the multi-hop
configurations achieve higher scores in the Agentic
and eight-chunk setups.
5.5 Industrial Use Case
Table 3: Comparison of the original setup (Ori) with RAG-
DIVE (RD) and MH-RAG-DIVE (MH-RD) for the indus-
trial use case.
Metric MH-RD RD Ori
Context Retention 1.0 0.975 –
Forgetfulness 0.00 0.10 –
Correctness 0.65 0.84 0.88
Faithfulness 0.61 0.66 0.71
Context Precision 0.63 0.87 0.95
Context Recall 0.68 0.85 0.73
To evaluate MH-RAG-DIVE in an industrial set-
ting and assess whether the approach generalizes be-
yond an artificial benchmark, we evaluated three ap-
proaches on an industrial RAG system provided by
Kufgem GmbH. We compared RAG-DIVE and MH-
RAG-DIVE against the company’s existing QA set,
which is currently used for evaluating and optimizing
their RAG system.
Using RAG-DIVE and MH-RAG-DIVE enables
evaluation in a multi-turn setting and additionally pro-
vides two multi-turn metrics: Context Retention and
Forgetfulness. The remaining single-turn metrics areavailable for all three approaches. Overall, the RAG
system showed the lowest performance on MH-RAG-
DIVE, followed by RAG-DIVE, while achieving the
highest performance on the existing QA set, for which
the system has already been evaluated and optimized.
The only exception was Context Recall, where the
RAG system performed better with RAG-DIVE than
with the existing QA set.
6 Discussion
Our experiments demonstrate the applicability of our
proposed evaluation approach in both an artificial
setup based on Wikipedia data and a domain-specific
setting using technical documentation. In both set-
tings, it provides a more challenging evaluation of
RAG systems, reflected in lower scores compared to
the RAG-DIVE baseline and simple single-turn QA
pairs. This suggests that the multi-hop formulation
can expose weaknesses that may remain hidden when
evaluating RAG systems using simpler, single-turn
questions.
Despite the increased difficulty, the consistency
checks show that MH-RAG-DIVE produces stable re-
sults across repeated runs, indicating that it can pro-
vide a reliable evaluation. This consistency is sup-
ported by the caching and validation mechanisms of
the CV . Furthermore, comparisons across the three
evaluated approaches demonstrate consistent perfor-
mance patterns across different experimental setups.
In general, RAG systems struggle more with MH-
RAG-DIVE because the multi-hop questions require
the retrieval of multiple relevant pieces of informa-
tion. This effect is particularly visible in the one-
and eight-chunk configurations. In the eight-chunk
setup, however, the performance difference compared
to the RAG-DIVE evaluation is less pronounced, as
the multi-hop questions require several chunks to be
retrieved to obtain the correct answer. In contrast,
the other evaluation settings contain no multi-hop
questions, meaning that a single correctly retrieved
chunk can often be sufficient to answer the ques-
tion. Consequently, the difference between the one-
and eight-chunk configurations is more pronounced
for MH-RAG-DIVE. Overall, RAG-DIVE exhibits
smaller performance differences between configura-
tions than MH-RAG-DIVE. We attribute this to the
lower difficulty of the questions used by RAG-DIVE:
simpler questions can often be answered successfully
even with less effective retrieval configurations. In
contrast, the more challenging multi-hop questions
in MH-RAG-DIVE amplify differences between re-
trieval setups, making the strengths and weaknesses

of each configuration more apparent.
Additionally, the eight-chunk configuration
achieves higher Context Recall than the Agentic
setup. With eight chunks, a larger number of poten-
tially relevant chunks is retrieved deterministically,
whereas the Agentic setup relies on the agent to
determine how many chunks to retrieve. If the agent
retrieves fewer chunks, relevant information may be
missed, resulting in lower recall.
An observation concerns the choice of embedding
model. While all-MiniLM performed worst among
the evaluated embedding configurations for MH-
RAG-DIVE and CLAPNQ, the BGE-small model
achieved better performance for RAG-DIVE. This
difference in performance trends warrants further in-
vestigation to understand why the effectiveness of the
embedding models varies across the evaluation ap-
proaches.
In addition to improving question quality and in-
creasing the difficulty of the evaluation, we introduce
the CC, which reduces token usage by reusing pre-
viously generated questions. This reduction in to-
ken consumption can lower computational and energy
costs. Our experiments demonstrate that the CC suc-
cessfully reuses previously generated questions and
quantify the resulting savings compared to the orig-
inal approach. Despite the reduction in token usage
achieved by the Conversation Cacher, the majority of
the tokens are still consumed by the CE, which cur-
rently relies on the RAGAS framework. Future work
could therefore investigate ways to reduce the com-
putational and token costs of this component. Addi-
tionally, evaluating the CE using self-hosted models
could further reduce reliance on external APIs and as-
sociated costs, while also providing insights into the
performance and feasibility of locally deployed eval-
uation models.
One potential limitation of our approach is re-
triever bias arising from the architecture of the CD,
which retrieves chunks based on semantic similar-
ity. If the same retriever is used by the evaluated
RAG system, this could favor systems that employ
similar retrieval mechanisms and potentially lead to
artificially similar performance. To investigate this
possibility, we evaluated three different RAG config-
urations using different embedding models and ex-
amined whether they exhibited similar performance
patterns. The observed trends were similar to those
of the human-generated CLAPNQ questions, whereas
RAG-DIVE showed different trends, with BGE-small
performing worst rather than All-MiniLM. These dif-
ferences suggest that further investigation is required
to determine whether retriever bias affects the evalu-
ation. Therefore, the potential influence of retrieverbias should be considered when interpreting the re-
sults and determining which RAG configuration per-
forms best. Future work will investigate this effect in
greater detail.
A second potential limitation is LLM circularity,
as an LLM is used to validate questions generated by
an LLM. This setup could introduce biases if the eval-
uator favors outputs produced by models with similar
characteristics. To mitigate this risk, we used different
LLM architectures for question generation and valida-
tion and additionally conducted a human evaluation
to verify the quality of the generated conversations.
Nevertheless, users of the approach should remain
aware of the potential limitations of LLM-as-a-judge
evaluation and avoid overfitting RAG systems to the
evaluation model. Additional evaluation is therefore
required before drawing definitive conclusions about
the best-performing RAG configuration. In practice,
this could include human-in-the-loop evaluation or
feedback from real users.
7 Conclusion
This paper introduces an extension of the RAG-DIVE
evaluation approach by incorporating the CD to gen-
erate multi-hop questions, enabling a more complex
and comprehensive evaluation. Additionally, it in-
troduces the CC to reduce token usage and, conse-
quently, the cost of the evaluation process.
Our experiments demonstrate the effectiveness
of the proposed approach compared with the RAG-
DIVE baseline and show that the CC can substantially
reduce token consumption. Overall, this extension
provides a more complex and cost-efficient evaluation
and demonstrates its applicability in an industrial use
case involving domain-specific data.
ACKNOWLEDGEMENTS
We would like to thank Kufgem GmbH for provid-
ing access to their RAG system and the associated
data, which enabled us to validate our approach us-
ing a real-world, domain-specific application.
During the preparation of this paper, we used
ChatGPT and Grammarly for language editing, gram-
mar, and spelling checks. GitHub Copilot and Claude
Code were used to assist with software development
and coding-related tasks. All generated content and
code were reviewed and verified by the authors.

REFERENCES
Brehme, L., Dornauer, B., B ¨ottcher, J.-H., Schmid, K.,
Racasan, M.-C., and Breu, R. (2026a). Rag-dive: A
dynamic approach for multi-turn dialogue evaluation
in retrieval-augmented generation. InProceedings of
the IEEE/ACM 5th International Conference on AI
Engineering - Software Engineering for AI, CAIN ’26,
page 74–84, New York, NY , USA. Association for
Computing Machinery.
Brehme, L., Dornauer, B., Str ¨ohle, T., Ehrhart, M., and
Breu, R. (2025a). Retrieval-augmented generation in
industry: An interview study on use cases, require-
ments, challenges, and evaluation. InProceedings
of the 17th International Joint Conference on Knowl-
edge Discovery, Knowledge Engineering and Knowl-
edge Management - KDIR, pages 110–122. INSTICC,
SciTePress.
Brehme, L. and Jatowt, A. (2026). Automating Multi-
Hop RAG Evaluation via TRIAD: From Con-
text Extraction to Validated Dataset Generation.
arXiv:2608.21558 [cs.CL].
Brehme, L., Str ¨ohle, T., and Breu, R. (2025b). Can llms be
trusted for evaluating rag systems? a survey of meth-
ods and datasets. In2025 IEEE Swiss Conference on
Data Science (SDS), page 16–23. IEEE.
Brehme, L., Str ¨ohle, T., and Breu, R. (2026b). Evaluating
multi-hop reasoning in rag systems: A comparison of
llm-based retriever evaluation strategies.
Chen, J., Lin, H., Han, X., and Sun, L. (2023). Benchmark-
ing large language models in retrieval-augmented gen-
eration.
Cheng, Y ., Mao, K., Zhao, Z., Dong, G., Qian, H., Wu,
Y ., Sakai, T., Wen, J.-R., and Dou, Z. (2024). Coral:
Benchmarking multi-turn conversational retrieval-
augmentation generation.
Es, S., James, J., Espinosa-Anke, L., and Schockaert, S.
(2025). Ragas: Automated evaluation of retrieval aug-
mented generation.
Gan, A., Yu, H., Zhang, K., Liu, Q., Yan, W., Huang, Z.,
Tong, S., and Hu, G. (2025). Retrieval augmented
generation evaluation in the era of large language
models: A comprehensive survey.
Gao, Y ., Xiong, Y ., Gao, X., Jia, K., Pan, J., Bi, Y ., Dai, Y .,
Sun, J., Wang, M., and Wang, H. (2024). Retrieval-
augmented generation for large language models: A
survey.
Google (2026). Embeddings. Accessed: 2026-04-22.
Google Cloud (2026a).Gemini 3.1 Flash Lite Documen-
tation and Model Specifications. Google LLC. Ac-
cessed: 2026-08-20.
Google Cloud (2026b).Gemini 3.1 Pro Documentation and
Model Specifications. Google LLC. Accessed: 2026-
08-20.
Google DeepMind (2026). Gemma 4 model card.
Katsis, Y ., Rosenthal, S., Fadnis, K., Gunasekara, C., Lee,
Y .-S., Popa, L., Shah, V ., Zhu, H., Contractor, D., and
Danilevsky, M. (2025). Mtrag: A multi-turn conversa-
tional benchmark for evaluating retrieval-augmented
generation systems.Kufgem GmbH (2026). k5|Next - Das clevere Gemeindem-
anagement — k5next.at.https://www.k5next.at/.
[Accessed 20-08-2026].
Kukreja, S., Kumar, T., Bharate, V ., Purohit, A., Dasgupta,
A., and Guha, D. (2024). Performance evaluation of
vector embeddings with retrieval-augmented genera-
tion. In2024 9th International Conference on Com-
puter and Communication Systems (ICCCS), pages
333–340.
LangChain (2025).LangChain.
Lee, J., Kwon, D., and Jin, K. (2025). Grade: Generating
multi-hop qa and fine-grained difficulty matrix for rag
evaluation.
Lee, Y .-S., Gunasekara, C., Contractor, D., Astudillo, R. F.,
and Florian, R. (2024). Multi-document grounded
multi-turn synthetic dialog generation.
Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin,
V ., Goyal, N., K ¨uttler, H., Lewis, M., tau
Yih, W., Rockt ¨aschel, T., Riedel, S., and Kiela,
D. (2021). Retrieval-augmented generation for
knowledge-intensive nlp tasks.
Liu, X., Atalar, B., Dai, X., Zuo, J., Wang, S., Lui, J.
C. S., Chen, W., and Joe-Wong, C. (2026). Semantic
caching for low-cost llm serving: From offline learn-
ing to online adaptation.
Liu, Y ., Huang, L., Li, S., Chen, S., Zhou, H., Meng, F.,
Zhou, J., and Sun, X. (2023). Recall: A benchmark for
llms robustness against external counterfactual knowl-
edge.
Lyu, Y ., Li, Z., Niu, S., Xiong, F., Tang, B., Wang, W., Wu,
H., Liu, H., Xu, T., and Chen, E. (2025). Crud-rag:
A comprehensive chinese benchmark for retrieval-
augmented generation of large language models.ACM
Trans. Inf. Syst., 43(2).
Nguyen, M.-V ., Luo, L., Shiri, F., Phung, D., Li, Y .-F., Vu,
T.-T., and Haffari, G. (2024). Direct evaluation of
chain-of-thought in multi-hop reasoning with knowl-
edge graphs.
OpenAI (2025).OpenAI Models Documentation: GPT-5-
nano Specifications. OpenAI. Accessed: 2026-09-21.
OpenAI (2026).OpenAI Models Documentation: GPT-5.6
Luna Specifications. OpenAI. Accessed: 2026-09-21.
Park, J., Pyeon, S., Kim, J., Cabal, R. C., Ding, Y ., and
Han, S. C. (2025). DocHop-QA: Towards Multi-Hop
Reasoning over Multimodal Document Collections.
arXiv:2508.15851 [cs].
Rajpurkar, P., Zhang, J., Lopyrev, K., and Liang, P. (2016).
Squad: 100,000+ questions for machine comprehen-
sion of text.
Reimers, N. and Gurevych, I. (2020). Making monolin-
gual sentence embeddings multilingual using knowl-
edge distillation.
Rosenthal, S., Sil, A., Florian, R., and Roukos, S. (2024).
Clapnq: Cohesive long-form answers from passages
in natural questions for rag systems.
Saad-Falcon, J., Khattab, O., Potts, C., and Zaharia, M.
(2024). Ares: An automated evaluation framework
for retrieval-augmented generation systems.
Schimanski, T., Ni, J., Mart ´ın, R. S., Ranger, N., and Leip-
pold, M. (2024). ClimRetrieve: A benchmarking

dataset for information retrieval from corporate cli-
mate disclosures. In Al-Onaizan, Y ., Bansal, M., and
Chen, Y .-N., editors,Proceedings of the 2024 Confer-
ence on Empirical Methods in Natural Language Pro-
cessing, pages 17509–17524, Miami, Florida, USA.
Association for Computational Linguistics.
Singh, A. K., Kocyigit, M. Y ., Poulton, A., Esiobu, D.,
Lomeli, M., Szilvasy, G., and Hupkes, D. (2024).
Evaluation data contamination in llms: how do we
measure it and (when) does it matter?
Sirdeshmukh, V ., Deshpande, K., Mols, J., Jin, L., Cardona,
E.-Y ., Lee, D., Kritz, J., Primack, W., Yue, S., and
Xing, C. (2025). Multichallenge: A realistic multi-
turn conversation evaluation benchmark challenging
to frontier llms.
Tang, Y . and Yang, Y . (2024). Multihop-rag: Benchmarking
retrieval-augmented generation for multi-hop queries.
Trivedi, H., Balasubramanian, N., Khot, T., and Sabharwal,
A. (2022). Musique: Multihop questions via single-
hop question composition.
Xiao, S., Liu, Z., Zhang, P., and Muennighoff, N. (2023). C-
pack: Packaged resources to advance general chinese
embedding.
Yang, Z., Qi, P., Zhang, S., Bengio, Y ., Cohen, W. W.,
Salakhutdinov, R., and Manning, C. D. (2018). Hot-
potqa: A dataset for diverse, explainable multi-hop
question answering.
Zheng, L., Chiang, W.-L., Sheng, Y ., Zhuang, S., Wu, Z.,
Zhuang, Y ., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang,
H., Gonzalez, J. E., and Stoica, I. (2023). Judging
llm-as-a-judge with mt-bench and chatbot arena.
APPENDIX
Results

Table 4: Underlying Data for Figure 2: Comparison of RAG modifications with the baseline (complete history, context list
size = 10; cf. Table 2, 5 turns).
Modification Approach Context Retention Forgetfulness Correctness Faithfulness Context Precision Context Recall
Consistency Baseline
MH-RAG-DIVE (All)Min 0.7900 0.2100 0.6000 0.6996 0.5597 0.6390
Max 0.9300 0.4100 0.6560 0.7304 0.6115 0.6875
MH-RAG-DIVE (Roots)Min – – 0.6500 0.6647 0.4785 0.6883
Max – – 0.7000 0.7308 0.5184 0.7350
Baseline Evaluation of RAG-DIVE and ClapNQ
RAG-DIVE 0.8800 0.4100 0.6520 0.7765 0.6285 0.6320
ClapNQ – – 0.8567 0.8706 0.8989 0.8464
Embedding Model Modification
BAAI/bge-small-en-v1.5MH-RAG-DIVE (All)0.7300* 0.4900* 0.4960* 0.5822* 0.4302* 0.5018*
MH-RAG-Dive (Roots) – –0.4800* 0.5247* 0.4052* 0.5950*
RAG-DIVE 0.8600 0.4800 0.4760 0.6460 0.4866 0.5178
ClapNQ – – 0.7733 0.9135 0.7854 0.7319
sentence-transformers/all-MiniLM-L6-v2MH-RAG-DIVE (All)0.7600*0.41000.4320* 0.5186* 0.4233* 0.4770*
MH-RAG-Dive (Roots) – –0.2700* 0.3463* 0.3686* 0.5017*
RAG-DIVE 0.8200 0.5100 0.5520 0.6909 0.4894 0.5244
ClapNQ – – 0.7300 0.9050 0.7568 0.6760
Number of Contexts Modification
1 ContextMH-RAG-DIVE (All)0.6800* 0.4200* 0.3080* 0.3731* 0.5380* 0.3873*
MH-RAG-Dive (Roots) – –0.0500* 0.0958* 0.4200* 0.2650*
RAG-DIVE 0.8182 0.5354 0.4525 0.6434 0.6222 0.4116
ClapNQ – – 0.7200 0.9142 0.8867 0.4083
8 ContextsMH-RAG-DIVE (All) 0.8700 0.23000.6840* 0.7915*0.57170.7523*
MH-RAG-Dive (Roots) – –0.7800* 0.7999* 0.5303* 0.8067*
RAG-DIVE 0.8500 0.2800 0.6980 0.7990 0.6083 0.7142
ClapNQ – – 0.8633 0.9350 0.8512 0.8807
Agentic Modification
AgenticMH-RAG-DIVE (All)0.9700* 0.0500* 0.7960* 0.8627*0.59040.7307*
MH-RAG-Dive (Roots) – –0.8700* 0.8956* 0.4633* 0.8217*
RAG-DIVE 1.0000 0.0300 0.8000 0.8788 0.6563 0.6970
ClapNQ – – 0.8963 0.9325 0.8762 0.8217
*Values outside the min–max range of the consistency baseline.
Table 5: Human Validation (sample size: 100 turns)
correct answer-
ableplaus-
iblemulti-
hopdi-
verseco-
herent
T1 93% 94% 91% 95% 95% 90%
T2 93% 93% 89% 95% 90% 90%
Table 6: Evaluation Consistency: Overall vs. Multi-Hop
Roots (n=10)
Metric Mean Std Min Max
All Turns (Complete Dialogues)
Context Retention 0.87 0.04 0.79 0.93
Forgetfulness 0.30 0.05 0.21 0.41
Correctness 0.63 0.02 0.60 0.66
Faithfulness 0.71 0.01 0.7 0.73
Context Precision 0.59 0.02 0.56 0.61
Context Recall 0.67 0.01 0.64 0.69
Multi-Hop Roots Only (Turn 0)
Correctness 0.68 0.02 0.65 0.70
Faithfulness 0.69 0.02 0.66 0.73
Context Precision 0.50 0.01 0.48 0.52
Context Recall 0.71 0.02 0.69 0.74