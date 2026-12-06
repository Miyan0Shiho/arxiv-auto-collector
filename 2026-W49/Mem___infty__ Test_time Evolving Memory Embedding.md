# Mem-$\infty$: Test-time Evolving Memory Embedding Models

**Authors**: Guibin Zhang, Chuanrui Hu, Yafeng Deng, Shuicheng Yan

**Published**: 2026-12-03 07:13:04

**PDF URL**: [https://arxiv.org/pdf/2612.05129v1](https://arxiv.org/pdf/2612.05129v1)

## Abstract
Long-term memory supports foundation-model agents across sessions and tasks. Existing memory harnesses entrust memory formation, revision, retention, and recall to elaborate, hand-designed external scaffolds. We explore a scalable, end-to-end alternative with Mem-$\infty$, a family of memory embedding models (Mem-$\infty$-1B and Mem-$\infty$-4B) that perform these functions through an evolving episodic state. Mem-$\infty$ realizes impressionistic generative memory: a learned parameter updater continually accumulates incoming experience into an associative state that reshapes the memory generator's parameters through low-rank coupling. For each question, the evolving generator produces a hazy memory embedding just in time for evidence retrieval. We train Mem-$\infty$ with (i) contrastive evidence supervision and replay to learn accurate, persistent recall and (ii) embedding-space reinforcement learning to improve downstream utility. With naive RAG, Mem-$\infty$-4B achieves 95.0% accuracy on LoCoMo; with simple multi-turn agentic RAG, it reaches 77.0% on BEAM-1M, exceeding Hindsight, Zep and Mem0. Mem-$\infty$ can also empower existing memory harnesses: combining Mem-$\infty$-1B with EverOS raises its HaluMem-Medium correctness to 87.8%. These results establish test-time evolving memory embedding models as a compact foundation for accurate and efficient agentic memory. Learning memory dynamics within the model offers a scalable path to fast recall with less reliance on elaborate external workflows.

## Full Text


<!-- PDF content starts -->

Test-time Evolving Memory Embedding Models
LV-NUS Lab
 EverMind AI
Abstract
Long-term memory supports foundation-model agents across sessions and tasks. Existing memory
harnesses entrust memory formation, revision, retention, and recall to elaborate, hand-designed
external scaffolds. We explore a scalable, end-to-end alternative with Mem- ∞, a family of memory
embedding models (Mem- ∞-1B and Mem-∞-4B) that perform these functions through an evolving
episodic state. Mem- ∞realizesimpressionistic generative memory: a learned parameter updater
continually accumulates incoming experience into an associative state that reshapes the memory
generator’s parameters through low-rank coupling. For each question, the evolving generator
produces a hazy memory embedding just in time for evidence retrieval. We train Mem-∞ with(i)
contrastive evidence supervision and replay to learn accurate, persistent recall and(ii)embedding-
space reinforcement learning to improve downstream utility. With naive RAG, Mem- ∞-4B achieves
95.0% accuracy on LoCoMo; with simple multi-turn agentic RAG, it reaches 77.0% on BEAM-
1M, exceeding Hindsight, Zep and Mem0. Mem- ∞can also empower exsiting memory harnesses:
combining Mem-∞-1B with EverOS raises its HaluMem-Medium correctness to 87.8%. These
resultsestablishtest-timeevolvingmemoryembeddingmodelsasacompactfoundationforaccurate
and efficient agentic memory. Learning memory dynamics within the model offers a scalable path
to fast recall with less reliance on elaborate external workflows.
Website:bingreeky.github.io/mem-infinity
GitHub:bingreeky/mem-infinity
75.7
49.658.476.384.885.6
R@1060.2
36.442.861.771.0
71.5N@10 88.6
87.9
93.0
91.7
91.2
93.4R@10
70.2
77.6
81.4
78.871.8
76.7N@10
62.950.4
54.9
62.6
65.2
70.2R@10
53.041.244.449.252.659.1N@10
78.070.573.885.178.675.8R@10
55.947.451.5 66.955.854.0N@1045.441.244.751.742.958.4 R@1035.530.132.541.138.450.9
N@1096.893.993.094.995.690.9
R@1084.379.478.177.682.172.8
N@10LoCoMo
LongMem
Eval-S
REALTALK QASPER
PeerQACovidQA
Top-10 retrieval
(a) Recall@10 and nDCG@10
Nemotron-3-Embed-1B Qwen3-Embedding-8B
KaLM-Embedding-Gemma3-12B EvoEmbedding-4B
Mem-∞-1B Mem-∞-4B67.086.693.194.1
1-hop45.871.683.382.6
Multi76.3
49.877.6
82.2
Temp.76.8
56.363.5
68.8Open
72.6
74.3
86.2
87.9Overall
54.2
63.2
63.2
69.2Temp.
51.9
71.462.457.1Multi
66.7
84.674.4
82.1Update
80.0
98.690.092.9User
31.3
100.098.298.2Assist.
80.060.066.770.0Pref.70.277.672.674.6O
verall67.573.473.373.570.275.077.4
100K65.671.174.674.969.475.274.9
500K63.873.975.676.066.876.077.0
1MLoCoM
o
LongMemEval-SBEAM
Memory QA (%)
(b) Memory question answering
LightMem EvoEmbedding-4B AutoMem
Hindsight Mem-∞-1B Mem-∞-4B
Mem-∞-4B (GPT) Mem-∞-1B (Agentic) Mem-∞-4B (Agentic)
Figure 1: Strong memory embeddings, stronger with agentic retrieval.Left: top-10 retrieval (Table 2). Right:
LoCoMo, LongMemEval-S, and BEAM QA (Tables 3, 4 and 8), under their listed evaluation settings. Agentic RAG
further improves BEAM; GPT denotes GPT-4.1-Mini.
1
AI2026-12
arXiv:2612.05129v1  [cs.LG]  3 Dec 2026

Figure 2: Memory formation and recall in Mem- ∞.Incoming contexts form a hazy associative state that evolves
the memory generator; each question evokes a memory embedding that retrieves relevant evidence from the archive.
1 Introduction
Long-term memory is becoming essential as agents powered by increasingly capable foundation
models pursue goals across sessions, tasks, and changing environments (Hu et al., 2026c). An agent’s
usefulness depends on carrying forward user preferences, accumulated knowledge, prior decisions,
and lessons from experience. Memory harnesses provide this continuity by deciding what to preserve,
how to organize it, and when to bring it back into the agent’s context. Open-source systems such as
Mem0 and EverMemOS (Chhikara et al., 2025; Hu et al., 2026a), coding agents such as Codex and
Claude Code (OpenAI, n.d.a; Anthropic, n.d.), and personal agents such as OpenAI’s dots and Meta’s
Muse (OpenAI, n.d.b; Meta, 2026) reflect the same demand: accumulated experience must remain
useful as work continues. Memory has consequently become an operational foundation for personal
assistance, deep research, and long-horizon work.
Across this expanding design space, embedding models remain a foundational tool for fast semantic
retrieval (Zhang et al., 2025b; NVIDIA, 2026). Let 𝑥𝑡be the context arriving at step 𝑡,D𝑡the memory
records available after that step, and E𝜃0an embedding encoder with fixed parameters 𝜃0. A common
division of labor is
D𝑡−1𝑥𝑡;harness−−−−−−−−→D 𝑡|                   {z                   }
memory organization,𝒛𝑡,𝑞=E𝜃0(𝑞)
∥E𝜃0(𝑞)∥ 2|                {z                }
frozen query encoding,(1)
where𝑞isaquestionand 𝒛𝑡,𝑞itsnormalizedretrievalembedding. Arecord 𝑑hasnormalizedembedding
𝒆𝑑=E𝜃0(𝑑)/∥E𝜃0(𝑑)∥ 2; ranking records by 𝒛⊤
𝑡,𝑞𝒆𝑑produces the top- 𝑘evidence set R𝑡,𝑞. Around this
primitive, a harness can extract facts, consolidate summaries, maintain graphs, fuse retrieval rankings,
or orchestrate multiple search rounds (Chhikara et al., 2025; Hu et al., 2026a; Singh et al., 2026).
File-based agents additionally expose memory through direct filesystem operations (Xiao et al., 2026;
Anthropic, n.d.). These workflows increasingly adapt how information is stored and accessed, while
reusable embedding backbones commonly remain frozen. The evolving records D𝑡thus carry memory,
and the encoderE 𝜃0remains a fixed tool for accessing it.
Explicit memory designs have become increasingly sophisticated, spanning Hy Memory’s cognitive
hierarchy (Fei et al., 2026), Codex’s extraction and consolidation stages (OpenAI, n.d.a), LightMem’s
sensory filtering and sleep-time consolidation (Fang et al., 2026a), and EverMemOS’s episodic traces,
2

Mem-∞-1B + EverOSMem-∞-4B Mem-∞-1BMOSAIC
MemOS + SAGE (+1)MemOS + SAGEMemOS
ProMem v2
MemGuard (20%)MemGuard
MemReader-0.6BMem-T
MemGuard (2-hop)
MemReader-4B-GRPOMemReader-4B-SFT
Memobase + SAGE (+1)Zep
Mem0-GraphSupermemory
Verimem (Strict OFF)45506070809095Correctness (%)
(a) HaluMem-Medium
73.1
70.6
69.7
67.2
63.4
63.4
59.5
59.5
59.4
58.3
57.0
56.3
55.8
55.5
54.7
54.1
53.3
Mem-∞-4B (Agentic)TrueMemory
Mem-∞-4B (DS)
Mem-∞-1B (Agentic)Mem-∞-1B (DS)Hindsight (SQ)Tablet 2
Mem-∞-4B (GPT)Mem0 (top-200)AutoMemHoncho
Mem0 (top-50)LIGHTRAG2030405060708090Score (%)
(b) BEAM-1M
76.6
73.9
67.5
64.1
63.8
63.1
60.4
33.6
30.7
Mem-∞-4B (DS) Mem-∞-1B (DS)Zep
Mem-∞-1B (GPT) Mem-∞-4B (GPT)Mnemis
EverMemOSMemU
MemMachineMemoose
APEX-MEMMRAgentMemora Mnemo
HivemindOS65708090100Accuracy (%)
(c) LoCoMo
94.7
93.9
93.1
92.1
91.7
90.4
89.5
88.3
86.3
82.1
76.6
Mem-∞-4B Mem-∞-1B
MemMachineRAW-RAGEMemMemoraMem0MemOS
EverMemOSMemU102030405060Overall (%)
(d) MEME
44.7
43.2
38.4
36.4
33.2
31.2
27.2
18.8
Mem-∞-4B Mem-∞-1B RAW-RAGMemora
EverMemOSMemMachineMem0 EMemMemOSMemU203040506065Overall (%)
(e) MemoryAgentBench
53.4
47.9
42.5
42.0
42.0
39.6
37.5
28.3Figure 3: Memory question answering across benchmarks:overall scores from Tables 5 and 7 to 9, including the
20 HaluMem configurations with highest correctness, under the model settings listed in those tables. Gold stars
mark Mem-∞, using Naive RAG unless Agentic RAG or a harness is named. DS/GPT denote the DeepSeek/GPT
answer models listed in the tables; SQ denotes single-query retrieval.
thematic organization, and reconstructive retrieval (Hu et al., 2026a). Yet this sophistication still
rests on human choices about memory layers, representations, and write–read workflows. The Bitter
Lesson (Sutton, 2019) points toward a more promising direction: learning the organizing process itself
through general methods that improve with data and computation.What if the embedding model
itself became an evolving carrier of memory?Incoming experience could reshape how the model
organizes and recalls that experience, making memory formation and retrieval jointly learnable. This
view offers two advantages.(i) Learned organization:formation, revision, and selective retention are
optimized jointly for the evidence that future questions need.(ii) Just-in-time recall:each question
evokes its own continuous recall cue from a generator already shaped by the accumulated history.
We bring these two aims—learned memory organization and just-in-time recall—together in the
notion of amemory embedding model, which we formalize below.
Definition: A Test-time Evolving Memory Embedding Model
Amemory embedding modelis an embedding generator G𝑡whose mapping from questions to
recall cues evolves with the incoming context stream:
G𝑡−1𝑥𝑡−→G𝑡|         {z         }
memory formation,𝒛 𝑡,𝑞=G𝑡(𝑞)
∥G𝑡(𝑞)∥ 2|               {z               }
question-specific recall.(2)
Incoming contexts reshape the model’s memory; each question 𝑞evokes a normalized embedding
𝒛𝑡,𝑞shaped by that accumulated experience. The embedding retrieves evidence R𝑡,𝑞fromD𝑡,
bringing memory formation and recall into the same evolving model.
We introduce Mem- ∞, a family of memory embedding models (Mem- ∞-1B and Mem-∞-4B) that turns
a stream of experience into an evolving generator of recall cues (Figure 2). Technically, a learned
writer F𝜙accumulates incoming contexts into a compact associative state S𝑡, which modulates the
generator’s attention projections through learned low-rank parameter coupling. Each question then
3

evokes a cue from the current generator to retrieve evidence whose embeddings are precomputed by
a fixed encoder, making one accumulated impression useful for many distinct questions. We train
Mem-∞end to end with(i)contrastive evidence supervision and replay to learn accurate, persistent
recall and(ii)embedding-space reinforcement learning to improve downstream utility. This couples
memory formation to its subsequent use: experience changes the generator, and the generator changes
what the agent can recall.
Our experiments yield three central observations (Figure 1).(i) Strong memory with simple RAG.
With naive RAG, Mem- ∞-4B reaches 95.0% LoCoMo accuracy, surpassing Zep’s 94.7%; with simple
multi-turn agentic RAG, it reaches 77.0% on BEAM-1M, exceeding Hindsight’s 73.9% (Tables 7
and 8).(ii) Further gains within memory harnesses.Combining Mem- ∞-1B with EverOS raises its
HaluMem-Mediumcorrectnessfrom81.3%withnaiveRAGto87.8%(Table9).(iii)Effectivememory
evolution.Controlled state substitutions, writer interventions, and continued-write experiments
isolate the contributions of learned parameter coupling and history-specific state updates, showing
how test-time evolution improves recall and preserves access to earlier evidence (Sections 4.4 to 4.7).
Our contributions are threefold:
•Memory Embedding Models.We formulate memory as the learned, test-time evolution of an
embedding generator, bringing memory formation and question-specific recall into a common,
end-to-end trainable process.
•The Mem-∞family.We develop Mem- ∞-1B and Mem-∞-4B with associative memory states and
learned parameter coupling. Through hazy memory embeddings generated on demand, Mem- ∞
refines recall as experience accumulates to support agents'actions and decisions.
•Empirical validation.We demonstrate state-of-the-art performance in the retrieval and memory
benchmarks, substantial gains within established memory harnesses, and the effectiveness of
memory evolution through extensive ablations and mechanism analyses.
2 Related Work
AgentMemorySystem.Agent memory serves three complementary purposes: preserving knowledge,
improving behavior through experience, and maintaining the state of an ongoing task (Hu et al.,
2026c).(i) Factual memorysustains user- and environment-specific knowledge across interactions.
Its central problem is maintaining the relevance and consistency of evidence as facts and their
relations evolve (Chhikara et al., 2025; Xu et al., 2025; Kang et al., 2025a). This motivates structured
consolidation and selective compression (Fang et al., 2026a; Liu et al., 2026a; Liao et al., 2026),
alongside direct, provenance-preserving access to original interaction traces (Xiao et al., 2026).(ii)
Experiential memoryconverts past successes and failures into competence on subsequent tasks. Its
organizing axis is the abstraction of experience: concrete cases, transferable strategies and workflows,
andexecutableskillssupportreuseatdifferentlevels(Zhaoetal.,2024;Wangetal.,2024d;Fangetal.,
2026b; Zheng et al., 2025; Wang et al., 2026c). Across these levels, experience can guide decisions
through retrieval from explicit repositories or generative reconstruction during reasoning (Fang et al.,
2026b; Zhang et al., 2025a).(iii) Working memorymaintains the active workspace within a task or
session. Its design couples information selection with task progress, using consolidation and context
reorganization to preserve relevant observations, goals, and intermediate decisions under a bounded
context budget (Packer et al., 2024; Hu et al., 2025; Ye et al., 2025). These functions interact as
persistent knowledge and reusable experience inform the current workspace. We primarily evaluate
Mem-∞on factual memory scenarios.
Embedding Models and RAG.Research on retrieval advances along two complementary axes:
learning how relevance is represented and controlling how evidence is acquired.(i) Embedding
modelsmap queries and evidence into a shared vector space, with progress driven by multilingual
4

and multi-granularity supervision, foundation-model scaling, and task-specific distillation (Wang
et al., 2024a; Chen et al., 2025; Zhang et al., 2025b; Zhao et al., 2026a; Akram et al., 2026). For
long-context and memory retrieval, relevance additionally depends on the surrounding discourse
and the history available at query time. Contextual document encoding and recurrent memory-
conditioned representations make these dependencies part of the retrieval model (Conti et al., 2025;
Nie et al., 2026).(ii) Agentic RAGtreats evidence acquisition as a process that can be structured and
controlled (Singh et al., 2026). At indexing time, hierarchical abstraction and relational organization
expose evidence at different granularities and connect information across passages (Sarthi et al.,
2024; Edge et al., 2025; Gutiérrez et al., 2025). At query time, rewriting, reranking, and retrieval
planning determine the information sought, the candidates retained, and the subsequent search
actions (Ma et al., 2023; Zhang et al., 2025b; Liu et al., 2026a; Singh et al., 2026). These axes connect
context-sensitive relevance estimation with control over the retrieval workflow. Mem- ∞develops
the representation-level route by using an evolving memory state to condition query encoding while
retaining precomputed document embeddings.
Latent Memory.Latent memory can be understood through three coupled design choices: its rep-
resentational carrier, the operations applied to it, and the purpose it serves (Hu et al., 2026c).
(i) Representation determines how experience enters later computation. Latent tokens, persistent
hidden-state pools, and structured slots provide different ways to organize continuous memory (Wang
et al., 2024c, 2025; Kang et al., 2025b; Zheng et al., 2026). (ii) Operations span reuse and reorgani-
zation of existing states, transformation through compression or selective writes, and task-conditioned
reconstruction (Yan et al., 2026; Yang et al., 2025a; Qian et al., 2025; Zhang et al., 2025a; Nie et al.,
2026). A further design choice is what evolves: stored representations or the mechanism that produces
them. Neural-memory and test-time-learning approaches make adaptive memory weights and update
rules part of the computation (Sun et al., 2025; Behrouz et al., 2024, 2025a,c). (iii) Uses span
factual knowledge retention, experiential guidance, and working context for ongoing reasoning (Wang
et al., 2024c, 2025; Zhang et al., 2025a; Kang et al., 2025b). These functions depend on how a
representation is formed and invoked, allowing a shared latent medium to support multiple memory
purposes (Hu et al., 2026c; Zhang et al., 2025a). Mem- ∞uses generator parameter as its memory
carrier and latent tokens as memory vehicle, evolves their generator rather than the tokens themselves,
and supports both experiential and factual memory.
We especially thank EvoEmbedding (Nie et al., 2026), RAW-RAG (Bao et al., 2026), and Omn-
iMemEval (MemTensor, n.d.) for the codebases, methods, and evaluation resources that substantially
supportedthiswork. EvoEmbeddingmaintainssessionstateinanexternallatent-tokenqueue,whereas
Mem-∞learns to accumulate experience in the memory generator itself by evolving its effective pa-
rameters. Some quite recent works like RAW-RAG and Memory Tax show that embedding-based
retrieval over raw histories provides a strong memory baseline, while complex agentic management
can obscure evidence and offer inconsistent gains (Bao et al., 2026; He et al., 2026). In this context,
the proposal of Mem- ∞is especially promising: an embedding generator itself, rather than heavily
engineered harnesses, carries experience and evolves at test time to improve recall.
Test-Time Parameter Adaptation.Streaming parameter updates make memory an evolving compo-
nent of model computation, allowing incoming experience to shape subsequent predictions (Krause
et al., 2017; Wang et al., 2024b). Research in this direction develops along three connected axes.(i)
Learning update dynamics.Online learning formulates memory formation through an internal ob-
jective that determines what is written and a retention mechanism that governs what persists (Schlag
et al., 2021; Sun et al., 2025; Behrouz et al., 2025b). Associative-memory updates combine residual
correction with selective retention, while neural memory extends the writable function from linear
mapstodeepernetworks(Yangetal.,2025b,a;Hatamizadehetal.,2026;Behrouzetal.,2024,2025a).
Meta-learning further aligns the update process with its subsequent use in sequence prediction (Tan-
don et al., 2025; Feng et al., 2026).(ii)Generatingcontextualparameters.Hypernetworks amortize
5

Figure 4: Overview of Mem- ∞. Left:A shared associative state S𝑡modulates selected query and value projections
through learned matrices A(𝑗)andB(𝑗), while base weights W(𝑗)
0remain fixed.Center:Contexts drive forward
updates of the memory generator; each question evokes a recall cue 𝒛𝑡,𝑞that retrieves top- 𝑘evidence from archive
D𝑡.Right:Offline learning combines evidence supervision on new and replayed questions with reinforcement
learning from answer correctness, shaping the updater and parameter coupling for future recall.
adaptation by learning to map available context directly into effective model parameters (Ha et al.,
2016; Phang et al., 2022). Conditioning signals span task descriptions, demonstrations, documents,
and interaction histories, supporting both rapid specialization and the reuse of newly encountered
knowledge across later queries (Charakorn et al., 2025; Chen et al., 2024; Liu et al., 2026c; Charakorn
et al., 2026). Compositional parameterizations further allow multiple pieces of context to be organized
and combined within adapter space (Jukić et al., 2026).(iii) Preserving memory through continued
adaptation.Direct parameter updates place substantial demands on the updater: new information
must be incorporated while managing interference with stored knowledge and preserving pretrained
capabilities (Behrouz et al., 2025c; Lu et al., 2026). Selective writes, gated retention, and low-rank
corrections regulate how evolving memory influences model computation (Yang et al., 2025a; Lei
et al., 2026; Zhang et al., 2026; Li et al., 2026). Compact memory states capture an evolving impres-
sion of the stream within a controlled update space, offering a promising route to robust memory
adaptation (Lei et al., 2026; Zhang et al., 2026).
3 Method
Mem-∞connectsmemoryformation,query-specificrecall,andofflinelearninginasingleframework,as
illustratedinFigure4.(i)Memoryformationturnsincomingcontextsintoapersistentassociativestate
that modulates the generator’s attention projections.(ii) Memory recalluses the evolved generator
to express a question as a recall cue and retrieve relevant evidence from an archive of precomputed
evidence embeddings.(iii) Offline learningtrains the updater and parameter coupling through
evidence supervision with replay and reinforcement learning from answer correctness. Together, these
components let one evolving impression support many questions as experience accumulates.
3.1 Overview: Impressionistic Generative Memory
Mem-∞treats memory as a persistent latent impression that gives rise to different recollections under
different cues. Experience shapes a memory generator, and a question evokes a continuous recall
cue that locates relevant evidence. Let H𝑡=(𝑥 1,...,𝑥𝑡)denote a history of contexts, where 𝑥𝑡is
an incoming interaction or record at step 𝑡. An updater U𝜙, parameterized by 𝜙, evolves an initial
6

generator G0through G𝑡=U𝜙(G𝑡−1,𝑥𝑡). Given a question 𝑞, the resulting generator expresses its
accumulated impression through retrieval:
R𝑡,𝑞=Top𝑘
𝑑∈D𝑡G𝑡(𝑞)⊤E𝜃0(𝑑)
∥G𝑡(𝑞)∥ 2∥E𝜃0(𝑑)∥ 2=Top𝑘
𝑑∈D𝑡𝒛⊤
𝑡,𝑞𝒆𝑑,(3)
where E𝜃0is a fixed evidence encoder with parameters 𝜃0,D𝑡is the archive of evidence records
available at step 𝑡, and Top𝑘returns the 𝑘records with the highest similarity. The normalized
vectors 𝒛𝑡,𝑞=G𝑡(𝑞)/∥G𝑡(𝑞)∥ 2and 𝒆𝑑=E𝜃0(𝑑)/∥E𝜃0(𝑑)∥ 2are the recall cue and evidence embedding,
respectively; 𝑝denotes their common embedding dimension and ∥·∥ 2the Euclidean norm. The
retrieved setR 𝑡,𝑞supplies evidence for answer generation.
A single evolved generator can respond to many questions, each exposing a different aspect of the
same accumulated experience. The updater should therefore learn to form impressions through
their usefulness across these subsequent encounters. We express this goal as an expected utility over
complete histories:
𝜔★=arg max
𝜔=(𝜙,𝜓)𝔼H∼𝑝 hist1
|Q(H)|∑︁
(𝑡,𝑞)∈Q(H)𝑢 
𝑞,R𝑡,𝑞;H𝑡,(4)
where𝜓collects the generator’s trainable parameters, 𝜔comprises the parameters learned offline,
and𝜔★denotes the target optimum. The expectation averages histories Hdrawn from the distribution
𝑝hist;Q(H)is the set of question events (𝑡,𝑞)associated with a history, and 𝑢measures the task utility
of the retrieved evidence for 𝑞given the preceding contexts H𝑡. Learning this objective ties each
context update to the later uses of the impression it helps form. Its realization calls for a persistent
memory that evolves with experience and directly shapes the generator’s response to a new cue.
3.2 Instantiating Memory Dynamics
To give the generator this persistent impression, we instantiate U𝜙with a learned writer F𝜙and
a history-specific state S𝑡∈ℝ𝑟×𝑟, where𝑟is the state dimension. Each context is independently
represented by 𝒉𝑡=E𝜃0(𝑥𝑡)∈ℝ𝑝, and the writer produces (𝒌𝑡,𝒗𝑡,𝛼𝑡,𝛽𝑡)=F𝜙(𝒉𝑡). These learned
signals instantiate the state transition through a gated delta update (Yang et al., 2025a):
S𝑡=𝛼𝑡S𝑡−1+𝛽𝑡 
𝒗𝑡−𝛼𝑡S𝑡−1𝒌𝑡
𝒌⊤
𝑡,S 0=0,(5)
where 𝒌𝑡,𝒗𝑡∈ℝ𝑟are the write key and value, with ∥𝒌𝑡∥2=1, and the scalar gates 𝛼𝑡and𝛽𝑡control
retention and writing, respectively. The residual 𝒗𝑡−𝛼𝑡S𝑡−1𝒌𝑡specifies the content change at the
learned address 𝒌𝑡. Training shapes these addresses, contents, and gates through their contribution to
future recall. Each history begins with its own zero state and retains that state across its constituent
sessions, allowing successive contexts to shape a common impression.
For this impression to guide recall, it must enter the computation that interprets the current question.
We couple the state to the generator’s effective parameters through learned matrices 𝜓={A(𝑗),B(𝑗)}𝑗:
W(𝑗)
𝑡=W(𝑗)
0+A(𝑗)S𝑡B(𝑗),G 𝑡(𝑞)=G 𝜃0,𝜓(𝑞;S𝑡),(6)
where𝑗indexes the adapted projections, W(𝑗)
0∈ℝ𝑚𝑗×𝑛𝑗is a frozen projection with output and input
dimensions 𝑚𝑗and𝑛𝑗, andA(𝑗)∈ℝ𝑚𝑗×𝑟andB(𝑗)∈ℝ𝑟×𝑛𝑗map the shared state into a parameter
adjustment. We apply this coupling to selected attention query and value projections, giving the
generator episodic fast parameters through which a question evokes its recall cue.
More concretely, we instantiate F𝜙as a LayerNorm–Linear–SiLU–Linear network with hidden width
256, producing a normalized key, a bounded value, and two scalar gates for S𝑡∈ℝ32×32(𝑟=32).
7

We apply Eq. (6) to the attention query and value projections in the last four transformer blocks
of Mem-∞-1B and blocks 20, 24, 28, and 32 of Mem- ∞-4B, with approximately 1.59M and 2.51M
trainable parameters, respectively, while freezing the backbones.
Evidence embeddings are precomputed using E𝜃0as records enter the archive. The resulting stream
of contexts continuously reshapes the generator and its subsequent recollections:
G0|{z}
S0=0𝑥1;U𝜙−−−−−→G 1|{z}
S1𝑥2;U𝜙−−−−−→···𝑥𝑡;U𝜙−−−−−→G 𝑡|{z}
S𝑡𝑞− →𝒛𝑡,𝑞D𝑡−−→R𝑡,𝑞,(7)
where the context transitions are forward evaluations of the learned updater, and the final two
transitions evoke a recall cue and retrieve its supporting evidence. Learning optimizes the usefulness
of this entire evolving trajectory under Eq. (4), while the foundation parameters 𝜃0and existing
evidence embeddings remain fixed. With the update and recall paths in place, one question remains:
how should𝜙and𝜓be learned to make these evolving impressions useful throughout a history?
3.3 Learning to Form and Evoke Memory
We have established how incoming contexts reshape the generator and how a question evokes evidence
from its evolving impression. The remaining task is to learn 𝜔=(𝜙,𝜓) so that these dynamics
support both precise recall and effective use of recalled information. We introduce two complementary
optimization signals:(i) evidence supervision, which teaches recall cues to reach relevant records as
the memory evolves, and(ii) downstream utility, which teaches those cues to support successful
task outcomes. Together, they connect the history-level objective in Eq. (4) to the quality of retrieved
evidence and its subsequent use. We begin with evidence supervision. For a question 𝑞after step 𝑡,
letP𝑡,𝑞⊆D𝑡denote its annotated positive evidence and N𝑡,𝑞=D𝑡\P𝑡,𝑞its negative evidence. With
temperature𝜏 >0and score𝑠 𝑡,𝑞(𝑑)=𝒛⊤
𝑡,𝑞𝒆𝑑/𝜏, the evidence loss is
ℓ𝑡,𝑞(𝜔)=−log(|N𝑡,𝑞|+1)
|P𝑡,𝑞|∑︁
𝑑+∈P𝑡,𝑞logexp 
𝑠𝑡,𝑞(𝑑+)
exp 
𝑠𝑡,𝑞(𝑑+)+Í
𝑑−∈N𝑡,𝑞exp 
𝑠𝑡,𝑞(𝑑−),(8)
where𝑑+and𝑑−index positive and negative records, respectively. Each positive is scored against
the negative evidence. We train with ℓsup(𝜔)=ℓ new(𝜔)+ℓ replay(𝜔), whereℓnewandℓreplayaverageℓ𝑡,𝑞
over original question events and replay events, respectively, averaging questions within each event
first. Questions without positive evidence are excluded from the supervised loss and its averaging.
Replayed questions use their latest available evidence annotations, teaching the evolving state to
maintain access to previously useful information. Gradients propagate through the full sequence of
writes, connecting future retrieval quality to the earlier decisions that formed the impression.
Building on this supervised generator, we optimizedownstream utilitythrough reinforcement
learning (RL), which directly maximizes expected answer correctness. This outcome-level feedback
teaches the generator to evoke evidence that enables successful use of memory, with policy gradients
supplying a learning signal across non-differentiable retrieval and answer evaluation. Group-based RL
with verifiable rewards (RLVR) in autoregressive language models draws multiple responses from a
token distribution and compares their rewards (Yu et al., 2025). Our embedding generator produces a
deterministic 𝒛𝑡,𝑞for a given question and memory state; repeated encoding yields the same retrieval
direction, so applying this paradigm requires a sampling policy over recall cues. Following embedding-
space RL (Liu et al., 2026b), we instantiate that policy as a von Mises–Fisher (vMF) distribution on
the unit sphere:
𝜋𝜔(𝒂|𝑞,S 𝑡)=𝑐𝑝(𝜅)exp 
𝜅𝒛⊤
𝑡,𝑞𝒂
, 𝑐𝑝(𝜅)=𝜅𝑝/2−1
(2𝜋)𝑝/2I𝑝/2−1(𝜅),(9)
8

where 𝒂∈ℝ𝑝is a retrieval action with ∥𝒂∥ 2=1,𝜋𝜔is the retrieval policy, 𝑐𝑝its normalizing factor,
andI𝜈the modified Bessel function of the first kind of order 𝜈. The fixed concentration 𝜅 >0controls
exploration around the mean direction 𝒛𝑡,𝑞: larger values concentrate actions more closely around the
current recall cue. We independently sample 𝑛 >1directions 𝒂𝑖∼𝜋𝜔(·|𝑞,S𝑡), each replacing 𝒛𝑡,𝑞
in Eq. (3) to produce evidence R(𝑖)
𝑡,𝑞and an answer with judged correctness 𝜌𝑖=𝜌(𝒂𝑖)∈{0,1}. This
reward gives the expected downstream utility its policy gradient:
∇𝜔𝔼𝒂∼𝜋𝜔[𝜌(𝒂)]=𝔼 𝒂∼𝜋𝜔[𝜌(𝒂)∇𝜔log𝜋𝜔(𝒂|𝑞,S 𝑡)]=𝜅𝔼 𝒂∼𝜋𝜔
𝜌(𝒂)J⊤
𝑡,𝑞𝒂
,(10)
where𝜌(𝒂)evaluates the answer supported by action 𝒂, all expectations use the policy in Eq. (9), and
J𝑡,𝑞=𝜕𝒛𝑡,𝑞/𝜕𝜔is the recall cue’s Jacobian, including its dependence on preceding writes. The gradient
reinforces directions whose retrieved evidence supports correct answers, assigning downstream utility
to both the updater and the generator through the memory trajectory. We estimate it with a leave-
one-out advantage (Ahmadian et al., 2024), yielding the refinement objective:
ℓdown(𝜔)=−𝜅
𝑛𝑛∑︁
𝑖=1 
𝜌𝑖−1
𝑛−1∑︁
𝑗≠𝑖𝜌𝑗!
|                   {z                   }
𝜂𝑖𝒛⊤
𝑡,𝑞𝒂𝑖+ℓsup(𝜔),(11)
where𝜂𝑖is the advantage of direction 𝑖relative to the other sampled directions, and ℓdowncombines
the downstream policy loss with evidence supervision. Sampled actions and advantages are held fixed
during differentiation. Dynamic sampling retains groups with varying rewards (Yu et al., 2025). The
two signals thus teach the updater to form impressions whose recall cues both locate useful evidence
and support its effective use. At deployment, the learned parameters 𝜔are fixed: incoming contexts
update the episodic state through forward evaluation of U𝜙, and questions evoke the deterministic
cue 𝒛𝑡,𝑞. Offline learning thus equips the updater to turn the continuing stream in Eq. (7) into useful
changes in recall.
4 Experiments
We evaluate Mem- ∞through controlled comparisons and high-performance answer configurations
(Sections 4.2 and 4.3). We then test the components introduced in Section 3: how the writer F𝜙forms
the memory state S𝑡, how that state evolves the memory generator G𝑡, and how questions evoke
useful recall cues𝒛 𝑡,𝑞(Sections 4.4 to 4.7).
4.1 Experimental Setup
Benchmarks.We evaluate on two benchmark families: ■Long-context retrieval and reasoning,
comprising QASPER (Dasigi et al., 2021), PeerQA (Baumgärtner et al., 2025), CovidQA (Möller et al.,
2020), TopiOCQA (Adlakha et al., 2022), MTRAG (Katsis et al., 2025), BEAM (Tavakoli et al., 2026),
and MemoryAgentBench (Hu et al., 2026b); and ■Personal memory benchmarks, comprising
LoCoMo (Maharana et al., 2024), LongMemEval-S/M (Wu et al., 2025), REALTALK (Lee et al., 2025),
HaluMem (Chen et al., 2026), MEME (Jung et al., 2026), SubtleMemory (Wang et al., 2026e), and
DynamicMem (Xie et al., 2026).
Metrics.We report Recall@10 (R@10) and normalized discounted cumulative gain at rank 10
(N@10), expressed as percentages, with a macro-average across the six main retrieval benchmarks.
Question-answering results report category-wise and overall accuracy. Paired diagnostic differences are
expressed in percentage points (pp). Efficiency measurements separate context and query encoding
time, peak GPU memory, and the retrieval budget associated with the best answer accuracy.
9

Baselines.We compare against ■retrieval embedding models and pipelines: All-MiniLM-L6-
v2(SentenceTransformers,n.d.), Jina-v5-text-small(Akrametal.,2026), Multilingual-e5-large(Wang
et al., 2024a), BGE-M3 (Chen et al., 2025), KaLM-Embedding-Gemma3 (Zhao et al., 2026a), Qwen3-
Embedding (Zhang et al., 2025b), Nemotron-3-Embed-1B (NVIDIA, 2026), WeMM-Embedding-
4B (Zhou et al., 2026), EvoEmbedding (Nie et al., 2026), and Raw-RAG (Bao et al., 2026); and
■memory harnesses, including Mem0 (Chhikara et al., 2025), A-MEM (Xu et al., 2025), Memo-
ryOS (Kang et al., 2025a), LightMem (Fang et al., 2026a), EverOS/EverMemOS (Hu et al., 2026a),
MemOS (Li et al., 2025), Hindsight (Vectorize, n.d.), Zep/Graphiti (Rasmussen et al., 2025), Super-
memory (Supermemory, n.d.), Memobase (Memobase, n.d.), MemU (NevaMind-AI, n.d.), MemMa-
chine (Wang et al., 2026d), Memora (Xia et al., 2026), SimpleMem (Liu et al., 2026a), EMem (Zhou
and Han, 2025), RecMem (Dai et al., 2026), Nemori (Nan et al., 2025), and MOSAIC (Zhao et al.,
2026c), alongside Full Context.
Evaluation configurations.We evaluate Mem- ∞in three configurations.(i) Naive RAG:we retrieve
the top-𝑘evidence once and supply it to the answer model, with 𝑘specified for each setting.(ii)
Agentic RAG:the answer model calls a querytool backed by Mem- ∞for up to five retrieval rounds,
then must submit its answer through final_answer .(iii) Memory-harness integration:following
EvoEmbedding (Nie et al., 2026), we use Mem- ∞to rerank candidates retrieved by the existing
harness before answer generation.
Table 1: Training-data statistics.History lengths count writes in nonempty histories; positive-evidence statistics
cover questions with nonempty evidence.
Collection / positive evidence Value History length (writes) Value
Episodes 115,298 Median 10
Annotated question instances 358,486 90th percentile 110
History writes≈5.04M 99th percentile 531
Questions with one positive 59.4% Maximum 13,972
95th-percentile positive count 4
Training configuration.We use Nemotron-3-Embed-1B (NVIDIA, 2026) and WeMM-Embedding-
4B (Zhou et al., 2026) as the backbones of Mem- ∞-1B and Mem-∞-4B, respectively. Training combines
sequential memory supervision and static retrieval examples, with collection statistics summarized in
Table 1. Our training data come from MedMemoryBench (Wang et al., 2026f), MemArena (Zhang
and Ma, 2026), Dyna-bAbI (Tamari et al., 2022), StreamingQA (Liška et al., 2022), HotpotQA (Yang
et al., 2018), and RULER (Hsieh et al., 2024), along with additional data that we synthesize. Positives
retain the original evidence granularity. Negatives are non-gold candidates from the visible history;
external-corpus examples use a fixed sampled bank of up to 4,096 candidates per corpus, augmented
with episode positives. Each positive is contrasted only with non-gold candidates. At eligible writes
without a new question, we replay previously observed questions with probability 0.2, respecting
evidence-validity intervals or retaining the latest observed label until superseded.
We calibrate the fixed vMF concentration to a target mean alignment of 0.8, giving 𝜅=4549.38for
Mem-∞-1B and𝜅=5687.1545for Mem-∞-4B, and sample 𝑛=8retrieval directions per question.
Binary answer-correctness rewards come from a frozen reader–judge pipeline. We optimize Eq. (11)
on-policy with leave-one-out advantages and DAPO-style dynamic filtering (Yu et al., 2025), retaining
128 groups with varying rewards per update. RL refinement uses AdamW with a learning rate of
5×10−6, weight decay of 0.01, gradient clipping at 1.0, an RL coefficient of 1.0, and 128 supervised
events per update with 20% replay.
4.2 Controlled Comparison
We fix answer and judge models within each comparison to isolate the contribution of memory:
LoCoMo and LongMemEval-S use Qwen3-30B-A3B and GPT-4o-mini, while the other settings are
10

Table 2: Effectiveness of memory recall.R@10 and N@10 (%) evaluate the top-10 evidence segments against
relevance annotations under LMEB (Zhao et al., 2026b). Overall is the macro-average across the six benchmarks.
Reference baseline scores come from EvoEmbedding (Nie et al., 2026), with Nemotron-3-Embed-1B (NVIDIA, 2026)
and WeMM-Embedding-4B (Zhou et al., 2026) additionally included.
Model Size Metric LoCoMo LongMemEval-S REALTALK QASPER PeerQA CovidQA Overall
Jina-v5-text-small 0.6B R@10 53.1 85.8 45.9 73.1 40.9 90.3 64.9
Multilingual-e5-large 0.6B R@10 65.6 80.5 54.5 72.6 40.6 89.5 67.2
BGE-M3 0.57B R@10 55.7 77.8 52.4 66.4 37.3 87.2 62.8
KaLM-Embedding-Gemma3 12B R@10 58.4 93.0 54.9 73.8 44.7 93.0 69.6
Qwen3-Embedding-0.6B 0.6B R@10 46.8 84.7 46.4 69.7 37.1 91.6 62.7
Qwen3-Embedding-4B 4B R@10 41.3 58.7 42.7 72.9 36.0 93.2 57.5
Qwen3-Embedding-8B 8B R@10 49.6 87.9 50.4 70.5 41.2 93.9 65.6
Nemotron-3-Embed-1B 1B R@10 75.7 88.6 62.9 78.0 45.496.8 74.6
WeMM-Embedding-4B 4B R@10 79.6 93.4 61.6 75.560.491.8 77.1
EvoEmbedding-0.8B 0.8B R@10 63.0 83.0 58.0 83.1 48.1 94.4 71.6
EvoEmbedding-2B 2B R@10 74.1 90.6 60.787.051.8 95.0 76.5
EvoEmbedding-4B 4B R@10 76.3 91.7 62.6 85.1 51.7 94.9 77.1
Mem-∞-1B 1BR@10 84.8 91.2 65.2 78.6 42.9 95.6 76.4
Mem-∞-4B 4BR@10 85.6 93.4 70.2 75.8 58.4 90.9 79.1
Jina-v5-text-small 0.6B N@10 39.4 74.6 36.9 50.7 30.3 73.0 50.8
Multilingual-e5-large 0.6B N@10 50.1 69.9 44.9 51.3 32.4 69.3 53.0
BGE-M3 0.57B N@10 41.8 65.6 42.0 44.2 28.2 65.1 47.8
KaLM-Embedding-Gemma3 12B N@10 42.881.444.4 51.5 32.5 78.1 55.1
Qwen3-Embedding-0.6B 0.6B N@10 34.2 72.8 37.2 47.3 27.3 74.2 48.8
Qwen3-Embedding-4B 4B N@10 29.9 47.1 34.5 50.2 27.2 76.7 44.3
Qwen3-Embedding-8B 8B N@10 36.4 77.6 41.2 47.4 30.1 79.4 52.0
Nemotron-3-Embed-1B 1B N@10 60.2 70.2 53.0 55.9 35.584.3 59.9
WeMM-Embedding-4B 4B N@10 65.0 76.3 51.3 54.0 45.0 73.5 60.8
EvoEmbedding-0.8B 0.8B N@10 48.8 66.7 45.3 61.7 38.0 75.6 56.0
EvoEmbedding-2B 2B N@10 58.3 76.1 47.8 66.0 38.6 79.1 61.0
EvoEmbedding-4B 4B N@10 61.7 78.8 49.266.941.1 77.6 62.6
Mem-∞-1B 1BN@10 71.0 71.8 52.6 55.8 38.4 82.1 62.0
Mem-∞-4B 4BN@10 71.5 76.7 59.1 54.0 50.9 72.8 64.2
specified alongside their results. We compare retrieval and question answering, examine integration
into existing harnesses, and measure the cost of memory evolution.
Retrievalquality.Mem- ∞uses the memory generator G𝑡to evoke a recall cue 𝒛𝑡,𝑞and ranks evidence
by𝒛⊤
𝑡,𝑞𝒆𝑑in Eq. (3). Does this recall process improve access to relevant evidence? We evaluate it
across six benchmarks with the top-10 retrieval cutoff (Table 2). The original Nemotron-3-Embed-1B
provides a reference before adding the learned memory components; established embedding models
test retrieval through independently encoded queries; EvoEmbedding provides a reference with
evolving representations. We instantiate Mem- ∞-1B and Mem-∞-4B to examine their effectiveness at
both model scales, using the same benchmark relevance annotations. Mem- ∞-1B reaches 76.4 R@10
and 62.0 N@10, exceeding the original Nemotron by 1.8 and 2.1 points. Its LoCoMo N@10 reaches
71.0, while Mem-∞-4B leads R@10 and N@10 on REALTALK among the compared retrievers. These
results demonstrate that G𝑡evokes effective recall cues for retrieving conversational and document
evidence.
Question-answeringaccuracy.InMem- ∞,therecalledevidence R𝑡,𝑞suppliestheinformationusedto
answer𝑞. Doesbetterrecallalsomakethatanswermoreaccurate? Weevaluatethisdownstreamutility
on LoCoMo and LongMemEval-S (Tables 3 and 4).Full Contextsupplies the complete conversation
history, testing direct use of all available information.Naive RAGsupplies the top-8 segments from an
embedding retriever, testing selective evidence access; we compare the listed embedding baselines
with Mem-∞-1B and Mem-∞-4B. Theagentic memory systemsconstruct and retrieve their own memory
entries, testing alternative ways to organize information before answering. Under the controlled
LoCoMo protocol, all methods use Qwen3-30B-A3B to answer and GPT-4o-mini to judge, so changing
11

Table 3: Utility of recalled evidence for LoCoMo question answering.Accuracy (%) is reported for each question
type and overall. All methods use Qwen3-30B-A3B to answer and GPT-4o-mini to judge, following LightMem (Fang
et al., 2026a). Naive RAG supplies the top-8 retrieved segments; Full Context supplies the complete conversation
history.
Method Single-hop Multi-hop Temporal Open-domain Overall
Full Context 87.4 69.9 51.7 57.3 74.9
Agentic Memory Systems
Mem0 67.7 54.3 57.0 46.9 61.7
A-MEM 67.9 57.5 27.7 43.8 56.1
MemoryOS 72.3 62.8 33.0 51.0 61.0
LightMem 67.0 45.8 76.3 76.8 72.6
NaiveRAG with various embedding models
all-MiniLM-L6-v2 29.8 20.9 40.6 49.0 39.1
Qwen3-Embedding-8B 82.2 60.6 41.1 53.1 67.9
KaLM-Embedding-Gemma3-12B 87.2 62.8 47.7 52.1 72.3
EvoEmbedding-4B 86.6 71.6 49.8 56.3 74.3
Mem-∞-1B (Ours) 93.1 83.3 77.6 63.5 86.2
Mem-∞-4B (Ours) 94.1 82.6 82.2 68.8 87.9
Table 4: Utility of recalled evidence across LongMemEval-S capabilities.Accuracy (%) covers temporal rea-
soning (Temp), multi-session reasoning (Multi), knowledge updates (Knowledge), single-session user facts (User),
single-session assistant facts (Assistant), and single-session preferences (Preference). EvoEmbedding’s reference
baselines (Nie et al., 2026) use Qwen3-30B-A3B to answer and GPT-4o-mini to judge, following LightMem (Fang
et al., 2026a). Naive RAG supplies the top-8 segments; Full Context supplies the complete history.
Model Temp Multi Knowledge User Assistant Preference Overall
Full Context 33.1 35.6 76.9 82.9 87.5 50.0 54.8
Agentic Memory Systems
Mem0 41.9 28.1 28.6 55.3 26.181.8 39.5
MemoryOS 28.6 36.8 61.5 72.9 92.9 33.3 49.6
A-MEM 51.9 51.1 76.9 90.0 96.4 40.0 65.2
LightMem 54.2 51.9 66.7 80.0 31.3 80.0 70.2
NaiveRAG with various embedding models
All-MiniLM-L6-v2 40.6 34.6 70.5 77.1 96.4 60.0 56.2
Qwen3-Embedding-8B 57.9 62.4 76.9 90.0 98.2 63.3 71.4
KaLM-Embedding-Gemma3-12B 60.9 58.6 80.8 92.9 98.2 73.3 72.8
EvoEmbedding-4B 63.271.4 84.6 98.6 100.060.0 77.6
Mem-∞-1B 63.262.4 74.4 90.0 98.2 66.7 72.6
Mem-∞-4B 69.257.1 82.1 92.9 98.2 70.0 74.6
memory retrieval tests the usefulness of the supplied evidence. Mem- ∞-1B and Mem-∞-4B reach
86.2% and 87.9% overall accuracy, improving over EvoEmbedding-4B by 11.9 and 13.6 points. Multi-
hop accuracy reaches 83.3% and 82.6%, and temporal accuracy reaches 77.6% and 82.2%. On
LongMemEval-S, overall accuracy reaches 72.6% and 74.6%; temporal accuracy reaches 63.2% and
69.2%, and Mem-∞-1B reaches 66.7% on preferences. The evidence evoked by G𝑡therefore supports
effective reasoning and use of persistent user information.
Tracking evolving memory.Mem- ∞continually revises S𝑡as experience accumulates. Does this
evolving state support changing memory requirements and broader agent capabilities? We evaluate
MEME and MemoryAgentBench with DeepSeek-V4-Flash as the shared answer model and GPT-
4o-2024-11-20 for LLM judging (Table 5). MEME tests recall as records are updated or deleted;
MemoryAgentBench additionally probes test-time learning, long-range understanding, and conflict
resolution. Mem-∞-4B reaches 51.02% on MEME, exceeding MemMachine’s 44.71%, the strongest
compared memory-system baseline, and achieves 76.00% on deletion. On MemoryAgentBench, Mem-
∞-1B and Mem-∞-4B score 58.43% and 59.34%, above RAW-RAG’s 53.41%. These results show that
the evolving memory generator supports both changing information and diverse memory-dependent
tasks.
12

Table 5: MEME and MemoryAgentBench with DeepSeek-V4-Flash.Baseline scores (%) and evaluation settings
are reproduced from Bao et al. (2026, Table 4). MEME uses 100 episodes with 32K distractor tokens and 1,188
phase-specific questions; Overall is the macro-average over exact recall (ER), aggregation (Agg), tracking (Tr),
deletion (Del), cascade (Cas), and absence (Abs), with official before/after scoring. MemoryAgentBench uses 2,071
questions from 14 sources; Overall averages the four capability macros: accurate retrieval (AR), test-time learning
(TTL), long-range understanding (LRU), and conflict resolution (CR). Both use DeepSeek-V4-Flash for answering
and GPT-4o-2024-11-20 for LLM judging, with native task metrics on MemoryAgentBench.
MethodMEME(Jung et al., 2026)MemoryAgentBench(Hu et al., 2026b)
ER Agg Tr Del Cas Abs Overall AR TTL LRU CR Overall
Full Context 97.00 59.00 88.0063.0048.17 23.85 63.17– – – – –
MemU (NevaMind-AI, n.d.) 50.00 9.00 23.00 17.00 3.05 10.77 18.80 62.12 7.13 22.82 21.00 28.27
EverMemOS (Hu et al., 2026a) 44.00 4.00 71.00 22.00 5.49 16.92 27.24 52.85 51.02 32.29 34.00 42.54
MemOS (Li et al., 2025) 77.00 29.00 33.00 24.00 6.71 17.69 31.23 56.68 49.27 32.44 11.50 37.47
Mem0 (Chhikara et al., 2025) 85.00 13.00 57.00 22.00 4.27 17.69 33.16 62.92 48.70 21.19 35.00 41.95
EMem (Zhou and Han, 2025) 48.00 36.00 87.0038.00 6.10 15.38 38.41 63.62 49.72 16.53 28.50 39.59
MemMachine (Wang et al., 2026d)100.0011.00 85.00 48.00 7.32 16.92 44.71 70.08 27.0244.0927.00 42.05
Memora (Xia et al., 2026) 92.00 2.00 57.00 38.00 9.15 20.00 36.36 75.05 50.72 31.76 34.00 47.88
RAW-RAG (Bao et al., 2026)100.0021.00 87.00 29.00 3.66 18.46 43.19 75.78 50.39 33.48 54.00 53.41
Mem-∞-1B 87.0012.0071.0070.0014.6323.08 46.29 85.6253.5940.0354.50 58.43
Mem-∞-4B 91.0021.0076.0076.0018.2923.85 51.0288.1355.8841.3452.00 59.34
Method Single-hop Multi-hop Temporal Open-domain Overall
Mem089.5 76.6 45.8 69.8 76.8
Mem0 + Mem-∞-1B91.0 +1.4 79.1 +2.5 47.7 +1.9 67.7 -2.1 78.3 +1.5
LightMem74.8 63.1 52.0 49.0 66.3
LightMem + Mem-∞-1B81.6 +6.8 76.6 +13.5 59.2 +7.2 44.8 -4.2 73.7 +7.4
Figure 5: Reranking with Mem- ∞-1B in Mem0 and LightMem.LoCoMo accuracy (%). All configurations use
Qwen3-30B-A3B for execution and answering, and GPT-4o-mini for judging. Both integrations use Mem- ∞-1B to
rerank retrieved memories; signed values show percentage-point changes from each system’s baseline.
Empowering memory harnesses.Mem- ∞already delivers strong answers with naive RAG. Can its
learned recall also strengthen mainstream memory harnesses with their own memory organization and
retrieval workflows? We integrate Mem- ∞-1B into Mem0 (Chhikara et al., 2025) and LightMem (Fang
et al., 2026a) to rerank retrieved memories, comparing each harness with and without this step
(Figure 5). All configurations use Qwen3-30B-A3B for execution and answering, and GPT-4o-mini
for judging. Reranking raises LoCoMo accuracy from 76.8% to 78.3% for Mem0 and from 66.3% to
73.7% for LightMem, with multi-hop gains of 2.5 and 13.5 percentage points, respectively. Learned
recall thus complements existing memory workflows by improving the evidence they supply to the
answer model.
Refining retrieval in EverOS.The recall cue 𝒛𝑡,𝑞can also rank candidates produced by a more
elaborate retrieval pipeline. Does it still help when a harness combines sparse search, dense retrieval,
and multiple search rounds? We compare native reciprocal rank fusion (RRF) with Mem- ∞-1B
reranking in EverOS (Hu et al., 2026a), holding candidate generation, the 20-episode context budget,
answer model, and judge fixed (Figure 6). EverOS retrieves through its Qwen3-Embedding-4B index
and sparse search; Mem- ∞-1B re-encodes candidate texts with its own fixed encoder E𝜃0before
scoring them against 𝒛𝑡,𝑞. Across LongMemEval and SubtleMemory (Wang et al., 2026e), nDCG
improves at all three retrieval depths; SubtleMemory Recall@20 rises from 92.1% to 93.3%, and QA
accuracy from 65.7% to 66.6%. These gains show that learned recall improves evidence selection
even within an established hybrid retrieval pipeline.
13

Native EverOS + Mem-∞-1B
(a) LongMemEval: retrieval
R@59497100
97.297.7
R@109698100
98.6 98.5
R@20969810099.299.4
N@59296100
96.297.0
N@109497100
96.897.3
N@209497100
96.997.6(c) SubtleMemory: QA
Complementary687276
70.972.6
Contradictory263136
30.031.6
(b) SubtleMemory: retrieval
R@5828690
85.2 85.5
R@10869094
89.390.1
R@20889296
92.193.3
N@5808488
83.9 84.3
N@10828690
85.686.2
N@20828690
86.487.2
Nuanced768084
80.5 80.6
Overall626670
65.766.6Figure 6: Reranking with Mem- ∞-1B in EverOS.Native RRF versus Mem- ∞-1B: (a–b) session-level Recall/nDCG
at𝑘=5,10,20on LongMemEval (500 questions) and SubtleMemory (1,522); (c) SubtleMemory QA accuracy (%).
Both use the same Qwen3-Embedding-4B index and 20-episode answer context, with Qwen3.6-35B-A3B for memory
decisions and answering, and Qwen3.8-27B for judging under native evaluation protocols (thinking disabled). Each
subplot has its own labeled y-axis range.
Table 6: Time and memory cost of context and query encoding.EvoEmbedding’s reference measurements (Nie
et al., 2026) use context encoding batch size 16 on a server with eight NVIDIA H800 GPUs. We report average
context and query encoding time (s), peak GPU memory (GB), and each model’s best LongMemEval-S accuracy (%)
with its retrieval budget 𝑘. The top- 𝑘segments are passed to Qwen3-30B-A3B for answering; GPT-4o-mini judges
correctness.
Model SizeEncoding Time (s)↓ Peak VRAM
(GB)↓Best Performance
Context
(Avg.)S Update
(s; % of Context)Query
(Avg.) Top-𝑘Accuracy (%)
↑
Qwen3-Embedding-4B 4B3.80–0.02632.3𝑘=1670.0
Qwen3-Embedding-8B 8B 5.52 – 0.027 43.1𝑘=1673.2
KaLM-Embedding-Gemma3 12B 9.89 – 0.034 69.3𝑘=472.8
EvoEmbedding 4B 22.08 – 0.06520.9𝑘=877.6
Mem-∞-1B 1B5.51 0.0762 (1.38%) 0.0135 6.0 𝑘=8 72.6
Mem-∞-4B 4B13.65 0.0599 (0.44%) 0.0395 17.9 𝑘=8 74.6
Cost of memory evolution.Mem- ∞-1B reaches 72.6% LongMemEval-S accuracy versus Qwen3-
Embedding-4B’s 70.0%, while reducing peak GPU memory from 32.3 to 6.0 GB and query encoding
time from 0.026 to 0.0135 seconds (Table 6). Mem- ∞-4B reaches 74.6% versus Qwen3-Embedding-
8B’s 73.2%, using 17.9 rather than 43.1 GB of peak memory. Updating S𝑡costs only 0.0762 and
0.0599secondsforMem- ∞-1BandMem-∞-4B,accountingfor1.38%and0.44%ofcontextprocessing,
respectively. Memory evolution therefore adds little computational cost while supporting accurate
recall with a compact model.
4.3 High-Performance Experiments
Having isolated memory quality under controlled settings, we now compare against memory systems’
strongest reported results, retaining their original answer models, judges, and evaluation protocols.
We examine how far Mem- ∞can go with naive RAG, simple multi-turn agentic RAG, and integration
into an existing memory harness.
Naive and agentic RAG.The memory generator G𝑡supports both one-shot retrieval and repeated
queries from an answer model. How far can these simple workflows go against established memory
harnesses? With naive RAG and DeepSeek-V4.1-Flash, Mem-∞-1B and Mem-∞-4B reach 94.9% and
95.0% LoCoMo accuracy, exceeding Zep’s reported 94.7% (Table 7). On BEAM-1M, Mem- ∞-4B
14

Table 7: Utility of recalled evidence with strong answer models on LoCoMo.Reported accuracy (%) is organized
bymemorysystemandanswermodel. Eachsource’soriginaljudgemodelandevaluationpromptsareused. ForMem-
∞, GPT-4o-mini judges answers using the Mem0 prompt. Additional GPT-4.1-Mini baseline scores are reproduced
from Bao et al. (2026, Table 3).
Method Answer Model Single-hop Multi-hop Temporal Open-domain Overall
Zep (Zep Software, Inc., 2026) GPT-5.4 – – – – 94.7
Mnemis (Tang et al., 2026) GPT-4.1-Mini97.192.9 90.7 79.2 93.9
EverMemOS (Hu et al., 2026a) GPT-4.1-Mini 96.7 91.8 89.7 76.0 93.1
MemU (Tang et al., 2026) – 94.9 88.3 92.5 77.1 92.1
MemMachine (Wang et al., 2026d) GPT-4.1-Mini 95.1 88.3 91.6 71.9 91.7
Memoose (Ngo, n.d.) Claude Haiku 4.5 93.5 88.7 89.7 70.8 90.4
APEX-MEM (Banerjee et al., 2026) GPT-5 89.9 86.3 90.691.789.5
MRAgent (Ji et al., 2026) Claude Sonnet 4.5 91.1 90.2 85.3 71.6 88.3
Memora (Xia et al., 2026) GPT-4.1-Mini 91.8 78.7 86.6 59.4 86.3
Mnemo (Inforge, n.d.) Claude Sonnet 4.6 – – – – 82.1
HivemindOS (HivemindOS, 2026) GPT-5.4-Mini 76.1 75.2 82.6 65.6 76.6
EMem (Zhou and Han, 2025) GPT-4.1-Mini 89.7 79.0 80.0 65.2 84.2
SimpleMem (Liu et al., 2026a) GPT-4.1-Mini 88.2 79.6 78.8 76.0 83.9
RecMem (Dai et al., 2026) GPT-4.1-Mini 86.9 78.4 75.4 57.3 81.1
MemOS (Li et al., 2025) GPT-4.1-Mini 85.4 79.4 75.1 64.6 80.8
Nemori (Nan et al., 2025) GPT-4.1-Mini 84.9 75.1 77.6 51.0 79.4
A-MEM (Xu et al., 2025) GPT-4.1-Mini 73.3 59.9 72.9 42.7 68.8
MemoryOS (Kang et al., 2025a) GPT-4.1-Mini 77.1 66.3 47.7 55.2 67.6
Mem0 (Chhikara et al., 2025) GPT-4.1-Mini 69.0 61.7 58.3 50.0 64.2
Mem-∞-1B DeepSeek-V4.1-Flash 96.7 95.7 94.4 78.1 94.9
Mem-∞-1B GPT-4.1-Mini 96.0 94.7 93.2 82.3 94.3
Mem-∞-4B DeepSeek-V4.1-Flash 96.7 95.0 95.6 78.1 95.0
Mem-∞-4B GPT-4.1-Mini 95.6 94.3 93.8 81.3 94.1
reaches 76.0% with naive RAG and 77.0% with agentic RAG, compared with Hindsight’s 73.9%;
at 10M, agentic retrieval raises its score from 59.4% to 61.2% (Table 8). These results show that
learned memory recall supports competitive long-history question answering through simple retrieval
workflows, surpassing elaborate memory harnesses on LoCoMo and BEAM-1M.
Combining with memory harnesses.Can the strong recall of Mem- ∞further improve a harness
that already organizes memories? On HaluMem-Medium, naive RAG with Mem- ∞-1B and Mem-∞-4B
reaches 81.31% and 81.63% correctness, above MOSAIC’s 73.10% (Table 9). Combining Mem- ∞-1B
with EverOS raises correctness to 87.80%, a further 6.49-point gain, while reducing hallucination
from 16.33% to 6.78%. Learned recall and an established memory harness thus work together to
produce more accurate memory-grounded answers.
4.4 Ablation Study
Ablating replay and answer-driven reinforcement learning.Mem- ∞learns memory formation
and recall with ℓsup=ℓnew+ℓreplayand refines them through the answer-driven objective ℓdownin
Eq. (11). How do replay and answer-level feedback contribute to evidence retrieval and downstream
performance? We compare three training variants of Mem- ∞-1B in Table 10. ℓnewsupervises recall at
new-question events, providing the evidence-supervision baseline. +ℓreplayadditionally revisits earlier
questions with their latest evidence annotations, testing the value of training the evolving memory to
recall previously queried information.+ RL (full)retains both evidence losses and adds embedding-
space RL with answer-correctness rewards, testing the contribution of downstream feedback. Adding
replay raises LoCoMo N@10 from 68.67% to 72.07% and R@10 from 83.25% to 85.36%, while
MEME Overall increases from 43.28% to 45.50%. Adding RL then raises LoCoMo accuracy from
91.79% to 94.25% (+2.46 points) and MEME Overall from 45.50% to 46.29% (+0.79 points). These
results show that replay strengthens evidence retrieval and that answer-driven RL further improves
the downstream utility of the replay-trained model.
15

Table 8: Scalability of memory recall across BEAM history lengths.Scores (%) across context scales are
grouped by evaluation source, with answer and judge models specified. All Mem- ∞entries report avg@3. Om-
niMemEval (MemTensor, n.d.) uses gpt-4.1-mini-2025-04-14 for answering and gpt-4o-mini-2024-07-18 for
judging, reportingmeanofficialnuggetscoresonthefull100K(400questions)and10M(200questions)splits. Tablet
2 averages five runs over 700 questions at 1M, with a 95% question-bootstrap interval of [64.8,70.2]. TrueMemory
reports three runs at 1M;†denotes its single-run preliminary result at 10M.
Method Variant Answer Model Judge Model 100K 500K 1M 10M
Published configurations
LIGHT (Tavakoli et al., 2026) - Llama-4-Maverick-FP8 GPT-4.1-Mini 35.8 35.9 33.6 26.6
RAG (Tavakoli et al., 2026) - Llama-4-Maverick-FP8 GPT-4.1-Mini 32.3 33.0 30.7 24.9
Hindsight (Vectorize, n.d.) single-query Gemini 3.1-Pro-Preview Gemini-2.5-Flash 73.4 71.1 73.9 64.1
AutoMem (AutoMem, 2026) v0.16.0 Gemini 3.1-Pro-Preview Gemini-2.5-Flash 67.5 65.6 63.8 57.4
Honcho (Vectorize, n.d.) - Claude Haiku 4.5 Claude Sonnet 4.5 63.0 64.9 63.1 40.6
Mem0 (Mem0, n.d.) v3, Top-200 GPT-5 GPT-5 – – 64.1 48.6
Mem0 (Mem0, n.d.) v3, Top-50 GPT-5 GPT-5 – – 60.4 41.3
TrueMemory (Adler and Zehavi, 2026) Pro GPT-4.1-Mini GPT-4o-Mini – – 76.6 65.0†
Tablet 2 (Kim, 2026) re-ask=3Claude Opus 5 GPT-4.1-Mini – – 67.5 –
OmniMemEval: shared evaluation protocol
Hindsight – GPT-4.1-Mini GPT-4o-Mini 70.2 – – 59.8
Mem0 – GPT-4.1-Mini GPT-4o-Mini 70.4 – – 43.3
Zep / Graphiti – GPT-4.1-Mini GPT-4o-Mini 68.7 – – 56.1
Viking – GPT-4.1-Mini GPT-4o-Mini 70.8 – – 58.1
MemOS – GPT-4.1-Mini GPT-4o-Mini 66.9 – – 56.8
Letta – GPT-4.1-Mini GPT-4o-Mini 69.2 – – 52.3
Cognee – GPT-4.1-Mini GPT-4o-Mini 59.3 – – 56.0
Supermemory – GPT-4.1-Mini GPT-4o-Mini 66.0 – – 52.5
mem9 – GPT-4.1-Mini GPT-4o-Mini 65.8 – – 57.3
MemMachine – GPT-4.1-Mini GPT-4o-Mini 64.8 – – 51.9
Mem-∞configurations
Mem-∞-1B (Naive RAG) - DeepSeek-V4-Flash GPT-4o-Mini 73.374.675.657.2
Mem-∞-4B (Naive RAG) - DeepSeek-V4-Flash GPT-4o-Mini 73.574.976.059.4
Mem-∞-4B (Naive RAG) - GPT-4.1-Mini GPT-4o-Mini 70.269.466.853.0
Mem-∞-1B (Agentic RAG) - DeepSeek-V4-Flash GPT-4o-Mini 75.075.276.059.0
Mem-∞-4B (Agentic RAG) - DeepSeek-V4-Flash GPT-4o-Mini 77.474.977.061.2
Disentangling learned coupling and state evolution.Mem- ∞evolves the memory generator G𝑡
through W(𝑗)
𝑡=W(𝑗)
0+A(𝑗)S𝑡B(𝑗), combining learned parameter coupling with a state that changes
as contexts arrive. How much does each component contribute to recall? Figure 7 compares three
variants at both model scales and retrieval cutoffs 𝑘∈{ 5,10}across eight datasets.Vanillauses
the original frozen embedding backbone, establishing recall before introducing the learned memory
components.Fixed Sretains the learned matrices A(𝑗)andB(𝑗)but holds a nonzero state formed
from another history constant throughout each run, averaging over five donor histories; this tests the
learned coupling with a state that does not incorporate the current history.Updated Sretains the same
coupling matrices and lets F𝜙update S𝑡from the current history, isolating the additional contribution
of context-dependent state evolution relative to Fixed. With a fixed state, the learned coupling
improves N@10 on LoCoMo by 3.4 and 4.0 points for Mem- ∞-1B and Mem-∞-4B, respectively, and
on HaluMem by 5.0 and 6.6 points. Updating the state from the current history adds a further 7.4
and 2.5 points on LoCoMo, and 4.4 and 4.2 points on HaluMem. On bAbI Multi, state evolution adds
7.7 and 7.8 N@10 points, with corresponding N@5 gains of 8.5 and 8.4 points. The two effects also
accumulate on LoCoMo, where Updated exceeds Vanilla by 10.8 and 6.5 N@10 points. Together, these
results establish complementary roles for learned coupling and state evolution: the former shapes how
the generator evokes evidence, while the latter adapts recall to the history it has actually observed.
Inspecting the role of the writer’s input history.In Mem- ∞, the writer F𝜙converts each context
embedding 𝒉𝑡into(𝒌𝑡,𝒗𝑡,𝛼𝑡,𝛽𝑡), which update S𝑡through Eq. (5). Does the writer extract information
from the current history that helps later recall? We answer this question with a paired history-
substitution experiment (Figure 8).Full historysupplies the example’s complete, correctly ordered
visible contexts to F𝜙, preserving the memory-formation process used by Mem- ∞.Wrong history
supplies contexts from another history while leaving the question, candidate evidence, learned
parameters, and labels unchanged; results average five donor histories. This substitution changes the
16

Table 9: Question answering on HaluMem-Medium (Chen et al., 2026).C, H, and O denote correctness,
hallucination, and omission (%). Results and model settings follow the cited papers and repositories; variant names
identify the reported configurations. Some baseline C/H/O totals (e.g., MemAgent and Mem-T) do not sum to
100%; these values are reproduced from the cited papers. The six original HaluMem baselines use GPT-4o for both
answer generation and judging (Chen et al., 2026, Section 6.1). A dash denotes an unspecified or unconfirmed
model. Best results are bold and second-best results are underlined.
Method Answer Model Judge Model C↑H↓O↓
MemOS (Li et al., 2025) GPT-4o GPT-4o 67.23 15.17 17.59
Mem0 (Chhikara et al., 2025) GPT-4o GPT-4o 53.02 19.17 27.81
Mem0-Graph (Chhikara et al., 2025) GPT-4o GPT-4o 54.66 19.28 26.06
Zep (Rasmussen et al., 2025) GPT-4o GPT-4o 55.47 21.92 22.62
Supermemory (Supermemory, n.d.) GPT-4o GPT-4o 54.07 22.24 23.69
Memobase (Memobase, n.d.) GPT-4o GPT-4o 35.33 29.97 34.71
MOSAIC (Zhao et al., 2026c) – – 73.10 10.17 16.74
ProMem v2 (Yang et al., 2026a) – GPT-4o 63.43 17.43 19.14
MemGuard (Ha et al., 2026) GPT-4.1-mini GPT-4.1 59.50 16.32 24.17
MemGuard (2-hop) (Ha et al., 2026) GPT-4.1-mini GPT-4.1 58.26 16.61 25.12
MemGuard (20% subset) (Ha et al., 2026) GPT-4o GPT-4.1 63.37 16.93 19.70
MemReader-0.6B (Kang et al., 2026) GPT-4.1-mini GPT-4.1-mini 59.48 28.38 12.14
MemReader-4B-SFT (Kang et al., 2026) GPT-4.1-mini GPT-4.1-mini 56.30 28.44 15.26
MemReader-4B-GRPO (Kang et al., 2026) GPT-4.1-mini GPT-4.1-mini 56.99 28.67 14.34
Mem-T (Yang et al., 2026b) – – 59.43 26.11 13.98
MemAgent (Yang et al., 2026b) – – 42.11 28.70 28.12
AtomMem (Yang et al., 2026b) – – 31.275.5664.00
MemOS + SAGE (Wang et al., 2026a) GPT-4o GPT-4o 69.65 13.07 17.27
MemOS + SAGE (+1 round) (Wang et al., 2026a) GPT-4o GPT-4o 70.61 11.48 17.91
Memobase + SAGE (Wang et al., 2026a) GPT-4o GPT-4o 50.43 21.97 27.60
Memobase + SAGE (+1 round) (Wang et al., 2026a) GPT-4o GPT-4o 55.84 20.40 23.76
SAGE (0-shot) (Wang et al., 2026b) – – 30.14 33.68 36.17
SAGE (trained) (Wang et al., 2026b) – – 38.26 28.73 33.01
SAGE (+1 round) (Wang et al., 2026b) – – 42.91 26.64 30.45
smrti (cyqlelabs, n.d.) Gemini-3.7-Flash Gemini-3.7-Flash 51.70 39.40 8.90
Verimem (Strict ON) (aureliocpr-ctrl, n.d.) – Claude 43.30 16.70 40.00
Verimem (Strict OFF) (aureliocpr-ctrl, n.d.) – Claude 53.30 23.30 23.30
Verimem (gating OFF) (aureliocpr-ctrl, n.d.) – Claude CLI 31.20 18.80 50.00
Verimem (gating ON) (aureliocpr-ctrl, n.d.) – Claude CLI 31.20 12.50 56.20
Mem-∞-1B (Naive RAG) DeepSeek-V4-Flash GPT-4o-Mini 81.3116.33 2.37
Mem-∞-4B (Naive RAG) DeepSeek-V4-Flash GPT-4o-Mini 81.6316.122.25
Mem-∞-1B + EverOS DeepSeek-V4-Flash GPT-4o-Mini 87.80 6.785.42
Table 10: Training-loss ablation of Mem- ∞-1B.nDCG and Recall are evaluated on LoCoMo. LoCoMo ACC denotes
answer accuracy; MEME Overall is the overall MEME score. All scores are percentages.
TrainingnDCG↑Recall↑ LoCoMo
ACC↑MEME
Overall↑
@5 @10 @20 @30 @5 @10 @20 @30
ℓnew 65.95 68.67 70.72 71.40 75.68 83.25 90.00 92.50 92.34 43.28
+ℓreplay 69.56 72.07 73.83 74.44 78.57 85.36 91.02 93.26 91.79 45.50
+ RL (full) 68.3670.9772.7973.4677.5384.7790.7093.24 94.25 46.29
information written into S𝑡while retaining the same retrieval problem, allowing us to measure the
usefulness of the current history to the writer. On DynamicMem, Wrong history reduces N@10 by
27.4 points for Mem- ∞-1B and 32.0 for Mem- ∞-4B. The correct history also yields higher mean N@10
on LoCoMo, HaluMem, and LongMemEval in both variants. These paired results demonstrate that F𝜙
writes useful information from the current history intoS 𝑡, helpingG 𝑡evoke relevant evidence.
4.5 Sensitivity Analysis
Varyingthehistoryavailabletothewriter.Mem- ∞formsS𝑡by accumulating writes from the visible
history H𝑡=(𝑥 1,...,𝑥𝑡), so earlier contexts can influence the recall cue 𝒛𝑡,𝑞through G𝑡. How much
17

Figure 7: Contributions of learned coupling and memory-state evolution.Rows show Mem- ∞-1B at N@5 and
N@10, followed by Mem- ∞-4B at N@5 and N@10, on eight datasets. Vanilla is the original embedding backbone;
FixedSretains learned A(𝑗),B(𝑗)with a constant donor-history state, averaged over five donors; Updated Suses the
same coupling and a state evolved by F𝜙from the current history. The first column shows nDCG (%); the remaining
columns show Fixed minus Vanilla, Updated minus Fixed, and Updated minus Vanilla in percentage points.
of this history does the writer need for effective recall? We vary its input length while holding the
question and evidence archive fixed (Figure 8).Full historysupplies all visible contexts and provides
the reference.Recent 16supplies only the last 16 writes, testing a short recent-history window;Recent
64extends that window to 64 writes;Recent 256supplies the last 256 writes. Because all variants
retrieve from the same archive, their differences reflect the information available to the writer rather
than changes to the candidate evidence. On DynamicMem, extending the window from 16 to 256
writes reduces the N@10 gap to Full history from 56.9 to 33.6 points for Mem- ∞-1B and from 59.2 to
42.8 for Mem-∞-4B. On HaluMem, the gaps shrink from 7.8 to 5.5 and from 8.7 to 4.2 points. These
results establish the value of accumulating earlier contexts intoS 𝑡for subsequent recall.
Perturbing the order of writes.The state transition in Eq. (5) applies the signals produced by F𝜙
to the preceding state S𝑡−1, making memory formation a sequential operation. How sensitive is this
operation to the order in which contexts arrive? We introduce two order perturbations alongside the
correctly ordered Full history reference (Figure 8).Turn shufflepermutes the completed context units
𝑥𝑡, changing their order while retaining their content.Session shufflepermutes whole sessions but
keeps the contexts inside each session in their original order, testing the importance of ordering across
sessions while retaining local chronology. Both variants preserve the available historical information,
question, and evidence archive, so their effects reveal the role of write order. Turn shuffle reduces
DynamicMem N@10 by 4.4 points for Mem- ∞-1B and 2.1 for Mem- ∞-4B; Session shuffle reduces
HaluMem by 1.0 and 0.5 points, respectively. Preserving the observed order therefore helps F𝜙form
a stateS 𝑡that supports useful recall.
18

−60 −40 −20 0Wrong history
Recent 16
Recent 64
Recent 256
Turn shuffle
Session shuffle-27.4
-56.9
-50.9
-33.6
-4.4
−5 −4 −3 −2 −1 0-3.3
-3.9
-1.8
-1.1
-1.2
-0.8
−10 −8 −6 −4 −2 0-1.5
-7.8
-7.4
-5.5
-1.5
-1.0
−1.00 −0.75 −0.50 −0.25 0.00 0.25 0.50Wrong history
Recent 16
Recent 64
Recent 256
Turn shuffle
Session shuffle-0.5
-0.9
-0.7
-0.2
-0.8
-0.6
−0.8 −0.6 −0.4 −0.2 0.0 0.2 0.4 0.6-0.2
+0.0
+0.0
+0.0
-0.2
−0.75 −0.50 −0.25 0.00 0.25 0.50-0.1
-0.1
+0.3
-0.2
-0.6Mem-∞-1B · DynamicMem · ΔnDCG@10 Mem-∞-1B · LoCoMo · ΔnDCG@10 Mem-∞-1B · HaluMem · ΔnDCG@10
Mem-∞-1B · LME S/M · ΔnDCG@10 Mem-∞-1B · QASPER · ΔnDCG@10 Mem-∞-1B · PeerQA · ΔnDCG@10
−60 −40 −20 0Wrong history
Recent 16
Recent 64
Recent 256
Turn shuffle
Session shuffle-32.0
-59.2
-54.7
-42.8
-2.1
−0.8 −0.6 −0.4 −0.2 0.0 0.2 0.4 0.6-0.1
-0.1
-0.3
+0.1
-0.3
-0.3
−10 −8 −6 −4 −2 0-0.4
-8.7
-6.6
-4.2
-0.6
-0.5
−0.5 0.0 0.5 1.0 1.5 2.0Wrong history
Recent 16
Recent 64
Recent 256
Turn shuffle
Session shuffle-0.4
+1.0
+1.0
+0.4
-0.4
-0.4
−0.5 0.0 0.5 1.0-0.1
+0.6
+0.6
+0.0
-0.3
−0.75 −0.50 −0.25 0.00 0.25 0.50-0.6
+0.1
-0.3
+0.2
-0.5Mem-∞-4B · DynamicMem · ΔnDCG@10 Mem-∞-4B · LoCoMo · ΔnDCG@10 Mem-∞-4B · HaluMem · ΔnDCG@10
Mem-∞-4B · LME S/M · ΔnDCG@10 Mem-∞-4B · QASPER · ΔnDCG@10 Mem-∞-4B · PeerQA · ΔnDCG@10Figure 8: Effectiveness and sensitivity of the writer F𝜙.Top: Mem-∞-1B; bottom: Mem- ∞-4B. The reference
stateS𝑡is formed from the full, correctly ordered visible history. Wrong history replaces that input with another
history; Recent 16/64/256 supplies only the indicated number of latest writes; Turn shuffle permutes completed
context units; Session shuffle permutes whole sessions while preserving their internal order. These variants test the
writer’s use of current-history information, earlier contexts, and chronology, respectively. Bars are paired N@10
changes (percentage points), with queries, candidates, learned parameters, and labels fixed. Donor and shuffle
conditions average five runs. Panels have separate axis scales; bars show available conditions. LME S/M combines
LongMemEval-S/M.
4.6 Mechanism Analysis
Probing history-specific states across individual questions.Mem- ∞lets different questions evoke
their own recall cues 𝒛𝑡,𝑞from the memory generator G𝑡, whose parameters depend on S𝑡. How
broadly does a state formed from the correct history help individual questions retrieve their evidence?
We examine paired question-level results in Figure 9.Own SusesS𝑡formed from the question’s
own visible history.Wrong Suses states formed from five other histories and averages their scores.
The learned parameters, question 𝑞, archive D𝑡, and evidence labels remain fixed, so replacing the
state changes recall through the same G𝜃0,𝜓(𝑞;S)computation defined in Eq. (6). We report each
pair’s N@20, measuring the quality of evidence ranked by the resulting recall cues. On DynamicMem,
Own improves 83.0% of questions for Mem- ∞-1B and 85.3% for Mem- ∞-4B, with mean gains of
26.1 and 30.6 points. On combined LongMemEval-S/M, mean gains are 0.53 and 0.50 points, with
improvements on 32.5% and 31.2% of questions. These results confirm that information accumulated
inS𝑡helpsG 𝑡evoke useful evidence for many distinct questions in both model variants.
Tracing selective updates of the memory state.In Mem- ∞, the writer F𝜙produces context-
dependent keys, values, and gates that revise S𝑡through Eq. (5). How are these revisions distributed
across memory coordinates as experience accumulates? We visualize absolute changes between succes-
sive states in Figure 10. The BEAM-10M panels trace Mem- ∞-4B and Mem-∞-1B over 10,000 writes;
the LoCoMo and MEME panels examine Mem- ∞-1B and Mem-∞-4B over shorter streams. Columns
19

0 50 100
Wrong S (%)050100Own S · nDCG@20 (%)
0 50 100
Wrong S (%)050100
0 50 100
Wrong S (%)050100Own S · nDCG@20 (%)
0 50 100
Wrong S (%)050100Own S better Tie Wrong S better
Mem-∞-1B · DynamicMem Mem-∞-1B · LME S/M Mem-∞-4B · DynamicMem Mem-∞-4B · LME S/MFigure 9: Effectiveness of recall cues evoked from the correct memory state.Panels show Mem- ∞-1B on
DynamicMem, Mem- ∞-1B on LongMemEval-S/M, Mem- ∞-4B on DynamicMem, and Mem- ∞-4B on LongMemEval-
S/M. Own Sis formed from the question’s own history; Wrong Sis formed from another history, with scores averaged
over five donors. Each point compares their N@20 (%), using Own on the vertical axis and Wrong on the horizontal
axis. Both evoke recall cues through the same generator computation with learned parameters, question, archive,
and evidence labels fixed. The diagonal denotes equal scores. Green, pale yellow, and blue denote higher, equal,
and lower Own scores; strips summarize their proportions.
1 2,500 5,000 7,500 10,0001
256
512
768
1024State element
1 2,500 5,000 7,500 10,000
0.00.20.40.60.8
Absolute update
1 50 100 150 2151
256
512
768
1024State element
1 32 64 96 128
0.00.20.40.60.8
Absolute update
1793 1824 1856257
272
288
2051 2082 2114481
496
512
51 63 76449
464
480
25 32 40257
272
288Write index (BEAM-10M, Mem-∞-4B) Write index (BEAM-10M, Mem-∞-1B)
Write index (LoCoMo, Mem-∞-1B) Write index (MEME, Mem-∞-4B)
Figure 10: Selectivity of learned memory-state updates.Color shows the absolute change between consecutive
states across 1,024 displayed state elements. Columns index writes; rows index state elements. Top left: Mem- ∞-4B
on BEAM-10M; top right: Mem- ∞-1B on BEAM-10M; bottom left: Mem- ∞-1B on LoCoMo; bottom right: Mem- ∞-4B
on MEME. Insets enlarge the outlined regions to reveal how update magnitudes vary across coordinates and writes.
The shared color scale makes these magnitudes comparable across panels.
index writes; rows track state elements. Stronger revisions concentrate in particular coordinate bands.
The insets reveal how their magnitudes vary from write to write, while the BEAM panels show that
this structure persists throughout the displayed streams. These patterns show that the writer sustains
structured revisions of its latent impression across short and long histories.
Linking accumulated memory to evidence ranking.In Mem- ∞, the accumulated state S𝑡reshapes
G𝑡, allowing the same question to evoke a different recall cue 𝒛𝑡,𝑞. How much does this accumulated
20

0.0 0.2 0.4 0.6 0.8 1.0
nDCG@20 with S = 00.00.20.40.60.81.0nDCG@20 after full-history writesAll 1,527 questions
Mean: 62.48% → 72.80%
Gain: +10.31 percentage pointsMarker area increases with overlapa
0 200 400 600 800 1000 1200 1400
All questions, grouped by conversation−1.00−0.75−0.50−0.250.000.250.500.751.00Change in nDCG@20643 improved · 210 worse · 674 unchangedb
1 5 10 20 50 100 300
Best evidence rank (log scale)020406080100Questions with evidence at rank ≤ k (%)All questions · higher is betterc
S = 0
After full-history writes
0 25 50 75 100 125 150 1751
5
10
20
50
100Evidence rank (upward = better)
Case: evidence rank 83 → 1
conv-30 / question 44 · fixed candidate poold
Frozen S = 0: rank 83
Evolving S: 193 measured states
Write index (LoCoMo, Mem-∞-1B)Figure 11: Contribution of accumulated memory to evidence retrieval in Mem- ∞-1B.Evaluation covers 1,527
LoCoMo questions with valid evidence labels.(a)N@20 after full-history writes versus the zero-state reference;
marker area reflects overlapping questions.(b)Per-question N@20 changes, grouped by conversation.(c)Fraction
of questions whose best relevant evidence ranks within the top 𝑘.(d)Evidence rank for one question across the
initial state and 192 writes, with the final candidate pool fixed; the dashed line holds S=0. Model parameters,
questions, evidence embeddings, and candidate pools are matched between conditions. Retrieval is scored directly
against binary evidence labels.
history contribute beyond retrieval with the initial zero state? We isolate its contribution on 1,527
questions with valid evidence labels across LoCoMo’s ten conversations (Figure 11).Zero stateholds
S=0, providing the reference before any history is written.Full-history writesforms the state by
processing the complete conversation in its original order. Both use Mem- ∞-1B with identical learned
parameters, questions, evidence embeddings, and per-question candidate pools; questions read the
state without updating it. The question-level comparisons and evidence-rank distributions measure
how this state change affects recall. Mean N@20 rises from 62.5% to 72.8%, a gain of 10.3 points,
and all ten conversations improve in mean N@20. The evidence-rank curve also shows that more
questions place relevant evidence near the top of the retrieved list. To inspect how these gains emerge,
the final panel follows one question through 192 writes with its final candidate pool held fixed: the
relevant evidence moves from rank 83 to rank 1. Together, these results establish that accumulated
history inS 𝑡improves the generator’s ability to locate relevant evidence within the same archive.
4.7 Case Study
We now follow individual memories as later contexts reshape S𝑡, asking how the same question comes
to retrieve earlier evidence more effectively. Nine cases spanning LoCoMo, LongMemEval-S, and
HaluMem trace this process and connect state evolution to the evidence recovered (Figure 12).
Following earlier evidence through continued writes.In Mem- ∞, the writer F𝜙updates S𝑡as
dialogue contexts arrive, reshaping how G𝑡evokes the recall cue 𝒛𝑡,𝑞. Can these later writes strengthen
access to evidence already available for an earlier question? Figure 12 examines nine illustrative cases
21

LoCoMo
Assistant: Nate Hey Jo, guess what I
did? Dyed my hair last week - come
see!
Adjacent context: User: 1:43 pm on 24
March, 2022 Joanna Thanks Nate!
Appreciate your kind words and
support. Let's keep going for our
dreams and work hard. Catch you
later! Assistant: Nate Bye Joanna! …What nickname does Nate use for
Joanna?
0 80 160 240
Additional Q/A writes18
24
30
36Chunk rank ↓
3115LoCoMo
User: 9:32 pm on 20 April, 2022 James
Thanks, I'm glad you can feel the
atmosphere. I got the idea from a walk
with my dogs two weeks ago. We
were walking around our
neighborhood, and a stranger was
walking towards us. I had never seen
her nearby before. Her eyes and
appearance amazed me so much, it
seemed to me that I fell in love at first
sight. It’s a pity that I didn’t approach
her to get to know her, but at least I …How was John feeling on April 10,
2022?
0 100 200 300
Additional Q/A writes6
9
12
15
18Chunk rank ↓
147LoCoMo
User: 9:23 pm on 4 September, 2022
James Hey John, it's been a few days
since we talked. So much has gone on,
both good and bad. Yesterday, when
we were at the theater, Samantha
loves theater, I asked her to become
my girlfriend, and she agreed. We
have gone through a lot in this short
period. There were good and bad, but
I'm happy with her. All that ups and
downs were a bit overwhelming, but
it's part of life. What about you? …When did James ask Samantha to be
his girlfriend?
0 30 60 90
Additional Q/A writes0
10
20
30
40Chunk rank ↓
413
LongMemEval
User: 2023/05/29 (Mon) 04:50 I'm still
leaning towards Stanford, but I'm
concerned about the cost. I've been
working in the tech industry for a
while and I'm pretty confident I can
get a good job after graduating. Do
you think it's worth taking out loans to
finance my education? Also, by the
way, I completed my undergrad in CS
from UCLA, which has a great
reputation in the industry. Assistant:
With your background in CS from …Where did I complete my Bachelor's
degree in Computer Science?
0 20 40 60
Additional Q/A writes0
1
2
3Chunk rank ↓
21LongMemEval
User: 2023/05/24 (Wed) 23:58 I've
used Trello in my previous role as a
marketing specialist at a small startup
and I'm familiar with its features. But
I'm interested in exploring other
options as well. Could you tell me
more about ClickUp? How does it
differ from Trello, and what are its
strengths and weaknesses? Assistant:
ClickUp is a popular project
management tool that's gained a lot of
traction in recent years. I'd be happy …What was my previous occupation?
0 40 80 120
Additional Q/A writes12
18
24
30Chunk rank ↓
2014LongMemEval
User: 2023/03/15 (Wed) 11:56 I'm
looking for some new BBQ sauce
recipes to try out. I've been
experimenting with making my own
from scratch and I'm always looking to
improve. By the way, I just got a
smoker today and I'm excited to
experiment with different types of
wood and meats today. Assistant: That
sounds like a fantastic setup!
Congratulations on getting a smoker,
and I'm more than happy to help …What kitchen appliance did I buy 10
days ago?
0 15 30 45
Additional Q/A writes13
14
15
16
17
18Chunk rank ↓
1714
HaluMem
Time: Oct 10, 2025, 20:47:13 User: It's
been quite a whirlwind since my
layoff from RealTech Solutions. I'm
trying to process everything and
figure out my next steps. Assistant: I
understand how unsettling such a
sudden change can be, Karen. Your
layoff from RealTech Solutions must
have been quite a shock, especially
given your strong leadership and …What is Karen Brown's current
employment status as of February
15, 2026?
0 500 1000 1500
Additional Q/A writes0
1
2
3
4Session rank ↓
 31HaluMem
Time: May 21, 2033, 09:53:50 User:
Reflecting on my journey, I've realized
the importance of maintaining a
balance between consultancy work
and advocacy. Assistant: Reflecting on
your journey is a valuable exercise,
Taylor. Maintaining a balance between
consultancy work and advocacy is
crucial for sustainability and impact.
Your transition from a part-time …What is Taylor David's latest
employment status as of June 21,
2033?
0 250 500 750
Additional Q/A writes0
1
2
3Session rank ↓
21HaluMem
Time: Sep 05, 2025, 07:39:57 User: I am
currently Unemployed, working in the
industry. I work at as a. My monthly
income is 0 USD, and I currently have
95700 USD in savings. I am currently
unemployed, which has been a
challenging period for me. My savings
of $95,700 provide some financial
security, allowing me to focus on
improving my health without
immediate financial pressure. I
previously worked in …What is Susan Thompson's current
employment status as of 2025-09-05?
0 500 1000 1500
Additional Q/A writes0
1
2
3Session rank ↓
21Mem-∞-1B Frozen S Updated SFigure 12: Effectiveness of continued memory-state updates for recalling earlier evidence.Nine Mem- ∞-1B
cases: LoCoMo(Maharanaetal.,2024), LongMemEval-S(Wuetal.,2025), andHaluMem(Chenetal.,2026)occupy
the top, middle, and bottom rows. Blue circles hold S𝑡0fixed; green diamonds update S𝑡from later dialogue contexts.
The horizontal axis counts these additional writes. Each curve contains 17 evaluation points with the question,
candidate pool, and gold labels fixed. Lower rank is better and appears higher: LoCoMo and LongMemEval-S rank
gold chunks; HaluMem ranks gold sessions using the maximum score of their constituent chunks. Boxes display
gold-evidence excerpts, with adjacent context explicitly labelled. The initial probe is the first evidence-complete
prefix for LoCoMo and LongMemEval-S and the original question time for HaluMem. Measurements use a BF16
backbone with FP32 writing and scoring.
withMem-∞-1B.Frozen Sholdsthestateattheinitialprobe 𝑡0;Updated Sprocessessuccessivedialogue
contexts. The question, candidate archive, evidence labels, and learned parameters remain fixed
across 17 evaluation points per case. This paired comparison isolates continued memory formation,
and the trajectories show improved recall of earlier evidence asS 𝑡evolves.
Recovery of conversational and personal facts.The same evolving G𝑡must support questions
about different aspects of a history. How do continued writes affect recall of these facts? The LoCoMo
cases span a nickname, a dated experience, and a relationship event; their gold-chunk ranks improve
from 31, 14, and 41 to 15, 7, and 3, respectively. In LongMemEval-S, questions about education, a
previous occupation, and an appliance purchase improve from ranks 2, 20, and 17 to 1, 14, and 14.
These cases demonstrate that continued memory formation can strengthen access to diverse facts
within the accumulated history.
Retention of evidence for time-specific questions.As S𝑡incorporates later dialogue, an earlier
question can still evoke evidence tied to its original time point. Does this evidence remain accessible
over a long continuation? The three HaluMem employment-status questions retain their original
evidence labels while the writer processes another 1,492, 857, and 1,584 contexts. Their gold-session
ranks improve from 3, 2, and 2 to 1 in all three cases. Continued writes therefore preserve and
strengthen access to the evidence required by these time-specific questions.
22

5 Conclusion
We introduce Mem- ∞, a family of test-time evolving memory embedding models (Mem- ∞-1B and
Mem-∞-4B) that realizesimpressionistic generative memory. A learned writer accumulates incoming
contexts into a compact associative state, reshaping the memory generator’s attention projections
through low-rank parameter coupling. Each question evokes a hazy memory embedding just in time
to retrieve evidence encoded by a fixed backbone. We jointly train memory formation and recall with
contrastive evidence supervision, replay, and answer-driven embedding-space reinforcement learning;
test-time evolution proceeds through lightweight forward state updates. With naive RAG, Mem- ∞-4B
reaches 95.0% LoCoMo accuracy, surpassing reported results from Zep, EverMemOS, Mem0, and
SimpleMem; withsimplemulti-turnagenticRAG,itreaches77.0%onBEAM-1M,exceedingHindsight’s
73.9%. Combining Mem- ∞-1B with EverOS further raises HaluMem-Medium correctness from 81.3%
with naive RAG to 87.8%, showing that learned recall also strengthens established memory harnesses.
Extensive ablations and mechanism analyses establish complementary roles for learned parameter
coupling, history-dependent state evolution, and replay in improving recall and preserving access to
earlier evidence. Together, these findings support impressionistic generative memory as a practical
foundation for persistent personal assistants and agents that turn long, changing histories into useful
decisions. The broader promise is to make the model itself an evolving carrier of experience: learning
how memory is formed and evoked brings the dynamics of remembering within the reach of scalable,
end-to-end learning.
Authors
Guibin Zhang, Chuanrui Hu, Yafeng Deng, Shuicheng Yan
References
Vaibhav Adlakha, Shehzaad Dhuliawala, Kaheer Suleman, Harm de Vries, and Siva Reddy. TopiOCQA: Open-
domain conversational question answering with topic switching.Transactions of the Association for Computational
Linguistics, 10:468–483, 2022. doi: 10.1162/tacl_a_00471. URL https://aclanthology.org/2022.tacl-1.27/.
Joshua Adler and Guy Zehavi. Storage Is Not Memory: A Retrieval-Centered Architecture for Agent Recall. arXiv
preprint arXiv:2605.04897, 2026. URL https://arxiv.org/abs/2605.04897.
Arash Ahmadian, Chris Cremer, Matthias Gallé, Marzieh Fadaee, Julia Kreutzer, Olivier Pietquin, Ahmet Üstün, and
Sara Hooker. Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in
LLMs. arXiv preprint arXiv:2402.14740, 2024. URL https://arxiv.org/abs/2402.14740.
Mohammad Kalim Akram, Saba Sturua, Nastia Havriushenko, Quentin Herreros, Michael Günther, Maximilian Werk,
and Han Xiao. jina-embeddings-v5-text: Task-Targeted Embedding Distillation. arXiv preprint arXiv:2602.15547,
2026. URL https://arxiv.org/abs/2602.15547.
Anthropic. How Claude Remembers Your Project. Claude Code documentation, n.d. URL https://code.claude.com/
docs/en/memory. Accessed 20 October 2026.
aureliocpr-ctrl. Verimem: Benchmarks. GitHub repository, n.d. URL https://github.com/aureliocpr-ctrl/verimem/
blob/main/docs/BENCHMARKS.md. Accessed 2026-10-21.
AutoMem. Benchmarks for Agent Memory under Pressure. Official benchmark report, 2026. URL https://automem.
ai/benchmarks/. Accessed October 9, 2026.
Pratyay Banerjee, Masud Moshtaghi, Shivashankar Subramanian, Amita Misra, and Ankit Chadha. APEX-MEM:
Agentic Semi-Structured Memory with Temporal Reasoning for Long-Term Conversational AI. arXiv preprint
arXiv:2604.14362, 2026. URL https://arxiv.org/abs/2604.14362v1. Version 1.
23

Zhengye Bao, Shengtao Zhang, Haokai Zhang, Shiqi Lou, Muning Wen, and Minnan Luo. Is Complex Agentic
Memory Always Needed? Naive RAG Is Stronger Than We Thought. arXiv preprint arXiv:2610.30755, 2026. URL
https://arxiv.org/abs/2610.30755.
Tim Baumgärtner, Ted Briscoe, and Iryna Gurevych. PeerQA: A Scientific Question Answering Dataset from Peer
Reviews. InLuisChiruzzo,AlanRitter,andLuWang,editors,Proceedingsofthe2025ConferenceoftheNationsofthe
Americas Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long
Papers), pages 508–544, Albuquerque, New Mexico, apr 2025. Association for Computational Linguistics. ISBN
979-8-89176-189-6. doi: 10.18653/v1/2025.naacl-long.22. URL https://aclanthology.org/2025.naacl-long.22/.
Ali Behrouz, Peilin Zhong, and Vahab Mirrokni. Titans: Learning to Memorize at Test Time. arXiv preprint
arXiv:2501.00663, 2024. URL https://arxiv.org/abs/2501.00663.
Ali Behrouz, Zeman Li, Praneeth Kacham, Majid Daliri, Yuan Deng, Peilin Zhong, Meisam Razaviyayn, and Vahab
Mirrokni. ATLAS: Learning to Optimally Memorize the Context at Test Time. arXiv preprint arXiv:2505.23735,
2025a. URL https://arxiv.org/abs/2505.23735.
AliBehrouz, MeisamRazaviyayn, PeilinZhong, andVahabMirrokni. It’sAllConnected: AJourneyThroughTest-Time
Memorization, Attentional Bias, Retention, and Online Optimization, 2025b. URL https://arxiv.org/abs/2504.
13173.
Ali Behrouz, Meisam Razaviyayn, Peilin Zhong, and Vahab Mirrokni. Nested Learning: The Illusion of Deep Learning
Architectures. arXiv preprint arXiv:2512.24695, 2025c. URL https://arxiv.org/abs/2512.24695.
Rujikorn Charakorn, Edoardo Cetin, Yujin Tang, and Robert Tjarko Lange. Text-to-LoRA: Instant Transformer
Adaption, 2025. URL https://arxiv.org/abs/2506.06105.
Rujikorn Charakorn, Edoardo Cetin, Shinnosuke Uesaka, and Robert Tjarko Lange. Doc-to-LoRA: Learning to
Instantly Internalize Contexts, 2026. URL https://arxiv.org/abs/2602.15902.
Ding Chen, Simin Niu, Kehang Li, Peng Liu, Xiangping Zheng, Bo Tang, Xinchi Li, Feiyu Xiong, and Zhiyu Li.
HaluMem: Evaluating Hallucinations in Memory Systems of Agents. arXiv preprint arXiv:2511.03506, 2026. URL
https://arxiv.org/abs/2511.03506.
Jianlv Chen, Shitao Xiao, Peitian Zhang, Kun Luo, Defu Lian, and Zheng Liu. M3-Embedding: Multi-Linguality,
Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation. arXiv preprint
arXiv:2402.03216, 2025. URL https://arxiv.org/abs/2402.03216.
Tong Chen, Hao Fang, Patrick Xia, Xiaodong Liu, Benjamin Van Durme, Luke Zettlemoyer, Jianfeng Gao, and Hao
Cheng. Generative Adapter: Contextualizing Language Models in Parameters with A Single Forward Pass, 2024.
URL https://arxiv.org/abs/2411.05877.
Prateek Chhikara, Dev Khant, Saket Aryan, Taranjeet Singh, and Deshraj Yadav. Mem0: Building Production-Ready
AI Agents with Scalable Long-Term Memory. arXiv preprint arXiv:2504.19413, 2025. URL https://arxiv.org/abs/
2504.19413.
Max Conti, Manuel Faysse, Gautier Viaud, Antoine Bosselut, Céline Hudelot, and Pierre Colombo. Context is
Gold to find the Gold Passage: Evaluating and Training Contextual Document Embeddings. arXiv preprint
arXiv:2505.24782, 2025. URL https://arxiv.org/abs/2505.24782.
cyqlelabs. smrti. GitHub repository, n.d. URL https://github.com/cyqlelabs/smrti. Accessed 2026-10-21.
Zijie Dai, Shiyuan Deng, Sheng Guan, Yizhou Tian, Xin Yao, Xiao Yan, and James Cheng. RecMem: Recurrence-based
Memory Consolidation for Efficient and Effective Long-Running LLM Agents. InFindings of the Association for
Computational Linguistics: ACL 2026, pages 32353–32376. Association for Computational Linguistics, 2026. doi:
10.18653/v1/2026.findings-acl.1619. URL https://aclanthology.org/2026.findings-acl.1619/.
Pradeep Dasigi, Kyle Lo, Iz Beltagy, Arman Cohan, Noah A. Smith, and Matt Gardner. A Dataset of Information-
Seeking Questions and Answers Anchored in Research Papers. In Kristina Toutanova, Anna Rumshisky, Luke
Zettlemoyer, Dilek Hakkani-Tur, Iz Beltagy, Steven Bethard, Ryan Cotterell, Tanmoy Chakraborty, and Yichao Zhou,
editors,Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational
Linguistics: Human Language Technologies, pages 4599–4610, Online, jun 2021. Association for Computational
Linguistics. doi: 10.18653/v1/2021.naacl-main.365. URL https://aclanthology.org/2021.naacl-main.365/.
24

Darren Edge, Ha Trinh, Newman Cheng, Joshua Bradley, Alex Chao, Apurva Mody, Steven Truitt, Dasha Metropolitan-
sky, Robert Osazuwa Ness, and Jonathan Larson. From Local to Global: A Graph RAG Approach to Query-Focused
Summarization. arXiv preprint arXiv:2404.16130, 2025. URL https://arxiv.org/abs/2404.16130.
Jizhan Fang, Xinle Deng, Haoming Xu, Ziyan Jiang, Yuqi Tang, Ziwen Xu, Shumin Deng, Yunzhi Yao, Mengru
Wang, Shuofei Qiao, Huajun Chen, and Ningyu Zhang. LightMem: Lightweight and Efficient Memory-Augmented
Generation. arXiv preprint arXiv:2510.18866, 2026a. URL https://arxiv.org/abs/2510.18866.
Runnan Fang, Yuan Liang, Xiaobin Wang, Jialong Wu, Shuofei Qiao, Pengjun Xie, Fei Huang, Huajun Chen, and
Ningyu Zhang. Memp: Exploring Agent Procedural Memory. arXiv preprint arXiv:2508.06433, 2026b. URL
https://arxiv.org/abs/2508.06433.
Tianxiang Fei, Mingyang Song, Mao Zheng, and Xiang Yu. Memory Beyond Recall: A Dual-Process Cognitive Memory
System for Self-Evolving LLM Agents. arXiv preprint arXiv:2606.09483, 2026. URL https://arxiv.org/abs/2606.
09483.
Guhao Feng, Shengjie Luo, Kai Hua, Ge Zhang, Di He, Wenhao Huang, and Tianle Cai. In-Place Test-Time Training,
2026. URL https://arxiv.org/abs/2604.06169.
Bernal Jiménez Gutiérrez, Yiheng Shu, Weijian Qi, Sizhe Zhou, and Yu Su. From RAG to Memory: Non-Parametric
Continual Learning for Large Language Models. arXiv preprint arXiv:2502.14802, 2025. URL https://arxiv.org/
abs/2502.14802.
David Ha, Andrew Dai, and Quoc V. Le. HyperNetworks, 2016. URL https://arxiv.org/abs/1609.09106.
Hyeonjeong Ha, Jeonghwan Kim, Cheng Qian, Jiayu Liu, William M. Campbell, Yue Wu, Yuji Zhang, Kathleen
McKeown, Dilek Hakkani-Tur, and Heng Ji. MemGuard: Preventing Memory Contamination in Long-Term
Memory-Augmented Large Language Models, 2026. URL https://arxiv.org/abs/2605.28009v2. Version 2.
Ali Hatamizadeh, Yejin Choi, and Jan Kautz. Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention,
2026. URL https://arxiv.org/abs/2605.22791.
Xuan He, Sining Zhoubian, Ruozhen Yang, Yuhao Wen, Zhineng Wang, Yuyang Hu, Ke Yang, Yuyu Zhang, Ping
Nie, Jiawei Han, and ChengXiang Zhai. Memory Tax: Dissecting the Net Value of Agent Memory, 2026. URL
https://arxiv.org/abs/2610.34073.
HivemindOS. Shared Brain Memory Benchmarks. Official benchmark report, 2026. URL https://hivemindos.app/
docs/for-users/features/shared-brain-benchmarks. Accessed October 9, 2026.
Cheng-Ping Hsieh, Simeng Sun, Samuel Kriman, Shantanu Acharya, Dima Rekesh, Fei Jia, Yang Zhang, and
Boris Ginsburg. Ruler: What’s the real context size of your long-context language models?, 2024. URL https:
//arxiv.org/abs/2404.06654.
Chuanrui Hu, Xingze Gao, Zuyi Zhou, Dannong Xu, Yi Bai, Xintong Li, Hui Zhang, Tong Li, Chong Zhang, Lidong
Bing, and Yafeng Deng. EverMemOS: A Self-Organizing Memory Operating System for Structured Long-Horizon
Reasoning. arXiv preprint arXiv:2601.02163, 2026a. URL https://arxiv.org/abs/2601.02163v2. Version 2.
Mengkang Hu, Tianxing Chen, Qiguang Chen, Yao Mu, Wenqi Shao, and Ping Luo. HiAgent: Hierarchical Working
Memory Management for Solving Long-Horizon Agent Tasks with Large Language Model. In Wanxiang Che, Joyce
Nabende, EkaterinaShutova, andMohammadTaherPilehvar, editors,Proceedingsofthe63rdAnnualMeetingofthe
Association for Computational Linguistics (Volume 1: Long Papers), pages 32779–32798, Vienna, Austria, jul 2025.
Association for Computational Linguistics. ISBN 979-8-89176-251-0. doi: 10.18653/v1/2025.acl-long.1575.
URL https://aclanthology.org/2025.acl-long.1575/.
Yuanzhe Hu, Yu Wang, and Julian McAuley. Evaluating Memory in LLM Agents via Incremental Multi-Turn
Interactions. InThe Fourteenth International Conference on Learning Representations, 2026b. URL https://
openreview.net/forum?id=DT7JyQC3MR.
Yuyang Hu, Shichun Liu, Yanwei Yue, Guibin Zhang, Boyang Liu, Fangyi Zhu, Jiahang Lin, Honglin Guo, Shihan Dou,
Zhiheng Xi, Senjie Jin, Jiejun Tan, Yanbin Yin, Jiongnan Liu, Zeyu Zhang, Zhongxiang Sun, Yutao Zhu, Hao Sun,
Boci Peng, Zhenrong Cheng, Xuanbo Fan, Jiaxin Guo, Xinlei Yu, Zhenhong Zhou, Zewen Hu, Jiahao Huo, Junhao
Wang, Yuwei Niu, Yu Wang, Zhenfei Yin, Xiaobin Hu, Yue Liao, Qiankun Li, Kun Wang, Wangchunshu Zhou, Yixin
Liu, Dawei Cheng, Qi Zhang, Tao Gui, Shirui Pan, Yan Zhang, Philip Torr, Zhicheng Dou, Ji-Rong Wen, Xuanjing
Huang, Yu-Gang Jiang, and Shuicheng Yan. Memory in the Age of AI Agents. arXiv preprint arXiv:2512.13564,
2026c. URL https://arxiv.org/abs/2512.13564.
25

Inforge. Mnemo. Official repository and LoCoMo benchmark results, n.d. URL https://github.com/inforge-ai/
mnemo-server. Accessed October 9, 2026.
Shuo Ji, Yibo Li, and Bryan Hooi. Memory is Reconstructed, Not Retrieved: Graph Memory for LLM Agents. arXiv
preprint arXiv:2606.06036, 2026. URL https://arxiv.org/abs/2606.06036.
Josip Jukić, Martin Tutek, and Jan Šnajder. Context Parametrization with Compositional Adapters, 2026. URL
https://arxiv.org/abs/2509.22158.
Seokwon Jung, Alexander Rubinstein, Arnas Uselis, Sangdoo Yun, and Seong Joon Oh. MEME: Multi-entity &
Evolving Memory Evaluation. arXiv preprint arXiv:2605.12477, 2026. URL https://arxiv.org/abs/2605.12477.
Jiazheng Kang, Mingming Ji, Zhe Zhao, and Ting Bai. Memory OS of AI Agent. arXiv preprint arXiv:2506.06326,
2025a. URL https://arxiv.org/abs/2506.06326.
Jikun Kang, Wenqi Wu, Filippos Christianos, Alex J. Chan, Fraser Greenlee, George Thomas, Marvin Purtorab, and
Andy Toulis. LM2: Large Memory Models. arXiv preprint arXiv:2502.06049, 2025b. URL https://arxiv.org/abs/
2502.06049.
Jingyi Kang, Chunyu Li, Ding Chen, Bo Tang, Feiyu Xiong, and Zhiyu Li. MemReader: From Passive to Active
Extraction for Long-Term Agent Memory, 2026. URL https://arxiv.org/abs/2604.07877v2. Version 2.
Yannis Katsis, Sara Rosenthal, Kshitij Fadnis, Chulaka Gunasekara, Young-Suk Lee, Lucian Popa, Vraj Shah, Huaiyu
Zhu, Danish Contractor, and Marina Danilevsky. mt RAG: A multi-turn conversational benchmark for evaluating
retrieval-augmented generation systems.Transactions of the Association for Computational Linguistics, 13:784–808,
2025. doi: 10.1162/tacl.a.19. URL https://aclanthology.org/2025.tacl-1.36/.
Sunwoo Kim. Wontopos Tablet 2: Measuring Multilingual and Multimodal Memory Retrieval Without Lexical
Matching. arXiv preprint arXiv:2608.23920, 2026. URL https://arxiv.org/abs/2608.23920.
Ben Krause, Emmanuel Kahembwe, Iain Murray, and Steve Renals. Dynamic Evaluation of Neural Sequence Models,
2017. URL https://arxiv.org/abs/1709.07432.
Dong-Ho Lee, Adyasha Maharana, Jay Pujara, Xiang Ren, and Francesco Barbieri. REALTALK: A 21-Day Real-World
Dataset for Long-Term Conversation. arXiv preprint arXiv:2502.13270, 2025. URL https://arxiv.org/abs/2502.
13270.
Jingdi Lei, Di Zhang, Junxian Li, Weida Wang, Kaixuan Fan, Xiang Liu, Qihan Liu, Xiaoteng Ma, Baian Chen, and
Soujanya Poria. 𝛿-mem: Efficient Online Memory for Large Language Models, 2026. URL https://arxiv.org/abs/
2605.12357.
Zhiyu Li, Chenyang Xi, Chunyu Li, Ding Chen, Boyu Chen, Shichao Song, Simin Niu, Hanyu Wang, Jiawei Yang,
Chen Tang, Qingchen Yu, Jihao Zhao, Yezhaohui Wang, Peng Liu, Zehao Lin, Pengyuan Wang, Jiahao Huo, Tianyi
Chen, Kai Chen, Kehang Li, Zhen Tao, Huayi Lai, Hao Wu, Bo Tang, Zhengren Wang, Zhaoxin Fan, Ningyu Zhang,
Linfeng Zhang, Junchi Yan, Mingchuan Yang, Tong Xu, Wei Xu, Huajun Chen, Haofen Wang, Hongkang Yang,
Wentao Zhang, Zhi-Qin John Xu, Siheng Chen, and Feiyu Xiong. MemOS: A Memory OS for AI System. arXiv
preprint arXiv:2507.03724, 2025. URL https://arxiv.org/abs/2507.03724.
Zhiyu Li, Zeyu Zhang, Linyun Liu, Yiwei Bu, Chenyang Xi, Xichong Zhang, Yi Yu, Yu Yu, Zhichen Liu, Yuxiao Yi,
Chunyu Li, Haoran Liu, Zhenkai Ding, Le Zhou, Juncheng Zhang, Boyu Chen, Zehao Lin, Guorui Li, Renyu
Fu, Ji Li, Youyang Xia, Jiajun Shen, Harvey Li, Jingsong Zhou, Helan Hu, Tong Shen, Tianxiao Xu, Chenye
Han, Weijie Li, Zhongquan Zhou, Hongming Xu, Yuekeng Li, Erenkai Zhu, Peng Yu, Wenhao Li, Jingyi Kang,
Xixuan Hao, Xuzhou Zhu, Can Chen, Jiawei Liu, Chen Jiang, Tao Jiang, Fangwei Xiang, Zepeng Yao, Kai Chen,
Guang Yang, Mingfei Lu, Chunhui Li, Zhengxuan Jiang, Bo Tang, Shiyu Zhan, Yihang Sun, Jie Chu, Wenjun
Xiong, Zhenxiang Hua, Chen Lin, Detong Su, Dongyu Deng, Qiuping Ding, Guofeng Ding, Si Chen, Guohua Wen,
Xu Chen, Zhi-Qin John Xu, Ying-Cong Chen, Ningyu Zhang, Haofen Wang, Muning Wen, Haotian Chen, Wentao
Zhang, Xuanhe Zhou, Rita Zhang, Junchi Yan, and Feiyu Xiong. MemT-1.0: Towards Memory-Native Evolution,
2026. URL https://arxiv.org/abs/2610.26825.
Yuxin Liao, Le Wu, Min Hou, Hao Liu, Han Wu, and Zishu Wang. LeanMem: Simple and Efficient Long-Term
Memory for LLM Agents. arXiv preprint arXiv:2608.03463, 2026. URL https://arxiv.org/abs/2608.03463.
Jiaqi Liu, Yaofeng Su, Peng Xia, Siwei Han, Zeyu Zheng, Cihang Xie, Mingyu Ding, and Huaxiu Yao. SimpleMem:
Efficient Lifelong Memory for LLM Agents. arXiv preprint arXiv:2601.02553, 2026a. URL https://arxiv.org/abs/
2601.02553.
26

Qi Liu, Fengming Liang, Yiqun Chen, Erhan Zhang, and Jiaxin Mao. Learning to Retrieve via Reinforcement Learning
in Embedding Space. arXiv preprint arXiv:2610.07731, 2026b. URL https://arxiv.org/abs/2610.07731.
Yewei Liu, Xiyuan Wang, Yansheng Mao, Yoav Gelberg, Haggai Maron, and Muhan Zhang. SHINE: A Scalable
In-Context Hypernetwork for Mapping Context to LoRA in a Single Pass, 2026c. URL https://arxiv.org/abs/2602.
06358.
Adam Liška, Tomáš Kočiský, Elena Gribovskaya, Tayfun Terzi, Eren Sezener, Devang Agrawal, Cyprien de Mas-
son d’Autume, Tim Scholtes, Manzil Zaheer, Susannah Young, Ellen Gilsenan-McMahon, Sophia Austin, Phil
Blunsom, and Angeliki Lazaridou. Streamingqa: A benchmark for adaptation to new knowledge over time in
question answering models, 2022. URL https://arxiv.org/abs/2205.11388.
Sidi Lu, Zhenwen Liang, Dongyang Ma, Yan Wang, Haitao Mi, and Dong Yu. Locas: Your Models are Principled
Initializers of Locally-Supported Parametric Memories, 2026. URL https://arxiv.org/abs/2602.05085.
Xinbei Ma, Yeyun Gong, Pengcheng He, Hai Zhao, and Nan Duan. Query Rewriting for Retrieval-Augmented Large
Language Models. arXiv preprint arXiv:2305.14283, 2023. URL https://arxiv.org/abs/2305.14283.
Adyasha Maharana, Dong-Ho Lee, Sergey Tulyakov, Mohit Bansal, Francesco Barbieri, and Yuwei Fang. Evaluating
Very Long-Term Conversational Memory of LLM Agents. arXiv preprint arXiv:2402.17753, 2024. URL https:
//arxiv.org/abs/2402.17753.
Mem0. Memory Benchmarks. Official benchmark repository, n.d. URL https://github.com/mem0ai/
memory-benchmarks. Accessed October 9, 2026.
Memobase. Memobase. Official software repository, n.d. URL https://github.com/memodb-io/memobase. Accessed
12 October 2026.
MemTensor. OmniMemEval: Benchmark Results. Official benchmark repository, n.d. URL https://github.com/
MemTensor/OmniMemEval/blob/agent_mem_dev/docs/benchmark-results.md. Accessed October 25, 2026.
Meta. Introducing Muse: The World’s First Personal AI Agent Built for Everyone. Meta Newsroom, September 2026.
URL https://about.fb.com/news/2026/09/introducing-muse-personal-ai-agent/.
Timo Möller, Anthony Reina, Raghavan Jayakumar, and Malte Pietsch. COVID-QA: A Question Answering Dataset for
COVID-19. In Karin Verspoor, Kevin Bretonnel Cohen, Mark Dredze, Emilio Ferrara, Jonathan May, Robert Munro,
Cecile Paris, and Byron Wallace, editors,Proceedings of the 1st Workshop on NLP for COVID-19 at ACL 2020, Online,
jul 2020. Association for Computational Linguistics. URL https://aclanthology.org/2020.nlpcovid19-acl.18/.
Jiayan Nan, Wenquan Ma, Wenlong Wu, and Yize Chen. Nemori: Self-Organizing Agent Memory Inspired by
Cognitive Science. arXiv preprint arXiv:2508.03341v1, 2025. URL https://arxiv.org/abs/2508.03341v1.
NevaMind-AI. memU. GitHub repository, n.d. URL https://github.com/NevaMind-AI/memU. Accessed 2026-10-23.
Hieu Ngo. Memoose: LoCoMo Results. Official benchmark report, n.d. URL https://github.com/AndrewNgo-ini/
memoose/blob/main/benchmarks/locomo/RESULTS.md. Accessed October 9, 2026.
ChangNie, ChaoyouFu, JunlanFeng, andCaifengShan. EvoEmbedding: EvolvableRepresentationsforLong-Context
Retrieval and Agentic Memory. arXiv preprint arXiv:2606.21649, 2026. URL https://arxiv.org/abs/2606.21649v2.
Version 2.
NVIDIA. Nemotron-3-Embed-1B-BF16. Official model card, 2026. URL https://huggingface.co/nvidia/
Nemotron-3-Embed-1B-BF16.
OpenAI. Configuration Reference. Official documentation, n.d.a. URL https://learn.chatgpt.com/docs/config-file/
config-reference. Memory configuration entries; accessed 20 October 2026.
OpenAI. Tasks and Memory. ChatGPT Learn documentation, n.d.b. URL https://learn.chatgpt.com/docs/dots/
tasks-and-memory. Accessed 20 October 2026.
Charles Packer, Sarah Wooders, Kevin Lin, Vivian Fang, Shishir G. Patil, Ion Stoica, and Joseph E. Gonzalez. MemGPT:
Towards LLMs as Operating Systems. arXiv preprint arXiv:2310.08560, 2024. URL https://arxiv.org/abs/2310.
08560.
27

Jason Phang, Yi Mao, Pengcheng He, and Weizhu Chen. HyperTuning: Toward Adapting Large Language Models
without Back-propagation, 2022. URL https://arxiv.org/abs/2211.12485.
Hongjin Qian, Zheng Liu, Peitian Zhang, Kelong Mao, Defu Lian, Zhicheng Dou, and Tiejun Huang. MemoRAG:
Boosting Long Context Processing with Global Memory-Enhanced Retrieval Augmentation. arXiv preprint
arXiv:2409.05591, 2025. URL https://arxiv.org/abs/2409.05591.
Preston Rasmussen, Pavlo Paliychuk, Travis Beauvais, Jack Ryan, and Daniel Chalef. Zep: A Temporal Knowledge
Graph Architecture for Agent Memory. arXiv preprint arXiv:2501.13956, 2025. URL https://arxiv.org/abs/2501.
13956.
Parth Sarthi, Salman Abdullah, Aditi Tuli, Shubh Khanna, Anna Goldie, and Christopher D. Manning. RAPTOR:
Recursive Abstractive Processing for Tree-Organized Retrieval. arXiv preprint arXiv:2401.18059, 2024. URL
https://arxiv.org/abs/2401.18059.
Imanol Schlag, Kazuki Irie, and Jürgen Schmidhuber. Linear Transformers Are Secretly Fast Weight Programmers,
2021. URL https://arxiv.org/abs/2102.11174.
Sentence Transformers. all-MiniLM-L6-v2. Official model card, n.d. URL https://huggingface.co/
sentence-transformers/all-MiniLM-L6-v2. Accessed October 9, 2026.
Aditi Singh, Abul Ehtesham, Saket Kumar, Tala Talaei Khoei, and Athanasios V. Vasilakos. Agentic Retrieval-
Augmented Generation: A Survey on Agentic RAG. arXiv preprint arXiv:2501.09136, 2026. URL https://arxiv.
org/abs/2501.09136.
Yu Sun, Xinhao Li, Karan Dalal, Jiarui Xu, Arjun Vikram, Genghan Zhang, Yann Dubois, Xinlei Chen, Xiaolong
Wang, Sanmi Koyejo, Tatsunori Hashimoto, and Carlos Guestrin. Learning to (Learn at Test Time): RNNs with
Expressive Hidden States. arXiv preprint arXiv:2407.04620, 2025. URL https://arxiv.org/abs/2407.04620.
Supermemory. Supermemory. Official software repository, n.d. URL https://github.com/supermemoryai/
supermemory. Accessed 12 October 2026.
Rich Sutton. The Bitter Lesson. Essay, March 2019. URL http://www.incompleteideas.net/IncIdeas/BitterLesson.
html.
Ronen Tamari, Kyle Richardson, Noam Kahlon, Aviad Sar-shalom, Nelson F. Liu, Reut Tsarfaty, and Dafna Shahaf.
Dyna-bAbI: unlocking bAbI’s potential with dynamic synthetic benchmarking. In Vivi Nastase, Ellie Pavlick,
MohammadTaherPilehvar,JoseCamacho-Collados,andAlessandroRaganato,editors,Proceedingsofthe11thJoint
ConferenceonLexicalandComputationalSemantics,pages101–122,Seattle,Washington,July2022.Associationfor
Computational Linguistics. doi: 10.18653/v1/2022.starsem-1.9. URL https://aclanthology.org/2022.starsem-1.
9/.
Arnuv Tandon, Karan Dalal, Xinhao Li, Daniel Koceja, Marcel Rød, Sam Buchanan, Xiaolong Wang, Jure Leskovec,
Sanmi Koyejo, Tatsunori Hashimoto, Carlos Guestrin, Jed McCaleb, Yejin Choi, and Yu Sun. End-to-End Test-Time
Training for Long Context, 2025. URL https://arxiv.org/abs/2512.23675.
Zihao Tang, Xin Yu, Ziyu Xiao, Zengxuan Wen, Zelin Li, Jiaxi Zhou, Hualei Wang, Haohua Wang, Haizhen Huang,
Weiwei Deng, Feng Sun, and Qi Zhang. Mnemis: Dual-Route Retrieval on Hierarchical Graphs for Long-Term LLM
Memory. arXiv preprint arXiv:2602.15313, 2026. URL https://arxiv.org/abs/2602.15313v2. Version 2.
Mohammad Tavakoli, Alireza Salemi, Carrie Ye, Mohamed Abdalla, Hamed Zamani, and J Ross Mitchell. Be-
yond a Million Tokens: Benchmarking and Enhancing Long-Term Memory in LLMs. In C. Vondrick, B. Har-
iharan, C. Raffel, L. Pinto, D. Yang, and A. Faust, editors,International Conference on Learning Representa-
tions, volume 2026, pages 133343–133429, 2026. URL https://proceedings.iclr.cc/paper_files/paper/2026/file/
d7f0cfa0fe759b033d5262e1bb7d4065-Paper-Conference.pdf.
Vectorize. AMB:AgentMemoryBenchmark. Officialbenchmarkrepository,n.d. URLhttps://github.com/vectorize-io/
agent-memory-benchmark. Accessed October 9, 2026.
Juntong Wang, Haoyue Zhao, Guanghui Pan, Xiyuan Wang, Yanbo Wang, Qiyan Deng, and Muhan Zhang. SAGE:
A Self-Evolving Agentic Graph-Memory Engine for Structure-Aware Associative Memory, 2026a. URL https:
//arxiv.org/abs/2605.12061v2. Version 2.
28

Juntong Wang, Haoyue Zhao, Guanghui Pan, Xiyuan Wang, Yanbo Wang, Qiyan Deng, and Muhan Zhang. SAGE:
A Self-Evolving Agentic Graph-Memory Engine for Structure-Aware Associative Memory, 2026b. URL https:
//arxiv.org/abs/2605.12061v1. Version 1.
Liang Wang, Nan Yang, Xiaolong Huang, Linjun Yang, Rangan Majumder, and Furu Wei. Multilingual E5 Text
Embeddings: A Technical Report. arXiv preprint arXiv:2402.05672, 2024a. URL https://arxiv.org/abs/2402.
05672.
Qihao Wang, Ziming Cheng, Shuo Zhang, Fan Liu, Rui Xu, Heng Lian, Kunyi Wang, Xiaoming Yu, Jianghao Yin,
Sen Hu, Yue Hu, Shaolei Zhang, Yanbing Liu, Ronghao Chen, and Huacan Wang. MemGovern: Enhancing Code
Agents through Learning from Governed Human Experiences. arXiv preprint arXiv:2601.06789, 2026c. URL
https://arxiv.org/abs/2601.06789.
Shu Wang, Edwin Yu, Oscar Love, Tom Zhang, Tom Wong, Steve Scargall, and Charles Fan. MemMachine: A
Ground-Truth-Preserving Memory System for Personalized AI Agents. arXiv preprint arXiv:2604.04853, 2026d.
URL https://arxiv.org/abs/2604.04853.
WenxuanWang, HaoyuSun, FukuanHou, MingyangSong, WeinanZhang, YuCheng, andYangYang. SubtleMemory:
A Benchmark for Fine-Grained Relational Memory Discrimination in Long-Horizon AI Agents, 2026e. URL
https://arxiv.org/abs/2606.05761.
Y. Wang, D. Ma, and D. Cai. With Greater Text Comes Greater Necessity: Inference-Time Training Helps Long Text
Generation, 2024b. URL https://arxiv.org/abs/2401.11504.
Yihao Wang, Haoran Xu, Renjie Gu, Yixuan Ye, Xinyi Chen, Xinyu Mu, Yuan Gao, Chunxiao Guo, Peng Wei, Jinjie Gu,
Huan Li, Ke Chen, and Lidan Shou. Medmemorybench: Benchmarking agent memory in personalized healthcare,
2026f. URL https://arxiv.org/abs/2605.11814.
Yu Wang, Yifan Gao, Xiusi Chen, Haoming Jiang, Shiyang Li, Jingfeng Yang, Qingyu Yin, Zheng Li, Xian Li, Bing
Yin, Jingbo Shang, and Julian McAuley. MEMORYLLM: Towards Self-Updatable Large Language Models. arXiv
preprint arXiv:2402.04624, 2024c. URL https://arxiv.org/abs/2402.04624.
Yu Wang, Dmitry Krotov, Yuanzhe Hu, Yifan Gao, Wangchunshu Zhou, Julian McAuley, Dan Gutfreund, Rogerio Feris,
and Zexue He. M+: Extending MemoryLLM with Scalable Long-Term Memory. arXiv preprint arXiv:2502.00592,
2025. URL https://arxiv.org/abs/2502.00592.
Zora Zhiruo Wang, Jiayuan Mao, Daniel Fried, and Graham Neubig. Agent Workflow Memory. arXiv preprint
arXiv:2409.07429, 2024d. URL https://arxiv.org/abs/2409.07429.
Di Wu, Hongwei Wang, Wenhao Yu, Yuwei Zhang, Kai-Wei Chang, and Dong Yu. LongMemEval: Benchmarking
Chat Assistants on Long-Term Interactive Memory. arXiv preprint arXiv:2410.10813, 2025. URL https://arxiv.
org/abs/2410.10813.
Menglin Xia, Xuchao Zhang, Shantanu Dixit, Paramaguru Harimurugan, Rujia Wang, Victor Ruhle, Robert Sim,
Chetan Bansal, and Saravan Rajmohan. Memora: A Harmonic Memory Representation Balancing Abstraction and
Specificity. arXiv preprint arXiv:2602.03315, 2026. URL https://arxiv.org/abs/2602.03315v2. Version 2.
Yilin Xiao, Zhehan Zhu, Yujing Zhang, Jin Chen, Zijin Hong, Luyao Zhuang, Qinggang Zhang, Shengyuan Chen,
Xiaocao Ouyang, Lingfei Ren, and Xiao Huang. Zero-Mem: Zero-Token Memory Operations for LLM Agents.
arXiv preprint arXiv:2607.29377, 2026. URL https://arxiv.org/abs/2607.29377.
Wenya Xie, Shengming Zhou, Zelin Li, Pouya Parsa, Shuang Zhou, Xinheng Ding, Chinmay Arvind, Guanchu Wang,
Vladimir Braverman, Ali Payani, Yantao Zheng, and Zirui Liu. DynamicMem: A Long-Horizon Memory Benchmark
in Real-World Settings. arXiv preprint arXiv:2606.22877, 2026. URL https://arxiv.org/abs/2606.22877.
Wujiang Xu, Zujie Liang, Kai Mei, Hang Gao, Juntao Tan, and Yongfeng Zhang. A-MEM: Agentic Memory for LLM
Agents. arXiv preprint arXiv:2502.12110, 2025. URL https://arxiv.org/abs/2502.12110.
Ruiyi Yan, Zhuoyuan Mao, and Yiwen Guo. MemDefrag: Latent Memory Defragmentation for Large Language
Models. arXiv preprint arXiv:2607.05969, 2026. URL https://arxiv.org/abs/2607.05969.
Chengyuan Yang, Zequn Sun, Wei Wei, and Wei Hu. Beyond Static Summarization: Proactive Memory Extraction
for LLM Agents, 2026a. URL https://arxiv.org/abs/2601.04463v2. Version 2.
29

Songlin Yang, Jan Kautz, and Ali Hatamizadeh. Gated Delta Networks: Improving Mamba2 with Delta Rule. arXiv
preprint arXiv:2412.06464, 2025a. URL https://arxiv.org/abs/2412.06464.
Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, and Yoon Kim. Parallelizing Linear Transformers with the Delta
Rule over Sequence Length, 2025b. URL https://arxiv.org/abs/2406.06484.
TianyuYang, SudiptaPaul, VijaySrinivasan, VivekKulkarni, andSrinivasChappidi. TrustMem: LearningTrustworthy
MemoryConsolidationforLLMAgentswithLong-TermMemory,2026b. URLhttps://arxiv.org/abs/2606.25161v1.
Version 1.
Zhilin Yang, Peng Qi, Saizheng Zhang, Yoshua Bengio, William Cohen, Ruslan Salakhutdinov, and Christopher D.
Manning. HotpotQA: A dataset for diverse, explainable multi-hop question answering. In Ellen Riloff, David
Chiang, Julia Hockenmaier, and Jun’ichi Tsujii, editors,Proceedings of the 2018 Conference on Empirical Methods
in Natural Language Processing, pages 2369–2380, Brussels, Belgium, October-November 2018. Association for
Computational Linguistics. doi: 10.18653/v1/D18-1259. URL https://aclanthology.org/D18-1259/.
Rui Ye, Zhongwang Zhang, Kuan Li, Huifeng Yin, Zhengwei Tao, Yida Zhao, Liangcai Su, Liwen Zhang, Zile
Qiao, Xinyu Wang, Pengjun Xie, Fei Huang, Siheng Chen, Jingren Zhou, and Yong Jiang. AgentFold: Long-
Horizon Web Agents with Proactive Context Management. arXiv preprint arXiv:2510.24699, 2025. URL https:
//arxiv.org/abs/2510.24699.
Qiying Yu, Zheng Zhang, Ruofei Zhu, Yufeng Yuan, Xiaochen Zuo, Yu Yue, Weinan Dai, Tiantian Fan, Gaohong
Liu, Lingjun Liu, Xin Liu, Haibin Lin, Zhiqi Lin, Bole Ma, Guangming Sheng, Yuxuan Tong, Chi Zhang, Mofan
Zhang, Wang Zhang, Hang Zhu, Jinhua Zhu, Jiaze Chen, Jiangjie Chen, Chengyi Wang, Hongli Yu, Yuxuan
Song, Xiangpeng Wei, Hao Zhou, Jingjing Liu, Wei-Ying Ma, Ya-Qin Zhang, Lin Yan, Mu Qiao, Yonghui Wu,
and Mingxuan Wang. DAPO: An Open-Source LLM Reinforcement Learning System at Scale. arXiv preprint
arXiv:2503.14476, 2025. URL https://arxiv.org/abs/2503.14476.
Zep Software, Inc. Benchmarks for Agent Memory. Official research report, 2026. URL https://www.getzep.com/
research/. Accessed October 9, 2026.
Guibin Zhang, Muxin Fu, and Shuicheng Yan. MemGen: Weaving Generative Latent Memory for Self-Evolving
Agents. arXiv preprint arXiv:2509.24704, 2025a. URL https://arxiv.org/abs/2509.24704.
Jiadong Zhang and Xiaosong Ma. Memarena: An ego-centric benchmark for on-device agentic personal memory
assistants at scale, 2026. URL https://arxiv.org/abs/2608.02613.
Yanzhao Zhang, Mingxin Li, Dingkun Long, Xin Zhang, Huan Lin, Baosong Yang, Pengjun Xie, An Yang, Dayiheng
Liu, Junyang Lin, Fei Huang, and Jingren Zhou. Qwen3 Embedding: Advancing Text Embedding and Reranking
Through Foundation Models. arXiv preprint arXiv:2506.05176, 2025b. URL https://arxiv.org/abs/2506.05176.
Zeyu Zhang, Ziliang Guo, Yihang Sun, Xichong Zhang, Xixuan Hao, Zehao Lin, Yang Zhang, Xiaoyan Zhao, Tong
Shen, Bo Tang, Zhi-Qin John Xu, Junchi Yan, Haofen Wang, Xu Chen, Feiyu Xiong, Zhiyu Li, and Tat-Seng Chua.
Metis: Memory Foundation Model, 2026. URL https://arxiv.org/abs/2607.26760.
Andrew Zhao, Daniel Huang, Quentin Xu, Matthieu Lin, Yong-Jin Liu, and Gao Huang. ExpeL: LLM Agents Are
Experiential Learners. In Michael J. Wooldridge, Jennifer G. Dy, and Sriraam Natarajan, editors,Thirty-Eighth
AAAI Conference on Artificial Intelligence, AAAI 2024, Thirty-Sixth Conference on Innovative Applications of Artificial
Intelligence, IAAI2024, FourteenthSymposiumonEducationalAdvancesinArtificialIntelligence, EAAI2024, February
20-27, 2024, Vancouver, Canada, pages 19632–19642. AAAI Press, 2024. doi: 10.1609/aaai.v38i17.29936. URL
https://ojs.aaai.org/index.php/AAAI/article/view/29936.
Xinping Zhao, Xinshuo Hu, Zifei Shan, Shouzheng Huang, Yao Zhou, Xin Zhang, Zetian Sun, Zhenyu Liu, Dongfang
Li, Xinyuan Wei, Youcheng Pan, Yang Xiang, Meishan Zhang, Haofen Wang, Jun Yu, Baotian Hu, and Min Zhang.
KaLM-Embedding-V2: Superior Training Techniques and Data Inspire A Versatile Embedding Model. arXiv
preprint arXiv:2506.20923, 2026a. URL https://arxiv.org/abs/2506.20923.
Xinping Zhao, Xinshuo Hu, Jiaxin Xu, Danyu Tang, Xin Zhang, Mengjia Zhou, Yan Zhong, Yao Zhou, Zifei Shan,
Meishan Zhang, Baotian Hu, and Min Zhang. LMEB: Long-horizon Memory Embedding Benchmark. arXiv
preprint arXiv:2603.12572, 2026b. URL https://arxiv.org/abs/2603.12572.
ZichengZhao, XinyangGuo, LuyaoLv, MenghanWang, MingLi, andShuaichengLi. AccurateandEfficientLong-Term
Memory for LLM Agents. arXiv preprint arXiv:2607.16211, 2026c. URL https://arxiv.org/abs/2607.16211.
30

Boyuan Zheng, Michael Y. Fatemi, Xiaolong Jin, Zora Zhiruo Wang, Apurva Gandhi, Yueqi Song, Yu Gu, Jayanth
Srinivasa, Gaowen Liu, Graham Neubig, and Yu Su. SkillWeaver: Web Agents can Self-Improve by Discovering
and Honing Skills. arXiv preprint arXiv:2504.07079, 2025. URL https://arxiv.org/abs/2504.07079.
Zhi Zheng, Ziqiao Meng, Hao Luan, Wei Liu, and Wee Sun Lee. One Token per Multimodal Evidence: Latent Memory
for Resource-Constrained QA. arXiv preprint arXiv:2606.10572, 2026. URL https://arxiv.org/abs/2606.10572.
Junjie Zhou, Ke Mei, Lei Li, Tianyi Wang, Fengyun Rao, and Jing Lyu. WeMM-Embedding: WeChat Multi-Modal
Embedding Technical Report. arXiv preprint arXiv:2608.24053, 2026. URL https://arxiv.org/abs/2608.24053.
Sizhe Zhou and Jiawei Han. A Simple Yet Strong Baseline for Long-Term Conversational Memory of LLM Agents.
arXiv preprint arXiv:2511.17208, 2025. URL https://arxiv.org/abs/2511.17208.
31