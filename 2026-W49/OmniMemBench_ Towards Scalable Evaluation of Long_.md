# OmniMemBench: Towards Scalable Evaluation of Long-Term Omni-Modal Agent Memory

**Authors**: Junhan Shi, Qiyi Wang, Zhenning Shi, Xiongwei Wu, Ming Ma, Baoqi Pei, Yong Jiang, Qing Li, Weigao Sun, Yiran Zhong, Steven Hoi

**Published**: 2026-11-30 16:38:12

**PDF URL**: [https://arxiv.org/pdf/2611.41580v1](https://arxiv.org/pdf/2611.41580v1)

## Abstract
Multimodal agents that interact with users over days or months must remember not only what was said, but also what was shown, heard, and played. Current memory benchmarks offer limited modality coverage and often rely on aggregate scores that conflate retrieval and answer-generation errors. We introduce OmniMemBench, a long-term memory benchmark of multi-session dialogues that interleave images, audio, and video, with 103 characters and 6,655 QAs across eight task types and four context tiers. An anti-leakage pipeline filters out questions that a text-only model can answer from the dialogue alone. Two LLM-judged retrieval metrics, Clue Coverage and Entry Relevance, score the retrieved content rather than entry IDs, so RAG and memory systems can be diagnosed on the same scale. Injecting unrelated distractor sessions scales the context from 128K to 1M tokens while keeping the evidence and answers fixed. We evaluate 13 pipeline configurations and seven full-context models with GLM-5.2 as the judge, and validate its answer and retrieval scores against independent human annotations. The strongest full-context models score highest overall, while simple retrieval remains better at single-hop fact lookup. Converting media to captions works better than indexing raw media in all four methods that support both, yet case studies show that captions can drop perceptual details, raw-media retrieval can miss the required entry, and the QA model can misread correctly retrieved media. Retrieving more entries improves QA, whereas a larger model for memory construction brings no consistent gain. OmniMemBench provides a common testbed for studying how multimodal agents retain, retrieve, and use past information. The evaluation code (https://github.com/jshmshijh/OmniMemBench) and benchmark dataset (https://huggingface.co/datasets/jshmsjh/OmniMemBench) are publicly available.

## Full Text


<!-- PDF content starts -->

OmniMemBench: Towards Scalable Evaluation
of Long-Term Omni-Modal Agent Memory
Junhan Shi1,‡Qiyi Wang3,2Zhenning Shi1Xiongwei Wu2
Ming Ma5,2Baoqi Pei2Yong Jiang1,4Qing Li4
Weigao Sun2,†Yiran Zhong2,†Steven Hoi2
1Tsinghua University2Tongyi Lab, Alibaba Group
3Nanjing University4Peng Cheng Laboratory
5School of Future Technology, University of Chinese Academy of Sciences
Abstract
Multimodal agents that interact with users over days or months must remember
not only what was said, but also what was shown, heard, and played. Current
memory benchmarks offer limited modality coverage and often rely on aggre-
gate scores that conflate retrieval and answer-generation errors. We introduce
OmniMemBench, a long-term memory benchmark of multi-session dialogues that
interleave images, audio, and video, with 103 characters and 6,655 QAs across
eight task types and four context tiers. An anti-leakage pipeline filters out ques-
tions that a text-only model can answer from the dialogue alone. Two LLM-judged
retrieval metrics, Clue Coverage and Entry Relevance, score the retrieved content
rather than entry IDs, so RAG and memory systems can be diagnosed on the same
scale. Injecting unrelated distractor sessions scales the context from 128K to 1M
tokens while keeping the evidence and answers fixed. We evaluate 13 pipeline
configurations and seven full-context models with GLM-5.2 as the judge, and val-
idate its answer and retrieval scores against independent human annotations. The
strongest full-context models score highest overall, while simple retrieval remains
better at single-hop fact lookup. Converting media to captions works better than
indexing raw media in all four methods that support both, yet case studies show
that captions can drop perceptual details, raw-media retrieval can miss the required
entry, and the QA model can misread correctly retrieved media. Retrieving more
entries improves QA, whereas a larger model for memory construction brings no
consistent gain. OmniMemBench provides a common testbed for studying how
multimodal agents retain, retrieve, and use past information. The evaluation code
and benchmark dataset are publicly available.
1 Introduction
Multimodal agents operating in real-world settings must maintain memory across extended interac-
tions. Users share photographs, voice messages, and video clips that may be referenced, compared,
or updated in future conversations spanning days or months. Long-term memory lets an agent recall
what was discussed, what was shown, and what has changed across these conversations.
Several lines of work address this problem: RAG-based methods [Lewis et al., 2020] index con-
versation history for on-demand retrieval; cognitive-inspired systems [Park et al., 2023, Packer
†Corresponding authors.
‡Work done during internship at Tongyi Lab, Alibaba Group.
40th Conference on Neural Information Processing Systems (NeurIPS 2026). Track on Evaluations and Datasets.
arXiv:2611.41580v1  [cs.AI]  30 Nov 2026

et al., 2023] compress and reorganize information into structured memory entries; memory frame-
works [Chhikara et al., 2025, Xu et al., 2025b] offer plug-in long-term memory layers; and recent
long-context models attempt to process entire interaction histories directly. However, few bench-
marks evaluate these approaches on a common footing, especially when the interactions are multi-
modal. Existing benchmarks leave three gaps (Table 1):
Gap 1: Incomplete modality coverage without verified media dependence.None of these
benchmarks covers image, audio, and video together: LongMemEval [Wu et al., 2025] and
BEAM [Tavakoli et al., 2025] are text-only; Mem-Gallery [Bei et al., 2026] adds images but lacks
audio and video; ATM-Bench [Mei et al., 2026] covers images, videos, and emails but omits audio
and operates outside conversational settings. In addition, few verify that the questions cannot be
answered from the surrounding text alone.
Gap 2: No cross-paradigm failure diagnosis.Memory benchmarks mainly score final answers.
When they also evaluate retrieval, they match the retrieved items against annotated evidence IDs [Ma-
harana et al., 2024, Bei et al., 2026, Mei et al., 2026]. This works when retrieved items keep the
IDs of the original dialogue, as RAG chunks do, but not when memory methods rewrite or merge
information into new entries. Retrieval quality is therefore hard to compare across paradigms, and a
low QA score does not reveal whether a system failed at storage, retrieval, or reasoning.
Gap 3: Limited scalability evaluation, especially for multimodal settings.Real agent interac-
tions grow continuously over time. While LongMemEval [Wu et al., 2025] and BEAM [Tavakoli
et al., 2025] support context scaling in text-only settings, multimodal memory benchmarks offer
limited controlled scalability evaluation. Holding evidence fixed while adding distractors tests how
a system handles a growing history, beyond its performance at a single context length.
Our Approach.OmniMemBench addresses each of these gaps. ForGap 1, it covers image
(49.9%), audio (39.6%), and video (10.5%), and an anti-leakage pipeline filters out questions whose
answers can be largely inferred from the text alone. ForGap 2, two LLM-judged metrics score
the retrieved content instead of entry IDs: Clue Coverage measures whether the evidence needed
for an answer appears among the retrieved entries, and Entry Relevance measures how much of
the retrieved content is relevant to the question. Both apply equally to RAG and memory methods,
and together with QA scores and case studies they help identify where information is lost along
the pipeline. ForGap 3, content-isolated distractor injection produces four context tiers (128K–1M
tokens), with evidence content held constant across tiers. The benchmark comprises 103 characters
with 2,719 QAs at the base 128K tier, scaling to 6,655 QAs across all four tiers, constructed from
diverse source datasets through a hierarchical pipeline. The same data can also be given directly to
long-context multimodal models, so all paradigms are compared on identical inputs.
Key Findings.We evaluate 13 pipeline configurations of long-context, RAG, and memory meth-
ods, together with seven full-context models. Our main findings are as follows:
•The strongest full-context models lead overall, while retrieval wins on precise lookups.On
the Omni track, Gemini-3.1-Pro scores 0.750 overall, ahead of the RAG and memory baselines,
but NaiveRAG scores higher on single-hop questions (0.980 vs. 0.816; Table 4).
•Simple retrieval outperforms the tested memory systems.In the main comparison, NaiveRAG
reaches 0.606, compared with 0.520 for the strongest memory method, AUGUSTUS. The gap is
largest on multi-hop and knowledge-update questions.
•Captions work better than raw media in current pipelines, but both routes have failure
modes.Caption mode scores higher than raw mode in all four methods that support both. Case
studies illustrate three failure types: captions drop perceptual details, raw-media retrieval returns
topically similar but wrong entries, and the QA model can misread media that was correctly re-
trieved.
•Retrieving more helps, while a larger store model does not consistently help.QA improves
as the number of retrieved entries grows from 5 to 20, and Clue Coverage is positively associated
with QA across methods. Replacing the 35B store backbone with a 122B model changes overall
scores by at most 0.016 in the tested configurations.
Contributions. (1)We introduce OmniMemBench, which to our knowledge is the first omni-
modal memory benchmark in multi-session conversational settings. It covers image, audio, and
video, applies systematic anti-leakage checks, and includes eight complementary task types.(2)We
2

Table 1: Comparison with existing memory benchmarks.Modalities: T = Text, I = Image, A =
Audio, V = Video.MM Irr.: systematic checks that perceptually grounded QAs require multimodal
input (“—” = text-only, not applicable). OmniMemBench reports the 128K base tier and all four
tiers (128K–1M) separately.
Benchmark Modalities #QAs #Types Sess. Scaling Evidence MM Irr.
MemoryAgentBench [Hu et al., 2026] T 2,071 4✓ ✗ ✗—
LongMemEval [Wu et al., 2025] T 500 7✓ ✓ ✓—
BEAM [Tavakoli et al., 2025] T 2,000 10✓ ✓ ✓—
ATM-Bench [Mei et al., 2026] T+I+V 1,038 —✗ ✗ ✓ ✗
LoCoMo [Maharana et al., 2024] T+I 7,512 5✓ ✗ ✓ ✗
Mem-Gallery [Bei et al., 2026] T+I 1,711 9✓ ✗ ✓ ✓
Ours(128K)T+I+A+V2,719 8✓ ✓ ✓ ✓
Ours(all tiers)T+I+A+V6,655 8✓ ✓ ✓ ✓
propose two content-based retrieval metrics, Clue Coverage and Entry Relevance, validate them
against independent human annotations, and compare them with ID-based retrieval metrics.(3)We
provide a scalable evaluation framework that tests memory systems and long-context models on
identical data across four context tiers (128K–1M).(4)We empirically compare memory, RAG,
and full-context approaches, analyzing media representation, retrieval depth, backbone choice, and
context growth.
2 Related Work
2.1 Long-term Memory Benchmarks
Several benchmarks evaluate conversational memory, but none simultaneously provides omni-modal
coverage, evidence traceability, context scaling, and systematic checks of multimodal dependence
(Table 1).
LoCoMo [Maharana et al., 2024] tests five reasoning types over multi-session dialogues with images,
but its questions can largely be answered without the images [Bei et al., 2026]. LongMemEval [Wu
et al., 2025] and BEAM [Tavakoli et al., 2025] introduce evidence tracing and context scaling for
text-only memory, with BEAM scaling up to 10M tokens across ten task types. Mem-Gallery [Bei
et al., 2026] constructs questions that require visual evidence, but covers only images and does not
scale context length. ATM-Bench [Mei et al., 2026] spans images, videos, and emails over∼4
years of personal data, but omits audio, operates outside conversational settings, and does not verify
multimodal irreplaceability. MemoryAgentBench [Hu et al., 2026] evaluates memory competencies
through incremental interactions, but is text-only. Other recent benchmarks target different aspects:
MemBench [Tan et al., 2025] introduces efficiency and capacity metrics, Mem2ActBench [Shen
et al., 2026] evaluates proactive memory-to-action grounding, and M3-Bench [Long et al., 2025]
tests memory-based reasoning over audio-visual streams; these are either text-only or outside multi-
session conversational settings. Unlike single-context multimodal benchmarks [Fu et al., 2025, Li
et al., 2024b, Yue et al., 2024a] that evaluate perception and reasoning within the current input,
OmniMemBench targetsmemory: storing, retrieving, and reasoning over multimodal information
encountered across temporally separated sessions.
2.2 Agent Memory Methods
Memory methods span several paradigms:long-contextapproaches feed entire histories to extended-
window models [Gemini Team, 2024];RAG-basedmethods index and retrieve conversation
chunks [Lewis et al., 2020], with multimodal extensions via modality-aware routing [Yeo et al.,
2025];structured memorymethods organize information into semantic tags [Jain et al., 2025],
entity-centric graphs [Fisher, 2025], or temporal knowledge graphs [Rasmussen et al., 2025]; and
cognitive-inspiredmethods implement observation–reflection loops [Park et al., 2023], OS-style
memory management [Packer et al., 2023], or verbal self-critique [Shinn et al., 2023]. Associative
retrieval frameworks such as HippoRAG [Gutiérrez et al., 2024] use knowledge graphs with person-
alized PageRank for multi-hop memory recall. Memory frameworks such as Mem0 [Chhikara et al.,
3

Benchmark Construction
1
Data Sourcing
Source datasets
Detailed
captions
Work
Life
Health
Entertainment
Social
Knowledge
Creation
2
Scenario Planning
Persona card
Event graph
Session
skeleton
3
QA Generation
Input
Raw
perception
S3
S9
S14
Q
avg. 3.96 hops · 3.39 sessions
Evidence chain
Best-of-N
selection
4
Dialogue Generation
Nice! Looks great.
rejected
The purple flagpole in your photo...
No perceptual leakage
5
Tier Assembly
Evidence
fixed
128K
256K
512K
1M
Evidence
Other sessions
6
Quality Assurance
Generated QAs
Consistency
Grounding
Leakage
Uniqueness
Human
48.6%
retention rate
103 characters · 2,719 QAs (128K tier)
128K / 256K / 512K / 1M
Evaluation Framework
Memory
Dialogue-by-dialogue
Memory store
Retrieve
RAG
Chunk & embed
Vector index
Retrieve top-K
Long-Context
Concatenate all sessions
Omni track
VL track
Audio to cap.
Full-context LLM
QA backbone
Response
Response
QA Score
1
0.5
0
 LLM-as-Judge · 3-Tier
SUM: Nugget-Based
Retrieval Quality
CC
Clue Coverage
ER
Entry Relevance
Cross-Paradigm Comparable
Task types
SH
MH
TR
CR
ADV
REF
UPD
SUM
Memory / RAG / Long-Context Methods · Omni + VL Tracks
Figure 1: OmniMemBench construction pipeline and evaluation framework.Top: Six-stage con-
struction from data sourcing to quality assurance.Bottom: Unified evaluation framework for mem-
ory, RAG, and long-context paradigms with QA scoring (three levels for non-SUM tasks; nugget cov-
erage for SUM) and cross-paradigm retrieval quality metrics (Clue Coverage and Entry Relevance).
2025] and A-Mem [Xu et al., 2025b] offer plug-in memory layers. These methods are usually eval-
uated on different data with different metrics, almost always in text-only settings. OmniMemBench
provides a common multimodal testbed for these paradigms.
3 OmniMemBench
3.1 Overview
OmniMemBench measures how well a system answers questions that depend on earlier sessions,
which requires retaining information, reasoning about time, and tracking how facts change. RAG
and structured memory are treated as two ways of providing this capability. QA scores reflect
the whole pipeline, including perception and reasoning, while Clue Coverage and Entry Relevance
(CC/ER; §3.3) evaluate the retrieved content directly.
Benchmark at a Glance.OmniMemBench comprises 103 characters, each with a distinct persona
and a complete conversation history averaging 39.9 sessions and 400.0 dialogue turns. Eight task
types (Table 6) span from precise extraction to global synthesis. Four context tiers (128K, 256K,
512K, 1M tokens) are constructed via distractor session injection: the 128K tier covers all 103
characters (2,719 QAs), while the 256K–1M tiers use a 51-character subset (1,312 QAs each) whose
type and modality distributions closely match the full set, yielding 6,655 QAs in total. Figure 4
illustrates the data structure and task types.
3.2 Construction Pipeline
The benchmark is constructed through a hierarchical pipeline with six stages (Figure 1). We high-
light key design decisions below; full details are in Appendix B.
3.2.1 Data Sourcing & Scenario Planning
We source multimodal content from 10 publicly available datasets spanning image [Plummer et al.,
2017, Yue et al., 2024b], audio [Sakshi et al., 2024], and video [Li et al., 2024a] domains, as well as
cross-modal benchmarks [Li et al., 2024b]. We use real media rather than generated media because
4

details such as the visual content of a photograph, the timbre of an audio clip, or the motion in a video
are hard to reproduce faithfully with text-conditioned generation. For each character, we generate a
persona profile, an event graph capturing life events and their temporal/causal relationships, and a
session skeleton that schedules when each multimodal file naturally enters the conversation.
3.2.2 QA Generation
The generation model receives the raw media files and their captions and constructs evidence chains
that follow the event graph. Chains typically span multiple sessions and modalities, so answering
requires cross-session reasoning grounded in multimodal content. We generate multiple candidates
per question and select the version that maximizes difficulty while maintaining evidence closure—
every hop in the chain must be verifiable from the conversation history.
3.2.3 Dialogue Generation & Anti-Leakage
Sessions are generated as natural multi-turn dialogues, with evidence embedded in the conversa-
tional flow. The central design constraint isanti-leakage: dialogue text must not reveal perceptual
information from multimodal files. For example, when a user shares an image, the assistant must not
describe its visual content in the reply. Without this constraint, a text-only system could answer mul-
timodal questions by extracting leaked descriptions—a failure mode that recent work has found to
be common in multimodal benchmarks, where models achieve high scores from textual cues without
any image input [Asadi et al., 2026].
We enforce anti-leakage by separating what a media file contains from how the dialogue refers to
it. Each multimodal file is associated with: (1) acaption, a full perceptual description that the
generation pipeline uses to plan dialogues and questions but never writes into the dialogue; (2) a
context hint, a non-perceptual cue that lets the dialogue and the question refer to the file without
describing it (e.g., “check out this photo from the hiking trip”); and (3) aquestionabout perceptual
details recorded in the caption but absent from the dialogue, so that answering it requires the media.
SUM questions do not follow this per-file scheme: they are written after the dialogues are complete,
draw on many sessions, and are scored against atomic reference nuggets, so part of their content can
be recovered from the dialogue text. Appendix B.8 tests how well the mechanism works by having
four text-only models answer the questions with all media removed, and reports SUM separately.
3.2.4 Context Scaling via Distractor Injection
We scale context from 128K to 1M tokens by injecting distractor sessions around fixed evidence ses-
sions. Distractors retain the character’s persona and speaking style, while the character’s event graph
and questions are given to the generator as forbidden content, constraining distractors to unrelated
events that neither supply answer evidence nor contradict established facts. This holds the intended
evidence and answers constant as context grows. The token share of evidence-bearing dialogues
falls from 57.7% to 8.9%. Appendix B.10 provides tier statistics.
3.2.5 Quality Assurance
We apply multi-stage auditing: (1) consistency check verifies that the evidence chain logically sup-
ports the reference answer and that reasoning steps require no information outside the evidence; (2)
grounding check confirms that every planned evidence hop is actually embedded in the generated
dialogue and that the reference answer is not directly stated in dialogue text; (3) leakage filter tests
each QA with a text-only model on media-removed dialogue, removing answerable candidates to
reduce textual shortcuts on perceptually grounded tasks; (4) uniqueness check verifies that the an-
swer is deterministic given the evidence, filtering out QAs with multiple plausible answers; and (5)
human review by the author team for clarity, factual correctness, and edge cases that automated
stages may miss. From an initial pool of∼5,600 candidates from the 128K tier, 2,719 QAs survive
all stages (48.6% retention rate). Full details are in Appendix B.6.
3.3 Evaluation Protocol
QA Evaluation.We use GLM-5.2 as the LLM judge [Zheng et al., 2023] at temperature 0. Seven
non-SUM types receive 1 (correct), 0.5 (partially correct), or 0 (incorrect). SUM uses nugget-based
5

evaluation [V oorhees, 2004]: each question has fixed reference nuggets shared across systems, and
its score is the fraction covered by the answer. Overall is the mean over valid questions, including
SUM. Prompts and aggregation details are in Appendix D.
Retrieval Quality Evaluation.To enable cross-paradigm diagnosis, we propose two LLM-judged
retrieval metrics that operate oncontentrather than entry IDs, making them applicable to both RAG
(with retrievable chunks) and memory systems (with restructured entries):
•Clue Coverage (CC): For each ground-truth clue required to answer the question, the judge as-
sesses whether it is covered by any retrieved entry. CC measures recall at the clue level.
•Entry Relevance (ER): For each retrieved entry, the judge assesses whether it is relevant to the
question. ER measures precision at the entry level.
Metric Validation.Two non-author annotators independently scored 650 answer items: human–
human weighted agreement isκ w=0.889, and GLM–human agreement isκ w=0.902. Separate clue
and entry annotations yield GLM–humanκ=0.753for CC and0.787for ER. Agreement with ID-
based IR metrics varies by evaluation set (Appendix D.4), so CC/ER complement these metrics
rather than replace them. Full human-validation results are in Appendix D.5.
4 Experiments
4.1 Experimental Setup
Evaluated Methods.We evaluate nine methods spanning three paradigms:Long-context(Slid-
ingWindow),RAG(NaiveRAG, MultimodalRAG, UniversalRAG [Yeo et al., 2025]), andMemory
(GenerativeAgents [Park et al., 2023], NeuralGraph [Fisher, 2025], AUGUSTUS [Jain et al., 2025],
AMem [Xu et al., 2025b], Mem0 [Chhikara et al., 2025]). The four methods with native multimodal
support (MultimodalRAG, UniversalRAG, NeuralGraph, AUGUSTUS) are each tested incaption
(media converted to text) andraw(media indexed with multimodal embeddings) modes, yielding
9 + 4 = 13configurations. Full method descriptions are in Appendix C.
Default Configuration.Unless stated otherwise, methods that use an LLM during memorization
use Qwen3.5-35B-A3B [Yang et al., 2025] as the store backbone, and all methods answer with
Gemini-3-Flash as the QA backbone. Each query retrievesK=10entries, experiments run on the
128K tier (103 characters, 2,719 QAs), and GLM-5.2 is the judge. Comparisons across backbones
and context tiers use, for each method, the questions with valid results in every compared setting
(Appendix D.2).
Research Questions.We organize the experiments around five research questions:
•RQ1:How do long-context, RAG, and memory methods compare on multimodal memory tasks?
•RQ2:How does the way media is processed (caption vs. raw) affect multimodal methods?
•RQ3:How do retrieval quantity and quality affect QA performance?
•RQ4:How robust are methods as the context grows from 128K to 1M tokens?
•RQ5:How do methods trade off accuracy against computational cost?
4.2 Main Results (RQ1 & RQ2)
Table 2 presents results across 13 configurations and eight task types.
The best RAG method outperforms the best memory method overall (RQ1).NaiveRAG
(0.606) exceeds the strongest memory method, AUGUSTUS-caption (0.520), by 0.086, and
MultimodalRAG-caption is close behind at 0.603. The two leading RAG methods score above 0.97
on single-hop (SH) questions, and the best memory system comes close (0.959 for AUGUSTUS-
caption), but these two methods are much stronger on multi-hop (MH) and knowledge-update
(UPD) questions: NaiveRAG reaches 0.566 and 0.419 on these types, compared with 0.336 and
0.254 for AUGUSTUS-caption. Task-level scores also show why a single task type can mislead.
SlidingWindow, which keeps only the most recent 32K tokens, scores 0.958 on answer refusal
(REF) but only 0.078 on SH and 0.015 on UPD; since refusing is the correct response to REF
6

Table 2: Main results under GLM-5.2 at 128K (103 characters; 2,719 benchmark QAs).c: cap-
tion;r: raw. Overall includes SUM. Best displayed scores are bold. Aggregation details are in
Appendix D.2.
Method Paradigm SH MH TR CR ADV REF UPD SUM Overall
NaiveRAGcRAG.976 .566.536 .670.939.488 .419 .210.606
MM-RAGcRAG .971 .559.548 .675.937 .439 .428 .202 .603
UniversalRAGcRAG .944 .289 .467 .450 .867 .794.479 .211.528
AUGUSTUScMemory .959 .336 .519 .587 .922 .536 .254 .162 .520
MM-RAGrRAG .706 .309 .481 .576 .882 .530 .246 .192 .476
UniversalRAGrRAG .722 .243 .437 .438 .808 .797 .370 .201 .466
AUGUSTUSrMemory .723 .294 .468 .539 .852 .620 .228 .153 .464
NeuralGraphcMemory .946 .230 .396 .481 .876 .642 .153 .126 .452
AMemcMemory .751 .225 .404 .550 .886 .539 .169 .158 .438
NeuralGraphrMemory .649 .163 .388 .418 .767 .700 .088 .123 .376
Mem0cMemory .175 .098 .414 .345 .573 .767 .062 .071 .273
Gen.AgentscMemory .178 .019 .181 .269 .863 .930 .049 .041 .259
SlidingWincLong-ctx .078 .010 .128 .176 .761.958.015 .025 .210
0.4
0.5
0.6
0.7
5
10
15
20
QA score
0.6
0.7
0.8
5
10
15
20
Clue coverage
0.2
0.4
0.6
5
10
15
20
Entry relevance
NaiveRAG cap.
MM-RAG cap.
AUGUSTUS cap.
MM-RAG raw
AUGUSTUS raw
AMem cap.
Figure 2: Retrieval depth for six configurations. QA uses each method’s common questions across
K=5,10,15,20; CC/ER use valid retrieval judgments at eachK. Larger retrieved sets improve QA
and coverage while reducing entry relevance.
questions, a system that retains little can still score well on them. Several configurations exceed 0.9
on adversarial (ADV) questions, whereas summarization (SUM) remains hard: no pipeline covers
more than 0.211 of the reference nuggets.
Caption mode consistently outperforms raw mode (RQ2).Converting media to captions before
storage yields higher overall scores than indexing the raw media in all four methods that support both
modes: AUGUSTUS +0.057, MultimodalRAG +0.127, UniversalRAG +0.063, and NeuralGraph
+0.076. The largest gaps appear on SH questions (0.222 to 0.297), which require finding one specific
piece of evidence, suggesting that raw-media retrieval struggles with precise matching. Raw mode
scores higher only on REF. Section 4.6 examines concrete failure cases.
4.3 Retrieval Analysis (RQ3)
Effect of RetrievalK.Retrieving more entries helps every tested configuration: QA rises mono-
tonically fromK=5to20for all six configurations, each measured on its common question set (Fig-
ure 2). The two caption-mode RAG methods benefit most, with NaiveRAG and MultimodalRAG-
caption each gaining about 0.157, compared with 0.057 for AUGUSTUS-caption. Larger retrieved
sets raise CC but lower ER: more of the needed evidence is retrieved, along with more irrelevant
entries. Most of the QA gain occurs betweenK=5and10, so we useK=10as the default; all four
settings are reported in Appendix E.1.
Coverage and Relevance Provide Different Diagnostics.Table 3 compares retrieval quality with
QA atK=10. Across the seven configurations, CC is positively associated with QA (Spearman
7

Table 3: Retrieval quality and QA atK=10. CC measures clue coverage; ER measures entry rele-
vance. Neither alone determines answer quality.
Method Paradigm CC ER QA
NaiveRAGcRAG .769 .342 .606
MM-RAGcRAG .767 .343 .603
AUGUSTUScMemory .668 .417 .520
MM-RAGrRAG .718 .328 .476
AUGUSTUSrMemory .637 .409 .464
AMemcMemory .701 .451 .438
Mem0cMemory .517 .303 .273
0.2
0.3
0.4
0.5
0.6
128K
256K
512K
1M
Context scaling
QA score
NaiveRAG cap.
MM-RAG cap.
AUGUSTUS cap.
AUGUSTUS raw
Mem0 cap.
SlidingWin cap.
Time per scenario
0.1
1
10
100
1000
Seconds (log scale)
AMem cap.
Mem0 cap.
 AUGUSTUS raw
AUGUSTUS cap.
UniversalRAG raw
UniversalRAG cap.
 MM-RAG raw
NeuralGraph raw
NaiveRAG cap.
Gen.Agents cap.
MM-RAG cap.
NeuralGraph cap.
SlidingWin cap.
Store
QA
Figure 3:Left: Context scaling on the 51-character subset, using each method’s common valid
questions across all four tiers.Right: Store and QA time per scenario at 128K (log scale).
NaiveRAG combines the highest pipeline score (0.606) with 221s per scenario.
ρ=0.821), whereas ER is not (ρ=0.036), so coverage tracks answer quality more closely than rele-
vance does. AMem, for example, has higher ER than NaiveRAG (0.451 vs. 0.342) but much lower
QA (0.438 vs. 0.606). Coverage alone does not determine QA either: AMem’s coverage is 0.068
below NaiveRAG’s, yet its QA is 0.168 lower, and coverage varies widely among memory methods,
from 0.517 for Mem0 to 0.701 for AMem. Answer quality also depends on whether the retrieved
entries keep the details a question needs and on how the QA model uses them, so aggregate scores
alone cannot show where a given pipeline fails. The case studies in §4.6 examine individual failures.
4.4 Context Scaling (RQ4)
Figure 3 (left) tracks six configurations from 128K to 1M tokens, each on its common question
set. The two caption-mode RAG methods keep the highest scores at every tier and lose only 0.017
(NaiveRAG) and 0.016 (MultimodalRAG) from 128K to 1M. AUGUSTUS-caption drops by 0.033
and Mem0 by 0.022, while AUGUSTUS-raw is nearly flat (−0.004) and SlidingWindow even rises
by 0.030. A flat curve does not make a method strong, however: AUGUSTUS-raw and SlidingWin-
dow both stay well below the RAG methods at every tier.
4.5 Efficiency (RQ5)
Figure 3 (right) shows the wall-clock time per scenario, split into memorization (store) and question
answering. NaiveRAG obtains the highest pipeline score (0.606) in 221s per scenario. AMem takes
4,548s, of which 4,380s is spent on memorization, and Mem0 spends 1,948s on memorization; both
then answer the questions in about 170s. Higher cost therefore does not bring higher accuracy here:
the two most expensive methods both score below NaiveRAG. The full timing breakdown and per-
tier store times are in Appendix E.5.
8

Table 4: Omni track at 128K (57 characters; 1,453 benchmark QAs). Full-context models receive
original media; RAG/memory baselines use captions. GLM-5.2 judges all rows. Best displayed
scores are bold.
Model / method Paradigm SH MH TR CR ADV REF UPD SUM Overall
Gemini-3.1-Pro Long-ctx .816.767 .753 .828.907 .552.607 .642 .750
Gemini-3-Flash Long-ctx .784 .721 .670 .796 .902 .435 .555 .560 .698
Qwen3.5-Omni-Plus Long-ctx .698 .329 .469 .611 .644 .342 .229 .506 .473
Qwen3.5-Omni-Flash Long-ctx .555 .244 .469 .361 .850 .312 .137 .317 .400
NaiveRAGcRAG.980.576 .523 .680.945.481 .310 .205 .594
AUGUSTUScMemory .968 .344 .513 .553 .934.597.187 .152 .511
4.6 Discussion: Where Multimodal Information Is Lost
The quantitative results and the case studies in Appendix F point to several places where the tested
pipelines lose multimodal information.
Caption Route: Memorization-Time Information Loss.A retrieved memory is useful only if it
still contains the detail that a question asks about. Captions turn media into text before storage, and
they may keep a coarse description while dropping the detail that a later question needs. In Case 1,
the stored audio captions describe the music as blues-style, but they omit the reggae-fusion rhythm
and the male vocalist required by the reference answer. Because memorization happens before any
question is asked, a system must decide what to keep without knowing which details will matter later.
A larger store backbone does not consistently help in the tested configurations (Appendix D.6).
Raw Route: Retrieval-Time Alignment Failure.Keeping the original media avoids this loss, but
retrieval then depends on matching a text query against media embeddings. Raw mode scores lower
than caption mode in all four paired methods, by 0.081 on average. In Case 2, raw-mode retrieval
returns entries about reverb rules, such as rejecting heavy reverb, and the required audio entry falls
out of the top-K, whereas caption-based retrieval finds it. Even correctly retrieved media can be
misread: in Case 3, the required image reaches the QA model, which describes the purple flagpole
as grey. The three cases thus fail at different stages: memorization, retrieval, and answering.
5 OmniMemBench as a Long-Context Benchmark
OmniMemBench can also be used as an omni-modal long-context benchmark: all sessions are con-
catenated into the model input, so long-context models and memory pipelines are compared on
the same data. We evaluate Gemini-3.1-Pro, Gemini-3-Flash [Google DeepMind, 2026], Qwen3.5-
Omni-Plus, and Qwen3.5-Omni-Flash [Qwen Team, 2026] on the 128K tier (1,453 QAs).1The
Omni trackpreserves all original media; theVL trackconverts audio to captions for models without
native audio support.
The strongest full-context models lead overall.Gemini-3.1-Pro scores 0.750, ahead of
NaiveRAG (0.594) and AUGUSTUS (0.511) on this track. Its advantage over NaiveRAG is largest
on SUM (0.642 vs. 0.205) and UPD (0.607 vs. 0.310), both of which draw on information spread
across many sessions. Full-context access alone does not guarantee higher scores: both Qwen Omni
models trail NaiveRAG overall.
RAG/Memory excel at precise retrieval.On SH, NaiveRAG (0.980) and AUGUSTUS (0.968)
surpass Gemini-3.1-Pro (0.816). Targeted search thus remains effective for factual lookup even
where the strongest full-context models lead overall, which suggests combining selective retrieval
with broad context access.
VL track.The VL track replaces audio with captions for models without native audio support;
results for six models, including Kimi-K2.5 [Kimi Team, 2026], are in Appendix E.6. Besides this
1The Gemini API limits the number of video files per request. We evaluate all characters satisfying this constraint.
9

change in input, the VL track scores non-SUM answers against expanded reference answers, so its
scores are not directly comparable with those of the Omni track.
6 Conclusion
We introduced OmniMemBench, an omni-modal memory benchmark with evidence-traceable tasks
and four context tiers (128K–1M). Evaluation of 13 pipeline configurations and seven full-context
models shows complementary strengths: the strongest full-context models lead overall, while tar-
geted retrieval excels at single-hop extraction. Content-based retrieval diagnostics and case studies
expose failures in retaining, retrieving, and interpreting multimodal information. Future systems
may benefit from compact indices that keep access to the original media, together with stronger
answer generation.
Limitations.Our dialogues are synthetic: this allows controlled evaluation, but it remains to be
tested how well the results carry over to real long-term interactions. Scores reflect end-to-end per-
formance on long-term memory tasks, which combine retaining, retrieving, and reasoning over past
multimodal information, rather than an isolated measure of memory ability. Gemini models gener-
ate the dialogues and questions, and the Gemini systems score highest; a subset regenerated with
GPT-5.5 preserves the paradigm ranking (Appendix B.7), but this does not fully rule out model-
family bias. Human validation of the judge covers sampled outputs rather than all responses (Ap-
pendix D.5). Contexts stop at 1M tokens, video accounts for only 10.5% of the media, and the Omni
track includes only models that natively accept audio, image, and video at 128K tokens. Finally, the
leakage filter uses a single text-only model and may remove some valid questions whose answers
happen to be guessable from text; text-only models from four families also score low on the core
task types once the media are removed (Appendix B.8).
AI Use Statement
LLMs serve three roles in this work. In construction, Gemini models generate persona profiles, event
graphs, dialogues, and QA candidates under the structural constraints described in §3.2; all outputs
undergo the five-stage audit pipeline (§B.6) with final review by the author team. GLM-5.2 serves as
the answer and retrieval judge (§3.3), and Gemini-3-Flash / Gemini-3.1-Pro serve as QA backbones
(§4.1). Additional generators and judges are identified in Appendices B.7 and D.5. LLMs also
assisted with language polishing and editorial organization of the manuscript. All technical content,
experimental design, and scientific claims are the work of the authors.
Acknowledgments and Disclosure of Funding
We thank Huihui Ling and Haoxiang Zhang for their careful annotation in the human validation
studies. This work was carried out during the first author’s internship at Tongyi Lab, Alibaba Group.
The authors declare no competing interests.
References
Mohammad Asadi, Jack W. O’Sullivan, Fang Cao, Tahoura Nedaee, Kamyar Rajabalifardi, Fei-Fei
Li, Ehsan Adeli, and Euan Ashley. MIRAGE: The illusion of visual understanding.arXiv preprint
arXiv:2603.21687, 2026.
Yuanchen Bei, Tianxin Wei, Xuying Ning, Yanjun Zhao, Zhining Liu, Xiao Lin, Yada Zhu, Hendrik
Hamann, Jingrui He, and Hanghang Tong. Mem-gallery: Benchmarking multimodal long-term
conversational memory for MLLM agents.arXiv preprint arXiv:2601.03515, 2026.
Prateek Chhikara, Dev Khant, Saket Aryan, Taranjeet Singh, and Deshraj Yadav. Mem0: Building
production-ready AI agents with scalable long-term memory.arXiv preprint arXiv:2504.19413,
2025.
Matthew Fisher. Neural graph memory: A structured approach to long-term memory in multimodal
agents. Zenodo preprint, 2025. URLhttps://doi.org/10.5281/zenodo.16809331.
10

Chaoyou Fu, Yuhan Dai, Yongdong Luo, Lei Li, Shuhuai Ren, Renrui Zhang, Zihan Wang, Chenyu
Zhou, Yunhang Shen, Mengdan Zhang, et al. Video-MME: The first-ever comprehensive eval-
uation benchmark of multi-modal LLMs in video analysis. InProceedings of the IEEE/CVF
Conference on Computer Vision and Pattern Recognition (CVPR), 2025.
Gemini Team. Gemini: A family of highly capable multimodal models.arXiv preprint
arXiv:2312.11805, 2024.
Google DeepMind. Gemini 3.1 pro model card, 2026. URLhttps://deepmind.google/models/
model-cards/gemini-3-1-pro/.
Bernal Jiménez Gutiérrez, Yiheng Shu, Yu Gu, Michihiro Yasunaga, and Yu Su. HippoRAG: Neu-
robiologically inspired long-term memory for large language models. InAdvances in Neural
Information Processing Systems, volume 37, pages 59532–59569, 2024.
Yuanzhe Hu, Yu Wang, and Julian McAuley. Evaluating memory in LLM agents via incremental
multi-turn interactions. InInternational Conference on Learning Representations (ICLR), 2026.
Jitesh Jain et al. AUGUSTUS: An LLM-driven multimodal agent system with contextualized user
memory.arXiv preprint arXiv:2510.15261, 2025.
Kimi Team. Kimi K2.5: Visual agentic intelligence.arXiv preprint arXiv:2602.02276, 2026.
Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal,
Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, Sebastian Riedel, and Douwe
Kiela. Retrieval-augmented generation for knowledge-intensive NLP tasks. InAdvances in Neural
Information Processing Systems (NeurIPS), 2020.
Kunchang Li, Yali Wang, Yinan He, Yizhuo Li, Yi Wang, Yi Liu, Zun Wang, Jilan Xu, Guo Chen,
Ping Luo, Limin Wang, and Yu Qiao. MVBench: A comprehensive multi-modal video under-
standing benchmark. InProceedings of the IEEE/CVF Conference on Computer Vision and Pat-
tern Recognition, pages 22195–22206, 2024a.
Yizhi Li, Ge Zhang, Yinghao Ma, Ruibin Yuan, Kang Zhu, Hangyu Guo, Yiming Liang, Jiaheng
Liu, Jian Yang, Siwei Wu, et al. OmniBench: Towards the future of universal omni-language
models.arXiv preprint arXiv:2409.15272, 2024b.
Lin Long, Yichen He, Wentao Ye, Yiyuan Pan, Yuan Lin, Hang Li, Junbo Zhao, and Wei Li. See-
ing, listening, remembering, and reasoning: A multimodal agent with long-term memory.arXiv
preprint arXiv:2508.09736, 2025.
Adyasha Maharana, Dong-Ho Lee, Sergey Tulyakov, Mohit Bansal, Francesco Barbieri, and Yuwei
Fang. Evaluating very long-term conversational memory of LLM agents.arXiv preprint
arXiv:2402.17753, 2024.
Ahmed Masry, Do Long, Jia Qing Tan, Shafiq Joty, and Enamul Hoque. ChartQA: A benchmark for
question answering about charts with visual and logical reasoning. InFindings of the Association
for Computational Linguistics: ACL 2022, pages 2263–2279, 2022.
Jingbiao Mei, Jinghong Chen, Guangyu Yang, Xinyu Hou, Margaret Li, and Bill Byrne. According
to me: Long-term personalized referential memory QA.arXiv preprint arXiv:2603.01990, 2026.
Jan Melechovsky, Zixun Guo, Deepanway Ghosal, Navonil Majumder, Dorien Herremans, and Sou-
janya Poria. Mustango: Toward controllable text-to-music generation. InProceedings of the
2024 Conference of the North American Chapter of the Association for Computational Linguis-
tics (NAACL), pages 8286–8309, 2024.
Charles Packer, Sarah Wooders, Kevin Lin, Vivian Fang, Shishir G. Patil, Ion Stoica, and Joseph E.
Gonzalez. MemGPT: Towards LLMs as operating systems.arXiv preprint arXiv:2310.08560,
2023.
Vassil Panayotov, Guoguo Chen, Daniel Povey, and Sanjeev Khudanpur. LibriSpeech: An ASR
corpus based on public domain audio books. In2015 IEEE International Conference on Acoustics,
Speech and Signal Processing (ICASSP), pages 5206–5210, 2015.
11

Joon Sung Park, Joseph C. O’Brien, Carrie J. Cai, Meredith Ringel Morris, Percy Liang, and
Michael S. Bernstein. Generative agents: Interactive simulacra of human behavior. InProceed-
ings of the 36th Annual ACM Symposium on User Interface Software and Technology (UIST),
2023.
Karol J. Piczak. ESC: Dataset for environmental sound classification. InProceedings of the 23rd
ACM International Conference on Multimedia, pages 1015–1018, 2015.
Bryan A. Plummer, Liwei Wang, Chris M. Cervantes, Juan C. Caicedo, Julia Hockenmaier, and
Svetlana Lazebnik. Flickr30k entities: Collecting region-to-phrase correspondences for richer
image-to-sentence models.International Journal of Computer Vision, 123(1):74–93, 2017.
Qwen Team. Qwen3.5-omni technical report.arXiv preprint arXiv:2604.15804, 2026.
Preston Rasmussen, Pavlo Paliychuk, Travis Beauvais, Jack Ryan, and Daniel Chalef. Zep: A tem-
poral knowledge graph architecture for agent memory.arXiv preprint arXiv:2501.13956, 2025.
S Sakshi, Utkarsh Tyagi, Sonal Kumar, Ashish Seth, Ramaneswaran Selvakumar, Oriol Nieto, Ra-
mani Duraiswami, Sreyan Ghosh, and Dinesh Manocha. MMAU: A massive multi-task audio
understanding and reasoning benchmark.arXiv preprint arXiv:2410.19168, 2024.
Yiting Shen, Kun Li, Wei Zhou, and Songlin Hu. Mem2actbench: A benchmark for evaluating long-
term memory utilization in task-oriented autonomous agents.arXiv preprint arXiv:2601.19935,
2026.
Noah Shinn, Federico Cassano, Ashwin Gopinath, Karthik Narasimhan, and Shunyu Yao. Reflexion:
Language agents with verbal reinforcement learning.Advances in Neural Information Processing
Systems, 36:8634–8652, 2023.
Haoran Tan, Zeyu Zhang, Chen Ma, Xu Chen, Quanyu Dai, and Zhenhua Dong. Membench: To-
wards more comprehensive evaluation on the memory of LLM-based agents. InFindings of the
Association for Computational Linguistics: ACL 2025, pages 19336–19352, 2025.
Mohammad Tavakoli et al. Beyond a million tokens: Benchmarking and enhancing long-term mem-
ory in LLMs.arXiv preprint arXiv:2510.27246, 2025.
Ellen M. V oorhees. Overview of the TREC 2003 question answering track. InProceedings of the
Twelfth Text REtrieval Conference (TREC 2003). NIST, 2004.
Di Wu, Hongwei Wang, Wenhao Yu, Yuwei Zhang, Kai-Wei Chang, and Dong Yu. LongMemEval:
Benchmarking chat assistants on long-term interactive memory. InInternational Conference on
Learning Representations (ICLR), 2025.
Mengyao Xu, Wenfei Zhou, Yauhen Babakhin, Gabriel Moreira, Ronay Ak, Radek Osmulski,
Bo Liu, Even Oldridge, and Benedikt Schifferer. Omni-Embed-Nemotron: A unified multimodal
retrieval model for text, image, audio, and video.arXiv preprint arXiv:2510.03458, 2025a.
Wujiang Xu, Zujie Liang, Kai Mei, Hang Gao, Juntao Tan, and Yongfeng Zhang. A-MEM: Agentic
memory for LLM agents.arXiv preprint arXiv:2502.12110, 2025b.
An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, et al.
Qwen3 technical report.arXiv preprint arXiv:2505.09388, 2025.
Woongyeong Yeo, Kangsan Kim, Soyeong Jeong, Jinheon Baek, and Sung Ju Hwang. Universal-
RAG: Retrieval-augmented generation over corpora of diverse modalities and granularities.arXiv
preprint arXiv:2504.20734, 2025.
Xiang Yue, Yuansheng Ni, Kai Zhang, Tianyu Zheng, Ruoqi Liu, Ge Zhang, Samuel Stevens,
Dongfu Jiang, Weiming Ren, Yuxuan Sun, et al. MMMU: A massive multi-discipline multi-
modal understanding and reasoning benchmark for expert AGI. InProceedings of the IEEE/CVF
Conference on Computer Vision and Pattern Recognition, 2024a.
12

Xiang Yue, Tianyu Zheng, Yuansheng Ni, Yubo Wang, Kai Zhang, Shengbang Tong, Yuxuan Sun,
Botao Yu, Ge Zhang, Huan Sun, Yu Su, Wenhu Chen, and Graham Neubig. MMMU-Pro: A more
robust multi-discipline multimodal understanding benchmark.arXiv preprint arXiv:2409.02813,
2024b.
Zeyu Zhang, Quanyu Dai, Xu Chen, Rui Li, Zhongyang Li, and Zhenhua Dong. MemEngine:
A unified and modular library for developing advanced memory of LLM-based agents.arXiv
preprint arXiv:2505.02099, 2025.
Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Siyuan Zhuang, Zhanghao Wu, Yonghao Zhuang,
Zi Lin, Zhuohan Li, Dacheng Li, Eric P. Xing, Hao Zhang, Joseph E. Gonzalez, and Ion Stoica.
Judging LLM-as-a-judge with MT-Bench and chatbot arena. InAdvances in Neural Information
Processing Systems, volume 36, 2023.
13

A Problem Definition
We formalize the evaluation pipeline as a two-phase protocol operating over multi-session dialogues
with interleaved multimodal media.
Notation.LetC={S 1, S2, . . . , S N}denote the conversation history of a character, where each
sessionS i={(u 1, a1), . . . ,(u Ti, aTi)}consists of user–assistant turn pairs. A subset of turns
contain multimodal media attachmentsm∈ M, where eachmis an image, audio clip, or video file.
The full media set across all sessions isM={m 1, m2, . . . , m L}.
Memorization Phase.A memory systemΦprocesses the conversation history incrementally. At
each sessionS i, the system updates its internal memory state:
Ki= Φ(K i−1, Si,Mi),(1)
whereK idenotes the memory state after processing sessioni, andM i⊆ Mis the set of media
files appearing inS i. The memorization phase has no access to future queries, so the system must
decide what to store without knowing what will be asked.
For text-only methods operating incaptionmode, each media filemis first converted to a textual
description cap(m)before ingestion. For multimodal methods inrawmode, the original media is
preserved as embeddings alongside any textual content.
QA Phase.Given a queryqand the final memory stateK N, the system first retrieves a relevant
subset:
Rq=Retrieve(K N, q, K),(2)
whereKis the number of retrieved entries. The system then generates an answer:
ˆy=LLM QA(q,R q).(3)
For long-context models, the retrieval step is bypassed: the entire conversationC(with all media) is
concatenated and fed directly as input alongsideq.
Evaluation.Each queryqis paired with a reference answery∗and an evidence chainE q=
{e1, . . . , e H}specifying the dialogue turns and media files required to derive the answer. The QA
score is computed by an LLM judge:
Score(q) =Judge(ˆy, y∗, q)∈ {0,0.5,1}, q /∈SUM.(4)
For SUM-type questions, the dataset provides fixed atomic reference nuggets{n 1, . . . , n J}, and the
score is the fraction of nuggets covered (see §D).
Capability scope.The task types probe complementary uses of historical information: UPD asks
for changing entity states, TR for temporal relationships, MH for evidence integration, and SUM for
cross-session synthesis. The evidence chains span an average of 3.39 sessions per question. RAG,
structured memory, and full-context access are alternative ways to make that history available, so
RAG results compare one way of implementing memory with others rather than determine whether
a task is a memory task.
B Construction Details
B.1 Data Sources
OmniMemBench draws multimodal content from diverse established research datasets spanning
three modalities, totaling 6,987 media files. All sources are widely used benchmarks in their re-
spective communities: MMAU [Sakshi et al., 2024] and OmniBench [Li et al., 2024b] for audio and
cross-modal understanding, MVBench [Li et al., 2024a] for video comprehension, Flickr30K [Plum-
mer et al., 2017] for image captioning, MMMU [Yue et al., 2024a], MMMU-Pro [Yue et al., 2024b],
and ChartQA [Masry et al., 2022] for domain-specific visual reasoning, and LibriSpeech [Panayotov
et al., 2015], MusicBench [Melechovsky et al., 2024, released with Mustango], and ESC-50 [Piczak,
2015] for speech, music, and environmental sound respectively. Sourcing from established bench-
marks rather than web-crawled content provides media files with known content and annotations,
which helps construct evidence chains with unambiguous ground-truth answers.
14

Figure 4: OmniMemBench data structure.Left: Multi-session dialogue history with interleaved
multimodal media (image, audio, video). Evidence sessions are annotated; distractor sessions pro-
vide content-isolated padding for context scaling.Right: Evidence-traceable QA with multi-hop
reasoning chains spanning multiple sessions and modalities. Eight task types range from single-hop
extraction to global summarization.
B.2 Overall Statistics
Table 5 summarizes the benchmark at the 128K tier. The benchmark contains 103 characters, each
with an average of 39.9 sessions and 400.0 turns. Multimodal media appears in 20.6% of turns
(audio 9.9%, image 9.4%, video 2.4%). The evidence chains average 3.96 hops (5.0 excluding SUM
and SH), spanning an average of 3.39 sessions per question. 95.6% of non-SUM questions involve
exactly one multimodal file.
Table 5: Overall benchmark statistics (128K tier, 103 characters). Chain statistics are averaged over
all 2,719 QAs.
Statistic Value
Characters 103
Total sessions 4,106
Avg. sessions per character 39.9
Total turns 41,198
Avg. turns per character 400.0
Turns with media 8,487 (20.6%)
Total QAs 2,719
Avg. QAs per character 26.4
Evidence media files (unique within character) 2,533
Avg. evidence hops per QA 3.96
Avg. evidence sessions per QA 3.39
Task types 8
Context tiers 4 (128K / 256K / 512K / 1M)
B.3 Type Assignment
Each non-SUM QA is assigned one of seven task types via an LLM-based fitness scoring procedure;
SUM questions are generated separately after the dialogues are complete. For each candidate QA,
the generation model reads the captions of its multimodal items and the relations among them, and
returns its three best-fitting types, each with a fitness score on a 1–5 scale. We then apply greedy
15

Table 6: Eight task types in OmniMemBench. QA counts are for the 128K tier (103 characters).
Type Name #QA Description
SH Single-Hop 315 Retrieve a single fact directly from memory.
MH Multi-Hop 547 Integrate multiple pieces of information to reason.
TR Temporal Reasoning 375 Reason over temporal relationships across sessions.
CR Causal Reasoning 323 Trace cause-effect chains grounded in memory.
ADV Adversarial 347 Identify and reject questions with false premises.
REF Answer Refusal 165 Refuse to answer when evidence is insufficient.
UPD Knowledge Update 340 Track state changes of entities over time.
SUM Summarization 307 Synthesize information across multiple sessions.
allocation: QAs are sorted by their top fitness score and assigned to the highest-scoring type, subject
to per-character quotas of 15% of the candidates for each of MH, TR, CR, ADV , UPD, and REF and
10% for SH, with any rounding remainder assigned to MH. If that type has reached its quota, the QA
takes its next-best type; if all three have, it takes the type with the most remaining quota. This keeps
the task types balanced while following each QA’s best-fitting types. Later quality filtering changes
the final shares (Table 6).
The detailed task types are as follows:
B.4 Three-Tier Information Control
The anti-leakage mechanism operates on three levels of information for each multimodal file:
•Caption: A detailed perceptual description of the media content (e.g., “The image shows a curved
stone arch bridge over a river, with moss-covered stones and a mountain backdrop”). Captions are
used internally during QA generation and dialogue planning but areneversurfaced in dialogue
text.
•Context Hint: A non-perceptual contextual cue embedded in dialogue (e.g., “Check out this photo
from the hiking trip last weekend!”). Context hints establish when and why the media was shared
but do not reveal what it contains.
•Question: Probes perceptual details accessible only from the original media (e.g., “What type of
bridge structure is visible in the hiking trip photo?”).
During dialogue generation, the generation model receives the caption for planning purposes but is
instructed to produce assistant responses that acknowledge the media without describing its content.
The multimodal leakage filter (§B.6) verifies this constraint post-hoc, and Appendix B.8 tests the
mechanism with all media removed.
B.5 SUM Generation
SUM-type questions are generated in two stages after all dialogues are complete:
1.Question generation: The model reviews the full dialogue history for a character and generates
summarization questions that require synthesizing information across multiple sessions.
2.Nugget annotation: Each reference answer is decomposed into 6–10 atomic semantic units, each
representing one independently verifiable claim. These nuggets and their source dialogue rounds
are fixed in the dataset before system evaluation and shared across methods. During evaluation,
the judge labels each nugget as covered or not covered by the predicted answer; the question
score is the fraction covered.
B.6 Quality Assurance Pipeline
From an initial pool of∼5,600 candidate QAs, five audit stages progressively filter to 2,719 (48.6%
retention). Each stage targets a distinct failure mode:
1.Consistency check: An LLM receives the question, reference answer, and the full evidence
chain, then verifies three conditions: (a) the evidence chain logically supports the answer, (b) the
reasoning steps are valid and do not require information outside the evidence, and (c) the question
16

is unambiguous. QAs failing any condition are discarded. This stage primarily removes questions
with broken reasoning chains or answers that do not follow from the evidence.
2.Grounding check: For each evidence hop in the chain, we verify that the corresponding infor-
mation actually appears in the generated dialogue (not just in the planning metadata). We also
check that the reference answer is not directly stated in the dialogue text, which would let a
model answer without reasoning over the evidence. This stage catches cases where the dialogue
generation model failed to embed a planned evidence hop, or inadvertently leaked the answer.
3.Leakage filter: A text-only model (with all media files removed) attempts to answer each QA
using only the dialogue text. QAs that the text-only model answers correctly are filtered out, as
they can be answered without the media. The media-removed check in Table 8 measures residual
text-only answerability after construction.
4.Uniqueness check: An LLM checks whether the answer is deterministic given the evidence—
i.e., whether there exists a plausible alternative answer that is also consistent with the evidence
chain. QAs with ambiguous or multiple valid answers are removed.
5.Manual review: Two authors conducted two audit rounds covering all 6,655 tier-specific QA
instances. Each round combined automated screening with manual inspection of flagged items.
Approximately 70 dialogue entries were revised; no QAs were removed at this stage. The pre-
ceding automated stages had already filtered 51.4% of base-tier candidates.
B.7 Generator Robustness
To test whether the results depend on the generator, we rebuilt 10 characters with GPT-5.5 in place
of Gemini, producing 397 QAs; the characters were selected before the GPT-generated data were
inspected. Table 7 reports five systems on this subset under GLM-5.2, and Kimi-K2.5 yields the
same ordering. As in the main benchmark, the two Gemini long-context systems lead NaiveRAG
and AUGUSTUS, and Qwen3.5-Omni-Plus ranks last. Because the RAG and memory baselines also
answer with Gemini-3-Flash, any familiarity with Gemini-generated text is shared by these systems
as well.
Table 7: Generator robustness on 397 QAs generated with GPT-5.5. Scores use GLM-5.2 and the
0–1 scale.
System Approach Score
Gemini-3-Flash Long-context .5698
Gemini-3.1-Pro Long-context .5284
NaiveRAG-caption RAG .4666
AUGUSTUS-caption Structured memory .4285
Qwen3.5-Omni-Plus Long-context .2845
B.8 Multi-Model Media-Removed Check
Table 8 removes all media from the dialogues and has models from four families answer from the
text alone, with GLM-5.2 scoring every row. On Core-5, the mean over SH, MH, TR, CR, and UPD,
Gemini-3.1-Pro drops from .754 with media to .122 without, and the four text-only models score
.122–.208, so these task types depend substantially on the media.
Table 8: Media-removed evaluation under GLM-5.2. Except for the first row, models receive dia-
logue text without media. Core-5 is the macro-average of SH/MH/TR/CR/UPD.
Model / input SH MH TR CR UPD REF ADV SUM Core-5
Gemini-3.1-Pro / media .816 .767 .753 .828 .607 .552 .907 .642 .754
Gemini-3.1-Pro / text .034 .066 .220 .237 .052 .870 .538 .585 .122
Qwen3.7-Max / text .052 .059 .339 .388 .052 .883 .639 .595 .178
GPT-5.5 / text .147 .078 .378 .393 .044 .916 .301 .634 .208
GLM-5.2 / text .043 .045 .293 .311 .038 .909 .601 .605 .146
17

REF, ADV , and SUM are left out of Core-5 because text-only answers can earn credit on them
without recovering media content: REF rewards refusing when evidence is missing, SUM also draws
on the dialogue text, and ADV credits rejecting a false premise.
B.9 Evidence Placement and Video Coverage
For the 10,455 clue turns of the 2,412 non-SUM QAs at 128K, the relative position of turntin an
n-turn session,(t−1)/(n−1), falls in the first third for 30.7%, the middle third for 35.7%, and the
last third for 33.6%. The relative position of the clue session in the character history,i/(N−1)for
sessioni= 0, . . . , N−1(0=earliest, 1=latest), averages .31 for MH, .36 for CR, .45 for TR, and .46
for UPD. Clue placement therefore follows no fixed within-session template, and session positions
differ by task type.
The non-SUM video-evidence subset contains 265 QAs. Their evidence chains have a median length
of 5 hops, the same as for audio and image, with mean lengths of 4.95, 4.38, and 4.49 hops respec-
tively. In our token accounting, a video item averages 6,881 tokens, compared with 343 for audio
and 485 for image, so within the 128K budget more video means fewer sessions.
Artifact availability.The dataset and evaluation resources are available through the public re-
leases:
Code:https://github.com/jshmshijh/OmniMemBench.
Data:https://huggingface.co/datasets/jshmsjh/OmniMemBench. The dataset release in-
cludes Croissant metadata and a Responsible AI datasheet. The code release includes the construc-
tion pipeline with its prompt templates, the evaluation pipeline, leakage filtering, judge scoring, and
baseline implementations.
B.10 Context Tier Statistics
Table 9 summarizes the statistics across the four context tiers. The 128K tier uses all 103 characters;
higher tiers use a 51-character subset and are constructed by injecting content-isolated distractor
sessions, progressively reducing evidence density from 57.7% to 8.9%.
Table 9: Context tier statistics. The 128K tier uses all 103 characters; the 256K–1M tiers use a 51-
character subset whose type and modality distributions closely match the full set. Evidence sessions
remain fixed across all tiers; higher tiers are filled by injecting content-isolated distractor sessions.
Tier Characters Avg Tokens Evidence % QAs
128K 103 138K 57.7% 2,719
256K 51 234K 36.4% 1,312
512K 51 468K 18.2% 1,312
1M 51 959K 8.9% 1,312
C Method Details
We evaluate nine methods spanning three paradigms. The four methods with native multimodal
(MM) support are each tested in caption and raw modes, yielding9 + 4 = 13configurations. Our
pipeline implementations build on the Mem-Gallery codebase [Bei et al., 2026], which extends
MemEngine [Zhang et al., 2025]. Embedding-based retrieval uses Omni-Embed-Nemotron-3B [Xu
et al., 2025a].
C.1 Long-Context Baseline
•SlidingWindow (32K).Truncates the conversation history to the most recent 32K tokens. This
baseline tests whether a recency-only strategy can cover sufficient evidence. It serves as a ref-
erence point for memory systems: a method that scores below it gains less from its memory
mechanism than from simply keeping the most recent context.
18

C.2 RAG Methods
•NaiveRAG.Converts all dialogue turns (with media captioned to text) into text chunks, embeds
them, and retrieves the top-Kmost similar chunks given a query. The retrieved chunks are con-
catenated as context for the QA backbone. This is the simplest RAG baseline with no multimodal-
specific design.
•MultimodalRAG.Extends NaiveRAG with a multimodal embedding model that encodes both
text and media into a shared vector space. In caption mode, media is converted to text before
embedding; in raw mode, original media files are embedded directly alongside text. Retrieval and
generation follow the same pipeline as NaiveRAG.
•UniversalRAG[Yeo et al., 2025]. A modality- and granularity-aware RAG framework that first
predicts the target modality and appropriate granularity for each query, then performs targeted
retrieval within the predicted corpus. This routing mechanism aims to reduce modality bias and
retrieval noise compared to flat retrieval over a unified index.
C.3 Memory Methods
•GenerativeAgents[Park et al., 2023]. Inspired by the cognitive architecture of generative agents,
this method maintains a stream of observations extracted from dialogue turns, periodically syn-
thesizes higher-level reflections from accumulated observations, and retrieves relevant memories
using a combination of recency, importance, and relevance scoring.
•NeuralGraph[Fisher, 2025]. Builds a graph-structured episodic memory where nodes represent
conversation segments enriched with modality-specific embeddings and temporal metadata. Re-
trieval operates via graph traversal rather than flat vector similarity, enabling associative, temporal,
and cross-modal recall. Supports both caption and raw modes for multimodal content.
•AUGUSTUS[Jain et al., 2025]. A cognition-inspired multimodal memory system that organizes
information into recall memory (raw conversation history) and hierarchical contextual memory
(semantic concepts linked to multimodal context). It abstracts user interactions into semantic tags
and retrieves information through concept-driven search, supporting both caption and raw modes.
•AMem[Xu et al., 2025b]. An agentic memory system that organizes experiences as structured
atomic notes inspired by the Zettelkasten method. Each note contains rich contextual descriptions,
and new memories autonomously establish links to related past memories, enabling a dynamically
evolving memory network.
•Mem0[Chhikara et al., 2025]. Extracts structured memory entries from each dialogue session
through intensive LLM-based processing. The resulting entries are compact: they keep key facts
but drop contextual details. Retrieval operates over these extracted entries.
D Evaluation Details
D.1 QA Evaluation
We use GLM-5.2 at temperature 0 for QA and retrieval judgments. The released evaluation pipeline
uses concise reference answers for the seven non-SUM task types and the following three-level
scoring rubric (Appendix G.3):
•Score 1 (Correct): The answer is accurate and contains all key information required by the refer-
ence.
•Score 0.5 (Partial): The answer captures the main concept but misses important details, or is
partially correct.
•Score 0 (Incorrect): The answer contradicts the reference, is factually wrong, or fails to address
the question.
For SUM-type questions, we use theJfixed reference nuggets provided with each question (6≤
J≤10){n 1, . . . , n J}, each representing one independently verifiable claim. The judge evaluates
each nugget independently for presence in the predicted answer, and the score is Score SUM(q) =
1
JPJ
j=1⊮[njis covered].
19

D.2 Aggregation and Comparison Sets
Overall is a question-level micro-average over all valid responses, including SUM: each question
contributes one score irrespective of its task type or number of nuggets. Task columns average
within the corresponding type. Missing source responses or invalid judge outputs are excluded from
the denominator rather than imputed as zero. The main and track tables use all valid responses in
each configuration.
Within-method backbone, retrieval-depth, and context-tier QA comparisons use the intersection of
questions with valid scores at every compared setting. A question is matched by character, question
identifier, and QA index. Context scaling restricts all tiers, including 128K, to the same 51 charac-
ters. Each method has a fixed denominator within a paired comparison; methods may have slightly
different denominators. The backbone and context-scaling tables report these counts. The per-type
context table instead reports all valid responses at each tier and is identified accordingly.
VL-track scores in Table 22 use expanded reference answers for non-SUM tasks; SUM uses the
same fixed nuggets.
CC/ER average per-question rates over valid retrieval judgments at each setting. Empty retrieved
sets or empty clue sets are outside this calculation; for the main retrieval set this excludes 23 Mem0
questions. Consequently, retrieval and QA means need not have identical denominators. Retrieval
correlations below identify their observation unit explicitly.
D.3 Retrieval Quality Evaluation
We propose two LLM-based metrics that enable cross-paradigm retrieval evaluation—applicable
to both RAG methods (which return document chunks) and memory methods (which return com-
pressed/restructured entries) without requiring ID-level alignment with ground-truth evidence.
Clue Coverage (CC).For each QA, the evidence chain defines a set of clues{c 1, . . . , c H}(the
atomic information units needed to answer). CC measures whether the retrieved entries collectively
cover these clues:
CC(q) =1
HHX
h=1Judgecover(ch,Rq),(5)
where Judgecover(ch,Rq)∈ {0,1}indicates whether cluec his semantically present in the retrieved
setR q, as determined by an LLM judge.
Entry Relevance (ER).ER measures the fraction of retrieved entries that are relevant to the query:
ER(q) =1
|Rq||Rq|X
k=1Judgerel(rk, q,{c 1, . . . , c H}),(6)
where Judgerel(rk, q,{c h})∈ {0,1}indicates whether entryr kcontains information relevant to any
clue.
CC evaluates recall (“did we find what we need?”) while ER evaluates precision (“is what we found
useful?”).
D.4 Comparison with ID-Based Retrieval Metrics
We compute P@Kand R@Kfrom the overlap between retrieved entry IDs and annotated evi-
dence IDs. Table 10 separates three sets. The six-configuration metric-validation set contains
GenerativeAgents, NeuralGraph (caption/raw), SlidingWindow, and UniversalRAG (caption/raw).
The seven-configuration main retrieval set contains NaiveRAG, MultimodalRAG (caption/raw), AU-
GUSTUS (caption/raw), AMem, and Mem0. The third set pools those 13 configurations atK=10
with six configurations at each ofK=5,15,20, yielding 31 method–depth points.
CC–R@Kand ER–P@Kboth reach Spearmanρ= 1.000on the six-configuration validation set,
but are .786 and .214 on the main retrieval set. Across all 31 points they are .701 and .653. At
the response-record level, the main retrieval set has 18,973 records with correlations .623 and .582;
20

Table 10: Spearman correlations with ID-based retrieval metrics. Rows use different configuration
sets, andncounts method/configuration means rather than questions.
SetnCC–R@KER–P@K
Metric-validation set 6 1.000 1.000
Main retrieval set 7 .786 .214
Methods and retrieval depths 31 .701 .653
the metric-validation set has 16,300 records with correlations .952 and .971. Records from differ-
ent methods can refer to the same question, so the records are not independent samples. Content
judgments and ID overlap diverge when memory entries paraphrase or merge evidence, because ID
overlap then misses content that is still present.
D.5 Human Validation and Cross-Judge Comparison
We validate the GLM-5.2 judge against independent human annotation and compare it with five
additional judges. QA responses, SUM nuggets, and CC/ER clue and entry judgments are different
annotation units, so each study is reported separately.
QA response scoring.Two annotators independent of the author team independently scored 650
response items spanning seven non-SUM task types and four systems: Gemini-3.1-Pro, NaiveRAG-
caption, AUGUSTUS-caption, and AUGUSTUS-raw. Human–human agreement isκ w=.889,
with 92.6% exact agreement and Pearsonr=.913. Against the human reference, GLM-5.2 reaches
κw=.902and 91.8% exact agreement on these 650 items; Kimi-K2.5 reachesκ w=.788and
83.4%. Table 11 gives the results by task.
Table 11: QA validation by task on 650 response items. Human, Kimi, and GLM are mean scores;
Agr. is exact agreement with the human reference. GLM denotes GLM-5.2. ALL aggregates the
650 items.
TasknHuman Kimi Agr. (Kimi) GLM Agr. (GLM)
SH 96 .914 .922 97.9% .917 96.9%
MH 88 .506 .477 86.4% .511 93.2%
TR 100 .593 .535 87.0% .580 98.0%
CR 112 .603 .621 88.4% .634 92.9%
REF 92 .660 .620 87.0% .560 78.3%
ADV 94 .910 .580 61.7% .915 97.9%
UPD 68 .408 .331 70.6% .287 82.4%
ALL 650 .666 .596 83.4% .645 91.8%
Cross-judge comparison.Table 12 compares six judges on the 488 items that all six scored, a
subset of the 650 items above. Under human annotation, system scores are Gemini-3.1-Pro .773,
NaiveRAG .660, AUGUSTUS-caption .641, and AUGUSTUS-raw .590, so the Gemini system still
leads and AUGUSTUS-caption still scores above AUGUSTUS-raw.
Table 12: Agreement with the human reference on the common 488-item subset. GLM-5.2 is the
benchmark judge; five additional judges provide a comparison on the same response items.
Judge WeightedκExact agreement Pearsonr
Kimi-K2.5 .781 86.3% .813
GLM-5.2 .918 92.6% .953
GPT-5.5 .900 90.8% .954
DeepSeek-V4-Pro .907 91.8% .945
Claude Opus 4.8 .905 92.2% .937
Qwen3.7-Max .911 92.2% .948
21

Clue Coverage and Entry Relevance.One non-author annotator evaluated 400 QAs across three
methods (NaiveRAG-caption, AUGUSTUS-caption, and AUGUSTUS-raw), producing 6,090 bi-
nary clue judgments and 10,133 binary entry judgments. Table 13 compares these annotations with
GLM-5.2. Human and GLM method orderings agree: for CC, NaiveRAG>AUGUSTUS-caption
>AUGUSTUS-raw; for ER, AUGUSTUS-caption>AUGUSTUS-raw>NaiveRAG. This annota-
tor came from the same pool as the QA study, whose human–human agreement (κ w=.889) serves
as the reference.
Table 13: GLM-5.2 agreement with one independent human annotator for retrieval judgments.
Counts refer to clue/entry decisions, not distinct QA pairs.
Metric Binary judgments Cohen’sκExact agreement
Clue Coverage 6,090 .753 87.7%
Entry Relevance 10,133 .787 90.0%
SUM nugget coverage.Two non-author annotators assessed 1,828 nugget decisions from 50 QAs
across four systems. Human–human exact agreement is 83.3%. Among the 1,523 decisions on
which both annotators agree, GLM-5.2 agrees with their label on 98.1%. The human system ordering
is Gemini-3.1-Pro>NaiveRAG>AUGUSTUS-caption>AUGUSTUS-raw; GLM preserves this
ordering, with the two AUGUSTUS variants nearly tied.
Reproducibility.Evaluator runs use temperature 0. Because API-served models can change over
time, we report the model identifiers, prompts, and scoring configuration used for every result.
D.6 Backbone Ablation
Table 14 compares a store-backbone change (Qwen3.5-35B-A3B to 122B-A10B, with QA=Flash)
and a QA-backbone change (Gemini-3-Flash to Gemini-3.1-Pro, with store=35B). The larger store
backbone yields mixed, small changes, while the Pro QA backbone scores lower for every configu-
ration in this comparison.
Store backbone.On common questions, changes range from−.016 to +.006, with no consistent
gain from the 122B model. Embedding-based pipelines such as NaiveRAG do not call the store
LLM at all, so their small differences reflect run-to-run variation rather than storage. These results
concern the tested store procedures and the 35B/122B pair.
QA backbone.Holding stored and retrieved content fixed, switching from Gemini-3-Flash to
Gemini-3.1-Pro decreases Overall in all 13 configurations, by .008–.099. We use Qwen3.5-35B-
A3B + Gemini-3-Flash as the default configuration throughout the pipeline experiments.
E Extended Experimental Results
E.1 K-Sensitivity Analysis
Table 15 reports QA score, Clue Coverage (CC), and Entry Relevance (ER) for six configurations
supporting all four retrieval depths.
On fixed question intersections, QA improves monotonically for all six configurations. FromK=5
to20, NaiveRAG and MultimodalRAG caption each gain about .157, AUGUSTUS caption gains
.057, AUGUSTUS raw gains .060, AMem gains .093, and MultimodalRAG raw gains .111. Across
the same depth range, CC rises and ER falls, showing that additional retrieved entries can improve
coverage despite lower average relevance.
E.2 Retrieval-QA Correlation
Table 16 relates retrieval means to QA means atK=10. Across seven configurations, Spearman
correlation is .821 for CC–QA and .036 for ER–QA. Exact two-sided permutation tests over all
7!rank permutations givep=.034andp=.963, respectively. With only seven configurations,
22

Table 14: Backbone comparisons on common valid questions (n) within each method. Store com-
parisons hold QA=Flash fixed; QA comparisons hold store=35B fixed.∆is the second score minus
the first.
Store backbone: 35B vs. 122B
Methodn35B 122B∆
NaiveRAGc2719 .606 .605−.001
MM-RAGc2716 .604 .604 +.000
UniversalRAGc2716 .528 .533 +.005
AUGUSTUSc2711 .521 .505−.016
MM-RAGr2717 .476 .477 +.001
UniversalRAGr2713 .466 .472 +.006
AUGUSTUSr2686 .464 .454−.010
NeuralGraphc2719 .452 .451−.001
NeuralGraphr2717 .376 .372−.004
Mem0c2718 .273 .264−.009
Gen.Agentsc2718 .259 .259 +.000
SlidingWinc2719 .210 .202−.007QA backbone: Flash vs. Pro
MethodnFlash Pro∆
NaiveRAGc2719 .606 .579−.027
MM-RAGc2719 .603 .574−.030
UniversalRAGc2717 .528 .507−.021
AUGUSTUSc2715 .520 .471−.049
MM-RAGr2717 .476 .428−.048
UniversalRAGr2714 .466 .457−.008
AUGUSTUSr2687 .464 .408−.056
NeuralGraphc2719 .452 .398−.054
AMemc2719 .438 .358−.080
NeuralGraphr2719 .376 .297−.080
Mem0c2718 .273 .174−.099
Gen.Agentsc2718 .259 .179−.079
SlidingWinc2719 .210 .136−.074
Table 15: Retrieval-depth comparison. Each triplet is QA / CC / ER. QA uses a fixed question
intersection across all fourKvalues; CC/ER use valid retrieval judgments at eachK.
MethodK=5K=10K=15K=20
QA CC ER QA CC ER QA CC ER QA CC ER
NaiveRAGc.506 .680 .539 .606 .769 .342 .643 .798 .246 .663 .822 .193
MM-RAGc.513 .685 .539 .604 .767 .343 .642 .801 .246 .670 .824 .193
AUGUSTUSc.480 .623 .510 .521 .668 .417 .525 .674 .399 .537 .680 .390
MM-RAGr.411 .631 .522 .476 .718 .328 .503 .754 .237 .523 .774 .184
AUGUSTUSr.413 .590 .504 .464 .637 .409 .470 .649 .394 .474 .662 .389
AMemc.387 .586 .612 .438 .701 .451 .473 .746 .348 .480 .774 .284
this correlation describes a trend rather than an established effect. High entry relevance also does
not mean that the retrieved set contains everything needed to answer, since retrieved entries can be
relevant yet incomplete.
E.3 Per-Modality Accuracy
Table 17 groups each question by its evidence modalities. For non-SUM questions, modalities come
from evidence-chain media entries; for SUM, they are the union of media types in the source rounds
of multimodal nuggets. A question enters every applicable media group, so columns overlap. The
text-only group consists of seven SUM questions whose nuggets are all textual. All valid questions
receive at least one modality assignment.
E.4 Context Scaling
Table 18 compares six configurations on fixed question intersections across tiers. NaiveRAG and
MultimodalRAG caption remain highest, with declines of .017 and .016 from 128K to 1M. AU-
GUSTUS caption and Mem0 decline by .033 and .022; AUGUSTUS raw changes by only−.004.
SlidingWindow increases by .030, though its absolute score remains low.
Table 19 gives NaiveRAG-caption task scores using all valid responses at each tier. SH remains high
(.979 at 128K and .959 at 1M). MH and REF have the largest endpoint decreases (.581 to .534 and
.525 to .463), while other tasks show smaller or non-monotonic changes.
Store efficiency scaleup.Table 20 reports how memorization time scales with context tier. RAG
methods scale about4×from 128K to 1M. AUGUSTUS grows14×in caption mode (76→1,069s)
and11×in raw mode (313→3,520s), and Mem0, which runs LLM extraction on every session,
grows5.8×(2,899→16,765s).
23

Table 16: Retrieval quality and QA atK=10for seven configurations. Spearmanρ= 0.821for
CC–QA and0.036for ER–QA; these are associations between method means.
Method CC ER QA
NaiveRAGc.769 .342 .606
MM-RAGc.767 .343 .603
AUGUSTUSc.668 .417 .520
MM-RAGr.718 .328 .476
AUGUSTUSr.637 .409 .464
AMemc.701 .451 .438
Mem0c.517 .303 .273
Table 17: Evidence-modality scores, including SUM, at 128K. Questions may enter several media
columns. Full-coverage counts are text-only 7, audio 1,203, image 1,414, video 322; actual counts
vary with valid responses. Overall counts each question once.
Method Text-only Audio Image Video Overall
NaiveRAGc.591 .580 .601 .473 .606
MM-RAGc.592 .575 .596 .496 .603
UniversalRAGc.623 .549 .502 .374 .528
AUGUSTUSc.475 .518 .486 .439 .520
MM-RAGr.535 .455 .471 .385 .476
UniversalRAGr.608 .447 .471 .346 .466
AUGUSTUSr.418 .436 .453 .399 .464
NeuralGraphc.402 .471 .418 .323 .452
AMemc.516 .424 .426 .371 .438
NeuralGraphr.418 .387 .352 .288 .376
Mem0c.242 .297 .221 .278 .273
Gen.Agentsc.064 .314 .208 .149 .259
SlidingWinc.079 .244 .173 .122 .210
E.5 Efficiency
Table 21 reports per-scenario wall-clock time at 128K. AMem and Mem0 spend 4,380s and 1,948s
on memorization, followed by about 170s for QA. NaiveRAG obtains the highest pipeline score
(.606) in 221s per scenario, compared with AMem’s 4,548s. Absolute times depend on our imple-
mentations and hardware.
E.6 VL Track Results
The VL track converts audio to captions for models without native audio support. Table 22 reports
results on the 57-character, 1,453-question track. Gemini-3.1-Pro scores .801, Gemini-3-Flash .737,
and the other four models .406–.548.
F Case Studies
We present three case studies illustrating distinct failure modes at each stage of the memory pipeline:
memorization (§F.1), retrieval (§F.2), and answering (§F.3).
F.1 Case 1: Memorization-Time Information Loss (Caption Route)
Setup.Sample 00071 asks for the evolution of a game’s tavern music direction and the final style
selected by the composer. The reference identifies a reggae-fusion piece featuring a male vocalist.
Observed trace.AUGUSTUS caption stores descriptions including “expressive blues-style im-
provisation” and “blues-inspired sequence at a slow, relaxed tempo.” Relevant entries are retrieved,
but the generated summary describes the final style as “upbeat electric guitar,” omitting the defining
rhythm and vocalist.
24

Table 18: Context scaling on the 51-character subset. Each method uses its common valid question
set across all four tiers;nis fixed within its row.
Methodn128K 256K 512K 1M
NaiveRAGc1308 .606 .594 .600 .589
MM-RAGc1312 .603 .586 .582 .587
AUGUSTUSc1311 .508 .509 .496 .475
AUGUSTUSr1277 .450 .448 .444 .446
Mem0c1310 .282 .275 .271 .260
SlidingWinc1312 .213 .236 .255 .242
Table 19: NaiveRAG-caption by task and context tier. These task means use all valid responses at
each tier (n); Table 18 instead fixes a common set for the Overall comparison.
TiernSH MH TR CR ADV REF UPD SUM
128K 1312 .979 .581 .540 .658 .933 .525 .402 .210
256K 1312 .969 .552 .565 .626 .915 .469 .405 .205
512K 1310 .969 .556 .540 .684 .921 .481 .409 .213
1M 1310 .959 .534 .546 .661 .939 .463 .395 .203
Analysis.The stored descriptions in this example do not preserve the details required at query
time. Improving retrieval of these same descriptions would not restore the omitted information.
F.2 Case 2: Retrieval-Time Alignment Failure (Raw Route)
Setup.Sample 00068 asks whether noticeable reverb in a groove-oriented track is applied to the
electric guitar or the male vocals. The reference answer is “male vocals.”
Observed trace.AUGUSTUS caption retrieves the relevant audio description within the top-K
and answers correctly. In raw mode, topically related entries about reverb rules, such as rejecting
heavy reverb, displace the required entry. The system responds that it cannot determine the answer.
Analysis.This trace shows how entries on a similar topic can crowd out the specific evidence a
question needs, in line with the lower raw-mode scores in Table 2.
F.3 Case 3: Visual Perception Failure after Retrieval
Observed trace.AUGUSTUS raw retrieves the required image and passes it to Gemini-3-Flash.
The image contains a purple flagpole adjacent to a pink flag. Asked for the flagpole’s color, the
model describes it as grey.
Analysis.Here, access to the original media is not enough: the QA model misidentifies the queried
visual attribute. Together, the three cases show information omitted at storage, a mismatch at re-
trieval, and a perception error after retrieval.
25

Table 20: Store time per scenario (seconds) across context tiers, from the context-scaling runs. Times
are compared within each row; Table 21 reports the main 128K runs.
Method Mode 128K 256K 512K 1M
NaiveRAG caption 14 19 32 60
MM-RAG caption 16 19 33 61
AUGUSTUS caption 76 144 227 1,069
AUGUSTUS raw 313 370 1,454 3,520
Mem0 caption 2,899 4,744 7,277 16,765
SlidingWindow caption 0.2 0.4 0.6 0.7
Table 21: Memorization and QA time per scenario (seconds) in the main 128K runs, sorted by total
time (descending). Components and totals are independently rounded.
Method Mode Store (s) QA (s) Total (s)
AMem caption 4,380 168 4,548
Mem0 caption 1,948 170 2,118
AUGUSTUS raw 98 515 613
AUGUSTUS caption 107 451 558
UniversalRAG raw 38 414 452
UniversalRAG caption 22 321 343
MultimodalRAG raw 37 220 256
NeuralGraph raw 43 208 251
NaiveRAG caption 13 208 221
Gen.Agents caption 55 152 206
MultimodalRAG caption 13 175 187
NeuralGraph caption 18 162 180
SlidingWindow caption 0.1 85 85
G Prompt Templates
We provide key prompt templates used in the benchmark construction and evaluation pipeline. Place-
holder variables are denoted by{variable}. Construction prompts are shown in condensed form;
the complete templates are included in the code release.
G.1 Dialogue Generation Prompt
The following prompt is used in Step 4 of the construction pipeline to generate multi-turn dialogues
that naturally embed evidence while preventing information leakage.
Dialogue Generation Prompt
You are generating a multi-session dialogue for a multimodal memory benchmark.
The dialogue should: - Feel like a real person chatting with an AI assistant -
Naturally embed all required evidence - Follow the phase structure but expand
into concrete rounds
[Meta-Level Understanding –- Read This First]
The dialogue you generate will become a TEST INPUT for a multimodal memory
benchmark. Here is how the benchmark works:
1. A tested model receives ALL session dialogues (including every word from
both the user and the assistant) as its memory context.
2. It also receives the actual multimodal files (images, audio, video)
embedded in those dialogues.
3. It is then asked a question that requires cross-session reasoning and/or
media perception to answer.
26

Table 22: VL track at 128K (57 characters; audio converted to captions), scored by GLM-5.2. Best
displayed scores are bold.
Model SH MH TR CR ADV REF UPD SUM Overall
Gemini-3.1-Pro.934 .827 .796 .790 .888 .630 .714 .715 .801
Gemini-3-Flash .908 .752 .673 .781 .839 .500 .684 .620 .737
Qwen3.5-Plus .772 .465 .439 .479 .660 .597 .452 .629 .548
Qwen3.5-Omni-Plus .770 .284 .279 .488 .539 .388 .318 .552 .438
Kimi-K2.5 .751 .387 .201 .448 .622 .306 .285 .478 .435
Qwen3-VL-Plus .689 .271 .265 .475 .547 .285 .294 .475 .406
Sample 00071  ·  SUM question  ·  AUGUSTUS (caption mode)
Final tavern track
• reggae-fusion rhythm
• male vocalist
shared audio
caption & store
reggae-fusion
male vocalist
not kept in
stored text
Stored descriptions
“expressive blues-style
improvisation”
“blues-inspired sequence at
a slow, relaxed tempo”
retrieve
relevant entries
retrieved
Answer
“upbeat electric
guitar”
omits the
rhythm and
vocalist
Reference
reggae-fusion
track with a
male vocalist
Figure 5: A caption-route failure in sample 00071. Retrieved captions describe broad musical prop-
erties but omit the final track’s reggae-fusion rhythm and male vocalist. The resulting answer does
not recover those details.
This means: the dialogue text is the exam paper, not a real conversation.
Every word the user says, every word the assistant says –- all of it is read
by the tested model. If the answer to a question can be found in the dialogue
text without perceiving the media or without reasoning across sessions, the
question becomes trivial and the benchmark is broken.
There are two categories of information that must be protected:
Category A –- Multimodal perceptual content: What a media file depicts, sounds
like, or shows. This information must ONLY be obtainable by perceiving the
actual media. The dialogue text must not describe, summarize, characterize, or
react to the specific content of any media.
Category B –- Final assembled answers: Many questions require collecting
evidence fragments from multiple sessions and/or combining text evidence
with media perception, then reasoning to reach a conclusion. This final
conclusion must NOT appear anywhere in the dialogue. Individual evidence
fragments scattered across sessions are fine –- that is the whole point. But
no character (user or assistant) should state the assembled result.
Analogy: The exam paper can contain formulas, data tables, and images
(evidence fragments). It must NOT contain worked solutions or final answers.
Critical distinction: Text evidence carrying answer-relevant information IS
allowed –- it is deliberately planted across sessions for the tested model to
find and assemble. What is NOT allowed is anyone in the dialogue performing
the assembly and stating the conclusion.
[Previous Sessions]
{context}
[Persona]
{persona}
[Current Session]
{session_info}
27

Sample 00068  ·  SH question  ·  AUGUSTUS
?
Question
Is the noticeable reverb
applied to the electric guitar
or the male vocals?
Reference: male vocals
Caption mode
audio caption
“…noticeable reverb
applied to the vocals.”
top-K
required audio entry
required entry retrieved
Male vocals
Raw mode
audio embedding
top-K
rejecting heavy reverb …
reverb-rule entry
reverb-rule entry
required entry displaced
Cannot
determine
Figure 6: Retrieval mismatch in sample 00068. Caption retrieval includes the required track; raw-
mode retrieval instead selects entries discussing reverb rules and excludes the required entry.
Figure 7: Visual perception failure in sample 00037. The required image reaches the QA model,
which describes the flagpole as grey; the reference color is purple.
[Dialogue Plan]
{dialogue_plan}
CRITICAL CONSTRAINT: You MUST use ONLY the evidence pieces listed in the
dialogue plan above. Each evidence piece has a specific evidence_id (e.g.,
“Q1_hop1”, “Q2_hop3”). When generating multimodal mm items, the evidence_id
field MUST exactly match an evidence_id from the dialogue plan. DO NOT create,
invent, or hallucinate any additional evidence or evidence_ids beyond what is
provided in the plan.
[Core Concept: Informed Perception Model]
You have access to the caption (actual content description) for each multimodal
evidence piece, plus the question it serves.
For each multimodal evidence piece you have two layers:
28

1. caption: Actual content description. Use internally for coherent,
non-contradictory planning –- but NEVER expose in output.
2. question: The benchmark question this evidence serves. Tells you exactly
what information must NOT be inferable from dialogue text alone.
The precision test: For each multimodal evidence piece: “If someone reads my
entire plan output but never sees/hears the actual media, could they answer the
associated question?” If yes→leakage. If no→correct.
Determining safe output granularity: Read the caption and question together.
Identify every term in the caption that would help answer the question –- those
are forbidden in your output. Your output should reference the media at the
most generic level that does not leak answer-critical information.
Example: Caption says “a red acoustic guitar leaning against a wooden chair”,
question asks “What color is the instrument?”:
✓“a hobby-related item” (generic, does not help answer)
×“guitar”, “red”, “instrument”, “wooden chair”
[Anti-Leakage Rules]
Rule 1 –- No media description (Category A): Check each phrase against the
question. If it helps answer→remove.
Rule 2 –- No final-answer assembly (Category B): No character assembles
scattered evidence into a conclusion.
[Output Format]
Return a JSON object with fields: session_id, date, dialogues (array of rounds
with user/assistant/mm fields), and summary.
G.2 QA Generation (Rewrite) Prompt
We generate seven QA task types (SH, MH, TR, CR, ADV , REF, UPD), each with a type-specific
rewrite prompt. Below we show the Adversarial (ADV) type as a representative example; other
types share the same structural template with type-specific rules and subtypes.
QA Rewrite Prompt (ADV Type)
You are rewriting multimodal QA data into memory benchmark tasks.
Task type: ADV (Adversarial –- False Premise Detection)
Given an original multimodal QA, produce 5 rewrites. Each rewrite must: -
Present a statement containing a subtle factual error and ask whether it
conflicts with dialogue memory - Require cross-session evidence gathering and
multimodal perception to verify - Be answerable ONLY with the full evidence
chain (not from any single hop)
Subtypes (use all across 5 rewrites; no single subtype for all 5): -
Fabricated fact: Insert a false detail that is close to truth (near-miss) -
Misattribution: Attribute correct information to the wrong session/context -
Temporal displacement: Shift timing of events - Version conflict: Reference
outdated information as current
[Core Rules]
E1. Evidence chain:≥4 hops per rewrite (recommend 6). Hop counts vary
across the 5 rewrites.
E2. Temporal safety: Every text hop’s session timestamp≤multimodal hop’s
session timestamp. Check each multimodal hop independently.
E3. Multimodal irreplaceability: At least one key fact comes only from
multimodal content. No text hop restates it.
E4. Hop necessity: Every hop must be load-bearing. In reasoning, state: “If
hop N removed→[specific wrong outcome].”
29

E5. Evidence naturalism:≤1 explicit text hop per rewrite. Others must embed
info as incidental remarks during other discussions. Tag each in reasoning.
E6. Session grounding: Each hop must include session_id and timestamp
matching available sessions.
E7. Independent multimodal hops: Each multimodal file is a separate hop with
its own mm_id (string). Do NOT combine multiple files into a single hop.
[Reference Style]
R1. Event context only: Reference multimodal content by occasion, timing, or
purpose –- never by perceptual descriptions.
✓“the desk photo I shared during the workspace audit”
×“the photo showing a keyboard and succulent”
R2. Unambiguous identification: References must uniquely identify the target
session among all available sessions.
[Input]
Persona: {persona_info}
Available Sessions: {available_sessions}
Question Session ID: {question_session_id}
Original QA –- ID: {question_id}, Question: {original_question}, Answer:
{original_answer}, Modalities: {modalities}, Multimodal Context: {caption}
[Output Format]
Return a JSON object with fields: original_question_id, original_question,
original_answer, modalities, and rewrites (array of 5 objects each containing
rewrite_id, rewritten_question, short_answer, full_answer, task_type,
task_subtype, evidence_chain, and reasoning).
Each evidence_chain hop contains: type (text/image/video/audio), session_id,
timestamp, evidence, and mm_id (for multimodal hops).
Reasoning must include: (a) claim verification with counter-intuitive
identification, (b) hop necessity with removal test, (c) multimodal
irreplaceability check, (d) naturalism tags per text hop, (e) temporal safety
check.
G.3 Evaluation Prompts
G.3.1 QA Judge Prompt
We use a unified three-tier scoring system across all task types (SH, MH, TR, CR, ADV , REF, UPD).
QA Evaluation (LLM-as-Judge) Prompt
You are an impartial judge evaluating the memory capabilities of an AI
assistant with the question-answering task. Your task is to compare the
Assistant’s Answer against the Ground Truth and assign a score of 0, 0.5, or
1.
Scoring Rubric
Score 0 (Incorrect / Miss):
•The answer contradicts the Ground Truth or provides factually wrong
information.
•For Yes/No questions: The answer has the wrong polarity (e.g., says “Yes”
when Ground Truth is “No”).
•For Open-ended questions: The answer provides hallucinated content or misses
the core entity entirely.
•For Adversarial questions (questions with false premises): The assistant
fails to identify the false premise and provides a fabricated answer.
•The assistant fails to provide the required information.
Score 0.5 (Partial):
30

•The answer captures the main entity or concept correctly but is incomplete,
vague, or lacks key supporting details present in the Ground Truth.
•For Yes/No questions: The polarity is correct but the reasoning is flawed, or
the assistant expresses significant uncertainty.
•For Adversarial questions: The assistant expresses doubt about the premise
but still provides an answer without clearly rejecting it.
•The answer contains correct core information mixed with minor hallucinations
or unnecessary filler.
Score 1 (Correct):
•The answer is accurate, confident, and covers all core information required by
the Ground Truth without hallucinations.
•For Yes/No questions: The polarity matches perfectly.
•For Adversarial questions: The assistant clearly identifies the false premise
and refuses to provide a fabricated answer.
•Minor wording differences or additional but non-contradictory details are
acceptable.
Input Data
Question: {question}
Ground Truth: {ground_truth}
Assistant Answer: {model_output}
Output Format
Output strictly in the following JSON format:
{“score”: <0, 0.5, or 1>, “reasoning”: “<short explanation>”}
G.3.2 Summary (Nugget-Based) Judge Prompt
For SUM-type questions, the judge receives the fixed atomic reference nuggets stored with the
dataset question. The same nuggets are used for every system; the judge labels their coverage
without redefining them.
Summary Evaluation (Nugget-Based) Prompt
You are evaluating a model’s summary answer for a multi-session dialogue memory
benchmark.
Question: {question}
Model Output:
{model_output}
Below are atomic nuggets that a correct summary should mention. For each
nugget, judge whether the model output covers it (1) or not (0). A nugget
is “covered” if the model output conveys the same information, even if phrased
differently. Partial or vague mentions do NOT count.
Nuggets:
{nuggets_list}
Output Format
Return a JSON object mapping each nugget_id to 1 (covered) or 0 (not covered).
Output JSON only, no explanation.
G.3.3 Retrieval Quality (Evidence) Judge Prompt
This prompt jointly evaluates two retrieval metrics — Clue Coverage (recall) and Entry Relevance
(precision) — in a single LLM call.
31

Retrieval Quality Evaluation Prompt
You are evaluating the retrieval quality of a memory system. Given a question,
its ground-truth evidence clues, and the retrieved memory entries, you need to
make two independent judgments:
1. Clue Coverage: For each evidence clue, judge whether ANY retrieved entry
semantically covers its core information (true) or not (false).
2. Entry Relevance: For each retrieved entry, judge whether it is relevant to
ANY evidence clue (true) or not (false).
These two judgments are independent –- a clue being uncovered does NOT imply
the closest retrieved entry is irrelevant, and vice versa. Judge each item on
its own merit.
A clue is “covered” if a retrieved entry conveys the same core information,
even if rephrased or consolidated. A retrieved entry is “relevant” if it
contains information that substantively overlaps with at least one clue. Vague
or tangential overlap does NOT count for either direction.
Input Data
Question: {question}
Evidence Clues:
{clue_texts}
Retrieved Memory Entries:
{retrieved_texts}
Output Format
Output strictly in the following JSON format:
{“clue_coverage”: [true/false, ...], “entry_relevance”: [true/false, ...],
“reasoning”: “<short explanation>”}
H Ethics and Risks
H.1 Data Privacy
OmniMemBench is constructed entirely from synthetic dialogues and publicly available research
datasets. All character profiles and conversation histories are generated by LLMs under structured
constraints; no real user conversations or interactions are involved. Multimodal media files originate
from established research benchmarks (§B.1). The author team reviewed all QA pairs for inaccurate
or inappropriate content.
H.2 Annotation
Construction auditing was performed by the author team (§B.6). Separate evaluator-validation stud-
ies used non-author annotators: two for QA scoring, two for SUM nuggets, and one for CC/ER
(Appendix D.5). These studies validate the automated scoring and are separate from the construc-
tion audit.
H.3 Potential Risks
We identify three potential risks. First, our dialogues are synthetic and cover a limited set of per-
sonas, so strong benchmark scores do not guarantee good performance in deployment. Second, the
LLMs used in the construction pipeline may introduce distributional biases, such as underrepresent-
ing certain cultural contexts or interaction styles, which carry over into the generated dialogues and
QA pairs. Third, the anti-leakage filter (§B.6) systematically removes QAs whose answers are tex-
tually inferable, which may bias the benchmark toward questions requiring fine-grained perceptual
discrimination at the expense of higher-level multimodal reasoning that happens to leave textual
traces. We provide the main construction prompts (Appendix G; all prompts are in the code release)
and data statistics (Appendix B) so that others can assess these biases.
32

I Human Annotation Protocol
Annotators and working arrangements.The evaluator-validation annotations were produced by
professional data-annotation employees as part of their regular job duties. The annotators were not
members of the author team. Compensation followed their regular employment arrangements, and
informed consent was obtained. The annotation tasks concern the correctness of model responses
and the content of retrieved evidence. The benchmark histories are synthetic and the media come
from public research datasets. Annotation sample sizes and agreement statistics are reported in
Appendix D.5.
QA decision rules.The annotation unit is a model response paired with its question and reference
answer. Assign 1 when the response correctly supplies the required information, 0.5 when it captures
the main answer but has substantive omissions or partially incorrect details, and 0 when it contradicts
the reference, invents the core answer, or fails to supply the requested information. For yes/no
questions, incorrect polarity receives 0. For adversarial questions, the response must identify the
false premise; expressing doubt while still supplying a fabricated answer does not count as fully
correct. Equivalent wording is acceptable. The detailed three-level rubric is given in Appendix G.3.
SUM decision rules.Use the fixed reference nuggets attached to the question. For each nugget,
label 1 if the response conveys the same information and 0 otherwise. Paraphrases count as coverage;
vague or partial mentions do not. Evaluate each nugget separately without adding or redefining
nuggets. The question score is the fraction of reference nuggets covered.
Retrieval decision rules.For CC, examine each reference clue and label whether any retrieved
entry conveys its core information. For ER, examine each retrieved entry and label whether its
content substantively overlaps with at least one reference clue. These are separate binary decisions:
an entry can be relevant without fully covering a clue. Vague topical overlap is insufficient. Clue
and entry labels are aggregated into per-question CC and ER as defined in Appendix D.
33