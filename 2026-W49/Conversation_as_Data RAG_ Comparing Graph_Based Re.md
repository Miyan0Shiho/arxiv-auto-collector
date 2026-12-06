# Conversation-as-Data RAG: Comparing Graph-Based Retrieval Architectures for Cross-Meeting Question Answering

**Authors**: Fernando Perez Tapia, Hongyi Liu, Xue Jin

**Published**: 2026-11-30 13:50:25

**PDF URL**: [https://arxiv.org/pdf/2611.41208v1](https://arxiv.org/pdf/2611.41208v1)

## Abstract
Modern project-based organizations record what happened but rarely capture "why": the rationale behind decisions is often lost when the people involved leave. This "Contextual Blind Spot" motivates the need for retrieval systems that preserve decision-making rationale across multiple related conversations, a scenario existing RAG evaluations rarely test. This report presents CAD-RAG, a Contextual Knowledge Graph-based RAG pipeline for cross-meeting question answering, evaluated against two baselines, HippoRAG and GraphRAG, on a 32-question cross-meeting benchmark over the AMI Meeting Corpus, using both LLM-as-judge and human scoring. GraphRAG achieves the highest overall score, an advantage best explained not by model capability, but by when synthesis occurs: GraphRAG synthesizes at indexing time, while CAD-RAG and HippoRAG defer synthesis to generation, at a lower verbosity cost. All three systems handle negation-based questions well, and the LLM judge and human scoring agree on the top-ranked system (GraphRAG) but differ in score magnitude and in the ordering of the two lower-ranked systems.

## Full Text


<!-- PDF content starts -->

Conversation-as-Data RAG: Comparing Graph-Based Retrieval Architectures for
Cross-Meeting Question Answering
Fernando Perez Tapia
University of Sydney
fperezt30@gmail.comHongyi Liu
University of Sydney
hliu2752@uni.sydney.edu.auJin Xue
University of Sydney
jin.xue@sydney.edu.au
November 2026
Abstract
Modernproject-basedorganizationsrecordwhat
happened but rarely capture "why": the rationale
behind decisions is often lost when the people
involved leave. This "Contextual Blind Spot" mo-
tivates the need for retrieval systems that preserve
decision-making rationale across multiple related
conversations, a scenario existing RAG evaluations
rarely test. This report presents CAD-RAG, a
Contextual Knowledge Graph-based RAG pipeline
for cross-meeting question answering, evaluated
against two baselines, HippoRAG and GraphRAG,
on a 32-question cross-meeting benchmark over the
AMI Meeting Corpus, using both LLM-as-judge
and human scoring. GraphRAG achieves the high-
est overall score, an advantage best explained not
by model capability, but by when synthesis oc-
curs: GraphRAG synthesizes at indexing time,
while CAD-RAG and HippoRAG defer synthesis
to generation, at a lower verbosity cost. All three
systems handle negation-based questions well, and
the LLM judge and human scoring agree on the
top-ranked system (GraphRAG) but differ in score
magnitude and in the ordering of the two lower-
ranked systems.
1. Introduction
1.1. Motivation
Modern project-based organizations are proficient at
recording what happened (eg. decisions, milestones, de-
liverables), but the why behind those decisions is rarely
captured. This rationale typically lives only in the un-
structured, ephemeral discourse of meetings, and is lost
the moment the people involved leave the organization.
We define this phenomenon as the Contextual Blind
Spot: a persistent gap between documented outcomes
and the reasoning that produced them. As project
teams grow more distributed and turnover increases,
this blind spot compounds, leaving organizations unable
to reconstruct or learn from their own decision-making
history.
Addressing this gap requires moving beyond static
documentation toward systems that treat conversationitself as structured, queryable data and that are ca-
pable of preserving institutional reasoning as an orga-
nization’s projects and personnel evolve. This report
focuses specifically on the retrieval and evaluation of
Contextual Knowledge Graph (CKG)-based RAG ar-
chitectures as a foundational component of the systems
that can preserve and query decision-making rationale
in organizations. Figure 1 summarizes the experimental
pipeline.
1.2. Gap
Existing Retrieval-Augmented Generation (RAG) archi-
tectures have been predominantly evaluated with open
knowledge corpus datasets such as Wikipedia and news
articles (Lewis et al., 2020) to validate their effectiveness.
Significant efforts have also been made to validate RAG
against open-domain question answering datasets such
as HotPotQA (Yang et al., 2018), 2WikiMultiHop (Ho
et al., 2020), and MuSiQue (Trivedi et al., 2021). How-
ever, less effort has been made to make meeting-domain
corpus datasets available, such as AMI (McCowan et al.,
2005) and the ELITR Minuting Corpus (Nedoluzhko
et al., 2022), and RAG testing over these datasets has
predominantly been conducted for single-session ques-
tion answering, where all relevant context resides within
one coherent source (Zhong et al., 2021)(Thonet et al.,
2024) (Kang et al., 2025). Project-based organizational
knowledge, however, is distributed across multiple re-
lated meetings over time, requiring retrieval systems to
resolve references, track evolving decisions, and reconcile
contradictions across meeting documents rather than
within one. Whether current RAG paradigms generalize
to this cross-meeting setting remains largely untested.
1.3. Contributions
This work makes the following contributions: (1)
Conversation-as-data RAG (CAD-RAG), a contextual
knowledgeGraph-basedRAGpipelinedesignedforcross-
meeting question answering; (2) a curated 32-question
cross-meeting QA benchmark spanning six question
types with hop-distance and evidence-span annotations;
(3) a comparative evaluation of CAD-RAG against two
established baselines, HippoRAG and GraphRAG on
theAMIMeetingCorpus. and(4)anLLM-as-judgeeval-
uation framework for scoring multi-hop, cross-meeting
arXiv:2611.41208v1  [cs.AI]  30 Nov 2026

Audio-to-Text CAD-RAG
HippoRAG
GraphRAGLLM judge vs. Human raterMEETINGS
Audio file
Diarization
ASR model
Labeled
transcript
GLiNER
LLM
triples
SBERT
embeddings
Graph
traversal
Semantic
search
LLM
NER/RE
LLM
triples +
synonyms
Entity–
passage
matrix
PageRank
algorithm
Rank
passages
LLM
NER/RE
Community
detection
Community
summaries
Get
community
level
Retrieve
summaryQA BENCHMARK
Answer
generation
Answer
generation
Answer
generation
LLM judge
scale 0–2
Validation
Human rater
scale 0–2TRANSCRIPTION INDEXING RETRIEVAL EVALUATIONFigure 1:Overview of the experimental pipeline. The pipeline has four phases. In transcription, meeting audio is converted
to a labeled transcript (diarization and ASR) shared by all three systems. In indexing, each system processes the transcript
with its own method. In retrieval, each system retrieves evidence for the same 32-question benchmark and generates an
answer. In evaluation, the generated answers are scored on a 0–2 scale by both an LLM judge and a human rater, and the
two are compared. Icons: Flaticon.com.
answers.
1.4. Roadmap
The remainder of this report is structured as follows.
Section 2 reviews related work across RAG architec-
tures, knowledge graph construction, multi-hop QA
benchmark design, and LLM-as-judge evaluation. Sec-
tion 3 formalizes the research question and outlines the
scope and limitations of this study. Section 4 describes
the CAD-RAG pipeline, the construction of the cross-
meeting QA benchmark, and the LLM-as-judge frame-
work. Section 5 presents comparative results across
CAD-RAG, HippoRAG, and GraphRAG. Section 6 dis-
cusses the mechanistic causes of observed performance
differences, and Section 7 outlines directions for future
work.
2. Literature Review
2.1. RAG Architectures
Retrieval-Augmented Generation (RAG) combines a
trained language model with a retrieval step over ex-
ternal documents, so the model is not limited to what
it learned during training and can instead ground its
answers in retrieved text (Lewis et al., 2020). This im-
proves performance on tasks that require substantial
factual knowledge.
Later work extended this idea in two main direc-
tions. The first focuses on making retrieval more ef-
ficient and simpler. LightRAG combines fine-grained
entity-level retrieval with broader thematic context to
reduceoverhead(Guoetal., 2024). Theseconddirection
restructures retrieval around graphs instead of plain textchunks. GraphRAG builds an entity-relationship graph
and groups it into hierarchical community summaries,
allowing it to answer broader, summarization-style ques-
tions across large corpora (Edge et al., 2024). Surveys
of this graph-based RAG space organize these methods
by how the graph is built, how it is retrieved from, and
how retrieval connects to generation (Peng et al., 2024;
Zhang et al., 2025).
A separate line of work draws on how human memory
works. HippoRAG models long-term memory consoli-
dation using a personalized PageRank algorithm over a
knowledge graph, allowing efficient multi-hop retrieval
without needing repeated calls to the language model
during retrieval (Gu et al., 2024). This idea has since
been extended toward continual, non-parametric mem-
ory for language models (Gutiérrez et al., 2025).
Direct comparisons between plain RAG and graph-
based RAG report mixed results depending on the task:
graph structure tends to help more on questions that re-
quire multi-hop or holistic reasoning, and less on simple
fact lookup (Han et al., 2025; Şakar & Emekci, 2025).
This lines up with broader findings that language mod-
els struggle to make good use of information placed in
the middle of a long retrieved context (Liu et al., 2023).
CAD-RAG builds most directly on the HippoRAG
line of work, using entity-path graph traversal as its
core retrieval mechanism. GraphRAG is included
in this study as a representative example of the
community-summarization paradigm, rather than the
entity-traversal paradigm — a distinction whose practi-
cal consequences are examined in Section 6.
2

Table 1:Comparison of RAG Architectures Across the Pipeline
Category RAG ArchitectureIndexing Retrieval Generation
Knowledge Type Index Content Query Method
Basic RAG Basic RAG Plain Text Text Chunk Query Embedding Retrieved chunks are concatenated into the prompt
Graph RAGGraphRAG Knowledge GraphEntity (LLM)
Relationship (LLM)
Community Detection (Alg)
Community Summaries (LLM)Query Embedding
Get Community Level
Retrieve SummarySummaries synthesized into a response and inserted into the prompt
HippoRAG Knowledge GraphEntity (LLM)
Triple Extraction (LLM)
Synonym Linking (LLM)
Entity Passage MatrixGet Entities in Query
PageRank (Alg)
Rank PassagesTop-ranked raw passages concatenated into the prompt
CAD-RAG Knowledge GraphEntity (GLiNER+LLM)
Triple Extraction (LLM)
Embedding (SBERT)Get Entities in Query
BFS Graph Traversal (Alg)
Retrieve EmbeddingsRetrieved passages/entities concatenated into the prompt
2.2. Knowledge Graph Construction
Building a knowledge graph from unstructured conver-
sational text depends on reliable entity and relation
extraction. GLiNER treats named entity recognition
as a matching problem between text spans and entity
type labels, using a bidirectional transformer. This
makes it flexible enough to extract entity types it was
not specifically trained on, without needing task-specific
fine-tuning (Zaratiana et al., 2023). GLiNER2 extends
this into a single system that can handle multiple ex-
traction tasks at once — for example, entity extraction
and classification together — guided by a schema the
user defines (2025).
Alongside these structural extractors, a broader shift
has taken place toward using LLMs directly for infor-
mation extraction. A recent survey of this space shows
that LLMs offer clear advantages in flexibility and gen-
eralization over traditional extraction pipelines: rather
than requiring a separate model for each task, a single
LLM can perform entity, relation, and event extraction
together, guided only by natural-language task instruc-
tions (Xu et al., 2024). This is conceptually close to
CAD-RAG’s approach, which combines GLiNER’s struc-
tural extraction with LLM-based extraction guided by
explicit category definitions.
The two graph-based baselines used in this study
build their graphs quite differently. GraphRAG extracts
entities and relationships from each text chunk using
an LLM, then groups the resulting graph into communi-
ties and generates a hierarchical summary for each one,
so that retrieval can happen at different levels of the
community structure (Edge et al., 2024). HippoRAG
instead builds an open knowledge graph directly from
LLM-extracted triples, without any community struc-
ture, and relies on a personalized PageRank algorithm
over that graph to support multi-hop retrieval (Gu et
al., 2024). This means the two baselines differ not only
in how they retrieve, but in what kind of graph they
retrieve from in the first place — a distinction that be-
comes relevant when comparing their construction cost
and output to CAD-RAG’s own graph in the Methodol-
ogy section.2.3. Multihop QA Benchmark Design
Benchmark design for multi-hop question answering has
moved from single-document to multi-document settings
over time. HotpotQA introduced multi-hop questions
over Wikipedia, with supporting-fact annotations so
that answers could be explained step by step (Yang
et al., 2018). 2WikiMultiHop combined structured and
unstructured sources to allow more thorough evaluation
of the intermediate reasoning steps a model takes to
reachananswer(Hoetal., 2020). MuSiQuewentfurther
by composing multi-hop questions directly from chains
of single-hop questions, which helps rule out cases where
a model reaches the right answer through a shortcut
rather than genuine multi-hop reasoning (Trivedi et al.,
2021).
QAMPARI shifted focus to open-domain questions
with many correct answers spread across multiple para-
graphs, testing a different kind of reasoning — aggrega-
tion—ratherthansingle-answerlookup(Amouyaletal.,
2022). Separately, SQuAD 2.0 introduced unanswerable
questions, to test whether a system can recognize when
there is not enough evidence to answer, rather than de-
faulting to a plausible-sounding guess (Rajpurkar et al.,
2018). This concern is directly relevant to this project’s
negation and zero-entity-retrieval question types, where
the correct behavior is also to recognize absence rather
than guess.
Within the meeting domain specifically, benchmark
resources remain comparatively scarce. QMSum intro-
duced query-based summarization over multi-domain
meeting transcripts (Zhong et al., 2021), and Meet-
ingQA proposed extractive question answering directly
over meeting transcripts (Prasad et al., 2023). Sepa-
rate work has also looked at generating this kind of
benchmark data more efficiently, to reduce the cost of
building source-grounded, information-seeking dialogue
datasets from meeting transcripts (Golany et al., 2024).
The AMI Meeting Corpus provides a widely used multi-
party meeting dataset with rich annotation (McCowan
et al., 2005), and the ELITR Minuting Corpus offers
a bilingual resource oriented toward automatic minut-
ing (Nedoluzhko et al., 2022). Building on ELITR,
ELITR-Bench evaluates long-context language models
specifically as meeting assistants (Thonet et al., 2024),
and a recent shared task applied RAG methods directly
3

to question answering over meeting transcripts (Kang
et al., 2025).
As noted in Section 1.2, however, evaluation in this
domain has largely stayed within single-session settings,
leaving cross-meeting, multi-session evaluation compara-
tively underexplored. This project’s benchmark targets
that gap directly: it draws on the question-type diversity
established by (Amouyal et al., 2022; Rajpurkar et al.,
2018; Trivedi et al., 2021; Yang et al., 2018), while
grounding every question in the meeting-transcript do-
main established by (McCowan et al., 2005; Nedoluzhko
et al., 2022).
2.4. LLM-as-Judge Evaluation
Using LLMs themselves as evaluators has emerged as a
scalable alternative to human evaluation, particularly
for open-ended questions where a single correct answer
does not exist. Zheng et al. measured how often an
LLM judge (GPT-4) agreed with human evaluators,
and found agreement levels above 80%, comparable to
the level of agreement between two human evaluators
(Zheng et al., 2023). This suggests LLM judges can serve
as a reasonably reliable stand-in for human evaluation
at scale.
However, the granularity of the scoring scale matters.
ELITR-Bench used a 10-point GPT-4 rubric to score
LLM responses, but found that scores clustered into
only three distinct groups relative to gold human scores
— roughly corresponding to the ranges [1,2], [3,5], and
[6,10] (Thonet et al., 2024). This indicates that despite
the fine-grained scale offered, the evaluator could only
reliably distinguish between three real levels of response
quality, and the authors explicitly question the common
practice of using 5-point or 10-point LLM-judge scales
as a result.
This finding directly motivates this project’s choice
of a coarse 0/1/2 scoring scale for its LLM-as-judge
framework, rather than a finer-grained rubric that would
likely introduce noise without adding real distinguishing
power
3. Research Question
3.1. Statement
This project asks: How well do RAG architectures per-
form in multi-meeting transcript scenarios? Specifi-
cally, it investigates whether existing RAG paradigms
— entity-path graph traversal and community-based
summarization — can effectively answer questions that
require combining information across several related
meetings, rather than a single document
3.2. Sub-questions
This central question breaks down into several more
specific ones. Does entity-path traversal alone, without
any summarization step, provide enough context toanswer questions that span multiple meetings? Does
community-based summarization lose the fine-grained
detail needed to answer specific fact-lookup questions,
even if it helps with broader questions? And do these
architectures behave differently depending on the type
of reasoning a question requires as well as the number
of hops needed to reach an answer?
3.3. Scope
This study is scoped to the AMI Meeting Corpus (Mc-
Cowan et al., 2005) , specifically the four related meet-
ings ES2006a through ES2006d, which form a single
continuous project narrative involving the same group
of speakers. All three systems under comparison (CAD-
RAG, HippoRAG (Gu et al., 2024), and GraphRAG
(Edge et al., 2024) ) are evaluated on the same 32-
question benchmark, covering six question types with
hop-distance and evidence-span annotations. Compar-
isons are made using an LLM-as-judge framework with
a coarse 0/1/2 scoring scale and with human evaluation.
3.4. Limitations
Several limitations should be considered when inter-
preting these results. First, benchmark curation was
constrained by time: while questions were constructed
from the raw meeting transcripts with LLM assistance,
thereviewprocessforthefinalquestionsetwouldbenefit
from more thorough human revision to reduce potential
bias and ensure fairness across question types. Second,
the three systems were not evaluated under identical
computing conditions. GraphRAG and CAD-RAG were
runlocallyonCPU,whileHippoRAGwasrunonKaggle
using GPU resources due to a dependency incompatibil-
ity on the local machine. This means direct comparisons
of runtime and resource usage across systems should
be interpreted with some caution, even though QA ac-
curacy comparisons remain valid. Finally, the human
evaluation was carried out by a single annotator, which
would benefit from a more structured process (e.g. mul-
tiple raters and an agreement measure).
4. Methodology
4.1. Dataset
This study uses the AMI Meeting Corpus, specifically
the four related meetings ES2006a through ES2006d
(McCowan et al., 2005). These four meetings form a
single continuous project narrative involving the same
four speakers, making them well suited to evaluating
cross-meeting question answering, where later meetings
reference decisions, rationale, or open items introduced
in earlier ones. This corpus was chosen over single-
session meeting datasets specifically such as ELITR
Minuting Corpus (Nedoluzhko et al., 2022) because it
allows questions to be created from connected informa-
tion across multiple documents, rather than one.
4

4.2. Pipeline Architecture
This section describes how each system was built and
configured for this study, beginning with the transcript-
generation stage shared by all three systems, followed
by system-specific construction and indexing details for
CAD-RAG, GraphRAG, and HippoRAG respectively.
Figure 1 (Section 1) gives an overview of the full experi-
mental pipeline.
Transcript Generation.Rather than using AMI’s
manual transcripts directly, this project builds its own
automatic speech recognition (ASR) pipeline. Using
ASR rather than pre-existing manual transcripts allows
the pipeline to be validated end-to-end from raw audio,
which is necessary for it to generalize to real organiza-
tions, where meetings are not manually transcribed.
Speaker diarization is performed using pyannote
3.1, the current state-of-the-art open-source diarization
system (Bredin, 2023), using the pretrained speaker-
diarization-3.1 model with a minimum segment duration
filter of 0.5 seconds to remove noise segments. Tran-
scription is performed using Whisper medium. Each
diarization segment is transcribed independently, pre-
serving speaker boundaries, with the language explicitly
set to English to avoid unnecessary language-detection
overhead. Because speakers do not always identify them-
selves by name early in a meeting, speaker labels are
resolved to real names using an LLM (Llama-3.3-70B via
Groq), which maps generic speaker labels to names men-
tioned conversationally in the transcript, falling back to
generic labels when no name is mentioned.
CAD-RAG: Knowledge Graph Construction.
Each meeting is processed individually first, produc-
ing an individual knowledge graph per meeting. Entity
extraction follows the structural/semantic split intro-
duced in Section 2.2: GLiNER extracts structurally
well-defined entities (who, when, what, resource), while
an LLM, guided by explicit category definitions, ex-
tracts more ambiguous semantic entities (why, what
was decided) in parallel. SBERT embeddings support
semantic similarity between entities and passages.
CAD-RAG: Merge and Query Evaluation.The
four per-meeting graphs are combined in a dedicated
merge step to form a single cross-meeting knowledge
graph. Query evaluation is handled separately, through
a dedicated entry point, allowing retrieval and gener-
ation to be iterated on without re-running the more
expensive graph construction steps. Retrieval proceeds
via BFS traversal over the merged knowledge graph.
GraphRAG Configuration.GraphRAG was in-
dexed locally, using DeepInfra-hosted Llama-3.3-70B as
the underlying LLM. Embeddings were generated using
BAAI/bge-m3, hosted on the same DeepInfra endpoint,
rather than the SBERT model used by CAD-RAG. This
wasaninfrastructuralratherthanmethodologicalchoice:
GraphRAG’s embedding pipeline expects an OpenAI-
compatible hosted API, whereas SBERT runs locally
in-process. Integrating SBERT would have required
either wrapping it in a custom API layer or modifyingGraphRAG’s internal embedding client. BAAI/bge-m3
was selected as the pragmatic option requiring no addi-
tional integration work.
Several of GraphRAG’s default settings were kept
unchanged. Other settings were changed as deliber-
ate research decisions rather than compatibility fixes.
max_gleanings was set to 0 and entity_types were
trimmed to align with CAD-RAG’s semantic categories,
to support a fairer comparison between systems. concur-
rent_requests was set to 4 and temperature to 0.0, to
manage processing load and reduce variance across runs.
Queries were run using local search entity-neighborhood
retrieval, the mode most comparable to CAD-RAG’s
targeted graph traversal.
HippoRAG Configuration.HippoRAG was in-
dexed on the full four-meeting corpus using its native
pipeline. Open Information Extraction (OpenIE) is used
to extract (subject, predicate, object) triples from each
passage, followed by synonymy linking to merge phrase
nodes that refer to the same underlying entity across
different surface forms. This differs structurally from
CAD-RAG’s GLiNER-based extraction, which operates
over a fixed, predefined entity taxonomy: HippoRAG’s
OpenIE step is schema-free, identifying noun phrases
and relations without a constrained category set, trading
extraction consistency for broader coverage. Retrieval
is performed via personalized PageRank over the re-
sulting graph, rather than the BFS traversal used by
CAD-RAG.
To isolate architectural differences from confound-
ing variables introduced by model choice, several com-
ponents were matched to CAD-RAG’s configuration
wherever possible. OpenIE and synonymy detection
used the same LLM as CAD-RAG and GraphRAG,
Llama-3.3-70B-Instruct-Turbo via DeepInfra. The em-
bedding model was set to Contriever, a roughly 110-
million-parameter BERT-based encoder, in place of Hip-
poRAG’s default NV-Embed-v2 (7B); this kept the em-
bedding backbone in a comparable weight class to CAD-
RAG’s SBERT, rather than introducing a large-model
advantage unrelated to retrieval architecture itself.
The corpus was constructed as one passage per ASR-
diarized transcript segment, prefixed with speaker iden-
tity, to preserve the same conversational context avail-
able to CAD-RAG’s extractor. Indexing was performed
on Kaggle rather than the local machine, due to a Win-
dows incompatibility that prevented local indexing, re-
quiring a two-notebook split to complete the process.
The Contriever embedding model cache was stabilized
as a private Kaggle dataset to avoid repeated downloads
across sessions.
4.3. QA Benchmark Construction
A cross-meeting question answering benchmark was con-
structed to evaluate all three systems on a common,
controlled set of questions. Questions were generated
from the raw ASR-derived transcripts with LLM as-
sistance. The final benchmark contains 32 questions
5

spanning six question types: fact_lookup, evolution,
contradiction_resolution, causal_rationale, aggregation,
and negation_unresolved_item.
Eachquestionwastaggedwithitshopdistance(1-hop,
2-hop, 3-hop) which is the number of reasoning steps
required to reach the answer. This allowed performance
to be analyzed not only by question type but also by
reasoning complexity. Each question was additionally
annotated with its ground-truth evidence span, the spe-
cific passage or passages in the transcripts that support
the correct answer, to support both scoring and error
analysis.
4.4. LLM-as-Judge Framework
Following the coarse scoring approach motivated in Sec-
tion 2.4, each system’s answer is scored on a 0/1/2 scale
by an LLM judge, given the question, its question type
and hop distance, the ground-truth answer and sup-
porting evidence, and the system’s generated answer.
The judge is explicitly instructed to evaluate factual cor-
rectness and completeness relative to the ground truth,
rather than writing quality or fluency.
A score of 0 (incorrect) is assigned when the answer
is factually wrong, contradicts the ground truth, or con-
fidently asserts something as resolved when the ground
truth indicates it was never resolved — a distinction par-
ticularly relevant for negation_unresolved_item ques-
tions, where fabricating a resolution is treated as a
clear failure rather than a partial success. A score
of 1 (partially correct) is assigned when the answer is
broadly in the right direction but is incomplete, misat-
tributes the information to the wrong meeting, or lacks
correct provenance despite the core claim being right;
for aggregation questions specifically, this includes find-
ing only some of the required items rather than all of
them. A score of 2 (fully correct) requires the answer to
match the ground truth’s content and, where relevant,
correctly identify which meeting the information came
from, with aggregation questions requiring a complete
list and negation_unresolved_item questions requiring
a correct statement of absence rather than a fabricated
answer.
The judge is additionally given type-specific evalua-
tion guidance for each of the six question types, so that
scoring criteria reflect what actually matters for that
type of reasoning — for example, evolution questions
must capture the change between a before-state and
an after-state rather than a single snapshot, contradic-
tion_resolution questions must identify how a conflict
was resolved rather than simply restating both sides,
and causal_rationale questions must capture the rea-
son actually stated in the transcripts rather than a
plausible-sounding but unsupported explanation.
The judge is prompted to return its output as a struc-
tured object containing a short justification followed by
the numeric score, with the justification written first so
that the scoring decision follows from an explicit compar-
isonagainstthegroundtruth, ratherthanbeingassertedwithout reasoning. This is the feedback-before-verdict
scoring pattern used in prior LLM-as-judge evaluation
work (Thonet et al., 2024).
Finally, to validate the LLM-as-a-judge scores, a hu-
man revision step was added. A human annotator,
independent of the pipeline’s development, reviewed the
same outputs using exactly the same evaluation criteria
and rubric given to the LLM judge. The annotator saw
the same inputs and scored each output on the same
scale, without access to the LLM judge’s scores, so the
two sets of ratings could be compared directly. This lets
us check whether the automated judge’s assessments
agree with human judgement and reveals where the two
diverge.
5. Results
5.1. Word Count per RAG system
Answer length varied substantially across systems.
Overall mean answer length was 9.03 words for Hip-
poRAG, 84.03 words for CAD-RAG, and 264.88 words
for GraphRAG. CAD-RAG’s answers were roughly
9.3 times longer than HippoRAG’s, and GraphRAG’s
roughly 29.3 times longer. Broken down by hop distance,
HippoRAG and GraphRAG produced longer answers as
hop distance increased, consistent with more retrieved
evidence being incorporated into the answer as question
complexity grows.
Table 2:Average Word Count by RAG system
# Hops Hippo CAD Graph
1-hop 3.00 52.13 240.75
2-hop 5.18 100.27 269.82
3-hop 16.00 89.92 275.54
Overall 9.03 84.03 264.88
5.2. QA accuracy by question type
Across the 32-question cross-meeting benchmark,
GraphRAG achieved the highest mean score under both
scoring methods (LLM judge: 0.75; human: 1.03). Un-
der the LLM judge, HippoRAG (0.63) narrowly outper-
formed CAD-RAG (0.59); under human scoring, the
performance reversed (0.66 CAD-RAG vs. 0.59 Hip-
poRAG). Overall, these numbers may indicate these
two architectures perform comparably.
Broken down by question type, GraphRAG’s lead was
most pronounced on aggregation (1.00 vs. CAD-RAG
0.40, HippoRAG 0.20 by LLM judge, with a similar
pattern under human scoring) and fact_lookup (0.86
vs. CAD-RAG 0.71, HippoRAG 0.29 by LLM judge,
with a similar pattern under human scoring). Evolution
achieved the second-highest overall mean score of any
question type across the benchmark, behind only nega-
tion_unresolved_item. All three systems scored highest
6

Table 3:LLM Score of RAG by Question Type
Question Type # Q Hippo CAD Graph AVG
Aggregation 5 0.20 0.40 1.00 0.53
Causal Rationale 6 0.33 0.33 0.33 0.33
Contradiction Resolution 4 0.50 0.25 0.50 0.42
Evolution 5 1.00 0.40 0.60 0.67
Fact Lookup 7 0.29 0.71 0.86 0.62
Negation / Unresolved 5 1.60 1.40 1.20 1.40
Overall 32 0.63 0.59 0.75 0.66
Table 4:Human Score of RAG by Question Type
Question Type # Q Hippo CAD Graph AVG
Aggregation 5 0.20 0.40 1.20 0.60
Causal Rationale 6 0.17 0.33 1.00 0.50
Contradiction Resolution 4 0.50 0.50 0.50 0.50
Evolution 5 1.00 0.40 0.80 0.73
Fact Lookup 7 0.29 0.71 1.00 0.67
Negation / Unresolved 5 1.60 1.60 1.60 1.60
Overall 32 0.59 0.66 1.03 0.76
on negation_unresolved_item (n = 5) of any question
type under the LLM judge (CAD-RAG 1.40, HippoRAG
1.60, GraphRAG 1.20); under human scoring, all three
systems scored identically at 1.60
6. Discussion
6.1.Pre-Synthesis timing might explain
GraphRAG’s lead
GraphRAG’s overall lead is best explained by a differ-
ence in when synthesis occurs in the pipeline, rather
than by any difference in underlying model capabil-
ity: all three systems generate answers using the same
base LLM (Llama-3.3-70B-Instruct-Turbo). CAD-RAG
and HippoRAG both retrieve comparatively raw mate-
rial (subgraph passages and entity/phrase-node paths,
respectively) and defer synthesis to generation time,
leaving the generator to assemble a coherent answer
from fragmentary evidence. GraphRAG’s community
summarization approach (Edge et al., 2024) performs
a substantial part of the synthesis work at indexing
time, meaning it is often surfacing an already-coherent
narrative rather than constructing one from scratch at
query time. This advantage is clearest on aggregation
(GraphRAG 1.00 vs. CAD-RAG 0.40, HippoRAG 0.20
by LLM judge; a similar pattern under human scoring)
and fact_lookup (0.86 vs. 0.71 vs. 0.29) — question
typesthatrewardcompletenessacrossmultiplementions
rather than single-fact precision.
6.2. The cost of pre-synthesis is verbosity
This advantage comes with a measurable cost in an-
swer length. Overall mean answer length was 9.03
words for HippoRAG, 84.03 words for CAD-RAG, and
264.88 words for GraphRAG. CAD-RAG’s answers
were roughly 9.3 times longer than HippoRAG’s, and
GraphRAG’s roughly 29.3 times longer. HippoRAG andGraphRAG produced longer answers as hop distance
increased, consistent with more retrieved evidence be-
ing synthesized into the answer as question complexity
grows. HippoRAG’s low word count should not be read
as a sign of concise, high-quality answers in isolation: a
substantial portion of its short outputs are null or near-
null ("None") responses arising from retrieval failure
rather than deliberate brevity.
6.3.Corpus structure explains strength on evo-
lution
Evolution achieved the second-highest overall mean
score of any question type across the benchmark, behind
only negation_unresolved_item. This is more plausibly
explained by the structure of the AMI Meeting Corpus
itself than by any one system’s design. The ES2006a–d
meetings follow an inherently iterative, sequential de-
sign process — functional design, conceptual design,
and detailed design are each revisited across four sepa-
rate meetings, with earlier proposals explicitly revised
or replaced later on. Evolution is therefore not a rare
or subtle discourse pattern that a system must work
hard to detect — it is close to the dominant narrative
shape of the corpus, with before/after states typically
stated as clear, separable facts at different timestamps
rather than requiring inference. This favorable data
structure likely raises the ceiling for this question type
independent of retrieval architecture
6.4.Negation handling is a shared strength in
all three systems
All three systems scored highest on nega-
tion_unresolved_item (n = 5) of any question
type under the LLM judge (CAD-RAG 1.40, Hip-
poRAG 1.60, GraphRAG 1.20). Under human scoring,
this result becomes even more striking: all three
systems score identically at 1.60. This convergence
under human judgment supports the interpretation
that all three architectures are relatively capable of
recognizing and correctly reporting the absence of a
resolution rather than fabricating one, and that this is
a genuine shared strength rather than an artifact of any
single system’s tendency toward short or null answers.
6.5.The LLM Judge is reliable for identifying
the top system, not for close comparisons
At the aggregate level, the LLM judge and the human
rater agree that GraphRAG performs best (LLM 0.75
vs. human 1.03). They differ in two respects. First,
the human rater scored GraphRAG substantially higher
than the LLM judge did (a gap of 0.28 on the 0–2 scale),
most visibly on causal_rationale (0.33 vs. 1.00). Sec-
ond, they order the other two systems differently (LLM:
HippoRAG 0.63 > CAD-RAG 0.59; human: CAD-RAG
0.66 > HippoRAG 0.59). The differences between these
7

two systems are small (0.04 and 0.07) and, with 32 ques-
tions, should not be interpreted as a meaningful ranking
under either method. The LLM judge therefore appears
reliable for identifying the clearly strongest system at
this study’s scale, but its scores should be treated with
caution when systems are close.
7. Future Work
Testing whether synthesis timing alone drives
the performance gap. This study’s central finding is
that GraphRAG’s advantage stems from when synthesis
happens, not model capability (Section 6.1). Evaluating
an approach like LazyGraphRAG, which defers summa-
rization to query time rather than performing it upfront,
would help isolate how much of this gap is attributable
to synthesis timing alone.
Scaling GraphRAG to a larger, more varied
corpus.GraphRAG was indexed locally on CPU un-
der configuration constraints (Section 4.2), across only
four related meetings. Testing whether its community-
summarization advantage holds on larger or more varied
meeting corpora would clarify how well this finding
generalizes.
Strengthening judge reliability.The LLM judge
and the human rater agreed on the top-ranked sys-
tem but diverged in score magnitude (notably for
GraphRAG) and in the ordering of the two lower-ranked
systems. A larger human-verification study, with mul-
tiple annotators and a formal agreement measure, fo-
cused specifically on close comparisons between systems,
would clarify how much weight to place on small score
differences.
Improving benchmark rigor. A manually-sourced
question subset, verified independently of any system’s
own extraction pipeline, would further reduce the risk
of benchmark bias noted in Section 3.4.
Validating transcript quality formally.Tran-
script quality was assessed qualitatively rather than
via word error rate (WER) against AMI’s manual tran-
scripts. A formal WER baseline, paired with entity-level
extractionaccuracycomparison, wouldisolatehowmuch
of CAD-RAG’s performance is attributable to the ASR
pipeline itself.
Extending toward the broader VRI vision.This
report scoped its contribution to CKG-based RAG re-
trieval (Section 1.3). The broader vision — RLHF-based
decision support and a human-in-the-loop framework —
remains open, with a lightweight agent demo wrapping
CAD-RAG as a natural first step.
References
Amouyal, S. J., Rubin, O., Yoran, O., Wolfson, T., &
Herzig, J. (2022). Qampari: : An open-domain
question answering benchmark for questions
with many answers from multiple paragraphs.arXiv.org. https://doi.org/10.48550/ARXIV.
2205.12665
Bredin, H. (2023). Pyannote.audio 2.1 speaker diariza-
tion pipeline: Principle, benchmark, and recipe.
Proc. INTERSPEECH 2023, 1983–1987. https:
//doi.org/10.21437/Interspeech.2023-105
Edge, D., Trinh, H., Cheng, N., Bradley, J., Chao, A.,
Mody, A., Truitt, S., & Larson, J. (2024). From
local to global: A graph rag approach to query-
focused summarization.arXiv.org. https://doi.
org/10.48550/ARXIV.2404.16130
Golany, L., Galgani, F., Mamo, M., Parasol, N., Vands-
burger, O., Bar, N., & Dagan, I. (2024). Ef-
ficient data generation for source-grounded
information-seekingdialogs:Ausecaseformeet-
ing transcripts. https://doi.org/10.18653/V1/
2024.FINDINGS-EMNLP.106
Gu, Y., Gutiérrez, B. J., Shu, Y., Su, Y., & Yasunaga,
M. (2024). Hipporag: Neurobiologically inspired
long-term memory for large language models.
https://doi.org/10.52202/079017-1902
Guo, Z., Xia, L., Yu, Y., Ao, T., & Huang, C. (2024).
Lightrag: Simple and fast retrieval-augmented
generation.arXiv.org. https://doi.org/10.
48550/ARXIV.2410.05779
Gutiérrez, B. J., Shu, Y., Qi, W., Zhou, S., & Su, Y.
(2025). From rag to memory: Non-parametric
continual learning for large language models.
arXiv (Cornell University). https://doi.org/10.
48550/ARXIV.2502.14802
Han, H., Shomer, H., Wang, Y., Yuan, L., Guo, K.,
Hua, Z., Long, B., Liu, H., & Tang, J. (2025).
Rag vs. graphrag: A systematic evaluation and
key insights.arXiv (Cornell University). https:
//doi.org/10.48550/ARXIV.2502.11371
Ho, X., Nguyen, A. T. V., Sugawara, S., & Aizawa, A.
(2020). Constructing a multi-hop qa dataset for
comprehensive evaluation of reasoning steps.In-
ternational Conference on Computational Lin-
guistics. https://doi.org/10.18653/V1/2020.
COLING-MAIN.580
Kang, J., Vartampetian, M., Herron, F. E., Zhou,
Y., Fabre, D., & González-Sáez, G. (2025).
Getalp@automin 2025: Leveraging rag to an-
swer questions based on meeting transcripts.
arXiv.org. https://doi.org/10.48550/ARXIV.
2508.00476
Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin,
V.,Goyal,N.,Küttler,H.,Lewis,M.,Yih,W. -t.,
Rocktäschel, T., Riedel, S., & Kiela, D. (2020).
Retrieval-augmented generation for knowledge-
intensive nlp tasks.arXiv: Computation and
Language.
Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilac-
qua, M., Petroni, F., & Liang, P. (2023). Lost
in the middle: How language models use long
contexts.Transactions of the Association for
8

Computational Linguistics. https://doi.org/10.
1162/TACL_A_00638
McCowan, I., Carletta, J., Kraaij, W., Ashby, S., Bour-
ban, S., Flynn, M., Guillemot, M., Hain, T.,
Kadlec, J., Karaiskos, V., Kronenthal, M., Lath-
oud, G., Lincoln, M., Lisowska, A., Post, W. M.,
Reidsma, D., & Wellner, P. (2005). The ami
meeting corpus.
Nedoluzhko, A. A., Singh, M., Hledíková, M., Ghosal,
T., & Bojar, O. (2022). Elitr minuting corpus:
A novel dataset for automatic minuting from
multi-party meetings in english and czech.In-
ternational Conference on Language Resources
and Evaluation.
Peng, B., Zhu, Y., Liu, Y., Bo, X., Shi, H., Hong, C.,
Zhang, Y., & Tang, S. (2024). Graph retrieval-
augmented generation: A survey.arXiv.org.
https://doi.org/10.48550/ARXIV.2408.08921
Prasad, A., Bui, T., Yoon, S., Deilamsalehy, H., Der-
noncourt, F., & Bansal, M. (2023). Meetingqa:
Extractive question-answering on meeting tran-
scripts.Annual Meeting of the Association for
Computational Linguistics. https://doi.org/10.
18653/V1/2023.ACL-LONG.837
Rajpurkar, P., Jia, R., & Liang, P. (2018). Know what
you don’t know: Unanswerable questions for
squad.Annual Meeting of the Association for
Computational Linguistics. https://doi.org/10.
18653/V1/P18-2124
Şakar, T., & Emekci, H. (2025). Maximizing rag effi-
ciency: A comparative analysis of rag methods.
Natural Language Processing. https://doi.org/
10.1017/NLP.2024.53
Thonet,T.,Rozen,J.,&Besacier,L.(2024).Elitr-bench:
A meeting assistant benchmark for long-context
language models.arXiv.org. https://doi.org/10.
48550/ARXIV.2403.20262
Trivedi, H., Balasubramanian, N., Khot, T., & Sabhar-
wal, A. (2021). Musique: Multihop questions via
single-hop question composition.arXiv (Cor-
nell University). https://doi.org/10.48550/
ARXIV.2108.00573
Xu, D., Chen, W., Peng, W., Zhang, C., Xu, T., Zhao,
X., Wu, X., Zheng, Y., Wang, Y., & Chen, E.
(2024). Large language models for generative
information extraction: A survey.Frontiers of
Computer Science,18(6), 186357. https://doi.
org/10.48550/ARXIV.2312.17617
Yang, Z., Qi, P., Zhang, S., Bengio, Y., Cohen, W. K.,
Salakhutdinov, R., & Manning, C. (2018). Hot-
potqa: A dataset for diverse, explainable multi-
hop question answering.Conference on Empir-
ical Methods in Natural Language Processing.
https://doi.org/10.18653/V1/D18-1259
Zaratiana, U., Pasternak, G., Boyd, O., Hurn-Maloney,
G., & Lewis, A. (2025). Gliner2: An efficient
multi-task information extraction system withschema-driven interface.arXiv.org. https://doi.
org/10.48550/ARXIV.2507.18546
Zaratiana, U., Tomeh, N., Holat, P., & Charnois, T.
(2023). Gliner: Generalist model for named en-
tity recognition using bidirectional transformer.
North American Chapter of the Association for
Computational Linguistics. https://doi.org/10.
48550/ARXIV.2311.08526
Zhang, Q., Chen, S., Bei, Y., Yuan, Z., Zhou, H., Hong,
Z., Dong, J., Chen, H., Chang, Y., & Huang, X.
(2025). A survey of graph retrieval-augmented
generation for customized large language mod-
els.arXiv.org. https://doi.org/10.48550/
ARXIV.2501.13958
Zheng, L., Chiang, W. -L., Sheng, Y., Zhuang, S., Wu,
Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing,
E. P., Zhang, H., Gonzalez, J. E., & Stoica, I.
(2023). Judging llm-as-a-judge with mt-bench
and chatbot arena.arXiv.org. https://doi.org/
10.48550/ARXIV.2306.05685
Zhong, M., Yin, D., Yu, T., Zaidi, A., Mutuma, M.,
Jha, R., Awadallah, A. H., Çelikyılmaz, A., Liu,
Y., Qiu, X., & Radev, D. (2021). Qmsum: A
new benchmark for query-based multi-domain
meeting summarization.arXiv: Computation
and Language. https://doi.org/10.18653/V1/
2021.NAACL-MAIN.472
9