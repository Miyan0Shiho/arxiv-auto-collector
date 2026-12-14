# R3Trace: Inspectable Long-Context Reasoning with Evidence Attribution

**Authors**: Michael Theologitis, Brooke Fisher, Haemin Choi, Hoda Ayad, Dean Light, Benjamin Newman, Shuyue Stella Li, Tanu Mitra, Dan Suciu, Yulia Tsvetkov

**Published**: 2026-12-11 15:41:54

**PDF URL**: [https://arxiv.org/pdf/2612.18709v1](https://arxiv.org/pdf/2612.18709v1)

## Abstract
AI systems are increasingly able to navigate and reason over vast collections of text to produce grounded answers with supporting evidence. As a result, there is growing interest in using them to support knowledge work in high-stakes domains: physicians can use them to better advise patients, lawyers to build legal arguments for clients, and journalists to report on matters of public interest. Yet, understanding how these systems combine or discard information to arrive at an answer requires considerable technical expertise. In this work, we introduce R3Trace, an AI tool that combines strong reasoning and evidence attribution capabilities over large corpora with an interactive interface that makes the intermediate steps inspectable to non-technical professionals. R3Trace builds on recent advances in context organization with a novel multi-stage evidence attribution pipeline that decomposes attribution into smaller, per-document tasks. We evaluate R3Trace against deep research agents, coding agents, and RAG baselines on a QA benchmark over 1.4M tokens of news articles. Across four Gemma-4 models, R3Trace improves over the strongest baseline by an average of 20% in answer accuracy, 12% in evidence F1, and 28% in evidence recall. Finally, to make our work broadly accessible, we provide R3Trace as a standalone app for both Windows and macOS and release the code under the MIT License.

## Full Text


<!-- PDF content starts -->

R3TRACE: Inspectable Long-Context Reasoning with Evidence Attribution
Michael Theologitis1, Brooke Fisher1, Haemin Choi1
Hoda Ayad1, Dean Light1, Benjamin Newman1, Shuyue Stella Li1
Tanu Mitra1, Dan Suciu1, Yulia Tsvetkov1
1University of Washington
Seattle, WA, USA
mthe@cs.washington.edu
Abstract
AI systems are increasingly able to navigate
and reason over vast collections of text to pro-
duce grounded answers with supporting evi-
dence. As a result, there is growing interest
in using them to support knowledge work in
high-stakes domains: physicians can use them
to better advise patients, lawyers to build le-
gal arguments for clients, and journalists to
report on matters of public interest. Yet, un-
derstanding how these systems combine or dis-
card information to arrive at an answer requires
considerable technical expertise. In this work,
we introduce R3TRACE, an AI tool that com-
bines strong reasoning and evidence attribu-
tion capabilities over large corpora with an in-
teractive interface that makes the intermediate
steps inspectable to non-technical professionals.
R3TRACEbuilds on recent advances in context
organization with a novel multi-stage evidence
attribution pipeline that decomposes attribution
into smaller, per-document tasks. We evaluate
R3TRACEagainst deep research agents, coding
agents, and RAG baselines on a QA benchmark
over 1.4M tokens of news articles. Across four
Gemma-4 models, R3TRACEimproves over
the strongest baseline by an average of 20% in
answer accuracy, 12% in evidence F1, and 28%
in evidence recall. Finally, to make our work
broadly accessible, we provide R3TRACEas a
standalone app for both Windows and macOS
and release the code under the MIT License.
/gl⌢beDemoMac app/windowsWindows app
♂play-circleVideo
 PyPI/githubCode/githubEval Code
1 Introduction
AI tools hold great promise for professionals who
routinely work with large document collections,
from physicians reviewing medical literature and
patient records (Kosuri et al., 2026; Chung et al.,
2026) to lawyers examining case files (Magesh
et al., 2025), and journalists making sense of public
records (Nguyen et al., 2026). In these high-stakedomains, providing an answer alone is simply not
enough. These professionals need to see the evi-
dence supporting an answer, understand how infor-
mation from different sources was combined (or
discarded), and be able to explore the intermedi-
ate steps (Kim et al., 2025; Warren et al., 2025).
They need to remain in control of their work: to
be able to audit the AI tool, exercise their own
professional judgment, and stand behind their deci-
sions (Magesh et al., 2025; Nishal et al., 2026).
Advances in AI, both in industry and academia,
have given rise to remarkably capable systems
for information-seeking tasks. Deep research
agents (OpenAI, 2025; Shao et al., 2026) and cod-
ing agents (Anthropic, 2026; Google, 2026; Wang
et al., 2025) can search through vast document col-
lections to answer complicated questions while pro-
viding supporting evidence to users. Still, these sys-
tems are notoriously difficult to inspect (Arcuschin
et al., 2026): their reasoning processes are either
hidden or require considerable technical expertise
to understand (e.g., long and complex trajectories;
Zhang et al., 2025b). This makes it difficult for
professionals to have confidence in the answers
they receive. Worse yet, many promising advances
remain confined to academic papers and GitHub
repositories, which are largely inaccessible to the
very people who could benefit from them.
In this work, we introduce R3TRACE, an AI
tool for QA over very large document collections
that requires no technical expertise to use or audit.
It provides an interactive workspace where users
can import their documents and ask questions over
them, explore intermediate artifacts, inspect their
contents, and trace answers back to source passages
through a visual dependency graph (§2 and §3).
R3TRACEextends the context organization
method of Theologitis et al. (2026) with a novel
multi-stage evidence attribution pipeline (§4).
More specifically, each intermediate artifact (e.g.,
a summary) is paired with its supporting source
arXiv:2612.18709v1  [cs.CL]  11 Dec 2026

quotes and its dependencies on previous artifacts.
This allows R3TRACEto decompose evidence at-
tribution into smaller, per-document tasks and re-
cursively trace the artifacts used in the final answer
back to their supporting source passages. To assess
its effectiveness, we evaluate R3TRACEagainst
deep research agents, coding agents, and RAG base-
lines on a QA benchmark over roughly 1.4M tokens
of news articles (Banerjee et al., 2026). Across
four Gemma-4 models (Gemma Team et al., 2026),
R3TRACEimproves over the strongest baselines by
an average relative gain of 20% in answer accuracy,
12% in evidence F1, and 28% in evidence recall,
all while remaining inspectable (§5).
Finally, to make R3TRACEaccessible to non-
technical professionals, we provide standalone
apps for macOS and Windows. And, throughout
the rest of the paper, we follow one such profes-
sional: a journalist using R3TRACEto investigate a
real-world question over a large collection of public
records from the local government of Seattle.
2 Representative Use Case
In the 2025–2026 school year, 53 of Seattle’s public
schools did not provide free meals to all students,
leaving more than 6,800 “food-insecure” students
(i.e., those whose families do not have reliable ac-
cess to food) without breakfast and lunch (Jarrett,
2026). In April 2026, just months into her first term,
Mayor Katie Wilson promised“free school meals
to every student in every school, starting this fall”
(Seattle Office of the Mayor, 2026), a glimmer of
hope to many families. Nevertheless, fulfilling this
promise involves navigating several layers of lo-
cal government: the City Council must agree on
a funding plan and may amend the Mayor’s pro-
posal, the necessary funds must be allocated to the
Office of Sustainability and Environment, and the
school district (a separate government with its own
elected board) must enter into an agreement with
the city. Most of these discussions and decisions
take place in public meetings, and the records are
publicly available: from City Council amendments
and voting records to weekly meeting minutes, staff
memos, budget tables, and press releases.
Consider a local journalist in September 2026
who, as the new school year begins, wants to find
out whether the Mayor has fulfilled her promise
and, if so, how. As illustrated in Figure 1, she down-
loads all publicly available records from the gov-
ernment bodies for the period of April–September.
This results in 449 documents with a total of 1.4M
Download data
City Council
council.seattle.gov
seattle.legistar .com
Mayor
wilson.seattle.gov
Seattle Public Schools
seattleschools.or g
Sustainability Office
greenspace.seattle.gov449 docs  (1.4M tokens  total)
seattle-r ecords
Name Files
▼ seattle-r ecords 449
city-council 291
822026-04-29_council-riv…
2026-04-29_council-str…
289 mor e…
▶ school-district
▶ sustainability-of fice 22
r3trace 449 documents ready settings   theme · light
1new · 449 files + chat files
›
gemma-4-26B-A4B-it ▾ ask ⏎Open R3TRACE , drag folder , ask 2
What happened with Mayor
Wilson’ s promise of free
food for all Seattle public
school students, and how
will Seattle pay for it?I remember that Mayor Wilson
promised free meals for all students in
Seattle's public schools. I wonder if
that actually happened, given Seattle's
budget problems.
1
54
seattle-r ecords
city-council
mayor2026-04-29_council-riv…
2026-04-29_council-str…
289 mor e files
school-district
sustainability-of fice▶ mayor▼
Figure 1: A motivating use case: a journalist collects
public records from four government bodies in Seattle,
imports them into R3TRACE, and asks a question about
the Mayor’s promise of free school meals in Fall 2026.
tokens (i.e., roughly 2k pages). In using AI to make
sense of this large corpus, she wants to remain in
control of her investigation (Nishal et al., 2026):
she needs to be able to verify its answers against the
original records (Wolfe and Mitra, 2024; Nguyen
et al., 2026) and understandhowit arrived at its
conclusions andwhyit used specific evidence (War-
ren et al., 2025). We show how R3TRACEsupports
this kind of workflow in the following sections.
3 Investigative Workflow and Interface
The R3TRACEworkspace consists of two tightly
integrated components: an interactive canvas on
the left for exploring documents, inspecting inter-
mediate artifacts, and tracing evidence, along with
a chat interface on the right for asking questions
and viewing evidence-linked answers (Figure 2).
3.1 Getting Started
Returning to our use case (Figure 1), the journal-
ist has organized the collected public records into
folders and subfolders for easier navigation.
Importing Files.To begin her investigation in

Figure 2: The R3TRACEworkspace during the Seattle meals investigation. The interactive canvas (left) visualizes
documents, intermediate artifacts, and their dependencies, while the chat interface (right) shows evidence-linked
answers. Orange paths trace evidence for the full answer, while blue paths trace evidence for specific answer spans.
R3TRACE, she simply drags and drops the entire
folder onto the interactive canvas on the left (see
Figure 1). As the documents are imported, the
workspace preserves their original directory hierar-
chy, allowing her to navigate the collection just as
she had organized it on her computer.
Users can also import individual files or com-
pressed archives. The workspace supports a six-
teen file formats, ranging from plain text, PDFs,
and Word to structured data and web pages (§A).
Asking Questions.The right-hand panel provides
a familiar chat interface for asking questions over
the document collection. For example, the jour-
nalist asks how Seattle plans to fund free school
meals. Users can also explore different questions
in separate tabs or ask follow-up questions.
3.2 Tracing and Inspecting Evidence
Once an answer is generated, the R3TRACEcanvas
highlights its supporting evidence paths in orange,
connecting the answer through intermediate arti-
facts to verbatim quotes from the source documents
(see Figure 2). To inspect the evidence behind a
specific part of the answer, users can hover over
an underlined span to highlight its evidence path
in blue. The interactive canvas also allows users to
explore how information flows through intermedi-ate representations (e.g., summaries and structured
artifacts) to the final answer. They can hover over
individual artifacts to highlight their dependencies
or click on them to inspect their contents (Figure 4).
For example, in the Seattle school meals ques-
tion, R3TRACEexplains that the Mayor and City
Council agreed to provide“free school meals
in the 2026-2027 school year using one-time
funds”, with later funding from the FEPP Levy.
The journalist can click on this statement to
open a preview of the source document (i.e.,
“2026-07-26_mayor...pdf ”), with the verbatim
passage highlighted in blue (Figure 2). This al-
lows her to verify the answer against the source
text. She can also delve deeper by clicking on the
intermediate summary to see what information the
LM extracted and why, as shown in Figure 4(f).
4 System Design
R3TRACEbuilds on the context organization
pipeline introduced in R3CON(Theologitis et al.,
2026), extending it with mechanisms for scalable
document processing and evidence attribution.
4.1 Context Organization Pipeline
We first summarize the three-phase pipeline of
R3CON, which forms the basis of R3TRACE.

Iterative Summarization.Given a question and a
collection of files, R3TRACEprocesses the docu-
ments in parallel through multiple rounds of task-
specific summarization (Dang, 2005). In the first
round, an LM generates a short summary (
)of
each document in parallel, focusing on information
relevant to the question (see Figure 2). In subse-
quent rounds, the LM revisits each document with
the summaries from previous rounds as additional
context to produce new, more informed summaries
(
). This is visualized by the dense, faint-grey
connections between successive rounds in Figure 2.
This iterative process allows R3TRACEto progres-
sively reinterpret the documents and connect inter-
dependent information across the context.
Structuring.Next, the LM proposes an arbitrary
task-specific Pydantic schema (
)to organize
information from the original documents. Given
this schema and the final-round summaries, the LM
parses each document in parallel via structured out-
puts (Geng et al., 2023; OpenAI, 2024), producing
structured artifacts of the source text (
 ).
Answer Synthesis.Finally, the collection of sum-
maries and structured artifacts is made available
for downstream reasoning (e.g., to a coding agent).
4.2 Scalable Processing
First, R3TRACEextends the original pipeline to
handle documents that exceed the LM’s context
window by recursively splitting them in half until
each part fits within the context window, and ingest-
ing them separately. This removes context window
constraints from input documents. We also prune
irrelevant documents: if a document produces an
empty summary in the second round onward, we
exclude it from all remaining steps.
4.3 Tracking Evidence Across Stages
To make the context organization pipeline in-
spectable, R3TRACEtracks supporting evidence
throughout its intermediate artifacts by recording
source-text quotes and dependencies between them.
This allows the generated answers to be traced back
to passages in the source documents (see Figure 3).
Summaries to Source Quotes.During the first
round, each LM call summarizes a single docu-
ment (
)and is also instructed to extract verbatim
quotes supporting it (Slobodkin et al., 2024). This
is a relatively simple task, as the LM only needs to
identify supporting quotes from asingledocument.
For example, the first summary ( id1) in Figure 3
q1
q2 id1
q1q2id4
id2q1id7
id4
q3
q4
q5 id2
q3q4id5
id1q5id8
id5
q6
id3
q6id6
id1, id2q6id9
id6❀q2
q4
q5
id5  id7
q1q2q3q4q5(a)(b)Docs1Summarization 2Structur e 3Answer
round 1 round 2Fine-Grained
Attribution
Coarse-Grained
AttributionFigure 3: Overview of evidence attribution across the
three stages of the R3TRACEsystem. As we discuss
in §4.3, intermediate artifacts record their supporting
source quotes ( qi) and/or references to earlier artifacts
they used ( idi). In the answering phase (§4.4), these
dependencies are traced recursively to collect supporting
source quotes (a), which are then narrowed down and
attributed to individual text spans in the answer (b).
has two supporting quotes:q 1andq 2.
In subsequent rounds, each document is reinter-
preted using summaries from the previous round
as additional context. The LM can therefore use in-
formation from other documents’ summaries when
reinterpreting its own document. To capture these
artifact dependencies, we assign unique IDs to each
summary and instruct the LM to return the IDs of
the summaries it used (Gao et al., 2023). Since
these IDs are known before generation, we con-
strain the output using a JSON schema enum contain-
ing only valid IDs. Each new summary (
)there-
fore retains both its 1direct supporting source-
text quotes and 2references to earlier summaries,
whose own evidence can be traced recursively to
the original documents. For example, summary
id5in Figure 3 is supported by a source quote ( q5)
and an earlier summary ( id1) which can in turn be
traced back to quotesq 1andq 2.
Matching Quotes to Source Passages.We do not
expect LMs to always be able to recite the source
quotes exactly—in fact, roughly 10% of all ex-
tracted quotes in our experiments do not exactly
match any passage in the source documents (Ta-
ble 2 in §C). There are several reasons for this,
from strange formatting introduced during PDF
conversion (e.g., many consecutive newlines and
whitespaces, broken ordering of text) to difficul-
ties with structured text. We therefore match each
extracted quote against the original document us-

ing a four-step procedure. Following Zhang et al.
(2026a), we first attempt exact matching, followed
by normalized matching (e.g., ignoring differences
in whitespace, capitalization, and punctuation) and
matching quotes containing ellipses. If these fail,
we use fuzzy string matching ( RapidFuzz from
Bachmann et al., 2026, with a similarity threshold
of 0.9) to locate the passage. Each successful match
is mapped back to its character offsets in the origi-
nal document, allowing the workspace to highlight
the corresponding source text (see Figure 2).
Structured Artifact Dependencies.After itera-
tive summarization, the LM uses the final-round
summaries to propose a schema (
)and populate
it for each document (
 ). Since these summaries
contain global information, we also instruct the LM
to return the IDs of the summaries it used to create
each structure, and store them alongside the artifact
(Figure 3). Each structured artifact also receives a
unique ID so it can be referenced in the answer.
4.4 Answer Evidence Attribution
Finally, the summaries from the last round and the
structured artifacts are used to generate the answer.
We instruct the LM to also return the IDs of the
artifacts it used. In Figure 3 these are the summary
id5and structured artifactid 7.
Coarse-Grained Attribution.We then trace these
IDs recursively through the dependency graph to
collect quotes from the source documents, which
is illustrated by the orange trail in Figure 3(a) and
Figure 2. This gives us a collection of quotes with
high recall (Table 3), covering both direct evidence
and contextual information supporting the answer.
Fine-Grained Attribution.To further identify
which quotes supportspecificparts of the answer,
we follow a post-hoc approach (Sancheti et al.,
2024; Ramu et al., 2024): we first use an LM to
split the answer into individual information units
(i.e., text spans), and then make parallel LM calls
to identify the quotes that directly support each one,
as illustrated in Figure 3(b). We can then construct
and highlight the evidence trail connecting each
text span in the answer to its supporting source
quotes through the dependency graph, as shown in
Figure 2 with the final sentence of the answer.
5 Evaluation
In this section, we aim to evaluate how well
R3TRACEcan attribute its answers to theright
source passages while maintaining the strong rea-soning capabilities of the original system.
5.1 Setup
Benchmarks.We use MultiHop-RAG (Tang and
Yang, 2024) in the evidence-based setting of Baner-
jee et al. (2026), which requires answering multi-
hop questions and citing the supporting sentences
from the source documents. We use the same sam-
ple of 200 questions, each requiring reasoning over
the corpus of 609 news articles (1.4M tokens).
Metrics.We first report answer accuracy. Fol-
lowing the guidelines of Schreieder et al. (2026),
we evaluate evidence quality with precision, recall,
and F1 against the gold evidence. For R3TRACE,
we evaluate the final fine-grained quotes (§4.4) and
discuss coarse-grained quotes in §C.
Baselines.We first evaluate the base LM with con-
text truncation following Bai et al. (2024, 2025).
We also adopt the RAG setup of Banerjee et al.
(2026) and evaluate it with varying numbers of
retrieved chunks ( K), up to the LM’s context
limit. We then include two competitive deep re-
search agents (Coelho et al., 2025) with citation
capabilities: DR-Tulu (Shao et al., 2026), and
GPT-Researcher (Elovic, 2026) with >30K GitHub
stars. Finally, we include OpenHands (Wang et al.,
2025), a widely adopted coding agent (>90K stars).
Models.We use four models from the Gemma
4 family (Gemma Team et al., 2026): E4B,12B,
26B-A4B , and 31B. For fair comparison, we also
evaluate DR-Tulu with its RL-trained backbone,
DR-Tulu-8B (Shao et al., 2026). We use OpenAI’s
text-embedding-3-largefor RAG embeddings.
5.2 Results
R3TRACEgives more accurate answers.As
shown in Table 1, R3TRACEconsistently achieves
the highest answer accuracy across all four Gemma
models, with improvements of up to +17.5 pp over
the strongest baselines.
R3TRACEimproves citation quality.R3TRACE
achieves the highest F1 score across all four
Gemma models, with improvements of up to
+9.8 pp over the strongest baselines. In particu-
lar, R3TRACEachieves substantially higher recall
on the three larger models, with improvements of
up to +22.1 pp. Finding the right evidence in long
contexts can be difficult even when the answer is
correct: for example, DR-Tulu achieves competi-
tive answer accuracy but struggles with citations.
R3TRACEachieves strong performance on both.

MethodAnswer
AccuracyEvidence (Quotes)
Precision Recall F1
Gemma-4-E4B(128K)
Full context†11.5 ±2.3 0.6 ±0.4 1.4 ±0.7 0.8 ±0.4
+ RAG@200 54.5 ±3.5 14.0 ±1.5 27.3 ±2.417.3 ±1.6
GPT-Researcher 59.5 ±3.5 17.8 ±1.4 51.5 ±2.324.1 ±1.5
DR-Tulu 39.5 ±3.5 2.6 ±0.5 8.2 ±1.4 3.8 ±0.7
OpenHands 4.0 ±1.4 2.9 ±0.9 4.3 ±1.0 2.9 ±0.7
R3TRACE(ours)75.5 ±3.0 24.3 ±2.1 39.1 ±2.325.4 ±1.8
Gemma-4-12B(256K)
Full context†13.5 ±2.4 0.9 ±0.4 2.1 ±0.8 1.2 ±0.4
+ RAG@600 51.0 ±3.5 15.5 ±1.7 27.1 ±2.318.3 ±1.8
GPT-Researcher 69.0 ±3.3 26.6 ±2.1 43.5 ±2.731.0 ±2.2
DR-Tulu 61.5 ±3.4 1.5 ±0.4 3.8 ±1.0 2.1 ±0.6
OpenHands 37.0 ±3.4 6.3 ±1.3 8.0 ±1.4 6.2 ±1.2
R3TRACE(ours)86.5 ±2.4 25.0 ±1.7 65.3 ±2.232.4 ±1.7
Gemma-4-26B-A4B(256K)
Full context†7.0 ±1.8 0.9 ±0.5 1.4 ±0.6 1.0 ±0.5
+ RAG@600 45.0 ±3.5 14.3 ±1.6 28.4 ±2.517.9 ±1.8
GPT-Researcher 62.5 ±3.4 23.8 ±2.0 40.2 ±2.728.4 ±2.1
DR-Tulu 69.0 ±3.3 2.8 ±0.7 5.8 ±1.3 3.2 ±0.7
OpenHands 49.5 ±3.5 12.8 ±1.5 24.8 ±2.115.1 ±1.5
R3TRACE(ours)82.5 ±2.7 31.9 ±1.9 62.3 ±2.238.2 ±1.8
Gemma-4-31B(256K)
Full context†24.0 ±3.0 1.9 ±0.5 3.4 ±0.8 2.1 ±0.6
+ RAG@600 66.5 ±3.3 29.1 ±2.1 49.8 ±2.734.5 ±2.2
GPT-Researcher 75.0 ±3.1 31.4 ±2.0 53.4 ±2.637.3 ±2.1
DR-Tulu 80.5 ±2.8 4.0 ±0.8 9.2 ±1.5 5.1 ±0.8
OpenHands 80.5 ±2.8 19.0 ±2.0 28.6 ±2.521.5 ±2.1
R3TRACE(ours)87.0 ±2.4 30.2 ±1.8 68.9 ±2.138.5 ±1.8
DR-Tulu-8B
DR-Tulu 66.5 ±3.3 3.8 ±0.4 21.1 ±1.96.3 ±0.7
Table 1: Results on MultiHop-RAG: accuracy and cita-
tion precision, recall, and F1 (%, with SEs in subscript).
†We truncate to fit the context window. For RAG, we
report the best-performing value ofK(see Figure 5).
6 Qualitative Analysis
Returning to our use case, the journalist wants to
know whether Mayor Wilson kept her promise
of free school meals and how the program will
be funded. As shown in Figure 2, R3TRACE
with Gemma-4-26B-A4B correctly identifies that an
agreement was reached to“begin universal free
school meals in the 2026-2027 school year”using
“one-time funds”. This is also confirmed by a recent
news article (Emerald City Wire staff, 2026).
To better understand the difficulty of this task,
we also evaluate Claude Code with Opus-5.5 and
Sonnet-5.5 at varying reasoning effort levels, and
run each configuration ten times. As shown in Fig-ure 6, we find that R3TRACEwith Gemma-4-31B
answers both parts of the question correctly in all
runs at a cost of just $0.47 per run. Claude Code
achieves the same score only with Sonnet at high
effort ($1.56) or Opus at medium or high effort
($2.74 and $4.02, respectively). We describe the
full experimental setup and results in §D.
7 Related Work
Deep research agents have become the go-to ap-
proach for answering complex questions with cita-
tions (Xi et al., 2026). Examples include NVIDIA’s
AI-Q (NVIDIA, 2026), OpenResearcher (Li et al.,
2026a), and many others (OpenAI, 2025; Shao
et al., 2026; Elovic, 2026; Li et al., 2026b; Haas
and Tadepalli, 2026). Nevertheless, providing ac-
curate, fine-grained citations remains challenging,
both in general-purpose QA (Zhang et al., 2025a;
Chuang et al., 2025; Wan et al., 2025) and in spe-
cialized domains such as scientific literature (Singh
et al., 2025; Asai et al., 2026; Joshi et al., 2026).
R3TRACEnot only improves the quality of cita-
tions, but also allows users to trace how the sup-
porting evidence was used to arrive at an answer.
Other systems have explored ways to make LM
outputs more inspectable (Liu et al., 2025; Levy
et al., 2026; Zhang et al., 2026b). Notably, Reason-
Graph (Li et al., 2025) visualizes generated reason-
ing steps as graphs, while PaperTrail (Martin-Boyle
et al., 2026) allows users to inspect the evidence
behind individual claims. R3TRACEbrings these
ideas together in an interactive workspace.
8 Conclusions
In this work, we introduce R3TRACE, an AI tool
for inspectable long-context reasoning that visu-
ally traces its answers back to supporting evidence.
R3TRACEoutperforms competitive deep research
agents in both citation quality and answer accu-
racy, all while remaining inspectable. We release
R3TRACEas a standalone app for both macOS and
Windows to enable real-world professionals reason
over large corpora, audit the answers they receive,
and ultimately remain in control of their work.
AI Use Statement
We used Claude Code to assist with writing code
for R3TRACE. All code was manually reviewed
by us, and each pull request was carefully audited
before merging. We also used ChatGPT for minor
grammatical edits to the manuscript. We take full
responsibility for the final content of this work.

Ethical Considerations
We host a public live demo of R3TRACEthat is
free to use (with API costs covered by us), requires
no account, and uses no cookies. In this section,
we describe our research data collection practices
and the measures we take to protect user privacy.
Voluntary Research Logging and Privacy.To
study real-world long-context reasoning and im-
prove R3TRACE, the demo offers optional re-
search logging approved by the University of
Washington’s Institutional Review Board (IRB;
STUDY00027246). Before starting a session, vis-
itors are shown a research use notice and choose
whether to opt in (confirming they are 18 or older)
or opt out. Visitors who opt out receive full ac-
cess to the demo without any research data being
retained: their uploaded documents, questions, and
answers exist only in an isolated session and are
deleted when the browser tab is closed or reloaded,
or after 30 minutes of inactivity. Opted-in visitors
may also opt out at any point during their session
to discard any data captured in that tab.
For visitors who opt in, we retain extracted docu-
ment text and filenames, submitted questions, inter-
mediate reasoning traces and answers, and session
and execution metadata (i.e., ephemeral per-tab ses-
sion IDs, consent records, model and software con-
figurations, timestamps, latencies, token counts, es-
timated API costs, and error logs), but not the orig-
inal binary files. We do not request names or email
addresses, nor do we record IP addresses. When
an opted-in session ends, its logs are encrypted
using public-key cryptography, with the private
key kept strictly offline by the research team—so
even the demo server cannot decrypt stored logs—
and the temporary session folder is immediately
deleted. Collected data are used solely for aca-
demic research, and only thoroughly de-identified,
non-private, and legally redistributable excerpts
may be included in future research publications.
Third-Party Processing and Sensitive Docu-
ments.Regardless of consent choice, document
content and questions submitted to the hosted demo
are sent to OpenAI’s API to generate answers. Al-
though we keep OpenAI data sharing disabled so
inputs are not used for model training, requests
remain subject to OpenAI’s API data retention pol-
icy. We therefore advise users against uploading
sensitive, confidential, or personally identifiable
documents to the hosted demo. Users working withsuch material can instead download the R3TRACE
app for macOS or Windows and use an LM of their
choice, either running it locally to keep all data
on-device or accessing it through an API with a
data retention policy that meets their needs.
References
Anthropic. 2026. Claude Code. Computer software.
Accessed: November 26, 2026.
Iván Arcuschin, Jett Janiak, Robert Krzyzanowski,
Senthooran Rajamanoharan, Neel Nanda, and Arthur
Conmy. 2026. Chain-of-thought reasoning in the
wild is not always faithful. InProceedings of the
43rd International Conference on Machine Learning,
volume 306 ofProceedings of Machine Learning
Research, pages 3354–3405. PMLR.
Akari Asai, Jacqueline He, Rulin Shao, Weijia Shi,
Amanpreet Singh, Joseph Chee Chang, Kyle Lo,
Luca Soldaini, Sergey Feldman, Mike D’Arcy, David
Wadden, Matt Latzke, Jenna Sparks, Jena D. Hwang,
Varsha Kishore, Minyang Tian, Pan Ji, Shengyan Liu,
Hao Tong, and 9 others. 2026. Synthesizing scientific
literature with retrieval-augmented language models.
Nature, 650(8103):857–863.
Max Bachmann, layday, thomasryde, dotlambda, Bruno
Verachten, Georgia Kokkinou, Henry Schreiner,
Jeppe Fihl-Pearson, dheeraj, Vioshim, pekkarr,
Michał Górny, Moshe Sherman, Cristian Le, Chris-
tian Clauss, Suryanshi, odidev, irapandey, glynn, and
10 others. 2026. rapidfuzz/rapidfuzz: Release 3.14.6.
Yushi Bai, Xin Lv, Jiajie Zhang, Hongchang Lyu,
Jiankai Tang, Zhidian Huang, Zhengxiao Du, Xiao
Liu, Aohan Zeng, Lei Hou, Yuxiao Dong, Jie Tang,
and Juanzi Li. 2024. Longbench: A bilingual, multi-
task benchmark for long context understanding. In
Proceedings of the 62nd Annual Meeting of the As-
sociation for Computational Linguistics (Volume 1:
Long Papers), ACL 2024, Bangkok, Thailand, Au-
gust 11-16, 2024, pages 3119–3137. Association for
Computational Linguistics.
Yushi Bai, Shangqing Tu, Jiajie Zhang, Hao Peng, Xi-
aozhi Wang, Xin Lv, Shulin Cao, Jiazheng Xu, Lei
Hou, Yuxiao Dong, Jie Tang, and Juanzi Li. 2025.
Longbench v2: Towards deeper understanding and
reasoning on realistic long-context multitasks. In
Proceedings of the 63rd Annual Meeting of the As-
sociation for Computational Linguistics (Volume 1:
Long Papers), ACL 2025, Vienna, Austria, July 27 -
August 1, 2025, pages 3639–3664. Association for
Computational Linguistics.
Debopriyo Banerjee, Owais Aijaz, Ahmer Tabassum,
Zhuohan Xie, Preslav Nakov, and Veselin Stoyanov.
2026. The bottleneck is retrieval, not reading: Di-
agnosing evidence-based generation with RAG for
long context question answering. InFindings of the
Association for Computational Linguistics: EMNLP

2026, pages 47578–47613, Budapest, Hungary. As-
sociation for Computational Linguistics.
Yung-Sung Chuang, Benjamin Cohen-Wang, Zejiang
Shen, Zhaofeng Wu, Hu Xu, Xi Victoria Lin,
James R. Glass, Shang-Wen Li, and Wen-tau Yih.
2025. Selfcite: Self-supervised alignment for con-
text attribution in large language models. InForty-
second International Conference on Machine Learn-
ing, ICML 2025, Vancouver, BC, Canada, July 13-19,
2025, volume 267 ofProceedings of Machine Learn-
ing Research. PMLR / OpenReview.net.
Philip Chung, Akshay Swaminathan, Alex J. Goodell,
Yeasul Kim, S. Momsen Reincke, Lichy Han, Ben
Deverett, Mohammad Amin Sadeghi, Abdel-Badih
Ariss, Marc Ghanem, David Seong, Andrew A. Lee,
Caitlin E. Coombes, Brad Bradshaw, Mahir A. Sufian,
Hyo Jung Hong, Teresa P. Nguyen, Mohammad R.
Rasouli, Komal Kamra, and 10 others. 2026. Veri-
fying facts in patient care documents generated by
large language models using electronic health records.
NEJM AI, 3(1):AIdbp2500418.
João Coelho, Jingjie Ning, Jingyuan He, Kangrui
Mao, Abhijay Paladugu, Pranav Setlur, Jiahe Jin,
Jamie Callan, João Magalhães, Bruno Martins, and
Chenyan Xiong. 2025. Deepresearchgym: A free,
transparent, and reproducible evaluation sandbox for
deep research.CoRR, abs/2505.19253.
Hoa Trang Dang. 2005. Overview of DUC 2005. In
Proceedings of the Document Understanding Confer-
ence, pages 1–12, Vancouver, Canada.
Assaf Elovic. 2026. GPT-Researcher. PyPI version
0.17.0 (GitHub release v3.8.0, commit 273a073).
Emerald City Wire staff. 2026. Seattle schools now
serve free meals to every student. Accessed: Novem-
ber 26, 2026.
Tianyu Gao, Howard Yen, Jiatong Yu, and Danqi Chen.
2023. Enabling large language models to generate
text with citations. InProceedings of the 2023 Con-
ference on Empirical Methods in Natural Language
Processing, EMNLP 2023, Singapore, December 6-
10, 2023, pages 6465–6488. Association for Compu-
tational Linguistics.
Gemma Team, Sherif El Abd, Vaibhav Aggarwal, Robin
Algayres, Alek Andreev, Olivier Bachem, Ian Bal-
lantyne, Cormac Brick, Victor C ˘arbune, Michelle
Casbon, Mayank Chaturvedi, Aditya Chawla, Vic-
tor Cotruta, Alice Coucke, Phil Culliton, Robert
Dadashi, Lucas Dixon, Mohamed Elhawaty, Utku
Evci, and 304 others. 2026. Gemma 4 technical re-
port.Preprint, arXiv:2607.02770.
Saibo Geng, Martin Josifoski, Maxime Peyrard, and
Robert West. 2023. Grammar-constrained decod-
ing for structured NLP tasks without finetuning. In
Proceedings of the 2023 Conference on Empirical
Methods in Natural Language Processing, EMNLP
2023, Singapore, December 6-10, 2023, pages 10932–
10952. Association for Computational Linguistics.Google. 2026. Google Antigravity. Computer software.
Accessed: November 26, 2026.
Lukas Haas and Srinivas Tadepalli. 2026. Deep research
max: A step change for autonomous research agents.
Accessed: December 1, 2026.
Haylee Jarrett. 2026. City announces universal school
meals, all-year preschool program, and more invest-
ments to make seattle affordable for families with
families, education, preschool, and promise (fepp)
levy. Accessed: November 23, 2026.
Harshit Joshi, Priyank Shethia, Jadelynn Dao, and Mon-
ica Lam. 2026. SLIDERS: Evidence synthesis with
autonomous database reconciliation for systematic re-
views. InThe Fortieth Annual Conference on Neural
Information Processing Systems.
Sunnie S. Y . Kim, Jennifer Wortman Vaughan, Q. Vera
Liao, Tania Lombrozo, and Olga Russakovsky. 2025.
Fostering appropriate reliance on large language mod-
els: The role of explanations, sources, and inconsis-
tencies. InProceedings of the 2025 CHI Conference
on Human Factors in Computing Systems, CHI ’25,
New York, NY , USA. Association for Computing
Machinery.
Sai Karthik Kosuri, Ankita Shashikant Bhosale, Michael
Glick, Alonso Carrasco-Labra, and Chris Callison-
Burch. 2026. EviStreams: Human-in-the-loop AI
data extraction for systematic reviews in medicine.
InProceedings of the 2026 Conference on Empirical
Methods in Natural Language Processing: System
Demonstrations, pages 759–770, Budapest, Hungary.
Association for Computational Linguistics.
Shahar Levy, Eliya Habba, Reshef Mintz, Barak
Raveh, Renana Keydar, and Gabriel Stanovsky. 2026.
Schematiq: From research question to structured data
through interactive schema discovery. InProceed-
ings of the 64th Annual Meeting of the Association
for Computational Linguistics (Volume 3: System
Demonstrations), ACL 2026, San Diego, California,
United States, July 2-7, 2026, pages 220–230. Asso-
ciation for Computational Linguistics.
Zhuofeng Li, Dongfu Jiang, Xueguang Ma, Haoxiang
Zhang, Ping Nie, Yuyu Zhang, Kai Zou, Jianwen Xie,
Yu Zhang, and Wenhu Chen. 2026a. Openresearcher:
A fully open pipeline for long-horizon deep research
trajectory synthesis. InProceedings of the 2026 Con-
ference on Empirical Methods in Natural Language
Processing, EMNLP 2026, Budapest, Hungary, Oc-
tober 24-29, 2026, pages 908–937. Association for
Computational Linguistics.
Zijian Li, Xin Guan, Bo Zhang, Shen Huang, Houquan
Zhou, Shaopeng Lai, Ming Yan, Yong Jiang, Pengjun
Xie, Fei Huang, Jun Zhang, and Jingren Zhou. 2026b.
Webweaver: Structuring web-scale evidence with
dynamic outlines for open-ended deep research. In
The Fourteenth International Conference on Learn-
ing Representations.

Zongqian Li, Ehsan Shareghi, and Nigel Collier. 2025.
Reasongraph: Visualization of reasoning methods
and extended inference paths. InProceedings of the
63rd Annual Meeting of the Association for Compu-
tational Linguistics (Volume 3: System Demonstra-
tions), ACL 2025, Vienna, Austria, July 27 - August 1,
2025, pages 140–147. Association for Computational
Linguistics.
Jiacheng Liu, Taylor Blanton, Yanai Elazar, Sewon Min,
Yen-Sung Chen, Arnavi Chheda-Kothary, Huy Tran,
Byron Bischoff, Eric Marsh, Michael Schmitz, Cas-
sidy Trier, Aaron Sarnat, Jenna James, Jon Borchardt,
Bailey Kuehl, Evie Yu-Yen Cheng, Karen Farley,
Taira Anderson, David Albright, and 11 others. 2025.
Olmotrace: Tracing language model outputs back to
trillions of training tokens. InProceedings of the
63rd Annual Meeting of the Association for Compu-
tational Linguistics (Volume 3: System Demonstra-
tions), ACL 2025, Vienna, Austria, July 27 - August 1,
2025, pages 178–188. Association for Computational
Linguistics.
Varun Magesh, Faiz Surani, Matthew Dahl, Mirac Suz-
gun, Christopher D. Manning, and Daniel E. Ho.
2025. Hallucination-free? assessing the reliability of
leading AI legal research tools.Journal of Empirical
Legal Studies, 22(2):216–242.
Anna Martin-Boyle, Cara A. C. Leckey, Martha C.
Brown, and Harmanpreet Kaur. 2026. Papertrail:
A claim-evidence interface for grounding provenance
in llm-based scholarly q&a. InProceedings of the
2026 CHI Conference on Human Factors in Com-
puting Systems, CHI 2026, Barcelona, Spain, April
13-17, 2026, pages 621:1–621:25. ACM.
Duy K. Nguyen, Teresa Mondría Terol, Dylan Freed-
man, and Zach Seward. 2026. Epstein files engine:
Agentic search for investigative journalism.Preprint,
arXiv:2609.30611.
Sachita Nishal, Mina Lee, Nicholas Diakopoulos, and
Jennifer Wortman Vaughan. 2026. "Helping me ver-
sus doing it for me": Designing for agency in llm-
infused writing tools for science journalism. InPro-
ceedings of the 2026 CHI Conference on Human
Factors in Computing Systems, CHI 2026, Barcelona,
Spain, April 13-17, 2026, pages 970:1–970:20. ACM.
NVIDIA. 2026. NVIDIA AI-Q Blueprint. Version
2.0.0. Accessed: December 1, 2026.
OpenAI. 2024. Introducing structured outputs in the api.
Accessed: November 11, 2026.
OpenAI. 2025. Introducing deep research. Accessed:
December 1, 2026.
Pritika Ramu, Koustava Goswami, Apoorv Saxena, and
Balaji Vasan Srinivasan. 2024. Enhancing post-hoc
attributions in long document comprehension via
coarse grained answer decomposition. InProceed-
ings of the 2024 Conference on Empirical Methods
in Natural Language Processing, EMNLP 2024, Mi-
ami, FL, USA, November 12-16, 2024, pages 17790–
17806. Association for Computational Linguistics.Abhilasha Sancheti, Koustava Goswami, and Bal-
aji Vasan Srinivasan. 2024. Post-hoc answer attri-
bution for grounded and trustworthy long document
comprehension: Task, insights, and challenges. In
Proceedings of the 13th Joint Conference on Lexical
and Computational Semantics, *SEM 2024, Mexico
City, Mexico, June 20-21, 2024, pages 49–57. Asso-
ciation for Computational Linguistics.
Tobias Schreieder, Tim Schopf, and Michael Färber.
2026. Attribution, citation, and quotation: A survey
of evidence-based text generation with large language
models. InProceedings of the 64th Annual Meet-
ing of the Association for Computational Linguistics
(Volume 1: Long Papers), ACL 2026, San Diego, Cal-
ifornia, United States, July 2-7, 2026, pages 30956–
31000. Association for Computational Linguistics.
Seattle Office of the Mayor. 2026. Mayor wilson an-
nounces major new investments to make seattle a
better and more affordable place to raise a family.
Accessed: November 23, 2026.
Rulin Shao, Akari Asai, Shannon Zejiang Shen, Hamish
Ivison, Varsha Kishore, Jingming Zhuo, Xinran Zhao,
Molly Park, Samuel G. Finlayson, David Sontag,
Tyler Murray, Sewon Min, Pradeep Dasigi, Luca Sol-
daini, Faeze Brahman, Wen-Tau Yih, Tongshuang
Wu, Luke Zettlemoyer, Yoon Kim, and 2 others.
2026. DR tulu: Reinforcement learning with evolv-
ing rubrics for deep research. InProceedings of the
43rd International Conference on Machine Learning,
volume 306 ofProceedings of Machine Learning
Research, pages 110046–110101. PMLR.
Amanpreet Singh, Joseph Chee Chang, Dany Haddad,
Aakanksha Naik, Jena D. Hwang, Rodney Kinney,
Daniel S. Weld, Doug Downey, and Sergey Feldman.
2025. Ai2 scholar QA: organized literature synthesis
with attribution. InProceedings of the 63rd Annual
Meeting of the Association for Computational Lin-
guistics (Volume 3: System Demonstrations), ACL
2025, Vienna, Austria, July 27 - August 1, 2025, pages
513–523. Association for Computational Linguistics.
Aviv Slobodkin, Eran Hirsch, Arie Cattan, Tal Schuster,
and Ido Dagan. 2024. Attribute first, then gener-
ate: Locally-attributable grounded text generation.
InProceedings of the 62nd Annual Meeting of the
Association for Computational Linguistics (Volume
1: Long Papers), ACL 2024, Bangkok, Thailand, Au-
gust 11-16, 2024, pages 3309–3344. Association for
Computational Linguistics.
Yixuan Tang and Yi Yang. 2024. Multihop-RAG:
Benchmarking retrieval-augmented generation for
multi-hop queries. InFirst Conference on Language
Modeling.
Michael Theologitis, Dean Light, Shuyue Stella Li,
Benjamin Newman, Yulia Tsvetkov, and Dan Su-
ciu. 2026. Realize what matters: Principled con-
text representation for large-scale reasoning.CoRR,
abs/2609.27173.

David Wan, Eran Hirsch, Elias Stengel-Eskin, Ido Da-
gan, and Mohit Bansal. 2025. Generationprograms:
Fine-grained attribution with executable programs.
InSecond Conference on Language Modeling.
Xingyao Wang, Boxuan Li, Yufan Song, Frank F. Xu,
Xiangru Tang, Mingchen Zhuge, Jiayi Pan, Yueqi
Song, Bowen Li, Jaskirat Singh, Hoang H. Tran,
Fuqiang Li, Ren Ma, Mingzhang Zheng, Bill Qian,
Yanjun Shao, Niklas Muennighoff, Yizhe Zhang,
Binyuan Hui, and 5 others. 2025. Openhands: An
open platform for AI software developers as gener-
alist agents. InThe Thirteenth International Confer-
ence on Learning Representations.
Greta Warren, Irina Shklovski, and Isabelle Augenstein.
2025. Show me the work: Fact-checkers’ require-
ments for explainable automated fact-checking. In
Proceedings of the 2025 CHI Conference on Human
Factors in Computing Systems, CHI 2025, Yokohama-
Japan, 26 April 2025- 1 May 2025, pages 421:1–
421:21. ACM.
Robert Wolfe and Tanushree Mitra. 2024. The impact
and opportunities of generative AI in fact-checking.
InThe 2024 ACM Conference on Fairness, Ac-
countability, and Transparency, FAccT 2024, Rio de
Janeiro, Brazil, June 3-6, 2024, pages 1531–1543.
ACM.
Yunjia Xi, Jianghao Lin, Yongzhao Xiao, Zheli Zhou,
Rong Shan, Te Gao, Jiachen Zhu, Weiwen Liu, Yong
Yu, and Weinan Zhang. 2026. A survey of large lan-
guage model-based search agents. InProceedings
of the 64th Annual Meeting of the Association for
Computational Linguistics (Volume 1: Long Papers),
ACL 2026, San Diego, California, United States, July
2-7, 2026, pages 8244–8279. Association for Com-
putational Linguistics.
Jiajie Zhang, Yushi Bai, Xin Lv, Wanjun Gu, Danqing
Liu, Minhao Zou, Shulin Cao, Lei Hou, Yuxiao Dong,
Ling Feng, and Juanzi Li. 2025a. Longcite: Enabling
llms to generate fine-grained citations in long-context
QA. InFindings of the Association for Computa-
tional Linguistics, ACL 2025, Vienna, Austria, July
27 - August 1, 2025, volume ACL 2025 ofFindings
of ACL, pages 5098–5122. Association for Computa-
tional Linguistics.
Jiashuo Zhang, Yuling Chen, Yvonne Commodore-
Mensah, and Michael Oberst. 2026a. Verifiable
by construction: Claim-level evaluation of verba-
tim citation in clinical question answering.CoRR,
abs/2609.15964.
Jun Zhang, Jiasheng Zheng, Boxi Cao, Yaojie Lu,
Hongyu Lin, Jia Zheng, Xianpei Han, and Le Sun.
2026b. ReasoningLens: Hierarchical visualization
and diagnostic auditing for large reasoning models.
InProceedings of the 2026 Conference on Empirical
Methods in Natural Language Processing: System
Demonstrations, pages 36–45, Budapest, Hungary.
Association for Computational Linguistics.Shaokun Zhang, Ming Yin, Jieyu Zhang, Jiale Liu,
Zhiguang Han, Jingyang Zhang, Beibin Li, Chi
Wang, Huazheng Wang, Yiran Chen, and Qingyun
Wu. 2025b. Which agent causes task failures and
when? on automated failure attribution of LLM multi-
agent systems. InForty-second International Confer-
ence on Machine Learning, ICML 2025, Vancouver,
BC, Canada, July 13-19, 2025, volume 267 ofPro-
ceedings of Machine Learning Research. PMLR /
OpenReview.net.

A Additional System Information
File Formats.R3TRACEsupports plain text ( .txt ,
.md,.markdown ,.rst ), structured text ( .json ,
.jsonl ,.csv ,.tsv ,.yaml ,.yml ,.xml ), PDF
(.pdf ), Word ( .docx ), HTML ( .html ,.htm ), and
ZIP archives ( .zip ). We process these using pypdf
for PDFs, mammoth andmarkdownify for Word,
BeautifulSoup andmarkdownify for HTML, and
zipfilefor archives.
Settings.Users can configure the number of rounds
(§4.1), and select any LM supported byLiteLLM.
Fault ToleranceR3TRACEsaves intermediate re-
sults throughout a run. If a run is interrupted (e.g.,
due to an API outage), users can resume it with-
out repeating the work already done. Failed API
calls are retried with exponential backoff, and doc-
uments that repeatedly fail to be processed are
skipped and reported to the user. Users can also
save completed runs and reopen them later to ex-
plore their results and ask follow-up questions.
Follow-up QuestionsUsers can ask follow-up
questions after a run. An LM first determines
whether the existing intermediate artifacts contain
the information needed to answer the new question.
If so, R3TRACEreuses these artifacts to gener-
ate an answer and attribute its evidence, avoiding
another pass over the document collection. Oth-
erwise, R3TRACEstarts a new run over the same
documents. Users can also choose a different LM
for their follow-up questions.
B Additional Interface Details
Reducing Visual Clutter.To reduce visual clut-
ter, the canvas automatically greys out artifacts that
are not used by the answer and collapses irrelevant
folders, as shown in Figure 4(d). It also displays
the number of supporting quotes beneath each col-
lapsed folder or individual file, helping users assess
the evidence at a glance.
End-to-end Example Use Case.In Figure 4, we
walk through the journalist’s investigation, from
importing the documents and asking a question
to inspecting the generated answer, its supporting
evidence, and the intermediate artifacts.
C System Analyses
Reliability of quote matching.As shown in Ta-
ble 2, across the Gemma 4 family of models, our
four-step matching procedure (§4.3) reduces theproportion of unmatched quotes from roughly 10%
with exact matching alone to under1%.
Model #Quotes ExactNormalized
/ EllipsisFuzzy Not Found
Gemma-4-E4B312,379 90.8% 6.5% 2.2% 0.5%
Gemma-4-12B71,140 88.0% 8.6% 2.8% 0.6%
Gemma-4-26B-A4B25,277 83.2% 12.7% 3.3% 0.8%
Gemma-4-31B23,786 87.6% 10.3% 1.9% 0.2%
Table 2: Quote matching results on MultiHop-RAG
(§4.3). We report the total number of quotes extracted
across all rounds for the 200 questions and the percent-
age matched at each of the four steps.
Method Precision Recall F1
Gemma-4-E4B(128K)
R3TRACE(fine-grained, default) 24.3 ±2.1 39.1 ±2.325.4 ±1.8
R3TRACE(coarse-grained) 3.6 ±0.4 59.5 ±2.46.1 ±0.6
Gemma-4-12B(256K)
R3TRACE(fine-grained, default) 25.0 ±1.7 65.3 ±2.232.4 ±1.7
R3TRACE(coarse-grained) 12.2 ±1.1 75.3 ±2.018.3 ±1.3
Gemma-4-26B-A4B(256K)
R3TRACE(fine-grained, default) 31.9 ±1.9 62.3 ±2.238.2 ±1.8
R3TRACE(coarse-grained) 15.8 ±1.3 73.0 ±2.022.4 ±1.4
Gemma-4-31B(256K)
R3TRACE(fine-grained, default) 30.2 ±1.8 68.9 ±2.138.5 ±1.8
R3TRACE(coarse-grained) 18.9 ±1.5 78.9 ±1.827.0 ±1.6
Table 3: Citation quality of R3TRACEon MultiHop-
RAG for fine-grained (blue trail; also the default for
evaluation) and coarse-grained (orange trail) attribution
(§4.4, Figure 2). Table 1 reports fine-grained results.
D Qualitative Analysis Details
Setup.We run Claude Code (v2.1.332) in headless
mode with access to the 449 original files, varying
the reasoning effort (low, medium, and high). We
run Claude Code in its built-in sandbox without
network access, restricted to the document folder,
and disable its web tools and MCP servers. For
R3TRACE, we vary the number of summarization
rounds (one or two; two is the default). We also re-
port average costs per run based on token usage, us-
ing the lowest available list prices on OpenRouter.
Scoring.We run each configuration ten times and
usegpt-6-luna (default settings) to grade each
answer on the two parts of the journalist’s question:
whether universal school meals begin in the 2026–
27 school year and how they will be funded. We as-
sign 0.5 points for each part answered correctly and
report mean scores with SEs. To validate the judge,
two authors independently graded 30 answers, with
three random answers from each of the 10 config-
urations. Across 60 binary verdicts, gpt-6-luna

(a) The journalist imports the documents,
and types the question.
(b) Second summarization round is in
progress.
(c) Structured artifacts are built and the
LM is reasoning/answering.
(d) Answer and its full, coarse-grained
evidence trail (see §4.4).
(e) Hovering over an answer span reveals
its supporting quotes (blue trail; §4.4).
(f) Clicking on any intermediate artifact
in the canvas reveals its contents.
(g) The journalist types a follow-up ques-
tion after the first answer.
(h) Follow-up answer and its own coarse-
grained evidence trail in the same canvas.
(i) Its second sentence traces to one quote
in the Mayor’s statement (blue trail).
Figure 4: Walkthrough of the Seattle school meals investigation in the R3TRACEworkspace (see Figure 2). Panels
(a)–(c) show the run in progress, (d) shows the generated answer, and (e)–(f) show the journalist inspecting the
evidence behind its final sentence. Panels (g)–(i) show a follow-up question with its answer generated using the
existing artifacts. Notably, the red arrows are annotations in all figures, and are not part of the interface.
4
(1.5K)10
(3.4K)25
(8.4K)50
(17K)100
(33K)200
(67K)300
(101K)400
(134K)600
(202K)
Retrieved chunks K (prompt tokens)0255075Ans. Acc. (%)
Gemma-4-E4B (128K)
Gemma-4-12B (256K)Gemma-4-26B-A4B (256K)
Gemma-4-31B (256K)
Figure 5: Answer accuracy of RAG on MultiHop-RAG
as a function of the number of retrieved chunks (K).
agreed with the two authors in 91.7% and 95.0%
of cases, respectively (Cohen’s κ= 0.75 and0.83).
The two authors agreed with each other in 90.0% of
cases ( κ= 0.67 ). These results give us confidence
in the reliability of the LLM judge.
Effect of test-time compute.As shown in Figure 6,
Claude Code struggles with this task at lower rea-
$0.25 $0.5 $1 $2 $4
Average Cost per Run ($)0.250.500.751.00Score
lowmedium
(default)high
lowmedium
(default)high
1 round2 rounds
(default)1 round 2 rounds (default)
Claude Code
Sonnet 5.5 Opus 5.5
R3Trace (ours)
Gemma-4-26B-A4B Gemma-4-31BFigure 6: Answer scores and costs per run for R3TRACE
and Claude Code on our running example (Figure 1),
over 10 runs per configuration (shaded regions are SEs).
soning effort levels. At low effort, Sonnet-5.5
and Opus-5.5 achieve scores of 0.60 ±0.12 and
0.65 ±0.13, respectively. In R3TRACE, the num-
ber of summarization rounds provides a way to
control the amount of test-time compute. For
Gemma-4-26B-A4B , increasing the number of sum-
marization rounds from one to two substantially
improves the score (from 0.30 ±0.15to 0.75 ±0.13).