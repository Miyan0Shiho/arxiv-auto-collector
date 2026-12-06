# LLM-Compiled Wiki versus RAG for Classroom Question Answering

**Authors**: Brian Wright

**Published**: 2026-12-01 22:23:37

**PDF URL**: [https://arxiv.org/pdf/2612.02851v1](https://arxiv.org/pdf/2612.02851v1)

## Abstract
LLMs are increasingly deployed as course-specific tutors, but their usefulness depends on grounding in vetted course materials that change during the semester. Our prior work built a multimodal retrieval-augmented generation, or RAG, system for a machine learning course, DS3001 Foundations of Machine Learning, and found that retrieval improved grounding but that fixed retrieval strategies were suboptimal, since performance depended on question specificity and context composition. That result motivates a different question: whether how a corpus is structured at ingest time matters more than how much is retrieved at query time. We compare two knowledge representations over the full DS3001 course and its companion online text, 81 documents and about 235k tokens: vector RAG, configured as in our prior study, and an LLM-compiled wiki, following Karpathy's proposal, whose linked concept pages cite their sources and are navigated at question time. Five conditions separate representation from context volume: closed-book generation, bounded RAG retrieval, the RAG corpus in full context, bounded wiki navigation, and the full wiki in context. Navigation and retrieval are also evaluated at two token budgets. We evaluate 100 single-topic, cross-topic, and unanswerable questions, scored by an LLM judge for correctness, context recall and groundedness in course material. At a matched token budget the two representations trade places. Wiki navigation is more accurate on questions that link several course topics, 9.96 vs. 9.49 out of 10 with a 95% CI on the difference of 0.24 to 0.73, because it more often brings every needed source into context. RAG retrieval is slightly ahead on single-topic questions, 9.93 vs. 9.73, where wiki summaries can omit details the raw files contain. For instructors, the results favor a compiled, navigable wiki for robust answers that connect across course topics.

## Full Text


<!-- PDF content starts -->

LLM-Compiled Wiki vs. Vector RAG for Classroom Question Answering
Brian Wright
School of Data Science, University of Virginia
brianwright@virginia.edu
Abstract
Large language models are increasingly deployed as course-
specific tutors to enhance student learning, but their use-
fulness depends on being grounded in vetted instructional
materials that are often updated during the semester. Our
prior work built a multimodal retrieval-augmented gener-
ation (RAG) system over an authentic machine learning
course corpus (DS3001 Foundations of Machine Learning)
and found that retrieval improved contextual grounding, but
that fixed retrieval strategies were suboptimal as perfor-
mance depended sharply on question specificity and on how
text and image context were composed. That result moti-
vates a different question: whether how a corpus is struc-
tured at ingest time matters more than how much is retrieved
at query time. We present a controlled comparison of two
knowledge representations over the same classroom corpus,
the full DS3001 course and its companion online text (81
documents, about 235k tokens). The first is (A) vector RAG,
replicating the best-performing configuration from our prior
study. The second is (B) an LLM-compiled wiki, following
Karpathy’s proposal (Karpathy 2026), in which the corpus is
synthesized at ingest into linked concept pages that cite their
source materials and that the model navigates at question
time. Five conditions separate the effect of representation
from the effect of context volume: generation with closed
book (no access to course materials), bounded RAG retrieval
(top-k), RAG corpus in full context, bounded wiki naviga-
tion (top-docs), and the full wiki in context. Wiki navigation
and RAG retrieval are also evaluated on token budget cost
thresholds. We evaluate 100 questions (single-topic, cross-
topic, and unanswerable controls), scored by an LLM judge
for correctness, context recall (gold in ctx) and grounded-
ness in the course material. Under the matched token bud-
get the two representations trade places. Wiki navigation is
more accurate on questions that link several course topics
(9.96 vs. 9.49 out of 10, 95% CI on the difference [0.24,
0.73]), because it more often brings every needed source
into context. RAG retrieval is slightly ahead on single-topic
questions (9.93 vs. 9.73), where the wiki’s summaries some-
times omit a detail the raw files contain. Halving the token
budget widens the wiki’s groundedness advantage on cross-
topic questions (93% vs. 73% grounded). Wiki navigation
matched the whole-wiki condition while only reading about
14% of the wiki. With everything in context, the two rep-
resentations were indistinguishable, though the costs werewidely different with RAG retrieval using almost 4 times the
number of tokens. Every grounded condition beat the closed-
book model, 58% of whose answers made claims the course
material does not support. For instructors, the results favor a
compiled, navigable wiki to allow robust answers that con-
nect across course topics.
1 Introduction
1.1 Motivation
Large language models are rapidly being adopted as course-
specific tutoring tools. Left ungrounded, however, a general-
purpose LLM answers from parametric knowledge that may
conflict with how a particular course defines, sequences, or
scopes its content; effective educational deployment there-
fore requires grounding responses in vetted course materials
so that answers align with the local curriculum and instruc-
tional level (Li et al. 2025b; Jain et al. 2025).
Retrieval-augmented generation (RAG) is the standard
mechanism for such grounding (Lewis et al. 2020). In our
prior work, we built a multimodal RAG system over authen-
tic materials from a machine learning course (DS3001) in-
cluding lecture slides, lecture audio transcripts, and course
readings and found that retrieval substantially improved con-
textual grounding (Wright et al. 2025). But the same study
surfaced a more troubling result:fixed retrieval strategies
are suboptimal. Performance depended sharply on question
specificity and on how the context window was composed.
Swapping retrieved text for top-ranked images achieved per-
fect context recall on specific questions under a five-text,
five-image configuration, yet the same strategy degraded
faithfulness and factual correctness on generic questions. No
single retrieval configuration served all question types well.
This finding reframes the design problem. RAG makes
its structural commitments at query time retrieving isolated,
similarity-ranked chunks and asks the generator to assem-
ble them into a coherent answer. An alternative is to make
those commitments atingesttime, compiling the corpus
into a structured, linked wiki of concept pages, with ex-
plicit cross-references and citations back to the raw source
materials, which the model then navigates when answer-
ing. This “LLM-compiled wiki” (Karpathy 2026) approach
trades query-time chunk retrieval for curated synthesis, ex-
plicit concept links, and built-in provenance. If how context
is structured and selected matters more than how much is re-
trieved, then the representation itself, not the retrieval policy,
1
arXiv:2612.02851v1  [cs.AI]  1 Dec 2026

may be the more consequential design choice.
1.2 Effective Teaching Practices with Chatbots
Grounding a chatbot in course materials is necessary but not
sufficient for it to teach well. A growing body of classroom-
deployment research argues that how a tutor is designed to
interact matters as much as what it can retrieve. Scaffolded,
Socratic designs that pose guiding questions rather than re-
solving a problem outright have been shown, in a deployed
undergraduate CS tutoring system, to shift students from
vague help-seeking toward more deliberate, strategic use of
the tool (Sunil and Thakkar 2025); teacher presence in how
a chatbot-based activity is designed similarly shapes how
much students engage with it (Li et al. 2025a). These effects,
however, do not transfer cleanly from controlled studies to
real classrooms. An analysis of thousands of real student-
tutor conversations found a persistent mismatch between the
scaffolding behavior benchmarks assume and how students
actually steer real interactions toward their own goals (Neagu
et al. 2026). This provides support for evaluating on authen-
tic classroom questions over authentic course material, as we
do here, rather than on synthetic benchmark sets. Generative
AI should be taught and used in ways that promote discern-
ment and critical thinking rather than substituting for them
(Wall et al. 2025), and a broader review of classroom de-
ployments finds outcomes depend heavily on how the tool
is embedded in instruction rather than on model capability
alone (Wang et al. 2025). Recent field studies of instructors
building course-specific AI tutors at institutional scale report
that turning these commitments into practice is difficult, and
that instructors’ biggest challenges center on getting a tu-
tor to reflect a course’s own structure and sequencing rather
than just answering questions correctly in isolation (Ko et al.
2026).
That last challenge is where knowledge representation
stops being a retrieval-engineering detail and becomes a ped-
agogical one. A tutor that scaffolds understanding, cites its
sources, and helps a student see how today’s material builds
on an earlier lecture needs access to a course’s connective
structure. This includes its definitions, its sequencing, and or-
ganic cross-references not just to the passage nearest a query.
This is exactly the structure an LLM-compiled wiki makes
explicit at ingest time, while vector RAG reconstructs it, if at
all, only implicitly through whatever happens to be retrieved.
The comparison in this paper is designed to test whether that
difference in representation actually shows up on questions
that require connecting ideas across a semester’s worth of
material.
Head-to-head comparisons of compiled wikis against
RAG are beginning to appear: Cochran (2026) preregistered
such a comparison on a small multi-domain research corpus,
finding that vector RAG won on single-fact lookup while
the wiki won on cross-paper synthesis, with no architecture
dominating every endpoint. But no such comparison exists in
an educational setting with authentic classroom data, where
the question distribution is pedagogically shaped and align-ment with vetted materials matters as much as raw correct-
ness (Jain et al. 2025). Meanwhile, the graph- and structure-
augmented retrieval literature suggests that structure helps
multi-hop and relational questions but can hurt simple fact
lookup (Peng et al. 2024; Zhou et al. 2025; AboulEla et al.
2025), a trade-off that remains untested on course corpora.
1.3 Research Questions
We ask three questions.RQ1:Does an LLM-compiled wiki
improve response quality over vector RAG on classroom
question answering, holding the generator LLM, corpus, and
question set constant?RQ2:How do gains vary by ques-
tion type: single-fact lookup vs. multi-hop concept linking?
RQ3:What are the trade-offs as it relates to budget con-
straints as measured by token allocation?
2 Background
2.1 Learning Outcomes from AI Chatbots
The case for classroom chatbots ultimately rests on whether
they improve learning, not just whether they answer accu-
rately. The experimental evidence here is larger and more
consistent than the accuracy literature alone: a meta-analysis
of 24 randomized studies found AI chatbots produced a
large effect on students’ learning outcomes, with stronger
effects in higher education than in K–12 settings and, no-
tably, stronger effects for shorter interventions than sustained
ones (Wu and Yu 2024). A more recent meta-analysis spe-
cific to ChatGPT, pooling 35 experimental studies, found a
moderate-to-large effect on both cognitive and non-cognitive
outcomes, with the instructional mode a chatbot is embedded
in among the significant moderators (Wu et al. 2026). A ran-
domized controlled trial in an authentic physics classroom
found AI-tutored students outperformed those in active-
learning in-class sessions on the same material (Kestin et al.
2025). Retrieval-augmented chatbots specifically, not just
chatbots in general, show this pattern as well. A RAG-
grounded course chatbot deployed in a materials science
course was found to measurably enhance students’ learning,
not merely their perception of it (Thway et al. 2025).
Two things follow from this literature for the present
study. First, the moderators of chatbot effectiveness are con-
sistently aboutdesign. These include the instructional mode,
intervention structure, and how the tool is embedded rather
than raw model capability. This reinforces the teaching-
practices argument that knowledge representation is one
such design choice, and its effect on outcomes is testable
rather than assumed. Second, grounding a chatbot in course
material is not an end in itself; it is a means to protect the
learning-outcome gains this literature documents, since an
ungrounded or fabricating chatbot risks reproducing the cur-
riculum misalignment that motivated our prior RAG work in
the first place (Wright et al. 2025).
2.2 Retrieval-Augmented Generation
RAG conditions a generator on documents retrieved from
an external corpus, originally formulated for knowledge-
2

intensive NLP tasks (Lewis et al. 2020). It is now widely
framed as a practical reliability layer that grounded out-
puts in external evidence reduces hallucinations and enables
knowledge updates without retraining (Peng et al. 2024;
Neha et al. 2025; Li et al. 2024). A clinical GPT-4 RAG sys-
tem reached 96.4% accuracy with no observed hallucinations
(Ke et al. 2025), and the MEGA-RAG pipeline outperformed
both LLM-only and standard RAG baselines in public health
question answering (Xu et al. 2025). Yet the gains are con-
tingent, systematic reviews and unified-framework analyses
consistently find that RAG’s benefit depends on retrieval rel-
evance, task type, and evaluation design (Zhou et al. 2025;
Brown et al. 2025). These contingencies are precisely what
our prior study observed at the level of retrieval configura-
tion, and they motivate treating the knowledge representation
as an experimental variable in its own right. For a classroom
deployment the stakes of that contingency are the outcome
gains. A RAG system that scores well on its own evaluation
metric can still fail to translate into better learning if its re-
trieval strategy is mismatched to how students actually ask
questions.
2.3 Structured and Graph-Based Retrieval
Graph-enhanced RAG augments or replaces chunk retrieval
with explicit entity and relation structure, supporting multi-
hop reasoning and improving explainability (Peng et al.
2024; Zhu et al. 2025b). The empirical evidence, however,
is mixed in an instructive way. KG2RAG improves answer
and retrieval F1 on HotpotQA over hybrid RAG baselines
(Zhu et al. 2025a); knowledge-graph-extended RAG im-
proves multi-hop MetaQA accuracy at the cost of a slight
single-hop degradation (Linders and Tomczak 2025); and
graph RAG has been found tounderperformnaïve RAG on
SQuAD-V2 and TriviaQA even while handling complex re-
lational queries better (AboulEla et al. 2025). The recurring
pattern—structure helps composition, hurts lookup—is the
central trade-off our design tests in the classroom setting.
LLM-compiled wikis are a distinct point in this de-
sign space: rather than extracting a graph over the original
chunks, the corpus is rewritten at ingest into human-readable,
linked concept pages with citations to source material. In the
only controlled comparison to date, Cochran (2026) found
vector RAG better at single-fact lookup and the wiki better
at cross-paper synthesis, with no single architecture winning
every dimension.
2.4 RAG in Education
Education-specific work adds a constraint that generic
benchmarks seem to overlook. Retrieval should align to vet-
ted course materials and the local curriculum, not merely to
generally correct information (Li et al. 2025b; Jain et al.
2025). The relationship between grounding and quality is
also non-monotonic. In math tutoring, humans preferred
RAG-grounded responsesunlessgrounding became so rigid
that helpfulness suffered (Levonian et al. 2023). On the struc-
tured side, an educational knowledge-graph plus agentic-RAG system achieved 91.4% retrieval accuracy with im-
proved learner satisfaction (Gao et al. 2025), and hybrid
RAG with in-context learning outperformed baselines for ed-
ucational question generation (Maity et al. 2024). Together
these results suggest structure has pedagogical value, but no
study has isolated the representation itself on an authentic
course corpus.
3 Study Design
We run a controlled comparison using the same corpus, same
base LLM, same prompts, same question set; only the knowl-
edge representation and the way context reaches the genera-
tor differ. The design is modeled on the preregistered com-
parison of Cochran (2026), combined with the classroom-
focused evaluation approach of Jain et al. (2025), including
its knowledge-shift testing.
3.1 Corpus
The source corpus is the DS3001 course material used in
our prior study, together with the instructor’s companion on-
line text, theFoundations of Machine Learningbook (ML-
Book).1The study covers the whole course as taught, in
14 topics: development environment, Python basics, ML
foundations and the data science lifecycle, data preparation,
linear regression, logistic regression, K-Nearest Neighbors,
model evaluation metrics, decision trees, decision tree re-
gression, K-means clustering, principal component analysis,
ensemble methods/random forest, and ML bias and fairness.
Theraw corpusfor the RAG arm is every text-bearing source
file for those topics: 81 documents (56 from the course
folder, 25 from the MLBook), about 235k tokens. These
are lecture slides (PDF and PowerPoint, including speaker
notes), lecture and lab notebooks (markdown and code cells,
without outputs), R-to-Python conversion notes, scripts, as-
signment sheets, the syllabus, and assigned readings. Where
sources held different versions of the same notebook, the
current published MLBook version was used, and super-
seded slide decks and format-only duplicates (PDF exports
of included decks,.pyexports of included notebooks) were
dropped. Data files, spreadsheets, images, and one legacy bi-
nary.pptdeck are excluded, consistent with the text-only
scope. Thecompiled wikiis the same material synthesized
at ingest by an LLM into one concept page per topic (14
pages), with cross-links between related pages and citations
from every page back to the raw sources, plus navigational
and meta pages (index.md,getting-started.md,
status.md, and course-level overviews). Both are built
from a single frozen snapshot of the source material.
3.2 Conditions
We evaluate five conditions (Table 1). They are designed so
that each comparison changes one thing at a time.
C0 – Closed book.The answerer receives the ques-
tion and no course material, and answers from its paramet-
1https://novavolunteer.github.io/MLBook/, ingested at commit
40b4199(2026-05-21).
3

Material Context selection Budget
C0 none — question only
A-ret raw corpus top-kvector re-
trievalk×chunk
A-full raw corpus everything unbounded
B-nav wiki agent reads pages
fromindex.mdmatched to A-
ret
B-full wiki everything unbounded
Table 1:Evaluation conditions. A-ret vs. B-nav compares represen-
tations under a matched budget; A-full vs. B-full compares them
with no selection step; C0 is the closed-book floor.
ric knowledge alone. C0 is the floor against which every
grounded condition is measured: a grounded condition that
does not beat C0 on a question type is not adding course-
specific value there, however well it scores in absolute terms.
A-ret – Vector RAG over raw materials.A replication of
our prior pipeline over the raw corpus: text chunked at 1,500
tokens with 100-token overlap, embedded with all-mpnet-
base-v2,2indexed in Pinecone. Token counts use the embed-
ding model’s own tokenizer. Chunks never cross document
boundaries, and each chunk is passed to the generator as the
verbatim source text. The raw corpus yields 203 chunks. For
each question, the question is embedded and thekchunks
with the highest cosine similarity to it are passed to the
generator.kcounts chunks, not topics or documents: thek
chunks may come from any files and any topics, several may
come from the same file, and nothing guarantees that every
topic a cross-page question needs is represented. Chunking,
embedding model, and index are the best-performing config-
uration from the prior study, which makes A-ret a strong con-
trol rather than a straw man. The prior study usedk=5over
an 80-chunk corpus, about 6% of the corpus per question. We
usek=10here, about 5% of the 203-chunk corpus, to keep
the share of the corpus retrievable per question roughly con-
stant as the corpus grew.kalso sets B-nav’s budget (below).
Only content documents are indexed. Navigational and meta
files (indexes, status and getting-started pages, READMEs,
course overviews) are excluded, because they mention every
topic by name, attract retrieval on many queries, and contain
no answer content.
A-full – Raw materials in full context.The entire raw
corpus is placed in the answerer’s context, with no retrieval
step. This is the long-context control. B-full also places all of
its material in context, so a B-full advantage over A-ret alone
could come from context volume rather than from compila-
tion. A-full vs. B-full holds “everything in context” fixed and
varies only whether that material was compiled.
B-nav – Agentic wiki navigation.The answerer starts
2all-mpnet-base-v2 has a maximum input length of 384 word-pieces, so
each 1,500-token chunk is embedded from its first 384 word-pieces only;
the generator still receives the full chunk text. Retrieval is therefore driven
by the head of each chunk. We keep this configuration for continuity with
our prior study rather than re-tuning it, and treat it as a limitation of A-ret
rather than of vector RAG in general.withindex.mdin context and is given a single tool,
read_page(path), that returns the text of a wiki page.
It may follow the index and the cross-links in each page it
reads. Every page read counts against a per-question token
budget equal to A-ret’s retrieved-context budget (k×1,500 =
15,000tokens), counted with the same tokenizer as A-ret’s
chunks. A read that would exceed the remaining budget is
truncated. Once the budget is exhausted, or after 12 model
turns, tool use is disabled and the answerer must answer from
what it has read. Requests for pages that do not exist cost
nothing, and neither do repeat reads. B-nav can still fail to
find the page it needs, because it must choose which pages
to read.
Choice of budget.Matching the two budgets keeps A-
ret vs. B-nav a comparison of representations rather than of
context volume, so the budget is raised for both conditions
or for neither. The design intent is that B-nav can read the in-
dex plus two to three concept pages. In the full-course wiki
the index is 765 tokens and concept pages have a median
length of about 3,900 tokens (range 1,300–7,500). At the
prior study’sk=5(7,500 tokens), B-nav could read only the
index plus one or two pages in full, so a cross-page ques-
tion could exhaust the budget before its second page was
read. Atk=10(15,000 tokens), the index plus three median
pages fits, and so does the index plus any two concept pages,
with the single exception of the two longest pages, of which
the last∼90 tokens would be cut. We fixedk=10before
any full-course results were available. We did not shorten or
split pages to fit the budget, because page length reflects how
much source material a topic has, and splitting pages to suit
the evaluation would tune the representation to the test. As
a sensitivity analysis, A-ret and B-nav are also run atk=5
(7,500 tokens), to show whether the gap between them de-
pends on the budget. A-ret vs. B-nav is therefore the primary
test of representation under a matched budget.
B-full — Whole wiki in context.All wiki pages are
placed in the answerer’s context. B-full has no selection step,
so it cannot fail to find a page, and it serves as the upper
bound for the wiki representation. The gap between B-full
and B-nav measures how much is lost to navigation.
Held constant across all five conditions: the answerer
model, decoding parameters, question set, and judge. The
system prompt is shared except for the material-specific in-
struction. C0 is told to answer from its own knowledge. The
other conditions are told to answer only from the provided
(or retrieved, or read) course material, cite the source of each
claim, and say so if the material does not contain the answer.
Token budgets and context windows.All corpus sizes
and budgets in this paper are counted with one tokenizer,
that of the embedding model (all-mpnet-base-v2), so A-ret’s
and B-nav’s budgets are in identical units.
•What the budget covers.The budget counts course ma-
terial only: retrieved chunks for A-ret, and the index
plus the pages read for B-nav. Instructions, the question
and tool-call messages are not counted.
4

•A-ret.The budget is a ceiling ofkchunks of at most
1,500 tokens each. A chunk at the end of a document
can be shorter, so A-ret’s retrieved material averaged
11,873 tokens atk=10and 5,950 atk=5.
•B-nav.The index (765 tokens) is charged against the
budget before the first read. The answerer is told its bud-
get and how much the index used. A page that would
overrun the remaining budget is returned cut off, with
a marker saying so. After that, tool use is disabled and
the next response must be the answer.
•Answerer context window.The answerer,
claude-opus-5at medium effort with up to
16,000 output tokens in every condition, has a 1M-
token context window. The whole raw corpus therefore
fits in A-full without truncation, and the full-context
conditions need no selection step at all.
•Prompt caching.In A-full and B-full the material is
placed in the system prompt and cached across ques-
tions. Caching changes cost and latency but not what
the answerer sees.
3.3 Questions
The full protocol extends the prior 30-question
generic/specific set into a five-part taxonomy: (a) single-
fact lookup, (b) multi-hop concept linking, (c) thematic
explanation and synthesis, (d) contradiction and ambiguity
handling (Hou et al. 2024), and (e) curriculum-update
questions probing sensitivity to revised materials. Questions
are human-generated with reference answers and word
limits, balanced across course topics. The present study uses
a coarser instance of this taxonomy with 100 questions:
• 45topic-pagequestions answerable from one topic’s
material, standing in for single-fact lookup;
• 45cross-pagequestions requiring material from two or,
in a few cases, three topics, standing in for multi-hop
and synthesis;
• 10unanswerablecontrols: in-scope questions that the
course material does not answer.
The set was built in two halves. An earlier 100-question set
covered only seven of the 14 topics (KNN, decision trees,
evaluation metrics, decision tree regression, K-means, en-
sembles, and bias). A random half of it, stratified by class (23
topic-page, 22 cross-page, 5 unanswerable), was retained.
The other 50 questions were newly generated for the seven
added topics with the same procedure: 22 topic-page ques-
tions (two or three per new topic); 23 cross-page questions,
each over a randomly drawn pair (21) or triple (2) of topics
that includes at least one new topic, so that links between
new and original material are tested; and 5 unanswerable
controls. Retained unanswerable controls were re-checked
against the expanded corpus. Each cross-page question wasgenerated from the combined files of its topics, and was kept
only if its cited sources spanned all of them. Every question
comes with a reference answer of at most 150 words, written
from the material, and with itsgold source, the raw files the
reference answer relies on. Each gold file maps to its topic’s
concept page, which is the gold unit for the wiki conditions.
Each unanswerable candidate was checked against the full
raw corpus and discarded if any file answered it. Some of
the retained controls name a topic that the material men-
tions without explaining, such as the gap statistic. A question
can draw on detail that the wiki omitted; the wiki conditions
then lose that question, and that loss is a real cost of compil-
ing the material. The course instructor reviewed every gener-
ated question and reference answer, and edited them where
needed.
Gold source in context is a lenient, file-level measure for
A-ret, a gold topic counts as covered if any chunk of any of
its gold standard files was retrieved, even if that chunk does
not contain the answer. We therefore also measureclaim-
level context recall, in the manner of RAGAS context re-
call (Es et al. 2023). Each answerable question’s reference
answer is split once, by the judge model, into atomic fac-
tual claims (620 claims over 90 questions), and every con-
dition is scored against the same claims. For each response
we rebuild the exact text the answerer saw: A-ret’s retrieved
chunks, which are logged verbatim, and, for B-nav, the index
and the pages it read, truncated to the budget as at run time.
The judge then marks each claim as supported or not by that
text alone. We report the mean share of supported claims and
the share of questions with every claim supported.
3.4 Logging
For every condition and question we log three quantities, so
that differences in answer quality can be attributed to what
the answerer actually saw. This included input tokens as re-
ported per condition as mean, standard deviation, and range
across questions. This is the answerer’s total input on its fi-
nal call: instructions, material, and question. For B-nav this
includes the index and every page read. We separately log
the tokens billed across all of B-nav’s calls, and the course-
material tokens alone, counted with the budget tokenizer.
The units seen was also captured. This is the chunk IDs
retrieved (A-ret) or pages read, in order (B-nav). For the
full-context conditions this is the whole corpus or wiki. Fi-
nally, the gold source in context. This is whether the mate-
rial needed were in the answerer’s context. For topic-page
questions this is binary. For cross-page questions we log the
fraction of required sources present. For B-nav and B-full the
unit is a concept page. For A-ret and A-full it is any chunk
from a raw document cited by the gold page. This is triv-
ially true for the full-context conditions and false for C0, and
is the variable that separates retrieval or navigation failures
from generation failures.
5

3.5 Scoring
An LLM judge from a different provider than the answerer
(gpt-5-mini), so that the model is not grading its own
output, grades each response, with condition labels hidden.
The judge’s reference is built the same way for every con-
dition: the full compiled wiki; the question’s gold raw files;
every raw file the response cites; for A-ret, the retrieved ex-
cerpts; and the question’s reference answer. A claim taken
correctly from a slide or notebook is therefore credited even
when the wiki does not repeat it, provided the response cites
that file or it is a gold source. The full wiki plus the full
raw corpus (about 306k tokens, more in the judge’s own
tokenizer), together with the response and grading instruc-
tions, no longer fits reliably in the judge’s input limit (about
272k tokens forgpt-5-mini). This is why the judge does
not see the whole raw corpus. The judge’s wiki prefix is
identical for every question and is cached. In place of the
RAGAS triad (Es et al. 2023) retained in the full proto-
col, the judge returns a 1–10 correctness score and a bi-
nary groundedness flag measuring whether every substantive
claim in the answer is stated in the course material. These are
lightweight proxies for factual correctness and faithfulness,
respectively. Groundedness is judged against the course ma-
terial, not against general ML knowledge. For C0, an answer
that is correct but drawn from general knowledge is therefore
marked ungrounded, and C0’s fabrication rate is an upper
bound on its true rate of fabrication.
Refusals.A correct “this is not in my materials” should
not score the same as a fabricated answer, so we fixed the
following rule before running any condition. The judge first
classifies each response as anansweror arefusal, meaning
the response states that the provided material does not con-
tain the answer, or otherwise declines to answer. Refusals
receive no 1–10 score. Each refusal is labelledjustifiedif
any of the question’s gold sources was missing from the an-
swerer’s context, andunjustifiedif all of them were present,
using the logged source-in-context coverage. A response that
answers part of the question and says the rest is not in the
material counts as an answer and is scored. The judge also
records whether an answer explicitly tells the student that
some of what it says is not covered by the course material.
An ungrounded answer that says so isflagged. Only an un-
grounded answer that does not say so counts asfabrication,
because a student cannot tell that it goes beyond the course.
Every question therefore ends in exactly one of five out-
comes: grounded answer, flagged ungrounded answer, fab-
rication, justified refusal, or unjustified refusal. On an unan-
swerable control, a correct response says that the material
does not cover the question. If it then offers only related
course content, it is a grounded answer. We report, per con-
dition and question class:
• the mean correctness score over answered questions;
• the answer rate;• the fabrication and flagged-ungrounded rates over all
questions;
• the justified and unjustified refusal rates.
As a single summary, we also report mean correctness over
all questions with every refusal scored at the floor (1). This
summary penalizes refusals and never rewards them, so it
cannot favor a condition that refuses often. A justified refusal
is never counted as fabrication, and an unjustified refusal is
counted as a miss. C0 has no material to refer to, so its re-
fusals are reported but not split into justified and unjustified.
Human review of the judge.The course instructor re-
viewed 184 graded responses against the course material and
the judge’s verdicts, in three groups:
• 40 random responses (fixed seed), 10 from each condi-
tion with course material, drawn from those the judge
rated grounded with a score of at least 9;
• every response the judge marked ungrounded or scored
below 9 at either budget (44: 12 from the primary run
and 32 from the half-budget run);
• all 100 closed-book responses.
The review therefore covers every negative call by the judge,
on which the groundedness and fabrication findings rest, and
every closed-book verdict behind the fabrication rate. The
review is a check of the judge’s verdicts and quality of the
answers to ensure generally that the LLM judge was cali-
brated correctly and no blind assumptions are included in
the results.
3.6 Statistical Analysis and Full Protocol
We report 95% bootstrap confidence intervals by resampling
questions. Pairwise differences between conditions are com-
puted per question and bootstrapped as paired differences.
The primary analysis uses thek=10/ 15,000-token budget.
Thek=5/ 7,500-token run of A-ret and B-nav is reported as
a secondary analysis of the same matched-budget contrast.
The full protocol additionally repeats each run (10 rounds, as
in our prior paper) to separate answerer and judge stochastic-
ity from question-sampling error. It also adds claim–citation
alignment, cost (ingest compute, query tokens, latency), and
a knowledge-shift phase in which a subset of source mate-
rials is revised, both representations are re-ingested, and af-
fected questions are re-asked to measure staleness and up-
date cost (Jain et al. 2025; Hou et al. 2024).
3.7 Hypotheses
We have three hypotheses, stated over the matched-budget
pair.H1:A-ret performs at least as well as B-nav on single-
fact (topic-page) questions, at lower cost.H2:B-nav outper-
forms A-ret on multi-hop and synthesis (cross-page) ques-
tions.H3:across endpoints the outcome is a set of trade-offs
rather than a single winner, consistent with Cochran (2026).
6

Score Grounded Fabr. Gold in ctx Input tok.
C0 8.65 32% 58% — 131
A-ret 9.71 97% 0% 76% 18,847
A-full 9.89 100% 0% 90% 338,671
B-nav 9.84 96% 0% 83% 13,937
B-full 9.85 97% 0% 90% 96,031
Table 2:All 100 questions, primary budget (k=10/ 15,000 tokens).
Score: mean correctness (1–10) with refusals scored at the floor.
Grounded: share of questions ending in a grounded answer. Fabr.:
unflagged ungrounded answers. Gold in ctx: share of questions with
every gold source in the answerer’s context (0 by definition on the
10 unanswerable controls, so the maximum is 90%). Input tok.:
mean input tokens on the answerer’s final call, in the answerer’s
own tokenizer, including instructions and the question; this is not
the course-material budget, which is counted in embedding-model
tokens.
We treat the long-context pair (A-full vs. B-full) and the nav-
igation gap (B-full vs. B-nav) as secondary analyses, and ev-
ery condition is compared against C0.
4 Results
All five conditions were run on the 100-question set over the
full-course corpus, withclaude-opus-5as the answerer
andgpt-5-minias the judge. All 500 primary responses
and all 200 sensitivity responses were answered and graded.
Confidence intervals are 95% paired bootstrap intervals over
questions (B=20,000). They capture question-sampling er-
ror only, because each condition was run once (Section 5.3).
Table 2 shows three things. First, every grounded condi-
tion beats the closed-book floor by about one point (e.g. A-
ret−C0:+1.06[0.78, 1.37]; B-nav−C0:+1.19[0.88,
1.51]). Closed-book answers were usually correct by gen-
eral ML standards (8.65), but 58% of them made claims that
the course material does not support. Because C0’s general-
knowledge answers count as ungrounded this rate is an upper
bound on its true fabrication rate. It still shows how much of
a course-agnostic answer a student cannot trace to the course.
On the unanswerable controls the gap is largest, which makes
sense since C0 has no reference point. Consequently, C0 an-
swered all ten as if they were covered (score 6.70), while ev-
ery grounded condition said the material did not cover them
(9.70–9.80).
Second, once course material is in context, fabrication dis-
appears. No grounded condition, at either budget, produced
more than one unflagged ungrounded answer. The few un-
grounded answers (0–4 per condition) were all flagged. The
answer told the student which part went beyond the course
material. Refusals were also rare with C0 and B-full each de-
clined one answerable question, and no other condition de-
clined any.
Third, all four grounded conditions are close to the ceiling
(9.71–9.89). The remaining differences are small in absolute
terms, so the comparisons below turn on fractions of a point.A-ret B-nav B-nav−A-ret
Primary:k=10/ 15,000 tokens
Topic-page Score9.939.73−0.20[−0.53,+0.02]
Grounded100%93%−7[−16, 0] pts
Gold file in ctx 98% 98%
All claims in ctx87%82%−4[−18,+9] pts
Cross-page Score 9.499.96+0.47[+0.24,+0.73]
Grounded 96%100%+4[0,+11] pts
Gold file in ctx 71%87%+16[0,+31] pts
All claims in ctx 53%87%+33[+18,+49] pts
Sensitivity:k=5/ 7,500 tokens
Topic-page Score9.699.24−0.44[−1.11,+0.09]
Grounded91%84%−7[−20,+7] pts
Gold file in ctx 96% 93%
All claims in ctx 73%80%+7[−9,+24] pts
Cross-page Score 9.009.33+0.33[−0.09,+0.76]
Grounded 73%93%+20[+4,+36] pts
Gold file in ctx 44%76%+31[+16,+47] pts
All claims in ctx 24%67%+42[+24,+60] pts
Table 3:A-ret vs. B-nav by question class (n=45each), with paired
95% bootstrap CIs on the difference. Score has refusals at the floor.
Grounded: share of questions ending in a grounded answer. Gold
file in ctx (lenient): a chunk or page from every gold source was in
context. All claims in ctx (strict): every reference-answer claim was
supported by the text in context (Section 4.2).
In the instructor’s review of 184 responses (Section 3.5), the
instructor agreed with the judge’s verdict on all but 2 scores,
39 of the 40 judge’s ungrounded and low-score calls at both
budgets, a random sample of 40 high-scoring grounded an-
swers, and 95 out of 100 of the closed-book verdicts.
4.1 Representation Under a Matched Budget
Table 3 gives the primary comparison. The two representa-
tions trade places by question class. Oncross-pageques-
tions the compiled wiki is ahead: B-nav scores0.47points
higher (CI [0.24, 0.73], excluding zero) and grounds every
answer, against 96% for A-ret. Ontopic-pagequestions vec-
tor RAG is ahead: A-ret’s score is0.20points higher and it
grounds every answer, against 93% for B-nav. Neither topic-
page interval excludes zero, although the groundedness in-
terval reaches it. Over all 100 questions the two are indistin-
guishable (+0.13[−0.07,+0.32]).
The cross-page gap follows from what reached the an-
swerer. Every gold source was in context for 87% of cross-
page questions under navigation, against 71% under re-
trieval. A-ret’s 13 cross-page questions with incomplete gold
coverage scored lower (9.23) than its 32 with complete cov-
erage (9.59), and they include both of its ungrounded cross-
page answers. A plausible mechanism is that ten chunks
ranked by similarity to the question as a whole tend to
come from whichever topic dominates the question’s word-
ing, whereas B-nav, reading from an index of topics, can
open a page for each topic the question involves. It did this
while consuming fewer material tokens on average than A-
ret (9,591 vs. 11,873). It hit the 15,000-token cap on only 10
7

Topic-page Cross-page
Recall All Recall All
Reference contexts
Gold raw files 99.3% 96% 98.7% 96%
Whole wiki 94.1% 82% 99.6% 98%
k=10/ 15k A-ret97.8% 87%90.1% 53%
B-nav 94.9% 82%98.1% 87%
k=5/ 7.5k A-ret 91.7% 73% 77.2% 24%
B-nav92.0% 80% 91.4% 67%
Table 4:Claim-level context recall (n=45per class; unanswerable
controls excluded). Recall: mean share of reference-answer claims
supported by the text the answerer saw. All: share of questions with
every claim supported.
of 100 questions.
On topic-page questions the advantage reverses. B-nav
had the gold page in context as often as A-ret did (98%
each). Its losses there come from what the wiki page leaves
out, not from navigation. B-nav’s three ungrounded topic-
page answers were all flagged and scored 4–9. The clearest
case, its lowest score (4), was a question about split-selection
bias in exhaustive tree search and how the GUIDE algorithm
avoids it. The relevant reading is in the raw corpus, but the
wiki never mentions GUIDE. B-nav and B-full both said the
wiki did not cover it, while both raw-material conditions an-
swered it fully (10/10). This is the minor cost of compilation
such that the wiki is a summary, and a question that depends
on detail the summary dropped can be lost.
Budget sensitivity.At half the budget (the lower half of
Table 3) the same pattern holds, and the groundedness gap on
cross-page questions widens. With five chunks, A-ret had ev-
ery gold source in context for only 44% of cross-page ques-
tions, and 27% of its cross-page answers went beyond the
material (all but one flagged). B-nav, which still read the in-
dex plus about two pages, grounded 93% (+20points, CI [4,
36]). The score differences point the same way as atk=10,
but neither interval excludes zero at this budget. B-nav hit the
7,500-token cap on 69 of 100 questions and made its only un-
justified refusal at this budget. The reduced budget therefore
constrains navigation as well as retrieval.
4.2 Claim-Level Context Recall
The gold-in-context figures in Table 3 overstate retrieval
more than navigation. Of the 76 questions the lenient check
counts as fully covered for A-ret atk=10, 19 (25%) were
missing at least one reference claim from the retrieved text.
For B-nav the figure was 11 of 83 (13%). Atk=5, A-ret’s
share rises to 41%. Retrieval often returns a chunk from the
right file but the wrong section of it.
Measured at the claim level, the cross-page gap is about
twice as large as the more lenient measure suggests (Table 4).
At the primary budget, every reference claim was in context
for 87% of B-nav’s cross-page questions, against 53% forA-ret: a difference of+33points (CI [18, 49]), compared
with+16[0, 31] under the lenient check. Mean claim recall
differs by+8.0points [4.2, 12.1]. Atk=5the gap widens
to+42points [24, 60] in the share with every claim present,
and to+14.2points [6.5, 21.7] in mean recall. On topic-
page questions RAG retrieval remains slightly ahead at the
primary budget (−2.9points mean recall [−6.7,+0.2]).
The reference contexts locate the source of each condi-
tion’s misses. The gold files support 99% of claims, so the
claims are recoverable from the course material. The whole
wiki supports 99.6% of cross-page claims but only 94.1%
of topic-page claims. B-nav’s topic-page recall (94.9%) is
at that ceiling. Its topic-page shortfall is therefore detail the
compiled pages omit, not a navigation failure, consistent
with the GUIDE example above. A-ret’s cross-page short-
fall, by contrast, comes from retrieval, since the raw files it
searches contain every claim.
4.3 Long Context and the Cost of Navigation
With no selection step, the two representations are indistin-
guishable: B-full−A-full is−0.04[−0.26,+0.10] overall,
and neither class interval excludes zero. Having the whole
corpus in context removes the cross-page gap: A-full scores
9.89 on cross-page questions, against A-ret’s 9.49. The gap
is therefore a retrieval effect rather than a property of the raw
text. Navigation, for its part, costs nothing measurable: B-
full−B-nav is+0.01[−0.09,+0.10] overall and0.00on
cross-page questions. B-nav matches the whole-wiki condi-
tion while reading about 3 of 21 pages. Its final-call input av-
erages 13,937 tokens, against 96,031 for B-full and 338,671
for A-full.
Query cost.B-nav’s selection step is not free. It averages
2.35 model calls per question, so the tokens billed across all
of its calls (20,186 on average) slightly exceed A-ret’s single
call (18,847). Mean latency was similar (25 s vs. 28 s). The
full-context conditions rely on prompt caching. Without it,
A-full would send about 18 times as many tokens per ques-
tion as A-ret. Ingest cost (compiling the wiki, embedding the
chunks) was not measured.
4.4 Relation to Hypotheses
H1(A-ret at least as good as B-nav on topic-page questions,
at lower cost) is supported on quality. A-ret is numerically
ahead on topic-page score and groundedness at both bud-
gets, and B-nav is not ahead on either. It is only weakly sup-
ported on cost: A-ret needs one call instead of about two,
but its billed input tokens are about 7% lower and its la-
tency is no lower.H2(B-nav outperforms A-ret on cross-
page questions) is supported. The score gain at the primary
budget excludes zero, and so does the groundedness gain at
the tighter budget.H3(a set of trade-offs rather than a single
winner) is supported. Retrieval has a weak lead on single-
topic lookup and the wiki on cross-topic synthesis, and the
two are tied overall. Removing the selection step (A-full vs.
B-full) erases the difference between the representations al-
together, at many times the context cost.
8

5 Discussion
5.1 RQ1/RQ2: Structure-at-Ingest vs. Retrieval-at-
Query
RQ1 asked whether an LLM-compiled wiki improves re-
sponse quality over vector RAG at a matched budget. The
answer depends on the question, which is RQ2’s concern.
Overall the two are tied. The wiki is ahead on questions
that link two or three course topics, and vector RAG is
slightly ahead on questions about one topic. It should be
noted that the only statistically significant differences show
the wiki outperforms the RAG system on linked topics and
the effect can be compounded when token budget constraints
are implemented. This is the pattern Cochran (2026) re-
port on a research-paper corpus, and it fits the account in
the graph- and structure-augmented retrieval literature (Peng
et al. 2024; AboulEla et al. 2025). Similarity search ranks
chunks against the question as a whole, so a question span-
ning two topics tends to retrieve mostly from one. A navi-
gator reading from an index of topics can open each page
the question names. The long-context conditions support this
reading. With everything in context, raw and compiled mate-
rial perform the same, so the wiki’s advantage on cross-page
questions comes fromselection, not from compilation mak-
ing the content itself better. The compiled structure is what
lets a small budget select well. B-nav matched the whole-
wiki condition while reading about 14% of it, which sug-
gests potentially significant implications for larger and more
complex corpora in terms of grounded quality with a fixed
budget.
On single-topic questions, compilation has a cost. A con-
cept page summarizes its sources, and a question that de-
pends on a detail the summary dropped cannot be answered
from the wiki, whether it is read selectively or in full. Re-
trieval over the raw files does not have this failure mode
when the right chunk is found, and for single-topic questions
it usually was (98% gold coverage). For a course tutor, this
suggests the two representations are complementary rather
than competing. For example, a navigator could fall back to
the raw files a page cites when the page itself does not cover
a question. It should be noted that in all the simulations this
happened less than 1 percent of the time.
5.2 Grounding Is Mostly a Matter of Having Material
At the primary budget the two representations are equally
grounded: A-ret grounded 97% of its answers and B-nav
96%. No grounded condition fabricated, in the sense of go-
ing beyond the material without telling the student.
The large contrast is between having course material and
not. The closed-book answerer is fluent and mostly correct,
but most of its answers include claims the student cannot
trace to the course. Retrieval failure does still cost ground-
edness, as thek=5run shows. When only five chunks are
retrieved, a quarter of A-ret’s cross-page answers go beyond
the material. Even then, the answerer almost always says so.
For practice, the instruction to cite sources and to flag un-covered material, which all grounded conditions shared, may
matter as much for groundedness as the representation itself
does.
5.3 Limitations
Generalization is untested beyond a single course and its
topic mix. It is certainly possible that with a large dataset or
across a variety of topics not associated with Data Science
that performance could vary. The judge was checked by a
single human lead review. A more robust review from multi-
ple perspectives would likely help to validate the judge’s re-
sults. Finally, each condition was answered and graded once
per question. The bootstrap CIs therefore cover question-
sample error but not answerer or judge stochasticity, which
would require multiple runs.
5.4 Future Work
Query cost is measured, but citation alignment, robustness
to curriculum updates and ingest cost are not included in this
study. As mentioned above repeated runs to measure vari-
ability in the outputs would likely enhance the results. In-
creasing the complexity of the questions and including mul-
timodal data would also be an interesting measure of durabil-
ity of the Wiki method. Finally, testing of the effectiveness
of the method in a classroom setting connected to learning
outcomes is also an obvious next step.
References
Sarah AboulEla, Parsa Zabihitari, Nour Ibrahim, Majid Afshar, and
Rasha F. Kashef. Exploring RAG solutions to reduce halluci-
nations in LLMs. In2025 IEEE International Systems Con-
ference (SysCon), pages 1–8, 2025. doi: 10.1109/syscon64521.
2025.11014810.
Aaron Brown, Marius Roman, and Barry Devereux. A systematic
literature review of retrieval-augmented generation: Techniques,
metrics, and challenges.arXiv preprint arXiv:2508.06401, 2025.
doi: 10.48550/arxiv.2508.06401.
T. O. Cochran. Vector RAG vs LLM-compiled wiki: A prereg-
istered comparison on a small multi-domain research corpus.
arXiv preprint arXiv:2605.18490, 2026. doi: 10.48550/arxiv.
2605.18490.
Shahul Es, Jithin James, Luis Espinosa-Anke, and Steven Schock-
aert. RAGAS: Automated evaluation of retrieval augmented gen-
eration.arXiv preprint arXiv:2309.15217, 2023. doi: 10.48550/
arxiv.2309.15217.
Fei Gao, Si-Yuan Xu, Wei Hao, and Tao Lu. KA-RAG: Integrat-
ing knowledge graphs and agentic retrieval-augmented gener-
ation for an intelligent educational question-answering model.
Applied Sciences, 15(23), 2025. doi: 10.3390/app152312547.
Yufang Hou, Alessandra Pascale, Javier Carnerero-Cano, Tigran
Tchrakian, Radu Marinescu, Elizabeth Daly, Inkit Padhi, and
Prasanna Sattigeri. WikiContradict: A benchmark for evaluating
LLMs on real-world knowledge conflicts from Wikipedia.arXiv
preprint arXiv:2406.13805, 2024. doi: 10.52202/079017-3481.
Anish Jain, Lei Cui, and Sijia Chen. Aligning LLMs for the
classroom with knowledge-based retrieval: A comparative RAG
study. In2025 IEEE International Conference on Teaching,
9

Assessment, and Learning for Engineering (TALE), pages 1–8,
2025. doi: 10.1109/tale66047.2025.11346682.
Andrej Karpathy. LLM Wiki. GitHub Gist,
April 2026. URL https://gist.github.com/karpathy/
442a6bf555914893e9891c11519de94f. Created 4 April
2026. Accessed 1 December 2026.
Yuhe Ke, Liyuan Jin, Kabilan Elangovan, Hairil Abdullah, Nan Liu,
Alex Tiong Heng Sia, Chai Rick Soh, Joshua Yi Min Tung, Jas-
mine Ong, Chun-Ju Kuo, Shao-Chun Wu, Vesela Kovacheva, and
Daniel Ting. Retrieval augmented generation for 10 large lan-
guage models and its generalizability in assessing medical fit-
ness.npj Digital Medicine, 8, 2025. doi: 10.1038/s41746-025-
01519-z.
Greg Kestin, Kelly Miller, Anna Klales, Timothy Milbourne, and
Gregorio Ponti. AI tutoring outperforms in-class active learn-
ing: An RCT introducing a novel research-based design in an
authentic educational setting.Scientific Reports, 15, 2025. doi:
10.1038/s41598-025-97652-6.
Eunhye Grace Ko, Hakeoung Hannah Lee, Anjali Singh, Lily
Boddy, Kasey Ford, and Earl W. Huff. Toward scalable and re-
sponsible integration of course-specific AI tutors: Instructor ex-
periences with a campus-wide platform. InProceedings of the
2026 CHI Conference on Human Factors in Computing Systems,
2026. doi: 10.1145/3772318.3791298.
Zachary Levonian, Chenglu Li, Wangda Zhu, Anoushka Gade,
Owen Henkel, Millie-Ellen Postle, and Wanli Xing. Retrieval-
augmented generation to improve math question-answering:
Trade-offs between groundedness and human preference.arXiv
preprint arXiv:2310.03184, 2023. doi: 10.48550/arxiv.2310.
03184.
Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni,
Vladimir Karpukhin, Naman Goyal, Heinrich Küttler, Mike
Lewis, Wen-tau Yih, Tim Rocktäschel, Sebastian Riedel, and
Douwe Kiela. Retrieval-augmented generation for knowledge-
intensive NLP tasks.Advances in Neural Information Process-
ing Systems, 33:9459–9474, 2020.
Jiarui Li, Ye Yuan, and Zehua Zhang. Enhancing LLM factual
accuracy with RAG to counter hallucinations: A case study
on domain-specific queries in private knowledge-bases.arXiv
preprint arXiv:2403.10446, 2024. doi: 10.48550/arxiv.2403.
10446.
Yan Li, Yuanyuan Wu, and Thomas K. F. Chiu. How teacher pres-
ence affects student engagement with a generative artificial in-
telligence chatbot in learning designed with first principles of
instruction.Journal of Research on Technology in Education, 58
(5), 2025a. doi: 10.1080/15391523.2025.2493942.
Zhixun Li, Zhen Wang, Wei Wang, Kevin Hung, Haoran Xie, and
Fu Lee Wang. Retrieval-augmented generation for educational
application: A systematic survey.Computers and Education: Ar-
tificial Intelligence, 8:100417, 2025b. doi: 10.1016/j.caeai.2025.
100417.
Jasper Linders and Jakub M. Tomczak. Knowledge graph-extended
retrieval augmented generation for question answering.Applied
Intelligence, 55, 2025. doi: 10.1007/s10489-025-06885-5.
Subhankar Maity, Aniket Deroy, and Sudeshna Sarkar. Leveraging
in-context learning and retrieval-augmented generation for auto-
matic question generation in educational domains. InProceed-ings of the 16th Annual Meeting of the Forum for Information
Retrieval Evaluation, 2024. doi: 10.1145/3734947.3734949.
Alexandra Neagu, Jeffrey T. H. Wong, Marcus Messer, Rhodri Nel-
son, and Peter B. Johnson. Rethinking scaffolding in LLM tu-
tors: The interactional mismatch between benchmarks and real-
world deployments.arXiv preprint arXiv:2606.15766, 2026.
doi: 10.48550/arxiv.2606.15766.
Fnu Neha, Deepshikha Bhati, and Deepak Kumar Shukla.
Retrieval-augmented generation (RAG) in healthcare: A compre-
hensive review.AI, 6(9), 2025. doi: 10.3390/ai6090226.
Boci Peng, Yun Zhu, Yongchao Liu, Xiaohe Bo, Haizhou Shi,
Chuntao Hong, Yan Zhang, and Siliang Tang. Graph retrieval-
augmented generation: A survey.ACM Transactions on Infor-
mation Systems, 44:1–52, 2024. doi: 10.1145/3777378.
Karthik Sunil and Aalok Thakkar. SocraticAI: Transforming LLMs
into guided CS tutors through scaffolded interaction.arXiv
preprint arXiv:2512.03501, 2025. doi: 10.48550/arxiv.2512.
03501.
Maung Thway, Jose Recatala-Gomez, Fun Siong Lim, Kedar Hip-
palgaonkar, and Leonard W. T. Ng. Harnessing GenAI for higher
education: A study of a retrieval augmented generation chatbot’s
impact on learning.Journal of Chemical Education, 102(9),
2025. doi: 10.1021/acs.jchemed.5c00113.
Vince Wall, Alison Bedford, and Petrea Redmond. Generative arti-
ficial intelligence in education: Initial principles developed from
practitioner reflexive research.The Journal of Educational Re-
search, 118(6), 2025. doi: 10.1080/00220671.2025.2510398.
Xiaoyu Wang, Zamzami Zainuddin, and Chin Hai Leng. Genera-
tive artificial intelligence in pedagogical practices: A systematic
review of empirical studies (2022–2024).Cogent Education, 12
(1), 2025. doi: 10.1080/2331186x.2025.2485499.
Brian Wright, Vishwanath Guruvayur, Luke Napolitano, Doruk
Ozar, Ali Rivera, Ananya Sai, and Bereket Tafesse. Using digi-
tal textbook and classroom data to explore multimodal (audio,
visual, & textual) LLM retrieval techniques. InProceedings
of the Sixth Workshop on Intelligent Textbooks (iTextbooks’25),
volume 4010 ofCEUR Workshop Proceedings, Palermo, Italy,
2025. URL https://ceur-ws.org/V ol-4010/itb25_s2s3.pdf.
Rong Wu and Zhonggen Yu. Do AI chatbots improve students’
learning outcomes? Evidence from a meta-analysis.British Jour-
nal of Educational Technology, 55(1), 2024. doi: 10.1111/bjet.
13334.
Xinning Wu, Pei Zhu, Jinliang Zhang, Mengwei Yin, and Yingxi
Wang. ChatGPT’s impact on student learning outcomes: A meta-
analysis of 35 experimental studies.Humanities and Social Sci-
ences Communications, 13(1), 2026. doi: 10.1057/s41599-026-
07019-z.
Shungeng Xu, Zhenghan Yan, Chengzhi Dai, and Fan Wu. MEGA-
RAG: A retrieval-augmented generation framework with multi-
evidence guided answer refinement for mitigating hallucinations
of LLMs in public health.Frontiers in Public Health, 13, 2025.
doi: 10.3389/fpubh.2025.1635381.
Yingli Zhou, Yaodong Su, Youran Sun, Shu Wang, Taotao Wang,
Runyuan He, Yongwei Zhang, Sicong Liang, Xilin Liu, and
Yuchi Fang. In-depth analysis of graph-based RAG in a uni-
fied framework.arXiv preprint arXiv:2503.04338, 2025. doi:
10.48550/arxiv.2503.04338.
10

Xiangrong Zhu, Yuexiang Xie, Yi Liu, Yaliang Li, and Wei Hu.
Knowledge graph-guided retrieval augmented generation. In
Proceedings of the 2025 Conference of the North American
Chapter of the Association for Computational Linguistics, pages
8912–8924, 2025a. doi: 10.48550/arxiv.2502.06864.
Zulun Zhu, Tiancheng Huang, Kai Wang, Junda Ye, Xinghe Chen,
and Siqiang Luo. Graph-based approaches and functionalities in
retrieval-augmented generation: A comprehensive survey.ACM
Computing Surveys, 2025b. doi: 10.1145/3795880.
11