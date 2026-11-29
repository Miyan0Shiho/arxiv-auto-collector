# Rethinking Document Indexing for LLM-based Analysis

**Authors**: Donna Pham, Zhongwei Xu, Siyuan Dong, Haotian Gong, Lin Ma

**Published**: 2026-11-23 23:10:00

**PDF URL**: [https://arxiv.org/pdf/2611.31679v1](https://arxiv.org/pdf/2611.31679v1)

## Abstract
Documents such as clinical records, legal contracts, and scientific papers are increasingly analyzed with large language models (LLMs). The naïve approach of prompting the model with the full text for every question is slow, expensive, prone to hallucination on long inputs, and reuses no work across questions. Retrieval-augmented generation (RAG) systems build reusable state to address this, but they store it as embedded chunks: slicing text into fragments can lose the meaning that spans them, and the resulting index is tied to one embedding model, so it must be rebuilt whenever that model changes. Answering many questions over a large body of data without a full rescan, however, is not a new problem: it is the problem database indexes have been solving for decades, and we argue that this accumulated index design knowledge is waiting to be revisited for LLM access.
  As a concrete starting point, we propose Periplus, a hierarchical plain-text index inspired by the classic B+ tree. It arranges a document into pages running from general summaries at the root to specific ones at the leaves, so that each level guides the search into the next. But it departs from the B+ tree in three ways suited to LLM access: content lives at every level, the pages are plain text rather than attribute values, and navigation follows the relevance of a page summary to the question rather than a key comparison. The structure itself is discovered per document by the LLM rather than hand-designed in advance. In a preliminary evaluation on narrative and contract corpora, Periplus comes within 0.1--0.9 percentage points of the strongest baseline's accuracy while consuming 70--72\% fewer total tokens. These early results are encouraging, and they offer only a glimpse of what index design can bring to LLM-based analysis.

## Full Text


<!-- PDF content starts -->

Rethinking Document Indexing for LLM-based Analysis
Donna Pham, Zhongwei Xu, Siyuan Dong, Haotian Gong, Lin Ma
University of Michigan
Ann Arbor, Michigan, USA
{phdonn,xzw,dougdong,haotiang,linmacse}@umich.edu
ABSTRACT
Documents such as clinical records, legal contracts, and scientific pa-
pers are increasingly analyzed with large language models (LLMs).
The naïve approach of prompting the model with the full text for
every question is slow, expensive, prone to hallucination on long
inputs, and reuses no work across questions. Retrieval-augmented
generation (RAG) systems build reusable state to address this, but
they store it as embedded chunks: slicing text into fragments can
lose the meaning that spans them, and the resulting index is tied to
one embedding model, so it must be rebuilt whenever that model
changes. Answering many questions over a large body of data with-
out a full rescan, however, is not a new problem: it is the problem
database indexes have been solving for decades, and we argue that
this accumulated index design knowledge is waiting to be revisited
for LLM access.
As a concrete starting point, we propose Periplus, a hierarchical
plain-text index inspired by the classic B+ tree. It arranges a doc-
ument into pages running from general summaries at the root to
specific ones at the leaves, so that each level guides the search into
the next. But it departs from the B+ tree in three ways suited to
LLM access: content lives at every level, the pages are plain text
rather than attribute values, and navigation follows the relevance of
a page summary to the question rather than a key comparison. The
structure itself is discovered per document by the LLM rather than
hand-designed in advance. In a preliminary evaluation on narrative
and contract corpora, Periplus comes within 0.1–0.9 percentage
points of the strongest baseline’s accuracy while consuming 70–72%
fewer total tokens. These early results are encouraging, and they
offer only a glimpse of what index design can bring to LLM-based
analysis.
1 INTRODUCTION
Documents such as clinical records, legal contracts, and scientific
papers are routinely examined in depth, and analyzing them by
hand is slow and labor-intensive. A recent and promising line of
work uses large language models (LLMs) to do this automatically,
answering the free-form questions that previous keyword and ex-
traction tools could not [15, 18].
However, prompting an LLM with the full document on every
question incurs a token cost linear in document length, compound-
ing when the same document is analyzed repeatedly: a patient
Code Availability.The Periplus implementation is publicly available at https://github.
com/umich-db/Periplus.
This paper is published under the Creative Commons Attribution 4.0 International
(CC-BY 4.0) license. Authors reserve their rights to disseminate the work on their
personal and corporate Web sites with the appropriate attribution, provided that you
attribute the original work to the authors and CIDR 2027. 17th Annual Conference
on Innovative Data Systems Research (CIDR ’27). January 24-27, Amsterdam, The
Netherlands.
(a) B+ tree index: Routes by key comparison
Key = 42
17 30 58
7 12 17 23 30 42 58 77
(b) Our index: Routes by LLM reading text summary
Question
Root summary
Category Category Category
Subject Subject Subject Subject Subject Subject
Source document Evidence spansFigure 1: (a) A B+ tree routes a lookup by comparing a search
key against separator keys, and content lives only at the
leaves. (b) Periplus preserves the hierarchy but replaces sep-
arator keys with plain-text summaries and key comparison
with an LLM reading them. Content lives at every level, and
each subject points back to its evidence spans in the source
document.
record consulted over time, a contract revisited across legal matters,
a scientific paper queried for distinct analyses. Long contexts also
degrade accuracy, as models miss evidence buried in long inputs
even when it is present [ 13]. Recent systems decompose execu-
tion into agentic pipelines (DocETL [ 18]) or declarative queries
(Lotus [ 15], Palimpzest [ 12]) over text chunks, yet they remain
stateless: each query is processed from scratch over the raw source
text, paying the full cost of ingestion again on every query.
A natural optimization is to precompute an intermediate state
once for reuse across queries, which we broadly categorize into
two families of approaches.
The first family builds a vector index over the document:
RAG [ 10] embeds chunks as vectors, and GraphRAG [ 5] and Ligh-
tRAG [ 7] add graph structure for whole-document questions. But
chunking severs connections between distant passages, top- 𝑘re-
trieval surfaces only a few, and the index is tied to one embedding
model, forcing a rebuild whenever it changes.The second family
supports structured document queries:Evaporate [ 1] and Doc-
topus [ 3] extract targeted attributes into tables. ZenDB [ 11] takes a
hierarchical approach, building a tree from document sections and
headers with summaries at each node to guide query-time retrieval
for SQL analytics. ZenDB also supports lazily specified attributes
rather than requiring all attributes to be extracted upfront. How-
ever, its tree organization follows the document’s existing section
arXiv:2611.31679v1  [cs.DB]  23 Nov 2026

CIDR’27, January 24-27, 2027, Amsterdam, The Netherlands Donna Pham, Zhongwei Xu, Siyuan Dong, Haotian Gong, Lin Ma
structure, and its query interface operates over user-defined rela-
tional tables. This makes it less direct to ask open-ended questions
that require connecting information across sections without first
expressing the analysis through a structured schema.
In this paper, we explore a different path.We return to the suc-
cessful principles from the database literature, where answering many
queries over a large body of data without rescanning it is precisely
the problem that the index, and in particular the B+ tree [ 2,4], has
solved for decades.We presentPeriplus, a prototypehierarchical,
plain-text index inspired by the B+ treethat any LLM can read
directly (Figure 1): a high-level summary at the root, category-level
summaries beneath it, and subjects with detailed fields at the leaves.
Periplus is built once for the target document(s) and consulted by
every subsequent analysis, just as a database index is built once
and reused for every query. Similar to a B+ tree, which sizes its
nodes to a disk page, Periplus sizes them to the answering model’s
context window.
Periplus borrows the B+ tree’s shape and hierarchical access over
pages, but departs from it in three ways suited to LLM access. Con-
tent lives at every level, not only at the leaves, so many questions
are answered from an internal summary without descending fur-
ther, much as a covering index answers a query without touching
the base table [ 6]. The pages are plain text rather than embedded
vectors, so any model can read them, context across distant pas-
sages is preserved rather than isolated in chunks, and nothing needs
rebuilding when models change. And navigation is semantic: the
model judges which summaries are relevant rather than compar-
ing a search key, and because the organization is discovered from
document content rather than defined by its existing section hier-
archy or a user-specified relational schema, Periplus supports deep,
open-ended analysis without requiring predefined query attributes.
Realizing this vision raises a range of research questions. As an
initial exploration, we design and implement Periplus, a prototype
index for a single document, covering how its structure is discov-
ered, how the document is compiled into it, how the resulting tree
is balanced, and how queries are answered against it (Section 3). In
a preliminary evaluation on movie screenplays (NarrativeQA [ 9])
and legal contracts (CUAD [ 8]), Periplus comes within 0.1–0.9 per-
centage points in accuracy of the strongest baseline, DocETL, while
consuming 70–72% fewer total tokens (Section 4).
Much of the machinery that makes database indexes practical
remains to be worked out here: updates, concurrent access, cheaper
construction and lookup, and extension from one document to
a corpus. Nevertheless, our preliminary results suggest classical
index design is a productive lens for LLM-based document analysis:
Periplus already approaches the accuracy of the strongest baseline
at a fraction of its token cost, and this paper is an early step toward
revisiting decades of index design knowledge for this setting.
2 RELATED WORK
We categorize existing approaches to LLM-based document analysis
into three distinct paradigms based on how they manage state,
execution cost, and schema flexibility.
Stateless Execution Pipelines.The most straightforward ap-
proach evaluates each query directly over the raw text. Advanced
declarative systems decompose complex queries into sequences ofLLM operators over document chunks: DocETL [ 18] does so with
agentic query rewriting, extended by interactive steering [ 19] and
multi-objective optimization [ 21], while Lotus [ 15] and Palimpzest [ 12]
optimize similar declarative plans. Flexible and schema-free, these
pipelines arestatelessbut every query re-pays the full reading cost,
and long inputs raise hallucination rates [13, 16].
Vector, Graph, and Tree Indexes.A second paradigm precom-
putes reusable state over text chunks. RAG [ 10] retrieves the top- 𝑘
embedded chunks, GraphRAG [ 5] and LightRAG [ 7] layer entity
graphs and community summaries over them for global queries,
and LEANN [ 20] prunes the vector index to cut storage, targeting
footprint rather than retrieval quality. Among these methods, RAP-
TOR [ 17], which recursively clusters and summarizes chunks into
a tree of summaries, has the closest layout to Periplus. RAPTOR
fixes one set of choices in a much larger space: how the hierarchy
is constructed, what each node stores, and how a query descends it
are all open design decisions. The database literature has explored
precisely these decisions for key-based access, and we argue that
this knowledge should inform index design for LLM-based analysis;
Periplus, described in Section 3, is one point in that space.
Structured Information Extraction.A third paradigm ex-
tracts targeted attributes into relational tables before query time,
as in Evaporate [ 1] and Doctopus [ 3], which selects budget-optimal
extraction strategies per attribute. These approaches work well for
known attributes, but their fixed extraction schemas limit questions
requiring unanticipated information or synthesis across passages.
ZenDB [ 11] instead builds a Semantic Hierarchical Tree (SHT) from
document sections and headers, using node summaries to locate
relevant passages and supporting lazy attribute extraction for SQL
queries. Unlike ZenDB’s section-based organization and relational
query interface, Periplus uses LLM-discovered semantic categories
and evidence-linked text pages to support free-form question an-
swering.
3 METHOD
3.1 Overview
We take the B+ tree as our starting point and ask which of its
elements remain applicable when the index must be read by a
model rather than searched by key. Periplus is a hierarchical, plain-
text index compiled once per document and consulted by every
later query (Figure 1b). We describe it following the conventional
presentation of a B+ tree: first its structure, then the invariants it
maintains, and finally the operations that manage them.
Structure.The tree has three types of nodes (root, internal, and
leaf). At the top, arootholds a dense, consolidated summary of the
entire document and routes queries to the internal level. Internal
nodes come in two forms:categories, the broad divisions of content
proposed at discovery, andgroupingnodes, inserted beneath a
category when it holds more subjects than a single node may hold,
so depth grows only where content forces it. At the leaf level sit
subjects: the concrete entities or thematic units of the text, such as a
character in a screenplay, a clause in a contract, or an experimental
procedure in a paper. Each subject records a small set offields
extracted directly from the source, and every field is linked to
the evidence span that produced it. The tree is therefore at least

Rethinking Document Indexing for LLM-based Analysis CIDR’27, January 24-27, 2027, Amsterdam, The Netherlands
Source document
c1
c2
c3
Extraction chunks with
overlaps (shaded)Per chunkDiscover: Propose the schema1
Movie overview
Characters Events Facts
Proposed schema with empty fieldsExtract: Two passes fill subjects2
Movie overview
Characters Events Facts
Elliot Darlene Heist Setting Timeline
Role: engineer, hacker
Actions: forms society
+ Relations: sister Darlenepass 1
pass 2Balance the tree3
Characters
Group 1 Group 2 Group 3Split
Borrow Merge
Figure 2: Compiling a document into Periplus. The document is split into overlapping chunks; (1) discovery proposes a schema
and a partial overview per chunk and merges them; (2) two extraction passes over the chunks fill the schema, each extracted
field recording its evidence span; (3) the balancing pass splits, borrows, and merges subject groups against occupancy bounds.
three levels deep, and deeper wherever grouping nodes are inserted.
Every node, at every level, is stored as human-readable plain text.
Invariants.A classical B+ tree of order 𝑏keeps every internal
node between⌈𝑏/2⌉and𝑏children, so search visits 𝑂(log𝑏𝑛)nodes.
Periplus keeps invariants of a similar shape, parameterized instead
by two budgets on what a query reads: arouting budget, the most
one routing step may read while choosing a direction (Section 3.4),
and ananswering budget, the total evidence a query may collect
(Section 3.5). A node’s summary may not exceed a capacity limit
(overflowing nodes split), and its child count stays inside a fanout
window enforced by split, borrow, and merge (Section 3.4); with
fanout bounded on both sides, a descent still reads only logarithmi-
cally many routing pages. We depart from the classical invariants
in two places: content lives at every level, so a query may be an-
swered before reaching a leaf, and balance is local to each category
rather than global, since forcing global symmetry onto unevenly dis-
tributed content degraded accuracy (Section 3.2). LLM inference is
performed at build time (discovery, extraction, revision) and query
time (routing the tree traversal and synthesizing the answer).
Operations.We design four operations for Periplus.Discovery
proposes the document’s schema (Section 3.2).Compilationfills
it (Section 3.3).Balancingrestores the occupancy invariants (Sec-
tion 3.4).Query answeringdescends the tree (Section 3.5). Other
index operations, including insert, delete, and concurrent access,
are not yet built; we discuss them in Section 3.6.
3.2 Discovering the Structure
Discovery proposes the document’s schema before any content is
extracted (Figure 2, Step (1)).
Cleaning and Chunking.The raw text is first stripped of down-
load artifacts and markup, then split into sequential chunks of about
30,000 characters that overlap by 2,000. Chunks are large enough
to keep the number of LLM calls small while still fitting comfort-
ably within the context window, and the overlap ensures that a
passage cut at one chunk’s edge appears in full in the adjacent one.
Compilation later reuses this same chunking (Section 3.3).
Proposing the Schema.Discovery runs one LLM call per chunk,
each proposing the categories it sees, the fields worth recording
under each, and a partial overview. The proposals are merged intoa single schema: categories with short descriptions and field tem-
plates, plus an initial overview that seeds the root. On a screenplay,
this might yieldcharacters,events, andfacts, with fields underchar-
acterssuch asrole,actions, andrelationships; nothing is templated
in advance. Merging uses fixed rules: repeated entries are dedu-
plicated by content, and the first non-empty description is kept.
This leaves an open question of how to reconcile entries that are
near-duplicates rather than exact ones. Discovery thus fixes only
the structural types and a provisional root overview; the concrete
subjects, field values, and evidence spans arrive during compila-
tion, which also revises the overview once extraction completes
(Section 3.3). In our current implementation, each subject page is
capped at 2,400 characters; content beyond the cap moves under
a grouping node with its own summary, as writing describes (Sec-
tion 3.3). Sizing this cap dynamically against extracted volume is
an open direction.
Top-Down Schema vs. Bottom-Up Clustering.Periplus fixes the
categories top-down, before any leaf is grouped. The alternative is
to build the index bottom-up, similar to the classic method to bulk-
load a B+ tree from sorted keys [ 6]. We tested a variant that forms
levels by recursively clustering embedding similarities across leaf
passages: it grouped similar subjects more cleanly, yet accuracy fell
from 55.5% to 47.1%. Keys carry a global order, and text carries none,
so deciding what belongs together requires a holistic reading of the
document. Local similarity clusters nearby facts but scatters the
context that jointly answers a single question. Whether a bottom-
up build can work remains an open question; within a category,
where the top-level decision is already fixed, we still use embedding
similarity to group subjects during balancing (Section 3.4).
3.3 Compiling a Document
After discovery, compilation reads every chunk and fills in the
schema in three steps: extract, revise, and write (Figure 2, Step (2)).
Extracting with Two Passes.Extraction runs two passes over the
chunks. The first pass reads each chunk against the discovered
schema and adds the subjects it finds (e.g., specific characters or
events) to a running merged record; categories remain fixed while
subjects accumulate. Reading each chunk in isolation, however, the
first pass cannot connect a passage to a subject that a different chunk
introduced. The second pass therefore revisits each chunk with the

CIDR’27, January 24-27, 2027, Amsterdam, The Netherlands Donna Pham, Zhongwei Xu, Siyuan Dong, Haotian Gong, Lin Ma
merged record in context, attaching such passages to the subjects
they describe, filling still-empty fields, and recovering details that
looked incidental on an isolated read. Carrying the record in context
requires it to fit within the model’s context window, which holds
on the corpora we evaluate.
The model returns each field as either a list or a single value,
and merging handles the two cases differently. List fields, such
as a character’sactions, accumulate entries with exact duplicates
removed. Single-value fields, such as a character’srole, keep the
first non-empty value, on the assumption that a document defines
a fact where it first states it; resolving conflicting values more
comprehensively is left to future work.
Compressing a document into a schema inevitably leaves things
out. When a subject was extracted but its page omits a detail a later
question needs, that detail is still reachable: every extracted field
carries its exact evidence span, so the query can fall back to the
originating chunk (Section 3.5). Content that fits no category at all
is not recovered this way, and remains a limitation of compilation.
Revising the Root.After the second pass, one further LLM call
rewrites the root’s provisional overview against the full merged
record, since the provisional draft saw only per-chunk glimpses;
the result is a dense, document-wide summary every query begins
reading first (Section 3.5).
Writing.Writing materializes Periplus into plain-text files: one
overview file at the root summarizing the schema, and one file
per subject under its parent category, matching the hierarchy in
Figure 1b. Each page is capped at 2,400 characters. When a category
holds more subjects than one page can list, writing insertsgrouping
nodesto hold the overflow, keeping children in the order extraction
produced them. Writing also records the shortrouting descriptor
for the root and each internal node for tree traversal, and the links
between related subjects that queries follow laterally (Section 3.5).
3.4 Balancing the Tree
The tree at this point is at least three levels deep (root, categories,
subjects), plus the grouping nodes inserted at write time. It can also
be imbalanced because content extracted from the document may
not be evenly distributed: a screenplay may yield dozens of charac-
ters, but only a few settings, and the widest node in our corpus has
73 children. To keep every routing step within the routing budget,
a balancing step reshapes the raw hierarchy from the compilation
step, normalizing the depth and fanout that earlier phases produced
unevenly (Figure 2, Step (3)).
Deriving Occupancy Bounds.Both occupancy bounds derive from
the routing budget 𝐶. If a parent routing node allocates at most 𝐶
characters and each child routing descriptor consumes 𝑆characters,
the maximum node fanout 𝑓is capped at 𝑓=⌊𝐶/𝑆⌋ . In our configu-
ration (𝐶=4,000characters, 𝑆=120characters), fanout is capped at
𝑓=33, and, following textbook B+ tree occupancy rules, non-root
internal nodes are kept within the window [⌈𝑓/2⌉,𝑓]=[ 17,33].
The descriptor length 𝑆is itself a design knob with a trade-off:
longer descriptors give the router more to read but reduce the
fanout, thereby deepening the tree.Splitting via 1D Semantic Projection.A split triggers whenever a
node holds more than 𝑓children. The write-time groupings bound
page size, not fanout, and take children in arrival order, so wide
nodes survive compilation; splitting is what bounds fanout, and it
chooses group membership semantically. Classical B+ trees sort
scalar keys along a 1D axis, but text summaries have no natural
scalar order. To establish one without LLM calls, each child’s routing
descriptor is embedded with a local model and projected onto the
children’s first principal component, so similar children sit next
to each other. The ordered list is cut into contiguous, near-equal
groups, each becoming a new grouping node, and the split recurses
inside any group that still exceeds 𝑓, so a very wide category may
gain more than one grouping level.
Restoring Occupancy via Borrow and Merge.Splitting bounds
fanout from above, but some nodes sit below the floor ⌈𝑓/2⌉. These
are mostly the remainder groups that write-time grouping leaves
behind. An underfull group first borrows, adopting the most similar
children from a sibling that can give them up without itself drop-
ping below the floor; if no sibling can spare any, the group merges
with its most similar sibling. The pass traverses from the deepest
level upward, since repairing one level changes how many children
its parent holds and can push the parent out of range in turn, and
repeats until no node violates the bounds. A category whose total
subject count is below the floor is left alone. This preserves the
domain hierarchy discovered by the LLM: forcing global symmetry
across unevenly distributed categories degrades answer accuracy
(Section 3.2). The pass uses only local embeddings, which are dis-
carded once the build completes: nothing but plain text is stored,
so Periplus needs no rebuild when the reading model changes.
3.5 Answering Queries
A query is answered by orienting at the root and descending the
tree, falling back to the source text when Periplus cannot supply
the answer. The model synthesizes answers only from the collected
evidence, abstaining when the required facts are missing.
Orientation & Semantic Traversal.Execution pairs the query with
the root summary first, so the model has a document-wide overview,
then descends through category, grouping, and subject nodes. At
each level, a short LLM call reads only the children’s routing de-
scriptors and judges which are relevant, so a descent costs a handful
of brief calls rather than one long read of the document. Descent
is not the only way to move. Just as a B+ tree links its leaves so
that a search can continue sideways instead of returning to the
root, subjects carry links to related subjects, which may sit under
other categories (e.g., a character’s page links to the events that
character appears in). A query that lands on a subject can therefore
follow these links laterally rather than descend again from the root
when the model judges a linked subject relevant to the question. Se-
lected pages accumulate in a buffer capped at the answering budget
(12,000 characters), which bounds how far a query can roam, and is
then handed to the model with the instruction to return a concise
answer or output exactlynot found. Setting this budget adaptively,
rather than fixing it in advance, is an open direction.
Source-Grounded Fallback.Anot foundfrom Periplus triggers the
fallback: sometimes it points to the right subject, but its page omits

Rethinking Document Indexing for LLM-based Analysis CIDR’27, January 24-27, 2027, Amsterdam, The Netherlands
NarrativeQA020406080Judge Accuracy (%)
36.0
44.9
45.1
51.6
54.3
56.0
59.7
59.8
CUAD55.4
55.4
55.6
56.6
57.2
57.3
57.9
58.8Judge Accuracy across Benchmarks
Naive
DocETLLEANN
RAGGraphRAG
RAPTORDoctopus
Periplus
(a) Judge accuracy
NarrativeQA010203040Total Tokens (millions)
1.6+1.4
4.9+1.4
5.6+1.4
8.0+2.4
4.4+6.4
17.1
36.2
36.4
CUAD0102030
1.9+0.7
2.4+0.7
0.8+2.5
2.8+4.2
8.5
4.1+14.6
25.1
25.1Token Cost across Benchmarks
Answer (recurring) Build (one-time)
Naive
DocETLLEANN
RAGGraphRAG
RAPTORDoctopus
Periplus
(b) Input tokens, one-time build plus recurring answering
Figure 3: Measured results on NarrativeQA (885 free-form
questions over 30 movie screenplays) and CUAD (410 clause
questions over 10 legal contracts).
the specific detail the question asks for. Using the evidence spans
recorded during compilation (Section 3.3), the fallback returns to the
originating chunk and answers from the source text directly (instead
of rescanning the full document). On the corpora we evaluate, the
fallback fired on 18% of questions. When the source chunk also
does not contain the answer, the query returnsnot found.
3.6 Architectural Extensions and Future Work
Beyond the refinements noted above, a few index operations remain
unbuilt. The first is maintaining Periplus as its document changes:
amended contracts and revised papers call for aninsertthat folds
new content into the tree, and for adeletionthat removes what has
been superseded. Neither is as mechanical as its classical counter-
part, since a plain-text index must first decide which subjects the
new text belongs to, and whether it warrants reopening the schema
that discovery fixed. A second question is concurrency: when many
readers and writers share one index, as in interactive legal or clin-
ical analysis, what does latch crabbing look like for pages whose
summaries a writer may rewrite mid-traversal? Finally, Periplus
should extend from a single document to a corpus. Lifting each
document’s root summary into a higher-level node is the obvious
construction, but whether the right organization follows document
boundaries, rather than merging related documents or splitting
long ones, is an open question.
010203040
Answer Tokens (millions)354045505560Judge Accuracy (%)NaiveDocETL
LEANN
RAGGraphRAG
RAPTORDoctopusPeriplusCost vs Accuracy: NarrativeQA (30 movies, 885 Qs)(a) NarrativeQA
051015202530
Answer Tokens (millions)545556575859Judge Accuracy (%)NaiveDocETL
LEANNRAGGraphRAG
RAPTORDoctopusPeriplusCost vs Accuracy: CUAD (10 contracts, 410 Qs)
(b) CUAD
Figure 4: Answer cost versus judge accuracy. (a) NarrativeQA.
(b) CUAD. Each point is an approach; the star marks Periplus.
On both corpora, it sits near the top of the accuracy range at
a fraction of the answering cost of the stateless systems.
4 PRELIMINARY EVALUATION
4.1 Experimental Setup
We conduct a preliminary evaluation on two datasets with different
structures: thirty movie screenplays fromNarrativeQA[ 9] (885
free-form questions; hundreds of pages each, answers requiring
synthesis across distant scenes) and ten annotated legal contracts
fromCUAD[8] (410 clause questions; more regular structure).
GPT-5 [ 14] serves as the index-building and answering model,
while GPT-6.1 Sol acts as the judge that scores answer equiva-
lence against the references. We compare against representatives
of each family from Section 2: a full-document baseline (Naive:
the entire document fed to the model per question), the stateless
DocETL pipeline [ 18]1, the structured-extraction system Docto-
pus [ 3], and four vector-index baselines: RAG [ 10], GraphRAG [ 5],
RAPTOR [17], and LEANN [20].
We reportaccuracy, the fraction of answers the judge deems
equivalent to the reference, andcost, total input tokens split into
1MOAR [ 21] optimizes a DocETL pipeline for repeated execution; our workload targets
a different scenario where each question is asked once, so we run DocETL without it.

CIDR’27, January 24-27, 2027, Amsterdam, The Netherlands Donna Pham, Zhongwei Xu, Siyuan Dong, Haotian Gong, Lin Ma
one-time build and recurring answering. On CUAD’s many no-
answer questions, a system is correct only if it responds that the
contract does not contain the answer; we check this by looking
for phrases likenot foundin its output, the same check for every
system, instead of asking the judge. All numbers come from com-
plete, automated runs with no manual intervention. To validate the
judge, we blind-labeled a stratified sample of 112 verdicts (seven
per method per dataset) and agreed with it in 98% of cases.
4.2 Results
Accuracy on NarrativeQA.Figure 3a gives the ranking on Nar-
rativeQA. Periplus reaches 59.7% judge accuracy, second only to
DocETL (59.8%), a gap of just 0.1 percentage points. DocETL re-
processes the full document with agentic rewriting on every ques-
tion; instead, Periplus incurs a one-time pre-processing cost at
build time. The Naive baseline ranks third at 56.0%, followed by
Doctopus at 54.3%; NarrativeQA’s questions concentrate on charac-
ters and events that a well-chosen extraction schema can capture.
The vector-index baselines all fall below Naive: a top- 𝑘slice of a
hundreds-of-pages screenplay often omits the scenes a free-form
question depends on, while Periplus retains those cross-scene con-
nections in its structure. The inaccurate answers from Periplus
concentrate onwhyandhowquestions, where compression drops
the connective detail those questions depend on, even as the pages
preserve what happened; sizing pages against the query workload
(Section 3.3) is a potential optimization to keep that detail where
questions demand it.
Accuracy on CUAD.On legal contracts, the ranking changes.
Periplus reaches 57.9%, again second to DocETL (58.8%) and within
0.9 percentage points. The vector-index systems perform better on
contracts: GraphRAG rises from 44.9% to 57.2%, LEANN from 51.6%
to 55.4%, and RAG from 45.1% to 56.6%. CUAD’s questions are local
and templated, which chunked retrieval handles well. Doctopus
scores 55.4% on CUAD. Its edge is organizing scattered facts into a
table, and a contract arrives already organized into labeled clauses.
Here, Periplus’s misses focus on exact-value questions, where con-
solidation keeps a clause’s heading but drops the term within it;
better subject-level traversal and better-calibrated fallback to source
may help. Across both corpora, retrieval-based indexes are stronger
on the structured contracts, while extraction is more competitive
on narratives. Periplus chooses the organization per document and
is the only indexed system in the top two on both datasets.
Token cost.Figure 3b separates one-time build cost from recurring
answering cost. Stateless systems pay everything at answer time:
Naive spends 36.4M tokens on NarrativeQA and DocETL 36.2M,
roughly 41K per question, and both spend ∼25M again on CUAD.
Periplus inverts the pattern: 6.4M to build and 4.4M to answer all
885 NarrativeQA questions (about 5K each), 4.2M and 2.8M on
410 CUAD questions (about 7K each). This amounts to 70% fewer
total input tokens than DocETL on NarrativeQA and 72% fewer
on CUAD. The remaining index systems achieve cheaper builds
(0.7–2.5M) at lower accuracy, with two exceptions: GraphRAG’s
graph construction costs 14.6M on CUAD, 3.5 ×Periplus’s build,
for accuracy just below Periplus, and LEANN defers embedding to
query time, making its build nearly free but its answering the most
expensive of any index system (17.1M on NarrativeQA). Periplus’sone-time build cost is repaid quickly: at 5K per question against
DocETL’s 41K, the NarrativeQA build recovers after roughly 180
questions, six per screenplay, and the CUAD build after roughly
80, eight per contract, both within the first third of the measured
workload; every question thereafter costs about an eighth of the
stateless alternative (Figure 4).
5 CONCLUSION
This paper has argued that the design knowledge accumulated
around database indexes can be applied to LLM-based document
analysis, and has presented one such design, Periplus: a hierarchical
plain-text index in which an LLM discovers the schema, extraction
fills it, and a balancing pass enforces occupancy bounds derived
from the routing budget.
It comes within 0.1 percentage points of DocETL on NarrativeQA
and 0.9 percentage points on CUAD while answering at roughly an
eighth of the tokens, with a build cost repaid after six questions per
screenplay and eight per contract.
Much of the machinery that makes database indexes practical
remains to be revisited: how to update the index when the document
changes, how to coordinate concurrent readers and writers over a
shared index, and how to extend the index from a single document
to a corpus.
We offer this work as an early entry in that design space.
ACKNOWLEDGMENTS
This work was supported (in part) by the Google ML and Systems
Junior Faculty Award, the Google JAX AI Stack Research Award,
the NVIDIA Academic Grant Program Award, the AWS Agentic
AI Amazon Research Awards, and the University of Michigan’s
Strategic Initiative Fund.
REFERENCES
[1]Simran Arora, Brandon Yang, Sabri Eyuboglu, Avanika Narayan, Andrew Ho-
jel, Immanuel Trummer, and Christopher Ré. 2023. Language Models En-
able Simple Systems for Generating Structured Views of Heterogeneous Data
Lakes.Proceedings of the VLDB Endowment17, 2 (2023), 92–105. https:
//doi.org/10.14778/3626292.3626294
[2]Rudolf Bayer and Edward M. McCreight. 1972. Organization and Maintenance of
Large Ordered Indexes.Acta Informatica1 (1972), 173–189.
[3]Chengliang Chai, Jiajun Li, Yuhao Deng, Yuanhao Zhong, Ye Yuan, Guoren Wang,
and Lei Cao. 2025. Doctopus: Budget-aware Structural Table Extraction from
Unstructured Documents.Proceedings of the VLDB Endowment18, 11 (2025),
3695–3707. https://doi.org/10.14778/3749646.3749647
[4]Douglas Comer. 1979. The Ubiquitous B-Tree.Comput. Surveys11, 2 (1979),
121–137. https://doi.org/10.1145/356770.356776
[5]Darren Edge, Ha Trinh, Newman Cheng, Joshua Bradley, Alex Chao, Apurva
Mody, Steven Truitt, Dasha Metropolitansky, Robert Osazuwa Ness, and Jonathan
Larson. 2024. From Local to Global: A Graph RAG Approach to Query-Focused
Summarization.arXiv preprint arXiv:2404.16130(2024).
[6]Goetz Graefe. 2011. Modern B-Tree Techniques.Foundations and Trends in
Databases3, 4 (2011), 203–402. https://doi.org/10.1561/1900000028
[7]Zirui Guo, Lianghao Xia, Yanhua Yu, Tu Ao, and Chao Huang. 2025. LightRAG:
Simple and Fast Retrieval-Augmented Generation.arXiv preprint arXiv:2410.05779
(2025).
[8]Dan Hendrycks, Collin Burns, Anya Chen, and Spencer Ball. 2021. CUAD: An
Expert-Annotated NLP Dataset for Legal Contract Review. InThirty-fifth Confer-
ence on Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks
Track.
[9]Tomáš Kočiský, Jonathan Schwarz, Phil Blunsom, Chris Dyer, Karl Moritz Her-
mann, Gábor Melis, and Edward Grefenstette. 2018. The NarrativeQA Reading
Comprehension Challenge.Transactions of the Association for Computational
Linguistics6 (2018), 317–328.
[10] Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin,
Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel,

Rethinking Document Indexing for LLM-based Analysis CIDR’27, January 24-27, 2027, Amsterdam, The Netherlands
Sebastian Riedel, and Douwe Kiela. 2020. Retrieval-Augmented Generation for
Knowledge-Intensive NLP Tasks. InAdvances in Neural Information Processing
Systems (NeurIPS), Vol. 33. 9459–9474.
[11] Yiming Lin, Madelon Hulsebos, Ruiying Ma, Shreya Shankar, Sepanta Zeighami,
Aditya G. Parameswaran, and Eugene Wu. 2024. Towards Accurate and Ef-
ficient Document Analytics with Large Language Models.arXiv preprint
arXiv:2405.04674(2024).
[12] Chunwei Liu, Matthew Russo, Michael Cafarella, Lei Cao, Peter Baille Chen,
Zui Chen, Michael Franklin, Tim Kraska, Samuel Madden, Rana Shahout, and
Gerardo Vitagliano. 2025. Palimpzest: Optimizing AI-Powered Analytics with
Declarative Query Processing. In15th Annual Conference on Innovative Data
Systems Research (CIDR).
[13] Nelson F. Liu, Kevin Lin, John Hewitt, Ashwin Paranjape, Michele Bevilacqua,
Fabio Petroni, and Percy Liang. 2024. Lost in the Middle: How Language Models
Use Long Contexts.Transactions of the Association for Computational Linguistics
12 (2024), 157–173.
[14] OpenAI. 2025. Introducing GPT-5. https://openai.com/index/introducing-gpt-5/.
[15] Liana Patel, Siddharth Jha, Melissa Pan, Harshit Gupta, Parth Asawa, Carlos
Guestrin, and Matei Zaharia. 2025. Semantic Operators and Their Optimization:
Enabling LLM-Based Data Processing with Accuracy Guarantees in LOTUS.
Proceedings of the VLDB Endowment18, 11 (2025), 4171–4184. https://doi.org/10.
14778/3749646.3749685[16] Jesus Vicente Roig. 2026. How Much Do LLMs Hallucinate in Document Q&A
Scenarios? A 172-Billion-Token Study Across Temperatures, Context Lengths,
and Hardware Platforms.arXiv preprint arXiv:2603.08274(2026).
[17] Parth Sarthi, Salman Abdullah, Aditi Tuli, Shubh Khanna, Anna Goldie, and
Christopher D. Manning. 2024. RAPTOR: Recursive Abstractive Processing for
Tree-Organized Retrieval. InThe Twelfth International Conference on Learning
Representations (ICLR).
[18] Shreya Shankar, Tristan Chambers, Tarak Shah, Aditya G. Parameswaran, and
Eugene Wu. 2025. DocETL: Agentic Query Rewriting and Evaluation for Complex
Document Processing.arXiv preprint arXiv:2410.12189(2025).
[19] Shreya Shankar, Bhavya Chopra, Mawil Hasan, Stephen Lee, Björn Hartmann,
Joseph M. Hellerstein, Aditya G. Parameswaran, and Eugene Wu. 2025. Steering
Semantic Data Processing with DocWrangler. InProceedings of the 38th Annual
ACM Symposium on User Interface Software and Technology (UIST).
[20] Yichuan Wang, Zhifei Li, Shu Liu, Yongji Wu, Ziming Mao, Yilong Zhao, Xiao Yan,
Zhiying Xu, Yang Zhou, Ion Stoica, Sewon Min, Matei Zaharia, and Joseph E. Gon-
zalez. 2025. LEANN: A Low-Storage Vector Index.arXiv preprint arXiv:2506.08276
(2025).
[21] Lindsey Linxi Wei, Shreya Shankar, Sepanta Zeighami, Yeounoh Chung, Fatma
Ozcan, and Aditya G. Parameswaran. 2026. Multi-Objective Agentic Rewrites for
Unstructured Data Processing.Proceedings of the VLDB Endowment(2026).