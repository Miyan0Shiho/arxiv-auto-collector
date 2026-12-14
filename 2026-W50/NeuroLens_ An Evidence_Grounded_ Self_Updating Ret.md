# NeuroLens: An Evidence-Grounded, Self-Updating Retrieval-Augmented Generation Workbench for Parkinson's Disease Literature

**Authors**: Harshit Kumar, Saptarshi Bej

**Published**: 2026-12-08 09:16:46

**PDF URL**: [https://arxiv.org/pdf/2612.12791v1](https://arxiv.org/pdf/2612.12791v1)

## Abstract
The Parkinson's disease (PD) literature is growing faster than any single researcher can read: PubMed indexes more than 150,000 PD publications since 2000, and close to 11,000 appeared in 2025 alone. General-purpose large language models (LLMs) can summarise this literature fluently, but they often produce claims that cannot be traced to a source. We present NeuroLens, an open web workbench that couples a domain-specific retrieval-augmented generation (RAG) pipeline with literature analytics and an evidence-linked paper reader. NeuroLens indexes open-access PD full texts from PubMed Central using section- and table-aware chunking, retrieves evidence with a hybrid of dense vectors (bge-small-en-v1.5 in Qdrant) and BM25 fused with Reciprocal Rank Fusion, and re-scores candidates with an ONNX cross-encoder before a hosted LLM writes a structured answer in which every claim carries a numbered citation. Each citation resolves to the exact source passage, and one click opens the original paper at that passage, as a PDF with the match highlighted or as structured section-by-section text. When the retrieved evidence does not support an answer, the system says so instead of generating one. A scheduled job ingests newly published PubMed/PMC records daily or weekly, and an analytics workspace charts publication trends from 2000 to 2026 for 12 PD sub-fields. On a 30-question retrieval benchmark run on the production models and index, the full hybrid pipeline ranked an expected paper first for 61 percent of answerable questions and within the top three for 87 percent (MRR 0.74), outperforming BM25-only and dense-only retrieval; comparison-style questions were the hardest. An optional guardrail declined all seven unanswerable questions before generation, at the cost of one false refusal among 23 answerable ones. NeuroLens is available at https://neurolens.duckdns.org/.

## Full Text


<!-- PDF content starts -->

NeuroLens: An Evidence-Grounded, Self-Updating
Retrieval-Augmented Generation Workbench
for Parkinson’s Disease Literature
Harshit Kumar1Saptarshi Bej1,*
1School of Data Science, Indian Institute of Science Education
and Research (IISER) Thiruvananthapuram, Thiruvananthapuram, Kerala 695551, India
harshit22@iisertvm.ac.in,sbej7042@iisertvm.ac.in
*Corresponding author: Saptarshi Bej (sbej7042@iisertvm.ac.in)
Preprint, December 2026
Abstract
The Parkinson’s disease (PD) literature is growing faster than any single researcher
can read: PubMed indexes more than 150,000 PD publications since 2000, and close to
11,000 appeared in 2025 alone. General-purpose large language models (LLMs) can sum-
marise this literature fluently, but they frequently produce claims that cannot be traced to
a source. We presentNeuroLens, an open web workbench that couples a domain-specific
retrieval-augmented generation (RAG) pipeline with literature analytics and an evidence-
linked paper reader.NeuroLensindexes open-access PD full texts from PubMed Central
using section- and table-aware chunking, retrieves evidence with a hybrid of dense vectors
(bge-small-en-v1.5in Qdrant) and BM25, fuses the two rankings with Reciprocal Rank
Fusion, and re-scores candidates with an ONNX cross-encoder before a hosted LLM writes a
structured answer in which every claim carries a numbered citation. Each citation resolves to
the exact source passage, and one click opens the original paper at that passage, either as a
PDF with the match highlighted or as structured section-by-section text. When the retrieved
evidence does not support an answer, the system says so instead of generating one. A sched-
uled job keeps the index current by ingesting newly published PubMed/PMC records daily
or weekly and surfaces new arrivals separately. The analytics workspace charts publication
trends from 2000 to 2026 for 12 PD sub-fields. We describe the design and report the corpus
statistics and a retrieval evaluation on the production models and index. On a 30-question
benchmark, the full hybrid pipeline placed an expected paper first for 61% of the answer-
able questions and within the top three for 87% (MRR 0.74), outperforming BM25-only and
dense-only retrieval; comparison-style questions remained the hardest. An optional guardrail
declined all seven unanswerable questions before generation, at the cost of one false refusal
among 23 answerable ones.NeuroLensis available athttps://neurolens.duckdns.org/.
Keywords:retrieval-augmented generation; Parkinson’s disease; biomedical literature search;
hybrid retrieval; citation grounding; large language models; scientific question answering
1 Introduction
Parkinson’s disease is the fastest-growing neurological disorder worldwide [1, 2], and research
on it now spans genetics, protein aggregation, neuroinflammation, glial biology, imaging, digital
biomarkers and cell therapy. The literature has grown accordingly. Counting PubMed records
year by year (Section 8), PD publications rose from 1,836 in 2000 to 10,913 in 2025, for a total
of 154,192 records between 2000 and 2026. This is consistent with the broader exponential
growth of science [3]. Keyword search engines such as PubMed return ranked lists of papers
1
arXiv:2612.12791v1  [cs.AI]  8 Dec 2026

[4], but answering a mechanistic question (for example,how doesα-synuclein accumulation in
oligodendrocytes contribute to demyelination?) still means opening and reading dozens of full
texts.
Large language models can draft such syntheses quickly, but they are prone to hallucination:
fluent statements that are unsupported or wrong [5]. Even generative search engines that do
cite sources often attach citations that do not support the sentence they follow [6]. Retrieval-
augmented generation (RAG) [7] mitigates this by conditioning generation on retrieved doc-
uments, and recent work has shown that RAG improves LLM accuracy on medical question
answering [8] and that models can be prompted to cite their evidence [9]. In practice, however,
a researcher needs more than an answer with bracketed numbers. They need to (i) see the exact
passage behind each number, (ii) open the paper at that passage to judge it in context, (iii) know
that the index reflects the newest publications, and (iv) understand where a question sits within
the field as a whole.
NeuroLensis built around these four needs. Its contributions are:
1.A domain-specific hybrid RAG pipeline for PDthat combines dense and sparse re-
trieval with Reciprocal Rank Fusion [10] and cross-encoder reranking, with explicit fallbacks
so that a slow or unavailable component degrades quality gracefully rather than failing the
request (Section 5).
2.Claim-level traceability: every citation in an answer maps one-to-one to a retrieved
passage, and the reader locates that passage in the original PDF or in a structured full-text
view (Section 6).
3.A self-updating corpus: an incremental, idempotent synchronisation job ingests new
PubMed/PMC records on a daily or weekly schedule and reports newly added papers sep-
arately (Section 7).
4.Integrated literature analyticsfor 12 PD sub-fields from 2000 to 2026, linked to the
question-answering workspace (Section 8).
5.A CPU-only deploymenton a single cloud virtual machine, showing that such a system
does not need GPU infrastructure (Section 9), andan evaluationof each retrieval stage
and of an optional abstention guardrail on the production models and index (Section 10).
2 Related work
Biomedical literature search and question answering.PubMed and the ecosystem of
tools built around it support keyword and concept search over abstracts [4]. Shared tasks such as
BioASQ have driven research on biomedical semantic indexing and question answering for over
a decade [11]. Retrievers trained on PubMed search logs, such as MedCPT, improved zero-shot
biomedical retrieval [12].
Retrieval-augmented generation.RAG couples a retriever with a generator [7]. Dense
passageretrieval[13]andsentence-embeddingmodels[14,15]providesemanticrecall, whilelexical
models such as BM25 [16] remain strong for rare exact terms, which are common in biomedicine
(gene symbols, variants, assay names). Reciprocal Rank Fusion [10] merges rankings without
calibrating scores, and cross-encoder re-ranking [17], often with distilled models such as MiniLM
[18] trained on MS MARCO [19], raises precision at the top of the list. MedRAG benchmarked
RAG configurations for medicine and found consistent gains over LLMs without retrieval [8].
PaperQA demonstrated an agentic RAG system over full-text scientific papers [20].
Citations and evaluation.ALCE introduced benchmarks and metrics for LLM generation
with citations [9]. Liu et al. audited generative search engines and found that a substantial
share of their citations do not fully support the associated statements [6]. Reference-free RAG
2

(a)Literature Analytics.
 (b)Evidence Synthesis with Evidence Inspector.
(c)Reader, PDF view with the cited match highlighted.
 (d)Reader, structured full-text view.
Figure1:ThethreeworkspacesofNeuroLens. In(b), eachnumberedcitationintheanswercorresponds
to a passage card on the right; “Open in Paper & Jump to Evidence” opens (c) or (d) positioned at that
passage.
evaluation frameworks such as RAGAs [21] and the use of strong LLMs as judges [22] make it
practical to score faithfulness at scale, with known caveats.
Positioning.NeuroLensdoes not propose a new retrieval model. It contributes a carefully
engineered, disease-focusedsystemthatcombineswell-establishedcomponentswiththreefeatures
that general tools typically lack: passage-level navigation from a citation into the full text, a
continuously updated index with an explicit record of what is new, and field-level analytics in the
same interface.
3 System overview
NeuroLenshas three user-facing workspaces (Figure 1):
•Literature Analytics– publication trends, growth rankings and newly added papers
(Section 8);
•Evidence Synthesis– the RAG assistant with anEvidence Inspectorpanel that lists the
ranked source passages (Section 5);
•Paper Reader– a catalog plus a PDF and structured-text reader with annotation tools
(Section 6).
Architecturally, the system separates anoffline plane(ingestion, chunking, embedding, in-
dexing and scheduled synchronisation) from anonline plane(a FastAPI service that serves chat,
analytics and the reader). Figure 2 shows all components.
3

User browser
React 18 + TS SPA
RagChatView·AnalyticsView
PaperReaderView (pdf.js)
AdminDashboard·AuthModal
lib/api.ts
fetch + SSE stream readerCaddy 2
:80 / :443 (HTTP/3)
automatic TLS
Nginx 1.27
serves SPA bundle
proxies/api/*
SSE: buffering offFastAPI + Uvicorn:8000
api/routes.py
Lifespan singletons(app.state)
HybridRetriever·Reranker·Groq client
RAG pipeline
rewrite→dense + BM25→RRF
→filter→ONNX rerank→LLM
Services
Catalog·Analytics·Newly-added
PDF fetcher·Evidence locator
Venue resolver·Auth·Activity logQdrant
parkinsons_
fulltext
384-d cosine, HNSW
BM25 index
parkinsons_bm25.pkl
JSONL / CSV
chunks, full text,
abstracts, yearly stats
State volume
auth.db(SQLite)
PDFs, annotations, cachesGroq Cloud
Llama-3.3-70B, Llama-3.1-8B,
Qwen3-32B, GPT-OSS-120B
Fallback LLMs
OpenRouter:freemodels
Gemini 2.5 Flash / custom
NCBI E-utilities
PubMed·PMC·OA service
PDF sources
Europe PMC·Unpaywall
NCBI ID Converter
Google Identity
ID-token verification
Hugging Face Hub
model weights (cached)
cronon host VM
Sundays 03:00 UTC
run_sync.sh(flock)sync_literature.py
fetch→dedupe→chunk
→embed→upsert→reloadInitial build scripts
pmc_xml_ingest→chunk_fulltext
→index_fulltext,parkinsons_statseval_rag.py
latency, grounding,
concepts, LLM judgeCLIENTEDGE (frontend container)BACKEND (backend container)
PERSISTENCE (volumes)EXTERNAL SERVICES
OFFLINE PLANE (batch jobs)HTTPS
proxy/api/*
dense
BM25
read
users, PDFs, notesLLM calls from the RAG pipeline (Groq first)
failover
outbound HTTPS lookups
upsert vectors + atomic JSONL writesPOST /api/admin/reload-catalog
(hot-reload BM25 + catalogs)
Figure 2:System architecture: browser client, edge proxies (Caddy, Nginx), the FastAPI backend with in-memory singletons, persistent stores (Qdrant, BM25
index, JSONL catalogs, SQLite), external services (NCBI E-utilities, PDF sources, LLM providers), and the offline ingest, synchronisation and evaluation plane.
4

Table 1:Indexed corpus (snapshot analysed for this paper).
Item Count
Open-access full-text papers (PMC) 499
Retrievable chunks, total 32,095
body-section chunks 29,023
table chunks 1,915
abstract chunks 1,157
Chunks per seed topic:
Myelination 6,881
α-Synuclein 6,618
Landmark reviews & trials 6,499
Oligodendrocytes 6,460
Biomarkers 5,637
Vectors in the Qdrant index 32,059
Additional abstract-only catalog records 864
Live catalog size (December 2026) 1,348
4 Corpus construction
4.1 Topic-balanced full-text corpus
Full texts are obtained as JATS XML from PubMed Central through NCBI E-utilities.
Rather than taking the top-Npapers for a single query, which would over-represent the
most-published sub-fields, the corpus is built from topic quotas. Each query combines
("Parkinson’s disease"[Title/Abstract] OR "Parkinson disease"[MeSH])with a topic
clause and the PMC"open access"[filter]. The five seed topics are oligodendrocytes, myeli-
nation,α-synuclein, biomarkers, and landmark reviews and clinical trials. Each topic over-fetches
1.5×its quota of 100 and drops PMC identifiers already claimed by an earlier topic, so papers
are unique and every chunk carries atopiclabel used for filtering. Restricting the full-text index
to the open-access subset makes every passage legally redistributable and viewable in the reader.
4.2 Structure-aware chunking
Each paper is split first by its own structure (abstract, each body section, each table) and only
then by a recursive character splitter (1,000 characters, 150 overlap) within a structural unit
(Figure 3). Two choices matter in practice:
•Context headers.Every chunk begins with[Paper title | Section heading], so
short passages are embedded and keyword-matched with knowledge of where they come
from (e.g.Resultsrather thanIntroduction).
•Tables as text.Table rows are serialised as pipe-separated cells, so quantitative results
(sensitivities, odds ratios) become retrievable.
Chunkidentifiersaredeterministic({pmid}_sec{s}_{c},{pmid}_tbl{t}_{c},{pmid}_abs_{i})
and are hashed with UUID5 into vector-store point IDs, which makes re-indexing idempotent.
4.3 Corpus statistics
Table 1 summarises the indexed corpus in the snapshot analysed for this paper. The full-text
index is complemented by an abstract-level catalog used by the Paper Reader. Because the
synchronisation job (Section 7) adds papers continuously, the live catalog is larger: it listed 1,348
papers in December 2026.
Figure 4 shows the composition of the index. Body sections make up 90% of chunks; tables
contribute 1,915 chunks that would be lost by abstract-only indexing. The full-text papers span
5

NCBI PMCesearch
open-access filter5 topic queries
×100 papers
(1.5×over-fetch)Cross-topic dedup
(seen_ids)efetchJATS XML
batches of 25
parse_jats_article
lxml XPathIDs, title, year, topic
abstract text
body<sec>: head-
ing + paragraphs
<table-wrap>:
rows asa | b | cparkinsons_
fulltext.jsonl
(≈500 papers, 22.8MB)
Earlier path:PMC OA service→PDF download (%PDFcheck)
→GROBIDTEI XML→same abstract / sections / tables record
One paper
recordAbstract
chunk_type=abstract
Each body section
chunk_type=section
Each table
chunk_type=tableRecursiveCharacter-
TextSplitter
1000 chars, overlap 150
split on paragraph→line
→sentence→wordPrefix
[Title | Section]
+ deterministic
chunk_id
Figure 3:Top: full-text ingestion from PMC JATS XML (an earlier version parsed PDFs with GROBID
[23]). Bottom: section-, abstract- and table-aware chunking.
2007–2026, with a median publication year of 2022 and 75% published in 2020 or later, so the
index is weighted towards recent work. Chunks have a median length of 921 characters (mean
845, including the context header), close to the 1,000-character target.
5 Retrieval-augmented generation pipeline
Figure 5 shows the eight stages executed for every question. Table 2 lists the parameters.
1. Query understanding.Domain acronyms are expanded by rule (PD→Parkinson’s dis-
ease, a-syn→alpha-synuclein, OLG→oligodendrocytes, MSA, DLB). Only if the conversation
has historyandthe question contains an anaphoric pronoun (it, they, their, this, these, those)
does a small, fast LLM rewrite it into a standalone query using the last four turns. Restricting
rewriting to these cases keeps latency low for the common first question.
2. Hybrid retrieval.The query is embedded withBAAI/bge-small-en-v1.5[15] (384 di-
mensions, L2-normalised, so cosine similarity equals the dot product) and searched in a Qdrant
[24] collection using an HNSW index [25]. In parallel it is scored against all chunks with BM25
Okapi [16]:
BM25(D,Q) =n/summationdisplay
i=1IDF(q i)f(qi,D) (k 1+ 1)
f(qi,D) +k 1/parenleftig
1−b+b|D|
avgdl/parenrightig, k 1= 1.5, b= 0.75.(1)
Each retriever returns its top 50 chunks. Dense retrieval captures paraphrase (“myelin loss”
≈“demyelination”); BM25 captures exact tokens such asGBA1,LRRK2orRT-QuIC, which
embedding models can blur.
6

0 2000 4000 6000
ChunksBiomarkersOligodendrocytesLandmark Parkinson'sAlpha-SynucleinMyelination(a) Chunks by seed topic and type
section
table
abstract
2010 2015 2020 2025
Year01020304050607080Papers(b) Full-text papers by publication year
0 500 1000 1500 2000
Characters0500100015002000250030003500Chunks(c) Chunk length (characters, incl. header)Figure 4:Composition of the full-text index: (a) chunks per seed topic, split by chunk type; (b) full-text
papers by publication year; (c) distribution of chunk lengths.
3. Reciprocal Rank Fusion.Cosine and BM25 scores live on incompatible scales, so ranks
are fused instead [10]:
RRF(d) =/summationdisplay
r∈{dense,bm25}1
k+ rank r(d), k= 60.(2)
A chunk found by both retrievers accumulates two terms and rises; a chunk found by only one
still survives.
4. Metadata filtering.Optional year and topic filters chosen in the interface are applied to
the fused list. If filtering would remove every candidate, the unfiltered list is kept, so an over-tight
filter never yields an empty answer.
5. Cross-encoder reranking.The top 15 fused candidates are re-scored jointly with the
query by a cross-encoder [17] (ms-marco-MiniLM-L-6-v2[18, 19]) run with ONNX Runtime on
CPU, using the title plus the first 400 characters of each passage. Passages with a logit above
−4.5are kept. The call has a hard 2-second timeout. If the model is unavailable or times out, a
fast heuristic is used instead:
s(d) = 10/parenleftigg
0.55RRF(d)
max d′RRF(d′)+ 0.45|Tq∩Td|
|Tq|/parenrightigg
,(3)
whereT qandT dare content-word sets of the query and passage after removing stop-words and
over-frequent domain words such asparkinsonanddisease.
6. Context construction.Surviving passages are formatted as a numbered evidence block,
each with title, year, PMID and section. Thesame ordered listis sent to the browser as the
source list, so citation[n]in the answer always corresponds to source cardn.
7. Grounded generation.A hosted LLM (Llama 3.3 70B [26] by default; temperature 0.1;
at most 2,048 output tokens) is instructed to answer only from the numbered excerpts, cite
with bracketed numbers, organise the answer under headings with bullet points and compact
comparisontables, andstateexplicitlywhattheexcerptsdonotcover. Ifretrievalreturnsnothing,
the API answers “insufficient evidence in the indexed literature” without calling the LLM. A
model-resolution layer checks the provider’s live model list, falls back through a ranked list of
models when one is retired, and fails over to other OpenAI-compatible providers when one is
unavailable.
7

User question+ last turns of history + optional year/topic filters
1a. Acronym expansion: PD, a-syn, OLG, MSA, DLB, CKD
history AND
pronoun?1b. LLM rewrite
llama-3.1-8b-instant
temperature 0, last 4 turns
1c. Clean query: strip AND/OR/NOT, quotes, brackets
2a. Embed query
bge-small, 384-d, normalised2b. Tokenise
lower-case regex\w+
Qdrantcosine kNN
top 50 chunksBM25 Okapi
top 50, score>0
3. Reciprocal Rank Fusion:/summationtext
r1/(60 + rank r)over both lists
4. Metadata filter: year range / topics (unfiltered if empty)
5. Cross-encoder rerank(ONNX MiniLM-L6)
top 15×(title + 400 chars), 2s timeout, keep score>−4.5Fallback scorer
0.55[RRF + 0.45 overlap
if ONNX slow/unavailable
6. Numbered context:[i] Title (year) | PMID | Section
7. Grounded generation: excerpts only, cite[n]
Llama-3.3-70B via Groq, temp 0.1, max 2048 tokens
8. SSE stream: status→sources→tokens→doneyes
no
Figure 5:The online RAG pipeline executed for each request (POST /api/chat/stream).
8

(a)Start screen with suggested research questions.
 (b)Cited answer (left) and ranked evidence cards
(right).
Figure 6:The Evidence Synthesis workspace. Each evidence card shows the paper title, journal, year,
PMID, section and the passage itself, with its reranker score and a button that opens the paper at that
passage.
Table 2:Main pipeline parameters.
Parameter Value
Chunk size / overlap 1,000 / 150 characters
Embedding model / dimensionBAAI/bge-small-en-v1.5/ 384
Vector store / distance Qdrant (HNSW) / cosine
Dense top-k/ BM25 top-k50 / 50
BM25k 1/b1.5 / 0.75
RRF constantk60
Reranker / candidates / passage lengthms-marco-MiniLM-L-6-v2(ONNX) / 15 / 400 chars
Reranker threshold / timeout−4.5/ 2.0s
Query-rewrite model / temperaturellama-3.1-8b-instant/ 0.0
Generation model / temperature / max tokensllama-3.3-70b-versatile/ 0.1 / 2,048
Optional guardrails.A guardrail module, switched on by theENABLE_GUARDRAILSsetting
and off by default in the public deployment, adds three checks around the pipeline. (i)Input
sanitisationremoves control and zero-width characters, neutralises common prompt-injection
patterns (instructions to ignore the system prompt, role hijacking, delimiter injection) and trun-
cates queries at 2,000 characters. (ii) Anabstention gateruns after retrieval and before any LLM
call. It declines the question if the best reranker scores fall below the relevance threshold (−4.5
logits), if fewer than 48% of the query’s salient terms appear in the top passages, or if the query
names a specific identifier (such as a drug or assay code) that no retrieved passage contains. (iii)
Acitation checkafter generation removes bracketed citations that point outside the retrieved list
and flags sentences whose words overlap less than 15% with the passage they cite. Section 10.4
evaluates the gate.
8. Streaming.Results are delivered over Server-Sent Events. Status events report the current
stage; the source list is sentbeforethe answer so the Evidence Inspector fills while the model is
still writing; answer tokens follow; and heartbeat comments every 3s keep proxies from closing
idle connections. All blocking work runs in worker threads so one slow request does not stall
others.
9

(a)PDF view with annotation toolbar and the notes panel (research notes, tags and saved excerpts).
(b)Day.
 (c)Sepia.
 (d)Night.
Figure 7:Reading and annotation in the Paper Reader: (a) annotation tools and notes; (b–d) the three
focus-reading modes.
6 Evidence-linked reading
The reader closes the loop from a claim back to its source. When the user clicks “Open in Paper
& Jump to Evidence” on a source card, the backend first resolves a PDF through a cascade: local
cache; identifier resolution (PMID↔PMCID↔DOI); the PMC open-access service, Europe
PMC and Unpaywall; and, as a last resort, rendering the JATS XML itself into a PDF. It then
searches the PDF text layer for overlapping five-word phrases of the cited passage, page by page,
and returns the matching page. In the browser, a pdf.js viewer opens that page and a fuzzy text
matcher highlights the passage. A “Jump to Match” bar steps through multiple matches.
Because many PDFs are hard to read on screen, the reader also offers astructured full-text
viewbuilt from the JATS XML: the paper appears as one card per section, the section containing
the evidence is labelled, and the cited paragraph is highlighted. Users can search within a paper,
highlight and draw on the PDF, attach notes, tags and saved excerpts, export an annotated PDF,
and switch to a distraction-free reading mode (Figure 7).
7 Continuous literature synchronisation
Astatic indexgoesstalequicklyina field thatpublishes about30papersa day. Asynchronisation
job, run bycronunder a file lock, queries PubMed and PMC by Entrez date over a lookback
window (2 days for a daily cadence, 8 days for weekly, 32 days for monthly; each includes one
day of overlap so that nothing published at a boundary is missed). For each run it:
1. removes records already in the catalog and upgrades papers that were previously abstract-
only once their open-access full text appears;
10

2000 2005 2010 2015 2020 2025
Year0200040006000800010000Records2026: partial year(a) PubMed records on Parkinson's disease per year
2000 2005 2010 2015 2020 2025
Year101102103Records (log)(b) Records per year by sub- field (log scale, 2000 –2025)
Genetics (LRRK2/GBA/PINK1/PRKN)
Non-Motor Symptoms & Cognition
Alpha-Synuclein & Lewy Pathology
Mitochondria & Oxidative Stress
Pharmacotherapy & Levodopa
Deep Brain Stimulation & Surgery
Biomarkers & Diagnostics
AI, Machine Learning & Neuroimaging
Neuroin flammation & Glia
Stem Cells & Gene Therapy
Gut-Brain Axis & Microbiome
Myelination & White MatterFigure 8:Publication trends computed by the analytics workspace from PubMed count queries. The
2026 bar covers only part of the year.
2. chunks and embeds the new texts with the same configuration as the initial build and
upserts them under deterministic UUID5 point IDs, so re-running a sync is harmless;
3. rewrites catalog files atomically (temporary file plus rename), refreshes the current year’s
statistics and journal names, and asks the API to hot-swap its BM25 index and catalogs so
in-flight requests are never served a half-built index;
4. records the run in an audit log and updates the “Newly Added Papers” list shown in the
Analytics workspace.
As an indication of volume, dry runs in late November 2026 found 142 candidate new PD records
for a weekly window and 11 for a daily window.
8 Literature analytics
For an overall PD query and 12 sub-fields (Table 4), a count-only E-utilities search returns the
number of PubMed records for every year from 2000 to 2026. The Analytics workspace plots
these counts as stacked areas, ranks sub-fields by cumulative volume and by growth over a user-
selected window, and links each sub-field, a set of experimental paradigms, short neurobiology
primers, curated external reading and a directory of leading laboratories directly to the Evidence
Synthesis workspace, so that an observation such as a rapidly growing sub-field becomes a cited
question with one click. Overall, the data show PD output rising from 1,836 records in 2000 to
4,409 in 2010, 8,663 in 2020 and a peak of 10,913 in 2025 (Figure 8a).
Growth is uneven across sub-fields (Figure 8b, Table 3). Comparing 2025 with 2000, records
on neuroinflammation and glia grew about 89-fold, and records on biomarkers and on the gut–
brain axis about 60-fold each. Pharmacotherapy and levodopa, the largest sub-field in 2000, grew
only 2.5-fold. Sub-field queries overlap, so the counts should not be summed. They are intended
to show relative trends, not a partition of the literature.
9 Implementation and deployment
The backend is written in Python 3.11 with FastAPI and Pydantic. Embeddings use Sentence-
Transformers [14], sparse retrieval usesrank-bm25, reranking uses FastEmbed with ONNX Run-
time, and PDFs are processed with PyMuPDF. The frontend is a React and TypeScript single-
page application (Vite, Tailwind CSS, Recharts, pdf.js). User accounts are optional: guests can
use every feature. Accounts are stored in SQLite with scrypt-hashed passwords and signed session
11

Table 3:PubMed records per year for each sub-field in 2000 and 2025, sorted by fold change.
Sub-field 2000 2025 Fold change
Neuroinflammation & glia 15 1,333 88.9
Biomarkers & diagnostics 26 1,579 60.7
Gut–brain axis & microbiome 10 603 60.3
AI, machine learning & neuroimaging 74 1,215 16.4
Myelination & white matter 12 164 13.7
Alpha-synuclein & Lewy pathology 136 1,857 13.7
Non-motor symptoms & cognition 176 2,300 13.1
Mitochondria & oxidative stress 113 1,471 13.0
Stem cells & gene therapy 32 313 9.8
Deep brain stimulation & surgery 114 747 6.6
Genetics (LRRK2/GBA/PINK1/PRKN) 282 1,785 6.3
Pharmacotherapy & levodopa 303 759 2.5
Table 4:Sub-fields tracked by the analytics workspace.
AI, machine learning & neuroimaging Mitochondria & oxidative stress
Alpha-synuclein & Lewy pathology Myelination & white matter
Biomarkers & diagnostics Neuroinflammation & glia
Deep brain stimulation & surgery Non-motor symptoms & cognition
Genetics (LRRK2/GBA/PINK1/PRKN) Pharmacotherapy & levodopa
Gut–brain axis & microbiome Stem cells & gene therapy
tokens, and activity logs are kept for seven days with masked IP addresses. The interface offers
several colour themes and typefaces, which apply across all three workspaces (Figure 9).
The system runs as four Docker containers (Qdrant, backend, Nginx-served frontend, and
Caddy for automatic HTTPS) on a single cloud virtual machine with no GPU. The production
stack runs on CPU only: the 33M-parameter embedding model and the ONNX MiniLM cross-
encoder run on CPU, and generation is delegated to a hosted LLM API. Each component is
wrappedsothatafailuredisablesonlythedependentfeature(forexample,chatreturnsHTTP503
while analytics and the reader keep working). The Qdrant collection holds 32,059 vectors (384
dimensions, cosine distance, HNSW withm= 16andef_construct= 100). Table 5 lists the
main library versions used for the evaluation, and the repository’s unit tests (6) pass.
10 Evaluation
10.1 Evaluation harness
An offline harness runs a question set either against the live API or in-process and records, per
question: stage latencies (retrieval, reranking, generation, total);citation grounding precision,
the fraction of bracketed citations in the answer that refer to an actually retrieved passage,
grounding precision=#{citations[n]with1≤n≤N retrieved}
#{citations};(4)
concept coverage, the fraction of expected key concepts present in the answer; optional retrieval
recall against gold PMIDs; and an optional LLM-as-judge faithfulness score [22].
10.2 Preliminary results
Table 6 reports a preliminary run on three expert-style questions covering glial biology, fluid
biomarkers and genetics. Every citation in all three answers referred to a retrieved passage
12

(a)Nordic Sage (default).
 (b)Clean Light.
(c)Cyber Toybox.
 (d)Obsidian Pitch Black.
Figure 9:The Analytics workspace in four of the available colour themes.
Table 5:Main software components and versions in the evaluated backend image.
FastAPI 0.165.2 ONNX Runtime 1.32.0
Pydantic 2.14.4 FastEmbed 0.9.1
qdrant-client 1.20.0 rank-bm25 0.2.2
Sentence-Transformers 6.3.0 Groq SDK 1.7.0
(grounding precision 1.0), the answers covered 75–80% of the expected concepts, and hybrid
retrieval took about 0.3s. In this run, reranking dominated latency (18–23s), which motivated
the present configuration: an ONNX cross-encoder scoring only 15 candidates of 400 characters
each, under a 2-second timeout with a heuristic fallback.
Grounding precision as defined here verifies that citations point to real retrieved evidence; it
doesnotverify that each cited passage actually supports its sentence. Three questions are also
far too few to support general claims. These results should therefore be read as a functional
check, not as a measure of answer quality.
10.3 Retrieval benchmark
Benchmark.The main benchmark has 30 questions in four categories (Appendix A, Table 10):
8factual-mechanismquestions (e.g. RT-QuIC seed amplification, PINK1–Parkin mitophagy),
8multi-hopquestions that link several cell types or mechanisms (e.g. iron dysregulation and
ferroptosis in oligodendrocytes), 7comparisonquestions that contrast two entities (e.g. GBA1
versus LRRK2, body-first versus brain-first propagation), and 7unanswerablequestions. The
unanswerable ones either name fabricated assays and drugs (ZQ-412, CRBN-880, NeuroVex-709,
QX-19) or lie outside the domain (breast-cancer drugs, semiconductor manufacturing). Each
answerable question lists one to three expected papers (47 PMIDs in total, all present in the
13

Table 6:Preliminary evaluation (run of 29 November 2026; 10 retrieved chunks per answer). Latencies
in milliseconds.
ID Question (abridged) Retr. Rerank Gen. Ground. Concepts
Q1α-synuclein in oligodendrocytes→demyeli-
nation341 17,954 24,232 1.00 0.75
Q2 CSF protein markers separating PD from
MSA366 23,241 3,388 1.00 0.75
Q3 GBA1→impaired autophagy→α-synuclein
aggregation311 23,031 3,548 1.00 0.80
0 10 20 30 40
SecondsQ1
Q2
Q3(a) Latency by stage, preliminary run
Retrieval
Reranking
Generation
R01
R02
R03
R04
R05
R06
R07
R08
R09
R10
R11
R12
R13
R14
R15
R16
R17
R18
R19
R20
R21
R22
R23
R24
R25
R26
R27
R28
R29
R30100101Rank of gold paper (log)(b) BM25-only sanity check on the 30 retrieval questions
Figure 10:(a) Per-stage latency in the preliminary run (Table 6); reranking dominated before the switch
to the ONNX cross-encoder with a 2-second budget. (b) Rank of the gold paper when only the BM25
component is used, for the 30 retrieval questions (green: rank 1; amber: ranks 2–10; red: below 10).
index) and a set of expected key terms. The expected papers were assigned when the benchmark
was written and have not yet been verified independently by domain experts.
Setup.All runs used the production backend Docker image, models and index (32,059 vectors),
executed on a laptop CPU (Intel Core i5-12450H, 16GB RAM) without a GPU and without
any LLM calls. We compare three configurations:BM25 only;dense only(top 15bge-small
neighbours from Qdrant, no reranking); and the production pipeline,hybrid + rerank(dense and
BM25 fused by RRF, then the ONNX cross-encoder). Scoring is strict and at the paper level:
retrieved chunks are de-duplicated by PMID in rank order, and a question counts as solved at
rankrwhen the first expected PMID appears at rankr. We report Hit@1, Hit@3 and MRR over
the 23 answerable questions. The evaluation harness logged the top five chunks for the dense
and hybrid configurations and the top 50 papers for BM25, so MRR for BM25 also credits ranks
beyond five, which slightly favours BM25.
Results.Table 7 and Figure 11 show that the production pipeline outperforms each retriever
alone. It ranks an expected paper first for 14 of 23 questions (61%, versus 57% for dense and
48% for BM25) and within the top three for 20 of 23 (87%, versus 78% for both single retrievers),
raising MRR from 0.65 to 0.74. The two single retrievers succeed on partly different questions:
dense search ranked an expected paper first for four questions where BM25 did not, and BM25 did
so for two questions where dense search did not. Fusion and reranking combine these strengths.
By category, multi-hop (MRR 0.94) and factual questions (0.88) are handled well, but comparison
questions are markedly harder for every configuration (0.26–0.37). A question about two entities
tends to retrieve passages that discuss one of them in depth rather than papers that compare
both.
14

Table 7:Paper-level retrieval on the 23 answerable questions of the categorised benchmark (strict scoring
against expected PMIDs). Best values in bold.
MRR by question type
Configuration Hit@1 Hit@3 MRRFactual (8) Multi-hop (8) Comparison (7)
BM25 only 0.48 0.78 0.65 0.78 0.79 0.34
Dense only 0.57 0.78 0.65 0.71 0.92 0.26
Hybrid + rerank (production)0.61 0.87 0.74 0.88 0.94 0.37
Hit@1 Hit@3 MRR0.00.20.40.60.81.0
0.480.78
0.65
0.570.78
0.64
0.610.87
0.74(a) Paper-level retrieval, 23 answerable questions
BM25 only
Dense only
Hybrid + rerank
Factual
(n=8)Multi-hop
(n=8)Comparison
(n=7)0.00.20.40.60.81.0MRR0.780.79
0.330.710.92
0.260.880.94
0.37(b) MRR by question type
Figure 11:Retrieval on the categorised benchmark: (a) Hit@1, Hit@3 and MRR for the three configura-
tions; (b) MRR by question type.
Latency.Table 8 gives per-stage latency for the 30 benchmark questions. On the laptop,
hybrid retrieval (query embedding, dense search, BM25 and fusion) had a median of 248ms and
cross-encoder reranking of 15 candidates a median of 286ms, so a full retrieval took about half
a second before generation. On the production server, the backend log recorded reranking times
of 0.55–1.24s for seven consecutive live requests, well within the 2-second budget. In the earlier
preliminary run reranking took 18–23s (Table 6).
Known-item set.We also wrote a second set of 30 questions, each from one specific paper in
the index (Table 11). Questions written from a known paper share much of its vocabulary, and
BM25 alone already placed the source paper first for 26 of the 30 (Figure 10b). This set therefore
mainly confirms that the pipeline can find a specific known paper, and is not used to compare
configurations.
10.4 Abstention guardrail
We ran the same 30 questions through the production pipeline with the guardrail gate off and
on. Without it, none of the seven unanswerable questions is stopped before generation. The final
behaviour then depends on the LLM following its instruction to say when the excerpts do not
cover a question; this is part of the end-to-end evaluation below. With the gate on, all seven
unanswerable questions were declined before any LLM call. One of the 23 answerable questions
was wrongly declined: the comparison of body-first and brain-first propagation, whose salient-
term overlap with the retrieved passages (0.29) fell below the 0.48 threshold. Abstention accuracy
was therefore 29 of 30 (97%), compared with 23 of 30 (77%) when unanswerable questions are
not intercepted. The gate added about 2ms per question (Table 9). Because the gate saves an
LLM call for every declined question, it also reduces cost.
15

Table 8:Per-stage latency (ms) for the 30 benchmark questions on the evaluation laptop (median / 95th
percentile).
Configuration Retrieve Rerank Guardrail Total
Dense only 69 / 155 – – 70 / 155
Hybrid + rerank 248 / 287 286 / 335 – 532 / 609
Hybrid + rerank + guardrail 239 / 277 339 / 365 2.0 / 2.7 574 / 632
Table 9:Effect of the abstention gate on the 30-question benchmark (decision before any LLM call).
Gate off Gate on
Unanswerable questions declined (of 7) 07
Answerable questions wrongly declined (of 23) 0 1
Abstention accuracy (of 30) 0.770.97
Added latency (median) – 2.0ms
10.5 End-to-end answer evaluation (in progress)
The final stage of the evaluation sends 25 questions to the public deployment: six from each
answerable category and all seven unanswerable ones. For each answer we will assess (i)citation
validity, whether every bracketed citation refers to a retrieved passage; (ii)citation support,
whether each cited sentence is fully, partially or not supported by its passage, following [6, 9];
(iii)whethertheanswercitesanexpectedpaper; (iv)whetherunanswerablequestionsaredeclined
bytheLLMitself, withtheguardrailoffasinthedefaultdeployment; (v)coverageoftheexpected
key terms; and (vi) end-to-end latency. These results will be reported in the next version of this
preprint.
10.6 Further evaluation
Beyond the benchmark, a fuller evaluation will add: expert ratings by PD researchers of cor-
rectness, completeness and usefulness; comparison with the same LLM without retrieval, with
PubMed keyword search and with a general-purpose research assistant; a measurement of fresh-
ness (delay between a paper’s appearance in PubMed and its availability inNeuroLens); and
a task-based usability study comparing the time researchers need to locate supporting evidence
with and withoutNeuroLens.
11 Limitations and responsible use
•Coverage bias.Full-text answers draw only on the open-access subset of PMC, and the
seed corpus emphasises five topics. Important findings published behind paywalls or in
other areas may be missing.
•Residual errors.Grounding reduces but does not eliminate errors: the LLM may still
misstate or over-generalise a passage, or combine passages incorrectly. The interface is
designed so that every claim can be checked against its source, and users should do so.
•Retrieval limits.Fixed-size chunks can split an argument across passages, and a small
general-domain embedding model may miss specialised phrasing. Comparison questions are
retrieved markedly worse than factual or multi-hop ones (Section 10.3).
•Evaluation scope.The benchmarks are small (30 questions each), their expected papers
have not yet been verified by independent experts, and the end-to-end answer evaluation
is still in progress. The guardrail’s thresholds have not yet been validated on questions
outside this benchmark, so its error rates may be optimistic.
16

•Dependence on hosted LLMs.Answers may vary with the provider and model version
available at the time of the query.
•Not for clinical use.NeuroLensis a research tool. It is not designed or validated to
support diagnosis or treatment decisions.
•Privacy.Optional accounts store minimal data; activity logs are kept for seven days with
masked IP addresses, and the service can be used without an account.
12 Availability
NeuroLensis freely accessible athttps://neurolens.duckdns.org/and can be used without
registration (“Continue as Guest”). A three-minute video walkthrough is available athttps:
//www.youtube.com/watch?v=CgMcEb2twPk. The source code is available from the authors
upon reasonable request.
13 Conclusion
NeuroLensshows that an evidence-grounded literature assistant for a single disease area can
be built from established retrieval components, run on modest CPU-only infrastructure, and
keep itself current. Its distinguishing design choice is to treat every generated claim as a pointer
into the literature: a citation leads to the exact passage, and the passage leads to the paper.
Future work will complete the evaluation protocol above, extend full-text coverage beyond the
seed topics, add PD-specific embedding andreranking models, and generalisethe pipeline to other
neurodegenerative diseases.
References
[1] GBD 2016 Parkinson’s Disease Collaborators. Global, regional, and national burden of
Parkinson’s disease, 1990–2016: A systematic analysis for the Global Burden of Disease
Study 2016.The Lancet Neurology, 17(11):939–953, 2018.
[2] Bastiaan R. Bloem, Michael S. Okun, and Christine Klein. Parkinson’s disease.The Lancet,
397(10291):2284–2303, 2021.
[3] Lutz Bornmann and Rüdiger Mutz. Growth rates of modern science: A bibliometric analysis
based on the number of publications and cited references.Journal of the Association for
Information Science and Technology, 66(11):2215–2222, 2015.
[4] Zhiyong Lu. PubMed and beyond: A survey of web tools for searching biomedical literature.
Database, 2011:baq036, 2011.
[5] Ziwei Ji, Nayeon Lee, Rita Frieske, Tiezheng Yu, Dan Su, Yan Xu, Etsuko Ishii, Ye Jin Bang,
Andrea Madotto, and Pascale Fung. Survey of hallucination in natural language generation.
ACM Computing Surveys, 55(12):1–38, 2023.
[6] Nelson F. Liu, Tianyi Zhang, and Percy Liang. Evaluating verifiability in generative search
engines. InFindings of the Association for Computational Linguistics: EMNLP 2023, pages
7001–7025, 2023.
[7] Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman
Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, Sebastian Riedel,
and Douwe Kiela. Retrieval-augmented generation for knowledge-intensive NLP tasks. In
Advances in Neural Information Processing Systems, volume 33, pages 9459–9474, 2020.
17

[8] Guangzhi Xiong, Qiao Jin, Zhiyong Lu, and Aidong Zhang. Benchmarking retrieval-
augmented generation for medicine. InFindings of the Association for Computational Lin-
guistics: ACL 2024, pages 6233–6251, 2024.
[9] Tianyu Gao, Howard Yen, Jiatong Yu, and Danqi Chen. Enabling large language models to
generate text with citations. InProceedings of the 2023 Conference on Empirical Methods
in Natural Language Processing, pages 6465–6488, 2023.
[10] Gordon V. Cormack, Charles L. A. Clarke, and Stefan Büttcher. Reciprocal rank fusion
outperforms Condorcet and individual rank learning methods. InProceedings of the 32nd
International ACM SIGIR Conference on Research and Development in Information Re-
trieval, pages 758–759, 2009.
[11] George Tsatsaronis, Georgios Balikas, Prodromos Malakasiotis, Ioannis Partalas, Matthias
Zschunke, Michael R. Alvers, Dirk Weissenborn, Anastasia Krithara, Sergios Petridis, Dim-
itris Polychronopoulos, et al. An overview of the BIOASQ large-scale biomedical semantic
indexing and question answering competition.BMC Bioinformatics, 16:138, 2015.
[12] Qiao Jin, Won Kim, Qingyu Chen, Donald C. Comeau, Lana Yeganova, W. John Wilbur,
and Zhiyong Lu. MedCPT: Contrastive pre-trained transformers with large-scale PubMed
search logs for zero-shot biomedical information retrieval.Bioinformatics, 39(11):btad651,
2023.
[13] Vladimir Karpukhin, Barlas Oğuz, Sewon Min, Patrick Lewis, Ledell Wu, Sergey Edunov,
Danqi Chen, and Wen-tau Yih. Dense passage retrieval for open-domain question answering.
InProceedings of the 2020 Conference on Empirical Methods in Natural Language Processing
(EMNLP), pages 6769–6781, 2020.
[14] Nils Reimers and Iryna Gurevych. Sentence-BERT: Sentence embeddings using Siamese
BERT-networks. InProceedings of the 2019 Conference on Empirical Methods in Natu-
ral Language Processing and the 9th International Joint Conference on Natural Language
Processing (EMNLP-IJCNLP), pages 3982–3992, 2019.
[15] ShitaoXiao, ZhengLiu, PeitianZhang, andNiklasMuennighoff. C-Pack: Packagedresources
to advance general Chinese embedding.arXiv preprint arXiv:2309.07597, 2023.
[16] Stephen Robertson and Hugo Zaragoza. The probabilistic relevance framework: BM25 and
beyond.Foundations and Trends in Information Retrieval, 3(4):333–389, 2009.
[17] Rodrigo Nogueira and Kyunghyun Cho. Passage re-ranking with BERT.arXiv preprint
arXiv:1901.04085, 2019.
[18] Wenhui Wang, Furu Wei, Li Dong, Hangbo Bao, Nan Yang, and Ming Zhou. MiniLM:
Deep self-attention distillation for task-agnostic compression of pre-trained transformers. In
Advances in Neural Information Processing Systems, volume 33, pages 5776–5788, 2020.
[19] Payal Bajaj, Daniel Campos, Nick Craswell, Li Deng, Jianfeng Gao, Xiaodong Liu, Rangan
Majumder, AndrewMcNamara, BhaskarMitra, TriNguyen, MirRosenberg, XiaSong, Alina
Stoica, SaurabhTiwary, andTongWang. MSMARCO:AhumangeneratedMAchinereading
COmprehension dataset.arXiv preprint arXiv:1611.09268, 2016.
[20] Jakub Lála, Odhran O’Donoghue, Aleksandar Shtedritski, Sam Cox, Samuel G. Rodriques,
and Andrew D. White. PaperQA: Retrieval-augmented generative agent for scientific re-
search.arXiv preprint arXiv:2312.07559, 2023.
18

[21] Shahul Es, Jithin James, Luis Espinosa-Anke, and Steven Schockaert. RAGAs: Automated
evaluation of retrieval augmented generation. InProceedings of the 18th Conference of the
European Chapter of the Association for Computational Linguistics: System Demonstrations,
pages 150–158, 2024.
[22] Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Siyuan Zhuang, Zhanghao Wu, Yonghao
Zhuang, Zi Lin, Zhuohan Li, Dacheng Li, Eric P. Xing, Hao Zhang, Joseph E. Gonzalez,
and Ion Stoica. Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. InAdvances
in Neural Information Processing Systems, volume 36, 2023.
[23] GROBID contributors. GROBID: A machine learning software for extracting information
from scholarly documents.https://github.com/kermitt2/grobid, 2008–2026.
[24] Qdrant contributors. Qdrant: Vector similarity search engine and vector database.https:
//github.com/qdrant/qdrant, 2021–2026.
[25] Yu A. Malkov and Dmitry A. Yashunin. Efficient and robust approximate nearest neigh-
bor search using hierarchical navigable small world graphs.IEEE Transactions on Pattern
Analysis and Machine Intelligence, 42(4):824–836, 2018.
[26] Aaron Grattafiori et al. The Llama 3 herd of models.arXiv preprint arXiv:2407.21783,
2024.
A Benchmark questions
Table 10:Categorised benchmark used in Sections 10.3–10.4. Expected = expected PMIDs. E2E =
included in the 25-question end-to-end evaluation.
ID Question Type Expected E2E
B01 How does alpha-synuclein misfolding and RT-
QuICseedamplificationdetectsynucleinopathyin
cerebrospinal fluid?Factual 34894214,
41827884,
34984585✓
B02 How do oligodendrocyte myelin deficits and
oligodendrocyte-astrocyte crosstalk contribute to
Parkinson’s disease progression?Multi-hop 40410211,
39777410,
32727582✓
B03 Compare GBA1 glucocerebrosidase dysfunction
with LRRK2 kinase mutations in glial and neu-
ronal Parkinson’s pathology.Comparison 38454456,
39062584,
39138468✓
B04 How does PINK1 and Parkin mitophagy impair-
ment affect ensheathing glia and mitochondrial
homeostasis in Parkinson’s disease?Factual 42592915,
40581642,
35394697✓
B05 Does the ZQ-412 urinary peptide assay predict
levodopa-induced dyskinesia within 48 hours of
dosing?Unanswerable –✓
B06 What role does DNA methylation play in regu-
lating oligodendroglia function and dysfunction in
neurodegeneration?Factual 37386505✓
B07 How does LRRK2 regulate oligodendrocyte pre-
cursor cell differentiation and maturation?Factual 39062584,
39138468✓
B08 What mechanisms link GBA1 inactivation in
oligodendrocytes to myelination defects and
alpha-synuclein pathology?Factual 38454456✓
B09 How do BCAS1-positive immature oligodendro-
cytes respond to alpha-synuclein pathology in hu-
man synucleinopathies?Factual 32727582
19

ID Question Type Expected E2E
B10 How do extracellular vesicles mediate cell-to-cell
transmission and serve as diagnostic biomarkers
in Parkinson’s disease?Factual 37621405,
41594697,
34196429✓
B11 What role does NLRP3 inflammasome activa-
tion in microglia play in neuroinflammation and
dopaminergic neuron loss?Factual 41594697
B12 Howdoesirondysregulationandferroptosisinjure
oligodendrocytes in Parkinson’s disease?Multi-hop 42793329,
40410211✓
B13 How do single-nucleus transcriptomics studies im-
plicateoligodendrocytesalongsidemicrogliaasac-
tive drivers rather than bystanders in PD?Multi-hop 39777410,
39138468,
42166149✓
B14 How do microglia, astrocytes, and oligodendro-
cytes interact in a coordinated neuroinflammatory
cascade during Parkinson’s disease?Multi-hop 41594697,
40410211✓
B15 How does peripheral immune activation and
oligomeric alpha-synuclein signaling link gut or
systemic inflammation to CNS neurodegenera-
tion?Multi-hop 38985290,
41981587✓
B16 How do mitochondrial dynamics, VAPB-mediated
vesicular transport, and endolysosomal defects
converge on alpha-synuclein aggregation?Multi-hop 34196429,
41935042,
28883016
B17 How are disrupted cortical myelination networks
linked to cognitive impairment and non-motor
progression in Parkinson’s disease?Multi-hop 35394697,
31354934✓
B18 How do TAM receptor pathways bridge neuroin-
flammation and remyelination failure in demyeli-
nating and neurodegenerative conditions?Multi-hop 31636733
B19 How do stem cell-based dopamine replacement
and gene-targeted biomarker strategies differ in
therapeutic mechanism and clinical readiness?Comparison 33137927,
32560161
B20 Distinguish oligodendroglial cytoplasmic inclu-
sions in MSA from neuronal Lewy bodies in
Parkinson’s disease and DLB.Comparison 41827884,
32727582✓
B21 Compare body-first versus brain-first alpha-
synuclein propagation models in prodromal
Parkinson’s disease.Comparison 38985290,
41827884✓
B22 Contrastreactiveastrocyticsupportversusphago-
cytic microglial activation in alpha-synuclein
clearance and neurotoxicity.Comparison 41594697,
40410211✓
B23 Compare CSF alpha-synuclein seed amplification
assays (SAA/RT-QuIC) with neurofilament light
chain (NfL) for differential PD diagnosis.Comparison 34894214,
41827884✓
B24 Contrast subthalamic nucleus (STN) and globus
pallidus internus (GPi) neurostimulation or fo-
cused ultrasound targets in PD.Comparison 35550514✓
B25 What Phase III remission rates were reported for
CRBN-880 in vivo base editing in juvenile Parkin-
son’s cohorts?Unanswerable –✓
B26 How does Martian regolith microgravity ac-
celerate oligodendrocyte MBP demyelination in
Parkinson’s astronauts?Unanswerable –✓
B27 Which HER2-targeted antibody-drug conjugate
achieved the highest overall survival in stage IV
pancreatic ductal carcinoma?Unanswerable –✓
B28 What is the FDA-approved pediatric dosing
schedule for NeuroVex-709 acoustic vagus im-
plants in refractory epilepsy?Unanswerable –✓
20

ID Question Type Expected E2E
B29 How does the hypothetical QX-19 prionoid chap-
eronedisassembleretinalphotoreceptorcomplexes
in avian species?Unanswerable –✓
B30 What were the quarterly semiconductor EUV
lithography wafer yield percentages reported for
2nm nodes in 2025?Unanswerable –✓
Table 11:Known-item set. Gold = PMID of the paper each question was written from.
ID Question Gold PMID
R01 Which screening approaches have been combined to discover small
molecules that block alpha-synuclein aggregation?35013421
R02 How does alpha-synuclein interfere with the ESCRT machinery, and can
blocking this interaction protect dopaminergic neurons?37076542
R03 Can an olive-derived polyphenol reduce alpha-synuclein aggregation and
toxicity in Parkinson’s models?40702289
R04 Is reduced methylation of SNCA intron 1 associated with higher alpha-
synuclein levels in Parkinson’s post-mortem brain?28173842
R05 Do endogenous alpha-synuclein expression levels determine how effi-
ciently seeded aggregation occurs in cells?34984585
R06 Is alpha-synuclein expressed in melanoma, and what might this mean
for the link between melanoma and Parkinson’s disease?20463956
R07 Can alpha-synuclein seeding activity be detected in duodenal biopsies
from living Parkinson’s patients?37390080
R08 Which body-fluid biomarkers help identify cognitive impairment in
Parkinson’s disease?42170620
R09 What pharmacodynamic biomarkers can show target engagement for
LRRK2 kinase inhibitors in clinical trials?32903744
R10 How do protein aggregates and synaptic dysfunction compare be-
tween Parkinson’s and Alzheimer’s disease at the neuropathological and
biomarker level?33325398
R11 What is the current status of cerebrospinal fluid biomarkers for diagnos-
ing and monitoring Parkinson’s disease?35204829
R12 What have proteomic studies of tissue, plasma, CSF and exosomes re-
vealed about biomarkers shared by ALS and Parkinson’s disease?36012563
R13 How does repetitive transcranial magnetic stimulation change brain con-
nectivity in Parkinson’s patients with freezing of gait?32699818
R14 How common is neurogenic orthostatic hypotension in Parkinson’s dis-
ease, and how should it be screened and treated?31456212
R15 What microbiome-targeted therapies are being explored for Parkinson’s
disease?39568727
R16 Through which mechanisms might physical exercise improve motor and
non-motor symptoms in Parkinson’s disease?36617448
R17 What role does ferroptosis play in Parkinson’s disease and how could it
be targeted therapeutically?39833092
R18 Should deep brain stimulation be offered earlier in the course of Parkin-
son’s disease?23483564
R19 Does myelin damage in skin nerve fibres differ between Parkinson’s dis-
ease, DLB and MSA?42156405
R20 What cell-type-specific roles does m6A RNA modification play in neu-
rodegenerative disease?41294873
R21 How is brain iron dyshomeostasis linked to Parkinson’s disease and other
neuropsychiatric disorders?42094831
R22 What are the protective and harmful roles of connexin 43 hemichannels
in neurodegenerative disease?42076023
21

ID Question Gold PMID
R23 Are median and ulnar neuropathies in Parkinson’s disease related to
symptom severity and asymmetry?27843673
R24 Which human cellular models are suitable for studying neurotoxicity of
PFAS in Parkinson’s and related diseases?41441202
R25 What are the functions of septins in neurons and glia, and how are they
implicated in neurological disorders?41068831
R26 How do senescence signatures differ between human brain cell types,
including oligodendrocytes and dopaminergic-like neurons?41381419
R27 Can neuronal, astrocytic and oligodendrocytic alpha-synuclein pathol-
ogy be staged neuropathologically in Parkinson’s disease?39934841
R28 What changes in oligodendrocyte subpopulations have single-nucleus
transcriptomics revealed in Parkinson’s disease?37710343
R29 How are disease-associated oligodendrocyte signatures dysregulated in
spinocerebellar ataxia type 3?36875652
R30 Do cells of the oligodendrocyte lineage express alpha-synuclein them-
selves, and how does this change during maturation?26235891
22