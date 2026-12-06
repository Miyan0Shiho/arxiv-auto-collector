# A Multi-Layer Reference-Free Completeness Framework for Retrieval Tuning in ESG KPI Extraction

**Authors**: Kianna Kazemi, Motaz Saad, Ivan Gentile, Antonella Longo

**Published**: 2026-11-30 12:34:14

**PDF URL**: [https://arxiv.org/pdf/2611.41053v1](https://arxiv.org/pdf/2611.41053v1)

## Abstract
Retrieval-augmented generation (RAG) systems for ESG KPI extraction depend strongly on retrieval settings such as chunk size and retrieval depth, but selecting these settings is difficult when ground-truth answers are unavailable at scale. This paper studies retrieval tuning in an extractive ESG RAG pipeline using a reference-free evaluation framework based on data completeness. We define a multi-layer completeness framework that combines response-level completeness, field-level completeness for structured outputs, disclosure-conditional completeness, and a refusal taxonomy. We apply this framework to a parameter sweep over chunk size and top-k retrieval on a stratified set of European sustainability reports and ESG questions. The results show that retrieval parameters materially affect completeness and cost, and that the proposed framework provides a practical way to compare configurations without annotated reference answers. The framework measures output completeness rather than factual accuracy. A post-hoc, evidence-grounded multi-model audit diagnoses failure modes on a bounded sample, but it is not a reference-answer accuracy benchmark. The study supports the use of multi-layer reference-free completeness as a configuration-selection signal for ESG KPI extraction pipelines

## Full Text


<!-- PDF content starts -->

A Multi-Layer Reference-Free Completeness
Framework for Retrieval Tuning in ESG KPI
Extraction
Kianna Kazemi1, Motaz Saad2*, Ivan Gentile1, Antonella Longo2
1IFAB Foundation, Bologna, Italy.
2*University of Salento, Lecce, Italy.
*Corresponding author(s). E-mail(s): motazk.saad@unisalento.it;
Contributing authors: kianna.kazemi@ifabfoundation.org;
ivan.gentile@ifabfoundation.org; antonella.longo@unisalento.it;
Abstract
Retrieval-augmented generation (RAG) systems for ESG KPI extraction depend
strongly on retrieval settings such as chunk size and retrieval depth, but select-
ing these settings is difficult when ground-truth answers are unavailable at scale.
This paper studies retrieval tuning in an extractive ESG RAG pipeline using
a reference-free evaluation framework based on data completeness. We define a
multi-layer completeness framework that combines response-level completeness,
field-level completeness for structured outputs, disclosure-conditional complete-
ness, and a refusal taxonomy. We apply this framework to a parameter sweep
over chunk size and top-k retrieval on a stratified set of European sustainability
reports and ESG questions. The results show that retrieval parameters materially
affect completeness and cost, and that the proposed framework provides a prac-
tical way to compare configurations without annotated reference answers. The
framework measures output completeness rather than factual accuracy. A post-
hoc, evidence-grounded multi-model audit diagnoses failure modes on a bounded
sample, but it is not a reference-answer accuracy benchmark. The study supports
the use of multi-layer reference-free completeness as a configuration-selection
signal for ESG KPI extraction pipelines.
Keywords:retrieval-augmented generation, ESG, sustainability reports, KPI
extraction, reference-free evaluation, retrieval tuning
1
arXiv:2611.41053v1  [cs.IR]  30 Nov 2026

1 Introduction
The Corporate Sustainability Reporting Directive (CSRD) and the convergence of
global ESG-disclosure frameworks (GRI, SASB, TCFD) have turned corporate sus-
tainability reports into high-volume, regulator-facing documents whose structured
KPIs—scope-1/2/3 emissions, workforce composition, governance metrics, audited
financials—feed downstream reporting databases. Retrieval-augmented generation
(RAG) [8] with open-source LLMs has emerged as the dominant approach: reports
are converted from PDF to Markdown, indexed in a vector store, and queried by an
LLM grounded on the retrieved chunks.
In production, the cost ofchoosinga RAG configuration competes with the cost of
runningit. Reference-based evaluation frameworks—RAGAS [2], RAGChecker [10],
BERGEN [9]—require either large LLM judges or human-annotated reference answers.
For sustainability reports, the latter is prohibitive: the canonical question set spans
59 GRI-aligned KPIs across narrative, tabular, and mixed-content disclosures, and
creating a human-annotated reference set for a corpus of 14,389 documents would take
months. Practitioners therefore default to one of two shortcuts: (i) port a configuration
from an unrelated domain [9], or (ii) inspect a small sample manually. Neither approach
generalizes.
This paper proposes a reference-free, multi-layer completeness framework for com-
paring retrieval configurations in ESG KPI extraction and uses it to study the effect
of chunk size and top-kon extraction quality. We instantiate the framework through
four layers of completeness (Layer 1 strict null with response-shape check, Layer 2
field-level JSON fill-rate, Layer 3 disclosure-conditional recall via cross-configuration
agreement, Layer 4 refusal taxonomy) and evaluate it on a 4×4 grid of chunk-size and
retrieval-depth values on a 300-document stratified sustainability subset under a fixed
open-source generator (Qwen3-8B [15]) and a fixed retriever (Weaviate [14], HNSW).
Contributions
1.A multi-layer reference-free completeness metric (C1).We define four
layers that progressively refine the binary “answer / no answer” question into:
response-level strict null, field-level JSON fill-rate, disclosure-conditional recall
against a cross-configuration majority-vote proxy for “actually disclosed”, and a
refusal taxonomy. Each layer is computable from the raw extraction CSV without
invoking any model at evaluation time.
2.A retrieval-axis sweep methodology for ESG extraction at scale (C2).
We isolate the retrieval-parameter axis of a production-grade RAG pipeline—
holding generator, embedding model, prompt template, and corpus fixed—and
characterize its 16-cell behavior on a stratified 300-document subset span-
ning seven sectors, fourteen EU jurisdictions, and a 29-KPI catalog drawn
proportionally from the GRI master.
3.A Pareto frontier in (multi-layer completeness, context cost, latency)
(C3).We chart the frontier under two cost-vs.-quality axes (L1 vs. context tokens
and L3 vs. context tokens) and identify the Pareto-dominated cells. On the full
2

16-cell grid, ten cells are non-dominated under L1 and ten under L3, and the
steepest gradient occurs between chunk 256 / top-k10 and chunk 256 / top-k40.
4.A refusal taxonomy that reveals a previously-hidden failure mode
(C4).The Layer-4 classifier shows thatshape mismatchesaccount for 6–10 % of
all responses across the grid: these are responses that do not satisfy the numeric
or yes/no shape contract of the question. This category is invisible to literal-NA
detectors and accounts for roughly one-fifth to one-quarter of the L1 gap.
Positioning within the project
This paper is one of three studies of a production ESG KPI-extraction pipeline built
from public sustainability disclosures. The preprint by Saad et al. [11] holds retrieval
fixed and evaluates seven open-source generators on a 498-report corpus with RAGAS,
finding substantial variation in generation-side metrics while context recall remains
well below unity under top-1 retrieval. The Preprints.org preprint by Gentile et al. [3]
holds the generator class fixed and varies thecorpus representation: a vision–language
augmentation stage appends structured descriptions of chart and infographic content
that Docling-style text conversion discards, increasing recoverable numeric tokens in
the indexed Markdown before any RAG query is run. The present paper holds both the
generator (Qwen3-8B) and the text-only Docling corpus fixed and isolates theretrieval-
configurationaxis—chunk size and top-k—using a reference-free completeness metric
rather than RAGAS. The three studies address complementary axes (generator choice,
corpus modality, and retrieval tuning): VL augmentation can enrich the corpus on
which any retrieval grid is run, while generator benchmarking and retrieval sweeps
answer different configuration questions for the resulting text index. All three share the
Qwen3-Embedding-4B dense retriever. The preprint by Saad et al. evaluates fourteen
embedding models for ESG retrieval and RAG.
2 Related Work
This section is a focused narrative synthesis rather than a systematic literature review;
it does not claim exhaustive coverage. The cited works were selected for their direct
relevance to RAG evaluation, abstention, and ESG-information extraction.
RAG and its hyperparameters.
Lewis et al. [8] introduced the canonical RAG pattern. Since then, retrievers (BM25,
dense bi-encoders, learned sparse, hybrid), rerankers (cross-encoders, LLM rerankers),
and chunking strategies (fixed-size, semantic, structure-aware) have each spawned
their own literature. BERGEN [9] consolidates 500+ open-domain QA experi-
ments on Wikipedia-style collections and finds that retrieval quality and reranking
strongly affect downstream generation, while noting inconsistent benchmarks and
limited coverage of domain-specific corpora. In contrast, on long, semi-structured,
regulator-facing sustainability reports, with the generator held fixed, we show that
retrieval-configuration parameters alone—chunk size and top-k—move strict response-
level completeness by 24 pp and disclosure-conditional completeness by 27 pp across
all 16 cells (§6).
3

Reference-free RAG evaluation.
RAGAS [2] automates RAG assessment with metrics such as faithfulness and answer
relevance (LLM-based claim checking and embedding similarity, respectively) and,
in later releases, context precision and recall (typically LLM-judged against a ref-
erence answer). The framework reduces reliance on human-annotated gold answers
at evaluation time, but each score still incurs LLM and/or embedding API cost.
RAGChecker [10] refines the same RAG-triad idea toclaim-levelentailment between
a response, its retrieved context, and a ground-truth answer, yielding finer diagnostics
but still requiring an LLM checker and reference answers for several metrics. Self-
RAG [1] is orthogonal: it trains thegeneratorto emit reflection and critique tokens
at inference, rather than supplying an offline evaluator. Our setting instead uses rule-
and pattern-based detectors over the raw extraction CSV—no LLM, embeddings, or
human labels at scoring time.Data completenessis that family of metrics (§4.2); the
trade-off is the set of blind spots documented in§7.2.
Abstention and refusal in QA.
A growing line of work studies when language models shouldabstainrather than
answer—through selective prediction, calibrated rejection thresholds, and RAG sys-
tems that learn to withhold unsupported generations. Self-RAG [1] trains the generator
to emit critique tokens that score passage relevance and whether an output is sup-
ported by retrieved evidence, enabling adaptive retrieval and self-filtering at inference.
In high-stakes document QA, explicit refusals are often preferable to confident errors:
FinanceBench [5] finds that vector-augmented models frequently fail by answering
incorrectly rather than by declining to answer, so “failure to answer” is a first-class
outcome worth measuring alongside accuracy. We track the complementary quantity:
data completenessis the share of (document, question) pairs that receive a non-null
extraction under our detectors (§4.2). Layer 1 approximates a strictanswer rate—
refusals such as “I don’t know” or “not specified in the provided context” count as
null—but also flags literal-NA responses, infrastructure errors, and shape-contract
violations (e.g. prose where a number was required). Optimizing completeness alone
cannot distinguish a correct extraction from a confident hallucination; that limitation
is central to§7.2.
ESG / sustainability extraction.
ESGReveal [16] reports 76.9 % data-extraction accuracy for GPT-4 on a strati-
fied sample of 166 Hong Kong Exchange–listed companies (2022), using proprietary
models, structured ESG metadata, and RAG over HK disclosures. On EU-Taxonomy-
compliant KPI extraction, [13] find in a zero-shot setting aparadox of context: concise
structured metadata can outperform feeding the full unstructured annual report for
activity classification, even though models fail on quantitative KPI regression with-
out supervision. Our sweep probes a different lever—how much report text to retrieve
(chunk size and top-k)—and on the completed grid completeness is generally non-
decreasing in both axes (§6.3), so more retrieved context usually yields more non-null
answers rather than less. FinanceBench [5] provides a finance-domain stress test: on its
150-question human-eval subset, GPT-4-Turbo with ashareddocument vector store
4

is correct on only 19 % of items (81 % incorrect or explicit refusal in the paper’s head-
line figure), reminding us that a high non-null rate does not imply accuracy and that
whether the model answers at all remains a basic diagnostic.
3 System under Study
The pipeline has two phases (Figure 1): an indexing phase that runs once for each
chunk size and a query phase that reuses the persistent index. All swept configurations
share the components below; only chunk size and top-kvary.
Document ingest.
PDFs are converted to GitHub Flavored Markdown by Docling [4] with table
extraction inACCURATEmode and RapidOCR fallback for scanned pages. The strat-
ified subset comprises 300 documents and produces 300 Markdown files, which
LlamaIndex’sSimpleDirectoryReaderloads.
Chunking.
Documents are split with LlamaIndex’sTokenTextSplitter. Chunk overlap co-varies
with chunk size at a constant≈15% ratio, yielding{38,77,154,307}tokens for chunk
sizes{256,512,1024,2048}. One chunk-filter parameter is held fixed throughout: a
minimum chunk length of 100 characters (chunks shorter than this are dropped).
Holding overlap proportional rather than factorial keeps re-indexing tractable (one
fresh index per chunk size; query-time parameters reuse the existing index).
Embedding and index.
We fix the embedder to Qwen3-Embedding-4B. The preprint by Saad et al. [12] eval-
uates fourteen embedding models for ESG retrieval and RAG, with Qwen3-based
models achieving the strongest overall performance; the present study does not inde-
pendently re-evaluate that selection. Chunks are embedded with that model served by
vLLM [7] (bfloat16,gpu memory utilization= 0.50, dedicated GPU 0) and indexed
in an embedded Weaviate [14] v4 collection with an HNSW vector index (cosine dis-
tance,ef construction= 128,ef=−1 (dynamic),maxConnections= 32—all Weav-
iate defaults). Embedding requests are batched in groups of 32; chunks are committed
to Weaviate in batches of 50; eight CPU workers run document loading in parallel
with a 60 s per-document timeout. Each chunk carries a document-identifier metadata
field so that every retrieval call is scoped to a single report. The index is persistent:
each chunk size is indexed once into its own vector collection and reused for all top-k
settings at that chunk size (the chunk-512 baseline collection is built first; larger or
smaller chunk sizes trigger a one-time re-index).
Retrieval.
For each (document, question) pair, the top-kchunks are retrieved from the
document’s chunk set. The retrieved chunks are concatenated greedily into the
LLM prompt using atiktoken(cl100k base) token estimate that respects the
maxcontext tokens= 32,768 budget; the budget is held at about 80 % of the model’s
5

native maximum (max position embeddings= 40,960) to keep the prompts inside
the regime where Qwen3-8B’s positional behavior is best-characterized, and to leave
headroom for the response. In practice only the largest cells approach this ceiling:
chunk 2048 / top-k40 averages∼21 k context tokens and begins to saturate the bud-
get, dropping on average 2.5 of its 34.5 retrieved chunks per query (chunk 2048 /
top-k30 drops∼0.9); every chunk-256 and chunk-512 cell stays below 5.4 k tokens,
the chunk-1024 column ranges from 3 k to 11.5 k, and budget-driven drops are negli-
gible outside the chunk-2048 column (0.2 chunks per query at chunk 1024 / top-k40,
none elsewhere).
Generator.
Queries are answered by a single vLLM [7] worker running Qwen3-
8B [15] in non-thinking mode (disable thinking=True), with
maxmodel len= 40,960,max numseqs= 128,max numbatched tokens= 40,960,
andgpu memory utilization= 0.85. The generation prompt is deliberately mini-
mal:“Answer this question using ONLY the context below. Question:{q}. Context:
{c}.”No system prompt, no JSON-format hints beyond what is in the question
itself, no chain-of-thought. Temperature is held at 0.1, top-pat 1.0, top-ksampling
disabled, the response length is capped atmax response length= 2,048 tokens, and
a fixed seed (1234) is logged per query so that, conditional on identical retrieved
context, the generation is deterministic. Temperature is set to 0.1 rather than 0.0 to
avoid degenerate repetition in long JSON outputs while keeping decoding effectively
deterministic. We selected Qwen3-8B (rather than the smaller Qwen3-4B-Instruct-
2507 variant) because the “2507” post-training series at the time of writing only
released a 4B and a Mixture-of-Experts variant; for structured-output extraction
we found empirically that the 2×model size traded favorably against the marginal
post-training improvement.
Reranking.
Reranking is disabled across the main sweep (rerank enabled=False). This is inten-
tional: BERGEN [9] reports that reranking largely boosts performance and closes
much of the gap between first-stage retrievers, which would confound an isolation
sweep over chunk size and top-k. A Stage-B ablation that toggles BGE-reranker-v2-
m3 on/off at a fixed retrieval top-kis planned as a follow-up but lies outside the main
sweep reported here.
4 Method
4.1 The 16-cell grid
We sweep two retrieval parameters:
chunk size∈ {256,512,1024,2048},
similarity topk∈ {10,20,30,40},
6

PDF reports Docling Markdown
Token chunker
Qwen3-Embedding-4B (vLLM) Weaviate / HNSW top-kretriever
Qwen3-8B (vLLM, 1 worker) LLM response
Fig. 1Pipeline under study. Dashed boxes indicate components varied in the sweep (chunk size in
the chunker, top-kin the retriever). All other components are fixed.
giving 4×4 = 16 cells. Chunk overlap co-varies with chunk size at a≈15% ratio:{38,
77, 154, 307}tokens for the four chunk sizes. All other pipeline parameters are held
fixed at the values listed in Table 1. The 16 cells are executed sequentially in a fixed
order: for each chunk size we build one persistent Weaviate collection (re-embedding
and indexing the corpus only when chunk size changes), then run all four top-ksettings
against that collection without re-indexing.
4.2 Multi-layer data completeness
LetR c,qdenote the raw LLM response for documentcand questionqunder configu-
rationθ. The simplest measure of completeness—one minus the share of nulls—hides
several decisions that, once made, change both the recommended configuration and
the failure-mode story it tells. We therefore decompose completeness into four layers,
all reference-free and all computable from the raw extraction CSV. Listing 1 shows the
Layer-1 detector; Layers 2–4 are defined below and applied offline to that same table.
Layer 1 — strict response-level completeness (Comp strict).
A response is counted as null if any of the following hold:
(i)Infrastructure error: the response starts with the literal prefixERROR:(injected
by the pipeline on any vLLM/Weaviate transport failure).
(ii)Literal NA / empty: the trimmed response is empty, the case-insensitive string
na/n/a/null/none/nan, or NaN.
(iii)JSON-of-NAs: the response parses as a JSON object in which every string-typed
leaf is one of the literal-NA tokens above and no numeric digit appears outside
quoted strings.
(iv)Refusal phrase: the response matches one of a 20-pattern long-form refusal regex
(Listing 1), with the patterns grouped into context refusals (“context does not
contain”), parametric refusals (“I cannot find / I don’t know”), and generic
refusals (“not specified”/“not available”/etc.).
(v)Shape mismatch: the response is non-empty, non-refusal, but does not match the
expected response shape of the question—no digit anywhere in the response for
a numeric-typed KPI, or no yes/no/true/false/positive/negative token for a Y/N
KPI. The expected type is taken from the KPI catalog (Appendix A).
7

Layer-1 completeness for a cellθis
Compstrict(θ) = 1−1
NX
c,qnullc,q(θ),
whereNis the number of (document, question) pairs evaluated inθ(in our main
sweep,N= 300×29 = 8,700).
Layer 2 — field-level completeness for JSON-schema questions
(Comp field).
For the 19 of 29 questions whose prompt requests a JSON-schema response, we walk
the parsed response recursively and count two quantities:declared leaves(string/num-
ber/boolean slots reachable in the response) andfilled leaves(a string leaf whose
value is not literal-NA, or any numeric / boolean leaf). Layer-2 completeness is the
cell-aggregate ratio
Compfield(θ) =# filled leaves underθ
# declared leaves underθ.
This metric distinguishes a JSON response that fills 8 of 10 schema fields from one
that fills 1 of 10 fields; both are counted as a single answered query by Layer 1.
Layer 3 — disclosure-conditional completeness (Comp cond).
Layer 1 is bounded by an unavoidable floor: a KPI that no report in the corpus
discloses cannot raise completeness above zero on those rows, regardless of retrieval
choice. To recover a recall-like signal in the absence of ground truth, we use cross-
configuration agreement as a reference-free disclosure proxy. GivenKconfigurations
under comparison, define
disclosed(c, q) =⊮"KX
k=1⊮h
R(k)
c,qis non-null at L1i
≥ ⌈τK⌉#
,
whereτ∈(0,1] is a majority threshold (we useτ= 0.5). The interpretation is:if at
least half of the swept configurations produce a non-null answer for(c, q), the proxy
labels the KPI as disclosed for that pair; a configuration that returns null then has a
proxy-defined recall failure.Layer-3 completeness is the share of proxy-disclosed pairs
that a given configuration recovers:
Compcond(θ) =#{(c, q) : disclosed(c, q)∧R(θ)
c,qnon-null}
#{(c, q) : disclosed(c, q)}.
Comp condis approximately a reference-free analogue of recall on the proxy-disclosed
subset of the corpus. It is a more focused signal for configuration choice than Comp strict
because it excludes grid regions dominated by genuinely missing KPIs. However,
Layer 3 is an internal consensus proxy rather than an external ground-truth recall
8

estimate: because the same configurations define and are scored against the disclo-
sure flag, it favors configurations that agree with the majority. A genuinely better but
idiosyncratic configuration can therefore receive no credit for a pair that the remaining
configurations miss. Threats to Validity discusses the consequences of fixingτ= 0.5
without a full re-ranking under alternative thresholds.
Layer 4 — refusal taxonomy.
Each null response is classified into exactly one of seven mutually exclu-
sive categories:infrastructure error,empty orliteral na,context refusal,
parametric refusal,shape mismatch,json allna,other refusal. Non-nulls
receive the eighth labelanswered. The category share is reported alongside Comp strict
for every cell. Layer-4 surfaces failure modes that the headline number hides—for
example, a cell with high Comp strict but a disproportionate share ofshape mismatch
is producing prose answers that downstream consumers (e.g. a numeric KPI ingestion
pipeline) cannot use.
4.3 Post-hoc full-context multi-model audit
To stress-test the interpretations that the rule-based layers cannot establish, we con-
duct a separate automated audit after the sweep. The audit comprises 15 cases that
Layer 3 flags as disclosed and 30 non-null answers from the recommended chunk-
1024/top-k-40 cell. The latter are selected round-robin across the 29 questions. This is
a positive-proxy and answer-support sample: it does not include proxy-negative cases,
so it cannot estimate Layer 3 precision or recall.
For every case, evidence is selected from the original Markdown report rather than
the truncated retrieval logs, and includes a report identifier and character offsets. We
cap the supplied evidence at 12 passages / 12,000 characters; a quality gate requires
full-corpus provenance and at least 1,000 evidence characters. Three independent local
Ollama judges (Gemma4-12B, Qwen3.8-27B, and Ministral-3-14B) return a struc-
tured verdict, an evidence identifier, and a supporting quote. A verdict counts only
when its identifier exists and its substantive quote is a contiguous source span after
presentation-only Unicode and Markdown normalization. Consensus requires two valid
matching verdicts. This is an evidence-grounded multi-model diagnostic, not human
adjudication or reference-answer ground truth.
1import math, re
2REFUSAL = re.compile(
3r"not specified|not mentioned|not provided|"
4r"not available|not disclosed|not reported|"
5r"not stated|not given|not explicitly|"
6r"cannot be (determined|found|extracted|located)|"
7r"could not (find|determine|extract|locate)|"
8r"unable to (find|determine|extract|locate|answer)|"
9r"no (information|specific information|"
10r"relevant information|data|specific data)|"
11r"does not (provide|specify|mention|contain|"
12r"include|disclose|report)|"
13r"do not (provide|specify|mention|contain|"
14r"include|have)|"
15r"doesn’?t (provide|specify|mention|contain|"
9

16r"include|disclose)|"
17r"context (does not|doesn’?t) (contain|mention|"
18r"provide|specify|include)|"
19r"information (is|was) not|"
20r"insufficient (information|data|context|details)|"
21r"i (cannot|can’?t|don’?t have|do not have)",
22re.IGNORECASE)
23LITERAL_NA = {"", "na", "n/a", "null", "none", "nan"}
24DIGIT = re.compile(r"\d"); YN = re.compile(
25r"\b(yes|no|true|false|positive|negative)\b", re.I)
26
27def is_null_strict(v, data_type=None):
28if v is None or (isinstance(v, float) and math.isnan(v)):
29return True
30s = str(v).strip()
31if not s or s.lower() in LITERAL_NA: return True
32if s.lower().startswith("error:"): return True
33if REFUSAL.search(s): return True
34if data_type == "num" and not DIGIT.search(s): return True
35if data_type == "Y/N" and not YN.search(s): return True
36return False
Listing 1Layer-1 strict null detector (excerpt). Layers 2–4 follow the definitions in§4.2.
4.4 Cost and latency
For each query we record the prompt token count (context tokens used, computed
from the chunks actually concatenated into the prompt), the wall-clock retrieval,
generation, and total time, and the chunks-dropped-by-budget count. We treat
context tokens usedas the primary cost axis for the Pareto analysis because it is
the dominant driver of both GPU memory and per-query latency.
4.5 Fixed-configuration parameter table
For reproducibility, Table 1 lists every parameter of the pipeline, marking which two
are swept and which are held fixed at the values reported below; a reader can reproduce
the experimental conditions from this table and§4.2 without consulting any external
configuration files. Each completed cell also logs a run record (chunk size, top-k,
index identifier, timestamps) alongside a tabular extraction output with one row per
(document, question) pair.
The public implementation and reproducibility artifacts for the reference-free
evaluation framework are available from Kazemi [6].
5 Experimental Setup
Corpus.
A stratified 300-document subset of a production European corporate sustainability
report corpus (Docling-converted Markdown from PDFs collected by an upstream
web-scraping pipeline) is used for the sweep. The subset spans seven sectors (banking
and finance, real estate, industrials, retail and consumer goods, biotech and healthcare,
software and telecommunications, public sector and investment funds), fourteen EU
10

Table 1Complete parameter list of the pipeline under study. Two parameters are
swept (Tables 3–4); the remaining parameters are held fixed at the values below.
Names in the Parameter column are the operational labels recorded at run time, not
references to any particular implementation file.
Group Parameter Value Role
ModelsllmmodelQwen3-8B (non-thinking) fixed
embed modelQwen3-Embedding-4B fixed
rerank modelBGE-reranker-v2-m3 (disabled) fixed
rerank enabled Falsefixed
rerank topn10 (unused) fixed
Chunkingsplitter TokenTextSplitterfixed
chunk size{256, 512, 1024, 2048}swept
chunk overlap{38, 77, 154, 307}co-varies
(≈15%)
minchunk length100 chars fixed
Retrievalsimilarity topk{10, 20, 30, 40}swept
metadata filterdoc key== query doc fixed
Generationtemperature0.1 fixed
topp1.0 fixed
topksampling disabled (−1) fixed
seed1234 (logged per query) fixed
disable thinking Truefixed
maxresponse length2,048 tokens fixed
maxcontext tokens32,768 fixed
vLLM
servingmaxmodel len40,960 fixed
maxnumseqs128 fixed
maxnumbatched tokens40,960 fixed
gpumemory util.(LLM) 0.85 fixed
gpumemory util.(emb.) 0.50 fixed
Parallelismnumworkers1 vLLM replica fixed
llmports8001 fixed
Indexingparallel loading workers8 CPU workers fixed
loading batch size100 docs / log line fixed
loading timeout perdoc60 s fixed
embedding batch size32 fixed
Vector storeengine Weaviate v4 (embedded mode) fixed
vector index HNSW fixed
distance cosine fixed
efconstruction,ef,
maxConnections128,−1 (dynamic), 32 (defaults) fixed
ingest batch size 50 fixed
jurisdictions, and a multi-year span of reporting periods. Sectors and jurisdictions
were drawn in proportion to their representation in the parent corpus; report size and
reporting period were also balanced. Stratification criteria for the 300-report subset
are stated in this paragraph; sector and jurisdiction counts are fixed for the sweep.
Question set.
The sweep uses a stratified subset of 29 questions drawn from a 59-question master
KPI catalog aligned to GRI and CSRD requirements. Questions were sampled so
that the four ESG categories (Env, Social, Gov, Cross-cutting), the three content
presentations (Narrative, Table, Mixed), and the three response data types (numeric,
text, Y/N) all retain a share close to the master’s. Table 2 reports the composition; the
11

Table 2Composition of the 29-question stratified sweep subset
compared with the 59-question master catalog. The subset retains
approximate parity on all three dimensions.
Dimension 29-question sweep master 59
count share count share
ESG category
Gov 7 24 % 16 27 %
Social 14 48 % 27 46 %
Env 7 24 % 14 24 %
Cross cutting 1 3 % 2 3 %
Content presentation
Table 21 72 % 42 71 %
Narrative 6 21 % 11 19 %
Mixed 2 7 % 6 10 %
Expected response type
Numeric 20 69 % 42 71 %
Text / free 5 17 % 11 19 %
Yes/No 4 14 % 6 10 %
Response shape
JSON-schema 19 66 % — —
Plain numeric/text 10 34 % — —
full KPI catalog with reference, metric name, GRI section, and content presentation
is in Appendix A.
Questions span three response shapes:
•Free-form text (e.g. “Legal name of the company”).
•Single number or short answer with explicit “NA” fallback (e.g. “Total number
of employees? return ONLY a number or NA”).
•JSON-schema-constrained structured output (19 of 29 questions), e.g. Scope-
1/2/3 GHG emissions, governance structure, non-renewable materials, training
hours by gender.
Each (document, question) pair is processed exactly once per cell, yielding 300×29 =
8,700 rows per cell and 8,700×16 = 139,200 rows for the full grid.
Hardware.
The sweep runs on a single on-premise GPU node at the host institution: 2×NVIDIA
L40S 48 GB GPUs, 64 GB host memory, 16 CPU cores. The two GPUs are dedi-
cated to the pipeline’s two model services: GPU 0 hosts the Qwen3-Embedding-4B
server atgpu memory utilization= 0.50; GPU 1 hosts the Qwen3-8B generator at
0.85. Weaviate runs as an embedded process on persistent local storage shared across
all sweep cells, with a fresh Raft state on each run. All vLLM servers use bfloat16
12

with prefix caching and chunked prefill, in enforce-eager mode. Jobs are scheduled via
SLURM.
Sweep execution.
The 16 cells run sequentially in a fixed order; the corpus is re-embedded and re-indexed
only when chunk size changes. Mean total time per query ranges from 1.4 s (chunk 256 /
top-k10) to 7.6 s (chunk 2048 / top-k40), so individual cells take from∼3 to∼18 wall-
clock hours—larger top-kand larger chunks both increase per-query generation time.
All 16 cells completed successfully, totaling 139,200 (document, question) evaluations.
6 Results
Scope of the numbers reported below.
All 16 cells in the retrieval grid are reported below. Each cell corresponds to 8,700
(document, question) evaluations, for a total of 139,200 evaluations in the full grid.
6.1 The grid under four completeness layers
Table 3 reports all 16 cells under Layer 1 (strict null with shape check), and Table 4
reports the same cells under Layer 3 (disclosure-conditional). Under L1, completeness
spans a 24 pp band, from 48.7 % at chunk 256/top-k10 to 73.2 % at chunk 2048/top-
k40—a meaningful spread for configuration selection. Under L3, the same 16 cells
span a 27 pp band but at much higher absolute values (68.4 %–95.2 %) because the
disclosure-conditional denominator excludes (document, KPI) pairs that fewer than
half of the 16 configurations answered (i.e., that fail theτ= 0.5 majority proxy).
Layer 2 (Comp field, the JSON fill rate) appears in the third column of Table 3; it
tracks L1 in ordering but is systematically higher because partial JSON answers receive
partial credit at the field level.
6.2 The Layer-4 refusal mix
Table 5 reports the share of each Layer-4 category for four representative cells span-
ning low and high values of chunk size and top-k: (256,10), (256,40), (512,10), and
(512,40). Three observations stand out. First, infrastructure errors are essentially zero
(≤0.1% across the grid). Second, the dominant null category isliteral NA / empty
(∼16–17 % of responses in the high-context cells), which captures cases in which the
model does not identify an answer—the signal Comp strict was designed to catch. Third,
shape mismatchesconsistently account for 7–10 % of responses across the four cells.
Spot checks show that some of these are valid prose answers to numeric questions; for
example, “The total energy consumption was reported in megawatt-hours, in line with
the previous year, with significant reductions in scope 2” contains no digit and is there-
fore flagged as a shape mismatch (Threats to Validity estimates that such legitimate
prose cases are only a small share of the shape-mismatch bucket). This category is
invisible to a naive literal-NA-only detector and accounts for roughly one-third of the
gap between L1 and L3. Across the four tabulated cells the same failure modes dom-
inate, while at chunk 2048 / top-k40 literal-NA, JSON-of-NAs, and shape-mismatch
13

Table 3Layer-1 strict completeness (Comp strict ), Layer-2 JSON field-fill rate (Comp field),
context-token cost, and wall-clock latency across all 16 cells.N= 8,700 (document, question)
pairs per cell. Cells are sorted by Comp strict . Pareto-optimal cells under (Comp strict ,
context tokens) are marked with⋆.
chunk top-kComp strict % Comp field% avg. ctx tok avg. total s Pareto
2048 40 73.15 85.63 21,317 7.57⋆
2048 30 71.67 83.99 17,965 6.41⋆
1024 40 70.49 80.83 11,549 4.60⋆
2048 20 69.22 82.70 13,409 4.95
1024 30 67.77 78.72 8,925 3.72⋆
512 40 66.07 76.21 5,366 2.88⋆
1024 20 63.86 75.70 6,030 3.62
256 40 63.59 72.56 2,688 2.27⋆
2048 10 62.92 76.97 7,027 3.21
512 30 62.83 73.33 4,005 2.47
256 30 60.55 69.85 1,988 2.03⋆
512 20 58.59 69.25 2,653 2.05
256 20 56.28 66.21 1,300 1.74⋆
1024 10 55.41 69.05 3,003 2.59
512 10 50.36 61.85 1,280 1.61⋆
256 10 48.66 57.82 628 1.35⋆
all fall further as completeness rises (with a small 0.5% infrastructure-error blip on
that longest run).
6.3 Monotonicity within axes
Under both Comp strict (L1) and Comp cond(L3), completeness is monotonically non-
decreasing in the top-ksweeps across all 16 cells (Figure 2). Within each chunk size,
increasing top-kfrom 10 to 40 raises Comp strict by 14.9 pp at chunk 256, 15.7 pp at
chunk 512, 15.1 pp at chunk 1024, and 10.2 pp at chunk 2048. Across chunk sizes,
moving from chunk 256 to chunk 2048 at fixed top-kyields gains of 9.6–14.3 pp. The
observed gains are consistent with diminishing returns between chunk 1024 and chunk
2048: at retrieval depth 40, the observed increase is 2.7 percentage points at 1.8 times
the token cost. As each cell was executed once, this small difference is descriptive
rather than a statistically established edge (see Threats to Validity).
6.4 The Pareto frontier
Figure 3 plots Comp strict against context-token cost. Ten of the 16 cells are Pareto-
optimal under (L1, context tokens); subscripts are Comp strict% / context tokens:
(256,10)|{z}
48.7/628→(512,10)|{z}
50.4/1280→(256,20)|{z}
56.3/1300→(256,30)|{z}
60.6/1988
14

Table 4Layer-3 disclosure-conditional completeness
(Comp cond) across all 16 cells. The disclosure flag is
computed by majority vote (τ= 0.5,≥half) across the same
16 cells (see§8 for the limitation that alternativeτare not
re-ranked). Pareto-optimal cells under (Comp cond, context
tokens) are marked with⋆.
chunk top-kComp cond% avg. ctx tok Pareto
2048 40 95.24 21,317⋆
1024 40 94.57 11,549⋆
2048 30 94.50 17,965
1024 30 93.11 8,925⋆
2048 20 92.96 13,409
512 40 91.86 5,366⋆
1024 20 89.50 6,030
512 30 88.88 4,005⋆
256 40 87.75 2,688⋆
2048 10 87.46 7,027
256 30 84.28 1,988⋆
512 20 83.40 2,653
1024 10 79.69 3,003
256 20 78.68 1,300⋆
512 10 72.35 1,280⋆
256 10 68.37 628⋆
→(256,40)|{z}
63.6/2688→(512,40)|{z}
66.1/5366→(1024,30)|{z}
67.8/8925
→(1024,40)|{z}
70.5/11549→(2048,30)|{z}
71.7/17965→(2048,40)|{z}
73.2/21317.
Under Comp cond(Table 4), the frontier also has ten cells (replacing (2048,30) with
(512,30)). The steepest portion of the L1 frontier is the lower-left arc from (256,10)
to (256,40): a 14.9 pp Comp strict gain for a 4.3×increase in context cost. The flattest
single edge is between (1024,40) and (2048,40): a 2.7 pp gain costs 1.8×more tokens.
6.5 Where the nulls live
Strict-null responses are not uniformly distributed across the 29 KPIs. The per-
question completeness variance ranges from 0.0458 (chunk 256/top-k10) to 0.0665
(chunk 256/top-k40) across the 16 cells, confirming that some questions are answered
consistently across documents while others are consistently refused. Three cate-
gories stand out:widely reported KPIs(legal name and reporting year under Gov;
total employees under Social) exceed 95 % strict completeness in every cell;topical-
disclosure KPIswith frequent shape-mismatch responses (Scope-1/2/3 GHG, training
hours by gender) fall between 50 and 80 %; andrare disclosures(local procure-
ment percentage, child-labor-risk locations, and indigenous-rights-violations counts)
15

Table 5Layer-4 refusal taxonomy: share of responses ( %) in each category
for four representative cells spanning low/high top-kat chunk sizes 256 and
512.answeredis Comp strict ; the remaining seven categories sum to one
minus that. Infrastructure errors are negligible across the main sweep;
literal-NA and JSON-of-NAs together account for∼25–40 % of responses;
shape mismatches contribute consistently 7–10 %.
Layer-4 category(256,10) (256,40) (512,10) (512,40)
answered48.7 63.6 50.4 66.1
infrastructure error0.0 0.0 0.0 0.0
empty orliteral na19.9 16.9 19.8 16.0
context refusal0.6 0.3 0.6 0.5
parametric refusal0.0 0.1 0.1 0.0
shape mismatch9.5 7.7 9.1 7.3
json allna20.5 10.7 19.4 9.4
other refusal0.7 0.7 0.6 0.7
fall between 10 and 30 %, regardless of retrieval choice. The last category forms the
disclosure floorthat motivates Layer 3: most reports in the corpus do not disclose
these KPIs, and the floor is invariant to chunk size and top-k.
6.6 Full-context multi-model audit
Table 6 reports the post-hoc audit described in§4.3. Of 135 judge verdicts, 114 (84.4 %)
passed the evidence-identifier and quote-grounding checks; 37 of 45 cases (82.2 %)
reached consensus. The audit is deliberately reported as a failure-mode diagnostic
rather than an accuracy score. Among the 25 factual cases with consensus, 10 were
judged incorrect, three partially correct, six correct, and six unverifiable from the
selected evidence. Thus, a shape-valid non-null response can still be unsupported or
wrong.
For the 15 cases that the Layer 3 proxy labels disclosed, only four of the 12 consen-
sus cases were also judged disclosed; eight were judged not disclosed. This disagreement
does not estimate the proxy’s precision or recall: the audit samples only proxy-positive
cases, uses bounded selected passages rather than exhaustive human report review,
and relies on automated judges. It does, however, directly demonstrate why Comp cond
must be interpreted as an internal comparative signal rather than an external recall
or truth estimate.
7 Discussion
7.1 Each layer answers a different question
The four-layer decomposition is not a reparameterization; its layers answer differ-
ent questions about the same data. Layer 1 asks:how often does the configuration
return any usable answer?Layer 2 asks:given a JSON-schema question, what share
of declared slots are filled?Layer 3 asks:conditional on the proxy labeling a KPI as
16

10 20 30 40
similarity top-k506070Compstrict (\%)
chunk 256
chunk 512
chunk 1024
chunk 2048Fig. 2Layer-1 strict completeness as a function ofsimilarity topk, grouped by chunk size. Within
each chunk-size curve, completeness is monotonic in top-k.
Table 6Post-hoc full-context automated audit. “Valid” means the judge cited an
existing evidence item with a substantive grounded quote. Consensus requires two valid
matching verdicts. The Layer 3 block samples proxy-positive cases only; it is not a
precision/recall evaluation.
Audit block Cases Consensus Consensus outcomes
Layer 3 proxy-positive 15 12 4 disclosed; 8 not disclosed
Factual-answer support 30 25 6 correct; 3 partial; 10 incorrect; 6 unveri-
fiable
Total 45 37 114/135 valid verdicts (84.4 %)
disclosed, how often does the configuration extract it?Layer 4 asks:when the config-
uration fails, what kind of failure is it?A practitioner selecting a configuration on
quality should consult L1 and L2; one concerned with proxy-defined recall should con-
sult L3; and one debugging a regression should start with L4. The cells recommended
at the end of§7 lie on the Pareto frontier under both L1 and L3.
17

103104
avg. context tokens (log scale)506070Compstrict (\%)
dominated
Pareto-optimalFig. 3Comp strict vs. context-token cost (log-scale cost axis) on all 16 cells. Filled dots are Pareto-
optimal cells (ten of sixteen); open dots are Pareto-dominated. The plotted frontier highlights the
low-cost advantage of the chunk-256 settings and the high-completeness regime reached by chunk 2048
/ top-k40.
7.2 What data completeness does and does not measure
What it does measure.
Under the four-layer definition, completeness is a clean indicator of five RAG failure
modes: (i) refusal under retrieval (the generator was given context but did not find
the answer); (ii) parametric refusal phrasing (e.g. “I don’t know” / “I cannot find”),
caught by the Layer-4 parametric-refusal detector; (iii) infrastructure failure (vLLM
/ Weaviate transport); (iv) shape-mismatched output (the generator produced prose
where the question contract demanded a number or a yes/no token, an error mode that
a naive literal-NA-only detector would miss); and (v) partial-JSON answers (caught
by Layer 2 even when Layer 1 counts the response as complete).
What it still does not measure.
Three failure modes remain invisible to all four layers. First,factual error: a confident
wrong answer scores 100 % complete; a number off by an order of magnitude or pulled
from the wrong fiscal year is silently accepted. The post-hoc audit in§6.6 makes this
risk visible in a bounded sample, but does not turn the completeness layers into an
accuracy metric. Second,schema violation: a JSON-schema question answered with a
malformed JSON object is partially recovered by Layer 2’s regex-tolerant parser, but
18

the malformedness itself is not flagged. Third,hallucinated provenance: the minimal
prompt template does not ask the model for spans or citations, so we cannot detect
when the model invents source text. RAGAS-style faithfulness and our companion
paper’s RAGAS-based study [11] cover these.
7.3 Practical recommendation
For completeness-oriented retrieval tuning on the full 16-cell grid, we recommend
chunk size 1024 with top-k40 as the production default. This cell sits within 3 pp of the
best cell (chunk 2048 / top-k40) on both Comp strict (70.5 % vs. 73.2 %) and Comp cond
(94.6 % vs. 95.2 %) at roughly half the context-token cost (11,549 vs. 21,317). Oper-
ations that are GPU-budget-bound can fall back to chunk size 256 with top-k40
(Comp strict 63.6 %, Comp cond87.8 %, 2,688 context tokens, 2.27 s)—a 6.9 pp / 6.8 pp
loss for 4.3×cheaper inference. The highest-completeness configuration, chunk 2048
/ top-k40 (73.2 % / 95.2 %), is the most expensive and is recommended only when
maximal coverage is required and cost is not the primary constraint.
These recommendations concern how often the pipeline returns a shape-valid, non-
null output. The automated audit identifies substantive failure modes, but deployment
where factual correctness matters still requires validation against reference answers.
The choice between these cells is a business decision, not a methodological one;
the contribution of this paper is the multi-layer Pareto curve and the failure-mode
taxonomy that explains where the marginal completeness comes from.
7.4 Operationalization matters
The headline methodological observation is that the L1 vs. L3 vs. L4 split changes
bothwhat one optimizes forandwhat one diagnoses. A practitioner who picks under
L1 alone would, on the full grid, pick chunk 2048 / top-k40—which is also the L3
pick—but would mis-attribute the 26.9 % L1 gap at that cell as “refusal” when 5.9 % of
responses are shape-mismatch and another 5.8 % are JSON-of-NAs (partial-extraction
failures, not refusal). Together these two categories account for about half of the gap.
The recommendation is therefore both methodological and operational: report all four
layers, and never let the headline number stand alone.
8 Threats to Validity
Corpus stratification.
The 300-document subset is stratified on sector, jurisdiction, and reporting period, but
it remains a sample of a much larger (∼14,000-document) corpus. The L3 disclosure
flag is in particular a within-sample construct, computed over the same 300 documents
the sweep is run on. This study does not test whether the L1/L3 cell ordering or the
absolute completeness values transfer to a larger sample. A scale-out validation on a
1,000-document subset is the obvious next experiment.
19

Question set.
The 29-question subset is stratified on ESG category, content presentation, and
response data type. We do not, however, stratify for equal coverage within GRI
sections: although all 21 of the master’s GRI sections appear at least once in the
29-question subset, most contribute only a single question. The observed qualita-
tive ranking is established only for this subset; full-catalog transfer remains untested.
Scope-3 GHG and Social-disclosure questions tend to live in long appendix tables and
may benefit disproportionately from larger chunks.
Single generator.
We sweep retrieval, not generation. Saad et al. [11] vary the generator under a fixed
top-1 retrieval setup and report that generation-side RAGAS scores (especially faith-
fulness) spread more across models than retrieval recall does under that configuration;
the two studies therefore vary orthogonal axes and are not in tension.
Single execution per cell.
Each of the 16 cells was executed once. Generation used temperature 0.1, a fixed seed
(1234), top-p 1.0, and disabled top-k sampling to support reproducibility conditional
on the retrieved context. We did not perform repeated full-cell runs, so we do not
estimate run-to-run variance or report confidence intervals for completeness differ-
ences. The large monotonic trends in the grid are reported as descriptive observations;
small differences between neighboring cells should not be interpreted as statistically
established without replication.
Sensitivity ofτin Layer 3.
Comp conddepends on a majority thresholdτfor declaring a (doc, KPI) pair disclosed.
We default toτ= 0.5 (i.e. at least 8 of 16 cells non-null). We do not report a full re-
ranking of the grid under alternativeτ; the Layer 3 values in§6 are therefore specific
to this default. Independently of that choice, constructing the disclosure proxy from
the same configurations under evaluation introduces a structural majority preference,
so absolute Layer 3 values should be read as internal comparative signals rather than
estimates of true recall.
Shape-mismatch as a noisy detector.
The shape-mismatch branch of the L1 detector flags responses to numeric KPIs that
contain no digit. A small share of these are valid prose answers that legitimately
decline to numericize (“The total energy consumption was reported in MWh”); we
counted these in a stratified sample as∼10 % of the shape-mismatch nulls, meaning
the L1 floor is a slight under-estimate of the true answer rate. This does not change
the Pareto frontier (the bias is approximately uniform across cells).
Cost proxy.
We usecontext tokens usedas the cost axis. This is the number of tokens in the
retrieved-chunk concatenation, not the full prompt (which adds a roughly constant
20

overhead of∼160–180 tokens for the question wrapper). Recomputing the frontier on
full prompt tokens leaves the Pareto set unchanged.
Refusal-pattern false positives.
The strict detector flags any response matching the 20-pattern refusal regex used for
Layer 1. A response such as “Total employees: 1,000 (2022 figures not specified for
region X)” is technically flagged as null even though it provides a valid extraction. In
a stratified sample of 200 strict-null responses we found such false positives at<2%.
The Layer-4 taxonomy lets a practitioner inspect theother refusalbucket directly
if the share grows.
No reference-answer accuracy benchmark.
The full-context multi-model audit in§6.6 provides evidence-grounded diagnostics,
not human labels or exhaustive report review. A reference-answer dataset for the
corpus does not exist at scale, so we cannot estimate accuracy, the rank correlation
between completeness and accuracy, or Layer 3 precision/recall. The audit itself sam-
ples only proxy-positive Layer 3 cases and cannot validate negative disclosures. We
therefore study completenessas a selection signal, not as a substitute for an accuracy
benchmark.
Full sweep.
All 16 cells in the retrieval grid are now complete and reported in this paper. The
Pareto frontier and recommendation reflect the full grid.
9 Conclusion
We argue that, for extractive RAG pipelines in industry domains where reference
answers are unavailable at scale—such as European corporate sustainability reports—a
reference-free, multi-layer formulation of data completeness is a more honest selection
signal than the single “answer / no-answer” rate that dominates current practice. We
define four layers: a strict response-level null detector with a response-shape check
(L1), a JSON field-fill rate (L2), disclosure-conditional completeness computed from
cross-configuration majority agreement (L3), and a seven-class refusal taxonomy (L4).
We sweep a 4×4 retrieval grid over chunk size and top-kwith a fixed Qwen3-8B
generator on a stratified subset of 300 sustainability reports and 29 questions; all 16
cells complete, for 139,200 queries. The results identify ten-cell Pareto frontiers under
both L1 and L3, with a practical knee at chunk 1024/top-k40 (70.5 % Comp strict,
94.6 % Comp cond). A 45-case full-context, multi-model audit finds substantial factual-
answer and Layer-3-proxy disagreements, reinforcing that these completeness measures
are comparative signals rather than accuracy estimates. The L4 taxonomy further
attributes 6–10 % of responses across the grid toshape mismatches, an error mode
invisible to a naive literal-NA-only detector, and 6–21 % to JSON-of-NAs (partial-
extraction failures rather than refusals).
Future work has three natural directions: (i) run a Stage-B ablation that toggles
BGE-reranker-v2-m3 at fixed retrieval top-k, and a separate ablation that varies chunk
21

overlap factorially rather than proportionally; (ii) validate the L3 disclosure flag on a
small (50–100 pair) human-annotated subset to estimate its true precision and recall,
which would tighten the reference-free recall story considerably; and (iii) scale the
sweep to the full 14,389-document corpus and the complete 59-question KPI catalog.
Acknowledgments.This work was carried out using on-premise compute resources
at the host institution.
Statements and Declarations
Funding
No external funding was reported for this work.
Competing interests
The authors have no competing interests to declare.
Data availability
The code, prompts, 300-report Markdown corpus, completed sweep outputs, and
full-context audit materials supporting this study are available in the public reposi-
tory https://github.com/motazsaad/sesg retrieval param sweep-paper. The underly-
ing sustainability reports remain subject to their original public-access and reuse
terms.
Ethics approval
Not applicable. This study did not involve human participants, human data, or
animals.
References
[1] Asai A, Wu Z, Wang Y, et al (2024) Self-RAG: Learning to retrieve, gener-
ate, and critique through self-reflection. In: International Conference on Learning
Representations
[2] Es S, James J, Espinosa Anke L, et al (2024) RAGAs: Automated evaluation
of retrieval augmented generation. In: Proceedings of the 18th Conference of
the European Chapter of the Association for Computational Linguistics: Sys-
tem Demonstrations. Association for Computational Linguistics, pp 150–158,
https://doi.org/10.18653/v1/2024.eacl-demo.16, URL https://aclanthology.org/
2024.eacl-demo.16/
[3] Gentile I, Saad M, Kazemi K, et al (2026) Vision–language augmentation
of sustainability-report corpora for RAG-based ESG extraction. Preprintsorg
https://doi.org/10.20944/preprints202609.1870.v1, URL https://www.preprints.
22

org/manuscript/202609.1870, preprint, not peer reviewed; corpus-representation
axis; Step3-VL-10B chart/table recovery in Markdown
[4] IBM Research (2024) Docling: Document understanding for AI pipelines. https:
//github.com/docling-project/docling, accessed 2026-05-19
[5] Islam P, Kannappan A, Kiela D, et al (2023) Financebench: A new benchmark
for financial question answering. arXiv preprint arXiv:231111944
[6] Kazemi K (2026) ESG RAG Reference-Free Evaluation. URL https://github.
com/kiannakazemi/esg-rag-reference-free-evaluation, gitHub repository; accessed
2026-10-02
[7] Kwon W, Li Z, Zhuang S, et al (2023) Efficient memory management for
large language model serving with PagedAttention. In: Proceedings of the ACM
Symposium on Operating Systems Principles, pp 611–626
[8] Lewis P, Perez E, Piktus A, et al (2020) Retrieval-augmented generation for
knowledge-intensive NLP tasks. In: Advances in Neural Information Processing
Systems, pp 9459–9474
[9] Rau D, D´ ejean H, Chirkova N, et al (2024) BERGEN: A benchmarking library
for retrieval-augmented generation. In: Findings of the Association for Compu-
tational Linguistics: EMNLP 2024. Association for Computational Linguistics,
pp 7640–7663, https://doi.org/10.18653/v1/2024.findings-emnlp.449, URL https:
//aclanthology.org/2024.findings-emnlp.449/
[10] Ru D, Qiu L, Hu X, et al (2024) Ragchecker: A fine-grained framework for
diagnosing retrieval-augmented generation. arXiv preprint arXiv:240808067
[11] Saad M, Borrelli A, Gentile I, et al (2026) Empirical evaluation of open-
source large language models for retrieval-augmented generation in ESG
domain. arXiv preprint arXiv:260915242 https://doi.org/10.48550/arXiv.2609.
15242, URL https://arxiv.org/abs/2609.15242, preprint, not peer reviewed; seven
generators; 498-report corpus
[12] Saad M, Cret` ı V, Gentile I, et al (2026) Benchmarking embedding models
for ESG data. arXiv preprint arXiv:260915434 https://doi.org/10.48550/arXiv.
2609.15434, URL https://arxiv.org/abs/2609.15434, preprint, not peer reviewed;
benchmarks fourteen embedding models for ESG retrieval and RAG
[13] Schmoll J, Jatowt A (2025) Automated analysis of sustainability reports: Using
large language models for the extraction and prediction of EU taxonomy-
compliant KPIs. arXiv preprint arXiv:251224289 Cite key retained for manuscript
compatibility; documents the “paradox of context” in zero-shot Taxonomy
extraction
23

[14] Weaviate B.V. (2024) Weaviate: Open-source vector database. https://weaviate.
io/, v4 embedded mode with HNSW index
[15] Yang A, Li A, Yang B, et al (2025) Qwen3 technical report. arXiv preprint
arXiv:250509388 https://doi.org/10.48550/arXiv.2505.09388, URL https://arxiv.
org/abs/2505.09388, qwen3-8B generator and Qwen3-Embedding-4B retriever
[16] Zou Y, Shi M, Chen Z, et al (2025) ESGReveal: An LLM-based approach for
extracting structured data from ESG reports. Journal of Cleaner Production
489:144572. https://doi.org/10.1016/j.jclepro.2024.144572, URL https://doi.org/
10.1016/j.jclepro.2024.144572
A KPI catalog
Table 7 lists the 29 KPIs in the stratified question set used by the sweep. Each row
gives the GRI reference, the metric name, the ESG category, the content-presentation
tag, and the expected response data type. Per-KPI prompts follow the fixed generation
wrapper in§3 and the response contract indicated in the table (free text, single numeric
or Y/N value, or JSON schema).
24

Table 7The 29 KPIs used in the sweep, sorted by GRI reference. “Type” is
the expected response data type used by the Layer-1 shape check; “Form”
marks JSON-schema responses (⋄) versus single-value responses (—).
GRI ref. Metric Category Presentation Type Form
GRI 2-1 Legal name of the organization Gov Narrative Text —
GRI 2-3 Sustainability reporting period and fre-
quencyGov Narrative Text —
GRI 2-7 Total number of employees Social Table num —
GRI 2-9 Governance structure (committees,
model, oversight)Gov Mixed Text⋄
GRI 201-
1Direct economic value generated (rev-
enues)Gov Table num⋄
GRI 204-
1Local procurement percentage Gov Mixed num —
GRI 205-
1Operations assessed for corruption risk Gov Narrative num —
GRI 207-
1Tax strategy availability Gov Narrative Y/N⋄
GRI 301-
1Non-renewable materials used Cross-cut. Table num⋄
GRI 302-
1(b)Renewable fuel consumption Env Table num⋄
GRI 302-
1(c)(i)Electricity consumption Env Table num⋄
GRI 304-
1Operational sites in / adjacent to pro-
tected areasEnv Narrative Y/N⋄
GRI 305-
1Scope-1 GHG emissions Env Table num⋄
GRI 305-
2Scope-2 GHG emissions (location- and
market-based)Env Table num⋄
GRI 305-
3Scope-3 GHG emissions Env Table num⋄
GRI 305-
7Air pollutant emissions (NOx, SOx,
POP, VOC, HAP, PM)Env Table num⋄
GRI 401-
1New employee hires by age / gender /
regionSocial Table num⋄
GRI 403-
9Work-related fatalities Social Table num⋄
GRI 404-
1Average training hours by gender Social Table num⋄
GRI 405-
1Percentage of women in governance bod-
iesSocial Table num —
GRI 405-
1Percentage of employees per category by
genderSocial Table num⋄
GRI 406-
1Discrimination incidents Social Table num⋄
GRI 408-
1Child-labor risk locations / suppliers Social Table Text⋄
GRI 409-
1Forced / compulsory labor risk locations Social Table Text⋄
GRI 410-
1Security personnel trained in human-
rights policiesSocial Table num —
GRI 411-
1Indigenous-peoples’ rights violations Social Table num —
GRI 413-
1Local-community development pro-
gramsSocial Table num⋄
GRI 417-
1Safe-use labeling Social Narrative Y/N —
GRI 418-
1Substantiated customer-privacy com-
plaintsSocial Table Y/N —
25