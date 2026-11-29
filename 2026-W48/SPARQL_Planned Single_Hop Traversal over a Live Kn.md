# SPARQL-Planned Single-Hop Traversal over a Live Knowledge Graph for Multi-Hop Question Answering

**Authors**: Priyesh Vakharia, Masud Moshtaghi, Pratyay Banerjee, Nicholas Jedema, Amita Misra, Ankit Chadha

**Published**: 2026-11-24 01:24:00

**PDF URL**: [https://arxiv.org/pdf/2611.31771v1](https://arxiv.org/pdf/2611.31771v1)

## Abstract
Semantic retrieval struggles with multi-hop question answering on both recall and precision: gold passages are buried among distractors that degrade the reader's answer, and retrieving them requires reasoning over the query rather than matching it. GraphRAG techniques expand semantic retrieval by connecting passages to graph nodes and performing one or more hops of expansion after initial retrieval. This improves recall, but multi-hop expansion becomes expensive and brings additional noise into the retrieved set. We break this tradeoff by \emph{interleaving} dense retrieval with knowledge-graph traversal for complex multi-hop questions. Dense retrieval locates the first relevant regions of the search space at good recall, while traversal of a pre-existing external KG (Wikidata) restores precision and improves recall by confirming retrieved passages against a reasoning path through the KG. To keep traversal both question-adaptive and reliable, we have an LLM plan it as code generation task for graph traversal in SPARQL format but \emph{parse rather than execute} the query. On full 1{,}000-question splits under a shared corpus and reader, and with a single configuration applied identically to every dataset, we reach \textbf{62.5 / 75.1} EM/F1 on HotpotQA, \textbf{73.5 / 81.0} on 2WikiMultiHopQA, and \textbf{37.1 / 50.0} on MuSiQue, ahead of reproduced HippoRAG2, T\textsuperscript{2}RAG, and IRCoT on all three benchmarks. A second, token-matched setting stays ahead of T\textsuperscript{2}RAG on HotpotQA and 2Wiki while spending roughly its per-query budget. Executing the generated SPARQL instead of parsing it costs up to 11.4 EM, mostly because raw queries return empty results, not because of syntax errors.

## Full Text


<!-- PDF content starts -->

SPARQL-Planned Single-Hop Traversal over a
Live Knowledge Graph for Multi-Hop Question Answering
Priyesh Vakharia Masud Moshtaghi Pratyay Banerjee
Nicholas Jedema Amita Misra Ankit Chadha
Amazon
{priyvak, mmasud, pratyay, jedem, misrami, ankitrc}@amazon.com
Abstract
Semantic retrieval struggles with multi-hop
question answering on both recall and preci-
sion: gold passages are buried among distrac-
tors that degrade the reader’s answer, and re-
trieving them requires reasoning over the query
rather than matching it. GraphRAG techniques
expand semantic retrieval by connecting pas-
sages to graph nodes and performing one or
more hops of expansion after initial retrieval.
This improves recall, but multi-hop expansion
becomes expensive and brings additional noise
into the retrieved set. We break this tradeoff
byinterleavingdense retrieval with knowledge-
graph traversal for complex multi-hop ques-
tions. Dense retrieval locates the first relevant
regions of the search space at good recall, while
traversal of a pre-existing external KG (Wiki-
data) restores precision and improves recall by
confirming retrieved passages against a reason-
ing path through the KG. To keep traversal
both question-adaptive and reliable, we have an
LLM plan it as code generation task for graph
traversal in SPARQL format butparse rather
than executethe query. On full 1,000-question
splits under a shared corpus and reader, and
with a single configuration applied identically
to every dataset, we reach62.5 / 75.1EM/F1 on
HotpotQA,73.5 / 81.0on 2WikiMultiHopQA,
and37.1 / 50.0on MuSiQue, ahead of repro-
duced HippoRAG2, T2RAG, and IRCoT on all
three benchmarks. A second, token-matched
setting stays ahead of T2RAG on HotpotQA
and 2Wiki while spending roughly its per-query
budget. Executing the generated SPARQL in-
stead of parsing it costs up to 11.4 EM, mostly
because raw queries return empty results, not
because of syntax errors.
1 Introduction
Retrieval-Augmented Generation (RAG) (Lewis
et al., 2021) grounds large language models
(LLMs) in factual, up-to-date knowledge by sup-
plementing parametric memory with retrieved doc-
uments (Karpukhin et al., 2020) (Gao et al., 2023).Standard RAG treats retrieval as a function of the
query alone: the system encodes the question,
searches a passage index, and returns the top- k
results by vector similarity. For simple factoid
questions this suffices, but for multi-hop reasoning,
vector similarity over the original query misses doc-
uments that are essential yet semantically distant
from the surface question. Thesebridgingdocu-
ments can be discovered by reasoning about entity
relationships.
A natural fix is to widen the net, but dense re-
trieval buys recall at a steep precision cost: on
HotpotQA (Yang et al., 2018) the top-10 dense
passages reach 80% recall at only 32% precision
(Section 5), forcing the reader to reason over a con-
text that is mostly distractors. Raising kdilutes
precision further; lowering it drops gold.
Graph-augmented retrieval (GraphRAG) (Peng
et al., 2024) pursues this structure, but the dominant
paradigm builds a graphfrom the target corpus: an
LLM extracts entity–relation triplets from every
passage (Edge et al., 2024; Guo et al., 2024). These
triplets are fragmented and noisy, limiting the multi-
hop reasoning they are meant to support (Kim et al.,
2026), and the extraction is expensive construction
cost (Li and Qin, 2026), which make the approach
more suitable for closed-domain,i.e., finance, sport.
We instead traverse apre-existing externalKG,
Wikidata, whose structure is already dense and
extraction-free. Prior external-KG methods, how-
ever, traverse it with fixed, query-independent
heuristics (Wu et al., 2025; Zhu et al., 2025) rather
than adapting the traversal to each question.
Our key idea is tointerleavethe two retriev-
ers in a query-refinement loop so each supplies
what the other lacks. Dense retrieval seeds entities
and keeps recall high, and graph traversal confirms
which seeds lie on the reasoning path and fetches
the bridging passages dense retrieval missed, restor-
ing precision (on HotpotQA, from 32% to 81% pre-
cision at better recall). This interleaving, rather
arXiv:2611.31771v1  [cs.CL]  24 Nov 2026

than either component alone, breaks the tradeoff.
On the full 1,000-question evaluation splits of
three multi-hop benchmarks, with a shared corpus,
retriever, and reader across all systems, our ap-
proach outperforms strong reproduced baselines on
all three, with the largest margins where Wikidata
coverage is strongest. Our contributions are:
•Interleaving dense retrieval with KG
traversalthrough a batch resolution and
query-refinement loop, so dense recall and
KG precision reinforce each other.
•Parse-don’t-execute traversal, the enabling
mechanism: the LLM plans traversal by writ-
ing SPARQL, but rather than run the query,
which mostly returns empty results on mis-
linked identifiers, label mismatches, or over-
constrained patterns (syntax errors and time-
outs are rare), we parse it into tuples and ex-
ecute anchored single-hop lookups. A con-
trolled ablation shows that executing the raw
query instead costs up to 11.4 EM (§6.2).
•A controlled n=1000 studyagainst repro-
duced HippoRAG2, T2RAG, and IRCoT un-
der an identical corpus/retriever/reader/LLM,
with component ablations and a cost–accuracy
frontier: matched to T2RAG’s per-query to-
ken budget we remain more accurate on Hot-
potQA and 2Wiki.
•Two operating points along a cost–accuracy
frontier, both applied identically to every
dataset: anunboundedsetting that pairs
a lower resolver bar with a full, commit-
oriented reader context for maximum accu-
racy, and aboundedsetting whose token-
reduction levers match T2RAG’s per-query
budget while remaining more accurate than
T2RAG on HotpotQA and 2Wiki.
We use LLM-generated SPARQL as the plan-
ning medium because LLMs reason and plan more
reliably through structured outputs such as code.
SPARQL and Wikidata schemas are well repre-
sented in typical pretraining corpora, so the model
already knows how to express a textual query as
a well-formed graph pattern. Building on this in-
tuition, our method improves both answer qual-
ity and retrieval quality across all three datasets
relative to the baselines, reaching 62.5, 73.5, and
37.1 EM on HotpotQA, 2WikiMultiHopQA, andMuSiQue—ahead of HippoRAG2, T2RAG, and
IRCoT on every split.
2 Related Work
Corpus-constructed graphs.Microsoft’s
GraphRAG (Edge et al., 2024) builds a graph from
the target corpus by extracting entity–relation
triplets with an LLM, then clusters them into
communities and generates hierarchical summaries.
LightRAG (Guo et al., 2024) similarly constructs
an entity graph and performs dual-level retrieval,
while RAPTOR (Sarthi et al., 2024) recursively
clusters and summarizes passages into a retrieval
tree and KGP (Wang et al., 2024) builds a
document graph an LLM agent then traverses.
Because LLM-generated triplets are fragmented
and sparsely connected, TH-RAG (Kim et al.,
2026) organizes them into a topic hierarchy to
improve connectivity, and DualGraphRAG (Li
and Qin, 2026) retrieves both local triples and
shortest paths while cutting construction time by
an order of magnitude. All of these require an
expensive per-corpus build and apply uniform
traversal regardless of the query.
Iterative retrieval for multi-hop QA.A sepa-
rate line interleaves retrieval with reasoning with-
out any graph. MDR (Xiong et al., 2021) performs
iterative dense retrieval, re-encoding the query with
each retrieved passage to fetch the next hop; IRCoT
(Trivedi et al., 2023) alternates chain-of-thought
steps with retrieval, Self-Ask (Press et al., 2023) de-
composes a question into follow-up sub-questions,
and FLARE (Jiang et al., 2023b) triggers retrieval
whenever the generator is uncertain. Our query-
refinement loop is in this spirit, but the rewritten
query is grounded in structured facts recovered
from the KG rather than generated free-form, and it
drives graph traversal as well as dense retrieval. On
the KG side, GNN-RAG (Mavromatis and Karypis,
2024) instead trains a graph neural network to re-
trieve reasoning subgraphs, whereas our traversal
is training-free.
Agentic and reasoning-augmented GraphRAG.
A parallel line integrates LLM reasoning more
tightly with structure. Youtu-GraphRAG (Dong
et al., 2025) adds hierarchical community detection
in an agentic framework; Zarrinkia et al. (2026) use
SPARQL-based chain-of-thought prompting with
graph-walk compression. T2RAG (Gong et al.,
2025) avoids explicit traversal, decomposing ques-

tions into search triples resolved iteratively against
a proposition index. These improve accuracy but
pay multiple LLM calls per query for traversal or
triple resolution.
External-KG augmentation and traversal rea-
soning.KG-Infused RAG (Wu et al., 2025) and
KG2RAG (Zhu et al., 2025) expand retrieval us-
ing a pre-existing KG such as Wikidata, avoiding
extraction cost and noise, but apply fixed-radius
or fixed-parameter spreading activation, and KAP-
ING (Baek et al., 2023) simply prepends retrieved
triples to the prompt without traversal. Think-on-
Graph (Sun et al., 2023) and its text-augmented
successor ToG-2 (Ma et al., 2024) treat the KG
as an environment for LLM-guided beam search;
RoG (Luo et al., 2024) first plans relation paths on
the KG and then retrieves along them; StructGPT
(Jiang et al., 2023a) gives the LLM tool calls to read
structured data iteratively; GraphFlow (Yu et al.,
2026) trains a GFlowNet for trajectory sampling;
ARK (Polonuer et al., 2026) is a tool-using agent
balancing breadth and depth. These either apply
uniform budgets, require graph-specific training,
or incur full LLM inference at every traversal step.
We share their use of a pre-existing KG but differ
inhowwe plan the traversal. ToG and RoG al-
ready achieve question-specific, execution-failure-
free traversal, but at a cost: ToG invokes the LLM
at every hop to pick the next relation, and RoG fine-
tunes a dedicated relation-path planner. Methods
that instead have an LLM emit executable SPARQL
inherit its failure modes (hallucinated identifiers,
syntax errors, timeouts, empty results); the closest,
the concurrent MARS (Srivastava et al., 2026), like-
wise performs adaptive multi-hop KGQA without
fine-tuning butgenerates and executesSPARQL
and so remains exposed to them. Our distinction is
to treat generated SPARQL as aplan rather than
an executable artifact: a single planning call emits
SPARQL that we parse into anchored single-hop
lookups, interleaved with dense retrieval, with no
per-step LLM inference, no execution risk, and no
traversal-specific training. We are thus not the first
to reach failure-free question-specific traversal, but
the first to reach it by parsing rather than executing
generated SPARQL over a live external KG.
3 Method
3.1 Task Formulation
Given a multi-hop question q, a corpus of pas-
sages P={p 1, . . . , p n}each with a title ti, and aknowledge graph K(Wikidata) whose entities cor-
respond to passage titles, the goal is to retrieve the
gold supporting passages Gq⊂P and generate an
answer from their text. Benchmarks annotate each
question with 2–4 gold passages whose titles are en-
tities on the reasoning chain. The reader generates
the final answer conditionedonlyon passage text.
The KG is used purely for retrieval guidance, so
that answers remain grounded in natural-language
evidence rather than raw triples.
3.2 Overview
Figure 1 shows the pipeline as a three-agent loop.
Dense retrieval seeds entities from the question and
keeps recall high. A batch resolution agent reads
the seed passages, extracts the facts on the reason-
ing path, and rewrites the question with resolved
entities filled in. A plan agent expresses the next
traversal as SPARQL, which we parse (rather than
execute) into single-hop lookups against Wikidata;
discovered bridge entities are title-matched to cor-
pus passages and routed back through the resolver,
which either confirms passages or emits a sharper
refined query that re-seeds dense retrieval. The
loop repeats until the resolver judges the question
answerable, no progress is made, or a maximum-
iteration budget is reached, after which a reader
answers from the confirmed passages. Dense re-
trieval and KG traversal thus feed each other: re-
trieved text supplies the named entities the plan
agent anchors on, and KG facts sharpen the query
that dense retrieval acts on.
3.3 SPARQL as a Traversal Plan
The core mechanism separates traversalreasoning
fromexecution. Aplan agentis prompted with the
question, the facts resolved so far, the information
still needed, the properties already confirmed to
exist on known entities, and a list of dead ends. It
emits one or more SPARQL queries. Rather than
executing them, we parse each query into a set of
traversal steps
(ei, ri, di), d i∈ {out,in},
where eiis an entity label, ria Wikidata property,
anddithe traversal direction. The parser recog-
nizes label anchors ( ?x rdfs:label "Name"@en ),
direct QID anchors ( wd:Q42 wdt:P69 ?u ), and
incoming patterns ( ?w wdt:P57 wd:Q25191 );
it discards type constraints ( P31/P279 ) and
SERVICE /FILTER blocks, detects and drops place-
holder QIDs the model invents when it does not

Resolve & refine
confirm on-path passages,
extract facts, rewrite query
Dense retrieval
seed & re-seed
candidate passagesPlan (KG traversal)
write SPARQL →
parse, not execute
→single-hop Wikidata lookupsQuestionReader Answer
seed passagesstill needed
bridge entities, refined queryanswerable
Figure 1: The interleaved pipeline as a three-agent loop.Dense retrievalseeds candidate passages from the question;
theresolverconfirms which lie on the reasoning path, extracts facts, and states what is still needed; theplan agent
turns that into SPARQL which weparse, not executeinto anchored single-hop Wikidata lookups, whose discovered
bridge entities sharpen a refined query that re-seeds dense retrieval. The loop repeats until the resolver judges the
question answerable, after which thereaderanswers from the confirmed passages.
know a real ID, and chains dependent hops via a
$RESULT reference when one hop’s output feeds
the next.
Each extracted step is executed as an anchored
single-hop query, wd:QID wdt:r i?vor its reverse,
preceded by resolving eito a QID through the
entity-search API. Because each query binds a con-
crete entity and contains a single triple pattern, it
returns instantly and never times out. This buys the
LLM’s reasoning aboutwhichrelationships mat-
ter while making execution robust: syntax errors,
timeouts, and query-complexity failures are struc-
turally impossible. After each traversal weprobe
the discovered entities for their available proper-
ties and feed this list back to the plan agent, which
corrects property-selection errors (e.g., confusing
P570“date of death” withP20“place of death”).
3.4 Batch Resolution and Query Refinement
Theresolution agentis the bridge between text
and graph. Given the question, the facts resolved
so far, and a set of candidate passages, it decides
in asingle LLM callwhich passages lie on the
reasoning path, extracts a fact from each, states
what is still needed, and rewrites the question with
all resolved entities filled in.
The refined query is the engine of the feedback
loop. When KG traversal discovers a bridge entity
(e.g., that a painter died in Venice), the resolver
folds it into a sharper query that dense retrieval can
act on, surfacing the specific passage that the orig-
inal query could not distinguish from same-titled
distractors. Symmetrically, retrieved passages sup-
ply the named entities the plan agent anchors its
next SPARQL on.
Unbounded vs. bounded setting. We expose arelevance baron the resolver as a knob along a cost–
accuracy frontier, giving two operating points that
we apply identically to every dataset. Thebounded
setting confirms only passages on the direct reason-
ing path, maximizing precision at low token cost.
Theunboundedsetting makes two changes: (i)
the resolver confirms any passage that helps with
the final answeror any intermediate hop, trading
precision for recall, and (ii) similar to HippoRAG2
(Gutiérrez et al., 2025), the reader is always given
a full set of reader-top- kpassages (confirmed first,
backfilled by reranking the seen pool) under a com-
mit prompt that requires a best-guess answer rather
than abstaining. Deep multi-hop questions leave
the bounded resolver with too few confirmed pas-
sages and lead the reader to refuse when a hop is
only partially supported; the unbounded setting sup-
plies more complete evidence and converts those
abstentions into answers, at higher per-query cost
(Section 6).
3.5 Seeding, KG Title-Matching, andn-gram
Matching
Three deterministic mechanisms feed the resolver.
(i)Dense seeding: Contriever-msmarco retrieves
the top-kpassages for the (refined) query. (ii)KG
title-matching: when SPARQL traverses an en-
tityX,Xand any discovered bridge entity are
matched by normalized title against the corpus, re-
covering gold passages that dense retrieval never
surfaced. (iii)Question n-gram matching: con-
tiguous 5 →2-word n-grams of the question are
matched against corpus titles, catching exact entity
names that dense retrieval misses (“Billy Elliot”,
“B Boy”) at zero LLM cost. All three route through
the resolver, so its relevance filter preserves preci-

HotpotQA 2WikiMultiHopQA MuSiQue
MethodEM F1 EM F1 EM F1
DPR-only†48.0 58.3 32.0 34.9 13.0 18.8
LightRAG§0.0 1.3 0.0 5.4 0.0 0.8
HippoRAG2 53.5 66.6 35.2 40.8 28.6 40.4
T2RAG 48.4 61.0 55.2 63.3 26.6 37.7
IRCoT 57.7 70.5 53.1 60.5 26.4 38.8
Ours (bounded)‡57.2 69.8 67.7 75.1 27.3 36.1
Ours (unbounded)62.5 75.1 73.5 81.0 37.1 50.0
Table 1: Answer quality (EM / F1) on full 1,000-question splits. Shared corpus, retriever, reader, and LLM (Qwen3-
32B). We report our method at two operating points, appliedidenticallyto all three datasets:Ours (unbounded)
uses a lower resolver relevance bar with a full commit-oriented reader context, whileOurs (bounded)‡applies the
token-reduction levers of §6.3 tuned to T2RAG’s per-query budget ( ≈3.2K tokens). Neither setting is tuned per
dataset.§LightRAG emits verbose multi-paragraph answers by design (it targets LLM-judge evaluation, not exact
match), which score near-zero under EM even when factually correct. We report its native output for consistency
with prior work (Gutiérrez et al., 2025; Kim et al., 2026); its retrieval quality (Table 2) is the format-independent
comparison. There is a 3% margin of error for this sample size for the reported numbers on the benchmarks
sion.
3.6 Answer Generation
The reader receives the top- kconfirmed passages
(reranked by the refined query) plus the resolved
facts, and produces a concise answer via chain-of-
thought prompting. If the resolver already emitted
a complete answer at its stop decision, that answer
is used directly.
4 Experimental Setup
Datasets.We evaluate on three multi-hop QA
benchmarks: HotpotQA (Yang et al., 2018) (9,811-
passage corpus), 2WikiMultiHopQA (Ho et al.,
2020) (6,119 passages), and MuSiQue (Trivedi
et al., 2022) (11,656 passages). For each we use
the 1,000-question evaluation split and its retrieval
corpus released by HippoRAG (Gutiérrez et al.,
2024) and subsequently adopted by HippoRAG2
(Gutiérrez et al., 2025) and T2RAG (Gong et al.,
2025); using the same splits and corpora keeps
our numbers directly comparable to that line of
work. HotpotQA is predominantly 2-hop; 2Wiki
mixes comparison and compositional 2-hop ques-
tions; MuSiQue contains 2–4-hop compositional
questions and is the hardest.
Baselines.Along with LightRAG, we repro-
duce three other strong GraphRAG systems, Hip-
poRAG2 (Gutiérrez et al., 2025) and T2RAG (Gong
et al., 2025), and the iterative retrieve-and-reason
baseline IRCoT (Trivedi et al., 2023), under iden-tical conditions (same corpus, retriever, reader
LLM, and question set), so that comparisons are
controlled rather than cross-paper. IRCoT is the
canonical graph-free multi-hop baseline in this pro-
tocol: it interleaves chain-of-thought steps with
dense retrieval but applies no confirmation filter,
which lets us isolate the contribution of KG-guided
confirmation. We stress that these arematched-
harnessreproductions, not the baselines’ published
configurations: HippoRAG2’s leading numbers
use NV-Embed-v2 embeddings with a GPT-4o-
mini reader, whereas here every system shares
Contriever-msmarco and Qwen3-32B to enable a
fair comparison between systems using the same
backbone. This design isolates the traversal method
from retriever and reader strength; a portion of
the 2Wiki gap in particular is an abstention effect
rather than retrieval quality, which we quantify in
Section 6.
Implementation.All systems use Qwen3-32B
(Yang et al., 2025) as the LLM and Contriever-
msmarco (Izacard et al., 2022) with a FAISS
flat index as the dense retriever. We report our
method at two operating points, each appliediden-
ticallyto all three datasets:Ours (unbounded)
usesmax_iterations= 3 , temperature 0.0, DPR
top-k= 10 , reader top- k= 5 , the lower re-
solver relevance bar, and a commit-oriented reader
with the full passage context;Ours (bounded)
adds the token-reduction levers of §6.3 (slim
schema/plan/resolve prompts, early-stop on the ini-

tial dense pool, DPR top- k=5, reader top- k=3,
max_iterations= 1 , direct-path-only resolver)
to reach roughly T2RAG’s per-query token budget.
Metrics.We report answer Exact Match (EM)
and token-level F1, and, for retrieval, supporting-
passage recall, precision, and F1.
5 Results
5.1 Main Results
Our system is the best on all three splits.
Under theunboundedsetting, applied identically
to all three datasets, our method reaches 62.5 EM
on HotpotQA (exceeding HippoRAG2 by +9.0 ,
T2RAG by +14.1 , and IRCoT by +4.8 ), 73.5 EM
on 2Wiki, and 37.1 EM / 50.0 F1 on MuSiQue,
ahead of HippoRAG2 (28.6 / 40.4), T2RAG (26.6
/ 37.7), and IRCoT (26.4 / 38.8). IRCoT, the
strongest baseline on HotpotQA at 57.7 EM, il-
lustrates the ceiling of graph-free iterative retrieval,
which we exceed on every split. Feeding the same
reader from dense retrieval alone (DPR-only) trails
our full system by 14–42 EM per dataset, confirm-
ing that the KG-guided retrieval set, not the reader,
drives the gains.
Ours (bounded)tightens the token-reduction
levers of §6.3 until per-query cost matches
T2RAG’s budget. Even so it stays ahead of T2RAG
on HotpotQA (57.2 vs. 48.4) and 2Wiki (67.7
vs. 55.2), i.e. both cheaper and more accurate.
MuSiQue is the exception: its deep-hop ques-
tions are the least compressible, so EM under the
bounded budget falls to 27.3.
5.2 Retrieval Quality
Table 2 contrasts our supporting-passage retrieval
with dense retrieval alone. Dense retrieval attains
decent recall but very low precision: some gold
passages are present but drowned in distractors.
Adding KG traversal converts this into a high-
precision retrieval set athigherrecall on HotpotQA
and 2Wiki, a roughly 2.5–3×precision gain that di-
rectly explains the answer-quality gains in Table 1.
On MuSiQue, recall reaches 68.0 at 55.6 preci-
sion, the strongest retrieval numbers of any system,
though a large share of questions still land in partial
recall, reflecting the difficulty of its deeper com-
positional chains (Section 6). LightRAG’s corpus-
constructed graph retrieves least effectively of all
systems (43.2/67.9/34.8 recall), with the HotpotQA
and MuSiQue shortfalls traced to its hybrid re-
triever returning empty results on roughly 40% ofshort factoid questions (keyword extraction yields
no low-level keywords, so no local context is re-
trieved).
6 Analysis
6.1 Component Ablations
Table 3 isolates the two retrieval mechanisms.
Dense retrieval alone (DPR-only) gives high recall
but low precision and weak answers; SPARQL-
only traversal is precise but recall-limited to what
KG title/ n-gram matching anchors; interleaving
the two (our full system) is strongest on every
dataset. The two are complementary rather than
redundant: on entity-named 2Wiki, SPARQL-only
alone already reaches 69.6 EM, above every base-
line, whereas HotpotQA and MuSiQue—whose
entities are less often exact title matches—depend
heavily on dense seeding ( +22 and+20 EM from
adding it).
Unbounded vs. bounded.The unbounded set-
ting pairs a lower-bar resolver with a full commit-
oriented reader context; the bounded setting adds
token-reduction levers to reach T2RAG’s per-query
budget. The gap between them concentrates on
questions with longer or partially-supported chains,
where the tighter-budget resolver confirms too few
passages and the reader is left to abstain. MuSiQue
is the clearest case: the unbounded setting reaches
37.1 EM / 50.0 F1 (Table 1), against 27.3 / 36.1 for
bounded. HotpotQA and 2Wiki, whose reasoning
is shallower and whose retrieval is easier, are less
sensitive, and the bounded setting stays within a
few EM of unbounded on both. This is a knob
along a cost–accuracy frontier, not a per-dataset
choice: both settings use the same configuration
across every benchmark.
6.2 Parse vs. Execute
To isolate the contribution of parsing, we replace
it with direct execution: the raw SPARQL emit-
ted by the plan agent is sent verbatim to the Wiki-
data endpoint, and its bindings are title-matched
to corpus passages exactly as the parsed lookups
are. Backbone, prompts, corpus, retriever, re-
solver, and reader are unchanged; property probing
(§3.3) is disabled when executing, since it oper-
ates on parsed steps. We run the comparison at the
bounded operating point, which is both where we
compare against T2RAG at matched budget and
where the mechanism is exposed: with a single
planning round and a five-passage dense pool, a

HotpotQA 2WikiMultiHopQA MuSiQue
MethodR P F1 R P F1 R P F1
DPR-only 80.3 32.1 45.9 66.5 31.0 41.5 57.0 34.1 41.1
LightRAG 43.2 5.4 9.4 67.9 10.8 18.1 34.8 4.8 8.2
HippoRAG2 86.2 – – 66.7 – – 60.1 – –
T2RAG 79.8 31.7 45.1 82.0 35.0 48.0 63.6 32.5 41.3
IRCoT∗89.9 21.7 35.0 83.8 22.9 35.4 65.9 18.3 28.2
Ours (bounded) 79.885.880.9 87.2 91.488.0 48.063.752.2
Ours (unbounded) 91.680.7 83.6 96.491.3 92.4 68.055.6 57.6
Table 2: Supporting-passage retrieval quality (recall / precision / F1) at n=1000 . KG traversal converts dense
retrieval’s low-precision pool into a high-precision retrieval set at better recall (a ∼2.5–3×precision gain on
HotpotQA and 2Wiki).Ours (bounded)preserves this high-precision retrieval at T2RAG’s token budget on
HotpotQA and 2Wiki (2Wiki precision even rises to 91.4); on MuSiQue the tighter budget lowers recall to 48.0.
HippoRAG2 uses top- kretrieval and reports recall@5 only (no precision).∗IRCoT accumulates passages over its
interleaved retrieve-and-reason steps. Its high recall comes at very low precision, since it retrieves a fresh top- kper
reasoning step without a confirmation filter.
Dataset Variant EM AnsF1 R
HotpotQADPR-only 48.0 58.3 80.3
SPARQL-only 40.2 49.8 54.0
DPR+SPARQL62.5 75.1 91.6
2WikiDPR-only 32.0 34.9 66.5
SPARQL-only 69.6 76.0 85.7
DPR+SPARQL73.5 81.0 96.4
MuSiQueDPR-only 13.0 18.8 57.0
SPARQL-only 17.2 26.6 34.4
DPR+SPARQL37.1 50.0 68.0
Table 3: Component ablation at n=1000 (DPR-only at
n=100 ). EM / answer-F1 / supporting-passage recall.
DPR+SPARQL is our full system at the unbounded op-
erating point. Dense seeding and KG traversal are com-
plementary: SPARQL-only already suffices on entity-
named 2Wiki (69.6 EM, beating every baseline), while
HotpotQA and MuSiQue rely heavily on dense seeding
(+22 and+20 EM), and combining the two is best on
all three.
failed KG query cannot be rescued by re-planning
or by a large dense pool.
Table 4 shows that executing the raw query is
never better, and on 2Wiki it costs 11.4 EM and
8.9 recall points. This erases most of our bounded
margin over T2RAG (67.7 vs. 55.2 becomes 56.3
vs. 55.2). The size of the gap tracks how much each
dataset depends on the KG rather than how hard
it is: 2Wiki, whose questions are largely answer-
able from Wikidata relations, loses the most; on
HotpotQA dense retrieval already does most of the
work and the gap is negligible ( −0.3 ); MuSiQue,
whose entities Wikidata covers less well, falls inEM R
DatasetParse Execute Parse Execute
HotpotQA57.256.979.877.9
2Wiki67.756.387.278.3
MuSiQue27.324.848.045.9
Table 4: Parsing vs. executing the generated SPARQL at
the bounded operating point ( n=1000 ; all else identical).
Parseis Ours (bounded) from Table 1.
between (−2.5).
The outcomes of the executed queries explain
why. Almost every raw query is well-formed: syn-
tax errors account for only 0.3–2.4% of queries and
timeouts for at most 1.1%. Yet 58–77% return no
bindings, because the query anchors on a halluci-
nated or mislinked identifier, matches a label string
that does not exist verbatim (e.g., rdfs:label
"X"@en with the wrong surface form), or chains
constraints that no entity satisfies jointly. These are
semantic failures rather than coding failures, so a
stronger code-generation backbone would shrink
the small syntax slice but not the dominant empty-
result slice. Parsing sidesteps both: it keeps the
model’s choice of entities and relations, resolves la-
bel anchors through entity search rather than exact
label match, drops placeholder identifiers, and re-
places the joint pattern with independent anchored
single-hop lookups that degrade gracefully when
one hop fails. At the unbounded operating point
the same comparison yields smaller but consis-
tent gaps ( −1.6 /−3.6 /−0.9 EM on HotpotQA /

2Wiki / MuSiQue), as re-planning across iterations
and a larger dense pool recover many of the failed
queries; there the mechanism improves accuracy
but is not the only safeguard.
6.3 Computational Efficiency: Tokens and
LLM Calls
We measure computational cost along two axes:
the one-timecorpus graph constructionpaid before
any query, and the recurringquery-timecost per
question. All figures use exact token accounting
on 2Wiki with the shared Qwen3-32B model; we
run each method with a fresh LLM cache over the
prebuilt corpus index so that every call is a real
API call whose prompt/completion token usage is
recorded. Query time and construction figures are
for the 2Wiki corpus.
Construction cost.GraphRAG, LightRAG, Hip-
poRAG2, and T2RAG all run an LLM over the
entire corpus to extract entities, relations, or Ope-
nIE propositions before any query can be answered,
a cost that scales with corpus size and must be re-
paid whenever the corpus changes. HippoRAG2’s
OpenIE pass costs 8.1M tokens over 12,238 calls
(≈2 per passage); T2RAG reuses the identical ex-
traction, and LightRAG’s entity/relation extraction
plus community summarization costs an estimated
33.8M tokens (Table 5, left). Our method incurs
no such per-corpus pass because it reuses Wikidata,
whose graph already exists. This is not free in an
absolute sense, since Wikidata represents a large,
ongoing human and institutional curation effort, but
that cost is borne once, externally, and amortized
across all users and tasks, rather than re-paid by
each system on each corpus. The tradeoff is one of
applicability rather than pure savings: where a cu-
rated KG covers the domain (as Wikidata does for
the entity-centric questions in these benchmarks),
our approach avoids the extraction step entirely; in
a domain with no suitable existing KG, one would
first have to be built or extracted, and the corpus-
graph methods’ construction cost would apply to
us too. Table 5 therefore reports construction cost
as theper-corpus LLM pass a method must run
itself, which is zero for ours on these benchmarks.
Query-time cost.At query time (Table 5, right)
HippoRAG2 is cheapest at 1,437 tokens over a
single reader call, with T2RAG next at 3,218 tokens
over 3.3 calls. Our full system uses 6,763 tokens
over 4.6 calls: the DPR-seed, batch-resolution, and
SPARQL-traversal loop. LightRAG is the mostCorpus Constr. Query-time
Method graph tokens tok/q calls/q
DPR-only No 0 1,228 1.0
HippoRAG2 Yes 8.1M 1,437 1.0
T2RAG Yes 8.1M 3,218 3.3
IRCoT No 0 3,390 2.4
LightRAG Yes 33.8M 10,122 3.0
Ours (bounded) No 0 3,082 3.6
Ours (unbounded) No 0 6,763 4.6
Table 5: Computational cost on 2Wiki (Qwen3-32B).
Construction tokensis the one-time LLM pass over
the 6,119-passage corpus (entity/relation/OpenIE ex-
traction) required before querying; it scales with cor-
pus size and must be redone when the corpus changes.
Query-timetokens and calls are per question. T2RAG
reuses HippoRAG2’s OpenIE extraction (same construc-
tion cost); LightRAG’s construction is estimated by to-
kenizing its response cache. Ours and DPR-only run
no per-corpus construction pass on these benchmarks,
reusing a pre-existing KG / dense index; where no suit-
able KG exists, one would have to be built (§6.3).Ours
(bounded)applies the token-reduction levers to reach
T2RAG’s query-time budget.
expensive per query (10,122 tokens).1The per-
query cost of our system is not fixed: the token-
reduction levers of this section trade traversal depth
and prompt verbosity for tokens.Ours (bounded)
tightens them until per-query cost reaches 3,082
tokens over 3.6 calls, matching T2RAG’s budget,
while, as Table 1 shows, still exceeding T2RAG in
answer quality on HotpotQA and 2Wiki. At equal
query-time budget our method is more accurate,
and it can spend more to gain further accuracy
when budget allows.
6.4 Why We Beat the Baselines
Part of our 2Wiki margin is arefusalgap, which
we quantify rather than leave implicit. Scoring ev-
ery system’s answers with a refusal detector (“not
mentioned”, “cannot be determined”, and similar),
HippoRAG2 abstains on34.3%of 2Wiki questions
atn=1000 , against0.2%for our unbounded and
7.2%for our bounded setting. Since 2Wiki an-
swers are short structured entities and dates, an ab-
stention is a guaranteed miss, so a system that com-
mits is advantaged independently of retrieval qual-
ity. This confound does not account for the whole
gap: even restricted to the questions HippoRAG2
1LightRAG’s figure includes an additional context-only
pass we issue to recover retrieved passage titles for the recall
metric; its native answer cost is lower. We report the measured
upper bound.

does answer, its exact match is 53.6, still well
below our 73.5 (unbounded) and 67.7 (bounded)
over all 1,000, so a margin of +19.9 (unbounded)
and+14.1 (bounded) survives after neutralizing re-
fusals. The remaining difference reflects genuinely
better retrieval together with a lower abstention
rate that is itself a product of the interleaved de-
sign: the resolver supplies confirmable evidence
and the reader is prompted to commit. When re-
trieval succeeds (recall = 100% ), our reader usu-
ally answers correctly; the residual losses on Hot-
potQA and 2Wiki are overwhelmingly reader-side
rather than retrieval-side (75–84% of their errors oc-
cur despite perfect recall; Appendix D), so on those
datasets answer generation, not retrieval, is the ceil-
ing. MuSiQue inverts this—roughly two-thirds of
its errors are retrieval-limited, and its deeper com-
positional chains are where the resolver’s relevance
bar and the reader’s commit policy matter most:
the unbounded setting lifts EM to 37.1 and F1 to
50.0, ahead of all three baselines.
7 Conclusion
We showed that a live external knowledge graph
can be traversed effectively for multi-hop retrieval
without building a corpus graph, by having an
LLM plan traversal as SPARQL and thenpars-
ing rather than executingit into reliable single-
hop lookups. Interleaved with dense seeding and
a batch query-refinement loop, this outperforms
strong reproduced graph-based baselines on all
three benchmarks under matched conditions, at
lower LLM cost and, when a curated KG already
covers the domain, without the per-corpus graph-
construction pass those baselines require. A single
configuration, applied identically to every dataset,
wins throughout; on the hardest split, MuSiQue, it
reaches 37.1 EM, ahead of all three baselines, and
a token-matched bounded setting stays ahead of
T2RAG on HotpotQA and 2Wiki while spending
roughly its per-query budget.
8 Limitations
Our approach depends on the availability and cov-
erage of an external knowledge graph. We avoid a
per-corpus construction pass by reusing Wikidata,
but this shifts rather than eliminates the cost: Wiki-
data itself is the product of large-scale curation,
and in a domain not covered by an existing KG
a graph would first have to be built or extracted,
at which point the construction cost of the corpus-graph baselines would apply to us as well. Even
where a KG exists, entities absent from it cannot
be traversed, which bounds recall on niche-entity
questions. The method targets benchmarks whose
passage titles align with KG entity labels; corpora
without such alignment would require an entity-
linking step we do not evaluate.
The approach also needs a named entity to an-
chor traversal on. A query with no such entity (e.g.,
“who has won the most Grand Slams?”) reduces the
contribution of the KG. Most information-seeking
queries are entity-bearing, however: over 70% of
web-search queries contain a named entity (Kas-
turia et al., 2022), and Wikidata covers such entities
broadly, so the only added cost is entity linking,
with no per-corpus graph to build. On our bench-
marks, roughly 7–11% of questions per dataset
contain no named entity (by NER); for these, dense
retrieval provides robustness. For a specialized cor-
pus that Wikidata does not cover (e.g., QA over
financial reports), a graph would have to be con-
structed at a cost similar to T2RAG’s, removing our
offline efficiency advantage, although we would ex-
pect the accuracy benefits of interleaving to carry
over.
MuSiQue remains our hardest split even at the
unbounded operating point (37.1 EM): its deepest
questions require composing three or four hops,
and the plan agent cannot always anchor a first
hop whose start entity is described relative to a
prior hop rather than named. All experiments use a
single reader LLM (Qwen3-32B); we did not study
sensitivity to reader choice.
9 Ethical Considerations
We used a smaller model on these academic bench-
marks to show the validity of our approach and to
reduce the impact on the environment. Through-
out the development of this work, generative AI
systems were employed for language refinement
and code test case generation. All core research
contributions, experimental design, and analysis
are the result of human intellectual effort.
References
Jinheon Baek, Alham Fikri Aji, and Amir Saffari. 2023.
Knowledge-augmented language model prompting
for zero-shot knowledge graph question answering.
InProceedings of the 1st Workshop on Natural
Language Reasoning and Structured Explanations
(NLRSE), pages 78–106.

Junnan Dong, Siyu An, Yifei Yu, Qian-Wen Zhang,
Linhao Luo, Xiao Huang, Yunsheng Wu, Di Yin,
and Xing Sun. 2025. Youtu-graphrag: Vertically
unified agents for graph retrieval-augmented complex
reasoning.arXiv preprint arXiv:2508.19855.
Darren Edge, Ha Trinh, Newman Cheng, Joshua
Bradley, Alex Chao, Apurva Mody, Steven Truitt,
Dasha Metropolitansky, Robert Osazuwa Ness, and
Jonathan Larson. 2024. From local to global: A
graph rag approach to query-focused summarization.
arXiv preprint arXiv:2404.16130.
Yunfan Gao, Yun Xiong, Xinyu Gao, Kangxiang Jia,
Jinliu Pan, Yuxi Bi, Yi Dai, Jiawei Sun, Meng Wang,
and Haofen Wang. 2023. Retrieval-augmented gen-
eration for large language models: A survey.arXiv
preprint arXiv:2312.10997.
Shengbo Gong, Xianfeng Tang, Qi He, Carl Yang,
et al. 2025. Beyond chunks and graphs: Retrieval-
augmented generation through triplet-driven thinking.
arXiv preprint arXiv:2508.02435.
Zirui Guo, Lianghao Xia, Yanhua Yu, Tu Ao, and
Chao Huang. 2024. Lightrag: Simple and fast
retrieval-augmented generation.arXiv preprint
arXiv:2410.05779.
Bernal J Gutiérrez, Yiheng Shu, Yu Gu, Michihiro Ya-
sunaga, and Yu Su. 2024. Hipporag: Neurobiologi-
cally inspired long-term memory for large language
models.Advances in neural information processing
systems, 37:59532–59569.
Bernal Jiménez Gutiérrez, Yiheng Shu, Weijian Qi,
Sizhe Zhou, and Yu Su. 2025. From rag to memory:
Non-parametric continual learning for large language
models.arXiv preprint arXiv:2502.14802.
Xanh Ho, Anh-Khoa Duong Nguyen, Saku Sugawara,
and Akiko Aizawa. 2020. Constructing a multi-hop
qa dataset for comprehensive evaluation of reasoning
steps. InProceedings of the 28th International Con-
ference on Computational Linguistics, pages 6609–
6625.
Gautier Izacard, Mathilde Caron, Lucas Hosseini, Se-
bastian Riedel, Piotr Bojanowski, Armand Joulin,
and Edouard Grave. 2022. Unsupervised dense infor-
mation retrieval with contrastive learning.Preprint,
arXiv:2112.09118.
Jinhao Jiang, Kun Zhou, Zican Dong, Keming Ye, Xin
Zhao, and Ji-Rong Wen. 2023a. Structgpt: A gen-
eral framework for large language model to reason
over structured data. InProceedings of the 2023 con-
ference on empirical methods in natural language
processing, pages 9237–9251.
Zhengbao Jiang, Frank F Xu, Luyu Gao, Zhiqing Sun,
Qian Liu, Jane Dwivedi-Yu, Yiming Yang, Jamie
Callan, and Graham Neubig. 2023b. Active retrieval
augmented generation. InProceedings of the 2023
conference on empirical methods in natural language
processing, pages 7969–7992.Vladimir Karpukhin, Barlas Oguz, Sewon Min, Patrick
Lewis, Ledell Wu, Sergey Edunov, Danqi Chen, and
Wen-tau Yih. 2020. Dense passage retrieval for open-
domain question answering. InProceedings of the
2020 conference on empirical methods in natural
language processing (EMNLP), pages 6769–6781.
Vaibhav Kasturia, Marcel Gohsen, and Matthias Hagen.
2022. Query interpretations from entity-linked seg-
mentations. InProceedings of the Fifteenth ACM
International Conference on Web Search and Data
Mining, pages 449–457.
JungHyoun Kim, Soohyeong Kim, Seok Jun Hwang,
Jeonghyeon Park, and Yong Suk Choi. 2026. Th-rag:
Topic-based hierarchical knowledge graphs for ro-
bust multi-hop reasoning in graph-based rag systems.
InProceedings of the 64th Annual Meeting of the
Association for Computational Linguistics (Volume
1: Long Papers), pages 37508–37531.
Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio
Petroni, Vladimir Karpukhin, Naman Goyal, Hein-
rich Küttler, Mike Lewis, Wen tau Yih, Tim Rock-
täschel, Sebastian Riedel, and Douwe Kiela. 2021.
Retrieval-augmented generation for knowledge-
intensive nlp tasks.Preprint, arXiv:2005.11401.
Mengqi Li and Rufu Qin. 2026. Dualgraphrag: A dual-
view graph-enhanced retrieval-augmented generation
framework for reliable and efficient question answer-
ing.Applied Sciences, 16(5):2221.
Linhao Luo, Yuan-Fang Li, Reza Haffari, and Shirui
Pan. 2024. Reasoning on graphs: Faithful and inter-
pretable large language model reasoning. InInter-
national Conference on Learning Representations,
volume 2024, pages 14400–14423.
Shengjie Ma, Chengjin Xu, Xuhui Jiang, Muzhi Li,
Huaren Qu, Cehao Yang, Jiaxin Mao, and Jian Guo.
2024. Think-on-graph 2.0: Deep and faithful large
language model reasoning with knowledge-guided
retrieval augmented generation.arXiv preprint
arXiv:2407.10805.
Costas Mavromatis and George Karypis. 2024. Gnn-
rag: Graph neural retrieval for large language model
reasoning.arXiv preprint arXiv:2405.20139.
Boci Peng, Yun Zhu, Yongchao Liu, Xiaohe Bo,
Haizhou Shi, Chuntao Hong, Yan Zhang, and Siliang
Tang. 2024. Graph retrieval-augmented generation:
A survey.Preprint, arXiv:2408.08921.
Joaquín Polonuer, Lucas Vittor, Iñaki Arango, Ayush
Noori, David A Clifton, Luciano Del Corro, and
Marinka Zitnik. 2026. Autonomous knowledge
graph exploration with adaptive breadth-depth re-
trieval.arXiv preprint arXiv:2601.13969.
Ofir Press, Muru Zhang, Sewon Min, Ludwig Schmidt,
Noah A Smith, and Mike Lewis. 2023. Measuring
and narrowing the compositionality gap in language
models. InFindings of the Association for Computa-
tional Linguistics: EMNLP 2023, pages 5687–5711.

Parth Sarthi, Salman Abdullah, Aditi Tuli, Shubh
Khanna, Anna Goldie, and Christopher Manning.
2024. Raptor: Recursive abstractive processing for
tree-organized retrieval. InInternational Conference
on Learning Representations, volume 2024, pages
32628–32649.
Nikit Srivastava, Daniel V ollmers, René Speck, Niko-
laos Karalis, Hamada M. Zahera, and Axel-Cyrille
Ngonga Ngomo. 2026. Mars: Multi-hop adap-
tive retrieval and sparql generation for knowl-
edge graph question answering.arXiv preprint
arXiv:2607.14561.
Jiashuo Sun, Chengjin Xu, Lumingyuan Tang, Saizhuo
Wang, Chen Lin, Yeyun Gong, Lionel Ni, Heung-
Yeung Shum, and Jian Guo. 2023. Think-on-graph:
Deep and responsible reasoning of large language
model on knowledge graph. InThe Twelfth Interna-
tional Conference on Learning Representations.
Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot,
and Ashish Sabharwal. 2022. Musique: Multi-
hop questions via single-hop question composition.
Transactions of the Association for Computational
Linguistics, 10:539–554.
Harsh Trivedi, Niranjan Balasubramanian, Tushar
Khot, and Ashish Sabharwal. 2023. Interleav-
ing retrieval with chain-of-thought reasoning for
knowledge-intensive multi-step questions.Preprint,
arXiv:2212.10509.
Yu Wang, Nedim Lipka, Ryan A Rossi, Alexa Siu, Ruiyi
Zhang, and Tyler Derr. 2024. Knowledge graph
prompting for multi-document question answering.
InProceedings of the AAAI conference on artificial
intelligence, volume 38, pages 19206–19214.
Dingjun Wu, Yukun Yan, Zhenghao Liu, Zhiyuan Liu,
and Maosong Sun. 2025. Kg-infused rag: Augment-
ing corpus-based rag with external knowledge graphs.
arXiv preprint arXiv:2506.09542.
Wenhan Xiong, Xiang Lorraine Li, Srinivasan Iyer,
Jingfei Du, Patrick Lewis, William Yang Wang,
Yashar Mehdad, Wen-tau Yih, Sebastian Riedel,
Douwe Kiela, and Barlas O ˘guz. 2021. Answer-
ing complex open-domain questions with multi-hop
dense retrieval. InInternational Conference on
Learning Representations (ICLR).
An Yang, Anfeng Li, Baosong Yang, Beichen Zhang,
Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao,
Chengen Huang, Chenxu Lv, Chujie Zheng, Day-
iheng Liu, Fan Zhou, Fei Huang, Feng Hu, Hao
Ge, Haoran Wei, Huan Lin, Jialong Tang, and 41
others. 2025. Qwen3 technical report.Preprint,
arXiv:2505.09388.
Zhilin Yang, Peng Qi, Saizheng Zhang, Yoshua Bengio,
William Cohen, Ruslan Salakhutdinov, and Christo-
pher D Manning. 2018. Hotpotqa: A dataset for
diverse, explainable multi-hop question answering.
InProceedings of the 2018 conference on empiri-
cal methods in natural language processing, pages
2369–2380.Junchi Yu, Yujie Liu, Jindong Gu, Philip Torr, and
Dongzhan Zhou. 2026. Can knowledge-graph-based
retrieval augmented generation really retrieve what
you need?Advances in Neural Information Process-
ing Systems, 38:95653–95682.
Yasaman Zarrinkia, Venkatesh Srinivasan, and Alex
Thomo. 2026. The reasoning bottleneck in graph-
rag: Structured prompting and context compression
for multi-hop qa.Preprint, arXiv:2603.14045.
Xiangrong Zhu, Yuexiang Xie, Yi Liu, Yaliang Li, and
Wei Hu. 2025. Knowledge graph-guided retrieval
augmented generation. InProceedings of the 2025
Conference of the Nations of the Americas Chap-
ter of the Association for Computational Linguistics:
Human Language Technologies (Volume 1: Long Pa-
pers), pages 8912–8924.
A Prompts
We reproduce the prompts used by each agent ver-
batim. All are single-shot instructions to Qwen3-
32B at temperature 0;{. . . } denotes runtime
substitution.
A.1 Plan Agent
The plan agent is prompted with a system mes-
sage (task framing + a retrieved Wikidata property
schema + one worked example) followed by a per-
iteration user message carrying the running state.
The system message opens:
You are an expert in Wikidata and SPARQL.
Your task: generate SPARQL queries
that express what graph traversal
paths to explore. . . The SPARQL you
generate will NOT be executed directly.
Instead, it will be parsed to extract
(entity, property, direction) traversal
tuples. So: focus on expressing the
RIGHT entities and properties; use
rdfs:label "Name"@en to anchor to named
entities; use wdt:PXX for properties;
keep queries simple and clear — they’re
a communication format, not executable
code.
An agentic suffix casts it as a fact-discovery loop:
You receive: the question; facts already
resolved; what information is still
needed; available properties on known
entities (from probing); dead ends
(properties that returned nothing — DO
NOT repeat these). CRITICAL RULES:
ALWAYS anchor queries to SPECIFIC named
entities. NEVER query abstract classes.
Focus on finding the MISSING information.
Use CONFIRMED properties from the probed
list. DO NOT repeat dead ends.
The per-iteration user message fills {question} ,
{resolved_info} , {still_needed} ,
{probed_properties}, and{dead_ends}.

A.2 Resolution Agent
The resolver judges a whole candidate passage
set in one call. The precision-oriented (bounded)
prompt instructs:
You are given several candidate passages
at once. For EACH passage, decide
whether it contains facts DIRECTLY on
the reasoning path to the answer. . .
CRITICAL — Be STRICT about relevance:
ONLY mark a passage relevant if it
contains facts on the direct reasoning
path. A passage about a different
person/event/place with a similar name
is NOT relevant. Generic/definitional
passages are NOT relevant.
It emits a fixed format ( RELEVANT ,FACTS ,
STILL_NEEDED ,REFINED_QUERY ,STOP ,ANSWER ).
The recall-oriented (unbounded) prompt keeps the
same output format but replaces the strictness block
with an inclusive one:
This is a MULTI-HOP question. . . BE
INCLUSIVE about relevance: mark a
passage relevant if it helps with the
FINAL answer OR with ANY intermediate
hop. . . When in doubt, INCLUDE the
passage. Missing a bridge passage breaks
the chain. Only exclude passages clearly
about a DIFFERENT entity that merely
shares a similar name.
A.3 Reader
The default reader reasons step-by-step and emits
a short span (“ Thought: . . .Answer: ”), with three
few-shot examples (a bridge, a comparison, and a
yes/no question). The unbounded setting swaps in
acommitvariant that forbids abstention:
ALWAYS commit to a concrete answer. Even
if the passages are incomplete or the
answer requires combining facts across
passages and your own knowledge, give
your single best guess. NEVER answer
"unknown", "not stated", "insufficient
information", or "cannot be determined".
These are always wrong.
B SPARQL Parser
The parser converts a generated SPARQL query
into an ordered list of traversal steps (ei, ri, di)
without ever executing it. It applies the following
rules to each query:
1.Strip non-traversal blocks. SERVICE
wikibase:label ,FILTER , andFILTER NOT
EXISTS blocks are removed — they affect for-
matting/execution but carry no traversal edge.2.Label anchors. ?x rdfs:label "Name"@en
binds variable ?xto a named entity; the name
is later resolved to a QID via the entity-search
API.
3.Direct QID anchors. wd:Q42 wdt:P69 ?u
yields anoutgoingstep fromQ42alongP69.
4.Incoming patterns. ?w wdt:P57 wd:Q25191
yields anincomingstep into Q25191 along
P57.
5.Discard type constraints.Triples with
P31(instance of) or P279 (subclass of) are
dropped; they constrain types rather than tra-
verse.
6.Drop invented placeholders.Round-number
QIDs (e.g. wd:Q12345 ) the model emits when
it does not know a real ID carry no label hint
and are skipped.
7.Chain dependent hops.When one hop’s out-
put variable feeds the next ( ?v1 wdt:P1 ?v2
. ?v2 wdt:P2 ?v3 ), the second step is an-
chored to a $RESULT reference so it executes
against the first hop’s resolved entity.
Each surviving step runs as an anchored single-hop
query (wd:QID wdt:r i?vor its reverse), which
binds a concrete entity and a single triple pattern
and therefore cannot time out or raise a query-
complexity error.
Worked example.For “Who directed the film
that Leonardo DiCaprio starred in about dreams?”
the plan agent emits:
# Find directors of films starring
Leonardo DiCaprio
SELECT ?director WHERE {
?actor rdfs:label "Leonardo
DiCaprio"@en .
FILTER NOT EXISTS { ?actor wdt:P31
wd:Q4167410 }
?film wdt:P161 ?actor .
?film wdt:P57 ?director .
SERVICE wikibase:label { . . . }
} LIMIT 50
The parser drops the FILTER andSERVICE lines,
binds?actor to “Leonardo DiCaprio,” and pro-
duces two steps: ( Leonardo DiCaprio ,P161 , in-
coming) — films with DiCaprio in the cast — then
($RESULT ,P57, outgoing) — their directors. Nei-
ther is executed as written SPARQL; both become
anchored single-hop lookups.

Dataset Wrong Reader Partial Zero
HotpotQA 375 283 (75%) 74 (19%) 18 (4%)
2Wiki 265 225 (84%) 39 (15%) 1 (0%)
MuSiQue 629 198 (31%) 375 (60%) 56 (9%)
Table 6: Wrong answers ( n=1000 , unbounded) buck-
eted by supporting-passage recall.Reader: perfect re-
call but wrong answer;Partial/Zero: retrieval-limited.
HotpotQA and 2Wiki errors are overwhelmingly reader-
side (the gold passages are retrieved), whereas MuSiQue
errors are dominated by retrieval—its deeper composi-
tional chains break before the evidence is assembled.
C MuSiQue Corpus De-duplication
The MuSiQue retrieval corpus released by Hip-
poRAG contains 11,656 passages stored as {title,
text} pairs with no passage identifier. 647 titles
are duplicated across 2,465 passages (homonyms,
e.g. 28 distinct passages titled “New York City”).
A naive corpus map keyed by title collapses these
duplicates and silently drops 1,818 passages, so
only 9,838 ever enter the index or reach the
reader; supporting-passage recall then becomes
title-level and optimistic. We key the corpus, in-
dex, and gold labels by a synthetic passage id
(title::hash(text) ) so that all 11,656 passages
are indexed and recall is measured at the passage
level. This matches how the graph-based baselines
(HippoRAG2, T2RAG) already ingest the corpus,
which chunk by content rather than title; the change
corrects our own ingestion rather than altering the
shared benchmark. Beyond honest measurement, it
materially helps answering: feeding the reader the
correct homonym passage rather than a collapsed
survivor raises MuSiQue EM from 29.4 to 37.1
(Appendix E gives a concrete case). HotpotQA
and 2Wiki corpora have unique titles and are unaf-
fected.
D Error Decomposition
To locate where each dataset’s remaining errors
come from, we bucket every wrong answer ( EM=
0) by supporting-passage recall:reader failures
(recall = 100% — the gold passages were retrieved
but the reader did not produce the exact answer),
partial retrieval( 0<recall<100% ), andzero
retrieval. Table 6 shows a sharp split by dataset.
On HotpotQA and 2Wiki, 75–84% of errors oc-
cur despiteperfectretrieval: the coupled retrieval
set already contains the gold passages, and the
residual loss is the reader emitting a near-miss
span rather than the exact gold string. Retrievalis effectively solved on these two, and answer gen-
eration is the ceiling. MuSiQue inverts this: only
31% of its errors are reader-side, while 69% are
retrieval-limited (partial or zero recall). Of the 629
MuSiQue errors, 247 producednoSPARQL facts
at all—the plan agent never anchored a traversal,
the described-entity failure mode of Appendix E—
confirming that MuSiQue’s bottleneck is assem-
bling the reasoning chain, not reading it.
E Qualitative Examples
A full trace (and why de-duplication matters).
Consider the MuSiQue question “How many times
did the plague occur in the city where the painter
of The Bacchanal of the Andrians died?” (gold
answer: 22). Dense seeding retrieves the paint-
ing’s passage, from which the resolver extracts
that Titian ( Q47551 ) painted it. The plan agent
writes SPARQL anchoring Titian and traversing
P20(place of death); the parser turns this into the
single-hop lookup Q47551→P20→Venice .
The resolver folds “died in Venice” into a refined
query, which re-seeds dense retrieval and surfaces
the plague-in-Venice passage. On the collapsed
corpus the reader receives the wrong “Black Death”
homonym text and answers “Once” (EM = 0); on
the de-duplicated corpus (Appendix C) it receives
the passage stating “plague occurred in Venice 22
times between 1361 and 1528” and answers “22”
(EM = 1). The same traversal succeeds either way
— what changes is whether the reader is handed the
correct passage text.
Property probing corrects relation choice.A
common plan-agent error is selecting a plausible
but wrong property, e.g. P570 (date of death) when
the question needs P20(place of death). After each
traversal we probe the discovered entity for its avail-
able properties and feed the list back to the plan
agent, which then re-issues the hop with the correct
relation — turning a dead end into a resolved fact
without a wasted iteration.
Failure 1: an entity described, not named.
For “What is the birthplace of the person after
whom São José dos Campos was named?” (gold:
Nazareth), the first hop’s start entity isdescribed
(“the person after whom Xwas named”) rather
than named. The plan agent has no label to an-
chor on, so it emits no traversable SPARQL: the
run ends at iteration 0 with zero SPARQL facts
and no confirmed passages, and the reader guesses

“Bethlehem.” This is the dominant MuSiQue failure
mode — the plan agent cannot anchor a hop whose
start entity is defined only relative to a later hop.
Failure 2: dense seeding anchors the wrong en-
tity.For “Who is the spouse of the actor that
plays Jarvis in the Avengers: Age of Ultron?” (gold:
Jennifer Connelly, spouse of Paul Bettany), dense
retrieval surfaces a Samuel L. Jackson / Nick Fury
passage instead of Paul Bettany / Jarvis. The re-
solver confirms the wrong actor, the traversal chain
is anchored on the wrong entity, and the answer col-
lapses to “Unknown.” Here the failure is upstream
of traversal: the seed itself is wrong, so no amount
of correct KG traversal recovers the gold path.