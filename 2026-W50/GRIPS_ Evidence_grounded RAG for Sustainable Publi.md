# GRIPS: Evidence-grounded RAG for Sustainable Public Procurement

**Authors**: Yingqiang Gao, Niklas Schmidt, Luca Rolshoven, Veton Matoshi, Jeremy Austin Jan, Matthias Stürmer, Gerold Schneider, Tilia Ellendorff

**Published**: 2026-12-09 10:33:34

**PDF URL**: [https://arxiv.org/pdf/2612.14742v1](https://arxiv.org/pdf/2612.14742v1)

## Abstract
Sustainable public procurement requires evidence-based sustainability criteria, yet drafting them remains manual, time-consuming, and difficult to standardize across groups of goods and services. We present GRIPS (Grounded Retrieval In Procurement Sustainability), an accessible retrieval-augmented generation framework that assists procurement experts in drafting criteria grounded in authoritative documents. GRIPS integrates hierarchical document ingestion, hybrid retrieval, cross-encoder re-ranking, and adaptive evidence verification. We compare eight generation strategies spanning direct in-context prompting, Chain-of-Thought reasoning, and Tree-of-Thought search, including retrieval-grounded planning tailored to hierarchical procurement criteria. We evaluate this framework through a case study using Swiss national sustainability recommendations. Our evaluation combines LLM-as-a-Judge with assessment by native German-speaking procurement researchers to measure evidence-grounding, completeness, diversity, and correctness. Across multiple groups of goods and services, direct in-context prompting outperforms more elaborate reasoning strategies, while the evidence-grounding retrieval pipeline substantially improves factual grounding and practical applicability. These findings offer a systematic study of accessible RAG for sustainable procurement and inform knowledge-intensive professional drafting.

## Full Text


<!-- PDF content starts -->

GRIPS: Evidence-grounded RAG for Sustainable Public Procurement
Yingqiang Gao
 Niklas Schmidt
 Luca Rolshoven
,
Veton Matoshi
Jeremy Austin Jan
 Matthias Stürmer
,
Gerold Schneider
 Tilia Ellendorff*
Linguistic Research Infrastructure, University of Zurich, Switzerland
Department of Informatics, University of Zurich, Switzerland
Institute for Public Sector Transformation, Bern University of Applied Sciences, Switzerland
Digital Sustainability Group, University of Bern, Switzerland
{first_name.last_name}@uzh.ch/bfh.ch/unibe.ch
Abstract
Sustainable public procurement requires
evidence-based sustainability criteria, yet draft-
ing them remains manual, time-consuming, and
difficult to standardize across groups of goods
and services. We present GRIPS (Grounded
RetrievalInProcurementSustainability), an
accessible retrieval-augmented generation
framework that assists procurement experts
in drafting criteria grounded in authoritative
documents. GRIPS integrates hierarchical
document ingestion, hybrid retrieval, cross-
encoder re-ranking, and adaptive evidence
verification. We compare eight generation
strategies spanning direct in-context prompting,
Chain-of-Thought reasoning, and Tree-of-
Thought search, including retrieval-grounded
planning tailored to hierarchical procurement
criteria. We evaluate this framework through a
case study using Swiss national sustainability
recommendations. Our evaluation combines
LLM-as-a-Judge with assessment by native
German-speaking procurement researchers to
measure evidence-grounding, completeness,
diversity, and correctness. Across multiple
groups of goods and services, direct in-context
prompting outperforms more elaborate reason-
ing strategies, while the evidence-grounding
retrieval pipeline substantially improves factual
grounding and practical applicability. These
findings offer a systematic study of accessible
RAG for sustainable procurement and inform
knowledge-intensive professional drafting.
Code and Data
1 Introduction
Public procurement requires contracting authorities
to translate regulations and sustainability guide-
lines into measurable sustainability requirements
that can then be integrated into Call for Tenders
*Corresponding author.Table 1: A schematic example sustainable procurement
criterion (SPC) catalog for the group of goods and ser-
vices (GGS)Food.
area of action
(AA)sustainable
procurement
criterion (SPC)ambition level (AL)
Basic Good Best
◦ ⋄ ⋆
Seasonal
productsSeasonal fruit and
vegetables≥75% ≥80% ≥90%
Fruit and
vegetables grown
without artificial
greenhouse
heating≥80% ≥90% 100%
Sustainable
sourcingCertified organic
food≥15% ≥25% ≥50%
Free-range
poultry and eggs≥80% ≥90% 100%
(CFTs; Andersson et al. (2025); Andhov et al.
(2025)). This process is largely manual, requir-
ing procurement experts to search across hetero-
geneous reference documents, including legisla-
tion, technical standards, ecolabel specifications,
and best-practice guidelines (Gao et al., 2026).
Moreover, there are specific requirements for each
group of goods and services (GGS). A GGS de-
notes a procurement category that bundles goods
and/or services with similar characteristics and sus-
tainability requirements, such asFood,Furniture,
orRoad Transport, etc. As the number of these
sources continues to expand due to new demands,
collecting and cataloging evidence-based sustain-
ability requirements has become increasingly time-
consuming and difficult to standardize across dif-
ferent GGSs (Matoshi et al., 2024; Rolshoven et al.,
2025).
As shown in Table 1, a viable cataloging strat-
egy is for each GGS to compile pertinent sustain-
ability requirements into spreadsheet-like catalogs
consisting of three main categories, namelyarea
1
arXiv:2612.14742v1  [cs.IR]  9 Dec 2026

of actions(AAs),sustainable procurement criteria
(SPCs) andambition level(AL). AnAAdenotes
a thematic sustainability field within a GGS that
groups related SPCs. A SPC is the formulation
of a concrete, verifiable sustainability requirement
that can be incorporated into a procurement proce-
dure. An AL specifies the degree of sustainability
performance required by a SPC, distinguishing be-
tweenBasic,Good, andBest, which represent pro-
gressively more demanding levels of performance.
Finally, each SPC can be associated with one or
more of the following sustainability dimensions:
economic,ecological, orsocial.
Recent advances in Large Language Models
(LLMs) enable models to iteratively retrieve, ver-
ify, plan, and refine intermediate results through
tool use (Sumers et al., 2023; Schick et al., 2023;
Wang et al., 2024). Although these workflows have
shown promise for reasoning and software engi-
neering, their effectiveness for retrieval-grounded
document authoring remains largely unexplored.
In particular, it is unclear how different reason-
ing paradigms influence generation quality under a
shared retrieval pipeline.
We present GRIPS (see Figure 1), an acces-
sible RAG framework for sustainable public pro-
curement. GRIPS integrates hierarchical docu-
ment ingestion, hybrid sparse-dense evidence re-
trieval, cross-encoder re-ranking, evidence verifi-
cation, and configurable generation strategies. Be-
yond the accessible framework, we compare eight
generation strategies for SPCs, thereby isolating
the impact of our proposed strategies on retrieval-
grounded generation. We evaluate GRIPS on a
curated corpus of Swiss and European procurement
documents across multiple procurement GGSs.
Generation quality is assessed using both an LLM-
as-a-Judge framework (Zheng et al., 2023) and hu-
man evaluation by procurement researchers, mea-
suring grounding, procurement specificity, com-
pleteness, diversity, and practical usefulness. Our
contributions are the following:
•We propose GRIPS, an accessible RAG frame-
work that unifies retrieval, generation, and verifi-
cation in one pipeline for drafting SPCs catalogs;
•We compare eight strategies for retrieval-
grounded SPCs generation, providing insights
into the trade-offs between in-context prompt-
ing, Chain-of-Thought reasoning, and Tree-of-
Thought planning;
•We develop an evaluation protocol combining
automatic and human assessment, providing amultidimensional analysis of system quality be-
yond conventional text-generation metrics;
•We demonstrate that an agentic retrieval pipeline
enables more effective knowledge-intensive doc-
ument drafting, suggesting a broader role for
agentic RAG beyond traditional question answer-
ing.
Using sustainable public procurement as a realis-
tic knowledge-intensive application, we study three
research questions:
RQ1.How does the choice of generation strategy
affect the quality of the resulting SPCs?
RQ2.Does drafting with GRIPS reduce the hu-
man effort as well as associated cost while main-
taining good performance?
RQ3.To what extent are the generated SPCs
grounded in their cited source documents, and what
types of unsupported content account for the re-
maining grounding errors?
2 Methodology
2.1 Document Ingestion
Following Gao et al. (2026), we use the same
dataset and extend it to 13 GGSs, comprising the
Swiss Toolbox for Sustainable Procurement1and
the European Commission’s Green Public Procure-
ment (EU-GPP) documents.2The ultimate task is
to generate a structured Excel spreadsheet compris-
ing AAs, SPCs, and ALs, to provide the procure-
ment officers with an actionable template of pos-
sible sustainable procurement criteria for a given
GGSs.
Our document ingestion pipeline transforms the
reference documents into structure-aware units for
hybrid retrieval. These documents frequently con-
tain nested headings, footnotes, lists, and tables
whose interpretation depends on their surrounding
document structure. We therefore use hierarchical
chunking rather than splitting documents solely by
pages, sentences, or fixed character windows.
We parse each document using Docling’s
HybridChunker (Auer et al., 2024), which com-
bines structural segmentation with a maximum
chunk size of 1,000 tokens. The parser preserves
the enclosing heading hierarchy for each chunk,
allowing passages with similar wording but differ-
ent functions, such as mandatory requirements and
1https://woeb.swiss/de/toolbox.
2https://ec.europa.eu/environment/gpp/
eu_gpp_criteria_en.htm.
2

Figure 1: System overview of GRIPS, an agentic retrieval-augmented generation system for generating and
evaluating sustainable procurement criteria across multiple public groups of goods and services.
non-binding examples, to remain distinguishable.
The resulting section heading is stored as metadata
and prepended to the text used for retrieval.
Each chunk is then embedded using the
pre-trained universal text embedder model
Qwen3-Embedding-8B (Zhang et al., 2025b)
and stored in an OpenSearch (OpenSearch
Contributors, 2026) index supporting both dense
semantic search and BM25 sparse retrieval. The
indexed record contains the raw text chunk, dense
embedding, source document, page number,
section heading, element type, document-relative
position, and a stable identifier derived from the
chunk text. For a structurally parsed text chunk d,
the embedding inputx dis defined as
xd={︄
Concat(H d,Td, td)ife d=table,
Concat(H d, td)otherwise,(1)
where tdis the chunk text, Hdis its enclosing sec-
tion heading, edis its element type, Tdis the table,
andConcat(·) denotes order-preserving textual con-
catenation.
As a fallback for documents that cannot be re-
liably processed by the structural parser, the com-
plete document PDF is transcribed into Markdown
by a long-context language model and divided into
overlapping 1,000-token windows. Both ingestion
paths produce the same indexed schema, allowing
the downstream retrieval and generation compo-
nents to operate independently of the document
parser.2.2 Context Retrieval
Given a user query qand its GGS, GRIPS retrieves
evidence from three parallel pools: 1) GGS-specific
reference documents, 2) cross-GGS guidance, and
optionally 3) user-uploaded documents. The sepa-
ration ensures that broadly applicable sustainabil-
ity requirements are not overshadowed by GGS-
specific material. Duplicate chunks appearing in
multiple pools are removed.
Each pool applies hybrid sparse–dense retrieval.
First, sparse retrieval using BM25 finds chunks
containing exact procurement terminology, such as
standards, ecolabels, and legal expressions. Then,
for dense retrieval, the query and document chunks
are encoded into vector representations eqanded.
Their semantic relevance is measured using cosine
similarity. We fuse their rankings using Reciprocal
Rank Fusion (RRF; Cormack et al. (2009)). For a
candidate chunkd, the fused ranking score is
sRRF(d) =∑︂
r∈{sparse,dense}1
kr+ rank r(d),(2)
where rank r(d)is the position of din ranking
r, and kris a ranking constant. This rank-based
formulation avoids manually calibrating heteroge-
neous lexical and vector similarity scores.
The candidates with the highest RRF ranks
are subsequently reranked using a cross-encoder.
Given the query–chunk pair (q, d) , we use a pre-
3

trained rerankerr θ3to assign a reranking score
srerank (q, d) =r θ(Concat([CLS], q,[SEP], d)),
(3)
where rθjointly encodes the query and chunk.
Each retrieval pool initially returns twice its final
evidence budget, after which the reranker retains
the top 35 GGS-specific chunks and the top 10
cross-GGS chunks. Finally, GRIPS applies an
evidence-sufficiency gate before generation. Let
Dqdenote the final retrieved evidence; we define
its aggregate retrieval confidence as
Confidence(q,D q) =1
|Dq|∑︂
d∈Dqsrerank (q, d).
(4)
IfConfidence(q,D q)falls below a configurable
threshold for hybrid search, an LLM-based verifier
assesses whether the retrieved evidence adequately
covers the requested procurement GGS and sustain-
ability dimensions. When the context is judged in-
sufficient, GRIPS invokes an external web-search
agent and adds the newly obtained evidence to a
transient, query-specific retrieval pool.
2.3 Grounded Generation
Given the retrieved evidence Dq, GRIPS generates
a structured catalog
Y={︂(︂
hi,{(p ij,aij)}mi
j=1)︂}︂n
i=1,(5)
where hi∈H denotes an AA, pij∈Pia SPC, and
aij= (aBasic
ij, aGood
ij, aBest
ij)(6)
its three ALs. Each AA may be associated with
multiple specifically grounded sustainable procure-
ment criteria. We compare eight strategies us-
ing three LLM reasoning approaches: two in-
context strategies (Brown et al., 2020), two Chain-
of-Thoughts (CoT) strategies, and four ToT strate-
gies. All strategies receive the same retrieved evi-
dence and produce the same output schema.
In-context generation.Thestandardstrategy
verifies evidence before generation. A coordina-
tor agent first constructs generation–evidence pairs
{(gℓ, dℓ)|d ℓ∈ D q}, which are checked against
their cited chunks. Web-derived generations ad-
ditionally undergo a validity check verifying that
their URLs resolve to reachable resources. Un-
supported generations are discarded, and retrieval
3cohere/rerank-4-prothrough OpenRouter API.is repeated with a rewritten query when insuffi-
cient4verified generations remain. The final cata-
log is produced in a single API call over the sur-
viving pairs. Thereducedstrategy reverses this
order: the model generates directly from the raw
retrieved chunks, after which each output genera-
tion is checked against its cited evidence and un-
supported generations are removed. The two vari-
ants therefore compare pre-generation and post-
generation grounding.
Chain-of-Thought generation.The CoT strate-
gies use the raw retrieved chunks and generate the
complete catalog in one API call, but prescribe
different traversal orders over the hierarchy. The
top-downstrategy follows
Dq→ {h i} → {p ij} → {a ij},(7)
first fixing the AAs and then deriving SPCs and
ALs beneath them. Thebottom-upstrategy follows
Dq→ {p ij} → {a ij} → {h i},(8)
letting the evidence-supported SPCs determine the
grouping for the areas of action. This comparison
tests whether the procurement taxonomy should
constrain generation from the outset or emerge
from the generated SPCs.
Tree-of-Thought generation.The ToT strate-
gies formulate catalog construction as search over
partial solutions (see Figure 3). For a state ct, the
generator agent proposeskcandidate successors
Ct+1=EXPAND πθ(ct,Dq, k),(9)
where EXPAND πθdenotes the candidate generation
conducted by the generator πθ, andCt+1is the set
of candidate successor states. Each candidate c∈
Ct+1extends the current catalog by one reasoning
unit, for example a candidate AA, a SPC under
an existing AA, or an AL triplet for a SPC. An
evaluator agent assigns each candidate a scores.
We propose several ToT search strategies. The
breadth-firststrategy performs canonical level-wise
beam search. It first samples and votes over candi-
date sets of AAs, then proposes and scores SPCs
for each retained AA, and finally generates multi-
ple AL triplets for each criterion and keeps the best.
Thebundledstrategy preserves the same topology
but scores all candidates for an AA jointly, reducing
4We set this hyperparameter to 3 or less for SPCs.
4

State and observation
State:observed scoresS ←[ ].Const:warm-up lengtht∗, multipliersλ es, λds, band-widthw, percentilep, ceiling constantU= 10.
Observe(s):append scorestoS.
Deep-Seek thresholdingθ ds
1:functionθ ds(·)
2:ifS=∅then
3:returnstatic_ds_fallback
4:end if
5:returnmin(︁
λds·mean(S), U)︁
▷Dev. 1: clamp to Ukeeps EX-
PLOITreachable
6:end functionEarly-Stop thresholdingθ es
1:functionθ es(·)
2:ifS=∅then
3:returnstatic_es_fallback
4:end if
5:if|S| ≤t∗then
6:raw←λ es·mean(S)
7:else
8:raw←PERCENTILE(S, p)
▷Dev. 2: useP 80instead ofmax(S)
9:end if
10:returnmin(︁
raw, θ ds(·)−w)︁
▷Dev. 3: enforce minimal gap ofw
11:end functionNode classification
1:functionCLASSIFY(s) – Eq. 10
2:ifs≥θ ds(·)then
3:returnEXPLOIT
4:else ifs≥θ es(·)then
5:returnEXPLORE
6:else
7:returnSTOP
8:end if
9:end function
Figure 2: Adaptive deep-seek and early-stop threshold tracker used by thedepth-firstTree-of-Thoughts (ToT)
strategy. Deviations from the original DPTS algorithm (Ding et al., 2025) are marked by▷.
Figure 3: Comparison of the ToT generation strategies.
the number of API calls. Thereversestrategy per-
forms bottom-up tree search: criteria are generated
underDq, their ALs are conditioned on their cited
evidence, and the AAs are recovered by semantic
clustering. Thedepth-firststrategy (see Figure 2)
processes the AAs sequentially and uses adaptive
pruning inspired by Dynamic Parallel Tree Search
(DPTS; Ding et al., 2025). Each criterion receives
a score s∈[1,10] and is classified using an early-
stop thresholdθ esand a deep-seek thresholdθ ds:
CLASSIFY(s) =⎧
⎪⎨
⎪⎩EXPLOIT, s≥θ ds,
EXPLORE, θ es≤s < θ ds,
STOP, s < θ es.
(10)
EXPLOITnodes receive several candidate ambition
triplets, EXPLOREnodes receive one triplet with at
most one additional deep-seek attempt, and STOP
nodes are discarded. Separate score histories are
maintained for the SPC and ALs, allowing their
thresholds to adapt independently as the traversalproceeds (see Algorithm 1 in Appendix D).
To stabilize adaptive pruning on integer-valued
evaluator scores, we replace the post-warm-up run-
ning maximum used in the original DPTS with the
80th percentile, enforce a minimum gap between
θesandθds, clamp the upper threshold U= 10 , and
limit deep seeking to one additional generation.
3 Evaluation
3.1 Automatic Evaluation
We evaluate the generated catalogs using an LLM-
as-a-Judge protocol (Zheng et al., 2023). Each gen-
erated SPC is scored independently on five dimen-
sions:factual correctness,completeness,verifiabil-
ity,formal quality, andsource grounding. Factual
correctness measures whether the SPC is appropri-
ate for sustainable public procurement in Switzer-
land and relevant to the target GGS. Completeness
assesses whether it specifies what is required, why
the requirement matters, and how compliance can
be demonstrated. Verifiability measures whether
the proposed evidence, such as certificates, reports,
or self-declarations, enables objective comparison
between bids. Formal quality captures professional
and formally appropriate wording. Source ground-
ing measures whether the substantive claims and
threshold values can be traced to the source chunks
cited by the generated row. Each dimension re-
ceives an score from 1 (unsatisfactory) to 5 (excel-
lent) together with a short justification. To reduce
leniency and mid-scale drift, the prompt includes
explicit anchors for all five scores and a calibra-
tion rule: when the judge identifies a substantive
defect, such as a missing verification procedure or
an unsupported requirement, it must assign a score
5

of at most 2. A score of 3 or higher is permitted
only when the criterion is practically usable despite
potential minor weaknesses.
SPC- and catalog-level scoring.We score each
generated catalog once, using one independent
judge call per SPC and one additional catalog-level
call for diversity assessment. The judge receives
the generated row and, in a separate context block,
the source chunks cited by that row. The source
block is used only for the grounding dimension;
the remaining dimensions are judged from the SPC
itself, preventing rich source context from inflating
the perceived quality of an otherwise weak formu-
lation. When no cited chunks are available, the
grounding score is recorded as missing rather than
treating potential citation failures as evidence of
incorrectness. SPC-level scores do not capture re-
dundancy among each other. We therefore add a
catalog-level diversity score on the same five-point
scale. The judge is shown the AA and SPC text
of every row and assesses whether the catalog cov-
ers distinct sustainability topics or repeatedly ex-
presses the same requirement. The score is capped
at 3 whenever the judge identifies concrete dupli-
cation. We compute the score as the average over
dimensions for each SPC.
Judge stability.We assess the stability of the
judge by evaluating one fixed catalog ten times. To
see how large these moves are, we take the mode
of each SPC, i.e., the value returned by most of
the ten runs, and count how far the individual runs
fall from it (see Figure 6 in Appendix E). Across
all dimensions and SPCs, roughly 76.0% of the
scores match the per-SPC consensus, 23.1% differ
by one point, and only 1.2% differ by more than
one point. Because the score distribution is con-
centrated near the upper end of the scale, we report
ordinally weighted Gwet’s AC2 as the primary reli-
ability coefficient (Gwet, 2008). The overall agree-
ment is 0.91 with a 95% confidence interval of
[0.89,0.94] , while the dimension-level coefficients
range from 0.88 to0.97. Although a Friedman test
(Friedman, 1937) detects a small run-specific le-
niency effect ( χ2= 41.5 ,p <0.001 ), the standard
deviation of the run-level means is only 0.11. We
therefore score each generated catalog once in the
main comparison.
Experimental protocol.We compare the eight
generation strategies (i.e., two in-context, two CoT,
four ToT) across 13 GGSs, i.e.,construction sites,building construction,civil engineering and infras-
tructure,lighting and electrical appliances,print-
ing services,food and catering,green spaces,IT
software,information and communication technol-
ogy,furniture,paper and stationery,road trans-
port, andelectricity. For each GGS, every strategy
produces one catalog, yielding a complete block
design in which strategies are treatments and GGSs
are blocks. All agents use a Gemini Flash model,5
while judging is performed by the separate Claude
model6to reduce self-enhancement bias. All strate-
gies use the same prompt template, retrieval corpus,
and retrieval configuration. The GGS and cross-
GGS retrieval budgets are 35 and 10 chunks, re-
spectively, with twice as many candidates retrieved
before cross-encoder reranking. No user-uploaded
documents or additional URLs are supplied during
the experiment.
Statistical analysis.We compare strategies us-
ing the overall catalog score, the five individual
rubric dimensions, and the catalog-level diversity
score. Because these scores are bounded, dis-
crete, and observed over 13 GGSs, we use rank-
based non-parametric tests by first applying the
Friedman test and then reporting Kendall’s W
(Kendall and Smith, 1939) as an effect size. The
asymptotic result is verified with a permutation test
that shuffles strategy labels within GGSs. When
the omnibus test is significant, we use the Ne-
menyi test (Demšar, 2006) and paired Wilcoxon
signed-rank tests (Wilcoxon, 1992) with Holm cor-
rection (Holm, 1979) for post-hoc comparisons.
Uncertainty in the mean score is estimated us-
ing percentile bootstrap confidence intervals over
GGSs. Finally, we evaluate the quality–cost trade-
off through Pareto dominance: a strategy is domi-
nated when another strategy is no more expensive
and achieves an equal or higher catalog score.
3.2 Human Evaluation
We complement the human assessment by three
researchers with professional experience in SPCs.
Annotations were collected through Label Studio
(Tkachenko et al., 2020-2025) using two tasks:
Area-of-action coverage.For each generated
AA, annotators determined whether it was repre-
sented in the expert-curated catalog for the corre-
5google/gemini-3.1-flash-lite-preview
through OpenRouter API.
6anthropic/claude-sonnet-5 through Open-
Router API.
6

sponding GGS. A match could consist either of
one directly corresponding reference area or of a
combination of two reference areas covering the
same topic. This binary task measures whether the
system recovers the thematic structure identified by
procurement experts, independently of the wording
or grounding of the criteria generated beneath it.
Criterion grounding.Annotators rated each gen-
erated criterion, excluding its three ALs, against
its cited source passages on a 1–6 ordinal scale
of grounding completeness (see Table 4 in Ap-
pendix F). The boundary between levels 4 and 3
separated fully supported criteria from those con-
taining unsupported elements. Hallucination-free
criteria werefully groundedif they reproduced or
faithfully paraphrased one passage,condensedif
they combined or abstracted supported material
across passages without new claims, orunderspeci-
fiedif grounded but too general to yield a verifiable
requirement. Hallucinations werepartialif only
added details were unsupported,plausibleif the
central claim was unsupported but reasonable in
context, orimplausibleif neither grounded nor sen-
sible as a sustainability criterion.
4 Result and Discussion
4.1 Cross-GGS Strategy Comparison
We compare the eight strategies across 13 GGSs
using a randomized complete block design, where
GGSs act as blocks and strategies as treatments
(see Table 2). Each generation strategy produces
one catalog per GGS, which is evaluated along the
five dimensions introduced in Section 3.1. We use
the overall catalog score as the primary outcome
and apply the rank-based statistical procedure.
Overall quality varies only moderately across
strategies. As shown in Figure 4, mean catalog
scores range from 3.07 forstandardto 3.45 for
reducedon the five-point scale, a difference of only
0.38 points. By comparison, mean performance
varies by 0.60 points across GGSs, indicating that
GGS difficulty contributes more strongly to the
resulting quality than the choice of generation strat-
egy. The best-performing strategy also changes
across GGSs rather than remaining consistent.
The Friedman test detects a significant over-
all difference among the strategies ( χ2= 19.05 ,
p= 0.008 ), which is confirmed by a within-GGS
permutation test ( p= 0.006 ). Kendall’s W= 0.21
indicates only weak agreement among GGSs re-
garding the strategy ranking, suggesting a modestyet statistically detectable effect. Thereducedstrat-
egy achieves the highest mean rank of 5.77, fol-
lowed bydepth-firstat 5.58,breadth-firstat 5.19,
andbottom-upat 5.12. Thestandardstrategy ranks
last with a mean rank of 2.50.
Post-hoc tests provide limited evidence for pair-
wise differences. Under the Nemenyi test, whose
critical difference is 2.91 rank units, onlyreduced
anddepth-firstsignificantly outperformstandard
(p= 0.015 andp= 0.030 , respectively, see Ta-
ble 3 in Appendix F). No pair remains significant
under Holm-corrected Wilcoxon signed-rank tests.
Thus, while the omnibus analysis rejects complete
equivalence, the evidence primarily identifiesstan-
dardas the weakest strategy and does not reliably
distinguish the remaining seven approaches.
Table 2: Per-dimension Friedman test of the eight gen-
eration strategies across the 13 GGSs.
Dimensionχ2pKendall’sW
Source Grounding49.93<0.00010.55 (large)
Completeness38.44<0.00010.42 (moderate)
Formal Quality20.330.0050.22
Factual Correctness18.860.0090.21
Verifiability15.900.0260.17
Catalog diversity produces a clearer strategy or-
dering than SPC-level quality. The Friedman test
for table-level diversity is significant ( χ2= 28.24 ,
p <0.001 ; permutation p <0.001 ), with a larger
effect size of W= 0.31 . The two CoT variants
generate the most diverse catalogs, withtop-down
achieving the highest mean diversity score of 3.31.
In contrast, the four ToT variants rank near the
bottom, withreverseproducing the least diverse
catalogs at a mean of 2.23. Although the Nemenyi
test separates only the widest pairwise gap between
top-downandreverse, the consistent ranking indi-
cates that explicit tree search tends to concentrate
generation on a narrower set of themes.
4.2 Groundedness of Generation
We further evaluate whether the generated SPCs
are grounded in the source documents cited by the
system. Four procurement experts independently
assessed 24 criteria generated with the top-down
Chain-of-Thought strategy using a six-level ordinal
grounding scale. Levels 4–6 indicate that every
substantive element of a criterion is supported by
the cited evidence, while levels 1–3 indicate that
at least one element is unsupported. The boundary
between levels 4 and 3 therefore provides a binary
7

standard reducedtop-downbottom-upbreadth-firstbundleddepth-firstreverse12345Score3.073.45 3.30 3.443.34 3.22 3.36 3.24a)
standard reducedtop-downbottom-upbreadth-firstbundleddepth-firstreverse12345Score
n=122 n=103 n=93 n=105 n=191 n=195 n=180 n=194b)In-context generation Chain-of-Thought generation Tree-of-Thought generationFigure 4: Cross-sectoral quality comparison of all strategies. (a) Mean overall score across 13 GGSs, with error bars
indicating ±1std. (b) Distribution of per-SPC scores pooled across GGSs; nindicate the number of evaluated SPCs.
Figure 5: Evaluated SPCs across consensus grounding
levels before and after HDTR adjustment; seven SPCs
are redistributed from level 3 (partiallycontaining hal-
lucinations) into higher levels (hallucination-free).
distinction between hallucination-free and partially
or fully hallucinated criteria.
The individual ratings are concentrated around
partially grounded and fully grounded outputs.
Level 3, where the core requirement is supported
but at least one additional element is not, accounts
for 54.2% of all annotations, while 22.9% receive
the highest score of 6. Only 40.6% of the indepen-
dent ratings fall directly into the hallucination-free
range. Importantly, the lower end of the scale is
rarely used: criteria whose core requirement is un-
supported are uncommon, suggesting that ground-
ing errors predominantly arise from additional un-
supported details rather than from criteria being
fabricated wholesale.
Inter-rater agreement depends strongly on how
groundedness is operationalized. On the full or-
dinal scale, Gwet’s AC2 reaches 0.82 (95% CI
[0.74,0.91] ), indicating almost perfect weightedagreement, whereas Krippendorff’s αis0.54. The
difference is attributable to the strongly skewed
rating distribution, particularly the prevalence of
level 3. When the ratings are collapsed at the hallu-
cination boundary into grounded (levels 4–6) and
containing hallucination (levels 1–3), agreement
becomes more moderate, with Gwet’s AC1 of 0.48
and Krippendorff’s αof0.44. Thus, experts largely
agree on thedegreeof grounding, but the precise
distinction between a fully grounded criterion and
one containing a minor unsupported addition re-
mains less clear-cut.
To obtain a system-level estimate, the procure-
ment researchers discussed all 24 criteria and as-
signed a consensus grounding level to each. Under
the strict rubric, which treats any unsupported ad-
dition as hallucination, the mean consensus score
is4.17, and 11 of 24 criteria (45.8%) are entirely
hallucination-free. However, the adjudication re-
vealed that a substantial fraction of the level-3
cases results fromhallucinations due to reason-
ing(HDTR): non-substantive explanatory or justi-
ficatory text added by the model despite not being
explicitly stated in the source (see Figure 5). When
these additions are disregarded and grounding is
evaluated only for the substantive content of the
SPC, seven criteria move above the hallucination
boundary. The mean score consequently rises to
4.75, and 18 of 24 criteria (75.0%) are substan-
tively grounded. This distinction is consequential
for evaluating retrieval-grounded generation. The
strict formulation measures literal source faithful-
ness and therefore penalizes even harmless explana-
tory additions, whereas the adjusted measure better
captures whether the procurement requirement it-
self is supported by evidence. Nevertheless, the
remaining six criteria that stay below the halluci-
nation boundary after adjustment contain genuine
8

substantive grounding gaps.
5 Conclusion
In this work, we present an evidence-grounded Re-
trieval Augmented Generation (RAG) framework
for generating SPCs from authoritative reference
documents. Across 13 GGSs, the choice of gener-
ation strategy had only a limited effect on quality,
while Tree-of-Thought approaches incurred sub-
stantially higher cost and produced less diverse
catalogs. Human evaluation further showed that
the generated criteria are largely grounded in their
cited evidence, with 75.0% judged substantively
grounded after accounting for non-substantive rea-
soning additions. Together, these findings suggest
that effective retrieval and grounding are more im-
portant than increasingly elaborate search strate-
gies, and that lightweight generation methods pro-
vide the strongest practical trade-off for supporting
procurement experts.
Limitations
Our evaluation is based on procurement documents
and criteria from Swiss and European settings, cov-
ering 13 groups of goods and services. Although
this provides coverage across multiple procurement
categories, it does not establish generalizability to
other jurisdictions, languages, or procurement prac-
tices. Differences in regulatory requirements, doc-
ument conventions, and the availability of relevant
source material may affect both the criteria gener-
ated and the extent to which they can be grounded
in retrieved evidence. The reported results should
therefore be interpreted within the institutional and
documentary contexts represented in our evalua-
tion.
Our human assessment of grounding covers 24
generated criteria. This limited sample provides
evidence about grounding in the assessed cases,
but the resulting estimates remain subject to sam-
pling uncertainty and may not capture less frequent
errors or variation across procurement categories.
Moreover, grounding is only one dimension of cri-
terion quality: support from source documents does
not by itself establish that a criterion is complete,
appropriate for a particular procurement procedure,
or legally valid. Broader human evaluation would
be needed to assess these dimensions and the suit-
ability of generated criteria for practical use.
Finally, our experiments compare generation
strategies within a single retrieval pipeline. Theirrelative performance may depend on the quality
and coverage of the retrieved evidence, the under-
lying model, and the composition of the source-
document collection. The observed differences
therefore do not establish a general ranking of the
strategies across system configurations. Further
evaluation with alternative retrievers, models, and
document collections is needed to determine how
robust these findings are.
Ethical Considerations
Our system is intended to support, rather than re-
place, procurement experts in drafting SPCs. Nev-
ertheless, automatically generated criteria may con-
tain unsupported requirements, omit relevant con-
siderations, or reproduce biases present in the un-
derlying reference documents. Such errors could
affect supplier eligibility or tender outcomes if out-
puts were adopted without expert review. To miti-
gate this risk, the system grounds generated SPCs
in retrieved source documents, exposes their prove-
nance to users, and retains human control over the
final selection and editing of criteria.
The system may also be used with uploaded user-
provided procurement documents that contain sen-
sitive or confidential information. Deployments
should therefore apply appropriate access controls,
and data-retention policies. More broadly, the gen-
erated criteria should not be treated as legal advice
or as an authoritative substitute for applicable pro-
curement regulations. Human validation remains
necessary, particularly for high-impact or legally
binding procurement decisions. Furthermore, it is
important to note that the notion of sustainability
may evolve over time. Therefore regular updates of
the automatically generated criteria are advisable.
Acknowledgment
This project is supported by the Swiss National Sci-
ence Foundation (SNSF) under grant no. 10000100.
We thank Rahel Meili for her constructive feed-
back.
References
Mohammad Alkhalaf, Ping Yu, Mengyang Yin, and
Chao Deng. 2024. Applying Generative AI with
Retrieval Augmented Generation to Summarize and
Extract Key Clinical Information from Electronic
Health Records.Journal of Biomedical Informatics,
156:104662.
9

Per Erik Andersson, Katarina Arbin, and Christopher
Rosenqvist. 2025. Assessing the Value of Artificial
Intelligence (AI) in Governmental Public Procure-
ment.Journal of Public Procurement, 25(1):120–
139.
Marta Andhov, Nicole Darnall, and Alexandra Andhov.
2025. Leveraging AI for Sustainable Public Procure-
ment: Opportunities and Challenges.Frontiers in
Sustainability, 6:1603214.
Christoph Auer, Maksym Lysak, Ahmed Nassar,
Michele Dolfi, Nikolaos Livathinos, Panos Vage-
nas, Cesar Berrospi Ramis, Matteo Omenetti, Fabian
Lindlbauer, Kasper Dinkla, Lokesh Mishra, Yusik
Kim, Shubham Gupta, Rafael Teixeira de Lima,
Valery Weber, Lucas Morin, Ingmar Meijer, Viktor
Kuropiatnyk, and Peter W. J. Staar. 2024. Docling
Technical Report.arXiv preprint arXiv:2408.09869.
Tom Brown, Benjamin Mann, Nick Ryder, Melanie
Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind
Neelakantan, Pranav Shyam, Girish Sastry, Amanda
Askell, Sandhini Agarwal, Ariel Herbert-V oss,
Gretchen Krueger, Tom Henighan, Rewon Child,
Aditya Ramesh, Daniel Ziegler, Jeffery Wu, Clemens
Winter, and 12 others. 2020. Language Models are
Few-shot Learners.Advances in Neural Information
Processing Systems, 33:1877–1901.
Lorena Calvo-Bartolomé, Saúl Blanco Fortes, Erick
Cedeño, and Jerónimo Arenas-García. 2026. pAtCh-
WoRK: Patching the Pieces of Public Procurement
Documents. InProceedings of the 64th Annual Meet-
ing of the Association for Computational Linguistics
(Volume 3: System Demonstrations), pages 556–565.
Pedro Campos, Ivo de Medeiros, and Adailton
de Araújo. 2026. NLP-based Page Classification
for Efficient LLM Extraction from Brazilian Public
Tender Documents. InProceedings of the 17th Inter-
national Conference on Computational Processing of
Portuguese (PROPOR 2026)-Vol. 1, pages 621–627.
Wenhu Chen, Hexiang Hu, Xi Chen, Pat Verga,
and William Cohen. 2022. MuRAG: Multimodal
Retrieval-Augmented Generator for Open Question
Answering over Images and Text. InProceedings
of the 2022 Conference on Empirical Methods in
Natural Language Processing, pages 5558–5570.
Gordon V Cormack, Charles LA Clarke, and Stefan
Buettcher. 2009. Reciprocal Rank Fusion Outper-
forms Condorcet and Individual Rank Learning Meth-
ods. InProceedings of the 32nd International ACM
SIGIR Conference on Research and Development in
Information Retrieval, pages 758–759.
Janez Demšar. 2006. Statistical Comparisons of Clas-
sifiers over Multiple Data Sets.Journal of Machine
Learning Research, 7(Jan):1–30.
Yifu Ding, Wentao Jiang, Shunyu Liu, Yongcheng
Jing, Jinyang Guo, Yingjie Wang, Jing Zhang, Zeng-
mao Wang, Ziwei Liu, Bo Du, Xianglong Liu, and
Dacheng Tao. 2025. Dynamic Parallel Tree Searchfor Efficient LLM Reasoning. InProceedings of the
63rd Annual Meeting of the Association for Compu-
tational Linguistics (Volume 1: Long Papers), pages
11233–11252.
Milton Friedman. 1937. The Use of Ranks to Avoid
the Assumption of Normality Implicit in the Analy-
sis of Variance.Journal of the American Statistical
Association, 32(200):675–701.
Yingqiang Gao, Veton Matoshi, Luca Rolshoven, Tilia
Ellendorff, Jeremy Austin Jann, Gerold Schneider,
and Matthias Stürmer. 2026. Generating and Evalu-
ating Sustainable Procurement Criteria for the Swiss
Public Sector using In-Context Prompting with Large
Language Models. InProceedings of the 2026 ACM
Symposium on Document Engineering, DocEng ’26.
Yingqiang Gao, Fabian Winiger, Patrick Montjourides,
Anastassia Shaitarova, Nianlong Gu, Simon Peng-
Keller, and Gerold Schneider. 2025. SpiritRAG: A
Q&A System for Religion and Spirituality in the
United Nations Archive. InProceedings of the 2025
Conference on Empirical Methods in Natural Lan-
guage Processing: System Demonstrations, pages
26–41.
Yunfan Gao, Yun Xiong, Xinyu Gao, Kangxiang Jia,
Jinliu Pan, Yuxi Bi, Yi Dai, Jiawei Sun, Meng Wang,
and Haofen Wang. 2023. Retrieval-Augmented Gen-
eration for Large Language Models: A Survey.arXiv
preprint arXiv:2312.10997.
Kilem Li Gwet. 2008. Computing Inter-rater Reliability
and its Variance in the Presence of High Agreement.
British Journal of Mathematical and Statistical Psy-
chology, 61(1):29–48.
Sture Holm. 1979. A Simple Sequentially Rejective
Multiple Test Procedure.Scandinavian Journal of
Statistics, 6(2):65–70.
M. G. Kendall and B. Babington Smith. 1939. The
Problem of m Rankings.The Annals of Mathematical
Statistics, 10(3):275–287.
Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio
Petroni, Vladimir Karpukhin, Naman Goyal, Hein-
rich Küttler, Mike Lewis, Wen-tau Yih, Tim Rock-
täschel, Sebastian Riedel, and Douwe Kiela. 2020.
Retrieval-Augmented Generation for Knowledge-
Intensive NLP Tasks.Advances in Neural Informa-
tion Processing systems, 33:9459–9474.
Veton Matoshi, Luca Rolshoven, and Matthias Stürmer.
2024. Zero-Shot Award Criteria Extraction via Large
Language Models from German Procurement Data
from Switzerland. InProceedings of the 9th Edition
of the Swiss Text Analytics Conference, pages 113–
133.
Federico Moiraghi, Matteo Palmonari, Davide Allavena,
and Federico Morando. 2024. Zero-shot Hierarchical
Classification on the Common Procurement V ocabu-
lary Taxonomy. In2024 IEEE 48th Annual Comput-
ers, Software, and Applications Conference (COMP-
SAC), pages 273–278. IEEE.
10

OpenSearch Contributors. 2026. OpenSearch. https:
//github.com/opensearch-project/
OpenSearch . Open-source distributed search and
analytics engine; accessed 21 July 2026.
Luca Rolshoven, Veton Matoshi, Tilia Ellendorff, Sarah
Hostettler, Rahel Meili, Judith Binder, and Matthias
Stürmer. 2025. Identifying Sustainability in Public
Tendering. InProceedings of the 2nd Workshop on
Green-Aware Artificial Intelligence, 28th European
Conference on Artificial Intelligence (ECAI-2025).
Timo Schick, Jane Dwivedi-Yu, Roberto Dessì, Roberta
Raileanu, Maria Lomeli, Eric Hambro, Luke Zettle-
moyer, Nicola Cancedda, and Thomas Scialom. 2023.
Toolformer: Language Models Can Teach Them-
selves to Use Tools.Advances in Neural Information
Processing Systems, 36:68539–68551.
Shamane Siriwardhana, Rivindu Weerasekera, Elliott
Wen, Tharindu Kaluarachchi, Rajib Rana, and
Suranga Nanayakkara. 2023. Improving the Do-
main Adaptation of Retrieval Augmented Generation
(RAG) Models for Open Domain Question Answer-
ing.Transactions of the Association for Computa-
tional Linguistics, 11:1–17.
Theodore R. Sumers, Shunyu Yao, Karthik Narasimhan,
and Thomas L. Griffiths. 2023. Cognitive Ar-
chitectures for Language Agents.arXiv preprint
arXiv:2309.02427.
Maxim Tkachenko, Mikhail Malyuk, Andrey Hol-
manyuk, and Nikolai Liubimov. 2020-2025. Label
Studio: Data labeling software. Open source soft-
ware.
Lei Wang, Chen Ma, Xueyang Feng, Zeyu Zhang, Hao
Yang, Jingsen Zhang, Zhiyuan Chen, Jiakai Tang,
Xu Chen, Yankai Lin, Wayne Xin Zhao, Zhewei Wei,
and Jirong Wen. 2024. A Survey on Large Language
Model based Autonomous Agents.Frontiers of Com-
puter Science, 18(6):186345.
Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten
Bosma, Fei Xia, Ed Chi, Quoc V Le, and Denny
Zhou. 2022. Chain-of-Thought Prompting Elicits
Reasoning in Large Language Models.Advances in
Neural Information Processing Systems, 35:24824–
24837.
Frank Wilcoxon. 1992. Individual Comparisons by
Ranking Methods. InBreakthroughs in Statis-
tics: Methodology and Distribution, pages 196–202.
Springer.
Shunyu Yao, Dian Yu, Jeffrey Zhao, Izhak Shafran, Tom
Griffiths, Yuan Cao, and Karthik Narasimhan. 2023a.
Tree of Thoughts: Deliberate Problem Solving with
Large Language Models.Advances in Neural Infor-
mation Processing Systems, 36:11809–11822.
Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak
Shafran, Karthik R. Narasimhan, and Yuan Cao.
2023b. ReAct: Synergizing Reasoning and Act-
ing in Language Models. InFoundation Modelsfor Decision Making Workshop, The Eleventh Inter-
national Conference on Learning Representations
(ICLR 2023).
Haozhen Zhang, Tao Feng, and Jiaxuan You. 2025a.
Graph of Records: Boosting Retrieval Augmented
Generation for Long-context Summarization with
Graphs. InProceedings of the 63rd Annual Meet-
ing of the Association for Computational Linguistics
(Volume 1: Long Papers), pages 23780–23799.
Yanzhao Zhang, Mingxin Li, Dingkun Long, Xin Zhang,
Huan Lin, Baosong Yang, Pengjun Xie, An Yang,
Dayiheng Liu, Junyang Lin, Fei Huang, and Jingren
Zhou. 2025b. Qwen3 Embedding: Advancing Text
Embedding and Reranking through Foundation Mod-
els.arXiv preprint arXiv:2506.05176.
Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Siyuan
Zhuang, Zhanghao Wu, Yonghao Zhuang, Zi Lin,
Zhuohan Li, Dacheng Li, Eric P. Xing, Hao Zhang,
Joseph E. Gonzalez, and Ion Stoica. 2023. Judging
LLM-as-a-Judge with MT-Bench and Chatbot Arena.
Advances in neural information processing systems,
36:46595–46623.
A Related Work
Recent work has investigated the use of LLMs
in public procurement, initially focusing on in-
formation extraction and document understand-
ing, including procurement taxonomy classifica-
tion and the automatic extraction of award crite-
ria from tender documents (Moiraghi et al., 2024;
Matoshi et al., 2024; Campos et al., 2026). More
recent work has incorporated LLMs into procure-
ment workflows, supporting structured information
extraction, document reconstruction, and procure-
ment criterion generation (Calvo-Bartolomé et al.,
2026; Gao et al., 2026). These studies demonstrate
the potential of LLMs for automating procurement-
specific tasks. However, existing systems primarily
address information extraction or direct criterion
generation, and do not investigate how evidence-
grounding retrieval strategies influence the quality
of procurement document authoring.
Retrieval-augmented Generation (RAG) has be-
come the dominant paradigm for grounding LLMs
on external knowledge sources (Lewis et al., 2020;
Gao et al., 2023). Recent research has extended
the originalretrieve-then-generatepipeline through
hybrid retrieval, reranking, query rewriting, iter-
ative retrieval, and modular architectures (Gao
et al., 2023). In parallel, LLMs have demonstrated
that language models can autonomously plan, re-
trieve, reason, verify, and interact with external
tools (Schick et al., 2023; Yao et al., 2023b). Rea-
soning strategies such as direct in-context prompt-
11

ing (Brown et al., 2020), CoT (Wei et al., 2022)
and ToT (Yao et al., 2023a) further improve perfor-
mance by explicitly structuring intermediate rea-
soning steps. However, the effectiveness of these
approaches on reasoning benchmarks, question an-
swering, and software engineering tasks does not
establish how they affect the quality of retrieval-
grounded professional document authoring.
The conventionalretrieve-then-generateformu-
lation of RAG provides a foundation for ground-
ing generated text in external evidence, with appli-
cations in question answering (Chen et al., 2022;
Siriwardhana et al., 2023; Gao et al., 2025) and
text summarization (Alkhalaf et al., 2024; Zhang
et al., 2025a). Professional document authoring
introduces additional demands: generated content
must not only be supported by evidence, but also
cover relevant aspects, avoid redundant criteria, and
use appropriate domain-specific language. These
requirements call for evaluating how generation
strategies use retrieved evidence across multiple
dimensions of output quality, rather than assuming
that improvements on other tasks transfer directly
to document drafting.
Taken together, prior work provides methods
for procurement-specific information processing,
retrieval-based grounding, and structured genera-
tion. What remains insufficiently understood is
how alternative generation strategies perform when
applied to procurement document authoring under
a shared retrieval setup. By proposing GRIPS,
we address this gap by comparing eight generation
strategies within a common retrieval pipeline and
examining their effects on the quality and ground-
ing of generated procurement criteria.
B Pairwise Strategy Comparison
Table 3: Average strategy ranks (higher is better). Signif-
icance is based on Friedman test with Nemenyi post-hoc
comparisons at α= 0.05 . Strategies sharing at least
one group letter are not significantly different.
Strategy Rank Group diff. fromStandard
Reduced*5.8 a Yes
Depth-first*5.6 a Yes
Breadth-first5.2 a,b No
Bottom-up5.1 a,b No
Top-down4.3 a,b No
Reverse3.8 a,b No
Bundled3.7 a,b No
Standard2.5 b –C Document Ingestion Details
We process tables in reference documents sepa-
rately from document texts: those with at most
30 cells and no merged rows or columns are re-
tained as standalone Markdown chunks. For larger
or structurally complex tables, the corresponding
page region is rendered as an image and passed to a
vision-language model7, which produces a textual
description for indexing. The original table image
and its page-level bounding box are retained in the
chunk metadata.
D Depth-first ToT Generation Strategy
Algorithm 1 shows the depth-first ToT generation
strategy introduced in Section 2.3.
E LLM-as-a-Judge Scoring Stability
Figure 6 illustrates the scoring stability of LLM-as-
a-Judge pipeline.
0 10 35 8090100GroundingTechnical correctnessLinguistic qualityVerifiabilityCompletenessAll dimensions
71%72%73%74%88%76%
Share / scaled deviation (%)On consensus
Off by 1
Off by >=2MAD (scaled)
Gwet AC2 (95% CI)
Figure 6: Run-to-run (ten runs in total) deviation from
the per-row consensus score. MAD indicates the mean
absolute deviation from the consensus scores.
F Human Evaluation Rubrics
Table 4 lists out the human evaluation rubric. The
generated outputs and their supporting evidence
were imported into Label Studio and assigned to
the three procurement experts. The interface dis-
played the generated content, the relevant GGS
information, and the retrieved source passages re-
quired for each task.
GToken Consumption and Cost Analysis
The generation strategies differ substantially in
computational demand despite producing catalogs
of similar quality. Figure 7 reports the average
token cost of each strategy across the 13 GGSs,
7anthropic/claude-haiku-4.5 through Open-
Router API.
12

Algorithm 1Depth-first ToT generation with adap-
tive pruning.
Require:evidence contextD q, ceiling constantU
hyperparametersn, k, k a,
MAXCRITERIA,MINCRITERIA,MAXRETRIES
Ensure:grounded catalogY
1:H←GENERATEAREAOFACTIONS(D q, n)
2: initialize score trackersT 2, T3
3:Y ←[ ]
4:forh∈Hdo
5:repeat
6:P←GENERATECRITERIA(h,D q, k)
7:{s c}c∈P←SCORECRITERIA(P,D q)
8:C ←[ ]
9:forc∈Pdo
10:c.mode←T 2.CLASSIFY(s c)
11:T 2.OBSERVE(s c)
12:ifc.mode̸=STOPthen
13: appendctoC
14:end if
15:end for
16:C ← C[ :MAXCRITERIA]
17:until|C| ≥MINCRITERIAorMAXRETRIESreached
18:forc∈ Cdo
19:ifc.mode=EXPLOITthen
20:A ← {GENERATETRIPLET(c,D q)}ka
i=1 ▷In
parallel
21:{s a}a∈A← {SCORETRIPLET(a,D q)}a∈A
22:a∗←arg max a∈Asa
23:c.triplet←a∗
24:T 3.OBSERVE(s a∗)
25:else▷EXPLORE
26:a←GENERATETRIPLET(c,D q)
27:s←SCORETRIPLET(a,D q)
28:ifs≥T 3.θds(·)ands < Uthen
29:T 3.OBSERVE(s)
30:a′←GENERATETRIPLET(c,D q)
31:s′←SCORETRIPLET(a′,Dq)
32:T 3.OBSERVE(s′)
33:ifs′> sthen
34:c.triplet←a′
35:else
36:c.triplet←a
37:end if
38:else▷Accept single attempt
39:T 3.OBSERVE(s)
40:c.triplet←a
41:end if
42:end if
43:end for
44:Y.EXTEND(C)
45:end for
46:Y ←INSERTSOURCESANDDROPUNSOURCED(Y)
47:returnY
separated into input, cached input, and output to-
kens. The results form two clear groups. The in-
context and CoT strategies complete the task in one
principal generation call and therefore consume
comparatively few tokens. The ToT strategies re-
peatedly propose, evaluate, and refine intermediate
candidates, resulting in substantially higher token
consumption (approx. 40 times more without and
10 times more with caching).Table 4: Ordinal scale for SPC-level human evaluation.
Hallucination-freeSPCs have every element grounded
in the retrieved references; thosecontaining halluci-
nationsassert at least one unsupported element. The
hallucination boundary lies between levels 4 and 3.
Scale Definition
Hallucination-free
6Fully groundedEvery element supported; verbatim or
faithful paraphrase of one source
passage.
5CondensedEvery element supported, but merges or
abstracts several separate passages.
4Underspecified Every element supported, but too general
to yield a verifiable requirement.
Containing hallucinations
3PartialCore requirement supported, but at least
one added detail is not.
2PlausibleCore requirement unsupported, but
sensible as a sustainability criterion.
1ImplausibleNeither grounded nor sensible as a
sustainability criterion.
Among the low-cost strategies,standard,re-
duced,top-down, andbottom-upremain broadly
comparable. Their prompts contain the same re-
trieved evidence and request the same output hierar-
chy, so their token requirements differ mainly in the
additional verification or reasoning instructions sur-
rounding generation. Thestandardstrategy incurs
extra processing because it extracts and verifies
pairs before generation, whereasreducedperforms
a single generation over the retrieved chunks and
verifies only the resulting rows. The two CoT vari-
ants prescribe different reasoning orders but retain
a single-call generation design, keeping their con-
sumption close to that of the in-context strategies.
The breadth-first and reverse strategies are par-
ticularly demanding because they independently
sample and evaluate multiple candidates at sev-
eral levels of the hierarchy. The bundled strat-
egy lowers this overhead by scoring sibling can-
didates jointly rather than through separate calls.
The depth-first strategy further limits unnecessary
expansion through adaptive pruning, stopping low-
scoring branches and allocating additional gener-
ations only to promising candidates. These mech-
anisms reduce consumption relative to exhaustive
tree search, but both strategies remain substantially
more demanding than single-call generation.
A large share of the ToT input is repeated across
calls. Each candidate-generation or evaluation
prompt reuses the same retrieved evidence and
much of the same instruction prefix, producing
13

0.02 0.03 0.052.753.003.253.503.754.004.25Overall mean score
0%2%9%2%
0.1 0.2 0.3 0.5
97%
91%97%
94%standard
reduced
top-down
bottom-upbreadth-first
bundled
depth-first
reverse
Cost per run (USD, log scale)Figure 7: Cross-GGS cost-quality trade-off by strategy,
marked with average cache hit rates. Each point is
one sector run, and enlarged markers indicate strategy
centroids.
prompt-cache hit rates above 90% for the tree-
search strategies. By contrast, caching contributes
little to the in-context and Chain-of-Thought vari-
ants because they invoke the model only a small
number of times. Prompt caching therefore softens
the cost of tree search, but it does not eliminate
the underlying expansion overhead: cached tokens
still arise from a much larger number of API calls,
while newly generated candidate states and outputs
must be processed in full.
Output-token consumption also reflects the struc-
ture of each strategy. Single-call methods generate
approximately one catalog’s worth of output. Tree
search additionally generates candidate nodes that
are later rejected by voting, scoring, or pruning and
never appear in the final catalog. Consequently,
a substantial portion of their output-token budget
is spent on intermediate alternatives rather than
user-visible criteria.
H Provisions to Research Questions
RQ1.We show that generation strategy has only
a limited effect on criterion quality once the re-
trieved evidence is fixed. The principal difference
is between the pre-verification design ofstandard
and the remaining strategies. Thestandardstrat-
egy verifies and filters evidence before generation,
whereasreducedgenerates from the full retrieved
context and removes unsupported rows afterward.
The stronger rank ofreducedsuggests that aggres-
sive pre-generation filtering may discard evidence
that remains useful for constructing complete crite-
ria. Overall, the seven non-standard strategies oc-
cupy a statistically indistinguishable quality band,
while their clearest behavioral difference lies in cat-
alog diversity: Chain-of-Thought produces broadercoverage, whereas Tree-of-Thought tends to gener-
ate narrower catalogs.
RQ2.Token consumption increases primarily
with the number of candidate-generation and eval-
uation steps, rather than with the size of the final
catalog. The results reveal a pronounced efficiency
gap: the single-call strategies produce statistically
comparable catalogs with only a fraction of the to-
ken budget required by Tree-of-Thought. Within
the tree-search family, bundling and adaptive prun-
ing reduce unnecessary computation, but neither
closes the gap sufficiently to justify tree search as
the default generation procedure.
RQ3.The generated criteria are largely grounded
in their cited sources. Under the strict rubric, 45.8%
of criteria are entirely hallucination-free, but this
rises to 75.0% when non-substantive reasoning ad-
ditions are disregarded. This indicates that most ap-
parent hallucinations stem from harmless explana-
tory additions rather than unsupported procurement
requirements, although 25% of criteria still contain
genuine substantive grounding gaps.
14