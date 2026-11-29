# SHAKTI: Evidence-Grounded Conversational AI for Nutrition and Health

**Authors**: Chaitanya Pallerla, Dongyi Wang

**Published**: 2026-11-23 03:51:00

**PDF URL**: [https://arxiv.org/pdf/2611.29988v1](https://arxiv.org/pdf/2611.29988v1)

## Abstract
Large language models (LLMs) answer many diet and health questions but can state unsupported claims and cite sources that do not support them. We present SHAKTI (Smart Health Advisor for Knowledge-based Tailored Interventions), a conversational assistant that answers only from retrieved scholarly papers and exact food-composition data, and evaluate it with retrieval, generation, grounding, efficiency and contextawareness metrics. We indexed 484,368,086 OpenAlex works, searched exactly on a GPU for evaluation (10,065 NFCorpus, BioASQ, SciFact and PubMedQA questions) and through a compressed 230-million-abstract index in deployment. On 1,000 stratified questions, we compared single-shot, multi-hop, corrective and deep-research retrieval-augmented generation (RAG) with Claude Sonnet. SHAKTI adds conversational query rewriting, USDA FoodData Central lookups, source-link checks and online verification of quotes and numbers. It was tested in 36 scripted conversational turns, a 248-question memory-depth test and a 38-question load test. Claims were checked by a Claude Opus judge against exactly the text the system saw. MedCPT reranking of hybrid retrieval gave the best MRR (0.21) and MAP@100 (0.14). Across existing RAG methods, faithfulness was 0.95-0.96, claim hallucination 0.5-0.8% and context precision up to 0.98; the deep-research agent answered 73.2% of BioASQ questions correctly. In conversation, SHAKTI reached a context-awareness score of 97.1%, faithfulness 95.5%, 1.9% unsupported claims, no contradicted claims and 229/229 working source links; it resolved references to the first question after 16 unrelated questions. An answer cost 14,716 tokens (US$0.06) with a median latency of 24 s. Large-scale retrieval with agentic evidence selection and mechanical verification yields auditable, low-hallucination nutrition answers.

## Full Text


<!-- PDF content starts -->

1
SHAKTI: Evidence-Grounded Conversational AI for Nutrition and
Health
Chaitanya Pallerla1,2and Dongyi Wang1,2,∗
Abstract—Large language models (LLMs) answer many diet
and health questions but can state unsupported claims and cite
sources that do not support them. We present SHAKTI (Smart
Health Advisor for Knowledge-based Tailored Interventions),
a conversational assistant that answers only from retrieved
scholarly papers and exact food-composition data, and evaluate
it with retrieval, generation, grounding, efficiency and context-
awareness metrics. We indexed 484,368,086 OpenAlex works,
searched exactly on a GPU for evaluation (10,065 NFCorpus,
BioASQ, SciFact and PubMedQA questions) and through a com-
pressed 230-million-abstract index in deployment. On 1,000 strat-
ified questions, we compared single-shot, multi-hop, corrective
and deep-research retrieval-augmented generation (RAG) with
Claude Sonnet. SHAKTI adds conversational query rewriting,
USDA FoodData Central lookups, source-link checks and online
verification of quotes and numbers. It was tested in 36 scripted
conversational turns, a 248-question memory-depth test and a
38-question load test. Claims were checked by a Claude Opus
judge against exactly the text the system saw. MedCPT reranking
of hybrid retrieval gave the best MRR (0.21) and MAP@100
(0.14). Across existing RAG methods, faithfulness was 0.95-0.96,
claim hallucination 0.5-0.8% and context precision up to 0.98;
the deep-research agent answered 73.2% of BioASQ questions
correctly. In conversation, SHAKTI reached a context-awareness
score of 97.1%, faithfulness 95.5%, 1.9% unsupported claims, no
contradicted claims and 229/229 working source links; it resolved
references to the first question after 16 unrelated questions.
An answer cost 14,716 tokens (US$0.06) with a median latency
of 24 s. Large-scale retrieval with agentic evidence selection
and mechanical verification yields auditable, low-hallucination
nutrition answers.
Index Terms—Retrieval-augmented generation, Nutrition, Hal-
lucination, Conversational agents, Dense retrieval, Evidence ver-
ification
I. INTRODUCTION
DIET is one of the largest modifiable determinants of
health. The Global Burden of Disease study attributed 11
million deaths and 255 million disability-adjusted life-years
in 2017 to dietary risk factors, led by high sodium intake
and low intake of whole grains and fruit [1]. Preventing and
managing diet-related non-communicable disease therefore
depends on people, clinicians and health services being able
to obtain accurate, current and specific nutrition information.
Much of that information is now sought online, where health
misinformation is common. A systematic review of 69 social-
media studies reported misinformation rates of about 36% for
diet and eating-disorder topics [2]. The health industry, from
clinical nutrition services and digital-health providers to food
1Department of Biological and Agricultural Engineering, University of
Arkansas, Fayetteville, AR 72701, USA.
2Department of Food Science, University of Arkansas, Fayetteville, AR
72701, USA.
*Corresponding author: Dongyi Wang (e-mail: dongyiw@uark.edu).and supplement information services, consequently needs tools
that answer nutrition questions at scale while showing the
evidence behind every statement.
Conversational large language models (LLMs) are a good
candidate and are already consulted for dietary advice. When
dietitians and domain experts graded answers to eight common
nutrition questions, ChatGPT’s answers received higher overall
grades than dietitians’ answers for five questions and lower
grades for none [3], but expert panels found the appropri-
ateness of ChatGPT’s disease-specific dietary advice to range
only from 55.5% to 73.3%, with some recommendations
contradicting guidelines [4], and diet plans for people with
food allergies contained unsafe items [5]. More fundamentally,
LLMs hallucinate [6]; they fabricate a substantial share of the
references they cite [7], and an automated audit of seven LLMs
on 800 medical questions found that 50-90% of responses
were not fully supported by the sources they cited, with about
30% of individual statements unsupported even for GPT-4o
with web search [8]. Specialized medical LLMs that pass
examination questions [9] do not by themselves guarantee that
a given statement is backed by a checkable source.
Retrieval-augmented generation (RAG) conditions the
model on documents retrieved for each question [10]–[12].
In medicine, Almanac grounded clinical answers in curated
resources and improved factuality, completeness and adver-
sarial safety over general chatbots on 314 clinical ques-
tions [13]; Clinfo.ai answered clinical questions from dy-
namically retrieved PubMed literature [14]; and MedRAG
with the MIRAGE benchmark (7,663 questions) showed that
retrieval improves the accuracy of six LLMs by up to 18%
over chain-of-thought prompting [15]. Domain retrievers such
as MedCPT improve biomedical search [16]. Query-time
strategies change how the model retrieves, IRCoT and Self-
Ask interleave retrieval with reasoning [17], [18], Self-RAG
and Corrective RAG critique retrieved evidence [19], [20],
deep-research agents plan and iterate searches [21]–[23], and
biomedical variants add iterative follow-up questions [24],
self-critiqued PubMed queries [25], self-reflection [26], evi-
dence verification [27] and multi-source search [28].
Nutrition-specific RAG systems remain narrow in scope. A
RAG-enhanced Llama 3 grounded in a 15,074-word American
Heart Association knowledge bank outperformed off-the-shelf
models on 30 cardiovascular nutrition questions rated by three
experts [29]. iDISK2.0 answered dietary-supplement questions
from a curated knowledge graph with 99% and 95% accu-
racy on true/false and multiple-choice questions [30]. RAG
improved the summarization of malnutrition information in
aged-care health records [31], retrieval-augmented prompting
was evaluated on 1,050 registered-dietitian examination ques-
arXiv:2611.29988v1  [cs.CL]  23 Nov 2026

2
tions [32], and other systems target personalized food rec-
ommendation [33], meal-image feedback [34], cardiac-health
claims over PubMed [35] and recipes [36]. A retrieval-focused
comparison of twelve clinical RAG variants reported halluci-
nation rates down to 5.8% with self-reflective RAG [37]. Eval-
uation practice also differs, reference-free frameworks such as
RAGAS score faithfulness and answer relevancy [38], claim-
level methods such as FActScore check atomic facts [39],
and citation quality can be measured separately from correct-
ness [40].
Several research gaps remain in the development and eval-
uation of retrieval-augmented generation (RAG) systems for
health and nutrition applications. Existing systems primarily
retrieve information from clinical guidelines, curated knowl-
edge bases, or limited subsets of scientific literature, restricting
their ability to access the broader scholarly record. Evalua-
tion frameworks also remain fragmented, with most studies
focusing on answer accuracy or expert assessments rather than
jointly examining retrieval quality, response generation, evi-
dence grounding, computational efficiency, latency, and cost.
Furthermore, the reliability of cited evidence is rarely verified
through automated checks of source existence, quotation accu-
racy, and numerical consistency. Another limitation is the re-
liance on isolated, self-contained questions for evaluation, de-
spite real-world nutrition inquiries frequently involving multi-
turn conversations and context-dependent follow-up questions.
Additionally, nutrient quantities are often estimated by lan-
guage models rather than retrieved directly from validated
food composition databases, raising concerns about numerical
accuracy and the reliability of dietary recommendations.
This study fills these gaps with SHAKTI (Smart Health
Advisor for Knowledge-based Tailored Interventions). The
proposed framework introduces several key innovations, in-
cluding a comprehensive GPU-accelerated search index cov-
ering 484 million scholarly works from OpenAlex [41], com-
plemented by a compressed index optimized for interactive
retrieval. It enables a controlled comparison of four query-
time RAG strategies using a common retrieval backend and
language model to ensure consistent evaluation. To support
multi-turn interactions, the framework incorporates a con-
versational memory mechanism that reformulates context-
dependent queries into standalone questions while preserving
relevant information from previous exchanges. Nutritional
information is retrieved directly from USDA FoodData Cen-
tral [42] to provide verified nutrient values rather than relying
on language model estimates. Additionally, an automated
evidence verification mechanism evaluates source accessibility,
quotation accuracy, citation validity, and the consistency of nu-
merical claims with their cited sources, presenting the results
through a risk indicator. Finally, the framework employs a
comprehensive evaluation approach covering retrieval perfor-
mance, response generation, evidence grounding and factual
accuracy, computational efficiency, and conversational context
awareness. Claim-level verification is performed against the
same retrieved source content available to the answering
model, ensuring that factual assessments are grounded in the
evidence used during response generation. The objective of
this study is to design SHAKTI and to determine, on publicbenchmarks and in conversation, how accurately it retrieves
evidence, how correct and how faithful to that evidence its
answers are, how well it keeps the context of a conversation,
and at what latency and cost.
The rest of the paper is organized as follows. Section II
describes the corpus, the questions, the retrieval models and
RAG methods, SHAKTI’s working mechanism and the eval-
uation design and metrics. Section III reports the results for
each metric family and for the conversational tests. Section IV
compares them with health, diet and nutrition RAG systems.
Section V covers limitations and future work, and Section VI
concludes the study.
II. METHODOLOGY
A. Overview
SHAKTI has an offline part, which embeds and indexes
the scholarly corpus, and an online part, which answers each
message in six stages (Fig. 1). The evaluation has three
tiers: retrieval on 10,065 benchmark questions, a controlled
comparison of four RAG methods on 1,000 of them, and tests
of the deployed conversational system.
B. Corpus and index
The corpus is the OpenAlex snapshot of scholarly
works [41] (records updated up to 30 March 2026):
484,368,086 distinct works, of which 229,801,842 (47.4%)
have an abstract of at least 100 characters (theabstract-
onlycorpus). To characterize the corpus, works were grouped
by their OpenAlex primary topic, subfield and field (one
primary topic per work); 102.9 million works have no topic
assigned. For each work we kept the identifier, title, abstract
(reconstructed from the inverted index), year, DOI, venue and
authors; works without an abstract were embedded from the
title. Two bi-encoders were used to embed the works and the
questions: MiniLM (all-MiniLM-L6-v2, 384 dimensions) [43],
[44], a general sentence encoder, and SPECTER2 (768 dimen-
sions) [45], [46], a scientific-document encoder with separate
document and query adapters. The embeddings were stored as
16-bit (half-precision) floating-point vectors, which required
372 GB for MiniLM and 693 GB for SPECTER2. To confirm
that no vectors had been corrupted during batch embedding
and storage, randomly selected documents were embedded a
second time and compared with their stored vectors; every pair
had a cosine similarity of at least 0.98. For evaluation, every
question was scored against every document on the GPU,
keeping the exact top-100; one pass over the corpus took 29
min (MiniLM) and 56 min (SPECTER2), independent of the
number of questions. Rankings were fused with reciprocal-
rank fusion [47] and optionally reranked with the MedCPT
cross-encoder [16], [48]. For interactive use, the abstract-only
corpus was compressed with product quantization [49], [50]
(48 bytes per paper, 11 GB on the GPU); its top-300 candidates
contain 98.2% of the exact MiniLM top-10.
C. Questions and gold evidence
We used four public benchmarks (Table I): NFCorpus [51]
(lay nutrition queries from NutritionFacts.org with the ar-
ticles those pages cite, graded relevance), BioASQ [52]

3
TABLE I
BENCHMARKS USED AS THE QUESTION SET. GOLD LINKS ARE QUESTION-ARTICLE PAIRS; “IN CORPUS”COUNTS THOSE MATCHED TO ANOPENALEX
WORK.
Benchmark Questions Scored Gold links In corpus Reference answer
NFCorpus 3,237 3,197 134,294 115,192 none (evidence only)
BioASQ 4,719 4,718 42,608 42,267 free text (expert ideal answer)
SciFact 1,109 1,038 1,217 1,135 SUPPORT / CONTRADICT / NEI
PubMedQA 1,000 999 1,000 999 yes / no / maybe + long answer
Total 10,065 9,952 179,119 159,593
(biomedical questions with expert ideal answers), Sci-
Fact [53] (scientific claims with SUPPORT, CONTRADICT or
NOT_ENOUGH_INFO verdicts) and PubMedQA [54] (1,000
expert-labelled yes/no/maybe questions with long answers).
Gold articles (the articles that a benchmark marks as relevant
to a question) were resolved through NCBI E-utilities and
matched to OpenAlex by DOI, or by normalized title when no
DOI matched; any OpenAlex record of a gold article counts
as retrieving it. Of 179,119 question-article links, 159,593
(89.1%) were matched and 9,952 questions had at least one
gold article in the corpus. A stratified random sample of
1,000 questions (250 per benchmark) was used for the RAG
methods.
D. Query-time RAG methods
All methods used the same LLM, Claude Sonnet 5.5, called
without tools and with JSON-schema-constrained output. They
also shared one answering prompt, which instructs the model
to use only the numbered papers, cite them by number,
copy one exact proof sentence per key claim, and choose an
insufficient-evidence verdict when the papers do not settle the
question. Papers were given as title, year and the first 1,500
characters of the abstract.Single-shot RAGanswers from the
ten highest-ranked papers of the hybrid retriever.Multi-hop
RAG(IRCoT/Self-Ask [17], [18]) starts from the top-5 and,
up to twice, reasons about what is missing and issues one
follow-up query (+5 papers).Corrective RAG(CRAG [20])
grades each of the top-10 papers as correct, ambiguous or
incorrect, retrieves once more with a rewritten query if none
is correct, and answers from the correct papers (topped up
with ambiguous ones to three). Thedeep-research agent[21],
[22] plans three or four queries (direct question, trials or meta-
analyses, mechanisms, contradicting evidence), reads up to 25
papers, keeps those with real evidence, issues up to two gap-
filling queries and answers from up to 15 kept papers. Follow-
up searches used the exact hybrid search over the abstract-only
corpus.
E. SHAKTI’s working mechanism
Each chat message passes through six stages (Fig. 1).
The first stage interprets the message. Claude Sonnet re-
ceives the conversation memory and the new message and,
under a JSON schema, returns a standalone rewrite of the
message [55], states whether it is a follow-up and what it took
from earlier turns, and identifies its intent (health evidence,
food data, greeting, out of scope or emergency), the foodswhose nutrients are needed, with their amounts and units,
and the nutrient of interest. The memory holds the last four
turns in full and a numbered list of every earlier question
in its standalone form; because a session is capped at 20
questions, this list stays short. In the second stage, the foods
are looked up in a local copy of USDA FoodData Central [42],
which supplies energy, macronutrients, fibre, sugars, sodium,
saturated fat, cholesterol and twelve micronutrients (iron,
vitamin C, calcium, potassium, magnesium, zinc, vitamins D,
B12 and A, folate and caffeine); when no amount is given,
a typical portion is chosen by deterministic rules that prefer
standard measures and avoid unusual sizes.
The third stage retrieves the literature. The standalone
question is searched in the compressed index of 230 million
abstracts (top-300 candidates), the candidates are reranked
with MedCPT, and they are passed to one of three evi-
dence strategies, single-shot, Corrective RAG or deep research,
which are assigned at random and balanced per session for
the planned user study. In the fourth stage, the DOI of every
candidate paper (or, without a DOI, its OpenAlex record)
is resolved, and papers whose records no longer exist are
removed before answering. In the fifth stage, Claude Sonnet
writes a plain-language answer only from the numbered papers
and food values; it cites papers as [n] and foods as [Fn], copies
verbatim proof sentences, labels the stance of each paper and
lists numeric findings. In the sixth stage, without any model
call, SHAKTI checks that every citation points to a provided
source, that every quote occurs verbatim in the cited paper,
that every number in the answer appears in the sources, the
food data or the conversation (or is arithmetic on them), and
that cited sentences are semantically close to a sentence of the
cited paper (MiniLM cosine≥0.45). The result is shown as a
low, medium or high risk badge with reasons, and tables and
charts are built from the food data and the verified sources,
never drawn by the model.
All four checks run in a single deterministic function after
the answer is generated, with no language model involved.
Each check compares the answer against the evidence the
generator was shown: the numbered papers (title and abstract),
the matched food-composition rows, and the question plus
the conversation so far. First, a regular expression extracts
every citation group (e.g. [3], [2, 4], [1–3], [F1]). A citation
is valid only if its number lies between 1 and the number
of papers or foods provided; any other number is counted
as fabricated. Second, each quote is lowercased, stripped of
punctuation and whitespace-normalized, as is the title and
abstract of the paper it cites, and it passes only if it appears

4
Fig. 1. SHAKTI’s working mechanism for one chat message. Blue: Claude calls; green: data and retrieval; orange: online verification; white: the user’s
message, the conversation memory and what is shown to the user. The conversation memory feeds the understanding step; everything shown to the user is
built from the sources or the food data.
there as an exact substring. Third, after citation brackets are
removed and number words are converted to digits (“twenty-
five”→25), every number above 3 in the answer must be
grounded. Numbers 0–3 are skipped because they mostly
mark list structure. A number is grounded if it appears in the
papers’ titles, abstracts or publication years, the question or the
conversation, or if it matches a food-composition value (per
100 g, per serving, grams, or the sum over the matched foods)
within a tolerance of±0.5 for values≥10,±0.05 for smaller
values, or 1% of the value, whichever is largest. The sum or
difference of two numbers already grounded also counts, so
the answer’s own arithmetic is accepted. Fourth, the answer
is split into sentences, and each cited sentence is embedded
with all-MiniLM-L6-v2 (L2-normalized) together with every
sentence and every adjacent sentence pair of the cited papers’
titles and abstracts. The sentence counts as supported if its
highest cosine similarity to any of these passages is≥0.45.
These results set a risk level that is shown to the user with
its reasons. Any invalid citation, fewer than half of the quotes
verbatim, or two or more unverified numbers gives high risk.
Weaker failures give medium risk, and the semantic check,
being only a proxy for support, can raise the risk to medium
but never to high. The checks therefore test whether the answer
can be traced to its sources, not whether it is true, and factual
accuracy was assessed separately by claim-level judging.F . Evaluation design
Tier 1: retrieval.All four retrievers (MiniLM, SPECTER2,
hybrid, hybrid + MedCPT) on the full and abstract-only
corpus, 9,952 scored questions.Tier 2: RAG methods.The
four methods on the 1,000-question sample. For faithfulness,
hallucination and answer relevancy, a stratified subsample
of 200 questions (50 per benchmark, the same for every
method; 800 answers) was judged.Tier 3: SHAKTI.(a) Twelve
scripted conversations of three turns (36 turns, 21 follow-ups,
3 topic switches) on rice, fasting, coffee, nuts and vitamin
D, ketogenic diets, eggs, green tea, breakfast, probiotics, cola
and creatine, the Mediterranean diet and iron, each turn with
a researcher-written reference standalone question and key
concepts; run before and after adding micronutrients and
portion rules. (b) A memory-depth test: a first question,N
unrelated questions (N= 1, 3, 4, 5, 6, 8, 12, 16) and a call-back
such as “Going back to my very first question, how much fiber
does that food have?”, two first questions per depth, before
(last four turns only; 14 conversations, 106 questions) and
after adding the earlier-question list (16 conversations, 142
questions). (c) A load test: 38 fresh questions from 1, 2, 4
and 8 concurrent virtual users.
G. Evaluation Metrics
Table II defines the metrics for RAG.Retrievalis
scored against the gold articles [56].Generationis scored
against expert references, verdict exact match and macro-
F1 for PubMedQA and SciFact; for the 500 sample ques-

5
TABLE II
METRICS BY FAMILY.
Family Metrics (definition)
Retrieval Precision@10, Recall@10/100, Hit@10 (a gold article in the top 10), MRR@100, MAP@100 (mean of precision at each gold
rank), nDCG@10 (graded for NFCorpus)
Generation Verdict exact match and macro-F1; text exact match and token F1 (SQuAD normalization); ROUGE-1/2/L F-measure; corpus
BLEU; BERTScore F1; BioASQ answer correct (LLM grade vs expert answer)
Grounding and
factualityFaithfulness; hallucination rate; contradiction rate; hallucination-free answers; answer relevancy (judge, 0-2 scaled to 0-1); context
precision (rank-aware precision of relevant evidence); context recall (gold articles in the evidence); citation accuracy (cited papers
that are direct evidence); proof validity (quote verbatim in a relevant cited paper); link validity
Efficiency Claude calls, input and output tokens, list-price cost per answer; Claude time; latency p50/p95; throughput (answers per minute)
Context awareness Follow-up detection accuracy and F1; concept recall of the rewrite (vs the raw message); rewrite fidelity (judge, 0-2); answer
relevance on follow-ups; topic leakage; memory depth (call-backs resolved afterNunrelated questions)
tions with free-text references (BioASQ ideal answers, Pub-
MedQA long answers) text exact match and token F1 [57],
ROUGE [58], BLEU [59] and BERTScore (roberta-large,
baseline-rescaled) [60], computed after removing citation
markers; and, for BioASQ, an LLM grade of correctness
against the ideal answer.Grounding and factualityfollows the
claim-level approach of FActScore and RAGAS [38], [39].
a Claude Opus judge (a stronger model than the answering
model) splits each answer into atomic claims and labels each
supported, partial, unsupported or contradicted by the sources,
given exactly the text the system saw (same records, same
1,500-character cut; in conversation also the earlier answers);
faithfulness is defined as (supported +1
2partial)/claims and
the hallucination rate is defined as (unsupported + contra-
dicted)/claims. Context precision, context recall and citation
accuracy use pooled TREC-style relevance judgments (0/1/2)
of every evidence paper [61], [62], made by Claude Sonnet,
together with the gold articles.Efficiencyuses the token usage
and list-price cost recorded for every Claude call (replayed
exactly from the call cache for Tier 2, logged per turn for Tier
3), latency and throughput.Context awarenessis summarized
by a context-awareness score (CAS), the mean of follow-
up detection accuracy, concept recall, rewrite fidelity, answer
relevance on follow-ups and one minus the topic-leakage rate,
each on a 0-1 scale (judge scores of 0-2 divided by 2) and
reported as a percentage.
H. Statistical analysis
Means are reported with 95% bootstrap confidence inter-
vals [63] (resampling questions, or conversations for Tier 3).
Methods were compared with paired bootstrap tests on per-
question differences [64] (two-sided;p<10−4reported asp
<0.001): hybrid and reranked retrieval against their baselines
on 9,952 questions, and each RAG method against single-shot
RAG on the 1,000-question sample. For zero events amongn
trials, we report the rule-of-three upper bound 3/n.
I. Implementation
Embedding, search and reranking ran on one workstation
(Intel Core i9-13900KF, 32 GB RAM, NVIDIA RTX 4080 16
GB); the GPU was used only for embedding, indexing, search
and reranking. Claude was called through the Claude Code
command-line interface with all responses cached on disk, soevery result can be reproduced from the cache. SHAKTI runs
as a local web server that answers at most two messages at a
time and queues up to twelve.
III. RESULTS
A. Retrieval
Table III and Fig. 2 report retrieval against the gold lists for
all 9,952 scored questions. Hybrid fusion outperformed both
MiniLM and SPECTER2 (Recall@10 0.17 vs 0.15 and 0.15;p
<0.001), and MedCPT reranking of the hybrid top-100 raised
Recall@10 to 0.19, MRR to 0.21, MAP@100 from 0.13 to
0.14, nDCG@10 to 0.17 and Precision@10 from 0.03 to 0.04
(allp<0.001). Gains were largest on BioASQ (Recall@10
0.11 to 0.15) and SciFact (0.17 to 0.23). Precision@10 is
bounded by the small number of gold articles per question
(most have one to three). Restricting the corpus to works
with an abstract lowered gold-based scores (hybrid Recall@10
0.12), because a third of the gold articles have no abstract in
OpenAlex.
Gold lists under-count relevant evidence at this scale. In
the pooled judgments, 57.6% of single-shot top-10 papers
were relevant and 22.8% direct evidence, while only 27.3%
of questions had a gold article in the top 10; for NFCorpus,
47.2% of top-10 papers were relevant but the gold hit rate
was 4.4%. Gold-based scores therefore compare retrievers
fairly but understate the share of useful evidence found. Low
absolute scores are also expected because the gold lists were
built for small collections (3,633 documents for NFCorpus
and 5,183 for SciFact [65]), whereas here the same articles
compete with 230 million (abstract-only corpus) to 484 million
works (full corpus).
B. Generation
Table IV reports answer quality against the expert refer-
ences. Verdict accuracy (exact match of the predicted verdict)
ranged from 0.61 to 0.66 on PubMedQA and from 0.56 to 0.58
on SciFact; Corrective RAG was highest on both. On BioASQ
the deep-research agent answered 73.2% of questions correctly
against 59.2% for single-shot RAG (p<0.001). Text exact
match, which credits an answer only when, after normaliza-
tion, it reproduces the reference answer word for word, was
0.00 for every method and is therefore omitted from Table IV.
This is expected rather than a failure: the references are short

6
TABLE III
RETRIEVAL AGAINST BENCHMARK GOLD LISTS(9,952QUESTIONS). P@10: PRECISION@10; R@k: RECALL@k; MRR: MRR@100; MAP:
MAP@100;NDCG:NDCG@10. BEST PER COLUMN AND CORPUS IN BOLD.
Corpus Retriever P@10 R@10 R@100 Hit@10 MRR MAP nDCG
Full MiniLM 0.03 0.15 0.22 0.23 0.15 0.12 0.13
SPECTER2 0.03 0.15 0.21 0.22 0.16 0.12 0.14
Hybrid (RRF) 0.03 0.170.230.25 0.17 0.13 0.15
Hybrid + MedCPT0.04 0.19 0.23 0.32 0.21 0.14 0.17
Abstract-only MiniLM 0.03 0.11 0.17 0.21 0.14 0.09 0.10
SPECTER2 0.02 0.10 0.15 0.16 0.11 0.09 0.09
Hybrid (RRF) 0.03 0.120.180.22 0.14 0.10 0.11
Hybrid + MedCPT0.04 0.14 0.18 0.28 0.17 0.11 0.13
Fig. 2. Recall@10 and MRR of the hybrid retriever with and without MedCPT reranking, on the full and abstract-only corpus, overall and per benchmark
(mean and 95% bootstrap CI).
expert-written sentences or paragraphs, whereas the answers
are longer explanations that add citations, verbatim quotes
and numerical findings, so a correct answer never repeats
the reference wording exactly. Overlap metrics were moderate
and similar across methods (token F1 0.26-0.27, ROUGE-
L 0.20-0.22, BLEU 0.05-0.06, BERTScore 0.20-0.22), while
the judged correctness differed by 14 points; overlap metrics
thus do not separate the methods that the correctness grade
separates.
C. Grounding and factuality
Table V and Figs. 3 and 4 report grounding. All methods
were highly faithful to their evidence: faithfulness 0.95-0.96
and hallucination rates of 0.5-0.8% of claims (6,401 claims
in 800 answers; 0.1% or fewer contradicted), with 94.0-
95.5% of answers free of any unsupported claim. The methods
differed mainly in what evidence they used. Corrective RAG
had the highest context precision (0.98 vs 0.73 for single-
shot RAG) because it discards papers it grades as irrelevant;
the deep-research agent had the highest context recall (0.25),
citation accuracy (0.72), proof validity (0.97) and answer
relevancy (0.98 vs 0.89). Every multi-step method improvedevery evidence metric against single-shot RAG (p<0.001;
Table VI).
D. SHAKTI in conversation
Table VII and Fig. 5 summarize the 36 scripted turns.
SHAKTI detected every follow-up and every topic switch
(follow-up F1 1.00) and its standalone rewrites contained all
key concepts of every follow-up (concept recall 100%, against
46.0% in the raw messages), with a rewrite fidelity of 95.2%;
no topic leaked into the next conversation topic (0/3; rule-of-
three bound 100%, a small sample). The context-awareness
score was 97.1% (the mean of 100%, 100%, 95.2%, 90.5% and
100%). The judge split the 36 answers into 377 claims: 350
supported, 20 partial, 7 unsupported and none contradicted,
giving faithfulness 95.5% and a hallucination rate of 1.9%
(0.3% excluding general-knowledge statements); 80.6% of
answers were free of unsupported claims. Online checks found
every quote verbatim, no citation pointing to a missing source
and 98.4% of numbers traced to the sources or food data;
all 229 source links resolved, after 3 dead records had been
removed before answering. The risk badge was low for 33
answers, medium for 2 and high for 1. Before micronutrients
and portion rules were added, answers on the food-data path

7
TABLE IV
GENERATION METRICS OF THE FOURRAGMETHODS. VERDICTS: 250 PUBMEDQAAND250 SCIFACT QUESTIONS; BIOASQCORRECT: 250;TEXT
METRICS: 500ANSWERS WITH AN EXPERT REFERENCE(250 BIOASQIDEAL ANSWERS, 250 PUBMEDQALONG ANSWERS). ACC.:VERDICT ACCURACY
(EXACT MATCH OF THE PREDICTED VERDICT);MF1:MACRO-F1; CORR.: BIOASQANSWER CORRECT; TOK. F1:TOKENF1; R-1, R-2, R-L: ROUGE-1,
ROUGE-2, ROUGE-L; BERTS.: BERTSCOREF1,BASELINE-RESCALED. TEXT EXACT MATCH WAS0.00FOR EVERY METHOD AND IS NOT SHOWN.
THE BEST VALUE IN EACH COLUMN IS IN BOLD(TIES INCLUDED). 95% CIS INFIG. 4.
PubMedQA SciFact BioASQ Free-text answers vs reference (500)
Method Acc. mF1 Acc. mF1 Corr. Tok. F1 R-1 R-2 R-L BLEU BERTS.
Single-shot
RAG0.61 0.57 0.57 0.57 0.59 0.260.300.11 0.210.060.20
Multi-hop RAG 0.64 0.59 0.56 0.56 0.630.27 0.30 0.12 0.22 0.06 0.22
Corrective
RAG0.66 0.60 0.58 0.580.660.27 0.300.11 0.210.06 0.22
Deep-research
agent0.64 0.57 0.57 0.560.730.26 0.29 0.11 0.20 0.05 0.20
TABLE V
GROUNDING AND FACTUALITY OF THE FOURRAGMETHODS. CONTEXT PRECISION,CONTEXT RECALL,CITATION ACCURACY AND PROOF VALIDITY:
1,000QUESTIONS;FAITHFULNESS,HALLUCINATION,HALLUCINATION-FREE ANSWERS AND ANSWER RELEVANCY: 200QUESTIONS PER METHOD,A
STRATIFIED SUBSAMPLE OF THE1,000 (50PER BENCHMARK,THE SAME QUESTIONS FOR EVERY METHOD). THE FIRST FOUR COLUMNS THEREFORE
DESCRIBE ALL1,000ANSWERS OF EACH METHOD,AND THE LAST FOUR THE200OF THESE ANSWERS THAT WERE JUDGED CLAIM BY CLAIM(CLAUDE
OPUS CLAIM JUDGE; 95% CIIN BRACKETS).
Method Context
prec.Context
recallCitation acc. Proof valid Faithfulness Hallucination Halluc.-free Answer relevancy
Single-shot RAG 0.73 0.22 0.54 0.890.96
[0.95, 0.97]0.8%
[0.3, 1.5]0.960.89
[0.86, 0.92]
Multi-hop RAG 0.79 0.21 0.66 0.96 0.95
[0.94, 0.96]0.8%
[0.4, 1.3]0.94 0.95
[0.93, 0.97]
Corrective RAG0.980.22 0.66 0.95 0.96
[0.95, 0.97]0.8%
[0.4, 1.4]0.95 0.93
[0.91, 0.95]
Deep-research
agent0.960.25 0.72 0.970.96
[0.95, 0.96]0.5%
[0.2, 0.8]0.950.98
[0.97, 0.99]
TABLE VI
PAIRED DIFFERENCES AGAINST SINGLE-SHOTRAG (1,000QUESTIONS;MEAN DIFFERENCE, 95%BOOTSTRAPCI). VERDICT ACCURACY POOLS
PUBMEDQAANDSCIFACT.*p<0.05;**p<0.01;***p<0.001.
Metric Multi-hop Corrective Deep research
Verdict accuracy +0.01 (−0.02, 0.04) +0.03*(0.00, 0.05) +0.01 (−0.03, 0.05)
BioASQ answer correct +0.04 (−0.01, 0.08) +0.06**(0.02, 0.10) +0.14***(0.09, 0.20)
Judged precision +0.13***(0.12, 0.14) +0.36***(0.34, 0.37) +0.28***(0.26, 0.30)
Direct-evidence rate +0.17***(0.14, 0.19) +0.11***(0.09, 0.13) +0.24***(0.21, 0.27)
Citation accuracy +0.12***(0.10, 0.14) +0.12***(0.11, 0.14) +0.18***(0.16, 0.20)
Proof validity +0.07***(0.05, 0.09) +0.06***(0.05, 0.08) +0.08***(0.07, 0.10)
Gold hit 0.00 (−0.02, 0.01) +0.01 (0.00, 0.02) +0.05***(0.04, 0.07)
addressed the question in 81.8% of cases (11 turns); afterwards
in 100%, and overall answer relevance rose from 90.3% to
94.4% while the hallucination rate stayed at 1.8-1.9%.
In the memory-depth test,with only the last four turns as
memory, SHAKTI resolved a call-back by the user to the
first question after 1 or 3 unrelated questions (4/4) but never
after 4 or more (0/10): it attached “my first question” to the
oldest question still visible. With the numbered list of earlier
questions added, it resolved all 16 call-backs at every depth
up to 16 unrelated questions, and all 16 answers addressed the
original topic (Fig. 5b).
E. Efficiency
Table VIII and Fig. 6 report efficiency. Per question, single-
shot RAG used one Claude call and 5,161 tokens (US$0.02at list price), and the deep-research agent three calls, 17,607
tokens and 5.3 extra searches (US$0.07), about 3.4 times the
cost for 14 more points of BioASQ correctness. Batch retrieval
with both encoders over all 230 million abstracts took 0.50 s
per question (120 questions per minute). In the live system,
an answer used 2.8 Claude calls and 14,716 tokens on average
(US$0.06; US$58 per 1,000 answers), from 6,356 tokens on
the food-data path to 26,269 for deep research. With one user,
the median latency was 24.5 s (95th percentile 38.7 s), split
mainly between writing the answer (10.3 s), searching (6.5 s)
and understanding the question (4.1 s), while link checking
and verification took under 0.5 s. Throughput rose from 2.4
answers per minute with one user to 5.4 with eight, where
the server’s limit of two concurrent answers made the median
latency 72.8 s, mostly queueing (54.5 s); all 38 questions were

8
Fig. 3. Evidence metrics of the four RAG methods (mean and 95% bootstrap CI over 1,000 questions; verdict accuracy over 500 and BioASQ answer
correctness over 250).
Fig. 4. Generation (top) and grounding (bottom) metrics of the four RAG methods (mean and 95% bootstrap CI). Overlap metrics are low and flat across
methods, whereas grounding is uniformly high and evidence selection differs.
answered without error.

9
TABLE VII
SHAKTIIN36SCRIPTED CONVERSATIONAL TURNS(12CONVERSATIONS; 21FOLLOW-UPS; CLAUDEOPUS JUDGE FOR CLAIMS,REWRITE FIDELITY
AND RELEVANCE; 95% CIBY RESAMPLING CONVERSATIONS).
Metric Result Scored on
Context-awareness score 97.1% 36 turns
Follow-up detection (accuracy; F1) 100%; 1.00 36 turns
Concept recall: raw message→SHAKTI rewrite 46.0%→100% 21 follow-ups
Rewrite fidelity 95.2% [88.6, 100] 21 follow-ups
Answer relevance (all; follow-ups) 94.4% [87.5, 100]; 90.5% 36; 21 turns
Topic leakage 0/3 3 topic switches
Faithfulness 95.5% [92.8, 97.6] 377 claims, 36 answers
Hallucination rate (unsupported + contradicted) 1.9% [0.5, 3.4] 377 claims
Contradicted claims 0 377 claims
Hallucination-free answers 80.6% 36 answers
Claim citation precision 97.8% cited claims
Quotes verbatim; invalid citations 100%; 0 25; 36 answers
Numbers grounded in sources or food data 98.4% 35 answers
Working source links 229/229 229 links
Fig. 5. (a) Context-awareness components over 36 scripted turns; concept recall of the raw message (orange) is the no-context baseline. (b) Share of call-backs
to the first question resolved afterNunrelated questions, with the last four turns as memory (orange) and with the added list of earlier questions (blue).
IV. DISCUSSION
SHAKTI answered health and nutrition questions from the
full scholarly record with consistently high grounding: in every
configuration fewer than 2% of claims were unsupported by
the given sources and almost none were contradicted, every
live source link worked and every live quote was verbatim.
Three further findings stand out. Agentic retrieval mainly
improveswhichevidence is used (context precision, citation
accuracy, proof validity) and, for open questions, correctness,
while closed-form verdicts barely change. Reference-overlap
metrics hardly distinguish methods whose judged correctness
differs by 14 points. And a conversational assistant needs anexplicit memory of earlier questions; a fixed window of recent
turns silently loses the thread.
A. Comparison with health, diet and nutrition RAG studies
Table IX sets SHAKTI against related systems. The studies
differ in task, knowledge source, model and judge, so the com-
parison is of reported figures, not a head-to-head experiment.
SHAKTI’s strongest results are in grounding, where it com-
pares favorably with every figure we found. SourceCheckup
reported that 50-90% of LLM responses to medical queries
were not fully supported by their cited sources and that
even GPT-4o with web search left about 30% of statements

10
TABLE VIII
EFFICIENCY. TOP:FOURRAGMETHODS(999QUESTIONS EACH,EVERYCLAUDE CALL REPLAYED FROM THE CACHE WITH ITS RECORDED USAGE).
BOTTOM:THE LIVESHAKTISERVER(38FRESH QUESTIONS). COST ATANTHROPIC LIST PRICES.
Method Claude calls Input tokens Output tokens Total tokens Cost / question Cost / 1,000 Claude time
Single-shot RAG 1.00 4,596 565 5,161 $0.02 $21.5 7.2 s
Multi-hop RAG 2.39 8,965 1,000 9,965 $0.04 $40.4 15.7 s
Corrective RAG 2.18 8,504 917 9,422 $0.04 $38.0 13.1 s
Deep-research agent 3.00 16,068 1,539 17,607 $0.07 $73.5 20.2 s
SHAKTI live (mean) 2.82 12,828 1,888 14,716 $0.06 $58.0 18.5 s
Concurrent users Answered Throughput (answers/min) Latency p50 Latency p95 Processing p50 Queue wait p50
1 4/4 2.4 24.5 s 38.7 s 24.1 s 0 s
2 6/6 4.8 17.8 s 40.4 s 17.0 s 0 s
4 12/12 5.2 44.2 s 59.5 s 18.5 s 18.2 s
8 16/16 5.4 72.8 s 89.0 s 20.1 s 54.5 s
Fig. 6. (a) BioASQ answer correctness against cost per question for the four RAG methods (labels: tokens per question). (b) Live latency (median and 95th
percentile) and throughput (labels) by number of concurrent users.
unsupported [8]; in SHAKTI 0.5-1.9% of claims were un-
supported and 80.6-95.5% of answers were fully supported.
Self-reflective RAG had the lowest hallucination rate among
twelve clinical RAG variants, 5.8% [37], against 0.5-0.8% for
our four methods. Unlike reports of fabricated references [7],
no SHAKTI citation pointed to a missing source and all 229
links resolved, because links are checked before answering and
citations and quotes are verified after it. The comparison is not
like-for-like, for two reasons. SourceCheckup checks support
by the cited source only, whereas our hallucination rate counts
a claim as supported if any provided source supports it (claim
citation precision, which checks the cited source, was 97.8% in
conversation and 98.4-99.7% for the methods), and the studies
used different judges and question sets. Compared with generalchatbots giving dietary advice, where some recommendations
contradicted guidelines [4], SHAKTI produced no contradicted
claim in conversation and at most 0.1% in the benchmark
answers.
On closed-form questions SHAKTI does not outperform
specialized systems. iDISK2.0 reached 99% and 95% accu-
racy on true/false and multiple-choice supplement questions
answered from a curated knowledge graph [30]; our verdict
accuracy on PubMedQA, a three-class task over open retrieval,
was 61.2-65.6%, above the 55.2% majority baseline but below
the 78.0% of a single human reading the source abstract [54].
Agentic retrieval raised BioASQ correctness by 14.0 points
over single-shot RAG, in line with the gains that MedRAG
reported for retrieval over chain-of-thought prompting [15] and

11
TABLE IX
COMPARISON WITH HEALTH,DIET AND NUTRITIONRAGANDLLMSTUDIES(FIGURES AS REPORTED IN EACH PUBLICATION).
Study Domain; knowledge
sourceEvaluation size Reported result This study (SHAKTI)
Parameswaran et
al. [29]CVD nutrition;
15,074-word AHA
knowledge bank30 questions×3, 3
expertsRAG Llama 3 rated best on
reliability, appropriateness,
adherence; no harm484M works + USDA data;
10,065 / 1,000 / 36 questions;
claim-level faithfulness
95.5-96.0%
Hou et al. [30]
(iDISK2.0)Dietary supplements;
curated knowledge
graph1,000 true/false + 1,000
MCQ99% and 95% accuracy (GPT-4o
alone 62%, 52%)3-class research verdicts from
open retrieval: 61.2-65.6%
(PubMedQA), 56.4-58.4%
(SciFact)
Xiong et al. [15]
(MedRAG)Medical QA; PubMed,
textbooks, other corpora7,663 questions Accuracy up to +18% over
chain-of-thoughtAgentic RAG: BioASQ correct
+14.0 points over single-shot
RAG; verdicts +0.8 to +2.8
Wu et al. [8]
(SourceCheckup)Medical queries;
LLMs’ own citations800 questions, 58,000
statement-source pairs50-90% of responses not fully
supported; GPT-4o with web search
≈30% of statements unsupported0.5-1.9% of claims unsupported;
80.6-95.5% of answers fully
supported
Wołk [37] Clinical decision
support; 12 RAG
variants250 vignettes Self-reflective RAG hallucination
5.8%; hybrid RRF P@5≥0.68Claim hallucination 0.5-1.9%;
retrieval at 484M-work scale
Zakka et al. [13]
(Almanac)Clinical guidelines;
curated resources314 questions, 10 raters Better factuality, completeness,
preference and adversarial safety
than ChatGPT-4, Bing, BardFactuality measured
automatically per claim; 0
contradicted claims in
conversation
Alkhalaf et al. [31] Malnutrition in
aged-care EHRs25 + 1,399 notes Summary accuracy 93.25%→
99.25% with RAGOpen-domain questions rather
than summarization of given
records
Jeong and Suh [36] Korean recipes 60 queries, 180 responses RAGAS faithfulness and relevancy
not correlated with user ratingsUser study planned (Section V)
Ponzo et al. [4] NCD dietary advice;
ChatGPT without
retrievaldisease scenarios, expert
panelAppropriateness 55.5-73.3%; two
recommendations contradicted
guidelinesNo contradicted claims in 377
conversational claims
that iterative follow-up questions gave in medical QA [24], but
it moved verdicts by at most 2.8 points. This agrees with the
observation that retrieval-oriented gains overstate generation
gains of advanced RAG [66]: deciding between “maybe” and
“no”, or between NOT_ENOUGH_INFO and CONTRADICT,
is limited by reasoning over the evidence rather than by finding
it.
Table X lists the systems that report higher scores than
SHAKTI on the same benchmarks, together with the con-
ditions under which each score was obtained. Only one
comparison is direct. With the source abstract withheld and
the evidence retrieved, as in SHAKTI, GPT-4 with MedRAG
reached 70.6% on PubMedQA* [15], 5 to 9 points above
SHAKTI’s 61.2-65.6%. This gap is close to the 95% con-
fidence interval of about±6 points that follows from our
250 PubMedQA questions, and MedRAG was not required
to cite or quote its evidence, whereas SHAKTI had to quote
a proof sentence and could answer that the evidence was
insufficient. The other scores were obtained with the source
abstract supplied [67]–[69], on binary yes/no questions [15],
on question subsets filtered to be answerable from the retrieval
corpus [70], within small, fully judged collections or with a
different metric [65], [71], or without enough detail on the
question set and setup to judge [26], [72]. They show what
easier versions of these tasks allow rather than ranking the
systems, and a like-for-like comparison would require running
these methods on SHAKTI’s question sample and corpus.
Hybrid fusion and MedCPT reranking confirm, at a corpus
an order of magnitude larger and multidisciplinary, the benefitsreported for combining retrievers and using domain retrievers
in MedRAG [15], [16]. Precision@5 of 0.68 or more in the
clinical RAG comparison [37] and our Precision@10 of 0.04
are not comparable: their collection is small and fully judged,
while our gold lists cover a few articles per question in 484
million works. Pooled judgments show that most retrieved
papers are relevant, and gold lists built over small collections
become incomplete at web scale [61], [73]–[75].
Retrieval was not restricted to nutrition literature because
nutrition evidence is spread across fields: only 7.9% of NF-
Corpus’s relevant papers are classified under Nutrition and
Dietetics or Food Science, and 28.9% under any nutrition-
related topic (Supplementary Table S1). A nutrition-only index
(7.56 million works, about 1.5% of the corpus) would have
made 71% of NFCorpus’s relevant papers, and 78% across
all four benchmarks, unretrievable, and even a 114-million-
work health, life-science and agriculture subset excludes 10%;
these are coverage ceilings (the share of relevant papers a slice
contains), not measured changes in nDCG or recall, as no
retrieval run was restricted to a slice. The full index is also
inexpensive: batch retrieval over all 230 million abstracts took
0.50 s per question, and in the live system search took 6.5 s of
the 24.5 s median answer time, so a smaller index could have
shortened answers by at most about a quarter. Generation does
not draw on the index: the answering model is not fine-tuned
on it and answers only from the papers retrieved at question
time.
Prior nutrition RAG studies evaluated 30 questions [29],
2,000 closed-form questions [30] or 1,050 examination ques-

12
TABLE X
SYSTEMS REPORTING HIGHER SCORES THANSHAKTION THE SAME BENCHMARKS,AND WHETHER THE COMPARISON IS DIRECT(FIGURES AS
REPORTED IN EACH PUBLICATION; SHAKTI: 250QUESTIONS PER BENCHMARK,OPEN RETRIEVAL OVER484MILLION WORKS,CITED AND QUOTED
ANSWERS).
Study Benchmark
(questions)Setup Reported result SHAKTI Comparable?
Xiong et al. [15], GPT-4 +
MedRAGPubMedQA* (500) Abstract withheld; retrieval from
PubMed, textbooks, StatPearls and
Wikipedia; no citation required70.6% 61.2-65.6% Yes, closest setup
Ryan et al. [26],
Self-MedRAGPubMedQA (about
500 of 1,000
sampled with
MedQA)BM25 + Contriever retrieval;
corpus not specified79.8% 61.2-65.6% Partly; corpus
unclear
Nori et al. [68], GPT-4 PubMedQA
reasoning-required
(500)Source abstract given; five-shot 80.4% 61.2-65.6% No; no retrieval
Singhal et al. [69],
Med-PaLM 2PubMedQA
reasoning-required
(500)Abstract given; model fine-tuned
on benchmark subsets81.8% 61.2-65.6% No; no retrieval
Nori et al. [67], GPT-4 +
MedpromptPubMedQA
reasoning-required
(500)Abstract given; few-shot,
chain-of-thought and ensembling82.0% 61.2-65.6% No; no retrieval
Kim [72], MedBioRAG PubMedQA and
BioASQQuestion sets and setup not
specified; preprint85%; 96% 61.2-65.6%;
59.2-73.2%No; insufficient detail
Xiong et al. [15], GPT-4 +
MedRAGBioASQ yes/no
(618)Two answer options 92.6% 59.2-73.2% (free-text
answers)No; binary task
Stuhlmann et al. [70],
BM25 + MedCPTBioASQ Task B Factoid and list questions removed;
only questions answerable from the
corpus kept0.90 accuracy 59.2-73.2% No; filtered questions
Wadden et al. [71],
MultiVerSSciFact test claims Closed SciFact abstract corpus;
abstract-level label F10.73 0.56-0.58 (macro-F1,
open retrieval)No; closed corpus,
different metric
Thakur et al. [65], BEIR
baselinesNFCorpus (323
queries over 3,633
documents, fully
judged)NDCG@10 0.33-0.35 Recall reported over
484M worksNo; different
collection and metric
tions [32], over guideline text or knowledge graphs, and none
evaluated multi-turn conversation. SHAKTI was evaluated on
10,065 retrieval questions, 1,000 end-to-end questions and
conversational tests, over all 484 million works. Its query
rewriting [55] raised concept recall on follow-ups from 46.0%
to 100%, and the earlier-question memory extended reliable
call-backs from 3 to at least 16 intervening questions. Nutrient
amounts are taken from FoodData Central [42] and checked
online, which removes a known error source of LLM nutrition
estimates.
Few health RAG studies report cost or latency; MedRAG
reported the total prompt tokens of its experiments rather than
per-answer costs [15]. SHAKTI’s US$0.06 per answer and
24.5 s median latency make the cost-quality trade-off explicit:
deep research costs 3.4 times single-shot RAG for 14 points
of BioASQ correctness and the highest answer relevancy,
whereas Corrective RAG gives the cleanest evidence at 1.8
times the cost. A deployment can choose the strategy by
question type, for example the food-data path (6,356 tokens,
10.4 s) for nutrient questions and deep research for contested
evidence.
Text exact match was 0 and BLEU about 0.06 even for the
method whose BioASQ answers were judged correct nearly
three times out of four, and BERTScore varied by only 0.02
across methods. For explanatory health answers, reference-
overlap metrics should be reported with, not instead of, judged
correctness and claim-level grounding. Conversely, the recipe-
chatbot study found that RAGAS faithfulness and relevancydid not predict user ratings [36], so automatic grounding
metrics should in turn be complemented by user evaluation.
V. LIMITATIONS AND FUTURE WORK
The answering model, relevance judge and BioASQ grader
are Claude Sonnet, and the claim judge is Claude Opus; LLM
judgments correlate with human assessment but do not replace
it [76]–[78], and models of one family may share blind spots.
The conversational evaluation is small (36 turns in 12 scripted
conversations, 30 memory-depth conversations, 38 load-test
questions) and written by the researchers, so it shows behavior
and validates the metrics rather than estimating performance
on real users’ questions; the topic-leakage estimate rests on
three switches. Faithfulness and answer relevancy for the RAG
methods were judged on 200 of the 1,000 questions per
method. Two metric caveats apply: a claim labeled “unsup-
ported” was not found in the provided sources but may still
be true, and overlap metrics depend on reference wording, with
NFCorpus and SciFact providing no free-text references. Costs
are list-price estimates, whereas the study used a subscription,
and the load test ran on one workstation. Gold mapping relies
on DOIs and titles, and many OpenAlex records lack abstracts;
OpenAlex assigns each work one machine-predicted primary
topic, so the slice sizes in Supplementary Table S1 depend
on that classifier and on our topic list. Only one answering
model was evaluated. SHAKTI gives research information, not
medical advice.

13
In future studies, we will (i) run a human study of answer
usefulness, trust and readability with the deployed system,
after ethics approval, with SHAKTI’s three evidence strategies
assigned at random and blinded; (ii) validate the claim judge
against expert annotation of a claim sample and report agree-
ment; (iii) evaluate the methods on the reranked retrieval and
on all 10,065 questions, with lexical retrieval and a citation-
graph RAG over OpenAlex; (iv) replicate with answering
models and judges from other model families; (v) add per-
sonalization (dietary restrictions, conditions, cultural cuisines)
questions; (vi) recover missing abstracts from PubMed; and
(vii) reduce latency with caching and streaming, and route
questions to the cheapest adequate evidence strategy.
VI. CONCLUSION
SHAKTI shows that a nutrition and health assistant can an-
swer from the whole scholarly record and from exact food data
while keeping its claims auditable. Hybrid retrieval with Med-
CPT reranking found benchmark evidence best; agentic RAG
selected cleaner and more relevant evidence and answered
73% of BioASQ questions correctly; across all configurations
faithfulness was about 95-96%, fewer than 2% of claims were
unsupported and almost none contradicted the sources. In
conversation SHAKTI kept the context of follow-ups (context-
awareness score 97.1%), remembered the first question after
16 unrelated ones, cited only working sources and quoted them
verbatim, at about six US cents and a median of 24 seconds per
answer. Closed-form verdict accuracy remained moderate, and
reference-overlap metrics did not reflect judged correctness.
Health RAG systems should therefore be evaluated across
retrieval, generation, grounding, efficiency and conversation
together, with mechanical verification of every cited claim,
and validated with users.
CREDITAUTHORSHIP CONTRIBUTION STATEMENT
Chaitanya Pallerla: Conceptualization, Methodology, Soft-
ware, Investigation, Data curation, Formal analysis, Writing -
original draft.
Dongyi Wang: Writing - review and editing.
DECLARATION OF COMPETING INTEREST
The authors declare that they have no known competing
financial interests or personal relationships that could have
appeared to influence the work reported in this paper.
FUNDING
This research did not receive any specific grant from funding
agencies in the public, commercial, or not-for-profit sectors.
ETHICS STATEMENT
This study used publicly available benchmark datasets and
bibliographic metadata. All conversational tests were scripted
and run by the researchers; no human participants or personal
data were involved. The planned user study will be submitted
for ethics review before recruitment.DATA AVAILABILITY
The benchmarks (NFCorpus, BioASQ, SciFact, Pub-
MedQA), the OpenAlex snapshot and USDA FoodData Cen-
tral are publicly available. The SHAKTI source code, includ-
ing the indexing, retrieval, RAG and evaluation scripts, is
available atGithub Linkand archived atZenodo link. The
question set with gold-standard mappings, rankings, LLM
outputs, relevance and claim-level judgments, and the scripted
conversations are available from the corresponding author
upon reasonable request.
DECLARATION OF GENERATIVEAIANDAI-ASSISTED
TECHNOLOGIES IN THE WRITING PROCESS
During the preparation of this work, the authors used
Claude (Anthropic) to improve grammatical accuracy, sentence
structure, and overall clarity of the manuscript. The authors
subsequently reviewed and edited the content as necessary and
take full responsibility for the content of the published article.
Separately, Claude Sonnet and Claude Opus are components
of the system and of the evaluation (answering model, rele-
vance judge, answer grader and claim judge), as described in
Section II.
REFERENCES
[1] GBD 2017 Diet Collaborators, “Health effects of dietary risks in
195 countries, 1990-2017: a systematic analysis for the Global
Burden of Disease Study 2017,”The Lancet, vol. 393, no. 10184,
pp. 1958–1972, 2019. [Online]. Available: https://doi.org/10.1016/
S0140-6736(19)30041-8
[2] V . Suarez-Lledo and J. Alvarez-Galvez, “Prevalence of health
misinformation on social media: Systematic review,”Journal of
Medical Internet Research, vol. 23, no. 1, p. e17187, 2021. [Online].
Available: https://doi.org/10.2196/17187
[3] D. Kirk, E. van Eijnatten, and G. Camps, “Comparison of answers
between ChatGPT and human dieticians to common nutrition questions,”
Journal of Nutrition and Metabolism, vol. 2023, p. 5548684, 2023.
[Online]. Available: https://doi.org/10.1155/2023/5548684
[4] V . Ponzo, I. Goitre, E. Favaro, F. Merlo, M. Mancino, S. Riso,
and S. Bo, “Is ChatGPT an effective tool for providing dietary
advice?”Nutrients, vol. 16, no. 4, p. 469, 2024. [Online]. Available:
https://doi.org/10.3390/nu16040469
[5] P. Niszczota and I. Rybicka, “The credibility of dietary advice
formulated by ChatGPT: Robo-diets for people with food allergies,”
Nutrition, vol. 112, p. 112076, 2023. [Online]. Available: https:
//doi.org/10.1016/j.nut.2023.112076
[6] Z. Ji, N. Lee, R. Frieske, T. Yu, D. Su, Y . Xu, E. Ishii, Y . Bang,
A. Madotto, and P. Fung, “Survey of hallucination in natural language
generation,”ACM Computing Surveys, vol. 55, no. 12, pp. 1–38, 2023.
[Online]. Available: https://doi.org/10.1145/3571730
[7] W. Walters and E. Wilder, “Fabrication and errors in the bibliographic
citations generated by ChatGPT,”Scientific Reports, vol. 13, p. 14045,
2023. [Online]. Available: https://doi.org/10.1038/s41598-023-41032-5
[8] K. Wu, E. Wu, K. Wei, A. Zhang, A. Casasola, T. Nguyen,
S. Riantawan, P. Shi, D. Ho, and J. Zou, “An automated framework
for assessing how well LLMs cite relevant medical references,”
Nature Communications, vol. 16, p. 3615, 2025. [Online]. Available:
https://doi.org/10.1038/s41467-025-58551-6
[9] K. Singhal, S. Azizi, T. Tuet al., “Large language models encode
clinical knowledge,”Nature, vol. 620, pp. 172–180, 2023. [Online].
Available: https://doi.org/10.1038/s41586-023-06291-2
[10] P. Lewis, E. Perez, A. Piktus, F. Petroni, V . Karpukhin, N. Goyal,
H. Küttler, M. Lewis, Yih, W.-t., T. Rocktäschel, S. Riedel, and D. Kiela,
“Retrieval-augmented generation for knowledge-intensive NLP tasks,”
inAdvances in Neural Information Processing Systems, 2020, pp.
9459–9474. [Online]. Available: https://arxiv.org/abs/2005.11401

14
[11] V . Karpukhin, B. O ˘guz, S. Min, P. Lewis, L. Wu, S. Edunov,
D. Chen, Yih, and W.-t., “Dense passage retrieval for open-domain
question answering,” inProceedings of the 2020 Conference on
Empirical Methods in Natural Language Processing (EMNLP), 2020,
pp. 6769–6781. [Online]. Available: https://doi.org/10.18653/v1/2020.
emnlp-main.550
[12] Y . Gao, Y . Xiong, X. Gao, K. Jia, J. Pan, Y . Bi, Y . Dai, J. Sun,
M. Wang, and H. Wang, “Retrieval-augmented generation for large
language models: A survey,” 2023, arXiv preprint arXiv:2312.10997.
[Online]. Available: https://arxiv.org/abs/2312.10997
[13] C. Zakka, R. Shad, A. Chaurasia, A. Dalal, J. Kim, M. Moor, R. Fong,
C. Phillips, K. Alexander, E. Ashleyet al., “Almanac - Retrieval-
augmented language models for clinical medicine,”NEJM AI, vol. 1,
no. 2, 2024. [Online]. Available: https://doi.org/10.1056/AIoa2300068
[14] A. Lozano, S. Fleming, C.-C. Chiang, and N. Shah, “Clinfo.ai:
An open-source retrieval-augmented large language model system for
answering medical questions using scientific literature,” inPacific
Symposium on Biocomputing, 2024, pp. 8–23. [Online]. Available:
https://doi.org/10.1142/9789811286421_0002
[15] G. Xiong, Q. Jin, Z. Lu, and A. Zhang, “Benchmarking retrieval-
augmented generation for medicine,” inFindings of the Association for
Computational Linguistics: ACL 2024, 2024, pp. 6233–6251. [Online].
Available: https://doi.org/10.18653/v1/2024.findings-acl.372
[16] Q. Jin, W. Kim, Q. Chen, D. Comeau, L. Yeganova, W. Wilbur, and
Z. Lu, “MedCPT: Contrastive pre-trained transformers with large-scale
PubMed search logs for zero-shot biomedical information retrieval,”
Bioinformatics, vol. 39, no. 11, p. btad651, 2023. [Online]. Available:
https://doi.org/10.1093/bioinformatics/btad651
[17] H. Trivedi, N. Balasubramanian, T. Khot, and A. Sabharwal,
“Interleaving retrieval with chain-of-thought reasoning for knowledge-
intensive multi-step questions,” inProceedings of the 61st Annual
Meeting of the Association for Computational Linguistics (ACL),
2023, pp. 10 014–10 037. [Online]. Available: https://doi.org/10.18653/
v1/2023.acl-long.557
[18] O. Press, M. Zhang, S. Min, L. Schmidt, N. Smith, and M. Lewis,
“Measuring and narrowing the compositionality gap in language
models,” inFindings of the Association for Computational Linguistics:
EMNLP 2023, 2023, pp. 5687–5711. [Online]. Available: https:
//doi.org/10.18653/v1/2023.findings-emnlp.378
[19] A. Asai, Z. Wu, Y . Wang, A. Sil, and H. Hajishirzi, “Self-RAG:
Learning to retrieve, generate, and critique through self-reflection,” in
International Conference on Learning Representations (ICLR), 2024.
[Online]. Available: https://arxiv.org/abs/2310.11511
[20] S.-Q. Yan, J.-C. Gu, Y . Zhu, and Z.-H. Ling, “Corrective retrieval
augmented generation,” 2024, arXiv preprint arXiv:2401.15884.
[Online]. Available: https://arxiv.org/abs/2401.15884
[21] X. Li, G. Dong, J. Jin, Y . Zhang, Y . Zhou, Y . Zhu, P. Zhang,
and Z. Dou, “Search-o1: Agentic search-enhanced large reasoning
models,” 2025, arXiv preprint arXiv:2501.05366. [Online]. Available:
https://arxiv.org/abs/2501.05366
[22] Y . Shao, Y . Jiang, T. Kanell, P. Xu, O. Khattab, and M. Lam,
“Assisting in writing Wikipedia-like articles from scratch with large
language models,” inProceedings of the 2024 Conference of the
North American Chapter of the Association for Computational
Linguistics (NAACL), 2024, pp. 6252–6278. [Online]. Available:
https://doi.org/10.18653/v1/2024.naacl-long.347
[23] A. Nagori, R. Accorsi Casonatto, A. Gautam, A. Cheruvu, and
R. Kamaleswaran, “Open-source agentic hybrid RAG framework for
scientific literature review,” 2025, arXiv preprint arXiv:2508.05660.
[Online]. Available: https://arxiv.org/abs/2508.05660
[24] G. Xiong, Q. Jin, X. Wang, M. Zhang, Z. Lu, and A. Zhang, “Improving
retrieval-augmented generation in medicine with iterative follow-up
questions,” inPacific Symposium on Biocomputing, 2025, pp. 199–214.
[Online]. Available: https://doi.org/10.1142/9789819807024_0015
[25] Y . Zhang, X. Liu, and F. Murai, “PubMed Reasoner: Dynamic
reasoning-based retrieval for evidence-grounded biomedical question
answering,” 2026, arXiv preprint arXiv:2603.27335. [Online]. Available:
https://arxiv.org/abs/2603.27335
[26] J. Ryan, A. Gumilang, R. Wiliam, and D. Suhartono, “Self-MedRAG:
a self-reflective hybrid retrieval-augmented generation framework
for reliable medical question answering,” 2026, arXiv preprint
arXiv:2601.04531. [Online]. Available: https://arxiv.org/abs/2601.04531
[27] Y . Ning, Y . Sun, L. Luo, Y . Wang, Y . Pan, and H. Lin, “MedTrust-
RAG: Evidence verification and trust alignment for biomedical question
answering,” 2025, arXiv preprint arXiv:2510.14400. [Online]. Available:
https://arxiv.org/abs/2510.14400[28] C. Liu, X. Wei, P. Liu, Y . Shen, Y . Mao, and T. Cui, “BioMedSearch:
A multi-source biomedical retrieval framework based on LLMs,” in
Proceedings of the IEEE International Conference on Bioinformatics
and Biomedicine (BIBM), 2025. [Online]. Available: https://doi.org/10.
1109/BIBM66473.2025.11356779
[29] V . Parameswaran, J. Bernard, A. Bernard, N. Deo, S. Tsung,
K. Lyytinen, C. Sharp, F. Rodriguez, D. Maron, and R. Dash,
“Evaluating large language models and retrieval-augmented generation
enhancement for delivering guideline-adherent nutrition information
for cardiovascular disease prevention: Cross-sectional study,”Journal
of Medical Internet Research, vol. 27, p. e78625, 2025. [Online].
Available: https://doi.org/10.2196/78625
[30] Y . Hou, J. Bishop, H. Liu, and R. Zhang, “Improving dietary
supplement information retrieval: Development of a retrieval-augmented
generation system with large language models,”Journal of Medical
Internet Research, vol. 27, p. e67677, 2025. [Online]. Available:
https://doi.org/10.2196/67677
[31] M. Alkhalaf, P. Yu, M. Yin, and C. Deng, “Applying generative
AI with retrieval augmented generation to summarize and extract
key clinical information from electronic health records,”Journal of
Biomedical Informatics, vol. 156, p. 104662, 2024. [Online]. Available:
https://doi.org/10.1016/j.jbi.2024.104662
[32] I. Azimi, M. Qi, L. Wang, A. Rahmani, and Y . Li, “Evaluation of
LLMs accuracy and consistency in the registered dietitian exam through
prompt engineering and knowledge retrieval,”Scientific Reports,
vol. 15, p. 1506, 2025. [Online]. Available: https://doi.org/10.1038/
s41598-024-85003-w
[33] Z. Yang, E. Khatibi, N. Nagesh, M. Abbasian, I. Azimi, R. Jain, and
A. Rahmani, “ChatDiet: Empowering personalized nutrition-oriented
food recommender chatbots through an LLM-augmented framework,”
Smart Health, vol. 32, p. 100465, 2024. [Online]. Available:
https://doi.org/10.1016/j.smhl.2024.100465
[34] Z. Jiang, R. Zhao, L. Lin, Y . Yu, H. Chen, X. Zhang, X. Xu, Y . Wang,
X. Ma, and E. Ngai, “DietGlance: Dietary monitoring and personalized
analysis at a glance with knowledge-empowered AI assistant,”
ACM Transactions on Computing for Healthcare, 2025, in press,
arXiv:2502.01317. [Online]. Available: https://arxiv.org/abs/2502.01317
[35] L. Simons, P. Murukannaiah, B. Han, and M. Neerincx, “Advanced
RAG-LLM prototype AI on PubMed for cardiac health,” inProceedings
of the 38th Bled eConference, 2025, pp. 265–280. [Online]. Available:
https://doi.org/10.18690/um.fov.4.2025.17
[36] S. Jeong and Y . Suh, “Automatic and user-centered evaluation of
an AI-driven Korean recipe RAG chatbot: Alignment, mismatch, and
actionability,”Electronics, vol. 15, no. 18, p. 4231, 2026. [Online].
Available: https://doi.org/10.3390/electronics15184231
[37] K. Wołk, “Evaluating retrieval-augmented generation variants for
clinical decision support: Hallucination mitigation and secure on-
premises deployment,”Electronics, vol. 14, no. 21, p. 4227, 2025.
[Online]. Available: https://doi.org/10.3390/electronics14214227
[38] S. Es, J. James, L. Espinosa Anke, and S. Schockaert,
“RAGAs: Automated evaluation of retrieval augmented generation,”
inProceedings of the 18th Conference of the European
Chapter of the Association for Computational Linguistics:
System Demonstrations, 2024, pp. 150–158. [Online]. Available:
https://doi.org/10.18653/v1/2024.eacl-demo.16
[39] S. Min, K. Krishna, X. Lyu, M. Lewis, Yih, W.-t., P. Koh, M. Iyyer,
L. Zettlemoyer, and H. Hajishirzi, “FActScore: Fine-grained atomic
evaluation of factual precision in long form text generation,” in
Proceedings of the 2023 Conference on Empirical Methods in Natural
Language Processing (EMNLP), 2023, pp. 12 076–12 100. [Online].
Available: https://doi.org/10.18653/v1/2023.emnlp-main.741
[40] T. Gao, H. Yen, J. Yu, and D. Chen, “Enabling large language
models to generate text with citations,” inProceedings of the
2023 Conference on Empirical Methods in Natural Language
Processing (EMNLP), 2023, pp. 6465–6488. [Online]. Available:
https://doi.org/10.18653/v1/2023.emnlp-main.398
[41] J. Priem, H. Piwowar, and R. Orr, “OpenAlex: A fully-open index
of scholarly works, authors, venues, institutions, and concepts,”
2022, arXiv preprint arXiv:2205.01833. [Online]. Available: https:
//arxiv.org/abs/2205.01833
[42] N. Fukagawa, K. McKillop, P. Pehrsson, A. Moshfegh, J. Harnly,
and J. Finley, “USDA’s FoodData Central: what is it and why
is it needed today?”The American Journal of Clinical Nutrition,
vol. 115, no. 3, pp. 619–624, 2022. [Online]. Available: https:
//doi.org/10.1093/ajcn/nqab397
[43] W. Wang, F. Wei, L. Dong, H. Bao, N. Yang, and M. Zhou,
“MiniLM: Deep self-attention distillation for task-agnostic compression

15
of pre-trained transformers,” inAdvances in Neural Information
Processing Systems, 2020, pp. 5776–5788. [Online]. Available:
https://arxiv.org/abs/2002.10957
[44] N. Reimers and I. Gurevych, “Sentence-BERT: Sentence embeddings
using Siamese BERT-networks,” inProceedings of the 2019 Conference
on Empirical Methods in Natural Language Processing and the
9th International Joint Conference on Natural Language Processing
(EMNLP-IJCNLP), 2019, pp. 3982–3992. [Online]. Available: https:
//doi.org/10.18653/v1/d19-1410
[45] A. Cohan, S. Feldman, I. Beltagy, D. Downey, and D. Weld,
“SPECTER: Document-level representation learning using citation-
informed transformers,” inProceedings of the 58th Annual Meeting of
the Association for Computational Linguistics (ACL), 2020, pp. 2270–
2282. [Online]. Available: https://doi.org/10.18653/v1/2020.acl-main.
207
[46] A. Singh, M. D’Arcy, A. Cohan, D. Downey, and S. Feldman, “SciRepE-
val: A multi-format benchmark for scientific document representations,”
inProceedings of the 2023 Conference on Empirical Methods
in Natural Language Processing (EMNLP), 2023, pp. 5548–5566.
[Online]. Available: https://doi.org/10.18653/v1/2023.emnlp-main.338
[47] G. Cormack, C. Clarke, and S. Büttcher, “Reciprocal rank fusion
outperforms Condorcet and individual rank learning methods,” in
Proceedings of the 32nd International ACM SIGIR Conference on
Research and Development in Information Retrieval, 2009, pp. 758–759.
[Online]. Available: https://doi.org/10.1145/1571941.1572114
[48] R. Nogueira and K. Cho, “Passage re-ranking with BERT,”
2019, arXiv preprint arXiv:1901.04085. [Online]. Available: https:
//arxiv.org/abs/1901.04085
[49] H. Jégou, M. Douze, and C. Schmid, “Product quantization for nearest
neighbor search,”IEEE Transactions on Pattern Analysis and Machine
Intelligence, vol. 33, no. 1, pp. 117–128, 2011. [Online]. Available:
https://doi.org/10.1109/TPAMI.2010.57
[50] J. Johnson, M. Douze, and H. Jégou, “Billion-scale similarity search
with GPUs,”IEEE Transactions on Big Data, vol. 7, no. 3, pp. 535–547,
2021. [Online]. Available: https://doi.org/10.1109/tbdata.2019.2921572
[51] V . Boteva, D. Gholipour, A. Sokolov, and S. Riezler, “A full-text
learning to rank dataset for medical information retrieval,” inAdvances
in Information Retrieval (ECIR 2016), 2016, pp. 716–722. [Online].
Available: https://doi.org/10.1007/978-3-319-30671-1_58
[52] G. Tsatsaronis, G. Balikas, P. Malakasiotiset al., “An overview of
the BIOASQ large-scale biomedical semantic indexing and question
answering competition,”BMC Bioinformatics, vol. 16, p. 138, 2015.
[Online]. Available: https://doi.org/10.1186/s12859-015-0564-6
[53] D. Wadden, S. Lin, K. Lo, L. Wang, M. van Zuylen, A. Cohan,
and H. Hajishirzi, “Fact or fiction: Verifying scientific claims,” in
Proceedings of the 2020 Conference on Empirical Methods in Natural
Language Processing (EMNLP), 2020, pp. 7534–7550. [Online].
Available: https://doi.org/10.18653/v1/2020.emnlp-main.609
[54] Q. Jin, B. Dhingra, Z. Liu, W. Cohen, and X. Lu, “PubMedQA: A dataset
for biomedical research question answering,” inProceedings of the 2019
Conference on Empirical Methods in Natural Language Processing and
the 9th International Joint Conference on Natural Language Processing
(EMNLP-IJCNLP), 2019, pp. 2567–2577. [Online]. Available: https:
//doi.org/10.18653/v1/d19-1259
[55] A. Elgohary, D. Peskov, and J. Boyd-Graber, “Can you unpack that?
Learning to rewrite questions-in-context,” inProceedings of the 2019
Conference on Empirical Methods in Natural Language Processing and
the 9th International Joint Conference on Natural Language Processing
(EMNLP-IJCNLP), 2019, pp. 5917–5923. [Online]. Available: https:
//doi.org/10.18653/v1/D19-1605
[56] K. Järvelin and J. Kekäläinen, “Cumulated gain-based evaluation
of IR techniques,”ACM Transactions on Information Systems,
vol. 20, no. 4, pp. 422–446, 2002. [Online]. Available: https:
//doi.org/10.1145/582415.582418
[57] P. Rajpurkar, J. Zhang, K. Lopyrev, and P. Liang, “SQuAD: 100,000+
questions for machine comprehension of text,” inProceedings of
the 2016 Conference on Empirical Methods in Natural Language
Processing (EMNLP), 2016, pp. 2383–2392. [Online]. Available:
https://doi.org/10.18653/v1/D16-1264
[58] C.-Y . Lin, “ROUGE: A package for automatic evaluation of summaries,”
inText Summarization Branches Out (ACL 2004 Workshop), 2004, pp.
74–81. [Online]. Available: https://aclanthology.org/W04-1013/
[59] K. Papineni, S. Roukos, T. Ward, and W.-J. Zhu, “BLEU:
a method for automatic evaluation of machine translation,” in
Proceedings of the 40th Annual Meeting of the Association for
Computational Linguistics, 2002, pp. 311–318. [Online]. Available:
https://doi.org/10.3115/1073083.1073135[60] T. Zhang, V . Kishore, F. Wu, K. Weinberger, and Y . Artzi, “BERTScore:
Evaluating text generation with BERT,” inInternational Conference
on Learning Representations (ICLR), 2020. [Online]. Available:
https://arxiv.org/abs/1904.09675
[61] J. Zobel, “How reliable are the results of large-scale information
retrieval experiments?” inProceedings of the 21st Annual International
ACM SIGIR Conference on Research and Development in Information
Retrieval, 1998, pp. 307–314. [Online]. Available: https://doi.org/10.
1145/290941.291014
[62] P. Thomas, S. Spielman, N. Craswell, and B. Mitra, “Large language
models can accurately predict searcher preferences,” inProceedings
of the 47th International ACM SIGIR Conference on Research and
Development in Information Retrieval, 2024, pp. 1930–1940. [Online].
Available: https://doi.org/10.1145/3626772.3657707
[63] B. Efron and R. Tibshirani,An Introduction to the Bootstrap.
Chapman and Hall/CRC, 1993. [Online]. Available: https://doi.org/10.
1201/9780429246593
[64] M. Smucker, J. Allan, and B. Carterette, “A comparison of
statistical significance tests for information retrieval evaluation,” in
Proceedings of the 16th ACM Conference on Information and
Knowledge Management (CIKM), 2007, pp. 623–632. [Online].
Available: https://doi.org/10.1145/1321440.1321528
[65] N. Thakur, N. Reimers, A. Rücklé, A. Srivastava, and I. Gurevych,
“BEIR: A heterogeneous benchmark for zero-shot evaluation of
information retrieval models,” inProceedings of the Neural Information
Processing Systems Track on Datasets and Benchmarks, 2021. [Online].
Available: https://arxiv.org/abs/2104.08663
[66] L. Chen, R. Razkenari, Y . Zhou, Y . Tian, R. Ghosh, V . Pappakrishnan,
D. Ahuja, and V . Ravipati, “Is GraphRAG needed? From basic RAG
to graph-/agentic solutions with context optimization,” inProceedings
of the GEM Workshop at ACL 2026, 2026. [Online]. Available:
https://arxiv.org/abs/2606.25656
[67] H. Nori, Y . Lee, S. Zhang, D. Carignan, R. Edgar, N. Fusiet al.,
“Can generalist foundation models outcompete special-purpose tuning?”
Case study in medicine. arXiv:2311.16452, 2023. [Online]. Available:
https://arxiv.org/abs/2311.16452
[68] H. Nori, N. King, S. McKinney, D. Carignan, and E. Horvitz,
“Capabilities of GPT-4 on medical challenge problems,” 2023, arXiv
preprint arXiv:2303.13375. [Online]. Available: https://arxiv.org/abs/
2303.13375
[69] K. Singhal, T. Tu, J. Gottweis, R. Sayres, E. Wulczyn, M. Aminet al.,
“Toward expert-level medical question answering with large language
models,”Nature Medicine, vol. 31, pp. 943–950, 2025. [Online].
Available: https://doi.org/10.1038/s41591-024-03423-7
[70] L. Stuhlmann, M. Saxer, and J. Fürst, “Efficient and reproducible
biomedical question answering using retrieval augmented generation,”
2025, arXiv preprint arXiv:2505.07917. [Online]. Available: https:
//arxiv.org/abs/2505.07917
[71] D. Wadden, K. Lo, L. Wang, A. Cohan, I. Beltagy, and H. Hajishirzi,
“MultiVerS: Improving scientific claim verification with weak
supervision and full-document context,” inFindings of the Association
for Computational Linguistics: NAACL 2022, 2022, pp. 61–76. [Online].
Available: https://doi.org/10.18653/v1/2022.findings-naacl.6
[72] S. Kim, “MedBioRAG: Semantic search and retrieval-augmented
generation with large language models for medical and biological
QA,” 2025, arXiv preprint arXiv:2512.10996. [Online]. Available:
https://arxiv.org/abs/2512.10996
[73] C. Buckley and E. V oorhees, “Retrieval evaluation with incomplete
information,” inProceedings of the 27th Annual International ACM
SIGIR Conference on Research and Development in Information
Retrieval, 2004, pp. 25–32. [Online]. Available: https://doi.org/10.1145/
1008992.1009000
[74] E. V oorhees, T. Alam, S. Bedrick, D. Demner-Fushman, W. Hersh,
K. Lo, K. Roberts, I. Soboroff, and L. Wang, “TREC-COVID:
Constructing a pandemic information retrieval test collection,”ACM
SIGIR Forum, vol. 54, no. 1, pp. 1–12, 2020. [Online]. Available:
https://doi.org/10.1145/3451964.3451965
[75] N. Reimers and I. Gurevych, “The curse of dense low-dimensional
information retrieval for large index sizes,” inProceedings of the
59th Annual Meeting of the Association for Computational Linguistics
and the 11th International Joint Conference on Natural Language
Processing (Short Papers), 2021, pp. 605–611. [Online]. Available:
https://doi.org/10.18653/v1/2021.acl-short.77
[76] C. Clarke and L. Dietz, “LLM-based relevance assessment
still can’t replace human relevance assessment,” 2024, arXiv
preprint arXiv:2412.17156. [Online]. Available: https://doi.org/10.
20736/0002002105

16
[77] G. Faggioli, L. Dietz, C. Clarke, G. Demartini, M. Hagen, C. Hauff,
N. Kando, E. Kanoulas, M. Potthast, B. Stein, and H. Wachsmuth,
“Perspectives on large language models for relevance judgment,” in
Proceedings of the 2023 ACM SIGIR International Conference on
Theory of Information Retrieval (ICTIR), 2023, pp. 39–50. [Online].
Available: https://doi.org/10.1145/3578337.3605136
[78] L. Zheng, W.-L. Chiang, Y . Sheng, S. Zhuang, Z. Wu, Y . Zhuang, Z. Lin,
Z. Li, D. Li, E. Xing, H. Zhang, J. Gonzalez, and I. Stoica, “Judging
LLM-as-a-judge with MT-Bench and Chatbot Arena,” inAdvances in
Neural Information Processing Systems 36, Datasets and Benchmarks
Track, 2023. [Online]. Available: https://doi.org/10.52202/075280-2020

17
SUPPLEMENTARYMATERIAL
TABLE S1
NUTRITION-RELATED LITERATURE IN THE CORPUS AND WHERE THE RELEVANT EVIDENCE SITS.
Part A. Corpus slices (counts exclude paratext and retracted works; about 490 million records).
Slice Works Reviews
Nutrition and Dietetics + Food Science subfields 3.10 M (1.08 M + 2.01 M) 61,227
Above + 104 nutrition/diet/food topics in other fields 7.56 M 191,640
Health, life-science and agriculture fields* 114.3 M n/a
No topic assigned 102.9 M n/a
*Medicine, Nursing, Health Professions, Dentistry, Pharmacology/Toxicology/Pharmaceutics, Immunology and Microbiology, Biochemistry/Genetics/Molecular Biology,
Neuroscience, Veterinary, Agricultural and Biological Sciences.
Part B. Share of gold (relevant) papers that each slice still contains.
Benchmark Gold items Nutrition slice (7.56 M) Health/life/agri slice (114.3 M) Questions with≥1 gold left,
nutrition slice
NFCorpus 114,638 28.9% 87.5% 82.8%
BioASQ 42,267 2.5% 96.7% 7.6%
PubMedQA 999 2.6% 91.7% 2.6%
SciFact 1,134 6.2% 95.6% 5.8%
All 159,038 21.6% 90.0% 31.0%
Gold items are counted per question; every gold paper has an OpenAlex topic (0% are untagged). Of the 3,084 distinct NFCorpus gold papers, 5.9% are in Nutrition and Dietetics
and 2.0% in Food Science; by field, 54.5% are in Medicine, 12.3% Biochemistry/Genetics/Molecular Biology, 7.6% Environmental Science (mainly Health, Toxicology and
Mutagenesis), 6.9% Agricultural and Biological Sciences and 5.9% Nursing. The 104-topic list is provided as a supplementary file (nutrition_topics.csv). The list is keyword-based
and includes a few borderline topics (e.g. soil/plant nutrients, calorimetry), so 7.56 M is an upper estimate.