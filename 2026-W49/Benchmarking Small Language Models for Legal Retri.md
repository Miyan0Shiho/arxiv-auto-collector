# Benchmarking Small Language Models for Legal Retrieval-Augmented Generation: Structural Validity, Citation Compliance, and Inference Efficiency

**Authors**: Bhavya Yajush Awasthi, Amit Khaparde

**Published**: 2026-12-01 06:57:58

**PDF URL**: [https://arxiv.org/pdf/2612.01130v2](https://arxiv.org/pdf/2612.01130v2)

## Abstract
Retrieval-augmented generation (RAG) can condition language-model responses on external evidence, but its usefulness in legal settings depends on more than fluent text generation. This study benchmarks five small language models (SLMs) in a local legal RAG pipeline using BM25 retrieval over the FIRE 2019 Artificial Intelligence for Legal Assistance (AILA) corpus and inference through llama$.$cpp. For each query, the system retrieves prior case documents, constructs a constrained prompt, and evaluates the generated response for structural usability, citation behaviour, and inference efficiency. Citation-grounded response rate is defined as the proportion of queries for which a structurally usable response contains at least one citation to a retrieved document; citation precision separately measures the proportion of extracted citations that refer to retrieved documents. Neither measure verifies whether a cited case substantively supports a legal claim. Qwen2.5-1.5B achieved a structural usability rate of 1.00 but a citation-grounded response rate of 0.16. Llama-3.2-1B achieved a structural usability rate of 0.92 and the highest mean end-to-end throughput (6.21 tokens/s), while Phi-3 Mini Q4 had the highest citation-grounded response rate (0.38) but the greatest mean time to first token (69.11 s). These results show that structural usability, citation behaviour, and inference efficiency are distinct properties of local SLM-based legal RAG. The study provides a controlled comparison under a shared retrieval and generation protocol and highlights the need to evaluate citation behaviour separately from fluency and latency.

## Full Text


<!-- PDF content starts -->

Benchmarking Small Language Models for Legal
Retrieval-Augmented Generation: Structural Validity, Citation
Compliance, and Inference Efficiency
Bhavya Yajush Awasthi1*and Amit Khaparde2
1Department of Computer Science & Engineering, DSEU Okhla II Campus, New Delhi,
India.
2Department of Computer Engineering, DSEU G.B. Pant Okhla I Campus, New Delhi,
India.
*Corresponding author(s). E-mail(s): bhavya.yajush@gmail.com;
Contributing authors: amit.r.khaparde@dseu.ac.in;
Abstract
Retrieval-augmented generation (RAG) can condition language-model responses on external evidence,
but its usefulness in legal settings depends on more than fluent text generation. This study benchmarks
five small language models (SLMs) in a local legal RAG pipeline using BM25 retrieval over the FIRE
2019 Artificial Intelligence for Legal Assistance (AILA) corpus and inference through llama.cpp. For
each query, the system retrieves prior case documents, constructs a constrained prompt, and evaluates
the generated response for structural usability, citation behaviour, and inference efficiency. Citation-
grounded response rate is defined as the proportion of queries for which a structurally usable response
contains at least one citation to a retrieved document; citation precision separately measures the
proportion of extracted citations that refer to retrieved documents. Neither measure verifies whether
a cited case substantively supports a legal claim. Qwen2.5-1.5B achieved a structural usability rate
of 1.00 but a citation-grounded response rate of 0.16. Llama-3.2-1B achieved a structural usability
rate of 0.92 and the highest mean end-to-end throughput (6.21 tokens/s), while Phi-3 Mini Q4 had
the highest citation-grounded response rate (0.38) but the greatest mean time to first token (69.11 s).
These results show that structural usability, citation behaviour, and inference efficiency are distinct
properties of local SLM-based legal RAG. The study provides a controlled comparison under a shared
retrieval and generation protocol and highlights the need to evaluate citation behaviour separately
from fluency and latency.
Keywords:Small language models, Retrieval-augmented generation, Legal information retrieval, BM25,
llama.cpp, Citation compliance, On-device inference
1 Introduction
Legal question answering requires systems to
identify relevant precedent and communicate
responses that can be checked against evidence.Retrieval-augmented generation (RAG) addresses
part of this requirement by supplying retrieved
documents to a generator, combining parametric
language-model knowledge with non-parametric
external evidence [1]. However, retrieval does not
1
arXiv:2612.01130v2  [cs.AI]  2 Dec 2026

guarantee that a generated answer will use the
supplied documents faithfully. A response may
be fluent and structurally complete while citing
cases that were not retrieved, omitting relevant
evidence, or presenting legal claims without ade-
quate support. Recent empirical studies have doc-
umented the risks of unsupported or fabricated
legal claims in language-model outputs, includ-
ing in commercial legal research systems that
incorporate retrieval-augmented generation [2, 3].
Small language models (SLMs) are attractive
for local legal RAG because they can run on
consumer hardware without requiring queries and
documents to be sent to a cloud-hosted model.
However, reduced parameter counts and quanti-
zation may affect instruction following, context
handling, and the consistency of generated cita-
tions. It is therefore insufficient to evaluate such
systems only by generation speed or response
readability.
This study evaluates five SLMs in a local
legal RAG pipeline. The system uses BM25
retrieval over the FIRE 2019 AILA corpus, con-
structs prompts from the query and retrieved
case excerpts, and generates answers locally using
llama.cpp. The evaluation considers three dimen-
sions: structural usability, citation behaviour, and
inference efficiency.
The research questions are:
1. How do locally deployed SLMs differ in struc-
tural output quality for legal RAG prompts?
2. How reliably do generated citations refer to
cases retrieved for the corresponding query?
3. What trade-offs exist between inference latency
and citation-related output measures?
The central contribution is an evaluation pro-
tocol that treats citation behaviour as a mea-
surable, retrieval-dependent property rather than
assuming that fluent output is grounded. The
study does not evaluate legal correctness or the
substantive faithfulness of generated claims; it
measures structural usability and the relation-
ship between generated citations and the retrieved
document set.2 Related Work
2.1 Legal information retrieval
The FIRE 2019 AILA track established bench-
mark tasks for retrieving prior cases and statutes
from Indian legal materials. It provides Supreme
Court case documents, statutes, situational
queries, and relevance judgments for the retrieval
tasks [4]. The prior-case retrieval task is partic-
ularly relevant to this study because it requires
identifying cases that address situations similar to
a query. Lexical ranking methods remain useful
baselines in information retrieval because they are
comparatively simple, efficient, and reproducible.
BM25 is a widely used probabilistic ranking func-
tion for this purpose [5]. Recent legal retrieval
research continues to explore the relationship
between precedent retrieval, statutory retrieval,
and legal reasoning. The IL-PCSR corpus provides
a common benchmark for prior-case and statute
retrieval in the Indian legal domain [6]. Similarly,
CLERC introduces a large-scale dataset for legal
case retrieval and retrieval-augmented legal analy-
sis, highlighting the importance of evaluating both
retrieval and subsequent legal generation [7].
2.2 Retrieval-augmented generation
RAG systems combine a retriever with a generator
so that responses can be conditioned on exter-
nal documents [1]. In legal applications, retrieved
documents can provide a basis for evidence-linked
answers, but the generator remains responsible
for selecting, interpreting, and referencing that
evidence. A retrieval pipeline may therefore sup-
ply relevant cases while the generator still pro-
duces incomplete or unsupported citations. Work
on attributed RAG outputs further distinguishes
whether a citation is associated with a response
from whether the cited source genuinely supports
the corresponding claim [8]. This distinction moti-
vates the separation of citation presence, citation
precision, and substantive legal correctness in the
present study.Recent RAG evaluation frameworks
have emphasized that system performance should
be assessed across multiple dimensions rather than
through answer generation alone. ARES evaluates
context relevance, answer faithfulness, and answer
relevance, while RAGAS provides a reference-free
framework for assessing retrieval and generation
quality [9, 10]. More recent work has further
2

demonstrated that citation correctness does not
necessarily imply citation faithfulness, since a
model may generate an attribution that appears
compatible with retrieved evidence without gen-
uinely relying on that evidence [8].
2.3 Small language models and local
inference
The evaluated models represent several open-
weight model families spanning approximately 1–4
billion parameters. Phi-3 Mini is a 3.8-billion-
parameter model designed for comparatively
resource-constrained deployment [11]; Llama 3.2
includes lightweight 1B and 3B variants [12]; and
Qwen2.5 is a family of instruction-tuned mod-
els available in multiple parameter sizes [13].
SmolLM2 is a 1.7-billion-parameter model devel-
oped with a data-centric training approach [14],
while TinyLlama is a 1.1-billion-parameter model
designed for compact deployment [15]. Quantized
GGUF models and llama.cpp support local infer-
ence across CPU and GPU configurations [16].
However, local execution introduces trade-offs
among model size, context capacity, generation
stability, and output quality.
2.4 Evaluation of generated legal
text
Recent work has proposed more comprehensive
approaches to evaluating generated text. ARES
distinguishes context relevance, answer faithful-
ness, and answer relevance, while RAGAS pro-
vides automated evaluation metrics for retrieval-
augmented generation [9, 10]. In legal applica-
tions, CLERC demonstrates the need to evalu-
ate whether generated analyses appropriately use
retrieved precedents [7]. Furthermore, citation cor-
rectness and citation faithfulness are distinct: a
cited document may be present in the retrieved
context without genuinely supporting the associ-
ated claim [8]. Legal-domain evaluations have also
documented fabricated or unsupported proposi-
tions in generated legal text [2, 3].
3 System Overview
Figure 1 presents the evaluation pipeline. The sys-
tem processes each AILA query independently: it
retrieves prior cases using BM25, selects the topkdocuments, truncates each case excerpt to a
fixed character budget, constructs a prompt, and
generates a response using a locally loaded SLM.
Fig. 1Evaluation pipeline. BM25 retrieves prior cases for
each AILA query. Retrieved excerpts are assembled into a
prompt and passed to a locally executed SLM. Generated
responses are evaluated for structural usability and citation
behaviour against the retrieved document set.
3.1 Dataset
The study uses the FIRE 2019 AILA legal-
assistance benchmark. The corpus contains 197
Indian statutes, 2,914 prior-case documents, and
50 situational queries with relevance judgments
[4]. The generator evaluation reported here uses all
50 queries in the experimental logs. The original
AILA retrieval protocol distinguishes 10 train-
ing queries from 40 test queries; accordingly, the
generation results in this study should be inter-
preted as a full-query-set experiment rather than
as results on the official 40-query test split alone.
3.2 Retrieval
BM25 is used as the retriever because it is trans-
parent, computationally lightweight, and does not
require an additional embedding model or vector
database. For each query, the system retrieves the
topk= 3 prior cases. Each retrieved case is trun-
cated to at most 1,200 characters before prompt
3

construction. BM25 is a standard lexical ranking
function and provides a reproducible baseline for
document retrieval [5].
Retrieval is held fixed across models. This
design isolates differences in generator behaviour
from differences in retrieval: all models receive the
same retrieved cases for a given query.
3.3 Prompt construction
Each prompt contains:
•A system instruction requiring the model to
answer using only the supplied cases and cite
the cases used.
•The original AILA situational query.
•The retrieved case excerpts, each labelled with
its document identifier.
•An instruction to identify relevant cases and
explain their relevance.
The exact prompt template is provided in
the repository accompanying this manuscript. The
prompt is held constant across models to support
a controlled comparison.
3.4 Local inference
Responses are generated locally using llama.cpp
with quantized GGUF model weights [16]. The
evaluation uses the following generation configu-
ration:
•Context size: 4,096 tokens.
•Maximum new tokens: 160.
•Temperature: 0.1.
•Top-p: 0.9.
•Repeat penalty: 1.15.
•Random seed: 42.
These settings were selected to encourage sta-
ble, concise outputs. They are reported explic-
itly because generation parameters can materially
affect output behaviour and should not be treated
as model-independent.
4 Evaluation Protocol
4.1 Models
The formal benchmark evaluates five SLMs:
•Phi-3 Mini (3.8B parameters) [11].
•Llama-3.2-1B [12].•Qwen2.5-1.5B-Instruct [13].
•SmolLM2-1.7B-Instruct [14].
•TinyLlama-1.1B-Chat [15].
Gemma 2B was considered during preliminary
model selection but was excluded from the for-
mal five-model benchmark. In preliminary runs,
the tested quantized GGUF build exhibited sub-
stantial repetitive generation under the selected
configuration. This observation is reported only
to document model selection; no quantitative
comparison with Gemma is made. Gemma 2 is
described in its technical report as a family that
includes a 2-billion-parameter variant [17].
For reproducibility, the filenames of the GGUF
files downloaded from HuggingFace have been
populated in Table 1 along with their parameter
count and quantization level.
4.2 Inference configuration
All five models were evaluated using the same
retrieval and generation configuration to iso-
late differences in generator behaviour. BM25
retrieved the topk= 3 prior cases for each query.
Each retrieved case was truncated to at most 1,200
characters before prompt assembly. The shared
configuration was:
•Retrieval depth:k= 3.
•Maximum characters per retrieved case: 1,200.
•Context size: 4,096 tokens.
•Maximum newly generated tokens: 160.
•Temperature: 0.1.
•Top-p: 0.9.
•Repeat penalty: 1.15.
•Random seed: 42.
•Generation evaluation set: all 50 AILA queries.
The fixed configuration supports comparabil-
ity across models, but it may not be optimal for
every model. In particular, the 160-token out-
put limit can cause output-budget saturation,
which may affect structural usability and citation
behaviour. The paper therefore reports satura-
tion separately and interprets truncated responses
cautiously.
4.3 Structural usability
A response is considered structurally usable if it
is non-empty and is not flagged by the automated
detectors for degeneration or prompt echo. This
4

Table 1Small language models included in the formal evaluation. All models were run locally using 4-bit quantized
GGUF weights.
Model Name Model Filename Parameters Quantization
Phi-3 Miniphi-3-mini-4k-instruct-q4.gguf3.8B Q4
Llama-3.2 1B InstructLlama-3.2-1B-Instruct-Q4 0.gguf1.0B Q4 0
Qwen-2.5 1.5B Instructqwen2.5-1.5b-instruct-q4 0.gguf1.5B Q4 0
SmolLM2-1.7B-Instructsmollm2-1.7b-instruct-q4 km.gguf1.7B Q4 KM
TinyLlama-1.1B-Chat-v1.0tinyllama-1.1b-chat-v1.0.Q4 0.gguf1.1B Q4 0
operational definition measures whether the out-
put is sufficiently coherent and distinct from the
prompt to be retained for further assessment. It
does not measure legal correctness, the quality
of legal reasoning, or complete compliance with
every semantic instruction. Reaching the genera-
tion limit is recorded separately and does not, by
itself, make a response unusable.
4.4 Citation behaviour
For each generated response, the evaluator
extracts the cited case identifiers and compares
them against the set of documents retrieved for
the corresponding query. Citation behaviour is
evaluated using citation precision and citation-
grounded response rate.
LetR qdenote the set of retrieved case identi-
fiers for queryq, and letC am,qdenote the set of
case identifiers cited in the response generated by
modelm.
Citation precision is defined as:
CP(m) =P
q∈Q|Cam,q∩Rq|P
q∈Q|Cam,q|.(1)
Citation-grounded response rate (CGR) is
defined as:
CGR(m) =1
|Q|X
q∈Q1 
Usable(a m(q)) = 1
∧ |C am(q)∩Rq|>0(2)
Here,1[·] is an indicator function that returns
1 when the specified conditions are satisfied and 0
otherwise. CGR therefore measures the proportion
of evaluated queries for which a model produces
a structurally usable response containing at least
one citation identifier that belongs to the retrieved
document set.Citation precision measures the proportion of
generated citations that refer to retrieved docu-
ments, whereas CGR measures the proportion of
all evaluated queries producing usable responses
with at least one retrieved-document citation.
Neither metric establishes whether a cited
case substantively supports the generated legal
claim. They measure identifier-level correspon-
dence between generated citations and retrieved
documents, rather than semantic citation faithful-
ness [8].
4.5 Inference efficiency
The pipeline records:
•Prompt token count.
•Time to first token (TTFT).
•Generation time.
•Generated token count.
•Tokens per second.
•End-to-end response time.
Latency is reported separately from quality
metrics because a model may generate quickly
while producing structurally unusable or citation-
poor responses. Tokens per second is calculated as
generated tokens divided by total generation time;
because this duration includes TTFT, the measure
is an end-to-end rate rather than a decode-only
rate.
4.6 Output-budget saturation
A response is considered to have reached the
output limit when generation terminates at the
configured maximum of 160 new tokens. Output-
budget saturation is reported because truncation
can affect both structural usability and citation
behaviour. A response that is cut off before com-
pleting its answer or citation section should not
be interpreted as a fully completed response.
5

5 Results
5.1 Aggregate response and citation
measures
Table 2 reports structural usability, citation-
grounded response rate, citation precision,
hallucinated-citation rate, degeneration, prompt
echo, and output-limit saturation. The results
show that structural usability and citation
behaviour are distinct dimensions. Qwen2.5-1.5B-
Instruct achieved a structural usability rate of
1.00, but only 0.16 of its responses were both
usable and associated with at least one retrieved
case identifier. Phi-3 Mini and Llama-3.2-1B had
the highest citation-grounded response rates (0.38
and 0.36, respectively), although these values do
not establish claim-level legal support.
5.2 Normalized cross-metric
comparison
Figure 2 provides a normalized comparison of the
five models across structural usability, citation-
grounded response rate, throughput, time to first
token, and output-limit saturation. The compar-
ison highlights the differences between response
quality and inference efficiency. In particular,
models with higher structural usability do not nec-
essarily achieve higher citation-grounded response
rates or better inference efficiency.
SmolLM2-1.7B-Instruct had the lowest
citation-grounded response rate (0.04) and
returned empty responses for 14% of queries.
TinyLlama-1.1B-Chat had the lowest citation
precision (0.778) and a hallucinated-citation rate
of 0.04. Llama-3.2-1B reached the output limit on
every query, while the other models reached the
limit on between 52% and 92% of queries. These
results indicate that the fixed output budget
affected a substantial fraction of the generated
responses.
5.3 Inference efficiency
Table 3 reports mean and median TTFT, mean
generation time, end-to-end throughput, and
token counts. Llama-3.2-1B had the lowest mean
TTFT (19.85 s) and the highest mean end-to-end
throughput (6.21 tokens/s). Phi-3 Mini Q4 had
the highest mean TTFT (69.11 s) and the lowestthroughput (1.81 tokens/s). These are machine-
specific measurements and should be interpreted
as comparisons under the reported experimental
setup rather than as universal model rankings.
TTFT accounts for approximately 75–83% of
mean generation time across the five models,
indicating that prompt processing is a substan-
tial component of the measured latency. Prompt
token counts range from approximately 1,700 to
2,100 despite the use of the same retrieved text,
reflecting differences in model tokenization. Con-
sequently, TTFT comparisons are not based on
identical token counts, and the observed differ-
ences should not be attributed solely to model
architecture or parameter count.
5.4 Degenerate generation and
model selection
Gemma-2B was not included in the formal results
because the quantized GGUF variant examined
during preliminary testing exhibited severe rep-
etition and did not consistently produce usable
legal responses under the selected generation con-
figuration. This was a qualitative model-selection
observation rather than a controlled evaluation.
The other models also produced some degenerate
outputs, as reflected in the degeneration column of
Table 2. The presence of degenerate outputs illus-
trates why average latency or token throughput
alone is insufficient for evaluating SLMs in legal
RAG.
6 Discussion
The study’s main finding is that inference
speed and readable output do not necessar-
ily imply citation-grounded responses. Qwen2.5-
1.5B-Instruct produced structurally usable out-
puts for all 50 queries, but only a small proportion
of those outputs contained at least one cita-
tion identifier from the retrieved set. In contrast,
Phi-3 Mini and Llama-3.2-1B had higher citation-
grounded response rates, but their outputs still
require substantive assessment before any claim
can be made about legal reliability.
This result has practical implications for legal
RAG systems. A system intended to assist legal
research should not select a generator solely on
the basis of latency or general-purpose benchmark
performance. It should also measure whether the
6

Fig. 2Normalized comparison of the five evaluated SLMs across response-quality and inference metrics. Each metric is
scaled relative to its maximum observed value. Higher values do not uniformly indicate better performance: higher TTFT
indicates greater latency, while a higher output-limit rate indicates more frequent generation truncation.
Table 2Response-quality and citation measures over 50 query outputs per model: structural usability (SU),
citation-grounded response rate (CGR), citation precision (CP), hallucinated-citation rate (HCR), degeneration rate
(DR), prompt-echo rate (PER), and reached-limit rate (RLR). SU excludes empty, degeneration-flagged, and
prompt-echo outputs without penalizing output-limit saturation. CGR is the fraction of queries with a usable answer
containing at least one retrieved case identifier. CP is calculated over extracted citations. HCR is the fraction of outputs
containing at least one citation identifier absent from the retrieved set.
Model SU CGR CP HCR DR PER RLR
Phi-3 Mini Q4 0.92 0.38 1.000 0.00 0.08 0.00 0.86
Llama-3.2-1B 0.92 0.36 0.955 0.02 0.02 0.06 1.00
Qwen2.5-1.5B-Instruct 1.00 0.16 1.000 0.00 0.00 0.00 0.92
SmolLM2-1.7B-Instruct 0.84 0.04 1.000 0.00 0.00 0.02 0.54
TinyLlama-1.1B-Chat 0.92 0.08 0.778 0.04 0.00 0.02 0.52
generator follows evidence constraints imposed by
retrieval. The observed differences among mod-
els show that structural usability and citation
behaviour should be evaluated separately.
Citation precision and citation-grounded
response rate are useful diagnostics because they
can be computed by comparing generated iden-
tifiers with the retrieved evidence set. However,
neither measure is sufficient to establish answer
quality. A response may cite only retrieved cases
while misinterpreting them, omitting a control-
ling precedent, or reaching an unsupported legal
conclusion. This distinction is consistent with
research that separates citation correctness from
genuine citation faithfulness [8]. Legal-domain
studies likewise caution that fluent legal text can
contain fabricated or unsupported propositions
[2].The results suggest that model choice for local
legal RAG should be based on a multi-dimensional
evaluation. Latency, memory use, structural relia-
bility, citation behaviour, and robustness to long
retrieved contexts can vary independently. In
addition, the current measurements are specific
to one hardware and software configuration; the
exact CPU, GPU, RAM, operating system, and
llama-cpp-pythonversion have been reported in
Table 4.
For deployment in privacy-sensitive environ-
ments, local execution can reduce the need to
transmit documents and queries to an external
model service, but it does not by itself ensure
that generated legal content is reliable or that
the complete application has no data-egress path-
way. A local system should therefore include
7

Table 3Inference efficiency over 50 query outputs per model. TTFT and throughput are shown as mean (median);
generation time, prompt tokens, and generated tokens are means. Throughput is end-to-end because generation time
includes TTFT.
ModelTTFT
(s)Generation
time (s)Throughput
(tokens/s)Prompt
tokensGenerated
tokens
Phi-3 Mini Q4 69.11 (67.68) 91.22 1.81 (1.79) 2096.5 159.9
Llama-3.2-1B 19.85 (20.02) 26.51 6.21 (5.99) 1699.6 160.0
Qwen2.5-1.5B-Instruct 25.70 (26.14) 34.29 4.71 (4.67) 1828.1 157.0
SmolLM2-1.7B-Instruct 28.43 (27.64) 35.70 3.17 (3.73) 1915.9 113.7
TinyLlama-1.1B-Chat 27.83 (27.37) 33.59 4.55 (4.55) 2100.0 148.4
Table 4Hardware and software configuration of the
local evaluation machine.
Attribute Details
Exact CPU model13th Gen Intel(R)
Core(TM) i7-1360P
GPU model / VRAM Not Used
System RAM 15.69 GB detected (16 GB
approx.)
Operating system and
versionWindows 10 Home
Python version and
package versionsPython 3.13.5
llama-cpp-python
version0.3.36
retrieval transparency, citation validation, uncer-
tainty communication, and human review before
any output is used in legal decision-making.
7 Limitations
This study has several limitations.
•The evaluation measures structural usability
and citation behaviour, not factual or legal
correctness. No claim is made that struc-
turally usable or citation-grounded responses
are legally accurate.
•Citation matching is based on whether cited
case identifiers appear in the retrieved set. It
does not verify whether a cited case is relevant
or correctly interpreted.
•The prompt and generation settings were held
fixed across models. This supports compara-
bility but may disadvantage models with dif-
ferent preferred instruction formats or context-
handling behaviour.•The maximum output length was 160 new
tokens. This causes output-budget saturation in
a substantial proportion of responses and may
affect structural or citation outcomes.
•The evaluation uses a single hardware and soft-
ware configuration. Results may differ across
CPUs, operating systems, llama.cpp versions,
and quantization formats.
•All 50 AILA queries were included in the gen-
eration experiment, rather than using only the
benchmark’s 40-query test split. The reported
generation figures should therefore not be inter-
preted as official test-split results.
8 Future Work
Future work should extend the evaluation in four
directions.
First, retrieval quality should be evaluated
independently using the AILA relevance judg-
ments, including mean average precision (MAP),
precision atk, and reciprocal rank measures.
These are established measures for evaluating
ranked retrieval systems [18]. This would help
separate retrieval failures from generator failures.
Second, citation matching should be comple-
mented by human evaluation of legal relevance,
factual support, reasoning quality, and potentially
misleading statements. Automated citation checks
can identify references absent from the retrieved
context but cannot determine whether a response
is legally sound.
Third, the study should test sensitivity to
retrieval depth, excerpt length, prompt format,
output budget, and decoding parameters. A fac-
torial design would help identify whether citation
failures arise primarily from retrieval, prompt
construction, context truncation, or generation
behaviour.
8

Fourth, a privacy-preserving preprocessing
layer could be evaluated as a separate controlled
condition. Such a layer should mask sensitive enti-
ties before prompt assembly while preserving legal
facts, case identifiers, statutes, and dates needed
for retrieval and reasoning. Its effectiveness should
be measured using manually annotated evalua-
tion data, not merely the number of redactions
performed.
9 Conclusion
This study presents a local legal RAG benchmark
for five small language models. By holding BM25
retrieval fixed and evaluating structural usability,
citation behaviour, and inference efficiency, the
study shows that these dimensions can diverge
substantially across models.
The results indicate that fast, structurally
usable generation does not necessarily pro-
duce responses that cite the retrieved evidence.
Qwen2.5-1.5B-Instruct achieved the highest struc-
tural usability rate, while Phi-3 Mini had the high-
est citation-grounded response rate and Llama-
3.2-1B showed the strongest observed inference
efficiency. These findings emphasize the need to
evaluate legal RAG systems using task-specific
constraints rather than fluency or speed alone.
Citation matching should be treated as an initial
diagnostic, not as evidence of legal correctness or
claim-level faithfulness.
Future work should extend the protocol with
independent retrieval-quality evaluation, human
assessment of legal reasoning, sensitivity analy-
sis, and a separately evaluated privacy-preserving
preprocessing layer.
Declarations
Funding
No funding was received for conducting this study.
Conflict of interest
The authors have no relevant financial or non-
financial interests to disclose.Ethics approval and consent to
participate
Not applicable. This study used publicly available
FIRE 2019 AILA benchmark data and did not
involve the recruitment or participation of human
subjects.
Consent for publication
Not applicable.
Author contributions
Bhavya Yajush Awasthi contributed to the con-
ceptualization of the study, methodology, exper-
imental design, implementation, analysis, and
manuscript preparation. Amit Khaparde con-
tributed to the project supervision, guidance,
literature review, result analysis and manuscript
review.
Data availability
The FIRE 2019 AILA dataset is publicly available
through its official benchmark release. More infor-
mation is available at https://www.kaggle.com/
datasets/ananyapam7/legalai.
Code availability
The implementation and evaluation code are
available at GitHub Repo https://github.com/
Baddynicki/implementation.
References
[1] Lewis, P., Perez, E., Piktus, A., Petroni, F.,
Karpukhin, V., Goyal, N., K¨ uttler, H., Lewis,
M., Yih, W.-t., Rockt¨ aschel, T., Riedel, S.,
Kiela, D.: Retrieval-augmented generation for
knowledge-intensive NLP tasks. In: Advances
in Neural Information Processing Systems 33
(NeurIPS 2020) (2020). arXiv:2005.11401
[2] Dahl, M., Magesh, V., Suzgun, M., Ho, D.E.:
Large legal fictions: Profiling legal hallucina-
tions in large language models. Journal of
Legal Analysis16(1), 64–93 (2024) https://
doi.org/10.1093/jla/laae003
[3] Magesh, V., Surani, F., Dahl, M., Suzgun, M.,
Manning, C.D., Ho, D.E.: Hallucination-free?
9

assessing the reliability of leading AI legal
research tools. Journal of Empirical Legal
Studies22(2), 216–242 (2025) https://doi.
org/10.1111/jels.12413
[4] Bhattacharya, P., Ghosh, K., Ghosh, S., Pal,
A., Mehta, P., Bhattacharya, A., Majumder,
P.: Overview of the FIRE 2019 AILA track:
Artificial intelligence for legal assistance. In:
FIRE (working Notes), pp. 1–12 (2019)
[5] Robertson, S., Zaragoza, H.: The prob-
abilistic relevance framework: BM25 and
beyond. Foundations and Trends in Infor-
mation Retrieval3(4), 333–389 (2009). doi:
10.1561/1500000019
[6] Paul, S., Ghumare, D., Goyal, P., Ghosh,
S., Modi, A.: IL-PCSR: Legal corpus
for prior case and statute retrieval. In:
Christodoulopoulos, C., Chakraborty, T.,
Rose, C., Peng, V. (eds.) Proceedings of
the 2025 Conference on Empirical Meth-
ods in Natural Language Processing, pp.
14588–14611. Association for Computational
Linguistics, Suzhou, China (2025). https://
doi.org/10.18653/v1/2025.emnlp-main.738
.https://aclanthology.org/2025.emnlp-
main.738/
[7] Hou, A.B., Weller, O., Qin, G., Yang, E.,
Lawrie, D., Holzenberger, N., Blair-Stanek,
A., Van Durme, B.: CLERC: A dataset
for U. S. legal case retrieval and retrieval-
augmented analysis generation. In: Chiruzzo,
L., Ritter, A., Wang, L. (eds.) Findings
of the Association for Computational Lin-
guistics: NAACL 2025, pp. 7913–7928.
Association for Computational Linguistics,
Albuquerque, New Mexico (2025). https://
doi.org/10.18653/v1/2025.findings-naacl.441
.https://aclanthology.org/2025.findings-
naacl.441/
[8] Wallat, J., Heuss, M., De Rijke, M., Anand,
A.: Correctness is not faithfulness in retrieval
augmented generation attributions. In: Pro-
ceedings of the 2025 International ACM
SIGIR Conference on Innovative Concepts
and Theories in Information Retrieval, pp.
22–32. Association for Computing Machinery,New York, NY, USA (2025). https://doi.org/
10.1145/3731120.3744592
[9] Saad-Falcon, J., Khattab, O., Potts, C.,
Zaharia, M.: ARES: An automated eval-
uation framework for retrieval-augmented
generation systems. In: Duh, K., Gomez,
H., Bethard, S. (eds.) Proceedings of the
2024 Conference of the North American
Chapter of the Association for Computa-
tional Linguistics: Human Language Tech-
nologies (Volume 1: Long Papers), pp. 338–
354. Association for Computational Linguis-
tics, Mexico City, Mexico (2024). https:
//doi.org/10.18653/v1/2024.naacl-long.20 .
https://aclanthology.org/2024.naacl-long.20/
[10] Es, S., James, J., Espinosa Anke, L., Schock-
aert, S.: RAGAs: Automated evaluation of
retrieval augmented generation. In: Aletras,
N., De Clercq, O. (eds.) Proceedings of the
18th Conference of the European Chapter
of the Association for Computational Lin-
guistics: System Demonstrations, pp. 150–
158. Association for Computational Lin-
guistics, St. Julians, Malta (2024). https:
//doi.org/10.18653/v1/2024.eacl-demo.16 .
https://aclanthology.org/2024.eacl-demo.16/
[11] Abdin, M., et al.: Phi-3 technical report:
A highly capable language model locally on
your phone (2024) arXiv:2404.14219 [cs.CL]
[12] Meta AI: Llama 3.2 Model Cards
and Prompt Formats. Model doc-
umentation. Accessed 24 November
2026 (2024). https://www.llama.com/
docs/model-cards-and-prompt-formats/
llama3 2/
[13] Qwen Team: Qwen2.5 technical report (2024)
arXiv:2412.15115 [cs.CL]
[14] Ben Allal, L., Lozhkov, A., Bakouch, E., et
al.: SmolLM2: When smol goes big—data-
centric training of a small language model
(2025) arXiv:2502.02737 [cs.CL]
[15] Zhang, P., Zeng, G., Wang, T., Lu, W.:
TinyLlama: An open-source small language
model (2024) arXiv:2401.02385 [cs.CL]
10

[16] ggml-org: llama.cpp: LLM Inference in
C/C++. GitHub repository. Accessed 24
November 2026 (2023). https://github.com/
ggml-org/llama.cpp
[17] Gemma Team: Gemma 2: Improving open
language models at a practical size (2024)
arXiv:2408.00118 [cs.CL]
[18] Manning, C.D., Raghavan, P., Sch¨ utze, H.:
Introduction to Information Retrieval. Cam-
bridge University Press, Cambridge, UK
(2008)
11