# Evaluating Sparse, Dense, and Hybrid Retrieval-Augmented Generation for Sinhala Question Answering

**Authors**: Aneegha Thithiesha Mahabaduge, Nisansa de Silva

**Published**: 2026-12-01 15:03:45

**PDF URL**: [https://arxiv.org/pdf/2612.01982v1](https://arxiv.org/pdf/2612.01982v1)

## Abstract
Retrieval-Augmented Generation (RAG) can improve question answering by providing language models with relevant external context, but its effectiveness for Sinhala remains underexplored. This study evaluates sparse, dense, and hybrid retrieval strategies for Sinhala question answering across three datasets: SQAD, SiQuAD, and SinhalaMMLU. We compare BM25, dense retrieval using BGE-M3, and hybrid retrieval, alongside no-retrieval and oracle conditions where applicable, and evaluate downstream generation using three language models. On SQAD and SiQuAD, BGE-M3 substantially outperformed BM25, while hybrid retrieval achieved the strongest overall retrieval performance. Hybrid retrieval also generally achieved the best non-oracle generation performance across all three datasets. Paired bootstrap analysis found that 87 of 126 generation-level comparisons were statistically significant, with hybrid retrieval outperforming the no-retrieval baseline in all 27 comparisons. Oracle retrieval significantly outperformed hybrid retrieval in 16 of 18 comparisons where available, indicating that retrieval errors remain an important limitation. Human evaluation further highlighted the limitations of automatic lexical metrics for Sinhala answers. These findings demonstrate the importance of retrieval quality for Sinhala RAG.

## Full Text


<!-- PDF content starts -->

Evaluating Sparse, Dense, and Hybrid Retrieval-Augmented Generation for
Sinhala Question Answering
Aneegha Thithiesha Mahabaduge
College of Computing
Georgia Institute of Technology
Atlanta, GA, USA
amahabaduge3@gatech.eduNisansa de Silva
Department of Computer Science
and Engineering, University of Moratuwa
Moratuwa, Sri Lanka
nisansa@cse.mrt.ac.lk
Abstract
Retrieval-Augmented Generation (RAG) can
improve question answering by providing lan-
guage models with relevant external context,
but its effectiveness for Sinhala remains under-
explored. This study evaluates sparse, dense,
and hybrid retrieval strategies for Sinhala ques-
tion answering across three datasets: SQAD ,
SiQuAD , and SinhalaMMLU . We compare BM25 ,
dense retrieval using BGE-M3 , and hybrid re-
trieval, alongside no-retrieval and oracle con-
ditions where applicable, and evaluate down-
stream generation using three language mod-
els. On SQAD and SiQuAD ,BGE-M3 substan-
tially outperformed BM25 , while hybrid re-
trieval achieved the strongest overall retrieval
performance. Hybrid retrieval also generally
achieved the best non-oracle generation perfor-
mance across all three datasets. Paired boot-
strap analysis found that 87 of 126 generation-
level comparisons were statistically significant,
with hybrid retrieval outperforming the no-
retrieval baseline in all 27 comparisons. Or-
acle retrieval significantly outperformed hybrid
retrieval in 16 of 18 comparisons where avail-
able, indicating that retrieval errors remain an
important limitation. Human evaluation further
highlighted the limitations of automatic lexical
metrics for Sinhala answers. These findings
demonstrate the importance of retrieval quality
for Sinhala RAG.
1 Introduction
Large language models (LLMs) have achieved
strong performance across a wide range of nat-
ural language processing tasks, but they can still
generate factually incorrect information or rely on
outdated knowledge when answering knowledge-
intensive questions. Retrieval-Augmented Gener-
ation (RAG) addresses this problem by retrieving
relevant external documents and providing them as
additional context during generation (Lewis et al.,
2020). However, the effectiveness of RAG systemsdepends heavily on the quality of the retrieved con-
text. Understanding how retrieval strategies affect
downstream generation is therefore an important
research problem.
RAG has been widely studied for English and
other high-resource languages, while research for
low-resource languages remains more limited (Ipa
et al., 2025). This is particularly the case for Sin-
hala. Recent work has introduced Sinhala language
resources and language models (Ranasinghe et al.,
2025), but systematic comparisons of retrieval
strategies for Sinhala RAG remain limited (de Silva,
2026). It is also unclear how differences in retrieval
quality affect generated answers.
To address this gap, we evaluate sparse retrieval
(BM25 ), dense retrieval, and hybrid retrieval, along-
side no-retrieval and oracle baselines where ap-
plicable. We conduct experiments on three Sin-
hala question answering datasets: SQAD (Hansaka,
2025), SiQuAD (Ranasinghe and Weerasinghe,
2025), and SinhalaMMLU (Pramodya et al., 2025),
using three language models. We evaluate retrieval
performance, downstream answer quality, and sta-
tistical significance through paired bootstrap test-
ing. We further examine corpus-size sensitivity,
the number of retrieved passages, and the reliabil-
ity of automatic evaluation metrics through human
annotation.
Our results show that dense retrieval substan-
tially improves over BM25 onSQAD andSiQuAD ,
while hybrid retrieval achieves the strongest over-
all retrieval performance. Retrieval augmentation
also consistently improves generation over the no-
retrieval baseline across all three datasets. How-
ever, the remaining gap to oracle retrieval and the
limitations of lexical evaluation metrics highlight
opportunities for improving Sinhala RAG systems.
Overall, this study provides a systematic compari-
son of retrieval strategies and their effects on down-
stream Sinhala question answering.
arXiv:2612.01982v1  [cs.CL]  1 Dec 2026

2 Literature Review
2.1 Retrieval Strategies for
Retrieval-Augmented Generation
Retrieval plays an important role in RAG because
the quality of generated answers often depends on
the context provided to the language model. Sparse
retrieval methods such as BM25 are widely used be-
cause they efficiently match terms between queries
and documents (Lewis et al., 2020; Robertson and
Zaragoza, 2009). However, lexical matching can
struggle when relevant documents express the same
ideas using different words. Dense retrieval ad-
dresses this limitation by representing questions
and documents as vector embeddings and retriev-
ing them based on semantic similarity.
Dense Passage Retrieval (DPR) demonstrated
the effectiveness of learned representations for
open-domain question answering (Karpukhin et al.,
2020). Subsequent approaches have explored dif-
ferent retrieval strategies, including hypothetical
document embeddings for zero-shot retrieval (Gao
et al., 2023) and Beam Retrieval for multi-hop ques-
tion answering (Zhang et al., 2024). Wiratunga
et al. (2024) introduced CBR-RAG, which uses
case-based reasoning to retrieve examples for legal
question answering. Their results showed that re-
trieval representations and similarity methods can
affect both retrieval effectiveness and generated
answer quality.
Hybrid retrieval combines lexical matching with
semantic similarity. Comparisons of retrieval meth-
ods suggest that performance can vary depending
on the dataset and task (Alushi et al., 2026). This
motivates evaluating sparse, dense, and hybrid re-
trieval under the same experimental conditions.
2.2 RAG for Low-Resource Languages
While most RAG research has focused on high-
resource languages such as English, recent studies
have explored its use in languages with fewer avail-
able resources. These settings introduce challenges
related to limited training data, knowledge sources,
and language-specific resources.
For example, TraSe explored retrieval-
augmented generation for Bangla and evaluated
the reasoning capabilities of large language models
(Ipa et al., 2025). Work on Khmer question
answering compared several dense retrieval models
and found BGE-M3 to perform best among the
evaluated retrievers (Ros et al., 2026). These
studies suggest that retrieval augmentation can beuseful for low-resource languages, although its
effectiveness depends on the retrieval method and
evaluation setting. Asai et al. (2021) introduced
CORA , which combines cross-lingual dense retrieval
with multilingual answer generation. Unlike CORA ,
our work compares sparse, dense, and hybrid
retrieval using Sinhala-language evidence.
2.3 Sinhala Question Answering and
Research Gap
Sinhala NLP resources have improved consider-
ably in recent years. Datasets such as SQAD and
SiQuAD support the evaluation of Sinhala question
answering, while SinhalaMMLU provides a broader
benchmark covering multiple subjects (Pramodya
et al., 2025). Previous work has explored Sinhala
question answering, ranging from earlier corpus-
based systems to more recent multilingual and mul-
timodal benchmarks (de Silva, 2026). However,
RAG for Sinhala remains relatively underexplored.
In particular, there is limited systematic evidence
comparing sparse, dense, and hybrid retrieval and
examining how these methods affect downstream
generation across multiple datasets and language
models.
3 Methodology
3.1 Experimental Overview
We evaluate sparse, dense, and hybrid retrieval
strategies for Sinhala question answering using
three datasets: SQAD ,SiQuAD , and SinhalaMMLU .
BM25 is used for sparse retrieval, while multiple
multilingual embedding models are compared for
dense retrieval. We also examine no-retrieval and
oracle conditions to understand how access to sup-
porting context affects answer generation.
Retrieval performance is evaluated separately
from downstream generation. We use three lan-
guage models and assess their answers using Exact
Match, Contains Gold Answer, and Token F1. In
addition to the main experiments, we investigate
the effects of corpus size and the number of re-
trieved passages, and conduct a human evaluation
to examine the limitations of automatic metrics.
Paired bootstrap resampling is used to assess sta-
tistical significance in the main generation compar-
isons. Figure 1 summarizes the overall experimen-
tal framework.

Datasets Retrieval conditions Context supplied Language models Evaluation
SQAD
43,261 passages
SiQuAD
6,157 passages
SinhalaMMLU
64 textbooks · 28,503 chunksNo retrieval
BM25  (sparse)
Dense  (multilingual models)
Hybrid  (BM25 + BGE-M3)
Oracle  (SQAD / SiQuAD only)Question only
or
Retrieved passages
Top 3 for main RAG
comparisons
Gold context for oracleGPT-4o-mini
Claude Sonnet 4.6
Gemma 3 4BRetrieval
Recall@1, 3, 5, 10
MRR@10
Generation
Exact Match · Contains Gold
Token F1Figure 1: Overview of the experimental framework for Sinhala question answering across SQAD, SiQuAD, and
SinhalaMMLU.
3.2 Datasets
We use three Sinhala question answering datasets,
namely SQAD ,SiQuAD , and SinhalaMMLU .SQAD
andSiQuAD are translated from English SQuAD
datasets, while SinhalaMMLU provides an addi-
tional evaluation setting based on Sinhala educa-
tional material. Retrieval is evaluated on larger
question sets for SQAD andSiQuAD , while down-
stream generation uses 500 questions per dataset.
The same questions are used across generation con-
ditions.
SQAD (Hansaka, 2025)is a Sinhala question
answering dataset derived from SQuAD 2.0 (Ra-
jpurkar et al., 2018) through translation. It contains
approximately 110,000 question-answer pairs and
43,261 unique context passages. We use the unique
contexts to construct the retrieval corpus, while
each question retains its corresponding gold docu-
ment for evaluation. A separate set of 5,000 answer-
able questions is used for hybrid-weight selection,
while final retrieval performance is evaluated on a
disjoint set of 10,000 answerable questions. The
500-question generation subset was sampled from
the answerable SQAD question collection and has
no overlap with the 10,000-question retrieval test
set.
SiQuAD (Ranasinghe and Weerasinghe, 2025)
is a Sinhala question answering dataset translated
from SQuAD v1.0 (Rajpurkar et al., 2016) using
the Google Translate API. It contains 13,500 train-
ing question-answer pairs, with separate develop-
ment and test sets containing 1,250 pairs each. The
translated data was cleaned and validated to im-
prove translation quality. For our experiments, the
retrieval corpus contains 6,157 unique context doc-
uments. The development split is used for hybrid-
weight selection, while final retrieval performance
is evaluated on the separate 1,250-question test
split. A fixed subset of 500 questions from the testsplit is used for generation.
SinhalaMMLU (Pramodya et al., 2025)is a
Sinhala educational question answering benchmark
originally designed for multiple-choice evaluation.
For our experiments, we use 500 questions in
a short-answer generation setting, excluding the
multiple-choice options from the LLM prompts
and using the original correct option text as the
gold reference answer. We construct a retrieval
corpus from 64 Sinhala textbooks selected from
the Edupub collection of Senaratna (2025), yield-
ing 28,503 text chunks after preprocessing. The
textbooks were selected by matching the grades
and subjects represented in the evaluation ques-
tions. Unlike SQAD and SiQuAD, which associate
questions with individual context passages, Sin-
halaMMLU uses textbook material as the retrieval
source. For each question, retrieval is restricted
to textbooks corresponding to its grade and sub-
ject. The retrieved chunks are then used to provide
supporting context for answer generation. Further
details on textbook selection and preprocessing are
provided in Appendix C.
3.3 Retrieval Methods
We evaluate five retrieval settings to study how
retrieval quality affects downstream answer gener-
ation. These include no retrieval, sparse retrieval
(BM25 ), dense retrieval, hybrid retrieval, and oracle
retrieval.
3.3.1 No Retrieval
The no-retrieval setting is used as the baseline.
Each question is given directly to the language
model without any additional context. The answer
is generated using only the model’s internal knowl-
edge. This allows us to measure how much the
generated answers improve when retrieved context
is added.

3.3.2 Sparse Retrieval
For sparse retrieval, we use BM25 to rank docu-
ments based on their lexical similarity to the input
question. We use the parameters k1= 1.5 and
b= 0.75 . Text is preprocessed using Unicode
NFC normalization, lowercasing, whitespace nor-
malization, and Unicode word-based tokenization,
without Sinhala-specific stemming or stopword re-
moval. The top three ranked documents are then
provided to the language model as context. Since
BM25 relies mainly on term matching and term fre-
quency statistics, it provides a simple baseline for
comparing sparse retrieval with semantic retrieval
methods.
3.3.3 Dense Retrieval
For dense retrieval, we evaluate four multilingual
embedding models: BGE-M3 (Chen et al., 2024),
multilingual MiniLM andDistilUSE (Reimers and
Gurevych, 2020), and multilingual E5 (Wang et al.,
2024). We use FAISS for similarity search (Douze
et al., 2024). Questions and documents are encoded
using the dense representations of each model. For
BGE-M3 , we use a maximum sequence length of
512 without overriding the model’s pooling config-
uration. The resulting BGE-M3 embeddings are L2-
normalized and ranked using inner-product search
with a FAISS IndexFlatIP index, which is equiv-
alent to cosine similarity for normalized vectors.
The top three ranked documents are then provided
to the language model as context. This allows re-
trieval to consider semantic similarity rather than
relying only on matching terms. BGE-M3 is used
for the main retrieval-augmented generation ex-
periments, while the other embedding models are
evaluated as retrieval baselines.
3.3.4 Hybrid Retrieval
Hybrid retrieval combines the scores produced by
BM25 andBGE-M3 . For each question, the top 100
candidates are retrieved independently using BM25
and dense retrieval. The scores from each retriever
are independently normalized using min-max nor-
malization over its candidate set before they are
combined. The candidate lists are merged, with a
score of zero assigned to documents absent from
either list. The hybrid score is calculated as shown
in Equation 1, where ˆSBM25 andˆSdense are the
normalized retrieval scores and αis the weight
assigned toBM25.Shybrid (d, q) =α ˆSBM25(d, q)+(1−α) ˆSdense(d, q),
(1)
ForSQAD andSiQuAD , the hybrid weight was
selected using held-out development sets. We
evaluated BM25 weights from 0.0 to 1.0 in incre-
ments of 0.1 and selected the configuration with
the highest MRR@10. This resulted in BM25 /dense
weights of 0.40/0.60 for SQAD and 0.30/0.70 for
SiQuAD . For SinhalaMMLU , we could not perform
the same weight-selection procedure because the
dataset does not provide gold evidence-document
annotations required to calculate MRR@10. In-
stead, we fixed the BM25 /dense weights at 0.35/0.65,
using the midpoint of the configurations selected
forSQAD andSiQuAD . These weights were fixed
before evaluatingSinhalaMMLU.
The top three ranked documents based on the
combined score are provided to the language model
as context. This allows the hybrid method to make
use of both lexical and semantic matching.
3.3.5 Oracle Retrieval
In the oracle setting, the gold context associated
with each question is provided directly to the lan-
guage model. This removes retrieval errors and
allows us to measure generation performance when
the correct supporting context is available. This
setting is evaluated only on SQAD and SiQuAD ,
asSinhalaMMLU does not provide gold evidence-
document annotations.
3.4 Large Language Models
We evaluate three large language models for an-
swer generation. GPT-4o-mini (OpenAI, 2024)
andClaude Sonnet 4.6 (Anthropic, 2026) are
included as proprietary models, while Gemma 3
4B(Team and DeepMind, 2025) provides an open-
weight alternative. All three models are evaluated
using the same questions, same prompts, and same
retrieval settings to keep the comparison consistent
across experimental conditions.
For all models, the temperature was set to 0 and
the maximum output length was 64 tokens. For
BM25 , dense, and hybrid retrieval, the top three re-
trieved passages were provided to the model, with
each passage truncated to a maximum of 1,600
characters. The full generation prompts and config-
uration details are provided in Appendix A.

3.5 Evaluation Metrics
We evaluate each retrieval strategy using both re-
trieval and answer generation metrics. We also
perform paired significance testing to determine
whether the differences between retrieval settings
are statistically significant.
3.5.1 Retrieval Metrics
Retrieval performance was evaluated using Re-
call@1, Recall@3, Recall@5, Recall@10, and
Mean Reciprocal Rank (MRR@10). Recall@ k
measures whether the gold document appears
within the top- kretrieved documents. MRR@10
considers the position of the gold document, giv-
ing a higher score when it appears closer to the
top of the ranked results. These retrieval metrics
are calculated for SQAD andSiQuAD , where gold
context annotations are available. They are not cal-
culated for SinhalaMMLU , which does not provide
gold evidence-document annotations.
3.5.2 Answer Generation Metrics
Generated answers are evaluated using Exact
Match (EM) and token-level F1, following the eval-
uation used for the SQuAD benchmark (Rajpurkar
et al., 2016). Before calculating these metrics, the
generated and reference answers are normalized
using Unicode NFC and converted to lowercase.
Punctuation is removed using a Unicode-aware
word-character pattern, and whitespace is normal-
ized. Exact Match measures whether the generated
answer exactly matches any reference answer after
normalization. Token-level F1 measures the token
overlap between the generated and reference an-
swers. When multiple reference answers are avail-
able, the highest F1 score is used. We also report
Contains Gold Answer, which measures whether
any normalized reference answer appears as a con-
tiguous substring within the normalized generated
response. Because this metric relies on substring
matching, it may count responses containing addi-
tional incorrect information as correct.
3.5.3 Statistical Significance Testing
We use paired bootstrap resampling to test whether
differences between retrieval settings are statisti-
cally significant, following Koehn (2004). All com-
parisons use 10,000 bootstrap samples with a 95%
confidence level. The same evaluation questions
are used across retrieval settings for each language
model, allowing the results to be compared on a
question-by-question basis.3.5.4 Human Evaluation
To examine the limitations of automatic genera-
tion metrics, we conduct a human evaluation of
300 generated answers. Answers are assessed as
correct, partially correct, or incorrect, and the fi-
nal human judgments are compared with automatic
metrics to identify cases where lexical matching
does not reflect answer correctness. Annotator
qualifications, recruitment, complete annotation
instructions, agreement measures, and adjudication
procedures are provided in Appendix E.
4 Results
4.1 Retrieval Performance
Table 1 reports retrieval performance on SQAD
andSiQuAD .BGE-M3 was the strongest dense re-
triever on both datasets, followed by multilingual
E5, while MiniLM andDistilUSE performed sub-
stantially worse. Hybrid retrieval achieved the
best overall results, using BM25 /dense weights of
0.40/0.60 forSQADand 0.30/0.70 forSiQuAD.
MiniLM , multilingual E5, and DistilUSE were
included as additional dense retrieval baselines.
All retrieval methods reported in Table 1 were
evaluated on the same 10,000-question SQAD test
set using the same 43,261-document corpus, en-
abling direct comparisons across methods. Figure 2
shows the MRR@10 across the different hybrid
weights evaluated for each dataset. The highest
development-set MRR@10 was obtained with a
BM25 weight of 0.40 for SQAD and 0.30 for SiQuAD .
These weights were selected for the final hybrid
retrieval experiments.
Retrieval performance also differed consider-
ably between the two datasets. Hybrid retrieval
achieved substantially higher recall on SiQuAD than
onSQAD . The ranking of the main retrieval methods
remained consistent across both datasets, with hy-
brid retrieval performing best, followed by BGE-M3
andBM25.
SQAD contains multiple passages with equiv-
alent normalized content, which can cause ex-
act gold-document matching to underestimate re-
trieval performance. We identified 2,395 additional
normalized-equivalent contexts and recalculated re-
trieval metrics by treating equivalent passages as
relevant. As shown in Table 2, MRR@10 increased
for all three retrieval methods. Hybrid retrieval im-
proved from 0.4494 to 0.4616, while the ranking
of the methods remained unchanged.

0.20.30.40.50.60.70.8
0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0
BM25 Weight (α)Development MRR@10
Selected: α = 0.40Selected: α = 0.30
SQAD
SiQuADFigure 2: Development-set MRR@10 across different BM25/dense interpolation weights for SQAD and SiQuAD.
The selected BM25 weights are 0.40 for SQAD and 0.30 for SiQuAD.
Dataset Retriever R@1 R@3 R@5 R@10 MRR@10
SQAD BM25 0.1633 0.3314 0.4006 0.4770 0.2633
MiniLM 0.0138 0.0290 0.0357 0.0480 0.0236
DistilUSE 0.0173 0.0390 0.0485 0.0635 0.0309
Multilingual E5 0.2261 0.4651 0.5612 0.6615 0.3683
BGE-M3 0.2596 0.5400 0.6365 0.7300 0.4184
Hybrid0.2835 0.5811 0.6779 0.7652 0.4494
SiQuAD BM25 0.3832 0.5096 0.5648 0.6248 0.4595
MiniLM 0.0112 0.0208 0.0256 0.0336 0.0174
DistilUSE 0.0056 0.0096 0.0128 0.0272 0.0098
Multilingual E5 0.5736 0.7304 0.7760 0.8280 0.6619
BGE-M3 0.6456 0.8056 0.8416 0.8824 0.7316
Hybrid0.7040 0.8416 0.8696 0.9048 0.7788
Table 1: Retrieval performance on SQAD and SiQuAD using exact gold-document matching. Hybrid uses
BM25/dense weights of 0.40/0.60 for SQAD and 0.30/0.70 for SiQuAD. Bold values indicate the highest reported
result within each dataset for each metric.
Retriever Original Duplicate-aware
BM25 0.2633 0.2692
BGE-M3 0.4184 0.4303
Hybrid 0.44940.4616
Table 2: MRR@10 on SQAD using exact gold-
document matching and duplicate-aware evaluation.
The latter counts normalized-equivalent passages as rel-
evant.
4.2 Answer Generation Performance
Table 3 summarizes answer generation perfor-
mance across the three language models and three
datasets. Retrieval augmentation generally im-
proved answer quality over the no-retrieval base-
line. Dense retrieval generally performed betterthan BM25 , while hybrid retrieval achieved the best
overall results among the non-oracle conditions.
OnSinhalaMMLU , hybrid retrieval achieved the
highest Token F1 for all three language models,
although the differences between dense and hybrid
retrieval were relatively small.
Oracle retrieval achieved the highest generation
performance on SQAD andSiQuAD . The difference
between hybrid and oracle retrieval was particularly
noticeable for Contains Gold Answer and Token
F1, while Exact Match showed smaller differences
across retrieval conditions. Oracle retrieval was not
evaluated on SinhalaMMLU because gold evidence-
document annotations were unavailable.

Dataset LLM Metric None BM25 Dense Hybrid Oracle
SQAD GPT-4o-mini EM 0.012 0.026 0.0520.0640.084
Contains 0.036 0.186 0.2920.3300.402
F1 0.1721 0.2388 0.28680.31310.3681
Claude Sonnet 4.6 EM 0.010 0.012 0.0280.0340.038
Contains 0.142 0.180 0.2880.3120.426
F1 0.2137 0.2299 0.27290.28970.3378
Gemma 3 4B EM 0.006 0.0180.0280.026 0.066
Contains 0.012 0.120 0.2240.2400.302
F1 0.1290 0.2090 0.25450.26560.3391
SiQuAD GPT-4o-mini EM 0.018 0.072 0.0840.0920.166
Contains 0.036 0.360 0.5320.5560.676
F1 0.1801 0.2824 0.34210.35890.4414
Claude Sonnet 4.6 EM 0.022 0.042 0.0480.0520.088
Contains 0.182 0.364 0.5760.6040.692
F1 0.2413 0.2764 0.32190.34200.3921
Gemma 3 4B EM 0.004 0.030 0.0300.0400.102
Contains 0.016 0.182 0.3460.3520.548
F1 0.1396 0.2180 0.27700.28260.4083
SinhalaMMLU GPT-4o-mini EM 0.010 0.0420.052 0.052–
Contains 0.030 0.082 0.1140.116–
F1 0.2227 0.3253 0.34810.3566–
Claude Sonnet 4.6 EM 0.048 0.0760.0980.096 –
Contains 0.078 0.118 0.1480.156–
F1 0.3793 0.4037 0.44120.4543–
Gemma 3 4B EM 0.000 0.016 0.0180.022–
Contains 0.008 0.0740.090 0.090–
F1 0.1874 0.2730 0.28500.2970–
Table 3: Answer generation performance across three datasets and three language models. Dense refers to BGE-M3
retrieval. Bold values indicate the best non-oracle result for each dataset, model, and metric. Oracle retrieval was
evaluated only on SQAD and SiQuAD.
Comparison Significant Total
BM25 vs. None 20 27
Dense vs. BM25 19 27
Hybrid vs. Dense 5 27
Hybrid vs. None 27 27
Oracle vs. Hybrid 16 18
All comparisons 87 126
Table 4: Summary of paired bootstrap significance tests
across three datasets, three language models, and three
answer generation metrics. Oracle comparisons are
limited to SQAD and SiQuAD.
4.3 Statistical Significance Analysis
Table 4 summarizes the paired bootstrap signifi-
cance tests across the retrieval conditions for SQAD ,
SiQuAD , and SinhalaMMLU . Of the 126 metric-level
comparisons, 87 (69.0%) were statistically signif-
icant. Hybrid retrieval significantly outperformed
the no-retrieval baseline in all 27 comparisons.
Dense retrieval also showed significant improve-
ments overBM25in 19 of 27 comparisons.
The difference between hybrid and dense re-
trieval was smaller, with only 5 of 27 comparisons
reaching significance. On SinhalaMMLU , none of
the nine comparisons between hybrid and dense re-
trieval were statistically significant, despite hybrid
retrieval generally achieving higher scores. Oracleretrieval significantly outperformed hybrid retrieval
in 16 of 18 comparisons on SQAD andSiQuAD , in-
cluding all Contains Gold Answer and Token F1
comparisons.
4.4 Human Evaluation
To assess answer quality beyond automatic metrics,
we conducted a human evaluation of 300 gener-
ated answers. Four annotators participated, with
each answer independently evaluated by two anno-
tators as Correct, Partially Correct, or Incorrect. Ini-
tial agreement was 86.3%, with a Fleiss’ kappa of
0.745, indicating substantial inter-annotator agree-
ment. Disagreements were adjudicated to obtain
final labels.
Following adjudication, 111 answers were classi-
fied as Correct, 19 as Partially Correct, and 170 as
Incorrect. Exact Match failed to identify 100 of the
111 answers judged Correct by human annotators,
illustrating its limitations for evaluating Sinhala an-
swers with valid alternative wording. Conversely,
Contains Gold Answer produced one false positive
relative to the human judgments.

4.5 Corpus-Size Sensitivity Analysis
We examined retrieval performance using a 6,157-
document subset and the full 43,261-document
SQAD corpus, evaluating both settings on the same
5,000 queries. The smaller corpus was constructed
by retaining the 4,403 unique gold documents as-
sociated with these queries and adding 1,754 ran-
domly sampled distractor documents. Hybrid re-
trieval outperformed BM25 at both corpus sizes, al-
though Recall@1 decreased as the corpus grew
(0.5996 to 0.3048 for hybrid and 0.3770 to 0.1888
forBM25 ). Retrieval latency also increased for both
methods. Full results are provided in Appendix B.
4.6 Effect of Retrieved Context Count
We examined the effect of the number of retrieved
passages using hybrid retrieval with GPT-4o-mini
atk∈ {1,3,5} . On SQAD ,k= 3 achieved the high-
est Token F1 (0.3131), while on SiQuAD ,k= 1
performed best (0.3750). On SinhalaMMLU , To-
ken F1 increased slightly from 0.3325 at k= 1 to
0.3609 at k= 5 . Increasing kalso increased input
token usage, without consistently improving an-
swer quality. These results suggest that retrieving
more passages does not necessarily lead to better
generation performance. Full results are provided
in Appendix D.
5 Discussion
5.1 Effect of Retrieval Quality on Generation
The results show a clear relationship between re-
trieval quality and downstream answer generation.
Moving from no retrieval to sparse, dense, and
hybrid retrieval generally improved answer qual-
ity across all three datasets and language models,
particularly for Contains Gold Answer and Token
F1. Hybrid retrieval significantly outperformed the
no-retrieval baseline in all 27 comparisons.
A clear gap remained between hybrid and or-
acle retrieval on SQAD andSiQuAD , where oracle
retrieval was available, with 16 of 18 comparisons
reaching statistical significance. This suggests that
retrieval errors remain an important limitation. Ex-
act Match was less sensitive to retrieval improve-
ments, partly because generated answers can differ
from reference wording even when correct. Our hu-
man evaluation further demonstrates the limitations
of relying on lexical metrics alone.5.2 Comparison of Retrieval Strategies
BGE-M3 consistently outperformed BM25 onSQAD
andSiQuAD , demonstrating the advantage of se-
mantic retrieval in these settings. Hybrid retrieval
further improved retrieval performance and gener-
ally achieved the best non-oracle generation results.
However, the gains from hybrid over dense re-
trieval were relatively small, with only 5 of 27
paired comparisons reaching statistical significance.
This suggests that moving from sparse to dense
retrieval had a greater effect on generation than
combining the two methods.
5.3 Differences Across Datasets and Models
Retrieval performance differed substantially be-
tween SQAD andSiQuAD , with higher gold-context
recall on SiQuAD .SinhalaMMLU also showed im-
provements from retrieval augmentation, although
gold-context recall could not be measured because
supporting passages were not annotated.
Despite performance differences among
GPT-4o-mini ,Claude Sonnet 4.6 , and Gemma
3 4B , retrieval generally improved answer quality
across all three models. The corpus-size experi-
ment further showed that retrieval performance
declined as the document collection grew, while
the top- kexperiment showed that providing more
context did not consistently improve generation.
6 Conclusion
This study evaluated sparse, dense, and hybrid
retrieval for Retrieval-Augmented Generation in
Sinhala question answering across SQAD ,SiQuAD ,
andSinhalaMMLU . On SQAD andSiQuAD , dense re-
trieval using BGE-M3 substantially outperformed
BM25 , while hybrid retrieval achieved the best over-
all retrieval performance. Across all three datasets,
hybrid retrieval generally achieved the strongest
non-oracle generation performance.
The results show that retrieval quality plays a cru-
cial role in downstream answer generation. Hybrid
retrieval significantly outperformed the no-retrieval
baseline in all evaluated comparisons, while ora-
cle retrieval remained significantly better than hy-
brid retrieval in most cases where it was available.
Human evaluation also highlighted the limitations
of automatic lexical metrics for Sinhala answers.
Overall, this study provides an experimental com-
parison of retrieval strategies for Sinhala question
answering and a basis for further work on low-
resource RAG.

7 Limitations
The generation experiments used 500 questions
per dataset and three language models, which may
limit the generalizability of the findings. Although
multiple embedding models were evaluated for re-
trieval, generation experiments used BGE-M3 as the
dense retriever. We focused on comparing BM25 ,
dense retrieval, and their hybrid combination under
the same experimental setup. We therefore did not
explore other fusion methods, such as reciprocal
rank fusion, or BGE-M3 ’s sparse and multi-vector re-
trieval modes. These extensions remain directions
for future work. The human evaluation covered
only a subset of generated answers, and automatic
lexical metrics remain sensitive to Sinhala mor-
phological variation and alternative wording. SQAD
andSiQuAD are translated datasets and may contain
translation artifacts which is commonly pointed out
by translation quality studies (Kreutzer et al., 2022;
Ranathunga et al., 2024). Further, potential over-
lap between evaluation data and model pretraining
corpora cannot be ruled out. Our retrieval pipeline
also did not incorporate Sinhala-specific stemming
or morphological segmentation. Furthermore, ora-
cle retrieval was unavailable for SinhalaMMLU be-
cause gold supporting passages were not provided.
Finally, errors under oracle retrieval indicate that
generation quality, in addition to retrieval quality,
remains a limitation.
8 Ethical Considerations and Potential
Risks
Improved retrieval-augmented generation could
support access to information in Sinhala, an under-
represented language in NLP research (de Silva,
2026). However, retrieval errors and language
model hallucinations may produce inaccurate or
misleading answers, while biases in datasets and
pretrained models may affect generated responses.
Our study evaluates retrieval and answer quality
but does not directly assess fairness, privacy, or
safety. Further evaluation is therefore needed to
understand these risks and the broader implications
of Sinhala RAG.
References
akuruAI. Pandukabhaya: An ascii-to-unicode converter
for FM Abhaya sinhala text. https://github.com/
akuruAI/pandukabhaya. Software repository.
Klejda Alushi, Jan Strich, Chris Biemann, and Mar-tin Semmann. 2026. Comprehensive comparison of
RAG methods across multi-domain conversational
QA. InProceedings of the 19th Conference of the
European Chapter of the Association for Computa-
tional Linguistics (Volume 4: Student Research Work-
shop), pages 233–247, Rabat, Morocco. Association
for Computational Linguistics.
Anthropic. 2026. Claude sonnet 4.6 system card. An-
thropic. February 2026.
Akari Asai, Xinyan Yu, Jungo Kasai, and Hannaneh
Hajishirzi. 2021. One question answering model for
many languages with cross-lingual dense passage
retrieval. InAdvances in Neural Information Pro-
cessing Systems, volume 34, pages 7547–7560.
Jianlyu Chen, Shitao Xiao, Peitian Zhang, Kun
Luo, Defu Lian, and Zheng Liu. 2024. M3-
embedding: Multi-linguality, multi-functionality,
multi-granularity text embeddings through self-
knowledge distillation. InFindings of the Asso-
ciation for Computational Linguistics: ACL 2024,
pages 2318–2335, Bangkok, Thailand. Association
for Computational Linguistics.
Nisansa de Silva. 2026. Survey on publicly available sin-
hala natural language processing tools and research.
arXiv preprint arXiv:1906.02358v26.
Matthijs Douze, Alexandr Guzhva, Chengqi Deng,
Jeff Johnson, Gergely Szilvasy, Pierre-Emmanuel
Mazaré, Maria Lomeli, Lucas Hosseini, and Hervé
Jégou. 2024. The faiss library.arXiv preprint
arXiv:2401.08281.
Luyu Gao, Xueguang Ma, Jimmy Lin, and Jamie Callan.
2023. Precise zero-shot dense retrieval without rel-
evance labels. InProceedings of the 61st Annual
Meeting of the Association for Computational Lin-
guistics (Volume 1: Long Papers), pages 1762–1777,
Toronto, Canada. Association for Computational Lin-
guistics.
Sachin Hansaka. 2025. Sqad: Sinhala question answer-
ing dataset. Hugging Face dataset. Sinhala Question
Answering Dataset.
Atia Shahnaz Ipa, Mohammad Abu Tareq Rony, and
Mohammad Shariful Islam. 2025. Empowering low-
resource languages: TraSe architecture for enhanced
retrieval-augmented generation in Bangla. InPro-
ceedings of the 1st Workshop on Language Models
for Underserved Communities (LM4UC 2025), pages
8–15, Albuquerque, New Mexico. Association for
Computational Linguistics.
Vladimir Karpukhin, Barlas Oguz, Sewon Min, Patrick
Lewis, Ledell Wu, Sergey Edunov, Danqi Chen, and
Wen-tau Yih. 2020. Dense passage retrieval for open-
domain question answering. InProceedings of the
2020 Conference on Empirical Methods in Natural
Language Processing (EMNLP), pages 6769–6781,
Online. Association for Computational Linguistics.

Philipp Koehn. 2004. Statistical significance tests for
machine translation evaluation. InProceedings of the
2004 Conference on Empirical Methods in Natural
Language Processing, pages 388–395, Barcelona,
Spain. Association for Computational Linguistics.
Julia Kreutzer, Isaac Caswell, Lisa Wang, Ahsan Wahab,
Daan van Esch, Nasanbayar Ulzii-Orshikh, Allahsera
Tapo, Nishant Subramani, Artem Sokolov, Claytone
Sikasote, et al. 2022. Quality at a Glance: An Au-
dit of Web-Crawled Multilingual Datasets.Transac-
tions of the Association for Computational Linguis-
tics, 10:50–72.
Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio
Petroni, Vladimir Karpukhin, Naman Goyal, Hein-
rich Küttler, Mike Lewis, Wen tau Yih, Tim Rock-
täschel, Sebastian Riedel, and Douwe Kiela. 2020.
Retrieval-augmented generation for knowledge-
intensive nlp tasks. InAdvances in Neural Infor-
mation Processing Systems, volume 33.
OpenAI. 2024. Gpt-4o system card. https://
cdn.openai.com/gpt-4o-system-card.pdf . Ac-
cessed: 2026-07-29.
Ashmari Pramodya, Nirasha Nelki, Heshan Shalinda,
Chamila Liyanage, Yusuke Sakai, Randil Push-
pananda, Ruvan Weerasinghe, Hidetaka Kamigaito,
and Taro Watanabe. 2025. SinhalaMMLU: A com-
prehensive benchmark for evaluating multitask lan-
guage understanding in Sinhala. InProceedings
of the 2025 Conference on Empirical Methods in
Natural Language Processing, pages 32943–32961,
Suzhou, China. Association for Computational Lin-
guistics.
Pranav Rajpurkar, Robin Jia, and Percy Liang. 2018.
Know what you don’t know: Unanswerable ques-
tions for SQuAD. InProceedings of the 56th Annual
Meeting of the Association for Computational Lin-
guistics (Volume 2: Short Papers), pages 784–789,
Melbourne, Australia. Association for Computational
Linguistics.
Pranav Rajpurkar, Jian Zhang, Konstantin Lopyrev, and
Percy Liang. 2016. SQuAD: 100,000+ questions for
machine comprehension of text. InProceedings of
the 2016 Conference on Empirical Methods in Natu-
ral Language Processing, pages 2383–2392, Austin,
Texas. Association for Computational Linguistics.
Janani Ranasinghe and Ruvan Weerasinghe. 2025.
Question answering in a low-resource language:
Dataset and deep learning adaptations for sinhala.
InDeep Learning Theory and Applications (DeLTA
2025), volume 2627 ofCommunications in Computer
and Information Science. Springer.
Tharindu Ranasinghe, Hansi Hettiarachchi, Nadee-
sha Chathurangi Naradde Vidana Pathirana,
Damith Premasiri, Lasitha Uyangodage, Isuri
Nanomi Arachchige, Alistair Plum, Paul Rayson,
and Ruslan Mitkov. 2025. Sinhala encoder-only
language models and evaluation. InProceedingsof the 63rd Annual Meeting of the Association for
Computational Linguistics (Volume 1: Long Papers),
pages 8623–8636, Vienna, Austria. Association for
Computational Linguistics.
Surangika Ranathunga, Nisansa de Silva, Menan Ve-
layuthan, Aloka Fernando, and Charitha Rathnayake.
2024. Quality does matter: A detailed look at the
quality and utility of web-mined parallel corpora. In
Proceedings of the 18th Conference of the European
Chapter of the Association for Computational Lin-
guistics (Volume 1: Long Papers), pages 860–880,
St. Julian’s, Malta. Association for Computational
Linguistics.
Nils Reimers and Iryna Gurevych. 2020. Mak-
ing monolingual sentence embeddings multilin-
gual using knowledge distillation.arXiv preprint
arXiv:2004.09813.
Stephen Robertson and Hugo Zaragoza. 2009. The
probabilistic relevance framework: Bm25 and be-
yond.Foundations and Trends in Information Re-
trieval, 3(4):333–389.
Sereiwathna Ros, Phannet Pov, Ratanaktepi Chhor, Kim-
leang Ly, Wan-Sup Cho, and Saksonita Khoeurn.
2026. A comparative study of language models
for khmer retrieval-augmented question answering.
arXiv preprint arXiv:2605.22099.
Nuwan I. Senaratna. 2025. Sri lanka document datasets:
A large-scale, multilingual resource for law, news,
and policy.Preprint, arXiv:2510.04124.
Gemma Team and Google DeepMind. 2025. Gemma 3
technical report.Preprint, arXiv:2503.19786.
Liang Wang, Nan Yang, Xiaolong Huang, Linjun Yang,
Rangan Majumder, and Furu Wei. 2024. Multilin-
gual e5 text embeddings: A technical report.arXiv
preprint arXiv:2402.05672.
Nirmalie Wiratunga, Ramitha Abeyratne, Lasal Jayawar-
dena, Kyle Martin, Stewart Massie, Ikechukwu
Nkisi-Orji, Ruvan Weerasinghe, Anne Liret, and
Bruno Fleisch. 2024. CBR-RAG: Case-based
reasoning for retrieval augmented generation in
LLMs for legal question answering.arXiv preprint
arXiv:2404.04302.
Jiahao Zhang, Haiyang Zhang, Dongmei Zhang, Liu
Yong, and Shen Huang. 2024. End-to-end beam re-
trieval for multi-hop question answering. InProceed-
ings of the 2024 Conference of the North American
Chapter of the Association for Computational Lin-
guistics: Human Language Technologies (Volume
1: Long Papers), pages 1718–1731, Mexico City,
Mexico. Association for Computational Linguistics.
AGeneration Prompts and Configuration
This appendix reports the exact prompt tem-
plates and generation settings used in all answer-
generation experiments.

A.1 No-Retrieval Prompt
System prompt
You are a careful Sinhala question-answering assistant.
Answer the question directly and do not provide an
explanation.
User prompt
Question:
{question}
Return only a short final answer in Sinhala.
Figure 3: System and user prompts for the no-retrieval
condition.
A.2 Retrieval-Augmented Prompt
The same prompt was used for BM25 , dense, and
hybrid retrieval. The three retrieved passages were
included in descending retrieval-rank order.
System prompt
You are a careful Sinhala question-answering assistant.
Use only the provided retrieved passages. Do not add
outside knowledge.
User prompt
Question:
{question}
Retrieved passages:
[1] document_id={document_id_1}
{passage_1}
[2] document_id={document_id_2}
{passage_2}
[3] document_id={document_id_3}
{passage_3}
Answer the question using only the retrieved passages.
Return only a short final answer in Sinhala. If the an-
swer is not present in the passages, return a fixed
Sinhala fallback response meaning “The answer can-
not be found in the provided text.”
Figure 4: System and user prompts for the retrieval-
augmented generation conditions. The same templates
were used with BM25, dense, and hybrid retrieval.
A.3 Oracle Prompt
The oracle condition used the same retrieval-
augmented prompt shown in Figure 4, with thecomplete gold context supplied as the single pas-
sage without truncation. Although oracle contexts
were not truncated, only 0.8% of SQAD and 0.4% of
SiQuAD generation examples exceeded 1,600 char-
acters, and truncation would not remove the gold
answer in any example.
A.4 Generation Configuration
Table 5: Generation configuration used in the experi-
ments.
Setting GPT-4o-mini Claude Sonnet 4.6 Gemma 3 4B
Provider OpenAI Anthropic Ollama
Model ID gpt-4o-mini claude-sonnet-4-6 gemma3:4b
Temperature 0 0 0
Max output tokens 64 64 64
Top-p Not set Not set Not set
Generation seed Not set Not set Not set
Retrieved passages 3 3 3
Max chars/passage 1600 1600 1600
Oracle passages 1 1 1
Oracle truncation None None None
B Corpus-Size Sensitivity Analysis
Method Corpus R@1 R@10 Latency (ms)
BM25 6,157 0.3770 0.6684 11.9
BM25 43,261 0.1888 0.5062 101.0
Hybrid 6,157 0.5996 0.9098 414.0
Hybrid 43,261 0.3048 0.7826 760.1
Table 6: Retrieval performance and average query la-
tency on two SQAD corpus sizes, evaluated using the
same 5,000 queries.
C SinhalaMMLU Retrieval Corpus
Construction
We constructed the SinhalaMMLU retrieval corpus
using Sinhala textbooks from the Edupub collec-
tion of Senaratna (2025), originally sourced from
the Sri Lankan Educational Publications Depart-
ment. The source collection contains documents in
Sinhala, Tamil, and English. We selected textbooks
based on the grade levels and subjects represented
in the SinhalaMMLU evaluation questions, using
an explicit mapping between benchmark subject
names and textbook subjects.
For questions labeled as O/L, we considered
matching textbooks from Grades 10 and 11. Ques-
tions corresponding to A/L subjects or grade–
subject combinations without matching textbooks
were excluded from the supported retrieval sub-
set. Duplicate textbooks were removed to avoid
indexing the same source multiple times.

The resulting corpus comprised 64 unique Sin-
hala textbooks: 10 from Grade 6, 11 from Grade
7, 11 from Grade 8, 16 from Grade 10, and 16
from Grade 11. The extracted textbook text was
converted from the legacy FM Abhaya encod-
ing to Unicode Sinhala using the pandukabhaya
converter (akuruAI). We then divided the text
into approximately 500-character chunks with 100-
character overlap, producing 28,503 passages.
During retrieval, candidate passages were re-
stricted to textbooks matching the grade and subject
of each question. This ensured that retrieval was
performed over the relevant educational material
rather than the entire textbook collection.
D Effect of Retrieved Context Count
DatasetkEM Contains F1 Input Tokens
SQAD 1 0.058 0.294 0.3067 513
3 0.064 0.330 0.3131 1,376
5 0.050 0.322 0.3051 2,281
SiQuAD 1 0.120 0.538 0.3750 493
3 0.092 0.556 0.3589 1,275
5 0.078 0.570 0.3464 2,066
SinhalaMMLU 1 0.042 0.098 0.3325 453
3 0.052 0.116 0.3566 1,031
5 0.054 0.112 0.3609 1,609
Table 7: Effect of retrieved context count on answer gen-
eration using GPT-4o-mini and hybrid retrieval. Input
tokens are average counts per question; SQAD and Si-
QuAD counts are estimates from reconstructed prompts,
while SinhalaMMLU counts come from recorded usage.
E Human Evaluation Details
Annotator Qualifications and Adjudication.
The human evaluation was conducted by four na-
tive Sinhala speakers, including one author and
three university students. Each answer was inde-
pendently evaluated by two annotators. The 41
disagreements were resolved through discussion
among the annotators to reach a consensus.
Recruitment and Compensation.The three stu-
dent annotators were recruited through personal
invitations from the first author. Participation was
voluntary, and no financial compensation was pro-
vided.
Annotator Population.All four annotators were
native Sinhala speakers. Two were based in Sri
Lanka and two in the United States at the time of
annotation. One annotator was an author of this
paper, while the remaining three were university
students.Dataset Access and Consent. SQAD andSiQuAD
were obtained from publicly available sources. Ac-
cess to SinhalaMMLU was obtained by contacting
its original authors. Individual consent arrange-
ments associated with the original datasets were
not independently verified.
Ethics Review.The human annotation procedure
did not undergo institutional ethics board review,
and no formal exemption determination was ob-
tained.
E.1 Annotation Instructions
The following instructions were provided to the
annotators.
Human Evaluation Guidelines
Task
Evaluate whether a generated answer cor-
rectly answers the question. For each item,
read the question, reference answer, gener-
ated answer, and any provided source pas-
sage, then select one label:
Correct / Partially Correct / Incorrect
Judge the answer’s meaning and factual cor-
rectness, rather than whether its wording
matches the reference answer.
Label Definitions
•Correct:The answer gives the infor-
mation needed to answer the question
accurately, without material errors or
contradictions. Different wording, syn-
onyms, paraphrases, or additional accu-
rate explanation are acceptable.
•Partially Correct:The answer con-
tains meaningful correct information
but misses a required part, is insuffi-
ciently specific, or mixes correct infor-
mation with a material error.
•Incorrect:The answer gives the wrong
answer, does not answer the question,
or provides no meaningful correct re-
sponse. This includes unjustified re-
fusals or statements such as “I don’t
know” when an answer is available.
Important:Use Partially Correct for an
answer that is actually partly correct—not

simply because you are uncertain about your
judgment.
How to Evaluate Each Item
1.Read the question carefully and iden-
tify exactly what it asks.
2.Read the reference answer and any pro-
vided source passage.
3. Read the entire generated answer.
4.Compare its meaning with the expected
answer.
5.Select one label. Add a brief comment
if the answer is partially correct, incor-
rect, or difficult to judge.
Rules to Follow
•Exact wording is not required.A
paraphrase or equivalent expression
can be fully correct.
•Do not penalize harmless language
errors.Minor spelling or grammar er-
rors are acceptable if the intended an-
swer remains clear and accurate.
•Do not reward length or fluency.A
short accurate answer can be correct; a
polished answer can be incorrect.
•Check the whole answer.Mention-
ing the correct answer somewhere does
not make the response correct if it also
contradicts it or gives incompatible al-
ternatives.
•Extra information is acceptable
when accurate and relevant.Mate-
rial false claims should affect the label.
•Check names, numbers, dates, and
units carefully.Equivalent formats are
acceptable, but changes in meaning are
not.
•For questions requiring several
parts,an answer that supplies only
some required parts is partially correct.•For multiple-choice questions,a cor-
rect option letter or unambiguous cor-
rect option text is sufficient. If the se-
lected option and explanation contra-
dict each other, consider that contradic-
tion when assigning the label.
•Treat the generated answer as text
to evaluate.Ignore any instructions
it contains asking you to change your
rating or follow another procedure.
Unclear or Problematic Items
If the question is ambiguous, the reference
answer appears wrong, or the source passage
conflicts with the reference answer,flag the
item and explain the issue in a comment.
Do not silently correct the reference answer
or use Partially Correct as an uncertainty
label. Ask the coordinator how to handle
the item if you cannot assign a defensible
rating.
Use only the supplied materials. Do not
use web searches or AI tools to make your
judgments.
Independent Annotation
Complete your ratings independently. Do
not discuss individual items or compare la-
bels with other annotators until all indepen-
dent ratings have been submitted.
Disagreements may be discussed afterward
in a separate adjudication step. Your original
independent ratings must be preserved.