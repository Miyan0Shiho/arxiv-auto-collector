# Conflict-Aware Retrieval-Augmented Generation: Knowledge Conflict Detection, Reranking, and Adaptive Context Selection

**Authors**: Alaa Zahweh, Hadi Hasan, Ali Chehab

**Published**: 2026-11-30 15:11:14

**PDF URL**: [https://arxiv.org/pdf/2611.41367v1](https://arxiv.org/pdf/2611.41367v1)

## Abstract
Retrieval-Augmented Generation (RAG) systems retrieve document chunks by semantic similarity alone, with no mechanism to detect when retrieved chunks contradict each other. We extend a conventional PDF-based RAG system with conflict detection at two pipeline stages: at ingestion time, where a new chunk is compared against similar existing chunks by an LLM-as-a-judge and detected conflicts are resolved by the user before the chunk is admitted, and at retrieval time, where conflicts among top-ranked chunks are surfaced as warnings alongside the answer. We also implement two reranking strategies, a point-wise cross-encoder and a list-wise LLM reranker, and a score-cliff rule that sets context length from cross-encoder scores. The ingestion-time judge reaches an F1 of 81.2% on FEVER and 95.0% on SICK sentence pairs. On multi-claim passages its recall holds near 85% while its precision falls from 92% to 82%, on PDF chunk pairs it attains 95.1% precision and 78.7% recall, and it detects 67.4% of real Wikipedia contradictions. Under the standard TREC-DL protocol, with BM25 retrieval over the full MS MARCO collection, both rerankers raise nDCG@10 from 49.1 to 70.6 and are statistically indistinguishable. The score-cliff rule improves context F1 from 0.57 to 0.64 only after recalibration. End to end, on documents with contradictory revisions, the ingestion check cuts contaminated contexts from 85% to 18% of the affected questions, the list-wise reranker outperforms the cross-encoder by 11.6 points of answer accuracy, and the truncation gain does not carry over to answers.

## Full Text


<!-- PDF content starts -->

Conflict-Aware Retrieval-Augmented Generation:
Knowledge Conflict Detection, Reranking, and
Adaptive Context Selection
Alaa Zahweh
Department of Science
Lebanese University
Beirut, Lebanon
alaa.zahwi@st.ul.edu.lbHadi Hasan
Department of Electrical and
Computer Engineering
American University of Beirut
Beirut, Lebanon
hsh24@mail.aub.eduAli Chehab
Department of Electrical and
Computer Engineering
American University of Beirut
Beirut, Lebanon
chehab@aub.edu.lb
Abstract—Retrieval-Augmented Generation (RAG) systems re-
trieve document chunks by semantic similarity alone, with no
mechanism to detect when retrieved chunks contradict each other.
We extend a conventional PDF-based RAG system with conflict
detection at two pipeline stages: at ingestion time, where a new
chunk is compared against similar existing chunks by an LLM-
as-a-judge and detected conflicts are resolved by the user before
the chunk is admitted, and at retrieval time, where conflicts
among top-ranked chunks are surfaced as warnings alongside
the answer. We also implement two reranking strategies, a point-
wise cross-encoder and a list-wise LLM reranker, and a score-
cliff rule that sets context length from cross-encoder scores. The
ingestion-time judge reaches an F1 of 81.2% on FEVER and
95.0% on SICK sentence pairs. On multi-claim passages its recall
holds near 85% while its precision falls from 92% to 82%, on
PDF chunk pairs it attains 95.1% precision and 78.7% recall,
and it detects 67.4% of real Wikipedia contradictions. Under
the standard TREC-DL protocol, with BM25 retrieval over the
full MS MARCO collection, both rerankers raise nDCG@10
from 49.1 to 70.6 and are statistically indistinguishable. The
score-cliff rule improves context F1 from 0.57 to 0.64 only after
recalibration. End to end, on documents with contradictory
revisions, the ingestion check cuts contaminated contexts from
85% to 18% of the affected questions, the list-wise reranker
outperforms the cross-encoder by 11.6 points of answer accuracy,
and the truncation gain does not carry over to answers.
Index Terms—retrieval-augmented generation, knowledge con-
flicts, contradiction detection, large language models, LLM-as-a-
judge, reranking, information retrieval
I. INTRODUCTION
Retrieval-Augmented Generation (RAG) has become a
standard architecture for grounding large language model
(LLM) outputs in external knowledge, particularly in docu-
ment question-answering systems where users upload their
own documents and query them directly. Two properties of
the pipeline determine answer quality: whether the retrieved
chunks are mutually consistent [1], [2], and whether the most
relevant chunks surface [3]. When either property fails silently,
the output can look fluent and well cited while remaining
factually unreliable, a concern that is sharpest in high-stakes
domains such as healthcare [4].Consider an organization whose document repository is
updated over time, for example policy documents, financial
reports, or product specifications revised across fiscal years.
A user who uploads a new specification may unknowingly
introduce information that contradicts a document uploaded
months earlier. A standard RAG system has no way to detect
this: both chunks are semantically similar to a future query,
both may be retrieved, and the LLM must decide, with no
explicit signal, which chunk to trust.
In this work we extend a conventional PDF-based RAG
system along both dimensions. We add conflict detection at
ingestion time, where a new chunk is compared against similar
existing chunks by an LLM-as-a-judge and detected conflicts
are resolved by the user, and at retrieval time, where conflicts
among the top reranked chunks are flagged as warnings.
Between retrieval and generation we implement two reranking
strategies, a point-wise cross-encoder and a list-wise LLM
reranker, and let the reranker scores set the context length.
We evaluate the system at the level of its components and
as a whole: the conflict detector on sentence pairs, multi-
claim passages, real Wikipedia contradictions, and PDF docu-
ments passing through the ingestion path; the rerankers under
the standard TREC-DL protocol over the full MS MARCO
collection; the truncation rule against fixed top-k; and the
assembled pipeline on question answering over a collection
into which contradictory document revisions are uploaded.
Our contributions are (i) a two-stage conflict-detection pipeline
with human-in-the-loop resolution in place of automated ad-
judication; (ii) a characterization of an LLM judge from
sentence pairs to PDF chunks that shows where its precision
and recall are lost; (iii) a comparison of point-wise and list-
wise reranking under the standard protocol, with measured
latency, cost, and failure rates, and an empirical evaluation of
score-cliff truncation that corrects its original setting; and (iv)
an end-to-end evaluation that separates what carries over to
answers from what does not.
arXiv:2611.41367v1  [cs.CL]  30 Nov 2026

II. RELATEDWORK
Knowledge conflicts.Xie et al. [1] showed that coherent
counter-evidence makes models highly receptive to incorrect
external content. Jin et al. [2] and ConflictBank [5] report
availability and confirmation biases and a greater susceptibility
of large models to conflicting evidence, and ClashEval [6]
shows that subtle numerical perturbations mislead models far
more reliably than implausible ones, much as small, hard-
to-detect perturbations mislead deep networks in adversarial
settings [7]. An explicit conflict-detection step is therefore
preferable to relying on the generating model to notice the
disagreement. Resolution methods include Astute RAG [8],
which consolidates internal knowledge with external passages;
TruthfulRAG [9] and FaithfulRAG [10], which model con-
flicts at the level of facts; cross-validation reranking [11];
and BordaRAG [12], which treats aggregation as voting. In
all of them the model resolves the conflict automatically at
generation time, whereas we leave the resolution to a person.
SummaC [13] establishes that NLI-based inconsistency detec-
tion is far more effective at sentence-level than at document-
level granularity, which motivates our pairwise, chunk-level
detector and makes the granularity at which a detector is
evaluated a question in its own right; entity substitution [14]
and WikiContradict [15] provide passage-level conflict data
for that purpose.
Reranking.The supervised multi-stage baseline was estab-
lished by monoBERT/duoBERT [16]. RankGPT [3] introduced
list-wise permutation generation with a sliding window, which
our list-wise reranker follows; PRP [17] reduces ranking to
pairwise comparisons, set-wise methods [18] compare small
candidate sets, FIRST [19] ranks from first-token logits, and
RankZephyr [20] distills list-wise ranking into a small open
model. GenRT [21] argues that reranking and truncation
should be modeled jointly, and an applied study in financial
QA [22] reports that cross-encoder reranking improves answer
correctness. Conflict-resolution work assumes retrieval has
already occurred, while reranking work is evaluated purely on
relevance; we place both concerns in one pipeline and evaluate
them together.
III. METHODOLOGY
The system extends a conventional PDF-based RAG ap-
plication with conflict detection at two pipeline stages and
a configurable reranking stage (Fig. 1). The two conflict-
detection stages are intentionally asymmetric. The ingestion-
time stage isblocking: a conflicting chunk has not yet entered
the knowledge base and can still be withheld. The retrieval-
time stage isadvisory: an answer is already being composed,
and flagging the disagreement is less disruptive than halting
generation.
A. Base Pipeline
Uploaded PDFs are parsed with PyMuPDF, split into
sentence-aligned chunks of at most 1,000 characters, em-
bedded withtext-embedding-3-small, and stored in
Fig. 1. The conflict-aware RAG pipeline.
ChromaDB (cosine similarity) with source and page meta-
data. Database writes, including conflict checks, are serialized
through a single worker, so that two concurrent uploads cannot
each pass the check against a snapshot that omits the other.
At query time a candidate pool of 20 chunks is retrieved,
reranked, cut to a fixed top-5 or truncated adaptively, and
passed togpt-4o-minito generate the answer.
B. Ingestion-Time Conflict Detection and Resolution
Before a new chunk is written to the database, its top-
30 nearest neighbors are retrieved and filtered to cross-file
candidates above a cosine similarity ofτ s= 0.55; same-file
candidates are excluded because overlapping chunks within
one document are expected. Survivors are passed pairwise to
an LLM-as-a-judge (gpt-4o-mini, temperature 0, JSON
output) that returns a verdict, a confidence, and a rationale. The

prompt asks the judge to identify claims about the same entity,
metric, and time period before assessing disagreement, and in-
cludes eight few-shot examples covering direct contradictions,
complementary details, and ambiguous entity-identity cases.
A conflict verdict is accepted above a confidence threshold
ofτc= 0.40, set deliberately low: because a human resolves
every flagged conflict, a false positive costs one extra decision
while a false negative silently admits a real contradiction,
an asymmetry that is most acute where AI systems support
clinical decisions [23], [24]. Section V tests whether this
threshold controls the judge’s operating point.
When conflicts are accepted, the chunk is withheld and all of
its conflicts are grouped into a single review item showing both
texts and the judge’s reasoning. The user may keep the existing
chunk; keep the new chunk, removing the entry it replaces;
keep both, tagging them with a shared conflict-group id so
the disagreement is recognized at retrieval time as deliberately
retained; or supply a custom replacement. Every detection and
resolution event is appended to an audit log.
C. Reranking Strategies
Point-wise cross-encoder:each candidate chunk is scored
jointly with the query bybge-reranker-base[25] in
one batched forward pass; the score is retained with each
chunk and used by adaptive truncation.List-wise LLM rerank-
ing:following RankGPT [3], all candidates are shown to
gpt-4o-miniwith numeric identifiers, and the model out-
puts a ranked permutation. Any identifier the model omits
is appended in its original retrieval order, so a malformed
response never fails the pipeline. The deployed pool of 20
fits in one call; larger pools use the sliding window of [3]
(window 20, step 10).
D. Retrieval-Time Conflict Detection
After reranking, the top five chunks are checked pairwise,
skipping same-file pairs, by a second judge (four few-shot
examples) that requires four conditions simultaneously: the
same entity, the same time period, the same attribute, and
mutually exclusive values. It is intended to be stricter than the
ingestion-time judge, an intent that Section V examines. Pairs
sharing a conflict-group id are reported as known conflicts
without a judge call. Detected conflicts are attached to the
answer as warnings and do not block generation.
E. Adaptive Truncation
The context length is set from the shape of the reranker’s
score distribution. Lets 1≥ ··· ≥s nbe the reranker scores of
the candidate pool (the sigmoid of the cross-encoder logits),
normalized to˜s i= (s i−sn)/(s 1−sn), with the relative drop
between consecutive candidates defined asδ i= 1−˜s i+1/˜si.
The system scans for the firstscore cliff, a relative drop
exceeding a thresholdθ(0.7in the original design), and
truncates there, clipped to between 2 and 10 chunks:
k⋆= clip(min{i:δ i> θ},2,10).(1)
Because˜s n= 0, the last gap always qualifies, so a pool with
no earlier cliff yields the upper bound of ten. The rule appliesto the cross-encoder configuration only: the list-wise reranker
produces a rank position rather than a magnitude.
IV. EXPERIMENTALSETUP
All experiments use a single implementation of the pipeline,
withgpt-4o-mini-2024-07-18at temperature 0 and the
cross-encoder on a laptop CPU (Intel Core Ultra 7 255U, no
GPU). Both judge prompts were adjusted only on development
samples of 150 pairs each from the FEVER and SICK training
data, then frozen; every evaluation set was run once. We report
95% bootstrap confidence intervals (CI) and two-sided paired
randomization tests.
Conflict detectionis evaluated at four levels. (i) Sentence
pairs: 1,050 claim–evidence pairs from thenli_feverdev
split of FEVER [26], [27] (450 REFUTES, 450 SUPPORTS,
150 NOT ENOUGH INFO) and 1,050 pairs from the SICK
test split [28] (450 contradiction, 450 entailment, 150 neutral);
REFUTES and contradiction are conflicts. (ii) Multi-claim
passages (FEVER-MC): for 300 FEVER dev pages with at
least one REFUTES and six SUPPORTS claims, the stored
passage is the opening of the page’s Wikipedia introduc-
tion (4.5 sentences on average) and the incoming passage
concatenatesmhuman-written claims, eithermSUPPORTS
claims or one REFUTES claim amongm−1SUPPORTS
claims, form∈ {1,2,4,6}with pages and stored passages
held fixed (600 pairs perm). (iii) Real contradictions: the
190 WikiContradict [15] instances that involve two distinct
Wikipedia passages (121 explicit, 69 requiring reasoning); all
are conflicts, so only recall is defined. (iv) PDF documents:
from 500 NQ-Swap questions [14], each with a passage
whose answer entity is replaced by another of the same
type, we assemble 100 five-passage documents, each in an
original version and a revised version where two passages
carry the substituted answer, and render all 200 as PDFs (the
revision corpus). They pass through the full ingestion path
(860 chunks), one version of every document first and then
the other, with the order of original and revised randomized
per document. A chunk pair is a gold conflict when its
chunks come from different versions of one document and
both contain the answer mention of a substituted passage.
Rerankingfollows the standard TREC-DL protocol [3]: for
all 43 judged queries of TREC-DL 2019 [29] and all 54
of TREC-DL 2020 [30], the top-100 passages retrieved by
BM25 (Anserini,k 1=0.9,b=0.4) from the full 8.8M-passage
MS MARCO collection [31] are reranked, with unjudged
passages counted as non-relevant. We report nDCG@10 and,
at relevance grade≥2, MRR@10 and P@10, at depth 100
and at depth 20, the deployed pool size. Our BM25 baseline
reproduces the published 50.58 and 47.96 nDCG@10 [3]
exactly.
Truncationis evaluated on the same queries with the BM25
top-20 pool reranked by the cross-encoder, measuring the
precision, recall, and F1 of the selected context against the
relevant passages in the pool. The rule is compared with every
fixedk≤10, with a per-query oracle, and withkandθ
selected on one track and applied to the other.

TABLE I
CONFLICT DETECTION(%). WIKICONTRADICT CONTAINS ONLY
CONFLICTS,SO ONLY RECALL IS DEFINED.
Evaluation setnP R F1
Ingestion-time judge
FEVER, sentence pairs 1,050 79.4 83.1 81.2
SICK, sentence pairs 1,050 95.5 94.4 95.0
FEVER-MC,m=6600 81.9 84.3 83.1
PDF chunk pairs 617 95.1 78.7 86.1
WikiContradict 190 – 67.4 –
Retrieval-time judge
FEVER, sentence pairs 1,050 79.3 81.1 80.2
SICK, sentence pairs 1,050 82.9 99.3 90.4
FEVER-MC,m=6600 80.4 52.0 63.2
WikiContradict 190 – 61.1 –
Top-5 chunk pairs (QA) 2,902 69.2 65.3 67.2
1 2 4 6
Claims in incoming passage (m)0.40.60.81.0Score
0.520.820.840.92(a) FEVER-MC
Ingestion, precision
Ingestion, recall
Retrieval-time, recall
12 4 6 8 10
Context size (passages)0.20.40.60.8Context F1
per-query oracle
cliff, θ=0.1
cliff, θ=0.7fixed top-k(b) Truncation, TREC-DL
Fig. 2. (a) Judge precision and recall as the incoming passage grows from
one to six claims. (b) Context F1 of truncation policies on TREC-DL (BM25
top-20 pool, 97 queries).
End to end, the 500 questions of the revision corpus are
asked against three knowledge bases:clean(original versions
only),unchecked(all uploads admitted), andchecked(after
the ingestion check, with a simulated user who resolves each
true conflict in favor of the original version and marks each
false alarm “keep both”). Of the questions, 200 concern a
substituted passage. An answer is correct if it contains the
original answer and contaminated if it contains the substituted
one.
V. RESULTS
A. Conflict Detection
Sentence pairs.The ingestion-time judge reaches an F1 of
81.2% on FEVER (recall CI 79.5–86.5) and 95.0% on SICK
(Table I). Its false positives concentrate in the ambiguous class:
NOT ENOUGH INFO pairs are flagged 30.7% of the time
against 11.3% for SUPPORTS pairs, and 19 of the 20 false
positives on SICK are neutral pairs.
Multi-claim passages.Recall does not degrade when the
incoming passage carries several claims (Fig. 2(a)): a contra-
diction buried among five consistent claims is found as often
as an isolated one (84.3% against 85.3%). Precision falls from
92.1% to 81.9%, as false positives on consistent passages riseTABLE II
RERANKINGBM25RESULTS ONTREC-DL 2019/2020 (FULL
COLLECTION, 97QUERIES). MRR@10ANDP@10ARE POOLED;S/Q IS
THE MEDIAN TIME PER QUERY, $/1K THEAPICOST PER THOUSAND
QUERIES.
nDCG@10
Run ’19 ’20 All MRR P@10 s/q $/1k
BM25 50.58 47.96 49.12 67.5 37.7 – –
Top-20 reranked (deployed pool size)
Cross-encoder 64.47 60.64 62.34 84.0 47.1 3.7 0
List-wise LLM 63.02 60.63 61.69 84.5 45.1 1.6 0.37
Top-100 reranked
Cross-encoder 72.72 68.82 70.55 85.2 57.7 14.5 0
List-wise LLM 73.58 68.21 70.59 84.2 55.8 15.1 3.31
from 22 to 56 of 300. Multi-claim chunks therefore cost review
effort rather than missed conflicts.
PDF documents.In the ingestion path, 617 chunk pairs
reach the judge (0.72 per chunk), which attains 95.1% pre-
cision and 78.7% recall on them. Of the 396 non-conflicting
pairs, 333 are near-duplicates of unchanged text, 5 of them
flagged, and 63 pair chunks of different documents, 4 of them
flagged. The similarity filter loses one of the 211 conflicting
chunks, so detection is bounded by the judge, and the 173
review items raised for 860 chunks include 7 false alarms. The
judge’s misses are typically chunk pairs identical apart from
one name or number, a difference it notes and then dismisses
as immaterial.
Real contradictions.On WikiContradict the judge detects
67.4% of the contradictions (75.2% of the explicit ones,
53.6% of those requiring reasoning), and only 84.2% of these
independently worded pairs exceed the similarity threshold, so
filter and judge together would intercept 59.5%.
Calibration.Every conflict verdict on FEVER and SICK
carries a self-reported confidence between 0.85 and 0.99, so
the acceptance threshold of 0.40 never changes a verdict. The
recall-leaning behavior is a property of the prompt alone.
Retrieval-time judge.The conjunctive formulation does not
make this judge stricter: it matches the ingestion-time judge
on FEVER and is less precise on SICK, where it flags 49%
of neutral pairs. It is also fragile on multi-claim passages, its
recall falling from 86.3% to 52.0% asmgrows from 1 to
6, because its four-condition format commits it to a single
aligned claim pair.
B. Reranking
Both rerankers improve significantly on BM25 at both
depths (p <10−4, Holm-corrected; Table II): reranking the
top-100 raises pooled nDCG@10 from 49.12 to 70.55 with the
cross-encoder and 70.59 with the list-wise reranker, within the
range reported under this protocol [3]. The two are statistically
indistinguishable at depth 100 (p=0.98) and at depth 20
(p=0.47). They differ operationally. At the deployed depth
one list-wise call is faster than the cross-encoder on a laptop
CPU (median 1.6 s against 3.7 s) but costs $0.37 per thousand

TABLE III
END-TO-END QUESTION ANSWERING ON THE REVISION CORPUS(%).
AFFECTED:THE200QUESTIONS ABOUT A SUBSTITUTED PASSAGE; SUB.:
SUBSTITUTED CHUNK IN THE CONTEXT; CONT.:ANSWER CONTAINS THE
SUBSTITUTED VALUE. CONTEXTS ARE TOP-5UNLESS A CLIFF
THRESHOLD IS GIVEN.
Affected Unaff. All
KB Ranking Sub. Acc. Cont. Acc. Acc.
Clean Dense 0.0 66.5 0.0 64.3 65.2
Cross-encoder (CE) 0.0 62.5 0.0 55.3 58.2
Unchecked Dense 85.0 61.0 3.5 64.0 62.8
Cross-encoder (CE) 69.5 51.0 3.0 56.0 54.0
List-wise LLM 92.0 61.5 3.0 68.3 65.6
CE, cliffθ=0.785.5 54.5 3.5 60.0 57.8
CE, cliffθ=0.172.0 49.0 3.5 54.7 52.4
Checked Dense 18.0 63.5 0.5 63.0 63.2
Cross-encoder (CE) 14.0 56.5 0.5 54.3 55.2
queries; at depth 100 it needs nine sequential calls. It is also
less dependable: at depth 100, 27 of 873 window calls (3.1%)
returned no usable identifier. The cross-encoder has no API
cost and always returns a complete ranking.
C. Truncation
At its original threshold (θ=0.7) the score-cliff rule rarely
acts (Fig. 2(b)): for 84 of the 97 queries no cliff occurs among
the first ten passages and the context is the upper bound of
ten. Its context F1 of 0.569 is indistinguishable from a fixed
top-5 (0.562,p=0.71) and equals the best fixedk(0.569 at
k=6). Withθselected on one track and applied to the other
(0.1 in both directions), the rule keeps 7.2 passages on average
and reaches 0.638, above the fixedkselected the same way
by 0.070 (p <0.001), admitting 2.8 non-relevant passages per
query instead of 4.7. The per-query oracle attains 0.732. We
therefore revise the default toθ=0.1and carry both settings
into the end-to-end experiment.
D. End-to-End Question Answering
Ingestion-time check.Admitting contradictory revisions de-
grades answers to the affected questions (Table III): accuracy
falls from 66.5% to 61.0% with the dense ranking (p=0.054)
and from 62.5% to 51.0% with the cross-encoder ranking
(p <0.001). The generator seldom repeats the substituted
value, consistent with implausible counter-evidence being easy
to reject [6]; it more often declines to answer, abstentions
rising from 32.0% to 42.5% under the cross-encoder ranking
(p <0.001). After the ingestion check with simulated res-
olution, the substituted chunk reaches the context for 18.0%
of the affected questions instead of 85.0%, and contaminated
answers fall from 3.5% to 0.5% (p=0.03). Accuracy moves
toward the clean level, by 2.5 points with the dense ranking
and 5.5 with the cross-encoder, but with 200 questions neither
gain is significant (p=0.33andp=0.051).
Reranking.The two rerankers, tied on TREC-DL, diverge
here. The cross-encoder lowers accuracy relative to the dense
retrieval order, by 7.0 points on the clean knowledge baseand 8.8 on the unchecked one (bothp <0.001), whereas the
list-wise reranker reaches 65.6%, 11.6 points above the cross-
encoder (p <0.001) and 2.8 above the dense order (p=0.10).
The answer-bearing chunk is among the top five for 89.0%
of questions in the dense order, 76.8% after cross-encoder
reranking, and 96.0% after list-wise reranking. The cross-
encoder’s gain over BM25 thus does not transfer to a strong
dense first stage over chunked documents. Chunks that straddle
unrelated passages contribute, but the gap persists when the
answer-bearing chunk is at least 80% on the question’s topic
(in the top five for 82.0% after cross-encoder reranking against
99.2% in the dense order).
Truncation.With the recalibrated threshold the context
averages 5.4 chunks and accuracy does not differ from a fixed
top-5 (52.4% against 54.0%,p=0.42): the context-F1 gain
on TREC-DL does not turn into better answers here. The
original threshold keeps 8.8 chunks and raises accuracy to
57.8% (p=0.03) at 1.7 times the context tokens, a benefit of
more context rather than of adaptive cutting.
Retrieval-time warnings.On the unchecked knowledge base
(the affected questions and 100 unaffected ones), a warning is
raised for 108 of the 134 affected questions whose top five
contain both versions of the asked fact (80.6%), and for 11
of the 76 questions whose top five hold no conflicting pair
(14.5%), at a cost of 9.7 judge calls per query. Over the
2,902 chunk pairs judged, precision is 69.2% and recall 65.3%
(Table I).
VI. DISCUSSION ANDLIMITATIONS
Conflict detection.The ingestion-time judge is reliable when
a contradiction is explicit, and loses recall when passages are
worded independently or are identical apart from one entity; its
false positives come from passages that share a topic without a
comparable claim and multiply with the number of claims per
chunk. Three limits remain. The PDF corpus tests single-entity
substitutions in documents assembled from unrelated passages,
not paraphrased revisions or topically coherent collections
such as educational content repositories [32]. One judge model
was used, so prompt and model effects are confounded. And
because the acceptance threshold proved inert, the system
has no working precision–recall control; a calibrated score
or a second verification pass is needed to tune the review
load. The retrieval-time judge offers no consistent precision
advantage and loses recall on multi-claim chunks, so reusing
the ingestion-time prompt at query time is the better design.
Reranking and truncation.Component and end-to-end re-
sults disagree, and the latter are the more relevant to deploy-
ment: they favor the list-wise reranker for chunked documents,
at the price of an API call and occasional malformed output.
The reranking benchmark uses BM25 as first stage whereas
the deployed system retrieves densely, and the end-to-end
corpus is a single collection whose chunks mix topics. The
recalibrated truncation threshold did not improve answers, so
we claim no downstream benefit for it.
End-to-end evaluation.The simulated user resolves every
true conflict correctly, so the measured effect of the ingestion

check is an upper bound on what a human reviewer would
obtain. Substituted entities are often implausible, which lets
the generator reject them and understates the harm of plausible
contradictions, and answers are scored by string containment.
VII. CONCLUSION
We presented a conflict-aware RAG system that adds con-
tradiction detection at ingestion and retrieval time, human-in-
the-loop resolution, two reranking strategies, and score-based
truncation to a PDF-based pipeline, and evaluated it from
its components to its answers. Several results hold up. An
LLM judge at ingestion time detects contradictions between
PDF chunks with 95.1% precision and 78.7% recall and, with
simulated resolution, cuts contaminated contexts from 85% to
18% of the affected questions. Both rerankers add about 21
nDCG@10 points over BM25 under the standard TREC-DL
protocol, and adaptive truncation, once recalibrated, exceeds
every fixed context size in context F1. Other conclusions
that component benchmarks alone would have suggested do
not hold end to end. The cross-encoder ties with the list-
wise reranker on TREC-DL but falls well behind it, and
behind the unreranked dense order, on chunked documents.
The truncation gain does not reach answer accuracy, and
the accuracy gain from the ingestion check, although in the
expected direction, is not statistically established. Future work
includes a calibrated judge score, a retrieval-time check that
reuses the ingestion-time prompt, rerankers validated against
the deployed first stage, resolution studies with real users,
and conflict corpora with paraphrased and topically coherent
revisions.
REFERENCES
[1] J. Xie, K. Zhang, J. Chen, R. Lou, and Y . Su, “Adaptive chameleon
or stubborn sloth: Revealing the behavior of large language models in
knowledge conflicts,” inProc. Int. Conf. Learn. Representations (ICLR),
2024.
[2] Z. Jinet al., “Tug-of-war between knowledge: Exploring and resolving
knowledge conflicts in retrieval-augmented language models,” inProc.
LREC-COLING, 2024, pp. 16 867–16 878.
[3] W. Sunet al., “Is ChatGPT good at search? Investigating large language
models as re-ranking agents,” inProc. Conf. Empirical Methods Natural
Lang. Process. (EMNLP), 2023, pp. 14 918–14 937.
[4] H. Hasan, S. Salman, A. T. Abou Dargham, A. Mohanna, and A. Chehab,
“Toward trustworthy large language model agents in healthcare,” inProc.
5th Int. Conf. Comput. Netw., Big Data IoT (ICCBI), 2026, pp. 938–945.
[5] Z. Suet al., “ConflictBank: A benchmark for evaluating the influence
of knowledge conflicts in LLMs,”arXiv:2408.12076, 2024.
[6] K. Wu, E. Wu, and J. Zou, “ClashEval: Quantifying the tug-of-war
between an LLM’s internal prior and external evidence,” inAdv. Neural
Inf. Process. Syst., vol. 37, 2024, pp. 33 402–33 422.
[7] H. Hasan, A. Chehab, and R. Tajeddine, “Defending against adaptive
adversarial attacks: A reinforcement learning-based approach to deep
neural network robustness,” inProc. IEEE 5th Int. Multidisciplinary
Conf. Eng. Technol. (IMCET), 2026, pp. 60–66.
[8] F. Wang, X. Wan, R. Sun, J. Chen, and S. O. Arik, “Astute RAG:
Overcoming imperfect retrieval augmentation and knowledge conflicts
for large language models,” inProc. 63rd Annu. Meeting Assoc. Comput.
Linguistics (ACL), 2025, pp. 30 553–30 571.
[9] S. Liu, Y .-M. Shang, and X. Zhang, “TruthfulRAG: Resolving
factual-level conflicts in retrieval-augmented generation with knowledge
graphs,” inProc. AAAI Conf. Artif. Intell., vol. 40, no. 38, 2026, pp.
32 168–32 176.[10] Q. Zhanget al., “FaithfulRAG: Fact-level conflict modeling for context-
faithful retrieval-augmented generation,” inProc. 63rd Annu. Meeting
Assoc. Comput. Linguistics (ACL), 2025, pp. 21 863–21 882.
[11] Q. Wuet al., “Eliminating retrieval knowledge conflicts: Cross-
validation re-ranking with large language models,” inProc. Int. Joint
Conf. Neural Netw. (IJCNN), 2025, pp. 1–8.
[12] Y . Li, C. Xu, J. Xu, and J.-R. Wen, “BordaRAG: Resolving knowledge
conflict in retrieval-augmented generation via Borda voting process,”
inProc. 34th ACM Int. Conf. Inf. Knowl. Manage. (CIKM), 2025, pp.
1737–1747.
[13] P. Laban, T. Schnabel, P. N. Bennett, and M. A. Hearst, “SummaC:
Re-visiting NLI-based models for inconsistency detection in summariza-
tion,”Trans. Assoc. Comput. Linguistics, vol. 10, pp. 163–177, 2022.
[14] S. Longpre, K. Perisetla, A. Chen, N. Ramesh, C. DuBois, and S. Singh,
“Entity-based knowledge conflicts in question answering,” inProc. Conf.
Empirical Methods Natural Lang. Process. (EMNLP), 2021, pp. 7052–
7063.
[15] Y . Houet al., “WikiContradict: A benchmark for evaluating LLMs on
real-world knowledge conflicts from Wikipedia,” inAdv. Neural Inf.
Process. Syst., vol. 37, 2024.
[16] R. Nogueira, W. Yang, K. Cho, and J. Lin, “Multi-stage document
ranking with BERT,”arXiv:1910.14424, 2019.
[17] Z. Qinet al., “Large language models are effective text rankers with
pairwise ranking prompting,” inFindings Assoc. Comput. Linguistics:
NAACL, 2024, pp. 1504–1518.
[18] S. Zhuang, H. Zhuang, B. Koopman, and G. Zuccon, “A setwise
approach for effective and highly efficient zero-shot ranking with large
language models,” inProc. 47th Int. ACM SIGIR Conf., 2024, pp. 38–47.
[19] Z. Chen, R. Pradeep, and J. Lin, “Accelerating listwise reranking:
Reproducing and enhancing FIRST,” inProc. 48th Int. ACM SIGIR
Conf., 2025, pp. 3165–3172.
[20] R. Pradeep, S. Sharifymoghaddam, and J. Lin, “RankZephyr: Effective
and robust zero-shot listwise reranking is a breeze!”arXiv:2312.02724,
2023.
[21] S. Xu, L. Pang, J. Xu, H. Shen, and X. Cheng, “List-aware reranking-
truncation joint model for search and retrieval-augmented generation,”
inProc. ACM Web Conf., 2024, pp. 1330–1340.
[22] Z. Cheng, L. Lai, Y . Liu, K. Cheng, and X. Qi, “Enhancing financial
report question-answering: A retrieval-augmented generation system
with reranking analysis,”arXiv:2603.16877, 2026.
[23] H. Hasanet al., “End-to-end deep learning pipeline for opportunistic
vertebral fracture and Schmorl’s node detection from routine CT scans,”
Frontiers Musculoskeletal Disorders, vol. 4, p. 1718482, 2026.
[24] H. Hasan, S. Salman, L. Sleem, R. Mouawad, and A. Chehab, “Com-
prehensive benchmarking of deep learning architectures for lung cancer
histopathology,”arXiv:2608.15915, 2026.
[25] S. Xiao, Z. Liu, P. Zhang, N. Muennighoff, D. Lian, and J.-Y . Nie, “C-
Pack: Packed resources for general Chinese embeddings,” inProc. 47th
Int. ACM SIGIR Conf., 2024, pp. 641–649.
[26] J. Thorne, A. Vlachos, C. Christodoulopoulos, and A. Mittal, “FEVER:
A large-scale dataset for fact extraction and verification,” inProc.
NAACL-HLT, 2018, pp. 809–819.
[27] Y . Nie, H. Chen, and M. Bansal, “Combining fact extraction and
verification with neural semantic matching networks,” inProc. AAAI
Conf. Artif. Intell., vol. 33, 2019, pp. 6859–6866.
[28] M. Marelli, S. Menini, M. Baroni, L. Bentivogli, R. Bernardi, and
R. Zamparelli, “A SICK cure for the evaluation of compositional
distributional semantic models,” inProc. 9th Int. Conf. Lang. Resources
Eval. (LREC), 2014, pp. 216–223.
[29] N. Craswell, B. Mitra, E. Yilmaz, D. Campos, and E. M. V oorhees,
“Overview of the TREC 2019 deep learning track,” inProc. 28th Text
REtrieval Conf. (TREC), 2020.
[30] N. Craswell, B. Mitra, E. Yilmaz, and D. Campos, “Overview of the
TREC 2020 deep learning track,” inProc. 29th Text REtrieval Conf.
(TREC), 2021.
[31] T. Nguyenet al., “MS MARCO: A human generated machine reading
comprehension dataset,”arXiv:1611.09268, 2016.
[32] H. Hasan, A. Ismail, A. Mohanna, and A. Chehab, “KAG: A scal-
able knowledge-augmented generation system for educational content
management,” inProc. 3rd Int. Conf. Foundation Large Lang. Models
(FLLM), 2025, pp. 503–508.