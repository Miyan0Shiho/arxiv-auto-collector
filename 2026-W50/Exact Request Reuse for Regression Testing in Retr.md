# Exact Request Reuse for Regression Testing in Retrieval-Augmented Generation

**Authors**: Umesh Tharuka Malaviarachchi

**Published**: 2026-12-09 08:56:10

**PDF URL**: [https://arxiv.org/pdf/2612.14597v1](https://arxiv.org/pdf/2612.14597v1)

## Abstract
A document update can make a previously correct answer obsolete even when a retrieval-augmented generation (RAG) system sends the generator exactly the same request. We evaluate a retesting procedure that rebuilds the post-update request, reuses the previous output when the full request matches, and scores every output against its current reference. For a deterministic decoder, this procedure reproduces the outputs and regression decisions of a full rerun. A replay of six Go, pandas, and CPython release transitions saved 81 of 172 post-update generations (47.1%) and recovered all 11 archived regressions. A fresh, uncached evaluation on 64 HoH questions and two generators found 12 exact matches among 128 four-passage requests (9.4%). Reuse preserved all 29 observed regressions. Reducing the HoH context to one passage raised eligibility to 66 of 128 requests. The change lowered Qwen accuracy by 7.81 percentage points and raised SmolLM2 accuracy by 25.00 points. Exact reuse can therefore reduce the generation cost of a full retest, with savings that depend on the workload and the retrieval configuration.

## Full Text


<!-- PDF content starts -->

Exact Request Reuse for Regression Testing in Retrieval-Augmented
Generation
Umesh Tharuka Malaviarachchi
Xylos Labs
Abstract
A document update can make a previously correct
answer obsolete even when a retrieval-augmented gen-
eration (RAG) system sends the generator exactly the
same request. We evaluate a retesting procedure that
rebuilds the post-update request, reuses the previous
output when the full request matches, and scores every
output against its current reference. For a determinis-
tic decoder, this procedure reproduces the outputs and
regression decisions of a full rerun. A replay of six Go,
pandas, and CPython release transitions saved 81 of
172 post-update generations (47.1%) and recovered all
11 archived regressions. A fresh, uncached evaluation
on 64 HoH questions and two generators found 12 ex-
act matches among 128 four-passage requests (9.4%).
Reuse preserved all 29 observed regressions. Reducing
the HoH context to one passage raised eligibility to 66
of 128 requests. The change lowered Qwen accuracy by
7.81 percentage points and raised SmolLM2 accuracy
by 25.00 points. Exact reuse can therefore reduce the
generation cost of a full retest, with savings that depend
on the workload and the retrieval configuration.
Keywords.retrieval-augmented generation, regression
testing, versioned corpora, output reuse, context depth
1 Introduction
When pandas removed DataFrame.applymap in version
3.0 [1], the correct answer to a question about whether
the method was available changed. In our retest, the
retrieved passages and the rest of the generator request
remained identical across the pandas 2.2 and 3.0 snap-
shots. The model’s previous answer was still the one we
expected it to produce. The answer had nevertheless
become wrong for the new release. We could detect
that regression by applying the updated reference to
the archived output.
This example exposes two decisions that are easy to
conflate in a RAG quality gate. The first is whether a
document update requires another call to the generator.
The second is whether the previous answer still meets
the current evaluation criterion. Retrieval-augmented
generation [ 2] makes the first decision depend on the
evidence that actually enters the request. Versioned
evaluation makes the second decision depend on the
reference for the current snapshot. Corpus changes can
affect either quantity independently.
We rebuild the generator request for each questionagainst the updated corpus and reuse its archived an-
swer on an exact match. A changed request or a miss-
ing archive entry triggers a new generation. Every
answer is scored against the current reference. The
study asks three questions. How much generation can
exact reuse remove while preserving regression deci-
sions? How much does rescoring matched requests help
when calls are capped? How does context depth change
reuse, answer quality, and token cost? We answer these
questions on versioned software documentation and
temporal Wikipedia questions.
2 Related work
VersionRAG models document lineage and routes
queries to the relevant release [ 3]. Its VersionQA-
Software corpus supplies the documentation snapshots
used here. HoH measures how outdated evidence af-
fects retrieval and generation on temporally annotated
Wikipedia questions [ 4]. We use those observations to
build two controlled update windows and compare the
generations before and after each update. The outcome
of interest in this study is the amount of generation
needed to re-evaluate a fixed question bank.
Prior work has considered how RAG systems should
be tested when their corpora change. Kim, Pasini, and
Tonella perturb the index and retrieved context to test
expected relationships between outputs [ 5]. Morita,
Sanderson, and Hewitt align policy provisions across
releases to track which gold answers can still be com-
pared [6]. Their longitudinal evaluation highlights why
a test suite needs current references. Our experiments
use the reference for each snapshot to distinguish a
reference change from a correct-to-incorrect prediction
transition.
Output caching is already available in evaluation soft-
ware. The EleutherAI evaluation harness, for example,
supports storing model responses in a local database [ 7].
Prompt Cache reuses attention states for shared prompt
segments during inference [ 8]. The contribution here is
a versioned retest protocol that makes the conditions
for output reuse explicit, then measures the savings
and verifies what happens to regression decisions when
reference answers are updated.
1
arXiv:2612.14597v1  [cs.CL]  9 Dec 2026

3 Retest protocol
3.1Requests, predictions and refer-
ences
Let𝑥0and𝑥1be the complete requests for a question
under the old and new corpus snapshots. Let 𝑦0and𝑦1
be the reference answers for those snapshots. A fixed
generator 𝐺produces 𝑝0=𝐺(𝑥0) and 𝑝1=𝐺(𝑥1).
We define a regression as a correct-before, incorrect-
after outcome. The indicator 1[ ·] equals one when its
condition holds.
Regression=1[𝑝 0=𝑦 0]·1[𝑝 1!=𝑦 1]
A change in the reference occurs whenever 𝑦0and
𝑦1differ. The predictions can remain correct across a
reference change when the model updates its answer.
They can also regress under a stable reference when the
evidence entering the request changes. For accuracy,
we divide correct predictions by all scored cases. For a
regression rate, we divide regressions by the number of
cases the model answered correctly before the update.
3.2 Why exact reuse preserves scores
Assume that the complete request specifies every input
the decoder uses, the decoder returns the same output
when that request is repeated, and the archived output
is available. On a request match, 𝑥1=𝑥0implies 𝐺(𝑥1)
=𝐺(𝑥0), so the archived output equals the output of a
fresh call. On a miss, the procedure calls 𝐺(𝑥1) directly.
Both paths produce the same post-update prediction
as full rerunning. Applying the same current reference
and scoring rule therefore gives the same regression
decision in each case. The argument also holds when
the reference changes.
3.3Implementation and a fixed genera-
tion budget
The key is a SHA-256 digest of a canonical serialization
of the ordered messages and generator settings. These
settings include the checkpoint digest, backend version,
CPU configuration, chat format, output grammar, and
decoding parameters. The question, ordered answer
choices, and retrieved passages are serialized as part
of the messages. The reference is stored separately for
scoring. An operational implementation must also cap-
ture any other inputs that affect generation, including
visible dates, tool results, or hidden context. Fresh
repeats provide an empirical check on the determinism
assumption for a particular backend.
Of𝑁after-update requests with an archived pre-
diction, 𝐻exact matches reduce the number of new
generations to 𝑁−𝐻while retaining 𝑁scored out-
comes. When the budget falls below that requirement,
the procedure first scores the exact matches and spends
the remaining generation budget on selected changed
requests. We compare uniform selection, the impact of
removed historical retrievals, similarity to edited pas-
sages, and a combined score based on historical impactEvaluation
panelQuestion
transitionsCheckpoints Pairs per
depth
Go and
pandas46 1 46
CPython 63 2 126
HoH-QAs 64 2 128
Table 1.Evaluation units. A model–question transition is
one question evaluated by one checkpoint before and after
a document update. The same HoH questions were used at
both evaluated depths.
and likely new retrievals. Those selectors use retrieval
and corpus information before access to current answers
or correctness labels. Ties at a cutoff are evaluated as
uniform expectations.
4 Experimental design
4.1 Versioned software documentation
The software study uses documentation from a pinned
release of VersionQA-Software [ 3]. The pilot covers Go
1.22 to 1.23, Go 1.23 to 1.24, and pandas 2.2 to 3.0. It
contains 29 questions, of which 17 recur across the two
Go transitions. This yields 46 question-transition pairs,
evaluated with Qwen. A held-out CPython replication
follows versions 3.11 through 3.14. Its 21 questions
recur across three transitions, yielding 63 question-
transition pairs. Both generators answer the CPython
questions. Together, the pilot and replication yield 172
model-question-transition pairs. References were drawn
from the documentation for each release and checked
against version-specific evidence anchors.
4.2 Temporal questions from HoH
The frozen HoH-QAs sample contains 64 distinct pages
[4]. Each of two windows, July to August and October
to November 2024, contributes 16 cases with a doc-
umented answer change and 16 carried-forward cases
with no documented change within that window. Each
snapshot has a search pool of 1,600 benchmark evi-
dence excerpts available by its date. We use the same
question, answer choices, and option order before and
after the update. The two generators each answer all 64
questions, yielding 128 model-question-transition pairs
per evaluated context depth.
4.3 Retrieval, decoding and validation
The retriever combines word and character n-gram
hashing vectors and ranks passages by cosine similarity
with stable tie handling. The primary setting sup-
plies four ordered passages. A paired HoH experiment
keeps only the first passage and holds the other request
settings fixed. An additional retrieval-only sweep mea-
sures prompt identity and retrieval of the benchmark
evidence row at one, two, and four passages.
We run Qwen2.5-0.5B-Instruct [ 9] and SmolLM2-
1.7B-Instruct [ 10] on CPU using local Q4_K_M check-
points. Decoding uses temperature zero and a grammar
2

0 50 100 150
Post-update requestsSoftware
4 passages
HoH
4 passages
HoH
1 passage91 81
116 12
62 66Generated Reused
0 10 20 30 40 50
Initially correct casesGo/pandas · Qwen
CPython · Qwen
CPython · SmolLM22/23
2/29
7/40AGeneration calls at full coverage
BSoftware regressions by cohortFigure 1.Exact reuse at full scoring coverage. A, new
and reused post-update outputs. B, regressions (orange)
over initially correct predictions in each software cohort.
Audit-only calls are excluded.
that admits one of two displayed choices. The software
archives used in-process memoization. We therefore
check trace replay against the archive and rerun both
sides of 18 selected matching pairs, covering 16 distinct
fingerprints, with the generation state reset. In HoH,
the four-passage evaluation generates both snapshots
independently for every pair. The one-passage evalua-
tion reuses exact outputs and issues 16 additional fresh
repeats across the two models to audit those hits.
The context comparison pairs the two depths by
question and checkpoint. For uncertainty, we resam-
ple question transitions within the four strata defined
by update window and reference-change status. We
keep both model outcomes together on each resampled
question, holding the two checkpoints fixed. We report
descriptive percentile intervals from 10,000 bootstrap
replicates.
5 Results
5.1 Full-coverage regression testing
In the software replay, 81 of 172 after-update requests
matched their archived counterparts. The procedure
scored all 172 cases with 91 new generations and repro-
duced all 11 archived regressions (Figure 1A–B). All 18
independently regenerated probe pairs agreed with the
archived predictions. On HoH, 12 of 128 four-passage
requests matched. The uncached runs on both snap-
shots established that reusing those 12 outputs changed
no predictions or regression decisions. All 29 observed
regressions remained detectable, nine on Qwen and 20
on SmolLM2.
Four software matches had a changed reference. The
pandas DataFrame.applymap case was the only soft-
0 3 6 9 12
Regressions detectedReuse + score all
Combined rank
History impact
Edited similarity
Uniform11
10
8
8
6.86
Combined History Edited
similarityUniform024Detected33.67
3
1.6244.67
43.59Rank only Reuse + rankASame budget of 91 generations
BSmaller budget of 24 generationsFigure 2.Regression detection at fixed budgets. A, policy
outcomes at the software panel’s 91-call budget. B, selection
alone and reuse followed by selection at 24 calls. Fractional
counts are expectations under random selection or ties.
ware regression among them. Skipping score updates
on every exact match would have detected 10 of the 11
software regressions. The fresh repeat for the pandas
case returned the archived answer, so the failure de-
pended on rescoring with the new reference. Figure S1
shows cohort accuracy and release-level outcomes.
5.2Regression detection under a call
budget
At the per-release budgets that sum to 91 new calls,
exact reuse with full rescoring recovered all 11 software
regressions. Ranking without reuse missed one with
the combined selector, three with edited-passage sim-
ilarity, and recovered an expected 6.86 with uniform
selection (Figure 2A). With 24 calls, rescoring exact
matches before allocating fresh generations with the
combinedrankdetectedfourregressions, comparedwith
three for that rank alone (Figure 2B). These results de-
pend on the distribution of failures and are exploratory.
Figure S2 includes a separate budget sweep for the
CPython/SmolLM2 cohort.
5.3Retrieval depth and request iden-
tity
On the retrieval-only HoH sweep, 33, 17, and six of
64 prompts were identical at depths one, two, and
four (Figure 3A). The benchmark evidence row was
retrieved after the update on 60, 61, and 61 questions,
respectively (Figure 3B). Matching the first passage was
substantially more common than matching the entire
four-passage prompt. Adding the snapshot date to the
prompt made every before/after request distinct in this
3

1 2 4
Retrieved passages010203040Prompts33/64
17/64
6/64Carried forward Changed reference
1 2 4
Retrieved passages586062Questions of 64
Before AfterAIdentical prompts after the update
BBenchmark evidence row retrievedFigure 3.Prompt identity and evidence availability. A,
identical prompts among 64 HoH transitions. B, retrieval
of the benchmark evidence row before and after the update.
Depth two was evaluated for retrieval alone.
sample. Figure S3 shows the breakdown by window
and reference status.
5.4Answer quality depends on the
checkpoint
Reducing the context from four passages to one lowered
Qwen accuracy from 52/64 to 47/64 ( −7.81 percentage
points) and raised SmolLM2 accuracy from 28/64 to
44/64 (+25.00 points). The two checkpoints averaged
+8.59 points (descriptive 95% interval +2.34 to +14.84).
The difference between their context effects was 32.81
points (interval +20.31 to +45.31). Figure 4A shows
the paired estimates. In Figure 4B, Qwen scored 23/32
on changed references at either depth. Its advantage
with four passages came from carried-forward cases.
SmolLM2 scored higher with one passage in both strata.
One passage produced 21 regressions among 102 ini-
tially correct model–question pairs. Four passages pro-
duced 29 among 101. In the 92 pairs initially correct
at both depths, 20 regressed at both depths, one only
with one passage, and nine only with four (Figure S4B).
The one-passage run included 16 fresh repeats with no
output disagreement at the sampled matches.
5.5 Post-update generation cost
With full generation, moving from four passages to one
reduced input tokens from 30,247 to 13,656 (54.9%).
Reusing exact matches at depth one reduced the pro-
jected count to 6,572, a 78.3% reduction against the
four-passage full-generation baseline (Figure 5A). The
validation issued 78 after-update calls including audit
repeats. The projected reuse policy requires 62 calls
with prior outputs available (Table 2). Figure 5B shows
how the projected token savings move each configura-
tion at its observed after-update accuracy.
−20 0 20 40
One passage minus four (percentage points)Qwen
SmolLM2
Pooled-7.81
+25.00
+8.59
1 passage 4 passagesQwen · Changed
Qwen · Carried forward
SmolLM2 · Changed
SmolLM2 · Carried forward71.9%
23/3271.9%
23/32
75.0%
24/3290.6%
29/32
62.5%
20/3237.5%
12/32
75.0%
24/3250.0%
16/32050100APaired accuracy effect of one passage
BAfter-update accuracy by reference statusFigure 4.Paired HoH accuracy at one and four passages.
A, paired accuracy differences and descriptive 95% stratified
bootstrap intervals. B, after-update accuracy and correct
counts by reference status, with 32 cases per cell.
0 10k 20k 30k
Input tokens4 passages
Shorten
Reuse
1 passage
+ reuse30,247
−16,591
−7,084
6,572
0 7.5k 15k406080Accuracy (%)Qwen
0 7.5k 15kSmolLM2AAfter-update input-token reduction
BAccuracy and cost by generator
Post-update input tokens
T eal 1 passage   Purple 4 passages   ○ Full   ● Reuse
Figure 5.Cost and quality after a document update. A,
shortening context and reusing outputs reduce projected
prompt tokens. B, observed accuracy is plotted at full and
projected reuse cost. The estimates assume prior outputs
are available.
4

HoH
contextFull calls Calls
with
reuseFull
input
tokensInput
tokens
with
reuse
Four
passages128 116 30,247 27,504
One
passage128 62 13,656 6,572
Table 2.After-update generation costs for 128 model–
question pairs per depth. Reuse estimates exclude audit
repeats and assume prior outputs are available. The esti-
mates cover generation calls and input tokens.
6 Discussion and limitations
The useful unit for deciding whether to regenerate is
the model request. A document change can affect the
index without altering the four passages sent to the
model, and the same four passages can accompany a dif-
ferent reference. The gap between 47.1% software reuse
and 9.4% HoH reuse shows how much the payoff can
vary across evaluations. These panels differ in corpus
composition, update windows, question construction,
and the number of indexed passages. Those differences
prevent attributing the reuse gap to a single factor.
Retrieval depth deserves a separate decision. One
passage creates a shorter input and a larger set of
possible matches in this experiment. Its quality effect
also depends on the generator. Applying the reuse
policy at the depth chosen for the application preserves
the target configuration. Changing depth for the sake
of reuse changes the evaluation itself and calls for a
new quality comparison.
6.1Model scale and serving environ-
ment
The request-reuse argument in Section 3.2 depends on
a repeatable decoder and a complete request key. It is
independent of model size. The measured reuse, accu-
racy and cost results come from two small quantized
CPU checkpoints. Transfer to 7B or 70B models, GPU
backends, and commercial APIs remains untested. A
hosted service may change its serving configuration be-
hind a stable model name. An API deployment could
record the available model snapshot and backend iden-
tifier, revalidate after changes, and regenerate when
it cannot establish request equivalence. The call and
token savings leave end-to-end latency and billing to
be measured separately.
6.2 Retrieval and chunking
The experiments use lexical word and character n-gram
features. A dense or hybrid retriever can change the
retrieved passages and their order. Changes to the
chunking, reranking or prompt packing can also change
the exact request. Even the same set of passage iden-
tifiers can yield a different serialized prompt. The
direction and size of the effect on reuse are empiricalquestions. A controlled comparison could hold the gen-
erator and versioned questions fixed, then report exact
request matches and answer quality for each retrieval
configuration.
6.3Open-ended answers and repeata-
bility
A two-choice grammar reduces the output to one of
two labels. Open-ended answers require a reference-
based rubric that can accept paraphrases and reject
contradictions or missing required facts. The scorer
and rubric should be fixed across policies, with a judge
calibrated against human labels if automated scoring
is used. Identical requests define reuse eligibility. Se-
mantic agreement evaluates answer correctness. Tem-
perature zero controls sampling, while GPU kernels,
precision and batching can change floating-point results
and possibly the selected token [ 13]. An open-ended
validation would repeat eligible requests without reuse
and report both exact-output agreement and agreement
in regression decisions. The fresh checks in this study
cover the recorded CPU setup.
Some software questions recur across releases. Both
HoH models answer the same 64 questions, and their
outcomes are paired. Carried-forward references rep-
resent the latest observed answers when the record
contains no intervening change. The later status is
inferred from that history. The software replay and
one-passage audit provide less direct evidence of re-
peatability than the fully uncached four-passage HoH
experiment.
7 Conclusion
Exact request reuse reduced the number of generator
calls needed to score each case in both retest panels.
The conditions are concrete. The archived request must
match the complete current request, the decoder must
be repeatable, and the output must be scored with the
current reference. The pandas regression illustrates
why the last step matters. The HoH comparison illus-
trates why reuse coverage and answer quality should
be measured together when retrieval depth changes.
5

Reproducibility
The project source includes five experiment archives
covering the software pilot, CPython replication, soft-
ware reuse audit, HoH benchmark, and HoH context
comparison. The archives record the corpus and check-
point revisions, evaluation scripts, case identifiers, and
predictions. The corpus source text can be retrieved
from the pinned upstream releases. The trace verifier re-
computes the principal counts, token totals, and paired
estimates. Figures 1–5 and S1–S4 are assembled from
the same archived Colab replay outputs. The software
result is a trace replay with targeted fresh repeats. The
four-passage HoH result uses uncached generation on
both snapshots. VersionQA-Software and HoH-QAs
are available through their respective dataset releases
[11, 12].
References
[1]pandas development team. What’s new in pandas
3.0.0 (January 21, 2026), 2026. Release notes.
[2] Patrick Lewis, Ethan Perez, Aleksandra Piktus,
et al. Retrieval-Augmented Generation for
Knowledge-Intensive NLP Tasks.Advances in
Neural Information Processing Systems, 33, 2020.
arXiv:2005.11401.
[3]Linus Stuhlmann, Kajaluxan Mathitharan, Daniel
Huwiler, Kurt Stockinger, and Jonathan Fürst.
VersionRAG: Version-Aware Retrieval-Augmented
Generation for Evolving Documents, 2025.
arXiv:2510.08109.
[4] Jie Ouyang, Tingyue Pan, Mingyue Cheng,
Ruiran Yan, Yucong Luo, Jiaying Lin, and Qi Liu.
HoH: A Dynamic Benchmark for Evaluating the
Impact of Outdated Information on
Retrieval-Augmented Generation.Proceedings of
ACL, pp. 6036–6063, 2025.
doi:10.18653/v1/2025.acl-long.301.[5] Jinhan Kim, Samuele Pasini, and Paolo Tonella.
When Knowledge Changes: Metamorphic Testing
of RAG Systems with Mutations.Proceedings of
the 41st IEEE/ACM International Conference on
Automated Software Engineering (ASE ’26), 2026.
doi:10.1145/3832783.3837543. arXiv:2607.26843.
[6] Kyosuke Morita, Jack Sanderson, and Holly
Hewitt. Longitudinal-aware Evaluation of
Retrieval-Augmented Generation over Evolving
Credit Policy Documents.Proceedings of the 2026
Conference on Empirical Methods in Natural
Language Processing: Industry Track, pp.
667–680. Association for Computational
Linguistics, 2026.
doi:10.18653/2026.emnlp-industry.40.
[7]EleutherAI. Language Model Evaluation Harness.
Evaluation configuration.
[8] In Gim, Guojun Chen, Seung seob Lee, Nikhil
Sarda, Anurag Khandelwal, and Lin Zhong.
Prompt Cache: Modular Attention Reuse for
Low-Latency Inference.Proceedings of Machine
Learning and Systems, 6, 2024. Proceedings.
[9] An Yang, Baosong Yang, Beichen Zhang, et al.
Qwen2.5 Technical Report, 2024.
arXiv:2412.15115.
[10] Loubna Ben Allal, Anton Lozhkov, Elie Bakouch,
et al. SmolLM2: When Smol Goes Big -
Data-Centric Training of a Small Language
Model, 2025. arXiv:2502.02737.
[11] VersionRAG. VersionQA-Software. Dataset
revision 6b76a11.
[12] HoH-QAs. HoH-QAs. Dataset revision 8f12fd3.
[13] PyTorch contributors. Numerical Accuracy.
PyTorch developer notes. Documentation.
6

Supplementary results
These figures provide release- and window-level results. The two-passage setting was evaluated for retrieval alone.
Figure S1.Release-level software outcomes. A, counts of changed and stable references by release. B, model accuracy
before and after each cohort’s updates. C, paired release-level accuracy differences. D, regressions divided by initially
correct cases.
Figure S2.Retrieval and ranking sensitivity. A, share of queries retaining each number of their four chunks. B, HoH
corpus changes and prompt matching by window. C, exact-match rates across workloads. D, expected regression detection
in the CPython/SmolLM2 cohort.
7

Figure S3.Temporal context and answer quality. A, exact prompts by depth and update stratum. B, after-update
accuracy by window, reference and model. C, accuracy with each passage depth. D, cases answered correctly only at one
passage (teal), only at four passages (red), or with the same correctness (grey).
Figure S4.Regression and token breakdowns. A, regression counts by window, model and retrieval depth. B, transitions
among the 92 model–question pairs answered correctly at both depths before updating. C, projected input-token savings
by window, model and depth.
8