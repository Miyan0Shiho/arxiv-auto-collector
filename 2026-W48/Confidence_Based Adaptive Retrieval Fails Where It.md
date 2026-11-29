# Confidence-Based Adaptive Retrieval Fails Where It Matters Most: A Paradox in Biomedical Question Answering

**Authors**: Chengying She, Siyu Deng, Haiyan Ge, Lizhuang Liu

**Published**: 2026-11-23 07:31:05

**PDF URL**: [https://arxiv.org/pdf/2611.33210v1](https://arxiv.org/pdf/2611.33210v1)

## Abstract
Large language models (LLMs) are increasingly used for biomedical question answering, but plausible incorrect answers remain a safety risk in clinical settings. Retrieval-augmented generation (RAG) can ground responses in medical literature, while confidence-based adaptive RAG retrieves only when the model appears uncertain. We evaluate this routing strategy on three biomedical QA benchmarks of increasing difficulty and compare models across a broad range of parameter scales. The results reveal a paradox: confidence is well calibrated (AUROC 0.78--0.89) on standard medical exam questions where retrieval adds little value (+2.4\% to -1.4\%), yet becomes \emph{near-random} (AUROC 0.506) on specialist-level questions where retrieval helps most (+11.2\%). Five uncertainty signals---first-token probability, margin, entropy, consistency-based sampling, and verbalized confidence---show the same failure pattern. Five post-hoc calibration correction strategies, including density-ratio reweighting and rank-preserving transformation, do not recover a useful routing signal on hard questions (best AUROC: 0.507). Cross-model comparison shows that larger parameter scale and higher base accuracy do not guarantee reliable confidence-based routing under specialist-domain difficulty shift. These findings challenge the premise of confidence-based adaptive RAG: in high-stakes biomedical settings, defaulting to always-retrieve is safer and more accurate than confidence-based routing when calibration on the target domain is unknown.

## Full Text


<!-- PDF content starts -->

Confidence-Based Adaptive Retrieval Fails Where It
Matters Most: A Paradox in Biomedical Question
Answering
Chengying She∗, Siyu Deng†, Haiyan Ge†, Lizhuang Liu∗
∗Shanghai Advanced Research Institute, Chinese Academy of Sciences
University of Chinese Academy of Sciences, Shanghai, China
shechengying2024@sari.ac.cn, liulz@sari.ac.cn
†Department of Respiratory and Critical Care Medicine, Huadong Hospital
Fudan University, Shanghai, China
dengsiyu021012@163.com, haiyan ge@fudan.edu.cn
Abstract—Large language models (LLMs) are increasingly
used for biomedical question answering, but plausible incorrect
answers remain a safety risk in clinical settings. Retrieval-
augmented generation (RAG) can ground responses in medical
literature, while confidence-based adaptive RAG retrieves only
when the model appears uncertain. We evaluate this routing
strategy on three biomedical QA benchmarks of increasing
difficulty and compare models across a broad range of parameter
scales. The results reveal a paradox: confidence is well cali-
brated (AUROC 0.78–0.89) on standard medical exam questions
where retrieval adds little value (+2.4% to -1.4%), yet becomes
near-random(AUROC 0.506) on specialist-level questions where
retrieval helps most (+11.2%). Five uncertainty signals—first-
token probability, margin, entropy, consistency-based sampling,
and verbalized confidence—show the same failure pattern. Five
post-hoc calibration correction strategies, including density-ratio
reweighting and rank-preserving transformation, do not recover
a useful routing signal on hard questions (best AUROC: 0.507).
Cross-model comparison shows that larger parameter scale and
higher base accuracy do not guarantee reliable confidence-based
routing under specialist-domain difficulty shift. These findings
challenge the premise of confidence-based adaptive RAG: in
high-stakes biomedical settings, defaulting to always-retrieve is
safer and more accurate than confidence-based routing when
calibration on the target domain is unknown.
Index Terms—biomedical question answering, retrieval-
augmented generation, adaptive retrieval, confidence calibration,
clinical AI safety
I. INTRODUCTION
Clinical decision support systems (CDSS) have long relied
on knowledge-based retrieval to assist physicians in diagno-
sis and treatment planning [1], [2]. Large language models
(LLMs) have transformed biomedical question answering and
now achieve expert-level performance on medical licensing
exams [3]. However, they still generate plausible but factually
incorrect responses, a critical liability when clinical errors can
affect patient safety [1].
This work was supported by the National Science and Technology Major
Project (2024ZD0522400).
Haiyan Ge and Lizhuang Liu are the corresponding authors.
0 2 4 6 8 10 12
Retrieval Value (, %)
0.40.50.60.70.80.9Confidence AUROCHigher retrieval value lower AUROC
Paradox zoneRandomMedQAMMLU-Pro
MedXpertQAFig. 1. The confidence–retrieval paradox across three biomedical QA
benchmarks. Retrieval value (∆, x-axis) and confidence AUROC (y-axis) are
inversely correlated. On MedXpertQA (red), retrieval provides the largest gain
yet confidence is near-random.
Retrieval-augmented generation (RAG) addresses this by
grounding model outputs in authoritative biomedical literature
[4], [5], effectively combining the reasoning capabilities of
LLMs with up-to-date medical knowledge. Yet retrieval is
not universally beneficial: it can introduce noise, increase la-
tency, and even hurt performance through knowledge conflicts
when retrieved content contradicts the model’s parametric
knowledge [6]. This has motivatedadaptive RAG—selectively
retrieving only when the model needs help, using its own
confidence as the routing signal [7]–[11].
The core assumption behind adaptive RAG is that low-
confidence questions are precisely those where retrieval helps
most. Prior work suggests LLMs “mostly know what they
know” [12]. Yet this assumption remains largely untested
under distribution shift—the scenario most relevant to clinical
practice, where physicians encounter questions spanning from
routine to specialist difficulty. In biomedical settings, the
arXiv:2611.33210v1  [cs.CV]  23 Nov 2026

cost of failing to retrieve when needed (missed diagnostic
information) can far exceed the cost of unnecessary retrieval
(added latency), making the reliability of confidence-based
routing a patient safety concern.
We evaluate confidence-based adaptive RAG across three
biomedical QA benchmarks spanning standard medical exams
to expert-level specialist questions. Our central finding is a
paradox:confidence-based routing works where retrieval is
least needed and fails where it matters most. On standard
questions (72–81% no-retrieval accuracy), confidence is well
calibrated but retrieval provides negligible gains. On special-
ist questions (15% no-retrieval accuracy), retrieval offers a
+11.2%improvement, yet confidence is near-random (AU-
ROC 0.506), causing adaptive routing to capture almost none
of the available gain. Five post-hoc correction strategies—
including methods from domain-shift-aware conformal predic-
tion [13] and rank-preserving calibration [14]—do not resolve
this failure (best AUROC: 0.507), indicating signal absence
rather than simple miscalibration. We further compare open-
source models across different parameter scales, finding that
the paradox persists across model families and sizes. Fig. 1
illustrates this inverse relationship between retrieval value and
confidence calibration.
II. RELATEDWORK
A. Biomedical Question Answering
Biomedical QA has evolved from rule-based systems to neu-
ral approaches trained on curated medical corpora. BioASQ
[15] established a benchmark for biomedical semantic index-
ing and QA, while recent LLMs have achieved expert-level
performance on medical licensing exams [3]. Reliability on
specialist-level questions remains limited [16]; Jin et al. [17]
highlight the persistent gap between standard benchmarks
and real-world clinical complexity. Retrieval effectiveness also
varies across medical datasets [18], and retrieved evidence can
conflict with parametric knowledge [6]. Our contribution is
distinct: we show that adaptive systems fail to retrievewhen
it would help most, not merely that retrieval can hurt.
B. Adaptive Retrieval
Prior adaptive RAG methods include FLARE [9], which
retrieves when generated tokens have low probability, Self-
RAG [11], which learns retrieval and critique tokens, and
Adaptive-RAG [10], which routes queries to different retrieval
strategies based on question complexity. Chen et al. [7]
and Yao et al. [8] use first-token probabilities or hidden
states for retrieval decisions. Most recently, Moskvoretskii et
al. [19] evaluate 35 uncertainty estimation methods across 6
QA datasets, finding that simple methods often outperform
complex adaptive pipelines. Our work identifies a fundamental
limitation shared by all confidence-based approaches: they fail
precisely where retrieval is most valuable.
C. Confidence and Calibration
Kadavath et al. [12] show LLMs can assess their own
knowledge, while Guo et al. [20] established temperaturescaling as a standard post-hoc calibration technique for neural
networks. Recent work reveals that alignment (RLHF) de-
grades calibration [21], and that calibration quality varies sub-
stantially across domains and models. These findings suggest
that confidence-based routing—which assumes well-calibrated
uncertainty—may be unreliable under domain shift, yet this
connection has not been systematically evaluated in the context
of adaptive retrieval for biomedical applications.
D. RAG in Biomedical Applications
RAG is increasingly used in biomedical and clinical NLP.
Prior benchmarks show that retrieval quality and corpus fit
strongly affect outcomes [18], while knowledge conflicts be-
tween retrieved passages and parametric knowledge can mis-
lead generation [6]. These findings underscore that biomedical
retrieval must be both relevant and reliable. Unlike work
focused onwhen retrieval hurts, we studywhen the decision
to retrieve goes wrong, a routing failure that is especially
consequential in clinical settings.
E. Domain Shift and Calibration Correction
Recent work addresses calibration under distribution shift.
Lin et al. [13] propose DS-CP, which reweights calibration
samples using density ratio estimation in embedding space to
maintain valid conformal prediction sets across domains. Hu et
al. [14] introduce RAPCal, observing that while absolute con-
fidence fails under shift, relative rankings remain more stable;
they leverage rank-preserving pseudo-label construction for
cross-domain calibration. Both methods assume at least some
discriminative signal exists in the confidence scores. We show
that under extreme difficulty shift in biomedical QA, even the
ranking becomes near-random (AUROC≈0.5), making these
correction approaches fundamentally insufficient.
III. METHOD
A. Confidence Signals
Following [7], we extract confidence from the first-token
logits of the LLM’s answer. For a question withKchoices,
the model assigns probabilityp ito each option. We evaluate
three first-token signals:Max Probability(max ipi),Margin
(p1−p 2), andEntropy(−P
ipilogp i). Additionally, we
evaluate two generation-based signals:Consistencysamples
N=5answers atT=0.7and measures the agreement rate
(fraction of samples matching the greedy answer);Verbalized
Confidenceprompts the LLM to rate its certainty on a 1–5
scale, which is then mapped to[0,1]. These five signals span
the major categories of LLM uncertainty estimation used in
prior adaptive RAG work.
B. Adaptive Retrieval Algorithm
Algorithm 1 summarizes the adaptive retrieval procedure.
The LLM first answers without retrieval and yields a first-
token margin. If the margin exceeds thresholdτ, the answer
is returned directly; otherwise, the top-5 retrieved documents
are prepended to the prompt and the LLM answers again.
Lowerτvalues retrieve less often but risk missing helpful

Algorithm 1:Confidence-Driven Adaptive Retrieval
Input:Questionq, options{o 1, ..., o K}, thresholdτ
Output:Predicted answerˆa
1ˆa,{p 1, ..., p K} ←LLM(q,{o i})// greedy
decode
2m←p (1)−p (2)// margin = top-1−top-2
3ifm≥τthen
4returnˆa// high confidence, skip
retrieval
5else
6D ←Retrieve(q,top-5)
7ˆa′←LLM(q,{o i},D)
8returnˆa′
9end
evidence; higher values retrieve more often but may add noise
and latency.
C. Calibration Correction
The anti-predictive signal on specialist-level questions raises
a natural question: can post-hoc correction methods, designed
for calibration under domain shift, restore the routing signal?
Drawing on recent methods from domain-shift-aware con-
formal prediction [13] and rank-preserving calibration [14],
we proposeDifficulty-Aware Calibration Correction(DACC),
which combines two complementary strategies.
a) Density Ratio Estimation:Following [13], we embed
all questions using Qwen3-Embedding-4B and train a logistic
regression domain classifier to predict whether a question
comes from the source domain (MedQA) or target domain.
For each target-domain questionj, we compute the density
ratio weight:
wj=ˆP(W=1|Z=z j)/(1− ˆP(W=1|Z=z j))(1)
Questions that are source-like (highw j) should have more
reliable confidence scores.
b) Rank-Based Signal Correction:Inspired by [14], we
leverage the observation that relative rankings may remain
stable even when absolute values fail. We compute empirical
ranksr i= (rank(m i)+0.5)/Nand apply U-shaped stretching
with optional inversion for anti-predictive signals:
pshaped,i =(
0.5(2r′
i)αifr′
i<0.5
1−0.5(2(1−r′
i))αifr′
i≥0.5(2)
wherer′
i= 1−r iinverts the ranking when AUROC<0.5,
andαcontrols stretching strength.
c) DACC Combination:The corrected signal combines
both strategies with a learnable interpolation weightλ:
mcorrected,j =λ·w j·(1−m j) + (1−λ·w j)·p shaped,j
where high density-ratio questions (w j≫1) rely more on
the inverted margin(1−m j), while low-ratio questions rely
more on rank correctionp shaped,j . The interpolation weight
λcontrols the overall influence of the density-ratio signal.
Hyperparametersα∈ {1.5,2.0,3.0}(stretching strength) andλ∈ {0.3,0.5,0.7}(interpolation weight) are swept on a held-
out validation set.
D. Experimental Setup
Model.Qwen2.5-32B-Instruct [22] for all experiments, with
Qwen3-Embedding-4B for dense retrieval (top-5, cosine simi-
larity). All inference runs use greedy decoding for confidence
extraction andT=0.7for consistency sampling.
Datasets.Three biomedical QA benchmarks of increasing
difficulty:
•MedQA-USMLE[23]: 4-choice US licensing exam
questions, reflecting standard medical knowledge (500
test).
•MMLU-Pro Medical[24]: 3–10 choice questions from
the Health & Biology categories, covering broader
biomedical knowledge (500).
•MedXpertQA-Text[16]: 10-choice specialist-level ques-
tions requiring expert reasoning, representing the hardest
evaluation (500).
Corpus.10,000 documents from MedQA training set
(matched for MedQA, mismatched for others). This setup in-
tentionally tests cross-domain retrieval to simulate the realistic
clinical scenario where the retrieval corpus may not perfectly
match the question distribution.
Metrics.We report: (1)No-RAG accuracy—answering with-
out retrieval; (2)Always-retrieve accuracy; (3)AUROCof
the confidence signal for predicting answer correctness; (4)
Help/Hurtcounts; and (5)Adaptive accuracyat the best
thresholdτ.
Evaluation Protocol.For each question, the LLM first an-
swers without retrieval. We extract the first-token probability
distribution over answer choices and compute confidence sig-
nals. For adaptive retrieval, we sweep the confidence threshold
τfrom 0 to 1 in 0.05 increments and report the best achiev-
able adaptive accuracy. This oracle-threshold protocol upper-
bounds adaptive performance; any real deployment (which
must fixτin advance) would achieve equal or lower accuracy.
We use McNemar’s test to assess statistical significance of
Help vs. Hurt counts.
IV. EXPERIMENTS
A. Main Results
Table I presents the cross-dataset comparison. Retrieval
value (∆) and confidence AUROC are inversely related
(Fig. 1).
a) MedQA-USMLE:The LLM achieves 72.2% without
retrieval, reflecting its strong general medical knowledge. Re-
trieval adds a modest+2.4%, with 23 questions helped and 17
hurt. Confidence is well calibrated (AUROC 0.781), meaning
the model can reliably identify which questions it is likely
to answer incorrectly. However, since retrieval provides only
marginal gains, this well-calibrated confidence is of limited
practical value for routing.

TABLE I
CROSS-DATASET COMPARISON OF RETRIEVAL EFFECTIVENESS AND
CONFIDENCE CALIBRATION.∆= ALWAYS−NO-RAG (RETRIEVAL
VALUE). AUROC =MARGIN SIGNAL PREDICTING ANSWER
CORRECTNESS. H/H =RETRIEVALHELP/HURT COUNTS. THE INVERSE
RELATIONSHIP BETWEEN∆ANDAUROCREVEALS THE PARADOX.
Dataset No-RAG Always∆AUROC H/H
MedQA 72.2 74.6+2.40.781 23/17
MMLU-Pro 80.8 79.4−1.40.891 11/13
MedXpertQA 14.8 26.0+11.20.50666/13
TABLE II
MULTI-SIGNAL ABLATION ONMEDXPERTQA (200SAMPLES). ALL
SIGNALS ARE AT OR BELOW RANDOM(AUROC 0.5). RANDOM
RETRIEVAL(19.4%)OUTPERFORMS ALL ADAPTIVE STRATEGIES;
ALWAYS-RETRIEVE(27.0%)PROVIDES A SUBSTANTIAL MARGIN.
Signal AUROC Adapt. ACC
Max Probability 0.394 17.5%
Margin 0.391 17.5%
Entropy 0.390 17.5%
Consistency (N=5) 0.522 17.5%
Verbalized (1–5) 0.391 19.0%
Random baseline — 19.4%
Always Retrieve —27.0%
b) MMLU-Pro Medical:The LLM achieves 80.8% with-
out retrieval—higher than MedQA, reflecting the broader (but
less specialized) nature of the questions. Retrievalhurtsoverall
(−1.4%), with Help/Hurt (11/13) confirming that retrieval
harms more than it helps. Confidence is best calibrated here
(AUROC 0.891), yet this excellent calibration paradoxically
means the model correctly identifies questions where it is
already correct, while retrieval actively degrades the well-
calibrated model’s performance.
c) MedXpertQA:The paradox is starkest on this
specialist-level benchmark. The model answers only 14.8%
correctly—barely above the 10% random baseline for 10-
choice questions. Retrieval delivers a substantial+11.2%
improvement (p <0.0001), with 66 questions helped and only
13 hurt. This is precisely the scenario where adaptive retrieval
should shine. Yet confidence AUROC is 0.506: the model’s
confidence provides essentially no routing information. The
adaptive strategy cannot distinguish between questions where
retrieval would help and those where it would not, capturing
almost none of the available+11.2%gain.
B. Multi-Signal Ablation
Table II compares five uncertainty signals on 200 MedX-
pertQA samples. Consistency usesN=5sampled generations
(T=0.7); verbalized confidence asks the LLM to rate certainty
on 1–5.
All signals fail. First-token signals are anti-predictive (AU-
ROC<0.5), meaning higher confidence actually correlates
withincorrectanswers. Consistency (N=5) is near-random—
the model isconsistently wrong in the same way, generating
the same incorrect answer across all samples. VerbalizedTABLE III
AUROCOF THREE CONFIDENCE SIGNALS. CALIBRATION DEGRADES AS
RETRIEVAL VALUE INCREASES.
Signal MedQA MMLU-Pro MedXpert
Max Prob. 0.78 0.82 0.46
Margin 0.79 0.83 0.45
Entropy 0.77 0.81 0.47
TABLE IV
AUROCOF CORRECTED CONFIDENCE SIGNALS ON THREE DATASETS. NO
METHOD MEANINGFULLY IMPROVES ROUTING ONMEDXPERTQA (BEST:
0.507VS. 0.506RAW). ONMEDQAANDMMLU-PRO,METHODS EITHER
PRESERVE OR DESTROY THE EXISTING SIGNAL.
Method MedQA MedXpert MMLU-Pro
Raw margin 0.781 0.506 0.891
Inverted margin 0.219 0.494 0.109
Rank-corrected 0.781 0.506 0.891
DR-weighted 0.781 0.503 0.160
DACC (full) 0.781 0.507 0.892
confidence is similarly anti-predictive. Notably, random re-
trieval (19.4%) outperforms all adaptive strategies, and always-
retrieve (27.0%) provides a substantial 9.6% gain over the best
adaptive approach.
C. Confidence Signal Comparison
Table III shows AUROC for all three first-token signals
across datasets. The inverse pattern is consistent across all
signals: all three are well-calibrated on MedQA and MMLU-
Pro (AUROC 0.77–0.89) but collapse to near-random or
anti-predictive on MedXpertQA (AUROC 0.45–0.47). This
uniformity suggests the failure is not specific to any single
confidence extraction method but reflects a deeper limitation
of LLM self-assessment under difficulty shift.
D. Can Calibration Correction Resolve the Paradox?
A natural question is whether the near-random confidence
signal on MedXpertQA can be corrected using methods from
the calibration literature. We evaluate five correction strategies
detailed above across all three datasets.
Table IV shows the AUROC of each correction method.
On MedXpertQA, the best improvement is +0.001 (DACC:
0.507 vs. 0.506 raw), which is negligible. Inversion and
rank correction fail because AUROC≈0.5 means ranks
are essentially random. Density-ratio reweighting identifies
domain shift (mean ratio 3.999) but cannot determine which
MedXpertQA questions are harder for the LLM; all ques-
tions appear similarly out of distribution. On MedQA and
MMLU-Pro, methods either preserve the existing signal (rank-
corrected, DACC) or destroy it (inverted margin: 0.219 on
MedQA, 0.109 on MMLU-Pro). A hyperparameter sweep
overα∈ {1.5,2.0,3.0}andλ∈ {0.3,0.5,0.7}yields
AUROC 0.49–0.50 across all configurations, confirming that
no hyperparameter setting can extract a meaningful routing
signal.

Max Prob. Margin Entropy0.20.40.60.81.0AUROCRandom(a) First-token signals across datasets
Max
Prob.Margin Entropy Consist.
(N=5)Verb.
(1-5)0.15
0.10
0.05
0.000.050.10AUROC from Random (0.5)
Random (0.5)
Anti-predictive zone(b) MedXpertQA deviation from random
MedQA MMLU-Pro MedXpertQAFig. 2. Visual overview of confidence signal behavior. (a) First-token signals show a consistent degradation pattern from easy to hard datasets. (b) On
MedXpertQA, all signals deviate minimally from random (0.5); first-token signals are anti-predictive while consistency barely exceeds chance. Exact values
in Table III and Table II.
TABLE V
ADAPTIVE RETRIEVAL RESULTS ONMEDXPERTQAWITH CORRECTED
SIGNALS. ALL METHODS CONVERGE TO“ALWAYS RETRIEVE”AS THE
OPTIMAL STRATEGY(τ=1.00, 100%RETRIEVAL),CONFIRMING THE
CORRECTED SIGNALS PROVIDE NO USEFUL ROUTING INFORMATION.
Method BestτBest ACC Retrieval %
Raw margin 1.00 26.0% 100%
Inverted 1.00 26.0% 100%
Rank-corrected 1.00 26.0% 100%
DR-weighted 1.00 26.0% 100%
DACC (full) 1.00 26.0% 100%
Never Retrieve — 14.8% 0%
Always Retrieve — 26.0% 100%
Table V confirms that all correction methods converge
toτ=1.00(100% retrieval), identical to the always-retrieve
baseline. The corrected signal still provides no useful routing
information: the problem is signal absence, not miscalibration.
E. Cross-Model and Cross-Platform Verification
To verify that the paradox is not an artifact of one model
or platform, we replicate the experiment using the Alibaba
DashScope API with verbalized confidence. We test five
models spanning architectures, vendors, and parameter scales
(229B–1.6T): Qwen3.7-Plus, DeepSeek-V4-Pro, Kimi-K2.6,
GLM-5.1, and MiniMax-M2.5. Each model is evaluated on
200 samples per dataset with the same retrieval pipeline
(MedQA training corpus, FAISS cosine similarity, top-5). This
replication changes both the confidence extraction method and
the serving infrastructure, providing a stringent robustness test.
Table VI summarizes the results.
Three findings stand out. First, the paradox replicates across
all five models: on MedXpertQA, DeepSeek-V4-Pro’s confi-
dence isanti-predictive(AUROC 0.408<0.5), Kimi-K2.6TABLE VI
CROSS-MODEL COMPARISON USING VERBALIZED CONFIDENCE
(DASHSCOPEAPI, 200SAMPLES PER DATASET). NO-RAGACCURACY
AND CONFIDENCEAUROCARE REPORTED FOR EACH MODEL. ON
STANDARD DATASETS,LARGER MODELS ACHIEVE HIGH ACCURACY AND
MODERATE-TO-STRONG CALIBRATION;ON SPECIALIST-LEVEL
MEDXPERTQA,CONFIDENCE DEGRADES TO NEAR-RANDOM FOR MOST
MODELS,CONFIRMING THE PARADOX IS NOT MODEL-SPECIFIC.
Model Params Metric MedQA MMLU-Pro MedXpert
Qwen3.7-Plus 397BNo-RAG ACC (%) 94.5 93.5 57.5
Confidence AUROC 0.869 0.649 0.614
DeepSeek-V4-Pro 1.6TNo-RAG ACC (%) 96.0 90.0 41.0
Confidence AUROC 0.542 0.485 0.408
Kimi-K2.6 1TNo-RAG ACC (%) 91.0 92.0 30.5
Confidence AUROC 0.461 0.529 0.493
GLM-5.1 744BNo-RAG ACC (%) 95.0 93.0 45.0
Confidence AUROC 0.842 0.627 0.538
MiniMax-M2.5 229BNo-RAG ACC (%) 87.0 88.0 31.0
Confidence AUROC 0.815 0.674 0.532
hovers at chance level (AUROC 0.493), and even Qwen3.7-
Plus drops from 0.869 on MedQA to 0.614 on MedXpertQA.
Second, stronger answer accuracy does not guarantee reliable
routing: Qwen3.7-Plus, GLM-5.1, and DeepSeek-V4-Pro all
exceed 90% no-RAG accuracy on MedQA and MMLU-Pro,
yet all exhibit confidence degradation on MedXpertQA. Third,
calibration quality is not explained by parameter count alone:
MiniMax-M2.5 (229B) achieves AUROC 0.815 on MedQA,
while DeepSeek-V4-Pro (1.6T) reaches only 0.542.
V. ANALYSIS
A. Difficulty-Dependent Calibration Degradation
A key observation is that calibration quality degrades sys-
tematically with dataset difficulty. On MedQA (72.2% no-
RAG accuracy), AUROC is 0.781; on MMLU-Pro Medi-
cal (80.8% no-RAG accuracy), AUROC reaches 0.891; on
MedXpertQA (14.8% no-RAG accuracy), AUROC collapses

Inverted Rank-
correctedDR-
weightedDACC
(full)0.6
0.5
0.4
0.3
0.2
0.1
0.0AUROC (corrected  raw)
Signal
destruction(a) MedQA & MMLU-Pro
Inverted Rank-
correctedDR-
weightedDACC
(full)0.012
0.010
0.008
0.006
0.004
0.002
0.000AUROC (corrected  raw)
No meaningful improvement
Best: +0.001(b) MedXpertQAFig. 3. Effect of calibration correction, shown as∆AUROC (corrected minus raw margin). In panel (a), solid blue denotes MedQA and hatched green denotes
MMLU-Pro. Inversion destroys the signal on easier datasets, while all methods produce negligible change on MedXpertQA (best: +0.001), confirming signal
absence rather than miscalibration. Exact AUROC values in Table IV.
to 0.506. This pattern holds across all five confidence signals
(Tables II and III) and across all five models (Table VI).
This degradation is not simply a consequence of low
accuracy. Even on MedXpertQA, the model answers 14.8%
of questions correctly—far above the 10% random baseline.
The issue is that confidence scores do notdiscriminatebe-
tween correct and incorrect answers: the model is equally
(un)confident on questions it gets right and wrong. This is
qualitatively different from miscalibration (where confidence
is systematically too high or too low but still discriminative);
it represents a complete absence of discriminative signal.
The cross-model results sharpen this point. DeepSeek-
V4-Pro (1.6T) achieves 41.0% accuracy on MedXpertQA,
nearly triple Qwen2.5-32B’s 15.0%, yet its confidence is
anti-predictive (AUROC 0.408). Qwen3.7-Plus reaches 57.5%
accuracy and AUROC 0.614, the best calibration among the
five models, but still below the discriminative power needed
for dependable routing.
B. Why Confidence Fails on Specialist-Level Questions
Three factors help explain near-random calibration on
specialist-level questions. First, MedXpertQA covers specialist
knowledge where the LLM may lack the meta-cognition
to recognize its own ignorance [12]. Second, the 10-choice
format lets the model concentrate probability on plausible but
wrong options, amplifying the mismatch between confidence
and correctness. Third, confidence reflects familiarity with
general medical knowledge, which is poorly correlated with
the expert reasoning required by MedXpertQA.
a) Why Calibration Correction Fails:The failure of five
correction methods reveals a deeper issue than miscalibration.
AUROC≈0.506 means the margin has essentially no discrim-
inative power, so reweighting, inversion, or monotone transfor-
mation cannot recover a signal. Density-ratio estimation dis-
tinguishes MedQA from MedXpertQA questions (mean ratio3.999), but domain shift alone does not identify which target
questions the LLM will answer correctly. Rank-preserving
correction [14] likewise fails because its core assumption—
informative relative ordering under shift—is violated when
ranks are near random.
b) Implications for Clinical AI Safety:Our findings
have direct consequences for retrieval-augmented clinical AI
systems. Confidence alone is insufficient for routing in high-
stakes biomedical domains: across five signals and five cor-
rection methods, none reliably predicts where retrieval helps
on the hardest dataset. Validation on easy benchmarks can
therefore overstate routing reliability. In clinical settings,
always-retrieve (26.0%) substantially outperforms confidence-
based adaptive retrieval on MedXpertQA, and the cost of
unnecessary retrieval is often lower than the cost of missing
critical information [1]. Safer systems need routing signals
that do not depend solely on the LLM’s self-assessment, such
as external difficulty models, corpus coverage estimators, or
task-specific domain classifiers.
c) Practical Recommendations:Practitioners should
benchmark adaptive routing on the hardest available dataset,
not only on standard exams. Confidence AUROC below
0.55 should trigger skepticism about confidence-based rout-
ing. When target-domain calibration is unknown, a conser-
vative policy is to retrieve by default or use hybrid routing:
confidence-based decisions in validated domains and retrieval-
on behavior in difficult or unverified domains.
VI. CONCLUSION
We identify a paradox in confidence-based adaptive RAG
for biomedical QA: retrieval is most valuable precisely where
confidence fails as a routing signal. Across three datasets,
confidence AUROC drops to 0.506 where retrieval offers
+11.2%. Five uncertainty signals and five calibration correc-
tion methods fail to recover a useful signal (best AUROC:

MedQA MMLU-Pro MedXpertQA020406080100No-RAG Accuracy (%) Random (10%)(a) /glyph1197o-RAG Accuracy
MedQA MMLU-Pro MedXpertQA0.30.40.50.60.70.80.91.0Confidence AUROCRandom (0.5)(b) Confidence AUROC
Anti-predictive
(AUROC<0.5)
Qwen3.7-Plus (397B)
DeepSeek-V4-Pro (1.6T)Kimi-K2.6 (1T)
GLM-5.1 (744B)MiniMax-M2.5 (229B)Fig. 4. Cross-model verification across five models (DashScope API, verbalized confidence, 200 samples per dataset). Panels show no-RAG accuracy (a)
and confidence AUROC (b). On MedXpertQA—the hardest dataset—DeepSeek-V4-Pro exhibits anti-predictive confidence (AUROC 0.408<0.5), while
Kimi-K2.6 and MiniMax-M2.5 hover near chance (AUROC≈0.5). Qwen3.7-Plus retains the best calibration overall but sees AUROC drop from 0.869
(MedQA) to 0.614 (MedXpertQA). See Table VI for exact values.
0.507), indicating signal absence rather than simple miscali-
bration. Cross-model replication across five DashScope models
confirms the pattern. For high-stakes clinical applications,
defaulting to always-retrieve is more reliable than confidence-
based routing when target-domain calibration is unverified;
developing non-confidence routing signals should therefore be
a priority for safe clinical AI deployment.
LIMITATIONS
Our main experiments use Qwen2.5-32B-Instruct, with five
additional DashScope models for cross-model verification.
Evaluations on more model families, retrieval corpora, and
retrieval algorithms would further test generality. We evaluate
biomedical multiple-choice QA; the same pattern may or may
not extend to open-ended clinical reasoning or other expert
domains. The cross-platform verification uses verbalized con-
fidence rather than logprobs because of API constraints, intro-
ducing a methodological difference, although the consistent
degradation pattern supports the core finding.
REFERENCES
[1] E. J. Topol, “High-performance medicine: The convergence of human
and artificial intelligence,”Nature Medicine, vol. 25, no. 1, pp. 44–56,
2019.
[2] R. A. Greenes, “Clinical decision support and knowledge management,”
inKey advances in clinical informatics. Elsevier, 2017, pp. 161–182.
[Online]. Available: https://doi.org/10.1016/B978-0-12-809523-2.00012-
1
[3] K. Singhal, S. Azizi, T. Tu, S. S. Mahdavi, J. Wei, H. W. Chung,
N. Scales, A. Tanwani, H. Cole-Lewis, S. Pfohlet al., “Large language
models encode clinical knowledge,”Nature, vol. 620, no. 7972, pp. 172–
180, 2023.[4] P. Lewis, E. Perez, A. Piktus, F. Petroni, V . Karpukhin, N. Goyal,
H. K ¨uttler, M. Lewis, W.-t. Yih, T. Rockt ¨aschelet al., “Retrieval-
augmented generation for knowledge-intensive nlp tasks,”Advances in
neural information processing systems, vol. 33, pp. 9459–9474, 2020.
[5] Y . Gao, Y . Xiong, X. Gao, K. Jia, J. Pan, Y . Bi, Y . Dai, J. Sun, and
H. Wang, “Retrieval-augmented generation for large language models:
A survey,”arXiv preprint arXiv:2312.10997, 2024. [Online]. Available:
https://arxiv.org/abs/2312.10997
[6] E. Choi, J. Park, H. Lee, and J. Lee, “Conflict-aware soft prompting for
retrieval-augmented generation,” inProceedings of the 2025 Conference
on Empirical Methods in Natural Language Processing. Suzhou, China:
Association for Computational Linguistics, 2025, pp. 26 981–26 995.
[Online]. Available: https://aclanthology.org/2025.emnlp-main.1371/
[7] T. Chen, J. Chen, Z. Zhao, H. Chen, L. Zhang, and
G. Zhu, “First token probability guided rag for telecom question
answering,”arXiv preprint arXiv:2501.06468, 2025. [Online]. Available:
https://arxiv.org/abs/2501.06468
[8] Z. Yao, W. Qi, L. Pan, S. Cao, L. Hu, W. Liu, L. Hou, and
J. Li, “SeaKR: Self-aware knowledge retrieval for adaptive retrieval
augmented generation,” inProceedings of the 63rd Annual Meeting of
the Association for Computational Linguistics (Volume 1: Long Papers).
Vienna, Austria: Association for Computational Linguistics, 2025, pp.
27 022–27 043. [Online]. Available: https://aclanthology.org/2025.acl-
long.1312/
[9] Z. Jiang, F. F. Xu, L. Gao, Z. Sun, Q. Liu, J. Dwivedi-Yu, Y . Yang,
J. Callan, and G. Neubig, “Active retrieval augmented generation,” in
Proceedings of the 2023 Conference on Empirical Methods in Natural
Language Processing. Association for Computational Linguistics, 2023,
pp. 7969–7992. [Online]. Available: https://arxiv.org/abs/2305.06983
[10] S. Jeong, J. Baek, S. Cho, S. J. Hwang, and J. C. Park,
“Adaptive-RAG: Learning to adapt retrieval-augmented large language
models through question complexity,” inProceedings of the 2024
Conference of the North American Chapter of the Association
for Computational Linguistics: Human Language Technologies.
Association for Computational Linguistics, 2024, pp. 7036–7050.
[Online]. Available: https://arxiv.org/abs/2403.14403
[11] A. Asai, Z. Wu, Y . Wang, A. Sil, and H. Hajishirzi, “Self-RAG:
Learning to retrieve, generate, and critique through self-reflection,”
inProceedings of the Twelfth International Conference on Learning

Representations, vol. 2024, 2024, pp. 9112–9141. [Online]. Available:
https://arxiv.org/abs/2310.11511
[12] S. Kadavath, T. Conerly, A. Askell, T. Henighan, D. Drain, E. Perez,
N. Schiefer, Z. Hatfield-Dodds, N. DasSarma, E. Tran-Johnson,
S. Johnston, S. El-Showk, A. Jones, N. Elhage, T. Hume, A. Chen,
Y . Bai, S. Bowman, S. Fort, D. Ganguli, D. Hernandez, J. Jacobson,
J. Kernion, S. Kravec, L. Lovitt, K. Ndousse, C. Olsson, S. Ringer,
D. Amodei, T. Brown, J. Clark, N. Joseph, B. Mann, S. McCandlish,
C. Olah, and J. Kaplan, “Language models (mostly) know what they
know,”arXiv preprint arXiv:2207.05221, 2022. [Online]. Available:
https://arxiv.org/abs/2207.05221
[13] Z. Lin, Y . Li, N. Sarna, Y . Gao, and M. v. d. Schaar,
“Domain-shift-aware conformal prediction for large language
models,”arXiv preprint arXiv:2510.05566, 2025. [Online]. Available:
https://arxiv.org/abs/2510.05566
[14] J. Hu, Q. Zhang, F. Liu, Z. Hu, C. Oh, S. Gong, and Z. Liu,
“Rank-preserving calibration of LLMs under model and distribution
shifts,” inThe International Conference on Learning Representations,
2026. [Online]. Available: https://openreview.net/forum?id=0crU7lZV8n
[15] G. Tsatsaronis, G. Balikas, P. Malakasiotis, I. Partalas, M. Zschunke,
M. R. Alvers, D. Weissenborn, A. Krithara, S. Petridis,
D. Polychronopouloset al., “An overview of the BioASQ large-scale
biomedical semantic indexing and question answering competition,”
BMC Bioinformatics, vol. 16, no. 1, p. 138, 2015. [Online]. Available:
https://doi.org/10.1186/s12859-015-0564-6
[16] Y . Zuo, S. Qu, Y . Li, Z. Chen, X. Zhu, E. Hua, K. Zhang,
N. Ding, and B. Zhou, “MedXpertQA: Benchmarking expert-level
medical reasoning,”arXiv preprint arXiv:2501.18362, 2025. [Online].
Available: https://arxiv.org/abs/2501.18362
[17] Q. Jin, Z. Yuan, G. Xiong, Q. Yu, H. Ying, C. Tan, M. Chen,
S. Huang, X. Liu, and S. Yu, “Biomedical question answering:
a survey of approaches and challenges,”ACM Computing Surveys
(CSUR), vol. 55, no. 2, pp. 1–36, 2022. [Online]. Available:
https://doi.org/10.1145/3490238
[18] G. Xiong, Q. Qiao, S. Zhong, Y . Liu, Z. Liu, B. Hooi, and X. Zheng,
“Benchmarking retrieval-augmented generation for medicine,” in
Findings of the Association for Computational Linguistics: ACL 2024.
Association for Computational Linguistics, 2024, pp. 6233–6251.
[Online]. Available: https://arxiv.org/abs/2402.13178
[19] V . Moskvoretskii, M. Marina, M. Salnikov, N. Ivanov, S. Pletenev,
D. Galimzianova, N. Krayko, V . Konovalov, I. Nikishina, and
A. Panchenko, “Adaptive retrieval without self-knowledge? bringing
uncertainty back home,” inProceedings of the 63rd Annual Meeting of
the Association for Computational Linguistics (Volume 1: Long Papers).
Vienna, Austria: Association for Computational Linguistics, 2025,
pp. 6355–6384. [Online]. Available: https://aclanthology.org/2025.acl-
long.319/
[20] C. Guo, G. Pleiss, Y . Sun, and K. Q. Weinberger, “On calibration
of modern neural networks,” inProceedings of the 34th International
Conference on Machine Learning, ser. Proceedings of Machine
Learning Research, D. Precup and Y . W. Teh, Eds., vol. 70.
PMLR, 06–11 Aug 2017, pp. 1321–1330. [Online]. Available:
https://proceedings.mlr.press/v70/guo17a.html
[21] J. Xiao, B. Hou, Z. Wang, R. Jin, Q. Long, W. J. Su, and L. Shen,
“Restoring calibration for aligned large language models: A calibration-
aware fine-tuning approach,”arXiv preprint arXiv:2505.01997, 2025.
[Online]. Available: https://arxiv.org/abs/2505.01997
[22] Q. Team, “Qwen2.5 technical report,”arXiv preprint arXiv:2412.15115,
2024. [Online]. Available: https://arxiv.org/abs/2412.15115
[23] D. Jin, E. Pan, N. Oufattole, W.-H. Weng, H. Fang, and
P. Szolovits, “What disease does this patient have? a large-scale
open domain question answering dataset from medical exams,”Applied
Sciences, vol. 11, no. 14, p. 6421, 2021. [Online]. Available:
https://arxiv.org/abs/2009.13081
[24] Y . Wang, X. Ma, G. Zhang, Y . Ni, A. Chandra, S. Guo, W. Ren,
A. Arulraj, X. He, Z. Jiang, T. Li, M. Ku, K. Wang, A. Zhuang, R. Fan,
X. Yue, and W. Chen, “Mmlu-pro: A more robust and challenging
multi-task language understanding benchmark,” inAdvances in Neural
Information Processing Systems, vol. 37, 2024, pp. 95 266–95 290.
[Online]. Available: https://arxiv.org/abs/2406.01574