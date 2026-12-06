# Calibrating Answer Preferences with Evidence-Aware Rewardsin Video Retrieval-Augmented Generation

**Authors**: Jisu Shin, Yuho Lee, Taewon Yun, Seunghwan Bang, Hwanjun Song

**Published**: 2026-12-02 06:25:53

**PDF URL**: [https://arxiv.org/pdf/2612.03246v1](https://arxiv.org/pdf/2612.03246v1)

## Abstract
Video retrieval-augmented generation (Video-RAG) enables multimodal large language models to answer questions about long videos using retrieved segments. Existing studies largely focus on retrieval. Yet generation remains challenging even when the ground-truth evidence is retrieved, as visually similar distractors from the same video inevitably come with it. In a controlled Video-RAG setup that always includes the evidence and varies only the number of distractors, single-pass accuracy declines as more chunks are retrieved, while sampling several responses often recovers the correct answer. The correct answer is thus often among the generator's candidates but is not the one it prefers. We propose ANCHOR, an evidence-grounded preference calibration framework that ranks the candidates sampled for the same input by outcome-level correctness and by their grounding in the annotated evidence, and reinforces the higher-ranked ones. On two backbones, ANCHOR consistently improves accuracy under distractors without extra inference cost, and its gains extend to an out-of-distribution benchmark and to agentic Video-RAG pipelines.

## Full Text


<!-- PDF content starts -->

Calibrating Answer Preferences with Evidence-Aware Re-
wards in Video Retrieval-Augmented Generation
Jisu Shin1,∗, Yuho Lee1,∗, Taewon Yun1, Seunghwan Bang1, Hwanjun Song1
1KAIST∗Equal contribution
Video retrieval-augmented generation (Video-RAG) enables multimodal large language models
to answer questions about long videos using retrieved segments. Existing studies largely
focus on retrieval. Yet generation remains challenging even when the ground-truth evidence
is retrieved, as visually similar distractors from the same video inevitably come with it. In a
controlled Video-RAG setup that always includes the evidence and varies only the number
of distractors, single-pass accuracy declines as more chunks are retrieved, while sampling
several responses often recovers the correct answer. The correct answer is thus often among
the generator’s candidates but is not the one it prefers. We propose ANCHOR, an evidence-
grounded preference calibration framework that ranks the candidates sampled for the same input
by outcome-level correctness and by their grounding in the annotated evidence, and reinforces
the higher-ranked ones. On two backbones, ANCHOR consistently improves accuracy under
distractors without extra inference cost, and its gains extend to an out-of-distribution benchmark
and to agentic Video-RAG pipelines.
Date:December 2, 2026
Correspondence:Hwanjun Song (songhwanjun@kaist.ac.kr)
First Authors (equal contribution):
Jisu Shin (jisu3389@kaist.ac.kr)
Yuho Lee (yuholee@kaist.ac.kr)
1 Introduction
As real-world videos, from egocentric lifelogs to broadcast archives, increasingly extend over hours
or even days, processing entire recordings with multimodal large language models (MLLMs) is
impractical due to context window limitations and computational costs [ 36,4,30]. Video retrieval-
augmented generation (Video-RAG) has thus emerged as a standard way to long-video understanding,
retrieving query-relevant segments and providing them as context to a generator [ 21,13,37]. Of its
two stages, retrieval is widely regarded as the main bottleneck, and most prior work improves what is
retrieved via stronger retrievers [13, 34], richer indexing [21, 34], and agentic search [38, 37].
In contrast, the generation stage has received farlessattention, yet it is equally decisive, as a retrieved
segment helps only if the generator actually uses it. Even when the ground-truth evidence is retrieved,
it never arrives alone. The other top-ranked segments are, by construction, those most similar to the
query [ 6,26], and in Video-RAG they come from the same video, sharing its people, objects, and
scenes. Theseintra-video distractors resemble the evidence in appearance, and often differ mainly in
the action or timing that the answer depends on. Each also adds thousands of visual tokens, turning
the evidence into a needle in a haystack [ 29,18]. The problem worsens as the top- kis raised, which
improves recall but also admits more distractors, making it harder for the generator to single out the
true evidence among visually similar segments [26].
While the robustness of generators to distractors has been actively studied in text-based RAG, it has
largely been treated as a matter ofnoisethat can be filtered out before generation [ 33,6] or ignored
through fine-tuning on distractor-augmented inputs [ 26,22]. Such methods can draw on lexical
or topical cues that often separate a distracting passage from the evidence, whereas an intra-video
distractor shows the same scene and entities that the query describes and often supports a plausible
answer of its own. A substantial part of the failure may therefore lie not in producing the answer but
in preferring it amongplausiblecandidates. Indeed, Pass@ 3is well above Pass@ 1(Fig. 1(a)), so
the correct answer is often already within the generator’s output distribution, yet it is not the one the
generator favors. What such cases require is not a new capability butpreference calibration, which
makes the more appropriate responses among the generator’s sampled candidates more likely [ 3,28],
and we accordingly view it as a key part of the generation bottleneck in Video-RAG.
arXiv:2612.03246v1  [cs.CV]  2 Dec 2026

(b)
Q. After I push open the wooden gate with the red diamond -shaped sign, what area do I walk into next?
A.An outdoor courtyard
Noise Chunk Noise Chunk GT Chunk Noise Chunk Noise ChunkBase
 SFT
ANCHOR
(Ours)
High
Low(a)
0.30.40.5Accuracy
k= 5, Pass@1.35.40.49Pass@3 = .53
Base SFT
ANCHOR (Ours) Base (Pass@3)
Figure 1: Preference calibration with evidence grounding in Video-RAG. (a) Calibration matters.
On V-RAGBench with the top- kretrieved chunks as input ( k=5), the base generator is correct far
more often within three samples (Pass@ 3, temperature 1.0) than in a single pass (Pass@ 1), and
ANCHOR closes most of this gap in a single pass. (b) Evidence grounding. Visual attention over the
five retrieved chunks during answer generation, where ANCHOR attends to the GT chunk rather than
to the visually similar noise chunks.
Building on this view, we propose ANCHOR (AligningNoisyCandidates viaHybridOutcome and
Reference attention), an evidence-grounded preference calibration framework that uses ananchor, a
frozen copy of the generator taken before training, to identify which candidates to reinforce. The
anchor does not generate an answer. Instead, each candidate is fed to it as the response to the query
and the retrieved video, and the share of the attention from the candidate to the video that falls on the
annotated evidence rather than on the distractors indicates how strongly the candidate is grounded in
the evidence. ANCHOR combines thisanchor-based groundingwith outcome-level correctness to
rank the candidates sampled for the same input, so that those that are both correct and grounded rank
highest. As calibration is carried out through policy optimization, the ranking serves as the reward,
and the candidates ranked above the rest of their group become more likely. Because the anchor is
afrozencopy of the generator itself, the ranking needs no external grounding model and keeps the
same standard throughout training, so the generator can raise its reward only by changing what it
generates. As a result, the generator more often gives the correct answer in a single pass, as seen in
Fig. 1(a), and attends to the evidence rather than to the distractors, as seen in Fig. 1(b).
In our experiments, we train ANCHOR on V-RAGBench [ 13] with two backbones, Qwen3-VL-4B
and Gemma-4-E4B, and evaluate it both on V-RAGBench, where the evidence is always included
among a varying number of intra-video distractors, and on CG-Bench [ 4] as an out-of-distribution
test with end-to-end retrieval. We compare it with four methods for robust RAG generation and
standard SFT on the same backbones, and with five frontier MLLMs evaluated off the shelf. Beyond
accuracy, we examine whether the trained generators attend to the evidence, compare the anchor with
judge-based grounding signals, and use ANCHOR as the generator of agentic Video-RAG pipelines.
Our contributions are summarized as follows.
•We show that Video-RAG generation degrades under intra-video distractors even when the
evidence is retrieved, and that much of this failure is one of preference calibration, as the
correct answer is often among the generator’s candidates but is not the one it prefers.
•We propose ANCHOR, which calibrates the generator by ranking its own candidates with
outcome-level correctness and evidence grounding measured by a frozen anchor, and by
reinforcing the higher-ranked ones.
•ANCHOR improves accuracy under distractors by 12.6 and 10.1 points on two 4B-scale
backbones, outperforms all baselines on the same backbones, and extends to an out-of-
distribution benchmark and agentic Video-RAG pipelines at no additional inference cost.
2 Related Work
Long-Video Understanding.Previous studies on scaling MLLMs from short clips to hour-long
videos have largely focused on managing the volume of visual tokens [16, 24]. Input-level methods
reduce the visual input directly by pruning redundant spatial tokens, merging adjacent frames, or
2

1. Video -RAG 2. Candidate Sampling 3. Candidate Ranking 4. Policy Update
What did I do after cutting the cucumber?
Long video
 Retriever
Retrieved top -k chunks
GT evidence injectionGT evidence
Retrieved distractorxPolicy πθ
yi~ πθ(·|q, x)y1You sliced the 
carrots…
y2You poured in 
diced tomatoes…
y3You tore lettuce 
leaves…
y4You added red 
bell peppers…
yGYou mixed it 
with a spoon…⋮Outcome -level correctness
qy*yi
JudgeJudge confidence
Yes
NoCi
Ci= Sigmoid((ℓYES− ℓNO)/τ)
Evidence grounding
qxyi
Anchor π0Attention ai,u
Si
Si= Σuai,u· exp(− du²/2σ²)ri= Ci+ λSi
Rank within group
y2
y4
y1
⋮
y3
CiλSi
Group advantage
Âi= ri− mean( r)
Update policy πθ
qFigure 2: Overview of ANCHOR. (1) For each training query, the ground-truth evidence is injected
among top-ranked distractor chunks of the same video; (2) The policy πθsamples a group of candidate
responses; (3) Each candidate is scored for outcome-level correctness ( Ci) by a frozen judge and for
evidence grounding ( Si) by the anchor ( π0), a frozen copy of the generator whose attention shows
how much the candidate relies on the evidence; and (4) The combined reward ( ri) is compared within
the group, and candidates above the group mean are reinforced. The judge and the anchor are used
only during training.
selecting query-relevant keyframes [ 16,27]. Another line of work builds hierarchical memory banks
or converts video intervals into dense text captions so that an LLM can reason over long horizons
without holding raw frames in memory [ 25,8,40]. While both directions scale temporal coverage,
aggressive visual compression and caption bottlenecks can lose fine-grained spatial or temporal cues
needed for precise question answering [ 7,4]. Video-RAG avoids this information loss by indexing
video chunks and feeding raw frames only from segments relevant to a given query [ 21,10,13].
Within this paradigm, recent works design multimodal retrievers [ 13,34], build structured scene
graphs or multi-granular indexes [ 21,34], and employ iterative search agents to boost retrieval
recall [ 30,37,38]. However, these systems improve only what the generator receives and leave the
generator itself unchanged, so nothing leads it to prefer the answer grounded in the evidence over
those suggested by look-alike segments.
Robust Generation in RAG.Retrieval-augmented generation (RAG) retrieves top-ranked segments
with high similarity to a query and provides them as context to a generator [ 14]. By construction,
however, similarity-based retrieval inevitably introduces hard negatives alongside the ground-truth
evidence [ 6,11]. In text-based RAG, prior studies show that such retrieved distractors and their
positions degrade answer generation even when the ground-truth passage is present [ 18,6,1].
Treating these distractors primarily as external noise, existing text-RAG methods mitigate them by
reordering or filtering retrieved passages prior to generation [ 11,33], training models to critique
retrieved contexts [ 2,35], or fine-tuning generators on distractor-augmented inputs [ 42,39,26,22].
Extending robust generation to Video-RAG, however, presents distinct challenges. Unlike separate
text documents that can often be distinguished by lexical or topical cues, intra-video distractors come
from the same recording, sharing recurring scenes, people, and objects with the true evidence while
often supporting plausible answers of their own [ 13]. Moreover, each video segment spans thousands
of visual tokens across multiple frames, heavily diluting the decisive evidence within the context
[29,18]. Despite the challenges, how to calibrate a Video-RAG generator to favor evidence-grounded
answers amidst visually similar intra-video distractors remains unexplored.
3 ANCHOR Method
We propose ANCHOR, which calibrates a generator so that, among the responses it can produce
for an input, those that are correct and grounded in the evidence become the most likely. It ranks
the candidates sampled for each input by a criterion and reinforces the higher-ranked ones through
policy optimization, so the difficulty lies in the criterion. Neither an outcome-level check nor a
judge that grades the response reliably tells whether an answer is tied to the evidence, as look-alike
distractors yield similar responses. ANCHOR therefore ranks candidates bywherein the video they
are grounded, measured with ananchor, a frozen copy of the generator, as illustrated in Fig. 2.
3

3.1 Problem Formulation
Generation in Video-RAG.In this setup, a long video is split into fixed-length chunks, and for a query
qa retriever selects the top- kchunks, which are concatenated into the video input x= (c 1, . . . , c k).
The generator is a policy πθthat decodes a response y∼π θ(· |q, x) . During training, each instance
provides a reference answer y∗and a set Eof annotated evidence intervals, given on the timeline of
the concatenated input x. The chunks that overlap Eare evidence chunks, and the remaining chunks
ofx, which come from the same video, are distractors.
Preference Calibration.For an input (q, x) , we refer to the responses {yi}G
i=1∼π θ(· |q, x)
sampled from the generator as itscandidates, and our goal is to calibrate πθso that the more
appropriate candidates are also the more likely. Given a criterion Rthat scores each candidate as
ri=R(q, x, y i), this can be cast as on-policy reinforcement, in which the advantage of a candidate
is its score relative to the group, bAi=ri−1
GPG
j=1rj, and a policy-gradient update such as GRPO
[23] raises the likelihood of the candidates with a positive advantage while lowering that of the others.
This template leaves the criterion Ropen, and designing it is the problem we address, since Rhas
to score candidates that are sampled anew at every step and to separate a candidate grounded in the
evidence from an equally plausible one grounded in a look-alike distractor.
3.2 Anchor-Based Candidate Ranking
We now design the calibration criterion left open. A criterion based only on the outcome, that is,
on whether the final answer of a candidate matches the reference answer, is not sufficient. It tells
whether the answer is right, but not whether that answer comes from the evidence or from a look-alike
distractor. ANCHOR obtains this missing signal from ananchor π0, the generator frozen in its state
before training. Each candidate is provided to the anchor as its own answer to the query and the
video, and the share of the anchor’s attention that then falls on the evidence is taken as a signal of
how well the candidate is grounded in the evidence. We design Rto combine the two, so that the
scorer i=R(q, x, y i)of a candidate is:
ri=C 
yi;q, y∗
|{z}
outcome-level correctness+λ·S 
yi;q, x,E, π 0
| {z }
anchored evidence grounding,(1)
where the first term, Ci∈(0,1) , is computed from the answer without the video, the second,
Si∈(0,1] , from the anchor’s attention over the video without the reference answer, and λweights
the latter. As a candidate can be correct without being grounded in the evidence, or grounded in the
evidence and still wrong, the two terms are complementary, and riserves as the reward of yiin the
update above.
Outcome-level Correctness.The first term in Eq. (1)verifies the answer of a candidate against the
reference answer. As a binary verdict would express no preference within a group whose candidates
are all judged alike, we grade correctness continuously. A frozen judge1receives (q, y∗, yi)and is
prompted to outputYESorNOas its first token, and the logits of the two tokens are converted into:
C 
yi;q, y∗
= SigmoidℓYES,i−ℓNO,i
τ
∈(0,1),
ℓYES,i, ℓNO,i= Judge 
q, y∗, yi
,(2)
where a temperature τ >1 keeps the correctness score from collapsing to 0or1and thus preserves
score differences among candidates.
Anchored Evidence Grounding.The second term measures where in the video a candidate is
grounded. An MLLM encodes the video input xinto a sequence of visual tokens V, and it localizes
the visual content that a text refers to in the attention that a few of its heads pay to these tokens
[41,12]. ANCHOR takes this attention from the anchor. We denote by Hthe set of such heads in π0,
chosen as the attention heads whose attention best localizes the annotated evidence.2Rather than
1We use Qwen3.6-35B-A3B as a text-only judge. Its prompt and further details are given in Appendix A.
2We use |H|= 3 , as a few heads have been found sufficient for localization [ 12]. The heads are ranked by the AUROC of
their attention for the annotated evidence on a calibration subset of the training data and are fixed before training. Refer to
Appendix A.1 for details.
4

letting the anchor answer the query, we feed (q, x, y i)toπ0with teacher forcing, so that the candidate
yiserves as its response, and collect, over the heads in H, the attention that the positions predicting
the tokens of yipay to the visual tokens in V. Since the evidence is annotated in time, we partition V
along the timeline of xinto temporal units U, each u∈U covering one or a few consecutive frames
(see Appendix A.1 for details), and writeV u⊆ Vfor the visual tokens of unitu. For a candidatey i,
the share of the anchor’s attention that falls on unituis:
ai,u=1
ZiX
v∈V uX
h∈H|yi|X
t=1Attnh
π0 
v|q, x, y i,<t
,(3)
where Attnh
π0(v|q, x, y i,<t)is the attention of head hof the anchor on visual token vwhen
predicting thet-th token ofy i, andZ inormalizes the shares to sum to one overU.
Subsequently, the grounding scoreSin Eq. (1) is the mass that these shares place on the evidence:
S 
yi;q, x,E, π 0
=X
u∈Uai,uexp
−d2
u
2σ2
,(4)
where duis the temporal distance from unit uto the nearest interval in E, the ground-truth evidence
intervals ( du= 0if they overlap), and σis the kernel bandwidth. The grounding score is thus 1when
all of the anchor’s attention falls on the evidence and decreases as it moves toward the distractors.
The anchor suits this role for two reasons. It only has to assess a given answer rather than choose one,
so its attention remains informative even though the distractors confuse it as a generator. It is also
frozen, so the policy can raise the grounding score only by changing what it generates.
3.3 Training under Intra-Video Distractors
Training Inputs.Calibration requires inputs that contain the evidence together with the distractors
that would accompany it at inference, whereas raw retrieval outputs do not guarantee that the
evidence is present, and grounding cannot be reinforced without it. For each training instance, we
therefore always include the chunks that overlap the gold evidence E, kept as one contiguous block in
chronological order, and fill the remaining slots with the non-evidence chunks of the same video that
the retriever ranks highest forq, kept in the order of their retrieval rank.
These are the chunks that retrieval itself would place beside the evidence, and they are more distracting
than random chunks of the same or of another video. The evidence block is inserted at a random slot
ofx, so that the generator cannot locate the evidence by its position, andkis drawn from{3,5,10}
in equal proportions across training instances to vary the number of distractors.
Policy Update.At each training step, the policy model πθsamples Gcandidate responses for every
input, and each of them is scored by Eq. (1). To calibrate the generator toward the candidates that
are ranked highest, we then update πθwith the clipped GRPO objective [ 23], which is written in
simplified form as:
J(θ) =E i,t
min(ρ i,tbAi,¯ρi,tbAi)
−βKL(π θ∥π0),
bAi=ri−1
GGX
j=1rj,(5)
where ρi,tand¯ρi,tare the token-level likelihood ratio and its clipped value, and the advantage bAi
centers the score riof Eq. (1)within the group of Gcandidates, without dividing by the group
standard deviation [ 20]. The KL term keeps the policy close to the anchor π0, and the full objective
and implementation details are given in Appendix A.1.
The judge, the anchor, and Eare used only during training, so ANCHOR adds no inference overhead.
4 Experiment
Datasets.We train on queries from the V-RAGBench [ 13] training split, building inputs as in
Section 3.3. We evaluate on its 300test queries3and on 315queries from CG-Bench [ 4] as an
3Atk=3 , we exclude the 25queries whose evidence spans three or more chunks, so that every input contains at least one
distractor.
5

Table 1: Pass@1 comparison on V-RAGBench (in-distribution) and CG-Bench (out-of-distribution).
The best results are in bold.
MethodV-RAGBench (In-Distribution) CG-Bench (OOD, End-to-End Retrieval)
Idealk=3k=5k=10Noisy Avg. All Avg.Idealk=3k=5k=10Noisy Avg. All Avg.
Frontier MLLMs
Gemini-3.8-Flash‡0.7733 0.6873 0.6567 0.6200 0.6537 0.6843 0.6923 0.4677 0.5065 0.5747 0.5162 0.5606
Gemini-3.1-Flash-Lite‡0.7100 0.6109 0.5567 0.5100 0.5577 0.5966 0.5769 0.3806 0.4123 0.4221 0.4050 0.4483
GPT-5.6-luna‡0.5067 0.4655 0.4367 0.4267 0.4423 0.4587 0.4000 0.3302 0.3556 0.3365 0.3407 0.3556
Qwen3.8-Omni-Flash‡0.5700 0.4982 0.5000 0.5000 0.4994 0.5174 0.4586 0.3794 0.3754 0.4112 0.3885 0.4063
Qwen3.8-Flash‡0.5667 0.4909 0.4633 0.4267 0.4594 0.4868 0.4730 0.3619 0.3619 0.3873 0.3704 0.3960
Qwen3-VL-4B-Instruct
Base Model 0.5178 0.4145 0.3500 0.3178 0.3592 0.3997 0.4720 0.3407 0.3471 0.3471 0.3450 0.3767
+ SFT 0.5211 0.4291 0.4011 0.3589 0.3954 0.4275 0.4582 0.3259 0.3323 0.3122 0.3235 0.3571
+ RAFT 0.4811 0.4158 0.3822 0.3478 0.3810 0.4065 0.4317 0.3175 0.3344 0.3175 0.3231 0.3503
+ ReOrdering 0.5178 0.3952 0.3556 0.3467 0.3650 0.4040 0.4720 0.3323 0.3450 0.3534 0.3436 0.3757
+ RetROBUST 0.4911 0.4218 0.3956 0.3589 0.3912 0.4167 0.4339 0.3228 0.3206 0.3217 0.3217 0.3497
+ Implicit SFT 0.4900 0.4255 0.3878 0.3478 0.3859 0.4125 0.4349 0.3175 0.3238 0.3206 0.3206 0.3492
+ ANCHOR (Ours) 0.6278 0.5115 0.4900 0.4567 0.4853 0.5217 0.5397 0.3725 0.3704 0.3725 0.3718 0.4138
Gemma-4-E4B-it
Base Model 0.4000 0.3770 0.3511 0.3111 0.3455 0.3594 0.3122 0.2688 0.2751 0.2709 0.2716 0.2817
+ SFT 0.4389 0.4036 0.3733 0.3367 0.3703 0.3878 0.3704 0.2730 0.2762 0.2720 0.2737 0.2979
+ RAFT 0.4222 0.3709 0.3478 0.3267 0.3478 0.3668 0.3513 0.2688 0.2762 0.2698 0.2716 0.2915
+ ReOrdering 0.4000 0.3442 0.3300 0.3178 0.3303 0.3481 0.3122 0.2508 0.2825 0.2942 0.2758 0.2849
+ RetROBUST 0.3744 0.3491 0.3156 0.3000 0.3208 0.3345 0.3365 0.2635 0.2656 0.2624 0.2638 0.2820
+ Implicit SFT 0.4189 0.3685 0.3544 0.3011 0.3406 0.3606 0.3746 0.2762 0.2815 0.2688 0.2755 0.3003
+ ANCHOR (Ours) 0.5067 0.4812 0.4344 0.4256 0.4461 0.4616 0.4254 0.3577 0.3365 0.3577 0.3506 0.3693
out-of-distribution (OOD) benchmark. On V-RAGBench, the test inputs are built in the same way
with a fixed seed for the evidence position. On CG-Bench, the input xconsists of the top- kchunks
returned by Qwen3-VL-Embedding-8B [ 15], with no guarantee that the evidence is included. All
training-based methods use the same training queries, and more details are given in Appendix A.
Evaluation Protocol.To separate generation from retrieval, V-RAGBench inputs are built as in
Section 3.3 and thus always contain the ground-truth evidence, whereas CG-Bench inputs are the
top-kchunks returned by the retriever, so the evidence is not guaranteed to be present. We vary the
numberkof chunks given to the generator over{3,5,10}, so that a largerksurrounds the evidence
with more distractors, and, as a reference, also evaluate with the evidence chunks alone (Ideal), which
contains no distractor chunks. For both benchmarks, we report the Pass@ 1accuracy of each setting,
the average over the distractor settings (Noisy Avg.), and the average over all settings (All Avg.).
Baselines.We compare with two groups. The first consists of five frontier MLLMs evaluated
off-the-shelf, showing how strong general-purpose models behave under intra-video distractors. The
second covers the main strategies for noise-robust RAG generation, each given the same backbones,
LoRA settings, and visual budget as ANCHOR. RAFT [ 42] and RetROBUST [ 39] perturb the
training contexts, by removing the evidence or mixing in irrelevant chunks, so that the model learns a
noise-robust distribution. Implicit SFT [ 11] instead trains directly on raw retrieval outputs and learns
from the noise the retriever naturally produces. ReOrdering [ 11] requires no training and rearranges
the retrieved chunks at inference to counteract positional bias. We also include Standard SFT, trained
on the same inputs as ANCHOR with the reference answers as targets, which isolates the gain of our
preference calibration from that of the training data construction. The trained baselines are built on
the same evidence annotations as ANCHOR. Details of each baseline are given in Appendix A.2.
Implementation Details.Qwen3-VL-4B-Instruct and Gemma-4-E4B-it are trained with LoRA [ 9]
(r=64 ,α=128 ), and input videos are split into 120-second chunks. For ANCHOR, we sample G=8
candidates at temperature 1.0, setλ=3.5 , and use Qwen3.6-35B-A3B as the judge of Ciwithτ=2.
For the attention analyses, the grounding heads of each model are selected on training data by the
same AUROC-based procedure [19] as for the anchor. We report mean Pass@1accuracy over three
runs at temperature 0.4, with a single run for the proprietary models marked with ‡. All answers
are open-ended and graded by Gemini-3.1-Flash-Lite, unused in training. Further details, the results
re-judged by a GPT-based model, the agreement of the judge with human annotators, and the effect
ofλare given in Appendices A.1, B.1, and B.5.
6

4.1 Generation Bottleneck in Video-RAG
1.67
1.491.66
1.55
1.351.52
1.11.31.51.7
k = 3 k = 5 k = 10Attention Ratio
Correct Incorrect
Figure 3: Evidence attention ratio of Qwen3-
VL-4B for correct and incorrect responses
acrossk.We first analyze how intra-video distractors affect
generation before training. In Tab. 1, every model
on V-RAGBench falls below itsIdealaccuracy once
distractors are added, even though the evidence is al-
ways in the input. Gemma-4-E4B drops from 0.4000
to 0.3111 at k=10 , and even the strongest frontier
model, Gemini-3.8-Flash, from 0.7733 to 0.6200.
This confirms that a bottleneck of Video-RAG lies
in the generation stage. We then examine whether
the attention of the generator carries information
about these failures. Fig. 3 compares the attention
that Qwen3-VL-4B places on the evidence between
correct and incorrect responses. Correct responses place about 8–10% more attention on the evidence
than incorrect ones at every k, and the difference is statistically significant (Appendix B.2). How
strongly a response attends to the evidence is thus informative about its quality, yet a criterion based
on outcome-level correctness cannot observe it. This motivates ranking candidates by their evidence
grounding in the retrieved video as a complement to correctness.
4.2 Main Results
Quantitative Results.Tab. 1 compares ANCHOR with five baselines and five frontier MLLMs. On
V-RAGBench, existing baselines bring limited gains. Even the best one, SFT, improvesNoisy Avg.
by only 3.62 points on Qwen3-VL-4B and 2.48 points on Gemma-4-E4B. In contrast, ANCHOR
achieves the highest accuracy among the methods on the same backbone in every setting, raising
Noisy Avg.by 12.61 points on Qwen3-VL-4B and 10.06 points on Gemma-4-E4B over the base
models. These gains, including those over SFT, are significant under a paired bootstrap that resamples
queries (Appendix B.3). ANCHOR also improvesIdeal. In fact,Idealis not free of interference,
since the evidence covers only a short interval of its 120-second chunk and must still be located. The
benefit of ANCHOR is therefore not limited to inputs with retrieved distractors, as it also attends to
the evidence interval within the chunk more often underIdeal(Appendix B.2).
ANCHOR also improves on the out-of-distribution CG-Bench, where chunks are retrieved end-to-end
without guaranteed evidence. On Qwen3-VL-4B, all five baselines fall below the base model inAll
Avg., whereas ANCHOR improves it from 0.3767 to 0.4138, and from 0.2817 to 0.3693 on Gemma-
4-E4B. With Qwen3-VL-4B, ANCHOR reaches an accuracy comparable to that of some frontier
models evaluated off-the-shelf, such as GPT-5.6-luna and Qwen3.8-Flash, on both benchmarks. The
gain further holds against baselines trained with additional steps (Appendix B.7), with end-to-end
retrieval on V-RAGBench (Appendix B.8), and on another backbone (Appendix B.9).
Table 2: Accuracy under distractors on the
queries that the base model answers correctly
underIdeal.
Backbone Methodk=3k=5k=10Avg.
Qwen3-VL-4BBase 0.681 0.583 0.528 0.595
SFT 0.612 0.583 0.521 0.571
ANCHOR 0.707 0.689 0.658 0.684
Gemma-4-E4BBase 0.658 0.645 0.548 0.616
SFT 0.620 0.570 0.507 0.565
ANCHOR 0.730 0.675 0.631 0.678Robustness to Distractors.We analyze whether
ANCHOR makes the generator more robust to dis-
tractors, beyond improving its accuracy. A higher
accuracy under distractors does not by itself indi-
cate robustness, since a method that answers more
queries from the evidence alone will also answer
more of them under distractors. To separate the
two, we evaluate the methods on the queries that
the base model already answers correctly under
Ideal(Tab. 2), a set chosen independently of any
trained model. We then measure how many of these
answers are retained once distractors are added. On
these queries, ANCHOR exceeds SFT, the strongest baseline, under distractors by 11.3 points on
both backbones (both p <0.001 ). SFT even falls below the base model, losing answers the base
model already gives. The gap between ANCHOR and SFT also holds on the queries that all three
models answer correctly (Appendix B.3).
7

Q. When the man in the black shirt 
A.Orange
Noise Chunk Noise Chunk Noise Chunk
 GTChunk Noise Chunk
 
 
 
 
 
 
 
 
Base
···
 ···
 
 
 
 
 
 
 
SFT
 ···
 ··· 
 
 
 
 
 
RetRo .
···
 ···
 
 
 
 
ANCHOR
···
 ···
 
 
 
High
 
 
 
Low
 
 
 
points to the watch on his left wrist, what color is the text on his right sleeve?
 
 
 Figure 4: Qualitative comparison of visual attention. Attention over the retrieved chunks during
generation. The baselines attend mostly to visually similar noise chunks, whereas ANCHOR focuses
on the GT chunk and answers correctly (RetRo. denotes RetROBUST [39]).
2030
012.928.1
23.033.3
Qwen3 -VL-4B19.724.7
20.931.8
Gemma -4-E4BChance
17.5(a) Evidence groundingAttention Hit@1 (%)
4050
046.050.4 49.354.3
Qwen3 -VL-4B37.836.139.350.7
Gemma -4-E4B(b) Grounded generationP(Correct | Hit) (%)
Base SFT RAFT ANCHOR (Ours)
Figure 5: Evidence grounding analysis on V-
RAGBench. (a) Attention Hit@ 1, the rate
at which the attention peak falls within 30
seconds of the evidence interval (dashed line:
17.5% chance level). (b) Accuracy among the
hits,P(Correct|Hit).Evidence Grounding Analysis.To examine
whether a generator trained with ANCHOR draws
on the evidence at inference, we follow prior
work [ 32,12] and analyze where each model
attends while generating its response on V-
RAGBench, using grounding heads selected for
every model by the same procedure. As a proxy
for grounding, we count a response as ahitwhen
its attention peak falls within 30 seconds of the evi-
dence interval, although a miss does not imply that
the evidence received no attention. In Fig. 5(a),
the base models stay near or below the chance
level at 12.9% on Qwen3-VL-4B and 19.7% on
Gemma-4-E4B, while ANCHOR achieves the high-
est hit rate at 33.3% and 31.8%. ANCHOR also
answers correctly most often among the hits, rais-
ingP(Correct|Hit) from 46.0% to 54.3% and
from 37.8% to 50.7% (Fig. 5(b)). SFT also attends
to the evidence more often than the base model,
though less often than ANCHOR, but its accuracy among the hits improves less or even drops. Fig. 4
visualizes an example, where ANCHOR attends to the ground-truth chunk rather than to the distractor
and answers correctly.
8

4.3 Analysis of Reward Design
Table 3: Ablation of ANCHOR on V-
RAGBench. Combining outcome-level cor-
rectness Ciand anchored evidence ground-
ingSiyields clear gains across ideal and
noisy settings.
RewardIdealNoisy All
Base Model 0.5178 0.3592 0.3997
Grounding Only (S i) 0.5367 0.4015 0.4360
Correctness Only (C i) 0.5933 0.4350 0.4755
ANCHOR (C i+λS i, Ours) 0.6278 0.4853 0.5217Reward Components.To examine whether each
term of Eq. (1)contributes, Tab. 3 ablates the two
terms of ANCHOR individually. Using the cor-
rectness score Cialone raisesNoisyaccuracy from
0.3592 to 0.4350, which shows that calibrating pref-
erences toward correct candidates is effective. Using
the grounding score Sialone, which carries no direct
signal for answer correctness, still improvesNoisy
accuracy to 0.4015 by favoring candidates whose
anchor attention falls on the evidence. Combining
the two in ANCHOR improves all settings, reaching
0.4853 inNoisy. The gain over correctness alone in
Allis 4.62 points, which is significant under a query-
level paired bootstrap ( p= 0.004 ). Further details, including the grounding analysis of the model
trained with correctness alone and the statistical significance tests, are provided in Appendix B.4.
Table 4: Comparison with GRPO methods
using alternative grounding signals on V-
RAGBench. Other grounding signals remain
below ANCHOR in all settings.
RewardIdealNoisy All
Base Model 0.5178 0.3592 0.3997
Ext. LLM Score Only 0.5611 0.3604 0.4116
Ci+ Ext. Judge 0.5533 0.4392 0.4684
Ci+ Self-Judge 0.5622 0.4396 0.4709
ANCHOR (C i+λS i, Ours) 0.6278 0.4853 0.5217Alternative Grounding Signals.Evidence ground-
ing can also be estimated without attention, by
prompting a judge to grade how well each candidate
is supported by frames sampled from the evidence
intervals. Tab. 4 compares ANCHOR with three such
judge-based signals. A single score from an exter-
nal LLM that replaces both terms improvesIdealto
0.5611 but leavesNoisyat 0.3604, close to the base
model. Retaining Ciand replacing only Siwith a
grounding score from an external LLM or from the
anchor π0prompted as a judge yields 0.4392 and
0.4396 inNoisy. These judge scores are mapped onto
the distribution of Siby quantiles and combined with
the same weight, so both alternatives are as dense as Si. They nevertheless stay at the level of
correctness alone in Tab. 3 and well below the 0.4853 of ANCHOR, which indicates that the gain
comes from what the attention signal measures rather than from adding a second continuous term. We
attribute this gap to the kind of signal each provides. A judge assesses the content of a candidate, and
content alone may not identify its source, since a candidate drawn from a visually similar distractor
can describe the same scene and entities as one drawn from the evidence. This ambiguity is likely
to remain even if the judge is given more of the input, as it would still have to tell visually similar
segments apart from the text of the candidate. The anchor attention instead indicates which segment
of the input each candidate is tied to, which can help separate such candidates.
4.4 Integration with Video-RAG Pipelines
32.1 31.7 29.3 30.141.0 41.836.9 36.8
01020304050
VideoAgent WorldMM VideoAgent WorldMMAccuracy (%)
Qwen3 -VL-4B Gemma -4-E4B
Base + ANCHOR (Ours)
Figure 6: Accuracy of VideoAgent and
WorldMM on V-RAGBench with the base
models and with those trained with ANCHOR.Prior work on Video-RAG changes what the gener-
ator receives, through agentic retrieval or frame se-
lection. We therefore examine whether ANCHOR
complements them and brings further gains when
combined.
Agentic Retrieval.Agentic frameworks retrieve
over multiple steps, but their final answer is still
produced by a generator that reads the retrieved
chunks. We therefore replace this generator with
one trained with ANCHOR in two frameworks,
VideoAgent [ 30] and WorldMM [ 37]. As shown in
Fig. 6, accuracy improves by 8.9 and 10.1 points
on Qwen3-VL-4B and by 7.6 and 6.7 points on
Gemma-4-E4B, so the gain of ANCHOR carries over to agentic pipelines.
9

Table 5: Comparison and combination with
query-aware frame selection on V-RAGBench
(Qwen3-VL-4B). Here, AKS [ 27] reduces the
k=10input from 90.3K to 46.1K tokens.
Method Ideal Noisy All
Base Model 0.5178 0.3592 0.3997
+ AKS 0.4911 0.3710 0.4017
+ANCHOR 0.6278 0.4853 0.5217
+ AKS &ANCHOR 0.6100 0.4910 0.5214Frame Selection.Frame selection keeps only
the frames relevant to the query before genera-
tion. Tab. 5 compares ANCHOR with AKS [ 27],
which selects query-relevant keyframes. AN-
CHOR alone reaches 0.4853 inNoisy, well above
the 0.3710 of AKS, so training the generator is
more effective here than filtering its input. The
two also combine: with AKS, ANCHOR reaches
0.4910 inNoisywhile reading about half of the
tokens at k=10 . ANCHOR also keeps most of its
gain under token compression (Appendix B.6).
5 Conclusion
We showed that distractor interference creates a generation bottleneck in Video-RAG, even when the
evidence is correctly retrieved. To address this, we proposed ANCHOR, which ranks candidates by
outcome-level correctness and evidence grounding, measured with a frozen anchor, and reinforces the
higher-ranked ones. It improves accuracy under distractors on two backbones, transfers to an OOD
benchmark, and complements existing pipelines without inference overhead, showing that preference
calibration is key to robust generation in the Video-RAG setup.
LLM Usage Statement
We used Claude (Anthropic) for code development, graph visualization, manuscript editing, and
verification of the cited references. We also used ChatGPT (OpenAI) to obtain feedback on drafts.
LLMs are also part of the method and its evaluation. Qwen3.6-35B-A3B serves as the training judge
that scores outcome-level correctness, and Gemini-3.1-Flash-Lite and GPT-6-luna grade the answers
at evaluation. The evaluated models are listed in Tab. 1. All research decisions, including problem
formulation, method design, experimental setup, and interpretation of results, were made by the
authors.
References
[1]Chen Amiraz, Florin Cuconasu, Simone Filice, and Zohar Karnin. The distracting effect:
Understanding irrelevant passages in rag. InACL, 2025.
[2]Akari Asai, Zeqiu Wu, Yizhong Wang, Avirup Sil, and Hannaneh Hajishirzi. Self-rag: Learning
to retrieve, generate, and critique through self-reflection. InICLR, 2024.
[3] Angelica Chen, Sadhika Malladi, Lily H Zhang, Xinyi Chen, Qiuyi Zhang, Rajesh Ranganath,
and Kyunghyun Cho. Preference learning algorithms do not learn preference rankings. In
NeurIPS, 2024.
[4]Guo Chen, Yicheng Liu, Yifei Huang, Baoqi Pei, Jilan Xu, Yuping He, Tong Lu, Yali Wang,
and Limin Wang. Cg-bench: Clue-grounded question answering benchmark for long video
understanding. InICLR, 2025.
[5]Liang Chen, Haozhe Zhao, Tianyu Liu, Shuai Bai, Junyang Lin, Chang Zhou, and Baobao
Chang. An image is worth 1/2 tokens after layer 2: Plug-and-play inference acceleration for
large vision-language models. InECCV, 2024.
[6]Florin Cuconasu, Giovanni Trappolini, Federico Siciliano, Simone Filice, Cesare Campagnano,
Yoelle Maarek, Nicola Tonellotto, and Fabrizio Silvestri. The power of noise: Redefining
retrieval for rag systems. InSIGIR, 2024.
[7]Chaoyou Fu, Yuhan Dai, Yongdong Luo, Lei Li, Shuhuai Ren, Renrui Zhang, Zihan Wang,
Chenyu Zhou, Yunhang Shen, Mengdan Zhang, et al. Video-mme: The first-ever comprehensive
evaluation benchmark of multi-modal llms in video analysis. InCVPR, 2025.
10

[8]Bo He, Hengduo Li, Young Kyun Jang, Menglin Jia, Xuefei Cao, Ashish Shah, Abhinav
Shrivastava, and Ser-Nam Lim. Ma-lmm: Memory-augmented large multimodal model for
long-term video understanding. InCVPR, 2024.
[9]Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang,
Lu Wang, and Weizhu Chen. Lora: Low-rank adaptation of large language models.arXiv
preprint arXiv:2106.09685, 2021.
[10] Soyeong Jeong, Kangsan Kim, Jinheon Baek, and Sung Ju Hwang. Videorag: Retrieval-
augmented generation over video corpus. InACL-Findings, 2025.
[11] Bowen Jin, Jinsung Yoon, Jiawei Han, and Sercan Arik. Long-context llms meet rag: Overcom-
ing challenges for long inputs in rag. InICLR, 2025.
[12] Seil Kang, Jinyeong Kim, Junhyeok Kim, and Seong Jae Hwang. Your large vision-language
model only needs a few attention heads for visual grounding. InCVPR, 2025.
[13] Yuho Lee, Jisu Shin, Nicole Hee-Yeon Kim, Jihwan Bang, Juntae Lee, Kyuwoong Hwang, Fatih
Porikli, and Hwanjun Song. Rethinking rag in long videos: What to retrieve and how to use it?
arXiv preprint arXiv:2606.13141, 2026.
[14] Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman
Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, et al. Retrieval-augmented
generation for knowledge-intensive nlp tasks. InNeurIPS, 2020.
[15] Mingxin Li, Yanzhao Zhang, Dingkun Long, Keqin Chen, Sibo Song, Shuai Bai, Zhibo Yang,
Pengjun Xie, An Yang, Dayiheng Liu, et al. Qwen3-vl-embedding and qwen3-vl-reranker:
A unified framework for state-of-the-art multimodal retrieval and ranking.arXiv preprint
arXiv:2601.04720, 2026.
[16] Yanwei Li, Chengyao Wang, and Jiaya Jia. Llama-vid: An image is worth 2 tokens in large
language models. InECCV, 2024.
[17] Jizhihui Liu, Guangdao Zhu, Feiyi Du, Niu Lian, Jun Li, Bin Chen, Weili Guan, and Yaowei
Wang. Hiprune: Hierarchical attention for efficient token pruning in vision-language models. In
ACL-Findings, 2026.
[18] Nelson F Liu, Kevin Lin, John Hewitt, Ashwin Paranjape, Michele Bevilacqua, Fabio Petroni,
and Percy Liang. Lost in the middle: How language models use long contexts.Transactions of
the Association for Computational Linguistics, 12:157–173, 2024.
[19] Zhining Liu, Ziyi Chen, Hui Liu, Chen Luo, Xianfeng Tang, Suhang Wang, Jingying Zeng,
Zhenwei Dai, Zhan Shi, Tianxin Wei, et al. Seeing but not believing: Probing the disconnect
between visual attention and answer correctness in vlms. InICLR, 2026.
[20] Zichen Liu, Changyu Chen, Wenjun Li, Penghui Qi, Tianyu Pang, Chao Du, Wee Sun Lee,
and Min Lin. Understanding r1-zero-like training: A critical perspective.arXiv preprint
arXiv:2503.20783, 2025.
[21] Yongdong Luo, Xiawu Zheng, Guilin Li, Shukang Yin, Haojia Lin, Chaoyou Fu, Jinfa Huang,
Jiayi Ji, Fei Chao, Jiebo Luo, and Rongrong Ji. Video-rag: Visually-aligned retrieval-augmented
long video comprehension. InNeurIPS, 2025.
[22] Yingtao Ren, Xiao Luo, Yu-Cheng Chang, and Chin-teng Lin. Context-attended adversarial
reinforcement learning for robust multi-step retrieval augmented generation. InACL-Findings,
2026.
[23] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang,
Mingchuan Zhang, Y . K. Li, Y . Wu, and Daya Guo. DeepSeekMath: Pushing the limits of
mathematical reasoning in open language models.arXiv preprint arXiv:2402.03300, 2024.
[24] Xiaoqian Shen, Yunyang Xiong, Changsheng Zhao, Lemeng Wu, Jun Chen, Chenchen Zhu,
Zechun Liu, Fanyi Xiao, Balakrishnan Varadarajan, Florian Bordes, et al. Longvu: Spa-
tiotemporal adaptive compression for long video-language understanding.arXiv preprint
arXiv:2410.17434, 2024.
11

[25] Enxin Song, Wenhao Chai, Guanhong Wang, Yucheng Zhang, Haoyang Zhou, Feiyang Wu,
Haozhe Chi, Xun Guo, Tian Ye, Yanting Zhang, et al. Moviechat: From dense token to sparse
memory for long video understanding. InCVPR, 2024.
[26] Hwanjun Song, Jeonghwan Choi, and Minseok Kim. Aligning extraction and generation for
robust retrieval-augmented generation. InWSDM, 2026.
[27] Xi Tang, Jihao Qiu, Lingxi Xie, Yunjie Tian, Jianbin Jiao, and Qixiang Ye. Adaptive keyframe
sampling for long video understanding. InCVPR, 2025.
[28] Santo M. A. R. Thies, Viktor Bengs, Timo Kaufmann, Sebastian J. V ollmer, and Eyke
Hüllermeier. Calibrated preference learning: The case of label ranking.arXiv preprint
arXiv:2605.30447, 2026.
[29] Hengyi Wang, Haizhou Shi, Shiwei Tan, Weiyi Qin, Wenyuan Wang, Tunyu Zhang, Akshay
Nambi, Tanuja Ganu, and Hao Wang. Multimodal needle in a haystack: Benchmarking long-
context capability of multimodal large language models. InNAACL, 2025.
[30] Xiaohan Wang, Yuhui Zhang, Orr Zohar, and Serena Yeung-Levy. Videoagent: Long-form
video understanding with large language model as agent. InECCV, 2024.
[31] Wenhao Wu, Yizhong Wang, Guangxuan Xiao, Hao Peng, and Yao Fu. Retrieval head mecha-
nistically explains long-context factuality. InICLR, 2025.
[32] Junbin Xiao, Angela Yao, Yicong Li, and Tat-Seng Chua. Can i trust your answer? visually
grounded video question answering. InCVPR, 2024.
[33] Fangyuan Xu, Weijia Shi, and Eunsol Choi. Recomp: Improving retrieval-augmented lms with
context compression and selective augmentation. InICLR, 2024.
[34] Zhucun Xue, Jiangning Zhang, Xurong Xie, Yuxuan Cai, Yong Liu, Xiangtai Li, and Dacheng
Tao. Adavideorag: Omni-contextual adaptive retrieval-augmented efficient long video under-
standing.arXiv preprint arXiv:2506.13589, 2025.
[35] Shi-Qi Yan, Jia-Chen Gu, Yun Zhu, and Zhen-Hua Ling. Corrective retrieval augmented
generation. InIJCNLP-AACL-Findings, 2026.
[36] Jingkang Yang, Shuai Liu, Hongming Guo, Yuhao Dong, Xiamengwei Zhang, Sicheng Zhang,
Pengyun Wang, Zitang Zhou, Binzhu Xie, Ziyue Wang, et al. Egolife: Towards egocentric life
assistant. InCVPR, 2025.
[37] Woongyeong Yeo, Kangsan Kim, Jaehong Yoon, and Sung Ju Hwang. Worldmm: Dynamic
multimodal memory agent for long video reasoning. InCVPR, 2026.
[38] Xinlei Yin, Xiulian Peng, Xiao Li, Zhiwei Xiong, and Yan Lu. Hierarchical long video
understanding with audiovisual entity cohesion and agentic search. InCVPR, 2026.
[39] Ori Yoran, Tomer Wolfson, Ori Ram, and Jonathan Berant. Making retrieval-augmented
language models robust to irrelevant context. InICLR, 2024.
[40] Ce Zhang, Taixi Lu, Md Mohaiminul Islam, Ziyang Wang, Shoubin Yu, Mohit Bansal, and
Gedas Bertasius. A simple llm framework for long-range video question-answering. InEMNLP,
2024.
[41] Jiarui Zhang, Mahyar Khayatkhoei, Prateek Chhikara, and Filip Ilievski. Mllms know where to
look: Training-free perception of small visual details with multimodal llms. InICLR, 2025.
[42] Tianjun Zhang, Shishir G Patil, Naman Jain, Sheng Shen, Matei Zaharia, Ion Stoica, and
Joseph E Gonzalez. Raft: Adapting language model to domain specific rag.arXiv preprint
arXiv:2403.10131, 2024.
12

Table 6: Models used in our experiments.
Model Checkpoint Purpose
Open-weight models
Qwen3-VL-4B-Instruct Qwen/Qwen3-VL-4B-Instruct Generator backbone
Gemma-4-E4B-it google/gemma-4-E4B-it Generator backbone
Gemma-4-E2B-it google/gemma-4-E2B-it Smaller generator backbone (Sec. B.9)
Qwen3-VL-Embedding-8B Qwen/Qwen3-VL-Embedding-8B Retriever for training and evaluation inputs
Qwen3-VL-Embedding-2B Qwen/Qwen3-VL-Embedding-2B Alternative retriever (Sec. B.8)
Qwen3.6-35B-A3B Qwen/Qwen3.6-35B-A3B Training judge for the correctness score
Proprietary models
Gemini-3.8-Flash gemini-3.8-flash Frontier model
Gemini-3.1-Flash-Lite gemini-3.1-flash-lite Frontier model & Evaluation judge
Qwen3.8-Omni-Flash qwen/qwen3.8-omni-flash Frontier model
Qwen3.8-Flash qwen/qwen3.8-flash Frontier model
GPT-5.6-luna gpt-5.6-luna Frontier model
GPT-6-luna gpt-6-luna Second evaluation judge (Sec. B.1)
This appendix provides additional details on ANCHOR. Sec. A provides the implementation details
of training, the baselines, and evaluation, and Sec. B reports additional experiments and analyses that
support the results of the main text.
A Implementation Details
A.1 Training
Datasets.V-RAGBench [ 13] consists of queries drawn from 216 long egocentric videos, where each
query is tied to evidence that does not recur elsewhere in the video. CG-Bench [ 4] covers open-
domain videos collected from the internet, which span 14 categories such as life records, gaming,
art and culture, music and TV shows, sports, and driving, and each question is annotated with the
clue intervals that support the answer. From CG-Bench, we use 315 perception queries with a single
clue interval, drawn from 153 videos of at least 40 minutes. For the V-RAGBench training set, kis
drawn from {3,5,10} in equal proportion, and the evidence block is inserted at a random slot. All
videos are split into 120-second chunks, each encoded into about 8.4K to 9K visual tokens on both
backbones, so an input with k=10 chunks amounts to about 90K tokens. The same budget is used for
training and evaluation.
Model specification.Tab. 6 lists the open-weight and proprietary models used in our experiments.
Outcome-level correctness.The judge runs at temperature 0without reasoning, so that the first
generated token is the verdict, and Ciis computed from the logits of the YESandNOtokens at that
position. Its prompt is given in Fig. 8.
Anchored evidence grounding.We feed (q, x, y i)into the frozen anchor π0with teacher forcing
and read the attention from the response positions to the visual tokens on its grounding heads. A
temporal unit is the smallest span of video that a group of visual tokens covers. It is fixed by the
video tokenizer of each model and is not a design choice of ours. It corresponds to one temporal
patch for Qwen3-VL (2 seconds) and to one frame for Gemma-4 (3.75 seconds).
Grounding heads.Following prior work that identifies a few attention heads localizing the content
that a text refers to [ 31,12], we select three heads per model by the AUROC with which their attention
localizes the annotated evidence on calibration inputs from the training split. The selected heads lie in
layer 23 for Qwen3-VL-4B-Instruct and in layers 23 and 29 for Gemma-4-E4B-it. For the grounding
score, they are fixed before training.
Training objective.In full, the objective of ANCHOR is averaged over the N=P
i|yi|response
tokens in the batch:
J(θ) =1
NX
i|yi|X
t=1 
ℓi,t−β k i,t
,
ℓi,t= min 
ρi,tbAi,¯ρi,tbAi
,(6)
13

Generation Prompt
[Chunk 1]<video_1>[Chunk 2]<video_2>. . . [Chunk{num_chunks}]<video_K>
Question:{question}
The{num_chunks} video clips above were related video segments for this question. Some clips may be irrelevant.
Answer the question concisely based on the relevant clip(s).
Figure 7: Prompt given to the generator.
where ρi,tis the ratio between the probabilities that the current policy and the policy before the
update assign to token yi,t,¯ρi,tis its value clipped to [1−ϵ,1 +ϵ] , andki,tis a per-token estimate of
the KL divergence from the anchor π0, computed as si,t−logs i,t−1withsi,t=π0(yi,t)/πθ(yi,t).
We useϵ= 0.2andβ= 0.001.
Training hyperparameters.LoRA adapters ( r= 64 ,α= 128 ) are attached to all linear projections
of the language model and merged into the base weights for inference. Each training step uses a
batch of 12 inputs, and for each input, we sample G= 8 candidates with temperature 1.0and at most
256 new tokens. The grounding score in Eq. (4) uses a kernel bandwidth of σ= 4 seconds. We use
AdamW with learning rate 5×10−5, weight decay 0.01, a constant schedule, gradient clipping at
1.0, and no warm-up. Training runs for 75 steps on three NVIDIA H200 GPUs.
A.2 Baselines
Training baselines.All trained baselines use the same backbones, LoRA configuration, visual
budget, and training queries as ANCHOR, with the reference answer as the target. RAFT replaces
the evidence with hard negatives in 50% of the training queries. RetROBUST mixes evidence,
low-ranked, and random chunks in equal proportion. Implicit SFT uses the top- kchunks returned
by the retriever. ReOrdering is training-free and follows the same setup as prior work [ 11]. The
supervised baselines use AdamW with learning rate 5×10−5, weight decay 0.01, a cosine schedule
with 3% warm-up, gradient clipping at 1.0, a batch of 8 inputs, and 112 optimizer steps. This matches
the number of training inputs used for ANCHOR.
Proprietary models.The models marked with ‡in Tab. 1 are proprietary and are evaluated through
their APIs. GPT-5.6-luna does not take video input through the API, so the frames of each chunk are
sent as images, following common practice [ 4,7]. On CG-Bench, the content filter of the provider
refused 22 of the 1,260 inputs for each of Gemini-3.8-Flash, Gemini-3.1-Flash-Lite, and Qwen3.8-
Omni-Flash, and we exclude them when computing the accuracies of these three models in Tab. 1.
Counting them as all correct or all incorrect changesAll Avg.by at most 1.1 points and does not alter
the ranking of the frontier models. The two frontier models that we compare ANCHOR with in the
main text, GPT-5.6-luna and Qwen3.8-Flash, have no refused inputs.
A.3 Evaluation
Metrics.Noisy Avg.andAll Avg.are averaged over evaluations. On V-RAGBench, they cover the
875 distractor evaluations and all 1,175 evaluations includingIdeal, respectively. On CG-Bench, they
cover 945 and 1,260 evaluations.
Prompts.Fig. 7 shows the prompt given to the generator and Fig. 8 shows the judge prompt.
B Additional Experiments and Analyses
B.1 Judge Reliability
As all answers are open-ended, correctness cannot be decided by string matching and is graded by an
LLM judge. The main results use Gemini-3.1-Flash-Lite, a different model from the training judge
(Qwen3.6-35B-A3B). We support the reliability of this protocol in two ways, with a second judge
and with human annotation.
14

Judge Prompt
You are a strict evaluator judging whether a candidate answer to a question about video content is correct, using a reference
answer as the ground truth.
Question:{question}
Reference Answer:{reference}
Candidate Answer:{candidate}
Evaluation criteria:
•YES: The candidate answer captures the key factual content of the reference answer. It does not need to match
word-for-word, but must convey the core information. Some additional details or differences in phrasing are
acceptable.
•NO: The candidate answer is factually wrong, contradicts the reference, misses the central point, is vague or
generic where the reference is specific, or admits it cannot answer the question when the reference provides a
clear answer.
Important: Focus on whether the essential facts match, not surface-level wording. A shorter answer that gets the key facts
right is YES. A longer answer that misses the main point is NO.
Answer with ONLY “YES” or “NO” followed by a one-sentence reason.
Format: [YES/NO]: [REASON]
Figure 8: Prompt given to the judge model.
Table 7: Results of Tab. 1 re-judged by GPT-6-luna. ‡: API evaluation; bold: best per backbone
group.
MethodV-RAGBench (In-Distribution) CG-Bench (OOD, End-to-End Retrieval)
Idealk=3k=5k=10Noisy Avg. All Avg.Idealk=3k=5k=10Noisy Avg. All Avg.
Frontier MLLMs
Gemini-3.8-Flash‡0.7033 0.6436 0.6167 0.5900 0.6160 0.6383 0.6378 0.4290 0.4838 0.5390 0.4839 0.5224
Gemini-3.1-Flash-Lite‡0.6533 0.5309 0.4900 0.4567 0.4914 0.5328 0.5160 0.3323 0.3539 0.3766 0.3543 0.3947
GPT-5.6-luna‡0.4533 0.4036 0.3667 0.3567 0.3749 0.3949 0.3492 0.2730 0.2889 0.2825 0.2815 0.2984
Qwen3.8-Omni-Flash‡0.5100 0.4436 0.4400 0.4500 0.4446 0.4613 0.3949 0.3280 0.3366 0.3465 0.3370 0.3515
Qwen3.8-Flash‡0.4800 0.3891 0.3967 0.3400 0.3749 0.4017 0.3968 0.2984 0.3175 0.3429 0.3196 0.3389
Qwen3-VL-4B-Instruct
Base Model 0.4267 0.3285 0.2811 0.2511 0.2857 0.3217 0.4201 0.2857 0.2984 0.3005 0.2949 0.3262
+ SFT 0.4467 0.3564 0.3433 0.3022 0.3333 0.3623 0.4042 0.2804 0.2921 0.2720 0.2815 0.3122
+ RAFT 0.4056 0.3600 0.3178 0.2933 0.3227 0.3438 0.3788 0.2730 0.2847 0.2614 0.2730 0.2995
+ ReOrdering 0.4267 0.3152 0.2944 0.2789 0.2956 0.3291 0.4201 0.2825 0.2952 0.3026 0.2935 0.3251
+ RetROBUST 0.4100 0.3782 0.3411 0.2944 0.3368 0.3555 0.3799 0.2720 0.2677 0.2730 0.2709 0.2981
+ Implicit SFT 0.4156 0.3661 0.3256 0.2822 0.3234 0.3470 0.3820 0.2688 0.2825 0.2751 0.2755 0.3021
+ ANCHOR (Ours) 0.5678 0.4691 0.4533 0.4022 0.4408 0.4732 0.5048 0.3354 0.3217 0.3291 0.3287 0.3728
Gemma-4-E4B-it
Base Model 0.3056 0.3030 0.2789 0.2422 0.2739 0.2820 0.2889 0.2328 0.2265 0.2339 0.2310 0.2455
+ SFT 0.3533 0.3164 0.2878 0.2667 0.2895 0.3058 0.3122 0.2339 0.2296 0.2339 0.2325 0.2524
+ RAFT 0.3489 0.3006 0.2733 0.2611 0.2777 0.2959 0.2984 0.2265 0.2254 0.2286 0.2268 0.2447
+ ReOrdering 0.3056 0.2752 0.2700 0.2667 0.2705 0.2794 0.2889 0.2201 0.2402 0.2529 0.2377 0.2505
+ RetROBUST 0.2978 0.2727 0.2367 0.2278 0.2450 0.2584 0.2836 0.2222 0.2265 0.2212 0.2233 0.2384
+ Implicit SFT 0.3367 0.2873 0.2767 0.2378 0.2667 0.2845 0.3058 0.2339 0.2381 0.2254 0.2325 0.2508
+ ANCHOR (Ours) 0.4478 0.4412 0.4089 0.3756 0.4076 0.4179 0.3958 0.3132 0.3016 0.3259 0.3136 0.3341
Second judge.To check that the results do not depend on the judge, we re-judge the same responses
with a judge from a different provider, GPT-6-luna (Tab. 7). This judge is stricter, and all accuracies
are lower than in Tab. 1. The ranking is nevertheless unchanged. ANCHOR remains the best method
in every setting on both backbones, and itsNoisy Avg.on V-RAGBench is 15.5 and 13.4 points above
the base models.
Human annotation.We further verify the evaluation judge against human labels. Every sampled
response is labeled independently by two annotators. All annotators are adults studying science
or engineering whose English is at the C2 level of the CEFR scale, and their pay exceeds the U.S.
federal minimum wage. We sample 400 responses at random, corresponding to a 95% confidence
interval with a margin of ±5points over the full set of about 110K judged responses behind Tab. 1,
with stratification over dataset, model group, input setting, and judge verdict. Each annotator decides
whether the response is correct without access to the other annotator’s label. The two annotators agree
15

on 98.0% of the responses (Cohen’s κ= 0.958 , almost perfect agreement), and a third annotator
resolves the remaining 8. Against the resolved labels, Gemini-3.1-Flash-Lite, the judge of the main
results, agrees on 99.0% of the responses ( κ= 0.979 , 95% CI [0.956,0.995] ), and its accuracy on
the sample equals that of the human labels (0.375), indicating that the accuracies in Tab. 1 reflect
human judgment.
B.2 Details of the Grounding Analysis
Attention ratio.The attention ratio in Fig. 3 compares the attention that an evidence chunk receives
with that of a non-evidence chunk,
R=e/m
(1−e)/(k−m),(7)
where mis the number of evidence chunks among the kinput chunks and eis the share of visual
attention that falls on them, so that R= 1 means that an evidence chunk is attended to as much as
any other chunk. For each test input, we sample eight responses from Qwen3-VL-4B-Instruct at
temperature 1.0. For each input with both correct and incorrect responses among them, we compare
the mean log-ratios of the two groups with a Wilcoxon signed-rank test over inputs. The difference is
significant at everyk(p= 6.5×10−3,2.1×10−4, and6.9×10−5fork= 3,5,10).
Table 8: Grounding analysis underIdeal,
in %.Hit: the attention peak falls
within 10 seconds of the evidence inter-
val (33.0% by chance).
Backbone Method Hit P(Cor.|Hit)
Qwen3-VL-4BBase 26.7 56.3
SFT 40.7 58.2
RAFT 36.7 57.3
ANCHOR49.7 63.1
Gemma-4-E4BBase 46.0 40.6
SFT 47.3 43.7
RAFT 45.0 43.0
ANCHOR57.3 51.7Hit and chance level.For each response, we aggregate
the attention from the response tokens to the video to-
kens into a distribution over the input timeline, using
the grounding heads of the model that generated it. A
response is a hit when the peak of this distribution lies
within 30 seconds of the ground-truth evidence. The
chance level is the average fraction of the input timeline
covered by the evidence extended by 30 seconds on each
side, which is 17.5% over the 875 distractor evaluations.
Evidence localization underIdeal.UnderIdeal, the
input contains only the evidence chunks, and a 30-second
tolerance would cover a large part of it. Tab. 8 therefore
uses a 10-second tolerance, for which the chance level is
33.0%. On Qwen3-VL-4B, ANCHOR raises the hit rate
from 26.7% to 49.7% and the accuracy among the hits from 56.3% to 63.1%. On Gemma-4-E4B, it
raises them from 46.0% to 57.3% and from 40.6% to 51.7%. Even without distractors, the evidence
still has to be found within its chunk, and ANCHOR attends to it more often.
B.3 Details of the Robustness Analysis
Table 9: Accuracy under distractors on the queries
answered correctly inIdealby Base, SFT, and
ANCHOR.
Backbone Methodk=3k=5k=10Avg.
Qwen3-VL-4BBase 0.673 0.606 0.547 0.607
SFT 0.745 0.682 0.627 0.682
ANCHOR 0.782 0.768 0.703 0.750
Gemma-4-E4BBase 0.763 0.732 0.596 0.696
SFT 0.799 0.737 0.636 0.723
ANCHOR 0.877 0.768 0.728 0.790Query sets.Tab. 2 evaluates the three meth-
ods on the same queries, those that the base
model answers correctly inIdealin at least
two of three runs. Tab. 9 reports a second
set, the queries answered correctly inIdealin
at least two of three runs by Base, SFT, and
ANCHOR. As every compared model answers
these queries correctly without distractors, the
differences under distractors reflect how well
each model retains its answers rather than how
many queries it can solve.
16

Table 10: Significance of the gains on the full
V-RAGBench query set. Each entry is the gain of
ANCHOR over the method in the row, in points,
with its 95% confidence interval.
Backbone MethodNoisy Avg. All Avg.
Qwen3-VL-4BBase Model 12.6[8.3,16.9]12.2[8.3,16.1]
SFT 9.0[4.7,13.3]9.4[5.4,13.5]
RAFT 10.4[6.4,14.6]11.5[7.7,15.3]
ReOrdering 12.0[7.6,16.5]11.8[7.8,15.7]
RetROBUST 9.4[5.3,13.6]10.5[6.6,14.4]
Implicit SFT 9.9[5.9,14.0]10.9[7.2,14.8]
Gemma-4-E4BBase Model 10.1[6.1,14.0]10.2[6.6,13.7]
SFT 7.6[3.6,11.3]7.4[3.6,10.9]
RAFT 9.8[5.8,13.7]9.5[5.7,13.2]
ReOrdering 11.6[7.5,15.7]11.3[7.7,15.0]
RetROBUST 12.5[8.2,16.9]12.7[8.6,16.8]
Implicit SFT 10.6[6.6,14.4]10.1[6.3,13.8]Significance test.All confidence intervals are ob-
tained with a paired bootstrap over queries with
5,000 resamples. The same queries appear in
every ksetting, so each resample draws queries
rather than individual evaluations. For each re-
sample, the accuracies of the two compared meth-
ods are recomputed over all evaluations of the
drawn queries, in the same way asNoisy Avg.
We report the 95% interval of their difference,
with the intervals on the full query set given in
Tab. 10. The gain of ANCHOR is significant over
the base model and over all five baselines on both
backbones, as every interval excludes zero.
Results.On the queries that the base model
answers correctly, ANCHOR exceeds SFT by
11.3 points on both backbones, with 95% confi-
dence intervals of [4.8,17.5] on Qwen3-VL-4B
and[4.5,18.2]on Gemma-4-E4B (p= 0.0008for both). On the second set, the gap is 6.8 points on
Qwen3-VL-4B ( [1.4,12.2] ,p= 0.016 ) and 6.7 points on Gemma-4-E4B ( [1.6,12.0] ,p= 0.008 ).
The conclusion of Tab. 2 does not depend on how the queries are chosen.
B.4 Details of the Reward Components
Settings.For the judge-based signals, the judge is given the answer candidate together with frames
sampled from the evidence intervals and returns a support score, using Qwen3.6-35B-A3B as the
external judge and the frozen Qwen3-VL-4B-Instruct as the self-judge. For Ext. LLM Score Only,
the external judge is given the same frames together with the candidate and returns a single overall
score, which is used alone as the reward. The grounding-only run tests whether Sicarries a learning
signal on its own. As Siis then the only term, λno longer balances two terms and only sets the scale
of the advantage, so we useλ= 8to bring it to the scale of ANCHOR.
Significance.Under the query-level paired bootstrap of Sec. B.3, the gain of ANCHOR over
correctness alone is 4.6 points inAll(95% CI [1.3,8.0] ,p= 0.004 ) and 5.0 points inNoisy( [1.4,8.7] ,
p= 0.006 ). By comparison, the judge-based signals of Tab. 4 add less than 0.5points over correctness
alone inNoisy.
Grounding analysis.We apply the grounding analysis of Fig. 5 to the model trained with correctness
alone, on Qwen3-VL-4B. Correctness alone raises the hit rate of the base model from 12.9% to 23.9%
and the accuracy among the hits from 46.0% to 50.2%. Adding Siraises them further, to 33.3% and
54.3%. The grounding term thus leads the generator to attend to the evidence more often and to
answer more accurately when it attends to the evidence.
17

B.5 Effect ofλ
0.400.440.480.520.56
0 1.0 2.0 3.5 5.0Accuracy.4755.5387 .5342.5217
.4990
.4350.5044 .5055
.4853.4743
λNoisy All
Figure 9: Effect ofλon V-RAGBench.Fig. 9 varies the weight λof the grounding score
with all other settings fixed. For every λthat we test,
ANCHOR improves over correctness alone ( λ= 0 )
in bothNoisyandAll, so the gain from the grounding
score does not depend on a particular weight. Ac-
curacy peaks at a moderate weight and declines as
λgrows, since the grounding score carries no direct
signal for answer correctness and a large weight lets
it dominate the correctness score. This is consistent
with the lower accuracy of the grounding score alone
in Tab. 3. We fixed λ= 3.5 before this analysis and
used it in all experiments without tuning it on the test queries. Across all tested weights, ANCHOR
outperforms every baseline in Tab. 1.
B.6 Token Compression
Tab. 11 shows the results of the Qwen3-VL-4B base model and ANCHOR with two token compression
methods, in addition to the frame selection results in Tab. 5.
Methods.FastV [ 5] drops the visual tokens that receive the least attention from the other tokens at
an early layer of the language model. HiPrune [ 17] keeps the tokens with the highest attention in a
middle layer of the vision encoder, which cover object regions, and in its output layer, which carry
the global context.
Table 11: Token compression on Qwen3-VL-4B.
Token counts are the input length atk=10.
MethodIdealk=3k=5k=10Noisy All
No compression (90.3K tokens)
Base Model 0.5178 0.4145 0.3500 0.3178 0.3592 0.3997
+ ANCHOR0.6278 0.5115 0.4900 0.4567 0.4853 0.5217
FastV (47.9K tokens, 53%)
Base Model 0.4778 0.3867 0.3600 0.3033 0.3490 0.3818
+ ANCHOR0.5978 0.4885 0.4889 0.4244 0.4667 0.5001
HiPrune (33.8K tokens, 37%)
Base Model 0.4578 0.4012 0.3356 0.3178 0.3501 0.3776
+ ANCHOR0.5978 0.5115 0.4789 0.4533 0.4804 0.5104Results.ANCHOR keeps its advantage over
the base model when the visual tokens are com-
pressed. With FastV , which keeps 53% of the
tokens, ANCHOR is 11.8 points above the base
model inNoisy Avg., and with HiPrune, which
keeps 37%, it is 13.0 points above. These
gains are close to the 12.6 points obtained with-
out compression. Compression also costs AN-
CHOR little accuracy. With HiPrune, itsNoisy
Avg.drops by only 0.5 points, from 0.4853 to
0.4804, while the input shrinks to about a third.
Compression alone, however, does not address
the difficulty of the Video-RAG setup. Both
methods are designed to remove redundant to-
kens rather than to tell the evidence apart from distractors, and theNoisy Avg.of the base model stays
at 0.3490 with FastV and 0.3501 with HiPrune, slightly below the 0.3592 without compression.
B.7 Longer Supervised Training
To compare under a setting that favors the supervised baselines, Tab. 12 extends the baselines’ training
from 112 to 224 optimizer steps. Even so, ANCHOR remains the best method in every setting on both
backbones. The additional training helps the baselines mainly on V-RAGBench, where the best one,
SFT, reaches 0.4286 inNoisyon Qwen3-VL-4B, still 5.7 points below ANCHOR. On CG-Bench, it
changes theirAllaccuracy by at most 1.1 points. Longer supervised training therefore does not carry
over to the out-of-distribution benchmark.
18

Table 12: Supervised baselines trained for twice as many steps.
MethodV-RAGBench CG-Bench
Idealk=3k=5k=10Noisy AllIdealk=3k=5k=10Noisy All
Qwen3-VL-4B-Instruct
+ SFT 0.5444 0.4485 0.4278 0.4111 0.4286 0.4582 0.4593 0.3220 0.3397 0.3280 0.3299 0.3623
+ RAFT 0.4956 0.4339 0.3944 0.3756 0.4004 0.4247 0.4487 0.3228 0.3323 0.3302 0.3284 0.3585
+ RetROBUST 0.4944 0.4448 0.4178 0.3811 0.4137 0.4343 0.4339 0.3164 0.3228 0.3312 0.3235 0.3511
+ Implicit SFT 0.5011 0.4448 0.4100 0.3900 0.4141 0.4363 0.4413 0.3259 0.3323 0.3407 0.3330 0.3601
+ ANCHOR (Ours) 0.6278 0.5115 0.4900 0.4567 0.4853 0.5217 0.5397 0.3725 0.3704 0.3725 0.3718 0.4138
Gemma-4-E4B-it
+ SFT 0.4667 0.4145 0.3833 0.3367 0.3771 0.4000 0.3831 0.2720 0.2857 0.2921 0.2832 0.3082
+ RAFT 0.4222 0.3782 0.3433 0.3256 0.3482 0.3671 0.3619 0.2783 0.2772 0.2603 0.2720 0.2944
+ RetROBUST 0.4211 0.3782 0.3322 0.3189 0.3421 0.3623 0.3460 0.2656 0.2688 0.2688 0.2677 0.2873
+ Implicit SFT 0.4256 0.3976 0.3533 0.3456 0.3646 0.3801 0.3704 0.2688 0.2910 0.2624 0.2741 0.2981
+ ANCHOR (Ours) 0.5067 0.4812 0.4344 0.4256 0.4461 0.4616 0.4254 0.3577 0.3365 0.3577 0.3506 0.3693
B.8 V-RAGBench with End-to-End Retrieval
Table 13: V-RAGBench with end-to-end re-
trieval. The input is the top- kchunks of Qwen3-
VL-Embedding-8B, without guaranteed evi-
dence.
MethodQwen3-VL-4B Gemma-4-E4B
Base Model 0.307 0.301
+ SFT 0.317 0.311
+ RAFT 0.310 0.306
+ ReOrdering 0.313 0.301
+ RetROBUST 0.339 0.291
+ Implicit SFT 0.335 0.311
+ ANCHOR (Ours) 0.412 0.404End-to-end retrieval.The main experiments on
V-RAGBench always include the evidence in the
input. Tab. 13 repeats them with end-to-end re-
trieval, where the input is the top- kchunks re-
turned by Qwen3-VL-Embedding-8B. We report
the accuracy averaged over k∈ {3,5,10} and
three runs. Although the evidence is not guaran-
teed to be present, ANCHOR raises the accuracy
of Qwen3-VL-4B from 0.307 to 0.412 and that of
Gemma-4-E4B from 0.301 to 0.404, whereas no
baseline improves either backbone by more than
3.2 points. On Qwen3-VL-4B, the gain over the
best baseline, RetROBUST, is 7.3 points (95% CI
[3.0,11.6]).
Table 14: Effect of the retriever on V-
RAGBench with end-to-end retrieval.
Method8B retriever 2B retriever
Base Model 0.307 0.299
+ SFT 0.317 0.307
+ RAFT 0.310 0.297
+ ReOrdering 0.313 0.295
+ RetROBUST 0.339 0.321
+ Implicit SFT 0.335 0.305
+ ANCHOR (Ours) 0.412 0.386Dependence on the retriever.To analyze whether
the gain is tied to the retriever used to build the
training inputs, Tab. 14 replaces the 8B retriever
with Qwen3-VL-Embedding-2B at inference, us-
ing Qwen3-VL-4B as the generator and the same
averaging. The gain of ANCHOR over the base
model is still 8.7 points (95% CI [4.6,12.9] ), and
its gain over the best baseline is 6.5 points. The
benefit of calibrating the generator is therefore not
specific to the retriever seen during training.
B.9 Smaller Backbone
Table 15: ANCHOR with Gemma-4-E2B on V-RAGBench.
MethodIdealNoisy All
Base Model 0.2433 0.2255 0.2301
+ SFT 0.3589 0.2922 0.3092
+ ANCHOR (Ours)0.4322 0.3406 0.3640
Tab. 15 also evaluates ANCHOR on a smaller backbone, Gemma-4-E2B. ANCHOR improves the
Noisyaccuracy of the base model by 11.5 points and remains 4.8 points above SFT. This shows that
ANCHOR is not limited to 4B-scale models and also applies to a backbone of a different scale.
19

Q. After I push open the wooden gate with the red diamond -shaped sign , what area do I walk into next?
A.An outdoor courtyard
Noise Chunk Noise Chunk GT Chunk Noise Chunk Noise ChunkBase
ANCHOR
(Ours)
High
Low
SFT
 RAFT
 RetRo.
 Impl.
 ReOrd.
Figure 10: Qualitative example of the visual attention of all methods.
B.10 Additional Qualitative Example
Fig. 10 shows the visual attention of all methods for the example in Fig. 1(b). ANCHOR places its
strongest attention on the ground-truth chunk, whereas most baselines focus on a distractor chunk.
20