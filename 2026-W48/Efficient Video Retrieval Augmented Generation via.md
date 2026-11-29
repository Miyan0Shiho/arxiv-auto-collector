# Efficient Video Retrieval Augmented Generation via Token Allocation

**Authors**: Ayush Barik, Fan Lai, Francis Y. Yan

**Published**: 2026-11-24 16:43:31

**PDF URL**: [https://arxiv.org/pdf/2611.32938v1](https://arxiv.org/pdf/2611.32938v1)

## Abstract
Efficient long-video understanding requires identifying relevant evidence while minimizing the tokens processed by vision-language models (VLMs). Existing video retrieval-augmented generation (RAG) methods rely on frame selection and token compression, but overlook how much each additional token is worth. We introduce Lembas, a plug-and-play framework that formulates video RAG as a token allocation problem over frames and subtitles under a shared budget. Our key insight is that the value of a token diminishes within each item and decreases further as similar evidence receives more tokens. Lembas captures both effects in a single objective and solves it with an efficient iterative water-filling algorithm that has a provable convergence guarantee. For multi-turn conversations, Lembas reuses the tokens processed in earlier turns and refines relevance with the VLM's attention at no extra cost. Our evaluations show that Lembas improves accuracy by up to 7.2 percentage points over state-of-the-art baselines at comparable compute. On multi-turn video understanding, Lembas achieves up to 1.5 percentage points higher accuracy with 1.7-17.3x fewer TFLOPs.

## Full Text


<!-- PDF content starts -->

Efficient Video Retrieval Augmented Generation via Token Allocation
Ayush Barik1Fan Lai1†Francis Y . Yan1†
1University of Illinois Urbana-Champaign
{barik2, fanlai, fyy}@illinois.edu
Abstract
Efficient long-video understanding requires identifying rel-
evant evidence while minimizing the tokens processed by
vision-language models (VLMs). Existing video retrieval-
augmented generation (RAG) methods rely on frame selec-
tion and token compression, but overlook how much each
additional token is worth. We introduceLembas, a plug-
and-play framework that formulates video RAG as a to-
ken allocation problem over frames and subtitles under a
shared budget. Our key insight is that the value of a token
diminishes within each item and decreases further as sim-
ilar evidence receives more tokens. Lembas captures both
effects in a single objective and solves it with an efficient
iterative water-filling algorithm that has a provable con-
vergence guarantee. For multi-turn conversations, Lembas
reuses the tokens processed in earlier turns and refines rel-
evance with the VLM’s attention at no extra cost. Our eval-
uations show that Lembas improves accuracy by up to 7.2
percentage points over state-of-the-art baselines at compa-
rable compute. On multi-turn video understanding, Lembas
achieves up to 1.5 percentage points higher accuracy with
1.7–17.3×fewer TFLOPs.
1. Introduction
Vision-language models (VLMs) have achieved remarkable
progress in video understanding, enabling tasks ranging
from action recognition to complex visual question answer-
ing [2, 47]. However, extending these capabilities to long
videos, such as sports broadcasts, personal recordings, and
surveillance footage, remains challenging. Processing ev-
ery frame can easily exceed the VLM’s context window
and incur prohibitive inference costs [6, 56]. Efficient long-
video understanding requires identifying and processing the
evidence most useful for answering each query.
Retrieval-augmented generation (RAG) addresses this
challenge by retrieving relevant frames rather than pro-
cessing the entire video. Embedding-based RAG retrieves
†Equal advising contribution.
0.4 1 2 5
Cost per 1k queries ($)606468727680MLVU accuracy (%)
Better
22 25
Top-K
Q-Frame
QuoTAFOCUS
AdaAlloc
LembasFigure 1. Lembas achieves the best accuracy-cost trade-off. Dollar
cost is derived from OpenRouter API prices for Qwen3-VL-8B.
frames based on semantic similarity to the query, while
graph-based RAG connects entities and events to retrieve
related evidence [32, 38, 41, 55]. However, these opti-
mizations select relevant evidence items yet often overlook
an inherent distinction: different queries require different
amounts of evidence and visual detail. For example, iden-
tifying a small object may require fine-grained information
from a particular frame, whereas reconstructing an event se-
quence may benefit from broader temporal coverage.
Recent approaches improve this trade-off through adap-
tive frame selection and token compression. Frame se-
lection methods identify relevant or diverse frames using
retrieval heuristics [37, 42, 44, 49, 57, 65], learned poli-
cies [5, 27, 58, 59], or agentic search [48, 66]. Token com-
pression methods reduce visual redundancy through token
merging or pruning [11, 40, 45]. More recent methods adapt
token counts using relevance-proportional allocation [33],
discrete resolution tiers [62], or agentic budget planning [1].
Despite these advances, allocation is largely guided by in-
dependent relevance scores or predefined rules.
Our key insight is thattoken efficiency requires globally
allocating tokens according to their marginal value. We
make two observations. First, additional tokens exhibit di-
minishing returns: once a frame preserves sufficient detail,
allocating more tokens yields progressively smaller accu-
1
arXiv:2611.32938v1  [cs.CV]  24 Nov 2026

Question: What is the color of the pneumatic air gun?
A. Green B. Red C. Blue D. Orange
RAG
Answer: D. Orange ✘
Lembas
Answer: C. Blue ✔Figure 2. Varying the tokens per frame allows Lembas to retain
evidence from more frames within a shared budget.
racy gains. Second, token value depends on other allocated
evidence: a frame contributes less new information when
similar frames already receive tokens. Naturally, one funda-
mental problem is to distribute a shared token budget across
frames and subtitles to maximize their aggregate utility.
Building on these observations, we introduce Lembas,
a plug-and-play framework for token-efficient video RAG
(Fig. 3). Given frames and subtitles retrieved by an exist-
ing RAG system, Lembas captures their utility, allocates a
shared token budget, and prunes each item accordingly be-
fore VLM inference. Realizing this design faces two chal-
lenges: modeling token value and optimizing allocations ef-
ficiently. Moreover, users rarely ask a single question about
a video, and a conversation that spans multiple turns raises
a third challenge: reusing evidence as allocations change
across turns.
Modeling token value.An item’s contribution depends
not only on its relevance to the query, but also on how many
tokens it receives and how much of its content is already
covered by other items. We characterize downstream accu-
racy across token counts and find that a concave, saturating
rational function well captures diminishing returns (Fig. 4).
We combine this modeling with query relevance and redun-
dancy awareness, and use attention-based pruning to realize
the resulting token counts (§3.2).
Solving token allocation.Accounting for redundancy
makes token allocations interdependent, exploding the com-
bination space. We develop iterative water-filling, which
repeatedly updates diversity-aware relevance and solves a
closed-form water-filling subproblem. Our solver con-
verges to the global optimum of the continuous relaxation
with anO(1/ℓ)objective gap afterℓiterations (§3.3).Reusing evidence across turns.Multi-turn conversations
often revisit the same evidence, but different queries may re-
quire different token counts, complicating KV-cache reuse.
Lembas addresses this through query-independent token
ranking, allowing subsequent turns to prefill only tokens
missing from the cache. Moreover, we leverage the VLM’s
attention to cached evidence to refine its relevance for sub-
sequent allocations without additional VLM calls (§3.4).
We evaluate Lembas on MLVU, LongVideoBench,
and Video-MME with Qwen3-VL-8B and InternVL3.5-4B
(§4). With comparable compute budgets (Fig. 1 and Tab. 1),
Lembas improves accuracy by 0.1–7.2 percentage points
over state-of-the-art baselines. On the multi-turn bench-
mark MT-Video-Bench, Lembas achieves 0.3–1.5 percent-
age points higher accuracy than baselines with 1.7–17.3×
fewer TFLOPs.
Overall, this paper makes the following contributions:
• We introduce Lembas, a token-efficient video RAG
framework that formulates video understanding as a to-
ken allocation problem under a limited budget.
• We develop a Token Allocator that uses iterative water-
filling to efficiently solve the token optimization problem.
• We extend Lembas to multi-turn conversations through
incremental allocation and attention refinement, enabling
evidence reuse as allocations change.
2. Related Work
Retrieval-augmented generation for video understand-
ing.Video RAG [28] extends retrieval-augmented gener-
ation to long videos, whose frames far exceed the context
window of a VLM. Existing systems differ mainly in how
they index a video and how they retrieve evidence from this
index. For indexing, one line of work converts the video
into textual surrogates, such as captions, speech transcripts,
and on-screen text, and retrieves over them [32, 34], while
another embeds frames or clips directly and retrieves by
query–visual similarity, including across video corpora [23]
and live streams [54]. To capture relations that such flat in-
dices miss, structured indices further organize the video into
trees [50] or entity- and event-centric graphs [38, 41, 55].
For retrieval, single-step similarity search has been ex-
tended to multi-step and agentic retrieval, which refines the
retrieved evidence over several rounds [41, 55]. However,
these systems improvewhatto index and retrieve, and pass
every retrieved item to the VLM at its full, uniform token
cost. Lembas instead addresseshow manytokens each re-
trieved item should receive, operating as a plug-and-play
module downstream of these retrievers.
Keyframe or token selection.Rather than fully process-
ing long videos to answer user questions, various methods
intelligently decidewhichframes to process [29, 30, 37, 42–
2

44, 49, 59, 65], either due to practical constraints (e.g.,
the context window [61]) or to improve efficiency via re-
duced token prefill costs [6, 56]. Token pruning has been
widely studied in long-context LLM serving. H2O [63]
prunes tokens with smaller accumulated attention, while
StreamingLLM [52] retains the initial and recent tokens.
Beyondwhichframes or tokens to keep, recent and con-
current works decidehow muchto spend on each frame,
typically by routing frames to a few fixed resolution tiers
through agentic search [1] or hand-crafted rules [33, 62].
Lembas instead treats this question as a resource allocation
problem, formulating an objective, solving it with a conver-
gence guarantee, and extending it to multi-turn conversa-
tions.
Conventional resource allocation.Resource allocation
has been widely studied in networked and computing sys-
tems to distribute limited resources among competing de-
mands [13, 26, 31]. Classical approaches include utility
maximization and pricing mechanisms [7, 35], water-filling
and power control [14, 39, 60], and fairness-aware schedul-
ing [16, 18, 21]. Lembas brings this resource allocation per-
spective to video understanding, allocating a finite token re-
source across retrieved items via iterative water-filling.
3. Method
Lembas is a plug-and-play framework that makes video
RAG token-efficient. As shown in Fig. 3, given a query,
Lembas scores the relevance of each frame and subtitle, op-
timizes their allocation under a token budget, and retains
the highest-ranked tokens from each selected item. Its To-
ken Allocator exploits diminishing returns in token value
and discounts redundant evidence. For multi-turn conversa-
tions, Lembas further reuses tokens already in the KV cache
and refines their relevance using the VLM’s attention.
3.1. Problem Formulation
Consider a videoVand queryq. Conventional Top-Kvideo
RAG retrievesKframes with the highest relevance toq. Let
f1, . . . , f Nbe candidate frames and letr i(q)≥0denote the
retrieval relevance of framei. Viewing it from an optimiza-
tion lens, this is an integer linear program:
max
x∈{0,1}NNX
i=1ri(q)x is.t.NX
i=1xi≤K,(1)
wherex iindicates whether frameiis selected. The op-
timum simply selects theKhighest-scoring frames. How-
ever, each selected frame is processed at a fixed token count.
As a result, Top-Kcannot trade unnecessary detail in one
frame for useful evidence from another.
Lembas aims to break this rigidity and achieve better ef-
ficiency by lifting the problem from frame selection to mul-timodal token allocation. LetFandSdenote the candidate
frames and subtitle segments, and letb i∈[0, bmax
i]be the
tokens allocated to itemi∈ F ∪ S, wherebmax
iis its full
token count. The functionv i(bi)∈[0,1], which isv frame
for a frame andv textfor a subtitle, models the value retained
when itemiis represented byb itokens, andr i(q,b)mea-
sures its relevance given both the query and the evidence al-
located elsewhere. Frames and subtitles share a total budget
B, withβ >0balancing their contributions. Then Lembas
aims to optimize:
max
bX
i∈Fri(q,b)v frame(bi) +βX
i∈Sri(q,b)v text(bi)
s.t.X
i∈F∪Sbi≤B
(2)
However, this formulation faces three challenges in prac-
tice: 1how do we model the token value functionsv frame
andv textand the relevancer iof each item? (§3.2) 2how
do we optimize the stated objective efficiently? (§3.3) and
3how do we refine and reuse allocated tokens across multi-
turn conversations? (§3.4).
3.2. Constructing the Allocation Objective
Token Value Function.Retrieval relevance estimates an
item’s relevance when it is fully represented, but not how
much of that usefulness survives token pruning. In Eq. (2),
we model this using the token value functionsv frame(bi)and
vtext(bi), which weigh an item’s relevance by the fraction
of its value preserved at token countb i. To realize an ar-
bitrary token countb i, Lembas ranks the visual tokens of
each frame once, offline and independently of the query, by
the attention they receive in the last layer of the VLM’s vi-
sion encoder, summed over all heads, and keeps the topb i
tokens at their original positions, following the attention-
based ranking of popular token pruners [6, 56].
To define the token value functions, we measure how
Q&A accuracy changes with the token count. On held-
out validation sets of multiple video QA benchmarks [10,
51, 64], we prune every frame of a short to medium-length
video tob itokens, feed the frames and the query to a VLM,
and record the mean accuracy at eachb i. We then normalize
the accuracies and fit several candidate functions (Fig. 4). A
simple rational function fits the measurements best, for both
visual and textual evidence:
vframe(bi) =bi
bi+τ frame, v text(bi) =bi
bi+τ text,(3)
whereτ frame >0andτ text>0are modality-specific pa-
rameters estimated offline by least squares. The fits achieve
R2>0.85, which shows that a simple function suffices
for this task over more complex methods (e.g., neural net-
works). Because a static function may not be robust to shift-
ing query distributions, the parameters can be refitted during
3

1Scoring 2Allocation
3Inferencebi
Q:Color of
the first car?Frame
database
relevance
timeframe textmax
bP
i∈Fri(q,b)v frame(bi) +βP
i∈Sri(q,b)v text(bi)
s.t.P
i∈F∪Sbi≤Baccuracy
tokensvi(bi)
tokens
timeframe text
frames
 attention map
biattention
token rankkept
dropped
topbitokens
VLM A:White
Figure 3. An illustration of Lembas’s workflow.
off-peak serving periods when query feedback (e.g., accu-
racy) is available.
Diversity-aware Relevance.The retrieval relevance
ri(q)captures relevance but assumes that items are inde-
pendent. However, in videos, nearby frames may depict
nearly identical content; therefore, frames similar to al-
ready selected frames should be discounted. To capture this
dependency, we discount each item’s retrieval relevance
ri(q)according to the token value already allocated to
similar items. Lets ijdenote the cosine similarity between
item embeddings within the same modality. We define the
complete allocation-dependent relevance as follows:
ri(q,b) =r i(q)−ηX
j∈Fsijvframe(bj), i∈ F,
ri(q,b) =r i(q)−ηX
j∈Ssijvtext(bj), i∈ S,(4)
whereη≥0controls the redundancy penalty.
Substituting Eqs. (3) and (4) into Eq. (2) finally yields the
full allocation objective which rewards query-relevant evi-
dence, accounts for diminishing token value, and discour-
ages redundant allocations.
3.3. Efficient Token Allocation
Allocating discrete token counts directly involves many
integer decisions that are coupled through the diversity
term. Off-the-shelf integer solvers (e.g., Gurobi [17],
CPLEX [20]) take exponential time in the worst case: on
a sample hour-long video at 1 FPS, they run for more than
a dozen seconds, exceeding the VLM’s own inference time.
Hence, we optimize a continuous relaxation instead and
round its solution to whole tokens afterward. The key
2 10 100 1k
Tokens per frame00.250.50.751Normalized accuracy
Rational
SigmoidExponential
LogFigure 4. Candidate token-value
functions fitted to the measured
accuracy of frames (black dots).
020406080
Transcript tokens
0 3 6 9
Video time (min)0200400600800Frame tokensFrames
TranscriptFigure 5. Example of Lem-
bas’s token allocation for a nine-
minute video.
is to change variables from token counts totoken values
zi=vi(bi). Because our rational token value functions
are concave and the similarity matrix is positive semidefi-
nite, this relaxation turns Eq. (2) into a continuous convex
program in the token values. To start, we solve a simpler
subproblem in which the relevance is fixed, which naturally
suggests awater-fillingalgorithm, and then remove this re-
striction and extend it toiterative water-fillingfor the full
objective.
Water-Filling.Consider first the subproblem in which the
relevance of each item is fixed to¯r i, its retrieval relevance
ri(q)(scaled byβfor subtitles), so that it no longer depends
on the allocation. The objective then reduces to a sum of
concave terms¯r ivi(bi)under a single budget, where each
additional token of an item yields a smaller gain than the
previous one. Hence, at the optimum, all partially allocated
4

items must share the same marginal gain per token, which
we denote byλ; otherwise, moving a token from an item
with a lower marginal gain to one with a higher marginal
gain would improve the objective. For our token value func-
tions, the marginal gain of itemiis¯r iτi/(bi+τi)2, where
τiis the token value parameter of its modality. Setting it to
λand solving forb iyields
bi=hp
¯riτi/λ−τ iibmax
i
0,(5)
where[·]bmax
i
0 clips the token count to[0, bmax
i]. Intuitively,
an item receives tokens only if its relevance exceedsλτ i,
and its token count then grows with the square root of its
relevance rather than in proportion to it. A single scalarλ
thus decides both which items are selected and how many
tokens each receives. Since the total allocation decreases
monotonically withλ, a bisection finds theλthat meets the
budgetB. This procedure is known as water-filling [4, 60].
Iterative Water-Filling.The full objective, however, dis-
counts the relevance of each item by the token values of
its similar items, so the relevance that water-filling requires
depends on the very allocation it produces. We resolve this
circular dependence using the Frank–Wolfe method [9, 22],
which iteratively optimizes linear approximations of the ob-
jective. In terms of the token values, Eq. (2) readsJ(z) =
¯r⊤z−ηz⊤Sz, whereSis the block-diagonal matrix of
within-modality similaritiess ij(scaled byβfor subtitles).
At iterationℓ, given the current token values ¯z(initialized
to zero), we compute the diversity-discounted relevance as
er=∇J( ¯z) = ¯r−2ηS ¯z.(6)
Maximizing the linearized objective er⊤zunder the token
budget is exactly the fixed-relevance subproblem above. A
single water-filling pass wither iin place of¯r itherefore
yields its optimal allocationb⋆, in which items wither i≤0
receive no tokens. However, directly adopting this alloca-
tion may overcorrect for redundancy, since it optimizes only
the linearized objective. This motivates us to update the to-
ken values towardz⋆=v(b⋆)using a diminishing step
size:
¯z←(1−γ ℓ)¯z+γ ℓz⋆, γ ℓ=2
ℓ+ 1.(7)
The first iteration recovers standard water-filling, while sub-
sequent iterations refine the allocation to account for redun-
dant evidence. AfterLiterations, we recover token counts
asbi=v−1
i(¯zi). The complete procedure is summarized
in Algorithm 1. We next show that our solution achieves
global convergence at a sublinear rate:Proposition 1.LetJ⋆be the global maximum of Eq.(2)
over continuous token allocations, and letJ(ℓ)be the
objective value afterℓiterations of Algorithm 1. Then
J⋆−J(ℓ)≤4η σ maxD2
ℓ+ 2=O1
ℓ
,(8)
whereσ maxis the largest eigenvalue of the frame andβ-
scaled subtitle similarity matrices andDis the diameter
of the feasible token-value set under budgetB.
This bound follows from the standard Frank–Wolfe guaran-
tee [22]. The VLM consumes whole tokens, so we round
the continuous allocation down, ˆbi=⌊b i⌋. Rounding keeps
the allocation within the budget and removes less than one
token from each item. Finally, Lembas retains the top ˆbi
pre-ranked tokens for each item and presents the selected
evidence in chronological order.
Optimality over Prior Allocation Rules.Prior methods
allocate tokens by fixed rules rather than by optimizing an
objective. QuoTA [33] assigns each frame a token count
proportional to its relevance, while Q-Frame [62] assigns
the same token count to all frames within a relevance tier.
Neither rule is optimal, even when diversity is ignored. Be-
cause the token value functions are strictly concave, the
water-filling allocation of Eq. (5) is the unique maximizer of
the fixed-relevance objective, and it differs from both rules.
Specifically, its token counts grow with the square root of
the relevance rather than in proportion to it, and items with
¯ri≤λτ ireceive no tokens at all. Proportional allocation, in
contrast, keeps adding tokens to the most relevant frames af-
ter their value has saturated, while tiered allocation ignores
the differences in relevance within a tier. Moreover, both
rules score frames independently, whereas iterative water-
filling also accounts for the redundancy among items and
converges to the optimum of the full objective (Proposi-
tion 1).
3.4. Extending to Multi-Turn Conversations
In practical conversations, a user may ask several queries
q1, . . . , q Tabout the same video [19]. Later queries often
refer to evidence processed in earlier turns (Fig. 6). Top-K
can reuse a previously prefilled frame when the selection
matches exactly, but token allocation is harder: the same
item may receive different token counts at different turns.
Lembas addresses this withincremental allocation, which
prefills only the difference between the current allocation
and all previous ones, andattention refinement, which re-
fines the relevance of cached evidence with attention for
free.
5

Algorithm 1Iterative Water-Filling
Input:relevances¯r i, similaritiess ij, value parametersτ i, token
limitsbmax
i, budgetB, penaltyη, iterationsL, toleranceϵ
Output:token counts ˆbiwithP
iˆbi≤B
Lines with indexiapply to every itemi∈ F ∪ S.
1:Initialize token values¯z i←0
2:forℓ= 1, . . . , Ldo
3:er i←¯ri−2ηP
jsij¯zj▷discounted relevance, Eq. (6)
4:λ lo←0, λ hi←max ieri/τi ▷search range ofλ
5:b⋆
i←0▷best allocation within budget so far
6:whileλ hi−λlo> ϵdo▷water-filling by bisection
7:λ←(λ lo+λhi)/2
8:b i←p
max(0,er i)τi/λ−τ ibmax
i
0▷Eq. (5)
9:ifP
ibi> Bthen
10:λ lo←λ ▷over budget: raiseλ
11:else
12:λ hi←λ, b⋆
i←bi ▷within budget: lowerλ
13:γ ℓ←2/(ℓ+ 1)▷step size
14:¯z i←(1−γ ℓ) ¯zi+γℓvi(b⋆
i)▷averaging, Eq. (7)
15:b i←v−1
i(¯zi) =τ i¯zi/(1−¯z i)▷continuous token counts
16:return ˆbi← ⌊b i⌋▷round down to whole tokens
Incremental Allocation.Letb(t)
ibe the token count re-
quested for itemiat turnt, and letc(t−1)
i be the number
of its highest-ranked tokens already in the KV cache, with
c(0)
i= 0. The number of new tokens to prefill and the up-
dated cache state are
p(t)
i= max
0, b(t)
i−c(t−1)
i
,
c(t)
i= max
c(t−1)
i, b(t)
i
.(9)
As the KV cache is typically retained across turns in stan-
dard serving systems, evidence prefilled at an earlier turn
remains available for later queries to leverage, and the bud-
getBapplies to the evidence allocated at each turn. Be-
cause token rankings are fixed independently of the query,
an item allocated more tokens at turntneeds only the newly
included ranksc(t−1)
i + 1, . . . , b(t)
i. Lembas appends these
tokens to the existing context instead of inserting them into
earlier positions, which would invalidate subsequent KV-
cache entries. The model retains the applicable within-item
visual or temporal positional information. As shown in
Fig. 7, incremental allocation thereby recovers a large share
of the available reuse opportunities.
Since each token is prefilled at most once, summing
Eq. (9) over turns bounds cumulative evidence tokens:
TX
t=1X
ip(t)
i=X
ic(T)
i=X
imax
t≤Tb(t)
i≤X
ibmax
i.(10)
Attention Refinement.Multi-turn conversations offer
another unique opportunity to refine relevance using the
1 2 3 4 5
Turn0255075100Frames seen
in earlier turns (%)
Top-KFigure 6. Later turns often ref-
erence frames already prefilled
in prior turns.
1 2 3 4 5
Turn05k10k15kTokens pre filled
 Top-K
Lembas
Lembas w/o
incremental allocationFigure 7. Incremental alloca-
tion allows Lembas to recover
a large amount of the available
reuse opportunities.
VLM’s attention to previously cached evidence. Since the
query must be prefilled in any case, Lembas prefillsq tbe-
fore allocating, which gives access to the attention from its
query tokens to each cached item at no additional inference
cost. Leta(t)
idenote the attention received by itemi, nor-
malized per cached token. Since attention is unavailable for
uncached items, we refine only the relevance of previously
seen evidence:
ˆr(t)
i=(
αtri(qt)1−ω(a(t)
i)ω, i∈ C t−1,
ri(qt),otherwise,(11)
whereC t−1is the set of cached items,ω∈[0,1]controls the
contribution of attention, andα tnormalizes the fused scores
to preserve the total retrieval relevance of cached items.
Thus, attention re-ranks previously observed evidence with-
out changing the relevance scores of unseen candidates. Im-
portantly, refinement updates only item relevance, leaving
the calibrated token-value functionsv i(bi)unchanged. The
Token Allocator then usesˆr(t)
iin Eq. (2), incrementally pre-
filling only allocation differences.
4. Evaluation
We evaluate Lembas on two VLM backbones, Qwen3-VL-
8B [2] and InternVL3.5-4B [47], using Qwen3-VL-8B as
the default. As a plug-and-play token allocation framework,
Lembas complements existing video RAG systems rather
than replacing them. We evaluate its effectiveness on two
retrieval pipelines: (i)Embedding-based RAG, which in-
dexes video frames sampled at 1 FPS alongside temporally
aligned subtitles, using SigLIP 2 [46] and BGE [53] to score
their respective relevance to the query; and (ii)Graph-based
RAG, built on VideoRAG [38], which retrieves related vi-
sual and textual evidence through a graph structure.
Benchmarks.We evaluate on three widely used single-
turn, multiple-choice video understanding benchmarks and
one multi-turn, open-ended benchmark:
6

MethodMLVU (w/o subtitles) LVB (w/o subtitles) Video-MME (w/ subtitles)
TFLOPs↓Overall↑TFLOPs↓Overall↑TFLOPs↓Overall↑Short↑Medium↑Long↑
Qwen3-VL-8B [2]
Uniform sampling 215 73.4 229 65.1 224 72.983.673.0 62.0
RAG
w/ Top-K 218 75.9 232 64.0 230 73.1 82.4 73.4 63.6
w/ Q-Frame [62] ICCV’25 209 74.7 225 65.7 218 71.1 80.1 70.3 63.0
w/ QuoTA [33] AAAI’26 781 77.2 67666.6647 74.4 83.2 74.4 65.4
w/ FOCUS [65] ICLR’26 211 71.7 226 64.0 224 70.1 79.1 69.4 61.8
w/ AdaAlloc [1] NeurIPS’26 203 73.2 222 65.1 225 71.0 82.8 69.4 60.7
w/Lembas (Ours) 230 78.1 234 66.6 232 77.3 83.6 76.8 71.7
VideoRAG [38] KDD’26 211 73.8 20761.9220 72.381.074.0 61.8
w/Lembas (Ours) 208 74.2 200 61.2 217 74.5 80.5 74.9 68.0
InternVL3.5-4B [47]
Uniform sampling 143 69.9 143 62.0 141 65.679.863.8 53.2
RAG
w/ Top-K 145 72.5 146 60.4 145 68.6 78.0 69.1 58.7
w/ Q-Frame [62] ICCV’25 146 71.1 146 63.1 142 66.0 76.7 64.6 56.9
w/ QuoTA [33] AAAI’26 708 71.3 583 62.5 551 64.9 74.7 64.6 55.4
w/ FOCUS [65] ICLR’26 142 69.5 143 58.8 140 66.4 75.9 65.9 57.4
w/ AdaAlloc [1] NeurIPS’26 140 69.6 143 61.3 139 65.7 76.3 66.4 54.2
w/Lembas (Ours) 152 73.0 152 63.2 150 72.1 79.0 70.8 66.4
Table 1. Accuracy at matched compute on three video understanding benchmarks, for all baselines and both backbones.
•MLVU[64]: 2,174 multiple-choice questions across
1,242 videos from 3 minutes to 2 hours, spanning seven
tasks from topic reasoning to action counting.
•LongVideoBench (LVB)[51]: 1,337 multiple-choice
questions across 752 videos from 8 seconds to 1 hour,
covering 17 perception and relation tasks.
•Video-MME[10]: 2,700 multiple-choice questions
across 900 videos, divided into short (<2 min), medium
(4–15 min), and long (30–60 min) subsets.
•MT-Video-Bench (MTVB)[36]: 1,000 open-ended dia-
logues (5–8 turns) across 135 videos from 20 seconds to
41 minutes. Open-ended responses are scored using an
LLM judge (Gemini 3.8 Flash) against a provided answer
checklist.
Baselines.We compare Lembas against uniform sam-
pling and five recent frame selection and token allocation
methods, all operating under the same token budget.
•Top-K: Retrieves theKframes with the highest query–
frame semantic similarity scores.
•FOCUS[65]: SelectsKframes through multi-armed
bandit exploration over temporal clips.
•Q-Frame[62]: Samples frames according to query rel-
evance and allocates tokens across high-, medium-, and
low-resolution tiers with a 2:1:1 budget ratio.
•QuoTA[33]: Rewrites queries into relevant entities and
uses a VLM to score each frame by its likelihood of con-taining those entities. It then allocates tokens proportion-
ally to the scores and downsamples tokens of each frame
to a particular resolution.
•AdaAlloc[1]: Uses an agent to plan how to distribute the
budget between low- and high-resolution frame tiers.
For multi-turn evaluation, we enable KV-cache reuse when-
ever a method selects evidence that exactly matches previ-
ously prefilled content: Top-K and FOCUS reuse previously
seen frames, while Q-Frame and AdaAlloc reuse frames
only at matching resolutions. QuoTA does not support this
reuse because it downsamples tokens to variable amounts,
which makes reuse impossible.
Metrics.We report answering accuracy and inference
compute (TFLOPs), with the latter controlled through the
token budget. To ensure a fair comparison between single-
and multi-call methods, we account for prefill compute
across all model calls, including auxiliary frame scoring and
planning calls. Offline indexing, including frame encoding
and token ranking, runs once per video and is shared by all
queries, so we exclude it for all methods. Experiments are
conducted on A100 GPUs. Additional implementation de-
tails, hyperparameters, and sensitivity analyses are provided
in the appendix.
7

10 20 50 100 200 500 1k
TFLOPs per query6468727680MLVU accuracy (%)
(a)
50 100 200 500 1k 2k 5k
TFLOPs per conversation54565860MTVB accuracy (%)
(b)Top-K
Q-FrameQuoTA
FOCUSAdaAlloc
LembasFigure 8. Lembas achieves the compute-to-accuracy Pareto fron-
tier across (a) single-turn and (b) multi-turn video understanding.
4.1. Main Results
Lembas achieves the Pareto frontier across single-turn
video understanding.As shown in Tab. 1, Lembas
achieves the highest overall accuracy across all three bench-
marks and both VLM backbones. With Qwen3-VL-8B, it
improves over Top-K by 2.2, 2.6, and 4.2 percentage points
on MLVU, LVB, and Video-MME, respectively, at compa-
rable compute. The gains are particularly pronounced on
long videos: on the long subset of Video-MME, Lembas
improves accuracy from 63.6% to 71.7% with nearly identi-
cal TFLOPs. QuoTA achieves competitive accuracy but in-
curs 2.8–3.4×higher compute due to its VLM-based frame
scoring. These trends generalize to InternVL3.5-4B, where
Lembas improves over Top-K by 0.5–3.5 points. Further-
more, Lembas consistently achieves favorable accuracy–
compute trade-offs across multiple token budgets (Fig. 8a).
When integrated with VideoRAG, Lembas improves ac-
curacy by 0.4 and 2.2 percentage points on MLVU and
Video-MME, respectively, by allocating tokens across more
frames at comparable compute, while accuracy decreases
by 0.7 points on LVB. These results demonstrate that Lem-
bas complements existing RAG designs.
Lembas achieves the Pareto frontier across multi-turn
video understanding.As shown in Fig. 8b, Lembas out-
performs all baselines by 0.3–1.5 percentage points while
requiring 1.7–17.3×fewer TFLOPs. Unlike prior methods
that reuse only previously selected frames or exact resolu-
tion matches, Lembas incrementally prefills only tokens not
already present in the KV cache. This finer-grained reuse
substantially reduces redundant computation across conver-
sational turns while preserving answer accuracy.
Lembas introduces negligible compute overhead.Se-
mantic similarity search with FAISS [24], iterative water-
filling, and token pruning together run on the order of tensMethod TFLOPs↓Video-MME (w/ subtitles)↑
Overall Short Medium Long
Lembas 232 77.3 83.6 76.8 71.7
w/o text allocation 226 73.7 81.9 74.9 64.4
w/o diversity term 226 76.6 82.4 76.4 70.8
w/o water-filling 229 76.1 82.3 76.1 69.9
Table 2. Ablation studies across single-turn Q&A.
Method TFLOPs↓MTVB↑
Lembas 275 58.5
w/o attention refinement 315 57.4
w/o incremental allocation 68759.1
Table 3. Ablation studies across multi-turn Q&A.
of milliseconds per query, which is negligible compared
with VLM inference.
Performance breakdown.We ablate the key components
of Lembas in Tabs. 2 and 3. On Video-MME, removing
subtitle allocation decreases overall accuracy by 3.6 points,
with a particularly large 7.3-point drop on long videos.
Even without subtitle allocation, Lembas outperforms all
similarly budgeted, non-agentic frame selection baselines
by 0.6–3.6 points. Removing the diversity term reduces ac-
curacy by 0.7 points, confirming the benefit of modeling
redundancy, and replacing water-filling with a simpler pro-
portional allocation, which offers no optimality guarantee,
reduces it by 1.2 points.
For multi-turn conversations, removing attention refine-
ment decreases accuracy by 1.1 points while increasing pre-
fill compute from 275 to 315 TFLOPs. Disabling incremen-
tal allocation increases compute from 275 to 687 TFLOPs
(2.5×), with only a 0.6-point accuracy increase. These re-
sults show that attention refinement improves evidence se-
lection, while incremental allocation is the primary driver
of multi-turn compute savings.
5. Conclusion
We introduce Lembas, a plug-and-play framework for
token-efficient video RAG that jointly allocates a shared
token budget across frames and subtitles. Its Token Allo-
cator optimizes query relevance, diminishing token value,
and evidence diversity through iterative water-filling, while
incremental allocation and attention refinement enable ef-
ficient reuse across conversational turns. At comparable
compute, Lembas improves accuracy by 0.1–7.2 percentage
points over state-of-the-art baselines. On multi-turn video
understanding, Lembas achieves 0.3–1.5 percentage points
higher accuracy with 1.7–17.3×fewer TFLOPs.
8

LLM Usage Statement
We were assisted by various LLMs, specifically from the
ChatGPT, Claude, and Gemini model families in preparing
this work. They were used to assist in paper writing, related
work search, and coding which the authors reviewed and
edited. LLMs were used to a lesser extent in the design and
analysis of core ideas and experiments. Gemini 3.8 Flash
was used to evaluate multi-turn benchmark results. LLMs
were not used to create or annotate data. The authors take
full responsibility for all content.
References
[1] Joungbin An and Kristen Grauman. AdaAlloc: Adap-
tive visual token allocation for long-video question answer-
ing. InAdvances in Neural Information Processing Systems
(NeurIPS), 2026. 1, 3, 7, 16
[2] Shuai Bai, Yuxuan Cai, Ruizhe Chen, Keqin Chen, Xionghui
Chen, Zesen Cheng, Lianghao Deng, Wei Ding, Chang Gao,
Chunjiang Ge, et al. Qwen3-VL technical report.arXiv
preprint arXiv:2511.21631, 2025. 1, 6, 7
[3] Suresh Bolusani, Mathieu Besanc ¸on, Ksenia Bestuzheva,
Antonia Chmiela, Jo ˜ao Dion ´ısio, Tim Donkiewicz, et al. The
SCIP optimization suite 9.0. Technical report, Optimization
Online, 2024. 16
[4] Stephen Boyd and Lieven Vandenberghe.Convex Optimiza-
tion. Cambridge University Press, 2004. 5, 13
[5] Shyamal Buch, Arsha Nagrani, Anurag Arnab, and Cordelia
Schmid. Flexible frame selection for efficient video reason-
ing. InCVPR, 2025. 1
[6] Liang Chen, Haozhe Zhao, Tianyu Liu, Shuai Bai, Junyang
Lin, Chang Zhou, and Baobao Chang. An image is worth 1/2
tokens after layer 2: Plug-and-play inference acceleration for
large vision-language models. InECCV, 2024. 1, 3
[7] Mung Chiang, Steven H. Low, A. Robert Calderbank, and
John C. Doyle. Layering as optimization decomposition: A
mathematical theory of network architectures.Proceedings
of the IEEE, 95(1):255–312, 2007. 3
[8] Steven Diamond and Stephen Boyd. CVXPY: A Python-
embedded modeling language for convex optimization.Jour-
nal of Machine Learning Research, 17(83):1–5, 2016. 16
[9] Marguerite Frank and Philip Wolfe. An algorithm for
quadratic programming.Naval Research Logistics Quar-
terly, 3(1–2):95–110, 1956. 5
[10] Chaoyou Fu, Yuhan Dai, Yongdong Luo, Lei Li, Shuhuai
Ren, Renrui Zhang, Zihan Wang, Chenyu Zhou, Yunhang
Shen, Mengdan Zhang, et al. Video-MME: The first-ever
comprehensive evaluation benchmark of multi-modal LLMs
in video analysis. InCVPR, 2025. 3, 7
[11] Tianyu Fu, Tengxuan Liu, Qinghao Han, Guohao Dai, Shen-
gen Yan, Huazhong Yang, Xuefei Ning, and Yu Wang.
FrameFusion: Combining similarity and importance for
video token reduction on large vision language models. In
ICCV, 2025. 1
[12] Michael R. Garey and David S. Johnson.Computers and
Intractability: A Guide to the Theory of NP-Completeness.
W. H. Freeman and Company, San Francisco, 1979. 12[13] Ali Ghodsi, Matei Zaharia, Benjamin Hindman, Andy Kon-
winski, Scott Shenker, and Ion Stoica. Dominant resource
fairness: Fair allocation of multiple resource types. In
USENIX Symposium on Networked Systems Design and Im-
plementation (NSDI), 2011. 3
[14] Andrea J. Goldsmith and Pravin P. Varaiya. Capacity of fad-
ing channels with channel side information.IEEE Transac-
tions on Information Theory, 43(6):1986–1992, 1997. 3
[15] Paul J. Goulart and Yuwen Chen. Clarabel: An interior-point
solver for conic programs with quadratic objectives.arXiv
preprint arXiv:2405.12762, 2024. 16
[16] Robert Grandl, Ganesh Ananthanarayanan, Srikanth Kan-
dula, Sriram Rao, and Aditya Akella. Multi-resource pack-
ing for cluster schedulers. InACM SIGCOMM Conference,
pages 455–466, 2014. 3
[17] Gurobi Optimization, LLC. Gurobi Optimizer Reference
Manual, 2026. 4, 16
[18] Benjamin Hindman, Andy Konwinski, Matei Zaharia, Ali
Ghodsi, Anthony D. Joseph, Randy Katz, Scott Shenker, and
Ion Stoica. Mesos: A platform for fine-grained resource
sharing in the data center. InUSENIX Symposium on Net-
worked Systems Design and Implementation (NSDI), 2011.
3
[19] Kevin Hsieh, Ganesh Ananthanarayanan, Peter Bodik, Shiv-
aram Venkataraman, Paramvir Bahl, Matthai Philipose,
Phillip B. Gibbons, and Onur Mutlu. Focus: Querying large
video datasets with low latency and low cost. InUSENIX
Symposium on Operating Systems Design and Implementa-
tion (OSDI), pages 269–286, 2018. 5
[20] IBM ILOG CPLEX. V12.1: User’s manual for CPLEX. In-
ternational Business Machines Corporation, 2009. 4
[21] Michael Isard, Vijayan Prabhakaran, Jon Currey, Udi
Wieder, Kunal Talwar, and Andrew Goldberg. Quincy:
Fair scheduling for distributed computing clusters. In
ACM SIGOPS Symposium on Operating Systems Principles
(SOSP), pages 261–276, 2009. 3
[22] Martin Jaggi. Revisiting Frank-Wolfe: Projection-free sparse
convex optimization. InInternational Conference on Ma-
chine Learning (ICML), pages 427–435, 2013. 5, 14
[23] Soyeong Jeong, Kangsan Kim, Jinheon Baek, and Sung Ju
Hwang. VideoRAG: Retrieval-augmented generation over
video corpus. InFindings of ACL, 2025. 2
[24] Jeff Johnson, Matthijs Douze, and Herv ´e J´egou. Billion-
scale similarity search with GPUs.IEEE Transactions on
Big Data, 7(3):535–547, 2021. 8
[25] Richard M. Karp. Reducibility among combinatorial prob-
lems. InComplexity of Computer Computations, pages 85–
103. Springer US, 1972. 12
[26] Frank P. Kelly, A. K. Maulloo, and D. K. H. Tan. Rate control
for communication networks: Shadow prices, proportional
fairness and stability.Journal of the Operational Research
Society, 49(3):237–252, 1998. 3
[27] Hosu Lee, Junho Kim, Hyunjun Kim, and Yong Man Ro. Re-
FoCUS: Reinforcement-guided frame optimization for con-
textual understanding. InCVPR Findings, 2026. 1
[28] Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio
Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich
9

K¨uttler, Mike Lewis, Wen-tau Yih, Tim Rockt ¨aschel, Sebas-
tian Riedel, and Douwe Kiela. Retrieval-augmented genera-
tion for knowledge-intensive NLP tasks. InNeurIPS, 2020.
2
[29] Jialuo Li, Bin Li, Jiahao Li, and Yan Lu. Divide, then
ground: Adapting frame selection to query types for long-
form video understanding. InCVPR, 2026. 2
[30] Shuming Liu, Chen Zhao, Tianqi Xu, and Bernard Ghanem.
BOLT: Boost large vision-language model without training
for long-form video understanding. InCVPR, 2025. 2
[31] Steven H. Low and David E. Lapsley. Optimization flow
control—I: Basic algorithm and convergence.IEEE/ACM
Transactions on Networking, 7(6):861–874, 1999. 3
[32] Yongdong Luo, Xiawu Zheng, Guilin Li, Shukang Yin,
Haojia Lin, Chaoyou Fu, Jinfa Huang, Jiayi Ji, Fei Chao,
Jiebo Luo, and Rongrong Ji. Video-RAG: Visually-aligned
retrieval-augmented long video comprehension. InNeurIPS,
2025. 1, 2
[33] Yongdong Luo, Wang Chen, Weizhong Huang, Shukang
Yin, Haojia Lin, Jinfa Huang, Chaoyou Fu, Jiayi Ji, Xiawu
Zheng, and Jiebo Luo. QuoTA: Query-oriented token assign-
ment via CoT query decouple for long video comprehension.
InProceedings of the AAAI Conference on Artificial Intelli-
gence, pages 24160–24168, 2026. 1, 3, 5, 7, 14, 16
[34] Ziyu Ma, Chenhui Gou, Hengcan Shi, Bin Sun, Shutao Li,
Hamid Rezatofighi, and Jianfei Cai. DrVideo: Document
retrieval based long video understanding. InCVPR, 2025. 2
[35] Daniel P. Palomar and Mung Chiang. A tutorial on decom-
position methods for network utility maximization.IEEE
Journal on Selected Areas in Communications, 24(8):1439–
1451, 2006. 3
[36] Yaning Pan, Qianqian Xie, Guohui Zhang, Zekun Moore
Wang, Yongqian Wen, Yuanxing Zhang, Haoxuan Hu, Zhiyu
Pan, Yibing Huang, Zhidong Gan, Yonghong Lin, An Ping,
Shihao Li, Yanghai Wang, Tianhao Peng, and Jiaheng Liu.
MT-Video-Bench: A holistic video understanding bench-
mark for evaluating multimodal LLMs in multi-turn dia-
logues. InFindings of ACL, 2026. 7
[37] Jun Peng, Baiyang Song, Jie Li, Hui Li, Yiyi Zhou, Ron-
grong Ji, and Yonghong Tian. QCA: Query- and content-
aware keyframe selection for long video understanding. In
ECCV, 2026. 1, 2
[38] Xubin Ren, Lingrui Xu, Long Xia, Shuaiqiang Wang, Dawei
Yin, and Chao Huang. VideoRAG: Retrieval-augmented
generation with extreme long-context videos. InACM
SIGKDD Conference on Knowledge Discovery and Data
Mining (KDD), pages 2390–2401, 2026. 1, 2, 6, 7
[39] Gesualdo Scutari, Daniel P. Palomar, and Sergio Barbarossa.
Asynchronous iterative water-filling for Gaussian frequency-
selective interference channels.IEEE Transactions on Infor-
mation Theory, 54(7):2868–2878, 2008. 3
[40] Kele Shao, Keda Tao, Can Qin, Haoxuan You, Yang Sui, and
Huan Wang. HoliTom: Holistic token merging for fast video
large language models. InNeurIPS, 2025. 1
[41] Xiaoqian Shen, Wenxuan Zhang, Jun Chen, and Mo-
hamed Elhoseiny. Vgent: Graph-based retrieval-reasoning-
augmented generation for long video understanding. In
NeurIPS, 2025. 1, 2[42] Hongchang Shi, Jinpeng Hu, Ao Wang, Wenzheng Zhou,
Hui Ma, Feng Li, and Zenglin Shi. MarKey: Marginal utility
guided greedy keyframe selection for long video understand-
ing.arXiv preprint arXiv:2609.15408, 2026. 1, 2
[43] Hui Sun, Shiyin Lu, Huanyu Wang, Qing-Guo Chen, Zhao
Xu, Weihua Luo, Kaifu Zhang, and Ming Li. MDP3: A
training-free approach for list-wise frame selection in Video-
LLMs. InICCV, 2025.
[44] Xi Tang, Jihao Qiu, Lingxi Xie, Yunjie Tian, Jianbin Jiao,
and Qixiang Ye. Adaptive keyframe sampling for long video
understanding. InCVPR, 2025. 1, 3
[45] Keda Tao, Can Qin, Haoxuan You, Yang Sui, and Huan
Wang. DyCoke: Dynamic compression of tokens for fast
video large language models. InCVPR, pages 18992–19001,
2025. 1
[46] Michael Tschannen, Alexey Gritsenko, Xiao Wang, Muham-
mad Ferjad Naeem, Ibrahim Alabdulmohsin, Nikhil
Parthasarathy, et al. SigLIP 2: Multilingual vision-language
encoders with improved semantic understanding, localiza-
tion, and dense features.arXiv preprint arXiv:2502.14786,
2025. 6, 15
[47] Weiyun Wang et al. InternVL3.5: Advancing open-source
multimodal models in versatility, reasoning, and efficiency.
arXiv preprint arXiv:2508.18265, 2025. 1, 6, 7
[48] Xiaohan Wang, Yuhui Zhang, Orr Zohar, and Serena Yeung-
Levy. VideoAgent: Long-form video understanding with
large language model as agent. InECCV, 2024. 1
[49] Yilin Wang, Xiangxi Zheng, Dongxing Mao, Linjie Li,
Zhengyuan Yang, Ping Yu, Rui Yan, Yuan Yao, and Alex Jin-
peng Wang. Efficient frame selection for long videos at test
time with attention-based MLLM selectors. InFindings of
EMNLP, 2026. 1, 3
[50] Ziyang Wang, Shoubin Yu, Elias Stengel-Eskin, Jaehong
Yoon, Feng Cheng, Gedas Bertasius, and Mohit Bansal.
VideoTree: Adaptive tree-based video representation for
LLM reasoning on long videos. InCVPR, 2025. 2
[51] Haoning Wu, Dongxu Li, Bei Chen, and Junnan Li.
LongVideoBench: A benchmark for long-context inter-
leaved video-language understanding. InAdvances in Neu-
ral Information Processing Systems (NeurIPS), Datasets and
Benchmarks Track, 2024. 3, 7
[52] Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han,
and Mike Lewis. Efficient streaming language models with
attention sinks. InInternational Conference on Learning
Representations (ICLR), 2024. 3
[53] Shitao Xiao, Zheng Liu, Peitian Zhang, Niklas Muennighoff,
Defu Lian, and Jian-Yun Nie. C-Pack: Packed resources for
general Chinese embeddings. InSIGIR, 2024. 6, 15
[54] Junlin Xie, Quanlong Zheng, Ruifei Zhang, Kuo Wang, Yan-
hao Zhang, Jinguo Luo, Haonan Lu, Xiang Wan, and Guan-
bin Li. StreamRAG: Enhancing real-time video understand-
ing with retrieval augmentation. InCVPR, 2026. 2
[55] Yuxuan Yan, Shiqi Jiang, Ting Cao, Yifan Yang, Qianqian
Yang, Yuanchao Shu, Yuqing Yang, and Lili Qiu. A V A: To-
wards agentic video analytics with vision language models.
InNSDI, 2026. 1, 2
[56] Senqiao Yang, Yukang Chen, Zhuotao Tian, Chengyao
Wang, Jingyao Li, Bei Yu, and Jiaya Jia. VisionZip: Longer
10

is better but not necessary in vision language models. In
CVPR, 2025. 1, 3
[57] Jinhui Ye, Zihan Wang, Haosen Sun, Keshigeyan Chan-
drasegaran, Zane Durante, Cristobal Eyzaguirre, Yonatan
Bisk, Juan Carlos Niebles, Ehsan Adeli, Li Fei-Fei, Jiajun
Wu, and Manling Li. Re-thinking temporal search for long-
form video understanding. InCVPR, 2025. 1
[58] Shoubin Yu, Jaemin Cho, Prateek Yadav, and Mohit Bansal.
Self-chained image-language model for video localization
and question answering. InNeurIPS, 2023. 1
[59] Sicheng Yu, Chengkai Jin, Huanyu Wang, Zhenghao Chen,
Sheng Jin, Zhongrong Zuo, Xiaolei Xu, Zhenbang Sun,
Bingni Zhang, Jiawei Wu, Hao Zhang, and Qianru Sun.
Frame-V oyager: Learning to query frames for video large
language models. InInternational Conference on Learning
Representations (ICLR), 2025. 1, 3
[60] Wei Yu, Wonjong Rhee, Stephen Boyd, and John M. Cioffi.
Iterative water-filling for Gaussian vector multiple-access
channels.IEEE Transactions on Information Theory, 50(1):
145–152, 2004. 3, 5
[61] Peiyuan Zhang, Kaichen Zhang, Bo Li, Guangtao Zeng,
Jingkang Yang, Yuanhan Zhang, Ziyue Wang, Haoran Tan,
Chunyuan Li, and Ziwei Liu. Long context transfer from
language to vision.Transactions on Machine Learning Re-
search, 2025. 3
[62] Shaojie Zhang, Jiahui Yang, Jianqin Yin, Zhenbo Luo, and
Jian Luan. Q-Frame: Query-aware frame selection and
multi-resolution adaptation for Video-LLMs. InProceedings
of the IEEE/CVF International Conference on Computer Vi-
sion (ICCV), 2025. 1, 3, 5, 7, 14, 15, 16
[63] Zhenyu Zhang, Ying Sheng, Tianyi Zhou, Tianlong Chen,
Lianmin Zheng, Ruisi Cai, Zhao Song, Yuandong Tian,
Christopher Re, Clark Barrett, Zhangyang Wang, and Beidi
Chen. H2O: Heavy-hitter oracle for efficient generative in-
ference of large language models. InNeurIPS, 2023. 3
[64] Junjie Zhou, Yan Shu, Bo Zhao, Boya Wu, Zhengyang
Liang, Shitao Xiao, Minghao Qin, Xi Yang, Yongping
Xiong, Bo Zhang, Tiejun Huang, and Zheng Liu. MLVU:
Benchmarking multi-task long video understanding. InPro-
ceedings of the IEEE/CVF Conference on Computer Vision
and Pattern Recognition (CVPR), 2025. 3, 7
[65] Zirui Zhu, Hailun Xu, Yang Luo, Yong Liu, Kanchan Sarkar,
Zhenheng Yang, and Yang You. FOCUS: Efficient keyframe
selection for long video understanding. InInternational Con-
ference on Learning Representations (ICLR), 2026. 1, 3, 7,
15
[66] Yuanhao Zou, Shengji Jin, Andong Deng, Youpeng Zhao,
Jun Wang, and Chen Chen. A.I.R.: Enabling adaptive, itera-
tive, and reasoning-based frame selection for video question
answering. InInternational Conference on Learning Repre-
sentations (ICLR), 2026. 1
11

Appendix
This appendix provides the derivations and proofs omitted
from the main text (§A), implementation details (§B), and
additional results (§C).
A. Derivations and Proofs
For completeness, we first restate the allocation problem of
the main text. LetFandSbe the candidate frames and
subtitles, letb i∈[0, bmax
i]be the token count of itemi∈
F∪S, and letv i(bi) =b i/(bi+τi)be its token value, where
τiisτ frame for a frame andτ textfor a subtitle. Lembas solves
max
bX
i∈Fri(q,b)v i(bi) +βX
i∈Sri(q,b)v i(bi)
s.t.X
i∈F∪Sbi≤B,(12)
where the allocation-dependent relevancer i(q,b)discounts
the retrieval relevancer i(q)of itemiby the token values of
similar items in its modalityM i∈ {F,S}:
ri(q,b) =r i(q)−ηX
j∈M isijvj(bj).(13)
Here,s ijis the cosine similarity between the embeddings
of itemsiandj, andη≥0is the redundancy penalty.
A.1. NP-Hardness of the Discrete Problem
The VLM consumes whole tokens, so in practice every to-
ken countb imust be an integer in{0,1, . . . , bmax
i}. We
show that this discrete version of Eq. (12) is NP-hard. Its de-
cision version asks whether some integer allocation within
the budgetBreaches an objective value of at leastθ.
Proposition 2.Maximizing Eq.(12)over integer token
counts is NP-hard, even when every item can receive at most
one token.
We reduce from the independent set problem, which is
NP-complete [12, 25]: given a graphG= (V, E)withn
vertices and an integerk, decide whetherGcontainskver-
tices, no two of which are adjacent. The idea is that the re-
dundancy penalty acts as a penalty on the edges ofG. Each
vertex becomes a frame, and two adjacent frames that both
receive a token lower the objective, so the bestkframes
form an independent set whenever one exists.
Proof. Construction.GivenGandk, we build an instance
with one frame per vertex and no subtitles:
bmax
i= 1, τ i= 1, r i(q) =1
n,
η=1
n, B=k,S=I+1
nA,(14)
whereAis the adjacency matrix ofG. Two adjacent frames
thus have similarity1/n, and all other pairs of distinctframes have similarity0. The construction takes polyno-
mial time.
Validity.The objective depends on the embeddings only
through their cosine similarities, so it suffices thatSis the
matrix of cosine similarities of some unit vectors. Every
eigenvalue ofAhas magnitude at most the maximum de-
gree ofG, which is at mostn−1, so every eigenvalue of
Sis at least1/n >0. Therefore,Sis positive definite with
unit diagonal, i.e., it is the Gram matrix ofnunit vectors.
Objective.Each frame receives either no token, with to-
ken value0, or one token, with token valuev i(1) = 1/2.
LetXbe the set of frames that receive a token, and lete(X)
be the number of edges ofGwith both endpoints inX. The
budget requires|X| ≤k, and the objective of Eq. (12) be-
comes
J(X) =|X|
2n−1
4nX
i,j∈Xsij
=|X|
2n−|X|
4n−e(X)
2n2=|X|
4n−e(X)
2n2.(15)
Correctness.IfGcontains an independent set of size
k, giving one token to each of its frames is feasible and
attainsJ=k/(4n). Conversely, every feasible allocation
satisfiesJ(X)≤ |X|/(4n)≤k/(4n), with equality only
if|X|=kande(X) = 0, i.e., only ifXis an independent
set of sizek. Hence,Gcontains an independent set of size
kif and only if the discrete problem reachesθ=k/(4n). A
polynomial-time algorithm for the discrete problem would
thus decide the independent set problem in polynomial time.
The construction relies on the redundancy penalty, which
couples the items: without it (η= 0), giving one token to
anykframes is optimal. In the continuous relaxation, the
same coupling still yields a convex program, becauseSis
positive semidefinite (§A.3). Lembas therefore solves the
relaxation and rounds its solution down to whole tokens.
A.2. Derivation of Water-Filling
We derive the water-filling allocation of the main text as the
unique solution of the subproblem in which the relevance of
each item is fixed to¯r i>0:
max
bX
i¯ribi
bi+τi
s.t.X
ibi≤B,0≤b i≤bmax
i.(16)
We solve this subproblem through its Lagrangian dual. The
idea is to replace the budget with a price per token, let each
item acquire tokens at that price, and then adjust the price
until the budget is spent. We introduce a multiplierλ≥0
for the budget constraint and keep the bounds0≤b i≤
12

bmax
ias the domain ofb, which gives the Lagrangian
L(b, λ) =X
i¯ribi
bi+τi−λX
ibi−B
.(17)
The subproblem is equivalent tomax bminλ≥0L(b, λ),
and its dual ismin λ≥0max bL(b, λ). Strong duality holds
because the objective is concave, the constraints are linear,
andb=0is strictly feasible [4]. Hence, the two problems
attain the same value, and the solution of the subproblem
maximizesL(·, λ⋆)at the dual optimumλ⋆.
Inner maximization.For a fixedλ >0, the Lagrangian
separates over the items, and each item solves
max
0≤bi≤bmax
i¯ribi
bi+τi−λ b i.(18)
This objective is strictly concave. Setting its derivative to
zero gives
¯riτi
(bi+τi)2=λ,(19)
and clipping the solution to the domain gives the unique
maximizer
bi(λ) =hp
¯riτi/λ−τ iibmax
i
0,(20)
which is the water-filling allocation of the main text. In-
tuitively, each item acquires tokens until its marginal gain
falls to the priceλ. An item thus receives no tokens when
its marginal gain at zero tokens,¯r i/τi, does not exceedλ,
and it receives its full token countbmax
iwhen its marginal
gain there is still at leastλ. In iterative water-filling, the dis-
counted relevance of an item can be non-positive. Such an
item cannot increase the objective and receives no tokens.
Outer minimization.Substituting Eq. (20) into Eq. (17)
gives the dual functiong(λ) =L(b(λ), λ), which is convex
in the single variableλwith derivative
g′(λ) =B−X
ibi(λ).(21)
IfP
ibmax
i≤B, the budget is not binding and every item
receives its full token count. Otherwise, the dual optimum
λ⋆satisfiesg′(λ⋆) = 0, i.e., the allocation spends exactly
the budget. Because of the clipping, this equation has no
closed-form solution in general. However, eachb i(λ)is
continuous and non-increasing inλ, and all of them vanish
onceλ≥max i¯ri/τi. A bisection overλ∈(0,max i¯ri/τi]
therefore findsλ⋆. Since the inner maximizer is unique, the
resulting allocationb(λ⋆)is the unique solution of Eq. (16).A.3. Convergence of Iterative Water-Filling
We now prove Proposition 1 of the main text, which bounds
the gap between iterative water-filling and the global max-
imum of Eq. (12). We first show that the continuous relax-
ation is a convex program and then prove the bound.
Convexity of the continuous relaxation.The continuous
relaxation lets each token countb itake any real value in
[0, bmax
i]. After a change of variables, this relaxation maxi-
mizes a concave function over a convex set.
We change variables from the token counts to the token
valuesz i=vi(bi), and writebandzfor the vectors over
all items. Sincev iis strictly increasing, this change of vari-
ables is invertible, with
bi=v−1
i(zi) =τizi
1−z i,(22)
where0≤z i≤zmax
i=vi(bmax
i)<1. In these variables,
the budgetBrestricts the token values to the feasible set
Z=n
z: 0≤z i≤zmax
i,X
iτizi
1−z i≤Bo
.(23)
Each functionτ izi/(1−z i)is convex on[0,1), because
its second derivative2τ i/(1−z i)3is positive. The budget
constraint thus keeps a convex function belowB, soZis
convex, and it is compact because it is closed and bounded.
The objective, in turn, is concave in the token values.
Substituting Eq. (13) into Eq. (12) gives
J(z) = ¯r⊤z−ηz⊤Sz,(24)
where¯r i=ri(q)for a frame and¯r i=β r i(q)for a subti-
tle, and the similarity matrixSis block-diagonal, with the
frame similarity matrix and theβ-scaled subtitle similarity
matrix as its blocks. Each block contains the cosine simi-
larities between the embeddings of one modality, including
the diagonal entriess ii= 1. The frame block is therefore
a Gram matrix of normalized embeddings and the subtitle
block is a positive multiple of such a matrix, soSis posi-
tive semidefinite. Sinceη≥0,Jis concave. Maximizing
JoverZis thus a convex program, in which every local
maximum is a global maximum [4].
Proposition 1(restated).LetJ⋆be the global maximum of
Eq.(12)over continuous token allocations, and letJ(ℓ)be
the objective value afterℓiterations of Algorithm 1 of the
main text. Then
J⋆−J(ℓ)≤4η σ maxD2
ℓ+ 2=O1
ℓ
,(25)
whereσ max is the largest eigenvalue of the frame andβ-
scaled subtitle similarity matrices andDis the diameter of
the feasible token-value set under budgetB.
13

The proof follows the standard analysis of the Frank–
Wolfe method [22], applied to the token valuesz. It uses
the gradient∇J(z) = ¯r−2ηSz, which is the discounted
relevance ˜rof Eq. (6) of the main text, and the constantC=
2η σ max, which bounds the curvature ofJ. The diameterD
is the largest distance between two points ofZ. The proof
rests on two lemmas. The first bounds how far the current
token values are from the optimum, and the second bounds
how much one iteration improves the objective.
Lemma 1(Distance to the optimum).For everyz∈ Z,
J⋆−J(z)≤max
y∈Z∇J(z)⊤(y−z).(26)
Proof.Letzoptbe a maximizer ofJoverZ. SinceJis
concave, its linear approximation atzlies above it, soJ⋆=
J(zopt)≤J(z) +∇J(z)⊤(zopt−z). The right-hand side
is at most the maximum over ally∈ Z.
Intuitively, the best improvement that the linear approxima-
tion predicts is never smaller than the remaining gap. One
water-filling pass solves exactly this maximization: in token
values, the objective of Eq. (16) with relevances∇J(z)is
the linear function∇J(z)⊤y, and its constraints defineZ.
Lemma 2(Progress of one step).For everyz,s∈ Zand
γ∈[0,1],
J 
z+γ(s−z)
≥J(z) +γ∇J(z)⊤(s−z)
−C
2γ2D2.(27)
Proof.Writed=γ(s−z). SinceJis quadratic, its second-
order expansion is exact:J(z+d) =J(z) +∇J(z)⊤d−
ηd⊤Sd. The last term is at least−η σ max∥d∥2=
−C
2∥d∥2, and∥d∥ ≤γD.
That is, a step of sizeγtowardsgains at least a fractionγof
the improvement predicted for a full step, minus a curvature
term that shrinks withγ2.
Proof of Proposition 1.We first derive a recursion for the
remaining gap and then solve it by induction. Letz(ℓ−1)
be the token values before iterationℓ, withz(0)=0,
and leth ℓ=J⋆−J(z(ℓ))be the remaining gap. It-
erationℓruns water-filling with the discounted relevance
∇J(z(ℓ−1)), which returns the maximizersof the right-
hand side of Eq. (26) (z⋆in the main text), and moves to
z(ℓ)=z(ℓ−1)+γℓ(s−z(ℓ−1))withγ ℓ= 2/(ℓ+ 1). This
point lies inZbecauseZis convex.
Applying Lemma 2 withz=z(ℓ−1)andγ=γ ℓgives
J(z(ℓ))≥J(z(ℓ−1)) +γ ℓ∇J(z(ℓ−1))⊤(s−z(ℓ−1))
−C
2γ2
ℓD2
≥J(z(ℓ−1)) +γ ℓhℓ−1−C
2γ2
ℓD2,where the second inequality uses Lemma 1. Subtracting
both sides fromJ⋆gives
hℓ≤(1−γ ℓ)hℓ−1+C
2γ2
ℓD2.(28)
Each iteration thus removes a fractionγ ℓof the remaining
gap and adds a curvature term of orderγ2
ℓ.
We now showh ℓ≤2CD2/(ℓ+ 2)by induction. For
ℓ= 1, the step size isγ 1= 1, and Eq. (28) givesh 1≤
CD2/2≤2CD2/3. Forℓ≥2, assume the claim forℓ−1,
i.e.,h ℓ−1≤2CD2/(ℓ+ 1). Then
hℓ(a)
≤ℓ−1
ℓ+ 1hℓ−1+2CD2
(ℓ+ 1)2
(b)
≤ℓ−1
ℓ+ 1·2CD2
ℓ+ 1+2CD2
(ℓ+ 1)2
=2CD2ℓ
(ℓ+ 1)2(c)
≤2CD2
ℓ+ 2,
where (a) substitutesγ ℓ= 2/(ℓ+ 1)into Eq. (28), (b)
applies the induction hypothesis, and (c) usesℓ(ℓ+ 2)≤
(ℓ+ 1)2. SubstitutingC= 2η σ maxgives Eq. (25), which
completes the proof.
Proposition 1 has two implications. First, without the re-
dundancy penalty (η= 0), the bound is zero, so the first
iteration, which is plain water-filling, is already optimal.
Second, since every token value lies in[0,1), the diameter
satisfiesD2≤ |F|+|S|, so the numerator of the bound is at
most4η σ max(|F|+|S|). The bound holds for the continu-
ous allocation, which Lembas rounds down to whole tokens
afterward.
A.4. Suboptimality of Prior Allocation Rules
The main text states that neither proportional allocation [33]
nor tiered allocation [62] maximizes the fixed-relevance ob-
jective of Eq. (16). This section proves both statements.
Lemma 3(Proportional allocation).Suppose at least three
items have pairwise distinct relevances¯r i>0and share
the same parameterτ, and letb i=c¯r iwithc >0satisfy
0< b i< bmax
ifor these items. Then this allocation does
not maximize Eq.(16).
Proof.By §A.2, an optimal allocation requires all items
with0< b i< bmax
ito share the same marginal gain, i.e.,
¯riτ/(c¯r i+τ)2=λfor someλ >0. Rearranging this
equation shows that every such relevance is a root of the
quadraticλc2x2+(2λcτ−τ)x+λτ2= 0inx. A quadratic
has at most two distinct roots, which contradicts the three
pairwise distinct relevances.
Intuitively, proportional allocation would equalize the
marginal gains only if the token value grew likelogb i,
14

which never saturates. With a saturating token value, pro-
portional allocation keeps adding tokens to the most rele-
vant items after their token value has saturated, and takes
these tokens from less relevant items that would still bene-
fit.
Lemma 4(Tiered allocation).Suppose two items of the
same tier have distinct relevances¯r i̸= ¯rj, share the same
parameterτ, and receive the same token countbwith0<
b <min(bmax
i, bmax
j). Then this allocation does not maxi-
mize Eq.(16).
Proof.An optimal allocation requires equal marginal gains
for the two items,¯r iτ/(b+τ)2= ¯rjτ/(b+τ)2, which holds
only if¯r i= ¯rj.
Intuitively, the more relevant of the two items still gains
more from its next token, so moving one token to it raises
the objective.
In both cases, the water-filling allocation of Eq. (20) is
the unique maximizer and therefore attains a strictly higher
objective within the same budget.
B. Implementation Details
B.1. Settings of Lembas
Table 4 lists the settings of Lembas. SigLIP 2 embeds the
query and the candidate frames, and BGE embeds the query
and the candidate subtitles. Within each modality, we stan-
dardize the cosine similarities between the query and the
candidate items to zero mean and unit variance and con-
vert them into the retrieval relevancer i(q)with a softmax
at temperatureT. The token value parametersτ frame and
τtextset how quickly the token value of an item saturates
and are fitted offline by least squares to the validation mea-
surements of §3.2 of the main text. The subtitle weightβ
scales the relevance of subtitles relative to that of frames,
and the redundancy penaltyηscales the discount that an
item receives from similar items. Iterative water-filling runs
forLiterations and findsλin each iteration by bisection. In
multi-turn conversations, the attention weightωcontrols the
contribution of attention to the relevance of cached items.
The token budgetBsets the compute of each experiment,
which we report in TFLOPs with each result.
B.2. Answer Prompt
All methods answer the multiple-choice questions with the
prompt in Fig. 9. Each frame is preceded by its timestamp,
and on Video-MME the selected subtitles precede the ques-
tion. The prediction is the option letter to which the VLM
assigns the highest probability.
B.3. Baseline Implementations
We compare all methods under the same conditions, so
that differences in accuracy come from which evidenceSetting Value
Frame relevance encoder SigLIP 2 (so400m-patch14-384) [46]
Subtitle relevance encoder BGE (base-en-v1.5) [53]
Relevance temperatureT0.63
Token value parameterτ frame 38
Token value parameterτ text 13.6
Subtitle weightβ0.5
Redundancy penaltyη2.67×10−5
IterationsL20
Bisection steps per iteration 60
Attention weightω(multi-turn) 0.5
Table 4. Settings of Lembas.
Prompt: Multiple-choice answering
⟨4.0 seconds⟩[frame]⟨12.0 seconds⟩[frame] . . .
Subtitles of the video:[subtitles]
Select the best answer to the following multiple-choice ques-
tion based on the video. Respond with only the letter of the
correct option.
Question:[question]
Options:
A.[option]
B.[option]
. . .
The best answer is:
Figure 9. Answer prompt shared by all methods. Gray italic text
marks the variable inputs of each question.
each method selects and how it divides the token bud-
get. All methods select from the same candidate frames
and answer with the same VLM and prompt (§B.2) within
the same token budget. On Video-MME, every baseline
also receives the subtitles aligned with the frames it se-
lects, counted within that budget. Every method that scores
query–frame relevance with an image–text encoder uses the
same SigLIP 2 similarities as Lembas, so that no method
gains from a stronger encoder. QuoTA keeps its own scorer,
a VLM judge that is part of the method itself. For methods
that call a VLM more than once, every call counts toward
their compute. Each baseline otherwise keeps the settings
recommended by its authors and is implemented as follows.
•Uniform sampling: evenly spaced frames, each with the
same token count.
•Top-K: as described in the main text.
•FOCUS[65]: released code, with SigLIP 2 similarities
in place of its BLIP scores.
•Q-Frame[62]: released code, with SigLIP 2 similarities
in place of its Long-CLIP scores and its three resolution
tiers scaled to fill the token budget.
15

Reasoning
(972)
Recognition
(667)
Perception
(331)
Counting
(268)OCR
(139)Synopsis
(323)
457095
Reasoning
(972)
Recognition
(667)
Perception
(331)
Counting
(268)OCR
(139)Synopsis
(323)
457095S2E
(93)S2O
(72)
S2A
(88)
E2O
(65)
O2E
(87)
T2E
(65)
T2O
(76)
T2A
(79)E3E
(94)O3O
(66)SSS
(97)SOS
(81)SAA
(72)T3E
(73)T3O
(74)TOS
(73)TAA
(82)
406590
S2E
(93)S2O
(72)
S2A
(88)
E2O
(65)
O2E
(87)
T2E
(65)
T2O
(76)
T2A
(79)E3E
(94)O3O
(66)SSS
(97)SOS
(81)SAA
(72)T3E
(73)T3O
(74)TOS
(73)TAA
(82)
406590PlotQA
(539)
Needle
(355)
Ego
(352)
Count
(206)Order
(259)Anomaly
(200)Topic
(263)
557595
PlotQA
(539)
Needle
(355)
Ego
(352)
Count
(206)Order
(259)Anomaly
(200)Topic
(263)
557595Video-MME LongVideoBench MLVUQwen3-VL-8B InternVL3.5-4B
Uniform sampling Top-K Q-Frame QuoTA FOCUS AdaAlloc LembasFigure 10.Lembas achieves the highest accuracy in more question categories than any baseline.Accuracy (%) per question category,
with question counts in parentheses.
•QuoTA[33]: released code, with its default prompts and
its Qwen2-VL-2B judge.
•AdaAlloc[1]: re-implemented from its paper, with
SigLIP 2 similarities in place of its PE-Core scores. Be-
cause it makes three VLM calls per question, we scale the
token budget of each call so that its total compute matches
that of the other methods.
C. Additional Results
C.1. Per-Category Accuracy
Figure 10 breaks down the accuracy in Tab. 1 of the main
text by question category, where the 12 task types of Video-
MME are grouped into six categories as in Q-Frame [62].
Across the three benchmarks, Lembas achieves the highest
accuracy in more categories than any baseline. On Video-
MME, Lembas leads in five of the six categories with both
VLMs, and its largest gains are on reasoning questions (4.2
and 6.8 points over the best baseline with Qwen3-VL-8B
and InternVL3.5-4B, respectively). On MLVU, Lembasleads in six of the seven categories with Qwen3-VL-8B (one
tied with Q-Frame) and in four with InternVL3.5-4B. The
gains of Lembas thus hold across question categories and
do not come from a single one.
C.2. Solver Efficiency
We compare iterative water-filling with three off-the-shelf
solvers on synthetic videos of 30 to 3,600 candidate frames.
Gurobi [17] and SCIP [3] are integer solvers that solve the
discrete allocation problem to optimality. CVXPY [8] with
the Clarabel solver [15] solves the same continuous relax-
ation as iterative water-filling, so its objective value is an
upper bound on the integer optimum. As shown in Tab. 5,
iterative water-filling is 1.3–7×faster than CVXPY and 4–
23×faster than Gurobi. SCIP does not finish within 600 s
beyond 420 frames, and Tab. 5 reports the best solution it
finds by then. Iterative water-filling also matches Gurobi’s
integer optimum to three decimals and stays within 0.001 of
the upper bound.
16

260 280 300 320
TFLOPs per conversation5657585960Accuracy (%)(a)
=𝟢=𝟢.𝟤𝟧=𝟢.𝟧
=𝟢.𝟩𝟧=𝟣
231 232 233 234
TFLOPs per question6570758085Accuracy (%)(b)
=𝟢=𝟢.𝟤𝟧=𝟢.𝟧=𝟣
=𝟤
226 228 230 232 234 236
TFLOPs per question74767880Accuracy (%)(c)
𝘛=𝟢.𝟥𝘛=𝟢.𝟨𝟥
𝘛=𝟣
𝘛=𝟤Figure 11.Performance of Lembas under varying hyperparameters.Accuracy against compute when varying (a) the attention weight
ωon MT-Video-Bench, (b) the subtitle weightβon Video-MME, and (c) the relevance temperatureTon Video-MME.
Frames 30 60 120 240 420 1,800 3,600
Solving time (s)
Gurobi 0.038 0.031 0.089 0.199 0.557 3.013 5.029
SCIP 1.943 3.989 9.655 23.927 51.662 600+ 600+
CVXPY 0.010 0.013 0.039 0.040 0.080 0.763 1.794
Ours0.006 0.007 0.009 0.031 0.025 0.132 0.256
Objective
Gurobi 0.698 0.679 0.595 0.607 0.635 0.456 0.461
SCIP 0.698 0.679 0.595 0.607 0.635 0.000 0.083
CVXPY 0.698 0.679 0.596 0.607 0.636 0.457 0.461
Ours 0.698 0.679 0.595 0.607 0.635 0.456 0.461
Table 5.Lembas solves the allocation problem quickly and
near-optimally.Solving time and objective value of iterative
water-filling (Ours) and three off-the-shelf solvers.
C.3. Sensitivity Analysis
We study how the accuracy and compute of Lembas change
with three hyperparameters, namely the attention weightω,
the subtitle weightβ, and the relevance temperatureT. Fig-
ure 11 varies each hyperparameter while keeping the oth-
ers fixed. Each sweep runs on a subset of 500 questions.
For the attention weight (Fig. 11a), everyω >0improves
over retrieval relevance alone (ω= 0) in both accuracy and
compute, and the accuracies forω >0differ by less than
1 point. For the subtitle weight (Fig. 11b), the accuracies
forβ >0stay within 2 points of each other. Withβ= 0,
no subtitle receives tokens and the prompt contains no sub-
titles at all, which reduces accuracy by 12 points. This set-
ting differs from the “w/o text allocation” row of Tab. 2 of
the main text, in which the VLM still receives the subtitles
aligned with the selected frames, as the baselines do. For
the relevance temperature (Fig. 11c), accuracy is highest at
the defaultT= 0.63, remains within 1 point atT= 1, and
drops by about 3 points whenTis much smaller or larger.
Lembas is therefore robust toωandβover a wide range,
and toTnear its default value.
17