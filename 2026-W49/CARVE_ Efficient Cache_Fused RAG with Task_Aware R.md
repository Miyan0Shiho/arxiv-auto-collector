# CARVE: Efficient Cache-Fused RAG with Task-Aware Recomputation and KV-Scaling

**Authors**: Yanting Chen, Shijie Yu, Leyi Yang, Honyi Li, Sen Liu, Jie Wu

**Published**: 2026-12-01 08:49:35

**PDF URL**: [https://arxiv.org/pdf/2612.01288v1](https://arxiv.org/pdf/2612.01288v1)

## Abstract
Retrieval-augmented generation (RAG) improves LLM generation quality by incorporating retrieved context into prompts. However, full-prompt prefill, which processes the complete RAG prompt, becomes increasingly expensive as the retrieved context grows, increasing time-to-first-token (TTFT). Existing systems reduce this cost by prefilling retrieved chunks independently and stitching their cached KV states at request time, but this omits cross-chunk interactions. Recent systems partially repair these interactions through token-level selective recomputation, recomputing a subset of token positions while reusing the remaining cached KV states. However, such position-wise selection may miss task-relevant cross-chunk interactions. It can also fragment coherent context, while reused content can distract generation.
  To address these limitations, we present CARVE, a KV-cache reuse system that performs task-aware cross-chunk repair at chunk-pair granularity. CARVE uses Entity-Linked Planner, which consists of an offline entity--chunk graph and an online query-conditioned planner, to identify and recompute task-relevant repair pairs, while Position-Aware KV Scaling is leveraged to scale reused VALUE vectors to reduce the distracting influence of reused content on generation. Chunk reordering and pipelined execution further reduce serving overhead. Across three datasets and five models, CARVE improves F1 over CacheBlend by 4.1 points on average at a comparable recomputation ratio and achieves an 8.71--62.31$\times$ TTFT speedup over full-prompt prefill.

## Full Text


<!-- PDF content starts -->

CARVE: Efficient Cache-Fused RAG with Task-Aware
Recomputation and KV-Scaling
Yanting Chen, Shijie Yu, Leyi Yang, Honyi Li, Sen Liu, Jie Wu∗
Fudan University
Abstract
Retrieval-augmented generation (RAG) improves LLM gener-
ation quality by incorporating retrieved context into prompts.
However, full-prompt prefill, which processes the complete
RAG prompt, becomes increasingly expensive as the re-
trieved context grows, increasing time-to-first-token (TTFT).
Existing systems reduce this cost by prefilling retrieved
chunks independently and stitching their cached KV states
at request time, but this omits cross-chunk interactions.
Recent systems partially repair these interactions through
token-level selective recomputation, recomputing a subset
of token positions while reusing the remaining cached KV
states. However, such position-wise selection may miss task-
relevant cross-chunk interactions. It can also fragment co-
herent context, while reused content can distract generation.
To address these limitations, we presentCARVE, a KV-
cache reuse system that performs task-aware cross-chunk
repair at chunk-pair granularity. CARVE usesEntity-Linked
Planner, which consists of an offline entity–chunk graph
and an online query-conditioned planner, to identify and
recompute task-relevant repair pairs, whilePosition-Aware
KV Scalingis leveraged to scale reused VALUE vectors to
reduce the distracting influence of reused content on gen-
eration. Chunk reordering and pipelined execution further
reduce serving overhead. Across three datasets and five mod-
els, CARVE improves F1 over CacheBlend by 4.1 points on
average at a comparable recomputation ratio and achieves
an 8.71–62.31×TTFT speedup over full-prompt prefill.
Keywords:Cache-Fused RAG, KV Cache, LLM
1 Introduction
Retrieval-Augmented Generation (RAG) is widely used to
incorporate external knowledge into LLM inference, improv-
ing factuality and supporting domain-specific knowledge
without model retraining [ 1,2]. However, the prompt length
increases when the retrieved context is included. Underfull-
prompt prefill, the model processes the complete RAG prompt
before decoding begins. Longer prompts, therefore, increase
time-to-first-token (TTFT), a key user-perceived latency met-
ric [3, 4].
Recent systems reduce this prefill overhead by reusing the
KV caches of retrieved chunks across requests [ 5–9]. Cutting-
edge methods [ 5–7] implementstitched-cache reuseby inde-
pendently prefilling each chunk offline, which we refer to
∗Corresponding author: Jie Wu.asisolated prefill, and storing the resulting KV cache. At re-
quest time, they concatenate the KV caches of each retrieved
chunk for decoding. However, because isolated prefill pro-
cesses each chunk without the others, it omits cross-chunk
interactions and can degrade task performance [8].
The state-of-the-art solutions further mitigate this infor-
mation loss through partial recomputation [ 8,9]. They use
runtime model-internal signals, such as attention scores, to
selecta subset of token positionsfor recomputation (i.e.,token-
level selective recomputation), updating their KV states while
reusing the cached KV states at the remaining positions. By
recomputing only selected positions, these methods partially
restore missing cross-chunk interactions while reducing pre-
fill compute relative to full-prompt prefill.
Effective selective recomputation requires two conditions.
First, recomputation targets should be task-relevant, yet ex-
isting token-level methods may select targets that do not
align with task-relevant content [ 10]. Second, repair should
determine which cross-chunk interactions are worth repair-
ing. This decision is inherently pairwise, whereas token-level
selection is unary: recomputing a selected token repairs its
interactions with the entire causal prefix. This leaves a fun-
damental gap, i.e.,interaction-selection gap, in selective re-
computation: prevailing methods do not jointly address task
relevance and pairwise selection.
Beyond this gap, token-level selective recomputation ex-
hibits two additional limitations. Firstly, retrieved chunks
typically contain coherent spans of context, whereas token-
level selection probably chooses isolated positions across
the context without preserving their semantic information.
This can leave task-relevant context only partially repaired
and, consequently, degrade the quality of the model’s output,
calledsemantic fragmentation. In our HotpotQA analysis
(§2.3.1), repairing the complete supporting context raises
F1 from 19.7 to 34.7, 10.4 points higher than token-level re-
computation at a comparable recomputation ratio. These
results show that effective repair requires preserving seman-
tically coherent context rather than simply increasing the
recomputation ratio.
Secondly, content at positions not selected for recompu-
tation can distract the model during inference. We refer to
this failure asdistractor leakage. In our HotpotQA analysis,
28.7% of questions produce incorrect answers that match con-
tent outside the recomputed positions. Recomputing these
distractor positions substantially reduces such incorrect an-
swers, indicating that content reused without recomputation
1
arXiv:2612.01288v1  [cs.LG]  1 Dec 2026

Chen et al.
contributes substantially to these failures. However, directly
targeting distractors is not a practical solution: they are dif-
ficult to identify before inference.
To address the interaction-selection gap and the two limi-
tations above, our analysis yields three insights for effective
cache repair. First, tokens within the same chunk exhibit
consistent cross-chunk attention patterns, while interaction
strength varies across chunk pairs, making chunk pairs a
natural repair granularity that preserves coherent semantic
context (§3.2). Second, entity structure provides a lightweight
semantic signal for identifying task-relevant cross-chunk re-
lations: query entities help locate relevant chunks, while
shared entities connect them to related chunks (§3.3). Third,
we find that isolated prefill assigns greater relative attention
weight to within-chunk content than full-prompt prefill, and
this difference varies systematically with chunk position. The
chunk-to-prefix length ratio tracks this position-dependent
pattern, providing a lightweight signal for mitigating distrac-
tor leakage (§3.4).
Building on these insights, we designCARVE, a RAG KV-
cache reuse system that repairs task-relevant cross-chunk
interactions at the chunk-pair granularity. CARVE leverages
Entity- Linked Plannerwhich combines an offline entity–
chunk graph and a query-conditioned planner at request
time, to identify chunk pairs for repair. Repairing at the
chunk-pair granularity preserves coherent context within
each chunk. For content whose KV cache is reused with-
out recomputation, CARVE appliesPosition-Aware KV Scal-
ing, which scales the reused VALUE vectors in KV cache
according to the chunk-to-prefix length ratio to reduce resid-
ual distractor influence. Finally, CARVE reduces runtime
overhead via chunk reordering and pipelines. The former
minimizes downstream FFN recomputation, and the latter
overlaps request preparation and KV-cache transfer with
GPU execution.
We implement CARVE as a request-time prefill path in
vLLM [ 11], with paged-cache writeback while leaving the
standard decode path unchanged. Unlike existing token-
level selective recomputation systems, CARVE explicitly
plans query-conditioned cross-chunk repair at the chunk-
pair granularity and mitigates distractor leakage without
additional recomputation.
In summary, this paper makes the following contributions:
•We characterize the limitations of token-level selective
recomputation for RAG cache reuse. Existing methods
do not explicitly determine which cross-chunk inter-
actions are relevant to the current task, and further
suffer from two failure modes:semantic fragmenta-
tion, which breaks coherent task-relevant context, and
distractor leakage, where content reused without re-
computation distracts generation.
•We proposeCross-Chunk Interaction Repairwith a
query-conditionedEntity-Linked Plannerto identifytask-relevant chunk pairs. CARVE then performs re-
pair at the chunk-pair granularity to preserve coher-
ent semantic context, addressingsemantic fragmenta-
tion.
•We introducePosition-Aware KV Scaling, which uses
the chunk-to-prefix length ratio as a lightweight posi-
tion-dependent signal to scale reused VALUE vectors
in KV cache. This mitigatesdistractor leakagewithout
additional recomputation.
•We develop an efficient runtime that combines chunk
reordering with two pipelining mechanisms to reduce
FFN recomputation and GPU idle time. Across 15 data-
set-model combinations, CARVE improves TTFT by
8.71–62.31×relative to full-prompt prefill while main-
taining competitive generation quality and lower la-
tency than existing cache-reuse methods.
2 Background & Motivation
2.1 RAG and KV-Cache Prefill
RAG enhances LLMs with domain-specific and external knowl-
edge by retrieving relevant text chunks from a knowledge
base and concatenating them with the user query as input
context [ 1]. However, the retrieved chunks substantially in-
crease the input length, introducing considerable overhead.
This overhead primarily arises duringprefill, when the
model processes the entire input prompt before autoregres-
sivedecodingbegins. Under causal self-attention, each token
attends only to itself and preceding tokens. The model stores
the resulting per-layer KEY ( 𝐾) and VALUE ( 𝑉) vectors as a
KV-Cache, which is reused during decoding to avoid recom-
puting previously processed tokens [ 12]. In RAG serving,
the enlarged input prompt increases the time required to
construct the KV cache during prefill, thereby prolonging
time-to-first-token (TTFT), the latency before the first output
token is generated.
2.2 KV-Cache Reuse in RAG Systems
To reduce TTFT in RAG systems,stitched-cache reuseap-
proaches [ 5,6] are implemented to process each knowledge-
base chunk in isolation and store its KV cache offline for
future requests.
At request time, the system stitches together the KV caches
of the retrieved chunks for decoding instead of prefilling
these chunks from scratch. However, isolated prefill omits
cross-chunk interactions, preventing the model from con-
necting related evidence across chunks and degrading gen-
eration quality.
A straightforward approach is to sparsely repair the miss-
ing cross-chunk interactions within a tolerable latency bud-
get.Selective recomputationuses runtime signals to select a
subset of token positions for recomputation while reusing the
cached KV states at the remaining positions. For instances,
2

CARVE: Efficient Cache-Fused RAG with Task-Aware Recomputation and KV-Scaling
How many more students does Class A have than Class B?RetrievedchunksClass A has 55 students.Class B has 25 students.Need cross-chunk interactionClass B has 25 students.Token-levelomittedCannotderivetheanswer✗recomputedContext-spanClass B has 25 students.55 –25 = 30 ✓recomputedQuestion
Figure 1.An example of semantic fragmentation in token-
level selective recomputation. Recomputing scattered token
positions can fragment a coherent semantic span and leave
task-relevant cross-chunk interaction incompletely repaired.
CacheBlend [ 8] selects the top- 𝑘positions based on the di-
vergence between reused and freshly recomputed 𝑉vectors
after an early-layer forward pass, while InfoFlow KV [ 9] uses
attention weights as the selection signal. ProphetKV [ 10] fur-
ther conditions token selection on the user query to prioritize
query-relevant positions. Despite using different selection
signals, these methods formulate cache repair astoken-level
selective recomputation. By recomputing only selected posi-
tions, they partially repair cross-chunk interactions while
reducing prefill latency relative to full-prompt prefill.
2.3 Limits of Token-Level Selective Recomputation
Effective selective recomputation should meet two require-
ments. First, the selected recomputation targets should cap-
ture content relevant to the current task; prior work shows
that token-level selection can miss such query-relevant con-
tent [ 10]. Second, repair should determine which cross-chunk
interactions are worth repairing. This decision is inherently
pairwise, whereas token-level selection is unary: recomput-
ing a selected token repairs its interactions with the entire
causal prefix, including interactions that may be irrelevant
to the current task. Prevailing token-level methods do not
jointly address task relevance and pairwise cross-chunk re-
pair (i.e., interaction-selection gap). Beyond this gap, we
observe two additional limitations of token-level selective
recomputation.
2.3.1 Semantic Fragmentation.Retrieved chunks are
typically formed by segmenting documents in the knowl-
edge base into contiguous passages and often exhibit se-
mantic coherence. Task-relevant information is therefore
frequently expressed through context spans across multiple
tokens rather than isolated token positions.
However, existing token-level selective recomputation
methods select isolated token positions without explicitly
Figure 2.Context span repair mitigates semantic fragmen-
tation and improves F1.
preserving the surrounding semantic context. Figure 1 illus-
trates this problem in a QA example that requires a cross-
chunk interaction. Token-level recomputation selects scat-
tered positions but omits “25 students”, resulting in an in-
complete repair of the relevant context and preventing the
model from deriving the answer. We refer to this failure as
semantic fragmentation.
To quantify semantic fragmentation, we analyze 300 Hot-
potQA questions using CacheBlend [ 8] with its default re-
computation ratio of 0.15, denoted asBase. HotpotQA pro-
vides sentence-level supporting-fact annotations, allowing
us to identify task-relevant context directly. For each ques-
tion, we take the annotated supporting sentence that appears
latest in the input sequence, since it can attend to the preced-
ing supporting evidence under causal attention. We define
the three-sentence span centered on this sentence as the
supporting context.
In 63 questions (21.0%),Baseselects more than 20% of the
supporting context tokens for recomputation but still pro-
duces an incorrect answer. For these cases, we additionally
recompute the entire supporting context, denoted asBase
+ Context. As a control, we rerun the original token-level
selection with a comparable recomputation ratio (Base + 3%).
Figure 2 shows thatBase + Contextimproves F1 from 19.7
to 34.7, whereasBase + 3%improves F1 only to 24.3. These
results show that effective repair depends not only on how
much is recomputed, but also on preserving semantically
coherent context, motivating a repair granularity aligned
with such context.
2.3.2 Distractor Leakage.Prior work has shown that ir-
relevant context can distract language models [ 13]. We ob-
serve a related issue in token-level selective recomputation:
positions not selected for recomputation can still affect infer-
ence. These positions continue to reuse KV cache from iso-
lated prefill and may steer the model toward irrelevant con-
tent. Figure 3 illustrates this problem. The retrieved chunks
contain two facts sufficient to answer the question: “Class A
has 55 students” and “Class B has 25 students”. Full-prompt
prefill captures the required cross-chunk interaction and
correctly answers “Class A has 30 more students”. Stitched-
cache reuse misses this interaction and fails to derive the
3

Chen et al.
Question How many more students does Class A have than Class B?ClassAhas55studentsChunk 1Class B has 25 studentsChunk 2Class B has 10 more students than class CChunk 3Full Prefill55 –25 = 30Full ReuseWe don‘t have the number of students in Class B. KV 1KV 2KV 3Selective RecomputeKV 3Fused KV 1 & 2Fused KV 1 & 2 & 310 more studentsRAGChunk1 & Chunk2No cross-chunk attentionMislead by ‘10 more students’ In Chunk3
Figure 3.An example of distractor leakage. Selective recom-
putation restores the task-relevant cross-chunk interaction,
but content without recomputation still steers generation
toward an incorrect answer.
Figure 4.Targeted recomputation reduces distractor-derived
incorrect output and improves F1. Bars show the remaining
incorrect outputs among 86 HotpotQA cases. Hatched re-
gions indicate outputs that shift to another distractor after
recomputation. The line shows F1, and gray bands mark
matched-budget comparisons.
correct answer. Selective recomputation successfully repairs
the interaction between the two supporting facts, yet the
model still produces the incorrect answer “10 more students.”
This answer exactly matches content in chunk 3, whose to-
kens are not selected for recomputation. We refer to such
answer-affecting content outside the recomputed positions
as adistractor, and its residual influence on generation as
distractor leakage.
To quantify this problem, we analyze the same 300 Hot-
potQA questions under theBaseconfiguration defined in
§2.3.1. In 86 cases (28.7%), the incorrect answer matches
a phrase outside the recomputed positions; we treat this
matched phrase as thedistractor. To test whether its resid-
ual influence stems from reuse without recomputation, we
first recompute the distractor phrase, denotedBase + Phrase,and further expand recomputation to its surrounding three-
sentence context (Base + Context), following the context
definition in §2.3.1. As controls, we evaluate the original
token-level selection at the recomputation ratios ofBase +
PhraseandBase + Context, respectively. This comparison
isolates the effect of recomputing distractor-related content
from that of simply increasing the recomputation ratio under
token-level selection.
Figure 4 shows that recomputing the identified distractors
substantially reduces their residual influence.Base + Phrase
reduces the number of requests reproducing the distractor-
derived answer ofBasefrom 86 to 48, a 44.2% reduction.
Base + Contextfurther reduces it to 36, a 58.1% reduction. In
contrast, the ratio-adjustedBasecontrols retain 80 and 62
such answers, respectively. BothBase + PhraseandBase +
Contextalso achieve substantially higher F1 than their ratio-
matched controls. These results indicate that the residual
influence of distractor content reused without recomputation
contributes substantially to the incorrect answers.
However, targeted recomputation is not a practical solu-
tion to distractor leakage. The hatched regions in Figure 4
show that some requests shift to answers associated with
a different distractor after the original one is recomputed.
Moreover, identifying which non-recomputed content will
become a distractor during inference is difficult. Effective mit-
igation therefore calls for a lightweight mechanism that lim-
its the residual influence of non-recomputed content without
explicitly locating distractors or expanding recomputation.
2.3.3 Design Challenges.Together, the need to explicitly
identify query-relevant cross-chunk interactions and the two
limitations above lead to three design challenges for effec-
tive cache repair:(1) Repair granularity:how to preserve
coherent semantic context during repair?(2) Interaction
selection:how to identify cross-chunk interactions worth
repairing for the current query?(3) Leakage mitigation:
how to limit the residual influence of distractors without
excessive recomputation?
Because cache reuse is ultimately intended to reduce pre-
fill latency, addressing these challenges must also preserve
its efficiency advantage, making low-overhead execution a
system-level requirement.
3 Insights of Cross-Chunk Cache Repair
This section presents three empirical analyses that address
the design challenges: cross-chunk attention patterns for re-
pair granularity, semantic relations for interaction selection,
and isolated-prefill bias for lightweight distractor mitigation.
3.1 Attention Metrics
To characterize how attention changes between full-prompt
prefill and isolated prefill, we defineattention mass, which
aggregates token-level attention weights over a specified
token region.
4

CARVE: Efficient Cache-Fused RAG with Task-Aware Recomputation and KV-Scaling
(a)Token-to-chunk normalized mass.
 (b)Chunk-to-chunk normalized mass.
Figure 5.Attention-mass patterns under full-prompt prefill for the top-10 retrieved chunks of Mistral-7B on HotpotQA. Red
lines mark chunk boundaries. Tokens within a chunk exhibit similar attention profiles over preceding chunks, while interaction
strength varies across chunk pairs.
Setup.Let𝛼𝑖𝑗denote the post-softmax attention weight
from query token 𝑖to key token 𝑗after causal masking, withÍ
𝑗≤𝑖𝛼𝑖𝑗=1. Unless otherwise stated, we report last-layer
attention averaged across heads.
Attention mass.Let𝐴and𝐵denote token spans on the
query and key sides, respectively. For a query token 𝑖∈𝐴 ,
we define its attention mass assigned to 𝐵as𝑀𝑖,𝐵=Í
𝑗∈𝐵𝛼𝑖𝑗.
The attention mass from𝐴to𝐵is
𝑀𝐴,𝐵=∑︁
𝑖∈𝐴∑︁
𝑗∈𝐵𝛼𝑖𝑗.(1)
Because raw mass increases with span size, we also define
length-normalized variants:
e𝑀𝑖,𝐵=𝑀𝑖,𝐵
|𝐵|,e𝑀𝐴,𝐵=𝑀𝐴,𝐵
|𝐴||𝐵|.(2)
Self-mass ratio.For a token span 𝐴, we define itsself
massas𝑀𝐴,self=𝑀𝐴,𝐴and compare full-prompt and isolated
prefill using the ratio𝑅 𝐴=𝑀full
𝐴,self/𝑀iso
𝐴,self.
3.2 Chunk Pairs Form a Natural Repair Unit
Insight 1.Chunk pairs provide a natural repair granu-
larity by preserving coherent context within each chunk
while retaining the pair-specific structure of cross-chunk
interactions.
We instantiate the attention-mass metrics at the chunk
level. Let𝐶1,...,𝐶𝑁denote the retrieved chunks. For a token
𝑖∈𝐶𝑎and a preceding chunk 𝐶𝑏with𝑏<𝑎 , we write
e𝑀𝑖,𝑏:=e𝑀𝑖,𝐶𝑏ande𝑀𝑎,𝑏:=e𝑀𝐶𝑎,𝐶𝑏, denoting token-to-chunk
and chunk-to-chunk normalized attention mass, respectively.
Within-chunk consistency.Figure 5(a) shows the token-
to-chunk normalized attention mass e𝑀𝑖,𝑏. Tokens within
the same chunk exhibit similar attention distributions over
preceding chunks. For example, most tokens in Chunks 5
and 7 assign substantially more mass to Chunk 4 than totheir other predecessors. This consistency persists across200
HotpotQA questions, where the average cosine similarity
between each token’s attention-mass profile and its chunk
mean exceeds0 .95for nearly all chunks. Appendix A reports
the full distributions. This consistency supports representing
cross-chunk interactions at the chunk level rather than at
individual token positions.
Pair-specific cross-chunk structure.Figure 5(b) aggre-
gates the same attention mass at the chunk-pair level. The
preference of Chunks 5 and 7 for Chunk 4 remains visible
after aggregation, while interaction strength varies across
preceding chunks. We observe the same pairwise variation
across 200 HotpotQA questions (Appendix A). However,
token-level repair does not explicitly represent this pair-
specific structure: once a token is selected, its interactions
with the entire causal prefix are restored together. By con-
trast, chunk-pair repair provides a granularity aligned with
this pair-specific cross-chunk structure.
These observations establish chunk pairs as a natural re-
pair granularity: chunks provide coherent units for aggre-
gating token-level interactions, while pairwise organization
keeps interactions with different preceding chunks distinct.
3.3 Shared Entities Indicate Cross-Chunk Relations
Insight 2.Shared entities provide a lightweight signal
for question-relevant pair selection. Question entities help
identify task-relevant chunks, while shared entities link them
to related repair partners.
Insight 1 establishes chunk pairs as a natural repair unit,
but does not determine which pairs are relevant to the cur-
rent question. We therefore examine whether entity overlap
can provide a lightweight semantic signal for pair selection.
We evaluate entity overlap in two settings. First, we rank
retrieved chunks by their entity overlap with the question
and measure whether at least one annotated supporting
5

Chen et al.
Shared
EntityKV
Deviation
Methods0%50%100%Hit rateHit@1
Hit@3
(a)Query-to-chunk relation.
Shared
EntityAttention
Mass
Methods0%50%100%RecallRecall@1
Recall@3 (b)Chunk-to-chunk relation.
Figure 6.Entity overlap provides a lightweight signal for
identifying task-relevant chunks and their cross-chunk rela-
tions on 200 HotpotQA questions.
Figure 7.The self-mass ratio decreases with chunk posi-
tion, and the chunk-to-prefix length ratio follows the same
position-dependent trend.
chunk appears in the top- 𝑘. Compared with KV deviation, a
model-internal signal for selecting recomputation positions,
entity overlap achieves 79.5% Hit@1 and 92.5% Hit@3 across
200 HotpotQA questions (Figure 6a). Second, given one anno-
tated supporting chunk, we rank remaining chunks by their
entity overlap with it and measure whether the other support-
ing chunk appears in the top- 𝑘. Entity overlap reaches 43.3%
Recall@1 and 76.8% Recall@3, substantially outperforming
cross-chunk attention mass (Figure 6b). These results show
that entity overlap captures both question relevance and
semantic relations across task-relevant chunks.
3.4 Isolated-Prefill Bias Is Position-Dependent
Insight 3.The chunk-to-prefix length ratio provides a
lightweight structural signal for the position-dependent mis-
match in within-chunk attention between isolated and full-
prompt prefill.
Under isolated prefill, attention at each position is nor-
malized only over its chunk-local causal context, whereas
full-prompt prefill additionally includes preceding chunks.
As the prefix grows, full-prompt prefill can allocate more
attention mass to preceding chunks, leaving less within the
current chunk. Since post-softmax attention weights directly
scale value vectors, isolated prefill assigns greater aggregate
weight to the value vectors at positions within the current
chunk. When this KV cache is reused without recomputation,irrelevant content within the chunk can retain disproportion-
ate influence and act as the distractors observed in §2.3.2.
To quantify this effect, for each retrieved chunk 𝐶𝑎, we
compute its Layer-0 self-mass ratio 𝑅𝑎:=𝑅𝐶𝑎. We use Layer 0
to isolate the effect of the missing prefix before deeper layers
further mix contextual information. 𝑅𝑎captures how the ag-
gregate attention weight assigned within the current chunk
changes between full-prompt and isolated prefill.
Figure 7 shows that 𝑅𝑎decreases as the causal prefix grows,
with a sharp drop for early chunks followed by a more grad-
ual decline. To capture this trend, we use thechunk-to-prefix
length ratio, 𝜌𝑎=|𝐶𝑎|/Í
𝑏≤𝑎|𝐶𝑏|, which measures the cur-
rent chunk’s relative size within its causal context. As shown
by the orange curve, 𝜌𝑎exhibits a similar position-dependent
shape. Since it depends only on chunk lengths, 𝜌𝑎provides
a lightweight signal for mitigating the bias introduced by
isolated prefill.
4 System Design
Building on the observations in Section 3, we present CARVE,
a RAG KV-cache reuse system for Query-conditioned cross-
chunk repair. As shown in Fig. 8, CARVE combines anEntity-
Linked Plannerto identify repair targets,Position-Aware KV
Scalingto mitigate distractor leakage,Runtime Optimizations
for efficient execution, andCross-Chunk Interaction Repair
for chunk-pair repair. The workflow is divided into offline
preparation and online processing.
Offline preparation.CARVE prefills each chunk in iso-
lation and stores its KV cache, following the standard work-
flow of RAG KV-reuse methods [ 6,8]. It also constructs an
entity–chunk graph over the knowledge base, linking chunks
through their shared entities. Both the KV caches and the
entity-chunk graph are constructed before any requests ar-
rive and updated as the knowledge base changes.
Online processing.When a request arrives, CARVE takes
the user query and its retrieved chunks as input. TheEntity-
Linked Planner(Section 4.1) combines query entities extracted
from the user query with the offline entity–chunk graph to
generate a repair plan over task-relevant chunk pairs. In par-
allel,Position-Aware KV Scaling(Section 4.2) derives position-
dependent scaling factors and applies them to reused value
vectors. CARVE then applies chunk reordering and pipelin-
ing to reduce repair overhead, whileCross-Chunk Interaction
Repairuses the repair plan and scaled value vectors to re-
store the selected cross-chunk interactions during prefill.
The resulting KV cache is used for subsequent decoding.
4.1 Entity-Linked Planner
For each request, the Entity-Linked Planner identifies chunk
pairs whose cross-chunk interactions should be repaired dur-
ing prefill. It combines query entities and retrieval relevance
6

CARVE: Efficient Cache-Fused RAG with Task-Aware Recomputation and KV-Scaling
§4.4Chunk Reorder and PipeliningQuery
DocumentsCollectionRetrieved ChunksQueryEntities...RAGEntity-Chunk GraphPrecomputed KV cache...Position-AwareKV-ScalingSemantic-Aware Cache Repair
OfflinePreparationOnlineProcessEntity-Linked Planner§4.1Entity-Linked PlannerStep 1:Query-ConditionedChunkActivationStep 2: Entity-LinkedPair Selection§4.2Position-Aware KV-Scaling123456predecessorscurrent1234560.500.330.200.17𝜌=100.25length ratioRepairPlanQuery Entities§4.3Cross-Chunk Interaction RepairQScaled-VK×AttentionMatrix
V×𝝆...chunks..................245Chunk ReorderPipelinedExecution123465123465
Figure 8.CARVE Overview.
with an entity–chunk graph constructed offline, without
relying on runtime model-internal signals for pair selection.
Entity-Chunk Graph.To capture entity-level semantics,
CARVE constructs anentity–chunk graphoffline over the
knowledge base. Entities are extracted from chunks and dedu-
plicated across the knowledge base, forming a bipartite graph
of chunk and entity nodes, where an edge indicates that an
entity appears in a chunk. The resulting graph provides the
entity-level structure for query-conditioned planning at re-
quest time.
Query-conditioned planning.At request time, the plan-
ner generates a budget-constrained repair plan that targets
cross-chunk interactions relevant to the current query. It first
selects anactivation setof retrieved chunks aligned with the
query, and then uses entity links from each activated chunk
to score candidate chunk pairs and select a repair plan under
a global budget.
Step 1: Query-conditioned Chunk Activation.The plan-
ner first selects a small set of retrieved chunks that are rele-
vant to the query, which serve as the activation set for subse-
quent linked expansion. At request time, the planner extracts
the query entity set 𝐸(𝑞) and measures query-entity cover-
age for each retrieved chunk. Let Cretdenote the chunks
returned by the retriever. For each 𝑐∈Cret , the planner
computes sim𝐸(𝑞,𝑐) , where sim𝐸(𝑥,𝑦) denotes the inverse
document frequency (IDF)-weighted cosine similarity be-
tween the entity sets of 𝑥and𝑦. The planner then combines
this similarity with normalized retrieval relevance:
𝐴(𝑐)=𝜆sim 𝐸(𝑞,𝑐)+(1−𝜆)𝑅(𝑐).(3)
where𝜆controls their relative contribution. The top 𝑘act
chunks under𝐴(𝑐)form the activation setC act.
Step 2: Entity-Linked Pair Selection.For each activated
chunk𝑐𝑎∈C act, the planner independently constructs an
entity activation profile and uses it to score candidate chunk
pairs. assigns each entity 𝑒a base score: 𝐷𝑐𝑎(𝑒)=IDF(𝑒) if𝑒∈𝐸(𝑐𝑎), and0otherwise. The planner then scores enti-
ties outside 𝑐𝑎at the chunk level. For each retrieved chunk
𝑐𝑢≠𝑐𝑎, all entities in 𝐸(𝑐𝑢)receive a common link score de-
termined by the chunk’s relevance to both 𝑐𝑎and the query:
𝐿(𝑐𝑎,𝑐𝑢)=sim𝐸(𝑐𝑎,𝑐𝑢)sim𝐸(𝑞,𝑐𝑢).(4)
This score is high only when 𝑐𝑢is related both to the acti-
vated chunk and to the query. The final activation score of
each entity is the maximum of its base score and the link
scores assigned through all chunks containing that entity.
We denote this final activation score by𝐻 𝑐𝑎(𝑒).
For each candidate chunk 𝑐𝑐, the planner aggregates the
activation scores of its entities to quantify its entity-level
link to𝑐𝑎. It then incorporates the candidate’s normalized
retrieval relevance to obtain the final pair score:
𝐵(𝑐𝑎,𝑐𝑐)=1
|𝐸(𝑐𝑐)|∑︁
𝑒∈𝐸(𝑐 𝑐)𝐻𝑐𝑎(𝑒),
𝑆(𝑐𝑎,𝑐𝑐)=𝐵(𝑐𝑎,𝑐𝑐)𝑅(𝑐𝑐).(5)
The planner computes these scores independently for each
activated chunk and selects the globally highest-scoring pairs
under a repair budget𝑏to form the repair plan.
4.2 Position-Aware KV-Scaling
Content reused without recomputation retains the KV cache
produced by isolated prefill and can contribute to distractor
leakage. As discussed in Section 3.4, the mismatch in within-
chunk value weighting between isolated and full-prompt
prefill follows a position-dependent pattern.Position-Aware
KV Scalinguses the chunk-to-prefix length ratio to scale
reused value vectors and mitigate this residual influence.
Chunk-level Scaling.CARVE uses the chunk-to-prefix
length ratio 𝜌𝑖defined in Section 3.4 as the base scaling factor
for chunk𝐶𝑖. CARVE leaves both endpoints of each selected
repair pair unscaled and appliesPosition-Aware KV Scaling
only to the remaining reused chunks. For each position 𝑗∈𝐶𝑖
in a scaled chunk, CARVE scales its value vector as 𝑣′
𝑗=
7

Chen et al.
𝜌𝑖𝑣𝑗. Because𝜌𝑖depends only on chunk lengths, this scaling
introduces negligible computation overhead.
CARVE scales only 𝑉while leaving 𝐾unchanged, since
scaling𝐾would alter the attention logits and hence the
attention distribution, whereas scaling 𝑉directly adjusts the
contribution of reused content after attention weights are
determined.
Confidence-aware relaxation.Position-aware scaling
can suppress useful information when the repair plan misses
task-relevant interactions. CARVE therefore modulates the
base scaling factor using the confidence of the chunk activa-
tion decision. When the activated chunk is clearly separated
from the remaining chunks, CARVE retains 𝑠PA
𝑖; when confi-
dence is low, it moves the applied factor toward1, reducing
the attenuation of reused content. Appendix B gives the exact
modulation function.
4.3 Cross-Chunk Interaction Repair
Cross-Chunk Interaction Repaircombines the repair plan pro-
duced by theEntity-Linked Plannerwith the scaled value vec-
tors fromPosition-Aware KV Scaling. During prefill, CARVE
executes the chunk-pair repair plan while reusing the cached
KV states of the remaining chunks. For any chunk order
in the prompt, each selected chunk pair induces a causal
source-target relation, with the preceding chunk serving as
the source and the later chunk as the repair target. Selected
pairs that share the same target are merged into a visibility
setV𝑖. For each repair target 𝐶𝑖, CARVE recomputes the en-
tire chunk. Each position in 𝐶𝑖attends causally to preceding
positions within 𝐶𝑖, as well as to the KV states of the selected
source chunks inV𝑖. This preserves the target’s intra-chunk
attention while restoring the planned cross-chunk interac-
tions at the chunk-pair granularity identified in Section 3.2.
CARVE uses the scaled 𝑉vectors from Section 4.2 for the
remaining reused chunks, while both endpoints of selected
repair pairs remain unscaled. The user query is processed
in the same prefill pass and attends to the KV states of all
retrieved chunks, including both repaired and reused states.
The resulting KV cache is then used for decoding.
4.4 Chunk Reordering and Pipelining
The repair execution described above leaves two opportu-
nities to reduce TTFT: reducing the number of chunks that
require downstream recomputation, and overlapping request
preparation with GPU execution.
Reducing FFN Recomputation via Chunk Reorder-
ing.The FFN cost of a repair plan depends on the input
order of the chunks involved in its repair edges. For each re-
paired cross-chunk interaction, the preceding source chunk
provides cached 𝐾/𝑉 states, while the later target chunk
provides recomputed 𝑄vectors. The resulting target hidden
states must then pass through the FFN. Figure 9 illustrates
this effect for edges (1,2)and(1,3). Under the original order
Repair Plan123Recomputedratio: 2/3SkippedRecomputedratio: 1/3SkippedFFN50%FFNcompute123123QK321321QKAttention
Reordered chunksOriginal chunks321123No Recompute××==Figure 9.Chunk reordering reduces FFN recomputation. The
figure shows only repaired cross-chunk interactions. Intra-
chunk causal attention is omitted for clarity in the figure.
Tokenize(T)Plan(P)Batch 0 ComputeTPBatch 1 ComputeTPTPReq 1-5Req 6Req 7Req 8Req 6-8DispatchArrivaltime
Figure 10.Preparation–execution pipelining overlaps re-
quest preparation with GPU computation.
(1,2,3), Chunks 2 and 3 become repair targets and therefore
require FFN recomputation. Because the repair plan does not
prescribe a fixed chunk order, CARVE can reorder chunks
to reduce the number of repair targets. After reordering the
chunks as(3,2,1), Chunk 1 becomes the shared target of
both edges, so only Chunk 1 requires downstream FFN re-
computation. For equal-length chunks, this reduces the FFN
recomputation ratio from2/3to1/3.
CARVE implements this optimization with a simple re-
ordering rule. For each activated chunk, it identifies its latest
repair partner in the input order and, if that partner appears
later, swaps the two chunks. This places the activated chunk
after its repair partners, allowing multiple repair edges to
share it as the target and thereby reducing downstream FFN
recomputation.
Layer-Level Load–Compute Pipeline.To avoid reserv-
ing GPU memory for the full corpus of cached chunks, CARVE
stores the KV caches produced by offline isolated prefill in
CPU memory and transfers the required cache on demand.
Therefore, KV-cache transfer can become part of the critical
path of model execution. CARVE pipelines this transfer at
layer granularity: while the GPU computes layer 𝑖, a separate
CUDA copy stream loads the KV cache required by layer
𝑖+1. This overlap hides much of the CPU-to-GPU transfer
latency behind model computation and avoids staging all
layers’ KV caches on the GPU simultaneously, reducing both
transfer stalls and temporary GPU memory usage.
Preparation–Execution Pipeline.Request preparation
can leave the GPU idle between consecutive batches. CARVE
overlaps CPU-side preparation, including the dominant costs
of tokenization and planning, with GPU execution by asyn-
chronously preparing incoming requests while the current
batch is running, as shown in Figure 10. When the GPU
8

CARVE: Efficient Cache-Fused RAG with Task-Aware Recomputation and KV-Scaling
becomes available, CARVE dispatches up to the maximum
batch size from requests whose preparation has completed.
This readiness-driven batching reduces inter-batch GPU idle
time and improves throughput under sustained load.
5 Implementation
Prototype.We implement CARVE in Python on top of
vLLM 0.8.5 and PyTorch 2.6 using the xFormers attention
backend. The prototype comprises approximately 5.5K lines
of code, including about 1.4K lines of modifications to vLLM.
CARVE extends vLLM’s prefill path with repair-plan exe-
cution, position-aware value scaling, visibility-constrained
attention, and selective recomputation, while retaining its
paged KV-cache management and native decode path. We
use spaCy 3.8.14 with en_core_web_sm 3.8.0 for named-
entity recognition.
Selective and batched repair prefill.CARVE introduces
request-scoped execution metadata and threads it through
vLLM’s serving stack from the request API to the model
and attention backend. The metadata records chunk ranges,
target-specific visibility sets, gather indices, and value-scaling
spans in the final prompt order. Before entering the Trans-
former layers, CARVE gathers the hidden-state spans cor-
responding to repair targets and the question for online
computation.
To support heterogeneous repair plans within a batch,
CARVE represents each repair target as a variable-length
attention subproblem. At each attention layer, it gathers the
reused KV states from the source spans in the target’s vis-
ibility set and combines them with the target query span.
CARVE packs subproblems across targets and requests and
uses a block-diagonal causal attention mask to preserve
target-specific visibility during batched execution. The ques-
tion span is processed in the same prefill and attends to
all retrieved-chunk KV states, including both repaired and
reused ones.
KV loading and scaling.Offline-prefilled KV caches are
stored per layer in pinned CPU memory and loaded on de-
mand. CARVE uses a dedicated CUDA copy stream and
double-buffered staging to pipeline layer-wise KV transfer
with GPU computation. Before attention, CARVE applies the
precomputed position-aware scaling factors in place to the
corresponding reused𝑉spans.
Positioning and cache write-back.CARVE stores offline-
prefilled keys before rotary position embeddings (RoPE) are
applied, allowing reused chunks to be repositioned after
chunk reordering. During prefill, reused and freshly pro-
jected keys are rotated using their final absolute prompt
positions. Once all keys are aligned to the final prompt lay-
out, CARVE reconstructs the complete request KV sequence
by combining the repaired target-chunk KV states, reused
KV states of the remaining retrieved chunks, with 𝑉-scalingapplied where needed, and the online-computed question KV
states. The assembled sequence is then written to vLLM’s
paged KV cache according to the request’s slot mapping.
Subsequent decoding proceeds through vLLM’s unmodified
decode path.
6 Evaluation
6.1 Experimental Setup
Models and hardware.We evaluate CARVE on five open-
source LLMs: Mistral-7B-Instruct [ 14], Llama-8B-Instruct [ 15],
Qwen2.5-7B/32B/72B-Instruct [ 16]. Qwen2.5-32B-Instruct
and Qwen2.5-72B-Instruct use 4-bit AWQ weight-only quan-
tization [ 17]. All experiments run on vLLM 0.8.5 [ 11] with a
single NVIDIA A800 80 GB GPU.
Datasets and retrieval.We evaluate CARVE on two
multi-hop QA tasks, HotpotQA [ 18] and 2WikiMQA [ 19],
open-domain QA benchmark TriviaQA [ 20], using 200 test
questions from each dataset. For every method, Qwen3-
Embedding-0.6B [ 21] retrieves the same top-10 chunks, and
all methods use the same prompt format, decoding parame-
ters, and reusable chunk caches.
Baselines and configurations.We compare CARVE against
full-prompt prefill, which recomputes the complete RAG
prompt;stitched-cache reuse, which directly concatenates
chunk KV caches produced by isolated prefill; andCacheBlend,
a representative token-level selective-recomputation method.
To isolate algorithmic differences, all methods run in the
same vLLM runtime and use the same batching infrastruc-
ture. All KV-reuse methods additionally share the same op-
timized KV storage and layer-wise load–compute pipeline
used by CARVE. Our CacheBlend implementation preserves
its token-selection and recomputation policy. We evaluate
CacheBlend at its default recomputation ratio of 0.15 and
at 0.10, which approximately matches CARVE’s average re-
computation ratio. Unless otherwise specified, CARVE uses
one activated chunk and a repair budget of two chunk pairs;
the same configuration is used across datasets and models.
Metrics.We report question-answering F1 [ 22] for gen-
eration quality and time-to-first-token (TTFT) for serving
latency. TTFT is measured from request submission to the
generation of the first output token. Additional details on
chunk construction, cache collection, and method hyperpa-
rameters are provided in Appendix C.
6.2 Overall Improvement
Figure 11 compares CARVE with stitched-cache reuse, full-
prompt prefill, and CacheBlend across 15 dataset–model
settings. Compared with CacheBlend-0.10, CARVE improves
F1 by 4.1 points on average, with a maximum gain of 11.2
points. Against CacheBlend’s default 0.15 recomputation
ratio, CARVE improves F1 by 2.8 points on average, with
a maximum gain of 8.0 points, while reducing TTFT by
9

Chen et al.
Figure 11.Quality–latency tradeoff across three datasets and five models. CARVE achieves higher answer quality than
token-level selective recomputation and substantially lower TTFT than full-prompt prefill.
2.9–66.2%. Compared with full-prompt prefill, CARVE re-
duces TTFT by 88.5–98.4%. Overall, CARVE achieves a better
quality–latency trade-off by directing recomputation toward
question-relevant cross-chunk interactions.
More effective recomputation selection.CacheBlend-
0.10 provides a controlled comparison of recomputation se-
lection. The quality gains are most pronounced on the two
multi-hop datasets, where answering a question often re-
quires integrating evidence across retrieved chunks. Com-
pared with CacheBlend-0.10, CARVE improves F1 by 6.8
points on HotpotQA and 3.5 points on 2WikiMQA, averaged
across the five models. The gains remain 4.6 and 2.6 points,
respectively, against CacheBlend-0.15 despite its higher re-
computation ratio.
These results are consistent with CARVE’s design: CARVE
identifies question-relevant chunk pairs and repairs their in-
teractions at chunk granularity, preserving coherent context
and reducing semantic fragmentation from token-level selec-
tion. Position-Aware KV Scaling further mitigates distractor
leakage from the remaining reused content. We isolate the
contribution of these mechanisms in Section 6.4.
Lower TTFT than full-prompt prefill.Full-prompt pre-
fill computes the complete RAG prompt and incurs substan-
tially higher latency. By reusing isolated-prefill KV caches
and repairing only selected chunk-pair interactions, CARVE
reduces TTFT by 88.5–98.4% across the 15 dataset–model
Preparation Batch wait Engine queue Execution
HQA WQA TQA0.000.050.100.15TTFT (s)(a)Qwen2.5-7B
HQA WQA TQA0.02.55.07.5TTFT (s) (b)Qwen2.5-32B
HQA WQA TQA081624TTFT (s) (c)Qwen2.5-72B
Figure 12.TTFT breakdown of CARVE.
settings. The latency advantage grows with model size. On
Qwen2.5-72B, for example, it reduces TTFT from 143.67 s to
15.26 s on HotpotQA, with similar reductions on 2WikiMQA
and TriviaQA. These results show that CARVE preserves
the latency advantage of KV-cache reuse while substantially
improving answer quality over stitched-cache reuse.
TTFT breakdown.Figure 12 breaks down CARVE’s TTFT
under the same request rate across three model sizes. CPU-
side preparation contributes only a small fraction of latency
and remains nearly unchanged as the model grows larger, in-
dicating that CARVE’s request preparation introduces little
overhead. In contrast, larger models increase GPU execu-
tion time even under the same repair configuration. The
longer per-batch service time reduces serving capacity, caus-
ing subsequent requests to spend more time waiting for GPU
10

CARVE: Efficient Cache-Fused RAG with Task-Aware Recomputation and KV-Scaling
15101520012TTFT (s)
Qwen2.5-7B
5075100
Qwen2.5-32B
2468100510
50150250
Qwen2.5-72B
124 1001530
Request Rate (req/s)TriviaQACARVE (ours) CacheBlend (0.10) Full-Prompt Prefill
Figure 13.CARVE sustains lower TTFT under increasing
request rates across different model sizes.
execution at the same arrival rate. Consequently, batch wait-
ing becomes the dominant component for Qwen2.5-32B and
Qwen2.5-72B. CARVE’s non-execution overhead remains
small, while TTFT at larger model sizes is primarily deter-
mined by model execution and the queueing it induces.
Lower TTFT under increasing request rates.Figure 13
compares CARVE with CacheBlend and full-prompt prefill
under different request rates on TriviaQA. CARVE maintains
lower TTFT than CacheBlend-0.10 across all three model
sizes, with the gap becoming more pronounced at higher
request rates. At the highest evaluated load, CARVE reduces
TTFT by up to 51.3% over CacheBlend. At higher request
rates, fuller batches improve GPU utilization and amortize
per-batch overhead, which partially offsets the additional
queueing and causes TTFT growth to flatten within the eval-
uated range. Detailed batch-size statistics are provided in
Appendix D.
6.3 Scalability Analysis
We evaluate CARVE’s scalability along two dimensions: re-
pair budget and serving workload. We first vary the repair
budget with and without chunk reordering, and then study
sensitivity to the number of retrieved chunks, chunk length,
and batch size.
Chunk reordering stabilizes repair latency.Figure 14
varies the repair budget 𝑏with and without chunk reorder-
ing. Both settings execute the same selected repair edges, but
the chunk order determines which chunks become the query-
side targets of those repairs. Without reordering, the original
chunk order can place different chunks on the query side
of different repair edges, requiring KV updates to multiple
target chunks. As 𝑏increases, this can improve answer qual-
ity, but rapidly increase TTFT. For example, on HotpotQA
with Qwen2.5-32B, increasing 𝑏from 1 to 8 raises F1 from
66.53 to 78.18, while TTFT increases from approximately 2 s
to 44 s.
Chunk reordering instead makes multiple repair edges
share a query-side chunk, reducing the number of target
chunks processed by downstream FFNs. This keeps TTFT
nearly insensitive to the repair budget; on the same setting,
0.2 0.3 0.4 3.00.450.500.55F1HotpotQA
Mistral-7B
2.22.5 8 16 44.00.650.700.75HotpotQA
Qwen2.5-32B
0.5 1.2 10.2
TTFT0.550.580.61F1TriviaQA
Mistral-7B
7.58.5 20 30 74.0
TTFT0.640.660.68TriviaQA
Qwen2.5-32BOrder
Reorder No ReorderOrder
Reorder No ReorderBudget
b=1 b=2 b=4 b=8Figure 14.Impact of repair budget and chunk reordering on
answer quality and TTFT.
CARVE (ours) Full-Prompt Prefill
357 1002468TTFT (s)
(a)Number of chunks
2565127681024010203040TTFT (s)
 (b)Chunk length
2468100481216TTFT (s)
 (c)Batch size
Figure 15.TTFT scaling with the number of chunks, chunk
length, and batch size.
TTFT remains within 2.28–2.44 s for 𝑏=1–8. The quality
benefit of additional edges, however, diminishes at larger bud-
gets: when many edges share the same target, they primarily
expand its visible prefix rather than introducing additional
repair targets. Consequently, small repair budgets provide a
favorable operating point, retaining comparable generation
quality while avoiding the rapidly increasing execution cost
of the original chunk order.
CARVE scales efficiently with larger workloads.Fig-
ure 15 varies the number of retrieved chunks, chunk length,
and batch size on Mistral-7B with TriviaQA. CARVE is largely
insensitive to the number of retrieved chunks: increasing the
retrieval count from 3 to 10 changes TTFT only from 0.19
to 0.23 s, whereas full-prompt prefill grows from 0.41 s to
7.58 s. CARVE’s TTFT also increases with chunk length, but
11

Chen et al.
Stitched-
CacheChunk
Recomp.+Position
AwareCARVE0.350.400.450.50F1Quality Improvement
(a)Quality improvement.
No Opt. +Reorder +L-C
PipelineCARVE0.70.80.91.01.1TTFT (s)TTFT Reduction
 (b)TTFT reduction.
Figure 16.Impact of cumulative system optimizations.
substantially more slowly than full-prompt prefill; at 1,024
tokens per chunk, CARVE remains 7.7×faster.
Increasing the batch size reveals a different scaling regime.
As batch size increases from 2 to 10, CARVE’s TTFT grows
moderately from 0.35 to 0.95 s and remains well below full-
prompt prefill, whose TTFT stays around 14–16 s. These
results show that CARVE’s latency advantage persists as
both retrieval context and batch size increase.
6.4 Ablation Study
We evaluate the contribution of CARVE’s repair mechanisms
and TTFT optimizations to generation quality and TTFT,
respectively. Additional experiments on the KV-scaling con-
figuration are provided in Appendix E.
Chunk-pair repair and Position-Aware KV Scaling
provide complementary gains.Figure 16a incrementally
enables the repair mechanisms of CARVE on HotpotQA with
Mistral-7B. Starting from stitched-cache reuse, chunk-pair re-
pair improves F1 from 38.11 to 40.35. Adding Position-Aware
KV-Scaling further increases F1 to 45.24, and confidence-
aware relaxation raises it to 48.47. Overall, the full configura-
tion improves F1 by 10.36 points over stitched-cache reuse.
These results are consistent with the roles of the individual
mechanisms. Chunk-pair repair preserves coherent context
by repairing selected cross-chunk interactions, mitigating
semantic fragmentation.Position-Aware KV Scalingmitigates
distractor leakage from the remaining reused content, while
confidence-aware relaxation avoids over-suppressing useful
cached information.
Runtime optimizations provide cumulative TTFT re-
ductions.Figure 16b incrementally enables CARVE’s TTFT
optimizations on HotpotQA with Mistral-7B. Chunk reorder-
ing reduces TTFT by 9.3% by reducing downstream FFN re-
computation. Layer-level load–compute pipeline provides a
further 10.9% reduction, and preparation–execution pipeline
reduces TTFT by another 13.3%. Together, the three opti-
mizations reduce TTFT from 1.085 s to 0.760 s, a 30.0% reduc-
tion. These results demonstrate the effectiveness of CARVE’s
TTFT optimizations.7 Related Work
RAG and prefix-cache reuse.RAG [ 1] augments genera-
tion with retrieved context, with prior work improving re-
trieval, query construction, and multi-hop reasoning [ 23,24].
CARVE instead focuses on the serving path after retrieval.
Existing serving systems reuse KV caches across requests
with shared prefixes: vLLM [ 11] provides paged KV-cache
management, SGLang [ 25] uses radix-based prefix matching,
and RAGCache [ 26] adds prefix-aware caching and schedul-
ing for RAG. Such reuse remains sensitive to retrieved-chunk
order, since an early prefix mismatch prevents reuse of sub-
sequent chunks.
Stitched-cache reuse and repair.PromptCache [ 5] and
TurboRAG [ 6] avoid prefix-order constraints through iso-
lated prefill and request-time cache stitching, but omit cross-
chunk interactions present under full-prompt prefill. CacheBlend [ 8]
partially restores these interactions by selecting token posi-
tions using early-layer KV deviation, while InfoFlow [ 9] uses
attention information under inference-consistent RoPE ge-
ometry. ProphetKV [ 10] further incorporates the user query
into token selection to prioritize query-relevant positions.
FusionRAG [ 27] precomputes interactions for frequently
co-occurring chunks and applies query-guided sparse atten-
tion online. These approaches improve stitched-cache reuse
through token-level selection or precomputed interaction
fusion.
Complementary context-reduction techniques.KV-cache
compression and eviction reduce memory or decoding cost
for long-context inference [ 28–33], while prompt compres-
sion reduces input length [ 34,35]. These techniques address
complementary efficiency dimensions and are orthogonal to
CARVE.
8 Conclusion
This paper presents CARVE, a KV-cache reuse system for effi-
cient RAG serving. We show that token-level selective recom-
putation is limited by semantic fragmentation and distrac-
tor leakage, and does not explicitly select the task-relevant
cross-chunk interactions to repair. CARVE addresses these
limitations by selecting task-relevant chunk pairs for repair
and applyingPosition-Aware KV Scalingto reduce the dis-
tracting influence of reused content. Across three datasets
and five models, CARVE improves F1 over CacheBlend by 4.1
points on average at a comparable recomputation ratio and
achieves an 8.71–62.31 ×TTFT speedup over full-prompt pre-
fill. These results show that chunk-pair repair can improve
the quality–latency trade-off of KV-cache reuse by restoring
task-relevant cross-chunk interactions while retaining its
serving efficiency.
12

CARVE: Efficient Cache-Fused RAG with Task-Aware Recomputation and KV-Scaling
References
[1]Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir
Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau
Yih, Tim Rocktäschel, et al .2020. Retrieval-augmented generation
for knowledge-intensive nlp tasks.Advances in neural information
processing systems33 (2020), 9459–9474.
[2]Yunfan Gao, Yun Xiong, Xinyu Gao, Kangxiang Jia, Jinliu Pan, Yuxi Bi,
Yi Dai, Jiawei Sun, Meng Wang, and Haofen Wang. 2023. Retrieval-
Augmented Generation for Large Language Models: A Survey.arXiv
preprint arXiv:2312.10997(2023).
[3]Michael Shen, Muhammad Umar, Kiwan Maeng, G Edward Suh,
and Udit Gupta. 2024. Towards understanding systems trade-offs
in retrieval-augmented generation model inference.arXiv preprint
arXiv:2412.11854(2024).
[4]Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xu-
anzhe Liu, Xin Jin, and Hao Zhang. 2024. DistServe: Disaggregating
Prefill and Decoding for Goodput-optimized Large Language Model
Serving. InProceedings of the 18th USENIX Symposium on Operating
Systems Design and Implementation (OSDI).
[5]In Gim, Guojun Chen, Seung-seob Lee, Nikhil Sarda, Anurag Khan-
delwal, and Lin Zhong. 2024. Prompt Cache: Modular Attention
Reuse for Low-Latency Inference. arXiv:2311.04934 [cs.CL]https:
//arxiv.org/abs/2311.04934
[6]Songshuo Lu, Hua Wang, Yutian Rong, Zhi Chen, and Yaohua Tang.
2024. TurboRAG: Accelerating Retrieval-Augmented Generation with
Precomputed KV Caches for Chunked Text. arXiv:2410.07590 [cs.CL]
https://arxiv.org/abs/2410.07590
[7]Junhao Hu, Wenrui Huang, Weidong Wang, Haoyang Wang,
Tiancheng Hu, Qin Zhang, Hao Feng, Xusheng Chen, Yizhou Shan,
and Tao Xie. 2024. EPIC: Efficient position-independent caching for
serving large language models.arXiv preprint arXiv:2410.15332(2024).
[8]Jiayi Yao, Hanchen Li, Yuhan Liu, Siddhant Ray, Yihua Cheng, Qizheng
Zhang, Kuntai Du, Shan Lu, and Junchen Jiang. 2025. CacheBlend:
Fast large language model serving for RAG with cached knowledge fu-
sion. InProceedings of the Twentieth European Conference on Computer
Systems (EuroSys). 94–109.
[9]Xin Teng, Canyu Zhang, Shaoyi Zheng, Danyang Zhuo, Tianyi Zhou,
and Shengjie Wang. 2025. InfoFlow KV: Information-Flow-Aware
KV Recomputation for Long Context.arXiv preprint arXiv:2510.10114
(2025).
[10] Shihao Wang, Jiahao Chen, Yanqi Pan, Hao Huang, Yichen Hao, Xi-
angyu Zou, Wen Xia, Wentao Zhang, Chongyang Qiu, and Pengfei
Wang. 2026. ProphetKV: User-Query-Driven Selective Recomputation
for Efficient KV Cache Reuse in Retrieval-Augmented Generation.
arXiv preprint arXiv:2602.02579(2026).
[11] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin
Zheng, Cody Hao Yu, Joseph Gonzalez, Hao Zhang, and Ion Stoica.
2023. Efficient memory management for large language model serv-
ing with pagedattention. InProceedings of the 29th Symposium on
Operating Systems Principles. 611–626.
[12] Reiner Pope, Sholto Douglas, Aakanksha Chowdhery, Jacob Devlin,
James Bradbury, Jonathan Heek, Kefan Xiao, Shivani Agrawal, and
Jeff Dean. 2023. Efficiently scaling transformer inference.Proceedings
of machine learning and systems5 (2023), 606–624.
[13] Freda Shi, Xinyun Chen, Kanishka Misra, Nathan Scales, David Dohan,
Ed Chi, Nathanael Schärli, and Denny Zhou. 2023. Large language
models can be easily distracted by irrelevant context. InProceedings
of the 40th International Conference on Machine Learning (ICML’23).
JMLR.org.
[14] Albert Q. Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bam-
ford, Devendra Singh Chaplot, Diego de las Casas, Florian Bressand,
Gianna Lengyel, Guillaume Lample, Lucile Saulnier, Lélio Renard
Lavaud, Marie-Anne Lachaux, Pierre Stock, Teven Le Scao, Thibaut
Lavril, Thomas Wang, Timothée Lacroix, and William El Sayed. 2023.Mistral 7B.arXiv preprint arXiv:2310.06825(2023).
[15] Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, Abhinav
Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil
Mathur, Alan Schelten, Alex Vaughan, Amy Yang, Angela Fan, et al .
2024. The Llama 3 Herd of Models.arXiv preprint arXiv:2407.21783
(2024).
[16] Qwen, An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo
Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu, Fei Huang, Haoran
Wei, Huan Lin, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang,
Jiaxi Yang, Junyang Lin, et al .2024. Qwen2.5 Technical Report.arXiv
preprint arXiv:2412.15115(2024).
[17] Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen,
Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, and
Song Han. 2024. AWQ: Activation-aware Weight Quantization for On-
Device LLM Compression and Acceleration. InProceedings of Machine
Learning and Systems, Vol. 6. 87–100.
[18] Zhilin Yang, Peng Qi, Saizheng Zhang, Yoshua Bengio, William W.
Cohen, Ruslan Salakhutdinov, and Christopher D. Manning. 2018.
HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question
Answering. InProceedings of the Conference on Empirical Methods in
Natural Language Processing (EMNLP).
[19] Xanh Ho, Anh-Khoa Duong Nguyen, Saku Sugawara, and Akiko
Aizawa. 2020. Constructing a multi-hop qa dataset for comprehensive
evaluation of reasoning steps. InProceedings of the 28th International
Conference on Computational Linguistics. 6609–6625.
[20] Mandar Joshi, Eunsol Choi, Daniel S. Weld, and Luke Zettlemoyer.
2017. TriviaQA: A Large Scale Distantly Supervised Challenge Dataset
for Reading Comprehension. InProceedings of the 55th Annual Meeting
of the Association for Computational Linguistics (ACL).
[21] Yanzhao Zhang, Mingxin Li, Dingkun Long, Xin Zhang, Huan Lin,
Baosong Yang, Pengjun Xie, An Yang, Dayiheng Liu, Junyang Lin,
Fei Huang, and Jingren Zhou. 2025. Qwen3 Embedding: Advancing
Text Embedding and Reranking Through Foundation Models.arXiv
preprint arXiv:2506.05176(2025).
[22] Pranav Rajpurkar, Jian Zhang, Konstantin Lopyrev, and Percy Liang.
2016. SQuAD: 100,000+ Questions for Machine Comprehension of
Text. InProceedings of the 2016 Conference on Empirical Methods in
Natural Language Processing. 2383–2392.
[23] Yuning Mao, Pengcheng He, Xiaodong Liu, Yelong Shen, Jianfeng Gao,
Jiawei Han, and Weizhu Chen. 2020. Generation-augmented retrieval
for open-domain question answering.arXiv preprint arXiv:2009.08553
(2020).
[24] Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot, and Ashish
Sabharwal. 2022. Musique: Multihop questions via single-hop ques-
tion composition.Transactions of the Association for Computational
Linguistics10 (2022), 539–554.
[25] Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Jeff Huang, Chuyue
Sun, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E
Gonzalez, et al .2023. Efficiently programming large language models
using sglang.arXiv preprint arXiv:2312.07104(2023).
[26] Chao Jin, Zili Zhang, Xuanlin Jiang, Fangyue Liu, Xin Liu, Xuanzhe Liu,
and Xin Jin. 2024. Ragcache: Efficient knowledge caching for retrieval-
augmented generation.arXiv preprint arXiv:2404.12457(2024).
[27] Jiahao Wang, Weiyu Xie, Mingxing Zhang, Boxing Zhang, Jianwei
Dong, Yuening Zhu, Chen Lin, Jinqi Tang, Yaochen Han, Zhiyuan Ai,
Xianglin Chen, Yongwei Wu, and Congfeng Jiang. 2026. From Prefix
Cache to Fusion RAG Cache: Accelerating LLM Inference in Retrieval-
Augmented Generation.Proceedings of the ACM on Management of
Data (SIGMOD)4, 1, Article 41 (2026).
[28] Zhenyu Zhang, Ying Sheng, Tianyi Zhou, Tianlong Chen, Lianmin
Zheng, Ruisi Cai, Zhao Song, Yuandong Tian, Christopher Re, Clark
Barrett, et al .2023. H2o: Heavy-hitter oracle for efficient generative
inference of large language models.Advances in Neural Information
Processing Systems36 (2023), 34661–34710.
13

Chen et al.
[29] Zichang Liu, Aditya Desai, Fangshuo Liao, Weitao Wang, Victor Xie,
Zhaozhuo Xu, Anastasios Kyrillidis, and Anshumali Shrivastava. 2023.
Scissorhands: Exploiting the persistence of importance hypothesis
for LLM KV cache compression at test time.Advances in Neural
Information Processing Systems36 (2023).
[30] Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, and Mike
Lewis. 2023. Efficient streaming language models with attention sinks.
arXiv preprint arXiv:2309.17453(2023).
[31] Zefan Cai, Yichi Zhang, Bofei Gao, Yuliang Liu, Tianyu Li, Tianyu Liu,
Keming Lu, Wayne Xiong, Yansong Dong, Junyang Hu, et al .2024.
PyramidKV: Dynamic KV cache compression based on pyramidal
information funneling.arXiv preprint arXiv:2406.02069(2024).
[32] Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen Zhong, Zhaozhuo Xu,
Vladimir Braverman, Beidi Chen, and Xia Hu. 2024. KIVI: A tuning-
free asymmetric 2bit quantization for KV cache.arXiv preprint
arXiv:2402.02750(2024).
[33] Coleman Hooper, Sehoon Kim, Hiva Mohammadzadeh, Michael W
Mahoney, Yakun Sophia Shao, Kurt Keutzer, and Amir Gholami. 2024.
KVQuant: Towards 10 million context length LLM inference with KV
cache quantization.arXiv preprint arXiv:2401.18079(2024).
[34] Huiqiang Jiang, Qianhui Wu, Chin-Yew Lin, Yuqing Yang, and Lili Qiu.
2023. LLMLingua: Compressing prompts for accelerated inference of
large language models.arXiv preprint arXiv:2310.05736(2023).
[35] Huiqiang Jiang, Qianhui Wu, Xufang Luo, Dongsheng Li, Chin-Yew
Lin, Yuqing Yang, and Lili Qiu. 2024. LongLLMLingua: Accelerating
and Enhancing LLMs in Long Context Scenarios via Prompt Compres-
sion. InProceedings of the 62nd Annual Meeting of the Association for
Computational Linguistics (Volume 1: Long Papers). 1658–1677.
14

CARVE: Efficient Cache-Fused RAG with Task-Aware Recomputation and KV-Scaling
A Quantitative Analysis of Repair
Granularity
A.1 Within-chunk consistency
For each token 𝑖in query chunk 𝐶𝑎, we define its normalized
attention-mass profile over preceding chunks as
em𝑖=[e𝑀𝑖,1,...,e𝑀𝑖,𝑎−1].(6)
We then use the mean profile within the chunk as the refer-
ence:
m𝑎=1
|𝐶𝑎|∑︁
𝑖∈𝐶 𝑎em𝑖.(7)
Thetoken-consistency scoreof chunk 𝐶𝑎is defined as the
average cosine similarity between each token’s profile and
the chunk mean:
𝑆𝑎=1
|𝐶𝑎|∑︁
𝑖∈𝐶 𝑎cos(em𝑖,m𝑎).(8)
Figure 18 shows that the token-consistency score exceeds
0.95for nearly all chunks, indicating highly consistent attention-
mass patterns within each chunk.
A.2 Across-pair variation
For each chunk 𝐶𝑎, we examine the aggregated attention
masse𝑀𝑎,𝑏over all preceding chunks 𝐶𝑏,𝑏<𝑎 , and compute
the ratio between its maximum and mean values. Figure 17
shows that this ratio generally increases as more preceding
chunks become visible, indicating increasingly non-uniform
attention allocation across chunk pairs. This variation sup-
ports representing cross-chunk interactions at the chunk-
pair granularity.
B Confidence-Aware Relaxation
Position-aware scaling may suppress useful reused informa-
tion when the repair plan misses task-relevant interactions.
CARVE therefore relaxes the base scaling factor when the
activation decision is uncertain. In our default configuration,
CARVE activates one anchor chunk. Let 𝑐★=arg max 𝑐𝐴(𝑐)
denote this chunk, where 𝐴(𝑐) is the activation score defined
in §4.1. We measure its prominence relative to the remaining
chunks as
𝑃=𝐴(𝑐★)−mean𝑐≠𝑐★𝐴(𝑐)
std𝑐≠𝑐★𝐴(𝑐)+𝜖.(9)
A larger𝑃indicates that the activated chunk is more clearly
separated from the remaining chunks.
We map the prominence score to a confidence coefficient
𝛽(𝑃;𝜏)= 
0, 𝑃≤0,
𝑃/𝜏,0<𝑃<𝜏,
1, 𝑃≥𝜏.(10)
Let𝑠PA
𝑖denote the base position-aware scaling factor for
chunk𝐶𝑖. The applied factor is
𝛼𝑖=max
𝑠PA
𝑖,𝛽(𝑃;𝜏)𝑠PA
𝑖+(1−𝛽(𝑃;𝜏))𝛼max
.(11)
Figure 17.Distribution of cross-chunk normalized mass
across 200 HotpotQA questions. The y-axis reports the ratio
between the maximum and mean normalized mass assigned
to its preceding chunks. The dashed line indicates a uniform
distribution.
Figure 18.Within-chunk token consistency. Each violin
shows the distribution of the mean within-chunk token sim-
ilarity for each source chunk index over 200 HotpotQA sam-
ples.
Thus, high-confidence activation preserves the position-aware
factor, whereas lower confidence moves the applied factor
toward𝛼maxand reduces the attenuation of reused content.
In the default confidence-aware configuration, we set𝜏=3
and𝛼 max=1.0.
C Detailed Experimental Configuration
This section provides additional experimental details omitted
from §6.1, including chunk construction, cache collection,
and method hyperparameters.
Chunk construction.For HotpotQA and 2WikiMQA, we
preserve the context units provided by the datasets and treat
each unit as one reusable chunk, with a maximum chunk
length of 1,024 tokens. The resulting mean chunk lengths are
133.4 tokens for HotpotQA and 109.8 tokens for 2WikiMQA.
For TriviaQA, we split retrieved documents into chunks of
at most 256 tokens.
Cache collection.To construct reusable KV caches, each
chunk is prefilled in isolation together with the shared in-
struction prefix, and only the KV states corresponding to
15

Chen et al.
Figure 19.KV-Scaling schedule ablation. Bars show Position-Aware KV Scaling (PA) and its confidence-aware variants PA_Y
with thresholds𝑌∈{1,3,5}. Horizontal lines show fixed global scaling factors in{0.2,0.4,0.6,0.8,1.0}.
Figure 20.CARVE sustains lower TTFT under increasing
request rates across different model sizes.
the chunk itself are retained. The same cached chunks are
reused across all KV-reuse methods.
CARVE hyperparameters.The activation score com-
bines entity similarity and retrieval relevance with 𝜆=0.9.
In the default confidence-aware configuration, CARVE uses
𝜏=3and𝛼max=1.0for confidence-aware relaxation. These
hyperparameters are fixed across datasets and model sizes
unless explicitly varied.
D Batch occupancy under load.
To explain the flattening of TTFT growth at higher request
rates, we examine under the same request-rate sweep as in
Figure 13. Figure 20 shows that CARVE’s average batch size
increases consistently with request rate, from approximately
1 at low load to 5.7, 6.2, and 6.4 for Qwen2.5-7B, Qwen2.5-32B,
and Qwen2.5-72B, respectively, at their highest evaluated
request rates, with a maximum batch size of 10. Increased
batch occupancy improves GPU utilization and amortizes
per-batch overhead, partially offsetting additional queueing
and contributing to the flattening of TTFT growth observed
in Figure 13.
CacheBlend and full-prompt prefill reach larger batches
at lower request rates because their longer execution times
cause requests to accumulate more quickly. Thus, largerbatch sizes do not by themselves indicate lower serving la-
tency. Instead, batching partially amortizes execution cost
as request rate increases.
E Choosing the KV-scaling configuration.
Figure 19 compares different scaling schedules for reused 𝑉
vectors, including fixed global coefficients, Position-Aware
KV Scaling, and its confidence-aware variants.
The fixed-coefficient results show that the preferred global
coefficient varies across model–dataset settings. For exam-
ple, Mistral-7B on TriviaQA performs best with a coeffi-
cient of0.2, whereas Mistral-7B on HotpotQA prefers0 .4.
Position-Aware KV Scaling avoids such workload-specific
tuning while achieving competitive F1 across the evaluated
settings, supporting chunk position as a lightweight signal
for adapting the scaling factor.
Confidence-aware relaxation can further improve position-
aware scaling when the activation decision is uncertain, al-
though its effect varies across settings. We choose 𝜏=3as
the default because it provides consistently strong F1 across
the evaluated settings, and use this configuration in the main
experiments.
16