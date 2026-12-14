# FlashMEM: Bridging Agent Memory and Efficient LLM Inference

**Authors**: Huanming Shen, Mengyao Xu, Jiahao Wang, Yifan Zhang, Hongtao Chen, Chen Lin, Peilin LI, Ziwei Yuan, Yongwei Wu, Mingxing Zhang

**Published**: 2026-12-07 19:37:20

**PDF URL**: [https://arxiv.org/pdf/2612.11982v1](https://arxiv.org/pdf/2612.11982v1)

## Abstract
LLM agents increasingly face long-horizon tasks requiring sustained reasoning over extended interaction histories. What agents need to remember depends on what they will be asked, yet memory must be constructed well in advance. To accommodate diverse future queries, existing systems tend to preserve increasingly rich memories, driving up both construction and inference costs. However, preserving access to historical information does not require retaining all of it in constructed memory. Building on this insight, we introduce FlashMem, a framework that co-designs agent memory and LLM serving. Its memory organization provides readily usable context while guiding on-demand access to original evidence. At the serving level, we observe that memory workloads repeatedly process the same text segments under varying prompt compositions, exposing substantial opportunities for computation reuse beyond shared prefixes. The serving engine exploits this property through efficient KV reuse, accelerating both the proposed and existing memory pipelines. Across LoCoMo, LME-S, and HaluMem, FlashMem achieves performance improvements of 10.9%, 33.1%, and 62.3%, respectively, while reducing inference costs by 93.4%, 91.1%, and 83.2%. Compared with state-of-the-art PIC methods, FlashMem reduces time to first token (TTFT) by 30.2%, while requiring 84.6% less persistent KV storage than RAG with PIC. Our full code and results will be released at https://github.com/kvcache-ai/FlashMEM.

## Full Text


<!-- PDF content starts -->

KVCache.AI
 MADSysPreprint
FLASHMEM: BRIDGINGAGENTMEMORY ANDEFFI-
CIENTLLM INFERENCE
Huanming Shen∗, Mengyao Xu∗, Jiahao Wang, Yifan Zhang, Hongtao Chen
Chen Lin, Peilin LI, Ziwei Yuan, Yongwei Wu, Mingxing Zhang†
ABSTRACT
LLM agents increasingly face long-horizon tasks requiring sustained reasoning
over extended interaction histories. What agents need to remember depends on
what they will be asked, yet memory must be constructed well in advance. To
accommodate diverse future queries, existing systems tend to preserve increas-
ingly rich memories, driving up both construction and inference costs. However,
preserving access to historical information does not require retaining all of it in con-
structed memory. Building on this insight, we introduce FlashMem, a framework
that co-designs agent memory and LLM serving. Its memory organization provides
readily usable context while guiding on-demand access to original evidence. At the
serving level, we observe that memory workloads repeatedly process the same text
segments under varying prompt compositions, exposing substantial opportunities
for computation reuse beyond shared prefixes. The serving engine exploits this
property through efficient KV reuse, accelerating both the proposed and existing
memory pipelines. AcrossLoCoMo,LME-S, andHaluMem, FlashMem achieves
performance improvements of 10.9%, 33.1%, and 62.3%, respectively, while reduc-
ing inference costs by 93.4%, 91.1%, and 83.2%. Compared with state-of-the-art
PIC methods, FlashMem reduces time to first token (TTFT) by 30.2%, while re-
quiring 84.6% less persistent KV storage than RAG with PIC. Our full code and
results will be released at/githubgithub.com/kvcache-ai/FlashMEM.
1 INTRODUCTION
Recent advances in large language models (LLMs) have enabled agents to tackle increasingly complex
tasks that require sustained reasoning across interactions (Achiam et al., 2023; Grattafiori et al.,
2024; Yang et al., 2025a). However, relevant information often becomes dispersed across increasingly
lengthy and redundant interaction histories (Liu et al., 2026; Hu et al., 2025b), which hinders
the effective information utilization and exacerbates the lost-in-the-middle effect (Liu et al., 2024).
Existing systems address these challenges by organizing past interactions into memory representations
that facilitate future reasoning (Packer et al., 2023; Zhong et al., 2024; Wang et al., 2024; Xu et al.,
2025; Chhikara et al., 2025). Despite differences in memory representation and management, these
systems generally operate in two phases: 1)construction, which builds memory from interaction
histories, and 2)inference, which retrieves and utilizes memory to answer queries.
Since memory is constructed before queries arrive, systems must decide what to retain without
knowing which details will be needed at inference (Zhu et al., 2026). To accommodate diverse future
queries, existing systems tend to preserve rich memories (Chhikara et al., 2025; Yue et al., 2026;
Kang et al., 2025), investing substantial computation in extracting information before it is needed. Yet
substantial computation may be spent processing redundant or noisy information that contributes little
to answering subsequent queries (Fang et al., 2026; Maharana et al., 2024). Moreover, some methods
even produce memory stores larger than the RAG corpus, while lengthy retrieved contexts can make
inference serving more expensive (He et al., 2026). As Figure 1 shows, higher memory construction
and inference costs do not necessarily translate into better answer quality. These observations lead us
to reconsider first question:What should memory construction actually accomplish?
Beyond the amount of information processed, the efficiency of an agent memory system also depends
on how its LLM calls are executed (Huang et al., 2026; Zhou et al., 2026a), while practical deploy-
∗Equal contribution.†Corresponding author.
1
arXiv:2612.11982v1  [cs.CL]  7 Dec 2026

Preprint
ment requires timely responses and efficient memory maintenance as interaction histories grow (Xu
et al., 2026c; Omri et al., 2026). Recent work has explored efficient LLM execution by exploiting the
structure of agent workflows (Bai & Eisner, 2026; Wadlom et al., 2026). However, these approaches
require existing agent workflows to be explicitly restructured or expressed through dedicated orches-
tration interfaces, rather than providing transparent optimizations for existing pipelines. Moreover,
the recurring computation specific to memory construction and inference remains underexplored.This
raises our second question: How can LLM serving be better tailored to agent memory workloads?
1k 2k 5k 10k 20k
Inference tokens / query (log scale)35404550Token F1 (%)
A-MEM
(1.36M)MemoryOS
(456k)StructMem
(428k)
LightMem
(139k)SimpleMem
(114k)FlashMem
(86k)
Figure 1:Agent quality–cost Pareto frontier on
LoCoMo.Results use Qwen3-8B. Inference cost
includes retrieval and answering; bubble area and
parenthetical labels show construction cost. All
costs count full input (including system prompts)
and output tokens.To study these questions, we revisit the role of mem-
ory and the characteristics of memory workloads. Our
key insight is that memory need not contain every de-
tail an agent may later need; it only needs to make
those details accessible. Since it is difficult to antic-
ipate what future queries will require, construction
can therefore focus on organizing historical informa-
tion into summaries and linking them to their original
sources. At inference, these summaries provide read-
ily usable context for reasoning while guiding access
to original evidence for query-specific details.
Our workload analysis shows that much of the LLM
input in both phases comes from existing interaction
histories and memory. During construction, differ-
ent memory operations may use the same historical
segments or intermediate outputs. During inference,
although future queries are unknown, much of the con-
tent they will retrieve is already available and may
recur across queries. Such content can recur at different positions across prompts, motivating the use
of position-independent KV caching (PIC) to enable reuse beyond shared prefixes. However, PIC
introduces additional online selection and recomputation costs, while reuse across queries requires
KV states to persist as interaction histories grow.
We introduce FlashMem, an agent memory system that co-design memory representation and KV
cache reuse. FlashMem constructs memory in a single pass, linking each summary to its original
sources to provide context for reasoning and guide the retrieval of relevant passages. Meanwhile, we
develop an efficient PIC algorithm that reduces the overhead of selecting tokens for recomputation.
FlashMem further reduces persistent KV storage by retaining KV states for constructed memory
rather than the full interaction history. Our contributions are as follows:
•We distinguish what memory retains from what an agent can access. Constructed memory provides
context for reasoning and guides the retrieval of details from the original history. This design also
allows persistent KV storage to be limited to constructed memory.
•We introduce FlashMem, which constructs memory in a single pass and uses retrieved memory to
locate relevant passages in the original history. With Qwen3-8B, it achieves relative performance
gains of10.9%/33.1%/62.3%over the best baseline on LoCoMo/LongMemEval-S/HaluMem.
Relative to SimpleMem, it reduces construction and inference costs by57.2%and93.4%.
•We develop an efficient PIC algorithm that reduces token selection overhead and integrate it into a
KV reuse pipeline for both memory construction and inference. At 30% recomputation, it reduces
TTFT by 30.2%/41.0%/31.4% across three models compared with existing baselines. Integrated
with FlashMem, it achieves a 2.71 ×speedup in median TTFT. The same pipeline can also be
applied to five existing agent memory systems, achieving 2.59×speedups.
2 RELATEDWORK
Agent memory.Agent memory retains and organizes past interactions outside an LLM’s active
context for later retrieval and reasoning (Xu et al., 2025; Fang et al., 2026). Mem0 extracts facts, while
StructMem preserves event-level bindings and cross-event relations (Chhikara et al., 2025; Xu et al.,
2026a). A-MEM enriches and links notes, and MemoryOS consolidates information across memory
tiers; these structures support recall but require repeated model processing during insertion and
2

Preprint
updates (Xu et al., 2025; Kang et al., 2025). LightMem filters dialogue, groups related content, and
defers long-term updates to reduce construction overhead (Fang et al., 2026). SimpleMem combines
structured compression and recursive consolidation with query-specific retrieval planning (Liu
et al., 2026). ReadAgent reopens source pages, and xMemory expands toward episodes and raw
messages, preserving access to details beyond compact records (Lee et al., 2024; Hu et al., 2026).
However, recent studies increasingly question whether expensive memory construction is necessary
for conversational memory (Zhou et al., 2026b; Li et al., 2026; Wang, 2026; Xu et al., 2026b).
Position-independent caching.PIC enables chunk-level KV reuse across requests despite changes in
a chunk’s prefix or position (Hu et al., 2025a). In retrieval-augmented generation, this avoids
re-encoding recurring passages, but independently cached states lack cross-chunk interactions.
CacheBlend progressively selects tokens for recomputation using KV deviations (Yao et al., 2025);
EPIC’s LegoLink recomputes chunk-initial tokens to mitigate attention sinks from independent
encoding (Hu et al., 2025a). FusionRAG precomputes cross-attention with similar chunks offline
and uses target-model query attention for recomputation selection (Wang et al., 2026a). Recent work
extends reuse to agent pipelines: KVCOMM estimates prefix-induced offsets from cached anchors
to share overlapping context across agents (Ye et al., 2025), while RelayCaching reuses upstream
decoding states during downstream prefill with selective contextual correction (Geng et al., 2026).
In long-term agent memory, however, histories are long and constructed summaries often remain
comparable in length, so directly applying RAG PIC can incur substantial persistent KV storage.
3 PRELIMINARY
Agent memory pipeline.We abstract the retrieval-based memory workflow considered here into
construction, query-dependent reading, and answer generation. Given history H, construction G
produces a persistent memory store D. For query q,Read retrieves and assembles evidence Equnder
context budgetβ, and inference modelF θgenerates answera:
D=G(H), E q= Read(q,D;β), a=F θ(q, E q)(1)
Here,θdenotes the target model’s parameters.
Position-independent KV reuse.Let X=C 1∥···∥C m∥Tcontain reusable chunks Ciand request-
specific tokens T, where ∥denotes concatenation. Position-independent caching (PIC) reuses chunk
KV states under new prefixes or orderings (Hu et al., 2025a; Yao et al., 2025; Yang et al., 2025b). At
layer ℓ, letgKV(ℓ)
θdenote cached pairs assembled in prompt order and aligned to current positions.
RoPE alignment adjusts key rotations while preserving values (Appendix D.2); it does not recover
interactions with new preceding context, so direct reuse generally differs from full prefill.
Selective recomputation updates only part of this cache. Let Ucontain uncached or mandatory
positions and Rthe cached positions eligible for recomputation. A policy controlled by ρ∈[0,1]
selects I⊆ R , and the target processes S=U ∪I . Section 5.2 defines the selector-token budget and
its mapping toI. Under the fixed-set execution, the cache at each layer is formed as follows:
dKV(ℓ)
θ[i] =(
KV(ℓ)
θ,new[i]i∈ S
gKV(ℓ)
θ[i]i /∈ S(2)
New pairs derive from current target states, initialized from first-layer embeddings. For one head
(index omitted), the updated pairs( bK(ℓ)
θ,bV(ℓ)
θ)yield the following active-position output:
O(ℓ)
θ[S] = softmax row 
Q(ℓ)
θ[S](bK(ℓ)
θ)⊤
√dθ+MS!
bV(ℓ)
θ(3)
Here, dθis the head dimension and MSenforces causality using prompt positions. Active queries
read all visible KV rows, including unrecomputed ones; only their hidden states advance through the
target layers. The final prompt position belongs toUfor autoregressive decoding.
4 MOTIVATION
Agent memory is constructed before queries are known, creating an asymmetry between construction
and inference. Construction must decide what information to preserve without knowing which details
3

Preprint
0.6B 1.7B 4B 8B14B 32B 235B
A22B
Inference-model parameters (log scale)406080Accuracy (%)
(a) Absolute QA accuracy
0.6B
14B1.7B
30B4B
32B8B
235B
0.6B 1.7B 4B 8B 14B 32B 235B
A22B
Inference-model parameters0.6B
1.7B
4B
8B
14B
30B
A3B
32B
235B
A22BConstruction-model parameters18.7 29.0 35.9 35.5 39.0 40.3 43.0
11.2 22.3 26.1 27.3 28.3 33.3 32.0
2.2 12.2 15.6 16.2 15.2 19.3 19.9
3.6 12.6 13.8 14.2 14.1 18.6 17.3
1.2 6.6 9.4 9.3 11.0 11.2 13.3
2.9 9.4 13.3 13.3 14.6 15.9 18.4
2.0 7.9 9.2 10.4 6.3 12.8 12.3
1.0 4.9 5.3 6.1 6.1 8.7 10.4(b) Matched-raw advantage
010203040
Raw advantage (pp)
Figure 2:Summary-based QA trails matched raw context across model scales.LoCoMo QA with Qwen3
models and matched source sessions. (a) Absolute accuracy; colored curves use different construction models
and the dashed line is the raw-context ceiling. (b) Raw-context advantage over summaries (pp). Shading shows
95% paired cluster-bootstrap intervals.
will matter, whereas inference can access history with a specific query in hand. A single constructed
representation is difficult to make both compact and sufficient for every query, while processing and
retaining the full interaction history as reusable model state is unnecessarily expensive. This raises a
basic question: what should be organized into memory in advance, and what should remain in the
original history for query-specific access? The answer also determines what content must persist as
reusable model state on the server. We first examine the role of constructed memory relative to raw
history, and then study how this representation should interact with KV reuse.
4.1 CONSTRUCTEDMEMORY ASCOMPACTCONTEXT
Observation 1: Query-blind summaries can omit evidence needed by future queries.Figure 2
cross-evaluates construction and answering models across scales. For each question, we compare
QA accuracy using the source sessions describing the relevant event with that using summaries
constructed from the same sessions, thereby isolating the effect of memory representation from
retrieval quality. Summary-based accuracy generally improves as either model scales up (Figure 2(a)).
Yet, for the same answering model, matched raw context typically remains more accurate, and this
advantage sometimes widens with stronger answering models (Figure 2(b)). This persistent gap is
consistent with useful details being omitted during construction: stronger answering models can
better exploit the original evidence, but cannot recover content absent from the summary. Scaling
construction or answering alone does not eliminate the need for access to original evidence.
0.0 0.2 0.4 0.6 0.8 1.0
T oken fraction (highest surprisal first)0.00.20.40.60.81.0Cumulative surprisal share C(r)
0.24 0.28 0.320.860.900.93Zoom near 90%
LoCoMo (r90=43.2%)
LME-S (r90=29.0%)
HaluMem (r90=27.7%)
Uniform
Figure 3:Surprisal concentrates in a frac-
tion of history.Qwen3-8B estimates aver-
aged across histories; shading spans the in-
terquartile range. r90gives the token fraction
carrying 90% of surprisal on the mean curve.
1–5 6–10 11–15 16–20 21–25 26–31
Evidence distance (sessions)0.30.40.50.6First-gold MRR+11.3+13.4
+12.3
+12.5+11.3+18.9+2.3+4.9
+6.3
+6.2+1.8
+9.8+1.8-1.9
+2.7
+3.9+2.6
+3.9Dense Hybrid BM25 Raw turns Fact entriesFigure 4:Constructed entries show higher MRR in most
groups.First-gold MRR on LoCoMo by evidence distance
(sessions back to the earliest gold evidence). Labels give fact-
entry minus raw-turn MRR.
Observation 2: Constructed memory can help localize relevant history by organizing informa-
tion.In a long interaction history, the agent must first locate the relevant source sessions. Observation
1 controls for retrieval by providing the relevant source context; in practice, however, those sources
must first be located within a long interaction history. Following the token-level self-information mea-
sure of Li et al. (2023), Figure 3 shows that information is concentrated in only a fraction of history
tokens, leaving substantial background content over which retrieval must search. The matched-source
setting in Observation 1 therefore isolates representation quality but understates the retrieval burden
faced in practice. We further compare source localization using raw turns and constructed fact entries.
Figure 4 groups questions by evidence distance under BM25, dense, and hybrid retrieval. Constructed
fact entries achieve higher first-gold mean reciprocal rank (MRR; Appendix C.1) in most groups,
including evidence farther back in the history. Importantly, helping locate relevant sources is distinct
from independently preserving every detail needed for answering. Constructed memory and original
4

Preprint
0% 25% 50% 75% 100%
Construction input tokens (%)SimpleMem
LightMem
MemoryOS
A-MEM
StructMem25.1%
60.7%
24.5%
44.8%74.2%
35.7%
54.7%
20.5%
21.2%20.5%
76.8%
32.9%74.9% repeated
39.3% repeated
75.5% repeated
97.4% repeated
55.2% repeatedPrefix-cache hits
Non-prefix system promptsRepeated history / intermediate text
Repeated memory
Figure 5:Repeated inputs beyond shared pre-
fixes.LoCoMo construction. Brackets: non-
prefix repeats; gray: prefix-cache hits.
1 100 10k
KV (GB, log scale)LoCoMo
LME-O
LME-S45 GB
419 GB
8.5 TB57 GB
536 GB
10.8 TB21 GB
200 GB
4.0 TBQwen3-8B
GLM-4.5-Air
Kimi-K2.6
512 2k 8k12k
Context tokens (log scale)0%20%40%
Qwen3-8B
GLM-4.5-Air
Kimi-K2.6(a) Persistent KV (b) Selection time shareFigure 6:Storage and selection constrain KV reuse.(a)
Full-history BF16 KV estimates (compressed MLA for Kimi-
K2.6). (b) FusionRAG selection’s share of TTFT.
history are therefore complementary: the former organizes dispersed information and helps localize
relevant sources, while the latter preserves the original evidence needed for query-specific access.
Insight 1.Construct memory for compact context while preserving access to original evidence.
Constructed memory provides organized context for retrieval and answering, while the original
history remains available for query-specific evidence access. This division allows the constructed
representation to remain compact without making it the sole source of evidence.
4.2 OPPORTUNITIES ANDCONSTRAINTS OFKV REUSE
Agent-memory workloads expose reuse opportunities across construction and inference, but incur
different costs. During construction, recurring instructions, history, intermediate outputs, and memory
entries are repeatedly encoded across calls, creating repeated prefill. During inference, memory
is repeatedly accessed by queries, so reusing its computation requires KV states to persist across
requests, introducing long-term storage cost. Position-independent KV reuse also incurs execution
overhead: it must determine which cached positions require correction and then partially recompute
states under the new context. We examine these reuse opportunities and PIC execution costs in turn.
Observation 3: Memory workloads expose distinct reuse opportunities across construction
and inference.Figure 5 profiles construction inputs across five representative memory systems.
Beyond conventional prefix-cache hits, 39.3–97.4% of processed input tokens recur as instructions,
history, intermediate outputs, or memory entries. Because these segments often appear under different
prefixes, conventional prefix caching cannot reuse them. This motivates position-independent KV
reuse across construction calls. Inference-time reuse introduces a different constraint: reusable KV
states must persist across queries. Figure 6(a) shows that retaining complete histories as KV states
incurs substantial storage that grows with history length. The original history can instead remain
accessible as text, while compact memory provides a smaller target for persistent KV reuse.
Observation 4: Compact memory reduces KV storage but leaves substantial selection overhead.
PIC execution lies on the critical path to the first token: query-guided reuse first selects cached
positions for correction and then partially re-prefills those positions with the target model. Figure 6(b)
shows that selection accounts for a substantial fraction of TTFT, and this fraction increases as the
reused context becomes shorter. As partial re-prefill shrinks with shorter reusable context, selection
becomes an increasingly prominent part of the remaining execution.
Together, these observations reveal a coupled design problem. Compacting the reusable representation
reduces persistent KV storage, but cannot eliminate the selection overhead of PIC; conversely, PIC
can reduce repeated computation for a given context, but does not decide what historical content
should become long-lived model state. Agent memory provides this upstream design choice, allowing
compact memory to remain resident as reusable KV while original history stays available as text for
on-demand evidence access.
Insight 2.Co-design memory representation with KV reuse.Memory representation determines
what should be retained for reuse, while PIC determines how efficiently that state can be adapted
to new contexts. The two layers should therefore jointly reduce persistent state and online reuse
overhead.
5

Preprint
5 METHOD
FlashMem combines both insights: it constructs and reads compact memory, then adds evidence
from linked sources. It persistently caches memory states and processes raw content as needed.
Section 5.1 defines construction and reading in Equation (1); Section 5.2 defines low-cost selection
of recomputation positions in Equation (2).
5.1 COMPACTMEMORY WITHCOMPLEMENTARYRETRIEVAL
Compression can omit details needed by future queries, while reading entire original records intro-
duces irrelevant background. Following Insight 1, FlashMem combines two evidence views: compact
memory summaries supply organized context, and retrieval within their associated source regions
supplies original details. To instantiate Equation 1, construction Gretains D= (M,H) , where M
contains compact summaries. We implement Read through retrieval and reranking R, summary
rendering Am, and query-guided raw-window assembly Ah. Let Sqbe the complete summaries
selected from R(q,M) with target budget βm, and let Src(m) denote the original source units cited
by summary m. Their union defines the source region Hq=S
m∈S qSrc(m)⊆ H for complementary
retrieval. Withβ= (β m, βh), the read operation assembles evidence as follows:
Eq= Read(q,D;β) =A m(Sq)∥A h(q, R(q,H q);βh)(4)
Here,β mcontrols summary selection, andβ hcontrols raw-window assembly.
Construction G: one-pass consolidation.We split sessions into chronological segments and use one
construction-model generation per segment to produce retrievable items. The model is instructed to
consolidate repeated or complementary descriptions, keep requests with answers, and record changes
with temporal context. This reduces repeated background while keeping related information together.
Each item records its source identifiers for subsequent source retrieval. Items are appended without
retrieving or rewriting existing memory, avoiding repeated maintenance.
Retrieval R: summaries followed by source details.We first apply hybrid retrieval and reranking
toMand select complete summaries into Sq. Their source identifiers locate and deduplicate the
original units forming Hq. We then apply hybrid retrieval and reranking with the same query qwithin
Hqto select raw candidates. The summaries provide organized context and locate relevant history
regions; retrieval within those regions supplies details that the summaries may omit.
Evidence assembly: complete items and local windows.Summary selection retains complete items
in relevance order, using βmas its target budget, and Amrenders the selected set Sq. Keeping an
item intact preserves conditions and update relationships that sentence-level trimming could separate.
Raw evidence, however, may occupy only a small part of a source. Ahscores spans against q, ranks
sources by their best span, and first admits fitting seed spans across sources. It then uses the remaining
βhto expand each window with its best-scoring feasible adjacent spans. This gives multiple sources a
chance to enter the context before expanding individual windows. Budget checks count fully rendered
inference-model tokens, including source headers, and selected windows are copied verbatim. The
complete procedure appears in Appendix A.6.
We order each evidence view chronologically to form Eq. The inference model then generates
a=F θ(q, E q)in one call, completing the workflow in Equation 1. Each answer combines compact
summaries with a small amount of raw evidence retrieved for that query. We therefore retain only
summary KV states for PIC reuse across queries. The original history remains as text, and selected
few raw evidence receive full prefill without persistent KV caching. This reduces persistent KV
storage while preserving access to original details for answering.
5.2 KV REUSE WITH ALIGHTWEIGHTSELECTOR
Reusing a summary in a new prompt can change its preceding context, so its cached KV states may
need correction. Query-guided PIC selects tokens for recomputation based on task relevance (Wang
et al., 2026a;b), but this selection adds online overhead (Yan et al., 2026). We introduce a lightweight
selector to reduce this overhead. A small model Fϕselects token positions I, and the target model Fθ
recomputes their KV states following Equation 2.
6

Preprint
When Fθbuilds the KV cache for each document chunk Ci,Fϕalso prefills the same chunk once
and caches only its keys from later layers L. Online, Fϕencodes the short task text τindependently
of cached context. For inference, τis the user question; for construction, we phrase the task objective
as a single-sentence question. We align task queries and cached keys with the task after the chunks.
At layer ℓand head h, letQ(ℓ)
ϕ,h∈Rmd×dϕandK(ℓ)
ϕ,h∈Rnd×dϕdenote task queries and cached keys.
The average task-attention score of cached tokenjis computed as follows:
sϕ(j) =1
|L|H ϕmdX
ℓ∈LHϕX
h=1mdX
u=1"
softmax row 
Q(ℓ)
ϕ,h(K(ℓ)
ϕ,h)⊤
p
dϕ!#
u,j(5)
Here md, ndcount task and cached selector tokens, Hϕcounts query heads, and dϕis their query–
key dimension. Each row normalizes over all cached keys before eligibility filtering. Let Rdbe
the selector-token positions whose source spans overlap eligible target positions in R. We set
k=⌊ρ|R d|⌋and take the top- kscores to obtain Id⊆ R d. We map their source spans to overlapping
eligible target tokens to obtain I⊆ R (Appendix D.3). Mandatory positions Udo not count toward
this budget; tokenizer boundaries can change the realized ratio |I|/|R| . At each layer, the target
updatesS=U ∪Iand reuses the remaining KV rows.
Table 1: Savings from replacing target-model selection
with lightweight selection at 1K context.
Target model TFLOPs↓Selection time↓Extra KV↑
Qwen3-8B 94.7% 85.3% +2.08%
GLM-4.5-Air 97.0% 99.3% +1.63%
Kimi-K2.6 98.8% 92.5% +4.37%Persistent keys amortize context encoding across
requests, leaving a short task prefill, scoring, and to-
ken selection online. Table 1 quantifies these savings
at 1K context: lightweight selection reduces selec-
tion time by 85.3–99.3% across three targets, with
1.6–4.37% estimated extra KV storage. Appendix D
details the KV reuse procedure.
6 EXPERIMENTS
6.1 EXPERIMENTALSETUP
Datasets and models.We evaluate on LoCoMo (Maharana et al., 2024) (1,540 questions),
LongMemEval-S (LME-S) (Wu et al., 2024) (500 questions), and HaluMem-Medium (Chen et al.,
2025) (3,467 questions), using Qwen3-8B (Yang et al., 2025a), GLM-4.5-Air (Zeng et al., 2025), and
Kimi-K2.6 (Team et al., 2025).
Baselines and metrics.We compare with LightMem (Fang et al., 2026), A-MEM (Xu et al., 2025),
MemoryOS (Kang et al., 2025), SimpleMem (Liu et al., 2026), StructMem (Xu et al., 2026a), and
raw-history RAG. We report token F1 and semantic accuracy judged by GLM-5.3, both on a 0–100
scale. Efficiency metrics cover token usage, executed prefill, latency, and KV storage. Token costs
sum input and output unless reported separately. Appendix A provides details on more configurations.
6.2 OVERALLPERFORMANCE
RQ1: Does FlashMem improve the end-to-end quality–cost trade-off?Table 2 shows consistent
accuracy gains across datasets and model families. On Qwen3-8B, FlashMem achieves relative
gains of10.94%/33.12%/62.34%in F1 and23.91%/20.39%/3.05%in accuracy over the strongest
baseline for each metric on LoCoMo/LME-S/HaluMem, respectively, while lowering token usage
relative to SimpleMem by up to57.2%during construction and93.4%during inference. The same
accuracy advantage holds on every dataset with the larger GLM-4.5-Air and Kimi-K2.6 backbones.
Quality also remains competitive as KV reuse expands from inference alone (FlashMem†) to both
construction and inference (FlashMem‡): Both variants achieve competitive answer quality across
datasets and model backbones. Even with reuse in both phases, FlashMem‡achieves 59.6% accuracy
on LME-S, compared with 51.0% for the strongest baseline on Qwen3-8B.
RQ2: Do source links help recover evidence for answering?Each model writes its own summaries
but receives only raw dialogue when answering. We compare global RAG with retrieval from the
regions linked to selected summaries. Both methods use Qwen3-Embedding-0.6B and the same
150-token evidence cap. GLM-5.3 judges the answers blind to the retrieval method. For gold-
turn recall, we use BGE-M3 and average the fraction of each question’s annotated turns recovered
7

Preprint
Table 2: Answer quality and mean per-sample token costs. In counts executed prefill tokens (including
recomputation, excluding cache hits); Out counts generated tokens. Constr./Infer.: memory construction/retrieval
and answering; k/M: 103/106tokens; –: unavailable. Bold/underline mark best/second-best quality scores.
FlashMem uses no KV reuse;†reuses memory KV , and‡also reuses KV during construction.
MethodLoCoMo LME-S HaluMem
F1 ACCConstr. Infer.F1 ACCConstr. Infer.F1 ACCConstr. Infer.
In Out In Out In Out In Out In Out In Out
Qwen Qwen3-8B
Raw RAG 32.64 49.14 – – 3.6k 22 26.47 51.00 – – 8.6k 30 23.87 65.56 – – 3.6k 27
SimpleMem 42.78 50.78 41.9k 71.8k 16.2k 736 25.43 30.40 138.1k 65.0k 17.3k 773 23.87 53.85 420.9k 545k 5.0k 1.9k
LightMem 39.27 44.61 33.8k 46.7k 3.0k 14 25.89 51.00 76k 19k 1.1k 13 19.89 71.30 894.1k 159k 4.4k 19
MemoryOS 37.69 42.87 200.8k 107k 5.9k 21 30.56 47.60 513.3k 61.3k 8.5k 17 15.21 72.72 817.2k 298k 6.6k 248
A-MEM 34.77 41.23 1.22M 104k 4.4k 12 33.36 42.60 2.75M 186k 8.5k 13 14.20 44.45 3.22M 1.49M 2.5k 78
StructMem 41.41 45.39 217.9k 66.5k 3.0k 20 26.92 49.80 343k 74.8k 1.2k 12 19.92 68.68 5.64M 128k 4.6k 17
FlashMem 47.46 62.92 53.2k 11.5k 1.1k 10 44.41 61.40 136.3k 18.8k 1.6k 56 38.75 74.94 349k 64.5k 1.1k 61
FlashMem†45.88 60.39 53.2k 11.5k 457 13 40.97 60.40 136.3k 18.8k 749 61 40.29 73.59 349k 64.4k 510 50
FlashMem‡43.79 54.28 17.8k 7.4k 459 13 41.90 59.60 42.8k 15.0k 749 61 36.90 73.69 107k 50.5k 470 64
GLM GLM-4.5-Air
SimpleMem 52.20 65.78 41.1k 85.3k 12.7k 736 43.25 66.40 169.3k 130k 13.3k 829 33.54 69.02 298.7k 590k 2.0k 968
LightMem 41.99 45.00 33.7k 48.9k 2.1k 4 36.26 59.60 70.3k 20.3k 722 7 19.76 69.77 916.3k 209k 2.9k 9
MemoryOS 39.72 44.64 183.2k 96.6k 4.8k 7 30.08 57.80 481.9k 55.8k 8.1k 20 16.10 73.70 842.2k 341k 6.4k 277
A-MEM 38.67 42.86 2.66M 558k 9.3k 11 38.20 41.00 2.97M 265k 8.6k 13 21.55 47.59 3.88M 1.56M 3.8k 81
StructMem 44.31 49.81 207.3k 75.9k 5.0k 5 38.34 66.60 321.3k 90.7k 839 7 19.87 61.43 1.53M 233k 3.1k 9
FlashMem 51.67 71.82 47.1k 14.4k 1.0k 10 48.45 75.20 127.3k 26.2k 1.6k 64 39.33 80.58 306.9k 51k 1.1k 71
FlashMem†50.15 66.56 47.1k 14.4k 477 10 47.03 74.60 127.3k 26.2k 763 67 39.03 81.77 306.9k 51k 515 74
FlashMem‡48.78 63.12 15.3k 9.8k 464 8 47.24 73.60 39.4k 19.6k 729 65 38.06 80.53 93.3k 60.6k 516 75
Moonshot Kimi-K2.6
SimpleMem 53.56 73.77 38.2k 81.5k 13.0k 972 49.78 74.40 189.6k 248k 15.3k 1.1k 28.15 60.54 302.9k 1.23M 11.1k 10.7k
LightMem 50.18 61.36 37.9k 42.2k 2.2k 20 44.36 68.80 70.4k 19.2k 700 7 14.67 71.65 951.6k 351k 5.4k 35
MemoryOS 48.11 58.36 210.3k 131k 7.2k 11 37.80 67.80 532.5k 78.8k 8.2k 36 16.32 78.74 1.89M 713k 6.6k 354
A-MEM 42.27 54.03 3.64M 665k 16.7k 12 45.89 59.40 3.31M 357k 12.2k 10 25.62 57.95 2.73M 1.64M 3.6k 29
StructMem 53.31 67.40 197.8k 67.5k 6.4k 23 46.45 74.00 281.7k 55.7k 821 7 14.45 58.37 1.48M 386k 5.4k 35
FlashMem 51.62 76.23 46k 11.2k 1.1k 14 50.49 83.20 126.3k 35.5k 1.7k 88 38.80 81.88 299.8k 35.3k 1.1k 95
FlashMem†46.68 74.48 46k 11.2k 496 15 50.15 84.60 126.3k 35.5k 817 98 36.61 80.64 299.8k 35.3k 514 109
FlashMem‡46.09 73.31 15k 8.7k 493 16 48.37 81.20 39.1k 30.3k 815 99 35.66 80.73 91.2k 58.0k 516 112
in the top Kdistinct retrieved turns. Both experiments rerank 105 fragments per question with
BGE-Reranker-v2-M3.
Table 3:LoCoMo accuracy (%) on raw dialogue for Llama,
Qwen3-8B, Gemma-4, GLM-4.5-Air, DeepSeek and Kimi.
Llama Qwen3 Gemma GLM DeepSeek Kimi
RAG 29.16 37.92 42.86 43.70 44.16 49.48
Linked 37.27 49.29 54.29 53.57 56.62 60.78
Relative gain 20%
 30%Table 4:LoCoMo gold-turn recall (%) with
Qwen3-8B summaries and BGE-M3 retrieval.
K1 3 5 10 20 50
RAG 51.57 66.57 70.61 74.14 75.77 76.18
Linked 53.29 71.92 76.93 81.68 85.36 86.78
Relative gain 0%
 15%
Using summaries only to locate raw evidence improves LoCoMo answer accuracy over global RAG
by 8.12–12.47 percentage points across the six models, including an 11.36-point gain for Qwen3-
8B (Table 3). With Qwen3-8B summaries guiding BGE-M3 retrieval, source links recover more
annotated turns at every depth tested, raising mean Recall@10 from 74.14% to 81.68% (Table 4).
6.3 EFFICIENCYANALYSIS
RQ3: How does FlashMem reduce construction and inference overhead?Figure 7 compares six
memory methods on LoCoMo/Qwen3-8B. SimpleMem/A-MEM/FlashMem save 29.3k/854k/35.4k
construction prefill tokens and 11.34k/3.08k/0.601k answering prefill tokens per query (panels a,b).
Baselines use 30% recomputation projections; FlashMem uses measured counts. Median TTFT and
mean answer-latency speedups are 2.72/2.98/2.71×and 2.66/3.01/2.81×, respectively (panels c,d).
Figure 8 plots projected token-equivalent savings relative to raw RAG, which has no memory
construction cost. Qis the query count, and Q∗marks the zero crossing where query savings offset
construction cost; Appendix B.2 details the cost model. On LoCoMo10, FlashMem breaks even after
8

Preprint
SimpleMemLightMemMemoryOSA-MEM
StructMem FlashMem101102103(a) Construction (k, log)
−29.3k−23.7k−141k−854k
−153k
−35.4k
SimpleMemLightMemMemoryOSA-MEM
StructMemFlashMem010(b) Inference prefill (k)
1k = 1,000 tokens
KV reuse
Saved tokens
−11.3k
−2.1k−4.13k
−3.08k
−2.1k
−0.601k
SimpleMemLightMemMemoryOSA-MEM
StructMemFlashMem050100150200(c) p50 TTFT (s)
Baseline
KV reuse
2.72×
2.65×2.84×2.98×
2.59×2.71×
SimpleMemLightMemMemoryOSA-MEM
StructMemFlashMem050100150(d) Answer latency (s)
2.66×
2.70×2.87×3.01×
2.66×
2.81×
Figure 7:Construction and inference with KV reuse on LoCoMo.(a,b) Prefill savings: 30% recomputation
projections for baselines, measured counts for FlashMem. (c,d) Baseline/reuse latency; labels show speedups.
approximately 258 queries, versus 1,324 and 4,724 for LightMem and StructMem. Our framework
lowers StructMem’s construction and inference costs, bringing its projected break-even point within
this workload.
0 750 1,540
Queries−4−202Savings (M token-equivalents)Q*≈258FlashMem
LightMemQ*≈1,324
StructMemQ*:4,724→530 Apply KV reuse
Figure 8:Projected savings over repeated queries.
LoCoMo/Qwen3-8B versus raw RAG;Q∗marks
token-equivalent break-even.
512 1K 4K 12K
Context tokens (log scale)501005001,0003,000TTFT (ms, log scale)
30.2%13.7%6.2%41.0%36.3%23.1%
31.4%21.6%10.8%Qwen3-8B GLM-4.5-Air Kimi-K2.6
Ours FusionRAGFigure 9:TTFT across context lengths.Paired means
at 30% recomputation; labels show reductions
versus FusionRAG.
RQ4: How does FlashMem reduce PIC execu-
tion and storage overhead?Figure 9 compares
our method at 30% recomputation. With 1K cached
tokens, profiled TTFT falls by 30.2%/41.0%/31.4%
on Qwen3-8B/GLM-4.5-Air/Kimi-K2.6, respectively.
Relative gains grow at shorter contexts, where selec-
tion accounts for more of PIC execution. Figure 10
shows 86.9%/89.6%/93.7% lower persistent cache ca-
pacity than full-history caching on LoCoMo/LME-
S/HaluMem with Qwen3-8B. For FlashMem, the re-
ported footprint includes both target-model KV states
and the selector model’s cached keys. The dashed
raw-history references use the same target-model KV
format. This reflects our co-design: summaries pro-
vide organized context, while complementary retrieval
within their associated source regions supplies query-
specific details. This keeps summaries compact for
persistent KV reuse.
0 100A-MEM
StructMem
MemoryOS
SimpleMem
LightMem
FlashMem
GiB114.2
80.8
94.0
59.2
38.3
6.1 ↓86.9%
0 200314.6
110.1
116.0
81.7
69.3
8.6 ↓84.6%
0 100160.1
41.8
58.1
30.8
25.9
3.0 ↓85.4%
0 10kA-MEM
StructMem
MemoryOS
SimpleMem
LightMem
FlashMem
GiB11,678.3
4,512.0
7,774.8
2,801.1
1,412.4
851.0 ↓89.6%
0 10k17,175.4
6,258.6
9,644.0
5,761.8
1,576.7
1,046.7 ↓89.6%
0 5k8,015.2
1,343.8
3,543.1
4,602.4
619.2
396.2 ↓89.3%
0 1kA-MEM
StructMem
MemoryOS
SimpleMem
LightMem
FlashMem
GiB1,336.6
410.9
788.7
524.6
254.7
43.4 ↓93.7%
0 2k3,000.5
333.9
1,003.9
621.5
315.7
56.7 ↓93.1%
0 1k1,503.4
382.4
377.6
228.5
390.3
29.7 ↓90.1%LoCoMo LME-S HaluMemQwen3-8B GLM-4.5-Air Kimi-K2.6 MethodFigure 10:Persistent KV storage.BF16 target
KV plus estimated selector keys for FlashMem.
Dashed lines: raw history; red: reductions from
raw history.
7 CONCLUSION
In this paper, we presented FlashMem, which co-designs compact memory with lightweight KV
reuse. One-pass construction and source-linked retrieval preserve access to original evidence while
reducing processing and persistent cache costs. Reuse across construction and inference reduces
repeated prefill, while a small selector lowers the overhead of choosing recomputation positions.
9

Preprint
REFERENCES
Josh Achiam, Steven Adler, Sandhini Agarwal, Lama Ahmad, Ilge Akkaya, Florencia Leoni Aleman,
Diogo Almeida, Janko Altenschmidt, Sam Altman, Shyamal Anadkat, et al. Gpt-4 technical report.
arXiv preprint arXiv:2303.08774, 2023.
TJ Bai and Jason Eisner. Accelerating language model workflows with Prompt Choreography.
Transactions of the Association for Computational Linguistics, 14:253–270, 2026. doi: 10.1162/
tacl.a.643.
Ding Chen, Simin Niu, Kehang Li, Peng Liu, Xiangping Zheng, Bo Tang, Xinchi Li, Feiyu Xiong,
and Zhiyu Li. Halumem: Evaluating hallucinations in memory systems of agents.arXiv preprint
arXiv:2511.03506, 2025.
Prateek Chhikara, Dev Khant, Saket Aryan, Taranjeet Singh, and Deshraj Yadav. Mem0: Building
production-ready ai agents with scalable long-term memory.arXiv preprint arXiv:2504.19413,
2025.
Gordon V Cormack, Charles LA Clarke, and Stefan Buettcher. Reciprocal rank fusion outperforms
condorcet and individual rank learning methods. InProceedings of the 32nd international ACM
SIGIR conference on Research and development in information retrieval, pp. 758–759, 2009.
Jizhan Fang, Xinle Deng, Haoming Xu, Ziyan Jiang, Yuqi Tang, Ziwen Xu, Shumin Deng, Yunzhi
Yao, Mengru Wang, Shuofei Qiao, et al. Lightmem: Lightweight and efficient memory-augmented
generation. InInternational Conference on Learning Representations, volume 2026, pp. 98706–
98729, 2026.
Yingsheng Geng, Yuchong Gao, Weihong Wu, Guyue Liu, and Jiang Liu. Relaycaching: Accelerating
llm collaboration via decoding kv cache reuse.arXiv preprint arXiv:2603.13289, 2026.
Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad
Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Alex Vaughan, et al. The llama 3 herd of
models.arXiv preprint arXiv:2407.21783, 2024.
Xuan He, Sining Zhoubian, Ruozhen Yang, Yuhao Wen, Zhineng Wang, Yuyang Hu, Ke Yang, Yuyu
Zhang, Ping Nie, Jiawei Han, and ChengXiang Zhai. Memory tax: Dissecting the net value of
agent memory.arXiv preprint arXiv:2610.34073, 2026.
Junhao Hu, Wenrui Huang, Weidong Wang, Haoyi Wang, Tiancheng Hu, Qin Zhang, Hao Feng,
Xusheng Chen, Yizhou Shan, and Tao Xie. EPIC: Efficient position-independent caching for
serving large language models. InProceedings of the 42nd International Conference on Machine
Learning, volume 267 ofProceedings of Machine Learning Research, pp. 24391–24402, 2025a.
Yuyang Hu, Shichun Liu, Yanwei Yue, Guibin Zhang, Boyang Liu, Fangyi Zhu, Jiahang Lin,
Honglin Guo, Shihan Dou, Zhiheng Xi, et al. Memory in the age of AI agents.arXiv preprint
arXiv:2512.13564, 2025b.
Zhanghao Hu, Qinglin Zhu, Runcong Zhao, Di Liang, Hanqi Yan, Yulan He, and Lin Gui. Beyond
rag for agent memory: Retrieval by decoupling and aggregation.arXiv preprint arXiv:2602.02007,
2026.
Wei-Chieh Huang, Weizhi Zhang, Yuchen Wu, Yankai Chen, Eric Hanchen Jiang, Wooseong Yang,
Yiwei Yang, Henry Peng Zou, Hanrong Zhang, Ying Nian Wu, Haolun Wu, Kai-Wei Chang,
Philip S. Yu, Xue Liu, and Aylin Caliskan. Harness the memory: A holistic evaluation of memory
substrates in memory agents. InAdvances in Neural Information Processing Systems, 2026. URL
https://arxiv.org/abs/2608.15008.
Jiazheng Kang, Mingming Ji, Zhe Zhao, and Ting Bai. Memory os of ai agent. InProceedings of the
2025 Conference on Empirical Methods in Natural Language Processing, pp. 25972–25981, 2025.
Kuang-Huei Lee, Xinyun Chen, Hiroki Furuta, John Canny, and Ian Fischer. A human-inspired
reading agent with gist memory of very long contexts.arXiv preprint arXiv:2402.09727, 2024.
10

Preprint
Ruizhe Li, Licheng Zhang, Benfeng Xu, Mingxuan Du, Zheren Fu, and Weidong Chen. When your
agent opens the chat app: Agent-controlled search over raw chat logs rivals structured memory.
arXiv preprint arXiv:2608.12888, 2026.
Yucheng Li, Bo Dong, Frank Guerin, and Chenghua Lin. Compressing context to enhance inference
efficiency of large language models. InProceedings of the 2023 conference on empirical methods
in natural language processing, pp. 6342–6353, 2023.
Jiaqi Liu, Yaofeng Su, Peng Xia, Siwei Han, Zeyu Zheng, Cihang Xie, Mingyu Ding, and Huaxiu
Yao. Simplemem: Efficient lifelong memory for llm agents.arXiv preprint arXiv:2601.02553,
2026.
Nelson F Liu, Kevin Lin, John Hewitt, Ashwin Paranjape, Michele Bevilacqua, Fabio Petroni, and
Percy Liang. Lost in the middle: How language models use long contexts.Transactions of the
Association for Computational Linguistics, 12:157–173, 2024.
Adyasha Maharana, Dong-Ho Lee, Sergey Tulyakov, Mohit Bansal, Francesco Barbieri, and Yuwei
Fang. Evaluating very long-term conversational memory of llm agents. InProceedings of the 62nd
Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pp.
13851–13870, 2024.
Yasmine Omri, Ziyu Gan, Zachary Broveak, Robin Geens, Zexue He, Alex Pentland, Marian Verhelst,
Tsachy Weissman, and Thierry Tambe. Agent memory: Characterization and system implications
of stateful long-horizon workloads.arXiv preprint arXiv:2606.06448, 2026.
Charles Packer, Sarah Wooders, Kevin Lin, Vivian Fang, Shishir G Patil, Ion Stoica, and Joseph E
Gonzalez. Memgpt: Towards llms as operating systems.arXiv preprint arXiv:2310.08560, 2023.
Nils Reimers and Iryna Gurevych. Sentence-bert: Sentence embeddings using siamese bert-networks.
InProceedings of the 2019 conference on empirical methods in natural language processing and
the 9th international joint conference on natural language processing (EMNLP-IJCNLP), pp.
3982–3992, 2019.
Stephen Robertson and Hugo Zaragoza. The probabilistic relevance framework: Bm25 and beyond.
Foundations and trends® in information retrieval, 4(1-2):1–174, 2009.
Kimi Team, Yifan Bai, Yiping Bao, Y Charles, Cheng Chen, Guanduo Chen, Haiting Chen, Huarong
Chen, Jiahao Chen, Ningxin Chen, et al. Kimi k2: Open agentic intelligence.arXiv preprint
arXiv:2507.20534, 2025.
Noppanat Wadlom, Junyi Shen, and Yao Lu. Efficient LLM serving for agentic workflows: A data
systems perspective.arXiv preprint arXiv:2603.16104, 2026.
Jiahao Wang, Weiyu Xie, Mingxing Zhang, Boxin Zhang, Jianwei Dong, Yuening Zhu, Chen Lin,
Jingqi Tang, Yaochen Han, Zhiyuan Ai, et al. From prefix cache to fusion rag cache: Accelerating
llm inference in retrieval-augmented generation.Proceedings of the ACM on Management of Data,
4(1 (SIGMOD):1–28, 2026a.
Kuan Wang. Memdelta: Controlled baselines and hidden confounds in agent memory evaluation.
arXiv preprint arXiv:2606.29914, 2026.
Shihao Wang, Jiahao Chen, Yanqi Pan, Hao Huang, Yichen Hao, Xiangyu Zou, Wen Xia, Chongyang
Qiu, Wentao Zhang, and Pengfei Wang. ProphetKV: User-query-driven selective recomputation
for efficient KV cache reuse in retrieval-augmented generation. InProceedings of the 43rd
International Conference on Machine Learning, volume 306 ofProceedings of Machine Learning
Research, pp. 125415–125434, 2026b.
Tiannan Wang, Meiling Tao, Ruoyu Fang, Huilin Wang, Shuai Wang, Yuchen Eleanor Jiang, and
Wangchunshu Zhou. AI PERSONA: Towards life-long personalization of LLMs.arXiv preprint
arXiv:2412.13103, 2024.
Di Wu, Hongwei Wang, Wenhao Yu, Yuwei Zhang, Kai-Wei Chang, and Dong Yu. Longmemeval:
Benchmarking chat assistants on long-term interactive memory.arXiv preprint arXiv:2410.10813,
2024.
11

Preprint
Buqiang Xu, Yijun Chen, Jizhan Fang, Ruobin Zhong, Yunzhi Yao, Yuqi Zhu, Lun Du, and Shumin
Deng. Structmem: Structured memory for long-horizon behavior in llms. InProceedings of the
64th Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers),
pp. 122–146, 2026a.
Wujiang Xu, Zujie Liang, Kai Mei, Hang Gao, Juntao Tan, and Yongfeng Zhang. A-mem: Agentic
memory for llm agents.Advances in Neural Information Processing Systems, 38:17577–17604,
2025.
Xiucheng Xu, Bingbing Xu, Tian Xueyun, Zihe Huang, Rongxin Chen, Li Yunfan, and Huawei Shen.
Chain-of-memory: Lightweight memory construction with dynamic evolution for llm agents. In
Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume
1: Long Papers), pp. 11618–11631, 2026b.
Yuchen Xu, Yang Li, Yitao Yuan, Nengyuan Zhang, Yaojing Wang, Haoyu You, Xiaohan Hou,
Shaoke Fang, Mingrui Liu, Mufeng Liu, Chen Sun, Xia Zhu, Bingyang Liu, and Wenfei Wu.
AgentMesh: Toward redundancy- and barrier-free dataflow in multi-agent systems. InProceedings
of the 2026 ACM SIGOPS Annual Technical Conference, pp. 1180–1195, 2026c. doi: 10.1145/
3828523.3857023.
Jianxin Yan, Wangze Ni, Zhenxin Li, Jiabao Jin, Zhitao Shen, Haoyang Li, Jia Zhu, Peng Cheng,
Xuemin Lin, Lei Chen, et al. Qcfuse: Query-aware cache fusion via compressed view for efficient
rag serving.arXiv preprint arXiv:2606.05875, 2026.
An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang
Gao, Chengen Huang, Chenxu Lv, et al. Qwen3 technical report.arXiv preprint arXiv:2505.09388,
2025a.
Jingbo Yang, Bairu Hou, Wei Wei, Yujia Bao, and Shiyu Chang. KVLink: Accelerating large
language models via efficient KV cache reuse. InAdvances in Neural Information Processing
Systems, volume 38, pp. 133797–133824, 2025b.
Jiayi Yao, Hanchen Li, Yuhan Liu, Siddhant Ray, Yihua Cheng, Qizheng Zhang, Kuntai Du, Shan
Lu, and Junchen Jiang. CacheBlend: Fast large language model serving for RAG with cached
knowledge fusion. InProceedings of the Twentieth European Conference on Computer Systems,
pp. 94–109, 2025.
Hancheng Ye, Zhengqi Gao, Mingyuan Ma, Qinsi Wang, Yuzhe Fu, Ming-Yu Chung, Yueqian
Lin, Zhijian Liu, Jianyi Zhang, Danyang Zhuo, et al. Kvcomm: Online cross-context kv-cache
communication for efficient llm-based multi-agent systems.Advances in Neural Information
Processing Systems, 38:17882–17928, 2025.
Yanwei Yue, Guibin Zhang, Boci Peng, Xuanbo Fan, Jiaxin Guo, Qiankun Li, and Yan Zhang. Mem-
T: Densifying rewards for long-horizon memory agents. InProceedings of the 43rd International
Conference on Machine Learning, pp. 152283–152308, 2026.
Aohan Zeng, Xin Lv, Qinkai Zheng, Zhenyu Hou, Bin Chen, Chengxing Xie, Cunxiang Wang,
Da Yin, Hao Zeng, Jiajie Zhang, et al. Glm-4.5: Agentic, reasoning, and coding (arc) foundation
models.arXiv preprint arXiv:2508.06471, 2025.
Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody H Yu, Shiyi Cao,
Christos Kozyrakis, Ion Stoica, Joseph E Gonzalez, et al. Sglang: Efficient execution of structured
language model programs.Advances in neural information processing systems, 37:62557–62583,
2024.
Wanjun Zhong, Lianghong Guo, Qiqi Gao, He Ye, and Yanlin Wang. Memorybank: Enhancing large
language models with long-term memory. InProceedings of the AAAI conference on artificial
intelligence, volume 38, pp. 19724–19731, 2024.
Wei Zhou, Xuanhe Zhou, Shaokun Han, Hongming Xu, Guoliang Li, Zhiyu Li, Feiyu Xiong, and Fan
Wu. Are we ready for an agent-native memory system?arXiv preprint arXiv:2606.24775, 2026a.
Yongjie Zhou, Shuai Wang, Bevan Koopman, and Guido Zuccon. Reproducing lightmem: Naive rag
is just as good for memory management.arXiv preprint arXiv:2607.29104, 2026b.
12

Preprint
Qiming Zhu, Shunian Chen, Rui Yu, Zhehao Wu, and Benyou Wang. Tier-
Mem: Balancing compressed memory and raw evidence for long-horizon
agent memory. InThird Conference on Language Modeling, 2026. URL
https://proceedings.colm.cc/paper_files/paper/2026/hash/
6237474e5a1c58a193af179b2434a86e-Abstract-Conference.html.
13

Preprint
Appendix Contents
Page
A Experimental Setup and Implementation . . . . . . . . . . . . . . . . . . . . . . . . . . . .15
A.1 Models and Server-Side Setup . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 15
A.2 Datasets . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 15
A.3 Baselines . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 15
A.4 Evaluation Protocol . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 16
A.5 Hyperparameters . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 16
A.6 Agent Memory Configuration . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 17
B Supplementary Evaluation Details . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .19
B.1 Persistent KV Storage Accounting . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 19
B.2 Break-even with Recomputation . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 19
C Metric Definitions for the Motivation . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .22
C.1 First-Gold Mean Reciprocal Rank . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 22
C.2 Token Surprisal and Its Concentration . . . . . . . . . . . . . . . . . . . . . . . . . . . . 22
D KV Reuse: Implementation and Cost . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .23
D.1 KV Reuse Procedure . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 23
D.2 RoPE Correction . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 26
D.3 Selection Across Different Tokenizers . . . . . . . . . . . . . . . . . . . . . . . . . . . . 27
14

Preprint
A EXPERIMENTALSETUP ANDIMPLEMENTATION
We describe component-study settings, benchmark protocols, and baseline implementations. Main-
table and diagnostic configurations are identified separately where they differ.
A.1 MODELS ANDSERVER-SIDESETUP
Models.Qwen3-8B (Yang et al., 2025a) is the default model for both inference and construction for
our component studies. It constructs summaries and answers questions from the retrieved evidence.
The summary study in Figure 2 varies construction- and inference-model sizes. The main comparison
table evaluates three inference backbones—Qwen3-8B, GLM-4.5-Air (Zeng et al., 2025), and Kimi-
K2.6 (Team et al., 2025). The selector model is Qwen2.5-0.5B. The semantic judging protocol and
default parameters appear in Appendices A.4 and A.5.
Server-side configuration.The available server-side hardware is listed in Table 5; the host runs
Ubuntu 22.04. Benchmark generation and semantic judging use separate endpoints.
A.2 DATASETS
LoCoMo.LoCoMo (Maharana et al., 2024) evaluates memory over 10 multi-session conversations.
We use 1,540 non-adversarial questions covering single-hop, multi-hop, temporal, and open-domain
reasoning. Individual diagnostic studies use subsets determined by the availability of valid evidence
annotations or judgments; their sample sizes and exclusions are specified with their results. To-
ken counts depend on the tokenizer and history serialization and are reported separately for each
measurement.
LongMemEval.LongMemEval (Wu et al., 2024) evaluates information extraction, multi-session
reasoning, temporal reasoning, knowledge updates, and abstention. The main comparison uses
LongMemEval-S (LME-S). Component and supporting studies also use LongMemEval-O (LME-O),
with the same 500 questions:LongMemEval-Oretains the evidence sessions, whereasLongMemEval-
Sincludes additional conversation history. Comparing the two measures performance with and
without that additional retrieval and reading burden; it does not isolate memory representation quality.
The raw-history analysis in Appendix C.2 uses the S variant.
HaluMem.HaluMem (Chen et al., 2025) evaluates hallucination resistance of memory systems
at the operation level: memory extraction, memory update, and memory question answering. Each
of 20 simulated users carries a persona-grounded history of roughly 70 sessions ( ∼160K tokens per
user, 3,467 questions in the Medium version we use), interleaving factual dialogues with distractor
content; questions span fact recall, dynamic updates, multi-hop inference, and conflict resolution.
For the main comparison (Table 2), each question is anchored to the session in which it is asked,
and systems may retrieve only from that session’s causal past, testing whether memory construction
preserves correct facts under interleaved distractors and updates. The information-theoretic analysis
(§C.2) additionally scores each user’s full concatenated history as one unit.
A.3 BASELINES
The baselines differ in their stored memory units and retrieval procedures. We retain those procedures
in the reproduced configurations rather than replacing every system’s retriever with the retrieval stack
of FlashMem. The descriptions below distinguish benchmark evaluation from the earlier localization
study, whose system coverage is narrower.
Raw-turn RAG.Raw RAG retrieves directly from benchmark turns without memory construction.
LightMem.LightMem (Fang et al., 2026) organizes memory through compression, short-term
summarization, and long-term consolidation. In the reproduced configuration, turns are rewritten
into self-containedfact entriesthat serve as both its first-layer memory and its dense-retrieval
inference-time pool; every entry records its source turn.
15

Preprint
A-MEM.A-MEM (Xu et al., 2025) constructs notes containing a contextual description, keywords,
and tags. Insertion links a note to related notes and may update their attributes. Inference-time
retrieval searches the note contents and indexed attributes; our HaluMem harness uses MiniLM
embeddings and retrieves the top 10 notes.
MemoryOS.MemoryOS (Kang et al., 2025) maintains short-term interactions, mid-term session
memory, and long-term user and assistant information. Inference retrieves from these tiers into one
inference prompt. The baseline retains its own update and retrieval procedures, including its MiniLM
embedding configuration in the HaluMem reproduction.
StructMem.StructMem (Xu et al., 2026a) organizes events and their relationships in a hierarchy.
The reproduced configuration builds first-layerevent itemsand second-stagesession summaries, each
covering the items of one session; inference retrieves both through independent dense retrievals into a
single inference prompt. The localization-study configuration retrieves 60 entries and five summaries.
SimpleMem.SimpleMem (Liu et al., 2026) constructsatomic factswith resolved references and
timestamps, merges related context, and plans retrieval for each query. It is included in the benchmark
comparisons; our HaluMem harness wraps the released implementation to count construction and
inference model usage, using its configured Qwen3-Embedding-0.6B embedding endpoint. The
localization study evaluates LightMem and StructMem memory pools only.
A.4 EVALUATIONPROTOCOL
Metrics.We report normalized token-level F1 and semantic accuracy judged against the reference
answer. Logical token usage counts model input and output separately for construction and inference;
inference usage covers model calls from evidence retrieval through answer generation. Construction
prefill counts fresh and recomputed target positions separately from logical input tokens.
Judge.Accuracy is judged by GLM-5.3 under a single-field JSON constraint, using the decoding
settings in Table 5. The judge is method-blind: it sees only the question, reference, and candidate
answer. The evaluation uses the prompt below. Historical component studies identify their paired
judgment batches and sampling units alongside their results; absolute scores from separate runs are
not treated as interchangeable. The system prompt:
You are a strict, method-blind evaluator of question answering. Judge
only whether the candidate answer is semantically correct according to
the question and reference answer. Do not infer which system produced
it.
The user template instantiates the question, reference, and candidate under the following rules:
Decide whether the candidate answer is correct.
Rules: 1. Accept concise paraphrases, equivalent names, equivalent
date/number formats, and a correct answer embedded in harmless extra
explanation. 2. Reject a wrong person, entity, event, date,
ordering, count, amount, or polarity; a contradiction; a refusal when
the reference answers the question; or an answer missing a required
list item, comparison, calculation, or event. 3. Extra text is
harmless only if it does not add a materially false answer claim. 4.
For open-ended preference or recommendation questions, the answer need
not copy every example in the reference, but it must correctly use the
core personal information required by the reference. 5. Treat the
reference as the scoring ground truth. Do not use outside knowledge.
Return exactly one JSON object with one boolean field and no other
text: {"correct": true} or {"correct": false}
A.5 HYPERPARAMETERS
Table 5 lists the component-study settings for FlashMem and the semantic judge. It does not impose
the same decoding or retrieval configuration on every baseline. In particular, BGE-M3, hybrid
16

Preprint
retrieval, and cross-encoder reranking describe our pipeline; the localization study uses MiniLM, and
the HaluMem baseline harnesses retain their configured embedding models. Historical component
studies specify their own budgets and controls alongside their results. Our serving stack is developed
on SGLang (Zheng et al., 2024). The recorded baseline settings include the following: A-MEM
retrieves the top k= 10 notes per query; MemoryOS caps short-term memory at 5 turns and mid-term
memory at 2,000 entries; LightMem compresses with rate r= 0.6 and admits turns into its short-term
buffer at a threshold ofth = 512tokens.
Table 5: Component-study configuration of FlashMem and the semantic judge. Main-table settings
and individual diagnostic studies may differ.
Category Setting
Default decoding (inference / construction / judge)
Temperature 0
Top-p1
Random seed 42
Inference max output tokens 512
Construction max output tokens 16,000
Judge max output tokens 8,192
Thinking mode Disabled
Retrieval (ours)
Embedding model BGE-M3
Cross-encoderbge-reranker-v2-m3
Summary candidatesk m 40
Construction (ours)
Segment size≤48 sources or 10,000 source tokens
Source grouping Adjacent canonical units in pairs
Server-side execution
Hardware 8×NVIDIA H20 (96 GB)
Host memory 1.9 TB
CPU 2×Intel Xeon Platinum 8457C
A.6 AGENTMEMORYCONFIGURATION
Construction.Within each session, adjacent canonical source units are grouped in pairs and
segmented under the limits in Table 5. The construction model returns item bodies, source identifiers,
and omission records. The parser validates identifiers, removes omission labels for cited sources, and
records otherwise unaccounted sources. Deterministic postprocessing attaches source metadata and
extracts exact-value strings, including numbers, units, and URLs, from each item body.
Memory reading.The Read operation in Equation 1 retrieves and assembles evidence as specified
in Equation 4. It first uses hybrid retrieval and cross-encoder reranking to select complete memory
summaries under target budget βm. The source identifiers of the summaries retained in Sqdefine
a deduplicated pool Hqof original source units. The same query then retrieves and reranks up to
khraw candidates within this pool; an empty pool yields no raw candidates. Summary rendering
Amtakes the selected set Sq; raw-window assembly Ahtakes the query, raw candidates, and budget
βh. Algorithm 1 specifies both whole-item summary selection and raw-window assembly. Budgets
count the complete rendered evidence, including timestamps and speaker labels. The highest-ranked
summary is retained in full if it alone exceeds the cap; subsequent non-fitting items are skipped. Raw
windows are verbatim contiguous source spans, admitted only when the complete raw section fits its
cap. Relevance ties follow source and span order; each view is rendered chronologically.
Inference.The evidence Eqreturned by Read is passed to the inference model, implementing
a=F θ(q, E q)in Equation 1. The prompt separates summaries, original evidence, question time,
and the question, followed by an explicit answer delimiter. One generation produces the answer.
Selector-guided KV selection adds the forward pass described in Section 5.2.
17

Preprint
Algorithm 1FlashMem: Memory Construction, Reading, and Answer Generation
Input: Construction model Fc, inference model Fθ, instructions πc, πi; candidate limits km, kh; token budgets
βm, βh
Output:Updated summariesMon construction; evidenceE qfrom READ; answerafrom INFER
1:functionCONSTRUCTMEMORY(H new,M)
2:foreach chronological segmentB jofH newdo
3:∆M j←F c(πc∥Bj)▷One construction-model generation
4: Validate source identifiers and attach metadata to∆M j
5:M ← MU∆M j ▷Append complete items
6:end for
7:returnM▷Keep the original history as text
8:end function
9:functionREAD(q,D t;β)
10:(M t,Ht)← D t;(βm, βh)←β
11:D m←RETRIEVEANDRERANK(q,M t, km)
12:S q← ∅
13:foreach itemminD m, in decreasing relevance orderdo
14:if|A m(Sq∪ {m})| ≤β mormis the first itemthen
15:S q←S q∪ {m}▷Retain whole items; skip other non-fitting items
16:end if
17:end for
18:H q←S
m∈S qSrc(m)▷Source units cited by selected summaries
19:D h←RETRIEVEANDRERANK(q,H q, kh)
20:returnE q←A m(Sq)∥ASSEMBLERAW(q, D h;βh)▷Equation 4
21:end function
22:functionASSEMBLERAW(q, D h;βh)▷ImplementsA h
23:R q← ∅
24: Score each spanv ijin each candidate sourcei∈D hbyr(q, v ij)
25:j⋆
i←arg max jr(q, v ij)andp i←r(q, v ij⋆
i)for each sourcei
26:foreach sourceiin decreasingp ido
27:if|Render(R q∪ {v ij⋆
i})| ≤β hthen
28:R q←R q∪ {v ij⋆
i}▷InitializeW i= [j⋆
i, j⋆
i]
29:end if
30:end for
31:repeat
32:R old←R q
33:foreach sourceirepresented inR q, in the same priority orderdo
34:R q←EXTENDIFFITS(R q, i, q, β h)
35:end for
36:untilR q=R old
37:returnRender(R q)▷Chronologically ordered raw windows
38:end function
39:functionINFER(q,D t)
40:E q←READ(q,D t; (βm, βh))
41:X q←π i∥Eq∥q
42:returna←F θ(Xq)▷One generation; KV execution in Algorithm 2
43:end function
Complete procedure.Algorithm 1 separates CONSTRUCTMEMORY, READ, and INFER. Con-
struction updates the summary store once per new segment while retaining the original history as
text, yielding the state Dt= (M t,Ht)at query time. READreturns Eq; INFERuses it in one
answer-generation call. The helper RETRIEVEANDRERANKimplements Rthrough hybrid search
and cross-encoder reranking over the supplied pool: Mtfor summaries, then Hqfor source evidence.
Here, Src(m) resolves the source identifiers recorded during construction to original units in Ht;
set union removes duplicates. The operator Amrenders selected summaries, and ASSEMBLERAW
implements Ah, returning rendered raw windows. Both AmandRender order their inputs chrono-
logically and include source metadata; all budget checks count these fully rendered inference-model
tokens. The prompt Xqmakes explicit the fixed instructions and serialization suppressed in Fθ(q, E q).
For each represented source, EXTENDIFFITStests the two adjacent boundary spans in decreasing
reranker score and accepts at most one fitting extension per round; ties follow source and span order.
18

Preprint
B SUPPLEMENTARYEVALUATIONDETAILS
This appendix details the persistent-cache accounting and execution-cost analysis in Section 6.
B.1 PERSISTENTKV STORAGEACCOUNTING
Figure 10 converts memory-pool token counts into persistent cache capacity for each inference
model, including target KV and selector keys for FlashMem. Raw-history and memory counts use
the corresponding inference-model tokenizer. MemoryOS counts one page per source conversation
record to avoid duplicating the same record across storage tiers. Partial pools are completed using
the mean tokens per completed sample and the full sample count. Missing pools use the mean
memory/raw ratio from available pools for the same dataset and method, falling back to the same
model and method.
For a pool containing Nθtarget-model tokens, target KV occupies Nθbθbytes. Under BF16, bθis
147,456 for Qwen3-8B, 188,416 for GLM-4.5-Air, and 70,272 for Kimi-K2.6 with compressed MLA.
FlashMem additionally retains the selector’s keys at layers Lfor all cached selector tokens, not only
the positions selected for recomputation. Its total persistent capacity is
CFlashMem =N θbθ+N ϕbϕ, b ϕ= 2|L|H ϕ,KVdϕ,
where Nϕuses the selector tokenizer, Hϕ,KV is its number of KV heads, and the factor of two is the
BF16 bytes per element. Only keys are retained for the selector. For Qwen2.5-0.5B with the later 12
layers, two KV heads, and head dimension 64,b ϕ= 3,072bytes per selector token.
Figure 10 estimates the selector term using Nϕ≈N θ, giving CFlashMem ≈N θ(bθ+ 3,072) . This
equal-token-count approximation yields the extra storage ratios in Table 1: 2.08%, 1.63%, and
4.37% for the three targets, respectively; actual overhead scales with Nϕ/Nθ. The table isolates
this component, which is also included in Figure 10. Raw-history caching and the other memory
methods use target KV only. For Nrawraw-history tokens, the FlashMem reduction is therefore
1−C FlashMem /(N rawbθ), rather than the memory/raw token reduction alone. Capacities are reported
in GiB (230bytes); raw text and retrieval indices remain stored separately.
B.2 BREAK-EVEN WITHRECOMPUTATION
Cumulative cost and break-even query count.Consider a fixed collection of conversations whose
memory is constructed once and reused for subsequent queries. Let Q∈Z ≥0be the total number
of queries served over this collection, Bm≥0 the one-time construction cost of method m, and
cm,q≥0its cost of inference for queryq. The cumulative cost is
Cm(Q) =B m+QX
q=1cm,q.(6)
For the projection, we hold the mean per-inference cost cmfixed as Qvaries, giving Cm(Q) =
Bm+Qc m. Raw RAG is the reference method, with no memory-construction cost, B0= 0, and
mean inference costc 0>0, soC 0(Q) =Qc 0. The cumulative savings relative to raw RAG are
Sm(Q) =C 0(Q)−C m(Q) =Q(c 0−cm)−B m.(7)
Thus construction is amortized when recurring query savings cover its initial cost, i.e., Sm(Q)≥0 .
ForB m>0, define the break-even threshold on the continuous cost curves by
Q∗
m:= inf{x≥0 :B m+xc m≤xc 0}=

Bm
c0−cm, cm< c0,
+∞, c m≥c0,(8)
where inf∅= +∞ . A finite Q∗
mis the intersection of the two curves; method mis strictly cheaper
forQ > Q∗
m. When Q∗
mis finite, the smallest integer query count with Cm(Q)≤C 0(Q)is⌈Q∗
m⌉,
and the first strictly cheaper count is ⌊Q∗
m⌋+ 1 . The figures report the continuous threshold, rounded
to the nearest query. ForQ >0, the normalized cumulative cost is
rm(Q) =Cm(Q)
C0(Q)=Bm
Qc0+cm
c0,(9)
withr m(Q)≤1indicating that construction has been amortized.
19

Preprint
0 1,000 2,000 3,000
Queries0102030405060Cumulative cost (M token-equivalents)
(a) Before recomputation
0 1,000 2,000 3,000
Queries04812162024
(b) After recomputationLightMem
StructMemMemoryOS
A-MEMSimpleMem
Raw RAG
Figure 11:Cumulative cost before and after recomputation.LoCoMo, Qwen3-8B, under the
conditional cost model described here. The panels share the query range but use different vertical
scales. Colors identify methods consistently across panels. The black line is raw RAG; each
intersection marks Q∗
m, beyond which the method costs less. Query counts beyond the 1,540-question
workload extrapolate constant mean inference cost.
Cost units and workload.We instantiate this model using the rounded base Qwen3-8B/LoCoMo
entries in Table 2. Costs are token-equivalent units, with executed prefill and output tokens weighted
equally. Let bmbe the sum of the reported construction input and output counts. Under the assumption
that these counts are per-conversation means, we use Bm= 10b mfor the 10-conversation collection.
Inference input and output counts determine cm, with c0= 3,622 for raw RAG. The evaluated
workload contains Qeval= 1,540 queries in total; a method amortizes construction within this
workload if Q∗
m≤Q eval. The collection is held fixed as Qincreases, with no further memory
construction or updates included in this projection.
Applying our recomputation to other memory pipelines.Figure 11 compares five external
pipelines using the construction-prefill projections in Figure 7(a), with 30% recomputation for
these pipelines. Let PmandP′
m= 0.3P mdenote construction-prefill token counts, treated as
per-conversation quantities, before and after recomputation, and tmandt′
mthe reported mean per-
round answer-generation times. We compare the baseline with construction reuse alone and with a
combined construction-and-inference projection, assuming the execution measurements apply to the
same workload as the base costs:
Cconstr
m (Q) =eBm+Qc m,eCm(Q) =eBm+Qec m,
whereeBm=B m−10(P m−P′
m)andecm=cm(t′
m/tm). The construction-only case leaves inference
cost unchanged; the combined case assumes that the answer-generation latency ratio transfers to the
token-equivalent inference-cost proxy. Construction output is unchanged, and common-prefix hits
are not counted again.
Break-even outcomes.Under the combined projection, the number of methods with finite crossings
increases from two to four. MemoryOS and A-MEM newly become amortizable; LightMem and
StructMem already have finite crossings and reach them earlier. Within the 1,540-query workload,
the number breaking even rises from one to three: LightMem, StructMem, and MemoryOS, with
normalized costs of 0.41, 0.55, and 0.87. A-MEM needs more queries, remaining at 1.25 within the
workload. SimpleMem still has no finite crossing because its projected inference cost is about 6,357
units, above raw RAG’s 3,622.
The role of recurring query savings.Construction reuse alone reduces the LightMem and Struct-
Mem crossings to approximately 935 and 2,191 queries; only LightMem falls below raw RAG at
1,540 queries. It cannot create a finite crossing when a method’s inference cost remains higher than
raw RAG’s. The base FlashMem configuration already crosses at about 258 queries and costs 0.42 ×
raw RAG at this workload; the before/after comparison here is restricted to the five external pipelines
with construction-prefill projections.
20

Preprint
Scope of the projection.The recomputation curves are conditional cost projections. Scaling query
cost by the mean answer-generation latency ratio assumes proportional changes in these two quantities;
it does not measure a reduction in logical inference tokens or monetary cost. The projection uses the
reported construction totals, assumes the per-conversation aggregation and workload correspondence
specified above, omits additional cache setup cost, and keeps raw RAG unaccelerated. Query counts
beyond Qevalextrapolate the same mean inference costs. The break-even thresholds therefore describe
this cost model for a fixed collection rather than measured end-to-end lifecycle savings.
21

Preprint
C METRICDEFINITIONS FOR THEMOTIVATION
C.1 FIRST-GOLDMEANRECIPROCALRANK
Retrieval units and gold evidence.Figure 4 ranks raw turns and LightMem fact entries in separate
pools within each LoCoMo conversation. A raw turn isgoldif annotated as evidence for the question;
an entry is gold if its recorded source turn is annotated. Multiple entries can share a gold source.
This criterion measures source-linked localization, without guaranteeing that an entry retains the
answer-relevant details.
Ranking.BM25 uses lexical matching with k1= 2.2 ,b= 0.75 , and a fixed stopword list (Robert-
son & Zaragoza, 2009). Dense retrieval uses cosine similarity between question and unit embeddings
from the same MiniLM sentence encoder (Reimers & Gurevych, 2019). Hybrid retrieval uses recipro-
cal rank fusion (Cormack et al., 2009), assigning each unit score 1/(60 +r dense) + 1/(60 +r BM25 ).
Here, the two ranks are one-based; all rankings use fixed tie-breaking.
Metric and aggregation.For question q, letrqbe the one-based rank of the first gold unit in the
retrieved list. First-gold mean reciprocal rank (MRR) is
MRR(Q) =1
|Q|X
q∈QRR(q),RR(q) =1/rq,if a gold unit is retrieved,
0,otherwise.(10)
The set Qcontains the questions for a representation, retriever, and distance group; higher MRR
indicates earlier gold retrieval. Evidence distance is the session-index gap from the final session
to the earliest annotated gold evidence, grouped into 1–5, 6–10, 11–15, 16–20, 21–25, and 26–31
sessions. The raw-turn and fact-entry cohorts contain 1,533 and 1,531 category 1–4 questions. Group
membership, pool size, and gold multiplicity can differ, so the comparisons are descriptive.
C.2 TOKENSURPRISAL ANDITSCONCENTRATION
History units and scoring context.Figure 3 uses 10 LoCoMo conversations, 500 LongMemEval-
S question-specific haystacks, and 20 HaluMem-Medium user histories. Turns are serialized as
{speaker}: {text} and joined by newlines, without chat templates, padding, or control
tokens. Frozen Qwen3-8B in bf16 scores each tokenized history H= (x 1, . . . , x N)with teacher
forcing and no generation. Each chunk contains up to 2,048 new tokens plus the preceding chunk’s
last token when available. Model state is otherwise reset, so each token sees only its chunk prefix,
not the entire preceding history.
Token surprisal.Following the token-level self-information measure of Li et al. (2023), the
surprisal of observed tokenx iis
si=−log2pθ(xi|ci),(11)
where pθis the next-token distribution and cithe visible prefix, including the carried token. Less
predictable tokens have higher surprisal, measured in bits. Without an inserted beginning-of-sequence
token, the first history token is unscored; every later token is scored once. All fractions and sums use
the scored setI, withN s=|I|.
Concentration curve and 90% coverage.Sort a history’s scored values in descending order,
s(1)≥ ··· ≥s (Ns). For positive total surprisal andr∈[0,1], define
C(r) =P⌈rNs⌉
j=1s(j)P
i∈Isi, C(0) = 0.(12)
Thus, C(r) is the surprisal share carried by the highest-scoring fraction rof tokens, using scores
from their original contexts. An individual history’s 90% coverage is the smallest k/N swith
C(k/N s)≥0.9 . The figure plots the unweighted mean of C(r) across histories on a uniform
100-point grid, with a 25th–75th percentile band. Its legend’s r90is the 0.9 crossing of themean
curve, linearly interpolated between grid points, rather than the mean of per-history thresholds. These
measures describe model-dependent predictability; they do not guarantee evidence preservation after
token removal.
22

Preprint
D KV REUSE: IMPLEMENTATION ANDCOST
This appendix details selector scoring, top- kselection, cross-tokenizer alignment, and the resulting
selective KV updates.
D.1 KV REUSEPROCEDURE
Algorithm 2 gives the shared procedure for construction and inference calls. As in Section 5.2,
Idenotes selected target positions and Rtheir eligible candidate set. For execution, Ucontains
mandatory or uncached positions, Pcontains directly reusable positions, and S=I∪ U contains
all positions processed by the target. Persistent target-cache entries are denoted by E. Loading the
entries used by one call forms the assembled call-local cache KVcached; selective updates produce
KVupdated. The target has Lθlayers. Each target cache entry records a segment g’s per-layer
KV rows and original preceding text γ0(g);γX(g)is its preceding text in the current prompt. For
summary entries, γ0(g)is the fixed inference instruction. Compatible entries must match the model
checkpoint, tokenizer, positional encoding, and cache format. Mandatory inputs and cache misses
enterU; inference calls include raw evidence, assembly metadata, and the query suffix in this set.
Among other positions, matching preceding text permits direct reuse in P; changed text produces
candidates R. A match is exact only for states originally obtained by full prefill; entries inherited
from approximate execution remain approximate.
Selector-key preparation and scoring.During the same offline stage that builds a chunk’s target
KV cache, we encode its text with Fϕand retain selector keys only at layers L. These keys are stored
alongside the corresponding target entry as a separate model-specific cache. A missing selector-key
entry must be prepared before that chunk can be scored; the cache-hit cost analysis assumes this
preparation has already occurred. Online, the selector processes only task text τ. For inference, τis
the user question; for construction, it is a single-sentence question expressing the task objective. This
question guides selection, while the target prompt Xretains the full construction instructions. For
scoring, the assembled chunk keys and task queries use a consistent position convention, with the
task located after the scored chunks. The corresponding RoPE rotation is adjusted at each scoring
layer; this aligns coordinates without adding cross-chunk context to the cached representations. Let
mdandndbe the numbers of task tokens and assembled cached selector tokens, respectively. The
selector has Hϕquery heads of query–key dimension dϕ. At layer ℓ, letQ(ℓ)
ϕ,h∈Rmd×dϕcontain
the task queries and K(ℓ)
ϕ,h∈Rnd×dϕcontain the aligned cached keys associated with query head h.
For grouped-query attention, this association uses the corresponding KV head without materializing
repeated keys. We expand Equation 5 into attention weights and token scores:
A(ℓ)
ϕ,h= softmax row 
Q(ℓ)
ϕ,h(K(ℓ)
ϕ,h)⊤
p
dϕ!
,
sϕ(j) =1
|L|H ϕmdX
ℓ∈LHϕX
h=1mdX
u=1A(ℓ)
ϕ,h[u, j], j= 1, . . . , n d.(13)
Each row is normalized over all assembled cached keys, before eligibility filtering. These products
are used only for scoring: cached document keys and values do not participate in the selector’s online
hidden-state propagation.
Selection and tokenization.ALIGNTOSELECTORmaps eligible target positions Rto cached
selector-token positions Rdthrough source-text offsets. We set k=⌊ρ|R d|⌋and select the khighest-
scoring candidates to obtain Id⊆ R d. ALIGNTOTARGETmaps their text intervals to overlapping
eligible target tokens, yielding I⊆ R (Section D.3). Mandatory positions do not consume this
budget. Different token boundaries can change the realized target-token fraction, reported as |I|/|R|
for nonemptyR. The selected set is shared across target layers.
Positional alignment and cache updates.For rotary positional embeddings, a cached key k(ℓ)
0
originally encoded at positionp 0is moved to positionpby
ek(ℓ)
p=R(p)R(p 0)−1k(ℓ)
0,ev(ℓ)
p=v(ℓ)
0,(14)
23

Preprint
where R(p) is the rotary transformation applied per head. Appendix D.2 gives its derivation and
conditions. Under the same RoPE convention, this changes the stored key’s explicit positional
rotation; it does not recover interactions with the new preceding context. The target initializes
active positions S=I∪ U from its own embeddings and updates them at each layer, with causal
attention over the assembled cache. Selected positions still attend to unrecomputed cached states,
so this execution remains approximate. Updates affect only the call-local cache; persistent entries
remain unchanged. Construction and inference calls use the same selector selection, alignment, and
sparse-update operations with their respective target model and prompt.
K/V positions
Query positions
A
B
U
A
B
U
A
B
U
A
B
U
(a) Full attention
(b) Full reuse
(c) Selective recomputation
Recomputed
Cached context
Fresh
Missing context
Figure 12: Attention with independently cached segments AandBand fresh input U. Direct reuse
omits interactions from BtoA(hatching); selective recomputation reevaluates selected query rows
over their causal context. Fresh input Uis processed in full in every setting. Cached blocks depict
their original encoding context.
24

Preprint
Algorithm 2FlashMem: KV Reuse with a Lightweight Selector for Construction and Inference Calls
Input: Assembled prompt X; task text τ; mandatory-input segments; target Fθ, selector Fϕ; target entries E;
selector-key entriesE ϕ; ratioρ∈[0,1]
Output:Generated outputy(answerafor inference) and call-local target cacheKVupdated
1:P ← ∅;R ← ∅;U ← ∅
2:foreach segmentgofX, occupying target positionsJ gdo
3:ifgis a mandatory input or no compatible entryE[g]existsthen
4:U ← U ∪J g ▷Mandatory inputs and cache misses
5:else ifγ 0(g) =γ X(g)then
6:P ← P ∪J g ▷Exact context match
7:else
8:R ← R ∪J g ▷Unchanged text, changed context
9:end if
10:end for
11:I← ∅
12:ifR ̸=∅then
13: Prepare missing chunk keys inE ϕat layersL
14:R d←ALIGNTOSELECTOR(X,R,E ϕ)
15:K ϕ←ASSEMBLESELECTORKEYS(X,E ϕ,L)
16:Q ϕ←QUERYPREFILL(F ϕ, τ,L)▷Encode task text only
17: AlignQ ϕ, Kϕto the scoring positions
18:s ϕ←SCORECACHEDKEYS(Q ϕ, Kϕ)▷Equations (5) and (13)
19:k← ⌊ρ|R d|⌋
20:I d←TOPK(s ϕ,Rd, k)
21:I←ALIGNTOTARGET(I d,Eϕ, X)∩ R
22:end if
23:S ←I∪ U▷Mandatory inputs include the final prompt position
24:KVcached←LOADTARGETROWS(E,P ∪ R)
25:{(eK(ℓ)
θ,eV(ℓ)
θ)}Lθ
ℓ=1←ALIGNTOPROMPT(KVcached, X)▷Equation (14); values unchanged
26:H[S]←Embed θ(X[S])
27:forℓ= 1, . . . , L θdo
28:(K(ℓ)
θ,new, V(ℓ)
θ,new)←TARGETKV(ℓ, H[S],S)
29:( bK(ℓ)
θ,bV(ℓ)
θ)←(eK(ℓ)
θ,eV(ℓ)
θ)▷Aligned cached rows
30:( bK(ℓ)
θ[S],bV(ℓ)
θ[S])←(K(ℓ)
θ,new, V(ℓ)
θ,new)
31:H[S]←TARGETLAYER(ℓ, H[S], bK(ℓ)
θ,bV(ℓ)
θ,S)▷Causal attention
32:end for
33:KVupdated← {(bK(ℓ)
θ,bV(ℓ)
θ)}Lθ
ℓ=1
34:y←DECODE(F θ, H[|X|], KVupdated)
35:return(y, KVupdated)▷Persistent entries remain unchanged
25

Preprint
D.2 ROPE CORRECTION
When independently cached chunks are assembled into a new prompt, their keys must use the positions
assigned by the assembled sequence. We first show that successive rotary positional transformations
compose by adding their position offsets, then derive the correction and illustrate it with a two-chunk
example.
Definition.Let ¯k∈Rddenote the rotary coordinates of an unrotated key, where dis even. We
write adjacent coordinate pairs for clarity; a split-half implementation is equivalent up to a fixed
permutation. For a fixed frequency schedule, define
θi=b−2(i−1)/d, i= 1, . . . , d/2,θ= (θ 1, θ1, . . . , θ d/2, θd/2),(15)
wherebis the model’s RoPE base (conventionally10,000). Define the pairwise rotation operator
J¯k= (− ¯k2,¯k1,−¯k4,¯k3, . . . ,− ¯kd,¯kd−1), J2¯k=− ¯k.(16)
The rotary encoding at positionsis
RoPE( ¯k, s) = ¯k⊙cos(sθ) + (J ¯k)⊙sin(sθ) =R(s) ¯k,(17)
where ⊙denotes elementwise multiplication and R(s) is the corresponding block-diagonal rotation
matrix. Sine and cosine act coordinatewise. Their entries are identical within each coordinate pair, so
multiplication by either vector commutes withJ.
Composition of position offsets.Let cj= cos(s jθ)andtj= sin(s jθ)forj∈ {1,2} . After the
first transformation, k′=¯k⊙c 1+ (J¯k)⊙t 1, and hence Jk′= (J ¯k)⊙c 1−¯k⊙t 1. Applying the
second transformation gives
RoPE(k′, s2) =k′⊙c2+ (Jk′)⊙t 2
=¯k⊙c 1⊙c2+ (J¯k)⊙t 1⊙c2
+ (J¯k)⊙c 1⊙t2−¯k⊙t 1⊙t2
=¯k⊙(c 1⊙c2−t1⊙t2) + (J ¯k)⊙(t 1⊙c2+c1⊙t2)
=¯k⊙cos((s 1+s2)θ) + (J ¯k)⊙sin((s 1+s2)θ)
= RoPE( ¯k, s1+s2).(18)
The penultimate equality follows from the sine and cosine addition identities. Thus R(s2)R(s 1) =
R(s1+s2)andR(s)−1=R(−s).
Correcting a cached key.Suppose kp0=R(p 0)¯kwas cached at position p0and is now placed at
positionp. Removing the old rotation and applying the new one yields
ekp=R(p)R(p 0)−1kp0=R(p−p 0)kp0=R(p) ¯k.(19)
For a queryq u=R(u)¯qat positionu, orthogonality gives
q⊤
uekp= ¯q⊤R(u)⊤R(p)¯k= ¯q⊤R(p−u) ¯k,(20)
which restores the relative positional rotation for the new coordinates. Values and nonrotary coordi-
nates remain unchanged.
Example.Use one-based positions and consider the assembled sequence X[1 : 8] = [S;C 1;C2],
where the system prefix Soccupies position 1, C1occupies positions [2,3,4] , and C2occupies
positions [5,6,7,8] . During independent preprocessing, each chunk follows the same prefix: [S;C 1]
assigns C1positions [2,3,4] , whereas [S;C 2]assigns C2positions [2,3,4,5] . When assembling their
caches after a single copy ofS, the positions ofC 1are unchanged. Every key ofC 2moves forward
by three:
(p0, p)∈ {(2,5),(3,6),(4,7),(5,8)}, ekp=R(3)k p0.(21)
The same correction is applied at each layer and attention head, using the corresponding model’s
rotary parameters.
26

Preprint
Application and scope.Target keys and selector keys use their respective models’ rotations, and
task queries are aligned to the same scoring coordinates as the keys they attend to. Updates use
request-local buffers, preserving persistent cache entries. The constant-offset identity assumes that
the old and new encodings use the same fixed frequency schedule. If the schedule changes, use
Rnew(p)R old(p0)−1instead. This correction changes the explicit positional rotation of a stored key;
it does not reconstruct hidden-state dependencies on the new preceding context and therefore does
not make independently cached states equivalent to a full prefill of the assembled prompt.
D.3 SELECTIONACROSSDIFFERENTTOKENIZERS
The selector chooses text regions; the target recomputes its own tokens covering those regions.
Figure 13 illustrates this transfer. All cached and recomputed KV states belong to the target.
Selector tokens
Text offsets
Target tokensd1 d2 d5 d3 d41. Select recomputed tokens
0 4 9 122. Merge into source span[4,9)
t1
[0,3)t4
[10,12)t2
[3,6)t3
[6,10)
3. Include both overlapping target tokens
Selector selection:2/5−→Target recomputation:2/4 = 50%
Figure 13:Mapping selection through shared text.Illustrative token boundaries; all four target
tokens are eligible ( |R|= 4 ). The two selected selector tokens cover [4,9) . Both overlapping target
tokens are recomputed in full, including their boundary portions outside the selected span. Each
target token counts once.
A common text coordinate system.Let Tbe the serialized source text of the assembled prompt X,
and let Lbe its length in a fixed offset unit, either bytes or characters. All offsets below refer to this
same text and unit, before any tokenizer-specific normalization. Let nbe the number of target tokens
inX, and let Jd⊆ {1, . . . , n d}index the assembled cached selector tokens with valid source-text
offsets. For j∈ J d, write Dj= [a j, bj); for an eligible target position i∈ R ⊆ {1, . . . , n} , write
Ei= [ci, di), with 0≤a j< bj≤L and0≤c i< di≤L. These intervals describe text covered by
tokens, not token indices or vocabulary IDs.
Target offsets are obtained for the complete prompt. Selector offsets refer to the tokens that produced
the cached keys. If a cached chunk occurrence begins at offset oginTand its selector token has
chunk-local interval [ˆaj,ˆbj), its assembled interval is Dj= [o g+ ˆaj, og+ˆbj). Each occurrence
receives its own offset, even when identical text appears more than once. Any offsets reported
against normalized text must first be mapped back to T, including whitespace. Retokenizing the
concatenated prompt with the selector or searching for decoded substrings would not, in general,
recover the correspondence to the cached keys.
Overlap relation and candidate mapping.Define the many-to-many correspondence between
target and selector tokens by
Oij=1[max(c i, aj)<min(d i, bj)], i∈ R, j∈ J d.(22)
ThusOij= 1exactly when EiandDjshare a nonempty source-text interval. Intervals that only
meet at an endpoint do not match. The relation permits one token to overlap several tokens from the
other tokenizer; it does not require equal token boundaries or a one-to-one vocabulary mapping. The
eligible selector positions are
BR=[
i∈REi,R d={j∈ J d:Dj∩BR̸=∅}={j∈ J d:∃i∈ R,O ij= 1}.(23)
27

Preprint
The offset-based procedure assumes every eligible target position has a valid interval and at least
one overlapping cached selector token. Positions without a reliable correspondence must be handled
before selection, as described below.
Transferring the selected regions.The selector scores cached keys using Equation (13); the task
textτis tokenized separately for query prefill. For 0< ρ <1 , top-kselection returns Id⊆ R dwith
k=⌊ρ|R d|⌋. Transfer this selection by
Bsel=[
j∈IdDj, I={i∈ R:E i∩B sel̸=∅}={i∈ R:∃j∈I d,Oij= 1}.(24)
Overlapping or adjacent selected intervals may be merged without changing Bsel; gaps between them
are not filled by the matching step. Each matched target token is selected once and recomputed in
full, including any part outside Bsel. Restricting ItoRprevents a selector token that straddles an
eligibility boundary from selecting an ineligible target position. In Figure 13, [4,7) and[7,9) merge
into[4,9), selectingt 2andt 3.
Algorithm 3 specifies the two alignment steps used by Algorithm 2. Its pairwise overlap tests express
the matching rule directly; the relation need not be materialized as a dense matrix. For fixed candidate
sets and offsets, enlargingI dcan only enlargeI.
Algorithm 3Cross-tokenizer selection through source-text overlap
Input: Eligible target positions Rwith intervals Ei= [ci, di); valid cached selector intervals Dj= [a j, bj),
j∈ J d; scoress ϕ; requested ratioρ∈[0,1]
Output:Selected target positionsI⊆ R
Precondition:Offsets use the same source text and unit; each i∈ R overlaps at least one valid selector
interval.
1:ifR=∅orρ= 0then
2:return∅
3:end if
4:ifρ= 1then
5:returnR
6:end if
7:R d← ∅▷ALIGNTOSELECTOR
8:foreachj∈ J ddo
9:if∃i∈ R: max(c i, aj)<min(d i, bj)then
10:R d← R d∪ {j}
11:end if
12:end for
13:k← ⌊ρ|R d|⌋
14:I d←TOPK(s ϕ,Rd, k)
15:B sel←MERGEINTERVALS({D j:j∈I d})▷Merge overlap or adjacency; preserve gaps
16:I← ∅▷ALIGNTOTARGET
17:foreachi∈ Rdo
18:if∃[u, v)∈B sel: max(c i, u)<min(d i, v)then
19:I←I∪ {i}▷Select the whole token, once
20:end if
21:end for
22:returnI
Control tokens and cache boundaries.Tokens with no nonempty source-text interval, including
model-specific control tokens and prompt wrappers, cannot be matched by Equation (22). They
require an explicit role or segment correspondence outside this interval-based procedure. A target
position lacking a reliable correspondence is conservatively assigned to Uand excluded from R;
mandatory and uncached positions are also in U. If assembling chunks changes a target token’s
identity at a boundary, its old KV row is incompatible, so that position likewise enters Ubefore
selection. The sets UandRare disjoint. Text-span alignment transfers a selection mask only: it
neither transfers selector KV states to the target nor replaces RoPE correction of compatible target
keys.
Realized recomputation ratio.The requested ρcontrols selector-side top- kselection. Different
token boundaries and boundary coverage can change the resulting target count, so the reported ratio
28

Preprint
for a nonempty candidate set is
ρtarget =|I|
|R|,|S|=|U|+|I|.(25)
Neither |Id|/|R d|nor the requested ρsubstitutes for this realized target-token ratio. In Figure 13,
two of five selector tokens are selected ( 40%), but the resulting two of four eligible target tokens
giveρtarget = 50% . Mandatory and uncached positions contribute to target prefill work but not to
its selective-recomputation denominator. At ρ= 0 ,I=∅ ; atρ= 1 , all eligible target positions are
selected. WhenR=∅, selection is skipped and the ratio is not applicable.
29