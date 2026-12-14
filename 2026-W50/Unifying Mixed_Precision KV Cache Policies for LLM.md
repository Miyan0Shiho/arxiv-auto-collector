# Unifying Mixed-Precision KV Cache Policies for LLM Serving with Allotrope

**Authors**: Minghao Gan, He Sun, Yapeng Jiang, Chuan Wu, Shinan Liu

**Published**: 2026-12-09 02:32:46

**PDF URL**: [https://arxiv.org/pdf/2612.14202v1](https://arxiv.org/pdf/2612.14202v1)

## Abstract
Long-context workloads, e.g., multi-turn dialogue, RAG, and agentic tasks, inflate KV cache memory and limit serving performance. Mixed-precision KV cache quantization policies save memory by keeping sensitive regions in high precision and insensitive ones in low precision. However, existing implementations rarely turn memory savings into serving gains, often lagging behind production engines. This gap arises because dynamic, heterogeneous KV caches break homogeneous storage and compute designs, forcing each policy into a custom backend that loses engine optimizations.
  We present Allotrope, a unified layer that supports mixed-precision policies on production engines without per-policy re-engineering. A format abstraction represents policies uniformly and decouples them from a shared backend, based on the insight that they are combinations of four precision dimensions. Behind this abstraction, unified slab storage dynamically shares GPU memory across heterogeneous pages mapped by a virtual page table. A composable attention backend reuses FlashAttention and FlashInfer for native formats while switching non-native formats between fused decode and native prefill. We integrate Allotrope into vLLM and SGLang and evaluate nine policies across four models and two GPU platforms. Against FP8 production baselines, policies running on Allotrope deliver up to 3.81$\times$ higher throughput, sustain up to 1.84$\times$ higher request rates under 90% latency SLOs, and reduce P90 TTFT and TPOT by up to 53.2$\times$ and 6.05$\times$. Compared to their original open-source implementations, they achieve 7.2--46.4$\times$ higher throughput while preserving accuracy.

## Full Text


<!-- PDF content starts -->

Unifying Mixed-Precision KV Cache Policies for LLM Serving with Allotrope
Minghao Gan He Sun Yapeng Jiang†Chuan Wu Shinan Liu
The University of Hong Kong†Sun Yat-sen University
Abstract
Long-context workloads, e.g., multi-turn dialogue, RAG,
and agentic tasks, inflate KV cache memory and limit serv-
ing performance. Mixed-precision KV cache quantization
policies save memory by keeping sensitive regions in high
precision and insensitive ones in low precision. However,
existing implementations rarely turn memory savings into
serving gains, often lagging behind production engines. This
gap arises because dynamic, heterogeneous KV caches break
homogeneous storage and compute designs, forcing each pol-
icy into a custom backend that loses engine optimizations.
We present ALLOTROPE, a unified layer that supports
mixed-precision policies on production engines without per-
policy re-engineering. A format abstraction represents poli-
cies uniformly and decouples them from a shared backend,
based on the insight that they are combinations of four pre-
cision dimensions. Behind this abstraction, unified slab stor-
age dynamically shares GPU memory across heterogeneous
pages mapped by a virtual page table. A composable atten-
tion backend reuses FlashAttention and FlashInfer for native
formats while switching non-native formats between fused de-
code and native prefill. We integrate ALLOTROPEinto vLLM
and SGLang and evaluate nine policies across four models
and two GPU platforms. Against FP8 production baselines,
policies running on ALLOTROPEdeliver up to 3.81 ×higher
throughput, sustain up to 1.84 ×higher request rates under
90% latency SLOs, and reduce P90 TTFT and TPOT by up
to 53.2 ×and 6.05 ×. Compared to their original open-source
implementations, they achieve 7.2–46.4×higher throughput
while preserving accuracy.
1 Introduction
Large language model (LLM) applications are shifting from
simple chatbots into complex agents that reason over extended
contexts [20, 62], invoke tools [47, 66], and interact with their
environments across multiple rounds [25, 63]. The contexts
of agent workloads grow much longer than those of earlier
chatbot workloads, and the correspondingly larger KV caches
require much more memory in a serving system [27, 28, 45].
Since GPU memory is fixed, larger KV caches leave room
for fewer concurrent requests [68]; in multi-turn sessions,
cached prefixes have to be evicted, forcing long-context re-
computation [35, 76]. This constraint can reduce batching
Policy A Policy B Policy C
Unified
Memory PoolComposable
AttentionPolicy APolicy B Policy C
Kernel A Kernel B Kernel CKV Layout AKV Layout B KV Layout C(a) Per-policy implementations (b) Unified Backend by Allotrope
Allotrope
Production Serving Engines Slow
Loses engine 
optimizationsFast
Keeps engine 
optimizationsPolicy AbstractionFigure 1:Allotrope is a unified layer that connects diverse mixed-
precision policies to mainstream serving engines.
opportunities and restrict serving performance [2, 52].
KV cache quantization eases this memory pressure by rep-
resenting KV cache tensors with fewer bits, reducing memory
consumption at the potential cost of output quality [22, 37].
Mixed-precision quantization addresses this trade-off by keep-
ing sensitive cache regions at higher precision while compress-
ing insensitive ones. Existing works provide innovative poli-
cies to identify which parts of the cache can be quantized with-
out degrading accuracy, offering different trade-offs between
memory consumption and output quality [31,37,49,57,72,73].
We observe that these policies are different combinations of
the same four dimensions of precision choice: token positions,
model layers, attention heads, and components within each
head (Section 3.1). Each policy uses a subset of these dimen-
sions and differs mainly in how it selects regions along each
dimension and when its choices take effect.
The memory savings achieved by these policies do not nec-
essarily translate into higher serving throughput [14]. Under
the same model, workload, and KV cache memory budget
(Section 3.2), the original implementations of four represen-
tative policies [37, 49, 72, 73] support 1.4–4.2 ×as many con-
current requests as stock vLLM-BF16 [27], yet reach only
0.49–0.97 ×its output throughput. This brings up a key ob-
servation: these diverse mixed-precision policies run into the
same backend inefficiencies in storing heterogeneous caches
and computing attention over them. For cache storage, fixed
memory partitions can leave capacity unused as demand shifts
across formats, while cache layouts tied to individual policies
complicate integration with paged cache management. For
computation, attention over mixed formats can incur addi-
1
arXiv:2612.14202v1  [cs.OS]  9 Dec 2026

tional dequantization, copying, and runtime preparation costs.
Together, these observations motivate a unified backend
that separates precision policies from cache storage and atten-
tion execution. Policies express their decisions through a com-
mon abstraction along the four dimensions, while the backend
dynamically shares memory across variable-size formats and
executes attention over their mixture. A new policy can then
reuse existing format implementations and add only the for-
mats it requires without rebuilding a new backend on its own.
Realizing this separation presents three challenges. First,
how can a common abstraction express diverse, dynamic
policies while keeping the backend policy-agnostic?Poli-
cies assign precision across four dimensions and trigger con-
versions at runtime; the abstraction must map them onto uni-
form backend operations without coupling policies into the
serving backend. Second,how can heterogeneous caches
dynamically share memory under paged cache manage-
ment?Formats differ in page size due to their encodings and
metadata, while demand shifts as requests arrive and convert
cache; the backend must share capacity without breaking a
serving engine’s paged cache management. Third,how can
heterogeneous attention run efficiently while reusing ex-
isting optimized kernels?Native libraries such as FlashAt-
tention [8] and FlashInfer [67] expect a single native format
(e.g., BF16 or FP8), whereas a request mixes them with non-
native formats (e.g., INT2 or INT4). The backend should
reuse native libraries while integrating non-native formats
across decoding and prefill. Across these challenges, engine-
specific hooks must stay confined to a thin adaptation layer
so the backend accommodates evolving engines and kernel
changes with limited modification.
To address these challenges, we present ALLOTROPE, a
unified layer for mixed-precision KV caches in LLM serving.
ALLOTROPEintroduces a Policy Abstraction (Section 5.1):
formats and format assignments that represent diverse policies
uniformly, while observe andconvert primitives execute them
at runtime. Building on this abstraction, Unified Slab Stor-
age (Section 5.2) manages heterogeneous pages in a shared
slab-based memory pool. Each slab is a fixed-size memory
region assigned to one format and can be reassigned after
its pages are released, allowing capacity to shift with de-
mand. A virtual page table separates logical block identities
from physical placement. Composable Attention (Section 5.3)
uses a Mixed-Attention Wrapper to partition computation
across token and head dimensions behind a uniform con-
sumer interface and merge partial outputs. For non-native
formats, a Dual-Path Consumer selects between two paths by
query count: bandwidth-bound decoding runs an in-register
fused decode kernel to save memory bandwidth, whereas
compute-bound prefill uses streaming restore with native ker-
nels. ALLOTROPEintegrates these components with serving
engines through a Thin Engine Adapter (Section 6) and an
asynchronous policy frontend.In summary, our contributions are:
▷We introduce a unified abstraction for mixed-precision
policies.Formats and format assignments express precision
across token, head, layer, and intra-head dimensions, while
separate observe andconvert primitives read runtime signals
and trigger format conversions, allowing policies to share
backend implementations.
▷We design a slab-based storage system for heterogeneous
KV caches.We dynamically share capacity across variable
page sizes and coordinate conversion and compaction with
virtual page mappings, while staying compatible with the
engine’s logical block management.
▷We design a composable attention backend for mixed-
format KV caches.We compose native and custom kernels
via a uniform consumer interface, Mixed-Attention Wrap-
per, so policies share implementations, and route non-native
formats by query count to preserve decoding and prefill per-
formance in a Query-Aware Dual-Path Consumer template.
▷We integrate ALLOTROPEinto vLLM [27] and
SGLang [76] via a thin adaptation layer and evaluate
nine mixed-precision policies across two GPU platforms.
Against FP8 production baselines, policies on ALLOTROPE
deliver up to 3.81 ×higher throughput, sustain up to 1.84 ×
higher request rates under 90% latency SLOs (1.58 ×on
SGLang), and reduce P90 time-to-first-token (TTFT) and
time-per-output-token (TPOT) by up to 53.2 ×and 6.05 ×.
Compared to their original open-source implementations, we
achieve 7.2–46.4×throughput while preserving accuracy.
2 Background
In this section, we introduce KV Cache in serving systems
and the approaches to handle high memory pressure.
2.1 KV Cache in Serving Systems
Autoregressive Large Language Models (LLMs) generate
tokens sequentially via attention [58] over prior context. For
one attention head at positiont, the output is
ot=softmax(︄
qtKT
≤t√
d)︄
V≤t,
where qtis the current query, K≤tandV≤tcontain keys and val-
ues through position t, and dis the head dimension. Caching
keys and values avoids recomputation [43]: prefill populates
the KV cache for input tokens, and decoding steps append
new tokens’ key and value while reading the cache [2, 41, 77].
Serving engines batch variable-length requests whose KV
caches grow during decoding [68]; preallocating contiguous
max-length buffers causes internal fragmentation and limits
batch capacity in GPU memory. PagedAttention [27] divides
each KV cache into fixed-length token blocks mapped to
non-contiguous physical pages via a block table. Pages are
allocated and reclaimed on demand, confining waste to par-
tially filled final blocks while attention kernels read KV pages
2

Table 1:Precision allocation across four dimensions and original-implementation support. PagedAttention: block-table paged storage;
FlashAttention: online-softmax directly over low-precision cache (◦: only after dequantizing to high precision).
AllocationKIVI
[37]Cocktail
[57]TriAxialKV
[49]MixKVQ
[72]DiffKV
[73]ZipCache
[21]MiKV
[64]KVTuner
[31]vLLM FP8
[59]
Token-wise✓ ✓ ✓ ✓ ✓ ✓ ✓ ✓–
Head-wise – – –✓ ✓ ✓ ✓– –
Layer-wise – – –✓ ✓ ✓ ✓ ✓ ✓
Intra-head✓– –✓ ✓– –✓–
PagedAttention – –✓–✓– – –✓
FlashAttention – –✓ ✓–◦–◦✓
through that table. Building on logical block management
(block tables [27] or prefix trees [76]), engines apply prefix
caching to reuse shared-prefix blocks across requests and
multi-turn sessions, skipping redundant prefill [13, 16, 76].
In multi-turn and agentic workloads, prefix residency in
GPU memory governs time-to-first-token (TTFT) and serving
throughput; once capacity fills, prefix eviction forces expen-
sive long-context prefill recomputation [35, 45].
2.2 Memory Pressure and Mitigation
Modern LLM workloads expand context length: reasoning
models generate extended reasoning sequences [20,62], while
agents accumulate multi-turn histories such as a coding
agent’s file edits and test results [23, 25, 63]. As active re-
quests accumulate longer contexts across a batch, their KV
caches quickly exhaust the fixed GPU memory budget, limit-
ing concurrency, prefix residency, and throughput [27, 45, 69].
Three approaches mitigate this pressure.Offloadingmoves
the KV cache to CPU memory or lower storage tiers and
fetches it on demand, extending capacity beyond the GPU at
the cost of transfer overhead [28, 35, 45, 50].Pruningevicts
lower-importance KV cache entries, reducing storage and
attention work at the risk of quality loss [1, 32, 36, 56, 60, 74].
Quantizationrepresents the KV cache with fewer bits [10,
21,22,33,37,70,75]. A general form of scaled quantization is
c=Q f(︂x
s)︂
,ˆx=sc,
where Qfmaps a scaled value to a low-precision format f,
s>0 is a scaling factor, and ˆxapproximates x. In practice,
a scaling factor is shared across a fixed-size group of KV
entries; storing these scales adds metadata, while quantization
incurs approximation error and format-dependent encoding
and read overhead. Native (hardware-supported) formats (e.g.,
BF16, FP16, and FP8) [59] run efficiently on GPU Tensor
Cores via attention libraries such as FlashAttention [8] and
FlashInfer [67]. In contrast, non-native low-bit formats (e.g.,
INT2, INT4, and asymmetric K/V or channel-grouped en-
codings) [22, 37, 49, 72] compress caches further but lack
native hardware support, requiring software unpacking and
dequantization before or during attention [31, 33].3 Motivation and System Challenges
We motivate the need for a unified backend across mixed-
precision KV cache policies and identify key challenges.
3.1 Mixed-Precision KV Cache Policies
Uniform KV cache quantization simplifies deployment and re-
duces storage, but can degrade accuracy at low bit-widths [30,
34]. Mixed-precision KV cache quantization has therefore be-
come an active area of research: many recent methods address
this trade-off by keeping sensitive cache regions at higher pre-
cision while compressing the rest more aggressively (Table 1).
We organize these policies along four dimensions: token-wise,
head-wise, layer-wise, and intra-head allocation.
Token-wisepolicies vary precision across token positions,
keeping recent tokens, relevant chunks, or tagged segments
at higher precision [37, 49, 57].Head-wisepolicies assign
precision independently per KV head; DiffKV , ZipCache,
and MiKV , for example, retain distinct high-precision to-
ken sets per head based on attention importance [21, 64, 73].
Layer-wisepolicies vary precision across model layers, ei-
ther through per-layer sensitivity budgets [31,59] or per-layer
dynamic selection [21, 64, 72, 73].Intra-headpolicies split
precision within a head, assigning different bit-widths to keys
and values [31, 37, 73] or preserving sensitive key channels at
higher precision [72].
Insight 1:Mixed-precision policies arecombinations of
precision choices along thefour dimensions. As Table 1
shows, existing policies combine overlapping subsets of these
dimensions and differ mainly in how they select regions and
trigger conversions. Expressing these choices and triggers
through a unified abstraction can let diverse policies share one
backend instead of rebuilding their own, reducing per-policy
engineering effort and letting every policy inherit shared stor-
age and kernel optimizations.
3.2 Gaps Between Algorithm and System
Mixed-precision quantization is expected to enable a smaller
KV cache to serve larger batches with higher serving through-
put. To test whether existing designs achieve this gain, we
compare four representative mixed-precision implementations
with stock vLLM (vLLM-BF16 and vLLM-FP8) on Qwen3-
8B using one RTX PRO 6000 Blackwell GPU and a 32 GiB
3

024Rel. to BF16(a) Concurrency vs. throughput
1.0× 1.00×2.1×
1.28×4.2×
0.97×3.2×
0.69×1.4×
0.64×1.7×
0.49×Running req.
Throughput
vLLM
BF16vLLM
FP8TriAxial
KV*DiffKV KIVI* MixKVQ012GPU time (×) 39% 32% 46% 35% 27%55%1.00×0.79×1.03×1.45×1.58×2.09×
Attention KV quant./copy Other GPU GPU idle(b) End-to-end GPU timeFigure 2:Serving profile of vLLM and mixed-precision systems (*:
local adaptations). (a) Concurrency and throughput. (b) GPU time
breakdown; percentages show attention share.
KV budget. The workload replays 256 SWE-agent histo-
ries [39]. Although every mixed-precision system sustains 1.4–
4.2×the concurrent requests of vLLM-BF16 (Figure 2(a)),
output throughput drops to 0.49–0.97 ×that of vLLM-BF16.
In contrast, vLLM-FP8 pairs FP8 caches with PagedAttention
and native FP8 attention kernels, turning 2.1 ×concurrency
into 1.28×vLLM-BF16 throughput.
Insight 2:The serving gap comes from storage and
computation inefficiencies common toallpolicies. Al-
though these four implementations follow different precision
policies, their performance degradation traces back to the
same two sources: storing caches whose formats differ in
page size and change in demand, and computing attention
over a mixture of formats.
Heterogeneous storage.Different formats in mixed-
precision policies require pages of different byte sizes due
to distinct bit-widths and quantization metadata, while each
format’s demand fluctuates as requests arrive, generate tokens,
convert pages, and finish (Figure 3). Dividing memory into
fixed per-format partitions leaves one format starved while
another sits idle: on multi-turn Codex traces, even sizing each
partition to its own format’s peak (an oracle setting) requires
23–55% more KV memory than the peak combined usage.
Worse, most original implementations bypass PagedAttention
and manage per-format tensors directly; KIVI [37], for exam-
ple, grows quantized history by concatenating and copying
live tensors. Apart from vLLM-FP8, only TriAxialKV and
DiffKV store caches in paged blocks (Table 1). Abandoning
logical block management carries high system costs: beyond
copying and memory fragmentation, custom tensor caches
break the block-table and prefix-tree sharing needed for multi-
turn prefix caching and prevent reusing production engine
optimizations such as continuous batching, chunked prefill,
and CUDA graphs—inflating KIVI’s other GPU compute to
1.41×vLLM-BF16 in Figure 2(b).
Heterogeneous computation.Production attention li-
braries such as FlashAttention and FlashInfer optimize for
a single native format per call, whereas mixed-precision re-
quests combine native and non-native formats. This mismatch
0 300 60002550KV Usage (% of peak)(a) Cocktail
FP16 INT4 INT2
0 300 600050100(b) DiffKV
BF16 K8/V4
Time (s)Figure 3:Per-format KV cache memory usage (% of peak total)
over a 600 s multi-turn Codex trace. (a) Cocktail and (b) DiffKV
forces existing implementations into a dilemma. Restoring
the cache to high precision to reuse native kernels adds mem-
ory traffic and temporary buffers that erode quantization’s
bandwidth and capacity gains, as in ZipCache and KVTuner
(Table 1). Conversely, writing a custom attention kernel per
policy locks execution to one mixture and lags behind na-
tive libraries that evolve across GPU generations; apart from
vLLM-FP8, only TriAxialKV and MixKVQ apply online-
softmax directly to low-precision caches. In Figure 2(b), these
custom paths erase compression’s concurrency gains: custom
attention runs 1.7–4.6 ×slower than native vLLM-FP8, while
explicit KV dequantization/copy and GPU idle stalls (up to
20.9%) push total GPU time above vLLM-BF16.
Both bottlenecks stem from the same root cause: exist-
ing implementations tightly couple precision policies with
cache layouts, attention paths, and runtimes. As a result, each
method re-solves the same two backend problems separately
and loses the paged storage and kernel optimizations of pro-
duction serving engines [14].
3.3 Design Challenges
To break this coupling, Insights 1 and 2 motivate a universal
backend that separates precision policies from their execution:
policies express decisions along the four dimensions through
a common interface, while the backend handles storage and
attention once per format inside existing serving engines.
Realizing such a backend presents three challenges.
Challenge 1: How to express diverse, dynamic policies
while keeping the backend policy-agnostic?Policies differ
in what precision they assign across dimensions and when
they trigger conversions from external or internal signals. Yet
a shared backend must map these choices and transitions onto
uniform storage and attention operations. The abstraction
must therefore capture both choices and timing without cou-
pling policies into the serving backend or blocking execution.
Challenge 2: How to manage heterogeneous KV cache
storage while remaining compatible with PagedAttention?
Conventional paged allocators assume uniform-size pages,
whereas mixed-precision caches span variable-size pages
whose per-format demand shifts dynamically during serv-
ing. The backend must share physical memory across formats
without breaking logical block management.
Challenge 3: How to compute mixed-precision attention
4

KVTunerMixed-Precision 
Policies
MixKVQKIVI
DiffKVTriAxialKV
...§5.1
Policy
Abstraction§5.2
Unified Slab
Storage§5.3
Composable
AttentionAllotrope
Slab
Pooluntyped... untypedGPU HBMBlockPool /
RadixCacheModel
RunnerServing Engines
Direct ReadAttention Backends
(libraries & kernels )
Custom Kernels
non-native formats
INT4 INT2
K8V4 K4V2
...§6 Thin Engine AdapterNative
Libraries
native formats
(BF16, FP8)
FlashAttentionFlashInfer
...Figure 4:ALLOTROPEbridges mixed-precision policies, serving
engines, and attention backends as a unified layer.
while reusing existing optimized kernels?FlashAttention
and FlashInfer accept one native format per call, whereas
mixed-precision requests dynamically mix native and non-
native formats in one step. Restoring the cache to native
formats erodes quantization’s bandwidth savings, whereas
deploying custom kernels per policy sacrifices library opti-
mizations and cross-policy reuse. The backend must combine
native kernels with reusable custom kernels while limiting
conversion and merging overhead.
Beyond these challenges, since serving engines and atten-
tion libraries evolve rapidly, engine-specific hooks must stay
confined to a thin adaptation layer, so the core backend tracks
new engine releases with limited modification.
4 ALLOTROPEOverview
We present ALLOTROPE, a unified layer that separates mixed-
precision KV cache policies from serving engines and atten-
tion backends (Figure 4). It first decouples policy decisions
from backend execution and then resolves storage and compu-
tation heterogeneity independently behind uniform interfaces.
First, Policy Abstraction (Section 5.1) represents multi-
dimensional precision choices with formats and format as-
signments, and controls changes via asynchronous observe
andconvert primitives. This abstraction isolates policy deci-
sions from backend execution. Second, Unified Slab Storage
(Section 5.2) divides the KV memory pool into equal-sized
slabs, dynamically allocating and reclaiming untyped slabs
across variable-size page formats, and maps logical block
IDs to physical slots via a virtual page table (VPT). Third,
Composable Attention (Section 5.3) partitions and merges
attention across formats through a Mixed-Attention Wrapper
behind a uniform consumer interface, reusing native libraries
(FlashAttention, FlashInfer) for native formats. For non-native
formats, a Query-Aware Dual-Path Consumer template routes
decode to fused in-register kernels and prefill to streaming
restore with native libraries. Finally, the Thin Engine Adapter
(Section 6) hooks block management and the Model Runner
in vLLM and SGLang without modifying upstream code.5 System Design
Now, we describe the detailed designs of ALLOTROPE.
5.1 Policy Abstraction
ALLOTROPEseparates mixed-precision policies from back-
end storage and computation. A policy decides what represen-
tation each part of the cache uses and when to convert it based
on runtime signals such as request context, cache state, or at-
tention scores. In contrast, the backend only stores, produces,
and consumes each representation. ALLOTROPEcaptures this
separation with two objects:formats, which define how a
page is represented, and aformat assignment, which decides
which format each page uses. Policies act on these objects
through two primitives: observe , which reads signals, and
convert, which requests changes to the format assignment.
Aformatdefines how a page is encoded, ranging from
uniform encodings such as BF16 and FP8 to mixed-precision
encodings such as fmixin Figure 5(b). Within a page, a format
can encode different KV heads differently and leaves intra-
head structure open, such as separate encodings for keys and
values or for channel groups. Each format provides apage lay-
out, which fixes data and metadata placement such as scales
or per-token marks and thereby the page size; aproducer,
which wraps conversion kernels behind a uniform interface
to generate its pages; and aconsumer, which wraps native
or custom attention kernels behind a uniform interface to ex-
ecute heterogeneous attention (Section 5.3). Any encoding
providing these three components can serve as a format.
Aformat assignmentdecides how page precision varies
across layers and tokens. At startup, a policy partitions the
model layers intolayer groups: layers sharing the same format
belong to one group and change format together, whereas
layers needing different formats—such as sensitive versus
insensitive layers in KVTuner [31], or global-attention versus
sliding-window layers (Section 7.3)—form separate groups.
The assignment Amaps token block bin layer group gto one
formatffrom the policy’s declared format setF:
A(b,g) =f,f∈F.(1)
Because Aassigns one format per page, this design splits the
four dimensions at the page boundary: A(b,g) =f exposes
inter-page choices across token blocks and layer groups to the
backend for storage and routing, whereas intra-page choices
across KV heads, K/V precisions, and channel groups stay
encapsulated inside each format, transparent to the memory
pool. Dynamic intra-page choices stay encapsulated too: poli-
cies that pick high-precision tokens per head at runtime, such
as DiffKV [73], store tokens in fixed slots and record each
token’s chosen precision in per-page metadata, so each format
keeps a single page size. Policies can further trade a slightly
larger Ffor a smaller footprint by declaring formats with
different high-precision quotas. Each policy registers only
the few formats it uses at startup, such as {fBF16,fFP8,fmix}
in Figure 5, keeping|F|small and constant.
5

K
V
K
V
...Native K4V2 (non-native)...\(L_1\)
\(L_{n-1}\)
... \(g_1\)\(g_0\) \(L_0\)
Page Metadata (scales)
\(b_1\) \(b_2\) \(b_3\) \(b_4\) \(b_5\) \(b_6\) \(b_7\)\(h_0\)\(h_1\)\(h_2\)\(h_3\)\(h_4\)\(h_5\)\(h_6\)\(h_7\)Layer group
token blocks KV heads\(L_1\)
\(L_{n-1}\)(a) Format assignment  \(A(b,g)\) (b) Format of page  \((b_6, g_1)\)
BF16 FP8 INT4 INT2 Mixed ( \(f_{\mathrm{mix}}\))\(b_0\)
1 pageFigure 5:Logical format assignment of an example policy.
(a)A(b,g) for an n-layer model. (b) Logical view of page (b6,g1).
Pages are drawn at equal size for alignment; physical page sizes
differ across formats.
During serving, policies change format assignments
through the asynchronous primitive convert(B,G,f′), which
requests updating A(b,g)←f′for every block b∈B and
layer group g∈G . The call is non-blocking; the backend
publishes the updated mapping at an inference step boundary
once new pages are ready and source bindings remain valid
(Section 5.2). New KV entries start in thewrite formatvia
the engine’s native write path. Supported conversions are de-
clared at startup as a directed acyclic graph (DAG), where
each edge f→f′means the producer of f′accepts fand
uses no higher precision for any head or component. Because
conversions release source pages to reclaim memory, they are
one-way along this DAG. Policies select blocks by request
and token range, leaving physical placement to the backend.
Policies trigger conversions via observe(σ) , which exposes
a standard, policy-agnostic set of external and internal signals
defined by ALLOTROPE. External signals arrive with incom-
ing requests, exposing prompt/output tokens and chat-segment
tags as in TriAxialKV [49]. Internal signals come from the
serving engine in three categories: request lifecycle events
such as admission, prefill end, preemption, and completion in
KIVI [37]; cache state including block formats, sharing state,
and capacity; and model statistics such as token- or block-
level attention scores in DiffKV [73] (Section 6). The policy
frontend invokes both primitives asynchronously with model
execution. For signals too large to return to the frontend, such
as per-token attention scores after prefill, a policy registers
a composed primitive convert(B,G,f′,when=observe(σ))
once; when σfires, the producer of f′quantizes the blocks
inside the engine at the end of that step, avoiding copying
large tensors from the engine’s worker to the policy frontend
and waiting for a follow-upconvertcall.
An example policy combining the four dimensions illus-
trates how these pieces fit together (Figure 5). For an n-layer
model, it declares two layer groups— g0for layer 0andg1
for layers 1ton−1 —and three formats: the write format
fBF16,fFP8, and a mixed format fmixthat keeps two sensitive
heads per layer in BF16 and stores the remaining heads in
convert C
untypedcompact
untyped
untyped untypedA A
BCCCC
CCAAAA
BBBEEED
DDDD
DDDD
DD
EEE AAAA
BBBC
CCCC
C
CEEEA A
B B
A A
B BBAAAA
BBBC
CCCCDDDD
D
evict D return
reassignTimeSlabs
free slots INT4 page BF16 page FP8 pageFigure 6:Physical slab layout in the KV memory pool over time (A–
E denote requests). Conversions, evictions, and compaction return
emptied slabs to the untyped pool for cross-format reuse.
K4V2 (INT4 keys and INT2 values). Layer 0stays in BF16.
Ing1, once observe reports that block bis full, the policy
issues convert({b},{g 1},fFP8)for the first two blocks and
convert({b},{g 1},fmix)for later blocks, leaving the newest
active block in BF16. Calibration, such as identifying sensi-
tive layers and heads, remains on the policy side.
5.2 Unified Slab Storage for Heterogeneous KV
Caches
To store variable-size pages in one pool while adapting to
dynamic per-format demand without breaking paged cache
management in serving engines, ALLOTROPEpairs a slab-
based KV memory pool with a virtual page table (VPT).
ALLOTROPEdivides the engine’s KV memory pool into
equal-sized slabs [6] of size S. Each slab is either untyped
or assigned to one format f, holding ⌊S/P f⌋pages, where
Pfis determined by format f’s page layout from the token
block size, layer-group size, bit-widths, and metadata. The
Slab Manager allocates free slots within slabs of format f
or assigns an untyped slab to f. Once its last page is freed,
the slab returns its capacity to the untyped pool, letting other
formats reuse that memory while remaining transparent to the
serving engine and attention kernels (Figure 6).
Choosing the slab size Soffline balances unused tail space
at the end of each slab against the granularity of returning
capacity to the untyped pool. One way to eliminate tail waste
is to set Sto the least common multiple (LCM) of the page
sizes; a similar solution is used by Jenga [71], where static
architectural page sizes yield a small LCM. Under mixed-
precision quantization, however, formats with per-group meta-
data and alignment padding rarely share small integer multi-
ples. On Qwen3-32B, a two-format policy alone yields a
1.35 GiB (ZipCache) or 1.57 GiB (DiffKV) LCM, while
mixing BF16, KIVI-K4V2, and DiffKV’s format reaches
45.5 GiB—exceeding a 32 GiB KV pool. Such oversized slabs
strand unused slots around live pages as asynchronous con-
versions shrink older pages, delaying capacity return across
formats. ALLOTROPEtherefore selects Sfrom the pool budget
6

Mand page sizes to trade tail waste against stranded slots:
W(S) =MmodS+ ⌊M/S⌋max
f∈F(SmodP f)
+(︁
|F|−1)︁
S,(2)
S⋆=argmin
SW(S).(3)
Recall Fis the declared format set and Pfis the page size of
finF; for clarity, we assume equal-sized layer groups, and
otherwise count each pair of format and group size as a sepa-
rate format. The objective W(S) in Equation 2 bounds total
storage waste: its first two terms bound pool remainder and
per-slab tail waste, while (|F|−1)S bounds stranded space
below one slab per format, excluding the write format as new
tokens can refill the stranded slots in its slabs. Offline, AL-
LOTROPEsearches aligned candidate slab sizes from max fPf
toMto minimize W(S) (Equation 3), keeping total waste
within 0.4–1.4% (Section 7.4).
The VPT maps each engine-side logical block ID to its
format and physical slot. When prefill or decode produces
a new block, ALLOTROPEadds a mapping from its logical
block ID to the physical slot allocated by the Slab Manager.
Whenever a page changes format or relocates to a new slot,
ALLOTROPErewrites only the format tag and physical slot
in the VPT, leaving the logical block ID untouched. The en-
gine’s execution block table receives the translated slots si-
multaneously, so attention kernels read physical addresses
directly without consulting the VPT per step. Because logical
block IDs stay invariant, PagedAttention allocation, continu-
ous batching, and multi-turn prefix caching—whether backed
by vLLM’s block table or SGLang’s radix tree—remain in-
tact without engine changes. Meanwhile, the Slab Manager
tracks physical capacity across formats and exposes a single
count of allocatable write-format blocks to the engine, letting
admission and eviction operate as if over a uniform pool.
Whole-slab compaction [46] reclaims stranded slots in non-
write formats, where freed slots sit unused because slabs fill
only through conversion. When stranded slots exceed a thresh-
old, ALLOTROPEasynchronously evacuates the least utilized
slab whose live pages fit into other slabs of that format without
blocking inference, returning the emptied slab to the untyped
pool once its old pages are released (compactin Figure 6).
When compaction stops, the least utilized slab’s live pages
exceed the free slots across other slabs of that format, keep-
ing stranded space below Sper non-write format and below
(|F|−1)Sin total (Equation 2).
Because conversions and compaction run asynchronously
while inference reads the cache, ALLOTROPEwrites new
pages into newly allocated slots instead of overwriting live
pages. Once the new pages are ready and their source map-
pings remain valid, it publishes the updated VPT entries atom-
ically at an inference step boundary, leaving the VPT un-
changed if an update fails or becomes stale, and releases old
slots only after active reads finish, so each step observes everypage in one consistent format. Because the VPT maps each
logical block ID to a single physical slot, updating a converted
block lets requests sharing a cached prefix read the same phys-
ical copy. ALLOTROPEleaves the trade-off between sharing
efficiency and per-request precision to policies, which can
either share one format across matching prefixes or opt out of
prefix sharing when per-request precision is required.
5.3 Composable Attention over Heterogeneous For-
mats
To compute attention efficiently over heterogeneous KV for-
mats, ALLOTROPElinks two mechanisms behind a uniform
consumer interface: a Mixed-Attention Wrapper that com-
poses native libraries and custom kernels across formats, and
a Query-Aware Dual-Path Consumer that keeps non-native
formats fast across decode and prefill.
The Mixed-Attention Wrapper (Figure 7(a)) decomposes
attention by format and merges partial results into a mathe-
matically equivalent output. Because attention decomposes
across heads and tokens, ALLOTROPEpartitions computation
across the four precision dimensions at distinct granulari-
ties. Layers execute sequentially in model order. Within each
layer, attention is independent along the head dimension. For
a mixed-format page (Figure 5), the consumer dispatches na-
tive and non-native head groups to their respective kernels
and reassembles the outputs in model order. Along the token
dimension, tokens in different formats cannot be evaluated
independently because they contribute to a single softmax nor-
malization. Building on online softmax [8,38], each consumer
computes a locally normalized output Ofand its log-sum-exp
(LSE) ℓfover its format partition. Following Cascade Atten-
tion [12], the wrapper rescales and combines these partial
states into the exact result:
O=∑fexp(ℓ f)Of
∑fexp(ℓ f),(4)
where findexes visible formats. Because online softmax
summarizes each partition in (Of,ℓf), merging avoids materi-
alizing attention scores and directly reuses native kernels that
already expose LSE values. Intra-head allocation marks the
finest granularity of decomposition. Because asymmetric K/V
precisions and channel groups lack direct native-kernel sup-
port, they cannot be split further by the wrapper and require a
non-native consumer.
Each format integrates with the wrapper through auniform
consumer interface, consume f(Q,B f)→(O f,ℓf). Given the
step’s queries Qand format f’s page partition Bf, the con-
sumer returns partial outputs and LSE values in the model’s
head order. At each inference step, the wrapper partitions
visible blocks by format, invokes the corresponding native
and custom consumers concurrently across CUDA streams,
and merges (Of,ℓf)via Equation 4. Because the wrapper
depends only on this interface, policies sharing a format reuse
the same consumer, while adding a format or upgrading its
7

LSE Merge(a) Mixed-Attention W rapper
Fused 
Decode KernelStreaming
RestoreNative
FA/FI
$$(O_{\mathrm{mix}}, \ell_{\mathrm{mix}})$$\(q < q^\star\)
(BW)\(q \ge q^\star\)  
(Compute)(b) Query-A ware Dual-Path Consumer
Mixed
Blocks
Non-native
Consumer
$$(O_{\mathrm{mix}}, \ell_{\mathrm{mix}})$$FP8
Blocks
Native
FA/FI
$$(O_{\mathrm{FP8}}, \ell_{\mathrm{FP8}})$$BF16 
Blocks
Native
FA/FI
$$(O_{\mathrm{BF16}}, \ell_{\mathrm{BF16}})$$
Figure 7:Composable attention within one layer. (a) Mixed-
Attention Wrapper composing formats via consume fand LSE
Merge. (b) Dual-Path Consumer routing q<q⋆to fused decode
(Fused) andq≥q⋆to streaming restore (Restore).
kernel leaves the wrapper and other formats untouched.
For native formats such as BF16, FP16, and FP8, a con-
sumer directly invokes native libraries—FlashAttention [8]
and FlashInfer [67], denoted FA/FI—to compute (Of,ℓf). For
non-native formats, a consumer has two basic execution strate-
gies: restoring compressed pages to native formats to call
FA/FI, or running a custom kernel directly over compressed
pages (Figure 7(b)). Neither path alone fits both decoding
and prefill. Always restoring pages into HBM adds a full-
precision write and read of the KV cache, creating the extra
HBM R/W gap that undermines quantization’s bandwidth ad-
vantage during decoding. Conversely, a custom kernel hits a
lower compute ceiling Pfused<P FAduring prefill: on-chip de-
quantization adds overhead, and custom kernels rarely match
the Tensor Core throughput of native FA/FI. Since each loaded
KV entry is reused across request i’sqiquery tokens, qigov-
erns arithmetic intensity.
We therefore design a Query-Aware Dual-Path Consumer
that compares qiagainst an offline-calibrated threshold q⋆for
the target hardware, model, and format to route each request
onto the faster path. Bandwidth-bound requests ( qi<q⋆) run
anin-register fused decode kernel(Fused) that dequantizes
pages on chip with zero HBM write-back. Compute-bound re-
quests ( qi≥q⋆) switch tostreaming restore + native FA/FI
(Restore), dequantizing pages chunk by chunk into a fixed-size
buffer and merging each chunk’s FA/FI output via Equation 4
to avoid large temporary tensors that shrink the KV pool. In
a mixed batch, prefill requests useRestorewhile co-batched
decode requests stay onFused. Both paths return (Of,ℓf)
through consume f, hiding the internal split from the wrapper.
This composable design simplifies both format extension
and CUDA graph execution. Because prefill runs on native
FA/FI, non-native consumers inherit library upgrades such
as FlashAttention 2 to 3 [7, 48] without engineering custom
prefill kernels across GPU generations; only decoding re-
quires custom kernels, allowing new low-bit formats to share
a reusable decode template (Section 6). Meanwhile, because
the wrapper invokes a fixed set of declared format consumers
followed by LSE merging, captured decode CUDA graphs
remain static even as policies convert blocks across formats,letting the engine replay them without recapture and reuse
attention plans across compatible steps.
6 Implementation
We implement ALLOTROPEin ∼17k Python and 2.4k
C++/CUDA lines, separating an engine-agnostic core from
thin adapters that attach to vLLM and SGLang without
modifying upstream code. The vLLM adapter (1,685 Python
lines) loads through vLLM’s plugin mechanism to wrap
block-pool allocation, worker initialization, and attention
execution. The SGLang adapter (1,123 Python lines)
registers a custom attention backend and hooks memory-pool
allocation while leaving SGLang’s radix-tree prefix matching
and eviction logic unchanged. Grounded in our abstractions,
design insights, and problem analysis, we used coding agents
(Claude Code [4] and Antigravity [17]) to implement parts
of the system under our supervision, with all generated code
thoroughly reviewed and verified.
Asynchronous frontend.Policies query runtime signals
viaobserveand submit non-blockingconvertrequests through
Python or HTTP interfaces. For attention-score signals,ob-
servescores keys on demand over a small query window
and normalizes them across formats with the global LSE
values of Equation 4, so the attention matrix is never material-
ized. Workers executeconvertrequests on a dedicated CUDA
stream and atomically publish updated page mappings at the
next step boundary, so policies never stall inference.
Formats, consumers, and policy adapters.Native formats
(BF16, FP16, and FP8) invoke FlashAttention and FlashIn-
fer directly through the uniform consumer interface. To sup-
port the nine mixed-precision policies evaluated in Section 7,
we build ten non-native integer consumers from the Query-
Aware Dual-Path Consumer template in Section 5.3. These
consumers share a single 897-line parameterized CUDA de-
code kernel template (specialized by bit-width, group size,
and packing layout) paired with a unified streaming-restore
prefill path that reuses native attention kernels. Implement-
ing the nine policies requires 7–253 Python lines per policy.
Policies sharing the same formats reuse existing consumers
directly; KVTuner and MiKV , for example, reuse KIVI con-
sumers with zero new kernel code.
7 Evaluation
Testbeds.We evaluate ALLOTROPEon two hardware testbeds
spanning GPU architectures and tensor-parallel settings, rep-
resenting a multi-GPU data-center server and a single-GPU
workstation-class configuration:
•H100-Cluster: 4 ×NVIDIA H100 80 GB SXM5 GPUs
(Hopper, SM90) interconnected via NVLink.
•PRO6000-Workstation: 1 ×NVIDIA RTX PRO 6000
96 GB GPU (Blackwell, SM120).
Models, engines, and workloads.We test four models
spanning dense, Mixture-of-Experts (MoE) [11], and sliding-
window attention (SWA) architectures (Table 2) on stock
8

1.5 2.7 3.9060120Mean E2E Latency (s)
(a)
1.5 2.7 3.90%50%100%TTFT SLO Attainment
(b)
1.5 2.7 3.9TPOT SLO Attainment
(c)
1 3 5 8SLO Scale Sweep
(d)
0.6 1.2 1.80100200
 (e)
0.6 1.2 1.80%50%100%
(f)
0.6 1.2 1.8
(g)
1 3 5 8
(h)
Arrival rate (sess/min) Arrival rate (sess/min) Arrival rate (sess/min) SLO scale k (× base)H100 PRO 6000AL + MixKVQ AL + TriAxialKV AL + KIVI-K4V2 AL + KVTuner AL + MiKV vLLM-FP8
AL + ZipCache AL + KIVI-4 AL + DiffKV AL + Cocktail vLLM-BF16Figure 8:Serving performance on H100-Cluster (top, Llama-3.3-70B, TP4) and PRO6000-Workstation (bottom, Qwen3-32B-FP8). AL
denotes ALLOTROPE. Panels (d, h) sweep joint SLO attainment across k∈[1×,8×] at 3.3 and 1.2 sessions/min; other panels use k=5× ; red
dotted lines mark 90% SLO.
Table 2:Testbeds, models, and main experiments.
Testbed Model Main Experiments
H100-Cluster Llama-3.3-70B (BF16, TP4) [18] Serving, quality, breakdown
PRO6000- Qwen3-32B-FP8 [62] Serving, quality, cross-engine
Workstation Gemma-3-27B (Hybrid-SWA) [15] Model generality
Qwen3-30B-A3B-FP8 (MoE) [62] Model generality
vLLM v0.28.0 [27] and SGLang v0.5.10 [76]. Serving replays
610 multi-turn Codex SWE-bench Pro sessions [23] (up to
64K tokens; avg. 15.6 turns, 58.5K tokens) with Poisson
arrivals. Output quality evaluation runs greedy decoding on
400 BFCL-v3 Multi-Turn [42] and 800 LongBench [5] tasks.
Baselines and policies.We compare against stock vLLM
and SGLang with both BF16 and FP8 KV caches. On AL-
LOTROPE, we evaluate nine representative mixed-precision
KV cache policies from recent literature, spanning the four
dimensions in Section 3.1: MixKVQ [72], TriAxialKV [49],
KIVI-K4V2, KIVI-4 [37], KVTuner [31], MiKV [64], Zip-
Cache [21], DiffKV [73], and Cocktail [57].
Metrics.For serving performance, we report the maxi-
mum arrival rate sustaining 90% TTFT, TPOT and joint SLO
attainment. Following prior serving systems [2, 69], we estab-
lish SLOs for each testbed anchored to low-load vLLM-FP8
P95 latencies (1.22 s / 23.3 ms on H100-Cluster; 4.30 s /
33.1 ms on PRO6000-Workstation) and apply a uniform scale
k, ranging from [1×,8×] ,k=5× by default. We also re-
port P90 TTFT/TPOT, mean E2E latency, throughput over a
5–10 min post-warmup window, and output quality on down-
stream BFCL-v3 [42] and LongBench [5] benchmarks.
7.1 Serving Performance
Performance across arrival rates.We first evaluate system
performance under varying arrival rates. At low arrival rates
where live KV caches fit in the memory pool, the mean la-
tency of ALLOTROPEsystems stays close to stock vLLMbaselines (Figure 8(a, e)). As arrival rates increase, stock
vLLM baselines see higher E2E latency and fail to sustain
SLO attainment (Figure 8(b, c, f, g)). Meanwhile, eight out of
nine ALLOTROPEsystems outperform stock baselines with
up to 4.9 ×and 3.8 ×lower latency than vLLM-FP8 on H100-
Cluster and PRO6000-Workstation, respectively, supporting
up to 1.84 ×and 1.76 ×higher arrival rates than vLLM-FP8
at 90% TTFT and TPOT attainment across the two testbeds.
ALLOTROPEturns compression into serving gains via its
two backend designs: unified slab storage shares KV memory
across formats while preserving prefix caching to keep more
sessions resident, and composable attention keeps decode and
prefill fast over mixed-precision pages. Together, they cut
P90 TTFT by up to 53.2 ×and P90 TPOT by up to 6.05 ×
relative to vLLM-FP8 on H100-Cluster, and by up to 12.9 ×
and 4.64 ×on PRO6000-Workstation. Since ALLOTROPE
faithfully runs policies on a shared backend, gains vary by
policy: Cocktail trails vLLM-FP8 on H100-Cluster because
its FP16 segments and Contriever [24] shrink the KV pool.
SLO scale sensitivity.We also evaluate system perfor-
mance under different SLO tolerances (Figure 8(d, h)). From
1×to8×the base SLO, most policies on the ALLOTROPE
backend stay ahead of stock vLLM baselines. Leading poli-
cies reach 90% joint SLO attainment at around k=2× ,
whereas vLLM-FP8 stays at 51.2% on H100-Cluster and
74.8% on PRO6000-Workstation even at k=8× and reaches
90% only at k=26.8× and9.67× , allowing ALLOTROPEto
meet up to 13.1×and 4.4×tighter SLOs.
Comparison with original implementations.Most origi-
nal implementations lack tensor parallelism, continuous batch-
ing, or prefix caching, preventing them from running the
multi-GPU setup of Figure 8. On single-GPU multi-turn serv-
ing (Qwen3-8B, 32 concurrent sessions; Table 3, right), AL-
LOTROPEachieves 7.2–46.4 ×higher throughput and a 376 ×
geometric-mean TTFT reduction across the six policies with
9

Table 3:Output quality (%, BFCL-v3 / LongBench) and official-repo comparisons. Bits (B/L): effective KV bits; middle: ∆=AL−Orig. (pp)
on 32B-BF16; right: 8B speedups (32 sessions, 48 GiB; geometric mean in Avg.); “–”: no public code.
70B (BF16) 32B-FP8 vs. Orig. Quality (∆) vs. Orig. Serving (8B)
System Bits (B/L) BFCL LB BFCL LB BFCL LB Tput TTFT↓TPOT↓
vLLM-BF16 16.0 22.5 40.7 35.8 36.4 – – – – –
vLLM-FP8 8.0 20.8 40.8 34.0 35.6 – – – – –
AL + MixKVQ 3.9/4.4 27.3 39.9 35.3 35.9+0.8+0.6 32.1×14.1×26.8×
AL + KIVI-K4V2 3.8/4.7 18.3 40.5 24.8 35.6−1.5+0.2 14.5×786×1.5×
AL + KVTuner 3.7/4.3 20.8 40.7 32.0 35.6+6.8+0.9 27.7×1,286×3.2×
AL + KIVI-4 5.2/5.9 24.5 41.6 33.8 36.7+0.8+0.5 14.5×617×1.5×
AL + ZipCache 5.6/6.1 24.0 41.3 33.5 36.4+2.3+1.4 46.4×2,355×1.4×
AL + DiffKV 6.5/7.0 22.5 40.6 32.3 35.2−2.0−0.1 7.2×137×4.7×
AL + MiKV 3.8/4.7 20.5 41.2 26.5 35.5 – – – – –
AL + TriAxialKV 4.5/5.9 22.0 40.4 31.0 36.2 – – – – –
AL + Cocktail 12.2/4.3 25.3 40.2 19.5 33.9 – – – – –
AL + Policies Avg. 5.5/5.3 22.8 40.7 29.9 35.7+1.2+0.6 19.9×376×3.3×
0.9 1.2 1.5 1.8
Arrival rate (sess/min)0%50%100%(a) Joint SLO Attainment
1 3 5 8
SLO scale k (× base)(b) SLO Scale Sweep
@1.2/m
0.9 1.2 1.5 1.8
Arrival rate (sess/min)060120(c) Throughput (tok/s)
0.9 1.2 1.5 1.8
Arrival rate (sess/min)04080
SLO(d) P90 TTFT (s)
AL + MixKVQ AL + TriAxialKV AL + MiKV SGLang-FP8
Figure 9:Qwen3-32B-FP8 serving on SGLang v0.5.10 under the same Codex traces andk=5×SLO of Figure 8.
official repositories. Even against vLLM-based DiffKV [73],
which already uses paged storage and continuous batching,
ALLOTROPEstill delivers 7.2 ×higher throughput and 4.7 ×
lower TPOT by preserving prefix caching and avoiding slow
custom decode paths.
7.2 Output Quality
We evaluate output quality along two axes (Table 3): faith-
fulness to official implementations and accuracy relative to
full-precision baselines on both BFCL-v3 and LongBench.
Across the six policies with official repositories, porting
them to ALLOTROPEpreserves original output quality with-
out statistically significant drops (one-sided paired McNe-
mar/Wilcoxon tests, all p≥0.175 ), averaging +1.2 pp on
BFCL-v3 and +0.6 pp on LongBench (Table 3, middle). AL-
LOTROPEeven scores 1.4 pp higher on LongBench for Zip-
Cache and 6.8 pp higher on BFCL-v3 for KVTuner (matching
vLLM-BF16), because its shared page-level formats quantize
pages locally instead of whole sequences and avoid coarse
2-bit rounding in original implementations.
Compared to full-precision vLLM-BF16, most policies on
ALLOTROPEpreserve accuracy on Llama-3.3-70B, with an
average difference of +0.3 pp on BFCL-v3 and 0.0pp on
LongBench (Table 3, left). Their accuracy on LongBench
also remains stable on Qwen3-32B-FP8, within 1.2 pp of
vLLM-BF16 except for Cocktail. However, on the tool-calling
BFCL-v3 benchmark with Qwen3-32B-FP8, accuracy di-
verges: KIVI-K4V2, MiKV , and Cocktail drop by 9.3–16.3 pp.At the same 3.7–4.4-bit budget, MixKVQ and KVTuner stay
close to vLLM-BF16 by protecting sensitive channels or lay-
ers. Because low-bit accuracy varies with model precision
and task sensitivity, serving systems need a shared backend
like ALLOTROPEto support diverse policies.
7.3 Generality
Across serving engines.We next evaluate ALLOTROPEon
SGLang to test engine generality: unlike vLLM’s block tables,
SGLang indexes shared prefixes with a radix tree. Because
the VPT decouples physical placement from logical block
IDs, ALLOTROPEcompresses resident pages beneath the tree
without modifying SGLang’s cache management. A radix
tree adds no KV capacity, so SGLang-FP8 still evicts cached
pages under load and saturates (Figure 9). Meanwhile, AL-
LOTROPEsustains 1.29–1.58 ×higher 90%-SLO arrival rates
than SGLang-FP8, delivering up to 2.73 ×higher throughput
and 13.2×lower P90 TTFT.
Across model architectures.Qwen3-30B-A3B-FP8
(sparse MoE, 3B/30B active parameters) tests ALLOTROPEin
two ways. First, light FFN compute leaves little room to hide
cost; before saturation, ALLOTROPEmatches or slightly out-
performs vLLM-FP8 (Figure 10(a)), showing little execution
overhead. Second, low per-token compute makes memory
the bottleneck: once KV memory fills, keeping compressed
prefixes resident delivers up to 3.43 ×higher throughput and
cuts P90 TTFT from 41.4 s to 1.2–2.6 s (Figure 10(b)).
Hybrid sliding-window models manage KV caches dif-
10

Table 4:Performance on decode-heavy workload on Qwen3-32B-
FP8 without prefix caching across concurrencyC.
Throughput (tok/s) AtC=80
SystemC=24C=64C=80TPOT(ms) E2E(s) Preempt
vLLM-BF16 435 463 439 79.2 486 54
vLLM-FP8 573 753 743 80.2 349 29
AL + KVTuner 595 1,1801,261 56.9 259 0
AL + KIVI-K4V2 5611,1811,255 57.7 2600
AL + MiKV6101,113 1,203 60.0 2720
24 364452 640246Tput (100 tok/s)(a) MoE: Throughput
24 364452 64100101102P90 TTFT (s, log)(b) MoE: P90 TTFT
101418222630Concurrent sessions C0123Tput (100 tok/s)(c) SWA: Throughput
101418222630Concurrent sessions C100101102P90 TTFT (s, log)(d) SWA: P90 TTFT
vLLM-FP8
vLLM-BF16AL + MixKVQ
AL + TriAxialKVAL + KIVI-K4V2
AL + MiKV
Figure 10:Serving (a, b) Qwen3-30B-A3B-FP8 (MoE) and (c,
d) Gemma-3-27B (Hybrid-SWA) under fixed concurrencyC.
ferently across layers: Gemma-3-27B keeps a fixed recent
window in 52 layers and full history in 10 global layers. As
concurrency grows, global layers remain the main KV mem-
ory bottleneck and benefit from compression; in contrast, win-
dow layers stay small and turn over quickly, so compressing
them adds conversion overhead for little gain. ALLOTROPE’s
layer-group abstraction handles this split without modify-
ing policies, compressing only global layers while keeping
sliding-window layers in native FP8 within the shared slab
pool. Even with uncompressed window layers, ALLOTROPE
sustains up to 3.81 ×higher throughput than vLLM-FP8 and
cuts P90 TTFT by up to 46.5×(Figure 10(c, d)).
Across workloads.To verify that ALLOTROPE’s gains are
not workload-specific and do not come solely from the serving
engine’s prefix caching, we serve single-turn 4K-prompt, 4K-
output reasoning requests across concurrency Cwithout prefix
caching (Table 4). At C=24 , where live caches fit in the pool,
MiKV and KVTuner on ALLOTROPEalready surpass vLLM-
FP8 by 4–6% as fused decode kernels cut memory traffic. At
a higher C, active caches overflow vLLM-FP8’s pool, forcing
up to 29 preemptions and stalling throughput. In contrast,
KVTuner, KIVI-K4V2, and MiKV compress pages during
decoding to avoid preemptions, reaching 1.62–1.70 ×vLLM-
FP8 throughput while cutting mean TPOT and E2E latency
by up to 29.0% and 25.8%. Long-output reasoning workloads
therefore also benefit from policies on ALLOTROPE.
1/4 1 4 32Slab size (× S*)050100150Tput (tok/s)(a) Slab size
Zip KIVI KVT
Tput (L)W(S) (R)
0%25%50%
03060
Queue
0 10 20 30
Time (min)0100200TTFT (s)(b) Burst TTFT & queueFixed TTFT
Unif. TTFTFixed Q
Unif. QFigure 11:(a) Output throughput and slab waste W(S) across slab
sizes on Qwen3-32B-FP8, Pro 6000. (b) P90 TTFT and waiting
queue during a 10-min request burst (shaded) on H100-Cluster.
13 32 2KQuery length q100101102vs. FA3 FP8(a) Dual-path crossover
Fused Restore+FA
AL path
Unused
Cktl-2KIVI-2Cktl-4KIVI-4MixKVQDiffKV
ZipCacheTriAx-4TriAx-2BF160×1×2×(b) Attention latencyDecode (q=1)Prefill (q=2K)
Figure 12:Dual-path attention on H100 SM90. (a) Latency vs.
query length q(L=40 K); solid lines show ALLOTROPE’s path.
(b) Attention latency vs. FA3 FP8 across nine formats.
7.4 Analysis of Key Mechanisms
We next evaluate ALLOTROPE’s slab pool and dual-path con-
sumer to show why each mechanism is necessary.
Unified slab storage.Figure 11(a) validates our offline
slab-size selection in Equation 3. ZipCache, KIVI-K4V2, and
KVTuner each reach their highest throughput at the selected
slab size S⋆, where total memory waste W(S⋆)stays within
0.4–1.4%. Smaller slabs inflate tail waste, while larger ones up
to32S⋆strand unused slots across formats, shrinking usable
KV capacity and cutting throughput by 1.8–2.6×.
To test whether unified slab storage can quickly reallocate
capacity under dynamic format demand, we inject a 10-minute
burst of requests on Llama-3.3-70B with TriAxialKV (Fig-
ure 11(b)). Even the best offline-tuned partitioning fills its
BF16 partition while other partitions cannot yield space, forc-
ing requests to queue. Our unified pool instead expands BF16
capacity by 3.63 ×on demand and reclaims it afterward, cut-
ting burst P90 TTFT by 3.6×with fewer queued requests.
Dual-path consumer.As discussed in Section 5.3, no sin-
gle attention path serves both decode and incremental prefill
efficiently. At small query counts, attention is memory-bound
and restoring compressed KV pages to HBM adds costly
traffic; as query count grows, attention becomes compute-
bound and favors native kernels. Figure 12(a) measures this
crossover at q⋆=3on H100: fused decode runs 5.2 ×faster
than streaming restore at q=1 , whereas streaming restore
wins for q≥3 . Dispatching at this threshold lets ALLOTROPE
track the faster path in both phases. Across nine non-native
formats, fused decode outperforms FA3 FP8 at 0.53–0.96 ×
latency, while streaming restore keeps prefill overhead small
11

Base +ComAttn +Slab012Tput (100 tok/s)FP8 2.0×2.2×2.1×3.7×
1.7×5.5×(a) Ablation
DiffKV
MixKVQ
TriAxial
BF16 FP8 Mix Tri Diff036Time/tok (ms)1.00×1.13×
3.33×
(AL 1.4%)2.48×
(AL 0.6%)3.34×
(AL 0.8%)(b) Latency Breakdown
Attention
Other model
AL costHost
IdleFigure 13:(a) Component ablation on Qwen3-32B-FP8 ( C=18 ).
(b) Per-token latency breakdown on Llama-3.3-70B TP4 (C=32).
within 1.11–1.22×FA3 FP8 (Figure 12(b)).
7.5 Ablation and Breakdown
Ablation study.We conduct an ablation study on Qwen3-
32B-FP8 to quantify each component’s contribution in Fig-
ure 13(a). Starting fromBasewith equal static partitions and
per-step restoration plus native kernels,+ComAttnisolates
how much attention execution overhead limits throughput,
whereas+Slabtests how much dynamic sharing across for-
mats turns compression into usable KV capacity. We evaluate
three policies across distinct compression regimes: conserva-
tive two-format DiffKV , aggressive two-format MixKVQ, and
three-format TriAxialKV . Enabling+ComAttnyields a 1.7–
2.1×speedup overBase, matching or exceeding vLLM-FP8,
as the dual-path consumer selects the faster path by query
count, preventing a slow attention path from stalling serving.
Adding+Slabyields different gains across policies. Three-
format TriAxialKV benefits the most because static partition-
ing gives only about one-third of the pool to its 2-bit pages
even though they hold 79.2% of the cache. Unifying the pool
therefore lifts TriAxialKV’s hit rate from 40.4% to 93.8% for
an incremental 3.17 ×speedup. Meanwhile, DiffKV improves
only slightly because its 6.5–7.0-bit footprint still overflows
the unified pool at 18 sessions, raising its hit rate from 32.3%
to 39.5% for a 1.12 ×gain. Together, both components reach
2.2–5.5 ×speedup overBase: composable attention removes
per-step execution overhead, while unified slab pooling turns
multi-format compression into usable capacity.
Latency breakdown.To quantify ALLOTROPE’s run-
time overhead, we profile Llama-3.3-70B TP4 with NVIDIA
Nsight Systems [40] and split latency into five critical-path
components (Figure 13(b)). Across MixKVQ, TriAxialKV ,
and DiffKV , exposed ALLOTROPEGPU cost—covering page
quantization, policy statistics, and cross-format LSE merges—
takes only 0.6–1.4% of per-token time. Host-side routing,
VPT updates, and slab reclamation overlap with GPU exe-
cution, keeping exposed host time under 0.8%. Overall, AL-
LOTROPE’s abstraction and asynchronous cache management
add little overhead to the serving critical path.
8 Related Work
Heterogeneous cache storage.Moving beyond uniform
paged blocks [27, 76], recent systems manage variable-size
KV pages [26, 44, 71, 73]. Jenga [71] handles static architec-tural heterogeneity via two-level allocation on a least common
multiple (LCM) page size, but runtime quantized pages with
metadata and alignment rarely share small multiples, mak-
ing the LCM impractical (Section 5.2). DiffKV [73] shares
physical pages across precisions via parallel compaction, yet
couples layout and execution to one policy. ALLOTROPEpairs
a format abstraction (Section 5.1) with slab pooling and vir-
tual page tables (Section 5.2) to share GPU memory across
arbitrary page sizes without an LCM.
Quantized serving and KV quantization.Quantized serv-
ing engines co-design low-bit linear layers with uniform INT4
KV caches: Atom [75] pairs W4A4 GEMMs and FP16 out-
liers with group-wise KV4, while QServe [33] combines
W4A8 progressive quantization and SmoothAttention with
per-token KV4. Mixed-precision KV policies instead vary pre-
cision across cache dimensions [10, 21, 22, 31, 37, 51, 70, 72],
yet standalone designs rarely achieve serving speedups [14].
Orthogonal to weight and activation quantization (Section 7),
ALLOTROPEprovides a shared serving backend for dynamic
mixed-precision KV caches, subsuming uniform INT4 as a
static single-format case.
Offloading and hierarchical KV caching.Offloading
systems extend KV capacity beyond GPU HBM through
tiered placement and cross-stage transfer. Single-node sys-
tems such as FlexGen [50], InfiniGen [28], ShadowKV [53],
LeoAM [54], and HillInfer [55] place cold KV tensors in
lower-tier storage and selectively prefetch active entries dur-
ing generation, whereas hierarchical cache layers and dis-
aggregated serving systems such as CachedAttention [13],
LMCache [35], and Mooncake [45] share and migrate KV
blocks across requests, memory tiers, and prefill–decode
stages [41, 61, 65]. These approaches trade external capacity
and transfer latency for reduced recomputation. ALLOTROPE
is orthogonal, maximizing effective KV capacity within GPU
HBM through runtime quantization; when paired with offload-
ing, storing and transferring compressed low-bit pages can
further shrink PCIe, storage, and network transfer volume.
9 Conclusion and Future Work
In this paper, we present ALLOTROPE, a unified layer that
decouples mixed-precision KV cache policies from LLM
serving engines. ALLOTROPEachieves this via a format ab-
straction, a dynamic slab-based pool, and a composable query-
aware attention backend behind a thin adapter.
This decoupled design enables two directions for future
work. First, beyond standard paged KV caches such as
grouped query [3] and sliding window attention [15], our
abstractions can extend to emerging state representations, in-
cluding compressed latent KV caches [9] and hybrid recurrent
or linear attention states [19,29]. Second, pairing the precision
transitions with tiered offloading enables bidirectional preci-
sion control: retaining higher precision copies in host memory
or SSD while serving quantized GPU pages expands capacity
beyond HBM and supports reversible precision upgrades.
12

References
[1]Muhammad Adnan, Akhil Arunkumar, Gaurav Jain,
Prashant J. Nair, Ilya Soloveychik, and Purushotham
Kamath. Keyformer: KV cache reduction through key
tokens selection for efficient generative inference. In
Proceedings of Machine Learning and Systems (MLSys),
volume 6, pages 114–127, 2024.
[2]Amey Agrawal, Nitin Kedia, Ashish Panwar, Jayashree
Mohan, Nipun Kwatra, Bhargav S. Gulavani, Alexey
Tumanov, and Ramachandran Ramjee. Taming
Throughput-Latency tradeoff in LLM inference with
Sarathi-Serve. In18th USENIX Symposium on Oper-
ating Systems Design and Implementation (OSDI 24),
pages 117–134, Santa Clara, CA, July 2024. USENIX
Association.
[3]Joshua Ainslie, James Lee-Thorp, Michiel de Jong,
Yury Zemlyanskiy, Federico Lebrón, and Sumit Sang-
hai. GQA: Training generalized multi-query transformer
models from multi-head checkpoints. InProceedings
of the 2023 Conference on Empirical Methods in Natu-
ral Language Processing, pages 4895–4901, Singapore,
December 2023. Association for Computational Lin-
guistics.
[4]Anthropic. Claude Code. https://github.com/
anthropics/claude-code, 2025.
[5]Yushi Bai, Xin Lv, Jiajie Zhang, Hongchang Lyu, Jiankai
Tang, Zhidian Huang, Zhengxiao Du, Xiao Liu, Aohan
Zeng, Lei Hou, Yuxiao Dong, Jie Tang, and Juanzi Li.
LongBench: A bilingual, multitask benchmark for long
context understanding. InProceedings of the 62nd An-
nual Meeting of the Association for Computational Lin-
guistics (Volume 1: Long Papers), pages 3119–3137,
Bangkok, Thailand, August 2024. Association for Com-
putational Linguistics.
[6]Jeff Bonwick. The slab allocator: An object-caching
kernel memory allocator. InProceedings of the
USENIX Summer 1994 Technical Conference, pages 87–
98, Boston, MA, 1994. USENIX Association.
[7]Tri Dao. FlashAttention-2: Faster attention with bet-
ter parallelism and work partitioning. InThe Twelfth
International Conference on Learning Representations
(ICLR 2024), pages 35549–35562, 2024.
[8] Tri Dao, Daniel Y . Fu, Stefano Ermon, Atri Rudra, and
Christopher Ré. FlashAttention: Fast and memory-
efficient exact attention with IO-awareness. InAdvances
in Neural Information Processing Systems, volume 35,
pages 16344–16359. Curran Associates, Inc., 2022.
[9]DeepSeek-AI. DeepSeek-V2: A strong, economical,
and efficient mixture-of-experts language model.arXiv
preprint arXiv:2405.04434, 2024.[10] Haojie Duanmu, Zhihang Yuan, Xiuhong Li, Jiangfei
Duan, Xingcheng Zhang, and Dahua Lin. SKVQ:
Sliding-window key and value cache quantization for
large language models. InFirst Conference on Lan-
guage Modeling (COLM 2024), 2024.
[11] William Fedus, Barret Zoph, and Noam Shazeer. Switch
transformers: Scaling to trillion parameter models with
simple and efficient sparsity.Journal of Machine Learn-
ing Research, 23(120):1–39, 2022.
[12] FlashInfer Contributors. Merge attention states. https:
//docs.flashinfer.ai/api/cascade.html , 2026.
Accessed October 5, 2026.
[13] Bin Gao, Zhuomin He, Puru Sharma, Qingxuan Kang,
Djordje Jevdjic, Junbo Deng, Xingkun Yang, Zhou Yu,
and Pengfei Zuo. Cost-Efficient large language model
serving for multi-turn conversations with CachedAtten-
tion. In2024 USENIX Annual Technical Conference
(USENIX ATC 24), pages 111–126, Santa Clara, CA,
July 2024. USENIX Association.
[14] Wei Gao, Xinyu Zhou, Peng Sun, Tianwei Zhang, and
Yonggang Wen. Rethinking key-value cache compres-
sion techniques for large language model serving. In
Proceedings of Machine Learning and Systems (MLSys),
volume 7, 2025.
[15] Gemma Team. Gemma 3 technical report.arXiv
preprint arXiv:2503.19786, 2025.
[16] In Gim, Guojun Chen, Seung seob Lee, Nikhil Sarda,
Anurag Khandelwal, and Lin Zhong. Prompt Cache:
Modular attention reuse for low-latency inference. In
Proceedings of Machine Learning and Systems (MLSys),
volume 6, pages 325–338, 2024.
[17] Google. Google Antigravity. https://antigravity.
google/, 2025.
[18] Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri,
Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle,
Aiesha Letman, Akhil Mathur, Alan Schelten, Alex
Vaughan, et al. The Llama 3 herd of models.arXiv
preprint arXiv:2407.21783, 2024.
[19] Albert Gu and Tri Dao. Mamba: Linear-time sequence
modeling with selective state spaces. InFirst Confer-
ence on Language Modeling (COLM 2024), 2024.
[20] Daya Guo, Dejian Yang, Haowei Zhang, et al.
DeepSeek-R1 incentivizes reasoning in LLMs through
reinforcement learning.Nature, 645:633–638, 2025.
[21] Yefei He, Luoming Zhang, Weijia Wu, Jing Liu, Hong
Zhou, and Bohan Zhuang. ZipCache: Accurate and
13

efficient KV cache quantization with salient token iden-
tification. InAdvances in Neural Information Process-
ing Systems, volume 37, pages 68287–68307. Curran
Associates, Inc., 2024.
[22] Coleman Hooper, Sehoon Kim, Hiva Mohammadzadeh,
Michael W. Mahoney, Yakun Sophia Shao, Kurt Keutzer,
and Amir Gholami. KVQuant: Towards 10 million con-
text length LLM inference with KV cache quantization.
InAdvances in Neural Information Processing Systems,
volume 37, pages 1270–1303. Curran Associates, Inc.,
2024.
[23] Inferact. Codex agent traces on SWE-bench Pro.
https://huggingface.co/datasets/Inferact/
codex_swebenchpro_traces , 2026. Hugging Face
Dataset.
[24] Gautier Izacard, Mathilde Caron, Lucas Hosseini, Se-
bastian Riedel, Piotr Bojanowski, Armand Joulin, and
Edouard Grave. Unsupervised dense information re-
trieval with contrastive learning.Transactions on Ma-
chine Learning Research, 2022.
[25] Carlos E. Jimenez, John Yang, Alexander Wettig,
Shunyu Yao, Kexin Pei, Ofir Press, and Karthik
Narasimhan. SWE-bench: Can language models resolve
real-world GitHub issues? InThe Twelfth International
Conference on Learning Representations (ICLR 2024),
pages 54107–54157, 2024.
[26] Sergii Kozyrev and Davyd Maiboroda. Minima-
KV: Retention-preserving KV cache compression
with mixed-format paged attention.arXiv preprint
arXiv:2608.23834, 2026.
[27] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying
Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonza-
lez, Hao Zhang, and Ion Stoica. Efficient memory man-
agement for large language model serving with Page-
dAttention. InProceedings of the 29th Symposium on
Operating Systems Principles (SOSP ’23), pages 611–
626. ACM, 2023.
[28] Wonbeom Lee, Jungi Lee, Junghwan Seo, and Jaewoong
Sim. InfiniGen: Efficient generative inference of large
language models with dynamic KV cache management.
In18th USENIX Symposium on Operating Systems De-
sign and Implementation (OSDI 24), pages 155–172,
Santa Clara, CA, July 2024. USENIX Association.
[29] Barak Lenz, Opher Lieber, Alan Arazi, Amir Bergman,
Avshalom Manevich, Barak Peleg, et al. Jamba: Hybrid
Transformer-Mamba language models. InThe Thir-
teenth International Conference on Learning Represen-
tations (ICLR 2025), pages 67959–67984, 2025.[30] Shiyao Li, Xuefei Ning, Luning Wang, Tengxuan Liu,
Xiangsheng Shi, Shengen Yan, Guohao Dai, Huazhong
Yang, and Yu Wang. Evaluating quantized large lan-
guage models. InProceedings of the 41st International
Conference on Machine Learning, volume 235 ofPro-
ceedings of Machine Learning Research, pages 28480–
28524. PMLR, 2024.
[31] Xing Li, Zeyu Xing, Yiming Li, Linping Qu, Hui-Ling
Zhen, Yiwu Yao, Wulong Liu, Sinno Jialin Pan, and
Mingxuan Yuan. KVTuner: Sensitivity-aware layer-
wise mixed-precision KV cache quantization for effi-
cient and nearly lossless LLM inference. InProceedings
of the 42nd International Conference on Machine Learn-
ing, volume 267 ofProceedings of Machine Learning
Research, pages 36451–36485. PMLR, 2025.
[32] Yuhong Li, Yingbing Huang, Bowen Yang, Bharat
Venkitesh, Acyr Locatelli, Hanchen Ye, Tianle Cai,
Patrick Lewis, and Deming Chen. SnapKV: LLM knows
what you are looking for before generation. InAdvances
in Neural Information Processing Systems, volume 37,
pages 22947–22970. Curran Associates, Inc., 2024.
[33] Yujun Lin, Haotian Tang, Shang Yang, Zhekai Zhang,
Guangxuan Xiao, Chuang Gan, and Song Han. QServe:
W4A8KV4 quantization and system co-design for effi-
cient LLM serving. InProceedings of Machine Learning
and Systems (MLSys), volume 7, 2025.
[34] Ruikang Liu, Yuxuan Sun, Manyi Zhang, Haoli Bai, Xi-
anzhi Yu, Tiezheng Yu, Chun Yuan, and Lu Hou. Quanti-
zation hurts reasoning? an empirical study on quantized
reasoning models. InSecond Conference on Language
Modeling (COLM 2025), 2025.
[35] Yuhan Liu, Yihua Cheng, Jiayi Yao, Yuwei An, Xiaokun
Chen, Shaoting Feng, Yuyang Huang, Samuel Shen, Rui
Zhang, Kuntai Du, and Junchen Jiang. LMCache: An
efficient KV cache layer for enterprise-scale LLM infer-
ence.arXiv preprint arXiv:2510.09665, 2025.
[36] Zichang Liu, Aditya Desai, Fangshuo Liao, Weitao
Wang, Victor Xie, Zhaozhuo Xu, Anastasios Kyrillidis,
and Anshumali Shrivastava. Scissorhands: Exploiting
the persistence of importance hypothesis for LLM KV
cache compression at test time. InAdvances in Neu-
ral Information Processing Systems, volume 36, pages
52342–52364. Curran Associates, Inc., 2023.
[37] Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen Zhong,
Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, and
Xia Hu. KIVI: A tuning-free asymmetric 2bit quanti-
zation for KV cache. InProceedings of the 41st Inter-
national Conference on Machine Learning, volume 235
ofProceedings of Machine Learning Research, pages
32332–32344. PMLR, 2024.
14

[38] Maxim Milakov and Natalia Gimelshein. Online
normalizer calculation for softmax.arXiv preprint
arXiv:1805.02867, 2018.
[39] Nebius. SWE-agent trajectories. https:
//huggingface.co/datasets/nebius/
swe-agent-trajectories , 2024. Hugging Face
Dataset.
[40] NVIDIA. NVIDIA Nsight Systems. https://
developer.nvidia.com/nsight-systems, 2018.
[41] Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka
Shah, Íñigo Goiri, Saeed Maleki, and Ricardo Bianchini.
Splitwise: Efficient generative LLM inference using
phase splitting. In2024 ACM/IEEE 51st Annual Inter-
national Symposium on Computer Architecture (ISCA),
pages 118–132. IEEE, 2024.
[42] Shishir G. Patil, Huanzhi Mao, Fanjia Yan, Charlie
Cheng-Jie Ji, Vishnu Suresh, Ion Stoica, and Joseph E.
Gonzalez. The Berkeley function calling leaderboard
(BFCL): From tool use to agentic evaluation of large
language models. InProceedings of the 42nd Interna-
tional Conference on Machine Learning, volume 267
ofProceedings of Machine Learning Research, pages
48371–48392. PMLR, 2025.
[43] Reiner Pope, Sholto Douglas, Aakanksha Chowdh-
ery, Jacob Devlin, James Bradbury, Anselm Levskaya,
Jonathan Heek, Kefan Xiao, Shivani Agrawal, and Jeff
Dean. Efficiently scaling transformer inference. InPro-
ceedings of Machine Learning and Systems (MLSys),
volume 5, pages 369–388, 2023.
[44] Ramya Prabhu, Ajay Nayak, Jayashree Mohan, Ra-
machandran Ramjee, and Ashish Panwar. vAttention:
Dynamic memory management for serving LLMs with-
out PagedAttention. InProceedings of the 30th ACM
International Conference on Architectural Support for
Programming Languages and Operating Systems, Vol-
ume 1 (ASPLOS ’25), pages 1133–1150. ACM, 2025.
[45] Ruoyu Qin, Zheming Li, Weiran He, Jialei Cui, Feng
Ren, Mingxing Zhang, Yongwei Wu, Weimin Zheng,
and Xinran Xu. Mooncake: Trading more storage for
less computation — a KVCache-centric architecture
for serving LLM chatbot. In23rd USENIX Confer-
ence on File and Storage Technologies (FAST 25), pages
155–170, Santa Clara, CA, February 2025. USENIX
Association.
[46] Mendel Rosenblum and John K. Ousterhout. The design
and implementation of a log-structured file system.ACM
Transactions on Computer Systems, 10(1):26–52, 1992.[47] Timo Schick, Jane Dwivedi-Yu, Roberto Dessì, Roberta
Raileanu, Maria Lomeli, Eric Hambro, Luke Zettle-
moyer, Nicola Cancedda, and Thomas Scialom. Tool-
former: Language models can teach themselves to use
tools. InAdvances in Neural Information Processing
Systems, volume 36, pages 68539–68551. Curran Asso-
ciates, Inc., 2023.
[48] Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay
Thakkar, Pradeep Ramani, and Tri Dao. FlashAttention-
3: Fast and accurate attention with asynchrony and low-
precision. InAdvances in Neural Information Process-
ing Systems, volume 37, pages 68658–68685. Curran
Associates, Inc., 2024.
[49] Hanzhang Shen, Haoran Wu, Yiren Zhao, and Robert
Mullins. TriAxialKV: Toward extreme low-precision
KV-cache quantization for agentic inference tasks.
arXiv preprint arXiv:2605.17170, 2026.
[50] Ying Sheng, Lianmin Zheng, Binhang Yuan, Zhuohan
Li, Max Ryabinin, Beidi Chen, Percy Liang, Christo-
pher Ré, Ion Stoica, and Ce Zhang. FlexGen: High-
throughput generative inference of large language mod-
els with a single GPU. InProceedings of the 40th Inter-
national Conference on Machine Learning, volume 202
ofProceedings of Machine Learning Research, pages
31094–31116. PMLR, 2023.
[51] Alina Shutova, Vladimir Malinovskii, Vage Egiazarian,
Denis Kuznedelev, Denis Mazur, Nikita Surkov, Ivan Er-
makov, and Dan Alistarh. Cache me if you must: Adap-
tive key-value quantization for large language models.
InProceedings of the 42nd International Conference on
Machine Learning, volume 267 ofProceedings of Ma-
chine Learning Research, pages 55451–55473. PMLR,
2025.
[52] Biao Sun, Ziming Huang, Hanyu Zhao, Wencong Xiao,
Xinyi Zhang, Yong Li, and Wei Lin. Llumnix: Dynamic
scheduling for large language model serving. In18th
USENIX Symposium on Operating Systems Design and
Implementation (OSDI 24), pages 173–191, Santa Clara,
CA, July 2024. USENIX Association.
[53] Hanshi Sun, Li-Wen Chang, Wenlei Bao, Size Zheng,
Ningxin Zheng, Xin Liu, Harry Dong, Yuejie Chi, and
Beidi Chen. ShadowKV: KV cache in shadows for high-
throughput long-context LLM inference. InProceedings
of the 42nd International Conference on Machine Learn-
ing, volume 267 ofProceedings of Machine Learning
Research, pages 57355–57373. PMLR, 2025.
[54] He Sun, Li Li, Mingjun Xiao, and Chengzhong Xu.
Breaking the boundaries of long-context LLM infer-
ence: Adaptive KV management on a single commodity
GPU.arXiv preprint arXiv:2506.20187, 2025.
15

[55] He Sun, Shinan Liu, Li Li, and Mingjun Xiao. HillInfer:
Efficient long-context LLM inference on the edge with
hierarchical KV eviction using SmartSSD.arXiv
preprint arXiv:2602.18750, 2026.
[56] Jiaming Tang, Yilong Zhao, Kan Zhu, Guangxuan Xiao,
Baris Kasikci, and Song Han. Quest: Query-aware spar-
sity for efficient long-context LLM inference. InPro-
ceedings of the 41st International Conference on Ma-
chine Learning, volume 235 ofProceedings of Machine
Learning Research, pages 47901–47911. PMLR, 2024.
[57] Wei Tao, Bin Zhang, Xiaoyang Qu, Jiguang Wan, and
Jianzong Wang. Cocktail: Chunk-adaptive mixed-
precision quantization for long-context LLM inference.
In2025 Design, Automation & Test in Europe Confer-
ence (DATE), pages 1–7. IEEE, 2025.
[58] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob
Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser,
and Illia Polosukhin. Attention is all you need. In
Advances in Neural Information Processing Systems,
volume 30, pages 5998–6008. Curran Associates, Inc.,
2017.
[59] vLLM Contributors. vLLM FP8 + layer exceptions.
https://docs.vllm.ai/en/latest/features/
quantization/quantized_kvcache/ , 2026. Official
Documentation.
[60] Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song
Han, and Mike Lewis. Efficient streaming language
models with attention sinks. InThe Twelfth Interna-
tional Conference on Learning Representations (ICLR
2024), 2024.
[61] Zhiqiang Xie, Ziyi Xu, Mark Zhao, Yuwei An,
Vikram Sharma Mailthody, Scott Mahlke, Michael Gar-
land, and Christos Kozyrakis. Strata: Hierarchical con-
text caching for long context language model serving.
In20th USENIX Symposium on Operating Systems De-
sign and Implementation (OSDI 26), pages 1–16, Seattle,
WA, July 2026. USENIX Association.
[62] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang,
Binyuan Hui, Bo Zheng, Bowen Yu, et al. Qwen3 tech-
nical report.arXiv preprint arXiv:2505.09388, 2025.
[63] John Yang, Carlos E. Jimenez, Alexander Wettig, Kil-
ian Lieret, Shunyu Yao, Karthik Narasimhan, and Ofir
Press. SWE-agent: Agent-computer interfaces enable
automated software engineering. InAdvances in Neu-
ral Information Processing Systems, volume 37, pages
50528–50652. Curran Associates, Inc., 2024.
[64] June Yong Yang, Byeongwook Kim, Jeongin Bae, Beom-
seok Kwon, Gunho Park, Eunho Yang, Se Jung Kwon,and Dongsoo Lee. No token left behind: Reliable KV
cache compression via importance-aware mixed preci-
sion quantization.arXiv preprint arXiv:2402.18096,
2024.
[65] Jiayi Yao, Hanchen Li, Yuhan Liu, Siddhant Ray, Yi-
hua Cheng, Qizheng Zhang, Kuntai Du, Shan Lu, and
Junchen Jiang. CacheBlend: Fast large language model
serving for RAG with cached knowledge fusion. In
Proceedings of the Twentieth European Conference on
Computer Systems (EuroSys ’25), pages 94–109. ACM,
2025.
[66] Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak
Shafran, Karthik Narasimhan, and Yuan Cao. ReAct:
Synergizing reasoning and acting in language models.
InThe Eleventh International Conference on Learning
Representations (ICLR 2023), 2023.
[67] Zihao Ye, Lequn Chen, Ruihang Lai, Wuwei Lin, Yineng
Zhang, Stephanie Wang, Tianqi Chen, Baris Kasikci,
Vinod Grover, Arvind Krishnamurthy, and Luis Ceze.
FlashInfer: Efficient and customizable attention engine
for LLM inference serving. InProceedings of Machine
Learning and Systems (MLSys), volume 7, 2025.
[68] Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soo-
jeong Kim, and Byung-Gon Chun. Orca: A distributed
serving system for Transformer-based generative mod-
els. In16th USENIX Symposium on Operating Systems
Design and Implementation (OSDI 22), pages 521–538,
Carlsbad, CA, July 2022. USENIX Association.
[69] Shan Yu, Yifan Qiao, Mingyuan Ma, Yangmin Li, Shuo
Yang, Xinyuan Tong, Yang Wang, Zhiqiang Xie, Yuwei
An, Shiyi Cao, Ke Bao, Deepak Vij, Xiaoning Ding,
Yichen Wang, Qingda Lu, Zhong Wang, Gao Gao, Harry
Xu, Junyi Shu, Jiarong Xing, and Ying Sheng. Prism:
Cost-efficient multi-LLM serving via GPU memory bal-
looning. In20th USENIX Symposium on Operating
Systems Design and Implementation (OSDI 26), pages
75–93, Seattle, WA, July 2026. USENIX Association.
[70] Amir Zandieh, Majid Daliri, and Insu Han. QJL: 1-bit
quantized JL transform for KV cache quantization with
zero overhead. InProceedings of the AAAI Confer-
ence on Artificial Intelligence, volume 39, pages 25805–
25813. AAAI Press, 2025.
[71] Chen Zhang, Kuntai Du, Shu Liu, Woosuk Kwon, Xi-
angxi Mo, Yufeng Wang, Xiaoxuan Liu, Kaichao You,
Zhuohan Li, Mingsheng Long, Jidong Zhai, Joseph E.
Gonzalez, and Ion Stoica. Jenga: Effective memory
management for serving LLM with heterogeneity. In
Proceedings of the ACM SIGOPS 31st Symposium on
Operating Systems Principles (SOSP ’25), pages 446–
461. ACM, 2025.
16

[72] Tao Zhang, Ziqian Zeng, Hao Peng, Huiping Zhuang,
and Cen Chen. MixKVQ: Query-aware mixed-precision
KV cache quantization for long-context reasoning. In
Proceedings of the 64th Annual Meeting of the Associ-
ation for Computational Linguistics (Volume 1: Long
Papers), pages 7189–7204. Association for Computa-
tional Linguistics, 2026.
[73] Yanqi Zhang, Yuwei Hu, Runyuan Zhao, John C. S. Lui,
and Haibo Chen. DiffKV: Differentiated memory man-
agement for large language models with parallel KV
compaction. InProceedings of the ACM SIGOPS 31st
Symposium on Operating Systems Principles (SOSP
’25), pages 431–445. ACM, 2025.
[74] Zhenyu Zhang, Ying Sheng, Tianyi Zhou, Tianlong
Chen, Lianmin Zheng, Ruisi Cai, Zhao Song, Yuandong
Tian, Christopher Ré, Clark Barrett, Zhangyang Wang,
and Beidi Chen. H2O: Heavy-hitter oracle for efficient
generative inference of large language models. InAd-
vances in Neural Information Processing Systems, vol-
ume 36, pages 34661–34710. Curran Associates, Inc.,
2023.
[75] Yilong Zhao, Chien-Yu Lin, Kan Zhu, Zihao Ye, Lequn
Chen, Size Zheng, Luis Ceze, Arvind Krishnamurthy,
Tianqi Chen, and Baris Kasikci. Atom: Low-bit quanti-
zation for efficient and accurate LLM serving. InPro-
ceedings of Machine Learning and Systems (MLSys),
volume 6, pages 196–209, 2024.
[76] Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue
Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos
Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Bar-
rett, and Ying Sheng. SGLang: Efficient execution
of structured language model programs. InAdvances
in Neural Information Processing Systems, volume 37,
pages 62557–62583. Curran Associates, Inc., 2024.
[77] Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu,
Yibo Zhu, Xuanzhe Liu, Xin Jin, and Hao Zhang. Dist-
Serve: Disaggregating prefill and decoding for goodput-
optimized large language model serving. In18th
USENIX Symposium on Operating Systems Design and
Implementation (OSDI 24), pages 193–210, Santa Clara,
CA, July 2024. USENIX Association.
17