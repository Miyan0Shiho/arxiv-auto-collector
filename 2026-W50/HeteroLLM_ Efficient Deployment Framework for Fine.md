# HeteroLLM: Efficient Deployment Framework for Fine-grained Disaggregated LLM Inference

**Authors**: Zifan He, Rui Ma, Yang Wang, David Sun, Jason Cong

**Published**: 2026-12-09 19:44:45

**PDF URL**: [https://arxiv.org/pdf/2612.15731v1](https://arxiv.org/pdf/2612.15731v1)

## Abstract
Long-context techniques in agentic LLM workloads, such as sparse attention, retrieval-augmented generation (RAG), and recurrent models, introduce computational heterogeneity across fine-grained sub-computations, while emerging systems pair dense, compute-centric hardware (e.g., GPUs) with dataflow, SRAM-centric hardware (e.g., FPGAs). This motivates fine-grained disaggregated inference beyond the prefill-decode separation. Prior work demonstrates its potential, but relies on manual deployment that requires a significant amount of device-specific code, making it challenging to integrate into LLM serving frameworks and limiting it to specific heterogeneous systems. We present HeteroLLM, a framework that automates this deployment with (1) a Memory Processing Pipeline (MPP) programming abstraction for development with a Pythonic interface for deployment, (2) a modeling- and profiling-guided explorer that finds the optimal mapping while reducing unnecessary development, and (3) a unified runtime that dynamically schedules across devices. Compared to manual deployment, HeteroLLM requires $3.5\sim 63\times$ fewer lines of code while maintaining or improving the performance. It generalizes across three levels of integration, achieving up to $1.66\times$ speedup and $1.17\sim2.70\times$ energy reduction over GPU-centric baselines on a PCIe-connected GPU-FPGA system, up to $2.5\times$ speedup on Ethernet-connected AWS G6E + F2 instances, and up to $1.14\times$ speedup on the AWS Trainium heterogeneous ASIC.

## Full Text


<!-- PDF content starts -->

HeteroLLM: Efficient Deployment Framework for
Fine-grained Disaggregated LLM Inference
Zifan He∗, Rui Ma†, Yang Wang†, David Sun∗, and Jason Cong∗
∗University of California, Los Angeles†Microsoft Research
Email:{zifanhe1202, dsun024}@g.ucla.edu, cong@cs.ucla.edu,{mrui, Yang.Wang92}@microsoft.com
Abstract—Long-context reasoning in agentic LLM workloads has
driven the memory processing techniques such as sparse attention
and retrieval-augmented generation (RAG). These advances introduce
computational heterogeneity across fine-grained sub-computations. Con-
currently, emerging hardware trends promote disaggregation between
dense, compute-centric hardware (e.g., GPUs) and dataflow, SRAM-
centric hardware (e.g., FPGAs), motivating fine-grained disaggregated
inference beyond the prefill-decode separation. Prior work demonstrates
the potential of this paradigm, but relies on manual deployment for
specific models and devices, which requires thousands of lines of device-
specific code, is hard to integrate into LLM serving frameworks, and does
not extend to emerging hardware. We present HeteroLLM, a framework
that reduces the engineering effort of fine-grained disaggregation and
generalizes it across heterogeneous systems while maintaining or im-
proving performance. HeteroLLM introduces (1) a Memory Processing
Pipeline (MPP) programming interface to define disaggregation, with
three Python APIs for integration into existing frameworks such as
vLLM, (2) a modeling- and profiling-guided explorer that reduces un-
necessary development while ensuring optimal mapping on real systems,
and (3) a unified runtime that dynamically schedules across devices. We
evaluate HeteroLLM on platforms with three levels of integration: a
PCIe-connected AMD MI210 + U55C FPGA system, ethernet connected
A WS EC2 G6E + F2 system, and the A WS Trainium heterogeneous ASIC.
Compared to prior manual deployment with limited platform support,
HeteroLLM reduces deployment effort with3.5∼63×fewer lines of code
while still maintaining or improving the speed by 3% on average. Over
GPU-centric baselines, it achieves up to1.66×speedup and1.17∼2.70×
energy reduction on GPU-FPGA system, up to2.5×speedup on G6E+F2,
and up to1.14×speedup on the A WS Trainium.
I. INTRODUCTION
Large Language Models (LLMs) have evolved from question an-
swering [1], [2] to coding agents [3], [4] and autonomous research [5],
[6], pushing context lengths to the million-token regime [7], [8]
and making inference efficiency a first-order concern. Prior roofline
analyses [9], [10] reveal a fundamentalcomputational heterogeneity
in LLMs: prefill is compute-bound and favorsdense, compute-centric
units, while decode is memory-bound and benefits fromdataflow,
SRAM-centricunits, which motivates disaggregated inference [11],
[12]. Industry trends reflect this direction, increasingly coupling
GPUs with specialized dataflow accelerators featuring large on-chip
SRAM capacity and bandwidth: NVIDIA’s Vera Rubin platform
pairs Rubin GPUs with Groq LPUs for low-latency decoding [13],
AWS and Cerebras combine Trainium with the Cerebras Wafer-
Scale Engine (WSE) for prefill-decode disaggregated inference [14],
and Amazon Trainium [15] and Google TPUs [16] place dense and
dataflow engines in the same package. Together, these systems mark
a shift from monolithic GPU inference toward hardware-specialized
deployment across emerging AI accelerators, underscoring the need
for a systematic programming and mapping methodology.
Beyond prefill and decode, modern techniques, including sparse at-
tention [17]–[19], RAG [20], [21], and recurrent/hybrid models [22]–
[25], introduce additionalcomputational heterogeneityamongfiner-
grained sub-computationsin LLMs, including attention, feedfor-
ward layers, KV-cache management, and database retrieval. ThisTABLE I
HETEROLLMVS.MANUAL FINE-GRAINED DISAGGREGATION[26].
DESIGN TIME IS ESTIMATED AT8HOURS PERFPGAKERNEL DESIGN.
Manual [26] HeteroLLM
Lines of code1.8∼3.5K per method30∼510(3.5∼63×fewer)
Design time∼32 h per deployment8∼16h (50∼75%fewer)
Integration Manually write kernels
and communicationsWrapped with Pythonic interface
Generalizability GPU-FPGA only Across interconnects (Ethernet, PCIe,
on-chip) and devices (GPU-FPGA,
Trainium)
heterogeneity is not limited to compute-bound versus memory-
bound behavior; it also extends to memory-access patterns and data
dependencies. For instance, sparse attention exhibits irregular data
access and data-dependent top-ksearch, favoringdataflow, SRAM-
centric units, whereas linear projections remain regular and suitable
fordense, compute-centric units.
This motivates a new inference paradigm:fine-grained disag-
gregated LLM inference. Recent work [26] demonstrates an LLM
efficiency improvement using this paradigm by decomposing LLMs
into a memory processing pipeline and offloading different stages
to the most suitable devices. However, it deploys each method
manually on a single GPU-FPGA system, which leaves three gaps
in engineering effort, integration, and generalizability before this
paradigm becomes widely adoptable (Table I):
•Engineering effort.Developers partition each method by hand,
write kernels for every device in its own programming model and
runtime, and manage cross-device buffers and communication.
•Integration.Each design carries its own runtime control, with-
out a common interface for integration into existing LLM serving
frameworks.
•Generalizability.The designs are limited to specific models and
devices, hindering extensibility to emerging hardware and new long-
context LLMs.
Closing these gaps raises a key question:How should LLMs be
disaggregated, mapped, and deployed across dense and dataflow de-
vices to exploit the computational heterogeneity among finer-grained
sub-computations?This can be addressed by three requirements:
•Specification of disaggregation of operations (R1).We need an
abstraction that supports the disaggregation and mapping of opera-
tions in LLMs on heterogeneous systems, serving as the infrastructure
that enables exploration and runtime management.
•Automated exploration of computation and data mapping (R2).
Given the partitioned sub-computations, this task searches for an
optimal deployment and mapping of data to dense, compute-centric
units or dataflow, SRAM-centric units to minimize latency.
•Runtime scheduling for real-system deployment (R3).The
optimal deployment strategy depends on user requests and system
configurations at runtime. Thus, the deployment must adapt to them.
arXiv:2612.15731v1  [cs.DC]  9 Dec 2026

Prior works [26]–[29] focus only on specific disaggregation con-
figurations. A general, systematic approach to meet these three
requirements is still absent.
In this work, we proposeHeteroLLM, a framework for efficiently
deploying fine-grained disaggregated LLM inference on general het-
erogeneous systems with dense and dataflow units connected through
available interconnects (Figure 1). With a Pythonic deployment
interface for convenient integration, it satisfies the three requirements:
•Four-stage Memory Processing Pipeline Interface for Fine-
grained Disaggregation: HeteroLLM abstracts LLMs with a four-
stageMemory Processing Pipeline (MPP)interface:Prepare Mem-
ory,Compute Relevancy,Retrieval, andApply to Inference. Beyond
the concept defined in [26], users can define the MPP at arbitrary
disaggregation granularity (at the operator level in sparse attention
or at the module level between attention and feedforward) and add
custom stages. Alocationattribute expresses the device on which
each stage is deployed, and the type and location checking serves as
a vehicle for verification in exploration and runtime scheduling. This
addressesR1.
•Modeling and Profiling Guided Design Space Exploration:
HeteroLLM conducts early end-to-end performance analysis via per-
stage roofline modeling that captures on-chip and off-chip memory
resources, cross-device communication, kernel launch, and hardware
constraints. This yields relative performance comparisons between
devices and an initial mapping that reduces unnecessary development
before a single accelerator kernel is written, and is further refined with
empirical profiling to converge to an optimal real-system deployment
to addressR2.
•Runtime Scheduling for Efficient Real-System Deployment:
HeteroLLM targets real-system deployment rather than simulated
DSE alone. To supportR3, HeteroLLM retrieves the deployment
strategy at inference time based on the detected user request and
system configuration, and dispatches each stage to the best-suited
device through a unified runtime interface that handles execution and
communication, allowing a single deployment to track the optimal
mapping as sequence length, batch size, or hardware changes.
We demonstrate HeteroLLM on three levels of integration: a
PCIe-connected AMD MI210 GPU + Alveo U55C FPGA system,
Ethernet-connected AWS EC2 G6E and F2 instances, and the on-
chip dense and GPSIMD engines of AWS Trainium, onto which we
map the Engram [30] memory module of DeepSeek-V4.1-Flash [31].
Compared with the manual deployment [26], HeteroLLM:
•reduces engineering effortwith3.5∼63×fewer lines of code
and50∼75%fewer FPGA stage designs;
•eases integrationinto existing Python-based LLM serving frame-
works through a Pythonic deployment interface, preserving compat-
ibility with the original model code;
•generalizesbeyond the GPU-FPGA system, with up to2.5×
speedup on G6E+F2, and up to1.14×module speedup (up to4.95×
on retrieval) on Trainium;
•maintains or improves performance, with 3% further speedup
on average over the manual deployment, and1.13∼1.66×geomean
speedup and1.17∼2.70×geomean energy reduction over GPU-
centric baselines across ten long-context LLM inference methods.
II. BACKGROUND ANDMOTIVATION
A. Disaggregated LLM Inference
Autoregressive LLM inference consists of two phases [9]: aprefill
phase that processes all input tokens in parallel to produce the first
output token, and adecodephase that generates tokens sequentially,with each step depending on previously generated tokens. Existing
LLM serving frameworks, such as vLLM [32] and SGLang [33],
primarily target homogeneous execution and run both prefill and
decode on the same GPUs.
The intrinsic heterogeneity between prefill and decode motivates
disaggregated LLM inference, which maps different computations
to specialized kernels or system components. A common approach
is prefill-decode disaggregation: DistServe [11] designs dedicated
kernels for the two phases, while GLITCHES [12] further exploits
system-level heterogeneity by executing the compute-bound prefill
and the memory-bound decode on different platforms. More fine-
grained disaggregation has also been explored. Step-3 [34] proposes
attention-FFN disaggregation with specialized kernels, and KTrans-
formers [27] extends this paradigm to heterogeneous systems by
decoupling attention and FFN execution across CPUs and GPUs.
Recent hardware trends in industry similarly point toward disag-
gregated LLM inference. NVIDIA’s Vera Rubin platform couples
GPUs with Groq LPUs for low-latency decoding: each LPU provides
∼500 MB of on-chip SRAM and up to 150 TB/s of bandwidth,
scaling to 256-chip systems that deliver thousands of tokens per
second and up to10×lower cost than GPU-centric baselines [13].
Concurrently, AWS and Cerebras propose fully disaggregated de-
ployments that separate compute-bound prefill on Trainium from
memory-bound decode on the CS-3 Wafer-Scale Engine (WSE),
which features 44 GB of on-chip SRAM and 21 PB/s of bandwidth,
achieving orders-of-magnitude higher effective bandwidth and high
token throughput over a high-speed interconnect [14]. Together, these
systems reflect a shift from monolithic GPU inference to hardware-
specialized deployment matched to the computational properties of
different stages.
B. Efficient LLM Inference Algorithms
Modern long-context LLM inference relies on three major algo-
rithmic families, each introducing distinct computation and memory-
access patterns:
•Sparse Attentionreduces the compute and memory complexity
of attention blocks by evaluating only a subset of attention scores.
Initially introduced with static sparse patterns in Longformer [17],
recent methods [19], [35], [36] adopt dynamic sparse attention whose
sparsity pattern adapts to the input and newly generated tokens to
preserve generation quality.
•Retrieval-Augmented Generation (RAG)[20] retrieves relevant
documents from an external database into the model context. While
standard RAG retrieves once per query, later methods [37], [38]
employ richer heuristics or trigger retrieval dynamically when the
model is uncertain about the next token.
•Recurrent Modelsprocess long inputs by chunking them into
segments and maintaining a recurrent state or memory across chunks,
reducing KV-cache memory complexity from linear to constant or
sublinear. This state can be stored as text [39] or embeddings [22]–
[24]. Modern hybrid LLMs [25] combine recurrent modules with
standard attention layers [40] to achieve long-context scalability while
retaining exact recall in selected layers.
C. Limitations of Existing LLM Disaggregation
The disaggregation above is limited to coarse-grained partitioning
that keeps modules such as attention and MoE on the same device.
However, sparse attention, RAG, and recurrent models introduce
more heterogeneity within the module, extending beyond compute-
bound versus memory-bound distinctions. In DeepSeek Sparse Atten-
tion (DSA) [35], linear projections and attention operations exhibit

1. Four-Stage Memory Processing
Pipeline Programming Interface2. Modeling & Profiling Guided DSE 3. Input & System Dependent
Runtime Scheduling
Frontend
load(*), read_memory(*), forward(*)
Memory Processing Pipeline Instance
Prepare
MemoryApply to
Inference
Compute
RelevancyRetrieval
Type & Location
CheckingPerf. Counter
APIKernel
LibraryInterm. Output
Memory Index Retrieved
Index / Memory
Relevancy ScorePipeline Functional Definition
Code Injection & Performance Counting
DF Unit Model / Profile Dense Unit Model / Profile
Heterogeneity-Aware Latency Estimation &
Exhaustive Search Exploration
All stages implemented?
Implement
KernelsKernel Design
RecommendationOptimal Deployment
StrategyNoYesUpdateDispatch Strategy
DatabaseHW & Input Env
Detection
Strategy Retrieval
Update Stage & Data Location
Per-Stage Runtime API:execute(*)
Unified Runtime
Dense Handler Comm. Handler DF Handler
Heterogeneous System Layer
Dense Compute-centric Unit (e.g., GPU, Tensor Engine)
HBMDataflow SRAM-centric Unit (e.g., FPGA, LPU, GPSIMD Engine)
PE Mem PE Mem PE Mem
PE Mem PE Mem PE MemHBMInterconnect
On-chip Wire, PCIe, Fabric, EthernetFig. 1. Framework overview of HeteroLLM: (1) HeteroLLM utilizes the four-stage Memory Processing Pipeline (MPP) interface to define disaggregation
granularity. (2) The design-space exploration combines roofline modeling with real-system profiling and iteratively refines the deployment strategy. (3)
HeteroLLM dynamically dispatches kernels to appropriate devices based on input and hardware configurations, with a unified runtime that handles execution
and cross-device communication.
Fig. 2. Timeline of an LLM with an inference optimization (e.g., DSA).
After generating memory and processing the input in the prologue, the LLM
executes the four-stage MPP and applies its intermediate output to generate
the next token in the epilogue.
regular, input-independent data access, whereas top-kselection has
irregular memory access and data-dependent control flow, making it
inefficient on GPUs even with optimized kernels [41]. Prior work [26]
thus offloads such irregular stages to an FPGA with the MPP
abstraction, demonstrating the potential of finer-grained disaggregated
LLM inference.
However, prior works [26], [27] remain limited to specific models
and devices, hindering extensibility to emerging hardware and LLMs.
To enable broader adoption of fine-grained disaggregated inference, a
unified and automated framework, analogous to homogeneous serving
frameworks such as vLLM [32] and SGLang [33], is required. Such a
framework must provide a user-friendly interface for integration and
development along with deployment support for disaggregation gran-
ularity selection, kernel and data mapping, and runtime scheduling
across system and input configurations.
D. Modeling the Memory Processing Pipeline (MPP) in LLMs
Despite differences across sparse attention, RAG, and recurrent
models, we can abstract these algorithmic optimizations into a
four-stage memory processing pipeline:Prepare Memory,Compute
Relevancy,Retrieval, andApply to Inference[26]. We use LLM
inference with DeepSeek Sparse Attention (DSA) [35] as an illus-
trative example. As shown in Figure 2, standard LLMs generate
memory (e.g., the KV cache produced during the prefill stage) for
later use. At the beginning of token generation, the LLM executes
a prologue to process input tokens (e.g., converting them into queryembeddings). The processed input and memory then enter the MPP,
whose intermediate output feeds the epilogue (e.g., FFN layers) to
produce the output token:
•Prepare Memory.Memory is transformed into memory indices
for fast search. In DSA, the LLM prepares memory by generating
lightweight key index vectors through linear projections and rotary
positional embeddings (RoPE).
•Compute Relevancy.The LLM then evaluates the relevance
between the processed memory and the current query using similarity
computations. In DSA, a multi-headed dot product with ReLU is used
as the scoring function.
•Retrieval.Based on relevance scores, the model selects a subset
of memory through top-kselection, thresholding, or linear combi-
nations. In DSA, the top 2048 tokens are retrieved for attention
computation.
•Apply to Inference.The retrieved memory is incorporated into
downstream computation, such as fine-grained sparse attention with
a multi-head latent attention (MLA) block in DeepSeek-V3.2 [35].
III. HETEROLLM OVERVIEW
As shown in Figure 1, HeteroLLM targets a system with a host
CPU orchestrating two categories of units connected through on-chip
wires, PCIe, or Ethernet:dense, compute-centric units(e.g., GPUs
or Tensor engines) optimized for compute throughput, anddataflow,
SRAM-centric units(e.g., FPGAs, LPUs, wafer-scale engines, or
GPSIMD engines) optimized for flexible data movement. It exposes
a Pythonic deployment interface (load,read_memory,forward)
for LLM developers to load kernels, read data, and execute the
pipeline, making it convenient to integrate into existing serving
frameworks (Section IV-A). Its backend comprises (1) the MPP devel-
opment interface (Section IV), (2) a modeling- and profiling-guided
explorer (Section V), and (3) an input- and system-aware runtime
scheduler with a unified per-device execution interface (Section VI).
IV. DEPLOYMENT ANDDEVELOPMENTINTERFACE
A. Usage Flow and Deployment Interface
To deploy an MPP, developers provide (1) its MPP definition,
i.e., the pipeline stages with kernels written in the native kernel

compose_pipe
MemoryInputQuery
OutputMemoryIndex.move(DENSE, DF) ScoreRetIndex.move(DF, DENSE)
RetMemoryPrepareMem
DENSEComputeRel
DFRetrieval
DF, mode=indexApplyMem
DENSE, mode=index
PrepareMem.execute(*)
location=Location::DENSE
run_dense_kernel(*)
run_df_kernel(*)ComputeRel.execute(*)
location=Location::DF
run_dense_kernel(*)
run_df_kernel(*)Retrieval.execute(*)
location=Location::DF
run_dense_kernel(*)
run_df_kernel(*)ApplyMem.execute(*)
location=Location::DENSE
run_dense_kernel(*)
run_df_kernel(*)Fig. 3. Programming Model of HeteroLLM. Each stage enforces its input and output data types. ForRetrievalandApplyMem, users can choose whether
to deliver the retrieved index or retrieved memory usingmode. Each stage has anexecutefunction that wraps kernels for each device and dispatches based
on the location attribute.
Wrapper (PyTorch module)
class HLAttention(nn.Module):
def __init__(self, ∗∗args):
self.m = hl.load("dsa")
self.m.read_memory(args)
def forward(self, ∗∗args):
self.m.forward(args)Model code in vLLM
if use_mha: ...
elif config.use_mla: ...
elif config.use_heterollm:
attn_cls = HLAttention
else: ...
self.self_attn = attn_cls(...)
Fig. 4. Example integration of HeteroLLM into an existing LLM serving
framework (e.g., vLLM) with the deployment interface and a PyTorch module
as the wrapper. Highlighted lines are the only code that involves HeteroLLM.
language of each device or taken from the HeteroLLM kernel library
(Section IV-B), and (2) the hardware parameters of the target system
(e.g., compute throughput and memory bandwidth of each device and
interconnect). The explorer (Section V) derives the optimal deploy-
ment strategies and stores them in the dispatch strategy database,
and the runtime (Section VI) dispatches stages accordingly during
inference. The serving framework only interacts with the deployment
interface (Table II).
Our Pythonic deployment interface allows users to deploy disag-
gregated inference on heterogeneous systems as if programming a
monolithic device, facilitating integration into existing LLM serving
frameworks such as vLLM [32] as an add-on. As illustrated in
Figure 4, to instantiate a DSA module in HeteroLLM, users first
callload( *)to initialize the target method, setting up devices
and communication channels across the heterogeneous system. Next,
read_memory( *)preprocesses static data (e.g., indexing vectors)
into hardware-friendly formats and places it in device memory (e.g.,
HBM). During inference, the model invokesforward( *)through
the standard attention interface, transparently executing the disaggre-
gated pipeline while preserving compatibility with the original model
code.
B. Programming Model
To disaggregate computations in LLMs, HeteroLLM first deter-
mines the subset of operations to accelerate and the granularity of
disaggregation. As shown in Table II and Figure 3, we model the
sub-computations of LLMs as four stage classes,PrepareMem,
ComputeRel,Retrieval, andApplyMem, one per MPP stage.
We adopt this abstraction for two reasons. First,modern LLMs have
features designed for memory processing: prior studies [42] show
that decoder-only Transformers implement memory-like operations,
where attention heads exhibit context-dependent retrieval analogous
to human episodic memory while feedforward layers consolidate
information into stable representations. Furthermore, recent surveys
interpret long-context LLM techniques through the lens of memory
systems, formalizing LLM inference as retaining, organizing, and
retrieving information during decoding across memory stored as
embeddings, text, or model parameters [43]. Second,the MPPeffectively characterizes the heterogeneity of LLM computations:
different stages exhibit distinct operational intensity, memory access
patterns, and data dependencies stemming from their functional roles.
Stages that construct or consume representations (PrepareMem,
ApplyMem) are dominated by dense, regular operations on fixed-
shape tensors, whereas stages that evaluate and filter memory
(ComputeRel,Retrieval) process large candidate sets with
memory-bound, irregular, and data-dependent control flow.
The programming model enforces structured communication across
stages following the data-transfer patterns observed across LLM infer-
ence methods: each stage exposes predefined input and output data
types.Memoryholds the bootstrapping data (e.g., the KV cache),
InputQuerythe data used to compute relevancy,MemoryIndex
the memory-search indices,Scorethe memory-importance values,
RetIndexandRetMemorythe selected indices and entries, and
Outputthe pipeline result. This strict typing provides a clear se-
mantic abstraction for understanding pipeline behavior, detects data-
formatting and communication errors early, and improves portability
so that kernels can be reused across pipeline instances adhering to
consistent stage interfaces. Amodeattribute (indexormemory)
controls whetherRetrievalpasses retrieved indices or retrieved
memory toApplyMem, supporting both index-based retrieval and
direct memory propagation in recurrent or hybrid architectures.
We map the sub-computations of LLMs to the stage classes
based on their functional roles, following the DSA stage assignment
introduced in Section II-D. The MPP also extends naturally to coarser
granularity: in attention-feedforward disaggregation, layer normaliza-
tion maps toPrepare Memory, attention toCompute Relevancy, value
projections toRetrieval, and feedforward layers toApply to Inference.
For flexibility, users can derive custom stages fromBaseStageto
connect multiple MPPs for computations that do not semantically
map to any MPP stage; these stages also define intermediate data
types derived over the base API abstractions (Table II). The mod-
ular pipeline enables flexible substitution of stage implementations
(e.g., replacingTopkRetrievalwith threshold-based retrieval)
and DSE-guided fusion of adjacent stages (e.g.,ComputeReland
Retrieval) into a single stage to reduce communication overhead
and improve execution efficiency.
C. Type and Location Checking for Disaggregation
HeteroLLM adopts a strongly typed design for both pipeline stages
and data objects to ensure that computation and data movement are
verified under predefined semantics. Data objects may share the same
underlying representation but encode distinct meanings:Memoryand
MemoryIndexcan both be floating-point matrices, yet the former
denotes latent KV embeddings and the latter indexing vectors, so they
cannot be used interchangeably. This strict typing enforces semantic
correctness while simplifying composition: stages are self-contained,

TABLE II
DEPLOYMENT ANDDEVELOPMENTINTERFACES OFHETEROLLM.
Deployment Interface(Python-based for integration; used to deploy an existing pipeline directly)
import heterollm as hlImport the HeteroLLM runtime library.m = hl.load("dsa")Load a predefined pipeline instance.
m.read_memory(c_kv)Load external memory into the pipeline.m.forward((c_q,k_r))Execute the pipeline.
Development Interface(C++-based for static/dynamic type checking and low-level control)
Pipeline Stages Description Pipeline Data Types Description
PrepareMem<Memory,
MemoryIndex>Prepare Memory: generate memory index from
memory for fast search.Memory<T>Memory generated by the LLM (e.g., the KV
cache).
ComputeRel<MemoryIndex,
InputQuery, Score>Compute Relevancy: compute relevancy score
between input queries and memory entries.MemoryIndex<T>Search index over memory (e.g., lightweight key
indexing vectors).
Retrieval<Score, Memory,
RetIndex, RetMemory, mode>Retrieval: extract relevant memory entries or their
indices.InputQuery<T>Input/query used to compute relevancy scores and
pipeline outputs.
ApplyMem<Memory, RetIndex,
RetMemory, InputQuery,
Output, mode>Apply to Inference: compute output using
retrieved memory (mode=memory) or indices
(mode=index).Score<T>Relevancy score between input query and memory
entries.
BaseStageBase class of all four stages; users can derive
custom stages from it.RetIndex<int>Indices of selected memory entries (used when
RetMemoryis not used).
compose_pipe([Stage1,
...])Compose the memory processing pipeline
instance.RetMemory<T>Selected memory entries (used whenRetIndex
is not used).
Output<T>Output produced by the pipeline.
Data Movement Description Device Location Description
DT.copy(src, dst)Copy data fromsrctodstdevice.enum Location{DF,
DENSE}Device where a data object or stage is deployed.
DT.move(src, dst)Move data fromsrctodstdevice.ST.set_device(dev)Assign a pipeline stage to a target device.
Type
checking
s1: PrepareMem
s2: ComputeRelFP8Index<uint8_t> MemoryIndex<float>
MemoryIndex<float> MemoryIndex<float>
check_format: even length 13
check_format: even length 12
Location
checkingDense
DFs1mi
s2s1mi
s2mimoves1mi
s2 mi_fcopy
Fig. 5. Type and location checking. Top: stages2rejects an input with
a mismatched data type at compile time, andcheck_formatrejects an
odd-lengthMemoryIndexat runtime. Bottom:s2on the dataflow (DF)
unit cannot consumemion the dense unit unlessmiis explicitly moved or
copied.
enabling developers to integrate multiple memory processing methods
by adhering to declared data types and communication constraints
without needing knowledge of internal implementations. Type safety
is enforced through both static and dynamic checking mechanisms
(Figure 5). At compile time, the native type system of the compiler
together with static assertions prevents mismatched types across
pipeline stages. At runtime, each stage invokescheck_format( *)
to validate data-dependent constraints (such as tensor shape parity)
that cannot be determined statically, ensuring that inputs satisfy
required structural and semantic assumptions before execution.
Each stage and data object carries alocationattribute indicating
its device placement. It provides a unified mechanism for mapping
kernels and data and lets developers and the explorer (Section V)
reason about spatial relationships between stages and data for accu-
rate performance modeling. During execution, kernels are dispatched
based onlocation, and outputs inherit the producer’s placement
unless they are explicitly transferred viamoveorcopy. HeteroLLM
further enforceslocation checkingto ensure data locality: if a stage
produces data on a dense device but the next stage executes on
a dataflow device, pipeline construction fails unless the data is
explicitly transferred (Figure 5).movemigrates data across deviceswhile releasing the source copy, whereascopyreplicates the data
for reuse. In practice,copyis useful when subsequent stages on the
same device reuse the data, whilemovefrees device memory for
incoming data from other stages. These primitives form the basis for
modeling communication.
V. MODELING ANDPROFILINGGUIDEDDSE
With the disaggregation granularity defined by the programming
model, HeteroLLM explores the optimal mapping of stages and data
to each device. To support general heterogeneous systems with di-
verse devices, HeteroLLM provides high-level, architecture-agnostic
modeling for early-stage exploration and progressively refines the
deployment strategy by integrating real-system profiling results.
A. Performance Counting and Modeling
HeteroLLM first estimates the latency of each MPP stage on each
device with a modified roofline model [44] that considers both the
on-chip and off-chip memory. Each stage can be decomposed into
multiple sets of operations with different compute precisions and
memory-bandwidth requirements. For a pipeline stageson target
deviced, we categorize operations by arithmetic precision into sets
Os={o 1, . . . , o n}. We assume that operations ino iincurBsram
i
bytes of memory access that remain on-chip between executions,
Boff
ibytes of off-chip memory access, andF iarithmetic operations
at precisionp i.Bsram
i must be smaller than the on-chip memory
capacity ofd. LetΠ d(pi)denote the peak compute throughput in
ops per cycle,βd
sram andβd
offbe the average on-chip and off-chip
memory bandwidths, andFbe the operating frequency. The latency
of executing all operations ino ion devicedcan be calculated as
Td
oi= max(︃
Fi
Πd(pi),Bsram
i
βdsram+Boff
i
βd
off)︃
/F.(1)
Assuming maximum computation resource and memory utilization on
each device, this estimated latency serves as a per-stage lower bound
and can be further refined using static analysis techniques from prior
works for kernel design on dataflow and dense devices [45], [46].

SuggestionsFPGA
GPU
model + profile → explore
PrepareMemGPU: 32 us
< FPGA: 1.1 ms
ComputeRelGPU: 9 us
< FPGA: 13 us
RetrievalGPU: 0.1 us
< FPGA: 10 us
ApplyMemGPU: 6 us
< FPGA: 23 us1
SuggestionsFPGA
GPU
model + profile → explore
PrepareMemGPU: 250 us
ComputeRelFPGA: 11 us
< GPU: 73 us
RetrievalFPGA: 9 us
< GPU: 36 us
ApplyMem GPU: 8 us14 us
7 us2
SuggestionsFPGA
GPU
model + profile → explore
PrepareMemGPU: 250 us
ComputeRelFPGA: 17 us
< GPU: 73 us
RetrievalFPGA: 13 us
< GPU: 36 us
ApplyMem GPU: 8 us14 us
7 us3
SuggestionsFPGA
GPU
model + profile → explore
PrepareMemGPU: 250 us
ApplyMem GPU: 8 usFused_
ComputeRel_
RetrievalFPGA_fused: 26 us
< FPGA: 17 us
+ 13 us14 us
7 us4Implement Kernels
Implement Kernels
Mapping did not change,
terminate → Kernel Fusion
functional definition GPU kernel FPGA kernelFig. 6. Iterative exploration with combined modeling and profiling for DSA on a GPU-FPGA system. HeteroLLM first searches for the optimal mapping
with roofline models built from the functional definitions and hardware configurations. As the user implements the suggested kernels, the models are replaced
by real-system profiling, and HeteroLLM explores kernel fusion once the mapping converges.
For hardware-dependent parametersΠ d(∗),βd
sram , andβd
off,
HeteroLLM retrieves configurations from pre-registered device pro-
files based on the target platform. In contrast, application-dependent
parameters (F i,Bsram
i ,Boff
i) are difficult to extract statically due to
input-dependent control flow, variable data sizes, and external library
calls. HeteroLLM thus employsruntime performance counting,
instrumenting each stage to collect arithmetic and memory statistics.
Arithmetic operations (e.g., add, multiply,log,exp) are counted
and rescaled relative to device-specific multiply-add cost. Memory
profiling assumes inputs and outputs reside in off-chip memory while
intermediates use on-chip memory. Developers can further refine the
profiling by annotating operation counts, precision, memory traffic,
and data placement.
B. Latency Estimation and Exploration
With the performance model, HeteroLLM estimates latency and
recommends stage deployments for different input environments (e.g.,
sequence length and batch size). The end-to-end latency combines the
stage latencies from Equation 1 with cross-device data-transfer and
kernel-launch overheads. For communication, we measure bandwidth
as a function of data size over available interconnects (Fabric, PCIe,
or Ethernet) and construct a piecewise linear functionf comm to
interpolate across data sizes. The kernel-launch latencyts
ddepends on
the device and whether it is being used for the first time (e.g., FPGA
bitstream loading). LetCbe the set of cross-device communication
operations used in the pipeline, with sizesB cforc∈C. The end-
to-end latency of the pipeline is
T=∑︂
s∈S∑︂
d∈D(ts
d+∑︂
o∈O sTd
o)·δs
d+∑︂
c∈CBc/fcomm (Bc)(2)
whereSis the set of stages in the pipeline,Dis the set of devices,
andδs
dis 1 if stagesis deployed on deviced.
Optimization Problem.HeteroLLM formulates the optimal stage
and data mapping as a latency minimization problem over (1) the
stage-to-device assignment variablesδs
d; (2) the cross-device com-
munication setC, which determines data movement (move, copy, or
no operation) between stages; and (3) the locations ofInputQuery,
Memory, andOutput, denoted asl i,lm, andl o:
min
δs
d,C,li,lm,loT,s.t.∑︂
d∈Dδs
d= 1,∀s∈S, δs
d∈ {0,1},
δs
d, C, l i, lm, losatisfy location constraints.(3)
Any variable assignment that passes the location checking in Section
IV-C satisfies the location constraints. This formulation scales to
multi-device scenarios by treating a cluster of dense or dataflow
devices as a single virtual device.Design Space and Search Method.With four stages and two device
types, the placement variablesδs
d,lm,li, andl oeach have two choices
(dense or dataflow device), and each communication operation inC
has three (move, copy, no-op). This yields23×33×24= 3456design
points (further pruned by location constraints), making exhaustive
search tractable; when user-defined custom stages expand the pipeline
and cause exponential growth, the problem can be reformulated as a
mixed-integer linear program (MILP) [47] and solved near-optimally
with standard solvers. With this early-stage exploration, HeteroLLM
can propose a mapping of MPP stages to dense and dataflow devices
and estimate the speedup over homogeneous systems, even for
emerging hardware, to assess whether fine-grained disaggregation is
worthwhile; we illustrate the estimated speedups for Rubin GPU +
Groq 3 LPU and Trainium 2 + Cerebras WSE-3 systems in Table V.
C. Combining Modeling and Profiling
The model only considers roofline analysis and operational inten-
sity, but other sources of heterogeneity (Section I) depend heavily
on device microarchitecture and kernel designs and are difficult to
estimate analytically. Thus, as developers write kernels based on
the early-stage strategy, HeteroLLM iteratively refines the strategy
by combining performance models with real-system profiling. We
adopt this progressive workflow because development effort differs
substantially across devices: a GPU kernel can be compiled and tested
in seconds, whereas compiling kernels for FPGAs, NPUs, and other
emerging hardware usually takes hours to days. Because of this long
turnaround time, HeteroLLM compares modeled and profiled device
latencies when available to make cautious accelerate-or-not decisions
before investing in accelerator kernel design.
Figure 6 presents an example for DSA on the GPU-FPGA system.
In the first iteration, the model favors a GPU-only deployment for its
high HBM bandwidth and compute throughput, so developers imple-
ment all four stages on the GPU. In the second iteration, with FPGA
models and real-system profiling of the GPU kernels, HeteroLLM
finds that the GPU misses the modeled performance due to low
effective memory bandwidth and computational resource utilization,
and movesComputeRel(inner-product scoring) andRetrieval
(top-kselection) to the FPGA. Profiling the two FPGA kernels
confirms this mapping in the next iteration, and the exploration
converges, requiring only two FPGA kernels to reach the optimal
design. Finally, HeteroLLM explores fusing adjacent stages on the
same device (ComputeRelandRetrievalin the example) by
combining their roofline models to estimate performance gain and
generating a fused template for developers, yielding an additional4µs
latency reduction. On GPU-FPGA systems (Section VII), this itera-

tive refinement eliminates 50%–75% of unnecessary, time-consuming
FPGA stage designs, significantly accelerating MPP development.
VI. RUNTIMESCHEDULING
The explorer may discover different optimal mappings for different
user requests and system conditions, which imply different com-
putational properties; for example, a larger batch size can increase
the data reuse of linear projections. HeteroLLM thus dynamically
switches stage and data mappings based on the incoming user request
and the dynamic nature of sequence generation (e.g., a growing
KV cache). Whenever developers evaluate new kernels with the
modeling-and-profiling flow, the resulting optimal strategies are saved
as configuration files that map hardware configurations and input
environments to stage-to-device mappings and the required cross-
device data transfers. Ranges of sequence lengths and batch sizes with
the same computational properties share one entry in thedispatch
strategy database.
For each incoming user request, the hardware and input-
environment detector captures the current system and request pa-
rameters and retrieves a matching strategy from the dispatch strategy
database. Strategy retrieval is not needed for every MPP launch if
the input environment is predictable. For example, in sparse-attention
decoding, each MPP execution increases the sequence length by one
while the batch size remains fixed, so the runtime records when the
optimal mapping changes and switches accordingly. Once a strategy
is selected, the runtime updates the device assignment and data
location of each stage and enablescopyormoveoperations when
needed for the input and output arguments, then prepares device-
specific execution contexts and initializes the pipeline for execution
using the unified runtime interface.
VII. EVALUATION
A. Experiment Setup
Hardware and tools.We evaluate three systems: (1) an AMD Instinct
MI210 GPU (6 nm, 64 GB HBM, 1.6 TB/s) and an AMD Alveo
U55C FPGA (16 nm, 16 GB HBM, 460 GB/s; 43 MB on-chip
SRAM, 32 TB/s) connected by PCIe Gen 4 on an AMD EPYC 7v12
host, the same setting as [26]; to avoid copying data through system
DRAM, we enable the U55C’s peer-to-peer (P2P) mode, use XRT
to allocate buffers allowing direct host-CPU access to U55C HBM,
and register these P2P buffers via the CPU for direct access from
the GPU; (2) AWS EC2g6e.4xlarge(NVIDIA L40S GPU) and
f2.6xlarge(AWS-customized AMD FPGA) instances connected
by the Elastic Network Adapter (ENA) [48]; and (3) AWS Trainium
3, a heterogeneous ASIC whose NeuronCores pair dense engines
(Tensor, Vector, and Scalar) with a GPSIMD engine of eight general-
purpose cores on a shared SBUF [15]. Kernels are written with ROCm
libraries and custom HIP kernels [49] for AMD GPUs, CUDA for
NVIDIA GPUs, Vitis HLS with TAPA [50] and AutoBridge [51] for
FPGAs, and the Neuron Kernel Interface (NKI) [52] with custom
C++ GPSIMD operators [53] for Trainium.
Workloads.We select ten long-context and long-document LLM
inference workloads spanning three categories:
•RAGincludes single-stage RAG, such as DRAGIN [37],
FLARE [21], and FS-RAG [54], which employ a lexical retriever to
select relevant documents from a database and augment the prompt,
differing in their retrieval trigger heuristics (DRAGIN initiates re-
trieval based on token-level attention scores, FLARE uses cross-
entropy loss/generation confidence, and FS-RAG retrieves for every
generated sentence), as well as two-stage RAG [55], which adds a
(a) FS-RAG on AWS G6E + F2
0123
1.06
500K1.13
1M1.25
2M1.59
4M1.93
10M2.52
20MSpeedup
Document countG6E baseline(b) Lines of code
101001K10K100K
11.6×
Sparse
Attn.63×
RAG18.4×
MemAgent3.5×
HMT/
TitansManual
HeteroLLMFig. 7. (a) End-to-end speedup of FS-RAG [54] deployed on AWS F2 and
G6E (L40S GPU) instances connected by ENA over the GPU-centric baseline.
(b) Lines of code of the manual GPU-FPGA deployment [26] and HeteroLLM,
with the reduction above each pair.
transformer reranker to refine the top-kcandidates produced by the
lexical retriever.
•Sparse Attentionincludes DSA [35] (introduced in Section II-D),
which performs sparse MLA via a lightweight indexer; LServe [36],
which organizes tokens into logical and physical pages and uses
per-page minimum and maximum vectors as indexing vectors for
block-sparse attention; and SeerAttention-R [56], which uses linear
projection and pooling layers to generate indexing vectors with top-k
or threshold heuristics.
•Recurrent Modelsinclude MemAgent [39], which generates tex-
tual memory for each segment using a special token and passes
it to the next segment, and Memory-as-Context methods, including
HMT [24] and Titans [23], which generate memory as embeddings
via a soft prompt and project the next segment as a query for cross-
attention to search relevant memory.
On Trainium, we further port the Engram n-gram memory block [30]
of DeepSeek-V4.1-Flash [31].
Baseline and Metrics.We report the end-to-end speedup relative
to the GPU-centric baseline and to the manual deployment in [26].
For the AMD GPU, we convert the existing optimized kernels to
HIP kernels using HIPIFY [57]. We also measure energy efficiency
in joules per request or joules per token, evaluated over document
counts for RAG and sequence lengths for the other methods. On
Trainium, the baseline is the hand-optimized NKI kernel of Engram
in vLLM Neuron, measured withneuron-explorer.
B. Deployment and Integration Efforts
Figure 7(b) shows a3.5∼63×reduction in lines of code (LoC)
for HeteroLLM compared with prior manual deployment [26]. The
Pythonic deployment interface simplifies the previously complex
kernel preparation, launching, and cross-device communication into
three lines of code, eliminating much of the effort required to
coordinate multiple device runtimes. Moreover, each method can use
optimized functions from the HeteroLLM kernel library to compose
the pipeline instead of writing all kernel code from scratch. For
integration, a method deployed with HeteroLLM enters a serving
framework through the PyTorch wrapper in Figure 4, and the same
wrapper is reused across methods by changing the pipeline instance
passed toload. The modeling-guided exploration further eliminates
50%–75% of the unnecessary FPGA stage designs (Section V-C): at 8
hours per FPGA design, a manual design that traverses all mappings
takes about 32 hours for the four stages, whereas HeteroLLM
implements only the one or two stages mapped to the FPGA (8∼16
hours).

TABLE III
OPTIMAL OPERATION AND DATA MAPPINGS FORLLMINFERENCE METHODS,CONSTRUCTED AND EXPLORED BYHETEROLLM (INF.:INFERENCE,
FREQ.:FREQUENCY,EMBED.:EMBEDDINGS).
Workload Ops on GPU Ops on FPGA Data on GPU Data on FPGA GPU-FPGA Comm. Data
Single-stage RAG LLM inf. BM25 score and top-kLLM weights word freq. & partial score query token, top-kIDs
2-Stage RAG Reranker, LLM inf. BM25 score and top-kLLM, reranker weights word freq. & partial score query token, top-kIDs
DSA (L <512K) Linear, RoPE, MLA lightweight indexer weights, latent embed. key indexing vectors top-kIDs, projected query
DSA (L≥512K) all operations – all data – –
LServe (L <1M) block-sparse attention max reduction, top-kweights, KV cache per-page min/max embed. top-kIDs, raw query
LServe (L≥1M) all operations – all data – –
SeerAttention-R Linear, Pooling dot-prod. score, top-kweights, KV cache compressed key embed. top-kIDs, projected query
MemAgent LLM Prefilling LLM Decoding LLM weights LLM weights, KV cache KV cache, first token ID
HMT/Titans LLM Prefilling Linear, cross-attention LLM weights, KV cache cross-attention weights,
memory vectorsquery, memory, and
retrieved vectors
TABLE IV
MAPPING OFENGRAM ONTOTRAINIUM ENGINES(TE/VE/SE:
TENSOR/VECTOR/SCALAR ENGINES).
Stage Engram
Prepare n-gram windows; table in HBM (DMA)
Relevancy 64-bit n-gram hash (GPSIMD)
Retrieval hit list (GPSIMD), gather (DMA)
Apply gate, attention GEMM (TE, VE, SE)
C. Optimal Mapping on Heterogeneous Systems
Table III shows the optimal operation and data mappings and the
required cross-device communication explored by HeteroLLM for
each method. From these results, we observe a common strategy:
dense, regular tensor operations (such as LLM prefilling, reranking,
linear projections, and block-sparse attention) benefit from the GPU’s
rich computational resources and stay on the GPU, while irregular,
memory-bound, and data-dependent computations (such as LLM
decoding, BM25 scoring, long-context dot-product scoring, max
reduction, and top-kselection) suffer from irregular access patterns
and limited data reuse on GPUs and are offloaded to customized
FPGA pipelines with high effective memory bandwidth and large on-
chip buffers. Correspondingly, HeteroLLM’s data mapping promotes
locality: large data structures such as the KV cache and indexing
vectors are placed next to the device that uses them to avoid high-
volume cross-device communication. The mapping is also dynamic:
for DSA and LServe, GPU-FPGA disaggregation is beneficial only
below a sequence-length threshold; as larger indexing structures and
their communication begin to dominate at very long sequences,
HeteroLLM dynamically switches back to GPU-centric execution
for DSA beyond 512K tokens and for LServe beyond 1M tokens,
ensuring that no method falls below the GPU-centric baseline.
The same strategy applies to heterogeneous ASICs such as
Trainium (Table IV), where the Tensor, Vector, and Scalar engines act
as the dense units and the GPSIMD engine as the dataflow unit: for
Engram, the gate and attention stay on the dense engines, while 64-bit
n-gram hashing and gathering list construction run on the GPSIMD
engine.
D. GPU-FPGA Systems
Figures 8 and 9 show that HeteroLLM consistently improves both
performance and energy efficiency over the GPU-centric baseline
across all ten RAG, sparse attention, and recurrent memory-oriented
workloads, achieving geomean speedups of1.23×for RAG,1.13×
for sparse attention, and1.66×for recurrent models, and geomeanenergy reductions of1.17×,1.27×, and2.70×, respectively. GPU-
FPGA systems achieve particularly large energy reductions for
MemAgent (up to4.38×, geomean4.34×) since FPGAs consume
only half as much power as GPUs during LLM decoding for
memory generation. Note that the U55C uses an older 16 nm process
technology, and more recent FPGAs such as the AMD V80 at 7 nm
could achieve even better performance.
HeteroLLM matches or outperforms the manual deployment
in [26], achieving a 3% further speedup on average despite requiring
far less code. For RAG, the gain comes from using precomputed
term frequency and inverse document frequency in BM25 score
computation. For sparse attention, as shown in Figure 8, the fixed
manual mapping of DSA and LServe degrades below the GPU-centric
baseline at long sequences, whereas HeteroLLM’s dynamic fallback
(Section VII-C) avoids this slowdown. At those crossover sequence
lengths (Figure 9), HeteroLLM incurs higher energy than the manual
design because its explorer prioritizes latency optimization over
energy efficiency.
E. AWS Multi-node Systems and Trainium
HeteroLLM is also applicable to other heterogeneous platforms be-
yond the PCIe-connected GPU-FPGA system targeted by the manual
deployment [26]. For looser integration over Ethernet, Figure 7(a)
shows the speedup of disaggregated FS-RAG on the multi-instance
F2 (AMD FPGA) + G6E (NVIDIA L40S) system. Even with 0.5
ms of TCP overhead, we still achieve up to2.5×speedup because
the end-to-end latency is on the order of hundreds of milliseconds
and the F2 instance achieves superior speedup in indexing and vector
search.
For tighter integration, on AWS Trainium [53], GPSIMD can
perform irregular hashing and gathering-list construction faster than
the vector and scalar engines. For Engram, GPSIMD operators speed
up hashing by1.79×at decode, retrieval by up to4.95×, and the
whole module by up to1.14×over the optimized kernel (Figure 10).
F . Discussion: Scaling to Batch Inference and Emerging Hardware
Batch Size Scaling.In cloud LLM serving, batch inference efficiency
is critical. Consistent with per-method batch-scaling trends [26],
scaling the batch size to 32 increases the speedup for sparse attention
(e.g., LServe from1.21×to1.86×) and RAG (e.g., FLARE from
1.20×to2.35×). Batching primarily benefits dense GPU kernels
(e.g., linear projections and FFNs) through improved compute and
weight reuse, whereas offloaded sparse scoring, retrieval, and BM25
operations remain input-dependent and cannot be shared across
samples; consequently, the irregular, memory-bound stages consume

500K1M2M4M10M20M0.81.01.21.41.6SpeedupDRAGIN
500K1M2M4M10M20M0.81.01.21.41.6FLARE
500K1M2M4M10M20M0.91.21.51.8FS-RAG
500K1M2M4M10M20M0.81.01.21.41.62-Stage
8K16K 32K 64K128K1.001.251.501.75MemAgent
2142152162172182192200.600.750.901.051.20SpeedupDSA
2142152162172182192200.751.001.251.50LServe
2142152162172182192200.80.91.01.11.2SA-R TopK
2142152162172182192200.80.91.01.11.2SA-R Thres.
1K 2K 4K 8K16K0.81.01.21.41.6HMT/TitansGPU-centric Baseline GPU-FPGA Manual Design HeteroLLMFig. 8. End-to-end speedup of HeteroLLM over the GPU-centric baseline and a manually optimized GPU-FPGA deployment [26] across all ten workloads
in single-batch inference. The horizontal axis represents document counts for RAG and sequence length for the remaining methods. HeteroLLM matches or
exceeds the manual deployment via precomputed TF-IDF BM25 kernels and runtime scheduling that switches back to GPU-centric execution at long sequences
for DSA (≥512K) and LServe (≥1M).
500K1M 2M 4M10M 20M0.000.150.300.45Energy (kJ/req)DRAGIN
500K1M 2M 4M10M 20MFLARE
500K1M 2M 4M10M 20MFS-RAG
500K1M 2M 4M10M 20M2-Stage
8K16K 32K 64K128K0153045Energy (kJ/req)MemAgent
214215216217218219220081624Energy (J/tok)DSA
214215216217218219220LServe
214215216217218219220SA-R TopK
214215216217218219220SA-R Thres.
1K 2K 4K 8K16K0.000.030.060.09Energy (kJ/req)HMT/TitansGPU-centric Baseline GPU-FPGA Manual Design HeteroLLM
Fig. 9. Energy efficiency in joules per request (kJ/req) or per token (J/tok) for the GPU-centric baseline, manually optimized GPU-FPGA deployment [26],
and HeteroLLM. GPU-FPGA disaggregation substantially reduces energy for MemAgent because the FPGA consumes roughly half the power of the GPU
during decoding for memory generation.
Decode (T=60) Prefill (T=1024) Prefill (T=2048)01×2×3×4×5×Speedup vs. opt. NKI1.79×
1.18× 1.19×2.51×4.95× 4.89×
1.05× 1.14× 1.14×n-gram hashing table retrieval whole Engram
Fig. 10. Speedup of custom GPSIMD operators [53] for Engram in DeepSeek-
V4.1-Flash on AWS Trainium 3 over the optimized kernel.
a larger fraction of end-to-end latency, amplifying the speedup of
FPGA offloading. Conversely, recurrent methods (HMT/Titans and
MemAgent) share model weights across requests in a batch on the
GPU, making GPU-centric batching faster; HeteroLLM’s runtime
detects this regime change and automatically switches to a GPU-
centric deployment at large batch sizes.
Device Scaling.GPU-FPGA disaggregation continues to deliver non-
trivial benefits even when paired with newer-generation GPUs suchTABLE V
EXPLORED OPTIMAL MAPPINGS AND ESTIMATED SPEEDUPS OF
EMERGING DISAGGREGATED SYSTEMS(RUBINGPU [58] + GROQ3
LPU [59]×8; TRAINIUM2 [60]×16+ WSE-3 [61])OVER
HOMOGENEOUS DENSE DEVICES FORDSA. PREP, COMP, RET,AND
APPLY DENOTE THE FOURMPPSTAGES INSECTIONIV-B.
Mapping Speedup vs. Seq. Len.
Dense Dataflow Prep Comp Ret Apply 256K 512K 1M
Rubin GPU Groq 3 Dense DF DF Dense4.0×4.7×1.6×
Trainium 2 WSE-3 Dense DF DF Dense2.6×4.7×8.8×
as the NVIDIA H100, for two reasons. First, for workloads whose
GPU baselines already offload parts of computation to CPUs, such as
BM25 lexical scoring in RAG, faster GPUs shrink the GPU portion
and widen the relative CPU bottleneck, making FPGA acceleration
even more impactful. Second, for irregular memory-bound operators
such as radix-sort-based top-kselection, GPUs remain constrained
by irregular memory accesses and on-chip scratchpad capacity for
histogram construction, whereas modern FPGAs such as the AMD
V80 provide 92 MB of on-chip scratchpad, exceeding that of the
H100.

Emerging Disaggregated Architectures.Beyond GPU-FPGA and
Trainium systems, we apply HeteroLLM’s MPP abstraction and
modeling-guided explorer to estimate latency improvements on
emerging large-scale disaggregated platforms. Table V reports the
optimal mappings and projected speedups for DSA on Rubin GPU
+ Groq 3 LPU (×8) and Trainium 2 (×16) + Cerebras WSE-3
systems. At long context lengths, the memory-bound lightweight
indexer (ComputeRelandRetrieval) becomes the primary
latency bottleneck, which is alleviated by the high on-chip SRAM
capacity and bandwidth of LPUs and wafer-scale engines. Notably,
the speedup divergence at 1M tokens stems directly from on-chip
SRAM capacity: the linearly growing latent KV and key-indexing
vectors overflow the eight Groq 3 LPUs’ aggregate 4 GB SRAM
between 512K and 1M tokens and spill to off-chip memory, reducing
speedup from4.7×to1.6×, whereas the WSE-3’s 44 GB on-
wafer SRAM keeps these structures on-chip at 1M tokens and allows
speedup to keep rising to8.8×.
VIII. CONCLUSION
We present HeteroLLM, a framework for fine-grained disaggre-
gated LLM inference on heterogeneous systems with dense and
dataflow units. It unifies computation and data mapping via a
four-stage memory-processing pipeline, derives deployment strate-
gies through modeling and profiling, and enables adaptive runtime
scheduling. Compared with manual designs, HeteroLLM requires
3.5∼63×fewer lines of code, can integrate into existing serving
frameworks through a Pythonic deployment interface, and maintains
or improves the end-to-end speed by 3% on average. It also general-
izes across various heterogeneous systems under three levels of inter-
connectivity, with1.13∼1.66×speedups over GPU-centric baselines
on the GPU-FPGA system, up to2.5×on the AWS G6E+F2 multi-
node system, and up to1.14×module speedup on AWS Trainium.
As GPUs increasingly pair with emerging accelerators, HeteroLLM’s
abstraction and automation offer a general path toward efficient LLM
inference deployment across this growing hardware landscape.
REFERENCES
[1] P. Rajpurkar, R. Jia, and P. Liang, “Know what you don’t know:
Unanswerable questions for squad,” inProceedings of the 56th Annual
Meeting of the Association for Computational Linguistics (Volume 2:
Short Papers), 2018, pp. 784–789.
[2] Y . Wang, X. Ma, G. Zhang, Y . Ni, A. Chandra, S. Guo, W. Ren,
A. Arulraj, X. He, Z. Jianget al., “Mmlu-pro: A more robust and
challenging multi-task language understanding benchmark,”Advances
in Neural Information Processing Systems, vol. 37, pp. 95 266–95 290,
2024.
[3] R. Sapkota, K. I. Roumeliotis, and M. Karkee, “Vibe coding vs. agentic
coding: Fundamentals and practical implications of agentic ai,”arXiv
preprint arXiv:2505.19443, 2025.
[4] A. Sohrabizadeh, J. Song, M. Liu, R. Roy, C. Lee, J. Raiman, and
B. Catanzaro, “Nemotron-cortexa: Enhancing llm agents for software
engineering tasks via improved localization and solution diversity,” in
Forty-second International Conference on Machine Learning, 2025.
[5] M. Du, B. Xu, C. Zhu, X. Wang, and Z. Mao, “Deepresearch bench:
A comprehensive benchmark for deep research agents,”arXiv preprint
arXiv:2506.11763, 2025.
[6] C. Lu, C. Lu, R. T. Lange, J. Foerster, J. Clune, and D. Ha, “The
ai scientist: Towards fully automated open-ended scientific discovery,”
arXiv preprint arXiv:2408.06292, 2024.
[7] Y . Kuratov, A. Bulatov, P. Anokhin, I. Rodkin, D. Sorokin, A. Sorokin,
and M. Burtsev, “Babilong: Testing the limits of llms with long context
reasoning-in-a-haystack,”Advances in Neural Information Processing
Systems, vol. 37, pp. 106 519–106 554, 2024.[8] Y . Bai, S. Tu, J. Zhang, H. Peng, X. Wang, X. Lv, S. Cao, J. Xu,
L. Hou, Y . Donget al., “Longbench v2: Towards deeper understanding
and reasoning on realistic long-context multitasks,” inProceedings of the
63rd Annual Meeting of the Association for Computational Linguistics
(Volume 1: Long Papers), 2025, pp. 3639–3664.
[9] H. Chen, J. Zhang, Y . Du, S. Xiang, Z. Yue, N. Zhang, Y . Cai, and
Z. Zhang, “Understanding the potential of fpga-based spatial acceleration
for large language model inference,”ACM Transactions on Reconfig-
urable Technology and Systems, vol. 18, no. 1, pp. 1–29, 2024.
[10] Z. Yuan, Y . Shang, Y . Zhou, Z. Dong, Z. Zhou, C. Xue, B. Wu, Z. Li,
Q. Gu, Y . J. Leeet al., “Llm inference unveiled: Survey and roofline
model insights,”arXiv preprint arXiv:2402.16363, 2024.
[11] Y . Zhong, S. Liu, J. Chen, J. Hu, Y . Zhu, X. Liu, X. Jin, and
H. Zhang, “{DistServe}: Disaggregating prefill and decoding for
goodput-optimized large language model serving,” in18th USENIX
Symposium on Operating Systems Design and Implementation (OSDI
24), 2024, pp. 193–210.
[12] F. Yang, X. Yang, H. Wang, Z. Wang, Z. Zhu, S. Zeng, and Y . Wang,
“Glitches: Gpu-fpga llm inference through a collaborative heterogeneous
system,” in2024 IEEE High Performance Extreme Computing Confer-
ence (HPEC). IEEE, 2024, pp. 1–7.
[13] NVIDIA, “NVIDIA Vera Rubin opens agentic AI frontier,” https://
nvidianews.nvidia.com/news/nvidia-vera-rubin-platform, Mar. 2026, an-
nounced at NVIDIA GTC 2026.
[14] Amazon Web Services and C. Systems, “Aws and cerebras part-
ner to deliver disaggregated ai inference with trainium and wafer-
scale engines,” https://www.aboutamazon.com/news/aws/aws-cerebras-
ai-inference, Mar. 2026.
[15] Amazon Web Services, “Trainium2 Architecture Guide for
NKI,” https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/
guides/architecture/trainium2 arch.html, 2025, AWS Neuron SDK
documentation.
[16] N. P. Jouppi, G. Kurian, S. Li, P. Ma, R. Nagarajan, L. Nai, N. Patil,
S. Subramanian, A. Swing, B. Towles, C. Young, X. Zhou, Z. Zhou,
and D. Patterson, “TPU v4: An optically reconfigurable supercomputer
for machine learning with hardware support for embeddings,” inPro-
ceedings of the 50th Annual International Symposium on Computer
Architecture (ISCA), 2023, pp. 1–14.
[17] I. Beltagy, M. E. Peters, and A. Cohan, “Longformer: The long-
document transformer,”arXiv preprint arXiv:2004.05150, 2020.
[18] N. Kitaev, Ł. Kaiser, and A. Levskaya, “Reformer: The efficient trans-
former,”arXiv preprint arXiv:2001.04451, 2020.
[19] J. Yuan, H. Gao, D. Dai, J. Luo, L. Zhao, Z. Zhang, Z. Xie, Y . Wei,
L. Wang, Z. Xiaoet al., “Native sparse attention: Hardware-aligned and
natively trainable sparse attention,” inProceedings of the 63rd Annual
Meeting of the Association for Computational Linguistics (Volume 1:
Long Papers), 2025, pp. 23 078–23 097.
[20] P. Lewis, E. Perez, A. Piktus, F. Petroni, V . Karpukhin, N. Goyal,
H. K ¨uttler, M. Lewis, W.-t. Yih, T. Rockt ¨aschelet al., “Retrieval-
augmented generation for knowledge-intensive nlp tasks,”Advances in
neural information processing systems, vol. 33, pp. 9459–9474, 2020.
[21] Z. Jiang, F. F. Xu, L. Gao, Z. Sun, Q. Liu, J. Dwivedi-Yu, Y . Yang,
J. Callan, and G. Neubig, “Active retrieval augmented generation,” in
Proceedings of the 2023 conference on empirical methods in natural
language processing, 2023, pp. 7969–7992.
[22] A. Gu and T. Dao, “Mamba: Linear-time sequence modeling with
selective state spaces,” inFirst conference on language modeling, 2024.
[23] A. Behrouz, P. Zhong, and V . Mirrokni, “Titans: Learning to memorize
at test time,”arXiv preprint arXiv:2501.00663, 2024.
[24] Z. He, Y . Cao, Z. Qin, N. Prakriya, Y . Sun, and J. Cong, “Hmt:
Hierarchical memory transformer for efficient long context language
processing,” inProceedings of the 2025 Conference of the Nations of
the Americas Chapter of the Association for Computational Linguistics
(NAACL), 2025, pp. 8068–8089.
[25] Qwen Team, “Qwen3.5: Towards native multimodal agents,” February
2026. [Online]. Available: https://qwen.ai/blog?id=qwen3.5
[26] Z. He, R. Ma, Y . Sun, and J. Cong, “Understand and accelerate memory
processing pipeline for large language model inference,” inProceedings
of the 43rd International Conference on Machine Learning (ICML),
2026, pp. 41 729–41 752.
[27] H. Chen, W. Xie, B. Zhang, J. Tang, J. Wang, J. Dong, S. Chen, Z. Yuan,
C. Lin, C. Qiu, Y . Zhu, Q. Ou, J. Liao, X. Chen, Z. Ai, Y . Wu, and
M. Zhang, “Ktransformers: Unleashing the full potential of cpu/gpu

hybrid inference for moe models,” inProceedings of the ACM SIGOPS
31st Symposium on Operating Systems Principles, 2025.
[28] D. Liu and Y . Yu, “CXL-SpecKV: A disaggregated FPGA spec-
ulative KV-cache for datacenter LLM serving,”arXiv preprint
arXiv:2512.11920, 2025.
[29] W. Jiang, M. Zeller, R. Waleffe, T. Hoefler, and G. Alonso, “Chameleon:
a heterogeneous and disaggregated accelerator system for retrieval-
augmented language models,”arXiv preprint arXiv:2310.09949, 2023.
[30] X. Chenget al., “Conditional memory via scalable lookup: A new axis
of sparsity for large language models,”arXiv preprint arXiv:2601.07372,
2026.
[31] DeepSeek-AI, “DeepSeek-V4.1-Flash: Pushing the limits of KV cache
compression,”arXiv preprint arXiv:2609.19969, 2026.
[32] W. Kwon, Z. Li, S. Zhuang, Y . Sheng, L. Zheng, C. H. Yu, J. Gonzalez,
H. Zhang, and I. Stoica, “Efficient memory management for large
language model serving with pagedattention,” inProceedings of the 29th
symposium on operating systems principles, 2023, pp. 611–626.
[33] L. Zheng, L. Yin, Z. Xie, C. L. Sun, J. Huang, C. H. Yu, S. Cao,
C. Kozyrakis, I. Stoica, J. E. Gonzalezet al., “Sglang: Efficient execution
of structured language model programs,”Advances in neural information
processing systems, vol. 37, pp. 62 557–62 583, 2024.
[34] B. Wang, B. Wang, C. Wan, G. Huang, H. Hu, H. Jia, H. Nie, M. Li,
N. Chen, S. Chenet al., “Step-3 is large yet affordable: Model-system
co-design for cost-effective decoding,”arXiv preprint arXiv:2507.19427,
2025.
[35] A. Liu, A. Mei, B. Lin, B. Xue, B. Wang, B. Xu, B. Wu, B. Zhang,
C. Lin, C. Donget al., “Deepseek-v3. 2: Pushing the frontier of open
large language models,”arXiv preprint arXiv:2512.02556, 2025.
[36] S. Yang, J. Guo, H. Tang, Q. Hu, G. Xiao, J. Tang, Y . Lin, Z. Liu, Y . Lu,
and S. Han, “Lserve: Efficient long-sequence llm serving with unified
sparse attention,”Proceedings of Machine Learning and Systems, vol. 7,
2025.
[37] W. Su, Y . Tang, Q. Ai, Z. Wu, and Y . Liu, “Dragin: Dynamic retrieval
augmented generation based on the real-time information needs of large
language models,” inProceedings of the 62nd Annual Meeting of the
Association for Computational Linguistics (Volume 1: Long Papers),
2024, pp. 12 991–13 013.
[38] T. Yu, S. Zhang, and Y . Feng, “Auto-rag: Autonomous retrieval-
augmented generation for large language models,”arXiv preprint
arXiv:2411.19443, 2024.
[39] H. Yu, T. Chen, J. Feng, J. Chen, W. Dai, Q. Yu, Y .-Q. Zhang, W.-Y . Ma,
J. Liu, M. Wanget al., “Memagent: Reshaping long-context llm with
multi-conv rl-based memory agent,”arXiv preprint arXiv:2507.02259,
2025.
[40] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez,
Ł. Kaiser, and I. Polosukhin, “Attention is all you need,”Advances in
neural information processing systems, vol. 30, 2017.
[41] L. Wang, Y . Cheng, Y . Shi, Z. Tang, Z. Mo, W. Xie, L. Ma, Y . Xia,
J. Xue, F. Yanget al., “Tilelang: A composable tiled programming model
for ai systems,”arXiv preprint arXiv:2504.17577, 2025.
[42] L. Ji-An, C. Y . Zhou, M. K. Benna, and M. G. Mattar, “Linking in-
context learning in transformers to human episodic memory,”Advances
in neural information processing systems, vol. 37, pp. 6180–6212, 2024.
[43] Y . Wu, S. Liang, C. Zhang, Y . Wang, Y . Zhang, H. Guo, R. Tang, and
Y . Liu, “From human memory to ai memory: A survey on memory
mechanisms in the era of llms,”arXiv preprint arXiv:2504.15965, 2025.
[44] S. Williams, A. Waterman, and D. Patterson, “Roofline: an insightful
visual performance model for multicore architectures,”Communications
of the ACM, vol. 52, no. 4, pp. 65–76, 2009.
[45] S. Basalama and J. Cong, “Stream-hls: towards automatic dataflow
acceleration,” inProceedings of the 2025 ACM/SIGDA International
Symposium on Field Programmable Gate Arrays, 2025, pp. 103–114.
[46] S. K. Muller and J. Hoffmann, “Modeling and analyzing evaluation cost
of cuda kernels,”Proceedings of the ACM on Programming Languages,
vol. 5, no. POPL, pp. 1–31, 2021.
[47] D. Bertsimas and J. Tsitsiklis, “Introduction to linear optimization,”IIE
Transactions, vol. 30, pp. 855–863, 1998.
[48] J. Barr, “Elastic network adapter – high performance network interface
for amazon ec2,” https://aws.amazon.com/blogs/aws/elastic-network-
adapter-high-performance-network-interface-for-amazon-ec2/, Jun.
2016, AWS News Blog.
[49] Advanced Micro Devices, Inc., “ROCm Libraries: Monorepo for ROCm
Libraries,” https://github.com/ROCm/rocm-libraries, 2025.[50] L. Guo, Y . Chi, J. Lau, L. Song, X. Tian, M. Khatti, W. Qiao, J. Wang,
E. Ustun, Z. Fanget al., “Tapa: A scalable task-parallel dataflow
programming framework for modern fpgas with co-optimization of hls
and physical design,”ACM Transactions on Reconfigurable Technology
and Systems, vol. 16, no. 4, pp. 1–31, 2023.
[51] L. Guo, Y . Chi, J. Wang, J. Lau, W. Qiao, E. Ustun, Z. Zhang,
and J. Cong, “Autobridge: Coupling coarse-grained floorplanning and
pipelining for high-frequency hls design on multi-die fpgas,” inThe
2021 ACM/SIGDA International Symposium on Field-Programmable
Gate Arrays, 2021, pp. 81–92.
[52] Amazon Web Services, “Neuron Kernel Interface (NKI),” https://
awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/index.html, 2025,
AWS Neuron SDK documentation.
[53] Z. He and J. Cong, “Exploiting native hardware heterogeneity: Custom
GPSIMD operators for accelerating emerging LLM memory on AWS
Trainium,”arXiv preprint arXiv:2611.11820, 2026.
[54] H. Trivedi, N. Balasubramanian, T. Khot, and A. Sabharwal, “Interleav-
ing retrieval with chain-of-thought reasoning for knowledge-intensive
multi-step questions,” inProceedings of the 61st annual meeting of the
association for computational linguistics (volume 1: long papers), 2023,
pp. 10 014–10 037.
[55] G. d. S. P. Moreira, R. Ak, B. Schifferer, M. Xu, R. Osmulski, and
E. Oldridge, “Enhancing q&a text retrieval with ranking models: Bench-
marking, fine-tuning and deploying rerankers for rag,”arXiv preprint
arXiv:2409.07691, 2024.
[56] Y . Gao, S. Guo, S. Cao, Y . Xia, Y . Cheng, L. Wang, L. Ma, Y . Sun,
T. Ye, L. Donget al., “Seerattention-r: Sparse attention adaptation for
long reasoning,”arXiv preprint arXiv:2506.08889, 2025.
[57] Advanced Micro Devices, Inc., “HIPIFY: Convert CUDA to Portable
HIP C++,” https://github.com/ROCm/HIPIFY, 2026.
[58] NVIDIA Developer Blog, “Inside the nvidia rubin platform: Six new
chips, one ai supercomputer,” https://developer.nvidia.com/blog/inside-
the-nvidia-rubin-platform-six-new-chips-one-ai-supercomputer/, Jan.
2026, accessed: 2026-03-27.
[59] ——, “Inside nvidia groq 3 lpx: The low-latency inference accelerator
for the nvidia vera rubin platform,” https://developer.nvidia.com/blog/
inside-nvidia-groq-3-lpx-the-low-latency-inference-accelerator-for-the-
nvidia-vera-rubin-platform/, Mar. 2026, accessed: 2026-03-27.
[60] Amazon Web Services, “Amazon ec2 trn2 instances,” https://aws.
amazon.com/ec2/instance-types/trn2/, 2025, accessed: 2026-03-27.
[61] Cerebras Systems, “Cerebras systems unveils third generation
wafer-scale engine,” https://www.cerebras.ai/press-release/cerebras-
announces-third-generation-wafer-scale-engine, 2024, accessed: 2026-
03-27.