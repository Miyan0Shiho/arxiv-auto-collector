# RecFormer: Unified Feature Interaction and Sequence Modeling from Co-Scaling to Industrial Serving

**Authors**: Tingyu Jiang, Yuan Le, Jianyang Zhai, Yang Feng, Xiongwen Yang, Chunwen Pan, Xin Xiong, Bin Hu, Kai Fu, Yunxing Xin, Chenhao Qiu, Tianxing Bu, Chengrui Zhang, Ling Chen, Zikai Xu, Zidong Gao, Chen Cai, Yufan Bai, Wei Wei, Xinyu Lv, Jianan Wang, Zexuan Cheng, Yuan Wang, Yue Liu, Xiangyu Zhang, Luxin Zhang, Anan Liu, Jiulong You, Jun Zhang, Lifeng Wang, Zhaoren Wu, Jie Jiang

**Published**: 2026-12-16 08:03:42

**PDF URL**: [https://arxiv.org/pdf/2612.26106v1](https://arxiv.org/pdf/2612.26106v1)

## Abstract
Industrial ranking models increasingly unify feature interaction and sequence modeling to scale dense capacity and sequence length. Yet most existing unified backbones struggle to handle heterogeneous fields and multi-domain histories while balancing efficiency with bidirectional information flow, often incurring high complexity or behavioral noise. We propose RecFormer, a unified Encoder--Decoder architecture designed for dense--sequence co-scaling and industrial serving. A Domain-Aware SeqEncoder (DASE) applies domain-specific attention to each behavior domain without candidate conditioning for efficient encoding, while a Target-Aware SeqEncoder (TASE) updates compact Seq Memory Tokens condensed from long histories with candidate feedback. A SeqDecoder then reads both encoded sequences and Seq Memory Tokens into heterogeneous non-sequential tokens for scalable feature interaction. We co-design this architecture with training and serving optimizations such as ragged operators, agentic kernel fusion, user-shared precomputation, and mixed-precision inference. Experiments on public benchmarks and an industrial advertising dataset show that RecFormer outperforms prior baselines and scales steadily with dense capacity and sequence length. In production, multi-channel distillation transfers knowledge from an 11.5B offline teacher to a 3.5BA1.9B student with 12K sequences for online serving. Deployed to full traffic in Weixin Video Accounts Ads pCVR without increasing serving cost, RecFormer-1.1B achieves a +2.16% GMV lift over MixFormer-1.1B, and scaling further to RecFormer-3.5BA1.9B adds another +3.12% GMV lift with higher serving throughput.

## Full Text


<!-- PDF content starts -->

RecFormer: Unified Feature Interaction and Sequence Modeling
from Co-Scaling to Industrial Serving
Tingyu Jiang∗, Yuan Le∗, Jianyang Zhai∗, Yang Feng∗, Xiongwen Yang∗, Chunwen Pan, Xin Xiong, Bin Hu, Kai Fu,
Yunxing Xin, Chenhao Qiu, Tianxing Bu, Chengrui Zhang, Ling Chen, Zikai Xu, Zidong Gao, Chen Cai, Yufan Bai, Wei
Wei, Xinyu Lv, Jianan Wang, Zexuan Cheng, Yuan Wang, Yue Liu, Xiangyu Zhang, Luxin Zhang†, Anan Liu†, Jiulong
You†, Jun Zhang, Lifeng Wang†, Zhaoren Wu†, Jie Jiang
Tencent Inc., Shenzhen, China
{travisjiang, yuanle, utemzhai, jimmyyfeng, captainyang, dereklzhang, ananliu, apolloyou, fandywang, jasonzrwu}@tencent.com
Abstract.Industrial ranking models increasingly unify feature interaction and sequence modeling to scale dense capacity and
sequence length. Yet most existing unified backbones struggle to handle heterogeneous fields and multi-domain histories while
balancing efficiency with bidirectional information flow, often incurring high complexity or behavioral noise. We proposeRec-
Former, a unified Encoder–Decoder architecture designed for dense–sequence co-scaling and industrial serving. A Domain-Aware
SeqEncoder (DASE) applies domain-specific attention to each behavior domain without candidate conditioning for efficient en-
coding, while a Target-Aware SeqEncoder (TASE) updates compact Seq Memory Tokens condensed from long histories with
candidate feedback. A SeqDecoder then reads both encoded sequences and Seq Memory Tokens into heterogeneous non-sequential
tokens for scalable feature interaction. We co-design this architecture with training and serving optimizations such as ragged
operators, agentic kernel fusion, user-shared precomputation, and mixed-precision inference. Experiments on public benchmarks
and an industrial advertising dataset show that RecFormer outperforms prior baselines and scales steadily with dense capacity and
sequence length. In production, multi-channel distillation transfers knowledge from an 11.5B offline teacher to a 3.5BA1.9B student
with 12K sequences for online serving. Deployed to full traffic in Weixin Video Accounts Ads pCVR without increasing serving
cost, RecFormer-1.1B achieves a +2.16% GMV lift over MixFormer-1.1B, and scaling further to RecFormer-3.5BA1.9B adds another
+3.12% GMV lift with higher serving throughput.
Keywords:Recommender systems; unified modeling; feature interaction; long-sequence modeling; efficient inference
∗Equal contribution.†Core contributors.
1 Introduction
Industrial advertising ranking systems process two types of inputs:
heterogeneous non-sequential features, such as user profiles, con-
text, and candidate-ad features, and multi-domain user behavior
sequences. The prevailing approach models non-sequential fields
with feature interaction networks [ 14,23,40,45,54] and behavior
histories with sequence encoders [ 4,6,13,24,51], then combines
their representations at a late stage. In this design, the interac-
tion network only receives compressed sequence representations,
limiting its ability to capture fine-grained relationships between
historical behaviors and candidate features.
This bottleneck becomes more pronounced as recommendation
models pursue Joint Scaling in two directions. Sequence Scaling
extends behavior histories to capture richer user interests, while
Dense Scaling increases model capacity to learn more complex
feature interactions. As longer histories provide more behavioral
information, the limited interaction between the two modules in-
creasingly restricts how much of this information larger models can
exploit. This has motivated recent work to model non-sequential
features and behavior sequences jointly within a unified back-
bone [5, 16, 18, 20, 21, 43, 46, 48].Despite this progress, most existing unified backbones still face
two major limitations. First, their architectures overlook structural
differences across feature modalities and behavior domains. MTGR,
OneTrans, and TokenFormer merge non-sequential fields and be-
havior sequences into a single self-attention stream [ 16,46,53],
while MixFormer and HyFormer apply the same reading and in-
teraction scheme across behavior domains despite their differing
sparsity, noise levels, and dependency ranges [ 20,21]. Second, while
unidirectional designs such as HELIX [ 48] sacrifice reverse informa-
tion flow for efficiency, bidirectional designs such as InterFormer
and Kunlun couple non-sequential features directly with full-length
raw behavior sequences, so that candidate-side features update the
sequence states in place [ 18,43]. Writing candidate information
back into long raw sequences at every layer raises FLOPs, injects
behavioral noise into feature interaction, and makes user-side se-
quence states candidate-dependent. As a result, existing unified
backbones struggle to balance computational efficiency with bidirec-
tional information flow, hindering efficient scaling and deployment
in industrial ranking.
To address these limitations, we propose RecFormer, a unified
Encoder–Decoder recommendation backbone that tailors sequence
modeling and feature interaction to their respective characteristics
1
arXiv:2612.26106v1  [cs.IR]  16 Dec 2026

while connecting them within each block. For Sequence Scaling,
RecFormer uses Domain-Aware SeqEncoder (DASE) to model de-
pendencies within each behavior domain independently of the
candidate. Specifically, DASE uses full self-attention for sparse, low-
noise primary-domain (ad) sequences to capture long-range de-
pendencies, and local sparse attention for longer, noisier auxiliary-
domain (non-ad) sequences to focus on local context and reduce un-
necessary computation. To enable reverse information flow without
writing candidates back into full-length raw sequences, RecFormer
condenses long histories segment by segment under candidate
guidance into a compact Personalized Memory Summary Sequence
composed of Seq Memory Tokens, preserving relevant patterns
while filtering out raw-sequence noise. Inside each block, a Target-
Aware SeqEncoder (TASE) updates these Seq Memory Tokens with
non-sequential features without altering raw sequence states, into
which no non-sequential information flows; the sequences of dif-
ferent domains likewise never interact directly, meeting only in
these summaries, so that cross-sequence dependency is modeled
on a compact representation rather than on the full histories.
As longer histories provide richer behavioral information, the
model also needs greater capacity to make effective use of it. Rec-
Former applies Dense Scaling directly within the compact space
of non-sequential tokens (Non-Seq Tokens) and Seq Memory To-
kens. For Non-Seq Token construction, it allocates more representa-
tion space to important fields while capturing combinations across
fields. Within each block, the SeqDecoder reads both the DASE-
encoded raw sequences and the updated Seq Memory Tokens into
the Non-Seq Tokens, then performs heterogeneous feature interac-
tion. Paired with TASE, this design achieves bidirectional informa-
tion exchange through compact memory representations at much
lower FLOPs and noise. A Per-Token Sparse Mixture-of-Experts
(PerToken-SMoE) further increases modeling capacity, using shared
experts for common patterns and routed experts for token-specific
patterns, allowing Dense Scaling to exploit longer behavior histo-
ries more effectively.
While this architecture enables Joint Scaling with reusable user-
side computation, deploying it at industrial scale still faces two
practical challenges: high training cost over long, variable-length
sequences [ 10] and strict online latency budgets when scoring hun-
dreds of candidates per request [ 26,41]. On the training side, Rec-
Former uses end-to-end ragged operators and structured masked
FlashAttention to eliminate padding and masked attention waste,
paired with agentic kernel fusion and sparse compilation to lower
operator and embedding overhead. On the serving side, because
DASE encodes raw sequence states independently of candidate ads,
RecFormer uses user-shared precomputation to compute and reuse
user-side sequence states across candidates and requests, alongside
indexed value broadcast and layer-aware mixed-precision inference
that keep online latency within budget.
These optimizations reduce computational overhead, but directly
serving the largest model remains costly under production latency
limits. RecFormer therefore pairs a large production teacher (up to
11.5B parameters and 12K-length sequences) with multi-channel
distillation aligning both logits and hidden states, transferring its
capacity to a compact 3.5BA1.9B student for online serving (12K-
length sequences, 34% inference MFU). With infra & model co-
design, RecFormer completes two successive full-traffic rolloutsin Weixin Video Accounts Ads pCVR without increasing serving
cost. RecFormer-1.1B achieves a +2.16% GMV lift over MixFormer-
1.1B, and upgrading further to RecFormer-3.5BA1.9B adds another
+3.12% GMV lift with higher serving throughput. The main contri-
butions of this paper are as follows:
•We propose RecFormer, a unified recommendation architec-
ture that jointly supports Dense Scaling and Sequence Scal-
ing across heterogeneous non-sequential fields and multi-
domain behavior sequences, while balancing computational
efficiency with bidirectional information flow.
•We present an infra & model co-design for RecFormer that
bridges large-scale unified modeling and industrial deploy-
ment, pairing efficient long-sequence training and reusable
multi-candidate serving with multi-channel teacher distilla-
tion to achieve full-traffic rollout without increasing online
serving cost.
•We empirically demonstrate sustained Joint Scaling up to
an 11.5B teacher and 12K-length sequences without early
saturation. RecFormer outperforms strong baselines on pub-
lic and industrial benchmarks, and successive full-traffic
rollouts deliver a +2.16% GMV lift from MixFormer-1.1B to
RecFormer-1.1B and an additional +3.12% GMV lift when
scaling to the distilled RecFormer-3.5BA1.9B student.
2 Related Work
2.1 Feature Interaction and Dense Scaling
Feature interaction models aim to capture high-order combina-
torial relations among user, candidate, and context fields. Early
approaches rely on structured inductive biases. FM models second-
order interactions via inner products of latent vectors [ 34], DeepFM
combines factorization machines with deep neural networks [ 14],
xDeepFM introduces explicit vector-wise crossing [ 25], and DCN
constructs bounded-degree cross features layer by layer [ 40]. While
effective at moderate scales, these architectures saturate quickly
as model width and depth grow. More recent work shifts toward
scalable dense ranking backbones. Wukong stacks factorization
machines with width and depth scaling strategies [ 45], RankMixer
and TokenMixer-Large scale industrial ranking models through
Token Mixing [ 23,54], and RankUp improves the representational
capacity of large-scale advertising models from a high-rank per-
spective [ 7]. Although these methods advance Dense Scaling, they
focus on non-sequential fields and typically treat behavior histo-
ries as compressed external inputs, leaving joint modeling with
multi-domain long sequences outside their scope.
2.2 Sequence Modeling and Scaling
Sequential recommendation models characterize how user in-
terests evolve across historical behaviors. Early designs such
as GRU4Rec [ 17], DIN [ 51], DIEN [ 50], SASRec [ 24], and
BERT4Rec [ 38] model behavior sequences through recurrent
states, target-conditioned attention, interest evolution, and Trans-
former self-attention. As industrial behavior histories continue
to lengthen, recent studies focus on scaling long-sequence mod-
eling efficiently. LONGER investigates the scaling behavior of
long-sequence models [ 4], STCA achieves linear length complexity
via stacked target-to-history cross-attention and request-level
2

batching [ 13], ReST pairs a recommendation-native reusable user
encoder with a lightweight candidate decoder [ 6], SequenceO1
extends end-to-end modeling to ultra-long histories with sketch
attention and low-rank caching [ 12], and VISTA decouples ultra-
long target attention into cached user-history summary tokens
and lightweight downstream candidate attention [ 8]. Despite
advancing Sequence Scaling, these sequence encoders evolve
largely independently of dense feature interaction backbones,
restricting fine-grained cross-modal fusion to late stages.
2.3 Unified Feature Interaction and Sequence
Modeling
To overcome the late-fusion bottleneck, recent studies model non-
sequential fields and behavior sequences jointly within a single
backbone. One line of work, represented by MTGR, OneTrans,
and TokenFormer [ 16,46,53], concatenates heterogeneous fields,
behavior tokens, and target features into a unified self-attention
stream, using mixed parameterization or layered attention pat-
terns to handle token heterogeneity. However, studies such as
TokenMixer-Large and UniMixer show that processing strongly
heterogeneous tokens within a single self-attention stream remains
suboptimal [ 15,23]. Another line, including MixFormer, HyFormer,
and HELIX [ 20,21,48], jointly scales dense capacity and sequence
modeling, yet applies a uniform reading and interaction scheme
across behavior domains without adapting to domain-specific spar-
sity, noise levels, and dependency ranges, while HELIX further
restricts information flow to a unidirectional path for serving ef-
ficiency. A third group, including WHALE, InterFormer, and Kun-
lun [ 3,18,43], organizes sequence reading and feature interaction
layer by layer or in an interleaved fashion. In particular, Inter-
Former and Kunlun couple non-sequential features with the full
raw sequences in both directions, so that candidate information is
written back into user-side sequence states. This makes those states
candidate-dependent and rules out reuse across candidates, while
interacting over the full history at every layer raises FLOPs and
lets behavioral noise flow into the interaction, making it difficult
to balance computational efficiency with bidirectional information
flow in industrial ranking.
2.4 Infra & Model Co-Design
Scaling industrial ranking models under strict latency and cost
budgets also depends heavily on system optimization and tight
alignment between model design and execution. On the sparse
training and compilation side, RecShard and AutoShard optimize
embedding table sharding and device placement [ 35,44], RECom
and RecFlex build domain-specific compilers for heterogeneous
embedding graphs and inference schedules [ 29,30], and FusedRec
and TorchRec accelerate distributed embedding lookup and com-
munication [ 19,22]. On the co-design side, Compute Only Once in-
troduces UG-Separation to share user-side computation across can-
didates [ 26], LLaTTE studies multi-stage Sequence Scaling and of-
floads heavy user modeling to an asynchronous upstream stage [ 41],
and ULTRA-HSTU co-designs input sequences, sparse attention,
model topology, and execution kernels [ 10]. Yet these efforts gen-
erally target isolated sparse subgraphs, asynchronous stages, orspecific sequential architectures, and rarely align end-to-end train-
ing and serving execution with a unified heterogeneous ranking
backbone.
3 RecFormer
3.1 Overall Architecture
Figure 1 presents the overall framework of RecFormer. On the input
side, the non-sequential fields 𝑋𝑢,𝑖(for user𝑢and candidate item 𝑖)
and the𝑅historical behavior sequences {𝑆𝑟}𝑅
𝑟=1are mapped to Non-
Seq Tokens and Seq Tokens by the Non-Seq Tokenizer and the Seq
Tokenizer, respectively; in addition, conditioned on candidate-item
information, the model aggregates the behavior sequences segment
by segment into a Personalized Memory Summary Sequence, which
is much shorter than the raw sequences and carries the behavioral
evidence relevant to the current candidate.
The backbone consists of 𝐿stacked RecFormer blocks. Within
each block, DASE encodes the raw sequences independently within
each behavior domain, applying full attention to the primary-
domain (ad) sequences and sparse attention to the auxiliary-domain
(non-ad) sequences, without using candidate information so that
the computation can be shared across candidates; TASE operates
on the much shorter memory summary sequence, which reads the
Non-Seq Tokens to obtain user, candidate, and context information
and then models dependencies within itself, so that the target
and the sequences interact in a unified way; SeqDecoder lets the
Non-Seq Tokens read the raw sequences and the memory summary
sequence and then perform feature interaction. The Non-Seq
Tokens𝑁(𝐿)of the last layer are fed to the prediction heads. The
concrete form of each module is given in Section 3.3.
3.2 Tokenizers
How heterogeneous inputs are tokenized directly affects the effi-
ciency and scalability of downstream feature interaction [ 7]. To
map non-sequential fields and multi-domain behavior sequences
into a shared token space, we design a Non-Seq Tokenizer and a
Seq Tokenizer.
3.2.1 Non-Seq Tokenizer.The Non-Seq Tokenizer applies two par-
allel paths: a Group-wise path and an Auto-Split path. The Group-
wise path constructs structured basic tokens according to feature
importance; the Auto-Split path jointly reads all fields and embed-
ding dimensions to produce token increments that enhance the
basic representation, supplementing learnable cross-field combina-
tions.
Value-aware Group-wise Tokenizer.The importance of dif-
ferent fields to the ranking target varies significantly. If all fields
use the same embedding dimension, more important fields can-
not obtain a representation space that matches their importance.
The Non-Seq Tokenizer partitions the fields into several tiers P
according to feature importance, and assigns a larger embedding
dimension𝑑𝑝to more important tiers. Within each tier 𝑝∈ P ,
the fields are further divided into 𝑛𝑝feature groups, and the set of
fields in the 𝑚-th group is denoted F𝑝,𝑚. For each feature group,
the embeddings 𝑒𝑓∈R𝑑𝑝of the fields in the group are first concate-
nated and then mapped to a token of unified dimension 𝑑through
3

Figure 1: Overall architecture of RecFormer. Left: the inputs are tokenized into Non-Seq, Seq, and Seq Memory Tokens. Right:
each RecFormer Block consists of the (a) Domain-Aware SeqEncoder (DASE), which encodes the raw sequence of each behavior
domain independently of the candidate; the (b) Target-Aware SeqEncoder (TASE), which updates the Seq Memory Tokens
together with the Non-Seq Tokens and enables cross-sequence interaction; and the (c) SeqDecoder, which reads the sequence
and memory representations into the Non-Seq Tokens for feature interaction. Arrows denote the direction of information flow.
a group-specific MLP:
𝑡base
𝑝,𝑚=MLP𝑝,𝑚(︂
Concat𝑓∈F 𝑝,𝑚𝑒𝑓)︂
∈R𝑑.(1)
The tokens of all feature groups are concatenated in order to obtain
the basic tokens 𝑇base∈R𝑛×𝑑, where𝑛=∑︁
𝑝∈P𝑛𝑝is the total
number of feature groups.
Auto-Split Residual Enhancement.Fixed grouping captures
only intra-group relations and misses cross-group combinations.
RecFormer pairs this base path with Auto-Split [ 23], which con-
catenates the embeddings of all fields into a vector 𝑥so that each
output token can jointly read all fields and embedding dimensions.
The output is taken as a token increment and written back to the
basic tokens through a zero-initialized per-token scaling coefficient
𝜶, as
𝑁(0)=𝑇base+𝜶⊙Reshape(MLP(𝑥),𝑛,𝑑),𝜶 0=0.(2)
Initializing 𝜶to zero zeroes out this residual branch at the begin-
ning of training so that the tokenizer reduces to the Group-wise
base path𝑇base, and the cross-field increment is introduced gradu-
ally during training. Therefore, Auto-Split complements learnable
combinations across fields and embedding dimensions while pre-
serving the Group-wise base path.
3.2.2 Seq Tokenizer.The Seq Tokenizer maps the multiple features
of each behavior to a representation of unified dimension. For
a behavior 𝑏𝑟,𝑙in the sequence 𝑆𝑟=(𝑏𝑟,1,...,𝑏𝑟,𝐿𝑟)of the𝑟-th
behavior domain, arranged in reverse chronological order so that
𝑏𝑟,1is the most recent, the embeddings of its multiple features areconcatenated and projected to yield ¯𝑠𝑟,𝑙:
¯𝑠𝑟,𝑙=Proj𝑟(︁𝑏𝑟,𝑙)︁.(3)
Encoding each behavior independently misses local sequence con-
text. RecFormer applies the mixing-and-reverting operator from
TokenMixer-Large [ 23] and mixes the2 ℎ+1behavior representa-
tions inside the neighborhood window [𝑙−ℎ,𝑙+ℎ] of position𝑙to
obtain a representation that incorporates local context:
˜𝑠𝑟,𝑙=LocalMix(︁¯𝑠𝑟,𝑙−ℎ,..., ¯𝑠𝑟,𝑙+ℎ)︁.(4)
LocalMix first mixes the behavior representations in the window
along the token dimension and then reverts them to the represen-
tation of a single position, and its parameters do not grow with the
sequence length. The mixed result is written back to the original
representation through a gated residual:
𝑠(0)
𝑟,𝑙=¯𝑠𝑟,𝑙+𝛾𝑟,𝑙(︁˜𝑠𝑟,𝑙−¯𝑠𝑟,𝑙)︁, 𝛾𝑟,𝑙=𝜎(︁𝑊𝑔[︁
¯𝑠𝑟,𝑙;˜𝑠𝑟,𝑙]︁)︁,(5)
where𝜎is the Sigmoid function, 𝑊𝑔is a learnable projection of
the gate, and 𝛾𝑟,𝑙controls how strongly the local context is written
back.
Memory Sequence Aggregation.To read long behavior his-
tories at an affordable cost while remaining aware of the target,
RecFormer compresses the Seq Tokens into a short memory sum-
mary sequence before the first block: conditioned on the candidate
item, it aggregates each segment of the sequence into one Memory
Token, balancing efficiency and effectiveness. Let 𝑞𝑢,𝑖=Proj𝑞(𝑋𝑢,𝑖)
be a target query derived from the candidate-item-related fields.
The sequence of the 𝑟-th behavior domain is partitioned by position
4

into𝐽𝑟non-overlapping segments {I𝑟,𝑗}𝐽𝑟
𝑗=1. Since recent behav-
iors are more informative for the current request, the segments
are shorter toward the recent end, so that recent behaviors are
preserved at a finer granularity. For each segment, 𝑞𝑢,𝑖is used as
the Query to compute attention weights over the Seq Tokens 𝑠(0)
𝑟,𝑙
(Eq.(5)) within the segment, which are then weighted and summed
to yield one Memory Token:
𝑚(0)
𝑟,𝑗=∑︁
𝑙∈I𝑟,𝑗𝛼𝑟,𝑙𝑠(0)
𝑟,𝑙, 𝛼𝑟,𝑙=Softmax
𝑙∈I𝑟,𝑗©­­
«(︁𝑊𝑄𝑞𝑢,𝑖)︁⊤(︂
𝑊𝐾𝑠(0)
𝑟,𝑙)︂
√
𝑑ª®®
¬,
(6)
where𝑊𝑄and𝑊𝐾are learnable projections and 𝛼𝑟,𝑙is the atten-
tion weight of each behavior in the segment with respect to the
current candidate. The Seq Memory Tokens of all segments are
concatenated in order to obtain the memory summary sequence
𝑀(0)=Concat 𝑟,𝑗(︂
𝑚(0)
𝑟,𝑗)︂
, whose length∑︁
𝑟𝐽𝑟is much smaller than
the total raw length∑︁
𝑟𝐿𝑟. Each Memory Token inherits the posi-
tion and the timestamp of the most recent behavior in its segment.
3.3 RecFormer Block
Each RecFormer Block takes as input the Non-Seq states, the
behavior-domain sequence states, and the memory summary states.
Within the block, DASE encodes each raw sequence inside its
own behavior domain, the TASE lets the memory summaries read
the Non-Seq states and builds dependencies among them, and
the SeqDecoder reads both the raw sequences and the memory
summaries and then performs feature interaction. Only the mem-
ory sequence aggregation, TASE, and SeqDecoder depend on the
candidate, so the output of DASE can be reused across the multiple
candidates of the same request.
3.3.1 Domain-Aware SeqEncoder (DASE).DASE models contextual
dependencies within each behavior domain to produce sequence
representations for the subsequent readout. A user’s long behavior
history consists of multiple sequences, each drawn from a differ-
ent domain. These include sequences of ad interactions from the
advertising domain and sequences of non-ad behaviors, such as
content consumption, from other domains. Because ad interactions
are relatively sparse, behaviors from other domains provide auxil-
iary signals. These domains differ in behavior density, noise level,
and effective dependency range, so a unified attention range can
hardly balance modeling capability and computational efficiency.
Therefore, DASE configures each behavior domain with an atten-
tion range that matches its own characteristics: primary-domain
behaviors are relatively sparse, less noisy, and directly related to
the ranking target, and thus use full attention to preserve long-
range dependencies across positions; auxiliary-domain behaviors
are denser, the sequences are longer, and weakly relevant informa-
tion is more abundant, and thus use sparse attention to suppress
distant noise while reducing computation.
Concretely, the visible range of each behavior domain is specified
by the attention mask
M(𝑟)
𝑖𝑗=⎧⎪⎪⎪ ⎨
⎪⎪⎪⎩0, 𝑟∈R pri,
0, 𝑟∈R auxand𝑗∈N 𝑟(𝑖),
−∞,otherwise,(7)whereRis the set of all behavior domains, Rpri⊂R andRaux⊂R
contain the primary-domain and auxiliary-domain behavior do-
mains, respectively, and N𝑟(𝑖)is the set of positions visible to
position𝑖in the auxiliary-domain sequence 𝑟, given by a sliding
window over the 𝑊most recent behaviors preceding 𝑖within the
same domain, together with𝑖itself.
Figure 2: Gated attention with rotary position and time em-
beddings. Queries and keys are rotated by the ordinal po-
sition (RoPE) or by their timestamps (RoTE), with a head-
specific granularity.
Because behaviors occur at irregular times, ordinal position alone
cannot reflect how recent a behavior is. Following RoPE [ 37] and
the Rotary Temporal Embedding (RoTE) of ReST [ 6], DASE rotates
the queries and keys, which are projected independently for each
behavior domain, before computing attention scores (Figure 2). The
attention heads are divided into two groups: one group uses RoPE,
whose rotation index is the ordinal position, and the other uses
RoTE, whose rotation index is a timestamp discretized at a head-
specific granularity such as one second, one minute, one hour, or
one day: within a behavior domain both the query and the key of a
behavior are rotated by the timestamp of that behavior, which is
fixed once the behavior is logged, so that the two indices differ by
the elapsed time between the two behaviors. Let 𝑞𝑎(𝑥)and𝑘𝑎(𝑥)
denote the query and the key of token 𝑥in head𝑎, and𝜋𝑎(𝑥)its
rotation index; the rotated query and key are then
˜𝑧𝑎(𝑥)=Rot Θ(︁𝜋𝑎(𝑥))︁𝑧𝑎(𝑥), 𝑧∈{𝑞,𝑘},(8)
whereRot Θ(·)is the block-diagonal rotary matrix.
In addition, DASE introduces Gated Attention [ 32], which applies
a sigmoid gate computed from the current sequence state to the
aggregated context before the output projection, so as to suppress
irrelevant or noisy context. Combining the domain mask, rotary
embeddings, and gated attention, block 𝑡updates each behavior-
domain sequence as𝑆(𝑡+1)
𝑟=DASE𝑟(𝑆(𝑡)
𝑟;M(𝑟)).
3.3.2 Target-Aware SeqEncoder (TASE).Whether a behavior se-
quence is aware of the target is critical for ranking, but letting the
full raw sequence perceive the candidate directly is not only com-
putationally expensive, it also makes the sequence states candidate-
dependent, so they can no longer be shared across candidates. Rec-
Former therefore lets the compressed memory summary sequence
perceive the target instead: its length is much smaller than that
of the raw sequence, which reduces the cost significantly, while
5

the encoding of the raw sequences by DASE remains candidate-
independent. Moreover, the memory summary sequence enables
cross-sequence interaction while avoiding the excessive noise of
interacting directly among the raw sequences.
However, the memory summary sequence obtained at the ag-
gregation stage is built solely from the query derived from the
candidate fields: each Memory Token summarizes only its own
segment, without incorporating user and context features or ex-
changing information across tokens. TASE therefore further up-
dates the memory summary sequence inside each block. It consists
of Gated Cross-Attention (GCA), Gated Self-Attention (GSA), and a
feed-forward network, where GCA and GSA both follow the gated
attention of Section 3.3.1. In addition, GSA rotates the queries and
keys of the Seq Memory Tokens in the same way as DASE.
First, GCA takes the Seq Memory Tokens as the Query and
reads the Non-Seq Tokens 𝑁(𝑡)to aggregate the user, candidate,
and context information into the Seq Memory Tokens, so that the
summaries, which so far reflect only the candidate query, are further
combined with user and context information:
˜︁𝑀(𝑡)
𝑟=𝑀(𝑡)
𝑟+GCA𝑟(︂
𝑀(𝑡)
𝑟;𝑁(𝑡))︂
.(9)
Second, GSA applies self-attention jointly over the Seq Memory
Tokens of all behavior domains: each domain 𝑟uses its own Q/K/V,
gate, and output projections on ˜︁𝑀(𝑡)
𝑟, while its queries attend over
the concatenated keys and values of all domains under a unified
softmax, building dependencies across segments and behavior do-
mains:
ˆ︁𝑀(𝑡)
𝑟=˜︁𝑀(𝑡)
𝑟+GSA𝑟(︂
˜︁𝑀(𝑡)
𝑟;˜︁𝑀(𝑡)
1,...,˜︁𝑀(𝑡)
𝑅)︂
.(10)
Finally, a feed-forward network applies a non-linear transformation
to each Memory Token to further fuse the above information:
𝑀(𝑡+1)
𝑟=ˆ︁𝑀(𝑡)
𝑟+FFN𝑟(︂
Norm(︂
ˆ︁𝑀(𝑡)
𝑟)︂)︂
,(11)
where FFN𝑟is a feed-forward network that is independent across
behavior domains and shares parameters across tokens, and Norm
is a normalization layer. The parameters of all the above steps are
configured independently per behavior domain.
3.3.3 SeqDecoder.SeqDecoder first reads the sequences and then
performs feature interaction. Since the Non-Seq Tokens correspond
to heterogeneous fields such as user, candidate, and context, their
demands on the sequences differ. To reflect the heterogeneity of
the fields, MixFormer [ 20] adopts a token-as-head readout, which
assigns a single attention head to each token, but the attention
dimension of each token is then restricted to the head dimension.
RecFormer therefore adopts Heterogeneous Cross Attention (HCA),
in which the Non-Seq Tokens act as the Query and read the raw
sequence state of each behavior domain and the memory summary
sequence, and each token uses its own Query, Gate, and Output
projections (Per-Token QGO) for every readout path while retaining
the multi-head readout, so that the attention dimension of each
token is several times that of MixFormer. HCA thus enlarges the
readout subspace available to each token while preserving fieldheterogeneity, at the cost of a modest increase in parameters:
˜︁𝑁(𝑡)=𝑁(𝑡)+𝑅∑︁
𝑟=1HCA𝑟(︂
𝑁(𝑡);𝑆(𝑡+1)
𝑟)︂
+HCA𝑀(︂
𝑁(𝑡);𝑀(𝑡+1)
1,...,𝑀(𝑡+1)
𝑅)︂
.(12)
Following Figure 2, since Non-Seq Tokens carry no sequence posi-
tion and no timestamp of their own, sharing instead the timestamp
of the request, the positional heads of HCA rotate only the key side
by the ordinal position and leave the Non-Seq queries unrotated,
whereas in the RoTE heads each sequence or memory key is rotated
by its own behavior timestamp and each Non-Seq query is rotated
by the request time. The key rotation therefore does not involve the
request time, and the two indices differ by the lag of the behavior
to the request.
In the feature-interaction step, the Non-Seq state passes through
token mixing and a per-token sparse mixture-of-experts network
(PerToken-SMoE) in sequence [23, 54]:
¯𝑁(𝑡)=Norm(︂
˜︁𝑁(𝑡)+TokenMixing(︂
Norm(︂
˜︁𝑁(𝑡))︂)︂)︂
,(13)
𝑁(𝑡+1)=Norm(︂
¯𝑁(𝑡)+PTSMoE(︂
¯𝑁(𝑡))︂)︂
,(14)
where TokenMixing is a parameter-free operator that mixes infor-
mation along the token dimension while keeping the number of
tokens unchanged, and PTSMoE applies an independent SMoE to
each token. Each SMoE consists of shared experts and routed ex-
perts: the shared experts always participate in the computation and
extract general interest representations, while the routed experts
are dynamically selected per token as Top- 𝑘to model personalized
information. The routing stage adopts a loss-free load-balancing
strategy [ 39], which maintains for each routed expert a dynamic
bias that only participates in expert selection, so that no additional
balancing loss is needed.
3.4 Teacher Scaling and Multi-channel
Distillation
Scaling up the dense parameters of RecFormer yields consistent
accuracy gains, but the online serving budget prevents us from
scaling up the online model itself. We therefore adopt knowledge
distillation: a large teacher, scaled up in width, depth, and sequence
length, is trained offline, and a lightweight student that fits the
serving budget is trained to inherit its capability. However, logit
distillation, e.g., RecDistill [ 9], transfers the teacher’s soft labels to
the student as supervision. Soft labels smooth the training target,
yet they convey only final predictions and carry little of the inter-
mediate representations the teacher forms over behavior histories,
item semantics, and higher-order feature interactions. The student
therefore inherits only part of the teacher’s gain, which caps the
knowledge transfer ratio.
Inspired by [ 47], RecFormer adopts multi-channel distillation
to widen the information channel from the teacher to the student.
The student is trained through three channels: (i) a main-task chan-
nel, supervised by ground-truth labels; (ii) a logit channel, which
matches the teacher’s soft labels through a distill tower; and (iii) a
hidden-state channel, which aligns the student’s hidden states with
6

Figure 3: Multi-channel Distillation. Teacher logits and mean-pooled hidden states are cached and loaded by the student, which
trains the main-task, logit, and hidden-state channels in parallel.
the teacher’s cached hidden state through a hidden head, transfer-
ring the intermediate knowledge that soft labels cannot convey.
As shown in Figure 3, the teacher is run once over the training
data and its logits and mean-pooled hidden state are written to a
cache; the student then reads these cached targets and optimizes the
three channels in parallel. In our main setup, we cache the mean-
pooled hidden state of the final teacher block (while the pipeline
also supports optional intermediate-block states) and optionally
store it in quantized form (e.g., FP8 or TurboQuant) to reduce cache
storage and I/O overhead. Logit distillation lets the student mimic
the teacher’s predictions, whereas hidden-state alignment lets the
student learn the higher-order interaction information between the
user and the behavior sequence that the teacher encodes. The three
channels are optimized jointly,
Ltotal=L CE+𝜆KDLKD+𝜆hiddenLhidden,(15)
whereLCEis the cross-entropy loss of the main task, LKDis the soft-
label distillation loss, Lhidden aligns the student hidden states with
the teacher hidden state, and 𝜆KDand𝜆hidden weight the two distil-
lation channels. Appendix A provides the detailed formulations of
LKDandLhidden . Since the teacher is frozen during distillation, its
logits and hidden states are computed once and cached, so student
training requires no teacher forward pass. At serving time, the
distillation channels are discarded and only the main-task channel
is kept, so the gains from distillation come at no additional online
cost.
4 Infra & Model Co-Design for Training and
Inference
Industrial training focuses on throughput and cost, while online
serving must meet strict latency and throughput budgets. Rec-
Former aligns its model topology with the execution graph at designtime so that training and inference share one execution path and
benefit from the same core optimizations. We describe the training
and inference optimizations below, with implementation details in
Appendix B.
4.1 Training-Side Optimization
The training throughput of long-sequence recommendation models
is constrained by three kinds of overhead: wasted computation and
memory caused by variable-length sequences, a large number of
fine-grained operators produced by heterogeneous attention and
mixture-of-experts structures, and the per-table computation and
collective communication of hundred-billion-scale sparse parame-
ters. RecFormer optimizes each of these overheads as follows.
4.1.1 End-to-End Ragged Operators.Behavior sequences in indus-
trial recommendation are highly sparse and skewed in length,
and padding them to the maximum length in a batch wastes a
large amount of computation and memory on the few longest se-
quences. RecFormer uses end-to-end ragged operators, represent-
ing the whole batch with a compactly packed valid-token tensor
and an offset array, and the ragged representation runs through
side-information fusion, QKV/FFN projections, and attention, so
that every operator directly consumes and produces packed states
without repeated padding and unpadding between layers. As a re-
sult, the computation of projection, FFN, and attention scales with
the number of valid tokens rather than with the maximum length.
Compared with fixed-length computation, ragged variable-length
operators are more likely to cause imbalanced GPU load; we there-
fore adopt Persistent CTA scheduling, where a fixed pool of CTAs
continuously fetches tasks from a global task queue and dynamic
task stealing smooths the long tail. In our industrial advertising sce-
nario, compared with fixed-length computation, end-to-end ragged
7

Figure 4: User-shared precomputation. The User-side computation is moved forward to the retrieval stage, and the Item side
reuses the cached keys/values for all candidates of the request.
operators cut both the memory footprint and the computation
FLOPs by more than 80%.
4.1.2 Structured Masked FlashAttention.The RecFormer structure
introduces several kinds of masked attention computation, which
standard FlashAttention-4 [ 42] cannot support efficiently under
arbitrary masks. We therefore implement Masked FlashAttention-4,
which decomposes an arbitrary global mask into four local tile
types (SKIP, FULL, upper-triangular, and lower-triangular). All
sparse patterns share one execution path, and masked-out tiles are
skipped during plan generation. Specifically, the tokens in DASE are
partitioned into segments by sample and behavior domain, and a
segment-level type matrix describes the relation between segments,
so that sample isolation, masking between behavior domains, and
full or windowed visibility within a domain are uniformly expressed.
Based on the segment structure, the kernel directly generates the
forward and backward execution plans without scanning the com-
plete tile grid, and SKIP tiles do not enter the plan, neither loading
K/V nor computing𝑄𝐾⊤, Softmax, and the weighted sum over𝑉.
4.1.3 Agentic Kernel Fusion.RecFormer contains a large number
of fine-grained operators, and executing them operator by operator
brings considerable intermediate tensor traffic and kernel launch
overhead. We apply Agentic Kernel Fusion to organize operator
fusion into a closed loop of five steps and run it on the real training
procedure through two nested loops (Appendix B.1). The fusion
is applied to the DASE attention prologue and epilogue as well
as to the expert routing and per-token mixture-of-experts feed-
forward in the SeqDecoder, reducing the number of kernels from 83
to 13, a reduction of about 84.3%, and improving both training and
inference throughput by more than 30% over a torch.compile +
manual fusion baseline. Since the two paths share the same fused
implementation, the serving-side gain comes without separate cost.
4.1.4 Sparse Compilation Optimization.The sparse embedding
parameters of recommendation models reach the hundred-billion
scale, yet the sparse path is usually a black-box node in the com-
putation graph, so cross-table and cross-stage opportunities are
hard to exploit by existing parameter sharding methods, domain
compilers, and fused embedding systems [ 19,29,30,35,44], which
each handle only storage mapping, inference graphs, or tables withconsistent configurations. We therefore adopt the SparseLift sparse
compiler [ 2]: it recovers sparse semantics from the model, estimates
the benefit of each strategy with an incremental cost model relative
to the current plan, and lets a constraint-aware planner organize
the selected strategies into four kinds of transformations: commu-
nication aggregation, subgraph parallelization, code generation,
and latency hiding (Appendix B.2). The resulting plan is generated
at initialization and reused throughout steady-state training. On
an industrial training task, SparseLift improves steady-state train-
ing throughput by 16.5% and 6.9% over the native baseline and
manual sparse tuning, respectively; on the public DLRM bench-
mark, it achieves 1.60 ×and 1.26×model execution speedup over
DLRM-Baseline and TorchRec [22], respectively.
4.2 Inference-Side Optimization
Online serving faces more stringent constraints: the end-to-end
latency of an advertising recommendation request is usually sev-
eral hundred milliseconds, and the budget left for a single module
such as fine ranking is even tighter, while the system serves tens of
billions of requests per day. Meanwhile, multiple candidates in the
same request repeatedly compute the same user states and repeat-
edly transfer identical sparse features, and per-request latency is
highly sensitive to kernel launch and synchronization. We optimize
inference along three dimensions: state reuse, computation, and
communication.
4.2.1 User-Shared Precomputation.A request usually contains a
single user and several hundred candidate ads, which leaves room
for optimizing the shared user computation. RecFormer splits the
inference graph into a candidate-independent User side and a
candidate-dependent Item side, and all candidates of the same re-
quest can share the User-side computation (e.g., the sequence states
output by DASE and their keys/values, i.e., the KV cache), so that
the User-side cost does not grow with the number of candidates.
Inspired by the separation of prefill and decode in large language
models [ 31,49], RecFormer detaches the User-side computation and
moves it forward to the retrieval stage (Figure 4), so that the ranking
stage directly consumes the precomputed keys/values and compact
states, which releases more latency budget for ranking under a
fixed latency limit. With the extra latency headroom, the requests
8

of multiple users within a short time window can further be merged
into one cross-user batch (the batch size can be increased to more
than 3×that of batching in ranking), so that a single parameter
read serves multiple Users and Items in parallel and the memory-
access bottleneck is alleviated. Precomputation and batch grouping
together bring more than 50% performance improvement for models
with hundred-GFLOPs scale.
As the computation keeps growing, the KV cache can further
be moved offline across tiered storage (GPU HBM, CPU DRAM,
and remote cache), where the results are stored keyed by the user
identifier, the model version, and the behavior sequence version, so
that they can be reused not only across the 𝑀candidates of a request
but also across requests of the same user. Because the rotated keys
carry only the behavior timestamps, they do not depend on the
request time and are computed once, whereas the queries are rotated
at readout with the current request time. When the model version
changes, the cache is invalidated and recomputed in full.
4.2.2 Layer-aware Mixed-Precision Inference.Different modules
vary in numerical sensitivity and weight or activation distributions
are uneven, so uniformly quantizing the entire model to FP8 risks ac-
curacy degradation or numerical overflow. We apply a layer-aware
mixed-precision strategy, configuring FP8 weights and activations
for GEMM-intensive modules suitable for low-precision execution
while preserving BF16 or FP32 for numerically sensitive modules,
with per-channel scaling for weights and dynamic per-token scaling
for activations to avoid numerical overflow. Preventing overflow
with dynamic scaling avoids inserting extra normalization between
the up- and down-projections of the SwiGLU FFN and enables
wider kernel fusion. Aligning GEMM shapes to the target hardware
further reduces padding waste and kernel launch overhead while
better utilizing Tensor Cores. Experiments show that this scheme
improves performance by more than 50% over BF16 and 270% over
FP32.
4.2.3 Indexed Value Broadcast.Long-sequence features greatly
increase sparse embeddings. Within a serving batch, multiple can-
didates of the same user and high-frequency IDs share a large
fraction of identical sparse feature keys, so transferring expanded
per-sample embeddings wastes PCIe bandwidth and adds redun-
dant memory access and latency. RecFormer adopts Indexed Value
Broadcast: the sparse feature keys are deduplicated on the CPU side,
only the unique feature values and a compact index are transferred
to the GPU, and the GPU restores the per-sample layout by index
scatter, keeping the feature order and input semantics unchanged.
The transfer volume thus depends on the number of unique features
rather than on the number of per-sample features. Experiments
show that this reduces host-to-device (H2D) transfer volume by
more than 75% and lowers communication latency by more than
10 ms.
5 Experiments
We evaluate RecFormer offline on two public benchmarks and an
industrial advertising dataset and conduct online A/B tests in the
industrial system. The experiments cover overall effectiveness and
efficiency, key design choices, scaling behavior, teacher training
and distillation, and online deployment effectiveness.5.1 Experimental Setup
Datasets.We evaluate on two chronologically split public bench-
marks, TaobaoAd [ 1] and TAAC-2025 [ 28], together with a large-
scale industrial advertising dataset. TaobaoAd contains 26.5M ad
impressions across 1.14M users over 8 days with 16 Non-Seq fields,
combining item histories with brand features truncated to 300
events. TAAC-2025 uses the TencentGR-10M benchmark of 10M
user sequences with four side-information fields, truncated to 100
events. The industrial dataset is collected chronologically over
roughly 2.5 years from a large-scale production advertising pCVR
system and contains over 20 billion samples. Each sample contains
more than 1,000 Non-Seq fields covering user, candidate ad, and
request context, together with multi-domain behavior sequences of
up to 12K events across primary ad domains and auxiliary domains
such as content, whose length distribution, sparsity, and noise level
differ significantly. Across all datasets, the sparse attention on the
auxiliary domains uses a sliding window of𝑊=16behaviors.
Baselines.For the industrial dataset, we select LONGER +
RankMixer, OneTrans, HyFormer, and MixFormer as comparison
methods [ 4,20,21,46,54]. LONGER + RankMixer combines a
feature interaction model with a long-sequence modeling model
and represents the modular compositional solution; OneTrans,
HyFormer, and MixFormer jointly perform feature interaction and
sequence modeling within a unified backbone and represent unified
modeling methods. All methods share the same training data,
input features, prediction heads, and optimization and evaluation
protocols. All models in the offline comparison are trained from
scratch without teacher distillation, so the offline gains reflect the
architecture and scaling of RecFormer alone; the effect of teacher
training and distillation is studied separately in Section 5.5. On the
public benchmarks, we compare against the same four baselines
under matched dense parameter budgets, with all methods sharing
the same Non-Seq and Seq Tokenizers so that the comparison
isolates the differences in the backbone.
Evaluation Metrics.Offline experiments evaluate ranking qual-
ity with the Area Under the ROC Curve (AUC). We report absolute
AUC on both public datasets. On the industrial dataset, the overall
performance and ablation results are reported as the AUC change
(ΔAUC) relative to the respective base configuration. Efficiency is
characterized by the number of non-embedding parameters and the
forward FLOPs per sample. Online experiments report the relative
lift of business metrics such as GMV in A/B tests with respect to
the control group.
5.2 Overall Performance
Results on Public Datasets.Table 1 summarizes performance on
TaobaoAd and TAAC-2025. On the public benchmarks, where histo-
ries are short and behaviors are simple and comparatively noise-free,
late fusion already captures most of the interaction that matters, so
the unified baselines bring little gain over LONGER + RankMixer.
RecFormer still improves over both families under this regime and
achieves the highest test AUC on both benchmarks, indicating that
its gains are not confined to the long-history industrial setting.
9

Table 1: Performance comparison on the public datasets
TaobaoAd and TAAC-2025.
Dataset Model Val AUC↑Test AUC↑
TaobaoAdLONGER + RankMixer0.6115±0.0020 0.6025±0.0016
OneTrans0.6099±0.0034 0.5993±0.0043
HyFormer0.6071±0.0021 0.5981±0.0018
MixFormer0.6002±0.0008 0.5921±0.0009
RecFormer0.6143±0.0018 0.6051±0.0021
TAAC-2025LONGER + RankMixer0.7775±0.0003 0.7685±0.0002
OneTrans0.7779±0.0004 0.7711±0.0004
HyFormer0.7773±0.0008 0.7694±0.0012
MixFormer0.7776±0.0008 0.7695±0.0009
RecFormer0.7819±0.0002 0.7761±0.0004
Table 2: Comparison of ranking quality and computational
cost of the main models on the industrial dataset. RecFormer*
is sized to match the 1.1B parameter budget of the baselines,
so that its gain is measured at matched capacity.
Model #Params FLOPsΔAUC
LONGER + RankMixer 1.01B 2.31G –
OneTrans 1.01B 12.17G +0.21pp
HyFormer 1.08B 7.30G +0.14pp
MixFormer 1.01B 2.34G +0.22pp
RecFormer* 1.10B 7.50G+0.51pp
RecFormer 1.23B 9.02G+0.56pp
Results on the Industrial Dataset.While the public benchmarks
confirm the generality of RecFormer on shorter sequences, in-
dustrial advertising ranking involves multi-domain histories and
billion-parameter backbones. Table 2 compares the ranking qual-
ity and computational cost of all methods, with ΔAUC measured
against LONGER + RankMixer.
On the industrial dataset, all unified backbones outperform the
modular baseline LONGER + RankMixer, confirming the value of
coupling feature interaction with sequence modeling beyond late
fusion. Comparing the unified baselines reveals that ranking gains
do not follow raw compute or parameter count alone. MixFormer
operates near the baseline cost yet achieves the strongest baseline
gain, whereas OneTrans requires over five times the FLOPs and
HyFormer uses the most parameters among the baselines while
both deliver smaller improvements. RecFormer*, with compute com-
parable to HyFormer and well below OneTrans, already achieves
+0.51pp, showing that its gain holds at matched capacity. Expand-
ing to 1.23B brings it to +0.56pp, more than doubling the gain of
every unified baseline. Its extra parameters over the baselines come
almost entirely from the per-token Query, Gate, and Output pro-
jections in HCA that preserve field heterogeneity during sequence
readout, and its added FLOPs come from per-domain encoding of
long behavior histories. These results support RecFormer’s design
of tailoring sequence modeling and feature interaction to different
behavior domains and feature types, enabling more effective use of
behavioral information within a unified backbone.
5.3 Ablation Study
Table 3 summarizes the ablation of the Tokenizer and the rotary
embedding designs, with ΔAUC given as the loss incurred whenthe listed component is removed, relative to the full design. Table 4
compares the sequence encoder designs, including DASE and TASE,
and the SeqDecoder designs, with ΔAUC given as the loss incurred
when the listed component is removed or replaced.
Table 3: Ablation on the Tokenizer and rotary embedding
designs.
Module SettingΔAUC
Non-Seq Tokenizerw/o Value-aware Group-wise Tokenizer -0.04pp
w/o Auto-Split Residual Enhancement -0.10pp
Seq Tokenizer w/o Seq LocalMix -0.04pp
Rotary Embeddingw/o RoPE -0.04pp
w/o RoTE -0.08pp
w/o RoPE + RoTE -0.13pp
Tokenizer.Table 3 shows that tokenization choices on both
sides meaningfully affect ranking quality. For non-sequential fields,
removing the value-aware grouping and falling back to a uniform
Group-wise Tokenizer costs 0.04pp, as uniform grouping restricts
capacity for key features and prevents interaction across fixed
groups; removing Auto-Split Residual Enhancement alone costs
0.10pp, pointing to learnable cross-group combinations as the pri-
mary bottleneck in building Non-Seq Tokens. On the sequence side,
removing Seq LocalMix costs 0.04pp, since encoding each behav-
ior independently misses the short-range continuity that mixing
neighboring events provides before sequence attention. Preserv-
ing field heterogeneity for non-sequential inputs and local context
for raw histories gives the unified backbone a stronger starting
representation.
Rotary Embedding.Table 3 also evaluates an ablation of the ro-
tary embedding on the 1B backbone with 12K-length sequences, rel-
ative to the full design that combines RoPE with multi-granularity
RoTE. Removing RoPE costs 0.04pp, showing that the ordinal posi-
tion of a behavior still carries information even when physical time
is available. Removing RoTE costs a larger 0.08pp, since physical
time reflects behavioral change more directly than ordinal order
alone. Removing both costs 0.13pp, larger than either individual
drop, indicating that ordinal position and physical time are comple-
mentary rather than redundant.
DASE.Sparse primary ad histories can contain relevant signals
far apart, whereas longer auxiliary histories carry more weakly
related events. Removing DASE causes the largest drop in AUC
of 0.22pp in Table 4, which shows the importance of modeling de-
pendencies among behaviors before readout. Removing DASE also
reduces per-sample FLOPs by about 57% (from 9.02G to 3.86G), but
per-request FLOPs fall by only about 1% (from 533.50G to 528.34G).
This gap shows that DASE’s candidate-independent user-side com-
putation is effectively amortized across the 150 candidates in each
request. Using full self-attention across all domains raises user-side
computation yet yields 0.04pp lower AUC than DASE, while us-
ing sparse attention throughout lowers computation at a 0.05pp
loss. Broader attention coverage alone does not guaranty better
sequence utilization, supporting domain-aware sequence modeling
when combining heterogeneous behavior histories for ranking.
10

Table 4: Ablation of the sequence encoder and SeqDecoder
readout designs. U and I denote the FLOPs of the user-side
and candidate-side computation, respectively. Per-sample
FLOPs (U + I) is the cost of scoring a single candidate, and Per-
request FLOPs (U + 150I) is the cost of scoring all candidates of
a request, where U is shared across candidates, 150 candidates
per request.
Module SettingΔAUC U IPer-
samplePer-
request
RecFormer (full) – 5.50G 3.52G 9.02G 533.50G
SeqEncoderw/o DASE -0.22pp 0.34G 3.52G 3.86G 528.34G
DASE→Full SA -0.04pp 6.24G 3.52G 9.76G 534.24G
DASE→Sparse SA -0.05pp 3.14G 3.52G 6.66G 531.14G
w/o TASE -0.07pp 5.50G 2.47G 7.97G 376.00G
TASE→Target-Aware -0.02pp 0 8.98G 8.98G 1347.00G
SeqDecoderHCA→Token-as-Head -0.05pp 5.50G 3.06G 8.56G 464.50G
HCA→Shared Cross-Attn -0.05pp 5.50G 3.52G 9.02G 533.50G
TokenMixing→Full SA -0.11pp 5.50G 4.00G 9.50G 605.50G
TASE.Table 4 further compares the designs from the perspective
of target awareness. Injecting the candidate directly into the raw-
sequence self-attention (TASE→Target-Aware) also loses 0.02pp,
and makes the sequence states candidate-dependent so that they
can no longer be shared, raising the request FLOPs from 533.50G
to 1347.00G. Perceiving the candidate through the Seq Memory
Tokens therefore attains the highest quality of the three at about
40% of the request cost of the target-aware alternative. We attribute
this advantage to memory compression, which allows interaction
across sequences through the Seq Memory Tokens while avoiding
the excessive noise of direct cross sequence interaction among the
raw sequences.
SeqDecoder.As shown in Table 4, sharing the projections across
Non-Seq Tokens loses 0.05pp at the same FLOPs, and the token-as-
head readout loses the same 0.05pp while lowering the candidate-
side FLOPs by about 13%. HCA therefore improves quality over
the shared baseline without additional cost. Unlike the token-as-
head readout, it preserves field heterogeneity while keeping the
multi-head readout, so that each token gathers sequence evidence
from several subspaces instead of a single one. In the feature-
interaction step, replacing the parameter-free TokenMixing with
full self-attention among the Non-Seq Tokens loses 0.11pp and
raises the candidate-side FLOPs from 3.52G to 4.00G (about 14%).
Parameter-free token mixing is therefore better suited than self-
attention to modeling heterogeneous tokens.
5.4 Scaling Behavior
Dense Scaling.We scale RecFormer from 0.1B to 11.5B dense
parameters under aligned data and training settings by expand-
ing hidden width, block depth, and expert capacity. In Figure 5a,
single-epoch AUC climbs steadily along a log-linear trend across
the full parameter range, showing that scaling within the compact
space of Non-Seq and Seq Memory Tokens consistently translates
into stronger feature interaction. A single pass over the data still
leaves the largest backbones under-converged. Extending training
to multiple epochs widens the advantage of the 11.5B model over
the 1.2B model in Figure 5a, confirming that larger dense capacitycontinues to absorb additional training signal and provides real
headroom for offline teacher scaling.
Sequence Scaling.Holding dense capacity fixed, we extend
four-domain behavior histories up to 12,000 events and compare
RecFormer with MixFormer in Figure 5b. Both models benefit from
longer histories, yet their trajectories diverge as sequence length
grows. MixFormer begins to flatten at longer horizons, whereas
RecFormer keeps climbing and steadily widens its lead. The candi-
date reads the raw histories directly, and sequences from different
domains meet only through this candidate-side readout, so as histo-
ries lengthen the additional events have a limited path to combine
across domains. RecFormer instead encodes each domain according
to its noise structure in DASE and condenses it into Seq Memory
Tokens, which exchange information across domains before the
SeqDecoder reads them, allowing additional historical events to
remain informative at ultra-long lengths.
Table 5: Teacher distillation. Gains are relative to the produc-
tion baseline.
SettingΔAUC
Student(Production baseline) –
Teacher +0.29pp
Student + Logit distillation +0.14pp
Student + Multi-channel distillation +0.31pp
5.5 Knowledge Distillation
Table 5 compares the teacher and the distilled students against the
production baseline. Since this experiment is designed to ablate
the gains of different distillation methods, the production baseline
and all distillation variants are built on the same 1B student model
trained for 2 epochs, all sharing a teacher trained for 4 epochs.
With this shared teacher, logit distillation alone improves student
AUC by +0.14pp, whereas multi-channel distillation improves it by
+0.31pp, surpassing even the teacher itself, which gains +0.29pp
over the same baseline. Details on the teacher training are provided
in Appendix C.
Multi-channel distillation outperforms logit distillation because
the two channels carry complementary information. Logit distilla-
tion only aligns the student’s predictions with the teacher’s final
decisions; the hidden-state channel additionally transfers the in-
termediate knowledge, namely the cross interactions between the
user and the behavior sequence, which underlies these predictions
but is invisible in the soft labels.
The distilled student even slightly surpasses its teacher, echoing
born-again networks [ 11], where students trained on soft targets
can exceed their teachers. We attribute this gain to two sources.
First, training the logit and hidden-state channels jointly with the
hard-label objective widens the information channel: the hard labels
supervise only the final decision, the soft labels align the student’s
predictions with the teacher’s, and the hidden states additionally
convey the teacher’s intermediate knowledge. Second, the soft
labels reduce the variance of the training signal. A hard label is 0
or 1 and comes from a single observation, so two nearly identical
samples can receive opposite labels. The soft labels replace it with
11

0.1 1.2 2.3 3.3 5.2 8.0 11.500.10.20.30.40.5
+0.10+0.15+0.18+0.21+0.23+0.25
+0.06+0.09+0.11 +0.12+0.25+0.46
Dense parameters (B)ΔAUC (pp)MixFormer (One-Epoch)
RecFormer (One-Epoch)
RecFormer (Multi-Epoch)
(a) Dense Scaling01k 2k 4k 6k 8k 12k00.10.20.30.40.5
+0.17+0.25+0.32+0.39+0.44+0.49
+0.14+0.20+0.24+0.27+0.29+0.31
Behavior sequence lengthΔAUC (pp)MixFormer
RecFormer
(b) Sequence Scaling
Figure 5: Scaling behavior of RecFormer. (a) Dense Scaling: AUC gain versus the Dense parameter count (0.1B to 11.5B), with
the behavior sequence length fixed at 12K. (b) Sequence Scaling: AUC gain versus behavior sequence length for RecFormer and
MixFormer, both with 1.1B Dense parameters.
Table 6: Online A/B test results on Weixin Video Accounts Ads pCVR. Dense denotes the Dense parameter scale, and Sequence
denotes the behavior sequence length. GFLOPs/sample reports the inference cost of scoring one candidate for both the offline
teacher and the online student, while GFLOPs/request reports the online student’s cost of scoring all candidates in one request.
Each student is compared with the student in the row above: ΔAUC and ΔGMV report its gains over the previously deployed
model, and QPS and p99 latency are measured on the same serving hardware (higher QPS and lower latency are better). MFU is
the model FLOPs utilization of the serving GPU under the indicated inference precision.
ModelOffline Teacher Distillation
StrategyOnline Student
Dense SequenceGFLOPs/
sample Dense SequenceGFLOPs/
sampleGFLOPs/
requestΔAUCΔGMV QPS MFULatency
(p99, ms)
MixFormer – – – – 1.1B 12K 2.34 300.34 – – 323 42% 63
RecFormer 11.5B 12K 28.91 Logit 1.1B 12K 7.50 305.50 +0.37pp +2.16% 324 35% 56
RecFormer 11.5B 12K 28.91 Multi-channel 3.5B 12K 10.89 420.64 +0.38pp +3.12% 370 34% 66
the teacher’s probability, such as 0.7 instead of 1, so that similar
samples receive similar targets. Menon et al. [ 27] show that training
on such smoothed targets reduces the variance of the empirical risk
estimate and Zhou et al. [ 52] further show that soft labels act as a
regularizer on the student.
5.6 Online A/B Test
We deploy RecFormer in the production Weixin Video Accounts
Ads pCVR ranking service and evaluate it through user-level ran-
domized A/B tests under identical retrieval, candidate sets, and
serving policies, as summarized in Table 6. The first upgrade re-
places MixFormer-1.1B with RecFormer-1.1B while holding the
student at 1.1B Dense parameters and the behavior sequence length
at 12K. The backbone upgrade and logit distillation from an 11.5B
teacher jointly improve AUC by +0.37pp and GMV by +2.16% under
the same serving budget. Despite using 3.2 ×as many FLOPs per
sample, RecFormer-1.1B maintains comparable throughput (324 vs.
323 QPS) with the serving optimizations in Section 4.2, while p99
latency drops from 63 ms to 56 ms. This configuration was rolled
out to all traffic in September 2026.
The second upgrade scales the student from 1.1B to 3.5BA1.9B
and switches from logit to multi-channel distillation, keeping
the 11.5B teacher and the 12K sequence length fixed. Relative to
RecFormer-1.1B, this configuration improves AUC by +0.38pp and
GMV by +3.12% in a 20% online A/B test. The online test measuresthe joint benefit of the larger student and multi-channel distillation
but does not isolate their individual contributions. Scaling the
student also changes the throughput–latency trade-off. Per-sample
compute rises from 7.50 to 10.89 GFLOPs, but the 3.5BA1.9B
configuration with layer-aware FP8 inference increases throughput
from 324 to 370 QPS. At the same time, p99 latency rises from
56 ms to 66 ms but remains within the production budget. This
trade-off enabled full-traffic rollout in November 2026. The lower
MFU of the 3.5BA1.9B model is due to the higher peak throughput
of its deployment platform. Because RecFormer-3.5BA1.9B was
evaluated on a different inference GPU from MixFormer-1.1B and
RecFormer-1.1B, its MFU is not directly comparable with theirs.
Taken together, the two online experiments show that Rec-
Former’s ranking improvements translate into GMV gains in pro-
duction. The first upgrade delivers gains without increasing the
dense parameter count or sequence length, while the second shows
that a larger student combined with multi-channel distillation can
deliver further gains. The larger model also achieves higher serving
throughput with layer-aware FP8 inference, although its p99 la-
tency increases. That latency remains within the production budget,
showing that model scaling can deliver additional business value
when paired with a serving configuration that meets operational
constraints.
12

6 Conclusion
RecFormer brings sequence modeling, feature interaction, and train-
ing and serving execution into a single co-designed architecture for
industrial advertising ranking. It matches each computation to in-
put structure, avoiding both uniform operators over heterogeneous
inputs and bidirectional interaction over full raw sequences. After
condensing long histories into a Personalized Memory Summary
Sequence, each block uses DASE for candidate-independent raw
sequence encoding, TASE to update the compact memory sum-
maries with Non-Seq Tokens, and the SeqDecoder to read both
raw sequences and memory summaries for heterogeneous feature
interaction. Aligning this model structure with the execution graph
and transferring teacher scaling gains through distillation avoids
major training bottlenecks while allowing candidate-independent
sequence states to be reused across hundreds of candidates online.
Across public benchmarks and a large-scale industrial dataset,
RecFormer outperforms both modular and unified baselines and
maintains steady, unsaturated gains under Dense, Sequence, and
Compute Scaling. Live A/B tests on a production advertising ser-
vice further confirm consistent GMV gains across successive model
upgrades. Compressing long behavior histories into compact mem-
ory before cross-token interaction, paired with execution-level
co-design, makes large-scale Joint Scaling practical in real-world
ranking systems.
References
[1] Alibaba Tianchi. 2018. Ad Display/Click Data on Taobao.com. Tianchi dataset.
https://tianchi.aliyun.com/dataset/56
[2]Anonymous. 2026. SparseLift: A Sparse Compiler for Recommendation
Model Training. Anonymous repository. https://anonymous.4open.science/r/
SparseLift/README.md
[3] Renqin Cai, Dawei Sun, Yuanjun Yao, Zhiyong Wang, Velvin Fu, Maggie Zhuang,
Yu Shi, Zhongnan Fang, Xuan Cao, Jing Qian, and Rui Li. 2026. WHALE: A
Scalable Unified Model for Recommendation with Wukong-HSTU Architecture.
arXiv:2607.17017 [cs.IR] https://arxiv.org/abs/2607.17017
[4] Zheng Chai, Qin Ren, Xijun Xiao, Huizhi Yang, Bo Han, Sijun Zhang, Di Chen,
Hui Lu, Wenlin Zhao, Lele Yu, Xionghang Xie, Shiru Ren, Xiang Sun, Yaocheng
Tan, Peng Xu, Yuchao Zheng, and Di Wu. 2025. LONGER: Scaling Up Long
Sequence Modeling in Industrial Recommenders. arXiv:2505.04421 [cs.IR] https:
//arxiv.org/abs/2505.04421
[5]Bo Chen, Jinlong Jiao, Tijian Hu, Ruihao Zhang, Yanzhi Liu, Chenghou Jin,
Qinglin Jia, Baixuan He, Hechang Pan, Yiwu Liu, Jian Liang, Chaoyi Ma, Ruiming
Tang, Han Li, and Kun Gai. 2026. UniFormer: Efficient and Unified Model-
Centric Scaling for Industrial Recommendation. arXiv:2606.27058 [cs.IR] https:
//arxiv.org/abs/2606.27058
[6]Jie Chen, Xiangqian Yu, Yanchao Lian, Tan Lu, Run Yang, Zhengchun Shang,
Xing Wang, Cheng Chen, Ke Hu, Qiang Li, Tianjiu Yin, and Xiaobing Liu.
2026. From Language to Behavior: Scaling Sequence Transformers for Industrial
Recommendation Ranking with Rec-Native Designs. arXiv:2609.01240 [cs.IR]
https://arxiv.org/abs/2609.01240
[7]Jin Chen, Shangyu Zhang, Bin Hu, Chao Zhou, Junwei Pan, Gengsheng Xue,
Wentao Ning, Gengyu Weng, Wang Zheng, Shaohua Liu, Zeen Xu, Chengyuan
Mai, Shijie Quan, Tingyu Jiang, Lifeng Wang, Shudong Huang, Chengguo Yin,
Haijie Gu, and Jie Jiang. 2026. RankUp: Towards High-rank Representations
for Large Scale Advertising Recommender Systems. arXiv:2604.17878 [cs.IR]
https://arxiv.org/abs/2604.17878
[8] Zhimin Chen, Chenyu Zhao, Ka Chun Mo, Yunjiang Jiang, Jane H. Lee, Shouwei
Chen, Khushhall Chandra Mahajan, Ning Jiang, Kai Ren, Jinhui Li, and Wen-Yun
Yang. 2026. Massive Memorization with Hundreds of Trillions of Parameters
for Sequential Transducer Generative Recommenders. arXiv:2510.22049 [cs.IR]
https://arxiv.org/abs/2510.22049
[9] Haoran Ding, Wenlin Zhao, Yuchen Jiang, Juren Li, Jie Zhu, Xinchun Li, Yishujie
Zhao, Yi Zhang, Ao Qiao, Jianhui Dong, Cheng Chen, Ziyan Gong, Deping
Xie, Peng Xu, Zikai Wang, Yuwei Wang, Huizhi Yang, Zhe Chen, and Yuchao
Zheng. 2026. Rec-Distill: An Industrial Distillation Pipeline for Large-Scale
Recommendation Models. arXiv:2605.29755 [cs.IR] https://arxiv.org/abs/2605.
29755[10] Qin Ding, Kevin Course, Linjian Ma, Jianhui Sun, Ruochen Liu, Zhao Zhu, Chunx-
ing Yin, Wei Li, Dai Li, Yu Shi, Xuan Cao, Ze Yang, Han Li, Xing Liu, Bi Xue,
Hongwei Li, Rui Jian, Daisy Shi He, Jing Qian, Matt Ma, Qunshu Zhang, and
Rui Li. 2026. Bending the Scaling Law Curve in Large-Scale Recommendation
Systems. arXiv:2602.16986 [cs.IR] https://arxiv.org/abs/2602.16986
[11] Tommaso Furlanello, Zachary C. Lipton, Michael Tschannen, Laurent Itti, and An-
ima Anandkumar. 2018. Born Again Neural Networks. arXiv:1805.04770 [stat.ML]
https://arxiv.org/abs/1805.04770
[12] Lin Guan, Jia-Qi Yang, Zhishan Zhao, Jiaqi Huang, Hangyu Wang, Longbin
Li, Beichuan Zhang, Haonan Jiang, Jinan Ni, Xiangyu Fan, Xiaowen Li, Ziyao
Ren, Yuhang Qi, Xiaolong Zhu, Xuanyuan Luo, Qiwei Chen, Yi Cheng, and
Lele Yu. 2026. SequenceO1: End-to-End Ultra-Long (100K) Sequence Modeling
in Recommendation with Low-Rank Caching. arXiv:2609.08443 [cs.IR] https:
//arxiv.org/abs/2609.08443
[13] Lin Guan, Jia-Qi Yang, Zhishan Zhao, Beichuan Zhang, Bo Sun, Xuanyuan Luo,
Jinan Ni, Xiaowen Li, Yuhang Qi, Zhifang Fan, Hangyu Wang, Qiwei Chen, Yi
Cheng, Feng Zhang, and Xiao Yang. 2025. Make It Long, Keep It Fast: End-
to-End 10K Long User Behavior Sequence Modeling for Billion-Scale Douyin
Recommendation. arXiv:2511.06077 [cs.LG] https://arxiv.org/abs/2511.06077
[14] Huifeng Guo, Ruiming Tang, Yunming Ye, Zhenguo Li, and Xiuqiang He. 2017.
DeepFM: A Factorization-Machine based Neural Network for CTR Prediction.
InProceedings of the 26th International Joint Conference on Artificial Intelligence
(IJCAI). ijcai.org, Melbourne, Australia, 1725–1731.
[15] Mingming Ha, Guanchen Wang, Linxun Chen, Xuan Rao, Yuexin Shi, Tianbao
Ma, Zhaojie Liu, Yunqian Fan, Zilong Lu, Yanan Niu, Han Li, and Kun Gai. 2026.
UniMixer: A Unified Architecture for Scaling Laws in Recommendation Systems.
arXiv:2604.00590 [cs.IR] https://arxiv.org/abs/2604.00590
[16] Ruidong Han, Bin Yin, Shangyu Chen, He Jiang, Fei Jiang, Xiang Li, Chi
Ma, Mincong Huang, Xiaoguang Li, Chunzhen Jing, Yueming Han, Menglei
Zhou, Lei Yu, Chuan Liu, and Wei Lin. 2025. MTGR: Industrial-Scale Gen-
erative Recommendation Framework in Meituan. arXiv:2505.18654 [cs.IR]
https://arxiv.org/abs/2505.18654
[17] Balázs Hidasi, Alexandros Karatzoglou, Linas Baltrunas, and Domonkos Tikk.
2015. Session-based Recommendations with Recurrent Neural Networks.
arXiv:1511.06939.
[18] Bojian Hou, Xiaolong Liu, Xiaoyi Liu, Jiaqi Xu, Yasmine Badr, Mengyue Hang,
Sudhanshu Chanpuriya, Junqing Zhou, Yuhang Yang, Han Xu, Qiuling Suo,
Laming Chen, Yuxi Hu, Jiasheng Zhang, Huaqing Xiong, Yuzhen Huang, Chao
Chen, Yue Dong, Yi Yang, Shuo Chang, Xiaorui Gan, Wenlin Chen, Santanu
Kolay, Darren Liu, Jade Nie, Chunzhi Yang, Ellie Wen, Jiyan Yang, and Huayu Li.
2026. Kunlun: Establishing Scaling Laws for Massive-Scale Recommendation
Systems through Unified Architecture Design. arXiv:2602.10016 [cs.IR] https:
//arxiv.org/abs/2602.10016
[19] Xuanteng Huang, Fan Li, Riyang Hu, Jianchang Zhang, Yuan Peng, Yang Zhou,
Fangying Chen, and Xianwei Zhang. 2026. FusedRec: Fused Embedding Com-
munication for Distributed Recommendation Training on GPUs. InProceedings
of the AAAI Conference on Artificial Intelligence.
[20] Xu Huang, Hao Zhang, Zhifang Fan, Yunwen Huang, Zhuoxing Wei, Zheng
Chai, Jinan Ni, Yuchao Zheng, and Qiwei Chen. 2026. MixFormer: Co-Scaling
Up Dense and Sequence in Industrial Recommenders. arXiv:2602.14110 [cs.IR]
https://arxiv.org/abs/2602.14110
[21] Yunwen Huang, Shiyong Hong, Xijun Xiao, Jinqiu Jin, Xuanyuan Luo, Zhe Wang,
Zheng Chai, Shikang Wu, Yuchao Zheng, and Jingjian Lin. 2026. HyFormer:
Revisiting the Roles of Sequence Modeling and Feature Interaction in CTR
Prediction. arXiv:2601.12681 [cs.IR] https://arxiv.org/abs/2601.12681
[22] Dmytro Ivchenko, Dennis Van Der Staay, Colin Taylor, Xing Liu, Will Feng,
et al.2022. TorchRec: a PyTorch domain library for recommendation systems.
arXiv:2206.03186 [cs.IR] https://arxiv.org/abs/2206.03186
[23] Yuchen Jiang, Jie Zhu, Xintian Han, Hui Lu, Kunmin Bai, Mingyu Yang, Shikang
Wu, Ruihao Zhang, Wenlin Zhao, Shipeng Bai, Sijin Zhou, Huizhi Yang, Tianyi
Liu, Wenda Liu, Ziyan Gong, Haoran Ding, Zheng Chai, Deping Xie, Zhe Chen,
Yuchao Zheng, and Peng Xu. 2026. TokenMixer-Large: Scaling Up Large Ranking
Models in Industrial Recommenders. arXiv:2602.06563 [cs.IR] https://arxiv.org/
abs/2602.06563
[24] Wang-Cheng Kang and Julian McAuley. 2018. Self-Attentive Sequential Rec-
ommendation. InProceedings of the 2018 IEEE International Conference on Data
Mining (ICDM). IEEE Computer Society, Los Alamitos, CA, USA, 197–206.
[25] Jianxun Lian, Xiaohuan Zhou, Fuzheng Zhang, Zhongxia Chen, Xing Xie, and
Guangzhong Sun. 2018. xDeepFM: Combining Explicit and Implicit Feature
Interactions for Recommender Systems. InProceedings of the 24th ACM SIGKDD
International Conference on Knowledge Discovery & Data Mining (KDD). ACM,
New York, NY, USA, 1754–1763. doi:10.1145/3219819.3220023
[26] Hui Lu, Zheng Chai, Shipeng Bai, Hao Zhang, Zhifang Fan, Kunmin Bai, Ke Sun,
Yingwen Wu, Bingzheng Wei, Xiang Sun, Ziyan Gong, Tianyi Liu, Hua Chen,
Deping Xie, Zhongkai Chen, Zhiliang Guo, Qiwei Chen, and Yuchao Zheng.
2026. Compute Only Once: UG-Separation for Efficient Large Recommendation
Models. arXiv:2602.10455 [cs.IR] https://arxiv.org/abs/2602.10455
13

[27] Aditya K Menon, Ankit Singh Rawat, Sashank Reddi, Seungyeon Kim, and Sanjiv
Kumar. 2021. A statistical perspective on distillation. InProceedings of the 38th
International Conference on Machine Learning (Proceedings of Machine Learning
Research, Vol. 139), Marina Meila and Tong Zhang (Eds.). PMLR, 7632–7642.
https://proceedings.mlr.press/v139/menon21a.html
[28] Junwei Pan, Wei Xue, Chao Zhou, Xing Zhou, Lunan Fan, Yanbo Wang, Haoran
Xin, Zhiyu Hu, Yaozheng Wang, Fengye Xu, Yurong Yang, Xiaotian Li, Junbang
Huo, Wentao Ning, Yuliang Sun, Chengguo Yin, Jun Zhang, Shudong Huang,
Lei Xiao, Huan Yu, Irwin King, Haijie Gu, and Jie Jiang. 2026. Tencent Adver-
tising Algorithm Challenge 2025: All-Modality Generative Recommendation.
arXiv:2604.04976 [cs.IR] https://arxiv.org/abs/2604.04976
[29] Zaifeng Pan, Zhen Zheng, Feng Zhang, Bing Xie, Ruofan Wu, Shaden Smith,
Chuanjie Liu, Olatunji Ruwase, Xiaoyong Du, and Yufei Ding. 2024. RecFlex:
Enabling Feature Heterogeneity-Aware Optimization for Deep Recommendation
Models with Flexible Schedules. InProceedings of the International Conference
for High Performance Computing, Networking, Storage and Analysis (SC ’24).
[30] Zaifeng Pan, Zhen Zheng, Feng Zhang, Bing Xie, Ruofan Wu, Shaden Smith,
Chuanjie Liu, Olatunji Ruwase, Xiaoyong Du, and Yufei Ding. 2024. RECom:
A Compiler Approach to Accelerating Recommendation Model Inference with
Massive Embedding Columns. InProceedings of the 29th ACM International
Conference on Architectural Support for Programming Languages and Operating
Systems (ASPLOS ’24). 268–286. doi:10.1145/3623278.3624761
[31] Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed
Maleki, and Ricardo Bianchini. 2024. Splitwise: Efficient Generative LLM Infer-
ence Using Phase Splitting. In2024 ACM/IEEE 51st Annual International Sym-
posium on Computer Architecture (ISCA). 118–132. doi:10.1109/ISCA59077.2024.
00019
[32] Zihan Qiu, Zekun Wang, Bo Zheng, Zeyu Huang, Kaiyue Wen, Songlin Yang,
Rui Men, Le Yu, Fei Huang, Suozhi Huang, Dayiheng Liu, Jingren Zhou, and
Junyang Lin. 2025. Gated Attention for Large Language Models: Non-linearity,
Sparsity, and Attention-Sink-Free. arXiv:2505.06708 [cs.CL] https://arxiv.org/
abs/2505.06708
[33] Mike Ranzinger, Greg Heinrich, Jan Kautz, and Pavlo Molchanov. 2024. AM-
RADIO: Agglomerative Vision Foundation Model – Reduce All Domains Into
One. InProceedings of the IEEE/CVF Conference on Computer Vision and Pattern
Recognition (CVPR). 12490–12500.
[34] Steffen Rendle. 2010. Factorization Machines. InProceedings of the 2010 IEEE
International Conference on Data Mining (ICDM). IEEE Computer Society, Los
Alamitos, CA, USA, 995–1000. doi:10.1109/ICDM.2010.127
[35] Geet Sethi, Bilge Acun, Niket Agarwal, Christos Kozyrakis, Caroline Trippel, and
Carole-Jean Wu. 2022. RecShard: Statistical Feature-Based Memory Optimization
for Industry-Scale Neural Recommendation. arXiv:2201.10095 [cs.LG] https:
//arxiv.org/abs/2201.10095
[36] Jinghuan Shang, Karl Schmeckpeper, Brandon B. May, Maria Vittoria Minniti,
Tarik Kelestemur, David Watkins, and Laura Herlant. 2024. Theia: Distilling
Diverse Vision Foundation Models for Robot Learning. InConference on Robot
Learning (CoRL).
[37] Jianlin Su, Murtadha Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, and Yunfeng
Liu. 2024. RoFormer: Enhanced Transformer with Rotary Position Embedding.
Neurocomputing568 (2024), 127063. doi:10.1016/j.neucom.2023.127063
[38] Fei Sun, Jun Liu, Jian Wu, Changhua Pei, Xiao Lin, Wenwu Ou, and Peng Jiang.
2019. BERT4Rec: Sequential Recommendation with Bidirectional Encoder Rep-
resentations from Transformer. InProceedings of the 28th ACM International
Conference on Information and Knowledge Management (CIKM). ACM, New York,
NY, USA, 1441–1450. doi:10.1145/3357384.3357895
[39] Lean Wang, Huazuo Gao, Chenggang Zhao, Xu Sun, and Damai Dai.
2024. Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts.
arXiv:2408.15664 [cs.LG] https://arxiv.org/abs/2408.15664
[40] Ruoxi Wang, Bin Fu, Gang Fu, and Mingliang Wang. 2017. Deep & Cross Network
for Ad Click Predictions. InProceedings of the 2017 ADKDD Workshop (ADKDD’17)
at KDD. ACM, New York, NY, USA, 12:1–12:7.
[41] Lee Xiong, Zhirong Chen, Rahul Mayuranath, Shangran Qiu, Arda Ozdemir, Lu
Li, Yang Hu, Dave Li, Jingtao Ren, Howard Cheng, Fabian Souto Herrera, Ahmed
Agiza, Baruch Epshtein, Anuj Aggarwal, Julia Ulziisaikhan, Chao Wang, Dinesh
Ramasamy, Parshva Doshi, Sri Reddy, and Arnold Overwijk. 2026. LLaTTE:
Scaling Laws for Multi-Stage Sequence Modeling in Large-Scale Ads Recommen-
dation. arXiv:2601.20083 [cs.IR] https://arxiv.org/abs/2601.20083
[42] Ted Zadouri, Markus Hoehnerbach, Jay Shah, Timmy Liu, Vijay Thakkar, and
Tri Dao. 2026. FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for
Asymmetric Hardware Scaling. arXiv:2603.05451 [cs.LG] https://arxiv.org/abs/
2603.05451
[43] Zhichen Zeng, Xiaolong Liu, Mengyue Hang, Xiaoyi Liu, Qinghai Zhou, Chaofei
Yang, Yiqun Liu, Yichen Ruan, Laming Chen, Yuxin Chen, Yujia Hao, Jiaqi Xu,
Jade Nie, Xi Liu, Buyun Zhang, Wei Wen, Siyang Yuan, Hang Yin, Xin Zhang, Kai
Wang, Wen-Yen Chen, Yiping Han, Huayu Li, Chunzhi Yang, Bo Long, Philip S.
Yu, Hanghang Tong, and Jiyan Yang. 2024. InterFormer: Effective Heterogeneous
Interaction Learning for Click-Through Rate Prediction. arXiv:2411.09852 [cs.IR]https://arxiv.org/abs/2411.09852
[44] Daochen Zha, Louis Feng, Bhargav Bhushanam, Dhruv Choudhary, Jade Nie,
Yuandong Tian, Jay Chae, Yinbin Ma, Arun Kejariwal, and Xia Hu. 2022. Au-
toShard: Automated Embedding Table Sharding for Recommender Systems.
arXiv:2208.06399 [cs.IR] https://arxiv.org/abs/2208.06399
[45] Buyun Zhang, Liang Luo, Yuxin Chen, Jade Nie, Xi Liu, Daifeng Guo, Yanli Zhao,
Shen Li, Yuchen Hao, Yantao Yao, Guna Lakshminarayanan, Ellie Dingqiao Wen,
Jongsoo Park, Maxim Naumov, and Wenlin Chen. 2024. Wukong: Towards a
Scaling Law for Large-Scale Recommendation. arXiv:2403.02545 [cs.LG] https:
//arxiv.org/abs/2403.02545
[46] Zhaoqi Zhang, Haolei Pei, Jun Guo, Tianyu Wang, Yufei Feng, Hui Sun,
Shaowei Liu, and Aixin Sun. 2025. OneTrans: Unified Feature Interaction
and Sequence Modeling with One Transformer in Industrial Recommender.
arXiv:2510.26104 [cs.IR] https://arxiv.org/abs/2510.26104
[47] Hua Zheng, Shali Jiang, Boyang Liu, Laming Chen, Kenny Lov, Chuanqi Xu,
Lisang Ding, Qinghai Zhou, Can Cui, Xiaolong Liu, Xiaoyi Liu, Yasmine Badr,
Xin Xu, Mingfu Liang, Jiyan Yang, Ellie Dingqiao Wen, Gerard Jonathan Mugisha
Akkerhuis, Jason Rudy, Xi Liu, Chenxiao Guan, Rong Jin, Ruichao Qiu, Xian
Chen, Zhehui Zhou, Ping Chen, Rui Yang, Haicheng Chen, Meet Raval, Song
Zhou, Dharak Kharod, Shuyu Xu, Xingyuan Wang, Liang Tao, Qiang Jin, Qiao
Yang, Wankun Zhu, Qin Huang, Yuzhen Huang, Darren Liu, Parish Aggarwal,
Hui Zhou, Erzhuo Wang, Shuo Chang, Xiaorui Gan, Wenlin Chen, Santanu
Kolay, and Huayu Li. 2026. LoopFM: Learning frOm HistOrical RePresentations
of Foundation Model for Recommendation. arXiv:2605.29280 [cs.LG] https:
//arxiv.org/abs/2605.29280
[48] Yuntao Zheng, Miao Zhang, Yadong Ding, Yanchuan Tang, Lixiyu Chen, Hao
Wang, Quan Li, Shiying Cai, Yue Lin, Jiayu Li, Yu Feng, Wentao Yang, Rongkun
Xing, Jiekai Wang, Mingge Zhang, Feiling Gong, Xiang Gao, Jinyu Dong, Yajing
Zhang, Pengfei Ren, and Yinzhou Wang. 2026. HELIX: Purified and Unified –
Rethinking Feature Interaction and Sequence Modeling for Large-Scale Recom-
mendation. arXiv:2609.37183 [cs.IR] https://arxiv.org/abs/2609.37183
[49] Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu,
Xin Jin, and Hao Zhang. 2024. DistServe: Disaggregating Prefill and Decoding
for Goodput-optimized Large Language Model Serving. In18th USENIX Sym-
posium on Operating Systems Design and Implementation (OSDI ’24). USENIX
Association, Santa Clara, CA, 193–210. https://www.usenix.org/conference/
osdi24/presentation/zhong-yinmin
[50] Guorui Zhou, Na Mou, Ying Fan, Qi Pi, Weijie Bian, Chang Zhou, Xiaoqiang Zhu,
and Kun Gai. 2019. Deep Interest Evolution Network for Click-Through Rate
Prediction. InProceedings of the 33rd AAAI Conference on Artificial Intelligence
(AAAI). AAAI Press, Honolulu, Hawaii, USA, 5941–5948.
[51] Guorui Zhou, Xiaoqiang Zhu, Chenru Song, Ying Fan, Han Zhu, Xiao Ma, Yanghui
Yan, Junqi Jin, Han Li, and Kun Gai. 2018. Deep Interest Network for Click-
Through Rate Prediction. InProceedings of the 24th ACM SIGKDD International
Conference on Knowledge Discovery & Data Mining (KDD). ACM, New York, NY,
USA, 1059–1068.
[52] Helong Zhou, Liangchen Song, Jiajie Chen, Ye Zhou, Guoli Wang, Junsong
Yuan, and Qian Zhang. 2021. Rethinking Soft Labels for Knowledge Distillation:
A Bias-Variance Tradeoff Perspective. InInternational Conference on Learning
Representations (ICLR).
[53] Yifeng Zhou, Yuehong Hu, Zhixiang Feng, Junwei Pan, Kaihui Wu, Hanyong Li,
Shangyu Zhang, Shudong Huang, Zhangbin Zhu, Chengguo Yin, Haijie Gu, and
Jie Jiang. 2026. TokenFormer: Unify the Multi-Field and Sequential Recommen-
dation Worlds. arXiv:2604.13737 [cs.IR].
[54] Jie Zhu, Zhifang Fan, Xiaoxie Zhu, Yuchen Jiang, Hangyu Wang, Xintian Han,
Haoran Ding, Xinmin Wang, Wenlin Zhao, Zhen Gong, Huizhi Yang, Zheng
Chai, Zhe Chen, Yuchao Zheng, Qiwei Chen, Feng Zhang, Xun Zhou, Peng Xu,
Xiao Yang, Di Wu, and Zuotao Liu. 2025. RankMixer: Scaling Up Ranking Models
in Industrial Recommenders. arXiv:2507.15551 [cs.IR] https://arxiv.org/abs/2507.
15551
14

A Multi-channel Distillation Details
The training procedure is illustrated in Figure 3 of Section 3.4. The
teacher is run once over the training data to produce its logits
and mean-pooled hidden state, which are written to a cache. The
student then reads these cached targets and jointly optimizes the
three channels of Eq. (15), namely the main-task, logit, and hidden-
state channels, on top of a shared backbone.
The logit channel supervises the student’s prediction with the
teacher’s soft labels,
LKD=𝐵∑︁
𝑏=1𝐾∑︁
𝑘=1𝑚𝑏,𝑘[︄
𝑝𝑇
𝑏,𝑘log˜𝑝𝑇
𝑏,𝑘
˜𝑝𝑆
𝑏,𝑘+(︂
1−𝑝𝑇
𝑏,𝑘)︂
log1−˜𝑝𝑇
𝑏,𝑘
1−˜𝑝𝑆
𝑏,𝑘]︄
,(16)
where𝑏indexes the samples in a batch, 𝑘indexes the tasks, 𝑚𝑏,𝑘is
a mask that marks valid tasks, 𝑝𝑇
𝑏,𝑘is the teacher soft label, and 𝑝𝑆
𝑏,𝑘
is the student prediction. ˜𝑝𝑇
𝑏,𝑘and ˜𝑝𝑆
𝑏,𝑘are the clipped probabilities
clip(𝑝)=min(max(𝑝,𝜀),1−𝜀)with𝜀=10−7, which keeps both
logarithms finite.
The hidden-state channel aligns the student’s hidden states with
the cached teacher hidden state 𝑡∈R𝑑𝑇. The teacher hidden state
is the mean pooling of its tokens, which serves two purposes: it
keeps the cache small, since only one vector per sample is stored,
and it provides a summary of all teacher tokens.
Let𝑋denote all student tokens and 𝜇their mean-pooled vec-
tor. A learnable query 𝑞0is refined by two stacked cross-attention
decoders over 𝑋,𝑞1=𝐷 1(𝑞0,𝑋)and𝑞2=𝐷 2(𝑞1,𝑋). Each output
is added to𝜇and projected into the teacher’s hidden space by an
independent LayerNorm and linear layer,
ℎ1=𝑊 1LN1(𝑞1+𝜇), ℎ 2=𝑊 2LN2(𝑞2+𝜇).(17)
Both are aligned with the mean-pooled teacher hidden state𝑡,
Lhidden =𝛽ℓ(ℎ1,𝑡)+ℓ(ℎ2,𝑡),
ℓ(𝑠,𝑡)=SmoothL1Mean(𝑠,𝑡)+𝛼 (1−cos(𝑠,𝑡)).(18)
The SmoothL1 term matches the magnitude of the teacher hidden
state, and the cosine term matches its direction; this combination
follows the feature-distillation losses used in [ 36] and [ 33]. We set
𝛼= 0.5and𝛽=0.3, which down-weights the first-layer branch
ℎ1because the second-layer decoder output ℎ2carries higher-level
information. At serving time, the query decoders, the projection
layers, and the Distill Tower are all removed; only the backbone
and the main-task tower are kept.
B System Implementation Details
This appendix supplements the optimizations of Section 4 with
implementation details that are not covered in the main text.
B.1 Agentic Kernel Fusion
Agentic Kernel Fusion organizes operator fusion into a closed loop
of five steps (run, locate, rewrite, verify, and integrate, shown in
Figure 6) and runs it on the real training procedure, so that fu-
sion decisions follow measured cost rather than manual inspection.
Optimization proceeds through two nested loops. The outer loop
runs the complete training procedure, profiles performance, and
selects a hotspot, consulting human experts when necessary; once
a rewritten kernel passes verification, it is integrated into the work-
ing model, the run starts again, and the search continues until thetarget is reached. The inner loop implements candidate kernels
for the current hotspot: the design can follow expert advice, and
an implementation can refer to kernel references. A candidate is
verified independently for numerical correctness and end-to-end
performance, and one that fails is revised according to the results
and evaluated again.
Manual kernel fusion usually covers only a few individual op-
erators, such as RMSNorm and projection. Taking the hybrid self-
attention of DASE as an example, agentic optimization fuses the
operators before and after attention at three levels. At the data
level, the sequences of multiple behavior domains are packed into
one and keep their respective boundaries. The DASE attention pro-
logue (Producer Kernel) then fuses normalization, projection, and
the rotary embeddings, generating the packed Q/K/V consumed
by a single FlashAttention call. Finally, the DASE Epilogue fuses
attention gating, output projection, and residual addition, so that
the sequences remain independent of each other. In all cases, the
fusion acts on three aspects: lowering kernel launch and scheduling
overhead, reducing the memory traffic of intermediate results, and
improving GPU compute utilization by enlarging the parallel scale
of a single computation.
B.2 Sparse Compilation Optimization
SparseLift expands the cross-table optimization scope by recovering
sparse semantics from the model, and uses the recovered execu-
tion relations to judge the benefit of each strategy and to organize
scheduling. As shown in Figure 7, it consists of three components:
sparse semantic lifting recovers key facts about the model structure
and runtime behavior; the incremental cost model selects strategies
according to the cost change of each candidate relative to the cur-
rent plan; and the constraint-aware planner organizes the selected
strategies into four graph transformations and a schedule.
Communication aggregation flattens and packs the data of all
tables by destination rank and splits it by element counts, which
supports different dimensions while recovering the per-table layout,
and reduces the four categories of collective communication across
𝑁tables from4 𝑁operations to 4. Subgraph parallelization parti-
tions mutually independent per-table computations into groups,
executing them serially within a group and concurrently across
groups. Code generation uses table metadata and index mapping
to support per-table operations of different dimensions, fusing 𝑁
per-table computations into a single batched computation. Latency
hiding identifies legal scheduling windows from the recovered readi-
ness, parameter-version, and lifetime constraints to issue sparse
operations early and overlap them across stages and iterations. Once
compiled at initialization, the generated plan is reused throughout
steady-state training.
C Teacher Multi-epoch Training
Since the teacher is much larger than the student, it requires more
training epochs to converge. However, sparse embedding parame-
ters tend to overfit when the same data is revisited over multiple
epochs. To address this, we start each new epoch from the dense
parameters of the previous epoch and drop the sparse parameters.
This allows the dense parameters to keep improving over successive
epochs, without the teacher overfitting to the sparse parameters.
15

Integrated, optimized & fused modelDashed = fused kernel  ·  Parallelogram = data1 SA Producer kernel fusion2 SA Epilogue kernel fusionWorkload & E2E runGuide → real train / inference1Analyze hotspotsProfile GPU execution2Select hotspotPrioritize one target3Optimize hotspotImplement candidate kernel4ValidateCorrectness + E2E speed5Expert reviewConfirm target / planKernel referencesKernelWiki / KernelWikiExtIntegrate changeUpdate working modelTargetreached?Improvementaccepted?YESNOYESNext outer loop: re-run and re-profileNORevise candidate
Packedsequence SPackedsequence S′RMSNormQKVG ProjRMSNormRoPEFlashAttentionGateO ProjResidualAddFigure 6: Overview of Agentic Kernel Fusion. The outer loop runs the training procedure, profiles performance, and selects
hotspots, with human expert review when necessary, while the inner loop rewrites each hotspot into a fused kernel and
integrates it only after correctness verification and end-to-end performance evaluation.
Sparse Semantic LiftingIncremental Cost ModelsConstraint-Aware PlanningPlan ReuseSparse Runtime(Opaque to the Compiler)Model Structure + Runtime InformationT1TnDependencies · Ordering · LifetimesLifted Graph + SRSVFeasible CandidatesRelative Cost EvaluationΔTs= T(p ⊕s) − T(p)On-Demand Observation + CalibrationDecision AlgorithmsAdmission → Candidate SelectionOrganize Selected StrategiesRegion Bindings · Execution ConstraintsCommunicationaggregationSubgraphparallelismKCode generationLatency hidingExecutable Graph + ScheduleSelected PlanGraph + ScheduleExecute PlanSame plan, new inputsInitialization and PlanningSteady-state Training
Figure 7: Workflow of SparseLift. Sparse semantic lifting, the incremental cost model, and the constraint-aware planner
sequentially produce an executable graph and schedule at initialization, and the resulting plan is executed repeatedly with new
inputs during steady-state training.
Table 7: Multi-epoch training of the teacher and the student.
Each column reports the AUC gain over its own one-epoch
counterpart, so the baselines differ across columns. The dis-
tilled student is trained with multi-channel distillation ap-
plied at each epoch.
Epochs Teacher (11.5B) Student (1B) Distilled student (1B)
2 +0.11pp +0.10pp +0.03pp
3 +0.18pp +0.13pp –
4 +0.21pp +0.15pp –Table 7 reports how multi-epoch training affects the teacher
and the student; note that each column is anchored at its own
one-epoch counterpart, so the baselines differ across columns. The
11.5B teacher benefits substantially from more epochs, improv-
ing by +0.21pp after four epochs with diminishing marginal gains
(+0.11pp, +0.07pp, and +0.03pp per epoch). The 1B student without
distillation also improves with more epochs (+0.10pp at two epochs
and +0.15pp at four), but saturates at around three epochs. This
16

two-epoch student is therefore adopted as the production baseline
for all distillation variants in Table 5. With multi-channel distilla-
tion, however, additional epochs yield sharply diminishing returns
for the distilled student, with a second epoch adding only +0.03pp.
This indicates that the multi-epoch benefit has been shifted from
the student to the teacher: the teacher absorbs the extra epochs,and distillation transfers the resulting capability back to a single-
epoch student. Placing the multi-epoch cost on the teacher has two
practical benefits. First, a trained teacher can be reused by multiple
students, so its multi-epoch cost is paid once rather than for each
student. Second, each student is trained for only one epoch, so new
student variants can be trained and evaluated faster.
17