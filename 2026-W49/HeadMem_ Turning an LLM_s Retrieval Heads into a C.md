# HeadMem: Turning an LLM's Retrieval Heads into a Compact Memory for Later Question

**Authors**: Qingsen Ma, Dianyun Wang, Jiahong Liu, Yaoye Wang, Irwin King

**Published**: 2026-11-30 15:23:48

**PDF URL**: [https://arxiv.org/pdf/2611.41395v1](https://arxiv.org/pdf/2611.41395v1)

## Abstract
Documents, codebases and agent histories are read long before their questions arrive and are then queried many times. Their memory may serve any later question. Compressing the KV cache before the questions keeps this memory small but loses the evidence. Storing the full cache keeps the evidence but costs gigabytes per document, and dense retrievers bring an embedding model and an index of their own. We show that the LLM already contains a retriever that keeps the memory small and still finds the evidence. Its retrieval heads, detected once per model, find the evidence even when they read the question alone. They are token-matching heads, and masking them hurts the model's own long-context reading far more than masking random heads. \ours{} stores only the compressed keys of these heads, using $290\times$ less memory than the KV cache of Llama-3.1-8B. For each question, the heads' own softmax selects the tokens the model re-reads. It needs no training, no model besides the LLM and no pass over the context per question. On multi-question RULER-style contexts, \ours{} alone beats four KV compression methods by a wide margin. Because it only proposes tokens to re-read, it combines readily with the memories already in use. On Llama-3.1-8B it can share the token budget of a KV cache compressed by StreamingLLM or SnapKV and keep over 90\% of its full-budget score at every length. Fused with BM25 or a dense retriever, it beats BM25 and reranked dense RAG at 128k tokens on both this model and Qwen2.5-7B. \ours{} also works when question and evidence share no words, on long chat histories and beyond the model's context window.

## Full Text


<!-- PDF content starts -->

HeadMem: Turning an LLM’s Retrieval Heads into a Compact Memory for Later
Question
Qingsen Ma1Dianyun Wang2Jiahong Liu1Yaoye Wang2Irwin King1
1The Chinese University of Hong Kong2Beijing University of Posts and Telecommunications
{qings.ma, jiahong.liu21}@gmail.com, dianyunwang@bupt.edu.cn, king@cse.cuhk.edu.hk
Abstract
Documents, codebases and agent histories are read long be-
fore their questions arrive and are then queried many times.
Their memory may serve any later question. Compressing
the KV cache before the questions keeps this memory small
but loses the evidence. Storing the full cache keeps the evi-
dence but costs gigabytes per document, and dense retrievers
bring an embedding model and an index of their own. We
show that the LLM already contains a retriever that keeps the
memory small and still finds the evidence. Its retrieval heads,
detected once per model, find the evidence even when they
read the question alone. They are token-matching heads, and
masking them hurts the model’s own long-context reading
far more than masking random heads. HeadMem stores only
the compressed keys of these heads, using 290× less memory
than the KV cache of Llama-3.1-8B. For each question, the
heads’ own softmax selects the tokens the model re-reads. It
needs no training, no model besides the LLM and no pass
over the context per question. On multi-question RULER-
style contexts, HeadMem alone beats four KV compression
methods by a wide margin. Because it only proposes tokens
to re-read, it combines readily with the memories already
in use. On Llama-3.1-8B it can share the token budget of
a KV cache compressed by StreamingLLM or SnapKV and
keep over 90% of its full-budget score at every length. Fused
with BM25 or a dense retriever, it beats BM25 and reranked
dense RAG at 128k tokens on both this model and Qwen2.5-
7B. HeadMem also works when question and evidence share
no words, on long chat histories and beyond the model’s
context window.
1. Introduction
Many long-context workloads read first and ask later. Docu-
ments, codebases and agent histories are ingested before
their questions are known, and are then queried many
times [ 34,61]. Their memory may therefore serve later
questions. The natural memory is the KV cache, but it islarge and slow to build. The bf16 KV cache of Llama-3.1-
8B [15] takes 128 KiB per token, or 16 GiB at 128k tokens.
Prefilling those 128k tokens takes 17.7 s on an H200 GPU.
Existing memories compress the context before the ques-
tions, keep it reachable for them or search it with the
model’s own attention. KV compression keeps a fixed sub-
set of the cache [ 5,30,33,66,77]. Reachable memories
keep the full cache, or its values, in GPU or host mem-
ory [ 37,56,59,65,74], or index the text for an external
retriever [ 44,51,68]. Attention-based retrievers use the an-
swering model’s own attention layers [ 6,35,52,54,55,72,
75], and S3-Attention [ 40] made this idea query-agnostic by
indexing keys before any question.
None of these memories serves later questions well. Com-
pression decides what to keep before any question exists.
On 128k-token multi-question contexts (RULER-MQ) with
Llama, four compression methods score 6.9–10.3 where the
full cache scores 69.4 (Section 4.1). Reachable memories
pay for recall with the full cache or a second model, or limit it
to word overlap. Attention-based retrievers read the question
with the context, so each new question touches the context or
a carried state again. Query-agnostic key indexes [ 40] avoid
this, but voting over sparse features of head-averaged keys
retrieves almost at random on RULER-MQ (Section 4.4).
No current memory is small, built before the questions and
able to find evidence with the model’s own attention.
We show that the model already contains the retriever
such a memory needs. Its retrieval heads [ 63], detected
with bare questions, keep retrieving when their keys are
computed before any question and the question is read alone.
At 128k tokens, the 16 detected heads of Llama-3.1-8B
place the answer inside a 2,048-token selection for 80.9% of
development questions, against 69.3% for BM25.
HeadMem turns these heads into a memory in three steps
(Figure 1). Once per model, it ranks all heads by the at-
tention that bare questions put on their answers and keeps
the top 16 by default. Once per context, a chunk-local for-
ward stores product-quantized codes of these heads’ keys
at 448 B per token. For each question, read alone, every de-
tected head scores all stored positions with its own softmax,
1
arXiv:2611.41395v1  [cs.AI]  30 Nov 2026

Figure 1.Overview of HeadMem.Detection picks the heads once per model, and the grid shows the 16 detected heads of Llama-3.1-8B.
Their key codes are stored once per context. Each question, read alone, scores every position with these heads’ softmax, and the model
re-reads the best 2,048 tokens. The score strip and the codes are schematic.
and the model re-reads the best 2,048 tokens. HeadMem-2
keeps only Llama’s top two heads at 32 B per token. Like
REFORM [ 55], HeadMem compresses the context, gathers
tokens and re-reads them, but it keeps no KV cache and
reads each question alone.
HeadMem extends the context accessible to a frozen LLM
using its own retrieval signal, with no training or additional
neural retriever. Because it only proposes tokens to re-read,
it combines readily with KV compression and text retrievers.
A pipeline that already keeps a compressed cache can hand
part of its budget to HeadMem, and HeadMem’s scores can
be fused with a retriever’s. On RULER-MQ with Llama, a
compressed cache that gives half of its 2,048 entries to Head-
Mem gains 15.52 to 59.77 points. With StreamingLLM and
SnapKV , HeadMem then keeps over 90% of its full-budget
score at every length (Section 4.3). Fused with BM25 or
with a dense retriever, HeadMem beats BM25 and reranked
dense RAG at 128k on both Llama-3.1-8B and Qwen2.5-7B.
There the dense fusion also scores above HeadMem alone.
On its own it beats all four compression methods, and with
BM25 it tops every baseline in Table 1 that reads 2,048 to-
kens. With Llama, HeadMem-2 answers eight questions on
a 128k context 13× faster than the full cache, at a score not
significantly different from it. We make four contributions.
•We find that detected retrieval heads locate the evidence
even when their keys are computed before any question
and the question is read alone.
•We propose HeadMem, a training-free memory for the
query-agnostic setting that needs no model besides the
LLM. It stores the product-quantized keys of the detected
heads, 448 B per token on Llama-3.1-8B or 32 B with two
heads. It scores positions with each head’s own softmax
and combines with KV compression and text retrievers.•We evaluate it alone and combined with existing memories.
The comparison covers KV compression, text retrievers,
the full cache and ported attention-based retrievers on six
frozen models, five benchmarks and up to 1M tokens, with
Holm-corrected tests. HeadMem beats BM25 by up to
24.2 points when needle and question share no words.
•We show that the detected heads are token-matching heads,
induction-like on Llama and Mistral. On Llama and
Qwen2.5, masking them cuts the model’s own RULER-
MQ score far more than masking random heads of the
same layers. An ablation ladder shows that head selection
and the per-head softmax carry the signal. Compressing
the keys eightfold changes accuracy significantly in only
one of nine paired tests.
2. Related work
Compressing the cache before the questions.Eviction
keeps a fixed subset of the cache [ 5,30,33,66,77], and
DuoAttention, RazorAttention and HeadKV keep more
cache for retrieval-like heads [ 13,58,67]. Infini-attention
trains a compressive memory [ 45]. These memories choose
what survives before any question exists. HeadMem keeps
no values and can fill part of their budget with the tokens
each question needs (Section 4.3).
Keeping the context reachable.Offloading, sparse at-
tention and PQCache keep the full cache and select from
it at each decoding step [ 8,37,56,59,65,74]. RAG
ranks passages by word overlap [ 51] or with a separate
model [ 31,32,44,68]. HeadMem keeps 448 B per token
on Llama-3.1-8B instead of the cache and fuses with a re-
triever’s scores (Section 4.3).
2

The model’s attention as a retriever.Retrieval heads
are sparse, universal and causal [ 63], and synthetic context
extension acts through them [ 78]. Attention re-ranks docu-
ments in ICR [ 6], QRHead [ 75] and CoRe [ 60], and filters
the input in GemFilter [ 52]. InfiniRetri [ 72] slides the ques-
tion over chunks. YOURA [ 54] and ILRe [ 35] select tokens
with the question’s attention and re-read them, and MRAG
embeds chunks with the heads of a separate model [ 4]. RE-
FORM [ 55] is the closest design. It compresses a recurrent
cache to build few-head embeddings, gathers the tokens most
similar to the end of the input and recomputes their cache.
A dense retriever adds to it, as it does to HeadMem at 128k
(Section 4.3). All methods above except MRAG read the
question together with the context, so a new question needs
the KV cache, a compressed recurrent cache or a new pre-
fill. S3-Attention [ 40] made the setting query-agnostic. It
indexes head-averaged keys in one chunk-local pass before
any question and votes over their sparse features. HeadMem
keeps this setting and replaces the scoring with retrieval
heads detected once per model, their own per-head softmax
and a product-quantized key store (Section 4.4). Section 4.1
compares the scoring operators of REFORM and ILRe in-
side one query-agnostic pipeline, and Appendix A compares
all these methods (Table S1).
3. HeadMem: memory read by retrieval heads
HeadMem uses a frozen decoder LLM with grouped query
attention, in which query head hof layer ℓreads KV head
g(h) and heads have dimension d= 128 . A context C=
(c1, . . . , c L)is available before any question. Each later
question is answered from the same memory by reading
B= 2,048 selected context tokens. Heads are detected once
per model, the index is built once per context, and positions
are scored once per question.
3.1. Retrieval-head detection
Most attention heads attend to sinks and nearby tokens, and
only a few copy evidence from far back in the context [ 58,
63]. HeadMem scores its memory with these few heads, and
it finds them once per model with a test that mirrors how the
memory is read later (Figure 2).
The test uses a separate detection split of 80 questions
over 16k-token RULER-MQ contexts, two episodes of eight
questions from each of the five task families. Its QA items
come from the development partitions of SQuAD and Hot-
potQA. The answer positions Aof a question are the context
tokens that overlap an occurrence of one of its gold answers.
Detection reads every head under the conditions of the
memory. Exact keys come from the chunk-local forward
of Section 3.2, with a sink at the start of each 4,096-token
chunk. Keys and queries are pre-RoPE. Queries qℓ,h
jcome
from the bare question, without task template, forwarded
context keysk 𝑡, computed before any question
answer𝐴
⟨s⟩
⟨s⟩ q1 q2 q3 q4 q5
bare question, read alone (queries of head(ℓ,ℎ))captured
mass on𝐴,
𝑎𝑗(ℓ,ℎ)Figure 2.What detection captures(schematic, one head (ℓ, h) ,
line widths illustrative). Context keys are computed before any
question, and the bare question is forwarded alone, each after a
sink⟨s⟩. Each question token’s softmax over the context positions
puts mass aj(ℓ, h) on the answer tokens A(thick lines). Eq. (1)
averages this mass, and the 16 heads with the largest average are
kept.
alone after a sink token ⟨s⟩. The question therefore never
meets the context in one forward pass, as at query time.
For each head (ℓ, h) and question token j, a softmax over
allLcontext positions gives the mass aj(ℓ, h) that the token
puts on A(Figure 2). A retrieval head puts more of its
softmax mass on Athan other heads do. The detection score
averages ajover question tokens, over the questions Dfof
each familyf∈ Fand then over families,
mq(ℓ, h) =1
|F|X
f∈F1
|Df|X
(C,Q,A)∈D f1
|Q||Q|X
j=1aj(ℓ, h),
aj(ℓ, h) =X
t∈Asoftmax tqℓ,h⊤
jkℓ,g(h)
t√
d
.
(1)
Hholds the H= 16 query heads with the largest mq, as
in QRHead [ 75].Gholds the KV heads that host them, and
ℓmaxis their deepest layer. For Llama-3.1-8B, His drawn
from 1,024 query heads, spans layers 2–27 ( ℓmax= 27 ) and
occupies 14 of the model’s 256 KV heads. Its top two heads,
(2,22) and (2,21), share one KV head of layer 2. Section 4.4
compares mqwithmlast, which queries with the last prompt
token. There, heads re-detected from a new seed or 32k
contexts are not significantly different from Hon test at
128k.
3.2. Building the index
HeadMem forwards Cin chunks of Bc= 4,096 tokens,
each as [⟨s⟩;chunk] with positions restarting per chunk, and
stops after layer ℓmax. For every KV head g∈ G it stores
the code zg
t= enc g(kg
t)of the pre-RoPE key kg
t∈Rdof
every context position (sink row dropped) next to its token
id. It keeps no values, no keys of other heads and no state
3

across chunks. The index is thus appendable and parallel.
No forward reads more than Bc+ 1tokens, so contexts can
exceed the model’s window. A sink token is prepended to
each chunk and question and later dropped. It absorbs the
attention sink that each chunk’s first token would otherwise
become [16, 66, 70].
3.3. Key codecs
A codec is a per-KV-head pair (enc g,dec g)withbCbytes
per head and token. It must give a fast evaluation of q⊤ˆkg
t
for all t, where ˆkg
t= dec g(zg
t). This is all that Eq. (3)needs.
Exact bf16 keys (256 B per head) and per-token int8, int4
and int2 keys serve as references (Appendix E.2).
PQ-32 (default).Product quantization [ 11,25] splits kt
intoM= 32 sub-vectors k(m)
tofd/M= 4 dimensions.
It stores the index of the nearest of 256 centroids for each
sub-vector (32 B per head),
zt,m= arg min
i≤256k(m)
t−c(m)
i
2,
q⊤ˆkt=MX
m=1q(m)⊤c(m)
zt,m.(2)
Codebooks are fit per KV head on 204k WikiText-2
keys [ 41]. Scoring takes one 32×256 inner-product ta-
ble per query vector and 32 lookups per position. M= 32
is the smallest M∈ {16,32,64} that stays within 0.02 of
the development answer presence of exact keys at 32k and
128k (Section 4.4).
SAE-32 and HeadMem-2.The design is codec-agnostic.
SAE-32, a per-KV-head Top- ksparse autoencoder [ 14],
writes each key as k= 32 of 8,192 atoms in 128 B per
head (Appendix E.1). It is the analysis lens of the ablations
(Section 4.4). HeadMem-2 is the throughput configuration.
It keeps the top two heads of Llama-3.1-8B, which share a
KV head of layer 2, at 32 B per token with PQ-32. Its index
and question passes stop at layer 2.
3.4. Scoring and selection
For a question Q, HeadMem forwards the bare question
[⟨s⟩;Q] through layer ℓmax. It then scores every context
position t= 1, . . . , L with the pre-RoPE queries qℓ,h
jof the
heads inH,
s(t) =X
(ℓ,h)∈H1
|Q||Q|X
j=1softmax tqℓ,h⊤
jˆkℓ,g(h)
t√
d
.(3)
Per-head normalization keeps heads with large logit norms
from dominating [62].Selector.The selector is shared with every retrieval base-
line that scores positions, as in the common setup of Sec-
tion 4. It smooths swith a width-8 box kernel into ¯sand
takes the first and last B/16 = 128 tokens. It then adds
128-token spans centred on the highest remaining peaks of ¯s
and fills the leftover budget with the highest-scoring tokens,
so that |SB(¯s)|= min(B, L) . The model re-reads the selec-
tion in original order inside the task prompt, followed by the
question, and answers greedily.
Fusion.HeadMem+BM25 mixes ¯swith the BM25 score
b(t)of the 128-token chunk that contains t[51]. With the
BM25 weight fixed at 0.5 and never tuned, the fused score is
sfuse(t) =1
2e¯s(t) +1
2˜b(t),(4)
where ˜x= (x−minx)/(maxx−minx) normalizes a score
over the context.
3.5. Memory and compute
The index takes |G| ·b Cbytes per token (Eq. (S2) in Ap-
pendix E.2) plus one token id. For Llama-3.1-8B with
PQ-32 this is 448 B per token (56 MiB at 128k), 290× be-
low the bf16 KV cache. HeadMem-2 takes 32 B per token
(4,096× below the KV cache), SAE-32 1,792 B and exact
keys 3,584 B (Table S3). Building the index costs one chunk-
local LLM forward through layer ℓmaxplus key encoding,
paid once per context. A question costs a forward of the bare
question through layer ℓmax,|H| · |Q| ·L code scores and
an answer pass over Btokens plus the prompt. It never runs
the LLM over the context. Section 4.5 measures both costs.
4. Experiments
The experiments answer five research questions.RQ1asks
whether one memory built before the questions answers them
at a fixed reading budget (Section 4.1).RQ2asks whether it
carries over to other tasks and domains (Section 4.2).RQ3
asks whether it works inside pipelines that already keep a
compressed cache or a retriever (Section 4.3).RQ4asks
which design choices carry the signal (Section 4.4).RQ5
asks what the memory costs to build, store and query (Sec-
tion 4.5). Section 5 then asks why the detected heads retrieve.
Common setup and baselines
Llama-3.1-8B-Instruct [ 15] and Qwen2.5-7B-Instruct [ 49]
with YaRN ×4[48] have 128k-token windows, and Mistral-
7B-Instruct-v0.3 [ 26] and Qwen2-7B-Instruct [ 69] have 32k
windows. All models are frozen and decode greedily (Ap-
pendix C). FullKV within the supported window is the
same-model reference for retained answering ability. Every
RULER-MQ episode is one context with Q=8 independent
questions answered from the same memory. RULER-MQ
has five RULER-template families [ 22], namely multi-key
4

and multi-value NIAH, variable tracking, and QA over real
SQuAD [ 50] and HotpotQA [ 71] paragraphs. Llama and
Qwen2.5 have 10 test episodes per family and length at 32k–
128k, or 400 questions per length. Mistral and Qwen2 have
6, and the runs at 256k–1M have 3 (Appendix B.2).
All methods except FullKV read B=2,048 context to-
kens in the same prompt. The text baselines are BM25 [ 51]
over 128-token chunks through our selector and reranked
dense RAG [ 31] with bge-small [ 68] and bge-reranker-v2-
m3 [ 32,44]. We also fuse BM25 with bge-small, lexi-
cal density or BGE-M3 [ 44], with weights tuned on de-
velopment data. StreamingLLM [ 66], SnapKV [ 33], Pyra-
midKV [ 5] and KVzip [ 30] (kvpress [ 10]) compress the
cache once, to 2,048 entries, before the questions. The S3-
Attention-style index reimplements the feature-voting index
of S3-Attention [ 40], and S3-Hybrid is its union with BM25.
REFORM-style and ILRe-style rows port the scoring op-
erators of REFORM [ 55] and ILRe [ 35] into HeadMem’s
pipeline (Appendices B.7 and B.8). The default 16-head
configuration was fixed on Llama development data, and
the BM25 weight in Eq. (4)is 0.5 and was never tuned.
∆is a paired difference, first-named minus second, with a
95% bootstrap CI.Significantmeans Holm p <0.05 [18],
marked∗, and a CI including zero meansnot significantly
different, not equivalent (Appendix G). Appendix R collects
the settings where HeadMem does not lead.
4.1. RQ1: Can one memory answer later questions?
HeadMem+BM25, one memory built before the questions,
scores highest among the methods of Table 1 that read B
tokens, on both models at every length. It significantly
beats BM25 at every length. It also significantly beats
reranked dense RAG at 64k and 128k on Llama and at 32k
on Qwen2.5. On Llama its margin over dense RAG grows
from 32k to 128k, where it reaches +7.72 [+4.29 ,+11.10 ].
On Llama HeadMem alone already significantly beats BM25
at every length, and no text retriever, tuned fusions included,
scores significantly above it.
Compressing the cache before the questions loses the evi-
dence that later questions need. All four compressed caches
score far below HeadMem alone on both models, and all 24
of these gaps are significant. KVzip leads the four at 32k and
64k but falls as the context grows. The full cache keeps all
the evidence at 290× the memory. HeadMem+BM25 scores
above it at 128k on Llama and significantly above it at 64k
and 128k on Qwen2.5.
Other memories built from the model’s own states fall
behind. The feature-voting index of S3-Attention finds little
of the evidence, and HeadMem+BM25 significantly beats
its union with BM25 at every length on both models (Ta-
ble S14). REFORM and ILRe read the question with the
context, and HeadMem significantly beats our ports of both
at every length on Llama, with less memory than either.On Qwen2.5 it significantly beats ILRe-style, and Head-
Mem+BM25 significantly beats REFORM-style at every
length.
The two QA families answer their questions from real
SQuAD and HotpotQA paragraphs among distractors (Ap-
pendix N). There HeadMem+BM25 scores above BM25 at
32k and 128k on Llama and above the full cache at 128k on
both models, all CIs excluding zero.
Chunk-local indexing lets the memory reach past the
model’s window (Appendices H.1 and L). In a new five-
family stress test at 1M indexed tokens, HeadMem+BM25
scores 67.33–72.93 across Qwen2.5-7B/14B/32B, with
16/39/52 heads and a 2k reading budget (Appendix W).
4.2. RQ2: Does it carry over to other tasks?
The memory carries over to evidence without shared words
and to long chat histories (Table 2). Among the methods
that read Btokens, HeadMem significantly beats all others
on NoLiMa at 8k, and HeadMem+BM25 finds the most
evidence in chat histories.
NoLiMa [ 42] links each question to its needle only
through a latent association, so lexical scores carry no signal
there (Appendix M). HeadMem significantly beats BM25
at every length ( +24.22 at 8k) and reranked dense RAG at
8k. At 8k it is not significantly different from the full cache
(+3.06 [−2.33 ,+8.44 ]), and at 128k it scores above the
truncated cache (+3.17[+0.39,+6.00]).
On LongBench QA [ 1], six document QA tasks, Head-
Mem is not significantly different from reranked dense RAG
on Llama and Qwen2 and scores above BM25 on Llama
(+2.05 [+0.07 ,+4.10 ]). Dense RAG, which brings its own
embedding model and reranker, leads on Mistral and on the
whole books of InfiniteBench [ 76] (Appendices K and P).
HeadMem beats the S3-Attention-style index, the earlier
query-agnostic key index, on all three models (Table S14).
LongMemEval-S [ 61] gives each question its own history
of about 48 user–assistant sessions and measures both the
evidence found and the answer. HeadMem+BM25 places the
most evidence turns in its 2,048 tokens, significantly more
than reranked dense RAG and BM25, and HeadMem alone
already finds significantly more than BM25. The answers of
HeadMem+BM25 significantly beat those of BM25 and of
the full cache (Appendix O).
4.3. RQ3: Does it work with existing memories?
HeadMem works inside pipelines that already keep a com-
pressed cache or a retriever (Table 3). For compression on
Llama, a method that gives half of its 2,048 entries to Head-
Mem significantly beats the same method with all of them.
On the same episodes the StreamingLLM and SnapKV com-
binations keep over 90% of the score that HeadMem alone
reaches with all 2,048 tokens at every length, and the KVzip
combination does so up to 64k (Appendix R).
5

Table 1.One memory per context, eight questions each (RULER-MQ).Macro score ( ×100 ), 400 questions per length. All methods
except FullKV read B=2,048 context tokens, and eviction keeps 2,048 entries. B/token is the state kept per context token on Llama. Port
rows move the scoring operators of REFORM and ILRe into HeadMem’s pipeline, and further variants are in Appendix H. Bold marks the
top score among methods reading Btokens. Brackets give the 95% CI of each score, with episodes bootstrapped within family (Appendix G).
Paired differences with CIs are in Tables S9 and S10.
Llama-3.1-8B-Instruct Qwen2.5-7B-Instruct (YaRN)
Method B/token 32k 64k 128k 32k 64k 128k
FullKV 131,072 83.8[81.6, 85.9]80.4[77.5, 83.2]69.4[66.3, 72.5]71.9[68.7, 75.0]62.6[59.5, 65.9]55.8[52.8, 58.8]
StreamingLLM – 14.1[11.3, 17.0]12.1[9.6, 14.8]6.9[4.6, 9.5]11.4[8.6, 14.5]10.6[7.9, 13.4]7.4[5.3, 9.5]
SnapKV – 12.5[9.3, 16.1]13.4[9.9, 17.8]10.3[7.7, 12.8]7.1[4.3, 10.2]9.3[5.8, 14.3]6.7[4.5, 8.8]
PyramidKV – 12.4[9.4, 15.7]12.9[9.3, 17.8]9.8[7.3, 12.1]5.7[3.5, 8.0]9.7[6.1, 14.7]6.0[4.0, 8.0]
KVzip – 57.1[53.3, 60.9]22.3[19.1, 25.5]8.5[6.8, 10.3]39.7[36.2, 43.1]20.6[18.0, 23.2]12.4[10.2, 14.5]
BM25, same selector – 67.7[64.1, 71.1]65.3[62.1, 68.3]66.0[63.3, 68.9]64.0[60.1, 67.8]62.9[59.8, 65.9]62.4[58.6, 66.0]
Dense RAG + reranker – 72.6[69.8, 75.4]66.7[63.7, 69.7]66.2[63.0, 69.3]67.0[63.9, 70.0]66.7[64.0, 69.3]61.8[57.9, 65.5]
BM25 + dense – 72.3[68.8, 75.5]69.5[66.5, 72.5]72.5[69.9, 75.2]66.3[62.7, 69.9]66.8[63.4, 69.9]66.6[63.0, 70.0]
BM25 + lexical density – 73.0[70.2, 75.6]69.5[66.6, 72.3]69.5[66.8, 71.7]68.9[65.6, 72.0]67.3[64.9, 69.7]67.8[64.6, 71.2]
The model’s own states, question read alone
S3-Attention-style index – 11.0[8.6, 13.5]7.8[5.6, 10.1]5.8[3.8, 8.2]11.5[9.1, 14.1]7.5[5.4, 9.6]6.5[4.5, 8.5]
S3-Hybrid (index∪BM25) – 67.2[64.2, 70.0]65.8[63.2, 68.2]66.2[64.0, 68.3]64.5[60.6, 68.2]63.1[60.3, 65.9]62.1[59.2, 65.1]
ILRe-style (port) 2,048 23.3[20.2, 26.6]15.7[13.3, 18.2]14.3[11.3, 17.3]33.9[30.7, 37.2]19.8[16.7, 22.9]15.3[11.5, 19.1]
REFORM-style (port) 768 66.6[64.0, 69.2]62.6[59.8, 65.3]64.5[61.9, 67.1]66.4[63.1, 69.6]61.4[58.9, 63.9]64.6[62.1, 67.1]
HeadMem (PQ-32) 448 74.0[71.0, 76.9]71.6[68.9, 74.3]72.1[69.0, 74.9]66.6[63.4, 69.5]65.5[62.0, 68.8]60.9[57.8, 64.1]
HeadMem+BM25 44876.0[73.3, 78.5]72.9[70.2, 75.5]73.9[71.4, 76.3]72.1[69.2, 75.0]69.9[67.2, 72.5]68.2[65.6, 70.8]
Table 2.Tasks and domains(all retrieval methods read B=2,048 tokens). (a) NoLiMa, no lexical overlap between question and needle
(Llama-3.1-8B, 290 samples per length, FullKV truncated to the window at 128k). Paired ∆s in the text average per-needle means. (b)
LongBench QA, macro F1 ( ×100 ) on six tasks, 920 test examples per model, FullKV middle-truncated. (c) LongMemEval-S, chat histories
of about 105k tokens (Llama-3.1-8B), evidence-turn recall of the selection (479 questions) and answer containment (470 non-abstention
questions), in %. Parentheses give bytes per context token, the same on all three models. Bold marks the top score among methods reading
Btokens. Each±is half the width of the score’s 95% bootstrap CI (Appendix G).
(a) NoLiMa, Llama (b) LongBench QA (c) LongMemEval-S
Method 8k 32k 128k Llama Mistral Qwen2 evid. recall answer
FullKV 31.7±5.215.5±4.11.4±1.244.97±2.538.95±2.537.93±2.4(all) 34.0±4.4
BM25, same selector 9.0±3.30.3±0.50.3±0.539.88±2.636.77±2.437.53±2.472.5±3.538.7±4.4
Dense RAG + reranker 20.7±4.89.3±3.34.8±2.643.14±2.539.40±2.439.43±2.580.8±2.945.3±4.5
HeadMem (448)34.8±5.317.9±4.55.5±2.641.93±2.635.56±2.537.93±2.583.8±2.943.0±4.5
HeadMem+BM25 (448) 21.4±4.78.3±3.10.0±0.041.17±2.536.20±2.438.69±2.587.5±2.543.2±4.5
For retrieval, HeadMem is fused with bge-small chunk
scores at a fixed weight of 0.5. This fusion significantly beats
reranked dense RAG at 128k on both models, and there it
also scores above HeadMem alone ( +2.51 ,+12.65 ). With
BM25 added as a third score, it reaches 75.2 and 73.8 at
128k, the highest 128k score of each model in Tables 1 and 3.
On Qwen2.5 this third score adds a significant 5.59 points to
HeadMem+BM25 (Appendix Q).
4.4. RQ4: Which design choices carry the signal?
Head selection carries most of the signal, the per-head soft-
max comes second, and a few heads with compact keys
suffice. The ablations measure development answer pres-
ence on Llama-3.1-8B at 32k/128k (Appendix T), and test
results are marked as such.Figure 3 climbs from scoring with head-averaged keys to
HeadMem one change at a time. Feature voting over head-
averaged keys, as in the S3-Attention index [ 40], stays near
random scores. A sink token and a per-head softmax over all
heads help but remain far below BM25. The same softmax
on the 16 detected heads with exact keys lifts presence above
BM25 at both lengths. The bare question is the best query,
and the last prompt token withmlastheads falls well short.
On the same 16 heads, raw q⊤kand the cosine of values
or of keys all stay below the per-head softmax (Figure 3b,
Appendix X).
With mqranking, presence is flat for up to 64 heads, and
the top head (2, 22) alone stays close to all 16 at 256 B per
token (Figure S4a). Heads ranked by mlaststay far lower
for every head count. Heads re-detected with a new seed or
6

(i) head-mean aggregation, all heads
(ii) SAE codes of the 16 detected headsBM25 (solid 32k, dashed 128k)SAE ids, IDF voting (S3-Att.-style index)exact keys, mean raw logit+ sink token+ sink, max over question+ sink, per-head softmaxdecoded keys (SAE-32 codec)binary feature idsIDF feature weightingfrequent features droppedtop-m inverted index, m = 1,0240.00.20.40.60.8dev. answer presence (○ 32k, ● 128k)(a) From feature voting to retrieval heads(iii) query on the top-16 heads(iv) scoring operator, same 16 heads(v) in context, not query-agnosticlast prompt token, heads by mlastprompt end, heads by mpbare question, heads by mq (HeadMem)per-head softmax (HeadMem)cosine of valuescosine of keysraw qTkraw logits, layer 13 (GemFilter-style)top-16 heads by mlast0.00.20.40.60.8dev. answer presence (○ 32k, ● 128k)(b) What the signal needsFigure 3.Ablation ladder(Llama-3.1-8B, development answer presence, vertical lines mark BM25). mpranks heads by the prompt-end
tokens. (a) Aggregation over all heads stays near random. On the detected heads, SAE codes keep the signal (orange) until IDF, frequency
pruning or an inverted index remove it. (b) What HeadMem (blue) needs. Values are in Table S35.
Table 3.HeadMem combines with existing memories(RULER-
MQ, macro score). (a) Each compression method keeps 1,024
cache entries before the questions, and HeadMem adds the 1,024
tokens it selects per question. The left value is the method with
2,048 entries, and the last row of (a) is HeadMem alone with all
2,048 tokens. Test episodes 0–5 (240 questions per length). At
128k the prompt runs up to 625 positions past the window. (b)
HeadMem+BM25 against BM25, and HeadMem fused with bge-
small chunk scores against reranked dense RAG (400 questions per
length).∗marks a gain with Holm p <0.05 (Table S14 for BM25,
Appendix Q otherwise).
Memory 32k 64k 128k
(a) KV compression on Llama-3.1-8B, alone→with HeadMem
StreamingLLM 14.1→71.3∗12.1→68.1∗6.9→66.4∗
SnapKV 12.5→71.6∗13.4→66.8∗10.3→68.7∗
KVzip 57.1→77.1∗22.3→69.1∗8.5→23.5∗
HeadMem alone, 2,048 tokens 74.8 72.1 72.4
(b) Text retrievers,B=2,048, alone→fused with HeadMem
Llama-3.1-8B, BM25 67.7→76.0∗65.3→72.9∗66.0→73.9∗
Llama-3.1-8B, dense RAG 72.6→77.1 66.7→74.8∗66.2→74.6∗
Qwen2.5-7B, BM25 64.0→72.1∗62.9→69.9∗62.4→68.2∗
Qwen2.5-7B, dense RAG 67.0→73.0∗66.7→70.8 61.8→73.6∗
from 32k-token contexts are not significantly different from
the default set on test at 32k and stay within 2.2 points of it
at 128k (Appendix F.1). PQ-32 is the smallest tested code
within 0.02 of exact keys at both lengths, and PQ codes give
higher presence than SAE codes of equal size (Figure S4b, c).
On test PQ-32 is significantly below exact keys in only one
of nine paired comparisons. On Llama it is not significantly
different from SAE-32 codes, which take four times thebytes (Appendix J).
4.5. RQ5: What does it cost?
HeadMem pays for its memory once and makes every later
question cheap (Figure 4b, Table S54). On a 128k context the
build of HeadMem-2 stops at layer 2 and is 27× faster than
the prefill of the full cache, with 0.49 instead of 31.55 GiB
of peak memory. The 16-head build of HeadMem is 3.1×
faster than the prefill. Retrieval then takes 9 ms per question
for HeadMem-2 and 38 ms for HeadMem, against 88 ms
for reranked dense RAG. Eight questions take 1.63 s with
HeadMem-2, against 1.95 s for dense RAG and 21.73 s for
FullKV . At 128k HeadMem-2 is faster than dense RAG from
the fifth question on, and HeadMem is faster than FullKV
for any number of questions. At 1M tokens the KV cache
no longer fits, while HeadMem-2 builds a 32 MiB memory
in 5.36 s.
The memory is small enough to keep for every con-
text. HeadMem stores 290× less than the KV cache, and
HeadMem-2, which keeps only the layer-2 KV head that
Llama’s two top heads share, stores 4,096× less (Figure 4a).
HeadMem-2 still significantly beats BM25 at 32k and scores
above it at 64k and 128k, and at 128k it is not significantly
different from the full cache ( +0.99 [−1.90 ,+3.83 ]). With
BM25 it significantly beats reranked dense RAG at 128k
(Appendix H.2).
7

BM25dense RAG + rerankerBM25 + denseHeadMem+BM25: 290× smallerthan FullKV, +4.5 points4,096× smaller than FullKV,not significantly differentFullKVHeadMemHeadMem+BM25HeadMem-2HeadMem-2+BM25SAE-32 codesexact keysREFORM-styleILRe-style (2,048 B): 14.3 below axis62667074
324482,048131,072state kept per context token (bytes, log scale)RULER-MQ score, 128k(a) Memory vs. accuracy at 128k tokensFullKVdense RAGHeadMemBM25HeadMem-2HeadMem-2: 0.66 s build, 9 ms per question8 questions: 1.63 s vs. 21.73 s (FullKV)
0.1110100
1864512questions per 128k-token contexttotal seconds (build + Q × answer)(b) End-to-end cost on one H200 NVLFigure 4.Memory and cost at 128k tokens(Llama-3.1-8B). (a) State per context token vs. RULER-MQ score. Dashed lines mark text
retrievers, whose index lives outside the LLM. (b) Total cost of Qquestions. Each method builds once (FullKV prefills) and then retrieves
and answers per question (idle H200 NVL, Table S54).
5. Mechanistic analysis of the retrieval heads
The detected heads match question tokens, the model’s own
answers rely on them, and they miss evidence that shares no
token with the question.
The detected heads match question tokens.On Llama
and Mistral the detected heads, as a group, behave like in-
duction heads [ 47]. On random token sequences shown
twice, the detected Llama heads average an induction score
of 0.195, against 0.023 for the other heads. Across all 1,024
heads the induction score correlates with the detection score
mq(Spearman 0.70 on Llama and 0.45 on Mistral). In Head-
Mem’s own setting, the detected Llama heads put 8.99% of
a matched question token’s attention right after its matches,
against 0.38% for the other heads and 0.05% by chance,
and Mistral’s put 3.78% there, against 0.19%. Qwen2.5’s
detected heads instead attend to the matching token itself
(7.01% against 0.31%). Either way, the heads look up the
question’s tokens in the context (Appendix U).
The model relies on the detected heads.On 20 RULER-
MQ test episodes at 32k, masking the 16 detected heads
lowers Llama’s full-cache score from 82.5 to 54.4. Twenty-
three random sets of 16 heads from the same layers have a
median of 79.3 (detected minus the mean of the random sets
−21.05 [−24.88 ,−17.20 ], significant). Masking the top
64 heads by mqdrops Llama to 7.1, below all ten random
64-head sets (median 48.2, detected minus the mean of therandom sets −44.39 , significant). On Qwen2.5 masking its
own 16 detected heads lowers the score from 71.5 to 44.1,
below all 23 random sets (median 64.2, Appendix U).
Chained evidence is read well once it is found.A lookup
of the question’s tokens reaches the first statement of a
variable-tracking chain, which holds the queried value, but
not the later statements. HeadMem’s selection never holds
all five statements of a chain (Appendix V). With them forced
into its own 2,048 tokens, the 128k score rises from 35.8 to
98.8 on Llama and from 23.0 to 92.2 on Qwen2.5, far above
the full cache (60.8 and 39.5), although every chain spans
several of the chunks that HeadMem encodes separately.
Forcing in HotpotQA’s two supporting paragraphs raises the
128k score from 48.8 to 63.8 on Llama and significantly
from 37.5 to 60.0 on Qwen2.5. The model retains the ability
to combine evidence across chunks when it is supplied; the
gap on these families lies in finding it.
6. Conclusion
A frozen LLM’s retrieval heads, detected once per model,
find the evidence even when they read the question alone.
HeadMem turns them into a query-agnostic memory of
448 B per token on Llama-3.1-8B, or 32 B with two heads,
with no training and no model besides the LLM. It beats four
KV compression methods on RULER-MQ and combines
readily with the memories already in use. Fused with BM25
or a dense retriever, it beats BM25 and reranked dense RAG
at 128k. On Llama, HeadMem-2 answers eight questions on
8

a 128k context 13× faster than the full cache end to end, at
a score not significantly different from it. The LLM’s own
retrieval signal supports compact, reusable memory over
1M-token inputs, answered from a fixed reading budget.
LLM Usage Statement
Claude assisted with debugging the experiment, analysis and
plotting scripts, and with checking reported numbers against
the result logs. Codex assisted with result verification and
editing the discussion of model size and input length. All
experiments ran on the authors’ own setup, and the authors
take full responsibility for the content.
References
[1]Yushi Bai, Xin Lv, Jiajie Zhang, Hongchang Lyu, Jiankai
Tang, Zhidian Huang, Zhengxiao Du, Xiao Liu, Aohan Zeng,
Lei Hou, et al. Longbench: A bilingual, multitask benchmark
for long context understanding. InProceedings of the 62nd
annual meeting of the association for computational linguis-
tics (volume 1: Long papers), pages 3119–3137, 2024. 5,
S4
[2]Federico Barbero, Alex Vitvitskyi, Christos Perivolaropoulos,
Razvan Pascanu, and Petar Veli ˇckovi ´c. Round and round we
go! what makes rotary positional encodings useful?arXiv
preprint arXiv:2410.06205, 2024. S3
[3]Amanda Bertsch, Uri Alon, Graham Neubig, and Matthew
Gormley. Unlimiformer: Long-range transformers with un-
limited length input.Advances in Neural Information Pro-
cessing Systems, 36:35522–35543, 2023. S2
[4]Maciej Besta, Ales Kubicek, Robert Gerstenberger, Marcin
Chrapek, Roman Niggli, Patrik Okanovic, Yi Zhu, Patrick
Iff, Michal Podstawski, Lucas Weitzendorf, et al. Multi-head
rag: Solving multi-aspect problems with llms.arXiv preprint
arXiv:2406.05085, 2024. 3, S1
[5]Zefan Cai, Yichi Zhang, Bofei Gao, Yuliang Liu, Yucheng
Li, Tianyu Liu, Keming Lu, Wayne Xiong, Yue Dong, Jun-
jie Hu, et al. Pyramidkv: Dynamic kv cache compression
based on pyramidal information funneling.arXiv preprint
arXiv:2406.02069, 2024. 1, 2, 5, S3, S5
[6]Shijie Chen, Bernal Jimenez Gutierrez, and Yu Su. Attention
in large language models yields efficient zero-shot re-rankers.
InInternational Conference on Learning Representations,
pages 73047–73069, 2025. 1, 3, S2, S34
[7]Yaoqi Chen, Jinkai Zhang, Baotong Lu, Qianxi Zhang, Chen-
gruidong Zhang, Jing Liu, Jingjia Luo, Di Liu, Huiqiang
Jiang, Qi Chen, et al. Retroinfer: A vector storage en-
gine for scalable long-context llm inference.arXiv preprint
arXiv:2505.02922, 2025. S3
[8]Zhuoming Chen, Ranajoy Sadhukhan, Zihao Ye, Yang Zhou,
Jianyu Zhang, Niklas Nolte, Yuandong Tian, Matthijs Douze,
Leon Bottou, Zhihao Jia, et al. Magicpig: Lsh sampling
for efficient llm generation. InInternational Conference on
Learning Representations, pages 44169–44190, 2025. 2, S3
[9]Alessio Devoto, Yu Zhao, Simone Scardapane, and Pasquale
Minervini. A simple and effective l_2 norm-based strategy forkv cache compression. InProceedings of the 2024 Conference
on Empirical Methods in Natural Language Processing, pages
18476–18499, 2024. S3
[10] Alessio Devoto, Maximilian Jeblick, and Simon Jégou. Ex-
pected attention: Kv cache compression by estimating at-
tention from future queries distribution.arXiv preprint
arXiv:2510.00636, 2025. 5, S5
[11] Matthijs Douze, Alexandr Guzhva, Chengqi Deng, Jeff John-
son, Gergely Szilvasy, Pierre-Emmanuel Mazaré, Maria
Lomeli, Lucas Hosseini, and Hervé Jégou. The faiss library.
IEEE Transactions on Big Data, 2025. 4, S3, S7
[12] David Jiahao Fu, Lam Thanh Do, Jiayu Li, and Kevin
Chen-Chuan Chang. Attentionretriever: Attention lay-
ers are secretly long document retrievers.arXiv preprint
arXiv:2602.12278, 2026. S2
[13] Yu Fu, Zefan Cai, Abedelkadir Asi, Wayne Xiong, Yue Dong,
and Wen Xiao. Not all heads matter: A head-level kv cache
compression method with integrated retrieval and reasoning.
InInternational Conference on Learning Representations,
pages 99269–99290, 2025. 2, S2
[14] Leo Gao, Tom Dupre la Tour, Henk Tillman, Gabriel Goh,
Rajan Troll, Alec Radford, Ilya Sutskever, Jan Leike, and
Jeffrey Wu. Scaling and evaluating sparse autoencoders. In
International Conference on Learning Representations, pages
26721–26754, 2025. 4, S2, S3, S6, S7, S43
[15] Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, Ab-
hinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha
Letman, Akhil Mathur, Alan Schelten, Alex Vaughan, et al.
The llama 3 herd of models.arXiv preprint arXiv:2407.21783,
2024. 1, 4, S7
[16] Xiangming Gu, Tianyu Pang, Chao Du, Qian Liu, Fengzhuo
Zhang, Cunxiao Du, Ye Wang, and Min Lin. When attention
sink emerges in language models: An empirical view. In
International Conference on Learning Representations, pages
97114–97144, 2025. 4, S3, S33
[17] Zhengfu He, Wentao Shu, Xuyang Ge, Lingjie Chen, Junxuan
Wang, Yunhua Zhou, Frances Liu, Qipeng Guo, Xuanjing
Huang, Zuxuan Wu, et al. Llama scope: Extracting millions
of features from llama-3.1-8b with sparse autoencoders.arXiv
preprint arXiv:2410.20526, 2024. S3, S40
[18] Sture Holm. A simple sequentially rejective multiple test
procedure.Scandinavian journal of statistics, pages 65–70,
1979. 5, S10
[19] Yechao Hong, Haiquan Qiu, Yaqing Wang, and Quanming
Yao. Mechanistic attention guidance for agent memory refine-
ment.arXiv preprint arXiv:2607.17621, 2026. S8, S9
[20] Coleman Hooper, Sehoon Kim, Hiva Mohammadzadeh,
Michael W Mahoney, Yakun S Shao, Kurt Keutzer, and Amir
Gholami. Kvquant: Towards 10 million context length llm
inference with kv cache quantization.Advances in Neural
Information Processing Systems, 37:1270–1303, 2024. S3,
S33
[21] Coleman Richard Charles Hooper, Sehoon Kim, Hiva Mo-
hammadzadeh, Monishwaran Maheswaran, Sebastian Zhao,
June Paik, Michael W Mahoney, Kurt Keutzer, and Amir Gho-
lami. Squeezed attention: Accelerating long context length
llm inference. InProceedings of the 63rd Annual Meeting
9

of the Association for Computational Linguistics (Volume 1:
Long Papers), pages 32631–32652, 2025. S3
[22] Cheng-Ping Hsieh, Simeng Sun, Samuel Kriman, Shantanu
Acharya, Dima Rekesh, Fei Jia, Yang Zhang, and Boris Gins-
burg. Ruler: What’s the real context size of your long-context
language models?arXiv preprint arXiv:2404.06654, 2024. 4,
S3
[23] Xiang Hu, Zhihao Teng, Jun Zhao, Wei Wu, and Kewei
Tu. Efficient length-generalizable attention via causal re-
trieval for long-context language modeling.arXiv preprint
arXiv:2410.01651, 2024. S2
[24] Robert Huben, Hoagy Cunningham, Logan Smith, Aidan
Ewart, and Lee Sharkey. Sparse autoencoders find highly
interpretable features in language models. InInternational
Conference on Learning Representations, pages 7827–7845,
2024. S3
[25] Herve Jegou, Matthijs Douze, and Cordelia Schmid. Product
quantization for nearest neighbor search.IEEE transactions
on pattern analysis and machine intelligence, 33(1):117–128,
2010. 4, S3, S7
[26] Albert Q. Jiang, Alexandre Sablayrolles, Arthur Mensch,
Chris Bamford, Devendra Singh Chaplot, Diego de las Casas,
Florian Bressand, Gianna Lengyel, Guillaume Lample, Lu-
cile Saulnier, Lélio Renard Lavaud, Marie-Anne Lachaux,
Pierre Stock, Teven Le Scao, Thibaut Lavril, Thomas Wang,
Timothée Lacroix, and William El Sayed. Mistral 7b, 2023.
4, S7
[27] Mingyu Jin, Kai Mei, Wujiang Xu, Mingjie Sun, Ruixiang
Tang, Mengnan Du, Zirui Liu, and Yongfeng Zhang. Massive
values in self-attention modules are the key to contextual
knowledge understanding.arXiv preprint arXiv:2502.01563,
2025. S3, S33
[28] Vladimir Karpukhin, Barlas Oguz, Sewon Min, Patrick Lewis,
Ledell Wu, Sergey Edunov, Danqi Chen, and Wen-tau Yih.
Dense passage retrieval for open-domain question answering.
InProceedings of the 2020 conference on empirical methods
in natural language processing (EMNLP), pages 6769–6781,
2020. S3
[29] Junhyuck Kim, Jongho Park, Jaewoong Cho, and Dimitris
Papailiopoulos. Lexico: Extreme kv cache compression via
sparse coding over universal dictionaries.arXiv preprint
arXiv:2412.08890, 2024. S3
[30] Jang-Hyun Kim, Jinuk Kim, Sangwoo Kwon, Jae W Lee,
Sangdoo Yun, and Hyun Oh Song. Kvzip: Query-agnostic kv
cache compression with context reconstruction.Advances in
Neural Information Processing Systems, 38:167563–167591,
2026. 1, 2, 5, S3, S5
[31] Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni,
Vladimir Karpukhin, Naman Goyal, Heinrich Küttler, Mike
Lewis, Wen-tau Yih, Tim Rocktäschel, et al. Retrieval-
augmented generation for knowledge-intensive nlp tasks.Ad-
vances in neural information processing systems, 33:9459–
9474, 2020. 2, 5, S3
[32] Chaofan Li, Zheng Liu, Shitao Xiao, and Yingxia Shao. Mak-
ing large language models a better foundation for dense re-
trieval.arXiv preprint arXiv:2312.15503, 3, 2023. 2, 5, S3,
S5[33] Yuhong Li, Yingbing Huang, Bowen Yang, Bharat Venkitesh,
Acyr Locatelli, Hanchen Ye, Tianle Cai, Patrick Lewis, and
Deming Chen. Snapkv: Llm knows what you are looking for
before generation.Advances in Neural Information Process-
ing Systems, 37:22947–22970, 2024. 1, 2, 5, S3, S5
[34] Yucheng Li, Huiqiang Jiang, Qianhui Wu, Xufang Luo, Surin
Ahn, Chengruidong Zhang, Amir Abdi, Dongsheng Li, Jian-
feng Gao, Yuqing Yang, et al. Scbench: A kv cache-centric
analysis of long-context methods. InInternational Confer-
ence on Learning Representations, pages 66063–66093, 2025.
1, S3
[35] Manlai Liang, Mandi Liu, Jiangzhou Ji, Huaijun Li, Haobo
Yang, Yaohan He, and Jinlong Li. Ilre: Intermediate layer
retrieval for context compression in causal language models.
arXiv preprint arXiv:2508.17892, 2025. 1, 3, 5, S1, S6
[36] Xiaolin Lin, Jingcun Wang, Olga Kondrateva, Yiyu Shi, Bing
Li, and Grace Li Zhang. Compresskv: Semantic retrieval
heads know what tokens are not important before generation.
arXiv preprint arXiv:2508.02401, 2025. S2
[37] Di Liu, Meng Chen, Baotong Lu, Huiqiang Jiang, Zhenhua
Han, Qianxi Zhang, Qi Chen, Chengruidong Zhang, Bailu
Ding, Kai Zhang, et al. Retrievalattention: Accelerating long-
context llm inference via vector retrieval.Advances in Neural
Information Processing Systems, 38:54358–54385, 2026. 1,
2, S3
[38] Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen Zhong,
Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, and Xia
Hu. Kivi: A tuning-free asymmetric 2bit quantization for kv
cache.arXiv preprint arXiv:2402.02750, 2024. S3
[39] Yi Lu, Xin Zhou, Wei He, Jun Zhao, Tao Ji, Tao Gui, Qi
Zhang, and Xuan-Jing Huang. Longheads: Multi-head atten-
tion is secretly a long context processor. InFindings of the
Association for Computational Linguistics: EMNLP 2024,
pages 7136–7148, 2024. S2
[40] Qingsen Ma, Dianyun Wang, Yaoye Wang, Lechen Ning, Su-
jie Zhu, Xiaohang Zhang, Jiaming Lyu, Linhao Ren, Zhenbo
Xu, and Zhaofeng He. S3-attention: Attention-aligned en-
dogenous retrieval for memory-bounded long-context infer-
ence.arXiv preprint arXiv:2601.17702, 2026. 1, 3, 5, 6, S1,
S2, S5, S43
[41] Stephen Merity, Caiming Xiong, James Bradbury, and
Richard Socher. Pointer sentinel mixture models.arXiv
preprint arXiv:1609.07843, 2016. 4, S6, S7, S43
[42] Ali Modarressi, Hanieh Deilamsalehy, Franck Dernoncourt,
Trung Bui, Ryan A Rossi, Seunghyun Yoon, and Hinrich
Schütze. Nolima: Long-context evaluation beyond literal
matching.arXiv preprint arXiv:2502.05167, 2025. 5, S3, S4
[43] Amirkeivan Mohtashami and Martin Jaggi. Landmark atten-
tion: Random-access infinite context length for transformers.
arXiv preprint arXiv:2305.16300, 2023. S2
[44] Multi-Linguality Multi-Functionality Multi-Granularity. M3-
embedding: Multi-linguality, multi-functionality, multi-
granularity text embeddings through self-knowledge distil-
lation.arXiv preprint arXiv:2402.03216, 2024. 1, 2, 5, S3,
S5
[45] Tsendsuren Munkhdalai, Manaal Faruqui, and Siddharth
Gopal. Leave no context behind: Efficient infinite con-
10

text transformers with infini-attention.arXiv preprint
arXiv:2404.07143, 2024. 2, S1, S2
[46] Piotr Nawrot, Jianing Li, Renjie Huang, Sebastian Ruder,
Kelly Marchisio, and Edoardo Maria Ponti. The sparse fron-
tier: Sparse attention trade-offs in transformer llms. InFind-
ings of the Association for Computational Linguistics: ACL
2026, pages 38667–38701, 2026. S3
[47] Catherine Olsson, Nelson Elhage, Neel Nanda, Nicholas
Joseph, Nova DasSarma, Tom Henighan, Ben Mann, Amanda
Askell, Yuntao Bai, Anna Chen, et al. In-context learning and
induction heads.arXiv preprint arXiv:2209.11895, 2022. 8,
S39
[48] Bowen Peng, Jeffrey Quesnelle, Honglu Fan, and Enrico
Shippole. Yarn: Efficient context window extension of large
language models. InInternational Conference on Learning
Representations, pages 31932–31951, 2024. 4, S7
[49] Qwen, An Yang, Baosong Yang, Beichen Zhang, Binyuan
Hui, Bo Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu,
Fei Huang, Haoran Wei, Huan Lin, Jian Yang, Jianhong Tu,
Jianwei Zhang, Jianxin Yang, Jiaxi Yang, Jingren Zhou, Jun-
yang Lin, Kai Dang, Keming Lu, Keqin Bao, Kexin Yang, Le
Yu, Mei Li, Mingfeng Xue, Pei Zhang, Qin Zhu, Rui Men,
Runji Lin, Tianhao Li, Tianyi Tang, Tingyu Xia, Xingzhang
Ren, Xuancheng Ren, Yang Fan, Yang Su, Yichang Zhang,
Yu Wan, Yuqiong Liu, Zeyu Cui, Zhenru Zhang, and Zihan
Qiu. Qwen2.5 technical report, 2025. 4, S7
[50] Pranav Rajpurkar, Jian Zhang, Konstantin Lopyrev, and Percy
Liang. Squad: 100,000+ questions for machine compre-
hension of text. InProceedings of the 2016 conference on
empirical methods in natural language processing, pages
2383–2392, 2016. 5, S3
[51] Stephen Robertson and Hugo Zaragoza. The probabilistic
relevance framework: Bm25 and beyond.Foundations and
trends® in information retrieval, 4(1-2):1–174, 2009. 1, 2, 4,
5, S3, S5
[52] Zhenmei Shi, Yifei Ming, Xuan-Phi Nguyen, Yingyu Liang,
and Shafiq Joty. Discovering the gems in early layers: Accel-
erating long-context llms with 1000x input token reduction.
InFindings of the Association for Computational Linguistics:
ACL 2026, pages 13839–13857, 2026. 1, 3, S1, S2, S34, S45
[53] Prajwal Singhania, Siddharth Singh, Shwai He, Soheil Feizi,
and Abhinav Bhatele. Loki: Low-rank keys for efficient
sparse attention.Advances in Neural Information Processing
Systems, 37:16692–16723, 2024. S3
[54] Yun Joon Soh, Hanxian Huang, Yuandong Tian, and Jishen
Zhao. You only use reactive attention slice when retrieving
from long context. InFindings of the Association for Com-
putational Linguistics: EMNLP 2025, pages 20665–20686,
2025. 1, 3, S1
[55] Yun Joon Soh, Hanxian Huang, Yuandong Tian, and Jishen
Zhao. You only use reactive attention slice when retriev-
ing from long context. InEMNLP (Findings), pages 20665–
20686, 2025. 1, 2, 3, 5, S1, S6, S37
[56] Hanshi Sun, Li-Wen Chang, Wenlei Bao, Size Zheng, Ningxin
Zheng, Xin Liu, Harry Dong, Yuejie Chi, and Beidi Chen.
Shadowkv: Kv cache in shadows for high-throughput long-
context llm inference.arXiv preprint arXiv:2410.21465, 2024.
1, 2, S3, S5[57] Mingjie Sun, Xinlei Chen, J Zico Kolter, and Zhuang Liu.
Massive activations in large language models.arXiv preprint
arXiv:2402.17762, 2024. S3
[58] Hanlin Tang, Yang Lin, Jing Lin, Qingsen Han, Danning Ke,
Shikuan Hong, Yiwu Yao, and Gongyi Wang. Razorattention:
Efficient kv cache compression through retrieval heads. In
International Conference on Learning Representations, pages
16632–16646, 2025. 2, 3, S2
[59] Jiaming Tang, Yilong Zhao, Kan Zhu, Guangxuan Xiao,
Baris Kasikci, and Song Han. Quest: Query-aware spar-
sity for efficient long-context llm inference.arXiv preprint
arXiv:2406.10774, 2024. 1, 2, S3
[60] Linh Tran, Yulong Li, Radu Florian, and Wei Sun. Contrastive
retrieval heads improve attention-based re-ranking.arXiv
preprint arXiv:2510.02219, 2025. 3, S2
[61] Di Wu, Hongwei Wang, Wenhao Yu, Yuwei Zhang, Kai-Wei
Chang, and Dong Yu. Longmemeval: Benchmarking chat
assistants on long-term interactive memory.arXiv preprint
arXiv:2410.10813, 2024. 1, 5, S4
[62] Wei Wu, Zhuoshi Pan, Kun Fu, Chao Wang, Liyi Chen,
Yunchu Bai, Tianfu Wang, Zheng Wang, and Hui Xiong. To-
kenselect: Efficient long-context inference and length extrap-
olation for llms via dynamic token-level kv cache selection.
InProceedings of the 2025 Conference on Empirical Methods
in Natural Language Processing, pages 21275–21292, 2025.
4, S2, S33, S34
[63] Wenhao Wu, Yizhong Wang, Guangxuan Xiao, Hao Peng,
and Yao Fu. Retrieval head mechanistically explains long-
context factuality. InInternational Conference on Learning
Representations, pages 62143–62156, 2025. 1, 3, S2
[64] Yuhuai Wu, Markus N Rabe, DeLesley Hutchins, and Chris-
tian Szegedy. Memorizing transformers.arXiv preprint
arXiv:2203.08913, 2022. S2
[65] Chaojun Xiao, Pengle Zhang, Xu Han, Guangxuan Xiao,
Yankai Lin, Zhengyan Zhang, Zhiyuan Liu, and Maosong
Sun. Infllm: Training-free long-context extrapolation for
llms with an efficient context memory.Advances in neural
information processing systems, 37:119638–119661, 2024. 1,
2, S2, S5
[66] Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han,
and Mike Lewis. Efficient streaming language models with
attention sinks. InInternational Conference on Learning
Representations, pages 21875–21895, 2024. 1, 2, 4, 5, S3, S5
[67] Guangxuan Xiao, Jiaming Tang, Jingwei Zuo, Junxian Guo,
Shang Yang, Haotian Tang, Yao Fu, and Song Han. Duoatten-
tion: Efficient long-context llm inference with retrieval and
streaming heads. InInternational Conference on Learning
Representations, pages 37228–37253, 2025. 2, S2
[68] Shitao Xiao, Zheng Liu, Peitian Zhang, Niklas Muennighoff,
Defu Lian, and Jian-Yun Nie. C-pack: Packed resources
for general chinese embeddings. InProceedings of the 47th
international ACM SIGIR conference on research and devel-
opment in information retrieval, pages 641–649, 2024. 1, 2,
5, S3, S5
[69] An Yang, Baosong Yang, Binyuan Hui, Bo Zheng, Bowen Yu,
Chang Zhou, Chengpeng Li, Chengyuan Li, Dayiheng Liu,
Fei Huang, Guanting Dong, Haoran Wei, Huan Lin, Jialong
11

Tang, Jialin Wang, Jian Yang, Jianhong Tu, Jianwei Zhang,
Jianxin Ma, Jianxin Yang, Jin Xu, Jingren Zhou, Jinze Bai,
Jinzheng He, Junyang Lin, Kai Dang, Keming Lu, Keqin
Chen, Kexin Yang, Mei Li, Mingfeng Xue, Na Ni, Pei Zhang,
Peng Wang, Ru Peng, Rui Men, Ruize Gao, Runji Lin, Shi-
jie Wang, Shuai Bai, Sinan Tan, Tianhang Zhu, Tianhao Li,
Tianyu Liu, Wenbin Ge, Xiaodong Deng, Xiaohuan Zhou,
Xingzhang Ren, Xinyu Zhang, Xipin Wei, Xuancheng Ren,
Xuejing Liu, Yang Fan, Yang Yao, Yichang Zhang, Yu Wan,
Yunfei Chu, Yuqiong Liu, Zeyu Cui, Zhenru Zhang, Zhifang
Guo, and Zhihao Fan. Qwen2 technical report, 2024. 4, S7
[70] Xinyu Yang, Tianqi Chen, and Beidi Chen. Ape: Faster and
longer context-augmented generation via adaptive parallel
encoding. InInternational Conference on Learning Repre-
sentations, pages 82887–82907, 2025. 4, S3, S33
[71] Zhilin Yang, Peng Qi, Saizheng Zhang, Yoshua Bengio,
William Cohen, Ruslan Salakhutdinov, and Christopher D
Manning. Hotpotqa: A dataset for diverse, explainable multi-
hop question answering. InProceedings of the 2018 confer-
ence on empirical methods in natural language processing,
pages 2369–2380, 2018. 5, S3
[72] Xiaoju Ye, Zhichun Wang, and Jingyuan Wang. Infinite
retrieval: Attention enhanced llms in long-context processing.
arXiv preprint arXiv:2502.12962, 2025. 1, 3, S2
[73] Tan Yu, Anbang Xu, and Rama Akkiraju. In defense of rag
in the era of long-context language models.arXiv preprint
arXiv:2409.01666, 2024. S3
[74] Hailin Zhang, Xiaodong Ji, Yilin Chen, Fangcheng Fu, Xu-
peng Miao, Xiaonan Nie, Weipeng Chen, and Bin Cui. Pq-
cache: Product quantization-based kvcache for long context
llm inference.Proceedings of the ACM on Management of
Data, 3(3):1–30, 2025. 1, 2, S3
[75] Wuwei Zhang, Fangcong Yin, Howard Yen, Danqi Chen, and
Xi Ye. Query-focused retrieval heads improve long-context
reasoning and re-ranking. InProceedings of the 2025 Confer-
ence on Empirical Methods in Natural Language Processing,
pages 23802–23816, 2025. 1, 3, S1, S2, S9
[76] Xinrong Zhang, Yingfa Chen, Shengding Hu, Zihang Xu,
Junhao Chen, Moo Khai Hao, Xu Han, Zhen Leng Thai,
Shuo Wang, Zhiyuan Liu, et al. ∞Bench: Extending long
context evaluation beyond 100k tokens.arXiv preprint
arXiv:2402.13718, 2024. 5, S5
[77] Zhenyu Zhang, Ying Sheng, Tianyi Zhou, Tianlong Chen,
Lianmin Zheng, Ruisi Cai, Zhao Song, Yuandong Tian,
Christopher Ré, Clark Barrett, et al. H2o: Heavy-hitter
oracle for efficient generative inference of large language
models.Advances in neural information processing systems,
36:34661–34710, 2023. 1, 2, S3
[78] Xinyu Zhao, Fangcong Yin, and Greg Durrett. Understanding
synthetic context extension via retrieval heads.arXiv preprint
arXiv:2410.22316, 2024. 3, S2
12

HeadMem: Turning an LLM’s Retrieval Heads into a Compact Memory for Later
Question
Supplementary Material
A. Extended related work
This appendix expands Section 2. Table S1 compares the methods closest to HeadMem on the properties that define its regime.
Table S1.Methods closest to HeadMem.Before Qmeans that the method builds an index or state of the context before the question. A ◦
marks a stored state that is question-independent by construction. The paper of that method neither reuses nor evaluates this state across
questions. Qalonemeans that the question is encoded without the context.Head attn.means that relevance is the attention of detected
retrieval heads.State per contextis what a later question needs kept to avoid a new pass of the LLM over the context.Frozenmeans that no
parameter of the LLM is trained.
Method BeforeQ Qalone Head attn. State per context Frozen
YOURA [54]✓× ×full KV cache (all layers and heads)✓
REFORM [55]◦ × × normalized states of 4 selected heads and the recurrently
compressed KV cache, or a new pass per question✓
ILRe [35]◦ × × key cache of layer 3, or a chunked prefill to layer 3 per
question✓
GemFilter [52]× × × none: an early-layer pass over context and question per
question✓
QRHead [75]× ×✓none: passages and question are read together✓
MRAG [4]✓ ✓×per-head chunk vectors of a separate embedding model✓
S3-Attention [40]✓ ✓× inverted index of SAE feature ids of head-averaged keys
at four layers✓
Infini-attention [45]◦ × × compressive memory per head, learned by continual pre-
training×
HeadMem✓ ✓ ✓ PQ-32 codes of the detected heads’ pre-RoPE keys (448 B
per token for Llama-3.1-8B)✓
Attention-based retrievers over a preprocessed context.YOURA [ 54] computes context-only attention once. It amortizes
this preprocessing over the requests that share the context. Each question is appended to the cached context. Sentences are
scored by the ratio of the question’s attention to the context-only attention, averaged over all heads and aggregated over the
sentence. The best sentences are re-read in their original order under a token budget. Contexts longer than the window are
split into window-sized pieces. Every question therefore passes through all layers over the retained KV cache (128 KiB per
token for Llama-3.1-8B). REFORM [ 55] encodes the context in a recurrent chunked pass that carries an H2O-compressed KV
cache. It stores normalized query, key or value states (mostly value states) of four heads selected on synthetic retrieval tasks. It
gathers tokens by cosine similarity to the question’s states, with max-pooling over a 129-token window. It keeps the first and
last tokens and recomputes the gathered tokens with the full model. It reaches 1M tokens and fuses its scores with a dense
retriever. REFORM forwards its question on top of the carried compressed cache. A later question therefore needs that cache
or a new pass over the context. In REFORM’s in-context study, query–key products ranked tokens worse than cosine similarity
of value states. ILRe [ 35] prefills the context in chunks up to an early layer (layer 3 for Llama-3.1-8B). It keeps a sink and a
sliding window below that layer and the full key cache at it. It scores tokens by the maximum softmax attention over heads
and question tokens, with multi-kernel pooling. Section 4.1 compares HeadMem with ports of the REFORM and ILRe scoring
and storage into its query-agnostic pipeline (Appendix B.8). The ports share the index build, bare-question forward, selector,
budget and prompt of HeadMem. They are not the original systems, which compute the question with the context. REFORM
also re-reads 8k–16k tokens.
Retrievers that read the question alone.MRAG [ 4] indexes each chunk offline with a separate, contrastively trained
embedding model. It uses the last-token outputs of every attention head in the last layer of that model. It embeds the question
alone in the same way and retrieves chunks per head space with importance weights. MRAG shares the decoupled question
and the offline index, but it ranks chunk-level vectors of another model by vector similarity. HeadMem scores every context
S1

position with the attention of the model that answers. S3-Attention [ 40] is the closest endogenous index. It forwards the
context in independent chunks. It encodes head-averaged keys of all heads at four fixed layers into Top- kSAE feature ids [ 14]
and stores them in an inverted index. It then discards the KV cache. It forwards the question alone through the same SAEs
and scores positions by IDF-weighted co-activation of question and context features. It selects spans around smoothed score
peaks and takes the union of these spans with BM25 and lead and tail tokens. S3-Attention argued that attention weights
cannot serve as the relevance signal directly. It was evaluated on LongBench with one question per context, within the model’s
window. HeadMem keeps the query-agnostic regime, the bare-question forward, the chunk-local build without a KV cache,
span selection and BM25 fusion. It changes five things. The first is the relevance function. HeadMem uses each detected
head’s softmax over all positions, computed from the stored keys. The second is head selection, which uses the detected heads
instead of an average over all heads. The third is a sink token per chunk and question. The fourth is the role of the codec.
Codes reconstruct keys and are scored against the dense question queries, instead of feature ids matched by equality. The fifth
is score fusion with a fixed weight instead of a union of index sets. Section 4.4 reproduces the S3-Attention index and locates
its failure in the aggregation over all heads. On the detected heads, binary feature ids keep the signal. IDF weighting (at 128k),
dropping frequent features and a pruned inverted-index lookup each remove most of it (Appendix X).
In-context selectors and re-rankers.QRHead [ 75] detects a small set of query-focused heads from a few labelled examples.
It re-ranks passages by their attention mass with null-query calibration. ICR [ 6] sums attention over all layers and heads
and subtracts the attention of a content-free query. CoRe [ 60] selects fewer than 1% of the heads by a contrastive score.
GemFilter [ 52] runs the first layers over context and question. It keeps the tokens with the largest raw logits of the last prompt
token, summed over the heads of one early layer (layer 13 for Llama-3.1-8B). InfiniRetri [ 72] processes chunks with the
question appended and carries forward the sentences the question attends to. AttentionRetriever [ 12] scores the sentences
of a long document by head-averaged attention of a small LLM that reads document and query. It combines this score with
dense similarity and entity expansion. TokenSelect [ 62] normalizes query–key scores per head with a softmax before the
heads vote on the tokens kept at each decoding step. LongHeads [39] lets each head attend to its own chunks, scored against
attention-pooled chunk representations. All of them read the question in the context. HeadMem detects heads with a criterion
close to QRHead’s, namely the softmax mass that question tokens put on answer tokens. Unlike QRHead, it computes the keys
before any question and reads the question alone. Appendix Y compares the two settings.
Retrieval heads and head-level KV .Retrieval heads are a sparse set of heads that copy evidence out of long contexts.
They are universal across model families and causal for long-context copying [ 63]. Synthetic context extension improves
models through them [ 78]. DuoAttention [ 67] learns which heads keep the full cache. RazorAttention [ 58] keeps the full
cache for echo and induction heads found on repeated random tokens. HeadKV [ 13] allocates per-head budgets by retrieval
and reasoning importance. CompressKV [ 36] lets heads that attend to the answer span during generation choose which tokens
keep their cache at prefill. These methods keep a cache and decide per head how much of it survives. HeadMem keeps no
values. It keeps only the compressed keys of the KV heads that host the detected heads (14 of 256 in Llama-3.1-8B).
Trained and training-free memories.Infini-attention adds a compressive memory to every attention head and learns a per-
head gate that mixes memory and local attention. This design requires continual pre-training [ 45]. Memorizing Transformers
attend over a kNN memory of past keys and values [ 64]. Landmark Attention trains landmark tokens that represent blocks for
retrieval [ 43]. Causal retrieval attention is trained end to end for length generalization [ 23]. Without training, Unlimiformer
retrieves encoder states per cross-attention head from a kNN index [ 3]. InfLLM, also training-free, gives a frozen decoder
block memories, each represented by a few of its keys [ 65]. HeadMem trains nothing in the model. Its only fitted component is
the offline key codec. Detection acts as a hard gate on which heads read the memory. The frozen model re-reads the returned
positions in its prompt.
Relation to Infini-attention.Infini-attention learns, by continual pre-training, a per-head gate A=σ(β h)Amem+ (1−
σ(βh))Adotbetween a compressive memory and local attention [ 45]. HeadMem sets this gate by detection, without gradients.
Only the heads in Hread the memory, which holds per-token key codes of |G|bCbytes. These heads read it with their own
softmax over all Lpositions rather than with linear attention. The frozen model then re-reads the returned positions with all
heads, so no values are stored.
S2

KV-cache offloading, compression and eviction.Offloading and sparse-attention methods keep the full cache in GPU or host
memory. They select tokens or pages of it per query or decoding step. This class includes Quest [ 59], RetrievalAttention [ 37],
ShadowKV [ 56], MagicPIG [ 8] and RetroInfer [ 7]. Squeezed Attention [ 21] clusters the keys of a fixed context offline and
compares the queries of the appended user input with the centroids. Loki [ 53] scores keys in a low-rank principal-component
space at each decoding step. PQCache product-quantizes the keys of every head and scores them with decode-step queries to
fetch tokens from an offloaded cache [ 74]. It is the closest use of the product-quantization codec [ 11,25] that HeadMem takes
as its default. Compression quantizes the cache [ 20,38] or codes it with a sparse dictionary [ 29]. Eviction keeps a subset of
entries chosen at compression time [ 5,9,33,66,77]. KVzip chooses the subset without a question, by how well the kept cache
reconstructs the context [30]. SCBench evaluates several requests over one shared context [34], the setting that RULER-MQ
also uses. A study of training-free sparse attention finds that selection during decoding tolerates more sparsity than selection
during prefilling [ 46]. HeadMem stores no values and no keys of other heads. It keeps every position reachable through a
448 B per token PQ-32 index for Llama-3.1-8B (the KV cache takes 128 KiB per token). It selects once per question rather
than at every decoding step.
Text retrieval and long-context RAG.Retrieval-augmented generation [ 31] ranks passages with BM25 [ 51], dense
encoders [ 28,68], multi-vector models [ 44] or rerankers [ 32], all separate from the model that answers. OP-RAG [ 73] keeps
retrieved 128-token chunks in document order. With 16k–48k retrieved tokens, it reads InfiniteBench books better than the full
context does. On the same book QA tasks, dense retrieval scores highest among the retrieval methods of Appendix P. When
question and evidence share no literal words, long-context models themselves degrade [ 42]. Section 4.2 evaluates HeadMem
in this setting.
Attention sinks, massive activations and sparse codes.Independent chunk encoding makes each chunk’s first token an
attention sink [ 16,66,70]. Massive activations and fixed outlier channels in queries and pre-RoPE keys are shared across
tokens. They add a large content-independent term to raw query–key logits [ 2,20,27,57]. HeadMem prepends a sink token
to every chunk and to the question and drops its key. It normalizes each head with a softmax over all positions before the
heads are summed. Section 4.4 measures both steps. Top- ksparse autoencoders [ 14] give sparse codes of activations whose
features are often read as interpretable [ 24]. In HeadMem, the SAE is one interchangeable key codec. Its features reproduce
the match (Section 4.4 and Appendix X), and residual-stream SAEs [ 17] link the layer-2 match to features of the matched
token (Appendix U).
B. Full protocol
This appendix records what was run. Every HeadMem setting was fixed on Llama-3.1-8B-Instruct development episodes or on
the detection split. Each setting was then reused unchanged for every model and benchmark. Test episodes, the LongBench
test split, NoLiMa and InfiniteBench informed no choice.
B.1. Runs
All results come from one run of the final code on H200 NVL GPUs (141 GB), with torch 2.8.0 and transformers 4.56.2.
Result rows are put into one canonical order before any statistic is computed, so no bootstrap depends on the order in which
jobs finished. The head rankings are fixed inputs (Appendix F). Detection repeated in this run returns the same top-16 heads
for all four models and the same two heads for HeadMem-2. The PQ-32 codebooks and the SAEs are trained in the same run
with the recipes of Appendices E and X.
B.2. Multi-question contexts in RULER-MQ
Episodes.Five task families are generated with the templates of RULER [ 22]. They are multi-key NIAH, multi-value NIAH,
variable tracking, SQuAD QA [ 50] and HotpotQA QA [ 71]. An episode is one long context with Q= 8 independent questions.
The context holds the evidence of all eight. Retrieval methods answer every question from the same index. KV methods
answer every question from the same cache, compressed before the questions. There is no dialogue history, so the order of the
questions does not matter.
Splits.Test episodes use seed 0. At 32k, 64k and 128k tokens, the test split has 10 episodes per family and length for
Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct. This gives 10×8 = 80 questions per family cell and 80×5 = 400 per
length. Mistral-7B-Instruct-v0.3 and Qwen2-7B-Instruct have 6 episodes per family and length (240 questions per length). At
S3

256k, 512k and 1M tokens, the test split has 3 episodes per family and length, for Llama-3.1-8B-Instruct only. This gives
24 questions per cell and 120 per length. The reading-budget and chunk-size sweeps and the detection-robustness runs use
test episodes 1–6 of Llama-3.1-8B-Instruct (240 questions per length). Their numbers are never mixed with the 10-episode
tables. HeadMem-2 and S3-Hybrid run all 10 episodes. On Qwen2.5-7B-Instruct, every method, including FullKV and the
presses, ran all 10 episodes per family and length. Development episodes use a separate seed (1). They have 2 episodes per
family and length at 32k and 128k, which gives 16 questions per family cell and 80 per length. They fixed every design choice
of HeadMem (Appendix T). The detection split uses seed 11 at 16k tokens. It has 2 episodes ×8 questions ×5 families
= 80 questions (Appendix F). QA items of the test episodes come from the test partitions. QA items of the detection and
development episodes come from the dev partitions of SQuAD and HotpotQA. An item is in the dev partition iff the SHA-1 of
its key is0 mod 4.
Metrics.The task score is RULER’s string-match metric ( ×100 ). It uses all-match for the NIAH families and variable
tracking and part-match for the QA families. Answer presence is 1 if the reference answer string occurs in the tokens selected
for that question and 0 otherwise. The development tables report its mean per family cell. The test tables report its macro
mean over families (“macro presence”). Presence is undefined for KV methods, which select no tokens.
B.3. LongBench QA
We use six QA tasks of LongBench v1 [ 1]. They are NarrativeQA, Qasper, MultiFieldQA-en, HotpotQA, 2WikiMQA and
MuSiQue. We use the official prompts, the official maximum generation lengths ( dataset2maxlen ) and the official F1
metric ( ×100 ). Inputs longer than the model’s window minus 512 tokens are truncated in the middle. Each task is split into a
test part of 80% and a development part of 20%. The six test parts together hold 920 examples for each model (NarrativeQA
160, Qasper 160, MultiFieldQA-en 120, HotpotQA 160, 2WikiMQA 160, MuSiQue 160). The development part is used to
tune the weights of the three text fusions (Appendix B.7). Every retrieval method reads B= 2,048 context tokens inside the
official prompt. FullKV reads the whole middle-truncated context.
B.4. NoLiMa
NoLiMa [ 42] pairs each question with a needle that answers it only through a latent association. Question and needle have
minimal lexical overlap. We use its needle set of 58 (entry, test, question-type) pairs at five needle depths (0.1, 0.3, 0.5, 0.7 and
0.9 of the haystack). This gives 290 samples per length at 8k, 32k and 128k tokens, on Llama-3.1-8B-Instruct. Each pair uses
one of the shuffled haystack books ( rand_shuffle , with book index =pair index mod 5). The 128k haystack concatenates
two books. Prompts are the official ones with the system prompt “You are a helpful assistant”. The model generates up to 192
tokens. A sample scores 100 if the prediction contains the character name of the needle. Retrieval methods index the haystack
with the needle inserted, read the question alone and re-read B=2,048 selected tokens. Needle presence is 1 if the needle
sentence lies inside the selection. FullKV reads the whole haystack at 8k and 32k. At 128k, the haystack and prompt exceed
the 128k window. FullKV therefore reads the haystack middle-truncated to the window, which keeps the needle in 0.800 of
the samples. The methods are FullKV , BM25 (same selector), dense RAG with reranker, HeadMem and HeadMem+BM25
(BM25 weight 0.5), and HeadMem-2 with and without BM25.
B.5. LongMemEval-S
LongMemEval-S [ 61] (cleaned release, 500 questions) gives each question its own chat history. Each history has about
48 timestamped user–assistant sessions and about 105k Llama-3.1 tokens (99k–107k). The evidence turns are annotated
(has_answer ) and the answer sessions are listed. The question types are single-session user, assistant and preference
questions, multi-session reasoning, knowledge updates and temporal reasoning. The set contains 30 abstention questions
(identifier ending in _abs ). The history is rendered as text. Every session gets a header “ ### Sessioni(date:
...) ” followed by its turns as “ role: content ”. Every retrieval method selects B=2,048 history tokens for the
question. BM25, HeadMem, HeadMem-2 and HeadMem+BM25 (Eq. (4)) select them through the selector of Section 3.4.
Dense RAG + reranker selects them by chunk filling (Appendix B.7). The model reads the selected tokens in LongMemEval’s
reading prompt (“I will give you several history chats between you and a user. . . ”). The prompt ends with the current date and
the question. FullKV reads the whole history, which fits Llama-3.1-8B’s window. Answers are greedy, with at most 64 new
tokens. The metrics need no LLM judge.Evidence-turn recallis the fraction of a question’s evidence turns with at least half of
their tokens selected. It is averaged over the 479 questions with annotated evidence turns.Answer containmentis 1 when
the normalized gold answer occurs in the prediction, as in RULER’s string match. It is defined for the 470 non-abstention
questions. HeadMem and HeadMem-2 build their index once per history, as for every other benchmark.
S4

B.6. InfiniteBench
InfiniteBench [ 76] En.QA (351 questions, token F1) and En.MC (229 questions, option match) ask questions about 86 whole
books. The books have a median length of 155,656 and a maximum length of 744,421 Llama-3.1-8B tokens. We use the
official GPT-4-style templates inside the Llama chat template, 40 new tokens and the official metrics. Retrieval methods
(BM25, dense RAG with reranker, HeadMem, HeadMem+BM25) index the whole book and re-read B=2,048 orB=8,192
selected tokens. For En.MC, their retrieval query is the question together with its options. FullKV middle-truncates the book
to 130,560 tokens and reads all of them.
B.7. Baselines
All retrieval baselines receive the same budget B= 2,048 , the same task prompt and the same question. Unless stated
otherwise, they share the selector of Section 3.4.
Text retrievers.BM25 (same selector)runs BM25 [ 51] over 128-token chunks. Each chunk’s score is broadcast to its tokens.
The HeadMem selector then selects from these token scores. BM25 uses k1= 0.9 ,b= 0.4 and word tokens with Lucene stop
words.BM25, chunk fillingfirst takes the same 128 lead and 128 tail tokens. Then 128-token chunks in BM25 order fill the
budget, and the last chunk is truncated at min(B, L) .Dense RAG + rerankerruns bge-small-en-v1.5 [ 68] over 256-token
chunks. The top 100 chunks are re-scored by bge-reranker-v2-m3 [ 32,44], and chunk filling proceeds as above.Fusionsfuse
BM25 with one of three scores. Score (i) is the bge-small-en-v1.5 question–chunk cosine, broadcast to tokens. Score (ii) is a
token-level lexical density, the idf-weighted match of each context token against the question terms. Score (iii) is BGE-M3
ColBERT MaxSim [ 44], the maximum cosine of each context token over the question’s token vectors. Token-level scores
are smoothed with the kernel of the HeadMem selector. The BM25 score and the other score are min–max normalized per
example and mixed with a BM25 weight tuned on development data. The HeadMem selector then selects from the mixed
score. On LongBench, the BM25 weights are 0.3 (dense), 0.3 (lexical density) and 0.9 (BGE-M3), tuned on the LongBench
development split. On RULER-MQ, they are 0.4, 0.8 and 0.9, tuned on the RULER-MQ development split. Mistral-7B and
Qwen2-7B reuse the Llama weights. NoLiMa and InfiniteBench use no fusion baseline. Fusion (i) scores 128-token chunks.
S3-Attention-style index.Our implementation of an index in the style of S3-Attention [ 40] uses a Top- kSAE ( k= 128 ). It
codes the head-averaged pre-RoPE keys of all heads at layers 0, 12, 16 and 29 of Llama-3.1-8B-Instruct (layers 0, 6, 19 and 26
for Qwen2.5-7B). It stores the feature ids in an inverted index. It scores positions by IDF-weighted feature matches with the
codes of the question, which is forwarded alone. Chunks and question are forwarded without a sink token.S3-Attention-style
indexuses this score with the HeadMem selector. Its fusion with BM25 uses a BM25 weight chosen on development data, 0.7
on LongBench and 1.0 on RULER-MQ. On RULER-MQ, the development selection put all weight on BM25. The fused rows
on RULER-MQ therefore equal BM25 under the same selector (Tables S7 and S8). The variants restricted to the three deeper
layers or to layer 0 are fused with BM25 at the same weight. They ran 6 test episodes per family at 32k–128k on Llama and at
32k on Qwen2.5.
S3-Hybrid.S3-Hybrid is the original hybrid design of S3-Attention [ 40] (its Eq. 8). The S3-Attention index above selects
positions with half the budget, B/2 = 1,024 tokens, through the HeadMem selector. These positions are united with 128-token
BM25 chunks in BM25 order until the union holds min(B, L) tokens. The union is read in original order. S3-Hybrid uses the
same index, question forward, BM25 statistics, prompt and budget as the other rows. It runs on all 10 Llama RULER-MQ
test episodes per family and length. Its contrasts form their own Holm family (Appendix I.1), so the families of Table 1 are
unchanged.
KV-cache methods.We run FullKV , StreamingLLM [ 66], SnapKV [ 33], PyramidKV [ 5] and KVzip [ 30], all from kvpress
0.5.5 [ 10]. In RULER-MQ, each press compresses the cache of the context once, to a budget of 2,048 entries. This compression
happens while the context is prefilled without any question. Every question is then answered from that compressed cache. Press
settings are the kvpress defaults. StreamingLLM keeps 4 sink tokens. SnapKV and PyramidKV use a 64-token observation
window and pooling kernel 5 (PyramidKV β= 20 ). KVzip uses 4 sink tokens, chunk size 2,048 and no layer-wise budget.
FullKV keeps the full cache. On Llama-3.1-8B-Instruct every KV method ran 10 episodes per family at 32k, 64k and 128k. On
Qwen2.5-7B-Instruct every KV method also ran 10 episodes per family at 32k, 64k and 128k. On Mistral-7B and Qwen2-7B,
the presses ran at 32k, inside the window. FullKV also ran at 64k and 128k on these two models, past the window with
extrapolated positions. Offloading methods (InfLLM [65], ShadowKV [56]) were not run.
S5

B.8. REFORM-style and ILRe-style scoring
REFORM [ 55] and ILRe [ 35] retrieve with the answering model’s own attention states. Both, however, compute the question
together with the context. REFORM forwards the question as the last chunk on top of a recurrently carried, compressed KV
cache and re-reads 8k–16k gathered tokens. ILRe prefills the context up to layer 3 and scores tokens with the question’s
attention in that layer. We port their scoring and storage into HeadMem’s query-agnostic pipeline. This lets us compare their
relevance functions with HeadMem’s in the regime of this paper. Both ports use HeadMem’s chunk-local index build, with
chunks of Bc= 4,096 tokens, a sink token and no state across chunks. Both ports forward the question alone and pass their
token scores to the same selector, budgetB= 2,048and prompt. Only what is stored and how a position is scored change.
•REFORM-stylestores the bf16 value states of the KV heads that host the top-4 detected retrieval heads of Llama-3.1-8B-
Instruct. These heads are (2,22), (2,21), (14,31) and (17,23), and they sit in three KV heads. The port stores 768 B per token.
A context position is scored by the cosine similarity of its value state with those of the question tokens. This similarity is
maximized over question tokens and averaged over the three KV heads. The result is then max-pooled over a 129-token
window.
•ILRe-stylestores the bf16 key states of all 8 KV heads of layer 3, at 2,048 B per token. A context position is scored by the
question’s softmax attention probability on it. The score takes the maximum of this probability over the 32 query heads of
layer 3 and the question tokens. On Qwen2.5-7B, both ports keep four KV heads (1,024 B per token). REFORM-style keeps
the values of the KV heads hosting the top-4 detected heads of Qwen2.5-7B. ILRe-style keeps the keys of the four KV heads
of layer 3.
Deviations from the original systems.The ports are not the original systems. (i) The question is forwarded alone, not on
top of REFORM’s compressed context cache or after ILRe’s chunked prefill. (ii) The keys and values come from HeadMem’s
chunk-local build with a sink token. They do not come from REFORM’s recurrent pass with an H2O-compressed cache. They
also do not come from ILRe’s streaming prefill, which keeps a sink and a sliding window below layer 3 and position-encoded
keys at it. (iii) REFORM-style uses the heads detected for HeadMem instead of the heads REFORM selects on its own
synthetic retrieval split. (iv) Both ports re-read B= 2,048 tokens through HeadMem’s selector, instead of REFORM’s 8k–16k
gathered tokens and ILRe’s multi-kernel pooling. REFORM’s 129-token max-pooling is kept. Both ports were run on the
Llama-3.1-8B-Instruct RULER-MQ test set with 10 episodes per family and length (Tables 1 and S7). They were also run on
the development split (Appendix T.1). At 32k, 64k and 128k, HeadMem (448 B per token) exceeds REFORM-style scoring
by 7.40, 9.03 and 7.56 points. At the same lengths, it exceeds ILRe-style scoring by 50.73, 55.88 and 57.81 points. All six
margins have Holmp≤0.0154.
C. Configuration
Table S2 is the single configuration record of every run in the paper.
D. Algorithm
Algorithm S1 gives the complete procedure of Section 3. Phase 1 runs once per context, before any question exists. Phase 2
runs once per question and never forwards the context again.
No forward pass reads more than max(B c+ 1, B+prompt) tokens, so the context length Lis not limited by the model’s
window.
E. Key codecs and memory per token
E.1. Encoding and scoring with SAE-32
SAE-32 uses a per-KV-head Top- ksparse autoencoder [ 14]. It is trained with an MSE loss on about 2.4M sink-prefixed
WikiText-2 keys [ 41] (training details in Appendix X). It writes each key as k= 32 ofD= 8,192 atoms with ids ft,iand
values vt,i. A code takes 128 B per head with int16 ids and fp16 values, or 98 B with uint8 values and an fp16 per-token scale.
S6

Table S2.Configuration of every run.Layers and heads are indexed from 0.
Models Llama-3.1-8B-Instruct [15]: 32 layers, 32 query / 8 KV heads,d= 128, 128k window, KV cache 128 KiB/token; main
model (RULER-MQ 32k–1M, LongBench). Qwen2.5-7B-Instruct [49] with YaRN×4[48]: 28 layers, 28 query / 4 KV
heads, 128k window (RULER-MQ 32k–128k). Mistral-7B-Instruct-v0.3 [26] (32 layers, 32 query / 8 KV heads) and
Qwen2-7B-Instruct [ 69] (28 layers, 28 query / 4 KV heads): 32k windows; RULER-MQ 32k–128k (FullKV and presses at
32k only) and LongBench. All models frozen, bf16, transformers 4.56.2, SDPA attention, greedy decoding, H200 NVL
GPUs (141 GB). Timing runs use a GPU of their own (Appendix Z).
Sink BOS (Llama, Mistral); <|endoftext|> (Qwen2, Qwen2.5). Prepended to every chunk and to every question; its key and
query rows are dropped.
Detection Seed 11, 16k-token contexts, 2 episodes×8 questions×5 families= 80questions; QA items from the dev partitions of
SQuAD and HotpotQA. Scoremqof Eq. (1), macro-averaged over families;H= 16heads kept. Alternative rankings
mlast(last prompt token) andmp(prompt-end tokens) evaluated on development episodes (Section 4.4).
IndexB c= 4,096context tokens plus the sink per forward (B c∈ {1,024,2,048,8,192}in the chunk-size sweep); positions
restart in every chunk; the forward stops after layer ℓmax (Llama: 27; two-head variant: 2). Pre-RoPE keys of the KV heads
inG(Llama: 14 of 256) are coded and stored with the context’s token ids; no values are kept.
Two-head variant The top two detected heads of Llama-3.1-8B-Instruct, (2,22) and (2,21), which share one KV head of layer 2; PQ-32 codes,
32 B per token; everything else as in the default (Appendix H.2).
Codecs Exact: bf16, 256 B per head.int8 / int4 / int2: per-token absmax symmetric quantization with an fp16 scale, 130 / 66 / 34 B
per head.PQ-M: faissProductQuantizer(d= 128,M, 8 bit) [11, 25],MB per head; codebooks per KV head
trained on 204k WikiText-2 keys [41] (400 sink-prefixed 511-token windows);M= 32by default,M∈ {16,32,64}on
development episodes.SAE-k: per-KV-head Top-kSAE [14],D= 8,192latents (expansion 64),k= 32by default,
k∈ {4,8,16,32}on development episodes; about 2.4M WikiText-2 keys from sink-prefixed 511-token windows; 20k
Adam steps, batch 4,096, learning rate10−3, MSE loss; int16 ids and fp16 values (128 B per head fork= 32) or uint8
values with an fp16 per-token scale (98 B per head).Query-aware SAE: same architecture, lossE q
(q⊤(ˆk−k))2
with
the second moment of the retrieval heads’ queries on WikiText-2. Bytes per token follow Eq. (S2).
Scoring Eq.(3): the bare question (no template) after the sink; per-head softmax over all Lpositions with 1/√
d; mean over question
tokens; sum over the 16 heads of H. PQ-32 is scored by asymmetric distance computation (Eq. (2)), SAE-32 by W⊤
decqand
a gather (Eq. (S1)). Null-query calibration (content-free query “N/A”) tested on development episodes, not used.
Selection Box smoothing with kernel 8. The first and lastB/16tokens (128 forB= 2,048) are selected first and charged to the
budget; then spans[c−64, c+ 64)around the highest remaining peakc, with suppression of[c−128, c+ 128); the
remaining budget is filled with the highest-scoring tokens; exactlymin(B, L)tokens. The selected tokens are re-read in
their original order inside the task prompt, followed by the question.
BudgetB= 2,048for every retrieval method on RULER-MQ, LongBench, NoLiMa and InfiniteBench; on InfiniteBench also
B= 8,192 for the retrieval methods; B∈ {512,1,024,2,048,4,096} in the reading-budget sweep (Appendix S). FullKV
reads the whole context (middle-truncated to the window minus 512 tokens on LongBench and to 130,560 tokens on
InfiniteBench).
Fusion HeadMem+BM25: Eq. (4), BM25 over 128-token chunks broadcast to tokens, weight 0.5, fixed (not tuned).
Baselines Appendix B.7; REFORM-style and ILRe-style ports: Appendix B.8.
Statistics Appendix G.
The code, the reconstructed key and the query–key product are
zt= TopKk 
ReLU(W enc(kt−bdec) +b enc)
, ˆkt=W deczt+bdec,
q⊤ˆkt=Xk
i=1vt,i 
W⊤
decq
ft,i+q⊤bdec.(S1)
The last term is constant in tand cancels in the softmax of Eq. (3). Scoring therefore needs one product W⊤
decqper question
token and head and a gather over the stored ids. k= 32 is the smallest k∈ {4,8,16,32} within 0.02 development answer
presence of exact keys at both 32k and 128k (Section 4.4 and Table S39). It costs four times the bytes of PQ-32 (1,792 against
448 B per token). At the size of PQ-32, 448 B per token, SAE codes with k= 8 give 0.746 and 0.606 development answer
presence at 32k and 128k. PQ-32 gives 0.796 and 0.804 at these lengths.
E.2. Memory per token for every codec
Per context token, the index of HeadMem takes
bytes per token=|G| ·b C (S2)
S7

Algorithm S1Query-agnostic index construction of HeadMem, then per-question scoring and re-reading
Input:frozen LLM Φ; retrieval heads Hwith KV heads Gand deepest layer ℓmax; codec C= (enc g,dec g)per KV head; chunk size
Bc; budgetB; contextC= (c 1, . . . , c L); questionsQ 1, . . . , Q m
Phase 1: index (once per context, before any question)
1:Iℓ,g←[ ]for all(ℓ, g)∈ G;T←[ ]
2:foreach chunkcofB cconsecutive tokens ofC, in orderdo
3:{Kℓ,g} ←Φ.FORWARDKEYS([⟨s⟩;c], layers0, . . . , ℓ max)▷pre-RoPE; positions restart
4:for(ℓ, g)∈ Gdo
5:appendenc g(Kℓ,g), sink row dropped, toIℓ,g▷codeszℓ,g
t
6:end for
7:append the token ids ofctoT ▷no values, no KV of earlier chunks
8:end for
Phase 2: per question (the index is reused)
9:fori= 1, . . . , mdo
10:{qℓ,h
j} ←Φ.FORWARDQUERIES([⟨s⟩;Q i], layers0, . . . , ℓ max)▷bare question; sink row dropped
11:s←0∈RL
12:for(ℓ, h)∈ Hdo
13:s←s+1
|Qi|P
jsoftmax t 
qℓ,h⊤
jdecg(h)(zℓ,g(h)
t)/√
d
▷Eq. (3)
14:end for
15:¯s←BOX 8(s); for HeadMem+BM25,¯s←s fuse ▷Eq. (4)
16:S ← S B(¯s)▷lead/tail, spans, fill;|S|= min(B, L)
17:R i←Φ.GENERATE 
PROMPT(T[SORT(S)], Q i)
▷original order
18:end for
19:returnR 1, . . . , R m
plus one token id, where bCis the size of one key code of one KV head (Section 3.3). Table S3 gives the resulting
memory for Llama-3.1-8B ( |G|= 14 ). All memory figures are analytic. The bf16 KV cache of Llama-3.1-8B-Instruct takes
32×8×128×2×2 B = 131,072 B (128 KiB) per token (layers ×KV heads ×d× K and V ×bytes). This gives 16 GiB at
128k ( 217) tokens and 128 GiB at 1M ( 220). KV eviction to B= 2,048 entries keeps 2,048×131,072 B= 256 MiB. Eviction,
however, needs the full cache during prefill and cannot recover dropped tokens. HeadMem stores |G| ·b Cbytes per token with
|G|= 14 . For exact keys, bC= 256 (bf16, 128×2 ). For the scalar quantizers, it is 130 (int8, 128 + 2 for an fp16 scale),
66 (int4, 64 + 2 ) or 34 (int2, 32 + 2 ). For the sparse codes, it is 128 (SAE-32, 32×2 + 32×2 ) or 98 (SAE-32 with uint8
values, 32×2 + 32 + 2 ). For product quantization, it is 16, 32 or 64 (PQ-16, PQ-32 and PQ-64, one byte per sub-vector). The
index therefore takes 3,584, 1,820, 924, 476, 1,792, 1,372, 224, 448 or 896 B per token. The two-head variant stores PQ-32
codes of the single KV head that hosts heads (2,22) and (2,21). This index takes 32 B per token. The REFORM-style and
ILRe-style ports of Section 4.1 store what their scoring reads (Appendix B.8). REFORM-style stores the bf16 value states
of the three KV heads that host the top four detected heads (768 B per token). ILRe-style stores the bf16 keys of all eight
KV heads of layer 3 (2,048 B per token). Dense RAG keeps the smallest index, one 384-dimensional fp32 bge-small vector
per 256-token chunk (6 B per token). It ranks with that encoder and the bge-reranker-v2-m3 cross-encoder, which are held
next to the LLM. HeadMem ranks with the LLM itself. Multiplying by 217and220tokens gives the 128k and 1M columns of
Table S3. Dividing 131,072 by the bytes per token gives the ratios. For PQ-32, the ratio is 292.6× , written 290× in the main
text. Token ids, kept by every retrieval method, are not counted. The index is held in GPU memory and grows linearly with L
(448 MiB at 1M tokens with PQ-32). Appendix Z reports the measured peak GPU memory. With PQ-32, the index takes 384,
448 and 448 B per token for Qwen2.5-7B, Mistral-7B and Qwen2-7B. The 16 retrieval heads of these models sit in 12, 14 and
14 KV heads (Appendix F).
F. Detected heads and detection split
Detection runs once per model on the detection split of Appendix B.2. It computes keys as at index time and takes queries
from the bare question, forwarded alone after the sink (Eq. (1)). For each of the four models, all 80 detection questions have a
located answer in the context. Table S4 lists the 16 heads kept per model.
The Llama heads lie in layers 2–27 and occupy 14 of the model’s 256 KV heads. The top head is layer 2, query head 22.
Only one of the Llama heads, (14,31), is among the five heads that Hong et al. [ 19] select for Llama-3.1-8B-Instruct. That
work selects its heads with a QRHead-style attention-mass score on agent-memory tasks. All five lie in layers 13–14. QRHead
S8

Table S3.Memory per context token to keep every position retrievable(Llama-3.1-8B, analytic). The last column gives the ratio to the
bf16 KV cache. bCis the number of bytes per KV head and token. HeadMem stores keys of the 14 KV heads that host the 16 retrieval heads.
The two-head variant stores one KV head. The ports store the states their scoring reads. Token ids, kept by every retrieval method, are not
counted. Eviction needs the full cache during prefill and cannot recover dropped tokens.
Storeb C Bytes/token 128k tokens 1M tokens vs. KV
Full KV cache (32 layers×8 KV heads, K and V) – 131,072 16 GiB 128 GiB1×
KV eviction,B= 2,048entries – – 256 MiB 256 MiB –
Dense RAG (bge-small, 384-d fp32 per 256 tokens) – 6 0.75 MiB 6 MiB21,845×
REFORM-style port (values, 3 KV heads, bf16) 256 768 96 MiB 768 MiB170.7×
ILRe-style port (keys, 8 KV heads of layer 3, bf16) 256 2,048 256 MiB 2 GiB64.0×
HeadMem, exact keys (bf16) 256 3,584 448 MiB 3.5 GiB36.6×
HeadMem, int8 130 1,820 227.5 MiB 1.78 GiB72.0×
HeadMem, int4 66 924 115.5 MiB 0.90 GiB141.9×
HeadMem, int2 34 476 59.5 MiB 476 MiB275.4×
HeadMem, SAE-32 (int16 ids, fp16 values) 128 1,792 224 MiB 1.75 GiB73.1×
HeadMem, SAE-32 (uint8 values) 98 1,372 171.5 MiB 1.34 GiB95.5×
HeadMem, PQ-64 64 896 112 MiB 896 MiB146.3×
HeadMem, PQ-32 (default) 32 448 56 MiB 448 MiB292.6×
HeadMem, PQ-16 16 224 28 MiB 224 MiB585.1×
HeadMem-2, PQ-32 (1 KV head) 32 32 4 MiB 32 MiB4,096×
likewise finds that query-focused heads differ from copy-paste retrieval heads [ 75]. Qwen2 and Qwen2.5 share 10 of their 16
heads.
Table S4.Detected retrieval heads(top 16 by mqon the detection split), as (layer, query head) in rank order. Distinct KV heads and PQ-32
bytes per token are counted from the lists with the GQA group size of each model. Llama and Mistral have 4 query heads per KV head, and
Qwen2 and Qwen2.5 have 7. The 10 heads shared by Qwen2 and Qwen2.5 are (4,3) (4,8) (4,9) (4,11) (5,10) (9,9) (14,23) (19,3) (22,17)
(23,4). The five heads selected for Llama-3.1-8B-Instruct by a QRHead-style attention-mass score on agent-memory tasks are (13,6) (14,13)
(14,29) (14,31) (13,1) [19].
Model Top-16 heads (rank order) Layers KV heads PQ-32 B/token
Llama-3.1-8B (2,22) (2,21) (14,31) (17,23) (25,4) (18,21) (11,4) (27,23) (8,31) (18,20)
(24,24) (26,13) (5,10) (8,1) (17,0) (16,9)2–27 14 448
Qwen2.5-7B (4,3) (5,10) (23,4) (9,9) (4,11) (22,17) (4,9) (14,7) (12,24) (4,8) (14,23)
(19,3) (12,20) (14,11) (14,8) (11,7)4–23 12 384
Mistral-7B (9,10) (30,17) (3,17) (2,21) (18,14) (20,17) (9,14) (9,12) (11,11) (5,27) (9,4)
(12,25) (9,6) (8,27) (9,31) (12,6)2–30 14 448
Qwen2-7B (4,3) (5,10) (9,9) (23,4) (22,17) (4,9) (4,11) (14,23) (16,20) (15,27) (21,5)
(4,8) (11,24) (14,0) (7,23) (19,3)4–23 14 448
F.1. Robustness of head detection
Detection was repeated three times for Llama-3.1-8B-Instruct. Each run selects 16 heads by mq(Eq. (1)) and rebuilds the
PQ-32 index. The first run uses a new detection split drawn with seed 12 (16k-token contexts, all five families). The second
run uses a new split drawn with seed 13 from 32k-token contexts. The third run uses the default seed-11 split restricted to
the three synthetic families (multi-key NIAH, multi-value NIAH, variable tracking), i.e. without QA questions. Each variant
shares 11 of its 16 heads with the default set (Table S5). The seed-12 set keeps both layer-2 heads, the 32k set keeps (2,22),
and the set detected without QA families keeps neither.
On RULER-MQ test episodes 1–6, the seed-12 and 32k variants score above BM25 at both lengths, by 6.96 and 5.37 points
at 32k and by 7.52 and 4.15 points at 128k (CIs exclude zero). At 32k neither is significantly different from the default ( −0.08
and−1.67 , CIs include zero). At 128k the seed-12 variant stays within 1.21 points of the default (CI includes zero), and the
32k variant is 2.17 points below it (CI [−4.12,−0.02] ). Detection without QA families collapses to 27.2 and 19.0 at 32k and
128k. These scores are 47.58 and 53.44 points below the default. On LongBench QA (Llama, 920 examples), the same variant
scores 39.72 against 41.93 for the default ( −2.21 , CI[−4.23,−0.16] ). It is not significantly different from BM25 ( −0.16 , CI
[−2.55,+2.15] ). It is below reranked dense RAG ( −3.42 , CI[−5.78,−1.00] ). Detection therefore needs QA-like questions
S9

with located answers. The sample and the context length of the split matter little at 128k.
Table S5.Robustness of head detection(Llama-3.1-8B-Instruct, PQ-32, RULER-MQ test episodes 1–6 per family, 240 questions per
length, B=2,048 ). Score is the macro score ( ×100). Presence is the macro answer presence. ∆is the paired difference with 95% bootstrap
CI over the same episodes 1–6 as the scores. The default’s margin over BM25 here therefore differs from its 10-episode margin in Table S9.
Head sets are given as (layer, query head) in rank order. “Shared” counts the heads in common with the default set.
Detection splitLScore Presence∆vs. default∆vs. BM25
Default (seed 11, 16k, five families) 32k 74.8 0.835 –+7.04[+3.54,+10.44]
New split, seed 12 (16k, five families) 32k 74.8 0.822−0.08[−2.52,+2.65]+6.96[+3.25,+10.77]
New split, seed 13 (32k, five families) 32k 73.2 0.813−1.67[−5.29,+2.19]+5.37[+0.81,+9.73]
Without QA families (seed 11, 16k) 32k 27.2 0.367−47.58[−53.08,−42.06]−40.54[−46.42,−34.17]
BM25, same selector 32k 67.8 0.748 – –
Default (seed 11, 16k, five families) 128k 72.4 0.825 –+6.31[+3.58,+9.21]
New split, seed 12 (16k, five families) 128k 73.6 0.842+1.21[−0.81,+3.29]+7.52[+4.52,+10.67]
New split, seed 13 (32k, five families) 128k 70.3 0.806−2.17[−4.12,−0.02]+4.15[+1.60,+6.73]
Without QA families (seed 11, 16k) 128k 19.0 0.314−53.44[−58.60,−48.10]−47.12[−52.71,−41.21]
BM25, same selector 128k 66.1 0.749 – –
Detection split Top-16 heads (rank order) Shared Layer-2 heads
Default (2,22) (2,21) (14,31) (17,23) (25,4) (18,21) (11,4) (27,23) (8,31) (18,20) (24,24) (26,13) (5,10) (8,1) (17,0)
(16,9)16/16 both
Seed 12 (2,22) (14,31) (18,21) (27,23) (2,21) (17,23) (26,13) (18,20) (8,31) (9,27) (24,24) (11,4) (17,29) (10,18)
(27,4) (27,22)11/16 both
Seed 13, 32k (14,31) (2,22) (18,21) (27,23) (17,23) (24,24) (9,27) (27,4) (26,13) (18,20) (25,13) (11,4) (25,4) (17,29)
(27,22) (16,9)11/16 (2,22)
Without QA (17,23) (25,4) (27,23) (14,31) (18,21) (24,24) (26,13) (27,22) (17,0) (18,20) (27,4) (11,4) (16,9) (9,27)
(9,19) (24,25)11/16 none
G. Statistics
Units and differences.Every comparison is paired. ∆is the first-named method minus method X on the same unit.
HeadMem uses PQ-32 codes unless another codec is named. On RULER-MQ the unit is an episode, scored as the mean
over its 8 questions. Llama-3.1-8B and Qwen2.5-7B at 32k–128k have 10 episodes per family, 50 per model and length.
Mistral-7B, Qwen2-7B and the experiments on test episodes 1–6 have 6 episodes per family (30 units). Lengths beyond 128k
have 3 episodes per family (15 units). On LongBench and InfiniteBench the unit is an example. On NoLiMa it is a sample
(needle pair and depth), and on LongMemEval-S it is a question. A paired difference averages only the units that both methods
ran. A contrast is therefore always computed on the episodes of the table that prints it. The detection-robustness, budget and
chunk-size tables (test episodes 1–6) recompute the default HeadMem on those episodes. Their margins can differ from the
10-episode margins of Table S9.
Confidence intervals.All intervals are 95% percentile bootstrap intervals of the mean ∆. The bootstrap resamples units
within each stratum and averages the stratum means. The RULER-MQ strata are the task families. On RULER-MQ, the main
contrasts use 10,000 resamples. The detection-robustness, chunk-size and S3-Hybrid contrasts use 4,000. The LongBench
strata are its six tasks (4,000 resamples). The NoLiMa strata are the needle entries (4,000 resamples). InfiniteBench is
resampled without strata (4,000 resamples). The brackets of Table 1 give the same interval for a single score, and the ±
of Table 2 is half its width. It uses the unit, strata and resamples of that benchmark’s contrasts, except on NoLiMa and
LongMemEval-S, whose printed scores are pooled means over samples or questions and are resampled without strata.
Tests.All tests are two-sided sign-flip tests on the paired differences. Each test uses as many random sign assignments as the
bootstrap uses resamples. The p-values are Holm-adjusted [ 18] within each family. A family is the set of all contrasts of one
method of ours against every other method run on the same units. The methods of ours are HeadMem, HeadMem+BM25,
HeadMem with SAE-32 codes, HeadMem-2 and HeadMem-2+BM25. On RULER-MQ a family covers one model and length.
On LongBench QA it covers one model, on NoLiMa one length, on InfiniteBench one task and budget, and on LongMemEval-S
one metric. The contrasts with S3-Hybrid form one family per model (four variants at three lengths). Table S6 lists every
family size. It is generated from the same records as every table of differences. The rows X of those tables are the members of
the family. A HeadMem-2 family holds the members of the corresponding HeadMem family and that HeadMem variant itself.
S10

With 10,000 sign assignments the smallest raw pis1/10,001 . The smallest attainable Holm-adjusted pin a family of 19 is
therefore about 0.0019. The paper calls a difference significant only when its Holm-adjustedpis below 0.05.
Table S6.Holm families.Each cell gives the number of contrasts per family. Each column names the method of ours that the family
compares with every other method. – marks a setting without a family. The members are the rows X of Tables S9, S10 and S11 (RULER-MQ,
32k–128k), S21, S12, S19 and S20 (LongBench), S22, S28 and S27. The S3-Hybrid members are the rows of Table S14.
Benchmark Model Setting HeadMem HeadMem+BM25 HeadMem (SAE-32) HeadMem-2 HeadMem-2+BM25
RULER-MQ Llama-3.1-8B 32k, 64k, 128k 19 19 19 20 20
RULER-MQ Llama-3.1-8B 256k, 512k, 1M 8 8 8 – –
RULER-MQ Qwen2.5-7B 32k, 64k, 128k 19 19 19 20 20
RULER-MQ Mistral-7B, Qwen2-7B 32k 12 12 – – –
RULER-MQ Mistral-7B, Qwen2-7B 64k, 128k 8 8 – – –
LongBench QA Llama-3.1-8B six tasks 13 13 13 14 14
LongBench QA Mistral-7B, Qwen2-7B six tasks 12 12 12 – –
NoLiMa Llama-3.1-8B 8k, 32k, 128k 4 – – – –
InfiniteBench Llama-3.1-8B each task andB4 4 – – –
LongMemEval-S Llama-3.1-8B evidence-turn recall 3 3 – 4 –
LongMemEval-S Llama-3.1-8B answer contained 4 4 – 5 –
RULER-MQ, vs. S3-Hybrid Llama-3.1-8B 32k–128k jointly 12 (all four variants×three lengths, one family)
RULER-MQ, vs. S3-Hybrid Qwen2.5-7B 32k–128k jointly 12 (all four variants×three lengths, one family)
Why the intervals are the primary report.With few units per family cell, the sign-flip test has little resolution. Holm also
multiplies the smallest raw p-value of a family by the family size. The adjusted p-values are therefore conservative. A CI
that excludes zero often comes with a large adjusted p. At 256k, for example, HeadMem+BM25 scores above dense RAG by
+10.83 (95% CI [ +6.67 ,+14.79 ]) with Holm p= 0.0894 , from 3 episodes per family. The text therefore uses three terms. A
difference issignificantwhen its Holm pis below 0.05. A Holm pof exactly 0.0500 is not called significant. A methodscores
above(orbelow) another when the 95% CI of their difference excludes zero and the Holm pis at least 0.05. Two methods are
not significantly differentwhen the CI includes zero. This last term is not a claim of equivalence. No equivalence margin is set.
The tables therefore print every difference with its CI. The CI bounds the difference that remains possible.
H. Full RULER-MQ results
Tables S7 and S8 give every family cell behind Table 1, with the number of test episodes per family (Ep.). Tables S9 and S10
give every paired difference of HeadMem and HeadMem+BM25 (PQ-32 codes). Table S11 gives those of HeadMem with
SAE-32 codes.
On Llama, variable tracking separates FullKV from every method that reads Btokens. FullKV scores 96.0, 87.8 and
60.8 at 32k, 64k and 128k, and HeadMem scores 38.5, 36.5 and 35.8. In multi-value NIAH, HeadMem is above FullKV at
every length (94.1, 94.1 and 95.9 against 76.6, 75.6 and 68.8). The REFORM-style port is within 2.6 points of HeadMem
on multi-key NIAH (98.8, 97.5 and 100.0 against 96.2, 96.2 and 98.8). It loses in multi-value NIAH (66.6, 68.4 and 74.4
against 94.1, 94.1 and 95.9). It also loses in variable tracking (22.8, 22.0 and 22.0 against 38.5, 36.5 and 35.8). The ILRe-style
port fails on both NIAH families (at most 16.2). The S3-Attention-style fusion with BM25 selected BM25 weight 1.0 on the
RULER-MQ development split. Its rows therefore equal BM25 (same selector). The deeper-layer and layer-0 fusions ran 6
episodes per family. On Qwen2.5, HeadMem+BM25 gains over HeadMem mostly in multi-value NIAH and the QA families.
At 128k it scores 85.6, 51.2 and 81.2 in these families against 80.3, 37.5 and 68.8.
H.1. Mistral-7B and Qwen2-7B beyond their 32k windows
Mistral-7B-Instruct-v0.3 and Qwen2-7B-Instruct have 32k-token windows. At indexing, HeadMem reads at most one 4,096-
token chunk plus the sink. At answering, it reads Btokens plus the prompt. Both models therefore answer RULER-MQ
contexts of 64k and 128k tokens without any change. The presses run only inside the window. FullKV , run past the window
with extrapolated positions, collapses (Mistral 34.8 and 16.1, Qwen2 44.9 and 13.4 at 64k and 128k). It falls 16.60–53.17
points below HeadMem (Holm-significant). Table S12 gives the macro scores (6 test episodes per family and length, 240
questions per length) and the paired differences. On Qwen2, HeadMem+BM25 scores above BM25 at 32k and 64k with
CIs that exclude zero, significantly at 64k ( +6.62 , Holm p= 0.0021 ). At 128k it is not significantly different from BM25
and dense RAG ( +2.96 and+3.73 , CIs include zero), and neither is HeadMem alone from BM25 ( +4.10 , 95% CI [ −0.04 ,
+8.10 ]). Mistral is the weakest model for HeadMem. Alone, HeadMem significantly beats BM25 at 32k ( +5.75 , Holm
p= 0.0360 ). It scores below that baseline at 64k and 128k ( −11.19 [−16.06 ,−6.10 ] and−9.04 [−13.29 ,−4.90 ]), mostly in
S11

Table S7.RULER-MQ, Llama-3.1-8B-Instruct, every family cell.Columns give the score per family ( ×100 ), the macro score and the
macro answer presence of the B=2,048 selection. The last column (Ep.) gives the number of test episodes per family, each with 8 questions.
In the Presence column, – marks KV methods, which select no tokens.
Method NIAH-MK NIAH-MV QA-Hotpot QA-SQuAD VT Macro Presence Ep.
32k tokens
FullKV 98.8 76.6 60.0 87.5 96.0 83.8 – 10
StreamingLLM 7.5 5.6 31.2 16.2 9.8 14.1 – 10
SnapKV 3.8 5.6 26.2 11.2 15.8 12.5 – 10
PyramidKV 3.8 3.8 23.8 15.0 16.0 12.4 – 10
KVzip 80.0 36.9 33.8 48.8 86.2 57.1 – 10
BM25, same selector 88.8 89.7 56.2 78.8 25.0 67.7 0.748 10
BM25, chunk filling 91.2 90.6 53.8 82.5 25.0 68.6 0.761 10
Dense RAG + reranker 91.2 87.2 72.5 85.0 27.0 72.6 0.823 10
BM25 + dense 91.2 88.1 61.2 77.5 43.2 72.3 0.848 10
BM25 + lexical density 96.2 94.4 61.2 87.5 25.8 73.0 0.822 10
BM25 + BGE-M3 95.0 94.1 56.2 73.8 39.8 71.8 0.822 10
S3-Attention-style index 6.2 5.3 15.0 10.0 18.2 11.0 0.151 10
S3-Attention-style index + BM25 88.8 89.7 56.2 78.8 25.0 67.7 0.748 10
S3-Attention-style, deeper layers, + BM25 87.5 88.5 56.2 81.2 25.4 67.8 0.748 6
S3-Attention-style, layer 0, + BM25 87.5 88.5 56.2 81.2 25.4 67.8 0.748 6
S3-Hybrid 93.8 89.1 51.2 77.5 24.5 67.2 0.736 10
ILRe-style 16.2 9.7 27.5 26.2 36.8 23.3 0.265 10
REFORM-style 98.8 66.6 57.5 87.5 22.8 66.6 0.751 10
HeadMem, exact keys 96.2 94.4 57.5 86.2 41.5 75.2 0.842 10
HeadMem, SAE-32 96.2 94.4 53.8 87.5 42.0 74.8 0.840 10
HeadMem, PQ-32 96.2 94.1 55.0 86.2 38.5 74.0 0.838 10
HeadMem-2, PQ-32 97.5 94.4 60.0 86.2 36.0 74.8 0.843 10
HeadMem+BM25, SAE-32 97.5 95.9 57.5 88.8 42.0 76.3 0.855 10
HeadMem+BM25, PQ-32 96.2 96.6 60.0 88.8 38.5 76.0 0.854 10
HeadMem-2+BM25, PQ-32 96.2 95.9 65.0 90.0 36.2 76.7 0.854 10
64k tokens
FullKV 98.8 75.6 58.8 81.2 87.8 80.4 – 10
StreamingLLM 3.8 4.7 21.2 23.8 7.2 12.1 – 10
SnapKV 13.8 0.6 22.5 25.0 5.0 13.4 – 10
PyramidKV 11.2 0.3 21.2 23.8 8.0 12.9 – 10
KVzip 21.2 5.9 22.5 21.2 40.5 22.3 – 10
BM25, same selector 88.8 86.6 50.0 80.0 21.0 65.3 0.756 10
BM25, chunk filling 90.0 86.9 53.8 83.8 21.0 67.1 0.772 10
Dense RAG + reranker 87.5 80.6 57.5 83.8 24.2 66.7 0.790 10
BM25 + dense 87.5 86.2 52.5 78.8 42.5 69.5 0.850 10
BM25 + lexical density 95.0 94.1 52.5 83.8 22.0 69.5 0.811 10
BM25 + BGE-M3 91.2 92.5 50.0 73.8 36.0 68.7 0.819 10
S3-Attention-style index 5.0 0.9 15.0 13.8 4.2 7.8 0.069 10
S3-Attention-style index + BM25 88.8 86.6 50.0 80.0 21.0 65.3 0.756 10
S3-Attention-style, deeper layers, + BM25 87.5 85.9 43.8 83.3 20.4 64.2 0.759 6
S3-Attention-style, layer 0, + BM25 87.5 85.9 43.8 83.3 20.4 64.2 0.759 6
S3-Hybrid 88.8 85.0 50.0 82.5 22.5 65.8 0.736 10
ILRe-style 2.5 5.9 22.5 18.8 29.0 15.7 0.215 10
REFORM-style 97.5 68.4 51.2 73.8 22.0 62.6 0.718 10
HeadMem, exact keys 100.0 92.5 52.5 83.8 41.5 74.0 0.864 10
HeadMem, SAE-32 98.8 92.8 53.8 80.0 41.5 73.4 0.862 10
HeadMem, PQ-32 96.2 94.1 55.0 76.2 36.5 71.6 0.844 10
HeadMem-2, PQ-32 97.5 95.0 51.2 76.2 24.2 68.8 0.775 10
HeadMem+BM25, SAE-32 98.8 95.0 56.2 85.0 41.5 75.3 0.881 10
HeadMem+BM25, PQ-32 97.5 94.1 55.0 81.2 36.5 72.9 0.863 10
HeadMem-2+BM25, PQ-32 96.2 94.1 58.8 81.2 24.2 70.9 0.810 10
128k tokens
FullKV 97.5 68.8 43.8 76.2 60.8 69.4 – 10
StreamingLLM 1.2 0.6 22.5 10.0 0.0 6.9 – 10
SnapKV 1.2 0.0 25.0 18.8 6.5 10.3 – 10
PyramidKV 0.0 0.0 26.2 18.8 3.8 9.8 – 10
KVzip 0.0 0.0 6.2 2.5 33.8 8.5 – 10
BM25, same selector 93.8 90.6 50.0 76.2 19.5 66.0 0.752 10
BM25, chunk filling 93.8 91.2 51.2 78.8 19.5 66.9 0.766 10
Dense RAG + reranker 82.5 78.1 57.5 88.8 24.0 66.2 0.758 10
BM25 + dense 96.2 90.0 50.0 80.0 46.2 72.5 0.857 10
BM25 + lexical density 98.8 95.3 50.0 82.5 20.8 69.5 0.796 10
BM25 + BGE-M3 91.2 90.6 53.8 73.8 32.5 68.4 0.794 10
S3-Attention-style index 1.2 1.2 16.2 7.5 3.0 5.8 0.052 10
S3-Attention-style index + BM25 93.8 90.6 50.0 76.2 19.5 66.0 0.752 10
S3-Attention-style, deeper layers, + BM25 93.8 90.6 52.1 75.0 19.2 66.1 0.749 6
S3-Attention-style, layer 0, + BM25 93.8 90.6 52.1 75.0 19.2 66.1 0.749 6
S3-Hybrid 92.5 89.1 47.5 81.2 20.8 66.2 0.743 10
ILRe-style 5.0 3.1 17.5 22.5 23.2 14.3 0.158 10
REFORM-style 100.0 74.4 50.0 76.2 22.0 64.5 0.719 10
HeadMem, exact keys 100.0 94.4 45.0 82.5 38.0 72.0 0.827 10
HeadMem, SAE-32 98.8 94.4 53.8 82.5 36.0 73.1 0.825 10
HeadMem, PQ-32 98.8 95.9 48.8 81.2 35.8 72.1 0.824 10
HeadMem-2, PQ-32 100.0 95.9 48.8 83.8 23.5 70.4 0.777 10
HeadMem+BM25, SAE-32 100.0 95.0 56.2 83.8 35.8 74.2 0.848 10
HeadMem+BM25, PQ-32 100.0 95.0 53.8 85.0 35.8 73.9 0.857 10
HeadMem-2+BM25, PQ-32 100.0 96.2 57.5 86.2 23.5 72.7 0.805 10
S12

Table S8.RULER-MQ, Qwen2.5-7B-Instruct (YaRN), every family cell.Columns are as in Table S7. Every method has 10 test episodes
per family and length.
Method NIAH-MK NIAH-MV QA-Hotpot QA-SQuAD VT Macro Presence Ep.
32k tokens
FullKV 97.5 69.4 53.8 72.5 66.2 71.9 – 10
StreamingLLM 7.5 5.6 21.2 15.0 7.8 11.4 – 10
SnapKV 0.0 4.4 20.0 5.0 6.2 7.1 – 10
PyramidKV 0.0 2.8 18.8 3.8 3.0 5.7 – 10
KVzip 62.5 18.4 32.5 25.0 60.0 39.7 – 10
BM25, same selector 90.0 83.4 50.0 72.5 24.2 64.0 0.756 10
BM25, chunk filling 91.2 85.9 50.0 75.0 24.2 65.3 0.776 10
Dense RAG + reranker 91.2 87.2 55.0 76.2 25.2 67.0 0.819 10
BM25 + dense 90.0 82.5 51.2 66.2 41.5 66.3 0.848 10
BM25 + lexical density 96.2 88.4 57.5 76.2 26.0 68.9 0.824 10
BM25 + BGE-M3 92.5 87.5 56.2 62.5 31.0 66.0 0.796 10
S3-Attention-style index 2.5 6.9 22.5 7.5 18.0 11.5 0.157 10
S3-Attention-style index + BM25 90.0 83.4 50.0 72.5 24.2 64.0 0.756 10
S3-Attention-style, deeper layers, + BM25 87.5 82.8 45.8 70.8 25.0 62.4 0.751 6
S3-Attention-style, layer 0, + BM25 87.5 82.8 45.8 70.8 25.0 62.4 0.751 6
S3-Hybrid 91.2 87.2 46.2 75.0 22.8 64.5 0.744 10
ILRe-style 78.8 23.4 30.0 16.2 21.2 33.9 0.359 10
REFORM-style 100.0 71.9 57.5 77.5 25.2 66.4 0.788 10
HeadMem, exact keys 98.8 79.7 56.2 70.0 30.0 66.9 0.797 10
HeadMem, SAE-32 100.0 83.4 56.2 66.2 30.8 67.3 0.806 10
HeadMem, PQ-32 100.0 78.1 52.5 72.5 29.8 66.6 0.785 10
HeadMem-2, PQ-32 91.2 39.1 21.2 6.2 35.0 38.6 0.422 10
HeadMem+BM25, SAE-32 100.0 89.1 55.0 81.2 30.8 71.2 0.841 10
HeadMem+BM25, PQ-32 100.0 90.9 61.2 78.8 29.8 72.1 0.836 10
HeadMem-2+BM25, PQ-32 98.8 87.2 47.5 47.5 35.0 63.2 0.761 10
64k tokens
FullKV 93.8 63.8 45.0 66.2 44.5 62.6 – 10
StreamingLLM 3.8 4.4 20.0 18.8 6.0 10.6 – 10
SnapKV 10.0 0.0 20.0 13.8 3.0 9.3 – 10
PyramidKV 10.0 0.0 21.2 13.8 3.5 9.7 – 10
KVzip 15.0 4.1 18.8 20.0 45.0 20.6 – 10
BM25, same selector 90.0 79.4 48.8 76.2 20.2 62.9 0.732 10
BM25, chunk filling 90.0 80.9 51.2 80.0 20.2 64.5 0.748 10
Dense RAG + reranker 88.8 79.1 56.2 85.0 24.5 66.7 0.769 10
BM25 + dense 88.8 79.7 43.8 80.0 41.8 66.8 0.837 10
BM25 + lexical density 100.0 82.2 51.2 81.2 22.0 67.3 0.803 10
BM25 + BGE-M3 90.0 86.6 45.0 68.8 30.2 64.1 0.793 10
S3-Attention-style index 5.0 2.5 13.8 11.2 4.8 7.5 0.067 10
S3-Attention-style index + BM25 90.0 79.4 48.8 76.2 20.2 62.9 0.732 10
S3-Hybrid 90.0 83.4 43.8 77.5 21.0 63.1 0.717 10
ILRe-style 53.8 9.1 20.0 11.2 5.0 19.8 0.201 10
REFORM-style 100.0 62.2 48.8 75.0 21.0 61.4 0.727 10
HeadMem, exact keys 100.0 83.8 40.0 71.2 28.0 64.6 0.779 10
HeadMem, SAE-32 98.8 86.2 42.5 72.5 24.5 64.9 0.761 10
HeadMem, PQ-32 100.0 79.7 48.8 70.0 29.2 65.5 0.751 10
HeadMem-2, PQ-32 92.5 36.9 13.8 12.5 27.8 36.7 0.408 10
HeadMem+BM25, SAE-32 100.0 89.4 52.5 85.0 24.5 70.3 0.812 10
HeadMem+BM25, PQ-32 100.0 86.6 52.5 81.2 29.2 69.9 0.830 10
HeadMem-2+BM25, PQ-32 100.0 84.4 40.0 65.0 27.8 63.4 0.766 10
128k tokens
FullKV 92.5 51.9 42.5 52.5 39.5 55.8 – 10
StreamingLLM 1.2 0.6 21.2 12.5 1.2 7.4 – 10
SnapKV 0.0 0.0 17.5 8.8 7.0 6.7 – 10
PyramidKV 0.0 0.0 18.8 8.8 2.8 6.0 – 10
KVzip 0.0 0.3 18.8 12.5 30.5 12.4 – 10
BM25, same selector 88.8 77.5 51.2 75.0 19.2 62.4 0.747 10
BM25, chunk filling 90.0 78.4 50.0 81.2 19.2 63.8 0.761 10
Dense RAG + reranker 76.2 76.6 52.5 81.2 22.2 61.8 0.737 10
BM25 + dense 88.8 77.8 48.8 72.5 45.2 66.6 0.854 10
BM25 + lexical density 100.0 85.0 52.5 81.2 20.5 67.8 0.796 10
BM25 + BGE-M3 91.2 83.8 47.5 71.2 28.8 64.5 0.788 10
S3-Attention-style index 1.2 0.3 20.0 7.5 3.5 6.5 0.051 10
S3-Attention-style index + BM25 88.8 77.5 51.2 75.0 19.2 62.4 0.747 10
S3-Hybrid 88.8 82.2 42.5 76.2 21.0 62.1 0.734 10
ILRe-style 31.2 7.2 25.0 11.2 1.8 15.3 0.143 10
REFORM-style 100.0 71.6 48.8 82.5 20.0 64.6 0.740 10
HeadMem, exact keys 100.0 83.4 43.8 73.8 27.5 65.7 0.763 10
HeadMem, SAE-32 100.0 88.1 42.5 70.0 22.0 64.5 0.739 10
HeadMem, PQ-32 95.0 80.3 37.5 68.8 23.0 60.9 0.709 10
HeadMem-2, PQ-32 66.2 33.8 13.8 7.5 26.5 29.6 0.325 10
HeadMem+BM25, SAE-32 100.0 87.2 57.5 78.8 22.0 69.1 0.805 10
HeadMem+BM25, PQ-32 100.0 85.6 51.2 81.2 23.0 68.2 0.814 10
HeadMem-2+BM25, PQ-32 95.0 85.6 38.8 65.0 26.5 62.2 0.758 10
the QA families (Table S12). Fused with BM25, it significantly beats BM25 at 32k ( +5.96 [+3.25 ,+8.62 ]). At 64k and 128k
the fusion is not significantly different from that baseline (+1.92and+2.79, with CIs that include zero).
S13

Table S9.Paired differences on RULER-MQ, Llama-3.1-8B-Instruct, PQ-32 codes.The table gives HeadMem minus X and Head-
Mem+BM25 minus X as the mean over episodes. It adds the 95% bootstrap CI and the Holm-adjusted pwithin each length (Appendix G).∗
marksp <0.05. Rows SAE-32 and exact keys are HeadMem with that key store. – marks the method itself.
HeadMem (PQ-32)−X HeadMem+BM25 (PQ-32)−X
X∆95% CI Holmp∆95% CI Holmp
32k tokens
FullKV−9.75[−12.39,−7.11] 0.1188−7.75[−10.28,−5.22] 0.3390
StreamingLLM+59.94∗[+56.00,+63.84] 0.0019+61.94∗[+58.39,+65.55] 0.0019
SnapKV+61.49∗[+57.35,+65.64] 0.0019+63.49∗[+59.24,+67.58] 0.0019
PyramidKV+61.56∗[+57.56,+65.58] 0.0019+63.56∗[+59.67,+67.45] 0.0019
KVzip+16.89∗[+12.51,+21.27] 0.0410+18.89∗[+14.69,+23.15] 0.0200
BM25, same selector+6.33∗[+3.33,+9.35] 0.0056+8.32∗[+5.11,+11.46] 0.0019
BM25, chunk filling+5.39∗[+2.55,+8.28] 0.0132+7.39∗[+4.35,+10.34] 0.0022
Dense RAG + reranker+1.43[−1.57,+4.54] 1.0000+3.42[+0.19,+6.70] 0.5349
BM25 + dense+1.74[−1.16,+4.64] 1.0000+3.74[+0.93,+6.55] 0.2051
BM25 + lexical density+0.99[−1.44,+3.56] 1.0000+2.99∗[+1.68,+4.36] 0.0486
BM25 + BGE-M3+2.25[−0.75,+5.34] 1.0000+4.25[+1.02,+7.58] 0.2032
S3-Attention-style index+63.05∗[+59.62,+66.26] 0.0019+65.05∗[+61.86,+68.20] 0.0019
S3-Attention-style index + BM25+6.33∗[+3.33,+9.35] 0.0056+8.32∗[+5.11,+11.46] 0.0019
ILRe-style+50.73∗[+46.91,+54.39] 0.0019+52.73∗[+48.70,+56.85] 0.0019
REFORM-style+7.40∗[+4.62,+9.99] 0.0154+9.40∗[+6.88,+11.75] 0.0019
HeadMem, exact keys−1.16[−2.79,+0.47] 1.0000+0.84[−1.29,+2.94] 0.9896
HeadMem, SAE-32−0.76[−2.38,+0.85] 1.0000+1.24[−1.00,+3.48] 0.9896
HeadMem, PQ-32 –+2.00[−0.50,+4.31] 0.5491
HeadMem+BM25, SAE-32−2.33[−4.29,−0.21] 0.2512−0.33[−1.85,+1.20] 0.9896
HeadMem+BM25, PQ-32−2.00[−4.31,+0.50] 0.9610 –
64k tokens
FullKV−8.81[−11.60,−6.21] 0.1071−7.56[−10.35,−4.85] 0.1945
StreamingLLM+59.48∗[+55.95,+62.94] 0.0019+60.73∗[+57.33,+64.12] 0.0019
SnapKV+58.24∗[+52.88,+62.79] 0.0019+59.49∗[+54.30,+63.86] 0.0019
PyramidKV+58.70∗[+52.84,+63.36] 0.0019+59.95∗[+54.19,+64.51] 0.0019
KVzip+49.33∗[+46.04,+52.62] 0.0019+50.58∗[+47.48,+53.71] 0.0019
BM25, same selector+6.35∗[+4.10,+8.60] 0.0019+7.60∗[+5.24,+9.85] 0.0019
BM25, chunk filling+4.54∗[+2.42,+6.64] 0.0405+5.79∗[+3.35,+8.15] 0.0020
Dense RAG + reranker+4.89[+2.08,+7.71] 0.1024+6.14∗[+3.67,+8.61] 0.0045
BM25 + dense+2.11[−0.81,+5.14] 0.5079+3.36[+0.46,+6.33] 0.2208
BM25 + lexical density+2.15[+0.00,+4.25] 0.5079+3.40[+1.45,+5.39] 0.0960
BM25 + BGE-M3+2.91[−0.16,+6.00] 0.4305+4.16[+1.40,+6.90] 0.0518
S3-Attention-style index+63.83∗[+60.69,+67.03] 0.0019+65.08∗[+62.10,+68.08] 0.0019
S3-Attention-style index + BM25+6.35∗[+4.10,+8.60] 0.0019+7.60∗[+5.24,+9.85] 0.0019
ILRe-style+55.88∗[+52.74,+59.11] 0.0019+57.12∗[+54.23,+59.98] 0.0019
REFORM-style+9.03∗[+6.22,+11.75] 0.0022+10.28∗[+7.90,+12.61] 0.0019
HeadMem, exact keys−2.44[−4.53,−0.34] 0.3042−1.19[−2.98,+0.55] 0.4982
HeadMem, SAE-32−1.75[−3.88,+0.26] 0.5079−0.50[−2.30,+1.38] 0.6464
HeadMem, PQ-32 –+1.25[−0.06,+2.62] 0.3810
HeadMem+BM25, SAE-32−3.69∗[−5.67,−1.76] 0.0150−2.44∗[−3.94,−0.96] 0.0280
HeadMem+BM25, PQ-32−1.25[−2.62,+0.06] 0.5079 –
128k tokens
FullKV+2.69[−0.26,+5.65] 1.0000+4.50[+1.35,+7.60] 0.5861
StreamingLLM+65.21∗[+62.36,+67.89] 0.0019+67.03∗[+64.17,+69.84] 0.0019
SnapKV+61.79∗[+58.02,+65.49] 0.0019+63.60∗[+60.06,+67.17] 0.0019
PyramidKV+62.34∗[+59.17,+65.59] 0.0019+64.15∗[+60.91,+67.42] 0.0019
KVzip+63.59∗[+59.92,+66.95] 0.0019+65.40∗[+62.00,+68.47] 0.0019
BM25, same selector+6.06∗[+3.48,+8.74] 0.0039+7.88∗[+5.50,+10.34] 0.0019
BM25, chunk filling+5.19∗[+2.39,+8.01] 0.0310+7.00∗[+4.71,+9.36] 0.0019
Dense RAG + reranker+5.91[+2.41,+9.29] 0.1611+7.72∗[+4.29,+11.10] 0.0105
BM25 + dense−0.41[−3.19,+2.30] 1.0000+1.40[−1.40,+4.24] 1.0000
BM25 + lexical density+2.62[+0.45,+4.76] 0.5018+4.44∗[+2.77,+6.15] 0.0036
BM25 + BGE-M3+3.71[+0.79,+6.83] 0.2320+5.53∗[+2.54,+8.84] 0.0088
S3-Attention-style index+66.24∗[+62.91,+69.49] 0.0019+68.05∗[+65.11,+70.94] 0.0019
S3-Attention-style index + BM25+6.06∗[+3.48,+8.74] 0.0039+7.88∗[+5.50,+10.34] 0.0019
ILRe-style+57.81∗[+53.50,+62.01] 0.0019+59.62∗[+55.75,+63.48] 0.0019
REFORM-style+7.56∗[+5.00,+10.09] 0.0039+9.38∗[+7.17,+11.64] 0.0019
HeadMem, exact keys+0.11[−1.57,+1.73] 1.0000+1.93[−0.04,+3.95] 0.5861
HeadMem, SAE-32−0.99[−2.86,+0.86] 1.0000+0.82[−1.64,+3.31] 1.0000
HeadMem, PQ-32 –+1.81[+0.06,+3.75] 0.5861
HeadMem+BM25, SAE-32−2.06[−4.83,+0.44] 0.8579−0.25[−1.85,+1.24] 1.0000
HeadMem+BM25, PQ-32−1.81[−3.75,−0.06] 0.5861 –
S14

Table S10.Paired differences on RULER-MQ, Qwen2.5-7B-Instruct (YaRN), PQ-32 codes.Columns as in Table S9.
HeadMem (PQ-32)−X HeadMem+BM25 (PQ-32)−X
X∆95% CI Holmp∆95% CI Holmp
32k tokens
FullKV−5.30[−9.19,−1.50] 0.9668+0.26[−3.14,+3.75] 1.0000
StreamingLLM+55.15∗[+51.41,+58.50] 0.0019+60.71∗[+56.11,+65.09] 0.0019
SnapKV+59.45∗[+56.14,+62.62] 0.0019+65.01∗[+60.92,+69.10] 0.0019
PyramidKV+60.91∗[+58.09,+63.70] 0.0019+66.47∗[+62.91,+70.16] 0.0019
KVzip+26.89∗[+23.09,+30.73] 0.0019+32.45∗[+28.85,+36.04] 0.0019
BM25, same selector+2.54[−1.75,+7.21] 1.0000+8.10∗[+4.41,+11.96] 0.0019
BM25, chunk filling+1.29[−1.80,+4.45] 1.0000+6.85∗[+3.95,+9.75] 0.0019
Dense RAG + reranker−0.41[−3.23,+2.41] 1.0000+5.15∗[+1.91,+8.18] 0.0192
BM25 + dense+0.28[−4.10,+4.78] 1.0000+5.84∗[+2.19,+9.80] 0.0453
BM25 + lexical density−2.31[−5.33,+0.88] 1.0000+3.25∗[+0.86,+5.47] 0.0352
BM25 + BGE-M3+0.62[−2.39,+3.61] 1.0000+6.19∗[+3.15,+9.24] 0.0060
S3-Attention-style index+55.10∗[+52.00,+58.21] 0.0019+60.66∗[+57.24,+64.24] 0.0019
S3-Attention-style index + BM25+2.54[−1.75,+7.21] 1.0000+8.10∗[+4.41,+11.96] 0.0019
ILRe-style+32.64∗[+29.43,+35.84] 0.0019+38.20∗[+34.10,+42.17] 0.0019
REFORM-style+0.15[−2.36,+2.66] 1.0000+5.71∗[+2.75,+8.61] 0.0252
HeadMem, exact keys−0.36[−3.44,+2.84] 1.0000+5.20∗[+2.00,+8.32] 0.0252
HeadMem, SAE-32−0.76[−3.74,+2.05] 1.0000+4.80∗[+2.14,+7.34] 0.0203
HeadMem, PQ-32 –+5.56∗[+2.56,+8.38] 0.0135
HeadMem+BM25, SAE-32−4.64∗[−6.94,−2.30] 0.0169+0.93[−1.73,+3.00] 1.0000
HeadMem+BM25, PQ-32−5.56∗[−8.38,−2.56] 0.0180 –
64k tokens
FullKV+2.89[−0.69,+6.50] 1.0000+7.26∗[+3.96,+10.50] 0.0290
StreamingLLM+54.96∗[+51.81,+58.17] 0.0019+59.34∗[+56.27,+62.35] 0.0019
SnapKV+56.19∗[+50.85,+60.56] 0.0019+60.56∗[+55.31,+64.86] 0.0019
PyramidKV+55.84∗[+50.54,+60.29] 0.0019+60.21∗[+54.77,+64.85] 0.0019
KVzip+44.98∗[+41.60,+48.30] 0.0019+49.35∗[+45.96,+52.58] 0.0019
BM25, same selector+2.61[+0.05,+5.09] 1.0000+6.99∗[+4.30,+9.81] 0.0019
BM25, chunk filling+1.05[−1.57,+3.65] 1.0000+5.42∗[+2.56,+8.24] 0.0056
Dense RAG + reranker−1.18[−3.83,+1.43] 1.0000+3.20[+0.84,+5.54] 0.1584
BM25 + dense−1.25[−4.00,+1.48] 1.0000+3.12[+0.14,+6.11] 0.2438
BM25 + lexical density−1.80[−4.38,+1.02] 1.0000+2.58[+0.35,+5.00] 0.1584
BM25 + BGE-M3+1.43[−1.86,+4.60] 1.0000+5.80∗[+3.40,+8.20] 0.0045
S3-Attention-style index+58.09∗[+54.25,+61.60] 0.0019+62.46∗[+58.95,+65.89] 0.0019
S3-Attention-style index + BM25+2.61[+0.05,+5.09] 1.0000+6.99∗[+4.30,+9.81] 0.0019
ILRe-style+45.73∗[+41.86,+49.56] 0.0019+50.10∗[+46.16,+53.95] 0.0019
REFORM-style+4.15[+0.79,+7.35] 0.5774+8.53∗[+5.70,+11.14] 0.0020
HeadMem, exact keys+0.94[−2.38,+4.10] 1.0000+5.31∗[+3.06,+7.74] 0.0019
HeadMem, SAE-32+0.64[−2.77,+4.03] 1.0000+5.01∗[+2.60,+7.65] 0.0045
HeadMem, PQ-32 –+4.38∗[+2.00,+6.81] 0.0096
HeadMem+BM25, SAE-32−4.74[−8.04,−1.62] 0.2052−0.36[−2.41,+1.76] 0.7717
HeadMem+BM25, PQ-32−4.38∗[−6.81,−2.00] 0.0208 –
128k tokens
FullKV+5.14[+2.01,+8.19] 0.4879+12.45∗[+8.70,+16.01] 0.0048
StreamingLLM+53.54∗[+49.91,+57.52] 0.0019+60.85∗[+57.99,+63.85] 0.0019
SnapKV+54.26∗[+50.69,+58.16] 0.0019+61.58∗[+58.76,+64.50] 0.0019
PyramidKV+54.86∗[+51.60,+58.46] 0.0019+62.17∗[+59.39,+65.14] 0.0019
KVzip+48.50∗[+44.79,+52.39] 0.0019+55.81∗[+52.75,+58.96] 0.0019
BM25, same selector−1.44[−5.20,+2.33] 1.0000+5.88∗[+2.64,+9.12] 0.0209
BM25, chunk filling−2.88[−6.54,+0.74] 0.8159+4.44[+1.21,+7.72] 0.0864
Dense RAG + reranker−0.85[−5.65,+3.92] 1.0000+6.46[+2.58,+10.49] 0.0840
BM25 + dense−5.70[−9.20,−2.25] 0.1548+1.61[−1.29,+4.64] 1.0000
BM25 + lexical density−6.94∗[−10.79,−3.16] 0.0143+0.38[−2.24,+3.11] 1.0000
BM25 + BGE-M3−3.59[−7.49,+0.39] 0.5259+3.73[+0.56,+6.99] 0.2565
S3-Attention-style index+54.40∗[+51.19,+57.85] 0.0019+61.71∗[+58.94,+64.56] 0.0019
S3-Attention-style index + BM25−1.44[−5.20,+2.33] 1.0000+5.88∗[+2.64,+9.12] 0.0209
ILRe-style+45.62∗[+40.89,+50.44] 0.0019+52.94∗[+48.23,+57.70] 0.0019
REFORM-style−3.65[−6.89,−0.62] 0.4879+3.66∗[+1.74,+5.70] 0.0432
HeadMem, exact keys−4.78∗[−7.94,−1.76] 0.0410+2.54[−0.07,+5.17] 0.4088
HeadMem, SAE-32−3.61[−6.44,−0.79] 0.1720+3.70[+1.62,+5.74] 0.0504
HeadMem, PQ-32 –+7.31∗[+4.38,+10.25] 0.0039
HeadMem+BM25, SAE-32−8.18∗[−11.22,−5.12] 0.0019−0.86[−3.70,+1.91] 1.0000
HeadMem+BM25, PQ-32−7.31∗[−10.25,−4.38] 0.0036 –
H.2. Two-head variant (HeadMem-2)
The two-head variant keeps only the top-2 detected heads of Llama-3.1-8B-Instruct, (2,22) and (2,21). Both heads share
one KV head of layer 2. The variant’s PQ-32 index takes 32 B per token, and its index forward stops at layer 2. Everything
else (sink, chunking, scoring, selector, budget, prompt, BM25 weight 0.5) is unchanged. It was run on all 10 RULER-MQ
S15

Table S11.Paired differences of HeadMem with SAE-32 codes(HeadMem (SAE-32) minus X) on RULER-MQ, 32k–128k. Table S21
gives the results beyond the window. Columns are as in Table S9.
Llama-3.1-8B-Instruct Qwen2.5-7B-Instruct (YaRN)
X∆95% CI Holmp∆95% CI Holmp
32k tokens
FullKV−8.99[−11.53,−6.41] 0.1638−4.54[−8.38,−0.78] 1.0000
BM25+7.09∗[+3.70,+10.61] 0.0098+3.30[−1.02,+7.80] 1.0000
BM25, chunk filling+6.15∗[+2.88,+9.55] 0.0154+2.05[−0.95,+5.06] 1.0000
Dense RAG+2.19[−0.64,+5.19] 1.0000+0.35[−2.94,+3.67] 1.0000
BM25 + dense+2.50[−0.28,+5.35] 0.9131+1.04[−2.92,+5.24] 1.0000
BM25 + lex. density+1.75[−0.64,+4.28] 1.0000−1.55[−3.95,+1.09] 1.0000
BM25 + BGE-M3+3.01[+0.14,+6.05] 0.5732+1.39[−1.31,+4.01] 1.0000
S3-Att.-style + BM25+7.09∗[+3.70,+10.61] 0.0098+3.30[−1.02,+7.80] 1.0000
S3-Att.-style index+63.81∗[+60.46,+66.94] 0.0019+55.86∗[+52.31,+59.73] 0.0019
SnapKV+62.25∗[+57.91,+66.50] 0.0019+60.21∗[+56.25,+64.25] 0.0019
PyramidKV+62.33∗[+58.33,+66.33] 0.0019+61.67∗[+58.41,+65.33] 0.0019
StreamingLLM+60.70∗[+56.70,+64.64] 0.0019+55.91∗[+52.21,+59.76] 0.0019
KVzip+17.65∗[+13.35,+21.85] 0.0220+27.65∗[+23.85,+31.41] 0.0019
REFORM-style+8.16∗[+5.26,+11.05] 0.0120+0.91[−2.50,+4.45] 1.0000
ILRe-style+51.49∗[+47.54,+55.35] 0.0019+33.40∗[+29.73,+37.24] 0.0019
HeadMem, exact keys−0.40[−1.60,+0.78] 1.0000+0.40[−2.58,+3.19] 1.0000
HeadMem+BM25, SAE-32−1.56[−3.00,−0.12] 0.4112−3.88∗[−5.88,−1.88] 0.0480
HeadMem, PQ-32+0.76[−0.85,+2.38] 1.0000+0.76[−2.05,+3.74] 1.0000
HeadMem+BM25, PQ-32−1.24[−3.48,+1.00] 1.0000−4.80∗[−7.34,−2.14] 0.0377
64k tokens
FullKV−7.06[−9.84,−4.42] 0.2268+2.25[−1.57,+6.01] 1.0000
BM25+8.10∗[+5.54,+10.62] 0.0019+1.98[−1.34,+5.24] 1.0000
BM25, chunk filling+6.29∗[+3.40,+9.05] 0.0180+0.41[−3.08,+3.70] 1.0000
Dense RAG+6.64∗[+4.08,+9.24] 0.0070−1.81[−5.16,+1.48] 1.0000
BM25 + dense+3.86[+0.61,+7.16] 0.2268−1.89[−5.19,+1.30] 1.0000
BM25 + lex. density+3.90[+1.52,+6.28] 0.1848−2.44[−4.94,−0.12] 1.0000
BM25 + BGE-M3+4.66[+1.21,+8.12] 0.1184+0.79[−1.96,+3.48] 1.0000
S3-Att.-style + BM25+8.10∗[+5.54,+10.62] 0.0019+1.98[−1.34,+5.24] 1.0000
S3-Att.-style index+65.58∗[+62.25,+68.75] 0.0019+57.45∗[+53.60,+61.26] 0.0019
SnapKV+59.99∗[+55.31,+64.21] 0.0019+55.55∗[+50.21,+60.06] 0.0019
PyramidKV+60.45∗[+55.12,+64.89] 0.0019+55.20∗[+49.67,+60.12] 0.0019
StreamingLLM+61.23∗[+57.73,+64.65] 0.0019+54.33∗[+51.08,+57.60] 0.0019
KVzip+51.08∗[+47.75,+54.39] 0.0019+44.34∗[+40.64,+47.88] 0.0019
REFORM-style+10.78∗[+8.72,+12.89] 0.0019+3.51[+0.65,+6.21] 1.0000
ILRe-style+57.62∗[+53.88,+61.11] 0.0019+45.09∗[+40.86,+49.25] 0.0019
HeadMem, exact keys−0.69[−2.89,+1.10] 1.0000+0.30[−1.93,+2.55] 1.0000
HeadMem+BM25, SAE-32−1.94[−4.25,+0.12] 0.4676−5.38∗[−8.44,−2.50] 0.0144
HeadMem, PQ-32+1.75[−0.26,+3.88] 0.4676−0.64[−4.03,+2.77] 1.0000
HeadMem+BM25, PQ-32+0.50[−1.38,+2.30] 1.0000−5.01∗[−7.65,−2.60] 0.0065
128k tokens
FullKV+3.67[+0.46,+6.99] 1.0000+8.75[+5.54,+11.88] 0.0728
BM25+7.05∗[+4.35,+9.91] 0.0019+2.17[−1.11,+5.67] 1.0000
BM25, chunk filling+6.17∗[+3.25,+9.21] 0.0120+0.74[−2.41,+3.96] 1.0000
Dense RAG+6.90[+3.14,+10.46] 0.0504+2.76[−0.65,+6.14] 1.0000
BM25 + dense+0.57[−2.24,+3.34] 1.0000−2.09[−5.05,+1.02] 1.0000
BM25 + lex. density+3.61[+1.07,+6.08] 0.1617−3.33[−6.71,−0.10] 0.7991
BM25 + BGE-M3+4.70[+0.99,+8.31] 0.1304+0.03[−2.89,+3.14] 1.0000
S3-Att.-style + BM25+7.05∗[+4.35,+9.91] 0.0019+2.17[−1.11,+5.67] 1.0000
S3-Att.-style index+67.22∗[+64.09,+70.45] 0.0019+58.01∗[+55.45,+60.60] 0.0019
SnapKV+62.77∗[+59.10,+66.45] 0.0019+57.88∗[+55.52,+60.15] 0.0019
PyramidKV+63.33∗[+60.06,+66.76] 0.0019+58.48∗[+56.40,+60.58] 0.0019
StreamingLLM+66.20∗[+63.14,+69.34] 0.0019+57.15∗[+54.75,+59.52] 0.0019
KVzip+64.58∗[+61.04,+67.97] 0.0019+52.11∗[+49.36,+54.75] 0.0019
REFORM-style+8.55∗[+6.01,+10.97] 0.0019−0.04[−2.51,+2.39] 1.0000
ILRe-style+58.80∗[+54.45,+62.94] 0.0019+49.24∗[+44.85,+53.74] 0.0019
HeadMem, exact keys+1.10[−0.51,+2.71] 1.0000−1.16[−3.31,+0.71] 1.0000
HeadMem+BM25, SAE-32−1.07[−3.65,+1.50] 1.0000−4.56[−7.44,−1.81] 0.0924
HeadMem, PQ-32+0.99[−0.86,+2.86] 1.0000+3.61[+0.79,+6.44] 0.2150
HeadMem+BM25, PQ-32−0.82[−3.31,+1.64] 1.0000−3.70[−5.74,−1.62] 0.0756
test episodes per family (400 questions per length) and on LongBench QA (920 examples). It was also run on NoLiMa,
on LongMemEval-S and in the end-to-end benchmark of Appendix Z. Table S13 gives its scores, paired differences and
costs. At 128k its index build takes 0.66 s against 5.73 s for 16 heads. Its retrieval takes 9 ms per question against 38 ms. The
shortcut is specific to Llama, whose two strongest heads share one KV head of layer 2. On Qwen2.5-7B the top two heads,
(4,3) and (5,10), occupy two KV heads of layers 4 and 5 (64 B per token). They score 38.6, 36.7 and 29.6 at 32k, 64k and
S16

Table S12.RULER-MQ on Mistral-7B-Instruct-v0.3 and Qwen2-7B-Instruct (32k windows), with 6 test episodes per family and length.
The top part gives the macro score ( ×100 ), with QA-Hotpot / QA-SQuAD in parentheses for HeadMem. The bottom part gives paired
differences with 95% CI.∗marks Holm p <0.05 .‡marks FullKV run past the 32k window (positions extrapolated). n/r marks entries that
were not run, because the presses are run inside the window only.
Mistral-7B-Instruct-v0.3 Qwen2-7B-Instruct
Method 32k 64k 128k 32k 64k 128k
FullKV 68.3 34.8‡16.1‡76.0 44.9‡13.4‡
StreamingLLM 10.8 n/r n/r 12.1 n/r n/r
SnapKV 7.2 n/r n/r 8.6 n/r n/r
PyramidKV 7.1 n/r n/r 7.9 n/r n/r
KVzip 35.3 n/r n/r 41.4 n/r n/r
BM25, same selector 62.4 62.6 62.6 62.4 64.0 62.5
BM25, chunk filling 63.5 63.6 63.8 63.6 66.3 63.7
Dense RAG + reranker 66.9 61.2 61.2 68.6 66.5 61.7
BM25 + dense 67.8 65.5 69.1 66.4 69.6 66.7
BM25 + lexical density 66.9 64.8 66.6 70.9 68.4 65.8
BM25 + BGE-M3 64.5 65.7 63.7 66.6 66.1 67.0
HeadMem, PQ-32 68.2 (45.8 / 70.8) 51.4 (22.9 / 33.3) 53.5 (25.0 / 35.4) 67.0 (52.1 / 68.8) 67.6 (47.9 / 75.0) 66.6 (43.8 / 77.1)
HeadMem+BM25, PQ-32 68.4 64.5 65.4 69.5 70.6 65.4
∆HeadMem−FullKV−0.15 +16.60∗+37.42∗−9.00 +22.69∗+53.17∗
[−4.25,+3.90] [+10.23,+22.98] [+34.33,+40.79] [−15.42,−3.04] [+17.94,+27.21] [+49.92,+56.23]
∆HeadMem−BM25+5.75∗−11.19−9.04 +4.54 +3.60 +4.10
[+3.25,+8.12] [−16.06,−6.10] [−13.29,−4.90] [−0.98,+11.04] [−0.58,+7.83] [−0.04,+8.10]
∆HeadMem−Dense RAG+1.23−9.83−7.73−1.60 +1.10 +4.88
[−2.46,+5.42] [−14.75,−4.62] [−11.69,−3.73] [−6.81,+4.04] [−3.38,+5.27] [+0.88,+9.04]
∆HeadMem−BM25 + dense+0.33−14.12∗−15.62∗+0.56−2.04−0.19
[−2.31,+2.87] [−19.17,−9.02] [−19.75,−11.40] [−4.69,+6.35] [−5.92,+1.96] [−3.73,+3.44]
∆HeadMem−BM25 + lex. density+1.27−13.33∗−13.08∗−3.92−0.79 +0.79
[−1.40,+3.79] [−17.92,−8.62] [−16.71,−9.65] [−7.33,−0.71] [−4.67,+3.02] [−2.42,+4.08]
∆HeadMem+BM25−BM25+5.96∗+1.92 +2.79 +7.04 +6.62∗+2.96
[+3.25,+8.62] [−1.52,+5.33] [−2.15,+7.67] [+2.10,+12.96] [+3.69,+9.60] [−0.65,+6.65]
∆HeadMem+BM25−Dense RAG+1.44 +3.27 +4.10 +0.90 +4.12 +3.73
[−1.79,+5.12] [−0.96,+7.52] [−0.31,+8.52] [−4.25,+6.17] [+0.90,+7.06] [−0.44,+7.98]
∆HeadMem+BM25−BM25 + dense+0.54−1.02−3.79 +3.06 +0.98−1.33
[−2.50,+3.46] [−4.42,+2.10] [−7.92,+0.58] [−2.25,+8.52] [−1.33,+3.31] [−5.08,+2.31]
∆HeadMem+BM25−BM25 + lex. density+1.48−0.23−1.25−1.42 +2.23−0.35
[−1.62,+4.35] [−3.56,+3.40] [−4.94,+2.25] [−3.56,+0.75] [−0.10,+4.44] [−3.63,+2.94]
128k, 28.01–31.36 points below the 16 heads (Holm-significant). With BM25 they score 63.2, 63.4 and 62.2 (Table S8), not
significantly different from BM25 (−0.85,+0.50,−0.17).
Table S13.Two-head variant(Llama-3.1-8B-Instruct, heads (2,22) and (2,21), one KV head, 32 B per token). RULER-MQ rows use 10 test
episodes per family (400 questions per length) and give macro score / macro presence. Paired differences come with 95% CI and Holm p
(families of Appendix G). LongBench QA rows give macro F1, computed on 920 examples. Costs are measured on an idle H200 NVL GPU,
in the end-to-end benchmark of Appendix Z.
RULER-MQ 32k 64k 128k
HeadMem-2 74.8 / 0.843 68.8 / 0.775 70.4 / 0.777
HeadMem-2+BM25 76.7 / 0.854 70.9 / 0.810 72.7 / 0.805
∆HeadMem-2−HeadMem (16 heads)+0.81[−0.97,+2.64], 1.0000−2.76[−4.74,−0.85], 0.1890−1.70[−3.73,+0.21], 1.0000
∆HeadMem-2−FullKV−8.94[−11.25,−6.59], 0.3000−11.57[−14.59,−8.70], 0.0675+0.99[−1.90,+3.83], 1.0000
∆HeadMem-2−BM25+7.14∗[+4.30,+10.10], 0.0020+3.59[+1.32,+5.79], 0.0675+4.36[+1.70,+7.17], 0.0559
∆HeadMem-2−dense RAG+2.24[−0.44,+4.95], 1.0000+2.12[−0.79,+4.97], 1.0000+4.21[+0.82,+7.72], 0.6463
∆HeadMem-2−BM25 + dense+2.55[−0.34,+5.49], 1.0000−0.65[−3.35,+2.00], 1.0000−2.11[−4.95,+0.72], 1.0000
∆HeadMem-2+BM25−BM25+9.00∗[+5.95,+12.09], 0.0020+5.65∗[+3.54,+7.75], 0.0020+6.67∗[+4.22,+9.20], 0.0020
∆HeadMem-2+BM25−dense RAG+4.10[+0.79,+7.41], 0.2758+4.19[+1.40,+7.04], 0.1539+6.53∗[+3.04,+9.99], 0.0468
∆HeadMem-2+BM25−FullKV−7.08[−9.79,−4.47], 0.4810−9.51[−12.44,−6.74], 0.2312+3.30[+0.24,+6.50], 1.0000
∆HeadMem-2+BM25−HeadMem+BM25+0.68[−0.56,+2.04], 0.8479−1.95[−3.66,−0.20], 0.6365−1.20[−2.62,+0.21], 1.0000
LongBench QA (Llama) Two heads 40.33; + BM25 41.03; 16 heads 41.93
∆two heads−16 heads (PQ-32)−1.59[−3.43,+0.14], Holmp= 0.7221
∆two heads−BM25+0.45[−1.49,+2.41], Holmp= 1.0000
∆two heads−dense RAG−2.80[−4.77,−0.84], Holmp= 0.0750
Cost build (s) / retrieval per question (s) / peak GPU while building (GiB)
32k two heads 0.164 / 0.006 / 0.489; dense RAG 0.655 / 0.113 / 0.143; BM25 – / 0.006 / –
128k two heads 0.664 / 0.009 / 0.492; dense RAG 0.234 / 0.088 / 0.153; BM25 – / 0.023 / –
1M two heads 5.358 / 0.058 / 0.519; dense RAG 1.720 / 0.085 / 0.158; BM25 – / 0.200 / –
S17

I. Holm-adjustedpand key stores on test
Section 4 reports HeadMem with its default codec, PQ-32 (448 B per token on Llama-3.1-8B). This appendix gives the
Holm-adjusted pof every contrast of the main text (Appendix I.1). It also gives the test results of the two other key stores.
These are SAE-32 codes (1,792 B per token) and exact bf16 keys (3,584 B per token). Both were run with the same 16 retrieval
heads, scoring, selector and budget B=2,048 . HeadMem+BM25 always uses BM25 weight 0.5. The paired differences
between the three key stores are in Table S17 (Appendix J).
I.1. Holm-adjustedpof the quoted contrasts
Tables S9 and S10 give the paired differences behind Table 1, with CIs and Holm p. Table S14 collects the Holm-adjusted
two-sided sign-flip pof the differences that Section 4.1 quotes from them, of the LongBench contrasts of Table 2 and of the
runs beyond the window (Table S21). It also gives the pof the NoLiMa contrasts of Section 4.2. For every further contrast that
Sections 4 and 5 or Appendix R quote, it gives the difference, 95% CI and p. The natural-text QA contrasts are in Appendix N,
and the LongMemEval contrasts are in Appendix O. Every pis adjusted within its family as defined in Appendix G and listed
in Table S6. The S3-Hybrid contrasts form one family of 12 per model. Each such family holds HeadMem, HeadMem+BM25,
HeadMem-2 and HeadMem-2+BM25 minus S3-Hybrid at 32k, 64k and 128k. With 4,000 resamples, 0.0030 is the smallest
attainable Holmpin this family.
Table S14.Holm-adjusted pof the quoted contrasts.The table gives the pof the Table 1 contrasts quoted in Section 4.1, of the LongBench
contrasts of Table 2 and of the runs beyond the window (Table S21). It also gives the pof the HeadMem-2 −FullKV and REFORM-style
contrasts and of the NoLiMa contrasts. The continuation lists the contrasts quoted only in the text. Llama (including HeadMem-2) and
Qwen2.5 at 32k–128k have 10 episodes per family and length. Mistral and Qwen2 have 6 episodes per family and length, and lengths
beyond 128k have 3. n/r marks entries that were not run.
Table 1 Llama-3.1-8B-Instruct Qwen2.5-7B-Instruct (YaRN)
32k 64k 128k 32k 64k 128k
HeadMem−BM25 0.0056 0.0019 0.0039 1.0000 1.0000 1.0000
HeadMem+BM25−BM25 0.0019 0.0019 0.0019 0.0019 0.0019 0.0209
HeadMem+BM25−dense RAG 0.5349 0.0045 0.0105 0.0192 0.1584 0.0840
HeadMem+BM25−FullKV 0.3390 0.1945 0.5861 1.0000 0.0290 0.0048
HeadMem-2−FullKV 0.3000 0.0675 1.0000 0.0020 0.0020 0.0020
HeadMem−REFORM-style 0.0154 0.0022 0.0039 1.0000 0.5774 0.4879
NoLiMa (Llama, Section 4.2) 8k 32k 128k
HeadMem−BM25 0.0010 0.0010 0.0015
HeadMem−dense RAG 0.0045 0.4784 0.3527
HeadMem−FullKV 0.2962 0.9178 0.0600
Tables 2, S21 (a) LongBench QA (b) beyond the window, Llama
Llama Mistral Qwen2 256k 512k 1M
HeadMem−BM25 0.3949 1.0000 1.0000 1.0000 0.7991 1.0000
HeadMem−dense RAG 1.0000 0.0082 1.0000 1.0000 0.7991 0.9014
I.2. RULER-MQ, 32k–128k
Table S15 compares the key stores on RULER-MQ. On Llama, HeadMem with SAE-32 codes significantly exceeds BM25
under the same selector at every length ( +7.09 ,+8.10 and+7.05 , all Holm-significant). It is not significantly different
from the strongest text retriever at 32k and 128k ( +1.75 and+0.57 , with CIs that include zero) and scores above it at 64k
(+3.86 [+0.61 ,+7.16 ]). It is not significantly different from exact keys at any length. It scores below FullKV at 32k and 64k
(−8.99 and−7.06 , with CIs that exclude zero). At 128k it scores above FullKV ( +3.67 [+0.46 ,+6.99 ]). On Qwen2.5 it is
not significantly different from BM25 at any length. It is below BM25 + lexical density at 64k and 128k with CIs that
exclude zero ( −2.44 ,−3.33 ). Its own BM25 fusion scores higher at every length (CIs exclude zero). With PQ-32 codes on
Qwen2.5, HeadMem scores above BM25 at 64k ( +2.61 [+0.05 ,+5.09 ]) and below BM25 + lexical density at 128k ( −6.94 , Holm
p= 0.0143 ), with CIs that include zero at the other lengths (Table S10). With PQ-32 codes, HeadMem+BM25 significantly
exceeds HeadMem alone at every Qwen2.5 length ( +5.56 ,+4.38 and+7.31 , all Holm-significant) and scores above it at
Llama 128k (+1.81[+0.06,+3.75]).
S18

Table S14, continued.This part gives the S3-Hybrid contrasts of Section 4.1, which form their own family per model. It also gives the
contrasts quoted only in the text of Sections 4 and 5 or of Appendix R. ∆is the first-named minus the second method, with its 95% bootstrap
CI and Holmp.∗marksp <0.05.
Contrast quoted in the text Setting∆95% CI Holmp
HeadMem+BM25−S3-Hybrid Llama, 32k+8.80∗[+6.16,+11.51] 0.0030
Llama, 64k+7.11∗[+4.61,+9.59] 0.0030
Llama, 128k+7.69∗[+5.34,+10.19] 0.0030
Qwen2.5, 32k+7.65∗[+3.61,+11.89] 0.0070
Qwen2.5, 64k+6.78∗[+3.99,+9.78] 0.0030
Qwen2.5, 128k+6.09∗[+3.19,+9.00] 0.0030
HeadMem−S3-Hybrid Llama, 32k+6.80∗[+3.88,+9.64] 0.0030
Llama, 64k+5.86∗[+3.39,+8.34] 0.0040
Llama, 128k+5.88∗[+2.81,+8.86] 0.0040
HeadMem−dense RAG Llama, 64k+4.89[+2.08,+7.71] 0.1024
Llama, 128k+5.91[+2.41,+9.29] 0.1611
HeadMem−FullKV Llama, 32k−9.75[−12.39,−7.11] 0.1188
Llama, 64k−8.81[−11.60,−6.21] 0.1071
Llama, 128k+2.69[−0.26,+5.65] 1.0000
HeadMem+BM25−BM25, chunk filling Llama, 32k+7.39∗[+4.35,+10.34] 0.0022
Llama, 64k+5.79∗[+3.35,+8.15] 0.0020
Llama, 128k+7.00∗[+4.71,+9.36] 0.0019
HeadMem+BM25−BM25 + dense Llama, 32k+3.74[+0.93,+6.55] 0.2051
Llama, 64k+3.36[+0.46,+6.33] 0.2208
Llama, 128k+1.40[−1.40,+4.24] 1.0000
HeadMem+BM25−BM25 + lexical density Llama, 32k+2.99∗[+1.68,+4.36] 0.0486
Llama, 64k+3.40[+1.45,+5.39] 0.0960
Llama, 128k+4.44∗[+2.77,+6.15] 0.0036
Qwen2.5, 32k+3.25∗[+0.86,+5.47] 0.0352
Qwen2.5, 64k+2.58[+0.35,+5.00] 0.1584
Qwen2.5, 128k+0.38[−2.24,+3.11] 1.0000
HeadMem+BM25−BM25 + BGE-M3 Llama, 32k+4.25[+1.02,+7.58] 0.2032
Llama, 64k+4.16[+1.40,+6.90] 0.0518
Llama, 128k+5.53∗[+2.54,+8.84] 0.0088
HeadMem−BM25 + lexical density Qwen2.5, 32k−2.31[−5.33,+0.88] 1.0000
Qwen2.5, 64k−1.80[−4.38,+1.02] 1.0000
Qwen2.5, 128k−6.94∗[−10.79,−3.16] 0.0143
HeadMem−KVzip Llama, 32k+16.89∗[+12.51,+21.27] 0.0410
HeadMem−StreamingLLM Llama, 128k+65.21∗[+62.36,+67.89] 0.0019
HeadMem−S3-Attention-style index Llama, 32k+63.05∗[+59.62,+66.26] 0.0019
Llama, 64k+63.83∗[+60.69,+67.03] 0.0019
Llama, 128k+66.24∗[+62.91,+69.49] 0.0019
LongBench, Llama+7.52∗[+5.07,+10.04] 0.0032
LongBench, Mistral+7.44∗[+5.07,+9.80] 0.0030
LongBench, Qwen2+6.23∗[+3.73,+8.59] 0.0030
HeadMem−ILRe-style Llama, 32k+50.73∗[+46.91,+54.39] 0.0019
Llama, 64k+55.88∗[+52.74,+59.11] 0.0019
Llama, 128k+57.81∗[+53.50,+62.01] 0.0019
Qwen2.5, 32k+32.64∗[+29.43,+35.84] 0.0019
Qwen2.5, 64k+45.73∗[+41.86,+49.56] 0.0019
Qwen2.5, 128k+45.62∗[+40.89,+50.44] 0.0019
HeadMem+BM25−REFORM-style Qwen2.5, 64k+8.53∗[+5.70,+11.14] 0.0020
Qwen2.5, 128k+3.66∗[+1.74,+5.70] 0.0432
HeadMem-2−BM25 Llama, 32k+7.14∗[+4.30,+10.10] 0.0020
Llama, 128k+4.36[+1.70,+7.17] 0.0559
HeadMem-2+BM25−dense RAG Llama, 128k+6.53∗[+3.04,+9.99] 0.0468
HeadMem-2−HeadMem (16 heads) Llama, 32k+0.81[−0.97,+2.64] 1.0000
Llama, 64k−2.76[−4.74,−0.85] 0.1890
Llama, 128k−1.70[−3.73,+0.21] 1.0000
HeadMem−FullKV (beyond the window) Mistral, 128k+37.42∗[+34.33,+40.79] 0.0008
Qwen2, 128k+53.17∗[+49.92,+56.23] 0.0008
HeadMem−BM25 Mistral, 64k−11.19[−16.06,−6.10] 0.0524
Mistral, 128k−9.04[−13.29,−4.90] 0.0778
HeadMem+BM25−BM25 Mistral, 32k+5.96∗[+3.25,+8.62] 0.0328
Mistral, 64k+1.92[−1.52,+5.33] 1.0000
Mistral, 128k+2.79[−2.15,+7.67] 1.0000
Qwen2, 128k+2.96[−0.65,+6.65] 1.0000
Llama, 256k+8.83∗[+5.33,+12.37] 0.0140
HeadMem+BM25−dense RAG Qwen2, 128k+3.73[−0.44,+7.98] 1.0000
Llama, 256k+10.83[+6.67,+14.79] 0.0894
Llama, 512k+14.12[+8.29,+20.12] 0.2984
Llama, 1M+14.00[+7.58,+20.67] 0.1134
HeadMem+BM25−BM25 + dense Llama, 256k+0.25[−3.50,+4.00] 1.0000
Llama, 512k−4.42[−8.42,−0.42] 1.0000
Llama, 1M−3.54[−11.00,+3.29] 1.0000
HeadMem−FullKV LongBench, Llama−3.04∗[−5.06,−0.98] 0.0330
LongBench, Mistral−3.38∗[−5.50,−1.25] 0.0082
LongBench, Qwen2−0.00[−2.09,+1.97] 1.0000
HeadMem−HeadMem+BM25 NoLiMa, 8k+12.11∗[+7.89,+16.33] 0.0010
NoLiMa, 32k+8.00∗[+4.67,+11.67] 0.0010
NoLiMa, 128k+4.61∗[+2.44,+7.06] 0.0010
HeadMem+BM25−FullKV InfiniteBench En.MC,B=2,048 +5.24[−2.18,+12.23] 0.3779
S19

Table S15.RULER-MQ with every key store(macro score ×100 , 400 questions per entry, B=2,048 ). The best text retriever is the text
retriever with the highest macro score in the column. It is BM25 + lexical density for Llama 32k and for Qwen2.5, and BM25 + dense for
Llama 64k and 128k.∆is the first-named minus the second method, with the 95% CI below.∗marks Holmp <0.05(Appendix G).
Llama-3.1-8B-Instruct Qwen2.5-7B-Instruct (YaRN)
Method 32k 64k 128k 32k 64k 128k
BM25, same selector 67.7 65.3 66.0 64.0 62.9 62.4
HeadMem, exact keys (3,584 B/token) 75.2 74.0 72.0 66.9 64.6 65.7
HeadMem, SAE-32 (1,792 B/token) 74.8 73.4 73.1 67.3 64.9 64.5
HeadMem, PQ-32 (448 B/token) 74.0 71.6 72.1 66.6 65.5 60.9
HeadMem+BM25, SAE-32 76.3 75.3 74.2 71.2 70.3 69.1
HeadMem+BM25, PQ-32 76.0 72.9 73.9 72.1 69.9 68.2
SAE-32 codes: HeadMem (SAE-32) minus X
BM25, same selector+7.09∗+8.10∗+7.05∗+3.30 +1.98 +2.17
[+3.70,+10.61] [+5.54,+10.62] [+4.35,+9.91] [−1.02,+7.80] [−1.34,+5.24] [−1.11,+5.67]
best text retriever+1.75 +3.86 +0.57−1.55−2.44−3.33
[−0.64,+4.28] [+0.61,+7.16] [−2.24,+3.34] [−3.95,+1.09] [−4.94,−0.12] [−6.71,−0.10]
FullKV−8.99−7.06 +3.67−4.54 +2.25 +8.75
[−11.53,−6.41] [−9.84,−4.42] [+0.46,+6.99] [−8.38,−0.78] [−1.57,+6.01] [+5.54,+11.88]
exact keys−0.40−0.69 +1.10 +0.40 +0.30−1.16
[−1.60,+0.78] [−2.89,+1.10] [−0.51,+2.71] [−2.58,+3.19] [−1.93,+2.55] [−3.31,+0.71]
HeadMem+BM25 (SAE-32)−1.56−1.94−1.07−3.88∗−5.38∗−4.56
[−3.00,−0.12] [−4.25,+0.12] [−3.65,+1.50] [−5.88,−1.88] [−8.44,−2.50] [−7.44,−1.81]
PQ-32 codes
HeadMem minus best text retriever+0.99 +2.11−0.41−2.31−1.80−6.94∗
[−1.44,+3.56] [−0.81,+5.14] [−3.19,+2.30] [−5.33,+0.88] [−4.38,+1.02] [−10.79,−3.16]
HeadMem+BM25 minus HeadMem+2.00 +1.25 +1.81 +5.56∗+4.38∗+7.31∗
[−0.50,+4.31] [−0.06,+2.62] [+0.06,+3.75] [+2.56,+8.38] [+2.00,+6.81] [+4.38,+10.25]
I.3. LongBench QA
Table S16 compares the key stores on LongBench QA. On Llama, HeadMem with SAE-32 codes is not significantly different
from BM25 ( +0.78 [−1.23 ,+2.83 ]) or from the three fusions. It scores above the S3-Attention-style index fused with BM25
(+2.33 [+0.26 ,+4.51 ]). It significantly exceeds that index alone ( +6.25 [+3.85 ,+8.71 ], Holm p= 0.0032 ). On Mistral it is not
significantly different from BM25, BM25 chunk filling or the three fusions. Dense RAG scores significantly higher ( −3.31 ,
Holm p= 0.0302 ) and FullKV scores higher ( −2.87 [−4.97 ,−0.82 ], Holm p= 0.0675 ). Exact keys do no better (35.71). On
Qwen2 it is not significantly different from FullKV or any text retriever (CIs include zero). The same holds for HeadMem
with PQ-32 codes (Table 2 and Appendix R).
Table S16.LongBench QA with every key store(macro F1 ×100 , six QA tasks, 920 test examples per model, B=2,048 for retrieval
methods). FullKV middle-truncates to the window. ∆is the first-named minus the second method, with 95% CI.∗marks Holm p <0.05 .
n/r marks entries that were not run.
Method Llama-3.1-8B Mistral-7B Qwen2-7B
FullKV 44.97 38.95 37.93
BM25, same selector 39.88 36.77 37.53
Dense RAG + reranker 43.14 39.40 39.43
HeadMem, exact keys 42.89 35.71 38.91
HeadMem, SAE-32 40.66 36.08 38.14
HeadMem, PQ-32 41.93 35.56 37.93
HeadMem+BM25, SAE-32 40.34 36.58 38.78
HeadMem+BM25, PQ-32 41.17 36.20 38.69
SAE-32 codes: HeadMem (SAE-32) minus X
BM25, same selector+0.78[−1.23,+2.83]−0.69[−2.96,+1.57]+0.61[−1.12,+2.31]
dense RAG−2.48[−4.54,−0.40]−3.31∗[−5.54,−1.30]−1.29[−3.33,+0.66]
FullKV−4.31∗[−6.43,−2.25]−2.87[−4.97,−0.82]+0.22[−1.79,+2.23]
exact keys−2.23∗[−3.65,−0.87]+0.37[−0.83,+1.61]−0.77[−2.00,+0.43]
HeadMem+BM25 (SAE-32)+0.31[−1.57,+2.12]−0.49[−2.43,+1.40]−0.64[−2.05,+0.85]
PQ-32 codes
HeadMem minus HeadMem+BM25+0.76[−0.91,+2.52]−0.64[−2.51,+1.21]−0.76[−2.50,+0.91]
HeadMem+BM25 minus dense RAG−1.97[−3.76,−0.06]−3.20∗[−5.46,−1.16]−0.75[−2.63,+1.20]
S20

J. Codec agreement on test episodes
Section 4.4 compares key codecs on development episodes. Table S17 gives the paired test differences of HeadMem with
PQ-32 codes minus exact bf16 keys and minus SAE-32 codes. The heads, selector, budget and paired bootstrap are the same
as in Section 4. PQ-32 is significantly below exact keys only on Qwen2.5-7B at 128k ( −4.78 [−7.94 ,−1.76 ], Holm p= 0.0410 ).
It uses one eighth of the bytes of exact keys. In the other eight comparisons no difference is significant, and seven of their CIs
include zero. The intervals bound a possible loss rather than establish equivalence. On Llama-3.1-8B RULER-MQ, PQ-32
minus SAE-32 is −0.76 [−2.38 ,+0.85 ],−1.75 [−3.88 ,+0.26 ]and−0.99 [−2.86 ,+0.86 ]points at 32k, 64k and 128k. On LongBench
QA it is +1.27 [−0.31 ,+2.90 ],−0.52 [−1.83 ,+0.81 ]and−0.22 [−1.60 ,+1.16 ]for Llama-3.1-8B, Mistral-7B and Qwen2-7B. Every
one of these CIs includes zero. On Qwen2.5-7B RULER-MQ it is −0.76 [−3.74 ,+2.05 ]and+0.64 [−2.77 ,+4.03 ]at 32k and 64k,
with CIs that include zero. At 128k it is−3.61[−6.44,−0.79](Holmp= 0.1720).
Table S17.Key stores on test.The table gives paired differences of HeadMem with PQ-32 codes (448 B per token) minus exact bf16 keys
(3,584 B) and minus SAE-32 codes (1,792 B). Each difference comes with its 95% CI and Holm p. RULER-MQ uses 10 episodes per family
and length. LongBench uses 920 examples per model.
PQ-32−exact keys PQ-32−SAE-32
Benchmark Setting∆95% CI Holmp∆95% CI Holmp
RULER-MQ Llama, 32k−1.16[−2.79,+0.47] 1.0000−0.76[−2.38,+0.85] 1.0000
RULER-MQ Llama, 64k−2.44[−4.53,−0.34] 0.3042−1.75[−3.88,+0.26] 0.5079
RULER-MQ Llama, 128k+0.11[−1.57,+1.73] 1.0000−0.99[−2.86,+0.86] 1.0000
RULER-MQ Qwen2.5, 32k−0.36[−3.44,+2.84] 1.0000−0.76[−3.74,+2.05] 1.0000
RULER-MQ Qwen2.5, 64k+0.94[−2.38,+4.10] 1.0000+0.64[−2.77,+4.03] 1.0000
RULER-MQ Qwen2.5, 128k−4.78∗[−7.94,−1.76] 0.0410−3.61[−6.44,−0.79] 0.1720
LongBench QA Llama−0.96[−2.49,+0.59] 1.0000+1.27[−0.31,+2.90] 0.9335
LongBench QA Mistral−0.15[−1.41,+1.16] 1.0000−0.52[−1.83,+0.81] 1.0000
LongBench QA Qwen2−0.99[−2.43,+0.36] 1.0000−0.22[−1.60,+1.16] 1.0000
K. Full LongBench results
Table S18 gives every task behind Table 2b, for every key store that was run. Table S19 gives every paired difference of
HeadMem and HeadMem+BM25 with PQ-32 codes. Table S20 gives every paired difference of HeadMem with SAE-32
codes.
On Llama, HeadMem (PQ-32) scores above BM25 ( ∆ = +2.05 , 95% CI [ +0.07 ,+4.10 ]). It is not significantly different
from dense RAG and the three fusions. It significantly exceeds the S3-Attention-style index alone ( +7.52 , Holm p= 0.0032 )
and fused with BM25 ( +3.60 , Holm p= 0.0090 ). PQ-32 codes (41.93) are not significantly different from exact keys (42.89)
or from SAE-32 codes (40.66) (Table S17). On Qwen2-7B, HeadMem (PQ-32) at 2,048 tokens scores 37.93, as does FullKV
on the middle-truncated context ( ∆ =−0.00 , CI [−2.09 ,+1.97 ]). HeadMem is not significantly different from any text
retriever. FullKV on Mistral-7B scores 38.95. This is below dense RAG + reranker (39.40) and above every other method
in the Mistral block. Per task, FullKV is highest on NarrativeQA (25.4, against 13.3–20.6 for the retrieval methods) and
on Qasper (38.7, against at most 37.9). HeadMem (PQ-32) scores 35.56 on Mistral-7B, and SAE-32 codes and exact keys
give 36.08 and 35.71. Its CIs against BM25, chunk filling and the three fusions include zero. FullKV scores significantly
higher ( ∆ =−3.38 , 95% CI [ −5.50 ,−1.25 ], Holm p= 0.0082 ), and so does dense RAG + reranker ( ∆ =−3.83 , Holm
p= 0.0082).
L. RULER-MQ beyond the context window
Table S21 gives every family cell and paired difference at 256k, 512k and 1M tokens. The setting is Llama-3.1-8B-Instruct
with 3 test episodes per family and 120 questions per length. With PQ-32 codes, HeadMem scores above dense RAG at every
length (CIs exclude zero). It is not significantly different from BM25 at any of the three lengths ( +4.25 ,−3.58 and−3.50 ,
with CIs that include zero). HeadMem+BM25 significantly exceeds BM25 at 256k ( +8.83 , Holm p= 0.0140 ) and scores
above dense RAG at every length (CIs exclude zero). It is not significantly different from BM25 + dense, the strongest text
retriever, at 256k and 1M ( +0.25 and−3.54 ). SAE-32 codes hold at 256k (66.8) but degrade at 1M (39.4, with variable
tracking at 0.0 and multi-value NIAH at 26.0). At this length, PQ-32 holds (60.7), and PQ-32 −SAE-32 is +21.33 (95%
CI [+11.33 ,+33.83 ]). This is one reason PQ-32 is the default codec. Figure S1 plots the macro scores of Tables 1 and S21
against the context length.
S21

Table S18.LongBench QA, every task(F1 ×100 , 920 test examples per model). FullKV middle-truncates to the window. Every other
method readsB=2,048context tokens. Appendices H.2 and F.1 discuss the two-head variant and the heads detected without QA.
Method 2WikiMQA HotpotQA MultiFieldQA-en MuSiQue NarrativeQA Qasper Macro
Llama-3.1-8B-Instruct
FullKV 49.8 56.1 57.1 33.1 27.5 46.1 44.97
BM25, same selector 40.7 52.6 54.9 29.3 18.1 43.7 39.88
BM25, chunk filling 43.6 55.0 56.3 28.2 18.7 43.4 40.87
Dense RAG + reranker 48.2 56.1 55.8 32.8 21.0 44.8 43.14
BM25 + dense 40.7 56.9 55.7 32.7 17.6 42.8 41.06
BM25 + lexical density 42.2 55.1 56.0 27.8 18.4 42.9 40.40
BM25 + BGE-M3 43.2 53.0 56.3 31.0 21.3 43.4 41.37
S3-Attention-style index 36.8 46.5 41.6 25.7 18.7 37.1 34.41
S3-Attention-style index + BM25 39.7 49.6 50.2 27.8 19.9 42.7 38.33
S3-Attention-style, deeper layers, + BM25 37.9 49.6 51.5 30.0 19.9 43.1 38.68
S3-Attention-style, layer 0, + BM25 40.7 53.9 53.7 29.8 21.9 42.7 40.45
HeadMem, exact keys 47.4 56.7 55.7 31.7 20.6 45.3 42.89
HeadMem, SAE-32 45.8 52.7 54.0 29.9 18.4 43.1 40.66
HeadMem+BM25, SAE-32 40.9 55.4 54.4 29.8 17.4 44.2 40.34
HeadMem, PQ-32 44.7 55.2 54.8 33.5 20.1 43.2 41.93
HeadMem+BM25, PQ-32 42.7 57.1 54.5 30.2 18.8 43.7 41.17
HeadMem-2 45.4 53.0 54.4 27.8 18.5 42.9 40.33
HeadMem-2+BM25 45.5 54.8 56.9 29.3 16.9 42.7 41.03
HeadMem, heads detected without QA 41.8 53.4 48.7 33.4 19.5 41.4 39.72
HeadMem+BM25, heads detected without QA 43.2 55.7 54.7 33.1 19.4 41.5 41.26
Mistral-7B-Instruct-v0.3
FullKV 38.3 51.6 51.4 28.3 25.4 38.7 38.95
BM25, same selector 41.3 52.0 49.7 25.0 17.4 35.3 36.77
BM25, chunk filling 39.8 53.5 52.2 25.5 16.9 35.7 37.26
Dense RAG + reranker 45.6 52.2 50.9 29.3 20.6 37.9 39.40
BM25 + dense 42.3 52.0 50.7 25.9 17.7 36.9 37.59
BM25 + lexical density 39.7 50.7 51.4 28.6 17.0 35.9 37.25
BM25 + BGE-M3 40.4 50.8 49.4 25.6 16.0 37.1 36.54
S3-Attention-style index 36.2 37.4 34.8 19.8 13.3 27.2 28.13
HeadMem, exact keys 38.3 49.6 51.9 23.1 15.4 36.0 35.71
HeadMem, SAE-32 38.1 51.2 49.9 26.1 15.2 35.9 36.08
HeadMem+BM25, SAE-32 39.0 50.2 52.3 26.7 14.8 36.4 36.58
HeadMem, PQ-32 39.8 46.5 50.3 25.7 15.2 36.0 35.56
HeadMem+BM25, PQ-32 37.9 50.4 51.3 25.9 17.2 34.5 36.20
Qwen2-7B-Instruct
FullKV 45.1 43.0 46.8 26.1 22.7 43.9 37.93
BM25, same selector 39.0 50.7 49.4 26.6 18.8 40.7 37.53
BM25, chunk filling 43.6 49.5 50.3 26.2 18.0 42.2 38.30
Dense RAG + reranker 43.7 50.4 49.2 28.2 21.4 43.6 39.43
BM25 + dense 46.4 50.3 51.5 24.6 19.4 39.7 38.65
BM25 + lexical density 46.3 49.1 49.4 28.7 17.7 40.7 38.66
BM25 + BGE-M3 42.6 46.3 49.5 31.7 20.7 40.1 38.49
S3-Attention-style index 41.5 41.4 39.5 16.8 15.2 35.7 31.69
HeadMem, exact keys 44.0 49.8 51.5 29.6 18.2 40.5 38.91
HeadMem, SAE-32 42.2 48.9 49.7 28.8 18.7 40.6 38.14
HeadMem+BM25, SAE-32 44.2 49.4 50.2 29.0 18.0 41.9 38.78
HeadMem, PQ-32 41.5 46.9 50.8 30.0 19.2 39.2 37.93
HeadMem+BM25, PQ-32 45.9 47.5 50.0 29.0 18.5 41.2 38.69
M. NoLiMa
Table 2a summarizes these results in the main text. Appendix B.4 gives the protocol (Llama-3.1-8B-Instruct, 290 samples per
length at 8k, 32k and 128k). At 128k, FullKV middle-truncates each context to the window, which keeps the needle in 0.800
of the samples. Table S22 gives scores, needle presence and every paired difference. HeadMem significantly exceeds BM25 at
every length and dense RAG at 8k (Holm p≤0.0045 ). It is not significantly different from dense RAG at 32k and 128k. It is
not significantly different from the full cache at 8k and 32k ( +3.06 , CI [−2.33 ,+8.44 ], and−0.33 , CI [−5.22 ,+4.61 ]). It
scores above the full cache at 128k ( +3.17 , CI [+0.39 ,+6.00 ], Holm p= 0.0600 ), where the full cache scores 1.4. BM25
fusion lowers HeadMem at every length (Holm-significant). BM25 alone rarely places the needle into its selection (presence
0.162, 0.000 and 0.007, against 0.731, 0.355 and 0.079 for HeadMem). HeadMem-2 keeps the top two heads (32 B per token).
It scores 16.6, 5.9 and 1.7 at 8k, 32k and 128k (needle presence 0.366, 0.114 and 0.017). With BM25, it scores 12.1, 6.6 and
0.0. HeadMem with all 16 heads and no fusion scores 34.8, 17.9 and 5.5. Associative retrieval thus needs more than the two
layer-2 heads.
S22

Table S19.Paired differences on LongBench QA, PQ-32 codes.The columns give HeadMem minus X and HeadMem+BM25 minus
X per example. Each difference has a 95% bootstrap CI (4,000 resamples, stratified by task) and a Holm pwithin each model.∗marks
p <0.05. The table continues with Mistral and Qwen2 below.
HeadMem (PQ-32)−X HeadMem+BM25 (PQ-32)−X
X∆95% CI Holmp∆95% CI Holmp
Llama-3.1-8B-Instruct
FullKV−3.04∗[−5.06,−0.98] 0.0330−3.80∗[−5.95,−1.59] 0.0032
BM25+2.05[+0.07,+4.10] 0.3949+1.29[−0.50,+3.18] 1.0000
BM25, chunk filling+1.06[−0.69,+2.92] 1.0000+0.30[−1.30,+1.90] 1.0000
Dense RAG−1.21[−3.07,+0.74] 1.0000−1.97[−3.76,−0.06] 0.3774
BM25 + dense+0.86[−1.08,+2.91] 1.0000+0.10[−1.75,+2.03] 1.0000
BM25 + lex. density+1.53[−0.31,+3.36] 0.9335+0.77[−0.85,+2.36] 1.0000
BM25 + BGE-M3+0.56[−1.39,+2.59] 1.0000−0.20[−2.05,+1.73] 1.0000
S3-Att.-style index+7.52∗[+5.07,+10.04] 0.0032+6.76∗[+4.29,+9.22] 0.0032
S3-Att.-style + BM25+3.60∗[+1.59,+5.73] 0.0090+2.84∗[+0.87,+4.80] 0.0302
HeadMem, exact keys−0.96[−2.49,+0.59] 1.0000−1.72[−3.55,+0.07] 0.5466
HeadMem, SAE-32+1.27[−0.31,+2.90] 0.9335+0.51[−1.31,+2.40] 1.0000
HeadMem+BM25, SAE-32+1.58[−0.23,+3.47] 0.9335+0.82[−0.49,+2.16] 1.0000
HeadMem, PQ-32 –−0.76[−2.52,+0.91] 1.0000
HeadMem+BM25, PQ-32+0.76[−0.91,+2.52] 1.0000 –
Mistral-7B-Instruct-v0.3
FullKV−3.38∗[−5.50,−1.25] 0.0082−2.75[−4.97,−0.57] 0.1200
BM25−1.21[−3.51,+1.08] 1.0000−0.57[−2.55,+1.40] 1.0000
BM25, chunk filling−1.70[−3.97,+0.60] 0.9218−1.06[−2.91,+0.80] 1.0000
Dense RAG−3.83∗[−6.01,−1.71] 0.0082−3.20∗[−5.46,−1.16] 0.0467
BM25 + dense−2.02[−4.22,+0.18] 0.5736−1.39[−3.42,+0.59] 1.0000
BM25 + lex. density−1.68[−3.81,+0.41] 0.9218−1.04[−2.77,+0.62] 1.0000
BM25 + BGE-M3−0.98[−3.04,+1.21] 1.0000−0.34[−2.14,+1.44] 1.0000
S3-Att.-style index+7.44∗[+5.07,+9.80] 0.0030+8.07∗[+5.62,+10.43] 0.0030
HeadMem, exact keys−0.15[−1.41,+1.16] 1.0000+0.49[−1.31,+2.31] 1.0000
HeadMem, SAE-32−0.52[−1.83,+0.81] 1.0000+0.12[−1.72,+1.99] 1.0000
HeadMem+BM25, SAE-32−1.01[−2.98,+0.92] 1.0000−0.38[−1.67,+0.88] 1.0000
HeadMem, PQ-32 –+0.64[−1.21,+2.51] 1.0000
HeadMem+BM25, PQ-32−0.64[−2.51,+1.21] 1.0000 –
Qwen2-7B-Instruct
FullKV−0.00[−2.09,+1.97] 1.0000+0.76[−1.30,+2.80] 1.0000
BM25+0.40[−1.42,+2.13] 1.0000+1.16[−0.53,+2.81] 1.0000
BM25, chunk filling−0.37[−2.20,+1.41] 1.0000+0.38[−1.29,+2.08] 1.0000
Dense RAG−1.50[−3.45,+0.44] 1.0000−0.75[−2.63,+1.20] 1.0000
BM25 + dense−0.73[−2.55,+1.03] 1.0000+0.03[−1.62,+1.77] 1.0000
BM25 + lex. density−0.74[−2.70,+1.22] 1.0000+0.02[−1.64,+1.68] 1.0000
BM25 + BGE-M3−0.56[−2.51,+1.35] 1.0000+0.20[−1.46,+1.82] 1.0000
S3-Att.-style index+6.23∗[+3.73,+8.59] 0.0030+6.99∗[+4.60,+9.27] 0.0030
HeadMem, exact keys−0.99[−2.43,+0.36] 1.0000−0.23[−1.87,+1.46] 1.0000
HeadMem, SAE-32−0.22[−1.60,+1.16] 1.0000+0.54[−1.09,+2.19] 1.0000
HeadMem+BM25, SAE-32−0.86[−2.51,+0.82] 1.0000−0.10[−1.43,+1.27] 1.0000
HeadMem, PQ-32 –+0.76[−0.91,+2.50] 1.0000
HeadMem+BM25, PQ-32−0.76[−2.50,+0.91] 1.0000 –
S23

Table S20.Paired differences on LongBench QA, HeadMem with SAE-32 codes(HeadMem (SAE-32) minus X). The columns are as in
Table S19.
X∆95% CI Holmp
Llama-3.1-8B-Instruct
FullKV−4.31∗[−6.43,−2.25] 0.0032
BM25+0.78[−1.23,+2.83] 1.0000
BM25, chunk filling−0.21[−2.13,+1.79] 1.0000
Dense RAG−2.48[−4.54,−0.40] 0.2224
BM25 + dense−0.41[−2.48,+1.75] 1.0000
BM25 + lex. density+0.26[−1.69,+2.24] 1.0000
BM25 + BGE-M3−0.71[−2.81,+1.41] 1.0000
S3-Att.-style index+6.25∗[+3.85,+8.71] 0.0032
S3-Att.-style + BM25+2.33[+0.26,+4.51] 0.3374
HeadMem, exact keys−2.23∗[−3.65,−0.87] 0.0192
HeadMem+BM25, SAE-32+0.31[−1.57,+2.12] 1.0000
HeadMem, PQ-32−1.27[−2.90,+0.31] 0.9798
HeadMem+BM25, PQ-32−0.51[−2.40,+1.31] 1.0000
Mistral-7B-Instruct-v0.3
FullKV−2.87[−4.97,−0.82] 0.0675
BM25−0.69[−2.96,+1.57] 1.0000
BM25, chunk filling−1.18[−3.35,+1.05] 1.0000
Dense RAG−3.31∗[−5.54,−1.30] 0.0302
BM25 + dense−1.50[−3.75,+0.60] 1.0000
BM25 + lex. density−1.16[−3.21,+0.90] 1.0000
BM25 + BGE-M3−0.46[−2.58,+1.58] 1.0000
S3-Att.-style index+7.96∗[+5.55,+10.31] 0.0030
HeadMem, exact keys+0.37[−0.83,+1.61] 1.0000
HeadMem+BM25, SAE-32−0.49[−2.43,+1.40] 1.0000
HeadMem, PQ-32+0.52[−0.81,+1.83] 1.0000
HeadMem+BM25, PQ-32−0.12[−1.99,+1.72] 1.0000
Qwen2-7B-Instruct
FullKV+0.22[−1.79,+2.23] 1.0000
BM25+0.61[−1.12,+2.31] 1.0000
BM25, chunk filling−0.16[−1.96,+1.60] 1.0000
Dense RAG−1.29[−3.33,+0.66] 1.0000
BM25 + dense−0.51[−2.22,+1.16] 1.0000
BM25 + lex. density−0.52[−2.28,+1.29] 1.0000
BM25 + BGE-M3−0.35[−2.32,+1.59] 1.0000
S3-Att.-style index+6.45∗[+4.10,+8.73] 0.0030
HeadMem, exact keys−0.77[−2.00,+0.43] 1.0000
HeadMem+BM25, SAE-32−0.64[−2.05,+0.85] 1.0000
HeadMem, PQ-32+0.22[−1.16,+1.60] 1.0000
HeadMem+BM25, PQ-32−0.54[−2.19,+1.09] 1.0000
beyond the window (3 episodes)Llama-3.1-8B (128k window)Qwen2.5-7B, YaRN (128k window)
32k64k128k256k512k1M32k64k128k5055606570758085
context length (tokens)RULER-MQ scoreFullKVHeadMem+BM25HeadMemBM25+denseBM25+lex. densityDense RAGBM25
Figure S1.RULER-MQ score against context length(macro score). Each family has 10 test episodes up to 128k and 3 beyond. Qwen2.5
FullKV uses the episodes of Table 1. FullKV stops at the window. HeadMem and the text retrievers read B=2,048 tokens at every length.
S24

Table S21.RULER-MQ beyond the window(Llama-3.1-8B-Instruct, 3 test episodes per family and length, B=2,048 ). The top block
gives the score per family, the macro score and the macro presence. The bottom block gives paired differences (first-named minus X) with
95% CI and Holmp.∗marksp <0.05.
Method NIAH-MK NIAH-MV QA-Hotpot QA-SQuAD VT Macro Presence
256k tokens
BM25, same selector 87.5 88.5 54.2 54.2 18.3 60.5 0.778
BM25, chunk filling 87.5 90.6 50.0 54.2 18.3 60.1 0.782
Dense RAG + reranker 70.8 71.9 58.3 66.7 25.0 58.5 0.725
BM25 + dense 87.5 90.6 58.3 66.7 42.5 69.1 0.866
BM25 + lexical density 100.0 95.8 58.3 66.7 20.0 68.2 0.830
HeadMem, SAE-32 100.0 95.8 50.0 66.7 21.7 66.8 0.811
HeadMem+BM25, SAE-32 95.8 92.7 62.5 62.5 25.0 67.7 0.832
HeadMem, PQ-32 100.0 94.8 50.0 54.2 25.0 64.8 0.798
HeadMem+BM25, PQ-32 100.0 92.7 58.3 70.8 25.0 69.4 0.840
512k tokens
BM25, same selector 95.8 88.5 54.2 83.3 19.2 68.2 0.770
BM25, chunk filling 95.8 89.6 54.2 87.5 19.2 69.2 0.770
Dense RAG + reranker 70.8 52.1 50.0 83.3 23.3 55.9 0.646
BM25 + dense 95.8 90.6 58.3 83.3 44.2 74.5 0.895
BM25 + lexical density 100.0 97.9 50.0 91.7 20.0 71.9 0.798
HeadMem, SAE-32 100.0 95.8 50.0 75.0 0.8 64.3 0.718
HeadMem+BM25, SAE-32 100.0 95.8 50.0 87.5 20.0 70.7 0.748
HeadMem, PQ-32 95.8 94.8 41.7 75.0 15.8 64.6 0.723
HeadMem+BM25, PQ-32 100.0 96.9 50.0 83.3 20.0 70.0 0.782
1M tokens
BM25, same selector 91.7 92.7 37.5 79.2 20.0 64.2 0.748
BM25, chunk filling 91.7 92.7 41.7 79.2 20.0 65.0 0.757
Dense RAG + reranker 66.7 63.5 37.5 70.8 16.7 51.0 0.651
BM25 + dense 91.7 93.8 45.8 70.8 40.8 68.6 0.858
BM25 + lexical density 100.0 96.9 41.7 75.0 20.0 66.7 0.773
HeadMem, SAE-32 66.7 26.0 37.5 66.7 0.0 39.4 0.469
HeadMem+BM25, SAE-32 91.7 80.2 37.5 75.0 20.0 60.9 0.725
HeadMem, PQ-32 100.0 96.9 37.5 54.2 15.0 60.7 0.705
HeadMem+BM25, PQ-32 95.8 96.9 41.7 70.8 20.0 65.0 0.765
∆(95% CI, Holmp) 256k 512k 1M
HeadMem (PQ-32)−X
BM25, same selector+4.25[−0.75,+9.25], 1.0000−3.58[−7.25,+0.25], 0.7991−3.50[−6.83,+0.25], 1.0000
BM25, chunk filling+4.67[−0.58,+9.67], 1.0000−4.62[−10.38,+1.12], 0.7991−4.33[−8.08,−0.58], 1.0000
Dense RAG + reranker+6.25[+1.25,+11.54], 1.0000+8.71[+3.37,+14.25], 0.7991+9.67[+2.17,+16.88], 0.9014
BM25 + dense−4.33[−9.33,+0.46], 1.0000−9.83[−13.33,−6.17], 0.1416−7.88[−13.88,−1.46], 0.6923
BM25 + lexical density−3.38[−8.38,+1.00], 1.0000−7.29∗[−9.83,−4.83], 0.0128−6.00[−9.33,−3.50], 0.1016
HeadMem+BM25, PQ-32−4.58[−7.71,−1.88], 0.9599−5.42[−9.37,−1.21], 0.1895−4.33[−10.58,+1.29], 1.0000
HeadMem, SAE-32−2.04[−6.83,+1.00], 1.0000+0.29[−2.00,+2.62], 0.9097+21.33[+11.33,+33.83], 0.3745
HeadMem+BM25, SAE-32−2.92[−7.08,+1.87], 1.0000−6.04[−9.12,−3.04], 0.0532−0.17[−5.17,+4.83], 1.0000
HeadMem+BM25 (PQ-32)−X
BM25, same selector+8.83∗[+5.33,+12.37], 0.0140+1.83[−2.54,+6.17], 1.0000+0.83[−5.21,+6.67], 1.0000
BM25, chunk filling+9.25∗[+5.92,+12.58], 0.0128+0.79[−5.42,+6.63], 1.0000+0.00[−6.46,+6.04], 1.0000
Dense RAG + reranker+10.83[+6.67,+14.79], 0.0894+14.12[+8.29,+20.12], 0.2984+14.00[+7.58,+20.67], 0.1134
BM25 + dense+0.25[−3.50,+4.00], 1.0000−4.42[−8.42,−0.42], 1.0000−3.54[−11.00,+3.29], 1.0000
BM25 + lexical density+1.21[−1.92,+3.29], 1.0000−1.88[−5.42,+1.46], 1.0000−1.67[−6.04,+2.50], 1.0000
HeadMem, PQ-32+4.58[+1.88,+7.71], 0.5999+5.42[+1.21,+9.37], 0.2984+4.33[−1.29,+10.58], 1.0000
HeadMem, SAE-32+2.54[−1.29,+6.29], 1.0000+5.71[+1.33,+9.83], 0.5027+25.67[+14.42,+39.21], 0.0872
HeadMem+BM25, SAE-32+1.67[−1.67,+5.00], 1.0000−0.62[−2.29,+0.42], 1.0000+4.17[−1.67,+10.00], 1.0000
HeadMem (SAE-32)−X
BM25, same selector+6.29[+1.29,+11.29], 0.5627−3.88[−6.50,−1.17], 0.6815−24.83∗[−35.04,−16.29], 0.0246
BM25, chunk filling+6.71[+1.33,+11.71], 0.4552−4.92[−9.58,−0.46], 0.6815−25.67∗[−35.88,−17.12], 0.0168
Dense RAG + reranker+8.29[+3.29,+13.46], 0.7481+8.42[+3.83,+13.83], 0.6815−11.67[−23.54,−0.62], 0.1336
BM25 + dense−2.29[−7.46,+2.67], 1.0000−10.12[−12.67,−7.38], 0.4044−29.21∗[−40.67,−18.58], 0.0246
BM25 + lexical density−1.33[−4.38,+1.00], 1.0000−7.58[−9.25,−6.33], 0.1216−27.33∗[−39.83,−17.54], 0.0168
HeadMem, PQ-32+2.04[−1.00,+6.83], 1.0000−0.29[−2.62,+2.00], 0.9097−21.33[−33.83,−11.33], 0.1070
HeadMem+BM25, PQ-32−2.54[−6.29,+1.29], 1.0000−5.71[−9.83,−1.33], 0.4190−25.67∗[−39.21,−14.42], 0.0327
HeadMem+BM25, SAE-32−0.88[−4.83,+2.92], 1.0000−6.33[−9.71,−3.00], 0.3339−21.50∗[−32.12,−11.71], 0.0246
S25

Table S22.NoLiMa(Llama-3.1-8B-Instruct, 290 samples per length, B=2,048 ). Each cell gives the score ( ×100 ) / needle presence of
the selection. FullKV reads the whole context. At 128k it is middle-truncated to the window, with presence 0.800. Paired differences are
HeadMem minus X. They are averaged within each needle entry and then over entries, so they are not the difference of the per-sample scores
above. Each difference has a 95% bootstrap CI and a Holmpwithin each length.∗marksp <0.05. n/r means not run.
Method 8k 32k 128k
FullKV 31.7 / 1.000 15.5 / 1.000 1.4 / 0.800
BM25, same selector 9.0 / 0.162 0.3 / 0.000 0.3 / 0.007
Dense RAG + reranker 20.7 / 0.362 9.3 / 0.155 4.8 / 0.062
HeadMem (PQ-32) 34.8 / 0.731 17.9 / 0.355 5.5 / 0.079
HeadMem+BM25 21.4 / 0.455 8.3 / 0.134 0.0 / 0.010
∆HeadMem−BM25+24.22∗[+18.89,+29.67], 0.0010+14.61∗[+11.17,+18.61], 0.0010+4.11∗[+1.72,+6.72], 0.0015
∆HeadMem−dense RAG+10.61∗[+4.67,+16.61], 0.0045+3.44[−1.50,+8.61], 0.4784−1.94[−5.83,+1.67], 0.3527
∆HeadMem−FullKV+3.06[−2.33,+8.44], 0.2962−0.33[−5.22,+4.61], 0.9178+3.17[+0.39,+6.00], 0.0600
∆HeadMem−HeadMem+BM25+12.11∗[+7.89,+16.33], 0.0010+8.00∗[+4.67,+11.67], 0.0010+4.61∗[+2.44,+7.06], 0.0010
S26

N. Natural-text QA families of RULER-MQ
The SQuAD and HotpotQA families of RULER-MQ embed real paragraphs of the two datasets among distractor paragraphs.
They ask question-specific questions (Appendix B.2). The three other families use synthetic needles. Table S23 reports
the macro score of the two QA families, which is their mean, for every model. It uses the test episodes of the main tables.
Llama-3.1-8B and Qwen2.5-7B have 10 episodes per family and length, with 160 questions per length. Mistral-7B and
Qwen2-7B have 6, with 96 questions per length. Table S24 gives the paired differences, with episodes bootstrapped within
family. Itspis the two-sided sign-flippwithout multiplicity adjustment.
Table S23.RULER-MQ, natural-text QA families only(macro score over SQuAD and HotpotQA, ×100 ). Every method but FullKV
readsB=2,048tokens. – marks a cell that was not run, or one beyond the window for FullKV .
Llama-3.1-8B Qwen2.5-7B Mistral-7B Qwen2-7B
Method 32k 64k 128k 32k 64k 128k 32k 64k 128k 32k 64k 128k
FullKV 73.8 70.0 60.0 63.1 55.6 47.5 64.6 21.9 20.8 64.6 35.4 12.5
BM25, same selector 67.5 65.0 63.1 61.2 62.5 63.1 60.4 63.5 61.5 57.3 64.6 60.4
Dense RAG + reranker 78.8 70.6 73.1 65.6 70.6 66.9 63.5 57.3 64.6 71.9 67.7 64.6
BM25 + dense 69.4 65.6 65.0 58.8 61.9 60.6 61.5 57.3 63.5 60.4 65.6 60.4
BM25 + lexical density 74.4 68.1 66.2 66.9 66.2 66.9 61.5 61.5 63.5 66.7 66.7 60.4
REFORM-style 72.5 62.5 63.1 67.5 61.9 65.6 – – – – – –
S3-Hybrid 64.4 66.2 64.4 60.6 60.6 59.4 – – – – – –
HeadMem-2 73.1 63.8 66.2 13.8 13.1 10.6 – – – – – –
HeadMem 70.6 65.6 65.0 62.5 59.4 53.1 58.3 28.1 30.2 60.4 61.5 60.4
HeadMem+BM25 74.4 68.1 69.4 70.0 66.9 66.2 60.4 59.4 60.4 62.5 67.7 57.3
Table S24.Paired differences on the natural-text QA families.Each cell gives the first-named minus the second method, with a 95%
bootstrap CI and the unadjusted two-sided sign-flipp.
Model Contrast 32k 64k 128k
Llama-3.1-8B HeadMem+BM25−Dense RAG + reranker−4.38[−10.62,+1.88], 0.3327−2.50[−5.62,+0.62], 0.2872−3.75[−9.38,+2.50], 0.3439
HeadMem+BM25−BM25, same selector+6.88[+0.62,+13.12], 0.0815+3.12[−1.25,+6.88], 0.2672+6.25[+1.88,+10.62], 0.0355
HeadMem+BM25−FullKV+0.62[−3.75,+5.00], 1.0000−1.88[−7.50,+3.12], 0.6563+9.38[+2.50,+16.25], 0.0235
HeadMem−Dense RAG + reranker−8.12[−14.38,−1.88], 0.0660−5.00[−9.38,−0.62], 0.0957−8.12[−15.00,−1.88], 0.0365
HeadMem−BM25, same selector+3.12[−3.75,+9.38], 0.4846+0.62[−3.75,+5.00], 1.0000+1.88[−3.75,+7.50], 0.6653
Qwen2.5-7B HeadMem+BM25−Dense RAG + reranker+4.38[−3.12,+11.25], 0.3489−3.75[−8.12,+0.00], 0.1602−0.62[−8.75,+6.88], 1.0000
HeadMem+BM25−BM25, same selector+8.75[+0.00,+17.50], 0.0990+4.38[−0.62,+10.00], 0.2192+3.12[−3.75,+10.00], 0.5019
HeadMem+BM25−FullKV+6.88[−0.62,+14.38], 0.1475+11.25[+5.00,+16.88], 0.0067+18.75[+10.62,+26.88], 0.0017
HeadMem−Dense RAG + reranker−3.12[−9.38,+3.12], 0.4531−11.25[−16.88,−6.88], 0.0010−13.75[−23.12,−5.62], 0.0117
HeadMem−BM25, same selector+1.25[−8.75,+11.88], 0.9030−3.12[−8.75,+1.88], 0.4051−10.00[−17.50,−2.50], 0.0322
Mistral-7B HeadMem+BM25−Dense RAG + reranker−3.12[−10.42,+5.21], 0.6498+2.08[−6.25,+9.38], 0.7996−4.17[−11.46,+3.12], 0.4651
HeadMem+BM25−BM25, same selector+0.00[−5.21,+5.21], 1.0000−4.17[−11.46,+3.12], 0.4709−1.04[−11.46,+10.42], 1.0000
HeadMem+BM25−FullKV−4.17[−11.46,+3.12], 0.4754+37.50[+26.04,+51.04], 0.0020+39.58[+28.12,+51.04], 0.0020
HeadMem−Dense RAG + reranker−5.21[−13.54,+4.17], 0.4231−29.17[−39.58,−18.75], 0.0012−34.38[−40.62,−28.12], 0.0010
HeadMem−BM25, same selector−2.08[−7.29,+3.12], 0.7646−35.42[−46.88,−23.96], 0.0020−31.25[−39.58,−21.88], 0.0012
Qwen2-7B HeadMem+BM25−Dense RAG + reranker−9.38[−21.88,+3.12], 0.2312+0.00[−6.25,+5.21], 1.0000−7.29[−13.54,−1.04], 0.1287
HeadMem+BM25−BM25, same selector+5.21[−6.25,+18.75], 0.7186+3.12[−2.08,+8.33], 0.5014−3.12[−9.38,+3.12], 0.5854
HeadMem+BM25−FullKV−2.08[−13.54,+10.42], 0.8755+32.29[+20.83,+42.71], 0.0037+44.79[+36.46,+53.12], 0.0010
HeadMem−Dense RAG + reranker−11.46[−23.96,+1.04], 0.1607−6.25[−15.62,+2.08], 0.3624−4.17[−9.38,+2.08], 0.3534
HeadMem−BM25, same selector+3.12[−9.38,+18.75], 0.8445−3.12[−11.46,+6.25], 0.6763+0.00[−8.33,+8.33], 1.0000
O. LongMemEval-S
Table S25 gives the LongMemEval-S results of Section 4.2. Appendix B.5 gives the protocol. FullKV reads the whole history,
so its recall is 100 by construction. Figure S2 breaks the evidence-turn recall down by question type.
P. InfiniteBench book QA
Appendix B.6 gives the protocol. The model is Llama-3.1-8B-Instruct, and the tasks are En.QA (351 questions) and En.MC
(229 questions) on 86 whole books. Retrieval runs at B=2,048 andB=8,192 . FullKV reads the book middle-truncated to
130,560 tokens. Table S28 gives the results. These questions need global reading of a whole book. The middle-truncated full
cache leads on En.QA (F1 31.70). Dense semantic retrieval leads among the retrieval methods on both tasks. HeadMem is not
S27

temporal-reasoningsingle-session-usersingle-session-preferencesingle-session-assistantmulti-sessionknowledge-update
0.000.250.500.751.00evidence-turn recall of the 2,048 selected tokensHeadMem+BM25HeadMemHeadMem-2Dense RAGBM25Figure S2.LongMemEval-S evidence-turn recall by question type(Llama-3.1-8B-Instruct, B=2,048 ). Within each group the bars are,
from top to bottom, HeadMem+BM25, HeadMem, HeadMem-2, dense RAG and BM25. Table S26 gives the values.
Table S25.LongMemEval-S(Llama-3.1-8B-Instruct, 500 questions). Every method but FullKV reads B=2,048 history tokens. Recall is
the share of evidence turns (sessions) with at least half of an evidence turn’s tokens selected. Answer contained means that the normalized
gold answer is contained in the prediction (470 non-abstention questions). All scores are×100.
Method evidence-turn recall evidence-session recall answer contained questions with evidence
FullKV 100.0 100.0 34.0 479
BM25, same selector 72.5 71.5 38.7 479
Dense RAG + reranker 80.8 79.1 45.3 479
HeadMem-2 70.1 69.5 39.1 479
HeadMem 83.8 81.9 43.0 479
HeadMem+BM25 87.5 85.4 43.2 479
Table S26.LongMemEval-S evidence-turn recall by question type(×100).
Question type BM25, same selector Dense RAG + reranker HeadMem-2 HeadMem HeadMem+BM25
knowledge-update 79.6 88.2 88.0 95.1 97.5
multi-session 63.3 66.9 52.7 76.2 80.2
single-session-assistant 85.7 100.0 66.1 66.1 85.7
single-session-preference 48.3 76.1 51.7 69.4 66.1
single-session-user 84.4 96.1 88.3 96.1 99.2
temporal-reasoning 71.5 75.3 73.9 89.8 88.9
significantly different from BM25 on either task at either budget (CIs include zero). At B=2,048 on En.MC, HeadMem+BM25
scores above BM25 ( +5.24 , 95% CI [ +0.44 ,+10.04 ]). It is not significantly different there from the truncated full cache
(69.87 vs. 64.63) or from dense RAG.
S28

Table S27.LongMemEval-S paired differences(first-named minus second method, ×100 ). The bootstrap resamples questions. The Holm
adjustment runs within each method and metric.
Metric Contrast∆95% CI Holmp
recall HeadMem−BM25, same selector+11.33∗[+7.52,+15.13] 0.0007
recall HeadMem−Dense RAG + reranker+3.08[−0.42,+6.60] 0.0907
recall HeadMem−HeadMem+BM25−3.63∗[−6.05,−1.27] 0.0040
recall HeadMem+BM25−BM25, same selector+14.96∗[+12.09,+17.86] 0.0007
recall HeadMem+BM25−Dense RAG + reranker+6.71∗[+3.87,+9.53] 0.0007
recall HeadMem+BM25−HeadMem+3.63∗[+1.27,+6.05] 0.0020
recall HeadMem-2−BM25, same selector−2.43[−6.02,+1.18] 0.2012
recall HeadMem-2−Dense RAG + reranker−10.68∗[−14.23,−7.16] 0.0010
recall HeadMem-2−HeadMem−13.76∗[−16.67,−10.92] 0.0010
recall HeadMem-2−HeadMem+BM25−17.39∗[−20.35,−14.59] 0.0010
answer HeadMem−BM25, same selector+4.26[+1.06,+7.66] 0.0562
answer HeadMem−Dense RAG + reranker−2.34[−5.53,+0.85] 0.4194
answer HeadMem−HeadMem+BM25−0.21[−3.19,+2.77] 1.0000
answer HeadMem−FullKV+8.94∗[+4.68,+13.19] 0.0010
answer HeadMem+BM25−BM25, same selector+4.47∗[+1.28,+7.45] 0.0202
answer HeadMem+BM25−Dense RAG + reranker−2.13[−5.11,+0.64] 0.3764
answer HeadMem+BM25−HeadMem+0.21[−2.77,+3.19] 1.0000
answer HeadMem+BM25−FullKV+9.15∗[+4.89,+13.19] 0.0010
answer HeadMem-2−BM25, same selector+0.43[−2.98,+3.83] 0.8965
answer HeadMem-2−Dense RAG + reranker−6.17∗[−9.36,−2.98] 0.0050
answer HeadMem-2−HeadMem−3.83[−6.81,−0.85] 0.0680
answer HeadMem-2−HeadMem+BM25−4.04[−7.23,−0.85] 0.0680
answer HeadMem-2−FullKV+5.11[+1.06,+9.15] 0.0680
Table S28.InfiniteBench(Llama-3.1-8B-Instruct, scores ×100 ). En.QA has 351 questions and uses token F1. En.MC has 229 questions
and uses option match. Each cell gives the score / answer presence of the selection. FullKV middle-truncates the book to 130,560 tokens.
Paired differences are per question, with 95% bootstrap CI and Holmpwithin each (task, budget).∗marksp <0.05.
En.QA En.MC
MethodB=2,048B=8,192B=2,048B=8,192
FullKV (truncated) 31.70 / 0.584 64.63 / 0.428
BM25, same selector 13.73 / 0.345 21.51 / 0.493 64.63 / 0.397 72.05 / 0.432
Dense RAG + reranker 17.15 / 0.427 25.07 / 0.513 73.80 / 0.345 76.42 / 0.397
HeadMem (PQ-32) 13.88 / 0.348 20.40 / 0.481 62.88 / 0.358 67.69 / 0.410
HeadMem+BM25 14.33 / 0.379 21.62 / 0.504 69.87 / 0.397 69.43 / 0.419
∆HeadMem−BM25+0.15[−1.88,+2.25]−1.11[−4.00,+1.73]−1.75[−8.30,+4.80]−4.37[−9.61,+0.44]
∆HeadMem−dense RAG−3.27∗[−5.67,−0.84]−4.67∗[−7.22,−2.25]−10.92∗[−17.90,−3.93]−8.73∗[−14.85,−3.06]
∆HeadMem−FullKV−17.82∗[−21.62,−13.97]−11.30∗[−15.02,−7.57]−1.75[−9.17,+5.24]+3.06[−3.49,+9.61]
∆HeadMem−HeadMem+BM25−0.44[−2.38,+1.51]−1.22[−3.59,+1.16]−6.99[−13.10,−0.87]−1.75[−6.99,+3.49]
∆HeadMem+BM25−BM25+0.60[−1.42,+2.73]+0.11[−2.40,+2.64]+5.24[+0.44,+10.04]−2.62[−7.42,+2.18]
∆HeadMem+BM25−dense RAG−2.82[−5.18,−0.49]−3.45∗[−5.78,−1.29]−3.93[−10.04,+2.18]−6.99∗[−12.23,−2.18]
∆HeadMem+BM25−FullKV−17.37∗[−21.11,−13.60]−10.08∗[−13.77,−6.50]+5.24[−2.18,+12.23]+4.80[−1.31,+11.35]
Q. Combining HeadMem with KV compression and dense retrieval
These runs support Section 4.3 and Table 3. All of them reuse the HeadMem index, heads, selector and decoding of the main
results.
KV compression.A kvpress compression method (apress) with default settings compresses the prefilled context to 1,024
entries before any question. For each question, HeadMem selects 1,024 tokens with the lead and tail of the selector scaled to
this budget. These tokens are fed after the compressed cache in 64-token pieces, with positions continuing after the context,
and are followed by the question. The cache is cut back after each answer. The press alone at 1,024 entries uses the same
cache without the selected tokens, and the press at 2,048 entries is its Llama row of Table 1 restricted to the same episodes. At
128k every combined prompt decodes up to 625 positions past the 131,072-position window. Table S29 gives the results.
Dense retrieval.HeadMem+dense mixes the min–max normalized HeadMem score and the bge-small cosine of the 128-
token chunk that contains each position with weight 0.5 each. HeadMem+BM25+dense gives the HeadMem, BM25 and
bge-small scores one third each. HeadMem ∪dense RAG fills half of the budget with HeadMem spans and the rest with
reranked dense RAG chunks in rank order. None of these weights was tuned. The HeadMem, HeadMem+BM25, BM25
S29

Table S29.KV compression + HeadMem(Llama-3.1-8B, RULER-MQ test episodes 0–5 of every family, 240 questions per length, macro
score). A press @ 2,048 keeps 2,048 cache entries, @ 1,024 keeps 1,024, and + HeadMem @ 1,024+1,024 adds the 1,024 tokens HeadMem
selects. Each ∆cell gives the paired difference, its 95% CI and Holm pwithin each length.∗marks Holm p <0.05 . Every row uses the
same episodes.
Method 32k 64k 128k
HeadMem @ 2,048 74.8 72.1 72.4
HeadMem @ 1,024 71.7 68.6 67.0
StreamingLLM @ 2,048 14.1 12.1 6.9
StreamingLLM @ 1,024 9.6 8.5 5.1
StreamingLLM + HeadMem @ 1,024+1,024 71.3 68.1 66.4
SnapKV @ 2,048 12.5 13.4 10.3
SnapKV @ 1,024 8.1 7.9 9.0
SnapKV + HeadMem @ 1,024+1,024 71.6 66.8 68.7
KVzip @ 2,048 57.1 22.3 8.5
KVzip @ 1,024 30.7 12.8 7.6
KVzip + HeadMem @ 1,024+1,024 77.1 69.1 23.5
∆KVzip + HeadMem @ 1,024+1,024−KVzip @ 2,048+22.33∗[+17.60,+26.81] 0.0012+48.04∗[+43.92,+52.12] 0.0012+15.52∗[+10.85,+20.48] 0.0020
∆KVzip + HeadMem @ 1,024+1,024−KVzip @ 1,024+46.46∗[+41.83,+50.71] 0.0012+56.25∗[+52.12,+60.23] 0.0012+15.94∗[+11.69,+20.21] 0.0012
∆KVzip + HeadMem @ 1,024+1,024−HeadMem @ 2,048+2.29[−1.81,+6.25] 1.0000−3.04[−6.69,+0.58] 0.8075−48.92∗[−54.29,−43.81] 0.0012
∆KVzip + HeadMem @ 1,024+1,024−HeadMem @ 1,024+5.46[+0.92,+9.85] 0.8031+0.46[−2.56,+3.44] 1.0000−43.44∗[−49.25,−37.52] 0.0012
∆SnapKV + HeadMem @ 1,024+1,024−SnapKV @ 2,048+59.77∗[+55.08,+64.17] 0.0012+56.56∗[+51.96,+60.83] 0.0012+58.79∗[+53.48,+63.96] 0.0012
∆SnapKV + HeadMem @ 1,024+1,024−SnapKV @ 1,024+63.46∗[+59.71,+67.10] 0.0012+58.83∗[+54.35,+63.00] 0.0012+59.71∗[+54.38,+64.65] 0.0012
∆SnapKV + HeadMem @ 1,024+1,024−HeadMem @ 2,048−3.23[−6.31,−0.42] 0.3750−5.38∗[−7.92,−2.92] 0.0078−3.73[−6.69,−0.98] 0.1314
∆SnapKV + HeadMem @ 1,024+1,024−HeadMem @ 1,024−0.06[−2.06,+1.98] 1.0000−1.88[−3.98,+0.19] 0.6299+1.75[−0.42,+3.92] 0.5883
∆StreamingLLM + HeadMem @ 1,024+1,024−StreamingLLM @ 2,048+59.56∗[+56.12,+62.92] 0.0012+56.73∗[+52.00,+61.25] 0.0012+58.77∗[+56.12,+61.21] 0.0012
∆StreamingLLM + HeadMem @ 1,024+1,024−StreamingLLM @ 1,024+61.62∗[+58.25,+65.02] 0.0012+59.58∗[+54.42,+64.35] 0.0012+61.27∗[+57.98,+64.62] 0.0012
∆StreamingLLM + HeadMem @ 1,024+1,024−HeadMem @ 2,048−3.56[−7.35,+0.12] 0.5194−4.02∗[−6.44,−1.79] 0.0370−6.06∗[−9.08,−3.02] 0.0340
∆StreamingLLM + HeadMem @ 1,024+1,024−HeadMem @ 1,024−0.40[−3.25,+2.08] 1.0000−0.52[−2.35,+1.29] 1.0000−0.58[−3.98,+3.02] 0.7631
and dense RAG rows were recomputed in the same run and reproduce Table 1. Tables S30 and S31 give RULER-MQ, and
Table S32 gives InfiniteBench with the protocol of Appendix B.6.
Table S30.HeadMem fused with dense retrieval(Llama-3.1-8B, RULER-MQ, B=2,048 , 400 questions per length). Notation as in
Table S29, with Holmpwithin each length.
Method 32k 64k 128k
HeadMem 74.0 71.6 72.1
HeadMem+BM25 76.0 72.9 73.9
HeadMem+dense 77.1 74.8 74.6
HeadMem+BM25+dense 77.9 74.3 75.2
HeadMem∪dense RAG 76.2 72.9 72.8
dense RAG + reranker 72.6 66.7 66.2
BM25 67.7 65.3 66.0
∆HeadMem+dense−dense RAG + reranker+4.49[+1.73,+7.31] 0.0896+8.05∗[+4.92,+11.15] 0.0010+8.43∗[+5.26,+11.62] 0.0015
∆HeadMem+dense−HeadMem+3.06[+0.79,+5.46] 0.0896+3.16∗[+1.02,+5.19] 0.0216+2.51[+0.33,+4.89] 0.1461
∆HeadMem+dense−BM25+9.39∗[+6.54,+12.29] 0.0008+9.51∗[+7.11,+11.99] 0.0008+8.57∗[+5.53,+11.59] 0.0008
∆HeadMem+BM25+dense−dense RAG + reranker+5.28[+2.44,+8.16] 0.0522+7.58∗[+4.70,+10.53] 0.0010+8.99∗[+5.92,+12.01] 0.0008
∆HeadMem+BM25+dense−HeadMem+BM25+1.85[−0.31,+3.95] 0.3086+1.44[−0.24,+3.14] 0.2812+1.26[−0.57,+3.01] 0.3920
∆HeadMem+BM25+dense−BM25+10.18∗[+7.14,+13.16] 0.0008+9.04∗[+6.92,+11.21] 0.0008+9.14∗[+6.47,+11.82] 0.0008
∆HeadMem∪dense RAG−dense RAG + reranker+3.61[+1.49,+5.80] 0.0522+6.20∗[+4.42,+8.06] 0.0008+6.64∗[+3.74,+9.53] 0.0020
∆HeadMem∪dense RAG−HeadMem+2.19[−0.34,+4.79] 0.3086+1.31[−0.82,+3.50] 0.3264+0.72[−1.56,+3.27] 0.6878
S30

Table S31.HeadMem fused with dense retrieval(Qwen2.5-7B, RULER-MQ, B=2,048 , 400 questions per length). Notation as in
Table S29.
Method 32k 64k 128k
HeadMem 66.6 65.5 60.9
HeadMem+BM25 72.1 69.9 68.2
HeadMem+dense 73.0 70.8 73.6
HeadMem+BM25+dense 71.1 71.5 73.8
HeadMem∪dense RAG 69.9 69.8 70.7
dense RAG + reranker 67.0 66.7 61.8
BM25 64.0 62.9 62.4
∆HeadMem+dense−dense RAG + reranker+5.96∗[+2.75,+9.18] 0.0132+4.12[+1.40,+6.89] 0.1143+11.80∗[+7.75,+15.81] 0.0008
∆HeadMem+dense−HeadMem+6.38∗[+3.09,+9.54] 0.0077+5.30∗[+3.60,+6.90] 0.0008+12.65∗[+9.80,+15.62] 0.0008
∆HeadMem+dense−BM25+8.91∗[+5.30,+12.75] 0.0008+7.91∗[+5.16,+10.64] 0.0018+11.21∗[+7.56,+15.00] 0.0008
∆HeadMem+BM25+dense−dense RAG + reranker+4.15[+0.66,+7.53] 0.1521+4.81∗[+2.27,+7.22] 0.0472+12.05∗[+8.14,+15.96] 0.0008
∆HeadMem+BM25+dense−HeadMem+BM25−1.00[−3.31,+1.29] 0.5246+1.61[−0.46,+3.54] 0.2247+5.59∗[+3.27,+7.85] 0.0008
∆HeadMem+BM25+dense−BM25+7.10∗[+2.79,+11.70] 0.0325+8.60∗[+6.11,+11.19] 0.0008+11.46∗[+8.11,+14.90] 0.0008
∆HeadMem∪dense RAG−dense RAG + reranker+2.88[+0.39,+5.31] 0.1468+3.05[+0.68,+5.42] 0.1143+8.96∗[+5.80,+12.10] 0.0008
∆HeadMem∪dense RAG−HeadMem+3.29[+0.38,+6.24] 0.1521+4.22∗[+1.66,+6.81] 0.0460+9.81∗[+6.56,+13.24] 0.0008
Table S32.HeadMem fused with dense retrieval on InfiniteBench(Llama-3.1-8B, 351 En.QA and 229 En.MC questions, unit = question,
Holmpwithin each task and budget). Notation as in Table S29.
Method En.QA 2,048 En.QA 8,192 En.MC 2,048 En.MC 8,192
HeadMem 13.9 20.4 62.9 67.7
HeadMem+BM25 14.3 21.6 69.9 69.4
HeadMem+dense 15.5 22.0 70.7 73.8
HeadMem+BM25+dense 15.8 24.9 69.9 72.1
HeadMem∪dense RAG 18.1 25.5 68.6 76.4
dense RAG + reranker 17.1 25.1 73.8 76.4
BM25 13.7 21.5 64.6 72.1
∆HeadMem+dense−dense RAG + reranker−1.64[−3.54,+0.21] 0.5387−3.05∗[−5.39,−0.75] 0.0474−3.06[−9.17,+3.06] 0.5966−2.62[−7.42,+2.18] 1.0000
∆HeadMem+dense−HeadMem+1.63[−0.45,+3.73] 0.5399+1.63[−0.49,+3.79] 0.5415+7.86[+2.18,+13.54] 0.1071+6.11[+0.87,+11.79] 0.3264
∆HeadMem+dense−BM25+1.78[−0.42,+4.08] 0.5399+0.51[−2.35,+3.36] 1.0000+6.11[+0.44,+11.79] 0.3094+1.75[−3.49,+6.99] 1.0000
∆HeadMem+BM25+dense−dense RAG + reranker−1.39[−3.61,+0.75] 0.5399−0.17[−2.43,+2.06] 1.0000−3.93[−10.04,+2.18] 0.5966−4.37[−9.17,+0.44] 0.7013
∆HeadMem+BM25+dense−HeadMem+1.88[−0.39,+4.19] 0.5399+4.50∗[+1.93,+7.14] 0.0048+6.99[+0.44,+13.54] 0.3094+4.37[−0.87,+9.61] 0.7619
∆HeadMem+BM25+dense−BM25+2.03[+0.04,+4.16] 0.3829+3.39∗[+0.93,+5.93] 0.0474+5.24[+0.87,+9.61] 0.2696+0.00[−4.37,+4.80] 1.0000
∆HeadMem∪dense RAG−dense RAG + reranker+0.91[−0.95,+2.86] 0.5399+0.38[−1.93,+2.67] 1.0000−5.24[−10.04,−0.87] 0.3094+0.00[−3.93,+3.93] 1.0000
∆HeadMem∪dense RAG−HeadMem+4.17∗[+2.01,+6.42] 0.0018+5.05∗[+2.50,+7.66] 0.0009+5.68[−1.31,+12.23] 0.5483+8.73∗[+3.49,+13.97] 0.0153
∆HeadMem∪dense RAG−BM25+4.32∗[+1.95,+6.82] 0.0032+3.94∗[+1.13,+6.82] 0.0350+3.93[−1.31,+9.17] 0.5966+4.37[−0.44,+9.17] 0.7013
R. Scope and limitations
This section collects the settings in which HeadMem does not lead, with the evidence behind each.
The full cache at short lengths.On Llama at 32k and 64k the full cache scores 7.75 and 7.56 points above HeadMem+BM25
(Table S9). It leads through variable tracking, whose chained assignments reward reading everything (96.0 and 87.8 against
38.5 and 36.5, Appendix H).
Tuned text fusions.On Llama at 64k, HeadMem+BM25 scores above BM25 + dense, the strongest text retriever there, but
the margin is not significant after Holm correction ( +3.36 , Table S14). At 128k the two are not significantly different ( +1.40 ).
Qwen2.5 and the two-head variant.On Qwen2.5 the heads alone score above BM25 only at 64k ( +2.61 , CI excludes zero)
and are not significantly different from it at 32k and 128k ( +2.54 ,−1.44 , Table S10), so the fusion is used on this model. The
fusion significantly beats BM25 + lexical density, the strongest text retriever there, at 32k ( +3.25 ) and is not significantly
different from it at 128k ( +0.38 ). At 128k HeadMem alone is significantly below BM25 + lexical density ( −6.94 ) and below
REFORM-style ( −3.65 , CI excludes zero). HeadMem-2 relies on Llama’s two strongest heads sharing one KV head of layer
2. On Qwen2.5 two heads score 38.6, 36.7 and 29.6, or 63.2, 63.4 and 62.2 with BM25. On Llama the two layer-2 heads of
HeadMem-2 are not significantly different from all 16 heads at 32k and 128k ( +0.81 ,−1.70 ) and fall 2.76 points below at 64k
(Appendix H.2).
Natural text and chat histories.On the SQuAD and HotpotQA families, HeadMem+BM25 is not significantly different from
reranked dense RAG on Llama ( −4.38 ,−2.50 ,−3.75 , Appendix N). On NoLiMa, lexical scores add noise, and HeadMem
S31

alone beats its BM25 fusion by 4.61–12.11 points (Appendix M). On LongMemEval-S, the answers of HeadMem+BM25
(43.2%) are not significantly different from those of dense RAG (45.3%, Appendix O).
Documents and very long contexts.Table 2 gives LongBench QA, and Appendix L gives the runs beyond the 128k window.
On LongBench, HeadMem is not significantly different from reranked dense RAG and the fusions on Llama and Qwen2, and
on Qwen2 also from the truncated full cache. Reranked dense RAG and the truncated full cache lead significantly on Mistral
(−3.83 ,−3.38 ). On Llama the truncated full cache scores 3.04 points above HeadMem, a significant gap. On RULER-MQ
at 128k with Mistral and Qwen2, the fusion is not significantly different from BM25. On Llama at 512k, BM25 + dense,
the strongest text retriever beyond the window, scores above HeadMem+BM25 ( −4.42 , CI excludes zero). At 256k and 1M
the two are not significantly different ( +0.25 ,−3.54 ). On whole books (InfiniteBench, Llama), reranked dense RAG scores
significantly higher than HeadMem alone. The union of the two is not significantly different from dense RAG in three of
the four task and budget cells and scores below it on En.MC at B=2,048 (−5.24 , CI excludes zero, Appendices P and Q).
HeadMem+BM25 is significantly below dense RAG in two of the four task and budget cells ( −3.45 ,−6.99 ), and on En.QA
the truncated full cache scores highest (F1 31.70).
Combination with KV compression.These runs use Llama with test episodes 0–5 of every family. At 128k the combined
prompts run up to 625 positions past the window. Sharing the 2,048-token budget with a compressed cache is not significantly
above giving all of it to HeadMem in any cell. It is significantly below in four of the nine cells (Table S29). On these episodes
HeadMem alone scores 74.8, 72.1 and 72.4 with 2,048 tokens. The combinations with StreamingLLM and SnapKV reach
66.4–71.6, and the KVzip combination falls to 23.5 at 128k. The combination is therefore a way to add HeadMem to a pipeline
that keeps a compressed cache, not a gain over HeadMem alone.
Privacy.HeadMem changes no model weights. Its index keeps token ids and therefore carries the privacy obligations of the
document.
S. Reading budget and index chunk size
Both sweeps use Llama-3.1-8B-Instruct RULER-MQ test episodes 1–6 per family (240 questions per length). With 10 episodes
the default HeadMem scores differ (Table 1), so the two sets are not mixed. Table S33 varies the number Bof re-read tokens
for six methods. No paired CIs were computed for this sweep. HeadMem is above BM25 at every budget and length. At 32k,
HeadMem+BM25 is highest at every budget, from 71.5 at B=512 to 81.9 at B=4,096 . At 128k, HeadMem rises from 63.3 at
B=512 to 75.6 at B=4,096 . Table S34 varies the index chunk size Bcwith PQ-32 codes. At 32k every change stays within
2.54 points of the default Bc=4,096 , and Bc=2,048 scores above it ( +2.54 [+0.19 ,+5.10 ]). At 128k only Bc=1,024 scores
below the default (−3.83[−6.25,−1.58]), and the other sizes stay within 0.44 points.
32k tokens128k tokens
5121k2k4k5121k2k4k556065707580
B (context tokens re-read)RULER-MQ scoreHeadMem+BM25HeadMemBM25+denseBM25+lex. densityDense RAGBM25
Figure S3.Reading budget(RULER-MQ, Llama-3.1-8B-Instruct, test episodes 1–6). Table S33 gives the values.
S32

Table S33.Reading budget(Llama-3.1-8B-Instruct, RULER-MQ test episodes 1–6, 240 questions per length). Each cell gives the macro
score / macro answer presence forBre-read context tokens.
Length MethodB=512B=1,024B=2,048B=4,096
32k HeadMem (PQ-32) 68.2 / 0.763 71.7 / 0.807 74.8 / 0.835 80.0 / 0.906
HeadMem+BM25 71.5 / 0.783 73.1 / 0.813 77.1 / 0.853 81.9 / 0.917
BM25, same selector 60.4 / 0.661 63.8 / 0.698 67.8 / 0.748 68.1 / 0.773
Dense RAG + reranker 62.7 / 0.687 69.9 / 0.772 71.5 / 0.814 75.8 / 0.879
BM25 + dense 63.2 / 0.682 66.3 / 0.759 70.4 / 0.836 78.5 / 0.905
BM25 + lexical density 67.5 / 0.741 70.1 / 0.767 74.4 / 0.826 76.9 / 0.847
128k HeadMem (PQ-32) 63.3 / 0.684 67.0 / 0.745 72.4 / 0.825 75.6 / 0.895
HeadMem+BM25 66.6 / 0.738 69.5 / 0.778 74.0 / 0.861 77.4 / 0.906
BM25, same selector 63.1 / 0.673 65.8 / 0.724 66.1 / 0.749 68.4 / 0.762
Dense RAG + reranker 55.9 / 0.618 64.4 / 0.712 66.5 / 0.756 68.7 / 0.819
BM25 + dense 64.3 / 0.708 70.9 / 0.766 73.1 / 0.856 80.2 / 0.933
BM25 + lexical density 67.1 / 0.734 70.0 / 0.769 69.5 / 0.794 72.0 / 0.807
Table S34.Index chunk size Bc(Llama-3.1-8B-Instruct, HeadMem with PQ-32 codes, RULER-MQ test episodes 1–6, B=2,048 ).∆is the
paired difference to the defaultB c=4,096, with 95% CI.
32k 128k
Bc macro / presence∆macro / presence∆
1,024 74.9 / 0.877+0.04[−3.10,+3.19] 68.6 / 0.760−3.83[−6.25,−1.58]
2,048 77.4 / 0.872+2.54[+0.19,+5.10] 72.0 / 0.807−0.44[−2.69,+1.87]
4,096 (default) 74.8 / 0.835 – 72.4 / 0.825 –
8,192 73.6 / 0.846−1.21[−3.83,+1.33] 72.8 / 0.809+0.33[−2.02,+2.62]
T. Development diagnostics
Table S35.Ablation ladder(Llama-3.1-8B-Instruct, development answer presence, B=2,048 , exact keys unless stated). Blocks (i)–(iv) are
query-agnostic. Block (i) uses all heads of layers 0, 12, 16, 29. Block (v) is in context.
Signal 32k 128k
Random scores 0.171 0.013
BM25, same selector 0.779 0.693
(i) S3-Attention-style aggregation
SAE ids, IDF voting (S3-Att.-style index) 0.204 0.034
exact keys, mean raw logit 0.247 0.074
+ sink 0.249 0.136
+ sink, max over question 0.236 0.206
+ sink, per-head softmax 0.341 0.284
(ii) SAE codes of the 16 detected heads
decoded keys (SAE-32) 0.801 0.822
binary feature ids 0.769 0.779
IDF feature weighting 0.751 0.143
features with df>0.05Ldropped 0.226 0.108
top-minverted index,m=1,0240.464 0.276Signal 32k 128k
(iii) Query, top-16 heads
last prompt token, heads bymlast0.619 0.478
prompt end, heads bymp0.397 0.186
bare question, heads bymq(HeadMem) 0.801 0.809
(iv) Scoring operator, same 16 heads, bare question
per-head softmax (HeadMem) 0.801 0.809
cosine of values 0.786 0.779
cosine of keys 0.689 0.587
rawq⊤k0.428 0.313
(v) In context (not query-agnostic)
raw logits, layer 13 (GemFilter-style) 0.849 0.728
top-16 heads bymlast0.913 0.812
Unless stated otherwise, numbers in this section are development answer presence of the B=2,048 selection. They are
measured on Llama-3.1-8B-Instruct at 32k and 128k tokens. Every signal goes through the same selector. Every family cell
has 16 questions, so differences of a few hundredths are not interpreted.
Ablation ladder (Table S36).Every variant of the S3-Attention-style aggregation stays at or below 0.341 at 32k and 0.284
at 128k. The best of them is the per-head softmax summed over all heads of the four layers (attention mass). With the last
prompt token as query, the top-16 heads ranked by mlastreach 0.619 and 0.478. The bare question on the top-16 heads ranked
bymqreaches 0.801 and 0.809, above BM25 (0.779 and 0.693).
Why the head-mean aggregation fails.Raw logit sums are dominated by the heads and channels with the largest norms [ 20,
27,62]. A sink token per chunk and question [ 16,70], the maximum over question tokens and a per-head softmax before
S33

0.250.500.75
1248163264retrieval heads Hdev. answer presence(a) Number of heads
0.250.500.75
2244488961,7923,584bytes per tokendev. answer presence(b) Codecs, 32k (* = PQ-32)
0.250.500.75
2244488961,7923,584bytes per tokendev. answer presence(c) Codecs, 128k
heads ranked by mlastheads ranked by mq (HeadMem)128k32kint2/int4/int8/exactPQ-16/32/64SAE-k, fp16 valuesSAE-k, uint8 valuesFigure S4.Heads and codecs(Llama-3.1-8B-Instruct, development answer presence). Grey lines mark BM25 (solid 32k, dashed 128k). (a)
Heads ranked by mqormlast. Solid lines show 32k and dashed lines show 128k. (b, c) int8 and PQ-32 stay within 0.005 of exact keys.
Below 1,372 B per token, SAE codes trail PQ codes of no larger size. At 1,792 B, SAE-32 reaches them.
summing [ 6,62] address this. Over all heads of the four layers, however, they reach at most 0.341 and 0.284 (Table S36). This
is far below BM25 (0.779 and 0.693). The signal sits in a few heads that this aggregation dilutes. On this aggregation with
exact keys, prepending the sink token raises answer presence at 128k from 0.074 to 0.136. It leaves 32k unchanged (0.247 and
0.249). The sink is part of every HeadMem configuration. It was not ablated on the 16 detected heads.
In-context control (Table S37).This control prefills the context under full causal attention and appends the prompt end, so
it is not query-agnostic. Here the top-16 heads reach 0.913 at 32k and 0.812 at 128k. Query-agnostic HeadMem with exact
keys reaches 0.801 and 0.809. In context, the raw logit sum at layer 13 in the style of GemFilter [ 52] reaches 0.849 and 0.728.
V oting over all heads falls from 0.853 to 0.362 between 32k and 128k even in context. The out-of-context last-token query
against the in-context keys gives 0.634 and 0.285. In context, the top-16 heads reach 0.800 and 0.825 on variable tracking,
against 0.413 and 0.512 for HeadMem with exact keys.
Number of heads and ranking criterion (Table S38).The scoring is that of HeadMem (bare-question queries, per-head
softmax, exact keys). Only the set of heads changes. With mqranking, the mean is 0.776–0.816 at 32k and 0.799–0.849 at
128k for Hfrom 1 to 64. With mlastranking, it is 0.328–0.399 and 0.183–0.299. The single top head, (2,22), stores 256 B per
token of exact keys and reaches 0.816 and 0.799.
Key codecs (Table S39).All codecs store the same 14 KV heads and are scored identically. int8 gives the presence of exact
keys at both lengths (0.801, 0.809). PQ-32 reaches 0.796 and 0.804 at 448 B per token, where SAE-8 reaches 0.746 and 0.606.
At 224 B, PQ-16 reaches 0.788 and 0.719, and SAE-4 reaches 0.501 and 0.139. SAE codes reach the presence of exact keys
only from SAE-32 on. SAE-32 stores 1,792 B per token, or 1,372 B with uint8 values. The quantized values leave the mean
unchanged fork= 8,16,32.
S34

Table S36.Development ladder per task family(answer presence, Llama-3.1-8B-Instruct, exact keys unless stated). Blocks (a)–(c) are
query-agnostic. Table S37 gives the in-context control. Last-token rows rank heads by mlast. The prompt-end row ranks heads by mp.
Bare-question rows rank heads bymq.nis the number of questions per family cell.
Signal NIAH-MK NIAH-MV VT QA-SQuAD QA-Hotpot Meann
32k tokens
Random scores 0.000 0.078 0.150 0.375 0.250 0.171 16
BM25, same selector 0.938 0.969 0.238 0.875 0.875 0.779 16
(a) S3-Attention-style aggregation: mean raw logit over 32 heads×layers {0,12,16,29} and question tokens
S3-Attention-style index (head-mean SAE, IDF) 0.000 0.047 0.350 0.375 0.250 0.204 16
same aggregation, exact keys 0.062 0.047 0.312 0.375 0.438 0.247 16
+ sink token 0.125 0.047 0.325 0.312 0.438 0.249 16
+ sink, S3-Attention-style SAE index 0.125 0.062 0.475 0.312 0.375 0.270 16
+ sink, max over question tokens 0.125 0.031 0.338 0.312 0.375 0.236 16
+ sink, per-head softmax (attention mass) 0.312 0.156 0.363 0.375 0.500 0.341 16
(b) last prompt token as query, out of context
raw logit sum, layer 13 (GemFilter-style) 0.125 0.109 0.413 0.250 0.250 0.229 16
per-head softmax vote, layer 13 0.000 0.094 0.463 0.438 0.250 0.249 16
per-head softmax vote, all heads 0.375 0.156 0.400 0.375 0.438 0.349 16
top-1 head (mlast) 1.000 0.438 0.525 0.562 0.625 0.630 16
top-4 heads (mlast) 1.000 0.422 0.575 0.750 0.500 0.649 16
top-16 heads (mlast) 0.938 0.422 0.487 0.750 0.500 0.619 16
top-64 heads (mlast) 0.938 0.438 0.488 0.562 0.500 0.585 16
(c) question as query, top-16 retrieval heads
prompt-end tokens (mp) 0.688 0.234 0.438 0.312 0.312 0.397 16
bare question (mq)=HeadMem, exact keys 1.000 0.906 0.413 1.000 0.688 0.801 16
128k tokens
Random scores 0.000 0.000 0.000 0.062 0.000 0.013 16
BM25, same selector 0.938 0.953 0.200 0.812 0.562 0.693 16
(a) S3-Attention-style aggregation
S3-Attention-style index (head-mean SAE, IDF) 0.000 0.047 0.000 0.125 0.000 0.034 16
same aggregation, exact keys 0.000 0.031 0.025 0.250 0.062 0.074 16
+ sink token 0.062 0.031 0.087 0.375 0.125 0.136 16
+ sink, S3-Attention-style SAE index 0.000 0.031 0.375 0.062 0.000 0.094 16
+ sink, max over question tokens 0.125 0.016 0.450 0.312 0.125 0.206 16
+ sink, per-head softmax (attention mass) 0.125 0.094 0.388 0.375 0.438 0.284 16
(b) last prompt token as query, out of context
raw logit sum, layer 13 (GemFilter-style) 0.062 0.047 0.588 0.188 0.062 0.189 16
per-head softmax vote, layer 13 0.062 0.047 0.400 0.125 0.000 0.127 16
per-head softmax vote, all heads 0.125 0.156 0.412 0.188 0.062 0.189 16
top-1 head (mlast) 0.938 0.359 0.438 0.125 0.312 0.434 16
top-4 heads (mlast) 0.875 0.359 0.425 0.188 0.250 0.419 16
top-16 heads (mlast) 0.875 0.375 0.387 0.375 0.375 0.478 16
top-64 heads (mlast) 0.750 0.406 0.438 0.188 0.312 0.419 16
(c) question as query, top-16 retrieval heads
prompt-end tokens (mp) 0.188 0.156 0.400 0.188 0.000 0.186 16
bare question (mq)=HeadMem, exact keys 1.000 0.969 0.512 0.875 0.688 0.809 16
SAE size and fusion (Table S40).These runs fixed k= 32 . The fusion was run only at weight 0.5. SAE-32 gives the
presence of exact keys at 32k (0.801) and is above them at 128k (0.822 vs 0.809). SAE-16 gives 0.771 and 0.759. Fusion with
BM25 gives 0.820 and 0.812.
Qwen2.5 (Table S41).Qwen2.5 follows the Llama pattern. V oting over all heads with the last token gives 0.341 and 0.223.
The top-16 heads with the last token give 0.629 and 0.600. The top-16 heads with the bare question give 0.784 and 0.743,
against 0.723 and 0.677 for BM25. On Qwen2.5, null-query calibration raises presence with both key stores. With exact keys
it gives 0.813 and 0.786, against 0.784 and 0.743 without it. With SAE-32 it gives 0.811 and 0.789, against 0.787 and 0.736
without it. The test runs keep one configuration for every model and do not use calibration.
Question specificity (Table S42).Every RULER-MQ context holds the evidence of all eight questions. A selection can
therefore contain the answer without being specific to its question. The control measures three quantities for each question.
Own is the presence of its answer in its own selection. Cross is the presence of its answer in the selections of the other seven
questions. Jaccard is the overlap of two questions’ selections, with lead and tail excluded. On multi-key NIAH, the answer is in
another question’s selection as often as in its own for HeadMem (1.00 / 1.00 at both lengths). The same nearly holds for BM25
(0.94 / 0.94 at 32k, 0.94 / 0.88 at 128k). All eight needles share one template, so this family does not test question-specific
retrieval. On variable tracking, HeadMem’s own and cross presence are close (0.41 / 0.39 at 32k, 0.51 / 0.35 at 128k). BM25’s
S35

Table S37.In-context control per task family(answer presence). The context is prefilled with full causal attention, and the prompt end is
appended. The model computes the post-RoPE logits. This control is not query-agnostic. Top- Hrows rank heads by mlastand use the last
prompt token as query. The out-of-context row computes the last-token query out of context, rotates it to the same position and scores it
against the in-context keys. The HeadMem row repeats Table S36 for reference.
Signal NIAH-MK NIAH-MV VT QA-SQuAD QA-Hotpot Meann
32k tokens
raw logit sum, layer 13 (GemFilter) 1.000 0.859 0.638 1.000 0.750 0.849 16
per-head softmax vote, layer 13 1.000 0.828 0.625 1.000 0.812 0.853 16
per-head softmax vote, all heads 1.000 0.766 0.562 1.000 0.938 0.853 16
top-1 head 1.000 0.812 0.825 1.000 0.938 0.915 16
top-4 heads 1.000 0.734 0.800 1.000 0.875 0.882 16
top-16 heads 1.000 0.891 0.800 1.000 0.875 0.913 16
top-64 heads 1.000 0.891 0.788 1.000 0.938 0.923 16
out-of-context last-token query, top-16 1.000 0.281 0.575 0.750 0.562 0.634 16
HeadMem, exact keys (query-agnostic)1.000 0.906 0.413 1.000 0.688 0.801 16
128k tokens
raw logit sum, layer 13 (GemFilter) 1.000 0.766 0.750 0.750 0.375 0.728 16
per-head softmax vote, layer 13 0.938 0.781 0.500 0.500 0.250 0.594 16
per-head softmax vote, all heads 0.688 0.109 0.325 0.562 0.125 0.362 16
top-1 head 1.000 0.594 0.750 0.875 0.438 0.731 16
top-4 heads 1.000 0.641 0.800 0.875 0.562 0.776 16
top-16 heads 1.000 0.672 0.825 0.938 0.625 0.812 16
top-64 heads 1.000 0.531 0.688 0.875 0.500 0.719 16
out-of-context last-token query, top-16 0.375 0.125 0.363 0.438 0.125 0.285 16
HeadMem, exact keys (query-agnostic)1.000 0.969 0.512 0.875 0.688 0.809 16
Table S38.Number of retrieval heads and ranking criterion(exact keys, development answer presence). Bytes per token count the
distinct KV heads hosting the selected query heads (256 B per KV head).
RankingHB/token NIAH-MK NIAH-MV VT QA-SQuAD QA-Hotpot Mean
32k tokens
mq1 256 1.000 0.906 0.487 1.000 0.688 0.816
mq2 256 1.000 0.906 0.450 1.000 0.562 0.784
mq4 768 1.000 0.906 0.375 1.000 0.688 0.794
mq8 1,792 1.000 0.906 0.413 1.000 0.562 0.776
mq16 3,584 1.000 0.906 0.413 1.000 0.688 0.801
mq32 5,888 1.000 0.906 0.413 1.000 0.688 0.801
mq64 12,544 1.000 0.906 0.400 0.938 0.750 0.799
mlast1 256 0.375 0.188 0.425 0.375 0.625 0.398
mlast2 512 0.438 0.156 0.400 0.438 0.562 0.399
mlast4 768 0.250 0.094 0.425 0.562 0.500 0.366
mlast8 1,792 0.188 0.109 0.413 0.562 0.500 0.354
mlast16 3,584 0.188 0.094 0.425 0.562 0.500 0.354
mlast32 6,144 0.250 0.094 0.438 0.500 0.500 0.356
mlast64 11,264 0.125 0.078 0.438 0.438 0.562 0.328
128k tokens
mq1 256 1.000 0.969 0.400 0.938 0.688 0.799
mq2 256 1.000 0.969 0.350 1.000 0.688 0.801
mq4 768 1.000 0.969 0.525 1.000 0.750 0.849
mq8 1,792 1.000 0.969 0.475 0.938 0.688 0.814
mq16 3,584 1.000 0.969 0.512 0.875 0.688 0.809
mq32 5,888 1.000 0.984 0.513 0.875 0.688 0.812
mq64 12,544 1.000 0.984 0.525 0.875 0.688 0.814
mlast1 256 0.062 0.109 0.200 0.250 0.375 0.199
mlast2 512 0.125 0.203 0.413 0.250 0.375 0.273
mlast4 768 0.000 0.078 0.338 0.250 0.250 0.183
mlast8 1,792 0.000 0.062 0.375 0.312 0.312 0.212
mlast16 3,584 0.000 0.047 0.425 0.500 0.375 0.269
mlast32 6,144 0.125 0.031 0.400 0.438 0.375 0.274
mlast64 11,264 0.125 0.031 0.400 0.562 0.375 0.299
cross presence there is 0.05 and 0.01. HeadMem’s advantage in this family is mostly question-agnostic. On the QA families,
cross presence is far below own presence for both methods. For HeadMem, own / cross is 1.00 / 0.24 and 0.69 / 0.21 at 32k,
and 0.88 / 0.16 and 0.69 / 0.03 at 128k. These families therefore test question-specific retrieval. There, HeadMem’s own
presence is above BM25’s at 128k (0.88 vs 0.81 on SQuAD, 0.69 vs 0.56 on HotpotQA). At 32k it is above on SQuAD (1.00
vs 0.88) and below on HotpotQA (0.69 vs 0.88). The top head alone shows the same pattern.
S36

Table S39.Rate, reconstruction error and development answer presence of key codecs(16 retrieval heads =14 KV heads, Llama-3.1-
8B-Instruct, scoring of Eq. (3)). Bytes per token follow Eq. (S2). FVU is measured on WikiText-2 validation keys and averaged over KV
heads. – marks values that were not measured. “v8” denotes uint8 values with an fp16 per-token scale. Each family cell has 16 questions.
Codec B/token FVU NIAH-MK NIAH-MV VT QA-SQuAD QA-Hotpot Mean
32k tokens
exact (bf16) 3,584 – 1.000 0.906 0.413 1.000 0.688 0.801
int8 1,820 – 1.000 0.906 0.413 1.000 0.688 0.801
int4 924 – 1.000 0.906 0.413 1.000 0.625 0.789
int2 476 – 1.000 0.609 0.400 0.688 0.250 0.589
PQ-64 896 – 1.000 0.906 0.425 1.000 0.688 0.804
PQ-32 (default) 448 – 1.000 0.906 0.388 1.000 0.688 0.796
PQ-16 224 – 1.000 0.891 0.425 0.938 0.688 0.788
SAE-32 1,792 0.069 1.000 0.906 0.413 1.000 0.688 0.801
SAE-32, v8 1,372 – 1.000 0.906 0.413 1.000 0.688 0.801
SAE-16 896 0.168 1.000 0.906 0.388 0.938 0.625 0.771
SAE-16, v8 700 – 1.000 0.906 0.388 0.938 0.625 0.771
SAE-8 448 0.286 1.000 0.906 0.388 0.875 0.562 0.746
SAE-8, v8 364 – 1.000 0.906 0.388 0.875 0.562 0.746
SAE-4 224 0.419 0.562 0.406 0.350 0.750 0.438 0.501
128k tokens
exact (bf16) 3,584 – 1.000 0.969 0.512 0.875 0.688 0.809
int8 1,820 – 1.000 0.969 0.512 0.875 0.688 0.809
int4 924 – 1.000 0.969 0.512 0.875 0.750 0.821
int2 476 – 0.812 0.766 0.362 0.500 0.188 0.526
PQ-64 896 – 1.000 0.969 0.500 0.875 0.750 0.819
PQ-32 (default) 448 – 1.000 0.969 0.487 0.875 0.688 0.804
PQ-16 224 – 1.000 0.984 0.300 0.750 0.562 0.719
SAE-32 1,792 0.069 1.000 0.984 0.500 0.875 0.750 0.822
SAE-32, v8 1,372 – 1.000 0.984 0.500 0.875 0.750 0.822
SAE-16 896 0.168 1.000 0.969 0.450 0.750 0.625 0.759
SAE-16, v8 700 – 1.000 0.969 0.450 0.750 0.625 0.759
SAE-8 448 0.286 0.875 0.891 0.388 0.500 0.375 0.606
SAE-8, v8 364 – 0.875 0.891 0.388 0.500 0.375 0.606
SAE-4 224 0.419 0.062 0.109 0.025 0.188 0.312 0.139
Table S40.SAE size and fusionon development episodes (Llama-3.1-8B-Instruct, answer presence, 16 questions per family cell). Fusion
uses Eq. (4) with weight 0.5.
Variant NIAH-MK NIAH-MV VT QA-SQuAD QA-Hotpot Mean
32k tokens
BM25, same selector 0.938 0.969 0.238 0.875 0.875 0.779
HeadMem, exact keys 1.000 0.906 0.413 1.000 0.688 0.801
HeadMem, SAE-32 1.000 0.906 0.413 1.000 0.688 0.801
HeadMem, SAE-16 1.000 0.906 0.388 0.938 0.625 0.771
HeadMem+BM25, SAE-32 1.000 0.938 0.413 1.000 0.750 0.820
HeadMem+BM25, SAE-16 1.000 0.938 0.388 0.938 0.688 0.790
128k tokens
BM25, same selector 0.938 0.953 0.200 0.812 0.562 0.693
HeadMem, exact keys 1.000 0.969 0.512 0.875 0.688 0.809
HeadMem, SAE-32 1.000 0.984 0.500 0.875 0.750 0.822
HeadMem, SAE-16 1.000 0.969 0.450 0.750 0.625 0.759
HeadMem+BM25, SAE-32 1.000 1.000 0.500 0.875 0.688 0.812
HeadMem+BM25, SAE-16 1.000 1.000 0.450 0.812 0.688 0.790
T.1. Scoring operators on the same heads
Table S43 keeps the chunk-local build, the bare-question forward, the selector and the budget of HeadMem fixed. It changes
only the stored states and the operator that turns them into a score per position. On the 16 detected heads with exact states,
HeadMem’s per-head softmax (Eq. (3)) gives 0.801 and 0.809. Cosine similarity of value states, maximized over question
tokens, comes closest (0.786 and 0.779). Cosine similarity of keys falls behind (0.689 and 0.587). The mean raw q⊤kfalls
far behind (0.428 and 0.313), below BM25 (0.779 and 0.693). REFORM found raw query–key products inferior to cosine
similarity of value states in its in-context setting [ 55]. The same holds with the question read alone. The per-head softmax is at
or above cosine of values at both lengths. The REFORM-style port uses cosine of values on the top-4 heads with 129-token
max-pooling (768 B per token). It gives 0.712 and 0.683. The ILRe-style port uses all heads of layer 3, scored by the maximum
softmax probability (2,048 B per token). It gives 0.274 and 0.208. HeadMem’s own score on all heads of layer 3 gives 0.199
S37

Table S41.Qwen2.5-7B-Instruct development diagnostics(answer presence, 16 questions per family cell). Heads are detected on the
Qwen2.5 detection split (Table S4). The top-16 bare-question row and the exact-keys row are the same configuration, recorded by the
diagnostic and by the pipeline run.
Signal NIAH-MK NIAH-MV VT QA-SQuAD QA-Hotpot Meann
32k tokens
Random scores 0.000 0.031 0.137 0.312 0.188 0.134 16
BM25, same selector 0.938 0.891 0.225 0.875 0.688 0.723 16
last token, vote over all heads 0.562 0.141 0.438 0.250 0.312 0.341 16
last token, top-16 heads (mlast) 1.000 0.406 0.487 0.688 0.562 0.629 16
bare question, top-16 heads (mq) 1.000 0.844 0.325 1.000 0.750 0.784 16
+ null-query calibration 1.000 0.891 0.425 1.000 0.750 0.813 16
HeadMem, exact keys 1.000 0.844 0.325 1.000 0.750 0.784 16
HeadMem, SAE-32 1.000 0.859 0.325 1.000 0.750 0.787 16
HeadMem, SAE-32 + calibration 1.000 0.891 0.413 1.000 0.750 0.811 16
HeadMem+BM25, SAE-32 1.000 0.953 0.325 1.000 0.750 0.806 16
128k tokens
Random scores 0.000 0.062 0.025 0.250 0.062 0.080 16
BM25, same selector 0.875 0.938 0.200 0.812 0.562 0.677 16
last token, vote over all heads 0.250 0.078 0.537 0.188 0.062 0.223 16
last token, top-16 heads (mlast) 1.000 0.500 0.625 0.562 0.312 0.600 16
bare question, top-16 heads (mq) 1.000 0.953 0.325 0.812 0.625 0.743 16
+ null-query calibration 1.000 0.953 0.475 0.812 0.688 0.786 16
HeadMem, exact keys 1.000 0.953 0.325 0.812 0.625 0.743 16
HeadMem, SAE-32 1.000 0.969 0.213 0.875 0.625 0.736 16
HeadMem, SAE-32 + calibration 1.000 0.969 0.475 0.812 0.688 0.789 16
HeadMem+BM25, SAE-32 1.000 0.984 0.213 0.812 0.625 0.727 16
Table S42.Question-specificity control(Llama-3.1-8B-Instruct, development episodes, exact keys). Each cell gives own / cross / Jaccard.
Own is the presence of question i’s answer in question i’s selection. Cross is its presence in another question’s selection (mean over i̸=j ).
Jaccard is the overlap of two questions’ selections, with lead and tail excluded. HeadMem-16 uses the 16 retrieval heads. HeadMem-1 uses
the top head only.
LMethod NIAH-MK NIAH-MV VT QA-SQuAD QA-Hotpot
32k HeadMem-16 1.00/1.00/0.89 0.91/0.28/0.58 0.41/0.39/0.89 1.00/0.24/0.07 0.69/0.21/0.07
HeadMem-1 1.00/1.00/0.85 0.91/0.37/0.62 0.49/0.39/0.77 1.00/0.22/0.03 0.69/0.17/0.02
BM25 0.94/0.94/0.95 0.97/0.41/0.64 0.24/0.05/0.87 0.88/0.21/0.05 0.88/0.16/0.01
Random 0.00/0.06/0.03 0.08/0.06/0.03 0.15/0.11/0.03 0.38/0.28/0.03 0.25/0.26/0.03
128k HeadMem-16 1.00/1.00/0.88 0.97/0.34/0.62 0.51/0.35/0.87 0.88/0.16/0.08 0.69/0.03/0.06
HeadMem-1 1.00/1.00/0.92 0.97/0.33/0.62 0.40/0.26/0.70 0.94/0.20/0.07 0.69/0.01/0.02
BM25 0.94/0.88/0.79 0.95/0.34/0.64 0.20/0.01/0.87 0.81/0.14/0.01 0.56/0.04/0.00
Random 0.00/0.04/0.01 0.00/0.00/0.01 0.00/0.02/0.00 0.06/0.15/0.01 0.00/0.04/0.00
and 0.150. The ILRe-style port thus fails through its heads, not only through its operator. The test runs of both ports agree
(Table 1 and Appendix B.8).
S38

Table S43.Scoring operators with the question read alone(Llama-3.1-8B-Instruct, development answer presence of the B=2,048
selection, 16 questions per family cell). All rows use the chunk-local build with a sink token, the bare question and the HeadMem selector.
States are exact (bf16). B/token gives the bytes stored per context token. The ports are defined in Appendix B.8.
Scoring Heads NIAH-MK NIAH-MV VT QA-SQuAD QA-Hotpot Mean B/token
32k tokens
per-head softmax, mean over question, sum over heads (HeadMem) 16 detected 1.000 0.906 0.413 1.000 0.688 0.801 3,584
cosine of value states, max over question 16 detected 1.000 0.891 0.350 0.938 0.750 0.786 3,584
cosine of keys, max over question 16 detected 1.000 0.672 0.213 0.938 0.625 0.689 3,584
rawq⊤k, mean over question, sum over heads 16 detected 0.438 0.188 0.450 0.500 0.562 0.428 3,584
REFORM-style: cosine of values, max over question, 129-token max-pool top-4 detected 1.000 0.609 0.263 1.000 0.688 0.712 768
ILRe-style: max softmax probability over heads and question all of layer 3 0.062 0.109 0.388 0.500 0.312 0.274 2,048
per-head softmax as in HeadMem all of layer 3 0.000 0.047 0.450 0.250 0.250 0.199 2,048
128k tokens
per-head softmax, mean over question, sum over heads (HeadMem) 16 detected 1.000 0.969 0.512 0.875 0.688 0.809 3,584
cosine of value states, max over question 16 detected 1.000 0.984 0.288 0.938 0.688 0.779 3,584
cosine of keys, max over question 16 detected 0.688 0.672 0.200 0.750 0.625 0.587 3,584
rawq⊤k, mean over question, sum over heads 16 detected 0.125 0.141 0.550 0.438 0.312 0.313 3,584
REFORM-style: cosine of values, max over question, 129-token max-pool top-4 detected 1.000 0.703 0.213 0.875 0.625 0.683 768
ILRe-style: max softmax probability over heads and question all of layer 3 0.000 0.000 0.287 0.438 0.312 0.208 2,048
per-head softmax as in HeadMem all of layer 3 0.000 0.000 0.312 0.312 0.125 0.150 2,048
U. Mechanism of the retrieval heads
Token matching.Two measurements test whether the detected heads match question tokens. The first is the classical
induction score [ 47]. A sequence of 200 random token ids follows a sink and is then repeated, and eight such sequences are
averaged. The induction score of a head is its mean attention from a token of the second copy to the token that followed the
same token in the first copy. The duplicate-token score is its attention to that earlier occurrence itself. The second measurement
uses HeadMem’s own setting, with chunk-local keys, a sink, and the bare question read alone. For every content token X
of a question that also occurs in the context, it records two attention masses of X.Sameis the mass on the positions of X in
the context, andnextis the mass on the positions right after them. It uses 32k development episodes with 16 questions per
family, over all five families on Llama and all but variable tracking on Qwen2.5 and Mistral. Mistral uses test episodes, which
were never used for tuning. Table S44 compares the 16 detected heads with all other heads of each model. The Spearman
column correlates the induction score with the detection score mqover all heads, and every permutation pis at most 10−4. On
Llama and Mistral the detected heads, as a group, read the token after a match (induction pattern). On Qwen2.5 they read
the matching token itself (duplicate-token pattern). On these episodes, which detection never saw, the heads’ answer mass
correlates with their detection score across all heads (Spearman 0.98 on Llama, 0.80 on Mistral and 0.75 on Qwen2.5).
Table S44.Token matching by the detected heads.Induction and duplicate-token scores on repeated random tokens (in context), and
attention mass in HeadMem’s setting (percent of a matched question token’s attention, mean over questions). Each cell pair gives the 16
detected heads and all other heads, and the difference has a 95% bootstrap CI over questions stratified by family. Chance mass is 0.05–0.06%.
repeated random tokens HeadMem setting, attention mass (%)
Model heads Spearman (induction) induction duplicate next next, difference same same, difference
Llama-3.1-8B 1024 0.70 0.195 / 0.023 0.013 / 0.011 8.99 / 0.38+8.60[+8.02,+9.21] 0.27 / 0.23+0.04[+0.02,+0.07]
Mistral-7B 1024 0.45 0.123 / 0.026 0.012 / 0.012 3.78 / 0.19+3.59[+3.42,+3.77] 0.15 / 0.16−0.01[−0.03,+0.00]
Qwen2.5-7B 784 0.28 0.009 / 0.039 0.153 / 0.018 0.29 / 0.24+0.05[+0.01,+0.09] 7.01 / 0.31+6.70[+6.32,+7.09]
Causal ablation.The ablation zeroes the attention output of a set of query heads at every position, during the prefill and the
decoding. The full cache then reads the first four RULER-MQ test episodes of each family at 32k, with the same prompts and
decoding as in Section 4. The unmasked runs reproduce the full-cache predictions of Table 1. A random head set draws one
head from the layer of each detected head and never a detected head. Llama-3.1-8B and Qwen2.5-7B each get 23 random sets
of 16 heads. Llama also masks its top 64 heads by mq, against ten random sets of 64 heads. Table S45 places the detected
heads in this distribution. Its ∆is the paired difference between the detected-head score and the mean over the random sets,
tested as in Appendix G. The detected heads cost more than every random set on Qwen2.5 and with 64 heads on Llama. With
16 heads on Llama they cost more than 20 of the 23 random sets. The five lowest of these random sets are exactly the five that
contain one of two critical heads, (8,9) or (8,11) (Table S46). Masking (8,9) or (8,11) alone costs 16.94 or 10.31 points, while
S39

six other heads from the random sets cost at most 0.78. Without their critical head the five sets score 69.0–86.1, all above the
detected heads (54.4).
Table S45.Masking heads in the full cache against random head sets(RULER-MQ test at 32k, first four episodes per family). Each
random set draws one head from the layer of each detected head. The random column gives the median score and the range over the sets,
and the next column counts the sets that score at or below the detected heads. ∆is the paired difference between the detected heads and the
mean over the random sets, with a 95% CI and Holmpwithin each model, and∗marksp <0.05.
Model heads none detected random, median [range] random≤detected∆95% CI Holmp
Llama-3.1-8B 16 82.5 54.4 79.3 [52.6, 85.5] 3/23−21.05∗[−24.88,−17.20] 0.0002
Llama-3.1-8B 64 82.5 7.1 48.2 [37.8, 70.7] 0/10−44.39∗[−48.22,−40.54] 0.0002
Qwen2.5-7B 16 71.5 44.1 64.2 [52.8, 71.2] 0/23−19.40∗[−24.75,−14.24] 0.0001
Table S46.Single heads behind the most harmful random sets(Llama-3.1-8B, episodes of Table S45, unmasked score 82.5). The upper
rows mask one head, and the other single heads come from the random sets. The lower rows mask a random 16-head set without the critical
head, (8,9) or (8,11), that it contains. ∆is the paired difference to no mask, with a 95% CI and Holm pover all rows, and∗marks p <0.05 .
Masked heads score∆95% CI Holmp
head (8,9) alone 65.5−16.94∗[−20.34,−13.59] 0.0065
head (8,11) alone 72.2−10.31[−16.25,−4.38] 0.1140
head (2,16) alone 82.6+0.16[−1.94,+2.28] 1.0000
head (8,16) alone 82.9+0.41[−1.31,+2.12] 1.0000
head (8,19) alone 83.4+0.94[−0.16,+2.34] 1.0000
head (8,24) alone 81.7−0.78[−3.16,+1.50] 1.0000
head (17,19) alone 83.4+0.94[+0.16,+2.19] 1.0000
head (27,2) alone 82.3−0.16[−0.47,+0.00] 1.0000
random set 0 without (8,9) 72.0−10.50∗[−14.81,−6.12] 0.0077
random set 4 without (8,11) 80.2−2.28[−4.81,+0.12] 1.0000
random set 11 without (8,9) 80.5−1.97[−5.59,+1.50] 1.0000
random set 15 without (8,11) 69.0−13.50∗[−17.88,−9.00] 0.0072
random set 18 without (8,9) 86.1+3.62[+0.06,+7.75] 1.0000
SAE view of the match.A residual-stream SAE from Llama Scope [ 17], trained on the base model, decomposes the residual
that layer 2 of the Instruct model reads. It has 32,768 features and an FVU of 0.15 on the first 4,096 context positions of a
development episode. With the layer’s RMSNorm folded in, the pre-RoPE logit of a layer-2 head splits exactly into feature
pairs plus bias and error terms. For each question and head, we take the single position right after a context match that receives
the most attention from any matched question token X. We then decompose its logit advantage over 512 random positions of
the same context, keeping the 2,048 context-side features whose activation differs most from those positions. Table S47 shows
that SAE feature pairs carry most of this advantage. The leading pair usually joins a current-token feature of X on the question
side with a context feature that over-represents positions after X. The advantage is spread over many pairs rather than a few.
Table S47.SAE view of the two top Llama heads(32k development episodes). The share is the part of the logit advantage over random
positions carried by feature pairs, as a median over questions. The top-5 column gives the mean share of the positive pair mass in the five
largest pairs. The current-token column gives the fraction of questions whose leading question-side feature puts at least half its mass on X.
The lift column gives, for the leading context-side feature, the median over-representation of positions after X relative to uniform activation.
The last column gives the fraction of questions with a lift of at least 10.
Head questions share by feature pairs top-5 share current token X lift (median) lift≥10
(2,22) 80 0.86 0.087 0.64 14.3 0.70
(2,21) 80 0.78 0.076 0.54 14.8 0.60
V. Chained and multi-paragraph evidence
This appendix asks whether HeadMem’s errors on variable tracking and HotpotQA come from missing the evidence or from
reading it. Table S49 gives, for four retrieval methods, the share of questions whose full answer lies in the B=2,048 selected
tokens and the score among them. On SQuAD a question whose answer HeadMem selects is answered at least as well as
S40

from dense RAG’s chunks, on Llama 92.0 against 88.3 at 32k and 91.5 against 91.0 at 128k. On variable tracking the answer
consists of all five variables of a chain, and no method selects all five for more than 1.3% of the questions at 32k and 128k.
The later statements of a chain share no token with the question, so a single lookup of the question does not reach them.
Table S48 then puts the gold evidence into HeadMem’s own selection and keeps the budget, prompt and decoding.
HeadMem’s selection never holds all five statements of a chain. With them forced in, variable tracking scores 98.8 to 100.0 on
Llama and 89.5 to 92.2 on Qwen2.5, significantly above HeadMem alone and above the full cache at every length. At 128k
every chain spans more than one of the 4,096-token chunks that HeadMem encodes separately, 3.1 on average. The model
therefore combines evidence across chunks when it re-reads the selected tokens. HotpotQA needs two supporting paragraphs,
and both lie fully inside HeadMem’s selection for at most 18.8% of the questions. Forcing them in raises the HotpotQA score
by 8.75 to 22.50 points. The gap to the full cache on these families thus lies in finding the evidence, not in reading it.
Table S48.Oracle evidence(RULER-MQ test episodes, 10 per family, B=2,048 , RULER score). HeadMem is its own selection. Forced in
keeps HeadMem’s selector and budget but puts the question’s gold units into the selection first (VT the five chain statements, HotpotQA the
supporting paragraphs, SQuAD the paragraph). Gold only reads the gold units and the selector’s lead and tail tokens. All units is the share of
questions whose gold units lie fully inside HeadMem’s selection. ∆is forced in minus HeadMem, with 95% CI over episodes.∗marks
Holmp <0.05.
Model FamilyLHeadMem Forced in Gold only FullKV All units∆forced in−HeadMem
Llama-3.1-8B VT 32k 38.5 99.5 100.0 96.0 0.000+61.00∗[+58.00,+64.25]
VT 64k 36.5 100.0 100.0 87.8 0.000+63.50∗[+60.75,+66.75]
VT 128k 35.8 98.8 100.0 60.8 0.000+63.00∗[+60.50,+65.25]
HotpotQA 32k 55.0 67.5 73.8 60.0 0.188+12.50[+5.00,+18.75]
HotpotQA 64k 55.0 63.8 67.5 58.8 0.087+8.75[+1.25,+16.25]
HotpotQA 128k 48.8 63.8 65.0 43.8 0.125+15.00[+5.00,+26.25]
SQuAD 32k 86.2 90.0 85.0 87.5 0.013+3.75[−2.50,+10.00]
SQuAD 64k 76.2 87.5 91.2 81.2 0.075+11.25∗[+6.25,+16.25]
SQuAD 128k 81.2 91.2 97.5 76.2 0.087+10.00∗[+5.00,+15.00]
Qwen2.5-7B VT 32k 29.8 91.2 99.8 66.2 0.000+61.50∗[+57.25,+65.25]
VT 64k 29.2 89.5 100.0 44.5 0.000+60.25∗[+55.00,+65.50]
VT 128k 23.0 92.2 100.0 39.5 0.000+69.25∗[+65.25,+72.75]
HotpotQA 32k 52.5 67.5 72.5 53.8 0.125+15.00∗[+6.25,+25.00]
HotpotQA 64k 48.8 67.5 71.2 45.0 0.075+18.75∗[+12.50,+25.00]
HotpotQA 128k 37.5 60.0 68.8 42.5 0.037+22.50∗[+11.25,+33.75]
SQuAD 32k 72.5 81.2 85.0 72.5 0.013+8.75[+2.50,+15.00]
SQuAD 64k 70.0 83.8 93.8 66.2 0.087+13.75∗[+6.25,+22.50]
SQuAD 128k 68.8 86.2 90.0 52.5 0.050+17.50∗[+8.75,+27.50]
W. Model size and input length
Model size and head budget.We extend the frozen Qwen2.5-Instruct evaluation to 7B, 14B and 32B (YaRN ×4), keeping
each model’s head ranking, PQ-32, 4,096-token index chunks, prompts and greedy decoding fixed. Table S50 compares 16
heads with prespecified counts Kp= 16/39/52 , approximately 2% of each model’s query heads across all layers. The dense
and lexical-fusion baselines retain the paper’s configurations, including the lexical-fusion weight of 0.8, without retuning. The
core set has 10 test episodes per family and length, each with eight questions. On 14B at 128k, the 16-head HeadMem+BM25
gains 10.70 points over dense RAG, CI [6.90,14.40] , Holm p= 0.0036 ; the QA-only difference is 0.63 with CI [−6.25,7.50] .
The separate development sweep over K∈ {1,2,4,8,16,24,32,39,48,52,64} uses two episodes per family and length
and selects 16/32/39 heads for HeadMem and 32/32/64 for its BM25 fusion, averaging equally over the 15 family–length
cells before testing. For 32B, the selected 39 heads raise the held-out 128k score of HeadMem alone from 43.14 to 53.48
(∆ = 10.34 , CI[6.54,13.93] , Holm p= 0.0108 ). The development answer-presence diagnostic already shows a localization
gap with exact keys: 16, 32 and 64 heads give 48.75%, 64.06% and 58.75% at 128k (16 questions per family). Head allocation
therefore matters when transferring the memory across models; parameter count alone does not determine retrieval quality.
Scaling the retrievable input.The independent five-family stress test expands inputs through 128k, 256k, 512k and 1M
while preserving questions, gold documents and relative evidence positions. It uses five test episodes per family and length;
QA distractors are distinct paragraphs from the deduplicated SQuAD/HotpotQA pool, reaching 7,256–7,426 documents
per 1M QA input. At 1M, the 32B/52-head HeadMem+BM25 scores 72.93 versus 50.18 for dense RAG ( ∆ = 22.75 , CI
[17.98,27.90] , Holm p= 0.0032 ) and 67.50 for BM25 + lexical density ( ∆ = 5.43 , CI[2.95,8.15] , Holm p= 0.306 ). Its QA
score is 67.50 versus 61.25 and 63.75, respectively, with neither QA difference significant after Holm correction. These results
S41

Table S49.Answer presence and score given it(RULER-MQ test episodes, 80 questions per cell, B=2,048 ). Full answer is the share of
questions whose reference answers all occur in the selected tokens. If full is the RULER score among those questions, and – marks an empty
cell.
32k 128k
Model Family Method Score Full answer If full Score Full answer If full
Llama-3.1-8B VT HeadMem 38.5 0.000 – 35.8 0.013 60.0
VT HeadMem+BM25 38.5 0.000 – 35.8 0.013 60.0
VT Dense RAG + reranker 27.0 0.013 100.0 24.0 0.000 –
VT BM25, same selector 25.0 0.000 – 19.5 0.000 –
HotpotQA HeadMem 55.0 0.887 62.0 48.8 0.762 54.1
HotpotQA HeadMem+BM25 60.0 0.925 63.5 53.8 0.850 57.4
HotpotQA Dense RAG + reranker 72.5 0.950 75.0 57.5 0.875 61.4
HotpotQA BM25, same selector 56.2 0.787 68.3 50.0 0.787 58.7
SQuAD HeadMem 86.2 0.938 92.0 81.2 0.887 91.5
SQuAD HeadMem+BM25 88.8 0.963 92.2 85.0 0.963 88.3
SQuAD Dense RAG + reranker 85.0 0.963 88.3 88.8 0.975 91.0
SQuAD BM25, same selector 78.8 0.875 90.0 76.2 0.875 87.1
Qwen2.5-7B VT HeadMem 29.8 0.000 – 23.0 0.013 60.0
VT HeadMem+BM25 29.8 0.000 – 23.0 0.013 60.0
VT Dense RAG + reranker 25.2 0.013 60.0 22.2 0.000 –
VT BM25, same selector 24.2 0.000 – 19.2 0.000 –
HotpotQA HeadMem 52.5 0.838 61.2 37.5 0.650 53.8
HotpotQA HeadMem+BM25 61.2 0.900 63.9 51.2 0.863 55.1
HotpotQA Dense RAG + reranker 55.0 0.938 57.3 52.5 0.887 57.7
HotpotQA BM25, same selector 50.0 0.863 55.1 51.2 0.863 55.1
SQuAD HeadMem 72.5 0.875 82.9 68.8 0.775 87.1
SQuAD HeadMem+BM25 78.8 0.950 82.9 81.2 0.925 87.8
SQuAD Dense RAG + reranker 76.2 0.975 78.2 81.2 0.963 84.4
SQuAD BM25, same selector 72.5 0.863 84.1 75.0 0.912 82.2
Table S50.Model size and a 1M-token stress test.Each cell is five-family macro score / natural-text QA macro score ( ×100 ); all methods
read 2,048 tokens. The QA subset comprises SQuAD and HotpotQA. Kp= 16/39/52 for 7B/14B/32B. Panel (a) uses the original core test
episodes; panel (b) uses an independent corpus-expansion test, mq_unique_docs_v1 . Dense denotes dense RAG with reranking, and
Lex denotes BM25 + lexical density. All values are held-out test scores.
Model InputHeadMem
16 headsHeadMem+BM25
16 headsHeadMem+BM25
Kpheads Dense Lex
(a) Original core: 400 questions per length, including 160 QA questions
7B 32k 66.58 / 62.50 72.14 / 70.00 72.14 / 70.00 66.99 / 65.63 68.89 / 66.88
64k 65.54 / 59.38 69.91 / 66.88 69.91 / 66.88 66.71 / 70.63 67.34 / 66.25
128k 60.91 / 53.13 68.23 / 66.25 68.23 / 66.25 61.76 / 66.88 67.85 / 66.88
14B 32k 65.79 / 65.00 71.16 / 69.38 71.14 / 71.25 69.04 / 72.50 70.88 / 73.75
64k 65.63 / 55.63 71.25 / 64.38 70.33 / 65.63 65.34 / 68.75 67.19 / 65.00
128k 67.11 / 60.63 71.80 / 70.00 73.04 / 73.75 61.10 / 69.38 69.61 / 73.75
32B 32k 48.39 / 35.63 72.50 / 70.63 72.20 / 71.25 72.18 / 80.00 73.49 / 76.25
64k 44.33 / 28.13 68.43 / 63.75 69.79 / 63.75 68.34 / 73.75 70.03 / 70.63
128k 43.14 / 26.25 69.91 / 68.75 72.14 / 66.25 63.81 / 74.38 70.79 / 73.13
(b) Independent 1M stress test: 200 questions, including 80 QA questions
7B 1M 56.05 / 42.50 67.55 / 60.00 67.55 / 60.00 48.90 / 55.00 63.13 / 55.00
14B 1M 66.75 / 55.00 68.63 / 61.25 67.33 / 65.00 49.38 / 58.75 66.50 / 67.50
32B 1M 32.45 / 16.25 68.40 / 65.00 72.93 / 67.50 50.18 / 61.25 67.50 / 63.75
establish useful answering over 1M indexed tokens with a fixed 2k reading budget and no additional neural retrieval model.
For natural-text transfer, Table S51 separates the original InfiniteBench books (86 books, 351 En.QA and 229 En.MC
questions) from a controlled distractor-book extension. The latter keeps the same 27 complete target books and 191 questions
(112 QA, 79 MC) at 128k/256k/512k/1M, adding distinct other books while keeping each target centered and each shorter
S42

input a contiguous part of the longer one. This is an InfiniteBench-derived input expansion; the original books reach 745,586
Qwen tokens, and the derived 1M inputs contain 4–8 books. At an 8k reading budget, 32B/52-head HeadMem+BM25 keeps
MC accuracy at 77.22 across all four lengths, with QA F1 changing from 13.84 to 12.65; dense RAG reaches 82.28 and
14.13 at 1M. The advantage over dense RAG does not grow significantly with input length in any of the twelve planned
model–task–budget comparisons (all CIs include zero; all Holm p= 1 ). The extended input is an indexed retrieval pool, with
the same frozen model answering from 2k or 8k selected tokens.
Table S51.Whole books and controlled input expansion.Each cell reports En.QA F1 / En.MC accuracy ( ×100 ), with Kp= 16/39/52
heads for the two HeadMem rows of 7B/14B/32B. Native uses all 580 original questions; the derived columns use the same 191 questions
across lengths. Bis the number of context tokens read to answer. Native and derived columns contain different question sets and are not
paired length comparisons. BM25 and dense RAG with reranking are evaluated on the identical questions and input for each column.
Model MethodNative
B= 8kDerived 128k
B= 8kDerived 1M
B= 8kDerived 1M
B= 2k
7B HeadMem 14.37 / 63.32 12.64 / 63.29 8.84 / 46.84 7.50 / 41.77
HeadMem+BM25 17.72 / 69.00 12.50 / 65.82 12.95 / 64.56 9.76 / 58.23
BM25 19.85 / 69.43 14.43 / 64.56 9.02 / 63.29 8.34 / 55.70
Dense RAG + reranker 21.66 / 72.93 15.10 / 69.62 16.57 / 59.49 14.17 / 62.03
14B HeadMem 12.17 / 63.32 12.26 / 69.62 8.17 / 58.23 7.03 / 48.10
HeadMem+BM25 14.83 / 73.36 12.95 / 68.35 10.49 / 67.09 9.62 / 60.76
BM25 14.33 / 77.73 13.77 / 73.42 9.63 / 69.62 8.75 / 64.56
Dense RAG + reranker 15.63 / 80.79 14.98 / 79.75 13.08 / 75.95 12.58 / 77.22
32B HeadMem 12.94 / 67.25 12.46 / 72.15 5.99 / 40.51 4.19 / 39.24
HeadMem+BM25 16.49 / 78.17 13.84 / 77.22 12.65 / 77.22 7.79 / 67.09
BM25 16.52 / 79.48 14.33 / 78.48 11.95 / 81.01 9.00 / 72.15
Dense RAG + reranker 17.29 / 84.72 15.42 / 84.81 14.13 / 82.28 13.42 / 75.95
For these new studies, paired CIs and sign-flip tests use 10,000 draws: episodes stratified by task for the multi-question
tests, and whole books with question-weighted scores for InfiniteBench. Core baseline comparisons apply Holm correction
across both baselines, models, methods and lengths separately for each head-choice policy and for all-task versus QA scores
(36 tests for fixed 16 heads); the corresponding 1M stress-test contrast belongs to the 32-test proportional-head family over all
four lengths. The selected-head versus 16-head core contrast uses its 18-test all-task family. The book-length test corrects the
twelve prespecified interactions [hybrid−dense] 1M−[hybrid−dense] 128k across three models, two tasks and two budgets;
the tabulated endpoint scores are descriptive.
X. SAE codec and features
Training.One Top- kSAE [ 14] is trained per KV head in G(14 for Llama-3.1-8B-Instruct) on that head’s pre-RoPE keys.
The training set holds about 2.4M keys from sink-prefixed 511-token WikiText-2 windows [ 41]. Each SAE has D= 8,192
latents (expansion 64 over d= 128 ) and k= 32 . It is trained with the MSE loss for 20k Adam steps with batch 4,096 and
learning rate 10−3. Encoding and decoding follow Eq. (S1). At query time, scoring needs only W⊤
decqper question token and
a gather over the stored ids. The term q⊤bdeccancels in the softmax. Storage is 32 int16 ids and 32 fp16 values per head
(128 B), or uint8 values with an fp16 per-token scale (98 B). Mean FVU on WikiText-2 validation keys is 0.419, 0.286, 0.168
and 0.069 fork= 4,8,16,32. Table S39 gives the resulting development presence.
Use as a codec.SAE-32 is an alternative sparse codec from the same code family as the S3-Attention index. On development
episodes, it reaches the presence of exact keys (0.801 and 0.822 against 0.801 and 0.809) at four times the bytes of PQ-32. It is
not significantly different from PQ-32 in eight of the nine test comparisons (Appendix J).
Feature voting on the detected heads (Tables S52 and S53).The S3-Attention index [ 40] stores SAE feature ids in an
inverted index. It weights the votes of the question’s features by inverse document frequency and drops very frequent features.
Table S52 applies these choices one at a time to the SAE codes of the 16 detected heads. The reweighted codes are scored with
S43

HeadMem’s exact question queries and per-head softmax. Decoded SAE-32 codes reproduce exact keys (0.801 and 0.822
against 0.801 and 0.809). Binary feature ids value each active feature at the head’s mean activation. They keep most of the
signal (0.769 and 0.779). IDF weighting lowers presence at 32k (0.751) and removes the signal at 128k (0.143). The IDF form
of the S3-Attention index behaves the same way (0.784 and 0.238). IDF on binary ids lowers presence to 0.613 at 32k and
removes the signal at 128k (0.108). Dropping the features active at more than 5% of the positions removes it at both lengths
(0.226 and 0.108). The same holds for a threshold of 1% (0.210 and 0.079). SAE-16 and SAE-8 codes follow the same pattern.
Table S53 serves the binary ids from an inverted index. For each question token, the index reads the postings of only the top- m
features ranked by q⊤df(the decoder atom of feature f). With m= 1,024 , 256 and 64 the index reads 8.6%, 3.3% and 1.5%
of the postings at 32k. It keeps 0.464, 0.340 and 0.314 at 32k and 0.276, 0.220 and 0.160 at 128k. The full scan of the same
ids keeps 0.769 and 0.779. On an idle GPU at 128k, the lookup with m= 64 takes 0.029 s per question against 0.053 s for
the full scan. A one-time postings build of 0.163 s precedes it. With 1M tokens, these times are 0.049 s, 0.190 s and 0.393 s.
Feature voting therefore fails through its aggregation over all heads (Section 4.4), its IDF and stop-feature weighting and its
pruned lookup. It does not fail through the SAE codes themselves.
Table S52.SAE feature scoring on the 16 detected heads(Llama-3.1-8B-Instruct, development answer presence of the B=2,048 selection,
16 questions per family cell). All rows use chunk-local keys, the bare question and a per-head softmax. Rows with stored activations use the
decoded SAE key. Binary feature ids value every active feature at the head’s mean activation. This is the storage of the S3-Attention index.
IDF multiplies the activations by logL+1
dff+1and normalizes them. S3-Attention IDF multiplies them by1
log(1+df f)+1. Rows with df > xL
dropped remove the features active at more than a sharexof theLpositions.
Codes and scoring NIAH-MK NIAH-MV VT QA-SQuAD QA-Hotpot Mean
32k tokens
exact keys (reference) 1.000 0.906 0.413 1.000 0.688 0.801
SAE-32, stored activations (decoded keys) 1.000 0.906 0.413 1.000 0.688 0.801
SAE-32, binary feature ids 1.000 0.906 0.438 0.938 0.562 0.769
SAE-32, IDF-weighted 1.000 0.906 0.413 1.000 0.438 0.751
SAE-32, S3-Attention IDF 1.000 0.906 0.388 1.000 0.625 0.784
SAE-32, binary ids, IDF-weighted 1.000 0.641 0.425 0.625 0.375 0.613
SAE-32, binary ids, S3-Attention IDF 1.000 0.906 0.413 0.875 0.562 0.751
SAE-32, features with df>0.05Ldropped 0.062 0.078 0.363 0.438 0.188 0.226
SAE-32, features with df>0.01Ldropped 0.000 0.062 0.425 0.375 0.188 0.210
SAE-16, stored activations 1.000 0.906 0.388 0.938 0.625 0.771
SAE-16, IDF-weighted 1.000 0.891 0.400 1.000 0.562 0.771
SAE-16, S3-Attention IDF 1.000 0.906 0.388 1.000 0.562 0.771
SAE-16, df>0.05Ldropped 0.125 0.141 0.212 0.750 0.562 0.358
SAE-16, df>0.01Ldropped 0.062 0.047 0.400 0.500 0.562 0.314
SAE-8, stored activations 1.000 0.906 0.388 0.875 0.562 0.746
SAE-8, IDF-weighted 0.875 0.500 0.400 1.000 0.562 0.667
SAE-8, S3-Attention IDF 1.000 0.891 0.338 0.938 0.625 0.758
SAE-8, df>0.05Ldropped 0.188 0.156 0.087 0.562 0.750 0.349
SAE-8, df>0.01Ldropped 0.062 0.047 0.387 0.375 0.375 0.249
128k tokens
exact keys (reference) 1.000 0.969 0.512 0.875 0.688 0.809
SAE-32, stored activations (decoded keys) 1.000 0.984 0.500 0.875 0.750 0.822
SAE-32, binary feature ids 1.000 0.984 0.537 0.875 0.500 0.779
SAE-32, IDF-weighted 0.000 0.016 0.325 0.312 0.062 0.143
SAE-32, S3-Attention IDF 0.000 0.078 0.300 0.500 0.312 0.238
SAE-32, binary ids, IDF-weighted 0.000 0.016 0.400 0.062 0.062 0.108
SAE-32, binary ids, S3-Attention IDF 0.062 0.047 0.375 0.500 0.250 0.247
SAE-32, features with df>0.05Ldropped 0.000 0.016 0.213 0.250 0.062 0.108
SAE-32, features with df>0.01Ldropped 0.000 0.047 0.162 0.188 0.000 0.079
SAE-16, stored activations 1.000 0.969 0.450 0.750 0.625 0.759
SAE-16, IDF-weighted 0.000 0.047 0.338 0.375 0.188 0.189
SAE-16, S3-Attention IDF 0.000 0.047 0.287 0.375 0.250 0.192
SAE-16, df>0.05Ldropped 0.000 0.000 0.125 0.250 0.188 0.113
SAE-16, df>0.01Ldropped 0.000 0.000 0.250 0.125 0.062 0.087
SAE-8, stored activations 0.875 0.891 0.388 0.500 0.375 0.606
SAE-8, IDF-weighted 0.000 0.031 0.338 0.188 0.125 0.136
SAE-8, S3-Attention IDF 0.000 0.031 0.288 0.375 0.188 0.176
SAE-8, df>0.05Ldropped 0.000 0.094 0.075 0.188 0.188 0.109
SAE-8, df>0.01Ldropped 0.000 0.000 0.350 0.375 0.000 0.145
Y. Question specificity and the in-context reference
This appendix complements Section 4.4 (development answer presence, Llama-3.1-8B-Instruct,B=2,048).
Each RULER-MQ context holds all eight answers. We therefore compare a question’s own presence with its presence in the
S44

Table S53.Serving binary SAE ids from an inverted index(SAE-32 feature ids of the 16 detected heads, Llama-3.1-8B-Instruct,
development answer presence, B=2,048 , 16 questions per family cell). For each question token, the index reads only the postings of the
top-mfeatures by q⊤df. The dense scan reads every posting. The Read column gives the postings read divided by the postings of the dense
scan.
Lookup NIAH-MK NIAH-MV VT QA-SQuAD QA-Hotpot Mean Read
32k tokens
binary ids, every posting (dense scan) 1.000 0.906 0.438 0.938 0.562 0.769 1.000
inverted index, top-1,024 features per question token 0.688 0.297 0.463 0.438 0.438 0.464 0.086
inverted index, top-256 0.375 0.188 0.513 0.438 0.188 0.340 0.033
inverted index, top-64 0.375 0.156 0.537 0.312 0.188 0.314 0.015
128k tokens
binary ids, every posting (dense scan) 1.000 0.984 0.537 0.875 0.500 0.779 1.000
inverted index, top-1,024 features per question token 0.438 0.219 0.413 0.250 0.062 0.276 0.085
inverted index, top-256 0.250 0.125 0.413 0.250 0.062 0.220 0.032
inverted index, top-64 0.125 0.062 0.425 0.125 0.062 0.160 0.015
other questions’ selections (exact keys). Multi-key NIAH uses one needle template and is question-agnostic for both methods
(HeadMem 1.00/1.00, BM25 0.94/0.94 and 0.94/0.88). HeadMem’s variable-tracking edge is mostly question-agnostic
(0.41/0.39, 0.51/0.35). QA selections are question-specific, and HeadMem has the higher own presence at 128k (SQuAD 0.88
vs. 0.81, HotpotQA 0.69 vs. 0.56). In context (block (v), GemFilter-style [ 52], not query-agnostic), the top-16 heads reach
0.913/0.812 and raw layer-13 logits reach 0.849/0.728. At 128k, HeadMem (0.809) reaches the in-context heads and exceeds
the in-context layer-13 logits. At 32k, the gap comes from the query, not the keys. Indeed, an out-of-context last-token query
on in-context keys gives 0.634/0.285, close to or below its presence on chunk-local keys (0.619/0.478).
Z. Efficiency
Two benchmarks run on one otherwise idle H200 NVL GPU (141 GB). Both use Llama-3.1-8B-Instruct with one HotpotQA
RULER-MQ test episode of 8 questions per length. Timings are CUDA-synchronised. Peak memory is the maximum allocated
GPU memory during a step minus the memory allocated before it. The LLM weights are therefore excluded.
End to end (Figure 4).Table S54 times every stage in the configuration of the accuracy runs. The build runs once per
context. Questions are processed one at a time. For each question, the table times the retrieval and the greedy answer over the
B=2,048 selected tokens inside the task prompt. FullKV prefills the prompt prefix and the context once and decodes each
question on its cache. FullKV is not run at 1M, where its cache takes 128 GiB. The total for Qquestions is build +Q· (retrieval
+answer). HeadMem-2’s build plus retrieval (without the answer) undercuts dense RAG from the first question at 32k and
from six questions at 128k. With the answer, its total undercuts dense RAG from the first question at 32k and from five
questions at 128k. It undercuts FullKV at every Qat both lengths. At 32k, decoding on the cache is cheap (0.157 s per
question), yet the 16-head HeadMem also has a lower total than FullKV at every Q. Building several chunks per forward (8
for 16 heads, 32 for two heads) barely shortens the build. With 16 heads at 128k, the batched build takes 5.685 s vs. 5.729 s for
one chunk per forward. With two heads, it takes 0.619 vs. 0.664 s, at 14.78 instead of 0.49 GiB peak memory. The time gain is
small because each 4,097-token chunk already occupies the GPU. The batched builds select the same tokens as one chunk per
forward for all eight questions. Every reported run builds one chunk per forward.
Components.Table S55 comes from a separate run under the same protocol, with its own baselines. It adds the SAE-32
codec and the peak memory of retrieval. With 16 heads (deepest layer 27), the build takes 1.401 s, 5.720 s and 46.359 s at 32k,
128k and 1M with PQ-32 codes, and 1.467 s, 6.000 s and 48.528 s with SAE-32 codes. The PQ-32 builds agree with Table S54
within 1%, and their per-question retrieval times within 25%. Section 4.5 quotes Table S54.
S45

Table S54.End-to-end cost(Llama-3.1-8B-Instruct, idle H200 NVL 141 GB, one HotpotQA RULER-MQ test episode of 8 questions per
length, B=2,048 ). Build runs once per context. For FullKV , it is the prefill of prompt prefix and context. Retrieval and answer are means
per question. For FullKV , these columns give decoding on the cache. Peak is the GPU memory of the build without weights. Total (Q)=
build+Q·(retrieval+answer), in seconds.
Total forQquestions (s)
L(tokens) Method B/token Build (s) Retrieval (s) Answer (s) Peak (GiB)Q=18 32 128 512
32k (31,988) FullKV 131,072 1.764 – 0.157 8.63 1.92 3.02 6.80 21.90 82.30
Dense RAG + reranker – 0.655 0.113 0.125 0.14 0.89 2.56 8.26 31.07 122.32
BM25 – – 0.006 0.108 – 0.11 0.91 3.63 14.54 58.16
HeadMem (PQ-32) 448 1.395 0.024 0.115 0.67 1.53 2.51 5.84 19.17 72.50
HeadMem-2 32 0.164 0.006 0.149 0.49 0.32 1.40 5.11 19.97 79.37
128k (130,296) FullKV 131,072 17.695 – 0.505 31.55 18.20 21.73 33.84 82.29 276.06
Dense RAG + reranker – 0.234 0.088 0.126 0.15 0.45 1.95 7.08 27.63 109.82
BM25 – – 0.023 0.109 – 0.13 1.05 4.21 16.86 67.43
HeadMem (PQ-32) 448 5.729 0.038 0.105 0.71 5.87 6.87 10.30 24.01 78.85
HeadMem-2 32 0.664 0.009 0.111 0.49 0.78 1.63 4.51 16.04 62.19
1M (1,047,931) Dense RAG + reranker – 1.720 0.085 0.140 0.16 1.94 3.52 8.91 30.47 116.71
BM25 – – 0.200 0.175 – 0.38 3.00 12.01 48.03 192.11
HeadMem (PQ-32) 448 46.264 0.341 0.170 1.09 46.77 50.35 62.60 111.60 307.61
HeadMem-2 32 5.358 0.058 0.176 0.52 5.59 7.23 12.85 35.32 125.22
Table S55.Cost per context and per question on an idle GPU(Llama-3.1-8B-Instruct, one H200 NVL 141 GB running no other job, one
HotpotQA test episode of 8 questions per length). This is a separate run from Table S54, whose numbers the main text quotes. Index is the
one-time build per context. For HeadMem, it is the chunk-local forward up to the deepest retrieval layer plus key encoding. For dense RAG,
it covers the bge-small-en-v1.5 embeddings of 256-token chunks. Retrieval / q is the time per question. For dense RAG, it covers question
embedding and reranking of the top 100 chunks. BM25 recomputes its chunk statistics per question. Peak GPU is the maximum allocated
memory during the step minus the memory before it, with LLM weights excluded. – marks values that are not recorded or not applicable.
Peak GPU (GiB)
L(tokens) Method Index (s) Retrieval / q (s) index retrieval B/token
32k (31,988) HeadMem, PQ-32 1.401 0.029 0.670 0.021 448
HeadMem, SAE-32 1.467 0.019 0.701 0.132 1,792
Dense RAG + reranker 0.125 0.089 0.143 – –
BM25 – 0.005 – – –
128k (130,296) HeadMem, PQ-32 5.720 0.038 0.711 0.075 448
HeadMem, SAE-32 6.000 0.040 0.865 0.525 1,792
Dense RAG + reranker 0.228 0.087 0.153 – –
BM25 – 0.021 – – –
1M (1,047,931) HeadMem, PQ-32 46.359 0.326 1.094 0.573 448
HeadMem, SAE-32 48.528 0.184 3.579 4.133 1,792
Dense RAG + reranker 1.697 0.085 0.158 – –
BM25 – 0.207 – – –
S46