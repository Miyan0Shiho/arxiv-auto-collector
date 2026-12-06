# D-ACR: Dialogue-Aware Context Retrieval for Long-Term Conversational Memory

**Authors**: Nayoung Choi, Jonathan Zhang, Jinho D. Choi

**Published**: 2026-12-01 14:59:28

**PDF URL**: [https://arxiv.org/pdf/2612.01976v1](https://arxiv.org/pdf/2612.01976v1)

## Abstract
AI assistants now accumulate conversation history spanning days, months, or years, making retrieval of past context essential for grounded responses. Users may seek specific details from prior interactions, either explicitly through history search or implicitly during ongoing conversations. Unlike typical document retrieval in RAG settings, dialogue history forms a coherent sequential discourse in which the meaning of an utterance depends on its surrounding context. Existing approaches construct dialogue retrieval units through segmentation, summarization, or hybrid memory construction, but these units are constructed offline and therefore cannot adapt to the information needs expressed by the current query. We propose D-ACR (Dialogue-Aware Context Retrieval), which dynamically identifies relevant segments at query time via KadaneDial, our adaptation of Kadane's maximum-subarray algorithm to the dialogue domain. Across four conversational memory benchmarks and four backbone LLMs, D-ACR achieves the highest retrieval hit and recall while retrieving fewer turns than other strong methods, and maintains stable performance regardless of the backbone LLM.

## Full Text


<!-- PDF content starts -->

D-ACR: Dialogue-Aware Context Retrieval for Long-Term Conversational
Memory
Nayoung Choi
Computer Science
Emory University
Atlanta, Georgia, USA
nayoung.choi@emory.eduJonathan Zhang
Computer Science
Emory University
Atlanta, Georgia, USA
jonathan.zhang2@emory.eduJinho D. Choi
Computer Science
Emory University
Atlanta, Georgia, USA
jinho.choi@emory.edu
Abstract
AI assistants now accumulate conversation his-
tory spanning days, months, or years, making
retrieval of past context essential for grounded
responses. Users may seek specific details from
prior interactions, either explicitly through his-
tory search or implicitly during ongoing con-
versations. Unlike typical document retrieval in
RAG settings, dialogue history forms a coher-
ent sequential discourse in which the meaning
of an utterance depends on its surrounding con-
text. Existing approaches construct dialogue
retrieval units through segmentation, summa-
rization, or hybrid memory construction, but
these units are constructed offline and there-
fore cannot adapt to the information needs
expressed by the current query. We propose
D-ACR(Dialogue-AwareContextRetrieval),
which dynamically identifies relevant segments
at query time via KADANEDIAL, our adapta-
tion of Kadane’s maximum-subarray algorithm
to the dialogue domain. Across four conversa-
tional memory benchmarks and four backbone
LLMs, D-ACR achieves the highest retrieval
hit and recall while retrieving fewer turns than
other strong methods, and maintains stable per-
formance regardless of the backbone LLM.
1 Introduction
AI assistants such as ChatGPT (OpenAI, 2024) and
Claude (Anthropic, 2024) have become integral
to users’ daily workflows, enabling open-domain
conversations that accumulate over days, months,
or years. As this conversational history grows, it
becomes a rich repository of shared context, es-
tablished knowledge, and prior decisions. Two us-
age patterns emerge from this accumulation. First,
users explicitly search their conversation history
through dedicated search interfaces now offered
by major AI assistants to locate a past exchange.
Second, users pose a question during an ongoing
conversation that assumes shared context from a
past conversation, with no explicit retrieval intent.While dialogue histories can be summarized into
user profiles and persistent memories (Zhong et al.,
2024; Xu et al., 2025; Park et al., 2026; Wang et al.,
2026), users may still need access to specific de-
tails from past conversations that are not captured
in such high-level summaries.
However, retrieving such details from dialogue
history presents unique challenges. In contrast to
typical Retrieval-Augmented Generation (RAG)
settings (Lewis et al., 2020), where retrieval is per-
formed over independent documents or passages,
dialogue history forms a coherent sequential dis-
course in which the meaning of an utterance of-
ten depends on surrounding context (Grosz and
Sidner, 1986). Consequently, defining appropri-
ate retrieval units is itself non-trivial. Prior work
has typically relied on natural dialogue units such
as turns or sessions, or proposed various forms of
memory construction over past dialogue, includ-
ing segmentation, summarization, and hybrid ap-
proaches (Maharana et al., 2024; Lu et al., 2023;
Yuan et al., 2025; Pan et al., 2025), to better capture
meaning across turns. However, despite their differ-
ences, these approaches construct memory offline
and the resulting retrieval units cannot adapt to the
information needs of the current query, splitting or
discarding evidence that a later query requires.
We introduceD-ACR(Dialogue-AwareContext
Retrieval), a method that dynamically retrieves
query-conditioned segments from dialogue history
while preserving their surrounding context (Fig-
ure 1). Given the current user query, D-ACR scores
all prior turns by their relevance to the query, then
identifies contiguous spans of sustained relevance
via KADANEDIAL, our adaptation of Kadane’s
max-subarray algorithm (Bentley, 1984) to the di-
alogue domain. Because segmentation is query-
conditioned, the same dialogue history may yield
different segments for different queries. Two spans
split by an offline segmentation method may merge
when the current query spans both, or a single
arXiv:2612.01976v1  [cs.AI]  1 Dec 2026

44sessions, 484 turnsHow many hours did I spend driving to my three roadtrips?Session 6Trip to Outer BanksSession 7Trip to the mountains in TennesseeSession 29Trip to Washington D.C.
Where did I redeem a $5 coupon on coffee creamer?50sessions, 529 turns
Session 43Organizing coupons/receipts...Cartwheel app tips ...
👩I've been using the app from Target… 
🤖Using a binder with labeled sections …
👩I actually redeemeda $5 coupon …
🤖Many retailers, like Target, send coupons …… Cartwheel appdiscussion continues  …Figure 1: Two retrieval scenarios in dialogue history, illustrated with examples from LongMemEval (Wu et al.,
2025).(Left)The relevant context for the query“Where did I redeem a $5 coupon on coffee creamer?”is contained
in a span of four turns within Session 43. A single turn alone is insufficient, and the additional context must be
retrieved from the surrounding turns within the span to answer the question.(Right)The answer to the query
“How many hours did I spend driving to my three road trips?”requires evidence from three non-adjacent sessions
(Sessions 6, 7, and 29). Effective retrieval must identify contiguous dialogue spans that preserve local context, while
also aggregating evidence across multiple sessions when necessary.
coarse segment may yield finer-grained context
when the query demands only part of it. We evalu-
ate D-ACR on four conversational memory bench-
marks against other memory construction methods
that differ in how they define and construct memory
units, across closed- and open-source LLMs. Our
contributions can be summarized as follows:
•We investigate retrieval unit design for con-
versational memory, showing how different
memory construction strategies affect the abil-
ity to recover relevant dialogue context.
•We present KADANEDIAL, an algorithm that
identifies coherent dialogue segments on-
demand by adapting Kadane’s max-subarray
algorithm to the dialogue domain.
•We provide comprehensive evaluations on
four benchmarks across four LLMs and an-
alyze how query-conditioned segmentation
improves retrieval and downstream answer
quality in long-term conversations.
2 Related work
Retrieval-Augmented GenerationRetrieval-
augmented generation (Lewis et al., 2020) aug-
ments language model generation by retrieving rel-
evant passages from an external corpus. Sparse
retrieval methods such as BM25 (Robertson and
Zaragoza, 2009) and dense retrieval methods (Izac-
ard et al., 2022; Chen et al., 2024) have been widely
applied to document corpora, where each passage
is an independent unit with self-contained meaning.
When applied to dialogue history, these methods
retrieve the top- kturns most similar to the query
(Wu et al., 2025; Maharana et al., 2024). However,
a single dialogue turn rarely carries sufficient con-
text on its own, as retrieving it in isolation strips
away the discourse context needed to interpret it.Long-term Conversational MemoryTo support
retrieval over accumulated dialogue history, prior
work has proposed various forms of memory con-
struction. Summarization-based methods compress
dialogue history into concise memory units (Yuan
et al., 2025; Wang et al., 2025), while segmentation-
based methods partition conversations into topical
segments, and retrieve at the segment level (Pan
et al., 2025). Hybrid approaches combine both
strategies (Lu et al., 2023). Despite their differ-
ences, all of these methods fix retrieval units before
the query is known, so neither the boundaries nor
the summaries can be optimal for the query they
must later serve.
Conversational Memory BenchmarksSeveral
benchmarks have been proposed to evaluate con-
versational memory. LoCoMo (Maharana et al.,
2024) consists of long-term dialogues spanning up
to 32 sessions, averaging 600 turns per dialogue,
covering question answering, event summarization,
and multimodal generation. LongMemEval (Wu
et al., 2025) features dialogues spanning up to 57
sessions with about 500 turns, evaluating five core
memory abilities: information extraction, multi-
session reasoning, temporal reasoning, knowledge
updates, and abstention. Long-MT-Bench+ (Pan
et al., 2025) reconstructs MT-Bench+ (Lu et al.,
2023) into longer conversations by merging con-
secutive sessions into averaging 130 turns, form-
ing multi-topic dialogues with evaluation ques-
tions. SCM4LLMs (Wang et al., 2025) provides
dialogues averaging 130 turns across long-term di-
alogue, book, and meeting summarization tasks.
3 Method
D-ACR treats dialogue history not as a bag of inde-
pendent turns, but as a sequential discourse where

meaning emerges from context. To operationalize
this, D-ACR scores all prior dialogue against the
current query and identifies contiguous spans of
sustained relevance. Given the current user query
at turn n, denoted as qn, the dialogue history is rep-
resented as H= [h 1, h2, . . . , h n−1], where each
hkis a dialogue turn consisting of a user–agent
turn pair (qk, ak). Each turn-pair is concatenated
into a single unit, hk= [q k;ak], and encoded using
a bi-encoder retriever B1, yielding a sequence of
history embeddings:
H= [h 1, h2, . . . , h n−1];h k= [qk;ak]
Hemb= [B(h 1),B(h 2), . . . ,B(h n−1)]∈R(n−1)×d
History embeddings can be stored alongside the
raw dialogue text, making retrieval efficient re-
gardless of history length. At query time, the
user query qnis encoded into an embedding qemb
n.
This embedding is compared against the turn-
pair-level history embeddings Hembto obtain a
relevance-score sequence S. Using S, KADANE-
DIAL(Algorithm 1) identifies one or more consec-
utive spans in the dialogue history whose cumu-
lative relevance remains high, for example, spans
[hs1:e1],[h s2:e2], . . . ,[h sx:ex], where each span cor-
responds to a slice of consecutive conversation.
These spans are then concatenated in their original
chronological order to preserve dialogue continuity,
forming the retrieved context H′. This continuity-
preserving sequence H′is provided to the AI agent
as context to answer the currentq nas:
qemb
n= B(q n)∈Rd×1
S=Hemb·qnemb∈R(n−1)×1
H′=KadaneDial(S)
an=LLM([H′;qn])
In KADANEDIAL, the classic Kadane’s algorithm
(L7–L14) is adapted to identify salient context
spans in long-form dialogue. The relevance score
sequence Sis reinterpreted as a one-dimensional
signal, where consecutive high-scoring regions in-
dicate discourse spans that are locally coherent and
relevant to the current query. To account for varia-
tion in score distributions across heterogeneous
dialogues and queries, we standardize the rele-
vance signal using z-score normalization and apply
a gain shift controlled by τ(L1–L4). Here, ziis
the normalized relevance score at position i, and
1A bi-encoder independently encodes each input using shared
parameters, enabling efficient embedding-based relevance
computation (Lei et al., 2023).gi=z i−τmeasures its excess over a threshold τ:
positive values increase a span’s cumulative gain,
while negative values decrease it. The algorithm
then iteratively identifies additional spans, termi-
nating once the best remaining span’s cumulative
gain falls below a stopping threshold θ; the top-1
span is always retained so that at least one segment
is returned. This design prioritizes recall over pre-
cision, favoring the inclusion of borderline-relevant
context over the risk of omitting critical evidence.
Algorithm 1:KADANEDIAL
Input :scoresS= [s 1, . . . , s n−1],
gain thresholdτ,
stopping thresholdθ
Output :A set of dialogue segmentsH′
1µ←1
n−1Pn−1
i=1si;
2σ←q
1
n−1Pn−1
i=1(si−µ)2;
3z←[z i]n−1
i=1wherez i=si−µ
σ;
4g←[g i]n−1
i=1whereg i=zi−τ;
5H′← ∅;
6whiletruedo
7m←0,m∗← −∞,i s←1,i temp←1;
8forj= 1ton−1do
9ifm+g j> gjthen
10m←m+g j;
11else
12m←g j,itemp←j;
13ifm > m∗then
14m∗←m,(i s, ie)←(i temp, j);
15ifH′̸=∅andm∗< θthen break;
16H′← H′∪ {(i s, ie)};
17g k← −∞ ∀k∈ {i s, . . . , i e};
18returnH′
Complexity.Each pass is a single O(n) scan that
selects (sj, ej) = arg max s≤ePe
i=sgiover unse-
lected positions and masks the selected positions
(gi← −∞ ), so the selected spans are disjoint and
selectingkspans costsO(kn).
4 Experiment
4.1 Benchmarks
We evaluate on four conversational memory bench-
marks: LoCoMo ,LongMemEval ,Long-MT-Bench+ ,
andSCM4LLMs (Table 1). LongMemEval features
the longest conversations, averaging 48 sessions,
498 turns, and 103k tokens per conversation, while
LoCoMo contains the most test queries with roughly
2k in total. To keep LLM API costs manageable2,
we use 100 conversations from LongMemEval ,
2Evaluating all instances would require a prohibitively large
number of API calls due to the use of multiple LLM-based
baselines and LLM-as-a-judge evaluation in our experiment.

which pairs each conversation with a single test
query by design, and randomly sample 50 test
queries per conversation from LoCoMo (500 total).
All other benchmarks are evaluated in full. For
retrieval-only methods that require no LLM calls,
we report full retrieval accuracy results on all in-
stances of LongMemEval andLoCoMo (i.e., without
the sampling described above) in Appendix A.6.
Benchmark # C # Q Session Turn Token
LoCoMo 10 1,986 27 588 17k
LongMemEval 500 500 48 498 103k
Long-MT-Bench+ 11 288 5 130 19k
SCM4LLMs 10 53 1 128 23k
Table 1: Statistics of the four benchmarks. # C and # Q
denote the number of conversations and test queries, re-
spectively, as provided in the original datasets. Session,
Turn, and Token are averaged per conversation. We use
100 conversations from LongMemEval (# C=100/500,
# Q=100/500) and randomly sample 50 test queries per
conversation from LoCoMo (# C=10/10, # Q=500/1986).
4.2 Baselines and other methods
We compare D-ACR against seven other methods
across three categories:Non-retrieval,Retrieval
baselines,Memory construction methods.
•No Contextruns without any dialogue history,
serving as a lower-bound reference.
•Full Contextprepends the entire dialogue his-
tory to the input without retrieval.
•BM25(Robertson and Zaragoza, 2009) per-
forms sparse lexical retrieval over dialogue
history, selecting the top-kunits.
•Contriever(Izacard et al., 2022) performs
dense retrieval over dialogue history using
bi-encoder, selecting the top-kunits.
•SCM (Wang et al., 2025) compresses dialogue
history into concise summaries for dense re-
trieval, using an agentic framework where the
AI assistant controls when retrieval is invoked.
•SeCom (Pan et al., 2025) partitions dialogue
history into topical segments offline and per-
forms dense retrieval at the segment level after
lightweight input compression.
•MemoChat (Lu et al., 2023) organizes dialogue
history into structured memos via segmenta-
tion and summarization, then uses LLM to
select relevant memos at query time.
Table 2 summarizes the retrieval units used by each
method. Since D-ACR, SCM, and SeCom include
a bi-encoder retriever component, we experiment
For instance, even with the sampling described above, pro-
ducing the GPT-5.4 block in Table 7 cost about $500.with multiple retrievers, including variants of Con-
triever (Izacard et al., 2022) and BGE (Chen et al.,
2024), and select ..................................facebook/contriever-msmarco
across all methods (Appendix A.5). Further experi-
mental details of each method are in Appendix A.3.
Method Retrieval Unit Construction
BM25 Turn-pair, Session —
Contriever Turn-pair, Session —
SCM Per-turn-pair summary Offline
SeCom Segment Offline
MemoChat Per-segment summary Offline
D-ACR Segment On-demand
Table 2: Retrieval unit used by each method, and how
each unit is constructed. Turn-pair and session are native
units of the dialogue and require no construction (—).
ForSCM,SeCom , and MemoChat , units are constructed
offline prior to the query; D-ACR constructs segments
on-demand at query time (Appendix A.7.1).
Note that all compared methods including ours are
training-free, relying on off-the-shelf retrievers and
LLMs. They differ instead in their strategy for
constructing and retrieving memory units, via na-
tive dialogue units (turn, session), summarization,
segmentation, or hybrid approaches.
4.3 Conversational AI Assistants
We evaluate methods across AI assistants (LLMs)
spanning both proprietary and open-source models.
D-ACR and retrieval baselines operate indepen-
dently of the underlying LLMs, as they require
no offline memory construction. In contrast, other
methods ( SCM,SeCom ,MemoChat ) rely on LLMs
during memory construction, making their perfor-
mance sensitive to the choice of model. Table 3
summarizes the per-million-token input and output
costs for all proprietary APIs used as AI assistants.
Model Provider ReleasedContext
LimitInput
PriceOutput
Price
GPT 5.4 OpenAI 2026-03 1M $ 2.50 $ 15.00
Claude Sonnet 4.6 Anthropic 2026-02 1M $ 3.00 $ 15.00
Table 3: Release date, context limit, and per-million-
token pricing for the proprietary APIs used as AI assis-
tants at the time of writing.
For open-source models, we include two long-
context models capable of ingesting the full di-
alogue histories in our benchmarks, enabling
a fair comparison againstFull Contextbase-
lines: .....................................Qwen3-30B-A3B-Instruct-2507 (Qwen,
2025) and .................Llama-3.3-70B (Meta, 2024), support-
ing input context windows of 262K and 128K to-
kens, respectively. Appendix A.1 discusses the
trend in input context limits and its implications.

Method H@1 H@3 H@5 H R@1 R@3 R@5 R P@1 P@3 P@5 P N@1 N@3 N@5 NLoCoMoBM25(T) 0.27 0.44 0.51 0.57 0.25 0.40 0.46 0.51 0.27 0.15 0.11 0.06 2 6 10 20
BM25(S) 0.51 0.71 0.80 0.89 0.46 0.64 0.72 0.81 0.51 0.25 0.18 0.11 23 70 116 233
Contriever(T) 0.38 0.62 0.71 0.79 0.33 0.56 0.64 0.72 0.38 0.23 0.16 0.09 2 6 10 20
Contriever(S) 0.42 0.63 0.71 0.84 0.37 0.56 0.64 0.78 0.42 0.23 0.16 0.10 22 65 109 217
SCM 0.36 0.59 0.68 0.77 0.31 0.50 0.59 0.68 0.36 0.21 0.15 0.09 2 6 10 20
SeCom 0.43 0.65 0.73 0.84 0.37 0.57 0.66 0.78 0.43 0.23 0.17 0.10 17 51 85 173
MemoChat 0.65 0.75 0.76 0.76 0.570.67 0.69 0.69 0.65 0.64 0.64 0.64 23 32 35 37
D-ACR 0.520.81 0.90 0.96 0.470.74 0.82 0.92 0.52 0.30 0.20 0.10 24 51 70 112LongMemEvalBM25(T) 0.51 0.68 0.77 0.83 0.44 0.58 0.66 0.73 0.51 0.24 0.17 0.10 2 6 10 20
BM25(S) 0.70 0.84 0.91 0.96 0.59 0.76 0.83 0.89 0.70 0.36 0.25 0.14 12 35 58 115
Contriever(T) 0.63 0.85 0.94 0.98 0.53 0.73 0.83 0.92 0.63 0.32 0.24 0.15 2 6 10 20
Contriever(S) 0.68 0.89 0.91 0.97 0.50 0.84 0.90 0.96 0.68 0.45 0.31 0.16 12 34 56 111
SCM 0.61 0.81 0.90 0.97 0.49 0.68 0.81 0.91 0.61 0.32 0.24 0.15 2 6 10 20
SeCom 0.60 0.80 0.84 0.91 0.45 0.75 0.83 0.90 0.60 0.40 0.28 0.15 11 32 52 103
MemoChat 0.69 0.71 0.71 0.71 0.55 0.63 0.64 0.64 0.690.68 0.68 0.68 9 12 13 13
D-ACR 0.85 0.98 0.99 0.99 0.68 0.93 0.98 0.99 0.85 0.47 0.31 0.26 22 51 69 81
Table 4: Evaluation of retrieval accuracy on LoCoMo andLongMemEval . We report Hit@k (H@k), Recall@k (R@k),
and Precision@k (P@k) for k= 1,3,5 , along with metrics computed over the full set of retrieved results by each
method (denoted as H, R, P). For D-ACR and MemoChat , which dynamically determine how many results to retrieve,
this is the number of results the method itself returns, whereas forBM25,Contriever, SCM, and SeCom , the top- k
is fixed to 10. N@k denotes the average number of dialogue turns covered by the results each method retrieves,
included to account for differences in retrieval unit granularity (turn-pair, session, or segment) across methods. For
comparable accuracy, a lower N@k ( ↓) is preferable. (T) and (S) denote turn-pair-level and session-level retrieval
units, respectively. All methods requiring LLM-based memory construction (summarization, segmentation and
selection) use GPT 5.4. The best score per benchmark isboldedand the second-best is underlined .
4.4 Evaluation Metrics
We evaluate methods along two axes: Retrieval
Accuracy and Answer Quality. Retrieval Accuracy
measures whether the relevant evidence context is
retrieved, while Answer Quality measures whether
the retrieved context leads to a correct response.
Retrieval Accuracy LoCoMo andLongMemEval
provide ground-truth annotations of which turns
are evidences to each test question, enabling direct
retrieval evaluation. We report Hit, Recall, and
Precision, averaged over test queries:
•Hit@kindicates whether any gold context
appears in the top-kresults.
•Recall@kis the proportion of gold contexts
covered by the top-kresults.
•Precision@kis the proportion of top- kresults
that include gold context.
Answer QualityWe adopt an LLM-as-a-judge
approach (Zheng et al., 2023), where a judge model
assigns a score from 0 to 1 based on how well the
model response answers the user question. Here,
the model response is generated by an AI assis-
tant conditioned on the retrieved dialogue context.
We use GPT-5.5 as the judge model. The judge
is provided with the user question, the model re-
sponse, and the benchmark gold response as a ref-
erence (Appendix A.2). The gold response is used
as a reference, allowing semantically equivalent
responses with different wording to receive high
scores. Because the response is generated from the
retrieved dialogue context, this metric also servesas an indirect proxy for retrieval effectiveness on
benchmarks without retrieval annotations.3For
LoCoMo andLongMemEval , which contain short fac-
tual gold responses, we additionally report Exact
Match (EM), which is 1 if the lowercased gold
answer is a substring of the lowercased model re-
sponse and 0 otherwise. EM is omitted for other
benchmarks due to their verbose gold responses.
4.5 Result
4.5.1 Retrieval Accuracy
Table 4 compares retrieval accuracy of all the meth-
ods on LoCoMo andLongMemEval . D-ACR consis-
tently achieves strong performance. Importantly,
when allowed to determine its own retrieval scope,
D-ACR recovers nearly all of the relevant context,
achieving the highest H (Hit) among all methods
(H=96% on LoCoMo and H=99% on LongMemEval ).
At the same time, it retrieves fewer turns than other
high-performing methods. On LoCoMo , D-ACR re-
trieves 112 turns on average, compared to 173 turns
forSeCom and 233 and 217 turns for session-level
retrieval (S) using BM25 and Contriever, respec-
tively. These results suggest that D-ACR captures
the necessary dialogue context both accurately and
efficiently, as Figure 3 shows more clearly.
Among the retrieval baselines, session-level re-
trieval (S) outperforms its turn-pair-level counter-
3To check judge reliability, we re-score Long-MT-Bench+ and
SCM4LLMs , which lack retrieval labels, with Claude Sonnet 5
as a second judge. Its scores correlate strongly with those of
GPT-5.5 (Pearsonr=0.911,p<0.001; Appendix A.2.1).

part (T) in most Hit and Recall metrics, since ses-
sions inherently cover more surrounding context.
However, a session is a noisy unit that retrieves far
more turns than necessary, motivating the need for
a memory construction method that draws tighter
boundaries around relevant context. Retrieval per-
formance, however, is highly sensitive to how that
memory is constructed and each choice introduces
its own trade-off. SCM compresses at the finest
level, summarizing each turn-pair; this trailsCon-
triever(T) across all metrics, showing that fine-
grained summarization loses detail the retriever
needs. SeCom applies only shallow compression on
top of offline segments, but because those bound-
aries are fixed independent of any query, they can
just as easily split relevant context apart as cap-
ture it. D-ACR draws boundaries at query time
instead, avoiding this mismatch entirely. MemoChat
compresses furthest, replacing each segment with
a summary. When these summaries lose specific
details, retrieval can no longer ground the query
in any segment, falling back toNOTO(none of
the above) in over 20% of LongMemEval queries.
This fragility is also backbone-dependent (Table
7), e.g., substituting other models for GPT-5.4 de-
grades results on both benchmarks, suggesting that
the summarization style of the underlying model
governs how much detail survives for retrieval.
In addition, Table 5 shows the granularity of
segmentation-based methods. MemoChat produces
segments averaging 22.2 turns on LoCoMo and 10.3
turns on LongMemEval , while SeCom similarly de-
creases from 16.6 to 10.3 turns. This suggests that
segment boundaries are largely determined by the
structural properties of the dialogue itself, before
the query is known. In contrast, D-ACR identifies
segments at retrieval time, allowing boundaries to
adapt to the current query.
LoCoMo LongMemEval
TpS. RS. TpS. RS.
MemoChat 22.2 1.6 10.3 1.3
SeCom 16.6 10.0 10.3 10.0
D-ACR 8.9 12.6 12.0 6.8
Table 5: Comparison of segment-level approaches in
terms of average Turns per Segment (TpS.) and Re-
trieved Segments (RS.) on LoCoMo andLongMemEval .
TpS. reflects segmentation granularity; RS. indicates the
number of segments retrieved per query (automatic for
MemoChatand D-ACR; fixed forSeComas 10).
In addition, the table provides insight into how
MemoChat favors precision in retrieval. MemoChatretrieves only about one or two memories per query
(RS.) during its memo selection stage. In contrast,
D-ACR retrieves as many spans as warranted by the
relevance signal. Due to the design of KADANE-
DIAL, segments with sustained relevance are natu-
rally preferred over isolated relevance peaks, result-
ing in relatively large top-1 span: N@1 of 22–24
turns despite an average retrieved segment size of
only 9–12 turns (TpS.). On top of the top-1 span,
smaller additional spans are identified whenever
they have cumulative gains, allowing potentially
relevant context to be retained. Together, these
design choices preserve supporting evidence, con-
tributing to D-ACR’s strong retrieval performance
on dialogue (Appendix A.7). This flexibility does
not come at the cost of careful tuning. Because rel-
evance scores are z-score normalized, τandθoper-
ate on a standardized scale that transfers across di-
alogues (Algorithm 1), and recall stays high across
a broad region (Figure 2).
Figure 2: Ablation of hyperparameters τandθ. Bubble
color encodes Recall (darker = higher recall) and bubble
size encodes N (larger = more turns retrieved). Darker
and smaller bubbles indicate more efficient retrieval. We
useτ=0.6 andθ=1.0 for all benchmarks.
Retrieval EfficiencyFigure 3 plots Recall@k
against the average retrieved context size N@k for
k=1,3,5,full (or 10) . A curve closer to the top-
left recovers more evidence per top-k. On LoCoMo ,
D-ACR reaches Recall@3 of 0.74 with 51 turns,
the same context in which SeCom reaches 0.57, and
Recall@5 of 0.82 with 70 turns, whereas session-
level methods and SeCom reach at most 0.72 with
85–116 turns. On LongMemEval , it reaches Re-
call@5 of 0.98 with 69 turns versus at most 0.90

with 52–58. This suggests that D-ACR retrieves
relevant spans more efficiently than other high-
performing session- and segment-level methods
by drawing tighter boundaries around the evidence,
reaching higher recall with fewer turns overall.
101
102 0.20.40.60.81.0Recall@k
LoCoMo
k=1k=3k=5full
101
102
N@k (log scale)0.20.40.60.81.0Recall@k
LongMemEval
k=1k=3k=5fullBM25 (T)
BM25 (S)Contriever (T)
Contriever (S)SCM
SeComMemoChat
D-ACR
Figure 3: Recall@k vs. N@k on LoCoMo and
LongMemEval . Each line traces one method across
k=1,3,5,full (or 10) . A curve closer to the top-left is
more efficient, recovering more gold evidence per top-k.
D-ACR reaches the highest recall on both benchmarks
with fewer turns than session/segment-level methods.
Comparison with static expansion.Since
KADANEDIALhas no explicit budget, its gains
could stem from retrieving more context rather
than from adaptive boundaries. We therefore
compare against two fixed-width alternatives built
on the same Contriever scores as D-ACR.Top-
k+Neighborwidens each of the top-10 turn-pairs
byKturn-pairs on both sides, merging over-
laps in chronological order.Sliding Windowruns
KADANEDIALon the same normalized scores with
every span fixed to Wturn-pairs, isolating adaptive
from fixed width. Table 6 shows that on LoCoMo ,
D-ACR attains higher Hit and Recall than Top-
k+Neighbor at every K, even at K=4 , which re-
trieves more turns (125 vs. 112). On LongMemEval ,
K≥2 nearly matches D-ACR (e.g., 0.99 Hit and
0.97 Recall at K=2 ) with fewer turns (57 vs. 81),LoCoMo LongMemEval
Method Setting N H R N H R
D-ACR – 112 0.96 0.92 81 0.99 0.99
Top-k+Nbr.K=1 50 0.90 0.84 41 0.98 0.95
K=2 76 0.91 0.86 57 0.99 0.97
K=3 102 0.92 0.87 73 0.99 0.98
K=4 125 0.93 0.88 88 0.99 0.98
SlidingW=10 87 0.78 0.72 75 0.98 0.94
W=15 77 0.70 0.64 79 0.96 0.91
W=20 64 0.55 0.49 77 0.90 0.81
Table 6: Retrieval comparison with fixed-width context
expansion. N: retrieved turns, H: Hit, R: Recall. Top-
k+Nbr. (Neighbor) widens the top-10 results by Kturn-
pairs on each side and merges overlaps. Sliding runs
KADANEDIALwith span width fixed toWturn-pairs.
so the benefit of adaptive boundaries is modest
there, consistent with the high Hit of Contriever
(T) alone (0.98). Sliding Window is sensitive to
width ( LoCoMo Hit falls from 0.78 to 0.55 as W
grows from 10 to 20), suggesting that span width is
better adapted to each query than fixed in advance.
4.5.2 Answer Quality
Table 7 shows that D-ACR consistently translates
its retrieval advantage into downstream answer
quality, and this pattern largely tracks retrieval hit
(H), reinforcing that answer quality is bottlenecked
by whether the necessary context is retrieved in the
first place. D-ACR achieves the best or second-
best score on LoCoMo andLongMemEval in nearly
every case, while retrieving fewer turns (N) than
other strong methods (BM25(S),Contriever(S),
SeCom ). This is especially notable on LoCoMo , a
harder retrieval setting than LongMemEval , where
even turn-level retrieval attains near-ceiling H:Con-
triever(T) reaches H=0.98 on LongMemEval but
only H=0.79 on LoCoMo , and its answer quality
drops accordingly (0.815 versus 0.716). D-ACR, in
contrast, sustains high H on LoCoMo (0.96) and its
answer quality remains strong on both benchmarks
(0.817 and 0.850, respectively). Figure 4 visualizes
this trade-off across four backbone LLMs: D-ACR
sits near the upper-right corner of each panel with
shorter crosshairs than backbone-coupled methods
(SCM,SeCom ,MemoChat ), indicating competitive
performance at a fraction of the retrieval size.
Furthermore, methods whose memory construc-
tion is coupled to the backbone LLM ( SCM,SeCom ,
MemoChat ) show substantially more backbone-
dependent variance in performance. This coupling
also exposes a shared vulnerability to loss of de-

LoCoMo LongMemEvalLong
MT-Bench+SCM4LLMs
Method N H R EM Judge N H R EM Judge N Judge N JudgeGPT 5.4No Context 0 0.00 0.00 0.043 0.163 0 0.00 0.00 0.000 0.065 0 0.411 0 0.438
Full Context 588 1.00 1.00 0.301 0.827 494 1.00 1.00 0.620 0.805 130 0.877 128 0.704
BM25(T) 20 0.57 0.51 0.231 0.563 20 0.83 0.73 0.540 0.670 20 0.830 20 0.706
BM25(S) 233 0.89 0.81 0.312 0.764 115 0.96 0.89 0.570 0.735 — — — —
Contriever(T) 20 0.79 0.72 0.284 0.716 20 0.98 0.92 0.670 0.815 20 0.890 20 0.800
Contriever(S) 217 0.84 0.78 0.280 0.721 111 0.97 0.96 0.640 0.820 — — — —
SCM 20 0.77 0.68 0.181 0.552 20 0.97 0.91 0.480 0.620 20 0.795 20 0.779
SeCom 173 0.84 0.78 0.281 0.742 103 0.91 0.90 0.620 0.840 62 0.900 114 0.730
MemoChat 37 0.76 0.69 0.263 0.671 13 0.71 0.64 0.430 0.570 7 0.876 15 0.776
MemoChat†37 0.76 0.69 0.133 0.416 13 0.71 0.64 0.090 0.160 7 0.582 15 0.617
D-ACR 112 0.96 0.92 0.313 0.817 81 0.99 0.99 0.690 0.850 16 0.885 22 0.833Claude Sonnet 4.6No Context 0 0.00 0.00 0.005 0.001 0 0.00 0.00 0.000 0.020 0 0.211 0 0.442
Full Context 588 1.00 1.00 0.342 0.809 494 1.00 1.00 0.610 0.810 130 0.869 128 0.736
BM25(T) 20 0.57 0.51 0.211 0.535 20 0.83 0.73 0.540 0.655 20 0.774 20 0.821
BM25(S) 233 0.89 0.81 0.311 0.733 115 0.96 0.89 0.600 0.805 — — — —
Contriever(T) 20 0.79 0.72 0.299 0.703 20 0.98 0.92 0.700 0.825 20 0.847 20 0.787
Contriever(S) 217 0.84 0.78 0.273 0.714 111 0.97 0.96 0.640 0.825 — — — —
SCM 20 0.75 0.67 0.191 0.515 20 0.97 0.92 0.610 0.740 20 0.721 20 0.745
SeCom 92 0.86 0.81 0.316 0.745 105 0.96 0.95 0.610 0.820 62 0.865 84 0.802
MemoChat 26 0.60 0.53 0.212 0.545 15 0.65 0.52 0.410 0.530 8 0.632 10 0.670
MemoChat†26 0.60 0.53 0.110 0.281 15 0.65 0.52 0.140 0.200 8 0.366 10 0.540
D-ACR 112 0.96 0.92 0.343 0.816 81 0.99 0.99 0.6800.830 16 0.849 22 0.802Qwen3 30BNo Context 0 0.00 0.00 0.026 0.207 0 0.00 0.00 0.020 0.060 0 0.444 0 0.472
Full Context 588 1.00 1.00 0.306 0.700 494 1.00 1.00 0.480 0.610 130 0.839 128 0.698
BM25(T) 20 0.57 0.51 0.217 0.494 20 0.83 0.73 0.540 0.660 20 0.762 20 0.708
BM25(S) 233 0.89 0.81 0.283 0.656 115 0.96 0.89 0.600 0.705 — — — —
Contriever(T) 20 0.79 0.72 0.276 0.616 20 0.98 0.92 0.660 0.780 20 0.823 20 0.717
Contriever(S) 217 0.84 0.78 0.250 0.649 111 0.97 0.96 0.640 0.725 — — — —
SCM 20 0.61 0.52 0.135 0.425 20 0.95 0.90 0.390 0.565 20 0.715 20 0.745
SeCom 194 0.81 0.74 0.240 0.638 41 0.45 0.38 0.250 0.350 47 0.835 51 0.717
MemoChat 87 0.46 0.39 0.141 0.396 13 0.34 0.29 0.273 0.344 8 0.721 15 0.727
MemoChat†87 0.46 0.39 0.061 0.235 13 0.34 0.29 0.039 0.084 8 0.542 15 0.671
D-ACR 112 0.96 0.92 0.312 0.716 81 0.99 0.99 0.650 0.710 16 0.832 22 0.774Llama 3.3 70BNo Context 0 0.00 0.00 0.031 0.172 0 0.00 0.00 0.030 0.055 0 0.382 0 0.491
Full Context 588 1.00 1.00 0.286 0.704 494 1.00 1.00 0.400 0.530 130 0.738 128 0.755
BM25(T) 20 0.57 0.51 0.240 0.533 20 0.83 0.73 0.605 0.690 20 0.714 20 0.745
BM25(S) 233 0.89 0.81 0.296 0.679 115 0.96 0.89 0.580 0.720 — — — —
Contriever(T) 20 0.79 0.72 0.297 0.692 20 0.98 0.92 0.670 0.780 20 0.806 20 0.774
Contriever(S) 217 0.84 0.78 0.260 0.661 111 0.97 0.96 0.580 0.695 — — — —
SCM 20 0.69 0.60 0.191 0.503 20 0.96 0.90 0.570 0.670 20 0.703 20 0.698
SeCom 167 0.83 0.75 0.268 0.677 84 0.66 0.57 0.370 0.510 64 0.750 97 0.736
MemoChat 94 0.26 0.21 0.090 0.234 134 0.19 0.15 0.078 0.117 13 0.523 21 0.642
MemoChat†94 0.26 0.21 0.015 0.050 134 0.19 0.15 0.013 0.078 13 0.274 21 0.491
D-ACR 112 0.96 0.92 0.315 0.752 81 0.99 0.99 0.670 0.805 16 0.806 22 0.783
Table 7: Evaluation across four LLMs and four benchmarks. For each method, we report the retrieved context sizeN
(shaded ), hitH, and recallRas upstream retrieval statistics, and exact matchEMand LLM-judge score (Judge) as
the downstream answer-quality metrics; Long-MT-Bench+ andSCM4LLMs report onlyNandJudge, as ground-truth
retrieval turns are not annotated.No ContextandFull Contextgive the lower- and upper-bound references for each
benchmark. (T) and (S) denote turn- and session-level retrieval granularity forBM25andContriever; session-level
results (S) are omitted for Long-MT-Bench+ andSCM4LLMs since each dialogue contains only 5 and 1 session(s),
respectively, making session-level retrieval not applicable. SinceBM25,Contriever, and D-ACR retrieve over the
dialogue independently of the backbone LLM, theirN,H, andRare identical across backbones; the remaining
methods construct their memory with the backbone LLM, so their retrieval statistics vary by backbone.†denotes the
variant of MemoChat that passes only the memo ( ≈segment summary) to the LLM, without the reconstructed raw
turns underlying it that the standard MemoChat provides. The best score isboldedand the second-best is underlined .
Paired t-tests on the judge scores (Appendix A.4) show that D-ACR scores higher than the compared method in
132 of 144 comparisons (4 backbones ×36 method–benchmark pairs), 102 of them significant ( p<0.05 ); none of
the remaining 12 cases where it scores lower or ties is significant.
tail. Since summarization and segmentation are
both performed by the backbone LLM, how much
detail is retained and where segment boundariesfall vary by backbone, making retrieval success and
answer quality dependent on choices the method
itself does not control. MemoChat†makes this fail-

0.2 0.4 0.6 0.8 1.0
Retrieval Hit (H)0.00.20.40.60.81.0Answer qualityLoCoMo
No Ctx.Full Ctx.
0.2 0.4 0.6 0.8 1.0
Retrieval Hit (H)LongMemEval
No Ctx.Full Ctx.Long
MT-Bench+
No Ctx.Full Ctx.SCM4LLMs
No Ctx.Full Ctx.
BM25 (T) BM25 (S) Contriever (T) Contriever (S) SCM SeCom MemoChat MemoChat
 D-ACRFigure 4: Answer quality vs. retrieval effectiveness across four LLMs (GPT-5.4, Claude Sonnet 4.6, Qwen3-30B,
Llama-3.3-70B) on four benchmarks. For LoCoMo andLongMemEval (left two panels), the x-axis shows retrieval hit
(H); Long-MT-Bench+ andSCM4LLMs (right two panels) lack ground-truth retrieval annotations and thus have no
comparable hit-rate metric, so methods are shown without a meaningful x-position. For each method, the horizontal
and vertical extents of the cross mark the min–max range across the four backbones, and the circle marks the mean
of the four backbones; circle area is proportional to the mean retrieved context size N. A method that is both accurate
and stable across backbones therefore appears as a small circle near the upper-right corner with short crosshairs,
while a long crosshair indicates that the method’s retrieval or answer quality is sensitive to the choice of backbone
LLM. Dashed lines denote theNo ContextandFull Contextreferences, averaged across the four backbones.
ure explicit by ablation: passing only the segment
summary, without the raw turns it was built from,
collapses answer quality precisely, showing the
risk of committing to a summary-based memory
for detail-sensitive questions.
D-ACR sidesteps this trade-off as it identifies
query-conditioned segments over dialogue turns
at query time, without any offline construction
pipeline and without coupling retrieval to the back-
bone LLM, preserving the same fine-grained detail
and stable performance regardless of which LLM is
used. Notably, retrieval can outperformFull Con-
text. Since our backbones ingest the entire history,
Full Contextbounds the evidence available (H and
R are 1.00 by construction), not the quality of its
answer. D-ACR nonetheless matches or exceeds it
in 13 of the 16 settings (four benchmarks ×four
backbones) while supplying only 12–19% of the
turns. More context is not more usable evidence.
5 Analysis
Unlike offline segmentation and session-level re-
trieval, D-ACR adapts its segment boundaries to
the current query rather than fixing them at index-
ing time. This helps in two complementary ways,
widening or narrowing the retrieved span as the
query demands (Appendix A.8).
Cross-boundary merging (A.8.1).Fixed offline
boundaries can split evidence that belongs to a sin-
gle query. For the LoCoMo query“When did Caro-
line go to a pride parade?”evidence spans three
SeCom segments [turn-pair 69–108]; SeCom ’s top-
ranked segment misses some evidence, as offline
boundaries split pride-parade utterances into sev-eral separate units. In contrast, D-ACR detects sus-
tained relevance across the boundaries and returns
a top-1 segment [75–114] covering all evidence
turns. Similarly, in LongMemEval , evidence for
total bike-related expensesplit across two consecu-
tive sessions ($40 lights in Session 9; $120 helmet
in Session 10) is merged into one span [50–61].
Fine-grained sub-span selection (A.8.2).Of-
fline segments that bundle multiple topics force
retrieval to return irrelevant content. In LoCoMo ,
SeCom segment 4 mixes a grandmother story [30–
34] with a counseling discussion [35–40]. D-ACR
returns span [24–34] for a grandma query and
span [35–40] for a counseling query, two non-
overlapping sub-spans from the same offline seg-
ment. In LongMemEval , a session opening with
Australian stock discussion before pivoting to NFL
statistics: D-ACR returns only span [190–196]
(NFL), discarding the unrelated opening pairs.
6 Conclusion
We presented D-ACR, a query-conditioned re-
trieval method for long-term conversational mem-
ory that identifies dialogue segments on-demand.
Across four benchmarks, D-ACR consistently re-
covers more relevant context with fewer retrieved
turns than other strong offline methods, and this
retrieval advantage carries over to downstream an-
swer quality, which remains strong across all four
backbone LLMs. By decoupling retrieval from the
LLM and from fixed offline boundaries, D-ACR of-
fers a simple, model-agnostic path toward scalable
long-term conversational memory. Code is released
athttps://github.com/emorynlp/DyCP.

Limitations
Scope of evaluationOur evaluation is limited to
English-language, text-only conversation. Real-
world deployments of long-term conversational
memory may involve multilingual dialogue or mul-
timodal content (e.g., images or documents shared
during conversation) that is not well represented
in our experiments. In addition, KADANEDIAL
always returns at least the top-1 span, so D-ACR
cannot decide that the history contains no relevant
evidence. LongMemEval includes abstention ques-
tions, but they have no evidence turns and are there-
fore excluded from retrieval evaluation, so we do
not study this case. Extending D-ACR to these
settings is left to future work.
Retriever dependenceD-ACR relies on a bi-
encoder to score the relevance of past dialogue
turns to the current query. Consequently, its re-
trieval quality is inherently bounded by the en-
coder’s ability to capture query-context relevance.
While our retriever comparison shows consistent
relative gains across four widely-used off-the-shelf
bi-encoders (Appendix A.5), we did not explore
domain- or dataset-specific fine-tuning of the en-
coder. Dialogue distributions that differ substan-
tially from those in our benchmarks may benefit
from a model fine-tuned on in-domain data.
Storage and scalingAlthough D-ACR removes
the need for offline memory construction, it still
requires the dialogue history to be embedded and
indexed in advance, in addition to the raw dialogue
text that is typically already stored. For conversa-
tions spanning months or years, this embedding in-
dex grows with history length, and while no LLM
calls are needed to produce it, retrieving over a
large-scale index efficiently becomes its own sys-
tems challenge. As with any embedding-based
retrieval system, this challenge could in principle
be mitigated using standard techniques from effi-
cient vector storage and retrieval systems, but we
do not extensively explore such large-scale index-
ing strategies in this work; integrating D-ACR with
this infrastructure is an important direction for de-
ployment at scale.
Hyperparameter tuningD-ACR introduces two
hyperparameters, the gain threshold τand the stop-
ping threshold θ, which control how KADANEDIAL
identifies and terminates span selection. We fix a
single configuration across all four benchmarksand validate this choice with a grid ablation (Fig-
ure 2), which reveals a broad region of stable recall
around the default rather than a narrow optimum.
We did not, however, tune these thresholds per
dataset, and the ablation covers only the two bench-
marks that provide retrieval annotations. Whether
the same configuration remains near-optimal for
dialogue distributions substantially different from
those studied here, other languages, domains, or
session granularities, is therefore untested. Adapt-
ing the thresholds per domain, or deriving them
from the observed score distribution rather than
fixing them as constants, could yield further gains
and is left to future work.
Use of AI Assistants
We used AI assistants for language editing and
polishing of the text.
References
Anthropic. 2024. The claude 3 model family: Opus,
sonnet, haiku. Technical report, Anthropic.
Jon Bentley. 1984. Programming pearls: algorithm
design techniques.Commun. ACM, 27(9):865–873.
Jianlyu Chen, Shitao Xiao, Peitian Zhang, Kun
Luo, Defu Lian, and Zheng Liu. 2024. M3-
embedding: Multi-linguality, multi-functionality,
multi-granularity text embeddings through self-
knowledge distillation. InFindings of the Asso-
ciation for Computational Linguistics: ACL 2024,
pages 2318–2335, Bangkok, Thailand. Association
for Computational Linguistics.
Barbara J. Grosz and Candace L. Sidner. 1986. At-
tention, intentions, and the structure of discourse.
Computational Linguistics, 12(3):175–204.
Gautier Izacard, Mathilde Caron, Lucas Hosseini, Sebas-
tian Riedel, Piotr Bojanowski, Armand Joulin, and
Edouard Grave. 2022. Unsupervised dense informa-
tion retrieval with contrastive learning.Transactions
on Machine Learning Research.
Yibin Lei, Liang Ding, Yu Cao, Changtong Zan, An-
drew Yates, and Dacheng Tao. 2023. Unsupervised
dense retrieval with relevance-aware contrastive pre-
training. InFindings of the Association for Computa-
tional Linguistics: ACL 2023, pages 10932–10940,
Toronto, Canada. Association for Computational Lin-
guistics.
Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio
Petroni, Vladimir Karpukhin, Naman Goyal, Hein-
rich Küttler, Mike Lewis, Wen-tau Yih, Tim Rock-
täschel, Sebastian Riedel, and Douwe Kiela. 2020.

Retrieval-augmented generation for knowledge-
intensive nlp tasks. InProceedings of the 34th Inter-
national Conference on Neural Information Process-
ing Systems, NIPS ’20, Red Hook, NY , USA. Curran
Associates Inc.
Junru Lu, Siyu An, Mingbao Lin, Gabriele Pergola,
Yulan He, Di Yin, Xing Sun, and Yunsheng Wu. 2023.
Memochat: Tuning llms to use memos for consistent
long-range open-domain conversation.
Adyasha Maharana, Dong-Ho Lee, Sergey Tulyakov,
Mohit Bansal, Francesco Barbieri, and Yuwei Fang.
2024. Evaluating very long-term conversational
memory of LLM agents. InProceedings of the 62nd
Annual Meeting of the Association for Computational
Linguistics (Volume 1: Long Papers), pages 13851–
13870.
Meta. 2024. The llama 3 herd of models.Preprint,
arXiv:2407.21783.
OpenAI. 2024. Gpt-4 technical report.Preprint,
arXiv:2303.08774.
Zhuoshi Pan, Qianhui Wu, Huiqiang Jiang, Xufang Luo,
Hao Cheng, Dongsheng Li, Yuqing Yang, Chin-Yew
Lin, H. Vicky Zhao, Lili Qiu, and Jianfeng Gao.
2025. Secom: On memory construction and retrieval
for personalized conversational agents. InThe Thir-
teenth International Conference on Learning Repre-
sentations.
Zhuoshi Pan, Qianhui Wu, Huiqiang Jiang, Menglin Xia,
Xufang Luo, Jue Zhang, Qingwei Lin, Victor Rühle,
Yuqing Yang, Chin-Yew Lin, H. Vicky Zhao, Lili Qiu,
and Dongmei Zhang. 2024. LLMLingua-2: Data dis-
tillation for efficient and faithful task-agnostic prompt
compression. InFindings of the Association for Com-
putational Linguistics: ACL 2024, pages 963–981,
Bangkok, Thailand. Association for Computational
Linguistics.
Sejun Park, Yoonah Park, Jongwon Lim, and Yohan Jo.
2026. Learning to retrieve user history and generate
user profiles for personalized persuasiveness predic-
tion. InFindings of the Association for Computa-
tional Linguistics: ACL 2026, pages 17338–17359,
San Diego, California, United States. Association for
Computational Linguistics.
Qwen. 2025. Qwen3 technical report.Preprint,
arXiv:2505.09388.
Stephen Robertson and Hugo Zaragoza. 2009. The
probabilistic relevance framework: Bm25 and be-
yond.Found. Trends Inf. Retr., 3(4):333–389.
Bing Wang, Xinnian Liang, Jian Yang, Hui Huang,
Zhenhe Wu, ShuangZhi Wu, Zejun Ma, and Zhoujun
Li. 2025. Scm: Enhancing large language model with
self-controlled memory framework. InDatabase
Systems for Advanced Applications: 30th Interna-
tional Conference, DASFAA 2025, Singapore, Singa-
pore, May 26–29, 2025, Proceedings, Part VI, page
188–203, Berlin, Heidelberg. Springer-Verlag.Kai Wang, Haoyang You, Yang Zhang, and Zhongjie
Wang. 2026. Memory-driven role-playing: Evalu-
ation and enhancement of persona knowledge uti-
lization in LLMs. InFindings of the Association
for Computational Linguistics: ACL 2026, pages
23475–23510, San Diego, California, United States.
Association for Computational Linguistics.
Di Wu, Hongwei Wang, Wenhao Yu, Yuwei Zhang,
Kai-Wei Chang, and Dong Yu. 2025. Longmemeval:
Benchmarking chat assistants on long-term interac-
tive memory. InThe Thirteenth International Con-
ference on Learning Representations.
Wujiang Xu, Zujie Liang, Kai Mei, Hang Gao, Juntao
Tan, and Yongfeng Zhang. 2025. A-mem: Agen-
tic memory for llm agents. InAdvances in Neural
Information Processing Systems.
Ruifeng Yuan, Shichao Sun, Yongqi Li, Zili Wang,
Ziqiang Cao, and Wenjie Li. 2025. Personalized
large language model assistant with evolving con-
ditional memory. InProceedings of the 31st Inter-
national Conference on Computational Linguistics,
pages 3764–3777, Abu Dhabi, UAE. Association for
Computational Linguistics.
Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Siyuan
Zhuang, Zhanghao Wu, Yonghao Zhuang, Zi Lin,
Zhuohan Li, Dacheng Li, Eric P. Xing, Hao Zhang,
Joseph E. Gonzalez, and Ion Stoica. 2023. Judging
llm-as-a-judge with mt-bench and chatbot arena. In
Proceedings of the 37th International Conference on
Neural Information Processing Systems, NIPS ’23,
Red Hook, NY , USA. Curran Associates Inc.
Wanjun Zhong, Lianghong Guo, Qiqi Gao, He Ye, and
Yanlin Wang. 2024. Memorybank: enhancing large
language models with long-term memory. InPro-
ceedings of the Thirty-Eighth AAAI Conference on
Artificial Intelligence and Thirty-Sixth Conference on
Innovative Applications of Artificial Intelligence and
Fourteenth Symposium on Educational Advances in
Artificial Intelligence, AAAI’24/IAAI’24/EAAI’24.
AAAI Press.

A Appendix
A.1 Growth of Context Windows
Modern LLMs have steadily expanded their con-
text limits over successive generations. As shown
in Figure 5, GPT models have grown from about
1K tokens in GPT-2 to 1M tokens in GPT-4.1, and
recent GPT-5 models maintain the same limit. KV
caching4further reduces the cost of reusing past
context. Still, caching months or years of accu-
mulated dialogue in full is impractical, and long
histories are not always used effectively even when
they fit. Selecting which parts of a dialogue to sup-
ply therefore remains useful in practice, which is
what we address in this work.
Figure 5: Input context limits (in tokens) of GPT APIs,
ranging from GPT-2 to GPT-4.1. Recent GPT-5 models
share the same 1M token limit.
A.2 LLM-as-a-judge
To score a final response generated by AI assistant
conditioned on the dialogue context provided, we
use an LLM judge (GPT-5.5) to assign a score from
0 to 1 based on how well the model response an-
swers the user question. The full evaluation prompt
is illustrated in Figure 6.
A.2.1 Judge reliability
Since Long-MT-Bench+ andSCM4LLMs have no re-
trieval labels, their answer quality relies solely on
the LLM judge. To assess its reliability, we re-score
the same model responses on these two benchmarks
with Claude Sonnet 5 as a second judge, using the
same prompt. The two judges’ scores are strongly
correlated (Pearson r=0.911 ,p<0.001 ;r=0.905
onLong-MT-Bench+ andr=0.935 onSCM4LLMs ).
Table 8 shows that when the primary judge assigns
0 or 1, the second judge gives the same score in
98% and 94% of cases, respectively, and almost all
disagreements are one step (0.5) away.
4KV caching (Key-Value caching) stores intermediate atten-
tion states to avoid recomputation across past turns.EVALUATIONPROMPT
Evaluate whether the Model Response accurately
answers the User Question, using the Gold Response
as a reference.
User Question:
{{ current_user_question }}
Gold Response:
{{ gold_response }}
Model Response:
{{ model_response }}
Assign one of the following scores:
•1: The Model Response is correct and fully
answers the User Question.
•0.5: The Model Response is partially correct,
but incomplete or contains minor inaccuracies.
•0: The Model Response is incorrect, does not
answer the question, or contradicts the Gold
Response.
Return your evaluation in JSON format with the fol-
lowing fields:
{
"score": 1 | 0.5 | 0,
"reason": "One-sentence explanation."
}
Figure 6: Evaluation prompt used by the LLM judge to
score the model response.
GPT-5.5 \ Claude 0 0.5 1
0 98% 2% 0%
0.5 15% 71% 14%
1 0% 6% 94%
Table 8: Agreement between the primary judge (GPT-
5.5, rows) and the second judge (Claude Sonnet 5,
columns). Each row shows the distribution of the sec-
ond judge’s scores among responses the primary judge
scored as indicated.
A.3 Experimental Details
D-ACRD-ACR dynamically identifies multiple
relevant segments given a query, without requir-
ing any dialogue preprocessing. We set the gain
threshold τto 0.6 and the stopping threshold θto
1.0 as hyperparameters of KADANEDIAL. These
values were chosen based on preliminary qualita-
tive inspection of retrieved context spans and were
found to produce stable pruning behavior. Because
the relevance scores are z-score normalized before
span selection, the thresholds operate on a stan-
dardized scale. As a result, D-ACR is not overly
sensitive to the specific numerical choices of τand
θ, and we therefore use the same configuration
across all datasets (Figure 2). Notably, D-ACR
determines the number of retrieved spans dynami-

cally per query via its algorithm, rather than relying
on a fixed top-k.
SCMWe implement SCMfollowing the original
paper (Wang et al., 2025): an LLM pre-summarizes
each turn-pair, and at query time a dense retriever
selects relevant summaries to use as context. We
retrieve the top-10 summaries for downstream an-
swer generation.
SeComWe implement SeCom following the orig-
inal paper (Pan et al., 2025): an LLM first seg-
ments the full dialogue history, and each segment
is lightly compressed using LLMLingua-2 (Pan
et al., 2024). At query time, a dense retriever se-
lects relevant compressed segments as context. We
retrieve the top-10 segments for downstream an-
swer generation.
MemoChatWe implement MemoChat following
the original paper (Lu et al., 2023): an LLM seg-
ments the dialogue history and summarizes each
segment into a structured memo, and at query time
the LLM reviews all memos and selects those
it deems relevant as context. Same as D-ACR,
the number of retrieved memos is determined by
the LLM rather than a fixed k.MemoChat pro-
vides both the selected memos and the raw dia-
logue turns from which they were generated as
context. To examine how much context is lost
through summarization, we additionally evaluate a
variant ( MemoChat†) that provides only the memos
as context, without the underlying raw turns.
For all methods requiring LLM-based dialogue seg-
mentation ( SeCom andMemoChat ), malformed or
unparsable LLM outputs were retried up to five
times. Dialogues for which segmentation still
failed after five attempts were excluded from the
evaluation of the respective method.5All exper-
iments with API-based LLMs (GPT-5.4, Claude
Sonnet 4.6) were conducted using a single NVIDIA
RTX A6000 GPU to run the retrieval models, while
experiments involving open-source LLMs (Qwen3-
30B, Llama 3.3 70B) were run locally on eight
NVIDIA RTX A6000 GPUs.
A.4 Significance Tests
Table 7 compares D-ACR with every other method
on answer quality (LLM-judge score) across four
backbones and four benchmarks. To check whether
5Number of excluded LongMemEval dialogues out of 100:
SeCom, 52 (Qwen3) and 3 (Llama);MemoChat, 23 (both).these differences are statistically reliable, we com-
pare the per-query judge scores of D-ACR against
those of each other method with a paired t-test
(144 comparisons in total: 4 backbones ×(10 + 10
+ 8 + 8) comparisons per backbone for LoCoMo ,
LongMemEval ,Long-MT-Bench+ , and SCM4LLMs ,
respectively; the latter two exclude the session-
level baselines). Table 9 summarizes the outcomes.
D-ACR outperforms the compared method in 132
of 144 cases, with 102 significant differences. The
10 cases where it scores lower and the 2 ties are all
non-significant.
D-ACR↑D-ACR↓Tied
Significant (p<0.05) 102 0 0
Not significant 30 10 2
Table 9: Paired t-test of D-ACR against every other
method, backbone, and benchmark on the LLM-judge
score (144 comparisons).
A.5 Retriever Selection
Table 10 compares retrieval performance on
LoCoMo when SCM,SeCom , and D-ACR are each
paired with four bi-encoder retrievers. Across all
three methods, facebook/contriever-msmarco
consistently achieves the best performance on
nearly every metric, outperforming its base
contriever counterpart (e.g., for D-ACR, H im-
proves from 0.957 to 0.964 and R from 0.908
to 0.916) and edging out both BGE variants as
well. Notably, the relative ordering of meth-
ods (D-ACR >SeCom>SCM ) is preserved
regardless of retriever choice, indicating that
D-ACR’s improvement stems from its query-
conditioned segmentation rather than the under-
lying retriever. Based on these results, we adopt
facebook/contriever-msmarco as the retriever
for all bi-encoder-based methods in our main exper-
iments, ensuring a fair comparison under a shared,
strong retrieval backbone.
A.6 Retrieval Accuracy on Full Benchmarks
Table 11 reports retrieval accuracy on the full
LoCoMo (1,986 queries) and LongMemEval (500
conversations) test sets, without the sampling used
for the main retrieval results in Table 4 to control
LLM API costs. BecauseBM25,Contriever, and
D-ACR require no LLM calls for memory construc-
tion or retrieval, they can be evaluated on the full
benchmarks directly; SCM,SeCom , and MemoChat
are excluded here since their offline memory con-

Method Retriever H@1 H@3 H@5 H R@1 R@3 R@5 R P@1 P@3 P@5 P
SCMfacebook/contriever 0.276 0.448 0.532 0.688 0.234 0.386 0.468 0.597 0.276 0.163 0.120 0.079
facebook/contriever-msmarco 0.356 0.586 0.678 0.772 0.310 0.504 0.593 0.683 0.356 0.212 0.154 0.093
BAAI/bge-base-en 0.322 0.489 0.601 0.706 0.278 0.428 0.528 0.619 0.322 0.179 0.135 0.083
BAAI/bge-base-en-v1.5 0.345 0.552 0.660 0.770 0.292 0.480 0.574 0.679 0.345 0.203 0.150 0.091
SeComfacebook/contriever 0.376 0.591 0.678 0.824 0.317 0.516 0.600 0.748 0.376 0.213 0.152 0.099
facebook/contriever-msmarco 0.434 0.647 0.734 0.841 0.372 0.569 0.658 0.777 0.4340.2310.169 0.103
BAAI/bge-base-en 0.402 0.599 0.714 0.808 0.327 0.522 0.638 0.745 0.402 0.220 0.167 0.100
BAAI/bge-base-en-v1.5 0.409 0.639 0.711 0.831 0.336 0.565 0.640 0.764 0.4090.2390.167 0.102
D-ACRfacebook/contriever 0.504 0.775 0.870 0.957 0.451 0.698 0.802 0.908 0.504 0.276 0.1980.103
facebook/contriever-msmarco 0.522 0.808 0.895 0.964 0.468 0.744 0.825 0.916 0.522 0.295 0.203 0.103
BAAI/bge-base-en 0.450 0.752 0.857 0.946 0.389 0.677 0.784 0.903 0.450 0.271 0.193 0.097
BAAI/bge-base-en-v1.5 0.481 0.775 0.867 0.949 0.415 0.701 0.795 0.910 0.481 0.283 0.198 0.101
Table 10: Retrieval performance on the LoCoMo benchmark for SCM,SeCom , and D-ACR, each paired with
four bi-encoder retrievers: facebook/contriever ,facebook/contriever-msmarco ,BAAI/bge-base-en , and
BAAI/bge-base-en-v1.5 . We report Hit@k (H@k), Recall@k (R@k), and Precision@k (P@k) for k= 1,3,5 ,
along with metrics computed over the full set of retrieved results (H, R, P). The best score per method isbolded.
Method H@1 H@3 H@5 H R@1 R@3 R@5 R P@1 P@3 P@5 P N@1 N@3 N@5 NLoCoMoBM25(T) 0.28 0.44 0.50 0.58 0.26 0.39 0.45 0.51 0.28 0.15 0.11 0.06 2 6 10 20
BM25(S) 0.50 0.70 0.78 0.87 0.46 0.64 0.71 0.82 0.50 0.25 0.170.10 23 70 117 233
Contriever(T) 0.41 0.64 0.71 0.80 0.35 0.57 0.64 0.73 0.41 0.23 0.160.10 2 6 10 20
Contriever(S) 0.44 0.62 0.69 0.81 0.39 0.55 0.63 0.75 0.44 0.22 0.160.10 22 65 108 215
D-ACR 0.55 0.82 0.89 0.96 0.50 0.75 0.83 0.92 0.55 0.30 0.20 0.10 24 51 70 112LongMemEvalBM25(T) 0.43 0.63 0.68 0.75 0.29 0.50 0.57 0.64 0.43 0.27 0.19 0.11 2 6 10 20
BM25(S) 0.76 0.88 0.91 0.95 0.50 0.79 0.85 0.91 0.76 0.45 0.30 0.16 11 35 59 116
Contriever(T) 0.56 0.82 0.89 0.94 0.38 0.64 0.76 0.88 0.56 0.36 0.26 0.16 2 6 10 20
Contriever(S) 0.77 0.90 0.93 0.97 0.50 0.82 0.89 0.95 0.77 0.480.32 0.17 11 34 55 109
D-ACR 0.85 0.96 0.98 0.99 0.59 0.91 0.96 0.98 0.85 0.50 0.32 0.30 22 49 65 75
Table 11: Retrieval accuracy on the full LoCoMo (1,986 queries) and LongMemEval (500 conversations) test sets,
evaluated without the query/conversation sampling used in Table 4. We report Hit@k (H@k), Recall@k (R@k),
and Precision@k (P@k) for k= 1,3,5 , along with metrics computed over the full set of retrieved results (H,
R, P), and N@k, the average number of dialogue turns covered by the top- kresults. (T) and (S) denote turn-
pair-level and session-level retrieval units, respectively. SCM,SeCom , and MemoChat are omitted, as their offline
memory construction depends on the backbone LLM. The best score per benchmark isboldedand the second-best
isunderlined . Results closely match the sampled evaluation in Table 4, confirming that the sampled subset is
representative of the full benchmark.
struction depends on the backbone LLM, which
is precisely the factor we controlled for via sam-
pling in the main results. D-ACR remains the
strongest method on both benchmarks, achieving
H=0.96 and R=0.92 on LoCoMo and H=0.99 and
R=0.98 on LongMemEval , closely matching the cor-
responding sampled results (H=0.96/R=0.92 and
H=0.99/R=0.99, respectively). This consistency
confirms that the sampled evaluation set used in
Table 4 is representative of the full benchmark, and
that D-ACR’s gains do not depend on the particular
subset of queries or conversations selected. As in
the sampled setting, D-ACR achieves these gains
while retrieving substantially fewer turns on av-
erage (N=112 on LoCoMo , N=75 on LongMemEval )
than session-levelBM25orContriever(N=233/215
onLoCoMo , N=116/109 on LongMemEval ), reaf-
firming that query-conditioned segmentation im-
proves both retrieval accuracy and context effi-
ciency at scale.A.7 Recall vs. Precision
Figure 7 breaks down retrieval recall, hit, precision,
and downstream answer quality for each method
onLoCoMo andLongMemEval . Across both bench-
marks, Recall and hit track answer quality closely:
methods with higher recall/hit consistently achieve
higher judge scores (Pearson r=0.82 andr=0.76
with answer quality, respectively, pooling both
benchmarks), while Precision shows no such re-
lationship ( r=−0.24 ). This indicates that answer
quality in long-term conversational memory is bot-
tlenecked primarily by whether the necessary evi-
dence is retrieved at all, rather than by how much
irrelevant content accompanies it. MemoChat illus-
trates this most clearly. Despite attaining by far
the highest Precision of all methods by commit-
ting to only one or two memos per query, its Re-
call and answer quality remain among the lowest,
since its aggressive selection discards evidence the
model never has a chance to use. This is not to
say precision is irrelevant, retrieving with exces-

sive noise can still dilute the context and increase
inference cost, but among the methods compared
here, under-retrieval is a substantially larger risk to
answer quality than over-retrieval.
0.40.50.60.70.80.91.0
Quality/Hit/ RecallLoCoMo
MemoChatSCM
BM25 (T) BM25 (S)
Contriever (T) Contriever (S)SeCom D-ACR0.40.50.60.70.80.91.0
Quality/Hit/ RecallLongMemEval
0.00.10.20.30.40.50.60.7
Precision
0.00.10.20.30.40.50.60.7
Precision
Recall Hit Answer quality Precision
Figure 7: Retrieval recall, Hit, Precision, and down-
stream answer quality across methods on LoCoMo and
LongMemEval . Methods are shown in a fixed order
shared across both panels. Recall, Hit, and answer qual-
ity (left axis) rise together, while Precision (right axis)
does not track this trend, reflecting the recall–precision
tradeoff in dialogue retrieval.
A.7.1 Computational Cost Analysis
As shown in Table 12, the compared methods dif-
fer in both the number of LLM calls they require
and the input scope of each call. We refer to SCM,
SeCom ,MemoChat , and D-ACR asmemory-level
methods, as they retrieve over constructed memory
units rather than native dialogue units (turn, ses-
sion), and analyze their cost by separatingoffline
construction fromonlineinference.
Offline construction cost.Offline stages incur
substantially different costs depending on how each
method scopes its input. SCMsummarizes at the
turn-pair level: each call takes a single turn-pair as
input (T ×1), repeated once per turn-pair ( n−1 calls
in total). In contrast, MemoChat andSeCom operate
over the full dialogue history at once, requiring
a single call that takes all previous turns (AT) as
input. In effect, all three require offline processing
over an input scope comparable to the full dialogue
length, whether through repeated turn-pair callsConstruct Update Online
BM25 0 0 M+Q×1
Contriever 0 0 M+Q×1
SCM T×(n−1) T×1 Q×1
M+Q×1
MemoChat AT×1 AT×1 M′+Q×1
M+Q×1
SeCom AT×1 AT×1 M+Q×1
D-ACR 0 0 M+Q×1
Table 12: LLM call requirements for each method.Con-
structdenotes the one-time memory construction over
the existing dialogue history, before any test query is
evaluated.Updatedenotes the incremental calls needed
to fold a newly completed turn into memory; these run
in the background and do not affect user-facing latency.
Onlinedenotes the per-query calls executed during in-
ference. Each call is annotated by its input scope:AT
= all previous turns,T= one turn-pair,M′= memory
candidates,M= retrieved memory or dialogue turns,Q
= test query; “ ×k” denotes the number of such calls,
andn−1 is the number of turn-pairs in the history. D-
ACR requires no LLM call outside inference, where it
matches the cheapest baselines.
or a single full-history call. D-ACR is the only
memory-level method that incurs zero LLM calls
at this stage: it constructs segments on-demand and
needs only a one-time encoder pass over the history,
which is negligible relative to a single LLM call.
Online inference cost.At inference, SeCom and
D-ACR each require a single memory-and-query
(M+Q) call per user query, matching the turn- and
session-level retrieval baselines. The other two
memory-level methods add LLM calls before gen-
eration: SCMfirst issues a control call (Q) to decide
whether retrieval is needed, while MemoChat re-
views all memo candidates (M′) to select which to
use. These extra calls sit on the critical path and
directly increase user-facing latency.
A.8 Qualitative Examples
A.8.1 Cross-Boundary Merging
§ EX1.LOCOMO(FROMCONV. # 0)
Query When did Caroline go to a pride parade
during the summer?
GoldThe week before 3 July 2023.
> SeCom It partitions the dialogue into disjoint seg-
ments, placing the pride-parade discussion across

three separate units: Segment 6 (turns 69–85), Seg-
ment 7 (turns 86–88) and Segment 8 (turns 89–108).
Segment 8 was successfully retrieved as top-1, but
earlier context, Segment-6 which contains comple-
mentary context, is missed.
> D-ACR It identifies a top-1 segment spanning
turns 75–114, which bridges the segment boundary
conditioned on the query. Because the pride-parade
topic remains coherent across this wider span, the
relevance signal is preserved end-to-end:
77“One special memory for me was this pride
parade I went ... ”
92“attended a pride event in the nearby city”
101“was at the pride parade!”
111“the parade we attended together”
§ EX2.LONGMEMEVAL(FROMCONV. # 76)
Query How much total money have I spent on
bike-related expenses since this year?
Gold$185.
> Sessions Evidence is spread across sessions
0, 9, 10, and 46. Two evidences sit in consecutive
sessions (9, 10):
Session 9, turn 53“new set of bike lights in-
stalled, which were $40”
Session 10, turn 59“bought my Bell Zephyr hel-
met for $120”
> D-ACR It successfully identifies a segment
[turns 50–61] that merges Sessions 9 and 10 into
one contiguous unit, since query relevance remains
elevated throughout, both sessions discuss bike-
related purchases.
A.8.2 Fine-Grained Sub-Span Selection
§ EX3.LOCOMO(FROMCONV. # 0)
SeCom segment 4 [turns 30–45] contains two un-
related topics: a grandmother story (turns 30–34)
and a counseling career discussion (turns 35–40).
Query What country is Caroline’s grandma from?
GoldSweden.
> SeCom It retrieves segment 4 as top-1 correctly,
but returns all 16 turn-pairs, including the unrelated
counseling content.
> D-ACR It identifies a narrower segment [turns 24–
34], covering Caroline’s family and origins discus-
sion, including the grandmother story, while ex-
cluding the counseling turns (35–40).29Love the necklace, any special meaning to it?
30a gift from my grandma in my home country,
Sweden. She gave it to me when I was young,
and it stands for love, faith and strength.
The same offline segment produces two non-
overlapping D-ACR segments depending on the
query, demonstrating that D-ACR’s segmentation
is query-conditioned rather than fixed at indexing
time. In the counseling query below:
Query What counseling services is Caroline inter-
ested in?
GoldWorking with trans people.
> SeCom It retrieves segment 0 [turns 0–5] as top-
1, missing segment 4 entirely, whose mixed topics
(grandmother story + counseling) likely dilute its
relevance score for this query.
> D-ACR It identifies the counseling segment
[turns 35–40], which includes the key evidence
“working with trans people, helping them accept
themselves”(turn 36), while excluding the grand-
mother story.
35What kind of counseling services do you want
to pursue?
36I’m thinking of working with trans people,
helping them accept themselves and supporting
their mental health.
§ EX4.LONGMEMEVAL(FROMCONV. # 487)
Query How many times did the Chiefs play the
Jaguars at Arrowhead Stadium?
Gold12 times.
> Session 37 Turns 187–196 (10 pairs). The
session begins off-topic:
187Australian stock forum (hotcopper.com.au)
188Most-discussed stock codes in 2020
189Negatively vs. positively geared property in
Australia
then pivots to NFL at 190 (“can we focus on NFL
historical results?”).
> Session-level retrieval It returns all 10
pairs as top-1, including off-topic opening pairs.
> D-ACR It retrieves segment [190–196] (7 turn-
pairs) as top-1. Relevance drops sharply at p187–
189 (≤0.27 ) vs. p190–196 ( ≥0.44 ); KADANEDIAL
starts the span at the topic pivot. Off-topic pairs
excluded.