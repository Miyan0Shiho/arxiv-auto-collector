# Agentic-Grep: Grep-Centric Context Management with Feedback-Trained Reranking for Software Issue Localization

**Authors**: Yicheng Tao, Jun Araki, Lukas Lange

**Published**: 2026-12-08 13:18:06

**PDF URL**: [https://arxiv.org/pdf/2612.13150v1](https://arxiv.org/pdf/2612.13150v1)

## Abstract
Software issue localization is essential to bug repair, and coding agents are increasingly capable of performing it through iterative repository search and code inspection. Traditional code retrieval-augmented generation (RAG) must build an index for each repository and update it as code changes, which incurs substantial overhead. Instead, agentic code retrieval commonly runs grep directly on the current working tree, so searches reflect edits without index maintenance. However, grep returns unranked results that can introduce substantial irrelevant context and increase token consumption. We propose Agentic-Grep, a grep-centric retrieval framework with trajectory-aware context management and feedback-trained reranking. It generates candidates with grep, then uses the current trajectory context to prioritize matches, optionally expand evidence, and account for code already shown in earlier turns. To prioritize results that help the agent at its current step rather than relying on query-code relevance alone, we train the reranker using feedback from subsequent views, edits, tests, and patches. On LocBench, Agentic-Grep cuts estimated cost to 40.3% of plain grep's and model calls by 42.2% while achieving the highest NDCG among evaluated agents; on SWE-bench Verified, it resolves the most issues with 10% fewer tokens than plain grep. These results show that trajectory-aware ranking makes grep more effective and economical by reducing irrelevant and repeated context.

## Full Text


<!-- PDF content starts -->

AGENTIC-GREP: Grep-Centric Context Management with
Feedback-Trained Reranking for Software Issue Localization
Yicheng Tao1Jun Araki2Lukas Lange2
1Carnegie Mellon University, Pittsburgh, Pennsylvania, USA
2Bosch Research North America, Sunnyvale, California, USA
yichengtao@cmu.edu Jun.Araki@us.bosch.com Lukas.Lange@de.bosch.com
Abstract
Software issue localization is essential to bug
repair, and coding agents are increasingly capa-
ble of performing it through iterative repository
search and code inspection. Traditional code
retrieval-augmented generation (RAG) must
build an index for each repository and update it
as code changes, which incurs substantial over-
head. Instead, agentic code retrieval commonly
runs grep directly on the current working tree,
so searches reflect edits without index mainte-
nance. However, grep returns unranked results
that can introduce substantial irrelevant con-
text and increase token consumption. We pro-
pose AGENTIC-GREP, a grep-centric retrieval
framework with trajectory-aware context man-
agement and feedback-trained reranking. It
generates candidates with grep, then uses the
current trajectory context to prioritize matches,
optionally expand evidence, and account for
code already shown in earlier turns. To priori-
tize results that help the agent at its current step
rather than relying on query–code relevance
alone, we train the reranker using feedback
from subsequent views, edits, tests, and patches.
On LocBench, AGENTIC-GREPcuts estimated
cost to 40.3% of plain grep’s and model calls
by 42.2% while achieving the highest NDCG
among evaluated agents; on SWE-bench Veri-
fied, it resolves the most issues with 10% fewer
tokens than plain grep. These results show that
trajectory-aware ranking makes grep more ef-
fective and economical by reducing irrelevant
and repeated context.
1 Introduction
Effective software issue repair depends on locating
the files and functions that need inspection or mod-
ification. Coding agents such as SWE-agent (Yang
et al., 2024), OpenHands (Wang et al., 2025a), and
Claude Code (Anthropic, 2026a) increasingly carry
out this localization as part of an iterative workflow:
This work was conducted during the author’s internship
at Bosch Research North America.
✣
▱>>_
⌕(a) Traditional RAG
Codebase
(Chunks)
         Dense Retrieval
Retrieved Context
(Fixed top-k · index-
dependent )(b) Coding Agent with Gr ep
Codebase
(Raw Files)
         Gr ep Sear ch
Sear ch Results
(Index-free  · unranked ·
high-volume )(c) Agentic-Gr ep
>>_Codebase
(Raw Files)
Grep Sear ch
           + Learned Reranking
+ Context Management
Ranked, Bounded
Results
(Index-free · reranked ·
bounded · deduplicated )Figure 1: Repository retrieval during repair. Code RAG
incurs index setup and update costs; grep avoids index-
ing but can return many unranked matches that consume
agent context. AGENTIC-GREPranks grep matches and
reveals a bounded set first.
they search and inspect code, make edits, and use
test feedback to decide where to look next. The
retrieval interface therefore shapes both which lo-
cations an agent considers and how many context
tokens it spends finding them.
Traditional code retrieval-augmented generation
(Code RAG) systems, such as ReACC (Lu et al.,
2022), RepoCoder (Zhang et al., 2023), and Re-
poformer (Wu et al., 2024), retrieve code from a
corpus prepared in advance. Applying such re-
trieval to a new or changing repository requires
constructing or refreshing its searchable representa-
tion, adding setup and maintenance overhead. Grep
instead searches the current working tree directly.
It is index-free, observes uncommitted edits im-
mediately, and its exact lexical matching is well
suited for locating identifiers commonly mentioned
in software issues. Its results, however, are not
ranked by their usefulness to the agent’s current
task and require further filtering and interpretation
by the agent. Figure 1 contrasts these approaches.
Moreover, broad grep queries can return irrele-
vant matches, while later searches may repeat code
the agent has already seen. These outputs con-
sume context and may force compaction, which
can omit useful details (Anthropic, 2026b; Ope-
1
arXiv:2612.13150v1  [cs.SE]  8 Dec 2026

nAI, 2026). Using a separate compaction agent
requires additional model calls, introducing token
and latency overhead. Adding a generic semantic
reranker can improve query–code relevance. Prior
work finds that code retrieval models can rely heav-
ily on surface textual features (Gupta et al., 2025).
Query–code relevance alone, however, does not
explicitly account for the agent’s current trajectory
or previously viewed code. An effective retrieval
tool for coding agents should therefore preserve
the agent’s control over queries while limiting the
tokens consumed by the evidence it returns.
To address these challenges, we introduce
AGENTIC-GREP, a grep-centric retrieval frame-
work with feedback-trained reranking. It combines
grep with trajectory-aware ranking to preserve ac-
cess to the current working tree while directing
the agent’s limited context toward useful evidence.
By limiting search output and shortening repeated
code, it reduces the token cost of repository explo-
ration. Furthermore, we train the reranker using
downstream trajectory feedback to align ranking
with usefulness for subsequent agent actions. Later
views, edits, tests, and patches provide supervision
signals about how retrieved evidence is used during
repair.
We evaluate AGENTIC-GREPon software is-
sue localization and end-to-end repair, measur-
ing both task performance and retrieval cost. On
LocBench (Chen et al., 2025), AGENTIC-GREP
achieves the highest NDCG at all three localization
levels at 40.3% of the estimated cost of a plain-
grep agent, with 42.2% fewer model calls on av-
erage. On SWE-bench Verified (Jimenez et al.,
2024; OpenAI, 2024a), it achieves the highest reso-
lution among the evaluated configurations, resolv-
ing 60.4% of issues versus 59.0% for the plain-grep
agent at lower estimated cost. Ablations show that
ranked retrieval with optional expansion and cross-
turn deduplication reduces token use while main-
taining localization accuracy, and that trajectory-
feedback training further improves localization.
Our contributions are threefold:
•AGENTIC-GREP, a grep-centric framework that
uses trajectory context to rank and bound search
evidence while preserving the agent’s control
over queries.
•A method for training the reranker from down-
stream repair-trajectory feedback to prioritize ev-
idence useful for subsequent agent actions.
•A controlled evaluation of localization, repair,
and retrieval cost, with ablations of context man-agement and reranker training.
2 Background and Related Work
We review three areas relevant to AGENTIC-GREP:
repository-level code retrieval, grep-based retrieval
for coding agents, and ranking supervision from
downstream feedback. AGENTIC-GREPcombines
grep with context management that ranks, bounds,
and deduplicates search results, and trains its
reranker using trajectory feedback.
2.1 Code Retrieval and Software Issue
Localization
Code retrieval ranks code snippets by their rele-
vance to a query, typically a natural-language de-
scription of the desired functionality, and is com-
monly evaluated on code search benchmarks (Hu-
sain et al., 2019; Huang et al., 2021; Li et al.,
2025). Dense code retrieval uses learned embed-
dings to retrieve semantically related code beyond
exact lexical matches (Tao et al., 2025). When
these embeddings are indexed, keeping retrieval
current requires updating the indexed representa-
tions of changed code (Wang et al., 2026a). Code
retrieval also supplies context for repository-level
code generation (Tao et al., 2025): existing ap-
proaches combine lexical and semantic search (Lu
et al., 2022), refine queries using intermediate com-
pletions (Zhang et al., 2023), and control when
retrieval is needed or how much context is re-
tained for generation (Wu et al., 2024; Zhang et al.,
2025a,b).
In software issue repair, retrieval supports issue
localization: identifying the files, modules, or func-
tions to inspect or modify given a natural-language
issue description. Existing approaches use reposi-
tory graphs or learned issue–location rankings to
identify candidate locations (Chen et al., 2025;
Reddy et al., 2026, 2025). Coding agents integrate
localization with code inspection, editing, and test-
ing (Yang et al., 2024; Zhang et al., 2024; Wang
et al., 2025a). AGENTIC-GREPimproves the ev-
idence supplied within this loop by ranking grep
matches and managing how much code enters the
agent’s context.
2.2 Grep-Based Retrieval for LLM Agents
Grep-like tools search files directly through lexical
pattern matching, allowing agents to refine queries
and inspect matches over successive steps (Li et al.,
2026). Searching the working tree reflects ed-
2

its without maintaining a repository index. Ex-
act matching is particularly useful for locating
identifiers and their definitions or usages across
files (Wang et al., 2026a). Recent work improves
both how agents search and how retrieved evidence
enters context. More broadly, keyword search (Sub-
ramanian et al., 2025) and logical queries over an
inverted-index backend (Zeng et al., 2026) give
agents explicit control over retrieval constraints.
Trained search policies improve multi-step explo-
ration and evidence discovery (Sutawika et al.,
2026; Salemi et al., 2026). Other approaches
reduce noisy or redundant context through lex-
ical reranking, structural deduplication, or task-
aware code pruning (Wang et al., 2026a,b). Rather
than training agents to use grep more effectively,
AGENTIC-GREPexplores how to design and train
a grep tool better suited to coding agents.
2.3 Learning to Rank from Downstream
Feedback
Code rankers are commonly trained for query–code
relevance, e.g., on curated contrastive pairs (Suresh
et al., 2025) or with semantically augmented
code (Gupta et al., 2025). Supervision can also
come from the task that consumes retrieved code:
code-completion retrievers learn from the likeli-
hood of generating target code with retrieved con-
text (Wang et al., 2025b), while issue-localization
models construct issue–location labels from re-
solved issues and their code changes (Reddy et al.,
2026). These signals capture query–code relevance,
completion context, or repair locations, but not how
search results are used over a repair trajectory.
Work on agentic search derives passage supervi-
sion from answer outcomes and from subsequent
browsing and reasoning (Liu et al., 2026; Zhou
et al., 2026). AGENTIC-GREPuses downstream
repair feedback to train a trajectory-aware reranker
for grep results.
3 Method
AGENTIC-GREPis a retrieval framework that re-
places the agent’s grep search, whether exposed
as a tool or run as a shell command: the agent
writes grep patterns as usual, and AGENTIC-GREP
reranks the matches using the agent’s trajectory
context, so that code relevant to the next repair
step appears first, and deduplicates code the agent
has already seen (Section 3.1). We further train
its reranker on historical repair trajectories (Sec-tion 3.2). Figure 2 shows the workflow.
3.1 Grep-Centric Context Management
Trajectory-aware ranking.Grep is agnostic to
the agent’s task: it returns every lexical match,
ordered by file location rather than by relevance
to what the agent is trying to find. Ranking these
matches by usefulness therefore requires knowing
why the search was issued. We thus condition the
reranker on the agent’s trajectory rather than on the
grep pattern alone.
We call each grep invocation by the agent agrep
action. For the grep action at step t, the agent
chooses the pattern and search scope, and the grep
tool collects up to 200matches(output lines) from
the current working tree, truncating the rare larger
results.1Each match becomes acandidate, form-
ing thecandidate pool Ct={d t,1, . . . , d t,nt}be-
fore reranking, where jindexes candidates and
nt≤200 . AGENTIC-GREPthen reranks Ctto
surface the candidates most likely to be useful for
subsequent repair actions.
The reranker receives a single query qtcon-
structed from the issue description, the preced-
ing assistant–tool–observation turn, the current as-
sistant response, and the current grep command.
The query thus combines the overall task with the
agent’s current search intent. Conditioning on re-
cent interaction allows the same grep pattern to re-
ceive different rankings as the agent’s goal changes.
Each candidate dt,jis derived from the j-th
match. It contains the file path, line number, and
chunk metadata, with the matched line expanded
to its surroundingsource window(source comple-
tion). This gives the reranker local source context
beyond the lexical match. Figure 4 in Appendix A.1
shows a concrete query–candidate pair for a cache-
invalidation search. The reranker fθscores each
candidate, and candidates are ranked in descending
order of score:
st,j=fθ(qt, dt,j).(1)
We use Qwen3-Reranker-0.6B (Zhang et al., 2025c)
as the base reranker, which is lightweight enough to
score the full candidate pool on every grep action,
yet strong enough to improve localization once
trained (Section 5.3). These scoring inputs are
separate from the output shown to the agent: ex-
panding every candidate for ranking does not place
the entire pool in the agent’s context.
1In our two full LocBench runs of AGENTIC-GREP, 2.2%
of the 15,105 grep actions matched more than 200 candidates.
3

Grep Sear ch Reranking
Agent
current state + intentCandidate pool
lexical matches · up to 200
1 auth_service.py:142
2 token_cache.py:57
3 retry_policy .py:203
200 request_router .py:88Learned RerankerResults (ranks 1–8)
1retry_policy .py:203
full source windowRank +2
2token_cache.py:57
Seen befor e: code omitted
seen 2× · score 0.81
8 request_router .py:88
results inform the agent's next grep actionReranker  Query
Issue / task
Transient request failures are not
retried, causing the operation to abort.Previous tool step
command: grep -rn
'TimeoutError' src/
output
- cache_backend.py:31
- timeout_handler .py:64
- token_cache.py:57
- transport.py:1 19
- error_mapper .py:42Curr ent assistant r esponse
The timeout path may bypass
retry_policy; inspect retry handling.
Curr ent gr ep command
grep -rn 'retry|backof f' src/⋮Expansion and Deduplication
       use_more_evidence set?
No → ranks 1–8 Yes → ranks 1–16Sour ce Completion
path + matched line
11-line sour ce window
⋮4 connection.py:76
Grep call
pattern='retry|backoff'
path='src/'
use_more_evidence=trueFigure 2: Online AGENTIC-GREPworkflow. Grep generates matches; source completion expands each match into a
candidate with its source window; and a lightweight reranker scores the candidates against the agent’s trajectory,
placing those most useful for subsequent repair actions first. The tool returns eight results by default or sixteen
when the agent requests expansion in the call, and shortens previously shown code.
Bounded output and deduplication.Although
every candidate is scored, only a short prefix of the
ranking, theresults, enters the agent’s context. By
default, each grep action returns ranks 1–8. When
the agent anticipates that these will be insufficient,
it can set an expansion flag in the same call to
receive ranks 1–16 instead. Expansion is thus de-
cided when the grep action is issued, not through a
separate follow-up request. This keeps the default
token cost of each grep action small while letting
the agent request more results when needed. We
do not let the agent request an arbitrary number
of results: in our ablation, this costs more tokens
without improving localization (Section 5.4).
Successive grep actions often overlap, so the
same candidate can resurface across turns. To avoid
showing it twice, the tool tracks each candidate by
a canonical chunk identifier. A candidate’s source
window is shown only on its first exposure; later oc-
currences are replaced by a concise repeat note giv-
ing its location, how many times it was shown be-
fore, and its current rank and score (Appendix A.1).
The agent can still reopen any location with a file
view. All grep actions run directly on the live work-
ing tree, so no repository index must be built or
synced with the agent’s edits.
3.2 Trajectory Feedback Learning
Since the agent sees only the top eight results by
default, ranking quality largely determines which
code reaches it. Off-the-shelf rerankers score
generic relevance and cannot anticipate which can-
didate the agent will inspect, edit, or patch next.
We therefore train the reranker on historical repairtrajectories, where the actions following each grep
action reveal which code was actually needed, pro-
viding supervision without manual labels.
We mine OpenHands trajectories from three pub-
lic corpora of issue-resolution runs: SWE-rebench
OpenHands (Trofimova et al., 2025), Open-SWE-
Traces (Ahmad et al., 2026), and SWE-Hero Open-
Hands (Ludwig et al., 2026). Each trajectory con-
tains the issue, every assistant message, tool call,
and observation, and the final patch. For each his-
torical grep action, we reconstruct its candidate
pool and the trajectory context available when it
was issued, i.e., the same query and candidates
the reranker would see online. All repositories
in LocBench and SWE-bench are removed before
mining. Extraction, decontamination, and dataset
statistics are detailed in Appendix A.2.
Feedback signals.Supervision labels come from
what the agent does after a grep action. Each
later action touches specific source locations: a
file view covers a line range, an edit or the final
patch changes particular lines, and a test command
names particular functions. We match these loca-
tions against the candidate pool of each earlier grep
action; a candidate that matches receives that ac-
tion as afeedback signal. Each label is thus tied to
one grep action and supervises the ranking of its
candidate pool. We use four types of feedback sig-
nals (Table 1). Patch and edit signals mark code the
agent changed, while view and test signals mark
code it inspected or targeted.
4

Table 1: Feedback signals used for trajectory mining.
Signal Condition
PatchPFinal patch contains the candidate line.
EditE A later replacement edit contains the candidate line.
ViewVLater file view covers the candidate location.
TestTTest/symbol selector references the candidate.
Feedback attribution.A candidate may receive
several signals that differ in strength and timing.
We aggregate them into a single feedback score.
For candidate d∈C t, letE(d) be its linked signals
andκ(e)∈ {P, E, V, T} the type of signal e. We
assign
u(d) =X
e∈E(d)wκ(e)
1 +λ∆(e),(2)
where wκ(e)weights the reliability of signal type
κ(e),∆(e) counts the messages between the grep
action and the signal, and λcontrols how quickly
delayed signals are discounted. Patch and edit sig-
nals receive larger weights because they link code
to the repair more directly than views or test refer-
ences. Final-patch signals use ∆(e) = 0 because
the patch is an outcome rather than a timed event.
Weights and the decay rate are in Appendix A.5.
Pair construction.We convert feedback scores
into training pairs, favoring label precision over
coverage. First, we keep only grep actions in
which one candidate’s score clearly dominates
all others (Appendix A.3); when several candi-
dates receive comparable support, there is no un-
ambiguous target. We further require a suffi-
ciently large candidate pool, which excludes trivial
searches, and an executable source line as the pos-
itive, which excludes non-code targets. Second,
we pair this positive with candidates that the base
reranker ranks above it, so training targets the base
reranker’s errors (Appendix A.4). Each training
pair(qi, d+
i, d−
i)thus consists of the query qiof a
grep action, its positive candidate d+
i, and a hard
negative d−
ifrom the same candidate pool, so each
pair teaches which candidate to prioritize within a
single grep action.
Action-balanced learning.For each pair
(qi, d+
i, d−
i), we use a cached multiple-negatives
ranking loss. Let si(d) =f θ(qi, d),s+
i=si(d+
i),
andNicontain the hard negative and in-batchnegatives. The per-pair loss at temperatureτis
ℓi=−logexp(s+
i/τ)
Zi,
Zi= exp(s+
i/τ) +X
d∈N iexp(s i(d)/τ).(3)
We minimize the weighted average L=P
iwiℓi/P
iwi. The weights wiof all pairs from
the same grep action sum to a fixed action-level
mass, so grep actions that yield many pairs do
not dominate training. Grep actions whose pos-
itive has only view signals receive less mass than
those with patch, edit, or test signals, reflecting the
weaker link between viewing code and using it in
a repair. Input examples, trajectory parsing, and
pair-selection rules are in Appendix A; training and
serving settings are in Appendix A.5.
4 Experimental Setup
4.1 Benchmarks and Metrics
We evaluate localization on LocBench v1 (Chen
et al., 2025), which contains 560 tasks, and end-to-
end repair on SWE-bench Verified (Jimenez et al.,
2024; OpenAI, 2024a), which contains 500 human-
validated issues. On LocBench, we report strict
accuracy, abbreviated Acc in tables, and NDCG
at three levels with cutoffs File@5, Module@10,
and Function@10; Accuracy requires all gold loca-
tions to appear among the top- kresults. Ablations
use random-100, a fixed subset of 100 tasks shared
across settings. On SWE-bench Verified, we report
the fraction of issues whose patches pass the evalu-
ation tests. On both benchmarks, we also measure
estimated LLM cost, token use, and the numbers
of model and tool calls.
4.2 Baselines and Common Protocol
On LocBench, the single-pass baselines are
BM25 (Robertson and Zaragoza, 2009), dense re-
trieval with OpenAI text-embedding-3-large (Ope-
nAI, 2024b) and Qwen3-Embedding-8B (Zhang
et al., 2025c), Qwen3 dense retrieval followed by
reranking, and SweRank (Reddy et al., 2026). The
agent-based baselines run the same agent with dif-
ferent search tools: plain grep, denotedGrep Only;
grep truncated to its first eight matches, denoted
Grep Only (Top-8); and Qwen3 dense search. On
SWE-bench Verified, we compare AGENTIC-GREP
with Grep Only, BM25 Search, Qwen3 Dense
Search, and SweRank followed by one-shot patch
generation.
5

0 5 10 15 20↓ 42.2% mean(a) Model Calls
Calls per T askF requency
0 10 20 30 40 50↓ 10.9% mean(b) T ool Calls
Calls per T askGrep Only Agentic-GrepFigure 3: Per-task model and tool calls for Grep Only
and AGENTIC-GREPon LocBench. Bars show counts
and curves show smoothed distributions.
All agent-based settings use the Open-
Hands (Wang et al., 2025a) scaffold. Unless
otherwise noted, agent and patch-generation calls
usegpt-5.4-mini with high reasoning effort.
Agents have a budget of 20 steps on LocBench
and 50 turns on SWE-bench Verified. To iso-
late retrieval differences, all repair runs share a
lightweight prompt that discourages environment
setup, builds, and full test-suite runs. Indexed
search uses function-level chunks prepared before
the trajectory starts, whereas grep searches the cur-
rent working tree. Cost estimates use API-reported
tokens at list prices without caching discounts and
exclude reranker compute. Appendix B details
configurations and metrics, and Appendix C the
prompts and tool templates.
5 Results
5.1 LocBench Localization Performance
Table 2 reports results on all 560 LocBench tasks.
Traditional retrievers do not run an agent and there-
fore have no cost entry.
AGENTIC-GREPachieves the best NDCG at
all three levels and the best file-level accuracy at
$0.118 per task, 40% of the cost of Grep Only.
Grep Only is already a strong localizer, with higher
NDCG than SweRank, the strongest traditional re-
triever. Its cost, however, comes from long result
lists that the agent reads in full, often seeing the
same code more than once. Grep Only (Top-8) low-
ers the cost but also lowers module- and function-
level scores, because the first eight matches in grep
order are often not the relevant ones. AGENTIC-
GREPinstead chooses top-eight results reranked by
learned relevance, lets the agent request more, and
shortens repeated code, which improves NDCG
while reducing cost further. Figure 3 shows the
effect on agent behavior: with AGENTIC-GREP,
tasks average 42% fewer model calls and fewer
tool calls.The indexed baselines show a different trade-
off. The Qwen3 Dense agent achieves the highest
function-level accuracy, suggesting that dense re-
trieval helps when the issue and the code use differ-
ent vocabulary. However, it costs 1.9 times as much
as Grep Only and requires pre-built vector indexes,
which occupy 53 GB for the 560 tasks. SweRank
is a strong single-pass localizer, especially at the
module level, but it does not take part in the agent’s
search-and-read loop. AGENTIC-GREPkeeps the
advantages of grep, needing no index and searching
the live working tree, and adds learned ranking on
top. Its reranking, expansion, and deduplication
operate on any candidate list, so they could also be
applied to a sparse or dense index; we leave this to
future work.
5.2 End-to-End Issue Resolution
We next test whether better localization leads to
more resolved issues on SWE-bench Verified. Ta-
ble 3 reports the results.
AGENTIC-GREPresolves 60.4% of the tasks, the
highest among all settings, while using 10% fewer
tokens than Grep Only. Good single-pass localiza-
tion alone does not yield good repair: SweRank is
the strongest traditional retriever on LocBench, yet
passing its locations to a single patch-generation
call resolves only 27.4% of the tasks. Replac-
ing grep with indexed search does not help either:
BM25 Search resolves as many tasks as Grep Only
at higher cost, and Qwen3 Dense Search resolves
fewer. During repair, the agent revises its hypoth-
esis through inspection, edits, and tests. Loosely
related results cost extra turns to rule out, and a
pre-built index does not reflect the edits the agent
makes along the way.
AGENTIC-GREPkeeps grep’s live view of the
working tree and changes which matches the agent
sees first. The trained reranker places the code the
agent is likely to act on at the top, and optional ex-
pansion keeps lower-ranked results available when
needed. On LocBench, AGENTIC-GREPalso im-
proves function-level NDCG over Grep Only, the
level at which the agent decides where to edit. The
gain in resolution is modest at seven tasks; the main
end-to-end benefit is that AGENTIC-GREPreaches
this resolution with fewer tokens.
5.3 Reranker Training Ablations
Table 4 ablates the choices made when building the
reranker’s training data. All variants use the same
context management as the full AGENTIC-GREP
6

Table 2: LocBench results on all 560 tasks. Acc and NDCG are percentages; cost is estimated USD per task. Bold
marks the best value in each column and underlining the second best.
Method File@5 Module@10 Function@10 Cost
Acc NDCG Acc NDCG Acc NDCG ($/task)
Traditional
BM25 Sparse Retrieval 55.36 48.00 47.68 40.87 33.39 31.58 –
OpenAI Dense Retrieval 70.36 62.58 62.86 52.84 46.61 39.79 –
Qwen3 Dense Retrieval 82.50 75.97 73.21 67.00 57.50 53.45 –
Qwen3 Dense + Rerank (0.6B) 81.61 74.03 74.82 65.79 58.21 52.59 –
SweRank (Reddy et al., 2026) 85.18 84.2478.5778.05 69.29 70.52 –
OpenHands Agent
Grep Only 84.20 85.06 75.72 79.41 68.58 72.69 0.293
Grep Only (Top-8) 84.82 84.47 75.54 78.56 67.50 71.80 0.243
Qwen3 Dense 84.64 84.73 76.96 78.8670.3671.88 0.553
AGENTIC-GREP85.89 86.4277.14 80.3070.00 74.18 0.118
Table 3: SWE-bench Verified results. Tokens are totals
over the 500 tasks; cost is estimated USD per task. Bold
marks the best agent result.
MethodResolved
(%)Tokens
(M)Cost
($/task)
SweRank + One-Shot 27.4 7.26 0.030
Grep Only 59.0 213.7 0.353
BM25 Search 59.0 263.0 0.406
Qwen3 Dense Search 58.2 305.1 0.495
AGENTIC-GREP60.4 192.7 0.319
and differ only in the reranker.w/o traininguses
the base Qwen3-Reranker-0.6B. Eachfeedbackab-
lation removes one type of feedback signal, and for
each such ablation we rerun feedback attribution,
rebuild the training pairs, and retrain the reranker.
Theselectionablations change how grep actions
and candidates are filtered and paired:Random
dom.drops the relative-dominance filter of Ap-
pendix A.3,Uniform massgives every grep action
the same mass, andRandom negativesamples nega-
tives at random instead of using the base reranker’s
hard negatives.
Table 4: Reranker training ablations on random-100.
Acc is a percentage; tokens are totals.
Variant Acc Tokens
File
@5Module
@10Function
@10 (M)
AGENTIC-GREP87.00 78.00 75.0010.94
w/o training 84.00 76.00 72.00 11.76
w/o patch 86.00 76.00 71.00 12.71
w/o edit 86.00 76.00 74.009.85
w/o view/test 84.00 76.00 70.00 10.12
Random dom. 86.00 74.00 73.00 11.05
Uniform mass 86.00 76.00 72.00 10.75
Random negative87.0075.00 70.00 11.78Training improves accuracy over the base
reranker at all three levels while using fewer to-
kens. Removing patch or view/test signals causes
the largest function-level drops, so the two are com-
plementary: patches tie the label to the final repair,
while views and tests capture locations the agent in-
spected to diagnose the issue even if it never edited
them. Removing edit signals has the smallest ef-
fect, likely because intermediate edits are often ex-
ploratory, later reverted, or made outside the final
patch.
All three selection ablations also lower function-
level accuracy. Without the dominance filter, a
location the agent touched only incidentally can be-
come the positive. With uniform mass, grep actions
supported only by view signals weigh as much as
those with patch or edit signals. Random nega-
tives are mostly easy to separate from the positive,
whereas hard negatives are plausible candidates
that the base reranker ranks too high. Since these
variants use a similar number of tokens as the full
method, their lower accuracy does not come from
a smaller search budget.
5.4 Context Management
This experiment evaluates context management
separately from reranker training. All reranked
settings use the base Qwen3-Reranker-0.6B on
random-100, so any gains can be attributed to con-
text management alone. Table 5 compares three
groups of settings.Plain grepkeeps grep’s original
order, with or without truncation to eight matches.
Fixed-size rerankingalways returns the khighest-
ranked candidates.Adaptive retrievallets the num-
ber of shown results vary during the trajectory:
Optional 8 →16is the expansion of Section 3.1,
7

Table 5: Context management on random-100 with the
base reranker. Acc and NDCG are percentages; tokens
are totals and model calls are per-task averages. Bold
marks the best NDCG and the fewest tokens and calls.
Variant Function@10 Tokens Model
Acc NDCG (M) calls
Plain grep
Grep Only 72.00 73.01 29.39 10.21
Grep Only (Top-8) 70.00 73.45 28.38 10.94
Fixed-size reranking
Reranked Top-5 68.00 73.06 13.43 6.68
Reranked Top-8 72.0075.9316.07 6.85
Reranked Top-11 72.00 74.50 16.45 6.53
Adaptive retrieval
Optional 8→16 72.00 75.83 15.88 6.95
Unconstrained 71.00 74.01 20.50 7.51
+ Cross-turn dedup 72.00 73.4511.76 6.52
Unconstrainedlets the agent request any number
of results, and+ Cross-turn dedupadds dedupli-
cation to optional expansion, which gives the full
AGENTIC-GREPcontext management.
Even with the base reranker, Reranked Top-8
and Top-11, optional expansion, and deduplica-
tion all match the accuracy of Grep Only with 40–
56% of its tokens and about a third fewer model
calls. Truncating Grep Only to eight matches saves
few tokens and lowers accuracy, whereas returning
the top eight reranked candidates keeps accuracy
and gives the highest NDCG. Returning only five
results lowers accuracy to 68, so kcannot be re-
duced much further. Optional expansion matches
Reranked Top-8 with slightly fewer tokens, as the
agent usually works with eight results and asks for
more only when needed. Letting the agent choose
any number of results costs more tokens without
improving localization, so a small fixed number
of results with one optional expansion is a better
default than leaving the choice entirely to the LLM.
Adding cross-turn deduplication cuts tokens by a
further 26% to the lowest in the table with the same
accuracy, although its NDCG is lower than with
expansion alone. With the trained reranker, the full
AGENTIC-GREPreaches a function-level NDCG
of 75.76 on the same subset, as shown in the high-
effort row of Table 6.
5.5 LLM and Reasoning Sensitivity
An agent’s search effectiveness can depend on the
LLM and its reasoning budget. We therefore run
the full AGENTIC-GREPon random-100 under dif-
ferent settings, reported in Table 6. The reasoning
sweep varies only the reasoning effort of GPT-5.4-Table 6: LLM and reasoning sensitivity on random-100.
Acc and NDCG are percentages; tokens are totals.
Setting File@5 Function@10 Tokens
Acc NDCG Acc NDCG (M)
Reasoning effort (GPT-5.4-mini)
None 85.00 84.68 71.00 69.84 5.38
Medium 84.00 85.20 72.00 73.42 8.10
High 87.00 87.25 75.00 75.76 10.94
LLM (high effort)
GPT-5.4-mini 87.00 87.25 75.00 75.76 10.94
GPT-5.6-Luna 85.00 87.50 75.00 77.77 13.95
GPT-5.6-Terra 85.00 87.97 75.00 77.72 11.41
mini among none, medium, and high; the LLM
sweep fixes high effort and compares GPT-5.4-
mini, GPT-5.6-Luna, and GPT-5.6-Terra.
With high effort, all three LLMs reach the same
function-level accuracy, and the two GPT-5.6 mod-
els reach a higher function-level NDCG with more
tokens. The same tool configuration thus works
across these LLMs without changes, although we
have not tested other model families.
Higher reasoning effort uses more tokens and
raises function-level accuracy from 71 to 75, while
file-level accuracy changes little. Extra reasoning
therefore seems to help most once the agent has
found the right files and must refine its searches and
choose among nearby functions. Reasoning effort
can thus trade tokens for function-level accuracy,
and AGENTIC-GREPremains effective at all three
settings.
Appendix D shows example trajectories.
6 Conclusion
Because every grep result a coding agent reads
stays in its context, AGENTIC-GREPlets the agent
keep writing its own grep queries over the live
working tree while it reranks the matches using the
trajectory context, returns only the top-ranked ones
with an option to request more, and shortens results
that were already shown. We further propose a
method for training this reranker from trajectory
feedback, which turns the locations that agents later
patch, edit, view, or test into supervision without
manual labels.
Our experiments and ablations demonstrate that
ranking, bounding, and deduplicating grep output
lets agents localize and repair as well as or better
than with plain grep at substantially lower cost,
and that trajectory feedback yields a reranker that
further improves localization.
8

Limitations
Our evaluation mainly covers open-source Python
repositories, OpenHands agents, and GPT-family
models; generalization to other languages, pri-
vate or very large codebases, agent scaffolds,
model families, and SWE-bench variants remains
untested. We report one run per configuration, so
the modest resolution gain and small differences on
the 100-task ablation subset may reflect agent vari-
ability; the case studies also compare trajectories
with different queries rather than isolate ranking
effects. SWE-bench results use a lightweight re-
pair prompt that discourages environment setup,
builds, and full test-suite runs, and may differ un-
der an unrestricted repair policy. Estimated cost
counts LLM tokens at list price without caching dis-
counts and excludes reranker compute and latency,
so actual savings depend on deployment. Train-
ing labels are behavioral proxies: agents may view
or edit irrelevant code, while useful locations may
receive no later feedback. Our filters favor label
precision over coverage, and attribution weights
and thresholds may not transfer across agents. Fi-
nally, AGENTIC-GREPcan only rerank candidates
returned by grep and cannot recover relevant code
missed by the query; combining it with indexed
candidate generators remains unevaluated.
References
Wasi Uddin Ahmad, Nikolai Ludwig, Somshubra Ma-
jumdar, and Boris Ginsburg. 2026. Open-SWE-
Traces: Advancing dual-mode multilingual distilla-
tion for software engineering agents. arXiv preprint
arXiv:2606.16038.
Anthropic. 2026a. Agent SDK overview: Claude Code
documentation. Accessed July 2026.
Anthropic. 2026b. How Claude Code works.
Zhaoling Chen, Robert Tang, Gangda Deng, Fang Wu,
Jialong Wu, Zhiwei Jiang, Viktor K. Prasanna, Ar-
man Cohan, and Xingyao Wang. 2025. LocAgent:
Graph-guided LLM agents for code localization. In
Proceedings of the 63rd Annual Meeting of the As-
sociation for Computational Linguistics (Volume 1:
Long Papers), pages 8697–8727, Vienna, Austria.
Association for Computational Linguistics.
Dhruv Gupta, Gayathri Ganesh Lakshmy, and Yiqing
Xie. 2025. SACL: Understanding and combating tex-
tual bias in code retrieval with semantic-augmented
reranking and localization. InFindings of the Associ-
ation for Computational Linguistics: EMNLP 2025,
pages 25052–25065, Suzhou, China. Association for
Computational Linguistics.Junjie Huang, Duyu Tang, Linjun Shou, Ming Gong,
Ke Xu, Daxin Jiang, Ming Zhou, and Nan Duan.
2021. CoSQA: 20,000+ web queries for code search
and question answering. InProceedings of the 59th
Annual Meeting of the Association for Computational
Linguistics and the 11th International Joint Confer-
ence on Natural Language Processing (Volume 1:
Long Papers), pages 5690–5700, Online. Association
for Computational Linguistics.
Hamel Husain, Ho-Hsiang Wu, Tiferet Gazit, Miltiadis
Allamanis, and Marc Brockschmidt. 2019. Code-
SearchNet challenge: Evaluating the state of seman-
tic code search. arXiv preprint arXiv:1909.09436.
Carlos E. Jimenez, John Yang, Alexander Wettig,
Shunyu Yao, Kexin Pei, Ofir Press, and Karthik
Narasimhan. 2024. SWE-bench: Can language mod-
els resolve real-world GitHub issues? InThe Twelfth
International Conference on Learning Representa-
tions (ICLR).
Xiangyang Li, Kuicai Dong, Yi Quan Lee, Wei Xia,
Hao Zhang, Xinyi Dai, Yasheng Wang, and Ruiming
Tang. 2025. CoIR: A comprehensive benchmark for
code information retrieval models. InProceedings
of the 63rd Annual Meeting of the Association for
Computational Linguistics (Volume 1: Long Papers),
pages 22074–22091, Vienna, Austria. Association
for Computational Linguistics.
Zhuofeng Li, Haoxiang Zhang, Cong Wei, Pan Lu, Ping
Nie, Yi Lu, Yuyang Bai, Shangbin Feng, Hangxiao
Zhu, Ming Zhong, Yuyu Zhang, Jianwen Xie, Yejin
Choi, James Zou, Jiawei Han, Wenhu Chen, Jimmy
Lin, Dongfu Jiang, and Yu Zhang. 2026. Beyond
semantic similarity: Rethinking retrieval for agentic
search via direct corpus interaction. arXiv preprint
arXiv:2605.05242.
Wenhan Liu, Xinyu Ma, Yutao Zhu, Yuchen Li, Daiting
Shi, Dawei Yin, and Zhicheng Dou. 2026. Agentic-R:
Learning to retrieve for agentic search. InFindings of
the Association for Computational Linguistics: ACL
2026, pages 15987–16005, San Diego, California,
United States. Association for Computational Lin-
guistics.
Shuai Lu, Nan Duan, Hojae Han, Daya Guo, Seung-won
Hwang, and Alexey Svyatkovskiy. 2022. ReACC:
A retrieval-augmented code completion framework.
InProceedings of the 60th Annual Meeting of the
Association for Computational Linguistics (Volume
1: Long Papers), pages 6227–6240, Dublin, Ireland.
Association for Computational Linguistics.
Nikolai Ludwig, Wasi Uddin Ahmad, Somshubra Ma-
jumdar, and Boris Ginsburg. 2026. From SWE-
ZERO to SWE-HERO: Execution-free to execution-
based fine-tuning for software engineering agents.
arXiv preprint arXiv:2604.01496.
OpenAI. 2024a. Introducing SWE-bench Verified.
OpenAI. 2024b. New embedding models and API up-
dates.
9

OpenAI. 2026. Unrolling the Codex agent loop.
Revanth Gangi Reddy, Ye Liu, Wenting Zhao, Jae-
Hyeok Doo, Tarun Suresh, Daniel Lee, Caiming
Xiong, Yingbo Zhou, Semih Yavuz, and Shafiq
Joty. 2025. SweRank+: Multilingual, multi-turn
code ranking for software issue localization. arXiv
preprint arXiv:2512.20482.
Revanth Gangi Reddy, Tarun Suresh, JaeHyeok Doo,
Ye Liu, Xuan Phi Nguyen, Yingbo Zhou, Semih
Yavuz, Caiming Xiong, Heng Ji, and Shafiq Joty.
2026. SweRank: Software issue localization with
code ranking. InThe Fourteenth International Con-
ference on Learning Representations (ICLR).
Stephen Robertson and Hugo Zaragoza. 2009. The
probabilistic relevance framework: BM25 and be-
yond.Foundations and Trends in Information Re-
trieval, 3(4):333–389.
Alireza Salemi, Chang Zeng, Atharva Nijasure, Jui-
Hui Chung, Razieh Rahimi, Fernando Diaz, and
Hamed Zamani. 2026. GrepSeek: Training search
agents for direct corpus interaction. arXiv preprint
arXiv:2605.29307.
Shreyas Subramanian, Adewale Akinfaderin, Yanyan
Zhang, Ishan Singh, Mani Khanuja, Sandeep Singh,
and Maira Ladeira Tanke. 2025. Keyword search
is all you need: Achieving RAG-level performance
without vector databases using agentic tool use.
arXiv preprint arXiv:2602.23368.
Tarun Suresh, Revanth Gangi Reddy, Yifei Xu, Zach
Nussbaum, Andriy Mulyar, Brandon Duderstadt, and
Heng Ji. 2025. CoRNStack: High-quality contrastive
data for better code retrieval and reranking. InThe
Thirteenth International Conference on Learning
Representations (ICLR).
Lintang Sutawika, Aditya Bharat Soni, Bharath Sri-
raam R R, Apurva Gandhi, Taha Yassine, Sanid-
hya Vijayvargiya, Yuchen Li, Xuhui Zhou, Yilin
Zhang, Leander Melroy Maben, and Graham Neubig.
2026. CodeScout: An effective recipe for reinforce-
ment learning of code search agents. arXiv preprint
arXiv:2603.17829.
Yicheng Tao, Yuante Li, Yao Qin, and Yepang Liu. 2025.
Retrieval-augmented code generation: A survey with
focus on repository-level approaches. arXiv preprint
arXiv:2510.04905.
Maria Trofimova, Anton Shevtsov, Ibragim Badertdinov,
Konstantin Pyaev, Simon Karasik, and Alexander
Golubev. 2025. OpenHands trajectories with Qwen3-
Coder-480B-A35B-Instruct.Nebius Blog.
Baoyi Wang, Xingliang Wang, Guochang Li, Chen Zhi,
Junxiao Han, Xinkui Zhao, Nan Wang, Shuiguang
Deng, and Jianwei Yin. 2026a. Better call grep: Eval-
uating and improving grep-like lexical retrieval for
repository-level code completion.Proceedings of
the ACM on Software Engineering, 3(ISSTA):1033–
1055.Xingyao Wang, Boxuan Li, Yufan Song, Frank F. Xu,
Xiangru Tang, Mingchen Zhuge, Jiayi Pan, Yueqi
Song, Bowen Li, Jaskirat Singh, Hoang H. Tran,
Fuqiang Li, Ren Ma, Mingzhang Zheng, Bill Qian,
Yanjun Shao, Niklas Muennighoff, Yizhe Zhang,
Binyuan Hui, and 5 others. 2025a. OpenHands: An
open platform for AI software developers as gener-
alist agents. InThe Thirteenth International Confer-
ence on Learning Representations (ICLR).
Yanlin Wang, Yanli Wang, Daya Guo, Jiachi Chen,
Ruikai Zhang, Yuchi Ma, and Zibin Zheng. 2025b.
RLCoder: Reinforcement learning for repository-
level code completion. InProceedings of the 47th
IEEE/ACM International Conference on Software
Engineering (ICSE), pages 1140–1152.
Yuhang Wang, Yuling Shi, Mo Yang, Rongrui Zhang,
Shilin He, Heng Lian, Yuting Chen, Siyu Ye, Kai
Cai, and Xiaodong Gu. 2026b. SWE-Pruner: Self-
adaptive context pruning for coding agents. arXiv
preprint arXiv:2601.16746.
Di Wu, Wasi Uddin Ahmad, Dejiao Zhang, Murali Kr-
ishna Ramanathan, and Xiaofei Ma. 2024. Repo-
former: Selective retrieval for repository-level code
completion. InProceedings of the 41st International
Conference on Machine Learning, volume 235 of
Proceedings of Machine Learning Research, pages
53270–53290. PMLR.
John Yang, Carlos E. Jimenez, Alexander Wettig, Kil-
ian Lieret, Shunyu Yao, Karthik Narasimhan, and
Ofir Press. 2024. SWE-agent: Agent-computer in-
terfaces enable automated software engineering. In
Advances in Neural Information Processing Systems,
volume 37, pages 50528–50652.
Yuqi Zeng, Qixiang Deng, Yulei Wan, Ruiquan Jiang,
Xiaoqing Zheng, and Xuanjing Huang. 2026. Re-
thinking agentic RAG: Toward LLM-driven logi-
cal retrieval beyond embeddings. arXiv preprint
arXiv:2605.27123.
Fengji Zhang, Bei Chen, Yue Zhang, Jacky Keung, Jin
Liu, Daoguang Zan, Yi Mao, Jian-Guang Lou, and
Weizhu Chen. 2023. RepoCoder: Repository-level
code completion through iterative retrieval and gen-
eration. InProceedings of the 2023 Conference on
Empirical Methods in Natural Language Processing,
pages 2471–2484, Singapore. Association for Com-
putational Linguistics.
Lei Zhang, Yunshui Li, Jiaming Li, Xiaobo Xia, Jiaxi
Yang, Run Luo, Minzheng Wang, Longze Chen, Jun-
hao Liu, Qiang Qu, and Min Yang. 2025a. Hierarchi-
cal context pruning: Optimizing real-world code com-
pletion with repository-level pretrained code LLMs.
InProceedings of the AAAI Conference on Artifi-
cial Intelligence, pages 25886–25894, Philadelphia,
Pennsylvania, USA. AAAI Press.
Sheng Zhang, Yifan Ding, Shuquan Lian, Shun Song,
and Hui Li. 2025b. CodeRAG: Finding relevant
and necessary knowledge for retrieval-augmented
10

repository-level code completion. InProceedings
of the 2025 Conference on Empirical Methods in
Natural Language Processing, pages 23278–23288,
Suzhou, China. Association for Computational Lin-
guistics.
Yanzhao Zhang, Mingxin Li, Dingkun Long, Xin Zhang,
Huan Lin, Baosong Yang, Pengjun Xie, An Yang,
Dayiheng Liu, Junyang Lin, Fei Huang, and Jingren
Zhou. 2025c. Qwen3 embedding: Advancing text
embedding and reranking through foundation models.
arXiv preprint arXiv:2506.05176.
Yuntong Zhang, Haifeng Ruan, Zhiyu Fan, and Abhik
Roychoudhury. 2024. AutoCodeRover: Autonomous
program improvement. InProceedings of the 33rd
ACM SIGSOFT International Symposium on Soft-
ware Testing and Analysis (ISSTA), pages 1592–1604,
New York, NY , USA. Association for Computing Ma-
chinery.
Yuqi Zhou, Sunhao Dai, Changle Qu, Liang Pang, Jun
Xu, and Ji-Rong Wen. 2026. Learning to retrieve
from agent trajectories. InProceedings of the 49th
International ACM SIGIR Conference on Research
and Development in Information Retrieval, pages
2544–2555, Melbourne, VIC, Australia. Association
for Computing Machinery.
11

A Method Details
A.1 Input and Output Construction
The query combines the issue, the immediately pre-
ceding assistant–tool–observation turn, the current
assistant response, and the current grep command.
Each document contains File ,Line ,Kind , and
Matched text , with the matched text expanded
to its surrounding source window. Training and
serving use the same Qwen3 instruction–query–
document template. These scoring inputs are sep-
arate from the search output shown to the agent.
Figure 4 gives an example.
Queryone per grep action
Issue / task:
LRUCache.clear() leaves aliases in _aliases.
Previous tool step:
assistant response: Inspect clear and alias
removal.
tool: locbench_grep
command: grep -rn ’def clear’ –include
’src/cache/*.py’
output: src/cache/store.py:88:def
clear(self):
Current assistant response:
Find callers that invalidate aliases.
Current grep command:
grep -rn ’invalidate_alias’ –include
’src/cache/*.py’
Documentone grep candidate
File: src/cache/manager.py
Line: 123-124
Kind: chunk
Matched text:
def invalidate_alias(self, key):
self._aliases.pop(key, None)
Figure 4: Example reranker inputs: trajectory context
forms the query; candidate metadata and source code
form the document.
On first exposure, the tool shows a chunk’s
source window. Repeat notes retain its location,
previous exposure count, current rank, and reranker
score, allowing the agent to reopen the code if
needed.
A.2 Trajectory Processing
Sources and decontamination.We mine Open-
Hands trajectories from SWE-rebench Open-
Hands (Trofimova et al., 2025), Open-SWE-
Traces (Ahmad et al., 2026), and SWE-Hero Open-
Hands (Ludwig et al., 2026). Each trajectory
records the issue, all assistant messages, tool calls,
and observations, and the final patch. Before label-
ing, we drop every trajectory from 176 excludedrepositories, covering all LocBench repositories
and those of SWE-bench Verified and Lite. Filter-
ing by repository rather than by task ensures the
reranker never sees evaluation code.
Action extraction.We pair each tool call with
its observation and recover the shell command and
working directory. Calls invoking a grep-family
tool (grep ,rg,ag,ack, and variants) are kept;
those that grep another program’s piped output are
discarded. The observation is parsed in order into
candidates: path:line entries become line can-
didates, and bare paths (e.g., from grep -l ) are
resolved to their matching source lines. After re-
moving echoed commands and duplicates, we keep
actions with at least two candidates. The pool thus
matches what the agent actually saw.
Signal matching.Feedback is attached to indi-
vidual lines; touching the same file alone never
suffices. Except for the final patch, signals must
occur within five messages of the grep.
•Patch/Edit.The candidate line must equal a
changed line in a final-patch hunk or in a later
str_replace edit of the same file. Unchanged
context does not count, and patch hunks longer
than 70 lines are ignored.
•View.A later file view must cover the candidate
line, or the next assistant message must cite a line
range covering it.
•Test.A later test command must mention a func-
tion, class, or test name extracted from the candi-
date text.
Source windows.Each retained candidate is ren-
dered as an 11-line window centered on the match,
read from the repository at the trajectory’s base
commit; candidates whose source cannot be recov-
ered are dropped.
Statistics and split.The dataset contains 11,706
pairs from 4,752 grep actions. Splitting by action
yields 11,589 training and 117 held-out pairs, keep-
ing pairs from the same search together.
A.3 Dominant Positives
A grep action can yield many plausible candidates,
so we keep a single positive per action. Candi-
dates are sorted by feedback score, with ties broken
by the original grep order. Let d+be the highest-
scoring candidate. An action is kept only if
|Ct| ≥5, u(d+)≥0.8,
u(d+)≥3 max
d∈C t\{d+}u(d).(4)
12

The minimum pool size removes trivial actions, the
minimum score removes actions supported only
by weak evidence, and the 3×margin keeps only
actions with one clear target. Positives must be non-
empty executable source lines; test, documentation,
build, debug, configuration, and metadata files are
excluded.
A.4 Pair Construction
Hard negatives are candidates the base reranker
ranks above the positive:
rank base(d−
i)<rank base(d+
i).(5)
We filter out pairs whose two windows lie in the
same file and overlap by more than 30%, narrow
clusters of candidates within one action, pairs that
would promote the positive from a very low base
rank, and documentation or docstring positives.
A.5 Reranker Training and Serving
We fine-tune Qwen3-Reranker-0.6B (Zhang et al.,
2025c) for one epoch on a single NVIDIA B200
with AdamW, a learning rate of 2×10−6, BF16,
batch size 32, cached-loss mini-batches of 8, one
hard negative per pair, and a maximum sequence
length of 1,280 tokens. At inference, the reranker
is served through the vLLM/scoreendpoint.
For feedback attribution, we set
(wP, wE, wV, wT) = (10,5,1,1) andλ= 0.5 ,
tuned on the training trajectories. For action bal-
ancing, grep actions whose positive has only view
signals have mass 0.5, and all other grep actions,
with patch, edit, test, or mixed signals, have mass
1.0. §5.3 ablates the individual signals.
A.6 Artifact Licenses and Release Scope
Licenses and release scope.Our public release
contains only code and configuration files; it does
not include model weights, training pairs, raw
trajectories, or execution logs. We reviewed the
relevant upstream licenses. OpenHands uses the
MIT license,2and Qwen3-Reranker-0.6B uses
Apache-2.0.3The SWE-rebench OpenHands,
Open-SWE-Traces, and SWE-Hero OpenHands
trajectory datasets are distributed under CC BY
4.0.4Third-party artifacts remain subject to their
2https://github.com/OpenHands/OpenHands/blob/
main/LICENSE
3https://huggingface.co/Qwen/Qwen3-Reranker-0.
6B
4Dataset license declarations: https:
//huggingface.co/datasets/nebius/original licenses and attribution requirements, in-
cluding those of underlying repositories.
SWE-rebench-openhands-trajectories , https:
//huggingface.co/datasets/nvidia/Open-SWE-Traces ,
and https://huggingface.co/datasets/nvidia/
SWE-Hero-openhands-trajectories.
13

B Experimental Details
B.1 Baseline Configurations
All agent-based settings use the OpenHands (Wang
et al., 2025a) scaffold and differ in their repository-
search tool.Grep Onlyreturns matches in grep’s
original order without reranking, expansion, or
deduplication and is the reference for cost com-
parisons.
LocBench v1.We compare single-pass retrievers
with agents that search interactively:
•Single-pass retrieval:
–BM25 Sparse Retrieval(Robertson and
Zaragoza, 2009), an indexed lexical baseline;
–OpenAI Dense Retrieval, using Text-
Embedding-3-Large (OpenAI, 2024b);
–Qwen3 Dense Retrieval, using Qwen3-
Embedding-8B (Zhang et al., 2025c);
–Qwen3 Dense + Rerank (0.6B), which
reranks Qwen3 dense candidates with Qwen3-
Reranker-0.6B (Zhang et al., 2025c);
–SweRank(Reddy et al., 2026), a supervised is-
sue localizer trained from issue–location pairs.
•OpenHands agents:
–Grep Only, the plain-grep baseline defined
above;
–Grep Only (Top-8), which truncates each result
list to its first eight matches without reranking;
–Qwen3 Dense, which replaces grep with a
Qwen3-Embedding-8B search tool;
–AGENTIC-GREP, which combines grep with
the feedback-trained reranker, optional expan-
sion, and cross-turn deduplication.
SWE-bench Verified.We compareGrep Only,
BM25 Search,Qwen3 Dense Search, and
AGENTIC-GREPunder the same OpenHands re-
pair scaffold. BM25 Search and Qwen3 Dense
Search replace grep with indexed sparse retrieval
and Qwen3-Embedding-8B retrieval, respectively.
SweRank + One-Shot Repair(Reddy et al., 2026)
instead passes the predicted locations to one LLM
patch-generation call.
B.2 Metric Definitions and Cost Accounting
LocBench measures localization at the file, module,
and function level. Let Gibe the gold locations for
taski,Lk
ithe top- kretrieved locations, and yi,rthe
relevance of the result at rank r. Accuracy counts a
task as correct only if every gold location appearsin the top-kresults:
Acc @k=1
NNX
i=1I[Gi⊆Lk
i].(6)
NDCG rewards ranking relevant locations higher:
DCG i@k=kX
r=1yi,r
log2(r+ 1),
NDCG @k=1
NNX
i=1DCG i@k
IDCG i@k,(7)
where IDCG i@kis the DCG of the ideal ranking.
We report File@5, Module@10, and Function@10
throughout. Ablations use the same fixed random
subset of 100 LocBench tasks in every setting.
For SWE-bench Verified, resolution is the frac-
tion of tasks whose generated patch passes all exe-
cutable evaluation tests:
Resolution =1
NNX
i=1I[tests(i) = pass].(8)
For agent-based methods, we report estimated
cost per task, total tokens, and model and tool calls.
Single-pass retrievers do not run an agent, so we
do not report agent cost for them. A model call
is one OpenHands LLM invocation; a tool call is
one invocation of the repository-search tool (grep,
AGENTIC-GREP, BM25, or dense search). One
model call can issue several tool calls.
On both benchmarks, cost per task is computed
from API-reported prompt and completion tokens
at thegpt-5.4-mini list price at the time of writ-
ing: $0.75/M input and $4.50/M output tokens5.
We apply the same accounting without prompt-
caching discounts to all methods. This may over-
estimate actual API charges and excludes reranker
compute and latency.
B.3 Agent Configuration
Unless otherwise noted, all agent and patch-
generation calls use gpt-5.4-mini with high rea-
soning effort, served on Microsoft Azure. The
agent may take at most 20 steps on LocBench and
50 turns on SWE-bench Verified.
We replace the default OpenHands SWE-bench
prompt6with a lighter prompt that discourages en-
vironment setup, builds, reproduction scripts, and
5https://openai.com/api/pricing/
6https://github.com/OpenHands/benchmarks/tree/
main/benchmarks/swebench
14

full test-suite runs, so that repository search ac-
counts for more of the difference between settings.
Our SWE-bench scores are controlled comparisons
under this shared lightweight repair policy and are
lower than those of an unrestricted OpenHands
agent.
B.4 Retrieval Implementation
Grep is implemented in Python and searches the
live working tree. Indexed methods follow the pro-
tocol of LocAgent (Chen et al., 2025): BM25, Ope-
nAI dense, Qwen3 dense, and dense-plus-rerank
all index function-level chunks. LocBench pro-
vides these chunks; for SWE-bench, we build them
from the checked-out repository revision before the
agent starts. Qwen3 Dense Search therefore queries
an index built before the trajectory and does not
see the agent’s edits.
For SweRank (Reddy et al., 2026), we use the
7B SWERANKEMBED-LARGEembedder with the
7B SWERANKLLM-SMALLranker.C Agent and Tool Prompts
This appendix gives the prompt templates used
in the OpenHands experiments. Instance-specific
fields are replaced by placeholders such as
<ISSUE> ,<REPO_PATH> , and<MAX_ITERATIONS> .
For tools, we show only the grep and reranked-grep
interfaces.
C.1 LocBench Localization Prompt
LocBench OpenHands localization prompt template
You are solving a LocBench code-localization task. The
issue below describes a bug or requested change.
You do not see the full repository directly; you only see
candidate code chunks returned by the LocBench tools.
Your job is to identify which observed chunks are most
likely to need inspection or modification.
You have at most <MAX_TOOL_STEPS> OpenHands steps total,
including tool calls and the final answer.
Use the early steps for targeted searches; reserve the
last step for the final JSON answer.
Hard rule: your final available step must be a final
answer, not a tool call.
If you are unsure whether another tool call will fit in
the remaining budget, stop searching and return JSON.
If the step budget is exhausted without a final JSON
answer, the task is counted as failed.
On the final step, return the best ranked_chunk_ids
observed so far, even if the ranking is imperfect.
Use targeted searches for function/class names, error
messages, API names, paths, and distinctive terms from
the issue.
You may issue multiple independent grep searches in
parallel in one decision;
do not serialize independent hypotheses just because
results are reranked.
Use include only after observing a relevant path: it
accepts one Python fnmatch
file glob such as'*.py'or'pkg/*.py', not shell brace
expansion or a
comma-separated list. Do not use patterns such as'*.{py,
ts}'; omit include
when unsure. If an include-filtered search is empty,
retry the same pattern
without include before changing the pattern. After
another empty result, prefer
a new distinctive identifier from the issue or observed
code instead of merely
trying broad synonyms.
Finish as soon as you have enough evidence instead of
exhausting the tool budget.
You must not edit files or use filesystem tools.
Only rank candidate chunk ids that appear in tool
observations. Do not invent chunk ids.
Return at most 10 ranked_chunk_ids, ordered from most
likely to least likely.
Return fewer ids if fewer observed chunks are relevant.
Use`locbench_grep`to inspect candidate chunks.
When done, use the finish tool or final message with JSON
only. Do not include prose, Markdown, or explanations:
{"ranked_chunk_ids": ["..."]}
Issue:
<ISSUE>
C.2 SWE-bench Repair Prompt
Our initial SWE-bench prompt was inherited from
the default OpenHands SWE-bench prompt tem-
plate,7but we found that it encouraged substan-
tial effort on environment setup, builds, reproduc-
7https://github.com/OpenHands/benchmarks/blob/
main/benchmarks/swebench/prompts/default.j2
15

tion scripts, and broad tests, which made retrieval-
interface differences harder to isolate. We there-
fore use the following lightweight prompt for the
reported SWE-bench runs.
SWE-bench lightweight repair prompt template
You have access to a Python code repository in <REPO_PATH
>. Consider this SWE-bench issue:
<issue_description>
<ISSUE>
</issue_description>
Implement the minimal non-test code change needed to
satisfy the issue. The test-file changes described by the
issue, if any, are already handled externally; do not
edit tests unless the issue explicitly requires changing
non-generated test support code.
The development environment and dependencies should
already be available. Your budget is at most <
MAX_ITERATIONS> agent iterations, but aim to finish much
earlier.
Work style:
- Start from the issue text and form a compact
localization hypothesis.
- Prefer the available code-localization tools and
focused file reads over broad terminal exploration. If a
specialized retrieval/search tool is available, use it
for code discovery and refine the query or path filter
when evidence is weak.
- Inspect only the code needed to decide and patch.
Prefer small line ranges around likely symbols, error
messages, or ranked results.
- Make a focused patch in the most likely non-test file(s
).
- Verify cheaply if useful, then finish.
Hard limits to avoid wasting tokens and time:
- Do not run broad repository setup, dependency
installation, editable installs, or package builds. In
particular, do not run`pip install -e .`,`python setup.
py build_ext --inplace`,`python -m build`,`tox`, or
broad`pytest`suites.
- Do not run setup/build/install commands merely to make
imports or full tests work. If a targeted check cannot
run because the repository needs a build or missing
dependency, stop that verification path and rely on code
inspection plus a narrow syntax/import check when
possible.
- Do not create a reproduction script unless it is very
small, directly exercises the suspected function, and
avoids package builds or large test discovery. If runtime
dependencies are missing, do not repair/install the
environment and do not spend many turns building
surrogate reproductions. Use at most one small language-
level sanity check, then patch from source evidence and
finish.
- Do not read whole large files or dump large command
output. Avoid recursive`ls`, broad`find`, broad`grep`,
and ad-hoc scripts that print many matches. Prefer
targeted searches, ranked results, and small file views.
- Do not repeatedly search for the same concept. If two
or three good locations agree, inspect and patch instead
of continuing broad exploration.
Allowed checks:
- Small`python -m py_compile path/to/file.py`, syntax
checks, or tiny inline Python snippets that import only
the modified module when this is cheap.
- A single targeted test file/function only if it does
not trigger package build/install and is likely to run
quickly.
-`git diff`and focused file reads for final review.
You may choose the exact approach. If evidence is strong,
patch directly without exhaustive exploration. If
evidence is weak, do one or two focused retrieval/searchrefinements. Your final answer should summarize the
change and any verification performed or intentionally
skipped.
For the reranked-grep SWE-bench variant, the
runner appends the following policy block to the
lightweight repair prompt.
Appended SWE-bench reranked-grep search policy
<reranked_grep_search_policy>
Use`code_rag_grep_reranker`for code localization
instead of raw
grep/rg/find/git-grep. It returns issue-aware ranked
matches to help you quickly locate relevant code; default
calls
return matching lines only. Add context in the same call
only when needed via
`view_top_n`,`before`, and`after`(e.g.`view_top_n=1`,
`before=20`,
`after=40`; at most view_top_n=3, before=40, after=80).
When one terminal grep would search multiple roots, use`
path_filters`in one
reranker call instead of splitting it into several
searches.
Keep searches focused and finish quickly. Do not sweep
many files with large context windows, never set`
view_top_n`above
`expanded_top_k`, and use`use_more_evidence=true`only
when default results
are insufficient. Once evidence is strong and
comprehensive, patch, run a cheap check if useful,
and call the finish tool.
Do not use terminal grep/rg/git-grep for code discovery.
Avoid terminal
sed/head/cat or ad-hoc Python reads just to follow
reranker hits. Avoid search/read loops.
Do not run large builds,`setup.py build_ext`, or broad
test suites; use only
small targeted checks when useful. If project runtime
dependencies are missing,
do not repair/install the environment and do not spend
many turns building
surrogate reproductions. Use at most one small language-
level sanity check,
then patch from source evidence and finish.
</reranked_grep_search_policy>
C.3 Grep and Reranked-Grep Tool Templates
LocBench reranked-grep tool template
Tool name: locbench_grep
Description:
Search a fixed lexical pool of exactly <CANDIDATE_K>
candidates, rerank it, and
return the top <DEFAULT_TOP_K> results by default. Use
use_more_evidence only in
rare cases where those <DEFAULT_TOP_K> results leave
insufficient evidence; it
returns <EXPANDED_TOP_K> reranked results. In nearly all
cases, use the default
<DEFAULT_TOP_K> results. Independent grep calls may be
issued in parallel.
Action fields:
pattern: Regex or literal pattern to search inside the
LocBench candidate corpus.
include: Optional single Python fnmatch file glob, such
as'*.py'or'pkg/*.py'.
Brace expansion and multi-glob syntax are unsupported: do
not use'*.{py,ts}'or
comma-separated extensions; omit include when unsure.
use_more_evidence: Return <EXPANDED_TOP_K> rather than
16

the default
<DEFAULT_TOP_K> reranked results only in rare cases where
the default results
leave insufficient evidence.
Observation:
{"count": <NUMBER_OF_MATCHING_CANDIDATES>, "matches": [
{"chunk_id": "...", "file_path": "...", "symbol":
"...", "start_line": <N>, "end_line": <N>, "match_count":
<N>, "snippet": "..."}
]}
SWE-bench reranked-grep tool template
Tool name: code_rag_grep_reranker
Description:
Search local source files and rerank a fixed lexical pool
of 200 matching lines
using an externally managed vLLM reranker. It returns 8
matches by default;
set use_more_evidence only when 16 matches are needed. By
default the tool
returns ranked matching lines without extra context. To
receive context around
the leading matches in the same call, explicitly set
view_top_n, before, and
after; this replaces terminal combinations such as`grep
... | head`followed
by a small`sed -n`. Search results are ordered by issue-
aware relevance and
may include a compact scope=class/function hint. The tool
never loads a
reranker model in the agent container.
Action fields:
pattern: Optional regular expression. Leave empty to rank
broad code candidates
for the issue.
path_filter: Optional single substring that matching
paths must contain.
path_filters: Optional list of path substrings/search
roots; matches from any
listed root are included. Use it when one terminal grep
would have searched
several roots.
view_top_n: Number of top-ranked matches for which to
include bounded source
context in the same call. The default is 0 (matching
lines only); requests
above expanded_top_k are truncated.
before: Context lines before each viewed match; defaults
to 40 and is capped at
160.
after: Context lines after each viewed match; defaults to
60 and is capped at
160.
use_more_evidence: Return 16 rather than 8 reranked
matches only when the
default evidence is insufficient. Prefer refining pattern
or path filters first.
Observation:
<rank> <path>:<line> scope=<class/function>: <matched
line>
<optional bounded source window or repeat signal>
The structured observation also records:
{"results": [{"path": "...", "line": <N>, "text": "...",
"scope": "..."}], "endpoint": "<VLLM_ENDPOINT>"}
The reranker’s query and candidate format are
described in Appendix A.1.D Case Studies
We present two cases (Table 7). The LocBench
Daskcase compares Grep Only with the full
AGENTIC-GREPand shows how reranking changes
which evidence the agent sees. The SWE-bench
VerifiedDjangocase keeps AGENTIC-GREP’s con-
text management fixed and compares the base
reranker with the feedback-trained reranker, show-
ing how training moves a location that the agent
can edit to the top.
Table 7: Case study summary. Outcome is function-
level accuracy on LocBench and resolution on SWE-
bench Verified; tokens and calls are totals for each task.
Method Outcome Tokens Calls
Model Tool
LocBench: Dask
Grep Only Correct 1.37M 21 23
AGENTIC-GREPCorrect 83.4k 5 12
SWE-bench Verified: Django
Base reranker Unresolved 712.2k 21 11
Feedback-trained Resolved 395.7k 15 6
Case 1: Dask ordering on LocBench.Dask is-
sue 11303 reports a suboptimal task ordering for an
xarray rechunk/groupby/cohorts workload. The rel-
evant code is in Dask’s graph-ordering heuristics,
not in the user-facing groupby call.
Grep Only output
Command grep -R -n –include=’*.py’
"priority" .
Output (top 3)
1.dask/base.py::annotate
matched: All tasks within array A should have priority 100
and be retried 3 times
2.dask/config.py::update
matched: priority: Literal["old", "new", "new-defaults"]
= "new"
3.dask/layers.py::SimpleShuffleLayer.__init__
matched: # We address this by manually setting a high
"priority" to the
AGENTIC-GREPoutput
Command grep-rerank -E "critical
path|crit_path|
reachable_hull|runnable|ready"
dask/order.py
Output (top 3)
1.dask/order.py::order._build_get_targetscore 0.790
matched: # We’re not considering runnable_hull because if
there was a
2.dask/order.py::order._build_get_target.get_targetscore
0.790
matched: # We’re not considering runnable_hull because if
there was a
3.dask/order.py::order.add_to_resultscore 0.688
matched:nonlocal crit_path_counter
17

Both searches target task ordering, but they
return very different evidence. Grep Only re-
turns files that merely contain the word “prior-
ity”, such as annotations, configuration updates,
and shuffle priorities. The AGENTIC-GREPsearch
is narrower but still matches several locations in
dask/order.py , and the reranker places target se-
lection, runnable-set handling, and result construc-
tion above less central helpers. The agent can then
inspect the scheduler’s decision points directly in-
stead of spending turns on unrelated matches, and
it finishes with 83.4k instead of 1.37M tokens. The
two agents issue different queries, so this compari-
son shows the effect on the whole trajectory rather
than a controlled comparison of the ranking of a
single query.
Case 2: Django window functions on SWE-
bench Verified.Django issue 13449 reports that
Lag() over aDecimalField crashes on SQLite.
Lagidentifies the failing feature, but the fix belongs
in the SQLite-specific compilation step, where the
numeric result of the window expression must be
cast without casting the inner expression too early.
With the base reranker, the top re-
sult is the declaration of Lag. With the
feedback-trained reranker, the top result is
SQLiteNumericMixin.as_sqlite , which already
implements the SQLite-specific numeric cast. The
agent adapts this existing mechanism, resolves
the issue, and uses 44.4% fewer tokens than the
base-reranker run, which fails. The two runs issue
different first queries, so this case does not isolate
the effect of the reranker weights; it illustrates the
end-to-end behavior of the agent with the trained
reranker.
18