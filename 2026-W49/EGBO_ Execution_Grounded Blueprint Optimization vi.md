# EGBO: Execution-Grounded Blueprint Optimization via Reinforcement Learning for RAG

**Authors**: Yujun Lin, Pengfei Jiao, Dalin Zhang, Yuling Wang

**Published**: 2026-12-01 07:43:49

**PDF URL**: [https://arxiv.org/pdf/2612.01200v1](https://arxiv.org/pdf/2612.01200v1)

## Abstract
Retrieval-augmented generation (RAG) depends on effective use of retrieved evidence. Once evidence availability is fixed, how that evidence is organized becomes a distinct, reasoner-dependent optimization target. We hold retrieved evidence and the downstream reasoner fixed, optimizing only a compact planner that generates structured reasoning blueprints. Useful blueprints are non-unique, making single-reference supervision incomplete, while evaluating each rollout requires costly frozen-reasoner execution. We propose Execution-Grounded Blueprint Optimization (EGBO), an RL framework that decouples one-time execution calibration from repeated policy optimization. Before RL, an SFT-initialized planner samples candidate blueprints for each training question; the frozen reasoner executes each candidate once, and the realized utilities form a static, question-local cache. During RL, question-local similarity matching transfers these cached utilities to new rollouts as an execution-grounded proxy reward, combined with task and structure signals under standard GRPO. This design updates only the planner and requires no additional reasoner calls inside the policy-optimization loop. Across six QA datasets and two frozen reasoners, EGBO achieves the strongest aggregate performance among the evaluated RAG pipelines and improves macro-average EM and F1 over the strictly matched Base-GRPO control under both reasoners. Under controlled HotpotQA distractor injection, EGBO maintains higher answer accuracy and produces shorter complete planner outputs. At ten distractors, automatic reference-alignment diagnostics detect fewer positive distractor references for EGBO than Base-GRPO (0.86 vs. 2.33 per example), with high annotated support-chain retention (0.980 vs. 0.991). These observations concern complete blueprints, which include planner-generated answers as well as structured evidence.

## Full Text


<!-- PDF content starts -->

EGBO: Execution-Grounded Blueprint Optimization via
Reinforcement Learning for RAG†
Yujun Lin
School of Cyberspace
Hangzhou Dianzi University
Hangzhou, Zhejiang, China
24270531@hdu.edu.cnPengfei Jiao
School of Cyberspace
Hangzhou Dianzi University
Hangzhou, Zhejiang, China
Zhejiang Provincial Key Laboratory for Sensitive Data
Security Protection and Confidentiality Management
Hangzhou, Zhejiang, China
pjiao@hdu.edu.cn
Dalin Zhang
Hangzhou Dianzi University
Hangzhou, Zhejiang, China
zhangdalin@hdu.edu.cnYuling Wang*
School of Cyberspace
Hangzhou Dianzi University
Hangzhou, Zhejiang, China
Zhejiang Provincial Key Laboratory for Sensitive Data
Security Protection and Confidentiality Management
Hangzhou, Zhejiang, China
wangyl0612@hdu.edu.cn
Abstract
Retrieval-augmented generation (RAG) improves knowledge inten-
sive question answering by grounding language-model answers in
retrieved evidence. Yet retrieving the necessary evidence does not
guarantee its effective downstream use. Once evidence availability
is fixed, how that evidence is organized becomes a distinct, reasoner-
dependent optimization target. We study this post-retrieval problem
by holding both the retrieved evidence and downstream reasoner
fixed and optimizing only a compact planner that generates struc-
tured reasoning blueprints. This formulation poses two challenges:
useful blueprints are non-unique, making single-reference super-
vision incomplete, while evaluating every rollout by its realized
answer utility requires a costly frozen-reasoner execution. We pro-
pose Execution-Grounded Blueprint Optimization (EGBO), an RL
framework that decouples one-time execution calibration from re-
peated policy optimization. Before RL, an SFT-initialized planner
samples candidate blueprints for each training question; the frozen
reasoner executes each candidate once, and the realized utilities
form a static, question-local cache. During RL, question-local sim-
ilarity matching transfers these cached utilities to new rollouts
as an execution-grounded proxy reward, combined with task and
structure signals under standard GRPO. This design updates only
the planner and requires no additional reasoner calls inside the
policy-optimization loop. Across six QA datasets and two frozen
reasoners, EGBO achieves the strongest aggregate performance
among the evaluated RAG pipelines and improves macro-average
EM and F1 over the strictly matched Base-GRPO control under both
reasoners. Under controlled HotpotQA distractor injection, EGBO
maintains higher answer accuracy and produces shorter complete
planner outputs. At ten distractors, automatic reference-alignment
diagnostics detect fewer positive distractor references for EGBO
∗Corresponding author
†Author accepted manuscript. Accepted at WSDM 2027 (Main Track).than Base-GRPO (0.86 vs. 2.33 per example), with high annotated
support-chain retention (0.980 vs. 0.991). These observations con-
cern complete blueprints, which include planner-generated answers
as well as structured evidence.
CCS Concepts
•Information systems →Information retrieval;•Computing
methodologies→Natural language processing.
Keywords
Retrieval-Augmented Generation, Multi-hop Question Answering,
Reinforcement Learning
1 Introduction
Retrieval-augmented generation (RAG) has become a central para-
digm for knowledge-intensive tasks by grounding language-model
responses in external evidence [ 7,19]. Yet retrieving the neces-
sary evidence does not guarantee that a downstream reasoner can
use it effectively. This distinction is especially consequential in
multi-document question answering, where relevant facts are dis-
tributed across documents and must be connected into a coherent
reasoning chain [ 34,43]. Even when all required facts are present,
their placement within the context can materially affect whether
language models use them [ 22]. Retrieval therefore determines ev-
idence availability, but not downstream usability: answer quality
also depends on how the retrieved evidence is organized for the
particular reasoner that consumes it.
Most RAG research improves either evidence acquisition or post-
retrieval context refinement. Evidence-acquisition methods alter
what enters the context through iterative retrieval, adaptive re-
trieval, or reasoning-guided search [ 11,13,29,35]. Post-retrieval
methods instead transform the retrieved candidate pool through
reranking and selection, evidence extraction, or context pruning
1
arXiv:2612.01200v1  [cs.IR]  1 Dec 2026

Lin et al.
and compression [ 6,10,25,41]. Although effective, these meth-
ods primarily determine what evidence reaches the reasoner, not
how fixed evidence should be organized for it. This motivates a
complementary post-retrieval problem: how can we organize fixed
evidence into a reasoning blueprint that exposes cross-document
dependencies and better supports downstream reasoning?
We cast blueprint generation as policy optimization. Conditioned
on a question and its fixed evidence, a planner decides which facts to
emphasize, which cross-document dependencies to expose, and how
to order them for downstream composition. Prior work on inter-
mediate reasoning traces suggests that explicit reasoning structure
can shape language-model behavior [ 17,37,44]. Outcome-based
reinforcement learning (RL) is particularly suitable because it can
reward any blueprint that induces high downstream utility, without
prescribing a single canonical realization [ 30]. Existing RL-for-RAG
methods, however, largely optimize retrieval or ranking, often al-
lowing policy updates to change the evidence available during
reasoning [ 15,47]. They therefore do not isolate post-retrieval
organization as an optimization target. We ask:Can RL optimize
reasoning blueprints while holding both the retrieved evidence and
downstream reasoner fixed?To study this question under controlled
conditions, we optimize only a compact blueprint planner, keeping
evidence availability and reasoner capacity unchanged.
This controlled formulation poses two challenges.First, useful
blueprints are non-unique, complicating reward design.Multiple evi-
dence orderings, dependency descriptions, and reasoning decom-
positions may support the same answer, while their ordering can
itself affect model behavior [ 4]. Supervised imitation can initialize
the planner from a reference blueprint, but cannot cover alterna-
tive valid realizations or determine which best serves the frozen
reasoner. Blueprint quality must therefore be assessed through its
downstream utility.Second, measuring this utility is costly.Direct
evaluation requires the frozen reasoner to execute every sampled
blueprint and generate an answer, introducing repeated reasoner
calls inside the RL loop. The central technical problem is thus to
transfer a finite set of observed execution outcomes to new policy
rollouts without invoking the reasoner during policy optimization.
To address these challenges, we propose Execution- Grounded
Blueprint Optimization (EGBO), an RL framework that decouples
the collection of execution feedback from repeated policy opti-
mization. Before RL, the supervised planner samples a finite set
of candidate blueprints for each training question; the frozen rea-
soner executes each candidate once, and the realized utilities form a
static, question-local cache. During RL, each new rollout is matched
against cached blueprints for the same question, and their similarity-
weighted utilities provide an execution-grounded proxy reward.
Combined with planner-side task and structure signals, this reward
is optimized using standard GRPO. The cache remains read-only,
only the compact planner is updated, and no additional reasoner
calls occur inside the policy-optimization loop. At inference, nei-
ther the cache nor the reward machinery is used. Across six QA
datasets and two frozen reasoners, EGBO achieves the strongest
aggregate performance among the evaluated RAG pipelines. Under
strictly matched settings, it improves macro-average EM and F1
over Base-GRPO for both reasoners. Additional analyses show that
EGBO retains its advantage as distractors increase and produces
more compact planner outputs with fewer distractor referenceswhile preserving near-complete support-chain coverage. Our con-
tributions are summarized as follows:
•We formulate reasoning-blueprint generation as a distinct,
reasoner-dependent post-retrieval optimization problem,
separating evidence availability from its organization for
downstream reasoning.
•We propose EGBO, which decouples execution calibration
from policy optimization through a static, question-local
cache and similarity-based execution proxies, requiring no
additional reasoner calls inside the RL loop.
•Across six QA datasets and two frozen reasoners, EGBO
achieves the strongest aggregate performance among the
evaluated RAG pipelines and consistently improves over the
strictly matched Base-GRPO control. Controlled distractor
experiments and planner-output diagnostics further reveal
an advantage under retrieval noise and patterns consistent
with more selective evidence organization.
2 Related Work
2.1 Retrieval-Augmented Generation
Retrieval-augmented generation (RAG) grounds language-model
outputs in non-parametric evidence retrieved from external cor-
pora [ 19]. Early RAG systems typically retrieve a fixed number
of passages in a single step and directly condition answer gener-
ation on the resulting context. Subsequent work makes evidence
acquisition more adaptive to the question and the evolving gen-
eration state. Active and adaptive RAG methods determine when
retrieval is necessary or select retrieval strategies according to
question complexity [ 5,11,13]. Self-RAG jointly learns to retrieve,
generate, and critique through reflection tokens, whereas CRAG
evaluates retrieval quality and triggers corrective retrieval actions
when the initial evidence is unreliable [ 1,42]. For multi-hop ques-
tions, iterative systems alternate question decomposition, retrieval,
and intermediate reasoning [ 8], while graph-based approaches ex-
pose entity relations and cross-document connectivity to support
structured evidence acquisition [ 14,23]. These methods primarily
improve which evidence becomes available to the generator. A com-
plementary line of work focuses on processing retrieved candidates
before generation. RankRAG instruction-tunes a single model for
both context ranking and answer generation [ 45]. RECOMP learns
extractive or abstractive compressors according to downstream
task utility [ 41], while LongLLMLingua and LLMLingua-2 reduce
context length through query-aware or task-agnostic prompt com-
pression [ 12,25]. Provence combines context pruning with optional
reranking to remove irrelevant passages [ 6]. Rather than preserving
a textual context, COCOM and FlexRAG encode retrieved evidence
into compact learned representations that can be consumed by
the generator [ 28,38]. Collectively, these approaches improve con-
text quality or efficiency through ranking, selection, compression,
or representation learning. Other methods construct reasoning-
oriented textual intermediates. Chain-of-Note produces document-
level notes to mitigate retrieval noise [ 44]; RankCoT refines candi-
date reasoning traces using retrieved passages [ 39]; and Ext2Gen
aligns sentence extraction with answer generation to balance evi-
dence precision and coverage [ 31]. These methods demonstrate the
value of reasoning-oriented context transformation, yet leave open
2

EGBO: Execution-Grounded Blueprint Optimization via Reinforcement Learning for RAG
a distinct post-retrieval problem: how to organize an unchanged ev-
idence set for a fixed reasoner according to the downstream utility
that organization actually induces.
2.2 Reinforcement Learning for RAG
Reinforcement learning has been applied across the RAG pipeline,
with different methods optimizing different control points. One
line of work improves individual components using task-specific
feedback. At the generation stage, Trustworthy Alignment trains
the answer model to prioritize contextual evidence over conflicting
parametric knowledge [ 46]. At the retrieval stage, Rank-R1 learns a
reasoning-based reranker from relevance supervision [ 47], whereas
BAR-RAG uses downstream feedback to train a generator-aware
evidence selector [ 33]. A second line of work treats retrieval it-
self as part of a sequential decision process. Search-R1 learns to
issue multiple queries from answer-level rewards [ 15]; R1-Searcher
first incentivizes valid retrieval behavior and then optimizes an-
swer correctness [ 32]; and ReSearch uses GRPO to learn when and
how to retrieve without supervised reasoning traces [ 3]. Because
terminal rewards provide coarse supervision for long retrieval–
reasoning trajectories, R3-RAG supplements answer correctness
with relevance-based verification of intermediate retrievals [ 21],
while ProRAG further employs a learned process reward model
to evaluate intermediate retrieval and reasoning steps alongside
global outcomes [ 36]. Taken together, these methods use RL to adapt
the generator, select evidence, or control an evolving retrieval–
reasoning trajectory. EGBO isolates a complementary optimization
problem: with both the retrieved evidence and downstream rea-
soner fixed, it learns only how to organize the available evidence
through an intermediate blueprint policy, supervised by the utility
realized by the frozen reasoner.
3 Problem Formulation
Blueprint Planning for RAG.For each question 𝑞, a retrieval
pipelineRreturns a ranked sequence of𝐾documents:
𝐷𝑞=R(𝑞)=(𝑑 1,...,𝑑𝐾).(1)
A conventional RAG pipeline directly presents the retrieved docu-
ments to a downstream reasoner, producing:
ˆ𝑎RAG=𝜋𝑅(𝑞,𝐷𝑞).(2)
We instead introduce a trainable blueprint planner between re-
trieval and answer generation. Once 𝐷𝑞has been retrieved, it is
held fixed: the planner cannot issue additional queries, and neither
the retrieval pipeline nor the downstream reasoner is updated. Con-
ditioned on the question and fixed evidence, the planner generates
a complete blueprint:
𝐵∼𝜋𝜃(·|𝑞,𝐷𝑞).(3)
The complete blueprint 𝐵serves as a unified input to the reasoner,
organizing document-linked evidence, cross-document dependen-
cies, reasoning order, and selective evidence use while including
the planner-side answer. When needed, reward-specific fields are
deterministically parsed from this same output.
The frozen reasoner receives the question and the complete
blueprint:
ˆ𝑎=𝜋𝑅(𝑞,𝐵).(4)The resulting pipeline is:
𝑞R−→𝐷𝑞,(𝑞,𝐷 𝑞)𝜋𝜃−−→𝐵,(𝑞,𝐵)𝜋𝑅
−−→ ˆ𝑎.(5)
This formulation holds evidence availability and reasoner parame-
ters fixed and treats post-retrieval blueprint planning as the sole
trainable stage. Because the reasoner executes the complete blue-
print, the downstream outcome evaluates the full planner-generated
interface, rather than an isolated plan component.
Execution-Grounded Objective.We assess a blueprint by the an-
swer produced by the frozen reasoner. Let A𝑞denote the accepted
answer aliases for question𝑞. The realized execution utility is:
𝑈exec(𝐵;𝑞)=1
2EM( ˆ𝑎,A𝑞)+1
2F1(ˆ𝑎,A𝑞),(6)
where ˆ𝑎=𝜋𝑅(𝑞,𝐵) and each metric takes the maximum score
over the accepted aliases. This quantity is an observed downstream
outcome obtained by actually executing the complete blueprint
with the frozen reasoner. The ideal planner objective maximizes
expected execution utility:
𝐽exec(𝜃)=E𝑞∼Q train
E𝐵∼𝜋𝜃(·|𝑞,𝐷 𝑞)[𝑈exec(𝐵;𝑞)]
,(7)
whereQtrainis the empirical training-question distribution. Because
utility is determined by downstream outcomes, the objective admits
multiple effective blueprints without prescribing a canonical target.
Practical Barriers.Operationalizing this objective poses two chal-
lenges. Single-reference imitation provides incomplete supervision
over the non-unique blueprint space, whereas direct evaluation
requires a frozen-reasoner execution for every rollout. EGBO ad-
dresses both by collecting a finite set of realized outcomes before
RL and transferring them to rollouts during policy optimization.
4 Method
Figure 1 provides an overview of EGBO. The method follows three
stages. We first initialize a structured blueprint planner through
supervised fine-tuning. We then execute a finite set of complete
blueprints with the frozen reasoner and reuse their realized out-
comes to construct an execution-grounded planner reward. Finally,
we optimize the planner using standard GRPO. The central design
is to separate one-time execution calibration from repeated policy
updates: EGBO changes the reward supervision supplied to GRPO,
rather than its policy-update rule.
4.1 Blueprint Planner Initialization
Before execution-grounded optimization, the planner must reliably
produce valid, task-relevant blueprints. Supervised demonstrations
establish task competence and output structure but cannot cap-
ture the non-unique blueprint space or identify which realizations
best serve the frozen reasoner. We therefore use filtered teacher
trajectories to initialize the candidate distribution, leaving reasoner-
dependent preferences to execution-grounded optimization.
Teacher-Trajectory Synthesis.We construct supervised data
from filtered teacher-generated trajectories that follow the com-
plete blueprint format. Each trajectory provides a unified reasoning
interface containing document-linked reasoning, evidence organi-
zation, and the required planner-side answer. These trajectories
provide task and format demonstrations; they are not execution-
grounded labels and do not prescribe a unique optimal blueprint.
3

Lin et al.
Q:What is the capital ofthecountry
where theEiffel Tower islocated?
Offline Execution Calibration
PlannerB(1)
B(2)
B(Gc)
Cached  Blueprint Policy Optimization2
Matching
Static Utility Cache
Planner Blueprint Key
B(1)Reasoner Execution UtilityStructure
RewardOutcome
RewardCalibration
RewardExecuted Utility
Reward Model
GRPO Training
One-time Reasoner Execution
Retriever
Doc1: The Eiffel Tower is located in Paris, France.
Doc2: Paris is the  capital of France.
Doc3: Lyon  is a major  city and  capital.
Standard
 Evidence
-
enhanced
 RAG
Pipeline
EGBO
RAG
Pipeline
Answer:
Lyon
Evidence
 Set
Reasoner
Planner
Blueprint
ReasonerAnswer:
Paris
Execution
 -
Grounded Reinforcement Learning OptimizationWhy Blueprint Organization Matters
Query
 +
Docs
Query
 +
Docs
Reasoner
Blueprint
Static Utility Cache
Planner𝑂1Rollouts
𝑂2
𝑂3
𝑂4
Q
uery
ݎ1Rewards
ݎ2
ݎ3
ݎ41
Query
 +
Docs
B(2)
…Processor
French former?
Figure 1: Overview of EGBO. Top: With retrieved evidence and the reasoner fixed, EGBO learns a planner that organizes evidence
into a question-conditioned blueprint for downstream reasoning. Bottom: Candidate blueprints are first executed once to build
a static, question-local utility cache. During GRPO, token-level F1 matching transfers cached utilities to new rollouts as an
execution-grounded proxy reward, combined with planner-side task and structure rewards. Only the planner is updated; the
cache and reasoner remain fixed, with no reasoner calls inside the optimization loop.
SFT Warm Start.Let DSFTdenote the filtered teacher-trajectory
dataset. Each complete blueprint 𝐵★
𝑗is serialized into 𝐿𝑗tokens
(𝑏★
𝑗,1,...,𝑏★
𝑗,𝐿𝑗). We initialize the planner by minimizing the autore-
gressive negative log-likelihood:
LSFT(𝜃)=−1
|DSFT||DSFT|∑︁
𝑗=1𝐿𝑗∑︁
ℓ=1log𝜋𝜃
𝑏★
𝑗,ℓ|𝑞𝑗,𝐷𝑞𝑗,𝑏★
𝑗,<ℓ
.(8)
This objective yields the initial policy 𝜋𝜃0, providing a structured
and task-aware distribution for candidate sampling. It teaches
blueprint format and task competence but neither distinguishes
among valid realizations nor evaluates their execution utility 𝑈exec.
Throughout SFT, only 𝜃is updated; the retrieval pipeline Rand
downstream reasoner𝜋𝑅remain fixed.
4.2 Execution-Grounded Blueprint Reward
Approximating the ideal objective without per-rollout reasoner
execution requires extending finite offline outcomes to an evolving
blueprint policy. EGBO executes a finite candidate set before RL,
stores the realized outcomes in static question-local caches, and
transfers their utilities to new rollouts through question-local simi-
larity. The resulting proxy is combined with supporting task and
structure signals to form the complete planner reward.Offline Execution Calibration.For each training question 𝑞𝑗,
the initialized planner samples𝐺 𝑐complete candidate blueprints:
𝐵(𝑔)
𝑗∼𝜋𝜃0(·|𝑞𝑗,𝐷𝑞𝑗), 𝑔=1,...,𝐺 𝑐.(9)
Each complete candidate is executed once by the frozen reasoner:
ˆ𝑎(𝑔)
𝑗=𝜋𝑅(𝑞𝑗,𝐵(𝑔)
𝑗), 𝑢(𝑔)
𝑗=𝑈 exec(𝐵(𝑔)
𝑗;𝑞𝑗).(10)
Thus,𝑢(𝑔)
𝑗records the realized downstream utility of the complete
blueprint𝐵(𝑔)
𝑗. The candidates provide multiple execution-scored
anchors per question without prescribing a canonical blueprint.
Static Question-Local Cache.For matching, we deterministically
extract the structured reasoning view from each complete blueprint:
𝑏(𝑔)
𝑗=E bp(𝐵(𝑔)
𝑗),C𝑗=n
𝑏(𝑔)
𝑗,𝑢(𝑔)
𝑗o𝐺𝑐
𝑔=1.(11)
This extraction does not define a separate planner output: 𝑏(𝑔)
𝑗is
only the view used for cache matching, whereas 𝑢(𝑔)
𝑗is obtained by
executing the corresponding complete blueprint 𝐵(𝑔)
𝑗. Each cache
C𝑗is written once before reinforcement learning and remains static,
question-local, and read-only thereafter.
Question-Local Utility Transfer.During policy optimization, the
current planner samples a group of complete blueprint rollouts:
𝐵(𝑟)
𝑗∼𝜋𝜃(·|𝑞𝑗,𝐷𝑞𝑗), 𝑟=1,...,𝐺 𝑟.(12)
4

EGBO: Execution-Grounded Blueprint Optimization via Reinforcement Learning for RAG
For reward computation, we parse the matching view and answer
field from the same complete blueprint:
𝑏(𝑟)
𝑗=E bp(𝐵(𝑟)
𝑗), 𝑎(𝑟)
𝑗=E ans(𝐵(𝑟)
𝑗).(13)
The former is used only for cache matching, while the latter supplies
the planner-side task signal. Each rollout is compared only with
cached anchors for the same question:
𝑠(𝑟,𝑔)
𝑗=Sim
𝑏(𝑟)
𝑗,𝑏(𝑔)
𝑗
,(14)
where Simis token-level F1 computed using normalized multiset
token overlap. Given a fixed threshold 𝜏, we select the strongest
eligible similarity-discounted utility:
𝑚(𝑟)
𝑗=maxn
𝑠(𝑟,𝑔)
𝑗𝑢(𝑔)
𝑗:𝑠(𝑟,𝑔)
𝑗≥𝜏o
∪{0}
.(15)
Let the mean cached utility for question𝑞 𝑗be:
¯𝑢𝑗=1
𝐺𝑐𝐺𝑐∑︁
𝑔=1𝑢(𝑔)
𝑗.(16)
The execution-grounded proxy reward is then:
𝑟(𝑟)
calib,𝑗= 
clip[0,1]
𝑚(𝑟)
𝑗
, 𝑚(𝑟)
𝑗>0,
clip[0,1] ¯𝑢𝑗, 𝑚(𝑟)
𝑗=0.(17)
The fallback applies when no eligible anchor yields a positive
similarity-weighted utility. Although the source values are realized
frozen-reasoner outcomes, their assignment to an unexecuted roll-
out is similarity based. Accordingly, 𝑟calibis an execution-grounded
proxy reward, not the true execution utility of the current rollout.
Task and Structure Supervision.The complete planner reward
additionally retains the task and format signals used to train a valid
blueprint interface. Let A𝑗denote the accepted answer aliases for
𝑞𝑗. The planner-side task reward is:
𝑟(𝑟)
acc,𝑗=1
2EM(𝑎(𝑟)
𝑗,A𝑗)+1
2F1(𝑎(𝑟)
𝑗,A𝑗).(18)
The structure reward 𝑟(𝑟)
str,𝑗checks the expected reasoning delim-
iters, a non-empty parsed reasoning view, at least two numbered
reasoning steps, and the required answer marker. These two signals
provide supporting task and interface supervision rather than the
execution-grounded contribution of EGBO.
Complete Planner Reward.At training step 𝑡, the three signals
are combined as:
𝑟(𝑟)
𝑡,𝑗=𝜆calib(𝑡)𝑟(𝑟)
calib,𝑗+𝜆acc(𝑡)𝑟(𝑟)
acc,𝑗+𝜆str(𝑡)𝑟(𝑟)
str,𝑗.(19)
During the initial warm-up 𝑡≤𝑇𝑤, we set𝜆calib(𝑡)= 0and optimize
the task and structure signals. For 𝑡>𝑇𝑤, the execution-grounded
proxy is activated. Therefore, the realized utility 𝑈exec, the trans-
ferred proxy 𝑟calib, and the complete planner reward 𝑟𝑡represent
three distinct levels of supervision.
4.3 Blueprint Policy Optimization
Given the constructed reward, EGBO optimizes the planner with
standard GRPO while preserving the fixed-evidence pipeline. GRPO
compares only current-policy rollouts, while cached candidates
remain fixed reward anchors outside the comparison groups; only
planner parameters are updated, and no additional frozen-reasoner
executions occur within the optimization loop.Group-Relative Policy Update.For each question 𝑞𝑗, the𝐺𝑟
current-policy rollouts in Equation 12 form a GRPO comparison
group. Standard GRPO converts their complete rewards {𝑟(𝑟)
𝑡,𝑗}𝐺𝑟
𝑟=1
into group-relative advantages and applies its standard policy-
update objective. EGBO therefore augments GRPO with execution-
grounded reward supervision while retaining the original optimizer
and update rule. The rollout index 𝑟=1,...,𝐺𝑟refers to samples
from the evolving policy, whereas 𝑔=1,...,𝐺𝑐indexes the fixed
candidates used for cache construction. The cached candidates are
reward anchors and do not participate in the online GRPO compar-
ison group.
Optimization Boundary.Only the planner parameters 𝜃receive
gradients. The retrieval pipeline, downstream reasoner, execution
caches, output parsers, similarity computation, and reward func-
tions remain fixed. Cached execution outcomes influence learning
only through Equation 19; no additional frozen-reasoner calls are
introduced inside the GRPO loop.
Training and Inference.During training, the SFT-initialized plan-
ner first generates cache candidates, each of which is executed
once by the frozen reasoner. The resulting caches remain read-only
throughout GRPO, during which gold answer aliases are used only
for training rewards and only the planner is updated.
At inference, the optimized planner 𝜋𝜃★generates a complete
blueprint and the frozen reasoner executes it:
𝐵∼𝜋𝜃★(·|𝑞,𝐷𝑞), ˆ𝑎=𝜋𝑅(𝑞,𝐵).(20)
The training cache, gold answers, similarity computation, and re-
ward functions are unused, and all parameters remain fixed.
5 Experiments
Our experiments address four questions:(Q1)How does EGBO
compare with representative RAG pipelines and the matched GRPO
control?(Q2)How does execution-grounded supervision shape
reward dynamics?(Q3)How robust is EGBO to controlled retrieval
noise, and what evidence-reference patterns accompany this ro-
bustness?(Q4)How does execution-grounded optimization affect
planner-output compactness?
5.1 Experimental Setup
Training Data.We construct both training stages from the training
splits of HotpotQA [ 43], 2WikiMultiHopQA [ 9], and MuSiQue [ 34].
For supervised initialization, we sample 150 questions per dataset
and retain 450 filtered teacher-generated trajectories. For GRPO,
we sample a disjoint set of 1,000 additional questions per dataset,
yielding 3,000 optimization questions. Within each stage, examples
from the three datasets are pooled and shuffled.
Evaluation Datasets.We evaluate on six QA benchmarks, using
1,000 questions from each. HotpotQA [ 43], 2WikiMultiHopQA [ 9],
and MuSiQue [ 34] represent multi-hop QA tasks requiring evidence
composition. Following GFM-RAG [ 23], we use its correspond-
ing fixed 1,000-question manifests for these benchmarks. Natural
Questions [ 18], TriviaQA [ 16], and PopQA [ 24] cover open-domain
factual QA using their predefined 1,000-question evaluation mani-
fests. The main comparison spans all six datasets; planner-scale and
retrieval-pipeline analyses use the three multi-hop benchmarks.
5

Lin et al.
2Wiki HotpotQA MuSiQue NQ PopQA TriviaQAAvg.
Method EM F1 EM F1 EM F1 EM F1 EM F1 EM F1 EM F1
Qwen3.5-0.8B Reasoner
Raw RAG 0.221 0.270 0.312 0.411 0.071 0.145 0.288 0.389 0.348 0.394 0.301 0.384 0.257 0.332
BGE-Reranker 0.223 0.270 0.312 0.410 0.081 0.151 0.323 0.4210.3910.442 0.345 0.442 0.279 0.356
Provence 0.208 0.253 0.296 0.388 0.077 0.136 0.306 0.406 0.345 0.394 0.383 0.464 0.269 0.340
RECOMP-Ext. 0.212 0.261 0.278 0.361 0.067 0.137 0.269 0.360 0.322 0.366 0.296 0.375 0.241 0.310
LLMLingua-2 0.198 0.231 0.206 0.291 0.036 0.105 0.211 0.301 0.266 0.312 0.251 0.325 0.195 0.261
Base-GRPO 0.329 0.405 0.425 0.564 0.134 0.2330.344 0.469 0.389 0.4520.469 0.564 0.348 0.448
EGBO (Ours)0.443 0.501 0.486 0.595 0.1460.229 0.357 0.477 0.3910.447 0.4730.562 0.383 0.468
Qwen3-1.7B Reasoner
Raw RAG 0.181 0.221 0.281 0.368 0.068 0.118 0.353 0.439 0.327 0.361 0.336 0.396 0.258 0.317
BGE-Reranker 0.147 0.177 0.285 0.376 0.073 0.1250.3770.462 0.4030.439 0.412 0.494 0.283 0.346
Provence 0.171 0.200 0.262 0.350 0.074 0.123 0.339 0.427 0.346 0.378 0.418 0.506 0.268 0.331
RECOMP-Ext. 0.151 0.181 0.237 0.318 0.072 0.123 0.299 0.380 0.300 0.340 0.361 0.441 0.237 0.297
LLMLingua-2 0.134 0.176 0.188 0.271 0.064 0.111 0.255 0.341 0.269 0.311 0.295 0.372 0.201 0.264
Base-GRPO 0.339 0.394 0.447 0.571 0.133 0.215 0.348 0.470 0.356 0.428 0.463 0.557 0.348 0.439
EGBO (Ours)0.436 0.495 0.481 0.586 0.154 0.2350.374 0.4880.391 0.458 0.491 0.579 0.388 0.474
Table 1: Post-retrieval QA performance under two frozen answer reasoners. Macro Avg. denotes the six-dataset macro average
over EM/F1. Bold and underline denote the best and second-best values within each reasoner block, respectively. Fixed processors
transform a frozen Top-20 pool, whereas Raw and the blueprint methods use the original Top-5.
Baselines.We compare EGBO with Raw, BGE-Reranker [ 2,20],
RECOMP-Extractive [ 41], Provence [ 6], LLMLingua-2 [ 25] and
Base-GRPO. The first five provide cross-family references span-
ning unprocessed retrieval, reranking, and context processing. For
the main comparison, we construct a single retrieval index using
BAAI/bge-base-en-v1.5 [ 40], precompute a ranked candidate list
for each question, and hold the resulting rankings fixed. Raw for-
wards the original Top-5 retrieved documents. The post-retrieval
processors receive a fixed Top-20 candidate pool: BGE-Reranker
reranks this pool using BAAI/bge-reranker-v2-m3 [ 2,20] and for-
wards its Top-5 documents, whereas RECOMP-Extractive, Provence,
and LLMLingua-2 process the same pool following their respective
procedures. Base-GRPO and EGBO instead operate directly on the
original Top-5 documents. Because input protocols differ across
method families, these results provide contextual pipeline-level
comparisons rather than identical-input controls. Base-GRPO is the
strictly matched control, differing from EGBO only in the omission
of the execution-grounded proxy reward (𝑟calib). The two methods
share the planner architecture, SFT initialization, GRPO training
questions, fixed retrieved evidence, frozen answer reasoner, roll-
out configuration, policy-update budget, and optimization settings.
This comparison isolates the contribution of EGBO’s execution-
grounded proxy supervision.
Metrics.Following standard QA evaluation [ 43], we report Exact
Match (EM) and answer-level token F1. For questions with multiple
accepted answer aliases, both metrics take the maximum score overaliases after canonical normalization. Empty or failed predictions
remain in the 1,000-question denominator and receive zero credit.
Implementation Details.Both Base-GRPO and EGBO use Qwen3-
1.7B [ 26] as the trainable blueprint planner in the main comparison,
while the planner-scale analysis compares Qwen3-0.6B and Qwen3-
1.7B. We evaluate with frozen Qwen3.5-0.8B [ 27] and Qwen3-1.7B
reasoners. Retrieval results are precomputed and fixed: NaiveRAG
builds Top-20 candidate lists from 512-token chunks with 50-token
overlap using LlamaIndex VectorStoreIndex , the SimpleVector
Store backend, and BAAI/bge-base-en-v1.5 embeddings, whereas
GFM-RAG follows its original configuration [ 23]; both pipelines
provide the Top-5 documents to the planner. EGBO samples 𝐺𝑐=6
candidate blueprints per question to construct the read-only cache,
uses rollout groups of size 𝐺𝑟=6, and sets the matching thresh-
old to𝜏= 0.15. For the first 𝑇𝑤=100updates, the reward is
0.70𝑟acc+0.30𝑟str; thereafter, it becomes0 .20𝑟calib+0.77𝑟acc+0.03𝑟str.
Throughout GRPO, the retrieval outputs, reasoner, and execution
cache remain fixed, and only the blueprint planner is updated.
5.2 Main Results (Q1)
Table 1 reports the six-dataset comparison under two frozen an-
swer reasoners, while Figure 2 examines the matched results across
planner scales and retrieval pipelines.
EGBO improves aggregate performance over the matched
baseline under both reasoners.Relative to Base-GRPO, EGBO
improves the six-dataset macro-average EM and F1 in both reasoner
settings. With Qwen3.5-0.8B, the gains are 3.4 and 2.0 percentage
6

EGBO: Execution-Grounded Blueprint Optimization via Reinforcement Learning for RAG
0.300.350.400.450.500.550.60
0.6B
NaiveRAG0.6B
GFM-RAG1.7B
NaiveRAG1.7B
GFM-RAGAverage F1SFT Base-GRPO EGBO
0.3600→0.3878 0.4517→0.4884 0.4020→0.4417 0.5446→0.5617
Figure 2: Macro-average F1 across the three multi-hop QA
datasets for each planner scale and retrieval pipeline, using
the Qwen3.5-0.8B frozen reasoner. Annotations report the
SFT and EGBO F1 scores, respectively (SFT →EGBO); Base-
GRPO is included for comparison.
points in EM and F1, corresponding to relative improvements of
9.9% and 4.6%. With Qwen3-1.7B, the respective gains are 4.0 and 3.4
points, or 11.5% and 7.8% relatively. Because EGBO and Base-GRPO
differ only in the execution-grounded proxy reward, these matched
gains support the contribution of proxy supervision derived from
cached frozen-reasoner outcomes. EGBO also attains the highest
macro-average EM and F1 among all evaluated pipelines under
both reasoners, although this cross-family comparison remains
contextual because their input protocols differ.
The gains are broad across datasets and extend beyond the
planner-training benchmarks.At the dataset level, EGBO im-
proves EM in all 12 dataset–reasoner comparisons and F1 in nine
of 12. The three F1 decreases, all observed with Qwen3.5-0.8B,
are limited to 0.2–0.5 percentage points. The improvements are
therefore not driven by a single benchmark, although token-level
gains are less uniform with the smaller reasoner. Moreover, the
planner is trained on HotpotQA, 2WikiMultiHopQA, and MuSiQue
but not on NQ, PopQA, or TriviaQA. Across these three training-
excluded datasets, EGBO raises mean EM from 0.389 to 0.419 with
Qwen3-1.7B. Mean F1 remains approximately 0.495 with the smaller
reasoner but increases from 0.485 to 0.508 with the larger one. This
pattern suggests cross-dataset transfer, while the near-unchanged
F1 under Qwen3.5-0.8B shows that its magnitude depends on the
reasoner and metric.
Matched gains persist across the evaluated planner scales and
retrieval pipelines.Figure 2 compares Qwen3-0.6B and Qwen3-
1.7B planners with NaiveRAG and GFM-RAG, using Qwen3.5-0.8B
as the fixed answer reasoner. EGBO improves macro-average F1
in all four matched configurations: by 1.90 and 1.88 percentage
points with the 0.6B planner under NaiveRAG and GFM-RAG, and
by 4.10 and 2.06 points with the 1.7B planner. At the dataset level,
EGBO improves 10 of the 12 comparisons; the two exceptions both
occur on MuSiQue under NaiveRAG. These results indicate that
the observed benefit is not specific to one tested planner scale
or retrieval pipeline. Although the gains are larger with the 1.7B
planner in both retrieval settings, two planner sizes are insufficient
to establish a general scaling trend.5.3 Reward Dynamics During Optimization (Q2)
Figure 3 reports per-update rewards and their rolling means for
Base-GRPO and EGBO. Both methods optimize shared accuracy
and format rewards, whereas EGBO additionally introduces the
execution-calibration proxy after a warm-up of𝑇 𝑤=100updates.
EGBO shifts optimization beyond format compliance.Base-
GRPO rapidly increases its format reward to approximately0 .8and
subsequently remains near saturation, yet its accuracy reward stays
close to zero throughout training. Consequently, its overall reward
plateaus at a relatively low level. EGBO exhibits a markedly dif-
ferent allocation of reward progress. Its accuracy reward increases
from roughly0 .1to0.65, and the overall reward follows a simi-
lar trajectory, despite a lower and non-monotonic format reward.
The gain in EGBO’s overall objective therefore aligns primarily
with answer-oriented progress rather than further saturation of the
easier formatting signal.
Execution calibration remains active after warm-up.Once
activated, the calibration reward maintains a rolling mean of ap-
proximately0 .5while retaining per-update variation. This pattern
indicates that the proxy neither collapses nor saturates, allowing
cached execution outcomes to continue differentiating new rollouts
throughout optimization. Moreover, following the mid-training
fluctuations around steps400–500, both EGBO’s accuracy and over-
all rewards recover and rise toward their highest values at the end
of training, while Base-GRPO remains largely unchanged. These
dynamics are consistent with the intended role of execution cal-
ibration as a persistent answer-sensitive signal: EGBO achieves
stronger answer-oriented optimization than Base-GRPO without
invoking the frozen reasoner inside the RL loop.
5.4 Robustness to Retrieval Noise (Q3)
Figure 4 evaluates robustness under controlled retrieval noise. We
retain the two annotated HotpotQA supporting documents and
inject𝑛∈{0,1,3,5,8,10}randomly sampled distractors. All meth-
ods receive identical ordered contexts and use the same frozen
Qwen3.5-0.8B reasoner. Performance differences therefore reflect
how each method processes the same evidence.
EGBO maintains the highest answer quality across the full
noise range.EGBO consistently outperforms Raw and Base-GRPO
in both EM and F1 at every distractor level. Its advantage is al-
ready evident with only the two supporting documents and persists
without curve crossings as irrelevant evidence accumulates. Thus,
EGBO improves not only robustness to noisy contexts but also the
use of clean supporting evidence.
EGBO combines high performance with limited degradation.
The Raw baseline deteriorates sharply as distractors are added: EM
and F1 decrease by approximately10 .1and11.3points, respectively,
confirming that the injected documents create a meaningful in-
terference challenge for the frozen reasoner. In contrast, EGBO
declines by only1 .5EM points and1 .9F1 points, from0 .607/0.756
at𝑛= 0to0.592/0.737at𝑛= 10. Although Base-GRPO is also
relatively stable, it remains consistently below EGBO, showing that
a flat degradation curve alone does not imply effective evidence
use. At𝑛=10, EGBO exceeds Base-GRPO by6 .0EM points and2 .9
F1 points. EGBO therefore offers the strongest robustness profile,
7

Lin et al.
Figure 3: Training-reward dynamics for Base-GRPO and EGBO. Overall Reward denotes each method’s total optimization
reward; Accuracy Reward and Format Reward are shared components, while Execution-Calibration Proxy Reward is specific to
EGBO. Pale curves show per-update values and dark curves show rolling means. The proxy reward is excluded from EGBO’s
optimization objective during the first𝑇 𝑤=100updates.
HotpotQA ·  same 2 gold documents + n distractors
Raw
 Base -GRPO
 EGBO
0.30.350.40.450.50.550.6
0 1 3 5 8 10(a) Exact Match
Score
Injected distractors  (n)0.592
0.532
0.319
+6.0
pt
0.40.450.50.550.60.650.70.750.8
0 1 3 5 8 10(b) Token F1
Score
Injected distractors  (n)0.737
0.708
0.432
+2.9
pt
Figure 4: Controlled retrieval noise on HotpotQA with a
frozen Qwen3.5-0.8B reasoner. All methods receive the same
two supporting documents and𝑛distractors in the same or-
der. EGBO achieves the highest EM and F1 at every level.
SFT Base -GRPO EGBO
Base = 100%
0 50 100
HotpotQA
2Wiki
MuSiQue(a) NaiveRAG
99.6
106.5
80.7
104.1
110.0
95.5
100.1
105.3
87.80 50 100
HotpotQA
2Wiki
MuSiQue(b) GFM -RAG
96.7
100.0
80.7
99.3
102.7
87.1
99.2
100.6
91.0
Relative blueprint length (% of Base  Model )
SFT Base -GRPO
 EGBO
Figure 5: Relative length of complete planner outputs across
datasets and retrieval pipelines, normalized to the untrained
Base planner within each setting (100%). EGBO produces the
shortest outputs in all six settings.
preserving the highest answer quality while limiting degradation
as retrieval noise increases.Automatic evidence-reference diagnostics quantify selectiv-
ity.At𝑛= 10distractors, EGBO retains0 .980of the annotated
support chain, compared with0 .991for Base-GRPO. Meanwhile,
the number of detected positive distractor references per example
falls from2.33to0.86(a63.1%reduction), and the distractor-use
proxy decreases from0.315to0.130(a58.7%reduction). The auto-
matic reference-alignment rules achieve100%precision and at least
98%recall for support references, whereas precision for positive
distractor-use detection is approximately77%. These are compara-
tive diagnostics of references in the generated blueprints, not direct
measurements of the reasoner’s internal evidence use; in particular,
the complete blueprint also contains a planner-generated answer.
5.5 Planner-Output Compactness (Q4)
We examine whether EGBO changes not only answer quality but
also the form of the learned reasoning interface. Figure 5 compares
the lengths of complete planner outputs across three datasets and
two retrieval pipelines, normalized to the untrained Base planner
within each setting (100%). Table 2 complements this aggregate
analysis with a controlled example in which the retrieved evidence
and frozen reasoner are identical. Importantly, none of the methods
receives an explicit length reward.
EGBO consistently produces the most compact planner out-
puts.EGBO yields the shortest outputs in all six dataset–retrieval
settings, with normalized lengths ranging from80 .7%to95.5%. Its
average length is88 .0%under NaiveRAG and86 .3%under GFM-
RAG, corresponding to an overall average of87 .1%. By comparison,
SFT and Base-GRPO average99 .8%and104.2%, respectively, across
the same settings. The consistency across datasets and retrieval
pipelines indicates that EGBO’s compactness is not specific to a
particular evidence-acquisition strategy.
Compactness arises from execution grounding rather than
GRPO alone.Base-GRPO expands planner outputs to107 .3%under
NaiveRAG and101 .1%under GFM-RAG, whereas EGBO reduces
these averages by19 .3and14.8percentage points, respectively.
Thus, policy optimization alone does not explain the shorter out-
puts. Because EGBO receives no length incentive while simultane-
ously improving QA accuracy, its compactness is unlikely to reflect
8

EGBO: Execution-Grounded Blueprint Optimization via Reinforcement Learning for RAG
Table 2: Case study with identical retrieved evidence and the
same frozen reasoner.
Query:Are Nasamkhrali and Marufabad located in the same country?
Retrieved evidence:Nasamkhrali is located in Georgia; Marufabad is
located in Iran.
Raw RAG:The retrieved passages are directly provided to the frozen
reasoner. Although both entity–country facts are present, their relations
are not explicitly organized for comparison, resulting in an incorrect
answer.
EGBO:The planner generates an evidence blueprint that organizes the
same facts into an explicit relation structure:
Nasamkhrali→Georgia,Marufabad→Iran
The frozen reasoner correctly infers that the two locations are not in
the same country.
indiscriminate truncation; instead, it is consistent with execution-
grounded supervision favoring less redundant reasoning interfaces.
A controlled case study illustrates how evidence organization
affects execution.The question requires comparing the countries
associated with two entities, and the retrieved evidence already
contains both necessary facts: Nasamkhrali is located in Georgia,
whereas Marufabad is located in Iran. Raw RAG presents these
facts as separate passages, leaving the entity–country alignment
and subsequent comparison implicit. The frozen reasoner conse-
quently answers incorrectly despite having complete supporting
evidence, illustrating the gap between evidence availability and
downstream usability. EGBO introduces no new evidence; instead,
it reorganizes the same facts into an explicit relational blueprint—
Nasamkhrali→Georgia and Marufabad →Iran—that exposes the
comparison required by the question. Given this blueprint, the same
frozen reasoner correctly concludes that the two locations are in
different countries. EGBO’s advantage therefore comes not from
additional knowledge or reasoner capacity, but from a more com-
pact, execution-ready interface that enables the same reasoner to
use unchanged evidence more effectively.
6 Conclusion
This work isolates post-retrieval reasoning-interface optimization
as a distinct learning problem: the retrieved evidence and down-
stream reasoner remain fixed, while only the intermediate blueprint
planner is optimized. We introduced EGBO, which decouples exe-
cution calibration from repeated policy optimization. Rather than
invoking the frozen reasoner for every rollout, EGBO executes a fi-
nite set of candidate blueprints once, stores their realized utilities in
static question-local caches, and transfers these utilities to new roll-
outs through similarity-weighted matching. This design provides
execution-grounded supervision during GRPO while updating only
the planner and requiring no additional reasoner calls inside the
optimization loop. Across six QA datasets and two frozen reason-
ers, EGBO improves macro-average EM and F1 over the strictly
matched Base-GRPO control and achieves the strongest aggregate
performance among the evaluated methods. Its gains persist across
planner scales and retrieval pipelines and extend to three datasetsexcluded from planner training. Under controlled HotpotQA dis-
tractor injection, EGBO retains the highest answer quality among
the compared methods; automatic reference-alignment diagnos-
tics show fewer detected distractor references while retaining high
support-chain coverage, and planner-output analyses show shorter
complete blueprints. Since the complete blueprint includes both
structured evidence and a planner-generated answer, the current
experiments do not isolate which component accounts for the down-
stream gains. Future work can evaluate answer-removed blueprints,
behavior-aware utility transfer, and adaptive execution calibration
under bounded execution budgets. More broadly, EGBO shows that
RAG quality depends on both evidence retrieval and reasoner-aware
evidence organization.
Acknowledgments
This work was supported in part by the National Key Research and
Development Program of China under Grant No. 2025YFC3309100,
in part by the Zhejiang Provincial Natural Science Foundation under
Grant No. LQN26F020049, and in part by the Open Project of the
State Key Laboratory of AI Safety.
Ethical Considerations
EGBO inherits potential biases and failure modes from the retrieval
corpus and the frozen answer reasoner. Since cached execution
utilities are derived from reasoner outputs, systematic errors may
be propagated to the planner as optimization signals. Moreover,
better evidence organization does not guarantee factual correctness;
biased or misleading retrieved documents may produce answers
that appear better supported without being more reliable. These
risks are important in high-stakes applications, where incorrect
but well-structured evidence may influence decisions. Mitigation
requires verification of source provenance, protection of sensitive
data, adversarial document filtering, and traceable links between
blueprint statements and supporting passages. Retrieval, reasoning,
and reward mechanisms should be evaluated for systematic failures
before deployment, with human oversight and independent factual
verification in high-stakes settings.
References
[1] Akari Asai, Zeqiu Wu, Yizhong Wang, Avi Sil, and Hannaneh Hajishirzi. 2024.
Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection.
InThe Twelfth International Conference on Learning Representations. https:
//openreview.net/forum?id=hSyW5go0v8
[2] Jianlv Chen, Shitao Xiao, Peitian Zhang, Kun Luo, Defu Lian, and Zheng Liu. 2024.
BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text
Embeddings Through Self-Knowledge Distillation. arXiv:2402.03216 [cs.CL]
[3] Mingyang Chen, Linzhuang Sun, Tianpeng Li, Haoze Sun, Yijie Zhou, Chenzheng
Zhu, Haofen Wang, Jeff Z. Pan, Wen Zhang, Huajun Chen, Fan Yang, Zenan
Zhou, and Weipeng Chen. 2025. ReSearch: Learning to Reason with Search for
LLMs via Reinforcement Learning. InAdvances in Neural Information Processing
Systems, Vol. 38.
[4] Xinyun Chen, Ryan Andrew Chi, Xuezhi Wang, and Denny Zhou. 2024. Premise
Order Matters in Reasoning with Large Language Models. InProceedings of
the 41st International Conference on Machine Learning (Proceedings of Machine
Learning Research, Vol. 235). PMLR, 6596–6620. https://proceedings.mlr.press/
v235/chen24i.html
[5] Qinyuan Cheng, Xiaonan Li, Shimin Li, Qin Zhu, Zhangyue Yin, Yunfan Shao,
Linyang Li, Tianxiang Sun, Hang Yan, and Xipeng Qiu. 2024. Unified Active
Retrieval for Retrieval Augmented Generation. InFindings of the Association for
Computational Linguistics: EMNLP 2024. Association for Computational Linguis-
tics, Miami, Florida, USA, 17153–17166. doi:10.18653/v1/2024.findings-emnlp.999
9

Lin et al.
[6] Nadezhda Chirkova, Thibault Formal, Vassilina Nikoulina, and Stéphane Clin-
chant. 2025. Provence: efficient and robust context pruning for retrieval-
augmented generation. InThe Thirteenth International Conference on Learning
Representations. https://openreview.net/forum?id=TDy5Ih78b4
[7] Yunfan Gao, Yun Xiong, Xinyu Gao, Kangxiang Jia, Jinliu Pan, Yuxi Bi, Yi Dai, Ji-
awei Sun, Meng Wang, and Haofen Wang. 2023. Retrieval-augmented generation
for large language models: A survey.arXiv preprint arXiv:2312.10997(2023).
[8] Jiawei He, Zhanpeng Guan, Fuwei Zhang, Zhao Zhang, and Yongjun Xu. 2026.
Bootstrapping in the Loop: Multi-hop Question Answering via Alternating De-
composition and Retrieval. InProceedings of the Nineteenth ACM International
Conference on Web Search and Data Mining. Association for Computing Machin-
ery, Boise, Idaho, USA, 1145–1149. doi:10.1145/3773966.3779382
[9] Xanh Ho, Anh-Khoa Duong Nguyen, Saku Sugawara, and Akiko Aizawa. 2020.
Constructing A Multi-hop QA Dataset for Comprehensive Evaluation of Reason-
ing Steps. InProceedings of the 28th International Conference on Computational
Linguistics. International Committee on Computational Linguistics, Barcelona,
Spain (Online), 6609–6625. doi:10.18653/v1/2020.coling-main.580
[10] Jennifer Hsia, Afreen Shaikh, Zora Zhiruo Wang, and Graham Neubig. 2025.
RAGGED: Towards Informed Design of Scalable and Stable RAG Systems. In
Proceedings of the 42nd International Conference on Machine Learning (Proceedings
of Machine Learning Research, Vol. 267). PMLR, 24139–24155. https://proceedings.
mlr.press/v267/hsia25a.html
[11] Soyeong Jeong, Jinheon Baek, Sukmin Cho, Sung Ju Hwang, and Jong Park.
2024. Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language
Models through Question Complexity. InProceedings of the 2024 Conference of the
North American Chapter of the Association for Computational Linguistics: Human
Language Technologies (Volume 1: Long Papers). Association for Computational
Linguistics, Mexico City, Mexico, 7036–7050. doi:10.18653/v1/2024.naacl-long.
389
[12] Huiqiang Jiang, Qianhui Wu, Xufang Luo, Dongsheng Li, Chin-Yew Lin, Yuqing
Yang, and Lili Qiu. 2024. LongLLMLingua: Accelerating and Enhancing LLMs
in Long Context Scenarios via Prompt Compression. InProceedings of the 62nd
Annual Meeting of the Association for Computational Linguistics (Volume 1: Long
Papers). 1658–1677.
[13] Zhengbao Jiang, Frank F. Xu, Luyu Gao, Zhiqing Sun, Qian Liu, Jane Dwivedi-
Yu, Yiming Yang, Jamie Callan, and Graham Neubig. 2023. Active Retrieval
Augmented Generation. InProceedings of the 2023 Conference on Empirical Meth-
ods in Natural Language Processing. Association for Computational Linguistics,
Singapore, 7969–7992. doi:10.18653/v1/2023.emnlp-main.495
[14] Bernal Jiménez Gutiérrez, Yiheng Shu, Yu Gu, Michihiro Yasunaga, and Yu Su.
2024. HippoRAG: Neurobiologically Inspired Long-Term Memory for Large
Language Models. InAdvances in Neural Information Processing Systems, Vol. 37.
Curran Associates, Inc., 59532–59569.
[15] Bowen Jin, Hansi Zeng, Zhenrui Yue, Jinsung Yoon, Sercan O. Arik, Dong Wang,
Hamed Zamani, and Jiawei Han. 2025. Search-R1: Training LLMs to Reason
and Leverage Search Engines with Reinforcement Learning. InProceedings of
the Second Conference on Language Modeling (COLM). https://openreview.net/
forum?id=Rwhi91ideu
[16] Mandar Joshi, Eunsol Choi, Daniel Weld, and Luke Zettlemoyer. 2017. TriviaQA:
A Large Scale Distantly Supervised Challenge Dataset for Reading Compre-
hension. InProceedings of the 55th Annual Meeting of the Association for Com-
putational Linguistics (Volume 1: Long Papers). Association for Computational
Linguistics, Vancouver, Canada, 1601–1611. doi:10.18653/v1/P17-1147
[17] Takeshi Kojima, Shixiang Shane Gu, Machel Reid, Yutaka Matsuo, and Yusuke
Iwasawa. 2022. Large Language Models are Zero-Shot Reasoners.Advances in
Neural Information Processing Systems35 (2022), 22199–22213.
[18] Tom Kwiatkowski, Jennimaria Palomaki, Olivia Redfield, Michael Collins, Ankur
Parikh, Chris Alberti, Danielle Epstein, Illia Polosukhin, Jacob Devlin, Kenton Lee,
Kristina Toutanova, Llion Jones, Matthew Kelcey, Ming-Wei Chang, Andrew M.
Dai, Jakob Uszkoreit, Quoc Le, and Slav Petrov. 2019. Natural Questions: A
Benchmark for Question Answering Research.Transactions of the Association
for Computational Linguistics7 (2019), 452–466. doi:10.1162/tacl_a_00276
[19] Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir
Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim
Rocktäschel, Sebastian Riedel, and Douwe Kiela. 2020. Retrieval-Augmented
Generation for Knowledge-Intensive NLP Tasks. InAdvances in Neural Informa-
tion Processing Systems, Vol. 33. Curran Associates, Inc., 9459–9474.
[20] Chaofan Li, Zheng Liu, Shitao Xiao, and Yingxia Shao. 2023. Making Large Lan-
guage Models A Better Foundation For Dense Retrieval. arXiv:2312.15503 [cs.CL]
https://arxiv.org/abs/2312.15503
[21] Yuan Li, Qi Luo, Xiaonan Li, Bufan Li, Qinyuan Cheng, Bo Wang, Yining Zheng,
Yuxin Wang, Zhangyue Yin, and Xipeng Qiu. 2025. R3-RAG: Learning Step-by-
Step Reasoning and Retrieval for LLMs via Reinforcement Learning. InEMNLP
(Findings). 10491–10507.
[22] Nelson F Liu, Kevin Lin, John Hewitt, Ashwin Paranjape, Michele Bevilacqua,
Fabio Petroni, and Percy Liang. 2024. Lost in the middle: How language models
use long contexts.Transactions of the Association for Computational Linguistics
12 (2024), 157–173.[23] Linhao Luo, Zicheng Zhao, Reza Haffari, Dinh Phung, Chen Gong, and Shirui Pan.
2025. GFM-RAG: Graph Foundation Model for Retrieval Augmented Generation.
InAdvances in Neural Information Processing Systems, Vol. 38. Curran Associates,
Inc. doi:10.52202/085713-1222
[24] Alex Mallen, Akari Asai, Victor Zhong, Rajarshi Das, Daniel Khashabi, and
Hannaneh Hajishirzi. 2023. When Not to Trust Language Models: Investigating
Effectiveness of Parametric and Non-Parametric Memories. InProceedings of
the 61st Annual Meeting of the Association for Computational Linguistics (Volume
1: Long Papers). Association for Computational Linguistics, Toronto, Canada,
9802–9822. doi:10.18653/v1/2023.acl-long.546
[25] Zhuoshi Pan, Qianhui Wu, Huiqiang Jiang, Menglin Xia, Xufang Luo, Jue Zhang,
Qingwei Lin, Victor Rühle, Yuqing Yang, Chin-Yew Lin, H. Vicky Zhao, Lili Qiu,
and Dongmei Zhang. 2024. LLMLingua-2: Data Distillation for Efficient and
Faithful Task-Agnostic Prompt Compression. InFindings of the Association for
Computational Linguistics: ACL 2024. Association for Computational Linguistics,
Bangkok, Thailand, 963–981. doi:10.18653/v1/2024.findings-acl.57
[26] Qwen Team. 2025. Qwen3 Technical Report. arXiv:2505.09388 [cs.CL] https:
//arxiv.org/abs/2505.09388
[27] Qwen Team. 2026. Qwen3.5: Towards Native Multimodal Agents. https://qwen.
ai/blog?id=qwen3.5
[28] David Rau, Shuai Wang, Hervé Déjean, Stéphane Clinchant, and Jaap Kamps. 2025.
Context Embeddings for Efficient Answer Generation in RAG. InProceedings of
the Eighteenth ACM International Conference on Web Search and Data Mining.
Association for Computing Machinery, Hannover, Germany, 493–502. doi:10.
1145/3701551.3703527
[29] Zhihong Shao, Yeyun Gong, Yelong Shen, Minlie Huang, Nan Duan, and Weizhu
Chen. 2023. Enhancing Retrieval-Augmented Large Language Models with
Iterative Retrieval-Generation Synergy. InFindings of the Association for Com-
putational Linguistics: EMNLP 2023. Association for Computational Linguistics,
Singapore, 9248–9274. doi:10.18653/v1/2023.findings-emnlp.620
[30] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei
Zhang, Mingchuan Zhang, Y. K. Li, Y. Wu, and Daya Guo. 2024. DeepSeek-
Math: Pushing the Limits of Mathematical Reasoning in Open Language Models.
arXiv:2402.03300 [cs.CL] https://arxiv.org/abs/2402.03300
[31] Hwanjun Song, Jeonghwan Choi, and Minseok Kim. 2026. Aligning Extraction
and Generation for Robust Retrieval-Augmented Generation. InProceedings of
the Nineteenth ACM International Conference on Web Search and Data Mining.
Association for Computing Machinery, Boise, Idaho, USA, 596–606. doi:10.1145/
3773966.3777939
[32] Huatong Song, Jinhao Jiang, Yingqian Min, Jie Chen, Zhipeng Chen, Wayne Xin
Zhao, Ji-Rong Wen, Yang Lu, and Xu Miu. 2025. R1-Searcher: Incentivizing the
Search Capability in LLMs via Reinforcement Learning. https://github.com/
RUCAIBox/R1-searcher
[33] Jiashuo Sun, Pengcheng Jiang, Saizhuo Wang, Jiajun Fan, Heng Wang, Siru
Ouyang, Ming Zhong, Yizhu Jiao, Chengsong Huang, Xueqiang Xu, Pengrui
Han, Peiran Li, Jiaxin Huang, Ge Liu, Heng Ji, and Jiawei Han. 2026. Rethink-
ing the Reranker: Boundary-Aware Evidence Selection for Robust Retrieval-
Augmented Generation. InProceedings of the 43rd International Conference on
Machine Learning (Proceedings of Machine Learning Research, Vol. 306). PMLR.
https://arxiv.org/abs/2602.03689
[34] Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot, and Ashish Sabharwal.
2022. MuSiQue: Multihop Questions via Single-hop Question Composition.
Transactions of the Association for Computational Linguistics10 (2022), 539–554.
doi:10.1162/tacl_a_00475
[35] Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot, and Ashish Sabharwal.
2023. Interleaving Retrieval with Chain-of-Thought Reasoning for Knowledge-
Intensive Multi-Step Questions. InProceedings of the 61st Annual Meeting of the
Association for Computational Linguistics (Volume 1: Long Papers). Association
for Computational Linguistics, Toronto, Canada, 10014–10037. doi:10.18653/v1/
2023.acl-long.557
[36] Zhao Wang, Ziliang Zhao, and Zhicheng Dou. 2026. ProRAG: Process-
Supervised Reinforcement Learning for Retrieval-Augmented Generation.
arXiv:2601.21912 [cs.AI] https://arxiv.org/abs/2601.21912
[37] Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Brian Ichter, Fei
Xia, Ed Chi, Quoc V. Le, and Denny Zhou. 2022. Chain-of-Thought Prompting
Elicits Reasoning in Large Language Models.Advances in Neural Information
Processing Systems35 (2022), 24824–24837.
[38] Chenyuan Wu, Ninglu Shao, Zheng Liu, Shitao Xiao, Chaozhuo Li, Chen
Zhang, Senzhang Wang, and Defu Lian. 2025. Lighter and Better: Towards
Flexible Context Adaptation for Retrieval Augmented Generation. InProceed-
ings of the Eighteenth ACM International Conference on Web Search and Data
Mining. Association for Computing Machinery, Hannover, Germany, 271–280.
doi:10.1145/3701551.3703580
[39] Mingyan Wu, Zhenghao Liu, Yukun Yan, Xinze Li, Shi Yu, Zheni Zeng, Yu Gu, and
Ge Yu. 2025. RankCoT: Refining Knowledge for Retrieval-Augmented Generation
through Ranking Chain-of-Thoughts. InProceedings of the 63rd Annual Meeting of
the Association for Computational Linguistics (Volume 1: Long Papers). Association
for Computational Linguistics, Vienna, Austria, 12857–12874. doi:10.18653/v1/
10

EGBO: Execution-Grounded Blueprint Optimization via Reinforcement Learning for RAG
2025.acl-long.629
[40] Shitao Xiao, Zheng Liu, Peitian Zhang, and Niklas Muennighoff. 2023.
C-Pack: Packaged Resources To Advance General Chinese Embedding.
arXiv:2309.07597 [cs.CL]
[41] Fangyuan Xu, Weijia Shi, and Eunsol Choi. 2024. RECOMP: Improving Retrieval-
Augmented LMs with Context Compression and Selective Augmentation. InThe
Twelfth International Conference on Learning Representations. https://openreview.
net/forum?id=mlJLVigNHp
[42] Shi-Qi Yan, Jia-Chen Gu, Yun Zhu, and Zhen-Hua Ling. 2024. Corrective retrieval
augmented generation.arXiv preprint arXiv:2401.15884(2024).
[43] Zhilin Yang, Peng Qi, Saizheng Zhang, Yoshua Bengio, William Cohen, Ruslan
Salakhutdinov, and Christopher D. Manning. 2018. HotpotQA: A Dataset for
Diverse, Explainable Multi-hop Question Answering. InProceedings of the 2018
Conference on Empirical Methods in Natural Language Processing. Association for
Computational Linguistics, Brussels, Belgium, 2369–2380. doi:10.18653/v1/D18-
1259
[44] Wenhao Yu, Hongming Zhang, Xiaoman Pan, Peixin Cao, Kaixin Ma, Jian Li,
Hongwei Wang, and Dong Yu. 2024. Chain-of-Note: Enhancing Robustness inRetrieval-Augmented Language Models. InProceedings of the 2024 Conference on
Empirical Methods in Natural Language Processing. Association for Computational
Linguistics, Miami, Florida, USA, 14672–14685. doi:10.18653/v1/2024.emnlp-
main.813
[45] Yue Yu, Wei Ping, Zihan Liu, Boxin Wang, Jiaxuan You, Chao Zhang, Mohammad
Shoeybi, and Bryan Catanzaro. 2024. RankRAG: Unifying Context Ranking
with Retrieval-Augmented Generation in LLMs.Advances in Neural Information
Processing Systems37 (2024), 121156–121184.
[46] Zongmeng Zhang, Yufeng Shi, Jinhua Zhu, Wengang Zhou, Xiang Qi, Peng
Zhang, and Houqiang Li. 2024. Trustworthy Alignment of Retrieval-Augmented
Large Language Models via Reinforcement Learning. InProceedings of the 41st
International Conference on Machine Learning (Proceedings of Machine Learning
Research, Vol. 235). PMLR, 59827–59850. https://proceedings.mlr.press/v235/
zhang24bg.html
[47] Shengyao Zhuang, Xueguang Ma, Bevan Koopman, Jimmy Lin, and Guido Zuc-
con. 2025. Rank-R1: Enhancing Reasoning in LLM-based Document Rerankers
via Reinforcement Learning. arXiv:2503.06034 [cs.IR] https://arxiv.org/abs/2503.
06034
11