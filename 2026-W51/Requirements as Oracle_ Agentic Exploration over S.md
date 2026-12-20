# Requirements as Oracle: Agentic Exploration over Simulated Software for Acceptance Test Generation

**Authors**: Fanyu Wang, Chetan Arora, Yonghui Liu, Chakkrit Tantithamthavorn, Aldeida Aleti, Yutan Huang, Zhenchang Xing

**Published**: 2026-12-14 12:51:29

**PDF URL**: [https://arxiv.org/pdf/2612.22161v1](https://arxiv.org/pdf/2612.22161v1)

## Abstract
Acceptance testing checks whether software behaves as its stakeholders intended and, like any testing, needs an oracle: a trustworthy reference for correct behaviour. For acceptance testing, this oracle is the requirements and design, not the implementation, because the implementation is the artifact under test, and consulting its behaviour during generation can turn a defect into the expected result. Lacking this signal, single-pass LLM generators produce generic steps that miss requirements-specific details and corner cases, and a single likely trajectory rather than the diverse aspects a requirement implies. We present SATER (Simulated Acceptance Testing via Exploration from Requirements), an execution-free framework that reframes acceptance test generation as lookahead exploration over specified behaviour and supplies the missing oracle from the specification itself. An Elite agent proposes requirements-relevant actions, a Model agent predicts the resulting state from the design, a Critic agent judges from the requirements whether an action is valid and advances coverage, and a Discriminator validates whole trajectories before they become scenarios. We embed these roles in a Monte Carlo Tree Search that expands each state with distinct, sibling-aware actions, exploring diverse requirements aspects rather than a single best path. For reproducible evaluation, we release RAW (Requirements-Augmented Android World), the first benchmark for requirements-driven acceptance testing, with 10 real Android applications augmented with requirements specifications, design documentation, and practitioner-validated reference scenarios. Across multiple LLM backbones, including lightweight ones, SATER improves coverage and scenario quality over single-agent RAG baselines under both automated and expert evaluation, indicating that the architecture rather than a stronger model drives the result.

## Full Text


<!-- PDF content starts -->

Requirements as Oracle: Agentic Exploration over
Simulated Software for Acceptance Test Generation
Fanyu Wang1, Chetan Arora1,*, Yonghui Liu2, Chakkrit Tantithamthavorn1,
Aldeida Aleti1, Yutan Huang1, Zhenchang Xing3
1Monash University, Australia2Australian National University, Australia3CSIRO’s Data61, Australia
fanyu.wang@monash.edu, chetan.arora@monash.edu, Yonghui.Liu@anu.edu.au, chakkrit@monash.edu,
aldeida.aleti@monash.edu, Yutan.Huang1@monash.edu, zhenchang.xing@data61.csiro.au
Abstract—Acceptance testing checks whether a software sys-
tem behaves as its stakeholders intended, and like any testing,
it needs an oracle, a trustworthy reference for what correct be-
haviour is. For acceptance testing, this oracle is the requirements
and design, not the implementation, because the implementation
is the artifact under test, and consulting its behaviour while
generating tests can cause a defect to become the expected
result. During generation, the generator, e.g., a single-pass LLM
approach, has no trustworthy signal about which state an action
should produce or whether that action tests a requirement worth
covering, tending to produce two kinds of flawed output: generic
interaction steps that look plausible but miss requirements-
specific details and corner cases, and a single likely trajectory that
optimises the next plausible step instead of covering the diverse
aspects a requirement implies. We present SATER (S imulated
Acceptance T esting via E xploration from R equirements), an
execution-free framework that reframes acceptance test gener-
ation as lookahead exploration over specified behaviour and
supplies the missing oracle from the specification itself. SATER
operationalises this through specialised agents. AnEliteagent
proposes requirements-relevant actions, aModelagent pre-
dicts the resulting state from the design to give the search a
simulated environment, and aCriticagent judges from the
requirements whether an action is valid and advances coverage,
while aDiscriminatorvalidates whole trajectories before
they become scenarios. We embed these roles in a Monte Carlo
Tree Search that expands each state with distinct, sibling-aware
actions and explores diverse requirements aspects rather than a
single best path. To enable reproducible evaluation, we construct
and release RAW (R equirements-Augmented A ndroid W orld),
the first benchmark for requirements-driven acceptance testing,
with 10 real Android applications augmented with requirements
specifications, design documentation, and practitioner-validated
reference scenarios. Across multiple LLM backbones, including
lightweight ones, SATER improves coverage and scenario quality
over single-agent RAG baselines under both automated and
expert evaluation, with gains that hold regardless of backbone,
indicating that the architecture rather than a stronger model
drives the result.
I. INTRODUCTION
Acceptance testing assesses whether a software system
meets the behaviour promised to its stakeholders before it is
accepted or released [1], [2]. The source of expected behaviour
is therefore not the implementation itself, but the requirements,
user stories, and design documentation that define what the
system is supposed to do. This makes acceptance test genera-
tion different from many forms of automated test generation:the goal is not merely to produce inputs that execute code, but
to produce user-level scenarios whose actions and expected
outcomes are justified by the system specification. In practice,
these scenarios are still largely curated by human testers [3],
[4]. Recent LLM-based approaches reduce this effort by gener-
ating scenarios from natural-language (NL) requirements [5],
[6], [7], but most still treat the task as one-shot text generation
rather than as systematic exploration over specified behaviour.
Consider a patient portal whose requirements state that a
patient should be able to schedule a telehealth appointment
with a clinician. A shallow-generated scenario might simply
say: open the appointment page, choose a time slot, and
confirm the booking. A useful acceptance suite should explore
more of the requirements space: selecting a visit reason or
clinicians by specialty or available time slots, confirming
consent, checking that the appointment appears in the patient’s
profile, and verifying that confirmation details such as date,
clinician and visit type are preserved after navigation. In this
setting, the running application cannot be treated as the oracle
for these expectations. If the implementation is faulty, it may
show unavailable time slots, skip a required consent step or
assign the wrong clinician. Observing such behaviour during
generation would risk turning the defect into the expected
result. Thus, while the implementation may be executed later
when acceptance tests are run, its runtime behaviour should
not define the expected behaviour during test generation.
This specification-grounded setting exposes a structural
weakness in single-pass LLM acceptance test generation.
After proposing an action such as “select the next avail-
able telehealth slot,” the generator needs to know what state
should follow and whether the action advances requirements
coverage. In execution-guided test generation, such feedback
can often be obtained from the program under test. In
acceptance test generation, however, the feedback must be
inferred from requirements and design rather than from the
unverified implementation. Without a trustworthy transition
signal or a coverage-oriented exploration mechanism, one-
shot generation tends to fall into two failure modes. First,
surface-level generation produces generic interaction steps
that appear plausible but miss requirements-specific details,
corner cases, and alternative flows [8]. Second, limited-horizon
generation commits to a single likely trajectory and optimises
the next plausible step rather than exploring diverse require-*Corresponding author: Chetan Arora (chetan.arora@monash.edu).
arXiv:2612.22161v1  [cs.SE]  14 Dec 2026

ments aspects over a longer horizon [9], [10]. These failures
limit the reliability of automated acceptance testing, especially
when requirements involve multiple interacting behaviours.
Our key observation is that requirements-driven acceptance
test generation should be treated as lookahead behaviour
exploration over specified behaviour, not as one-shot scenario
writing. To explore, the generator must answer two questions
at each step. First, if it takes a candidate action, what state
should follow? Second, among several possible actions, which
ones are worth pursuing because they are valid, requirements-
relevant, and cover behaviour not already tested? In ordinary
execution-guided agents, these answers can often be obtained
by acting in the real environment and observing the result.
In acceptance test generation, however, the unverified im-
plementation cannot provide either answer safely: its next
state may reflect a defect, and its observed behaviour cannot
determine whether a requirement has been adequately tested.
The next state should therefore be inferred from the design,
while feedback for choosing among actions should be derived
from the requirements. For example, in the patient portal,
design documentation can indicate that selecting a telehealth
slot should lead to a confirmation step, while the requirements
determine whether that action meaningfully tests appointment
scheduling or clinician matching. This separation allows the
generator to explore possible test flows without letting the
implementation become its own oracle.
We propose SATER (SimulatedAcceptanceTesting via
Exploration fromRequirements), an execution-free framework
for requirements-driven acceptance test generation. SATER
operationalises the separation above through specialised rea-
soning agents. TheEliteagent proposes requirements-
relevant user actions. TheModelagent predicts the next
software state from the design documentation, providing the
search with a simulated environment in which to explore. The
Criticagent evaluates whether each proposed action and
predicted transition are valid with respect to the requirements
and whether they advance requirements coverage. Finally,
theDiscriminatoragent validates complete trajectories
before they are converted into readable acceptance scenarios.
We embed these roles in Monte Carlo Tree Search (MCTS)
to replace single-pass generation with systematic exploration.
Each search node represents a simulated state-action step in a
candidate test flow. During exploration,Eliteproposes an
action from the current state and requirements;Modelthen
simulates the resulting state from the design, andCritic
scores its transition validity and testing value. Selection and
backpropagation favour trajectories that are both valid and
useful for coverage. Unlike generic MCTS formulations that
search for a single optimal path, SATER expands every node
with several distinct actions before deepening it, encouraging
breadth-first exploration of requirements diversity.
The same setting also creates an evaluation problem. As-
sessing generated acceptance scenarios requires more than
checking whether the steps are syntactically valid. The evalu-
ator must know the requirements, the design intent, and refer-
ence scenarios that represent valid ways to satisfy the require-ments, which cannot be simply generated from LLMs without
any verification. Existing datasets provide only partial support
for this. Hasan et al. [11] pair high-level user stories with test
cases, but the dataset is generated entirely by LLMs. Wang
et al. [12] release a subset of a user-story and acceptance-
criteria dataset, but do not provide detailed requirements,
design documentation, and reference test scenarios needed to
evaluate context-aware acceptance test generation. As a result,
current benchmarks cannot fully assess whether a generated
scenario is grounded in the specification, follows valid design
logic, and provides meaningful coverage of requirements.
To support reproducible evaluation, we construct and re-
lease RAW (Requirements-AugmentedAndroidWorld), a
benchmark for requirements-driven acceptance testing. RAW
contains 10 real Android applications augmented with require-
ments specifications, design documentation, and practitioner-
validated reference test scenarios. The benchmark is designed
to evaluate both reference coverage and valid novel behaviour:
a generated scenario should receive credit when it covers es-
tablished testing aspects and when it discovers a different valid
test flow that satisfies the same requirements. This reflects the
nature of acceptance testing, where one requirement may admit
multiple correct scenarios rather than a single fixed output.
Our experiments on RAW show that SATER substan-
tially improves the generation of automated acceptance tests.
Compared with single-agent RAG baselines, SATER achieves
higher coverage and better scenario quality under both auto-
mated and human evaluation. The gains hold across multiple
LLM backbones, including lightweight models, suggesting
that the improvement comes from the architecture rather than
from a single stronger model. Ablation studies further show
that MCTS and trajectory-level validation contribute com-
plementary benefits: search improves requirements coverage,
retrieval grounds later interaction steps, and the post-validation
improves whole-trajectory validity.
In summary, this paper makes the following contributions:
•We formulate requirements-driven acceptance test gener-
ation as specification-grounded lookahead exploration, in
which scenarios are generated from requirements and design
rather than from the unverified implementation. To this end,
we propose SATER, an execution-free acceptance test gen-
eration framework that combines requirements-aware action
proposal, design-grounded state simulation, requirements-
grounded critique, and trajectory-level validation.
•We embed the agentic structure in a coverage-oriented
MCTS procedure with sibling-aware expansion and hind-
sight feedback, enabling systematic exploration of diverse
requirements-relevant test flows.
•We construct and release RAW [13], a benchmark of 10
real Android applications with requirements specifications,
design documentation, and practitioner-validated reference
test scenarios for requirements-driven acceptance testing.
•We evaluate SATER against single-agent baselines and
ablated variants, showing improved coverage and scenario
quality across multiple LLM backbones and confirming that
all steps contribute to the final performance.

II. RELATEDWORK
A. Requirements-Driven Acceptance Test Generation
Requirements-driven acceptance testing uses requirements
to validate whether a system satisfies stakeholder-intended
behavior [2]. Earlier work mainly addressed this problem
through model-based testing, where requirements are trans-
lated into formal or semi-formal models from which tests can
be generated. For example, ReDSeT parses requirements writ-
ten in Requirement Specification Language (RSL) to generate
acceptance tests [14], while other model-driven approaches
connect requirements models with automated test scripts to
preserve traceability between specifications and executable
tests [15], [16]. These methods reduce manual effort, but they
depend on structured requirements or manually maintained
models, which limit their applicability when requirements
and design documents are primarily NL artifacts. Recent
LLM-based approaches relax this requirement by generating
test scenarios directly from NL requirements and retrieved
documentation [5], [6], [7]. However, most treat acceptance
test generation as a single-pass problem: the model reads the
available context and emits scenarios without systematically
exploring alternative requirement-relevant flows. This is espe-
cially limiting for acceptance testing, where a single user story
may include multiple valid happy paths, error paths, and edge
cases. In contrast, SATER frames acceptance test generation
as specification-grounded exploration, using simulated state-
action trajectories and coverage-oriented exploration.
B. World Models and Search-Based Planning
World models allow agents to reason about the conse-
quences of actions without directly interacting with the real en-
vironment. In software engineering (SE), recent work has used
this idea to support code generation and program repair by
simulating execution-like behaviour. Code World Models, for
example, learn from observation-action trajectories produced
by interpreters, enabling models to reason about intermediate
execution states before committing to code changes [17].
More broadly, planning in SE has long been studied as a
search problem, including search-based software engineering
techniques that optimise software artifacts or project decisions
under explicit objectives [18], [19], [20].
Modern repository-level agents combine learned feedback
with search. Systems such as SWE-Search and RepoUnder-
stander use MCTS to explore alternative repository-level ac-
tions and select promising solution trajectories [21], [22].
These frameworks assume that the agent can execute actions or
obtain feedback from a verifiable environment, such as tests,
interpreters, or repository states. Acceptance test generation
differs in a crucial way: the implementation is the artifact
being validated, so its observed behaviour cannot safely define
the expected behaviour of generated tests. SATER, therefore,
uses search differently. Its simulated state transitions are
derived from design documentation, while action validity and
coverage are assessed against requirements. This separation
lets SATER recover the benefits of planning and exploration
without treating the implementation as an oracle.TABLE I: Summary of notation.
Sym. Meaning Sym. Meaning
RFunctional requirementsDDesign documentation
TOutput test suiteσPractitioner-facing scenario
τInternal search trajectorys t, at State, action at stept
ˆst+1 Predicted next states T Terminal state
Qt Retrieval query setD t Retrieved documents
Rstory User-story requirementKMax. scenarios per req.
k∗Adaptive-kcutoffsui
t UI description ins t
Model ϕ State simulatorElite ψAction proposer
Critic ωAction/transition scorerFHindsight feedback
cwm Model confidenceVNode value
rtran Transition validityr act Action quality
Tflag Terminal flagA siblings Sibling actions
nSearch-tree nodedNode depth
N(n)Visit count ofn Q(n)Mean value ofn
CUCT exploration constantH node Cached agent histories
III. METHODOLOGY
A. Problem Formulation
Acceptance test generation takes requirements and design
documentation as input and produces user-level scenarios that
validate the system against those specifications. LetR=
{r1, r2, . . . , r M}denote the NL functional requirements, and
letDdenote the available design documentation, including UI
specifications, functional specifications, and operation meth-
ods. The goal is to generate a test suite:
T=GENERATE(R,D) ={σ 1, σ2, . . . , σ N},(1)
where eachσ iis a practitioner-facing acceptance scenario
expressed in business language. Internally, SATER constructs
each scenario from a simulated search trajectory:
τi=⟨(s i0, ai0),(si1, ai1), . . . ,(s iL, aiL)⟩,(2)
wheres t∈ Sis the observable software state at stept, such as
the current screen, visible components, and available actions,
anda t∈ Ais a user action, such as selecting a time slot or
checking that a message is shown. The final scenarioσ iis
a readable rendering ofτ i, so SATER searches fine-grained
transitions while presenting practitioner-facing scenarios. A
valid test suite should satisfy three properties. First, each
action should be feasible in the state where it is proposed.
Second, each predicted transition should be consistent with the
design documentation. Third, the resulting suite should cover
diverse requirements-relevant flows, including alternative and
error paths and edge cases, as specified or implied byR.
B.SATERFramework
Figure 1a and Algorithm 1b summarise the framework. The
search tree is rooted at an initial states 0, the application’s
start page. Each node represents a simulated state-action step
(st, at)along with its scores. At a selected node,Elite
proposes a relevant action using the current state, previously
attempted sibling actions, and hindsight feedbackFfrom
Critic.Modelthen predicts the next stateˆs t+1 from
design documentation, without executing the implementation.
Criticscores the action and transition against the require-
ments and determines whether the trajectory has reached a ter-
minal states T. MCTS uses these scores to update node values

User St ory
C_t
C_t
Node V alue
 - Plan
 - Exploitation
 - Expansion
 - Backup
 - Score Assign
 - Score Assign
Consistency
Check
Flow  
ClassifyScenario
GenerationS_t+1
 S_t+1
S’_t+1
 S’_t+1
ELITE AGENT PROMPT
Role: Expert test designer generating specific test
actions.
Input:
User Story Requirement
Current State
[Optional] Previous Sibling Attempts
[Optional] Hindsight Feedback
Task: Select ONE action from available actions to
interact with visible components.
Base action strictly on provided available actions and
visible components
[If siblings exist] Select action DIFFERENT from
previous attempts
[If feedback exists] Interpret appropriately:
Low-quality feedback →  Refine approach, address
concerns
High-quality feedback →  Explore alternative test flows
Output: {"action": "Selected action description"}A’_t
A’_t - Explored Node
 - Current Node
 - Finish Node
( S_0, A_0 ) 
..., ( S_t,  A_t )
( S_0, A_0 ) 
..., ( S_t,  A_t )
Historical Data Rele. DocsIndex: Software
Domain Docs
A_t
A_tNode
Value
Hindsight
FeedbackModel Agent
(Simulated Softwar e)
Elite Agent
(Action Pr oposing)Critic Agent
(Evaluate Action)
Trajectory InfoFinal Test
Scenarios
C’_t
C’_tTrajectory Buffer - Planned State
 - High Score
 - Low Score
MODEL AGENT PROMPT
Role: Simulate application state transitions by predicting
next state.
Input:
Current State, Action to Execute
Previous Trajectory, Documentation
Task: Simulate action execution and predict resulting
application state.
Output Requirements:
1.UI Description: Observable UI elements after action
2.Visible Components: All interactive elements
displayed
3.Available Actions: Action types applicable to
components
4.UI Changes: Specific modifications from previous
state
5.Confidence Score: [0-1] reflecting prediction
certainty
Output: {"valid": T/F, "next_state": {...}, "confidence":[0,1]}
CRITIC AGENT PROMPT
Role: Critic validating simulation step quality. Input:
Requirements, Historical Trajectory
Current State, Current Action, Predicted State
Attempted Sibling Actions (if any)
Evaluation Criteria (3 Aspects):
1.Transition Logic & Causality
(trajectory_utility_score) Focus: Mechanics &
correctness. Is action valid? Does prediction
logically follow?
2.Test Strategy & Coverage (action_quality) Does
action add unique value for coverage?
3.Terminal State Check (finish_state): TRUE: Goal
outcome executed and confirmed visible, no fu-
rther actions needed; FALSE: Awaiting confirm-
ation, pending execution, or intermediate steps
Output: {"action_quality": float,
"transition_causality": int, "finish_state": bool,
"explanation": "..."}Figure 1a: The SATER framework architecture.
Algorithm 1 Sater F ramework
Require: RequirementsR, Documentation D, Iterations I
Ensure: T est suite T={σ1, . . . , σN}
1: Init root n0with s0; valid trajectories τV←∅
2: fori= 1 toIdo
3: Selection: n←n0
4: while nfully expanded and not terminal do
5: n←arg maxn′UCT( n′); load Hn ▷Eq. 8
6: Expansion & Retrieval:
7: ifnis expandable then
8: Qt←{Rstory}∪{sui
i, ai}∪{sui
t} ▷Eq. 3
9:Dt←∪
q∈Qt{d1, . . . , dk∗q}q ▷Eq. 4
10: at←Eliteψ(st,R, Asib, F); add child nnew ▷Eq. 5
11: Simulation:
12: (ˆst+1, cwm)←Modelϕ(st, at,Dt, τ0:t) ▷Eq. 6
13: (rtran, ract,Tﬂag, F)←Criticω(⟨st, at⟩→ˆst+1, τ0:t,R) ▷Eq. 7
14: V←ract×cwm×˜rtran ; save Hn, F
15: ifTﬂag ord(nnew) =Lmax then
16: τV←τV∪{τnnew}
17: close nif its last two children have V < θ ab
18: Backpropagation:
19: while n̸=n0do
20: N(n) += 1 ;Q(n) +=V−Q(n)
N(n);n←parent( n) ▷Eq. 9
21: V alidation & Generation: T←∅
22: for all τ∈top-2K ofτVby value do
23: (sev,ﬂow,reason)←Discriminator( τ,R) ▷Eq. 10
24:τS← balanced top- K of{τ|sev̸= critical}
25: for all τ∈τSdo
26:T←T∪{ScenGen( τ,R,ﬂow,reason)}
27:T←Dedup( T, δ)
28: return T Figure 1b: SATER algorithm.
and select future branches. After search, terminal trajectories
are passed toDiscriminatorfor whole-trajectory valida-
tion and then converted by scenario generator into business-
language acceptance scenarios, e.g., Gherkin-style [23].
1) Dynamic Knowledge Retrieval:Modelrelies on design
documentation (D) to predict state transitions in the simu-
lated environment. A static retrieval step in standard RAG
approaches [12], [24] is insufficient, as the relevant design
evidence changes as a trajectory develops. Early steps may
require high-level functional specs, while later steps often
require detailed interaction rules for the current screen. So,
we retrieve documentation dynamically at each step, from the
UI and functional specifications inD, each indexed as a chunk.
For a nodenat stept, letτ n=⟨(s 0, a0), . . . ,(s t−1, at−1)⟩
be the trajectory from the root ton, and lets tbe the current
simulated state. We construct a query that combines the target
requirement, the trajectory history, and the current UI context:
Qt={R story} ∪ {sui
i, ai|(si, ai)∈τ n} ∪ {sui
t},(3)
whereR storyis the user story under test andsui
idenotes the
UI-description component of states i.
GivenQ t, we apply adaptive-kretrieval [25] independently
to each query componentq∈Q t. For eachq, document
chunks inDare ranked by text embedding similarity [26] as
[d1, d2, . . . , d |D|], where sim(d i, q)≥sim(d i+1, q). We choose
the cutoff at the largest similarity gap among the topBchunks:
k∗
q= arg max
i∈{1,...,B−1}[sim(d i, q)−sim(d i+1, q)].(4)
The retrieved contextD tis the union of the top-k∗
qchunks over
allq∈Q t. Because the cutoff falls at the largest similarity
drop, a query whose top matches are all strongly relevant
keeps more chunks, while one with a sharp drop keeps fewer,
adapting the context size without a fixedk.
2) Proposal, Simulation, and Critique: Elite Agent.Given
the current states t, requirementsR, sibling actionsA siblings ,and hindsight feedbackF,Eliteproposes the next action:
at=Elite ψ(st,R,A siblings ,F).(5)
The action must be grounded in the state: it can reference
only elements listed ins t’svisible_componentsand
available_actions, and it should be expressed at a
fine interaction granularity, e.g., “select the earliest available
telehealth slot” rather than “book an appointment.”
Conditioning on siblings and feedback reduces redundant
branches;Fis theCriticfeedback attached to the highest-
valued existing child of the node. IfFidentifies a weak or
invalid action,Eliterefines the proposal within the same test
flow. IfFindicates that a previous action was valid,Eliteis
encouraged to explore a different requirement-relevant branch.
Sibling actions further prevent repeated proposals from the
same state.
Model Agent.Given the current states t, actiona t, retrieved
docsD t, and trajectory historyτ 0:t,Modelpredicts next state:
(ˆst+1, cwm) =Model ϕ(st, at,Dt, τ0:t),(6)
whereˆs t+1is the predicted next state andc wm∈[0,1]is the
simulator’s self-reported confidence in the predicted state.
The predicted state is structured asui_description,
visible_components,available_actions, and
ui_changes. We do not provideRdirectly toModel, so
that predicted states follow the design rather than what the
requirements would favour.
Critic Agent.Criticevaluates the proposed step by
comparing the current state, action, and predicted next state
against the requirements:
(rtran, ract,Tflag,F) =Critic ω(⟨st, at⟩ →ˆs t+1|τ0:t,R)(7)
Here,r tran∈[−100,100]measures transition validity, negative
for contradictions, hallucinated UI, or compound actions;
ract∈[0,1]measures whether the action adds a requirement-
relevant test flow not yet covered;T flagindicates whether
the goal outcome is executed, which adds the trajectory to

the terminal pool; andFis hindsight feedback for later
expansions.
To compute the node value, we rescaler tranto[0,1]as
˜rtran= (r tran+100)/200and combine it with the action quality
andModel’s confidence,V=r act·cwm·˜rtran, so that a node
receives a high value only when the action is requirement-
relevant, the predicted transition is valid, and the simulator is
confident.
3) Coverage-Oriented MCTS:The proposal–simulation–
critique step evaluates one candidate transition at a time, and
a single rollout can still follow the most likely path and miss
alternatives. We therefore use MCTS to maintain a search
tree over simulated trajectories and to allocate exploration
toward branches that are both high-quality and underexplored.
Algorithm 1b presents the procedure.
Expansion and Selection.During selection, MCTS tra-
verses the tree from the root to a node for expansion. A node is
expanded until it hasB expchildren; only then does selection
descend to the non-terminal child that maximises the UCT
criterion [21], [27]:
UCT(n) =Q(n) +C√︄
lnN(parent(n))
N(n),(8)
whereQ(n)is the mean value of noden,N(n)is its visit
count, andN(parent(n))is the visit count of its parent.
Breadth comes from this expansion rule andElite’s sibling-
aware proposals: each node receivesB expdistinct actions,
covering different requirement aspects, before any subtree is
deepened, while UCT concentrates later iterations on the most
valuable branches. As for termination, a trajectory ends when
CriticsetsT flagor when it reaches the maximum depth
Lmax, which bounds the accumulation of simulation errors
along a trajectory; a node whose two most recent children
both scoreV < θ abis closed.
Backpropagation and Cached Histories.AfterCritic
assigns the node valueV, MCTS propagates the value to each
ancestor of the expanded node:
N(n)←N(n) + 1, Q(n)←Q(n) +V−Q(n)
N(n).(9)
Each node caches its retrieved documents, hindsight feedback,
and agent historiesH node={H elite,Hmodel,Hcritic}, which are
restored rather than recomputed when the search revisits it,
keeping trajectories consistent and saving LLM calls.
4) Discriminator for Post-Search Validation:A trajectory
can pass every step yet be inconsistent as a whole. We
therefore introduce aDiscriminatoragent that performs
post-search validation before generation. It checks the2K
highest-valued trajectories, whereKis the maximum number
of scenarios per requirement. For each candidate trajectory,
(sev,flow,reason) =Discriminator(τ,R)(10)
where sev∈ {minor,major,critical}grades the worst flaw;
flow∈ {positive,negative}classifies the test flow type; and
reason explains the flaws. Trajectories graded critical are
discarded; minor and major flaws are passed to scenario
generation through reason so that they can be corrected there.5) Test Scenario Generation:The final step transforms val-
idated trajectories into acceptance scenarios that practitioners
can inspect and execute. Valid trajectories are ranked by node
value and at mostKare kept,⌈K/2⌉positive and⌊K/2⌋
negative, with slots that one flow type cannot fill passed to
the other, so that happy paths do not crowd out error paths
and edge cases. The scenario generatorScenGenconverts
each selected state-action trajectory, its flow type, and the Dis-
criminator’s reason into a structured Gherkin-style scenario, a
format commonly used in acceptance testing practice [28];
it preserves the flow type and does not relabel a positive
trajectory as negative. Finally, as sibling branches often share
most of their actions, two scenarios of a requirement count as
near-duplicates when more than a fractionδof their aligned
actions have word-level Jaccard similarity above 0.6; only the
highest-valued scenario of each such cluster is kept.
IV. REQUIREMENTS-AUGMENTEDANDROIDWORLD
To evaluate requirements-driven acceptance test generation,
we construct and release RAW (Requirements-Augmented
AndroidWorld), a benchmark that pairs real applications with
the specification artifacts needed for this task. RAW contains
10 open-source Android applications from AndroidWorld [29],
preserving their executable environments while augmenting
each application with requirements specifications, design doc-
umentation, and practitioner-validated reference test scenarios.
The executables are used only during benchmark construc-
tion, allowing engineers to check artifacts against observed
behaviour; the generation methods evaluated later receive
only the validated requirements and design documentation,
together with one start-screen screenshot per application. We
build on open-source applications because their repositories,
documentation and executable behaviour provide auditable
source material for constructing design-level specifications and
reference scenarios. The dataset is available [13].
A. Benchmark Construction Methodology
RAW is built from authoritative application artifacts rather
than from a model’s prior knowledge. For each application,
the source material consists of the official repository, ap-
plication documentation, screenshots, source-code snippets,
and AndroidWorld task definitions. An LLM is used only
to restructure this source material into design-level business-
language artifacts; no artifact is released until it is inde-
pendently checked and corrected by human experts. This
construction process separates two uses of the application.
During benchmark construction, engineers may execute the
application and inspect its sources to establish ground truth.
During method evaluation, the generation systems never exe-
cute the implementation and receive only the validated require-
ments, design documentation, and a start-screen screenshot.
We provide all instructions and rubrics in our repository [13].
The construction proceeds in three stages.
•Initial drafting.For each AndroidWorld task, Claude
(claude-sonnet-4.5) reads the task goal, execution steps,

TABLE II: Statistics of RAW
App St Sc Docs App St Sc Docs
Camera 6 23 25 Notes 9 15 26
OpenTracks 10 39 35 OsmAnd 8 42 33
AudioRecorder 5 26 51 Retro 8 24 38
ProExpense 8 36 62 Markor 11 42 91
Draw 3 3 16 Clock 5 6 20
Total Count:Stories: 73 Scenarios: 256 Documents: 397
screenshots, documentation, and relevant source-code snip-
pets, then drafts three candidate artifacts: user stories in
Gherkin format, reference test scenarios derived from the
task steps, and design documentation restated from official
sources. These drafts are candidates only.
•Independent expert validation.Three software engineers
with each≥5years of SE experience assessed every
artifact. They checked that user stories reflect actual ap-
plication capabilities and clear acceptance criteria; design
documentation describes design-level behaviour rather than
implementation details; and scenarios are traceable, exe-
cutable, and paired with verifiable expected behaviour.
•Reconciliation and revision.Engineers discussed discrep-
ancies, checked disputed points against application execu-
tion and official sources, and revised artifacts until all three
agreed on correctness. Substantive changes and rationales
were recorded in revision logs [13].
Because the final artifacts are verified against observed
application behaviour and revised through expert agreement,
RAW reflects human-established ground truth rather than raw
model output. The LLM accelerates artifact drafting, but it
does not determine the benchmark content. Since construction
reconciles the artifacts to consensus, reliability rests on this ad-
judication process and the recorded revision logs rather than on
an inter-annotator coefficient, which would be uninformative
once disagreements have been resolved by design.
B. Benchmark Composition
Table II reports the statistics of three artifact types in RAW.
•Requirements specifications.Each task includes 2 to 5
user stories in Gherkin format [28]. These stories state the
acceptance criteria that generated scenarios should satisfy.
•Design documentation.RAW provides design-level docu-
mentation from three views: operation methods describing
interaction patterns such as press, long press, and slide; UI
design specifications describing interface elements, layouts,
and navigation; and functional specifications describing
intended behaviour and business logic. These documents
capture design intent rather than implementation details.
Each application also includes a screenshot of its start screen
fixing the initial state from which test flows start.
•Reference test scenarios.For each user story, RAW pro-
vides engineer-validated reference scenarios. Each scenario
gives one valid way to satisfy the requirement, with steps
that pair user actions with expected software behaviour.
These scenarios are reference solutions rather than exhaus-
tive ground truth, since one user story may admit multiple
valid flows and coverage strategies.C. Evaluation Framework
RAW supports evaluation along two axes: the coverage of
the reference scenarios and the discovery of valid aspects
beyond them, where a novel aspect is a tested behaviour
absent from the reference scenarios (e.g., “verifying settings
persist after navigation”).. We use an LLM as a judge,
with Claude (claude-sonnet-4.5, temperature 0) assessing the
generated suite of each user story in a single call with two
parts: Part A compares the suite with the reference scenarios,
and Part B rates its quality. The judge receives the user
story, its reference scenarios, and the generated scenarios.
The assessment treats a generated scenario that departs from
the reference as acceptable when it is consistent with the
user story and functionally sound and covers the behaviour
through a different but valid test flow, since acceptance testing
admits multiple valid solutions for one requirement, unlike
fixed expected outputs in unit testing. Because the same model
family drafts RAW and judges outputs, we check rather than
assume the absence of judge bias: the baseline ranking in
Sec.V does not favour the judge’s own model family, and
human expert agreement in Sec.V-D tracks the scores.
Part A: Reference-based Assessment.For each reference
scenario, the judge determines whether any generated scenario
covers it at three levels: Fully Covered (complete logical test
flow with matching intents and outcomes), Partially Covered
(addresses the test flow but lacks complete details), and
Not Covered (no generated scenario addresses it). We name
this Ref-Cov and compute Ref-Cov=Fully Covered
Total References. Since
the reference scenario is not the only valid solution for a
user story, we also evaluate whether the generated scenarios
identify novel testing aspects absent from the reference, named
Ref-Nov. We classify a novel aspect as Valid (consistent with
the user story, adds testing value, and contains reasonable
functional logic) or Invalid (contradicts the user story or con-
tains non-existent logic, i.e., hallucinated workflows, UI ele-
ments, or dependencies), and compute Ref-Nov=Valid
Valid+Invalid.
Part B: Subjective Assessment.Independently of the refer-
ences, we assess generated scenarios on five dimensions from
prior work [24], [12]. Two criteria apply throughout: non-
existent logic is a critical failure, and concise scenarios free
of redundant steps and boilerplate are rewarded.
•Relevancemeasures whether generated scenarios stay
within the scope of the user story. A scenario may follow
different flows and still remain relevant to core requirements.
•Completenessdiffers from Ref-Cov. Rather than measuring
alignment with the reference scenarios, it assesses whether
the generated scenario covers different test flows from a user
story perspective, such as happy path, error, and edge cases.
•Correctnessassesses that logic is fully grounded in the user
story, while punishing scenarios that invent steps contradict-
ing or exceeding it, such as verifying states that are not
mentioned or using non-existent buttons.
•Understandabilityassesses whether the artifacts are clear
enough for practitioners to interpret and implement without
ambiguity. Scenarios that avoid redundancy and verbose

boilerplate across test flows score higher; verbose or overly
technical ones score lower.
•Feasibilityevaluates whether a human tester can execute
the scenario without guessing.
Outputs.For each user story, the judge returns coverage
mappings, novel-aspect classifications with justifications, di-
mension scores with one-sentence rationales, and an overall
recommendation. We average each metric over the user stories
of an application. Overall is the mean of the five dimensions.
V. EXPERIMENTALRESULTS
A. Research Questions
Our contributions comprise two components: the SATER
framework and a benchmark RAW. We formulate our Re-
search Questions (RQs) as follows:
•RQ1:How doesSATERperform compared with existing
approaches, and does each component contribute to its
performance?We evaluate SATER on RAW against single-
agent baselines across several backbones, then ablate one
component at a time on a fixed backbone to separate the
contribution of each design choice from model capability.
•RQ2:To what extent does the automated evaluation in
RAWalign with human expert judgment?We examine
the consistency of our evaluation framework by having
the same domain experts from the data annotation process
independently assess generated test scenarios, examining the
agreement with the LLM-as-a-judge in RAW.
•RQ3:What are the strengths and limitations ofSATER
in automated requirements-driven acceptance testing?
Through case studies comparing SATER with baselines, we
qualitatively identify the pros and cons beyond metrics.
B. Experimental Settings
1) Baselines and Configurations:SATER runs multiple
agents on LLM backbones. We compare three groups: single-
agent RAG baselines, SATER variants that change only the
backbone, and ablations that disable one component at a time.
RAG baselines generate test scenarios in a single pass, SATER
variants test whether the gains depend on the backbone, and
the ablations test whether each component contributes.
RAG Baselines.All three baselines use RAGTAG [24],
which retrieves design documentation once at initialization and
generates test scenarios in a single pass without exploration
or refinement. (1) RAG, the default, runsGemini-3.0-Flash
at maximum thinking budget. (2) RAG Claude uses a stronger
model,Claude-Sonnet-4.5[30]. (3) RAG ExSample keeps RAG
but draws 67 samples per test-flow description (201 calls per
user story) and keeps, up to SATER Grok’s scenario count per
user story, the most mutually dissimilar samples.
SATERVariants.These keep the full SATER architecture
and change only the backbone, which tests whether the gains
come from the design rather than the model. (4) SATER Scout
usesLlama-4-Scout[31], an open-source 17B model, to test
the framework with a small model. (5) SATER GrokusesGrok-
4.1-fast, a lightweight model. (6) SATER Gemini usesGemini-
2.5-Flash-Lite[32], the most compact Gemini variant. Weintentionally use lightweight or local models, showing that
SATER remains competitive without a strong backbone.
Ablations Settings.Holding the backbone constant sep-
arates framework design choices from model capability. We
consider three ablations. (7) w/o MCTS removes tree search
entirely, where agents run once along a single trajectory.
This gives a multi-agent single-pass reference, separating
the value of search and its coverage-oriented selection from
agent decomposition. (8) w/o Dynamic Retrieval retrieves
documentation once at initialisation with fixed-k, covering the
setting of the static retrieval strategy used by standard RAG.
This tests whether trajectory-conditioned retrieval improves
grounding during simulated interaction. (9) w/o Discriminator
sends terminal trajectories directly to scenario generation,
skipping post-search validation and flow classification. This
tests whether step-level MCTS rewards alone are sufficient, or
whether whole-trajectory validation is needed before produc-
ing final acceptance tests.
2) Implementation Details:All SATER variants use the
same settings, fixed in preliminary runs:I= 100MCTS
iterations,B exp= 3children per node, maximum depth
Lmax = 8, UCT exploration constantC= 0.5, abandon-
ment thresholdθ ab= 0.3, at mostK= 20scenarios per
requirement (hence2K= 40Discriminatorchecks), and
deduplication thresholdδ= 0.7. Retrieval embeds documents
withall-MiniLM-L6-v2[26], with an adaptive-kwindow
ofB= 15. Agents run at temperature 0.1. All prompts are in
our repository [13].
C. RQ1: Performance Analysis and Ablation Study
Performance against baselines.Table III reports results
across all 10 applications. SATER leads on every dimen-
sion while running on smaller and cheaper backbones than
RAG Claude , so its advantage cannot be read as a model-strength
effect. Both single-pass baselines sit far below SATER on
the primary objectives (average Ref-Cov near 47 for both,
against 82.8 for SATER Grok), and swapping the default
RAG, which already reasons at maximum thinking budget,
for a stronger model in RAG Claude does not narrow this gap.
The bottleneck of single-pass generation, therefore, lies in
exploration rather than model strength, since a strong model
reasoning once still cannot enumerate the requirement space
that acceptance testing demands. Besides, more samples raise
coverage but not grounding. RAG ExSample lifts average Ref-
Cov from 47.0 to 80.6, close to SATER Grok (82.8), yet its
relevance, correctness, and understandability stay near RAG’s,
and SATER leads on these and on valid novel aspects in most
applications. The extra samples mostly reword RAGTAG’s
three test flows rather than add new ones.
The variant comparison supports the same reading. SATER
Scout, built on a 17B open model, still surpasses both commer-
cial baselines on coverage while producing the most concise
and readable scenarios, which suits resource-constrained use.
SATER Grok is the most balanced across dimensions, and
SATER Gem. recovers the most valid aspects beyond the
reference. That three backbones of different size and family

TABLE III: Main Performance on RAW.
App Method Ref-Cov Ref-Nov Rel. Comp. Corr. Und. Feas.
Aud.Rec.RAG 29.40 47.80 3.40 3.60 2.60 2.80 3.40
RAG Claude 42.00 37.40 2.80 4.00 2.40 2.00 3.20
RAG ExSample 83.8061.20 3.00 4.40 2.60 2.80 3.80
SATER Scout 57.80 67.60 4.00 3.60 3.803.804.40
SATER Grok 83.0086.20 4.20 4.60 4.203.604.80
SATER Gem. 56.40 79.40 3.60 4.20 3.20 3.60 4.20
CameraRAG 42.00 62.00 3.67 4.17 3.67 3.67 4.33
RAG Claude 41.33 47.67 3.17 4.67 3.17 2.17 3.00
RAG ExSample 76.50 74.67 3.83 4.50 3.67 2.83 4.33
SATER Scout 82.67 92.50 4.50 4.50 4.504.00 5.00
SATER Grok 97.5093.17 4.33 4.67 4.33 3.50 4.50
SATER Gem. 91.17100.00 5.00 5.00 5.004.00 5.00
ClockRAG 75.00 47.60 3.00 3.60 2.80 2.80 3.60
RAG Claude 65.00 37.40 3.20 4.60 3.20 2.20 4.00
RAG ExSample 100.0064.40 3.20 4.40 3.00 2.80 4.20
SATER Scout 100.0082.20 3.60 4.60 3.60 3.20 3.80
SATER Grok 100.0088.60 4.40 4.80 4.003.204.40
SATER Gem. 74.00 65.40 3.40 4.20 3.403.603.60
DrawRAG 75.00 72.00 5.004.33 4.67 3.33 4.67
RAG Claude 65.00 55.67 3.00 4.00 3.33 2.33 4.00
RAG ExSample 100.0096.67 4.675.004.67 3.675.00
SATER Scout 100.0069.00 4.33 4.67 3.674.004.67
SATER Grok 100.00100.00 5.005.00 5.004.005.00
SATER Gem. 100.00 100.00 5.00 5.00 5.00 4.00 5.00
MarkorRAG 34.55 46.64 3.45 2.91 3.09 3.00 3.64
RAG Claude 45.36 59.73 3.734.553.82 2.82 4.18
RAG ExSample 78.5572.55 3.82 4.36 3.45 3.27 4.27
SATER Scout 46.18 46.00 3.09 3.09 3.003.823.64
SATER Grok 60.82 60.27 3.27 3.55 3.27 3.45 3.64
SATER Gem. 63.4584.64 4.363.913.913.454.36
NotesRAG 71.33 51.11 3.56 4.56 2.89 3.33 4.00
RAG Claude 61.33 43.00 3.11 4.56 2.78 2.11 3.44
RAG ExSample 100.0060.00 3.22 4.56 3.00 2.78 3.89
SATER Scout 100.0090.33 4.56 4.78 4.22 3.67 4.78
SATER Grok 100.0090.89 4.33 4.78 4.00 3.33 4.33
SATER Gem. 93.00 79.78 4.00 4.44 3.67 2.89 4.33
Op.Tra.RAG 27.50 39.40 2.60 3.60 2.30 3.10 2.70
RAG Claude 52.10 43.60 3.00 4.00 2.90 2.40 3.30
RAG ExSample 76.10 51.10 2.70 4.10 2.40 2.70 3.20
SATER Scout 55.70 79.90 4.20 4.20 4.003.904.40
SATER Grok 76.7095.40 4.80 4.80 4.403.704.70
SATER Gem. 77.2093.50 4.50 4.80 4.20 3.60 4.50
OsmAndRAG 30.25 61.25 3.50 4.00 3.38 3.12 4.12
RAG Claude 36.75 75.00 4.25 4.75 5.002.88 4.00
RAG ExSample 45.1280.50 4.00 4.25 3.623.38 4.50
SATER Scout 46.00 62.75 3.50 3.50 3.12 3.25 4.00
SATER Grok 60.50 69.00 3.62 4.25 3.12 2.75 4.00
SATER Gem. 65.7577.50 3.75 4.38 3.50 3.25 4.12
ProExp.RAG 50.62 34.25 3.50 4.00 2.62 2.75 3.50
RAG Claude 41.38 35.12 2.75 4.12 2.50 2.12 3.25
RAG ExSample 65.62 66.12 3.50 3.75 2.75 3.124.00
SATER Scout 51.12 47.50 2.88 3.25 2.62 2.88 3.88
SATER Grok 70.38 55.38 3.38 4.38 2.88 3.00 3.38
SATER Gem. 75.12 82.88 4.00 4.62 3.62 3.25 4.00
RetroRAG 34.00 35.62 3.12 4.12 2.38 3.00 3.75
RAG Claude 34.25 50.00 3.50 4.25 3.38 2.38 3.75
RAG ExSample 79.8869.50 3.62 4.50 3.12 2.884.25
SATER Scout 68.00 73.38 4.25 4.00 3.38 3.38 4.12
SATER Grok 78.7584.50 4.50 4.62 3.623.38 4.00
SATER Gem. 54.88 72.62 4.12 3.88 3.503.504.00
Note:Ref-Cov and Ref-Nov are percentages (0-100); the 5 quality dimen-
sions are mean scores (1-5). Best results within each application in bold.
all outperform the baselines points to the framework, not any
single model, as the source of the gains.
Ablation.Table IV isolates where these gains originate, and
each removed component degrades a separate axis. Removing
search (w/o MCTS) collapses Ref-Cov from 82.77 to 39.11
while Ref-Nov stays high, and the configuration emits underTABLE IV: Ablation results on RAW.
Method Ref-Cov Ref-Nov Over-all #Scen. Scen./US
SATER Grok 82.77 82.34 4.06353 4.84
w/o MCTS 39.11 79.16 3.38 62 0.85
w/o Dynamic Retrieval 37.45 54.29 2.68 232 3.18
w/o Discriminator 42.80 53.14 2.83 275 3.77
Note:#Scen. is the total scenarios generated; Scen./US is per user story.
one scenario per user story, so a single multi-agent rollout still
finds locally plausible flows but, without exploration, cannot
cover the requirement space, the same failure that limits single-
pass methods. Removing dynamic retrieval (w/o Dynamic
Retrieval) gives the lowest coverage and overall quality, even
though it generates enough scenarios, and the drop in overall
quality, with the judge flagging hallucinated UI and scope drift,
shows that initial retrieval grounds the high-level requirement
but not the evolving state, leaving later steps without the
detail they depend on. Removing post-search validation (w/o
Discriminator) again yields many scenarios, yet lowers overall
quality and novelty, since step-level rewards do not guarantee
that a complete trajectory holds together as an acceptance test.
Search supplies coverage, retrieval supplies grounding, and the
Discriminator supplies whole-trajectory validity, so removing
any one harms a different property, and the full result depends
on their combination rather than a single mechanism.
Finding for RQ1
SATERsurpasses the single-agent baselines on every dimension while
running on smaller backbones, including a 17B open model.SATER Grok
is overall the best. More samples raise the baseline’s coverage but not
its correctness or validity. The advantage follows from the architecture
rather than stronger models. The ablations trace this to three complemen-
tary components: search drives coverage, trajectory-conditioned retrieval
grounds later steps, and post-search validation secures whole-trajectory
validity, removing any one of which degrades a different axis.
D. RQ2: Validation of Automated Evaluation
We examine RAW’s evaluation through human expert as-
sessment, where three software engineers independently evalu-
ated SATER Grok, examining human-LLM alignment. Table V
presents inter-annotator agreement.
Human-LLM Agreement Analysis.Comparing automated
LLM-as-judge scores (RQ1) with human evaluations (RQ2)
shows close alignment. Human scores closely track auto-
mated assessments across quality dimensions: relevance (4.98
vs 4.18), completeness (4.93 vs 4.54), correctness (4.76 vs
3.88), understandability (4.99 vs 3.90), and feasibility (4.91
vs 4.28). While human scores trend 0.88 points higher on
average, reflecting expert contextual knowledge, both produce
the same ranking. Both identify the same challenging cases:
AudioRecorder and Camera receive the lowest correctness
scores from both (human: 4.53, 4.67; LLM: 3.80, 4.50), while
simpler applications (Draw, Clock) achieve near-perfect scores
from both (human: 5.00, 4.87; LLM: 5.00, 4.00). This is
consistent with the automated evaluation capturing the quality
differences experts recognise.
Inter-Annotator Agreement and Qualitative Insights.We
report strict exact-match agreement, the proportion of user

TABLE V: Comprehensive Inter-Annotator Agreement Analysis Across Applications and Evaluation Dimensions
Ref-Cov Ref-Nov Relevance Completeness Understand. Correctness Feasibility
APP
Mean
SD
Agr%
Min
Mean
SD
Agr%
Min
Mean
SD
Agr%
Min
Mean
SD
Agr%
Min
Mean
SD
Agr%
Min
Mean
SD
Agr%
Min
Mean
SD
Agr%
Min
Aud.Rec. 98.67 5.16 80.0 80 94.67 9.15 20.0 80 4.73 0.59 40.0 3 4.40 1.06 20.0 2 5.00 0.00 100.0 5 4.53 0.64 20.0 3 4.93 0.26 80.0 4
Camera 100.00 0.00 100.0 100 94.44 9.22 33.3 80 5.00 0.00 100.0 5 5.00 0.00 100.0 5 5.00 0.00 100.0 5 4.67 0.49 16.7 4 5.00 0.00 100.0 5
Clock 100.00 0.00 100.0 100 98.67 5.16 80.0 80 5.00 0.00 100.0 5 4.87 0.35 60.0 4 5.00 0.00 100.0 5 4.87 0.35 60.0 4 4.93 0.26 80.0 4
Draw 100.00 0.00 100.0 100 100.00 0.00 100.0 100 5.00 0.00 100.0 5 5.00 0.00 100.0 5 5.00 0.00 100.0 5 5.00 0.00 100.0 5 5.00 0.00 100.0 5
Markor 100.00 0.00 100.0 100 99.39 3.48 90.9 80 5.00 0.00 100.0 5 5.00 0.00 100.0 5 5.00 0.00 100.0 5 4.73 0.63 45.5 3 4.88 0.42 72.7 3
Notes 100.00 0.00 100.0 100 100.00 0.00 100.0 100 5.00 0.00 100.0 5 5.00 0.00 100.0 5 5.00 0.00 100.0 5 4.89 0.32 66.7 4 4.85 0.36 55.6 4
Op.Tra. 100.00 0.00 100.0 100 99.33 3.65 90.0 80 5.00 0.00 100.0 5 5.00 0.00 100.0 5 5.00 0.00 100.0 5 4.87 0.43 80.0 3 4.93 0.25 80.0 4
OsmAnd 100.00 0.00 100.0 100 99.17 4.08 87.5 80 5.00 0.00 100.0 5 4.96 0.20 87.5 4 4.96 0.20 87.5 4 4.79 0.51 50.0 3 4.96 0.20 87.5 4
ProExp. 100.00 0.00 100.0 100 98.33 5.65 75.0 80 5.00 0.00 100.0 5 5.00 0.00 100.0 5 4.96 0.20 87.5 4 4.71 0.55 25.0 3 4.92 0.28 75.0 4
Retro 100.00 0.00 100.0 100 100.00 0.00 100.0 100 5.00 0.00 100.0 5 4.88 0.34 75.0 4 5.00 0.00 100.0 5 4.56 0.63 50.0 3 4.81 0.40 62.5 4
Overall 99.91 1.39 98.6 80 98.63 5.17 80.8 80 4.98 0.17 95.9 3 4.93 0.35 87.7 2 4.99 0.10 97.3 4 4.76 0.52 50.7 3 4.91 0.31 76.7 3
Note:Mean = Mean score, SD = Standard Deviation, Agr% = Agreement percentage, Min = Minimum score. n = number of user stories.
stories on which all three annotators assign the identical score.
This is a conservative criterion, since it gives no credit for
adjacent ratings, so a 4-4-5 split counts as a disagreement; the
near-ceiling values therefore understate rather than overstate
consistency. Agreement is high across most dimensions: rele-
vance (95.9%), understandability (97.3%), feasibility (76.7%),
Ref-Cov (98.6%), and Ref-Nov (80.8%). Correctness shows
the lowest exact-match agreement (50.7%) alongside a high
mean (95.16%), which indicates the disagreement falls be-
tween adjacent high scores rather than over whether a scenario
is correct. Correctness is the hardest dimension to judge
identically because it requires the deepest reasoning about
whether a scenario’s logic truly satisfies the requirement.
Post-evaluation discussions revealed divergent perspectives
on SATER’s behavior across application complexity levels.
For multimedia applications (AudioRecorder, Camera), one
annotator noted:“The interaction logic for audio and video
is different, [the model] might not understand it well”, sug-
gesting domain-specific challenges. For simpler applications
(Draw, Clock), another annotator observed:“[The method]
performs too well because the software is too simple”, indi-
cating potential over-exploration in constrained feature spaces.
We address these observations through a case study in RQ3.
Finding for RQ2
Human expert scores are consistent with the automated judge: both identify
the same challenging applications (AudioRecorder, Camera) and the same
high-quality ones (Draw, Clock), with the same ranking despite human
scores trending 0.88 points higher. Because the annotators constructed
RAW, we treat this as a consistency check on the rubric rather than
independent validation.
E. RQ3: Qualitative Analysis and Case Studies
To understand SATER’s practical strengths and limitations,
we present a case study from AudioRecorder and summarise
patterns observed across all 10 applications in RAW.
Requirement: “As a first-time user, I want to configure
recording settings when first launching the app, so that I can
customize the audio quality and format for my recordings.”
Performance: SATER Grok achieved perfect Ref-Cov
(100/100) and Ref-Nov (100/100), with high LLM scores in
Relevance (5/5), Completeness (5/5), Correctness (5/5), and
Feasibility (5/5). Understandability scored lower (3/5) due to“significant redundancy” from exhaustive exploration. Human
evaluators scored Relevance (3/5) and Completeness (2/5)
lower, noting scenarios exploring theme/naming preferences
beyond core audio quality settings. SATER generated 8 sce-
narios total; we present two representative examples:
Scenario 3: Multiple Quality Parameters (Comprehensive)
Preconditions: Audio Recorder app displays default recording opening
page; first-time launch with factory settings; menu button accessible
Steps:
1) User taps Menu button to access settings interface
2) User changes audio format (e.g., from default M4A to WA V)
3) User selects higher sample rate (e.g., 48 kHz instead of 44.1 kHz)
4) User increases bitrate setting (e.g., 192 kbps instead of 128 kbps)
5) User taps Save/Apply button to apply all changes
6) User verifies settings persistence by re-entering settings menu
7) User confirms recording interface displays all updated quality specs
Expected: All changes apply successfully; settings persist across naviga-
tion; interface reflects new format (WA V), sample rate (48 kHz), etc.
Scenario 1: Format Selection (Alternative Valid Flow)
Preconditions: Audio Recorder app displays default recording opening
page; menu button accessible
Steps:
1) User taps Menu button to open settings
2) User scrolls to locate format selection option
3) User taps alternative format option (WA V instead of M4A default)
4) User taps Apply button to confirm format change
5) User verifies format persistence by returning to settings
6) User returns to recording opening page and observes specs display
Expected: Format selection updates; settings persist; recording interface
displays WA V format
Note: Scenarios 2 (sample rate only) and 4 (channels only) follow an
identical structure, differing only in the parameter changed. All include
steps 5–6 for persistence verification despite Scenario 3 already validating
this behavior comprehensively.
Results Analysis.Strengths:Scenario 3 exemplifies multi-
parameter testing with clear step-by-step validation grounded
in requirements (5/5 Correctness from both LLM and 4.76/5
human agreement). The systematic workflow correctly models
combined settings changes, file size impact awareness, and
persistence across navigation, showing that SATER captures
AudioRecorder’s interaction logic. The other scenarios in this
APP represent valid alternative test flows that individually ver-
ify format, sample rate, and channel parameters. Scenarios also
explore documented features (context menu access, theme/-
naming preferences) and alternative UI test flows, achieving

5/5 Ref-Nov by discovering testing aspects beyond reference
scenarios.Limitations:While coverage is broad, SATER
also generates valid but partially overlapping scenarios. Suite-
level deduplication (Sec. III-B5) removes scenarios with near-
identical action sequences, but scenarios that share a structure
while varying one parameter, such as Scenarios 2 and 4 here,
differ in enough words to fall below the threshold and remain.
Human annotators perceived theme/naming scenarios as scope
deviation (Relevance: 3/5), while the LLM scored 5/5 since
these features are explicitly documented. This disagreement
reflects requirement ambiguity rather than generation errors.
For simple applications with constrained settings, MCTS-
based exhaustive exploration sometimes produces redundant
coverage. The tradeoff is a design choice: broad exploration
versus consolidated efficiency. SATER achieves high correct-
ness on all applications, over-exploration occurs primarily in
simple applications with fewer than 5 user stories, and domain-
specific challenges arise in multimedia applications requiring
specialized interaction knowledge.
Cost Analysis.We estimate the per-requirement token and
runtime cost of each paradigm. A single-pass LLM baseline
without retrieval makes three generation calls per requirement,
one per test-flow description, using about 1.7K input and 3.5K
output tokens. A RAG baseline makes the same three calls but
augments each prompt with retrieved documentation, raising
input to about 2.7K tokens with similar output. SATER runs
a larger structured search: with 100 MCTS iterations, three
agents per iteration, up to 40 discriminator checks, and 20
scenario-generation calls, the upper bound is 361 calls per
requirement. A requirement finished in about 5-10 minutes on
the lightweight Gemini backbone, against under one minute for
single-pass RAG. For acceptance testing, where coverage and
quality outweigh generation time, this latency is acceptable.
SATER Gemini stays cost-comparable to the Claude baselines
despite its search, because Gemini-2.5-Flash-Lite is priced
at $0.1/$0.4 per million input/output tokens against Claude-
4.5-Sonnet at $3/$15. At these prices RAG Claude costs about
$0.1-0.2 per requirement and SATER Gemini costs about $0.2-
0.4 per requirement, depending on the explored and retained
trajectories. So although SATER issues far more model calls
than a single-pass baseline, the dollar cost stays within roughly
twice that of RAG Claude , and the ablations (Sec. V-C) show the
gains track the removed components rather than call volume,
indicating that architecture rather than inference budget drives
the improvement. Spending more on the baseline does not buy
the same result: RAG ExSample costs about $0.84 per require-
ment, mostly thinking tokens, four times SATER, and still
trails it in correctness and validity (Sec. V-C). Annotators also
valued the search tree itself: one noted that reading through the
branches SATER considered helped them“brainstorm edge
cases and alternative test flows I hadn’t thought of, ”useful for
requirements engineering and design validation beyond testing.
This interpretability is absent in single-shot generation.Finding for RQ3
The case study reveals a design tradeoff:SATERprioritizes broad cover-
age, producing valid scenarios with partial overlap in constrained spaces.
The explicit search tree provides interpretability advantages absent in
black-box generation, serving as a collaborative artifact for requirements
engineering.SATERstays cost-competitive despite its multi-agent search,
since it does not require a strong backbone.
VI. THREATS TOVALIDITY
Construct Validity.RAW scores scenarios by reference-
aspect coverage, valid novel aspects, and five quality dimen-
sions, which capture specification grounding but not down-
stream fault detection or tester productivity. Claude drafts
RAW and also serves as a judge, raising a circular evaluation
concern. This is constrained on two sides: RAW is extracted
from authoritative sources and revised by three experts to
human-established ground truth, not model output; and the
rankings run against judge bias, since RAG Claude would benefit
most yet trails SATER on every non-Claude backbone, with
gains holding across Llama, Grok, and Gemini. RQ2 expert
scores follow the same ranking; since those experts built
RAW, we read RQ2 as a consistency check rather than
independent validation.Internal Validity.Because SATER
searches more than single-pass baselines, the ablations isolate
each component on a fixed backbone, attributing the gains
to search, retrieval, and trajectory validation rather than in-
ference budget alone. We report per-application exact-match
agreement; per-item scores and chance-corrected statistics will
accompany the extended benchmark. Hyperparameters were
set from preliminary runs (Sec. V-B2), and configurations were
run once at temperature 0.1, so run-to-run variance is not
measured.External Validity.RAW covers 10 open-source
Android applications and functional acceptance scenarios,
reflecting a generic development procedure.
VII. CONCLUSION
Acceptance testing needs an oracle for correct behaviour,
and that oracle cannot be the implementation, since it is
the artifact under test. We presented SATER, which supplies
the missing oracle from the specification: anEliteagent
proposes requirements-relevant actions, aModelagent sim-
ulates the resulting state from the design, aCriticagent
judges validity and coverage against the requirements, and a
Discriminatorvalidates whole trajectories before they be-
come scenarios. By embedding these roles in MCTS, SATER
reframes acceptance test generation as lookahead exploration
over specified behaviour rather than one-shot writing, and
never treats the unverified implementation as ground truth.
To evaluate this setting, we constructed and released RAW,
the first benchmark for requirements-driven acceptance testing,
pairing 10 real Android applications with requirements, design
documentation, and practitioner-validated reference scenarios.
On RAW, SATER roughly doubles reference coverage over
single-agent RAG baselines while running on smaller back-
bones, including a 17B open model, so the gains follow from
the architecture rather than a stronger model; the ablations
attribute them to search, trajectory-conditioned retrieval, and

post-search validation, each securing a different property.
Future work includes semantic deduplication of scenarios that
vary only one parameter, robustness to incomplete documenta-
tion, and executing the generated scenarios on the applications,
including with seeded faults, to measure fault detection.
REFERENCES
[1] E. C. D. Santos, P. Vilain, and D. H. Longo, “A systematic literature
review to support the selection of user acceptance testing techniques,”
inProceedings ofthe 40th International Conference onSoftware
Engineering: Companion Proceeedings, pp. 418–419, 2018.
[2] F. Wang, C. Arora, C. Tantithamthavorn, K. Huang, and A. Aleti,
“Requirements-driven automated software testing: A systematic review,”
ACM Transactions onSoftware Engineering andMethodology, 2025.
[3] I. Atoum, M. K. Baklizi, I. Alsmadi, A. A. Otoom, T. Alhersh,
J. Ababneh, J. Almalki, and S. M. Alshahrani, “Challenges of software
requirements quality assurance and validation: A systematic literature
review,” IEEE Access, vol. 9, pp. 137613–137634, 2021.
[4] R. Cherekar, “The future of ai quality assurance: Emerging trends, chal-
lenges, and the need for automated testing frameworks,” International
Journal ofEmerging Trends inComputer Science and Information
Technology, vol. 2, no. 1, pp. 19–27, 2021.
[5] E. Wolf, A. Trendowicz, and J. Siebert, “Quality assessment of software
requirements using artificial intelligence methods: A systematic litera-
ture review,” Information andSoftware Technology, p. 107979, 2025.
[6] A. Korn, L. Zaruchas, C. Arora, A. Metzger, S. Smolka, F. Wang,
and A. V ogelsang, “Reporting llm prompting in automated software
engineering: A guideline based on current practices and expectations,”
arXiv preprint arXiv:2601.01954, 2026.
[7] K. Huang, F. Wang, Y . Huang, and C. Arora, “Prompt engineering
for requirements engineering: A literature review and roadmap,” in
2025 IEEE 33rd International Requirements Engineering Conference
Workshops (REW), pp. 548–557, IEEE, 2025.
[8] Y . Wu, X. Zhou, A. Humayun, M. A. Gulzar, and M. Kim, “Generating
and understanding tests via path-aware symbolic execution with llms,”
arXiv preprint arXiv:2506.19287, 2025.
[9] M. Sch ¨afer, S. Nadi, A. Eghbali, and F. Tip, “An empirical evaluation of
using large language models for automated unit test generation,” IEEE
Transactions onSoftware Engineering, vol. 50, no. 1, pp. 85–105, 2023.
[10] S. Tang, Z. Zhang, Y . Zhang, J. Zhou, Y . Guo, S. Liu, S. Guo, Y .-F. Li,
L. Ma, Y . Xue, etal., “A survey on automated driving system testing:
Landscapes and trends,” ACM Transactions onSoftware Engineering
andMethodology, vol. 32, no. 5, pp. 1–62, 2023.
[11] N. B. Hasan, M. A. Islam, J. Y . Khan, S. Senjik, and A. Iqbal,
“Automatic high-level test case generation using large language models,”
in2025 IEEE/ACM 22nd International Conference onMining Software
Repositories (MSR), pp. 674–685, IEEE, 2025.
[12] F. Wang, C. Arora, Y . Liu, K. Huang, C. Tantithamthavorn, A. Aleti,
D. Sambathkumar, and D. Lo, “Multi-modal requirements data-
based acceptance criteria generation using llms,” arXiv preprint
arXiv:2508.06888, 2025.
[13] Our, “Sater repository,” 2026. https://figshare.com/s/
2f795dad2234705547e4.
[14] T. Straszak and M. Smialek, “Automating acceptance testing with tool
support,” Conference onComputer Science and Information Systems,
2014.
[15] D. Maciel, A. C. Paiva, and A. Silva, “From requirements to automated
acceptance tests of interactive apps: An integrated model-based testing
approach,” International Conference onEvaluation ofNovel Approaches
toSoftware Engineering, 2019.[16] R. Ramler and C. Klammer, “Enhancing acceptance test-driven develop-
ment with model-based test generation,” IEEE International Conference
onSoftware Quality, Reliability andSecurity Companion, 2019.
[17] F. C. team. Jade Copet, Q. Carbonneaux, G. Cohen, J. Gehring, J. Kahn,
J. Kossen, F. Kreuk, E. McMilin, M. Meyer, Y . Wei, D. Zhang, K. Zheng,
J. Armengol-Estap’e, P. Bashiri, M. Beck, P. Chambon, A. Charnalia,
C. Cummins, J. Decugis, Z. V . Fisches, F. Fleuret, F. Gloeckle, A. Gu,
M. Hassid, D. Haziza, B. Y . Idrissi, C. Keller, R. K. Kindi, H. Leather,
G. Maimon, A. Markosyan, F. Massa, P.-E. Mazar’e, V . Mella, N. Mur-
ray, K. Muzumdar, P. O’Hearn, M. Pagliardini, D. Pedchenko, T. Remez,
V . Seeker, M. Selvi, O. Sultan, S. Wang, L. Wehrstedt, O. Yoran,
L. Zhang, T. Cohen, Y . Adi, and G. Synnaeve, “Cwm: An open-weights
llm for research on code generation with world models,” arXiv.org, 2025.
[18] R. Krishna and T. Menzies, “Learning actionable analytics from multiple
software projects,” Empirical Software Engineering, 2017.
[19] R. Saraiva, A. A. Ara ´ujo, A. Dantas, I. Yeltsin, and J. Souza, “Incorpo-
rating decision maker’s preferences in a multi-objective approach for the
software release planning,” Journal oftheBrazilian Computer Society,
2017.
[20] J. Chen, V . Nair, R. Krishna, and T. Menzies, ““sampling” as a baseline
optimizer for search-based software engineering,” IEEE Transactions on
Software Engineering, 2016.
[21] A. Antoniades, A. ¨Orwall, K. Zhang, Y . Xie, A. Goyal, and W. Wang,
“Swe-search: Enhancing software agents with monte carlo tree search
and iterative refinement,” arXiv preprint arXiv:2410.20285, 2024.
[22] Y . Ma, R. Cao, Y . Cao, Y . Zhang, J. Chen, Y . Liu, Y . Liu, B. Li,
F. Huang, and Y . Li, “Lingma swe-gpt: An open development-process-
centric language model for automated software improvement,” arXiv.org,
2024.
[23] Cucumber, “Gherkin expression for acceptance testing,” 2025.
https://cucumber.io/docs/gherkin/reference/.
[24] C. Arora, T. Herda, and V . Homm, “Generating test scenarios from nl
requirements using retrieval-augmented llms: An industrial study,” in
2024 IEEE 32nd International Requirements Engineering Conference
(RE), pp. 240–251, IEEE, 2024.
[25] C. Taguchi, S. Maekawa, and N. Bhutani, “Efficient context selection for
long-context qa: No tuning, no iteration, just adaptive-k,” arXiv preprint
arXiv:2506.08479, 2025.
[26] N. Reimers and I. Gurevych, “Sentence-bert: Sentence embed-
dings using siamese bert-networks,” in Proceedings ofthe 2019
conference onempirical methods innatural language processing and
the9thinternational joint conference onnatural language processing
(EMNLP-IJCNLP), pp. 3982–3992, 2019.
[27] L. Kocsis and C. Szepesv ´ari, “Bandit based monte-carlo planning,” in
European conference onmachine learning, pp. 282–293, Springer, 2006.
[28] I. K. Raharjana, D. Siahaan, and C. Fatichah, “User stories and natural
language processing: A systematic literature review,” IEEE access,
vol. 9, pp. 53811–53826, 2021.
[29] C. Rawles, S. Clinckemaillie, Y . Chang, J. Waltz, G. Lau, M. Fair,
A. Li, W. Bishop, W. Li, F. Campbell-Ajala, etal., “Androidworld:
A dynamic benchmarking environment for autonomous agents,” arXiv
preprint arXiv:2405.14573, 2024.
[30] Anthropic, “Claude system card,” 2026. https://www.anthropic.com/
system-cards.
[31] Meta, “Llama-4,” 2025. https://ai.meta.com/blog/llama-4-multimodal-
intelligence/.
[32] Google, “Gemini system card,” 2025. https://modelcards.withgoogle.
com/model-cards.