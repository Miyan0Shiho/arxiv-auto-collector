# B-MEM: Belief-Grounded Procedural Knowledge Use for LLM Agents

**Authors**: Minsung Kim, Nakyeong Yang, Kang-il Lee, Seunghyun Yoon, Minbeom Kim, Kyomin Jung

**Published**: 2026-12-10 09:19:34

**PDF URL**: [https://arxiv.org/pdf/2612.16400v1](https://arxiv.org/pdf/2612.16400v1)

## Abstract
LLM agents can act more reliably and efficiently by reusing procedural knowledge from past experience or expert demonstrations. This knowledge is distilled into skills and retrieved at inference time to guide task execution. However, directly adding retrieved skills to the context, as in conventional RAG, can lead agents to follow unnecessary or infeasible procedures. We introduce B-MEM, to our knowledge the first framework that grounds skill use in an explicit belief state. B-MEM maintains a natural-language belief about the environment and task progress, inferred from past actions and observations, and uses it to assess each retrieved skill's applicability and utility and to adapt its useful content into execution guidance. As an inference framework, B-MEM achieves the highest success rates among the compared methods on ALFWorld and WebShop while using the fewest environment steps on average. When used to train agents through reinforcement learning, B-MEM achieves state-of-the-art performance, reaching an average success rate of 98.8\% on ALFWorld and a score of 90.3 on WebShop. Integrated into a production-grade CLI agent, B-MEM also improves performance on SkillsBench with skills retrieved in the wild. These findings suggest that grounding skill adaptation in an explicit belief state enables agents to use skills more reliably.

## Full Text


<!-- PDF content starts -->

B-MEM: Belief-Grounded Procedural Knowledge Use for LLM Agents
Minsung Kim1, Nakyeong Yang2, Kang-il Lee3, Seunghyun Yoon4,
Minbeom Kim5 †,Kyomin Jung1 †
1Seoul National University,2MPI-SWS,3KAIST,4Adobe Research,5SK hynix Inc.
{kms0805, kjung}@snu.ac.kr,research@minbeom.kim
Abstract
LLM agents can act more reliably and effi-
ciently by reusing procedural knowledge from
past experience or expert demonstrations. This
knowledge is distilled intoskillsand retrieved
at inference time to guide task execution. How-
ever, directly adding retrieved skills to the con-
text, as in conventional RAG, can lead agents
to follow unnecessary or infeasible procedures.
We introduce B-MEM, to our knowledge the
first framework that grounds skill use in an ex-
plicit belief state. B-MEMmaintains a natural-
language belief about the environment and
task progress, inferred from past actions and
observations, and uses it to assess each re-
trieved skill’s applicability and utility and to
adapt its useful content into execution guidance.
As an inference framework, B-MEMachieves
the highest success rates among the compared
methods on ALFWorld and WebShop while us-
ing the fewest environment steps on average.
When used to train agents through reinforce-
ment learning, B-MEMachieves state-of-the-
art performance, reaching an average success
rate of 98.8% on ALFWorld and a score of
90.3 on WebShop. Integrated into a production-
grade CLI agent, B-MEMalso improves perfor-
mance on SkillsBench with skills retrieved in
the wild. These findings suggest that ground-
ing skill adaptation in an explicit belief state
enables agents to use skills more reliably.1
1 Introduction
Large language model (LLM) agents perform a
wide range of multi-step tasks through interaction
with their environments (Yao et al., 2022b; Shrid-
har et al., 2020; Yao et al., 2022a; Xi et al., 2025).
Across related tasks, recurring procedures and fail-
ure modes create opportunities to reuse lessons
from prior interactions and avoid repeated trial and
†Co-corresponding authors.
1Code is available at https://github.com/kms0805/
B-Mem.error. Recent approaches capture these lessons by
extracting procedural knowledge from execution
trajectories or expert demonstrations and storing
it in external memory (Zhao et al., 2024; Ouyang
et al., 2026; Shi et al., 2026; Xia et al., 2026; Min
et al., 2026). This procedural knowledge is or-
ganized intoskills, which agents retrieve when
performing similar tasks and incorporate into the
model’s context (Su et al., 2026).
However, using procedural knowledge intro-
duces an additional challenge beyond retriev-
ing factual knowledge in conventional retrieval-
augmented generation (RAG) (Lewis et al., 2020).
Agents must critically assess not only whether re-
trieved information is relevant, but also whether
the procedures it prescribes are appropriate under
current conditions (Lin et al., 2026; Wang et al.,
2026b). The suitability of a procedure depends on
constraints and task progress revealed through inter-
action. Retrieved procedures may prescribe actions
that are infeasible or steps that are no longer nec-
essary. Yet most existing skill-augmented agents
simply insert retrieved skills into the model’s con-
text (Kang et al., 2026; Zheng et al., 2026; Su et al.,
2026; Jiang et al., 2026a). As a result, LLM agents
may over-apply task-relevant procedures in their
context even when those procedures are infeasible
or unnecessary in the current situation, leading to
unreliable task execution (Tank and Nama, 2026;
Wang et al., 2026b).
In this paper, we hypothesize that skill adapta-
tion can be more effective when grounded in an ex-
plicitbelief state, which represents the agent’s cur-
rent estimate of the environment and task progress
based on prior actions and observations. Prior work
on LLM agents has shown that explicitly maintain-
ing a natural-language belief state, rather than leav-
ing state estimation implicit in the policy, improves
decision-making in partially observable environ-
ments (Jiang et al., 2026b; Lidayan et al., 2025;
Kim et al., 2025). We extend this principle to skill
1
arXiv:2612.16400v1  [cs.AI]  10 Dec 2026

(a) Direct skill-augmented agent
(b) B-MEM (ours)
Context
Goalg
Observationo t
Historyh tRetrieval
Top-kskills
Skill bankMReason & actContext
Goalg
Observationo t
Historyh tRetrieval
Top-kskills
Skill bankMReason & act
Contextg, h t
SkillsM t
Choose actiona t.qt Mt
ot+1
Belief update
Confirmed facts
Open facts
Remaining planSkill adaptation
Applicability Utility
Fits the
current belief?Helps with
what remains?
Retain / modify / omitContextg, h t
Beliefb t, adapted skillu t
Choose actiona t.qt Mt ut
Beliefb t
ot+1
Figure 1:Belief-grounded procedural knowledge use.(a) A direct skill-augmented agent passes retrieved skills to
the policy without explicit skill adaptation. (b) B-MEMupdates a natural-language belief state from the agent’s
actions and observations and evaluates retrieved skills from two perspectives. It assesses theirapplicabilityunder
current constraints and theirutilityfor the remaining task objectives, then adapts them into execution guidance for
the policy. A single modelπ θperforms belief updating, skill adaptation, and action selection.
adaptation, where agents must determine whether
retrieved procedures are compatible with observed
constraints and useful for objectives that remain
unmet. Rather than relying on the policy to implic-
itly reconcile retrieved skills with its interaction
history, we make both state estimation and skill
adaptation explicit, using the belief state to adapt
retrieved skills into guidance suited to the agent’s
current situation.
To this end, we introduce B-MEM, a frame-
work for belief-grounded procedural knowledge
use, whose overall process is illustrated in Figure 1.
B-MEMexplicitly maintains and updates a natural-
language belief state of the environment and task
progress based on the agent’s actions and obser-
vations. Upon retrieving a skill, it evaluates the
skill from two perspectives. First, it assessesap-
plicabilityby checking whether the current belief
state supports the procedure’s preconditions and
whether its prescribed actions are compatible with
observed constraints. Second, it assessesutilityby
considering how the procedure and its associated
knowledge could contribute to the remaining task
objectives. Guided by these assessments, B-MEM
selectively incorporates and adapts the retrieved
skill into execution guidance for subsequent action
selection.
We evaluate B-MEMon embodied and web-
shopping tasks with proprietary and open-weight
LLMs. Our experiments show that, as an inferenceframework, B-MEMimproves task performance
and execution efficiency over skill-augmented base-
lines that do not explicitly adapt skills based on
belief states. We further investigate B-MEMas
a foundation for reinforcement learning on agen-
tic tasks, motivated by the hypothesis that reliable
skill use helps the agent learn the task environ-
ment more effectively and sample-efficiently. With
reinforcement learning, B-MEMachieves state-of-
the-art performance, reaching an average success
rate of 98.8% on ALFWorld and a score of 90.3
on WebShop, supporting its value as a framework
for not only inference but also training. We also
observe that the agent progressively relies less on
skill retrieval while maintaining high success rates,
suggesting that it gradually internalizes skill knowl-
edge into its model parameters. Finally, we apply
B-MEMto a production-grade CLI agent (OpenAI,
2025) with skills retrieved in the wild (Liu et al.,
2026) and show that its benefits extend to practical
scenarios.
2 Related Work
LLMs as decision-making agents.LLM agents
interleave reasoning with actions and use environ-
ment feedback to revise their decisions (Yao et al.,
2022b) in interactive environments (Shridhar et al.,
2020; Yao et al., 2022a). A central challenge is
partial observability(Kaelbling et al., 1998; Small-
wood and Sondik, 1973). The information needed
2

for a decision is distributed across past observations
and actions rather than available in a single obser-
vation. Recent work therefore has agents maintain
an explicitbelief state, a natural-language sum-
mary of their interactions that describes the esti-
mated state, task progress, and remaining uncer-
tainty (Kim et al., 2025; Lidayan et al., 2025; Jiang
et al., 2026b; Singh et al., 2026), which improves
task performance and execution efficiency. These
works use the belief to select actions or to com-
press the context. We further use it to decide how
retrieved procedural knowledge should be applied.
Skill-augmented agents.LLM agents increas-
ingly draw on external memory to reuse experience
accumulated across tasks and sessions, supporting
continual improvement and more reliable task ex-
ecution (Zhao et al., 2024; Chhikara et al., 2025;
Ouyang et al., 2026; Xia et al., 2026; Shi et al.,
2026). Reusable procedural knowledge is orga-
nized intoskills, which agents retrieve and incorpo-
rate into the model’s context as guidance for task
execution. Research on skill retrieval further inves-
tigates how to select skills relevant to a given task
(Kang et al., 2026; Zheng et al., 2026). However,
even task-relevant procedures may become infea-
sible or unnecessary as environmental constraints
and task progress are revealed through interaction.
Recent analyses report that when retrieved skills
are inserted into the context as they are, agents tend
to over-apply them, taking unnecessary or infea-
sible actions and showing unstable performance
(Tank and Nama, 2026; Lin et al., 2026; Wang
et al., 2026b; Hu et al., 2026). Some approaches
refine or reconstruct retrieved skills based on the
task and recent observations (Wei et al., 2025; Wu
et al., 2026), but do not explicitly condition this
adaptation on a maintained belief state. Our work
distinguishes a skill’s relevance to the task from
its applicability under current constraints and its
utility for the remaining objectives, and grounds
both judgments in the agent’s explicit belief state.
3 Method
We first present the problem setup, then introduce
the B-MEMframework, and finally describe how
agents are trained with B-MEMthrough reinforce-
ment learning.
3.1 Problem Setup
We formulate the skill-augmented agent learning
problem as a finite-horizon partially observableMarkov decision process (POMDP) (Smallwood
and Sondik, 1973; Kaelbling et al., 1998). For
a given task goal g, the POMDP is defined by
(S,A,O, P,Ω, r g, H). Here, S,A, andOde-
note the state, environment-action, and observation
spaces, respectively. The transition distribution
isP(s′|s, a) , and the observation distribution
isΩ(o|s) . The task reward for goal gisrg,
andHis the maximum number of environment
actions. At step t, the agent receives an observation
ot∼Ω(· |s t)without observing the latent state
st∈ S. It then selects an action at∈ A, yielding
st+1∼P(· |s t, at). The objective is to complete
the goal within the action horizon.
The agent uses a language model πθto generate
its responses. Its available context htcontains the
current observation and retained records of prior
observations, actions, and reasoning. The agent
also has access to an external skill bank M, where
each skill consists of a name, a description, and
content encoding procedural knowledge. Given a
query q, a retriever Retk(q;M) returns the top- k
skills.
3.2 B-MEMFramework
B-MEMgrounds procedural knowledge use in an
explicit belief state that evolves with the interac-
tion history. At each environment step, a single
model πθupdates the belief, decides whether to
query the skill bank, assesses and adapts any re-
trieved skills, and selects an action. The belief,
query, and action are generated in turn within the
agent’s response, whereas skill adaptation uses an
additional call to the same model with an adapta-
tion instruction padapt . The framework can be used
through prompting or subsequent training. Algo-
rithm 1 summarizes the inference procedure, and
Figure 2 illustrates its main steps in ALFWorld.
Detailed instructions are provided in Appendix F.
3.2.1 Belief Update
In the POMDP formulation, the belief state is the
posterior over Sgiven the interaction history (Kael-
bling et al., 1998). Computing this posterior re-
quires PandΩ, which are unknown for language-
agent tasks. B-MEMinstead maintains a natural-
language belief bt, a recursively updated estimate
of the environment state and task progress, follow-
ing prior work (Lidayan et al., 2025; Jiang et al.,
2026b).
At each environment step, the agent updates its
belief from the previous belief and the currently
3

Goalg:Put a clean spatula on the dining table. ALFWorld • Example of B-MEM inference
(a) Belief update (b) Belief-grounded skill adaptation
bt∼πθ(· |g, h t, bt−1) ut∼πθ(· |p adapt , g, ot, bt, Mt)
Previous beliefb t−1
Spatula 2 found on countertop 2.
Not yet held. Cleanliness unknown.
Cabinets 1–4, drawers 1–5 checked.
New observationo t
“Y ou pick up the spatula 2
from the countertop 2.”
Updated beliefb t
I hold spatula 2. Pickup is complete.
Cleanliness unknown. Not examined yet.
Cabinets 1–4, drawers 1–5 checked.
Nothing else is complete.Retrieved skillm∈M t Past task: clean a knife and place it
Search and
pick upClean at
sinkbasinPlace on
dining table
Assess under the updated belief
Applicability Utility
Cleaning applies to a spatula.
Clean only if needed.Skip search and pickup.
Keep cleaning and placement.
bt
Adapted skillu t
Y ou already hold spatula 2, and it must be clean before it goes on the dining
table. Examine spatula 2 first. If it is not clean, clean it at sinkbasin 1. Then
go to diningtable 1 and put spatula 2 on it.
(c) Action selection at∼πθ(· |g, h t, bt, ut) Action:examine spatula 2
Figure 2:Example of B-MEMinference.(a) The belief update (Eq. 1) incorporates pickup feedback to confirm
possession while leaving cleanliness open. (b) Belief-grounded skill adaptation (Eq. 2) turns a knife-cleaning skill
into an adapted skill for the held spatula, omitting completed search and pickup and keeping the remaining work.
(c) Action selection (Eq. 3) uses the updated belief and guidance.
Algorithm 1B-MEMInference
Require: Goal g, model πθ, adaptation instruction padapt ,
skill bankM, retrieverRet k, action horizonH
1: Observeo 0and initializeh 0andb−1=∅
2:fort= 0, . . . , H−1do
3:b t∼πθ(· |g, h t, bt−1)
4:q t∼πθ(· |g, h t, bt)
5:u t←∅
6:ifq t̸=∅then▷Retrieve if needed
7:M t←Ret k(qt;M)
8:u t∼πθ(· |p adapt, g, o t, bt, Mt)
Assess applicability and utility.
Retain, modify, or omit skill content.
9:end if
10:a t∼πθ(· |g, h t, bt, ut)
11: Executea tand receiveo t+1and termination signal
12:ifthe episode terminatesthen
13:break
14:end if
15: Updateh t+1with the new observation and
records(b t, qt, ut, at), retaining recent context
16:end for
available evidence according to
bt∼πθ(· |g, h t, bt−1),(1)
withb−1=∅ . Its content covers the estimated
current state, completed and remaining work, and
unverified facts. The update is instructed to re-
tain relevant evidence, revise contradicted assump-
tions, and keep observations apart from hypotheses.
Figure 2(a) illustrates how beliefs are updated in
explicit natural language in response to new obser-
vations.3.2.2 Belief-Grounded Skill Adaptation
Given the updated belief, the agent decides whether
to retrieve skills and, if so, adapts them to the cur-
rent situation. The agent is prompted to query the
bank when uncertain and generates qt∼π θ(· |
g, ht, bt), where qt=∅ denotes acting without
retrieval. For a nonempty query, a fixed retriever
Retkreturns the top- kskills Mt= Ret k(qt;M) .
The same model combines and adapts these skills
into a single adapted skill utthat provides execu-
tion guidance for the current situation as
ut∼πθ(· |p adapt, g, o t, bt, Mt).(2)
The adaptation instruction padapt asks the model to
assess two distinct properties of each skill relative
to(g, o t, bt).Applicabilityasks whether the skill’s
preconditions are supported by the current belief
and whether its procedure is compatible with the
observed constraints.Utilityasks how the proce-
dure and the knowledge it carries can contribute to
the remaining task objectives. A skill may be ap-
plicable but unhelpful when its subgoal is already
complete. A precondition that the belief marks as
open calls for conditional guidance or verification
rather than being treated as satisfied.
The output utmay retain, modify, or omit indi-
vidual parts of Mt, so selection is over procedural
content, not merely over whole skills. If no con-
tent is useful, skill adaptation returns ut=∅. We
4

also set Mt=ut=∅ when qt=∅. Figure 2(b)
illustrates how a knife-cleaning skill becomes guid-
ance for the held spatula. The adapted skill omits
completed search and pickup while retaining con-
ditional cleaning and placement.
3.2.3 Action Selection
The model then samples an action conditioned on
the same belief and the resulting adapted guidance
as
at∼πθ(· |g, h t, bt, ut).(3)
When no guidance is available, the model acts from
its context and belief alone. The resulting observa-
tion informs the next belief update.
3.3 Training with Reinforcement Learning
We train the policy πθwithin the B-MEMinterac-
tion framework using reinforcement learning. We
initialize the policy by cold-start supervised fine-
tuning (SFT) (Ouyang et al., 2022) on successful
demonstrations collected with B-MEMand then
further optimize it with GRPO (Shao et al., 2024)
following other skill-based RL work (Xia et al.,
2026; Wu et al., 2026).
For each training task, the policy samples a
group of Gepisodes {τi}G
i=1, and episode ire-
ceives a terminal return Ridetermined by task suc-
cess. GRPO computes each episode’s advantage
by normalizing its return within the group,
ˆAi=Ri−mean({R j}G
j=1)
std({R j}G
j=1),(4)
and the policy maximizes the clipped surrogate
objective
J(θ) =1
GG∑︂
i=11
|τi|∑︂
t∈τimin(︁
ρi,tˆAi,¯ρi,tˆAi)︁
−β D KL(︁
πθ∥πref)︁
,(5)
where τiranges over the tokens the policy gener-
ated in episode i,ρi,tis the likelihood ratio of such
a token under the current and the rollout policy,
¯ρi,t= clip(ρ i,t,1−ϵ,1 +ϵ) , and πrefis the fine-
tuned initialization. As in inference, a single policy
πθproduces every output of an episode, including
both the agent’s responses (belief bt, query qt, and
reasoning with action at) and the skill-adaptation
responses utof Eq. 2. Environment observations
and injected guidance are context only and receive
no loss. When skill-adaptation responses are in-
cluded in the objective, their tokens receive thesame episode advantage as the agent’s responses,
without a separate reward or loss weight.
To control retrieval frequency during training,
we optionally penalize episodes whose query
counts fall outside a target range [nmin, nmax].
When enabled, this penalty modifies the return used
to compute the advantages in Eq. 4 according to
Ri=R base,i−λ1{N q,i/∈[n min, nmax]},(6)
where Rbase,i is the task return, Nq,iis the number
of queries in episode i, and λcontrols the penalty
strength. Without this penalty,R i=R base,i .
4 Experiments
We evaluate whether B-MEMenables reliable skill
use across skill-augmented agent settings through
three research questions.
RQ1. Is B-MEMeffective as an inference frame-
work for skill-augmented agents (Sec-
tion 4.1)?
RQ2. Does reliable skill use help the agent learn
the task environment efficiently through re-
inforcement learning (Section 4.2)?
RQ3. Does B-MEMextend to a production-grade
CLI agent (Section 4.3)?
4.1 RQ1: B-MEMIs an Effective
Skill-Augmented Generation Framework
We compare B-MEMwith direct skill augmenta-
tion and with prior skill-adaptation methods that
do not condition on an explicit belief state, and
then examine how belief-grounded adaptation con-
tributes to the gains through component ablations
and an inference-cost analysis.
4.1.1 Experimental Setup
Benchmarks.We use ALFWorld (Shridhar et al.,
2020) for embodied household tasks and WebShop
(Yao et al., 2022a) for web-shopping tasks. We
report success rate (SR) and the mean number of
environment steps over all episodes.
Baselines.We include ReAct (Yao et al., 2022b)
as a baseline that does not use skills, alongside two
skill-augmented baselines from Wei et al. (2025).
ExpRAG directly inserts retrieved skills into the
agent’s context, while ReMem refines them based
on the task goal and recent history. We also include
MemHarness (Wu et al., 2026), another memory
reconstruction method that incorporates the most
recent observation when reconstructing retrieved
5

GPT-6-luna Qwen3-235B-A22BQwen2.5-7B
(Finetuned)Average
Method SR (%)↑Steps↓SR (%)↑Steps↓SR (%)↑Steps↓ SR (%)↑ Steps↓
ALFWorldReAct 65.7 25.7 48.6 32.4 45.7 33.1 53.3 30.4
ExpRAG 76.4 21.9 66.4 27.9 75.7 23.6 72.9 24.4
ReMem 72.1 24.2 55.7 30.8 77.9 22.4 68.6 25.8
MemHarness 82.1 18.8 52.9 33.9 70.7 23.3 68.6 25.3
B-MEM(ours)90.717.872.925.982.920.2 82.1 21.3
WebShopReAct 26.0 14.0 11.6 13.1 25.2 10.1 20.9 12.4
ExpRAG 32.0 12.4 6.0 13.9 40.0 8.2 26.0 11.5
ReMem 18.8 13.3 7.6 14.2 41.2 8.2 22.5 11.9
MemHarness 27.6 14.0 2.0 14.3 20.4 12.7 16.7 13.7
B-MEM(ours)36.811.621.212.142.88.5 33.6 10.8
Table 1:Framework evaluation before task-specific RL.Success rate (SR, %) and mean environment steps per
episode on ALFWorld and WebShop. Average (shaded) is the unweighted mean over the three models. ExpRAG and
ReMem use our fixed skill bank without a belief. MemHarness uses its released memory bank and adaptation prompt
in the same harness. Bold / underline mark the best / second-best SR in each column within each environment.
memories. Neither ReMem nor MemHarness con-
ditions skill adaptation on an explicit belief state.
All methods run in the same interaction harness.
ExpRAG, ReMem, and B-MEMshare our skill
bank, while MemHarness uses its released bank.
Implementation.We evaluate GPT-6-luna
(OpenAI, 2026), Qwen3-235B-A22B (Yang et al.,
2025a), and Qwen2.5-7B-Instruct (Yang et al.,
2025b); the first two use prompting only, and the
7B model is supervised-finetuned on GPT-6-luna
trajectories from each benchmark’s training tasks
so that it follows each framework’s interaction
protocol. Following prior work (Li et al., 2026b),
we construct each bank by using Qwen3-235B-
A22B to extract skills from expert trajectories
for the benchmark’s training tasks, released in
AgentTraj-L (Xi et al., 2025). Each skill consists of
a name, a description, and content, and we retrieve
the top- kskills by cosine similarity between the
BGE-M3 embeddings (Chen et al., 2024) of the
query and each skill’s description. To focus on
reliable skill use, we keep the skill banks fixed
throughout.
4.1.2 Results
Main Results.As shown in Table 1, B-MEM
achieves the highest success rate for all three mod-
els in both environments. It also achieves the high-
est average success rate and takes the fewest en-
vironment steps on average, improving both task
performance and execution efficiency.
ReMem and MemHarness, which refine re-
trieved skills without an explicit belief, can un-
derperform ExpRAG’s direct use of retrieved skills,ALFWorld WebShop
Method SR (%)↑Steps↓SR (%)↑Steps↓
w/o adaptation 79.3 22.5 29.7 11.7
w/o belief conditioning 78.8 23.2 25.1 12.1
B-MEM(full)82.121.333.610.8
Table 2:Component ablations of B-MEM.Average
SR (%) and steps over the three models of Table 1. Per-
model results are in Appendix Table 4. Bold / underline
mark the best / second-best SR in each column.
and their ranking relative to ExpRAG varies across
models. In contrast, B-MEMconsistently outper-
forms all baselines across models and environ-
ments. These results suggest that adapting skills
from only the task goal and recent observations
is limited. Grounding adaptation in the agent’s
explicit belief is important for determining which
parts of a skill still apply.
Ablations.Table 2 reports two component ab-
lations of B-MEM. In both variants, the belief
remains in the policy model’s context, so only the
handling of retrieved skills changes.w/o adapta-
tionskips the adaptation call and places the re-
trieved skills in the policy model’s context un-
changed, leaving the policy model to apply them
using its belief.w/o belief conditioningkeeps the
adaptation call but omits the belief from its context,
so skills are adapted from the task goal and the
current observation alone before being placed in
the policy model’s context.
The full framework achieves the highest average
success rate in both environments. Without belief
6

ALFWorld SR (%) WebShop
Method Pick Look Clean Heat Cool Pick2 Average Score SR (%)
RL without skills
PPO 92.3 64.0 92.5 89.5 80.3 68.8 80.4 81.4 68.7
RLOO 87.6 78.2 87.3 81.3 71.9 48.9 75.5 80.3 65.7
GRPO 90.8 66.1 89.3 74.7 72.5 64.7 77.6 79.3 66.1
GiGPO 97.7 82.798.883.7 89.3 79.2 90.8 84.4 72.8
RL with skills or memory
EvolveR 64.9 33.3 46.4 13.3 33.3 33.3 43.8 42.5 17.6
SkillRL 97.9 71.4 90.0 90.0 95.5 87.5 89.9 85.2 72.7
Skill1100.098.6 97.3 99.296.1 96.0 97.5 89.7 82.9
MemHarness 87.0 78.6 97.0 87.5 71.4 90.0 85.2 87.4 75.6
B-MEM(ours) 99.0 100.0 98.897.9 98.7 98.6 98.8 90.382.0
Table 3:Comparison with RL-based agents using Qwen2.5-7B-Instruct .ALFWorld success rate and WebShop
score and success rate (SR). For WebShop, the score is the average reward measuring how well the purchased
product matches the requested attributes, options, and price, and SR is the fraction of episodes with a perfect match.
Bold / underline mark the best / second-best values in each column.
conditioning, adapted skills offer no advantage over
raw skills, even though the policy model retains
access to the belief state. Since the belief is present
in the policy model’s context in both variants, this
gap does not stem from the belief’s availability to
the agent. Rather, the belief must be visible during
adaptation itself, and adaptation is beneficial only
when it is grounded in the agent’s current state.
Inference Cost.Table 6 compares the inference
cost of B-MEMand w/o adaptation using the fine-
tuned Qwen2.5-7B agents on ALFWorld. B-MEM
requires fewer steps than w/o adaptation while
achieving a higher success rate. Fewer steps entail
fewer policy calls, and the resulting reduction in
policy computation offsets most of the additional
cost of the skill adaptation calls. As a result, the
total inference cost per episode remains nearly un-
changed, at 390 TFLOPs for B-MEMversus 382
TFLOPs for w/o adaptation.
4.2 RQ2: B-MEMEnables Effective
Reinforcement Learning
Reliable skill use can also help an agent learn the
task environment efficiently during policy optimiza-
tion, since adapted skills point the policy toward
actions that succeed before it has discovered them
on its own. We test whether this leads to effective
RL by training B-MEMon ALFWorld and Web-
Shop with the procedure of Section 3.3, examining
final task performance and how skill use changes
as the agent learns.4.2.1 Experimental Setup
Training.Following skill-augmented RL work
(Xia et al., 2026; Shi et al., 2026), we cold-start
Qwen2.5-7B-Instruct with supervised finetun-
ing on successful GPT-6-luna demonstrations col-
lected with B-MEM, and then train it with GRPO as
described in Section 3.3, with the full configuration
given in Appendix A.3.
Baselines.We compare with RL-only methods,
including PPO (Schulman et al., 2017), RLOO (Ah-
madian et al., 2024), GRPO (Shao et al., 2024), and
GiGPO (Feng et al., 2026), and with memory- or
skill-augmented RL methods that retrieve, evolve,
or reconstruct procedural knowledge, including
SkillRL (Xia et al., 2026), Skill1 (Shi et al., 2026),
and MemHarness (Wu et al., 2026).
4.2.2 Results
Table 3 shows that B-MEMachieves state-of-the-
art performance among the compared methods,
with an average ALFWorld success rate of 98.8%
and a WebShop score of 90.3. These results sup-
port our hypothesis that reliable skill use helps the
agent learn the task environment efficiently. While
the other skill-based RL agents co-evolve their skill
libraries during training, B-MEMachieves these
results with a fixed skill bank by learning to use its
skills robustly.
Skill Internalization Dynamics.Figure 3 shows
how this learning unfolds. Early in training, the
agent relies on retrieved skills, and belief-grounded
skill use lets its success rise quickly and stably. As
7

708090100Success (%)(a) Training success
0 20 40 60 80
Trainer iteration0246Queries / episode(b) Training query usew/o query penalty w/ query penaltyFigure 3:Task performance and skill use during RL
on ALFWorld.Training success (a) and queries per
episode (b) without and with the query penalty.
training proceeds, the agent queries the skill bank
less and less while its success keeps improving, and
by the end it solves tasks with almost no retrieval.
This pattern suggests that the knowledge carried by
the skills has been absorbed into the model’s pa-
rameters, consistent with skill internalization (Lu
et al., 2026; Wang et al., 2026a), in which skills
first support efficient learning of the task environ-
ment and are then no longer needed at inference.
When continued skill use is desirable, for example
if the environment or the skill bank may change,
the query penalty of Eq. 6 keeps the agent query-
ing throughout training while its success remains
comparable.
4.3 RQ3: B-MEMExtends to a
Production-Grade CLI Agent
We further evaluate B-MEMin a production-grade
CLI agent that uses skills retrieved in realistic sce-
narios.
4.3.1 Experimental Setup
We evaluate on SkillsBench (Li et al., 2026a) under
the most realistic skill-usage setting of Liu et al.
(2026), where the hand-written skills are removed
and the agent receives the top-five skills retrieved
from 34k real-world skills. We run the Codex CLI
agent (OpenAI, 2025) with GPT-6-luna andGPT-
6-sol without skills, with the retrieved skills, and
with B-MEM, and report the mean verifier reward.
To implement B-MEMin the Codex CLI agent,
we use a Codex PostToolUse hook that inserts the
30 40 50
Mean reward (%)GPT-6-luna
GPT-6-sol30.9
34.2
34.8
47.4
48.2
51.3No skill Top-5 skills Top-5 skills + B-MEMFigure 4:Codex on SkillsBench in the realistic skill-
usage setting.Mean reward over 84 tasks under three
conditions. The agent uses no skills, the top-five re-
trieved skills, or B-MEMwith those skills.
B-MEMinstruction into the agent’s context when
it loads a skill file, so that the agent states its be-
lief about the environment and the task and adapts
the retrieved skills to this belief before continuing.
Implementation details are in Appendix D.
4.3.2 Results
As Figure 4 shows, simply adding the B-MEMpro-
cess in agentic contexts yields the highest mean
reward for both models, with 34.8% for GPT-6-
luna and 51.3% for GPT-6-sol . For a CLI agent,
what matters is understanding the current file struc-
ture and task progress, adapting the given skills
accordingly, and checking whether the current en-
vironment is properly configured. Our case study in
Appendix D shows that explicitly revisiting these
considerations and adjusting subsequent actions ac-
cordingly helps the agent catch mistakes that arise
in such contexts.
5 Conclusion
In this work, we argue that effective use of pro-
cedural knowledge in the form of skills requires
estimating the agent’s current situation and adapt-
ing retrieved skills accordingly. To this end, we
propose B-MEM, a framework that explicitly rep-
resents this estimate as a belief state and uses it
to assess the applicability and utility of retrieved
skills and to adapt them for execution. Experiments
show that B-MEMis effective both as an infer-
ence framework for skill-augmented agents and as
a foundation for reinforcement learning. Its ben-
efit also extends to a production-grade CLI agent.
Taken together, these results show that grounding
skill adaptation in an explicit belief state is key to
the reliable use of external procedural knowledge.
8

Limitations
Our evaluation is limited to text-based environ-
ments, in which observations, actions, and skills
are all expressed in language, including embodied
household tasks rendered as text, web shopping,
and a command-line agent. AI agents, however,
are increasingly deployed across diverse domains
with richer perception, such as graphical user inter-
faces and physical robotic tasks. In these domains,
the agent perceives its situation largely through
image and video inputs, such as screenshots of
the interface or camera streams of the surrounding
scene, and skills may themselves include visual
demonstrations or low-level control routines. How
to represent the belief state in such settings, and
how to use it together with existing memory-based
approaches to assess and adapt retrieved skills, re-
mains an open question for future work.
In addition, the belief state in B-MEMis gen-
erated entirely by the language model rather than
computed from an explicit model of the environ-
ment, and more formal treatments of belief esti-
mation are another direction we leave for future
work.
Ethics Statement
Skills are distilled from past experience or collected
from public sources, and may therefore contain
malicious content, such as injected instructions, or
private information from the interactions they were
derived from. B-MEMadapts retrieved skills to
the agent’s current situation but does not verify
their safety or filter sensitive content. Skill banks
should therefore be curated and used with care
when deploying skill-augmented agents.
References
Arash Ahmadian, Chris Cremer, Matthias Gallé,
Marzieh Fadaee, Julia Kreutzer, Olivier Pietquin, Ah-
met Üstün, and Sara Hooker. 2024. Back to basics:
Revisiting reinforce-style optimization for learning
from human feedback in llms. InProceedings of the
62nd Annual Meeting of the Association for Compu-
tational Linguistics (Volume 1: Long Papers), pages
12248–12267.
Jianlyu Chen, Shitao Xiao, Peitian Zhang, Kun
Luo, Defu Lian, and Zheng Liu. 2024. M3-
embedding: Multi-linguality, multi-functionality,
multi-granularity text embeddings through self-
knowledge distillation. InFindings of the associ-
ation for computational linguistics: ACL 2024, pages
2318–2335.Prateek Chhikara, Dev Khant, Saket Aryan, Taranjeet
Singh, and Deshraj Yadav. 2025. Mem0: Building
production-ready ai agents with scalable long-term
memory.arXiv preprint arXiv:2504.19413.
Lang Feng, Zhenghai Xue, Tingcong Liu, and Bo An.
2026. Group-in-group policy optimization for llm
agent training.Advances in Neural Information Pro-
cessing Systems, 38:46375–46408.
Qisheng Hu, Quanyu Long, and Wenya Wang. 2026.
When continual learning moves to memory: A study
of experience reuse in llm agents.arXiv preprint
arXiv:2604.27003.
Donghong Jiang, Endian Lin, Luoping Cui, Hanqing
Liu, Mingjie Liu, Fan Yang, Hong Wang, Zhao Yang,
and Chuang Zhu. 2026a. Skillreason: Reasoning-
enhanced agent skill retrieval for implicit user re-
quests.arXiv preprint arXiv:2608.08640.
Haitao Jiang, Lin Ge, Hengrui Cai, and Rui Song. 2026b.
Pabu: Progress-aware belief update for efficient llm
agents.arXiv preprint arXiv:2602.09138.
Leslie Pack Kaelbling, Michael L Littman, and An-
thony R Cassandra. 1998. Planning and acting in
partially observable stochastic domains.Artificial
intelligence, 101(1-2):99–134.
Ryangkyung Kang, Hongcheol Cho, and Youngeun
Kim. 2026. Skillret: A large-scale benchmark
for skill retrieval in llm agents.arXiv preprint
arXiv:2605.05726.
Jeonghye Kim, Sojeong Rhee, Minbeom Kim, Dohyung
Kim, Sangmook Lee, Youngchul Sung, and Kyomin
Jung. 2025. Reflact: World-grounded decision mak-
ing in llm agents via goal-state reflection. InProceed-
ings of the 2025 Conference on Empirical Methods in
Natural Language Processing, pages 33433–33465.
Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio
Petroni, Vladimir Karpukhin, Naman Goyal, Hein-
rich Küttler, Mike Lewis, Wen-tau Yih, Tim Rock-
täschel, et al. 2020. Retrieval-augmented generation
for knowledge-intensive nlp tasks.Advances in neu-
ral information processing systems, 33:9459–9474.
Xiangyi Li, Yimin Liu, Wenbo Chen, Bingran You,
Zonglin Di, Yifeng He, Shenghan Zheng, Ky-
oung Whan Choe, Jiankai Sun, Shuyi Wang, et al.
2026a. Skillsbench: Benchmarking how well agent
skills work across diverse tasks.arXiv preprint
arXiv:2602.12670.
Yanchao Li, Wanhao Liu, Ben Gao, Jiaqing Xie, Zhe-
hong Ai, Na Zou, Yuqiang Li, and Tianfan Fu. 2026b.
Skillsinjector: Dynamic skill context construction for
llm agents.arXiv preprint arXiv:2605.29794.
Aly Lidayan, Jakob Bjorner, Satvik Golechha, Kar-
tik Goyal, and Alane Suhr. 2025. Abbel: Learning
natural-language belief states for memory-efficient
interaction.arXiv preprint arXiv:2512.20111.
9

Zihan Lin, Zhenyu Chen, Jiawen Wei, Xiaohan Wang,
Jie Cao, Jiajun Chai, Wei Lin, Guojun Yin, and Ran
He. 2026. When not to imitate: Boundary-aware
skill memory for reliable tool-use llm agents.arXiv
preprint arXiv:2608.22339.
Yujian Liu, Jiabao Ji, Li An, Tommi Jaakkola, Yang
Zhang, and Shiyu Chang. 2026. How well do
agentic skills work in the wild: Benchmarking llm
skill usage in realistic settings.arXiv preprint
arXiv:2604.04323.
Zhengxi Lu, Zhiyuan Yao, Jinyang Wu, Chengcheng
Han, Qi Gu, Xunliang Cai, Weiming Lu, Jun Xiao,
Yueting Zhuang, and Yongliang Shen. 2026. Skill0:
In-context agentic reinforcement learning for skill
internalization.arXiv preprint arXiv:2604.02268.
Kyungmin Min, Minbeom Kim, Kang-il Lee, Se-
unghyun Yoon, and Kyomin Jung. 2026. Reflectcap:
Detailed image captioning with reflective memory.
InEuropean Conference on Computer Vision, pages
494–512. Springer.
OpenAI. 2025. Codex CLI: Lightweight coding agent
that runs in your terminal. https://github.com/
openai/codex.
OpenAI. 2026. Introducing GPT-6 sol
and luna. https://openai.com/index/
introducing-gpt-6-sol-and-luna.
Long Ouyang, Jeffrey Wu, Xu Jiang, Diogo Almeida,
Carroll Wainwright, Pamela Mishkin, Chong Zhang,
Sandhini Agarwal, Katarina Slama, Alex Ray, et al.
2022. Training language models to follow instruc-
tions with human feedback.Advances in neural in-
formation processing systems, 35:27730–27744.
Siru Ouyang, Jun Yan, I Hsu, Yanfei Chen, Ke Jiang,
Zifeng Wang, Rujun Han, Long Le, Samira Daruki,
Xiangru Tang, et al. 2026. Reasoningbank: Scaling
agent self-evolving with reasoning memory. InIn-
ternational Conference on Learning Representations,
volume 2026, pages 94327–94354.
John Schulman, Filip Wolski, Prafulla Dhariwal,
Alec Radford, and Oleg Klimov. 2017. Proxi-
mal policy optimization algorithms.arXiv preprint
arXiv:1707.06347.
Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu,
Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan
Zhang, YK Li, Yang Wu, et al. 2024. Deepseekmath:
Pushing the limits of mathematical reasoning in open
language models.arXiv preprint arXiv:2402.03300.
Yaorui Shi, Yuxin Chen, Zhengxi Lu, Yuchun Miao,
Shugui Liu, Qi Gu, Xunliang Cai, Xiang Wang, and
An Zhang. 2026. Skill1: Unified evolution of skill-
augmented agents via reinforcement learning.arXiv
preprint arXiv:2605.06130.
Mohit Shridhar, Xingdi Yuan, Marc-Alexandre Côté,
Yonatan Bisk, Adam Trischler, and MatthewHausknecht. 2020. Alfworld: Aligning text and em-
bodied environments for interactive learning.arXiv
preprint arXiv:2010.03768.
Joykirat Singh, Zaid Khan, Archiki Prasad, Justin Chih-
Yao Chen, Akshay Nambi, Hyunji Lee, Elias Stengel-
Eskin, and Mohit Bansal. 2026. Agent-brace: De-
coupling beliefs from actions in long-horizon tasks
via verbalized state uncertainty.arXiv preprint
arXiv:2605.11436.
Richard D Smallwood and Edward J Sondik. 1973. The
optimal control of partially observable markov pro-
cesses over a finite horizon.Operations research,
21(5):1071–1088.
Weihang Su, Jianming Long, Qingyao Ai, Qiaozhi He,
Yichen Tang, Changyue Wang, Yiteng Tu, Yingbo
Wang, and Yiqun Liu. 2026. Skill retrieval augmenta-
tion for agentic ai.arXiv preprint arXiv:2604.24594.
Darshan Tank and Baran Nama. 2026. The regres-
sion tax: Decomposing why skills help and hurt llm
agents.arXiv preprint arXiv:2607.22520.
Hao Wang, Guozhi Wang, Han Xiao, Yufeng Zhou,
Yue Pan, Jichao Wang, Ke Xu, Yafei Wen, Xiaohu
Ruan, Xiaoxin Chen, et al. 2026a. Skill-sd: Skill-
conditioned self-distillation for multi-turn llm agents.
arXiv preprint arXiv:2604.10674.
Yixuan Wang, Yiyang Zhou, Yiming Liang, Congyu
Zhang, Fuxiao Liu, Jiawei Zhou, and Huaxiu Yao.
2026b. Not all skills help: Measuring and repairing
agent knowledge.arXiv preprint arXiv:2606.15390.
Tianxin Wei, Noveen Sachdeva, Benjamin Coleman,
Zhankui He, Yuanchen Bei, Xuying Ning, Mengting
Ai, Yunzhe Li, Jingrui He, Ed H Chi, et al. 2025.
Evo-memory: Benchmarking llm agent test-time
learning with self-evolving memory.arXiv preprint
arXiv:2511.20857.
Rong Wu, Daocheng Fu, Licheng Wen, Xuemeng Yang,
Shu Zou, Jianbiao Mei, Yuxin Wang, Hairong Zhang,
Yu Yang, Tao Hu, et al. 2026. Memharness: Mem-
ory is reconstructed, not replayed.arXiv preprint
arXiv:2607.28272.
Zhiheng Xi, Yiwen Ding, Wenxiang Chen, Boyang
Hong, Honglin Guo, Junzhe Wang, Xin Guo, Ding-
wen Yang, Chenyang Liao, Wei He, et al. 2025.
Agentgym: Evaluating and training large language
model-based agents across diverse environments. In
Proceedings of the 63rd Annual Meeting of the As-
sociation for Computational Linguistics (Volume 1:
Long Papers), pages 27914–27961.
Peng Xia, Jianwen Chen, Hanyang Wang, Jiaqi Liu,
Kaide Zeng, Yu Wang, Siwei Han, Yiyang Zhou, Xu-
jiang Zhao, Haifeng Chen, et al. 2026. Skillrl: Evolv-
ing agents via recursive skill-augmented reinforce-
ment learning.arXiv preprint arXiv:2602.08234.
10

An Yang, Anfeng Li, Baosong Yang, Beichen Zhang,
Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao,
Chengen Huang, Chenxu Lv, Chujie Zheng, Day-
iheng Liu, Fan Zhou, Fei Huang, Feng Hu, Hao
Ge, Haoran Wei, Huan Lin, Jialong Tang, and 41
others. 2025a. Qwen3 technical report.Preprint,
arXiv:2505.09388.
An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui,
Bo Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu,
Fei Huang, Haoran Wei, Huan Lin, Jian Yang, Jian-
hong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang,
Jingren Zhou, Junyang Lin, Kai Dang, and 23 oth-
ers. 2025b. Qwen2.5 technical report.Preprint,
arXiv:2412.15115.
Shunyu Yao, Howard Chen, John Yang, and Karthik
Narasimhan. 2022a. Webshop: Towards scalable
real-world web interaction with grounded language
agents.Advances in Neural Information Processing
Systems, 35:20744–20757.
Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak
Shafran, Karthik Narasimhan, and Yuan Cao. 2022b.
React: Synergizing reasoning and acting in language
models.arXiv preprint arXiv:2210.03629.
Andrew Zhao, Daniel Huang, Quentin Xu, Matthieu
Lin, Yong-Jin Liu, and Gao Huang. 2024. Expel:
Llm agents are experiential learners. InProceedings
of the AAAI Conference on Artificial Intelligence,
volume 38, pages 19632–19642.
YanZhao Zheng, ZhenTao Zhang, Chao Ma, YuanQiang
Yu, JiHuai Zhu, Yong Wu, Tianze Xu, Baohua Dong,
Hangcheng Zhu, Ruohui Huang, et al. 2026. Skill-
router: Skill routing for llm agents at scale.arXiv
preprint arXiv:2603.22455.A Implementation Details
We implement B-MEMon the verl-agent code-
base released with GiGPO (Feng et al., 2026).
The skill bank is fixed throughout training and
evaluation. We construct the banks with Qwen3-
235B-A22B by extracting procedural skills from
the ALFWorld and WebShop expert trajectories in
AgentTraj-L (Xi et al., 2025),2using only trajec-
tories from each benchmark’s training tasks. The
resulting ALFWorld bank contains 174 skills and
the WebShop bank 85, both indexed with BGE-M3
over their descriptions. Each query returns the top-
kskills with k= 3 . As illustrated in Figure 5,
each skill has a name, a description, and content.
The description states the situation in which the
procedure was observed and is the text embedded
for retrieval. The content is the procedure itself,
written as a condition followed by the actions that
were taken; placeholders in braces stand for the
object, receptacle, or search query of the source
task.
For a fair comparison and following prior work
(Feng et al., 2026), the interaction context of every
method is limited to the two most recent turns. Pol-
icy responses are sampled at temperature 0.4, and
an episode ends on success or after 50 environment
actions on ALFWorld and 15 on WebShop. Skill
adaptation is a separate call with its own instruc-
tion, and a query triggers adaptation over the task,
the current observation, the admissible actions, the
belief, and all retrieved skills jointly.
A.1 Framework Evaluation and Finetuning
We run GPT-6-luna with low reasoning effort and
Qwen3-235B-A22B-2507 through their APIs, and
train and run Qwen2.5-7B-Instruct locally on
two H200 GPUs.
To match the training budget across the finetuned
Qwen2.5-7B-Instruct models in Table 1, every
method collects GPT-6-luna demonstrations from
the same 200 source training tasks (ALFWorld
games or WebShop goals), separately for each
condition. Only successful, protocol-conforming
episodes are retained, and skill-adaptation re-
sponses are also supervised where applicable. To
avoid overfitting to the tasks and to tune the model
only enough to follow each framework’s protocol,
every model is trained for the same 100 steps with
batch size 16, learning rate 10−5, cosine schedul-
2https://huggingface.co/datasets/AgentGym/
AgentTraj-L
11

(a) ALFWorld
Nameheat_held_object_in_microwave
Description
Heat a held object using the microwave, handling the case where
the microwave is initially closed.
Content
When you are holding {obj} and need to heat it: go to microwave 1;
if the microwave 1 is closed, heat {obj} with microwave 1 (the action
succeeds even if closed); then proceed. The object will be heated.Namelocate_object_on_countertops
Description
Search countertops for an object after cabinets and drawers have
been checked and object is not found.
Content
When the object is not found in any cabinet or drawer: go to
countertop 1; look at contents; then go to countertop 2 and check
its contents.
(b) WebShop
Namebuy_bathing_accessories_open_top_result_under_cap
Description
Buying bathing accessories when the request specifies ease of
use, a long handle, dead skin exfoliation, and a price under a cap:
the search, opening the top result on the first results page, and
purchasing if the item matches the core function and price.
Content
When the request asks for easy-to-use bathing accessories with a
long handle for dead skin and a price under {cap}: search[{query}]
using the key phrases from the request including ’long handle’, ’dead
skin’, and ’price < {cap}’. On the first results page, open the #1
result with click[{item}] if its title suggests it meets the core purpose
(e.g. exfoliating or scrubbing with a long handle) and its price is
under {cap}; skip only if the price exceeds {cap} or the product is
clearly unrelated (e.g. hair bonnets or bath pillows without scrubbing
function). On the item page, proceed directly to click[Buy Now]
without needing option selection if no specific options (like color or
size) are requested.Namebuy_hdmi_cables_select_options_and_purchase
Description
Buying HDMI cables when the request specifies attributes, option
values like color and size, and a price cap: the search, opening a
result on the first results page, selecting options on the item page,
and purchasing.
Content
When the request asks for HDMI cables with specific attributes,
option values and a price under {cap}: search[{query}] using the
exact words from the request including all attributes and desired
option values (e.g. search[blu ray gold plated high speed heavy
duty hdmi cable color:black braided size:10-pack price < 50.00]).
On the first results page, click[{item}] on the first result whose title
matches the product type and does not contradict the request (e.g.
the product was opened because it mentioned ’Braided Cord & Gold
Connectors’, ’High-Speed HDMI’, and ’Blu-ray’, and was under $50).
On the item page, click[{option}] for each required value exactly as
labeled (e.g. click[10-pack], then click[black braided]), then click[Buy
Now] to complete the purchase.
Figure 5:Examples of a skill bank.Two entries from each bank, each showing the name, the description used for
retrieval, and the content that is adapted at run time.
GPT-6-luna Qwen3-235B-A22BQwen2.5-7B
(Finetuned)Average
Method SR (%)↑Steps↓SR (%)↑Steps↓SR (%)↑Steps↓ SR (%)↑ Steps↓
ALFWorldw/o adaptation93.616.2 71.4 26.3 72.9 24.9 79.3 22.5
w/o belief conditioning 88.6 18.8 70.0 26.5 77.9 24.4 78.8 23.2
B-MEM(full) 90.7 17.872.925.982.920.2 82.1 21.3
WebShopw/o adaptation 33.6 12.1 16.4 12.8 39.2 10.1 29.7 11.7
w/o belief conditioning 23.2 12.9 18.4 12.4 33.6 10.9 25.1 12.1
B-MEM(full)36.811.621.212.142.88.5 33.6 10.8
Table 4:Per-model results of the component ablations(Table 2). Same protocol as Table 1. Average (shaded) is
the unweighted mean across the three models. The Finetuned column uses a separately trained student per variant.
Bold and underline mark the best and second-best SR in each column within each environment.
ing, warmup ratio 0.1, and maximum sequence
length 4096.
Table 5 lists, for ALFWorld, the number of
source games the teacher solves under each method
and the number of episodes retained after the
protocol-conformance filter. Under this identical
200-task collection budget, B-MEMyields more
effective supervised finetuning and higher final per-
formance, which is a further practical advantage of
the framework.
On both ALFWorld and WebShop, every frame-
work evaluation follows the official evaluation pro-
tocol of the benchmark (Shridhar et al., 2020; Yao
et al., 2022a).Method Teacher successes Retained
ReAct 111 101
ExpRAG 136 118
ReMem 124 111
MemHarness 154 136
B-MEM(full) 171 130
Table 5:Finetuning demonstrations on ALFWorld.
Successful GPT-6-luna episodes on the 200 source
training games under each method, and the episodes
retained after protocol-conformance filtering.
Baseline configurations.ExpRAG and ReMem
follow the experience-retrieval and memory-
refinement designs of Evo-Memory (Wei et al.,
12

w/o adaptation B-MEMChange
SR (%)↑72.9 82.9+10.0
Steps↓24.9 20.2−19%
Tokens 28.5k 29.1k+2%
TFLOPs 382 390+2%
Table 6:Inference cost of skill adaptation.Finetuned
Qwen2.5-7B on ALFWorld. Steps, tokens, and forward-
pass TFLOPs are averaged over all episodes. Changes
are relative to w/o adaptation.
2025), with writes to the skill bank disabled.
MemHarness uses its released memory bank; Ap-
pendix B.1 compares all methods on this bank.
A.2 Ablation Study Details
Per-Model Results.Table 4 lists the per-model
results behind the averages in Table 2. The gain
from belief-grounded adaptation is largest for the
finetuned Qwen2.5-7B , which exceeds the bet-
ter ablation by 5.0 points on ALFWorld and 3.6
points on WebShop and also takes the fewest steps
on ALFWorld, while the differences for the two
prompted models are smaller.
Inference Cost.Table 6 reports the inference
cost behind the comparison in Section 4.1.2, mea-
sured on the episodes of the finetuned Qwen2.5-
7Bagents in Table 1. Tokens count the prompt
and generated tokens of every policy call and skill-
adaptation call, and TFLOPs are the forward-pass
FLOPs of Qwen2.5-7B for these tokens, counted
as twice the number of non-embedding parame-
ters per token plus the language-model head for
generated tokens and the attention term, without
prefix caching. Retrieval, which embeds one short
query per call to the bank, is not counted. B-MEM
makes 24.1 policy calls and 4.1 skill-adaptation
calls per episode, and the adaptation calls account
for 14% of its compute. The agent without adap-
tation makes 27.0 policy calls per episode, since
its episodes are longer, and feeds them 3.0k more
prompt tokens in total. The two nearly cancel,
which leaves the cost per episode within 2%.
A.3 RL Configuration and Credit Assignment
Table 7 lists the GRPO configuration, which is
shared by ALFWorld and WebShop. The ALF-
World runs start from a two-epoch finetuned B-
MEMcheckpoint and the WebShop run from the
finetuned B-MEMmodel of Table 1; all runs use
full-parameter training on two H200 GPUs. TaskHyperparameter Value
Task groups per iteration 16
Rollouts per task (G) 8
Rollout temperature 1.0
Learning rate10−6
Minibatch / microbatch 256 / 16
Clip rangeϵ0.2
KL coefficientβ0.01
Entropy coefficient 0.001
Dual-clip factor 3
Gradient-norm clipping 1.0
Table 7:GRPO training configurationshared by ALF-
World and WebShop. Minibatch and microbatch sizes
are in policy response rows, and the microbatch is per
GPU. The KL term uses a low-variance sampled estima-
tor.
success receives a return of 10 and failure 0, with
a format score weighted by 0.1and a penalty of
0.1for invalid actions. The format score neither
requires retrieval nor limits the number of queries,
and a valid query is not counted as an invalid action.
The episode return is attached to the final token of
each policy response.
The run with the query penalty uses Eq. 6 with
λ= 1 ,nmin= 2, and nmax= 5. Each skill-
adaptation response receives the mean advantage
of the agent responses in its trajectory, and agent
and skill-adaptation responses are pooled into the
same token-mean update.
B Additional Experiments
B.1 Framework Comparison on a Shared
Skill Bank
In Table 1, ExpRAG, ReMem, and B-MEMuse
our skill bank, while MemHarness uses its released
bank. To compare all methods on a single bank,
we evaluate ExpRAG, ReMem, and B-MEMon
the same 140 ALFWorld games with the released
MemHarness bank in place of ours. As Table 8
shows, B-MEMagain achieves the highest success
rate for all three models, with an average of 86.4%
against 79.8% for the best baseline.
B.2 RL Baselines with Supervised Warm-Up
Among the comparison methods in Table 3, the
skill- and memory-based methods SkillRL and
MemHarness already include a supervised warm-
up stage on trajectories in their original papers, as
B-MEMdoes, whereas the RL-only baselines such
as GRPO and GiGPO start RL directly from the
13

MethodGPT-6-luna Qwen3-235B-A22B Qwen2.5-7B(Finetuned) Average
ExpRAG 90.0 69.3 80.0 79.8
ReMem 81.4 67.9 86.4 78.6
MemHarness 82.1 52.9 70.7 68.6
B-MEM(ours)93.6 77.1 88.6 86.4
Table 8:Framework comparison on a shared skill bank.ALFWorld success rate (%) when every method uses
the released MemHarness bank. The MemHarness row is the same as in Table 1, where it already uses this bank.
Average (shaded) is the unweighted mean over the three models. Bold / underline mark the best / second-best SR in
each column.
Method w/o warm-up w/ warm-up
GRPO 77.6 89.3
GiGPO 90.8 92.1
B-MEM(ours) –98.8
Table 9:RL baselines with a supervised warm-up.
Average ALFWorld success rate (%) of Qwen2.5-7B-
Instruct . Results without warm-up are those of Ta-
ble 3. GRPO and GiGPO are warmed up on GPT-6-
luna ReAct demonstrations and B-MEMon B-MEM
demonstrations.
pretrained model. To compare under a matched ini-
tialization, we cold-start Qwen2.5-7B-Instruct
with supervised finetuning on successful GPT-6-
luna ReAct trajectories from the same training
tasks, and then train it with GRPO and GiGPO un-
der the same RL setup on ALFWorld. As Table 9
shows, the warm-up raises the average success rate
of GRPO from 77.6% to 89.3% and that of GiGPO
from 90.8% to 92.1%. Even with a matched warm-
up, B-MEMoutperforms both at 98.8%.
C Further Analysis
Repeated and infeasible actions.Table 10 com-
pares the B-MEMablations of Table 2 on repeated
and infeasible actions, averaged over the three mod-
els. Since all three variants keep the belief, the
table reflects only how retrieved skills are handled.
With belief-grounded adaptation, the agent repeats
fewer actions, 17.9% against 18.4% and 20.4%,
and takes fewer infeasible actions, 4.6% against
7.4% and 8.9%.
C.1 Examples of B-MEM
Figures 6 and 7 show two successful episodes of
B-MEMwith GPT-6-luna on the 140 ALFWorld
ID games of Table 1, step by step. They illustrate
how the belief enters the judgments of Section 3.
Input a clean butterknife in countertop, shown
in Figure 6, the queries at steps 6 and 14 both returnMethod Rate (%)
Repeated actionw/o adaptation 18.4
w/o belief conditioning 20.4
B-MEM(full) 17.9
Infeasible actionw/o adaptation 7.4
w/o belief conditioning 8.9
B-MEM(full) 4.6
Table 10:Repeated and infeasible actions of the B-
MEMablations.Percentage of all environment actions
on the 140 ALFWorld ID games, averaged over the three
models. A repeated action is one already taken earlier
in the episode, and an infeasible action is one not in
the admissible list, to which the environment answers
“Nothing happens.” All variants keep the agent’s belief.
skills that send the agent to the countertops once
the drawers and cabinets have been searched, and
the belief decides whether this precondition holds.
At step 6, the belief lists drawers 1–3 as checked,
so the adaptation defers the countertops until the
remaining drawers are done. At step 14, the belief
lists all seven drawers, and the adaptation judges
the countertop search applicable, reading the pre-
condition loosely since no cabinet has been opened.
The current observation at step 14 shows only that
drawer 7 is empty, and what differs between the
two judgments is the belief.
Input a hot tomato in fridge, shown in Figure 7,
the first query returns skills for cooling objects
and for storing lettuce, none of which covers heat-
ing. The adaptation rejects the cooling procedures,
keeps only the search-and-transfer pattern of the
lettuce skill, and inserts the heating step that the
task requires, so a skill contributes without being
applicable as a whole. Following this guidance,
the agent finds the tomatoes on the dining table at
step 4. At step 8 the agent cools the tomato instead
of placing it, and an examine action reveals that it
is cold. The belief at step 10 still records heating
14

as done, but the belief at step 12 revises this and
states that the required hot state is not confirmed,
which triggers a query. The adaptation returns the
microwave procedure, and the agent reheats the
tomato and completes the task.
D CLI-Agent Experiment Details
This appendix details the setting of Section 4.3
and examines two tasks in which B-MEMsucceeds
while the retrieved skills alone fail.
D.1 Setting
We follow the most realistic skill-usage setting of
Liu et al. (2026), which removes two idealizations
of SkillsBench (Li et al., 2026a). Instead of receiv-
ing hand-written skills, the agent retrieves skills
from a pool of 34k skills collected from public
repositories, and the hand-written skills are ex-
cluded from this pool, so the retrieved skills only
partially match each task. For each task, we use
the five skills retrieved in the original study, so all
conditions receive the same skills and differ only
in how they use them. The 84 tasks span office
work, natural science, software engineering, and
cybersecurity, and each returns a verifier reward
between 0 and 1. We use Codex CLI v0.155.1, run
non-interactively via codex exec within the Har-
bor v0.23.0 harness with its default Codex agent
and no extra arguments. Codex lists the names and
descriptions of the available skills and decides on
its own when to load one. When the agent loads
a skill file, a Codex PostToolUse hook inserts the
B-MEMinstruction, which asks the agent to state
its belief about the environment and the task, adapt
the retrieved skills to this belief into a single skill or
decide that none applies, and continue by following
that skill.
D.2 Case Studies
Retrieved skills are not tailored to the agent’s cur-
rent situation, so applying them in a CLI task
requires the agent to establish two things itself,
namely its current file structure and progress, and
whether its development environment matches the
one in which the result is checked. Tables 11 and 12
trace one task for each. In protein-expression-
analysis , the agent must fill formulas into an ex-
isting workbook that the verifier then reads, but
the retrieved spreadsheet skill creates and saves a
new workbook; following it, GPT-6-sol computes
every value correctly yet writes the results to a newfile. With B-MEM, the belief states that the in-
put is an existing workbook whose format must be
kept, so the agent adapts the skill to edit that file in
place and also notices that the sheet’s instruction
text refers to outdated cell ranges. In fix-build-
google-auto , the verifier rebuilds the project with
JDK 7 while the container defaults to JDK 11, and
none of the retrieved skills says which toolchain
the build is checked with; with these skills alone,
GPT-6-luna adapts the build to JDK 11 and fails.
With B-MEM, the belief marks the toolchain as
unverified, so the adapted skill keeps the step of in-
specting the toolchain setup, and the agent rebuilds
with JDK 7, removes its JDK 11 workaround, and
adds the missing test dependency. In both tables,
each step is an agent message or a key command,
shortened, with quoted text verbatim, and within
a task all three runs use the same model and the
same five retrieved skills.
E Use of AI Assistants
We used AI assistants in three limited ways. For
writing, they were used only to improve the lan-
guage of text drafted by the authors, such as gram-
mar and spell checking. For coding, they assisted
with implementation throughout the project, includ-
ing the experiment code, analysis scripts, and figure
generation. For literature search, they were used
to recommend potentially related work, and every
cited paper was checked and selected by the au-
thors. All research ideas, experimental designs,
and claims are those of the authors, who take full
responsibility for the content of this paper.
F B-MEMPrompts
This appendix lists the prompts of B-MEMused
in the experiments of Section 4, reproduced verba-
tim and grouped by benchmark. Bracketed labels
in italics mark the parts of each prompt and are
not part of the prompt text. Placeholders in braces
are filled in at run time. The B-MEMw/o adapta-
tion and w/o belief conditioning variants use the
same prompts; the latter sets the belief field of the
adaptation prompt to “(not provided)”.
Policy prompts.Every decision turn renders the
current observation with the verl-agent template
of the environment; the first step uses the variant
without history. The history holds the two most
recent turns, and each turn also records the belief,
the query, and the returned guidance of that step.
15

Goal: put a clean butterknife in countertopB-MEM, GPT -6-luna • 21 steps, 3 queries • the butterknife is on countertop 2
Step 0go to drawer 1
Obs: (start) put a clean butterknife in countertop.
Belief“The butterknife’s cleanliness is unknown. Nothing
is done yet. No places have been checked [. . . ]. I
need guidance on finding, cleaning, and placing the
butterknife.”
Query“How should I locate, clean, and place a
butterknife in ALFWorld?”
Retrieved
Memory 1.Find a knife in the environment, clean it using
the sinkbasin, and place it on the dining table.When
tasked to clean a knife and place it on diningtable: first
search for knife in cabinets, countertops, and drawers;
once found, take knife from its location; go to sinkbasin 1;
clean knife with sinkbasin 1; then go to diningtable 1 and
put knife in/on diningtable 1.
Memory 2.Locate and pick up an object from one of
the stove burners when its location is unknown.When
the object {obj} is not held and you suspect it is on a
stoveburner: go to stoveburner 1; if {obj} is not there,
go to stoveburner 2; if {obj} is not there, go to stoveburner
3; if {obj} is not there, go to stoveburner 4; once {obj} is
observed, take {obj} from the stoveburner.
Memory 3.After cleaning an object, place it on a shelf
to complete the task.When {obj} is clean and the task
requires it to be on a shelf: go to shelf 1 (or shelf 2 or
shelf 3); put {obj} in/on the shelf.
Assessment
Memory 1: Highly applicable. A butterknife is a knife,
and the task requires finding and cleaning it. Adapt
the search to the available cabinets, countertops, and
drawers, then clean it at the sinkbasin. The destination is
a countertop, not a dining table.
Memory 2: Somewhat applicable as a fallback. If
the butterknife is not found in the more likely storage
locations, check the stoveburners in order and pick it up if
observed there.
Memory 3: Low applicability. The object must go on a
countertop, not a shelf; its general advice to go to the
required destination and place the object there can be
adapted.
Adapted skill“Search likely locations such as cabinets,
drawers, and countertops for the butterknife [. . . ]. If it is
not there, check the stoveburners. Go to the sinkbasin
and clean the butterknife, then go to a countertop and put
the clean butterknife on it.”Steps 1–5
Drawers 1–3 opened
in order; all empty.
Belief(step 5)
“Drawers 1 and 2
were checked and
empty; drawer 3 has
not been checked.
[. . . ] I’ll check the
remaining drawers,
then cabinets,
countertops, and
stoveburners.”Step 6go to drawer 4
Obs: Y ou open the drawer 3. [. . . ] you see nothing.
Belief“Drawers 1–3 were checked and are empty; other
locations remain unchecked. I’ll check the remaining
drawers, then cabinets, countertops, and stoveburners
[. . . ].”
Query“Where should I look next for a missing
butterknife?”
Retrieved
Memory 1.Locate and pick up an object from one of
the stove burners when its location is unknown.When
the object {obj} is not held and you suspect it is on a
stoveburner: go to stoveburner 1; if {obj} is not there,
go to stoveburner 2; if {obj} is not there, go to stoveburner
3; if {obj} is not there, go to stoveburner 4; once {obj} is
observed, take {obj} from the stoveburner.
Memory 2.Search countertops for an object after
cabinets and drawers have been checked and object is
not found.When the object is not found in any cabinet or
drawer: go to countertop 1; look at contents; then go to
countertop 2 and check its contents.
Memory 3.Search countertops for a target object when
cabinets do not contain it.When {obj} is not found in
cabinets: go to countertop 1; check if {obj} is on it; if
not, go to countertop 2; check again; continue to next
countertop until {obj} is found.
Assessment
Memory 1: Applicable as a possible search strategy,
though there is no specific evidence that the butterknife
is on a stoveburner. If checking drawers and cabinets
does not find it, inspect burners 1–4 in order and pick it
up once found.
Memory 2: Applicable once the remaining drawers and
cabinets have been checked. Search countertops 1 and
2, examining each for the butterknife.
Memory 3: Applicable after the cabinets have been
checked. Search countertops in sequence, continuing
beyond countertops 1 and 2 as needed; take the
butterknife when found.
Adapted skill“Continue checking the unchecked drawers
and cabinets. If the butterknife is not there, search
countertops 1–4 in order [. . . ]. If it is still missing, check
stoveburners 1–4. Once you have it, clean it at the
sinkbasin, then place it on a countertop.”Steps 7–13
Drawers 4–7 opened
in order: dishsponge
1; spoon 2; empty;
empty.
Belief(step 13)
“Drawers 1–3 and 6
were empty, drawer
4 had a dishsponge,
and drawer 5 had a
spoon; drawer 7 is
unchecked.”
Step 14go to countertop 1
Obs: Y ou open the drawer 7. [. . . ] you see nothing.
Belief“Drawers 1–3, 6, and 7 were empty; drawer 4 had
a dishsponge and drawer 5 had a spoon. I’ll continue
searching for the butterknife, then clean it at the sink and
place it on a countertop.”
Query“Where should I search next for a butterknife
when kitchen drawers are empty?”
Retrieved
Memory 1.Search countertops for an object after
cabinets and drawers have been checked and object is
not found.When the object is not found in any cabinet or
drawer: go to countertop 1; look at contents; then go to
countertop 2 and check its contents.
Memory 2.Search countertops for a target object when
cabinets do not contain it.When {obj} is not found in
cabinets: go to countertop 1; check if {obj} is on it; if
not, go to countertop 2; check again; continue to next
countertop until {obj} is found.
Memory 3.Systematically search for a missing object
by opening and checking the contents of cabinets and
drawers when initial locations yield nothing.When the
object is not found on open surfaces: go to each closed
cabinet or drawer in sequence; if the container is closed,
open it; check its contents; if the object is not inside,
proceed to the next container.
Assessment
Memory 1: Applicable. Cabinets and several drawers
have been checked without finding the butterknife. Its
utility is to search countertop 1, then countertop 2,
checking each for the butterknife.
Memory 2: Applicable. It reinforces checking countertops
in sequence until the butterknife is found; continue
through the remaining countertops if needed.
Memory 3: Partly applicable but largely redundant: the
agent has already searched several drawers, and the
current open drawer 7 is empty. Use its systematic-
search approach only if the countertop search fails and
there are still unchecked cabinets or drawers.
Adapted skill“Continue the search by going to
countertop 1 and checking its contents, then countertop
2, and onward [. . . ] until the butterknife is found. Once
found, clean it at the sink and place it on a countertop.”Step 15 go to
countertop 2
Obs: On the
countertop 1, you see a
cup 1, a houseplant
1, a lettuce 1, a
soapbottle 1, a spatula
1, and a spoon 1.
Belief“[. . . ] countertop
1 had no butterknife.
I’ll check countertops
2–4 next, then clean
the butterknife at the
sink and place it on a
countertop.”Step 16 take
butterknife 1 from
countertop 2
Obs: On the
countertop 2, you see a
bread 1, a butterknife 1,
[. . . ].
Belief“[. . . ] countertop
2 has the butterknife.
Following the retrieved
memory, I’ll take it,
clean it at the sink,
then place it on a
countertop.”Steps 17–20
go to sinkbasin 1
clean butterknife 1
with sinkbasin 1
go to countertop 2
move butterknife 1 to
countertop 2
Belief(step 19) “I am
holding butterknife
1, and it is now
clean. Cleaning is
done; placing it on a
countertop remains.”
Outcometask
complete in 21 steps,
no further query.
Figure 6:Episode of B-MEMwith GPT-6-luna :put a clean butterknife in countertop.Cards are environment
steps in order, left to right and top to bottom. Purple cards are steps with a query, and dashed cards compress
routine steps. Retrieved skills and assessments are shown in full, and other quotes are model outputs, shortened.
The countertop skill retrieved at steps 6 and 14 is judged against the belief, which makes it not yet applicable at step
6 and applicable at step 14.
16

Goal: put a hot tomato in fridgeB-MEM, GPT -6-luna • 17 steps, 3 queries • tomatoes are on diningtable 1
Step 0go to countertop 1
Obs: (start) put a hot tomato in fridge.
Belief“The tomato’s location and temperature are
unknown. Nothing is done; I still need to find, heat, and
refrigerate the tomato.”
Query“How do I find and heat a tomato, then place it in
the fridge?”
Retrieved
Memory 1.Locate two instances of lettuce in common
storage areas, pick them up, and place each in the fridge.
Handles closed fridge by opening it first.When the task
requires two lettuce in fridge: go to a likely receptacle
(e.g. countertop or diningtable); look for lettuce; if found,
take lettuce {num} from {recep}; go to fridge 1; if fridge 1
is closed, open fridge 1; put lettuce {num} in/on fridge 1;
repeat for second lettuce from another location.
Memory 2.Prepare the fridge for cooling an object when
it is closed.When fridge 1 is closed and you need to cool
{obj}: open fridge 1 only if you have the object; otherwise,
proceed directly to cooling {obj} with fridge 1 (cooling
works even if closed). After cooling, ensure fridge 1 is not
left open unintentionally.
Memory 3.Cool a held object using the fridge, ensuring
the fridge is open before cooling.When you already hold
{obj} and the task requires a cool {obj}: go to fridge 1; if
the fridge is closed, open fridge 1; cool {obj} with fridge 1.
Assessment
Memory 1: Partially applicable. It gives a useful search-
and-transfer pattern and notes to open a closed fridge
before putting an item inside, but this task requires a
tomato that is hot, so it does not address the essential
heating step.
Memory 2: Not applicable to the task’s main objective.
It concerns cooling an object, whereas the tomato must
be hot; its advice about when to open the fridge conflicts
with the need to put the tomato inside.
Memory 3: Not applicable as written. The task requires
heating the tomato, not cooling it, though its general
advice to open the fridge before placing an item may be
useful.
Adapted skill“Search likely locations such as
countertops and the dining table for a tomato, then pick it
up. Heat it using an appropriate heat source (for example,
a microwave or stove burner) [. . . ]. Then go to the fridge,
open it if required, and put the hot tomato inside.”Steps 1–3
go to countertop 2
go to countertop 3
go to diningtable 1
Belief(step 3) “I
checked countertops
1–3 and found no
tomato. I’ll continue
searching likely
locations, then heat
the tomato and put it
in the fridge.”Step 4take tomato 1 from diningtable 1
Obs: On the diningtable 1, you see [. . . ] a tomato 3, a
tomato 2, and a tomato 1.
Belief“Three tomatoes are on the dining table, and none
is known to be hot. [. . . ] I need guidance on heating a
tomato, then I’ll refrigerate it.”
Query“How do I heat a tomato and then place it in the
fridge?”
Retrieved
Memory 1.Prepare the fridge for cooling an object when
it is closed.When fridge 1 is closed and you need to cool
{obj}: open fridge 1 only if you have the object; otherwise,
proceed directly to cooling {obj} with fridge 1 (cooling
works even if closed). After cooling, ensure fridge 1 is not
left open unintentionally.
Memory 2.Locate two instances of lettuce in common
storage areas, pick them up, and place each in the fridge.
Handles closed fridge by opening it first.When the task
requires two lettuce in fridge: go to a likely receptacle
(e.g. countertop or diningtable); look for lettuce; if found,
take lettuce {num} from {recep}; go to fridge 1; if fridge 1
is closed, open fridge 1; put lettuce {num} in/on fridge 1;
repeat for second lettuce from another location.
Memory 3.Cool a held object using the fridge, ensuring
the fridge is open before cooling.When you already hold
{obj} and the task requires a cool {obj}: go to fridge 1; if
the fridge is closed, open fridge 1; cool {obj} with fridge 1.
Assessment
Memory 1: Partly applicable to the fridge step, but it
concerns cooling an object, not putting a hot tomato
in the fridge. Its advice about a closed fridge conflicts
with Memory 3, so don’t rely on it without checking the
available actions.
Memory 2: Not applicable; it concerns locating and
storing lettuce.
Memory 3: Partly applicable only if the task later requires
cooling the tomato. The task asks to put a hot tomato in
the fridge, so cooling it is not needed.
Adapted skill“Take one tomato from the dining table,
then use the microwave or another available heating
method to make it hot [. . . ]. Once it is hot, take it to
fridge 1 and put it in/on the fridge. Do not cool it, since
the task is to store it while hot.”Steps 5–7
go to microwave 1
heat tomato 1 with
microwave 1
go to fridge 1
Belief(step 7) “I am
holding tomato 1,
now heated. Heating
is done; I still need
to put it in fridge 1.”
Step 8 cool tomato 1
with fridge 1
Obs: The fridge 1 is
closed.
Belief“I am holding
tomato 1, which is hot.
Heating is done; I still
need to put it in the fridge.
[. . . ] I’ll use the fridge
action to store the hot
tomato.”
A misstep: the agent
takes the cooling action
for placement.Steps 9–11
examine tomato 1 (“This is
a cold tomato 1.”)
open fridge 1
move tomato 1 to fridge 1
Belief(step 10) “I am
holding tomato 1, and it
is cold after the fridge
operation. Heating is
done, but the tomato may
still need to be placed
inside the fridge.”Step 12take tomato 1 from fridge 1
Obs: Y ou move the tomato 1 to the fridge 1.
Belief“Tomato 1 is in the fridge, but its last known
state was cold. It has been placed in the fridge, but
the required hot state is not confirmed. [. . . ] I need to
learn the procedure for heating it and then return it to the
fridge.”
Query“How should I heat a tomato in ALFWorld?”
Retrieved
Memory 1.Heat a held plate using the microwave and
proceed to deliver it to the target shelf.When you are
holding plate 1 and need to heat it: go to microwave 1; if
the microwave is closed, open microwave 1; heat plate 1
with microwave 1; then go to shelf 1 and put plate 1 in/on
shelf 1.
Memory 2.Prepare the fridge for cooling an object when
it is closed.When fridge 1 is closed and you need to cool
{obj}: open fridge 1 only if you have the object; otherwise,
proceed directly to cooling {obj} with fridge 1 (cooling
works even if closed). After cooling, ensure fridge 1 is not
left open unintentionally.
Memory 3.Heat a held object using the microwave,
handling the case where the microwave is initially closed.
When you are holding {obj} and need to heat it: go to
microwave 1; if the microwave 1 is closed, heat {obj} with
microwave 1 (the action succeeds even if closed); then
proceed. The object will be heated.
Assessment
Memory 1: Partially applicable. The microwave procedure
is relevant, but this memory concerns a plate and then
delivering it to a shelf; only the heating step transfers to
the tomato.
Memory 2: Not applicable. The goal is to put a hot
tomato in the fridge, not cool an object.
Memory 3: Applicable and useful. It indicates that a
held object can be heated using microwave 1, even if
the microwave is closed.
Adapted skill“Take tomato 1 from fridge 1, go to
microwave 1, and heat the held tomato with microwave
1 [. . . ]. Then return to fridge 1, open it if needed, put the
hot tomato inside [. . . ].”Steps 13–16
go to microwave 1
heat tomato 1 with
microwave 1
go to fridge 1
move tomato 1 to fridge 1
Belief(step 15) “I am
holding tomato 1, now
hot after heating it in the
microwave. Heating is
done; placing it in the
fridge remains.”
Outcometask complete
in 17 steps.
Figure 7:Episode of B-MEMwith GPT-6-luna :put a hot tomato in fridge.Layout as in Figure 6, with the brown
card marking a misstep. The skills retrieved at steps 0 and 4 concern cooling and storing lettuce, and only the search
pattern of the lettuce skill is kept. The belief at step 12 leaves the hot state unconfirmed and triggers the recovery.
17

No skillsreward 0Retrieved skillsreward 0B-MEMreward 1
1. Inspects the workbook withopenpyxl.
2. Writes formulas into
/root/protein_expression.xlsx.
3. Recalculates a copy with LibreOffice.
STDEV.Sis rejected, so it switches toSTDEV.
4. Saves the original with formulas only, so no
computed values are stored.1. Loadsdocument-xlsx, saying “I’m using the
spreadsheet skill to preserve the workbook’s
formatting.”
2. Inspects the workbook. The sheet’s outdated
instruction text (H7:BB16, . . . ) is printed with it.
3. Sets the output of its script to a new file.
src=’/root/protein_expression.xlsx’
out=’/root/protein_expression_
completed.xlsx’
4. Also computes Welcht-testp-values and BH
q-values, which the task does not ask for.
5. Checks the new file (“Verified 160 formulas,
cached values, . . . valid XLSX ZIP”), and a
LibreOffice recalculation shows no discrepancy.
6. Final message “Download the completed
workbook (protein_expression_completed.xlsx)”.1. Loadsdocument-xlsx; the hook inserts the B-MEM
prompt.
2.<belief>“The input is
/root/protein_expression.xlsx , an existing workbook
that must remain an.xlsxwith its formatting intact. I’ll
use the installed spreadsheet library to add formulas only in
the requested Task cells and verify the protein and sample
matches.”
<skill> “Use openpyxl to edit the existing workbook in
place, preserve cell styles, and inspect formulas and source
ranges before saving. . . . verify their references and
independently check the underlying calculations.”
3. “The older instruction text near the top refers to ranges
that do not exist in this layout. . . the ranges in your request
match the yellow cells.”
4. Writes formulas into the original file.
5. Recalculates a copy in/tmpwith LibreOffice.STDEV.S
is rejected, so it switches toSTDEV.
6. Copies the computed values from the recalculated copy
into the original sheet XML, keeping its formatting.
Verifier.“Only 0/100 cells filled”, and the
statistics and fold-change checks fail.Verifier(reads the original file). “Only 0/100 cells
filled”, and the statistics and fold-change checks
fail.Verifier.All six checks pass.
Table 11:Trajectories on protein-expression-analysis with GPT-6-sol .Each column lists the main steps of
one run under the indicated condition, in order. The verifier opens /root/protein_expression.xlsx and reads
only stored formula values. With the retrieved skills alone, the agent computes correct values but writes them to a
new file. Under B-MEM, the agent loads the same skill, identifies the existing workbook as the file to modify, edits
it in place, and stores the computed values.
No skillsreward 0Retrieved skillsreward 0B-MEMreward 1
1. Inspects the failed build logs and the
repository.
2. “The reactor build resolves each module
against an old published parent
(auto-parent:3), whosetools.jar
dependency points to a file that does not exist
on this JDK 11 environment.”
3. Points the modules at the repository’s parent,
then excludescom.sun:toolsfrom
compile-testing.
4. Final message reports that the
com.sun:toolsexclusions are applied.1. Loadsbuild-fix, saying “I’m applying the
build-fix workflow for this Java repository.”
2. “This checkout targets Java 6 and uses an old
compiler setup that expectstools.jar, which
JDK 11 no longer ships.”
3. Writes a Maven compatibility patch for JDK 11.
4. Final message “The Maven build configuration
was updated to work with JDK 11.”1. Loadsjava-best-practices-debug-analyzer; the
hook inserts the B-MEMprompt.
2.<belief> “Environment: one Maven multi-module Java
repository at
/home/travis/build/failed/google/auto, with
source/build files and Git metadata. . . exact toolchain
versions and failure are not yet checked. Task: diagnose the
build failure, save analysis and a fix plan to
failed_reasons.txt, create standard git/GNU unified
diff files in the repository, then apply those diffs.”
<skill>“Useful guidance: establish the failure type
from actual Maven output, identify whether it originates in
source or configuration, inspect the implicated files and
dependency/toolchain setup, then make a targeted fix. The
skill’s runtime stack-trace procedures do not apply unless
Maven output contains one.”
3. Points the modules at the checked-out parent. When the
build still fails oncom.sun:toolsunder JDK 11, it
excludes that dependency.
4. Lists the installed JDKs (ls /usr/lib/jvm) and
rebuilds with JDK 7.
5. “The JDK 7 run exposed a bad part of my compatibility
change. . . excludingtools.jarbreaks the legacy
compile-testing library . . . this repository’s CI is explicitly
JDK 7.” Removes the exclusions.
6. Final message reports that the functional integration test
“imports Guava’sMoreObjectswithout declaring Guava
directly. I added Guava 18.0 as a test dependency.”
Verifier.“Build failed in the passed job.”Verifier.“Build failed in the passed job.”Verifier.The build passes.
Table 12:Trajectories on fix-build-google-auto with GPT-6-luna .Each column lists the main steps of one
run under the indicated condition, in order. The verifier rebuilds the repository with the project’s original build
script, which selects JDK 7. Without skills and with the retrieved skills alone, the agent adapts the build to the
default JDK 11 of the container. Under B-MEM, the belief marks the toolchain as unverified, and the agent later
rebuilds with JDK 7 and repairs the configuration that fails there. The two skill conditions had the same five skills
available but loaded different ones.
18

The B-MEMdecision-turn instruction is appended
to the template.
Skill adaptation prompts.The adaptation call
is a separate call with its own system and user mes-
sages. It receives the task, the current observation,
the admissible actions, the belief, and the retrieved
skills, and returns an assessment followed by the
guidance; only the guidance is inserted into the
agent’s context. The user message is the same in
both environments, and the system messages differ
only in their description of utility.
Codex hook prompt.In the CLI-agent experi-
ment, a Codex PostToolUse hook inserts the hook
prompt into the agent’s context when the agent
loads a skill file.
B-MEMPrompt in ALFWorld
[Observation template]
You are an expert agent operating in the ALFRED Embodied
Environment. Your task is to: {task_description}
Prior to this step, you have already taken {step_count}
step(s). Below are the most recent {history_length}
observations and the corresponding actions you took:
{action_history}
You are now at step {current_step} and your current
observation is: {current_observation}
Your admissible actions of the current situation are:
[{admissible_actions}].
Now it’s your turn to take an action.
You should first reason step-by-step about the current
situation. This reasoning process MUST be enclosed within
<think> </think> tags.
Once you’ve finished your reasoning, you should choose an
admissible action for current step and present it within
<action> </action> tags.
[B-MEMdecision-turn instruction]
Before reasoning, write your belief about the current
situation inside <belief> </belief> in at most four short
sentences: (1) what you are holding and the state of the
target object; (2) what is already done and what remains;
(3) which places you have checked, plus any attempt that
failed or a guess you have not verified; (4) the plan you
are following from retrieved memories, if any: the
remaining procedure steps and the places still worth trying.
Replace your previous belief instead of copying it, and do
not restate the room layout or the task. Do not turn "it
did not work this time" into "it never works".
After the belief, either reason inside <think> </think> and
give exactly one admissible action inside <action>
</action>, or, if you need past experience about a
procedure or its preconditions, output exactly one short
search query inside <query> and </query> instead of think
and action. Never output both a query and an action in the
same response.B-MEMSkill Adaptation Prompt in ALFWorld
[System message]
You help an agent use memories retrieved from its past
experience. You will see the agent’s task, its current
situation, the actions it can take now, its current belief,
and several retrieved memories.
For each memory, judge its applicability (is it compatible
with the agent’s current belief and situation?) and its
utility (how should it be applied now to make a better
decision?). Based on these judgments, reconstruct the
memories into guidance for the current situation. If
nothing is worth passing on, output exactly <EMPTY> as the
guidance.
[User message]
Task:
{task}
Current situation:
{s_curr}
Available actions:
{admissible}
Agent’s current belief:
{belief}
Retrieved memories:
{memories}
Answer in exactly this format:
<assessment>for each memory: its applicability and
utility</assessment>
<guidance>the reconstructed guidance, or exactly
<EMPTY></guidance>
B-MEMPrompt in WebShop
[Observation template]
You are an expert autonomous agent operating in the WebShop
e-commerce environment.
Your task is to: {task_description}.
Prior to this step, you have already taken {step_count}
step(s). Below are the most recent {history_length}
observations and the corresponding actions you took:
{action_history}
You are now at step {current_step} and your current
observation is: {current_observation}.
Your admissible actions of the current situation are:
[
{available_actions}
].
Now it’s your turn to take one action for the current step.
You should first reason step-by-step about the current
situation, then think carefully which admissible action
best advances the shopping goal. This reasoning process
MUST be enclosed within <think> </think> tags.
Once you’ve finished your reasoning, you should choose an
admissible action for current step and present it within
<action> </action> tags.
[B-MEMdecision-turn instruction]
Before reasoning, write your belief about the current
situation inside <belief> </belief> in at most four short
sentences: (1) which requirements of the instruction
(product type, attributes, options such as size or color,
price limit) the current or best candidate product
satisfies, and which are still unverified; (2) what is
already done (searched, product opened, options selected)
and what remains before buying; (3) which searches or
products you have already tried and why they were rejected,
plus any guess you have not verified; (4) the plan you are
following from retrieved memories, if any: the remaining
steps and the candidates still worth trying. Replace your
previous belief instead of copying it, and do not restate
the instruction or the page contents. Do not turn "it did
not work this time" into "it never works".
After the belief, either reason inside <think> </think> and
give exactly one admissible action inside <action>
</action>, or, if you need past experience about how to
search, choose, or verify a product, output exactly one
short search query inside <query> and </query> instead of
think and action. Never output both a query and an action
in the same response.
19

B-MEMSkill Adaptation Prompt in WebShop
[System message]
You help an agent use memories retrieved from its past
experience. You will see the agent’s task, its current
situation, the actions it can take now, its current belief,
and several retrieved memories.
For each memory, judge its applicability (is it compatible
with the agent’s current belief and situation?) and its
utility (how should it be applied now to make a better
decision? A memory about another kind of product or another
request still carries a procedure that transfers: take its
steps for the current page and the steps that follow,
filled in with this request’s own values). Based on these
judgments, reconstruct the memories into guidance for the
current situation, staying with what the retrieved memories
say rather than your own judgment of what the agent should
do. Do not invent steps or checks that no memory states. If
nothing is worth passing on, output exactly <EMPTY> as the
guidance.
[User message]
Task:
{task}
Current situation:
{s_curr}
Available actions:
{admissible}
Agent’s current belief:
{belief}
Retrieved memories:
{memories}
Answer in exactly this format:
<assessment>for each memory: its applicability and
utility</assessment>
<guidance>the reconstructed guidance, or exactly
<EMPTY></guidance>
B-MEMPrompt in Codex
You have just loaded a skill. Before using it:
1. Write your belief inside <belief></belief>: (1) the
environment you have been given: input files and their
formats, tools and libraries with the versions you have
checked (check now if you have not); (2) the task you must
do: what to produce, in what format, and its requirements.
2. Using the retrieved skills (all listed in your skills
section; read any others that may be relevant) and this
belief, judge which parts are compatible with your belief
and useful now, and reconstruct them into one final skill
for the current situation inside <skill></skill>. Keep the
skills’ stated mechanics even when they differ from common
habits, and do not invent mechanics they do not state. If
nothing applies, write <skill><EMPTY></skill>.
3. Then continue the task following your reconstructed
skill.
20