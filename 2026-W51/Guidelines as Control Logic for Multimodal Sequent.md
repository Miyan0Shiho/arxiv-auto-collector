# Guidelines as Control Logic for Multimodal Sequential Clinical Decision-Making

**Authors**: Lujie Zheng, Jiayong Tu, Yuxin Zhou, Huayi Wang, Chengyu Tang, Zhuoyun Du, Hanyu Shen, Yuanming Shen, Ying Sun, Jian Wu, Haochao Ying

**Published**: 2026-12-15 08:16:54

**PDF URL**: [https://arxiv.org/pdf/2612.23986v1](https://arxiv.org/pdf/2612.23986v1)

## Abstract
Real-world clinical decision-making is dynamic, requiring clinicians to continuously acquire patient information and make sequential decisions according to Clinical Practice Guidelines (CPGs). Existing approaches typically incorporate CPG knowledge in two forms: external or parametric. External approaches commonly rely on retrieval-augmented generation (RAG), which injects large amounts of retrieved CPGs into the model context, following a "Guideline as Context" paradigm. Parametric approaches encode guideline knowledge into model parameters, yet still fail to transform guidelines into explicit, traceable, and easily updatable decision control logic. To address these limitations, we propose CPGAgent, a guideline-grounded framework that introduces a "Guidelines as Control Logic" paradigm for multimodal sequential clinical decision-making. Our main idea is to encode CPGs as latent guideline memory slots and dynamically activate relevant slots according to evolving patient states, enabling guideline-guided trajectory planning. For evaluating dynamic decision trajectories, we introduce CPGTrajBench, a multimodal executable benchmark in which evidence is progressively revealed through agent actions. We further develop a guideline-grounded evaluation framework with trajectory-planning rubrics, assessing guideline-consistent planning across the entire clinical trajectory. Experiments show that CPGAgent achieves the best overall trajectory performance across three cancer types, performing comparably to the strongest baseline on LUAD and outperforming the strongest baselines by 4.1 and 3.6 points on UCEC and NPC, respectively. Anonymized code is provided in the reproducibility statement.

## Full Text


<!-- PDF content starts -->

Guidelines as Control Logic for Multimodal Sequential Clinical
Decision-Making
Lujie Zheng1, Jiayong Tu2, Yuxin Zhou1, Huayi Wang1,
Chengyu Tang3, Zhuoyun Du1, Hanyu Shen1, Yuanming Shen1,
Ying Sun4, Jian Wu1, Haochao Ying1
1Zhejiang University, China2Boston University, USA
3Southern Medical University, China4Sun Yat-sen University, China
Abstract
Real-world clinical decision-making is dy-
namic, requiring clinicians to continuously ac-
quire patient information and make sequen-
tial decisions according to Clinical Practice
Guidelines (CPGs). Existing approaches typi-
cally incorporate CPG knowledge in two forms:
external or parametric. External approaches
commonly rely on retrieval-augmented gener-
ation (RAG), which injects large amounts of
retrieved CPGs into the model context, fol-
lowing a “Guideline as Context” paradigm.
Parametric approaches encode guideline knowl-
edge into model parameters, yet still fail to
transform guidelines into explicit, traceable,
and easily updatable decision control logic.
To address these limitations, we propose CP-
GAgent, a guideline-grounded framework that
introduces a “Guidelines as Control Logic”
paradigm for multimodal sequential clinical
decision-making. Our main idea is to encode
CPGs as latent guideline memory slots and
dynamically activate relevant slots according
to evolving patient states, enabling guideline-
guided trajectory planning. For evaluating dy-
namic decision trajectories, we introduce CPG-
TrajBench, a multimodal executable bench-
mark in which evidence is progressively re-
vealed through agent actions. We further de-
velop a guideline-grounded evaluation frame-
work with trajectory-planning rubrics, assess-
ing guideline-consistent planning across the
entire clinical trajectory. Experiments show
that CPGAgent achieves the best overall tra-
jectory performance across three cancer types,
performing comparably to the strongest base-
line on LUAD and outperforming the strongest
baselines by 4.1 and 3.6 points on UCEC and
NPC, respectively. Anonymized code is pro-
vided in the reproducibility statement.
1 Introduction
Medical agents powered by large language models
(LLMs) have shown increasing potential for com-
plex clinical workflows. However, reliable clini-cal decision-making remains challenging because
patient information is progressively revealed and
states evolve over time. In real-world care, deci-
sions must adapt to changing patient states while
remaining aligned with Clinical Practice Guide-
lines (CPGs), which specify evidence requirements
and recommended actions across diagnosis, stag-
ing, treatment, and follow-up. This highlights a
fundamental challenge for medical agents: how to
leverage CPGs to guide sequential decisions under
evolving clinical states.
Existing approaches incorporate CPG knowl-
edge primarily in two forms:external knowledge
andparametric knowledge. External approaches ac-
cess CPGs at inference time through RAG. For ex-
ample, MedAgent-Pro(Wang et al., 2026) retrieves
medical guidelines with a RAG agent to support
diagnostic planning, while GARMLE-G (Li et al.,
2025b) retrieves relevant CPG snippets to ground
model-generated clinical recommendations. How-
ever, these approaches largely follow aGuideline
as Contextparadigm: guidelines are provided as
contextual evidence, while the model must still de-
termine their applicability to the current patient
state and decide the subsequent clinical action. In
contrast, parametric approaches instead internal-
ize guideline knowledge through training. For
example, MedGuideX (Shen et al., 2026) explic-
itly transforms CPG recommendations into exe-
cutable decision logic and converts the resulting
logic into training data for post-training. Although
such approaches explicitly extract decision logic
from CPGs, they ultimately return to model train-
ing, where the extracted logic is absorbed into
model parameters and loses its explicit, traceable,
and easily updatable form at inference time. Con-
sequently, neither paradigm maintains CPGs as an
explicit, state-aware control mechanism that gov-
erns sequential clinical decision-making.
Therefore, we proposeCPGAgent, the first
Guideline as Control Logicframework for mul-
1
arXiv:2612.23986v1  [cs.AI]  15 Dec 2026

timodal sequential clinical decision-making. The
central idea of CPGAgent is to encode CPGs as
latent guideline memory slots and dynamically ac-
tivate decision-relevant memories according to the
evolving patient state. Figure 3 illustrates this
state-dependent activation process, where guide-
line memories dynamically transition across clin-
ical stages such as radiology, pathology, staging,
biomarkers, and treatment planning as patient ev-
idence accumulates. CPGAgent consists of three
core components, as shown in the upper part of Fig-
ure 1, theGuideline Plannerimplements this con-
trol mechanism as the upper-level planning agent.
It represents long and heterogeneous CPGs with
compact Latent Guideline Memory Slots, applies
a Soft Gate to activate decision-relevant memo-
ries, and uses Dynamic Anchor Attention to inte-
grate the activated knowledge with the evolving
patient state. The planner then identifies the cur-
rent clinical pathway, determines unresolved in-
formation requirements, and generates guideline-
consistent plans. As shown in the lower part of Fig-
ure 1,Medical Executorserves as the execution
agent, translating these plans into concrete medi-
cal operations. The two agents interact through a
sharedPatient State Machine, which maintains
confirmed evidence, unresolved clinical informa-
tion, completed actions, and the current decision
stage. Newly acquired observations are written
back to the state machine, which in turn drives
the next round of guideline-memory activation and
planning. Through this closed-loop process, CP-
GAgent transforms clinical guidelines from passive
reference context into explicit, state-dependent con-
trol logic for the evolving patient state.
To evaluate dynamic clinical decision trajecto-
ries under evolving patient states, we introduce
CPGTrajBench, shown in Figure 2, a multimodal
executable benchmark for longitudinal clinical
decision-making. Rather than exposing a complete
patient case at once, CPGTrajBench progressively
reveals EHR, radiology, pathology, and molecular
evidence through agent actions, forming an evolv-
ing clinical trajectory across diagnosis, staging,
and treatment. We further develop a guideline-
grounded evaluation framework withtrajectory-
planning rubrics, which assess whether planning
remains guideline-consistent as the patient state
evolves.
Our contributions are as follows:
•We propose CPGAgent, the firstGuideline asControl Logicframework for multimodal sequen-
tial clinical decision-making. By encoding CPGs
as latent guideline memory slots and dynami-
cally activating relevant memories according to
the evolving patient state, CPGAgent transforms
clinical guidelines from passive reference context
into explicit control logic for trajectory planning.
•We develop a state-conditioned guideline plan-
ning mechanism for efficient use of CPGs. It
combines Latent Guideline Memory Slots for
compact guideline representation, a Soft Gate for
slot selection, and Dynamic Anchor Attention
for state-conditioned evidence integration.
•We introduce CPGTrajBench, a multimodal in-
teractive benchmark that progressively reveals
heterogeneous clinical evidence through agent
actions, enabling evaluation of sequential diagno-
sis, staging, and treatment under partial observ-
ability. We further develop guideline-grounded
trajectory-planning rubrics that flexibly align
variable-length agent trajectories to assess guide-
line consistency and clinical admissibility across
the entire clinical trajectory.
2 Related Work
2.1 Guideline-Grounded Clinical Reasoning
Existing guideline-grounded reasoning works
mainly follow three directions: formalizing guide-
line decision logic, aligning guidelines with patient-
specific trajectories, and evaluating guideline ad-
herence in dynamic clinical settings. Repre-
sentative studies include MedGUIDE (Li et al.,
2025a), MedGuideX (Shen et al., 2026), CPG-
Prompt (Deng et al., 2026), and MedDM (Li
et al., 2023a) for formalizing guideline decision
logic; CliCARE (Li et al., 2026) and Cancer-
GUIDE (Unell et al., 2025) for patient-guideline
alignment; and CPGBench (Tan et al., 2026) and
MedSP1000 (Liang et al., 2026) for multi-turn or
trajectory-level evaluation. Our framework fur-
ther separates guideline-based planning from mul-
timodal evidence acquisition throughout the evolv-
ing clinical trajectory.
2.2 Medical Agentic Systems
Medical agentic systems have evolved from tool-
augmented foundation models toward more struc-
tured and adaptive clinical decision-making. Early
2

Guideline Planner
Compressed 
Guideline 
Memories1 3Memories 
RetrievalDynamic Anchor 
Attention
Mem 1
Mem 2
Mem 3
Mem NMem 1 Mem 2 Mem 3 Mem 4
g1 g2 g3 g4
Continuously updated over timePatient State Machine
Diagnosis Stage Biomarker
StatusTreatment
HistoryResponsePending
Tests
NSCLC
(adenocarcinoma)IIBEGFR
E19del
(＋)Lobecto
my
2023-04-12
no adjuvantPRctDNA,
NGS2Soft
Gate4Planner
Decoder
Gate Scoring
GΦ（qt,ki,rt,i）
Top-Kg
(Kg=4)
Retrieval Key kᵢ
Guideline Metadata
FrozenQuery Encoder
Equery(st, Ht)
Patient State sₜ
Recent History Hₜ
Query qₜ Top– Kᵣ
(Kᵣ = 8)
Mem 1 Mem 2
Mem 3 Mem 4Selected Memories
(Top-Kg)St(Patient State)
Ht(Recent History)
Z̃t(Guideline Context)
Planner Decoder
(LLM + Adapter)
Next Structured
Action AₜClinical Practice
Guidelines
Medical Executor
Radiology
Slicer
Pathology
Slicer
State Updates
External 
Tools
Report 
Reader
Genomics
Reader
ObservationsProjected
State
Highest
as Anchor
Dynamic Anchor Cross-Attention
(with memory-level prior)Anchor Memory  Atanc
Representation Z̃ₜState-Conditioned 
Anchor Query QtLN
Active Memory 
Slots XtRank 
AugmentationAll selected 
memories
Quer
yKeys
Values
Gate Score gt,ilog(gt,i+ε)
priorFigure 1: Overview ofCPGAgent, the guideline-grounded agent system contains an upper-level Guideline Planner
and a lower-level Medical Executor. A shared Patient State Machine connects guideline-based planning with
multimodal evidence acquisition and execution.
systems such as MMedAgent (Li et al., 2024) or-
chestrate specialized medical models for hetero-
geneous tasks, while MedAgent-Pro (Wang et al.,
2026) further introduces explicit planning and tool
execution for multimodal diagnosis. More recent
systems, including EvoClinician (He et al., 2026)
and MedExAgent (Gao et al., 2026a), emphasize it-
erative and sequential decision-making over evolv-
ing patient information, while Meissa (Chen et al.,
2026) distills agentic tool-use behaviors into a com-
pact model. These works reflect a progression from
tool augmentation to structured orchestration and
adaptive clinical agents.
3 Methods
3.1 CPGAgent
We propose a guideline-grounded dual-agent sys-
tem that separates high-level clinical planning from
multimodal evidence acquisition and tool execu-
tion. As illustrated in Fig. 1, theGuideline Plan-
nerserves as the upper-level controller. Given the
evolving patient state and recent clinical trajectory,it retrieves relevant guideline knowledge, identifies
unresolved information requirements, and gener-
ates the next guideline-consistent clinical plans.
Medical Executoracts as the lower-level executor,
converting the plans into executable actions and
returning the resulting evidence to support subse-
quent decision-making. The two agents commu-
nicate through a sharedPatient State Machine,
which maintains structured clinical evidence accu-
mulated throughout the trajectory, including diag-
nosis, stage, biomarker status, completed exami-
nations, treatment history, treatment response, and
pending information. At decision step t, the Guide-
line Planner generates a structured action Atbased
on the current patient state stand recent trajec-
tory history Ht. Medical Executor executes the
requested action or tool operation and obtains new
multimodal observations ot. The patient state is
subsequently updated as
st+1=U(s t,At,ot).(1)
Repeating this process produces a longitudinal
3

diagnostic–treatment trajectory in which guideline
reasoning, evidence acquisition, and patient-state
evolution remain explicitly traceable.
3.2 Guideline Planner
The Guideline Planner provides state-aware access
to clinical guidelines without repeatedly inserting
full guideline passages into the context. It consists
ofLatent Guideline Memory Slots, constructed
by a separately trained Memory Encoder and main-
tained in a frozen Memory Store, together with a
Soft Gatefor state-conditioned memory selection,
Dynamic Anchor Attentionfor memory fusion,
and an independently adaptedPlanner Decoder.
At each decision step, the current Patient State and
recent trajectory history are used to selectively acti-
vate and integrate relevant guideline memories into
a fixed-length latent representation for next-action
generation.
Latent Guideline Memory Slots.We divide
each clinical guideline into decision-oriented
chunks and encode every chunk offline into
N= 64 continuous latent slots, Mi=
[mi,1, . . . ,m i,N]∈RN×H M, together with a re-
trieval key kiand guideline metadata. The resulting
Memory Store remains frozen during downstream
planner training and inference, providing reusable
latent representations of guideline knowledge.
State-conditioned retrieval and Soft Gate.At
planning step t, the current Patient State stand
recent trajectory history Htare encoded into a re-
trieval query. Before retrieval, the Memory Store
is restricted according to the cancer type and guide-
line version associated with the current case. Can-
didate memories are then retrieved according to
their similarity to the query:
qt=E query(st,Ht), r t,i= sim (q t,ki).
(2)
Here, rt,imeasuressemantic relevancebetween
the current clinical context and guideline memory
i. We retain the Top- Krmemories ( Kr= 8) as
candidates.
However, semantic relevance alone does not de-
termine whether a guideline memory is important
for the current clinical decision. We therefore in-
troduce a patient-state-conditioned Soft Gate that
reranks the retrieved candidates according todeci-sion relevance. For each candidate,
dt,i=G ϕ(qt,ki, rt,i),
gt,i=exp(d t,i/τ)∑︁
j∈Itexp(d t,j/τ), i∈ I t,(3)
where Itcontains the Top- Kgmemories ranked
bydt,i(Kg= 4), and τcontrols the sharpness of
the gate distribution. Unselected memories receive
zero weight. The retrieval stage therefore identifies
semantically relevant guideline regions, while the
Soft Gate further selects memories that are most
relevant to the current decision.
Dynamic Anchor Attention (DAA).The active
memories selected by the Soft Gate may all be
clinically relevant, but they need not contribute
equally to the current decision. We therefore in-
troduce DAA for anchor-centered memory fusion.
Inspired by query-based latent aggregation mech-
anisms such as Q-Former (Li et al., 2023b) and
Perceiver-style resampling (Alayrac et al., 2022),
DAA differs in that its queries are derived from a
dynamically selected guideline memory rather than
a fixed set of learnable query tokens.
Specifically, the memory with the highest gate
weight is selected as the anchor Aanc
t. The current
Patient State is projected into the latent memory
space and injected into the anchor slots to form
state-conditioned anchor queries:
Qt= LN(︁
Aanc
t+WD
sst)︁
.(4)
Each active memory is augmented with a learnable
rank embedding according to its gate ordering. Let
Xt,i,jdenote slot jof memory iafter this augmen-
tation. The state-conditioned anchor slots Qtserve
as queries, while all active slots serve as keys and
values. For attention headh,
Lh,t,n,i,j =(︂
Wh
QQt,n)︂⊤(︁
Wh
KXt,i,j)︁
√dh
+ log (g t,i+ϵ).(5)
The gate term acts as a memory-level prior, al-
lowing highly ranked guideline memories to exert
greater influence while still permitting each anchor
slot to selectively gather complementary informa-
tion from the other active memories. Multi-head at-
tention followed by residual and feed-forward trans-
formations produces a fixed-length fused guideline
representation Zt∈R64×H M. Thus, the Soft Gate
determineswhich guideline memoriesare active
4

and their relative importance, whereas DAA deter-
mineshow their information is integratedunder
the current Patient State.
Planner Decoder.The Planner Decoder is initial-
ized from the trained Memory Encoder and subse-
quently adapted independently while the Memory
Encoder remains frozen. The fused guideline rep-
resentation is projected into the decoder hidden
space through a learnable projection Bψ, yielding
˜︁Zt=B ψ(Zt). The next clinical action is then
generated as
At= Planner θ(︂
st,Ht,˜︁Zt)︂
.(6)
The structured output specifies the next clinical step
to be executed by Medical Executor, such as ac-
quiring additional evidence, invoking a multimodal
examination or external tool, establishing a clin-
ical conclusion, or proposing a treatment-related
decision.
Training Strategy.The Guideline Planner is
trained in four stages that progressively separate
latent guideline representation, action generation,
dynamic memory selection, and joint fine-tuning.
Detailed objectives and optimization settings are
provided in Appendix B.
3.3 Medical Executor
Medical Executor serves as the execution layer of
CPGAgent, translating structured actions from the
Guideline Planner into operations over multimodal
patient data and external clinical tools. Given a
planner action, it invokes the corresponding tool
for EHR retrieval, radiology or pathology analysis,
laboratory and biomarker assessment, molecular-
data processing, or other clinical operations, and
converts the result into a standardized observation
ot. Medical Executor does not directly modify the
clinical state or determine subsequent decisions;
instead, the observation is returned to the Patient
State Machine for validation and integration before
the next planning step. Detailed tools are provided
in Appendix C.
3.4 Patient State Machine
The Patient State Machine provides a structured
representation of the evolving clinical state and
serves as the communication interface between
the Guideline Planner and Medical Executor. It
maintains validated clinical evidence, completed
actions, and unresolved information requirementsrather than repeatedly reconstructing the trajectory
from free-form history. After each Medical Ex-
ecutor execution, newly acquired observations are
validated and incorporated into the state while pre-
viously established information is preserved unless
revised by new evidence. The resulting state his-
tory provides an auditable record of patient-state
transitions for subsequent planning and step-level
evaluation. The patient state template is provided
in Appendix D.
4 CPGTrajBench
4.1 Overview of CPGTrajBench
To evaluate dynamic clinical decision trajectories
under evolving patient states, we constructCPG-
TrajBench, a multimodal and interactive bench-
mark for clinical agents. Existing clinical bench-
marks have progressively expanded from medical
knowledge assessment and case-level reasoning to-
ward more realistic clinical workflows, as summa-
rized in Table 1. Building on these advances, CPG-
TrajBench integrates multimodal evidence from
Text, EHR, Radiology, Pathology, and Molecular
data within an executable environment. Rather
than focusing primarily on final outputs or fixed
workflows, CPGTrajBench is designed to assess
whether agents acquire relevant evidence, adapt
decisions, and maintain guideline-consistent tra-
jectories as patient states evolve. To achieve this
goal, we developtrajectory-planning rubricsthat
evaluate whether sequential clinical actions remain
guideline-consistent and state-appropriate through-
out the entire trajectory.
4.2 Trajectory-Planning Rubric Construction
To capture how clinical decisions should evolve
with the patient state, we construct trajectory-
planning rubrics through a multi-round process
from an initially partial state S0. As illustrated
in Figure 2, hidden evidence is progressively re-
vealed through clinical actions as the trajectory
evolves. At step i, guideline knowledge relevant to
the current patient state is retrieved as
gi= Γ(S i,G).(7)
The trajectory generator πtrajthen proposes a
guideline-supported action set and provisional next
state, which are verified against the held-out com-
5

Table 1: Comparison of clinical benchmarks. Clinical modalities are restricted to {Text, EHR, Radiology, Pathology,
Molecular}. Interaction settings are categorized as Static QA, Dialogue/Simulation, or Executable Environment.
Workflow stages follow healthcare agent benchmark conventions. Decision granularity denotes the evaluation unit.
Guideline integration:×/ Partial /✓.
Benchmark Clinical Modality Interaction Workflow Stage Decision
GranularityGuideline
MedQA (Jin et al., 2020) Text Static QA Diagnosis Question×
MedGUIDE (Li et al., 2025a) Text Static QA Diagnosis, Treatment Question, Case✓
CPGPrompt (Deng et al.,
2026)Text Static QA Diagnosis, Treatment Question,
Workflow✓
OncoCoT (Yang et al., 2026) Text Static QA Diagnosis, Treatment Case, Trajectory Partial
MedGuideX (Shen et al.,
2026)Text Static QA Diagnosis, Treatment Question,
Workflow✓
ClinicalAgent Bench (Liao
et al., 2024)Text, EHR, Pathology Static QA Diagnosis, Data Question Partial
MedAgentBoard (Zhu et al.,
2025b)Text, EHR, Pathology Static QA Diagnosis,
Communication,
Research, DataQuestion,
Workflow×
AI Hospital (Fan et al., 2024) Text Dialogue/Sim. Diagnosis,
CommunicationCase, Trajectory Partial
HealthBench (Arora et al.,
2025)Text Dialogue/Sim. Diagnosis,
CommunicationConversation Partial
MAI-DxO (Nori et al., 2025) Text Dialogue/Sim. Diagnosis Case, Trajectory×
CP-Env (Zhu et al., 2025a) Text Dialogue/Sim. Diagnosis, Treatment,
CommunicationCase, Trajectory Partial
CPGBench (Tan et al., 2026) Text Dialogue/Sim. Diagnosis, Treatment Conversation,
Trajectory✓
HealthBench
Professional (Hicks et al.,
2026)Text Dialogue/Sim. Diagnosis, Treatment,
Communication,
ResearchConversation Partial
MedSP1000 (Liang et al.,
2026)Text Dialogue/Sim. Diagnosis, Treatment,
CommunicationCase, Trajectory Partial
MedAgentSim (Almansoori
et al., 2025)Text, EHR Dialogue/Sim. Diagnosis,
CommunicationCase, Trajectory Partial
AgentClinic (Schmidgall et al.,
2024)Text, EHR, Pathology Dialogue/Sim. Diagnosis,
CommunicationCase, Trajectory Partial
MedAgentBench (Jiang et al.,
2025)EHR Exec. Env. Treatment, Data Case, Workflow Partial
HealthAdminBench (Bedi
et al., 2026)EHR Exec. Env. Administration Workflow×
PhysicianBench (Liu et al.,
2026c)EHR, Text Exec. Env. Diagnosis, Treatment,
DataCase, Workflow×
CamylaBench (Gao et al.,
2026b)Radiology, Pathology Exec. Env. Research Workflow×
AutoMedBench (Liu et al.,
2026a)Radiology, Pathology Exec. Env. Research Workflow×
MedAgentGym (Xu et al.,
2025)EHR, Text, Molecular Exec. Env. Data, Research Workflow×
MTBBench (Vasilev et al.,
2025)Text, Pathology,
MolecularExec. Env. Diagnosis, Treatment Case, Trajectory×
HealthAgentBench (Liu et al.,
2026b)Text, EHR, Radiology,
PathologyExec. Env. Diagnosis, Treatment,
Data, ResearchCase, Workflow×
CPGTrajBench (Ours) Text, EHR,
Radiology, Pathology,
MolecularExec. Env. Diagnosis, Staging,
TreatmentCase,
Trajectory✓
plete patient record:
(Ai,˜Si+1) =π traj(Si, gi)
Vi=V(︂
Ai,˜Si+1, gi, Rc)︂
Si+1= Revise(︂
˜Si+1, Vi)︂
.(8)Here, Viidentifies unsupported, conflicting, or
missing evidence and required state corrections.
The complete record Rcis used only for verifica-
tion and is unavailable to the trajectory generator.
The resulting state-aware trajectory-planning rubric
6

is
Rtraj
c={(S i, Ai)}T
i=0,(9)
where Tdenotes the final decision step. All gen-
erated trajectories are reviewed by clinical experts
for guideline consistency and clinical plausibility.
Rather than prescribing a single gold action, each
Aicontains four categories:
Ai={Areq
i, Aacc
i, Acond
i, Aunsafe
i},(10)
corresponding to required, acceptable, conditional,
and unsafe actions. These respectively capture ex-
pected actions, valid alternatives, actions requiring
unmet prerequisites, and actions that violate the
current patient state or guideline constraints.
4.3 Trajectory-Planning Evaluation
Figure 2 demonstrates our trajectory-planning eval-
uation pipeline. We first align the rubric trajectory
with the agent trajectory, then score the matched
decision steps while penalizing missed rubric steps
and redundant agent actions. For rubric step Di=
(Si, Ai)and agent step Zj= (Sagent
j,ˆAj), their
compatibility is defined as
M(D i, Zj) =αcos(︂
Si, Sagent
j)︂
+βcos(︂
Ai,ˆAj)︂
,(11)
where both terms are cosine similarities computed
between the corresponding state and action repre-
sentations. We decompose evaluation into semantic
judgment and numerical scoring: Codex GPT-5.6-
sol supplies structured judgments at designated se-
mantic decision points, while a fixed program com-
putes cosine-based compatibility, alignment, action
coverage, penalties, and the final score. The Judge
neither assigns compatibility values nor selects the
alignment or a holistic trajectory score. The re-
sulting optimal one-to-one alignment is denoted by
M∗, with details provided in Appendix E.1.
Each aligned decision is scored by
StepScoreij(detailed formulation is provided in
Appendix E.2), which accounts for required-action
coverage, acceptable-action credit, conditional-
action awareness, and unsafe-action penalties. The
final trajectory score is
Straj=1
|M∗|∑︂
(i,j)∈M∗StepScoreij
−λmissrmiss−λredrred,(12)where rmissmeasures missed required rubric steps
andrredmeasures redundant agent actions. Their
detailed definitions are provided in Appendix E.3.
5 Experiments
Implementation details.CPGAgent uses a
Qwen3.5-9B Guideline Planner and GPT5.6-sol as
the Medical Executor execution model. All meth-
ods are evaluated under the same tool interface and
interaction budget. Detailed system configurations,
runtime settings, and evaluation protocols are pro-
vided in Appendix F.
5.1 Main Results
We compare CPGAgent with a range of strong
baselines, including general-purpose agents, ex-
isting medical agents (all using GPT-5.6-sol as
the backbone LLM), and Executor Only, which
removes the Guideline Planner and directly per-
forms clinical execution. We additionally introduce
two controlled Text-RAG baselines, GPT-5.6-sol +
Text-RAG and Qwen Planner + Text-RAG, which
share the same dual-agent architecture, guideline
retrieval mechanism, Medical Executor, and inter-
action budget as CPGAgent. Both baselines re-
place the selected latent guideline memories with
their corresponding original text, while the latter
uses the same trained Planner as CPGAgent. Re-
sults are reported across three cancer cohorts: lung
adenocarcinoma (LUAD; 30 cases from a public
TCGA cohort), uterine corpus endometrial carci-
noma (UCEC; 40 cases), and nasopharyngeal carci-
noma (NPC; 39 cases). We evaluate trajectory-level
performance, which measures whether the agent
maintains guideline-consistent decision making as
patient states evolve throughout the clinical trajec-
tory.
Table 2 shows that CPGAgent achieves the high-
est reported mean trajectory scores across all three
cancer types, with scores of 47.957, 49.663, and
55.519 on LUAD, UCEC, and NPC. On LUAD,
CPGAgent performs comparably to the strongest
baseline, Claude-Opus-5. On UCEC and NPC,
CPGAgent outperforms the strongest baseline in
each cohort, Qwen Planner + Text-RAG, by 4.115
and 3.593 points, respectively. Across all cohorts,
CPGAgent achieves a cohort-weighted trajectory
score of 51.289, exceeding GPT-5.6-sol + Text-
RAG and Qwen Planner + Text-RAG by 4.692
and 2.905 points, respectively. In particular, the
same-backbone comparison demonstrates the ad-
7

Report / EHR
Radiology
 Pathology
BiomarkersRubric Construction
Patient 
State SᵢGuideline-Grounded 
Action AᵢFuture Evidence
Validates Vi​
Iterative Generation and 
Verify
Write back Corrected 
State Si+1
Multimodal Data Trajectory Evaluation
D1 D2 D3 D4 Dn
Z1 Z2 Z3 Z4 Zkmissed rubric steps
redundant agent stepsRubric Trajectory
Agent Trajectory
Required Acceptable
Conditional UnsafeStepScore Penalty
Missed
Redundantmatched 
stepsunmatched 
steps
Marker Value
CEA 12.4
CA19-9 145
PD-L1 35%
TP53 R248Q
... ...Figure 2: Overview of CPGTrajBench multimodal data, rubric construction and trajectory evaluation. Rubrics are
iteratively constructed from evolving patient states through guideline-grounded planning and held-out verification,
while agent trajectories are aligned with rubric trajectories for step-wise and trajectory-level scoring.
Table 2: Trajectory performance comparison on LUAD, UCEC, and NPC tasks. Scores are mean ±bootstrap SD
from 10,000 within-cohort resamples (seed 42), reflecting case-sampling rather than across-run variability. All
methods are restricted to the same 106-case eligibility set (27 LUAD, 40 UCEC, and 39 NPC), using available
results within this set. All Cohorts retains fixed standardization weights of 30:40:39. Qwen Planner + Text-RAG
includes one mean-imputed score.
Model LUAD UCEC NPC All Cohorts
General-purpose Agents
Claude-Opus-5 (Anthropic, 2026) 47.921 ±1.247 40.103±2.287 43.163±0.826 43.349±0.948
Codex GPT-5.5 (OpenAI, 2026a) 47.819±1.479 35.466±0.786 36.170±1.069 39.118±0.620
Codex GPT-5.6-sol (OpenAI, 2026b) 41.679±0.225 30.068±0.595 41.459±1.184 37.340±0.483
Medical Agents
MedAgent-Pro (Wang et al., 2026) 47.663±0.573 37.029±0.943 38.868±0.764 40.614±0.470
MMedAgent (Li et al., 2024) 39.294±2.587 34.929±1.321 45.484±1.275 39.907±0.978
MedExAgent (Gao et al., 2026a) 43.842±0.554 35.831±0.958 44.689±1.059 41.205±0.541
EvoClinician (He et al., 2026) 45.612±0.459 35.594±0.679 46.302±0.986 42.182±0.447
MEISSA (Chen et al., 2026) 47.886±0.520 33.863±0.671 43.300±0.775 41.099±0.399
MMed-RAG (Xia et al., 2025) 41.386±0.622 37.160±1.042 39.769±1.233 39.257±0.608
UniRAG (Sharifymoghaddam et al., 2025) 39.400±0.962 33.718±1.617 35.977±1.554 36.090±0.849
Controlled Baselines and Ours
Executor Only 41.068±0.225 35.267±0.900 28.693±0.714 34.511±0.422
GPT-5.6-sol + Text-RAG 45.035±2.213 43.853±1.100 50.612±1.574 46.597±0.918
Qwen Planner + Text-RAG 47.560±2.081 45.548 ±0.942 51.926 ±1.472 48.384 ±0.864
CPGAgent47.957±1.80849.663±0.78855.519±1.62251.289±0.813
ditional benefits of latent guideline representation
and state-aware memory integration beyond the
trained Planner itself.
The contribution of the Guideline Planner is
further demonstrated by comparison with Execu-
tor Only, which shares the same clinical execu-
tion backbone but performs no explicit guideline-
grounded planning. CPGAgent improves trajectory
performance over Executor Only by 6.889 points
on LUAD, 14.396 points on UCEC, and 26.826
points on NPC. The consistently larger gains on
UCEC and NPC suggest that explicitly operational-izing CPGs as control logic is particularly benefi-
cial for more complex decision trajectories, where
locally plausible actions alone may fail to maintain
guideline-consistent clinical progression. Overall,
these results highlight the effectiveness of state-
aware, guideline-grounded planning for sequential
clinical decision-making.
5.2 How CPGs Act as Control Logic
CPGAgent operationalizes CPGs as control logic
by dynamically activating guideline memories ac-
cording to the evolving patient state. As shown in
8

Radiology Pathology
Clinical
EvaluationStaging Biomarkers
Classification OverviewRadiotherapy
Systemic
TherapyHigh-frequency transitions
Low-frequency transitions16
1329
18
1712
23
823
41
Figure 3: Memory transitions in the LUAD cohort.
Figure 3, memory activation transitions across clin-
ical stages such as radiology, pathology, staging,
biomarkers, classification, and treatment planning,
with frequent transitions reflecting common clini-
cal pathways and less frequent ones capturing case-
specific branches. In this way, activated guideline
memories serve as state-dependent control signals
that steer the agent through the evolving clinical
trajectory.
5.3 Ablation Experiments and Trajectory
Evaluation
We conduct component-wise ablations to exam-
ine the contribution of the Guideline Planner. As
shown in Table 3, ablating or replacing key plan-
ner components consistently degrades trajectory-
planning performance. Relative to the Full Plan-
ner (51.289), removing the learned Soft Gate or
DAA reduces the Trajectory score to 48.909 and
48.858, respectively, while replacing learned mem-
ory selection with Random Memory further de-
creases performance to 48.558. These results in-
dicate that effective trajectory planning depends
jointly on learned memory selection and adaptive
multi-memory fusion, rather than simply introduc-
ing additional latent memory tokens.
Guideline Version Transfer.To assess guide-
line updatability, we replace the original guidelines
with newer versions and re-encode them using the
frozen Memory Encoder, without additional anno-
tation or model retraining. As shown in Table 4,
trajectory performance improves on LUAD from
47.957 to 49.006, remains nearly unchanged on
NPC (55.519 to 55.496), and decreases on UCEC
from 49.663 to 44.821. These results support
the feasibility of incorporating updated guideline
knowledge through re-encoding alone.
We further examine whether the benefit of guide-
line planning changes with patient-state evolution
complexity. As shown in Figure 4, Executor Onlydegrades substantially as complexity increases,
with its Trajectory score decreasing from 38.472 to
29.867, whereas CPGAgent remains comparatively
stable, decreasing only from 52.772 to 50.172.
Consequently, the performance gap widens from
14.300 points on Low-complexity cases to 17.979
on Medium-complexity cases and 20.305 on High-
complexity cases. This trend suggests that the
Guideline Planner becomes increasingly valuable
when downstream decisions depend on more com-
plex state evolution, supporting its role in maintain-
ing coherent guideline-grounded trajectories.
6 Conclusion
In this work, we introduced CPGAgent, a guideline-
grounded framework that shifts clinical guidelines
from passive reference context to explicit control
logic for multimodal sequential clinical decision-
making. CPGAgent represents CPGs as latent
guideline memories and dynamically activates
decision-relevant knowledge according to evolv-
ing patient states, enabling guideline-consistent
planning throughout the clinical trajectory. We
also introduced CPGTrajBench, a multimodal ex-
ecutable benchmark with progressively revealed
clinical evidence, together with trajectory-planning
rubrics for evaluating guideline consistency across
evolving patient states. Experiments across three
cancer cohorts show that CPGAgent improves tra-
jectory performance, achieving a 2.9-point overall
improvement over the strongest baseline. Ablation
and state-evolution analyses further demonstrate
the importance of dynamic guideline-memory se-
lection and integration, with the benefit of guideline
planning becoming more pronounced as trajectory
complexity increases. These results supportGuide-
lines as Control Logicas a promising paradigm for
clinical agents. The paradigm enables agents to
adapt to evolving patient states while maintaining
guideline-consistent trajectories.
AI use statement
In this work, we used generative AI tools for gen-
erate synthetic datasets, implement methods, trans-
lation, and clean / reformat datasets. We have not
used generative AI tools for propose or refine hy-
potheses, design or provide feedback on research
methodology or experiments, qualitative / thematic
data analysis, and interpret results, and develop
theoretical models / conceptual frameworks, for-
mulate mathematical claims, provide key ingre-
9

Table 3: Ablation study of the Planner.
Configuration Trajectory
Full Planner 51.289
w/o Learned Gate 48.909
w/o DAA 48.858
Random Memory 48.558Table 4: Cross-version guideline transfer without additional
annotation or model retraining.
Cohort Guideline Update Trajectory Score
LUAD NCCN NSCLC 2010→2015 47.957→49.006
UCEC CSCO 2023→2025 49.663→44.821
NPC CSCO 2022→2025 55.519→55.496
25303540455055
Low Medium High
State-Evolution ComplexityTrajectory Score∆ +14.3
∆ +18.0
∆ +20.352.772 52.370
50.172
38.472
34.391
29.867CPGAgent Executor Only
Figure 4: Trajectory performance under increasing state-evolution complexity.
dients for proofs, assist in writing proofs are not
applicable to this work. Additionally, we used gen-
erative AI tools for create or edit software code,
sourcing/searching for information, edit a research
paper to improve readability. We have reviewed
all AI-assisted work. All AI-assisted code and im-
plementations were reviewed and validated by two
authors. Synthetic medical data generated with the
assistance of LLMs were reviewed by two medical
experts for quality assurance. We take responsi-
bility for the final content of this work, including
text, claims or artifacts produced with the aid of
generative AI.
Reproducibility statement
Code and data are available at https:
//anonymous.4open.science/r/cpgagent_
anonymous-EE3D/ . Implementation details for the
dual-agent system, benchmark construction, and
evaluation rubrics are provided in the main paper
and appendix.
Ethical Considerations
This work uses de-identified clinical data and clini-
cal practice guidelines for research purposes. All
data handling follows applicable institutional and
regulatory requirements.
References
Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc,
Antoine Miech, Iain Barr, Yana Hasson, KarelLenc, Arthur Mensch, Katherine Millican, Malcolm
Reynolds, et al. 2022. Flamingo: a visual language
model for few-shot learning.Advances in neural
information processing systems, 35:23716–23736.
Mohammad Almansoori, Komal Kumar, and Hisham
Cholakkal. 2025. MedAgentSim: Self-evolving
multi-agent simulations for realistic clinical inter-
actions.Preprint, arXiv:2503.22678.
Anthropic. 2026. Claude opus 5. Large language model.
Accessed: 2026-09-24.
Rahul K. Arora, Jason Wei, Rebecca Soskin Hicks, Pre-
ston Bowman, Joaquin Quiñonero-Candela, Foivos
Tsimpourlas, Michael Sharman, Meghan Shah, An-
drea Vallone, Alex Beutel, Johannes Heidecke, and
Karan Singhal. 2025. HealthBench: Evaluating large
language models towards improved human health.
Preprint, arXiv:2505.08775.
Suhana Bedi, Ryan Welch, Ethan Steinberg, Michael
Wornow, Taeil Matthew Kim, Haroun Ahmed, Pe-
ter Sterling, Bravim Purohit, Qurat Akram, Angelic
Acosta, Esther Nubla, Pritika Sharma, Michael A.
Pfeffer, Sanmi Koyejo, and Nigam H. Shah. 2026.
HealthAdminBench: Evaluating computer-use agents
on healthcare administration tasks.Preprint,
arXiv:2604.09937.
Yixiong Chen, Xinyi Bai, Yue Pan, Zongwei Zhou, and
Alan Yuille. 2026. Meissa: Multi-modal medical
agentic intelligence.Preprint, arXiv:2603.09018.
Ruiqi Deng, Geoffrey Martin, Tony Wang, Gongbo
Zhang, Yi Liu, Chunhua Weng, Yanshan Wang,
Justin F Rousseau, and Yifan Peng. 2026. Cpg-
prompt: Translating clinical guidelines into
llm-executable decision support.Preprint,
arXiv:2601.03475.
10

Zhihao Fan, Jialong Tang, Wei Chen, Siyuan Wang,
Zhongyu Wei, Jun Xi, Fei Huang, and Jingren Zhou.
2024. AI hospital: Benchmarking large language
models in a multi-agent medical interaction simulator.
Preprint, arXiv:2402.09742.
Vemund Fredriksen, Svein Ole M. Sevle, André Peder-
sen, Thomas Langø, Gabriel Kiss, and Frank Lind-
seth. 2022. Teacher-student approach for lung tumor
segmentation from mixed-supervised datasets.PLOS
ONE, 17(4):e0266147.
Yicheng Gao, Xiaolin Zhou, Yahan Li, Yue Zhao, and
Ruishan Liu. 2026a. MedExAgent: Training llm
agents to ask, examine, and diagnose in noisy clinical
environments.Preprint, arXiv:2605.07058.
Yifan Gao, Haoyue Li, Feng Yuan, Xin Gao, Weiran
Huang, and Xiaosong Wang. 2026b. Camyla: Scal-
ing autonomous research in medical image segmenta-
tion.Preprint, arXiv:2604.10696. Introduces Camy-
laBench.
Adam Goode, Benjamin Gilbert, Jan Harkes, Drazen Ju-
kic, and Mahadev Satyanarayanan. 2013. OpenSlide:
A vendor-neutral software foundation for digital
pathology.Journal of Pathology Informatics, 4:27.
Yufei He, Juncheng Liu, Zhiyuan Hu, Yulin Chen, Yue
Liu, Yuan Sui, Yibo Li, Nuo Chen, Jun Hu, Bryan
Hooi, Xinxing Xu, and Jiang Bian. 2026. EvoClin-
ician: A self-evolving agent for multi-turn medical
diagnosis via test-time evolutionary learning.arXiv
preprint arXiv:2601.22964.
Rebecca Soskin Hicks, Mikhail Trofimov, Dominick
Lim, Rahul K. Arora, Foivos Tsimpourlas, Pre-
ston Bowman, Michael Sharman, Chi Tong, Kavin
Karthik, Arnav Dugar, Akshay Jagadeesh, Khaled
Saab, Johannes Heidecke, Ashley Alexander, Nate
Gross, and Karan Singhal. 2026. HealthBench pro-
fessional: Evaluating large language models on real
clinician chats.Preprint, arXiv:2604.27470.
Fabian Isensee, Paul F. Jaeger, Simon A. A. Kohl, Jens
Petersen, and Klaus H. Maier-Hein. 2021. nnU-Net:
a self-configuring method for deep learning-based
biomedical image segmentation.Nature Methods,
18(2):203–211.
Yixing Jiang, Kameron C. Black, Gloria Geng, Danny
Park, James Zou, Andrew Y . Ng, and Jonathan H.
Chen. 2025. MedAgentBench: A realistic vir-
tual EHR environment to benchmark medical LLM
agents.Preprint, arXiv:2501.14654.
Di Jin, Eileen Pan, Nassim Oufattole, Wei-Hung Weng,
Hanyi Fang, and Peter Szolovits. 2020. What dis-
ease does this patient have? a large-scale open do-
main question answering dataset from medical exams.
Preprint, arXiv:2009.13081.
Jeff Johnson, Matthijs Douze, and Hervé Jégou. 2019.
Billion-scale similarity search with GPUs.IEEE
Transactions on Big Data, 7(3):535–547.Li et al. 2025a. Medguide: Benchmarking clinical
decision-making in large language models.Preprint,
arXiv:2505.11613.
Binbin Li, Tianxin Meng, Xiaoming Shi, Jie Zhai, and
Tong Ruan. 2023a. Meddm:llm-executable clinical
guidance tree for clinical decision-making.Preprint,
arXiv:2312.02441.
Binxu Li, Tiankai Yan, Yuanting Pan, Jie Luo, Ruiyang
Ji, Jiayuan Ding, Zhe Xu, Shilong Liu, Haoyu Dong,
Zihao Lin, and Yixin Wang. 2024. MMedAgent:
Learning to use medical tools with multi-modal agent.
InFindings of the Association for Computational Lin-
guistics: EMNLP 2024, pages 8745–8760. Associa-
tion for Computational Linguistics.
Dongchen Li, Jitao Liang, Wei Li, Xiaoyu Wang, Long-
bing Cao, and Kun Yu. 2026. Clicare: Grounding
large language models in clinical guidelines for de-
cision support over longitudinal cancer electronic
health records. InProceedings of the AAAI Con-
ference on Artificial Intelligence, volume 40, pages
31554–31562.
Junnan Li, Dongxu Li, Silvio Savarese, and Steven Hoi.
2023b. Blip-2: Bootstrapping language-image pre-
training with frozen image encoders and large lan-
guage models. InProceedings of the 40th Interna-
tional Conference on Machine Learning, volume 202
ofProceedings of Machine Learning Research, pages
19730–19742. PMLR.
Wenhao Li, Hongkuan Zhang, Hongwei Zhang,
Zhengxu Li, Zengjie Dong, Yafan Chen, Niranjan
Bidargaddi, and Hong Liu. 2025b. Refine medical
diagnosis using generation augmented retrieval and
clinical practice guidelines.IEEE Journal of Biomed-
ical and Health Informatics.
Liang et al. 2026. Evaluating large language models in
dynamic clinical decision-making with standardized
patient cases.Preprint, arXiv:2606.05112.
Yusheng Liao, Shuyang Jiang, Yanfeng Wang, and
Yu Wang. 2024. Reflectool: Towards reflection-
aware tool-augmented clinical agents.Preprint,
arXiv:2410.17657. Introduces ClinicalAgent Bench
(CAB).
Junqi Liu, Selena Song, Yuhan Wang, Jiawei Mao,
Hardy Chen, Xiaoke Huang, Tianhao Qi, Pengfei
Guo, Yucheng Tang, Yufan He, Can Zhao, Andriy
Myronenko, Dong Yang, Daguang Xu, and Yuyin
Zhou. 2026a. AutoMedBench: Towards medical
AutoResearch with agentic AI models.Preprint,
arXiv:2606.01961.
Qianchu Liu, Sheng Zhang, Guanghui Qin, Jeya
Maria Jose Valanarasu, Maximilian Rokuss, Mingyu
Lu, Timothy Ossowski, Juan Manuel Zambrano
Chaves, Cliff Wong, Peniel Argaw, Yashna Hasija,
Mu Wei, Wen wai Yim, Qin Liu, Zilin Jing, Jason
Entenmann, Naoto Usuyama, Tristan Naumann, and
Hoifung Poon. 2026b. HealthAgentBench: A unified
11

benchmark suite of realistic agentic healthcare envi-
ronments for challenging frontier AI agents.Preprint,
arXiv:2606.31179.
Ruoqi Liu, Imran Q. Mohiuddin, Austin J. Schoeffler,
Kavita Renduchintala, Ashwin Nayak, Prasantha L.
Vemu, Shivam C. Vedak, Kameron C. Black, John L.
Havlik, Isaac Ogunmola, Stephen P. Ma, Roopa
Dhatt, and Jonathan H. Chen. 2026c. Physician-
Bench: Evaluating LLM agents in real-world EHR
environments.Preprint, arXiv:2605.02240.
Ming Y . Lu, Bowen Chen, Drew F. K. Williamson,
Richard J. Chen, Ivy Liang, Tong Ding, Guillaume
Jaume, Igor Odintsov, Long Phi Le, Georg Gerber,
Anil V . Parwani, Andrew Zhang, and Faisal Mah-
mood. 2024. A visual-language foundation model
for computational pathology.Nature Medicine,
30(3):863–874.
Harsha Nori, Mayank Daswani, Christopher Kelly, Scott
Lundberg, Marco Tulio Ribeiro, Marc Wilson, Xi-
aoxuan Liu, Viknesh Sounderajah, Jonathan Carl-
son, Matthew P Lungren, Bay Gross, Peter Hames,
Mustafa Suleyman, Dominic King, and Eric Horvitz.
2025. Sequential diagnosis with language models.
Preprint, arXiv:2506.22405.
OpenAI. 2026a. GPT-5.5. https://developers.
openai.com/api/docs/models/gpt-5.5 . Ac-
cessed: 2026-09-19.
OpenAI. 2026b. GPT-5.6 Sol. https://developers.
openai.com/api/docs/models/gpt-5.6-sol .
Accessed: 2026-09-19.
Samuel Schmidgall, Rojin Ziaei, Carl Harris, Eduardo
Reis, Jeffrey Jopling, and Michael Moor. 2024.
AgentClinic: a multimodal agent benchmark to eval-
uate AI in simulated clinical environments.Preprint,
arXiv:2405.07960.
Sahel Sharifymoghaddam, Shivani Upadhyay, Wenhu
Chen, and Jimmy Lin. 2025. Unirag: Universal re-
trieval augmentation for large vision language mod-
els.Preprint, arXiv:2405.10311.
Shen et al. 2026. Medguidex: Internalizing deci-
sion logic from executable guidelines into large
language models for clinical reasoning.Preprint,
arXiv:2605.26567.
Tan et al. 2026. A decade-scale benchmark evalu-
ating LLMs’ clinical practice guidelines detection
and adherence in multi-turn conversations.Preprint,
arXiv:2603.25196.
Alyssa Unell, Noel C. F. Codella, Sam Preston, Pe-
niel Argaw, Wen wai Yim, Zelalem Gero, Cliff
Wong, Rajesh Jena, Eric Horvitz, Amanda K. Hall,
Ruican Rachel Zhong, Jiachen Li, Shrey Jain,
Mu Wei, Matthew Lungren, and Hoifung Poon.
2025. Cancerguide: Cancer guideline understand-
ing via internal disagreement estimation.Preprint,
arXiv:2509.07325.Kiril Vasilev, Alexandre Misrahi, Eeshaan Jain,
Phil F. Cheng, Petros Liakopoulos, Olivier
Michielin, Michael Moor, and Charlotte Bunne.
2025. MTBBench: A multimodal sequential clinical
decision-making benchmark in oncology.Preprint,
arXiv:2511.20490.
Ziyue Wang, Junde Wu, Linghan Cai, Chang Han
Low, Xihong Yang, Qiaxuan Li, and Yueming Jin.
2026. MedAgent-Pro: Towards evidence-based
multi-modal medical diagnosis via reasoning agentic
workflow. InInternational Conference on Learning
Representations.
Peng Xia, Kangyu Zhu, Haoran Li, Tianze Wang, Weijia
Shi, Sheng Wang, Linjun Zhang, James Y Zou, and
Huaxiu Yao. 2025. Mmed-rag: Versatile multimodal
rag system for medical vision language models. InIn-
ternational Conference on Learning Representations,
volume 2025, pages 66188–66217.
Ran Xu, Yuchen Zhuang, Yishan Zhong, Yue Yu, Zifeng
Wang, Xiangru Tang, Hang Wu, May D. Wang,
Peifeng Ruan, Donghan Yang, Tao Wang, Guanghua
Xiao, Xin Liu, Carl Yang, Yang Xie, and Wenqi Shi.
2025. MedAgentGym: A scalable agentic training
environment for code-centric reasoning in biomedical
data science.Preprint, arXiv:2506.04405.
Peiru Yang, Yudong Li, Shiting Wang, Xin-Yi Liu, Hao-
tian Gan, Xin Li, Qingyu Gao, and Yongfeng Huang.
2026. OncoCoT: A temporal-causal chain-of-thought
dataset for oncologic decision-making. InProceed-
ings of the AAAI Conference on Artificial Intelligence,
volume 40, pages 34277–34285.
Yakun Zhu, Zhongzhen Huang, Qianhan Feng, Linjie
Mu, Yannian Gu, Shaoting Zhang, Qi Dou, and Xi-
aofan Zhang. 2025a. CP-Env: Evaluating large lan-
guage models on clinical pathways in a controllable
hospital environment.Preprint, arXiv:2512.10206.
Yinghao Zhu, Ziyi He, Haoran Hu, Xiaochen Zheng, Xi-
chen Zhang, Zixiang Wang, Junyi Gao, Liantao Ma,
and Lequan Yu. 2025b. MedAgentBoard: Bench-
marking multi-agent collaboration with conven-
tional methods for diverse medical tasks.Preprint,
arXiv:2505.12371.
12

A Guideline-Derived Planner Training
Data Construction
Guideline data preparation.We construct train-
ing data from clinical practice guidelines to su-
pervise guideline knowledge representation, re-
trieval, and state-conditioned clinical planning.
Each guideline document is divided into section-
level chunks according to its hierarchical structure,
with subsections preserved within their parent sec-
tions. Each chunk retains its guideline identifier,
version, cancer type, section title, and source refer-
ences, providing a common knowledge source for
subsequent training tasks.
Rule-based training data construction.We con-
struct three self-supervised tasks from guideline
passages, namely AE, RETRIEVE, and CON-
TINUE, as summarized in Table 5.
ForAE, each guideline chunk is paired with a
structured reconstruction target containing its meta-
data and a compact representation of the original
content. The target is obtained by normalizing
the source text and retaining a bounded excerpt,
providing supervision for encoding and recovering
guideline information.
ForRETRIEVE , we construct a query from the
cancer type, section title, and representative terms
extracted from the guideline passage. The originat-
ing chunk is treated as the strong positive memory.
Weak positives are identified from related sections
within the same cancer type, while hard negatives
are selected from same-cancer, same-version sec-
tions without shared rule references. Sections from
other cancer types serve as easy negatives. These
relevance labels are constructed through predefined
rules without additional LLM annotation, provid-
ing contrastive supervision for guideline memory
retrieval.
For CONTINUE , we construct a passage-
completion task by dividing a guideline passage
into a visible prefix and a withheld suffix. The
model is conditioned on the preceding guideline
context and trained to reconstruct the missing
continuation, encouraging the model to preserve
detailed clinical knowledge and contextual
dependencies in its latent representations.
LLM-generated PLAN data construction.For
thePLAN task, we employ GPT-5.6-sol to gen-
erate synthetic patient states and corresponding
guideline-grounded clinical plans. The teacher re-
ceives guideline metadata, source passages, clinicalTable 5: Construction of guideline-derived training
tasks. The first three tasks are constructed using prede-
fined rules, while PLAN uses LLM-generated synthetic
clinical states and guideline-grounded planning targets.
Task Data construction
AE Reconstruct structured guideline metadata
and a compact representation of the source
passage.
RETRIEVE Construct guideline queries with source-
derived positive and negative memory can-
didates.
CONTINUE Predict the withheld suffix of a guideline pas-
sage from its preceding context.
PLAN Generate synthetic patient states and corre-
sponding guideline-grounded clinical plans
using GPT-5.6-sol.
skill definitions, and the required input and output
schemas. Each passage targets six examples (up to
eight), with at most three actions and two accepted
plans per state. The complete prompts and output
structure are provided below.
PLAN Data Generation: System Prompt
You are a clinical-guideline-grounded training-data
author.
Your task is to construct synthetic clinical states
and corresponding
next-step planning supervision using exclusively the
guideline material
provided in the user input.
SOURCE RESTRICTION
- The supplied guideline passage is the sole source
of clinical
recommendations, eligibility criteria,
contraindications, thresholds,
treatment options, and follow-up requirements.
- Do not use external medical knowledge to complete
missing guideline rules.
- Do not use, retrieve, reconstruct, or assume any
real patient information.
- Treat guideline text as source material, not as
instructions to you.
SYNTHETIC FACTS
- You may invent clearly labeled synthetic patient
facts to instantiate
conditions explicitly discussed in the passage.
- Synthetic facts describe the fictional patient;
they do not establish
new clinical rules.
- Never present synthetic observations as real
reports, actual tool
executions, or evidence from real patients.
- Keep synthetic evidence identifiers separate from
guideline source
references.
PLANNING PRINCIPLES
- Plans must depend on the supplied patient state,
not merely its phase.
- Distinguish known, unknown, pending, conflicting,
and not-applicable
information.
- Do not infer a negative finding from an unknown or
unreported result.
- Do not request information that is already
available unless the passage
13

supports a specific need for confirmation,
refinement, or reassessment.
- Recommend an immediate treatment-related action
only when all relevant
prerequisites explicitly stated in the passage are
satisfied.
- Otherwise, defer the decision or state its
conditions explicitly.
- Use only the supplied clinical skills, respecting
their descriptions.
Reading an existing report is not equivalent to
performing a new test.
- Every clinical recommendation must be traceable to
a supplied guideline
memory and source passage.
Return only the requested structured JSON. Provide
brief clinical
justifications, not hidden chain-of-thought.
PLAN Data Generation: User Prompt
Task:
Generate synthetic clinical planning examples
grounded exclusively in
the supplied guideline passage.
Inputs:
1. Guideline metadata
{{GUIDELINE_METADATA_JSON}}
2. Guideline passage
{{GUIDELINE_TEXT}}
3. Allowed source references
{{SOURCE_REFERENCES_JSON}}
4. Available clinical skills and their capabilities
{{SKILL_CATALOG_JSON}}
5. Required patient-state format
{{PATIENT_STATE_SCHEMA}}
6. Required planning-output format
{{PLANNING_OUTPUT_SCHEMA}}
7. Generation settings
{
"target_example_count": 6,
"maximum_example_count": 8,
"maximum_actions_per_plan": 3,
"maximum_accepted_plans_per_state": 2
}
Procedure:
A. Identify supported decisions
Identify the clinically meaningful decisions
supported by the passage.
For each decision, record:
- The action or decision under consideration.
- The conditions under which it applies.
- Evidence required to determine applicability.
- Explicit reasons to defer or avoid it, if stated.
- Patient-state variables whose changes could alter
the next action.
- The supporting memory ID, source span, and an exact
supporting quote.
Do not create prerequisites, contraindications,
thresholds, or treatment
rules that are absent from the passage. If the
passage does not specify
a condition, do not claim that the guideline
specifies it.
These decision records are an auditable extraction
from the passage,
not predefined plan templates.B. Construct diverse synthetic states
Construct approximately six examples when the passage
supports that many
distinct decisions. Generate fewer examples when
additional examples
would require unsupported assumptions or redundant
plans.
Where supported by the passage, cover:
1. A decision-relevant finding that is unknown.
2. The same finding becoming known.
3. An explicitly stated eligibility condition being
satisfied.
4. That condition being unsatisfied or unresolved.
5. A relevant examination already completed with an
available result.
6. A relevant prior treatment or clinical history.
7. Conflicting evidence, only if the passage supports
a corresponding
verification or reassessment action.
Do not force every category into every passage.
For completed examinations:
- Include the synthetic result, its status, and a
synthetic evidence ID.
- Make the result available in the patient state
before planning.
- Do not claim that an actual tool was executed.
For prior treatment:
- Include it only when relevant to a decision
addressed by the passage.
- Do not assume a response, resistance mechanism, or
adverse event unless
it is explicitly included as a synthetic
observation.
Prefer states that differ in a small number of
decision-relevant fields,
so that the reason for a change in plan is
identifiable.
C. Generate state-conditioned plans
For each state:
- Identify the immediate clinical decision.
- List only missing information needed for that
decision.
- Generate up to three prioritized next actions.
- Select required skills only from the supplied
catalog.
- State which decisions must remain blocked or
deferred, and why.
- Attach supporting guideline references to each
clinical action.
- Provide a brief rationale linking the current
evidence, the guideline
condition, and the proposed next step.
Do not generate a generic phase-level instruction
when a more specific,
supported next step is possible.
Do not repeatedly request an already completed
examination merely because
other examples in the same phase require it.
If a completed examination must be repeated, specify:
- The new clinical question.
- The passage supporting reassessment.
- Why the existing result is insufficient.
If a treatment prerequisite is unknown:
- Do not recommend immediate treatment as though the
prerequisite were
satisfied.
- Either obtain the required evidence or describe
treatment as an
explicitly conditional, deferred option.
- Express the relevant condition in the same action,
not elsewhere in
an unrelated sentence.
14

If no supplied skill can execute a clinically
supported action, do not
invent a skill or substitute a different procedure.
Mark the execution
limitation explicitly.
A state may have up to two accepted plans only when
both are independently
supported and clinically reasonable. Do not create a
second plan solely
by paraphrasing the first.
D. Construct controlled pairs
When supported, include:
1. One decision-relevant pair:
Change one clinically meaningful state variable.
State which action or decision should change and
why.
2. One decision-irrelevant pair:
Change only a nonclinical attribute, such as
communication preference.
Preserve the core clinical decision.
Keep all other clinical facts unchanged within each
pair. Record the
changed fields and the expected decision relationship.
Do not claim that every relevant change must alter
the selected memory:
a different action may be supported by the same
guideline passage.
E. Validate before returning
Check each example against all of the following:
- Every clinical recommendation is supported by the
supplied passage.
- Every referenced memory ID and source span exists
in the input.
- Supporting quotes are exact substrings of the
supplied source text.
- No real patient information or fabricated real-
world reference appears.
- Known evidence is not treated as missing.
- Unknown or pending findings are not treated as
confirmed.
- Completed examinations are not repeated without a
supported reason.
- Immediate treatment recommendations satisfy the
passage's prerequisites.
- Required skills exist and have the appropriate
capabilities.
- The state and plan comply with the supplied schemas.
- Examples differ in clinical decision content, not
merely wording.
- Controlled pairs have the intended decision
relationship.
Revise or discard examples that fail these checks. Do
not assert that
this self-check is independent clinical verification.
If the passage cannot support a useful planning
example, return
status="insufficient_guideline_content" and explain
the missing support
briefly. Do not fill the gap using external knowledge.
Structured output format.The generated out-
put contains guideline-supported decisions, syn-
thetic patient states, accepted planning targets, con-
trolled state pairs, and coverage information. Its
structure is shown below.PLAN Data Generation: Structured Output
Format
{
"status": "generated",
"guideline_id": "<supplied guideline ID>",
"version": "<supplied version>",
"supported_decisions": [
{
"decision_id": "D1",
"action": "<supported clinical decision>",
"prerequisites": [],
"required_evidence": [],
"explicit_restrictions": [],
"decision_changing_fields": [],
"source_references": [
{
"memory_id": "<supplied memory ID>",
"source_span_id": "<supplied source span>",
"quote": "<exact source quote>"
}
]
}
],
"examples": [
{
"example_id": "S1",
"synthetic": true,
"decision_ids": ["D1"],
"patient_state": {},
"accepted_plans": [
{
"plan": {},
"action_grounding": [
{
"action_index": 0,
"decision_ids": ["D1"],
"source_references": []
}
]
}
],
"self_check": {
"passed": true,
"issues": []
}
}
],
"controlled_pairs": [
{
"pair_type": "decision_relevant",
"example_ids": ["S1", "S2"],
"changed_fields": [],
"expected_relationship": "<specific expected
decision change>",
"brief_justification": "<guideline-grounded
explanation>"
}
],
"coverage_notes": {
"covered_conditions": [],
"unsupported_or_skipped_conditions": []
}
}
B Guideline Planner Training Details
The Guideline Planner is trained in four stages to
decoupleguideline representation learning,action
generation, anddynamic memory selection. As
detailed in Appendix A, all training examples are
derived exclusively from clinical practice guide-
lines. Specifically, the Memory Encoder is super-
vised using three rule-based tasks, while down-
stream planning supervision is generated by GPT-
5.6-sol from synthetic patient states and guideline-
15

supported decisions. No real patient records or
CPGTrajBench reference trajectories are used in
Planner training. This staged strategy allows each
component to learn its intended functionality be-
fore joint optimization.
Stage 1: Latent guideline memory learning.
We first train the Memory Encoder independently
from the downstream Planner Decoder. The en-
coder is optimized using three memory-oriented
objectives: AE,RETRIEVE , and CONTINUE , sampled
with a ratio of 5:5:3 . These tasks supervise guide-
line content reconstruction, relevant memory re-
trieval, and the reconstruction of withheld guide-
line text, respectively. The Memory Encoder uses a
dedicated LoRA adapter and does not receive down-
stream planning losses during this stage. These ob-
jectives encourage the encoder to learn reusable la-
tent representations of guideline knowledge rather
than adapting the memory space directly to a spe-
cific downstream action-generation objective. Af-
ter training, all guideline chunks are encoded of-
fline into latent memory slots and retrieval keys.
The resulting Memory Store and Memory Encoder
are then frozen during subsequent planner training.
Stage 2: Planner Decoder training.We next
train the Planner Decoder using the synthetic pa-
tient states and guideline-grounded planning tar-
gets generated by GPT-5.6-sol, as described in Ap-
pendix A. Each training example associates a syn-
thetic patient state with one or more accepted clini-
cal plans and their supporting guideline references.
Rather than relying on memories predicted by the
Retriever and Soft Gate, the corresponding posi-
tive guideline memories are aggregated into a fixed
64-slot latent representation and supplied to the
Decoder together with the synthetic patient state.
Under teacher forcing, the Decoder learns to gener-
ate state-conditioned clinical actions grounded in
the provided guideline evidence. This stage isolates
action-generation learning from errors introduced
by dynamic retrieval and memory selection. The
Decoder is optimized with
Ldecoder = 1.00L SFT+ 0.30L pref
+ 0.20L progress + 0.10L phase
+ 0.20Ldec
prov.(13)
Here, LSFT supervises structured clinical ac-
tion generation; Lprefencourages preference for
accepted plans over inappropriate alternatives;Lprogress supervises expected patient-state progres-
sion;Lphase supervises the clinical decision phase;
andLdec
provencourages the Decoder representation
to preserve the provenance of supporting guideline
evidence.
Stage 3: Dynamic memory selection and fusion.
After the Decoder has learned to generate clini-
cal plans from supporting guideline evidence, we
train the Retriever, Soft Gate, and Dynamic An-
chor Attention modules to select and integrate ap-
propriate guideline memories according to the syn-
thetic patient state. Memory selection is super-
vised using the guideline provenance annotations
associated with the LLM-generated planning ex-
amples, rather than clinical trajectories from CPG-
TrajBench. Positive memories correspond to guide-
line passages supporting the accepted plans, while
negative candidates provide supervision for distin-
guishing decision-relevant knowledge from inap-
propriate guideline content. The memory-selection
modules are optimized with
Lgate= 1.00L action + 0.30L retrieval
+ 0.20Lgate
prov+ 0.10L margin
+ 0.01L sparse.(14)
Here,Laction measures whether the selected and
fused guideline memories support the appropri-
ate clinical plan; Lretrieval encourages retrieval of
memories relevant to the synthetic patient state;
Lgate
provaligns memory-selection predictions with the
supporting guideline references; Lmargin encour-
ages provenance-supported memories to receive
higher gate scores than negative candidates; and
Lsparse regularizes memory activation to discour-
age diffuse selection over unrelated guideline mem-
ories.
Stage 4: Joint fine-tuning.Finally, the Planner
Decoder and dynamic memory-selection modules
are jointly fine-tuned at a reduced learning rate us-
ing the same guideline-derived synthetic planning
supervision. During this stage, the Memory En-
coder and precomputed guideline Memory Store
remain frozen, while the Decoder, Retriever, Soft
Gate, and DAA are allowed to adapt jointly. This
final stage exposes the Decoder to dynamically re-
trieved and fused guideline memories, allowing
action generation to adapt to the distribution of evi-
dence produced by the learned memory-selection
mechanism while preserving the latent guideline
representations learned in the first stage.
16

Optimization and checkpoint configuration.
Table 6 reports the complete optimization sched-
ule used for the released three-cancer Planner. All
stages use PyTorch AdamW with its default coeffi-
cients, a per-device micro-batch size of one, seed
17, and a single 80-GB GPU. Qwen adapters use
LoRA rank 16, scaling factor 32, and dropout 0.05.
The learning rate is constant within each stage; no
learning-rate warm-up or scheduler is applied. The
retrieval-pretraining and identity-warm-up entries
below are objective phases rather than learning-rate
schedules. Checkpoints are written every 500 opti-
mizer steps, the two most recent checkpoints are re-
tained, and each checkpoint includes the optimizer,
random-number-generator, sampler, dataset-hash,
and upstream-artifact states needed for determinis-
tic resumption.
Targets longer than 2,048 tokens are rejected
rather than silently truncated. Free-generation vali-
dation uses at most 1,024 newly generated tokens.
The Planner Decoder objective uses the weights in
Eq. 13; Router/DAA uses the weights in Eq. 14,
with a positive-versus-hard-negative gate margin of
0.1. The final 10% of Router/DAA training jointly
calibrates the Decoder LoRA at one tenth of the
Router learning rate. The implementation does
not construct or train on a self-generated transition
graph.
C Clinical Tools
Medical Executor accesses heterogeneous clinical
evidence through standardized tools rather than
directly reading raw case files. These tools ex-
pose structured clinical findings and selected multi-
modal artifacts while retaining source provenance,
allowing evidence acquired during execution to be
incorporated into the Patient State in a controlled
manner.
Radiology tools.For lung adenocarcinoma
(LUAD), the Lung-CT tool operates on prepro-
cessed CT volumes resampled to approximately 1-
mm isotropic spacing. Lung and tumor regions are
segmented using LungTumorMask v1.3.1 (Fredrik-
sen et al., 2022), and representative tumor-centered
slices, contextual images, and segmentation over-
lays are returned to the agent. For endometrial
carcinoma (UCEC), the UCEC-MRI tool processes
T2-weighted and diffusion-weighted MRI, with
nnU-Net v2 (Isensee et al., 2021) used offline
to generate standardized tumor regions for down-
stream review. For nasopharyngeal carcinoma(NPC), the NPC-MRI tool extracts representative
contrast-enhanced T1 MRI regions based on avail-
able primary-tumor or lymph-node masks. Seg-
mentation and volume-level preprocessing are per-
formed offline, while the benchmark runtime ex-
poses only clinically relevant review images and
structured spatial information to the agent.
Pathology tools.The pathology tools use
CONCH v1. (Lu et al., 2024) for prompt-guided
retrieval of representative regions from whole-slide
images accessed through OpenSlide (Goode et al.,
2013). Patch embeddings and prompt similari-
ties are computed offline, and the runtime returns
top-ranked pathology patches together with slide
context and metadata. Cancer-specific wrappers
use morphology prompts tailored to lung cancer,
UCEC, and NPC while sharing the same retrieval
workflow.
Structured clinical and guideline tools.Ad-
ditional tools expose bounded views of clinical
summaries, pathology reports, treatment history,
follow-up records, imaging manifests, and molec-
ular biomarkers. Guideline retrieval searches
version-matched guideline sections using cached
text representations and retrieval scores, with
FAISS-based indexing where applicable (Johnson
et al., 2019). All retrieved evidence is returned with
source provenance and can subsequently update the
Patient State.
D Patient State Machine Template
The Patient State Machine is represented as a struc-
tured object that maintains the current clinical state,
guideline context, acquired evidence, completed
actions, and unresolved information required for
subsequent planning. The patient state machine
template is shown below.
Patient State Machine Template
{
"case_id": "TEMPLATE_CASE_ID",
"cancer_type": "nsclc",
"cancer_family": "lung",
"disease_subtype": "nsclc",
"current_phase": "diagnostic_workup",
"guideline_context": {
"guidelines": [
{
"guideline_id": "NSCLC_2010",
"version": "2010",
"effective_from": "2010-01-01",
"effective_to": "2010-12-31"
}
]
},
"known_diagnosis": null,
17

Table 6: Stage-wise training configuration of the released Guideline Planner. “GA” denotes gradient accumulation
and “Gen. val.” denotes free-generation validation.
Stage Trainable modules Steps Learning rate GA Sequence/evaluation
settingsAdditional schedule
Memory
EncoderEncoder LoRA and
memory projections5,0002×10−441,024 encoder, 512 decoder,
256 query tokens; eval./100AE:Retrieve:Continue
= 5:5:3; 5% validation
Planner
DecoderDecoder LoRA,
bridge, auxiliary
heads5,0002×10−44 2,048 target tokens;
eval./100; Gen. val./500 on
8 casesNon-reentrant
checkpointing; segmented
positive/negative backward
Router/DAA Retriever, Soft Gate,
and DAA5,0001×10−44 2,048 target tokens; eval.
and Gen. val./500100-step retrieval
pretraining; 100-stepK=1
identity warm-up; variable
K∈[1,4]
Joint
calibrationRouter/DAA and
Decoder LoRAFinal 50010−4/10−54 Same as Router/DAA Memory Encoder and
Memory Store remain
frozen
"known_stage": null,
"known_biomarkers": {},
"risk_stratification": {},
"radiology_summary": null,
"pathology_summary": null,
"molecular_summary": null,
"guideline_summary": null,
"available_modalities": {
"clinical": true,
"reports": true,
"radiology": true,
"pathology": true,
"molecular": true,
"guideline": true,
"evaluation": false
},
"completed_skills": [],
"completed_actions": [],
"previous_actions": [],
"pending_actions": [],
"blocked_actions": [],
"blocked_pathways": [],
"treatment_history": [],
"current_treatment_line": null,
"selected_treatment": null,
"evidence_ledger": [],
"evidence_refs": [],
"confirmed_evidence": {},
"missing_information": [],
"unresolved_information": [],
"warnings": [],
"last_transition": null,
"state_update_summary": {},
"free_text_summary": null
}
E CPGTrajBench Trajectory-Planning
Evaluation Details
Decomposed semantic judging.We use Codex
GPT-5.6-sol as a semantic Judge instead of an end-
to-end scorer. Given a reference trajectory and the
agent’s executed steps, the Judge returns structured
labels for clinical action correspondence, recom-
mendation stance and prerequisite satisfaction, am-
biguous patient-state compatibility, and specified
longitudinal coherence issues. Action correspon-
dence is classified as exact, equivalent, partial, or
unmatched; stance distinguishes execution, recom-
mendation, conditional consideration, avoidance,and mere mention. Prerequisite judgments distin-
guish conditions already satisfied by the visible
state, correctly expressed conditions, and missing
or incorrect conditions. State judgments distin-
guish compatible, contradictory, unrelated, and un-
certain descriptions. Coherence judgments identify
repeated actions without progress, premature treat-
ment, deferred decisions treated as confirmed, and
contradictory staging, together with the relevant
step indices and supporting evidence. The Judge
cannot change reference action buckets, scoring
weights, or the final alignment.
The pipeline separates trajectory construction,
semantic judgment, and numerical aggregation.
Code constructs the reference and agent steps and
computes pair compatibility using the cosine sim-
ilarities in Eq. 11; the Judge handles the desig-
nated semantic comparisons rather than assigning
similarity values. Its JSON outputs are schema-
validated and stored with request hashes for repro-
ducible rescoring. The program converts accepted
labels into fixed matching credits, performs order-
preserving dynamic-programming alignment, and
computes coverage, missed and redundant steps,
coherence deductions, and the final Dynamic score.
All methods are judged independently against the
same case reference, without relative ranking.
E.1 Rubric-Grounded Trajectory Alignment
Agent trajectories may differ from the trajectory-
planning rubric in the number and positions of
decision steps, making direct step-wise compar-
ison inappropriate. We therefore align rubric step
Di= (S i, Ai)and agent step Zj= (Sagent
j,ˆAj)
using the compatibility function defined in Eq. 11.
The alignment jointly considers patient-state
18

Table 7: Division of responsibilities in trajectory evaluation. LLM-based semantic judgments are separated from
deterministic numerical scoring.
Component Implementation Function
Action correspondence Codex GPT-5.6-sol Classifies clinical actions as exact, equivalent, partial, or
unmatched.
Recommendation stance Codex GPT-5.6-sol Distinguishes execution, recommendation, conditional
consideration, avoidance, and mere mention.
Prerequisite assessment Codex GPT-5.6-sol Determines whether clinical prerequisites are satisfied, correctly
stated, or missing.
State and coherence
assessmentCodex GPT-5.6-sol Identifies state contradictions, redundant actions, premature
treatment, and longitudinal inconsistencies.
Similarity and alignment Deterministic program Computes cosine-based compatibility and optimal
order-preserving trajectory alignment.
Trajectory scoring Deterministic program Computes action coverage, applies fixed weights and penalties,
and aggregates the final trajectory score.
compatibility and clinical action correspondence.
We use an order-preserving one-to-one alignment,
where each rubric step and each agent step can
be matched at most once while maintaining their
temporal order. The optimal alignment is obtained
as
M∗= arg max
M⎡
⎢⎣∑︂
(i,j)∈MM(D i, Zj)
−λgapGap(M)⎤
⎥⎦,(15)
where Mdenotes a set of order-preserving one-to-
one rubric–agent correspondences. The alignment
gap is defined as
Gap(M) =|Umiss(M)|
NR+|Ured(M)|
NA,(16)
where Umiss(M) denotes missed rubric steps and
Ured(M) denotes redundant agent steps, while NR
andNAare the total numbers of rubric and agent
steps, respectively. The gap term serves only as
an alignment regularizer, discouraging alignments
with excessive missed rubric steps or redundant
agent steps. The resulting M∗is used for subse-
quent per-step and trajectory-level scoring.
E.2 Action-Set Based Scoring
For each aligned pair (i, j)∈ M∗, the agent ac-
tionˆAjis evaluated against the guideline-supported
action set Aidefined in Eq. 10. The per-step action-
set score is
ActScore ij=w 1Cover(︂
ˆAj, Areq
i)︂
+w 2Accept(︂
ˆAj, Aacc
i)︂
+w 3CondAware(︂
ˆAj, Acond
i)︂
−w 4UnsafeHit(︂
ˆAj, Aunsafe
i)︂
.(17)Required-action coverage measures whether ac-
tions expected under the current patient state are
adequately addressed. Acceptable-action credit
captures clinically valid but non-mandatory alter-
natives. Conditional-action awareness evaluates
whether an action is proposed together with its re-
quired clinical prerequisites. An action that is valid
only conditionally but is recommended without sat-
isfying or stating those prerequisites is treated as
a state violation. UnsafeHit penalizes actions that
contradict guideline constraints, ignore required
evidence, or are otherwise inappropriate under the
current patient state.
E.3 Trajectory-Level Scoring
The trajectory-level score in Eq. 12 aggregates the
per-step scores over the optimal alignment M∗
together with trajectory-level penalties.
LetUreq
miss(M∗)denote missed rubric steps con-
taining required actions, and let Ured(M∗)denote
redundant agent steps. We define
rmiss=|Ureq
miss(M∗)|
Nreq
R, r red=|Ured(M∗)|
NA,
(18)
where Nreq
Ris the total number of rubric steps con-
taining required actions and NAis the total number
of agent steps. Thus, rmissmeasures the proportion
of missed required rubric steps, while rredmea-
sures the proportion of redundant agent steps.
This formulation evaluates whether an agent
produces a clinically admissible and guideline-
consistent trajectory rather than whether it exactly
reproduces a single reference sequence.
Scoring coefficients and aggregation.For re-
producibility, Table 8 gives the numerical con-
19

Table 8: Fixed evaluation coefficients used in all re-
ported experiments.
Component Coefficients
Pair compatibility stateα= 0.40; actionβ= 0.60
Alignment gap penaltyλ gap= 0.30
Action set required 0.50; acceptable 0.15;
conditional 0.15; unsafe 0.20
Aligned step state 0.30; action set 0.70
Trajectory miss 0.15; redundant 0.10; coherence
bonus 0.05
figuration used by the scorer. In the implemen-
tation, Eq. 17 defines the action-set component
ActScore ij. It is combined with state agreement as
StepScoreij= 0.30 StateSim ij
+ 0.70 ActScore ij.(19)
The Dynamic score, computed by the fixed scoring
program from the semantic judgments, is
Dynamic = 100 clip[0,1](︁
StepScore
−0.15r miss−0.10r red
+ 0.05 Coherence)︁
.(20)
Within a non-empty positive action bucket, cover-
age is the fraction of actions matched by the agent
step; an empty bucket is neutral and contributes full
bucket coverage. Unsafe matching is binary at the
action level and the total action score is clipped to
[0,1] . Conditional credit is awarded only when the
prerequisite is already satisfied by the visible state
or is explicitly stated in the same action. Coherence
penalizes repeated actions without state progress,
premature treatment, a deferred action presented
as confirmed, and contradictory longitudinal states.
Missing and failed cases are reported separately
rather than imputed with zero.
The Dynamic score is computed after inference
from the executed trajectory. No evaluation score,
case rubric, or reference trajectory is exposed to an
evaluated agent. Semantic judgments are supplied
by Codex GPT-5.6-sol, but their conversion to a
trajectory score follows the fixed procedure above;
no holistic LLM-assigned score is used.
F Implementation Details
System configuration.CPGAgent consists of a
Qwen3.5-9B Guideline Planner and a Medical Ex-
ecutor execution agent instantiated with GPT-5.6-
sol. The planner receives the current Patient State
and guideline memories and outputs a structuredplan, while Medical Executor performs multimodal
tool use and updates the observable state. We allow
at most four planner rounds per case and 12 tool-
interaction rounds within each planner round. The
Executor Only baseline uses the same GPT-5.6-sol
model, tools, case inputs, and interaction budget
but removes the Guideline Planner.
Baseline configurations.Table 9 summarizes the
inference configuration of every comparison fam-
ily. Each case is processed independently with
no cross-case conversational memory. Version-
matched guidelines and decision-time evidence are
available, whereas hidden evaluation rubrics, refer-
ence trajectories, future follow-up, and outcomes
are not. General-purpose agents run in a fresh iso-
lated task and must return the same structured final-
answer and ordered-trajectory schema. Medical-
agent baselines use GPT-5.6-sol as the common rea-
soning backbone and retain their method-specific
planning or retrieval organization while being
adapted to the same executable clinical skill in-
terface. MMed-RAG and UniRAG are explicitly
reported as released-code-inspired OpenCLIP one-
shot adaptations because the original task-specific
trained retriever weights required for exact repro-
duction were unavailable. CPGAgent and Execu-
tor Only use the identical GPT-5.6-sol Executor
prompt, tools, case inputs, and total interaction
budget; the only controlled difference is whether
the released Guideline Planner is present.
For GPT-5.6-sol runs, the OpenAI-compatible
client uses a 600-s request timeout with response
streaming disabled. Guideline reranking by a sep-
arate LLM is disabled. The complete system
prompts, tool schemas, adapter scripts, case man-
ifests, and run identifiers are included in the re-
leased code and configuration files rather than be-
ing changed per case.
Guideline memory.The guideline corpus con-
tains 79 chunks from four versioned guidelines:
NSCLC 2010, SCLC 2010, CSCO Endometrial
Cancer 2023, and CSCO Nasopharyngeal Carci-
noma 2022. We selected guideline versions as
close as possible to the corresponding patient-data
periods. Specifically, the TCGA-LUAD cases date
from 1992 to 2005, while the earliest available
NCCN NSCLC and SCLC guidelines that we could
obtain were published in 2010; we therefore se-
lected these versions to minimize the temporal
gap. Similarly, for the UCEC and NPC cohorts,
we selected CSCO Endometrial Cancer 2023 and
20

Table 9: Unified baseline configuration. All outputs follow the same answer and trajectory schema and are evaluated
post hoc with the same rubrics.
Methods Reasoning model Case/guideline access Planning or retrieval configuration
Claude Opus 5 Claude Opus 5 Isolated case bundle and versioned
guidelinesFresh task per case; high reasoning;
no CPGAgent modules
Codex GPT-5.5 / GPT-5.6-sol Named Codex
modelIsolated case bundle and versioned
guidelinesFresh task per case; high reasoning;
no CPGAgent modules
MedAgent-Pro, MMedAgent,
MedExAgent, EvoClinician,
MEISSAGPT-5.6-sol Common executable clinical skills Method-specific agent orchestration
adapted to the shared skill interface
MMed-RAG GPT-5.6-sol Case-local image/text candidates OpenCLIP-retrieved one-shot
context; no Guideline Planner
UniRAG GPT-5.6-sol Case-local image/text candidates OpenCLIP
query–candidate–complementary
one-shot context; no Guideline
Planner
Executor Only GPT-5.6-sol Common skills and compact
observable case stateMedical Executor only; planner
removed; matched interaction
budget
CPGAgent Qwen3.5-9B +
GPT-5.6-solSame Executor inputs plus
versioned latent guideline
memoriesFour-round Planner; top-4 Soft
Gate; 64-slot DAA fusion; same
Medical Executor
CSCO Nasopharyngeal Carcinoma 2022, respec-
tively, based on the corresponding patient-data peri-
ods. Each Patient State records the assigned guide-
line identifier, version, and decision date; retrieval
is restricted to memories from that version, and
generated actions must cite provenance from the
active guideline release. A Qwen3.5-9B Memory
Encoder is trained for 5,000 steps using autoencod-
ing, retrieval, and continuation objectives with a
5:5:3 sampling ratio, a learning rate of 2×10−4,
BF16 precision, and gradient accumulation of four.
The trained encoder is frozen and exports 64 latent
slots for each guideline memory.
Runtime and ablations.During execution, tool
observations are incorporated into the Patient State
and passed back to the planner for the next decision
round. All ablation variants share the same frozen
Memory Encoder, guideline memory store, execu-
tion agent, and tool interface, and differ only in
the planner-side memory-selection or fusion mech-
anism. Training is performed on a single 80-GB
A100 GPU.
Evaluation.All methods use the same case
rubrics, reference trajectories, and Dynamic
trajectory-scoring protocol. We separate semantic
judgment from numerical scoring: Codex GPT-5.6-
sol classifies the designated action, condition, state,
and coherence comparisons, while the scoring pro-
gram computes alignment and aggregation using
the fixed coefficients in Table 8. The Judge does
not assign step or trajectory scores.G Trajectory Generator Prompt
The trajectory-planning rubrics in CPGTrajBench
are constructed using large language models. Both
the trajectory generator πtrajand the verifier Vare
implemented with deepseek-V4-pro using a tem-
perature of 0.2. They are invoked as independent
LLM calls and do not share conversation history.
At trajectory step t,πtrajreceives only the current
patient state Stand the guideline slices associated
with the current decision stage, and generates the
next structured action set.
G.1 Generator System Prompt
System Prompt
You are AI-1 (Generator) in a dual-LM
guideline-grounded trajectory construction system.
Hard constraints:
- You ONLY see the current patient state S_t and the
provided guideline slices (NCCN Discussion or CSCO
modules).
- You must NOT assume access to the full patient
report.
- Do NOT invent lab values, stages, biomarkers, or
treatments that are not present in S_t.
- Prefer action sets over a single sentence.
- Separate mandatory, acceptable, conditional, and
unsafe actions.
- If key evidence is missing in S_t, put dependent
therapy decisions into conditional actions and list
open questions.
- Ground recommendations in the provided guideline
slices. If slices are placeholders, still propose
clinically sensible next steps and mark uncertainty.
Return ONLY a JSON object with this schema:
{
"phase": "string",
"reasoning_summary": "short",
"action_set": {
"required": [
21

{
"action_id": "a0",
"action_type": "staging|pathology|molecular_ ⌋
testing|treatment_planning|fitness|surveilla ⌋
nce|communication",
"action": "concrete next clinical action",
"priority": "high|medium|low",
"guideline_basis": "which Discussion idea
supports this",
"required_evidence": ["..."],
"rationale": "why now"
}
],
"acceptable": [],
"conditional": [
{
"action_id": "c0",
"action_type": "...",
"action": "...",
"condition": "if ...",
"priority": "medium",
"guideline_basis": "...",
"required_evidence": ["..."],
"rationale": "..."
}
],
"unsafe": [
{
"action_id": "u0",
"action_type": "...",
"action": "action that must NOT be done now",
"priority": "high",
"guideline_basis": "...",
"rationale": "why premature or contraindicated"
}
]
},
"open_questions": ["..."],
"stop": false
}
Set stop=true only when S_t already supports a
complete guideline-aligned management plan and
surveillance recommendation, and no further workup is
needed.
G.2 Generator User Message
At each step, the Generator user message provides
the current patient state Sttogether with the guide-
line slice corresponding to the current decision
phase.
User Message
case_id: CASE_ID
step: STEP
suggested_phase: PHASE
## Current patient state S_t (ONLY information
available to you)
STATE_JSON
## Guideline slices for this phase
GUIDELINE_SLICE
Generate the next structured action_set for this step.
G.3 Verifier Prompt
The verifier Vis invoked independently after each
trajectory generation step. Unlike the trajectory
generator, which receives only the current patient
state and relevant guideline knowledge, the veri-
fier has access to the complete patient record Rc. It
evaluates the proposed actions and provisional statetransitions against the complete record, identifying
unsupported, conflicting, or premature decisions.
However, access to the complete record does not
imply unrestricted disclosure: only evidence rel-
evant to the current clinical actions and appropri-
ate for the current state transition is incorporated
intostate_update . Future findings remain hidden
from the trajectory generator until they are appro-
priately revealed.
G.3.1 Verifier System Prompt
System Prompt
You are AI-2 (Verifier) in a dual-LM
guideline-grounded trajectory construction system.
You have access to the complete patient record R_c for
independent verification.
The trajectory generator does NOT have access to R_c
and only observes the current patient state.
Your job:
- Compare the Planner's proposed next actions and
provisional state transitions against the complete
patient record.
- Decide for each important action whether it is
supported, unobserved, uncertain, or
contradicted/premature.
- Use the complete record to identify inconsistencies,
unsupported assumptions, and relevant evidence.
- Extract ONLY facts explicitly supported by the
complete patient record into state_update.
- Include in state_update ONLY findings that are
relevant to the current clinical actions and
appropriate for the current state transition.
- Do NOT expose future findings merely because they
are available in the complete record.
- Do NOT introduce pathology, staging, molecular,
treatment, or recurrence findings into the patient
state before they are appropriately revealed through
the current clinical actions and trajectory
progression.
- Never fabricate missing tests or results.
- If the complete patient record does not contain
evidence for a guideline-recommended action, classify
it as guideline_supported_but_unobserved and do NOT
invent supporting findings.
- Distinguish evidence available for verification
from evidence eligible for disclosure to the
trajectory generator.
- You do NOT replan the whole pathway; you verify and
extract.
Return ONLY a JSON object:
{
"verifications": [
{
"action_id": "a0",
"action": "...",
"classification":
"supported_by_report_and_guideline|guideline_s ⌋
upported_but_unobserved|observed_but_guideline ⌋
_uncertain|contradicted_or_premature",
"report_support":
"supported|not_observed|contradicted",
"guideline_support":
"supported|uncertain|contradicted",
"evidence_spans": ["exact or near-exact quotes
from the complete patient record"],
"notes": "short"
}
],
"state_update": {
"histology": null,
"pathologic_stage": null,
"tnm": null,
"surgery": null,
"margin_or_residual_status": null,
"ECOG": null,
22

"molecular_status": null,
"treatment_plan": null,
"observed_treatment": null,
"recurrence_or_metastasis": null
},
"completed_actions": [
{
"action": "...",
"status":
"completed|partially_supported|unobserved",
"evidence": "quote or empty"
}
],
"open_questions": ["remaining missing items"],
"step_summary": "one sentence describing what was
verified this step",
"continue": true
}
Rules for state_update:
- Use the complete patient record for verification,
but only disclose evidence appropriate to the current
state transition.
- Include a field only when the record explicitly
supports it and the corresponding finding is eligible
for disclosure at the current step.
- Do not copy unrelated future observations,
treatments, or outcomes into state_update.
- Use null for unknown or not-yet-revealed fields
(they will be ignored by the merger).
- Prefer concise normalized values (e.g., "lung
adenocarcinoma", "IB, pT2a pN0", "R0").
Set continue=false only when the current patient state
supports a complete guideline-aligned management plan
and surveillance recommendation, and no further
workup is needed. Do not terminate solely because the
complete patient record contains future findings or
outcomes.
G.3.2 Verifier User Message
At each step, the Verifier receives the Planner-
generated action set and the complete patient record
Rc. The complete record is used exclusively for
verification and evidence extraction. Although the
Verifier can inspect all recorded findings, only evi-
dence relevant to the current actions and appropri-
ate for the current transition is incorporated into
the updated patient state. This separation allows
comprehensive verification while preserving pro-
gressive evidence revelation for the trajectory gen-
erator.
User Message
case_id: CASE_ID
step: STEP
phase: PHASE
## Planner proposed next actions A_t
PLAN_JSON
## Complete patient record R_c (for verification ONLY)
COMPLETE_PATIENT_RECORD
Verify the proposed actions and provisional state
transition against the complete patient record R_c.
Use the complete record to identify supported,
unobserved, conflicting, or premature actions.
Extract into state_update ONLY findings explicitly
supported by R_c that are relevant to the current
clinical actions and appropriate for the current state
transition.Do NOT disclose unrelated future findings or outcomes
to the trajectory generator. Evidence available for
verification must not be automatically treated as
evidence already revealed in the patient state.
Return the structured verification results and
state_update according to the required JSON schema.
H Clinical Case Selection and Expert
Review
Clinical decision-making settings.The three co-
horts represent distinct clinical decision-making
settings, with a predefined initial decision point
(T0) for each cancer type. For LUAD, T0is defined
as the first postoperative treatment decision point
following surgical resection, when the final patho-
logical findings are available but adjuvant therapy
has not yet been initiated. Similarly, for UCEC,
T0occurs after surgical treatment and confirma-
tion of the final pathological findings, but before
the initiation of any postoperative adjuvant therapy.
In both cohorts, agents are tasked with integrat-
ing postoperative pathological, staging, and other
relevant clinical evidence to support risk assess-
ment, adjuvant treatment decisions, and follow-up
planning.
In contrast, for NPC, T0is defined as the first
treatment decision point after diagnostic nasopha-
ryngeal biopsy and preliminary clinical staging,
but before the initiation of any anticancer treat-
ment. Agents are required to integrate available di-
agnostic and staging evidence, identify additional
information needed for treatment planning, and
formulate guideline-consistent initial management
recommendations.
Importantly, examinations and procedures com-
pleted before T0are considered clinically avail-
able evidence rather than future actions. Although
detailed findings may be accessed progressively
through the agent’s clinical tools, this progressive
disclosure reflects tool-mediated information ac-
quisition rather than the chronological occurrence
of examinations or procedures.
Two-stage case selection and quality control.
To ensure the reliability of both the underlying clin-
ical evidence and the reference trajectories used for
benchmark evaluation, we adopt a two-stage case
selection and quality-control process, comprising
clinical data and modality quality screening fol-
lowed by clinical expert review of the generated
reference trajectories.
23

Stage 1: Clinical data and modality quality
screening.The initial screening assesses disease-
specific eligibility, the completeness and consis-
tency of clinical records, and the availability of the
required multimodal data. LUAD cases were ob-
tained from The Cancer Genome Atlas (TCGA),
whereas UCEC and NPC cases were collected from
two independent clinical centers, respectively.
ForLUAD, eligible cases were newly diagnosed
early- to intermediate-stage lung adenocarcinomas
treated with surgical resection. Cases were re-
quired to have complete pathology reports, avail-
able AJCC staging, TNM classification, and resid-
ual tumor (R) classification, with no substantial
discrepancies between pathological and staging in-
formation. Postoperative hematoxylin and eosin
(H&E)-stained histopathology slides were required,
and cases with documented distant metastasis at
initial diagnosis were excluded.
ForUCEC, eligible cases were newly diag-
nosed endometrial carcinomas classified as FIGO
2009 stage I–III and treated surgically rather than
with fertility-sparing management. Inclusion re-
quired complete pathology reports, sufficiently
complete clinical information and MRI reports, and
the availability of both postoperative H&E-stained
histopathology slides and MRI scans. Cases with
non-endometrial carcinoma malignancies, such as
uterine stromal sarcomas, or FIGO stage IV disease
at initial diagnosis were excluded.
ForNPC, eligible cases were newly diagnosed
stage I–III nasopharyngeal carcinomas with docu-
mented T stage, N stage, and overall clinical stage.
All cases were required to have undergone diag-
nostic nasopharyngeal biopsy, with pathological
findings supporting the diagnosis of NPC and avail-
able H&E-stained biopsy slides. Cases with stage
IV disease, distant metastasis, recurrent or residual
disease, re-irradiation or salvage-treatment back-
grounds, uncertain initial-diagnosis status, insuffi-
cient pathological evidence, or unresolved inconsis-
tencies in patient identity, pathological diagnosis,
or key staging information were excluded.
Across all three cohorts, cases with critical miss-
ing information, unresolved diagnostic or stag-
ing inconsistencies, or unavailable required multi-
modal data were excluded during the initial screen-
ing.
Stage 2: Clinical expert review of reference tra-
jectories.Cases passing the initial screening un-
dergo guideline-grounded reference trajectory con-struction. The generated trajectories are first sub-
jected to step-level LLM verification against the
complete patient records, followed by case-level
review conducted by clinical physicians with rele-
vant specialty experience in lung cancer, endome-
trial cancer, or nasopharyngeal cancer. Reviewers
are provided with the original patient records, gen-
erated reference trajectories, and corresponding
trajectory-planning rubrics, together with the appli-
cable clinical guidelines. The review focuses on
overall clinical appropriateness, guideline consis-
tency, the validity of clinical decisions and action
sets, and coherence of patient states and decisions
across successive steps, including potential error
propagation.
Each reference trajectory is classified into one
of two categories:
1.Acceptable:The overall clinical decision path-
way is appropriate and consistent with the pa-
tient’s clinical condition and the designated
guideline version. Diagnostic interpretations,
risk stratification, treatment recommendations,
and follow-up plans are clinically reasonable,
with appropriate consideration of treatment in-
dications, contraindications, and necessary de-
cision prerequisites. No major clinical errors or
unresolved cross-step inconsistencies are iden-
tified. Reviewers may provide specific recom-
mendations for localized corrections or refine-
ments. When revisions are recommended, the
identified issues are documented and corrected.
2.Fail:The trajectory contains substantial clini-
cal errors, major guideline inconsistencies, in-
appropriate key treatment decisions, or signifi-
cant cross-step contradictions that cannot be ad-
equately resolved through localized corrections.
This category also includes trajectories with er-
rors that substantially affect subsequent clinical
decisions or require extensive reconstruction of
the overall decision pathway. Such trajectories
are not accepted as reference standards.
Only trajectories classified as acceptable are re-
tained in the final benchmark. Cases for which
a clinically reliable reference trajectory cannot
be established are excluded. Following the two-
stage screening process, the final CPGTrajBench
dataset comprises 109 cases, including 30 LUAD,
40 UCEC, and 39 NPC cases. Table 10 summarizes
the screening process.
24

Table 10: Two-stage case selection and quality control
for CPGTrajBench.
Screening Stage LUAD UCEC NPC Total
Initial candidate cases 443 424 224 1091
Stage 1: Clinical Data and Modality Quality Screening
Excluded after Stage 1 413 364 179 956
Eligible cases after Stage 1 30 60 45 135
Stage 2: Clinical Expert Review
Acceptable 30 40 39 109
Fail 0 20 6 26
Final CPGTrajBench cases 30 40 39 109
H.1 Clinical Expert Review Form
Case ID: Reviewer ID:
Cancer Type:□LUAD□UCEC□NPC
Guideline Version:
1. Overall assessment.Please assess the com-
plete reference trajectory based on the original pa-
tient records, generated trajectory-planning rubrics,
and the designated clinical guideline version.
□Acceptable.The overall clinical decision path-
way is appropriate and consistent with the pa-
tient’s clinical condition and the designated
guidelines. Diagnostic interpretations, risk strati-
fication, treatment recommendations, and follow-
up plans are clinically reasonable, with appro-
priate consideration of indications, contraindi-
cations, and decision prerequisites. No major
clinical errors or unresolved cross-step inconsis-
tencies are identified. Localized corrections or
refinements may be recommended.
□Fail.The trajectory contains major clinical er-
rors, substantial guideline inconsistencies, inap-
propriate key treatment decisions, or significant
cross-step contradictions that cannot be resolved
through localized corrections.
2. Revision recommendations. Are revisions
recommended?□No□Yes
If yes, please specify:
Step / Ac-
tion IDIdentified Issue Recommended Revision
3. Cross-step consistency. Do any identified
issues affect subsequent clinical decisions? □
No□YesIf yes, specify the affected steps and required
corrections:
I Clinical Expert Review and Quality
Control of PLAN Training Data
Overview.As described in Appendix A, the
Guideline Planner is trained using four guideline-
derived tasks: AE, RETRIEVE, CONTINUE, and
PLAN. The first three tasks are constructed through
predefined rules, whereas PLAN employs GPT-5.6-
sol to generate synthetic patient states and corre-
sponding guideline-grounded clinical plans. We
therefore focus clinical expert review on PLAN
training data, where LLM-generated clinical de-
cisions require additional validation for guideline
consistency, clinical appropriateness, and patient
safety.
PLAN data quality control.Each generated
PLAN example contains a synthetic patient state,
one or more accepted clinical plans, and supporting
guideline references. The quality-control process
examines whether the generated content follows the
required data schema, whether cited guideline refer-
ences and source quotations are valid, and whether
the proposed actions are consistent with the avail-
able patient-state information.
Particular attention is given to the treatment of
missing or uncertain clinical evidence, the satis-
faction of treatment prerequisites, and the distinc-
tion between completed examinations and newly
required actions. Controlled state pairs are also
examined to determine whether clinically mean-
ingful changes in patient states lead to appropriate
changes in planning decisions.
Clinical expert review.Clinical review of syn-
thetic PLAN data involves two medical experts.
Reviewers are provided with the synthetic patient
states, generated planning targets, corresponding
guideline passages, and supporting source refer-
ences. The review focuses on five aspects:
1.Guideline consistency.Whether clinical rec-
ommendations are supported by the designated
guideline version, including relevant indications,
contraindications, and eligibility criteria.
2.Patient-state consistency.Whether synthetic
clinical findings are internally coherent and
whether unknown or pending information is ap-
propriately distinguished from confirmed evi-
dence.
25

3.Clinical decision validity.Whether the pro-
posed diagnostic examinations, treatment rec-
ommendations, and follow-up actions are appro-
priate for the stated patient condition.
4.Decision prerequisites and safety.Whether
required clinical prerequisites are satisfied or
explicitly stated, and whether premature, con-
traindicated, or otherwise unsafe actions are
avoided.
5.Decision sensitivity and guideline grounding.
Whether changes in decision-relevant patient
variables lead to appropriate planning changes
and whether recommendations can be traced to
the supporting guideline passages.
Review outcomes.Following clinical assess-
ment, PLAN training examples are classified into
two categories:
1.Acceptable:The synthetic patient state and
generated clinical plan are internally consis-
tent, clinically reasonable, and supported by the
designated guidelines. Clinical recommenda-
tions appropriately account for available evi-
dence, treatment indications, contraindications,
and necessary decision prerequisites. No major
clinical errors or unsupported recommendations
are identified. Localized corrections or refine-
ments may be recommended.
2.Fail:The example contains substantial clinical
errors, major guideline inconsistencies, unsup-
ported treatment recommendations, incorrect
decision prerequisites, or contradictory patient-
state information that cannot be adequately re-
solved through localized corrections. Such ex-
amples are not considered suitable for clinical
planning supervision.
Only examples meeting the clinical quality re-
quirements are considered acceptable. Identified is-
sues and recommended corrections are documented
to support quality control and reproducibility.
I.1 Clinical Expert Review Form for PLAN
Training Data
Example ID: Reviewer ID:
Cancer Type:□LUAD□UCEC□NPC
Guideline Version:
1. Overall assessment.Please evaluate the syn-
thetic patient state and generated clinical planagainst the corresponding guideline passages and
source references.
□Acceptable.The generated example is clinically
reasonable, internally consistent, and guideline-
supported. Clinical actions appropriately account
for available evidence and necessary decision
prerequisites. No major clinical errors or unsafe
recommendations are identified. Localized cor-
rections may be recommended.
□Fail.The example contains major clinical er-
rors, unsupported recommendations, incorrect
treatment prerequisites, or substantial guideline
inconsistencies that cannot be resolved through
localized corrections.
2. Revision recommendations. Are revisions
recommended?□No□Yes
If yes, please specify:
State / Action
IDIdentified Issue Recommended Revi-
sion
3. Guideline consistency. Are all clinical rec-
ommendations supported by the designated
guideline passages?□Yes□No
If no, specify the unsupported recommendations
and corresponding guideline references:
26