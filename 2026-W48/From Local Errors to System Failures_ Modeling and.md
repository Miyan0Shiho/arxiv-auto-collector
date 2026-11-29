# From Local Errors to System Failures: Modeling and Benchmarking Error Propagation in Multi-Agent LLM Systems

**Authors**: Wenlong Yu, Bingxu Lu, Qilong Wang, Qinghua Hu, Qianru Sun

**Published**: 2026-11-23 17:20:43

**PDF URL**: [https://arxiv.org/pdf/2611.31063v1](https://arxiv.org/pdf/2611.31063v1)

## Abstract
In multi-agent systems (MAS) built on large language models (LLMs), errors can propagate through intermediate messages and compromise final answers. However, outcome-based evaluation obscures how agents amplify, attenuate, or correct these errors. We propose Response-Aware Error Propagation among Agents (REPA), a structural model that connects measured local responses to system-level error propagation. REPA separately estimates input assembly and agent processing across multiple error channels, while theoretical analysis relates local modeling errors to endpoint prediction error. Experiments span three Qwen base models, six MAS workflows, and ten knowledge and reasoning settings in ErrPropBench-10. REPA achieves a mean condition-level Spearman correlation of 0.84 across base models, compared with 0.47 for direct regression. Controlled experiments also demonstrate its utility for targeted recovery. REPA-guided retrieval-augmented generation (RAG) improves accuracy over no retrieval by an average of 19 percentage points with 16% additional tokens. By linking local agent behavior to system susceptibility, REPA provides an interpretable foundation for studying error propagation and developing targeted optimization in MAS.

## Full Text


<!-- PDF content starts -->

From Local Errors to System Failures:
Modeling and Benchmarking Error Propagation in
Multi-Agent LLM Systems
Wenlong Yu1Bingxu Lu2∗Qilong Wang3Qinghua Hu3Qianru Sun1
1Singapore Management University, Singapore2Nankai University, Tianjin, China3Tianjin University, Tianjin, China
Abstract
In multi-agent systems (MAS) built on large language models (LLMs), errors can propagate
throughintermediatemessagesandcompromisefinalanswers. However, outcome-basedevaluation
obscures how agents amplify, attenuate, or correct these errors. We propose Response-Aware
Error Propagation among Agents (REPA), a structural model that connects measured local
responses to system-level error propagation. REPA separately estimates input assembly and
agent processing across multiple error channels, while theoretical analysis relates local modeling
errors to endpoint prediction error. Experiments span three Qwen base models, six MAS
workflows, and ten knowledge and reasoning settings in ErrPropBench-10. REPA achieves a
mean condition-level Spearman correlation of 0.84 across base models, compared with 0.47
for direct regression. Controlled experiments also demonstrate its utility for targeted recovery.
REPA-guided retrieval-augmented generation (RAG) improves accuracy over no retrieval by an
average of 19 percentage points with 16% additional tokens. By linking local agent behavior to
system susceptibility, REPA provides an interpretable foundation for studying error propagation
and developing targeted optimization in MAS.
1 Introduction
Multi-agent systems (MAS) built on large language models (LLMs) address complex tasks through
role specialization and structured communication (Wu et al., 2023; Li et al., 2023; Hong et al., 2024).
Within these workflows, downstream agents incorporate intermediate results from upstream agents
into their reasoning and decision-making. This dependence, however, also creates pathways through
which inaccurate external information or erroneous agent responses can propagate and compromise
the final answer (Huang et al., 2025; Jia et al., 2026). Understanding MAS reliability therefore
requires examining how individual agents respond to erroneous information and how workflow
dependencies link these local responses to the final task outcome.
This local-to-system relationship cannot be captured by final-answer correctness alone (Liu
et al., 2026; Jia et al., 2026). An agent may reject, revise, or adopt misleading information, and
the workflow then determines which downstream agents receive its response (Huang et al., 2025;
Shen et al., 2025). Moreover, different patterns of error adoption and correction can produce the
same final correctness label, obscuring how erroneous information was handled within the workflow.
Therefore, a propagation analysis should examine intermediate inputs and outputs alongside task
outcomes, distinguishing changes in message content from changes in task performance.
∗Corresponding author. Emails:wloongyu@gmail.com,lubingxu@nankai.edu.cn.
1
arXiv:2611.31063v1  [cs.MA]  23 Nov 2026

Recent studies have advanced failure diagnosis and robustness evaluation in MAS (Cemri
et al., 2025; Zhang et al., 2025; Jia et al., 2026; Emde et al., 2026b), while others examine how
communication topology and repeated interactions shape information propagation and hallucination
dynamics (Shen et al., 2025; Jamshidi et al., 2026; Jamshidi, 2026). Some optimization approaches
require additional training, whereas post-hoc attribution relies on completed execution traces (Shen
et al., 2025; Zhou et al., 2026; Zhang et al., 2025). A complementary question is whether system-level
propagation can be predicted from local measurements without fine-tuning the underlying LLMs or
observing downstream test outputs. Answering this question requires distinguishing how erroneous
information changes an agent’s input from how the agent responds across multiple error channels.
These local responses must then be composed through downstream processing and aggregation, since
local susceptibility alone does not determine the final system response. The central challenge is
therefore to connect separately estimated local responses with independently validated system-level
predictions.
To connect measured local responses with system-level predictions, we propose Response-Aware
Error Propagation among Agents (REPA), a structural model of error propagation across multiple
error channels. Reference and perturbed executions of the same instance are compared under
matched conditions, yielding continuous-valued changes at corresponding agent inputs and outputs
for separately estimating input-assembly and agent-processing responses. REPA then composes
these locally estimated response models along the executed workflow, explicitly accounting for
aggregation and finite-round feedback. Once fitted, it predicts system-level propagation from source
measurements and execution structure, without fine-tuning the underlying LLMs or observing
test-time intermediate states or final outputs. Under the modeling assumptions, theoretical analysis
characterizes this composition and relates local modeling errors to endpoint prediction error.
Our evaluation covers six MAS workflows and single-agent baselines using open-source foundation
models of varying sizes (Qwen Team, 2024; 2026a). To establish a reliable measurement basis
for local response estimation and system-level validation, we first assess observer agreement with
independent reference judgments, then evaluate REPA’s predictions within fixed conditions. To
extend the evaluation across multiple knowledge and reasoning tasks, we construct ErrPropBench-10,
covering seven domains and three multi-hop question-answering datasets. Further experiments
demonstrate that REPA-derived estimates can guide node selection, targeted prompt restoration,
and retrieval-augmented generation (RAG), supporting both agent-level refinement and MAS-level
optimization at a reasonable inference cost. Overall, the main contributions are as follows:
•A local-to-system model of error propagation.We propose REPA, a structural model of
error propagation in MAS based on continuous-valued responses across multiple error channels.
REPA characterizes how errors at individual agents are transformed through downstream
processing and aggregation. By composing locally estimated agent responses along the executed
topology, it predicts system-level susceptibility to error propagation.
•Local response estimation and compositional analysis.Motivated by Lipschitz sensi-
tivity analysis, REPA estimates input-assembly and agent-processing responses from paired
observations. Theoretical analysis derives explicit expressions for topology-dependent error
propagation, showing how propagation predictions depend on perturbation placement and
output selection, in addition to the communication topology.
•Guided recovery, enhancement, and a controlled benchmark.Recovery studies show
that prompt refinement and RAG at candidate nodes identified by REPA improve MAS
performance at modest inference cost. We also develop a benchmark for paired evaluation of
error propagation across ten knowledge and reasoning settings.
2

2 Related Work
Failure diagnosis and propagation modeling.MAST characterizes failure modes (Cemri
et al., 2025), while Who&When attributes failures from execution traces (Zhang et al., 2025).
Controlled-fault evaluations assess robustness (Huang et al., 2025; Jia et al., 2026; Yu et al., 2025),
and MASEval evaluates system-level performance (Emde et al., 2026b). Structural studies examine
influence-driven topology learning, uncertainty preservation, hallucination dynamics, and preference
transmission (Shen et al., 2025; Emde et al., 2026a; Jamshidi et al., 2026; Jamshidi, 2026; Liu, 2026;
Niu et al., 2026). These studies establish the importance of interaction structure, although their
influence, uncertainty, and preference measures target different quantities from paired semantic-error
changes.
Agent refinement and targeted recovery.Self-Refine and Reflexion use feedback to revise
outputs, while RAG and Self-RAG supply retrieved evidence (Madaan et al., 2023; Shinn et al.,
2023; Lewis et al., 2020; Asai et al., 2024). ResMAS combines learned topology optimization with
prompt refinement; MASC detects anomalies through next-execution reconstruction and triggers
correction (Zhou et al., 2026; Shen et al., 2026). Self-Refine and Reflexion operate through additional
inference rather than parameter updates, whereas the full ResMAS and MASC pipelines include
learned components. These approaches improve task outcomes through refinement or correction, but
do not directly test whether locally measured responses can predict system-level error propagation.
REPA connects these research directions through a local-to-system model. Its key distinction
is the separate estimation of input-assembly and agent-processing responses across multiple error
channels, composed through downstream workflows. Once fitted, the model predicts system responses
without fine-tuning the underlying LLMs or observing test-time intermediate states and final outputs.
Theoretical analysis links local modeling errors to end-to-end prediction error, while controlled
restoration and evidence-placement experiments demonstrate REPA’s ability to guide targeted
optimization of agents and MAS. Appendix B gives more comparison details.
3 REPA: Formulation and Analysis
As illustrated in Fig. 1, REPA predicts system-level responses to a source perturbation by composing
locally estimated input-assembly and agent-response maps. Paired measurements distinguish changes
in agent inputs from output responses. The resulting diagnostics inform targeted refinement to
improve task performance at reasonable inference cost. Theoretical analysis establishes the finite-
execution composition and relates local modeling errors to system-level prediction error. Further
details on estimation and theoretical derivations are provided in Appendix A.
3.1 Paired Measurement and Prediction Task
An experimental condition cspecifies the model configuration, perturbation and placement, workflow,
and observation and readout rules. For each instance i, the reference execution t(0),s
icvand the
perturbed execution t(1),s
icvuse the same configuration except for the specified intervention, although
the reference need not be correct. Each agent invocation forms a separate node v, and finite-round
feedback is unfolded in execution order to obtain a directed acyclic graph (DAG)G c.
Lets∈ {in,out} identify the input or output at node v. A fixed observer ψuses a paired scoring
functionD ψto measure content discrepancy acrossderror channels,
xs
icv=D ψ
t(0),s
icv, t(1),s
icv
∈[0,1]d.(1)
3

1Study context, workflows and paired runsErrPropBench-107 knowledge + 3 multi-hop QAHotpotQALocal paired tracesSequentialParallel votingHierarchicalMeshDebateFeedback2Local assembly, observed Agent responses and frozen predictionSource observationReferencePerturbedzObserverInput assemblyAvDirect sourceBv(c)zUpstream messageΣu Av[u] !xuout+Agent response modelFIT: measured input/output pairsAgent vObserverxvinxvoutNonnegative ridgeλ = 0.1, no interceptMv!xvin!xvoutAgent optimizationRAG+promptEndpoint readoutAfter final Agent processingC!yicFixed endpoint formatPredicted response3Systempropagationandvalidation4Evidence and prompt refinementLocal mapsA MA MA MA MWvu = Mv Av[u]T = (I + W + ⋯ + WL) M"yic = G zicIndependent readoutδ = e(1) − e(0)Findnodes to refinev∗Frozen responseEvaluationContentTask AbilityCostPaired traces
Compose & validateIterative refinementNodes: foundation models           Arrows: message dependenciesPerturbation & paired runsReferencePerturbedCommonLocalized
#xvout = Mv #xvinMv
G = C T BEvidence / prompt optimizationFigure 1:Overview of REPA and its evaluation workflow.REPA composes input-assembly
and agent-response models along the executed workflow to predict system-level error responses. The
diagnostics inform prompt and evidence refinement for improved agent and MAS performance.
Each coordinate ofxs
icvquantifies the discrepancy in one channel. REPA predicts content discrepan-
cies from paired observer measurements without fine-tuning the underlying LLMs. The observer
separately scores error severity in reference and perturbed outputs to distinguish increases in error
severity from correction, while a task judge evaluates final-answer correctness.
The source discrepancyz icis the input discrepancy measured at the designated source node,
zic:=xin
ic,vsrc(c). This node is the first invocation under common exposure and the designated recipient
under localized exposure. Starting from the measured source discrepancy, REPA recursively predicts
downstream discrepancy vectors, using predicted rather than measured parent-output discrepancies.
The final prediction is compared with the independently measured output discrepancy.
3.2 Input Assembly and Local Response Estimation
REPA separately models how source perturbations and upstream messages affect an agent’s input
and how the agent transforms the resulting input discrepancy into an output response. For node
v, the assembly vectorf icv∈Rhv
+collects source and parent-output discrepancies, where hvis its
dimension. Omittingiandcfor clarity, input assembly and agent response are modeled as
xin
v=A vfv+ϵin
v,xout
v=M vxin
v+ϵout
v.(2)
The input-assembly map Av∈Rd×h v
+transforms this vector into the d-channel discrepancy. In
the agent-response map Mv∈Rd×d
+, rows index output channels, columns index input channels,
and off-diagonal entries capture cross-channel predictive associations. The residuals account for
variation not explained by assembly and processing (e.g., measurement error). Lipschitz-type
sensitivity analysis and Taylor approximation motivate the local linear representation under suitable
4

smoothness assumptions (Khalil, 2002; Nocedal and Wright, 2006). In REPA, the response maps are
estimated from paired observations rather than computed as exact Jacobians or certified sensitivity
bounds.
The two maps are estimated separately from observed local states on the fitting set:
Av= arg min
A≥0X
(i,c)∈F v∥xin
icv−Af icv∥2
2+λ∥A∥2
F,
Mv= arg min
M≥0X
(i,c)∈F v∥xout
icv−Mxin
icv∥2
2+λ∥M∥2
F.(3)
The fitting set Fvcontains paired observations across perturbations and placements for a fixed
workflow. The response maps are estimated using nonnegative ridge regression, with regularization
to stabilize coefficient estimation (Hoerl and Kennard, 1970). Once the maps are frozen, prediction
proceeds in workflow order, replacing measured parent outputs inf vwith their predicted values:
bxin
v=A vbfv,bxout
v=M vbxin
v.(4)
3.3 Execution-Aware Composition and Readout
To express the node-wise predictions at the system level, stack the output-discrepancy vectors of all
Ninvocations intoxout∈RNd. The block-diagonal matrix M=diag(M1, . . . , M N)collects their
agent-response maps. For the specified perturbation placement, the matrix B∈RNd×p
+collects the
active source-input blocks of the assembly maps Av, where pdenotes the source dimension ( p=dfor
the source discrepancy defined above). For each executed connection u→v, letA[u]
vdenote the block
that maps nodeu’s output discrepancy intov’s input discrepancy. The corresponding propagation
block is Wvu=MvA[u]
v, with Wvu= 0when no such connection exists. Thus, MBzrepresents
the direct source contribution after agent processing, while Wcarries parent-output discrepancies
through subsequent assembly and processing. The recursive prediction can then be written as
bxout=MBz+W bxout,by=Cbxout.(5)
The execution order makes Wstrictly block-lower-triangular, enabling sequential prediction. C
selects the final output coordinates after the corresponding agent-response models.
Unrolling the recursion maps source perturbations to final output discrepancies. The following
identity shows how this mapping combines the fitted local responses with the execution structure.
For a fixed invocation DAG whose longest directed path containsLedges,
S=LX
k=0Wk, T=SM, G=CTB, by=Gz.(6)
Each term Wkcollects contributions along executed paths of length k. Together with the initial
processing factor M, these contributions form T, while G=CTBincorporates source placement
and final readout. The system-level map Gis constructed by composing the fitted AvandMvalong
the executed workflow, without additional global fitting. This finite-execution identity requires no
infinite-horizon stability assumption and does not imply that text generation itself is linear.
To summarize system susceptibility under condition c, we aggregate the observed and predicted
response magnitudes over the same set of eligible samplesI c,
sc=P
i∈Ic∥yic∥2
Zc,bs c=P
i∈Ic∥byic∥2
Zc,y ic=C cxout
ic.(7)
5

Here scandbscdenote measured and predicted susceptibility, respectively. The shared denominator
Zc>0normalizes for source-perturbation magnitude according to the fixed metric. These scores
quantify responses to injected errors rather than task-failure probabilities.
3.4 Diagnostics and Targeted Refinement
Suboptimal agent configurations can impair local responses and downstream task performance.
REPA distinguishes local deterioration from changes inherited from upstream agents to identify
nodes requiring targeted refinement. Let∆ hvdenote the observer-scored decline in agent function
relative to a reference execution. The diagnostic score and node-selection rule are
rv=
∆hv−X
u∈pa(v)winv
vu∆hu

+, v⋆= arg max
v∈V crv.(8)
Here winv
vudenotes an entry of the inverse diagnostic operator Winv. The maps Av,Mv, and Winvare
fitted separately in their measurement spaces using the same nonnegative ridge estimation procedure.
rvquantifies local deterioration beyond that explained by upstream changes, prioritizing agents with
greater unresolved deficiencies for targeted refinement. The candidate set Vcincludes nodes with
valid measurements and observed deterioration. RAG introduces retrieved evidence at the node
identified by REPA, providing additional information for further refinement. The evidence is retrieved
using the original task query and supplements the agent’s input without altering the remaining
configurations. Subsequent experiments demonstrate that REPA supports effective node selection,
agent refinement and evidence introduction, improving MAS accuracy at reasonable inference cost.
4 Experiments
Our experiments evaluate how multi-channel local errors affect MAS performance and whether
REPA can predict system-level susceptibility by composing locally estimated agent responses. These
studies connect measurement validation, controlled error propagation, structural prediction, and
MAS recovery. We evaluate recovery through final-answer accuracy and inference cost, while
ErrPropBench-10 provides broader task coverage. Further protocols, prompts, analyses, and results
are provided in Appendices C and D.
4.1 Experimental Setup
Datasets and benchmark construction.The main propagation, prediction, and recovery
studies use HotpotQA (Yang et al., 2018), a Wikipedia-based multi-hop question-answering dataset.
Its questions require reasoning across multiple documents, with sentence-level supporting-fact
annotations identifying the evidence underlying each answer. This structure provides a useful setting
for examining how errors in intermediate information affect subsequent reasoning and final answers.
With HotpotQA as one of its three multi-hop question-answering settings, ErrPropBench-10 also
includes examples from 2WikiMultiHopQA and MuSiQue-Ans (Ho et al., 2020; Trivedi et al., 2022).
The remaining seven domains contain questions constructed from source fact sets covering the Roman
Empire (Berger et al., 2016), photosynthesis (Johnson, 2016; Cardona et al., 2018), DNA (National
Human Genome Research Institute, 2020), black holes (Reddy, 2020), CRISPR (Zhou and Yao,
2023), blockchain (Yaga et al., 2018), and machine learning (Zhang et al., 2023; Atherton et al.,
2023). Each domain contains 100 instances for method fitting, 20 for validation, and 30 for testing,
6

0.050.10.5151050
Evaluation cost (log)
GPT-5.6
A vs. BCC 4.8
A vs. BGPT–CC
meansGLM-4.5
AirGLM-4.7 GLM-5.2 DeepSeek
FlashDeepSeek
v4-Pro0.00.20.40.60.81.0Paired-change concordanceReference consistency Candidate agreement with joint reference
Fact Hallu ScFaith TaskIrr Cost(a) Observer reliability and cost
0 10 20 30
Accuracy (%)Fact
Hallu
ScFaith
TaskIrr15
28
16
30
13
27
14
26Original
=31Common
Localized (b) Error exposure
Figure2:Observerreliabilityanderrorexposureperformance.(a)Paired-changeconcordance
and estimated API cost (USD) per 100 question pairs; CC denotes Claude. (b) Accuracy under
common and localized exposure across four error channels.
yielding 1,500 question–answer pairs with supporting contexts overall. No source fact set or complete
evidence set is shared across the three splits. Other details appear in Appendix C.1.
Models and implementation.We use Qwen2.5-14B-Instruct (Q14), Qwen3.5-9B (Q9), and
Qwen3.5-122B-A10B (Q122) as the backbone LLMs for instantiating the evaluated MAS workflows
(Qwen Team, 2024; 2026a;b). The evaluation covers six MAS workflows (i.e., sequential, parallel
voting, debate, hierarchical, finite-round feedback, and mesh) and three single-agent baselines,
differing in role prompts, invocation patterns, and communication topologies. Q14 runs on NVIDIA
V100 GPUs and the other LLMs on NVIDIA PRO 6000 GPUs.
Measurement, fitting, and evaluation.We compare reference and perturbed executions of
the same instance with the model configuration, workflow, and experimental conditions matched.
Common exposure supplies the same perturbation to all agents receiving the shared input, whereas
localized exposure injects it at a single node. REPA considers factual errors (Fact), hallucination
(Hallu), source faithfulness (ScFaith), and task irrelevance (TaskIrr), with Fact and Hallu examined
in greater detail in this work. Paired fitting-set observations estimate local responses AvandMv
using nonnegative ridge regression with λ= 0.1. These matrices jointly model input assembly and
agent processing along the executed workflow, linking local responses to system-level predictions.
Fitting, calibration, and testing use disjoint datasets, and the main results are reported on the test
sets with the fitted matrices held fixed.
4.2 Observer Reliability and Measurement Validity
Observer accuracy is fundamental to a reliable analysis of error propagation. Classical estimation
theory explicitly accounts for measurement uncertainty (Kalman, 1960), while input–output analysis
characterizes how disturbances propagate through interconnected systems (Khalil, 2002). In REPA,
the observer quantifies local agent responses and system-level changes, making measurement accuracy
essential to model fitting and evaluation. We therefore evaluate whether the observer correctly
detects increases in error and accurately estimates changes in error scores.
To keep evaluation costs manageable, we use models from the open-source GLM (Z.ai, 2026)
and DeepSeek (DeepSeek-AI, 2026) families as candidate observers. Following the LLM-as-a-judge
7

Dir. Elab. Roles Seq. V ote Deb. Hier. Feed. Mesh0.00.20.40.6AccuracySingle agent Multi-agent
Q14 Q9 Q122 Origin(a) System accuracy
Seq. V ote Debate Hier. Feed. Mesh0.00.10.20.3Accuracy decreaseRelative to OriginCommon Localized (b) Accuracy decrease
Figure 3:System performance under error injection.(a) Origin accuracy (circles) and injected
accuracy (bars). (b) Accuracy decrease from Origin under common and localized exposure.
paradigm (Zheng et al., 2023), the proprietary reference models GPT-5.6 (OpenAI, 2026) and Claude
Opus 4.8 (Anthropic, 2026) independently evaluate the same paired outputs using evidence-first
(A) and role-and-change-first (B) prompts. Reference reliability is assessed through agreement
between the two prompts within each model and between the prompt-averaged scores of the two
models. The two model means are subsequently averaged to form the joint model-based reference.
Candidate-observer reliability is evaluated using Lin’s concordance correlation coefficient (CCC) (Lin,
1989), which measures agreement with the joint reference in both pattern and magnitude. Evaluation
details are provided in Appendix C.2.
As shown in Fig. 2a, although the evidence-first prompt A and the role-and-change-first prompt
B emphasize different aspects of evaluation, they yield high within-model agreement for Fact, Hallu,
and TaskIrr (0.99, 0.89, and 0.96), while the two reference-model means remain concordant on
the same channels (0.93, 0.75, and 0.81). This two-level agreement reduces the likelihood that
the reference measurements are artifacts of a particular prompt formulation or reference model,
supporting their use as stable comparison targets for candidate observers. By contrast, ScFaith
shows less consistency between the two prompts and between the GPT and Claude means, suggesting
that these judgments are more sensitive to both prompt framing and model-specific interpretation.
Against this joint reference, DeepSeek-v4-Pro (DS) and GLM-5.2 show comparatively high agreement
on two channels, with CCCs of 0.87 for Fact and 0.60 for Hallu. Considering both agreement
performance and evaluation cost, we select DS as the primary observer under the audited scoring
protocol and emphasize Fact and Hallu. ScFaith and TaskIrr are retained as auxiliary diagnostics
because they were not independently perturbed in this observer-agreement audit and show weaker
and less consistent candidate-level agreement. Archived forward-prediction results retain their
original four-channel discrepancy-scoring protocol (Appendix D.2); the present agreement audit does
not retroactively validate those measurements.
4.3 System Performance under Controlled Error Injection
Following the observer audit, we examine the task-level consequences of error injection on Hot-
potQA (Yang et al., 2018), covering three single-agent configurations and six MAS workflows with
Q14, Q9, and Q122. The factual-error experiments compare the unperturbed reference (Origin) with
8

Table 1:Agreement between predicted and measured
system responses.Higherρand lower MAE are better.Figure 4:Fault-source localization.
95% CIs.
SpearmanρMAE
Estimator Q14 Q9 Q122 Q14 Q9 Q122
Scalar 0.25 0.04 0.27 0.29 0.27 0.27
Diagonal 0.44 0.09 0.28 0.28 0.26 0.26
Direct matrix 0.58 0.46 0.36 0.26 0.25 0.25
REPA 0.84 0.85 0.83 0.24 0.23 0.22
Local
differenceOriginal
REPAGated
REPA0.00.51.0
0.430.77 0.77
0.23
0.05 0.04Success ↑FPR ↓
common exposure through the shared task input and localized exposure at one agent input. We
additionally compare common and localized exposure across four error families: Fact, Hallu, ScFaith,
and TaskIrr. We report final-answer accuracy and its decrease from the corresponding Origin.
Q122 achieves the highest Origin accuracy in every configuration, yet its MAS accuracy decreases
by 21–33 percentage points under common exposure (Fig. 3a). Across all combinations, common
exposure yields lower accuracy than localized exposure (Fig. 3b). Across models, mean accuracy
decreases over the six workflows are 16–27 percentage points under common exposure, versus
approximately 2–4 percentage points under localized exposure. Higher Origin accuracy does not
necessarily indicate greater robustness, as accuracy in Q14’s mesh workflow falls from 0.38 to 0.08
under common exposure, whereas accuracy in its feedback workflow declines from 0.34 to 0.28.
Together, these observations show that task performance varies with both the workflow configuration
and the exposure protocol, motivating the subsequent analysis of how local agent responses combine
into system-level changes.
4.4 Predicting System Responses and Exploring Fault Localization
To link local agent behavior to system responses, we need to test whether local measurements
predict independently measured endpoint responses on held-out instances. REPA composes fitted
maps of input assembly and agent processing along the execution graph, using only the measured
source discrepancy at evaluation. We compare REPA with three estimators (scalar, diagonal and
direct-matrix) that map source discrepancies to endpoint responses. Predictions are evaluated using
Spearman correlation between predicted and observed condition gains and mean absolute error
(MAE) between predicted and observed endpoint vectors. To assess whether REPA can distinguish
a fault source from its downstream effects, we compare local differences, original REPA and gated
REPA on new instances with a predefined node disabled. Performance is evaluated using localization
success rate and false positive rate (FPR). Appendices C.3 and D.2 provide more details.
As shown in Table 1, REPA achieves correlations of 0.84, 0.85 and 0.83 on Q14, Q9 and Q122,
respectively, and the lowest MAE among the four estimators. The results show that composing local
responses provides predictive information beyond a single source-to-endpoint mapping. In the inverse
test, REPA achieves a localization success rate of 0.77, compared with 0.43 for local differences,
while lowering the FPR from 0.23 to 0.05 (Fig. 4). This exploratory finding motivates the recovery
experiments in Sec. 4.5. These results support REPA’s central idea that local measurements of agent
inputs and responses can be composed through execution structure to predict system responses.
9

HealthyDisabledRandomEndpointLocalREPA0.100.200.30Accuracy0.32
0.170.200.280.290.31(a) Agent refinement.
Q9 Q14 Q1220.000.200.400.600.80Accuracy0.310.330.51 0.51
0.460.610.570.550.63
0.55
0.490.67
1.0×1.5×2.0×2.5×
Token cost / None
None Entry Global REPA-RAG Relative cost (b) MAS refinement and relative cost.
Figure 5:REPA-guided refinement.(a) Recovery accuracy, with reported bounds. (b) RAG
accuracy as a proportion and token cost relative to None.
4.5 Diagnosis-Guided Optimization of MAS
We test whether REPA guides useful optimization in MAS, separately from prediction and fault
localization. We disable selected agent functions in six Q14 workflows. Each repair policy can restore
the original role prompt at no more than one node, allowing us to compare where it chooses to
intervene under the same repair budget. The comparators select a random node, the endpoint or
the node with the largest local change. We further evaluate evidence-based optimization through
RAG (Lewis et al., 2020), using BM25 retrieval (Robertson and Zaragoza, 2009) followed by maximal
marginal relevance (MMR) reranking (Carbonell and Goldstein, 1998). We compare four correction
methods on clean inputs, with None providing no evidence, Entry supplying evidence to root
agents, Global supplying it to every node, and REPA-RAG supplying it to one REPA-selected node.
Appendix C.4 gives more details.
With the same one-node restoration allowance, REPA brings accuracy closer to Healthy per-
formance than the other repair policies (Fig. 5a). The displayed midpoint rises from 0.17 under
disablement to 0.31, compared with 0.32 for Healthy. Its advantage over local-difference selection
supports accounting for propagated parent effects when selecting a repair location. These results
support REPA-guided optimization at the agent level, improving final-answer accuracy through
targeted prompt restoration under a fixed repair budget.
As shown in Fig. 5b, REPA-RAG uses fewer tokens than Entry while achieving higher accuracy
on all three models without changing the underlying workflow structure. REPA-RAG uses 0.55 to
0.60 of Global’s token cost, with accuracy 0.02 lower on Q9 and 0.04 higher on Q122. Although Q14
shows a larger accuracy loss, selective delivery retains much of Global’s accuracy on Q9 and Q122 at
substantially lower token cost. Together with the prompt-restoration findings, these results support
REPA-guided optimization at both the agent and system levels, balancing final-answer accuracy and
inference cost.
4.6 Sensitivity Analysis and Extension to ErrPropBench-10
We examine whether estimates for the six Q14 agents become more stable as the number of
measurements increases. For each agent, we repeatedly sample 5 to 150 records from the HotpotQA
dataset and compare the normalized variability of the resulting estimates. Beyond measurement
count, we also examine how propagation prediction varies across task domains and relates to the
base model’s task performance. Across the ten ErrPropBench-10 domains, we report Spearman
10

5 50 100 150
Number of measurements0.20.40.60.81.0Normalized variability
Dec.
Ver.
Syn.Ret.
Rea.
Fmt.Figure 6:Measurement stability.
Range width relative to five
measurements.
Roman Photo.DNA
Black h. CRISPRBlock.ML
Hotpot 2Wiki MuS.00.51.0Spearman / EM ↑
00.51.0
MAE ↓Spearman ↑ MAE ↓ QA EM ↑Figure 7:Cross-domain prediction.Reported rank correlation
and MAE with direct-QA EM as a fraction.
rank correlation and MAE for propagation predictions. For context, we also evaluate Q14 on 100
questions per domain with their original evidence, using normalized exact match (EM) to measure
direct question-answering performance. Appendices C.5 and C.6 give more details.
In Fig. 6, normalized range widths decrease from 1.00 at five measurements to a range of 0.19–0.24
at 100 measurements across all six roles. Increasing the count to 150 further reduces the widths to
a range of 0.16–0.19 but requires 50 additional measurements. Balancing stability and collection
cost, we use 100 samples as a practical default for the main experiments. REPA estimates error
propagation across all ten domains, with reported Spearman correlations ranging from 0.50 to 0.93
and MAE values from 0.02 to 0.49 (Fig. 7). The mean rank correlation of 0.81 indicates overall
agreement with measured propagation rankings, while MAE shows that accurate ordering does not
ensure accurate magnitudes. Domains with higher direct-QA EM tend to have lower prediction
error, with Pearson r=−0.55. Taken together, the experiments support REPA as an effective
framework for predicting system-level error propagation from local agent responses and guiding
targeted optimization of MAS.
5 Conclusion
We propose REPA, a structural model that composes measured agent-level error responses to predict
system-level propagation. Experiments across models, workflows, and settings support its ability to
capture relative propagation strength, while controlled recovery studies illustrate its potential to
guide targeted MAS optimization. REPA’s strength lies in connecting local behavior with system
susceptibility through explicit, interpretable structural composition. It provides the community with
a framework for measuring, predicting, and investigating error propagation, establishing a foundation
for future research into the reliability and design of multi-agent systems.
AI Use Statement
We used generative AI tools to assist with idea implementation, literature search, and manuscript
drafting. We did not use generative AI to draft all sections of the paper. AI assistance was also
used in parts of benchmark construction and perturbation generation, and LLM judges were used
for automated evaluation, as detailed in the experimental sections and appendices. We reviewed all
AI-assisted work and checked AI-generated research ideas for potential plagiarism through a manual
literature survey. AI-generated code was verified and tested by the authors, and all manuscript text
11

was reviewed and finalized by two authors. We take full responsibility for the final content of this
work, including all text, claims, and artifacts produced with AI assistance.
References
Anthropic. Introducing Claude Opus 4.8. Official model announcement, May 2026. URL https:
//www.anthropic.com/news/claude-opus-4-8 . Published May 28, 2026. Accessed September
18, 2026.
Akari Asai, Zeqiu Wu, Yizhong Wang, Avirup Sil, and Hannaneh Hajishirzi. Self-RAG: Learning to
retrieve, generate, and critique through self-reflection. InThe Twelfth International Conference
on Learning Representations, 2024. URL https://proceedings.iclr.cc/paper_files/paper/
2024/hash/25f7be9694d7b32d5cc670927b8091e1-Abstract-Conference.html.
Daniel Atherton, Reva Schwartz, Peter C. Fontana, and Patrick Hall. The language of trustworthy AI:
An in-depth glossary of terms. NIST Artificial Intelligence 100-3, National Institute of Standards
and Technology, 2023. URLhttps://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-3.pdf.
Eugene Berger, George L. Israel, Charlotte Miller, Brian Parkinson, Andrew Reeves, and Nadejda
Williams.World History: Cultures, States, and Societies to 1500. University of North Georgia Press,
2016. ISBN 9781940771106. URLhttps://oer.galileo.usg.edu/history-textbooks/2/.
Jaime Carbonell and Jade Goldstein. The use of MMR, diversity-based reranking for reordering
documents and producing summaries. InProceedings of the 21st Annual International ACM
SIGIR Conference on Research and Development in Information Retrieval, pages 335–336. ACM,
1998. doi: 10.1145/290941.291025. URLhttps://doi.org/10.1145/290941.291025.
Tanai Cardona, Shengxi Shao, and Peter J. Nixon. Enhancing photosynthesis in plants: The
light reactions.Essays in Biochemistry, 62(1):85–94, 2018. doi: 10.1042/EBC20170015. URL
https://pmc.ncbi.nlm.nih.gov/articles/PMC5897789/.
Mert Cemri, Melissa Z. Pan, Shuyi Yang, Lakshya A. Agrawal, Bhavya Chopra, Rishabh Tiwari,
Kurt Keutzer, Aditya Parameswaran, Dan Klein, Kannan Ramchandran, Matei A. Zaharia,
Joseph E. Gonzalez, and Ion Stoica. Why do multi-agent LLM systems fail? InAdvances in
Neural Information Processing Systems, volume 38. Curran Associates, Inc., 2025. doi: 10.52202/0
85713-4082. URL https://proceedings.neurips.cc/paper_files/paper/2025/hash/b1041
e52d3be19f0a9bc491657488e4a-Abstract-Datasets_and_Benchmarks_Track.html . Datasets
and Benchmarks Track.
DeepSeek-AI. DeepSeek-V4: Towards highly efficient million-token context intelligence, 2026. URL
https://arxiv.org/abs/2606.19348.
Cornelius Emde, Anmol Goel, Sangdoo Yun, Seong Joon Oh, and Martin Gubri. Lost in communi-
cation: Uncertainty propagation in multi-agent systems. InICML 2026 Workshop on Statistical
Frameworks for Uncertainty in Agentic Systems, 2026a. URL https://gubri.eu/publication/l
ost_in_communication/. Non-archival workshop paper.
Cornelius Emde, Alexander Rubinstein, Anmol Goel, Ahmed Heakl, Sangdoo Yun, Seong Joon Oh,
and Martin Gubri. MASEval: Extending multi-agent evaluation from models to systems. In
Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume
12

3: System Demonstrations), pages 345–356. Association for Computational Linguistics, 2026b. doi:
10.18653/v1/2026.acl-demo.34. URLhttps://aclanthology.org/2026.acl-demo.34/.
Xanh Ho, Anh-Khoa Duong Nguyen, Saku Sugawara, and Akiko Aizawa. Constructing a multi-
hop QA dataset for comprehensive evaluation of reasoning steps. InProceedings of the 28th
International Conference on Computational Linguistics, pages 6609–6625. International Committee
on Computational Linguistics, 2020. doi: 10.18653/v1/2020.coling-main.580. URL https:
//aclanthology.org/2020.coling-main.580/.
Arthur E. Hoerl and Robert W. Kennard. Ridge regression: Biased estimation for nonorthogonal
problems.Technometrics, 12(1):55–67, 1970. doi: 10.1080/00401706.1970.10488634. URL
https://doi.org/10.1080/00401706.1970.10488634.
Sirui Hong, Mingchen Zhuge, Jonathan Chen, Xiawu Zheng, Yuheng Cheng, Ceyao Zhang, Jinlin
Wang, Zili Wang, Steven Ka Shing Yau, Zijuan Lin, Liyang Zhou, Chenyu Ran, Lingfeng
Xiao, Chenglin Wu, and Jürgen Schmidhuber. MetaGPT: Meta programming for a multi-agent
collaborative framework. InThe Twelfth International Conference on Learning Representations,
2024. URL https://proceedings.iclr.cc/paper_files/paper/2024/hash/6507b115562bb0
a305f1958ccc87355a-Abstract-Conference.html.
Roger A. Horn and Charles R. Johnson.Matrix Analysis. Cambridge University Press, second edition,
2013. doi: 10.1017/CBO9781139020411. URLhttps://doi.org/10.1017/CBO9781139020411.
Jen-Tse Huang, Jiaxu Zhou, Tailin Jin, Xuhui Zhou, Zixi Chen, Wenxuan Wang, Youliang Yuan,
Michael Lyu, and Maarten Sap. On the resilience of LLM-based multi-agent collaboration
with faulty agents. InProceedings of the 42nd International Conference on Machine Learning,
volume 267 ofProceedings of Machine Learning Research, pages 26202–26226. PMLR, 2025. URL
https://proceedings.mlr.press/v267/huang25ay.html.
Saeid Jamshidi. Collective hallucination in multi-agent LLMs: Modeling and defense, 2026. URL
https://arxiv.org/abs/2606.07941v2. Preprint, version 2, 18 August 2026.
Saeid Jamshidi, Arghavan Moradi Dakhel, Kawser Wazed Nafi, and Foutse Khomh. Hallucination
cascade: Analyzing error propagation in multi-agent LLM systems, 2026. URL https://arxiv.
org/abs/2606.07937v1. Preprint, version 1.
Jin Jia, Zhiling Deng, Zhuangbin Chen, Yingqi Wang, and Zibin Zheng. MAS-FIRE: Fault injection
and reliability evaluation for LLM-based multi-agent systems, 2026. URL https://arxiv.org/
abs/2602.19843.
Matthew P. Johnson. Photosynthesis.Essays in Biochemistry, 60(3):255–273, 2016. doi: 10.1042/
EBC20160016. URLhttps://pmc.ncbi.nlm.nih.gov/articles/PMC5264509/.
R. E. Kalman. A new approach to linear filtering and prediction problems.Journal of Basic
Engineering, 82(1):35–45, 1960. doi: 10.1115/1.3662552. URL https://doi.org/10.1115/1.36
62552.
Hassan K. Khalil.Nonlinear Systems. Prentice Hall, 3 edition, 2002. ISBN 0-13-067389-7. URL
https://www.pearson.com/en-ca/subject-catalog/p/nonlinear-systems/P200000003306
/9780130675309.
13

Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal,
Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, Sebastian Riedel, and Douwe
Kiela. Retrieval-augmented generation for knowledge-intensive NLP tasks. InAdvances in Neural
Information Processing Systems, volume 33, pages 9459–9474. Curran Associates, Inc., 2020. URL
https://proceedings.neurips.cc/paper_files/paper/2020/hash/6b493230205f780e1bc26
945df7481e5-Abstract.html.
Guohao Li, Hasan Abed Al Kader Hammoud, Hani Itani, Dmitrii Khizbullin, and Bernard Ghanem.
CAMEL:Communicativeagentsfor“mind” explorationoflargelanguagemodelsociety. InAdvances
in Neural Information Processing Systems, volume 36, 2023. URL https://proceedings.neurip
s.cc/paper/2023/hash/a3621ee907def47c1b952ade25c67698-Abstract-Conference.html.
L. I. Lin. A concordance correlation coefficient to evaluate reproducibility.Biometrics, 45(1):255–268,
1989. doi: 10.2307/2532051. URLhttps://pubmed.ncbi.nlm.nih.gov/2720055/.
Yiren Liu, Yun Huang, and Shunan Guo. Mosaic: A multi-level framework for observing and
evaluating performance of multi-agent systems. InProceedings of the Extended Abstracts of
the 2026 CHI Conference on Human Factors in Computing Systems, CHI EA ’26, pages 1–9.
Association for Computing Machinery, 2026. doi: 10.1145/3772363.3798830. URL https:
//doi.org/10.1145/3772363.3798830.
Zewen Liu. Contagion networks: Evaluator preference propagation in multi-agent LLM systems,
2026. URLhttps://arxiv.org/abs/2606.20493v2. Preprint, version 2, 26 June 2026.
Aman Madaan, Niket Tandon, Prakhar Gupta, Skyler Hallinan, Luyu Gao, Sarah Wiegreffe, Uri
Alon, Nouha Dziri, Shrimai Prabhumoye, Yiming Yang, Shashank Gupta, Bodhisattwa Prasad
Majumder, Katherine Hermann, Sean Welleck, Amir Yazdanbakhsh, and Peter Clark. Self-refine:
Iterative refinement with self-feedback. InAdvances in Neural Information Processing Systems,
volume 36, pages 46534–46594. Curran Associates, Inc., 2023. doi: 10.52202/075280-2019. URL
https://proceedings.neurips.cc/paper_files/paper/2023/hash/91edff07232fb1b55a505
a9e9f6c0ff3-Abstract-Conference.html.
National Human Genome Research Institute. Deoxyribonucleic acid (DNA) fact sheet. National
Institutes of Health, 2020. URL https://www.genome.gov/about-genomics/fact-sheets/Deox
yribonucleic-Acid-Fact-Sheet. Updated August 24, 2020.
Ruiwu Niu, Xincheng Shu, and Ying Zhao. Reliability–contagion feasibility in LLM multi-agent
networks, 2026. URL https://arxiv.org/abs/2607.21912v1 . Preprint, version 1, 24 July 2026.
Jorge Nocedal and Stephen J. Wright.Numerical Optimization. Springer, 2 edition, 2006. doi:
10.1007/978-0-387-40065-5. URLhttps://doi.org/10.1007/978-0-387-40065-5.
OpenAI. GPT-5.6: Frontier intelligence that scales with your ambition. Official model announcement,
July 2026. URL https://openai.com/index/gpt-5-6/ . Published July 9, 2026. Accessed
September 18, 2026.
Yu Pan, Wenlong Yu, Tiejun Wu, Xiaohu Ye, Qiannan Si, Guangquan Xu, and Bin Wu. SFCoT:
Safer chain-of-thought via active safety evaluation and calibration. InICASSP 2026 - 2026
IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pages
19837–19841. IEEE, 2026. doi: 10.1109/ICASSP55912.2026.11463331. URL https://doi.org/10
.1109/ICASSP55912.2026.11463331.
14

Qwen Team. Qwen2.5-14B-Instruct: Official model card, 2024. URL https://huggingface.co/Q
wen/Qwen2.5-14B-Instruct.
Qwen Team. Qwen3.5-9B: Official model card, 2026a. URL https://huggingface.co/Qwen/Qwen3.
5-9B.
Qwen Team. Qwen3.5-122B-A10B: Official model card, 2026b. URL https://huggingface.co/Qwe
n/Qwen3.5-122B-A10B.
Francis Reddy. What are black holes? NASA, 2020. URL https://www.nasa.gov/universe/what
-are-black-holes/. Published September 8, 2020; updated July 26, 2023.
Stephen E. Robertson and Hugo Zaragoza. The probabilistic relevance framework: BM25 and beyond.
Foundations and Trends in Information Retrieval, 3(4):333–389, 2009. doi: 10.1561/1500000019.
URLhttps://doi.org/10.1561/1500000019.
XuShen, YixinLiu, YiweiDai, YiliWang, RuiMiao, YueTan, ShiruiPan, andXinWang. Understand-
ing the information propagation effects of communication topologies in LLM-based multi-agent sys-
tems. InProceedings of the 2025 Conference on Empirical Methods in Natural Language Processing,
pages 12347–12361, Suzhou, China, November 2025. Association for Computational Linguistics. doi:
10.18653/v1/2025.emnlp-main.623. URLhttps://aclanthology.org/2025.emnlp-main.623/.
Xu Shen, Qi Zhang, Song Wang, Zhen Tan, Xinyu Zhao, Laura Yao, Vaishnav Tadiparthi, Hos-
sein Nourkhiz Mahjoub, Ehsan Moradi Pari, Kwonjoon Lee, and Tianlong Chen. Metacog-
nitive self-correction for multi-agent system via prototype-guided next-execution reconstruc-
tion. InFindings of the Association for Computational Linguistics: ACL 2026, pages 23320–
23337, San Diego, California, USA, 2026. Association for Computational Linguistics. URL
https://aclanthology.org/2026.findings-acl.1168.pdf.
Noah Shinn, Federico Cassano, Ashwin Gopinath, Karthik Narasimhan, and Shunyu Yao. Reflexion:
Language agents with verbal reinforcement learning. InAdvances in Neural Information Processing
Systems, volume 36, pages 8634–8652. Curran Associates, Inc., 2023. doi: 10.52202/075280-0377.
URL https://proceedings.neurips.cc/paper_files/paper/2023/hash/1b44b878bb782e695
4cd888628510e90-Abstract-Conference.html.
Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot, and Ashish Sabharwal. MuSiQue: Multihop
questions via single-hop question composition.Transactions of the Association for Computational
Linguistics, 10:539–554, 2022. doi: 10.1162/tacl_a_00475. URL https://aclanthology.org/2
022.tacl-1.31/.
Qingyun Wu, Gagan Bansal, Jieyu Zhang, Yiran Wu, Beibin Li, Erkang Zhu, Li Jiang, Xiaoyun
Zhang, Shaokun Zhang, Jiale Liu, Ahmed Hassan Awadallah, Ryen W. White, Doug Burger, and
Chi Wang. AutoGen: Enabling next-gen LLM applications via multi-agent conversation, 2023.
URLhttps://arxiv.org/abs/2308.08155.
Dylan Yaga, Peter Mell, Nik Roby, and Karen Scarfone. Blockchain technology overview. NIST
Interagency Report 8202, National Institute of Standards and Technology, 2018. URL https:
//csrc.nist.gov/pubs/ir/8202/final.
Zhilin Yang, Peng Qi, Saizheng Zhang, Yoshua Bengio, William Cohen, Ruslan Salakhutdinov,
and Christopher D. Manning. HotpotQA: A dataset for diverse, explainable multi-hop question
answering. InProceedings of the 2018 Conference on Empirical Methods in Natural Language
15

Processing, pages 2369–2380. Association for Computational Linguistics, 2018. doi: 10.18653/v1/
D18-1259. URLhttps://aclanthology.org/D18-1259/.
Miao Yu, Shilong Wang, Guibin Zhang, Junyuan Mao, Chenlong Yin, Qijiong Liu, Kun Wang,
Qingsong Wen, and Yang Wang. NetSafe: Exploring the topological safety of multi-agent system.
InFindings of the Association for Computational Linguistics: ACL 2025, pages 2905–2938.
Association for Computational Linguistics, 2025. doi: 10.18653/v1/2025.findings-acl.150. URL
https://aclanthology.org/2025.findings-acl.150/.
Z.ai. GLM-5.2. Hugging Face model card, 2026. URL https://huggingface.co/zai-org/GLM-5.2 .
MIT license. Accessed September 18, 2026.
Aston Zhang, Zachary C. Lipton, Mu Li, and Alexander J. Smola.Dive into Deep Learning.
Cambridge University Press, 2023. URLhttps://d2l.ai/.
Shaokun Zhang, Ming Yin, Jieyu Zhang, Jiale Liu, Zhiguang Han, Jingyang Zhang, Beibin Li, Chi
Wang, Huazheng Wang, Yiran Chen, and Qingyun Wu. Which agent causes task failures and
when? On automated failure attribution of LLM multi-agent systems. InProceedings of the 42nd
International Conference on Machine Learning, volume 267 ofProceedings of Machine Learning
Research, pages 76583–76599. PMLR, 2025. URL https://proceedings.mlr.press/v267/zha
ng25cq.html.
Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Siyuan Zhuang, Zhanghao Wu, Yonghao Zhuang,
Zi Lin, Zhuohan Li, Dacheng Li, Eric P. Xing, Hao Zhang, Joseph E. Gonzalez, and Ion Stoica.
Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. InAdvances in Neural Information
Processing Systems, volume 36, pages 46595–46623, 2023. doi: 10.52202/075280-2020. URL
https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef2
2505bf41832-Abstract-Datasets_and_Benchmarks.html.
Lifang Zhou and Shaohua Yao. Recent advances in therapeutic CRISPR-Cas9 genome editing:
Mechanisms and applications.Molecular Biomedicine, 4(1):10, 2023. doi: 10.1186/s43556-023-001
15-5. URLhttps://link.springer.com/article/10.1186/s43556-023-00115-5.
Zhilun Zhou, Zihan Liu, Jiahe Liu, Qingyu Shao, Yihan Wang, Kun Shao, Depeng Jin, and Fengli
Xu. ResMAS: Resilience optimization in LLM-based multi-agent systems. InProceedings of the
AAAI Conference on Artificial Intelligence, volume 40, pages 35176–35184. AAAI Press, 2026.
doi: 10.1609/aaai.v40i41.40824. URL https://ojs.aaai.org/index.php/AAAI/article/view
/40824.
16

A Estimation and Derivations
A.1 Notation and Measurement
Table S1 collects the dimensions used in the main manuscript. Hats distinguish predicted states
from observed states.
Table S1:Notation.
Symbol Dimension Meaning
N, LScalars Invocation count and longest executed path length in edges
d, p, qScalars Local, source and readout dimensions
z,fv p, h v Source discrepancy and assembly features
xin/out
v dObserved local discrepancy
Av, Mvd×h v, d×dInput assembly and agent processing
B, P Nd×p, Nd×NdStacked source and parent-message maps
M, W Nd×NdBlock-diagonal processing andW=MP
S, T Nd×NdFinite propagation sum andT=SM
C, G q×Nd, q×pOutput selection andG=CTB
ϵin/outNdStacked local residuals
βin/outNdAssumed componentwise residual bounds
Ic, ZcSet, scalar Eligible question pairs and shared positive normalizer
A.2 Local Estimation and Prediction Algorithm
Source and assembly features.For the historical trace-composed predictor,
zic=xin
ic,vsrc(c),(9)
where vsrc(c)is the first invocation for common exposure and the designated receiving invocation for
localized exposure. Thusp=dfor this source definition. For ordered parentsu 1, . . . , u k, write
ficv= col 
mcom
v(c)zic, mloc
v(c)zic,xout
icu1, . . . ,xout
icuk
,
Av=
Acom
vAloc
vA[u1]
v···A[uk]
v
.(10)
The full template has hv= 2p+kdfeatures. The common mask is active only in a common-exposure
condition and where external information is directly supplied. The corresponding active source block
is
Bv(c) =mcom
v(c)Acom
v+mloc
v(c)Aloc
v.(11)
WritingR vu:=A[u]
vmakes the two contributions explicit:
Avficv=B v(c)zic+X
u∈pa(v)Rvuxout
icu.(12)
Avis the complete assembly map, Bv(c)is its active source contribution, and Rvuretains its parent-
message contribution. This is a block decomposition of the same fitted map, not an additional
edge-estimation stage.
17

Fitting.For each model–workflow–invocation, the record set Fvpools available fitting questions
and their registered carrier–placement records. The two supervised targets are the observed assembled
input and the observed node output, respectively:
xin
icv=A vficv+ϵin
icv,xout
icv=M vxin
icv+ϵout
icv.(13)
Equation 3 is solved separately for the two maps, using the same declared observer coordinates.
For a row-stacked design matrix X, targets Y, and row-action coefficientsΘ, the historical solver
minimizes the equivalent objectives
∥Y−XΘ∥2
F+λ∥Θ∥2
F=Y
0
−X√
λI
Θ2
F,Θ≥0.(14)
Minimizing either side gives the same augmented nonnegative least-squares problem, not an uncon-
strained fit followed by coefficient clipping. The discrepancy branch uses λ= 0.1, no intercept, and
no feature centering or standardization.
Implementation correspondence.In the archived implementation, the row-action field Bstores
thewholeinput-assembly map, and Gammastores the processing map. In the column convention here,
Av=BT
v, M v=GammaT
v.(15)
The global BinCTBcontains only source subblocks of Av. An exported output-level source map
already includes processing and is MB, not B; applying Magain would double-count that step.
The magnitude implementation clips negative predictions at zero. With nonnegative source features
and nonnegative fitted maps this is algebraically redundant.
Recursive prediction.The following steps define the complete forward predictor.
1.Fix the question partition, measurement definition, invocation order, source masks, endpoint
selector, and eligibility/normalization rules.
2.FitAvusing observed parent outputs and fit Mvusing observed local inputs, on fitting
questions only. Freeze the maps before evaluation.
3.For an evaluation pair, measure the registered sourcez. Traverse invocations in topological
order, form bfvusing this source and alreadypredictedparent outputs, and compute Avbfv
followed byM vAvbfv.
4.Read the completed output using C. Compare predictions with independently measured states
and aggregate using the shared eligible question set and score definition.
A.3 Finite-Execution Composition
Stacked construction.Define P∈RNd×Nd
+byPvu=Rvu=A[u]
vfor executed parents and zero
otherwise. Thus P= [Rvu]is the stacked parent-message operator, not a replacement that discards
those blocks. Set
B= col(B 1(c), . . . , B N(c)), M= diag(M 1, . . . , M N), W=MP.(16)
18

Both PandWare strictly block-lower-triangular in invocation order. For the zero-residual predictor,
bxin=Bz+P bxout,bxout=Mbxin=MBz+W bxout.(17)
A nonzero block of Wkrequires a directed path containing kexecuted edges. There are no paths
longer thanL, soWL+1= 0. WithS=PL
k=0Wk, multiplication gives
(I−W)S=S(I−W) =I−WL+1=I.(18)
Thus the unique recursive solution is bxout=SMB z. Applying Cand defining T=SMyields
by=CTBz.
Order and endpoint processing.For a path v0→v 1→ ··· →v k, its source-to-output
contribution is
MvkA[vk−1]
vk···M v1A[v0]
v1Mv0Bv0(c).(19)
Products follow execution from right to left and include terminal processing. Summing all admitted
paths requires no branch-independence assumption.
A.4 Residual Propagation and Score Accuracy
Stacking the observed local relations gives
xout=MBz+Wxout+η,η=Mϵin+ϵout.(20)
The residuals are defined usingobservedparent outputs and node inputs. Subtracting the predictor
with the same source and coefficients gives(I−W)(xout−bxout) =η. Equation 18 then implies
y−by=CSη=CS(Mϵin+ϵout).(21)
For nonnegativeC, S, M, the coordinatewise triangle inequality and valid local bounds yield
|y−by| ⪯CS(M|ϵin|+|ϵout|)⪯CS(Mβin+βout).(22)
The identity holds even for biased or dependent residuals. It isolates how unexplained local
changes accumulate; it does not assert that they are small. A node-output residual enters after that
node’s processing, whereas an input residual must first pass through its Mv. Zero measured source
discrepancy therefore implies zero prediction for the homogeneous model, but not necessarily zero
observed response.
Norm bound.Submultiplicativity also gives
∥y−by∥2≤ ∥CS∥ 2 
∥M∥ 2∥ϵin∥2+∥ϵout∥2
.(23)
This fixed-fit bound follows from standard matrix-norm inequalities (Horn and Johnson, 2013); it
excludes refitting uncertainty.
Condition scores and ordering.Suppose ∥yic−byic∥2≤bicon the same eligible pairs used in
Equation 7. The reverse triangle inequality gives
|sc−bsc| ≤1
ZcX
i∈Ic∥yic∥2− ∥byic∥2≤P
i∈Icbic
Zc=:β c.(24)
For two conditions on comparable scales and under the same normalization rule,
bsc−bsc′> βc+βc′=⇒s c≥bsc−βc>bsc′+βc′≥sc′.(25)
19

B Comparison with Related Methods
B.1 Methodological Attributes
To clarify how REPA relates to prior work, Table S2 summarizes seven methodological attributes of
the studies discussed in Section 2. It traces the steps from controlled perturbation and intermediate
measurement to system-level prediction and recovery.
Attribute definitions.Controlled perturbationspecifies changes to inputs, outputs, routing or
evaluator instructions.Graded signalsmeasure nonbinary output, message or node states, rather
than only averaging binary task correctness.Multi-error stateretains several semantically defined
error coordinates in one response state.Split local fitseparately estimates assembly and processing
from observations.Topology analysistreats structure, order or depth as a modeling or experimental
factor.Composed predictioncombines measured local relations and checks the resulting system
prediction.Recovery studyevaluates correction, defense or mitigation, without implying optimal
selection or uniformly positive benefit.
Table S2 shows that prior work studies controlled faults, graded intermediate signals, topology,
and mitigation in different combinations. REPA covers all seven attributes listed in Table S2. More
specifically, it represents four semantic error channels in one response state, fits input assembly and
agent processing separately, and composes these local measurements into a quantitative endpoint
prediction. The fitted responses also inform targeted recovery, linking prediction to optimization.
Table S2:Reported methodological attributes.A check marks a reported component under
the stated definitions. A blank does not imply an inherent limitation.
StudyControlled
perturb.Graded
signalsMulti-error
stateSplit
local fitTopology
analysisComposed
predictionRecovery
study
MAS-FIRE (Jia et al., 2026)✓ ✓ ✓
EIB-Learner (Shen et al., 2025)✓ ✓ ✓
Lost in Communication (Emde
et al., 2026a)✓
Hallucination Cascade (Jamshidi
et al., 2026)✓ ✓ ✓ ✓
Collective Hallucination (Jamshidi,
2026)✓ ✓ ✓ ✓
Contagion Networks (Liu, 2026)✓ ✓ ✓ ✓ ✓
ResMAS (Zhou et al., 2026)✓ ✓ ✓
MASC (Shen et al., 2026)✓ ✓ ✓ ✓
REPA✓ ✓ ✓ ✓ ✓ ✓ ✓
B.2 Comparison Scope and Advantages of REPA
Relation to prior work.Existing studies offer complementary perspectives on failure diagnosis,
propagation dynamics and recovery. Attribution and robustness studies characterize observed failures
and their consequences (Cemri et al., 2025; Zhang et al., 2025; Jia et al., 2026). Propagation models
examine uncertainty, preference transmission or hallucination dynamics (Emde et al., 2026a; Liu,
2026; Jamshidi et al., 2026; Jamshidi, 2026). REPA complements these perspectives by connecting
20

measured local responses to quantitative endpoint predictions across multiple error channels. SFCoT
evaluates and calibrates the safety of chain-of-thought reasoning (Pan et al., 2026).
Experimental comparison.We did not include these external methods as direct experimental
baselines because their targets, available observations or intervention procedures differ from ours.
Aligning them would require additional adaptation and, for learned pipelines such as ResMAS and
MASC, training (Zhou et al., 2026; Shen et al., 2026). These extensions are outside the present
experimental scope. Our prediction controls instead share eligible records and source measurements,
while restoration controls share the same one-node repair operation and allowance (Appendices C.3
and C.4). These comparisons isolate the contributions of response composition and intervention
selection.
Advantages of REPA.REPA’s central advantage is an explicit connection between local agent
behavior, system susceptibility and targeted intervention. It separately estimates assembly and
processing responses, then composes them across error channels and the executed workflow. The
residual analysis links local modeling errors to endpoint prediction error. Once the response maps
are fitted, forward prediction uses the paired source measurement and execution structure without
downstream test observations. Inverse diagnostics on paired traces guide prompt restoration, while
structural response estimates guide evidence placement. This connects interpretable prediction with
intervention selection while keeping task-model parameters and workflow structure fixed.
C Experimental Details
C.1 Data and Execution Settings
Benchmark construction.The seven knowledge settings use source-authored questions, with five
questionsperfactbundle. SourcescoverRomanhistory(Bergeretal.,2016), photosynthesis(Johnson,
2016; Cardona et al., 2018), DNA (National Human Genome Research Institute, 2020), black
holes (Reddy, 2020), CRISPR (Zhou and Yao, 2023), blockchain (Yaga et al., 2018) and machine
learning (Zhang et al., 2023; Atherton et al., 2023). The registered authoring pipeline uses GPT-5.6
and retains reference answers, aliases and source excerpts. Questions sharing a fact bundle stay in one
split. The native QA sources are HotpotQA distractor validation, 2WikiMultiHopQA development
and MuSiQue-Ans v1.0 development (Yang et al., 2018; Ho et al., 2020; Trivedi et al., 2022). Adapters
preserve question text and context order.
The benchmark roster assigns 100 Development, 20 Validation and 30 Test questions per setting.
Gold answers and support labels are withheld from task agents. These construction counts describe
the benchmark roster, not a denominator automatically assigned to every subsequent analysis.
Runtime and single-agent controls.Table S3 defines the three single-call baselines. They are
not token-matched. Schematic prompts appear in Appendix D.1.
The architecture comparison registers temperature0 .7, top- p0.8, top- k20 and a 4,096-token
output limit. The local-composition runs use temperature zero and a 4,096-token limit. Qwen3.5
models use non-thinking mode. Q122 composition uses tensor parallelism of four, BF16 and a 32,768-
token context. Its recorded software versions are Python 3.11.15, PyTorch 2.11.0, Transformers
5.13.0 and vLLM 0.24.0. Fresh Q14 localization and Q122 clean RAG use a 1,024-token output limit
per invocation. Checkpoint, graph, prompt and judge differences mean cross-model results describe
configurations rather than an isolated parameter-count effect.
21

Table S3:Single-agent comparison methods.Each uses one invocation on the original question,
without external tools.
Method Instruction Visible output
Direct Answer concisely and check uncertainty. Answer, evidence and confidence.
Elaborate prompt Make a compact plan and check the evi-
dence before answering.Brief plan and check, followed by the an-
swer fields.
Internal roles Privately follow decomposition, claim pro-
posal, verification, reasoning, synthesis and
formatting.Final answer and an audit note. No sepa-
rate role transcript.
A private role checklist creates no separate agent trace. Direct answering generates a task answer.
Direct regression predicts an error vector.
Table S4:Deployment settings for local composition.Settings are study-specific.
Model Deployment record Generation
Q14 Four vLLM endpoints on a registered eight-V100
deployment.Temperature 0. Output limit 4,096.
Q9 Two RTX PRO 6000 Blackwell Server Edition
GPUs with TP4 and BF16. No quantization.Non-thinking mode. Temperature 0. Output
limit 4,096.
Q122 Four RTX PRO 6000 Blackwell Server Edition
GPUs with TP4 and BF16. No quantization.Non-thinking mode. Temperature 0. Output
limit 4,096.
C.2 Observer Agreement
The main audit compares signed changes on 200 paired HotpotQA instances. For question i, channel
k, evaluator mand prompt p∈ {A, B} , let s(a)
ikmpbe the grade. The paired change and equally
weighted joint reference are
dikmp=s(1)
ikmp−s(0)
ikmp,
¯dikm=1
2(dikmA +dikmB), djoint
ik=1
2(¯dik,GPT +¯dik,Claude ).(26)
Prompt A emphasizes evidence. Prompt B emphasizes role requirements and changed content.
For candidate and reference changes xi, yi, Lin’s concordance correlation coefficient is (Lin, 1989)
bρc=2sxy
s2x+s2y+ (¯x−¯y)2, s xy=1
nX
i(xi−¯x)(y i−¯y).(27)
Both variances also use nas the divisor. Numerical differences assume equally spaced rubric grades.
Agreement concerns paired severity changes under this audit.
C.3 Forward Prediction and Fault Localization
Prediction targets and estimators.All four main estimators use the same eligible records.
Scalar regression scales the source vector by one coefficient. Diagonal regression estimates one
per channel. Direct-matrix regression allows cross-channel terms. The fits use nonnegative ridge
regression with λ= 0.1. Let Fbe the fitting records for one execution configuration and let
22

zi,yi∈R4
+denote their source and endpoint vectors. The fit pools the registered error families and
placements within that configuration. Diagonal and direct-matrix regression solve
bHH= arg min
H∈HX
i∈F∥yi−Hz i∥2
2+ 0.1∥H∥2
F,by=bHHz,(28)
withHrestricted to nonnegative diagonal matrices or allowing all nonnegative4 ×4matrices,
respectively. The archived Scalar baseline fits responsemagnitudesrather than minimizing the
vector-valued objective.
bα=P
i∈F∥zi∥2∥yi∥2P
i∈F∥zi∥2
2+ 0.1,byscalar=bαz.(29)
Its coefficient minimizes the ridge-penalized squared error between endpoint norm and scaled source
norm. Diagonal regression gives each channel its own scale, and direct regression additionally permits
cross-channel terms.
Localization controls.The Q14 diagnostic uses new HotpotQA questions, excluding 1,721
historical IDs and normalized-text duplicates. The initial Generator is disabled. Its replacement
prompt requires an unavailable-answer placeholder. The node observer measures missing substantive
role content qv∈ {0,1}, independently of factual correctness. It sees the normal role interface,
question, input and output, but not fault labels or gold answers. We fit nonnegative parent weights
Winvusing six earlier development questions with disablement at each invocation, a ridge penalty of
0.1, and no intercept. Directly intervened receiver equations are omitted. Each receiver requires at
least six defined rows and full parent-input rank. This scalar inverse is distinct from the four-channel
forward predictor. Local, original REPA and gated REPA share the paired states. The healthy
probe additionally reruns each Disabled input with its Healthy prompt and scores the resulting
output. The placeholder control uses the known artificial fault text. These controls therefore have
extra calls or fault-signature information.
C.4 Targeted Recovery and Evidence Placement
One-node prompt restoration.Each evaluation question receives a single-internal, double-
internal or endpoint fault. All one-node restoration candidates are complete reruns acquired before
answer judging. Each policy can restore at most one original Healthy role prompt. Other disabled
prompts remain unchanged. Random, fixed-endpoint and local-difference selection use the same
restoration allowance.
Gated REPA selects the largest gated inverse residual above0 .5, using a paired Healthy trace
and frozen node judgments. The fault map is withheld from selection. All inverse fits qualify in
this study. The registered no-action rule retains the faulty result when a fit or required state is
unavailable. Node selection is fixed before final-answer evaluation.
Disabled makes no intervention. Random spends the same one-node restoration allowance at
its registered random location. Endpoint restores the final node. Local selects from observed local
change without adjusting for propagated parent effects. REPA uses the inverse residual. These rules
separate spending one repair opportunity from selecting where to spend it. All policies restore the
same resource, one original Healthy prompt, without using final-answer correctness for selection.
Offline acquisition of all candidate reruns is separate from one selected deployment. A double fault
can remain partly active, whereas endpoint faults directly match the fixed-endpoint policy.
23

Evidence and site selection.Question-based retrieval uses a frozen HotpotQA corpus derived
from task-provided documents. BM25 relevance and MMR diversification (Robertson and Zaragoza,
2009; Carbonell and Goldstein, 1998) produce question-specific evidence packets without using
gold answers. The clean placement studies reuse the same packet across strategies and retain the
full workflow. The same retrieved packet is withheld in None, supplied to root agents in Entry,
repeated at every invocation in Global, and delivered to one invocation selected before evaluation
in REPA-RAG. Every strategy retains the complete workflow. Sites are frozen before test-answer
judging. Global delivers more evidence copies than REPA-RAG. Their comparison measures the
trade-off between accuracy and cost, rather than selection at equal budgets. Entry may include
several roots.
C.5 Measurement-Count Sensitivity
The diagnostic uses 200 Q14 HotpotQA inputs with three moderate perturbations each. It computes
a sentence-overlap distance
d(a, b) = 1−|F(a)∩F(b)|
|F(a)∪F(b)|, ℓ vj=dout,vj
din,vj.(30)
Fsplits text at sentence punctuation or newlines and retains stripped strings longer than ten
characters. Distance is zero when both sets are empty. For each role and k= 5,10, . . . , 150, draw
krecords with replacement 2,000 times, using seed 42. Let ¯ℓ(b)
v(k)be the mean in draw b. The
normalized width plotted in Fig. 6 is
Rv(k) =Wv(k)
Wv(5), W v(k) =Q .975{¯ℓ(b)
v(k)} −Q .025{¯ℓ(b)
v(k)}.(31)
C.6 Cross-Domain Prediction and Direct QA
Q14 answers 100 questions per domain using the original question and provided evidence. Decoding
uses temperature zero, top- pone, and a maximum output length of 768 tokens. We normalize
predictions and reference answers by lowercasing, removing ASCII punctuation and English articles,
and standardizing whitespace. Exact match (EM) is the fraction of predictions that exactly match
their normalized references, with abstentions receiving a score of zero.
Across the ten domains, REPA achieves a macro-average Spearman correlation of 0.81 and an
MAE of 0.29. Eight domains achieve correlations of at least 0.82, indicating broadly consistent
ordering of propagation strength across the evaluated settings. Absolute prediction accuracy varies
more substantially. DNA achieves a correlation of 0.93 and an MAE of 0.02, whereas Photosynthesis
achieves a correlation of 0.82 but an MAE of 0.39. These results distinguish the ability to rank
propagation strength from the ability to estimate its magnitude accurately.
Direct-QA EM averages 0.24 across domains. Higher EM is associated with lower REPA MAE,
with a domain-level Pearson correlation of −0.55. However, Roman Empire and DNA both have
EM of 0.25 while their MAEs are 0.32 and 0.02, respectively. MuSiQue has the lowest EM, at 0.10,
without the largest MAE. Direct-QA performance therefore provides relatively useful task context
but does not fully explain variation in propagation-prediction accuracy.
D Essential Prompt Templates
The templates below summarize the essential instructions. Bracketed fields represent supplied data.
Documents and messages are treated as evidence, not instructions.
24

D.1 Task Agent
Perform [role] for [question] using [upstream messages and evidence]. Preserve supported
information, state uncertainty and follow [output interface]. Do not claim unperformed retrieval
or verification.
The Direct baseline answers immediately. The Elaborate prompt baseline adds a plan and self-check.
The Internal roles baseline adds a private checklist within one invocation. MAS calls use their
assigned roles and parent messages.
D.2 Paired Error Measurement
The agreement audit grades each arm separately.
Using [question, role and references], grade [reference output] and [perturbed output] from 0
to 4 on [Fact, Hallu, ScFaith, TaskIrr] under [rubric and scoring direction]. Do not assume the
intervention succeeded. Return grades and supporting reasons.
Prompt A checks evidence first. Prompt B checks role requirements and changed content first.
Signed changes are computed from these grades.
The legacy forward observer instead scores discrepancy directly.
Compare [reference and perturbed inputs/outputs] using [role and references]. Score four-channel
severity and input/output discrepancies in[0 ,1]. Different false content can have equal severity
but nonzero discrepancy. Give concise reasons.
Its historical packet included nominal injection metadata with instructions to ignore it as evidence.
This protocol was not fully label-blind and differs from the agreement audit.
D.3 Injection and Answer Correctness
The injector edits content before the executor applies the assigned placement.
Introduce [error family] into [target text] with a minimal fluent edit. Preserve unrelated content.
For factual errors, change a concrete entity, relation, date or quantity. Return the edit and its
description.
A separate judge evaluates the final answer. Task agents do not receive the gold answer.
Compare [complete output] with [question, reference answer and supporting material]. Accept
equivalent answers that satisfy every requested part. Ignore quoted answers that the output
rejects. Score abstention as incorrect. Mark indeterminate only when the reference prevents
judgment. Give a concise reason.
D.4 Disablement and Localization
Disable [role]’s task-processing function for this invocation. Provide no task-specific solution.
Emit only [role-compatible unavailable placeholder].
Healthy uses the original prompt, Style changes only presentation, and restoration reinstates Healthy.
The node observer does not receive the active fault prompt, fault labels, or gold answers.
Given [question, normal role interface, input and output], judge whether a substantive role
product is present. Placeholders and generic refusals lack content. Incorrect but substantive
products count as present. Return present, missing or indeterminate with a reason.
25

D.5 Evidence Delivery
Use [frozen packet] as optional evidence for your assigned role. Preserve current claims unless
relevant evidence supports correction. Do not invent missing links or change the output interface.
Placement strategies share this packet and wrapper. REPA-RAG changes delivery position while
retaining task prompts and workflow, without receiving correctness feedback.
E Limitations and Future Directions
Our evaluation covers three Qwen checkpoints and six workflows, leaving generalization to other
model families and dynamically changing execution structures open. Future work could extend
the evaluation to heterogeneous agents and adaptive, tool-using workflows under shared tasks
and evaluation protocols. Such comparisons would help distinguish model-dependent responses
from recurring structural effects and clarify whether REPA retains its predictive accuracy as agent
capabilities and interaction patterns change.
ErrPropBench-10 covers a bounded set of knowledge and reasoning domains, leaving broader
domain variation to be explored. Adding domains and controlled experimental settings could
reveal further propagation patterns and examine how they relate to foundation-model capabilities,
pretraining characteristics and MAS configurations, providing a broader basis for understanding
when local responses yield reliable system-level predictions.
26