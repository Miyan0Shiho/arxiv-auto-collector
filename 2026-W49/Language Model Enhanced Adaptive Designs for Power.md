# Language Model Enhanced Adaptive Designs for Power and Participant Welfare

**Authors**: Yanping Li, Waverly Wei, Xinrui Ruan, Xinwei Ma, Xiudi Li, Jingshen Wang

**Published**: 2026-12-03 02:15:25

**PDF URL**: [https://arxiv.org/pdf/2612.04836v1](https://arxiv.org/pdf/2612.04836v1)

## Abstract
Rich baseline information offers opportunities to improve statistical power and participant welfare in adaptive clinical trials, but realizing these gains with limited trial data while preserving valid inference remains challenging. We propose Language model Enhanced Adaptive designs for Power and participant welfare (LEAP), which combines arm-specific large language model (LLM) predictions with regression adjustment and covariate-adjusted response-adaptive randomization. LEAP tailors these predictions to the trial population through few-shot in-context learning or retrieval-augmented generation, combining pretrained knowledge with examples from earlier trial participants. Reusing adaptively collected trial records, however, creates dependence between LLM prediction, allocation, and estimation, which participant-specific retrieval further complicates. Through a U-statistic-like representation of averaged predictions, we establish adjustment stability, allocation convergence, asymptotic normality of the treatment effect estimators, and consistent variance estimation under regularity conditions. We further characterize four layers of efficiency and welfare gains associated with LLM prediction, adaptive design, few-shot learning, and retrieval. In BRIGHTEN-calibrated simulations, LEAP with few-shot learning reduces the estimated variance by 26.41% under the statistical efficiency objective and the optimized unfavorable-outcome risk by 14.80% under the precision-constrained participant welfare objective, relative to the corresponding regression-adjusted benchmark. LEAP with RAG increases these reductions to 33.20% and 19.50%, respectively.

## Full Text


<!-- PDF content starts -->

Language Model Enhanced Adaptive Designs for Power and
Participant Welfare
Yanping Li1Waverly Wei2Xinrui Ruan1Xinwei Ma3Xiudi Li1∗Jingshen Wang1∗
1UC Berkeley2University of Southern California3UC San Diego
Abstract
Rich baseline information offers opportunities to improve statistical power and participant
welfare in adaptive clinical trials, but realizing these gains with limited trial data while preserv-
ing valid inference remains challenging. We propose L anguage model E nhanced A daptive designs
for P ower and participant welfare (LEAP), which combines arm-specific large language model
(LLM) predictions with regression adjustment and covariate-adjusted response-adaptive ran-
domization. LEAP tailors these predictions to the trial population through few-shot in-context
learning or retrieval-augmented generation, combining pretrained knowledge with examples from
earlier trial participants. Reusing adaptively collected trial records, however, creates dependence
between LLM prediction, allocation, and estimation, which participant-specific retrieval further
complicates. Through a U-statistic-like representation of averaged predictions, we establish
adjustment stability, allocation convergence, asymptotic normality of the treatment effect esti-
mators, and consistent variance estimation under regularity conditions. We further characterize
four layers of efficiency and welfare gains associated with LLM prediction, adaptive design,
few-shot learning, and retrieval. In BRIGHTEN-calibrated simulations, LEAP with few-shot
learning reduces the estimated variance by 26.41% under the statistical efficiency objective and
the optimized unfavorable-outcome risk by 14.80% under the precision-constrained participant
welfare objective, relative to the corresponding regression-adjusted benchmark. LEAP with
RAG increases these reductions to 33.20% and 19.50%, respectively.
Keywords: Large language models, Few-shot in-context learning, Retrieval-augmented genera-
tion, Covariate-adjusted response-adaptive randomization, Regression adjustment.
∗Xiudi Li and Jingshen Wang are co-corresponding authors.
Emails: xiudil@berkeley.edu, jingshenwang@berkeley.edu.
arXiv:2612.04836v1  [stat.ME]  3 Dec 2026

1 Introduction
1.1 Motivation
Modern clinical trials often collect rich baseline information during screening and enrollment to
assess participants’ eligibility and characterize their health status. This information includes med-
ical and family histories, previous treatments, laboratory results, and symptom assessments. In
response-adaptive designs, treatment allocation can be updated as participants enroll and outcomes
from earlier participants become available. Baseline information often guides these allocation de-
cisions and informs the final analysis of treatment effects. To illustrate the breadth of baseline
data collected in clinical trials, the phase 2 Rudi Kundini, Pamoja Kundini (RKPK) trial of cash
incentives and counseling to improve retention in HIV care in Tanzania [16] collected data from
692 participants through a 208-item baseline survey covering depression and anxiety scales, house-
hold assets, and clinic travel costs, as well as 18 medical record fields, including CD4 counts and
antiretroviral treatment history. Some trials also collect open-ended responses. For example, the
BRIGHTEN depression studies collected free-text responses about participants’ motivation for app
use alongside measures of depression, anxiety, and functional impairment [24].
A central statistical challenge is to use this rich baseline information to improve both adaptive
treatment allocation and treatment effect estimation while preserving valid inference when the
available trial data are limited. This is because even for structured data, the number of available
variables may be large relative to the trial sample size. Including too many variables in conventional
regression adjustment can lead to overfitting and unstable estimates [4, 5, 6, 17]. Unstructured data,
such as free-text responses and clinical notes, present an additional challenge because they must be
represented in a form suitable for statistical analysis [11, 27, 31, 38]. Depending on the approach,
the resulting representations may further increase the number of covariates.
Despite these challenges, effective use of rich baseline information could improve trial analysis
and design in at least two ways.First, as documented in the existing literature [30, 37], adjusting for
baseline characteristics that are prognostic of trial outcomes can improve the precision of treatment
effect estimates and increase statistical power.Second, clinical trials often enroll participants over
time, so outcomes from earlier participants may become available while new participants are still
being enrolled. Rich baseline information and accumulated outcomes can then jointly guide treat-
ment allocation as the trial progresses. For example, within a subgroup of participants, allocating
more participants to the treatment arm with greater outcome variability after adjusting for baseline
information can improve the precision of the treatment effect estimate and thereby increase power
[13, 39]. Alternatively, allocating more participants to the arm with a lower risk of unfavorable
outcomes can improve participant welfare. These approaches are examples of covariate-adjusted
response-adaptive randomization (CARA) [14].
Recent advances in large language models (LLMs) offer new ways to incorporate rich baseline
information into clinical trial analysis and design, even with limited sample sizes. LLMs can draw
on knowledge acquired during pretraining to supplement the information available from trial partic-
1

ipants. Their expanding context windows also allow them to combine structured and unstructured
baseline information with examples from earlier participants to generate flexible outcome predic-
tions. This opportunity is especially relevant to adaptive designs since early allocation decisions
must be made using data from a substantially smaller sample than will be available at the end of
the trial.
Realizing these benefits requires a statistical framework that accounts for both imperfect LLM
predictions and the adaptive reuse of trial data. Predictions built from earlier participants guide
later treatment assignments, creating dependence between prediction, allocation, and the data
used for final analysis. To address these challenges, we propose LEAP (L anguage model E nhanced
Adaptive designs for P ower and participant welfare). The framework makes three main contribu-
tions:
•LEAP customizes few-shot learning and retrieval-augmented generation (RAG) to make LLM
predictions more relevant to the trial population and each incoming participant. Although
pretrained LLMs contain broad knowledge, their predictions may not reflect the population,
treatment arms, or outcomes of the trial. Few-shot learning uses examples from earlier par-
ticipants in the same treatment arm and stratum to provide trial-specific information, and
RAG retrieves records of participants with similar baseline characteristics, along with relevant
external knowledge to tailor the context to the incoming participant. These strategies aim to
strengthen the prognostic value of LLM predictions with the limited trial data available.
•LEAP stabilizes noisy LLM predictions through averaging and uses their U-statistic-like struc-
ture to analyze dependence from shared few-shot and RAG examples. Both approaches incor-
porate examples from earlier trial participants, and the same examples may inform predictions
for different participants. To account for this dependence, we average predictions over repeat-
edly sampled sets of examples. The resulting U-statistic-like structure allows us to establish
stability of the prediction-based adjustment under suitable conditions. Averaging also reduces
variability from example selection and LLM generation.
•LEAP provides valid inference and performance guarantees despite potentially biased and de-
pendent LLM predictions. LEAP incorporates the customized LLM predictions as regression-
adjustment covariates and updates treatment allocation through covariate-adjusted response-
adaptive randomization (CARA). Under our regularity conditions, LLM-based adjustment is
asymptotically at least as efficient as adjustment using structured covariates alone under the
same treatment allocation. These precision gains can also expand the set of allocations that
meet a prespecified precision requirement, allowing lower unfavorable-outcome risk. To iden-
tify the sources of these gains, we decompose them into four layers associated with LLM
prediction, adaptive design, few-shot learning, and RAG.
We illustrate LEAP in simulations calibrated to the BRIGHTEN depression studies, using
synthetic participant profiles that combine structured baseline measurements and free-text infor-
mation. The study compares the few-shot and RAG implementations with regression adjustment
2

and zero-shot LLM predictions under the statistical efficiency and participant welfare objectives.
The results illustrate gains in estimation precision and reductions in unfavorable outcomes under
the respective objectives, while also showing the additional computational demands of retrieval.
The rest of the paper unfolds as follows. After reviewing related work in Section 1.2, we intro-
duce the LEAP framework in Section 2 and detail its implementation for two-arm trials in Section 3.
The extension to multiple treatment arms in Section 4 provides the setting for the theoretical anal-
ysis in Section 5, which establishes large-sample properties and characterizes efficiency and welfare
gains. We then examine finite-sample performance through the BRIGHTEN-calibrated simulations
in Section 6, before concluding with directions for future research in Section 7.
1.2 Related literature
The proposed LEAP framework extends the literature on covariate adjustment in randomized trials.
Recent methodological developments have advanced covariate adjustment along several directions.
These include generalized Oaxaca–Blinder estimators and calibration procedures that provide effi-
ciency guarantees for nonlinear adjustment [8, 12]. Methods incorporating high-dimensional covari-
ates have also been developed using regularization, machine learning, and data-adaptive covariate
selection [4, 17, 20, 32], while an alternative approach learns an outcome prediction model from
external data and adjusts for the resulting prediction score [28]. Another line of work extends
covariate adjustment methods to accommodate covariate-adaptive randomization [3, 37]. In con-
trast to these works, LEAP uses LLM outcome predictions constructed through few-shot in-context
learning or RAG not only to improve treatment effect estimation in the final analysis, but also to
adapt treatment allocation throughout the trial.
A related line of work uses LLMs and other foundation models to construct outcome predictions
from patient information. LLMs have been studied for clinical risk and outcome prediction using
structured and unstructured data [7, 15, 40], including few-shot prediction of individual treatment
response using randomized controlled trial data [2]. Foundation-model-generated outcome predic-
tions have also been incorporated into the analysis of randomized experiments to improve statistical
efficiency [9, 25]. By contrast, LEAP uses LLM predictions to update treatment allocation during
a CARA trial.
LEAP is also related to retrieval-augmented generation and retrieval-based in-context learn-
ing. External knowledge retrieval provides context beyond pretrained model knowledge [18], while
demonstration retrieval selects relevant examples using similarity measures or trained retrieval mod-
els [19, 26]. Related work also samples demonstrations from sets of similar examples [1]. LEAP
with RAG combines external knowledge with examples retrieved from accumulated trial data to
predict outcomes for incoming participants.
LEAP also builds on the literature on response-adaptive randomization and CARA designs
[13, 22, 34, 39]. More recent work incorporates machine-learning predictions or surrogate outcomes
into adaptive treatment allocation [10, 23, 29, 33]. A key distinction in LEAP is its use of accu-
mulated trial data as in-context examples, with retrieval further selecting external knowledge and
3

participant examples relevant to incoming participants. The resulting dependence between pre-
dictions, treatment allocation, and trial history creates new challenges for establishing theoretical
guarantees, which we address by developing the corresponding large-sample theory.
2 Overview and Key Components of LEAP
We introduce CARA and its challenges, followed by an overview of LEAP and its key components
for two-arm trials. Section 4 presents the extension to multiple arms.
2.1 CARA designs and opportunities for information borrowing
A classical CARA setup typically uses a small set of structured covariates, such as age and gender, to
guide treatment allocation. Consider a two-arm CARA trial withTstages,n tparticipants enrolled
at staget, and cumulative sample sizesN t=Pt
s=1ns, whereN T=N. Participant (i, t) has low-
dimensional structured covariatesX it∈Rpand belongs to a prespecified stratumZ it∈ {1, . . . , J}.
LetD it∈ {0,1}indicate treatment assignment andY it(d) denote the potential outcome under arm
d. Under the stable unit treatment value assumption (SUTVA),Y it=D itYit(1) + (1−D it)Yit(0).
The average treatment effect (ATE) is
τ=E[Y it(1)−Y it(0)] =JX
j=1pjτj,
wherep j=P(Z it=j) andτ j=E[Y it(1)−Y it(0)|Z it=j].
Treatment allocation is updated within each stratum using trial history to improve statistical
efficiency or participant welfare. The trial historyH t−1includes observed participant records,
stored predictions, and other algorithmic quantities from earlier stages. At staget, participants in
stratumjare randomized with a common treatment probabilitybe t,j=P(D it= 1|Z it=j,H t−1).
Following the optimization framework of Wei et al. [35], allocation updates optimize a prespecified
objective over rulese= (e 1, . . . , e J)⊤inEδ={e:δ≤e j≤1−δ, j= 1, . . . , J}, where 0< δ <1/2
keeps assignment probabilities for both arms bounded away from zero [21]. Here, the allocation
objective is either to minimize the asymptotic variance of the final ATE estimator or to minimize
unfavorable-outcome risk subject to a precision constraint.
In an era of increasingly rich patient data, a central challenge is how to extend the classical
CARA setup to make effective use of all available baseline information and an expanding trial
history while outcome evidence remains limited. Beyond the low-dimensional covariatesX it, trials
may collect additional structured measurements as well as unstructured records, such as clinical
notes and free-text responses. LetL itdenote this additional observed baseline information and
writeV it= (X it, Lit, Zit) for the full baseline profile. As the trial progresses, participant records
and outcomes accumulate under allocation rules updated from earlier data, providing a growing
source of information for subsequent allocation and final treatment effect estimation.
4

Extending classical CARA designs beyond a small set of structured covariates requires a way to
incorporate high-dimensional measurements and unstructured patient records with a limited patient
sample size. These data may improve treatment effect estimation and allocation, but their inclusion
alone does not ensure such gains. Fitting models with many variables can be unstable when few
outcomes have been observed, particularly early in a trial, while unstructured records require
suitable representations for statistical analysis. The challenge is to use rich baseline information
for outcome prediction without relying on a complex model fitted solely to limited trial data.
The dynamic nature of CARA and the emergence of LLMs create an opportunity to improve
how CARA borrows information across participants. Through in-context learning, LLMs can com-
bine pretrained knowledge and an incoming participant’s baseline profile with examples from the
growing trial history to construct arm-specific predictions. Within each stratum and treatment
arm, examples with baseline profiles similar to the incoming participant’s may provide more rel-
evant context for prediction. Retrieved external knowledge can further supplement this context.
The resulting predictions can enter regression adjustment for both treatment effect estimation and
subsequent CARA allocation updates.
However, borrowing information across participants for outcome prediction and allocation up-
dates in CARA creates further challenges for valid treatment effect estimation. Predictions depend
on earlier assignments and outcomes, then inform allocation updates that affect which arm-specific
outcomes become available for future predictions. Retrieval further makes example selection and
external context participant-specific, while demonstration sampling and LLM prediction add ran-
domness. LEAP adapts the construction and use of LLM predictions to address these challenges
in adaptive designs.
2.2 Key components of LEAP and how they address the challenges
Our proposed LEAP framework extends classical CARA beyond a small set of structured covariates
by using arm-specific LLM predictions in regression adjustment for allocation updates and ATE
estimation. The two key components are customized few-shot learning and customized retrieval-
augmented generation (RAG).
1.Customized few-shot learning with LEAP.We borrow information across participants
by using earlier trial examples to construct arm-specific predictions for incoming participants.
Eligible examples come from earlier participants in the same stratum who were assigned to
armdand whose outcomes have been observed. When at leastMparticipants are eligible,
we independently sampleBdemonstration setsS it,b(d) of the prespecified sizeM, uniformly
without replacement within each set. Each set is ordered uniformly at random and combined
with the incoming participant’s full baseline profile to generate a prediction without retrieved
external context. To reduce variability from demonstration sampling and LLM prediction,
we average the resulting predictions,
{Vit, d,H t−1}Sample− − − − − → {V it, d,S it,b(d)}
5

Serialization− − − − − − − − − − →
LLM predictioneYit,b(d)Resampling− − − − − − − →
AggregationeYit(d) =1
BBX
b=1eYit,b(d).(1)
2.Customized RAG with LEAP.RAG further tailors the prompt context to the incoming
participant through demonstration and external knowledge retrieval. We restrict the eligible
examples described above to participants whose baseline similarity toV itmeets a prespecified
threshold and use a fixed deterministic rule based onV itanddto retrieve external context
Kit(d;V it) from a fixed knowledge baseK. When at leastMparticipants remain eligible, we
independently sampleBdemonstration sets using the same sampling and ordering rules, then
generate and average their predictions,
{Vit, d,H t−1,K}Retrieve− − − − − →
Sample{Vit, d,S it,b(d;V it),Kit(d;V it)}
Serialization− − − − − − − − − − →
LLM predictioneYit,b(d)Resampling− − − − − − − →
AggregationeYit(d) =1
BBX
b=1eYit,b(d).(2)
Retrieval may improve outcome predictions by selecting relevant context but requires addi-
tional computation. Below, we suppress the explicit dependence of the demonstration sets
and retrieved context onV it.
How does LEAP use all available baseline information with limited trial data?Drawing on pre-
trained knowledge and trial examples, LLMs summarize each participant’s full baseline profile,
including high-dimensional measurements and unstructured records, in two arm-specific outcome
predictions. Together withX it, these predictions form a low-dimensional adjustment vector. This
construction allows rich baseline information to inform CARA allocation updates and ATE esti-
mation without fitting a high-dimensional outcome model solely to limited trial data.
How does LEAP borrow information across participants while preserving valid inference?Depen-
dence from borrowing information across participants is analyzed using the U-statistic-like structure
of aggregated predictions. Aggregation reduces variability from demonstration sampling and LLM
prediction. This structure helps us study how adaptively collected data and retrieval based on the
incoming participant’s baseline profile affect predictions. Under the regularity conditions in Sec-
tion 5, this analysis establishes adjustment stability and supports results on treatment allocation
and ATE estimation.
Figure 1 summarizes the workflow. Section 3 gives the stagewise implementation.
3 Stagewise Implementation of LEAP
Having introduced the main components of LEAP, we now describe its stagewise implementation
under two-arm CARA randomization. LEAP with either few-shot learning or RAG begins with an
initial exploration period, then uses accumulated trial data to construct predictions for incoming
participants and update treatment allocation rules.
6

Initial exploration
Zero-shot LLM predictions, equal allocationAdaptive updating
Repeated at each stageStatistical inference after the ﬁnal stage
Regression adjustment for treatment eﬀect estimation
Previous
trial history
Baseline
information
Assigned
trial arms
Observed
outcomes
Stored LLM
predictionsUpdated
trial history
Baseline
information
Assigned
trial arms
Observed
outcomes
Stored LLM
predictionsAdaptive treatment allocation
Regression adjustment
Structured covariates
Stored LLM predictionsDesign objective
Statistical eﬃciency
Participant welfareAllocation rule
…
…
Rich baseline information
Structured
covariatesAge GenderEducational
background
Unstructured
covariatesFree-text
responsesMedical
imagesClinical
notesIncoming
participants
…
…Treatment assignment
within each stratum
…
…
Arm12 K…Observed
outcomes
…
…
Customized retrieval-augmented generation
Demonstration retrieval
Eligible poolRandom samplingExternal knowledge retrieval
Knowledge baseContext
Customized few-shot learning
Demonstration sampling
Eligible poolRandom samplingNo external knowledge retrievalLLMorArm-speciﬁc LLM
outcome predictions
Arm 1Arm 2Arm K …
…
…Key components of LEAP (information borrowing across participants)Current stage
Next stageFigure 1: Overview of the LEAP workflow.
Initial exploration at stagest= 1, . . . , Tinit.Because few outcomes are available early in
the trial, some stratum–arm cells may contain too few observed participants to form the required
demonstration sets. We therefore begin with a short exploration period with pre-specified length
Tinit, and in the current two-arm design, use the prespecified allocation probabilitiesbe t,j= 1/2
during this period. During exploration, we obtain arm-specific zero-shot LLM predictions eYit(d)
withB= 1 andS it,1(d) =∅, including retrieved external context only for RAG. These predic-
tions are generated before randomization, stored, and used as adjustment variables in subsequent
analysis.
Adaptive updating at stagest=Tinit+ 1, . . . , T.At the beginning of staget, we construct
the eligible demonstration poolA it(d) fromH t−1. For participant (i, t) in stratumj=Z itand
target armd∈ {0,1}, the eligible pool for few-shot learning includes all earlier participants in
the same stratum and arm whose outcomes have been observed. Let sim(V, V it) denote the cosine
similarity between fixed embeddings of an earlier participant’s profileVand the incoming profile
Vit. RAG further restricts this pool to participants satisfying sim(V, V it)≥λ, where−1≤λ <1 is
prespecified. It also retrieves external context fromKbased on embedding similarity toV itusing
a prespecified rule. Thus, few-shot learning may be viewed as a special case of this construction
withλ=−1 and no external knowledge retrieval.
Both few-shot learning and RAG useMdemonstrations per prompt, whereMis prespecified.
When|A it(d)| ≥M, we construct eYit(d) usingBindependently sampled demonstration sets ac-
cording to Eqs. (1)–(2). Each set containsMparticipants sampled uniformly without replacement
7

fromA it(d), and its demonstrations are ordered according to an independent uniform random per-
mutation. If fewer thanMparticipants in the stratum–arm cell have observed outcomes, both
few-shot learning and RAG use their exploration zero-shot rules. Otherwise, if fewer thanMmeet
the similarity threshold, RAG uses theMmost similar participants with observed outcomes in that
cell for a single prediction.
Before treatment assignment, we form and store the LEAP adjustment vector
Wit=
X⊤
it,eYit(0),eYit(1)⊤
.(3)
EachW itremains fixed in all subsequent updates and in the final analysis. We fit a fully interacted
linear regression within each stratum using data through staget−1 and the previously stored
adjustment vectors,
Yis∼α j+τjDis+β⊤
jWis+γ⊤
jDis(Wis−¯Wt−1,j), Z is=j, s= 1, . . . , t−1.(4)
Here, ¯Wt−1,j is the sample mean of the stored adjustment vectors in stratumjthrough stage
t−1. Let (bα t−1,j,bτt−1,j,bβt−1,j,bγt−1,j) denote the estimated coefficients, and letbε isdenote the
corresponding residual. For armd, define the estimated within-arm residual variance as
bS2
t−1,j,d =Pt−1
s=1Pns
i=11(Zis=j, D is=d)bε2
isPt−1
s=1Pns
i=11(Zis=j, D is=d), d∈ {0,1}, j∈ {1, . . . , J}.(5)
These estimates are used to determine the stage-tallocation under either statistical efficiency or
participant welfare.
To describe the corresponding oracle rules and their implementation, we first introduce the pop-
ulation counterparts of the estimated adjustment quantities. LetW∗
itdenote the population-level
adjustment vector and let Σ W,jdenote its covariance matrix within stratumj. LetS2
j,dandγ∗
jde-
note the population residual variance and treatment–covariate interaction coefficient corresponding
to the probability limits of bS2
t−1,j,dandbγ t−1,j, respectively. These population quantities are defined
formally in Section 5.
Objective I. Statistical efficiency.Under the statistical efficiency objective, the allocation
minimizes the asymptotic variance of the final ATE estimator. The oracle allocation rule is defined
as
eI= arg min
e∈EδV(e).(6)
Here,V(e) denotes the asymptotic variance of√
N(bτ−τ) under allocatione, wherebτis the final
regression-adjusted ATE estimator. Under the stated regularity conditions, this variance takes the
8

form
V(e) =JX
j=1pj"
S2
j,1
ej+S2
j,0
1−e j+ (γ∗
j)⊤ΣW,jγ∗
j+ (τ j−τ)2#
.(7)
To implement Eq. (6), we construct the plug-in variance estimator bVt−1(e) using data through
staget−1. Specifically, we replacep j,S2
j,d,γ∗
j, ΣW,j,τj, andτwithbp t−1,j,bS2
t−1,j,d,bγt−1,j,bΣt−1,W,j ,
bτt−1,j, andbτ t−1=P
jbpt−1,jbτt−1,j, respectively. Here,bp t−1,j =N−1
t−1Pt−1
s=1Pns
i=11(Zis=j) is the
empirical stratum proportion, and bΣt−1,W,j is the within-stratum sample covariance matrix of the
stored adjustment vectors.
The stage-tallocation minimizes bVt−1(e) overE δ. Because the allocation-dependent part of
Eq. (7) is separable across strata, the solution is the stratum-specific Neyman allocation truncated
to the admissible interval,
beI
t,j= Π [δ,1−δ] bSt−1,j,1
bSt−1,j,1 +bSt−1,j,0!
, j= 1, . . . , J, Tinit< t≤T,(8)
where bSt−1,j,d =q
bS2
t−1,j,dand Π [δ,1−δ] (·) denotes truncation to [δ,1−δ].
Objective II. Participant welfare.Under the participant welfare objective, the alloca-
tion favors trial arms with lower risk of unfavorable outcomes while maintaining a prespecified
level of estimation precision. LetFdenote the set of unfavorable outcomes and defineµF
j,d=
P(Y it(d)∈ F |Z it=j) ford∈ {0,1}. The welfare-oriented oracle allocation rule solves
eII∈arg min
e∈EδJX
j=1pjh
ejµF
j,1+ (1−e j)µF
j,0i
subject toV(e)≤C.(9)
Here,Cis a prespecified upper bound on the asymptotic variance. To implement Eq. (9), we also
estimate the unfavorable-outcome risk in each stratum and arm,
bµF
t−1,j,d =Pt−1
s=1Pns
i=11(Zis=j, D is=d, Y is∈ F)Pt−1
s=1Pns
i=11(Zis=j, D is=d).(10)
Replacing the population quantities in Eq. (9) with their estimates based on data through stage
t−1 gives the stage-tallocation,
beII
t∈arg min
e∈EδJX
j=1bpt−1,jh
ejbµF
t−1,j,1 + (1−e j)bµF
t−1,j,0i
subject to bVt−1(e)≤C t−1,(11)
whereC t−1is the precision budget. If multiple minimizers exist, the procedure selects the welfare-
optimal allocation with the smallest estimated asymptotic variance, with any remaining ties resolved
by a prespecified deterministic rule. Finite-sample safeguards for unavailable plug-in quantities and,
under Objective II, an empty estimated feasible set are specified in the Supporting Materials.
9

Remark 1.Different choices of the adjustment vectorW ityield different covariate adjustment
procedures. The same allocation construction above applies to all these procedures, and we use the
superscriptP∈ {DM,REG,ZS,LEAP}to distinguish them. Specifically, theDMandREGprocedures
useW it=∅andW it=X it, respectively. TheZSprocedure augmentsX itwith two arm-specific
predictions from a fixed deterministic zero-shot rule without external knowledge.
For procedureP, we fit the counterpart of Eq.(4),
Yis∼α j+τjDis+β⊤
jWP
is+γ⊤
jDis(WP
is−¯WP
t−1,j),
within stratumjusing data through staget−1. LetbγP
t−1,j andbS2,P
t−1,j,ddenote the fitted interac-
tion coefficient and within-arm residual variance, respectively. LetWP,∗
itdenote the corresponding
population-level adjustment vector. We denote the probability limits ofbγP
t−1,j andbS2,P
t−1,j,dast→ ∞
byγP,∗
jandS2,P
j,d, respectively, and letΣP
W,jdenote the covariance matrix ofWP,∗
itwithin stratumj.
The asymptotic variance under procedurePand allocationeis
VP(e) =JX
j=1pj"
S2,P
j,1
ej+S2,P
j,0
1−e j+ (γP,∗
j)⊤ΣP
W,jγP,∗
j+ (τ j−τ)2#
.(12)
The corresponding oracle allocation rules are denoted byeP,IandeP,II, obtained by usingVP(e)in
Eqs.(6)and(9), respectively.
Replacing the unknown quantities with estimates from that procedure’s data through staget−1
givesbVP
t−1(e). This criterion is then used to determine the allocation under the chosen objective.
Remark 2.The precision budgetC t−1in Eq.(11)may be prespecified or chosen relative to
a benchmark estimator. For example, withREGas the benchmark, we may chooseC= (1 +
κ) min e∈EδVREG(e)for a prespecified toleranceκ >0, whereVREG(e)is the asymptotic variance
criterion for regression adjustment using only structured covariates. At staget, we useC t−1=
(1 +κ) min e∈EδbVREG
t−1(e).
Statistical inference after stageT.After stageT, we refit the fully interacted regression within
each stratum using all accrued data and the stored adjustment vectors,
Yit∼α j+τjDit+β⊤
jWit+γ⊤
jDit(Wit−¯WT,j), Z it=j,(13)
where ¯WT,jis the full-sample mean ofW itwithin stratumj. Letbτ j=bτT,jdenote the ordinary least
squares (OLS) coefficient onD itin Eq. (13). We estimate the overall treatment effect by weighting
these coefficients by the observed stratum proportions,
bτLEAP=JX
j=1bpjbτj,bp j=1
NTX
t=1ntX
i=11(Zit=j).(14)
10

A corresponding variance estimator is
dVar 
bτLEAP
=1
NJX
j=1bpj"bS2
T,j,1
bπT,j+bS2
T,j,0
1−bπ T,j+bγ⊤
T,jbΣT,W,jbγT,j+ (bτ T,j−bτLEAP)2#
,(15)
where bS2
T,j,d,bγT,j, andbτ T,jare obtained from the full-sample regression, bΣT,W,j is the within-
stratum sample covariance matrix of the stored adjustment vectors, andbπ T,j=PT
t=1Pnt
i=11(Zit=
j)Dit/PT
t=1Pnt
i=11(Zit=j) is the realized treatment proportion in stratumj.
We summarize the full workflow in Algorithm 1.
Algorithm 1LEAP for Two-Arm CARA Designs
Require:Stage sizes{n t}T
t=1, exploration lengthTinit, number of demonstrations per promptM,
number of demonstration setsB, choice of few-shot learning or RAG, design objective, and, for
RAG, similarity thresholdλand external knowledge baseK
1:Initial exploration.
2:fort= 1, . . . , Tinitdo
3:For each participant and arm, construct a zero-shot prediction without trial demonstrations,
using baseline information and, for RAG, retrieved external context.
4:Form and store the adjustment vector in Eq. (3).
5:Randomize participants withbe t,j=et,j= 1/2 and observe the stage-toutcomes.
6:end for
7:Adaptive stages.
8:fort=Tinit+ 1, . . . , Tdo
9:For each participant and arm, useV itandH t−1to construct eYit(d) using the chosen few-shot
learning or RAG construction and the sampling and fallback rules described above. External
knowledge is used only by RAG, including when it falls back to zero-shot prediction.
10:Form and store the adjustment vector in Eq. (3).
11:Determine the stage-tallocation fromH t−1under the chosen design objective.
12:Randomize participants using the stage-tallocation and observe the stage-toutcomes.
13:end for
14:Statistical inference after stageT.
15:ComputebτLEAPusing Eqs. (13)–(14) with the stored adjustment vectors, and estimate its vari-
ance using Eq. (15).
4 Extension to Multiple Treatment Arms
We now extend the proposed LEAP framework to trials with multiple treatment arms. For a
fixedK≥2, letD it∈ {1, . . . , K}andY it=Y it(Dit). Define the stratum-specific counterfactual
mean outcomesµ j,d=E[Y it(d)|Z it=j] and the overall counterfactual mean outcomesµ d=PJ
j=1pjµj,d. Writeµ= (µ 1, . . . , µ K)⊤. We consider a target estimand taking the formτ=ψ(µ)
for a continuously differentiable scalar functionψ, which includes pairwise ATEsµ d−µd′. We
11

define the following set of admissible allocation probabilities
Eδ,K=(
e= (e j,d)j,d:ej,d≥δ,KX
d=1ej,d= 1, j= 1, . . . , J)
,0< δ <1/K.
The stagewise procedure in Section 3 applies to LEAP, with equal allocation 1/Kduring explo-
ration. For both few-shot learning and RAG, LEAP constructs predictions separately for allK
arms and includes them alongsideX itinW it.
After the initialTinitstages of exploration, in stagetwitht > Tinit, we use data accrued
during stages 1 tot−1 to update the treatment allocation probabilities. Specifically, within each
stratumj, we fit the arm-specific regression
Yis∼α j,d+β⊤
j,d(Wis−¯Wt−1,j), Z is=j, D is=d, s= 1, . . . , t−1,(16)
where ¯Wt−1,j is the sample mean of the adjustment vectors in stratumjthrough staget−1, pooling
participants across treatment arms. ForK= 2, after relabeling the arms as 0 and 1, these fits
reparameterize Eq. (4): bβt−1,j,0 =bβt−1,jandbβt−1,j,1 =bβt−1,j+bγt−1,j, withbα t−1,j,1−bαt−1,j,0 =bτt−1,j.
The fitted interceptbα t−1,j,d provides the regression-adjusted estimate ofµ j,d, and the corresponding
within-arm residual variance bS2
t−1,j,dis defined analogously to Eq. (5). With the accrued stratum
proportionsbp t−1,j, we further definebµ t−1,d =PJ
j=1bpt−1,jbαt−1,j,d andbµt−1= (bµ t−1,1, . . . ,bµ t−1,K )⊤.
We first consider the allocation under the statistical efficiency objective. LetV(e) denote the
limiting covariance matrix of√
N(bµ−µ) under allocatione, given by
V(e) =JX
j=1pj"
diag 
S2
j,1
ej,1, . . . ,S2
j,K
ej,K!
+ (β∗
j)⊤ΣW,jβ∗
j+ (µ j−µ)(µ j−µ)⊤#
.(17)
Here,µ j= (µ j,1, . . . , µ j,K)⊤, andβ∗
jcollects the arm-specific population regression slopes as
columns. Forξ=∇ψ(µ), the limiting variance of√
N{ψ(bµ)−ψ(µ)}under allocationeis
V(e) =ξ⊤V(e)ξ. As in the two-arm setting, we estimateV(e) by replacing all unknown pop-
ulation quantities with their estimates based on data accrued prior to stagetand choose the
stage-tallocation to minimize the resulting plug-in variance estimator. This yields the following
allocation rule
beI
t∈arg min
e∈Eδ,KJX
j=1bpt−1,jKX
d=1bξ2
t−1,dbS2
t−1,j,d
ej,d,bξt−1=∇ψ( bµt−1),(18)
fort=Tinit+ 1, . . . , T. In the absence of the lower-bound constraintse j,d≥δand provided that
the denominator is positive, the optimization in Eq. (18) admits a closed-form solution
beI
t,j,d=|bξt−1,d|bSt−1,j,dPK
d′=1|bξt−1,d′|bSt−1,j,d′, d= 1, . . . , K.(19)
12

Therefore, if the candidate allocation in Eq. (19) falls inside the admissible set, it is also the solution
to the optimization problem in Eq. (18). Otherwise, we need to solve the constrained optimization
that minimizes the estimated variance over the admissible setE δ,K.
Treatment allocation under the participant welfare objective also extends similarly. Specifically,
the population welfare loss under allocationeis
LF(e) =JX
j=1pjKX
d=1ej,dµF
j,d,(20)
where we recall thatµF
j,d=P(Y it(d)∈ F |Z it=j) is the arm-specific unfavorable outcome rate
in stratumjand can be estimated by the naturalK-arm extension of Eq. (10). Using the corre-
sponding plug-in welfare and variance criteria based on the accrued data during stages 1 tot−1,
the stage-tallocation is obtained from
beII
t∈arg min
e∈Eδ,KbLF
t−1(e) subject to bVt−1(e)≤C t−1.(21)
As in the two-arm setting, the precision budgetC t−1may be prespecified or chosen relative to the
REGbenchmark with, for example,C t−1= (1 +κ) min e∈Eδ,KbVREG
t−1(e) andκ >0.
Statistical inference after stageT.After the trial ends, we refit the arm-specific regressions
using all accrued data. The final arm means arebµLEAP
d=bµ T,d=PJ
j=1bpjbαT,j,d, collected in bµLEAP,
and the final estimator isbτLEAP=ψ(bµLEAP). We collect the fitted coefficients from Eq. (16) across
all treatment arms within stratumjby defining bαT,j= (bα T,j,1, . . . ,bα T,j,K)⊤and letting bβT,jdenote
the matrix whosedth column is bβT,j,d. With realized within-stratum arm proportionsbπ T,j,dand
sample covariance bΣT,W,j of the adjustment vectors, the covariance estimator is
dVar bµLEAP
=1
NJX
j=1bpj"
diag bS2
T,j,1
bπT,j,1, . . . ,bS2
T,j,K
bπT,j,K!
+bβ⊤
T,jbΣT,W,jbβT,j
+ (bαT,j−bµLEAP)(bαT,j−bµLEAP)⊤#
.(22)
Consequently, the delta-method variance estimator forbτLEAPis
dVar(bτLEAP) =bξ⊤
TdVar(bµLEAP)bξT,bξT=∇ψ( bµLEAP).(23)
Note that, whenK= 2 andψ(µ) =µ 2−µ 1, this variance estimator reduces to Eq. (15) after
relabeling the treatment arms.
13

5 Theoretical Investigations
We study the multi-arm LEAP design under a fully adaptive asymptotic regime, whereT→ ∞
while the stage sizesn tremain uniformly bounded. The two-arm design is included as a special case.
We first state the assumptions used throughout the theoretical analysis. All proofs are provided in
the Supporting Materials.
Assumption 1(Regularity conditions).The number of strataJ, number of trial armsK, dimen-
sion of the structured covariatesp, and number of demonstrations per promptMare fixed, and the
prespecified stage sizes satisfy1≤n t≤¯n <∞. Conditional onH t−1,{(V it, Yit(1), . . . , Y it(K))}nt
i=1
are i.i.d. from a common population law, withE∥X it∥4<∞andmax 1≤d≤K E|Yit(d)|4<∞. For
every stratumj,P(Z it=j)>0andΣP
W,j≻0forP∈ {REG,ZS,LEAP}, with the condition imposed
on each LEAP implementation under consideration. Under Objective I, allocation consistency for
procedurePrequiresPK
d=1ξ2
dS2,P
j,d>0for everyj, whereξ dis thedth component ofξ. Under
Objective II with theREG-relative budget, allocation consistency requiresmin e∈Eδ,KVREG(e)>0.
Assumption 1 ensures well-defined population regression adjustments and nondegenerate allocation
objectives.
Assumption 2(Stagewise randomization).For everyt, j, d,be t,j,disH t−1-measurable,be t,j,d≥δ >
0, andPK
d=1bet,j,d= 1. Conditional onH t−1,{V it}nt
i=1, and{ eYit(d)} i,d, the assignments{D it}nt
i=1
are mutually independent and independent of{(Y it(1), . . . , Y it(K))}nt
i=1, with conditional assignment
probabilitiesbe t,Zit,dford= 1, . . . , K.
Assumption 2 requires allocation probabilities to be determined by the preceding trial history and
bounded away from zero, with independent randomization according to those probabilities.
For the next assumption, letVbe a generic random variable with the distributionP V. For
each armd, letO 1, . . . , O Mbe an i.i.d. sample drawn from the joint distributionP dof (V, Y(d)),
with (O 1, . . . , O M) independent ofV. Writeζ d(v;o 1, . . . , o M) for the numerical output obtained
by applying the fixed LLM prediction rule directly toPrompt(v, d,{o 1, . . . , o M},K(d;v)), including
external retrieval when used, prompt-order randomness, and numerical randomness.
Assumption 3(Demonstration selection and prediction regularity).
(a) For RAG with the fixed similarity rulesim(·,·), the thresholdλsatisfiesP{sim(V, v)≥λ|Z=j} ≥
pmin>0for every stratumjand almost everyv∼V|Z=j.
(b) GivenH t−1andK, the vectors(V it,{Yit(d)} d,{(S it,b(d),eYit,b(d))} b,d)are i.i.d. acrossi.
Moreover,{(S it,b(d),eYit,b(d))} b,d⊥ ⊥ {Y it(d)} d|Vit,Ht−1,K. For each(i, t, d), the replicate
pairs(S it,b(d),eYit,b(d))are i.i.d. acrossbgivenV it,Ht−1,K. Finally, eYit,b(d)⊥ ⊥ H t−1|
Vit,Kit(d),S it,b(d).
(c) For every armd,supi,tE|eYit(d)|4<∞andE|ζ d(V;O 1, . . . , O M)|4<∞, whereV∼P Vand
Oji.i.d.∼P dindependent ofV, and the expectation also includes the additional randomness in
LLM prediction.
14

(d)B→ ∞asN→ ∞, with no relative-rate restriction.
Assumption 3(a) ensures that, for each participant, a demonstration drawn from the same stra-
tum has a uniformly positive probability of satisfying the similarity criterion. Part (b) is readily
satisfied under independent enrollment by independently sampling demonstrations and generating
predictions using a fixed LLM rule based only on baseline information and the supplied prompt
context. Part (c) controls the fourth moments of stored predictions and single-prompt outputs.
Part (d) reduces variability from demonstration sampling and prediction randomness by increasing
the number of replications.
5.1 Large-sample properties of LEAP
We first establish stability of the adjustment vector, then convergence of the allocation rules and
valid treatment effect estimation under LEAP with either few-shot learning or RAG. For each arm
d, letf∗
d(Vit) denote the population mean prediction, defined by
f∗
d(v) =E[ζ d(v;O 1, . . . , O M)|Z Om=z,sim(V Om, v)≥λ, m= 1, . . . , M],
wherev= (x, ℓ, z) andO m= (V Om, YOm(d)), withV Om= (X Om, LOm, ZOm). For few-shot learning,
the similarity restriction is omitted and no external context is used. Intuitively,f∗
d(Vit) is the
average LLM prediction for a participant profileV itover repeated samples ofMdemonstrations
from an infinite pool of eligible participants in the corresponding stratum and arm. Givenf∗
d(Vit),
we define the corresponding population-level adjustment vector by
W∗
it=
X⊤
it, f∗
1(Vit), . . . , f∗
K(Vit)⊤
.(24)
Lemma 1(Stability of the LEAP adjustment).Under Assumptions 1–3, asN t→ ∞,
1
NttX
s=1nsX
i=1∥Wis−W∗
is∥2→p0.(25)
Lemma 1 shows that the average squared difference between the stored LEAP adjustment vectors in
Eq. (3) and their population counterparts converges to zero in probability. This stability supports
consistent estimation of the regression quantities used for adaptive allocation.
Under Objective I, the positive-sum condition in Assumption 1 guarantees a unique population
variance-minimizing allocation, denoted byeI. Under Objective II with theREG-relative preci-
sion budgetC, the population welfare problem may admit multiple minimizers. We denote the
corresponding optimizer set byM Cand useeII∈ M Cto denote a generic population-optimal
allocation.
Theorem 1(Consistency of the allocation rules).Under Assumptions 1–3, ast→ ∞,
∥beI
t+1−eI∥ → p0,andinf
eII∈MC∥beII
t+1−eII∥ → p0.
15

Theorem 1 establishes convergence of the estimated allocation rule to the unique population-optimal
allocation under Objective I for statistical efficiency, and convergence in distance to the population
optimizer set under Objective II for participant welfare.
Given the stability of the adjustment vector and convergence of the allocation rules, we now
study treatment effect estimation, whose limiting covariance depends on both the allocation prob-
abilities and the population regression of each arm’s outcome on the stable adjustment. Within
stratumj, let Σ W,j=Var(W∗
it|Zit=j) denote the covariance matrix of the stable LEAP adjust-
ment. For each armd, define the population projection slopeβ∗
j,dand residual varianceS2
j,d
β∗
j,d= Σ−1
W,jCov (W∗
it, Yit(d)|Z it=j), S2
j,d=Var
Yit(d)−(β∗
j,d)⊤W∗
it|Zit=j
.(26)
Under the two-arm codingd∈ {0,1}, these arm-specific slopes correspond toβ∗
j,0=β∗
jandβ∗
j,1=
β∗
j,0+γ∗
j, whereβ∗
jandγ∗
jare the probability limits of the baseline and interaction coefficient
estimates, respectively, in Eq. (4). For the multi-arm setting, letβ∗
jdenote the matrix whose
dth column isβ∗
j,d, and letµ j= (µ j,1, . . . , µ j,K)⊤. For a deterministic allocatione∈ E δ,K, the
covariance matrix defined in Eq. (17) is
V(e) =JX
j=1pj"
diag 
S2
j,1
ej,1, . . . ,S2
j,K
ej,K!
+ (β∗
j)⊤ΣW,jβ∗
j+ (µ j−µ)(µ j−µ)⊤#
.
Theorem 2(LEAP estimation and inference).Under Assumptions 1–3, suppose that for some
deterministice∗∈ Eδ,K, the predictable allocation sequence{ bet}T
t=1satisfies
1
NTX
t=1nt∥bet−e∗∥ → p0.(27)
Then
√
N(bµ−µ)d− → N(0,V(e∗)), N dVar (bµ)→ pV(e∗).
Forτ=ψ(µ)withψcontinuously differentiable nearµ,
√
N(bτ−τ)d− → N(0,V(e∗)), N dVar (bτ)→ pV(e∗),
whereV(e∗) =∇ψ(µ)⊤V(e∗)∇ψ(µ).
Theorem 2 establishes asymptotic normality and consistent variance estimation despite depen-
dence on accumulated trial data, provided that allocation probabilities stabilize on average to a
deterministic allocation. Under Objective I, Theorem 1 implies Eq. (27) withe∗=eI, so the
estimator achieves the minimum asymptotic variance over admissible allocations for the LEAP
implementation under consideration. Under Objective II, the result applies whenever the selected
allocations stabilize to a deterministice∗∈ M C, including whenM Cis a singleton. More broadly,
16

the theorem also applies to any predictable allocation sequence satisfying Eq. (27). As a special
case, it establishes asymptotic normality and consistent variance estimation for LEAP under fixed
randomization.
5.2 Efficiency and welfare gains
We now characterize the contributions of the different components of LEAP to statistical efficiency
and participant welfare. In particular, to quantify the additional gains from retrieval, we distinguish
LEAP with few-shot learning and LEAP with RAG, denoted byLEAP fandLEAP r, respectively.
For each procedureP∈ {REG,ZS,LEAP f,LEAP r}, the population quantities are defined using its
corresponding adjustment vector as in Eq. (26). For procedureP, letVP(e) denote the covariance
matrix in Eq. (17), evaluated using that procedure’s population regression quantities, and define
VP(e) =ξ⊤VP(e)ξ, whereξ=∇ψ(µ).
Theorem 3(Efficiency gains under Objective I).Under Assumptions 1–3, for every admissible
allocatione,
VP(e)≤ VREG(e)≤ VDM(e),P∈ {ZS,LEAP f,LEAP r}.
If, in addition, the explained-covariance dominance condition
(βLEAP r,∗
j )⊤ΣLEAP r
W,jβLEAP r,∗
j ⪰(βLEAP f,∗
j )⊤ΣLEAP f
W,jβLEAP f,∗
j ⪰(βZS,∗
j)⊤ΣZS
W,jβZS,∗
j, j= 1, . . . , J,(28)
holds, then
VLEAP r(eLEAP r,I)≤ VLEAP f(eLEAP f,I)≤ VZS(eZS,I)≤ VZS(eREG,I)≤ VREG(eREG,I).
Theorem 3 shows that LLM-based adjustment is at least as efficient as regression adjustment using
only structured covariates under the same allocation. Under the explained-covariance dominance
condition in Eq. (28), it further identifies four layers of efficiency gain under Objective I, termed
LLM-enhanced, design-enhanced, few-shot-enhanced, and RAG-enhanced efficiency gains. The
total variance reduction fromREGtoLEAP rthen decomposes into four nonnegative terms,
VREG 
eREG,I
− VLEAP r 
eLEAP r,I
=
VREG 
eREG,I
− VZS 
eREG,I
| {z }
LLM-enhanced efficiency gain+
VZS 
eREG,I
− VZS 
eZS,I
| {z }
design-enhanced efficiency gain
+
VZS 
eZS,I
− VLEAP f 
eLEAP f,I
| {z }
few-shot-enhanced efficiency gain+
VLEAP f 
eLEAP f,I
− VLEAP r 
eLEAP r,I
| {z }
RAG-enhanced efficiency gain.(29)
The first term measures the gain from adding zero-shot LLM predictions while retaining the alloca-
tion optimized forREG. The second measures the additional gain from reoptimizing allocation under
the sameZSadjustment. The last two quantify the additional gains from few-shot in-context learn-
17

ing and retrieval-augmented generation, respectively, with allocation optimized for each method.
Under the welfare objective, improved precision can permit allocations with lower unfavorable-
outcome risk, as formalized in the following Theorem 4. Recall thatLF(e) denotes the population
welfare loss under allocatione.
Theorem 4(Welfare gains under Objective II).Under Assumptions 1–3, at the common budget
C, defineEP,II(C) =
e∈ E δ,K:VP(e)≤C	
. SupposeEREG,II(C)is nonempty. Then
min
e∈EP,II(C)LF(e)≤min
e∈EREG,II (C)LF(e),P∈ {ZS,LEAP f,LEAP r}.
If, in addition, Eq.(28)holds, then
min
e∈ELEAPr,II(C)LF(e)≤min
e∈ELEAPf,II(C)LF(e)≤min
e∈EZS,II(C)LF(e)≤min
e∈EREG,II (C)LF(e).
Theorems 3 and 4 show how the LLM-enhanced precision gain can translate into participant welfare
gains under a common precision budget. LLM-based adjustment can enlarge the feasible allocation
set, allowing allocation changes that yield a design-enhanced welfare gain. Under Eq. (28), few-
shot in-context learning and RAG can further enlarge that set, yielding few-shot-enhanced and
RAG-enhanced welfare gains. The resulting welfare improvement decomposes as
min
e∈EREG,II (C)LF(e)−min
e∈ELEAPr,II(C)LF(e)
=
min
e∈EREG,II (C)LF(e)−min
e∈EZS,II(C)LF(e)
| {z }
design-enhanced welfare gain+
min
e∈EZS,II(C)LF(e)−min
e∈ELEAPf,II(C)LF(e)
| {z }
few-shot-enhanced welfare gain
+
min
e∈ELEAPf,II(C)LF(e)−min
e∈ELEAPr,II(C)LF(e)
| {z }
RAG-enhanced welfare gain.(30)
6 Numerical Evidence
We evaluate LEAP under the statistical efficiency and participant welfare objectives using a sim-
ulation study calibrated to the BRIGHTEN trial, a two-arm remote trial for depression [24]. The
treatment group received internet-based Problem-Solving Therapy (iPST), and the control group
received alternative interventions. We compareLEAP fandLEAP rwith regression adjustment (REG)
and regression adjustment with zero-shot LLM predictions (ZS), with difference-in-means (DM) in-
cluded as an unadjusted benchmark under Objective I.
6.1 Simulation setup
We generated a synthetic population from BRIGHTEN’s structured baseline information and free-
text responses using a conditional tabular generative adversarial network (CTGAN). The model
18

was fitted jointly to structured covariates and text embeddings compressed by principal component
analysis (PCA). Of 20,000 generated records, 18,106 had observed age and gender in the prespecified
Female/Male strata and were retained. These records contain demographic information, baseline
PHQ-9 scores, and responses about initial impressions of the mobile app and reasons for enrollment.
These free-text responses were constructed by matching generated embeddings to their nearest
phrases in a BRIGHTEN-based paraphrase bank.
The outcome is the end-of-study PHQ-9 score, with larger values indicating worse outcomes.
Conditional on each synthetic baseline profile, potential outcomes under both trial arms were
generated from arm-specific models calibrated to the BRIGHTEN outcomes, then rounded and
truncated to 0–27. The population mean scores are 9.03 under control and 10.31 under treatment,
giving an ATE of 1.28.
The methods differ in their adjustment variables and prompt construction.DMuses no adjust-
ment, whileREGadjusts for age.ZSand both LEAP implementations additionally use arm-specific
Qwen3-8B predictions [36].ZSuses greedy decoding without trial examples or external knowledge.
With both few-shot learning and RAG, LEAP usesM= 3,B= 5, and sampling temperature 0.2,
with the sampling and fallback rules defined in Section 3.LEAP fsamples from the full stratum–arm
pool without external knowledge.LEAP ruses demonstration retrieval withλ= 0.99 and a fixed ex-
ternal knowledge base containing 11 one-sentence evidence passages derived from a literature review
of studies outside BRIGHTEN. For each participant and target arm, eligible passages are ranked
by embedding similarity to the participant’s pretreatment information. The prompt includes up to
two of the highest-ranked passages whose similarity exceeds a fixed threshold.
Each of theR= 200 Monte Carlo replications samplesN= 1000 participants without replace-
ment and enrolls them inT= 100 stages of sizen t= 10. The choiceB= 5 at this sample size is
compatible with a sequence satisfyingB N→ ∞andB N=O(logN). The firstTinit= 5 stages
are for initial exploration using equal allocation, after which probabilities are stratified by gender
and bounded betweenδ= 0.1 and 1−δ. Methods share the same participants and arrival order,
but each method updates allocation and estimates the final ATE using its own accumulated trial
data.
We consider the statistical efficiency and participant welfare design objectives defined in Sec-
tion 3. Under Objective I, each method updates allocation using its variance criterion, withDMusing
unadjusted outcome variances for Neyman allocation and stratified difference-in-means for estima-
tion. Under Objective II, we compareREG,ZS,LEAP f, andLEAP r, defining unfavorable outcomes
as PHQ-9 scores of at least 15 and setting theREG-relative precision tolerance toκ= 0.10.
6.2 Simulation results
Under Objective I, LEAP improves estimation precision. Table 1 shows that empirical standard
deviations decrease fromREGthroughZSandLEAP ftoLEAP r. Under Objective II, empirical
standard deviations remain similar across methods. Under both objectives, absolute biases are
below 0.05, average estimated standard errors are close to empirical standard deviations, and
19

confidence interval coverage is generally close to the nominal 95% level.
Table 1: Finite-sample performance of treatment effect estimators atN= 1000 overR= 200
replications. SD denotes empirical standard deviation, SE denotes estimated standard error, and
RMSE denotes root mean squared error. Coverage is for nominal 95% confidence intervals.
Method|Bias|Empirical SD Average SE SD/SE RMSE Coverage
Objective I: statistical efficiency
DM0.0273 0.2613 0.2505 1.0431 0.2621 0.9400
REG0.0296 0.2605 0.2469 1.0554 0.2616 0.9250
ZS0.0308 0.2284 0.2173 1.0512 0.2299 0.9150
LEAP f 0.0272 0.2187 0.2117 1.0327 0.2198 0.9450
LEAP r 0.0256 0.2051 0.2017 1.0165 0.2061 0.9450
Objective II: participant welfare
REG0.0344 0.2774 0.2587 1.0725 0.2788 0.9300
ZS0.0454 0.2813 0.2594 1.0845 0.2842 0.9500
LEAP f 0.0488 0.2776 0.2581 1.0755 0.2812 0.9450
LEAP r 0.0484 0.2760 0.2562 1.0773 0.2796 0.9300
To examine the gains in estimation precision and participant welfare, Figure 2 separates the
observed gains into four layers, termed LLM-enhanced, design-enhanced, few-shot-enhanced, and
RAG-enhanced gains. The RAG-enhanced gain reflects both demonstration and external knowledge
retrieval. All four layers contribute positive mean gains, with retrieval adding to the gains from few-
shot learning. Within each replication, we estimate the variance and unfavorable-outcome risk using
the final trial data. Under Objective I, each gain is a variance reduction expressed as a percentage of
the corresponding variance forREG, and these percentages are averaged across replications. Under
Objective II, we replace variance with unfavorable-outcome risk at the optimized allocation for
Layers 2–4. For these welfare gains, theREGbenchmark is estimated and optimized using the same
final trial data as the LEAP method being evaluated, as detailed in Section S8.1 of the Supporting
Materials. Layer 1 still measures variance reduction because it adds LLM-based adjustment while
holding treatment allocation fixed, improving precision without changing unfavorable-outcome risk.
Under Objective I, all four layers reduce the variance, with a total reduction of 33.20% forLEAP r.
Under Objective II, Layer 1 provides a 13.00% precision gain, while Layers 2–4 together reduce
optimized unfavorable-outcome risk by 19.50%.
Empirical results also show thatLEAP rreachesREG’s final estimation precision with fewer par-
ticipants under Objective I and yields fewer unfavorable outcomes under Objective II. Under Ob-
jective I, linear interpolation of the empirical variance trajectory indicates thatLEAP rreaches this
precision at approximately 635 participants, a 36.5% sample-size reduction. Under Objective II,
mean observed unfavorable-outcome rates are approximately 0.113 forREGand 0.093 forLEAP r,
corresponding to 20.05 fewer unfavorable outcomes per 1000 participants, including exploration.
Section S8.2 of the Supporting Materials provides the detailed precision trajectories.
Paired comparisons betweenLEAP randLEAP fhelp assess the tradeoff between additional gains
20

0 5 10 15 20
Layer gain (%)Layer 1
Layer 2
Layer 3
Layer 419.20
3.29
3.92
6.79
0 5 10 15 20
Layer gain (%)Layer 1
Layer 2
Layer 3
Layer 4precision
welfare13.00
12.76
2.05
4.69(a)  Objective I
(b)  Objective IIFigure 2: Four-layer gains atN= 1000. (a) Ef-
ficiency gains under Objective I. (b) Layer 1 pre-
cision gain and Layers 2–4 welfare gains under
Objective II. Gains are percentages of the corre-
spondingREGvariance or unfavorable-outcome
risk. Bars show means±1.96 Monte Carlo stan-
dard errors across 200 replications.
Control TreatmentResidual variance
159
192123
7.9
3.1
2.6
2.122.2
21.5
21.2
19.9REGZSLEAPfLEAPrFigure 3: Arm-specific residual variances after
regression adjustment under Objective I atN=
1000. Values are weighted by empirical stratum
proportions and calculated from each method’s
final full-sample regression. Points show means
overR= 200 replications. The two arms use
different vertical scales.
from retrieval and computational demands. Under Objective I,LEAP rreduces the variance, on the
NdVar(bτ) scale, by 4.14 relative toLEAP f. Under Objective II,LEAP rreduces the estimated optimized
unfavorable-outcome risk by 5.42 per 1000 participants. However, adding external knowledge to
demonstration retrieval requires an average of approximately 205,000 additional input tokens per
trial atN= 1000. Retrieval also requires computation to evaluate similarities and select relevant
participant examples and external knowledge. These results illustrate the tradeoff between gains
in estimation precision or participant welfare and additional computational demands.
The residual variances in Figure 3 help explain the precision gains by showing how much out-
come variation remains after regression adjustment. Lower residual variances contribute to a smaller
asymptotic variance of the treatment effect estimator. The figure reports the stratum-weighted
residual varianceP
jbpjbS2,P
T,j,dunder Objective I, calculated using Eq. (5) from each method’s fi-
nal full-sample regression and averaged across replications. Residual variances decrease fromREG
throughZSandLEAP ftoLEAP rin both arms.
The Supporting Materials provide additional diagnostics atN= 500 and a sensitivity analysis
using fewer, larger stages withn t= 20 andT= 25.
7 Conclusion
LEAP integrates LLM-based regression adjustment with CARA randomization to improve statisti-
cal efficiency or participant welfare. Its use of few-shot learning or RAG offers a tradeoff between the
21

potential additional gains from retrieval and its computational cost. Alternative LLMs, prompting
strategies, adjustment methods, and design objectives may be accommodated under appropriate
conditions. For two-arm and multi-arm trials, we establish adjustment stability, allocation conver-
gence, asymptotic normality of the treatment effect estimators, and consistent variance estimation
under regularity conditions, while accounting for dependence on accumulated trial data. We also
characterize LLM-enhanced, design-enhanced, few-shot-enhanced, and RAG-enhanced gains.
A natural next step is to develop resource-aware extensions of LEAP along two directions. One
direction is to adaptively allocate LLM calls when computation is limited. Calls could be directed
where predictions are expected to contribute most to statistical efficiency or participant welfare,
with the querying strategy updated as trial data accumulate. A second direction is to selectively
acquire gold-standard outcomes when measurement is costly. Inexpensive LLM-based predictions
could guide which outcomes to verify without replacing the clinical endpoint. Such selective ver-
ification would change the available demonstration pool and affect subsequent predictions and
treatment allocation. The final analysis would also need to account for gold-standard outcomes
being observed only for a selected subset of participants. Both directions introduce additional
adaptive decisions whose implications for valid inference require further study.
References
[1] L. Adolphs, S. Dhuliawala, and T. Hofmann. How to query language models? arXiv preprint
arXiv:2108.01928, 2021.
[2] G. Ahn, C. E. Li, A. Liang, W. Choi, S. Ahn, C. Roberts, et al. Large language model few-
shot learning for predicting individual treatment response to smartphone-based mindfulness
in autistic adults with anxiety: Secondary analysis of a randomized controlled trial.JMIR AI,
5:e89054, 2026.
[3] M. S. Bannick, J. Shao, J. Liu, Y. Du, Y. Yi, and T. Ye. A general form of covariate adjustment
in clinical trials under covariate-adaptive randomization.Biometrika, 112(3):asaf029, 2025.
[4] A. Bloniarz, H. Liu, C.-H. Zhang, J. S. Sekhon, and B. Yu. Lasso adjustments of treatment
effect estimates in randomized experiments.Proceedings of the National Academy of Sciences,
113(27):7383–7390, 2016.
[5] M. D. Cattaneo, M. Jansson, and W. K. Newey. Inference in linear regression models with
many covariates and heteroscedasticity.Journal of the American Statistical Association, 113
(523):1350–1361, 2018.
[6] M. D. Cattaneo, M. Jansson, and X. Ma. Two-step estimation and inference with possibly
many included covariates.The Review of Economic Studies, 86(3):1095–1122, 2019.
22

[7] P. Chung, C. T. Fong, A. M. Walters, N. Aghaeepour, M. Yetisgen, and V. N. O’Reilly-Shah.
Large language model capabilities in perioperative risk prediction and prognostication.JAMA
Surgery, 159(8):928–937, 2024.
[8] P. L. Cohen and C. B. Fogarty. No-harm calibration for generalized Oaxaca–Blinder estimators.
Biometrika, 111(1):331–338, 2024.
[9] P. De Bartolomeis, J. Abad, G. Wang, K. Donhauser, R. M. Duch, F. Yang, et al. Efficient ran-
domized experiments using foundation models. InAdvances in Neural Information Processing
Systems, volume 38, pages 159470–159509, 2025.
[10] Y. Fan, Z. Wang, and W. Wei. SLOACI: Surrogate-leveraged online adaptive causal inference.
arXiv preprint arXiv:2512.06872, 2025.
[11] J.-P. Fortin, N. Cullen, Y. I. Sheline, W. D. Taylor, I. Aselcioglu, P. A. Cook, et al. Har-
monization of cortical thickness measurements across scanners and sites.NeuroImage, 167:
104–120, 2018.
[12] K. Guo and G. Basse. The generalized Oaxaca–Blinder estimator.Journal of the American
Statistical Association, 118(541):524–536, 2023.
[13] F. Hu and W. F. Rosenberger.The Theory of Response-Adaptive Randomization in Clinical
Trials. John Wiley & Sons, 2006.
[14] J. Hu, H. Zhu, and F. Hu. A unified family of covariate-adjusted response-adaptive designs
based on efficiency and ethics.Journal of the American Statistical Association, 110(509):
357–367, 2015.
[15] L. Y. Jiang, X. C. Liu, N. P. Nejatian, M. Nasir-Moin, D. Wang, A. Abidin, et al. Health
system-scale language models are all-purpose prediction engines.Nature, 619(7969):357–362,
2023.
[16] J. L. Kadota, L. J. Packel, M. Mlowe, N. Ulenga, N. Mwenda, P. F. Njau, et al. Rudi Kun-
dini, Pamoja Kundini (RKPK): Study protocol for a hybrid type 1 randomized effectiveness-
implementation trial using data science and economic incentive strategies to strengthen the
continuity of care among people living with HIV in Tanzania.Trials, 25(1):114, 2024.
[17] L. Lei and P. Ding. Regression adjustment in completely randomized experiments with a
diverging number of covariates.Biometrika, 108(4):815–828, 2021.
[18] P. Lewis, E. Perez, A. Piktus, F. Petroni, V. Karpukhin, N. Goyal, et al. Retrieval-augmented
generation for knowledge-intensive NLP tasks. InAdvances in Neural Information Processing
Systems, volume 33, pages 9459–9474, 2020.
23

[19] J. Liu, D. Shen, Y. Zhang, B. Dolan, L. Carin, and W. Chen. What makes good in-context
examples for GPT-3? InProceedings of Deep Learning Inside Out (DeeLIO 2022): The 3rd
Workshop on Knowledge Extraction and Integration for Deep Learning Architectures, pages
100–114, 2022.
[20] Y. Liu, K. Zhu, L. Han, and S. Yang. COADVISE: Covariate adjustment with variable selection
in randomized controlled trials.Journal of the Royal Statistical Society Series A: Statistics in
Society, 189(3):1909–1945, 2026.
[21] X. Ma and J. Wang. Robust inference using inverse probability weighting.Journal of the
American Statistical Association, 115(532):1851–1860, 2020.
[22] X. Ma, J. Wang, and W. Wei. Covariate-adjusted response-adaptive design with delayed
outcomes.Journal of the American Statistical Association, 2026. Forthcoming.
[23] Y. Park and S. Nycklemoe. MARGO: Machine learning-assisted adaptive randomization for
group sequential trials based on overlap weights.Statistics in Medicine, 44(15–17):e70158,
2025.
[24] A. Pratap, A. Homiar, L. Waninger, C. Herd, C. Suver, J. Volponi, et al. Real-world behavioral
dataset from two fully remote smartphone-based randomized clinical trials for depression.
Scientific Data, 9(1):522, 2022.
[25] X. Ruan, X. Ma, Y. Wang, W. Wei, and J. Wang. Can language models boost the power of
randomized experiments without statistical bias? arXiv preprint arXiv:2510.05545, 2025.
[26] O. Rubin, J. Herzig, and J. Berant. Learning to retrieve prompts for in-context learning.
InProceedings of the 2022 Conference of the North American Chapter of the Association for
Computational Linguistics: Human Language Technologies, pages 2655–2671, 2022.
[27] G. K. Savova, J. J. Masanz, P. V. Ogren, J. Zheng, S. Sohn, K. C. Kipper-Schuler, et al. Mayo
clinical Text Analysis and Knowledge Extraction System (cTAKES): Architecture, component
evaluation and applications.Journal of the American Medical Informatics Association, 17(5):
507–513, 2010.
[28] A. Schuler, D. Walsh, D. Hall, J. Walsh, C. Fisher, for the Critical Path for Alzheimer’s
Disease, et al. Increasing the efficiency of randomized trial estimates via linear adjustment for
a prognostic score.The International Journal of Biostatistics, 18(2):329–356, 2022.
[29] L. Shi, W. Wei, and J. Wang. Using surrogates in covariate-adjusted response-adaptive ran-
domization experiments with delayed outcomes. InAdvances in Neural Information Processing
Systems, volume 37, pages 71085–71121, 2024.
[30] A. A. Tsiatis, M. Davidian, M. Zhang, and X. Lu. Covariate adjustment for two-sample treat-
ment comparisons in randomized clinical trials: A principled yet flexible approach.Statistics
in Medicine, 27(23):4658–4677, 2008.
24

[31] J. J. M. van Griethuysen, A. Fedorov, C. Parmar, A. Hosny, N. Aucoin, V. Narayan, et al.
Computational radiomics system to decode the radiographic phenotype.Cancer Research, 77
(21):e104–e107, 2017.
[32] S. Wager, W. Du, J. Taylor, and R. J. Tibshirani. High-dimensional regression adjustments
in randomized experiments.Proceedings of the National Academy of Sciences, 113(45):12673–
12678, 2016.
[33] Y. Wang, B. Z. Carter, Z. Li, and X. Huang. Application of machine learning methods in
clinical trials for precision medicine.JAMIA Open, 5(1):ooab107, 2022.
[34] W. Wei, X. Ma, and J. Wang. Fair adaptive experiments. InAdvances in Neural Information
Processing Systems, volume 36, pages 19157–19169, 2023.
[35] W. Wei, X. Ma, and J. Wang. Adaptive experiments toward learning treatment effect het-
erogeneity.Journal of the Royal Statistical Society Series B: Statistical Methodology, 87(4):
1055–1084, 2025.
[36] A. Yang, A. Li, B. Yang, B. Zhang, B. Hui, B. Zheng, et al. Qwen3 technical report. arXiv
preprint arXiv:2505.09388, 2025.
[37] T. Ye, J. Shao, Y. Yi, and Q. Zhao. Toward better practice of covariate adjustment in
analyzing randomized clinical trials.Journal of the American Statistical Association, 118
(544):2370–2382, 2023.
[38] S. Yu, Y. Ma, J. Gronsbell, T. Cai, A. N. Ananthakrishnan, V. S. Gainer, et al. Enabling
phenotypic big data with PheNorm.Journal of the American Medical Informatics Association,
25(1):54–60, 2018.
[39] L.-X. Zhang, F. Hu, S. H. Cheung, and W. S. Chan. Asymptotic properties of covariate-
adjusted response-adaptive designs.The Annals of Statistics, 35(3):1166–1182, 2007.
[40] Y. Zhu, Z. Wang, J. Gao, Y. Tong, J. An, W. Liao, et al. Prompting large language models for
zero-shot clinical prediction with structured longitudinal electronic health record data. arXiv
preprint arXiv:2402.01713, 2024.
25

Supplementary Materials for “Language Model Enhanced Adaptive
Designs for Power and Participant Welfare”
Contents
S1 Technical setup 2
S1.1 Notation guide . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 2
S1.2 Sampling and filtrations . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 4
S1.3 Eligible demonstrations and population mean predictions . . . . . . . . . . . . . . . . . . . . 5
S1.4 Demonstration sampling and prediction . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 7
S1.5 Population regressions . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 7
S2 Martingale bounds and empirical moments 8
S3 Stability of the LEAP adjustment 15
S3.1 Eligible demonstration counts . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 16
S3.2 Prediction moments and replication error . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 18
S3.3 Historical-pool error . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 23
S3.4 Mean-square stability . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 29
S4 Consistency of regression quantities 30
S5 Consistency of the allocation rules 36
S5.1 Uniform convergence of allocation criteria . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 36
S5.2 Statistical efficiency under Objective I . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 37
S5.3 Participant welfare under Objective II . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 38
S5.4 Allocation safeguards and stabilization . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 41
S6 LEAP estimation and inference 43
S6.1 Comparing stored and population adjustment vectors . . . . . . . . . . . . . . . . . . . . . . 43
S6.2 Approximation using population regressions . . . . . . . . . . . . . . . . . . . . . . . . . . . . 47
S6.3 Asymptotic normality . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 48
S6.4 Consistent variance estimation . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 51
S7 Efficiency and welfare gains 52
S7.1 Efficiency gains . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 53
S7.2 Welfare gains . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 53
S8 Additional numerical evidence 54
S8.1 Simulation details and gain calculations . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 55
S8.2 Results atN= 1000 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 57
S8.3 Results atN= 500 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 58
S8.4 Larger stages atN= 500 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 61
1

Sections S1–S3 develop the technical tools and prove adjustment stability in Lemma 1. Sec-
tion S4 establishes consistency of the regression quantities used in the later proofs. Section S5
proves allocation consistency in Theorem 1, and Section S6 establishes asymptotic normality and
covariance consistency in Theorem 2. Sections S7.1 and S7.2 prove the population efficiency and
welfare gains in Theorems 3 and 4, respectively. Section S8 provides implementation details and
additional numerical evidence for the simulations.
S1 Technical setup
This section defines the sampling law and population quantities used in the proofs. The sam-
pling law allows us to analyze adaptively collected demonstration records, while the population
predictions and regressions provide fixed targets for the stability and consistency arguments.
S1.1 Notation guide
The following guide collects the notation used across the paper and these proofs. It uses theK-arm
indexingd= 1, . . . , K. In the two-arm formulation, the arms are labeled 0,1. Quantities used only
within one proof are defined there.
Sample size.The trial hasTstages, withn tparticipants at staget. Its cumulative sample size
isN t=Pt
s=1ns, and its total sample size isN=N T. The initial exploration period containsTinit
stages. The constant ¯nbounds the stage sizes, withn t≤¯n.
Baseline profiles and potential outcomes.For participantiat staget,X it∈Rpcontains the
low-dimensional covariates. The additional observed baseline informationL itmay include further
structured measurements and unstructured records. The prespecified stratum isZ it∈ {1, . . . , J},
and the full baseline profile isV it= (X it, Lit, Zit). The assigned arm isD it, the potential outcome
under armdisY it(d), and the observed outcome isY it=Yit(Dit).
Stratum proportions and arm proportions.The countsN t,jandN t,j,drecord the numbers
of participants in stratumjand stratum–arm cell (j, d) through staget. The population stratum
probability isp j=P(Z it=j), and its empirical counterpart isbp t,j=N t,j/Nt, withbp j=bp T,j.
Within stratumj, the realized arm proportion isbπ t,j,d=N t,j,d/Nt,jwhenN t,j>0.
Trial history and allocation probabilities.The sigma-fieldH tis generated by observed
records, stored predictions, and algorithmic quantities through staget. The stage-tassignment
probabilitybe t,j,dis determined byH t−1for each stratumjand armd. A candidate allocation
is denoted bye= (e j,d)j,d. The admissible setE δ,Krequirese j,d≥δandP
dej,d= 1 for every
stratum.
2

Demonstration selection and external knowledge.The setA it(d) is the eligible historical
demonstration pool for participant (i, t) and armd, andS it,b(d) is the set ofMdemonstrations
sampled for replicatebwhen aggregation is used. For RAG, sim(V, V it) measures similarity between
a historical profileVand the incoming profileV it, andλis the demonstration-retrieval threshold.
The fixed external knowledge base isK, andK it(d) is the retrieved context.
LLM predictions.The single-prompt outputζ d(v;o 1, . . . , o M) uses profilevandMdemon-
stration recordso 1, . . . , o M, each containing a baseline profile and its corresponding outcome under
treatmentd. It includes prompt-order and numerical randomness and external retrieval when used.
The replicate predictions are denoted by eYit,b(d), and eYit(d) is the stored arm-specific prediction.
The stored prediction averagesBreplicates when aggregation is used and is a single prediction dur-
ing exploration and fallback. The population mean predictionf∗
d(v) averages independent eligible
demonstrations and prediction randomness withvfixed, as in Eq. (S5).
Regression adjustment.The LEAP adjustment vectorW itcontainsX itand theKstored
predictions. Its population counterpartW∗
itreplaces each prediction byf∗
d(Vit). For the population
regression,β∗
j,dis the projection slope, Σ W,jis the within-stratum covariance ofW∗, andS2
j,dis the
residual variance, as defined in Eq. (26). The fitted intercept and slope through stagetarebα t,j,d
andbβt,j,d. These fits use regressorsW− ¯Wt,j, where ¯Wt,jis the sample mean across all arms in
stratumj. The cell means ofWandYthrough stagetare ¯Wt,j,dand¯Yt,j,d, respectively.
Mean outcomes and target estimand.The stratum–arm and marginal means areµ j,d=
E{Y(d)|Z=j}andµ d=P
jpjµj,d, respectively. We collect the marginal means inµ=
(µ1, . . . , µ K)⊤and write the target estimand asτ=ψ(µ), with gradientξ=∇ψ(µ). The two-arm
ATE isµ 1−µ 0. The regression-adjusted estimate isbµ t,d=P
jbpt,jbαt,j,d, andbµtcollects these
estimates across arms. Terminal estimates omitt=T.
Asymptotic variance.Under allocatione,V(e) denotes the limiting covariance of√
N(bµ−µ).
The corresponding limiting variance of√
N{ψ(bµ)−ψ(µ)}isV(e) =ξ⊤V(e)ξ.
Unfavorable-outcome risk and precision budget.The set of unfavorable outcomes isF,
with stratum–arm riskµF
j,d=P{Y(d)∈ F |Z=j}. The population welfare loss under allocation
eis
LF(e) =X
jpjX
dej,dµF
j,d.
The precision constraint uses population budgetC, whileC tdenotes the budget used for the
next allocation after staget. For aREG-relative budget,κ >0 is the prespecified tolerance. The
additional index inC t,gidentifies the procedure’s history.
3

Allocation rules.Allocation updates for staget+1 use estimates computed from data collected
through staget. The allocationeIminimizes population variance under Objective I. Under Ob-
jective II,M Cdenotes the population optimizer set at budgetC, andeIIdenotes an element of
this set. For the inference results,e∗denotes the deterministic allocation to which the predictable
probabilities stabilize on average, as in Eq. (27).
S1.2 Sampling and filtrations
We work under Assumptions 1–3. Throughout the theory,LEAPdenotes LEAP with either few-shot
learning or RAG, as defined in Section 3. In the two-arm setting, (e j,0, ej,1) = (1−e j, ej) identifies
EδwithE δ,2. Unindexededenotes a candidate allocation in the set
Eδ,K=(
(ej,d)j,d:ej,d≥δ,KX
d=1ej,d= 1, j= 1, . . . , J)
,0< δ <1/K.
We suppress the trial-size indexN, writingTforT Nandn tforn(N)
t. All participant and
algorithmic quantities refer to the corresponding trial, while the population law and fixed prompt-
output kernels are the same across trials indexed byN. The asymptotic regime isN→ ∞with
B=B N→ ∞as in Assumption 3(d). A growing prefix is a deterministic sequence of stages
t=t N≤TNwithN t→ ∞, and the fixed exploration period contains at most ¯nTinitparticipants.
All uniform moment bounds, including supi,tin Assumption 3(c), also hold uniformly overN. In
particular, for every armd,
sup
Nmax
1≤t≤T N
1≤i≤n(N)
tE|eY(N)
it(d)|4<∞.(S1)
When enough demonstrations are available, Section S3 derives moment bounds for replicate pre-
dictions from the population prompt-output condition in Assumption 3(c), then applies Jensen’s
inequality to their averages. Equation (S1) instead controls outputs during exploration and fallback.
We use the stagewise history for allocation updates and a chronological filtration for calculations
involving historical demonstrations. Fora i∈ {1, . . . , K}, Assumption 2 implies
Pn
Dit=aifor alli| H t−1,{(V it, Yit(1), . . . , Y it(K))} i,{eYit(d)} i,do
=Y
ibet,Zit,ai.(S2)
The right side of Eq. (S2) does not depend on the stored predictions, so integrating over{ eYit(d)} i,d
leaves the assignment probabilities unchanged. GivenH t−1, the current participants’ baseline
profiles and potential outcomes are independently drawn from the population under Assumption 1.
The conditional joint distribution is therefore the product over participants of their population
distribution and assignment probability,
P{V it∈dv i, Yit(d)∈dy i,d, Dit=aifor alli, d| H t−1}
4

=ntY
i=1
PV,Y(1),...,Y(K) 
dvi, dyi,1, . . . , dy i,K
bet,zi,ai	
.(S3)
Here,i= 1, . . . , n t,d= 1, . . . , K, andz iis the stratum component of the integration variablev i.
The measureP V,Y(1),...,Y(K) is the joint population distribution in Assumption 1.
To apply this product law one historical participant at a time, order participants chronologically,
with a fixed order within each stage. Forℓ=N t−1+i, define
Gℓ−1=σ(H t−1,{(V kt, Dkt, Ykt) :k < i}).
At stage completion, setG Nt=H t, revealing the stored predictions and remaining algorithmic
quantities. This order of revealing information is used only for the proof. Within a stage, the
revealed records are functions of their own tuples and assignments, so the product law in Eq. (S3)
still applies to each unrevealed participant. In particular, (V it, Yit(1), . . . , Y it(K)) has the population
distribution conditional onG ℓ−1, and its conditional assignment probability to armdisbe t,Zit,d. We
write this predictable stratum-specific probability asbe ℓ,j,dwhen using chronological indices.
S1.3 Eligible demonstrations and population mean predictions
For population calculations,P Vdenotes the distribution ofV= (X, L, Z), andP ddenotes the joint
distribution of (V, Y(d)). A demonstration record is written asO= (V O, YO(d)). In these popula-
tion calculations, the demonstration recordsO 1, . . . , O Mare drawn independently fromP dand are
independent of the incoming profileV∼P V. The corresponding stratum-specific distributions are
PV,j(dv) =P(V∈dv|Z=j), P j,d(dv, dy) =P(V∈dv, Y(d)∈dy|Z=j).
To define the population mean prediction under retrieval, we first describe the distribution of
records that satisfy the similarity threshold for the incoming participant. For a fixed incoming
profilev= (x, ℓ, j) and a recordo= (v o, yo) in stratumj, leta λ(v, o) indicate whether the record
is eligible and letp λ,j(v) denote the probability that a population record in this stratum is eligible,
aλ(v, o) =1{sim(v o, v)≥λ}, p λ,j(v) =Z
aλ(v, o)dP j,d(o).
ConditioningP j,don eligibility retains records witha λ(v, o) = 1 and divides by their total proba-
bilityp λ,j(v), giving
Pλ
j,d(do|v) =aλ(v, o)
pλ,j(v)Pj,d(do).
5

The baseline marginal ofP j,disP V,jfor every arm, sop λ,j(v) does not depend ond. For every
stratumjandP V,j-almost everyv, Assumption 3(a) gives
pλ,j(v)≥p min>0,dPλ
j,d(· |v)
dPj,d(o) =aλ(v, o)
pλ,j(v)≤p−1
min.(S4)
The density bound follows becausea λis an indicator and its normalizing probability is at least
pmin. ForMindependent records, these ratios multiply, giving an upper boundp−M
minon the joint
density ratio. We use this bound to transfer population moments to eligible records. The positivity
bound, together withp j>0 andbe t,j,d≥δ, also controls historical counts. For LEAP with few-shot
learning,a λ≡1,p λ,j(v) = 1, andPλ
j,d(· |v) =P j,d, with no retrieved external context.
RemarkS1 (A sufficient-condition example for similarity positivity).The theory applies to any fixed
measurable similarity rule satisfying Assumption 3. For the cosine construction in Section 3, letu(v)
denote the fixed unit embedding ofvin a fixed finite dimension. Forλ <1, setr=p
2(1−λ)>0.
The support ofu(V)|Z=jis compact, so it has a finite coverN jby open balls of radiusr/4
centered in the support. Ifu(v) andu(v′) belong to the same ball, then
∥u(v′)−u(v)∥< r/2 =⇒sim(v′, v) = 1−1
2∥u(v′)−u(v)∥2>1−r2/8> λ.
ForP V,j-almost everyv,u(v) belongs to a covering ball. Every record whose embedding lies in that
ball is eligible. Each covering ballG∈ N jhas positive probability because its center lies in the
support, giving
pλ,j(v)≥min
G∈N jP{u(V)∈G|Z=j}=:p min,j >0.
Takingp min= min 1≤j≤J pmin,j >0 proves Eq. (S4).
Forv= (x, ℓ, j), take independent population recordsO 1, . . . , O Mwith lawP d. Conditioning
each record on stratumjand similarity tovgives the population mean prediction
f∗
d(v) =E[ζ d(v;O 1, . . . , O M)|Z Om=j,sim(V Om, v)≥λ, m= 1, . . . , M]
=Z
Eζ[ζd(v;o 1, . . . , o M)]MY
m=1Pλ
j,d(dom|v).(S5)
Withvand the demonstration records fixed,E ζaverages over prompt-order and numerical pre-
diction randomness; the retrieved external context, when used, is fixed byv,d, andK. The
product measure follows because the independent population records are conditioned separately
on eligibility, each with conditional lawPλ
j,d(· |v). The independent uniform permutation makes
Eζ[ζd(v;o 1, . . . , o M)] symmetric in the demonstration records.
6

S1.4 Demonstration sampling and prediction
For participant (i, t) in stratumj=Z it, the eligible demonstration pool is
Ait(d) =
(k, s) :s < t,1≤k≤n s, Zks=j, D ks=d, Y ksis observed inH t−1,
sim(V ks, Vit)≥λ	
.
Indices identify distinct participants whose records (V ks, d, Y ks) are available at stage completion.
For few-shot learning, the similarity condition is omitted.
After exploration, when|A it(d)| ≥M, we independently drawBsets ofMrecords, uniformly
without replacement within each set, and independently order each set uniformly at random. As
in Eqs. (1)–(2), their predictions are averaged,
eYit(d) =1
BBX
b=1eYit,b(d).
Prompt order remains random when|A it(d)|=M. During exploration or when the full stratum–
arm cell has fewer thanMobserved outcomes, predictions are zero-shot. If only the similarity-
eligible pool is too small, RAG uses theMmost similar records for a single prediction. In these
cases,b= 1 denotes the single output. Fallback selection and ordering follow fixed measurable
rules, specified for the simulations in Section S8.1. RAG retainsK it(d), while few-shot learning
uses no retrieved external context.
By Assumption 3(b), the conditional law of each single-prompt output depends on history only
through its profile, context, and demonstration set. Conditional independence across replicates
then gives the same property for the aggregate given its profile, context, and collection of sampled
sets. The expectationE ζincludes the uniform prompt permutation used for these predictions.
Exploration and fallback bounds instead use Eq. (S1) and allow any fixed fallback order.
The conditional independence across participants and the independence of each participant’s
predictions from their potential outcomes in Assumption 3(b) give
{eYit(d)} i,d⊥ ⊥ {Y it(d)} i,d| Ht−1,K,{V it}i.
The procedure stores these predictions inW itbefore treatment assignment.
S1.5 Population regressions
The LEAP adjustment augments the low-dimensional covariatesX itwithKarm-specific predic-
tions. Its population counterpart replaces these predictions by their population meansf∗
d,
Wit= 
X⊤
it,eYit(1), . . . , eYit(K)⊤, W∗
it= 
X⊤
it, f∗
1(Vit), . . . , f∗
K(Vit)⊤.
7

Both vectors have fixed dimensionp+Kunder Assumption 1, while the predictions use the full
baseline profileV it. Withω j=E(W∗
it|Zit=j), the population regression quantities in Eq. (26)
are
ΣW,j=Var(W∗
it|Zit=j), β∗
j,d= Σ−1
W,jCov{W∗
it, Yit(d)|Z it=j}.
We omit procedure superscripts except in comparisons. ForZ it=j, the population projection
residual and its defining orthogonality relations are
r∗
it,d=Yit(d)−µ j,d−β∗⊤
j,d(W∗
it−ωj), S2
j,d=E{(r∗
it,d)2|Zit=j},(S6)
E(r∗
it,d|Zit=j) =0,E{(W∗
it−ωj)r∗
it,d|Zit=j}= 0.(S7)
The zero conditional mean makesS2
j,dthe residual variance in Eq. (26). TheREGandZSprojections
are defined in the same way, withW∗
itreplaced byX itand byWZS
it, respectively. HereWZS
itaugments
Xitwith theKpredictions from the fixed deterministic zero-shot rule in Remark 1.
S2 Martingale bounds and empirical moments
The following lemmas establish convergence of cell counts and empirical moments without requir-
ing an allocation limit. These moment bounds support adjustment stability and the regression
consistency arguments in Section S4.
In the proofs below,C 0denotes a finite constant that may change between bounds. It may
depend on fixed parameters and the assumed moment bounds, but not onN, participant, stage,
or replicate indices, or the realized allocation rule.
Lemma S1(Martingale sums).LetM N,tbe vector-valued,H t-measurable stage increments with
E(M N,t| Ht−1) = 0. IfE∥M N,t∥2≤C 0nt, then
ETX
t=1MN,t2
=TX
t=1E∥M N,t∥2≤C 0N,1
NTX
t=1MN,t=O p(N−1/2).
Proof of Lemma S1.Fors < t, the incrementM N,sisH t−1-measurable, so
E(M⊤
N,sMN,t) =E{M⊤
N,sE(M N,t| Ht−1)}= 0.
Expanding the squared norm therefore removes all cross terms and gives
ETX
t=1MN,t2
=TX
t=1E∥M N,t∥2≤C 0TX
t=1nt=C 0N.
8

For anya >0, Markov’s inequality applied to the squared norm yields
P(1
NTX
t=1MN,t> aN−1/2)
≤C0
a2.
Takingasufficiently large proves the statedO p(N−1/2) bound.
Lemma S2(Adaptive empirical moments).Every growing prefix satisfies
Nt,j
Nt→ppj,Nt,j,d
Nt−pj
NtX
s≤tnsbes,j,d=O p(N−1/2
t),(S8)
andP{N t,j,d/Nt≥pjδ/2} →1. For any square-integrable functiong(X, L, Y(d)),
1
NtX
s≤tX
i1(Zis=j, D is=d) [g(X is, Lis, Yis)−E{g(X, L, Y(d))|Z=j}] =O p(N−1/2
t).(S9)
Equation(S9)also holds withg(X, L, Y(d))replaced by a square-integrable baseline functiong(X, L).
For sums over all participants in stratumj, the same result holds after replacing1(Z is=j, D is=d)
by1(Z is=j)and centering atE{g(X, L)|Z=j}. Under conditional integrability alone, both ver-
sions giveo p(1)instead ofO p(N−1/2
t). No limit of the allocation probabilitiesbe s,j,dis required.
Proof of Lemma S2.We verify conditional centering and the second-moment bound required by
Lemma S1, first for counts and then for empirical moments. Truncation extends the result to
integrable functions.
Cell counts.Fresh enrollment and stagewise randomization under Assumptions 1 and 2 make
the centered count increments have conditional mean zero,
E"X
i1(Zis=j)−n spj| Hs−1#
= 0,E"X
i1(Zis=j, D is=d)−n spjbes,j,d| Hs−1#
= 0.
Herebe s,j,dis fixed givenH s−1. Both centered increments areH s-measurable and bounded in
absolute value byn s, so their second moments are at mostn2
s≤¯nn s. Summing these increments
over stages and applying Lemma S1 yields
Nt,j
Nt−pj=O p(N−1/2
t),Nt,j,d
Nt−pj
NtX
s≤tnsbes,j,d=O p(N−1/2
t),
which proves Eq. (S8).
To obtain the lower bound on the stratum–arm count, usebe s,j,d≥δandP
s≤tns=N tto get
pj
NtX
s≤tnsbes,j,d≥pjδ
NtX
s≤tns=pjδ.
9

Thus, ifN t,j,d/Nt< pjδ/2, its deviation from this weighted allocation average must exceedp jδ/2.
Consequently,
PNt,j,d
Nt<pjδ
2
≤P

Nt,j,d
Nt−pj
NtX
s≤tnsbes,j,d>pjδ
2

→0.
The convergence follows from Eq. (S8), sinceO p(N−1/2
t) =o p(1) along a growing prefix andp jδ/2>
0. Taking complements givesP{N t,j,d/Nt≥pjδ/2} →1.
Square-integrable functions.We verify the same martingale conditions for the centered empirical
moment in Eq. (S9). Define
mj,d=E{g(X, L, Y(d))|Z=j}, M s=X
i1(Zis=j, D is=d){g(X is, Lis, Yis)−m j,d}.
The stage sumM sisH s-measurable. OnD is=d, the observed outcome equalsY is(d). Integrating
the treatment assignments first gives
E(M s| Hs−1) =be s,j,dX
iE[1(Z is=j){g(X is, Lis, Yis(d))−m j,d} | H s−1]
=nspjbes,j,d(mj,d−m j,d) = 0.
The second equality uses fresh enrollment, so the conditional distribution of each current partic-
ipant’s profile and potential outcomes is the population distribution. Thus{M s}is a martingale
difference sequence even thoughbe s,j,ddepends on earlier observations.
To bound its second moment, apply∥P
iui∥2≤nsP
i∥ui∥2and drop the treatment indicator.
This gives
E∥M s∥2≤nsX
iE∥1(Z is=j, D is=d){g(X is, Lis, Yis)−m j,d}∥2
≤n2
spjE{∥g(X, L, Y(d))−m j,d∥2|Z=j} ≤C 0ns.
The last inequality uses square integrability andn s≤¯n. Both conditions of Lemma S1 now hold,
so
1
NtX
s≤tMs=O p(N−1/2
t),
which is Eq. (S9). For a baseline functiong(X, L), use
Ms=X
i1(Zis=j) [g(X is, Lis)−E{g(X, L)|Z=j}].
Fresh enrollment again gives conditional mean zero, and the same boundE∥M s∥2≤C 0nsapplies.
10

Truncation and cell averages.Whengis only integrable, the preceding second-moment bound
need not hold. We apply the square-integrable result to a bounded truncation and then control the
omitted tail. Work coordinatewise and define
gR=g1{|g| ≤R}.
WriteA t(g) for the centered average in Eq. (S9). For each fixedR, the truncated function is square-
integrable, soA t(gR) =O p(N−1/2
t). Since 0≤be s,j,d≤1 and enrollment has the fixed population
law,
E|A t(g)−A t(gR)| ≤1
NtX
s≤tX
iE[1(Z is=j, D is=d){|g−g R|+|E(g−g R|Z=j)|}]
≤2p jE{|g|1(|g|> R)|Z=j}.
Forϵ >0, split the error as
P{|A t(g)|> ϵ} ≤P{|A t(gR)|> ϵ/2}+P{|A t(g)−A t(gR)|> ϵ/2}.
For fixedR, the first term tends to zero by the square-integrable result. Markov’s inequality and
the tail bound control the second term, giving
lim sup
Nt→∞P{|A t(g)|> ϵ} ≤4pj
ϵE{|g|1(|g|> R)|Z=j}.
The right side tends to zero asR→ ∞by dominated convergence with integrable envelope|g|.
ThusA t(g) =o p(1) for integrableg. Omitting the treatment indicator gives the same conclusion
for baseline averages.
Finally, onN t,j,d>0, the centered cell average is
P
s≤tP
i1(Zis=j, D is=d)g(X is, Lis, Yis)
Nt,j,d−m j,d=At(g)
Nt,j,d/Nt=op(1).
Here the numerator tends to zero, and the denominator is at leastp jδ/2 with probability tending
to one. Whengis square-integrable,A t(g) =O p(N−1/2
t), so the same division gives anO p(N−1/2
t)
rate for the centered cell average. Division byN t,j/Nt→ppj>0 gives the corresponding stratum
conclusions.
The next lemma verifies the population moment conditions needed to apply Lemma S2 to
regression adjustments and their products.
Lemma S3(Population moments and empirical averages).Under Assumptions 1–3, the LEAP
population predictions, adjustment vector, and residuals satisfy, for every armd,
E|f∗
d(V)|4+E∥W∗∥4+E|r∗
d|4<∞.
11

Along every growing prefix, the (stratum-treatment) cell averages of
W∗, W∗W∗⊤, Y(d), Y(d)2, W∗Y(d),1{Y(d)∈ F},(r∗
d)2(S10)
converge in probability to their conditional population moments givenZ=j. Stratum averages have
the same property for quantities depending only on the baseline profile. Writing ¯W∗
t,j,dand ¯W∗
t,jfor
the cell and stratum means ofW∗, respectively, we also have
¯W∗
t,j,d−ωj=O p(N−1/2
t), ¯W∗
t,j−ωj=O p(N−1/2
t),1
NtX
s≤tX
i 
∥W∗
is∥2+Y2
is
=O p(1).(S11)
The same empirical conclusions hold forREGand deterministicZSwith their corresponding popu-
lation adjustments and residuals. ForZS, finite second moments suffice.
Proof of Lemma S3.We first prove that the population prediction has a finite fourth moment. For
each stratumj, Eq. (S5) gives
E{|f∗
d(V)|4|Z=j}=ZZ
Eζ[ζd(v;o 1, . . . , o M)]MY
m=1Pλ
j,d(dom|v)4
dPV,j(v)
≤Z Z
Eζ|ζd(v;o 1, . . . , o M)|4MY
m=1Pλ
j,d(dom|v)dP V,j(v).
The inequality applies Jensen’s inequality to the prediction randomness and the eligible demon-
stration records. Thus it suffices to bound the last integral, which averages the single-prompt
output’s fourth moment over eligible records and incoming profiles in stratumj. We first bound
the corresponding integral for unscreened records, then use the retrieval density bound to handle
eligibility.
Under the population sampling law,V, O 1, . . . , O Mare independent. Conditioning each on its
own stratum therefore gives
P{V∈dv, O 1∈do 1, . . . , O M∈do M|Z=j, Z Om=j, m= 1, . . . , M}
=P(V∈dv|Z=j)MY
m=1P(O m∈do m|ZOm=j)
=PV,j(dv)MY
m=1Pj,d(dom).
Given the profile and demonstration records,E ζaverages the remaining prediction randomness.
Iterated expectation under the product law above gives the first equality below. Dividing by the
12

conditioning probabilitypM+1
j>0 gives the second.
Z Z
Eζ|ζd(v;o 1, . . . , o M)|4MY
m=1Pj,d(dom)dP V,j(v)
=E
|ζd(V;O 1, . . . , O M)|4|Z=j, Z Om=j, m= 1, . . . , M
=Eh
|ζd(V;O 1, . . . , O M)|41(Z=j)QM
m=11(ZOm=j)i
pM+1
j
≤p−(M+1)
j E|ζd(V;O 1, . . . , O M)|4<∞.(S12)
The inequality drops the indicators from the nonnegative integrand, and finiteness follows from
Assumption 3(c). For the stratum-specific calculations below,E O1:M,ζaverages overMindependent
unscreened records with lawP j,dand the prediction randomness, leavingvfixed.
Retrieval replaces the unscreened demonstration law byPλ
j,d(· |v). Substituting the density
ratios from Eq. (S4) into the nonnegative fourth-moment integral gives
Z Z
Eζ|ζd(v;o 1, . . . , o M)|4MY
m=1Pλ
j,d(dom|v)dP V,j(v)
=Z Z
Eζ|ζd(v;o 1, . . . , o M)|4(MY
m=1aλ(v, o m)
pλ,j(v))MY
m=1Pj,d(dom)dP V,j(v)
≤p−M
minZ
EO1:M,ζ|ζd(v;O 1, . . . , O M)|4dPV,j(v)<∞.(S13)
Equation (S13) bounds the integral in the opening display, provingE{|f∗
d(V)|4|Z=j}<∞.
Since the number of strata is finite,
E|f∗
d(V)|4=X
jpjE{|f∗
d(V)|4|Z=j}<∞.
The definitions ofW∗andr∗
dnow transfer these prediction moments to the regression quantities.
Squaring∥W∗∥2=∥X∥2+P
d|f∗
d(V)|2and applying Cauchy–Schwarz gives the first bound below.
Applying|P3
u=1xu|4≤27P3
u=1|xu|4to Eq. (S6) gives the second, with fixed means and slopes
absorbed intoC 0,
∥W∗∥4≤C 0 
∥X∥4+X
d|f∗
d(V)|4!
,|r∗
d|4≤C 0 
1 +|Y(d)|4+∥W∗∥4
.
Assumption 1 supplies the fourth moments ofXandY(d). Together with the bound forf∗
d, these
inequalities implyE∥W∗∥4<∞andE|r∗
d|4<∞.
The fourth-moment bounds make the quantities in Eq. (S10) square-integrable. For the adjust-
13

ment products, Cauchy–Schwarz gives
∥W∗W∗⊤∥2≤ ∥W∗∥4,E∥W∗Y(d)∥2≤ 
E∥W∗∥4E|Y(d)|41/2<∞.
Lemma S2 therefore gives their cell-average limits. Its baseline version gives the stratum limits for
functions ofW∗. Applied toW∗itself, these two versions also give theO p(N−1/2
t) mean bounds in
Eq. (S11).
For the remaining empirical second-moment bound, decompose the full-sample average over the
stratum–arm cells. On the event that all cell counts are positive,
1
NtX
s≤tX
i(∥W∗
is∥2+Y2
is) =X
j,dNt,j,d
Nt

1
Nt,j,dX
s≤tX
i1(Zis=j, D is=d)(∥W∗
is∥2+Y2
is)

.
Each term in braces isO p(1) by the cell-average limits. The weights are nonnegative and sum
to one, so the full average isO p(1). Lemma S2 makes the positive-count event have probability
tending to one.
ForREG,W∗=W=X, and Assumption 1 supplies the fourth moments used in the preceding
argument.
For deterministicZS, the stored vector is already a fixed function of the profile, soWZS,∗=WZS.
WithωZS
j=E(WZS|Z=j), the finite covariance matrix ΣZS
W,jin Assumption 1 gives
E(∥WZS∥2|Z=j) = tr(ΣZS
W,j) +∥ωZS
j∥2<∞.
Since there are finitely many strata,E∥WZS∥2<∞. No fourth-moment condition on the zero-shot
predictions is needed. TheZSresidual defined by Eq. (S6) satisfies
E{(rZS,∗
d)2|Z=j} ≤C 0
1 +E{|Y(d)|2+∥WZS∥2|Z=j}
<∞,
E{∥WZSY(d)∥ |Z=j} ≤
E(∥WZS∥2|Z=j)E{|Y(d)|2|Z=j}1/2<∞.
These second moments makeWZSWZS⊤,WZSY(d), and (rZS,∗
d)2integrable. The integrable assertion
of Lemma S2 therefore gives their cell-average limits. The same finite-cell argument used for LEAP
gives the empirical second-moment bound in Eq. (S11). The outcome and risk limits follow directly
from the lemma applied toY(d),Y(d)2, and1{Y(d)∈ F}.
The adjustment and residual are square-integrable by the preceding bounds. Applying Lemma S2
toWZSandrZS,∗
dtherefore gives the stated mean rates and the centered residual-sum bound in
Eq. (S9). Its baseline version gives the corresponding stratum mean rate.
14

S3 Stability of the LEAP adjustment
We prove adjustment stability by separating the prediction error into replication variability and
error from the finite historical pool. Exploration and fallback predictions are handled separately
because they need not converge individually. Throughout this section, Assumptions 1–3 hold.
To isolate replication variability, average over demonstration sampling, prompt ordering, and
numerical randomness while holding the history and profile fixed. For a post-exploration participant
with|A it(d)| ≥M, set
mit,d=E{eYit(d)| H t−1, Vit,Kit(d)}.
Then
eYit(d)−f∗
d(Vit) =eYit(d)−m it,d|{z}
εit,d+m it,d−f∗
d(Vit)|{z }
hit,d.(S14)
The replication errorε it,darises from usingBrandom predictions from the fixed historical pool.
The historical-pool errorh it,dcompares the mean prediction from that pool withf∗
d, which averages
independent demonstrations from the eligible population in Eq. (S5).
Setε it,d=hit,d= 0 whent≤Tinitor|A it(d)|< M. We will prove the two bounds
E|εit,d|2≤C0
B,E|h it,d|2≤C0
1 +N t−1.
The first bound will follow from averagingBconditionally independent predictions once we control
the single-prediction variance. The second requires comparing the mean prediction from the adap-
tive historical pool with the population mean. Thus the two bounds depend on different sample
sizes,BandN t−1.
To account separately for exploration and fallback, let
Eit=1{t≤Tinitor fewer thanMrecords are similarity-eligible for at least one arm}.
We will show that the total squared error onE it= 1 has bounded expectation. Combining this
contribution with the two error bounds gives the following result, which implies Lemma 1.
Lemma S4(Prefix mean-square stability).Under Assumptions 1–3, every growing prefix satisfies
E

1
NtX
s≤tX
i∥Wis−W∗
is∥2

≤C0
B+C0(1 + logN t)
Nt=o(1).(S15)
We first control eligible-pool counts and prediction moments, then establish the two error
bounds. Section S3.4 combines them over a growing trial prefix to prove Lemma S4.
Section S6.1 later combines these separate bounds with average allocation stabilization to justify
15

replacingWbyW∗at theN−1/2scale required for inference.
S3.1 Eligible demonstration counts
Both error bounds require control of the eligible-pool size. Each historical participant has a con-
ditional probability bounded away from zero of contributing an eligible record. We use this bound
to show that the probability of an eligible count below a fixed fraction of the historical sample size
decreases exponentially, even under adaptive allocation. Fix a stratumj, armd, and incoming pro-
filevin stratumj. Index participants chronologically and use the demonstration-record notation
Oℓ= (V ℓ, Yℓ(d)) for participantℓ. Define the eligibility indicator and accumulated count by
Aλ
ℓ(v) =1(Z ℓ=j, D ℓ=d)a λ(v, O ℓ), c s(v) =X
ℓ≤sAλ
ℓ(v).
ThusAλ
ℓ(v) = 1 requires membership in stratumj, assignment to armd, and similarity tovof at
leastλ. The countc s(v) is the number of such records among the firstsparticipants. Whenever
Aλ
ℓ(v) = 1, the potential outcome inO ℓis observed. Products multiplied by this indicator are
defined as zero when it vanishes.
The next lemma controls both the number of eligible records and functions of their contents.
Takingg≡1 gives the inclusion probability. Centered choices ofgand their squares will later give
martingale differences and second-moment bounds for prediction errors.
Lemma S5(Eligible records and counts).Under Assumptions 1–3, fixj, d. ForP V,j-almost every
vand any nonnegative measurable functiongfixed givenG ℓ−1,
E{Aλ
ℓ(v)g(O ℓ)| G ℓ−1}=p jbeℓ,j,dpλ,j(v)Z
g(o)Pλ
j,d(do|v).(S16)
The identity also holds for signedgwithE{Aλ
ℓ(v)|g(O ℓ)|}<∞. There exist constants0< a <
pjδpmin/4,c >0, andC 0<∞such that, uniformly overs≥0andP V,j-almost everyv,
P{cs(v)< as} ≤e−cs,P{c s(v)< M} ≤C 0e−cs.(S17)
Proof of Lemma S5.GivenG ℓ−1, the functiongand allocation probabilitybe ℓ,j,dare fixed. The
stage product law (S3) makes assignment within stratumjindependent of the current profile and
potential outcomes. Fresh enrollment gives stratum probabilityp jand conditional record lawP j,d.
Integrating first over assignment and then over the record therefore gives
E{Aλ
ℓ(v)g(O ℓ)| G ℓ−1}=be ℓ,j,dE{1(Z ℓ=j)a λ(v, O ℓ)g(O ℓ)| G ℓ−1}
=pjbeℓ,j,dZ
aλ(v, o)g(o)dP j,d(o)
=pjbeℓ,j,dpλ,j(v)Z
g(o)Pλ
j,d(do|v).
16

The last equality usesa λ(v, o)P j,d(do) =p λ,j(v)Pλ
j,d(do|v) from Eq. (S4). It expresses the integral
over eligible records as their probability multiplied by the conditional mean ofg.
For counts, takeg≡1. SinceR
1Pλ
j,d(do|v) = 1, Eq. (S16) gives the probability that participant
ℓcontributes an eligible record,
P{Aλ
ℓ(v) = 1| G ℓ−1}=p jbeℓ,j,dpλ,j(v)≥p jδpmin>0.
The lower bound usesbe ℓ,j,d≥δfrom Assumption 2 andp λ,j(v)≥p minfrom Eq. (S4). We convert
this bound into a bound on the probability of a small pool usinge−θcs(v), which is large when the
count is small. Forθ >0, the binary-valued indicator satisfies
E{e−θAλ
ℓ(v)| Gℓ−1}= 1−(1−e−θ)P{Aλ
ℓ(v) = 1| G ℓ−1} ≤1−p jδpmin(1−e−θ).
Sincec ℓ(v) =c ℓ−1(v)+Aλ
ℓ(v) andc ℓ−1(v) isG ℓ−1-measurable, iterated conditional expectation gives
the recursion
Ee−θcℓ(v)=Eh
e−θcℓ−1(v)E{e−θAλ
ℓ(v)| Gℓ−1}i
≤ {1−p jδpmin(1−e−θ)}Ee−θcℓ−1(v).
Iterating fromc 0(v) = 0 yields
Ee−θcs(v)≤{1−p jδpmin(1−e−θ)}s.
We now use this moment bound to show thatc s(v) is unlikely to fall below a fixed fraction of
s. Takeθ= 1 and choose
0< a <pjδpmin
4, c=p jδpmin(1−e−1−1/2)>0.
The exponentcis positive because 1−e−1>1/2. This choice also applies to the prediction-moment
bounds below.
Becausex7→e−xis decreasing, a small count corresponds to a large value ofe−cs(v). Applying
Markov’s inequality to this nonnegative random variable with thresholde−asgives
P{cs(v)< as}=P{e−cs(v)> e−as} ≤Ee−cs(v)
e−as=easEe−cs(v).
We next substitute the preceding moment bound withθ= 1. Using 1−x≤e−xwithx=
pjδpmin(1−e−1) then gives
easEe−cs(v)≤eas{1−p jδpmin(1−e−1)}s
≤exp{as−p jδpmin(1−e−1)s}
= exp
−{p jδpmin(1−e−1)−a}s
.
17

Finally, the choicea < p jδpmin/4< p jδpmin/2 makes the coefficient in the last exponent satisfy
pjδpmin(1−e−1)−a≥p jδpmin(1−e−1−1/2) =c.
Thus the last exponential is at moste−cs, proving the first bound in Eq. (S17).
To bound the probability of having fewer thanMrecords, observe thatM≤aswhenever
s≥M/a. Hence
P{cs(v)< M} ≤P{c s(v)< as} ≤e−cs, s≥M/a.
Fors < M/a, choosingC 0≥ecM/agivesC 0e−cs≥1, which bounds any probability. Thus the
second bound in Eq. (S17) holds for everys≥0.
The argument uses only the conditional inclusion probabilities and therefore allows dependence
among the inclusion indicators. In particular, the bounds hold at the completed-stage prefixes
s=N t−1.
S3.2 Prediction moments and replication error
Lemma S5 makes small pools rare. To control their contribution to prediction error, we also need
a moment bound uniform in trial size after averaging over histories and profiles. The same bound
controls the variance of theB-replicate average.
Lemma S6(Prediction moments and replication error).Under Assumptions 1–3, for every arm
d, post-exploration staget, and replicate1≤b≤B,
Eh
1{|A it(d)| ≥M}| eYit,b(d)|4i
≤C 0,
withC 0uniform overN, t, i, b. The stored adjustment vectors satisfy
sup
N,t,iE∥W it∥4<∞.(S18)
For the replication error defined in Eq.(S14), including its zero extension during exploration and
shortages,
E(εit,d| Ht−1, Vit,Kit(d)) =0,E|ε it,d|2≤C 0/B.(S19)
Proof of Lemma S6.We first bound the fourth moment of one prediction, then use conditional
independence to obtain the 1/Breplication bound. At a post-exploration stage, writes=N t−1.
For a fixed history and profilevwithc s(v)≥M, uniform subset sampling gives
E{|eYit,b(d)|4| Ht−1, Vit=v}
=cs(v)
M−1X
I⊆{1,...,s}
|I|=M Y
ℓ∈IAλ
ℓ(v)!
Eζ|ζd(v; (O ℓ)ℓ∈I)|4,
18

whereIis a set ofMhistorical participant indices andE ζaverages prompt ordering and LLM
randomness. The product of indicators removes every ineligible subset, so the denominator remains cs(v)
M
, the number of eligible subsets. Writing the sum over allshistorical participants does not
change the sampling rule.
Take the fixed positive constantafrom Lemma S5. We separate the rangesas≥2Mand
as <2Maccording to the total historical sample sizes.
Larger historical samples withas≥2M.Within this range, we distinguish two cases according
to the eligible countc s(v).
Case 1.c s(v)≥as(a sufficiently large eligible pool). We bound the sampling denominator below.
For 1≤r≤M,cs(v)
r
=1
r!r−1Y
u=0{cs(v)−u} ≥(as/2)r
r!.
Each factor is at leastas−M+ 1≥as/2. In particular, the number of size-Mhistorical subsets
divided by the sampling denominator satisfies
 s
M
 cs(v)
M≤sM/M!
(as/2)M/M!=2
aM
.
BecauseaandMare fixed, this ratio is bounded uniformly ins.
Settingr=Mand taking reciprocals gives
cs(v)
M−1
≤M!
(as/2)M.
In the numerator, drop the assignment and similarity indicators but retain the stratum indicators.
The contribution of this case to the fourth moment is therefore bounded by the expectation of
M!
(as/2)MX
I⊆{1,...,s}
|I|=M Y
ℓ∈I1{Z ℓ=j}!
Eζ|ζd(v; (O ℓ)ℓ∈I)|4.(S20)
For any fixed subsetI, independent population tuples give
E" Y
ℓ∈I1{Z ℓ=j}!
Eζ|ζd(v; (O ℓ)ℓ∈I)|4#
=pM
jEO1:M,ζ|ζd(v;O 1, . . . , O M)|4,
where the records on the right are i.i.d. fromP j,d. The factorpM
jis the probability that allM
records belong to stratumj. Conditional on this event, their joint law isP⊗M
j,d. There are s
M
subsets in the sum, and
M!
(as/2)Ms
M
pM
j≤2pj
aM
.
Thus the large-count contribution is at mostC 0EO1:M,ζ|ζd(v;O 1, . . . , O M)|4. Here and below,C 0is
19

independent ofv. The prediction moment may depend onvand is integrable overP V,jby Eq. (S12).
Case 2.M≤c s(v)< as(a smaller eligible pool). There is at least one eligible subset, so cs(v)
M−1≤1. The resulting sum contains expectations of the form
E"
1{M≤c s(v)< as} Y
ℓ∈IAλ
ℓ(v)!
Eζ|ζd(v; (O ℓ)ℓ∈I)|4#
.
The event{c s(v)< as}and the output both depend on the historical records, so their expectations
cannot be factored using the count bound alone. We construct a lower count and delete the indices
inIto obtain an event independent of (O ℓ)ℓ∈I.
We represent the randomization equivalently by generating, for each participant, a fresh seed
υℓ∼Uniform(0,1) independently of the past, current population tuples, and stored predictions.
Assign armdwheneverυ ℓ∈[(d−1)δ, dδ), and partition [Kδ,1) into pieces of lengthsbe ℓ,Zℓ,d−δ.
These lengths are nonnegative and sum to 1−Kδ. Independence of the seeds gives
Pn
Dit=aifor alli| H t−1,{(V it, Yit(1), . . . , Y it(K))} i,{eYit(d)} i,do
=Y
i{δ+ (be t,Zit,ai−δ)}=Y
ibet,Zit,ai.
This is the assignment law (S2). To preserve the full history law, first draw the population tuples
and stored predictions from their original conditional law, then generate assignments with these
seeds. Draw the remaining recorded quantities, including replicate sets and outputs, from their
original conditional law given the history, current tuples, stored predictions, and assignments.
Each stage then has its original joint law, and induction preserves the law through every stage.
The fixed intervals give the required lower count,
Fs(v) =X
ℓ≤s1{Z ℓ=j, υ ℓ∈[(d−1)δ, dδ)}a λ(v, O ℓ)≤c s(v), F s(v)∼Binomial{s, p jδpλ,j(v)}.
Falling in this fixed interval guarantees assignment to armd, although the remaining interval can
also produce that assignment. ThusF s(v) counts only a subset of the records counted byc s(v).
For fixedv, each auxiliary indicator depends only on its participant’s tuple and seed. Independent
enrollment and fresh seeds make these indicators independent, with common success probability
pjδpλ,j(v), giving the binomial law.
To separate the count event from a particular prediction moment, exclude theMparticipants
in its index setIand define
Fs,−I(v) =X
ℓ≤s
ℓ/∈I1{Z ℓ=j, υ ℓ∈[(d−1)δ, dδ)}a λ(v, O ℓ).
20

The count uses only tuples and seeds outside the participant index setI. For fixedv,
Fs,−I(v)⊥ ⊥(O ℓ)ℓ∈I,{c s(v)< as} ⊆ {F s(v)< as} ⊆ {F s,−I(v)< as}.
Deleting participants reduces the count and enlarges the below-threshold event. Unlike the original
event, the last event is independent of the records inI, so it can be used to separate the event
probability from the prediction moment.
The deleted count satisfies
Fs,−I(v)∼Binomial{s−M, p jδpλ,j(v)}, p jδpλ,j(v)≥p jδpmin.
Fors≥2M, the choicea < p jδpmin/4 givesas≤p jδpmin(s−M)/2. Markov’s inequality applied
toe−Fs,−I(v)then yields
P{F s,−I(v)< as} ≤eas{1−p jδpmin(1−e−1)}s−M
≤exp{−p jδpmin(1−e−1−1/2)(s−M)} ≤C 0e−cs,
where 0< c≤p jδpmin(1−e−1−1/2) by the choice in the proof of Lemma S5. The constantC 0
absorbs the fixed factor in the exponent and the finitely manys <2M. To bound the original
small-pool contribution, drop the assignment and similarity indicators and enlarge{c s(v)< as}to
{Fs(v)< as}. Enlarging it further to{F s,−I(v)< as}allows the probability and output moment
to factor,
E" Y
ℓ∈I1{Z ℓ=j}!
Eζ|ζd(v; (O ℓ)ℓ∈I)|41{F s(v)< as}#
≤P{F s,−I(v)< as}pM
jEO1:M,ζ|ζd(v;O 1, . . . , O M)|4.
Summing over the s
M
subsets and applying the exponential bound gives
E
X
|I|=M Y
ℓ∈I1{Z ℓ=j}!
Eζ|ζd(v; (O ℓ)ℓ∈I)|41{F s(v)< as}

≤C0(1 +s)Me−csEO1:M,ζ|ζd(v;O 1, . . . , O M)|4.
Since sups≥0(1 +s)Me−cs<∞, the small-pool contribution is bounded by a constant times the
same population fourth moment as in Case 1.
Smaller historical samples withas <2M.Heres <2M/a, so we control the number of
subsets rather than the probability of a small eligible pool. Ifs < M, thenc s(v)≤s < Mand the
contribution is zero. ForM≤s <2M/a, onc s(v)≥M,
cs(v)
M−1
≤1,s
M
≤sM
M!≤(2M/a)M
M!.
21

Apply the first bound to the conditional fourth-moment formula at the start of the proof. Dropping
the assignment and similarity indicators, and then the event{c s(v)≥M}, bounds its expected
contribution by
E
X
I⊆{1,...,s}
|I|=M Y
ℓ∈I1{Z ℓ=j}!
Eζ|ζd(v; (O ℓ)ℓ∈I)|4

=s
M
pM
jEO1:M,ζ|ζd(v;O 1, . . . , O M)|4
≤(2Mp j/a)M
M!EO1:M,ζ|ζd(v;O 1, . . . , O M)|4
≤C0EO1:M,ζ|ζd(v;O 1, . . . , O M)|4.
The equality uses the same stratum-conditioning argument as Case 1. The coefficient is bounded
becauseaandMare fixed, and the remaining moment is integrable overP V,jby Eq. (S12).
Combining the bounds.The two historical-sample ranges cover everys. Combining their bounds
and integrating overP V,jcontrols the single-prediction fourth moment. In particular, withs=N t−1
and uniformly overN, post-exploration stages, participants, and 1≤b≤B N,
Eh
1{Z it=j, c s(Vit)≥M}| eYit,b(d)|4i
≤C 0Z
EO1:M,ζ|ζd(v;O 1, . . . , O M)|4dPV,j(v)<∞.(S21)
The replicate bound also controls the stored aggregate. Jensen’s inequality gives
1
BBX
b=1eYit,b(d)4
≤1
BBX
b=1|eYit,b(d)|4.
Thus Eq. (S21) bounds the aggregate’s fourth moment uniformly for everyB Nafter exploration
when|A it(d)| ≥M. During exploration or a shortage, Eq. (S1) directly bounds the single stored
output, with retrieved context when used. Together withE∥X∥4<∞and fixedK, these bounds
prove Eq. (S18).
Replication error.Assumption 3(b) makes theBreplicate pairs conditionally i.i.d. given the
history and current profile. Their centered outputs have zero cross-covariances, so the variance of
their average is the single-output variance divided byB. Fort > Tinit, integrating this conditional
variance gives
E|εit,d|2=1
BEh
1{|A it(d)| ≥M}Var{ eYit,1(d)| H t−1, Vit,Kit(d)}i
≤1
BEh
1{|A it(d)| ≥M}| eYit,1(d)|2i
≤1
Bn
Eh
1{|A it(d)| ≥M}| eYit,1(d)|4io1/2
≤C0
B.
22

The first inequality bounds variance by the second moment, the second uses Cauchy–Schwarz, and
the last follows from Eq. (S21) summed over strata. The indicator1{t > Tinit,|A it(d)| ≥M}
is measurable givenH t−1, Vit,Kit(d), so settingε it,d= 0 when this indicator is zero also preserves
conditional centering.
S3.3 Historical-pool error
With replication error controlled, we turn toh it,d, the difference between the mean prediction from
the historical pool and the population mean. The following lemma bounds this difference after
averaging over an independent profile.
Lemma S7(Sampling bound for an adaptive demonstration pool).Under Assumptions 1–3, fix
j, dand a post-exploration stage, withs=N t−1completed historical participants. For a profilevin
stratumj, letc s(v)count their similarity-eligible records assigned to armdin stratumj, and write
these records aso 1, . . . , o cs(v). Forc s(v)≥M, define
Us(v) =cs(v)
M−1 X
1≤r 1<···<r M≤cs(v)Eζ[ζd(v;o r1, . . . , o rM)].
ThusU s(v)averages over all size-Msubsets of the realized eligible pool, prompt ordering, and LLM
randomness, holding the pool andvfixed. SetU s(v) =f∗
d(v)whenc s(v)< M. Then
EZ
|Us(v)−f∗
d(v)|21{cs(v)≥M}dP V,j(v)≤C0
1 +s.
The profile is independent of the historical pool, and the outer expectation averages over that pool.
Consequently, the historical-pool error in Eq.(S14)satisfies
E|hit,d|2≤C0
1 +N t−1.(S22)
The zero extension ofh it,dmakes this bound valid during exploration and shortages as well.
Proof of Lemma S7.We expressU s(v)−f∗
d(v) as centered sums and bound their second moments
by martingale orthogonality. The count bound in Lemma S5 then controls the random denominator,
yielding the 1/(1 +s) rate. Fixvand use the historical records, eligibility indicators, and counts
from Section S3.1. Onc s(v)≥M, the formula forU s(v) in Lemma S7 can be written over all
historical indices by inserting the eligibility indicators,
Us(v) =cs(v)
M−1 X
1≤ℓ1<···<ℓ M≤s MY
u=1Aλ
ℓu(v)!
Eζ[ζd(v;O ℓ1, . . . , O ℓM)].
Centered components.We decompose the prediction kernel into components whose conditional
means vanish when the latest historical record is integrated out. This centering will remove cross
23

terms between increments at different historical indices when we bound the squared sums. Equa-
tion (S16) gives this property for an integrablegfixed givenG ℓ−1,
Z
g(o)Pλ
j,d(do|v) = 0 almost surely =⇒E{Aλ
ℓ(v)g(O ℓ)| G ℓ−1}= 0.
We construct the centered components by subtracting population averages. Writek rfor the order-
rcomponent, keepingh it,dfor the historical-pool error in Eq. (S14). For almost everyvand
r= 1, . . . , M, define
kr(v;o 1, . . . , o r) =X
I⊆{1,...,r}(−1)r−|I|Z
Eζ[ζd(v;o I,o′)]M−|I|Y
m=1Pλ
j,d(do′
m|v).(S23)
Hereo Icollects the records indexed byIin increasing order, ando′= (o′
1, . . . , o′
M−|I|) denotes
the remaining demonstration records. Each term holdso Ifixed and averageso′after averaging
prediction randomness. An integral over zero records leaves its integrand unchanged. ForI=∅,
the integral isf∗
d(v), so its signed contribution is (−1)rf∗
d(v).
Forr= 1, bothvando 1are fixed, while the otherM−1 records are averaged over the eligible
population. Subtracting the full population mean gives
k1(v;o 1) =Z
Eζ[ζd(v;o 1, o2, . . . , o M)]MY
m=2Pλ
j,d(dom|v)−f∗
d(v).
Averaging overo 1givesR
k1(v;o 1)Pλ
j,d(do1|v) =f∗
d(v)−f∗
d(v) = 0 by Eq. (S5). For largerr, the
alternating sum removes the effects of lower-order subsets. Inclusion–exclusion gives
Eζ[ζd(v;o 1, . . . , o M)]−f∗
d(v) =MX
r=1X
I⊆{1,...,M}
|I|=rkr(v;o I).(S24)
The outer sum adds all subsets at every order. For example, whenM= 3, its order-two terms
arek 2(v;o 1, o2),k 2(v;o 1, o3), andk 2(v;o 2, o3). The alternating signs are already included in the
definition of each component.
For an argumento m, pair each subsetInot containingmwithI∪ {m}. Integrating overo m
turns the latter term into the former. Their signs are opposite, so
Z
kr(v;o 1, . . . , o r)Pλ
j,d(dom|v) =0, m= 1, . . . , r.(S25)
To use martingale orthogonality, these centered components must also be square-integrable. Equa-
tion (S23) has one term for each of the 2rsubsets of{1, . . . , r}, and|P2r
k=1xk|2≤2rP2r
k=1|xk|2.
24

Conditional Jensen bounds each integrated square by the full prediction second moment, so
Z
|kr(v;o 1, . . . , o r)|2rY
m=1Pλ
j,d(dom|v)≤4rZEζ[ζd(v;o 1, . . . , o M)]2MY
m=1Pλ
j,d(dom|v)
≤4rZ
Eζ|ζd(v;o 1, . . . , o M)|2MY
m=1Pλ
j,d(dom|v).
By Cauchy–Schwarz and Eq. (S13), the right side is integrable overP V,j. The centered components
therefore have finite second moments after integration over the incoming profile. They are jointly
measurable because they integrate the fixed measurable output rule againstPλ
j,d(· |v). Define them
arbitrarily on the null sets where these integrals are undefined.
Connecting the components to the target error.To use the decomposition inU s(v), we first
check that it holds for the eligible records in the trial history. The population decomposition and
centering identities can fail only on record combinations with population probability zero. For a
fixed historical tuple, apply Eq. (S16) from the latest record backwards, bounding each allocation
probability by one. This bounds the probability that the tuple is eligible and an identity fails by
a finite multiple of the corresponding population probability, which is zero. Tonelli’s theorem then
allows us to exchange expectation over the history and integration overv. Thus, almost surely, the
identities hold forP V,j-almost everyv, simultaneously for all eligible historical tuples and prefixes
because there are only countably many of them.
For each orderr, collect the centered components over eligible historical subsets in
Tr,s(v) =X
1≤ℓ1<···<ℓ r≤s rY
u=1Aλ
ℓu(v)!
kr(v;O ℓ1, . . . , O ℓr).
Substitute Eq. (S24) into the definition ofU s(v). Each eligible size-rsubset can be completed to
a size-Msubset by choosingM−rrecords from the remainingc s(v)−r. It therefore appears cs(v)−r
M−r
times in the average, with weight
 cs(v)−r
M−r
 cs(v)
M= M
r
 cs(v)
r.
Thus, onc s(v)≥M,
Us(v)−f∗
d(v) =MX
r=1 M
r
 cs(v)
rTr,s(v).(S26)
Taking the square and using|PM
r=1xr|2≤MPM
r=1|xr|2gives
|Us(v)−f∗
d(v)|2≤MMX
r=1( M
r
 cs(v)
r)2
|Tr,s(v)|2.
25

We therefore first bound the second moments ofT r,s(v) and then control the random denominators
by separating large and small eligible pools.
Second moments of the centered sums.We first transfer the population second-moment bound
to actual historical records. For fixed indicesℓ 1<···< ℓ r, apply Eq. (S16) to the latest record,
holding the earlier masked records fixed,
E" rY
u=1Aλ
ℓu(v)!
|kr(v;O ℓ1, . . . , O ℓr)|2#
=pjpλ,j(v)E" r−1Y
u=1Aλ
ℓu(v)!
beℓr,j,d×Z
|kr(v;O ℓ1, . . . , O ℓr−1, o)|2Pλ
j,d(do|v)
.
The integrand is nonnegative, so replacingbe ℓr,j,dby one gives an upper bound and removes the
allocation factor, which may depend on the earlier records. Ifr >1, we apply the same conditional-
expectation identity toO ℓr−1and continue backwards. Each step contributes a factorp jpλ,j(v) and
replaces one historical record by an integral underPλ
j,d(· |v). After allrsteps,
E" rY
u=1Aλ
ℓu(v)!
|kr(v;O ℓ1, . . . , O ℓr)|2#
≤{p jpλ,j(v)}rZ
|kr(v;o 1, . . . , o r)|2rY
m=1Pλ
j,d(dom|v).(S27)
We will show that centering bounds the second moment of the entire sum by the same bound
multiplied by the number of size-rsubsets,
E|Tr,s(v)|2≤{p jpλ,j(v)}rs
rZ
|kr(v;o 1, . . . , o r)|2rY
m=1Pλ
j,d(dom|v).(S28)
We use the zero integral in Eq. (S25) to obtain conditionally centered increments even though
the pool is adaptive. Group the terms ofT r,s(v) by their last indexℓ r, so that Eq. (S16) can
integrate the newest record conditional on the earlier ones. The increment at participantℓis
Tr,ℓ(v)−T r,ℓ−1(v) =Aλ
ℓ(v)X
1≤ℓ1<···<ℓ r−1<ℓ r−1Y
u=1Aλ
ℓu(v)!
kr(v;O ℓ1, . . . , O ℓr−1, Oℓ).
Forr= 1 the right side isAλ
ℓ(v)k 1(v;O ℓ). The earlier masked records areG ℓ−1-measurable. The
historical-record identity (S16) and the zero integral (S25) in the last argumentm=rgive
E{T r,ℓ(v)−T r,ℓ−1(v)| G ℓ−1}=0.
The increments areG ℓ-measurable because each nonzero summand contains only eligible arm-d
records with observed outcomes. Their square integrability follows from Eq. (S27) and the finite
26

number of summands. Thus they are martingale differences and are orthogonal acrossℓ, by the
argument in Lemma S1 applied toG ℓ.
We prove Eq. (S28) by induction for any symmetric square-integrable kernel centered in each
argument, and then apply the result tok r. At order one, centering makes the increments orthogonal,
while Eq. (S16) bounds each squared increment. Written fork 1, this bound is
E|Aλ
ℓ(v)k 1(v;O ℓ)|2≤pjpλ,j(v)Z
|k1(v;o)|2Pλ
j,d(do|v).
Summing the orthogonal increments gives the order-one bound,
E|T1,s(v)|2≤pjpλ,j(v)sZ
|k1(v;o)|2Pλ
j,d(do|v).
Suppose the order-(r−1) bound holds for every symmetric square-integrable function centered
in each argument. ForPλ
j,d(· |v)-almost everyo, the functionk r(v;·, o) has these properties in its
firstr−1 arguments. Integrating the actual last record conditional on the earlier history, bounding
its allocation probability by one, and applying the induction hypothesis gives
E|Tr,ℓ(v)−T r,ℓ−1(v)|2
≤pjpλ,j(v)Z
EX
1≤ℓ1<···<ℓ r−1<ℓ r−1Y
u=1Aλ
ℓu(v)!
kr(v;O ℓ1, . . . , O ℓr−1, o)2
Pλ
j,d(do|v)
≤{p jpλ,j(v)}rℓ−1
r−1Z
|kr(v;o 1, . . . , o r)|2rY
m=1Pλ
j,d(dom|v).
SinceT r,0= 0, summing the orthogonal increments and usingPs
ℓ=1 ℓ−1
r−1
= s
r
yields
E|Tr,s(v)|2=sX
ℓ=1E|Tr,ℓ(v)−T r,ℓ−1(v)|2≤ {p jpλ,j(v)}rs
rZ
|kr(v;o 1, . . . , o r)|2rY
m=1Pλ
j,d(dom|v).
This proves Eq. (S28).
Bounding the historical-pool error.We now return to Eq. (S26) and separate the historical-
sample ranges as in Lemma S6.
Larger historical samples withas≥2M.Within this range, we distinguish two cases according to
the eligible countc s(v).
Case 1.c s(v)≥as. The binomial-coefficient bound used before Eq. (S20) gives cs(v)
r
≥(as/2)r/r!
for every 1≤r≤M. Applying this bound to the squared-error inequality following Eq. (S26),
then using Eq. (S28), gives
EZ
|Us(v)−f∗
d(v)|21{cs(v)≥as}dP V,j(v)
27

≤C0MX
r=1s−2rs
rZ Z
|kr(v;o 1, . . . , o r)|2rY
m=1Pλ
j,d(dom|v)dP V,j(v)≤C0
s.(S29)
Here the random denominator is bounded below before taking expectations. The final rate follows
from
s−2rs
r
≤s−r
r!≤1
s, s≥1,1≤r≤M,
together with fixedMand the integrated second-moment bound fork r.
Case 2.M≤c s(v)< as. Here we use the fourth-moment bound already proved in Lemma S6
together with the small probability of this event. First average prediction randomness and then
the uniformly sampled demonstration set. Jensen’s inequality gives, onc s(v)≥M,
|Us(v)|4≤cs(v)
M−1 X
1≤r 1<···<r M≤cs(v)Eζ|ζd(v;o r1, . . . , o rM)|4.
The right side is the conditional fourth moment of a single prediction from the historical pool.
Lemma S6, specifically Eq. (S21), bounds its integral over histories and profiles. Lemma S3 boundsR
|f∗
d(v)|4dPV,j(v). The inequality|U s−f∗
d|4≤8(|U s|4+|f∗
d|4) therefore gives
EZ
|Us(v)−f∗
d(v)|41{cs(v)≥M}dP V,j(v)≤C 0.
To control the low-count contribution, combine this fourth-moment bound with the event prob-
ability in Eq. (S17). Cauchy–Schwarz on the joint law of the history and an independent profile
with lawP V,jgives
EZ
|Us(v)−f∗
d(v)|21{M≤c s(v)< as}dP V,j(v)
≤C0Z
P{cs(v)< as}dP V,j(v)1/2
≤C 0e−cs/2.(S30)
Smaller historical samples withas <2M.Here the total historical sample size is bounded by
2M/a. The fourth-moment bound above holds for alls, so Cauchy–Schwarz gives
EZ
|Us(v)−f∗
d(v)|21{cs(v)≥M}dP V,j(v)
≤
EZ
|Us(v)−f∗
d(v)|41{cs(v)≥M}dP V,j(v)1/2
≤C 0≤C0(1 + 2M/a)
1 +s.
Absorbing the fixed factor 1 + 2M/aintoC 0gives the required rate for this range, without a
small-probability argument.
Combining the bounds.Foras≥2M, Case 1 contributes at mostC 0/sand Case 2 at mostC 0e−cs/2.
Both are bounded byC 0/(1 +s) after increasingC 0. Combining them with the smaller-history
28

bound proves
EZ
|Us(v)−f∗
d(v)|21{cs(v)≥M}dP V,j(v)≤C0
1 +s.(S31)
It remains to apply the sampling bound to the historical-pool error in Eq. (S14). For a post-
exploration participant in stratumj, takes=N t−1. Forv=V it, the count isc s(Vit) =|A it(d)|.
Uniform subset sampling makesU s(Vit) the conditional mean of each replicate and hence of their
aggregate. Therefore, on|A it(d)| ≥M,
mit,d=Us(Vit), h it,d=U s(Vit)−f∗
d(Vit).(S32)
To evaluate the integrated bound (S31) atV it, Assumption 1 gives a fresh population profile con-
ditional onH t−1. Consequently,
E
1{Z it=j, c s(Vit)≥M}|U s(Vit)−f∗
d(Vit)|2
=pjEZ
|Us(v)−f∗
d(v)|21{cs(v)≥M}dP V,j(v).
Equation (S31) bounds the right side byp jC0/(1 +s). Summing over the fixed strata proves
Eq. (S22). The zero extension ofh it,dcovers exploration and shortages.
S3.4 Mean-square stability
The remaining contribution comes from exploration and fallback. The next lemma records its total
bound, which Section S6.1 also uses to control differences in mean prediction errors.
Lemma S8(Exploration and fallback contributions).Under Assumptions 1–3, the indicatorE it
defined above satisfies
ETX
t=1X
iEit≤C 0,ETX
t=1X
iEit∥Wit−W∗
it∥2≤C 0,(S33)
uniformly overN. Both sums are thereforeO p(1).
Proof of Lemma S8.Exploration and fallback contribute a bounded total error because explo-
ration has fixed length and subsequent shortages become exponentially unlikely. The indicator
Eitis measurable givenH t−1andV itand includes both zero-shot fallback and the single-prediction
fallback under RAG. After exploration, Eq. (S17) and a union bound over the fixed cells give
P(E it= 1)≤C 0e−cN t−1. Sincen t≤¯nandN t−1≥t−1,
EX
t,iEit≤¯nTinit+C 0¯nX
t>Tinite−c(t−1)≤C 0.
Equation (S18) and Lemma S3 bound the fourth moments ofW itandW∗
it. Fort > Tinit,
29

Cauchy–Schwarz therefore gives the per-observation bound
E{E it∥Wit−W∗
it∥2} ≤P(E it= 1)1/2
E∥W it−W∗
it∥4	1/2≤C 0e−cN t−1/2.
Summing this bound and adding the at most ¯nTinitexploration participants yields
EX
t,iEit∥Wit−W∗
it∥2≤C0¯nTinit+C 0¯nX
t>Tinite−c(t−1)/2≤C 0.
Markov’s inequality makes both totalsO p(1). Their contribution to the average squared discrepancy
therefore vanishes, even though individual fallback predictions need not approachf∗
d.
Proof of Lemma S4.Lemmas S6, S7, and S8 control the three parts of the prediction error. We
combine these bounds over the trial prefix to prove Eq. (S15). On{E is= 0}, use the prediction
decomposition (S14) coordinatewise and∥u+v∥2≤2∥u∥2+2∥v∥2. TheX iscoordinates ofW isand
W∗
iscancel. Equations (S19) and (S22) bound the expected total contribution of the observations
withE is= 0 by
C0Nt
B+C 0X
s≤tns
1 +N s−1.
ForN s−1< ℓ≤N s, we haveℓ≤¯n(1 +N s−1). Hence
X
s≤tns
1 +N s−1≤¯nNtX
ℓ=11
ℓ≤C 0(1 + logN t).
Add the exceptional contribution, which is at mostC 0by Eq. (S33), and divide byN t. This proves
Eq. (S15). Its two terms vanish separately asB→ ∞andN t→ ∞, which is why no relative rate
between them is needed. Markov’s inequality then gives the prefix convergence in probability (25)
stated in Lemma 1.
S4 Consistency of regression quantities
Lemma S9 establishes consistency of the regression quantities used for allocation updates and
treatment effect estimation in Theorems 1 and 2. The proof combines the population moment
limits in Lemma S3 with the prefix stability bound (S15) to show that stored vectors have the
same empirical moment limits. The fit in Eq. (16) regressesYonW− ¯Wt,jseparately in each
stratum–arm cell, using data through staget. Residual variances are the cell averages of squared
fitted residuals, as in Eq. (5). For the Objective-II allocation update, the lemma also establishes
consistency of the unfavorable-outcome probabilities estimated in Eq. (10).
30

ForN t,j>0, define the empirical covariance of the stored adjustment vectors by
bΣt,W,j:=1
Nt,jX
s≤t, i
Zis=j(Wis−¯Wt,j)(W is−¯Wt,j)⊤.
Set this matrix to zero whenN t,j= 0. The divisorN t,j−1 gives the same consistency limit because
Nt,j→p∞along every growing prefix.
Lemma S9(Consistency of regression quantities).Under Assumptions 1–3, every growing prefix
satisfies
bβt,j,d→pβ∗
j,d,bα t,j,d→pµj,d,bS2
t,j,d→pS2
j,d.(S34)
The stratum proportions, adjustment covariances, unfavorable-outcome risks, marginal arm means,
and gradient ofψalso satisfy
bpt,j→ppj,bΣt,W,j→pΣW,j,bµF
t,j,d→pµF
j,d,bµ t,d→pµd,∇ψ( bµt)→p∇ψ(µ).
The same conclusions hold forREGand deterministicZS, including aREGfit to each procedure’s
own history. No allocation limit is required.
Proof of Lemma S9.Lemma S3 gives all required first and second empirical moment limits for the
population adjustment vectors. ForREGand deterministicZS, these are already the stored vectors.
For LEAP, we show that replacingW∗
isbyW ispreserves the moment limits.
From full-sample stability to cell moments.Put ∆ is=W is−W∗
is. Within this proof,⟨·⟩
denotes an empirical average over the indicated stratum or stratum–arm cell. We first transfer the
full-sample stability bound to each cell. On the eventN t,j,d/Nt≥pjδ/2,
⟨∥∆∥2⟩j,d=1
Nt,j,dX
s≤tX
i1(Zis=j, D is=d)∥∆ is∥2
≤1
Nt,j,dX
s≤tX
i∥∆is∥2
=Nt
Nt,j,d1
NtX
s≤tX
i∥∆is∥2
≤2
pjδ1
NtX
s≤tX
i∥∆is∥2.
The first inequality enlarges the numerator from the cell to the full sample, and the last uses
the lower bound on the cell proportion. By Lemma S2, this event has probability tending to
one. Equation (S15) and Markov’s inequality make the final full-sample averageo p(1). The same
argument for stratum averages usesN t,j/Nt≥pj/2 and the factor 2/p j. Together with Lemma S3,
these bounds give, for every stratum or cell average,
⟨∥∆∥2⟩=o p(1),⟨∥W∗∥2⟩+⟨Y2⟩=O p(1).
31

The regression fit depends on the adjustment means, second moments, and outcome cross
moments. Cauchy–Schwarz controls the difference in means,
∥⟨W−W∗⟩∥ ≤ ⟨∥∆∥2⟩1/2=op(1).
For the second moments, expandW=W∗+ ∆ before bounding the average,
WW⊤−W∗W∗⊤=W∗∆⊤+ ∆W∗⊤+ ∆∆⊤,
∥⟨WW⊤−W∗W∗⊤⟩∥ ≤2⟨∥W∗∥2⟩1/2⟨∥∆∥2⟩1/2+⟨∥∆∥2⟩=o p(1).
SinceWY−W∗Y= ∆Y, Cauchy–Schwarz also controls the outcome cross moment,
∥⟨WY−W∗Y⟩∥ ≤⟨∥∆∥2⟩1/2⟨Y2⟩1/2=op(1).
Thus the regression moments⟨W⟩,⟨WW⊤⟩, and⟨WY⟩have the same limits as the corresponding
moments⟨W∗⟩,⟨W∗W∗⊤⟩, and⟨W∗Y⟩computed withW∗. In particular,
¯Wt,j,d,¯Wt,j→pωj,bΣt,W,j→pΣW,j.
Slopes and intercepts.The moment limits imply slope consistency because the limiting adjust-
ment covariance is positive definite. In the (j, d) cell,
⟨WW⊤⟩ − ⟨W⟩⟨W⟩⊤→pΣW,j,⟨WY⟩ − ⟨W⟩⟨Y⟩ → pCov{W∗, Y(d)|Z=j}.
The same moment limits give the normalized Gram matrix for the regression with an intercept,
 
1 ( ¯Wt,j,d−¯Wt,j)⊤
¯Wt,j,d−¯Wt,j⟨(W− ¯Wt,j)(W− ¯Wt,j)⊤⟩!
→p 
1 0
0 Σ W,j!
≻0.
Its smallest eigenvalue converges to that of the positive definite limit, so the fitted regression is
nonsingular with probability tending to one. Since there are finitely many cells, all cell fits are
simultaneously well-defined with probability tending to one. Continuity of matrix inversion then
gives
bβt,j,d=h
⟨WW⊤⟩ − ⟨W⟩⟨W⟩⊤i−1
[⟨WY⟩ − ⟨W⟩⟨Y⟩]→ pΣ−1
W,jCov{W∗, Y(d)|Z=j}=β∗
j,d.
The intercept normal equation of the cell fit, with regressors centered at ¯Wt,j, gives
bαt,j,d=¯Yt,j,d−bβ⊤
t,j,d(¯Wt,j,d−¯Wt,j)→pµj,d.(S35)
Residual variances.To establish residual-variance consistency, we compare the fitted residuals
with the population residuals. On the observed (j, d) cell, letbε is=Yis−bαt,j,d−bβ⊤
t,j,d(Wis−¯Wt,j).
32

With the population residualr∗
is,dof Eq. (S6), the residual difference is
bεis−r∗
is,d=µj,d−bαt,j,d+bβ⊤
t,j,d(¯Wt,j−ωj)−(bβt,j,d−β∗
j,d)⊤(W∗
is−ωj)−bβ⊤
t,j,d∆is.
The preceding moment bounds give⟨∥W∗−ωj∥2⟩=O p(1) and⟨∥∆∥2⟩=o p(1). Combin-
ing these bounds with consistency of the intercepts, slopes, and adjustment means, and using
|P4
v=1av|2≤4P4
v=1|av|2, yields
⟨(bε−r∗
d)2⟩ ≤4h
|µj,d−bαt,j,d|2+∥bβt,j,d∥2∥¯Wt,j−ωj∥2
+∥bβt,j,d−β∗
j,d∥2⟨∥W∗−ωj∥2⟩+∥bβt,j,d∥2⟨∥∆∥2⟩i
=op(1).
Cauchy–Schwarz then transfers this residual-discrepancy bound to the estimated residual vari-
ance,
⟨bε2⟩ − ⟨(r∗
d)2⟩≤2⟨(r∗
d)2⟩1/2⟨(bε−r∗
d)2⟩1/2+⟨(bε−r∗
d)2⟩=o p(1).
Consequently,
bS2
t,j,d=⟨bε2⟩=⟨(r∗
d)2⟩+o p(1)→ pS2
j,d,
where Lemma S2 gives⟨(r∗
d)2⟩ →pS2
j,d<∞.
For the Objective-II allocation update,bµF
t,j,daverages bounded unfavorable-outcome indicators.
Lemma S2 therefore gives
bµF
t,j,d→pµF
j,d.
For the marginal arm means, combinebp t,j→ppjin Eq. (S8) with the intercept limit (S35).
There are finitely many strata, so continuous mapping gives
bµt,d=X
jbpt,jbαt,j,d→pX
jpjµj,d=µd.
Becauseψis continuously differentiable nearµ, this convergence makes the estimated gradient
defined with probability tending to one and gives
∇ψ(bµt)→p∇ψ(µ).
AREGfit to any procedure’s history has the same limits because each history satisfies the
fresh-enrollment and predictable-allocation conditions of Lemma S2. The preceding moment and
regression arguments therefore apply to each such history.
For the two-arm interacted fit, Section 4 gives the slope reparameterization after relabeling the
33

arms as 0,1. Evaluating both fitted arm means at ¯Wt,jyields
bτt,j=bα t,j,1−bαt,j,0,bγ t,j=bβt,j,1−bβt,j,0.(S36)
This reparameterization preserves fitted values and residual variances. Its population counterpart
isγ∗
j=β∗
j,1−β∗
j,0, the interaction coefficient in Eq. (7).
The allocation and gain proofs also need a comparison between population covariance matrices.
The next lemma shows how a larger explained outcome covariance changes the estimator variance.
Collect the slopes inβ∗
j= (β∗
j,1, . . . , β∗
j,K) and the stratum-specific means inµ j= (µ j,1, . . . , µ j,K)⊤.
LetVP(e) denote the covariance functional in Eq. (17) with procedureP’s population projections,
and write its explained outcome covariance as
HP
j=(βP,∗
j)⊤ΣP
W,jβP,∗
j.
In this notation, the covariance formula is
VP(e) =X
jpj
diag(
S2,P
j,d
ej,d)K
d=1+HP
j+ (µ j−µ)(µ j−µ)⊤
.
Lemma S10(Covariance comparison between adjustments).Consider two proceduresP,Qwith
finite second moments and well-defined population projections. PutΓ j=HQ
j−HP
j. For every
e∈ E δ,K,
S2,P
j,d−S2,Q
j,d= (Γ j)dd,VP(e)−VQ(e) =X
jpj"
diag(Γj)dd
ej,dK
d=1−Γj#
.(S37)
IfΓ j⪰0for every stratum, thenVQ(e)⪯VP(e)for every admissible allocation. This condition
holds when the adjustment space ofPis contained in that ofQ. In particular,
VZS(e)⪯VREG(e)⪯VDM(e),VLEAP(e)⪯VREG(e)⪯VDM(e).(S38)
Proof of Lemma S10.The comparison follows by tracking how additional explained outcome co-
variance reduces the residual variances. We first derive the covariance difference, then show that
it is positive semidefinite when Γ j⪰0. For each method, the projection residual is orthog-
onal to the fitted adjustment by Eq. (S7). Taking the conditional variance inY(d)−µ j,d=
rP,∗
d+ (βP,∗
j,d)⊤(WP,∗−ωP
j) therefore gives
Var{Y(d)|Z=j}=S2,P
j,d+ (HP
j)dd.
Subtracting these variance decompositions givesS2,P
j,d−S2,Q
j,d= (Γ j)dd. In the estimator covariance,
34

the common stratum-composition terms cancel, leaving
VP(e)−VQ(e) =X
jpj
diag(
S2,P
j,d−S2,Q
j,d
ej,d)K
d=1+HP
j−HQ
j

=X
jpj"
diag(Γj)dd
ej,dK
d=1−Γj#
.
To prove the covariance order when Γ j⪰0, write Γ j=P
ℓrℓr⊤
ℓ. For anyv, weighted Cauchy–
Schwarz andP
dej,d= 1 give
v⊤Γjv=X
ℓ X
d√ej,dvdrℓ,d√ej,d!2
≤X
ℓ X
dej,d! X
dv2
dr2
ℓ,d
ej,d!
=X
dv2
d(Γj)dd
ej,d.
Thus each bracket in Eq. (S37) is positive semidefinite. Summing withp j>0 proves the covariance
order.
For nested adjustment spaces within stratumj, the additional fitted component in armdis
qd=(βQ,∗
j,d)⊤(WQ,∗−ωQ
j)−(βP,∗
j,d)⊤(WP,∗−ωP
j).
It is orthogonal to the smaller adjustment space because projecting the larger fit onto that space
gives the smaller fit. Thus the cross moments betweenq dand every smaller fitted component
vanish. Expanding the covariance difference gives, for all armsd, v,
(Γj)dv=(βP,∗
j,d)⊤E{(WP,∗−ωP
j)qv|Z=j}
+ (βP,∗
j,v)⊤E{(WP,∗−ωP
j)qd|Z=j}+E(q dqv|Z=j)
=E(q dqv|Z=j).
The products are integrable by the assumed second moments. Hence, for everyv,
v⊤Γjv=E

 X
dvdqd!2
|Z=j

≥0,
which proves Γ j⪰0.
For the procedures in Eq. (S38), Lemma S3 supplies finite second moments. TheDMspace
contains only the stratum intercept,REGaddsX, and the augmented spaces ofZSandLEAPboth
includeX. These inclusions, specified in Remark 1 and Eq. (24), give the stated covariance order-
ings.
35

S5 Consistency of the allocation rules
To prove Theorem 1, we show that minimizing the estimated criteria approaches the corresponding
population optimum. The allocations are selected using the same data as the criteria, so we need
estimation error to vanish uniformly over admissible allocations. Under Objective I, uniqueness
then gives allocation convergence. Under Objective II, the estimated precision constraint also
changes with the data. A strictly feasible allocation lets us approximate population optima by
allocations that remain feasible after estimation.
S5.1 Uniform convergence of allocation criteria
Proof of Theorem 1.The bounde j,d≥δturns consistency of the regression quantities into uniform
convergence of the variance criterion. Forg∈ {REG,ZS,LEAP f,LEAP r}, Eq. (17) gives
Vg(e) =X
j,dpjξ2
dS2,g
j,d
ej,d+X
jpjh
ξ⊤Hg
jξ+{ξ⊤(µj−µ)}2i
.
Only the first sum depends on the allocation. The second sum contains the adjustment and stratum-
composition contributions. Suppressing the method superscript on estimates from procedureg’s
history, the full plug-in criterion is
bVg
t(e) =X
j,dbpt,jbξ2
t,dbS2
t,j,d
ej,d+X
jbpt,jh
bξ⊤
tbβ⊤
t,jbΣt,W,jbβt,jbξt+{bξ⊤
t(bαt,j−bµt)}2i
,(S39)
where bξt=∇ψ( bµt),bβt,j= (bβt,j,1, . . . ,bβt,j,K), and bαt,j= (bα t,j,1, . . . ,bα t,j,K)⊤. Both criteria use the
variance scale of√Nt{ψ(bµt)−ψ(µ)}.
Lemma S9 gives joint consistency of the quantities in these sums without requiring an alloca-
tion limit. Continuous mapping therefore makes the absolute difference between the allocation-
independent sumso p(1). For the remaining terms, 1/e j,d≤1/δuniformly, so
sup
e∈Eδ,K|bVg
t(e)− Vg(e)| ≤o p(1) +1
δX
j,d|bpt,jbξ2
t,dbS2
t,j,d−pjξ2
dS2,g
j,d| →p0.(S40)
The same bound without the allocation-independent contribution gives uniform convergence of the
Objective-I criterion. Objective II retains the full criterion because it constrains the variance level.
For Objective II, we also need uniform convergence of the estimated unfavorable-outcome risk,
bLF,(g)
t(e) =X
jbpt,jX
dej,dbµF
t,j,d,
where the method superscript is suppressed on the accrued-data estimates. The consistency of the
36

stratum proportions and stratum–arm risks in Lemma S9 likewise gives
sup
e∈Eδ,K|bLF,(g)
t(e)− LF(e)| ≤X
j,dbpt,jbµF
t,j,d−pjµF
j,d→p0.(S41)
Equations (S40) and (S41) hold when cell counts are positive, sample Gram matrices are invert-
ible, and∇ψ( bµt) is defined. This event has probability tending to one by Lemmas S2 and S9.
Section S5.4 handles the complementary event.
S5.2 Statistical efficiency under Objective I
For the two-arm ATE, consistency of the residual standard deviations and continuity of the trun-
cated Neyman rule in Eq. (8) imply allocation convergence. We establish the result for any fixed
number of arms by identifying the unique population minimizer and applying the uniform bound
above.
Minimization separates across strata becausep j>0. Fix stratumjand suppressjonly in the
allocation coordinatese d. The positive-sum condition in Assumption 1 givesP
dξ2
dS2
j,d>0. At an
optimum, every arm withξ2
dS2
j,d= 0 receives allocationδ. Indeed, if such an arm hade d> δ, we
could move 0< ϵ < e d−δof its allocation to an armvwithξ2
vS2
j,v>0. This preserves the simplex
and lower-bound constraints but changes the objective by
ξ2
vS2
j,v1
ev+ϵ−1
ev
<0,
contradicting optimality.
After setting those zero-weight coordinates toδ, the objective is strictly convex in the remaining
coordinates, since
∇2
X
d:ξ2
dS2
j,d>0ξ2
dS2
j,d
ed
= diag(
2ξ2
dS2
j,d
e3
d)
d:ξ2
dS2
j,d>0≻0.
Continuity on the compact feasible set gives existence, and strict convexity gives uniqueness. Write
eIfor the resulting population allocation over all strata.
The constrained solution also clarifies its relation to the Neyman rule. Letν jbe the multiplier
forP
ded= 1. Differentiatingξ2
dS2
j,d/edgives the KKT conditions
ξ2
dS2
j,d
e2
d=νjifed> δ,ξ2
dS2
j,d
δ2≤νjifed=δ.
Thus
ed= max
δ,|ξd|Sj,d√νj
,X
dmax
δ,|ξd|Sj,d√νj
= 1.
37

The normalization determinesν j>0. When all coordinates exceedδ, this is the population
analogue of Eq. (19). For the two-arm ATE, it reduces to the population counterpart of Eq. (8).
To connect criterion convergence to allocation convergence, fixϵ >0. Continuity, compactness,
and uniqueness imply a strictly positive loss from staying at leastϵaway fromeI,
min
e∈Eδ,K
∥e−eI∥≥ϵ{VLEAP(e)− VLEAP(eI)}>0,
whenever the restricted set is nonempty. On the event where the required estimates exist, adding
and subtracting the estimated criteria gives
VLEAP(beI
t+1)− VLEAP(eI)
=n
VLEAP(beI
t+1)−bVLEAP
t(beI
t+1)o
+n
bVLEAP
t(beI
t+1)−bVLEAP
t(eI)o
+n
bVLEAP
t(eI)− VLEAP(eI)o
≤2 sup
e∈Eδ,K|bVLEAP
t(e)− VLEAP(e)|=o p(1).
The middle difference is nonpositive by sample optimality, and each remaining difference is bounded
by the uniform estimation error. An allocation outside theϵ-neighborhood would incur the fixed
positive gap above, whereas the displayed upper bound tends to zero. The probability of unavailable
estimates also tends to zero. Hence
beI
t+1→peI.(S42)
If the restricted set is empty, the allocation is already withinϵofeI. ReplacingLEAPby procedure
ggives its point convergence wheneverP
dξ2
dS2,g
j,d>0 for everyj.
S5.3 Participant welfare under Objective II
For Objective II, both the variance criterion and its budget must converge before we can compare
estimated and population feasible sets. TheREG-relative budget specified after Eq. (21), computed
on procedureg’s history through staget, is
Ct,g=(1 +κ) min
e∈Eδ,KbVREG,(g)
t (e), κ >0.
By Lemma S9, theREGfit to procedureg’s history has the same population limits as a fit toREG’s
own history. For nonlinearψ, this fit also supplies its own marginal mean and gradient estimates.
Lemma S9 and Eq. (S40) imply
min
ebVREG,(g)
t (e)−min
eVREG(e)≤sup
e|bVREG,(g)
t (e)− VREG(e)| → p0.(S43)
38

ConsequentlyC t,g→pC= (1 +κ) min eVREG(e), without requiring a uniqueREGminimizer.
Strict feasibility.An allocation with variance strictly belowCremains feasible when estimation
errors are sufficiently small. TheREGvariance minimizer provides such an allocation because the
budget includes a positive marginκ. Choose anyeREG,I∈arg mine∈Eδ,KVREG(e). Taking quadratic
forms withξin the covariance orderings (S38), and using min eVREG(e)>0 from Assumption 1,
gives
Vg(eREG,I)≤min
eVREG(e)< C, g∈ {REG,ZS,LEAP}.(S44)
The strict margin at the benchmark allocation also makes the estimated feasible set nonempty
with probability tending to one. On the event
sup
e∈Eδ,K|bVg
t(e)− Vg(e)|+|C t,g−C|< C− Vg(eREG,I),
we have bVg
t(eREG,I)< C t,g. Equations (S40) and (S43) make this event’s probability tend to one.
Thus the benchmark allocation satisfies the estimated constraint for each proceduregwith proba-
bility tending to one.
Limits of empirical optimizers.We now use strict feasibility to prove convergence to the popu-
lation optimizer set. Fixg=LEAPthrough Eq. (S46), so bothC t,gandbLF,(g)
tare computed on the
LEAP history. Define
ELEAP,II(C) ={e∈ E δ,K:VLEAP(e)≤C},M C= arg min
e∈ELEAP,II (C)LF(e).
The variance criterionVLEAPis continuous and convex. Its feasible setELEAP,II(C) is therefore closed
in the compact allocation setE δ,K, and Eq. (S44) makes it nonempty. The welfare lossLFis linear
and hence continuous, soM Cis nonempty and compact.
A population optimizer on the constraint boundary need not satisfy the estimated constraint.
We therefore compare sample optimizers with nearby strictly feasible points. To approximate any
e0∈ M Cby such points, sete η= (1−η)e0+ηeREG,Ifor 0< η <1. Convexity gives
VLEAP(eη)≤C−η{C− VLEAP(eREG,I)}< C.(S45)
For each fixedη, Eqs. (S40) and (S43) imply bVLEAP
t(eη)≤C t,gwith probability tending to one.
Thuse ηalso satisfies the estimated precision constraint.
We next show that every limit of sample optimizers is feasible and has loss no larger than that
ofe η. This requires the uniform bounds, since the optimizing allocation is itself random. Extend
undefined criteria and budgets by fixed finite values only for this argument. Their probability of
being undefined tends to zero, so these extensions preserve the limits above and do not change the
actual safeguards.
39

From any subsequence of growing prefixes, choose a further subsequencet kon which both
uniform errors in Eqs. (S40)–(S41) and|C tk,g−C|converge to zero almost surely, and all required
estimates eventually exist. To justify this choice, select thekth index so that the probability of
any error exceeding 2−k, or of an unavailable estimate, is at most 2−k. These probabilities are
summable, so Borel–Cantelli gives the asserted pathwise properties on the product probability
space of the trials. Fix a path with these properties and a deterministice0∈ M C.
Compactness gives a convergent subsubsequence of any sequence of sample optimizers beII
tk+1.
Denote its limit by ¯eand retain the indext k. Strict feasibility makes the estimated feasible set
nonempty for all sufficiently largek. The sample precision constraint then gives
VLEAP(beII
tk+1)≤C tk,g+ sup
e∈Eδ,K|bVLEAP
tk(e)− VLEAP(e)| −→C.
By continuity,VLEAP(¯e)≤C, so the limiting allocation is population-feasible.
To establish its optimality, fix a rationalη∈(0,1). The strict margin in Eq. (S45) makese η
estimated-feasible for all sufficiently largek. Sample optimality therefore gives
bLF,(g)
tk(beII
tk+1)≤bLF,(g)
tk(eη).
Adding the estimation error at the two allocations yields
LF(beII
tk+1)≤LF(eη) + 2 sup
e∈Eδ,K|bLF,(g)
tk(e)− LF(e)|.
Taking the limit givesLF(¯e)≤ LF(eη). Let rationalη↓0. Sincee η→e0, continuity implies
LF(¯e)≤ LF(e0). The reverse inequality follows from feasibility of ¯eand optimality ofe0. Thus
every cluster point belongs toM C.
Suppose dist{ beII
tk+1,MC}did not tend to zero on this path. Then compactness would give a
cluster point at a fixed positive distance from the closed setM C. This contradicts the membership
of every cluster point inM C. Thus dist{ beII
tk+1,MC} →0 almost surely on the further subsequence.
The characterization of convergence in probability by almost-sure further subsequences yields
dist{beII
t+1,MC} → p0.(S46)
The welfare lossLFis linear, and its nonnegative coefficients sum to at mostKbecause 0≤µF
j,d≤1
andP
jpj= 1. Comparing the selected allocation with a nearest point in the compact setM C,
where the welfare loss equalsLF(e0), gives
|LF(beII
t+1)− LF(e0)| ≤Kdist( beII
t+1,MC)→p0.
A singletonM Cgives point convergence.
For everyg∈ {REG,ZS,LEAP f,LEAP r}, the uniform limits (S40) and (S41), the budget
40

limit (S43), and the strict margin (S44) hold with that procedure’s adjustment vectors. Replacing
the LEAP criterion and optimizer set by those forgtherefore gives its distance-to-set limit (S46).
The tie rule selects the welfare minimizer with the smallest estimated variance and resolves
remaining ties deterministically. This gives an empirical optimizer in Eq. (21). The proved limit
remains convergence toM C, without identifying a particular point when that set is not a singleton.
For a prespecified budgetC, the proof requires an admissible point withVLEAP(e)< Cto form
the strictly feasible mixtures. Eq. (S44) gives that condition for theREG-relative budget. The
condition need not hold for an arbitrary prespecified budget.
S5.4 Allocation safeguards and stabilization
We now show that the finite-sample safeguards do not affect the allocation limits. Unavailable de-
nominators, singular regression matrices, and undefined gradients trigger the exploration allocation
1/Kfor each arm. Lemmas S2 and S9, together with Σ W,j≻0, make this event’s probability tend
to zero.
For the two-arm Neyman rule (8), a zero denominator bSt,j,1+bSt,j,0= 0 also triggers exploration.
The positive-sum condition givesS j,1+Sj,0>0, and consistency implies
P{bSt,j,1+bSt,j,0= 0} ≤PnbSt,j,1+bSt,j,0−(S j,1+Sj,0)≥Sj,1+Sj,0o
−→0.
The multi-arm Objective-I rule minimizes a continuous criterion on the compact allocation set
and therefore always has a minimizer when its estimates are defined. This includes the case where
all estimated weightsbp t,jbξ2
t,dbS2
t,j,dvanish and the criterion is constant. The proof of Eq. (S42) uses
only sample optimality, so it covers every measurable selection among these minimizers.
For theREG-relative rule, an empty Objective-II estimated feasible set triggers theREGvariance-
minimizing allocation fitted to the same history. At this fallback allocatione, the benchmark
satisfies bVREG,(g)
t (e)≤C t,gbecause its nonnegative minimum is multiplied by 1 +κto form the
budget. This does not require the failed procedure’s estimated constraint to hold. Equation (S44)
and the argument after it make the probability of this fallback tend to zero.
Outside these events, the actual rules select the sample optimizers analyzed above. Since the
safeguard events have vanishing probability, Eqs. (S42) and (S46) hold for the actual allocations,
proving Theorem 1.
The following lemma connects the allocation limits just proved to the average stabilization used
for asymptotic normality.
Lemma S11(Average allocation stabilization).Under Assumptions 1 and 2, suppose bet→pe∗∈
Eδ,Kalong every growing prefix, with deterministice∗. Then, along every growing prefix,
1
NtX
s≤tns∥bes−e∗∥ → p0,bπ t,j,d→pe∗
j,d.
41

In particular, terminal average stabilization(27)holds.
Proof of Lemma S11.We first convert stagewise convergence into convergence of the enrollment-
weighted average. Each coordinate of the allocation error is bounded by one. For anyϵ >0,
E|bes,j,d−e∗
j,d| ≤ϵ+P{|be s,j,d−e∗
j,d|> ϵ}.
The assumed convergence in probability, followed byϵ↓0, givesE|be s,j,d−e∗
j,d| →0 along every
growing prefixs=s N. Consequently,
lim
r→∞lim sup
N→∞sup
r≤s≤T NE|bes,j,d−e∗
j,d|=0.
Indeed, if this uniform tail limit failed, there would be increasing trial sizesN kand stagesk≤s k≤
TNkwith
lim inf
k→∞E|besk,j,d−e∗
j,d|>0.
Choose prefixs N=skwhenN=N kands N=T Notherwise. This is a growing prefix because
Nsk≥sk≥kandN TN=N. It contradicts the convergence of expected errors along every growing
prefix.
Now split the weighted average into the firstr−1 stages and the remaining stages. Sincen s≤¯n
and the weightsn s/Ntsum to one,
E

1
NtX
s≤tns|bes,j,d−e∗
j,d|

≤r¯n
Nt+ sup
r≤s≤T NE|bes,j,d−e∗
j,d|.
For fixedr, the first term vanishes along a growing prefix. Takingr→ ∞then makes the second
term vanish by the uniform tail limit. Markov’s inequality yields
1
NtX
s≤tns|bes,j,d−e∗
j,d| →p0.(S47)
The count laws (S8) and Eq. (S47) now give
bπt,j,d=pjN−1
tP
s≤tnsbes,j,d+O p(N−1/2
t)
Nt,j/Nt→pe∗
j,d.(S48)
SinceJandKare fixed, summing the coordinatewise bounds in Eq. (S47) gives the vector assertion.
Takingt=Tproves terminal average stabilization.
The lemma applies under Objective I by Eq. (S42) and, under Objective II, whenM Cis
a singleton. Convergence in distance to a nonsingleton optimizer set alone does not identify a
deterministic allocation limit.
42

S6 LEAP estimation and inference
This section proves Theorem 2 in three steps. We first show that replacing stored predictions
by population mean predictions has negligible effect at theN−1/2scale. We then replace fitted
slopes by their population limits and apply a martingale central limit theorem to the resulting
estimator. Finally, we prove consistency of its variance estimator. Throughout,e∗= (e∗
j,d)∈ E δ,K
is the deterministic allocation in Eq. (27). For deterministicZSandREG,W it=W∗
it, so the first
replacement is unnecessary.
For the asymptotic statements, terminal estimators and covariance estimates are extended by
fixed finite values whenever a required regression fit, denominator, or evaluation ofψis undefined.
The probability of this event tends to zero by Lemmas S2 and S9. Therefore the choice of extension
does not affect any probability or distributional limit.
S6.1 Comparing stored and population adjustment vectors
To replace stored adjustments by their population counterparts in the final estimator, we need
the mean discrepancyW−W∗in each stratum–arm cell to differ from its stratum average by
op(N−1/2). Recall ∆ it=W it−W∗
it. Its cell and stratum means are denoted by ¯∆t,j,dand ¯∆t,j,
respectively. For weights|w it| ≤1, Cauchy–Schwarz and Eq. (S15) give only
1√
NX
t,iwit∆it≤√
N

1
NX
t,i∥∆it∥2

1/2
=op(√
N).
To establish the required rate, we use the separate properties of the errors in Section S3. Replication
error is conditionally centered, historical-pool error has second moment of order (1 +N t−1)−1,
and exploration and fallback have bounded total contribution. We combine these properties with
treatment randomization in the following lemma.
Lemma S12(Negligible differences in mean prediction errors).Under Assumptions 1–3 and ter-
minal average allocation stabilization(27), for everyj, d,
1√
NX
t,i1(Zit=j){1(D it=d)−bπ T,j,d}∆it=op(1).(S49)
Consequently,
√
N(¯∆T,j,d−¯∆T,j) =o p(1).(S50)
The lemma requires no convergence rate in Eq.(27)and no relative rate betweenBandN.
Proof of Lemma S12.We first express the difference between the cell and stratum means as a
43

weighted sum. UsingN T,j,d=Nbp jbπT,j,dandN T,j=Nbp jgives
√
N(¯∆T,j,d−¯∆T,j)
=1√
NbpjbπT,j,dX
t,i1(Zit=j, D it=d)∆ it−1√
NbpjX
t,i1(Zit=j)∆ it
=1
bpjbπT,j,d1√
NX
t,i1(Zit=j){1(D it=d)−bπ T,j,d}∆it.(S51)
We will show thatbp jbπT,j,dhas a positive limit and the weighted sum iso p(1). For these two steps,
we first derive a mean squared allocation-error bound and convergence of the realized treatment
proportions from average allocation stabilization. Since|be t,j,d−e∗
j,d| ≤ ∥bet−e∗∥and|be t,j,d−e∗
j,d| ≤1,
Eq. (27) gives
1
NTX
t=1nt|bet,j,d−e∗
j,d|2≤1
NTX
t=1nt|bet,j,d−e∗
j,d| →p0,1
NTX
t=1ntE|bet,j,d−e∗
j,d|2−→0.(S52)
The average squared error is bounded by one, so convergence in probability implies convergence of
its expectation. Linearity of expectation gives the second limit. The count law (S8) and average
stabilization (27) then give
bπT,j,d=pjN−1PT
t=1ntbet,j,d+O p(N−1/2)
NT,j/N→pe∗
j,d.(S53)
Thusbπ T,j,d→pe∗
j,d≥δ >0 follows from terminal average stabilization alone, without Eq. (S47)
along every growing prefix.
The denominator satisfiesbp jbπT,j,d→ppje∗
j,d>0 by Eqs. (S8) and (S53). It therefore remains
to prove that the numerator iso p(1), as asserted in Eq. (S49).
Using the errorsε it,dandh it,din Eq. (S14) and the exceptional indicatorE itfrom Section S3,
write
εit=(1−E it)(0⊤
p, εit,1, . . . , ε it,K)⊤, h it= (1−E it)(0⊤
p, hit,1, . . . , h it,K)⊤,
∆it=εit+hit+E it∆it.
The shared coordinatesX itofW itandW∗
itcancel, so this decomposition contains only prediction
errors. Equations (S19) and (S22) give the integrated bounds
E(εit| Ht−1, Vit) =0,E∥ε it∥2≤C 0/B,E∥h it∥2≤C0
1 +N t−1.(S54)
The mask 1−E itand retrieved contexts are determined byH t−1, Vit. Multiplication by the mask
therefore preserves the conditional centering in Eq. (S19).
44

Lemma S8 controls every weighting|w it| ≤1 of the exploration and fallback errors because
1√
NX
t,iEit∥∆it∥ ≤1√
N
X
t,iEit
1/2
X
t,iEit∥∆it∥2
1/2
=O p(N−1/2).
1. Treatment-randomization term.We first separate treatment-randomization noise from errors
in the allocation and observed treatment proportions. Decompose the weight in Eq. (S51) as
1(D it=d)−bπ T,j,d={1(D it=d)−be t,j,d}+ (be t,j,d−e∗
j,d)−(bπ T,j,d−e∗
j,d).(S55)
The first weight is conditionally centered and can be handled for the full error ∆ it. The other two
weights require the separate bounds forε itandh it, since only the replication error is conditionally
centered.
For the first weight, condition on the history, current profiles, and stored predictions. Every ∆ it
is then fixed, while the treatment assignments remain independent with the prescribed probabilities.
The stage contribution
Rt=X
i1(Zit=j){1(D it=d)−be t,j,d}∆it
therefore satisfies, by Assumption 2,
E
Rt| Ht−1,{Vit}i,{eYit(d′)}i,d′
=0,
E
∥Rt∥2| Ht−1,{Vit}i,{eYit(d′)}i,d′
=X
i1(Zit=j)be t,j,d(1−be t,j,d)∥∆ it∥2≤X
i∥∆it∥2.
Conditional independence removes the cross-participant products. Iterated expectation givesE(R t|
Ht−1) = 0, andR tisH t-measurable. Thus cross-stage products also vanish, giving
E1√
NX
tRt2
=1
NX
tE∥R t∥2≤1
NX
t,iE∥∆ it∥2=o(1),
where the last step uses Eq. (S15).
2. Replication-error terms.For the second and third weights in Eq. (S55), we first handleε it.
Conditional centering in Eq. (S54) gives
E(X
i1(Zit=j)ε itHt−1)
=X
iE[1(Z it=j)E(ε it| Ht−1, Vit)| H t−1] = 0.
Multiplication by the predictable factorbe t,j,d−e∗
j,dpreserves this zero conditional mean. Both stage
sums areH t-measurable. Their second moments are bounded byC 0nt/B, since|be t,j,d−e∗
j,d| ≤1
45

and
EX
i1(Zit=j)ε it2
≤ntX
iE∥εit∥2≤C 0nt/B,
wheren t≤¯nis absorbed intoC 0. Orthogonality across stages now yields
E1√
NX
t,i1(Zit=j)(be t,j,d−e∗
j,d)εit2
≤C0/B=o(1),
E1√
NX
t,i1(Zit=j)ε it2
≤C0/B=o(1).
The first bound handles the second weight. For the third weight, multiply the second sum by the
bounded quantitybπ T,j,d−e∗
j,d. This argument uses the bounded stage sizes and does not require
independent prediction errors within a stage.
3. Historical-pool terms.The historical-pool errorh itneed not be centered, so we control its
magnitude using the size of the accumulated history. Cauchy–Schwarz and Eq. (S54) yield
E1√
NX
t,i1(Zit=j)(be t,j,d−e∗
j,d)hit≤C0√
NX
tnt{E|be t,j,d−e∗
j,d|2}1/2
√1 +N t−1.(S56)
Early-stage allocation probabilities need not be close toe∗, and their historical pools are small. To
control these stages separately from those with larger histories, fix 0< η <1 and split the sum at
Nt−1=ηN. ForN t−1< ℓ≤N t,ℓ≤¯n(1 +N t−1), so a sum through any prefixuobeys
X
t≤unt√1 +N t−1≤√
¯nX
ℓ≤N uℓ−1/2≤2p
¯nNu.
For the early stages{t:N t−1< ηN}, the last included stage ends byηN+ ¯n. The prefix bound
and|be t,j,d−e∗
j,d| ≤1 therefore give
1√
NX
t:Nt−1<ηNnt{E|be t,j,d−e∗
j,d|2}1/2
√1 +N t−1≤C0p
η+ ¯n/N.
For the late stages{t:N t−1≥ηN}, the larger history makes the denominator at least√ηN.
Weighted Cauchy–Schwarz then gives
1√
NX
t:Nt−1≥ηNnt{E|be t,j,d−e∗
j,d|2}1/2
√1 +N t−1≤1
N√ηX
tnt{E|be t,j,d−e∗
j,d|2}1/2
46

≤(
1
ηNX
tntE|bet,j,d−e∗
j,d|2)1/2
=o(1).
For fixedη, Eq. (S52) makes the late-stage term vanish. Substituting the two bounds into
Eq. (S56) gives
lim sup
N→∞E1√
NX
t,i1(Zit=j)(be t,j,d−e∗
j,d)hit≤C 0√η.
Lettingη↓0 makes this expectation tend to zero. Markov’s inequality giveso p(1) without an
allocation-convergence rate.
For the third term of Eq. (S55), Cauchy–Schwarz, the boundE∥h it∥2≤C 0/(1 +N t−1) in
Eq. (S54), and the prefix-sum boundP
t≤unt/√1 +N t−1≤2√¯nNugive
E1√
NX
t,i1(Zit=j)h it≤C0√
NX
tnt√1 +N t−1≤C 0.
Markov’s inequality makes this sumO p(1), while Eq. (S53) givesbπ T,j,d−e∗
j,d=op(1). Their product
isop(1). Combining all three terms of Eq. (S55) with the exploration and fallback bound proves
Eq. (S49). Substituting this result into Eq. (S51) proves Eq. (S50).
S6.2 Approximation using population regressions
Proof of Theorem 2.Lemma S12 shows that replacingWbyW∗changes each cell’s centered adjust-
ment mean byo p(N−1/2). Together with coefficient consistency, this bound reduces the estimator
to one using population regressions. Using the same outcomes and assignments, define
bα∗
T,j,d=¯YT,j,d−β∗⊤
j,d(¯W∗
T,j,d−¯W∗
T,j).(S57)
Equation (S11) gives√
N(¯W∗
T,j,d−¯W∗
T,j) =O p(1). Since ¯WT,j,d−¯WT,j= (¯W∗
T,j,d−¯W∗
T,j)+(¯∆T,j,d−
¯∆T,j), Eq. (S50) then gives√
N(¯WT,j,d−¯WT,j) =O p(1). Subtracting Eq. (S57) from the exact
OLS identity (S35) yields
√
N(bα T,j,d−bα∗
T,j,d) =−( bβT,j,d−β∗
j,d)⊤√
N(¯WT,j,d−¯WT,j)−β∗⊤
j,d√
N(¯∆T,j,d−¯∆T,j) =o p(1).
(S58)
In the first product, coefficient consistency multiplies anO p(1) adjustment imbalance by ano p(1)
slope error. The second iso p(1) by Eq. (S50), so Eq. (S58) follows. ForREGand deterministicZS,
∆ = 0 and the mean bounds for the population adjustment vectors give the same conclusion.
The marginal arm means average the fitted intercepts across strata. SinceJis fixed and
0≤bp j≤1, summing Eq. (S58) with weightsbp jgives the same approximation forbµ d=P
jbpjbαT,j,d.
47

S6.3 Asymptotic normality
To obtain the normal limit, we express the estimator as a sum of conditionally centered stage
contributions, then verify their covariance limit and Lindeberg condition. The approximation
using population regressions separates each contribution into a residual, an adjustment term, and
a stratum-composition term. Substituting the population residual (S6) into Eq. (S57) gives
bα∗
T,j,d−µj,d=1
NT,j,dX
t,i1(Zit=j, D it=d)r∗
it,d+β∗⊤
j,d(¯W∗
T,j−ωj).
The residual sum is centered by Eq. (S7) and isO p(√
N) by Eq. (S9). After weighting bybp j, its
coefficient isbp j/NT,j,d= 1/(Nbπ T,j,d). To obtain a sum with fixed coefficients, replacebπ T,j,dbye∗
j,d.
Equation (S53) makes the replacement error negligible at theN−1/2scale,
1
N 
1
bπT,j,d−1
e∗
j,d!X
t,i1(Zit=j, D it=d)r∗
it,d=1
Nop(1)O p(√
N) =o p(N−1/2).
The adjustment and stratum-composition terms are already exact participant averages. Since
bpj=N T,j/N,
X
jbpjβ∗⊤
j,d(¯W∗
T,j−ωj) =1
NX
t,iβ∗⊤
Zit,d(W∗
it−ωZit),X
jbpjµj,d−µd=1
NX
t,i(µZit,d−µd).
Collect these three contributions intoφ it= (φ it,1, . . . , φ it,K)⊤, where
φit,d=X
j1(Zit=j)"
1(D it=d)
e∗
j,dr∗
it,d+β∗⊤
j,d(W∗
it−ωj) +µ j,d−µd#
.(S59)
Combining these three contributions with the intercept approximation (S58) gives
√
N(bµ−µ) =1√
NX
t,iφit+op(1).(S60)
The summandsφ itare measurable with respect to the observed history. Althoughr∗
it,duses
potential-outcome notation, multiplication by the assignment indicator gives
1(D it=d)r∗
it,d=1(D it=d){Y it−µZit,d−β∗⊤
Zit,d(W∗
it−ωZit)}.
The mapW∗is a deterministic function of the observed profileV it, soW∗
itisH t-measurable even
though unknown population constants enter its definition. ThusM N,t=P
iφitisH t-measurable.
To show that these stage sums are martingale differences, we next verify conditional centering.
48

Lemma S3 supplies the required finite second moments. Stagewise randomization and Eq. (S7) give
E(φ it,d| Ht−1) =X
jpj"
bet,j,d
e∗
j,dE(r∗
d|Z=j) +β∗⊤
j,dE(W∗−ωj|Z=j) +µ j,d−µd#
= 0.
The residual and adjustment means vanish within each stratum, andP
jpjµj,d=µ dcancels the
composition term. Summing over participants givesE(M N,t| Ht−1) = 0.
The stage product law (S3) also makes the current tuples and assignments independent across
participants conditional onH t−1. Eachφ itdepends only on its own tuple and assignment and has
conditional mean zero. Hence
E(φ itφ⊤
kt| Ht−1) =0, i̸=k.
The conditional covariance ofM N,tis therefore the sum of the participant covariances.
The participant covariance separates into the same three components as the estimator because
their cross products vanish. For the residual terms, a participant can receive only one arm, so cross-
arm products are zero. Within an arm, averaging the assignment indicator and squared residual
gives
E(
1(D it=d)r∗
it,d
e∗
j,d1(D it=v)r∗
it,v
e∗
j,vHt−1, Zit=j)
=1(d=v)bet,j,dS2
j,d
(e∗
j,d)2.
The residual is orthogonal to every linear combination ofW∗−ωjby Eq. (S7). Thus its cross
products with the adjustment terms vanish,
E(
1(D it=d)r∗
it,d
e∗
j,dβ∗⊤
j,v(W∗
it−ωj)Ht−1, Zit=j)
=bet,j,d
e∗
j,dβ∗⊤
j,vE{(W∗−ωj)r∗
d|Z=j}= 0.
Both the residual and adjustment terms also have conditional mean zero givenH t−1, Zit=j,
removing their cross products withµ j,d−µd. The adjustment covariance is (β∗
j)⊤ΣW,jβ∗
j, and the
composition contribution is (µ j−µ)(µ j−µ)⊤.
Averaging over strata and adding then tparticipant covariances therefore recoversV(e∗), except
that the residual term usesbe t,j,d/(e∗
j,d)2in place of 1/e∗
j,d. Subtracting these two coefficients gives
E(M N,tM⊤
N,t| Ht−1) =n t
V(e∗) +X
jpjdiag(
(bet,j,d−e∗
j,d)S2
j,d
(e∗
j,d)2)K
d=1
.(S61)
The correction in Eq. (S61) is linear in the allocation error. Sincee∗
j,d≥δ, summing over stages
gives
1
NX
tE(M N,tM⊤
N,t| Ht−1)−V(e∗)≤C0
NX
tnt∥bet−e∗∥ → p0.
49

The last limit is precisely the average stabilization condition (27), so the predictable covariance
sum has the required limit.
It remains to verify conditional Lindeberg. For everyϵ >0, we need
1
NX
tEn
∥MN,t∥21(∥M N,t∥> ϵ√
N)| H t−1o
→p0.
We bound this sum by the tail expectation of a fixed integrable envelope. BecauseJ, Kand all
population slopesβ∗
j,dare fixed ande∗
j,d≥δ, choose a deterministicC 0such that
∥φit∥2≤Rit:=C 0 
1 +∥W∗
it∥2+KX
d=1|Yit(d)|2!
,ER it=ER<∞.
The envelopeRhas a fixed population law at every stage and for every trial sizeN, including for
deterministicZS. To control a large stage sum, use
∥MN,t∥2≤¯n2max
iRit,{∥M N,t∥> ϵ√
N} ⊆ {max
iRit> ϵ2N/¯n2}.
On the event on the right, at least one maximizing term appears in the sum below. Thus
∥MN,t∥21(∥M N,t∥> ϵ√
N)≤¯n2max
iRit1{max
iRit> ϵ2N/¯n2} ≤¯n2X
iRit1{R it> ϵ2N/¯n2}.
Iterated expectation andP
tnt=Ngive
E"
1
NX
tEn
∥MN,t∥21(∥M N,t∥> ϵ√
N)| H t−1o#
≤¯n2E
R1{R> ϵ2N/¯n2}
−→0.
The right side tends to zero by dominated convergence with integrable envelopeR. Markov’s in-
equality therefore makes the nonnegative conditional Lindeberg sum converge to zero in probability,
as required. For a fixed vectorv, the bound|v⊤MN,t| ≤ ∥v∥∥M N,t∥transfers this condition to the
scalar arrayv⊤MN,t.
Putσ2
v=v⊤V(e∗)v. Ifσ2
v>0, the normalized incrementsv⊤MN,t/(√
Nσv) are adapted
and conditionally centered. The covariance calculation gives predictable variance tending to one,
and the preceding bound gives conditional Lindeberg. The scalar martingale-array CLT therefore
yields1
1√
NX
tv⊤MN,td− → N(0, σ2
v).
Whenσ2
v= 0, normalization byσ vis unavailable. Instead, we show that the projected sum
converges to zero in mean square. Martingale orthogonality and Eq. (S61) leave only the allocation-
1See P. Major,Central limit theorems for martingales, the martingale difference array theorem on p. 3, with its
proof in Section 2.
50

error contribution,
E1√
NX
tv⊤MN,t2
≤C0
NX
t,j,dntE|bet,j,d−e∗
j,d| ≤C 0X
j,d(
1
NX
tntE|bet,j,d−e∗
j,d|2)1/2
−→0.
The second inequality is weighted Cauchy–Schwarz, and Eq. (S52) gives the limit. Chebyshev’s
inequality then yieldsN−1/2P
tv⊤MN,t→p0.
Thus every scalar projection has its corresponding normal limit, including projections with
zero variance. Cram´ er–Wold and Slutsky’s theorem applied to Eq. (S60) give the vector limit√
N(bµ−µ)d− → N{0,V(e∗)}.
S6.4 Consistent variance estimation
The covariance estimator is consistent because each of its three components estimates the corre-
sponding term in the limiting covariance. Recalling Eq. (22),
NdVar(bµ) =X
jbpj"
diag(bS2
T,j,d
bπT,j,d)K
d=1+bβ⊤
T,jbΣT,W,jbβT,j+ (bαT,j−bµ)(bαT,j−bµ)⊤#
.
Lemma S9 and Eq. (S53) give the limits of the three components,
bS2
T,j,d
bπT,j,d→pS2
j,d
e∗
j,d,
bβ⊤
T,jbΣT,W,jbβT,j→p(β∗
j)⊤ΣW,jβ∗
j,
(bαT,j−bµ)(bαT,j−bµ)⊤→p(µj−µ)(µ j−µ)⊤.
The first limit usese∗
j,d≥δ >0 to justify division. The other two follow by continuity of matrix
products. Using covariance divisorN T,j−1 instead ofN T,jmultiplies that estimate byN T,j/(N T,j−
1)→ p1.
These limits hold jointly withbp j→ppj. Summing over the fixed number of strata therefore
gives
NdVar(bµ)→ pV(e∗).(S62)
For the target estimandτ=ψ(µ), differentiability transfers the vector limit toψ( bµ). The
vector normal limit gives bµ→ pµand√
N∥bµ−µ∥=O p(1). Differentiability therefore implies
√
Nψ(bµ)−ψ(µ)−ξ⊤(bµ−µ)=√
N∥bµ−µ∥o p(1) =O p(1)o p(1) =o p(1).
Combining this remainder bound with the vector normal limit gives
√
N{ψ(bµ)−ψ(µ)}=ξ⊤√
N(bµ−µ) +o p(1)d− → N{0,ξ⊤V(e∗)ξ}.
51

The delta-method variance estimator forbτuses the estimated gradient in the corresponding
quadratic form. Gradient consistency and Eq. (S62) give
NdVar(bτ) =∇ψ( bµ)⊤{NdVar(bµ)}∇ψ( bµ)→ pξ⊤V(e∗)ξ.
These limits also hold when the asymptotic variance is zero. For the standardized estimator, assume
ξ⊤V(e∗)ξ>0. Then dVar(bτ)>0 with probability tending to one, and Slutsky’s theorem gives
bτ−ψ(µ)q
dVar(bτ)d− → N(0,1).
Consequently the usual normal-quantile interval has nominal asymptotic coverage. When
ξ⊤V(e∗)ξ= 0, the limits of√
N{ψ(bµ)−ψ(µ)}andN dVar(bτ) alone do not justify the normal limit
for the standardized estimator.
ForDM, take the cell intercept ¯YT,j,dand residualr∗
d=Y(d)−µ j,d, and omit adjustment terms.
Lemma S2, the martingale calculation, and the same plug-in argument giveVDM(e∗) without an
adjustment rank condition.
For the two-arm ATE with arms labeled 0,1, the vector (−1,1)⊤takes the difference of the two
columns ofβ∗
jand of the two components ofµ j−µ. Usingγ∗
j=β∗
j,1−β∗
j,0ande∗
j,0= 1−e∗
j,1gives
(−1,1)V(e∗)(−1,1)⊤=X
jpj"
S2
j,1
e∗
j,1+S2
j,0
1−e∗
j,1+γ∗⊤
jΣW,jγ∗
j+ (τ j−τ)2#
.
This is Eq. (7) withe j=e∗
j,1. Applying the same calculation to the sample covariance in Eq. (22),
with the fitted coefficient differences in Eq. (S36), recovers Eq. (15).
S7 Efficiency and welfare gains
This section proves Theorems 3 and 4 by applying the covariance comparison in Lemma S10.
At a common allocation, a smaller covariance gives a smaller variance for the target estimand.
Minimizing this variance yields the efficiency comparison, while the corresponding expansion of the
precision-constrained feasible set yields the welfare comparison. Assumptions 1–3, including rank
conditions, apply to each implementation separately. We restore procedure superscripts for these
comparisons.
Nested adjustment spaces give the structural orderings (S38) relative toREGandDM. The spaces
forZS, LEAP with few-shot learning, and LEAP with RAG need not be nested. Even atλ=−1,
RAG retains external context, so its population mean predictions need not coincide with those of
few-shot learning. With Γ j=HQ
j−HP
jas in Lemma S10, marginal residual-variance reductions
S2,P
j,d−S2,Q
j,d≥0 give only (Γ j)dd≥0, which does not imply Γ j⪰0. The additional condition in
52

Eq. (28) requires
HLEAP r
j⪰HLEAP f
j⪰HZS
j, j= 1, . . . , J.
It supplies the full covariance order needed to compare these three procedures.
S7.1 Efficiency gains
Proof of Theorem 3.We first compare variances at the same allocation, then minimize over the
common allocation set. This separates improvement from the adjustment from improvement due
to allocation. Taking quadratic forms with the common gradientξin the structural projection
inequalities (S38) gives the first chain of Theorem 3 for every admissible allocation.
Under condition (28), apply Lemma S10 first with (P,Q) = (ZS,LEAP f) and then with (P,Q) =
(LEAP f,LEAP r). This gives
VLEAP r(e)≤VLEAP f(e)≤ VZS(e),e∈ E δ,K.(S63)
Every variance criterionVPis continuous on the compact allocation setE δ,K, so population mini-
mizerseP,I∈arg mine∈Eδ,KVP(e) exist. ForK= 2, these are the minimizers in Eq. (6). For either
ordered pair (P,Q) above, optimality ofeQ,Iand fixed-allocation dominanceVQ≤ VPgive
VQ(eQ,I) = min
e∈Eδ,KVQ(e)≤ VQ(eP,I)≤ VP(eP,I).
This step does not require unique minimizers.
These optimized orders also identify the four gains in Eq. (29). The structural comparison
betweenREGandZSapplies ateREG,I, and minimizing theZSvariance can only reduce it further.
Combining these two comparisons with the optimized few-shot and RAG orders gives the second
chain of Theorem 3,
VLEAP r(eLEAP r,I)≤VLEAP f(eLEAP f,I)≤ VZS(eZS,I)≤ VZS(eREG,I)≤ VREG(eREG,I).
Reading this chain from right to left gives the LLM-enhanced, design-enhanced, few-shot-enhanced,
and RAG-enhanced efficiency gains, respectively. Each difference is nonnegative. Adding the
consecutive differences cancels the intermediate values and leavesVREG(eREG,I)− VLEAP r(eLEAP r,I),
proving the decomposition.
S7.2 Welfare gains
Proof of Theorem 4.A smaller variance permits at least the same allocations under a common
precision budget. Since all procedures minimize the same unfavorable-outcome loss, this inclusion
of feasible sets yields the welfare comparison. Fix a population budgetCfor whichEREG,II(C) is
53

nonempty. For anyein this set, the structural variance order gives
VP(e)≤ VREG(e)≤C,P∈ {ZS,LEAP f,LEAP r}.
Thus everyREG-feasible allocation is also feasible for these procedures, proving
EREG,II(C)⊆EP,II(C),P∈ {ZS,LEAP f,LEAP r}.
Continuity ofVPmakes each feasible set closed in the compact setE δ,K, and the inclusions ensure
that it is nonempty. The common continuous loss therefore attains its minimum on each set, and
set inclusion gives
min
e∈EP,II(C)LF(e)≤min
e∈EREG,II (C)LF(e).
Under Eq. (28), Eq. (S63) gives the complete chain
EREG,II(C)⊆ EZS,II(C)⊆ ELEAP f,II(C)⊆ ELEAP r,II(C).
Minimizing the same loss over these sets yields
min
e∈ELEAPr,II(C)LF(e)≤min
e∈ELEAPf,II(C)LF(e)
≤min
e∈EZS,II(C)LF(e)≤min
e∈EREG,II (C)LF(e).(S64)
The three consecutive differences in Eq. (S64) are nonnegative. Adding them cancels the interme-
diate minima, leaving the total risk reduction fromREGtoLEAP rin Eq. (30). These differences are
the design-enhanced, few-shot-enhanced, and RAG-enhanced welfare gains. The separate LLM-
enhanced precision gain is not added on the welfare scale.
This comparison uses set inclusion and attainment of the minima. It requires neither unique
optimizers nor the strict feasibility used to prove allocation consistency in Theorem 1.
The comparisons above use a common population budgetC. For theREG-relative choiceC=
(1 +κ) min e∈Eδ,KVREG(e), Eq. (S43) shows that the empirical budgetsC t,gconverge toC. They
may differ at finite sample sizes because they are computed on different adaptive histories.
S8 Additional numerical evidence
This section gives the calculation details and additional results for the precision and welfare com-
parisons in Section 6. We first define the reported gains, then examine stagewise precision and
unfavorable outcomes atN= 1000, finite-sample performance atN= 500, and sensitivity to
larger stages.
54

S8.1 Simulation details and gain calculations
The simulations use the BRIGHTEN-calibrated synthetic population in Section 6, with end-of-study
PHQ-9 score as the outcome. Potential outcomes are generated once for each synthetic participant,
and each replication samples participants without replacement from this fixed population. Thus
the simulations evaluate performance in a calibrated finite population, while the theoretical results
use the population sampling law in Assumption 1.
The primary setting hasR= 200 replications,N= 1000 participants in 100 stages of size
10, and five initial exploration stages with equal allocation. Subsequent treatment assignment
probabilities are stratified by gender and bounded in [δ,1−δ], withδ= 0.1. LEAP uses Qwen3-8B
withM= 3 demonstrations andB= 5 predictions per aggregate, with demonstration threshold
λ= 0.99 for RAG. The asymptotic analysis in Assumption 3(d) instead letsB N→ ∞without a
relative-rate restriction.
Zero-shot and few-shot predictions use the same clinical psychologist role prompt. Of the
11 external evidence passages, 10 are eligible for both arms and the passage on internet-based
problem-solving therapy is eligible only for treatment. Retrieval uses cosine similarity between all-
MiniLM-L6-v2 sentence embeddings. The prompt includes up to two of the highest-ranked eligible
passages with cosine similarity above approximately 0.3. This fixed external-knowledge threshold
is distinct from the demonstration thresholdλ= 0.99. If no passage exceeds it,K it(d) =∅. For
LEAP r, retrieved context is also used during exploration and zero-shot fallback. For the fallback
using theMmost similar participants, demonstrations are ordered by decreasing similarity, with
ties broken by arrival order.
The true ATE is the synthetic population mean ofY(1)−Y(0), approximately 1.2786. The
terminal estimate in Eq. (14) isbτ=P
jbpjbτj, where eachbτ jis the fitted treatment coefficient using
that method’s stored adjustments. Methods share participant sequences and the uniform random
draws used for treatment assignment, while applying their own allocation probabilities.
The implementation uses covariance divisorN t,j−1, residual sums of squares divided by the
arm-cell count with a 10−8floor, and arm-mean fits for cells with fewer than five observations.
Observed treatment proportions used in terminal variance estimates are clipped to [10−3,1−10−3].
The theory uses the unfloored residual variances and unclipped proportions.
Under the theoretical sampling law and allocation stabilization, the probability of using a
small-cell fit at a growing prefix or clipping at the terminal stage tends to zero. This follows
because cell counts diverge by Eq. (S8), and the limiting treatment proportions lie in [0.1,0.9] by
Eq. (S53). The covariance divisor is asymptotically equivalent becauseN t,j/(N t,j−1)→ p1. The
fixed residual-variance floor instead has limit max{S2
j,d,10−8}and preserves the theoretical limit
only whenS2
j,d≥10−8.
Variance gains under Objective I.The four variance gains follow the decomposition in
Eq. (29), using estimated variance criteria and observed treatment proportions from the final trial
data in each replication. Suppressing the replication index, write bπhfor methodh’s observed treat-
55

ment proportions from Eq. (15), with the terminal clipping described above. The criterion bVgis
the plug-in version of Eq. (7) for adjustment methodg. In this comparison, each term bVg(bπh) uses
methodh’s final trial data to estimate methodg’s variance criterion, on theN dVar(bτ) scale.
All four percentage gains use the same positive reference variance, bVREG(bπREG). The LLM-
enhanced, design-enhanced, few-shot-enhanced, and RAG-enhanced gains are, respectively,
Layer 1 =100bVREG(bπREG)−bVZS(bπREG)
bVREG(bπREG),Layer 2 = 100bVZS(bπREG)−bVZS(bπZS)
bVREG(bπREG),
Layer 3 =100bVZS(bπZS)−bVLEAP f(bπLEAP f)
bVREG(bπREG),Layer 4 = 100bVLEAP f(bπLEAP f)−bVLEAP r(bπLEAP r)
bVREG(bπREG).
Layer 1 adds zero-shot predictions while holding the history and observed allocation proportions
fixed. Layers 2–4 compare the methods on their respective adaptive histories, so these finite-sample
comparisons also reflect the data collected under each allocation rule. The gains in Layers 1–4 sum
to the total percentage reduction,
100(
1−bVLEAP r(bπLEAP r)
bVREG(bπREG))
.
These gains use fitted variance criteria and can differ from reductions in the empirical variance of
ATE estimates across replications. The population order in Theorem 3 does not imply a nonnegative
difference in every finite-sample replication.
Precision and welfare gains under Objective II.Under Objective II, an unfavorable outcome
is a PHQ-9 score of at least 15. The welfare gains follow the optimized-risk comparisons in Eq. (30),
using estimates from the final trial data. For each evaluation dataset, the estimated risk and
common precision budget, withκ= 0.10 as in the main text, are
bLF
T(e) =X
jbpjn
ejbµF
T,j,1+ (1−e j)bµF
T,j,0o
,
CT=(1 +κ) min
e∈EδbVREG(e).
The corresponding estimated feasible set for methodgis
bEg,II(CT) ={e∈ E δ:bVg(e)≤C T}.
Within each evaluation, all estimates use the same trial data, so methods share the estimated risks
and precision budget while their variance criteria determine their feasible allocations. This is the
terminal version of Eqs. (10)–(11). All reported terminal problems are feasible.
Layers 1–3 use the finalLEAP ftrial data. Let beREG,IIminimize bLF
T(e) over bEREG,II(CT). The
56

LLM-enhanced precision gain holds this allocation fixed,
Layer 1 = 100bVREG(beREG,II)−bVZS(beREG,II)
bVREG(beREG,II).
The design-enhanced and few-shot-enhanced welfare gains compare optimized risks under the com-
mon budget. With positive reference values in every replication,
Layer 2 =100mine∈bEREG,II (CT)bLF
T(e)−mine∈bEZS,II(CT)bLF
T(e)
mine∈bEREG,II (CT)bLF
T(e),
Layer 3 =100mine∈bEZS,II(CT)bLF
T(e)−mine∈bELEAPf,II(CT)bLF
T(e)
mine∈bEREG,II (CT)bLF
T(e).
The RAG-enhanced welfare gain compares normalized risks from the two LEAP trials, each using
its own estimated risks, budget, andREGreference,
Layer 4 = 100

mine∈bELEAPf,II(CT)bLF
T(e)
mine∈bEREG,II (CT)bLF
T(e)
| {z }
evaluated onLEAP ftrial data−mine∈bELEAPr,II(CT)bLF
T(e)
mine∈bEREG,II (CT)bLF
T(e)
| {z }
evaluated onLEAP rtrial data

.
Thus the welfare gains in Layers 2–4 sum to
100

1−mine∈bELEAPr,II(CT)bLF
T(e)
mine∈bEREG,II (CT)bLF
T(e)

,
where all quantities are evaluated using the finalLEAP rtrial data. Layer 4 includes both demon-
stration and external knowledge retrieval and the resulting changes in allocations and observed
data. Layer 1 measures precision at a fixed allocation and is not added to the welfare gains.
For the reported gains, ratios are calculated within each replication and then averaged over the
Rreplications. Monte Carlo standard errors (MCSEs) are the standard deviations of replication-
level quantities divided by√
R. Differences and ratios are computed before rounding.
S8.2 Results atN= 1000
The results atN= 1000 supplement the main-text comparisons with precision trajectories, ob-
served unfavorable-outcome rates, optimized risks, and retrieval costs. At each checkpoint, empir-
ical variance is the sample variance of the ATE estimates across replications.
Stagewise precision under Objective I.The LLM-based methods reachREG’s terminal em-
pirical variance of 0.0679 beforeN= 1000, as shown in Figure S1. Linear interpolation at the first
downward crossing between consecutive 10-participant checkpoints gives approximately 737, 695,
57

and 635 participants forZS,LEAP f, andLEAP r, respectively. These crossing points correspond to
26.3%, 30.5%, and 36.5% fewer participants. The comparison describes empirical variance trajec-
tories after exploration, with all 200 replications retained at each checkpoint.
200 400 600 800 1000Cumulative enrolment Nt0.050.10.20.51.0Variance of ˆτ
Benchmark: REG@1000REG ZSLEAPfLEAPr
600 650 700 7500.020.040.060.08
Reach benchmark:ZS N≈736.8LEAPf N≈694.9LEAPr N≈635.3smaller Nt is betterzoom: Nt600750
Figure S1: Stagewise empirical ATE variance under Objective I for trials withN= 1000,T= 100,
andn t= 10, overR= 200 replications. The inset compares the LLM-based methods at the
terminal precision ofREG.
Observed unfavorable outcomes and optimized risk under Objective II.The observed
unfavorable-outcome rate in each replication isN−1P
t,i1(Yit≥15), including exploration. Its
mean is 0.1127, 0.0983, 0.0969, and 0.0926 forREG,ZS,LEAP f, andLEAP r, respectively. The paired
reduction fromREGtoLEAP ris 20.05 unfavorable outcomes per 1000 participants, with Monte Carlo
standard error 0.45.
The terminal optimized risk is obtained by reoptimizing allocation using the risks and variance
criteria estimated from the final trial data, as defined in Section S8.1. Its mean is 96.1932 and
90.7770 per 1000 participants forLEAP fandLEAP r, respectively, with a paired difference of 5.42 and
Monte Carlo standard error 0.21. The observed rate above averages outcomes under all allocations
used during the trial.
Retrieval cost.Adding external knowledge to demonstration retrieval requires an average of
205,052 additional input tokens per trial atN= 1000, pooled over the 200 replications under
each objective. The token count includes retrieved context in calls made during exploration,
demonstration-based prediction, and fallback. Counts use the Qwen3-8B tokenizer on the full
chat-formatted input. Retrieval also requires similarity calculations for participant examples and
external knowledge.
S8.3 Results atN= 500
TheN= 500 analysis examines estimation precision, welfare gains, and confidence interval coverage
with fewer trial participants. It uses the first 50 stages of theN= 1000 trials, including the same
58

initial 50 exploration participants. All other settings for the four adjusted methods are unchanged.
Estimates, variance criteria, precision budgets, and optimized risks are recomputed from the 500
accumulated records in each replication.
Empirical SD is the standard deviation of ATE estimates across replications. Average SE is the
mean estimated standard error. Coverage is the proportion of nominal 95% confidence intervals
containing the true ATE.
Operating characteristics.AtN= 500, all three LLM-based methods have lower empirical
SDs thanREGunder Objective I, withLEAP rhaving the smallest (Table S1). Absolute biases are
below 0.04 under Objective I and 0.07 under Objective II. Coverage ranges from 93.5% to 95.0%
under Objective I and from 90.5% to 94.5% under Objective II. In the latter setting, empirical
SDs exceed average SEs by approximately 5%–11%, indicating some underestimation of sampling
variability atN= 500. The Monte Carlo standard errors of the reported coverage estimates range
from 1.5 to 2.1 percentage points.
Table S1: Finite-sample performance of the four adjusted estimators atN= 500,T= 50, and
nt= 10, overR= 200 replications. SD denotes empirical standard deviation, SE denotes estimated
standard error, and coverage is for nominal 95% confidence intervals.
Method|Bias|Empirical SD Average SE SD/SE Coverage
Objective I (statistical efficiency)
REG0.0391 0.3513 0.3484 1.0083 0.9500
ZS0.0367 0.3183 0.3063 1.0391 0.9350
LEAP f 0.0233 0.3198 0.2997 1.0672 0.9400
LEAP r 0.0277 0.3001 0.2871 1.0455 0.9400
Objective II (participant welfare)
REG0.0648 0.3841 0.3646 1.0536 0.9300
ZS0.0664 0.4035 0.3634 1.1104 0.9050
LEAP f 0.0632 0.3912 0.3609 1.0841 0.9450
LEAP r 0.0696 0.3967 0.3574 1.1098 0.9200
Layer gains.All four layers have positive mean gains in Figure S2. Under Objective I, the total
variance reductions relative toREGare 25.97% forLEAP fand 32.05% forLEAP r. Under Objective II,
Layer 1 provides a 13.42% precision gain, while the welfare gains are 15.25% forLEAP fand 19.44%
forLEAP r. These gains use the fitted criteria and normalization in Section S8.1. In particular, a
positive mean few-shot gain need not imply a lower empirical SD thanZSin Table S1.
Residual variances.As in Figure 3, the stratum-weighted residual varianceP
jbpjbS2,P
T,j,ddescribes
the outcome variation remaining after methodP’s final regression under Objective I. AcrossREG,
ZS,LEAP f, andLEAP r, mean residual variances decrease from 7.84 to 2.96, 2.59, and 2.16 in control
and from 22.03 to 21.27, 20.96, and 19.90 in treatment. These reductions help explain the precision
gains because residual variances enter the ATE estimator’s asymptotic variance.
59

0 5 10 15 20
Layer gain (%)Layer 1
Layer 2
Layer 3
Layer 419.20
3.46
3.31
6.08
0 5 10 15 20
Layer gain (%)Layer 1
Layer 2
Layer 3
Layer 4precision
welfare13.42
13.41
1.84
4.19(a)  Objective I
(b)  Objective IIFigure S2: Four-layer gains atN= 500. (a) Efficiency gains under Objective I. (b) Layer 1 precision
gain and Layers 2–4 welfare gains under Objective II. Gains are percentages of the corresponding
REGvariance or unfavorable-outcome risk defined in Section S8.1. Bars show means±1.96 Monte
Carlo standard errors overR= 200 replications.
Stagewise precision under Objective I.In Figure S3,ZS,LEAP f, andLEAP rreachREG’s
terminal empirical variance at approximately 371, 370, and 315 participants, respectively. Using
the unrounded crossing points, these correspond to 25.88%, 26.07%, and 36.95% fewer participants
than 500. The comparison uses empirical variance across replications, rather than the variance
estimates used in the layer decomposition. Early-stage estimates are more variable, including the
LEAP fpeak atN t= 100. All 200 replications are retained at every checkpoint.
100 200 300 400 500Cumulative enrolment Nt0.10.20.51.0Variance of ˆτ
Benchmark: REG@500REG ZSLEAPfLEAPr
300 320 340 360 380 4000.050.100.15
Reach benchmark:ZS N≈370.6LEAPf N≈369.7LEAPr N≈315.2smaller Nt is betterzoom: Nt300400
Figure S3: Stagewise empirical ATE variance under Objective I for trials withN= 500,T= 50,
andn t= 10, overR= 200 replications. The main panel uses a logarithmic vertical axis. The inset
compares the LLM-based methods at the terminal precision ofREG.
60

Allocations and cell counts.Mean observed treatment proportions are lower under Objective
II than Objective I in both strata for every method (Table S2). Each applicable safeguard for
unavailable estimates or an empty estimated feasible set was used in fewer than 1% of the 9000
post-exploration updates per method and objective.
Table S2: Allocation and cell counts atN= 500,T= 50, andn t= 10, overR= 200 replications.
Allocation entries are mean observed treatment proportions within strata. The last two columns
give the mean and minimum male treatment-cell counts under Objective II.
Objective I Objective II Male treatment count
Method Female Male Female Male Mean Minimum
REG0.6142 0.6103 0.4717 0.4426 54.7250 24
ZS0.7047 0.7154 0.3973 0.3539 43.7250 13
LEAP f 0.7120 0.7175 0.3918 0.3535 43.6350 12
LEAP r 0.7229 0.7274 0.3735 0.3369 41.5950 11
S8.4 Larger stages atN= 500
The stage-size analysis examines whether the gains persist with fewer allocation updates at fixed
N= 500. The coarser setting usesT= 25 stages of sizen t= 20. The outcome models, prediction
settings, knowledge base, and allocation objectives remain unchanged. Initial exploration uses three
stages with 60 participants, compared with five stages and 50 participants in theT= 50 setting.
Each mean layer gain changes by less than 0.3 percentage points between these settings, as shown
in Table S3. The total variance reduction forLEAP ris 31.72% in the coarser setting, compared with
32.05% in the finer setting. The corresponding welfare gains are 19.23% and 19.44%. The positive
gains therefore persist in this setting, with both larger stages and more exploration participants.
Table S3: Mean layer gains atN= 500 overR= 200 replications. Entries are percentages, and
the final column gives paired coarser-minus-finer differences in percentage points with Monte Carlo
standard errors. Under Objective II, Layer 1 measures precision, while Layers 2–4 measure welfare.
Exploration includes 50 participants in the finer setting and 60 in the coarser setting.
T= 50, n t= 10T= 25, n t= 20 Difference (MCSE)
Objective I
Layer 1 19.2002 19.0407−0.1595 (0.0283)
Layer 2 3.4629 3.5149 +0.0520 (0.0538)
Layer 3 3.3060 3.2555−0.0505 (0.0935)
Layer 4 6.0826 5.9083−0.1743 (0.1117)
Objective II
Layer 1 13.4197 13.4838 +0.0641 (0.0654)
Layer 2 13.4074 13.4745 +0.0671 (0.0659)
Layer 3 1.8442 1.8266−0.0176 (0.0769)
Layer 4 4.1895 3.9241−0.2654 (0.1220)
61