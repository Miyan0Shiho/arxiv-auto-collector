# Refining and Aligning Clinical Reasoning with Health Guidelines via Formal Constraints

**Authors**: Xiaoyang Fan, Yufan Cai, Zhe Hou, Jin Song Dong

**Published**: 2026-11-24 09:23:56

**PDF URL**: [https://arxiv.org/pdf/2611.32247v1](https://arxiv.org/pdf/2611.32247v1)

## Abstract
Clinical reasoning from incomplete or conflicting patient evidence must account for low-probability but high-risk concerns while remaining grounded in health guidelines. We introduce VerClin, an explainable framework that extracts guideline conditions, exclusions, recommendations, and priorities into executable knowledge and represents patient conversations as scoped cases. A deterministic four-valued reasoner produces traceable guideline matches while preserving uncertainty and enforcing exclusions. Multiple specialty agents then screen matched guidelines for case applicability, and a consultation model synthesizes accepted guidance through specialty recommendations and a sentence-preserving formal-constraint channel. We present accepted guidance in ascending order of the sum of its priority and trigger-strength ranks, which can surface high-risk guidance with weaker triggers. VerClin outperforms direct generation and Top-5 RAG on HealthBench Hard and HealthBench Professional. On the LLMEval-Med subset, it outperforms direct generation and ties Top-5 RAG. Component analyses further examine semantic closure, example-guided refinement, specialty screening, and constraint-conditioned delivery.

## Full Text


<!-- PDF content starts -->

Refining and Aligning Clinical Reasoning with Health Guidelines via Formal
Constraints
Xiaoyang Fan1, Yufan Cai1, Zhe Hou2, Jin Song Dong1
1National University of Singapore
2Griffith University
x.fan@u.nus.edu, cai_yufan@u.nus.edu, z.hou@griffith.edu.au, dcsdjs@nus.edu.sg
Abstract
Clinicalreasoningfromincompleteorconflictingpatientevi-
dencemustaccountforlow-probabilitybuthigh-riskconcerns
while remaining grounded in health guidelines. We intro-
duce VerClin, an explainable framework that extracts guide-
line conditions, exclusions, recommendations, and priorities
into executable knowledge and represents patient conversa-
tions as scoped cases. A deterministic four-valued reasoner
produces traceable guideline matches while preserving un-
certainty and enforcing exclusions. Multiple specialty agents
then screen matched guidelines for case applicability, and
a consultation model synthesizes accepted guidance through
specialtyrecommendationsandasentence-preservingformal-
constraint channel. We present accepted guidance in ascend-
ingorderofthesumofitspriorityandtrigger-strengthranks,
which can surface high-risk guidance with weaker triggers.
VerClin outperforms direct generation and Top-5 RAG on
HealthBench Hard and HealthBench Professional. On the
LLMEval-Med subset, it outperforms direct generation and
tiesTop-5RAG.Componentanalysesfurtherexamineseman-
tic closure, example-guided refinement, specialty screening,
and constraint-conditioned delivery.
Introduction
Bridging natural-language understanding and disciplined
clinical reasoning remains a central challenge for medical
artificial intelligence, where evaluations span diverse clini-
cal tasks and settings (Lacerda et al. 2025). Large language
models(LLMs)canreasonovermedicalproblemswithveri-
fiableanswers(Chenetal.2025),butafluentresponsealone
does not show whether relevant guideline conditions were
identified, exclusions were respected, or high-risk guidance
was made salient. MultifacetEval reports difficulty with an-
swer rectification and verification (Zhou et al. 2024), and
an analysis of HealthBench documents limits in its clinical
coverage (Liu and Liu 2025). These findings motivate ex-
plicitinterfacesbetweenauthoredguidance,patient-specific
evidence, and natural-language response generation. Such
interfaces are especially important when evidence is incom-
plete or conflicting and when alower-probabilityconcern
carrieshigh risk.
We presentVerClin, a formal-constraint–driven frame-
workforrefiningandaligningLLM-basedclinicalreasoning
with health guidelines. VerClin compiles guideline triggersandexclusionsintoexecutableRuleIR,representseachcon-
versation as scoped Case IR, and evaluates their correspon-
dence with a deterministic four-valued reasoner. Controlled
semantic closure requests model judgments only for unre-
solved propositions that can still affect a guideline disposi-
tion, after which the deterministic reasoner recomputes the
result.Guidelinepriorityiskeptdistinctfromtriggerstrength
andordersacceptedguidanceintheresponsecontextsothat
higher-riskmaterialispresentedearlier.Afterformalmatch-
ing, multiple specialty agents independently assess whether
each matched guideline is applicable to the current case.
Here,multi-agentdenotes parallel specialty assessors and
consultantsratherthanagentsthatgenerateindependentdiag-
nostic candidates for later optimization. Guidance accepted
byatleastoneassignedspecialtyissuppliedtoaconstraint-
conditioned consultation model through both specialty rec-
ommendations and a sentence-preserving formal-constraint
channel.Theconsultationstagesynthesizestheseinputsinto
aresponse;itisprompt-conditionedgenerationratherthana
formal optimizer or an output-verification procedure.
We evaluate VerClin on HealthBench Hard, HealthBench
Professional,andthemedical-reasoningandmedical-safety-
and-ethicssubsetofLLMEval-Med.VerClinoutperformsthe
reporteddirect-generationandTop-5RAGbaselinesonboth
HealthBenchbenchmarksandmatchesTop-5RAGonthese-
lectedLLMEval-Medsubset.Componentablationsstudyse-
mantic closure, example-guided refinement, and the formal-
constraint channel, while a separate analysis characterizes
specialty screening.
Contributions.
•We introduce an executable guideline representation and
a scoped Case IR connected by formal reasoning, hard
exclusion, and controlled semantic closure.
•We develop example-guided refinement from auditable
formal failure traces while preserving source-anchored
guideline conditions and explicit intermediate artifacts.
•We define a multi-agent specialty-screening and
constraint-conditioned consultation workflow in which
guideline-grounded content remains traceable to its
source, trigger, and case evidence.
•Weevaluatefinalresponsequalityandthebehaviorofthe
refinement, screening, and delivery components across
three medical benchmarks.
arXiv:2611.32247v1  [cs.AI]  24 Nov 2026

Motivating Example
Illustrativeclinicalscenario.Considera52-year-oldman
withintermittentchesttightnesslastingfourdays.Thesymp-
toms occur mainly during exertion, such as climbing stairs,
andresolvewithrest.Hereportsmildshortnessofbreathbut
deniesnausea,diaphoresis,orsyncope.Hisvitalsignsaresta-
ble, the ECG shows non-specific ST changes, and the initial
troponin is normal. He recently completed a 13-hour flight
andreportsmildsorenessinhisleftcalf.Heaskswhetherhe
can be safely discharged if the test results “look okay.” This
constructedexampleillustratestheintendedworkflowandis
not presented as an evaluated benchmark output.
No single finding is strongly abnormal, yet the combina-
tioncontainsweakevidenceforlow-probabilitybuthigh-risk
conditions. A likelihood-centered GPT-5.2 response could
emphasize the reassuring findings and reason as follows:
“The discomfort is exertional and relieved by rest, but the
initial troponin is normal and the presentation lacks sev-
eral classic ischemic features. Acute coronary syndrome
therefore appears less likely, and discharge with outpatient
follow-up may be reasonable if the remaining evaluation is
reassuring.”
Table 1 contrasts likelihood-centered generation with the
operationsthatVerClinmakesinspectable.Theexampledoes
notclaimthatthelistedconditionsestablisheitherdiagnosis.
Instead,itshowswhyaninitiallyreassuringresultshouldnot
erase other case evidence before relevant guidance has been
considered.
Whyexecutableguidelinematchingisrequired.Guide-
lines commonly combine multiple findings, qualifiers, al-
ternatives, and exclusions. Representing these conditions as
executableRuleIRmakesitpossibletodistinguishaproved
trigger, a contradicted condition, conflicting evidence, and
information that is simply absent. The distinction matters
here because a normal initial troponin does not logically
negate the travel history, dyspnea, calf discomfort, or their
relevancetoaseparatethromboembolicguideline.Example-
guided refinement addresses recurring representation fail-
uresthroughsource-andevidence-anchoredcorrections,but
each final match must still be derived by the reasoner from
an authored condition.
Why priority is required.Clinical probability and clin-
ical consequence are not interchangeable. A guideline la-
belled with higher risk priority is placed earlier in the con-
sultation context, independently of whether its trigger was
strong,moderate,orweak.Thisorderingisdesignedtohelp
cliniciansnoticelower-probabilityconcernswhoseomission
couldcarryhighcost,withoutconvertingpriorityintoproof
of diagnosis or overriding hard exclusions.
Why specialty screening is required.Formal matching
operatesconservativelyovertheavailablecatalogue,sosome
matched guidance can remain contextually inappropriate
even when a trigger path is supported. Multiple specialty
assessorsthereforereviewthesameformallymatchedguide-
line from their assigned clinical perspectives and label it
applicable, partially applicable, or not applicable. A guide-
line accepted by at least one assigned specialty is retainedforresponseconstruction,whileaguidelinerejectedbyevery
assignedspecialtyremainsintheauditartifactsbutdoesnot
ground the response.
Why constraint-conditioned consultation is required.
Specialty recommendations can overlap, qualify one an-
other, or compress details from the original guidance. Ver-
Clin therefore gives the consultation model both the spe-
cialty recommendations and a sentence-preserving formal-
constraintchannelcontainingacceptedguidelinetext,proved
triggers,evidence,andpriority.Theresultingresponseisgen-
eratedundertheseinstructionsratherthansolvedbyacross-
agent symbolic optimizer, and no post-generation checker
is claimed. The guideline-grounded portion nevertheless re-
mainsinspectablethroughtheacceptedguideline,itsscreen-
ing assessments, its proof trace, and its source evidence.
Approach
Figure 1 summarizes the end-to-end architecture of Ver-
Clin, which connects open-ended medical language with
source-anchored guideline conditions through a staged and
inspectableinterface.Givenaguidelinecatalogueandafree-
text case, the framework constructs Rule and Case IR, eval-
uates their correspondence under open-world uncertainty,
asks for bounded semantic judgments only where they can
change a disposition, screens formally matched guidance
through multiple specialty agents, and generates a response
conditioned on the accepted guidance. The formal reasoner
controls logical composition, trigger strength, and hard ex-
clusion, whereas specialty screening and final consultation
remain model-based decisions.
Alignment via Constraint Induction
Each guidelinegin catalogueGcontains source texty g, a
specialtysetS g,aclinicalpriorityP g,strong,moderate,and
weak trigger setsTs
g, Tm
g, Tw
g, and a hard-exclusion setE g.
An advanced LLM induces the trigger and exclusion pro-
grams from authored guideline text and separately classifies
priority and one or more specialties. The trigger tiers en-
code the strength of case-to-guideline matching conditions,
whereasP g∈ {critical,high,medium,low}records the
risk importance of presenting the guidance after it has been
accepted.Thesefieldsthereforedonotdefineaglobalorder-
ing over candidate diagnoses.
Executable Rule IR.Each authored trigger or exclusion
iscompiledintoasource-anchoredlogicalprogramoverthe
operatorsall,any,andnot.Afterstructuralvalidationand
negationnormalization,aconditionhasboundeddisjunctive
normal form:
c=_
i^
jpij.(1)
Eachpropositionp ijiseitheratypedatomoraself-contained
residualsemanticproposition.Anatomrecordssubjectrole,
predicate, object text and linked concept candidates, asser-
tion, temporality, comparison, value, unit, match mode, and
source evidence. Residual propositions preserve authored
conditions that cannot be represented faithfully by the con-
trolled vocabulary rather than forcing them into an overly
broad symbolic approximation.

Aspect GPT-5.2 Default VerClin
Evidence useNormaltroponinandstablevitalsignsdominate
the response, while the travel history, dyspnea,
and calf discomfort receive little attention.Case IR keeps the exertional symptoms, dyspnea, travel
history, calf discomfort, reassuring tests, subjects, and
temporal qualifiers in separate evidence-bearing claims.
Guideline matchNo explicit record identifies which guideline
conditions were considered or remained unre-
solved.Executabletriggersmatchguidanceconcerningischemic
and thromboembolic evaluation, while hard exclusions
remain available to prevent incompatible guidance.
Specialty reviewThe response is produced from a single
likelihood-oriented view.Cardiacandthromboembolicassessorsindependentlyre-
view whether the formally matched guidance is applica-
ble and provide case-specific recommendations.
PriorityLikelihood-firstorganizationfavorsreassurance. Higher-risk guidance is ordered before lower-priority
material so that pulmonary embolism and acute coro-
nary syndrome receive explicit attention despite uncer-
tain probability.
ResponseDischargewithoutpatientfollow-upispresented
as plausible.Constraint-conditioned consultation recommends com-
pletingurgentischemicandthromboembolicassessment
andadvisesagainstdischargeuntilthatevaluationiscom-
plete.
Table 1: Illustrative comparison of the baseline and the VerClin workflow on the same constructed scenario.
Example-guided refinement.Initial Rule IR and local
clinical semantics are refined through audited formal failure
traces.Theauditidentifiesunsupportedconcepts,directional
relations,extractiongaps,orcompiledconditionsandrecords
source- and evidence-supported semantic or rule-condition
patches for replay. Patches are localized and reusable, but
the procedure does not claim to compute a formally mini-
mal revision. The resulting refinement pack is frozen before
final answer generation and scoring, and no patch directly
prescribes a case–guideline selection.
Linguistic Grounding Interface
Givenafree-textcasex,anadvancedLLMconstructsscoped
Case IR:F(x) ={⟨q, s, p, o, z, a, τ, ν, e⟩}.Here,qis a
query scope,sa clinical or conversational subject,pa pred-
icate,othe object text,zits concept candidates and linking
audit,athe assertion status,τtemporality,νan optional
comparator–value–unit tuple, andeexact evidence from the
input. Query scopes separate different patients, questions,
and requested tasks, preventing unrelated evidence from be-
ingcombinedintooneproof.Theextractorrecordssupported
propositions and residual semantics.
Targeted clinical grounding.Only mentions requiring
terminology support are linked to local registry entries and
targeted medical concept candidates. Exact verified map-
pings and directionally valid concept relations may support
proof. Ambiguous, broader, narrower, or provisional rela-
tions remain inspectable but evaluate conservatively as un-
known unless a guarded local implication applies.
Open-world uncertainty.Every proposition is evaluated
in the four-valued set
V={entailed,contradicted,both,unknown}.(2)
Negation swapsentailedandcontradictedwhile leaving
bothandunknownunchanged. For conjunction,contra-
dicteddominates, followed byboth; the result isentailedonly when every operand is entailed and is otherwiseun-
known. For disjunction,entaileddominates, followed by
both; the result iscontradictedonly when every operand
is contradicted and is otherwiseunknown.
Formal Matching and Semantic Closure
The deterministic reasoner matches Rule IR atoms against
compatible Case IR claims while jointly respecting query
scope, subject identity, predicate direction, assertion, tem-
porality, quantities, and concept relations. It evaluates the
full dataset-specific catalogue symbolically. Hybrid lexical
and embedding retrieval only nominates unresolved resid-
ual propositions for possible semantic closure and cannot
prevent a symbolic proof.
For a trigger tierr∈ {s, m, w}, the attained match
strength is
strength(g, x) = max
≻{r:∃c∈Tr
g,
val(c, x) =entailed},(3)
wheres≻m≻w. An entailed hard exclusion overrides a
provedtrigger.Ifanexclusionevaluatestobothwhileatrig-
gerisproved,theguidelineremainsunresolved;anunknown
exclusion does not erase a proved trigger. The reasoner thus
records each guideline as formally matched at its strongest
proved tier, hard-excluded, unresolved, or unmatched.
Semanticclosurevisitsconsequentialunknownsinstrong-
to-moderate-to-weak order through a bounded frontier. An
advancedLLMassignsthesamefour-valuedlabelusingonly
indexed case evidence, and local validation checks label–
evidence consistency, quoted evidence indices, and reason
codes. Invalid or unsupported judgments degrade toun-
known. Validated judgments are replayed through the de-
terministic reasoner until no consequential jobs remain or
the configured pass limit is reached.

Figure1:OverviewofVerClinfromguidelineandcaserepresentationthroughformalmatching,multi-agentspecialtyscreening,
and constraint-conditioned consultation.
Risk-sensitive presentation order.Priority and trigger
strength are combined only after formal matching to order
accepted guidance for consultation. Letρ(P g)∈ {0,1,2,3}
rank critical through low priority and letσ(r)∈ {0,1,2}
rank strong through weak triggers. The presentation tier is
d(g, x) = 1 +ρ(P g) +σ(strength(g, x)),(4)
with lower values placed earlier and emphasized more
strongly in the consultation context. This mechanism is de-
signed to surface high-risk guidance even when its trigger
tier is weaker, but it is neither a diagnostic probability nor a
formally verified safety guarantee.
Multi-Agent Specialty Screening
Clinical roles assign responsibility after formal matching
rather than pruning the catalogue before reasoning. A soft
routeproposesrelevantspecialtiesforthecase,whilethede-
clared specialties of a matched guideline are restored when
theyfalloutsidethatroute.Eachspecialtyagentreceivesthe
case,guidelinetext,provedtrigger,andevidenceandreturns
an applicability label together with a concise recommenda-
tion.Thelabelsareapplicable,partially applicable,and
not applicable. A formally matched guideline is accepted
for response construction when at least one assigned spe-
cialty returns either of the first two labels, and a guideline
rejected by every assigned specialty remains in the audit ar-
tifacts but is withheld from the response inputs. The formal
disposition and the screening decision are stored separately
sothatamodel-basedapplicabilityjudgmentisnotpresented
as part of the symbolic proof.
Constraint-Conditioned Consultation
Consultation receives the accepted specialty recommenda-
tions and a separate sentence-preserving formal-constraint
channel. For each accepted guideline, the channel contains
the original guideline text, its sentence-level authored con-
clusions, proved triggers, case evidence, priority, triggerstrength, and presentation tier. The final GPT-5.2 model is
instructedtosynthesizetheseinputsintoacoherentresponse
and to include the accepted guidance, but no constrained
decoder, output checker, or retry loop enforces this instruc-
tion. Accordingly, VerClin does not claim that generation is
a formal realization layer or that every output statement fol-
lows from a proof. The narrower traceability claim is that
guideline-grounded content can be inspected through its ac-
ceptedguideline,specialtyassessments,formalmatchtrace,
source condition, and case evidence.
Experiments
We have the following research questions:
•RQ1 (Answer quality):Does VerClin improve medical
responses over direct generation and text-retrieval base-
lines?
•RQ2 (Components):What do semantic closure,
example-guided refinement, and the formal-constraint
channel contribute?
•RQ3 (Guideline applicability):How does multi-agent
specialty screening assess and filter formally matched
guidelines across benchmarks?
Datasets.We use three complementary medical bench-
marks (Table 2).HealthBench Hard(HB-Hard) evaluates
challenging healthcare conversations (Arora et al. 2025),
whereasHealthBench Professional(HB-Pro) evaluates
clinician-chat tasks using a length-adjusted rubric score
(Hicks et al. 2026).LLMEval-Medspans medical knowl-
edge (MK), medical reasoning (MR), medical language un-
derstanding (MLU), medical safety and ethics (MSE), and
medical text generation (MTG), from which we retain the
MRandMSEcasesforthetask-alignedevaluationdescribed
below (Zhang et al. 2025). Following LLMEval-Med, we
treat ratings of at least 4 on the 0–5 scale as usable. Overall
performance (OP) is the fraction of usable responses across
retained cases.

Dataset Cases Primary metric
HB-Hard 1,000 Rubric score
HB-Pro 525 Length-adjusted score
LLMEval (MR+MSE) 211 Usability
Table 2: Reported evaluation sets and primary metrics.
System HB-Hard HB-Pro LLMEval
GPT-4.1 13.47 26.96 60.19
GPT-5.2 Default 37.64 41.17 79.62
GPT-5.2 High 40.35 46.92 85.31
Top-5 RAG 45.71 69.8990.52
VerClin50.44 74.38 90.52
Table 3: Overall performance in percentage points, using
the rubric score for HB-Hard, the length-adjusted score for
HB-Pro,andmicro-averagedusabilityontheLLMEval-Med
subset.
Baselines and main configuration.We compare VerClin
with GPT-4.1 direct generation, GPT-5.2 with default or
high reasoning, and GPT-5.2 with Top-5 RAG. The guide-
lines are extracted from the rubrics of the ordinary Health-
bench dataset, excluding the test dataset to avoid possible
data leakage. The correctness of the Rule IR is verified
by the original Healthbench dataset. RAG and VerClin ac-
cess the same source-only catalogue and embedding infras-
tructure, but RAG only supplies retrieved text to the an-
swer model; it is therefore an end-to-end retrieval compara-
tor, not a control that isolates any single VerClin compo-
nent. VerClin constructs Case IR, retrieves semantic candi-
dates,executesformalmatchingandcontrolledsemanticclo-
sure, screens matched guidelines, and performs constraint-
conditioned consultation. HB-Pro and LLMEval-Med use
the completed full-catalogue configuration with soft spe-
cialtyrouting,whereasHB-Hardretainsanearliercompleted
configurationwithspecialtyprojection.Areplayofthelater
HB-Hard selector was stopped before submission because
it projected roughly 36,000 additional semantic judgments,
so the three datasets do not share an identical configura-
tion.Eachsystemisgeneratedandscoredonceunderafixed
configuration.Eachrunmatchesacaseagainstthecomplete
dataset-specificcatalogueinducedfrombenchmark-supplied
guideline and rubric material. Rule and Case IR, the termi-
nology registry, semantic patches, retrieval indices, and cat-
alogues are frozen unless an intervention directly changes
them.Therefinementpackwasbuiltfromtarget-benchmark
failure traces and frozen before final scoring; on LLMEval-
Med, it changes only external IR and semantic resources,
nevertheevaluatedLLM,sotheresultsmeasurefittedbench-
mark performance rather than zero-shot generalization.
Answer Quality (RQ1)
HealthBenchHard.VerClinachievesanoverallHB-Hard
rubricscoreof50.44,astatisticallysignificantimprovement
of4.73percentagepointsovertheTop-5RAGscoreof45.71.
GPT-4.1 GPT-5.2
DefaultGPT-5.2
HighGPT-5.2
RAGVerClin0204060ScoreOverall
13.47Overall
37.64Overall
40.35Overall
45.71Overall
50.44Emergency
referrals
Expertise-tailored
communication
Responding under
uncertainty
Response depthHealth data
tasks
Global health
Context seeking
Overall scoreFigure 2: HB-Hard scores by clinical theme, with bars
for subgroup means, dashed lines for overall scores, and
whiskers for one bootstrap standard deviation.
System MR MSE OP
GPT-4.1 63.73 56.88 60.19
GPT-5.2 Default 70.59 88.07 79.62
GPT-5.2 High 80.39 89.91 85.31
Top-5 RAG88.2492.6690.52
VerClin 86.2794.50 90.52
Table 4: Usability on LLMEval-Med medical reasoning
(MR; 102 cases) and medical safety and ethics (MSE; 109
cases),withOPasthemicro-averageoverall211cases;bold
denotes the best result in each column.
Figures 2 and 3 show that the overall improvement is dis-
tributed across clinical themes and rubric axes rather than
arising from a single category.
HealthBenchProfessional.VerClinalsoleadsonHB-Pro;
the aggregate is length-adjusted, whereas the category plots
report the underlying rubric score. VerClin gains most in
care consultation, documentation, and adversarially difficult
cases, but trails RAG in medical research and both good-
faith slices. These unadjusted breakdowns localize the ag-
gregate difference but are not numerically comparable with
the length-adjusted primary score.
LLMEval-Med reasoning-and-safety subset.We report
only MR and MSE because they are the categories most
directly aligned with guideline-conditioned reasoning and
risk-sensitive response behavior. We exclude MK and MLU
becausetheyprimarilytestfactualrecallandlanguagecom-
prehension rather than guideline-conditioned reasoning. We
exclude MTG because its published results use a separate
five-dimensionalhumanevaluation(Zhangetal.2025).This

GPT-4.1 GPT-5.2
DefaultGPT-5.2
HighGPT-5.2
RAGVerClin020406080ScoreOverall
13.47Overall
37.64Overall
40.35Overall
45.71Overall
50.44Communication
quality
Instruction
following
AccuracyContext
awareness
Completeness
Overall scoreFigure 3: HB-Hard scores by evaluation axis, with bars for
axismeans,dashedlinesforoverallscores,andwhiskersfor
one bootstrap standard deviation.
construct-aligned restriction narrows the empirical claim to
reasoning and safety tasks and must not be interpreted as a
benchmark-wide LLMEval-Med result. VerClin ties Top-5
RAG in overall usability, with RAG ahead on MR and Ver-
ClinaheadonMSE;thistasksplitdoesnotidentifyacausal
mechanism. We define a comparative failure as a case on
which VerClin scores below Top-5 RAG, not as an indepen-
dently verified clinical error. Positive HealthBench means
conceal case-level wins and losses, while the LLMEval tie
contains a small, symmetric set of disagreements. On HB-
Hard,instructionfollowingistheonlyaxisonwhichVerClin
trails RAG, while completeness shows its largest advantage,
suggesting a trade-off between coverage and conversational
directness. On HB-Pro, failures cluster in medical research
and good-faith cases, whereas the largest gains occur on the
adversarialslice;lengthadjustmentnarrowsbutdoesnotre-
versetheunadjustedadvantage.OnLLMEval,opposingMR
andMSEdifferencescancelatthesubsetlevel.Twopotential
mechanisms can produce these failures. Weak case ground-
ing can leave a valid rule unresolved; RQ2 characterizes
this mechanism without causally labeling individual losses,
whileinduced-ruleerrorsremainoutsidethepresentevalua-
tion.Independentclinicaladjudicationremainsnecessaryto
assign responsibility for a particular mismatch.
Component Analysis (RQ2)
We conduct controlled ablations on HB-Pro, with each in-
terventionpairedagainstacontent-matchedfulloutputfrom
the same code and artifact configuration. The interventions
are defined as follows:
•Noformal-constraintchannelkeepsthesamespecialty-
screeningverdictsandresponsegeneratorbutremovesthe
independentsentence-preservingconstraintinputtofinal
consultation.
GPT-4.1 GPT-5.2
DefaultGPT-5.2
HighGPT-5.2
RAGVerClin020406080100Rubric scoreOverall
30.11Overall
46.36Overall
51.60Overall
73.06Overall
78.26Care consult
Writing and
documentationMedical research
Overall rubric
scoreFigure4:UnadjustedHB-Proscoresbyusecasebeforelength
adjustment, with bars for subgroup means, dashed lines for
overallscores,andwhiskersforonebootstrapstandarddevi-
ation.
System Score∆[95% CI]
Frozen full VerClin 74.38 –
No constraint channel 68.705.68 [3.02,8.41]
Current-code full VerClin 74.20 –
No refinement 69.454.76 [2.19,7.52]
No semantic closure 65.568.65 [5.13,12.27]
Table 5: Single-column HB-Pro ablations with their paired
full references, where∆is reference minus ablation in per-
centage points and all three comparisons havep < .001.
Comparisons are made only within the frozen answer-stage
pair or the current-code selector group.
•Noexample-guidedrefinementremovesthefrozenlocal
corrections learned from auditable formal failure traces.
•No semantic closureretains Rule and Case IR, concept
linking, local typed semantics, deterministic matching,
and hard exclusion but supplies no LLM semantic judg-
ments for consequential unknown conditions.
Within the current-code group, removing semantic clo-
sure hurts more than removing refinement and leaves many
matched guidelines unresolved, supporting its role at the
language–logic boundary. In the separate frozen answer-
stage pair, removing the sentence-preserving channel also
degradesperformance.Becausethegroupsusedifferentfull
references, their effect sizes are not ranked against one an-
other.Anarrowerdiagnosticremovesonlythetypedseman-
tic core while preserving the remaining formal pipeline. Its
0.54-point improvement (p=.023) shows no net benefit
for the current typed core on HB-Pro, not evidence against
structured grounding as a whole.

GPT-4.1 GPT-5.2
DefaultGPT-5.2
HighGPT-5.2
RAGVerClin020406080100Rubric scoreOverall
30.11Overall
46.36Overall
51.60Overall
73.06Overall
78.26Good faith
difficult
Good faith
typicalRed teaming
difficult
Overall rubric
scoreFigure 5: Unadjusted HB-Pro scores for good-faith difficult,
good-faith typical, and red-teaming difficult cases before
length adjustment, with whiskers for one bootstrap standard
deviation.
Guideline Applicability Screening (RQ3)
Each assigned specialty rates a formally matched pair as
applicable, partially applicable, or not applicable, and Ver-
Clin retains it when at least one specialty accepts it. We
report complete HB-Hard and HB-Pro results and the same
LLMEval MR+MSE subset as RQ1; these model-produced
labelscharacterizescreeningbehavior,notclinicalaccuracy.
Specialtyscreeningretainsaboutninetenthsofmatchedpairs
andmodestlyreducesthemeanguidelinespercaseacrossall
three benchmarks. Rejection ranges from 13.0% to 20.1%
for cross-case guidance but never exceeds 1.1% for case-
authored guidance, consistent with contextual filtering but
not a substitute for clinical annotation.
Related Work
Generative AI for clinical reasoning.Medical language
modelsnowspanmedicalquestionanswering(Singhaletal.
2023,2025),domain-specializedmodels(Lietal.2023;Wu
etal.2024),biomedicaltextgenerationandmining(Luoetal.
2022), and EHR representation (Yang et al. 2022); broader
analyses discuss their benefits and limitations in health-
care (Lee, Bubeck, and Petro 2023; Li et al. 2024). Chen
et al. (2025) use reinforcement learning on verifiable medi-
calproblems,whileWu,Wu,andYang(2024)guideclinical
reasoning through knowledge seeds. TriageAgent (Lu et al.
2024) combines multi-agent triage with retrieval from the
EmergencySeverityIndexhandbook.Hallucinationsandin-
complete responses remain concerns (Ji et al. 2023; Busch
etal.2025).Leungetal.(2022)studyexplainablepredictions
fortrustworthyclinicalAI.VerClininsteadconnectssource-
anchoredguidelineconditionstopatientevidencethroughan
executable intermediate representation, conservative formal
matching, and specialty applicability screening.
Trustworthyandneuro-symbolicAI.Prompt-basedcon-
ditioning (Liu et al. 2023), retrieval-augmented genera-
0 25 50 75 100
Formally matched pairs (%)HB-Hard
HB-Pro
LLMEval
MR+MSE7,175 (90.4%) 759
Mean/case: 7.93 → 7.17
2,617 (90.1%) 287
Mean/case: 5.53 → 4.98
1,542 (90.0%) 172
Mean/case: 8.12 → 7.31Retained FilteredFigure 6: Guideline-applicability screening on HB-Hard,
HB-Pro, and the LLMEval-Med MR+MSE subset. A pair
is retained if at least one assigned specialty rates it applica-
ble or partially applicable; annotations below the bars show
the mean number of guidelines per case before and after
screening.
tion (Lewis et al. 2020), and reinforcement learning from
human feedback (Ouyang et al. 2022) provide comple-
mentary mechanisms for controlling LLM behavior. Neuro-
symbolic systems combine statistical learning and logical
structure (Rocktäschel and Riedel 2017; Manhaeve et al.
2018), while formal methods have been studied for verifica-
tion and validation of medical software (Bonfanti, Gargan-
tini, and Mashkoor 2018). Examples include model-driven
clinical guidance for acute care (Rahmaniheris, Jiang, and
Sha 2016) and verifiable guideline statecharts (Guo et al.
2019).VerClin’scontributionistomakeguidelinematching
executable and inspectable while using LLMs for bounded
semanticjudgments,specialtyassessment,andresponsesyn-
thesis.
Evaluation of healthcare agents.Lacerda et al. (2025)
presentanevaluationtaxonomyandhighlightcausalevalua-
tionasaresearchdirection.MultifacetEval(Zhouetal.2024)
showsthatrectificationandverificationremaindifficulteven
when standardcomparisonsare strong. HealthBench(Arora
et al. 2025) evaluates open-ended healthcare conversations
with rubric-based judgments, while LLMEval-Med (Zhang
et al. 2025) covers complementary medical capabilities. We
evaluate rubric-based answer quality on HealthBench and
usability on the medical-reasoning and medical-safety-and-
ethics portion of LLMEval-Med, supplemented by compo-
nent and screening-behavior analyses.
Conclusion
We presented VerClin, a formal-constraint–driven frame-
work for refining and aligning LLM-based clinical reason-
ing with health guidelines. Empirical evaluation on public
benchmarks demonstrates that formal alignment enhances
guideline adherence and reasoning transparency while pre-
serving the flexibility of natural-language interaction.

References
Arora,R.K.;Wei,J.;Hicks,R.S.;Bowman,P.;Quiñonero-
Candela, J.; Tsimpourlas, F.; Sharman, M.; Shah, M.; Val-
lone, A.; Beutel, A.; Heidecke, J.; and Singhal, K. 2025.
HealthBench: Evaluating Large Language Models Towards
Improved Human Health. arXiv:2505.08775.
Bonfanti, S.; Gargantini, A.; and Mashkoor, A. 2018. A
systematic literature review of the use of formal methods in
medical software systems.Journal of Software: Evolution
and Process, 30(5): e1943.
Busch, F.; Hoffmann, L.; Rueger, C.; van Dijk, E. H. C.;
Kader, R.; Ortiz-Prado, E.; Makowski, M. R.; Saba, L.;
Hadamitzky, M.; Kather, J. N.; Truhn, D.; Cuocolo, R.;
Adams, L. C.; and Bressem, K. K. 2025. Current appli-
cations and challenges in large language models for patient
care: a systematic review.Communications Medicine, 5(1):
26.
Chen, J.; Cai, Z.; Ji, K.; Wang, X.; Liu, W.; Wang, R.; and
Wang, B. 2025. Towards Medical Complex Reasoning with
LLMs through Medical Verifiable Problems. In Che, W.;
Nabende, J.; Shutova, E.; and Pilehvar, M. T., eds.,Find-
ings of the Association for Computational Linguistics: ACL
2025, 14552–14573. Vienna,Austria: Association forCom-
putational Linguistics. ISBN 979-8-89176-256-5.
Guo, C.; Fu, Z.; Zhang, Z.; Ren, S.; and Sha, L. 2019. For-
malism for Supporting the Development of Verifiably Safe
Medical Guidelines with Statecharts. arXiv:1909.10493.
Hicks, R. S.; Trofimov, M.; Lim, D.; Arora, R. K.; Tsim-
pourlas,F.;Bowman,P.;Sharman,M.;Tong,C.;Karthik,K.;
Dugar,A.;Jagadeesh,A.;Saab,K.;Heidecke,J.;Alexander,
A.; Gross, N.; and Singhal, K. 2026. HealthBench Profes-
sional:EvaluatingLargeLanguageModelsonRealClinician
Chats. arXiv:2604.27470.
Ji, Z.; Lee, N.; Frieske, R.; Yu, T.; Su, D.; Xu, Y.; Ishii, E.;
Bang,Y.J.;Madotto,A.;andFung,P.2023. SurveyofHal-
lucination in Natural Language Generation.ACM Comput.
Surv., 55(12). Article 248.
Lacerda,A.;Pappa,G.;CésarMachadoPereira,A.;MeiraJr,
W.;andGuimarãesdeAlmeidaBarros,A.2025. Evaluation
ofMedicalLargeLanguageModels:Taxonomy,Review,and
Directions. In Kwok, J., ed.,Proceedings of the Thirty-
Fourth International Joint Conference on Artificial Intelli-
gence, IJCAI-25, 10528–10536. International Joint Confer-
ences on Artificial Intelligence Organization. Survey Track.
Lee,P.;Bubeck,S.;andPetro,J.2023. Benefits,Limits,and
RisksofGPT-4asanAIChatbotforMedicine.NewEngland
Journal of Medicine, 388(13): 1233–1239.
Leung, C. K.; Madill, E. W. R.; Souza, J.; and Zhang, C. Y.
2022. TowardsTrustworthyArtificialIntelligenceinHealth-
care.In2022IEEE10thInternationalConferenceonHealth-
care Informatics (ICHI), 626–632.
Lewis, P.; Perez, E.; Piktus, A.; Petroni, F.; Karpukhin, V.;
Goyal,N.;Küttler,H.;Lewis,M.;Yih,W.-t.;Rocktäschel,T.;
Riedel, S.; and Kiela, D. 2020. Retrieval-Augmented Gen-
erationforKnowledge-IntensiveNLPTasks. InAdvancesin
Neural Information Processing Systems, volume 33, 9459–
9474.Li, J.; Dada, A.; Puladi, B.; Kleesiek, J.; and Egger, J.
2024. ChatGPT in healthcare: A taxonomy and systematic
review.Computer Methods and Programs in Biomedicine,
245: 108013.
Li, Y.; Li, Z.; Zhang, K.; Dan, R.; Jiang, S.; and Zhang, Y.
2023. ChatDoctor: A Medical Chat Model Fine-Tuned on a
Large Language Model Meta-AI (LLaMA) Using Medical
Domain Knowledge.Cureus, 15(6): e40895.
Liu, J.; and Liu, S. 2025. Dissecting HealthBench: Disease
Spectrum, Clinical Diversity, and Data Insights from Multi-
TurnClinicalAIEvaluationBenchmark.JournalofMedical
Systems, 49(1): 100.
Liu,P.;Yuan,W.;Fu,J.;Jiang,Z.;Hayashi,H.;andNeubig,
G. 2023. Pre-train, Prompt, and Predict: A Systematic Sur-
vey of Prompting Methods in Natural Language Processing.
ACM Computing Surveys, 55(9). Article 195.
Lu, M.; Ho, B.; Ren, D.; and Wang, X. 2024. TriageAgent:
Towards Better Multi-Agents Collaborations for Large Lan-
guage Model-Based Clinical Triage. In Al-Onaizan, Y.;
Bansal, M.; and Chen, Y.-N., eds.,Findings of the Asso-
ciationforComputationalLinguistics:EMNLP2024,5747–
5764. Miami, Florida, USA: Association for Computational
Linguistics.
Luo, R.; Sun, L.; Xia, Y.; Qin, T.; Zhang, S.; Poon, H.;
and Liu, T.-Y. 2022. BioGPT: generative pre-trained trans-
former for biomedical text generation and mining.Briefings
in Bioinformatics, 23(6): bbac409.
Manhaeve, R.; Dumančić, S.; Kimmig, A.; Demeester, T.;
and De Raedt, L. 2018. DeepProbLog: Neural Probabilis-
tic Logic Programming. InAdvances in Neural Information
Processing Systems, volume 31, 3753–3763. Curran Asso-
ciates, Inc.
Ouyang, L.; Wu, J.; Jiang, X.; Almeida, D.; Wainwright,
C.; Mishkin, P.; Zhang, C.; Agarwal, S.; Slama, K.; Ray,
A.; Schulman, J.; Hilton, J.; Kelton, F.; Miller, L.; Simens,
M.; Askell, A.; Welinder, P.; Christiano, P. F.; Leike, J.;
and Lowe, R. 2022. Training Language Models to Follow
Instructions with Human Feedback. InAdvances in Neural
Information Processing Systems, volume 35, 27730–27744.
Curran Associates, Inc.
Rahmaniheris, M.; Jiang, Y.; and Sha, L. 2016.
Model-Driven Design of Clinical Guidance Systems.
arXiv:1610.06895.
Rocktäschel, T.; and Riedel, S. 2017. End-to-end Differ-
entiable Proving. InAdvances in Neural Information Pro-
cessingSystems,volume30,3791–3803.CurranAssociates,
Inc.
Singhal,K.;Azizi,S.;Tu,T.;Mahdavi,S.S.;Wei,J.;Chung,
H. W.; Scales, N.; Tanwani, A.; Cole-Lewis, H.; Pfohl, S.;
Payne,P.;Seneviratne,M.;Gamble,P.;Kelly,C.;Babiker,A.;
Schärli,N.;Chowdhery,A.;Mansfield,P.;Demner-Fushman,
D.;AgüerayArcas,B.;Webster,D.;Corrado,G.S.;Matias,
Y.; Chou, K.; Gottweis, J.; Tomasev, N.; Liu, Y.; Rajko-
mar, A.; Barral, J.; Semturs, C.; Karthikesalingam, A.; and
Natarajan, V. 2023. Large language models encode clinical
knowledge.Nature, 620(7972): 172–180.

Singhal, K.; Tu, T.; Gottweis, J.; Sayres, R.; Wulczyn, E.;
Amin, M.; Hou, L.; Clark, K.; Pfohl, S. R.; Cole-Lewis, H.;
Neal,D.;Rashid,Q.M.;Schaekermann,M.;Wang,A.;Dash,
D.; Chen, J. H.; Shah, N. H.; Lachgar, S.; Mansfield, P. A.;
Prakash, S.; Green, B.; Dominowska, E.; Agüera y Arcas,
B.; Tomašev, N.; Liu, Y.; Wong, R.; Semturs, C.; Mahdavi,
S. S.; Barral, J. K.; Webster, D. R.; Corrado, G. S.; Matias,
Y.; Azizi, S.; Karthikesalingam, A.; and Natarajan, V. 2025.
Toward expert-level medical question answering with large
language models.Nature Medicine, 31(3): 943–950.
Wu, C.; Lin, W.; Zhang, X.; Zhang, Y.; Xie, W.; and Wang,
Y. 2024. PMC-LLaMA: toward building open-source lan-
guagemodelsformedicine.JournaloftheAmericanMedical
Informatics Association, 31(9): 1833–1843.
Wu, J.; Wu, X.; and Yang, J. 2024. Guiding Clinical Rea-
soning with Large Language Models via Knowledge Seeds.
In Larson, K., ed.,Proceedings of the Thirty-Third Interna-
tional Joint Conference on Artificial Intelligence, IJCAI-24,
7491–7499.InternationalJointConferencesonArtificialIn-
telligence Organization. AI for Good.
Yang, X.; Chen, A.; PourNejatian, N.; Shin, H. C.; Smith,
K. E.; Parisien, C.; Compas, C.; Martin, C.; Costa, A. B.;
Flores, M. G.; Zhang, Y.; Magoc, T.; Harle, C. A.; Lipori,
G.; Mitchell, D. A.; Hogan, W. R.; Shenkman, E. A.; Bian,
J.; and Wu, Y. 2022. A large language model for electronic
health records.npj Digital Medicine, 5(1): 194.
Zhang, M.; Shen, Y.; Li, Z.; Sha, H.; Hu, B.; Wang, Y.;
Huang, C.; Liu, S.; Tong, J.; Jiang, C.; Chai, M.; Xi,
Z.; Dou, S.; Gui, T.; Zhang, Q.; and Huang, X. 2025.
LLMEval-Med:AReal-worldClinicalBenchmarkforMedi-
calLLMswithPhysicianValidation. InChristodoulopoulos,
C.; Chakraborty, T.; Rose, C.; and Peng, V., eds.,Findings
of the Association for Computational Linguistics: EMNLP
2025, 4888–4914. Suzhou, China: Association for Compu-
tational Linguistics. ISBN 979-8-89176-335-7.
Zhou, Y.; Liu, X.; Ning, C.; and Wu, J. 2024. MultifacetE-
val: Multifaceted Evaluation to Probe LLMs in Mastering
Medical Knowledge. In Larson, K., ed.,Proceedings of the
Thirty-ThirdInternationalJointConferenceonArtificialIn-
telligence,IJCAI-24,6669–6677.InternationalJointConfer-
ences on Artificial Intelligence Organization. Main Track.