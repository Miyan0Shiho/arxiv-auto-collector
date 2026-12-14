# ALEX: Adaptive Legal RAG via Complexity-Aware Routing and Coherence-Driven Evidence Optimization

**Authors**: Shiyuan Liu, Ao Sun, Beibei Hu, Xiaoyang Wang, Ying Zhang

**Published**: 2026-12-09 08:20:02

**PDF URL**: [https://arxiv.org/pdf/2612.14550v1](https://arxiv.org/pdf/2612.14550v1)

## Abstract
Legal retrieval-augmented generation (RAG) has become an effective paradigm for answering domain-grounded legal questions. However, existing legal RAG systems remain limited in two aspects: (i) reasoning follows a query-agnostic workflow, which results in mismatched reasoning depth and degrades the accuracy--efficiency trade-off; and (ii) retrieval selects top-k passages by query--passage relevance without enforcing set-level coherence, so incoherent evidence can overwhelm and mislead downstream legal reasoning. To address these limitations, we propose ALEX, an Adaptive Legal EXecutor framework that unifies complexity-aware workflow routing with coherence-driven evidence optimization. ALEX includes (1) a complexity classifier that assigns questions to three complexity levels via multi-metric assessment and confidence-driven pseudo-labeling, (2) a dynamic routing mechanism that directs queries to specialized reasoning workflows based on predicted complexity, and (3) a coherence-driven evidence optimization module that evaluates set-level quality beyond relevance and transforms fragmented evidence into a structured reasoning chain via targeted supplementation and pruning. On two legal RAG benchmarks, ALEX outperforms the best baseline by 8.95 and 5.49 percentage points in accuracy and by 8.97 and 7.67 percentage points in weighted F1, respectively.

## Full Text


<!-- PDF content starts -->

ALEX: Adaptive Legal RAG via Complexity-Aware Routing and
Coherence-Driven Evidence Optimization
Shiyuan Liu1, Ao Sun2, Beibei Hu3, Xiaoyang Wang4∗, Ying Zhang5∗
1Australian Artificial Intelligence Institute, University of Technology Sydney
2School of Computer Science and Technology, Zhejiang Gongshang University
3College of Textile and Fashion, Hunan Institute of Engineering
4School of Computer Science and Engineering, University of New South Wales
5Laboratory for Statistical Monitoring and Intelligent Governance of Common Prosperity, Zhejiang Gongshang University
shiyuan.liu-1@student.uts.edu.au, sunaosun47@gmail.com, mindyhbb@gmail.com, xiaoyang.wang1@unsw.edu.au,
ying.zhang@zjgsu.edu.cn
Abstract
Legal retrieval-augmented generation (RAG) has become
an effective paradigm for answering domain-grounded legal
questions. However, existing legal RAG systems remain lim-
ited in two aspects: (i) reasoning follows a query-agnostic
workflow, which results in mismatched reasoning depth and
degrades the accuracy–efficiency trade-off; and (ii) retrieval
selects top-k passages by query–passage relevance without
enforcing set-level coherence, so incoherent evidence can
overwhelm and mislead downstream legal reasoning. To ad-
dress these limitations, we propose ALEX, an Adaptive Le-
galEXecutorframeworkthatunifiescomplexity-awarework-
flow routing with coherence-driven evidence optimization.
ALEX includes (1) a complexity classifier that assigns ques-
tions to three complexity levels via multi-metric assessment
andconfidence-drivenpseudo-labeling,(2)adynamicrouting
mechanismthatdirectsqueriestospecializedreasoningwork-
flows based on predicted complexity, and (3) a coherence-
driven evidence optimization module that evaluates set-level
qualitybeyondrelevanceandtransformsfragmentedevidence
intoastructuredreasoningchainviatargetedsupplementation
and pruning. On two legal RAG benchmarks, ALEX outper-
forms the best baseline by 8.95 and 5.49 percentage points in
accuracy and by 8.97 and 7.67 percentage points in weighted
F1, respectively.
1 Introduction
LargeLanguageModels(LLMs)havesubstantiallyadvanced
naturallanguageunderstandingandgeneration(Ouyangetal.
2022; Kandpal et al. 2023; Liu et al. 2026a,b; Xu et al.
2026c).Toimprovefactualaccuracyinknowledge-intensive
domains (Zhao et al. 2024) and limit misinformation (Wang
et al. 2024, 2026a), retrieval-augmented generation (RAG)
(Lewis et al. 2020) grounds responses in external knowl-
edge. Retrieval-grounded pipelines have been applied to
knowledge-based visual question answering through search
agents(Wuetal.2026b;Chenetal.2026)andentity-aligned
∗Corresponding author.
Copyright©2027, Association for the Advancement of Artificial
Intelligence (www.aaai.org). All rights reserved.retrieval (Xu et al. 2026b), as well as to legal question an-
swering (Gao et al. 2023; Wiratunga et al. 2024). However,
legal questions vary widely in reasoning demands (Steging,
Renooij, and Verheij 2025; Chouhan and Gertz 2024; Wang
et al. 2026b). They span simple statutory lookups (e.g., “In
the state of Georgia, are eviction cases first heard in high
court?”) and complex scenarios that require multi-layered
analysis of precedents, statutes, and jurisdictional nuances
(Yuan and Wang 2025) (e.g., “Odum owned Brightacre...
if Farley is living thirty years from the date of this deed,
wouldFarley... acquireaninterestintheland?”).Therefore,
matchingreasoningdepthtoquerycomplexityisessentialfor
producing accurate, legally grounded answers.
RecentstudieshaveimprovedlegalRAGsystems(Nigam
et al. 2025; Kabir et al. 2025; Wiratunga et al. 2024; Kalra
et al. 2024) primarily by refining context quality and rea-
soning structure. Retrieval-centric methods construct more
relevant context through hybrid retrieval (Wang et al. 2025;
Parketal.2025),knowledge-graphintegration(Barronetal.
2025;Matsumotoetal.2024;Tanetal.2025),orhypergraph-
based memory (Zai et al. 2026a). In parallel, multi-stage
pipelines support deeper analysis by decomposing complex
legal problems into intermediate steps (Nguyen, Chin, and
Tai 2025; Zai et al. 2026b). Despite these advances, most
existingframeworksstillfollowaquery-agnosticworkflow
thatappliesauniformprocessingstrategyregardlessofquery
complexity. Consequently, this uniform design fails to bal-
ance accuracy and efficiency across queries. Simple queries
waste computational resources, whereas complex ones lack
the specialized reasoning needed for legally grounded an-
swers. Even adaptive legal RAG systems adjust retrieval pa-
rametersorrefinequeriesatisolatedstages(Kalraetal.2024;
Kabir et al. 2025) and leave the overall reasoning workflow
fixed. Moreover, routing legal queries reliably remains dif-
ficultbecauseexpert-annotatedcomplexitylabelsarescarce
and costly.
Beyond workflow rigidity, a further challenge is thelack
of set-level coherencein retrieved evidence. While prior
methods apply reranking or refinement mechanisms (Wang
et al. 2025; Kalra et al. 2024), they primarily operate under
anitem-centricparadigmthattreatsevidenceasalistofinde-
arXiv:2612.14550v1  [cs.CL]  9 Dec 2026

pendentpassagesratherthanastructuredwhole.Inthelegal
domain, where conclusions must be grounded in a coherent
chainofauthority,suchfragmentationcanintroducediscon-
nected or contradictory passages that weaken downstream
reasoning. This incoherence can lead to “patchwork reason-
ing” or hallucinated conclusions, even when the underlying
language model is strong.
Toaddresstheselimitations,weproposeALEX(Adaptive
LegalEXecutor), which unifies complexity-aware work-
flow routing with coherence-driven evidence optimization.
In ALEX, the core idea is to (i) assess the inherent rea-
soning complexity of a query and route it to an appropri-
ate workflow, and (ii) optimize the retrieved evidence set
when set-level defects are detected. Concretely, ALEX con-
sists of three modules. First, a complexity classifier trained
with multi-metric seed assessment and confidence-driven
pseudo-labeling assigns each legal question to one of three
tiers (Simple, Medium, or Complex) to control reasoning
depth. Second, an adaptive routing mechanism dispatches
queries to specialized workflows based on their predicted
tier, spanning direct retrieval-augmented generation, itera-
tive refinement, and multi-step chain-of-verification. Third,
for complex queries, a coherence-driven evidence optimiza-
tion module evaluates set-level coherence and keyword cov-
erage,organizesretrievedpassagesintoafive-layerlegalrea-
soningchainthroughtargetedsupplementation,andresolves
contradictions by pruning conflicting or redundant items.
Together,thesethreemodulesreducethemismatchbetween
query complexity and reasoning depth while limiting error
propagationfromfragmentedretrieval.Thispapermakesthe
following contributions:
•We propose ALEX, an adaptive legal RAG frame-
work that unifies complexity-aware workflow routing and
coherence-driven evidence optimization.
•We develop a legal question complexity classifier trained
via multi-metric seed construction and confidence-driven
pseudo-labeling, together with three specialized work-
flowsthatmatchreasoningdepthtopredictedcomplexity.
•We introduce a coherence-driven evidence optimization
module that diagnoses defective evidence sets and struc-
tures them into a five-layer legal reasoning chain.
•Wederivetwotheoreticalupperboundsthatquantifyhow
routingerrorsandset-levelevidencequalityconstrainend-
to-end accuracy.
2 Related Work
LegalandStructuredRetrieval.RecentlegalRAGsystems
improve generation reliability through enhanced retrieval
and structured knowledge integration. NyayaRAG separates
statutesfromprecedentstosimulatejudicialresearch(Nigam
etal.2025),LRAGEevaluatesretrievalandgenerationcom-
ponents systematically (Park et al. 2025), RAG+ introduces
application-aware reasoning (Wang et al. 2025), and graph-
based retrieval captures hierarchical legal relations (Barron
et al. 2025). These methods strengthen legal context con-
struction, but generally prioritize the relevance or organiza-
tionofindividualretrieveditems.Broaderresearchexamines
long-horizon visual search in multimodal agents (Wu et al.2026a),unsupervisedself-evolutionofmultimodallargelan-
guage models (Yu et al. 2026), look-ahead training of LLM
agents(Fu,Wang,andXu2026),retrievalandtuningforself-
distillationofmulti-turntool-callingagents(Xuetal.2026a),
knowledge-graph construction (Niu et al. 2025), graph and
hypergraph learning (Chen et al. 2025; Li et al. 2026b; Pan
et al. 2026b; Xu et al. 2026d; Li et al. 2026a), and graph
backdoor defense (Pan et al. 2026a).
Adaptive RAG Systems.Adaptive systems address a com-
plementary problem: HyPA-RAG dynamically tunes re-
trievalparametersforlegaltextsofvaryinggranularity,while
LegalRAGcombinesrelevanceassessmentandqueryrefine-
mentformultilingualregulatoryQA(Kalraetal.2024;Kabir
et al. 2025). For general QA, Adaptive-RAG trains a com-
plexityclassifiertoswitchamongno-,single-,andmulti-step
retrieval (Jeong et al. 2024), and MBA-RAG uses a multi-
armed bandit to select retrieval strategies by question com-
plexity(Tangetal.2025).Bycontrast,ALEXlearnsrouting
from domain-specific legal complexity signals and couples
workflowselectionwithrole-guided,set-levelevidencecom-
pletion and conflict resolution.
3 Methodology
3.1 System Overview
As illustrated in Figure 1, ALEX processes each query
through two coupled stages: complexity-aware routing and
coherence-drivenevidenceoptimization.First,acomplexity-
aware routing mechanism classifies each legal query into
oneofthreecomplexitylevelsanddispatchesittoamatched
workflowwithappropriatereasoningdepth.Second,forcom-
plex queries where multi-step reasoning is sensitive to re-
trievalnoise,acoherence-drivenevidenceoptimizationmod-
ulediagnosesset-leveldefectsintheretrievedevidenceand,
when necessary, restructures it into a structured, layered ev-
idence chain before verification.
3.2 Complexity Router
Ourcomplexityestimationandpseudo-labelingbuildonour
preliminary study (Sun et al. 2026). Rather than formaliz-
ing legal complexity as a complete jurisprudential concept,
we operationalize it as the reasoning demand that a legal
question imposes on workflow routing. We estimate this
routing-orienteddemandusingthreecomplementarysignals:
domain-specificterminologyburden,generalreadabilitybur-
den, and inferred multi-step reasoning depth.
Trainingareliablecomplexityclassifierisdifficultbecause
large-scale,expert-annotateddatasetsinthelegaldomainare
scarce,largelyduetothehighcostofmanualannotation.To
addressthisscarcity,weadoptatwo-stepprocedure:(1)con-
structing an initial seed dataset via a multi-metric complex-
ity assessment framework, and (2) iteratively expanding the
trainingsetonunlabeledqueriesthroughaconfidence-driven
pseudo-labeling algorithm.
SeedSignals.Togenerateinitialseedlabelsforeachqueryq,
we quantify the three signals as follows. The modified
Gunning Fog Index (Gunning 1952),S GFI-Mod (q), cap-
tures domain-specific terminology burden through sentence
length and the density of legal terms identified by an LLM.

3. SelectRaw Document
2. Predict
Complexity  Classifier
（language model ）5. RepeatCandidate Document
4. Re-train
Final
AnswerPreprocessing
Chunking
EmbeddingsEmbedding Indexing
Vector database
Verify-and-Reconstruct
complexityGFI-Mod 
（Domain Specific ）
FKGL   
（Readability ）
LLM
Reasoning Score
Simple
Medium
ComplexSeed SignalsComplexity Router
1. TrainEq.(1)
Eq.(3)
Pseudo-labeling  Scaling
Adaptive
WorkflowsDocument Pr eprocessing Pipeline
Hybrid Retrieval
Direct Generator
Refine
AnswerEq.(4)
Eq.(5)
Legal
Question
Direct AnsweringRetrieve-and-RefineInitial Answer Hybrid Retrieval
Eq.(7)Evidence O ptimization
Evidence Set(2) Layered Chain Completion
 Definition
 Conditions
 Exceptions
 Case Studies
 Related Provision
Eq.(18)
(1) Set-Level  Diagnosis
Need Repair?Eq.(15)
Eq.(16)
Yes
No(3) Conflict Resolution
Hybrid Retrieval
Initial Answer
Step Extractor
Reconstruct  Answer
(confidence-aware)Verify  Each Step ( parallel )Eq.(8)
Eq.(9)
Eq.(10)Eq.(17)Eq.(19)Hybrid Retrieval
Vector DB
Figure 1: Overview of the ALEX framework.
The Flesch-Kincaid Grade Level (Kincaid et al. 1975),
SFKGL (q),capturesgeneralreadabilityburdenthroughaver-
agesentencelengthandsyllablesperword.AnLLMassigns
SLLM(q)ona0–10scalebasedonlogicalcomplexity,depth
of legal knowledge, and multi-step reasoning.
Weapplymin–maxnormalizationtoS GFI-ModandS FKGL
toobtain ˆSGFI-Mod ,ˆSFKGL∈[0,1],andfusethesignalsinto
a routing-oriented reasoning-demand score:
Sfinal(q) =w 1ˆSGFI-Mod (q) +w 2ˆSFKGL (q) +w 3SLLM(q)
10,
(1)
wherew 1,w2, andw 3weight domain-specific terminology
burden, readability burden, and reasoning demand, respec-
tively, with greater weight assigned to the domain-specific
and reasoning-based scores. Using tertile thresholdsQ 1
andQ 2of theS final(q)distribution, we assign each seed
queryqa label of Simple ifS final(q)≤Q 1, Medium if
Q1< S final(q)≤Q 2, and Complex ifS final(q)> Q 2.
Pseudo-LabelScaling.Whilethemulti-metricframeworkis
effective, its computational and API costs make it infeasible
for labeling the entire dataset. We apply it only to a small
portion to create a seed datasetD seed. We then scale our
training set using confidence-driven pseudo-labeling (Sohn
et al. 2020). A classifierf θtrained onD seedpredicts class
probabilities on a large unlabeled poolD U. For each query
uj∈D U, we compute its pseudo-labelˆy jand confidence
scorep j:
ˆyj= arg max
cfθ(uj)c,
pj= max
cfθ(uj)c.(2)
Predictions with a confidence scorep jabove a threshold
τform a pseudo-labeled set:
DPL={(u j,ˆyj)|u j∈DUandp j> τ}.(3)
WethenretrainthemodelontheaugmentedsetD seed∪DPL
and repeat this prediction, filtering, and retraining cycle forten iterations. This self-training loop improves robustness
and accuracy without additional annotation cost.
3.3 Adaptive Workflows
After classification, each query is routed to one of three
workflows, each tailored to its required analytical depth. All
workflows share a hybrid retriever that combines dense se-
mantic similarity and BM25 scores (Mandikal and Mooney
2024). It first retrieves a candidate setD candby semantic
similarity and rescores eachd∈D candwith BM25. After
min–max normalization, the semantic scoreS′
sem(d, q)and
keyword scoreS′
kw(d, q)are fused as
Sret(d, q) =αS′
sem(d, q) + (1−α)S′
kw(d, q),(4)
whereα∈[0,1]balances semantic relevance and keyword
precision; the top-kdocuments form the initial evidence set
E. For complex queries, multi-step reasoning is highly sen-
sitivetoretrievalnoise;wethereforediagnoseEandtrigger
evidence optimization as needed.
Direct Answering.This workflow handles straightforward
factual questions and aims to produce accurate answers at
low computational cost. A single retrieval callC 1=R(q)
via the shared hybrid retrieverR(·)collects the supporting
contextforgeneration.Thefinalansweristhengeneratedvia
a direct prompt:
Afinal=LLM(P simple(q, C 1)),(5)
whereP simpleisaprompttemplatedesignedfordirectanswer
generation from the provided context. Here,P modedenotes
the prompt template for a given workflow or stage.
Retrieve-and-Refine.This workflow addresses medium-
complexity queries that require deeper analysis and benefit
from supplementary evidence. Specifically, it refines an ini-
tial hypothesis byfilling knowledge gaps through atwo-step
process.First,thesystemrunsaninitialretrievalC 1=R(q)
todraftapreliminaryanswerA 1.Inthesecondstep,thesys-
tem usesA 1to perform a secondary retrieval for additional

context:
C2=R(A 1).(6)
Finally, the system refinesA 1using the retrieved context:
Afinal=LLM(︁
Pmedium (q, A 1, C2))︁
.(7)
Verify-and-Reconstruct.This workflow handles complex
legal queries that require multi-faceted analysis and verifi-
ablereasoningtomirrorthestructureofexpertlegalanalysis.
It uses a Chain-of-Verification mechanism (Shi et al. 2025;
Xu et al. 2024) that decomposes complex reasoning into
explicit steps and systematically validates each logical tran-
sition. Before initiating verification, the system retrieves an
initial evidence setEvia the hybrid retriever and diagnoses
its set-level quality; when triggered, the evidence optimiza-
tion module transformsEinto a layered, conflict-resolved
evidence chainE′for step-wise verification and answer re-
construction. We denote the final evidence set asE∗=E′
if optimization is triggered, andE∗=Eotherwise. This
globalevidencesetE∗providesthebroaderlegalframework
(definitions, statutory requirements, exceptions, precedents,
and related provisions), whereas step-specific retrieval dur-
ingverificationsuppliestargetedevidenceforcheckingindi-
vidual reasoning steps. The process begins by generating a
preliminary answer and extracting its key reasoning steps:
A1=LLM(P init(q)), Z=StepExtract(A 1),(8)
whereZ={z 1, z2, . . . , z n}denotestheextractedreasoning
steps, and StepExtract(·)is a prompt-based step extraction
operator that decomposes the draft answer into atomic rea-
soning steps. The preliminary answerA 1serves solely as a
draft hypothesis to propose candidate reasoning paths; it is
notusedduringverificationtoavoidconfirmationbias.Sub-
sequently, for each stepz i∈Z(i= 1, . . . , n), the system
retrieves step-specific evidence and performs verification:
Ci=R(z i),
Vi=LLM(P verify(zi, q, E∗, Ci)).(9)
Here,C iis the targeted evidence retrieved before verifica-
tion, andV iis the verification result that evaluates stepz i
using bothE∗andC i. Each verification resultV iincludes
a confidence levelγ i∈ {high,medium,low}that assesses
the reliability of stepz i. Finally, the system reconstructs
the answer fromE∗and the verification outputs; it retains
high-confidence steps and revises low-confidence ones. Let
V={V i}n
i=1,C={C i}n
i=1, andγ={γ i}n
i=1denote the
complete sets of verification results, retrieved evidence, and
confidence levels across all steps:
Afinal=LLM(P complex (q, E∗, Z, V, C, γ)).(10)
Through explicit decomposition, step-wise verification,
and reconstruction overE∗, this workflow keeps multi-step
legal reasoning structured and auditable.
Routing-Error Upper Bound.To make the performance
bottleneck explicit, we provide a generic upper bound that
decouples routing errors from workflow capability. Let
(q, t)∼ Ddenote a legal query and its oracle complex-
ity tiert∈ T={S,M,C}(the target tier used for train-
ing and evaluation). Let the router output a predicted tierˆt=C(q)and deterministically invoke the correspond-
ing workfloww ˆtfrom a fixed set of specialized workflows
W={w S, wM, wC}. Denote byY(w, q)∈ {0,1}the cor-
rectness indicator of the full end-to-end pipeline when exe-
cuting workflowwon queryq(including retrieval, prompt-
ing,andgeneration).Wedefinetheexpectedaccuracyunder
a routerC(·)as
Acc(C)≜E (q,t)∼D[︁
E[︁
Y(w C(q), q)]︁]︁
.(11)
We also define theoracle tier routingaccuracy as the per-
formance obtained by perfect routing to the intended tier
workflow:
Acc⋆≜E (q,t)∼D[︁
E[︁
Y(w t, q)]︁]︁
.(12)
All proofs, prompt templates for evidence optimization,
andadditionalexperimentalresultsareprovidedintheonline
full version.1
Theorem 1(Routing-Error Upper Bound).LetM=
{C(q)̸=t}be the misrouting event and define
∆max≜sup
qmax
t,t′∈T⃓⃓E[︁
Y(w t, q)]︁
−E[︁
Y(w t′, q)]︁⃓⃓.(13)
Thenthegapbetweenlearnedandoracletierroutingsatisfies
|Acc⋆−Acc(C)| ≤Pr(M)·∆ max≤Pr(M),(14)
where the last inequality holds becauseY(·,·)∈ {0,1}
implies∆ max≤1.
3.4 Evidence Optimization Module
While the hybrid retriever effectively ranks documents by
relevance, it does not guarantee set-level coherence or com-
pleteness.Simplequeriesareansweredviaasingleretrieval-
generation pass, and medium queries add one refinement
retrieval, whereas complex queries chain multiple verifica-
tion steps where missing or conflicting support compounds
across steps. To balance repair cost with reasoning need, we
apply set-level diagnosis and optimization only within the
Complexworkflowbeforestep-wiseverificationandanswer
reconstruction.
Set-LevelDiagnosisandTriggering.Givenaninitialtop-k
evidence setE={d 1, d2, . . . , d k}retrieved for queryq, we
assess set-level quality using two complementary metrics.
We measure set-level coherence using the average pairwise
semantic similarity among document embeddings:
coh(E) =2
k(k−1)k−1∑︂
i=1k∑︂
j=i+1sim(emb(d i),emb(d j)),
(15)
where emb(·)is a pre-trained embedding function and
sim(·,·)computes cosine similarity. A low coherence score
reflects topical dispersion and weak semantic concentration
within the evidence set. Here, we use “coherence” as short-
hand for this set-level semantic similarity score; it does not
directlymeasurelogicalconsistency.Explicitcontradictions
are handled separately in the conflict resolution stage.
1https://github.com/mossatelier/ALEX-LegalQA

We definecoverageas the proportion of query keywords
matched in the evidence set:
cov(q, E) =1
|Kq|∑︂
s∈K q1[∃d∈E:match(s, d)],(16)
whereK qisthesetofquerykeywords(extractedviaTF-IDF
andlegaltermidentification,withstopwordfilteringandnor-
malization),1[·]is the indicator function, and match(s, d)
denotes term matching under normalization (handling tok-
enization,lemmatization,andlegalsynonymexpansion).In-
sufficient coverage may indicate that critical legal concepts
relevanttothequeryareabsentfromtheretrieveddocuments.
The optimization module employs a two-stage gating
mechanism to balance sensitivity with computational cost.
First, a threshold-based filter identifies candidate evidence
sets: if coh(E)< δ c∨cov(q, E)< δ v, whereδ candδ vare
tunable thresholds, the set enters the candidate pool. Sec-
ond,anLLM-basedverifierperformsbinarydiagnosistore-
duce false positives:f diag(q, E) =LLM(P diagnosis (q, E))∈
{0,1}. We define the triggering function as:
g(q, E) =1[︁
(coh(E)< δ c∨cov(q, E)< δ v)
∧fdiag(q, E) = 1]︁
.(17)
The optimization is triggered only ifg(q, E) = 1. If
fdiag(q, E) = 0, indicating a false positive from the thresh-
oldfilter,theoriginalsetEisretained;otherwise,thesystem
proceedstolayeredchaincompletionandconflictresolution.
Layered Chain Completion.When optimization is trig-
gered (g(q, E) = 1), we organizeEinto a five-layer legal
reasoning chain in which each layer serves a distinct epis-
temic function: (1)Definition(E Def): legal term definitions
and scope; (2)Condition(E Cond): statutory requirements
andconstituentelements;(3)Exception(E Excp):exemptions
and defenses; (4)Case(E Case): precedent rulings and ju-
dicial reasoning; (5)Related Provisions(E Rel): higher-level
statutes and foundational principles. An LLM-based classi-
fier assigns each documentd i∈Eto one or more layers in
L={Def,Cond,Excp,Case,Rel}:
Li=LLM(P classify (q, d i))⊆ L,(18)
In practice, a single prompt call classifies all documents
inEand returns a strict JSON object mapping each layer
to document indices. We allow multi-label assignment to
capture evidence serving multiple epistemic roles. The lay-
ered structure is then constructed by grouping documents:
Eℓ={d i∈E|ℓ∈L i}for each layerℓ∈ L.
After initial classification, we identify layers with insuf-
ficient coverage. LetL(q)⊆ Ldenote the set of layers re-
quiredbyqueryq(determinedheuristicallyorviaLLM;not
all queries require all five layers). For each layerℓ∈ L(q)
with|E ℓ|= 0, we generate a layer-specific queryq ℓby
conditioning on both the original queryqand the epistemic
functionoflayerℓ(e.g.,retrievingdefinitions,statutorycon-
ditions, or precedent cases). We perform supplementary re-
trieval ˜Eℓ=R(q ℓ), classify the newly retrieved documents,
and merge them into the corresponding layers. The iterative
completion process terminates when either (i) all requiredlayers satisfy|E ℓ| ≥1forℓ∈ L(q), or (ii) it reaches a
maximum ofriterations, which bounds retrieval cost while
promoting layer completeness.
Conflict Resolution.After chain completion, letE layers=
{Eℓ}ℓ∈Ldenote the completed layer assignment. We detect
andresolveconflictswithinandacrosslayersusinganLLM-
based conflict detector:
(fconf, E′
layers) =LLM(P conflict(q, Elayers)),(19)
wheref conf∈ {0,1}indicates conflict presence, andE′
layers
is the pruned evidence chain. After conflict resolution, we
obtain the refined layered structureE′
layers, which we denote
asE′for brevity. The prompt instructs the LLM to adju-
dicate conflicts by: (1) retaining documents with high rel-
evance to the query and strong legal authority (indicated
by authority cues such as statute hierarchy, court level,
and jurisdiction when available); (2) removing redundant
or contradictory documents; and (3) ensuring each required
layer retains at least one representative document to pre-
serve structural completeness. These rules reduce redun-
dancy and direct contradictions while preserving structural
coverage. The output is an ordered, layered evidence chain
E′=⟨E′
Def, E′
Cond, E′
Excp, E′
Case, E′
Rel⟩, which is passed as
E∗tothecomplexworkflow’sstep-wiseverificationandan-
swerreconstructionstages.Bystructuringevidencealongthe
logicalprogressionoflegalreasoning,themoduleallowsthe
downstream workflow to cross-check candidate reasoning
steps against distinct epistemic roles.
Evidence-Quality Upper Bound.For a queryqwith
ground-truth answera⋆(q), let the retriever return a top-
kevidence setE. LetGood(q, E)∈ {0,1}denote a bi-
nary set-level quality predicate (e.g., passing coherence and
coverage thresholds and additional sufficiency and consis-
tency checks), and letp≜Pr(Good(q, E) = 1)denote the
prevalence of high-quality evidence sets. For any evidence-
grounded answererhthat outputsˆa=h(q, E), define the
correctness indicatorY h=1[ˆa=a⋆(q)]and the overall ac-
curacyAcc(h) =E[Y h].
Theorem 2(Evidence-Quality Upper Bound).Let
β≜sup
hPr(Y h= 1|Good(q, E) = 0)(20)
bethebestachievableaccuracyonlow-qualityevidencesets
underanyevidence-groundedanswererh.Thenforanysuch
answererh,
Acc(h)≤β+ (1−β)p.(21)
Moreover, if an evidence improvement procedure (e.g., re-
pair) increases the prevalence of high-quality evidence sets
fromptop′atfixedβ,theupperboundU(p) =β+(1−β)p
changes by
∆U=U(p′)−U(p) = (1−β) (p′−p)≤p′−p,(22)
whichdescribesachangeintheupperboundratherthanan
actual accuracy gain.
4 Experiments
4.1 Experimental Setup
Datasets.We evaluate our framework on two benchmarks:
Bar Exam QA and Housing Statute QA (Zheng et al. 2025).

Table1:Comparisonofinferenceperformanceandcomputationalcostagainstbaselinemodels.AccandF1-Wdenoteaccuracy
andweightedF1(%),respectively,andtokencountsmeasurecomputationalcost.Boldmarksthebestperformance,andunderline
marks the best baseline (lowest count for Tokens). Parentheses report differences relative to DeepSeek-V3 for Acc and F1-W.
MethodBar Exam QA Housing Statute QA
Acc F1-W Tokens Acc F1-W Tokens
DeepSeek-V3 (Baseline)62.18 62.11 6.03×10552.23 51.93 4.61×106
SELF-RAG45.06(-17.12)45.37(-16.74)1.25×10641.34(-10.89)40.86(-11.07)9.89×106
FLARE65.10(+2.92)65.24(+3.13)1.31×10660.23(+8.00) 58.73 (+6.80)9.78×106
RAG+ 66.78 (+4.60) 66.76 (+4.65)9.83×10557.09(+4.86)58.07(+6.14)6.85×106
ALEX (Full)75.73 75.731.49×10665.72 66.401.09×107
∆vs. Best Baseline +8.95 +8.97 — +5.49 +7.67 —
Bar Exam QA comprises 1,195 Multistate Bar Examination
questionstestinglegalreasoningunderexam-stylescenarios,
distributed as 37% simple, 38% medium, and 25% complex
questions.HousingStatuteQAincludes9,297questionsthat
are derived from statutory housing law across more than 50
U.S.jurisdictionsandrequirepreciseinterpretationofregula-
torytext,with32%simple,31%medium,and37%complex
questions.Toenrichcoverage,weaugmentthenativecorpora
with 381 additional U.S. case PDFs from CourtListener and
applyOCRtoimage-basedfilestoensuresearchabletext.All
compared methods share this augmented corpus. We report
accuracy and weighted F1 for end-to-end QA, along with
classification accuracy for the complexity router.
Baselines.WecompareALEXagainstastandardRAGbase-
line (DeepSeek-V3) and three representative RAG systems
spanning adaptive and reasoning-oriented designs. SELF-
RAG (Asai et al. 2024) uses on-demand retrieval and self-
reflection to regulate retrieval behavior and critique gener-
ated outputs. FLARE (Jiang et al. 2023) dynamically re-
trieves context based on model uncertainty during genera-
tion. RAG+ (Wang et al. 2025) targets reasoning-intensive
legalsettingsthroughapplication-awareexamplesandstruc-
tured contextual guidance.
Implementation Details.We use DeepSeek-V3 for legal
term identification and reasoning-score evaluation. ALEX,
the standard RAG baseline, FLARE, and RAG+ all use
DeepSeek-V3 as the generation backbone, whereas SELF-
RAG uses its official Llama-2-13B checkpoint fine-tuned
with reflection tokens. The complexity score uses weights
w1= 0.4,w 2= 0.2, andw 3= 0.4. The seed set com-
prises 20% of the data, 50% is reserved for pseudo-labeling
withτ= 0.8, and the remaining 30% is held out for clas-
sifier evaluation; self-training runs for ten iterations. For re-
trieval,BGE-M3(Chenetal.2024)embeddingsareindexed
in Chroma with HNSW (Malkov and Yashunin 2020), the
corpus is split into 1,000-token segments, and hybrid re-
trieval setsα= 0.7. Evidence optimization setsδ c= 0.7
andδ v= 0.6, with at mostr= 3completion rounds. All
experiments are conducted on an NVIDIA A800 GPU.
4.2 Results and Analysis
1) Overall Performance.Table 1 summarizes end-to-end
QA performance and token usage across both benchmarks.
0.7 0.8 0.9
Confidence threshold τ556065707580Accuracy (%)
Simple Medium Complex OverallFigure2:Classificationaccuracy(%)percomplexitytierand
overall across pseudo-label thresholdsτ.
ALEX outperforms all baselines in both accuracy and
weighted F1. On Bar Exam QA, ALEX achieves 75.73%
accuracyand75.73%weightedF1,andexceedsthestrongest
baseline (RAG+) by 8.95 and 8.97 percentage points, re-
spectively. On Housing Statute QA, ALEX attains 65.72%
accuracyand66.40%weightedF1,andexceedsthestrongest
baseline (FLARE) by 5.49 and 7.67 percentage points, re-
spectively. The strongest baseline shifts across datasets,
whereas ALEX ranks first on both. Compared with base-
linesthatintroducedynamicbehavioratisolatedstagessuch
as retrieval or generation, ALEX allocates reasoning depth
according to query complexity and improves the structural
coherence of the supporting evidence. Table 2 isolates the
contribution of each module.
2) Classifier Performance.Routing quality depends on ac-
curate complexity classification, because the predicted tier
determines which workflow is activated for each query. Fig-
ure2showsthattheclassifierperformsbestatτ= 0.8,with
anoverallaccuracyof74.21%.Raisingτto0.9lowersaccu-
racy from 67.10% to 56.36% on simple questions and from
74.00% to 58.88% on medium questions. Atτ= 0.8, accu-
racy on complex questions reaches 78.90%, which matters
most because these queries demand the deepest reasoning
and are the most sensitive to routing errors. The classifier is
thereforewellsuitedtodirectingthemostdemandingqueries
to the Verify-and-Reconstruct workflow.

Table 2: Component ablation on legal QA benchmarks. Med./Cpx. WF denote medium/complex workflows; Hybr. Ret. and
Evid. Opt. denote hybrid retrieval and evidence optimization (parentheses:∆vs. underlined ALEX-Base).
Model Configuration Med. WF Cpx. WF Hybr. Ret. Evid. Opt. Bar Exam Acc. (%) Housing Acc. (%)
ALEX (Full)✓ ✓ ✓ ✓75.73(+4.52)65.72(+1.69)
ALEX-Base✓ ✓ ✓ ✗71.21 64.03
w/o Cpx. WF✓ ✗ ✓ ✗67.45(-3.76)60.14(-3.89)
w/o Hybr. Ret.✓ ✓ ✗ ✗70.54(-0.67)63.76(-0.27)
w/o Med. & Cpx. WF✗ ✗ ✓ ✗62.18(-9.03)52.23(-11.80)
Problem
RateCoherence Coverage0255075100Score (%)Bar Exam QA
Problem
RateCoherence CoverageHousing Statute QABM25 Dense Hybrid
Figure 3: Evidence quality (%) of BM25, dense, and hybrid
on Bar Exam QA (left) and Housing Statute QA (right).
3) Evidence Quality Diagnosis.Prior legal RAG systems
typically rank evidence by item-level relevance without en-
forcing set-level coherence or query coverage. To examine
this limitation, we vary the retriever (BM25, dense, and hy-
brid), evaluate top-kevidence sets, and mark a set as prob-
lematicifcoh(E)< δ c,cov(q, E)< δ v,orinternalconflicts
occur. As shown in Figure 3, problematic sets are preva-
lent across retrievers and benchmarks: problem rates reach
90.54–99.92%onBarExamQA,wheredenseretrievalyields
only 27.13% coverage, and remain substantial on Housing
StatuteQA.Thesefindingsindicatethatitem-levelrelevance
alone is insufficient for legal reasoning when retrieved evi-
dence is fragmented or inconsistent.
4)Efficiency.InTable1,tokencountssumallpipelineLLM
input and output tokens, with reused calls counted once and
offlinepseudo-labelingexcluded.ALEXusesmodestlymore
tokensthanFLAREwhileraisingaccuracyby10.63and5.49
percentagepoints;single-stageDeepSeek-V3andRAG+use
fewer tokens, whereas ALEX gains 8.63–13.55 points over
them. To isolate routing from workflow capability, we run
a supplementary comparison over shared workflow outputs
with a seed-trained FLAN-T5-large router and frozen seed-
fittedthresholds.On200HousingStatuteQAquestions,this
router reaches 63.5% accuracy versus 62.0% for always-
Complexexecutionandcutsanswer-modeltokensby57.3%
(95% CI: 50.8–63.7%). On 200 Bar Exam QA questions, it
achieves 71.0% versus 71.5% for direct LLM routing with
44.2% fewer LLM tokens. Overall, routing reserves multi-
stage reasoning for demanding queries and cuts token cost
relativetouniformComplexexecutionanddirectLLMrout-
ing at comparable accuracy.5) Impact of Pseudo-Labeling.Confidence-driven pseudo-
labeling stabilizes complexity learning under limited super-
vision. Without it, overall classifier accuracy drops from
74.21% to 59.89%, and accuracy on medium-complexity
questions falls from 74.00% to 37.28%. This 36.72-point
drop on the intermediate tier indicates that confidence-
filtered pseudo-labels sharpen boundaries between adjacent
tiers and improve routing reliability.
6) Impact of Core Components.Table 2 reports compo-
nent ablations relative to ALEX-Base. Disabling evidence
optimization drops accuracy from 75.73% to 71.21% on
Bar Exam QA and from 65.72% to 64.03% on Housing
Statute QA; thus, set-level repair adds consistent gains be-
yond adaptive routing alone. For example, on a Tennessee
queryinHousingStatuteQA,initialretrievalmetthecoher-
encethresholdbutmissedstate-specificprovisions.Lowcov-
erageinvokedLLMdiagnosis,whichtriggeredlayeredchain
completiontoretrievethemissingessential-servicesstatute;
step-wise verification and reconstruction then updated the
citation from §66-28-501 to §66-28-502 and corrected the
answerfromNOtothereferenceYES.Disablingsupplemen-
taryretrievalwhileretainingallotherstageslefttheanswerat
NO.RemovingtheComplexworkflow(w/oCpx.WF)lowers
accuracyto67.45%and60.14%.UsingonlyDirectAnswer-
ing(w/oMed.&Cpx.WF)furtherdropsaccuracyto62.18%
and52.23%,whichmatchesthestandardDeepSeek-V3base-
line. Finally, replacing hybrid retrieval with semantic-only
retrieval (w/o Hybr. Ret.) reduces accuracy to 70.54% and
63.76%,asexactstatutorytermsandformulaicphrasesben-
efitfromlexicalmatching.Overall,ALEX’sgainsstemfrom
combining complexity-aware routing, hybrid retrieval, and
coherence-driven evidence optimization.
5 Conclusion
This paper presents ALEX, a legal RAG framework that
unifies complexity-aware workflow routing with coherence-
driven evidence optimization. ALEX routes queries to spe-
cializedworkflowsviaapseudo-labeledclassifierandtrans-
forms fragmented evidence on complex queries into a five-
layerreasoningchainthroughsupplementationandpruning.
On both legal QA benchmarks, ALEX achieves consistent
gains in accuracy and weighted F1 over strong baselines.
Acknowledgments
ThisworkwassupportedbytheZhejiangProvincialLabora-
tory of Philosophy and Social Sciences (No. 25SYS06ZD).

References
Asai, A.; Wu, Z.; Wang, Y.; Sil, A.; and Hajishirzi, H.
2024. Self-RAG: Learning to Retrieve, Generate, and Cri-
tique through Self-Reflection. InICLR.
Barron, R. C.; Eren, M.; Serafimova, O.; Matuszek, C.; and
Alexandrov, B. 2025. Bridging Legal Knowledge and AI:
Retrieval-AugmentedGenerationwithVectorStores,Knowl-
edge Graphs, and Hierarchical Non-negative Matrix Factor-
ization. InICAIL, 51–60.
Chen, J.; Xiao, S.; Zhang, P.; Luo, K.; Lian, D.; and Liu, Z.
2024. M3-embedding: Multi-linguality, multi-functionality,
multi-granularity text embeddings through self-knowledge
distillation. InFindings of ACL, 2318–2335.
Chen,Q.;Wu,Z.;Su,X.;Lin,X.;Qu,Z.;You,S.;Yang,S.;
andXu,C.2025. StableFairGraphRepresentationLearning
with Lipschitz Constraint. InICML.
Chen,Z.;Wu,Z.;Yu,Y.;Xu,H.;Liao,Z.;Liu,Z.;Deng,X.;
Jiao,P.;andWang,H.2026. Learningtosearch:Adecision-
basedagentforknowledge-basedvisualquestionanswering.
InFindings of EMNLP, 37658–37684.
Chouhan,A.;andGertz,M.2024. LexDrafter:Terminology
draftingforlegislativedocumentsusingretrievalaugmented
generation. InLREC-COLING, 10448–10458.
Fu, T.; Wang, Z.; and Xu, S. 2026. ForeAct: Training Au-
toregressiveLLMAgentstoLookAhead,NotbySearching.
arXiv preprint arXiv:2612.12987.
Gao, Y.; Xiong, Y.; Gao, X.; Jia, K.; Pan, J.; Bi, Y.; Dai,
Y.; Sun, J.; Wang, M.; and Wang, H. 2023. Retrieval-
augmented generation for large language models: A survey.
arXiv preprint arXiv:2312.10997.
Gunning, R. 1952.The Technique of Clear Writing. New
York: McGraw-Hill.
Jeong, S.; Baek, J.; Cho, S.; Hwang, S. J.; and Park,
J. C. 2024. Adaptive-RAG: Learning to Adapt Retrieval-
AugmentedLargeLanguageModelsthroughQuestionCom-
plexity. InNAACL, 7036–7050.
Jiang,Z.;Xu,F.F.;Gao,L.;Sun,Z.;Liu,Q.;Dwivedi-Yu,J.;
Yang, Y.; Callan, J.; and Neubig, G. 2023. Active retrieval
augmented generation. InEMNLP, 7969–7992.
Kabir, M. R.; Sultan, R. M.; Rahman, F.; Amin, M. R.; Mo-
men,S.;Mohammed,N.;andRahman,S.2025. LegalRAG:
A Hybrid RAG System for Multilingual Legal Information
Retrieval.arXiv preprint arXiv:2504.16121.
Kalra, R.; Wu, Z.; Gulley, A.; Hilliard, A.; Guan, X.;
Koshiyama,A.;andTreleaven,P.C.2024.HyPA-RAG:Ahy-
bridparameteradaptiveretrieval-augmentedgenerationsys-
tem for AI legal and policy applications. InCustomNLP4U
Workshop, 237–256.
Kandpal,N.;Deng,H.;Roberts,A.;Wallace,E.;andRaffel,
C. 2023. Large language models struggle to learn long-tail
knowledge. InICML, 15696–15707. PMLR.
Kincaid, J. P.; Fishburne, R. P., Jr.; Rogers, R. L.; and
Chissom, B. S. 1975. Derivation of New Readability For-
mulas(AutomatedReadabilityIndex,FogCountandFlesch
ReadingEaseFormula)forNavyEnlistedPersonnel. Report
8-75, Naval Technical Training Command.Lewis, P.; Perez, E.; Piktus, A.; Petroni, F.; Karpukhin, V.;
Goyal,N.;Küttler,H.;Lewis,M.;Yih,W.-t.;Rocktäschel,T.;
et al. 2020. Retrieval-augmented generation for knowledge-
intensive NLP tasks. InNeurIPS, 9459–9474.
Li, F.; Wang, X.; Chen, C.; and Zhang, W. 2026a. Anchor-
guidedHypergraphCondensationwithDual-levelDiscrimi-
nation. InICML, 70585–70602.
Li, F.; Wang, X.; Cheng, D.; Zhang, Y.; Zhang, W.; and
Lin, X. 2026b. Fairness-aware Hypergraph Self-supervised
Learning with Sampling-efficient Signals.IEEE TKDE,
38(6): 3611–3625.
Liu, S.; Wang, J.; Lin, X.; Qin, L.; Zhang, W.; and Zhang,
Y. 2026a. Discovering Functional Clusters in Relational
Databases with Probabilistic Compatibility.arXiv preprint
arXiv:2612.04857.
Liu, S.; Wang, J.; Lin, X.; Qin, L.; Zhang, W.; and Zhang,
Y. 2026b. HyperJoin: LLM-augmented Hypergraph Link
Prediction for Joinable Table Discovery.PVLDB, 19(13):
5066–5079.
Malkov, Y. A.; and Yashunin, D. A. 2020. Efficient and ro-
bust approximate nearest neighbor search using hierarchical
navigablesmallworldgraphs.IEEETPAMI,42(4):824–836.
Mandikal, P.; and Mooney, R. 2024. Sparse meets dense:
A hybrid approach to enhance scientific document retrieval.
arXiv preprint arXiv:2401.04055.
Matsumoto, N.; Moran, J.; Choi, H.; Hernandez, M. E.;
Venkatesan,M.;Wang,P.;andMoore,J.H.2024.KRAGEN:
a knowledge graph-enhanced RAG framework for biomedi-
cal problem solving using large language models.Bioinfor-
matics, 40(6): btae353.
Nguyen, T.; Chin, P.; and Tai, Y.-W. 2025. MA-RAG:
Multi-Agent Retrieval-Augmented Generation via Col-
laborative Chain-of-Thought Reasoning.arXiv preprint
arXiv:2505.20096.
Nigam, S. K.; Patnaik, B. D.; Mishra, S.; Thomas, A. V.;
Shallum, N.; Ghosh, K.; and Bhattacharya, A. 2025. Nya-
yaRAG: Realistic Legal Judgment Prediction with RAG
under the Indian Common Law System.arXiv preprint
arXiv:2508.00709.
Niu, S.; Yang, K.; Zhao, R.; Liu, Y.; Li, Z.; Wang, H.; and
Chen, W. 2025. Tree-KG: An expandable knowledge graph
constructionframeworkforknowledge-intensivedomains.In
ACL, 18516–18529.
Ouyang,L.;Wu,J.;Jiang,X.;Almeida,D.;Wainwright,C.;
Mishkin,P.;Zhang,C.;Agarwal,S.;Slama,K.;Ray,A.;etal.
2022. Training language models to follow instructions with
human feedback. InNeurIPS, 27730–27744.
Pan, M.; Li, F.; Chen, C.; and Wang, X. 2026a. Univer-
sal Graph Backdoor Defense: A Feature-based Homophily
Perspective.arXiv preprint arXiv:2605.16815.
Pan, M.; Li, F.; Chen, C.; Wang, X.; and Zhang, W.
2026b. HiTeC: Hierarchical Contrastive Learning on Text-
AttributedHypergraphwithSemantic-AwareAugmentation.
InEMNLP, 27157–27172.
Park, M.; Oh, H.; Choi, E.; and Hwang, W. 2025. LRAGE:
Legal Retrieval Augmented Generation Evaluation Tool.
arXiv preprint arXiv:2504.01840.

Shi, W.; Zhu, H.; Ji, J.; Li, M.; Zhang, J.; Zhang, R.; Zhu,
J.; Xu, J.; Han, S.; and Guo, Y. 2025. LegalReasoner: Step-
wised Verification-Correction for Legal Judgment Reason-
ing.arXiv preprint arXiv:2506.07443.
Sohn, K.; Berthelot, D.; Carlini, N.; Zhang, Z.; Zhang, H.;
Raffel,C.A.;Cubuk,E.D.;Kurakin,A.;andLi,C.-L.2020.
FixMatch: Simplifying semi-supervised learning with con-
sistency and confidence. InNeurIPS, 596–608.
Steging, C.; Renooij, S.; and Verheij, B. 2025. Parameter-
izedargumentation-basedreasoningtasksforbenchmarking
generative language models. InICAIL, 455–459.
Sun, A.; Liu, S.; Zhang, D.; Wang, X.; and Zhang, Y.
2026. When to Think Deep? Resource-Rational Metacog-
nitive Control for Adaptive Inference in LLM-Based Legal
QA. InCogSci, volume 48.
Tan,X.;Wang,X.;Liu,Q.;Xu,X.;Yuan,X.;andZhang,W.
2025. Paths-over-graph:Knowledgegraphempoweredlarge
language model reasoning. InWWW, 3505–3522.
Tang, X.; Gao, Q.; Li, J.; Du, N.; Li, Q.; and Xie, S.
2025. MBA-RAG:Abanditapproachforadaptiveretrieval-
augmentedgenerationthroughquestioncomplexity.InCOL-
ING, 3248–3254.
Wang,J.;Miao,R.;Wu,Y.;Wang,X.;andZhang,Y.2026a.
Approximating Contribution in Misinformation Mitigation.
PACMMOD, 4(4): 1–27.
Wang,J.;Wang,M.;Zhou,Y.;Xing,Z.;Liu,Q.;Xu,X.;Li,
B.; Saydam, S.; Zhang, W.; and Zhu, L. 2026b. LLM-based
HSE Compliance Assessment: Benchmark, Performance,
and Advancements. InMachine Learning and Knowledge
Engineering for Decision Making, 507–536.
Wang, J.; Wu, Y.; Wang, X.; Zhang, Y.; Qin, L.; Zhang, W.;
andLin,X.2024. EfficientInfluenceMinimizationviaNode
Blocking.PVLDB, 17(10): 2501–2513.
Wang, Y.; Zhao, S.; Wang, Z.; Fan, M.; Zhang, X.; Zhang,
Y.; Wang, Z.; Huang, H.; and Liu, T. 2025. RAG+: En-
hancingRetrieval-AugmentedGenerationwithApplication-
Aware Reasoning.arXiv preprint arXiv:2506.11555.
Wiratunga, N.; Abeyratne, R.; Jayawardena, L.; Martin, K.;
Massie, S.; Nkisi-Orji, I.; Weerasinghe, R.; Liret, A.; and
Fleisch, B. 2024. CBR-RAG: case-based reasoning for re-
trieval augmented generation in LLMs for legal question
answering. InICCBR, 445–460. Springer.
Wu, Z.; Nie, Q.; Chen, Z.; Gao, J.; Zhang, Y.; Yu, Y.; Xu,
H.; Cheng, C.; Ma, G.; Zhang, J.; et al. 2026a. VisSearch-
Bench: Evaluating Long Horizon Visual Search in Multi-
modal Agents.arXiv preprint arXiv:2611.04894.
Wu,Z.;Xu,H.;Shi,K.;Chen,Z.;Yu,Y.;Zhang,C.;Liao,Z.;
Yang, J.; Yang, Z.; Lu, H.; et al. 2026b. ProMSA: Progres-
sive multimodal search agents for knowledge-based visual
question answering. InECCV, 127–143. Springer.
Xu,H.;Wang,J.;Yang,Y.;Zhu,C.;Chen,F.;Wu,Z.;Cai,J.;
and Song, Y. 2026a. DART-SD: Diamond-topology aware
retrieval and tuning for self-distillation of multi-turn tool-
calling agents.arXiv preprint arXiv:2608.18524.
Xu, H.; Wu, Z.; Yu, Y.; Chen, Z.; Cong, R.; Deng, X.; Liu,
Z.; Jiao, P.; and Wang, H. 2026b. Beyond visual similarity:Entity-alignedretrievalforknowledge-basedvisualquestion
answering.arXiv preprint arXiv:2608.21450.
Xu, J.; Fei, H.; Pan, L.; Liu, Q.; Lee, M.-L.; and Hsu, W.
2024. Faithful logical reasoning via symbolic chain-of-
thought.arXiv preprint arXiv:2405.18357.
Xu,S.;Li,F.;Wang,X.;Yang,Z.;andLin,X.2026c. C2TC:
ATraining-FreeFrameworkforEfficientTabularDataCon-
densation.arXiv preprint arXiv:2602.21717.
Xu, Y.; Chen, Y.; Li, Y.; Zhang, W.; Lin, X.; and Zhang,
Y. 2026d. A New Perspective on Target-Conditioned Struc-
tural Dynamics for Link Prediction in Dynamic Graphs. In
NeurIPS.
Yu,Y.;Wu,Z.;Chen,Z.;Xu,H.;Liao,Z.;Deng,X.;Liu,Z.;
Shi, S.; and Wang, H. 2026. Stabilizing Unsupervised Self-
Evolution of MLLMs via Continuous Softened Retracing
reSampling.arXiv preprint arXiv:2604.03647.
Yuan,B.;andWang,Z.2025. L-MARS:LegalMulti-Agent
SystemwithAgenticSearchandCitation-FaithfulnessAudit.
arXiv preprint arXiv:2509.00761.
Zai,X.;Tan,X.;Chen,C.;Wang,X.;andZhang,W.2026a.
Trace Only What You Need: Structure-Aware On-Demand
HypergraphMemoryforLong-DocumentQuestionAnswer-
ing.arXiv preprint arXiv:2606.10921.
Zai, X.; Tan, X.; Wang, X.; Liu, Q.; Xu, X.; and Zhang,
W. 2026b. PRoH: Dynamic Planning and Reasoning over
Knowledge Hypergraphs for Retrieval-Augmented Genera-
tion. InWWW, 4256–4267.
Zhao,Y.;Liu,H.;Long,Y.;Zhang,R.;Zhao,C.;andCohan,
A.2024.FinanceMath:Knowledge-intensivemathreasoning
in finance domains. InACL, 12841–12858.
Zheng,L.;Guha,N.;Arifov,J.;Zhang,S.;Skreta,M.;Man-
ning,C.D.;Henderson,P.;andHo,D.E.2025. Areasoning-
focused legal retrieval benchmark. InCSLAW, 169–193.