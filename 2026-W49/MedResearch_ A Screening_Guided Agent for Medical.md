# MedResearch: A Screening-Guided Agent for Medical Deep Research

**Authors**: Chunze Yang, Qidong Liu, Wenjie Zhao, Jiusong Ge, Di Zhang, Jiashuai Liu, Lei Wu, Junbo Lu, Ni Zhang, Xian Wu, Zeyu Gao, Chen Li

**Published**: 2026-12-01 07:51:59

**PDF URL**: [https://arxiv.org/pdf/2612.01212v1](https://arxiv.org/pdf/2612.01212v1)

## Abstract
Medical deep research collects evidence that meets predefined eligibility criteria and synthesizes it into reports to support medical decision-making. A well-supported report, however, does not ensure comprehensive coverage of eligible evidence. Task-trained methods require additional supervision, while training-free methods reuse existing models but often use screening mainly to select sources rather than guide subsequent actions. Acting on screening judgments poses two challenges: exclusions may be incorrect, and the amount of undiscovered eligible evidence is unknown. To face these challenges, we introduce MedResearch, a training-free agent built around Screen-to-Steer: screening judgments guide both evidence retention and subsequent agent actions. Its Protocol Reader reassesses first-pass exclusions with additional text from the same source; Eligibility Memory preserves the resulting judgments and search progress; and the Search Controller uses this state to direct further retrieval, trigger one-shot recovery, or stop. The retained evidence is then synthesized into a structured research report, with all model weights kept frozen throughout execution. Experiments on MetaSyn and CLEF show higher evidence-selection recall and F1 than the evaluated RAG and deep research baselines, alongside consistent gains in conclusion-direction alignment and expert-assessed synthesis quality. Ablations and evidence-flow analysis further highlight the complementary roles of reassessment, memory, and action control in collecting and retaining evidence for synthesis. Code is available at https://github.com/Pureeeee/MedResearch.

## Full Text


<!-- PDF content starts -->

Preprint
MEDRESEARCH: A SCREENING-GUIDEDAGENT FOR
MEDICALDEEPRESEARCH
Chunze Yang1, Qidong Liu1,B, Wenjie Zhao1, Jiusong Ge1, Di Zhang1, Jiashuai Liu1,
Lei Wu1, Junbo Lu1, Ni Zhang1, Xian Wu2, Zeyu Gao3, Chen Li1,B
1School of Computer Science and Technology, Xi’an Jiaotong University
2Tencent Jarvis Lab
3University of Cambridge
BCorresponding authors
{pureeeee,zhao wenjie,JiusongGe,dzhang,ljs1007599414,2216113083,
lujunbo}@stu.xjtu.edu.cn
{liuqidong,nizhang,cli}@xjtu.edu.cn,kevinxwu@tencent.com
zg323@cam.ac.uk
ABSTRACT
Medical deep research collects evidence that meets predefined eligibility crite-
ria and synthesizes it into reports to support medical decision-making. A well-
supported report, however, does not ensure comprehensive coverage of eligible
evidence. Task-trained methods require additional supervision, while training-free
methods reuse existing models but often use screening mainly to select sources
rather than guide subsequent actions. Acting on screening judgments poses two
challenges: exclusions may be incorrect, and the amount of undiscovered eligible
evidence is unknown. To face these challenges, we introduceMedResearch, a
training-free agent built aroundScreen-to-Steer: screening judgments guide both
evidence retention and subsequent agent actions. Its Protocol Reader reassesses
first-pass exclusions with additional text from the same source; Eligibility Mem-
ory preserves the resulting judgments and search progress; and the Search Con-
troller uses this state to direct further retrieval, trigger one-shot recovery, or stop.
The retained evidence is then synthesized into a structured research report, with all
model weights kept frozen throughout execution. Experiments on MetaSyn and
CLEF show higher evidence-selection recall and F1 than the evaluated RAG and
deep research baselines, alongside consistent gains in conclusion-direction align-
ment and expert-assessed synthesis quality. Ablations and evidence-flow analysis
further highlight the complementary roles of reassessment, memory, and action
control in collecting and retaining evidence for synthesis. Code is available at
https://github.com/Pureeeee/MedResearch.
1 INTRODUCTION
Medical deep research retrieves and synthesizes scientific evidence to support clinical decisions
and guide medical research (Page et al., 2021; Wang et al., 2025a). Given a medical question,
predefined eligibility criteria, and a searchable literature corpus, the task is to collect and retain
evidence that meets these criteria as comprehensively as possible, then synthesize it into a research
report (Rethlefsen et al., 2021). Automating this workflow draws on the multi-step search and
synthesis capabilities of general-purpose deep research (Shao et al., 2024; Du et al., 2026).However,
a well-supported report derived from general-purpose deep research does not imply comprehensive
coverage of eligible evidence. Evidence may be missed during retrieval or mistakenly excluded
during screening (Xie et al., 2026). In medicine, omitting evidence of limited benefit or adverse
effects can lead to overstated treatment benefits or underestimated harms, potentially misleading
clinical decisions (Eyding et al., 2010).
Existing medical deep research approaches can be broadly grouped by whether they require ad-
ditional task-specific training, as shown in Figure 1.(i) Task-trained methods. This thread of
1
arXiv:2612.01212v1  [cs.AI]  1 Dec 2026

Preprint
methods,e.g.,LEADS (Wang et al., 2025b), MedCPT (Jin et al., 2023), and Bio-SIEVE (Robinson
et al., 2023), uses additional task-specific training to acquire specialized capabilities for medical ev-
idence retrieval and screening. However, such approaches rely on substantial task-specific data and
training, making them costly to build and less convenient to adapt when the target domain or review
workflow changes.(ii) Training-free methods. By contrast, methods such as TrialMind (Wang
et al., 2025a) reuse existing language models and retrieval tools, allowing new medical questions
and eligibility criteria to be supplied without updating model parameters. Recent agentic workflows
such as ProtoMA (Xie et al., 2026) and MedSR-Copilot (Huang et al., 2026) further coordinate
retrieval, screening, and synthesis. Yet existing agentic workflows use screening, which checks evi-
dence against eligibility criteria, mainly to decide what evidence to keep, rather than to guide what
the agent should do next, limiting how evidence collection adapts to what has already been learned.
Figure 1:Two routes to medical deep research.MedResearch follows the training-free route.
The limitations of training-free workflows motivateScreen-to-Steer: screening judgments should
guide both what evidence to keep and what the agent does next. For a training-free medical deep
research agent, this raises two challenges.(i) Noisy Feedback. Limited evidence can cause the
agent to mistake missing information for a failed eligibility criterion, so an incorrect exclusion may
both discard eligible evidence and misguide later actions (Khraisha et al., 2024; Matsui et al., 2024).
(ii) Coverage Uncertainty. The agent only observes the evidence collected so far, not the full set
of eligible evidence (Callaghan & M ¨uller-Hansen, 2020). Thus, finding no new eligible evidence
does not imply that collection is complete: stopping may miss evidence, while continuing incurs
additional cost (Boetje & van de Schoot, 2024; Callaghan et al., 2024).
We implementScreen-to-SteerasMedResearch, a training-free medical deep research agent built
on a frozen retriever and language model. To mitigateNoisy Feedback, itsProtocol Readerscreens
retrieved evidence and reassesses first-pass exclusions with additional text from the same source
when available.Eligibility Memorypreserves the final screening judgments and search progress
so they can guide subsequent actions. To manageCoverage Uncertainty, the devisedSearch Con-
trolleruses the screening history and number of new inclusions to direct retrieval and choose con-
tinued search, one-shot recovery, or stopping. During ordinary search, new candidates return to the
reader, and their screening results update the memory before the next action. At termination, the
agent then generates the retained evidence into a structured research report and returns the support-
ing sources and an execution trace. Our contributions are threefold:
• We introduceScreen-to-Steerfor medical deep research, where screening judgments guide both
evidence selection and subsequent agent actions, coupling exclusion reassessment with adaptive
evidence collection.
• We instantiate this design asMedResearch, a training-free medical deep research agent that in-
tegrates aProtocol Reader,Eligibility Memory, andSearch Controllerto connect evidence
screening with adaptive evidence collection and report synthesis.
• We evaluate MedResearch onMetaSynandCLEF, where it achieves higherevidence-selection
recall and F1than the evaluated general-purpose and medical deep research methods, and fixed
2

Preprint
RAG baselines. Report-level evaluation and component ablations further examine synthesis qual-
ity and the contributions of the proposed design.
2 PROBLEMSETUP
We studymedical deep research, where a system collects scientific evidence under explicit medi-
cal eligibility criteria and synthesizes the selected evidence into a research report. Compared with
general-purpose deep research, this setting makeswhich evidence is eligible and how comprehen-
sively it is collectedexplicit parts of the task, rather than focusing only on the final report.
Formally, letpdenote a medical research protocol andDa searchable literature corpus. The protocol
specifies a medical question together with its inclusion and exclusion criteria. Given(p,D), the
system retrieves a candidate setC(p)⊆ Dand screens these candidates to produce a predicted
eligible-evidence set bG(p):
bG(p)⊆ C(p)⊆ D.(1)
Each paper inDis treated as one evidence record. The goal of evidence collection is to retain
eligible records as comprehensively as possible while avoiding incorrect inclusions.
The system then synthesizes the selected evidence into a research report: bR(p):
bR(p) = Synthesize 
p,bG(p)
.(2)
Thus, medical deep research comprises two connected stages:evidence collection, which deter-
mines the evidence base, andreport synthesis, which organizes that evidence into the final research
output. Evidence collection may operate on a fixed candidate pool or acquire additional candidates
iteratively as research proceeds.
3 MEDRESEARCH
Given a medical research protocolpand a searchable literature corpusD,MedResearchimplements
Screen-to-Steerwith a frozen retriever and language model. TheProtocol Readerfirst determines
which retrieved evidence should be retained. Because limited text can lead to premature exclusions,
it selectively revisits excluded candidates with additional text from the same source when available.
The agent preserves these judgments so they can guide subsequent evidence collection. TheEligi-
bility Memoryrecords the reader’s final inclusion and exclusion judgments and tracks the progress
of evidence collection. TheSearch Controlleruses this accumulated information to decide what
the agent should do next. Further search returns new candidates to the Protocol Reader, whose
judgments update the memory before the next action is taken. Together, these components realize
Screen-to-Steer: screening judgments determine both what evidence is retained and how subse-
quent evidence collection proceeds. At termination, the accumulated evidence forms bG(p)and is
passed to report synthesis. Figure 2 summarizes the workflow.
Figure 2:Overview of MedResearch.The Protocol Reader produces screening judgments, Eligi-
bility Memory stores them with search progress, and the Search Controller uses this state to select
the next action. Ordinary search returns new candidates to the reader, closing the loop.IandE
denote predicted INCLUDEand EXCLUDElabels, respectively.
3

Preprint
3.1 PROTOCOLREADER
Screening from limited text can produce unreliable exclusions when information needed by the
eligibility criteria has not yet been observed. TheProtocol Readertherefore refines screening
judgments before they guide later agent actions. It first performs a short screening pass and then
selectively reassesses first-pass exclusions using additional text from the same source. In detail, the
reader is implemented by a frozen language modelL ϕ, whose parametersϕremain fixed throughout
execution. We denote the two operations byScreen ϕandReassess ϕ; both use the same underlying
model with distinct screening and reassessment instructions.
Protocol-Guided Screening. LetBdenote an ordered batch of candidate records passed to the
reader, and letd∈Bdenote an individual candidate. For eachd, the reader constructs an initial
reading contextxs
dfrom its available abstract text and metadata. The superscriptsdenotes the initial
screening pass. Given the review protocolp, the reader produces one labelbys
d∈ {I,E}per candidate:
{bys
d}d∈B= Screen ϕ 
p,{xs
d}d∈B
.(3)
Here,I(INCLUDE) marks a candidate for retention as evidence, whereasE(EXCLUDE) marks it for
exclusion based on the current reading context. First-pass exclusions are revisited before the final
screening decision.
Exclusion Reassessment. To reduce premature exclusions, the reader revisits candidates initially
labeled EXCLUDE. These candidates formB E={d∈B:bys
d=E}, retaining their order inB.
For eachd∈B E, the reader constructs the reassessment contextxl
dfrom the initial context and any
further available abstract text. The superscriptldenotes the expanded-context reassessment pass.
The same frozen model produces the reassessed labels:
{byl
d}d∈BE= Reassess ϕ 
p,{xl
d}d∈BE
.(4)
Initial inclusions remain unchanged, while initial exclusions take their reassessed labels. Writingby d
without a superscript for the final reader decision, we have:
byd=I,bys
d=I,
byl
d,bys
d=E.(5)
AnE→Itransition withdraws the initial exclusion, whereasE→Eupholds it. The final labels are
then used for record selection and search-memory updates.
3.2 ELIGIBILITYMEMORY
Eligibility Memoryconnects the Protocol Reader’s final screening judgments to subsequent agent
actions. It preserves positive and negative eligibility feedback in query memoriesP tandN t, con-
taining records finally judged INCLUDEand EXCLUDE, respectively. Together with search progress,
these memories summarize what the agent has learned from previously screened evidence and pro-
vide the state used by theSearch Controllerto guide subsequent evidence collection.
Memory Initialization. The initial batchB 0is retrieved using the protocol-derived query, ordered
by retrieval rank, and processed by theProtocol Reader. The selected evidence is retained for final
output, while a fixed top-ranked subset ofB 0is used to seed query memory. Within this subset,
retained inclusions populateP 0, and records with final EXCLUDElabels populateN 0. All initial
candidates are marked visited,V 0=B 0. Detailed initial-selection and memory-seeding rules are
provided inAppendix B.4.
Memory Update. For each ordinary search roundt≥1, the new candidate batchB tfirst passes
through theProtocol Reader. For each recordd∈B t, letby ddenote the reader’s final label after
screening and any required reassessment. New INCLUDErecords are retained for final output and
added to positive memoryP t, while records that remain EXCLUDEare added to negative memory
Nt. Existing memory entries are retained across rounds. An exclusion reversed by reassessment
therefore contributes positive rather than negative feedback. In this way, each screening round up-
dates the state that will guide the agent’s subsequent actions.
Search Progress. Alongside screening judgments, the memory tracks what has already been exam-
ined and how productive recent search has been. The visited-record setV tstarts withV 0=B 0and
4

Preprint
grows with each new batch, allowing retrieval to skip previously screened records. For an ordinary
batchB t, the observed yield is:
Yt=|{d∈B t:byd=I}|,(6)
whereIdenotes INCLUDE. The yield history isH t= (Y 1, . . . , Y t), withH 0empty.
Together, the query memories, visited records, and yield history form the search state:
St= (P t, Nt, Vt, Ht).(7)
This state links memory update to subsequent search:P tandN tprovide eligibility feedback for
query construction,V tprevents repeated retrieval, andH tsummarizes recent search progress. The
Search Controllerthen usesS tto determine the agent’s next action.
3.3 SEARCHCONTROLLER
TheProtocol Readerproduces final screening judgments, andEligibility Memorycombines them
with search progress to update the stateS t. TheSearch Controllerthen applies a fixed, state-
dependent policy to choose SEARCH, one-shot RECOVER, or STOP. After the initial candidates
have been screened and memory has establishedS 0, the controller starts the first ordinary search if
unseen candidates remain.
Yield-Guided Actions. After ordinary roundt, the controller uses the updated stateS tto select the
next action. Here,Y tcounts the new predicted inclusions in that round, andT maxis the maximum
number of ordinary search rounds. If no unseen candidates remain, the controller selects STOP.
Otherwise, the controller applies the following yield-guided policy:
at=

RECOVER, Y t= 0, t >1, P t̸=∅,
SEARCH, Y t>0, t < T max,
STOP,otherwise.(8)
A zero yield in the first ordinary round stops collection immediately. A later zero yield can trigger
recovery when positive memory is available, including at roundT max. A productive round continues
search unless the round limit has been reached, in which case the agent stops without recovery.
Observed yield measures search progress, not whether all eligible evidence has been found.
Memory-Guided Search. To execute ordinary search roundt, the controller constructs a query
using the negative memory in the preceding stateS t−1. Letq 0be the unit-normalized base query
vector derived from the protocol, ande(d)the retriever’s unit-normalized document vector. For
a nonempty memoryF, letµ(F) =|F|−1P
d∈Fe(d), withµ(∅) = 0. The updated query and
candidate batch are then obtained as follows:
qt= norm(q 0−λµ(N t−1)), B t= Retrieve(q t,D \V t−1, b),(9)
wherenorm(z) =z/∥z∥ 2,λcontrols feedback strength, andbis the maximum batch size. The
update follows vector-space relevance feedback (Salton & Buckley, 1990), shifting the base query
away from the average representation of records judged ineligible. Positive memory contributes to
query construction only during recovery. TheProtocol Readerprocesses the retrieved batch, and
Eligibility Memoryincorporates its final judgments and yield to formS t, which the controller uses
to select the next action.
One-Shot Recovery. When RECOVERis selected after roundt, the controller constructs a recovery
query using both positive and negative memory:
qrec= norm(q 0+λµ(P t)−λµ(N t)).(10)
The retriever returns at mostbunseen candidates. TheProtocol Readerapplies only short screening
to this terminal batch, and its predicted inclusions are retained for final output. Recovery performs
no reassessment or query-memory update, and no further search round follows.
The final evidence set bG(p)combines the evidence retained during initialization, the final inclusions
from all ordinary rounds, and any short-screen inclusions from recovery. This output is accumulated
separately from query memory and passed to report synthesis.
5

Preprint
4 EXPERIMENTS
4.1 SETUP
Benchmarks. We evaluate medical deep research onMetaSyn(Xie et al., 2026) andCLEF TAR
2018(Kanoulas et al., 2018). MetaSyn evaluates evidence recovery against its reference inclusion
set; CLEF uses abstract-screen relevance. We evaluate both Qwen and GPT on all 86 MetaSyn
reviews and evaluate Qwen on 30 CLEF reviews. Each workflow selects evidence and produces a
research report.Appendix Adescribes the data and evaluation protocol.
Baselines and Protocol. We compare seven baselines grouped by evidence collection and synthesis.
Fixed RAG baselinesinclude BM25-RAG, using BM25 (Robertson & Zaragoza, 2009), Dense-
RAG, and MA-RAG.General-purpose deep research methodsinclude GPT-R (GPT Researcher)
and OpenDR (Open Deep Research), following the MetaSyn comparison (Xie et al., 2026).Medical
deep research methodsinclude ProtoMA (Xie et al., 2026) and MedSR-Copilot (Huang et al.,
2026) in its adapted configuration.Appendix B.1details their settings and adaptations.
Implementation Details. MedResearch pairs the frozen MA-Retriever (Xie et al., 2026) with
Qwen3.6-35B-A3B-FP8orGPT-5.6 Sol(xhigh) on MetaSyn; CLEF uses Qwen. Local Qwen
uses vLLM 0.19.0, while GPT inference is accessed remotely. The same Qwen checkpoint sepa-
rately evaluates reports from both generation backbones. All model weights remain fixed during
execution. We retrieve up to 200 initial candidates, seed query memory from the first 40, and run at
most five ordinary search rounds with 10 candidates per batch. The controller can trigger one termi-
nal recovery batch. The default feedback weight isλ= 0.5. Screening and reassessment expose up
to 500 and 2,000 abstract characters, respectively.Appendix Bgives the full configuration.
Evaluation Metrics. We report seven review-macro metrics in three groups.Evidence selection
comprises inclusion precision (Inc.P), recall (Inc.R), and F1 (Inc.F1).Retrieval and retentioncom-
prises candidate recall (Cand.R) and the fraction of retrieved reference evidence retained in the out-
put (Ret.).Report synthesiscomprises conclusion-direction accuracy (Dir.A) and reference-finding
coverage (Insights) (Xie et al., 2026). All main-table scores are percentages.Appendix Cdefines
the metrics and aggregation;Appendix D.1reports structure quality (SQ) and criteria consistency;
Appendix D.3reports balanced accuracy, NPV , and candidate F1.
4.2 MAINRESULTS
Overall Comparison on MetaSyn. Table 1 shows thatMedResearch achieves the highest
evidence-selection recall and F1 under both backbones, with F1 gains of 14.44 and 9.55 per-
centage points over the strongest baselines in the Qwen and GPT settings, respectively. It combines
broad retrieval coverage with strong retention of eligible evidence. With Qwen, MA-RAG retrieves
most reference evidence, yet much of it does not reach its final output. MedResearch achieves
comparable candidate coverage while raising retention from 52.64% to 80.54%, turning more of
the retrieved evidence into the final evidence base. With GPT, MedResearch combines the high-
est candidate recall and retention with the second-highest precision, yielding the strongest F1. The
advantage extends across fixed RAG, general-purpose deep research, and medical deep research
baselines. This pattern aligns with Screen-to-Steer: candidate screening guides continued evidence
collection, so the workflow addresses both finding eligible evidence and preserving it for synthesis.
Overall Comparison on CLEF. Table 2 highlights the importance of retaining evidence after re-
trieval. Dense-RAG achieves the highest candidate recall, but MedResearch obtains higher final
recall and F1, improving F1 by 12.80 percentage points. The distinction lies in what happens after
candidates are found: MedResearch retains 68.45% of retrieved reference evidence, compared with
43.14% for Dense-RAG, despite their similar candidate coverage. ProtoMA provides a complemen-
tary contrast: its relatively strong retention among baselines is accompanied by limited candidate
coverage, restricting final evidence recovery. MedResearch combines competitive coverage with
the strongest retention, producing the best final evidence-selection F1. These results reinforce the
motivation for exclusion reassessment and history-guided collection: retrieving a relevant candidate
is only useful when the workflow also recognizes and preserves it as eligible evidence.
Report Synthesis.MedResearch achieves the highest conclusion-direction accuracy in all three
evaluation settings, extending its strong evidence-selection performance to the final report. Direc-
6

Preprint
Table 1:Medical deep research on MetaSyn.Results with Qwen3.6-35B-A3B-FP8 and GPT-5.6
Sol (xhigh); all metrics are higher-is-better.
Evidence Selection Retrieval / Retention Report Synthesis
MethodInc.P Inc.R Inc.F1 Cand.R Ret. Dir.A Insights
(a) MetaSyn / Qwen3.6-35B-A3B-FP886 reviews
BM25-RAG 55.49 43.96 43.44 74.85 57.03 58.14 30.63
Dense-RAG63.7448.76 51.01 86.61 55.32 53.4934.65
MA-RAG 63.22 50.01 50.87 91.71 52.64 58.14 34.19
GPT-R 53.74 30.73 35.79 60.75 49.27 47.67 19.30
OpenDR 28.93 28.32 25.91 73.07 36.27 53.49 34.38
ProtoMA 57.40 39.03 41.95 59.21 65.11 46.51 31.09
MedSR-Copilot 59.79 33.86 38.50 83.30 41.91 54.65 24.88
MedResearch 62.53 75.77 65.45 93.17 80.54 65.12 30.70
(b) MetaSyn / GPT-5.6 Sol (xhigh)86 reviews
BM25-RAG 58.81 51.16 48.61 74.55 68.02 40.70 25.88
Dense-RAG 62.82 55.65 51.60 86.45 62.38 45.35 24.71
MA-RAG 55.30 58.77 50.97 91.61 62.49 45.35 26.59
GPT-R83.2450.13 57.52 75.90 64.17 44.19 26.59
OpenDR 62.51 39.04 41.07 78.64 48.98 41.86 21.41
ProtoMA 67.35 40.95 46.37 67.25 60.56 43.02 25.48
MedSR-Copilot 54.35 26.62 31.38 84.38 31.99 39.53 18.35
MedResearch 74.65 67.37 67.07 93.04 72.23 47.67 28.24
Values are percentages.Bold/underline : best/second-best per block, including ties. Metric definitions appear inAppendix C;
paired 95% bootstrap CIs and evaluator audits appear inAppendix D.4.
Table 2:Medical deep research on CLEF with Qwen.Evidence selection uses the abstract-screen
relevance endpoint.
Evidence Selection Retrieval / Retention Report Synthesis
MethodInc.P Inc.R Inc.F1 Cand.R Ret. Dir.A Insights
CLEF / Qwen30 reviews
BM25-RAG 66.03 20.72 27.71 50.19 41.34 46.67 29.33
Dense-RAG 68.13 24.28 31.25 63.6943.14 46.67 34.00
MA-RAG71.3323.97 30.59 60.65 39.82 33.3339.33
GPT-R 54.57 13.05 18.54 28.73 47.74 50.00 26.00
OpenDR 24.48 8.42 11.09 31.04 22.23 40.00 18.00
ProtoMA 49.76 11.59 16.00 21.47 53.98 43.33 30.00
MedSR-Copilot 67.35 14.70 21.99 55.93 27.21 53.33 35.33
MedResearch 58.26 42.91 44.05 62.31 68.45 56.67 38.67
Values are percentages.Bold/underline : best/second-best per block, including ties. Metric definitions appear inAppendix C;
paired 95% bootstrap CIs and complementary full-text recall appear inAppendix D.4.
tion accuracy measures alignment with the reference conclusion, while insight coverage measures
coverage of reference findings. MedResearch leads both measures on MetaSyn with GPT and ranks
second in insight coverage on CLEF, where it also leads in direction accuracy. These results show
that the workflow supports both evidence recovery and reporting medically relevant conclusions.
This is central to medical deep research: collected evidence must be retained and synthesized into an
informative account of the medical question.Appendix D.1reports structure quality (SQ) and crite-
ria consistency;Appendix D.3reports balanced accuracy, NPV , and candidate F1. Across Tables 1–
2, all 21/21 paired baseline∆Inc.F1 95% bootstrap CIs exceed zero (Holmp≤0.00092); against
Dense-RAG, blinded two-expert grading of 40 paired reports (3.92vs.3.77,p= 0.0164; 86.25%
7

Preprint
0 2 4 6
F1 drop from full (pp)w/o A
w/o B
w/o C4.96
3.05
1.915.13
2.55
1.22MetaSyn CLEF
(a)Component ablations
0 0.25 0.5 0.75 1λ0123F1 change vs.λ=0 (pp)
defaultMetaSyn CLEF (b)Feedback-weight sensitivity
Figure 3:Component ablations and feedback sensitivity with Qwen.(a) F1 drop from full sys-
tem. (b) F1 change fromλ= 0. Values are percentage-point differences on MetaSyn and CLEF.
direction agreement with Qwen,κ= 0.718), GPT-6.1 evaluation across 232 reports (+12.79points
on MetaSyn Dir.A), and unclipped MetaSyn synthesis (33.02%vs.32.09%Insights) further corrob-
orate report-level gains (Appendix D.4), whileAppendix D.5details cross-method exposure and
token budgets.
4.3 COMPONENTABLATIONS
We remove exclusion reassessment (w/oA), Eligibility Memory (w/oB), and the Search Controller
(w/oC) individually (Figure 3(a)).All three removals lower F1 on both datasets.Removing
reassessment causes the largest decline, showing the value of revisiting potential exclusions be-
fore they affect retention and feedback. Removing memory weakens the use of prior judgments in
later search, while removing the controller eliminates progress-based action selection even when
reassessment and memory are retained. Together, the three components revise exclusions, pre-
serve feedback, and control subsequent actions. This coupling turns local screening judgments into
trajectory-level search decisions through persistent eligibility feedback across subsequent search
rounds.Appendix E.1reports all eight configurations.
Controlled Reassessment Attribution. On the frozen 200-document initial pool (search disabled),
selective reassessment (500→2,000characters: 74.97%/42.30% recall, 65.07%/43.68% F1 on
MetaSyn/CLEF) outperforms single-pass 500-character screening (61.08%/39.09% F1), single-pass
2,000-character screening (63.51%/42.75% F1), repeated500→500screening without added text
(63.16%/42.22% F1), and equal-budget 500-character voting (60.09%/37.00% F1), while raising
recall even when capped per review below single-pass 2,000-character token cost. Repeating the
initial 500 characters accounts for 54%–58% of the recall gain and characters 500–2,000 for 42%–
46%; beyond this fixed-retrieval reader, coupling reassessed labels with Eligibility Memory yields
∼3×larger F1 gains than memory alone while the Search Controller retains>97%of five-round
recall at lower cost (Appendices E.3–E.4).
4.4 HYPERPARAMETERSENSITIVITY
We vary the query-feedback weightλon MetaSyn and CLEF (Figure 3(b)). Atλ= 0, screening
history does not alter the query direction; small weights provide only limited adaptation.Mod-
erate feedback performs best:λ= 0.5gives the highest F1 on both datasets, with0.75close
behind. Strong negative feedback can also suppress useful evidence that shares features with ex-
cluded records. The decline atλ= 1is consistent with giving local screening judgments too much
influence over the protocol-derived query. The results favor refining, rather than overwhelming, the
original query.Appendix E.2provides the five settings.
4.5 VISUALIZATIONANALYSIS
Evidence Retrieval and Retention. Figure 4 separates missing evidence into retrieval misses
and post-retrieval losses. On MetaSyn with Qwen and on CLEF, MedResearch’s retrieved-but-
unretained segment is substantially smaller than those of MA-RAG and Dense-RAG, respectively,
8

Preprint
Retained
Retrieved, not retained
Not retrieved
Candidate recall
(a) MetaSyn / Qwen
86 reviews
0
25
50
75
100
44.0
48.8
30.7
28.3
50.0
39.0
33.9
75.8
(b) MetaSyn / GPT
86 reviews
0
25
50
75
100
51.2
55.6
50.1
39.0
58.8
41.0
26.6
67.4
(c) CLEF / Qwen
30 reviews
0
25
50
75
100
20.7
24.3
13.1
8.4
24.0
11.6
14.7
42.9
BM25-RAG
Dense-RAG
GPT-R
OpenDR
MA-RAG
ProtoMA
MedSR-Copilot
MedResearch
Share of reference evidence (%)
Figure 4:Where reference evidence is lost.Bars partition the reference set into retained evidence,
retrieved but unretained evidence, and unretrieved evidence. The vertical tick marks candidate recall.
Figure 5:Screen-to-Steer in a recorded case.Additional evidence reverses an initial exclusion,
updates eligibility memory, and connects the retained evidence (where “Twenty-four studies” in
Panel 4 reflects the 24retained abstract-stage candidatesprior to full-text review inCD010680) to
the final report.
despite similar candidate coverage. The benefit is therefore visible not only in finding evidence but
in preserving what has already been found—the objective of reassessing first-pass exclusions. With
GPT, the comparison against GPT-R also shows broader candidate coverage. These distinct patterns
connect the final recall gains to both retrieval and retention. This stage-wise view reveals where
evidence is lost before report generation.
A Screening-to-Action Example. Figure 5 follows a reference-positive CLEF record. Additional
text states that ankle-brachial index (ABI) findings were confirmed by arterial duplex ultrasonogra-
phy, and the reader revises EXCLUDEto INCLUDE. The record is retained for output and enters posi-
tive query memory because it lies within the initial seed. The agent then examines 10 new candidates
and stops at zero new inclusions. This sequence shows how a revised screening judgment enters the
state used for subsequent actions. It also illustrates how screening decisions persist beyond the cur-
rent record. In CLEF (e.g.,CD010680, 24 records), retained outputs denoteretained abstract-stage
candidatesfor scoping prior to paywalled full-text review, complementing MedResearch’s highest
recall (57.33%) on official full-text inclusion labels (Appendices D.4andF).Appendix Fgives the
case details.
5 RELATEDWORK
General Deep Research Methods. Retrieval-augmented generation (RAG) grounds language mod-
els in external evidence through retrieval (Lewis et al., 2020). Building on this paradigm, recent deep
research agents perform iterative information seeking and evidence synthesis over multiple retrieval
rounds. ReAct (Yao et al., 2022) interleaves reasoning with external actions, while STORM (Shao
et al., 2024) organizes multi-perspective retrieval to support long-form report generation. More re-
cent benchmarks, such as DeepResearch Bench (Du et al., 2026), evaluate research agents in terms
of both report quality and citation-supported information gathering. These methods demonstrate
9

Preprint
the effectiveness of agentic retrieval for open-ended research tasks, but they primarily emphasize
the quality and factual grounding of the final synthesis. In contrast, medical evidence synthesis
additionally requires high-recall evidence collection, where missing protocol-eligible studies may
directly affect downstream conclusions.
Medical Deep Research Methods. Medical deep research requires domain-specific retrieval, eligi-
bility screening, evidence extraction, and synthesis under explicit review protocols. Prior work has
addressed individual components, including biomedical retrieval with MedCPT (Jin et al., 2023) and
automated systematic-review screening with Bio-SIEVE (Robinson et al., 2023). More integrated
systems, such as LEADS (Wang et al., 2025b) and TrialMind (Wang et al., 2025a), combine retrieval,
eligibility assessment, and structured evidence extraction, while recent agentic frameworks includ-
ing MetaSyn’s ProtoMA (Xie et al., 2026) and MedSR-Copilot (Huang et al., 2026) further sup-
port protocol-oriented screening, extraction, meta-analysis, and evidence synthesis. Despite these
advances, existing systems largely treat screening as a downstream processing stage rather than per-
sistent feedback for controlling subsequent search. MedResearch instead couples reassessment of
first-pass exclusions with persistent eligibility memory, allowing previous screening decisions to
guide subsequent retrieval, recovery, and termination. This forms a unified retrieval–screening loop
without requiring online human eligibility labels or task-specific retrieval-model updates.
6 CONCLUSION
We presentedMedResearch, a training-free medical deep research agent built aroundScreen-to-
Steer. By connecting exclusion reassessment, persistent screening memory, and action selection,
the agent uses its accumulated judgments to guide evidence collection and retain sources for re-
port synthesis. Experiments on MetaSyn and CLEF show higher evidence-selection recall and F1
than the evaluated baselines, driving consistent improvements in conclusion-direction alignment and
expert-assessed synthesis quality. Evidence-flow analysis further shows that retrieval coverage alone
is insufficient: retaining eligible evidence through screening is essential to the final synthesis. The
retained sources and execution trace also make evidence collection inspectable, linking the report’s
evidence base to the screening decisions and search actions that produced it. More broadly, the re-
sults highlight screening history as a reusable control signal, linking what an agent has learned from
evidence to what it does next.
10

Preprint
AI USESTATEMENT
The research question and core method were formulated by the authors. We used ChatGPT and
Codex to assist with implementing and executing author-designed experiments, providing feedback
on implementation and experimental procedures, revising and translating manuscript text, search-
ing and organizing literature, interpreting and presenting results, and preparing LaTeX and scien-
tific figures. The authors made the final methodological and reporting decisions. Separately, lan-
guage models are components of the evaluated systems, performing evidence screening, exclusion
reassessment, and report synthesis. Language-model-assisted evaluation is also used to extract and
assess report content against benchmark references, as described in Section 4.1 and Appendix C.4.
The authors take responsibility for the final text, code, experimental claims, and visual artifacts,
including material prepared with AI assistance.
ETHICSSTATEMENT
MedResearch is intended to assist medical evidence research, not to provide clinical advice or re-
place expert review. Missed eligible evidence, incorrect inclusions, and errors in generated reports
can affect downstream conclusions. Reports and selected sources therefore require expert assess-
ment before clinical or policy use. The reported benchmark evaluations concern evidence selection
and report assessment; they do not constitute prospective clinical validation.
REPRODUCIBILITYSTATEMENT
Section 3 describes the screening, memory, and control procedure. Appendix A details the bench-
mark settings, Appendix B presents the execution configuration, and Appendix C defines the evalua-
tion measures. Additional quantitative results and the complete component comparison are provided
in Appendices D and E.1, respectively. The code repository is linked in the abstract.
REFERENCES
Josien Boetje and Rens van de Schoot. The safe procedure: a practical stopping heuristic for active
learning-based screening in systematic reviews and meta-analyses.Systematic reviews, 13(1):81,
2024.
Max Callaghan, Finn M ¨uller-Hansen, Melissa Bond, Candyce Hamel, Declan Devane, Wojciech
Kusa, Alison O’Mara-Eves, Rene Spijker, Mark Stevenson, Claire Stansfield, et al. Computer-
assisted screening in systematic evidence synthesis requires robust and well-evaluated stopping
criteria.Systematic Reviews, 13(1):284, 2024.
Max W Callaghan and Finn M ¨uller-Hansen. Statistical stopping criteria for automated screening in
systematic reviews.Systematic reviews, 9(1):273, 2020.
Mingxuan Du, Benfeng Xu, Chiwei Zhu, Licheng Zhang, Xiaorui Wang, and Zhendong Mao. Deep-
research bench: A comprehensive benchmark for deep research agents. InInternational Confer-
ence on Learning Representations, volume 2026, pp. 42414–42448, 2026.
Dirk Eyding, Monika Lelgemann, Ulrich Grouven, Martin H ¨arter, Mandy Kromp, Thomas Kaiser,
Michaela F Kerekes, Martin Gerken, and Beate Wieseler. Reboxetine for acute treatment of
major depression: systematic review and meta-analysis of published and unpublished placebo
and selective serotonin reuptake inhibitor controlled trials.bmj, 341, 2010.
Haoming Huang, Qiaoyu Zheng, Pengcheng Qiu, Weike Zhao, Ya Zhang, Weidi Xie, Yanfeng Wang,
Xiaoman Zhang, and Chaoyi Wu. A prisma-aligned agentic framework for medical systematic
reviews and evidence synthesis.medRxiv, pp. 2026–07, 2026.
Qiao Jin, Won Kim, Qingyu Chen, Donald C Comeau, Lana Yeganova, W John Wilbur, and Zhiyong
Lu. Medcpt: Contrastive pre-trained transformers with large-scale pubmed search logs for zero-
shot biomedical information retrieval.Bioinformatics, 39(11):btad651, 2023.
11

Preprint
Evangelos Kanoulas, Dan Li, Leif Azzopardi, and Ren ´e Spijker. CLEF 2018 technologically assisted
reviews in empirical medicine overview. In Linda Cappellato, Nicola Ferro, Jian-Yun Nie, and
Laure Soulier (eds.),Working Notes of CLEF 2018 - Conference and Labs of the Evaluation
Forum, Avignon, France, September 10-14, 2018, volume 2125 ofCEUR Workshop Proceedings.
CEUR-WS.org, 2018. URLhttps://ceur-ws.org/Vol-2125/invited_paper_6.
pdf.
Qusai Khraisha, Sophie Put, Johanna Kappenberg, Azza Warraitch, and Kristin Hadfield. Can large
language models replace humans in systematic reviews? evaluating gpt-4’s efficacy in screen-
ing and extracting data from peer-reviewed and grey literature in multiple languages.Research
synthesis methods, 15(4):616–626, 2024.
Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal,
Heinrich K ¨uttler, Mike Lewis, Wen-tau Yih, Tim Rockt ¨aschel, et al. Retrieval-augmented gener-
ation for knowledge-intensive nlp tasks.Advances in neural information processing systems, 33:
9459–9474, 2020.
Kentaro Matsui, Tomohiro Utsumi, Yumi Aoki, Taku Maruki, Masahiro Takeshima, and Yoshikazu
Takaesu. Human-comparable sensitivity of large language models in identifying eligible stud-
ies through title and abstract screening: 3-layer strategy using gpt-3.5 and gpt-4 for systematic
reviews.Journal of Medical Internet Research, 26:e52758, 2024.
Matthew J Page, Joanne E McKenzie, Patrick M Bossuyt, Isabelle Boutron, Tammy C Hoffmann,
Cynthia D Mulrow, Larissa Shamseer, Jennifer M Tetzlaff, Elie A Akl, Sue E Brennan, et al. The
prisma 2020 statement: an updated guideline for reporting systematic reviews.bmj, 372, 2021.
Melissa L Rethlefsen, Shona Kirtley, Siw Waffenschmidt, Ana Patricia Ayala, David Moher,
Matthew J Page, and Jonathan B Koffel. Prisma-s: an extension to the prisma statement for
reporting literature searches in systematic reviews.Systematic reviews, 10(1):39, 2021.
Stephen Robertson and Hugo Zaragoza. The probabilistic relevance framework: Bm25 and beyond.
Foundations and trends® in information retrieval, 4(1-2):1–174, 2009.
Ambrose Robinson, William Thorne, Ben P Wu, Abdullah Pandor, Munira Essat, Mark Stevenson,
and Xingyi Song. Bio-sieve: exploring instruction tuning large language models for systematic
review automation.arXiv preprint arXiv:2308.06610, 2023.
Gerard Salton and Chris Buckley. Improving retrieval performance by relevance feedback.Journal
of the American society for information science, 41(4):288–297, 1990.
Yijia Shao, Yucheng Jiang, Theodore Kanell, Peter Xu, Omar Khattab, and Monica Lam. Assist-
ing in writing wikipedia-like articles from scratch with large language models. InProceedings
of the 2024 Conference of the North American Chapter of the Association for Computational
Linguistics: Human Language Technologies (Volume 1: Long Papers), pp. 6252–6278, 2024.
Zifeng Wang, Lang Cao, Benjamin Danek, Qiao Jin, Zhiyong Lu, and Jimeng Sun. Accelerating
clinical evidence synthesis with large language models.NPJ Digital Medicine, 8(1):509, 2025a.
Zifeng Wang, Lang Cao, Qiao Jin, Joey Chan, Nicholas Wan, Behdad Afzali, Hyun-Jin Cho, Chang-
In Choi, Mehdi Emamverdi, Manjot K Gill, et al. A foundation model for human-ai collaboration
in medical literature mining.Nature communications, 16(1):8361, 2025b.
Anzhe Xie, Weihang Su, Yujia Zhou, Yiqun Liu, and Qingyao Ai. Benchmarking llm agents on
meta-analysis articles from nature portfolio.arXiv preprint arXiv:2606.17041, 2026.
Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, and Yuan Cao.
React: Synergizing reasoning and acting in language models.arXiv preprint arXiv:2210.03629,
2022.
12

Preprint
SUPPLEMENTARYMATERIAL
This supplement covers datasets, implementation, evaluation, complete results, component analysis,
and the Reader and report templates.
Contents Page
A Datasets and Evaluation Protocol . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 14
A.1 Benchmarks and Cohorts . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 14
A.2 MetaSyn: Protocols and a Shared Literature Corpus . . . . . . . . . . . . . . . . . . . . . . 14
A.3 CLEF TAR 2018: Review-Specific Screening Pools . . . . . . . . . . . . . . . . . . . . . . 14
A.4 Evidence Selection and Report Evaluation . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 15
B Implementation Details . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 15
B.1 Baseline Methods and Their Execution Interfaces . . . . . . . . . . . . . . . . . . . . . . . . 15
B.2 Models and Runtime . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 16
B.3 Execution Configuration . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 16
B.4 Protocol Reader and Initial Selection . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 16
B.5 Eligibility Memory and Search Control . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 16
B.6 Report Synthesis . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 17
C Evaluation Metrics . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 17
C.1 Evidence Selection and Alternative Scores . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 17
C.2 Retrieval and Retention . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 17
C.3 Candidate-Level Screening Quality . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 18
C.4 Report Evaluation . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 18
C.5 Aggregation . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 18
D Extended Quantitative Results . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 20
D.1 Complete Report Evaluation . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 20
D.2 Alternative Evidence-Selection Scores . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 21
D.3 Candidate-Level Screening Quality . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 22
D.4 Paired Confidence Intervals, Audits, and CLEF Endpoints . . . . . . . . . . . . . . . . . . 23
D.5 Cross-Method Comparability and Inference Cost Ledger . . . . . . . . . . . . . . . . . . . 24
E Component Ablations and Sensitivity . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 25
E.1 Complete Component Matrix . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 25
E.2 Feedback-Weight Sensitivity . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 26
E.3 Controlled Reassessment Attribution and Fixed-Retrieval Baseline . . . . . . . . . . . . 26
E.4 Search Controller Trajectory and Stopping Analysis . . . . . . . . . . . . . . . . . . . . . . 27
F Qualitative Screen-to-Steer Example . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 27
G Reader and Report Templates . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 28
G.1 P1: Initial Screening . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 28
G.2 P2: Exclusion Reassessment . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 28
G.3 P3: MetaSyn Common Report . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 29
G.4 P4: CLEF Common Report . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 29
13

Preprint
A DATASETS ANDEVALUATIONPROTOCOL
A.1 BENCHMARKS ANDCOHORTS
The evaluation comprises two evidence-discovery settings: a shared scientific literature corpus in
MetaSyn and review-specific candidate pools in CLEF TAR 2018. Table A.1 gives the study cohorts.
Both MetaSyn backbones are evaluated on 86 reviews; the CLEF evaluation contains 30 reviews.
Table A.1:Evaluation Cohorts. Qwen denotes Qwen3.6-35B-A3B-FP8.
Dataset Generation backbone Reviews Evidence-selection endpoint
MetaSyn Qwen 86 Reference inclusion set
MetaSyn GPT-5.6 Sol (xhigh) 86 Reference inclusion set
CLEF Qwen 30 Abstract-screen relevance
A.2 METASYN: PROTOCOLS AND ASHAREDLITERATURECORPUS
MetaSyn is built from 422 expert-curated meta-analysis articles from Nature Portfolio journals.
Its construction records research questions, eligibility criteria, published included-study lists, and
synthesis targets; these fields are checked against the source articles and supplements. The released
split contains 336 training instances and 86 test instances, with a shared corpus of 140,585 PubMed-
linked article records (Xie et al., 2026). We use the 86-instance evaluation split with each generation
backbone.
Task Inputs and Reference Evidence. The input question is accompanied by Population, Interven-
tion or Exposure, Comparison, and Outcome fields, together with available eligibility and search
metadata. The reference set consists of corpus records linked to entries in the source review’s
included-study list. Thus, recovery is scored at the article-record level. The same article may sup-
port more than one review, and one underlying study may have several reports. The public test split
contains 1,677 review–article links covering 1,649 distinct linked articles, with 19.5 linked articles
per review on average (Xie et al., 2026).
Evidence Access. The released corpus exposes titles, abstracts, publication metadata, and stable
record identifiers; some records also have available full-text sections. MedResearch’s reading pro-
cedure uses the abstract-based contexts described in Appendix B.4. Source-review records are ex-
cluded from candidate retrieval, while the linked study reports remain eligible for discovery. The
source review supplies the offline reference evidence and report targets.
A.3 CLEF TAR 2018: REVIEW-SPECIFICSCREENINGPOOLS
CLEF TAR 2018 targets technologically assisted reviews in empirical medicine, with a focus
on diagnostic test accuracy. Its new test collection comprises 30 Cochrane reviews. The track
distinguishes collection-wide retrieval from screening documents returned by an expert Boolean
search (Kanoulas et al., 2018). Our experiments use the latter, review-specific candidate-pool set-
ting.
Each topic supplies a review identifier, research information, and a list of PubMed records. Protocol
information describes requirements such as the population, index test, target condition, reference
standard, and study design. These fields are mapped to the same question-and-criteria interface
used for MetaSyn. Retrieval and screening operate within the topic’s frozen pool, preserving the
association between each candidate and its record ID.
The evidence-selection endpoint is abstract-screen relevance. In the CLEF annotation scheme,
records relevant at this stage include reports that warrant full-text assessment, including some sub-
sequently excluded at full-text review. This differs from final-content inclusion (Kanoulas et al.,
2018). The label is therefore used consistently as the reference target for the CLEF precision, recall,
and F1 results.
14

Preprint
A.4 EVIDENCESELECTION ANDREPORTEVALUATION
For each review, the system receives the question, eligibility criteria, and searchable corpus. It ex-
poses candidates, selects records, and produces a report supported by the selected evidence. Record
IDs connect candidate exposure, final selections, and reference membership. The evaluator mea-
sures final evidence recovery separately from candidate coverage and report content.
MetaSyn supplies both record-level inclusion targets and review-level synthesis fields. For CLEF,
report assessment pairs the topic’s evidence-selection labels with review-level criteria and reference
findings, extending the screening evaluation to generated synthesis. The same set of eight compared
methods is retained in every reported block.
B IMPLEMENTATIONDETAILS
B.1 BASELINEMETHODS ANDTHEIREXECUTIONINTERFACES
The baselines span fixed-pool RAG, general-purpose deep research, and medical deep research.
Their distinctions concern how candidates are acquired and how eligibility is assessed.
For every method, evidence selection produces a complete, explicit set of selected record IDs before
report generation. Evidence-selection metrics are computed directly from these selected-ID sets,
independently of the generated report. The selected set is then frozen and passed to the report-
generation stage; report text is not used to recover, complete, or modify the selection.
BM25-RAG. The sparse baseline ranks article titles and abstracts using BM25 lexical matching
against the protocol-derived query. A fixed ranked pool is then passed to the language model for
evidence selection, which returns the complete selected-ID set used for evaluation and subsequent
report generation. It provides a lexical retrieval reference for the three fixed-RAG variants (Robert-
son & Zaragoza, 2009; Xie et al., 2026).
Dense-RAG. This variant substitutes the general-purpose BGE-large-en-v1.5 dense retriever for
lexical retrieval. Query and document representations supply semantic similarity scores, while can-
didate presentation and evidence selection follow the same fixed-pool procedure. The comparison
with BM25-RAG therefore examines a different retrieval representation within the same workflow
family (Xie et al., 2026).
MA-RAG. MA-RAG uses MetaSyn’s MA-Retriever, a BGE-based retriever trained on structured
review queries and included-article pairs. It provides a medically relevant, protocol-oriented candi-
date ranking to the fixed-RAG selector. The retriever is reused without additional training in these
runs. MedResearch uses the same retrieval tool within its screening-memory-control loop (Xie et al.,
2026).
GPT-R. GPT Researcher builds a research plan, issues queries, gathers source material, and assesses
candidate evidence through its multi-step research workflow. Its evidence-selection stage returns the
complete selected-ID set before report generation (Xie et al., 2026).
OpenDR. Open Deep Research organizes research through supervisor and researcher stages. Re-
searchers search and inspect evidence, and their findings are combined to determine the selected
evidence set. The complete selected-ID set is recorded before report generation, providing a general-
purpose multi-step deep-research baseline (Xie et al., 2026).
ProtoMA. ProtoMA is the protocol-oriented pipeline released with MetaSyn. It forms eligibil-
ity criteria, generates several PI/ECO-conditioned queries, merges and deduplicates their retrieved
candidates, and screens them in batches. Its screening stage produces the selected-ID set used for
evaluation and subsequent synthesis (Xie et al., 2026).
MedSR-Copilot. The original framework follows a PRISMA-aligned sequence of retrieval, coarse-
to-fine screening, data extraction, risk-of-bias assessment, and synthesis (Huang et al., 2026). For
this evaluation, we use its query-generation and evidence-selection stages, including hierarchical
screening, context filtering, and final candidate ranking. Available titles and abstracts supply the
screening context, and the resulting selected-ID set is fixed before report generation.
15

Preprint
B.2 MODELS ANDRUNTIME
The Qwen generator and report evaluator useQwen/Qwen3.6-35B-A3B-FP8. The local Reader
uses vLLM withtemperature=0,top p=1,n=1, andenable thinking=false. Output
limits are 768 tokens for initial screening and 2,048 for reassessment.
GPT generation usesgpt-5.6-solwithreasoning effort=xhigh. Qwen-specific decod-
ing settings apply only to local Qwen calls.
B.3 EXECUTIONCONFIGURATION
Table B.1 separates candidate acquisition, query-memory initialization, and Reader-call sizes. The
initial retrieval contains up to 200 records, all of which are screened. Only the top-ranked 40 records
can seed query memory; this prefix does not limit the evidence retained for the final output. Later
retrieval operates on unseen records in batches of at most ten.
Table B.1:MedResearch Execution Configuration.
Setting Symbol Value
Initial retrieval depthK 0 min(200,|D|)
Initial memory-seeding depths40
Ordinary / recovery batch sizeb10
Maximum ordinary search roundsT max 5
Feedback weightλ0.5
Initial screening request — up to 25 records
Ordinary / recovery request — up to 10 records
Initial evidence view — first 500 abstract characters
Reassessment context limit — up to 2,000 characters
The five-round limit counts ordinary search rounds after initialization. A triggered recovery is one
additional terminal batch. Initial Reader calls process at most 25 candidates at a time; search and
recovery calls process at most ten. These call-level limits are distinct from the size of the initial
candidate pool.
B.4 PROTOCOLREADER ANDINITIALSELECTION
Reading Contexts. Initial screening presents metadata and the first 500 available abstract charac-
ters. Only first-pass EXCLUDErecords are reassessed, using the base context and available charac-
ters 500–2,000 from the same abstract. With no further text, reassessment still runs with an empty
Additional evidence:field. It neither requests full text nor supplies inferred content. Ini-
tial INCLUDEdecisions remain unchanged; reassessed exclusions take their second-pass labels. As
quantified in Appendix E.3, revisiting first-pass exclusions even without added text overturns con-
servative batch exclusions (+7.58 and +4.77 recall points on MetaSyn and CLEF), motivating re-
assessment whenAdditional evidence:is empty.
For MetaSyn, reassessment uses available abstract characters 500–2,000 when present.
Initial Selection. A predicted initial inclusion is removed when both years are parseable and its
publication year exceeds the protocol’s search-end year by more than one. Missing or unparseable
years leave the decision unchanged, and there is no lower-year bound. The check applies only to
initial admission; ordinary search uses final Reader labels and recovery uses short-pass labels.
B.5 ELIGIBILITYMEMORY ANDSEARCHCONTROL
The initial retrieval order determines the memory-seeding prefix. Retained inclusions in that prefix
enter positive memory, and final Reader exclusions enter negative memory. Initial inclusions re-
moved by the year rule enter neither memory. Every initially screened record is marked as visited,
including records outside the seed prefix.
In an ordinary round, first-pass exclusions are reassessed before their labels update memory. New
final inclusions are retained for output and added to positive memory; final exclusions are added
16

Preprint
to negative memory. The visited set prevents repeated acquisition, and the new-inclusion count
summarizes that round’s observed yield. Negative memory steers ordinary queries away from the
mean representation of excluded records. Positive memory contributes to the query only in recovery.
The controller starts the first ordinary search when unseen records remain. A productive batch per-
mits another ordinary search until the five-round limit. A zero yield in the first ordinary batch stops
collection directly. A later zero can trigger one recovery batch, including at the ordinary-round limit,
whereas a productive final ordinary round stops without recovery. Recovery combines positive and
negative feedback, short-screens the returned batch, adds its inclusions to the output, and terminates
without another query-memory update. Candidate-pool exhaustion also ends collection.
B.6 REPORTSYNTHESIS
Report generation is separated from evidence selection for all compared methods. Each method first
produces a complete selected-ID set, on which all evidence-selection, candidate-recall, and retention
metrics are computed. This set is then frozen before synthesis.
For report evaluation, the frozen selected records are supplied to the common report-generation pro-
cedure together with the review protocol. The report generator can neither add, remove, nor relabel
selected studies, and the generated report is not used to reconstruct the selected-ID set. Conse-
quently, differences in evidence-selection metrics reflect the records selected by each method rather
than whether those records are explicitly mentioned in the generated report.
Each selected abstract is limited to 1,200 characters. Reports follow eight sections: Abstract,
Introduction, Methods, Results, Key Findings, Discussion, Conclusion, and Limitations, and are
instructed to remain under 1,800 words. Appendix F gives a selection-to-report example. Ap-
pendix D.4 examines how removing the 1,200-character synthesis limit affects insight coverage and
direction accuracy.
C EVALUATIONMETRICS
C.1 EVIDENCESELECTION ANDALTERNATIVESCORES
For a review, letGdenote the reference set andLthe deduplicated predicted inclusion list after
record matching. DefineTP =|G∩L|,FP =|L\G|, andFN =|G\L|. Identifiable output
entries are matched to corpus IDs; unmatched entries receive no reference-membership credit and
remain in the precision denominator. We use
P=TP
TP + FP, R=TP
TP + FN, F 1=2TP
2TP + FP + FN.
The released inclusion-metric convention assigns zero when a required denominator is zero (Xie
et al., 2026).
The supplementary scores change the balance between missed evidence and incorrect inclusions:
Fβ=(1 +β2)TP
(1 +β2)TP +β2FN + FP, J=TP
TP + FP + FN.(C.1)
F2gives greater weight to recall,F 0.5gives greater weight to precision, and Jaccard measures over-
lap between the predicted and reference sets. They are computed per review before aggregation.
C.2 RETRIEVAL ANDRETENTION
LetCbe the set of unique records exposed to the workflow andG C=G∩C. Candidate recall
is|G C|/|G|; retention is|G∩L|/|G C|whenever the retrieved reference set is nonempty. These
quantities describe distinct stages: entering the visible candidate pool and surviving selection into
the final evidence set.
The evidence-fate visualization partitions the reference set into retained, retrieved-but-unretained,
and unretrieved records. Their per-review shares are|G∩L|/|G|,|G C\L|/|G|, and|G\C|/|G|,
respectively. This makes post-retrieval omissions visible alongside search misses. The bar segments
17

Preprint
are averaged shares of the reference set; the separate conditional-retention score uses retrieved ref-
erence records as its denominator.
C.3 CANDIDATE-LEVELSCREENINGQUALITY
Candidate-level diagnostics use the final inclusion decision restricted toC. LetFP cbe selected
nonreference records inC,FN c=|G C| −TP, andTN c=|C| − |G C| −FP c. The reported
diagnostics are
BA =1
2TP
TP + FN c+TNc
TNc+ FP c
,
NPV =TNc
TNc+ FN c,Cand.F1 =2TP
2TP + FP c+ FN c.
Balanced accuracy gives equal weight to reference-positive sensitivity and reference-negative speci-
ficity. NPV describes the composition of the rejected candidate set. Candidate F1 measures positive-
class selection within the exposed pool. Final-output F1 additionally accounts for reference evidence
that never entered that pool.
C.4 REPORTEVALUATION
All five report measures are evaluated with the Qwen checkpoint in Appendix B.2, including GPT-
generated reports.
Criteria Consistency. The evaluator extracts inclusion/exclusion criteria verbatim from the
report and compares them withinclusion criteria/exclusion criteria. Ref-
erence criteria are split on semicolons. Matching usessentence-transformers/
paraphrase-multilingual-mpnet-base-v2. For normalized reference and extracted
criterion embeddings, soft recall averages the maximum cosine similarity for each reference cri-
terion; soft precision reverses the two sets. Their harmonic mean gives Inc.C or Exc.C. Matching is
many-to-one rather than a one-to-one assignment.
Conclusion Direction and Findings. The extracted direction must bePositive,Negative, or
Mixed; Dir.A measures exact agreement withEffect Direction. Insights compares extracted
report statements withKey Insights. The rubric assigns 1.0 for complete coverage, 0.8 for most
findings (at least 75%), 0.6 for 50–74%, 0.4 for 25–49%, 0.2 for fewer than 25%, and 0 for no
coverage.
Report Structure. SQ uses a 1–5 rubric: 1 indicates missing sections and disorganization; 2 in-
dicates major omissions despite some sections; 3 indicates the main sections are present; 4 indi-
cates complete, ordered sections describing search, selection, and synthesis; 5 additionally includes
detailed search, eligibility, quality assessment, and PRISMA-style reporting elements. This is an
organization score rather than a clinical-correctness or citation-support assessment.
Reference Construction. MetaSyn uses its released reference fields. CLEF criteria come from the
protocol XML; reference findings come from the review PubMed abstract’smain resultsand
authors conclusions. Eligibility criteria are task inputs; reference directions and findings are
used only for offline assessment. To audit automated report scoring, Appendix D.4 reports blinded
two-expert human grading across 40 paired reports, cross-evaluator scoring with GPT-6.1 across
232 reports, and complementary two-stage CLEF evaluation.
C.5 AGGREGATION
Execution cohorts contain 86 reviews for each MetaSyn backbone and 30 for CLEF. Each metric
is macro-averaged over its valid evaluation records. Metrics with unavailable reference fields are
omitted from that metric’s valid set; an empty extracted criterion/insight list receives zero when the
applicable reference exists and the evaluator defines that case as zero. For valid direction-reference
setV, the accuracy is
Dir.A =100
|V|X
i∈V⊮[bci=ci].(C.2)
18

Preprint
The valid direction-reference counts are 86 for MetaSyn/Qwen, 86 for MetaSyn/GPT, and 30 for
CLEF. Inclusion-criteria consistency uses 84 valid MetaSyn/Qwen references. Other report fields
use their metric-specific valid records. Tables show percentages except SQ, with the best value in
bold and the second distinct value underlined, including ties.
19

Preprint
D EXTENDEDQUANTITATIVERESULTS
The supplementary results cover report quality, alternative evidence-selection scores, and candidate-
level screening, followed by paired confidence intervals, evaluator and full-text audits, and cross-
method cost ledgers.
D.1 COMPLETEREPORTEVALUATION
Table D.1 evaluates generated reports along five complementary dimensions. Inclusion- and
exclusion-criteria consistency measure agreement with the reference protocol, while direction ac-
curacy and insight coverage assess the conclusions and findings reported. Structure quality captures
organization. Together, these measures connect the selected evidence to the resulting synthesis.
Definitions appear in Appendix C.4.
Table D.1:Complete Report-Level Evaluation.
MethodInc.C Exc.C Dir.A Insights SQ
(a) MetaSyn / Qwen3.6-35B-A3B-FP886 reviews
BM25-RAG 57.20 44.21 58.14 30.63 3.6047
Dense-RAG 58.33 44.31 53.4934.653.6860
MA-RAG 55.31 44.13 58.14 34.19 3.6395
GPT-R 51.85 45.95 47.67 19.30 3.4302
OpenDR 53.51 48.52 53.49 34.38 3.8140
ProtoMA 54.71 47.22 46.51 31.09 3.8256
MedSR-Copilot 75.91 73.23 54.65 24.88 3.8372
MedResearch 77.88 78.37 65.12 30.70 3.9070
(b) MetaSyn / GPT-5.6 Sol (xhigh)86 reviews
BM25-RAG 84.2387.6640.70 25.88 3.1728
Dense-RAG 82.96 86.77 45.35 24.71 3.1529
MA-RAG 84.59 86.43 45.35 26.59 3.1585
GPT-R 83.81 86.76 44.19 26.59 3.3012
OpenDR84.6284.56 41.86 21.41 3.0976
ProtoMA 83.47 86.11 43.02 25.48 3.0723
MedSR-Copilot 83.11 86.92 39.53 18.35 3.1294
MedResearch 84.59 87.18 47.67 28.24 3.2000
(c) CLEF / Qwen30 reviews
BM25-RAG 74.12 61.45 46.67 29.33 3.9333
Dense-RAG76.1261.59 46.67 34.00 3.9333
MA-RAG 76.09 63.8933.3339.333.9333
GPT-R 75.00 60.69 50.00 26.003.9667
OpenDR 74.57 59.98 40.00 18.00 3.8667
ProtoMA 69.72 56.87 43.33 30.00 3.9333
MedSR-Copilot 72.67 55.86 53.33 35.33 3.8667
MedResearch 74.81 62.13 56.67 38.67 3.8667
Inc.C, Exc.C, Dir.A, and Insights are percentages; SQ uses a 1–5 scale.Bold/underline : best/second-best per
block, including ties.
Protocol Consistency and Synthesis. On MetaSyn with Qwen, MedResearch leads both criteria-
consistency measures, direction accuracy, and SQ. With GPT, MedResearch has the highest direc-
tion and insight scores and second or joint-second criteria consistency and SQ. On CLEF, it leads
direction accuracy and ranks second in insight coverage and exclusion-criteria consistency. These
columns complement source recovery with evaluation of the generated report.
20

Preprint
D.2 ALTERNATIVEEVIDENCE-SELECTIONSCORES
Table D.2 evaluates the same final selections with recall-weightedF 2, precision-weightedF 0.5, and
Jaccard overlap. This changes the scoring emphasis without changing the selected evidence.
Table D.2:Alternative Evidence-Selection Scores.
MethodF 2 F0.5 Jaccard
(a) MetaSyn / Qwen3.6-35B-A3B-FP8
BM25-RAG 42.81 47.27 31.67
Dense-RAG 49.10 55.60 38.32
MA-RAG 49.60 55.02 38.06
GPT-R 32.08 42.86 25.91
OpenDR 26.59 26.90 17.59
ProtoMA 39.52 47.57 29.85
MedSR-Copilot 34.99 45.85 27.14
MedResearch 70.34 62.96 51.20
(b) MetaSyn / GPT-5.6 Sol (xhigh)
BM25-RAG 49.18 51.14 35.66
Dense-RAG 52.87 53.83 38.70
MA-RAG 54.25 50.94 38.06
GPT-R 52.34 67.06 44.86
OpenDR 38.54 47.56 31.10
ProtoMA 42.20 54.42 34.36
MedSR-Copilot 27.61 39.11 22.00
MedResearch 66.55 69.80 54.58
(c) CLEF / Qwen
BM25-RAG 22.85 37.97 18.17
Dense-RAG 26.39 41.39 20.67
MA-RAG 25.84 41.34 20.34
GPT-R 14.66 27.25 11.54
OpenDR 9.25 14.86 7.17
ProtoMA 12.85 23.44 9.64
MedSR-Copilot 16.88 33.12 13.69
MedResearch 42.74 48.61 30.79
Values are percentages.Bold/underline : best/second-best per block, including ties.
Set-Quality Comparison. MedResearch has the highestF 2,F0.5, and Jaccard in all three blocks,
extending the F1 comparison to both recall-weighted and precision-weighted scoring and set over-
lap. On MetaSyn with GPT, the strongest baseline changes from MA-RAG forF 2to GPT-R forF 0.5
and Jaccard; MedResearch leads all three views.
21

Preprint
D.3 CANDIDATE-LEVELSCREENINGQUALITY
Table D.3 examines selection among the candidates a workflow has actually exposed. It comple-
ments final-set evaluation by focusing on whether retrieved reference evidence is retained.
Table D.3:Balanced Candidate-Level Screening Metrics.
MethodBalanced Acc. NPV Cand.F1
(a) MetaSyn / Qwen3.6-35B-A3B-FP8
BM25-RAG 77.80 97.05 55.69
Dense-RAG 76.78 96.60 58.20
MA-RAG 75.37 95.73 55.56
GPT-R 70.36 81.06 49.01
OpenDR 65.14 83.52 36.12
ProtoMA 73.19 88.91 56.19
MedSR-Copilot 70.15 94.71 45.07
MedResearch 87.89 98.06 67.64
(b) MetaSyn / GPT-5.6 Sol (xhigh)
BM25-RAG 83.57 97.9769.77
Dense-RAG 80.75 97.23 66.55
MA-RAG 80.69 96.62 65.45
GPT-R 80.03 89.45 68.62
OpenDR 70.54 88.13 48.41
ProtoMA 75.25 86.16 59.47
MedSR-Copilot 65.40 94.14 35.63
MedResearch 85.02 97.72 69.82
(c) CLEF / Qwen
BM25-RAG 68.03 88.57 46.36
Dense-RAG 67.44 84.63 45.30
MA-RAG 66.03 82.16 42.90
GPT-R 64.93 75.95 42.67
OpenDR 58.42 74.03 19.00
ProtoMA 67.21 77.92 47.43
MedSR-Copilot 62.43 80.63 34.30
MedResearch 77.14 88.86 58.21
Values are percentages.Bold/underline : best/second-best per block, including ties.
Selection after Exposure. MedResearch leads balanced accuracy and candidate F1 in each block.
It also leads NPV on MetaSyn with Qwen and on CLEF, and ranks second with GPT. The positive-
class and class-balanced views therefore both show strong retention within the exposed pool, com-
plementing the main evidence-fate decomposition of retrieval and selection losses.
22

Preprint
D.4 PAIREDCONFIDENCEINTERVALS, AUDITS,ANDCLEF ENDPOINTS
Paired Evidence-Selection Confidence Intervals. Table D.4 reports review-paired differences
(∆Inc.F1, MedResearch minus baseline) with 95% confidence intervals from 50,000 paired boot-
strap resamples and two-sided Holm–Bonferroni permutationp-values across all 21 baseline com-
parisons in Tables 1–2 (following the valid-record aggregation protocol in Appendix C.5). Every
95% confidence interval lies strictly above zero (Holm-adjustedp≤0.00092).
Table D.4:Paired Evidence-Selection∆Inc.F1 Confidence Intervals. Percentage-point differ-
ences from unrounded per-review scores (MedResearch minus baseline) with 95% paired bootstrap
CIs (50,000 resamples) and row-maximum family-wise Holmp-values across all 21 comparisons.
Baseline MetaSyn / Qwen MetaSyn / GPT CLEF / Qwen Max Holmp
BM25-RAG+22.01 [16.60,27.61] +18.46 [13.29,23.58] +16.35 [12.05,21.01] 4.2×10−5
Dense-RAG+14.43 [9.46,19.55] +15.46 [10.45,20.55] +12.80 [5.84,20.32] 0.00092
MA-RAG+14.58 [9.31,20.10] +16.10 [11.82,20.57] +13.46 [8.41,18.66] 4.2×10−5
GPT-R+29.66 [23.78,35.63] +9.55 [4.32,14.69] +25.51 [20.64,30.66] 0.00084
OpenDR+39.53 [34.08,45.03] +26.00 [19.40,32.78] +32.96 [26.29,39.67] 4.2×10−5
ProtoMA+23.50 [18.89,28.18] +20.70 [15.94,25.52] +28.05 [23.15,33.50] 4.2×10−5
MedSR-Copilot+26.95 [22.09,31.89] +35.68 [30.03,41.39] +22.06 [17.20,26.83] 4.2×10−5
Report-Level Synthesis Ceilings and Cross-Evaluator Audits. Compared with Dense-RAG,
paired conclusion-direction (Dir.A) gains are+11.63percentage points on MetaSyn/Qwen and
+10.00on CLEF/Qwen, with+2.32on MetaSyn/GPT (Table 1(b), where MedResearch leads all
eight methods in both Dir.A at47.67%and Insights at28.24%, as prohibiting invented pooled
statistics under Appendix G.3 causes GPT-5.6 to hedge qualitative multi-study summaries toward
Mixed). On MetaSyn/Qwen, removing the 1,200-character synthesis input limit in Appendix B.6
closes the Insights gap against unclipped Dense-RAG (33.02%vs.32.09%, with Dir.A at63.95%
vs.58.14%; Table D.5), while remaining automated report-score ceilings reflect insight-extraction
compression (Appendix C.4) and prohibiting invented meta-analytic pooling (Appendix G.3).
To audit Qwen report evaluation directly, two blinded medical researchers independently evalu-
ated 40 paired reports (20 reviews comparing MedResearch and Dense-RAG with masked method
identities and randomized A/B order; Table D.5). The two experts reached87.50%(35/40) di-
rection agreement (κ= 0.756) and86.25%(69/80) agreement with Qwen (κ= 0.718, rising to
91.43%,κ= 0.813on the 35 unanimous cases). Experts significantly preferred MedResearch in
overall report quality (3.92vs.3.77,∆ + 0.15 [0.05,0.25], exact two-sided sign-flipp= 0.0164;
11 wins, 5 ties, and 4 losses), noting that retained trials resolved missed counter-evidence, shifting
overstatedPositiveconclusions to calibratedMixedand improving clinical relevance (4.38vs.
4.00,∆ + 0.38 [0.13,0.63],p= 0.0198), clarity and organization (4.05vs.3.83,+0.23), and ref-
erence alignment (3.83vs.3.63,+0.20) while maintaining evidence calibration. A second LLM
judge (GPT-6.1 Sol,xhigh) likewise reached93.75%(κ= 0.862) and100.00%(κ= 1.000)
direction agreement with Qwen on the 32-report cross-judge subset (16 MetaSyn and 16 CLEF re-
ports, respectively), and across all 232 paired reports (86 MetaSyn and 30 CLEF reviews) confirmed
MedResearch’s Dir.A advantage over Dense-RAG (65.12%vs.52.33%,∆ + 12.79 [3.49,22.09]
points on MetaSyn, and+11.76points on CLEF).
23

Preprint
Table D.5:Cross-Evaluator and Unclipped Report Synthesis Audits (MedResearch vs. Dense-
RAG). Blinded two-expert human grading (N= 20reviews, 40 paired reports; 50,000 paired
bootstrap 95% CIs and exact two-sided sign-flipp-values), GPT-6.1 cross-judge Dir.A (N= 86
MetaSyn reviews), and unclipped MetaSyn/Qwen synthesis (N= 86reviews).
Audit Setting MedResearch Dense-RAG Gain (∆)
Blinded 2-Expert Overall Quality
(1–5)3.923.77+0.15 [+0.05,+0.25] (p= 0.0164)
Blinded 2-Expert Clinical Relevance
(1–5)4.384.00+0.38 [+0.13,+0.63] (p= 0.0198)
Cross-Judge GPT-6.1 MetaSyn Dir.A
(%)65.1252.33+12.79 [+3.49,+22.09]
Unclipped MetaSyn/Qwen Dir.A /
Insights (%)63.95 / 33.0258.14 / 32.09+5.81/+ 0.93
Complementary CLEF Endpoints: Abstract-Stage Selection and Full-Text Recall. In two-stage
Cochrane systematic reviews (Kanoulas et al., 2018), abstract-stage screening and final full-text in-
clusion serve distinct, complementary evaluation roles under open-corpus paywalls (Table D.6).
Because all eight workflows observe only titles, abstracts, and metadata,abstract-stage selection
(Table 2; Appendix A.3) provides the information-matched ground truth for whether visible abstract
evidence satisfies protocol criteria and warrants full-text retrieval, without penalizing retention of
candidates whose exclusion reasons reside solely inside paywalled full texts. Conversely, because
any eligible study discarded during abstract screening is irreversibly lost before full-text inspec-
tion, scoring the unchanged selected-ID sets offline against official CLEFcontent-level(final
full-text inclusion) qrels directly measures downstream preservation of finally included Cochrane
studies (following Appendix C.5). Across all eight methods, MedResearch achieves both the high-
est abstract-stage recall and F1 (42.91%and44.05%) and the highest official full-text recall (57.33%
vs.44.45%for Dense-RAG,40.25%for BM25-RAG, and37.61%for MA-RAG).
Table D.6:Complementary Two-Stage CLEF Evaluation. Abstract-stage candidate selection
alongside offline preservation of finally eligible Cochrane studies on officialcontent-level
full-text qrels across the 30 CLEF reviews (%, aggregated per Appendix C.5).
Method Abstract Recall Abstract F1 Full-Text Recall
BM25-RAG 20.72 27.71 40.25
Dense-RAG 24.28 31.25 44.45
MA-RAG 23.97 30.59 37.61
GPT-R 13.05 18.54 17.85
OpenDR 8.42 11.09 13.26
ProtoMA 11.59 16.00 18.98
MedSR-Copilot 14.70 21.99 23.49
MedResearch 42.91 44.05 57.33
D.5 CROSS-METHODCOMPARABILITY ANDINFERENCECOSTLEDGER
Table D.7 compares unique exposed candidate counts, screening and synthesis text limits, per-
review LLM call schedules, and native inference token totals across all compared workflows on
MetaSyn/Qwen and CLEF/Qwen. Fixed-RAG baselines and MedSR-Copilot expose the identical
top-200 pool (200.0on MetaSyn,198.7on CLEF), while general-purpose and medical deep re-
search agents expose32.2–83.2unique candidates through multi-step search. On the identical fixed
200-document pool without iterative search (Fixed 200 + Protocol Reader), MedResearch already
reaches65.07%and43.68%Inc.F1 at10.6M and3.4M Reader tokens. Full MedResearch exposes
213.6and221.7candidates and uses128.3k and135.3k native tokens per review (138.7k and161.0k
including the shared report renderer, comparable to114.6k and111.7k for Dense-RAG), while
consuming3.4×–11×fewer native tokens than OpenDR (51.7M and14.0M) and MedSR-Copilot
(45.0M and43.3M). Within the exposed pool itself, MedResearch also ranks first in candidate-level
F1 across all three settings (67.64%,69.82%, and58.21%, Table D.3).
24

Preprint
Table D.7:Cross-Method Exposure and Native Token Ledger. Candidate exposure, screen-
ing/synthesis character caps, per-review call structure (rds.denotes iterative search rounds prior
to the shared report call), workflow native tokens (excluding the separate shared report renderer
where applicable), and Inc.F1 (%) on MetaSyn/Qwen and CLEF/Qwen.
Workflow Exposed Text Cap Calls / Rev. Native Tok. Inc.F1 (%)
(a) MetaSyn / Qwen3.6-35B-A3B-FP886 reviews
Fixed RAG (BM25 / Dense / MA)200.0≤2k/1.2k8.0 + 1 9.3–9.9M43.44–51.01
Agents (GPT-R / OpenDR / ProtoMA)32.2–62.3Native /1.2k Multi-step up to51.7M25.91–41.95
MedSR-Copilot (adapted)200.0Title+Abs /1.2k Multi-stage45.0M38.50
Fixed 200 + Protocol Reader200.0 500→2k/1.2k15.6 + 1 10.6M65.07
MedResearch (Full)213.6 500→2k/1.2k15.6 + 1–2rds.+ 1 11.0M65.45
(b) CLEF / Qwen30 reviews
Fixed RAG (BM25 / Dense / MA)198.7≤2k/1.2k8.0 + 1 2.5–3.0M27.71–31.25
Agents (GPT-R / OpenDR / ProtoMA)36.3–83.2Native /1.2k Multi-step up to14.0M11.09–18.54
MedSR-Copilot (adapted)198.7Title+Abs /1.2k Multi-stage43.3M21.99
Fixed 200 + Protocol Reader198.7 500→2k/1.2k14.6 + 1 3.4M43.68
MedResearch (Full)221.7 500→2k/1.2k14.6 + 1–2rds.+ 1 4.1M44.05
E COMPONENTABLATIONS ANDSENSITIVITY
E.1 COMPLETECOMPONENTMATRIX
Table E.1 reports all eight combinations of exclusion reassessment (A), Eligibility Memory (B),
and Search Controller (C). The main figure presents the three removals from the full system; the
complete matrix also shows the base and individual additions.
Component Switches. With A off, the 500-character initial screening is retained and no second
assessment is made. With A on, first-pass exclusions are reassessed, including when the additional-
text field is empty; recovery remains short-only. With B off, ordinary and recovery queries both
useq 0, while visited-record exclusion, output accumulation, yield tracking, and recovery eligibility
bookkeeping remain active. With B on, ordinary queries use negative memory and recovery uses
both positive and negative memory. Initial query memory is seeded only from the first 40 ranked
candidates, followed by final ordinary-round judgments. With C off, zero yield does not stop col-
lection: execution proceeds for at most five ordinary batches, or until the pool is exhausted, without
recovery. With C on, zero yield ends ordinary search; recovery is permitted only after the second
or a later ordinary batch and when a valid positive-memory record exists. Recovery is a single
short-screened batch with no memory write-back.
These switches define the component configurations used in the ablation.
Table E.1:Complete Component Ablations. Evidence-selection F1 (%).
Components F1 (%)
ConfigurationA B C MetaSyn CLEF
Base — — — 55.10 34.93
A only✓— — 59.51 38.23
B only —✓— 56.10 35.87
C only — —✓55.19 37.40
A + B✓ ✓— 63.54 42.83
A + C✓—✓62.40 41.50
B + C —✓ ✓60.49 38.92
Full (A+B+C) ✓ ✓ ✓ 65.45 44.05
Component Combinations. In the ablation matrix, reassessment is the largest standalone addition,
while memory has a larger gain when combined with reassessment than when added alone. The
full configuration has the highest F1 in both columns, and each single-component removal lowers it.
25

Preprint
These comparisons distinguish a component’s standalone contribution from its contribution along-
side reassessment, query feedback, and action selection. Specifically, Eligibility Memory (B) adds
only+1.00and+0.94F1 points without reassessment (B onlyvs.Base) because unverified exclu-
sions inject false negatives into negative feedback, whereas coupling memory with reassessment
(Fullvs.A + C) adds+3.05and+2.55F1 points (∼3×larger). Together, Eligibility Memory and
the Search Controller improve F1 by+5.94and+5.82points over unsteered five-round search (Full
65.45%and44.05%vs.A only59.51%and38.23%).
E.2 FEEDBACK-WEIGHTSENSITIVITY
Table E.2 provides the raw F1 values for the five feedback weights. The compact main-text plot
expresses the same values relative toλ= 0.
Table E.2:Sensitivity to the Feedback Weight. Evidence-selection F1 (%) with Qwen.
λMetaSyn CLEF
0 62.40 41.50
0.25 64.29 43.43
0.5 (default) 65.45 44.05
0.75 65.13 43.58
1 64.41 42.32
Atλ= 0, screening judgments do not alter query direction. The default0.5is best and0.75is
second in both datasets. The decline at weight 1 is consistent with overly strong feedback: negative
memory can suppress useful candidates that share semantic features with excluded records. The
tested values favor moderate correction of the protocol-derived query.
E.3 CONTROLLEDREASSESSMENTATTRIBUTION ANDFIXED-RETRIEVALBASELINE
To separate focused exclusion verification from abstract context length and inference budget,
Table E.3 evaluates controlled screening variants on the identical frozen initial candidate pool
(200.0candidates on MetaSyn and198.7on CLEF, subsequent search disabled). Decomposing
selective reassessment’s gain over single-pass 500-character screening (+13.99and+8.25recall
points;+3.99and+4.59F1 points), revisiting first-pass exclusions on the unchanged 500 charac-
ters (2-pass500→500) accounts for54%–58%of the recall improvement (+7.58 [5.23,10.17]
and+4.77 [2.19,8.38]points,p <0.01) and significantly raises F1 (+2.09 [0.02,4.23]and
+3.13 [1.18,5.92],p <0.05) by overturning conservative 25-record batch exclusions; even on
2,000-character inputs, a second pass adds+7.11and+4.15recall points (+1.42 [0.13,2.87]CLEF
F1,p <0.05). Adding characters 500–2,000 during reassessment contributes the remaining42%–
46%of the recall gain (+6.42 [3.72,9.42]and+3.48 [1.57,5.68]points,p <0.01).
Capping our Protocol Reader per review strictly at or below single-pass 2,000-character token us-
age (85.7k and80.9k tokens,12.0and11.2calls;0/116overruns) already increases recall by
+6.90 [3.20,10.99]and+2.20points over single-pass 2,000-character screening (73.95%recall
and64.87%F1 on MetaSyn), while full selective reassessment secures remaining CLEF tail posi-
tives, saves29.5%and24.2%Reader tokens relative to2,000→2,000reassessment, and outper-
forms equal-budget 500-character majority voting by+4.97 [1.74,8.26]and+6.68 [3.38,10.85]F1
points. Beyond this fixed-retrieval reader (65.07%and43.68%F1), coupling Eligibility Memory
and the Search Controller (Full:65.45%and44.05%F1) adds statistically significant tail recall
(+0.80 [0.17,1.76]and+0.61 [0.27,1.00]points, reaching75.77%and42.91%) while avoiding the
precision loss of unsteered five-round search (A onlyin Table E.1:59.51%and38.23%F1).
26

Preprint
Table E.3:Controlled Protocol Reader Attribution on Frozen Initial Pools. Qwen screening
variants with subsequent search disabled (86 MetaSyn and 30 CLEF reviews).
MetaSyn (86 reviews) CLEF (30 reviews)
Screening Variant Rec. F1 Tok. / Calls Rec. F1 Tok. / Calls
1-pass 500 chars 60.98 61.0839.5k/8.034.05 39.0947.9k/8.0
(a) 1-pass 2,000 chars 67.05 63.51 93.0k/8.037.79 42.75 85.8k/8.0
(b) 2-pass500→500chars 68.56 63.1672.3k/15.638.82 42.2285.4k/14.6
Equal-budget 500-char voting 58.76 60.09120.1k/25.731.14 37.00110.9k/18.6
Selective500→2,000(Ours) 74.97 65.07123.0k/15.642.30 43.68113.7k/14.6
E.4 SEARCHCONTROLLERTRAJECTORY ANDSTOPPINGANALYSIS
Table E.4 isolates early stopping and one-shot recovery along the five-round search trajectory. Early
stopping reduces ordinary search from5.0rounds to1.2–2.0rounds on average, saving10.8%and
13.1%Reader tokens relative to unstopped five-round search while improving precision by+1.29
and+0.55points and retaining98.8%and97.3%of five-round recall. One-shot recovery adds fewer
than 300 Reader tokens per review (+296on MetaSyn,+258on CLEF) and lifts MetaSyn F1 from
65.25%to65.45%(+0.20 [0.01,0.47],p <0.05;44.05%on CLEF).
First-batch zero yield (Y 1= 0) stops74/86(86.0%) MetaSyn and18/30(60.0%) CLEF runs
once top-200 screening captures surface-matched positives. Continuing search through round 5
after zero-yield stopping retrieves zero additional reference studies in79.1%(68/86) of MetaSyn
reviews (0.38retrieved gold records and0.21retained true positives per review across all 86 re-
views); residual positives on broader CLEF diagnostic topics reflect isolated zero-yield rank gaps or
lexically divergent deeper-rank studies where unstopped continuation lowers precision.
Table E.4:Search Controller Trajectory Breakdown. Per-review precision, recall (%), and Reader
tokens on MetaSyn (86 reviews) and CLEF (30 reviews).
MetaSyn (86 reviews) CLEF (30 reviews)
Search Policy Precision Recall Tokens Precision Recall Tokens
Unstopped 5-round search 61.1676.38143.5k 57.7244.04155.3k
Early stopping only 62.45 75.44128.0k58.2742.85135.0k
Early stop + Recovery (Full) 62.5375.77 128.3k 58.26 42.91 135.3k
F QUALITATIVESCREEN-TO-STEEREXAMPLE
Figure 5 follows CLEF reviewCD010680on ankle-brachial index (ABI) and record16950430.
The protocol requires duplex ultrasonography or angiography as the reference standard. Initial
screening returns EXCLUDE; additional abstract text reports confirmation by arterial duplex ultra-
sonography, and reassessment returns INCLUDE.
The reassessed record is retained and contributes to the final evidence set. The resulting report
reflects the selected studies and illustrates the end-to-end trajectory from evidence reassessment to
synthesis.
In CLEF reviewCD010680,included count = 24denotes 24retained abstract-stage can-
didate recordswarranting full-text assessment rather than final full-text inclusions after paywalled
review. For instance, record16950430(Schr ¨oder et al., 2006) satisfies the abstract-level selection
criteria via arterial duplex ultrasonography confirmation, whereas the published Cochrane review
excluded its full text because target-subgroup outcomes could not be isolated. Because primary
full texts are paywalled across all eight compared workflows, synthesizing retained abstract-stage
candidates under explicit selection and quality-assessment limitation statements (Appendix G.4,
which prohibits inventing PRISMA full-text counts or pooled statistics) supports scoping prior
to full-text retrieval, complementing MedResearch’s highest recall (57.33%) on official CLEF
content-levelfull-text inclusion labels (Table D.6).
27

Preprint
G READER ANDREPORTTEMPLATES
Common report input.The following report templates are applied after evidence selection to
all compared methods. For each method, the input consists of its complete frozen selected-ID set
and the corresponding study records. The report generator does not perform additional evidence
selection, and its output is not used to define or recover the selected-ID set.
G.1 P1: INITIALSCREENING
Screen each candidate against the systematic-review protocol.
Return exactly one include or exclude decision for every candidate index.
Use only the title and abstract shown; do not infer hidden fields or
labels.,→
{protocol}
Candidates:
Candidate index: {index}
Corpus ID: {corpus_id}
Title: {title}
Publication year: {year}
Abstract: {initial_abstract_context}
G.2 P2: EXCLUSIONREASSESSMENT
Make one final binary eligibility decision for every candidate.
Apply the protocol literally and use only the visible base and additional
evidence.,→
Return include only when the visible evidence supports eligibility; do
not invent missing facts.,→
{protocol}
Candidates:
Candidate index: {index}
Title: {title}
Publication year: {year}
Base evidence: {base_evidence}
Additional evidence: {additional_evidence}
28

Preprint
G.3 P3: METASYNCOMMONREPORT
Write a concise systematic-review report using only the protocol and included study records
below. The evidence selection is frozen by the caller: do not add, remove, or relabel stud-
ies. Use exactly these top-level headings in this order: Abstract, Introduction, Methods,
Results, Key Findings, Discussion, Conclusion, Limitations. Under Methods, explicitly
cover the review question, date-bounded search, verbatim inclusion and exclusion criteria,
study selection counts, data extraction, quality-assessment limitations, and qualitative evi-
dence synthesis. Do not invent databases, PRISMA counts, risk-of-bias assessments, effect
sizes, or statistics. Keep the report under 1,800 words. Mention at most 12 representative
provided corpus IDs, and never invent IDs or extrapolate ID ranges. State conclusion di-
rection explicitly as exactly one of Positive, Negative, or Mixed. For studies without an
available abstract, do not infer study findings.
PROTOCOL
{protocol}
FROZEN COUNTS
retrieved_count: {retrieved_count}
included_count: {included_count}
INCLUDED STUDIES
{included_studies}
G.4 P4: CLEF COMMONREPORT
Write a concise systematic-review report using only the protocol and included study records
below. The evidence selection is frozen by the caller: do not add, remove, or relabel studies.
Use exactly these top-level headings in this order: Abstract, Introduction, Methods, Re-
sults, Key Findings, Discussion, Conclusion, Limitations. Under Methods, explicitly cover
the review question, verbatim selection criteria, study selection counts, data extraction,
quality-assessment limitations, and qualitative evidence synthesis. Do not invent databases,
PRISMA counts, risk-of-bias assessments, effect sizes, or statistics. Keep the report under
1,800 words. Mention at most 12 representative provided candidate IDs, and never invent
IDs. State conclusion direction explicitly as exactly one of Positive, Negative, or Mixed.
For studies without an available abstract, do not infer study findings.
PROTOCOL
review_title: {review_title}
background: {background}
objectives: {objectives}
selection_criteria: {selection_criteria}
FROZEN COUNTS
included_count: {included_count}
INCLUDED STUDIES
{included_studies}
29