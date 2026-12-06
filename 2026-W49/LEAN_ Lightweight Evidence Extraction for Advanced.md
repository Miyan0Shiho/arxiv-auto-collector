# LEAN: Lightweight Evidence Extraction for Advanced Context Compression through Goal-aligned Training

**Authors**: Seungyoon Lee, Seongtae Hong, Sungbin Han, Jungseob Lee, Chanjun Park, Heuiseok Lim

**Published**: 2026-12-02 11:51:15

**PDF URL**: [https://arxiv.org/pdf/2612.03679v1](https://arxiv.org/pdf/2612.03679v1)

## Abstract
Effective context compression for Retrieval-Augmented Generation (RAG) requires a careful balance among three competing objectives: preserving evidence for accurate answer generation, achieving substantial context reduction, and minimizing latency introduced by the compression process. However, existing approaches struggle to harmonize these aspects, relying either on heuristic supervision or on large language models (LLMs), which fail to serve sufficient compression and incur considerable latency overhead. In this paper, we introduce LEAN, a lightweight, goal-aligned context compression framework that optimizes this triad of objectives through a tailored reward design and document-level inference. LEAN undergoes supervised warm-up to establish an evidence-aware policy and achieves a favorable balance through goal-aligned reinforcement learning, which employs answer quality and compression rate as a unified feedback signal. Empirical evaluations across various setups show that LEAN consistently achieves competitive RAG performance with high compression rates and extremely low compression latency compared to major baselines. Notably, these benefits become more evident as retrieval depth increases, as it discards a large portion of irrelevant content while maintaining essential cues. Furthermore, evidence-level analyses demonstrate LEAN's capacity to discriminate between supporting evidence and misleading distractors in noise-intensive environments. Our code and model are available at https://github.com/dltmddbs100/LEAN.

## Full Text


<!-- PDF content starts -->

LEAN: Lightweight Evidence Extraction for
Advanced Context Compression through Goal-aligned Training
Seungyoon Lee1, Seongtae Hong1, Sungbin Han1, Jungseob Lee1,
Chanjun Park2,∗, Heuiseok Lim1,∗
1Department of Computer Science and Engineering, Korea University
2Soongsil University
{dltmddbs100, ghdchlwls123, sungbinhan9039, omanma1928, limhseok}@korea.ac.kr, chanjun.park@ssu.ac.kr
Abstract
EffectivecontextcompressionforRetrieval-AugmentedGen-
eration (RAG) requires a careful balance among three com-
peting objectives: preserving evidence for accurate answer
generation,achievingsubstantialcontextreduction,andmini-
mizinglatencyintroducedbythecompressionprocess.How-
ever,existingapproachesstruggletoharmonizetheseaspects,
relying either on heuristic supervision or on large language
models (LLMs), which fail to serve sufficient compression
and incur considerable latency overhead. In this paper, we
introduce LEAN, a lightweight, goal-aligned context com-
pression framework that optimizes this triad of objectives
through a tailored reward design and document-level in-
ference. LEAN undergoes supervised warm-up to establish
an evidence-aware policy and achieves a favorable balance
through goal-aligned reinforcement learning, which employs
answer quality and compression rate as a unified feedback
signal. Empirical evaluations across various setups show that
LEAN consistently achieves competitive RAG performance
with high compression rates and extremely low compression
latency compared to major baselines. Notably, these bene-
fits become more evident as retrieval depth increases, as it
discards a large portion of irrelevant content while main-
taining essential cues. Furthermore, evidence-level analy-
ses demonstrate LEAN’s capacity to discriminate between
supporting evidence and misleading distractors in noise-
intensive environments. Our code and model are available
at https://github.com/dltmddbs100/LEAN.
1 Introduction
Retrieval-augmented generation (RAG) has emerged as a
powerful paradigm for enhancing the capabilities of large
language models (LLMs) by incorporating external knowl-
edge(Lewisetal.2020;Rametal.2023;Gaoetal.2023;Fan
et al. 2024). By grounding generation in retrieved contexts,
RAG mitigates the limitations that arise when models rely
solelyontheirinternalparameters.However,asthequestion
becomesmorecomplex,retrievingalargersetofdocuments
toensurethecoverageoftherelevantinformationintroduces
substantialinferenceoverhead.Moreover,LLMsoftenstrug-
gletoeffectivelyleveragelongcontexts;astheinputcontext
∗Corresponding authors.
Copyright©2027, Association for the Advancement of Artificial
Intelligence (www.aaai.org). All rights reserved.grows,keyinformationinthemiddlemaybeoverlooked(Shi
et al. 2023; Liu et al. 2024).
Toalleviatetheselimitations,contextcompressionoffersa
promisingsolutionbycompressingretrieveddocumentsinto
shorter contexts before passing them to the reader LLM (Li
et al. 2023; Verma 2024; Wu et al. 2025; Guo, Zhang, and
Ren2025).ForcontextcompressiontobeeffectiveinRAG,
it should preserve sufficient evidence supporting the answer
while removing unnecessary information. These objectives
are inherently intertwined: retaining more context increases
the likelihood of covering relevant evidence, whereas ag-
gressive compression reduces the computational cost of the
reader but also increases the risk of discarding necessary
cues. Furthermore, compression latency constitutes another
important dimension. Since a large number of documents
can be retrieved, the compressor should be able to process
thematlowlatency.Therefore,aneffectivecompressormust
reconcilethesethreedimensions:distinguishingrelevantevi-
dencefromnoisycontext,achievingahighcompressionrate,
and operating efficiently (Do et al. 2026).
However,duetorelianceonheuristicsupervision,suchas
semanticrelevance,tokenimportance,orsentence-levelevi-
dencelabels,existingapproachesretainexcessivecontentto
avoidlosingevidence,therebyfailingtonavigatethetrade-off
between accuracy and efficiency (Jiang et al. 2024; Hwang
et al. 2025). Moreover, some compressors employ LLMs
with billions of parameters or repeatedly process individ-
ual segments of the retrieved context (Chevalier et al. 2023;
Yoon et al. 2024; Li et al. 2024). This can induce substan-
tial inference latency and offset the computational savings
obtained by compressing the reader input. These limitations
become particularly pronounced in multi-hop question an-
swering (QA), where evidence distributed across multiple
documents must be jointly aggregated.
In this paper, we propose LEAN, a lightweight encoder-
basedcompressionframeworkusingreinforcementlearning.
LEAN directly optimizes the quality–compression trade-off
whileachievingextremelylowcompressionlatencythrough
alightweightencoderarchitecture.Tobespecific,weformu-
latecompressionasaquery-awaresentence-selectionpolicy
and warm up the compressor with evidence-level supervi-
sion to establish a reliable initial selection policy. Then, we
optimize the compressor using a reward that combines the
answer quality of the reader LLM with an explicit compres-
arXiv:2612.03679v1  [cs.CL]  2 Dec 2026

sion penalty. This objective enables the compressor to learn
which information can be removed while maintaining suf-
ficient evidence for accurate generation, rather than relying
exclusivelyonproxynotionsofrelevance.Inaddition,LEAN
simultaneously predicts decisions for multiple sentences in
asinglepassovereachdocument,unlikemostextractiveap-
proaches.Thisdesignreducesthenumberofencodingpasses
andfurtheramplifiesthelatencybenefitsobtainedfromusing
a lightweight model.
Ourexperimentsacrossfiveopen-domainQAbenchmarks
andvaryingretrievaldepthsshowthatLEANconsistentlyde-
livers competitive RAG performance while achieving high
compressionratesatmarkedlylowerlatency.Asthenumber
of retrieved documents increases, LEAN removes a larger
proportionofirrelevantcontextwhilemaintainingaccuracy,
demonstratingitsscalabilitytolargerretrievalsets.Through
anadditionalevidence-levelanalysis,wefurtherdemonstrate
that LEAN selectively preserves vital information while fil-
tering misleading distractors, rather than achieving a high
compression rate through indiscriminate deletion. Our con-
tributions are summarized as follows:
•We propose LEAN, a lightweight compressor that di-
rectlyincorporatesgoal-alignedfeedbacksignalsintothe
learning objective
•WeintroduceanRLframeworkforencoder-basedextrac-
tion that perturbs the encoder’s logits via temperature-
scaled sampling to create a stochastic action space.
•Through systematic experiments across multiple bench-
marks,readerscales,andretrievaldepths,wedemonstrate
that LEAN achieves a sufficient compression rate while
preserving valid evidence, yielding a favorable trade-off
among core dimensions of effectiveness.
2 Related Work
Context compression has become a practical strategy for
improving RAG pipelines by reducing the reader LLM’s
input length and lowering inference cost (Li et al. 2023;
Chevalier et al. 2023; Verma 2024; Wu et al. 2025; Guo,
Zhang, and Ren 2025). Early approaches include soft com-
pression that encodes input contexts into dense representa-
tions,buttheirlimitedinterpretabilityandrelianceonreader-
side architectural modifications hinder transfer across RAG
pipelines(Mu,Li,andGoodman2023;Chevalieretal.2023;
Chengetal.2024).Recentwork,therefore,favorshardcom-
pression, which shortens retrieved contexts by either selec-
tively retaining textual units or reconstructing them into a
more compact form. These approaches are broadly divided
into abstractive and extractive methods.
Abstractive methods employ generative models to sum-
marize or restructure retrieved documents into a concise
form (Xu, Shi, and Choi 2023; Wang et al. 2023; Yoon
et al. 2024; Li et al. 2024; Cui et al. 2025). RECOMP-
Abs (Xu, Shi, and Choi 2023) trains a T5 model to generate
query-conditioned summaries. CompAct (Yoon et al. 2024)
insteademploysaninstruction-tunedLLMtoiterativelycom-
pressdocumentsegmentsusingself-evaluationtodetermine
whethertoprocessadditionalinformation.However,abstrac-
tiveapproachesincurinevitablecomputationaloverheadandrequiremulti-stageprocessingastheyprocessalldocuments
in single context window. Also, compressors may introduce
parametric knowledge, weakening the reader’s grounding in
the retrieved documents.
Instead, extractive methods avoid these risks by retaining
important parts of the original documents, thereby preserv-
ing the provenance and factual content of the retrieved evi-
dence(Lietal.2023;Jiangetal.2024;Panetal.2024;Hwang
et al. 2025; Chirkova et al. 2025). They differ in whether
they estimate importance using unsupervised signals, such
asembeddingsimilarityandperplexity,orsupervisedsignals
from relevance labels. LongLLMLingua (Jiang et al. 2024)
performstoken-levelcompressionusingquestion-awareper-
plexityandtoken-importanceestimates.EXIT(Hwangetal.
2025) formulates compression as sentence-level decisions
and trains a generative compressor using evidence supervi-
sion.Provence(Chirkovaetal.2025)fine-tunesarerankerto
perform sentence-level pruning based on token importance.
However, due to the absence of ground-truth compression
labels, most methods rely on heuristic proxies and often fall
short of achieving sufficient compression. In other words,
optimizing these local signals does not necessarily produce
adesirablebalancebetweenaccuracyandcompressionrate.
In contrast, LEAN formulates extraction as a stochas-
tic compression policy, which directly evaluates compres-
siondecisionsthroughdownstreamanswerqualityandcom-
pressed output. We jointly account for correctness and re-
tainedcontextlength,enablingthecompressortolearnwhat
can be safely removed among evidence candidates.
3 Methodology
3.1 Task Formulation
Given an input questionq, a target outputy, and a set ofk
retrieved documentsD={d 1, d2, . . . , d k}, our objective is
to compressDwith respect toqinto a compressed context
cthat preserves the necessary evidence while minimizing
the length ofc. Thencis concatenated withqand passed
to a reader LLM, which generates the final answer forq.
The process involves two key components: a compressor
πθ(q, D) =cand a reader LLMR(q, c) = ˆy. Note that we
focus exclusively on training the compressor.
3.2 Training Framework
Our framework follows a two-stage training procedure: (1)
Warm-up Supervised Fine-Tuning to initialize an evidence-
aware policy, and (2) Goal-aligned Reinforcement Learning
to optimize answer quality and compression rate.
Warm-up Supervised Fine-TuningDirectly applying re-
inforcementlearningtothelightweightencodercanresultin
unstable optimization and degenerate selection policies due
tothecold-startproblem.Toprovideareliablepolicyforthe
subsequent stage, we initialize LEAN with supervised fine-
tuning,whichencouragesthecompressortoidentifyrelevant
evidence in the retrieved contexts.
To be specific, we formulate context compression as
sentence-levelclassificationwithineachretrieveddocument.
For each retrieved documentd i∈D, we split it into a se-
quence of sentencesd i={s i1, si2, . . . , s ini}and jointly

encode the question and all sentences as a single sequence:
[CLS],q, [SEP],s i1, [SEP], ...,s ini, [SEP].Thisjointly
contextualizeseverytokenwithrespecttothequestionwhile
requiring only a single encoder pass per document.
To aggregate these token representations into sentence-
levelrepresentations,weemployamulti-headattentionpool-
ingmodule.LetHdenotetheencoderhiddendimensionand
Mthe number of pooling heads. Each token hidden state is
split intoMcontiguous slices, allowing each head to oper-
ateonanH/M-dimensionalportionofthehiddenstate.For
headm,h(m)
tdenotes the corresponding slice for tokent,
andv mis a learned head-specific query vector. The head
computes the token saliency scoree(m)
tas
e(m)
t=v⊤
mh(m)
tp
H/M(1)
By normalizing these scores over the tokens within each
sentences ijand using them to compute a weighted average
ofthecorrespondingtokenslices,thecompressordetermines
the relative contribution of each token with respect to the
query.Thisenablesthecompressortoemphasizetoken-level
evidenceandconstructafine-grainedsentencerepresentation
rather than uniformly averaging all tokens.
Then, the resulting head outputs from all heads are con-
catenated and transformed by an output projection to obtain
therepresentationz ijofsij.Thisintegrationcombinescom-
plementary token-level signals captured by different heads
into a unified sentence representation. Finally, a linear clas-
sifier mapsz ijto the sentence keep probability:
pij=πθ(keep|q, d i, sij) =σ(Linear(z ij))∈[0,1](2)
whereσdenotethesigmoidfunction.Thesupervisionsignal
isderivedfromatrainingdatasetwithsentence-levelannota-
tions.Weassigng ij= 1tosupportingsentencesandg ij= 0
otherwise, and optimize the weighted binary cross-entropy
loss:
LSFT=−E sij∈di[w1gijlogp ij+w 0(1−g ij) log(1−p ij)]
(3)
wherew 0andw 1are inverse-frequency weights determined
bythesentence-labeldistributioninthetrainingset.Weapply
this objective across the retrieved documents to train the
compressor. Further details of warm-up stage are provided
in Appendix A.
Goal-alignedReinforcementLearningWhilethewarm-
upstageestablishesareliableinitialpolicy,thereinforcement
learning stage aims to achieve more selective pruning by re-
moving additional context without compromising evidence
preservation. The selected sentences from all retrieved doc-
uments are concatenated and passed to the frozen reader
LLM. Then, rewards computed from the compressor deci-
sions and reader outputs provide goal-aligned feedback on
answer quality and compression rate.
To this end, we employ REINFORCE Leave-One-
Out (RLOO) algorithm (Ahmadian et al. 2024). RLOO is
a critic-free policy optimization method that estimates the
baseline from multiple sampled outputs for the same input,
avoiding the need to train a separate value model.Foreachinputx= (q, D, y),wesampleGselectionmasks
a(i)∼π θ(· |x), obtain reader answersˆy(i)from the re-
sultingcompressedcontexts,andcomputerewardsr(i).The
advantageestimateA(i)forthei-throlloutisthencomputed
by subtracting the average reward of the remaining rollouts
in the same group fromr(i):
A(i)=r(i)−1
G−1X
i′̸=ir(i′).(4)
We optimize the compressor with the following objective:
J(θ) =Ex,{a(i)}G
i=1"
1
GGX
i=1A(i)
|S(D)|logπ θ(a(i)|x)#
(5)
whereS(D) ={s ij|di∈D,1≤j≤n i}denotes all
sentences inD.
Reward FunctionThe reward function is designed to re-
flect the goal of effective compression. The reward consists
of an answer-quality term and a compression penalty.
•Exact Match (EM).We employ exact match as a binary
correctness reward betweenˆyandy:
rEM=I(ˆy=y) =1ifˆy=y,
0otherwise.(6)
•F1-score (F1).We also use token-level F1 to prevent the
modelfromrelyingsolelyonthesparsebinaryEMsignal:
rF1=2·Precision(ˆy, y)·Recall(ˆy, y)
Precision(ˆy, y) + Recall(ˆy, y)∈[0,1],(7)
wherePrecision(ˆy, y)andRecall(ˆy, y)denote token-
level precision and recall after normalization.
•CompressionPenalty(CP).Weintroduceacompression
penaltytofavormorecompactcontextsbypenalizingthe
proportion of sentences the compressor retains. Given a
sentence-selection maskaover the retrieved document
setD, we define the compression penalty as:
rCP=r2
F1·P
sij∈S(D)I(aij= keep)
|S(D)|,(8)
Importantly, we weight the retained sentence ratio by
r2
F1, making the penalty adaptive to answer quality. A
fixedcompressionpenaltycandominatetherewardwhen
answer quality is low, encouraging premature pruning
of necessary evidence. Our adaptive design weakens
compression pressure when evidence is insufficient and
strengthens it as the reader approaches the gold answer.
The final reward for each rollout is defined as a linear com-
bination of these terms:
r=r EM+rF1−rCP (9)
4 Experimental Setup
4.1 Datasets
Warm-up PhaseWe construct the supervised warm-up
dataset from HotpotQA (Yang et al. 2018) training set, a

multi-hopquestionansweringbenchmarkcontaining90,447
samples. Each sample consists of two gold documents that
containthesupportingfacts,alongwitheightdistractordoc-
uments. Since supporting sentences are sparse compared to
non-evidence sentences, we retain all positive documents
andrandomlydownsamplenegativedocumentstomatchthe
number of positives.
Although HotpotQA is well-suited for training multi-hop
evidence identification, its supporting fact annotations may
not fully capture the evidence patterns required for simpler
single-hopquestions.Toexposethecompressortosuchcases
during warm-up, we further apply answer-span augmenta-
tion. Specifically, we relabel a subset of sentences as keep
labels when they literally contain the ground-truth span in a
gold document, and no annotated positive sentence already
covers that answer span. This augmentation helps the com-
pressorrecognizesentencesthatdirectlycontainanswers,as
well as annotated multi-hop supporting facts.
RL PhaseUnlike the warm-up stage, which relies on
sentence-level gold annotations, the RL stage is performed
onarealisticretrieveddistributionanddoesnotrequiregold
sentencelabels.WeconstructtheRLtrainingsetfromamix-
tureofHotpotQAandDPR(Karpukhinetal.2020)training
split of Natural Questions (Kwiatkowski et al. 2019). For
each query, we retrieve the top-5 documents and train the
compressor under our reward design. To prevent the reader
LLM’s parametric knowledge from obscuring the effect of
compression decisions, we exclude a subset that the reader
can answer correctly without any retrieved documents. This
retains queries whose answers depend on the retrieved doc-
uments and therefore provide meaningful learning signals
forcompression.Afterfiltering,theRLtrainingsetcontains
70,601 HotpotQA and 47,552 Natural Questions queries.
Dataset statistics and details are provided in Appendix B.
4.2 Models
Our system consists of three main components: a retriever,
a compressor, and a reader LLM. Following previous stud-
ies (Hwang et al. 2025; Xu, Shi, and Choi 2023), we use
Contriever-MSMARCO (Izacard et al. 2021) to retrieve
top-kdocuments from the December 2018 Wikipedia cor-
pus (Karpukhin et al. 2020) during the overall pipeline.
LEAN is initialized from ModernBERT-base (Warner et al.
2025),alightweightencodermodel.ForthereaderLLM,we
evaluatetwoscales ofinstruction-tunedmodels:Llama-3.1-
8B-InstructandLlama-3.3-70B-Instruct(Dubeyetal.2024).
4.3 Training Setup
We conduct all training on four NVIDIA A100 GPUs. Both
stages use an AdamW optimizer and bf16 precision. For
warm-up supervised training, we train for one epoch with a
learningrateof2×10−5withlabelsmoothing0.1,aglobal
batchsizeof512andamaximumsequencelengthof512.For
reinforcement learning, we train for 10k steps with learning
rate of5×10−6using RLOO withG= 8rollouts per
group, top-5 retrieved passages, and Llama-3.1-8B-Instruct
as the frozen reader. We use a rollout temperature ofτ=
3to mitigate deterministic selection and maintain rolloutdiversity during training and greedy selection at inference.
FurtherimplementationdetailsareprovidedinAppendixA.
4.4 Evaluation
BenchmarksOur evaluation includes both single-hop
and multi-hop open-domain QA benchmarks: Natural
Questions (NQ) (Kwiatkowski et al. 2019) and Triv-
iaQA (TQA) (Joshi et al. 2017) for single-hop QA,
and HotpotQA (HQA) (Yang et al. 2018), 2WikiMulti-
hopQA (2Wiki) (Ho et al. 2020), and MuSiQue (Trivedi
et al. 2022) for multi-hop QA. We use the test set for TQA
and development sets for all other datasets.
Beyond downstream QA performance, we also conduct
an evidence-level analysis on QuoteSum (Schuster et al.
2024), a semi-extractive QA dataset with human-annotated
evidence spans required to answer each question. We use
QuoteSum to examine whether the compressor can retain
answer-supporting segments while avoiding noise cues that
may mislead the reader LLM. To avoid overlap with the
NQ dev-set, we use the PAQ subset. The full explanation of
QuoteSum and evaluation is provided in Appendix C.
MetricsFor each QA benchmark, we report four metrics
covering the key desiderata of effective compression. We
measureanswerqualityusingExactMatch(EM)andtoken-
level F1 of the reader LLM’s answer generated from the
compressed context. These metrics assess whether the com-
pressedcontextpreservessufficientevidenceforthereaderto
generate the correct answer. For compression efficiency, we
useCompressionRate(CR),definedasthereductionininput
tokencount,andforlatency,wemeasurethewall-clocktime
required by the compressor per query. For faithful compari-
son, CR is computed using the reader LLM’s tokenizer, re-
flectingtheactualnumberoftokensconsumedbythereader.
All compressors are evaluated on the same hardware using
the same batch size whenever batching is supported.
4.5 Baselines
We compare LEAN against the following context compres-
sion methods.1) Rawserves as the uncompressed baseline
bydirectlyfeedingthetop-kretrievedpassagestothereader
LLM. Forabstractive methods,2)RECOMP-Abs(Xu,Shi,
and Choi 2023) uses a T5-large summarizer trained for NQ,
TQA,andHQA,withtheHQAcheckpointreusedfor2Wiki
and MuSiQue;3) CompAct(Yoon et al. 2024) performs
Mistral-7B-based iterative segment-wise compression; and
4) Refiner(Li et al. 2024) uses a Llama-2-7B-based com-
pressor.Forextractivemethods,5)RECOMP-Ext(Xu,Shi,
andChoi2023)employsaContriever-basedsentenceextrac-
tor that keeps the most query-relevant sentences, using the
samecheckpointprotocolasRECOMP-Abs;6)LongLLM-
Lingua(Jiang et al. 2024) performs token-level extraction
using Llama-2-7B;7) EXIT(Hwang et al. 2025) uses a
Gemma-2B-it-based compressor for sentence-level keep/-
dropdecisions;and8)Provence(Chirkovaetal.2025)fine-
tunes a DeBERTa-v3 reranker as a sentence pruner. For all
baselines, we adopt the hyperparameters recommended in
their original papers.

Method SizeNQ TQA HQA 2Wiki MuSiQue
EM CR Lat. EM CR Lat. EM CR Lat. EM CR Lat. EM CR Lat.
Llama-3.1-8B Top-5
Raw- 32.60 0.0 - 58.85 0.0 - 28.09 0.0 - 17.82 0.0 - 4.63 0.0 ->1BCompAct 7B32.13 88.8324.2 57.6588.9308.2 28.5989.4310.2 16.44 90.7 290.8 4.84 88.9 319.5
Refiner 7B 31.21 81.7 511.9 57.26 84.2 494.5 27.83 89.1 313.0 15.6591.7243.7 4.4390.6285.7
LongLLMLingua 7B 29.78 47.8 316.958.2248.2 312.9 27.59 47.4 318.517.1647.2 326.9 4.14 48.4 315.5
EXIT 2B 30.88 68.041.557.47 74.841.5 28.6376.744.715.63 81.946.3 4.8881.142.8<1BRECOMP-Abs 0.8B 31.9391.748.9 52.7593.541.3 24.62 87.9 97.417.6589.3 97.24.7686.8 95.7
Provence 0.4B 32.11 68.9 4.958.4670.8 5.3 27.28 76.6 5.4 15.00 80.7 5.5 4.36 82.8 5.3
RECOMP-Ext 0.2B33.0090.3 2.4 55.86 90.7 2.5 23.6590.22.5 12.72 90.1 2.7 4.30 90.1 2.5
LEAN (Ours) 0.1B 30.91 83.10.557.07 86.30.5 28.2087.50.515.8592.7 0.54.4192.6 0.5
Top-20
Raw- 33.26 0.0 - 61.15 0.0 - 29.57 0.0 - 20.53 0.0 - 5.07 0.0 ->1BCompAct 7B33.20 96.4792.8 58.1196.6698.7 29.0596.3969.8 17.24 96.6 1035.0 4.7295.61376.7
Refiner 7B 27.85 89.9 2208.2 56.17 92.6 1969.3 26.67 95.8 1338.0 16.2996.71031.5 4.45 95.2 1553.0
LongLLMLingua 7B 32.39 52.6 1292.060.5452.5 1303.3 29.87 52.8 1364.819.9252.8 1389.4 5.01 52.5 1334.0
EXIT 2B 31.77 72.1168.458.52 81.1168.1 30.3285.4180.817.22 89.2188.0 5.7585.6173.6<1BRECOMP-Abs 0.8B 32.5797.954.7 53.6598.443.7 25.56 96.9 101.3 16.86 97.3 98.1 4.51 96.6 101.7
Provence 0.4B32.9574.4 20.059.6977.3 21.1 28.95 83.1 21.8 16.83 84.6 22.3 5.48 85.4 21.3
RECOMP-Ext 0.2B 31.54 97.6 9.7 55.39 97.9 10.0 22.4897.610.2 11.7997.710.8 3.6497.69.9
LEAN (Ours) 0.1B 32.19 88.12.057.98 92.22.0 30.6594.32.0 17.6797.32.1 5.9695.52.0
Llama-3.3-70B Top-5
Raw- 34.27 0.0 - 64.70 0.0 - 34.09 0.0 - 24.17 0.0 - 7.07 0.0 ->1BCompAct 7B32.13 88.8324.2 61.1788.9308.2 33.6989.4310.2 22.65 90.7 290.8 6.72 88.9 319.5
Refiner 7B 31.30 81.7 511.9 62.24 84.2 494.5 33.69 89.1 313.0 24.3691.7243.7 6.1690.6285.7
LongLLMLingua 7B 31.02 47.8 316.963.2448.2 312.9 32.76 47.4 318.5 22.58 47.2 326.9 6.21 48.4 315.5
EXIT 2B 32.02 68.041.562.34 74.841.5 34.1476.744.7 26.1781.946.3 6.7981.142.8<1BRECOMP-Abs 0.8B 31.9191.748.9 54.0793.541.3 27.24 87.9 97.4 20.13 89.3 97.2 4.96 86.8 95.7
Provence 0.4B33.5568.9 4.964.0070.8 5.3 33.17 76.6 5.4 23.18 80.7 5.5 6.00 82.8 5.3
RECOMP-Ext 0.2B 32.65 90.3 2.4 60.77 90.7 2.5 28.2090.22.5 18.73 90.1 2.7 5.79 90.1 2.5
LEAN (Ours) 0.1B 32.02 83.10.563.86 86.30.5 34.6587.50.5 27.64 92.7 0.5 6.97 92.6 0.5
Top-20
Raw- 39.10 0.0 - 68.96 0.0 - 38.39 0.0 - 31.49 0.0 - 9.50 0.0 ->1BCompAct 7B 32.9196.4792.8 61.2396.6698.7 32.6596.3969.8 22.41 96.6 1035.0 6.3795.61376.7
Refiner 7B 29.10 89.9 2208.2 61.32 92.6 1969.3 31.84 95.8 1338.0 24.9996.71031.5 6.52 95.2 1553.0
LongLLMLingua 7B35.7052.6 1292.067.3952.5 1303.337.0752.8 1364.828.3652.8 1389.48.5452.5 1334.0
EXIT 2B 34.53 72.1168.464.52 81.1168.135.81 85.4180.827.82 89.2188.07.67 85.6173.6<1BRECOMP-Abs 0.8B 32.4297.954.7 55.0698.443.7 28.16 96.9 101.3 19.20 97.3 98.1 4.94 96.6 101.7
Provence 0.4B35.6574.4 20.065.8177.3 21.1 34.22 83.1 21.8 24.44 84.6 22.3 7.82 85.4 21.3
RECOMP-Ext 0.2B 30.83 97.6 9.7 60.33 97.9 9.9 26.9097.610.2 17.4897.710.8 4.7497.69.9
LEAN (Ours) 0.1B 33.57 88.12.063.86 92.22.0 36.8894.32.0 28.5597.32.1 7.8895.52.0
Table1:Performanceofcompressionmethodsacrossdifferentreadersandretrievaldepths.CRisinpercentageandLatency(Lat.)
is reported in units of 10ms. We report extended results, including F1 score and confidence interval, in Appendix D.
5 Results & Analysis
Table 1 shows the performance of all compression methods
acrossfiveQAbenchmarksinthreeessentialdimensions.In
most cases, context compression is not free: high compres-
sion rates incur some accuracy degradation. Methods with
lowCRremainrelativelyclosetoRaw,whereasmoreaggres-
sive compression makes it increasingly difficult to preservetheevidencerequiredforcorrectanswers.Notethatabsolute
accuracyaloneisthereforeinsufficient,andbaselinesshould
be compared at similar compression levels.
5.1 Main Results
LEAN offers a favorable trade-off between accuracy and
compression rate across reader scales. While the perfor-

5 10 15 20
Top-k0.180.200.220.240.260.28EM
EM
5 10 15 20
Top-k0.50.60.70.80.91.0Rate
Compression Rate
5 10 15 20
Top-k101102103104Latency (ms, log scale)
Compression Latency
CompAct Refiner LongLLMLingua EXIT RECOMP-Abs Provence RECOMP-Ext LEANFigure 1: Performance on 2Wiki across different Top-kvalues (5, 10, 15, 20) using Llama-3.3-70B-Instruct as the reader,
comparing EM, CR, and compression latency between baselines and LEAN.
mance of baselines varies with the amount of retained con-
text, LEAN consistently delivers robust answer quality at
top-tier compression rates across evaluation settings. This
pattern also holds for benchmarks and reader configurations
that are not used for training.
This advantage is particularly pronounced on multi-hop
QA, where relevant evidence should be aggregated across
multiple documents. RECOMP-Ext attains a high compres-
sionratebutsuffersperformancedegradation,achievingonly
23.65EMonHQAand12.72EMon2Wikiattop-5withthe
8Breader.RECOMP-Absexhibitsasimilardeclineonmulti-
hop QA, while Provence retains more context yet still fails
to generalize reliably. LEAN also remains highly competi-
tivewithlarger2B–7Bcompressors.Acrosstop-20setupson
HQA,2Wiki,andMuSiQue,LEANsurpassesmostbaselines
intermsofEMalongwithhighcompressionrates.Although
LongLLMLinguaoccasionallyreachescomparableEM,this
stems from lower CR of 47–53.
LEAN also exhibits a marked latency benefit, requiring
only0.5and2.0(×10 ms)attop-5andtop-20,respectively.
ThisissignificantlyfasterthanLLM-basedcompressorsand
about five times faster than the second-fastest baseline.
5.2 Trade-offbetweenAccuracy,CR,andLatency
To analyze the balance among the three aspects more
intuitively, we report two trade-off metrics. Quality–
Compression Efficiency (QCE) is the harmonic mean of
answer-quality retention and normalized compression rate,
while Compression Efficiency Score (CES) further incor-
porates compression latency. The harmonic mean penalizes
imbalance,ensuringthatalowscoreonanycomponentsub-
stantially reduces the overall metric (Appendix C).
As shown in Table 2, LEAN significantly outperforms all
baselines in CES. The advantage becomes larger at top-20,
where LEAN exceeds 0.96, whereas the strongest baseline
remains below 0.894. These results again underscore that
LEAN offers the most favorable balance in the triad of ef-
fective compression. Even after excluding the latency axis,
LEAN remains competitive in QCE. Crucially, our margin
widens with retrieval depth: CES increases from 0.94 to
0.97, while other baselines deteriorate. This advantage can
be attributed to the goal-aligned reinforcement learning ob-Method Lat.QCE CES
EM F1 EM F1
Top-5
CompAct 310.60.939 0.9400.481 0.481
Refiner 369.8 0.910 0.918 0.447 0.448
LongLLMLingua 318.1 0.603 0.600 0.400 0.399
EXIT 43.4 0.856 0.858 0.795 0.796
RECOMP-Abs 76.1 0.924 0.916 0.768 0.764
Provence 5.3 0.840 0.846 0.873 0.878
RECOMP-Ext 2.5 0.893 0.896 0.918 0.921
LEAN (Ours)0.50.916 0.9230.941∗0.946∗
Top-20
CompAct 974.6 0.951 0.9520.241 0.241
Refiner 1,620.0 0.901 0.907 0.162 0.163
LongLLMLingua 1,336.7 0.706 0.696 0.174 0.174
EXIT 175.8 0.894 0.900 0.600 0.602
RECOMP-Abs 79.9 0.927 0.931 0.763 0.764
Provence 21.3 0.880 0.884 0.860 0.863
RECOMP-Ext 10.1 0.862 0.887 0.875 0.893
LEAN (Ours)2.0 0.962 0.961∗0.968∗0.967∗
Table 2: Trade-off analysis at different retrieval depths.
jective,whichdirectlyincorporatesthequality–compression
trade-off into the learning signal. By discouraging both in-
discriminate deletion and excessive retention, LEAN learns
a compression policy that effectively aligns with the under-
lying objective of context compression.
5.3 Scalability & Robustness
To examine robustness as the retrieval set grows, we vary
k∈ {5,10,15,20}on2WikiinFigure1.WefindthatLEAN
consistentlyimprovesEMaskincreasesfrom27.6atk= 5
to 28.5 atk= 20, while remaining one of the highest CR
across all cases. This contrasts with other baselines such as
RECOMP variants (Ext: 18.7→17.5; Abs: 20.1→19.2)
and Refiner. In terms of efficiency, LEAN also achieves the
lowestlatencyamongallbaselines.Thisconsistentbehavior
positionsLEANasapracticalandscalableapproachforRAG
applications.

Q: Which Holiday movie favourite featured a character called Kevin McCallister?
KEEP 4/5
[S0 KEEP] Kevin McCall ister ĊKevin McCall ister Kevin McCall ister isthe main protagonist of
thefilms "Home Alone ","",and ""inthe "Home Alone "franchise .
[S1 KEEP] Kevin isplayed byMac aul ayCul kininthefirsttwofilms ,but in"Home Alone 4
:T aking Back the House ",Kevin isplayed byMike We inberg .
[S2 KEEP] Kevin isnot featured in"Home Alone 3",asthefilmtakes place during "Home Al
one 2".
[S3 drop] Kevin 'smost famous pose iswhen hehas both hands onhischeeks ,and screams .
[S4 KEEP] While the McCall ister family prepare fortheir trip toParis ,Kevin McCall ister finds
himself the subject ofridic ule from the otherKEEP 1/5
[S0 KEEP] Kevin McCall ister ĊKevin McCall ister Kevin McCall ister isthe main protagonist of
thefilms "Home Alone ","",and ""inthe "Home Alone "franchise .
[S1 drop] Kevin isplayed byMac aul ayCul kininthefirsttwofilms ,but in"Home Alone 4
:T aking Back the House ",Kevin isplayed byMike We inberg .
[S2 drop] Kevin isnot featured in"Home Alone 3",asthefilmtakes place during "Home Al
one 2".
[S3 drop] Kevin 'smost famous pose iswhen hehas both hands onhischeeks ,and screams .
[S4 drop] While the McCall ister family prepare fortheir trip toParis ,Kevin McCall ister finds
himself the subject ofridic ule from the otherFigure2:Token-leveldecompositionofthekeep(red)/drop(blue)decisionbefore(left)andafter(right)RL,onthesameTriviaQA
passage. Each token is shaded by its signed contribution to the sentence’s decision margin (darker: larger contribution).
MethodShort rSem rSem pSem F1Noise rSNR
CompAct 51.62 67.67 50.82 52.04 16.17 51.50
Recomp-Abs 47.95 59.99 57.16 51.5712.7047.29
Refiner 63.27 75.11 53.33 56.29 20.93 54.18
Recomp-Ext 42.30 55.46 49.04 45.85 16.06 39.40
LEAN (Ours)71.47 79.60 59.48 57.6819.8559.75
Table 3: Evaluation results on QuoteSum.
5.4 Evidence Discrimination in Noisy Contexts
Reader-based QA scores do not directly reveal whether the
compressed context preserves the evidence underlying the
answer. To directly evaluate whether a compressor pre-
serves answer-supporting evidence, we employ QuoteSum
as a reader-free benchmark, where each answer is annotated
with its source quotation. Following the evaluation protocol
ofQuoteSum,wereportsemanticprecisionSem p,semantic
recallSem r, andSem F1, computed from the token overlap
between the retained context and the human-annotated evi-
dence spans.Short rmeasures the recall of the short answer
span.WeadditionallymeasureNoise r,therecallofdistractor
passages.SNR,computedbysubtractingNoise rfromSem r,
is a net evidence-noise gap after discounting the distractor
noise preserved in the compressed context.
Forafocusedcomparison,wereportthefivecompressors
exhibiting the competitive compression rate in the main ex-
periments.AsshowninTable3,LEANachievesthehighest
Sem r,Short randSem F1. Although RECOMP-Abs attains
the lowestNoise r, its lowerSem rsuggests that this comes
at the cost of discarding useful evidence. By contrast, the
highest score of LEAN inSNRhighlights that LEAN per-
forms reasonable pruning that distinguishes evidence from
distractor noise without relying on indiscriminate retention.
5.5 Ablation Study
We further analyze the effect of our training stages in Fig-
ure 3. Warm-up training establishes a strong initial policy,
but this largely stems from maintaining substantial contex-
tualinformation.ThesubsequentRLstagedirectlyoptimizes
the downstream compression objective, increasing the com-
pression rate by 9.8%p at top-5 and 7.5%p at top-20 while
yielding nearly lossless compression.
Figure2comparesthewarm-upSFTandRL-tunedmodels
EM F1 CR0255075100
27.638.078.6
27.337.688.4
29.039.986.0
28.939.593.5[Top-5] SFT
[Top-5] SFT+RL
[Top-20] SFT
[Top-20] SFT+RLFigure3:PerformanceoftheSFTandSFT+RLunderLlama-
3.1-8B-Instruct, macro-averaged over five benchmarks.
byvisualizingeachtoken’scontributiontothesentence-level
keep logit margin, computed by propagating its attention-
weighted head representation through the output projection
and classifier. For the given query, only the first sentence
linksKevin McCallisterto theHome Alonefranchise, while
the remaining sentences provide casting and additional de-
tails. The warm-up model follows a conservative selection
policy, assigning relatively weak and diffuse contributions
across the sentences. After RL, positive contributions be-
come consistently concentrated on the first sentence, while
the semantically related but unnecessary sentences receive
stronger evidence for removal. This suggests that our goal-
aligned RL does more than shift the decision boundary: it
sharpenstoken-levelevidenceintoamorecoherentsentence-
level relevance judgment.
6 Conclusion
Inthispaper,weproposeLEAN,alightweightcontextcom-
pression framework that directly optimizes the balance be-
tween evidence preservation and context reduction. We cast
context compression as a policy optimization problem with
a reward that combines reader performance and an adap-
tive compression penalty. Extensive experiments demon-
strate that LEAN delivers a notable latency advantage and
scales robustly across varying retrieval depths. Under sub-
stantial distractor noise, LEAN exhibits a strong capacity
to isolate essential cues from misleading distractors. These
findings underscore the value of our goal-aligned optimiza-
tion strategy for developing practical and efficient context
compression systems for RAG.

References
Ahmadian,A.;Cremer,C.;Gallé,M.;Fadaee,M.;Kreutzer,
J.;Pietquin,O.;Üstün,A.;andHooker,S.2024. Backtoba-
sics:RevisitingREINFORCE-styleoptimizationforlearning
from human feedback in LLMs. InProceedings of the 62nd
Annual Meeting of the Association for Computational Lin-
guistics (Volume 1: Long Papers), 12248–12267.
Cheng, X.; Wang, X.; Zhang, X.; Ge, T.; Chen, S.-Q.; Wei,
F.; Zhang, H.; and Zhao, D. 2024. xrag: Extreme context
compressionforretrieval-augmentedgenerationwithoneto-
ken.Advances in Neural Information Processing Systems,
37: 109487–109516.
Chevalier, A.; Wettig, A.; Ajith, A.; and Chen, D. 2023.
Adapting language models to compress contexts. InPro-
ceedings of the 2023 Conference on Empirical Methods in
Natural Language Processing, 3829–3846.
Chirkova, N.; Formal, T.; Nikoulina, V.; and Clinchant,
S. 2025. Provence: efficient and robust context prun-
ing for retrieval-augmented generation.arXiv preprint
arXiv:2501.16214.
Cui,Z.;Weng,Y.;Tang,X.;Liu,P.;Li,S.;He,B.;Chen,J.;
Zhang, Y.; He, X.; and Ma, C. 2025. CORE-RAG: Lossless
CompressionforRetrieval-AugmentedLLMsviaReinforce-
ment Learning.arXiv preprint arXiv:2508.19282.
Do, T.; Tran, D. P.; Vo, A.; Kim, S. K.; and Kim, D. 2026.
LooComp: Leverage Leave-One-Out Strategy to Encoder-
only Transformer for Efficient Query-aware Context Com-
pression.arXiv preprint arXiv:2603.09222.
Dubey,A.;Jauhri,A.;Pandey,A.;Kadian,A.;Al-Dahle,A.;
Letman, A.; Mathur, A.; Schelten, A.; Yang, A.; Fan, A.;
et al. 2024. The llama 3 herd of models.arXiv preprint
arXiv:2407.21783.
Fan,W.;Ding,Y.;Ning,L.;Wang,S.;Li,H.;Yin,D.;Chua,
T.-S.;andLi,Q.2024.Asurveyonragmeetingllms:Towards
retrieval-augmented large language models. InProceedings
of the 30th ACM SIGKDD conference on knowledge discov-
ery and data mining, 6491–6501.
Gao, Y.; Xiong, Y.; Gao, X.; Jia, K.; Pan, J.; Bi, Y.; Dai,
Y.; Sun, J.; Wang, H.; and Wang, H. 2023. Retrieval-
augmented generation for large language models: A survey.
arXiv preprint arXiv:2312.10997, 2.
Guo,S.;Zhang,S.;andRen,Z.2025. EnhancingRAGEffi-
ciency with Adaptive Context Compression.arXiv preprint
arXiv:2507.22931.
Ho,X.;DuongNguyen,A.-K.;Sugawara,S.;andAizawa,A.
2020.ConstructingAMulti-hopQADatasetforComprehen-
siveEvaluationofReasoningSteps. InScott,D.;Bel,N.;and
Zong,C.,eds.,Proceedings of the 28th International Confer-
ence on Computational Linguistics, 6609–6625. Barcelona,
Spain (Online): International Committee on Computational
Linguistics.
Hwang, T.; Cho, S.; Jeong, S.; Song, H.; Han, S.; and Park,
J. C. 2025. Exit: Context-aware extractive compression for
enhancing retrieval-augmented generation. InFindings of
the Association for Computational Linguistics: ACL 2025,
4895–4924.Izacard,G.;Caron,M.;Hosseini,L.;Riedel,S.;Bojanowski,
P.; Joulin, A.; and Grave, E. 2021. Unsupervised dense in-
formationretrievalwithcontrastivelearning.arXiv preprint
arXiv:2112.09118.
Jiang, H.; Wu, Q.; Luo, X.; Li, D.; Lin, C.-Y.; Yang, Y.;
andQiu,L.2024. Longllmlingua:Acceleratingandenhanc-
ing llms in long context scenarios via prompt compression.
InProceedings of the 62nd Annual Meeting of the Associa-
tion for Computational Linguistics (Volume 1: Long Papers),
1658–1677.
Joshi, M.; Choi, E.; Weld, D.; and Zettlemoyer, L. 2017.
TriviaQA: A Large Scale Distantly Supervised Challenge
Dataset for Reading Comprehension. In Barzilay, R.; and
Kan, M.-Y., eds.,Proceedings of the 55th Annual Meeting
of the Association for Computational Linguistics (Volume 1:
Long Papers), 1601–1611. Vancouver, Canada: Association
for Computational Linguistics.
Karpukhin,V.;Oguz,B.;Min,S.;Lewis,P.;Wu,L.;Edunov,
S.; Chen, D.; and Yih, W.-t. 2020. Dense Passage Retrieval
forOpen-DomainQuestionAnswering.InWebber,B.;Cohn,
T.;He,Y.;andLiu,Y.,eds.,Proceedings of the 2020 Confer-
ence on Empirical Methods in Natural Language Processing
(EMNLP), 6769–6781. Online: Association for Computa-
tional Linguistics.
Kwiatkowski, T.; Palomaki, J.; Redfield, O.; Collins, M.;
Parikh, A.; Alberti, C.; Epstein, D.; Polosukhin, I.; Devlin,
J.; Lee, K.; Toutanova, K.; Jones, L.; Kelcey, M.; Chang,
M.-W.;Dai,A.M.;Uszkoreit,J.;Le,Q.;andPetrov,S.2019.
Natural Questions: A Benchmark for Question Answering
Research.Transactions of the Association for Computational
Linguistics, 7: 452–466.
Lewis, P.; Perez, E.; Piktus, A.; Petroni, F.; Karpukhin, V.;
Goyal,N.;Küttler,H.;Lewis,M.;Yih,W.-t.;Rocktäschel,T.;
etal.2020.Retrieval-AugmentedGenerationforKnowledge-
Intensive NLP Tasks.Advances in Neural Information Pro-
cessing Systems, 33: 9459–9474.
Li,Y.;Dong,B.;Guerin,F.;andLin,C.2023. Compressing
context to enhance inference efficiency of large language
models. InProceedings of the 2023 conference on empirical
methods in natural language processing, 6342–6353.
Li, Z.; Hu, X.; Liu, A.; Zheng, K.; Huang, S.; and Xiong,
H. 2024. Refiner: restructure retrieved content efficiently to
advance question-answering capabilities. InFindings of the
Association for Computational Linguistics: EMNLP 2024,
8548–8572.
Liu, N. F.; Lin, K.; Hewitt, J.; Paranjape, A.; Bevilacqua,
M.; Petroni, F.; and Liang, P. 2024. Lost in the middle:
Howlanguagemodelsuselongcontexts.Transactions of the
association for computational linguistics, 12: 157–173.
Mu,J.;Li,X.;andGoodman,N.2023. Learningtocompress
prompts with gist tokens.Advances in Neural Information
Processing Systems, 36: 19327–19352.
Pan,Z.;Wu,Q.;Jiang,H.;Xia,M.;Luo,X.;Zhang,J.;Lin,
Q.; Rühle, V.; Yang, Y.; Lin, C.-Y.; et al. 2024. Llmlingua-
2: Data distillation for efficient and faithful task-agnostic
prompt compression. InFindings of the Association for
Computational Linguistics: ACL 2024, 963–981.

Ram,O.;Levine,Y.;Dalmedigos,I.;Muhlgay,D.;Shashua,
A.; Leyton-Brown, K.; and Shoham, Y. 2023. In-context
retrieval-augmented language models.Transactions of the
Association for Computational Linguistics, 11: 1316–1331.
Schuster,T.;Lelkes,A.;Sun,H.;Gupta,J.;Berant,J.;Cohen,
W.; and Metzler, D. 2024. SEMQA: Semi-extractive multi-
sourcequestionanswering. InProceedings of the 2024 Con-
ference of the North American Chapter of the Association for
Computational Linguistics: Human Language Technologies
(Volume 1: Long Papers), 1363–1381.
Shi,F.;Chen,X.;Misra,K.;Scales,N.;Dohan,D.;Chi,E.H.;
Schärli, N.; and Zhou, D. 2023. Large language models can
be easily distracted by irrelevant context. InInternational
Conference on Machine Learning, 31210–31227. PMLR.
Trivedi, H.; Balasubramanian, N.; Khot, T.; and Sabharwal,
A. 2022. MuSiQue: Multihop Questions via Single-hop
Question Composition.Transactions of the Association for
Computational Linguistics, 10: 539–554.
Verma, S. 2024. Contextual compression in retrieval-
augmented generation for large language models: A survey.
arXiv preprint arXiv:2409.13385.
Wang, Z.; Araki, J.; Jiang, Z.; Parvez, M. R.; and Neubig,
G. 2023. Learning to filter context for retrieval-augmented
generation.arXiv preprint arXiv:2311.08377.
Warner, B.; Chaffin, A.; Clavié, B.; Weller, O.; Hallström,
O.; Taghadouini, S.; Gallagher, A.; Biswas, R.; Ladhak, F.;
Aarsen, T.; Adams, G. T.; Howard, J.; and Poli, I. 2025.
Smarter,Better,Faster,Longer:AModernBidirectionalEn-
coderforFast,MemoryEfficient,andLongContextFinetun-
ingandInference. InChe,W.;Nabende,J.;Shutova,E.;and
Pilehvar,M.T.,eds.,Proceedings of the 63rd Annual Meeting
of the Association for Computational Linguistics (Volume 1:
Long Papers), 2526–2547. Vienna, Austria: Association for
Computational Linguistics. ISBN 979-8-89176-251-0.
Wu,C.;Shao,N.;Liu,Z.;Xiao,S.;Li,C.;Zhang,C.;Wang,
S.; and Lian, D. 2025. Lighter and better: Towards flexible
context adaptation for retrieval augmented generation. In
Proceedings of the Eighteenth ACM International Confer-
ence on Web Search and Data Mining, 271–280.
Xu, F.; Shi, W.; and Choi, E. 2023. Recomp: Improving
retrieval-augmentedlmswithcompressionandselectiveaug-
mentation.arXiv preprint arXiv:2310.04408.
Yang,Z.;Qi,P.;Zhang,S.;Bengio,Y.;Cohen,W.;Salakhut-
dinov, R.; and Manning, C. D. 2018. HotpotQA: A Dataset
forDiverse,ExplainableMulti-hopQuestionAnswering. In
Riloff, E.; Chiang, D.; Hockenmaier, J.; and Tsujii, J., eds.,
Proceedings of the 2018 Conference on Empirical Methods
in Natural Language Processing,2369–2380.Brussels,Bel-
gium: Association for Computational Linguistics.
Yoon, C.; Lee, T.; Hwang, H.; Jeong, M.; and Kang, J.
2024. Compact: Compressing retrieved documents actively
for question answering. InProceedings of the 2024 Confer-
ence on Empirical Methods in Natural Language Processing,
21424–21439.

A Implementation Details
A.1 Training Configuration
The warm-up supervised fine-tuning stage is conducted for
one epoch with a global batch size of 512 and a maximum
sequencelengthof512.WeuseAdamWwithapeaklearning
rate of2×10−5, a warmup ratio of 0.1, and a weight decay
of0.01.ThecompressoremploysM= 8poolingheads,and
label smoothing is set to 0.1.
For goal-aligned reinforcement learning, each optimiza-
tion step collectsG= 8rollouts for each of 16 queries,
yielding 128 rollouts in total. All 128 rollouts contribute
to a single gradient update, i.e., the effective RLOO batch
size is 128 (16 queries×8 rollouts), and the policy is up-
dated for 10k steps. During this update, passages are for-
warded in chunks of 64 for memory efficiency, which does
not change the effective batch. We use a peak learning rate
of5×10−6with a cosine schedule and a warmup ratio of
0.05. The rollout temperature is set toτ= 3.0to reduce
deterministic selection after warm-up training and encour-
age sufficient exploration. This temperature is applied only
during training, while inference uses greedy selection. The
entropycoefficientissettozero,andthefrozenreaderLLM
is Llama-3.1-8B-Instruct.
A.2 Multi-Head Attention Pooling
We provide the full formal specification of the multi-head
attention pooling module. LetHdenote the encoder hidden
dimension andMthe number of pooling heads. For each
tokentbelongingtosentences ij,itshiddenstateh ijt∈RH
is partitioned intoMcontiguous slices:
hijt=h(1)
ijt∥ ··· ∥h(M)
ijt,h(m)
ijt∈RH/M,(10)
where∥denotesconcatenationandh(m)
ijtdenotesthehidden-
state slice of tokentassigned to pooling headm. LetT ij
denote the set of token indices belonging tos ij. Using a
learned head-specific query vectorv m∈RH/M, we com-
pute the token saliency score as
e(m)
ijt=v⊤
mh(m)
ijtp
H/M(11)
The scores are normalized over the tokens ins ij:
α(m)
ijt=exp(e(m)
ijt)
P
t′∈Tijexp(e(m)
ijt′)(12)
The output of headmis
u(m)
ij=X
t∈Tijα(m)
ijth(m)
ijt (13)
Finally, the outputs of all heads are concatenated and pro-
jected to obtain the sentence representation:
zij=W oh
u(1)
ij∥ ··· ∥u(M)
iji
,W o∈RH×H.(14)
In our configuration, we setM= 8andH= 768, yield-
ing eight96-dimensional slices per token. To ensure stablePooling NQ TQA HQA 2Wiki MuSiQue Avg.
Exact match
Mean 30.7557.5828.4116.254.80 27.56
Attn. (M=1) 29.60 57.35 27.74 16.015.0127.14
Attn. (M=8)31.3357.5728.5816.07 4.5927.63
Token-levelF1
Mean 43.6568.1040.2726.4511.32 37.96
Attn. (M=1) 42.27 67.87 39.67 26.2211.8737.58
Attn. (M=8)44.0668.0240.5026.27 11.4538.06
Table4:Poolingablationresults(top-5retrieval,Llama-3.1-
8B-Instruct reader).
training, we initialize every head queryv mto zero and the
projection matrixW oto the identity matrix. Consequently,
at initialization, all saliency scores are zero, resulting in a
uniform distribution from the masked softmax. Under this
initialization,themoduleisexactlyequivalenttomeanpool-
ing.Astrainingprogresses,themodelsmoothlydepartsfrom
this mean-pooling initialization as evidence-bearing tokens
acquire non-zero saliency. This initialization provides a sta-
ble and unbiased starting point that preserves the sentence-
levelinformationcontainedinthemeanoftheencoderrepre-
sentationsbeforelearningtoken-specificpreferences.Italso
preventsarbitraryearlyattentionconcentration,allowingthe
pooling module to gradually specialize toward evidence-
bearing tokens during training.
A.3 Pooling Head Ablation
To quantify the benefits of the attention pooling module,
we trained three warm-up models differing exclusively in
theirpoolingoperators:meanpooling,single-headattention
(M= 1), and multi-head attention (M= 8). All other fac-
torswerestrictlycontrolledandheldconstant.Topreventthe
RL objective from confounding the comparison, all models
were evaluated at the end of the first epoch before the RL
stage.
The sole objective of the warm-up stage is to provide
the RL stage with an initial policy that already recognizes
valid evidence. The desired degree of compression is not
learned during this phase; instead, it is determined by the
goal-aligned reward in the subsequent RL stage. Therefore,
we evaluate and select the warm-up pooling configuration
based strictly on downstream answer quality, reporting the
EM and F1 scores in Table 4.
The results show that multi-head attention withM= 8
is the robust variant across both metrics, achieving the best
average performance at EM (27.63) and F1 (38.06).
A.4 Compressor Capacity
WebuildsLEANonModernBERT-base.Tofurtherexamine
the effect of model scale, we repeat the entire pipeline with
ModernBERT-large (394.8M parameters; hidden size1024,
28layers).Forafaircomparisoninsamedegreeofcompres-
sionrate,werestrictthecomparisontomethodswhosecom-
pression rates are similar as those of LEAN-large (86.99%

Method CR (%) Lat. (ms)8B reader 70B reader
EM F1 EM F1
Top-5
RECOMP-Ext 90.27 25.5 25.91 35.06 29.23 37.83
RECOMP-Abs 89.85 761.2 26.34 35.74 27.66 36.88
CompAct 89.35 3106.2 27.93 38.20 31.27 40.83
Refiner 87.45 3698.2 27.28 37.59 31.55 41.53
LEAN (base) 88.455.127.29 37.61 33.03 43.10
LEAN (large) 86.99 7.928.22 38.59 33.49 43.79
Top-20
RECOMP-Ext 97.67 101.6 24.97 33.84 28.06 36.40
RECOMP-Abs 97.41 799.4 26.63 36.06 27.96 37.18
CompAct 96.30 9746.4 28.46 38.44 31.11 40.14
Refiner 94.04 16200.5 26.29 35.91 30.75 40.10
LEAN (base) 93.4820.728.89 39.50 34.15 44.64
LEAN (large) 92.41 32.429.71 40.41 34.55 45.25
Table 5: Macro-averaged performance over the five open-
domain QA benchmarks. Bold marks the best compressor
per column.
at top-5,92.41%at top-20); EXIT (76.5/82.7), Provence
(76.0/80.9)andLongLLMLingua(47.8/52.6)operateatsub-
stantiallylowercompressionratesandarethereforeexcluded.
Baselines are ordered by compression rate.
Table 5 compares the two compressor scales with base-
lines.Atcomparablecompressionrates,LEAN-largeconsis-
tentlyachieveshigherEMandF1acrossbothretrievaldepths
and reader scales, demonstrating the benefit of increased
compressor capacity. In contrast, LEAN-base requires only
about 64% of the latency of LEAN-large, providing a sub-
stantialefficiencyadvantagewhileretainingcompetitivean-
swer quality. These results reveal a clear trade-off between
the stronger performance of the larger compressor and the
lightweight efficiency of the base model.
B Dataset Statistics
B.1 Warm-up Training Set
Mostly, instances in the HotpotQA training set provide two
golddocumentscontainingthesupportingfactstogetherwith
eight distractor documents. To construct a balanced labeled
dataset,weretainallpositivedocumentsandrandomlydown-
sample negative documents. We additionally assign a keep
label to a sentence in a gold document if it contains the
ground-truthanswerstringandnoannotatedsupportingsen-
tence already covers that answer span. Purely numeric an-
swers,suchasyearsandcounts,areexcludedfromthisrule,
since a bare number matches by coincidence far too often
and would inject label noise.
B.2 RL Training Set
The RL training set mixes HotpotQA with the DPR train
split of Natural Questions. We discard every query that the
frozen reader answers correctly without any retrieved con-
text(context-dependentfiltering).SuchqueriescanbesolvedStage Queries Documents Sentences
Warm-up SFT training set(HotpotQA fullwiki train)
Raw (2 gold + 8 distr.) 90,447 899,667 3,703,344
+ distractor downsampling 90,447 361,788 1,368,495
+ answer-span aug.(Final)90,447 361,788 1,368,495
RL training set
HotpotQA train queries 90,447 — —
+ Contriever top-5 90,447 452,235 2,495,632
+ context-dep. filter 70,601 353,005 1,947,657
NQ (DPR) train queries 58,880 — —
+ Contriever top-5 58,880 294,400 1,575,020
+ context-dep. filter 47,552 237,760 1,273,550
Mixture(Final)118,153 590,765 3,221,207
Table6:Datavolumeateachconstructionstageofthewarm-
upSFTcorpusandtheRLtrainingset.Rowsmarked(Final)
denote the datasets used for training.
Benchmark Split # Questions
NQ dev 8,757
TriviaQA test (open) 11,313
HotpotQA dev 7,405
2Wiki dev 12,576
MuSiQue dev (full) 4,834
Table 7: Evaluation splits and sizes.
fromthereader’sparametricknowledge,socompressionde-
cisionsfrosuchqueriescanobscurethelearningsignal.Af-
ter filtering, the training set contains70,601HotpotQA and
47,552Natural Questions queries, i.e.118,153episodes in
total. Table 6 shows the counts through the full pipeline for
the warm-up and RL stages together.
B.3 Retrieval
AllretrievalusesContriever-MSMARCOovertheDecember
2018Wikipediadump(thestandard100-wordpassagesplit).
Passages are sentence-split with spaCy and each sentence is
prefixed with its document title, matching the same input
format used by the compressor at inference time.
C Evaluation Details
C.1 Protocol
Data.Table 7 lists the exact evaluation sets. TriviaQA is
evaluatedontheopen-domain(unfiltered)testsplitof11,313
questions used throughout the open-domain QA literature,
not on the reading-comprehension split of the same name.
MuSiQue is evaluated on thefulldevelopment set, which
includes the unanswerable half; this is the reason absolute
EM on MuSiQue is low for every method, including the
uncompressed baseline.
Baselines.The baseline hyperparameters are listed in Ta-
ble 8. For each method, we use the officially recommended
values from its original paper or official implementation.
Note that some baselines (e.g., CompAct/Refiner) does not
support adjustable compression budgets.

Method Compressor Hyperparameters
CompActcwyoon99/CompAct-7bsegment_size= 5, max_new_tokens= 500
Refineral1231/Refiner-7Bmax_new_tokens= 1024
LongLLMLinguaNousResearch/Llama-2-7b-hfrate= 0.5, budget= +100, dynamic ratio= 0.4
EXITdoubleyyh/exit-gemma-2bτ= 0.5
RECOMP-Absfangyuan/ *_abstractive†beams= 4, max length= 200
Provencenaver/provence-reranker-debertav3-v1τ= 0.1
RECOMP-Extfangyuan/ *_extractive_compressor†n_sentences= 2
Table 8: Hyperparameters of the compression baselines. All values follow each method’s official default.†Dataset-specific
checkpoints ( *∈{nq,tqa,hotpotqa}).
Role Content
system Context information is
below.
--------------
{context}
--------------
Given the context
information and not
prior knowledge, answer
the query. Do not
provide any explanation.
user Query: {question}
Answer:
Table 9: The prompt template used by the reader models for
QA task.
Readers.We evaluate with Llama-3.1-8B-Instruct and
Llama-3.3-70B-Instruct served through vLLM in bfloat16
with a maximum sequence length of8,192. For inference,
we use greedy decoding (temperature = 0).
RAGprompt.FullprompttemplatesforQAtasksarepro-
vided in Table 9. Following prior work, EXIT, we use the
same prompt template across all baselines, benchmarks, re-
trievaldepths,andreaderscalestoensureafaircomparison.
Thus, the only component that varies across rows in our re-
sult tables is the text substituted intocontext. The two
placeholders are filled with the compressor output and the
question, respectively; the resulting pair of messages is then
wrapped in the reader’s native chat template before genera-
tion, with no method-specific instruction added. The same
prompt is also used to compute the reward during RL, en-
suring that the reader operates under identical prompting
conditions during training and evaluation.
Metrics.Compression rate is measured with thereader’s
tokenizer rather than each compressor’s own, so that the re-
ported reduction corresponds to tokens the reader actually
consumes and is comparable across methods that tokenize
differently. Latency is the wall-clock time of the compres-
sion call divided by the number of samples; model loading
and reader inference are excluded. EM and F1 use the same
normalisation as the training reward.Trade-off Metrics.To show the trade-off among answer
quality,compressionrate,andlatency,wedefinetwometrics
based on the harmonic mean, which penalizes imbalance
strongly among their components. For each dataset and top-
ksetting,theuncompressedRawrunservesasthereference.
We define
ρ=Q
Qraw, γ= CR, ν=1
1 +ℓ.(15)
Each component is defined as follows:
•ρdenotesanswer-qualityretentionrelativetoRaw,where
Q∈ {EM,F1}is the answer score.
•γdenotes the token reduction rate measured with the
reader tokenizer. Here,γ∈[0,1]denotes CR expressed
as a proportion rather than a percentage.
•νdenotes the latency-based speed score, whereℓis the
per-sample compression latency in seconds.
We then compute
QCE =2ργ
ρ+γ,CES =3
ρ−1+γ−1+ν−1.(16)
QCEcapturesthequality–compressiontrade-off,whileCES
additionally accounts for compression latency. Both metrics
are computed for each method, dataset, and top-ksetting
and macro-averaged across the adopted open-domain QA
benchmarks. We do not capρat1, allowing the metrics to
reflect cases in which compression improves answer quality
by removing distracting context.
C.2 The QuoteSum Probe
QuoteSumprovideseachquestionwithmultiplesourcepas-
sagesandindependentlywrittensemi-extractiveanswersthat
quote supporting spans. These annotations make the dataset
suitable for reader-free evidence evaluation for two reasons.
First,thereferenceswerewrittenindependentlyoftheau-
tomaticallycollectedshortanswers.Annotatorswereshown
the question and all source passages, but not the scraped
answersproducedbythedata-constructionpipeline.Thisre-
duces the risk that the evidence annotations simply inherit
errors or biases from an automatic QA system. Annotators
quoted only the spans they considered necessary to support
theanswerwithouttheneedtouseeverypassage.Ifapassage
did not provide useful evidence, an annotator could simply
select no span from it, even though that passage remained

MethodSem rShort rSem F1Sem pNoise rCR Lat.
Raw99.94 99.63 26.22 15.56 100.00 0.00 -
CompAct 67.67 51.62 52.04 50.82 16.17 83.03 2469.5
Refiner 75.11 63.27 56.29 53.33 20.93 80.88 2474.1
LongLLMLingua 84.71 72.71 28.03 17.60 61.39 30.32 2275.3
EXIT 91.08 89.00 55.45 48.53 36.62 70.85 302.5
RECOMP-Abs 59.99 47.95 51.57 57.1612.7087.82 489.4
Provence98.76 94.7249.08 35.25 46.88 56.38 43.5
RECOMP-Ext 55.46 42.30 45.85 49.04 16.06 85.52 19.5
LEAN (Ours)79.60 71.4757.68 59.4819.85 78.256.9
Oracle99.58 71.83 69.08 59.72 13.83 77.47 -
Table 10: Extended results on the QuoteSum. All metrics are percentages; latency in ms.
Statistic Value
Questions 327
Passages per question 3.69
Human references per question 2.93
Quoted span words per reference 40.4
Questions with≥1noise source 94 (28.7%)
Table 11: QuoteSum PAQ test subset.
part of the dataset input. Therefore, source passages left un-
quotedbyallannotatorscanbetreatedasahuman-validated
distractor rather than a missing annotation.
Second, these distractors are challenging rather than triv-
ially irrelevant. Each source was initially selected as a plau-
sible answer-bearing passage by an automatic QA pipeline
and survived multiple filtering steps. Consequently, an un-
quotedpassageisnotnecessarilyunrelatedtothequestion.It
may contain topically relevant and answer-like information
becauseitwasinitiallyselectedasaplausibleanswersource
byanautomaticQAsystem.However,humanannotatorsul-
timately judged that it did not provide valid evidence for the
answer. QuoteSum therefore serves as a noise-intensive en-
vironments and test whether a compressor can distinguish
genuinely supporting evidence from plausible but mislead-
ing distractors, rather than merely filtering out obviously
irrelevant passages.
Scoring system.Since the evidence required for a query
is not uniquely determined, references may contain differ-
ent but equally valid supporting spans. QuoteSum mostly
provides multiple references for each question, with each
annotatorselectingthespanstheyconsidernecessarytosup-
port the answer. Evaluating a compressor against only one
reference would therefore make its score overly dependent
on a single annotator’s selection criteria and could penalize
evidenceacceptedbyanotherannotator.Weaccordinglyfol-
lowQuoteSum’sofficialaggregation,whichmaximizeseach
metric over the available referencesindependentlyfor each
measure: precision, recall and F1 are each maximised sepa-
rately, so a reported precision and recall need not originate
from the same reference.Subsetandstatistics.WeuseonlythePAQportionofthe
testsplit,327questions.Theremainingportionderivesfrom
NQ/AmbigQA and may overlap our RL training data. Ta-
ble11showsthestatisticsofQuoteSum.Eachquestioncon-
tains3.69passages on average, making the probe a genuine
multi-passage selection problem: identifying which passage
containstheevidenceisitselfpartofthetask.Eachquestion
carries2.93human references, so the evidence annotation
aggregate the judgments of approximately three annotators
ratherthanrelyingonasingleannotation;inparticularapas-
sage counts as noise only if every writer declined to quote
it, which makes the distractor definition a conservative one.
Moreover,eachreferencequotesonly40.4ofthe378.1input
wordsonaverage.Anoise sourceisapassagethatnohuman
referencequotes;28.7%ofthequestionscontainatleastone,
enablingtheprobetoevaluateacompressor’sabilitytofilter
plausible distractors.
D Extended Results
D.1 Open-domain QA Results
We further report token-level F1 scores from the main ex-
periment in Table 12. Tables 13 and 16 provide the 95%
confidenceintervalsofCompressionRateandExactMatch,
estimatedfrom10,000bootstrapsamplesobtainedbyresam-
pling evaluation queries with replacement.
D.2 QuoteSum Results
Table10showseverymethodtogetherwiththecompression
rateandcompressionlatencyduringinference.Thetablealso
reports a sentence-leveloracle: the compressor that keeps
exactly those sentences carrying a human-quoted span and
dropseveryothersentence.Itrecovers99.6%spanrecallby
construction, and its compression rate of 77.5% represents
themaximumreductionachievablewhileretainingnearlyall
annotated evidence at the sentence level. Thus, the oracle
compression rate provides a reference point for distinguish-
ing redundancy removal from evidence removal.
Compressionrelativetotheoraclebudget.Methodsthat
compress beyond the oracle budget generally sacrifice ev-
idence recall, whereas those that compress less preserve

Method SizeLlama-3.1-8B-Instruct Llama-3.3-70B-Instruct
NQ TQA HQA 2Wiki MuSiQue Avg. NQ TQA HQA 2Wiki MuSiQue Avg.
Top-5
Raw– 45.80 69.06 39.41 27.27 11.79 38.67 48.95 74.63 46.22 31.90 15.80 43.50>1BCompAct 7B 44.72 67.79 40.32 26.03 12.12 38.20 44.64 70.65 45.21 29.27 14.36 40.83
Refiner 7B 43.85 68.00 39.63 25.09 11.39 37.59 44.84 72.37 45.34 30.92 14.19 41.53
LongLLMLingua 7B 42.24 67.95 38.31 25.71 11.41 37.12 44.67 73.00 44.81 29.62 14.92 41.40
EXIT 2B 44.00 67.97 40.38 25.77 11.57 37.94 46.21 72.24 46.30 32.01 14.73 42.30<1BRECOMP-Abs 0.8B 44.25 63.12 35.61 23.47 12.23 35.74 44.47 64.09 38.07 25.25 12.51 36.88
Provence 0.4B 45.51 68.90 38.86 24.29 11.06 37.72 48.27 73.97 45.11 30.08 14.99 42.48
RECOMP-Ext 0.2B 44.18 65.51 33.38 21.36 10.84 35.05 43.40 69.53 38.46 24.51 13.27 37.83
LEAN (Ours) 0.1B 43.48 67.55 40.11 25.79 11.12 37.61 45.31 73.78 47.00 33.56 15.83 43.10
Top-20
Raw– 47.06 71.58 41.22 29.48 12.38 40.34 54.06 78.52 50.87 39.27 19.26 48.40>1BCompAct 7B 45.83 68.31 41.05 25.64 11.36 38.44 45.45 70.87 43.53 27.80 13.03 40.14
Refiner 7B 39.62 66.58 37.72 25.14 10.50 35.91 41.62 70.90 43.12 31.22 13.61 40.09
LongLLMLingua 7B 46.04 71.10 41.45 28.92 12.12 39.93 50.85 77.15 50.00 36.27 17.95 46.44
EXIT 2B 45.51 69.55 42.12 27.62 13.12 39.58 49.91 74.80 48.52 34.32 16.48 44.81<1BRECOMP-Abs 0.8B 45.07 64.02 36.56 22.89 11.77 36.06 45.23 65.04 38.89 24.47 12.26 37.18
Provence 0.4B 46.94 70.44 40.34 26.23 12.86 39.36 51.00 75.95 46.50 32.12 17.17 44.55
RECOMP-Ext 0.2B 42.21 64.53 32.02 20.31 10.11 33.84 41.00 68.74 37.10 23.12 12.06 36.40
LEAN (Ours) 0.1B 45.37 68.82 42.94 27.38 13.00 39.50 47.96 74.24 49.63 34.36 16.98 44.64
Table 12: Token-level F1 results in five open-domain QA benchmarks.
moreevidencebyretainingadditionalcontent.Refiner,Com-
pAct,RECOMP-Ext,andRECOMP-Absexceedtheoracle’s
77.47%CRby3.41to10.35percentpoints,buttheirseman-
tic recall falls to55.46–75.11, indicating that the additional
reduction is obtained partly by discarding core evidence.
In contrast, Provence achieves the highest semantic re-
call among compressors at98.76, but with a substantially
lower CR of56.38%and a lowerSem F1of49.08, suggest-
ing that its recall is supported by greater retention rather
than more selective compression. LongLLMLingua shows
the same tendency more strongly, retaining high semantic
recall at only30.32%CR while also preserving the most
distractor content, with a noise recall of61.39. Conversely,
RECOMP-Absattainsthelowestnoiserecall,butitssemantic
recallof59.99suggeststhatsupportingevidenceisremoved
along with distractors.
LEAN closely matches the oracle operating point.
LEANachievesaCRof78.25%,only0.78percentagepoints
abovetheoracleandclosertoitscompressionbudgetthanany
baseline. At this near-oracle operating point, LEAN attains
the highest semantic precision and SemF1 among compres-
sors, reaching59.48and57.68, respectively. Its semantic
precision is also close to the oracle’s59.72. This shows that
LEAN converts a nearly identical compression budget into
substantiallymoreselectiveevidencepreservationthancom-
peting methods, rather than improving one metric through
excessive retention or aggressive deletion. LEAN reaches
thisoperatingpointwithonly6.9msoflatency,substantially
faster than all baselines.D.3 Threshold Ablation
To investigate whether the benefits of RL can be achieved
simplybyincreasingthedecisionthresholdoftheSFTmodel,
wecomparethresholdadjustmentwithRL-basedpolicyopti-
mization. While both approaches can increase compression,
thresholdadjustmentoperatesonthefixedsentencerelevance
scoreslearnedduringSFT,whereasRLdirectlyoptimizesthe
sentenceselectionpolicyfordownstreamanswerqualityand
compression. Specifically, we use the exact SFT checkpoint
that initializes RL and retain a sentence only ifp ij> δ.
We compare the default decision (δ= 0.5) with a higher
threshold(δ= 0.8),whileLEAN(SFT+RL)usesitsdefault
greedy decision.
Effectofthresholdadjustment.Table14showsthatsim-
ply increasing the SFT threshold achieves higher compres-
sion at a substantial cost to answer quality. At top-5, raising
δfrom0.5to0.8reduces the average F1 by1.74points,
whereas LEAN increases CR by9.65points with only a
0.46-pointreductioninF1.Thisadvantagepersistsattop-20,
where LEAN achieves a CR of92.97while largely preserv-
ing the answer quality of the SFT checkpoint.
More importantly, RL exhibits a different compression
behaviorfromthresholdadjustment.Althoughthresholdad-
justment induces the largest additional compression in NQ,
where answer quality deteriorates the most, RL increases
compression more conservatively in NQ and more aggres-
sivelyinHQAand2Wiki.Notably,LEANoutperformsSFT
(δ= 0.8) in EM, F1, and CR on 2Wiki at both retrieval
depths. These results suggest that RL does not merely make
theSFTselectionpolicymoreconservative,butinsteadmod-
ifiesitscompressionbehaviorinamannerbetteralignedwith

Method Size NQ TQA HQA 2Wiki MuSiQue
Top-5>1BCompAct 7B 88.81 [88.75, 88.87] 88.90 [88.84, 88.95] 89.43 [89.36, 89.50] 90.73 [90.67, 90.78] 88.89 [88.81, 88.98]
Refiner 7B 81.74 [81.39, 82.09] 84.19 [83.88, 84.49] 89.05 [88.80, 89.30] 91.71 [91.57, 91.84] 90.57 [90.26, 90.87]
LongLLMLingua 7B 47.83 [47.72, 47.94] 48.22 [48.13, 48.31] 47.37 [47.27, 47.46] 47.22 [47.14, 47.29] 48.43 [48.30, 48.55]
EXIT 2B 67.96 [67.71, 68.21] 74.81 [74.57, 75.05] 76.67 [76.36, 76.97] 81.89 [81.65, 82.12] 81.11 [80.75, 81.47]<1BRECOMP-Abs 0.8B 91.67 [91.63, 91.71] 93.52 [93.49, 93.55] 87.92 [87.77, 88.07] 89.34 [89.24, 89.44] 86.80 [86.62, 86.99]
Provence 0.4B 68.88 [68.53, 69.23] 70.78 [70.48, 71.07] 76.60 [76.24, 76.96] 80.73 [80.48, 80.98] 82.83 [82.40, 83.26]
RECOMP-Ext 0.2B 90.28 [90.21, 90.36] 90.70 [90.63, 90.78] 90.16 [90.08, 90.25] 90.11 [90.04, 90.18] 90.07 [89.97, 90.18]
LEAN (Ours) 0.1B 83.13 [82.90, 83.36] 86.33 [86.12, 86.53] 87.51 [87.28, 87.73] 92.68 [92.56, 92.80] 92.59 [92.36, 92.83]
Top-20>1BCompAct 7B 96.43 [96.40, 96.47] 96.55 [96.52, 96.58] 96.33 [96.29, 96.36] 96.60 [96.58, 96.63] 95.57 [95.53, 95.62]
Refiner 7B 89.92 [89.73, 90.11] 92.64 [92.49, 92.79] 95.84 [95.73, 95.95] 96.66 [96.60, 96.72] 95.15 [94.98, 95.32]
LongLLMLingua 7B 52.60 [52.57, 52.63] 52.50 [52.48, 52.53] 52.78 [52.75, 52.81] 52.84 [52.82, 52.87] 52.50 [52.46, 52.53]
EXIT 2B 72.12 [71.92, 72.31] 81.10 [80.92, 81.28] 85.37 [85.16, 85.59] 89.16 [89.01, 89.30] 85.64 [85.38, 85.91]<1BRECOMP-Abs 0.8B 97.88 [97.87, 97.89] 98.37 [98.36, 98.37] 96.88 [96.84, 96.92] 97.32 [97.29, 97.34] 96.63 [96.58, 96.68]
Provence 0.4B 74.36 [74.07, 74.64] 77.28 [77.05, 77.51] 83.09 [82.84, 83.34] 84.60 [84.43, 84.76] 85.36 [85.03, 85.68]
RECOMP-Ext 0.2B 97.58 [97.56, 97.60] 97.85 [97.84, 97.87] 97.64 [97.62, 97.66] 97.67 [97.65, 97.69] 97.62 [97.60, 97.65]
LEAN (Ours) 0.1B 88.05 [87.88, 88.20] 92.20 [92.08, 92.32] 94.34 [94.22, 94.44] 97.28 [97.23, 97.33] 95.54 [95.40, 95.68]
Table 13: Compression Rate with 95% confidence intervals. CR is a property of the compressor output and both readers share
theLlama-3tokenizer,soitisidenticalacrossthetworeaderblocksofTable1andthereaderaxisiscollapsedhere;onlytop-k
is resolved. All values in %.
MethodNQ TQA HQA 2Wiki Avg.
EM F1 CR EM F1 CR EM F1 CR EM F1 CR EM F1 CR
Top-5
SFT (δ= 0.5) 31.36 44.10 74.88 57.55 68.03 76.65 28.62 40.45 77.11 15.99 26.18 82.41 33.38 44.69 77.76
SFT (δ= 0.8) 27.86 39.96 91.36 57.09 67.11 89.89 27.47 39.40 89.33 15.33 25.33 92.12 31.94 42.95 90.67
LEAN (SFT+RL)30.91 43.48 83.13 57.07 67.55 86.33 28.20 40.11 87.51 15.85 25.79 92.68 33.01 44.23 87.41
Top-20
SFT (δ= 0.5) 32.13 45.68 80.79 58.76 69.56 84.18 30.52 42.61 87.03 18.08 28.43 90.76 34.87 46.57 85.69
SFT (δ= 0.8) 29.01 41.50 94.37 57.48 67.91 94.44 30.16 42.17 95.20 16.60 26.59 96.80 33.31 44.54 95.20
LEAN (SFT+RL)32.19 45.37 88.05 57.98 68.82 92.20 30.65 42.94 94.34 17.67 27.38 97.28 34.62 46.13 92.97
Table 14: Effect of raising the SFT keep thresholdδ(Llama-3.1-8B-Instruct reader). Avg. is the macro average over the four
benchmarks shown.
MethodShort rSem rSem pSem F1Noise rSNR CR
SFT (δ= 0.8) 55.42 63.1868.4750.2315.2047.9884.86
LEAN 71.47 79.6059.4857.6819.8559.7578.25
Table 15: QuoteSum evidence preservation under the raised
threshold.
downstream answer quality.
RL learns where to prune, not just how much.We fur-
ther examine whether the benefits of RL extend to evidence
preservation independently of the reader. As shown in Ta-
ble 15, although increasing the SFT threshold improves se-
mantic precision and reduces noise recall, it also substan-
tially reduces the retention of human-annotated evidence.
LEAN achieves considerably higher semantic recall (79.60
vs.63.18), semantic F1 (57.68vs.50.23), and SNR (59.75vs.47.98).
Taken together, these results suggest that the role of RL
is not merely to increase compression, which can also be
achievedthroughthresholdadjustment,buttooptimizewhat
should be preserved under compression.
D.4 End-to-End Latency
Since a compressor also affects the cost of the reader by
shortening its input, we further measure end-to-end (E2E)
latency, defined as the sum of compression and reader la-
tencyperquery.WeuseLlama-3.3-70B-Instructwithtop-20
retrieval, where the cost of the reader is the largest in our
setup. Reader latency is the wall-clock time of a batch of
500queriesdividedbythenumberofqueries,andcompres-
sionlatencyistakenfromTable1.Resultsareaveragedover
TQA, HQA and 2Wiki.
Figure 4 shows that the latency advantage of LEAN is

0 500 1,000 1,500 2,000
Amortized end-to-end latency (ms / query)CompActEXITRawRECOMP-AbsProvenceRECOMP-ExtLEAN (Ours)
// 9,1012,0431,488881516175133
Compressor
ReaderFigure 4: Amortized E2E latency under Llama-3.3-70B-
Instruct(top-20),averagedoverTQA,HQAand2Wiki.The
CompAct bar is truncated (//) for readability.
maintained end-to-end. LEAN requires 133ms per query,
the lowest among all measured methods: it is11.2×faster
than Raw and3.9×faster than Provence. Compression ac-
counts for only 21ms of this cost, so nearly all of the time
saved on the reader is retained. In contrast, EXIT and Com-
pAct are slower than Raw, as their compression overhead
outweighs the reduction in reader cost. RECOMP-Ext is the
closest method (175ms), but its average EM on the three
benchmarks is 34.90, compared to 43.10 for LEAN. LEAN
alsooutperformsProvence(41.49),soitsE2Eadvantageover
theselightweightcompressorsdoesnotcomeattheexpense
ofanswerquality.Notethatreaderlatencyismeasuredunder
batched serving, so it also reflects the limited concurrency
available for long inputs.

Method Size NQ TQA HQA 2Wiki MuSiQue
Llama-3.1-8B·Top-5>1BCompAct 7B 32.13 [31.17, 33.14] 57.65 [56.75, 58.57] 28.59 [27.55, 29.63] 16.44 [15.78, 17.10] 4.84 [4.26, 5.46]
Refiner 7B 31.21 [30.25, 32.20] 57.26 [56.34, 58.17] 27.83 [26.81, 28.85] 15.65 [15.01, 16.28] 4.43 [3.85, 5.03]
LongLLMLingua 7B 29.78 [28.83, 30.78] 58.22 [57.33, 59.14] 27.59 [26.58, 28.59] 17.16 [16.51, 17.83] 4.14 [3.58, 4.72]
EXIT 2B 30.88 [29.92, 31.87] 57.47 [56.56, 58.39] 28.63 [27.59, 29.64] 15.63 [15.00, 16.27] 4.88 [4.28, 5.50]<1BRECOMP-Abs 0.8B 31.93 [30.98, 32.96] 52.75 [51.83, 53.68] 24.62 [23.63, 25.60] 17.65 [16.98, 18.33] 4.76 [4.16, 5.38]
Provence 0.4B 32.11 [31.12, 33.10] 58.46 [57.57, 59.37] 27.28 [26.27, 28.31] 15.00 [14.38, 15.63] 4.36 [3.79, 4.94]
RECOMP-Ext 0.2B 33.00 [32.00, 33.98] 55.86 [54.95, 56.78] 23.65 [22.67, 24.63] 12.72 [12.14, 13.29] 4.30 [3.72, 4.88]
LEAN (Ours) 0.1B 30.91 [29.95, 31.91] 57.07 [56.15, 58.00] 28.20 [27.17, 29.21] 15.85 [15.21, 16.48] 4.41 [3.83, 4.99]
Llama-3.1-8B·Top-20>1BCompAct 7B 33.20 [32.24, 34.20] 58.11 [57.23, 59.04] 29.05 [27.99, 30.10] 17.24 [16.58, 17.90] 4.72 [4.12, 5.34]
Refiner 7B 27.85 [26.93, 28.80] 56.17 [55.25, 57.08] 26.67 [25.63, 27.68] 16.29 [15.66, 16.93] 4.45 [3.87, 5.05]
LongLLMLingua 7B 32.39 [31.40, 33.37] 60.54 [59.64, 61.43] 29.87 [28.83, 30.93] 19.92 [19.20, 20.63] 5.01 [4.39, 5.63]
EXIT 2B 31.77 [30.81, 32.75] 58.52 [57.63, 59.43] 30.32 [29.26, 31.36] 17.22 [16.57, 17.88] 5.75 [5.09, 6.41]<1BRECOMP-Abs 0.8B 32.57 [31.59, 33.55] 53.65 [52.72, 54.58] 25.56 [24.59, 26.56] 16.86 [16.21, 17.52] 4.51 [3.93, 5.11]
Provence 0.4B 32.95 [31.97, 33.92] 59.69 [58.81, 60.60] 28.95 [27.91, 29.98] 16.83 [16.18, 17.50] 5.48 [4.84, 6.14]
RECOMP-Ext 0.2B 31.54 [30.57, 32.52] 55.39 [54.49, 56.30] 22.48 [21.54, 23.42] 11.79 [11.24, 12.35] 3.64 [3.10, 4.18]
LEAN (Ours) 0.1B 32.19 [31.20, 33.18] 57.98 [57.08, 58.90] 30.65 [29.60, 31.69] 17.67 [17.00, 18.33] 5.96 [5.30, 6.62]
Llama-3.3-70B·Top-5>1BCompAct 7B 32.13 [31.18, 33.12] 61.17 [60.28, 62.09] 33.69 [32.59, 34.76] 22.65 [21.92, 23.39] 6.72 [6.04, 7.45]
Refiner 7B 31.30 [30.32, 32.28] 62.24 [61.34, 63.14] 33.69 [32.60, 34.76] 24.36 [23.61, 25.12] 6.16 [5.50, 6.87]
LongLLMLingua 7B 31.02 [30.04, 32.02] 63.24 [62.34, 64.15] 32.76 [31.67, 33.83] 22.58 [21.85, 23.31] 6.21 [5.52, 6.91]
EXIT 2B 32.02 [31.06, 32.99] 62.34 [61.44, 63.24] 34.14 [33.03, 35.22] 26.17 [25.41, 26.93] 6.79 [6.08, 7.51]<1BRECOMP-Abs 0.8B 31.91 [30.95, 32.92] 54.07 [53.15, 54.99] 27.24 [26.24, 28.24] 20.13 [19.42, 20.84] 4.96 [4.36, 5.59]
Provence 0.4B 33.55 [32.56, 34.54] 64.00 [63.11, 64.87] 33.17 [32.09, 34.23] 23.18 [22.45, 23.93] 6.00 [5.34, 6.68]
RECOMP-Ext 0.2B 32.65 [31.68, 33.64] 60.77 [59.87, 61.66] 28.20 [27.13, 29.21] 18.73 [18.04, 19.41] 5.79 [5.13, 6.45]
LEAN (Ours) 0.1B 32.02 [31.05, 32.98] 63.86 [62.96, 64.75] 34.65 [33.54, 35.73] 27.64 [26.86, 28.42] 6.97 [6.27, 7.70]
Llama-3.3-70B·Top-20>1BCompAct 7B 32.91 [31.94, 33.90] 61.23 [60.35, 62.14] 32.65 [31.56, 33.71] 22.41 [21.67, 23.13] 6.37 [5.67, 7.07]
Refiner 7B 29.10 [28.15, 30.07] 61.32 [60.43, 62.22] 31.84 [30.76, 32.91] 24.99 [24.25, 25.74] 6.52 [5.83, 7.22]
LongLLMLingua 7B 35.70 [34.70, 36.70] 67.39 [66.53, 68.26] 37.07 [35.95, 38.18] 28.36 [27.56, 29.16] 8.54 [7.78, 9.35]
EXIT 2B 34.53 [33.54, 35.55] 64.52 [63.63, 65.41] 35.81 [34.71, 36.91] 27.82 [27.05, 28.63] 7.67 [6.93, 8.44]<1BRECOMP-Abs 0.8B 32.42 [31.44, 33.42] 55.06 [54.14, 55.99] 28.16 [27.13, 29.17] 19.20 [18.50, 19.90] 4.94 [4.34, 5.56]
Provence 0.4B 35.65 [34.64, 36.69] 65.81 [64.94, 66.69] 34.22 [33.11, 35.33] 24.44 [23.69, 25.21] 7.82 [7.05, 8.59]
RECOMP-Ext 0.2B 30.83 [29.88, 31.80] 60.33 [59.44, 61.22] 26.90 [25.90, 27.90] 17.48 [16.82, 18.15] 4.74 [4.14, 5.36]
LEAN (Ours) 0.1B 33.57 [32.59, 34.57] 63.86 [62.97, 64.74] 36.88 [35.76, 37.96] 28.55 [27.77, 29.33] 7.88 [7.14, 8.67]
Table 16: Exact Match with 95% confidence intervals for every compressor cell of Table 1.