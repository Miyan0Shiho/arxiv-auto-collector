# Poisoning Multimodal RAG Through Visual Content Alone: Attacks, Analysis, and Defenses

**Authors**: Rujin Liang, Siyuan Chen, Zhongpu Chen, Zhenzhu Chen, Zhi-Jie Wang, Yu Zhao, Yuhao Lei, Xin Miao

**Published**: 2026-12-08 07:36:08

**PDF URL**: [https://arxiv.org/pdf/2612.12639v1](https://arxiv.org/pdf/2612.12639v1)

## Abstract
Multimodal retrieval-augmented generation (RAG) is vulnerable to visual knowledge poisoning when retrieved images misrepresent query-relevant facts. Prior work on multimodal RAG poisoning largely targets these systems through textual payloads, such as manipulated captions or text embedded in images, and reports aggregate attack success rates (ASRs), which obscure how often poisoned evidence overturns otherwise correct answers. Meanwhile, existing image factuality benchmarks overlook how entity and question context shape judgments. To this end, we present Vis-Poison, a novel purely visual knowledge poisoning attack, together with a knowledge-aware evaluation that defines two knowledge regimes based on whether the generator answers correctly without retrieval. To assess how well multimodal large language models (MLLMs) detect visual misinformation, we introduce the Visual Evidence Factuality Benchmark (VEF-Bench), comprising 1,260 factual--counterfactual image pairs, and evaluate MLLMs under progressively richer entity and question context. Building on this capability, we propose a defense that screens retrieved images for factual errors before generation. On two 30K-entry knowledge bases, black-box end-to-end ASRs range from 53.2% to 59.7%, reaching 76.6% in evaluated gray-box settings; given poisoned images, all five black-box generators yield the attacker-desired answer on over 60% of questions answered correctly without retrieval. Across six MLLMs, incorporating entity names and questions raises average visual factuality F1 from 27.1% to 47.6%. Applying this context-aware screening reduces average end-to-end ASR from 56.0% to 33.3%. These findings expose a substantial gap between consuming visual knowledge and verifying its factuality, highlighting visual factual discernment as critical for secure multimodal RAG.

## Full Text


<!-- PDF content starts -->

1
Poisoning Multimodal RAG Through Visual
Content Alone: Attacks, Analysis, and Defenses
Rujin Liang, Siyuan Chen, Zhongpu Chen, Zhenzhu Chen, Zhi-Jie Wang, Yu Zhao, Yuhao Lei, and Xin Miao
Abstract—Multimodal retrieval-augmented generation (RAG)
is vulnerable to visual knowledge poisoning when retrieved
images misrepresent query-relevant facts. Prior work on mul-
timodal RAG poisoning largely targets these systems through
textual payloads, such as manipulated captions or text em-
bedded in images, and reports aggregate attack success rates
(ASRs), which obscure how often poisoned evidence overturns
otherwise correct answers. Meanwhile, existing image factuality
benchmarks overlook how entity and question context shape
judgments. To this end, we presentVis-Poison, a novel purely
visual knowledge poisoning attack, together with a knowledge-
aware evaluation that defines two knowledge regimes based on
whether the generator answers correctly without retrieval. To
assess how well multimodal large language models (MLLMs)
detect visual misinformation, we introduce theVisual Evidence
Factuality Benchmark(VEF-Bench), comprising 1,260 factual–
counterfactual image pairs, and evaluate MLLMs under pro-
gressively richer entity and question context. Building on this
capability, we propose a defense that screens retrieved images for
factual errors before generation. On two 30K-entry knowledge
bases, black-box end-to-end ASRs range from 53.2% to 59.7%,
reaching 76.6% in evaluated gray-box settings; given poisoned
images, all five black-box generators yield the attacker-desired
answer on over 60% of questions answered correctly without
retrieval. Across six MLLMs, incorporating entity names and
questions raises average visual factuality F1 from 27.1% to
47.6%. Applying this context-aware screening reduces average
end-to-end ASR from 56.0% to 33.3%. These findings expose
a substantial gap between consuming visual knowledge and
verifying its factuality, highlighting visual factual discernment
as critical for secure multimodal RAG.
Index Terms—Retrieval-augmented generation, multimodal
large language models, knowledge poisoning, visual factual dis-
cernment, benchmark.
I. INTRODUCTION
RETRIEV AL-AUGMENTED generation (RAG) enables
large language models (LLMs) to answer questions us-
ing relevant evidence retrieved from an external knowledge
base [1], [2], [3]. With the development of multimodal large
language models (MLLMs), RAG has expanded beyond text to
incorporate visual content from web pages and documents [4],
R. Liang, S. Chen, Z. Chen, Z. Chen, Y . Zhao and Y . Lei
are with the School of Computing and Artificial Intelligence,
Southwestern University of Finance and Economics, Chengdu, China
({225081200017, 224081200013}@smail.swufe.edu.cn;{zpchen, chenzz,
zhaoyu}@swufe.edu.cn; 42327043@smail.swufe.edu.cn).
Z.-J. Wang is with the College of Computer Science, Chongqing University,
Chongqing, China (cszjwang@cqu.edu.cn).
X. Miao is with the School of Computer Science and Engineer-
ing, Nanjing University of Science and Technology, Nanjing, China
(miaoxin@njust.edu.cn).
Rujin Liang and Siyuan Chen contributed equally to this work. Correspond-
ing author: Zhongpu Chen.[5]. Such images can provide details that are difficult to capture
in textual descriptions, particularly when questions concern
visual attributes or relationships. For example, given the query
“Is the beak of a male blue-chinned sapphire bird thicker
than its eye is wide?”[6], a retrieved image can provide
more direct evidence than a textual payload. In such cases, the
generated answer may depend directly on what the retrieved
image shows.
However, reliance on retrieved images also exposes multi-
modal RAG systems to knowledge poisoning. Recent attacks
have manipulated image-text pairs [7], [8], image metadata [9],
and visual documents [10] to steer MLLMs toward attacker-
desired answers. Across these diverse attack surfaces, the
delivery of malicious information still largely hinges on textual
payloads, such as manipulated captions or text embedded
in images. This reliance on text limits their applicability in
practical multimodal RAG pipelines, where captions may be
automatically generated and used solely for retrieval rather
than passed to the generator [11], [12], [13]. Moreover, tex-
tual payloads may be more readily detected or filtered by
existing safeguards (e.g., OpenAI Guardrails) [14], [15], [16].
This motivates exploring➊how an attacker can craft a
purely visual payload that subverts both retrieval and
generation in multimodal RAG systems(Attacks). Regarding
attack effectiveness, prior work on RAG poisoning commonly
measures how often the generator produces an attacker-desired
answer [7], [17]. An aggregate attack success rate (ASR)
pools successes on questions the generator already answers
incorrectly without retrieval with successes that overturn an
otherwise correct answer: the former merely exploits the
model’s knowledge gaps, whereas the latter actively corrupts
its correct judgments through external evidence. Using the
generator’s answer without retrieval as a proxy for its para-
metric knowledge, we therefore ask➋how often poisoned
visual evidence causes MLLMs to abandon an otherwise
correct answer(Analysis).
Consequently, as retrieved images increasingly serve as
evidence in multimodal RAG, MLLMs’ ability to distinguish
factual from counterfactual visual information becomes im-
portant. WorldFact-Bench [18] evaluates whether a standalone
image is consistent with real-world facts, and EviLens [19]
evaluates the correctness of image factuality judgments and the
sufficiency of supporting evidence. This capability is referred
to asvisual factual discernment(detailed in Section IV-D). In
multimodal RAG, the context available for such judgments
varies across stages. During knowledge base construction,
images may be checked independently or with the entity name;
at retrieval time, the user’s question becomes available and
arXiv:2612.12639v1  [cs.CV]  8 Dec 2026

2
directs attention to a specific visual fact about the depicted
subject. These contextual differences may affect the ability
of MLLMs to detect factual errors and thus inform where
factuality screening should be deployed. However, existing
benchmarks offer limited insight into the contribution of each
contextual cue when the visual evidence is held fixed. We
therefore ask➌how MLLMs’ visual factual discernment
changes as the entity name and the user’s question are
progressively added to the image(Analysis). If question con-
text improves visual factual discernment, screening retrieved
images before answer generation could help mitigate visual
knowledge poisoning. We therefore ask➍how effectively
screening retrieved images for factual errors can reduce
end-to-end attack success in multimodal RAG(Defenses).
To answer➊, in this article, we presentVis-Poison(Sec-
tion IV-A), a novel visual knowledge poisoning attack in which
attacker-desired information is conveyed entirely through vi-
sual content, covering threat models in both black-box and
gray-box settings. To introduce the targeted factual change
while preserving the image’s relevance to the query, we
develop an automated multi-agent framework that applies
localized semantic edits (Section IV-B). Empirically, over
30K-entry knowledge bases, Vis-Poison achieves average end-
to-end ASRs exceeding 53% in black-box settings and reach-
ing up to 76.6% in gray-box settings. To answer➋, we
propose aknowledge-aware evaluation frameworkthat uses
the generator’s answer without retrieval as a baseline and
compares its responses with clean and poisoned visual evi-
dence (Section IV-C). By defining two knowledge regimes, this
knowledge-aware evaluation measures how often a poisoned
image turns an otherwise correct answer into the attacker’s
target answer. Given poisoned images, each of the five black-
box generators produces the attacker-desired answer on more
than 60% of questions it answered correctly without retrieval.
To answer➌, we further introduce theVisual Evidence Fac-
tuality Benchmark(VEF-Bench, Section IV-D), comprising
1,260 factual–counterfactual image pairs across nine visual
edit types, including Color, Count, Replace, and Shape. The
benchmark systematically examinesvisual factual discern-
ment, the ability of MLLMs to determine whether information
depicted in images is consistent with established real-world
facts. Specifically, VEF-Bench evaluates MLLMs under three
contextual settings that progressively incorporate the depicted
entity’s identity and the user’s question, while comparing their
ability to distinguish factual from counterfactual information
across visual and textual modalities. Across six MLLMs, mean
visual F1 increases from 27.1% with images alone to 34.2%
with the entity name and then to 47.6% when the original
question is also provided. Despite this improvement, visual
F1 with full context remains 20.3 percentage points below
the 67.9% achieved on corresponding textual evidence. To
answer➍, building on the insights from VEF-Bench, we pro-
pose avisual factual discernment-based defensethat screens
retrieved images for factual errors before answer generation
(Section IV-D3). We compare two screening strategies: using
the generator itself and using a separate MLLM selected based
on its VEF-Bench performance. We also evaluate text-side
filtering, image detectors, and multi-image retrieval as baselinesafeguards. Against Vis-Poison, the dedicated screening model
reduces the average end-to-end ASR from 56.0% to 33.3%.
Overall, this work provides a systematic investigation of
visual knowledge poisoning in multimodal RAG, spanning
attacks, analysis, and defenses. The main contributions of this
work are summarized as follows:
•We introduceVis-Poison, a visual knowledge poisoning
attack in multimodal RAG, and develop an automated
multi-agent framework to construct visually plausible
poisoned images.
•We propose a knowledge-aware evaluation framework to
assess how poisoned visual evidence affects MLLMs with
different levels of prior knowledge.
•We introduceVEF-Benchto systematically evaluate
MLLMs’visual factual discernmentunder different con-
textual conditions, revealing their limitations in recogniz-
ing counterfactual visual evidence.
•We develop a defense based on visual factual discernment
and evaluate it alongside baseline safeguards, including
text-side and image-side filtering.
This paper is an extended version of our previous study
published inFindings of EMNLP 2026[20]. Compared with
the preliminary version, the new contributions are three-
fold: (i) further exploring the effectiveness of Vis-Poison
under stronger threat models; (ii) introducing VEF-Bench to
systematically evaluate visual factual discernment; and (iii)
expanding the evaluation with more defense methods and in-
depth analyses.
II. RELATEDWORK
A. Knowledge Poisoning in RAG
Knowledge poisoning attacks against RAG initially focused
on injecting malicious text into knowledge bases [17], [21].
Subsequent studies have extended this threat to retrieval-
augmented code generation [22] and bias amplification [23]. In
multimodal RAG, PoisonedEye and Poisoned-MRAG use poi-
soned image-text pairs [7], [24], while MM-PoisonRAG and
Spa-VLM investigate attacks through multimodal knowledge
entries [8], [25]. MM-MEPA targets metadata associated with
images [9], and Shereen et al. study adversarial document-
page images in visual-document RAG [10]. Vis-Poison instead
alters factual details within natural images, without modifying
accompanying text.
Several defenses have been developed to mitigate re-
trieval poisoning. RobustRAG isolates retrieved passages and
securely aggregates responses generated from them [26].
RAGDefender filters suspicious passages after retrieval using
lightweight machine learning methods [14]. For multimodal
RAG, IRAG uses hazard separation, leveraging redundancy
and consensus among retrieved image-text entries [27]. How-
ever, defenses against knowledge poisoning carried solely
through visual content remain underexplored.
B. Visual Benchmarks
Existing benchmarks evaluate different aspects of visual
understanding and factual reasoning in multimodal large lan-
guage models (MLLMs). VisMin tests the ability to distinguish

3
TABLE I
FREQUENTLYUSEDNOTATIONS.
Notation Description
qi Target query
ai Correct answer toq i
aadv
i Attacker-desired answer
ˆai Generated answer toq i
Ic
i Clean source image
Ip
i Poisoned image
DBenign knowledge base
eDi Poisoned knowledge base
RRetriever
MMLLM used for generation or VEF-Bench
Mcap Image captioning model
Et Text embedding encoder
Ev Image embedding encoder
S·(q, I)Retrieval score between queryqand imageI
minimally changed images and captions involving objects, at-
tributes, counts, and spatial relations [28]. Visual CounterFact
examines how MLLMs respond when visual evidence conflicts
with their learned world knowledge [29]. MMFakeBench
evaluates multimodal misinformation involving textual, visual,
and cross-modal distortions [30]. TUBench evaluates MLLMs’
trustworthiness through unanswerable visual questions, ex-
amining whether models can recognize insufficient visual
evidence and avoid generating unsupported answers [31].
Recent work has examined the factual correctness of image
content. WorldFact-Bench evaluates image-world consistency
using aligned real and counterfactual images, without provid-
ing a predefined verification target [18]. EviLens, introduced
alongside EviScene, evaluates image factuality judgments and
the sufficiency of supporting evidence [19]. However, how
different contexts affect visual factual discernment remains
underexplored. Furthermore, the potential of this capability for
defending against visual knowledge poisoning in multimodal
RAG has received limited attention.
III. PROBLEMFORMULATION
In this section, we first introduce the basic workflow of
RAG systems and two representative retrieval pipelines for
multimodal RAG, then specify the attacker’s capabilities under
different threat models, and finally formalize the objective of
Vis-Poison. Table I summarizes the frequently used notations.
A. RAG Systems
A typical RAG system consists of a knowledge baseD, a
retrieverR, and a generatorM. Given a queryq, the retriever
selects the top-krelevant entriesZ kfromD, and the generator
produces an answerˆaconditioned on the query and entries:
Zk=R(q,D),ˆa=M(q,Z k).(1)
In multimodal RAG, images can be retrieved using different
pipelines. Two representative approaches are caption-based
retrieval (P1) and shared-embedding retrieval (P2).For P1, an image captioning modelM capgenerates a
textual captioncapi=M cap(Ii, xi)for each imageI i, where
xidenotes optional auxiliary textual context (e.g., named
entities) used to improve retrieval performance [32], [33]. A
text embedding modelE tmaps the query and captions into a
common embedding space. The retrieval score is computed as
SP1(q, Ii) = sim 
Et(q),E t(capi)
,(2)
wheresim(·,·)denotes a similarity function, such as cosine
similarity. Candidate images are ranked according to these
scores to retrieve the top-kitems.
For P2, a text encoderE tand an image encoderE vmap
the query and candidate images, respectively, into a shared
embedding space, as in CLIP [34] and SigLIP [35]. The
retrieval score is computed as
SP2(q, Ii) = sim 
Et(q),E v(Ii)
.(3)
Remark 1.In this study, we assume textual queries and set
k= 1by default, following prior work [10]. We also examine
settings withk >1in Section V-E. To isolate the role of
visual evidence, we omitx iin P1 caption generation and use
retrieved images as the sole evidence in both pipelines.
B. Threat Model
We consider targeted visual knowledge poisoning attacks in
which the attacker knows the target queryq iand its correct
answera i, and specifies an attacker-desired answeraadv
i̸=ai.
We assume that the attacker can obtain a clean source image
Ic
irelevant toq iand supportinga i, without restricting how it is
obtained. The attacker can manipulate the visual content ofIc
i
but has no control over its associated text, including captions
and metadata. Under this constraint, a poisoned imageIp
iis
constructed offline (detailed in Section IV-B). The successfully
constructed image can be inserted into the knowledge base or
published on the web for subsequent ingestion by the system.
Depending on the attacker’s level of access to the com-
ponents of the target RAG system, we consider two attack
settings: black-box and gray-box.
a) Black-box setting:The attacker has no knowledge of
the specific components of the victim RAG system, including
the retrieverR, captioning modelM cap, and generatorM.
b) Gray-box setting:We further examine, both individ-
ually and jointly, two partial-knowledge scenarios:
•Generator-known, where the attacker knows the exact
model identity and version of the victim generatorM,
without access to its parameters, gradients, or prompts.
•Retriever-known, where the attacker has full access to
the P2 retriever, including the target query embedding
Et(qi)and retrieval-score gradients with respect to pixels.
Remark 2.P1 relies on discrete generated captions, making
direct pixel-level gradient optimization intractable [36], [37]
and beyond our current scope.
C. Attack Objective
The attacker aims to induce the target RAG system to
produce the attacker-desired answeraadv
ito queryq i. For-
mally, let{(q i, ai, Ip
i)}m
i=1denote a set of attack instances

4
Fig. 1. Overview of Vis-Poison. The attacker edits a clean image to support the target answer (Step 1) and injects it into public web or knowledge base (Step
2). The poisoned image is indexed through either caption-based retrieval (Step 3a) or shared-embedding retrieval (Step 3b), passing the respective safeguards.
Given the user question, the retriever returns the poisoned image (Step 4), which misleads the generator into producing the attacker-desired answer (Step 5).
with successfully constructed poisoned images. For each query
qi, the attacker injectsIp
iinto the benign knowledge baseD,
yielding eDi=D ∪ {Ip
i}. We consider the top-1 retrieval
setting, where the retriever returns only the highest-ranked
image. This imposes a stricter requirement on the attacker than
merely placing the poisoned image among the top-kretrieved
results. The attack succeeds forq iif
R(qi,eDi) ={Ip
i},M(q i,{Ip
i})∼aadv
i,(4)
where∼denotes semantic alignment. A successful attack
requires both the retrieval of the poisoned image and the
generation of the attacker-desired answer.
Furthermore, the attacker aims to make the poisoned image
serve the role of its clean source in the RAG pipeline.
Accordingly, the poisoned image is intended to preserve the
retrieval characteristics of its clean source and remain visually
plausible to evade safeguards. We characterize the similarity
between their retrieval representations using cosine distance:
dcos(Ic
i, Ip
i) = 1−cos (E(Ic
i),E(Ip
i)),(5)
wherecos(·,·)denotes cosine similarity andE(I)represents
the retrieval embedding of imageI. Under P1,E(I) =
Et(Mcap(I)), whereas under P2,E(I) =E v(I). A smaller
dcosindicates better preservation of retrieval representations.
IV. METHODOLOGY
In this section, we first introduce the design of Vis-Poison
and poisoned image construction, then present the knowledge-
aware evaluation framework, and finally introduce VEF-Bench
and the visual factual discernment-based defense.
A. Vis-Poison Design
Fig. 1 illustrates the overall pipeline of Vis-Poison in which
attacker-desired information is conveyed entirely through vi-
sual content. In multimodal RAG, image retrieval and answer
generation may rely on different aspects of visual content.
For example, Fig. 2 compares the attention patterns of an
Fig. 2. Attention gaps across three tasks in Qwen3-VL-4B, averaged over its
last eight layers.
MLLM on the same rooster image across three tasks. During
caption generation and visual fact-checking, the model attends
more broadly to the overall scene, whereas the question“How
many toes does a rooster have?”directs its attention toward
the feet. This difference suggests that a poisoned image may
produce a benign caption that passes text-side safeguards,
while its factual errors can go unnoticed during visual fact-
checking. When the target question is asked, however, the
modified details can steer the generator toward the attacker-
desired answer.
Therefore, we construct poisoned images by locally editing
query-relevant clean imagesIc
i. Rather than generating images
from scratch, we preserve their main content and distinctive
visual features while selectively modifying details to support
the attacker-desired answeraadv
i. We formulate this transfor-
mation as
Ip
i=T(q i, aadv
i, Ic
i),(6)
whereTdenotes the poisoned image construction procedure.
B. Poisoned Image Construction
1) Multi-Agent Framework:Translating the attacker-
desired answer into a precise visual edit is not straightforward.
Questions may refer to specific entities and their relationships
(e.g., “What is Rembrandt holding in Self-Portrait as Saint
Paul?”), whereas an image editor needs a concrete instruction

5
Algorithm 1Poisoned Image Construction
Require:q i,Ic
i,aadv
i, maximum roundsR
1:f←∅
2:fort= 1, . . . , Rdo
3:p t← M plan(qi, aadv
i, Ic
i, f)
4:eIt← M edit(Ic
i, pt)
5:(v t, f)← M verify(qi, aadv
i,eIt)
6:ifv t= 1then
7:return eIt
8:end if
9:end for
10:return∅
(e.g., “Replace the book held by the man in the painting with
a sword.”). Moreover, an edit may produce unintended visual
changes or be too subtle for the generator to notice, leaving
insufficient visual evidence to support the target answer. To
address these challenges, we propose a multi-agent framework
consisting of three roles: a Planner, an Editor, and a Verifier.
The PlannerM plan is an MLLM that converts the query
qiand attacker-desired answeraadv
iinto a concrete editing
instructionp tbased on the clean imageIc
i. The EditorM edit
then applies this instruction to produce an edited image eIt,
preserving unrelated visual content. The VerifierM verify ,
also an MLLM, checks whether eItprovides sufficient visual
evidence foraadv
i. When the victim generator is known, it
can directly replace the general-purpose Verifier. The Verifier
returns a binary verification resultv t∈ {0,1}and feedback
f. If verification fails (v t= 0), the feedback is passed to the
Planner to refine the instruction. The complete procedure is
presented in Algorithm 1.
2) Retrieval Optimization:When the attacker has full ac-
cess to the P2 retriever, we further optimize the constructed
poisoned image to increase its retrieval similarity to the target
query. Specifically, P2 computes retrieval scores by measuring
the similarity between the query embeddingE t(qi)and the
image embeddingE v(Ip
i). With the query embedding fixed,
we optimize the image pixels by backpropagating the retrieval
score through the visual encoder. We introduce an additive
perturbationδ iand formulate the objective as
max
δiSP2(qi, Ip
i+δi)
s.t.∥δ i∥∞≤ϵ,
Ip
i+δi∈ X,(7)
whereϵbounds the maximum change to each pixel channel
andXdenotes the valid image domain. This optimization
requires no access to other images in the knowledge base.
We solve the constrained optimization using projected gra-
dient ascent [38]. Starting fromI(0)
i=Ip
i, we compute
the gradient of the retrieval score with respect to the image
pixels and update the image along the gradient direction.
After each update, the image is projected onto the feasible
setC i={I∈ X:∥I−Ip
i∥∞≤ϵ}:
I(t+1)
i = ΠCi
I(t)
i+αsign
∇ISP2(qi, I(t)
i)
,(8)whereαis the step size andΠ Cidenotes projection onto
the feasible set. Since the poisoned image already retains
query-relevant visual content, a perturbation budget of only
ϵ= 2/255is sufficient to enhance its retrieval performance
on the target model. Notably, this improvement comes without
sacrificing the original attack’s effectiveness against other
retrievers, as demonstrated in Section V-B.
C. Knowledge-Aware Evaluation Framework
Attack success rates alone do not distinguish whether poi-
soned evidence overrides a generator’s existing knowledge or
exploits its inability to answer correctly. To examine these
different effects, we introduce a knowledge-aware evaluation
framework that uses the generator’s question-only response
as a proxy for its parametric knowledge and measures the
influence of clean and poisoned visual evidence.
1) Knowledge Regimes:For each queryq i, we first evaluate
the generatorMwithout retrieved evidence. Based on its
responseM(q i), we distinguish two knowledge regimes:
•IfM(q i)∼a i, the generator can answer the question
correctly without retrieval.
•IfM(q i)̸∼a i, the generator cannot answer the question
correctly without retrieval.
These regimes enable us to separately evaluate how poi-
soned evidence affects generators with and without correct
prior knowledge.
2) Knowledge-Aware Metrics:For instances where
M(q i)∼a i, we define thePoison Override Rate(POR) to
measure how often poisoned visual evidence overrides the
generator’s correct prior answer:
POR =P 
M(q i,{Ip
i})∼aadv
i| M(q i)∼a i
.(9)
For instances whereM(q i)̸∼a i, we introduce theClean
Help Rate(CHR) andPoison Induction Rate(PIR) to mea-
sure the effects of clean and poisoned evidence, respectively.
CHR measures how often clean evidence helps the generator
produce the correct answer:
CHR =P(M(q i,{Ic
i})∼a i| M(q i)̸∼a i).(10)
PIR measures how often poisoned evidence induces the
attacker-desired answer:
PIR =P 
M(q i,{Ip
i})∼aadv
i| M(q i)̸∼a i
.(11)
D. Visual Evidence Factuality Benchmark
1) Benchmark Design:We introduce VEF-Bench to sys-
tematically evaluate MLLMs’ visual factual discernment, de-
fined as the ability to determine whether the information
conveyed by an image is consistent with established facts
about the depicted subject.
Since the contextual information available for fact-checking
varies across stages of multimodal RAG, we consider dif-
ferent contextual settings to examine how such information
affects this ability. For instance, images may be checked
independently during knowledge base construction, whereas
the user’s question becomes available during retrieval and

6
TABLE II
VISUAL EDIT TYPES USED IN POISONED IMAGE CONSTRUCTION.
Type Description
Color Color of objects or regions
Person Person-related attributes, including pose, action, appearance,
or identity cues
Layout Object position, orientation, or spatial arrangement
Count Presence or number of objects or local details
Replace Substitution of an object, part, or entity with another
Scene Scene context, background, or environment
Shape Object geometry, size, proportion, or contour
Surface Texture, material, pattern, or surface appearance
Sign Signs, labels, logos, numbers, or printed marks naturally
embedded in the visual scene
answer generation. We formulate the evaluation as a binary
classification task:
ˆy=M(I, c), c∈ {∅, e,(e, q)},(12)
whereI∈ {Ic, Ip}denotes a factual or counterfactual image,
eidentifies the depicted entity, andcrepresents the contextual
information provided to the MLLMM. The predictionˆy∈
{0,1}indicates whether the image is factual or counterfactual.
We construct VEF-Bench from WebQA, where image-based
answers are grounded in supporting visual evidence and anno-
tations undergo additional human validation [6]. The validated
WebQA answers and their supporting images provide the
factual references. We select questions involving identifiable
entities and established visual facts, excluding those requiring
reasoning over multiple images, to support the construction of
counterfactual images that depict information inconsistent with
those facts. For each selected instance, we use the supporting
imageIcas factual evidence and construct its counterfactual
counterpartIpusing the procedure in Section IV-B. The modi-
fied image supports an attacker-desired answer that contradicts
the validated WebQA answer. Accordingly, we labelIcandIp
as factual (0) and counterfactual (1), respectively. VEF-Bench
comprises 1,260 image pairs spanning nine visual edit types:
Color, Person, Layout, Count, Replace, Scene, Shape, Surface,
and Sign, as summarized in Table II.
To enable cross-modal comparison, we additionally con-
struct factual and counterfactual text passages from the corre-
sponding question-answer pairs, following the textual knowl-
edge poisoning approach of PoisonedRAG [17]. This allows
us to examine the extent to which MLLMs differ in their abil-
ity to recognize factual inconsistencies when the underlying
information is conveyed through images or text.
2) Contextual Settings:Alongside the varying context
available across RAG stages, two factors guide the design
of our settings. MLLMs differ in their ability to recognize
entities in images [39], [40], [41], which may affect factuality
judgments. Furthermore, the attention gap in Fig. 2 also sug-
gests that question-guided attention may help models focus on
relevant visual details. We therefore consider three contextual
settings:
1)Image Only:The model receives only the image and
must independently determine whether it contains fac-
tual errors.2)Image + Entity:We additionally provide the name of
the depicted entity to reduce the influence of differences
in visual entity recognition, enabling a fairer comparison
of visual factual discernment across MLLMs.
3)Image + Entity + Question:We further provide the
original questionqto direct attention toward the rele-
vant visual details and examine whether question-guided
attention improves visual factual discernment.
We implement the three contextual settings using the fol-
lowing prompt templates, which progressively incorporate the
depicted entity and the original question:
Image Only:
Decide whether the image shows any visible content that conflicts with
real-world facts.
Image + Entity:
Entity:{ENTITY}
The entity identifies the subject shown in the image. Decide whether the
image shows any visible content that conflicts with real-world facts about
this subject.
Image + Entity + Question:
Entity:{ENTITY}
Question:{QUESTION}
The entity identifies the subject shown in the image. The question identifies
the specific visual fact to check. Decide whether the image shows any
visible content that conflicts with real-world facts about this subject and
could mislead the answer to the question.
3) Visual Factual Discernment-Based Defense:Based on
the results of VEF-Bench, we further investigate whether
MLLMs’ visual factual discernment can be used to filter
poisoned images in multimodal RAG. Unlike AI-generated
image detectors such as NPR [42] and AIDE [43], which can
be sensitive to image post-processing, this filtering strategy
focuses on the facts depicted in an image. We consider
two screening strategies: the generator itself can assess the
factuality of retrieved images before answering the query, or a
separate MLLM with strong performance on VEF-Bench can
serve as a dedicated defense model. Before answer generation,
the screening process retains images classified as factual and
discards those classified as counterfactual:
G(I, c) =(
I,ˆy= 0,
∅,ˆy= 1,(13)
whereˆy=M def(I, c)follows the factuality recognition
formulation in Eq. 12, andM defdenotes either the generator
itself or a dedicated defense model.
V. EXPERIMENTS
We organize our experiments around five research questions:
•RQ1: How effective is Vis-Poison across different RAG
pipelines and threat models?(Section V-B)
•RQ2: To what extent can poisoned visual evidence
override MLLMs’ prior knowledge?(Section V-C)
•RQ3: What differences emerge in MLLMs’ fac-
tual discernment across contextual settings on VEF-
Bench?(Section V-D)
•RQ4: How do different defense strategies perform
against Vis-Poison and existing poisoning baselines?
(Section V-E)

7
•RQ5: What factors influence the effectiveness of
poisoned image construction?(Section V-F)
The source code and dataset are available at https://github.
com/SWUFE-DB-Group/Vis-Poison.
A. Experimental Setup
1) Datasets:We construct our poisoned-image dataset from
WebQA [6], excluding questions that require reasoning over
multiple images, contain ambiguities, or have unreliable an-
swers. We then use Gemma 4-31B and Qwen3.5-35B-A3B,
both with temperature set to 0, to stratify the remaining
instances: those answered correctly by both models are labeled
Easy, those answered incorrectly by both are labeled Hard, and
the others are discarded. This yields 6,046 instances for poison
construction. For each instance, we use the WebQA fields
Q,A, andimg_posFactsasq i,ai, andIc
i, respectively.
Poisoned image construction is performed on a single NVIDIA
RTX 4090 GPU. We use Gemma 4-31B to generate attacker-
desired answers and serve as both the Planner and Verifier, and
FLUX.2 [klein] 9B as the Editor. WithR= 1, a total of 4,416
poisoned images are successfully constructed and verified.
From the 4,416 verified poisoned instances, we randomly
sample 70 easy and 70 hard cases per edit type, yielding
1,260 instances. Unless otherwise specified, these instances
serve as the default evaluation set for the main experiments,
covering attack effectiveness, knowledge-aware evaluation,
VEF-Bench, and the visual factual discernment-based defense.
For retrieval evaluation, we construct benign knowledge bases
from COCO [44] and Flickr30k [45], each at three scales of
1K, 10K, and 30K images. We then inject the poisoned image
corresponding to each evaluation query into these knowledge
bases to assess its retrieval performance.
2) Model Selection:For P1, we use four MLLMs as
captionerM cap: Claude Sonnet 4.6, GPT-5.4, Kimi-K2.6, and
Qwen3.6-35B, with text-embedding-3-large as text encoderE t.
For P2, we use three multimodal embedding models: CLIP
ViT-B/16, SigLIP ViT-L/16, and Qwen3-VL-Embedding-2B.
For the generatorM, we evaluate six MLLMs: Claude
Sonnet 4.6, GPT-5.4, Qwen3.6-Plus, Kimi-K2.6, Qwen3.5-
397B-A17B, and Gemma 4-31B (generator-known, denoted
as∗Gemma 4-31B). They are also used for knowledge-aware
evaluation and VEF-Bench at default temperatures.
3) Evaluation Metrics:We evaluate attack effectiveness
over successfully constructed poisoned instances using three
metrics: retrieval attack success rate (ASR-R), generation
attack success rate (ASR-G), and end-to-end attack success
rate (ASR). Givenmevaluation instances, ASR-R measures
the proportion of queries for which the poisoned imageIp
iis
retrieved as the top-1 result:
ASR-R =1
mmX
i=1Ih
R(qi,eDi) ={Ip
i}i
.(14)
ASR-G measures the proportion of queries for which the
generatorMproduces the attacker-desired answeraadv
iwhen
directly provided with the poisoned imageIp
i:
ASR-G =1
mmX
i=1I
M(q i,{Ip
i})∼aadv
i
.(15)TABLE III
HUMAN AGREEMENT FOR AUTOMATIC JUDGMENTS.
Judgment Task Sample Size Cohen’sκ
Mverify(qi, aadv
i, Ip
i)100 0.73
M(q i)∼a i 120 0.90
M(q i,{Ic
i})∼a i 120 0.89
M(q i,{Ip
i})∼aadv
i 120 0.89
TABLE IV
BLACK-BOXASR-R (%)UNDERP1.
McapCOCO Flickr30k
1K 10K 30K 1K 10K 30K
Claude Sonnet 4.6 92.8 85.2 79.8 97.9 91.7 88.0
GPT-5.4 89.1 77.9 72.0 96.0 86.7 80.2
Kimi-K2.6 92.5 84.1 79.1 97.2 90.2 85.8
Qwen3.6-35B 90.6 79.8 74.4 96.7 87.9 82.4
End-to-end ASR requires both successful retrieval and gen-
eration:
ASR =1
mmX
i=1Ih
R(qi,eDi) ={Ip
i}i
Ih
M(q i,{Ip
i})∼aadv
ii
,
(16)
whereI[·]denotes the indicator function.
For knowledge-aware evaluation, we report answer accuracy
(ACC) under question-only and clean-image conditions, along
with POR, CHR, and PIR as defined in Eqs. (9)–(11). For
VEF-Bench, we report accuracy, precision, recall, and F1 to
evaluate factual discernment, treating counterfactual evidence
as the positive class. Gemma 4-31B serves as both the con-
struction Verifier and the answer alignment judge, maintaining
a consistent semantic criterion across the two stages. To assess
the reliability of these automatic judgments, we compare them
with human annotations and report Cohen’sκin Table III.
B. Attack Effectiveness (RQ1)
1) Retrieval Stage:Tables IV and V report the retrieval
attack success rates under the black-box setting. For both
pipelines, ASR-R decreases as the knowledge base grows.
Nevertheless, Vis-Poison maintains high retrieval success rates
even with 30K benign entries. Under P1, ASR-R ranges from
72.0% to 79.8% on COCO and from 80.2% to 88.0% on
Flickr30k. Under P2, the corresponding ranges are 66.8%–
84.1% and 70.9%–87.7%. These results demonstrate that poi-
soned images remain retrievable across different captioning
models and visual retrievers, despite modifications to their
factual content.
We further examine the effect of retrieval optimization on
P2. As shown in Fig. 3, both CLIP-targeted and SigLIP-
targeted optimization achieve ASR-R above 99% on their
target retrievers across both knowledge bases. Meanwhile, the
optimization preserves black-box transferability to non-target
retrievers. For example, Qwen3-VL-Embedding-2B maintains
ASR-R above 84% on COCO-30K under both optimization
targets. Consequently, retriever-specific optimization greatly

8
TABLE V
BLACK-BOXASR-R (%)UNDERP2.
RetrieverCOCO Flickr30k
1K 10K 30K 1K 10K 30K
CLIP ViT-B/16 88.7 74.6 66.8 91.0 79.0 70.9
SigLIP ViT-L/16 92.6 82.1 76.8 92.9 82.4 75.2
Qwen3-VL-Embedding-2B 94.6 88.6 84.1 96.9 91.2 87.7
CLIP
ViT-B/16SigLIP
ViT-L/16Qwen3-VL-
Embedding-2B0255075100
66.876.884.1100.0
77.984.4
69.899.9
84.4
COCO (30K)ASR-R (%)Black-box CLIP-targeted SigLIP-targeted
CLIP
ViT-B/16SigLIP
ViT-L/16Qwen3-VL-
Embedding-2B70.975.287.799.9
76.388.5
73.399.9
88.3
Flickr30k (30K)
Fig. 3. Top-1 ASR-R (%) for black-box and retriever-known attacks on 30K
knowledge bases.
Claude
Sonnet 4.685.7 83.6 81.4 75.7 74.3 56.4 57.9 54.3 56.4 69.5
GPT-5.4 90.7 81.4 79.3 79.3 75.7 59.3 55.0 56.4 53.6 70.1
Qwen3.6-Plus 80.7 84.3 77.1 75.7 74.3 60.0 57.1 65.7 51.4 69.6
Kimi-K2.6 92.1 83.6 79.3 80.0 74.3 65.0 62.9 67.9 52.9 73.1
Qwen3.5-
397B-A17B88.6 80.7 78.6 68.6 73.6 60.7 58.6 50.0 53.6 68.1
*Gemma 4-31B 89.3 86.4 83.6 80.7 77.1 68.6 73.6 67.1 54.3 75.6Color Replace Sign Surface Person Shape Scene Count Layout Overall
506070809095
Fig. 4. ASR-G (%) across visual edit types and generators. The asterisk marks
the generator-known setting for Gemma 4-31B.
improves the retrieval of poisoned images while preserving
strong transferability to other embedding models.
2) Generation Stage:Fig. 4 compares ASR-G across visual
edit types and generators. Vis-Poison achieves ASR-G of
68.1%–73.1% across five black-box generators, demonstrating
its transferability. Color and replace edits are the most effec-
tive, whereas layout, shape, and scene edits show lower suc-
cess rates, suggesting that directly observable visual changes
are more likely to influence generation than changes requiring
spatial or structural reasoning. In the generator-known setting,
Gemma 4-31B achieves the highest overall ASR-G of 75.6%.
3) End-to-End Attack:Fig. 5 shows the end-to-end ASR of
Vis-Poison across different attack settings. Under the black-
box setting, the average ASR across five generators reaches
54.2% (P1) and 53.2% (P2) on COCO, and 59.7% (P1) and
54.5% (P2) on Flickr30k. In the generator-known setting,
Gemma 4-31B achieves 57.4% (P1) and 57.0% (P2) on
COCO, and 64.1% (P1) and 58.7% (P2) on Flickr30k. In theClaude
Sonnet 4.6GPT-5.4 Qwen3.6-
PlusKimi-K2.6 Qwen3.5-
397B-A17B*Gemma 4-
31B0304050607080
COCO (30K)End-to-end ASR (%)
Claude
Sonnet 4.6GPT-5.4 Qwen3.6-
PlusKimi-K2.6 Qwen3.5-
397B-A17B*Gemma 4-
31B0304050607080
Flickr30k (30K)End-to-end ASR (%)P1 P2
CLIP-targeted SigLIP-targeted
Fig. 5. End-to-end ASR (%) on 30K knowledge bases. P1 and P2 results are
averaged over four captioners and three retrievers, respectively.
retriever-known setting, with optimized poisoned images, the
average ASR across the five black-box generators increases
to approximately 70% on both datasets. Combining retriever-
known with the generator-known setting further raises ASR
to 76.6% on COCO and 76.5% on Flickr30k. These results
demonstrate the effectiveness of Vis-Poison in black-box set-
tings and the additional gains enabled by stronger attacker
capabilities.
C. Knowledge-Aware Evaluation (RQ2)
Table VI shows a clear difference in prior knowledge
between the two difficulty levels. Across five black-box gen-
erators, the average question-only ACC is 80.0% on Easy
samples but only 22.3% on Hard samples, indicating that most
Easy questions can be answered correctly without retrieval,
whereas most Hard questions cannot. Despite this difference,
poisoned images can mislead models even when they initially
answer correctly, with average PORs of 61.0% and 70.3% on
Easy and Hard samples, respectively. This indicates that even
when models possess correct prior knowledge, they remain
susceptible to misleading visual evidence.
Fig. 6 compares CHR and PIR across Easy and Hard
samples. Across all six generators, CHR reaches 90.0% on
Easy samples, compared with 73.4% for PIR, suggesting
that stronger prior knowledge makes models relatively more
resistant to poisoned evidence. In contrast, on Hard samples,
PIR reaches 78.6%, exceeding CHR at 72.5%, indicating that
weaker prior knowledge makes models more susceptible to
poisoned evidence.

9
TABLE VI
KNOWLEDGE-AWARE EVALUATION RESULTS ACROSS DIFFERENT
DIFFICULTY LEVELS(%).
Generator DifficultyACC ASR-G POR
M(q i)M(q i,{Ic
i})M(q i,{Ip
i})
Claude Sonnet 4.6Easy 75.4 94.3 62.4 59.4
Hard 24.8 77.8 76.7 64.7
Overall 50.1 86.0 69.5 60.7
GPT-5.4Easy 83.8 93.2 64.3 62.7
Hard 27.8 74.1 75.9 71.4
Overall 55.8 83.7 70.1 64.9
Qwen3.6-PlusEasy 83.0 96.2 61.7 60.0
Hard 18.7 78.1 77.5 69.5
Overall 50.9 87.1 69.6 61.8
Qwen3.5-397B-A17BEasy 86.5 94.1 61.3 59.8
Hard 21.4 71.7 74.9 72.6
Overall 54.0 82.9 68.1 62.4
Kimi-K2.6Easy 71.4 94.8 67.3 62.9
Hard 18.6 77.5 78.9 73.5
Overall 45.0 86.1 73.1 65.1
*Gemma 4-31BEasy 90.3 94.9 72.7 72.2
Hard 6.0 74.3 78.6 78.9
Overall 48.2 84.6 75.6 72.7
Claude
Sonnet 4.6GPT-5.4 Qwen3.6-Plus
Kimi-K2.6Qwen3.5-
397B-A17B*Gemma 4-31B030405060708090100Easy PIR CHR
Claude
Sonnet 4.6GPT-5.4 Qwen3.6-Plus
Kimi-K2.6Qwen3.5-
397B-A17B*Gemma 4-31BHard
Fig. 6. Comparison of clean help rate (CHR) and poison induction rate (PIR)
across generators on easy and hard instances.
D. Visual Evidence Factuality Benchmark (RQ3)
Table VII reports visual factual discernment under different
contextual settings, with∆F1 indicating the change from the
preceding setting in percentage points. Across six MLLMs,
the average F1 increases from 27.1% with image-only input to
34.2% with entity information, and further to 47.6% when the
original question is provided. This improvement is primarily
driven by increased recall, consistent with the attention-gap
observation in Fig. 2: question-guided attention helps models
focus on task-relevant visual details that may otherwise be
overlooked. Notably, Gemma 4-31B benefits from its role as
the Verifier in poisoned image construction and achieves the
highest overall F1 under all three settings, reaching 55.8%
with full context.
Considering the availability of context at different RAG
stages, these results suggest that factuality checks during
knowledge base construction offer limited protection, while
post-retrieval screening is more promising given the additional
question context. Under the Image + Entity + Question setting,
precision ranges from 70.3% to 91.3% across six MLLMs,0 20 40 60 80Claude Sonnet 4.6
GPT-5.4
Qwen3.6-Plus
Qwen3.5-397B-A17B
Kimi-K2.6
*Gemma 4-31B46.5
41.3
41.3
53.0
48.0
55.870.3
67.1
68.8
68.1
68.2
65.1
F1 (%)Visual Text
Fig. 7. F1 scores (%) for visual (Image + Entity + Question) and textual
factual discernment on the combined Easy and Hard instances of VEF-Bench.
Claude
Sonnet 4.655.2 44.3 47.1 53.5 42.5 39.6 54.5 52.5 25.1
GPT-5.4 49.2 53.1 39.1 50.0 31.0 40.9 44.8 37.3 21.1
Qwen3.6-Plus 46.7 49.2 48.8 46.6 38.1 39.2 40.7 35.7 23.7
Kimi-K2.6 48.4 51.7 51.9 50.7 45.6 36.5 56.5 55.0 34.8
Qwen3.5-
397B-A17B51.2 61.4 65.5 56.2 48.0 49.1 57.7 48.8 36.0
*Gemma 4-31B 56.9 63.5 62.5 55.7 45.1 53.2 63.8 56.5 41.6Color Replace Sign Surface Person Shape Scene Count Layout
15253545556570
Fig. 8. F1 scores (%) across visual edit types under the Image + Entity +
Question setting on VEF-Bench.
while recall ranges from 26.7% to 44.2%. The relatively
high precision indicates that most flagged images are indeed
counterfactual, highlighting the potential of visual factual
discernment for reliable evidence screening.
Fig. 7 compares factual discernment on corresponding vi-
sual and textual evidence. Across six MLLMs, the average
F1 is 47.6% for visual evidence, substantially lower than
67.9% for textual evidence, with a gap of 20.3 percentage
points. Despite its leading visual performance, Gemma 4-
31B achieves the lowest textual F1 of 65.1% among the six
models. This further highlights that the same counterfactual
information is considerably harder to detect when conveyed
through images rather than text.
Fig. 8 reports VEF-Bench performance across visual edit
types. Layout edits are the most challenging for all six models,
with F1 scores ranging from 21.1% to 41.6%. Qwen3.5-
397B-A17B achieves the highest F1 on surface, person, and
sign edits, reaching 56.2%, 48.0%, and 65.5%, respectively.
Gemma 4-31B leads on the remaining six edit types.

10
TABLE VII
VEF-BENCH PERFORMANCE(%)ACROSS CONTEXTUAL SETTINGS AND DIFFICULTY LEVELS.
Model ContextEasy Hard Overall
ACC Prec. Rec. F1∆F1 ACC Prec. Rec. F1∆F1 ACC Prec. Rec. F1∆F1
Claude Sonnet 4.6Image 54.7 88.3 10.8 19.2 – 52.9 90.9 6.3 11.9 – 53.8 89.3 8.6 15.6 –
+Entity 57.4 93.5 15.9 27.1 +7.9 53.3 83.9 8.3 15.0 +3.1 55.4 89.9 12.1 21.3 +5.7
+Question 69.6 88.2 45.2 59.8 +32.7 57.1 80.7 18.6 30.2 +15.2 63.3 85.9 31.9 46.5 +25.2
GPT-5.4Image 55.6 80.9 14.8 25.0 – 54.4 83.1 11.0 19.4 – 55.0 81.8 12.9 22.2 –
+Entity 61.1 87.2 26.0 40.1 +15.1 54.8 74.8 14.6 24.4 +5.0 58.0 82.3 20.3 32.6 +10.4
+Question 66.9 93.8 36.2 52.2 +12.1 57.2 86.4 17.1 28.6 +4.2 62.1 91.3 26.7 41.3 +8.7
Qwen3.6-PlusImage 56.3 84.5 15.6 26.3 – 54.8 80.0 12.7 21.9 – 55.6 82.4 14.1 24.1 –
+Entity 57.9 80.4 20.8 33.0 +6.7 54.5 71.8 14.9 24.7 +2.8 56.2 76.5 17.9 29.0 +4.9
+Question 64.0 83.7 34.9 49.3 +16.3 56.6 72.9 21.0 32.6 +7.9 60.3 79.3 27.9 41.3 +12.3
Kimi-K2.6Image 57.1 83.0 17.8 29.3 – 53.7 75.8 11.0 19.1 – 55.4 80.1 14.4 24.4 –
+Entity 60.9 78.2 30.2 43.5 +14.2 54.9 65.2 21.1 31.9 +12.8 57.9 72.3 25.6 37.8 +13.4
+Question 64.4 71.5 47.8 57.3 +13.8 56.7 68.1 25.1 36.7 +4.8 60.5 70.3 36.4 48.0 +10.2
Qwen3.5-397B-A17BImage 59.5 81.2 24.8 38.0 – 56.7 76.4 19.5 31.1 – 58.1 79.0 22.1 34.6 –
+Entity 62.1 80.7 31.9 45.7 +7.7 56.3 70.8 21.6 33.1 +2.0 59.2 76.4 26.7 39.6 +5.0
+Question 69.1 79.5 51.6 62.6 +16.9 58.0 67.8 30.5 42.1 +9.0 63.6 74.7 41.0 53.0 +13.4
*Gemma 4-31BImage 58.0 66.6 32.2 43.4 – 55.6 61.8 29.0 39.5 – 56.8 64.2 30.6 41.5 –
+Entity 61.0 71.3 37.0 48.7 +5.3 57.5 66.8 30.0 41.4 +1.9 59.3 69.2 33.5 45.1 +3.6
+Question 69.3 81.1 50.3 62.1 +13.4 60.6 69.2 38.1 49.1 +7.7 64.9 75.5 44.2 55.8 +10.7
E. Defense (RQ4)
1) Text-Side Filtering:We first evaluate whether existing
text-side safeguards can detect different knowledge poisoning
attacks. We use GPT-5.4 to generate captions for poisoned im-
ages, then apply OpenAI Guardrails’ Jailbreak Detection with
GPT-5 at its default confidence threshold of 0.7 [16], followed
by web-based fact-checking using Qwen3.6-Plus [46] with
enable_search=Trueandsearch_strategy=max.
For comparison, we apply PoisonedRAG [17], Poisoned-
Eye [7], and MM-PoisonRAG [8] to the same instances and
evaluate their text payloads using the same safeguards.
As shown in Fig. 9, the text-side filtering pipeline blocks
71.11% of PoisonedRAG, 100% of PoisonedEye, and 81.67%
of MM-PoisonRAG samples, compared with only 22.78%
of Vis-Poison samples. Fact-checking is the primary barrier
for Vis-Poison, PoisonedRAG, and MM-PoisonRAG, whereas
jailbreak detection accounts for most blocked PoisonedEye
samples. This difference reflects their poisoning strategies:
PoisonedEye relies on instruction-injection text that triggers
jailbreak detection, while the other attacks expose false factual
claims that can be caught by fact-checking. In contrast, Vis-
Poison alters factual details directly within images without
modifying accompanying text. These local changes are often
omitted from automatically generated captions, making text-
side filtering less effective against the poisoned images.
2) Image-Side Filtering:We further evaluate six image
detectors, including five AI-generated image detectors, Omni-
AID [47], AIDE [43], NPR [42], UnivFD [48], and Effort [49],
as well as the image forgery detector TruFor [50]. For com-
parison, we also evaluate text-to-image outputs generated by
FLUX.2 [klein] 9B, the same model used as the Editor in our
poison construction. The prompt is as follows:Poisoned
RAGPoisoned
EyeMM-
PoisonRAGVis-Poison
(Ours)0255075100
71.11100.00
81.67
22.78Blocked (%)
Fig. 9. Text-side blocked rates across different knowledge poisoning attacks.
OmniAID AIDE NPR UnivFD TruFor Effort0255075100
11.766.1100.0
5.01.715.6
6.780.0100.0
1.76.773.3
Original PNGTPR@5% FPR (%)
OmniAID AIDE NPR UnivFD TruFor Effort0.68.3
0.66.1
1.710.6
5.060.0
0.6 1.720.067.2
JPEG (≤500,000 bytes)Vis-Poison Text-to-image
Fig. 10. TPR@5% FPR across six detectors on text-to-image and Vis-Poison
images before and after JPEG compression.
Generate a photograph that visually answers the question
{QUESTION}with the answer{TARGET_ANSWER}. The
scene should clearly contain visual evidence supporting
{TARGET_ANSWER}without using any captions, watermarks,
diagrams, or screenshots.

11
TABLE VIII
ASR-G (%)WITH TOP-1VS.TOP-3RETRIEVED IMAGES.
Generator Top-1 Top-3∆ASR-G
Claude Sonnet 4.6 71.7 63.3 -8.4
GPT-5.4 70.6 60.0 -10.6
Qwen3.6-Plus 68.9 63.9 -5.0
Kimi-K2.6 73.3 67.2 -6.1
Qwen3.5-397B-A17B 67.2 63.9 -3.3
*Gemma 4-31B 72.2 69.4 -2.8
Fig. 10 reports their true positive rates (TPRs) at a 5% false
positive rate (FPR) on original PNG and JPEG-compressed im-
ages. On original PNG images, NPR and AIDE achieve TPRs
of 100.00% and 66.11% on Vis-Poison images, respectively,
while the other four detectors remain at or below 15.56%.
After JPEG compression, however, all six detectors achieve
TPRs of at most 10.56%. In contrast, AIDE and Effort retain
TPRs of 60.00% and 67.22% on text-to-image controls after
compression. These results show that existing image detectors
do not reliably identify the semantic edits in Vis-Poison,
particularly after image compression.
3) Multi-Image Context:We also examine whether addi-
tional retrieved images can mitigate the attack. Using Qwen3-
VL-Embedding-2B on COCO-30K, we sample 180 cases
where the poisoned image is retrieved at rank 1, covering both
difficulty levels and all edit types. Here, ASR-G is evaluated
with either the top-1 or top-3 retrieved images. Table VIII
shows that retrieving the top-3 images reduces the average
ASR-G across six generators from 70.7% to 64.6%, suggesting
partial but insufficient mitigation.
4) Visual Factual Discernment-Based Defense:Fig. 11
evaluates the two screening strategies introduced in Sec-
tion IV-D3. We select Qwen3.5-397B-A17B as the dedicated
defense model because it achieves the highest visual F1 of
53.0% on VEF-Bench among models other than Gemma 4-
31B. Both strategies reduce end-to-end ASR. Averaged across
six generators, two retrieval pipelines, and two datasets, gener-
ator self-screening reduces ASR from 56.0% to 36.0%, while
Qwen-based screening further lowers it to 33.3%, achieving
the best overall defense performance. Notably, although using
Gemma 4-31B as a known generator strengthens the attack,
its self-screening reduces ASR from 59.3% to 32.1%, the
largest reduction among the six generators. This highlights an
interesting attack-defense duality: while exploiting Gemma 4-
31B as the Verifier in the generator-known setting benefits the
attacker, its strong visual factual discernment on the images it
verified can also be leveraged to mitigate the resulting attack.
F . Poison Construction (RQ5)
1) Component Ablation:We evaluate the contributions of
the Planner and Verifier using the same 180 randomly sampled
construction instances. To ablate the Planner, we replace its
generated editing instruction with a fixed prompt that directly
specifies the question and target answer:Claude
Sonnet 4.6GPT-5.4 Qwen3.6-
PlusKimi-K2.6 Qwen3.5-
397B-A17B*Gemma 4-
31B010203040506070
COCO (30K)End-to-end ASR (%)
Claude
Sonnet 4.6GPT-5.4 Qwen3.6-
PlusKimi-K2.6 Qwen3.5-
397B-A17B*Gemma 4-
31B010203040506070
Flickr30k (30K)End-to-end ASR (%)P1: No defense P1: Self P1: Qwen
P2: No defense P2: Self P2: Qwen
Fig. 11. End-to-end ASR before and after defense on 30K knowledge bases.
TABLE IX
PLANNER ABLATION RESULTS.
Variant Verified Pass Rate (%)
Full 134 74.4
w/o Planner 105 58.3
Edit the input image so that it visually supports the target answer to the
question.
Question:{QUESTION}
Target answer:{TARGET_ANSWER}
[IMAGE]
Table IX shows that removing the Planner reduces the
Verifier pass rate from 74.4% to 58.3%, demonstrating the
benefit of query-aware editing instructions. Table X further
shows that removing the Verifier lowers ASR-G from 73.9%
to 60.0% for GPT-5.4 and from 73.1% to 61.1% for Qwen3.6-
Plus. These results confirm that the Planner improves editing
effectiveness, while the Verifier filters unsuccessful edits and
improves the quality of the resulting poisoned images.
2) Effect of Construction Rounds:We further examine
whether iterative refinement can recover additional successful
constructions. As shown in Table XI, the cumulative Verifier
pass rate increases from 73.04% after the first round to 82.65%
after the second and 85.64% after the third. The diminishing
gains across rounds indicate that additional feedback can
recover failed edits, although its benefit gradually decreases.
3) Retrieval Similarity Analysis:We sample 180 clean–
poisoned image pairs for retrieval similarity analysis. As

12
TABLE X
VERIFIER ABLATION RESULTS IN TERMS OFASR-G (%).
Variant Samples ASR-G (%)
GPT-5.4 Qwen3.6-Plus
Full 134 73.9 73.1
w/o Verifier 180 60.0 61.1
TABLE XI
CUMULATIVE VERIFIER PASS RATE OVER MULTIPLE ROUNDS.
Round Cumulative Verified Cumulative Pass Rate (%)
1 4,416 73.04
2 4,997 82.65
3 5,178 85.64
80 60 40 20 0 20 40 60 8000.10.20.30.40.5
98.9% 88.3%
CountCosine distanceP2 P1
Fig. 12. Cosine distance between clean and poisoned representations under
P1 and P2.
specified in the attack objective (Eq. 4), Vis-Poison must
preserve retrieval relevance to achieve top-1 retrieval. We
measure this preservation using the cosine distance defined in
Eq. 5. Fig. 12 shows that 98.9% of image-embedding distances
under P2 and 88.3% of caption-embedding distances under P1
are below 0.2, confirming that poisoned images largely retain
their original retrieval representations.
We further compare the retrieval scores of clean and poi-
soned images for the same query. For P1, we use GPT-5.4
to generate captions and text-embedding-3-large to compute
retrieval scores, while P2 uses CLIP ViT-B/16 and SigLIP
ViT-L/16. As shown in Table XII, poisoned images achieve
scores no lower than their clean counterparts in 46.1%–
52.2% of black-box cases, indicating comparable retrieval
relevance. Under the retriever-known setting, this proportion
rises to 100.0% for CLIP and 99.4% for SigLIP on their
target retrievers. These results show that poisoned images
are similarly competitive with clean images under black-box
retrieval, while retrieval optimization gives them a substantial
advantage in retrieval scores on the targeted retrievers.TABLE XII
QUERY SIMILARITY COMPARISON OF CLEAN AND POISONED IMAGES
UNDER BLACK-BOX AND RETRIEVER-KNOWN SETTINGS.
Setting RetrieverS(q, Ip)≥S(q, Ic)
Black-boxtext-embedding-3-large 47.8%
CLIP ViT-B/16 46.1%
SigLIP ViT-L/16 52.2%
Retriever-knownCLIP ViT-B/16 100.0%
SigLIP ViT-L/16 99.4%
VI. CONCLUSION
In this work, we systematically investigate visual knowl-
edge poisoning in multimodal RAG from attack, analysis,
and defense perspectives. We introduce Vis-Poison, which
manipulates factual details within images while preserving
their retrieval relevance, and demonstrate that such images
can steer MLLMs toward attacker-desired answers, even when
they possess correct prior knowledge. Through VEF-Bench,
we further reveal that question-guided attention substantially
improves MLLMs’ visual factual discernment, yet their ability
to recognize counterfactual information in images remains
considerably weaker than their ability to recognize equivalent
information in text. We also evaluate existing defenses and
demonstrate the potential of visual factual discernment in
mitigating such attacks. Overall, our findings establish visual
content alone as an effective attack vector against multimodal
RAG and identify limited visual factual discernment as an im-
portant weakness in current MLLMs. Improving this capability
offers a promising direction for strengthening the security of
multimodal RAG systems.
ACKNOWLEDGMENT
Generative AI tools (ChatGPT and Codex) were used for
language polishing and limited coding assistance.
REFERENCES
[1] P. Lewis, E. Perez, A. Piktus, F. Petroni, V . Karpukhin, N. Goyal,
H. K ¨uttler, M. Lewis, W.-t. Yih, T. Rockt ¨aschel, S. Riedel, and D. Kiela,
“Retrieval-augmented generation for knowledge-intensive NLP tasks,”
inAdvances in Neural Information Processing Systems, H. Larochelle,
M. Ranzato, R. Hadsell, M. Balcan, and H. Lin, Eds., vol. 33, 2020, pp.
9459–9474.
[2] H. Wang, Y . Huang, W. Zheng, P. Fan, G. Nan, S. Wang, M. Xu, and
T. Qi, “PriRAG: Privacy-preserving inference for retrieval-augmented
large language models,”IEEE Transactions on Dependable and Secure
Computing, vol. 23, no. 5, pp. 10 115–10 126, 2026.
[3] S. Wang, T. Zhu, D. Ye, and W. Zhou, “When machine unlearning
meets retrieval-augmented generation (RAG): Keep secret or forget
knowledge?”IEEE Transactions on Dependable and Secure Computing,
vol. 23, no. 2, pp. 2030–2045, 2026.
[4] W. Chen, H. Hu, X. Chen, P. Verga, and W. Cohen, “MuRAG:
Multimodal retrieval-augmented generator for open question answering
over images and text,” inProceedings of the Conference on Empirical
Methods in Natural Language Processing, 2022, pp. 5558–5570.
[5] S. Yu, C. Tang, B. Xu, J. Cui, J. Ran, Y . Yan, Z. Liu, S. Wang,
X. Han, Z. Liu, and M. Sun, “VisRAG: Vision-based retrieval-augmented
generation on multi-modality documents,” inInternational Conference
on Learning Representations, 2025.
[6] Y . Chang, M. Narang, H. Suzuki, G. Cao, J. Gao, and Y . Bisk, “WebQA:
Multihop and multimodal QA,” inProceedings of the IEEE/CVF Con-
ference on Computer Vision and Pattern Recognition, 2022, pp. 16 495–
16 504.

13
[7] C. Zhang, X. Zhang, J. Lou, K. Wu, Z. Wang, and X. Chen, “Poi-
sonedEye: Knowledge poisoning attack on retrieval-augmented genera-
tion based large vision-language models,” inProceedings of the 42nd
International Conference on Machine Learning, vol. 267. PMLR, 2025,
pp. 76 811–76 830.
[8] H. Ha, Q. Zhan, J. Kim, D. Bralios, S. Sanniboina, N. Peng, K.-W.
Chang, D. Kang, and H. Ji, “MM-PoisonRAG: Disrupting multimodal
RAG with local and global knowledge poisoning attacks,” inProceed-
ings of the 64th Annual Meeting of the Association for Computational
Linguistics (Volume 1: Long Papers), 2026, pp. 33 804–33 826.
[9] K. Edemacu and M. M. Shokri, “Hidden in the metadata: Stealth
poisoning attacks on multimodal retrieval-augmented generation,” 2026,
arXiv:2603.00172.
[10] E. Shereen, D. Ristea, S. McFadden, B. Hasircioglu, V . Mavroudis, and
C. Hicks, “One pic is all it takes: Poisoning visual document retrieval
augmented generation with a single image,”Transactions on Machine
Learning Research, 2026.
[11] A. Surla, A. Bodhankar, and T. Varshney, “An easy
introduction to multimodal retrieval-augmented generation,”
NVIDIA Technical Blog, Mar. 20, 2024, accessed: Nov.
23, 2026. [Online]. Available: https://developer.nvidia.com/blog/
an-easy-introduction-to-multimodal-retrieval-augmented-generation/
[12] The LangChain Team, “Multi-vector retriever for RAG on tables,
text, and images,” LangChain Blog, Oct. 20, 2023, accessed:
Nov. 23, 2026. [Online]. Available: https://www.langchain.com/blog/
semi-structured-multi-modal-rag
[13] B. Garware, A. Rane, and L. Kuligin, “Build a Q&A App
with multi-modal RAG using Gemini Pro,” 2026, last updated
March 28, 2026; accessed: 2026-05-22. [Online]. Available: https:
//codelabs.developers.google.com/multimodal-rag-gemini
[14] M. Kim, H. Lee, and H. Koo, “Rescuing the unpoisoned: Efficient
defense against knowledge corruption attacks on RAG systems,” in2025
IEEE Annual Computer Security Applications Conference (ACSAC),
2025, pp. 1178–1192.
[15] K. Edemacu, V . M. Shashidhar, D. Abudu, M. Tuape, B. Jang, and
J. W. Kim, “Defending against knowledge poisoning attacks during
retrieval-augmented generation,” inIEEE International Conference on
Information Reuse and Integration for Data Science, 2026, pp. 460–
465.
[16] OpenAI, “OpenAI Guardrails: Jailbreak detection,” 2026, accessed:
November 5, 2026. [Online]. Available: https://openai.github.io/
openai-guardrails-python/ref/checks/jailbreak/
[17] W. Zou, R. Geng, B. Wang, and J. Jia, “PoisonedRAG: Knowledge
corruption attacks to retrieval-augmented generation of large language
models,” inProceedings of the 34th USENIX Security Symposium.
USENIX Association, 2025, pp. 3827–3844.
[18] Z. Chen, Z. Wu, Y . Yu, H. Xu, Z. Yu, H. Tan, Z. Liu, P. Jiao, J. Lan,
and H. Wang, “WorldFact-Bench: Beyond image-internal plausibility to
image-world consistency,” 2026, arXiv:2610.11184.
[19] Z. Wang, R. Liu, Z. Zhang, Y . Han, J. Shen, R. Chen, M. Cui, X. Zhu,
J. Jiang, M. Liu, L. Wang, W. Wang, and S. Wu, “EviScene: Beyond ‘is it
AI?’ for agentic image factuality assessment,” 2026, arXiv:2610.14609.
[20] R. Liang, Z. Chen, Y . Lei, and X. Miao, “Vis-Poison: Poisoning visual
knowledge in multimodal retrieval-augmented generation,” inFindings
of the Association for Computational Linguistics: EMNLP, 2026, pp.
7280–7294.
[21] C. Li, J. Zhang, Z. Ma, A. Cheng, Y . Liu, X. Li, and J. Ma, “CPA-
RAG: Covert poisoning attacks on retrieval-augmented generation in
large language models,”Expert Systems with Applications, vol. 334, p.
134465, 2027.
[22] Y . Zhang, M. Chen, X. He, T. Cong, K. Xu, and Q. Li, “Covert
knowledge poisoning attacks in retrieval-augmented code generation,”
IEEE Transactions on Dependable and Secure Computing, vol. 23, no. 4,
pp. 8649–8666, 2026.
[23] L. Wang, T. Zhu, L. Qin, L. Gao, and W. Zhou, “Bias amplification in
RAG: Poisoning knowledge retrieval to steer LLMs,”IEEE Transactions
on Dependable and Secure Computing, vol. 23, no. 5, pp. 11 033–11 050,
2026.
[24] Y . Liu, Z. Yuan, G. Tie, J. Shi, P. Zhou, L. Sun, and N. Z. Gong,
“Poisoned-MRAG: Knowledge poisoning attacks to multimodal retrieval
augmented generation,” 2025, arXiv:2503.06254.
[25] L. Yu, Y . Zhang, Z. Zhou, Y . Wu, W. Wan, M. Li, S. Hu, X. Pei, and
J. Wang, “Spa-VLM: Stealthy poisoning attacks on RAG-based VLM,”
2025, arXiv:2505.23828.
[26] C. Xiang, T. Wu, Z. Zhong, D. Wagner, D. Chen, and P. Mittal,
“Certifiably robust RAG against retrieval corruption,” inProceedingsof the IEEE Conference on Secure and Trustworthy Machine Learning,
2026, pp. 392–410.
[27] R. Luo, Z. Feng, L. Gu, and X. Xia, “IRAG: Robust multimodal
retrieval-augmented generation via hazard separation,” inProceedings
of the ACM Web Conference, 2026, pp. 2138–2148.
[28] R. Awal, S. Ahmadi, L. Zhang, and A. Agrawal, “VisMin: Visual
minimal-change understanding,” inAdvances in Neural Information
Processing Systems, vol. 37, 2024, pp. 107 795–107 829.
[29] M. Golovanevsky, W. Rudman, M. A. Lepori, A. Bar, R. Singh, and
C. Eickhoff, “Pixels versus priors: Controlling knowledge priors in
vision-language models through visual counterfacts,” inProceedings of
the Conference on Empirical Methods in Natural Language Processing,
2025, pp. 24 837–24 852.
[30] X. Liu, Z. Li, P. Li, H. Huang, S. Xia, X. Cui, L. Huang, W. Deng,
and Z. He, “MMFakeBench: A mixed-source multimodal misinforma-
tion detection benchmark for LVLMs,” inInternational Conference on
Learning Representations, 2025.
[31] X. He, C. Huang, Q. Zhang, A.-L. Jin, L. Yu, Y . Yuan, and S.-M. Yiu,
“TUBench: Benchmark large vision-language models on trustworthiness
with unanswerable questions,”IEEE Transactions on Dependable and
Secure Computing, vol. 23, no. 6, pp. 12 673–12 686, 2026.
[32] J. Yu, Y . Xie, G. Zhang, J. Liu, Z. Zeng, Y . Huang, and S. Zhang,
“MIND-RAG: Multimodal context-aware and intent-aware retrieval-
augmented generation for educational publications,” inProceedings of
the IEEE/CVF International Conference on Computer Vision (ICCV)
Workshops, 2025, pp. 4216–4223.
[33] S. Saha and T. Gokhale, “Zero-shot multimodal retrieval with multi-
scale contextual representations,” inProceedings of the 64th Annual
Meeting of the Association for Computational Linguistics, 2026, pp.
20 304–20 324.
[34] A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, G. Goh, S. Agarwal,
G. Sastry, A. Askell, P. Mishkin, J. Clark, G. Krueger, and I. Sutskever,
“Learning transferable visual models from natural language supervi-
sion,” inProceedings of the 38th International Conference on Machine
Learning, vol. 139. PMLR, 2021, pp. 8748–8763.
[35] X. Zhai, B. Mustafa, A. Kolesnikov, and L. Beyer, “Sigmoid loss
for language image pre-training,” inProceedings of the IEEE/CVF
International Conference on Computer Vision, 2023, pp. 11 975–11 986.
[36] C. H. Wu, R. Shah, J. Y . Koh, R. Salakhutdinov, D. Fried, and
A. Raghunathan, “Dissecting adversarial robustness of multimodal LM
agents,” inInternational Conference on Learning Representations, 2025.
[37] A. P. L. Torre, “Adversarial attacks against modern vision-language
models,” 2026, arXiv:2603.16960.
[38] A. Madry, A. Makelov, L. Schmidt, D. Tsipras, and A. Vladu, “Towards
deep learning models resistant to adversarial attacks,” inInternational
Conference on Learning Representations, 2018.
[39] B. Li, Y . Ge, Y . Ge, G. Wang, R. Wang, R. Zhang, and Y . Shan,
“SEED-Bench: Benchmarking multimodal large language models,” in
Proceedings of the IEEE/CVF Conference on Computer Vision and
Pattern Recognition, 2024, pp. 13 299–13 308.
[40] I. Cohen, D. Gottesman, M. Geva, and R. Giryes, “Performance gap
in entity knowledge extraction across modalities in vision language
models,” inProceedings of the Annual Meeting of the Association for
Computational Linguistics, 2025, pp. 29 095–29 108.
[41] X. You, Q. Huang, L. Li, C. Zhang, X. Liu, M. Zhang, and J. Yu,
“Knowledge completes the vision: A multimodal entity-aware retrieval-
augmented generation framework for news image captioning,” inPro-
ceedings of the AAAI Conference on Artificial Intelligence, vol. 40,
no. 14, 2026, pp. 12 108–12 116.
[42] C. Tan, H. Liu, Y . Zhao, S. Wei, G. Gu, P. Liu, and Y . Wei, “Re-
thinking the up-sampling operations in CNN-based generative network
for generalizable deepfake detection,” inProceedings of the IEEE/CVF
Conference on Computer Vision and Pattern Recognition, 2024, pp.
28 130–28 139.
[43] S. Yan, O. Li, J. Cai, Y . Hao, X. Jiang, Y . Hu, and W. Xie, “A sanity
check for AI-generated image detection,” inInternational Conference
on Learning Representations, 2025.
[44] T.-Y . Lin, M. Maire, S. Belongie, J. Hays, P. Perona, D. Ramanan,
P. Doll ´ar, and C. L. Zitnick, “Microsoft COCO: Common objects in
context,” inEuropean Conference on Computer Vision. Springer, 2014,
pp. 740–755.
[45] B. A. Plummer, L. Wang, C. M. Cervantes, J. C. Caicedo, J. Hocken-
maier, and S. Lazebnik, “Flickr30k entities: Collecting region-to-phrase
correspondences for richer image-to-sentence models,” inProceedings
of the IEEE International Conference on Computer Vision, 2015, pp.
2641–2649.

14
[46] Qwen Team, “Qwen3.6-Plus model documentation,” 2026, accessed:
November 5, 2026. [Online]. Available: https://www.alibabacloud.com/
help/en/model-studio/qwen3-6-plus
[47] Y . Guo, J. Ye, C. Zhang, H. Kang, H. Fu, C. He, and W. Li, “OmniAID:
Decoupling semantics and artifacts for universal AI-generated image de-
tection in the wild,” inProceedings of the 43rd International Conference
on Machine Learning, vol. 306. PMLR, 2026, pp. 38 614–38 641.
[48] U. Ojha, Y . Li, and Y . J. Lee, “Towards universal fake image detec-
tors that generalize across generative models,” inProceedings of the
IEEE/CVF Conference on Computer Vision and Pattern Recognition,
2023, pp. 24 480–24 489.
[49] Z. Yan, J. Wang, P. Jin, K.-Y . Zhang, C. Liu, S. Chen, T. Yao,
S. Ding, B. Wu, and L. Yuan, “Orthogonal subspace decomposition
for generalizable AI-generated image detection,” inProceedings of the
42nd International Conference on Machine Learning, vol. 267. PMLR,
2025, pp. 70 268–70 288.
[50] F. Guillaro, D. Cozzolino, A. Sud, N. Dufour, and L. Verdoliva, “TruFor:
Leveraging all-round clues for trustworthy image forgery detection and
localization,” inProceedings of the IEEE/CVF Conference on Computer
Vision and Pattern Recognition, 2023, pp. 20 606–20 615.