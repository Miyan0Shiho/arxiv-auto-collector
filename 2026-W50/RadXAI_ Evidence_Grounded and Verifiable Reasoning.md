# RadXAI: Evidence-Grounded and Verifiable Reasoning for Medical VLMs Using Radiology Data

**Authors**: Shahira K. C., Abhimanyu Prajapati, Sai Jagarlamudi, Sagar Bisht, Koleti Yashwanth Chowdary, C. Krishna Mohan

**Published**: 2026-12-09 01:22:26

**PDF URL**: [https://arxiv.org/pdf/2612.14150v2](https://arxiv.org/pdf/2612.14150v2)

## Abstract
Vision Language Models (VLMs) have extensive clinical applications, resulting in an increasing demand for medical VLMs. Despite their promising results, VLMs are susceptible to hallucinations that are clinically dangerous and poorly captured by text generation metrics. Retrieval augmented generation (RAG) helps in reducing hallucinations by incorporating relevant external knowledge during the autoregressive generation process. In this work, we use Visual RAG (VRAG) on the CheXpert Plus corpus with LLaVA 1.5-7B as the backbone, and measure hallucination directly through a controlled probing protocol. This framework takes an X-ray image as input to perform visual question answering (VQA) and medical report generation alongside mitigating hallucinations in the VLMs. LLaVA is first finetuned on frontal chest X-ray images paired with their raw reports, and then trained for VRAG. VQA test pairs are automatically constructed from the radiology reports, and three models are evaluated: a base model, a domain adapted model, and a VRAG finetuned model. All are evaluated under three retrieval conditions: no retrieval, VRAG retrieval, and a random-retrieval control. On CheXpert Plus, V-RAG finetuning with retrieval raises finding level precision from 0.549 to 0.844 and MCC from +0.159 to +0.472, corresponding to a reduction in the hallucination rate from 45.1% to 15.6%; the ordering no-retrieval < random < VRAG holds for both trained models on CheXpert Plus, MIMIC-CXR and IU X-Ray datasets. We found that retrieval relevance with visual grounding drives hallucination reduction. The generated reports are further grounded visually using MAIRA-2, which localizes the image region of each finding so that human evaluators can verify the reports in an interactive application we developed. We further use Reinforcement Learning with Verifiable Reward (RLVR) to reason about when retrieval is worth invoking.

## Full Text


<!-- PDF content starts -->

1
RadXAI: Evidence-Grounded and Verifiable
Reasoning for Medical VLMs Using Radiology
Data
Shahira K C,(Member, IEEE), Abhimanyu Prajapati, Sai Jagarlamudi, Sagar Bisht, Koleti Yashwanth Chowdary
and C Krishna Mohan,(Senior Member, IEEE)
Abstract—Vision Language Models (VLMs) have extensive
clinical applications resulting in an increasing demand for
medical vision language models (Medical VLMs). Despite the
promising results of VLMs, they are susceptible to hallucinations
that are clinically dangerous and also poorly captured by text
generation metrics. Retrieval augmented generation (RAG) helps
in reducing hallucinations by incorporating relevant external
knowledge during the autoregressive generation process. In this
work, we use Visual RAG (VRAG) on the CheXpert Plus
corpus with LLaV A 1.5-7B as the backbone, and measure
hallucination directly through a controlled probing protocol.
This framework takes an X-ray image as input to perform
visual question answering (VQA) and medical report generation
alongside mitigating hallucinations in the VLMs. LLaV A is
first finetuned on frontal chest X-ray images paired with their
raw reports, and then trained for VRAG. VQA test pairs are
automatically constructed from the radiology reports, and three
models are evaluated: a base model, a domain adapted model,
and a VRAG finetuned model. All are evaluated under three
retrieval conditions: no retrieval, VRAG retrieval, and a random-
retrieval control. On CheXpert Plus, V-RAG finetuning with
retrieval raises finding level precision from 0.549 to 0.844 and
MCC from +0.159 to +0.472, corresponding to a reduction in
the hallucination rate from45.1%to15.6%; the orderingno-
retrieval<random<VRAGholds for both trained models on
CheXpert Plus, MIMIC-CXR and IU X-Ray datasets. We found
that retrieval relevance with visual grounding drives hallucination
reduction. The generated reports are further grounded visually
using MAIRA-2. This localizes image regions corresponding to
individual findings, enabling human evaluators to interactively
verify the generated reports through an interactive application
we developed. To reduce the bias, we further do reasoning chains
using Reinforcement Learning with Verifiable Reward (RLVR),
enabling the model to do better reasoning to provide reliable and
fair answers.
Impact Statement—Recent research in VLMs focuses on health-
care applications for interpreting diagnostic images and reports
and hence reduce workload of radiologists and support faster
diagnosis. However, they can sometimes report findings that
are not part of the image input. Such errors are particularly
concerning in clinical applications and are not always reflected
in conventional text-generation metrics. In our experiments, the
baseline model hallucinated45.1%of its reported findings. To
This work has been submitted to the IEEE for possible publication.
Copyright may be transferred without notice, after which this version may
no longer be accessible.
Shahira K C, Abhimanyu Prajapati, Sai Jagarlamudi, Koleti
Yashwanth Chowdary, and C. Krishna Mohan are with the Indian
Institute of Technology Hyderabad, Hyderabad 502284, India
(e-mail: shahira.kc@prjt.cse.iith.ac.in; cs25mtech14022@iith.ac.in;
ai25mtech14002@iith.ac.in; co23btech11009@iith.ac.in; ckm@cse.iith.ac.in).
Sagar Bisht is with the Indian Institute of Science Education and Research
(IISER) Berhampur, Berhampur, India (e-mail: sagarb23@iiserbpr.ac.in).address this limitation, we introduce a visual grounding with
retrieval augmented generation framework that grounds the
model’s responses in similar X-ray images and their corre-
sponding reports. This approach reduced the hallucination rate
to15.6%and improved finding-level precision from 0.549 to
0.844 on CheXpert Plus. We observed similar improvements on
MIMIC-CXR and IU X-Ray datasets also. This research further
incorporates reinforcement learning with verifiable rewards to
encourage more reliable and evidence-based reasoning. Clinical
validation was done by developing an app and sharing it with
volunteer medical practitioners. In future, this approach could
serve as a second reader for radiologists, support chest X-ray
triage in understaffed hospitals, and improve access to radiology
expertise in rural and resource-constrained settings.
Index Terms—Adaptive Reasoning, Hallucinations, Medical
Images, Probing, VLMs, Reasoning, Visual Question Answering,
Visual Grounding
I. INTRODUCTION
Artificial Intelligence (AI) systems, especially Large Lan-
guage Models (LLMs) [1], have facilitated diverse healthcare
applications such as diagnostic reasoning, medical recommen-
dation, and report generation [2]. LLMs primarily focus on
autoregressive text generation in response to textual queries.
However, the image modality plays a crucial role in disease
detection. Thus, Vision Language Models (VLMs), which
integrate visual and linguistic capabilities, are increasingly
being explored for medical image analysis, enabling tasks
such as image interpretation, disease detection, abnormality
localization, and automated radiology report generation. This
has resulted in advancing research on Medical-VLMs (Med-
VLMs) [3], [2] models that are pre-trained on medical image
and text understanding, such as BiomedCLIP [4], MedGemma
[5], and Med-Flamingo [6]. These are trained on generalist
medical data drawn from scientific articles in National Insti-
tutes of Health (NIH), PubMed Central (PMC), as well as
clinical imaging archives and medical textbook corpora, rather
than on task-specific clinical datasets.
However, LLMs trained on generalized corpora often strug-
gle with medical tasks that demand specialized domain knowl-
edge [1]. This limitation stems from the difficulty in capturing
subtle clinical nuances. As a result, LLMs often do not
reason effectively in complex domain-specific scenarios, and
precise reasoning requires understanding semantically similar,
yet clinically distinct entities.
Over time, researchers have focused on improving the reli-
ability of Med-VLMs using various techniques including fine
arXiv:2612.14150v2  [cs.CV]  10 Dec 2026

2
(a) Med-VLMs hallucinate
chest X-rayQuestion
Is there cardiomegaly?
Radiologist report (truth)
“heart normal in size” → No
Base LLaVA, no retrieval
“Yes, the heart is enlarged.”
✗ finding claimed but not present
RadXAI, with retrieved cases
“No cardiomegaly.”
✓ grounded in similar real cases(b) RADXAI: retrieve, answer , then localize
queryCheXzero + FAISS
search CheXpert Plus
(image, report) pairs
+
top-3 retrieved cases + query image
LLaVA-1.5-7B + LoRA
reads 3 cases + query image
backbone frozengeneratesReport Findings
no cardiomegaly
clear lungsinput MAIRA2
visual grounding
findings + image → boxes
bounding
boxes(c) Relevance drives the gain
off random vrag
0.00.10.20.30.40.5
0.280.390.47
CheXpert Plus
in-distribution0.330.360.46
MIMIC-CXR
external0.180.270.35
IU X-Ray
external
Fig. 1. An illustration of(a)hallucination of VLM’s in radiology and it’s reduction through RADXAI. Without visual grounding, the baseline generates findings
that are not supported by the input image.(b,c)RADXAI retrieves clinically relevant reference cases and grounds the generated findings in corresponding
image regions, thereby producing a radiology report that is more consistent with the visual evidence.
tuning and Retrieval Augmented Generation (RAGs) [7]. Fine-
tuning adapts a foundation model to a specific downstream
task, but fine-tuned models are prone to confident halluci-
nations in domain-specific applications such as healthcare.
RAG-based methods, by contrast, are used for fetching the
information from external databases and augment it with
the responses generated by the LLMs. Despite it helps to
give external references during the inference stage to give
answers based on context, still it have some limitations in
itself. These models are prone to hallucinations, which are
critical in healthcare with answers not grounded based on
the visual inputs. In Mirage [8], the authors came to an
striking finding that VLMs produce confident responses even
when the input image is entirely absent. In critical medical
scenarios, such unsupported and fabricated outputs can result
in potentially fatal decisions. Motivated by these challenges,
our main contributions are as follows:
•We developed a frameworkRADXAI, for grounding
Med-VLM outputs with retrieved visual evidence, and
measure hallucinations through controlled entity probing
rather than text-similarity scores alone.
•Developedtest vqa, a hallucination benchmark across
three datasets: CheXpert Plus [9], MIMIC-CXR [10], and
Indiana University chest X-ray (IU X-Ray) [11]. It is
POPE-style [12] hallucination benchmark of automati-
cally constructed, per-image-balanced, semantically sib-
ling safeYes/Noquestions. It is evaluated with Matthews
Correlation Coefficient (MCC) and standard classification
metrics under the three different retrieval conditions.
•External benchmarking of the same protocol is done on
MIMIC-CXR and IU X-Ray, showing the effect is not
confined to the training distribution.
•We also conducted a systematic evaluation across subsets
of the CheXpert, MIMIC-CXR, and IU X-Ray datasets,
using F1, Precision, Recall, and Matthews Correlation
Coefficient (MCC) to assess both generalization quality
and reliability of the framework.
•RLVR approach is usedwhento retrieve via GRPO with
verifiable reward, to learn whether the retrieval is worthinvoking.
•In addition to the binary VQA evaluation, the findings
in the VRAG-generated reports were spatially grounded
using MAIRA-2 [13] and compared against the ground
truth.
We further validated the framework, by developing an
app and sharing through expert evaluation by medical
practitioners, who assessed 100 generated outputs for
the presence of hallucinated findings and the extent of
evidence grounding.
II. LITERATUREREVIEW
A. VLMs for Clinical Intelligence
The remarkable predictive performance of LLMs has given
rise to a new class of medical LLMs that are capable of
jointly reasoning over clinical images and text. BiomedCLIP
[4] employs contrastive image-text pretraining similar to CLIP
[14]. It is trained on PMC-15M image-text dataset from
scientific papers collected from PubMed Central (PMC). Med-
Flamingo [6] extended OpenFlamingo through continued pre-
training on medical publications and textbooks, targeting few-
shot visual question answering over interleaved image-text
sequences. Recently, MedGemma [5] by Google combined
a Gemma-3 based backbone with a domain tuned vision
encoder (MedSigLIP), trained across radiology, dermatology,
and pathology images. However, these models are trained on
literature corpora rather than fine-tuned for narrow clinical
tasks, and hence may fail to distinguish semantically over-
lapping clinical entities.
B. RAG for Medical LLMs
The pre-trained LLMs achieves SOTA results on fine tuned
downstreamed tasks, however still is challenging in spe-
cific knowledge intensive tasks like healthcare applications.
Retrieval Augmented Generation (RAG) [7] enhances the
answers generated by LLMs by incorporating information
fetched from an external database or knowledge bases that con-
tains medical documents, reports or electronic health records

3
(EHR) [3], [15]–[17]. RAG retrieves the top-kdocuments from
the knowledge base based on the similarity between the query
embeddings and the document embeddings. However, they
may struggle to adapt to complex and evolving medical cases.
In the work, [18] the authors lists the potential challenges,
for instance domain-specific nuances in Med-LLMs as med-
ical corpora contains specialized terminologies, or contextual
dependencies that general-purpose LLMs may misinterpret.
C. Reinforcement Learning from Human and AI Feedback
In recent years, the reasoning capabilities of LLMs have im-
proved significantly. This enhanced reasoning ability strength-
ens Retrieval-Augmented Generation (RAG), particularly for
queries that require multi-step retrieval and complex rea-
soning. Reinforcement learning (RL) has emerged as an ef-
fective approach for steering model behavior toward more
reliable and faithful outputs beyond architectural or RAG-
based methods [19]. RL optimizes model behavior by as-
signing rewards to desirable responses, thereby improving
reasoning and decision-making. Reinforcement Learning from
Human Feedback (RLHF) [20] trains a reward model us-
ing human preference judgments and subsequently optimizes
the policy against this learned reward signal. Reinforcement
Learning from AI Feedback (RLAIF) [21] was proposed as a
scalable alternative, replacing human preference annotations
with preferences generated by an LLM acting as a judge.
RLAIF has demonstrated performance comparable to RLHF
on tasks such as summarization and dialogue generation while
substantially reducing the cost of human annotation. More
recently, Reinforcement Learning with Verifiable Rewards
(RLVR) has gained attention as an alternative paradigm that
replaces subjective preference-based rewards with objective,
automatically verifiable reward signals. Instead of relying on
human or AI preference models, RLVR rewards responses
based on whether they satisfy predefined correctness criteria
or verifiable outcomes, making it particularly suitable for do-
mains where ground-truth answers or verification mechanisms
are available. This objective reward formulation encourages
models to produce more accurate and logically consistent
reasoning while avoiding biases inherent in preference-based
supervision. In medical question answering, AI-generated
and verifiable reward signals may therefore reduce human-
feedback bias while guiding models toward more reliable and
clinically faithful outputs.
III. METHODOLOGY
In this work, we construct a clinically grounded Visual
Question Answering (VQA) dataset for chest X-rays from
CheXpert Plus [9] to enable question answering and to produce
a reportr qfor a given query radiographx q. This dataset is
used for evaluating the amount of hallucination. As a first
step, we build an end-to-end pipeline that uses Qwen2.5-14B-
Instruct [22] to convert raw chest X-ray reports into structured
disease entities and binary Visual Question Answering (VQA)
pairs. The pipeline first extracts clinical entities from the raw
radiology reports and then deterministically constructs VQApairs from the extracted entities. We then finetune LLaV A-1.5-
7B [23] with LoRA [24] on the resulting dataset for medical
VQA. Following V-RAG [25], the model also receives similar
images and their reports retrieved from the training set. We
compare three settings: no retrieval, V-RAG retrieval, and
random retrieval. The random setting shows whether any gain
comes from relevant images or simply from extra context. We
also train a policy with Group Relative Policy Optimization
(GRPO) and verifiable rewards that learns, for each question,
whether retrieval is worth using. We use MAIRA-2 [13] to
locate the findings on the image, so that we can check whether
an answer is supported by a visible region. An overview of
the approach is as illustrated in Figure 2 and Figure 3.
IV. EXPERIMENTS
The base LLA V A results in hallucinations, which is at-
tributed to the fact that it lacks medical grounding. This is
because it was never trained on curated radiological data
with clinical supervision. To address this, we use Visual
Retrieval Augmented Generation (V-RAG) [25], which sup-
plies retrieved images and their reports as context. Here, we
reproduce and extend V-RAG on the CheXpert Plus corpus
with LLaV A 1.5-7B as the backbone and study hallucination
directly through a controlled entity probing protocol rather
than through text scoring alone. We adopt a three-stage model
progression that incorporates: (i)a base model (llava),(ii)
domain adapted model obtained by supervised finetuning on
CheXpert reports (llava domain), and(iii)a V-RAG model
obtained by further finetuning ofllava domainon a mixture of
retrieval-oriented multi-image tasks (llava vrag). All these are
evaluated under three retrieval conditions: no retrieval, V-RAG
retrieval, and a random control retrieval. The random control
is essential, as it separates the benefit of clinically relevant
evidence from the benefit of merely supplying additional con-
text. We evaluate all models with MCC, accuracy, precision,
recall, and F1 on CheXpert Plus, and test generalization on
MIMIC-CXR and IU X-Ray. Finally, medical experts review
100 model outputs to confirm that our scores agree with expert
judgment.
A. Data Preprocessing and Preparation
As the first step, we build a reproducible dataset preparation
pipeline whose input is the raw radiology reports written by
radiologists, and the output is a structured set of positive and
negative VQA samples. The loaded raw reports are filtered
for the frontal images only, and entities are extracted and
normalized. Entity extraction is done using Qwen2.5-14B
(Instruct, 4-bit quantized) [22] with a 16,384-token context
window, retaining only reports with at least two positive
entities.
The CheXpert Plus dataset comprises 223,462 unique pairs
of radiology reports and chest radiographs in 187,711 studies
of 64,725 patients. The image is used instead of the DICOM
and that contributes to the image-text pair. We formulated a
structured metadata and stable identifiers for each image-report
pair. The raw radiology reports are read into a table, and the
table column is used as the source for entity extraction.

4
1Dense retrieval 2Interleaved prompt 3Grounded generation
Query
chest radiograph xqCheXzero
image encoder
CLIP-style · CXR-pretrainedq
512-d
L2-normFAISS
IndexFlatIP
cosine sim. · top-k (k = 3)
CheXpert Plus
reference DB
(image, report) pairsfetch matching
cases from the
databaseTop-3 retrieved cases
+s1
similarity
+s2
similarity
+s3
similarity
ranked by cosine similarity
s1 ≥ s2 ≥ s3Each reference image is
followed by its report
image1
report1
verified findings
image2
report2
verified findings
image3
report3
verified findings
query image xq
placed last in the sequence
“Describe the findings
in the query image.”
Prompt template
Here are three images <image_1>,
<image_2>, <image_3> and their reports
<report_1>…<report_3>. Based on these
references, describe <query_image>.LLaVA_vrag
Vision encoder
encodes all 4 images
Projector → visual tokens
LLM decoder
self-attention LoRA
feed-forward LoRA
× N layers LoRA
attends jointly over
references + queryFINDINGS
IMPRESSIONGenerated report rq
grounded in real
neighbouring cases
evidence-supportedoriginal query image goes straight into the prompt
Fig. 2. The overall architecture for the V-RAG inference pipeline. The query radiograph is encoded with CheXzero into a 512-d vector and matched against
a FAISS index built from the CheXpert Plus reference database; the top-3 image report cases are placed in an interleaved multi-modal prompt (each reference
image followed by its verified report, with the query image placed last) and fed tollava_vrag, which generates a report grounded in real neighbouring
cases.
1Report from the V-RAG model
query X-ray
RadXAI (V-RAG)
LLaVA-1.5-7B + LoRA
+ 3 retrieved cases
Generated report2MAIRA-2 gives the boxes
Generated report
query X-ray
MAIRA-2
report + X-ray ----> bounding boxes
Bounding boxes
Pleural effusion (x ₁, y ₁ , x ₂ , y ₂ )
Lung opacity (x ₁, y ₁ , x ₂ , y ₂ )3Image with bounding boxes
Pleural effusion Lung opacity
illustrative boxes, not model output
Fig. 3. To assess visual grounding, the report generated by VRAG is
processed using MAIRA-2 to localize the corresponding findings through
bounding-box predictions.
The records are filtered by keeping valid CheXpert training
image paths, by removing the empty raw reports, and removal
of duplicates and unusable entries. The objective is to create
a high-quality candidate pool where each record has enough
clinical text for disease entity extraction for appropriate Named
Entity Recognition (NER) and VQA pipeline. The filtered
data frame is converted into a list of clean record dictionaries
and these records form a direct input to the Qwen-based
entity extraction stage. Qwen2.5-14B-Instruct (4-bit) is used
as the clinical entity extractor, operating over a fixed canonical
vocabulary of disease terms.
Clinical Entity Extraction and Normalization:We use the
pre-trained Qwen2.5/14B/Instruct model as a clinical entity
extractor. The model is prompted to extract entities under
a strict positive-only assertion rule to prevent cross-report
information leakage in the model’s output. To ensure the
extracted corpus is clinically informative, we retain only
reports yielding more than a minimum threshold of positive
entities (>= 2), targeting a curated set of positive rich image
report pairs. A controlled sanity checks are done to validate
extraction behavior (true positives, correctly ignored negations,
and handling of clinically supported uncertainty) prior to full-
scale extraction.
Raw extracted entities are normalized to merge lexicalvariants of the same clinical concept. For instance, tumor,
tumour, carcinoma is merged into a single canonical label, for
a consistent final vocabulary. This normalization is performed
to prevent VQA generation from rerunning and reinterpreting
the entity labels.
B. Deterministic VQA Pair Generation
Given the finalized, normalized entity set per report, we
construct binary VQA pairs using pure set-logic, with no LLM
involvement at this stage:
Positive pairs: for every entity in the entity list, we generate
a question of the form“Is there⟨entity⟩in this X-ray?”with
answerYes. Negative pairs: for an equal number of findings
absent from the report, we ask the same question with answer
No. Fig. 4 illustrates the VQA pair generation.
To prevent semantically ambiguous negatives, semantic-
sibling exclusion mechanism is done: entities that are clin-
ically near-synonymous with a present finding(e.g., pleural
effusion and loculated effusion; cardiomegaly and cardiac
enlargement)are excluded from the negative candidate pool
for that image. Rather than penalizing minor differences in
clinically equivalent terminology, this approach focuses on
the underlying clinical content, resulting in a fairer and less
ambiguous benchmark.
Each generated pair is assigned a stable identifier linking it
back to its source image and patient. The full positive/negative
pool is shuffled before being split and saved. A final validation
pass confirms field completeness, ID uniqueness, per-image
Yes/No balance, and that no LLM-derived free-text answers
leaked into the final dataset.
C. Domain Adaptation (llava domain)
Starting from LLaV A 1.5-7B, we perform supervised fine-
tuning (SFT) on approximately100,000(image, report) pairs
from CheXpert Plus exposing the model to the radiological

5
language. Finetuning uses Low-Rank Adaptation (LoRA) for
one epoch at learning rate5×10−5with a cosine schedule and
0.03warmup, updating only the injected low-rank adapters
while the backbone stays frozen, on an NVIDIA A100-SXM4-
40GB. The resulting model,llava_domain, understands
single chest radiographs (remains single image) and cannot
yet exploit reference cases. The evaluation is performed on a
held-out split on the curated VQA dataset as shown in Table
2 to 4 in the ablation studies.
D. Inference using VRAG
Retrieval is performed in an image embedding space. Each
database image is encoded with CheXzero [26], a CLIP-style
model contrastively pretrained on chest radiographs, yielding
a512-dimensionalL 2-normalised vector. Vectors are indexed
with FAISS [27] using an inner-product index, so that inner
product equals cosine similarity on normalised vectors. At
query time the query image is encoded with the same encoder
and thek=3nearest neighbours are retrieved; a self-leakage
guard removes any neighbour that shares the query’s patient
identifier or image key, so a case is never retrieved as its own
reference.
We select CheXzero through an encoder comparison that
measuresreport-levelretrieval quality: for each query we
retrieve by image similarity and then measure the cosine simi-
larity between the query’s report and the retrieved neighbour’s
report, where higher indicates a clinically more similar case.
Relative to a random floor and an oracle that retrieves the
most report-similar neighbour, CheXzero recovers more of
the available headroom than the alternative encoder we test,
BiomedCLIP [4], yet even the best encoder closes only≈8%
of the gap to the oracle, identifying retrieval quality as a
standalone bottleneck and a direction for future work.
E. VRAG Finetuning (llava_vrag)
We finetunellava_domainon a mixture of 33k
retrieval-oriented multi-image tasks [25] with LoRA for one
epoch (same optimiser settings), updating only the adapters
and distributing training across two GPUs. The resulting
llava_vragcan attend across several images and their
reports, closing the multi-image gap. At inference the full
system encodes the query with CheXzero, retrieves the top-3
cases, and feeds their images and reports with the query image
(placed last) tollava_vrag.
F . Thetest_vqaHallucination Benchmark Construction
Because scoring free-text hallucination directly is unre-
liable, we probe specific findings with a balanced binary
protocol in the POPE style [12]. Each item pairs an image with
a candidate finding (e.g. “consolidation”) and asks whether the
patient has it, with ground truth taken from the report. The
construction pipeline (Figure 4) is fully automatic: positive
findings are extracted from each report by a large language
model (Qwen2.5-14B [22]) performing constrained clinical
named-entity recognition against a fixed canonical finding list,
with explicit assertion and negation handling so negated and
Positive 
VQA  pairs 
X-Ray , ReportsFrontal images, Entity
Extraction, Normalization
Pre-processingQwen2.5-14B
Negative 
VQA  pairsFinal balanced  VQA  dataset
Fig. 4. Automatic construction of thetest_vqaprobing benchmark (
CheXpert Plus; MIMIC-CXR and IU X-Ray follow the identical pipeline).
Reports are loaded and filtered to frontal, non-empty, one-per-patient cases;
an LLM extracts and normalises positive findings; positive and semantic-
sibling-excluded negative Yes/No pairs are generated and balanced.
history-only findings are not extracted; a second model pass
normalises the raw entities to the canonical vocabulary. For
each retained image, positive questions are generated from its
present findings, and an equal number of negative questions are
sampled from findings absent in the report,excluding semantic
siblingsof present findings so a negative is never a paraphrase
of a finding the patient actually has. This yields a per-image-
balanced, sibling-safe probing set. We identically construct
three benchmarks: CheXpert Plus (6,940 questions / 1,000
images), MIMIC-CXR (7,088 / 1,000, of which 7,056 have
publicly available images)
G. Grounding
For each query we retrieve by image similarity and then
measure the cosine similarity between the query’s report and
the retrieved neighbour’s report, where higher indicates a
clinically more similar case as given in Section IV-D. To assess
visual grounding further, the report generated by VRAG is
processed using MAIRA-2 [13] to localize the corresponding
findings through bounding box predictions as given by figure
3. The predicted regions are then examined to verify whether
the reported abnormalities are supported by the visual evidence
in the input radiograph, and results are given in figure 5.
H. Metrics and Retrieval Conditions
Under this protocol a false “Yes” is exactly a hallucination
(a finding claimed but not present) and a false “No” is
a missed finding, so precision approximates one minus the
hallucination rate, and the Matthews Correlation Coefficient
(MCC) provides a robust summary of agreement with the
truth. We evaluate all three models under three retrieval
conditions: (i)off, query image only; (ii)vrag, the top-3
CheXzero/FAISS references; and (iii)random, three refer-
ences drawn at random from the database (additional context
of no particular relevance). Comparingvragagainstrandom
isolates the contribution of retrieval relevance from that of
extra context. For each of the nine configurations we report
Accuracy, Precision, Recall, F1 and MCC; ROUGE is reported
for completeness but, on single-word Yes/No answers.

6
I. Reinforcement Learning: When to Retrieve with GRPO
The three stage model progression discussed in the method-
ology treats retrieval as an external switch like a configuration
we set, not a choice the model makes. This is a limitation,
because retrieval is not free. Encoding the query, searching the
index and prepending three reference images inflates the visual
token budget. Hence we ask whether the model can learn
when retrieval is worth its cost, and optimize that decision
with Group Relative Policy Optimization (GRPO) [28].
Models:Both the policy and the reference are LLaV A-1.5-
7B with the V-RAG adapter. The backbone remains frozen
throughout and only the LoRA parameters are updated, giving
47M trainable parameters.
Data:The corpus comprises190,868chest radiographs
from CheXpert Plus, each paired with a parquet record car-
rying patient identifier, study number and the full radiologist-
written report. The retrieval index holds63,509studies em-
bedded with the CheXzero encoder and searched with FAISS
returning the topk=3neighbours for a given query.
We construct the RL dataset as follows. All patients ap-
pearing in the1,000-imagetest_vqaevaluation set are
removed from the63,509retrieval rows, so no question the
model trains on concerns a patient it will later be evaluated
on. From the remainder we sample8,000query images and
draw four questions per image; two with ground-truth answer
yesand two withno. This yields a per-image balanced set
of32,000examples. Each example is stored as one JSONL
record holding the query path, the queried entity, the ground-
truth answer, and the identifiers of its three FAISS neighbours:
{
"query_key": "patient00845/study1/view1_frontal.png",
"entity": "Cardiomegaly",
"gt": "yes",
"cached_refs": [
{"png_key": "patient10203/study2/view1_frontal.png",
"report": "PORTABLE CHEST: mild cardiomegaly..."},
{"png_key": "patient07188/study1/view1_frontal.png",
"report": "AP CHEST: heart normal in size..."},
{"png_key": "patient09033/study1/view1_frontal.png",
"report": "PA CHEST: Stable cardiomegaly..."}
]
}
Rollout structure:The rollout consists of three stages. In
Stage 1the policy receives the query image and the ques-
tion, together with an instruction to decide before answering
whether it needs to consult similar reference cases, and to
reply with exactly one ofRETRIEVEorANSWER NOW. We
parse this response into a binary indicator
z={︄
1,response begins withRETRIEVE,
0,otherwise.(1)
InStage 2the policy answers. Ifz=1, it is re-prompted
with the query image, the three retrieved radiographs and their
associated reports, and answersyesorno. Ifz=0, it answers
from the query image and the textual question alone.Stage 3
parses the answer and compares it against the ground truth,
giving a correctness indicatorc∈ {0,1}.TABLE I
REWARD UNDEREQ. 2FOR THE FOUR COMBINATIONS OF ANSWER
CORRECTNESScAND RETRIEVAL DECISIONz.
Correct (c) Retrieved (z) Reward (R)
1 0 +1
1 1 1−λ
0 0 0
0 1 −λ
Note that the fallback branch of Eq. 1 assignsz=0to any
malformed Stage-1 response. This makesANSWER NOWthe
default under parsing failure.
Reward:The reward couples answer correctness to an
explicit retrieval penaltyλ≥0. The reward computation is
as follows:
R=c−λz(2)
The table I enumerates the four outcomes. It rewards a correct
answer, charges a fixed toll for consulting the index, and is
indifferent betweenyesandnoerrors. Settingλ=0recovers
pure accuracy maximization and serves as our control.
a) Group-relative advantage ( ˆAg)::For each sampled
question we drawG=3independent rollouts{o 1, o2, o3}from
the current policy and score each with Eq. 2, givingR=
[R1, R2, R3]. GRPO dispenses with a learned value network
and instead normalizes within the group:
ˆAg=Rg−mean(R)
std(R) +ϵ, g= 1, . . . , G,(3)
withϵa small constant guarding the degenerate case in which
allGrollouts receive identical reward. That case is common
here: the action space is small enough that three rollouts
frequently agree, in which case ˆAg=0for allgand the step
contributes no gradient.
Objective:The sequence-level importance ratio is chosen
as in [29] and is given by :ϱ g=πθ(og|x, q)/π θold(og|x, q).
The policy is updated by maximising
J(θ) =E[︄
1
GG∑︂
g=1min(︂
ϱgˆAg,clip(ϱ g,1−ε,1+ε) ˆAg)︂]︄
−βD KL[πθ∥πref],
(4)
whereεis the clipping threshold andβcontrols drift
from the frozen reference. Only the LoRA parameters receive
gradient, so the memory footprint matches that of LoRA
finetuning. The training loop is as given by Algorithm 1 We
sample one question per step with replacement, performG=3
rollouts, and update. Metrics are logged every20steps and
checkpoints written every200, for3,000steps total. To trace
the accuracy–retrieval trade-off we launch five runs in parallel
withλ∈ {0.00,0.05,0.10,0.20,0.30}, intending to recover
a Pareto frontier over answer accuracy and retrieval rate.
V. RESULTS ANDABLATIONS
A. Setup
To validate the findings, all models are LoRA-adapted
variants of LLaV A-1.5-7B loaded in 4-bit precision with the

7
Algorithm 1GRPO training over the retrieval decision
Require:RL datasetD; policyπ θ; frozen referenceπ ref; penaltyλ;
group sizeG=3
1:fort= 1to3000do
2:Sample(x, q, y)∼ Dwith replacement
3:forg= 1toGdo
4:z g←DECIDE(π θ, x, q)▷Stage 1, Eq. 1
5:ifz g= 1then
6:K ←FAISSTOPK(x, k=3)
7:ˆy g←ANSWER(π θ, x, q,K)
8:else
9:ˆy g←ANSWER(π θ, x, q)
10:end if
11:c g←⊮[ˆy g=y]▷Stage 3
12:R g←cg−λz g
13:end for
14: ˆAg←(R g−mean(R))/(std(R) +ϵ)
15:θ←θ+η∇ θJ(θ)▷Eq. 4
16:iftmod 20 = 0then
17:log metrics
18:end if
19:iftmod 200 = 0then
20:save checkpoint
21:end if
22:end for
Unsloth runtime. Retrieval references are drawn from the fixed
CheXpert Plus V-RAG database in all settings, so the external
benchmarks measure cross-distributionquerygeneralization
with a common reference corpus. Inference is data parallel
across two NVIDIA T4 GPUs. For the external corpora we
exclude cases whose image is unavailable in the corresponding
public collection; the evaluated counts are6,940(CheXpert),
7,056(MIMIC-CXR) and3,076(IU X-Ray).
B. Main Results
The approach is evaluated using F1, Precision, Recall,
and Matthews Correlation Coefficient (MCC) as evaluation
metrics. Tables II, III and IV report all nine configurations on
the three benchmarks. All the findings are consistent across
the corpora.
1) V-RAG retrieval yields the best model.:Across all three
benchmarks,llava_vragwith V-RAG retrieval is the top-
performing configuration: MCC+0.472on CheXpert,+0.458
on MIMIC-CXR and+0.346on IU X-Ray, with high precision
(0.844,0.850,0.837respectively) which implies few false-
positive findings, the direct measure of hallucination.
a) Relevance, not context, drives the gain.:For both
trained models (llava_domain,llava_vrag) the MCC
ordering is monotone, off<random<vrag, on all
three benchmarks (e.g. CheXpertllava_vrag:+0.275<
+0.387<+0.472). Becauserandomsupplies the same
amount of additional context asvragbut without relevance,
the consistentvrag>randomgap shows that the improvement
comes from the clinical relevance of the retrieved cases,
not from extra context alone. The basellava, which was
never trained for multi-image reasoning, benefits from relevant
retrieval but can behurtby irrelevant context (on MIMIC-CXR
and IU X-Ray itsrandomMCC falls belowoff), underlining
that exploiting references is a learned capability supplied by
VRAG finetuning (llava_vrag).TABLE II
CHEXPERTPLUStest vqaRESULTS(IN-DISTRIBUTION,n=6940)SET
ACROSS THREE RETRIEVAL MODES(off,vrag,random).BESTMCCPER
MODEL IN BOLD.
Model Mode Acc Prec Rec F1 MCC
llavaoff 0.571 0.549 0.792 0.649 +0.159
vrag 0.609 0.604 0.633 0.618 +0.218
random 0.592 0.611 0.507 0.554 +0.187
llava_domainoff 0.530 0.516 0.946 0.668 +0.108
vrag 0.674 0.669 0.689 0.679 +0.349
random 0.631 0.646 0.579 0.611 +0.263
llava_vragoff 0.629 0.595 0.805 0.684 +0.275
vrag 0.720 0.844 0.541 0.659 +0.472
random 0.667 0.839 0.414 0.554 +0.387
TABLE III
MIMIC-CXRtest vqaRESULTS(EXTERNAL,n=7056).SET ACROSS
THREE RETRIEVAL MODES(off,vrag,random). BESTMCCPER MODEL IN
BOLD.
Model Mode Acc Prec Rec F1 MCC
llavaoff 0.607 0.575 0.822 0.677 +0.238
vrag 0.654 0.648 0.674 0.661 +0.308
random 0.588 0.618 0.460 0.528 +0.182
llava_domainoff 0.559 0.535 0.912 0.674 +0.167
vrag 0.696 0.691 0.707 0.699 +0.392
random 0.638 0.666 0.555 0.605 +0.280
llava_vragoff 0.661 0.640 0.736 0.685 +0.325
vrag 0.710 0.850 0.509 0.637 +0.458
random 0.650 0.842 0.370 0.514 +0.363
b) V-RAG trades recall for a large drop in halluci-
nation.:Relative to the modeoff, thevragconfiguration
ofllava_vragraises precision sharply (e.g. CheXpert
0.805→0.844; MIMIC0.736→0.850) while recall decreases
(e.g. CheXpert0.541; IU0.350): grounded in real neighbours,
the model becomes more conservative and answers“Yes”only
when the evidence supports it. Since a false“Yes”is the
clinically dangerous error, this precision-favouring shift is the
desired behaviour for hallucination reduction, though it comes
at the cost of more missed findings.
C. Retrieval-Quality Analysis
The encoder comparison shows CheXzero recovers only≈
8%of the report-similarity headroom to an oracle retriever,
with the alternative encoder lower still. Since retrieval quality
upper-bounds how useful the references can be, this identifies
the retriever rather than the generator as the primary remaining
bottleneck and motivates stronger CXR retrieval encoders as
future work.
D. Grpo Results and Retriever Collapse
Across all five settings ofλ, the retrieval rate decayed
to zero: the policy converged on emittingANSWER NOWfor
every question and never consulted the index. The control run
is what makes this informative. Atλ=0.00retrieval carries no
penalty whatsoever, so a policy that found retrieved evidence
useful would face no pressure to abandon it. Collapse under
λ=0therefore cannot be attributed to the cost term, and instead
indicates that retrieved references were, on balance, degrading

8
TABLE IV
IU X-RAYtest vqaRESULTS(EXTERNAL,n=3076).SET ACROSS THREE
RETRIEVAL MODES(off,vrag,random). BESTMCCPER MODEL IN BOLD.
Model Mode Acc Prec Rec F1 MCC
llavaoff 0.613 0.591 0.731 0.654 +0.232
vrag 0.626 0.670 0.498 0.571 +0.262
random 0.577 0.608 0.437 0.508 +0.161
llava_domainoff 0.515 0.508 0.987 0.670 +0.089
vrag 0.639 0.661 0.573 0.614 +0.281
random 0.598 0.612 0.532 0.569 +0.197
llava_vragoff 0.572 0.546 0.860 0.668 +0.176
vrag 0.641 0.837 0.350 0.493 +0.346
random 0.604 0.777 0.291 0.423 +0.266
TABLE V
REPORT-GENERATION QUALITY OFllava domainANDllava vrag.∆IS
THE ABSOLUTE GAIN;BOLDp-VALUES ARE SIGNIFICANT ATp <0.05,
AND†MARKSp <0.001.
Metricllava domain llava vrag∆p
Lexical & structural overlap
ROUGE-L 0.1941 0.2716+0.0775<0.0001†
Domain semantic alignment
CXR-BERTScore (F1) 0.5170 0.5365+0.01950.0185
Clinical entities and relations
RaTEScore 0.3992 0.4231+0.02390.0245
RadGraph-F1 (partial) 0.0674 0.0733+0.00580.5513
Clinical finding labels (CheXbert F1)
Micro, all 14 0.3323 0.3888+0.05650.0530
Macro, top 5 0.2960 0.3187+0.02260.5390
Macro, all 14 0.2295 0.2390+0.00940.7200
answer accuracy and the policy learned to avoid them because
they were misleading, not because they were expensive.
This is consistent with the encoder analysis of CheXzero.
The neighbours are selected by global image similarity, which
need not align with the presence or absence of the specific
entity a question asks about. Two radiographs can be close in
embedding space while disagreeing on cardiomegaly. Under
the fixed mode evaluation, the model has no choice but to
condition on such neighbours; given the option to decline, it
declines. We regard this less as a failure of GRPO than as a
second, independent measurement of the retrieval bottleneck,
arrived at by a different route.
We note two confounds that a stronger version of this exper-
iment should remove. First, the malformed-response fallback
in Eq. 1 makes non-retrieval the default, which biases the early
policy towardz=0before any learning occurs. Second, with
G=3and a four-valued reward, groups in which all rollouts
agree produce zero advantage and no gradient; the effective
number of informative updates is therefore well below3,000.
Whether retrieval collapse survives a larger group size, a
symmetric parse fallback and an entity-aware retriever remains
open.
E. Human Expert Evaluation
The model decides to use external retrieval, a decision
made by the GRPO. The hallucination rate reduces from
45.1% to 15.6% using our approach. To evaluate this further
we developed an app and shared the generated reports with
Fig. 5. MAIRA-2 localizes the corresponding findings in the retrieved report
helping to verify whether the reported abnormalities are supported by the
visual evidence in the input radiograph.
medical practitioners for review. We use MAIRA-2 [13] for
visually grounding of the image regions with reference to
the generated report. The radiologists can choose the rating
(accurate, acceptable and misleading) of the report comparing
with the areas of the bounding box marking formed by
MAIRA-2, as shown in Fig. 5. They are also given option
to give suggestions to improve the framework.
F . Limitations and Future Work
This work cannot be used as an alternative to radiologist,
however the first version of this framework helps us in miti-
gating hallucinations to an extend and also helps in evidence
based grounding. For report generation, retreival based on
VRAG significantly improves ROUGE-L, CXR-BERTScore
and RaTEScore over the domain-adapted baseline, whereas
clinical level accuracy given by CheXbert and RadGraph does
not improve significantly. In future we would like to extend
this work by improving cross alignment for improved visual
grounding and use of LLM as a judge as evaluator.
VI. CONCLUSION
In this work, we introduce RadXAI, a framework that
grounds a medical vision language model in retrieved chest
X-rays and their reports, and also measures hallucination by a
controlled probing that systematically compares no-retrieval,
random-retrieval, and clinically relevant retrieval conditions.
The framework uses Visual Retrieval Augmented Generation
on CheXpert Plus dataset with a LLaV A 1.5-7B backbone and
measures hallucination directly throughtest_vqabalanced
probing benchmark. V-RAG fine tuning with retrieval is the
strongest configuration on all three corpora,reaching MCC
+0.472 on CheXpert Plus and cutting the hallucination rate
from 45.1% to 15.6%. The monotone ordering off<random
<vrag shows the relevance of retrieval relevance. These

9
results add to the rapidly expanding field of hallucination
mitigation in VLMs. The empirical findings in this work shows
the retrieval relevance with visual grounding in hallucination
reduction. Further reasoning chains is done using RLVR and
grounding of the report using MAIRA-2 helps to localize the
image regions for visual evidence. This limitation drives us
to the future work to pursue re-ranking in the retriever and
visual grounding of generated findings by multi modal cross
alignment.
VII. ACKNOWLEDGEMENTS
We gratefully acknowledge Dr. Anjala Shirin, Dr. Arshad,
ESI Medical College, for their valuable support during this
work. We sincerely appreciate their time and assistance in
supporting our research for verifying the MAIRA-2 visual
grounding with the generated report.
We have used Claude (Anthropic) for language editing
and grammar correction of the manuscript. All AI-assisted
content was reviewed and revised by the authors, who take
full responsibility for the content of this article.
REFERENCES
[1] K. Singhal, S. Azizi, T. Tu, S. S. Mahdavi, J. Wei, H. W. Chung,
N. Scales, A. Tanwani, H. Cole-Lewis, S. Pfohlet al., “Large language
models encode clinical knowledge,”Nature, vol. 620, no. 7972, pp. 172–
180, 2023.
[2] I. Hartsock and G. Rasool, “Vision-language models for medical
report generation and visual question answering: a review,”Frontiers
in Artificial Intelligence, vol. 7, Nov. 2024. [Online]. Available:
http://dx.doi.org/10.3389/frai.2024.1430984
[3] X. Zhao, S. Liu, S.-Y . Yang, and C. Miao, “Medrag: Enhancing
retrieval-augmented generation with knowledge graph-elicited reasoning
for healthcare copilot,” inProceedings of the ACM on Web Conference
2025, 2025, pp. 4442–4457.
[4] S. Zhang, Y . Xu, N. Usuyama, H. Xu, J. Bagga, R. Tinn, S. Preston,
R. Rao, M. Wei, N. Valluri, C. Wong, M. P. Lungren, T. Naumann,
and H. Poon, “Biomedclip: a multimodal biomedical foundation model
pretrained from fifteen million scientific image-text pairs,”arXiv preprint
arXiv:2303.00915, 2023.
[5] A. Sellergren, S. Kazemzadeh, T. Jaroensri, A. Kiraly, M. Traverse,
T. Kohlberger, S. Xu, F. Jamil, C. Hughes, C. Lauet al., “Medgemma
technical report,”arXiv preprint arXiv:2507.05201, 2025.
[6] M. Moor, Q. Huang, S. Wu, M. Yasunaga, C. Zakka, Y . Dalmia, E. P.
Reis, P. Rajpurkar, and J. Leskovec, “Med-flamingo: a multimodal
medical few-shot learner,” inMachine Learning for Health (ML4H),
2023.
[7] P. Lewis, E. Perez, A. Piktus, F. Petroni, V . Karpukhin, N. Goyal,
H. K ¨uttler, M. Lewis, W.-t. Yih, T. Rockt ¨aschelet al., “Retrieval-
augmented generation for knowledge-intensive nlp tasks,”Advances in
neural information processing systems, vol. 33, pp. 9459–9474, 2020.
[8] M. Asadi, J. W. O’Sullivan, F. Cao, T. Nedaee, K. Rajabalifardi, F.-F. Li,
E. Adeli, and E. Ashley, “Mirage: The illusion of visual understanding,”
arXiv preprint arXiv:2603.21687, 2026.
[9] P. Chambon, J.-B. Delbrouck, T. Sounack, S.-C. Huang, Z. Chen,
M. Varma, S. Q. Truong, C. T. Chuong, and C. P. Langlotz, “Chexpert
plus: Augmenting a large chest x-ray dataset with text radiology reports,
patient demographics and additional image formats,”arXiv preprint
arXiv:2405.19538, 2024.
[10] A. E. Johnson, T. J. Pollard, S. J. Berkowitz, N. R. Greenbaum, M. P.
Lungren, C.-y. Deng, R. G. Mark, and S. Horng, “Mimic-cxr, a de-
identified publicly available database of chest radiographs with free-text
reports,”Scientific data, vol. 6, no. 1, p. 317, 2019.
[11] D. Demner-Fushman, M. D. Kohli, M. B. Rosenman, S. E. Shooshan,
L. Rodriguez, S. Antani, G. R. Thoma, and C. J. McDonald, “Preparing
a collection of radiology examinations for distribution and retrieval,”
inJournal of the American Medical Informatics Association (JAMIA),
vol. 23, no. 2, 2016, pp. 304–310.[12] Y . Li, Y . Du, K. Zhou, J. Wang, W. X. Zhao, and J.-R. Wen, “Evaluating
object hallucination in large vision-language models,” inEmpirical
Methods in Natural Language Processing (EMNLP), 2023.
[13] S. Bannur, K. Bouzid, D. C. Castro, A. Schwaighofer, A. Thieme,
S. Bond-Taylor, M. Ilse, F. P ´erez-Garc ´ıa, V . Salvatelli, H. Sharma
et al., “Maira-2: Grounded radiology report generation,”arXiv preprint
arXiv:2406.04449, 2024.
[14] A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, G. Goh, S. Agarwal,
G. Sastry, A. Askell, P. Mishkin, J. Clarket al., “Learning transferable
visual models from natural language supervision,” inInternational
conference on machine learning. PmLR, 2021, pp. 8748–8763.
[15] H. Li, T. Dai, Z. Chen, S. Du, J. Yao, Y . Zhang, and Y . Wang, “Rad:
towards trustworthy retrieval-augmented multi-modal clinical diagno-
sis,”Advances in Neural Information Processing Systems, vol. 38, pp.
123 233–123 267, 2026.
[16] Z. Chen, Y . Liao, S. Jiang, P. Wang, Y . Guo, Y . Wang, and Y . Wang,
“Towards omni-rag: Comprehensive retrieval-augmented generation for
large language models in medical applications,” inProceedings of the
63rd Annual Meeting of the Association for Computational Linguistics
(Volume 1: Long Papers), 2025, pp. 15 285–15 309.
[17] M. Li, H. Kilicoglu, H. Xu, and R. Zhang, “Biomedrag: A retrieval aug-
mented large language model for biomedicine,”Journal of Biomedical
Informatics, vol. 162, p. 104769, 2025.
[18] M. Abo El-Enen, S. Saad, and T. Nazmy, “A survey on retrieval-
augmentation generation (rag) models for healthcare applications,”Neu-
ral Computing and Applications, vol. 37, no. 33, pp. 28 191–28 267,
2025.
[19] M. Chen, L. Sun, T. Li, H. Sun, C. Zhu, H. Wang, J. Pan, W. Zhang,
H. Chen, F. Yanget al., “Learning to reason with search for llms via
reinforcement learning,”Advances in Neural Information Processing
Systems, vol. 38, pp. 85 287–85 307, 2026.
[20] L. Ouyang, J. Wu, X. Jiang, D. Almeida, C. Wainwright, P. Mishkin,
C. Zhang, S. Agarwal, K. Slama, A. Rayet al., “Training language
models to follow instructions with human feedback,”Advances in neural
information processing systems, vol. 35, pp. 27 730–27 744, 2022.
[21] H. Lee, S. Phatale, H. Mansoor, T. Mesnard, J. Ferret, K. R. Lu,
C. Bishop, E. Hall, V . Carbune, A. Rastogiet al., “Rlaif vs. rlhf: Scaling
reinforcement learning from human feedback with ai feedback,” inForty-
first International Conference on Machine Learning, 2024.
[22] Qwen Team, “Qwen2.5 technical report,”arXiv preprint
arXiv:2412.15115, 2024.
[23] H. Liu, C. Li, Y . Li, and Y . J. Lee, “Improved baselines with visual
instruction tuning,” inProceedings of the IEEE/CVF conference on
computer vision and pattern recognition, 2024, pp. 26 296–26 306.
[24] E. J. Hu, Y . Shen, P. Wallis, Z. Allen-Zhu, Y . Li, S. Wang, L. Wang,
and W. Chen, “Lora: Low-rank adaptation of large language models,”
inInternational Conference on Learning Representations (ICLR), 2022.
[25] Y .-W. Chu, K. Zhang, C. Malon, and M. R. Min, “Reducing hallucina-
tions of medical multimodal large language models with visual retrieval-
augmented generation,”arXiv preprint arXiv:2502.15040, 2025.
[26] E. Tiu, E. Talius, P. Patel, C. P. Langlotz, A. Y . Ng, and P. Rajpurkar,
“Expert-level detection of pathologies from unannotated chest x-ray
images via self-supervised learning,”Nature biomedical engineering,
vol. 6, no. 12, pp. 1399–1406, 2022.
[27] J. Johnson, M. Douze, and H. J ´egou, “Billion-scale similarity search
with gpus,”IEEE transactions on big data, vol. 7, no. 3, pp. 535–547,
2019.
[28] Z. Shao, P. Wang, Q. Zhu, R. Xu, J. Song, X. Bi, H. Zhang, M. Zhang,
Y . Li, Y . Wuet al., “Deepseekmath: Pushing the limits of mathematical
reasoning in open language models,”arXiv preprint arXiv:2402.03300,
2024.
[29] C. Zheng, S. Liu, M. Li, X.-H. Chen, B. Yu, C. Gao, K. Dang, Y . Liu,
R. Men, A. Yanget al., “Group sequence policy optimization,”arXiv
preprint arXiv:2507.18071, 2025.