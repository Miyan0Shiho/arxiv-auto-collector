# CARE: Clinically Aligned Retrieval Evidence for Consistent Radiology Report Generation

**Authors**: Jintao Zhu, Yi Gu, Jiaxin Ma

**Published**: 2026-12-03 15:10:44

**PDF URL**: [https://arxiv.org/pdf/2612.05878v1](https://arxiv.org/pdf/2612.05878v1)

## Abstract
Automatic radiology report generation has the potential to assist radiologists by providing preliminary clinical descriptions. Despite recent progress in medical vision-language models, generated reports often contain factual inconsistencies and repetitive templated findings, indicating weak grounding to image evidence. Retrieval-augmented generation (RAG) improves grounding by conditioning on prior reports; however, existing end-to-end optimization suffers from representation inconsistency, as actively updated query representations diverge from stale historical keys. This mismatch destabilizes the retrieval space and disrupts supervision. We propose CARE (Clinically Aligned Retrieval Evidence), a multimodal framework introducing temporally coherent retrieval supervision. CARE maintains a shared memory queue populated by a slowly evolving momentum key encoder to ensure a stable representation space. We further introduce a disease-aware alignment objective that enforces diagnostic agreement between input images and retrieved reports to guide generation. Trained on IU-Xray and evaluated on the unseen MIMIC-CXR-RRG dataset, CARE significantly improves report quality. It nearly doubles clinical entity extraction performance in training-free adaptation settings and substantially reduces repetitive report collapse across multiple backbones. The source code is available at: https://github.com/Levii-zhu/CARE

## Full Text


<!-- PDF content starts -->

CARE: Clinically Aligned Retrieval Evidence for
Consistent Radiology Report Generation
Jintao Zhu1, Yi Gu2, and Jiaxin Ma1,3⋆
1Zhejiang CAS Angels Biotechnology Co. Ltd., China
2Nara Institute of Science and Technology, Japan
3OMRON SINIC X Corp., Japan
jiaxin.ma@sinicx.com
Abstract.Automatic radiology report generation has the potential to
assist radiologists by providing preliminary clinical descriptions. Despite
recent progress in medical vision-language models, generated reports of-
ten contain factual inconsistencies and repetitive templated findings, in-
dicating weak grounding to image evidence. Retrieval-augmented gen-
eration (RAG) improves grounding by conditioning on prior reports;
however, existing end-to-end optimization suffers from representation
inconsistency, as actively updated query representations diverge from
stale historical keys. This mismatch destabilizes the retrieval space and
disrupts supervision. We propose CARE (Clinically Aligned Retrieval
Evidence), a multimodal framework introducing temporally coherent re-
trieval supervision. CARE maintains a shared memory queue populated
by a slowly evolving momentum key encoder to ensure a stable repre-
sentation space. We further introduce a disease-aware alignment objec-
tive that enforces diagnostic agreement between input images and re-
trieved reports to guide generation. Trained on IU-Xray and evaluated
on the unseen MIMIC-CXR-RRG dataset, CARE significantly improves
report quality. It nearly doubles clinical entity extraction performance
in training-free adaptation settings and substantially reduces repetitive
report collapse across multiple backbones. The source code is available
at: https://github.com/Levii-zhu/CARE
Keywords:Radiology report generation·Retrieval-augmented genera-
tion·Vision-language models·Chest X-ray.
1 Introduction
Automated radiology report generation aims to produce clinically grounded di-
agnostic descriptions from medical images, alleviating radiologists’ workload
and reducing diagnostic variability [10,2]. A high-quality report must provide
structured and precise interpretations of visual findings to support downstream
therapeutic decisions [12]. Recent progress in multimodal large language mod-
els (MLLMs) has demonstrated strong biomedical visual understanding [15,21].
⋆Corresponding author.
arXiv:2612.05878v1  [cs.CV]  3 Dec 2026

2 J. Zhu et al.
Despite this, directly applying these models to radiology reporting remains chal-
lenging: generated reports often hallucinate findings or fall back to repetitive
templates lacking patient-specific clinical details [9,27,32]. Unlike generic image
captioning, radiology reporting requires strict alignment between visual evidence
and pathological interpretation [13], making even minor hallucinations clinically
problematic.
Retrieval-AugmentedGeneration(RAG)introducesexternalclinicalevidence
by conditioning report generation on prior cases [4]. While traditional systems
employ a frozen retriever, end-to-end RAG allows gradients from the genera-
tion likelihood to optimize the retrieval encoder [14]. However, such dynamic
optimization—particularly when using training queues without temporal con-
straints—may introduce representation inconsistency. As the query encoder is
updated via backpropagation, incoming query representations can diverge from
historical keys stored in the retrieval queue. This misalignment weakens the
coherence of retrieval supervision: instead of forming reliable image–pathology
associations, the generator may rely on frequent textual co-occurrence patterns
invarianttoretrievalnoise.This“shortcutlearning” [5]limitsrobustnessandgen-
eralization across datasets, especially in medical settings where visual evidence
must strictly ground diagnostic statements.
Motivated by these challenges, we propose CARE (Clinically Aligned Re-
trieval Evidence), a retrieval-grounded training framework designed to main-
tain coherent retrieval supervision during optimization. CARE adopts a MoCo-
inspired architecture [6] with a gradient-updated query encoder and a slowly
evolving momentum encoder, ensuring that historical keys in the memory queue
reside in a smoothly evolving representation space. In addition, we introduce a
Disease-Aware Alignment Objective using CheXbert [25] to enforce agreement in
the diagnostic label space, encouraging the generator to condition on clinically
compatible evidence rather than superficially similar text.
We train on the IU-Xray dataset [3] and evaluate out-of-domain generaliza-
tion via training-free adaptation on the unseen MIMIC-CXR benchmark [11].
The contributionsofthisworkarethreefold:1)WeproposeCARE,aretrieval-
grounded framework that improves retrieval consistency via a momentum en-
coder and shared memory queue, extending this paradigm to MLLMs. 2) We
introduce a Disease-Aware Alignment Objective that enforces cross-modal align-
ment in the diagnostic label space, ensuring generated reports are guided by
clinically compatible evidence. 3) Extensive evaluations demonstrate superior
clinical efficacy on IU-Xray and robust out-of-domain generalization on unseen
MIMIC-CXR. Empirically, CARE nearly doubles the clinical entity extraction
performance of its base model in training-free adaptation settings and remains
competitive with fully supervised models.

CARE: Clinically Aligned Retrieval Evidence 3
The cardiac silhouette 
and mediastinum size 
are within normal 
limits. There is no 
pulmonary edema.  Image
Encoder
Text
Encoder
Image
Encoder
Text
EncoderSample q Sample 2 Sample 1 ··· 
Encoder
Momentum EncoderRetrieval Memory QueueupdateImage to Text 
Contrastive Loss
Text to Image 
Contrastive  Loss 
MM
Projector
··· Based on the given chest X-ray 
image, generate a radiology 
report.Here are some similar 
cases for reference:retrieve
 Prompt & Retrieved Topk Reports
LLM
Report Generation Loss
Momentum
Update
Stop
GradientDisease-Aware Alignment
32 0...
01 2...0010
0 00 1
Retrieved Disease LabelsGround-Truth Disease Labels
   .
  .
.
Query Image
[CLS] Embedding
Query Text
[CLS] Embedding
Key Image
[CLS] Embedding
Key Text
[CLS] EmbeddingReport Disease Label
··· ··· + - + -
kI+ kI- kT+ kT-Cross-Modal Contrastive Learning 
qI qT
... ...
... ...αi
Disease-Aware Alignment LossImage-Text Pair
Fig. 1.Overview of the CARE framework. A chest X-ray image is processed by the
query encoder to extract query featuresq Iandq T, while the momentum key encoder
(updated via exponential moving average) provides temporally coherent key repre-
sentationsk Iandk Tto populate a shared Retrieval Memory Queue. We enforce a
Disease-Aware Alignment Loss using soft retrieval weightsα ito ensure the retrieved
top-Kreports are diagnostically consistent with the visual input. Finally, the projected
image featuresH projand the retrieved clinical evidenceRare fed into a frozen LLM
to autoregressively generate the diagnostic report.
2 Method
As illustrated in Fig. 1, CARE integrates a dual-encoder retrieval module with a
frozenLLM,achievingconsistentrepresentationlearning,disease-awareevidence
alignment, and retrieval-grounded report generation.
Consistent Memory Queue via Momentum Encoders.To prevent the
retrieval representation space from becoming inconsistent during active end-to-
end optimization, CARE adopts a momentum-driven memory architecture [6].
Given an input imageIand its corresponding reportT, a gradient-updated
query encoderf qextracts query featuresq I∈Rdandq T∈Rd. Concurrently, a
slowly evolving momentum encoderf kprocesses the same inputs to produce key
featuresk Iandk T. We maintain a First-In-First-Out (FIFO) dynamic memory
queueQof sizeM. For each historical sample,Qstores the momentum-encoded
keys (k I, kT), the ground-truth disease label vectory, and the raw report text
r. Crucially, the momentum encoder parametersθ kare updated strictly via an
exponential moving average (EMA) of the query parameters (θ k←mθ k+ (1−
m)θq). This mathematical constraint decouples the memory keys from abrupt
backpropagationupdates,ensuringthatthehistoricalrepresentationsinQreside
in a smoothly evolving, consistent space.
Contrastive Retrieval Learning.Building upon recent successes in cross-
modal representation learning (e.g., ALBEF [17]) and medical vision-language

4 J. Zhu et al.
pre-training [34,29], we optimize the retrieval space using the coherent keys es-
tablished inQ. Specifically, we apply a symmetric InfoNCE loss [22] to contrast
the active queries against their corresponding positive keys, while pushing away
negative keys sampled from both the dynamic memory queue and the current
mini-batch. The objective is defined as:
Lcontrast =−1
2X
v∈{I,T}logexp(q v·k+
¯v/τnce)P
k∈{k+
¯v}∪Q ¯v∪B¯vexp(q v·k/τ nce),(1)
wherev∈ {I, T}denotes the query modality, and¯vdenotes its cross-modal
counterpart. For a given queryq v,k+
¯vrepresents the positive key feature from
the paired sample. The denominator computes the similarity over the positive
key and a comprehensive set of negative keysk, drawn from the union of the
cross-modal memory queueQ ¯vand the current mini-batchB ¯v. By leveraging
the momentum queue, this contrastive objective effectively decouples the neg-
ative sample size from the mini-batch limit while maintaining representation
consistency.
Disease-Aware Clinical Evidence Alignment.For enforcing diagnostic
consistency, we retrieve the top-Kcandidates fromQbased on cosine simi-
laritys i=sim(q I, kTi)and assign soft weights via softmax relaxation asα i=
exp(s i/τalign)/PK
j=1exp(s j/τalign), whereτ alignis a temperature hyperparam-
eter controlling the sharpness of the retrieval weight distribution. Letyandy Ti
denote the clinical state vectors [25] of the query and thei-th retrieved sample.
Thealignmentobjectiveminimizestheexpecteddiagnosticpenaltycomputedby
MeanSquaredError(MSE)asL align =PK
i=1αi·MSE(OneHot(y),OneHot(y Ti)).
Crucially, gradients propagate throughα ito the query encoder, coupling re-
trieval weighting with visual representation learning.
Retrieval-Grounded Report Generation & Optimization.The frozen
LLM is conditioned on the retrieved reportsR={r 1, . . . , r K}and the image
patch tokensH p. Specifically,H pis mapped to the LLM’s text embedding space
via a trainable Multimodal (MM) Projector [19], yielding the projected features
Hproj. For seamless integration of visual and textual evidence, we construct the
multimodal input using a fixed instruction prompt:“Based on the given chest
X-ray image, generate a radiology report. Here are some similar cases for ref-
erence: [R]”, where [R] represents the concatenated text of the top-Kretrieved
reports. The generation loss is computed as the standard autoregressive nega-
tive log-likelihoodL gen=−P
tlogP(w t|w<t, Hproj, R), wherew tdenotes the
t-th token of the ground-truth report andw <trepresents all preceding tokens.
During training, the LLM remains frozen, and the momentum encoders are up-
dated strictly via exponential moving average. Only the query encoders and the
MM Projector are updated by minimizing the joint objective. The three ob-
jectives respectively regularize representation consistency, clinical compatibility,
and generative fidelity, combined asL total=Lcontrast +Lalign +Lgen.

CARE: Clinically Aligned Retrieval Evidence 5
3 Experiments
Datasets and evaluation metrics.CARE is evaluated under two settings:in-
domainperformance andout-of-domaingeneralization. IU-Xray [3] serves as the
primary training corpus and is evaluated using the official patient-level split. For
out-of-domain assessment, we adopt the MIMIC-CXR-RRG benchmark [32,33],
a standardized evaluation subset derived from the official MIMIC-CXR test
set [11]. This cross-dataset setting introduces substantial variations in disease
prevalence, institutional reporting styles, and imaging protocols. To ensure rig-
orous generalization without prior exposure to the target corpus, we employ the
LLaVA-Med [15] backbone, whose pre-training data excludes MIMIC-CXR. All
parameters optimized on IU-Xray remain frozen, and adaptation to the target
reporting style is achieved solely by populating the external memory queue with
text-only reports from MIMIC-CXR.We report standard natural language gen-
eration (NLG) metrics (BLEU, METEOR, ROUGE-L) [24,1,18], together with
clinicallygroundedevaluations,includingRadGraphF1andExactReward(RG-
F1, RG ER), CheXbert F1 across five CheXpert categories, and the CliQ score
[8,25,7,30], which penalizes clinically unsafe or contradictory statements.
Implementation details.We instantiate CARE on LLaVA-Med [15] and
LLaVA-Rad [31]. For fair comparison, we freeze the core LLM and optimize
only the query encoder, multimodal projector, and momentum retrieval compo-
nents. Models are trained on 8 NVIDIA GPUs for 20 epochs using AdamW [20]
(lr=5×10−5, batch size=32, bf16). Retrieval parameters follow the configura-
tion ofK= 5,m= 0.999,|Q|= 1000, andτ nce=τalign = 0.07. Open-source
baselines are locally re-evaluated using official weights unless otherwise noted.
Table 1.Performance evaluation on the IU-Xray dataset. Models are grouped by their
exposure to the training set.
Dataset: IU-Xray
Clinical Metrics Lexical Metrics
Model5Mi-F 15Ma-F 1RG-F 1RGERCliQ 0(↓)B-1 B-4 MTR R-L
Evaluation (Unseen IU-Xray)
MedFlamingo [21] (Few-shot) 5.1 3.2 5.0 5.1 4.86 14.2 1.3 8.8 10.0
LLaVA-Med [15] 3.9 1.0 6.4 7.0 4.51 13.4 0.7 12.4 10.1
Supervised Models (Either Pretrained or Finetuned on IU-Xray)
XrayGPT [26] 12.2 12.3 30.4 32.4 3.02 32.3 5.6 23.9 24.1
R2GenGPT [28] 3.9 3.5 24.8 24.8 3.27 38.2 12.830.924.6
EVCAP [16] 11.2 5.4 20.2 32.1 3.72 16.8 3.3 25.2 16.5
LLaVA-Med (SFT) [15] 1.0 0.3 30.1 25.3 3.18 25.7 8.6 19.6 27.9
CARE (LLaVA-Med) 20.4 15.4 27.5 29.5 3.17 30.3 6.9 24.7 24.0
LLaVA-Rad [31] 27.9 23.9 28.5 30.0 3.03 37.0 8.9 25.3 27.3
LLaVA-Rad (SFT) [31] 34.4 23.238.034.0 2.5539.113.328.034.4
CARE (LLaVA-Rad) 35.1 26.932.2 35.42.75 40.7 14.630.3 31.9

6 J. Zhu et al.
Fig. 2.Cumulative count of unique N-grams generated across the test set. CARE
maintains substantially higher vocabulary diversity
In-domain performance.Evaluation of CARE against established baselines
on the IU-Xray dataset (Table 1) confirms its clinical efficacy. The comparisons
cover dedicated medical vision-language models (XrayGPT [26], R2GenGPT
[28]), standard Supervised Fine-Tuning (SFT) backbones, and the retrieval-
augmented EVCAP [16]. Across both LLaVA-Med and LLaVA-Rad backbones,
CAREestablisheshighlycompetitiveandconsistentperformance.Notably,CARE
effectively mitigates the severe mode collapse and loss of pathology detection
often observed in standard SFT for general-domain models; for instance, the
LLaVA-Med backbone sees5Mi-F 1surge from 1.0 (SFT) to 20.4, and exact en-
tity matching (RG ER) from 25.3 to 29.5. Furthermore, when applied to a highly-
specialized medical backbone (LLaVA-Rad), CARE continues to yield robust
refinements over its SFT counterpart, reaching peak overall performance in core
pathology detection (5Mi-F 1of 35.1,5Ma-F 1of 26.9) and lexical fluency (B-4
of 14.6). This mitigation of template collapse is further corroborated by our re-
port diversity analysis (Fig. 2). Cumulative counts of unique N-grams generated
across the test set reveal that, in contrast to standard SFT models which exhibit
a dangerously flat diversity curve, CARE maintains a substantially higher di-
versity of expressions. Crucially, CARE increases the number of unique clinical
entities extracted by RadGraph [8] in tandem with N-gram diversity, indicating
that generation is grounded in diverse visual evidence rather than rigid linguistic
templates.
Out-of-domain generalization.Evaluation of whether CARE captures in-
variant diagnostic semantics—rather than overfitting to dataset-specific pat-
terns—is conducted via out-of-domain assessment on the MIMIC-CXR-RRG
benchmark [11] (Table 2). For training-free adaptation, all IU-Xray optimized
parameters remain frozen. Leveraging RAG’s plug-and-play nature, report-style
adaptation is achieved simply by populating the memory queue with 500 ran-
domly sampled text-only reports from MIMIC-CXR-RRG. As inference relies

CARE: Clinically Aligned Retrieval Evidence 7
Table 2.Out-of-domain generalization on the unseen MIMIC-CXR-RRG benchmark.
Baseline results for GPT-4V, MedFlamingo, and LLaVA are reported from [31]. Best
and second-best results under the training-free adaptation setting are highlighted in
boldand underlined , respectively.
Dataset: MIMIC-CXR-RRG
Clinical Metrics Lexical Metrics
Model5Mi-F 15Ma-F 1RG-F 1RGERCliQ 0(↓)B-1 B-4 MTR R-L
Supervised Models (Trained on MIMIC-CXR)
XrayGPT [26] 39.5 30.0 19.7 18.1 3.66 30.3 5.9 19.1 21.9
R2GenGPT [28] 22.7 19.2 17.1 17.6 3.68 32.3 7.8 23.3 20.5
LLaVA-Rad [31] 55.7 46.6 21.2 20.7 3.41 33.4 9.7 23.0 25.1
Evaluation (Unseen MIMIC-CXR)
GPT-4V [23] 25.8 19.6 13.2– – 16.4 1.9 – 13.2
MedFlamingo [21] (Fewshot) 21.1 12.1 9.2 7.1 4.3710.6 1.3 9.6 14.4
LLaVA [19] 23.4 17.5 4.5 – – 21.0 1.3 – 13.8
LLaVA-Med [15] 35.2 17.5 7.0 6.3 4.26 23.21.2 12.0 15.6
CARE (LLaVA-Med) 37.7 30.413.0 13.2 3.88 31.4 4.3 17.3 17.8
imageAs compared to the previous examination 
from ___, the rounded pleural opacity 
(should not be mistaken for a mass) on 
the right, caused by encapsulated pleural 
effusion, has almost completely resolved. 
The right pleural effusion has decreased in 
extent. However, there is elevation of the 
hemidiaphragm, a small basal pleural 
effusion and subsequent areas of 
atelectasis. On the left, the lung 
parenchyma now appears normal. Healed 
left rib fractures are visible. Normal size 
of the cardiac silhouette. Mild tortuosity of 
the thoracic aorta.The chest X-ray image shows several 
findings, including a right-sided pleural 
effusion, a right-sided pneumothorax, and 
a left-sided pneumothorax. Additionally, 
there is a right-sided 
pneumomediastinum. These findings 
suggest that there are abnormalities in the 
patient's chest, which may be related to 
an underlying medical condition or injury.
In comparison with the study of ___, there 
is little overall\n change. Again there is 
elevation of the right hemidiaphragmatic 
contour with\n blunting of the 
costophrenic angle and pleural 
thickening. Multiple rib\n fractures are 
again seen on the right with no evidence 
of pneumothorax. The\n left lung is 
essentially clear.The chest X-ray image shows low lung 
volumes and linear bibasilar opacity, 
which is likely atelectasis. Additionally, 
there is blunting of the left lateral 
costophrenic angle, which may be due to 
additional atelectasis or potentially a small 
effusion. Elsewhere, the lungs appear 
clear. The cardiomediastinal silhouette is 
stable. The old healed right posterior rib 
fracture is again noted. No acute osseous 
abnormality is identified in the image.The chest x-ray shows a normal heart size, 
with normal mediastinal and hilar contours. 
The pulmonary vasculature is also normal, 
and there is no evidence of pleural 
effusion or pneumothorax. The lungs are 
clear, and there are no acute osseous 
abnormalities. The impression is that 
there is no acute cardiopulmonary 
abnormality.Ground-Truth Base（LLaVA-Med） 
LLaVA-Rad XrayGPT CARE（LLaVA-Med） 
Fig. 3.Qualitative comparison under the training-free adaptation setting. Unlike base-
lines that suffer from mode collapse (e.g., outputting rigid “clear lungs” templates) or
severehallucinations(e.g.,inventingpneumothorax),CAREeffectivelyalignswithgen-
uine clinical pathology, correctly identifying atelectasis, small effusion, and the subtle
“old healed” attribute of the rib fracture.
solely on cross-modal retrieval, this requires no target-dataset images or labels.
Unlike specialized medical baselines (e.g., LLaVA-Rad [31], XrayGPT [26], and
R2GenGPT [28]) that inherently include MIMIC-CXR in their training corpora,
the LLaVA-Med [15] backbone was never exposed to MIMIC-CXR data. Eval-
uated under this training-free domain adaptation setting, CARE demonstrates

8 J. Zhu et al.
robust generalization, nearly doubling the clinical entity extraction performance
of the LLaVA-Med baseline (RG-F1 [8] improving from 7.0 to 13.0). Further-
more, as qualitatively demonstrated in Figure 3, CARE effectively overcomes
the memorization of dataset-specific lexical priors, successfully identifying sub-
tle clinical pathologies while baseline models suffer from severe mode collapse.
Table 3.Ablation study evaluating the step-wise contributions of CARE components
using the LLaVA-Med [15] backbone on the IU-Xray dataset.
Dataset: IU-Xray
Clinical Metrics Lexical Metrics
Ablation Setting5Mi-F 15Ma-F 1RG-F 1RGERCliQ 0(↓)B-1 B-4 MTR R-L
Backbone: LLaVA-Med
Pre-trained Base 3.9 1.0 6.4 7.0 4.51 13.4 0.7 12.4 10.1
+ In-batch CRL 13.8 8.5 25.4 28.9 3.44 22.0 3.8 23.5 19.9
+ SFT (MM Projector) [19] 14.6 12.2 26.3 29.0 3.20 28.1 5.5 24.3 22.8
+ Disease-Aware Alignment 14.9 12.4 26.929.3 3.2228.26.624.623.1
→Momentum Memory (CARE) [6] 20.4 15.4 27.4 29.5 3.17 30.3 6.9 24.7 24.0
Ablation study.We conduct an ablation study on the LLaVA-Med [15] back-
bone to analyze the incremental contributions of CARE components (Table 3).
StartingfromthePre-trained Base,wefirstintroduceretrieval-augmentedgener-
ation optimized via In-batch Contrastive Retrieval Learning (+ In-batch CRL),
where training relies solely on in-batch negatives without a memory queue. The
retriever is trained within the batch but remains fixed at inference. We then in-
corporateSupervisedFine-Tuning(+SFT)tooptimizethemultimodalprojector
forend-to-endreportgeneration,whichsubstantiallyimprovesclinicalextraction
(e.g., RG-F 1reaching 26.3). However, in-batch sampling limits the diversity of
retrieval supervision and does not provide a temporally consistent representation
space for dynamic optimization. Adding the Disease-Aware Alignment objective
further enforces diagnostic compatibility between images and retrieved reports,
yieldingconsistentgains.Finally,replacingin-batchsamplingwithamomentum-
driven memory queue (→Momentum Memory,CARE) introduces a dynami-
cally maintained yet temporally stable retrieval space. This design enlarges the
negative pool beyond batch constraints while ensuring smooth representation
evolution during joint training. As a result, CARE achieves the best overall clin-
ical performance, demonstrating the importance of coherent and stable retrieval
supervision.
4 Conclusion
We introduced CARE, a retrieval-grounded framework mitigating representa-
tion inconsistency for end-to-end radiology report generation. By integrating a

CARE: Clinically Aligned Retrieval Evidence 9
momentum memory queue and a Disease-Aware Alignment Objective, CARE
ensures reports are driven by clinically compatible visual evidence rather than
dataset-specific priors. Evaluations demonstrate that CARE disrupts the short-
cut learning [5] and template collapse typical of conventional models, effectively
preventing static memorization. Consequently, it substantially increases N-gram
diversity and nearly doubles clinical entity extraction performance in training-
free adaptation settings. Future work will integrate structured medical knowl-
edgegraphsforcomplexdiagnosticreasoningandutilizeReinforcementLearning
from Human Feedback (RLHF) to align generation with expert preferences.
References
1. Banerjee, S., Lavie, A.: METEOR: An automatic metric for MT evaluation with
improvedcorrelationwithhumanjudgments.In:ProceedingsoftheACLWorkshop
on Intrinsic and Extrinsic Evaluation Measures for Machine Translation and/or
Summarization. pp. 65–72 (2005)
2. Chen, Z., Song, Y., Chang, T.H., Wan, X.: Generating radiology reports via
memory-driven transformer. In: Proceedings of the 2020 Conference on Empiri-
cal Methods in Natural Language Processing (EMNLP). pp. 1439–1449 (2020)
3. Demner-Fushman, D., Kohli, M.D., Rosenman, M.B., et al.: Preparing a collection
of radiology examinations for distribution and retrieval. Journal of the American
Medical Informatics Association23(2), 304–310 (2016)
4. Endo, M., Krishnan, R., Krishna, V., Ng, A.Y., Rajpurkar, P.: Retrieval-based
chest X-ray report generation using a pre-trained contrastive language-image
model. In: Machine Learning for Healthcare Conference (MLHC). pp. 209–235
(2021)
5. Geirhos, R., Jacobsen, J.H., Michaelis, C., et al.: Shortcut learning in deep neural
networks. Nature Machine Intelligence2(11), 665–673 (2020)
6. He,K.,Fan,H.,Wu,Y.,Xie,S.,Girshick,R.:Momentumcontrastforunsupervised
visual representation learning. In: Proceedings of the IEEE/CVF Conference on
Computer Vision and Pattern Recognition (CVPR). pp. 9729–9738 (2020)
7. Irvin, J., Rajpurkar, P., Ko, M., Yu, Y., et al.: Chexpert: A large chest radiograph
dataset with uncertainty labels and expert comparison. In: Proceedings of the
AAAI Conference on Artificial Intelligence. pp. 590–597 (2019)
8. Jain, S., Agrawal, A., Saporta, A., Truong, S., et al.: RadGraph: Extracting clinical
entities and relations from radiology reports. In: Thirty-fifth Conference on Neural
Information Processing Systems Datasets and Benchmarks Track (2021)
9. Ji,Z.,Lee,N.,Frieske,R.,Yu,T.,etal.:Surveyofhallucinationinnaturallanguage
generation. ACM Computing Surveys55(12), 1–38 (2023)
10. Jing,B.,Xie,P.,Xing,E.:Ontheautomaticgenerationofmedicalimagingreports.
In: Proceedings of the 56th Annual Meeting of the Association for Computational
Linguistics (Volume 1: Long Papers). pp. 2577–2586 (2018)
11. Johnson, A.E.W., Pollard, T.J., Berkowitz, S.J., et al.: MIMIC-CXR, a de-
identified publicly available database of chest radiographs with free-text reports.
Scientific Data6(1), 1–8 (2019)
12. Kahn, Jr, C.E., Langlotz, C.P., Burnside, E.S., et al.: Toward standardized report-
ing: guidelines for terminology and structured reporting. Journal of digital imaging
22(6), 570–587 (2009)

10 J. Zhu et al.
13. Langlotz, C.P.: The radiology report: a guide to better communication. Radiolog-
ical Society of North America (2015)
14. Lewis, P., Perez, E., Piktus, A., Petroni, F., et al.: Retrieval-augmented generation
for knowledge-intensive NLP tasks. In: Advances in Neural Information Processing
Systems (NeurIPS). vol. 33, pp. 9459–9474 (2020)
15. Li, C., Wong, C., Zhang, S., Usuyama, N., et al.: LLaVA-Med: Training a large
language-and-vision assistant for biomedicine in one day. In: Advances in Neural
Information Processing Systems (NeurIPS). vol. 36 (2023)
16. Li, J., et al.: EVCap: Retrieval-augmented image captioning with external visual-
name memory for open-world comprehension. In: Proceedings of the IEEE/CVF
Conference on Computer Vision and Pattern Recognition (CVPR). pp. 13733–
13742 (2024)
17. Li, J., Selvaraju, R.R., Gotmare, A., Joty, S., et al.: Align before attend: Aligning
visual and textual features for multimodal image-text understanding. In: Advances
in Neural Information Processing Systems (NeurIPS). vol. 34, pp. 10603–10615
(2021)
18. Lin, C.Y.: ROUGE: A package for automatic evaluation of summaries. In: Text
Summarization Branches Out. pp. 74–81 (2004)
19. Liu, H., Li, C., Wu, Q., Lee, Y.J.: Visual instruction tuning. In: Advances in Neural
Information Processing Systems (NeurIPS). vol. 36 (2023)
20. Loshchilov, I., Hutter, F.: Decoupled weight decay regularization. In: International
Conference on Learning Representations (ICLR) (2019)
21. Moor, M., Huang, Q., Wu, S., Joshi, M., et al.: Med-Flamingo: a multimodal med-
ical few-shot learner. In: Machine Learning for Healthcare Conference (MLHC).
pp. 353–375 (2023)
22. van den Oord, A., Li, Y., Vinyals, O.: Representation learning with contrastive
predictive coding. arXiv preprint arXiv:1807.03748 (2018)
23. OpenAI: GPT-4V(ision) system card. Tech. rep., OpenAI (2023)
24. Papineni, K., Roukos, S., Ward, T., Zhu, W.J.: Bleu: a method for automatic
evaluation of machine translation. In: Proceedings of the 40th Annual Meeting of
the Association for Computational Linguistics (ACL). pp. 311–318 (2002)
25. Smit, A., Jain, S., Rajpurkar, P., Gastounioti, A., et al.: CheXbert: combining
automatic labelers and expert annotations for accurate radiology report labeling
using BERT. In: Proceedings of the 2020 Conference on Empirical Methods in
Natural Language Processing (EMNLP). pp. 104–116 (2020)
26. Thawkar,O.,Guibas,A.,etal.:XrayGPT:Chestradiographssummarizationusing
medical vision-language models. arXiv preprint arXiv:2306.04149 (2023)
27. Umapathi, L.K., Pal, A., et al.: Med-HALT: Medical domain hallucination test for
large language models. arXiv preprint arXiv:2307.15343 (2023)
28. Wang,Z.,etal.:R2GenGPT:RadiologyreportgenerationwithfrozenLLMs.Meta-
Radiology1(3), 100033 (2023)
29. Wang, Z., Wu, Z., Agarwal, D., Sun, J.: MedCLIP: Contrastive learning from
unpaired medical images and text. In: Proceedings of the 2022 Conference on Em-
pirical Methods in Natural Language Processing (EMNLP). pp. 7306–7317 (2022)
30. Yu, F., Endo, M., Krishnan, R., Pan, I., et al.: Evaluating progress in automatic
chest x-ray report generation. Patterns4(9) (2023)
31. Zambrano Chaves, J.M., Huang, S.C., Xu, Y., et al.: Towards a clinically acces-
sible radiology foundation model: open-access and lightweight, with automated
evaluation. arXiv preprint arXiv:2403.08002 (2024)

CARE: Clinically Aligned Retrieval Evidence 11
32. Zhang, X., Meng, Z., Lever, J., Ho, E.S.L.: CCD: Mitigating hallucinations in ra-
diology MLLMs via clinical contrastive decoding. arXiv preprint arXiv:2509.23379
(2025)
33. Zhang, X., Meng, Z., Lever, J., Ho, E.S.L.: Libra: Leveraging temporal images for
biomedical radiology analysis. In: Findings of the Association for Computational
Linguistics: ACL 2025. pp. 17275–17303 (2025)
34. Zhang, Y., Jiang, H., Miura, Y., Manning, C.D., Langlotz, C.P.: Contrastive learn-
ing of medical visual representations from paired images and text. In: Machine
Learning for Healthcare Conference (MLHC). pp. 2–25 (2022)