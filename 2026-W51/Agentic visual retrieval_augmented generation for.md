# Agentic visual retrieval-augmented generation for evidence-grounded land-use characterization

**Authors**: Evania Cheng, Daniela Ushizima

**Published**: 2026-12-15 15:04:35

**PDF URL**: [https://arxiv.org/pdf/2612.24630v1](https://arxiv.org/pdf/2612.24630v1)

## Abstract
Vision language models (VLMs) perform well at interpreting satellite and remote sensing imagery for tasks such as land use classification, infrastructure identification, and environmental monitoring. However, they remain prone to plausible but unsupported claims. Such hallucinations are especially problematic in geospatial analysis, where unsupported interpretations can affect environmental monitoring, urban planning, disaster response, and resource management. Visual Retrieval Augmented Generation (Visual RAG) improves grounding by retrieving relevant reference images, but retrieval is typically performed once, with no check of whether the retrieved evidence actually supports the generated claims. To address this limitation, we propose Agentic Visual RAG, a software framework that retrieves similar reference images, conditions a VLM's geospatial interpretation on the class labels of those neighbors, and verifies the remaining claims against the query image and the retrieved evidence in an iterative verify and revise loop. The loop identifies insufficient or contradictory statements and gathers additional evidence when uncertainty remains. This workflow mirrors how geospatial analysts compare reference imagery, weigh alternative interpretations, and revise conclusions as new evidence becomes available. We evaluate the framework on the UC Merced Land Use Dataset with four vision language backbones (LLaVA-v1.6-Mistral-7B, Qwen3-VL-2B, Qwen3-VL-8B, Qwen3-VL-8B-Thinking), comparing it with direct VLM inference and an agentic ablation without image retrieval in terms of task accuracy, hallucination ratio, and retrieval effectiveness. This work contributes to reliable, transparent, and evidence grounded AI systems for geospatial characterization and broader scientific image analysis.

## Full Text


<!-- PDF content starts -->

AGENTIC VISUAL RETRIEVAL-AUGMENTED GENERATION FOR
EVIDENCE-GROUNDED LAND-USE CHARACTERIZATION
Evania Cheng
Lawrence Berkeley National Laboratory
Georgia Institute of Technology
Berkeley, CA
echeng2@lbl.gov, echeng76@gatech.eduDaniela Ushizima
Lawrence Berkeley National Laboratory
University of California, San Francisco
University of California, Berkeley
Berkeley, CA
DUshizima@lbl.gov, Danivision@berkeley.edu
ABSTRACT
Vision-language models (VLMs) have demonstrated strong performance in the interpretation of
satellite and remote sensing imagery for tasks such as land-use classification, infrastructure identifica-
tion, and environmental monitoring. However, these models remain prone to making plausible but
unsupported claims. These hallucinations are especially problematic in geospatial analysis, where
unsupported interpretations can affect environmental monitoring, urban planning, disaster response,
and resource management. To increase model reliability, Visual Retrieval-Augmented Generation
(Visual RAG) enables quick recovery of relevant images that strengthen visual grounding, ensuring
that generated claims are backed by actual visual evidence. However, the retrieval is typically per-
formed once and lacks further verification of whether the retrieved evidence actually supports the
generated claims. To address these limitations, we propose an Agentic Visual RAG software that
retrieves similar reference images, conditions a VLM’s geospatial interpretation on the class labels of
those neighbors, and verifies the remaining claims against the query image and the retrieved evidence
in an iterative loop before returning the final answer. Rather than relying on a single retrieval step, the
system performs a verify-and-revise loop for claim validation to identify insufficient or contradictory
statements and provides additional evidence when uncertainty remains. This iterative evidence-driven
workflow is more closely aligned with the way geospatial analysts compare reference imagery; it
evaluates alternative interpretations, and revises conclusions as additional evidence becomes available.
We evaluate our framework on the UC Merced Land Use Dataset, considering four vision-language
backbones (LLaV A-v1.6-Mistral-7B, Qwen3-VL-2B, Qwen3-VL-8B, Qwen3-VL-8B-Thinking).
We compare our Agentic Visual RAG with direct VLM inference and an agentic ablation without
image retrieval, using task accuracy, hallucination ratio, and retrieval effectiveness. This work con-
tributes to developing reliable, transparent, and evidence-grounded AI systems for both geospatial
characterization and broader scientific image analysis.
1 Introduction
Geospatial characterization relies on satellite, aerial, and remote sensing imagery [ 1] to identify and describe land cover,
land use, infrastructure, environmental conditions, and changes across the Earth’s surface. These analyses support
applications ranging from disaster response and environmental monitoring to urban planning and precision agriculture.
As remote sensing datasets continue to grow, manual interpretation has become increasingly time-consuming and
requires substantial domain expertise [2, 3].
Recent progress in multimodal artificial intelligence has enabled Vision Language Models (VLMs), such as LLaV A [ 4]
or Qwen [ 5], to perform image captioning, scene interpretation, and visual question answering directly from imagery.
Geospatial VLMs [ 6,7,8] extend these capabilities to remote sensing data, enabling natural language interpretation of
complex scenes. Despite these advances, VLMs remain susceptible to generating plausible but unsupported claims,
commonly referred to as hallucinations, which limit their reliability in geospatial applications [9].
arXiv:2612.24630v1  [cs.CV]  15 Dec 2026

Cheng and Ushizima
Input
Remote Sensing
Image(s)OutputAgentic V isual RAG
Final Report
Supported Claims
(C1, C2, ...)
Retrieved Evidence
Final Response
1Visual Analysis (Backbone VLM)
Use one of the four backbone VLMs to analyze remote sensing
image(s), extract visual features, and make initial observations
2Claim Generation (C1, C2, C3, ...)
Generate multiple candidate claims / hypothesis based on
visual observations
3Fine-T uned Evidence Retrieval (PyCBIR)
Retrieve relevant visual examples and  textual evidence from our
fine-tuned PyCBIR ResNet model
4Evidence Pool (OpenCLIP  ViT-B/32)
Retrieved evidence goes in an evidence pool and a text-image
similarity model is used to find top-3 matches for each claim
Evidence 
Sufficient?5Evidence V erification
Evaluate retrieved matches and verify support for each claim
No YesRedefine Claims
& Retrieve More Evidence
Figure 1: Overview of the proposed Agentic Visual RAG framework. The workflow consists of Content-based image
retrieval (CBIR) with a neighbor class vote, initial image interpretation, claim extraction, claim verification, and iterative
refinement.
Retrieval-Augmented Generation (RAG) techniques can improve the reliability of generative models by incorporating
context from external sources [ 10] during generation. Visual Retrieval-Augmented Generation (Visual RAG) [ 11]
extends this paradigm by retrieving similar images and associated metadata to ground results on domain specific
problems. Although Visual RAG can improve interpretability and reduce hallucinations, current retrieval-based
approaches typically assume that a single-step retrieval is sufficient without explicitly verifying whether generated
claims are supported.
However, this assumption differs from how geospatial interpretation is typically performed. Human geospatial analysts
rarely conclude from a single observation. Instead, they compare multiple reference images, evaluate competing
interpretations, and revise their assessments as new evidence becomes available. This iterative evidence-based process
is largely absent from current VLM and Visual RAG systems.
To fill this gap, we propose an Agentic Visual RAG framework that updates initial image interpretation from retrieved
visual evidence before finally answering. We use “agentic” to denote the reflection pattern, one of the four agentic
design patterns introduced by Ng et al. [ 12], together with tool use, planning, and multi-agent collaboration. Under
reflection, the same LLM criticizes its own draft and rewrites it. Ng treats the pattern as agentic when the rewrite is
repeated a fixed number of times and the order of steps is set in advance [ 13]. Singh et al. [ 14] use this concept of
“agentic” similarly; an LLM produces the critique and revises the draft before the answer is returned.
In our framework, this reflection pattern is applied to the model’s working interpretation. The system retrieves a top- k
gallery neighborhood once before the first interpretation. Each cycle then decomposes the working interpretation
into claims, ranks neighbors for each claim with OpenCLIP, and labels each claim as supported ,insufficient ,
orcontradicted . Additional neighbors are added only when insufficient claims remain. Supported claims are kept,
contradicted claims are rewritten, and insufficient claims are rewritten after additional neighbors enter the pool. Fig. 1
shows this cycle from top to bottom, numbered according to the sequence of steps. The cycle repeats until every
remaining claim is supported or the iteration limit Tmax= 5is reached, and the returned characterization consists of
the set of claims that passed. This design aims to follow the way geospatial analysts compare reference imagery and
revise their findings as further evidence becomes available.
The contributions of this work are summarized as follows:
2

Agentic Visual RAG for Land-Use Characterization
•Introduce an Agentic Visual RAG framework for geospatial characterization that incorporates iterative evidence
retrieval, claim evaluation, and interpretation refinement.
•Develop a claim-level verification strategy to determine whether the geospatial claims generated are supported,
insufficient, or contradicted by the query image and the retrieved evidence.
•Establish a multi-dimensional evaluation framework for AI-assisted geospatial image understanding using
metrics including task accuracy, hallucination ratio, and retrieval effectiveness.
•Demonstrate that featurization with a fine-tuned CNN, combined with iterative claim verification, improve
accuracy of image characterization for four VLM backbones, and that the ablation, which excludes the
content-based image retrieval, remove those gains.
2 Related Work
2.1 Vision-language models for remote sensing
General-purpose instruction-tuned VLMs such as LLaV A [ 4] and Qwen3-VL [ 15] transfer imperfectly to overhead
imagery. This has motivated domain-specific models, including contrastive encoders such as RemoteCLIP [ 6] and
conversational models such as GeoChat [ 7], which reports 84.43% accuracy on UC Merced. Training-free alternatives
also exist: GeoVision Labeler [ 16] prompts general VLMs and LLMs for zero-shot classification and compares against
a fine-tuned ResNet50 on UC Merced. Despite current efforts, hallucination remains a known weakness of large
VLMs [ 9]. Instead of training a VLM for remote sensing, we focus on testing whether retrieved reference imagery and
explicit verification make off-the-shelf backbones more reliable.
Content-based image retrieval (CBIR) has been a popular solution for searching large image collections by visual
content rather than by manually assigned keywords or metadata [ 17], with important applications to remote sensing
archives [ 18]. More recently, retrieval has been coupled with generative models so that language and vision-language
models can condition their answers on retrieved documents or images, reducing hallucination and improving factual
accuracy. RS-RAG [ 19] builds a multimodal knowledge vector database of remote sensing imagery and text, retrieves
and re-ranks entries for image or text queries, and conditions a VLM on the result for captioning, classification, and
Visual Question Answering (VQA). ImageRAG [ 20] applies retrieval to ultra high resolution imagery by selecting
relevant image regions as visual context. In the general multimodal setting, VisRAG [ 11] retrieves document images
directly, using retrieval as a single step that precedes generation. They do not test whether the generated statements are
supported by the retrieved evidence, which is the gap our framework addresses.
2.2 Agentic and self-correcting generation
Retrieval-augmented generation [ 10] has been extended with loops that decide when to retrieve and how to react
to retrieved content. Within the reflection pattern above, Self-Refine [ 21] prompts an LLM to draft, criticize, and
rewrite, and Self-RAG [ 22] trains a model to critique its own passages and outputs. Corrective RAG [ 23] evaluates
retrieval quality and triggers further retrieval when it is poor. A survey of agentic RAG [ 24] treats reflection, tool use,
and planning as separate patterns, and it presents a fixed critique-and-rewrite cycle, as in Self-Refine, as reflection.
ReAct [ 25] belongs to tool use: the model interleaves reasoning with tool calls. In remote sensing, RS-Agent [ 26]
likewise lets an LLM select among specialized models and retrieve domain knowledge, and a recent survey [ 27]
organizes agentic systems for Earth observation by planning, retrieval, and memory design. CaVE-VLM-CoT [ 28] uses
a reflection-based agentic RAG pipeline to verify claims, with up to three retrieval attempts. Our framework follows the
same reflection pattern, using reference images as the evidence base to verify claims within a fixed refinement cycle.
Decomposing long outputs into atomic claims for checking is established in text analysis. FActScore [ 29] scores factual
precision over atomic facts, and RAGChecker [ 30] gives claim-level diagnostics for RAG systems. MRAG-Suite [ 31]
extends this to visual RAG with MM-RAGChecker, a claim-level judge that verifies answers against retrieved text and
images. We use claim decomposition in two ways: as an inference-time filter that removes unsupported statements, and
as the basis of our hallucination metric. Unlike benchmark-oriented judges, our verifier operates inside the generation
loop on remote sensing scenes, and its labels are validated by human review.
Compared with prior remote sensing RAG [ 19,20], we add claim-level verification and iterative refinement in an end-to-
end framework designed to be reproducible, and for local-first execution. Compared with reflection methods [ 22,21,28]
and tool-selecting agents [ 25,26], we run a verify-and-revise loop in fixed order and ground each label in overhead
images retrieved by a domain-adapted CBIR backend. Compared with claim-level evaluators [ 31,29,30], we use the
verdicts to revise the answer, not only to score it.
3

Cheng and Ushizima
Figure 2: Image classes according to the UC Merced Land Use Dataset.
3 Materials
3.1 UC Merced land use dataset
To validate the proposed framework, we rely on the UC Merced Land Use Dataset [ 32], a widely adopted benchmark
for remote sensing scene classification and land-use characterization. Fig. 2 shows one example image from each of
these 21 classes. The dataset key specifications are summarized below:
• V olume and Balance: 2,100 RGB aerial images evenly distributed across 21 classes (100 images per class).
• Dimensions and Resolution:256×256pixels per image at a spatial resolution of 0.3 m per pixel.
•Semantic Categories: agricultural ,airplane ,baseball diamond ,beach ,buildings ,chaparral ,
dense residential ,forest ,freeway ,golf course ,harbor ,intersection ,medium residential ,
mobile home park ,overpass ,parking lot ,river ,runway ,sparse residential ,storage tanks ,
andtennis court.
3.2 Vector database for image retrieval
All images in the UC Merced Land Use Dataset were indexed using pyCBIR [ 33,34] to form the retrieval database
used by the Agentic Visual RAG framework. pyCBIR is an open-source Python tool for content-based image retrieval
developed at Lawrence Berkeley National Laboratory (CAMERA). Rather than relying on text keywords or manually
assigned metadata, it performs reverse image search: given a query image, it ranks visually similar samples from a
reference collection. pyCBIR extracts compact, similarity-preserving signatures using either classical computer vision
descriptors or convolutional neural networks, and supports ten distance metrics for comparing feature embeddings.
Although originally designed for scientific imagery within and beyond the visible spectrum, such as X-ray scattering
patterns, micro-CT scans, and cell microscopy, its domain-agnostic design makes it well suited to remote sensing
collections. In this work, image signatures were extracted with a ResNet50 backbone fine-tuned on UC Merced, and the
k= 10 nearest neighbors of each query were returned as candidate visual evidence. Each image was associated with its
corresponding land-use class label, enabling evaluation of retrieval relevance and classification performance.
4

Agentic Visual RAG for Land-Use Characterization
Algorithm 1Agentic Visual RAG
Require:Input remote sensing imageI
Ensure:Evidence-grounded interpretationH∗
1:Retrieve top-kvisually similar gallery neighborsE
2:Majority-vote scene labelˆcfrom neighbor folder names; letρbe its vote share
3:Generate initial interpretation H0with the VLM ▷ifρ≥0.5 , condition prompts on ˆcand inject a supported scene
claim
4:H t←H 0
5:repeat
6:Extract claim setC tfromH t
7:Rank evidence inEfor each claim with OpenCLIP (keep top 3 per claim)
8:Label each claim supported, insufficient, or contradicted
9:Keep supported claims
10:Rewrite contradicted claims; keep a rewrite only when it is supported
11:If insufficient claims remain, expandEwith additional neighbors and re-check
12:H t←the claims kept so far
13:untilevery claim is supported orT maxreached
14:H∗←H t
15:returnH∗
4 Methods
4.1 Agentic visual RAG framework
Fig. 1 illustrates the proposed Agentic Visual RAG framework for evidence-grounded land-use characterization. The
framework extends conventional Visual RAG pipelines by introducing an iterative reasoning and verification process
that evaluates the relationship between generated interpretations and visual evidence. In conventional RAG approaches,
retrieved evidence is typically incorporated into the generation process as contextual input. However, the retrieved
evidence does not necessarily establish that the resulting model-generated statements are supported by that information.
To address this limitation, the proposed framework treats image retrieval and evidence verification as an interconnected
process rather than two independent operations. The system first generates an initial interpretation of the input image,
which is then decomposed into individual verifiable claims. These claims guide the selection and evaluation of retrieved
visual evidence, allowing the framework to assess individual statements rather than solely relying on the overall cosine
similarity between images.
The framework consists of five stages: (1) initial visual interpretation, (2) geospatial claim extraction, (3) visual
evidence retrieval, (4) claim-conditioned evidence selection, and (5) claim-level verification and iterative refinement.
Unlike single-pass Visual RAG pipelines, the framework uses the verification step to determine whether additional
claim generation and refinement are necessary. This creates a feedback loop where retrieved evidence can directly
influence subsequent iterations, rather than being just used as supplementary context for initial generation.
4.2 Vision-language model and claim extraction
Implemented through Ollama, our framework enables us to plug different VLMs to provide a quick switch among the
vision-language backbones.
This verify-and-revise loop can run four different backbones served locally through Ollama: LLaVA-v1.6-Mistral-7B ,
which integrates a CLIP ViT-L/14 vision encoder with a Mistral-7B-Instruct-v0.2 language model to perform multimodal
reasoning, and three VLMs in the Qwen family: Qwen3-VL-2B ,Qwen3-VL-8B , and Qwen3-VL-8B-Thinking [15].
Prompts, fine-tuned ResNet retrieval, OpenCLIP evidence routing, and the iteration cap are held fixed, so differences
across evaluation results reflect the backbone rather than the retrieval pipeline.
For an input image I, the model generates an initial hypothesis H0describing relevant geospatial characteristics,
including dominant land use, transportation infrastructure, vegetation, water bodies, and built environments. A
structured prompting strategy is then used to decomposeH 0into atomic claims:
C={c 1, c2, . . . , c n},(1)
5

Cheng and Ushizima
where each claim represents an independently verifiable observation.
The decomposition of generated interpretations into atomic claims is an important component of the proposed framework.
Conventional image captioning or visual question-answering approaches generally produce holistic natural-language
descriptions. This makes it difficult to independently assess the evidential validity of individual statements. A single
interpretation may contain several observations with varying correctness. For example, an image description may
correctly identify an airplane and a taxiway while simultaneously introducing unsupported assumptions about its
function or color.
By representing each part of the interpretation as a one-line sentence, each claim can be independently evaluated against
the query and retrieved reference images. Claims that are labeled as insufficient or unsupported will be re-generated,
while supported claims are retained for the final response. This design conceptually relates to claim decomposition and
verification approaches in natural language processing, where complex problems are separated into smaller propositions
that can be assessed against available evidence. This approach prevents an otherwise accurate interpretation from being
discarded simply because it contains one or more unsupported statements. It also allows the framework to evaluate the
reliability of model-generated content without assuming that the initial interpretation is entirely correct.
UC Merced
images + labelsResNet
(ImageNet init)Phase 1: Wonly
Phase 2:
stage 5 + WL2 Embedding
z(I)pyCBIR
indexQuery I
→top-k E
Adam10−3, then10−5 dropWafter training exclude queryoffline online
Figure 3: Offline fine-tuning and indexing pipeline for the ResNet retrieval backend. Phase 1 trains the bias-free head
Wwith a frozen backbone (Adam, initial learning rate 10−3); phase 2 fine-tunes ResNet stage 5 and W(Adam, initial
learning rate 10−5). The head is then discarded. The L2-normalized embeddings z(I) are indexed with pyCBIR and
queried online to retrieve top-kneighbors for claim verification.
4.3 Content-based image retrieval (CBIR)
Given an input image I, the CBIR module returns visually similar gallery images, which the VLM uses as external
evidence during claim verification. Those neighbors come from an L2-normalized ResNet embedding z(·), trained as
follows and indexed offline (Fig. 3).
To obtain domain-adapted embeddings, we fine-tune an ImageNet-pretrained ResNet50 [ 35,36] on UC Merced with
a two-phase transfer-learning strategy. Notice that the 42 evaluation queries are held out of the training. Images
are resized to 224×224 and split with a stratified 85%/15% train/validation partition (seed 42). Training uses light
augmentation (horizontal flip, brightness jitter of ±0.1 , and contrast jitter in [0.9,1.1] ). The network maps an image
to the 2048 -dimensional global-average-pool vector gGAP(I). During training, a dropout rate of 0.5is applied to
that vector before the normalization below. After dropout, the final embedding and the bias-free softmax over the 21
land-use classes are
z(I) =gGAP(I)
∥gGAP(I)∥ 2, p(y|I) = softmax(︁
Wz(I))︁
,(2)
where p(y|I) is the conditional probability that image Ibelongs to class y, and Wis the weight matrix of the final
classification layer, for W∈R21×2048and with no bias. Each class score is the projection of the unit vector z(I) onto
a learned direction. The head is trained with categorical cross-entropy. In phase 1, the ResNet50 backbone is frozen and
onlyWis trained. In phase 2, ResNet stage 5 ( conv5 ) is unfrozen and fine-tuned jointly with W. Both phases use
Adam optimizer [ 37] for at most 12 epochs with batch size 32. The initial learning rates are 10−3and10−5. Training
stops early if validation accuracy does not improve for 3 epochs, and the best weights are restored. The learning rate is
halved when validation loss plateaus for 2 epochs, down to a floor of10−6.
After training, Wis discarded and z(I) is the retrieval embedding. Embeddings are computed for the full gallery,
including the held-out queries, and indexed with pyCBIR. At query time, the same network embeds I, the query is
removed from the gallery, and images are ranked by cosine similarity
s(I, I i) =z(I)⊤z(Ii).(3)
6

Agentic Visual RAG for Land-Use Characterization
The module returns a setEwith thekimages with the top scoress i, as in Eq. 4.
E={(I 1, s1),(I2, s2), . . . ,(I k, sk)}.(4)
These neighbors serve two roles: they are the evidence for claim verification, and they provide a class prior. The
majority class ˆcof the neighbors’ gallery folder names and its vote share ρare computed before the initial interpretation.
Ifρ≥0.5 ,ˆcis written into the observation and claim prompts that produce H0, together with the statement that the
most similar gallery images carry this label, an instruction to keep that characterization unless the query image clearly
conflicts, and a requirement that at least one claim name ˆcand no other class. A scene claim stating ˆcis then inserted
as supported and is not verified, because checking it against the same neighbors would be circular. If ρ <0.5 ,H0is
generated without a class name, and ˆcis added after the loop only if no kept claim states a class. The query’s own label
is never provided, and the query is excluded from the gallery.
To investigate the effect of feature representation on retrieval performance, we evaluated this embedding with two
baselines that use the same cosine ranking and the same query exclusion. These include: (1) LeNet-based features [ 38]
from a pyCBIR network trained on the gallery, (2) features extracted from pretrained deep learning models (e.g.,
ImageNet-pretrained ResNet [ 35,36]). The comparison between feature extraction approaches provides insight into
whether learned deep visual representations improve the retrieval of relevant geospatial reference imagery compared
with conventional image descriptors. Our retrieval quality findings for the three embeddings are reported in Table 4 and
Fig. 4.
Table 1: Criteria used for claim-level task accuracy.
Label Example claim Predicted Label Correct
baseballdiamond “The image depicts an outdoor baseball field with a well-
maintained infield.”baseballdiamond True
freeway “The image depicts a scene on an interstate highway.” freeway True
chaparral “This is an image of a desert landscape with cacti.” desert False
baseballdiamond “The image is an open field with a mound that might be a sand
pit.”openfield False
4.4 Claim verification
Prior to claim verification, we apply claim-conditioned evidence routing with OpenCLIP (ViT-B/32) [ 39]. For each
claim, images in the retrieved pool are scored by image-text similarity, and the top three candidates are retained. The
VLM subsequently evaluates the claim with respect to the query image and this selected evidence subset, producing one
of three verification outcomes:
vi=fVLM(ci, I, E i), v i∈ {supported,insufficient,contradicted},(5)
where Eiis the OpenCLIP-selected set of three neighbor images for claim ci. The class name is not part of the
verification prompt. The scene claim that names the majority class is inserted as supported and is not verified. Claims
classified as insufficient or contradicted initiate an additional refinement cycle. The class name and the list of gallery
class names are provided in the final-response prompt when a kept claim states the class.
4.5 Implementation and evaluation
The framework was implemented in Python using Ollama (LLaV A-v1.6-Mistral-7B and three Qwen3-VL backbones)
for vision-language inference, pyCBIR for image retrieval, and OpenCLIP ViT-B/32 for claim-conditioned evidence
selection. The retrieval database consisted of indexed remote sensing images with associated class labels. Consistent
prompts and retrieval parameters were used across experiments.
For content-based retrieval, we retrieve the top- k=10 neighbors under Eq. (3)and allow up to Tmax=5verification–
refinement iterations. OpenCLIP retains the top three claim-conditioned evidence images from this retrieved pool, as
described above.
We evaluate on the UC Merced Land Use Dataset using two baselines: (i) direct VLM inference without retrieval or
claim verification, and (ii) an agentic ablation without image retrieval, where the same claim verification and refinement
loop operates on the query image only (no pyCBIR neighbors).
7

Cheng and Ushizima
Table 2: Computational components used in the proposed Agentic Visual RAG framework.
Component Role in Framework
Python Runs the agent loop, retrieval, verification, and evaluation.
Ollama Serves LLaV A and three Qwen3-VL models locally through its native
chat API atlocalhost:11434.
LLaV A-v1.6-Mistral-7B and
Qwen3-VLVLMs used for geospatial image initial interpretation, claim generation,
claim verification, and final response.
ResNet50 (TensorFlow) Fine-tunes an ImageNet ResNet50 on UC Merced and produces the
2048-dimensional L2-normalized embeddings indexed for retrieval.
pyCBIR The CBIR framework used to retrieve visually similar images as
contextual evidence during verification.
OpenCLIP ViT-B/32 Image-text similarity model used for claim-conditioned evidence routing
by selecting the top three relevant images from the retrieved evidence
pool.
Streamlit Local interactive interface used to demonstrate the end-to-end Agentic
Visual RAG workflow, including image upload, retrieval visualization,
claim verification, and final interpretation.
Task-accuracy and claim-level hallucination labels were assigned by human review of each system’s final response and
final claims. The gold class is the UC Merced folder label of the query image, and the predicted label is the land-use
class implied by that response. We provide examples of our task accuracy criteria in Table 1. A response is marked
correct when the predicted label is the gold class or a clear paraphrase of it, and incorrect when it names a different
class or is too vague to assign one. The first row is accepted because it directly names “baseball field” within the claim.
In the second row, “interstate highway” is accepted as a paraphrase of freeway. The third row is incorrect because
desert is a different class from chaparral. The fourth row is incorrect because it describes a field and a mound without
identifying a baseball diamond.
Table 3 highlights examples of criteria used for claim-level hallucination annotation. Annotators judged each fi-
nal claim against the query image: a claim was labeled hallucinated if it asserted an object, attribute, count, spa-
tial relationship, or contextual fact that was not directly observable or reasonably inferred from the query pix-
els. Reasonable scene-level inferences (e.g., identifying an airport from visible runways and aircraft) were not
considered hallucinations when adequately supported by the query. For Agentic Visual RAG, the VLM verifier’s
supported /insufficient /contradicted label was not referenced; a claim marked supported in the loop could
still be annotated as hallucinated if it did not match the query. The verification labels are solely for the keep/rewrite
loop at inference time; hallucination annotation is an independent human judgment of the final claims and does not
reuse those labels as ground truth.
Table 3: Criteria used for claim-level hallucination annotation.
Example claim Hallucinated Reason
“The image contains a runway.” False A runway is clearly visible in the query image.
“There are approximately 20 parked
aircraft.”True Aircraft are not visible in the image.
“This is likely an airport.” False Reasonable interpretation supported by visible runway
and surrounding infrastructure.
“The scene is located in California.” True Geographic location cannot be determined from the
available visual evidence.
5 Results
The Agentic Visual RAG framework rests on two assumptions: that the retrieval engine returns visually and semantically
relevant neighbors, and that grounding VLM claims in this retrieved evidence improves interpretation beyond what the
VLM achieves alone. We therefore report two complementary evaluations, each targeting one of these assumptions.
8

Agentic Visual RAG for Land-Use Characterization
Table 4: Retrieval performance of different feature extraction methods on the UC Merced Land Use Dataset.
Metric LeNet Frozen ResNet Fine-tuned ResNet
mAP0.497 0.9220.952
P@50.381 0.8810.929
P@100.360 0.8260.888
Agricultural 0.953 1.0 1.0
Airplane 0.573 1.0 1.0
Baseball Diamond 0.426 1.0 1.0
Beach 0.932 1.0 1.0
Buildings 0.470 0.690 0.792
Chaparral 1.0 0.974 0.988
Dense Residential 0.169 0.863 0.858
Forest 0.794 1.0 1.0
Freeway 0.429 0.953 1.0
Golf Course 0.532 0.894 0.988
Harbor 0.939 1.0 1.0
Intersection 0.000 0.901 1.0
Medium Residential 0.071 0.860 0.778
Mobile Home Park 0.098 1.0 1.0
Overpass 0.100 0.895 1.0
Parking Lot 0.501 1.0 1.0
River 0.687 0.971 0.854
Runway 0.583 1.0 1.0
Sparse Residential 0.500 0.820 1.0
Storage Tanks 0.403 0.723 0.872
Tennis Court 0.271 0.812 0.860
First, we assess content-based retrieval quality under three feature extractors, since the evidence available to the agent
can only be as good as the neighbors pyCBIR returns (Table 4 and Fig. 4). Second, we evaluate end-to-end land-use
interpretation quality for three configurations: direct VLM inference, an agentic ablation without image retrieval, and
the full Agentic Visual RAG system (Tables 5- 6 and Fig. 5).
Comparing these configurations isolates the contribution of the agentic loop from that of retrieved visual evidence.
Interpretation metrics were obtained on a frozen stratified split of 42 queries (two images per UC Merced class; seed 42),
which guarantees that every land-use category is represented. Because each output required manual review of its claims
and supporting evidence, a time-intensive process, we limited the human evaluation to this stratified subset.
5.1 Retrieval performance
Table 4 compares LeNet features, frozen ImageNet ResNet embeddings, and ResNet embeddings fine-tuned on UC
Merced. Retrieval performance is evaluated using mean Average Precision (mAP), which measures the overall ranking
quality across all retrieved images, Precision@5 (P@5), which is the proportion of relevant images among the top
five retrieved results, and Precision@10 (P@10), which measures the proportion of relevant images within the top ten
retrieved results.
Fine-tuned ResNet retrieval outperforms both alternatives, reaching mAP 0.952 , P@5 0.929 , and P@10 0.888 . Frozen
ResNet already provides strong neighborhood quality (mAP 0.922 ), whereas LeNet remains far weaker (mAP 0.497 )
and fails on several structurally similar built classes (e.g., intersection, medium residential, mobile home park, and
dense residential). Per-class average precision for the fine-tuned model performs well for most scenes, with residual
difficulty mainly on buildings, dense/medium residential, and rivers. Based on these results, fine-tuned ResNet retrieval
was used as the default evidence backend for Agentic Visual RAG.
The qualitative differences between LeNet, Frozen ResNet, and Fine-tuned ResNet are also evident from the retrieved
images shown in Fig. 4. All three panels retrieve neighbors for the same freeway query, 810.jpg. LeNet correctly
retrieves freeway images for the first five neighbors, and many of the remaining neighbors belong to the runway class.
Frozen ResNet improves retrieval by returning all freeway images, though the last two are freeways of a lighter shade
9

Cheng and Ushizima
(a) LeNet
(b) Frozen ResNet
(c) Fine-tuned ResNet
Figure 4: Comparison of retrieval results produced by LeNet, Frozen ResNet, and Fine-tuned ResNet.
than the query. The fine-tuned ResNet also returns all freeway images, and those neighbors are closer to the query in
appearance. On this example, domain-specific fine-tuning separates freeway from the visually similar runway class and
keeps neighbors that match the query more closely.
5.2 Land-use interpretation performance
We evaluate each run with four metrics. Task accuracy refers to the fraction of queries for which the system’s final
response correctly identifies the ground-truth land-use class. Hallucination ratio is the fraction of final claims annotated
as hallucinated according to the claim-level hallucination criteria shown in Table 3. Hallucinations per query and claims
per query are reported as complementary summary statistics.
Table 5 summarizes task accuracy and hallucination metrics across four backbones: LLaV A-v1.6-Mistral-7B, Qwen3-
VL-2B, Qwen3-VL-8B, Qwen3-VL-8B-Thinking. Prompts, fine-tuned ResNet retrieval ( k=10 ), OpenCLIP evidence
routing, the iteration cap ( Tmax=5), the 42-query split, and the hallucination rubric are unchanged. Agentic Visual
RAG raises task accuracy for every backbone. LLaV A-v1.6-Mistral-7B improves from 69.05% to92.86% . The three
10

Agentic Visual RAG for Land-Use Characterization
Table 5: Land-use interpretation for four VLM backbones under direct inference, the agentic loop without image
retrieval, and full Agentic Visual RAG. Green marks the best Agentic Visual RAG value in each metric.
Backbone SettingTask
acc. (%)Hallu.
(%)Hallu.
/queryClaims
/query
LLaV A-v1.6-Mistral-7B VLM-only 69.05 21.90 1.10 5.00
Agentic (no retrieval) 45.24 46.05 1.67 3.62
Agentic Visual RAG92.8628.85 1.07 3.71
Qwen3-VL-2B VLM-only 38.10 25.24 1.26 5.00
Agentic (no retrieval) 42.86 24.26 0.98 4.02
Agentic Visual RAG92.8619.67 0.86 4.36
Qwen3-VL-8B VLM-only 57.14 16.67 0.83 5.00
Agentic (no retrieval) 59.52 38.93 1.21 3.12
Agentic Visual RAG 90.48 23.26 0.71 3.07
Qwen3-VL-8B-Thinking VLM-only 47.62 22.49 1.12 4.98
Agentic (no retrieval) 38.10 32.77 0.93 2.83
Agentic Visual RAG 90.4818.75 0.573.05
Qwen3-VL models start lower under direct inference ( 38.10% –57.14% ) and reach 90.48% –92.86% with retrieved
neighbors. Per-class results for each backbone are reported in Appendix A (Tables 7–10).
These accuracy gains should not be attributed to claim verification. In Agentic Visual RAG, the top- kneighbors are
retrieved before the initial interpretation, and their majority class is written into the prompts that produce H0. At
least one claim must spell the class label or a synonym, and the scene claim that states it is marked supported without
verification. Neither baseline receives this neighbor vote. In the 42-image split, the majority class held at least half
of the kneighbors for every query ( ρ≥0.5 ), and a k-nearest-neighbor vote on the same embedding alone is correct
on 39 of 42 queries ( 92.86% ,k=10 ). Agentic Visual RAG matches this precision with LLaV A-v1.6-Mistral-7B and
Qwen3-VL-2B ( 92.86% ), while Qwen3-VL-8B and Qwen3-VL-8B-Thinking reach 90.48% , one image fewer. On
those extra misses the CBIR vote was correct, but the VLM rewrote or ignored the class in its final response. The vote
therefore acts on H0as a soft prior rather than a fixed label, which is why Agentic Visual RAG can fall short of pure
k-NN accuracy. Beyond these overrides, the remaining errors in all four backbones fall on visually similar classes,
dense residential, medium residential, and buildings, where every backbone scores 0.5 under Agentic Visual RAG
(Appendix A). The near-ceiling accuracy from 2B to 8B-Thinking is consistent with retrieval supplying most of the
label signal.
Agentic ablation without gallery retrieval consistently performs below the full system for every backbone. Task
precision falls below direct inference for LLaV A-v1.6-Mistral-7B ( 45.24% ) and Qwen3-VL-8B-Thinking ( 38.10% ),
and increases only to 42.86% and59.52% for Qwen3-VL-2B and Qwen3-VL-8B. Because this ablation removes both
the class label and the neighbor images used in verification, it does not separate their effects.
The hallucination ratio and hallucinations per query move differently under Agentic Visual RAG. Hallucinations per
query fall for every backbone, but the ratio does not: it falls for Qwen3-VL-2B, from 25.24% to19.67% , and for
Qwen3-VL-8B-Thinking, from 22.49% to18.75% . However, the ratio rises for LLaV A-v1.6-Mistral-7B, from 21.90%
to28.85% , and for Qwen3-VL-8B, from 16.67% to23.26% . For those two backbones, the hallucination ratio rises
even though hallucinations per query fall (from 1.10 to1.07 and from 0.83 to0.71). The loop keeps fewer claims per
query ( 3.71 and3.07, versus 5.00 under direct inference), so a higher fraction of the retained claims can be hallucinated
even as hallucinations per query decline. Among the Agentic Visual RAG runs, the thinking model has the lowest
ratio ( 18.75% ) and the fewest hallucinations per query ( 0.57, also the lowest in the table). Even after verification,
18.75%–28.85%of retained claims are hallucinated.
5.3 Token limits and query latency
The accuracy in Table 5 leaves open what each backbone costs to run. Table 6 reports the token limits used in these
runs and the time taken for each query. The context window is the maximum number of tokens one call can hold,
covering the prompt, the encoded image, and the generated reply: 8192 for LLaV A-v1.6-Mistral-7B and 16384 for each
Qwen3-VL model. The output cap is the maximum number of new tokens the model may write in that reply. The three
instruct models are limited to 1000 new tokens on every call. Qwen3-VL-8B-Thinking uses the limit of the individual
call, and the largest of those limits is 1200. Both token columns are the limits configured for the reported runs. The
latency columns are measured. For each of the 42 queries, the evaluation recorded the wall-clock time of that query’s
11

Cheng and Ushizima
full procedure: direct generation for VLM-only, the verify-and-revise loop on the query image alone when retrieval is
omitted, and the same loop together with image retrieval for Agentic Visual RAG. Each latency entry is the median of
those 42 times. The last column is the slowest Agentic Visual RAG query.
These measurements separate the accuracy result from the cost of obtaining it. The Qwen3-VL models share the
same context window, and their output caps differ by at most 200 tokens, so the latency gap is not a larger token
allowance. Qwen3-VL-2B under Agentic Visual RAG reaches 92.86% task accuracy at a median of 31 s per query.
Qwen3-VL-8B-Thinking reaches 90.48% at a median of 534 s. One thinking query, intersection/1113.jpg , took
1185 s, and the mean for that model is 518 s. The thinking model still produces the lowest hallucination rate in Table 5,
0.57 hallucinations per query compared to the 0.86 for Qwen3-VL-2B. The full loop is the slowest setting for every
backbone, and direct inference is the fastest, which is the time cost of repeated claim checks. Read with the accuracy
table, the smaller instruct model collects the task-accuracy gain from retrieved neighbors at a much lower latency, and
the extra minutes spent by the thinking model go with its lower hallucination rate.
5.4 Representative workflow demonstration
To demonstrate the end-to-end functionality of the proposed Agentic Visual RAG framework, Fig. 5 shows a representa-
tive workflow assembled from outputs through the local Streamlit. The example illustrates how a user-provided remote
sensing image is processed through initial interpretation, claim extraction, evidence retrieval, claim verification, and
final response refinement.
The workflow demonstrates how the framework integrates visual retrieval and iterative verification into the interpretation
process. Panel (1) is the query image and panel (2) shows the retrieved gallery neighbors. Panel (3) assigns each
extracted claim a verification label ( supported ,insufficient , orcontradicted ) at the final iteration. Panel (4) is
the final interpretation after keeping only the supported claims, and adding the CBIR neighbor-vote class. In this freeway
example, “Dark-colored vehicles, including black and red, are distributed across the lanes,” is marked as supported and
is kept, while “The roadway features multiple parallel lanes with visible asphalt texture in light grayish-brown tones” is
marked as insufficient and dropped.
6 Discussion
The experimental results separate the contributions of retrieval and claim verification. Task accuracy rises mainly
because retrieved neighbors supply a class prior: a k-NN vote on the same embeddings reaches 92.86% , matching or
exceeding Agentic Visual RAG, while the no-retrieval ablation stays far below. Verification still changes the textual
output. Hallucinations per query fall for every backbone, and the hallucination ratio falls for Qwen3-VL-2B and
Qwen3-VL-8B-Thinking, though it rises for LLaV A-v1.6-Mistral-7B and Qwen3-VL-8B even as per-query counts
decline. Even after the loop, 18.75% –28.85% of retained claims remain hallucinated. Retrieval and verification are
therefore complementary rather than interchangeable: neighbors drive the class label, and verification only partly filters
the remaining claims. That dependence on neighbors makes retrieval quality central.
The comparison of retrieval models further illustrates the importance of evidence quality. Fine-tuning the ResNet
retrieval model on remote sensing imagery produced highly discriminative embeddings that consistently retrieved
semantically similar land-use scenes. Claim verification assumes well-matched neighbors; poorly matched references
would provide ambiguous or misleading evidence.
The no-retrieval ablation isolates the role of external evidence. With the same verify-and-revise procedure but no gallery
neighbors, task accuracy fell for LLaV A-v1.6-Mistral-7B ( 69.05% to45.24% ) and Qwen3-VL-8B-Thinking ( 47.62%
to38.10% ), and rose by at most 4.8 points for Qwen3-VL-2B and Qwen3-VL-8B. The hallucination ratio rose for
three of four backbones, by 10 to 24 points, and was essentially unchanged for Qwen3-VL-2B. This indicates that
Table 6: Token limits and measured per-query latency on the 42-image split.
Median latency (seconds per query)
ModelContext window
(tokens)Output cap
(tokens)VLM-onlyAgentic
(no retrieval)Agentic
Visual RAGLongest query
(seconds)
LLaV A-v1.6-Mistral-7B 8192 1000 26 47 116 2619
Qwen3-VL-2B 16384 1000 10 13 31 49
Qwen3-VL-8B 16384 1000 29 46 107 272
Qwen3-VL-8B-Thinking 16384≤1200 117 211 534 1185
12

Agentic Visual RAG for Land-Use Characterization
(1) Query Image (2) Retrieved Evidence
(4) Final Response
(3) Iteration 5/5
This is a freeway image depicting a multi-lane roadway with dark-colored vehicles, including black and red,
distributed across the lanes. The roadway is bordered by distinct patches of green vegetation on one side, forming a
visible natural boundary alongside the asphalt. The scene captures the typical linear layout of a highway with moving
traffic and adjacent greenery .VerificationRevised Claims:
Figure 5: Representative Streamlit output for a freeway query. (1) user-provided query image, (2) retrieved visually
similar images, (3) claim-level verification results, and (4) final evidence-grounded interpretation.
iterative self-verification alone does not reduce hallucinations when the model has no new evidence to check against.
The cross-model results point the same way: without retrieval, backbones span 38.10% to59.52% accuracy, but with
retrieved neighbors, all four reach 90.48% to92.86% , and the 2B model comes within one image of the 8B-Thinking
model. This indicates that retrieved evidence accounts for more of the accuracy than backbone scale in this setting,
though we did not vary retrieval quality within the agentic loop, so this comparison does not test the effect of evidence
quality.
Although this work focuses on land-use characterization, the proposed framework represents a more general approach to
evidence-grounded visual reasoning. Many remote sensing tasks, such as disaster assessment, infrastructure monitoring,
environmental change detection, and ecological analysis, require not only accurate predictions but also evidence that
supports those predictions. The iterative retrieval-and-verification paradigm explored here may therefore provide a
foundation for more transparent AI systems in a broader range of scientific imaging applications.
Limitations:Several design choices limit what the results can show. The retrieval gallery and the query images come
from the same dataset, and the retrieval embedding is fine-tuned on the same 21 classes. The 42 evaluation images are
excluded from those weight updates, but the other images of each class remain both training examples and eligible
neighbors. On the held-out queries this still produces strong same-class retrieval (mAP 0.952). The accuracy gains we
report therefore combine two effects that this study does not separate: the benefit of receiving highly relevant reference
images, and the benefit of claim-level verification and refinement. Our ablation removes retrieval and shows that the
verification loop alone does not help. We also did not evaluate a single-pass Visual RAG setting or a loop restricted
to one iteration. Consequently, more experiments are required to attribute the improvement to iterative verification
specifically, and claims of outperforming single-step retrieval is to be verified.
13

Cheng and Ushizima
The evaluation is also small and manually labeled. Results use 42 queries (two per class), a single seed, and lack
confidence intervals, so differences of a few points correspond to one or two images. Per-class entries in Appendix A
take only the values 0, 0.5, or 1 and should be read accordingly. Task accuracy and claim-level hallucination labels were
assigned by human review under the criteria in Tables 1 and 3, without a second annotator or an agreement statistic.
The hallucination ratio depends on the number of claims retained, which falls when unsupported claims are filtered,
so for Qwen3-VL-8B the ratio rose (16.67% to 23.26%) even as hallucinations per query fell (0.83 to 0.71, with 5.00
to 3.07 claims per query). UC Merced is a small, closed-set benchmark of 21 classes, and results may not transfer to
noisier archives, other sensors, or open-ended queries.
Also, experiments were limited to the UC Merced dataset, which contains relatively well-defined land-use categories.
Additional evaluation on larger and more diverse remote sensing datasets is necessary to assess the generalization to
more complex scenes, multiple imaging modalities, and temporally varying environments. Finally, the near-ceiling
retrieval performance achieved on this benchmark may not translate directly to operational archives containing noisier
or less homogeneous imagery. Future work should add the baselines above, evaluate retrieval from a gallery distinct
from the query source, and use larger, independently annotated test sets.
7 Conclusion
We presented an Agentic Visual RAG framework for evidence-grounded land-use characterization that couples CBIR
with iterative claim extraction, OpenCLIP-conditioned evidence routing, and VLM-based claim verification. In the UC
Merced dataset, fine-tuned ResNet retrieval provides highly relevant neighbors, and Agentic Visual RAG improves
task accuracy for all four backbones, with 92.86% for LLaV A-v1.6-Mistral-7B and Qwen3-VL-2B and 90.48% for
Qwen3-VL-8B and Qwen3-VL-8B-Thinking. Hallucinations per query fall in every case. An ablation without image
retrieval stays well below the full system, showing that the agentic loop requires retrieved visual evidence to realize
these gains. Together, these results indicate that reliable geospatial VLMs should not only retrieve reference imagery,
but also verify and refine claims against that evidence before answering. Future work will extend the framework beyond
closed-set aerial scene characterization to broader scientific image analysis settings.
Acknowledgments
This work was supported in part by the U.S. Department of Energy, Office of Science, Office of Workforce Development
for Teachers and Scientists (WDTS) under the Science Undergraduate Laboratory Internship (SULI) program. This
work was partially supported by the LBNL LDRD project ADTM as well as the projects ASCRIBE and CAMERA,
maintained by the DOE ASCR under Contract No. DE-AC02-05CH11231.
Data and code availability
The UC Merced Land Use Dataset [ 32] is available at https://vision.ucmerced.edu/datasets/ . Code will be
available athttps://github.com/dani-lbnl/raggedpycbirupon clearing LBNL IPO.
References
[1] John R. Jensen.Introductory Digital Image Processing: A Remote Sensing Perspective. Pearson, 2015.
[2]Xiao Xiang Zhu, Devis Tuia, Lichao Mou, Gui-Song Xia, Liangpei Zhang, Feng Xu, and Friedrich Fraundorfer.
Deep learning in remote sensing: A comprehensive review and list of resources.IEEE Geoscience and Remote
Sensing Magazine, 5(4):8–36, 2017.
[3]Lei Ma, Yu Liu, Xueliang Zhang, Yuanxin Ye, Gaofei Yin, and Brian Alan Johnson. Deep learning in remote
sensing applications: A meta-analysis and review.ISPRS Journal of Photogrammetry and Remote Sensing,
152:166–177, 2019.
[4]Haotian Liu, Chunyuan Li, Qingyang Wu, and Yong Jae Lee. Visual instruction tuning.Advances in neural
information processing systems, 36:34892–34916, 2023.
[5]Jinze Bai, Shuai Bai, Yunfei Chu, Zeyu Cui, Kai Dang, Xiaodong Deng, Yang Fan, Wenbin Ge, Yu Han, Fei
Huang, et al. Qwen technical report.arXiv preprint arXiv:2309.16609, 2023.
[6]Fan Liu, Delong Chen, Zhangqingyun Guan, Xiaocong Zhou, Jiale Zhu, Qiaolin Ye, Liyong Fu, and Jun Zhou.
Remoteclip: A vision language foundation model for remote sensing.IEEE Transactions on Geoscience and
Remote Sensing, 62:1–16, 2024.
14

Agentic Visual RAG for Land-Use Characterization
[7]Kartik Kuckreja, Muhammad Sohail Danish, Muzammal Naseer, Abhijit Das, Salman Khan, and Fahad Shahbaz
Khan. Geochat: Grounded large vision-language model for remote sensing. InProceedings of the IEEE/CVF
Conference on Computer Vision and Pattern Recognition, pages 27831–27840, 2024.
[8]Jiaqi Liu, Ronghao Fu, Lang Sun, Haoran Liu, Xiao Yang, Weipeng Zhang, Xu Na, Zhuoran Duan, and Bo Yang.
Skymoe: A vision-language foundation model for enhancing geospatial interpretation with mixture of experts. In
Proceedings of the AAAI Conference on Artificial Intelligence, pages 7168–7178, 2026.
[9]Hanchao Liu, Wenyuan Xue, Yifei Chen, Dapeng Chen, Xiutian Zhao, Ke Wang, Liping Hou, Rongjun Li, and
Wei Peng. A survey on hallucination in large vision-language models, 2024.
[10] Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich
Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, Sebastian Riedel, and Douwe Kiela. Retrieval-augmented
generation for knowledge-intensive NLP tasks. InAdvances in Neural Information Processing Systems, volume 33,
pages 9459–9474, 2020.
[11] Shi Yu, Chaoyue Tang, Bokai Xu, Junbo Cui, Junhao Ran, Yukun Yan, Zhenghao Liu, Shuo Wang, Xu Han,
Zhiyuan Liu, and Maosong Sun. VisRAG: Vision-based retrieval-augmented generation on multi-modality
documents. InInternational Conference on Learning Representations, 2025.
[12] Andrew Ng. Agentic design patterns part 2: Reflection. The Batch, DeepLearning.AI, March 2024.
[13] Andrew Ng. Agentic design patterns part 4: Planning. The Batch, DeepLearning.AI, April 2024.
[14] Aditi Singh, Abul Ehtesham, Saket Kumar, and Tala Talaei Khoei. Enhancing AI systems with agentic workflows
patterns in large language model. In2024 IEEE World AI IoT Congress (AIIoT), pages 527–532, 2024.
[15] Shuai Bai, Yuxuan Cai, Ruizhe Chen, Keqin Chen, Xionghui Chen, Zesen Cheng, Lianghao Deng, Wei Ding,
Chang Gao, Chunjiang Ge, Wenbin Ge, Zhifang Guo, Qidong Huang, Jie Huang, Fei Huang, Binyuan Hui,
Shutong Jiang, Zhaohai Li, Mingsheng Li, Mei Li, Kaixin Li, Zicheng Lin, Junyang Lin, Xuejing Liu, Jiawei Liu,
Chenglong Liu, Yang Liu, Dayiheng Liu, Shixuan Liu, Dunjie Lu, Ruilin Luo, Chenxu Lv, Rui Men, Lingchen
Meng, Xuancheng Ren, Xingzhang Ren, Sibo Song, Yuchong Sun, Jun Tang, Jianhong Tu, Jianqiang Wan, Peng
Wang, Pengfei Wang, Qiuyue Wang, Yuxuan Wang, Tianbao Xie, Yiheng Xu, Haiyang Xu, Jin Xu, Zhibo Yang,
Mingkun Yang, Jianxin Yang, An Yang, Bowen Yu, Fei Zhang, Hang Zhang, Xi Zhang, Bo Zheng, Humen
Zhong, Jingren Zhou, Fan Zhou, Jing Zhou, Yuanzhi Zhu, and Ke Zhu. Qwen3-vl technical report.arXiv preprint
arXiv:2511.21631, 2025.
[16] Gilles Quentin Hacheme, Girmaw Abebe Tadesse, Caleb Robinson, Akram Zaytar, Rahul Dodhia, and Juan M.
Lavista Ferres. GeoVision Labeler: Zero-shot geospatial classification with vision and language models.arXiv
preprint arXiv:2505.24340, 2025.
[17] Ritendra Datta, Dhiraj Joshi, Jia Li, and James Z. Wang. Image retrieval: Ideas, influences, and trends of the new
age.ACM Computing Surveys, 40(2):1–60, 2008.
[18] Begüm Demir and Lorenzo Bruzzone. Hashing-based scalable remote sensing image search and retrieval in large
archives.IEEE Transactions on Geoscience and Remote Sensing, 54(2):892–904, 2016.
[19] Congcong Wen, Yiting Lin, Xiaokang Qu, Nan Li, Yong Liao, Hui Lin, and Xiang Li. RS-RAG: Bridging remote
sensing imagery and comprehensive knowledge with a multi-modal dataset and retrieval-augmented generation
model.arXiv preprint arXiv:2504.04988, 2025.
[20] Zilun Zhang, Haozhan Shen, Tiancheng Zhao, Zian Guan, Bin Chen, Yuhao Wang, Xu Jia, Yuxiang Cai, Yongheng
Shang, and Jianwei Yin. Enhancing ultra high resolution remote sensing imagery analysis with ImageRAG.arXiv
preprint arXiv:2411.07688, 2024.
[21] Aman Madaan, Niket Tandon, Prakhar Gupta, Skyler Hallinan, Luyu Gao, Sarah Wiegreffe, Uri Alon, Nouha
Dziri, Shrimai Prabhumoye, Yiming Yang, Shashank Gupta, Bodhisattwa Prasad Majumder, Katherine Hermann,
Sean Welleck, Amir Yazdanbakhsh, and Peter Clark. Self-Refine: Iterative refinement with self-feedback. In
Advances in Neural Information Processing Systems, volume 36, 2023.
[22] Akari Asai, Zeqiu Wu, Yizhong Wang, Avirup Sil, and Hannaneh Hajishirzi. Self-RAG: Learning to retrieve,
generate, and critique through self-reflection. InInternational Conference on Learning Representations, 2024.
[23] Shi-Qi Yan, Jia-Chen Gu, Yun Zhu, and Zhen-Hua Ling. Corrective retrieval augmented generation.arXiv preprint
arXiv:2401.15884, 2024.
[24] Aditi Singh, Abul Ehtesham, Saket Kumar, Tala Talaei Khoei, and Athanasios V . Vasilakos. Agentic retrieval-
augmented generation: A survey on agentic RAG, 2025.
[25] Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, and Yuan Cao. React:
Synergizing reasoning and acting in language models.arXiv preprint arXiv:2210.03629, 2022.
15

Cheng and Ushizima
[26] Wenjia Xu, Zijian Yu, Boyang Mu, Zhiwei Wei, Yuanben Zhang, Guangzuo Li, and Mugen Peng. RS-Agent:
Automating remote sensing tasks through intelligent agent.arXiv preprint arXiv:2406.07089, 2024.
[27] Niloufar Alipour Talemi, Julia Boone, and Fatemeh Afghah. Agentic AI in remote sensing: Foundations, taxonomy,
and emerging systems.arXiv preprint arXiv:2601.01891, 2026.
[28] Sneha Rao, Shaina Raza, and Dhanesh Ramachandram. CaVe-VLM-CoT: An interpretable vision-language model
framework, 2026.
[29] Sewon Min, Kalpesh Krishna, Xinxi Lyu, Mike Lewis, Wen-tau Yih, Pang Wei Koh, Mohit Iyyer, Luke Zettlemoyer,
and Hannaneh Hajishirzi. FActScore: Fine-grained atomic evaluation of factual precision in long form text
generation. InProceedings of the Conference on Empirical Methods in Natural Language Processing, 2023.
[30] Dongyu Ru, Lin Qiu, Xiangkun Hu, Tianhang Zhang, Peng Shi, Shuaichen Chang, Cheng Jiayang, Cunxiang
Wang, Shichao Sun, Huanyu Li, Zizhao Zhang, Binjie Wang, Jiarong Jiang, Tong He, Zhiguo Wang, Pengfei
Liu, Yue Zhang, and Zheng Zhang. RAGChecker: A fine-grained framework for diagnosing retrieval-augmented
generation. InAdvances in Neural Information Processing Systems, volume 37, pages 21999–22027, 2024.
[31] Yuelyu Ji. MRAG-Suite: A diagnostic evaluation platform for visual retrieval-augmented generation.arXiv
preprint arXiv:2509.24253, 2025.
[32] Yi Yang and Shawn Newsam. Bag-of-visual-words and spatial extensions for land-use classification. InProceed-
ings of the 18th SIGSPATIAL international conference on advances in geographic information systems, pages
270–279, 2010.
[33] Flavio H. D. Araujo, Romuere R. V . Silva, Fatima N. S. Medeiros, and Daniela M. Ushizima. Searchable datasets
in python: images across domains, experiments, algorithms and learning. InPyData San Francisco 2016, San
Francisco, CA, August 2016.
[34] Flávio H.D. Araújo, Romuere R.V . Silva, Daniela M. Ushizima, Mariana T. Rezende, Cláudia M. Carneiro,
Andrea G. Campos Bianchi, and Fátima N.S. Medeiros. Deep learning for cell image segmentation and ranking.
Computerized Medical Imaging and Graphics, 72:13–21, 2019.
[35] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. Deep residual learning for image recognition. In
Proceedings of the IEEE conference on computer vision and pattern recognition, pages 770–778, 2016.
[36] Jia Deng, Wei Dong, Richard Socher, Li-Jia Li, Kai Li, and Li Fei-Fei. Imagenet: A large-scale hierarchical image
database. In2009 IEEE conference on computer vision and pattern recognition, pages 248–255. Ieee, 2009.
[37] Diederik P Kingma and Jimmy Ba. Adam: A method for stochastic optimization.arXiv preprint arXiv:1412.6980,
2014.
[38] Yann LeCun, Léon Bottou, Yoshua Bengio, and Patrick Haffner. Gradient-based learning applied to document
recognition.Proceedings of the IEEE, 86(11):2278–2324, 1998.
[39] Mehdi Cherti, Romain Beaumont, Ross Wightman, Mitchell Wortsman, Gabriel Ilharco, Cade Gordon, Christoph
Schuhmann, Ludwig Schmidt, and Jenia Jitsev. Reproducible scaling laws for contrastive language-image learning.
InProceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 2818–2829, 2023.
16

Agentic Visual RAG for Land-Use Characterization
Appendix A Per-class task accuracy
Tables 7–10 report task accuracy for each UC Merced class on the 42-query split (two images per class, seed 42). An
entry is the fraction of those two images whose final response matches the gold class under direct VLM inference, the
agentic loop without image retrieval, and full Agentic Visual RAG.
Table 7: Per-class task accuracy for LLaV A-v1.6-Mistral-7B. Each entry is the ratio of correctly answered queries to the
two queries in that class.
Class VLM-only Agentic (no retrieval) Agentic Visual RAG
(ratio) (ratio) (ratio)
Agricultural 0.5 0.5 1.0
Airplane 1.0 1.0 1.0
Baseball Diamond 0.5 0.0 1.0
Beach 0.5 0.0 1.0
Buildings 1.0 1.0 0.5
Chaparral 0.0 0.5 1.0
Dense Residential 0.0 0.0 0.5
Forest 1.0 0.0 1.0
Freeway 1.0 0.5 1.0
Golf Course 0.5 1.0 1.0
Harbor 1.0 1.0 1.0
Intersection 1.0 1.0 1.0
Medium Residential 0.5 0.5 0.5
Mobile Home Park 0.0 0.5 1.0
Overpass 1.0 0.0 1.0
Parking Lot 1.0 1.0 1.0
River 1.0 0.5 1.0
Runway 1.0 0.5 1.0
Sparse Residential 0.5 0.0 1.0
Storage Tanks 1.0 0.0 1.0
Tennis Court 0.5 0.0 1.0
17

Cheng and Ushizima
Table 8: Per-class task accuracy for Qwen3-VL-2B. Each entry is the ratio of correctly answered queries to the two
queries in that class.
Class VLM-only Agentic (no retrieval) Agentic Visual RAG
(ratio) (ratio) (ratio)
Agricultural 0.0 0.0 1.0
Airplane 0.5 1.0 1.0
Baseball Diamond 0.5 1.0 1.0
Beach 0.5 0.0 1.0
Buildings 1.0 0.5 0.5
Chaparral 0.0 0.5 1.0
Dense Residential 0.0 0.0 0.5
Forest 0.5 0.5 1.0
Freeway 0.5 1.0 1.0
Golf Course 0.5 0.5 1.0
Harbor 1.0 1.0 1.0
Intersection 1.0 1.0 1.0
Medium Residential 0.0 0.0 0.5
Mobile Home Park 0.0 0.5 1.0
Overpass 0.5 0.0 1.0
Parking Lot 1.0 1.0 1.0
River 0.0 0.0 1.0
Runway 0.0 0.0 1.0
Sparse Residential 0.0 0.0 1.0
Storage Tanks 0.0 0.0 1.0
Tennis Court 0.5 0.5 1.0
Table 9: Per-class task accuracy for Qwen3-VL-8B. Each entry is the ratio of correctly answered queries to the two
queries in that class.
Class VLM-only Agentic (no retrieval) Agentic Visual RAG
(ratio) (ratio) (ratio)
Agricultural 0.5 1.0 1.0
Airplane 0.5 1.0 1.0
Baseball Diamond 0.5 0.5 1.0
Beach 0.5 0.5 1.0
Buildings 0.5 1.0 0.5
Chaparral 0.5 0.5 0.5
Dense Residential 1.0 1.0 0.5
Forest 0.5 1.0 1.0
Freeway 1.0 1.0 1.0
Golf Course 0.0 0.0 1.0
Harbor 1.0 1.0 1.0
Intersection 1.0 1.0 1.0
Medium Residential 0.0 0.0 0.5
Mobile Home Park 0.5 0.5 1.0
Overpass 1.0 0.5 1.0
Parking Lot 1.0 1.0 1.0
River 1.0 0.5 1.0
Runway 0.0 0.0 1.0
Sparse Residential 0.0 0.0 1.0
Storage Tanks 0.5 0.0 1.0
Tennis Court 0.5 0.5 1.0
18

Agentic Visual RAG for Land-Use Characterization
Table 10: Per-class task accuracy for Qwen3-VL-8B-Thinking. Each entry is the ratio of correctly answered queries to
the two queries in that class.
Class VLM-only Agentic (no retrieval) Agentic Visual RAG
(ratio) (ratio) (ratio)
Agricultural 0.0 0.5 1.0
Airplane 1.0 0.5 1.0
Baseball Diamond 0.5 0.0 1.0
Beach 0.5 0.5 1.0
Buildings 1.0 0.0 0.5
Chaparral 1.0 1.0 0.5
Dense Residential 1.0 1.0 0.5
Forest 0.5 0.5 1.0
Freeway 0.5 0.5 1.0
Golf Course 0.0 0.0 1.0
Harbor 1.0 1.0 1.0
Intersection 0.5 0.0 1.0
Medium Residential 0.0 0.0 0.5
Mobile Home Park 0.0 0.0 1.0
Overpass 0.0 0.0 1.0
Parking Lot 1.0 1.0 1.0
River 1.0 1.0 1.0
Runway 0.0 0.0 1.0
Sparse Residential 0.0 0.0 1.0
Storage Tanks 0.0 0.0 1.0
Tennis Court 0.5 0.5 1.0
19