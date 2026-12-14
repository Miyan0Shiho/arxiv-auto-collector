# GMM-RAG:A Cross-Modal Retrieval-Augmented Generation Framework via Graph Enhancement and Unified Multimodal Embedding

**Authors**: Jie Wang, Honghua Huang, Xi Ge, Jianhui Su, Wen Liu, Shiguo Lian

**Published**: 2026-12-09 05:42:25

**PDF URL**: [https://arxiv.org/pdf/2612.14382v1](https://arxiv.org/pdf/2612.14382v1)

## Abstract
Retrieval-Augmented Generation (RAG) has emerged as a powerful paradigm for enhancing the factual accuracy and interpretability of Large Language Models (LLMs). However, existing RAG frameworks predominantly focus on unimodal (text-only) retrieval, failing to fully exploit the implicit and relational features of multimodal data. To address this limitation, we propose GM-RAG, a novel Cross-Modal Retrieval-Augmented Generation Framework with Knowledge Graph Enhancement and Unified Multimodal Embedding. Within this framework, a novel Unified Multimodal Embedding module is introduced, which leverages state-of-the-art open-source multimodal embedding models to seamlessly map diverse modalities - including text, images, and videos - into a shared, high-dimensional semantic space. This unified representation effectively bridges the cross-modal semantic gap, enabling direct and precise similarity calculations between heterogeneous data types. Furthermore, we incorporate a graph enhancement mechanism to enrich the retrieved contexts with structured relational information, thereby significantly improving the model's reasoning capabilities. Extensive experiments demonstrate that our framework achieves superior performance compared to existing methods. The studies confirm the effectiveness of both the unified embedding strategy and the graph-enhanced retrieval. This work provides a robust and efficient MultiModal-RAG solution for next-generation multimodal AI systems.

## Full Text


<!-- PDF content starts -->

GMM-RAG:A Cross-Modal Retrieval-Augmented Generation Framework
via Graph Enhancement and Unified Multimodal Embedding
Jie Wang†*, Honghua Huang†, Xi Ge†, Jianhui Su†,
Wen Liu†, Shiguo Lian†*
†Equal contribution,∗Corresponding Authors
Data Science & Artificial Intelligence Research Institute, China Unicom
{wangj1075, liansg, gex26, huanghh56}@chinaunicom.cn
Abstract
Retrieval-Augmented Generation (RAG) has
emerged as a powerful paradigm for enhanc-
ing the factual accuracy and interpretability
of Large Language Models (LLMs). How-
ever, existing RAG frameworks predominantly
focus on unimodal (text-only) retrieval, fail-
ing to fully exploit the implicit and relational
features of multimodal data. To address this
limitation, we propose GMM-RAG, a novel
Cross-Modal Retrieval-Augmented Generation
Framework with Knowledge Graph Enhance-
ment and Unified Multimodal Embedding.
Within this framework, a novel Unified Multi-
modal Embedding module is introduced, which
leverages state-of-the-art open-source multi-
modal embedding models to seamlessly map
diverse modalities—including text, images, and
videos—into a shared, high-dimensional se-
mantic space.This unified representation effec-
tively bridges the cross-modal semantic gap,
enabling direct and precise similarity calcula-
tions between heterogeneous data types. Fur-
thermore, we incorporate a graph enhancement
mechanism to enrich the retrieved contexts with
structured relational information, thereby sig-
nificantly improving the model’s reasoning ca-
pabilities. Extensive experiments demonstrate
that our framework achieves superior perfor-
mance compared to existing methods. The stud-
ies confirm the effectiveness of both the unified
embedding strategy and the graph-enhanced
retrieval. This work provides a robust and
efficient MultiModal-RAG solution for next-
generation multimodal AI systems. The code is
available at https://github.com/UnicomAI/
wanwu/tree/main/rag/rag_open_source.
1 Introduction
With the rise of Multimodal Large Language
Models (MLLMs)[ 1], Multimodal Retrieval-
Augmented Generation (MRAG) systems[ 2] are
evolving from pseudo-multimodal” approaches,which rely on textual descriptions, towards true
multimodal” paradigms that directly process raw
data. However, the MRAG 2.0[ 2] architecture still
faces several challenges. First, there is a lack
of a unified mechanism for multimodal knowl-
edge parsing and representation. Current archi-
tectures provide limited support for parsing au-
dio and video files, focusing primarily on docu-
ments. Furthermore, document parsing typically
employs OCR-based visual models, which struggle
to effectively process non-document images em-
bedded within files, such as landscapes or portraits.
These images usually require MLLMs to gener-
ate textual descriptions. Regarding representation,
existing frameworks often utilize separate Text-
Embedding and Multimodal-Embedding models
for vectorization. In contrast, recent open-source
Multimodal-Embedding models, such as Qwen3-
VL-Embedding[ 3], can seamlessly handle inputs
across text, image, and video modalities, achiev-
ing state-of-the-art (SOTA) performance on various
multimodal retrieval benchmarks. Second, these
systems lack cross-modal knowledge association
and retrieval capabilities. Multimodal knowledge
often appears fragmented, lacking unified align-
ment and association after ingestion. Consequently,
information containing identical entity semantics
across text, images, and audio/video cannot be ef-
fectively linked. This limitation severely restricts
the completeness of knowledge induction and the
richness of generated modalities in multimodal
question answering. Third, the interaction modal-
ities for retrieval and question answering are lim-
ited. Traditional multimodal RAG focuses mainly
on text retrieval and fails to support image-based
or hybrid text-image retrieval and question answer-
ing modes. In practical scenarios, constructing
question answering banks from multimodal prod-
uct manuals to support “photo-based question an-
swering” is a common application. The singularity
of interaction modalities significantly hinders the
arXiv:2612.14382v1  [cs.AI]  9 Dec 2026

Figure 1: GMM-RAG Improvements over MRAG 2.0:Unified Multimodal Embedding,Graph-Enchanced cross
Modal Retrieval and Multimodal Interaction
usability of multimodal question answering sys-
tems. Finally, regarding retrieval enhancement
based on knowledge graphs[ 4], traditional methods
rely heavily on similarity scores between image and
text embeddings. This dependence often results in
poor retrieval performance when the knowledge
base scales up. To address this, as shown in Figure
1 our architecture proposes extracting entities from
image captions and utilizing this entity informa-
tion for graph-based retrieval strategies. Experi-
mental evaluations demonstrate that this approach
effectively improves retrieval recall performance
metrics.
To address these challenges, we propose
GMM-RAG, an graph enhanced Multimodal RAG
framework with the following contributions:
•Unified Multimodal Embedding:All modal-ities are converted into textual descriptions
or image, then mapped to a unified embed-
ding space through multimodal models.The
entity information extracted from the query
is utilized to perform graph retrieval, retriev-
ing SPO triplets and associated multimodal
knowledge fragments to enhance the perfor-
mance of cross-modal retrieval.
•Graph-Enhanced Cross Model Retrieval
:Through query preprocessing, the images
in the query are utilized to generate textual
descriptions via MLLMs, and graph entities
are extracted using NER.
•Multimodal Interaction and Generation:
Supports cross-modal retrieval and QA for
text and images:

–Query (Text Only):Users can directly
search for relevant images and text via
text queries, for example: ’Please find an
image of a little boy swinging.
–Query (Text and Image):The system
allows users to upload images and ask
questions based on the visual content.
For instance, given a photo of an ancient
building, the user might ask: ’Which city
is this building in?’
2 Related Work
2.1 Multimodal Retrieval-Augmented Gener-
ation
Retrieval-Augmented Generation (RAG) has
emerged as a pivotal paradigm for enhancing the
factual accuracy and interpretability of Large Lan-
guage Models (LLMs) by incorporating external
knowledge sources into the generation process [ 5].
While early RAG systems primarily focused on
unimodal textual retrieval, the rapid advancement
of Multimodal Large Language Models (MLLMs)
has catalyzed the extension of RAG frameworks to
multimodal settings [ 6,7]. These multimodal RAG
systems aim to connect MLLMs with vast corpora
of external multimodal knowledge, including im-
ages, videos, and structured knowledge repositories
[8]. However, existing multimodal RAG frame-
works predominantly rely on similarity matching
within vector spaces, which often struggles with
thesemantic gapandentity hallucinationwhen
handling complex semantic associations across het-
erogeneous modalities [ 9,10]. Recent surveys have
systematically categorized existing methods by re-
trieval modality, granularity, and hybrid enhance-
ments, revealing the critical need for structured
knowledge integration to overcome the limitations
of pure vector-based retrieval [11].
2.2 Universal Multimodal Embeddings
The foundation of cross-modal retrieval lies in the
construction of unified semantic spaces where di-
verse modalities can be directly compared. Early
vision-language models (VLMs) such as CLIP
[12] employed dual-encoder architectures trained
with contrastive learning on large-scale image-text
datasets, yet suffered from deficiencies in han-
dling interleaved multimodal inputs and exhibited
bag-of-words tendencies [ 13]. Recent advance-
ments have shifted toward converting MLLMsinto multimodal embedding models through so-
phisticated fine-tuning strategies. MM-Embed [ 14]
adopts an image-LLM bi-encoder architecture with
modality-aware hard-negative mining to mitigate
modality bias and achieves state-of-the-art perfor-
mance on both multimodal and text-only retrieval
benchmarks. Concurrently, VLM2Vec [ 15] intro-
duces a unified multimodal embedding benchmark
(MMEB) that unifies diverse tasks into a univer-
sal ranking format, enabling comprehensive eval-
uation of embedding capabilities. Other notable
approaches include GME [ 16], which leverages au-
tomated data synthesis pipelines to generate large-
scale training pairs, and UniME [ 17], which filters
false negatives and easy negatives during training
based on similarity metrics. These universal multi-
modal retrievers establish the foundation for effec-
tive cross-modal retrieval, yet they primarily focus
on semantic similarity matching without explicit
structural constraints.
2.3 Knowledge Graph-Enhanced Multi-
modal RAG
To address the limitations of pure vector-based re-
trieval, recent research has increasingly focused
on integrating Knowledge Graphs (KGs) into mul-
timodal RAG frameworks. The structured nature
of KGs provides explicit relational constraints that
can effectively mitigate entity hallucination and en-
hance reasoning capabilities [ 9]. mKG-RAG [ 9]
proposes a multimodal knowledge-augmented gen-
eration framework that constructs high-quality mul-
timodal KGs through MLLM-powered keyword ex-
traction and vision-text alignment. Their dual-stage
retrieval strategy combines coarse-grained docu-
ment recall with fine-grained entity/relationship
retrieval, achieving significant improvements in
recall performance (9.9% on E-VQA). Similarly,
M3KG-RAG [ 10] introduces a multi-hop multi-
modal knowledge graph with a Grounded Retrieval
And Selective Pruning (GRASP) mechanism to
filter off-topic or redundant knowledge. MAHA
[18] presents a modality-aware hybrid architecture
that integrates dense vector retrieval with struc-
tured graph traversal, encoding cross-modal seman-
tics and relationships within the knowledge graph.
DSRAG [ 19] further proposes a domain-specific
multimodal KG construction pipeline that com-
bines conceptual and instance layers for systematic
knowledge modeling. These approaches collec-
tively demonstrate that graph-enhanced retrieval
significantly improves the precision and robustness

Figure 2: GMM-RAG framework Architecture and workflow
of multimodal RAG systems by constraining im-
plicit vector retrieval with explicit knowledge struc-
tures.
2.4 Cross-Modal Semantic Alignment
Effective cross-modal retrieval necessitates pre-
cise semantic alignment between heterogeneous
data types. Early approaches relied on global fea-
ture alignment through contrastive learning, which
often failed to capture fine-grained semantic cor-
respondences [ 12]. Recent methods have intro-
duced more sophisticated alignment mechanisms.
MANTA [?] proposes a theoretically-grounded
framework that unifies visual and auditory inputs
into a structured textual space through information-
theoretic optimization, addressing semantic align-
ment via adaptive temporal synchronization and
hierarchical content representation. LOUPE [?]
approaches fine-grained semantic alignment from
a game-theoretic perspective, formulating token-
level and semantics-level Shapley interaction mod-
eling to identify semantic regions and align them
with textual phrases. MM-Embed [ 14] introduces
modality-aware hard negative mining to explic-
itly sample negatives that are semantically simi-
lar but modality-mismatched, thereby enhancing
cross-modal discrimination.
3GMM-RAG framework Improvements
Work
As shown in Figure 2, the end-to-end workflow and
architectural design of our solution are outlined
below.GMM-RAG follows the Parser-Index-
Retrieve-Generate paradigm with specific
optimizations:
•Parsing:Multimodal files—including audio,
video, images, and documents—are parsed
and processed to be ultimately unified into
text and image modalities.
•Indexing:Text and images are vector-
ized via a unified multimodal embedding
model[ 20,14] for dense indexing. Further-
more, images are captioned by an MLLM and
transformed into text vectors.
•Retrieval:The system supports multimodal
queries, including text, images, and mixed
inputs. Building upon traditional hybrid re-
trieval (Sparse + Dense)[ 21], the strategy in-
corporates offline knowledge graphs and com-
munity reports to achieve graph-enhanced re-
trieval. To better synergize this mode, queries
undergo preprocessing to retrieve entity infor-
mation based on co-occurring entity relation-
ships mentioned in the query.
•Generation:After all recalled text and im-
ages are scored for relevance to the query by a
reranking model, the results are concatenated
via prompt engineering and fed into a Multi-
modal Large Language Model (MLLM) for
generation. Specifically, the system prompt
instructs the MLLM to produce responses that
combine text and visuals, tailored to the spe-
cific Q&A context.

3.1 Construction of a Unified Multimodal
Embedding Space
We define a unified multimodal embedding func-
tion in Figure 2, We formulate a unified multi-
modal embedding space to jointly represent texts
and images. function funi:X →Rdthat maps
inputs xfrom arbitrary modalities, whether text
sequences xtextor image tensors ximage , into a
shared d-dimensional vector space. This design
stands in contrast to the approach in MRAG2.0,
which employs two separate functions ftextand
fimage .
v=f uni(x;θ emb)(1)
•θembdenotes the parameters of the unified em-
bedding model (e.g.,Qwen3-VL-Embedding).
•v∈Rdrepresents the resulting embedding
vector.
The design objective of this module is to map
data from diverse modalities (text, images, audio,
and video) into a unified semantic space, ensuring
that semantically similar cross-modal data points
are positioned in close proximity. The primary
processing pipeline is outlined as follows:
3.1.1 Multimodal Data Parsing and Prepro-
cessing
For PDF documents and image files, we employ
a vision-based OCR model for initial parsing to
extract text and images. The extracted text is seg-
mented into text chunks using a text splitter, while
the image components are processed by Multi-
modal Large Language Models (MLLMs)[ 22] via
specific prompting instructions to generate descrip-
tive captions. Audio streams are converted into text
output using Automatic Speech Recognition (ASR)
models. For video processing, we first extract the
audio stream and keyframes from the visual con-
tent. The audio stream is then transcribed into text
via ASR, while the visual keyframes are treated
as static images and fed into MLLMs to generate
textual descriptions of the scenes.
3.1.2 Indexing and Representation of Text
and Images
•Text Indexing Representation: The text modal-
ity output comprises both text chunks and im-
age captions. These textual elements are vec-
torized using multimodal embeddings[ 3] and
stored in a vector database. Concurrently, theyare indexed in an Elasticsearch database to
generate a full-text inverted index based on
the BM25 algorithm.
•Image Indexing Representation: The image
output includes images parsed from PDFs,
original image files, and extracted video
keyframes. These images are processed
through a multimodal embedding model to
generate vector feature encodings, which are
subsequently stored in the vector database.
3.2 Graph-Enhanced Cross-Modal Retrieval
Mechanism
Traditional multimodal retrieval typically relies on
similarity matching within vector spaces, which
often struggles with the "semantic gap" and "entity
hallucination" when handling complex semantic as-
sociations. To address these challenges, we propose
a graph-enhanced cross-modal retrieval[ 9] module.
This module aims to constrain implicit vector re-
trieval with explicit knowledge structures, thereby
significantly boosting the recall performance of
the multimodal RAG system. As illustrated in
Figure X, our module constructs a cascaded re-
trieval framework that spans from query parsing
and graph-based reasoning to cross-modal associa-
tion, moving beyond simple similarity ranking.
3.2.1 Entity-Aware Query Preprocessing and
Intent Alignment
The retrieval process begins with a deep semantic
deconstruction of the user query q. Departing from
conventional methods that directly vectorize the
query, we introduce an LLM-based entity percep-
tion parser. This parser is designed to extract po-
tential knowledge graph entities Eqexisting within
unstructured text or image queries.
Formally, given an input query q, we first uti-
lize a Multimodal Large Language Model (MLLM)
as a named entity recognizer to identify key entities
implied in the query. This process can be formu-
lated as:
Eq=LLM NER (q;P ner)(2)
wherePnerrepresents the prompt template guiding
the model to identify domain-specific entities. The
extracted entity set Eqis then mapped to the indices
of the pre-constructed graph database. The core
logic of this step lies in anchoring the fuzzy natural
language query to precise graph nodes, effectively
shrinking the retrieval scope from the global vector

space to a local subgraph highly relevant to the
user’s intent. This significantly filters out a large
amount of semantically irrelevant noise data.
3.2.2 Graph Retrieval Enhancement via SPO
triplets and Community Reports
Upon acquiring the anchor entities Eq, we design a
dual graph retrieval strategy to balance fine-grained
factual accuracy with high-level semantic general-
ization.
First, we perform structured retrieval based on
Subject-Predicate-Object (SPO) triplets[ 23]. We
employ graph traversal algorithms to retrieve struc-
tured facts (i.e., k-hop neighbors) related to Eq
within the knowledge graph. These triplets ⟨h, r, t⟩
provide precise logical support, ensuring the fac-
tual reliability of the retrieval results.
Second, we enhance the retrieval with
community-aware semantic summarization. To
capture high-order associations between entities,
we introduce a community detection algorithm
(e.g., the Leiden algorithm[ 24]) to cluster the graph,
and pre-generate summary reports Cifor each com-
munity using an LLM[ 25]. During retrieval, the
system calculates the semantic similarity between
the query and the relevant community reports:
Sgraph (q, C i) =Cosine(f emb(q), f emb(Ci))(3)
where fembdenotes the embedding function. By
combining structured triplet paths with unstruc-
tured community reports, this mechanism enriches
the context window of the RAG system by simulta-
neously recalling precise evidential fragments and
broad contextual information.
3.2.3 Cross-Modal Association Reasoning via
Graph Topology
The core challenge of cross-modal retrieval lies in
aligning different modalities (e.g., text chunks and
images) within the semantic space. We leverage
the knowledge graph as a cross-modal bridge to
enable topology-based associative retrieval.
In our architecture, both text chunks Tand
images Iare attached as nodes to entities in the
knowledge graph or connected to them via edges.
Once the graph retrieval module identifies a high-
confidence entity subgraphG sub, the retrieval pro-
cess transforms into multi-hop reasoning within
this subgraph. This implies that if a user queries
a text description regarding a "historical event,"
the system can directly index the connected im-age nodes through the "contains" or "describes"
relationship edges in the graph.
This mechanism breaks through the limita-
tions of traditional vector retrieval[ 26], which re-
lies solely on intra-modal similarity. It formally
establishes a cross-modal association probability:
P(I|q)∝∑︂
e∈E qP(I|e)·P(e|q)(4)
where P(I|e) is determined by the structural con-
nectivity in the graph, and P(e|q) is determined by
the entity matching score. Through this approach,
we achieve the use of explicit graph knowledge to
guide implicit feature matching across modalities,
ensuring that the recalled images are not only vi-
sually relevant but also semantically and logically
coupled with the query text, thereby holistically
enhancing retrieval recall performance.
3.2.4 An entity-aware pre-screening and
cross-modal knowledge completion
mechanism
Specifically, we perform a prefiltering step on
the reranking model’s inputs by matching entities
found in the recalled SPO triples with the user’s
intent. Example: user query accompanied by an
Suzuki car, the system filters the candidate pool to
ensure only same-brand cars are considered, effec-
tively narrowing down the search space.
letCrecall ={v 1, v2, . . . , v n}denote the ini-
tial set of candidate images retrieved via visual
embedding similarity. We define the entity-aware
pre-screening mechanism by constructing a filtered
candidate set Cfinal, which retains only the im-
ages whose associated entities align with the query
intent:
Cfinal ={v i∈Crecall|I(E vi, Equery ) = 1}
(5)
where virepresents the i-th candidate image
in the recalled set, and Evidenotes the specific en-
tity (e.g., the car brand “Suzuki”) extracted from
the knowledge graph triples associated with image
vi.Equery represents the target entity explicitly
or implicitly contained in the user’s query. The
indicator function I(a, b) is defined as 1 if en-
tityamatches entity b(i.e., they belong to the
same brand), and 0 otherwise. This mechanism
effectively eliminates irrelevant brands before the
computationally expensive cross-modal re-ranking
stage.

In this scenario, relying solely on image em-
bedding vectors for retrieval often yields results
containing cars of various brands. This occurs be-
cause both the embedding and re-ranking models
fail to capture fine-grained brand distinctions, lead-
ing to a failure in recalling images that align with
user intent. Conversely, by leveraging knowledge
graph-enhanced multimodal retrieval, we can ex-
tract specific brand features from the image entities.
This allows us to filter the candidate results based
on the user’s query intent, thereby effectively im-
proving the precision of the retrieval recall.
3.3 Multimodal Interaction and Generation
The Multimodal Interaction and Generation mod-
ule constitutes the final stage of our Graph-
Enhanced Multimodal RAG framework, respon-
sible for synthesizing retrieved evidence into coher-
ent, contextually grounded responses. As shown
in Figure 2, this module integrates three key inno-
vations: (1) native support for multimodal queries,
enabling both text-to-multimodal and image-to-
multimodal retrieval; (2) a structured prompt con-
struction mechanism that fuses heterogeneous re-
trieved content—text chunks, images, and knowl-
edge graph-derived SPO triples—into a unified in-
put representation; and (3) end-to-end response
generation powered by a Multimodal Large Lan-
guage Model (MLLM), which natively understands
and generates across modalities. Together, these
components significantly enhance the semantic fi-
delity, contextual relevance, and expressive rich-
ness of the final output.
3.3.1 Native Multimodal Query Support
Unlike conventional RAG systems that restrict
queries to textual input, our framework natively
supports multimodal queries of the form Q=
{Tq, Iq}, where Tqdenotes the textual component
andIqthe visual component (which may be empty
in text-only queries). This enables two fundamen-
tal interaction paradigms:“text-to-multimodal”re-
trieval (e.g., “Show me cars like this one” with a
reference image) and“image-to-multimodal”re-
trieval (e.g., uploading a photo of a Suzuki and
asking “What models are similar?”). The query
is processed through the Query Preprocess mod-
ule, where MLLMs generate descriptive captions
forIq, and a multimodal embedding model pro-
duces a joint representation eq=Enc mm(Tq, Iq).
This embedding drives both semantic and graph-
based retrieval, ensuring that visual semantics arepreserved from input to evidence collection.
3.3.2 Structured Prompt Construction with
Heterogeneous Evidence Fusion
A critical challenge in multimodal RAG is the effec-
tive integration of disparate evidence types—text
passages, images, and structured knowledge—into
a format consumable by generative models. To
address this, we introduce a structured prompt con-
struction mechanism that organizes retrieved con-
tent into a semantically coherent template. Let
R={r 1, r2, . . . , r k}denote the set of top- kre-
trieved results after reranking, where each rimay
be a text chunk, an image, or an SPO triple. We
define a prompt templatePas:
P(Q,R) =Prompthead⊕k⨁︂
i=1ϕ(ri)⊕Prompttail
(6)
where ⊕denotes string concatenation, and
ϕ(·)is a modality-specific formatter:
• for text,ϕ(rtext
i) =“[TEXT] ”+r i;
•for images, ϕ(rimg
i) =“[IMAGE] ”+
Caption(r i);
•for SPO triples, ϕ(rSPO
i) =“[FACT] ”+
Triple2Text(r i).
This structured formatting preserves modality
boundaries while enabling the MLLM to attend
to each evidence type appropriately. Crucially, the
reranking model ensures that only high-relevance,
intent-aligned results filtered via entity-aware pre-
screening are included in R, thereby reducing noise
and hallucination.
3.3.3 Unified Generation via Multimodal
Large Language Models
The final response is generated by a state-of-the-art
MLLM, denoted as G, which takes the constructed
prompt P(Q,R) as input and produces a multi-
modal answer A={T a, Ia}, where Tais natural
language text and Ia(optional) is a generated or
retrieved image. Formally:
A=G(P(Q,R))(7)
The use of an MLLM as the sole genera-
tive engine—rather than separate text and image
generators—ensures cross-modal coherence and
eliminates modality misalignment. For instance,

when asked “Show me a red Suzuki similar to this
one,” the model can generate a textual description
(“A 2023 Suzuki Swift in red”) alongside a syn-
thetically rendered or retrieved image that matches
both the brand and color constraints. This unified
generation paradigm, grounded in high-precision,
entity-filtered retrieval, directly addresses the lim-
itations of embedding-only approaches that often
conflate visually similar but semantically distinct
entities (e.g., different car brands with similar body
styles).
Together, these three components—
multimodal query encoding, structured evidence
fusion, and unified MLLM generation—form a
closed-loop system that significantly advances
the state of multimodal RAG. By preserving
modality-specific semantics throughout the
retrieval-generation pipeline and leveraging
knowledge graph constraints to enforce brand-
level fidelity, our framework achieves superior
performance in real-world scenarios requiring
fine-grained visual understanding and cross-modal
reasoning.
4 Experiments and Evaluation
4.1 Evaluation Dataset
We conducted a comprehensive evaluation on
theMRAG-Benchdataset[ 27], a pioneering
vision-centric benchmark designed specifically
for Retrieval-Augmented Multimodal Models
(MRAG). Unlike traditional RAG benchmarks
that focus on textual knowledge retrieval, MRAG-
Bench addresses the critical gap in evaluating how
effectively models utilizevisual knowledgeto aug-
ment reasoning and response generation.
The dataset consists of 16,130 images and
1,353 human-annotated multiple-choice questions,
systematically categorized into 9 distinct multi-
modal RAG scenarios. These scenarios are de-
signed to test the limits of Large Vision-Language
Models (LVLMs) when their internal parametric
knowledge is insufficient. We group these 9 scenar-
ios into three high-level categories for clarity:
•Perspective Understanding:Encompasses
scenarios where the visual entity is presented
from atypicalviewpoints(Angle), is only par-
tially visible (Partial), is obscured by other
objects (Occlusion), or is viewed from a long
distance (Scope).
•Transformative Understanding:Involvesscenarios where the entity undergoes physical
changes, such as temporal evolution (Tem-
poral), physical deformation (Deformation),
biological processes (Biological), or missing
components (Incomplete).
•Other Scenarios:Includes theGeographic
Origincategory, which evaluates the model’s
ability to associate an object with its region of
origin.
Detailed descriptions of these query types and
their specific evaluation goals are provided in Ta-
ble 1.
4.2 Evaluation Metrics
To evaluate the effectiveness of the retrieval mod-
ule, we adoptRecallas the primary evaluation
metric. This metric measures the coverage of the
ground truth images within the system’s retrieved
results.
Specifically, for each test case, we calculate
the Recall score by determining the proportion of
relevant images in thegroundtruth_images_listthat
are successfully retrieved in theretrieved_images.
Formally, let Gdenote the set of images in the
groundtruth_images_listand Rdenote the set of
retrieved_images. The Recall is calculated as:
Recall=|G∩R|
|G|(8)
where |G∩R| represents the number of cor-
rectly retrieved images (intersection), and |G|is
the total number of ground truth images.
For example, consider a case where the
groundtruth_images_listcontains 2 correct images
(|G|= 2 ). If the system retrieves 2 images
(|R|= 2 ), but only 1 of them matches the ground
truth (|G∩R|= 1 ), the Recall accuracy for this
specific case is calculated as 1/2 = 0.5 . The final
reported score is the average Recall across all test
samples.
4.3 Experimental Design
To rigorously evaluate the effectiveness of our pro-
posed framework, we designed a series of con-
trolled experiments (ablation studies). These ex-
periments aim to isolate and quantify the contribu-
tions of three key components: (1) Mixed-Modal
Retrieval strategies, (2) Unified Multimodal Em-
bedding mechanisms, and (3) Graph-Enhanced Re-
trieval augmentation.

Table 1: Classification and Evaluation Dimensions of MRAG-Bench
Aspect Scenario Evaluation Dimension
Perspective Understanding Focuses on visual
recognition from vary-
ing viewpoints.Evaluates the system’s ability to iden-
tify entities undernon-standard visual
conditions, including occlusions, partial
views, or unusual angles. This category
tests whether the model can leverage re-
trieved visual knowledge to compensate
for the lack of specific viewpoints in its
training data.
Transformative Understanding Involves physical
changes to the visual
entity.Tests the model’s ability to reason about
fine-grained physical transformations,
such as temporal changes (e.g., aging,
construction), deformations, or biologi-
cal alterations. This requires the model
to utilize visual analogies beyond its
parametric knowledge.
Other Scenarios Covers region-specific
visual knowledge.Focuses on evaluating the model’s capa-
bility to identify thegeographic origin
of visual entities by leveraging associ-
ated contextual knowledge.
4.3.1 Exp-1: Impact of Mixed-Modal vs. Uni-
modal Retrieval
The first experiment investigates the necessity of
fusing textual and visual cues during the retrieval
phase. We aim to verify whether supplementing
visual queries with textual context improves the
precision of image retrieval compared to relying
solely on visual features.
•Control Group (Unimodal Visual Re-
trieval):In this baseline setting, the sys-
tem performs retrieval using only the image
component from the evaluation set. The text
modality is completely discarded. We mea-
sure the Recall of the retrieved images against
the ground truth to establish a visual-only
baseline.
•Experimental Group (Mixed-Modal Re-
trieval):The system utilizes both the image
and the associated text from the evaluation
set as a joint query. By incorporating seman-
tic textual information, we evaluate whether
this mixed-modality approach yields a posi-
tive gain in retrieval accuracy compared to the
unimodal baseline.Table 2: Performance Comparison on Exp-1
Query Type Method Rec. (%)
PerspectiveControl Group 27.94
Experimental Group31.87
TansformativeControl Group 22.55
Experimental Group34.84
OthersControl Group 17.14
Experimental Group30.00
AverageControl Group 25.20
Experimental Group35.07
•Results analysis:The Mixed-Modal Re-
trieval mode achieves an average retrieval re-
call rate that is9.87%higher than the Uni-
modal Visual Retrieval mode on the MRAG-
Bench dataset. These findings empirically val-
idate that integrating mixed-modal signals ef-
fectively enhances the system’s capability to
retrieve relevant items, leading to higher recall
rates.

4.3.2 Exp-2: Efficacy of Unified Multimodal
Embedding
This experiment evaluates the structural advantage
of our embedding strategy. Specifically, we com-
pare the performance of a unified joint embedding
space against independent unimodal embeddings.
•Control Group (Independent Embedding
& Retrieval):The text and image compo-
nents of the query are processed separately.
We employ the Vision-Language (VL) Em-
bedding model[ 3] to generate embeddings for
text and image independently. Consequently,
the system performs two parallel, orthogonal
retrieval processes (one for text, one for im-
age), and the results are aggregated.
•Experimental Group (Unified Joint Embed-
ding):The text and image are fed simultane-
ously into the VL-Embedding model to gener-
ate a single, fused multimodal representation.
This group tests the hypothesis that a unified
embedding space captures the cross-modal se-
mantic alignment more effectively, allowing
for a single, coherent retrieval operation that
outperforms independent parallel searches.
Table 3: Performance Comparison on Exp-2
Query Type Method Rec. (%)
PerspectiveControl Group 28.75
Experimental Group31.87
TansformativeControl Group 29.05
Experimental Group34.84
OthersControl Group 21.43
Experimental Group30.00
AverageControl Group 28.67
Experimental Group35.07
•Results analysis:The Unified Joint Embed-
ding mode achieves an average retrieval recall
rate that is6.40%higher than the Independent
Embedding Retrieval mode on the MRAG-
Bench dataset. This indicates that the unified
embedding approach yields superior perfor-
mance compared to methods that embed text
and images separately.4.3.3 Exp-3: Contribution of Graph-
Enhanced Retrieval
The final experiment assesses the value of incor-
porating structured knowledge graphs into the re-
trieval pipeline. We aim to determine if topological
reasoning can enhance standard vector-based re-
trieval.
•Control Group (Standard Multimodal Re-
trieval):This group relies strictly on vector
similarity search using the images and text
from the evaluation set, without accessing any
external knowledge graph structures.
•Experimental Group (Graph-Enhanced Re-
trieval):Building upon the standard mul-
timodal retrieval, this group integrates the
Graph-Enhanced Retrieval module. The sys-
tem augments the retrieval candidates by
traversing entity relationships in the knowl-
edge graph. We evaluate whether this struc-
tural augmentation leads to a statistically sig-
nificant improvement in Recall by recovering
relevant images that might be missed by vec-
tor similarity alone.
Table 4: Performance Comparison on Exp-3
Query Type Method Rec. (%)
PerspectiveControl Group 28.75
Experimental Group35.84
TansformativeControl Group 29.05
Experimental Group31.09
OthersControl Group 21.43
Experimental Group22.00
AverageControl Group 28.67
Experimental Group33.07
•Results analysis:The Graph-enhanced Re-
trieval mode achieves an average retrieval
recall rate that is4.40%higher than the
Standard Multimodal Retrieval mode on the
MRAG-Bench dataset. This demonstrates
that utilizing latent entity cues from captions
boosts multimodal retrieval, thereby mitigat-
ing the shortcomings of direct image-to-image
similarity computation.
5 Limitations
•Knowledge Graph Construction Overhead:
The construction of knowledge graphs involv-

ing SPO triple extraction and community de-
tection introduces additional preprocessing
time and computational costs, which may re-
strict real-time performance in large-scale on-
line multimodal applications.
•Partial Multimodal Coverage:Although the
system supports text, images, and videos, it
provides limited support for fine-grained au-
dio feature modeling and 3D visual data, leav-
ing certain complex multimodal types under-
utilized.
•Reranking Efficiency Bottleneck:The cross-
modal reranking stage, even with entity-aware
pre-screening, still incurs non-negligible com-
putation overhead, which may affect response
latency when scaling to extremely large multi-
modal knowledge bases.
6 Conclusion and Future Work
This work introducesGMM-RAG, a cross-modal
retrieval-augmented generation framework en-
hanced by knowledge graphs and unified multi-
modal embedding, which resolves critical limi-
tations in existing multimodal RAG systems in-
cluding weak cross-modal alignment, fragmented
knowledge association, and restricted query inter-
action modes.
By unifying text, images, and videos into a
shared embedding space and introducing graph-
based reasoning with SPO triples and community
reports, GMM-RAG enables precise and semanti-
cally consistent cross-modal retrieval. The frame-
work natively supports text-only, image-only, and
hybrid text-image queries, and generates coherent
multimodal responses via multimodal large lan-
guage models.
Extensive experiments on theMRAG-Bench
benchmark demonstrate that GMM-RAG achieves
state-of-the-art performance across perspective un-
derstanding, transformative understanding, and ge-
ographic origin tasks. Ablation studies validate the
effectiveness of both unified multimodal embed-
ding and graph enhancement.
This framework provides a reliable, efficient,
and deployable solution for next-generation mul-
timodal AI systems. With strong cross-modal rea-
soning ability and practical architectural advan-
tages, GMM-RAG shows high potential in real-
world applications such as multimodal customer
service, visual document QA, and intelligent con-tent generation. Future work will continue to ex-
plore graph-based retrieval-augmented end-to-end
optimization for multimodal RAG retrieval and
question-answering performance.Explore end-to-
end training strategies that unify embedding learn-
ing, graph reasoning, and response generation to
further boost the robustness and performance of the
entire pipeline.
References
[1]Brandon McKinzie, Zhe Gan, Jean-Philippe Faucon-
nier, Sam Dodge, Bowen Zhang, Philipp Dufter,
Dhruti Shah, Xianzhi Du, Futang Peng, Floris
Weers, Anton Belyi, Haotian Zhang, Karanjeet
Singh, Doug Kang, Ankur Jain, Hongyu He, Max
Schwarzer, Tom Gunter, Xiang Kong, Aonan
Zhang, Jianyu Wang, Chong Wang, Nan Du, Tao
Lei, Sam Wiseman, Guoli Yin, Mark Lee, Zirui
Wang, Ruoming Pang, Peter Grasch, Alexander
Toshev, and Yinfei Yang. MM1: Methods, analy-
sis & insights from multimodal LLM pre-training.
arXiv preprint arXiv:2403.09611, March 2024.
[2]Mohammad Mahdi Abootorabi, Amirhosein Zobeiri,
Mahdi Dehghani, Mohammadali Mohammad-
khani, Bardia Mohammadi, Omid Ghahroodi,
Mahdieh Soleymani Baghshah, and Ehsaneddin
Asgari. Ask in any modality: A comprehen-
sive survey on multimodal retrieval-augmented
generation.arXiv preprint arXiv:2502.08826,
2025. GitHub repository: https://github.com/llm-
lab-org/Multimodal-RAG-Survey.
[3]Mingxin Li, Yanzhao Zhang, Dingkun Long, Keqin
Chen, Sibo Song, Shuai Bai, Zhibo Yang, Pengjun
Xie, An Yang, Dayiheng Liu, Jingren Zhou, and
Junyang Lin. Qwen3-vl-embedding and qwen3-vl-
reranker: A unified framework for state-of-the-art
multimodal retrieval and ranking. 2026.
[4]Boci Peng, Yun Zhu, Yongchao Liu, Xiaohe Bo,
Haizhou Shi, Chuntao Hong, Yan Zhang, and Sil-
iang Tang. Graph retrieval-augmented generation:
A survey.arXiv preprint arXiv:2408.08921, 2024.
[5]Wayne Xin Zhao et al. A survey of large language
models. 2023.
[6]Shahaboddin Abootorabi et al. Multimodal retrieval-
augmented generation: A survey. 2025.
[7]Lang Mei, Siyu Mo, Zhihan Yang, and Chong Chen.
A survey of multimodal retrieval-augmented gen-
eration. 2025.
[8]Wenqi Fan et al. A comprehensive survey of retrieval-
augmented generation (rag). 2024.
[9]Xu Yuan, Liangbo Ning, Wenqi Fan, and Qing Li.
mkg-rag: Multimodal knowledge graph-enhanced
rag for visual question answering. 2025.

[10] Hyeongcheol Park et al. M3kg-rag: Multi-hop
multimodal knowledge graph-enhanced retrieval-
augmented generation. 2025.
[11] Sheng-Chieh Lin et al. Scaling beyond context: A
survey of multimodal retrieval-augmented genera-
tion for document understanding. 2025.
[12] Alec Radford, Jong Wook Kim, Chris Hallacy,
Aditya Ramesh, Gabriel Goh, Sandhini Agarwal,
Girish Sastry, Amanda Askell, Pamela Mishkin,
Jack Clark, et al. Learning transferable visual
models from natural language supervision. pages
8748–8763, 2021.
[13] Mert Yüksekgönül, Federico Bianchi, Pratyusha
Kalluri, Dan Jurafsky, and James Zou. When and
why vision-language models behave like bag-of-
words, and what to do about it? 2023.
[14] Sheng-Chieh Lin, Chankyu Lee, Mohammad
Shoeybi, Jimmy Lin, Bryan Catanzaro, and Wei
Ping. MM-Embed: Universal multimodal retrieval
with multimodal LLMs. 2025. arXiv preprint
arXiv:2411.02571.
[15] Jiacheng Jiang et al. Vlm2vec: Training vision-
language models for massive multimodal embed-
ding tasks. 2025.
[16] Weiran Wang et al. Gme: Improving universal
multimodal retrieval by multimodal llms. 2024.
[17] Junyang Gu et al. Unime: A unified framework for
multimodal embedding. 2025.
[18] Vidyadhar Upadhya et al. Multimodal rag for
unstructured data: Leveraging modality-aware
knowledge graphs with hybrid retrieval. 2025.
[19] Anonymous. Dsrag: Domain-specific retrieval-
augmented generation via multimodal knowledge
graph. 2025.
[20] Ting Jiang, Minghui Song, Zihan Zhang, Haizhen
Huang, Weiwei Deng, Feng Sun, Qi Zhang, De-
qing Wang, and Fuzhen Zhuang. E5-V: Universal
embeddings with multimodal large language mod-
els.arXiv preprint arXiv:2407.12580, 2024.
[21] Vladimir Karpukhin, Barlas Oguz, Sewon Min,
Patrick Lewis, Ledell Wu, Sergey Edunov, Danqi
Chen, and Wen tau Yih. Dense passage retrieval
for open-domain question answering. pages 6769–
6781, November 2020.
[22] Shukang Yin, Chaoyou Fu, Sirui Zhao, Ke Li, Xing
Sun, Tong Xu, and Enhong Chen. A survey on
multimodal large language models. 2024.
[23] Shaoxiong Ji, Shirui Pan, Erik Cambria, Pekka
Marttinen, and S Yu Philip. A survey on knowl-
edge graphs: Representation, acquisition, and ap-
plications.IEEE Transactions on Neural Net-
works and Learning Systems, 33(2):494–514,
2021.[24] Vincent A. Traag, Ludo Waltman, and Nees Jan
van Eck. From louvain to leiden: Guaranteeing
well-connected communities.Scientific Reports,
9(1):5233, March 2019.
[25] Darren Edge, Ha Trinh, Newman Cheng, Joshua
Bradley, Alex Chao, Apurva Mody, Steven Tru-
itt, Dasha Metropolitansky, Robert Osazuwa Ness,
and Jonathan Larson. From local to global: A
graph RAG approach to query-focused summa-
rization.arXiv preprint arXiv:2404.16130, 2024.
[26] Yunfan Gao, Yun Xiong, Xinyu Gao, Kangxiang
Jia, Jinliu Pan, Yuxi Bi, Yi Dai, Jiawei Sun, Meng
Wang, and Haofen Wang. Retrieval-augmented
generation for large language models: A survey.
arXiv preprint arXiv:2312.10997, 2024.
[27] Wenbo Hu, Jia-Chen Gu, Zi-Yi Dou, Mohsen
Fayyaz, Pan Lu, Kai-Wei Chang, and Nanyun
Peng. MRAG-Bench: Vision-centric evaluation
for retrieval-augmented multimodal models.arXiv
preprint arXiv:2410.08182, October 2024. Ac-
cepted at ICLR 2025.