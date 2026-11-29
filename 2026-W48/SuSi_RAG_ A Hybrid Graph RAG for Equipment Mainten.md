# SuSi-RAG: A Hybrid Graph RAG for Equipment Maintenance

**Authors**: Hansi Zhang, Wilma Johanna Schmidt, Wanlin Yang, Xiaozhi Shen, Adrian Paschke, Evgeny Kharlamov

**Published**: 2026-11-23 12:27:46

**PDF URL**: [https://arxiv.org/pdf/2611.30588v1](https://arxiv.org/pdf/2611.30588v1)

## Abstract
In the manufacturing domain, equipment maintenance tasks depend on expert knowledge. Their documentation is often stored in heterogeneous formats and sources. The enhancement of LLMs with Retrieval-Augmented Generation (RAG) is promising for bridging the scattered knowledge, but traditional vector-based RAG shows weaknesses with two characteristics which are common in real maintenance queries: complex causal chains and cross-domain synthesis. To address this, we propose SuSi-RAG, a hybrid Graph RAG solution, that matches a user query and each maintenance record using subgraph similarity. This work shows an in-use system: SuSi-RAG has run on an active Bosch production line for more than eight months, handling 10,664 question-answer interactions and demonstrates upper bound answer accuracy of 96.25% (confirmed error rate 3.75%). In a proof-of-concept, SuSi-RAG improves top-1 retrieval accuracy from 61.5% to 96.2% and expert-rated answer quality from 44.9% to 84.1% against a vector-based baseline. We present an integrated operational feedback loop to update SuSi-RAG.

## Full Text


<!-- PDF content starts -->

© 2026 IEEE. Personal use of this material is permitted. Permission from IEEE must be obtained for all other uses, in any current or future media,
including reprinting/republishing this material for advertising or promotional purposes, creating new collective works, for resale or redistribution to servers
or lists, or reuse of any copyrighted component of this work in other works.
The official Version of Record is available at IEEE Xplore (DOI: 10.1109/ICKG70389.2026.00009 resolving soon).
SuSi-RAG: A Hybrid Graph RAG for Equipment
Maintenance
Hansi Zhang†
Robert Bosch GmbH
Shanghai, China
hans.zhang@cn.bosch.comWilma Johanna Schmidt†
Robert Bosch GmbH
Renningen, Germany
Freie Universit ¨at Berlin
Berlin, Germany
wilma.schmidt@bosch.comWanlin Yang
Robert Bosch GmbH
Shanghai, China
Fudan University
Shanghai, China
wanlin.yang@cn.bosch.com
Xiaozhi Shen
Robert Bosch GmbH
Suzhou, China
xiaozhi.shen@cn.bosch.comAdrian Paschke
Fraunhofer Institute FOKUS
Berlin, Germany
Freie Universit ¨at Berlin
Berlin, Germany
adrian.paschke@fokus.fraunhofer.deEvgeny Kharlamov
Robert Bosch GmbH
Renningen, Germany
University of Oslo
Oslo, Norway
evgeny.kharlamov@de.bosch.com
Abstract—In the manufacturing domain, equipment mainte-
nance tasks depend on expert knowledge. Their documentation
is often stored in heterogeneous formats and sources. The en-
hancement ofLLMswithRetrieval-Augmented Generation (RAG)
is promising for bridging the scattered knowledge, but traditional
vector-based RAG shows weaknesses with two characteristics
which are common in real maintenance queries: complex causal
chains and cross-domain synthesis. To address this, we propose
SuSi-RAG, a hybrid Graph RAG solution, that matches a user
query and each maintenance record using subgraph similarity.
This work shows anin-usesystem:SuSi-RAGhas run on
an active Bosch production line for more thaneightmonths,
handling10,664question-answer interactions and demonstrates
upper bound answer accuracy of96.25%(confirmed error rate
3.75%). In a proof-of-concept,SuSi-RAGimproves top-1retrieval
accuracy from 61.5% to 96.2% and expert-rated answer quality
from 44.9% to 84.1% against a vector-based baseline. We present
an integrated operational feedback loop to updateSuSi-RAG.
Index Terms—Hybrid Graph RAG, Knowledge Graphs, Intel-
ligent Maintenance, Industry 4.0
I. INTRODUCTION
More than a decade of Industry 4.0 [1] brought benefits for
manufacturing [2], but also increasingly complex shopfloor
equipment and industrial machinery with interconnected soft-
and hardware. Efficient and high-quality maintenance of this
equipment is economically critical for manufacturing com-
panies [3], yet, the required expertise is scarce as experi-
enced engineers possess valuable expert knowledge, while
inexperienced personnel needs support in difficult tasks. One
exemplary maintenance task is triggered by this question:
Station ST1 is experiencing continuous product
welding scrap. Even after replacing the electrodes,
This study was partially supported by the EU Project SMARTY (GA
101140087). † The authors contributed equally to this work.the issue persists. What are the next steps in the
troubleshooting process?
Keyword-based retrieval often fails here as it might retrieve
documents related toelectrode maintenance, despite that this
step was already unsuccessfully attempted. A sophisticated
approach is needed to follow a causal chain, e.g.,welding
scraptoposition offsettogripper statustocylinder failure,
and harmonize information across mechanical, process and
control domains.Complex causal chains (C1)andcross-
domain synthesis (C2)are two common challenges at large
manufacturing companies such as Bosch. We illustrate the
challenges in Figure 1. Semantic technologies, such as ontolo-
Fig. 1. Motivation of this work: accessing relevant knowledge for equipment
maintenance is crucial for solving the incident, yet it is tedious and non-trivial.
gies and knowledge graphs (KGs), have proven effective across
industrial applications [4]–[8]. Graph structures enable multi-
hop search for causal chains (C1) and maintenance knowledge
can be parsed to graph structure with the help of ontologies
andKGs. Yet, accessing this knowledge in practice is tedious
and non-trivial as no sufficiently accurate solution exists for
arXiv:2611.30588v1  [cs.IR]  23 Nov 2026

our scenario. A promising direction are hybrid architectures of
graph- and LLM-based components (e.g., [9], [10]). Hence, we
ask the following research question:
How can we combine operational data and domain knowledge
in a RAG-based solution to answer real maintenance queries
and does such a solution prove helpful in production use?
Unlike existingKGintegration approaches forRAGsystems,
we propose withSuSi-RAGa domain-tailored retrieval method
to this question. While user queries and maintenance doc-
uments are represented as maintenance graphs, a similarity
score with expert-weighted entity types and a proportionality
harmonization of incomplete queries selects the most relevant
records. A balancing step with two common methods ensures
robustness and selects the final output candidate. In contrast
to most similar studies, the evaluation of our industry- and
application-oriented work is two-fold: a controlledproof-of-
concept (PoC)and anin-useanalysis on a real production
line. Our contributions are:
•A subgraph-similarity retrieval mechanismfor mainte-
nance events with expert-weighted entities, a harmoniza-
tion of only partial queries, separated pattern and textual
handling to improve search relevance of retrieved items.
•An in-use analysisof the implemented, deployed so-
lution for a timeframe ofeightmonths on a selected
active Bosch production line with10,664interactions and
expert-confirmed error rate. In addition, a feedback loop
mechanism is presented.
•Insights from Practiceon parameter configurations for
reproducibility, and lessons-learned from the deployment
to obtain reliable shopfloor results.
•A quantitative comparison ofSuSi-RAGagainst a
vector-based RAG with favourable results:SuSi-RAG
nearly doubles the performance, increasing retrieval ac-
curacy from 61.5% to 96.2% and expert-rated answer
quality from 44.9% to 84.1%.
The remainder of the paper is organized as follows. Next,
we discuss related research and identify the research gap on
our scenario in Section II. In Section III, we introduce the
Intelligent Equipment Maintenance Use Caseat Bosch and
explain the two main challenges with exemplary maintenance
questions. In Section IV, we clarify why a hybrid Graph RAG
design is needed, and subsequently, describe ontology,KGand
SuSi-RAGwith each module in detail. In Section V, we provide
configuration settings and evaluateSuSi-RAGin a two-fold
manner, with a quantitativePoCanalysis and a continuous in-
use analysis of the solution to address. We close this section
by discussing the limitations of our approach. In Section VI,
we present our lessons learned, and, conclude our work in
Section VII with an outlook on future steps.
II. RELATEDWORK
Next, we discuss current research on relevantRAGvariants
as well asKGadoption in the manufacturing domain.
Vector-based RAG.A main strategy to augment LLMs is
Retrieval-Augmented Generation (RAG) [11], which inte-
grates retrieval-based approaches with generative models (e.g.,LLMs) [12] and can improve the factuality, transparency,
updateability of the LLM. Domain-specific data and data
updates can be integrated in the retrieval component. However,
vector-based retrieval has limited contextual awareness [13],
which is insufficient for complex causal chains (C1).
Graph RAG.To overcome this, graph RAG ( [10], [13], [14])
leverages the structured nature of graphs. First works explore
RAG with subgraph retrieval, e.g.,SubgraphRAG, adjusting
the graph size to “the query’s needs and the downstream
LLM’s capabilities” [15]. In another work, adivide-and-
conquerstrategy searches for the optimal subgraph [9]. Our
approach differs with the expert-assigned entity weights for the
fixed subgraph schema, separate pattern- and text-based entity
value handling, and a penalty factor to balance the similarity
score of queries with few keywords.SuSi-RAGharmonizes
the subgraph-similarity ranking with two more methods to
increase robustness of the approach, see Section IV.
Hybrid RAG.Hybrid RAG frameworks combine RAG and
graph RAG approaches to benefit from both architectures [16].
Xuet al.[17] compare strategies on how to incorporate KGs
for knowledge retrieval. Motivated by challenges of long-
text inputs, the authors propose a KG-based dual-pathway
approach to “refine retrieval quality and yield more accurate
and coherent outputs” [17]. Their approach ameliorates the
prompts by “explicit comparison between the KG and the
extracted entity relations from queries” [17]. The authors
mention great challenges for cross-domain queries as well as
query performance for large-scale data. We explore especially
the cross-domain challenge with our work.
Industrial KG and RAG Setups.KGsare proven to integrate
manufacturing data [5], [7]. Recently, alsoRAGsetups in
manufacturing gained more attention [18], [19].
In summary, to the best of our knowledge, no prior work
proposes a hybrid graph RAG combining an expert-weighted
maintenance event subgraph similarity matching algorithm,
enhanced with a vector store, and evaluates this in-use. Next
to specific details of weighted entities and a penalty factor
for queries with only partial matchings,SuSi-RAGevaluates
multiple relevant features under real production conditions.
III. INTELLIGENTEQUIPMENTMAINTENANCEUSECASE
ANDREQUIREMENTS
We present use case and requirements of the target solution.
A. Use Case Description
Maintenancedescribes “the function that monitors and
keeps plant, equipment, and facilities working” [20]. Focus
of this work isequipment maintenance. Maintenance per-
sonnel analyzes operational data to identify potential causes
and perform effective maintenance. A notable challenge is
the knowledge gap between an experienced engineer relying
on valuable, extensive maintenance experience and a junior
colleague who might struggle in root cause identification and
troubleshooting. To bridge this gap, maintenance personnel
follows standard procedures, documented and enriched with
non-trivial insights from senior engineers. While maintenance

TABLE I
TWO TYPICAL EQUIPMENT MAINTENANCE QUESTIONS.Key: * answers
are provided by a stakeholder group of maintenance experts; Ch.:
Challenge, C1: Complex Causal Chains; C2: Cross-Domain Synthesis.
Ch. Question (shortened) Gold Answer (shortened)*
C1StationST1is experiencing
continuous product welding
scrap. Even after replacing
the electrodes, the issue per-
sists. What next?The next troubleshooting steps
are: 1. Position Observation: Ob-
serve physical offset in weld-
ing position. 2. Inspect shut-
tle position and motor pin cor-
rection cylinder. 3. Root Cause
Localization at grippersG1,G2.
If they fail to tighten, replace.
4. After replacement, monitor
sensor signal status.
C2StationST2reports continu-
ous test failures; press can-
not reset (timeoutT1, error
E1). How to handle?1. Hardware check of power
pin status. 2. If press fails to
reach home position, move back
with debugging softwareABC.
3. Check and modify press limit
settings within process control
parameters; compare similar sta-
tions (e.g.,ST3) to optimize to a
more stable range.
documents can provide much guidance for junior staff, they
are also the basis for continuous improvement of maintenance
routines. A previously deployedRAGsolution at Bosch [21]
shows accuracy limitations which we quantify next, based on
several test runs: the average retrieval accuracy is limited to
61.5%, which hinders the solution’s ability to identify the most
relevant source documents. The generation accuracy is even
lower, at44.9%, leading to incomplete or incorrect answers
to queries. Table I shows two typical equipment maintenance
questions with expert gold answers. Question 1 illustrates
multi-hop causal-chain queries with complex relations and
entities (C1). Multi-hop queries are queries that require link-
ing fragmented knowledge across heterogeneous documents.
These type of queries are typical in equipment maintenance
tasks, but also in other areas such as healthcare (see e.g., [22])
or finance (see e.g., [23]). Question 2 is an example for cross-
domain synthesis, linking operational data with domain knowl-
edge from maintenance procedure guidelines and potential
incident causes, and further synthesizing elements from the
mechanical domain with process parameters (C2).
B. Requirements of Target Solution
We derivefourspecific requirements from the challenges
listed above and expert feedback:Accuracy (R1):answer
accuracy≥0.7 required to be valuable to the use case.Trans-
parency (R2):link answers to source documents to support
validation of response and increase users’ trust.Continuous
Updates (R3):Knowledge must be easily updateable with
new incidents such that the answers reflect the current state.
Scalability (R4):The answer should come fast over a large
corpus of data. The solution should be efficiently deployable.
IV.SuSi-RAGFORINTELLIGENTEQUIPMENT
MAINTENANCE
Next, we explain why a hybrid architecture is needed, then
describe theKG, refer to the ingestion pipeline, and furtherintroduce all runtime modules, see Figure 2.
A. Hybrid Graph RAG Motivation
LLMs provide a user-friendly, natural language interface,
however, lack proprietary (maintenance) knowledge. RAG
advantages [11] are to improve accuracy (R1) and transparency
(R2), maintain timeliness (R3), and improve scalability (R4).
However, pure vector-based RAG solutions struggle with
limited contextual awareness, noise in the retrieval process,
and conflicting or non-factual information ( [13], [24]). Graph
RAG takes into account the relationships and interconnections
within the data, enabling more accurate and comprehensive
information retrieval especially for domain-specific scenarios.
While Graph RAG is strong on complex causal chains (C1),
it shows limitations on recent, unstructured information (e.g.,
latest maintenance incidents which are not yet in a KG) or
detailed text instructions. Hence, we adopt a hybrid RAG (see
e.g., [16], [17]), combining vector- and graph-based retrieval.
Considering Table I, a graph RAG can identify inC1a
cylinder failureas a root cause and provide a diagnostic path
to increase transparency to the user. An additional vector
search oncylinder failure repaircan provide text-based repair
instructions. While a graph RAG can identify and connect
entities (e.g.,mechanical symptomwithmodifying process
parameters via station analogy) and retrievesimilar stationsin
C2, a vector-based RAG retrieves documents with instructions
on these entities.SuSi-RAGintegrates historical maintenance
knowledge to support engineers’ daily maintenance tasks by
providing precise suggestions for resolving machine errors on
a selected Bosch production line. With a specific integration of
KG modulesSuSi-RAGenables effective similarity searches
that incorporate semantic meaning and complex relationships,
while reducing redundancy and noise in retrieved information.
B. Ontology and Knowledge Graph
Ontology development and semi-automated KG construc-
tion pipeline are shown in a previous work [21]. The ontology
is a maintenance extension of an ontology set from the
Bosch I4.0 Knowledge Graph[25] which reuse most important
concepts from the manufacturing domain, e.g., machines,
components, plants, lines, among others1. The ontology with
its central classMaintenanceEventwhich links, e.g., to
classesMachineComponentandErrorCodeis shown in
Figure 3 along with its metrics.
C. Ingestion Pipeline and Embedding
The equipment maintenance documents are embedded di-
rectly into a vector-database, the populated KG is vectorized
separately. Both databases are accessed during runtime by
our solution. Embedding-based retrieval is the foundation of
our approach in document search. We use theBilingual and
Crosslingual Embedding for RAG (BCEmbedding)model, a
robust and efficient embedding framework specialized for
RAG implementations with strong performance [26]. This
model is optimized for multilingual and domain-specific text,
1https://github.com/eclipse-esmf/esmf-manufacturing-information-model

Fig. 2. The ingestion and runtime overview ofSuSi-RAG.
Fig. 3. Main concepts of ontologyMMO[21] and metrics ofMMO
and generated Maintenance KG. Key: OP: object properties; DP: datatype
properties; US: unique subjects; UR: unique relationships; UO: unique objects.
making it highly suitable for our use case. The approach en-
compasses anEmbeddingModeland aRerankerModel, work-
ing together to enhance retrieval precision and accuracy.
D. Runtime Modules
In the following part, we describe how a query is processed
along the modules and introduce each module, see Figure 2.
LLM-based Interface.First, a user, e.g., maintenance engi-
neer, enters a question into theLLM-based Interface. This
natural language interface is a chatbot as shown in Figure 4.
Query Decomposer.TheQuery Decomposermodule receives
the user question as input and first interprets, zero-shot, with
an LLM agent whether the question relates to a maintenance
issue (“True”/“False”), and, if true, extracts predefined
maintenance-related key-value pairs. For the extraction pro-
cess, the keysk i,i=1..n, represent nodes associated with a
maintenance event in the ontology, while the valuesv iare
directly extracted from the question. If the keyk iis not men-
tioned in the question, its corresponding valuev iis “None”.
For example, given a questionQ =“Station S1 alarmed,
component C2: axis stopped. Crash. How to deal with it?”, we
extract keys includingstation,phenomenon,process,machine
component, anderror code, with the corresponding results as
Fig. 4. Screenshot ofLLM-based InterfaceofSuSi-RAGduring runtime.
follows:”station”:”Station S1”,”phenomenon description”:
”axes stopped. crash. ”,”process”: None,”machine com-
ponent”:”component C2”,”error code”: None. More keys
(nodes) of our ontology are shown in Figure 3. As illustrated in
Figure 2, the extracted key-value pairs can be represented as a
maintenance event subgraph, which the following modules use
for comparison and search. For queries highly similar to previ-
ous ones, we reuse historical query decomposer results stored
in the vector database and bypass the query decomposition
process, significantly accelerating the pre-retrieval module.
Doc-Matcher.Figure 2 illustrates that the input of theDoc-
Matchermodule is a parsed questionQrepresented as a
maintenance subgraph and further, each documentE iis rep-
resented as a maintenance event subgraph. These subgraphs
include nodes for maintenance events, stations, error codes,
incident causes, and more. The important element are the node
values. To identify the most relevant document, we develop
a subgraph similarity scoreS Eiwhich enables fine-grained
similarity matching for maintenance events. Specifically, the
BCEmbeddingmodel is employed to generate vectorized rep-
resentations of the node values. First, we calculate the match-
ing score between each key in the decomposed query and its
corresponding entity in each maintenance event subgraph. For

textual entities such asphenomenon, we use cosine similarity.
For pattern-based entities, e.g.,machine component, which
follow specific patterns of digits and letters, we apply regular
expressions with a binary score:matched (1)ornot matched
(0). To account for the varying importance of different entity
types, a dynamic weighting factor is assigned to each entity
type based on expert recommendations. As some maintenance
documents may be missing or show empty values for certain
entities, leading to discrepancies in the final matching scores,
we normalize the weights by scaling each entity’s weight rela-
tive to the total weight of all extracted document entities. This
ensures consistent and comparable matching scores, regardless
of variations in the number of available entities.
Each user queryQcan be decomposed into a set of key-
value pairs(k j,vj). Then, we definew kjto be the weight of
entityk jaccording to the experts’ weight assignment of entity
types. The total matching scoreS Eiof a user queryQwith a
maintenance eventE iis thus calculated as follows:
SEi=∑
(kj,vj)∈Q
I(type(k j) =pattern)·I(E i.sec[value] =v j)·norm(E i,wkj)
+I(type(k j) =text)·sim(E i.sec[value],v j)·norm(E i,wkj)
(1)
withE i.secthe entity representing a key element inE i,
Ei.sec[value]the value of entityE i.sec, norm(E i,wkj)the
normalized weight for entityk jinE igiven as follows:
norm(E i,wkj):=wkj
∑kl∈Ei,kl̸=None wkl,
whereI(condition)is a boolean indicator function which is 1
if the condition inside the brackets is true, and 0 otherwise,
and sim(E i.sec[text],v j): cosine similarity2for textual nodes.
To prevent a document with only a single matched entity
to achieve a disproportionately high matching score, we apply
a penalty factor to scale the raw matching scoreS Eiby the
fraction of matched entity types. We denote this penalty factor
withPFand compute the final scaled scoreS′
Eias:
S′
Ei=S Ei·1
1+(1
|matched sec(E i)|−1
|all sec|),(2)
whereS Eiis the raw matching score of maintenance event
Eias calculated in (1),|matched sec(E i)|is the number of
matched entities in maintenance eventE i(i.e., values for the
entities exist in queryQ), and|all sec|is the number of all
entities inE i.
To compute the desired output efficiently, we follow the pro-
cedure described in Algorithm 1 and further store vectorized
KG nodes and values in Chroma3to speed up retrieval.
Re-Ranker and Retriever.TheRe-Rankermodule refines
the results by re-scoring the topkdocuments. For this, we
recalculate the similarity between the user query and the doc-
uments with each theBM254matching method and theBCE-
RerankerModel. TheBCE-RerankerModeljointly encodes the
2See e.g., https://en.wikipedia.org/wiki/Cosine similarity
3https://docs.trychroma.com/
4https://pypi.org/project/BM25/Algorithm 1Document Matcher
Require: Input:Decomposed queryQ, maintenance event set
E
Ensure: Output:Document matching score listS E
1:Initialize the scoreS Ei← −0 for each maintenance event
Ei∈E
2:foreachE iinEdo
3:foreach(k j,vj)inQdo
4:iftype(k j) =patternthen
5:Check ifE i.sec=k j
6:s← −I(E i.sec[value] =v j){Exact match for
pattern-based entities}
7:else iftype(k j) =textualthen
8:Check ifE i.sec=k j
9:s← −sim(embed(E i.sec[text]),embed(v j))
10:end if
11:s← −s×norm(E i,wkj)
12:S Ei← −S Ei+s
13:end for
14:S′
Ei← −S Ei×PF
15:AppendS′
EitoS E
16:end for
17:returnDocument matching score listS E
query and each document as a single sequence, resulting in
richer token-level interactions than a dual encoder. With the
Reciprocal Rank Fusion (RRF)method, we integrate the sim-
ilarity scores from the subgraph-based,BM25(with a slightly
higher weight than the others), andBCE RerankerModel, to
combine rankings from all three methods into one robust final
ranking. TheRetrieverfetches the corresponding subgraph
(i.e., maintenance event) from the KG according to theRe-
Rankerresults. A subgraph with higher relevance scores is
considered more closely related to the user’s query. Using
SPARQLquery templates, we extract all relevant information
about the selected maintenance event asRDFdata from the
KG. A post-processing step is applied to compress, simplify,
and logically order theRDFdata, which often contains redun-
dant information or verboseURIs. The post-processed data is
concise and structured for efficient LLM consumption.
Feedback Loop.An optionalfeedback loopprovides users
with the possibility to flag insufficient answers in two ways:
asKnowledge GapsorError Mapping Issuesof the system.
Both flags trigger manual tasks, as described in Section V.
V. EVALUATION
We conduct a two-fold evaluation: a controlled quantitative
PoCanalysis to establish a baseline performance, and a con-
tinuous analysis on a Bosch production line foreightmonths.
A. Reproducibility and Setup
Table II shows thePoCconfiguration with LLMGPT
4.5, embedding and reranking viaBCEmbedding, vector store
Chroma and SPARQL queries to the KG.

TABLE II
SUSI-RAGPoCIMPLEMENTATION CONFIGURATION.
Component Configuration
Query decomposition & intentionGPT 4.5
Generation LLMGPT 4.5
LLM temperature0.1
EmbeddingBCEmbedding
Vector StoreChroma
Document Chunk Size500 characters
Document Chunk Overlap100 characters
Entity Weights (by Experts)phenomenon description: 0.40,
component: 0.15,errorcode: 0.15,
station: 0.10,process: 0.10,
line: 0.10
RRF Constant of Source Subgraph: 45, BM25 ReRank: 60,
BCE ReRanker: 40
B. PoC Evaluation
We evaluate thePoCbased on 26 expert-curated main-
tenance queries which originate via expert-verified source
documents and reference answers from six production stations
and diverse fault types, including sensor, communication, mo-
tion, mechanical, screw-handling and software incidents. The
retrieval performance measures the system’s ability to identify
the correct source document within the top-kresults. Table III
shows thatSuSi-RAGwith 96.2% (25/26 queries; 95% Wil-
son, Confidence Interval (CI): 81.1%-99.3%) outperforms in
Top-1 a vector-based RAG baseline including reranking and
implemented viaAzure AI Searchwith 61.5% (16/26 queries;
95% Wilson, CI: 42.5%-77.6%).SuSi-RAG’shigh top-1 score
is critical to reduce the cognitive load on shopfloor personnel
during time-sensitive maintenance tasks. On 26 queriesSuSi-
RAGanswers in nine more cases correctly in which the
baseline RAG fails, while no new failures are introduced. A
partial ablation, i.e., removing only the reranking component
(SuSi-RAGexcl. reranking, 18/26; 95% Wilson, CI: 50.0%-
83.5%), shows a value add of the graph-based retrieval over
the baseline (incl. reranking) as well as a clear value add of
the reranking component inSuSi-RAG. Note that the CIs of
the baseline and ofSuSi-RAGexcl. reranking overlap, so this
difference is indicative only with 26 queries. This hints at
complementary effects of structured retrieval, e.g., via graph-
based retrieval and expert weights, to improve the candidate
set, and cross-encoder reranking to push the correct document
to the top 1 position. Other components (expert weights,
penalty factor, BM25) are not ablated individually. A full
ablation study is future work.
We evaluated the generated answers on expert correctness
score (answer quality), completeness, and cosine similarity to
the expert answers. The expert correctness score is manually
rated with 0 (incorrect), 1, 2, or 3 (fully correct) by a domain
expert against the gold answer. The reported percentage is
the sum of ratings divided by the maximum score across
23 queries (69=3∗23). Three queries from the 26 had to
be excluded as for one query the baseline answer was not
evaluated by the experts by mistake, with no possibility torerun the experiment with the same experts, and two queries
were added to the set after the expert evaluation, again with
no possibility to rerun with the same experts. The expert
correctness score is evaluated on the same 23 queries for
both systems, all other results were run based on 26 queries.
Completeness is calculated as the proportion of elements in the
generated answer that match expert-identified key elements in
the gold standard answer. Cosine similarity measures the simi-
larity between the embedding representations of the generated
and gold standard answers. The expert correctness score with
SuSi-RAGwith 84.1% nearly doubles compared to the baseline
RAG as shown in Table IV. Cosine similarity and, especially,
the completeness are increased withSuSi-RAG.
TABLE III
EVALUATION OF RETRIEVAL PROCESS(IN%). KEY:N=NUMBER OF
EVALUATED QUERIES.
Configuration Top-1(n=26)Top-3(n=26)
Queries % Queries %
Baseline RAG 16/26 61.5% 24/26 92.3%
SuSi-RAG excl. reranking 18/26 69.2% 25/26 96.2%
SuSi-RAG 25/26 96.2% 26/26 100%
TABLE IV
EVALUATION OF ANSWER GENERATION(IN%). KEY:N=NUMBER OF
EVALUATED QUERIES.
Approach Expert
Correctness
Score(n=23)Completeness
(n=26)Cosine Sim.
(n=26)
Baseline RAG 44.9% 38.0% 73.2%
SuSi-RAG 84.1% 79.6% 83.2%
C. In-Use Production Analysis
SuSi-RAGhas been running on an active Bosch production
line foreightmonths. After initial deployment, the core devel-
opment team handedSuSi-RAGover to the operational IT plant
team, which developed a specializedMaintenance Chatbot
dashboard (Figure 5) to track key performance indicators and
generate operational insights. The system’s performance in the
Fig. 5. The Maintenance Chatbot dashboard developed by plant personnel
for tracking real-world usage and accuracy metrics.
production environment shows the following characteristics:

•Usage Volume:As of April 2026, the system has suc-
cessfully handled10,664Q&A interactions across8,034
individual sessions.
•Confirmed Error Rate:Of 10,664 answers, users
flagged 529 for review; maintenance experts confirmed
400 of them as incorrect, yielding a confirmed error rate
of 3.75% (95% Wilson, CI: 3.41-4.13%). Since unflagged
answers were not verified, 96.25% is an upper bound on
accuracy rather than a verified value, yet reflecting the
actual perceived reliability of the system by users.
The feedback loop ensures continuous evolvement of the KG.
We monitor two primary metrics (see Figure 6): 1.Knowledge
Gapsidentify specific Area-Line-Station combinations where
historical data has not been processed and, hence, not fed
into the KG. This alerts the IT plant team to prioritize data
ingestion for those stations. 2.Error Mapping Issuesoccur
when users ask questions for which no relevant historical
maintenance issue can be identified in the KG. This signals
a need to either correct existing triples or ingest new ”gold
answers” from recent incidents.
Fig. 6. Feedback monitor to identify and bridge maintenance knowledge gaps.
D. Limitations
Despite usefulness in practice, our work shows the following
limitations:
Ablation.The baseline comparison against a vector-based
approach andSuSi-RAGwithout reranking limits the value add
analysis of isolated components. A controlled, enhanced study
with ablations is the most important next step.
Sample Size.The verified PoC set of26queries is small, yet,
it is challenging, due to time and cost pressure, to collect more
expert-labelled data.
Expert Verification of Flagged Answers.The 529 answers
in-use are flagged by users. Unflagged answers were not
verified, hence, further errors may exist.
Reproducibility.While we show configuration settings and
parameters, see Table II, we may not disclose actual data and
code ofSuSi-RAGdue to proprietary reasons.
VI. LESSONSLEARNED
We discuss five lessons learned and add our deployment
experience ofSuSi-RAGat Bosch, spanning overeightmonths
and exceeding10,000interactions, yielding critical insights
into semantic maintenance systems lifecycles in Industry 4.0.A. Granularity and Precision through Subgraph Matching
A primary driver of our system’s success is the transition
from coarse-grained text chunk matching to fine-grained main-
tenance event subgraph matching. By incorporating domain-
specific node weights and penalty factors for partial matches,
we achieve a near-perfect retrieval accuracy in thePoC.
The quantitative results confirm that for complex equipment
maintenance, thestructural contextprovided by a KG is
more effective than pure similarity in vector space. Some key
procedures are embedded within images which we address in
future work (see Section VII).
B. The Shift from Static Knowledge to an Evolving Ecosystem
The eight-month deployment underlines the need of contin-
uous updates for industrial KGs. Instead of reactive documen-
tation, we utilize theMaintenance Chatbotdashboard to drive
aContinuous Knowledge Lifecycle:
Usage-Driven Formalization: By monitoringKGs, the user
demand now dictates the priority of formalization. This trans-
forms the KG from a passive tool into a strategic driver,
focusing expert effort on the most frequent information voids.
Managing Semantic Debt: We useError Mapping Issues
to quantifysemantic debt, the discrepancy between codified
triples and shopfloor incidents. Logging these asgold answers
triggers a self-correcting cycle, ensuring synchronized KG
evolution with machinery updates.
This proactive loop ensures the system remains resilient in
a high-volume production environment, sustaining an upper
bound answer accuracy of96.25%across10,664interactions.
C. Speed and Volume Adjustments (R4)
This part summarizesthreeminor improvements to meet
speed and volume requirements: (i) to achieve a small time to
answer (R4), we significantly increase inference speed during
query decomposition by reusing historical query decomposer
results stored in the vector database (seeQuery Decomposer
in Section IV); (ii) as similarity search can become slow, we
increase speed by the KG vectorization (seeDoc-Matcherin
Section IV); (iii) we compressRDFdata before prompting to
the LLM (seeRe-Ranker and Retrieverin Section IV).
D. Requirements Fulfillment
R1is met in thePoCwhere the expert-rated answer quality
(84.1%) exceeds the required 0.7. After evaluating the in-
use deployment ofeightmonths, we observe that the upper
bound accuracy of 96.25% and a confirmed error rate of 3.75%
indicate thatR1is met. A verified accuracy requires a follow-
up study (see Section V-D). The source links provided in the
answers satisfyR2. Especially the feedback loop fulfillsR3.
Finally, the usage-driven formalization and speed and volume
adjustments satisfyR4sufficiently.
VII. CONCLUSION ANDFUTURESTEPS
We introduceSuSi-RAG, a novel hybrid graph RAG so-
lution, to address critical knowledge access and utilization
challenges within equipment maintenance at Bosch. In its core,
SuSi-RAGcontains a maintenance event subgraph similarity

matching algorithm with expert-weighted entities and a partial-
match penalty factor, complemented by vector retrieval.SuSi-
RAGeffectively handles issues arising from complex causal
chains and cross-domain information resulting in a nearly
doubled expert-rated answer quality from 44.9% to 84.1% and
an increased retrieval accuracy from 61.5% to 96.2% in aPoC
setting. We show practical value in a successfuleightmonth
deployment on a Bosch production line whereSuSi-RAG
handled more than10,000interactions, with an upper bound
answer accuracy of96.25%(confirmed error rate 3.75%).
The modular design ofSuSi-RAGcomprises anLLM-based
Interface,fourmain sequential query-handling modules, and
a fifth module for continuous data quality improvement.SuSi-
RAGensures high-precision responses and offers advantage of
reusable components for other RAG systems within Bosch.
In the future, we target the systems’ limitations. First, we
increase the number of expert-verified maintenance queries to
increase statistical reliability of the performance. Second, we
conduct a controlled full ablation study to identify the value-
add components. Third, we include multi-modal data, starting
with images which are helpful in complex maintenance tasks.
Fourth, we explore agent integration, e.g., for complex rea-
soning tasks to develop suggestions on KG completion. These
suggestions can after expert review be added to the KG without
a prior, actual incident. Fifth, we enhance explainability by
adding retrieval path and justification for the ranking.
ACKNOWLEDGEMENTS
The authors thank Qiushi Cao, Tianyang Liu, Sebastian
Monka and Irl ´an Grangel-Gonz ´alez for valuable exchanges on
this work.
DECLARATION ONGENERATIVEAI
During the preparation of this work, the authors used
Gemini Enterprise 2.5 Pro (with Nano Banana 2.5) for Figure 1
in order to: Generate large portions of the image. The authors
further used Gemini Enterprise 2.5 Pro on parts of the paper in
order to: Rephrase small portions of the text. After using this
tool, the authors reviewed and edited the content as needed
and take full responsibility for the publication’s content.
REFERENCES
[1] H. Lasi, P. Fettke, H.-G. Kemper, T. Feld, and M. Hoffmann, “Industry
4.0,”Business & information systems engineering, vol. 6, no. 4, 2014.
[2] B. Lin, W. Wu, and M. Song, “Industry 4.0: Driving factors and impacts
on firm’s performance: An empirical study on china’s manufacturing
industry,”Annals of Operations Research, vol. 329, no. 1, 2023.
[3] L. Silvestri, A. Forcina, V . Introna, A. Santolamazza, and V . Cesarotti,
“Maintenance transformation through industry 4.0 technologies: A sys-
tematic literature review,”Computers in Industry, vol. 123, 2020.
[4] A. Iglesias Molina, J. A. Bernab ´e Diaz, P. Deshmukh, P. P. Es-
pinoza Arias, A. Ayll ´on-Ben ´ıtez, A. Fern ´andez Izquierdo, J. M. Ponce-
Bernab ´e, S. P ´erez, E. Ruckhaus, O. Corchoet al., “Ontology man-
agement in an industrial environment: The basf governance operational
model for ontologies (gomo),”2022 ISMB Bio-Ontologies, 2022.
[5] M. Yahya, A. Ali, Q. Mehmood, L. Yang, J. G. Breslin, and M. I. Ali,
“A benchmark dataset with knowledge graph generation for industry 4.0
production lines,”Semantic Web, vol. 15, no. 2, 2024.
[6] M. Hofer, D. Obraczka, A. Saeedi, H. K ¨opcke, and E. Rahm, “Construc-
tion of knowledge graphs: Current state and challenges,”Information,
vol. 15, no. 8, 2024.[7] E. G. Kalaycı, I. Grangel Gonz ´alez, F. L ¨osch, G. Xiao, A. ul Mehdi,
E. Kharlamov, and D. Calvanese, “Semantic integration of bosch
manufacturing data using virtual knowledge graphs,” inInternational
Semantic Web Conference. Springer, 2020.
[8] T. R. Chhetri, S. Aghaei, A. Fensel, U. G ¨ohner, S. G ¨ul-Ficici, and
J. Martinez-Gil, “Optimising manufacturing process with bayesian
structure learning and knowledge graphs,” inComputer Aided Systems
Theory - EUROCAST 2022 - 18th International Conference, Revised
Selected Papers, vol. 13789. Springer, 2022. [Online]. Available:
https://doi.org/10.1007/978-3-031-25312-6 70
[9] Y . Hu, Z. Lei, Z. Zhang, B. Pan, C. Ling, and L. Zhao, “Grag:
Graph retrieval-augmented generation,” inFindings of the Association
for Computational Linguistics: NAACL 2025, 2025.
[10] Z. Xu, M. J. Cruz, M. Guevara, T. Wang, M. Deshpande, X. Wang,
and Z. Li, “Retrieval-augmented generation with knowledge graphs
for customer service question answering,” inProceedings of the 47th
international ACM SIGIR conference on research and development in
information retrieval, 2024.
[11] Y . Gao, Y . Xiong, X. Gao, K. Jia, J. Pan, Y . Bi, J. Sun, H. Wanget al.,
“Retrieval-augmented generation for large language models: A survey,”
arXiv preprint arXiv:2312.10997, 2023.
[12] P. Lewis, E. Perez, A. Piktus, F. Petroni, V . Karpukhin, N. Goyal,
H. K ¨uttler, M. Lewis, W.-t. Yih, T. Rockt ¨aschelet al., “Retrieval-
augmented generation for knowledge-intensive nlp tasks,”Advances in
neural information processing systems, vol. 33, 2020.
[13] B. Peng, Y . Zhu, Y . Liu, X. Bo, H. Shi, C. Hong, Y . Zhang, and S. Tang,
“Graph retrieval-augmented generation: A survey,”ACM Transactions
on Information Systems, vol. 44, no. 2, 2025.
[14] D. Edge, H. Trinh, N. Cheng, J. Bradley, A. Chao, A. Mody, S. Truitt,
D. Metropolitansky, R. O. Ness, and J. Larson, “From local to global:
A graph rag approach to query-focused summarization,”arXiv preprint
arXiv:2404.16130, 2024.
[15] M. Li, S. Miao, and P. Li, “Simple is effective: The roles of graphs and
large language models in knowledge-graph-based retrieval-augmented
generation,”arXiv preprint arXiv:2410.20724, 2024.
[16] B. Sarmah, D. Mehta, B. Hall, R. Rao, S. Patel, and S. Pasquali, “Hy-
bridrag: Integrating knowledge graphs and vector retrieval augmented
generation for efficient information extraction,” inProceedings of the
5th ACM International Conference on AI in Finance, 2024.
[17] S. Xu, M. Chen, and S. Chen, “Enhancing retrieval-augmented gen-
eration models with knowledge graphs: Innovative practices through a
dual-pathway approach,” inAdvanced Intelligent Computing Technology
and Applications. Springer Nature Singapore, 2024.
[18] T. Zhou, Y . Liu, M. Kumar, and L. Zou, “Lightweight query-adaptive
rag framework for knowledge support in smart manufacturing,”Journal
of Manufacturing Systems, vol. 86, 2026.
[19] A. Chandrasekhar, J. Chan, F. Ogoke, O. Ajenifujah, and A. Barati
Farimani, “Amgpt: A large language model for contextual querying in
additive manufacturing,”Additive Manufacturing Letters, vol. 11, 2024.
[Online]. Available: https://www.sciencedirect.com/science/article/pii/
S2772369024000409
[20] R. Manzini, A. Regattieri, H. Pham, and E. Ferrari,Maintenance for
industrial systems. Springer, 2010.
[21] H. Zhang, W. J. Schmidt, X. Shen, Q. Cao, S. Monka, and
A. Paschke, “Knowledge graph construction towards a graph rag-
enhanced intelligent maintenance chatbot,” inInternational Workshop
on Scaling Knowledge Graphs for Industry 2025, 2025. [Online].
Available: https://ceur-ws.org/V ol-4064/SKGi-paper3.pdf
[22] F. Wang, D. Shi, J. Aguilar, X. Cui, J. Jiang, L. Shen, and M. Li, “Llm-
kgmqa: large language model-augmented multi-hop question-answering
system based on knowledge graph in medical field,”Knowledge and
Information Systems, vol. 67, no. 8, 2025.
[23] M. R. Karim, F. Hermsen, S. A. Chala, P. De Perthuis, and A. Mandal,
“Scalable semi-supervised graph learning techniques for anti money
laundering,”IEEE Access, vol. 12, 2024.
[24] N. F. Liu, K. Lin, J. Hewitt, A. Paranjape, M. Bevilacqua, F. Petroni, and
P. Liang, “Lost in the middle: How language models use long contexts,”
Transactions of the association for computational linguistics, 2024.
[25] I. Grangel-Gonz ´alez, F. L ¨osch, and A. ul Mehdi, “Knowledge graphs
for efficient integration and access of manufacturing data,” in2020 25th
IEEE International Conference on Emerging Technologies and Factory
Automation (ETFA), vol. 1, 2020.
[26] N. Youdao, “Bcembedding: Bilingual and crosslingual embedding for
rag,” https://github.com/netease-youdao/BCEmbedding, 2023.