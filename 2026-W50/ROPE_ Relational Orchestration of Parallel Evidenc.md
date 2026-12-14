# ROPE: Relational Orchestration of Parallel Evidence for Multi-Hop RAG

**Authors**: Hangqi Ren, Zhaobo Zhang, Guowei Li, Yulong Han, Yunlong Hou, Hao Ya, Donggang Cao

**Published**: 2026-12-09 14:12:34

**PDF URL**: [https://arxiv.org/pdf/2612.15038v1](https://arxiv.org/pdf/2612.15038v1)

## Abstract
Knowledge-graph-augmented RAG (KG-RAG) connects information across documents through entity--relation graphs, providing a natural mechanism for recovering evidence chains in multi-hop QA. However, existing KG-RAG methods tend to use relations at individual stages rather than throughout the retrieval process. During ranking, relation signals are often reduced to node or document scores and no longer guide evidence assembly across hops. Without such guidance, evidence can be highly relevant or graph-connected but still fail to follow the question's relation structure, producing an incomplete or incorrect chain. To address this, we present Relation-Driven Throughout, a design principle that makes relations the organizing structure of multi-hop retrieval, and implement it as ROPE. ROPE preserves and anchors corpus relations in a sentence-level implicit graph. It compiles the question into dependency-aware relation queries, retrieves candidate sentences for them in parallel, and uses controlled assembly to form compact evidence groups. Across HotpotQA, 2WikiMultihopQA, and MuSiQue, ROPE achieves 4.7% higher average accuracy than the strongest baseline under a common encoder and answer model. It also improves evidence density and complete-chain coverage under a fixed budget while maintaining low online latency and token consumption. Ablations confirm the contribution of relation-driven design at each evaluated stage.

## Full Text


<!-- PDF content starts -->

ROPE: Relational Orchestration of Parallel Evidence for Multi-Hop RAG
Hangqi Ren1∗, Zhaobo Zhang1∗, Guowei Li1, Yulong Han1,
Yunlong Hou1, Hao Ya2, Donggang Cao1†
1School of Computer Science, Peking University, Beijing, China
2LiaoNing Finance and Trade College
2501213336@stu.pku.edu.cn, zhang_zb@pku.edu.cn, 2601112032@stu.pku.edu.cn,
yulonghan@stu.pku.edu.cn, hyl18736691161@stu.pku.edu.cn, lc-hya@lncmxy.edu.cn, caodg@pku.edu.cn
Abstract
Knowledge-graph-augmented RAG (KG-RAG) connects in-
formation across documents through entity–relation graphs,
providinganaturalmechanismforrecoveringevidencechains
in multi-hop QA. However, existing KG-RAG methods tend
touserelationsatindividualstagesratherthanthroughoutthe
retrieval process. During ranking, relation signals are often
reducedtonodeordocumentscoresandnolongerguideevi-
denceassemblyacrosshops.Withoutsuchguidance,evidence
can be highly relevant or graph-connected but still fail to fol-
lowthequestion’srelationstructure,producinganincomplete
orincorrectchain.Toaddressthis,wepresentRelation-Driven
Throughout, a design principle that makes relations the orga-
nizing structure of multi-hop retrieval, and implement it as
ROPE. ROPE preserves and anchors corpus relations in a
sentence-level implicit graph. It compiles the question into
dependency-aware relation queries, retrieves candidate sen-
tences for them in parallel, and uses controlled assembly to
form compact evidence groups. Across HotpotQA, 2Wiki-
MultihopQA,andMuSiQue,ROPEachieves4.7%higherav-
erage accuracy than the strongest baseline under a common
encoder and answer model. It also improves evidence den-
sity and complete-chain coverage under a fixed budget while
maintaining low online latency and token consumption. Ab-
lations confirm the contribution of relation-driven design at
each evaluated stage.
Code— https://github.com/syswonder/ROPE
Introduction
Retrieval-Augmented Generation (RAG) gives large lan-
guage models access to external knowledge, improving ac-
curacy, verifiability, and access to current information on
knowledge-intensivetasks(Lewisetal.2020).StandardRAG
ranks text fragments independently by their semantic simi-
larity to the question. The retrieved fragments are therefore
not guaranteed to form a coherent evidence chain. This lim-
itationisespeciallypronouncedinmulti-hopQA,wherethe
retrievermustrecoveracompletecross-documentchainthat
follows the question’s relation structure and maintains con-
sistentintermediateentities(Yangetal.2018;Hoetal.2020;
Trivedietal.2022).Amissingbridgeoraninconsistententity
∗These authors contributed equally.
†Corresponding author.canleavethefinalcontextunabletosupporttheanswer.Sim-
plyaddingmorecontextdoesnotsolvethisproblemandmay
introduce irrelevant text that interferes with generation (Liu
et al. 2024; Yoran et al. 2024).
One line of work obtains evidence sequentially through
question decomposition or iterative search. MDR extends
candidatepathswithbeamsearch(Xiongetal.2021),Baleen
condensesevidencebetweenrounds(Khattab,Potts,andZa-
haria2021),andIRCoTalternatesretrievalwithintermediate
reasoning (Trivedi et al. 2023). Evidence from one hop can
guide the next, but this creates a serial dependency on inter-
mediate answers. Early errors can then affect later retrieval
steps, and each hop requires additional model calls.
The second line, KG-RAG, organizes a corpus through
linksamongentities,relations,passages,orsentences.These
linksturnmulti-hopretrievalfromindependenttextmatching
into a structured search problem. HippoRAG, HippoRAG2,
LinearRAG,andG-Reasoneruseassociativememory,graph
propagation, implicit text graphs, or learned graph infer-
ence (Gutiérrez et al. 2024, 2025; Zhuang et al. 2026; Luo
et al. 2026). GNN-RAG and G-Retriever organize retrieval
results as reasoning paths or connected subgraphs (Mavro-
matis and Karypis 2025; He et al. 2024). Across these ap-
proaches, graph structure provides a natural basis for recov-
ering cross-document evidence chains.
CurrentKG-RAGmethods,however,userelationsmainly
within individual stages. Relations define the offline graph
and may guide seed activation or message passing. During
ranking,theyareusuallyreducedtoseparatescoresfornodes,
sentences, or documents. Consequently, the final candidates
may not follow the question’s relation dependencies or con-
nect through the same intermediate entity.
Without these constraints, independently ranked candi-
datesmaymatchdifferentquestionrelationsbutrefertodif-
ferent intermediate entities. Combining them can produce a
brokenorincorrectchain.Evenaconnectedpathorsubgraph
may still violate the question’s dependencies. Multi-hop re-
trieval must therefore do more than find evidence for each
relation.Itmustbindthatevidencethroughconsistententities
according to the question’s relation structure.
These observations motivateRelation-Driven Through-
out. In this view, relations organize the full multi-hop re-
trieval process rather than serving only as features for graph
construction or scoring. They determine what the corpus
arXiv:2612.15038v1  [cs.CL]  9 Dec 2026

representation preserves, how the question is compiled into
retrieval targets, and how candidates are retrieved and con-
nected. Retrieval then centers on evidence that satisfies the
question’s relation structure, rather than on independently
relevant texts.
WeimplementthisprincipleinROPE(Relational Orches-
tration of Parallel Evidence). ROPE stores raw sentences in
a sentence-level implicit graph, avoiding the relation loss
caused by explicit triple extraction. Summary anchors and
contextualaliaslinksexposetheentitiesinvolvedinthesere-
lations. ROPE then compiles the question into dependency-
aware atomic relation queries and retrieves an independent
candidate layer for each query in parallel. Finally, it binds
candidatesacrosslayersaccordingtorelationdependencies.
Selectivity constraints prevent excessive expansion and pro-
duce compact evidence groups with minimal noise. With
this design, relations are no longer confined to individual
stages. They guide evidence representation, discovery, and
connection throughout multi-hop retrieval.
WeevaluateROPEonHotpotQA,2WikiMultihopQA,and
MuSiQue with Qwen3-Embedding-0.6B for retrieval and
GPT-4o-miniforanswering.ROPEranksfirstoneveryend-
to-endmetricwereport.Underafixedbudget,sentence-level
retrievalimprovesevidencedensityandcontrolledassembly
improves complete-chain coverage. The gains are largest on
MuSiQue, where evidence chains are longer and more dis-
persed.Meanwhile,parallelrelationretrievalandsingle-pass
evidence assembly reduce online latency, while sentence-
level delivery reduces irrelevant context and token use.
Our main contributions are as follows:
•We introduceRelation-Driven Throughout, a relation-
centeredviewofretrieval.Itelevatesrelationsfromlocal
signalstoanorganizingprinciplefortheentiremulti-hop
retrieval process: relation preservation, question compi-
lation, candidate retrieval, and evidence assembly.
•WedevelopROPE,whichcombinesasentence-levelim-
plicit relation index, entity-identity augmentation, one-
shot relation decomposition, parallel retrieval, and con-
trolled assembly. Together, these components turn scat-
tered relation instances into complete, entity-consistent
evidence groups.
•Experiments on three benchmarks show that ROPE im-
proves answer quality, evidence density, and complete-
chain coverage while maintaining low latency and to-
ken consumption. Ablations isolate the contribution of
relation-driven design to corpus representation, question
organization, and evidence assembly.
Related Work
Structured Corpus and Relation Representation.KG-
RAG methods organize corpora through entities and rela-
tions. HippoRAG builds a knowledge graph for associa-
tive retrieval (Gutiérrez et al. 2024). E2GraphRAG elimi-
nates explicit relation extraction and streamlines graph in-
dexing(Zhaoetal.2025),whileKG2RAGexpandsretrieved
chunksalongknowledge-graphlinks(Zhuetal.2025).RAP-
TOR and GraphRAG use summary hierarchies and entity
communities (Sarthi et al. 2024; Edge et al. 2024). Priorwork also compares passage-, sentence-, and proposition-
levelretrievalunderfixedcontextbudgets(Chenetal.2024).
LinearRAG preserves implicit links from raw sentences in
anentity–sentence–passagegraphbutreturnspassagestothe
generator(Zhuangetal.2026).ROPEadoptsasentence-level
implicitrepresentation,recoversidentitiesforcross-sentence
connections, and uses sentences for retrieval and delivery.
Multi-Hop Decomposition and Retrieval Execution.
Dense retrieval encodes the full question as one vec-
tor (Karpukhin et al. 2020). Multi-hop methods instead up-
dateretrievalasreasoningproceeds.GoldEnRetrievergener-
atesnewqueriesfromearlierevidence(Qietal.2019);MDR
expandsdocumentpathswithbeamsearch;andBaleencon-
densesevidencebetweenretrievalrounds(Xiongetal.2021;
Khattab, Potts, and Zaharia 2021). Least-to-Most decom-
posescomplexquestionsintoasequenceofsimplersubprob-
lems (Zhou et al. 2023), while IRCoT and ITER-RETGEN
alternateretrievalwithreasoningorgeneration(Trivedietal.
2023;Shaoetal.2023).Multi-roundmethodscanrefinelater
retrieval,buttheyexecuteserially.ROPEextractstheatomic
relationsandtheirdependenciesonce,thenretrievesthemin
parallel.
Graph Propagation and Evidence Selection.KG-RAG
supports several forms of graph retrieval. HippoRAG2 runs
PersonalizedPageRankovergraphtopology(Gutiérrezetal.
2025).GFM-RAGandG-Reasonertraingraphmodelstore-
trieve relevant nodes or documents (Luo et al. 2025, 2026).
GNN-RAG identifies candidate entities from question–
relation matches and then extracts reasoning paths (Mavro-
matis and Karypis 2025). G-Retriever selects compact sub-
graphs using the textual relevance of nodes and edges (He
et al. 2024). Other methods optimize text after retrieval:
RankRAG and RECOMP rerank or select context, while
LLMLingua and LongLLMLingua compress it (Yu et al.
2024; Xu, Shi, and Choi 2024; Jiang et al. 2023, 2024).
Across thesemethods, relationuse generallyends withrele-
vancescores,paths,orsubgraphs.ROPEinsteadusesrelation
constraints to assemble cross-document evidence.
Method
ROPEembodiesRelation-Driven Throughout,withrelations
guiding every stage of retrieval.
Overview
Figure 1 illustrates ROPE’s four-stage pipeline for a corpus
Dand a multi-hop questionq. First, corpus-side organiza-
tion stores relations in a sentence-level implicit graph and
creates entity interfaces with summary anchors and contex-
tual aliases. Second, question-side organization extracts the
atomicrelationqueriesandtheirdependencies.Italsotreats
the question as a relation that virtually connects its entities.
Third, parallel retrieval builds one candidate layer for each
relation. Finally, controlled assembly connects candidates
across layers through shared entities, subject to dependency
andselectivityconstraints.Theresultisasetofcompactevi-
dencegroupsthatalignwiththequestion’srelationstructure.

Relation-Driven Throughout: From Relation Instances to Evidence Chains
Corpus Relation Organization Question Relation Organization Parallel Relation Recall Controlled Evidence AssemblyOFFLINE INDEX ONLINE RETRIEV AL
Summary Anchor
s1Shefounded Platform P.
She Alice Smith
Alias Linking
s2A. Smithcollaborated with
Researcher B.
A. Smith Alice Smith
Sentence recordEntity interface
s1Alice Smith·Platform P
s2Alice Smith·Researcher B.
Shared Sentence IndexWhich universityemploysthe
collaborator ofthefounder of
Platform P?
LLM
One-shot decomposition
q1Platform P + founded by
q2#1+ collaborated with
q3#2+ employed by
Placeholders resolved during assemblyq1 q2 q3
Shared Sentence Index
q1 q3
q2Top-N recalled sentences
1A. Smithcollaborated with
Researcher B.
2Dr. Chenworked with
Researcher D.
3Dr. Leeco-authored a paper
with Researcher B.Candidates Bind & merge Ranked groups
q1
q2
q3Alice SmithResearcher B
×
Budget limit3/3 relation layers
...
Top-ranked evidence group
q1
q2
q3Shefounded Platform P.
She ↔ A. Smith via Alice Smith
A. Smithcollaborated withResearcher B.
Shared entity: Researcher B
University U employsResearcher B.Top-n groups
Answer model
Answer: University UFigure 1: Overall pipeline of ROPE.
Offline Corpus-Side Relation Organization
Explicit knowledge graphs often use OpenIE to convert
sentences into entity–relation–entity triples (Angeli, John-
son Premkumar, and Manning 2015). Relations that are
missed, normalized incorrectly, or expressed by multiple
predicates may never enter the graph. Extraction quality
therefore limits recall (Bhardwaj, Aggarwal, and Mausam
2019; Gashteovski et al. 2022; Zhuang et al. 2026). ROPE
keepstherawsentencesandavoidsthisloss.Therelationsre-
mainimplicit,however,andtheirargumentsmaybeobscured
by pronouns, omitted subjects, or name variants. ROPE ad-
dresses both problems with a sentence-level implicit graph,
summary anchors, and contextual aliases.
Sentence as Relation Carrier: Sentence-Level Implicit Re-
lation Graph.ROPE treats each sentence as one relation
instance. It assigns no structured predicate label and instead
preserves the full natural-language context.
Lett pandd pbe the title and body of passagep. ROPE
splitsd pinto sentencess p,jwith spaCy (Honnibal et al.
2020) and extractsE p,jfrom each sentence andEtitle
pfrom
the title. The sentence-level implicit relation index is
R={︂
rp,j=(︂
sp,j, tp,Ep,j,Etitle
p)︂}︂
p,j.(1)
ROPEremovesordinalandcardinalmentions,normalizes
the remaining entity names, and stores those names in the
index.Eachsentenceretainsitsrelationexpression,whileits
entityinterfaceprovidesbindingpositionsforcross-sentence
links. Relation types are matched at query time through se-
mantic similarity rather than stored as explicit edge labels.
Explicitmentionsalonearenotenough.Apersonmaylater
appearas“he”or“she,”andanentitymayhaveafullname,
abbreviation, or alias. ROPE augments sentence interfaces
with stable identities underCoreference as Relation.
Coreference as Relation: Referential Recovery.A rela-
tion can connect evidence across sentences only when its
arguments have stable identities. Figure 2 shows the two
recoverysteps:summaryanchorsaddpassageidentitywhena sentence lacks an explicit subject, and contextual alias
linking unifies different names for one entity.
Anchor as Relation: Summary-Anchor Identity Comple-
tion.A passage title often names its central entity. Later
sentencesmayrefertothatentitywithapronounorabbrevi-
ation,oromititaltogether.ROPEusesthetitleasasummary
anchor and adds its identity to each sentence interface.
Forapassagepwithavalidtitlet p,theanchor-augmented
interface of sentences p,jis
Eanchor
p,j = Unique(︂
Ep,j∪ Etitle
p∪ {ν(t p)})︂
.(2)
Here,ν(·)denotes name normalization. The interface re-
tains both the title NER entitiesEtitle
pand the normalized
fulltitleν(t p).Anumerictitlewithnosemanticcontentcon-
tributes no anchor and leavesE p,junchanged. For corpora
without titles, an LLM can generate short anchors offline.
The operation only augments the entity interface; it nei-
therperformsexplicitcoreferenceresolutionnorrewritesthe
sentence.Forexample,ifapassagetitled“AliceSmith”con-
tains “She later directed the film,” ROPE adds Alice Smith
to the interface while leaving the sentence unchanged.
Aliases as Relation: Context-Aware Alias Linking.Sum-
mary anchors recover entities hidden by pronouns or omis-
sion, but they do not unify explicit name variants. A full
name, abbreviation, or cross-language form may refer to the
same entity and yet fail to match exactly.
ROPE disambiguates aliases with contextual representa-
tions(Wuetal.2020).Foreachmentionm,itbuildsasmall
setC(m)of canonical candidates using core-token overlap,
namespecificity,andabbreviationcompatibility.Letx mand
xcdenote the mention and candidate contexts. Their score
and best link are
s(m, c) =f θ(xm)⊤fθ(xc), c∗(m) = arg max
c∈C(m)s(m, c),(3)
wheref θisanormalizedencoder.ROPEacceptsthebestlink
only when its score is at leastτand exceeds the runner-up

Summary-Anchor Identity Completion
Context-A ware Alias LinkingDocument segment
Michael Curtiz
He was born in 1886.
Raw interface: {1886}Unique segment anchor
Michael Curtiz
Add anchor identityAnchor-enhanced
{ Michael Curtiz, 1886 }
Keech is a British-
Mauritian model.Context comparison
Hazel Keech match
Michael Keech mismatch
score ≥ τ · margin ≥ ΔAlias-enhanced
{ Hazel Keech  }
Runtime entity interface E(s) = Unique(E anchor (s) ∪  Ealias(s))Figure2:Corpus-siderelationanchoring.Summaryanchors
and context-aware alias linking jointly form the runtime en-
tity interface for cross-sentence connections.
ρ(m)by at least∆. The augmented interface is
E(sp,j) = Unique(︂
Eanchor
p,j ∪ {c∗(m) :m∈ E p,j,
s(m, c∗)≥τ, s(m, c∗)−ρ(m)≥∆})︂
.(4)
The resulting interface combines summary anchors with
accepted aliases. Relation instances obscured by references
or name variants can then connect across sentences.
Question-Side Relation Organization
Corpus-side organization preserves relation instances and
exposestheirargumentsthroughentityinterfaces.ROPEor-
ganizesthequestionattwolevels.Thefullquestionservesas
aglobalrelationthatvirtuallyconnectsitsentities.OneLLM
call extracts the atomic relations and their dependencies.
QuestionasRelation:QuestionRelationsandVirtualCon-
nections.Multi-hop questions often mention several enti-
ties. ROPE uses the full question as a relation so that these
entitiescanformvirtuallinksevenwhentheyneverco-occur
in one evidence sentence. The resulting links connect evi-
dence from separate branches.
ROPE extracts question entities with the same extraction,
normalization,andalias-linkingpipelineusedforthecorpus:
Mq={ν(m) :m∈NER(q)},
ˆ︁Eq= Unique (M q∪Alias(M q)).(5)
HereAlias(·)returns uniquely aligned canonical identities;
during assembly, ˆ︁Eqconnects cross-branch groups.
Relations at Once: One-Shot Relation-Chain Decomposi-
tion.Iterativeretrievalpredictsanintermediateanswerbe-
foreformingthenextquery.Thiscreatesaserialdependency,
and an early error can redirect all later retrieval.
ROPE avoids this serial dependency by using one LLM
call to decompose the question into atomic relation queries
and their dependencies:
Q(q) ={(q k,Dep(k), y k)}K
k=1,(6)
Hereq kis thek-th atomic query,Dep(k)lists its dependen-
cies, andy kindicates whether it requires new evidence.An unresolved answer from an earlier query appears as
a#iplaceholder in later queries. The LLM can therefore
expose all required retrieval relations in one decomposition
without knowing the intermediate entities. This separation
allowseachquerytoretrievecandidatesinparallelbasedon
itsrelationsemantics,whileentitydependenciesareresolved
during assembly.
Relation-Driven Retrieval
After question preprocessing, ROPE first retrieves candi-
dates for each relation, then assembles them under relation-
dependencyandentity-selectivityconstraints.Figure3shows
the process for a comparison question.
Relation as Recall: Parallel Relation RecallEach atomic
query represents a single relation in the question. Rather
than rank all evidence with one full-question vector, ROPE
maintains a separate candidate layer for every relation.
Leth(·)beasentenceencoder.Thecandidatesetforrela-
tion querykis
Sk= TopNk{︂
h(qk)⊤h(s) :s∈ R}︂
,(7)
whereRistheimplicitrelationindex.LetPH(q k)betheun-
resolvedplaceholdersinq k,suchas#i.Theretrievalbudget
depends on whether the query contains a known entity:
Nk=⎧
⎪⎨
⎪⎩0, y k=False,
Nlarge,PH(q k)̸=∅,
Nsmall,PH(q k) =∅.(8)
Querieswithknownentitiesuseasmallbudgetforprecise
retrieval.Placeholderquerieslacktheintermediateentityand
usealargerbudgettocovermorepossiblerelationinstances.
Aggregationstepsdonotretrieveevidence.Allrelationlayers
searchthesameindexindependentlyandinparallel,withno
shared ranking or intermediate answer.
After retrieval, an entity in a high-ranked sentence may
uniquely identify an unretrieved passage. ROPE then adds
a single representative sentence from that passage to the
corresponding relation layer. This step fills local recall gaps
without starting another serial search. The output remains
separated by relation, and the next stage determines which
candidates form a valid chain.
Relation as Constraint: Controlled Evidence Assembly
The candidate sets{S k}preserve the relation assigned to
each layer. ROPE connects a candidate inS konly to can-
didates in a dependency layerS r, wherer∈Dep(k). A
connection also requires a shared entity, which binds the
arguments of the two relation instances.
Shared entities are not equally selective. A frequent en-
tity appears in more relation contexts, making its cross-
layerbindingsmorelikelytoexpandtounrelatedcandidates.
ROPE uses corpus frequencyf(e)to approximate relation
degree and set the connection budget:
B(e) = clip(︄⌈︄
β√︁
f(e)⌉︄
, Bmin, Bmax)︄
.(9)
The binding betweens i∈ Skands j∈ Sris
(sj, r)e− →(s i, k)⇐⇒r∈Dep(k),
e∈ E(s i)∩ E(s j), u(e)< B(e),(10)

Which film has the director who is older,
God's Gift to Women or Aldri annet enn bråk?
Question relation: compare director ageBinding conditions
dependency shared entity
u(e) < B(e) fan-in ≤ L_fan
Local Group A
God's Gift to Women was
directed by Michael Curtiz.
Michael Curtiz
Michael Curtiz was born in 1886.Local Group B
Aldri annet enn bråk was
directed by Edith Carlmar.
Edith Carlmar
Edith Carlmar was born in 1911.Relation layer q1: directed by
Relation layer q2: born inNo intra-layer
edge
Question-level virtual connection
Comparison-ready Evidence Group
God's Gift to Women was
directed by Michael Curtiz.
Michael Curtiz was born in 1886.Aldri annet enn bråk was
directed by Edith Carlmar.
Edith Carlmar was born in 1911.
Answer: God's Gift to WomenFigure 3: Controlled assembly for a comparison question.
Argumentbindingconnectscandidatesacrossrelationlayers,
and the question-level virtual relation joins the local chains.
Hereu(e)counts the connections already made throughe.
The budget decreases with frequency, so binding favors less
frequentsharedentities.EachcandidateacceptsatmostL fan
earliercomponents.Connectionsfollowalloweddependency
layers, while candidates within a layer remain separate.
Validcross-layerbindingsareprogressivelymergedalong
relation dependencies to form local evidence groupsG m.
Comparison and multi-branch questions may produce sepa-
ratelocalgroups.Asthequery-levelanchor, ˆ︁Eqjoinsgroups
that each contain a question entity:
Ga∼qGb⇐⇒(︂
E(Ga)∩ˆ︁Eq̸=∅)︂
∧(︂
E(Gb)∩ˆ︁Eq̸=∅)︂
.(11)
ROPE ranks groups by relation-layer coverage, the best
rank in each layer, mean retrieval score, and group size.
Groups that cover more question entities receive priority.
As a final safeguard against excessive growth, ROPE keeps
the top-ksentences from each relation layer when a group
exceeds its title or sentence cap.
FromEvidenceGroupstoAnswerGeneration.Thetop-n
groupsareformattedas[Group i]blockscontainingtitles
and evidence sentences. The answer model then combines
theseblockswiththequestiondecompositionandtheoriginal
question to generate the final answer.
Experiments
We evaluate ROPE along three axes—answer quality, re-
trievalunderafixedbudget,andsystemcost—anduseatomic
ablations to attribute each result to its mechanism.
Experimental Setup
Datasets.We use three multi-hop QA benchmarks. Hot-
potQA tests cross-document composition and compari-
son (Yang et al. 2018). 2WikiMultihopQA emphasizes
cross-entity chains and multi-branch comparison (Ho
et al. 2020). MuSiQue contains long, sparse compositional
chains(Trivedietal.2022).FollowingHippoRAG2(Gutiér-
rez et al. 2025), we randomly sample 1,000 questions from
each dataset and use the same sample for all methods.Hotpot 2Wiki MuSiQue
MethodCon-
AccLLM-
AccCon-
AccLLM-
AccCon-
AccLLM-
Acc
Direct 41.4 49.5 31.9 35.6 17.1 23.0
Dense RAG 65.3 74.3 54.1 58.3 33.6 39.9
IRCoT 69.7 76.6 68.3 70.9 38.5 39.7
E2Graph 50.5 53.0 30.1 33.9 9.9 13.2
HippoRAG 60.5 68.3 66.2 67.4 29.5 32.0
GFM-RAG 65.7 72.1 71.3 69.9 33.1 36.9
HippoRAG2 66.5 69.9 61.6 62.9 38.9 39.6
LinearRAG 65.2 67.2 69.9 63.7 30.9 34.9
G-Reasoner 68.2 79.1 75.679.840.644.3
ROPE 70.9 80.5 78.4 80.3 46.6 51.9
Table 1: End-to-end results on three multi-hop QA datasets
(%). Best and second-best values are bold and underlined;
ties are bold.
Baselines.We compare four groups of methods. Direct
uses GPT-4o-mini without retrieval(OpenAI 2024). Dense
RAG is the standard dense baseline(Karpukhin et al. 2020),
and IRCoT alternates retrieval with reasoning(Trivedi et al.
2023).ThestructuredbaselinesincludeE2GraphRAG(Zhao
et al. 2025) as an efficiency-oriented reference, along with
HippoRAG(Gutiérrez et al. 2024), GFM-RAG(Luo et al.
2025), HippoRAG2(Gutiérrez et al. 2025), LinearRAG
(Zhuang et al. 2026), and G-Reasoner(Luo et al. 2026). All
retrieval methods use Qwen3-Embedding-0.6B(Zhang et al.
2025); all answer generation uses GPT-4o-mini.
Metrics.Contain-Acc measures string containment, and
LLM-AccusesGPT-4o-minitojudgesemanticequivalence.
Because MuSiQue lacks native supporting-sentence labels,
themaintextusessupportingtitlesavailableacrossallthree
datasets:R@300measurestitlerecallwithin300tokens,and
CR@300requiresallsupportingtitles.Sentence-levelresults
appearinAppendixA.Wealsoreportretrievallatency,wall-
clock time, and total tokens.
Implementation Details.ROPE uses spaCy’sen_core_
web_trftosplitsentencesandextractentities,whileGPT-
4o-mini (OpenAI 2024) decomposes questions. The answer
modelreadsthetop-3groupsattemperature0.Othermethods
followpublicimplementations.Allruntimesaremeasuredon
one server. Unlisted settings are provided in the code.
End-to-End Question Answering
Overall Results.ROPE ranks first on every metric across
all three benchmarks (Table 1). Over the strongest baseline,
ROPEraisesaverageContain-Accfrom61.5%to65.3%and
LLM-Acc from 67.7% to 70.9%; over Dense RAG, gains
reach5.6/6.2Contain/LLM-AcconHotpotQA,24.3/22.0on
2Wiki,and13.0/12.0onMuSiQue.Thesizeofthegainscales
with question complexity—smallest on HotpotQA’s short
bridges, larger on MuSiQue’s long sequential chains, and
largest on 2Wiki’s parallel branches. The two sub-analyses
below trace this pattern to the mechanisms thatRelation-
Driven Throughoutsupplies at each stage.

Hotpot 2Wiki MuSiQue
Method R@300 C@300 R@300 C@300 R@300 C@300
IRCoT 86.00 75.50 84.10 64.50 61.30 32.80
E2Graph 31.45 8.30 22.33 6.80 14.33 1.40
HippoRAG 66.20 43.80 71.70 41.30 48.64 15.20
GFM-RAG 82.65 70.50 80.70 59.20 54.98 26.70
HippoRAG2 77.35 58.90 68.20 35.20 50.79 18.90
LinearRAG 17.35 4.00 20.00 8.00 11.28 1.50
G-Reasoner 86.05 75.6085.0068.3053.27 24.10
ROPE 89.60 81.40 94.15 86.90 70.43 43.70
Table2:Title-levelevidenceretrievalundera300-tokenbud-
get (%). C@300 abbreviates CR@300.
Long-Chain Questions.Compared with G-Reasoner,
ROPE gains 2.7/1.4 Contain/LLM-Acc on HotpotQA and
6.0/7.6 on MuSiQue. The larger MuSiQue gain reflects
the role of relation layers: they prevent distant-hop evi-
dence—often a weak lexical match—from being displaced
by earlier-hop matches, and shared-entity binding then car-
ries them into assembly, forming a complete chain.
Branching Relation Questions.On 2Wiki, ROPE gains
24.3Contain-AccoverDenseRAGand2.8overG-Reasoner.
Comparison questions require two branches that Dense
RAG ranks together, letting the more similar one dom-
inate the retrieved context; ROPE instead keeps branch-
specific candidates. Beyond G-Reasoner’s learned propa-
gation, ROPE forms local chains through shared entities
and joins branches through the question-level virtual rela-
tion—this post-retrieval cross-branch assembly explains its
further gain.
Retrieval under a Fixed Budget
Answer accuracy reflects both retrieval and generation. We
thereforecompareretrievalunderacommon300-tokenbud-
get.Since94.5%ofROPE’soutputsacrossthethreedatasets
already reach this length, a larger budget would let shorter
outputs stop earlier and skew the comparison toward output
length. Table 2 reports R@300 and CR@300.
Evidence Density and Chain Coverage.ROPE achieves
thebesttitle-levelR@300andCR@300onallthreedatasets
(macro 84.73/70.67), and its sentence-level SF-R/SF-CR
scores in Appendix A are also the best (74.56/54.68), show-
ing the advantage is not limited to title hits. Sentence-level
retrievalavoidsspendingthebudgetonsurroundingpassage
text, and separate relation layers keep different hops from
competing in one ranking, so evidence covers more hops
rather than concentrating on one. Sentence-level delivery
and relation-layer retrieval together preserve relations into
delivery,raisingdensityunderthesamebudget.LinearRAG
providesacontrastingcase:itsrelativelylongoutputchunks
leave room for only a few candidates within 300 tokens,
whereas ROPE fits far more.
Agreement with End-to-End Results.MuSiQue’s long
chains mean one missing bridge breaks the entire evidence
chain. IRCoT, the strongest baseline, carries relation cluesMethod Online (s/q) L-Acc Wall (s) Tokens (M)
IRCoT 4.4730 62.4 5,318 5.176
E2Graph 0.3108 33.4 22,620 6.869
HippoRAG 1.9676 55.9 7,375 12.324
GFM-RAG 0.4440 59.6 6,135 12.322
HippoRAG2 3.8712 57.5 11,123 15.249
LinearRAG 0.5170 55.32,3695.681
G-Reasoner 1.8545 67.7 13,043 12.477
ROPE 0.2623 70.92,617 4.144
Table3:Qualityandcost,equallyaveragedoverthree1,000-
question datasets. Online denotes query time and L-Acc de-
notes LLM-Acc. Lower cost is better.
from earlier reasoning into later retrieval. ROPE improves
R@300 and CR@300 by 9.13 and 10.90 over IRCoT, and
by 15.45 and 17.00 over the strongest KG-RAG baseline,
aligning with its 7.6-point LLM-Acc gain over G-Reasoner.
Despitedifferentparadigms,IRCoTandROPEbothpreserve
relation constraints throughout retrieval.
On 2Wiki, this principle governs the complete assembly
of parallel branches. ROPE exceeds G-Reasoner by 9.15 on
R@300 and 18.60 on CR@300; the larger CR@300 gain
shows that supporting evidence from different branches en-
tersthebudgettogethermoreoften,directlysupportingcross-
branch assembly. Together, MuSiQue and 2Wiki show that
relationconstraintsmustpersistthroughoutretrieval—along
sequential chains and across parallel branches.
Efficiency and Resource Cost
Table 3 reports online query time, wall-clock time, and to-
tal tokens. Wall-clock time covers offline preprocessing and
online execution. All methods use default settings.
10k
Mean wall time (s, log scale; lower is better)3040506070Macro LLM-Acc (%)
E2GraphRAGHippoRAGGFM-RAG
HippoRAG2LinearRAGG-Reasoner
ROPEIRCoT
Mean tokens
4M 10M 16M
Figure 4: Overall quality–cost trade-off, equally averaged
across three multi-hop QA benchmarks; upper-left is better.
QueryLatencyandEnd-to-EndRuntime.Relation-driven
parallelqueriesanddeterministicassemblyletROPEbypass
intermediateanswers.Itthereforehasthelowestonlinetime,
at 0.2623 seconds per question. IRCoT, in contrast, spends
4.4730 seconds per question online, because it performs in-
termediatereasoningforeveryquestion.Forthefullpipeline,

ROPEtakes2,617seconds,includingofflinesentenceindex-
ing and relation anchoring.
Quality–Cost Trade-off.Figure 4 shows the aggregate
quality–cost trade-off. ROPE has the highest macro LLM-
Acc(70.9%)andlowesttokenuse(4.144M),withwall-clock
time second only to LinearRAG.
G-Reasoner is closest to ROPE in macro accuracy. ROPE
improvesLLM-Accby3.2points,runs4.98×faster,anduses
66.8% fewer tokens. Compared with LinearRAG, it gains
15.6 LLM-Acc points and uses 27.1% fewer tokens, at a
10.4% increase in wall-clock time. Against all remaining
baselines, ROPE simultaneously achieves higher LLM-Acc,
lower wall-clock time, and lower token consumption.
Ablation Analysis
We ablate summary-anchor identity completion, question-
drivencross-branchassembly,andthefrequency-awarecon-
nection budget to isolate their corresponding stages in
Relation-Driven Throughout,keepingallothersettingsfixed.
Ablations report CR over the union of all output groups
and LLM-Acc. CR uses the success criterion defined above,
butwithoutatokencutoff,tomeasurewhetherthefulloutput
contains a complete chain.
Figure 5 visualizes the drop from the full model for each
ablation, as reported in Table 4. Every removal lowers both
metrics on all datasets.
Hotpot 2Wiki MuSiQueTitle anchor
Query assembly
Freq. budget8.3 24.8 4.7
8.2 22.8 3.7
17.2 51.4 16.7(a) CR
Hotpot 2Wiki MuSiQue7.1 16.9 5.9
3.5 18.5 4.3
6.3 33.8 10.6(b) LLM-Acc
Figure 5: Performance loss from each ablation (CR/LLM-
Acc points; darker colors show larger drops).
TitleAnchor.Removingsummaryanchorslowersaverage
CR by 12.60 points and LLM-Acc by 9.97 points. The de-
cline in both metrics shows that preserving relation seman-
tics alone is insufficient: when pronouns or omitted subjects
hide arguments, retrieved instances cannot bind across sen-
tences. Corpus-side relation organization must therefore re-
cover bindable arguments, not just preserve relations.
Query Assembly.Removing question-driven assembly
lowers CR and LLM-Acc by 22.80 and 18.50 points on
2Wiki, where comparison questions are common. Without
query-levelanchors,locallyconnectedbranchevidenceoften
remainsinseparategroups.Questionrelationsmusttherefore
guide post-retrieval cross-branch assembly, not only query
generation. Appendix B further confirms the importance of
relation-guided retrieval and assembly for complete-chain
recovery.Setting Hotpot 2Wiki MuSiQue
Full86.80/80.50 93.50/80.30 56.20/51.90
w/o Title Anchor 78.50/73.40 68.70/63.40 51.50/46.00
w/o Query Assembly 78.60/77.00 70.70/61.80 52.50/47.60
w/o Frequency Budget 69.60/74.20 42.10/46.50 39.50/41.30
Table 4: Atomic ablations (%; CR/LLM-Acc).
Frequency Budget.Removing the frequency-aware bud-
get expands the P95 pre-compression group size from 103
to1,044.AverageCRandLLM-Accfallby28.43and16.90
points, and 2Wiki CR falls by 51.40 points. Frequent enti-
ties pull unrelated relation instances into the same group.
Subsequent top-kcompression can then remove bridge ev-
idence. The frequency-aware budget limits these incorrect
merges and protects complete chains. All three ablations re-
ducecomplete-chainrecall.Eachremovesalocusofrelation
persistence—corpus, question, or assembly—and the com-
binedevidencevalidatesRelation-DrivenThroughoutasthe
source of the gains.
Cross-Axis Synthesis
Acrossallthreeaxes—answerquality,fixed-budgetretrieval,
andsystemcost—everygaintracestooneproperty:relations
persisting throughout retrieval. The joint evidence validates
Relation-Driven Throughoutasapipeline-leveldesignprin-
ciple, not merely a mechanism inside ROPE.
Future Work and Limitations
ROPE has two limitations. First, its retrieval procedure tar-
gets multi-hop relation instances, and we evaluate it only
on multi-hop QA. Future work will add a lightweight path
for single-hop questions and choose the retrieval procedure
basedonquestionstructure.Second,broadrelationsandfre-
quententities canstill producelarge evidencegroups.Com-
pressionmaythenremovebridgeevidence.Futureworkwill
combine entity and relation signals when limiting connec-
tions and preserve chain structure during compression.
Conclusion
We introducedRelation-Driven Throughoutand imple-
mented it as ROPE. ROPE preserves and anchors corpus
relations, retrieves relation instances in parallel, then as-
sembles them under dependency and selectivity constraints.
Across three benchmarks, it improves answer quality, evi-
dence density, and complete-chain coverage at low latency
andtokencost.Ablationsshowthatrelationanchoring,cross-
branchassembly,andselectiveconnectioneachprotectchain
integrity. By maintaining relational structure throughout re-
trieval,ROPEspendsthelimitedcontextbudgetoncompact
evidence that supports multi-hop reasoning.
Generative AI Use Statement
GenerativeAItoolswereusedforlanguagepolishingandthe
preparation of conceptual illustrations.

Acknowledgments
We thank the anonymous reviewers for their valuable
and constructive comments. This work was supported by
the National Natural Science Foundation of China (Grant
No. 62227809) and the Fundamental and Interdisciplinary
Disciplines Breakthrough Plan of the Ministry of Education
of China (Grant No. JYB2025XDXM108).
References
Angeli, G.; Johnson Premkumar, M. J.; and Manning, C. D.
2015. LeveragingLinguisticStructureforOpenDomainIn-
formation Extraction. InProceedings of the 53rd Annual
Meeting of the Association for Computational Linguistics
and the 7th International Joint Conference on Natural Lan-
guage Processing, 344–354.
Bhardwaj, S.; Aggarwal, S.; and Mausam. 2019. CaRB: A
CrowdsourcedBenchmarkforOpenIE.InProceedings of the
2019 Conference on Empirical Methods in Natural Language
Processing and the 9th International Joint Conference on
Natural Language Processing, 6262–6267.
Chen, T.; Wang, H.; Chen, S.; Yu, W.; Ma, K.; Zhao, X.;
Zhang, H.; and Yu, D. 2024. Dense X Retrieval: What Re-
trieval Granularity Should We Use? InProceedings of the
2024 Conference on Empirical Methods in Natural Language
Processing, 15159–15177.
Edge,D.;Trinh,H.;Cheng,N.;Bradley,J.;Chao,A.;Mody,
A.;Truitt, S.;Metropolitansky, D.;Ness,R. O.;andLarson,
J. 2024. From Local to Global: A Graph RAG Approach to
Query-Focused Summarization. ArXiv:2404.16130.
Gashteovski, K.; Yu, M.; Kotnis, B.; Lawrence, C.; Niepert,
M.;andGlavaš,G.2022. BenchIE:AFrameworkforMulti-
FacetedFact-BasedOpenInformationExtractionEvaluation.
InProceedings of the 60th Annual Meeting of the Associa-
tion for Computational Linguistics (Volume 1: Long Papers),
4472–4490.
Gutiérrez, B. J.; Shu, Y.; Gu, Y.; Yasunaga, M.; and Su, Y.
2024. HippoRAG: Neurobiologically Inspired Long-Term
MemoryforLargeLanguageModels. InAdvances in Neural
Information Processing Systems, volume 37, 59532–59569.
Gutiérrez, B. J.; Shu, Y.; Qi, W.; Zhou, S.; and Su, Y. 2025.
FromRAGtoMemory:Non-ParametricContinualLearning
for Large Language Models. InProceedings of the 42nd In-
ternational Conference on Machine Learning,volume267of
Proceedings of Machine Learning Research, 21497–21515.
He,X.;Tian,Y.;Sun,Y.;Chawla,N.V.;Laurent,T.;LeCun,
Y.; Bresson, X.; and Hooi, B. 2024. G-Retriever: Retrieval-
AugmentedGenerationforTextualGraphUnderstandingand
Question Answering. InAdvances in Neural Information
Processing Systems, volume 37, 132876–132907.
Ho, X.; Duong Nguyen, A.-K.; Sugawara, S.; and Aizawa,
A. 2020. Constructing a Multi-hop QA Dataset for Com-
prehensive Evaluation of Reasoning Steps. InProceedings
of the 28th International Conference on Computational Lin-
guistics, 6609–6625.
Honnibal, M.; Montani, I.; Van Landeghem, S.; and Boyd,
A. 2020. spaCy: Industrial-strength Natural Language Pro-
cessing in Python.Jiang, H.; Wu, Q.; Lin, C.-Y.; Yang, Y.; and Qiu, L. 2023.
LLMLingua: Compressing Prompts for Accelerated Infer-
enceofLargeLanguageModels. InProceedings of the 2023
Conference on Empirical Methods in Natural Language Pro-
cessing, 13358–13376.
Jiang, H.; Wu, Q.; Luo, X.; Li, D.; Lin, C.-Y.; Yang, Y.; and
Qiu,L.2024.LongLLMLingua:AcceleratingandEnhancing
LLMs in Long Context Scenarios via Prompt Compression.
InProceedings of the 62nd Annual Meeting of the Associa-
tion for Computational Linguistics (Volume 1: Long Papers),
1658–1677.
Karpukhin,V.;Oğuz,B.;Min,S.;Lewis,P.;Wu,L.;Edunov,
S.; Chen, D.; and Yih, W.-t. 2020. Dense Passage Retrieval
for Open-Domain Question Answering. InProceedings of
the 2020 Conference on Empirical Methods in Natural Lan-
guage Processing, 6769–6781.
Khattab,O.;Potts,C.;andZaharia,M.A.2021. Baleen:Ro-
bustMulti-HopReasoningatScaleviaCondensedRetrieval.
InAdvances in Neural Information Processing Systems,vol-
ume 34, 27670–27682.
Lewis, P.; Perez, E.; Piktus, A.; Petroni, F.; Karpukhin, V.;
Goyal,N.;Küttler,H.;Lewis,M.;Yih,W.-t.;Rocktäschel,T.;
Riedel, S.; and Kiela, D. 2020. Retrieval-Augmented Gen-
erationforKnowledge-IntensiveNLPTasks. InAdvances in
Neural Information Processing Systems, volume 33, 9459–
9474.
Liu,N.F.;Lin,K.;Hewitt,J.;Paranjape,A.;Bevilacqua,M.;
Petroni, F.; and Liang, P. 2024. Lost in the Middle: How
Language Models Use Long Contexts.Transactions of the
Association for Computational Linguistics, 12: 157–173.
Luo,L.;Zhao,Z.;Haffari,R.;Phung,D.;Gong,C.;andPan,
S.2025. GFM-RAG:GraphFoundationModelforRetrieval
Augmented Generation. InAdvances in Neural Information
Processing Systems, volume 38, 36371–36405.
Luo,L.;Zhao,Z.;Liu,J.;Qiu,Z.;Dong,J.;Panev,S.;Gong,
C.;Vu,T.-T.;Haffari,G.;Phung,D.;Liew,A.W.-C.;andPan,
S. 2026. G-reasoner: Foundation Models for Unified Rea-
soning over Graph-structured Knowledge. InInternational
Conference on Learning Representations.
Mavromatis, C.; and Karypis, G. 2025. GNN-RAG: Graph
Neural Retrieval for Efficient Large Language Model Rea-
soningonKnowledgeGraphs. InFindings of the Association
for Computational Linguistics: ACL 2025, 16682–16699.
OpenAI. 2024. GPT-4o mini: Advancing Cost-Efficient In-
telligence.
Qi,P.;Lin,X.;Mehr,L.;Wang,Z.;andManning,C.D.2019.
Answering Complex Open-domain Questions Through Iter-
ativeQueryGeneration. InProceedings of the 2019 Confer-
ence on Empirical Methods in Natural Language Processing
and the 9th International Joint Conference on Natural Lan-
guage Processing, 2590–2602.
Sarthi, P.; Abdullah, S.; Tuli, A.; Khanna, S.; Goldie, A.;
andManning,C.D.2024. RAPTOR:RecursiveAbstractive
Processing for Tree-Organized Retrieval. InInternational
Conference on Learning Representations.

Shao, Z.; Gong, Y.; Shen, Y.; Huang, M.; Duan, N.; and
Chen,W.2023. EnhancingRetrieval-AugmentedLargeLan-
guage Models with Iterative Retrieval-Generation Synergy.
InFindings of the Association for Computational Linguis-
tics: EMNLP 2023, 9248–9274.
Trivedi, H.; Balasubramanian, N.; Khot, T.; and Sabharwal,
A. 2022. MuSiQue: Multihop Questions via Single-hop
Question Composition.Transactions of the Association for
Computational Linguistics, 10: 539–554.
Trivedi, H.; Balasubramanian, N.; Khot, T.; and Sabharwal,
A.2023. InterleavingRetrievalwithChain-of-ThoughtRea-
soning for Knowledge-Intensive Multi-Step Questions. In
Proceedings of the 61st Annual Meeting of the Association
for Computational Linguistics, 10014–10037.
Wu,L.;Petroni,F.;Josifoski,M.;Riedel,S.;andZettlemoyer,
L. 2020. Scalable Zero-shot Entity Linking with Dense En-
tity Retrieval. InProceedings of the 2020 Conference on
Empirical Methods in Natural Language Processing, 6397–
6407.
Xiong,W.;Li,X.L.;Iyer,S.;Du,J.;Lewis,P.;Wang,W.Y.;
Mehdad, Y.; Yih, W.-t.; Riedel, S.; Kiela, D.; and Oğuz, B.
2021. Answering Complex Open-Domain Questions with
Multi-Hop Dense Retrieval. InInternational Conference on
Learning Representations.
Xu, F.; Shi, W.; and Choi, E. 2024. RECOMP: Improv-
ing Retrieval-Augmented LMs with Context Compression
and Selective Augmentation. InInternational Conference
on Learning Representations.
Yang,Z.;Qi,P.;Zhang,S.;Bengio,Y.;Cohen,W.;Salakhut-
dinov, R.; and Manning, C. D. 2018. HotpotQA: A Dataset
forDiverse,ExplainableMulti-hopQuestionAnswering. In
Proceedings of the 2018 Conference on Empirical Methods
in Natural Language Processing, 2369–2380.
Yoran,O.;Wolfson,T.;Ram,O.;andBerant,J.2024.Making
Retrieval-AugmentedLanguageModelsRobusttoIrrelevant
Context. InInternational Conference on Learning Represen-
tations.
Yu, Y.; Ping, W.; Liu, Z.; Wang, B.; You, J.; Zhang, C.;
Shoeybi, M.; and Catanzaro, B. 2024. RankRAG: Unify-
ing Context Ranking with Retrieval-Augmented Generation
in LLMs. InAdvances in Neural Information Processing
Systems, volume 37, 121156–121184.
Zhang, Y.; Li, M.; Long, D.; Zhang, X.; Lin, H.; Yang, B.;
Xie, P.; Yang, A.; Liu, D.; Lin, J.; Huang, F.; and Zhou, J.
2025. Qwen3 Embedding: Advancing Text Embedding and
RerankingThroughFoundationModels.ArXiv:2506.05176.
Zhao, Y.; Zhu, J.; Guo, Y.; He, K.; and Li, X. 2025.
E2GraphRAG:StreamliningGraph-basedRAGforHighEf-
ficiency and Effectiveness. ArXiv:2505.24226.
Zhou, D.; Schärli, N.; Hou, L.; Wei, J.; Scales, N.; Wang,
X.; Schuurmans, D.; Cui, C.; Bousquet, O.; Le, Q. V.; and
Chi, E. H. 2023. Least-to-Most Prompting Enables Com-
plexReasoninginLargeLanguageModels. InInternational
Conference on Learning Representations.
Zhu, X.; Xie, Y.; Liu, Y.; Li, Y.; and Hu, W. 2025. Knowl-
edge Graph-Guided Retrieval Augmented Generation. InProceedings of the 2025 Conference of the Nations of the
Americas Chapter of the Association for Computational Lin-
guistics: Human Language Technologies (Volume 1: Long
Papers), 8912–8924.
Zhuang, L.; Chen, S.; Xiao, Y.; Zhou, H.; Zhang, Y.; Chen,
H.; Zhang, Q.; and Huang, X. 2026. LinearRAG: Linear
GraphRetrievalAugmentedGenerationonLarge-scaleCor-
pora. InInternational Conference on Learning Representa-
tions.

Appendix
A Sentence-Level Evidence Recall
Under the 300-token evidence-body budget, SF-R averages recall over gold supporting sentences, while SF-CR requires all
suchsentences.Thisfixed-budgetanalysisusesROPE’sthree-groupinput,matchingthemain-paperevaluation.HotpotQAand
2Wiki use native labels. For MuSiQue, GPT-4o-mini selects a minimal supporting set from gold paragraphs without seeing
retrieval outputs. A total of 989 of 1,000 questions pass validation. The submitted code package includes the annotation labels
and complete ROPE workflow.
Hotpot 2Wiki MuSiQue Macro
Method SF-R SF-C SF-R SF-C SF-R SF-C SF-R SF-C
IRCoT82.25 65.3079.39 56.20 53.44 30.23 71.69 50.58
E2Graph 30.31 7.60 21.30 6.40 9.86 1.72 20.49 5.24
HippoRAG 63.37 38.70 68.66 37.00 37.49 11.02 56.51 28.91
GFM-RAG 77.78 60.93 75.87 53.00 43.25 20.42 65.63 44.78
HippoRAG2 74.11 52.60 65.42 31.10 42.33 16.89 60.62 33.53
LinearRAG 13.57 1.90 14.20 3.60 8.46 1.52 12.08 2.34
G-Reasoner 81.27 65.20 79.78 59.80 43.95 20.53 68.33 48.51
ROPE81.72 63.8084.86 68.80 57.09 31.45 74.56 54.68
Table 5: Sentence-level SF-R/SF-CR at 300 tokens (%).
ROPE leads macro SF-R/SF-CR by 2.87/4.10 points over IRCoT and is best on both metrics for 2Wiki and MuSiQue.
IRCoT remains slightly ahead on HotpotQA, whose chains are typically shorter. More importantly, the best macro SF-CR
shows that ROPE places every sentence needed for a complete chain within the same limited budget more often. Relations
guidesentence-levelpreservation,layereddiscovery,anddependency-awareassembly,turninglocalsentencehitsintocomplete
evidence chains.
B Assembly in Relation-Driven Retrieval
Wechosetop-15andtop-40tocloselymatchFullROPE’saveragenumberofuniqueretrievedtitles,controllingoutputquantity
inbothcomparisons.Flat-15flattensidenticallayercandidates.Direct-40runsoneglobalretrievaloverthesamesentenceindex
and encoder. Table 6 reports title R/CR for 1,000 questions per dataset.
Data Full Flat-15 Direct-40
Hotpot93.00/86.8086.05/72.40 90.90/82.20
2Wiki97.23/93.5071.65/41.40 76.08/50.00
MuSiQue78.71/56.2070.02/38.10 73.83/44.20
Macro89.64/78.8375.91/50.63 80.27/58.80
Table 6: Title R/CR for the assembly controls (%). Macro values are computed before dataset-level rounding.
AgainstFlat-15,FullROPEimprovesmacroR/CRby13.73/28.20points,withgapsof25.58/52.10pointson2Wiki.Because
they use identical per-layer candidates, the difference isolates assembly: inter-layer round-robin merely alternates local hits
from different relation layers, and its ranking scores reflect only candidate-to-relation similarity, without entity signals. Only
dependencyconstraintsandentitybindingconnecttheseotherwiseindependenthitsintoevidencechainsthatsatisfythequestion
structure.BecauseCRmeasurescomplete-chaincoverageandimprovessubstantiallymorethanR,thisresultfurthershowsthat
assembly does not simply format retrieved items. It uses entity constraints to connect dispersed local relation instances into
complete evidence chains.
Against Direct-40, Full ROPE improves macro R/CR by 9.37/20.03 points, and by 21.15/43.50 points on 2Wiki. Direct
retrievalcomescloseonHotpotQA’sshorterchainsbutoftenmissescompleteparallelbranches.Flat-15eventrailsDirect-40on
average. Decomposition and layered retrieval alone are therefore insufficient: relations must organize both candidate discovery
and connection throughout retrieval.
Although the preceding controls approximately match output scale by title count, the retained sentence lengths and total
evidence-body sizes still differ across methods. R/CR over the complete outputs therefore cannot rule out the effect of total
evidence volume. To test the assembly gain under a matched evidence-body token budget, we apply the same entity-bridge
packingtoeverymethodandthenimposeacommonbudgetonthepackedsentencestream.Direct-40isfirstrestrictedtothetop
40sentencesinitsglobalretrievalranking.Table7thusevaluatesevidencedeliveryundermatchedtokenbudgetsandcommon
serialization and truncation rules, rather than differences inherited from saved sentence orders.

Dataset Setting R/CR@100 R/CR@300
HotpotQAFull 76.60/59.00 89.60/81.40
Flat-15 72.05/48.60 83.90/68.90
Direct-40 74.25/52.70 87.35/75.90
2WikiFull 76.15/49.70 94.15/86.90
Flat-15 64.78/30.10 70.73/39.70
Direct-40 66.85/34.00 73.95/45.90
MuSiQueFull 56.15/24.30 70.43/43.70
Flat-15 50.62/14.20 62.94/28.30
Direct-40 51.67/16.40 65.45/32.70
Table 7: Fixed-budget title R/CR (%) under a common entity-bridge packing policy.
Full leads both controls at both budgets on every dataset, and all paired 95% bootstrap intervals for the Full-minus-control
differences exclude zero. At 300 tokens, Full exceeds Flat-15 by 5.70/12.50 R/CR points on HotpotQA, 23.42/47.20 on 2Wiki,
and 7.49/15.40 on MuSiQue. The corresponding gains over Direct-40 are 2.25/5.50, 20.20/41.00, and 4.98/11.00 points. Full
ROPEremainsconsistentlyaheadundercommonpackingandmatchedtokenbudgets,showingthatthegaindoesnotarisefrom
longer outputs or saved sentence order. Dependency constraints and entity binding instead increase the density of supporting
evidenceintheoutput,allowingthesametokenbudgettocontainmoremutuallyconnectedsupportingtitles.Forbothcontrols,
theCRgainexceedstheRgainoneverydataset,furtherindicatingthatstructuredassemblyprimarilyincreasestheprobability
that a complete evidence chain is retained within the same budget rather than merely adding isolated supporting titles.
C Title-Level Evidence Recall across Context Budgets
Metrics and Fixed-Budget Results
LetG ibe the set of unique supporting titles for questioni, and let ˆ︁Gi(T)be the titles recalled within an evidence-body budget
ofTtokens. For each dataset ofN= 1,000questions, we report
R@T=100
NN∑︂
i=1|Gi∩ˆ︁Gi(T)|
|Gi|,CR@T=100
NN∑︂
i=11[Gi⊆ˆ︁Gi(T)].(12)
Thus, R measures average supporting-title coverage, whereas CR requires every unique supporting title for a question to be
recalled. The gap between the two distinguishes isolated title hits from complete-chain delivery: a method can attain high R
while still omitting one branch or hop on many questions. Evidence bodies are tokenized withtiktoken:o200k_base.
Titlesandgrouplabelsdonotconsumethebudget.Atitleiscountedwhenitsevidenceunitstartsbeforethecutoff.Ifamethod
produces fewer thanTtokens, its complete available output is used.
(a)Macro R
0255075100
100 200 300 50087.1%(b)Macro CR
0255075100
100 200 300 50074.7%Recall (%)
Evidence-body budget (tokens)
ROPE G-Reasoner IRCoT GFM-RAG
HippoRAG2 HippoRAG E2GraphRAG LinearRAG
Figure 6: Macro title-level R and CR across the three datasets as the evidence-body budget varies. ROPE leads at every cutoff,
showing that the relative conclusion is stable across evidence budgets.

Method Evidence-body budgetT(tokens)
100 200 300 500
HotpotQA
IRCoT 66.20 / 39.00 81.70 / 67.50 86.00 / 75.50 88.95 / 80.70
E2GraphRAG 24.05 / 2.80 28.65 / 6.70 31.45 / 8.30 37.05 / 12.20
HippoRAG 50.25 / 19.10 60.35 / 34.90 66.20 / 43.80 71.65 / 51.90
GFM-RAG 54.75 / 26.20 75.35 / 58.70 82.65 / 70.50 88.00 / 79.00
HippoRAG2 55.55 / 25.40 70.85 / 48.90 77.35 / 58.90 83.50 / 69.10
LinearRAG 4.40 / 0.20 10.45 / 1.00 17.35 / 4.00 31.85 / 11.60
G-Reasoner 61.05 / 33.50 78.55 / 63.40 86.05 / 75.60 91.60 / 85.10
ROPE 76.60 / 59.00 86.95 / 76.60 89.60 / 81.4091.50 / 84.50
2WikiMultihopQA
IRCoT 64.18 / 32.30 77.50 / 52.30 84.10 / 64.50 90.08 / 76.70
E2GraphRAG 18.20 / 3.60 20.80 / 5.60 22.33 / 6.80 24.98 / 9.40
HippoRAG 56.93 / 20.30 66.83 / 33.10 71.70 / 41.30 77.95 / 53.10
GFM-RAG 55.95 / 18.40 73.03 / 45.30 80.70 / 59.20 88.75 / 75.00
HippoRAG2 55.10 / 16.80 64.48 / 29.50 68.20 / 35.20 72.68 / 42.50
LinearRAG 5.23 / 0.50 12.28 / 2.90 20.00 / 8.00 36.45 / 18.90
G-Reasoner 62.75 / 29.80 77.78 / 53.10 85.00 / 68.30 92.58 / 84.00
ROPE 76.15 / 49.70 90.73 / 78.20 94.15 / 86.90 96.38 / 91.80
MuSiQue
IRCoT 46.06 / 15.50 55.86 / 27.10 61.30 / 32.80 66.84 / 39.10
E2GraphRAG 10.88 / 0.90 13.23 / 1.40 14.33 / 1.40 15.98 / 1.80
HippoRAG 40.00 / 6.30 45.93 / 12.40 48.64 / 15.20 52.01 / 18.10
GFM-RAG 38.30 / 9.00 49.81 / 21.30 54.98 / 26.70 60.45 / 32.30
HippoRAG2 37.76 / 7.80 45.65 / 14.20 50.79 / 18.90 57.51 / 25.30
LinearRAG 2.78 / 0.30 6.93 / 0.70 11.28 / 1.50 17.57 / 3.30
G-Reasoner 38.45 / 11.10 48.34 / 20.60 53.27 / 24.10 60.48 / 31.60
ROPE 56.15 / 24.30 66.00 / 37.50 70.43 / 43.70 73.34 / 47.70
Table8:Fixed-budgettitle-levelrecall(%).EachcellreportsR@T/CR@T.Boldandunderlinemarkthebestandsecond-best
results within each dataset and budget. All methods use the same tokenizer, evidence-body scope, and cutoff policy.
Figure 6 shows the macro trends from 100 to 500 tokens, and Table 8 reports the results by dataset. ROPE achieves the
highest macro-average R and CR at all four budgets. At 100 tokens, ROPE exceeds the strongest baseline by 10.82 R points
and 15.40 CR points. Because the baselines organize retrieval results at article granularity, some supporting evidence appears
later in their output sequences. As the budget increases, this evidence is progressively included in the evaluated span, and the
marginnarrows.Thistrendreflectstheroleofsentence-levelrelationretrievalandcontrolledassemblyinROPE:sentence-level
retrieval avoids surrounding article text, and separate relation layers prevent evidence for different hops from competing in a
single ranking. Dependency constraints, entity binding, and selectivity control then organize scattered local hits into compact
evidence groups with minimal noise. Consequently, ROPE maintains greater complete-chain coverage and a higher density
of supporting evidence across budgets, showing that relation-driven retrieval and structured assembly remain effective across
cutoff positions.
Budget Availability
Todistinguishoutput-lengthavailabilityfromcompleterecall,weuseCov.@TforthefractionofquestionswhoseactualROPE
evidence body contains at leastTtokens. When the QA input ends before the nominal budget, evaluation consumes the entire
available QA input. Read jointly with R and CR,Cov.@Tseparates stopping length from the concentration of supporting
evidence.
Dataset Cov.@100 Cov.@200 Cov.@300 Cov.@500
HotpotQA 99.9 99.1 97.7 92.3
2WikiMultihopQA 99.7 95.3 87.6 69.7
MuSiQue 100.0 99.4 98.1 91.2
Table 9: ROPE output-budget availability (%): the fraction of questions whose evidence body reaches each token budget.
Acrossthethreedatasets,94.5%ofROPEoutputsexceed300tokens,sothe300-tokenevaluationimposesaneffectivebudget
onnearlyallquestions.ROPEproducesitsshortestoutputson2Wiki,yetstillreaches96.38Rand91.80CRat500tokens.This
shows that shorter outputs can retain high recall when evidence density is high. ROPE organizes related evidence into a small

numberofgroupsanddeliversindividualsentencesratherthanfullpassages,allowingthesamecontextbudgettocontainmore
supporting evidence.
D Complete-Chain Consolidation within Evidence Groups
The top-3 retrieval output shows whether ROPE assembles a complete title chain inside one evidence group or only across
multiple groups. Top-1 group CR evaluates the first group alone. Any-single-group CR allows the complete chain to occur in
any one group. Output-union CR evaluates the union of these three groups. For union-complete questions, Table 10 further
reports the minimum number of groups needed to cover all supporting titles.
Dataset Top-1 group CR Any single-group CR Output-union CR Minimum groups: 1/2/3
HotpotQA 82.90 84.40 86.80 97.24/2.76/0.00
2Wiki 92.90 92.90 93.50 99.36/0.64/0.00
MuSiQue 48.80 51.40 56.20 91.46/8.54/0.00
Table10:Complete-chainconsolidationwithinevidencegroups(%).Thefinalcolumnisconditionedonoutput-union-complete
questions.
By dataset, among questions whose output union contains a complete chain, 97.24% on HotpotQA, 99.36% on 2Wiki, and
91.46% on MuSiQue require only one evidence group to cover all supporting titles. Accordingly, adding the other groups
beyondthebestsinglegroupraisesCRbyonly2.40,0.60,and4.80points,respectively.Thesomewhatlargermarginalgainon
MuSiQueisconsistentwithitslongerevidencechainsoccasionallyspanningtwolocalassemblies.Nounion-completequestion
in any dataset requires three groups. Overall, in the vast majority of successful retrievals, ROPE consolidates the complete
evidence chain into one structurally coherent group rather than relying on the union of multiple groups for complete coverage.
The remaining groups provide only limited supplementary coverage.
E End-to-End Execution
Algorithm1summarizesthecompleteexecutionorder.Corpusorganizationisperformedonceoffline.Theremainingstepsrun
for each question.
Algorithm 1ROPE end-to-end retrieval and answering
Require:CorpusD, questionq, encoderh, frozen budgets and thresholds
Ensure:Ranked evidence groupsG 1:3and answera
Offline corpus organization
1:for allpassages(t p, dp)∈ Ddo
2: Splitd pinto sentences and extract normalized sentence/title entities.
3: Add valid title anchors and accepted contextual aliases to each sentence interfaceE(s).
4: Encode the title–sentence text and store its sentence record.
5:end for
6: Build the implicit relation indexRand entity frequenciesf(e).
Online retrieval and answering
7: ObtainQ(q) ={(q k,Dep(k), y k)}K
k=1in one decomposition call.
8: Apply spaCy NER and name normalization to mentions inqand match unique title aliases inqand allq kto form ˆ︁Eq.
9:for allrelation queriesq kin parallel do
10: For aggregation, setN k= 0. Otherwise, chooseN smallorN largeby placeholder presence.
11: Retrieve the independent relation layerS k= TopNk(h(q k)⊤h(s)).
12: Apply unique-identity passage completion to each nonemptyS k.
13:end for
14: Initialize local components from the retrieved relation layers.
15:for alllayerskin dependency orderdo
16: Bind candidates only to dependency layers through shared entities underB(e)and fan-out limits.
17: Merge accepted bindings into local evidence groups.
18:end for
19: Join compatible branches through ˆ︁Eqand rank the resulting groups.
20: Compress any oversized group by retaining the top sentences from each relation layer.
21: Select and formatG 1:3as[Group i]evidence blocks.
22:a←AnswerLLM(G 1:3, Q(q), q). Parse the text afterAnswer:.
23:returnG 1:3, a

F Additional Ablations and Frequency-Budget Sensitivity
Allanalysesinthissectionusethefrozenfinalretrievalbuilderandthesame1,000questionsperdataset.Recallisquestion-macro
supporting-title Recall, and intervals come from 5,000 paired bootstrap samples over questions.
Additional Single-Mechanism Ablations: Recall and Assembly Controls
Table 11 focuses on four auxiliary controls that directly instantiate the retrieval and assembly operations described in the main
paper. Each row disables one mechanism in Full and reruns retrieval. Effects are Full minus Off, so a positive value indicates
that the mechanism improves Recall.
Dataset Mechanism disabled Recall Full/Off Effect [95% CI]
HotpotQA Placeholder-aware retrieval budget 93.00 / 92.35 0.65 [0.30, 1.05]
Entity-to-title bridge 93.00 / 92.25 0.75 [0.40, 1.15]
Intra-layer suppression 93.00 / 83.20 9.80 [8.45, 11.10]
Anchor-aware group priority 93.00 / 92.15 0.85 [0.40, 1.35]
2WikiMultihopQA Placeholder-aware retrieval budget 97.23 / 96.05 1.18 [0.75, 1.65]
Entity-to-title bridge 97.23 / 95.50 1.73 [1.23, 2.25]
Intra-layer suppression 97.23 / 70.60 26.63 [25.08, 28.13]
Anchor-aware group priority 97.23 / 96.88 0.35 [0.05, 0.75]
MuSiQue Placeholder-aware retrieval budget 78.71 / 77.88 0.83 [0.36, 1.33]
Entity-to-title bridge 78.71 / 77.39 1.32 [0.88, 1.79]
Intra-layer suppression 78.71 / 66.89 11.82 [10.33, 13.38]
Anchor-aware group priority 78.71 / 77.56 1.15 [0.73, 1.62]
Table 11: Additional single-mechanism retrieval ablations. Recall and effects are percentages and percentage points.
Recall allocation and repair.The placeholder-aware retrieval budget improves Recall by 0.65–1.18 points across the three
datasets, supporting the allocation used in parallel relation recall. A query with bound entities contains both an explicit entity
anchorandrelationsemantics,soanarrowcandidaterangeissufficienttolocatetheanswer-bearingsentenceprecisely.Increasing
its budget mainly introduces candidates unrelated to the current relation step. A query with an unresolved placeholder lacks
such an entity anchor and therefore receives broader coverage to recover the answer-bearing sentence, expose the entity to be
bound, and support subsequent dependency-aware assembly. The entity-to-title bridge adds 0.75–1.73 Recall points, repairing
specific local recall gaps in a manner consistent with the main paper’s entity-guided passage completion step.
Relation-constrained assembly.Intra-layer suppression has the largest effect among these controls: removing it reduces
Recall by 9.80, 26.63, and 11.82 points on HotpotQA, 2Wiki, and MuSiQue, respectively. Sentences within one relation layer
are alternative candidates for the same step, rather than successive steps in a chain. Keeping them separate preserves valid
cross-layerbindingwithouttreatingcompetingsame-stepcandidatesasdependencies.Anchor-awaregroupprioritycontributes
a further 0.35–1.15 Recall points, consistent with its role in determining which connected groups receive output priority.
Together, these ablations validate the continuous role of relation structure from candidate discovery to evidence assembly.
Relation-aware budgets and entity-guided local completion protect recall coverage. Membership in the same relation layer
marks candidates as alternatives for one question step, while cross-layer dependencies specify which candidates may bind
throughentitiesasadjacentsteps.Thelargestlossafterdisablingintra-layersuppressionisespeciallydiagnostic:oncesame-step
alternatives are no longer distinguished from cross-layer dependencies, locally relevant sentences are incorrectly merged into
evidencechains.Relationlayersarethereforenotmerelycontainersforparallelretrievalbuttypedconstraintsthatcarryrelation
rolesfromrecallintoassembly.Thegaincomesfromconnectionsgovernedbythequestion’srelationstructure,ratherthanfrom
increasing candidate count or allowing unconstrained graph connectivity.
Frequency-Budget Sweep
We further analyze connection-suppression strength on 2WikiMultihopQA by sweepingB∈ {1,2,3,4,6,12}and including a
fullydisabledendpoint.Bsetsboththebaseandupperboundinthebudgetformula.Thelowerboundremains1,andallretrieval,
grouping,andcompressionsettingsremainfixed.Table12givesthecompletevalues,andFigure7showsthecoverage–growth
trade-off.

Budget Recall∆95% paired CI P95 Size
B= 196.73−0.50[−0.85,−0.18] 86
B= 296.90−0.33[−0.60,−0.10] 89
B= 3(unified) 97.230.00 [0.00, 0.00]103
B= 497.13−0.10[−0.30, 0.10] 110
B= 697.08−0.15[−0.45, 0.15] 130
B= 1296.55−0.68[−1.13,−0.25] 207
Off 81.15−16.08[−17.48,−14.65] 1,044
Table12:Frequency-budgetsensitivityon2WikiMultihopQA.Recalland∆arepercentagesandpercentagepoints,respectively.
Paired CIs compare each setting withB= 3. P95 is the 95th percentile of the per-question maximum candidate-group size
before final compression. Bold marks the default setting.
(a)Supporting-title recall
708090Recall (%)
B=1 B=2 B=3 B=4 B=6 B=12 Off96.73 96.90 97.23 97.13 97.08 96.55
81.15(b)Pre-compression growth
1003001,000P95 group size
B=1 B=2 B=3 B=4 B=6 B=12 Off86 89103 1101302071,044
Entity merge budget
Figure 7: Frequency-budget sensitivity and the coverage–growth trade-off on 2WikiMultihopQA. (a) Supporting-title Recall
under each budget. (b) P95 maximum evidence-group size before final compression, with a logarithmic vertical axis.
Recall is maximized at an intermediate connection budget rather than increasing with group size. AtB= 1andB= 2, the
budget rejects some valid bindings through shared entities. Increasing it toB= 3raises Recall to 97.23. Further relaxation
admitsmoreconnections throughfrequententities:P95 increasesfrom103atB= 3to 207atB= 12,whileRecalldecreases
to96.55.DisablingthebudgetincreasesP95to1,044andreducesRecallto81.15.ThepairedintervalsplaceB= 4andB= 6
onthesamelocalplateauasthedefault,whereasB= 1,B= 2,B= 12,andOffarelower.Theseresultsestablishtheintended
selectivity trade-off: an overly restrictive budget breaks valid chains, whereas an overly permissive budget merges competing
relation instances and causes useful evidence to be lost during later compression.
G Case Study: Cross-Layer Relation Connection
Table 13 uses a three-hop MuSiQue question to compare how ROPE, IRCoT, and G-Reasoner retrieve and organize the same
cross-document evidence chain.
Question What treaty ceded territory to the US extending west to the body of water by the city where Write This Down
was formed?
Ground Truth Treaty of Paris
Supporting Chain Write This Downformed in− − − − →Minneapolis, Minneapolislocated by− − − − − →Mississippi River, and Treaty of Paris
ceded territory west to− − − − − − − − − − →Mississippi River.
ROPE 1. Retrieve three evidence layers in parallel.The three relation layers retrieve “Write This Down ... from
Minneapolis,” “The city ... [includes] the Mississippi River,” and “Treaty of Paris ... ceded the lands ... to the
Mississippi River” at ranks 1, 43, and 1.
2. Build a chain through shared entities.The first two sentences intersect on {Minneapolis}, and the latter
two intersect on {Mississippi River}. Grouping therefore connects the three relation instances into Write This
Down↔Minneapolis↔Mississippi River↔Treaty of Paris.
Table 13 continues on the next page.

3. Form the answer group.The first group contains 11 sentences and covers all3/3supporting titles. All
three decisive sentences occur in one evidence group, allowing the answer model to recover Treaty of Paris.
Prediction:Treaty of Paris (1783) (correct).
IRCoT1. Form an incorrect first-round hypothesis.The original question retrievesWrite This Down
(band),Military history of the United States, andMexican Cession. Intermediate
reasoning correctly identifies Minneapolis, but the territory-cession passages shift the candidate answer
toward Treaty of Guadalupe Hidalgo.
2. Reinforce the drift in later retrieval.Rounds 2–3 query with the intermediate reasoning and repeatedly
returnTreaty of Guadalupe HidalgoandMexican Cession. Round 3 mentions Treaty of Paris
but misreads its territorial boundary with the Mississippi River and turns toward Native American land
treaties.
3. Miss the bridge evidence.At the step limit, reranked results remain dominated by incorrect branches such
asMexicanCession.Write This Down (band)fallstorank6,andtheMinneapolisbridgedocumentis
absent, so the Minneapolis→Mississippi River connection cannot be established.
Prediction:The answer cannot be determined from the provided passages (incorrect).
G-Reasoner1. Construct query-specific start nodes.Entity seeds favor broad western-territory concepts such as
washington territoryandlost western territories.Documentseedsincludethefirst-and
final-hop documents but also activate two Mexican Cession branches.
2.Propagateandrankdocumentswiththelearnedgraphmodel.Thetop-5aftersixQueryNBFNetlayers
covers Write This Down→Minneapolis, but most positions contain documents about Mexican Cession and
the southwestern United States, biasing later relations toward the wrong branch.
3. Truncate the decisive final hop.The target documentMilitary history of the United
States_4, which explicitly links Treaty of Paris to the Mississippi River, is ranked seventh and does not
entertheQAcontext.Higher-rankedMexicanCessionpassagesleadtheanswermodeldownthewrongtreaty
branch.
Prediction:Treaty of Guadalupe Hidalgo (incorrect).
Table 13: Cross-method execution traces for a three-hop MuSiQue example.
The case illustrates how the aggregate gains arise from one evidence chain. Although the middle relation sentence is ranked
43rdwithinitslayer,itisretainedbecauseitdoesnotcompetedirectlywiththemoreeasilymatchedfirstandfinalhops.Shared-
entitybindingthenconnectsthethreeindependentlyretrievedrelationinstancesintooneevidencegroup.IRCoTcommitstoan
incorrect treaty hypothesis and carries that error into later retrieval, whereas G-Reasoner’s global ranking allows the Mexican
Cession branch to occupy the top-5 context. ROPE instead preserves candidates for each required relation until their entities
can be bound, and ranks the resulting connected groups afterward. The example demonstrates why item-level relevance alone
is insufficient for multi-hop retrieval: the selected items must also form the relation chain specified by the question.
H Online Retrieval Scalability under Controlled Corpus Expansion
This section examines ROPE’s online retrieval scalability: as the corpus and the number of potentially matching relation
instances grow, can the system preserve high supporting-evidence recall within a controlled increase in candidate scope, keep
online retrieval and assembly costs growing smoothly, and maintain a stable final evidence size?
We evaluate retrieval under three nested 2WikiMultihopQA corpora containing 21,501, 50,002, and 100,003 sentences. The
expandedcorporaappenddistractorpassagesfromthe2Wikidevelopmentset.Wenormalizetitles,excludeeverypassagewhose
titleoccursinthefrozencorpus,retainonecontextperremainingtitle,andordertheresultingdistractorsdeterministically.Each
largercorpusisthereforeastrictprefixextensionoftheprecedingone.Thesame1,000questions,supporting-titleannotations,
retrieval mechanisms, and top-three delivered evidence groups are used at every scale. Corpus preprocessing, contextual alias
linking, and sentence indexes are rebuilt independently and completely for each corpus.
Aplaceholder-relationquerydescribestherelationtoretrievebutdoesnotyetcontainthecorrespondingintermediateentity,
so it can discover candidates only from relation semantics. As the corpus grows, the number of relation instances matching
the same query also increases. We therefore increaseN largeso that the correct instances can reach subsequent entity binding
and evidence assembly. To control candidate-reading and assembly costs, however, candidate depth grows more slowly than
corpus size. For the three corpora,N largeis set to 7,500, 15,000, and 25,000. As the corpus grows4.65×, from 21,501 to
100,003 sentences, candidate depth grows3.33×. Thus,N large/|S|decreases from 34.9% to 30.0% and 25.0%. This setting
broadensabsoluterelation-recallcoveragewhileprogressivelytighteningtherelativecandidatebudget.ROPEthenusesrelation
dependencies, entity-consistent connections, and large-group compression to reduce the expanded internal candidate space to
compact final evidence.
Table 14 reports supporting-title Recall, local online retrieval time, and final output size. Local online time uses the same
frozenquestiondecompositionsandincludesqueryencoding,vectorsearch,payloadretrieval,anddeterministicevidence-group

construction.OfflineindexconstructionandQAareexcluded.P95outputisthe95thpercentileofthelargestdeliveredevidence
group for each question.
Sentences ScaleN large Nlarge/|S|Recall Time (s/q) P95 Output
21,5011.00×7,500 34.9% 97.23 0.0972 47.0
50,0022.33×15,000 30.0% 96.18 0.1470 49.0
100,0034.65×25,000 25.0% 94.58 0.2234 48.1
Table14:Onlineretrievalundercontrolledcorpusexpansionon2WikiMultihopQA.N largeistheplaceholder-relationcandidate-
layerdepthbeforeentityassembly.Timeisaveragelocalonlineretrievaltimeperquestion,andP95Outputisthesentencecount
of the largest delivered evidence group.
Retrievalquality.Asthecorpusgrows4.65×andrelativecandidatedepthfallsfrom34.9%to25.0%,supporting-titleRecall
decreases by only 2.65 points, from 97.23 to 94.58. The 95% bootstrap CI at 100,003 sentences is 93.65–95.43. All appended
passages are title-disjoint distractors, so this result directly tests the stability of relation recall against a growing number of
competing relation instances. The absolute candidate depth grows moderately with the corpus to preserve discovery scope for
unresolved placeholder relations. Separate relation layers prevent candidates for different question steps from suppressing one
another, and subsequent dependency constraints and entity binding remove candidates incompatible with the question chain.
This continuous process allows ROPE to retain most supporting evidence in the larger relation-instance space.
Onlinecost.Whencorpussizegrows4.65×,averagelocalonlineretrievaltimeincreasesfrom0.0972to0.2234secondsper
question, or2.30×, and remains below 0.23 seconds at the largest scale. On the query side, the question decompositions and
numberofrelationqueriesremainunchangedacrossscales,whiletheplaceholder-relationcandidatedepthgrowsbyacontrolled
3.33×. Relation layers continue to be retrieved in parallel and subsequent assembly remains deterministic. Although the full
vector index expands with the corpus, candidate reading and assembly are bounded by the controlled candidate depth. This
limits post-retrieval processing cost and is consistent with the observed total online-time growth remaining below the corpus
expansion factor. At the largest scale, the exact index occupies 0.552 GiB and peak memory on either GPU is 1.50 GiB.
Outputsize.Althoughthecorpusandinternalcandidatelayerexpandtogether,theP95sizeofthelargestdeliveredevidence
group remains nearly unchanged at 47.0, 49.0, and 48.1 sentences across the three scales. This result directly reflects the
convergenceimposedbycontrolledassembly:onlyentity-consistentcandidatesmayconnectalongspecifieddependencylayers,
selectivity limits prevent frequent entities from drawing unrelated instances into a group, and groups exceeding the cap are
compressed by relation layer. The broader internal discovery scope therefore does not propagate into longer final evidence.
Overall, under4.65×controlled corpus expansion, ROPE retains a supporting-title Recall of 94.58, online processing time
grows by only2.30×, and the P95 final evidence-group size remains nearly unchanged. These results validate ROPE’s online
retrievalscalability:relationrecallexpandswiththecorpustoprotectsupporting-evidencecoverage,controlledcandidatedepth
limits the growth of online processing cost, and selective assembly decouples final evidence size from corpus size. ROPE can
therefore broaden evidence discovery over a larger corpus without requiring online cost or answer context to grow in direct
proportion to corpus size.
I Per-Dataset Efficiency Details
Themainpaperreportsequal-weightaveragesacrossthethreedatasetstosummarizetheoverallquality–costrelationship.This
section gives wall-clock time and total token use for each dataset.
RuntimeEnvironment.AlllocalpreprocessingandretrievalexperimentsrunononeserverwithtwoIntelXeonE5-2660v4
CPUs(28physicalcoresand56hardwarethreadsintotal),128GBRAM,andtwoNVIDIAGeForceRTX2080TiGPUswith
11GBmemoryeach.TheserverrunsUbuntu22.04.5LTS(x86_64,Linux5.15.0-126-generic),NVIDIAdriver535.183.01,and
Python3.9.25.ForGFM-RAGandG-Reasoner,weusetheauthors’officialcheckpointsfortheirgraphretrievalmodels,without
retraining or fine-tuning. Exact versions of Python packages and model components are pinned inrequirements.txtat
the root of the submitted code. All local runtimes in the main paper and this appendix were measured in this environment.
Method Configuration.All methods use the default configurations from their official repositories. For fair comparison, we
standardize the text retrieval encoder and answer model to Qwen3-Embedding-0.6B and GPT-4o-mini, respectively. All other
method-specific settings remain at their official defaults.
Wall-ClockAccounting.Wall-clocktimerecordsacompletecold-startrunundertheconfigurationsreportedabove,including
offlinecorpus-indexconstruction,retrieval,answergeneration,andevaluation.Eachrunstartsfromemptycaches:neitherindex
cachesnorper-questionresultsfromretrieval,intermediatereasoning,answergeneration,orsemanticevaluationarereused.For
ROPE, we reporttotal_wall_time_secfrom the unified workflow timing file.

Token Accounting.Total tokens are the input and output tokens of every LLM call required by a complete dataset run:
Ttotal=∑︂
c∈C(︂
T(c)
prompt +T(c)
completion)︂
,
whereCcontainsthecallsexecutedbyamethodforofflinedatasetprocessing,queryprocessing,answergeneration,andLLM-
based semantic evaluation. Tokens are counted from their actual inputs and outputs. Base-model training, weight downloads,
local embedding, graph computation, and deterministic retrieval use no API tokens. Table 15 lists the LLM stages counted for
each method.
Method LLM Stages Included in Total Tokens
E2GraphRAG LLM calls for graph construction and hierarchical processing, answer generation, and LLM semantic evaluation.
HippoRAG Passage OpenIE, query entity extraction, answer generation, and LLM semantic evaluation.
GFM-RAG Passage OpenIE, query entity extraction, answer generation, and LLM semantic evaluation. Training of the released
GFM model is not charged again per test dataset.
HippoRAG2 Passage OpenIE, query-time LLM reranking, answer generation, and LLM semantic evaluation.
LinearRAG Answer generation and LLM semantic evaluation. Tri-Graph construction and retrieval are local non-LLM
computation.
G-Reasoner Passage OpenIE, query entity extraction, enabled LLM filtering, answer generation, and LLM semantic evaluation.
The fact filter is disabled here and therefore uses no tokens.
IRCoT Per-question intermediate reasoning, final QA, and LLM semantic evaluation. Qwen3-Embedding-0.6B encoding,
vector retrieval, and offline corpus embedding are local non-LLM computation.
ROPEQuestion decomposition, answer generation, and LLM semantic evaluation. spaCy preprocessing, embedding
retrieval, and controlled evidence-group construction are local non-LLM computation.
Table 15: LLM stages included in each method’s total token count. Prompt and completion tokens are counted for every listed
stage.
Average Retrieval-Time Scope.Average retrieval time is the mean per-question latency of each method’s online retrieval
path,includinganyintermediatereasoningrequiredtoissuelaterqueries.Forallmethods,itexcludesofflinecorpusprocessing
andgraphconstruction,modelloading,finalanswergeneration,andLLMsemanticevaluation.ForROPE,wereporttheunified
workflow fieldretrieval_latency_summary.mean_latency_sec. Table 16 lists the timed stages.
Method Query-Side Stages Included in Average Retrieval Time
E2GraphRAG Query retrieval over the built index, candidate ranking, and evidence return.
HippoRAG Query entity processing, entity linking, graph propagation, and passage ranking.
GFM-RAG GFM retriever forward pass, entity/document scoring, and top-kdocument retrieval in Stage 3.
HippoRAG2 Query entity processing, graph retrieval and propagation, LLM reranking, and top-kpassage return.
LinearRAG Query seed construction, propagation over the Tri-Graph, passage ranking, and top-kreturn.
G-Reasoner Retrieval-model forward pass, candidate scoring, and top-kevidence output in Stage 2 prediction.
IRCoT Serial online service time for iterative retrieval, query encoding, and intermediate reasoning.
ROPEQuestion decomposition, subquery encoding, candidate-sentence retrieval, and controlled evidence-group
construction and ranking.
Table 16: Query-side stages included in each method’s average retrieval time.
Table 17 reports average online query-side latency by dataset.
Method HotpotQA 2WikiMultihopQA MuSiQue
E2GraphRAG 0.3123 0.3051 0.3149
HippoRAG 2.1675 1.1865 2.5487
GFM-RAG 0.3918 0.4526 0.4875
HippoRAG2 5.6217 1.9732 4.0188
LinearRAG 0.5096 0.5613 0.4801
G-Reasoner 1.8662 1.3489 2.3483
IRCoT 3.3596 4.4538 5.6057
ROPE 0.2810 0.2232 0.2827
Table 17: Average online query-side time by dataset (s/question). Bold and underline mark the best and second-best results.
ROPEhasthelowestonlineretrievallatencyonallthreedatasets,remainingwithin0.2232–0.2827secondsacrossshortbridge
questions, parallel branches, and longer chains. IRCoT increases from 3.3596 to 5.6057 seconds because questions with more
hops require more serial retrieval and reasoning rounds. ROPE compiles the dependencies once, retrieves the corresponding

relationlayersinparallel,andperformsdeterministicassemblyafterretrieval.Thelatencyresultisthereforeconsistentwiththe
retrievaldesign:questionstructureguidesconcurrentevidencediscoverywithoutrequiringanintermediateanswerateachhop.
Table 18 summarizes wall-clock time and total tokens by dataset.
Wall-Clock Time (s) Total Tokens (M)
Method HotpotQA 2Wiki MuSiQue HotpotQA 2Wiki MuSiQue
E2GraphRAG 22,824 15,621 29,415 6.838 6.350 7.418
HippoRAG 8,077 4,954 9,094 13.101 8.715 15.156
GFM-RAG 6,594 4,476 7,337 13.231 8.629 15.106
HippoRAG2 10,515 7,932 14,921 16.411 11.536 17.801
LinearRAG2,581 1,827 2,7005.728 5.518 5.797
G-Reasoner 16,008 8,498 14,622 13.810 8.581 15.038
IRCoT 4,225 5,014 6,7164.0924.932 6.503
ROPE2,853 2,120 2,877 4.318 3.787 4.326
Table 18: Wall-clock time and total tokens by dataset. The main paper reports their equal-weight averages. Lower is better for
both costs, with the best and second-best results in bold and underline.
The complete pipeline exhibits the same quality–cost relationship. ROPE has the second-lowest wall-clock time on all three
datasets and the lowest total token use on 2Wiki and MuSiQue. On HotpotQA, its token use is second to IRCoT. One-shot
questiondecompositionavoidsrepeatedintermediatereasoningcalls,whilesentence-levelevidencegroupsomitpassagecontext
thatisunrelatedtotherequiredrelations.On2WikiandMuSiQue,ROPEuses3.787Mand4.326Mtokens,respectively,while
retaining the strongest answer and complete-chain results reported in the main paper. Relation-driven organization therefore
contributes to both quality and efficiency: it replaces hop-by-hop retrieval–intermediate-reasoning loops with parallel relation
retrieval and allocates the answer context to connected supporting evidence.