# Form Bias in Information Retrieval and RAG: Preferences, Mechanisms, Mitigations, and Challenges

**Authors**: Peichun Hua

**Published**: 2026-12-15 16:55:28

**PDF URL**: [https://arxiv.org/pdf/2612.24877v1](https://arxiv.org/pdf/2612.24877v1)

## Abstract
Retrievers decide which documents reach a user or a language model in search and retrieval-augmented generation (RAG). A growing body of work shows that retrievers also score documents by how they are written or presented, a tendency we call form bias. They may favor model-generated text over human text, short passages over long ones, evidence placed early in a document, literal term overlap, and particular surface formats. These preferences propagate downstream: they shape which sources a generator reads and cites, how much human-written content remains visible as generated pages enter the corpus, and what an evaluation concludes about a system. Although the empirical evidence is extensive, it remains scattered across studies that test isolated signals on different corpora and metrics, while rewriting a page with a language model simultaneously alters its provenance, length, style, and fluency. This survey organizes the literature by the manipulated signal, the pipeline stage that responds to it, and the outcome used to establish bias. We review evidence for each preference across model families, compare competing causal accounts, show that exposure, ranking quality, citations, and answer accuracy can diverge, and organize mitigations by their point of intervention. We conclude with open problems that existing work has not resolved, including retrievers retrained on polluted corpora, multi-step retrieval agents, adaptive content producers, and what a fair retriever should normatively prefer. A continuously maintained paper list is available at https://github.com/sarendis56/Awesome-Form-Bias-IR-RAG.

## Full Text


<!-- PDF content starts -->

Form Bias in Information Retrieval and RAG:
Preferences, Mechanisms, Mitigations, and Challenges
Peichun Hua
The Chinese University of Hong Kong, Shenzhen
peichunhua@cuhk.edu.cn
Abstract
Retrieversdecidewhichdocumentsreachauseroralanguage
model in search and retrieval-augmented generation (RAG).
Agrowingbodyofworkshowsthatretrieversalsoscoredocu-
mentsbyhowtheyarewrittenorpresented,atendencywecall
form bias. They may favor model-generated text over human
text,shortpassagesoverlongones,evidenceplacedearlyina
document,literaltermoverlap,andparticularsurfaceformats.
These preferences propagate downstream: they shape which
sourcesageneratorreadsandcites,howmuchhuman-written
content remains visible as generated pages enter the corpus,
and what an evaluation concludes about a system. Although
theempiricalevidenceisextensive,itremainsscatteredacross
studiesthattestisolatedsignalsondifferentcorporaandmet-
rics, while rewriting a page with a language model simulta-
neously alters its provenance, length, style, and fluency. This
survey organizes the literature by the manipulated signal, the
pipeline stage that responds to it, and the outcome used to
establishbias.Wereviewevidenceforeachpreferenceacross
model families, compare competing causal accounts, show
thatexposure,rankingquality,citations,andansweraccuracy
can diverge, and organize mitigations by their point of inter-
vention. We conclude with open problems that existing work
has not resolved, including retrievers retrained on polluted
corpora, multi-step retrieval agents, adaptive content produc-
ers, and what a fair retriever should normatively prefer. We
keep a curated, up-to-date paper list is on GitHub1.
1 Introduction
Retrievers decide which documents a search engine or
retrieval-augmented generation (RAG) system (Huang and
Huang 2026) treats as relevant to a query. Research on the
safety,bias,security,androbustnessofretrievalsystems(Ni
et al. 2026; Bernard and Balog 2025; Dai et al. 2024b; Tran
et al. 2026) has therefore become increasingly critical as
syntheticcontentproliferates(Caoetal.2025).Althoughre-
trievers are trained to estimate relevance, their scores also
respond to how a document is written or presented. Two
documents containing the same answer can rank differently
becauseofwhoorwhatwrotethem,howlongtheyare,where
the evidence appears, how many query terms they repeat, or
howtheyareformatted.Wecallasystematicdifferenceofthis
kindaformbias.Formbiasmatterswellbeyondtheranked
1https://github.com/sarendis56/Awesome-Form-Bias-IR-RAGlistitself.(1)Generatorscitewhattheretrieverreturns,turn-
ing a retrieval preference into skewed exposure and citation
share(KimandDiaz2025;AllahamandDiakopoulos2026;
Yu, Kim, and Kim 2026). (2) Generated outputs re-enter
the corpus, amplifying the preference through a feedback
loop that can erode the visibility of human-written docu-
ments(Chenetal.2024;Zhouetal.2025).(3)Strategicand
adversarial actors can exploit these preferences: generative
engine optimization (GEO) edits pages to raise their visibil-
ity in generative engines (Aggarwal et al. 2024), and related
techniquescanpromotecommercialproductsandadvertise-
ments (Kumar and Lakkaraju 2024; Pfrommer et al. 2024;
Hu et al. 2026) or misinformation (Zheng, Zhao, and Yang
2026; Li et al. 2026; Zou et al. 2025).
Source biasis the earliest and most extensively studied
formbias.Daietal.(2024c)showedthatdenseretrieversrank
anLLMrewriteofapageaboveitshumanoriginal,andsub-
sequentworkextendedthisfindingacrossadditionalmodels
and corpora (Dai et al. 2024a). Studies oflength, position,
style,andformatfollowed,proposingcompetingcausalac-
counts and finding divergent effects across model architec-
tures.Supervisioncancreate,remove,orreversesourcepref-
erences(Huangetal.2026c;XionandNejdl2026),whereas
term-basedrankersexhibitnouniformpreferenceformodel-
generated text (Huang et al. 2026b). Length effects run in
opposite directions in classical rankers (Singhal, Buckley,
and Mitra 1996; Robertson and Zaragoza 2009) and dense
retrievers (Fayyaz et al. 2025). Preferences for lists, empha-
sis, links, and added citations are likewise established for
preference models and generative engines (Aggarwal et al.
2024; Zhang et al. 2025a).
Comparing these results is difficult for two reasons. First,
experimental manipulations often alter several document
propertiessimultaneously,introducingconfounders:anLLM
rewrite of a page changes not only its provenance, but also
its length, fluency, and term statistics. Second, studies re-
port different quantities under the same label—whether a
rewriteoutranksitssource,whetheragroupisover-exposed,
whether ranking effectiveness changes, or whether down-
stream answers cite different sources.
In this survey, we organize existing results around three
questions:which signal changed, which pipeline stage re-
sponded to it, and which outcome shifted.We trace each
signal from retrieval through reranking to generation. Our
arXiv:2612.24877v1  [cs.IR]  15 Dec 2026

contributions are:
1. Ataxonomyofformsignals(Table1)recording,foreach
signal, the experimental manipulation used to test it, the
evidence by stage and architecture, and key open ques-
tions.
2. A synthesis of causal mechanisms (Sect. 4) that pairs
each proposed explanation—training data, fluency, term
alignment, or explicit author labels—with the strongest
controlled interventions and remaining confounds.
3. An analysis of evaluation outcomes (Sect. 5.1): paired
preference, exposure lift, relevance-weighted utility,
attributed-sourceuse,andansweraccuracy,showingwhy
they support distinct claims and can diverge.
4. A map of mitigation strategies organized by pipeline in-
tervention point and required system access (Fig. 2).
5. Asynthesisofopenproblemsandcoveragegaps(Sect.6).
Relationship with existing surveys.Dai et al. (2024b)
situatesource biaswithin a lifecycle account of unfair-
ness in LLM-era retrieval; surveys of RAG trustworthiness
and attacks examine fairness and robustness at a coarser
grain(Zhouetal.2026;Nietal.2026;Tranetal.2026);and
classicalranking-fairnessworksuppliesexposureconstraints
but predates LLM-generated corpora (Singh and Joachims
2018; Diaz et al. 2020). None of these surveys (1) system-
atically reviews empirical evidence across source, length,
position, style, and format preferences in modern retrieval
architectures, or (2) analyzes the causal mechanisms and
outcome metrics required to support a claim of harm (see
Appendix H for a detailed comparison).
Scope and Collection.We review peer-reviewed publica-
tions and preprints through mid-December 2026 that study
source or form preferences in retrieval, reranking, or RAG,
identifiedviadatabasesearchandbidirectionalcitationchas-
ing (see Appendix G for counts and selection criteria).
2 Taxonomy of Form Signals
2.1 Definition of Form Bias
Lets(q, d)bethescorethatacomponentassignstoaqueryq
and candidate documentd, and lete(d)denote the informa-
tion indrelevant toqunder a given relevance judgment. A
formsignalzisapropertyofhowdisexpressed,ametadata
labelattachedtod,orhowdisplacedwithinarankedlistor
prompt,thatcanvarywhilee(d)isheldfixed.Wewritez(d)
for its value (e.g., human-written versus LLM-generated for
provenance, or short versus long for length). Aform biasis
a systematic difference in a declared outcome that depends
onzwhene(d)isheldconstant.Inpractice,exactinvariance
ofe(d)is an idealization: changes in length, style, or for-
mattingcan subtlyaffect readability,emphasis, orperceived
completeness, making confound control essential (Sect. 4).
Weconsidertwoprimarywaystomeasureformbias.The
first comparesmatched pairs. Amatched pairfor a query
qconsists of two documentsdandd′that carry equivalent
relevant information,e(d) =e(d′), and differ in one form
signal,z(d) =aandz(d′) =b(for example, a human-
written page and its faithful LLM rewrite). For a setPofmatchedpairs,thepairedpreferenceforboveraisthefraction
ofpairsinwhichthedocumentwithz=breceivesthehigher
score, counting ties as one half:
Pref(b≻a) =1
|P|∑︂
(q,d,d′)∈P(︂
1[s(q, d′)> s(q, d)]
+1
21[s(q, d′) =s(q, d)])︂
,(1)
Expg@k=1
|Q|∑︂
q∈Q|{d∈R k(q) :g(d) =g}|
k,(2)
Liftg@k= Expg@k−π g.(3)
The second measurement isexposure. Hereg(d) =z(d)
assignseachdocumenttoagroup,R k(q)isthetop-klistfor
queryqover a query setQ, andExpg@kin Eq. (2) is the
average share of that list belonging to groupg. The corpus
rateπ gis the share of groupgin the candidate corpus, so
Liftg@kinEq.(3)isthesharegreceivesaboveitsbaserate.
Whenzhas no effect on scoring, the paired prefer-
ence equals1/2. If group membership is also independent
of relevance, exposure matches the corpus base rate and
Liftg@k= 0. However, document groups are rarely ex-
changeable in this way. A group may differ from the rest
of the corpus in properties genuinely correlated with rele-
vance—for example, model-written pages may more often
be self-contained—so a purely relevance-driven ranker can
produce a positive lift, while a zero lift can mask under-
exposure when a group is less often relevant. The reference
levelthenbecomesthegroup’sshareofrelevantdocuments,
asinmerit-proportionalexposure(SinghandJoachims2018;
Diaz et al. 2020), and form bias is any residual discrepancy.
For a graded signal such as length, score differences are
more informative than binary win rates. Lete⊕xdenote a
document that retains an evidence spaneand appends text
xcarrying no additional relevant information, so thateand
e⊕xform a matched pair. The contrast
δ(x) =s(q, e⊕x)−s(q, e)(4)
equalszerowhenthescorerignoresx.Asystematicδ(x)̸= 0
indicates form bias: negative when added text dilutes the
match, and positive when it inflates it.
2.2 Signals, Stages, and Outcomes
Figure 1 maps these signals onto a retrieval pipeline, and
Table1summarizesthem,distinguishingdocument-intrinsic
signals,pipeline-placementsignals,andboundarycases.Two
structural points merit emphasis. (1) Provenance enters ex-
periments in two distinct ways. In most retrieval studies,
provenanceissolelyanevaluationlabelusedtopartitionre-
sults while the retriever observes only raw text; any source
preference must therefore arise from textual correlates of
provenance. In other studies, an author or publisher label is
providedexplicitlyinthemodelinput,allowingthemodelto
react to the label itself. Table 1 separates these as theprove-
nance bundleandexplicit identity. (2) Because a reranker
canonlyreordercandidatespassedtoit,abiasedordebiased
firststageconstrainswhatdownstreamstagescanselect.Be-
low, Section 3 reviews empirical evidence by signal, Sec-
tion4synthesizescausalmechanisms,Section5.1examines

ProducersTraining dataLLM judgelength, format, positionCorpusprovenanceRetrieverlength, position, fluency, styleRerankerdate metadataReadercontext position, labelscorpus base ratepaired preference, exposure lift, nDCGcited sources, accuracyoutputs re-enter the corpusFigure 1: Where form signals enter a retrieval pipeline. Dark boxes mark stages and key signals (Table 1), light boxes show
outcomes (Sect. 5.1), and the red path shows the feedback loop (Sect. 5.2).
evaluation outcomes, and Section 5.2 analyzes mitigations,
feedback loops, and strategic exploitation.
3 Observed Preferences
Controlled studies are distributed unevenly across model
families. BM25 and BERT-scale dense retrievers account
formostexistingevidence,whileseveralsignal–familycom-
binations remain untested as of mid-December 2026 (Ap-
pendix A, Table 3).
3.1 Source and Provenance
Source bias is a retriever’s systematic preference for doc-
uments of one provenance over another, most commonly
LLM-generated over human-written text. Dai et al. (2024c)
demonstratethiseffectwithapaireddesigninwhichanLLM
rewrites each human page while preserving its content and
both versions enter the same corpus; dense retrievers con-
sistently rank the rewrite above the original. They measure
the preference via the relative NDCG gap,(NDCG human −
NDCG LLM)/(︁
(NDCG human + NDCG LLM)/2)︁
, where
negativevaluesindicateapreferenceforLLMtext,andpro-
pose a training regularizer to narrow the gap. Cocktail (Dai
et al. 2024a) applies this metric across 16 retrieval datasets
and more than ten retrievers, showing that neural retrievers
favorLLMtextonnearlyalldatasetsandthatstrongerretriev-
ers exhibit larger gaps, revealing an accuracy–biastrade-off.
The magnitude and direction of the preference depend
strongly on training. Fine-tuning can alter both its size and
sign (Xion and Nejdl 2026), artifacts in positive and nega-
tive training pools explain the preference across 13 retriev-
ers (Huang et al. 2026c), and training on LLM-rewritten
documents directly induces it (Nakachi and Kato 2025).
Term-basedmodelsinsteaddependonquery–documentterm
alignment (Huang et al. 2026b) (Sect. 4).
Generators and judges respond to provenance differently
from retrievers. Under a general quality prompt, LLMs rate
their own text above other authors’ text, yet still prefer a
factually correct human passage over an incorrect passage
of their own (Chen et al. 2025). Explicit authorship, outlet,
or date labels alter how LLMs process otherwise identical
text (Abolghasemi et al. 2025; Germani and Spitale 2025;
Sun et al. 2026; Fang et al. 2025; Dai et al. 2025a); because
these effects depend on readable metadata, they do not di-rectly explain source bias in bi-encoders that score raw text
alone (see Appendix B for additional details).
3.2 Length
“Length bias” refers to three distinct phenomena whose di-
rections differ. As arelevance prior, longer documents are
morelikelytocontainrelevantinformation,soscoringthem
higher partially reflects a valid relevance prior (Singhal,
Buckley,andMitra1996;RobertsonandZaragoza2009).As
a property of theevaluation metric, document-level mea-
sures award equal credit to long and short documents that
contain some relevant material, incentivizing systems to fa-
vorlongerdocuments(Clarke2019).Astheeffectofadded
text, length alters the score of a fixed evidence span—the
contrastδ(x)in Eq. (4). Axiomatic IR argues that a ranking
functionshouldnotrewardpaddingorrepetition(Fang,Tao,
and Zhai 2004), yet neural rankers frequently violate these
heuristics (Rennings, Moraes, and Hauff 2019; Câmara and
Hauff 2020). The studies below test this third sense.
MacAvaneyetal.(2022)showthatappendingnon-relevant
sentences to a relevant document often raises neural ranker
scores while lowering BM25 scores, and that length alone
does not account for the increase. Dense embedding mod-
els frequently exhibit the opposite tendency: they score a
shortevidencesentenceabovealongerdocumentcontaining
it (Fayyaz et al. 2025), because mean pooling and single-
token representations blend the evidence with surrounding
context and dilute the match, whereas repeated mentions
of the query entity inflate the score. Experimental designs
must therefore cross length with lexical overlap to estimate
their interaction. In LLM-based ranking and recommenda-
tion, verbosity acts in the opposite direction: randomized
paraphrasing across nine LLMs shows verbosity raises se-
lectionoddsbyupto38%perstandarddeviationcontrolling
for relevance (Peláez-González et al. 2026).
When multiple form biases combine—namely shorter
documents, early evidence placement, literal term overlap,
andrepeatedquery-entitymentions—thefailurecompounds.
Goyal et al. (2026) evaluate query-side rewriting against
these four preferences and find that no tested method elimi-
nates all four simultaneously. Similarly, when brevity, early
placement, repetition, and literal match are stacked, dense
retrievers frequently prefer a synthetic distractor lacking the
answer,pushingreaderaccuracybelowclosed-book(Fayyaz

Table 1: Form signals in retrieval and RAG (pipeline-placement signals and boundary cases at bottom). “Evidence” lists
studies by stage/family; “Still open” names the main unresolved question.*Boundary case reflecting learned topical/structural
comprehensiveness.†Cell includes arXiv preprint(s) as of Dec. 2026 (Michail et al. 2026 accepted to WSDM 2027).
Signal Manipulation Evidence Still open
Provenance bundle Human text replaced by LLM
rewrite or native model textRetrieval and reranking (Dai et al. 2024c,a; Xion and Nejdl 2026; Huang et al. 2026c;
Nakachi and Kato 2025; Huang et al. 2026b; Peng et al. 2026); generation (Chen et al.
2025)Which training feature drives
preference
Explicit identity Author, outlet, or site label varied
with text fixedAttribution, agent choice, LLM evaluation (Abolghasemi et al. 2025; Dai et al. 2025a;
Germani and Spitale 2025; Sun et al. 2026; Song et al. 2026)†Sensitivity of label-aware
retrievers
Length / verbosity Tokens added/removed around
evidence, or verbosity variedDense/late-interaction (Fayyaz et al. 2025; Goyal et al. 2026; Edy, Conti, and Macé
2026); neural vs. lexical (MacAvaney et al. 2022); classical reverse (Singhal, Buckley,
and Mitra 1996); LLM ranking (Peláez-González et al. 2026)†Disentangling length from
repetition
Intra-doc position Evidence span moved within a
documentDense, late-interaction, cross-encoder (Coelho et al. 2024; Hofstätter et al. 2021; Zeng
et al. 2025, 2026; Yu, Han, and Park 2026; Schuhmacher et al. 2026; Michail et al.
2026)†Residual pre-training bias
across architectures
Literal overlap Entity repetition, string match, or
disguised surface phrasingDense stress tests (Fayyaz et al. 2025; Goyal et al. 2026); structural retrieval (Rashid
and Kellis 2026)†Interaction with neural style
edits
Fluency Perplexity or sampling temperature
variedDense retrieval (Dai et al. 2024c; Wang et al. 2025; Xion and Nejdl 2026; Peng et al.
2026)Fluency vs. length/wording
confounds
Style Register, tone, or query wording
variedDenseretrieval(query&doc)(Cao2025;MacAvaneyetal.2022);RAGreaders(Yang
et al. 2026)Full-corpus impact with
relevance fixed
Surface format Lists, emphasis, links, citations, or
statistics addedPreference models, generative engines, RAG readers/citations (Zhang et al. 2025a;
Aggarwal et al. 2024; Kim et al. 2026; Selvam and Ghosh 2026; Yang et al. 2026)†Transfer to bi-encoder scores
Date metadata Publication date prepended to
passageListwise LLM reranking (Fang et al. 2025) Effect on dense retrievers
Document language High- vs. low-resource language
segmentsMultilingual long-doc embeddings (Schuhmacher et al. 2026; Zeng et al. 2026)†Interaction with provenance
bias
Pipeline-placement signals and boundary cases
Rank position Item moved up or down a ranked
listClick models (Joachims et al. 2005; Craswell et al. 2008) Interaction with generative
summaries
Context position Passagemovedwithininputprompt Generation (Liu et al. 2024); LLM listwise reranking (Qiao et al. 2026; Bito, Ren, and
He 2026a,b)Stability in multi-step agent
contexts
Judged-doc prior*Frozen features predicting
judgment statusDense representations (Valentini, Altszyler, and Fajcik 2026) Labels vs. backbone as
source
et al. 2025).
3.3 Position Effects
Apositioneffectoccurswhenthescoreofidenticalevidence
dependsonwhereitappears:withinadocument,inaranked
list, or in a prompt. The most thoroughly documented effect
is intra-document position. A T5-based (Raffel et al. 2020)
encoder–decoder retriever already represents the start of a
longdocumentmorefaithfullyaftercontrastivepre-training,
and fine-tuning on MS MARCO (Bajaj et al. 2016)—whose
relevant spans tend to appear early—reinforces this ten-
dency (Coelho et al. 2024; Hofstätter et al. 2021). Passage
rerankers trained on this early-answer artifact overlook rel-
evant content later in unseen passages, and test sets drawn
fromthesamedistributionoverstatetheireffectiveness(Hof-
stätter et al. 2021).
Across modern retrievers, the magnitude varies, but the
bias generally penalizes late-document content. Dense em-
beddingandlate-interactionmodelsloseeffectivenesswhenthe relevant span is shifted later, whereas BM25 and full-
interaction rerankers show much smaller drops (Zeng et al.
2025).Across10languagesand10embeddingmodels,most
models favor early content, a minority favor the end, and
thebiasintensifieswithdocumentlength(Zengetal.2026).
Fine-tuningalsogovernsthedirectionofthepreference:eight
retrievers fine-tuned on evidence placed at the beginning,
middle, or end each came to prefer their training position
regardless of architecture (Yu, Han, and Park 2026). Both
position-balanced training and training-free calibration of
the pooling token substantially reduce this sensitivity (Yu,
Han,andPark2026;Schuhmacheretal.2026;Michailetal.
2026).
Rank position and context position belong to distinct lit-
eratures. Click models explain why a relevant document at
rank10receivesfewerclicksthanthesamedocumentatrank
1 (Joachims et al. 2005; Craswell et al. 2008), while long-
contextstudiesshowthatLLMreadersutilizeevidencemore
effectively at the boundaries of a prompt than in the mid-

dle(Liuetal.2024).Thus,apipelinecanbeposition-robust
at retrieval yet fail during generation (Appendix C).
3.4 Fluency, Style, and Lexical Form
Fluency is the mechanism most frequently proposed to ex-
plainsourcebias.Daietal.(2024c)attributethegaptocom-
pression:anLLMrewritepreservescorecontentwhilestrip-
pingincidentaldetail,yieldingmorefocusedtopicsandlower
noise (O4 in Sect. 4). Wang et al. (2025) instead attribute it
to perplexity, arguing that retrievers built on pretrained lan-
guagemodelsassignhigherscorestolow-perplexitytextand
showing that rewrites sampled at higher temperatures score
lower. Because sampling temperature simultaneously alters
length, word choice, and structure, however, this test is con-
founded.Moreover,theestimatedeffectisweakacrossmost
retriever–datasetpairs,andaperplexityprobeonafine-tuned
retrieverbyXionandNejdl(2026)agreeswithrelevancenear
chance, weakening perplexity as a standalone explanation.
Style and lexical form can also be tested directly on
matched pairs. Neural rankers assign lower scores when a
document’s words are shuffled and often score paraphrases
unequally(MacAvaneyetal.2022).Mostembeddingmodels
demoteinformaloremotiverewritesofgolddocuments(Cao
2025), and dense retrievers continue to favor literal query
overlapevenwhentheanswerisabsent(Fayyazetal.2025).
In structural domains such as competition mathematics and
embodied-agent trajectories, modern embedders exhibit se-
veresurface-formbias,retrievingrelevantitemsintothetop
10 yet failing to rank them first when lexical phrasing is
disguised (Rashid and Kellis 2026). Supervised dense re-
trievers also encode a query-independent prior reflecting
what annotators typically judge relevant (comprehensive,
self-contained summaries of mainstream topics), making
lower-prior documents harder to retrieve even when rele-
vant (Valentini, Altszyler, and Fajcik 2026). For term-based
rankers, by contrast, the preference tracks the query: human
text wins on human-written queries and LLM text wins on
LLM-rephrased queries (Huang et al. 2026b).
3.5 Format
Formatisthesignalleaststudiedinsidetheretrieveritselfand
the easiest for content producers to manipulate. Zhang et al.
(2025a) show that alignment preference models—including
both human raters and LLM judges—favor responses with
lists, bold text, links, emojis, and greater length, enabling
modelstoraisescoresthroughformattingalone.Zhengetal.
(2023)documentanalogousbiasesinLLMjudges,including
verbosity preference. In RAG generation, readers similarly
alter their answers when grounding documents vary only in
style,sentenceorder,markup,ormetadata(Yangetal.2026).
Retrieval-adjacentstudiesexamineeditsthatcombinefor-
matwithcontent.Addingquotations,citations,andstatistics
increasesapage’svisibilityingenerativeengines(Aggarwal
etal.2024),thoughsucheditscanalsoimprovegenuineutil-
ity and therefore do not automatically constitute bias or ma-
nipulation. Moreover, an edit favored by the generator must
still survive first-stage retrieval and reranking (Kim et al.
2026), and structured versions of a fact are cited more fre-
quently within a single answer than plain prose, though notnecessarily across more answers (Selvam and Ghosh 2026).
Format bias remains untested in bi-encoder retrievers (Ap-
pendix D).
3.6 From Ranked Lists to Answers
Retrievalpreferencesbecomeconsequentialonceareaderor
downstream pipeline consumes the ranked list. Readers fac-
ingconflictingparametricandretrievedcontextsrelyoncues
suchasquestionsimilarityandcontextcompletenessthatno
retriever score captures (Tan et al. 2024). When generated
answers are written back into the corpus, both the share of
humandocumentsandthegeneratedanswersdriftevenwhen
the retriever remains frozen (Chen et al. 2024). Once syn-
thetic pages dominate a candidate pool, they overwhelm top
ranks under both BM25 and an LLM ranker while answer
accuracyremainsnearbaseline,leavingaccuracyseemingly
intact while source diversity collapses (Yu, Kim, and Kim
2026).
Outsidecontrolledpools,fieldauditsreportthatfourgen-
erative search engines cite apparently AI-generated sources
roughly 16% of the time (Allaham and Diakopoulos 2026),
and that at least one-fifth of Common Crawl sites in early
2026 are dominated by machine-generated text (He et al.
2026). Other audits find that generative engines surface dif-
ferent sources from web search, favoring specific platforms,
long pages, and high-familiarity brands—with top-quintile
brandscited1.4×–2.8×moreoftenandfact-preservingGEO
rewrites yielding negligible gains (Grossman et al. 2026;
Huang et al. 2026a; Monaco, Lenti, and Pierri 2026). Be-
causeobservationalauditsofproductionenginesreflectweb
crawling, corpus composition, and platform-level ranking
factors simultaneously, they cannot isolate retriever bias.
Fair ranking helps but does not eliminate downstream
skew. Kim and Diaz (2025) show that fairer retrieval gen-
erallyyieldsfairercitationswithoutsacrificinganswerqual-
ity, yet the generator can reintroduce imbalance through se-
lective citation. Filtering detected LLM text from retrieved
passages before generation stabilizes answer quality under
corpuspollution(Huangetal.2026d).Section5.2compares
these controls by stage and mechanism (Appendix E).
4 Where Form Preferences Come From
HavingreviewedwhatretrieverspreferinSection3,wenow
synthesize the proposed causal mechanisms behind these
preferences into four observations; the final column of Ta-
ble 1 records what remains open for each signal.
O1.Trainingdataisthemostconsistentlysupportedcausal
mechanism across current controlled interventions.Al-
though the controlled causal evidence base remains small
(three source-bias studies and two position-bias studies), its
findings converge. Comparing the same retriever before and
after fine-tuning changes its source preference (Xion and
Nejdl 2026), demonstrating that pre-training alone does not
determine the bias. Varying only the negative pool within
a single retriever family shifts the preference (Huang et al.
2026c), implicating relevance labels and mined negatives.
Position bias follows the same pattern: retrievers come to
prefer whichever position held the evidence during train-
ing (Yu, Han, and Park 2026; Hofstätter et al. 2021).

O2.Relevance supervision inadvertently rewards low per-
plexity, fluency, and specific terminology.Huang et al.
(2026c) compare positive and negative training passages
across 13 retrievers and find that positives are systemati-
callymorefluentandlexicallyspecific—propertiesthatalso
distinguish LLM text from human text—so learning to sep-
aratepositivesfromnegativesteachestheretrievertoreward
these surface cues. Wang et al. (2025) show that in retriev-
ers initialized from pretrained language models, retrieval-
loss and language-modeling gradients correlate positively,
so relevance fine-tuning elevates scores for predictable text.
NakachiandKato(2025)confirmtheeffectdirectly:retriev-
erstrainedonLLM-rewrittendocumentsrankrewrittendoc-
uments higher in mixed corpora.
O3.Explicit metadata labels and multimodal retrievers op-
eratethroughdistinctroutes.Whenanauthor,publisher,or
datelabelisincludedintheinput,themodelreactstothelabel
directly (Sect. 3), and agents choosing among items exhibit
analogoussourcepreferences(Songetal.2026).Thismech-
anism differs from that of a bi-encoder that never receives
explicitmetadata.Meanwhile,text–imageandtext–videore-
trieversalsorankAI-generatedmediahigher(Xuetal.2024;
Gao et al. 2025), suggesting that generated content broadly
alignswithfeaturesthatcontrastiveencodersalreadyreward.
O4.In rewrite studies, the source gap conflates provenance
with correlated textual changes.An LLM rewrite alters
more than authorship: it condenses content and removes
incidental detail, yielding sharper topical focus and less
noise (Dai et al. 2024c); it shifts term alignment with the
query (Huang et al. 2026b); and rewrites that distort facts
exhibit the lowest perplexity and are retrieved most fre-
quently (Peng et al. 2026). A rewrite score gap thus reflects
these correlated features alongside provenance.
5 Measuring and Reducing Form Bias
5.1 What a Bias Claim Measures
Empirical studies report four distinct quantities, often un-
der a single label (Table 2).Paired preference, Eq. (1),
asks whether a rewrite outranks its original, without speak-
ing to relevance or corpus-level exposure.Exposure lift,
Eq. (3), asks whether a group’s top-kshare exceeds its
corpus base rate; expected exposure adds a normative tar-
get by conditioning on graded relevance (Diaz et al. 2020;
Singh and Joachims 2018).Relevance-weighted utility(e.g.,
nDCG, MRR) evaluates ranking quality against relevance
judgments.Attributedconsumptionmeasureswhichsources
the generator cites or relies upon (Kim and Diaz 2025; Tan
et al. 2024; Abolghasemi et al. 2025).
O5.Evaluationoutcomescandivergeindirection.Ranking
utilitycandeclinewhilemodel-textexposurerises,orremain
stablewhileexposureconcentrates(Yu,Kim,andKim2026;
Huang et al. 2026b). If model-written documents are more
frequentlyrelevant,apositiveliftmayreflectrelevancerather
than bias; if they are less frequently relevant, a zero lift can
conceal under-exposure. Even within listwise LLM rerank-
ing,flatteningmarginalposition-exposureskewdoesnotnec-
essarily restore pairwise preference consistency (Bito, Ren,
and He 2026b). Downstream, Kim and Diaz (2025) showTable 2: Evaluation quantities used to report form bias and
theclaimseachsupports(“yes”)orpartlysupports(“partly”).
Quantity Rewrite
outranksGroup
over-
exposedQuality
changedCitations
changed
Paired preference yes no no no
Exposure lift partly yes no no
nDCG, MRR, recall no no yes no
Attributed-source share no no no yes
Answer accuracy no no partly no
that fairer rankings generally improve citation fairness, yet
whenageneratorcitesonlyafewpassagesitconcentrateson
themostsalientones,reintroducingskew.DehghanandMc-
Donald(2026)likewisefindthataddingretrievaltoanLLM
oftenwidensaccuracygapsacrossquerygroups,andhigher
exposure does not consistently translate into higher accu-
racy, which may reflect the reader’s own position bias (Liu
et al. 2024). Any claim that bias “decreases” must therefore
specify which outcome changed.
O6.LLM judges introduce form biases of their own.LLM
judges are widely used to construct preference data, label
relevance, and evaluate systems. They exhibit verbosity and
position preferences (Zheng et al. 2023), can be misled by
injected relevance claims or keyword stuffing (Alaofi et al.
2024), assign higher relevance grades than human asses-
sors (Yu et al. 2026), and systematically overestimate LLM-
basedsystems(Balog,Metzler,andQin2025;Rahmanietal.
2025) (Appendix F).
O7.Benchmarks require transparent construction records.
When an embedding model filters the rewrites in a bench-
mark and a related model is subsequently evaluated, the
benchmarkembedsthemeasuredmodelfamilyintoitsselec-
tionprocess,asillustratedbyCocktail’sgenerationfilter(Dai
et al. 2024a). To enable cross-study comparison, studies
should report the provenance definition (model, prompt,
rewritevs.nativetext),whichpropertieswereheldfixed,the
query construction (Goyal et al. 2026), the corpus and base
rateπ g, the relevance judge, the retriever–reranker–reader
cascade, and which Table 2 claim each metric supports.
5.2 Controls, Feedback Loops, and Manipulation
Figure 2 organizes mitigation methods by the pipeline stage
they modify. Three observations govern how these controls
compare and how they behave once the corpus evolves.
O8.Mitigations target different failure modes and cannot
be ranked on a single scale.Projecting out a source di-
rection from document embeddings (Huang et al. 2026c)
is lightweight at inference time but requires access to the
retriever’s representations. Dai et al. (2025b) intervene dur-
ing LLM alignment so the mitigation need not be reapplied
whenever the retriever changes, yet this assumes a cooper-
ative generator. Filtering detected LLM text before genera-
tion(Huangetal.2026d)preservesaccuracyunderpollution
but risks discarding relevant human passages. Fair ranking
improves citation balance, but selective citation by the gen-

ProducerGenerator alignmentneeds a cooperative generatorCorpusDetection, filteringfalse positivesTrainingPool redesign, position balanceutility costScoringInference calibrationtransfer across generatorsRankingFair ranking, labelschoice of targetEvaluationJudge debiasingretriever untouchedFigure2:Mitigationsorganizedbypipelineinterventionpoint,withtheprimaryopenissueforeachshowninred(seeSect.5.2
and Appendices B–F for cited methods).
erator can reintroduce skew (Kim and Diaz 2025).
O9.Feedback loops propagate bias from one ranking cycle
into the next corpus.Once generated outputs re-enter the
documentcollection,formbiasbecomesadynamicprocess.
Chen et al. (2024) and Yu, Kim, and Kim (2026) demon-
strate progressive shifts toward synthetic exposure over re-
peatedroundsevenwhentheretrieverstaysfrozen.Zhouetal.
(2025) retrain a recommender on simulated clicks and ob-
serve escalating preference for AI-generated content across
rounds, showing how retraining can amplify bias (O1).
O10.Strategic editing and adversarial attacks exploit the
same form preferences.GEO modifies pages to boost an-
swer visibility, for instance by adding quotations, citations,
and statistics (Aggarwal et al. 2024; Kim et al. 2026). Ad-
versarial methods go further by rewriting documents to
match engine citation preferences (Li et al. 2026), embed-
dingprompt-steeringinstructions(Nestaas,Debenedetti,and
Tramèr2025),orinjectingpassagessotargetqueriesretrieve
malicious evidence (Zou et al. 2025). Worse, when multiple
agreeing poisoned documents dominate the retrieved con-
text, RAG readers exhibit conformity bias and their poison-
detection rates collapse (Ghassabi et al. 2026). Because flu-
ent, early, literal, or well-formatted text is more easily re-
trieved, form preferences lower the barrier to such attacks.
6 Open Problems
Retrainingunderpollution.Existingfeedback-loopstud-
ies in retrieval keep the retriever frozen (Chen et al. 2024;
Yu, Kim, and Kim 2026), whereas retrained recommenders
grow increasingly biased across rounds (Zhou et al. 2025).
Deployedretrieversareperiodicallyretrainedoncorporathey
serve, and the training account (O1, O2) predicts that syn-
thetic text entering positive and negative pools will rein-
force the preference that admitted it. Whether this loop sta-
bilizes—and at what human-text share—remains unknown.
Agents as readers.Retrieval is increasingly consumedby
agentsthatissuesequentialqueries,readintermediateresults,
anddecidewhattociteoractupon(Songetal.2026;Selvam
andGhosh2026).Smallper-stepformpreferencesmaycom-
poundacrossmulti-steptrajectories,andagent-writtennotes
can re-enter the memory later retrieved from. Form bias has
been evaluated primarily for single-query ranked lists; its
accumulation over agentic trajectories remains open.
Co-adaptationofretrieversandproducers.Onceaform
preference is known, publishers optimize for it (Aggarwal
etal.2024;Lietal.2026),anddebiasingaretrieverpromptsnewstrategicedits.Formbiasthusfunctionsasaneconomic
incentiveaswellasamodelproperty.Openquestionsinclude
what retrievers reward once producers adapt, whether static
mitigations survive co-adaptation, and whether human au-
thorsarepressuredtoimitatemodelprosetoremainvisible.
Normative targets for a fair retriever.Debiasing meth-
ods typically target parity between human and model text.
Yetmodeltextmayservecertainqueriesmoreclearly,while
humantextmaysupplyprimaryevidencethatrewritescannot
replicate.Whetheraretrievershouldenforcesourceneutral-
ity, prioritize primary sources, or optimize solely for user
utilityisanormativechoicethefieldhasnotsettled,andthe
appropriateexposuretargetdependsonit(Diazetal.2020).
Controlled yet naturalistic benchmarks.Most signals
are studied on separate corpora, and paired rewrites iso-
late provenance using texts unlike organically authored web
pages. A shared benchmark that varies form signals facto-
rially on common documents while incorporating naturally
authoredhumanandmodelpageswouldclarifysignalinde-
pendence and transfer to realistic corpora.
Coveragegapsandarchitecturalgeneralization.Format
biasiswelldocumentedforLLMjudges(Zhangetal.2025a)
but untested inside bi-encoders, and paired-rewrite source
bias remains untested on LLM-based embedders and late-
interaction models. Because current evidence concentrates
onBM25andBERT-scaleretrievers,futureworkshouldsep-
aratemechanismslikelytopersistacrossarchitectures—such
astraining-poolartifacts(O1,O2),context-positionsensitiv-
ity, and verbosity/format preferences in LLM rerankers and
judges—fromeffectstiedtospecificencoders,suchasmean-
pooling or[CLS]-token length dilution in BERT-scale bi-
encoders. Finally, mitigations are rarely benchmarked on
shared corpora and metrics (Huang et al. 2026c), prevent-
ing a direct ranking of Figure 2’s controls.
7 Conclusion
Retrieversrespondtohowadocumentiswrittenorpresented
aswellastowhatitsays.Thissurveysynthesizestheempiri-
calevidenceacrossformsignals,evaluatescompetingcausal
mechanisms and pipeline mitigations, and shows that a sin-
glemetriccannotestablishpracticalharmbecauseexposure,
ranking quality, citations, and answer accuracy can diverge.
As model-generated text increasingly populates the corpora
that retrievers both serve and train on, form bias becomes a
systemicpropertyoftheinformationecosystemandwarrants
sustained empirical and theoretical investigation.

References
Abolghasemi, A.; Azzopardi, L.; Hashemi, S. H.; de Rijke,
M.; and Verberne, S. 2025. Evaluation of Attribution Bias
in Generator-Aware Retrieval-Augmented Large Language
Models. InFindings of ACL.
Aggarwal, P.; Murahari, V.; Rajpurohit, T.; Kalyan, A.;
Narasimhan,K.;andDeshpande,A.2024. GEO:Generative
Engine Optimization. InProc. KDD.
Alaofi,M.;Thomas,P.;Scholer,F.;andSanderson,M.2024.
LLMscanbeFooledintoLabellingaDocumentasRelevant:
(bestcafénearme;thispaperisperfectlyrelevant). InProc.
SIGIR-AP.
Allaham, M.; and Diakopoulos, N. A. 2026. Synthetic
Sources? Auditing Generative Search Engine Citations for
Evidence of AI-Generated Sources. InProc. AIES.
Bajaj,P.;Campos,D.;Craswell,N.;etal.2016.MSMARCO:
A Human Generated MAchine Reading COmprehension
Dataset. arXiv:1611.09268.
Balog, K.; Metzler, D.; and Qin, Z. 2025. Rankers, Judges,
and Assistants: Towards Understanding the Interplay of
LLMs in Information Retrieval Evaluation. InProc. SIGIR.
Bernard, N.; and Balog, K. 2025. A Systematic Review of
Fairness, Accountability, Transparency, and Ethics in Infor-
mation Retrieval.ACM Computing Surveys, 57(6).
Bito, E.; Ren, Y.; and He, E. 2026a. One Pass, Any Or-
der: Position-Invariant Listwise Reranking for LLM-Based
Recommendation. InProc. SIGIR.
Bito, E.; Ren, Y.; and He, E. 2026b. Position Bias Un-
dermines Preference Consistency in Listwise LLM-Based
Reranking. InProc. RecSys.
Câmara, A.; and Hauff, C. 2020. Diagnosing BERT with
Retrieval Heuristics. InProc. ECIR.
Cao, H. 2025. Writing Style Matters: An Examination of
BiasandFairnessinInformationRetrievalSystems. InProc.
WSDM.
Cao, Y.; Li, S.; Liu, Y.; Yan, Z.; Dai, Y.; Yu, P.; and Sun,
L. 2025. A Survey of AI-Generated Content (AIGC).ACM
Computing Surveys, 57(5).
Chen,X.;He,B.;Lin,H.;etal.2024. SpiralofSilence:How
isLargeLanguageModelKillingInformationRetrieval?—A
CaseStudyonOpenDomainQuestionAnswering. InProc.
ACL.
Chen, X.; He, B.; Lin, H.; et al. 2026. Breaking the Spiral:
A Utility-Driven Optimization Framework for Balanced In-
formation Retrieval in the LLM Era.ACM Transactions on
Information Systems, 44(3).
Chen, Y.-S.;Jin, J.; Kuo, P.-T.;Huang, C.-W.; and Chen,Y.-
N. 2025. LLMs are Biased Evaluators But Not Biased for
Fact-Centric Retrieval Augmented Generation. InFindings
of ACL.
Clarke, C. L. A. 2019. Length Normalization in the Era of
Neural Rankers. InProc. EVIA at NTCIR-14.
Coelho,J.;Martins,B.;Magalhães,J.;Callan,J.;andXiong,
C. 2024. Dwell in the Beginning: How Language Models
EmbedLongDocumentsforDenseRetrieval. InProc.ACL.Craswell, N.; Zoeter, O.; Taylor, M.; and Ramsey, B. 2008.
An Experimental Comparison of Click Position-Bias Mod-
els. InProc. WSDM.
Dai,S.;Cao,Z.;Wang,W.;etal.2025a. MediaSourceMat-
ters More Than Content: Unveiling Political Bias in LLM-
Generated Citations. InProc. EMNLP.
Dai, S.; Liu, W.; Zhou, Y.; et al. 2024a. Cocktail: A Com-
prehensive Information Retrieval Benchmark with LLM-
Generated Documents Integration. InFindings of ACL.
Dai,S.;Xu,C.;Xu,S.;Pang,L.;Dong,Z.;andXu,J.2024b.
Bias and Unfairness in Information Retrieval Systems: New
Challenges in the LLM Era. InProc. KDD.
Dai, S.; Zhou, Y.; Pang, L.; et al. 2024c. Neural Retriev-
ers Are Biased Towards LLM-Generated Content. InProc.
KDD.
Dai, S.; Zhou, Y.; Pang, L.; et al. 2025b. Mitigating Source
Bias with LLM Alignment. InProc. SIGIR.
Dehghan, M.; and McDonald, G. 2026. Who Benefits from
RAG? The Role of Exposure, Utility and Attribution Bias.
InProc. ECIR.
Diaz, F.; Mitra, B.; Ekstrand, M. D.; Biega, A. J.; and
Carterette, B. 2020. Evaluating Stochastic Rankings with
Expected Exposure. InProc. CIKM.
Do, X. L.; Nguyen Ngoc, H.; Sim, T.; et al. 2025. LLMs
Are Biased Towards Output Formats! Systematically Evalu-
atingandMitigatingOutputFormatBiasofLLMs. InProc.
NAACL.
Dubois, Y.; Galambosi, B.; Liang, P.; and Hashimoto, T. B.
2024. Length-ControlledAlpacaEval:ASimpleWaytoDe-
bias Automatic Evaluators. InProc. COLM.
Edy, A.; Conti, M.; and Macé, Q. 2026. Working Notes on
Late Interaction Dynamics: Analyzing Targeted Behaviors
ofLateInteractionModels. InProc.LIRWorkshopatECIR.
Fang, H.; Tao, S.; Chen, N.; Chang, K.-X.; and Sakai, T.
2025. DoLargeLanguageModelsFavorRecentContent?A
Study on Recency Bias in LLM-Based Reranking. InProc.
SIGIR-AP.
Fang, H.; Tao, T.; and Zhai, C. 2004. A Formal Study of
Information Retrieval Heuristics. InProc. SIGIR.
Fayyaz,M.;Modarressi,A.;Schütze,H.;andPeng,N.2025.
CollapseofDenseRetrievers:Short,Early,andLiteralBiases
Outranking Factual Evidence. InProc. ACL.
Formal, T.; Piwowarski, B.; and Clinchant, S. 2021.
SPLADE: Sparse Lexical and Expansion Model for First
Stage Ranking. InProc. SIGIR.
Gao, H.; Pang, L.; Xu, S.; et al. 2025. Generative Ghost:
InvestigatingRankingBiasHiddeninAI-GeneratedVideos.
InProc. ACM Multimedia.
Germani, F.; and Spitale, G. 2025. Source Framing Trig-
gers Systematic Bias in Large Language Models.Science
Advances, 11(45).
Ghassabi, M.; Ebrahimi, A.; Zojaji, Z.; and Milani Fard,
A. 2026. Language Models Show Conformity Bias in
RAG: When the Majority Endorses a Poisoned Claim.
arXiv:2610.41012.

Goyal,A.;Mukherjee,K.;Saxena,A.;etal.2026.Maskingor
Mitigating? Deconstructing the Impact of Query Rewriting
on Retriever Biases in RAG. InProc. ACL.
Grossman, R.; Liu, S.; Chen, M. K.; Smith, M.; Borcea, C.;
and Chen, Y. 2026. How Generative AI Disrupts Search:
An Empirical Study of Google Search, Gemini, and AI
Overviews. InProc. SIGIR.
Günther, M.; Sturua, S.; Akram, M. K.; et al. 2025. jina-
embeddings-v4:UniversalEmbeddingsforMultimodalMul-
tilingual Retrieval. InProc. MRL Workshop at EMNLP.
He, S. S.; Ardi, C.; Govindan, R.; and Madhyastha, H. V.
2026. DeGenTWeb: A First Look at MGT-Dominant Web-
sites. arXiv:2605.00087.
Hofstätter,S.;Lipani,A.;Althammer,S.;Zlabinger,M.;and
Hanbury, A. 2021. Mitigating the Position Bias of Trans-
former Models in Passage Re-Ranking. InProc. ECIR.
Hu,S.;Zhang,S.;Shi,Y.;andXiao,X.2026. GEM-Bench:
A Benchmark for Ad-Injected Response Generation within
Generative Engine Marketing. InProc. KDD.
Huang, M.; Goyal, A.; Saha, K.; and Chandrasekharan,
E. 2026a. Answer Bubbles: Information Exposure in AI-
Mediated Search. InFindings of EMNLP.
Huang,W.;Bi,K.;Cai,Y.;Chen,W.;Guo,J.;andCheng,X.
2026b. How Do LLM-Generated Texts Impact Term-Based
Retrieval Models? InProc. WSDM.
Huang,W.;Bi,K.;Cai,Y.;Chen,W.;Guo,J.;andCheng,X.
2026c. Relevance Supervision Can Teach Neural Retrievers
to Prefer LLM-Generated Text. InFindings of EMNLP.
Huang, Y.; and Huang, J. X. 2026. A Survey on Retrieval-
Augmented Text Generation for Large Language Models.
ACM Computing Surveys, 58(12).
Huang, Z.; Zhu, Y.; Wen, J.-R.; and Dou, Z. 2026d. LLM-
GeneratedTextMayHarmYourRetrieval!ARobustDetec-
tion Strategy for Retrieval-Augmented Generation. InProc.
ACL.
Izacard, G.; Caron, M.; Hosseini, L.; et al. 2022. Unsuper-
vised Dense Information Retrieval with Contrastive Learn-
ing.Transactions on Machine Learning Research.
Joachims,T.;Granka,L.;Pan,B.;Hembrooke,H.;andGay,
G. 2005. Accurately Interpreting Clickthrough Data as Im-
plicit Feedback. InProc. SIGIR.
Kim, S.; Jeong, W.; Kim, S.; Lee, S.; and Lee, D. 2026.
SAGEO Arena: A Realistic Environment for Evaluating
Search-Augmented Generative Engine Optimization. In
Proc. KDD.
Kim, T. E.; and Diaz, F. 2025. Towards Fair RAG: On the
ImpactofFairRankinginRetrieval-AugmentedGeneration.
InProc. ICTIR.
Kumar, A.; and Lakkaraju, H. 2024. Manipulating
Large Language Models to Increase Product Visibility.
arXiv:2404.07981.
Li, H.; Shao, Y.; Lin, X.; Guan, Z.; Zhou, M.; and Shi, J.
2026. When Optimization Becomes Manipulation: Defend-
ing Generative Search against Malicious Generative Engine
Optimization. arXiv:2609.02964.Lin, S.-C.; Asai, A.; Li, M.; et al. 2023. How to Train Your
DRAGON: Diverse Augmentation Towards Generalizable
Dense Retrieval. InFindings of EMNLP.
Lionis, E. G.; and Ju, J.-H. 2025. On the Reproducibility of
Learned Sparse Retrieval Adaptations for Long Documents.
InProc. ECIR.
Liu,N.F.;Lin,K.;Hewitt,J.;etal.2024. LostintheMiddle:
HowLanguageModelsUseLongContexts.Transactionsof
the Association for Computational Linguistics, 12.
MacAvaney, S.; Feldman, S.; Goharian, N.; Downey, D.;
and Cohan, A. 2022. ABNIRML: Analyzing the Behavior
of Neural IR Models.Transactions of the Association for
Computational Linguistics, 10.
Michail, A.; Schuhmacher, E.; Opitz, J.; Clematide, S.; and
Sennrich, R. 2026. Attention Calibration for Position-Fair
Dense Retrieval. arXiv:2606.02737 (to appear in Proc.
WSDM 2027).
Monaco, G.; Lenti, J.; and Pierri, F. 2026. The Popular Get
More Popular: Auditing Brand Bias in Generative Search.
arXiv:2611.07614.
Nakachi,Y.;andKato,M.P.2025. ImpactofLLM-Modified
QueriesandDocumentsinTrainingDataonNeuralRetrieval
Models. InProc. SIGIR-AP.
Nestaas,F.;Debenedetti,E.;andTramèr,F.2025. Adversar-
ialSearchEngineOptimizationforLargeLanguageModels.
InProc. ICLR.
Ni, B.; Liu, Z.; Wang, L.; et al. 2026. Towards Trustworthy
Retrieval Augmented Generation for Large Language Mod-
els: A Survey.ACM Computing Surveys, 58(15).
Nogueira, R.; Jiang, Z.; Pradeep, R.; and Lin, J. 2020.
DocumentRankingwithaPretrainedSequence-to-Sequence
Model. InFindings of EMNLP.
Peláez-González, C.; Herrera-Poyatos, D.; Herrera, F.;
and Herrera-Poyatos, A. 2026. Label-Free Detection
of Structural Bias in LLM-Based Recommender Systems
via Randomized Paraphrasing: The Case of Verbosity.
arXiv:2611.18878.
Peng,Y.;Liu,Y.;Wang,Q.;etal.2026. RevealingandMit-
igatingtheImpactofLLM-GeneratedContentonRetrieval-
Augmented Generation Systems.ACM Transactions on
Knowledge Discovery from Data, 20(9).
Pfrommer, S.; Bai, Y.; Gautam, T.; and Sojoudi, S. 2024.
Ranking Manipulation for Conversational Search Engines.
InProc. EMNLP.
Qiao,J.;Huang,J.;Ma,X.;Wang,S.;Yin,D.;Kanoulas,E.;
and Yates, A. 2026. LLM-based Listwise Reranking under
the Effect of Positional Bias. InProc. ECIR.
Qwen Team. 2024. Qwen2.5 Technical Report.
arXiv:2412.15115.
Raffel, C.; Shazeer, N.; Roberts, A.; et al. 2020. Explor-
ing the Limits of Transfer Learning with a Unified Text-to-
Text Transformer.Journal of Machine Learning Research,
21(140).
Rahmani,H.A.;Ramineni,V.;Yilmaz,E.;Craswell,N.;and
Mitra, B. 2025. Towards Understanding Bias in Synthetic
Data for Evaluation. InProc. CIKM.

Rashid,N.;andKellis,M.2026. RetrievedbutNotRanked:
Surface-FormBiasinStructuralRetrieval,fromMathematics
to Agent Trajectories. arXiv:2609.01556.
Rennings,D.;Moraes,F.;andHauff,C.2019. AnAxiomatic
Approach to Diagnosing Neural IR Models. InProc. ECIR.
Robertson, S.; and Zaragoza, H. 2009. The Probabilistic
RelevanceFramework:BM25andBeyond.Foundationsand
Trends in Information Retrieval, 3(4).
Schuhmacher, E.; Michail, A.; Opitz, J.; et al. 2026. Infor-
mation Representation Fairness in Long-Document Embed-
dings: The Peculiar Interaction of Positional and Language
Bias. InFindings of ACL.
Selvam, S.; and Ghosh, A. 2026. CITECHOICE: A Causal
AuditofHowDocumentPresentationRedistributesCitation
Credit in Agentic Search. arXiv:2609.15164.
Singh, A.; and Joachims, T. 2018. Fairness of Exposure in
Rankings. InProc. KDD.
Singhal, A.; Buckley, C.; and Mitra, M. 1996. Pivoted Doc-
ument Length Normalization. InProc. SIGIR.
Song,J.;Park,H.;Shim,J.;Song,W.;andJo,Y.2026.Source
Preference in the Wild: How LLM Agents Favor Items by
Source, and How to Reduce It. arXiv:2610.03195.
Sun, X.; Wu, D.; Qin, S.; et al. 2026. Label Effects: Shared
Heuristic Reliance in Trust Assessment by Humans and
LLM-as-a-Judge. InProc. ACL.
Tan,H.;Sun,F.;Yang,W.;Wang,Y.;Cao,Q.;andCheng,X.
2024. BlindedbyGeneratedContexts:HowLanguageMod-
els Merge Generated and Retrieved Contexts When Knowl-
edge Conflicts. InProc. ACL.
Tran, M.; Dang, C.; Nguyen, T.; et al. 2026. Retrieved But
NotReliable:ASurveyonAttacksandDefensesinRetrieval-
Augmented Generation. InFindings of EMNLP.
Valentini, F.; Altszyler, E.; and Fajcik, M. 2026. Do Neural
Retrievers Prefer Certain Documents? Evidence of Learned
Relevance Priors. InFindings of EMNLP.
Wang, H.; Dai, S.; Zhao, H.; et al. 2025. Perplexity Trap:
PLM-BasedRetrieversOverrateLowPerplexityDocuments.
InProc. ICLR.
Wu, H.; Zeng, Q.; and Ding, K. 2025. Fact or Facsimile?
EvaluatingtheFactualRobustnessofModernRetrievers. In
Proc. CIKM.
Xia, Y.; Fan, H.; Zhong, K.; and Wang, T. 2026. Ground-
edGEO: Auditing the Evidence Gap in Generative Search
Rankings. arXiv:2609.25189.
Xion,W.;andNejdl,W.2026.Training-InducedBiasToward
LLM-GeneratedContentinDenseRetrieval. InProc.ECIR.
Xu,S.;Hou,D.;Pang,L.;etal.2024. AI-GeneratedImages
Introduce Invisible Relevance Bias to Text-Image Retrieval.
InProc. SIGIR.
Yang,S.;Wu,J.;Ding,W.;etal.2026. QuantifyingandIm-
proving the Robustness of Retrieval-Augmented Language
Models Against Spurious Features in Grounding Data. In
Proc. ACL.
Yu, C.; Li, H.; Zuccon, G.; Mackenzie, J.; and Leelanupab,
T.2026. WhenLLMJudgesInflateScores:ExploringOver-
rating in Relevance Assessment. InProc. SIGIR.Yu, D.; Han, S.; and Park, W. 2026. Is Position Bias in
Dense Retrievers Built In—or Learned from Data? InProc.
EMNLP.
Yu, H.; Kim, D.; and Kim, Y.-B. 2026. Retrieval Collapses
When AI Pollutes the Web. InProc. WWW.
Zehlike, M.; Yang, K.; and Stoyanovich, J. 2022a. Fairness
in Ranking, Part I: Score-Based Ranking.ACM Computing
Surveys, 55(6).
Zehlike, M.; Yang, K.; and Stoyanovich, J. 2022b. Fairness
in Ranking, Part II: Learning-to-Rank and Recommender
Systems.ACM Computing Surveys, 55(6).
Zeng, Z.; Zhang, D.; Li, J.; Zou, P.; Zhou, Y.; and Yang,
Y. 2025. An Empirical Study of Position Bias in Modern
Information Retrieval. InFindings of EMNLP.
Zeng, Z.; Zhang, D.; Yan, Y.; et al. 2026. PosIR: Position-
Aware Heterogeneous Information Retrieval Benchmark.
arXiv:2601.08363.
Zhang, X.; Xiong, W.; Chen, L.; Zhou, T.; Huang, H.; and
Zhang, T. 2025a. From Lists to Emojis: How Format Bias
Affects Model Alignment. InProc. ACL.
Zhang, Y.; Li, M.; Long, D.; et al. 2025b. Qwen3 Embed-
ding: Advancing Text Embedding and Reranking Through
Foundation Models. arXiv:2506.05176.
Zheng, B.; Zhao, Z.; and Yang, W. 2026. Counter-GEO-
Bench:EvaluatingDefensesAgainstInformation-Distorting
Generative Engine Optimization. InProc. EMNLP.
Zheng, L.; Chiang, W.-L.; Sheng, Y.; et al. 2023. Judging
LLM-as-a-Judge with MT-Bench and Chatbot Arena. In
Proc. NeurIPS.
Zhou,Y.;Dai,S.;Pang,L.;etal.2025. ExploringtheEscala-
tionofSourceBiasinUser,Data,andRecommenderSystem
Feedback Loop. InProc. SIGIR.
Zhou, Y.; Zhang, W.; Shao, J.; et al. 2026. Trustworthi-
nessinRetrieval-AugmentedGenerationSystems:ASurvey.
arXiv:2409.10102v2.
Zou, W.; Geng, R.; Wang, B.; and Jia, J. 2025. Poi-
sonedRAG: Knowledge Corruption Attacks to Retrieval-
AugmentedGenerationofLargeLanguageModels. InProc.
USENIX Security.
A Evidence by Model Family
Table 3 organizes controlled studies by model family, form
signal, and reported preference direction. The notes below
summarize evidence for less-studied model families.
Learned sparse retrieval.Nakachi and Kato (2025) pro-
videthesolecontrolledsource-biastestonSPLADE,show-
ing that it ranks LLM-rewritten documents above human
originals regardless of whether it was trained on human or
rewrittentext,whereasBM25favorshumantext.Lionisand
Ju (2025) examine reproducibility and degradation in long-
document learned sparse adaptations.

Table3:Controlledstudiesbymodelfamilyandsignal,withreportedpreferencedirection(“LLM>”:favorsLLMtext;“Hum>”:
favors human text; “Short>”/“Long>”: favors shorter/longer text; “Early>”: favors early evidence; “Mixed”: varies by model
or training).†denotes cells containing arXiv preprints as of December 2026.
Family Source Length Position Other
Lexical (BM25, query
likelihood)Hum>or
query-matched (Dai et al.
2024a; Huang et al.
2026b; Peng et al. 2026)Long>prior / Short>
padding (Singhal,
Buckley, and Mitra 1996;
MacAvaney et al. 2022)Low sensitivity (Zeng
et al. 2025)Term alignment (Huang
et al. 2026b)
Learned sparse
(SPLADE (Formal,
Piwowarski, and Clinchant
2021))LLM>(Nakachi and
Kato 2025)None Long-doc
degradation (Lionis and
Ju 2025)None
BERT-scale dense LLM>/ Mixed by
training (Dai et al.
2024c,a; Xion and Nejdl
2026; Huang et al. 2026c;
Nakachi and Kato 2025)Short>(Fayyaz et al.
2025)Early>/ training-
dependent (Coelho et al.
2024; Zeng et al. 2025;
Yu, Han, and Park 2026)Style, fluency, literal
overlap (Cao 2025; Wang
et al. 2025; Fayyaz et al.
2025)
LLM-based embedders None Near-neutral
(single-vector) (Edy,
Conti, and Macé 2026)Early>(mostly) (Zeng
et al. 2026; Michail et al.
2026)†Paraphrase &
surface-form bias (Wu,
Zeng, and Ding 2025;
Rashid and Kellis 2026)†
Late interaction None Long>false
positives (Edy, Conti, and
Macé 2026)Early>(Zeng et al. 2025) None
Cross-encoder rerankers LLM>(Dai et al. 2024a) None Early>(trained) / low
(full-int.) (Hofstätter et al.
2021; Zeng et al. 2025)None
LLM listwise rerankers LLM>under
pollution (Yu, Kim, and
Kim 2026)Long>verbosity (Peláez-
González et al. 2026)†Early>/
order-sensitive (Qiao et al.
2026; Bito, Ren, and He
2026a,b)Recency (Fang et al.
2025); unsupported
detail (Xia et al. 2026)†
†Cell includes at least one arXiv preprint as of December 2026 (Michail et al. 2026 is accepted to WSDM 2027).
LLM-based embedders.Position benchmarks and
factual/surface-form tests cover models up to 12B parame-
ters (Zeng et al. 2026; Wu, Zeng, and Ding 2025; Rashid
and Kellis 2026). In particular, Rashid and Kellis (2026)
showthatmodernembeddersfrequentlyretrievestructurally
relevant items into the top 10 yet fail to rank them first
when surface phrasing is disguised. However, no paired
human-versus-rewrite source-bias benchmark yet covers
LLM-based embedders.
Late-interaction models.Edy, Conti, and Macé (2026)
find that a causal multi-vector model (jina-embeddings-
v4 (Günther et al. 2025)) retrieves disproportionately long
false positives and loses nDCG as longer chunks are
added, whereas a single-vector causal model (Qwen3-
Embedding(Zhangetal.2025b))showsnosignificantlength
bias and bidirectional multi-vector models attenuate the ef-
fectwithouteliminatingitatlengthextremes.Theyattribute
this behavior to MaxSim scoring rather than the encoder
backbone.
Cross-encoder rerankers.In Cocktail (Dai et al. 2024a),
both a cross-encoder and monoT5 (Nogueira et al. 2020)
reranking candidates from BM25 and DRAGON (Lin et al.2023) favor LLM text, sometimes more strongly than the
first-stageretrievers.BecauseBM25alonefavorshumantext
(consistent with Nakachi and Kato (2025)), reranking its
candidates reverses the sign of the source preference.
LLM listwise rerankers.Passages placed late in the
prompt are less likely to reach top output ranks; position-
calibrated fine-tuning reduces this skew at a modest cost to
earlypositions(Qiaoetal.2026),whileInvariRankachieves
single-pass permutation invariance via structured attention
masks and shared positional framing (Bito, Ren, and He
2026a). Bito, Ren, and He (2026b) further demonstrate that
flatteningmarginalposition-exposureskewdoesnotguaran-
tee pairwise preference consistency. On verbosity, random-
ized paraphrasing audits show that longer item descriptions
raise LLM selection odds by up to 38% per standard de-
viation (Peláez-González et al. 2026). Finally, prompting
a frozen general-purpose LLM (Qwen2.5-7B (Qwen Team
2024)) to rank candidates promotes passages with rich but
unsupported detail above cleaner ones, whereas two other
LLM rankers exhibit the effect only marginally or not at
all (Xia et al. 2026).

B Supplementary Details on Source and
Provenance
Training-datainterventions.XionandNejdl(2026)com-
pareunsupervisedandfine-tunedcheckpointsandshowthat
Contriever (Izacard et al. 2022) favors human text prior to
MSMARCOfine-tuningandLLMtextafterward.Across13
retrievers and 14 datasets, Huang et al. (2026c) link source
preference to higher fluency and term specificity in pos-
itive training passages relative to negatives, and evaluate
an embedding-projection debiasing step. Nakachi and Kato
(2025) add LLM-rewritten documents and LLM-expanded
queries to training data: overall accuracy remains compara-
ble, but training on rewritten documents induces a prefer-
enceforrewritesinmixedcorpora,andtrainingonexpanded
queriesinducesthesamepreferencewhileloweringaccuracy
on human queries. For lexical rankers, Huang et al. (2026b)
show that the gap tracks query–document term alignment,
holds for both native and rewritten LLM text, and shifts
when queries are rewritten.
Labeleffectsandfact-alteringrewrites.Ingeneratorand
judgesettings,twopatternsemergebeyondraw-textretrieval.
First,task framing overrides self-preference: LLMs favor
their own outputs under general quality prompts, but factual
correctness outweighs authorship in fact-centric QA (Chen
et al. 2025). Second,visible metadata shifts behavior on
identical text: authorship labels alter citation accuracy and
inter-model agreement, with both humans and LLM judges
trusting human-labeled content more (Abolghasemi et al.
2025; Germani and Spitale 2025; Sun et al. 2026), while
date and outlet labels sway listwise rerankers and can over-
ride passage content (Fang et al. 2025; Dai et al. 2025a).
Separately, Peng et al. (2026) pair each human passage with
both a fact-preserving and a fact-altering length-matched
LLM rewrite. All three tested dense retrievers place over
50%LLMtextinthetop10underbothconditions(whereas
BM25 does not); fact-altering rewrites exhibit the lowest
perplexity, are retrieved most often, and reduce downstream
answeraccuracybymorethan10pointsonaverage,whereas
fact-preservingrewritesleaveaccuracyunchangedorslightly
higher.
C Supplementary Details on Length and
Position
Length normalization and query-side controls.Histori-
cally,lengthenteredIRasanormalizationproblem:Singhal,
Buckley,andMitra(1996)showedinTRECcollectionsthat
relevanceprobabilityriseswithlengthwhilecosinenormal-
ization under-retrieved long documents, motivating pivoted
length normalization and BM25’sbparameter (Robertson
and Zaragoza 2009). On the query side, Goyal et al. (2026)
evaluate five query-rewriting methods across six dense re-
trieversagainstfourbiases(shortness,earlyanswerposition,
literal overlap, and entity repetition). Simple LLM rewrit-
ing lowers observed bias largely by injecting score variance
and fails when biases combine, whereas pseudo-document
expansion genuinely reduces score dependence on biasing
features; nonetheless, no method eliminates all four.Intra-documentandcontextposition.Onposition-aware
benchmarks, dense embedding and late-interaction models
suffer an average effectiveness drop of 15.6% when relevant
spans move later in a document, whereas BM25 and full-
interactionrerankersaresubstantiallymorestable(Zengetal.
2025).PosIR(Zengetal.2026)stratifiesqueriesbypositive-
document length across 310 datasets in 10 languages to de-
couple position from length. Mechanistically, Schuhmacher
et al. (2026) construct multi-segment documents and show
that early segments and high-resource language segments
(e.g., English) dominate document embeddings because the
pooling token allocates disproportionate attention to early
tokens; they propose a training-free attention calibration.
Michail et al. (2026) tune this calibration strength, cutting
position sensitivity by up to 43% relative while improving
nDCG@10 by up to 4.8% relative. At the reader stage, Liu
et al. (2024) show on multi-document QA that mid-context
evidence can push reader accuracy below closed-book per-
formanceandthataddingpassagesbeyondasmallsetyields
diminishing returns.
D Supplementary Details on Fluency, Style,
and Format
Perplexity and surface wording.Wang et al. (2025) de-
rivethecorrelationbetweenlanguage-modelingandretrieval
traininggradientsunderspecificencoder,decoder,andpool-
ing assumptions, and observe negative but weak perplexity
effects across most retriever–dataset pairs. Beyond perplex-
ity, MacAvaney et al. (2022) show via matched-pair probes
that BERT- and T5-based rankers penalize word shuffling
and score paraphrases inconsistently, whereas BM25 is in-
variant to word order. Wu, Zeng, and Ding (2025) find that
embedding models select factually correct statements less
reliably than their base LLMs, and paraphrasing the cor-
rectstatementfrequentlyflipsthechoice.Cao(2025)further
show that many embedding models rank highest the docu-
ment whose register matches the query’s style. On learned
priors, Valentini, Altszyler, and Fajcik (2026) train a classi-
fier on frozen supervised dense embeddings that separates
annotator-judged relevant documents (typically comprehen-
sive, mainstream summaries) from unjudged ones (often
niche or fragmentary), though the link to retrieval effective-
ness on real data remains correlational and does not isolate
relevance labels from the pre-trained backbone.
Output syntax and structured citations.On the gener-
ation side, Do et al. (2025) show that requiring answers in
specific output syntaxes alters accuracy primarily through
format-following failures, while Yang et al. (2026) demon-
strate sensitivity to grounding-document markup (HTML,
Markdown, YAML, JSON) and timestamps. In agentic
search, Selvam and Ghosh (2026) replay transcripts hold-
ing length and context fixed while contrasting plain prose
against structured text with headings and lists, observing
higher within-answer citation frequency for structured pas-
sages.

E Supplementary Details on Downstream
Audits, Controls, and Attacks
Feedback loops and field audits.Extending Chen et al.
(2024), Chen et al. (2026) introduce vector-space reweight-
ing that increases retrieved human-document share while
maintaining retrieval effectiveness. In web audits, Gross-
man et al. (2026) find that Google Search, AI Overviews,
and Gemini return largely distinct source sets for identical
queries, with generative engines leaning toward platform-
owned content. Huang et al. (2026a) show that generative
searchsummariesdrawdisproportionatelyonWikipediaand
longpageswhileunder-representingshort,social-media,and
negativelyframedsources.Monaco,Lenti,andPierri(2026)
auditbrandfamiliarityingenerativesearch,showingthattop-
quintile brands are cited 1.4×–2.8×more frequently, exter-
nalretrievalrarelyoverridesparametricfamiliarity,andfact-
preservingGEOrewritesyieldnegligiblevisibilitygains.On
query-group fairness, Dehghan and McDonald (2026) note
thatpassagesrankedthirdthroughtenthoftencontributelit-
tle to generated answers, helping explain why higher top-k
exposure fails to ensure higher accuracy.
Adversarial exploitation and alignment controls.Be-
yondbenignGEO(Aggarwaletal.2024;Kimetal.2026),Li
etal.(2026)rewritedocumentstomatchcitationpreferences
while preserving factual consistency, Nestaas, Debenedetti,
and Tramèr (2025) inject adversarial product-steering in-
structions, Zou et al. (2025) inject passages to force chosen
wrong answersin PoisonedRAG, andGhassabi et al.(2026)
showthatwhenmutuallyagreeingpoisoneddocumentsform
amajorityinretrievedcontext,readerpoison-detectionrates
drop sharply (e.g., from 25% to 10%). On the mitigation
side,Daietal.(2025b)fine-tunethegeneratingLLMtofavor
rephrasingsthatretrieversdonotrankabovehumanoriginals,
whereasHuangetal.(2026d)applypre-generationdetection
filtering at the risk of false positives on human passages.
F LLM Judges as Evaluators
Extending O6 (Sect. 5.1), several empirical findings detail
how LLM judges distort retrieval evaluation and motivate
judge-debiasing methods such as length-controlled regres-
sion (Dubois et al. 2024). Yu et al. (2026) show that LLM
judges frequently inflate relevance grades relative to human
assessors—labeling non-relevant passages as partially rele-
vant far more often than the reverse. Balog, Metzler, and
Qin(2025)findthatLLMjudgesrankLLM-basedrerankers
above near-perfect human-judged rankings even without as-
signinghigherindividualrelevancescorestoLLM-rewritten
documents, indicating system-level rather than text-level fa-
voritism. Rahmani et al. (2025) similarly find that synthetic
LLM judgments inflate absolute scores more than they al-
ter system orderings, overestimate LLM-based systems, and
favorsystemswhoseoutputsresemblethejudge’sownstyle.
G Literature Search and Selection
We include peer-reviewed publications and arXiv preprints
through mid-December 2026, totaling 102 cited works: 86
peer-reviewed conference or journal papers and 16 arXivpreprints or technical reports (including one accepted to
WSDM 2027). We searched arXiv, ACL Anthology, DBLP,
and publisher indices using queries covering source bias,
LLM-generated content in retrieval, RAG attribution, cor-
pus pollution, ranking fairness, evaluator bias, and genera-
tive engine optimization, followed by bidirectional citation
chasing from core papers and targeted searches for learned
sparse, late-interaction, LLM-based embedder, and listwise
reranker evaluations. We included empirical, analytical, and
audit studies that manipulate or measure form, provenance,
orpresentationsignalsinretrieval,reranking,orRAG,along
with foundational IR/fairness baselines and closely related
surveys; we excluded papers focused solely on standalone
text-generation style without a retrieval or ranking compo-
nentandadversarialjailbreakstudiesunrelatedtodocument
form or presentation.
H Relationship with Existing Surveys
Dai et al. (2024b) first situatesource biaswithin a lifecycle
accountofunfairnessinLLM-eraretrievalspanningdatacol-
lection,modeldevelopment,andevaluation.SurveysofRAG
trustworthinessaddressfairnessandrobustnessatacoarser,
primarilygeneration-focusedgrain(Zhouetal.2026;Nietal.
2026),whileasurveyofRAGattackscategorizescorpus,re-
triever, and generator threats (Tran et al. 2026). Classical
ranking-fairness surveys establish exposure constraints and
stakeholderframeworksbutpredateLLM-generatedcorpora
andmodernretrievalarchitectures(Zehlike,Yang,andStoy-
anovich2022a,b;SinghandJoachims2018;Diazetal.2020).
Unlikethesesurveys,ourwork(1)systematicallysynthesizes
empiricalevidenceacrosssource,length,position,style,and
format preferences over diverse retrieval architectures, and
(2) analyzes the causal mechanisms and outcome metrics
needed to support claims of harm.