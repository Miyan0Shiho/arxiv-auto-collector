# CA-RAG: Constraint-Aligned Retrieval for Structurally Faithful Long-Form Generation

**Authors**: Vimal Kumar Kumar, Meghana Kshirsagar, Conor Ryan

**Published**: 2026-11-24 22:18:26

**PDF URL**: [https://arxiv.org/pdf/2611.33497v1](https://arxiv.org/pdf/2611.33497v1)

## Abstract
Retrieval-augmented generation (RAG) typically optimises evidence selection for semantic relevance, whereas compliance-sensitive long-form generation also requires evidence supporting explicit structural obligations. Semantically relevant retrieval may therefore omit information needed for mandatory downstream clauses. We propose Constraint-Aligned RAG (CA-RAG), a retrieval-conditioning framework that augments section-specific queries with ontology-derived structural constraints and policy-grounded knowledge-graph relations before evidence selection. Retrieval-only evaluation with manually annotated evidence shows consistent improvements across retrieval budgets. At $k=6$, CA-RAG increases Precision@$k$ from $0.5268$ to $0.5692$, pooled Recall@$k$ from $0.5402$ to $0.5950$, and F1@$k$ from $0.5389$ to $0.5672$ over standard RAG. Generation experiments further show improvements in compliance and reliability in several model--domain settings, while generation-only constraints achieve higher clause coverage but lower overall compliance and reliability. These results indicate that structurally aligned retrieval can improve evidence sufficiency in compliance-sensitive long-form generation.

## Full Text


<!-- PDF content starts -->

CA-RAG: Constraint-Aligned Retrieval for Structurally Faithful
Long-Form Generation
K. Vimal Kumar Meghana Kshirsagar Conor Ryan
Lero – The Research Ireland Centre for Software
Department of Computer Science & Information Systems
University of Limerick, Limerick, Ireland
Abstract
Retrieval-augmented generation (RAG) typi-
cally optimises evidence selection for semantic
relevance, whereas compliance-sensitive long-
form generation also requires evidence support-
ing explicit structural obligations. Semanti-
cally relevant retrieval may therefore omit in-
formation needed for mandatory downstream
clauses. We propose Constraint-Aligned RAG
(CA-RAG), a retrieval-conditioning frame-
work that augments section-specific queries
with ontology-derived structural constraints
and policy-grounded knowledge-graph rela-
tions before evidence selection. Retrieval-
only evaluation with manually annotated ev-
idence shows consistent improvements across
retrieval budgets. At k= 6 , CA-RAG in-
creases Precision@ kfrom 0.5268 to0.5692 ,
pooled Recall@ kfrom 0.5402 to0.5950 , and
F1@kfrom 0.5389 to0.5672 over standard
RAG. Generation experiments further show im-
provements in compliance and reliability in sev-
eral model–domain settings, while generation-
only constraints achieve higher clause coverage
but lower overall compliance and reliability.
These results indicate that structurally aligned
retrieval can improve evidence sufficiency in
compliance-sensitive long-form generation.
1 Introduction
Large language models (LLMs) have demonstrated
strong capabilities in conditional text generation
and few-shot adaptation on a wide range of natu-
ral language processing tasks (Brown et al., 2020).
However, many real-world long-form generation
tasks, including contracts, policy reports, clinical
documentation, regulatory disclosures, and enter-
prise workflow artefacts, require outputs that sat-
isfy explicit structural and compliance constraints
in addition to factual relevance. In these settings,
generation quality depends not only on retrieving
semantically related evidence, but also on preserv-
ing clause-level completeness and document-level
consistency across extended contexts.Retrieval-augmented generation (RAG) im-
proves grounded generation by incorporating exter-
nal evidence during decoding (Lewis et al., 2021).
However, existing RAG pipelines optimise retrieval
primarily for semantic similarity to the input query,
largely independent of the structural requirements
that govern the final document (Zhao et al., 2024;
Gao et al., 2024). Semantically relevant retrieval
may still omit structurally required evidence, lead-
ing to omission failures, inconsistent sections, and
incomplete policy synthesis in long-form gener-
ation settings. We hypothesise that a substantial
subset of these failures arises from structurally in-
complete retrieval rather than decoding alone.
Recent work has explored integrating structured
knowledge graphs (KG) and relational reasoning
into language models to improve grounding and
interpretability (Yasunaga et al., 2022). However,
these approaches primarily focus on reasoning and
answer selection rather than retrieval for long-form
generation. Similarly, existing query expansion,
reranking, and prompt-based control methods im-
prove semantic recall or generation control with-
out explicitly conditioning retrieval on downstream
structural requirements.
We propose Constraint-Aligned RAG (CA-
RAG), a retrieval-conditioning framework that in-
corporates ontology-derived schema constraints
and policy-grounded relational dependencies prior
to evidence selection. Unlike query expansion or
reranking, CA-RAG does not simply improve se-
mantic recall or reorder retrieved passages. Instead,
structural constraints condition which evidence be-
comes retrievable for downstream generation. On-
tology constraints encode document-level structure,
while knowledge graph relations capture dependen-
cies between clauses, entities, and policy condi-
tions. By aligning retrieval with downstream re-
quirements, CA-RAG aims to improve structural
completeness and reduces omission failures in long-
form generation.
1
arXiv:2611.33497v1  [cs.AI]  24 Nov 2026

We evaluate CA-RAG across education, finance,
and healthcare using three open-weight LLMs and
multiple retrieval baselines. We additionally evalu-
ate retrieval independently using manually judged
evidence to isolate retrieval-stage effects. Re-
sults show improved conventional retrieval perfor-
mance and domain-dependent changes in structural
evidence sufficiency, with downstream gains in
compliance and reliability across several model–
domain settings. These findings highlight the value
of structurally sufficient evidence for compliance-
sensitive long-form generation.
Contributions.Our contributions are:
1.We identify aretrieval–generation mismatch:
semantically relevant evidence may be struc-
turally insufficient for mandatory content.
2.We propose CA-RAG, which conditions re-
trieval on ontology-derived requirements and
policy-grounded KG dependencies.
3.We evaluate retrieval independently using
manually annotated evidence, standard infor-
mation retrieval (IR) metrics, and structural
evidence measures.
4.Across three domains and three LLMs,
we show improved evidence recovery and
domain-dependent gains in structural suffi-
ciency, with corresponding downstream im-
provements in several settings.
2 Related Work
Retrieval-Augmented Generation.Retrieval-
augmented generation (RAG) improves grounded
text generation by conditioning language models
on external evidence retrieved at inference time
(Lewis et al., 2021). Subsequent work has extended
RAG across adaptive retrieval strategies, retrieval
architectures, and knowledge-intensive tasks, in-
cluding question answering, summarisation, and
long-context generation (Zhao et al., 2024; Gao
et al., 2024). However, most RAG systems op-
timise retrieval primarily for semantic similarity
to the input query, without explicitly considering
whether the retrieved evidence is structurally suffi-
cient for downstream long-form generation. Con-
sequently, semantically relevant retrieval may still
produce incomplete evidence for section-wise syn-
thesis and clause-level consistency.
Controlled, Knowledge-Grounded, and Adap-
tive Retrieval Methods.A complementary line of
work explores structure-aware and controllable gen-eration through hierarchical planning, dynamic con-
tent control, and constrained decoding (Hu et al.,
2022; You et al., 2023; Stolfo et al., 2025). Other
approaches integrate structured knowledge graphs
and relational reasoning to improve factual ground-
ing and interpretability (Yasunaga et al., 2022; Li
et al., 2024). Adaptive retrieval methods such as
SELF-RAG (Asai et al., 2023) and FLARE-RAG
(Jiang et al., 2023b) further refine retrieval dynami-
cally during generation to improve factual consis-
tency and response quality.
Despite these advances, existing approaches gen-
erally target semantic relevance, evidence refine-
ment, relational grounding, or generation-time con-
trol rather than explicitly conditioning retrieval on
the structural requirements of the target document.
Query expansion methods typically introduce se-
mantically related terms, KG-based retrieval in-
corporates structured relational knowledge, and re-
ranking methods reorder candidate passages using
downstream relevance signals. In contrast, CA-
RAG conditions retrieval using ontology-derived
and policy-grounded structural constraints before
evidence selection, explicitly guiding retrieval to-
ward structurally sufficient evidence for down-
stream generation.
Positioning of This Work.CA-RAG therefore
shifts the focus from improving semantic relevance
alone to enforcing structural sufficiency during re-
trieval itself. This directly targets omission failures
arising from incomplete retrieval by constraining
evidence selection before generation begins.
3 Methodology
3.1 Problem Formulation
We study long-form structured generation, where
document validity depends not only on semantic
relevance, but also on satisfying explicit structural
and policy constraints.
Given an input scenario xand an external corpus
R, the goal is to generate a structured document
y= (y 1, . . . , y T)composed of multiple sections.
Semantically relevant retrieval may still omit struc-
turally required evidence, leading to omission fail-
ures, incomplete policy synthesis, and inconsistent
sections. Our focus is on fluency, structural com-
pleteness, consistency, and grounding.
Letpθ(y|c) denote a language model condi-
tioned on contextc. Standard RAG defines
c= (x, R(x)),(1)
2

Figure 1: Overview of CA-RAG: retrieval conditioned on structural and policy constraints for long-form generation.
where retrieval is optimised primarily for semantic
similarity. We instead condition retrieval using
structured constraints:
c= 
x, R(x| C(x)),C(x)
,(2)
where C(x) denotes ontology-derived and policy-
grounded structural constraints.
CA-RAG is a retrieval-conditioning framework
rather than a new retriever architecture. It can be
viewed as structurally grounded query condition-
ing: rather than expanding queries with semanti-
cally related terms alone, CA-RAG derives addi-
tional retrieval terms from ontology-defined docu-
ment requirements and policy-grounded KG rela-
tions.
3.2 Baseline Retrieval-Augmented Generation
Our baseline follows a standard dense RAG
pipeline. Given scenario context x, the retriever
selects evidence
Rx⊂ R,(3)
and generation proceeds as
y= LLM(x, R x).(4)
3.3 Constraint-Aligned RAG
CA-RAG conditions evidence retrieval using
ontology-derived schema constraints and policy-
grounded relational dependencies extracted before
retrieval.Ontology Constraints.The ontology layer cap-
tures schema-level structure, including section
types, mandatory fields, and attribute dependencies.
For each section heading ht, relevant ontology con-
cepts are retrieved through semantic matching:
Conto
t= Match(h t,{ol}).(5)
Policy-Grounded KG Constraints.We addi-
tionally construct policy-grounded knowledge
graphs whose nodes represent clauses, entities, and
policy attributes, while edges encode relations such
asREQUIRES,PERMITS, andPROHIBITS. Relevant
subgraphs are retrieved as
Ckg
t= RetrieveKG(x, h t).(6)
The final constraint representation is
Ct=Conto
t∪ Ckg
t.(7)
Ontology concepts and KG relations are con-
structed semi-automatically using LLM-assisted
template extraction and semantic matching from
domain policy corpora, requiring limited manual
curation primarily for ontology schema definition
and validation.
3.3.1 Constraint-Aligned Retrieval
For each section, we construct a constraint-aligned
retrieval query
q⋆
t= ConstructQuery(x, h t,Ct),(8)
3

and retrieve evidence as
Rt=R(q⋆
t).(9)
The query construction stage augments the origi-
nal section query using ontology concepts and KG-
linked policy obligations. Ontology concepts and
KG-linked obligations are appended as constraint-
aligned retrieval terms, guiding retrieval toward
structurally relevant evidence. For example, for a
Third-Party Transfersection, standard RAG typi-
cally retrieves general data-sharing passages, while
CA-RAG augments retrieval using ontology con-
cepts such asTransfer Mechanismsand KG-linked
obligations, includingdata governance regulations
andDPIA1requirements. This guides retrieval
toward evidence that is more structurally aligned
with downstream compliance requirements. Addi-
tional implementation details, retrieval traces, and
worked query construction examples are provided
in Appendix A.2.
3.4 Section-Wise Generation
Documents are generated section-wise using shared
scenario context and section-specific evidence:
yt= LLM(x, h t, Rt,Ct).(10)
Each section is generated independently using
the shared scenario context, retrieved evidence,
and structural constraints. An optional lightweight
RLHF refinement stage is applied after generation
to improve readability and stylistic consistency.
Pipeline Overview.The CA-RAG pipeline can
be summarised as:
CONSTRAINTEXTRACTION→QUERYCONSTRUCTION
→EVIDENCERETRIEVAL→SECTIONGENERATION
Figure 1 illustrates the overall CA-RAG frame-
work. Ontology-derived schema constraints and
policy-grounded relational dependencies are ex-
tracted before retrieval and incorporated into
constraint-aligned retrieval queries. The retrieved
evidence is then used for section-wise grounded
generation. The full algorithmic specification is
provided in Appendix A.1.
4 Experimental Setup
4.1 Domains and Tasks
We evaluate CA-RAG on Data Sharing Agree-
ment (DSA) synthesis across three compliance-
critical domains:health,education, andfinance.
1Data Protection Impact Assessment.These domains exhibit varying levels of regula-
tory complexity, clause dependency structure, and
omission sensitivity, enabling analysis of when
retrieval-stage structural alignment is most ben-
eficial. Healthcare emphasises privacy-sensitive
compliance, education focuses on governance con-
sistency, and finance contains dense regulatory de-
pendencies. For each domain, we curate corpora of
regulatory policies, governance documents, oper-
ational guidelines, and domain ontologies. These
corpora serve as retrieval sources and inputs for
policy-grounded knowledge graph construction.
Clause-level evaluation uses auditing dimen-
sions informed by the clause and legal-text tax-
onomies represented in CUAD, LEDGAR, and
LEXGLUE; these resources are not used as di-
rect DSA ground-truth annotations. Mandatory
clause completeness is assessed using a GPT-4o-
mini clause auditor with deterministic prompting
and structured outputs. Clause coverage is addi-
tionally measured using checklist-based auditing
queries (Appendix A.5.2), enabling interpretable
clause-level analysis beyond aggregate similarity
metrics.
Structured Resources.The shared ontology con-
tains 21 classes, 15 object properties, 7 datatype
properties, and 169 triples. The education, health-
care, and finance KGs contain 79, 141, and 267
entities, respectively.
4.2 Models, Baselines, and Generation
Protocol
We evaluate CA-RAG usingLlama-3.1-8B
(Grattafiori et al., 2024),Llama-3.2-3B, and
Mistral-7B(Jiang et al., 2023a). Dense retrieval
uses all-MiniLM-L6-v2 for retrieval, ontology
matching, and policy subgraph retrieval. We com-
pare standard RAG, ontology-enhanced retrieval
(RAG+O), KG-enhanced retrieval (RAG+KG),
full CA-RAG, adaptive retrieval baselines (SELF-
RAG, FLARE-RAG), and a generation-only con-
straint baseline (GEN-CONSTRAINT), in which
constraints are injected only during generation
while retrieval remains identical to standard RAG.
Generation proceeds section-wise using shared sce-
nario context, retrieved evidence, and associated
structural constraints. For retrieval-conditioned
variants, ontology- and policy-grounded constraints
are incorporated before retrieval to guide evidence
selection. In contrast, GEN-CONSTRAINTapplies
the same constraints only during generation, iso-
4

lating the effect of retrieval-stage structural align-
ment.
All methods use the same base models, retriever
backbone, decoding settings, prompt scaffold, and
evaluation pipeline. An optional lightweight RLHF
refinement stage may improve readability without
modifying retrieval or evidence support.
4.3 Evaluation Metrics
We evaluate generated Data Sharing Agreements
(DSAs) using metrics that separately capture sur-
face similarity, structural compliance, document-
level reliability, and efficiency. Let ˆydenote a gen-
erated DSA and yTthe corresponding reference
agreement.
Similarity Score. (Sim.)We measure surface
and semantic similarity using cosine similarity and
ROUGE-LSUM:
Sim(ˆy, yT) =1
2 
CosSim(ˆy, yT)+ROUGE-LSUM(ˆy, yT)
,
(11)
with both components normalised to[0,1].
Compliance Score. (Comp.)To assess structural
and regulatory completeness, we aggregate five
auditing signals: clause compliance from CUAD
(Hendrycks et al., 2021), provision coverage from
LEDGAR (Tuggener et al., 2020), fairness-related
signals from LEXGLUE-UNFAIR-TOS (Lippi
et al., 2019), domain-specific policy alignment, and
explicit DSA clause coverage:
Comp(ˆy) =
sCUAD·sLED·sLex·sDom·sClause1/5
(12)
where sLED,sLex, and sDom denote LEDGAR,
LexGLUE, and domain-specific compliance scores,
respectively. We use the geometric mean so that
omissions in any required dimension lower the
overall compliance score.
Reliability Score. (Rel.)We define document-
level reliability as:
Rel(ˆy, yT) =λComp(ˆy) + (1−λ) Sim(ˆy, yT),
(13)
withλ= 0.7 to prioritise structural and compli-
ance completeness over surface similarity. We
report Relas a summary metric but treat clause
coverage and the presence of missing mandatory
clauses as the primary evidence of structural ro-
bustness. Method rankings remain stable across
λ∈ {0.3,0.5,0.7,0.9} ; full sensitivity results are
reported in the Appendix A.6.Clause-Level Robustness.Because our central
claim concerns omission reduction, we report
clause coverage, the number of missing manda-
tory clauses, overall coverage, and dimension-level
compliance scores separately.
Implementation details for auditors, compliance
scoring, and efficiency measurements, such as la-
tency and empirical throughput, are provided in
Appendix A.5.
4.4 Retrieval-Level Evaluation
To determine whether improvements arise at re-
trieval time rather than solely during generation,
we evaluate the retriever independently with gen-
eration disabled. For each scenario–section pair,
we pool and deduplicate the union of the top-
20 passages retrieved by standard RAG and CA-
RAG. Each unique passage is manually labelled
asrelevant,not relevant, oruncertainaccording to
whether it provides evidence supporting the corre-
sponding scenario–section requirement. Uncertain
passages are excluded from the primary analysis.
Because exhaustive corpus-level rele-
vance judgements are unavailable, we report
Precision@ k, pooled Recall@ k, and F1@ kfor
k∈ {3,6,9} . Pooled Recall@ kis computed
relative to the set of passages judged relevant
within the pooled top-20 candidate set for each
scenario–section pair rather than against an
exhaustively judged corpus.
We additionally report Constraint Coverage,
Clause-Evidence Coverage, and Retrieval Omis-
sion Rate to evaluate whether retrieved evidence
supports the structural requirements of downstream
generation.
4.5 Implementation and Controlled
Comparison
All variants use the same retriever backbone,
prompt scaffold, decoding parameters, retrieval
corpus, and evaluation pipeline. Dense retrieval
uses all-MiniLM-L6-v2 , with k= 6 passages and
up to m= 3 ontology concepts and m= 3 KG
relations per section. Ground-truth DSAs are ex-
cluded from the retrieval corpus. Experiments run
on NVIDIA A100 80GB GPUs.
5 Results
We evaluate CA-RAG across education, finance,
and healthcare domains using three open-weight
large language models and multiple retrieval-
generation baselines. Our analysis focuses on
5

Table 1: Retrieval-only evaluation aggregated across
domains using manually annotated pooled evidence.
Pooled Recall is computed relative to relevant passages
within the judged candidate pool. Higher is better.
MethodkP@kPooled R@kF1@k
RAG 3 0.5000 0.2569 0.3966
CA-RAG 30.5311 0.2754 0.4193
RAG 6 0.5268 0.5402 0.5389
CA-RAG 60.5692 0.5950 0.5672
RAG 9 0.5499 0.8654 0.6506
CA-RAG 90.5866 0.9185 0.6938
whether retrieval-stage structural conditioning re-
duces omission failures and improves clause-level
completeness in long-form constrained generation.
In compliance-critical settings, omission failures
are often more consequential than small reductions
in semantic similarity. Consequently, our evalu-
ation emphasises structural completeness, clause
recovery, and omission robustness in addition to ag-
gregate reliability metrics. Unless otherwise stated,
results are macro-averaged within each domain.
Full per-domain results are provided in the Ap-
pendix A.8.
5.1 Retrieval-Level Evaluation
We first evaluate retrieval independently of down-
stream generation. Table 1 reports manually ver-
ified retrieval performance aggregated across do-
mains. CA-RAG improves Precision@ k, pooled
Recall@ k, and F1@ kat every evaluated retrieval
depth. At the generation setting ( k= 6 ), Preci-
sion increases from 0.5268 to0.5692 , pooled Re-
call from 0.5402 to0.5950 , and F1 from 0.5389
to0.5672 . Because generation is disabled in this
experiment, these gains cannot be attributed to
prompting or decoding and provide direct evidence
that structural conditioning changes evidence selec-
tion before generation.
5.2 Structural Sufficiency of Retrieved
Evidence
Standard relevance metrics indicate whether re-
trieved passages are relevant, but not whether they
sufficiently support mandatory downstream require-
ments. We therefore evaluateConstraint Coverage
(CCov) andClause-Evidence Coverage(CECov),
and reportRetrieval Omission Rate(ROR) as the
complementary measure of missing clause-level ev-
idence. CCov measures the proportion of required
ontology/KG constraints supported by retrievedevidence, while CECov measures the proportion
of mandatory clause requirements with supporting
evidence.
For required constraints Cand top- kpassages
Rk,
CCov@k=|{c∈ C:∃r∈R k,Supports(r, c)}|
|C|.
(14)
For mandatory clausesQ,
CECov@k=|{q∈ Q:∃r∈R k,Supports(r, q)}|
|Q|.
(15)
Retrieval Omission Rate is:
ROR@k= 1−CECov@k.(16)
Support is determined from manual evidence an-
notations indicating whether a retrieved passage
directly supports the corresponding constraint or
mandatory clause. Together, these metrics distin-
guish relevant retrieval from evidence that is struc-
turally sufficient for downstream generation.
Figure 2 shows substantial domain variation. Ed-
ucation maintains high CECov and low omission
under both methods, with CA-RAG providing
modest CCov gains. In healthcare, CA-RAG im-
proves CECov and reduces omissions, particularly
at larger retrieval budgets. Finance remains more
challenging: CCov is comparable to RAG, but CA-
RAG retrieves less direct clause-supporting evi-
dence. Thus, satisfying ontology- and KG-derived
constraints does not guarantee coverage of every
mandatory clause. Overall, constraint alignment
can improve the structural utility of retrieved evi-
dence, but its effectiveness depends on alignment
between structural constraints and available do-
main evidence. This also explains why improve-
ments in conventional retrieval metrics do not trans-
late uniformly into higher clause-evidence cover-
age.
5.3 Overall Generation Performance
Table 2 reports document-level reliability across
models and domains. CA-RAG achieves the high-
est mean reliability in six of nine model–domain
configurations, including all three finance configu-
rations, while competing methods remain strongest
in the remaining healthcare and education settings.
These results should be interpreted together with
Sections 5.1–5.2: retrieval conditioning measur-
ably changes evidence selection before generation,
6

Figure 2: Structural sufficiency across domains and retrieval budgets ( k∈ {3,6,9} ), measured by Constraint
Coverage, Clause-Evidence Coverage, and Retrieval Omission Rate. Solid lines denote CA-RAG; dashed lines
denote RAG.
while the magnitude of downstream gains remains
model and domain dependent. Finance domain pro-
vides a particularly informative setting because of
its dense regulatory dependencies and omission-
sensitive requirements. Although retrieval remains
challenging in this domain, CA-RAG yields strong
downstream reliability in several model configura-
tions.
Adaptive retrieval methods such as SELF-RAG
and FLARE-RAG improve aggregate reliability in
some domains, particularly health, but also exhibit
higher variance and latency due to iterative retrieval
and refinement. In contrast, CA-RAG maintains
comparatively stable performance while reducing
omission frequency with lower retrieval overhead.
Overall, the primary contribution of CA-RAG lies
not in maximising aggregate generation scores, but
in explicitly aligning evidence selection with down-
stream structural requirements, which can improve
structural completeness and reduce omission fail-
ures.
We additionally performed paired bootstrap
significance testing across domains, runs, and
model variants using document-level reliability
scores. CA-RAG significantly outperformed stan-
dard RAG, SELF-RAG, and FLARE-RAG, while
differences relative to the generation-only con-
straint baseline were not statistically significant.
This suggests that generation-time prompting can
partially improve aggregate reliability, whereas
retrieval-stage conditioning directly modifies ev-
idence selection and can improve omission robust-
ness and structural completeness. (Section 5.5).
Full paired bootstrap significance results are pro-
vided in Appendix A.10.5.4 Structural and Compliance Trade-off
Analysis
We analyse retrieval conditioning across six audit-
ing metrics: clause compliance, provision cover-
age, fairness and balance, domain alignment, DSA
clause coverage, and overall compliance. Figure 3
shows results forLlama-3.1-8B; additional plots
are provided in the appendix. The radar plots re-
veal complementary behaviour between ontology-
derived and policy-grounded constraints. Ontol-
ogy constraints primarily improve provision cover-
age and structural completeness, while KG-based
constraints strengthen policy-specific obligations
and clause-level compliance behaviour. The full
CA-RAG configuration generally provides a bal-
anced structural profile across domains. Gains are
strongest in finance and education, where omission-
sensitive clauses depend on structurally connected
evidence across multiple sections. Overall, the anal-
ysis highlights the importance of multi-dimensional
auditing beyond aggregate similarity metrics.
5.5 Ablation: Retrieval-Stage vs
Generation-Only Constraints
Generation-only constraints achieve the high-
est clause coverage ( 78.7% ), showing that ex-
plicit structural prompts can encourage clause in-
clusion during decoding. However, CA-RAG
achieves higher compliance ( 0.6726 ) and reliabil-
ity (0.6569 ). The retrieval-only results provide
evidence for a mechanism that generation-only
prompting cannot provide: CA-RAG changes the
evidence available before decoding. At k= 6 , it
improves both Precision@ kand pooled Recall@ k,
while structural retrieval analysis shows improved
availability of clause-supporting evidence. Thus,
generation-only and retrieval-stage constraints af-
7

Table 2: Reliability (mean±std over 3 runs). Best results arebold; second-best are underlined .
Llama-3.2-3B Llama-3.1-8B Mistral-7B
MethodFinance Healthcare Education Finance Healthcare Education Finance Healthcare Education
RAG 0.6156±0.015 0.6634±0.012 0.6515±0.015 0.6259±0.018 0.6560±0.034 0.6685±0.023 0.6051±0.016 0.6682±0.017 0.6588±0.010
SELF-RAG 0.6227±0.023 0.6602±0.010 0.6167±0.119 0.6024±0.023 0.6666±0.021 0.6772±0.025 0.6106±0.050 0.6625±0.0190.6673±0.004
FLARE-RAG 0.6092±0.044 0.6604±0.020 0.6459±0.016 0.6145±0.0340.6793±0.0250.6626±0.027 0.6113±0.034 0.6780±0.0200.6504±0.052
CA-RAG∗0.6410±0.006 0.6730±0.012 0.6521±0.022 0.6404±0.0080.6549±0.0160.6830±0.006 0.6329±0.0210.6698±0.008 0.6653±0.013
Figure 3: Structural and compliance trade-offs across retrieval variants forLlama-3.1-8B. Scores are normalised
across six auditing metrics. Ontology constraints improve structural completeness, while KG constraints strengthen
clause compliance.
Table 3: Ablation comparing generation-only con-
straints and retrieval-stage structural alignment. Higher
is better.
Variant Clause Cov. Comp. Rel.
RAG 75.9 0.6571 0.6459
GEN-CONSTRAINT78.70.6683 0.6517
CA-RAG 77.8 0.6726 0.6569
fect different parts of the pipeline.
5.6 Ablation: Retrieval-Budget Sensitivity
On finance with Llama-3.1-8B, standard RAG
shows a small compliance gain from k= 3 to
k= 6 but degrades substantially at k= 9 , whereas
CA-RAG remains comparatively stable. Its best
reliability occurs at k= 6 (0.6404 ), indicating that
the gains are not explained simply by retrieving
more evidence. Full results are reported in the ap-
pendix A.7.
5.7 Efficiency and Auditor Validation
CA-RAG adds constraint extraction and query-
construction overhead but avoids the iterative re-
trieval loops used by SELF-RAG and FLARE-
RAG. Its latency remains closer to standard RAG
than to adaptive retrieval baselines in most set-
tings; full efficiency results are reported in the Ap-
pendix A.9.We independently validate automated clause-
coverage estimates against manual assessment. The
auditor obtains MAE = 2.63 percentage points,
Pearson r= 0.967 (p <0.001 ), and Spearman
ρ= 0.777 (p= 0.003 ), indicating close agree-
ment with manual evaluation.
6 Conclusion
We presented CA-RAG, a retrieval-conditioning
framework that aligns evidence selection with
structural and policy requirements for compliance-
sensitive long-form generation. Retrieval-only eval-
uation with manually annotated evidence shows
improved evidence selection across k∈ {3,6,9} ,
with CA-RAG improving Precision@ k, pooled
Recall@ k, and F1@ kover standard RAG. Struc-
tural evidence sufficiency varies across domains,
with gains in constraint and clause-evidence cov-
erage most apparent in education and healthcare,
while finance remains more challenging. Gener-
ation experiments show corresponding improve-
ments in compliance and reliability in several
model–domain settings, although gains remain
model and domain dependent. These findings sug-
gest that semantic relevance alone can be insuffi-
cient for omission-sensitive long-form generation,
and that retrieval-stage structural alignment can
improve evidence sufficiency before generation.
8

Limitations
While CA-RAG improves structural completeness
and reduces omission failures, several limitations
remain.
Dependence on structured resources.Our ap-
proach relies on the availability and quality of
domain ontologies and policy-grounded knowl-
edge graphs. In domains where such structured
resources are incomplete, noisy, or unavailable,
retrieval conditioning may be less effective. Al-
though ontology and KG construction are largely
automated, missing or incorrect relations can prop-
agate into retrieval conditioning.
No guarantee of complete retrieval.Constraint-
aligned retrieval increases the likelihood of retriev-
ing structurally relevant evidence, but does not
guarantee recovery of all required clauses. Even
with structural conditioning, omission-sensitive
obligations may still be missed when supporting
evidence is incomplete or weakly represented in
the corpus.
Scope of evaluation.Our experiments focus on
Data Sharing Agreement synthesis across health-
care, finance, and education domains using three
open-weight LLM families. While these domains
exhibit diverse structural and regulatory character-
istics, the findings may not directly generalise to
other long-form generation tasks, languages, model
scales, or retrieval settings without further evalua-
tion.
Potential evaluation limitations.Clause-level
compliance evaluation relies in part on LLM-based
auditing pipelines and benchmark-derived compli-
ance signals. Although the same deterministic eval-
uation protocol is applied consistently across meth-
ods, automatic auditing may still miss subtle legal
or domain-specific nuances. In addition, aggre-
gate similarity metrics do not always correlate with
structural completeness or omission robustness.
Computational overhead and retrieval scaling.
Ontology matching, KG retrieval, and constraint-
aligned query construction introduce additional la-
tency relative to standard RAG pipelines. Retrieval-
budget sensitivity experiments further show that
increasing retrieval depth does not necessarily
improve downstream performance, particularly
for standard RAG. Scalability to larger corpora
and real-time deployment settings requires further
study.
Generality of refinement methods.Our RLHF
experiments suggest that post-generation refine-ment mainly improves stylistic coherence and lo-
cal fluency rather than reliably recovering missing
evidence-dependent clauses. More advanced refine-
ment or agentic verification mechanisms may there-
fore be necessary for robust omission-sensitive gen-
eration.
Overall, our findings suggest that retrieval-stage
structural alignment is a promising direction for
improving robustness in long-form generation set-
tings where omission failures and incomplete evi-
dence can lead to unreliable outputs. Future work
includes extending retrieval-stage structural condi-
tioning to broader settings, including compliance,
policy generation, and agentic document genera-
tion.
Ethical Considerations
Constraint-aligned retrieval may improve the reli-
ability of long-form compliance and policy gener-
ation systems by reducing omission-sensitive fail-
ures. However, generated agreements may still
contain incomplete, outdated, or legally insuffi-
cient content if supporting evidence is missing or
retrieval fails. Such systems should therefore be
used as assistive drafting tools rather than substi-
tutes for expert legal or regulatory review. In addi-
tion, policy-grounded generation systems could be
misused to automate large-scale production of syn-
thetic policies or compliance documents without
appropriate human oversight.
References
Akari Asai, Zeqiu Wu, Yizhong Wang, Avirup Sil, and
Hannaneh Hajishirzi. 2023. Self-rag: Learning to
retrieve, generate, and critique through self-reflection.
Preprint, arXiv:2310.11511.
Tom B. Brown, Benjamin Mann, Nick Ryder, Melanie
Subbiah, Jared Kaplan, Prafulla Dhariwal, Arvind
Neelakantan, Pranav Shyam, Girish Sastry, Amanda
Askell, Sandhini Agarwal, Ariel Herbert-V oss,
Gretchen Krueger, Tom Henighan, Rewon Child,
Aditya Ramesh, Daniel M. Ziegler, Jeffrey Wu,
Clemens Winter, and 12 others. 2020. Lan-
guage models are few-shot learners.Preprint,
arXiv:2005.14165.
Yunfan Gao, Yun Xiong, Xinyu Gao, Kangxiang Jia, Jin-
liu Pan, Yuxi Bi, Yi Dai, Jiawei Sun, Meng Wang, and
Haofen Wang. 2024. Retrieval-Augmented Genera-
tion for Large Language Models: A Survey.Preprint,
arXiv:2312.10997.
Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri,
Abhinav Pandey, Abhishek Kadian, Ahmad Al-
9

Dahle, Aiesha Letman, Akhil Mathur, Alan Schel-
ten, Alex Vaughan, Amy Yang, Angela Fan, Anirudh
Goyal, Anthony Hartshorn, Aobo Yang, Archi Mi-
tra, Archie Sravankumar, Artem Korenev, Arthur
Hinsvark, and 542 others. 2024. The llama 3 herd of
models.Preprint, arXiv:2407.21783.
Dan Hendrycks, Collin Burns, Anya Chen, and Spencer
Ball. 2021. Cuad: An expert-annotated nlp dataset
for legal contract review. InAdvances in Neural
Information Processing Systems.
Zhe Hu, Hou Pong Chan, Jiachen Liu, Xinyan Xiao,
Hua Wu, and Lifu Huang. 2022. Planet: Dy-
namic content planning in autoregressive trans-
formers for long-form text generation.Preprint,
arXiv:2203.09100.
Albert Q. Jiang, Alexandre Sablayrolles, Arthur Men-
sch, Chris Bamford, Devendra Singh Chaplot, Diego
de las Casas, Florian Bressand, Gianna Lengyel, Guil-
laume Lample, Lucile Saulnier, Lélio Renard Lavaud,
Marie-Anne Lachaux, Pierre Stock, Teven Le Scao,
Thibaut Lavril, Thomas Wang, Timothée Lacroix,
and William El Sayed. 2023a. Mistral 7b.Preprint,
arXiv:2310.06825.
Zhengbao Jiang, Frank F. Xu, Luyu Gao, Zhiqing Sun,
Qian Liu, Jane Dwivedi-Yu, Yiming Yang, Jamie
Callan, and Graham Neubig. 2023b. Active retrieval
augmented generation.Preprint, arXiv:2305.06983.
Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio
Petroni, Vladimir Karpukhin, Naman Goyal, Hein-
rich Küttler, Mike Lewis, Wen tau Yih, Tim Rock-
täschel, Sebastian Riedel, and Douwe Kiela. 2021.
Retrieval-augmented generation for knowledge-
intensive nlp tasks.Preprint, arXiv:2005.11401.
Xiaoxi Li, Jiajie Jin, Yujia Zhou, Yongkang Wu,
Zhonghua Li, Qi Ye, and Zhicheng Dou. 2024.
Retrollm: Empowering large language models to
retrieve fine-grained evidence within generation.
Preprint, arXiv:2412.11919.
Marco Lippi, Przemysław Pałka, Giuseppe Con-
tissa, Francesca Lagioia, Hans-Wolfgang Mick-
litz, Giovanni Sartor, and Paolo Torroni. 2019.
CLAUDETTE: an automated detector of potentially
unfair clauses in online terms of service.Artificial
Intelligence and Law, 27(2):117–139.
Alessandro Stolfo, Vidhisha Balachandran, Safoora
Yousefi, Eric Horvitz, and Besmira Nushi. 2025.
Improving instruction-following in language
models through activation steering.Preprint,
arXiv:2410.12877.
Don Tuggener, Pius von Däniken, Thomas Peetz, and
Mark Cieliebak. 2020. LEDGAR: A Large-Scale
Multi-label Corpus for Text Classification of Le-
gal Provisions in Contracts. InProceedings of the
Twelfth Language Resources and Evaluation Confer-
ence, pages 1235–1241, Marseille, France. European
Language Resources Association.Michihiro Yasunaga, Hongyu Ren, Antoine Bosselut,
Percy Liang, and Jure Leskovec. 2022. Qa-gnn: Rea-
soning with language models and knowledge graphs
for question answering.Preprint, arXiv:2104.06378.
Wang You, Wenshan Wu, Yaobo Liang, Shaoguang
Mao, Chenfei Wu, Maosong Cao, Yuzhe Cai, Yiduo
Guo, Yan Xia, Furu Wei, and Nan Duan. 2023.
Eipe-text: Evaluation-guided iterative plan extrac-
tion for long-form narrative text generation.Preprint,
arXiv:2310.08185.
Penghao Zhao, Hailin Zhang, Qinhan Yu, Zhen-
gren Wang, Yunteng Geng, Fangcheng Fu, Ling
Yang, Wentao Zhang, Jie Jiang, and Bin Cui. 2024.
Retrieval-Augmented Generation for AI-Generated
Content: A Survey.Preprint, arXiv:2402.19473.
A Appendix
A.1 Constraint-Aligned RAG Pipeline
Algorithm 1 summarises the full CA-RAG
retrieval-conditioning pipeline used in all exper-
iments. Ontology concepts and KG relations are
automatically constructed via template-driven ex-
traction and semantic matching from domain policy
corpora, with minimal manual annotation beyond
ontology schema definition.
A.2 Extended Query Construction Details
This section provides implementation details for
the CONSTRUCTQUERYstage. CA-RAG com-
bines ontology-derived schema concepts with
policy-grounded KG relations before retrieval,
thereby conditioning which evidence becomes re-
trievable for section-wise generation.
A.2.1 Ontology Concept Injection
Ontology concepts are extracted from the con-
structed ontology using semantic matching over
OWL classes and properties. For each sec-
tion heading ht, ontology labels, local names,
and optional comments are embedded using
all-MiniLM-L6-v2 . The implementation com-
bines embedding similarity with lexical similarity:
Score(h t, oi) = 0.75s emb(ht, oi)+0.25s lex(ht, oi),
(17)
where sembis cosine similarity and slexis Leven-
shtein similarity. The top- montology concepts are
retained and appended as schema-level retrieval
terms.
For example, the ontology contains concepts
such asData Recipient,Data Transfer Event,Data
Flow,Audit Trail,Risk Assessment, andData Min-
imisation Rule, which provide structural cues for
section-specific retrieval.
10

Algorithm 1CA-RAG: Constraint-Aligned
Retrieval-Augmented Generation
Require: Scenario x; corpus R; ontology O; policy corpus
P; retrieval encoder Eret; ontology encoder Eonto; LLM
pθ; variantν; top-k, top-m
Ensure:Generated documentˆy
1:ˆy← ∅
2:V onto← {RAG+O,CA-RAG}
3:V kg← {RAG+KG,CA-RAG}
Step 1: Section Planning
4:H←GenerateSectionsTitles(p θ, x)
Step 2: Policy Graph Initialisation
5:ifν∈ V kgthen
6:G←BuildPolicyGraph(P)
7:end if
8:fort= 1to|H|do
9:h t←H[t]
10:C t← ∅
Step 3: Ontology Constraint Extraction
11:ifν∈ V ontothen
12:Conto
t←OntologyMatch(E onto, ht,O, m)
13:C t← C t∪ Conto
t
14:end if
Step 4: KG Constraint Retrieval
15:ifν∈ V kgthen
16:Ckg
t←RetrievePolicyRelations(G, x, h t, m)
17:C t← C t∪ Ckg
t
18:end if
Step 5: Constraint-Aligned Query Construction
19:q⋆
t←ConstructQuery(x, h t,Ct)
Append ontology concepts and KG-linked obliga-
tions.
Step 6: Evidence Retrieval
20:R t←DenseRetrieve(E ret, q⋆
t,R, k)
Step 7: Section Generation
21:y t←GenerateSection(p θ, x, h t, Rt,Ct)
22:ˆy←ˆy∥FormatSection(h t, yt)
23:end for
24:returnˆy
A.2.2 KG Relation Expansion
Policy-grounded KG expansion retrieves relevant
RDF triples from the domain KG. Each triple τi=
(si, pi, oi)is scored against the section heading by
comparing the heading embedding with the subject,
predicate, and object embeddings:
Score(h t, τi) = max 
s(ht, si), s(h t, pi), s(h t, oi)
.
(18)
Triples above a similarity threshold are retained;
if no triple satisfies the threshold, the highest-
ranked triples are returned to avoid empty con-
straint contexts. This allows the retriever to re-
cover policy obligations that may not be surfaced
by semantic similarity alone.
A.2.3 Constraint-aligned Query Construction
The final retrieval query is constructed by concate-
nating the scenario, section heading, ontology con-cepts, and KG-linked obligations:
q⋆
t= [x;h t;Conto
t;Ckg
t].(19)
Duplicate or low-similarity constraints are fil-
tered before dense retrieval. In practice, this yields
a constraint-aligned query of the original section
query with structural and policy-specific terms.
A.2.4 Worked Example
Consider a finance DSA section onThird-Party
Transferor recipient obligations.
Standard RAG query
“Generate a third-party transfer policy for
financial data sharing.”
This may retrieve general passages about data
sharing or external access.
CA-RAG expansionOntology matching may
add:
Data Recipient ,Data Transfer
Event,Data Flow,Audit Trail
KG retrieval may add obligations such as:
•(Recipient Agency,PROHIBITS,Onward
Sharing Without Legal Basis)
•(Recipient Agency,REQUIRES,Incident Re-
sponse Procedures)
•(Recipient Agency,REQUIRES,Retention
Period Definition)
•(Recipient Agency,SUPPORTS,Data Sub-
ject Rights)
The resulting pseudo-query becomes:
Third-party transfer policy for
financial data sharing + Data
Recipient + Data Transfer Event
+ Audit Trail + onward sharing
restrictions + incident response
procedures + retention periods +
data subject rights.
This shifts retrieval from generic data-sharing
evidence to policy passages that contain transfer
restrictions, recipient obligations, incident response
duties, and retention requirements.
A.2.5 Retrieval Trace Example
Table 4 illustrates a representative retrieval trace
for finance-domain transfer obligations. Standard
RAG retrieves semantically related passages de-
scribing generic data sharing and recipient access
11

Table 4: Representative retrieval trace for finance-
domain recipient transfer obligations.
Method Retrieved Evidence
RAG General data-sharing and recipient
access passages.
CA-RAG Recipient onward-sharing restric-
tions, incident response duties,
retention-period obligations, and
data-subject-rights support.
policies, but frequently omits structurally depen-
dent obligations required for downstream compli-
ance generation.
In contrast, CA-RAG expands retrieval by in-
corporating ontology-derived schema concepts and
KG-linked policy relations before evidence selec-
tion. This shifts retrieval toward passages con-
taining transfer restrictions, incident response du-
ties, retention requirements, and data-subject-rights
obligations. The resulting evidence is therefore
more structurally aligned with downstream clause
requirements, reducing omission failures during
section generation.
A.3 Additional Worked Retrieval Examples
This section provides qualitative examples illus-
trating how retrieval-stage structural conditioning
affects omission-sensitive clause recovery across
finance, healthcare, and education DSAs.
Across domains, standard RAG frequently re-
trieves semantically related but structurally in-
complete evidence, leading to repeated omission
of globally dependent obligations such as cross-
border transfer safeguards, DPIA/TIA require-
ments, incident response procedures, and legal ba-
sis clauses. In contrast, CA-RAG substantially
reduces omission frequency by retrieving evidence
aligned with downstream structural dependencies.
The examples in Table 5 illustrate that the pri-
mary advantage of CA-RAG is not simply retriev-
ing more passages, but retrieving evidence struc-
turally aligned with downstream compliance re-
quirements. Standard relevance-based retrieval re-
peatedly omits globally dependent obligations such
as DPIA/TIA requirements, incident-response du-
ties, legal basis clauses, and cross-border transfer
safeguards. Retrieval-stage structural conditioning
substantially improves recovery of these omission-
sensitive clauses before generation begins.A.4 RLHF Refinement Implementation
We implement an optional RLHF refinement mod-
ule applied after section-wise generation. Do-
main experts provide scalar quality ratings in [0,1]
for generated sections, which are used to train a
lightweight reward model and perform PPO-style
policy refinement while keeping retrieval and con-
straint injection fixed.
Reward model.Given prompt–section pairs
(pt,ˆyt)and human ratings rt, the reward model
predicts a scalar quality score ˆrtand is trained
using mean squared error:
LRM=1
NNX
t=1(ˆrt−rt)2.(20)
Policy refinement.We generate multiple candi-
date rewrites per section using stochastic decoding
and score them using the reward model. PPO-style
optimisation is then applied using a clipped objec-
tive with KL regularisation:
LPPO=−min
ρA,clip(ρ,1−ϵ,1 +ϵ)A
+βKL 
πθ∥πref
.
(21)
where ρdenotes the policy ratio, Athe reward-
based advantage signal, ϵthe clipping threshold,
andβthe KL coefficient.
This refinement stage is intended as a
lightweight stylistic improvement module rather
than a replacement for retrieval-conditioned evi-
dence selection.
A.5 Evaluation: Auditors, Metrics, and
Implementation
All documents are evaluated on extracted text.
PDFs are segmented into overlapping chunks (1000
tokens, overlap 100) for retrieval and downstream
evaluation.
A.5.1 Reference-Based Similarity Metrics
We compute document-level similarity between
generated DSAs ˆyand reference agreements yT
using cosine similarity over sentence embeddings
and ROUGE-LSUM. Cosine similarity measures
semantic alignment, while ROUGE-LSUM cap-
tures lexical overlap.
A.5.2 Compliance Auditing Signals
We compute five compliance-oriented signals, each
normalised to[0,1]:
12

Table 5: Representative omission patterns across domains.
Domain Method Retrieved Evidence Representative Missing Clauses
Finance RAG General transfer policies, recipient
access rules, and generic governance
passagesCross Border Transfers,DPIA/TIA,
Data Minimisation,Legal Basis,On-
ward Disclosure,Subprocessors Third
Parties
Finance CA-RAG Transfer safeguards, retention obli-
gations, governance dependencies,
and audit requirementsPrimarily residual administrative
clauses such asData Format Schema,
Attribution Publication,Intellectual
Property
Healthcare RAG Generic patient-data handling and
storage policiesIncident Response,Breach Notifica-
tion,Data Subject Rights,Trans-
parency Notices,Cross Border Trans-
fers
Healthcare CA-RAG Incident response duties, breach re-
porting, governance and audit proce-
duresReduced omission frequency, with re-
maining omissions concentrated in sec-
ondary administrative clauses
Education RAG Institutional data-access and student-
data usage policiesIncident Response,Cross Border
Transfers,Legal Basis,Data Subject
Rights,Subprocessors Third Parties
Education CA-RAG Governance procedures, retention
obligations, transfer safeguards, re-
view requirementsPrimarily procedural and publication-
related clauses, such asAttribution
PublicationandSanctions Remedia-
tion
1.CUAD-based clause compliance (Hendrycks
et al., 2021),
2.LEDGAR (Tuggener et al., 2020) provision
coverage,
3.LexGLUE UNFAIR_TOS (Lippi et al., 2019)
fairness/balance signals,
4.Domain alignment against in-domain policy
PDFs, and
5.DSA clause coverage via a checklist-driven
auditor.
All datasets and benchmark resources used in
this work (e.g., CUAD, LEDGAR, LexGLUE) are
publicly available research datasets used in accor-
dance with their intended academic and research
usage conditions.
DSA Clause AuditorWe measure clause com-
pleteness using a checklist-based DSA clause au-
ditor. Given a document split into text chunks
X={x i}n
i=1, we define a fixed set of clause ques-
tionsQ={(l j, qj)}m
j=1, where ljis a clause label
andq jis a natural-language question.
For each question qj, we retrieve the top- krele-
vant chunks using TF–IDF retrieval, concatenate
them into a context window, and query an LLM-
based judge that returns a structured decision con-
taining an answered boolean and supporting evi-dence spans. This TF–IDF step is used only for
selecting chunks within the evaluation auditor and
is independent of the dense retriever evaluated in
CA-RAG.
Clause coverage is computed as:
ClauseCov(ˆy) =1
mmX
j=1I
answered(q j,ˆy) = 1
.
(22)
The auditor additionally stores per-question evi-
dence and rationale for downstream error analysis.
A.5.3 Aggregate Scores
We report similarity, compliance, reliability, and
efficiency metrics as macro-averaged across all do-
mains.
A.5.4 Efficiency Measurement
We report average token usage, end-to-end latency,
and empirical throughput (effective TFLOPs/s). La-
tency is measured per section-generation call and
includes prompt construction, constraint extraction,
retrieval, and decoding:
Tlatency =1
NNX
n=1SX
s=1
T(n,s)
prompt +T(n,s)
constraint
+T(n,s)
retrieval+T(n,s)
decode
(23)
13

Table 6: Sensitivity analysis of the reliability score with
different values of λ. Results are averaged across all
evaluation samples for each domain.
Domainλ= 0.3λ= 0.5λ= 0.7λ= 0.9Comp. Sim.
Healthcare 0.6617 0.6609 0.6600 0.6592 0.6589 0.6628
Finance 0.5808 0.6002 0.6195 0.6389 0.6486 0.5518
Education 0.6499 0.6557 0.6615 0.6672 0.6701 0.6413
Effective TFLOPs/s is reported as an empirical
proxy for throughput under a fixed hardware con-
figuration.
A.6 Sensitivity to Reliability Weighting
Table 6 analyses sensitivity to the weighting param-
eterλ. Reliability increases with larger λvalues in
finance and education, indicating stronger depen-
dence on compliance-oriented metrics. Healthcare
remains comparatively stable across weighting val-
ues. We use λ= 0.7 to prioritise structural com-
pleteness while retaining sensitivity to semantic
similarity. Importantly, method rankings remain
stable across the tested range, indicating that the
gains of CA-RAG are not dependent on a specific
weighting choice.
A.7 Ablation: Retrieval Budget Sensitivity
The effect of retrieval budget differs across meth-
ods. For standard RAG, increasing kfrom 3
to 6 slightly improves compliance ( 0.6547→
0.6615 ), while reliability remains approximately
stable ( 0.6282→0.6259 ). At k= 9 , both com-
pliance and reliability decrease substantially. This
indicates that increasing retrieval depth alone does
not guarantee better downstream performance; ad-
ditional retrieved evidence may remain weakly
aligned with the structural requirements of the gen-
erated document.
In contrast, CA-RAG maintains comparatively
stable performance across retrieval budgets while
consistently achieving higher compliance and reli-
ability than standard RAG. The strongest perfor-
mance occurs at k= 6 , where CA-RAG achieves
a reliability score of 0.6404 . Even at k= 9 , CA-
RAG preserves higher compliance and reliability
than standard RAG. These findings suggest that the
benefits of CA-RAG arise from structurally con-
ditioned evidence selection rather than increased
retrieval quantity alone. In omission-sensitive do-
mains such as finance, retrieving additional evi-
dence is insufficient when the retrieved context
remains structurally incomplete or weakly aligned
with downstream clause requirements.Table 7: Top-k retrieval sensitivity analysis on the fi-
nance domain.
Method Top-k Comp. Rel. Sim.
RAG3 0.6547 0.6282 0.5662
6 0.6615 0.6259 0.5427
9 0.5809 0.5741 0.5582
CA-RAG3 0.6614 0.6306 0.5587
6 0.6742 0.6404 0.5615
9 0.6541 0.6350 0.5904
A.7.1 Reproducibility
All variants share the same retriever, base LLM,
prompt scaffold, chunking strategy, decoding con-
figuration, and evaluation pipeline. Retrieval uses
identical corpora, embedding models, and top- k
settings across methods. Variants differ only in the
source and type of structured constraints injected
before retrieval and generation.
To minimise implementation variance, all exper-
iments use deterministic prompting, fixed genera-
tion parameters, and identical clause-auditing pro-
tocols across domains and runs. Ontology match-
ing and KG construction are largely automated
from policy corpora and domain resources, reduc-
ing manual engineering requirements.
A.8 Full Experimental Results
This appendix presents full per-domain results for
all evaluated models and generation variants, com-
plementing the aggregated results reported in Sec-
tion 5. We also define all abbreviated metric names
that appear in the tables (e.g., Clause Cov. for DSA
coverage score, Lat. for latency, TFLOPs/s for ef-
fective throughput, Sim. for similarity, Comp. for
compliance score), covering the efficiency, compli-
ance, and similarity dimensions. Unless otherwise
stated, all results are reported without RLHF refine-
ment.
A.9 Efficiency and Scalability
Table 11 reports latency and empirical throughput
across retrieval variants. Throughput is reported as
empirical GPU TFLOPs/s measured during infer-
ence under fixed hardware settings. CA-RAG in-
troduces moderate overhead from constraint extrac-
tion and query construction, but remains substan-
tially more efficient than adaptive retrieval base-
lines such as SELF-RAG and FLARE-RAG, which
require iterative retrieval and refinement. SELF-
RAG and FLARE-RAG generally incur higher la-
tency than standard RAG and CA-RAG, although
14

Table 8: Detailed evaluation results on theHealthdomain (without RLHF).
Model Variant Tokens Lat (s) TFLOPs/s Clause Cov. (%) Comp. Sim.
Mistral-7BRAG 1247 21.60 0.42 74.57 0.6731 0.6569
RAG+O 1363 30.27 0.39 76.30 0.6604 0.6526
RAG+KG 1433 31.57 0.43 78.93 0.6490 0.6574
CA-RAG 1555 27.18 0.73 78.07 0.6727 0.6629
SELF-RAG 3236 48.61 2.19 76.30 0.6663 0.6537
FLARE-RAG 1603 53.73 0.47 79.83 0.6802 0.6727
Llama-3.1-8BRAG 1267 16.83 0.63 79.80 0.6479 0.6750
RAG+O 1380 17.10 0.66 80.70 0.6499 0.6699
RAG+KG 1448 18.83 0.62 82.43 0.6143 0.6731
CA-RAG 1577 16.90 0.68 80.70 0.6453 0.6772
SELF-RAG 3343 24.16 2.68 80.70 0.6649 0.6707
FLARE-RAG 1926 24.67 1.45 77.17 0.6845 0.6670
Llama-3.2-3BRAG 1256 19.51 0.64 75.43 0.6652 0.6593
RAG+O 1356 16.34 0.71 78.90 0.6586 0.6676
RAG+KG 1387 15.78 0.85 77.17 0.6489 0.6140
CA-RAG 1556 17.83 0.91 78.07 0.6824 0.6512
SELF-RAG 3196 28.44 4.32 73.67 0.6637 0.6521
FLARE-RAG 1906 42.17 1.06 80.70 0.6554 0.6722
Table 9: Detailed evaluation results on theFinancedomain (without RLHF).
Model Variant Tokens Lat (s) TFLOPs/s Clause Cov. (%) Comp. Sim.
Mistral-7BRAG 1668 18.37 0.70 74.57 0.6267 0.5546
RAG+O 1709 16.73 0.88 74.57 0.6878 0.5229
RAG+KG 1957 19.07 0.97 78.07 0.6577 0.5214
CA-RAG 2118 20.05 0.99 74.57 0.6780 0.5277
SELF-RAG 4425 45.80 2.57 69.30 0.6377 0.5472
FLARE-RAG 2374 58.17 0.73 71.97 0.6384 0.5482
Llama-3.1-8BRAG 1677 18.07 0.78 75.43 0.6615 0.5427
RAG+O 1764 20.37 0.63 70.20 0.6442 0.5613
RAG+KG 1980 24.18 0.63 74.57 0.6571 0.5582
CA-RAG 2064 22.00 0.69 74.57 0.6742 0.5615
SELF-RAG 4619 48.03 2.61 76.30 0.6163 0.5700
FLARE-RAG 2745 42.40 1.30 74.53 0.6405 0.5537
Llama-3.2-3BRAG 1668 13.43 0.97 71.07 0.6442 0.5490
RAG+O 1745 13.40 0.92 71.07 0.6384 0.5468
RAG+KG 1932 14.53 0.99 74.53 0.6357 0.5527
CA-RAG 2064 12.77 1.36 78.07 0.6734 0.5653
SELF-RAG 4473 26.63 4.41 71.03 0.6421 0.5774
FLARE-RAG 2410 31.33 1.33 68.43 0.6320 0.5561
the magnitude varies across model–domain set-
tings. In contrast, CA-RAG achieves improved
omission robustness with comparatively bounded
runtime overhead relative to standard RAG. These
results suggest that retrieval-stage structural condi-
tioning improves structural completeness without
requiring expensive iterative retrieval loops, mak-
ing CA-RAG practical for long-form constrained
generation settings.
A.10 Bootstrap Significance Testing
We performed paired bootstrap significance testing
to evaluate whether improvements in document-
level reliability were statistically significant across
retrieval variants. Testing was conducted across
domains, runs, and model variants using paired
document-level reliability scores. Each bootstrap
sample preserved document-level pairing between
compared methods to isolate relative reliability dif-
ferences under identical evaluation instances. Foreach comparison, we computed the mean paired
difference and estimated 95% confidence intervals
using 5,000 bootstrap resamples.
Confidence intervals excluding zero were treated
as statistically significant. Table 12 shows that CA-
RAG significantly outperformed standard RAG,
SELF-RAG, and FLARE-RAG. In contrast, dif-
ferences relative to the generation-only constraint
baseline were not statistically significant, suggest-
ing that generation-time structural prompting can
partially improve aggregate reliability. However,
the main paper shows that retrieval-stage structural
conditioning more consistently improves omission
robustness and clause-level completeness.
A.11 Ablation: Impact of RLHF Refinement
We analyse RLHF as a post-generation refinement
stage while keeping retrieval and evidence support
fixed. Table 13 reports reliability scores after RLHF
refinement onLlama-3.1-8B. The effect of RLHF
15

Table 10: Detailed evaluation results on theEducationdomain (without RLHF).
Model Variant Tokens Lat (s) TFLOPs/s Clause Cov. (%) Comp. Sim.
Mistral-7BRAG 1253 20.04 0.39 77.20 0.6705 0.6316
RAG+O 1395 19.75 0.44 73.70 0.6911 0.6240
RAG+KG 1549 21.15 0.49 77.17 0.6551 0.5992
CA-RAG 1694 22.85 0.50 76.30 0.6798 0.6313
SELF-RAG 3228 16.36 4.14 78.03 0.6869 0.6216
FLARE-RAG 1912 38.65 0.99 70.17 0.6670 0.6115
Llama-3.1-8BRAG 1302 12.68 0.66 76.30 0.6748 0.6539
RAG+O 1455 10.82 0.87 80.70 0.6339 0.6625
RAG+KG 1539 11.00 0.92 81.57 0.6988 0.6593
CA-RAG 1732 13.34 0.91 81.57 0.6898 0.6671
SELF-RAG 3427 66.38 1.30 85.93 0.6857 0.6574
FLARE-RAG 2018 62.47 0.70 80.67 0.6607 0.6670
Llama-3.2-3BRAG 1282 08.01 1.04 78.93 0.6498 0.6554
RAG+O 1435 08.66 1.11 78.03 0.6813 0.6140
RAG+KG 1578 08.75 1.40 78.07 0.6607 0.6419
CA-RAG 1735 10.34 1.23 78.07 0.6579 0.6386
SELF-RAG 3139 28.84 2.34 67.57 0.6335 0.5775
FLARE-RAG 1915 46.04 0.76 71.07 0.6557 0.6230
Table 11: Latency and empirical throughput (TF/s)
across domains and retrieval variants. Latency (Lat.) is
reported in seconds.
Health Finance Edu.
LLM MethodLat. TF/s Lat. TF/s Lat. TF/s
Mistral-7BRAG 21.6 0.42 18.4 0.70 20.0 0.39
CA-RAG 27.2 0.73 20.1 0.99 22.8 0.50
SELF-RAG 48.6 2.19 45.8 2.57 16.4 4.14
FLARE-RAG 53.7 0.47 58.2 0.73 38.6 0.99
Llama-3.1-8BRAG 16.8 0.63 18.1 0.78 12.7 0.66
CA-RAG 16.9 0.68 22.0 0.69 13.3 0.91
SELF-RAG 24.2 2.68 48.0 2.61 66.3 1.30
FLARE-RAG 24.6 1.45 42.4 1.30 62.5 0.70
Llama-3.2-3BRAG 19.5 0.64 13.4 0.97 8.0 1.04
CA-RAG 17.8 0.91 12.8 1.36 10.3 1.23
SELF-RAG 28.4 4.32 26.6 4.41 28.8 2.34
FLARE-RAG 42.2 1.06 31.3 1.33 46.0 0.76
Table 12: Paired bootstrap significance testing using
document-level reliability scores across domains, runs,
and model variants. Confidence intervals excluding zero
indicate statistically significant differences.
Baseline Mean Diff. 95% CI Significant
RAG +0.0122 [0.0034, 0.0207] Yes
SELF-RAG +0.0171 [0.0024, 0.0352] Yes
FLARE-RAG +0.0116 [0.0002, 0.0236] Yes
GEN-CONSTRAINT+0.0099 [-0.0006, 0.0203] No
varies across domains and retrieval settings. In
some cases, refinement improves stylistic coher-
ence and local fluency, while in others it slightly
reduces reliability, particularly in finance, where
compliance-sensitive phrasing is more fragile.
Importantly, RLHF does not alter the relative
behaviour of retrieval variants, nor does it consis-
tently recover omitted obligations when support-
ing evidence is incomplete. Even when readabil-
ity improves, omission-sensitive clauses such as
transfer safeguards, legal-basis requirements, or
compliance dependencies remain constrained byTable 13: RLHF ablation onLlama-3.1-8B. Values
denote reliability scores after RLHF refinement, with
relative change∆in %.
Method Health Finance Education
RAG0.6554(−0.1) 0.6152(−1.7) 0.6616(−1.0)
RAG+O0.6805(+3.8) 0.6103(−1.5) 0.6665(+3.7)
RAG+KG0.6636(+5.0)0.6300(+0.4) 0.6555(−3.8)
CA-RAG0.6604(+0.8) 0.6033(−5.8)0.6744(−1.7)
the quality and structural completeness of retrieved
evidence. These results suggest that RLHF primar-
ily acts as a lightweight stylistic refinement mech-
anism rather than a substitute for retrieval-stage
structural alignment.
A.12 Additional Structural and Compliance
Trade-off Plots
Figures 4 and 5 provide additional radar plots for
Mistral-7BandLlama-3.2-3B. These plots com-
plement the main paper analysis by showing how
retrieval variants trade off clause compliance, provi-
sion coverage, fairness and balance, domain align-
ment, DSA clause coverage, and overall compli-
ance across domains.
A.13 Qualitative Error Analysis
We analyse omission failures across retrieval vari-
ants to examine retrieval-stage structural align-
ment. Table 14 summarises representative omis-
sion patterns across finance, healthcare, and edu-
cation DSAs. The High/Medium/Low labels pro-
vide descriptive summaries of omission patterns ob-
served during qualitative inspection and should not
be interpreted as quantitative frequency estimates.
Transfer clauses include cross-border transfer obli-
16

Figure 4: Structural and compliance tradeoffs across variants forMistral-7B. Scores are normalised within each
domain across six auditing metrics.
Figure 5: Structural and compliance tradeoffs across retrieval variants forLlama-3.2-3B. Scores are normalised
within each domain across six auditing metrics.
gations and data-sharing conditions; policy clauses
include legal basis and compliance requirements;
procedural clauses include incident response, au-
dit, and review obligations. Common failures in-
volve structurally dependent clauses such asCross-
Border Transfers,Legal Basis,DPIA/TIA2,Inci-
dent Response, andAudit Requirements. These
obligations often depend on evidence distributed
across multiple policy sections, making them dif-
ficult to recover through relevance-only retrieval.
Standard RAG frequently produces semantically
plausible but structurally incomplete outputs. For
example, inThird-Party Transfersection, standard
RAG often retrieves general data-sharing policies
while omitting safeguards such as SCC3or DPIA
obligations. In contrast, CA-RAG retrieves evi-
dence linked to transfer mechanisms and compli-
ance dependencies, improving downstream clause
2Transfer Impact Assessment.
3Standard Contractual Clause.recovery.
Adaptive retrieval methods such as SELF-RAG
and FLARE-RAG improve local coherence but still
omit globally dependent obligations. Similarly,
generation-only constraint injection improves struc-
tural phrasing but cannot reliably recover clauses
unsupported by retrieved evidence. Overall, CA-
RAG reduces omission frequency through retrieval-
stage structural conditioning. Such omissions are
particularly critical in compliance-sensitive set-
tings, where missing obligations may matter more
than small reductions in semantic similarity. Addi-
tional retrieval examples and omission traces are
provided in Appendix A.3.
17

Table 14: Representative omission patterns across re-
trieval variants.
Method Transfer Policy Procedural
RAG High High Medium
SELF-RAG Medium Medium High
FLARE-RAG Medium Low Medium
GEN-CONSTRAINTHigh High Medium
CA-RAG Low Low Low
18