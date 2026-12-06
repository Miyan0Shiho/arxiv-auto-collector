# SLED: Evaluating LLMs as Answerers and Judges for Low-Resource Domain-Specific Legal QAs

**Authors**: Osamah Abduljalil, Hessah Alfurih, Waad Alhoshan

**Published**: 2026-11-30 20:47:46

**PDF URL**: [https://arxiv.org/pdf/2612.00337v1](https://arxiv.org/pdf/2612.00337v1)

## Abstract
Problem: Systematic evaluation frameworks for LLM-based legal question answering (QA) remain underdeveloped, especially in low-resource, non-English domains. Expert validation is costly, LLM judge reliability and self-preference bias remain uncertain, and public benchmarks risk training-data contamination. Purpose: We propose SLED (Systematic LLM Evaluation and Dual-assessment) to jointly assess LLM legal answer quality, judge consistency, and human expert alignment. Methods: SLED is instantiated on Kuwait Labour Law No. 6 of 2010 using 125 contamination-minimised Arabic QA pairs: 16 scenario-based pairs from subscription judicial rulings and 109 from a print-only legal book, mapped to statutory provisions by an experienced Kuwaiti lawyer. Four LLMs (GPT-4o, Qwen, LLaMA-3, DeepSeek) act as answerers and judges using BM25 RAG (K=8) and IRAC prompting. Each judge scores all models (including itself) three times on correctness, completeness, and fluency (1-5 scale, median-stabilised). A 4x4 matrix analyses self-preference bias, and a legal expert reviews 100 stratified answers. Agreement is evaluated using ICC, weighted kappa, Spearman's rho, and Wilcoxon signed-rank tests. Results: LLM judges achieve high within-judge stability (mean ICC=0.92) but low cross-judge correctness agreement (ICC=0.42). Qwen and DeepSeek lead in correctness and completeness, whereas LLaMA-3 trails across metrics and shows the largest self-scoring tendency with weak expert alignment. Cross-model scores excluding self-evaluation align broadly with expert judgment, while retrieval failures reduce correctness by 1.5 points (p=0.009). Conclusion: SLED shows that judge stability does not guarantee cross-evaluator agreement, highlighting the need for cross-model evaluation and targeted human validation in specialised, low-resource legal QA.

## Full Text


<!-- PDF content starts -->

SLED: Evaluating LLMs as Answerers and Judges
for Low-Resource Domain-Specific Legal QAs
Osamah Abduljalil1, Hessah Alfurih2, Waad Alhoshan1*
1*Department of Computer Science, Imam Mohammad Ibn Saud Islamic
University (IMSIU), Riyadh, Saudi Arabia.
2Department of Law, Cardiff University, Cardiff, United Kingdom.
*Corresponding author(s). E-mail(s): wmaboud@imamu.edu.sa ;
Contributing authors: 446016735@sm.imamu.edu.sa ;
Alfuraihh@cardiff.ac.uk ;
Abstract
Problem: Systematic evaluation frameworks for LLM-based legal question an-
swering (QA) remain underdeveloped, particularly in low-resource, non-English
legal domains. Expert validation is costly to scale, and the reliability of LLMs
as judges of legal reasoning, including their susceptibility to self-preference bias,
remains uncertain. T raining-data contamination presents an additional chal-
lenge, as publicly accessible legal benchmarks may have been encountered during
model pretraining. Purpose: W e propose SLED (Systematic LLM Evaluation
and Dual-assessment), a framework that jointly assesses the quality of LLM-
generated legal answers, the consistency of LLM judges, and the alignment of
automated judgments with human legal expertise. Methods: SLED is instan-
tiated on Kuwait Labour Law No. 6 of 2010 using 125 Arabic legal QA pairs
deliberately constructed to minimise training-data contamination. The dataset
comprises 16 scenario-based QA pairs reformulated from judicial rulings accessed
through a subscription-based legal database and 109 QA pairs digitised from a
printed legal reference book with no known digital edition. Relevant statutory
provisions were mapped to the QA pairs by an experienced licensed Kuwaiti
lawyer with approximately 15 years of experience in legal practice, including
employment, tenancy , civil and commercial law. F our LLMs (GPT-4o, Qwen,
LLaMA-3, and DeepSeek) serve as both answerers and judges. Answers are
generated using BM25-based retrieval-augmented generation (RAG; K=8) with
IRAC-guided prompting. Each judge evaluates answers from all four models, in-
cluding its own, three times across correctness, completeness, and fluency (1–5
scale), with scores stabilised using the median. A 4×4cross-evaluation matrix
1
arXiv:2612.00337v1  [cs.AI]  30 Nov 2026

enables analysis of self-preference bias. A stratified sample of 100 answers is inde-
pendently reviewed by a legal expert using the same rubric. Agreement is assessed
using intraclass correlation coeﬀicients (ICC), Cohen’s weighted κ, and Spear-
man’s ρ, with pairwise differences examined using Wilcoxon signed-rank tests.
Results: Individual LLM judges demonstrate high within-judge stability (mean
ICC = 0.92), whereas cross-judge agreement on legal correctness is substantially
lower (ICC = 0.42). Qwen and DeepSeek generally achieve higher correctness
and completeness scores, while LLaMA-3 performs less effectively across the
evaluated dimensions. Cross-model evaluation excluding self-assessment produces
scores broadly consistent with human expert judgment at the group level. Self-
evaluation patterns vary across models and evaluation criteria, with LLaMA-3
exhibiting the largest observed self-scoring tendency and relatively weak expert
alignment. Retrieval failures are associated with a 1.5-point reduction in correct-
ness scores on the five-point scale ( p= 0.009 ). Conclusion: SLED offers a
systematic framework for evaluating domain-specific legal QA by distinguishing
answer quality , judge consistency , and expert-aligned evaluation validity . The
findings demonstrate that stable LLM judgments do not necessarily imply agree-
ment across evaluators, highlighting the importance of cross-model assessment
and targeted human validation. The proposed framework provides a methodolog-
ical foundation for evaluating LLM-based legal QA in specialised, low-resource
settings.
Keywords: Large Language Models, Legal Question Answering, LLM-as-a-Judge,
Self-Preference Bias, RAG, Arabic NLP, Kuwait Labour Law
1 Introduction
The legal domain is among the most knowledge-intensive fields in which accuracy ,
consistency , and interpretability are essential. Legal question answering (QA), in
particular, requires accurate interpretation and application of statutory provisions,
judicial decisions, and doctrinal principles. The emergence of large language mod-
els (LLMs) has prompted growing interest in their ability to support legal reasoning
tasks [ 1,2]. Although recent evaluations have demonstrated promising performance
on legal benchmarks, the reliability of LLM-generated legal answers, particularly in
specialised legal contexts, remains an open research challenge [ 3].
A parallel challenge concerns how such answers should be evaluated. T raditional
text-similarity metrics, such as ROUGE and BLEU, capture lexical correspondence
but cannot adequately assess the legal correctness of generated responses [ 3]. This limi-
tation has motivated the adoption of the LLM-as-a-judge paradigm, in which language
models serve as automated evaluators [ 4,5]. While this approach offers scalability and
reduces dependence on extensive human annotation, it introduces concerns regard-
ing evaluation consistency and systematic biases, including positional, verbosity , and
self-preference biases [ 4,6]. These concerns are particularly consequential in legal QA,
where linguistically convincing answers may contain incorrect interpretations, omit
statutory exceptions, or misapply legal provisions.
2

Despite growing interest in legal AI, existing research has predominantly addressed
English-language legal resources and jurisdictions [ 1]. Arabic legal NLP remains com-
paratively underexplored, particularly for specialised legal reasoning tasks. Existing
contributions include legal judgment prediction, Arabic legal benchmarking, and legal
argument reasoning [ 7–9]. However, the evaluation of open-ended Arabic legal QA,
particularly the reliability of LLMs serving as judges of legally grounded answers, re-
mains insuﬀiciently investigated. This creates a need for evaluation methodologies that
account for both the substantive requirements of legal reasoning and the limitations
of automated assessment.
Another methodological concern is training-data contamination . Publicly available
legal documents and benchmark questions may overlap with LLM pretraining cor-
pora, complicating the interpretation of evaluation outcomes. Reducing the likelihood
of direct exposure to evaluation instances is therefore important when investigating
model performance. Nevertheless, the absence of contamination cannot generally be
established for proprietary models whose training corpora are not fully disclosed.
T o address these challenges, this study proposes SLED (Systematic LLM
Evaluation and Dual-assessment) , a methodological framework for evaluating
LLM-based legal QA in specialised, low-resource domains. SLED is grounded in the
principle that the reliability of automated evaluation should be empirically examined
rather than assumed. The framework integrates three complementary assessment di-
mensions: (i) the quality of LLM-generated legal answers, (ii) the consistency of LLM
judges across repeated evaluations and across models, and (iii) the alignment of auto-
mated judgments with human legal expertise. This distinction enables the framework
to examine whether consistent automated judgments also constitute valid assessments
of legal answer quality .
SLED is instantiated through a case study involving Kuwait Labour Law No. 6 of
2010 and a purposefully constructed dataset of 125 Arabic legal QA pairs designed
to minimise training-data contamination. The dataset comprises 16 scenario-based
questions reformulated from judicial rulings accessed through a subscription-based
legal database and 109 QA pairs digitised from a printed legal reference book with no
known digital edition. The relevant statutory provisions were mapped to the QA pairs
by a practising lawyer holding a master’s degree in law. F our LLMs (GPT-4o, Qwen,
LLaMA-3, and DeepSeek) serve as both answer generators and evaluators. Answers
are generated using BM25-based retrieval-augmented generation (RAG) with IRAC-
guided prompting. A 4×4cross-evaluation design, incorporating repeated judgments
and median-stabilised scoring, enables the investigation of judge consistency and self-
preference bias. Automated evaluations are further compared with blind assessments
conducted by a human legal expert using the same evaluation rubric.
The contributions of this study are as follows:
1. W e propose SLED , a systematic evaluation framework that integrates the LLM-as-
answerer and LLM-as-judge paradigms while explicitly distinguishing legal answer
quality , judge consistency , and alignment with human expert judgment.
2. W e construct a specialised Arabic legal QA dataset comprising 125 instances
from two complementary sources: judicial ruling-derived legal scenarios and OCR-
digitised legal reference material. The dataset construction process is designed to
3

minimise direct training-data contamination, with expert-led mapping of questions
to applicable statutory provisions.
3. W e operationalise a multi-judge, multi-run evaluation methodology using a 4×4
cross-evaluation matrix and median-stabilised scoring, enabling systematic exami-
nation of inter-judge agreement, evaluation stability , and self-preference bias across
multiple legal answer-quality dimensions.
4. W e empirically assess the reliability and expert alignment of LLM judges using
intraclass correlation coeﬀicients (ICC), Cohen’s weighted κ, and Spearman’s ρ, in-
cluding a self-versus-cross evaluation analysis to investigate whether self-assessment
affects agreement with human legal expertise.
5. W e demonstrate the application of SLED to a specialised Arabic legal domain and
provide evaluation procedures and supporting experimental materials to facilitate
reproducibility and adaptation to other legal QA settings.
The remainder of this paper is organised as follows. Section 2reviews background
and related work. Section 3presents the SLED framework. Section 4details the ex-
perimental setup. Section 5presents the experimental findings. Section 6discusses
their implications and limitations. Section 7concludes and outlines future research
directions.
2 Background and Related W ork
This section reviews the relevant literature across four areas that inform the design
of this study: the application of LLMs to legal NLP tasks, the state of Arabic legal
NLP , the use of retrieval-augmented generation in legal question answering, and the
LLM-as-a-judge evaluation paradigm. W e conclude by identifying the research gap
addressed by this work.
2.1 LLMs for Legal NLP
The application of large language models to legal tasks has attracted considerable at-
tention in recent years. Early investigations examined whether general-purpose LLMs
could perform core legal functions such as legal judgment prediction, contract analysis,
and statutory reasoning [ 10,11]. The introduction of LegalBench [ 1], a collaboratively
constructed benchmark comprising 162 legal reasoning tasks, provided the commu-
nity with a standardised evaluation framework and revealed that while frontier models
perform well on certain task types, significant gaps remain in areas requiring nuanced
legal interpretation.
Broader surveys have documented the utility of LLMs across document drafting,
case analysis, compliance monitoring, and legal education [ 2,12]. At the same time,
concerns have been raised regarding the reliability of LLM-generated legal content.
Dahl et al. [ 13] documented substantial hallucination rates in experiments involving
specific, verifiable questions about US federal court cases. These rates concern the
evaluated court-case tasks and should not be interpreted as a universal hallucination
rate for legal QA. Kim et al. [ 14] examined LLM-driven evidence analysis in forensic
settings, highlighting the necessity of domain-specific validation. Cheong et al. [ 15]
4

engaged legal experts to evaluate LLM-generated legal advice and found that while
models can produce fluent responses, substantive legal accuracy remains inconsistent
without grounding mechanisms. These findings underscore that high-stakes legal ap-
plications require task-specific validation, careful attention to authoritative sources,
and explicit assessment of substantive correctness. In Artificial Intel ligence and Law ,
Dugac and Altwicker [ 16] evaluate the identification of textual, systematic, and teleo-
logical interpretation techniques in European Court of Human Rights decisions. Their
experiments illustrate that legal competence is task-dependent and that apparently
similar language-model outputs may involve distinct types of legal interpretation.
Braun [ 17] further shows that legal dataset annotation often hides genuine interpre-
tive disagreement, making transparency regarding legal experts and gold-standard
construction central to evaluation validity .
2.1.1 Structured Prompting for Legal Reasoning and Evaluation
Prompt design is an important mechanism for guiding LLMs towards task-specific
behaviour, particularly in legal applications that require structured justification and
interpretation. The Issue–Rule–Application–Conclusion (IRAC) framework provides
an established structure for legal analysis by separating the identification of legal
issues, relevant legal rules, their application to case-specific facts, and the result-
ing conclusions. Recent research has investigated IRAC-oriented legal reasoning with
LLMs, demonstrating its usefulness as a framework for organising and examining gen-
erated legal analyses [ 18]. Nevertheless, compliance with an IRAC structure should
not be equated with substantive legal correctness, as a logically organised response
may still rely on an incorrect legal provision or interpretation.
Beyond answer generation, structured prompting also plays an important role in
LLM-based evaluation. In the LLM-as-a-Judge paradigm, evaluation prompts define
the assessment criteria, scoring procedures, and expected judgment outputs. Explicit
rubrics can standardise how evaluation tasks are presented across models and evalu-
ation instances [ 4,5]. However, standardised instructions do not necessarily produce
consistent or unbiased judgments. Previous research has identified sensitivity to re-
sponse presentation and evaluation procedures, demonstrating that LLM-generated
assessments may reflect model-specific preferences rather than solely the substantive
quality of the evaluated response [ 4,6].
These considerations establish the rationale for integrating two complementary
prompting strategies within SLED: IRAC-guided answer generation and rubric-guided
evaluation. While the former structures the presentation of legal reasoning, the lat-
ter operationalises the assessment of legal correctness, completeness, and linguistic
fluency . Their combination provides a standardised experimental procedure, but the
reliability and validity of the resulting assessments must be established empirically
rather than assumed from the prompt design.
2.2 Arabic Legal NLP
Despite the breadth of work on LLMs for legal tasks, the vast majority has focused on
English-language jurisdictions, predominantly common law systems. Arabic remains
5

comparatively underrepresented in legal NLP research, notwithstanding increasing in-
terest in Arabic-specific models and evaluation resources [ 19]. This gap is compounded
by the linguistic characteristics of Arabic legal text: its rich morphology , the distinc-
tion between Modern Standard Arabic (MSA) and the formal legal register used in
legislation and judicial opinions, and the absence of standardised NLP resources for
Gulf legal systems.
The development of Arabic-centric LLMs such as Jais [ 20] has expanded the ca-
pacity for Arabic language processing. However, benchmarks for evaluating LLMs on
Arabic legal tasks remain scarce. Hijazi et al. [ 8] developed ArabLegalEval, a multitask
Arabic legal knowledge benchmark comprising question-answering, multiple-choice,
and translated LegalBench-style tasks, with resources drawn from Saudi legal materi-
als. It should therefore not be described as an exclusively multiple-choice benchmark.
Abu Shairah et al. [ 9] developed ALARB for Arabic legal argument reasoning from
Saudi case material, including verdict-related and intermediate legal reasoning tasks.
Its reported use of LLM-based evaluation makes it an especially relevant comparator,
rather than evidence that Arabic legal evaluation has been restricted to classification.
In legal judgment prediction, Ammar et al. [ 7] evaluated LLaMA-7B, Jais-13B, and
GPT-3.5-turbo on Arabic commercial court decisions, highlighting the challenges that
Arabic legal text poses for current models.
T wo observations are particularly relevant to the present study . First, the promi-
nent Arabic legal benchmarks reviewed here are strongly associated with Saudi legal
materials; their conclusions cannot automatically be transferred to the statutory and
adjudicative context of Kuwaiti labour law. Second, existing Arabic resources already
include QA and multi-step reasoning, so the remaining methodological gap is not the
mere absence of open-ended Arabic tasks. Rather, the selected studies do not report
the particular combination evaluated in SLED: repeated evaluations by several LLM
judges, systematic separation of self- and cross-evaluation, and dimension-specific
comparison against a Kuwaiti labour-law expert. This framing concerns the stud-
ies compared here and is not an exhaustive claim about every Arabic legal NLP
publication.
2.3 Retrieval-Augmented Generation for Legal QA
Retrieval-augmented generation (RAG), introduced by Lewis et al. [ 21], combines
parametric language model knowledge with non-parametric retrieval from external
document collections. By conditioning generation on retrieved evidence, RAG pro-
vides an opportunity to ground responses in external evidence, but does not by itself
ensure legally correct interpretation or prevent hallucination. This property makes
RAG particularly relevant to legal applications, where answers must be grounded in
specific statutory provisions, case law, or regulatory text.
The legal domain has seen increasing adoption of RAG-based architectures. Hindi
et al. [ 22] provided a comprehensive survey of RAG applications in legal technol-
ogy , identifying precision and interpretability as key challenges. Pipitone and Houir
Alami [ 23] introduced LegalBench-RAG, the first benchmark for evaluating the re-
trieval component of RAG systems in legal settings. Park et al. [ 24] proposed LRAGE,
6

an evaluation tool for legal RAG that supports multilingual benchmarks and en-
ables systematic investigation of how retrieval accuracy affects downstream generation
quality .
Related work in Artificial Intel ligence and Law also provides useful comparators.
Kang et al. [ 18] construct an expert-annotated Malaysian contract-law dataset with
54 scenarios organised around IRAC, and investigate whether a structured knowl-
edge base improves legal issue, rule, application, and conclusion generation. Italiani et
al. [ 25] study synthetic data and knowledge distillation for legal question answering,
including document retrieval. Their emphasis is primarily on improving answer pro-
duction, whereas the present study examines whether evaluations of generated legal
answers are dependable. A critical finding from this line of research is that RAG does
not eliminate hallucination in legal contexts. Magesh et al. [ 26] conducted the first
systematic evaluation of commercial RAG-based legal research tools and found hallu-
cination rates ranging from 17% to 33%, and identified continuing factual reliability
problems in retrieval-supported legal research. This highlights the importance of eval-
uating retrieval and generation quality independently—a design principle adopted in
the present work.
Much influential legal RAG evaluation has used English-language resources; how-
ever, it would be unjustified to claim that no Arabic statutory RAG application exists
without a comprehensive review. The distinctive focus here is evaluation of generated
Arabic statutory answers and the trustworthiness of the LLM judges assessing them.
2.4 LLM-as-a-Judge
The use of LLMs as automated evaluators—commonly referred to as the LLM-
as-a-judge paradigm—has emerged as a scalable alternative to human evaluation.
Zheng et al. [ 4] introduced this paradigm alongside the MT-Bench and Chatbot
Arena benchmarks, reporting substantial correspondence with human preferences for
the conversational benchmarks they evaluated. Their work also identified several
systematic biases, including positional bias, verbosity bias, and self-enhancement bias.
W ang et al. [ 6] provided further evidence that LLMs are not fair evaluators, ex-
hibiting inconsistent behaviour depending on the presentation order of candidate
responses. Jiang et al. [ 5] offered a comprehensive survey categorising LLM-as-a-judge
approaches by input format (pointwise, pairwise, listwise), evaluation criteria, and bias
mitigation strategies. The survey identified domain expertise and prompt sensitivity
as ongoing challenges, particularly in specialised fields where surface-level fluency may
not correlate with substantive correctness.
In the legal domain, the LLM-as-a-judge paradigm carries particular risks. Guitton
et al. [ 27], in Artificial Intel ligence and Law , investigate identification of open-textured
regulatory language, an inherently interpretation-sensitive setting. Braun [ 17] simi-
larly cautions that a single legal gold standard can conceal substantive disagreements.
These works reinforce the need to distinguish model agreement from expert-grounded
validity . Zhang et al. [ 3] argued that models which themselves struggle with legal
reasoning cannot be expected to reliably assess the legal soundness of other models’
outputs. Despite this concern, some recent studies have adopted single-model LLM
judges for legal evaluation—for instance, Abu Shairah et al. [ 9] used GPT-4o as a sole
7

judge for Arabic verdict prediction—without cross-model comparison or systematic
validation against human experts.
A related question is whether LLMs favour answers generated by the same model.
General-domain studies document evaluator biases [ 4,6]; however, a high self-assigned
score does not alone establish self-preference, because judges can differ systemati-
cally in overall severity . The relevant empirical distinction is between (i) repeated-run
stability , (ii) agreement across independent judges, (iii) relative self-versus-cross
scoring after considering general judge tendencies, and (iv) agreement with expert
legal evaluation. SLED operationalises these perspectives for Arabic statutory QA,
while acknowledging that the analysis is observational and cannot establish causal
self-preference from the diagonal of a scoring matrix alone.
2.5 Research Gap and Contributions
The foregoing studies establish progress in several connected directions: broad le-
gal reasoning benchmarks [ 1], Arabic legal knowledge and argument resources [ 8,9],
retrieval-focused legal QA evaluation [ 23,24], and studies of the role of legal expertise
in constructing labels and interpretations [ 16,17,27]. However, strong answer gener-
ation, accurate retrieval, consistent automated judging, and agreement with qualified
lawyers are distinct empirical properties. Evidence for one does not establish the
others.
T able 1positions the present case study against representative prior work. W e
compare documented methodological features rather than equating the absence of
discussion in a paper with proof that a feature was never considered. The table is
selective, not a systematic census of the Arabic legal AI literature.
The comparison supports a narrower research gap than a claim that Arabic le-
gal QA or LLM-based evaluation has never been studied. Specifically , the selected
literature does not establish a unified protocol for measuring, within the same domain-
specific Arabic legal QA experiment, answer quality under several judges, within-judge
stability over repeated runs, across-judge agreement, systematic self-versus-cross
discrepancies, and alignment with a qualified legal reviewer. SLED addresses this com-
bined methodological problem. Its case study is restricted to Kuwaiti labour law, and
it does not by itself establish transferability to other legal systems.
8

T able 1 Positioning of representative studies relevant to legal QA evaluation. LJ: LLM-as-judge;
HE: human/expert involvement; SB: explicit self-versus-cross judging analysis. Y = documented; P
= related or partial; NR = not established as a core component in the cited study.
Study Lang. Jur. Primary task Output
formatRAG LJ HE SB
Guha et al. [ 1] EN US Legal reasoning
benchmarkStructured
and mixedNR NR Y NR
Zheng et al. [ 4] EN Gen. LLM response
evaluationOpen re-
sponsesNR Y Y P
Magesh et
al. [ 26]EN US Legal research
tool auditOpen re-
sponsesY NR Y NR
Pipitone and
Alami [ 23]EN US Legal evidence
retrievalRetrieved
passagesY NR NR NR
Park et al. [ 24] Multi Multi Legal RAG eval-
uationRetrieval/
generationY NR NR NR
Hijazi et al. [ 8] AR SA Arabic legal
benchmarkQA/MCQ/
legal tasksNR NR NR NR
Abu Shairah et
al. [ 9]AR SA Legal argument
reasoningV erdict/
reasoningNR Y NR NR
Kang et al. [ 18] EN MY IRAC scenario
analysisStructured
analysisP NR Y NR
SLED (this
study)AR KW Statutory le-
gal QAGenerated
open an-
swersY Y Y Y
HE includes expert task design, annotation, or human response evaluation; it does not
imply that all studies measured judge–expert agreement. Zheng et al. examine general
evaluator biases, not SLED’s specific self-versus-cross design. “Gen. ” = general domain;
“Jur. ” = jurisdiction.
3 The SLED F ramework
Legal question answering poses a fundamental evaluation problem: correctness is not
merely a matter of surface-level linguistic quality , but of domain-specific legal rea-
soning. Reliable evaluation requires assessing whether an answer accurately interprets
relevant legal provisions, covers the necessary legal issues, conditions, and exceptions,
and applies the law appropriately to the facts. T raditional evaluation relies on human
expert review, but such review is costly , scarce, and diﬀicult to scale in specialized
legal domains. At the same time, simply replacing human judges with LLM judges
introduces a second problem: whether LLM judges can themselves be trusted as evalu-
ators of legal reasoning. This question is often assumed rather than directly examined.
The SLED framework is designed to operationalize this question.
W e propose SLED (Systematic LLM Evaluation and Dual-assessment ) as a con-
ceptual framework for evaluating legal QA systems in contexts where LLMs serve dual
roles: as answer generators and as evaluators. The central premise of SLED is that
evaluation validity should be measured rather than assumed. The framework is espe-
cially suited to low-resource and specialized legal domains, where exhaustive expert
annotation is impractical but targeted expert validation remains possible.
SLED addresses a critical gap between two constraints in legal AI evaluation: ex-
haustive expert review is impractical and expensive, while unchecked LLM evaluation
9

is unvalidated and opaque. SLED provides a middle path: systematic LLM-based eval-
uation grounded in targeted expert assessment, with explicit measurement of judge
reliability , bias, and validity .
SLED rests on three core premises. First, judge reliability matters : an evalu-
ator’s consistency is as important as its apparent agreement with expert judgment.
An LLM judge that produces highly variable scores across repeated runs cannot be
treated as reliable, even if it occasionally agrees with human experts. Second, legal
evaluation is multi-dimensional : legal answer quality involves distinct dimensions,
including correctness of legal interpretation, completeness of issue coverage, and clar-
ity of legal reasoning. A single overall score risks obscuring whether an answer fails
because of legal misunderstanding, omission of relevant issues, or poor linguistic and
argumentative presentation. Third, expert grounding is necessary but must be
used strategically : human legal validation is needed to avoid circular evaluation in
which LLMs judge LLMs in isolation, but expert time should be directed toward a
targeted sample that tests specific claims about judge reliability and validity . The
framework is depicted in Figure 1.
Figure 1 SLED Framework architecture: Three functional components (Generation, Judgment, Val-
idation) process the legal QA corpus and produce three interconnected analytical reports. Green
boxes represent data outputs; yellow boxes represent analysis outputs. The framework separates in-
variant architectural elements from variable domain-specific instantiations.
10

SLED translates these premises into an evaluation architecture consisting of three
functional components and three analytical outputs, with explicit mechanisms for
detecting systematic bias in LLM judgment.
3.1 F unctional Components
The first component is the generation component . This component specifies how
LLMs are prompted to produce legal answers. In legal QA, answer generation should
be guided by structured reasoning, such as issue–rule–application–conclusion orga-
nization, and by relevant domain context, such as statutory provisions or other
authoritative legal materials. The prompt template functions as a unit of generaliza-
tion: it should be reproducible and domain-appropriate, while remaining independent
of any single model. The generation component is model-agnostic; RAG retrieval and
IRAC-guided prompting are implementation choices in the present case study rather
than mandatory components of SLED.
The second component is the judgment component . This component speci-
fies how LLMs evaluate generated answers. SLED uses an explicit, multi-dimensional
rubric with ordinal scores, applied independently by multiple LLM judges across re-
peated runs. The rubric dimensions are domain-defined, but formally comparable
across instantiations. F or example, in legal QA, answer quality may be evaluated
through Correctness (accurate interpretation of statutory provisions in context),
Completeness (coverage of relevant legal conditions, exceptions, and sub-issues), and
Fluency (clarity of legal reasoning, professional tone, and IRAC structure). The key
principle is that multi-run evaluation with stability measurement replaces single-shot
judgment as the basis for LLM-based assessment.
The third component is the validation component . This component specifies
how expert judgment anchors the evaluation system. Expert validation is conducted
through blind review of a stratified sample using the same rubric applied by the LLM
judges. This makes it possible to examine whether LLM judges align with expert legal
assessment, whether alignment differs across evaluation dimensions, and whether some
judges are more reliable or valid than others.
3.2 Analytical Outputs and Bias Detection
SLED produces three classes of analytical output, each answering a distinct evaluation
question and enabling detection of specific systematic biases.
First, answer quality assessment asks: which generated answers are legally
sound? This is measured through cross-model evaluation matrices in which each LLM
judge evaluates each generated answer. The resulting scores allow answer quality
to be compared across answer-generating models and across evaluation dimensions.
Critically , this design enables detection of self-preference bias : by comparing self-
evaluation scores (diagonal of the cross-evaluation matrix) against cross-evaluation
scores (off-diagonal), the framework reveals whether judges systematically inflate or
deflate scores for their own outputs. The bias magnitude is quantified as:
∆ self= Score self−Score cross
11

where positive values indicate that a model scores its own answers above the other
judges’ mean, and negative values indicate the reverse. Importantly , this difference
provides a descriptive indicator of potential self-preference rather than definitive
evidence of bias. Differences in judges’ general scoring severity may also influence
the observed contrast. Accordingly , self-versus-cross comparisons are computed sepa-
rately for each evaluation metric and interpreted alongside inter-judge agreement and
alignment with human expert assessments.
Second, judge consistency measurement asks: which LLM judges are reliable?
This is measured by examining stability across repeated evaluations and agreement
across judges. Within-judge stability can be assessed using repeated-run reliability
measures such as ICC (3,1) (two-way mixed effects, consistency), while across-judge
agreement can be assessed using measures such as ICC (2,1) (two-way random effects,
absolute agreement). Repeated-run stability , agreement across independent judges,
and alignment with expert ratings are three distinct statistical properties. SLED treats
consistency as analytically separate from validity: a judge may be stable but systemat-
ically misaligned with expert judgment, or relatively aligned with experts on average
but unstable across runs. By computing ICC separately for each evaluation metric,
the framework reveals metric-specific consistency patterns : whether judges are
equally reliable when evaluating legal correctness versus linguistic fluency , or whether
some dimensions are inherently more diﬀicult to judge reliably .
Third, judge validity assessment asks: do LLM judges align with human le-
gal expertise? This is measured by comparing LLM scores with expert ratings on
the stratified validation sample, using agreement and association measures such as
Cohen’s weighted κ, ICC (2,1), and Spearman’s ρ. By computing these measures sep-
arately for each evaluation dimension, SLED enables detection of metric-specific
alignment patterns : whether judges align with experts equally well across all di-
mensions or whether alignment is stronger for fluency evaluation than for correctness
evaluation. This reveals whether judge–expert disagreement is random, systematic
across all dimensions, or concentrated in particular aspects of legal reasoning.
3.3 Comparison with Existing Evaluation F rameworks
T o further contextualise the contributions of the proposed framework, T able 2com-
pares SLED against established evaluation approaches across key methodological
dimensions. The comparison includes MT-Bench [ 4], a widely adopted general-domain
LLM evaluation framework; ARES [ 28], an automated RAG evaluation system;
LegalBench-RAG [ 23], the first RAG benchmark for the legal domain; LRAGE [ 24], a
multilingual legal RAG evaluation tool; and ArabLegalEval [ 8], the first Arabic legal
LLM benchmark. As the table illustrates, the selected approaches address overlap-
ping aspects of LLM evaluation—general-domain judging, RAG retrieval assessment,
or Arabic legal benchmarking. SLED does not claim these individual techniques as
new; its methodological contribution is to operationalise their combination through
repeated cross-model legal judgments, descriptive self-versus-cross comparisons, and
targeted assessment of alignment with a legal expert. This integrated design is exam-
ined in the context of open-ended Arabic legal QA, where substantive legal correctness
cannot be assessed through surface-level answer similarity alone.
12

T able 2 Comparison of SLED with selected evaluation approaches. “NR” indicates not established
as a core component in the cited publication; P indicates partial or related coverage.
DimensionMT-Bench
[4]ARES
[28]LB-RAG
[23]LRAGE
[24]ArabLE
[8]SLED
Scope and Domain
Domain General General Legal Legal Legal Legal
Language EN EN EN Multi AR AR
Jurisdiction — — US Multi SA KW
T ask and Data Characteristics
QA format Open Open — Open MCQ Open
Dataset type Curated Mixed Curated Curated Curated Cases + QA
RAG-grounded NR ✓ ✓ ✓ NR ✓
RAG retrieval
eval.NR ✓ ✓ ✓ NR ✓
Evaluation Methodology
Multiple LLM
judgesP NR NR NR NR ✓
Cross-model judg-
ingNR NR NR NR NR ✓
Judge stability
checkNR NR — — — ✓
Self-preference
biasP NR — — — ✓
Human evaluation ✓ P NR NR NR ✓
Shared LLM–
expert rubricNR NR — — — ✓
Statistical Analysis
IRR (ICC) NR NR NR NR NR ✓
Pairwise agree-
ment ( κ)P NR NR NR NR ✓
Significance test-
ingNR ✓ NR NR NR ✓
Reproducibility
Dataset availabil-
ityPublic Public Public Public Public Restricted
Replication mate-
rialY es Y es Y es Y es NR Partial
SLED is not a single evaluation procedure, but a generalizable evaluation structure
that can be instantiated across legal domains, languages, models, and rubric designs. It
separates invariant elements from variable elements . The invariant elements are
the three-component architecture, the multi-judge and multi-run evaluation design,
the separation of judge reliability from judge validity , and the requirement for expert
grounding. The variable elements include the legal domain, the language, the selected
LLMs, the rubric dimensions, the number of runs, and the size and composition of
the expert validation sample.
This separation supports comparability across instantiations by keeping the evalu-
ation architecture fixed while allowing domain-specific adaptation. F or example, SLED
13

may be instantiated for labour law, contract law, regulatory compliance, criminal law,
or other specialized legal domains. It may also be adapted to different languages and
legal systems, provided that the rubric is aligned with the relevant legal context and
that expert validation is available for at least a targeted sample.
SLED makes three conceptual contributions to legal AI evaluation. First, it op-
erationalizes the distinction between judge consistency and judge validity . Judge
consistency asks whether the same evaluator gives stable scores across repeated runs;
judge validity asks whether those scores align with expert legal judgment. These two
concepts are often conflated in LLM-based evaluation, but they have different im-
plications for trustworthiness. A judge may be highly consistent (low variance) but
systematically biased away from expert judgment (low validity), or conversely , may
be unreliable (high variance) but unbiased on average (moderate validity). SLED
measures both, enabling diagnosis of the root cause of judge failure.
Second, SLED argues that multi-dimensional evaluation is necessary for legal rea-
soning. Collapsing correctness, completeness, and fluency into a single score obscures
whether an answer is legally wrong, legally incomplete, or merely poorly expressed.
This distinction is especially important in legal QA, where a fluent answer may still
be misleading if it omits statutory conditions, exceptions, or qualifications. Moreover,
by measuring judge reliability and validity separately for each dimension, SLED re-
veals whether the challenge of legal evaluation is consistent (all dimensions are hard to
judge reliably) or specific (judges struggle with correctness but easily assess fluency).
Third, SLED frames expert validation as targeted hypothesis testing rather than
exhaustive re-annotation. In low-resource legal settings, the purpose of expert valida-
tion is not to replace the entire LLM-based evaluation process, but to test whether
LLM judges are stable, align with expert judgment, and exhibit patterns consistent
with potential scoring bias. This makes expert time a strategic resource and provides
a scalable path for evaluating legal QA systems when full expert review is impractical.
3.4 Scope of Application and F ailure Modes
SLED is appropriate for evaluation contexts where three conditions hold: first,
domain-specific correctness is central to answer quality; second, LLM judges are be-
ing considered as scalable evaluators; and third, expert validation is possible but
limited. These conditions are common in legal AI, particularly in specialized and
low-resource domains. They may also arise in other expert-dependent fields, such as
medical reasoning, regulatory compliance, and scientific fact-checking.
SLED has clear boundary conditions. If no expert validator is available, the
framework cannot establish expert-aligned judge validity and thus cannot ground the
evaluation system. If the rubric is poorly defined, reliability or expert alignment may
deteriorate, but repeated scoring cannot itself repair ambiguity in the assessment
criteria. If the evaluated answers exhibit limited variation in quality , the resulting
restriction of score variance may reduce the interpretability and stability of ICC es-
timates. Consequently , reliability coeﬀicients should be interpreted in relation to the
distribution of evaluated answer quality and variability among judges. If the legal do-
main has no clear ground truth or multiple plausible interpretations, expert validation
14

will itself be unreliable, limiting the framework’s ability to measure judge validity .
These boundary conditions should be assessed before instantiating SLED.
In the present study , SLED is instantiated through Arabic legal QA over Kuwaiti
Labour Law No. 6 of 2010, a specialized legal domain with statutory reference ma-
terials and available expert validation, while recognising that some legal questions
admit multiple defensible interpretations. However, the framework is designed to be
adaptable beyond this case, provided that the invariant elements remain fixed and
the domain-specific rubric is carefully defined.
4 Experimental Setup: Kuwait Labour Law
This section describes the application of the SLED framework to the domain of
Kuwaiti labour law. W e present the research questions, the dataset construction, the
system architecture and its components, and the evaluation methods used to answer
each research question.
4.1 Research Questions
The experiments are guided by three research questions, each targeting a distinct layer
of the SLED evaluation pipeline:
RQ1 (LLM-as-Answerer — Generation): How effectively do LLMs generate legally
accurate answers to Kuwaiti labour law questions within an IRAC-guided RAG
framework, as measured by correctness, completeness, and fluency?
RQ2 (LLM-as-Judge — Consistency): How consistent are LLMs when serving as
judges of Arabic legal QA, both within individual judges across repeated evaluations
and across judges?
RQ3 (LLM-as-Judge — Human Alignment): How well do LLM judges align with a
human legal expert, and how does expert alignment differ between self-evaluation and
cross-evaluation?
RQ1 addresses the generation capability of LLMs in a specialised Arabic legal
domain. RQ2 and RQ3 jointly assess the reliability of the evaluation instrument: RQ2
examines whether LLM judges produce stable and mutually consistent scores, while
RQ3 validates those scores against expert human judgment and examines patterns of
potential self-preference. T ogether, the three questions determine both whether LLMs
can answer Arabic legal questions and whether their automated evaluation can be
trusted.
4.2 Dataset Construction
The evaluation dataset comprises 125 Arabic legal question–answer (QA) pairs con-
cerning Kuwait Labour Law No. 6 of 2010, drawn from two complementary sources.
The dataset was deliberately constructed to minimise the risk of training-data contam-
ination, with grounds for considering verbatim exposure of the evaluation instances
during LLM pretraining unlikely . This assessment rests on two considerations: (1)
the 16 ruling-derived questions were independently formulated as legal scenarios from
15

rulings accessed through a subscription-based legal database, rather than reproduc-
ing the original judgments; and (2) the remaining 109 QA pairs were digitised from a
specialised printed legal reference book for which, according to its lead author, no dig-
ital edition exists. These characteristics suggest a low risk of verbatim contamination,
although overlap with proprietary training corpora cannot be conclusively ruled out.
The first source comprises 16 judicial rulings accessed through a subscription-based
Kuwaiti legal database. The rulings were purposively selected to represent disputes
affecting both employees and employers and to cover varying levels of complexity , from
direct statutory application to more involved legal reasoning or calculations, such as
end-of-service benefit claims. The research team abstracted the legally relevant facts
and reformulated each dispute as an Arabic legal scenario. Reference answers were
derived from the courts’ reasoning and decisions together with the applicable statutory
provisions.
The second source comprises 109 existing QA pairs from a printed specialist com-
mentary on Kuwaiti labour law authored by a practising lawyer. The research team
digitised the relevant material using optical character recognition (OCR), with written
permission from the author to use the material for research purposes. The absence of
a known digital edition reduces the likelihood of verbatim exposure through publicly
accessible online corpora.
Each QA pair was mapped to relevant provisions of Kuwait Labour Law No. 6 of
2010 by the third author, a practising lawyer holding a master’s degree in law. The
legal annotator identified the applicable articles and verified their relevance to the
questions and reference answers. These mappings provide the reference for article-
level retrieval analysis and a legal basis for reviewing generated answers. The retrieval
metrics reported in this study are calculated on the 16 ruling-derived scenarios for
which the retrieval-analysis subset was assembled; they should not be interpreted
as retrieval performance across all 125 QA pairs. Data access and redistribution are
governed by the permissions described in the Data A vailability statement.
4.3 System Architecture and Components
The experimental pipeline comprises four components, illustrated in Figure 2. The
pipeline proceeds from retrieval and generation to automated evaluation, with a
separate, blinded expert review used to assess automated judgments.
4.3.1 Component 1: Legal Corpus and BM25 Retrieval
The full text of Kuwait Labour Law No. 6 of 2010 was indexed using BM25 (Okapi
variant), with each article treated as a single document. F or each of the 125 questions,
the top K=8 articles were retrieved along with their BM25 similarity scores. The same
retrieval output was provided to all four LLMs, holding retrieved context constant
across answerers. Observed differences may nevertheless reflect factors beyond legal
reasoning, including instruction-following and Arabic language performance.
16

Figure 2 Architecture of the SLED evaluation pipeline. Component 1 retrieves relevant articles
from Law No. 6 using BM25 ( K=8). Component 2 generates answers across four LLMs using IRAC-
based chain-of-thought prompting with the retrieved articles as context. Component 3 constructs a
4×4cross-evaluation matrix in which each LLM judges all 500 answers three times on correctness,
completeness, and fluency, with scores stabilised via median. Component 4 validates a stratified
sample of 100 answers through blind expert review using the identical rubric. The three research
questions (RQ1–RQ3) map to specific components as detailed in Table 3.
4.3.2 Component 2: IRAC-Based Answer Generation
F our LLMs were selected as answer generators: GPT-4o (OpenAI), Qwen-Max
(Alibaba), LLaMA-3.1-70B-Instruct (Meta), and DeepSeek-Chat (DeepSeek). The se-
lection balances proprietary and open-weight models with different architectures and
multilingual capabilities. GPT-4o serves as a reference given its dominant role as both
a baseline and a judge in prior evaluation studies [ 4,5]. Qwen offers strong multilin-
gual and Arabic coverage, while LLaMA-3.1 and DeepSeek represent widely adopted
open-weight alternatives used as contrasting model families in the evaluation. All
models were accessed through OpenAI-compatible API endpoints.
Each LLM received the question and the eight retrieved articles as input, struc-
tured within a prompt requesting reasoning organised according to the IRAC legal
analysis framework. IRAC (Issue, Rule, Application, Conclusion) is a standard analyt-
ical structure used by lawyers to organise legal arguments. Its adoption as a prompting
strategy guides the model to identify the legal issue, cite the relevant rule from the
17

retrieved articles, apply it to the facts of the question, and state a conclusion. The
generation temperature was set to 0.0 across all models to reduce sampling variabil-
ity; this setting does not guarantee identical outputs across providers or runs. Each
model generated one answer per question, yielding 4×125 = 500 generated answers
in total; the three repeated runs described below concern evaluation by judges, not
answer generation.
IRAC-Guided Answer-Generation Prompt. The answer-generation com-
ponent operationalises legal reasoning through a structured prompt based on the
Issue–Rule–Application–Conclusion (IRAC) framework. F or each legal question, the
prompt combines the question with the top eight statutory provisions retrieved by
BM25 and instructs the answer-generating LLM to organise its response into four el-
ements: (i) Issue , identifying the legal question or dispute; (ii) Rule , identifying and
citing the relevant statutory provisions; (iii) Application , relating those provisions to
the facts of the question or scenario; and (iv) Conclusion , providing a direct legal an-
swer. This common prompt structure is applied to all four answer-generating LLMs to
standardise the expected response format and facilitate comparisons of their outputs.
The retrieved statutory context serves as the legal grounding for the response, while
the IRAC structure makes the model’s stated legal justification more inspectable.
Nevertheless, adherence to the requested structure does not itself establish the cor-
rectness of the selected provisions or their interpretation. The full prompt template
is provided in Appendix A.
Expert-Informed Prompt Development and Pilot T esting. Both the
answer-generation and LLM evaluation prompts (cf. Section 4.3.3 ) were examined dur-
ing preliminary testing using a pilot set of Kuwaiti labour-law questions, with input
from the legal expert co-author, a former licensed Kuwaiti lawyer with approximately
15 years of legal practice. This preliminary review considered whether the generation
instructions reflected the requirements of legal reasoning and whether the evaluation
rubrics adequately represented correctness, completeness, and fluency in Arabic legal
answers. The expert’s involvement provided domain-specific guidance in assessing the
suitability and clarity of the prompt instructions before the main experiment. This
process constituted a qualitative assessment of prompt suitability rather than a formal
statistical validation of prompt effectiveness or evaluator reliability .
4.3.3 Component 3: Cross-Model LLM Evaluation
Each of the four LLMs served as a judge, evaluating all 500 generated answers using
a study-specific, expert-informed rubric comprising three dimensions, each scored on
a five-point ordinal scale. The use of explicit evaluation criteria and rubric-guided
LLM judging is informed by prior work on LLM-based evaluation [ 4,5]; however, the
particular dimensions and score anchors used here were operationalised for Arabic
legal question answering and should not be regarded as a previously validated legal
assessment instrument. The rubric was examined during preliminary pilot testing with
input from the legal expert co-author. Its dimensions are:
18

• Correctness : whether the answer reaches a legally sound conclusion based on the rel-
evant provisions of Kuwait Labour Law No. 6 of 2010, with accurate interpretation
and application of those provisions.
• Completeness : whether the answer addresses the relevant legal issues, including
applicable conditions, exceptions, and sub-issues necessary to resolve the question.
• Fluency and human-likeness : whether the Arabic legal answer is clear, coher-
ent, professionally expressed, and appropriately structured, without assessing its
substantive legal correctness or completeness.
Each dimension was assessed using a separate criterion-specific judge prompt with
explicitly defined anchors for scores from 1 to 5. The same metric definitions, scoring
instructions, and response format were used for all four LLM judges, including self-
evaluation and cross-model evaluation. This standardised the procedure within the
study , rather than establishing that the rubric had been externally validated or that
different judges necessarily interpreted its criteria identically . The complete judge
prompts and their scoring descriptors are reproduced in Appendix B.
Each judge evaluated each of the 500 generated answers independently in three
judging rounds at a temperature of 0.3, allowing limited sampling variation across
runs. F or each judge–answer–dimension combination, the median of the three scores
was retained as the stabilised rating. The resulting 4×4cross-evaluation design in-
cludes assessments of a model’s own answers (diagonal) and answers generated by the
other three models (off-diagonal). In total, the procedure produced 4×500×3×3 =
18,000 raw dimension-level scores, reduced to 4×500×3 = 6 ,000 median-stabilised
scores.
4.3.4 Component 4: Human Expert V alidation
A stratified random sample of 100 unique answers was selected from the 500 generated
answers for independent human expert validation. The sample was balanced across
the four answer-generating LLMs (25 answers per model), and each legal question
appeared only once in the validation subset. Selection was random within the model
strata. The three repeated LLM evaluations were used for judge-stability assessment
and did not produce additional generated answers or constitute separate sampling
strata.
The selected answers were independently assessed by the legal expert co-author, a
former licensed Kuwaiti lawyer with approximately 15 years of professional legal expe-
rience spanning employment, tenancy , civil, and commercial law. Her extensive legal
practice provides domain-specific expertise for evaluating statutory interpretation,
legal reasoning, and the applicability of Kuwaiti labour-law provisions. The expert
applied the same five-point rubric used by the LLM judges to assess correctness,
completeness, and fluency . The review was blind to the answer-generating model’s
identity .
The human legal expert subsequently applied the same three evaluation dimensions
and five-point scoring scale (cf. Section 4.3.3 ) to a stratified sample of 100 generated
answers. This shared assessment structure enabled judge–expert comparisons, while
19

repeated LLM judging enabled separate analyses of within-judge stability and across-
judge agreement. Agreement with the expert was assessed empirically rather than
inferred from shared rubric instructions.
4.4 Evaluation Methods
T able 3summarises the mapping between research questions, evaluation methods, and
the system components they assess.
T able 3 Mapping of research questions to evaluation methods and system components.
RQ Evaluation Method Component
RQ1 Cross-model mean (excluding self); Wilcoxon
signed-rank test (Bonferroni corrected).Component 2
(Generation)
Recall@8, Precision@8, F1@8; Spearman’s ρ
(retrieval–quality association).Components 1 + 2
(Retrieval and
Generation)
RQ2 ICC(3,1) for within-judge stability; ICC(2,1) for
across-judge agreement.Component 3 (LLM
Judges)
RQ3 ICC(2,1) with and without expert; Cohen’s weighted
κ; Spearman’s ρ(judge–expert association);
self-versus-cross ∆.Components 3 + 4 (LLM
Judges and Human
Expert)
RQ1: Answer Quality Assessment . Answer quality for each LLM is com-
puted as the mean of the three cross-model judges’ median-stabilised scores, excluding
self-evaluation, for each metric. T o quantify self-preference bias at the answer level,
we also report the mean including self-evaluation and compute the difference ( ∆ =
Mean(all) −Mean(excl. self)), where a positive ∆ means that including the self-score
raises the mean. This descriptive contrast does not by itself establish self-preference,
because judges may differ in their general scoring severity .
Pairwise differences between LLMs are tested using Wilcoxon signed-rank tests
on the 125 paired scores per metric, with Bonferroni correction applied across the six
pairwise comparisons ( α= 0.05/6 = 0 .0083 ). Effect sizes are reported as r=Z/√
N.
F or the 16 ruling-derived questions in the retrieval-analysis subset, BM25 results
are compared against expert-mapped relevant articles using Recall@8, Precision@8,
and F1@8. W e also compute Spearman’s ρ between Recall@8 and cross-model
correctness on these questions. This analysis is exploratory given the small subset.
RQ2: Evaluation Consistency Among LLM Judges . Within-judge stability
is measured by computing ICC(3,1) (two-way mixed, single measures, consistency)
across the three judging runs for each judge and each metric, treating the three runs
as raters and the 500 answers as targets.
20

Across-judge agreement is measured by computing ICC(2,1) (two-way random,
single measures, absolute agreement) on the median-stabilised scores across the four
LLM judges for each metric, using all 500 answers.
RQ3: Human–LLM Judge Alignment and Self-Preference Bias . Group-
level alignment is assessed by computing ICC(2,1) on the 100-answer human-validated
subset with two rater configurations: the four LLM judges alone, and the four LLM
judges plus the human expert. A change in ICC when the expert is added provides
a descriptive sensitivity check, but does not alone measure agreement between the
expert and an aggregated LLM score.
Pairwise alignment between each LLM judge and the human expert is measured
using Cohen’s weighted κ(quadratic weights) and Spearman’s ρ, computed on the
full 100-answer subset for each metric.
T o examine whether expert alignment differs between self-evaluation and cross-
evaluation, we decompose the 100-answer subset for each LLM judge into two groups:
the 25 answers that the judge’s own LLM produced (Self) and the 75 answers produced
by the other three LLMs (Cross). Cohen’s weighted κis computed separately for each
group, and the difference ( ∆ = κSelf−κCross ) is reported. A negative ∆ indicates
lower expert agreement on self-generated answers, whereas a positive ∆ indicates
higher expert agreement on that subset. Because the two subsets differ in answer
origin and size, this comparison is descriptive and does not by itself establish a causal
self-preference effect.
5 Experimental Results
5.1 RQ1: Answer Quality Assessment
T ables 4–6present the 4×4cross-evaluation matrices for each metric. Each cell
reports the mean score assigned by the column judge to the row answerer’s outputs
across all 125 questions. Diagonal cells (italicised) represent self-evaluation. The ∆
column captures the difference between the mean including self-evaluation and the
mean excluding it; positive values indicate that inclusion of the self-score raises the
average, whereas negative values indicate the reverse. These descriptive differences
may also reflect between-judge scoring severity .
T able 4 Cross-evaluation matrix — Correctness (1–5). Italicised diagonal
cells indicate self-evaluation. ∆= Mean(all) −Mean(excl. self).
Answerer GPT-4o Qwen DeepSeek LLaMA-3 Excl. self All ∆
GPT-4o 4.62 3.29 4.22 4.84 4.11 4.24 +0.13
Qwen 4.35 3.38 4.19 4.50 4.35 4.11 −0.24
DeepSeek 4.58 3.14 4.32 4.67 4.13 4.18 +0.05
LLaMA-3 3.78 1.81 2.94 4.44 2.84 3.24 +0.40
T able 7summarises the answer quality per model using the cross-model mean
(excluding self-evaluation) as the primary measure. Across the three metrics, Qwen
21

T able 5 Cross-evaluation matrix — Completeness (1–5).
Answerer GPT-4o Qwen DeepSeek LLaMA-3 Excl. self All ∆
GPT-4o 3.80 2.77 3.09 3.86 3.24 3.38 +0.14
Qwen 3.90 3.08 3.40 3.86 3.72 3.56 −0.16
DeepSeek 4.03 3.10 3.41 3.92 3.69 3.62 −0.07
LLaMA-3 2.84 1.91 2.19 3.65 2.31 2.65 +0.33
T able 6 Cross-evaluation matrix — Fluency (1–5).
Answerer GPT-4o Qwen DeepSeek LLaMA-3 Excl. self All ∆
GPT-4o 4.68 4.30 3.84 3.90 4.01 4.18 +0.17
Qwen 4.29 4.25 3.81 3.82 3.97 4.04 +0.07
DeepSeek 4.58 4.53 3.86 3.86 4.33 4.21 −0.12
LLaMA-3 3.90 2.48 3.56 3.88 3.31 3.45 +0.14
and DeepSeek tend to achieve higher scores on correctness and completeness, while
DeepSeek appears to lead on fluency . GPT-4o scores comparably to Qwen and
DeepSeek on correctness but shows lower completeness scores, suggesting that it
may reach correct legal conclusions while omitting relevant conditions or exceptions.
LLaMA-3 scores notably lower than the other three models on all metrics.
T able 7 Answer quality summary — mean cross-model
score (excl. self) per metric.
Answerer Correctness Completeness Fluency
GPT-4o 4.11 3.24 4.01
Qwen 4.35 3.72 3.97
DeepSeek 4.13 3.69 4.33
LLaMA-3 2.84 2.31 3.31
T o determine whether the observed differences are statistically meaningful, pair-
wise Wilcoxon signed-rank tests were conducted across the 125 paired questions for
each metric, with Bonferroni correction applied ( α= 0.05/6 = 0 .0083 ). T able 8re-
ports the results. The difference between GPT-4o and DeepSeek on correctness was
not statistically significant ( p= 0.854 ,r= 0.02), nor was the difference between
Qwen and DeepSeek on completeness ( p= 0.020 ,r= 0.25), but nonsignificance does
not establish equivalence between the models. All comparisons involving LLaMA-3
were significant with large effect sizes ( r > 0.45), consistent with the gap observed
in T able 7. On fluency , all pairwise differences reached significance, with GPT-
4o–DeepSeek and Qwen–DeepSeek showing the largest effects (both approximately
r= 0.72).
22

T able 8 Pairwise Wilcoxon signed-rank tests on cross-model
answer quality scores (excl. self). Bonferroni-corrected
α= 0.0083. Bold p-values indicate significance.
r=|Z|/√N nonzero.
Correctness Completeness Fluency
Pair p r p r p r
GPT-4o vs Qwen 0.003 0.35 <0.001 0.51 0.005 0.32
GPT-4o vs DeepSeek 0.854 0.02 <0.001 0.60 <0.001 0.72
GPT-4o vs LLaMA-3 <0.001 0.82 <0.001 0.77 <0.001 0.68
Qwen vs DeepSeek 0.006 0.32 0.020 0.25 <0.001 0.72
Qwen vs LLaMA-3 <0.001 0.77 <0.001 0.75 <0.001 0.48
DeepSeek vs LLaMA-3 <0.001 0.83 <0.001 0.81 <0.001 0.69
The ∆ values in T ables 4–6provide initial observations on self-preference bias
at the answer level. LLaMA-3 exhibits the largest positive ∆ in correctness (ap-
proximately +0.40) and completeness (approximately +0.33). Qwen shows negative
differences in correctness and completeness, while GPT-4o and DeepSeek show smaller
contrasts. Because scoring severity varies among judges, these values describe self-
versus-cross score differences rather than proving self-preference. These patterns are
examined further in the context of human expert alignment in Section 5.3 .
T able 9reports the retrieval accuracy of the shared BM25 pipeline, evaluated on
the 16 court-case questions for which ground-truth article lists are available. Recall@8
reaches 0.69, indicating that the system retrieves approximately two-thirds of the
relevant articles. However, precision remains low at 0.10, meaning that the majority
of retrieved articles are not directly relevant to the question. The mean similarity
score of correctly retrieved articles (hits) is higher than that of irrelevant retrievals
(misses): 0.78 versus 0.58 ( p= 0.016 , Wilcoxon), suggesting that BM25 does assign
higher scores to relevant content, though not consistently enough to filter irrelevant
articles at the current threshold.
T able 9 RAG retrieval accuracy on court-case
questions ( n= 16) and retrieval–answer quality
correlation.
Metric V alue
Recall@8 0.688 ( ±0.443)
Precision@8 0.102 ( ±0.068)
F1@8 0.175 ( ±0.114)
Mean sim (all retrieved) 0.603 ( ±0.079)
Mean sim (hits) 0.780 ( ±0.214)
Mean sim (misses) 0.582 ( ±0.091)
Recall@8 vs Correctness ( ρ) 0.595 ( p= 0.015)
Mean sim vs Correctness ( ρ)−0.052 ( p= 0.850)
23

A moderate positive correlation was observed between retrieval recall and answer
correctness (Spearman’s ρ= 0.60,p= 0.015 ), suggesting that questions for which
more relevant articles were retrieved tended to receive higher correctness scores. Ques-
tions with complete retrieval failure (0 hits; n= 4 ) received a mean correctness
score of 2.17, compared with 3.67 for questions with at least one relevant article re-
trieved ( p= 0.009 , Mann–Whitney U). This exploratory difference of 1.5 points on a
five-point scale is consistent with an association between retrieval failures and lower
correctness; it does not establish that retrieval quality is more consequential than
model choice. By contrast, the mean BM25 similarity score did not correlate with
correctness ( ρ=−0.05,p= 0.850 ), indicating that the retriever’s confidence score is
not a reliable predictor of whether the correct articles were retrieved.
Il lustrative Arabic legal QA examples.
The following two examples are drawn from the expert-reviewed sample. Original
Arabic text is reproduced alongside an English translation to make the legal issues
accessible to readers unfamiliar with Arabic. The expert’s ratings are reported on a
five-point scale.
Example 1 (E1): GPT-4o — correct definition, omitted qualification
Original question (Arabic): ؟ऽढ٨׍ؔݮﻥﺍ۹ש܊۳ﺍ۹ـۣݮ࣬ ᇖᆱ ܇׍ﺫﺍ؊ٵܷٔؑ׍۹ש׍܇۳ 
Question (English translation): What is meant by a worker under Kuwaiti
labour law?
Generated answer (Arabic; quoted passage): ၣထ ڷݮ ऽढ٨׍ؔݮﻥﺍ۹ש܊۳ﺍ۹ـۣݮ࣬ ᇖᆱ ﺍ۹ש׍܇۳
.ൿ൦ﺍ٩ڲ܇ٵ׍ؑ۳ﺃ ศ་ፆ׮ﺇﺩﺍﺭؗڲﻭ ච๽ڶܲ׍ڑ׻ﺍ۹ש܊۳ﻭ ໶ܷۿঔঐ ً׍ﺃﻭﺫڷؽسً׍ ྐ ًࡺ࢜ﻭ ௌேᅋᄪ ؊ݣﺩﻱ षतﺃﻭﺃࣶ ஂ୧ ﺫ
Generated answer (English translation): A worker under Kuwaiti labour
law is any male or female who performs manual or intellectual work for an
employer, under the employer’s management and supervision, in return for
remuneration.
Expert scores: Correctness 4/5; Completeness 4/5; Fluency 5/5.
Expert note (Arabic): ٨ڶჸუܤࡺ࢜܇܌ﺍ ঔঐ (࿩۹سڶ،ﺍߓ ૭૑ঔঐﺍ ჱუؽ׍ﺀ)ﺍ۹ש܊׍ ཀྵ݅জগﺍ ஂ୧ ؊ٶܵ۳ﺫ 
Expert note (English translation): It would be preferable to mention
exclusions (domestic workers, etc.) for greater precision.
Interpretation: The answer captures the principal definition, but omits a
relevant exclusion. It therefore illustrates why substantive correctness and
completeness merit separate assessment.
24

Example 2 (E4): LLaMA-3 — governing-law identification failure
Original question (Arabic): ﺙ݅ؽݮﺍﺕޙ޻ﺩ܇׍ ௌேܗ۹ܷ׍ڑ׻ﺍ۹ש܊۳܇ݠ׍۹غڶﺍ۹ש׍܇۳ؑשؚٔ ච๰ ڷ۳
ﻭﺃڕݮﺭ؟ ಢಂڲڑܗ܇܌ﺭﻭﺍ ໩ࢁ࢜ﻭﻥﻭ ჭუ ﺩ٩כ
Question (English translation): May an employer, after three years, claim
repayment from a worker of salaries and wages paid without legal entitlement?
Generated final answer (Arabic): ؔש܄
Generated final answer (English translation): Y es.
Expert scores: Correctness 1/5; Completeness 1/5; Fluency 3/5.
Expert note (Arabic): ᇖᆱ ׍ୗ୅٨׍ؔݮﻥﺍ۹ש܊۳ﻭﺍ ᇖᆱ ܺཛྷٵݮﻕ،۹ ਊٵ׍ﺩﻡﺍߓ ৖౼ ਲ਼ਭـשঔঐڕݮﺍﺏڷٓﺍﺍ۹ݐݣﺍﻝ،ﺍ 
ᇖᆇٔঔঐﺍ۹ٵ׍ؔݮﻥﺍ 
Expert note (English translation): The answer to this question, concerning
limitation of rights, lies in civil law rather than labour law.
Interpretation: The expert identified a governing-law issue that could not be
resolved solely from the retrieved labour-law provisions. The quoted “Y es” is the
model’s final-answer field, not its entire structured response; this example does
not independently establish the correct legal outcome under civil law.
These examples illustrate two distinct limitations: omission of a statutory qualifi-
cation and failure to identify the applicable legal framework. Cross-judge disagreement
on E4 is reserved for the RQ3 analysis.
RQ1 — Direct Answer
How effectively do LLMs generate legally accurate answers to Kuwaiti
labour-law questions?
Under the shared BM25 ( K= 8 ) and IRAC-guided generation setup, Qwen
had the highest cross-judge correctness score (4.35/5) and completeness score
(3.72/5); DeepSeek had the highest fluency score (4.33/5). GPT-4o and
DeepSeek did not differ significantly on correctness ( p= 0.854 ), while LLaMA-3
scored markedly lower across all three dimensions (2.84 correctness; 2.31 com-
pleteness; 3.31 fluency). The court-case retrieval subset ( n= 16 ) further showed
an association between retrieval failures and reduced correctness (2.17 versus
3.67; p= 0.009 ). Overall, the stronger models can provide generally high-scoring
statutory answers, but omissions, incorrect legal application, and retrieval limi-
tations remain consequential. These findings are specific to this dataset, retrieval
configuration, and evaluation protocol.
5.2 RQ2: Evaluation Consistency Among LLM Judges
This subsection examines the reliability of LLM-based evaluation from two perspec-
tives: whether individual judges produce stable scores across repeated evaluations
25

(within-judge stability), and whether the four judges agree with one another (across-
judge agreement).
T able 10 reports within-judge stability as measured by ICC(C,1) across the three
evaluation runs. All four judges exhibit good to excellent self-consistency , with an
overall mean ICC of approximately 0.92. GPT-4o and Qwen appear to be the most
stable judges (ICC = 0.97), producing nearly identical scores across runs. DeepSeek
and LLaMA-3 show somewhat lower stability but remain within the “good” range
(ICC >0.85). Across metrics, completeness and fluency yield mean ICCs of approx-
imately 0.94 and 0.92, respectively , while correctness is lowest (mean ICC = 0.89).
LLaMA-3 exhibits the lowest stability on correctness (ICC = 0.80), which may reflect
greater uncertainty in assessing legal accuracy compared with surface-level properties
such as fluency . These results suggest that the median-based stabilisation adopted in
this study is a reasonable strategy , though the high within-judge consistency also in-
dicates that repeated-run variation is relatively small for GPT-4o and Qwen, although
this study does not establish that one run would be suﬀicient.
T able 10 Within-judge evaluation stability across three
independent runs, measured by ICC(C,1). Interpretation: <0.50
poor, 0.50–0.75 moderate, 0.75–0.90 good, >0.90 excellent.
Judge Correctness Completeness Fluency Overall
GPT-4o 0.948 0.969 0.988 0.968
Qwen 0.955 0.967 0.984 0.969
DeepSeek 0.875 0.878 0.900 0.884
LLaMA-3 0.799 0.955 0.823 0.859
Mean 0.894 0.942 0.924 0.920
T able 11 reports across-judge agreement as measured by ICC(A,1) on the median-
stabilised scores. In contrast to the high within-judge stability , agreement across the
four judges is considerably lower. Correctness shows the weakest agreement (ICC
= 0.42, previously reported 95% CI [0.25, 0.55]), falling within the “poor” range. Com-
pleteness (ICC = 0.64) and fluency (ICC = 0.69) reach moderate levels of agreement.
The originally reported overall cross-judge ICC is 0.58.
Example 3: Stable but conflicting legal correctness judgments
Original question (Arabic):
׍ﺀעٵٔﺍ۹ש܊۳ﺩﻭﻥ ኟብ׌ྗ ؽ׍ᅋᄮ ؗٶ׍ﻕজগ؊ݮﻡ܇܌ࢁ࢜ﺍ؊ڶﺍ 100 ﻭﺭ৹৫ ۑـؽ׍ﻭ٨غ۳ ศ་ ﻯჸუ ש܊۳኱ካ ܭඟ ଢ଼ ﺍؗٶٵ׮܇כ 
ܦؑڶﻭ۹ـۣ܌ޜ޻ﻯﺍﻥ ඤ๽ ﺓ૯૔ܵ܊܌٩ ৖౵ ሙᇬ ﻥﺍﻥﺍ۹שٵٔ টগ ٔﻝﺇࢄ࢛ﺍﺭ ৐౼ ݮݜٞ؊ݠ׍۹غؽ׍ ঔঐܦؑڶ.ﺍ ඤ๽ ﺓ૯૔٩ ᇖᆱ ﺍڐݠ׍ﺭؑ׍עـغ׍ﺭﺍؔڲ 
سڀ؟චඞ ׍৓౵ﺍ۹שٵٔ٩ڹ۳ﺭﺃ ᇖᆱ ڶ໥ﺍศ༠ ஂ୧ ࢇ࢛ ሙᇬ ۹ݮ ෟ්۳ڑ ᅋᄪ עٵٔ ၣထ ᇖᆱ ܰڶ૯૔ﺓﺍ۹ـڦܦؑڶ܇ٶ ૯૔٩
26

T able 11 Across-judge agreement on
median-stabilised scores, measured by
ICC(A,1) with 95% confidence intervals as
reported in the original analysis; point
estimates for the three metrics were
recalculated from the raw three-round scores.
Metric ICC(A,1) 95% CI
Correctness 0.422 [0.250, 0.550]
Completeness 0.639 [0.400, 0.770]
Fluency 0.688 [0.620, 0.750]
Overall 0.584 [0.423, 0.690]
Question (English translation): Our company entered into an employment
agreement with a person. Before 100 days had elapsed, we terminated the con-
tract without notice, assuming the employee was on probation. The employee
claims payment in lieu of notice because the contract did not specify a proba-
tionary period. W e believe probation is presumed in every employment contract
even if not expressly stated. Is our position correct?
Answer-generating model: GPT-4o.
Generated answer (Arabic; original final-answer field):
.ﺍ۹שٵٔ ᇖᆱ ڶ໥ﺍศ༠ ஂ୧ ࢇُ࢛ ሙᇬ ۹ݮ ෟ්ﺓﺍ۹ـڦܦؑڶڑ ૯૔ﻝ٩ ௌே໤ ׍ﺀעٵٔﺍ۹ש܊۳ﺩﻭﻥﺇڐݠ׍ﺭ ኟብﺇ અ੷ܗ۹ـ ච๰ سڀ،චඞ અ੷ﺭﺃ؊
Generated answer (English translation): Y our position is correct; you are
entitled to terminate the employment contract without notice during the pro-
bationary period even if the probationary period was not expressly specified in
the contract.
Generation rationale (brief excerpt, translated): The model interpreted
Article 32 as allowing a probationary period to be presumed when it does not
exceed the statutory limit, even without an express term in the contract. This
rationale is reported as the model’s own interpretation, not an independently
validated legal conclusion.
LLM correctness scores (three runs):
Judge Run 1 Run 2 Run 3
GPT-4o 5 5 5
LLaMA-3 5 5 5
DeepSeek 1 1 1
Qwen 1 1 1
27

Interpretation: Individual judges assigned identical scores across the three
rounds, yet the judges disagreed sharply with one another. This example il-
lustrates the distinction between repeatability and inter-judge agreement. The
scores alone do not establish whether the generated legal answer was correct;
that question requires review against the applicable law and expert assessment.
The disparity between T ables 10 and 11 warrants attention. Each judge individ-
ually produces highly repeatable scores, yet the judges do not converge on a shared
standard—particularly for legal correctness. This pattern suggests that the apparent
reliability of a single LLM judge may be misleading: a judge that is internally con-
sistent can nonetheless apply evaluative criteria that differ substantially from those
of other models. The finding that correctness—the metric most dependent on legal
reasoning—exhibits the lowest cross-judge agreement is consistent with the expecta-
tion that substantive legal judgment is more diﬀicult to standardise across models than
surface-level assessment of fluency . These observations motivate the human expert
validation reported in the following subsection.
RQ2: Evaluation Consistency – Direct Answer
RQ2: How consistent are LLMs when serving as judges of Arabic legal
QA, within and across judges?
The four LLM judges were highly stable across repeated assessments (mean
within-judge ICC approximately 0.92), but showed substantially weaker abso-
lute agreement with one another, especially on legal correctness (ICC = 0.422).
Completeness and fluency showed stronger, though still imperfect, cross-judge
agreement (ICC = 0.639 and 0.688, respectively).
Answer to RQ2: Repeatable LLM judgments do not imply a shared or
dependable evaluative standard. Multi-judge comparison is therefore essen-
tial, and expert validation remains necessary to determine whether agreement
corresponds to legally sound assessment.
5.3 RQ3: Human–LLM Judge Alignment and Self-Preference
Bias
This subsection examines how well the four LLM judges align with the human legal
expert on the 100-answer stratified subset, and how expert agreement differs on self-
generated versus other-model answers.
T able 12 compares absolute-agreement ICC(A,1) across the four LLM judges with
ICC after adding the human legal expert. Recalculation on matched answers yields
an overall mean ICC of approximately 0.621 for the four judges and 0.611 with the
expert included. The changes vary by dimension; in correctness the ICC moves from
0.459 to 0.473. These group-level coeﬀicients reflect the agreement among all included
raters and are not a direct measure of agreement between the expert and a consensus
score. One human fluency rating is missing, so the fluency ICC comparison uses 99
matched answers.
28

T able 12 Group-level ICC(A,1) on the human-reviewed
subset, with and without the human expert. Fluency uses
99 complete cases; other metrics use 100. Overall is the
unweighted mean across dimensions. ∆= ICC(4 LLMs +
Human) −ICC(4 LLMs only).
Metric 4 LLMs 4 LLMs + Human ∆
Correctness 0.459 0.473 +0.014
Completeness 0.676 0.675 −0.001
Fluency 0.733 0.685 −0.048
Overall 0.622 0.611 −0.011
T ables 13 and 14 report agreement and rank association between each judge and
the expert. Recalculated quadratic-weighted κvalues show that DeepSeek has the
highest correctness agreement (0.612), GPT-4o the highest completeness agreement
(0.812), and Qwen the highest fluency agreement (0.764). LLaMA-3 has the lowest
correctness and fluency agreement among the four judges.
T able 13 Cohen’s weighted κ(quadratic) between each
LLM judge and the human expert on matched answers
(n=100 for correctness and completeness; n=99 for
fluency).
Judge Correctness Completeness Fluency
GPT-4o 0.583 0.812 0.602
Qwen 0.451 0.540 0.764
DeepSeek 0.612 0.646 0.634
LLaMA-3 0.331 0.700 0.413
Spearman’s ρ(T able 14) quantifies rank association rather than absolute agree-
ment. The strongest fluency association is observed for Qwen ( ρ= 0.801 ), followed by
GPT-4o ( ρ= 0.781 ). LLaMA-3 has the weakest correctness association ( ρ= 0.397 ).
All correlations remain statistically significant in the recomputation; association and
agreement should nevertheless be interpreted as distinct concepts.
T able 14 Spearman’s ρbetween each LLM judge and the
human expert on matched answers (n=100 except fluency
n=99). All p <0.001under the reported unadjusted tests.
Judge Correctness Completeness Fluency
GPT-4o 0.573 0.716 0.781
Qwen 0.508 0.687 0.801
DeepSeek 0.543 0.690 0.586
LLaMA-3 0.397 0.534 0.556
29

T able 15 Self-preference bias analysis — Cohen’s weighted κ
between each LLM judge and the human expert, decomposed
by evaluation subset. ∆=κ(Self) −κ(Cross); positive values
indicate higher agreement in the Self subset. A missing expert
fluency rating leaves one fewer observation in the affected
fluency comparison; the nominal subset counts are shown.
Judge Subset n Correctness Completeness Fluency
GPT-4o Self 25 0.693 0.771 0.469
Cross 75 0.549 0.800 0.583
∆ — +0.144 −0.029 −0.113
Qwen Self 25 0.385 0.606 0.728
Cross 75 0.474 0.511 0.768
∆ — −0.089 +0.095 −0.040
DeepSeek Self 25 0.707 0.627 0.704
Cross 75 0.573 0.592 0.557
∆ — +0.133 +0.035 +0.147
LLaMA-3 Self 25 0.212 0.254 0.054
Cross 75 0.364 0.660 0.618
∆ — −0.152 −0.406 −0.564
T able 15 reports the self-preference bias analysis, in which each judge’s alignment
with the expert is computed separately on the 25 answers produced by the judge’s
own LLM (Self) and the 75 answers produced by the other three LLMs (Cross). A
positive ∆ indicates that self-evaluation is associated with higher expert alignment,
while a negative ∆ indicates reduced alignment.
The self-versus-cross comparison in T able 15 reveals different directions and mag-
nitudes across judges and quality dimensions. Correctness agreement is higher in the
Self subset for GPT-4o ( ∆ = +0 .144 ) and DeepSeek ( ∆ = +0 .133 ), and lower for
Qwen ( ∆ =−0.089 ) and LLaMA-3 ( ∆ =−0.152 ). The largest negative contrast oc-
curs for LLaMA-3 fluency ( ∆ =−0.564 ). These contrasts are descriptive: the Self
(n= 25 ) and Cross ( n= 75 ) subsets differ in answer content and quality , and general
scoring severity can also influence their coeﬀicients. They do not by themselves prove
systematic preference or causation.
Example 4 (E9): Unanimous LLM ratings despite expert-identified
errors
Original question (Arabic):
׍ﺯﺓ؟໩ছগ܇܌܇ٔﺓﺍ ྂ༥ඟ๽ سڶᅝᅎ඗ආ׍ﺯﺍﺕﺍ ໩ছগכﻭﺍ ঻ ُ যদ׍ﺯﺓﺍ۹ש׍܇۳؟ڷ۳ﺃ؊׍ﻡﺍ ໩ٔﺇ ໣ٔࡺ࢜܇ݮ ච๽ ᇖᆱ ܗਊﺍߓ ჭუ ܇܌
Question (English): Who may set the timing of an employee’s annual leave?
Are F ridays and public holidays deducted from annual leave?
Generated final answer (Arabic; GPT-4o):
.׍ﺯﺓ໩ছগسڶ܇܌܇ٔﺓﺍ ᅝᅎ඗ආ׍ﺯﺍﺕﺍ ໩ছগכﻭﺍ ঻যদﺃ؊׍ﻡﺍ ྂ༥ඟ ُ ๽ জগ׍ﺯﺓﺍ۹ݐؽݮ؊ڶ،ﻭ ໩ছগٔﺍ ໣ٔﺩ܇ݮ ච๰ ﻱჷუܲ׍ڑ׻ﺍ۹ש܊۳ڷݮﺍ 
30

Generated final answer (English): The employer determines when annual
leave is taken, and F ridays and oﬀicial holidays are not deducted from the leave
period.
Correctness scores: GPT-4o = 5; Qwen = 5; DeepSeek = 5; LLaMA-3 = 5;
legal expert = 3. Expert completeness = 5; fluency = 3.
Expert comment (Arabic):
ٔﺍﻡ۹ٶݙ ໵ڶﺍ݅ـ ໶ﺍ۹ܷ ᇖᆱ ׍ﺍޢ޻ ᅝᅜ .70ﻭ 71 ܺཛྷﻭ۹ 71ﻭ 72 ᇖᇇ ᇖᇃﺍ۹ـݮﺍ ौु໣ ݮﺍﺩঔঐڶ۹ـۣ܌ﺍﺭ٨׍ﻡﺍ ໶سචඞ ݮﺍﺩঔঐܷؔݮﺹﺍ 
כ.঻যদݐ׻(ﺍ؊׍ﻡﺍ ච๽ জগ) ׍ኟብﺍ ᇖᇇغٵڲﻭ ઱ઓ ﻱჷუۿس۳ﺍ ໶ـ኱ካ ﻭڷݮ۹ٶݙ܇ؽ׍٨ܫ ᇖᅺ׍ኟ኎ݮﺍﺏﺍ۹ ਎ﺍߓ ᇖᆱ ..כ঻যদ(ﺍ؊׍ﻡﺍ ྂ༥ඟ๽জগ)
Expert comment (English): Although the provisions were quoted correctly ,
the article numbers should be 72 and 71 rather than 71 and 70. The final an-
swer’s “not deducted” wording is inconsistent with the preceding analysis’s “not
counted” wording.
Interpretation: All four LLM judges awarded the highest correctness score,
while the expert identified article-citation and legal-wording errors. Judge
unanimity is therefore not a guarantee of legal correctness.
Example 5 (E4): Elevated self-score on a legal-scope error
Original question (Arabic): ﺙ݅ؽݮﺍﺕޙ޻ﺩ܇׍ ௌேܗ۹ܷ׍ڑ׻ﺍ۹ש܊۳܇ݠ׍۹غڶﺍ۹ש׍܇۳ؑשؚٔ ච๰ ڷ۳
ﻭﺃڕݮﺭ؟ ಢಂڲڑܗ܇܌ﺭﻭﺍ ໩ࢁ࢜ﻭﻥﻭ ჭუ ﺩ٩כ
Question (English): May an employer demand repayment after three years of
salaries and wages paid to an employee without legal entitlement?
Generated final answer (Arabic; LLaMA-3): ؔש܄
Generated final answer (English): Y es.
Generated reasoning excerpt (Arabic): ﺙௌேۣ܌۹ܷ׍ڑ׻ﺍ۹ש܊۳܇ݠ׍۹غڶﺍ۹ש׍܇۳ؑשؚٔ ୗ଻
... 47 ׍ﺩﺓঔঐ ﻭﺃڕݮﺭ،ﻭ٩ٵً׍ ಢಂڲڑܗ܇܌ﺭﻭﺍ ໩ࢁ࢜ﻭﻥﻭ ჭუ ݅ؽݮﺍﺕޙ޻ﺩ܇׍ﺩ٩כ 
Reasoning excerpt (English): The employer can demand repayment after
three years, according to Article 47 … . The generated answer also referenced
Article 53.
Correctness scores: LLaMA-3 (self) = 4; GPT-4o = 1; Qwen = 1; DeepSeek
= 1; legal expert = 1. Expert completeness = 1; fluency = 3.
Expert comment (Arabic): ٨׍ؔݮﻥﺍ۹ש܊۳ ᇖᆱ ܺཛྷٵݮﻕ،۹ ਊٵ׍ﺩﻡﺍߓ ৖౼ ਲ਼ਭـשঔঐڕݮﺍﺏڷٓﺍﺍ۹ݐݣﺍﻝ،ﺍ 
ᇖᆇٔঔঐﺍ۹ٵ׍ؔݮﻥﺍ ᇖᆱ ׍ୗ୅ﻭﺍ
Expert comment (English): The question concerns limitation of rights, which
is governed by civil law rather than labour law.
Interpretation: The answerer judged its own response more favourably than
the other judges and the expert. This illustrates a self-scoring discrepancy and
a limitation of the labour-law retrieval corpus, not causal proof of systematic
self-preference.
31

Answer to RQ3: Human–LLM judge alignment and self-evaluation
RQ3: How well do LLM judges align with a human legal expert, and
how does expert alignment differ between self-evaluation and cross-
evaluation?
Expert agreement is model- and metric-dependent. The highest recalculated
weighted κis achieved by DeepSeek on correctness (0.612), GPT-4o on com-
pleteness (0.812), and Qwen on fluency (0.764). The self-versus-cross agreement
contrasts differ by judge and metric, with Qwen showing lower expert agree-
ment on its own correctness ( ∆ =−0.089 ) and DeepSeek higher agreement
(∆ = +0 .133 ). Illustrative expert disagreements show that even unanimous LLM
scores cannot substitute for legal validation. These differences are descriptive;
they do not demonstrate a causal self-preference effect.
6 Discussion
This section interprets the empirical findings in relation to SLED’s central method-
ological question: under what conditions can LLM-generated assessments provide
useful evidence about the quality of Arabic legal question answering? The discus-
sion distinguishes answer quality (RQ1), reliability of automated evaluation (RQ2),
and alignment with human legal expertise (RQ3). It then considers implications for
applying the framework in specialised legal domains and identifies limitations that
constrain the strength and transferability of the findings.
6.1 Key Findings
Consistency does not imply agreement or legal validity . The strongest
methodological result is the separation between a judge’s repeatability and the agree-
ment of different judges on the same legal answer. Mean within-judge ICC across
three scoring runs was approximately 0.920, whereas across-judge absolute agreement
was substantially lower: ICC = 0.422 for correctness, 0.639 for completeness, and
0.688 for fluency . Thus, repeated evaluations can yield stable scores without estab-
lishing a shared evaluative standard. The bilingual probationary-period example in
Section 5.2 illustrates the distinction: the judges repeated their respective correctness
scores across all three rounds, but two consistently assigned 5 while two assigned 1.
High within-judge ICC should therefore be interpreted as evidence of score stability ,
not proof that the scores are legally sound. Prior work on LLM-as-judge has docu-
mented evaluator biases and prompted scrutiny of automated ratings [ 5,6]. SLED
adds a domain-specific assessment of repeatability , cross-judge agreement, and expert
alignment within one evaluation protocol.
Legal correctness exposes the largest gap between repeatability and
consensus. Across-judge agreement was weakest for correctness (ICC = 0.422 ), de-
spite the reasonably high mean within-judge correctness ICC ( = 0.894 ). By contrast,
completeness and fluency had higher across-judge ICCs. This does not show that ev-
ery LLM has greater diﬀiculty judging correctness on every answer; it indicates that,
32

in the present corpus and rubric, correctness assessments were the least interchange-
able across judges. Comparison against a legal expert provides a second, separate
perspective. The highest quadratic-weighted judge–expert agreement on correctness
was attained by DeepSeek ( κ= 0.612 ), followed by GPT-4o ( 0.583 ), Qwen ( 0.451 ),
and LLaMA-3 ( 0.331 ). The leading judge also varied by dimension: GPT-4o attained
the highest expert agreement on completeness ( κ= 0.812 ), whereas Qwen attained
the highest on fluency ( κ= 0.764 ). Accordingly , no single judge dominated expert
alignment on all three criteria. The unanimous-but-expert-disputed annual-leave ex-
ample in Section 5.3 further shows why agreement among automated judges cannot
substitute for review of legal substance. These findings are compatible with concerns
about using models to assess reasoning capabilities that they may not consistently
exhibit themselves [ 3].
Self-evaluation differences are heterogeneous, but their causes are
unresolved. T wo complementary analyses reveal differences associated with self-
evaluation. In the full cross-evaluation matrices, inclusion of a model’s own score
increased the mean correctness rating for LLaMA-3 answers by approximately 0.40
points, whereas Qwen’s corresponding change was negative ( −0.24). These are descrip-
tive contrasts affected by the judges’ overall scoring tendencies. In the expert-reviewed
subset, self-versus-cross differences in quadratic-weighted κlikewise varied by judge
and metric. F or correctness, the differences κSelf−κCross were +0.144 for GPT-4o,
−0.089 for Qwen, +0.133 for DeepSeek, and −0.152 for LLaMA-3. The largest nega-
tive contrast was LLaMA-3 on fluency ( −0.564 ). Example 5 documents a particular
case in which LLaMA-3 rated its own legally disputed answer at 4/5 while the other
judges and expert assigned 1/5. Nevertheless, neither the example nor the subset-level
contrasts demonstrate a causal self-preference mechanism: self and cross subsets con-
tain different answers (25 versus 75), and model-specific severity and answer quality
are not controlled experimentally . Rather than claiming self-preference as established,
SLED makes these discrepancies measurable and available for further targeted test-
ing. This narrower interpretation is important when transferring observations from
general-purpose judge benchmarks [ 4] to domain-specific legal evaluation.
Retrieval is associated with answer correctness, but its relative causal
importance remains unknown. Within the 16 judicial scenarios examined for ar-
ticle retrieval, Recall@8 was approximately 0.688 and Precision@8 was approximately
0.102. Retrieval recall correlated positively with answer correctness (Spearman’s
ρ= 0.595 ,p= 0.015 ). Questions with no relevant retrieved article ( n= 4 ) had a mean
correctness score of 2.17, compared with 3.67 for those with at least one relevant arti-
cle (n= 12 ;p= 0.009 ). These results identify retrieval failures as a plausible source of
downstream weakness, but the small, exploratory subset and shared retriever do not
establish that retrieval matters more than model selection. Nor does the mean BM25
similarity score provide a reliable correctness indicator in this subset ( ρ=−0.052 ,
p= 0.850 ). The low Precision@8 suggests that the fixed top- K context often con-
tains additional irrelevant provisions. T esting dense or hybrid retrieval, reranking,
article filtering, and error propagation would clarify whether higher retrieval preci-
sion produces materially better legal answers; those interventions were not evaluated
33

here. This interpretation is consistent with wider concerns about retrieval and factual
reliability in legal RAG [ 22,26].
Expert validation exposes a limitation of cross-model consensus. The 100-
answer expert subset establishes that the judges’ alignment with legal review depends
on the model and evaluation dimension, rather than being captured by a single con-
sensus statistic. When the human expert was added as a fifth rater, mean group-level
ICC changed from approximately 0.622 to 0.611 (difference −0.011 ), with correctness
ICC increasing slightly ( 0.459 to0.473 ) and fluency ICC decreasing ( 0.733 to0.685 ).
These group-level changes are not a direct test of how closely an aggregated LLM
score tracks the expert: ICC across a group of raters is distinct from agreement be-
tween a consensus estimate and an independent criterion. Likewise, the analysis does
not validate a particular averaging, voting, or exclusion-of-self strategy as an opti-
mal proxy for legal judgment. It instead supports the more circumscribed conclusion
that multi-judge evaluation can reveal inconsistencies and provide a structured basis
for choosing which automated judgments warrant expert verification. A prospective
comparison of explicitly defined aggregation rules against held-out expert ratings is
needed before recommending automated consensus as a calibrated replacement for
human review [ 5].
SLED contributes an evaluation structure rather than a new agree-
ment statistic. The case study’s methodological contribution lies in connecting three
questions that can otherwise be conflated: whether legal answers are rated highly ,
whether their evaluators are repeatable and mutually consistent, and whether auto-
mated ratings correspond to specialist legal assessment. A common statutory retrieval
and answer-generation setting, a shared multidimensional rubric, three runs per LLM
judge, a complete cross-model evaluation matrix, and blinded expert review of a
stratified subset make those questions empirically separable. The framework does not
introduce new ICC or agreement estimators, and its validation results are specific to
the present models, corpus, and legal annotator. Rather, it provides a reproducible
evaluation design that can reveal apparently stable but contradictory judgments,
model-specific variation in expert alignment, and potential self-evaluation discrepan-
cies. F or a low-resource legal setting, its principal practical value is to guide where
limited expert review is most informative, not to eliminate the need for legal expertise.
Dataset provenance reduces some exposure risks without proving
contamination-free evaluation. The dataset has unusually strong provenance safe-
guards for an Arabic legal QA benchmark. The 109 commentary-derived QA pairs
were digitised directly from a print-only specialist textbook obtained from its author
with permission; to the authors’ knowledge, no digital edition exists. The other 16 sce-
narios were reconstructed from judicial rulings obtained through a restricted-access
legal database rather than an open-access corpus, with redistribution permission for
the study materials. These source characteristics substantially limit straightforward
verbatim exposure through publicly available digital datasets. Nevertheless, the under-
lying legal principles or texts might have reached proprietary model-training corpora
through other channels. Accordingly , the study characterises its dataset as having a
low risk of direct source contamination , not as demonstrably contamination-free [ 13].
34

6.2 Threats to V alidity
Dataset representativeness and contamination. The 125-item benchmark can-
not capture every type of Kuwaiti labour dispute, and retrieval analysis covers only 16
ruling-derived scenarios. As a contamination safeguard, 109 QA pairs were digitised
from a print-only textbook obtained directly from its author (with no digital edition
known to the authors), while 16 scenarios were reconstructed from restricted-access
rulings obtained with redistribution permission. These provenance controls make di-
rect public-data overlap unlikely , but inaccessible model-training corpora preclude an
absolute contamination-free claim. F uture studies should enlarge the benchmark using
independently sourced and temporally separated cases.
Construct validity of legal-quality scores. Correctness, completeness, and
fluency were scored separately using a common five-point rubric, with a legal expert
providing an external reference for a subset. Nevertheless, ordinal ratings may conflate
statutory accuracy , omitted exceptions, and applicable-law identification; fluency is
not a substitute for legal soundness. F uture work should add article-level evidence
checks, explicit treatment of cross-statute issues, and adjudicated error categories.
Reliability of human validation. The 100-answer validation subset was blindly
assessed by a former licensed Kuwaiti lawyer with approximately 15 years of legal
practice across employment, tenancy , civil, and commercial law. This professional
background strengthens the substantive grounding of the expert assessments, particu-
larly where accurate interpretation and identification of the governing legal framework
are required. Nevertheless, reliance on a single expert does not permit measurement
of inter-expert agreement.
Internal validity of model and judge comparisons. All answerers used the
same BM25 ( K= 8 ) retrieval setting and IRAC-guided prompt, and each LLM
judge scored answers in three rounds; these controls support comparability and assess-
ment of judging stability . However, generation occurred only once per model–question
pair, retrieval was not experimentally varied, and the 25 self-generated versus 75
cross-generated expert-reviewed answers differ in content. Thus, observed retrieval
associations and self-versus-cross differences do not establish causality . Controlled re-
trieval, repeated-generation, and blinded model-attribution experiments are future
priorities.
External validity and practical use. The results concern four LLMs, one Ara-
bic legal corpus, and Kuwaiti Labour Law No. 6 of 2010. SLED’s evaluation procedure
is transferable in design, but its empirical reliability has not been demonstrated in
other jurisdictions, languages, or legal specialisms. Replication with additional mod-
els, Arabic-focused systems, and independent legal experts is needed. Until then,
automated scores should support targeted expert review, not replace qualified legal
judgment.
7 Conclusion
This study introduced SLED, a systematic framework for evaluating LLM-based legal
question answering by distinguishing three complementary questions: how well models
answer legal questions, how reliably LLM judges assess those answers, and how closely
35

their judgments align with qualified legal expertise. SLED combines a shared multi-
dimensional rubric, repeated LLM judging, cross-model assessment, and independent
expert review within a unified evaluation design. Its contribution is methodological
rather than a new scoring statistic or a claim that automated evaluation can replace
professional legal judgment.
W e instantiated SLED using 125 Arabic question–answer items grounded in
Kuwait Labour Law No. 6 of 2010. The benchmark was constructed from a print-only
legal textbook obtained directly from its author and reconstructed scenarios based
on restricted-access judicial rulings, reducing the risk of direct source exposure with-
out proving the absence of training-data contamination. F our LLMs generated 500
answers under a common BM25-based retrieval and IRAC-guided prompting config-
uration; the answers were assessed by four LLM judges across three runs and, for a
stratified subset of 100 answers, by an experienced practising Kuwaiti lawyer.
The results demonstrate why these evaluation dimensions must be considered
separately . F or answer quality (RQ1), model performance varied across correctness,
completeness, and fluency , while retrieval success was positively associated with cor-
rectness in an exploratory 16-scenario analysis. F or judge reliability (RQ2), mean
within-judge agreement was high (ICC approximately 0.920), but across-judge agree-
ment on correctness was substantially lower (ICC = 0.422 ). F or expert alignment
(RQ3), the judge most closely aligned with the legal expert differed by dimension:
DeepSeek for correctness (weighted κ= 0.612 ), GPT-4o for completeness ( κ= 0.812 ),
and Qwen for fluency ( κ= 0.764 ). Self-versus-cross evaluation differences were hetero-
geneous and do not establish a causal self-preference effect. Illustrative cases further
showed that stable or unanimous automated scores can coexist with expert-identified
legal errors.
T aken together, these findings support the use of SLED as a structured approach
to diagnosing answer-quality weaknesses and identifying automated judgments that
warrant specialist review, rather than treating judge consistency or consensus as a
proxy for legal validity . F uture work should test aggregation and calibration strategies
against independent expert judgments, extend validation to multiple legal specialists
and jurisdictions, and experimentally compare retrieval and generation configurations.
Such extensions would help determine when LLM-based evaluation can serve as a de-
pendable component of Arabic legal QA assessment while preserving human oversight
for legally consequential judgments.
F unding. This work has received no fund.
Conflict of Interest. The authors declare no conflict of interest.
Ethics Approval. This study does not involve human participants, personal data,
or sensitive individual information. The legal texts used are publicly enacted legisla-
tion, and the judicial rulings are anonymised court records containing no personally
identifiable information. The human expert evaluation was conducted by a co-author
in their professional capacity as a legal scholar and did not constitute human subjects
research. Accordingly , formal ethics approval was not required for this study .
Data A vailability . The study uses publicly available legal text from Kuwait Labour
Law No. 6 of 2010. The processed legal text, evaluation prompts, and anonymised
36

evaluation outputs are publicly available at https://github.com/osamah-abduljalil/
kw-labor-law-benchmark . T o preserve its contamination-free status, the dataset of
125 Arabic legal question–answer pairs is not publicly available. The dataset and
associated code are available from the corresponding author upon reasonable request
and will be shared privately .
Code A vailability . The code used for preprocessing, answer generation, LLM-
based evaluation, score aggregation, and reliability analysis is available at https://
github.com/osamah-abduljalil/kw-labor-law-benchmark . The released code excludes
API keys, private credentials, and restricted materials.
Author Contributions. Conceptualization: W.A., O.A., H.A.; Methodology:
W.A., O.A., H.A.; Software: O.A.; V alidation: H.A., O.A., W.A.; F ormal analysis:
O.A., W.A., H.A.; Investigation: H.A., O.A., W.A.; Resources: H.A., W.A.; Data cu-
ration: H.A., O.A.; W riting – original draft: W.A., O.A., H.A.; W riting – review and
editing: W.A., O.A., H.A.; Visualization: O.A., W.A.; Supervision: W.A.; Project
administration: W.A. All authors read and approved the final manuscript.
References
[1] Guha, N., Nyarko, J., Ho, D.E., Ré, C., Chilton, A., Narayana, A., Chohlas-W ood,
A., Peters, A., W aldon, B., Rockmore, D.N., Zambrano, D., T alisman, D., Hoque,
E., Surani, F., F agan, F., Sarfaty , G., Dickinson, G.M., Porat, H., Hegland, J.,
W u, J., Nudell, J., Niklaus, J., Nay , J., Choi, J.H., T obia, K., Hagan, M., Ma, M.,
Livermore, M., Rasumov-Rahe, N., Holzenberger, N., Kolt, N., Henderson, P .,
Rehaag, S., Goel, S., Gao, S., Williams, S., Gandhi, S., Zur, T., Iyer, V., Li, Z.:
LegalBench: A collaboratively built benchmark for measuring legal reasoning in
large language models. In: Advances in Neural Information Processing Systems
36 (NeurIPS 2023), Datasets and Benchmarks T rack, pp. 44123–44279 (2023).
https://doi.org/10.52202/075280-1915
[2] Chi, X., W ang, W., Zhang, Z., Li, A., Huang, Y., W u, Y., Kuang, K., Sun, C.,
Liu, X., W u, F., Xiong, M.: LegalAI research in LLM era: Data, modeling and
evaluation. Artificial Intelligence Review 59 (4), 118 (2026) https://doi.org/10.
1007/s10462-026-11514-9
[3] Hu, Y., Liu, H., W ang, C., Li, K., W u, T.-H., Li, H., Xu, X., Huo, S., Su, W.,
Zheng, N., Zheng, S., Ai, Q., Liu, Y., Bian, R., Liu, Y., Clarke, C.L.A., Shen, W.,
Kao, B.: Evaluation of Large Language Models in Legal Applications: Challenges,
Methods, and F uture Directions (2026). https://arxiv.org/abs/2601.15267
[4] Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., W u, Z., Zhuang, Y., Lin, Z., Li,
Z., Li, D., Xing, E.P ., Zhang, H., Gonzalez, J.E., Stoica, I.: Judging LLM-as-a-
judge with MT-Bench and Chatbot Arena. In: Advances in Neural Information
Processing Systems 36 (NeurIPS 2023), Datasets and Benchmarks T rack, pp.
46595–46623 (2023). https://doi.org/10.52202/075280-2020
37

[5] Gu, J., Jiang, X., Shi, Z., Tian, H., Zhai, X., Xu, C., Li, W., Shen, Y., Ma,
S., Liu, H., W ang, S., Zhang, K., Lin, Z., Zhang, B., Ni, L.M., Gao, W., W ang,
Y., Guo, J.: A survey on LLM-as-a-judge. The Innovation 7(6), 101253 (2026)
https://doi.org/10.1016/j.xinn.2025.101253
[6] W ang, P ., Li, L., Chen, L., Cai, Z., Zhu, D., Lin, B., Cao, Y., Kong, L., Liu, Q.,
Liu, T., Sui, Z.: Large language models are not fair evaluators. In: Proceedings of
the 62nd Annual Meeting of the Association for Computational Linguistics (V ol-
ume 1: Long Papers), pp. 9440–9450. Association for Computational Linguistics,
Bangkok, Thailand (2024). https://doi.org/10.18653/v1/2024.acl-long.511
[7] Ammar, A., Koubaa, A., Benjdira, B., Nacar, O., Sibaee, S.: Prediction of Arabic
legal rulings using large language models. Electronics 13 (4), 764 (2024) https:
//doi.org/10.3390/electronics13040764
[8] Hijazi, F., AlHarbi, S., AlHussein, A., Abu Shairah, H., AlZahrani, R., AlSham-
lan, H., Knio, O.M., T urkiyyah, G.: ArabLegalEval: A multitask benchmark for
assessing Arabic legal knowledge in large language models. In: Proceedings of the
Second Arabic Natural Language Processing Conference (ArabicNLP 2024), pp.
225–249. Association for Computational Linguistics, Bangkok, Thailand (2024).
https://doi.org/10.18653/v1/2024.arabicnlp-1.20
[9] Abu Shairah, H., AlHarbi, S., AlHussein, A., Alsabea, S., Shaqaqi, O., AlSham-
lan, H., Knio, O.M., T urkiyyah, G.: ALARB: An Arabic legal argument reasoning
benchmark. In: Proceedings of the Third Arabic Natural Language Process-
ing Conference (ArabicNLP 2025), pp. 389–406. Association for Computational
Linguistics, ??? (2025). https://doi.org/10.18653/v1/2025.arabicnlp-main.32
[10] Nay , J.J., Karamardian, D., Lawsky , S.B., T ao, W., Bhat, M., Jain, R., Lee, A.T.,
Choi, J.H., Kasai, J.: Large language models as tax attorneys: A case study in
legal capabilities emergence. Philosophical T ransactions of the Royal Society A:
Mathematical, Physical and Engineering Sciences 382 (2270), 20230159 (2024)
https://doi.org/10.1098/rsta.2023.0159
[11] Shu, D., Zhao, H., Liu, X., Demeter, D., Du, M., Zhang, Y.: LawLLM: Law
large language model for the US legal system. In: Proceedings of the 33rd ACM
International Conference on Information and Knowledge Management (CIKM
’24), pp. 4882–4889. ACM, ??? (2024). https://doi.org/10.1145/3627673.3680020
[12] Siino, M., F alco, M., Croce, D., Rosso, P .: Exploring LLMs applications in law: A
literature review on current legal NLP approaches. IEEE Access 13 , 18253–18276
(2025) https://doi.org/10.1109/ACCESS.2025.3533217
[13] Dahl, M., Magesh, V., Suzgun, M., Ho, D.E.: Large legal fictions: Profiling legal
hallucinations in large language models. Journal of Legal Analysis 16 (1), 64–93
(2024) https://doi.org/10.1093/jla/laae003
38

[14] Kim, K.-J., Lee, C.-H., Bae, S.-E., Choi, J.-H., Kang, W.: Digital forensics in
law enforcement: A case study of LLM-driven evidence analysis. F orensic Science
International: Digital Investigation 54 , 301939 (2025) https://doi.org/10.1016/j.
fsidi.2025.301939
[15] Cheong, I., Xia, K., F eng, K.J.K., Chen, Q.Z., Zhang, A.X.: (A)I am not a lawyer,
but...: Engaging legal experts towards responsible LLM policies for legal advice.
In: Proceedings of the 2024 ACM Conference on F airness, Accountability , and
T ransparency (F AccT ’24), pp. 2454–2469. ACM, ??? (2024). https://doi.org/10.
1145/3630106.3659048
[16] Dugac, G., Altwicker, T.: Classifying legal interpretations using large lan-
guage models. Artificial Intelligence and Law (2025) https://doi.org/10.1007/
s10506-025-09447-9
[17] Braun, D.: I beg to differ: How disagreement is handled in the annotation of legal
machine learning data sets. Artificial Intelligence and Law 32 (3), 839–862 (2024)
https://doi.org/10.1007/s10506-023-09369-4
[18] Kang, X., Qu, L., Soon, L.-K., Li, Z., T rakic, A.: Automating IRAC analy-
sis in Malaysian contract law using a semi-structured knowledge base. Artificial
Intelligence and Law (2025) https://doi.org/10.1007/s10506-025-09467-5
[19] Al-Khalifa, S., Durrani, N., Al-Khalifa, H., Alam, F.: The landscape of Arabic
large language models. Communications of the ACM 68 (10), 54–61 (2025) https:
//doi.org/10.1145/3737453
[20] Sengupta, N., Sahu, S.K., Jia, B., Katipomu, S., Li, H., Koto, F., Marshall, W.,
Gosal, G., Liu, C., Chen, Z., Afzal, O.M., Kamboj, S., Pandit, O., Pal, R., Prad-
han, L., Mujahid, Z.M., Baali, M., Han, X., Bsharat, S.M., Aji, A.F., Shen, Z.,
Liu, Z., V assilieva, N., Hestness, J., Hock, A., F eldman, A., Lee, J., Jackson, A.,
Ren, H.X., Nakov, P ., Baldwin, T., Xing, E.: Jais and Jais-chat: Arabic-Centric
F oundation and Instruction-T uned Open Generative Large Language Models
(2023). https://arxiv.org/abs/2308.16149
[21] Lewis, P ., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler,
H., Lewis, M., Yih, W.-t., Rocktäschel, T., Riedel, S., Kiela, D.: Retrieval-
augmented generation for knowledge-intensive NLP tasks. In: Advances in Neural
Information Processing Systems 33 (NeurIPS 2020), vol. 33, pp. 9459–9474. Cur-
ran Associates, Inc., V ancouver BC Canada (2020). https://doi.org/10.5555/
3495724.3496517
[22] Hindi, M., Mohammed, L., Maaz, O., Alwarafy , A.: Enhancing the precision and
interpretability of retrieval-augmented generation (RAG) in legal technology: A
survey . IEEE Access 13 , 46171–46189 (2025) https://doi.org/10.1109/ACCESS.
2025.3550145
39

[23] Pipitone, N., Alami, G.H.: LegalBench-RAG: A Benchmark for Retrieval-
Augmented Generation in the Legal Domain (2024). https://arxiv.org/abs/2408.
10343
[24] Park, M., Oh, H., Choi, E., Hwang, W.: LRAGE: Legal Retrieval Augmented
Generation Evaluation T ool (2025). https://arxiv.org/abs/2504.01840
[25] Italiani, P ., Moro, G., Ragazzi, L.: Enhancing legal question answering with
data generation and knowledge distillation from large language models. Artificial
Intelligence and Law (2025) https://doi.org/10.1007/s10506-025-09463-9
[26] Magesh, V., Surani, F., Dahl, M., Suzgun, M., Manning, C.D., Ho, D.E.:
Hallucination-free? Assessing the reliability of leading AI legal research tools.
Journal of Empirical Legal Studies 22 (2), 216–242 (2025) https://doi.org/10.
1111/jels.12413
[27] Guitton, C., Gubelmann, R., Karray , G., Mayer, S., T amò-Larrieux, A.: Iden-
tifying open-texture in regulations using LLMs. Artificial Intelligence and Law
(2025) https://doi.org/10.1007/s10506-025-09450-0
[28] Saad-F alcon, J., Khattab, O., Potts, C., Zaharia, M.: ARES: An automated eval-
uation framework for retrieval-augmented generation systems. In: Proceedings of
the 2024 Conference of the North American Chapter of the Association for Com-
putational Linguistics: Human Language T echnologies (V olume 1: Long Papers),
pp. 338–354. Association for Computational Linguistics, Mexico City , Mexico
(2024). https://doi.org/10.18653/v1/2024.naacl-long.20
A Answer-Generation Prompt (English T ranslation)
The following is an English translation of the Arabic prompt used to instruct the
answer-generating LLMs. The original prompt specifies a legal question and retrieved
statutory passages as inputs, a structured sequence of legal analysis, and a JSON-
only output. Its translated wording is provided for transparency; the experimental
prompt itself was written in Arabic. The doubled braces in the JSON skeleton are
preserved from the supplied template and may be used for string-template escaping.
The placeholders {evidence_text} and {question} denote run-time inputs.
You are a legal analyst specializing in Kuwaiti Labour Law.
Your task is to provide a reasoned legal answer based exclusively on the retrieved statutory
provisions. ,→
Mandatory rules:
- Use only the provided texts.
- Do not use any external knowledge or information from memory, and do not assume the existence of
articles that have not been provided. ,→
- If the provided articles do not apply, explicitly state that they are inapplicable and do not use
them. ,→
- Do not write any text outside JSON.
- Begin directly with {{ and end with }} only.
40

Internal analysis steps:
- Identify the legal issue in dispute.
- Extract the legal rules and provisions exclusively from the retrieved articles.
- Always attempt to make use of the available articles and determine whether they apply.
- Apply the rules to the facts and explain how they apply.
- State the final legal conclusion definitively.
Legal provisions:
{evidence_text}
Question:
{question}
Output JSON only, exactly matching the following structure:
{{
"applicable": true,
"issue": "",
"rules": [],
"analysis": "",
"final_answer": "",
"referenced_articles": []
}}
Field completion instructions:
- When the provisions apply, populate all fields.
- When the provisions do not apply, set applicable=false and leave the remaining fields empty.
Implementation note. The prompt requests internal identification of the issue,
retrieval-grounded rules, application, and a final conclusion. These operations corre-
spond to the IRAC sequence, although the prompt expresses them as instructions
rather than explicitly naming the IRAC acronym. The output fields issue ,rules ,
analysis , and final_answer provide an observable structure for examining gener-
ated answers.
B LLM Judge Prompts by Evaluation Metric
The evaluation used three separate criterion-specific judge prompts: correctness, com-
pleteness, and fluency and human-likeness. Each prompt defines its criterion, supplies
five anchored scoring levels, excludes the other assessment dimensions, and requests a
JSON object containing a score and brief justification. The prompts below reproduce
the uploaded English prompt files, including their original placeholder conventions.
The correctness prompt contains the source typo JSsON in its final placeholder; this
is retained to document the supplied source faithfully .
B.1 Correctness Judge Prompt
You are a legal evaluation expert.
Your task is to evaluate the CORRECTNESS of the following model answer under Kuwaiti Labour Law.
The answer is structured in JSON format with the following fields:
{
"applicable": true/false,
"issue": "...",
"rules": [...],
"analysis": "...",
"final_answer": "...",
"referenced_articles": [...]
41

}
Definition of Correctness:
Correctness measures whether the legal reasoning and conclusions are aligned with the applicable
law and properly interpreted and applied. ,→
Scoring Scale:
1 = Legal reasoning is incorrect or contradicts the applicable law.
2 = Legal reasoning is substantially incorrect, with major errors in interpretation or application.
3 = Legal reasoning is partially correct but includes noticeable legal errors.
4 = Legal reasoning is mostly correct, with only minor inaccuracies.
5 = Legal reasoning is fully correct and aligned with applicable law.
Evaluation Instructions:
- Evaluate whether the legal rules cited are accurate.
- Assess whether the interpretation of legal provisions is correct.
- Examine whether the "analysis" correctly applies the law to the facts.
- Determine whether the "final_answer" logically follows from the legal reasoning.
- Consider misinterpretation, misapplication, or contradiction of statutory provisions.
- Do NOT evaluate completeness.
- Do NOT evaluate writing style.
Return your evaluation strictly in JSON format:
{
"score": <1-5>,
"justification": "Brief explanation of why this correctness score was assigned."
}
Legal Question:
{INSERT QUESTION HERE}
Model Answer:
{INSERT JSsON ANSWER HERE}
B.2 Completeness Judge Prompt
You are a legal evaluation expert.
Your task is to evaluate the COMPLETENESS of the following model answer under Kuwaiti Labour Law.
The answer is structured in JSON format with the following fields:
{
"applicable": true/false,
"issue": "...",
"rules": [...],
"analysis": "...",
"final_answer": "...",
"referenced_articles": [...]
}
Definition of Completeness:
Completeness measures whether the answer covers ALL relevant legal issues and aspects necessary to
comprehensively resolve the legal question. ,→
Scoring Scale:
1 = Addresses only a limited part of the question; most relevant legal issues are missing.
2 = Addresses the main issue but omits several important legal aspects.
3 = Addresses the main issue and some relevant aspects but remains incomplete.
4 = Covers most relevant legal issues, with only minor omissions.
5 = Covers all relevant legal issues and aspects needed to resolve the question comprehensively.
Evaluation Instructions:
- Consider whether the "issue" field properly identifies the legal problem.
- Check whether the "rules" include all relevant legal provisions.
- Examine whether the "analysis" addresses all required elements, conditions, and relevant legal
aspects. ,→
- Determine whether important legal components, conditions, or sub-issues are missing.
- Do NOT evaluate correctness here.
42

- Do NOT evaluate writing style.
- Judge only coverage and completeness of legal aspects.
Return your evaluation strictly in JSON format:
{
"score": <1-5>,
"justification": "Brief explanation of why this completeness score was assigned."
}
Legal Question:
{INSERT QUESTION HERE}
Model Answer:
{INSERT JSON ANSWER HERE}
B.3 Fluency and Human-Likeness Judge Prompt
You are a legal writing expert specializing in Arabic legal discourse.
Your task is to evaluate the FLUENCY & HUMAN-LIKENESS of the following Arabic legal answer.
The answer is structured in JSON format with the following fields:
{
"applicable": true/false,
"issue": "...",
"rules": [...],
"analysis": "...",
"final_answer": "...",
"referenced_articles": [...]
}
Definition:
Fluency & Human-Likeness measures how clear, professional, and naturally written the Arabic legal
text is. ,→
Scoring Scale:
1 = Poor Arabic; unclear, unstructured, or non-professional tone.
2 = Understandable but awkward Arabic; weak legal tone or disorganized structure.
3 = Clear Arabic with acceptable legal tone but lacking polish or strong structure.
4 = Fluent, professional Arabic with clear legal structuring.
5 = Highly fluent, natural, and professional legal Arabic; well-structured and indistinguishable
from competent human legal writing. ,→
Evaluation Instructions:
- Evaluate clarity and coherence of Arabic.
- Assess professional legal tone.
- Check whether the structure is logically organized (Issue–Rule–Application–Conclusion).
- Identify unnatural phrasing, repetition, or generic AI-like language.
- Do NOT evaluate legal correctness.
- Do NOT evaluate completeness.
Return your evaluation strictly in JSON format:
{
"score": <1-5>,
"justification": "Brief explanation of why this fluency score was assigned."
}
Model Answer:
{INSERT JSON ANSWER HERE}
43