# Validating Multi-Model AI-Generated Acceptance Criteria in Requirements Engineering

**Authors**: Mateen Ahmed Abbasi, Petri Ihantola, Tommi Mikkonen, Niko Mäkitalo

**Published**: 2026-11-24 10:41:13

**PDF URL**: [https://arxiv.org/pdf/2611.32374v1](https://arxiv.org/pdf/2611.32374v1)

## Abstract
Large language models (LLMs) are increasingly used in software engineering to generate artifacts such as requirements, user stories, acceptance criteria, documentation, and code. Their use in requirements engineering raises important questions about correctness, traceability, and hallucination, especially because flawed specifications can affect later design, implementation, and verification activities. While much recent work on AI-assisted software engineering has focused on code generation and code-level validation, the validation of AI-generated specifications has received less attention. This paper addresses this gap by presenting a validation-oriented approach for AI-generated acceptance criteria. The approach combines retrieval-augmented generation (RAG), multi-model generation, and an explicitly structured human-in-the-loop workflow. We describe a working prototype that allows users to prepare or enter user stories, generate acceptance criteria using several LLMs, optionally augment generation with retrieved requirements-related examples, compare outputs side by side, inspect retrieved context, and select, edit, or regenerate candidate criteria before explicitly submitting a reviewer-finalized version. The system also records model outputs, user interventions, retrieval settings, and final criteria as part of a logged decision process. Rather than claiming that generation accuracy is already improved, the contribution of this work is to operationalize validation as an explicit, inspectable, and accountable process for AI-generated requirements artifacts.

## Full Text


<!-- PDF content starts -->

Validating Multi-Model AI-Generated
Acceptance Criteria in Requirements Engineering
Mateen Ahmed Abbasi1, Petri Ihantola1, Tommi Mikkonen1, and
Niko Mäkitalo1
Faculty of Information Technology, University of Jyväskylä, Jyväskylä, Finland
{mateen.a.abbasi, petri.j.ihantola, tommi.j.mikkonen,
niko.k.makitalo}@jyu.fi
Abstract.Large language models (LLMs) are increasingly used in soft-
ware engineering to generate artifacts such as requirements, user stories,
acceptance criteria, documentation, and code. Their use in requirements
engineering raises important questions about correctness, traceability,
andhallucination,especiallybecauseflawedspecificationscanaffectlater
design, implementation, and verification activities. While much recent
work on AI-assisted software engineering has focused on code generation
and code-level validation, the validation of AI-generated specifications
has received less attention. This paper addresses this gap by presenting
a validation-oriented approach for AI-generated acceptance criteria. The
approach combines retrieval-augmented generation (RAG), multi-model
generation, and an explicitly structured human-in-the-loop workflow. We
describe a working prototype that allows users to prepare or enter user
stories, generate acceptance criteria using several LLMs, optionally aug-
ment generation with retrieved requirements-related examples, compare
outputs side by side, inspect retrieved context, and select, edit, or regen-
erate candidate criteria before explicitly submitting a reviewer-finalized
version. The system also records model outputs, user interventions, re-
trieval settings, and final criteria as part of a logged decision process.
Rather than claiming that generation accuracy is already improved, the
contribution of this work is to operationalize validation as an explicit,
inspectable, and accountable process for AI-generated requirements ar-
tifacts.
Keywords:RequirementsEngineering·LargeLanguageModels·Retrieval-
Augmented Generation·Human-in-the-Loop Validation·Acceptance
Criteria·Multi-Model Generation
1 Introduction
The use of large language models (LLMs) in the context of software engineer-
ing has expanded rapidly, ranging from code generation to analysis and doc-
umentation [9]. The integration of LLMs into RE processes offers a promis-
ing roadmap for addressing long-standing challenges in requirements elicitation,
arXiv:2611.32374v1  [cs.SE]  24 Nov 2026

2 M. A. Abbasi et al.
analysis, specification, and validation [4]. In requirements engineering, LLMs
have been studied as tools to support the creation of requirements, user stories,
acceptance criteria, and other early artifacts [6]. However, these capabilities raise
questions about the correctness and reliability of AI-generated specifications.
Previous research has explored task-specific instruction tuning for require-
mentsgeneration[7].Nevertheless,theabilitytoproduceplausiblerequirements-
relatedtextdoesnotestablishitscorrectnessforaparticularproject.Acceptance
criteria describe conditions used to assess whether the expected system behav-
ior satisfies a requirement or user story. Incorrect, incomplete, or unsupported
acceptance criteria can therefore affect subsequent implementation and testing
activities.
The central challenge is therefore not only whether AI can generate accep-
tance criteria, but how to validate such criteria in a transparent, accountable,
andpracticalway.Inthiswork,validationistreatedasafirst-classactivityrather
than as an informal correction stage after generation. The proposed approach
combines optional retrieval augmentation, multi-model comparison, and explicit
human ratification to support the inspection and revision of AI-generated accep-
tance criteria before finalization. By exposing retrieved context and recording
human decisions, the workflow makes the generation and validation process more
transparent and amenable to subsequent analysis. This framing is particularly
relevant in RE, where early specification artifacts often require interpretation,
negotiation, and contextual judgment rather than purely formal proof.
This work continues our ongoing research on human-AI collaboration in
requirements engineering. In earlier work, we examined how AI is reshaping
RE practices and highlighted persistent concerns around ambiguity, traceabil-
ity, transparency, and trustworthy human-AI collaboration [1]. Later, based on
the analysis of the existing literature, we proposed the Human-AI Requirements
Engineering Synergy Model (HARE-SM), which frames AI-supported RE as a
collaborative process requiring human oversight, explainability, and feedback
loops [2]. This paper moves from the broader conceptual framing towards a
concrete validation-oriented prototype. Specifically, it focuses on AI-generated
acceptance criteria and investigates how retrieval grounding, multi-model com-
parison, and explicit human ratification can support validation before generated
criteria become final.
This paper makes three contributions:
–It proposes a hybrid workflow for generating and validating acceptance cri-
teria from user stories by combining RAG with explicit human-in-the-loop
(HITL) validation.
–Itpresentsaworkingmulti-modelprototypethatsupportsoptionalretrieval,
side-by-sidecomparisonofacceptancecriteriaproducedbydifferentlanguage
models, and structured user actions for accepting, editing, or regenerating
outputs.
–It introduces a logging design that records generated outputs, user inter-
ventions, retrieval settings, and reviewer-finalized criteria, thereby turning

Validating AI-Generated Acceptance Criteria 3
validation into an analysis-ready process rather than an informal post-hoc
correction step.
These contributions position the prototype not as a finished accuracy solution,
but as an experimental platform for studying the validation of AI-generated
requirements artifacts in a transparent and accountable way.
2 Background and Motivation
2.1 AI Support for RE
Natural language processing (NLP) has been widely used in RE to support tasks
such as classification, traceability, and quality analysis [15]. Recent advances
in LLMs have sparked AI-assisted requirements generation, and recent reviews
document growing interest in LLM-supported RE activities [14]. At the same
time, recent research identifies limitations and risks in LLM-supported require-
ments engineering, including hallucinated content, limited interpretability, and
challenges in evaluating generated artifacts [6]. Unlike traditional NLP-based
approaches, which tend to classify or detect features in already existing require-
ments, generative models produce new textual artifacts that may appear fluent
and correct but actually lack support or may even conflict with other aspects of
the project. This is particularly important for acceptance criteria. Acceptance
criteria are intended to make the conditions for satisfying a requirement or user
story more explicit and verifiable. However, generated criteria may still omit
important constraints or introduce unsupported assumptions. Human validation
is therefore needed to assess their alignment with the intended requirement and
relevant project context.
For this reason, the use of LLMs in RE should not be understood only as
a generation problem. It is also a validation problem. The generated artifact
must be checked for correctness, grounding, traceability, and alignment with
stakeholder intent before it can be treated as a reliable requirement artifact.
2.2 From Generation to Validation
Recent work on generative AI for RE shows that LLMs are increasingly ap-
plied to language-intensive RE tasks, but also highlights concerns related to
explainability, reproducibility, controllability, and evaluation [6]. These concerns
are important because requirements artifacts are not only technical descriptions;
theyalsoreflectstakeholderneeds,domainassumptions,andprojectdecisions.A
generated requirement or acceptance criterion may be syntactically well formed
while still being wrong from the viewpoint of the project.
Prior work has also investigated the generation of acceptance criteria from
user stories. For example, Li et al. proposed SimAC, an approach that uses
LLM-based simulated agile collaboration to generate acceptance criteria [11].
While approaches such as SimAC primarily investigate the generation of accep-
tance criteria, our work emphasizes the subsequent human validation process.

4 M. A. Abbasi et al.
Specifically, we operationalize multi-model comparison, inspection of retrieved
context, reviewer interventions, and explicit finalization within a single instru-
mentedworkflow.Validationinthiscontextmeansthatcandidatecriteriashould
be reviewed against the user story, available project context, and human judg-
ment. This position is consistent with the broader view of RE, where validation
often depends on stakeholder assessment, interpretation, and agreement rather
than only formal checking [12].
2.3 Fine-Tuning and Retrieval for Validation
Fine-tuning can adapt model behavior to a particular task or domain. Previous
research has explored task-specific instruction tuning for requirements genera-
tion [7]. However, fine-tuning does not by itself expose which contextual sources
support an individual generated criterion. Retrieval provides a different mecha-
nism by supplying external information as part of the generation context [10].
These approaches are not mutually exclusive.
In the current prototype, retrieval was selected to make the contextual infor-
mation supplied during generation available for human inspection. This design
allows reviewers to examine the retrieved material when assessing candidate ac-
ceptance criteria. However, the availability of retrieved context does not by itself
establishthatthegeneratedcriteriaarecorrectorsupportedbytherequirements
of a particular project.
2.4 Retrieval-Augmented Generation and Traceability
Retrieval-Augmented Generation (RAG) offers a practical way to incorporate
project-specific information into LLM prompts without changing the model
weights [10]. In RE, this is useful because requirements artifacts often need
to be interpreted in relation to other documents, such as project descriptions,
specifications, stakeholder notes, or previous requirements. By retrieving and
exposing relevant context, RAG can support grounding and traceability during
validation.
Recent RE-related work has already explored RAG for tasks such as generat-
ingtestscenariosfromnatural-languagerequirementsandrecoveringtraceability
links [5,8]. These studies show that retrieval-based methods are relevant for con-
necting generated or analyzed artifacts with supporting textual evidence. The
present work follows this direction but focuses specifically on acceptance criteria
and on the human validation process around AI-generated criteria.
2.5 Human-in-the-loop Validation and Explainability
In RE, human reviewers must remain responsible for approving requirements
content.Human-in-the-loopworkflowsarethereforeimportantbecausetheykeep
the human reviewer involved in judging the adequacy of generated artifacts. In
AI-supported work, explainability, user confirmation, and iterative refinement

Validating AI-Generated Acceptance Criteria 5
are important factors for acceptance and responsible use [13]. General human–AI
interaction guidelines also emphasize supporting user correction and appropriate
control over AI-assisted activities [3].
In our context, HITL is designed as a central part of the validation workflow
rather than as an informal correction stage. Users can compare outputs when
multiple models are selected, inspect available retrieval context, and select or
revise candidate acceptance criteria. The final result is explicitly submitted by
the reviewer, and the corresponding interaction events are recorded. Our earlier
HARE-SM framework similarly emphasized that AI-supported RE should com-
bine automation with human oversight, explainability, and iterative feedback [2].
3 Overview of the Proposed Approach
The process starts with a user story or an informal requirement that is converted
into a user story. The prototype supports three input modes: users may paste
an existing user story, construct one through a guided form, or provide a plain-
language requirement that the system converts into candidate user stories. This
design supports participants with different levels of requirements-engineering
expertise while keeping the downstream validation workflow consistent.
Optionally, the user enables retrieval, which allows the system to retrieve
relevant material from a collection of requirements-related examples. The re-
trieved text is represented using TF–IDF and ranked by cosine similarity. The
highest-rankedchunksareaddedtothegenerationpromptfortheselectedmodel
when retrieval is enabled, following the general principles of retrieval-augmented
generation [10].
The generated acceptance criteria are then displayed to the user. The system
does not presume that automatically generated output is correct. Instead, users
compare the outputs, inspect retrieved context when available, select or edit
relevant criteria, and explicitly decide whether to accept, edit, or regenerate the
generated content. All user decisions are explicitly recorded, and none of the
artifacts are treated as final until they are ratified by the user.
Figure 1 presents the end-to-end architecture, combining two concerns:(i)
optional retrievalof requirements-related examples and(ii) human-in-the-
loop validation through the interface.
4 Methodology: Retrieval-Augmented Generation for RE
4.1 Corpus Preparation and Chunking
The retrieval corpus consists of cross-domain example user stories and associated
acceptance-criteria material. The text is divided into chunks of approximately
200 FLAN-T5 tokens. The chunks are indexed for sparse retrieval and used as
additional context when retrieval is enabled. The corpus provides requirements-
related examples rather than authoritative documentation for each participant’s
software project.

6 M. A. Abbasi et al.
1. Optional Retrieval Augmentation (RAG)
Requirements-
related examples
(user stories,
acceptance criteria,
from multiple domains)Text chunks
ChunkingSparse retrieval
(TF-IDF + cosine similarity)Top-k relevant chunks
Chunk 1
Chunk 2
Chunk 3
...
Retrieved context
Optional RAG
2. Multi-Model Generation and Human Validation
User Story Input
Existing user story
Guided builder
Informal requirementModel Orchestration and Generation ⚙
Gemini
(API-based)OpenAI
(API-based)
FLAN-T5
(locally hosted)LLaMA
(Together .ai API)● ●Generated Acceptance Criteria
Model 1 output
Model 2 output
Model 3 output
Model 4 output
Human-in-the-Loop Validation (Web-Based Interface)
Compare Inspect Select / Edit Feedback Action Finalize
View outputs
side by sideExamine retrieved
context (if used)Select relevant criteria
and edit if needed✓Accept
(selected criteria)
✎Edit
(revise before finalization)
⟳Regenerate
(new candidate criteria)✓
Submit
finalized criteria
3. Logging and Data Storage
User information
(optional + required
experience fields)Session logs
(input, settings,
timestamps)Model outputs
(all generated
candidates)User interventions
(selection, edits,
feedback actions)Retrieved context
(top-k chunks)Finalized criteria
(submitted result)
Regeneration requestUser input
(+ optional retrieved context)
Fig.1: Architecture of the Acceptance Criteria Assistant, showing optional re-
trievalaugmentation,multi-modelgeneration,humanvalidation,andinteraction
logging.
4.2 Sparse Retrieval with TF-IDF and Cosine Similarity
For retrieval, we use a lightweight sparse TF–IDF vectorization approach and
rank candidate chunks via cosine similarity. This model serves as a simple and
interpretable early prototype to facilitate understanding of retrieval behavior
without the requirement of any embedding infrastructure support. The retriever
returns the top-k chunks used to augment the generation prompt when retrieval
is enabled.

Validating AI-Generated Acceptance Criteria 7
4.3 Prompt Augmentation and Traceability
The retrieved chunks are inserted into the generation prompt as a separate con-
text block while preserving the user story as the main input. This makes the
contextual material supplied to the model available for inspection during valida-
tion. The retrieved material provides additional context for generation, but does
not by itself establish that the resulting criteria are correct or consistent with
the requirements of a particular project.
The retrieval mechanism provides a transparent baseline that allows review-
ers to inspect the contextual examples supplied during generation. This visibility
supports the examination of retrieval provenance and contextual relevance, but
does not establish criterion-level traceability to authoritative project require-
ments or independently verify the correctness of generated acceptance criteria.
Sparse retrieval methods may fail to capture semantically related content ex-
pressed usingdifferentterminology.Fixed-length tokenchunksmayalso separate
relatedconstraintsacrosschunkboundaries,makingitdifficulttoretrievethefull
context needed for validation. Consequently, the present retrieval configuration
should be understood as a prototype baseline rather than a definitive retrieval
solution. Future work may explore embedding-based retrieval approaches while
preserving the same validation workflow and emphasis on inspectable context.
When RAG is enabled, the interface allows users to inspect the retrieved
context during validation. This feature is intended to make grounding visible
rather than treating retrieval as a hidden prompt-engineering step. By expos-
ing the contextual material, the system helps users judge whether a generated
acceptance criterion is supported by the retrieved contextual examples. If RAG
was not enabled for a model, the interface explicitly indicates that no retrieval
context was provided.
4.4 Multi-Model Generation Strategy
To reduce dependency on a single model and support comparative review, the
assistant integrates four models:
– FLAN-T5-Large(local inference)
– Gemini 2.5 Flash(API)
– OpenAI gpt-4o-mini(API)
– LLaMA-3.3via Together.ai (API)
The tool enforces consistent prompt structure and output formatting across
models to support side-by-side comparison.
5 System Architecture and Implementation
The prototype described in this paper represents the implementation developed
to investigate the proposed validation workflow; its components and configura-
tion may be refined in subsequent empirical studies. The system architecture

8 M. A. Abbasi et al.
facilitates the orchestration of multiple LLMs, including locally hosted and API-
based models. A common prompt generator can provide consistent directions for
variousLLMs,andretrievalcanbeenabledordisabledindependentlyforeachse-
lected model. The system allows reviewers to compare outputs from the selected
LLMs and request regeneration of candidate criteria as part of the human-in-
the-loop validation process.
The retrieval module is model-agnostic and uses lightweight, traceable tech-
niques. Retrieved documents, prompts, and user actions can be examined as
part of the validation process. Feedback and final decisions are stored separately
from model outputs so that human actions and model-generated artifacts can
be analyzed together.
5.1 Streamlit-Based Web Interface
The prototype is implemented as a Streamlit-based web application. Figures 2
and 3 show the interface as a two-stage workflow. The first stage supports user-
story preparation, model and retrieval configuration, and side-by-side generation
of acceptance criteria. The second stage supports human validation, including
criteria selection, optional inspection of retrieved context, feedback on the gen-
erated criteria, and final submission of the agreed version.
The user-story preparation stage supports three input modes. Users may
paste an existing user story, construct a user story through a guided form, or
provide an informal requirement that the system converts into candidate user
stories. This design supports participants with different levels of requirements-
engineering expertise while keeping the downstream validation workflow consis-
tent. Before acceptance-criteria generation, the prepared user story is displayed
to the user for inspection and, where supported, revision. The user then selects
one or more models together with optional retrieval augmentation.
Figure 2 shows the first stage of the prototype interface. This stage cov-
ers user-story preparation, model and retrieval configuration, and side-by-side
generation of acceptance criteria. The purpose of this stage is to prepare a clear
input artifact and expose the user to alternative model outputs before validation
begins.
The annotated elements in Figure 2 show (A) session metadata, (B) user-
story input modes, including existing story, guided builder, and requirement
conversion, (C) user story input, (D) the final story used for generation, (E)
model and RAG selection, and (F) side-by-side model outputs.
After generation, the workflow moves from model comparison to human val-
idation. The generated acceptance criteria are not treated as final requirements.
Instead, they are presented as provisional candidates that the user must inspect,
select, edit, or regenerate before submitting the agreed version.
The annotated elements in Figure 3 show (G) criteria selection, (H) optional
RAG context inspection, (I) feedback action through accept, edit, or regenerate,
(J) reviewer-finalized acceptance criteria, and (K) final submission for storage
and later analysis.

Validating AI-Generated Acceptance Criteria 9
A. Session metadata
C. User story input
D. Final story used for generationB. User -story input modes
Existing story | Guided builder | Requirement conversion
E. Model & RAG selection
F. Side -by-side model outputs
Fig.2: Generation and model comparison stage of the Acceptance Criteria As-
sistant.
Together, Figures 2 and 3 represent one continuous validation workflow. The
user first prepares or selects a user story, configures the models and retrieval
settings, and compares generated outputs. The user then validates the generated
criteria by selecting relevant items, inspecting retrieved context when available,
recording an accept, edit, or regenerate action, and submitting the final agreed
criteria. This design makes validation explicit rather than treating AI-generated
criteria as automatically accepted.
The example in Figures 2 and 3 presents a banking user story with one
primary user goal. It is used to illustrate the generation, comparison, and hu-
man validation workflow rather than to define the complexity of requirements
supported by the assistant. The prototype is not limited to this example, as it
allows users to provide their own user stories or informal requirements and gen-
erate candidate acceptance criteria using multiple LLMs. However, the present
study does not systematically classify user stories by complexity or evaluate how
complexity affects the quality of generated criteria and the effort required for

10 M. A. Abbasi et al.
H. RAG context inspection
G. Criteria selection
J. Final agreed criteriaI. Feedback action
K. Final submission
Fig.3: Human validation and finalization stage of the Acceptance Criteria As-
sistant.
human validation. Future evaluation could examine stories involving multiple
conditions, exception scenarios, dependencies, and domain-specific constraints.
The interface is designed to support both comparison and validation. Model
outputs are displayed side by side to allow reviewers to compare alternatives
rather than relying on a single generated response. Reviewers can then select
relevant criteria, edit them if needed, or request regeneration. The workflow
records the selected criteria, feedback action, and final submitted result for later
analysis.

Validating AI-Generated Acceptance Criteria 11
5.2 Model Orchestration Layer
Themodelorchestrationlayerbuildsaconsistentpromptforeachselectedmodel,
attaches retrieved context when enabled, dispatches inference requests, collects
responses, and standardizes output formatting for comparison. The study con-
figuration is frozen at the beginning of the generation process so that the se-
lected models, retrieval settings, prompt version, and token settings can be re-
constructed during later analysis.
5.3 Retrieval Module
The retrieval module includes document storage, a chunking pipeline, TF-IDF
vectorization, cosine-similarity ranking, top-k retrieval, and prompt-context con-
struction. The module is separated from the model layer so that future retrieval
strategies can be introduced without changing the overall human validation
workflow.
5.4 Logging and Data Capture
The prototype records generated outputs and instrumented human validation
events. In addition to the generated prompts and outputs, the stored data in-
cludes the session ID, timestamp data, device information, frozen study con-
figuration, the user story submitted by the participant, models used, retrieval
configuration,generatedoutputspermodel,selectedcriteria,anyeditedoutputs,
finalized acceptance criteria, and an event log with information on interaction
events. The event log data allows for tracking of key validation activities for
each run. It records configuration locking, generation initiation and completion,
selection updates, changes to edited outputs, and final submission events. The
final submission is saved to a private research repository for later analysis.
The logging design distinguishes intermediate reviewer interactions from the
final submitted artifact. Selection changes and text revisions describe how the
candidate criteria are modified during review, whereas final submission identi-
fies the reviewer-finalized result. This distinction allows subsequent analysis to
examine the validation process separately from its final outcome. The system
also includes an optional app review form that collects a rating and open-ended
feedback about what worked well and what should be improved. These app-
level reviews are not acceptance-criteria validation data, but they provide useful
usability feedback for improving the research prototype.
Before using the assistant, participants completed a research participation
form and provided affirmative consent for research data collection. Name, email
address, and affiliation were optional, while self-reported IT and requirements-
engineering experience information was required.
Participation records were stored separately from the validation logs, al-
though the records remained linkable through session identifiers. The collected
research data were stored in a private, access-controlled repository. Identifying
information was excluded from the aggregate reporting of interaction patterns.

12 M. A. Abbasi et al.
This logging allows for future research into various aspects of retrieval-based
validation, including acceptance rates, edit behavior, time needed for final deci-
sion, level of agreement between different models, and the relation of participant
background to validation actions.
6 Human-in-the-Loop Validation Workflow
The tool operationalizes HITL validation as a structured decision process:
1.Prepare:enter an existing user story, create a user story using a guided
form, or convert an unstructured requirement into user stories.
2.Generate:produce acceptance criteria from one or more selected models,
with or without retrieval support for each model.
3.Compare:show outputs side-by-side to support cross-checking.
4.Inspect:display retrieved context when RAG was enabled, allowing the
user to examine the evidence provided to the model.
5.Decide:the user can select one of three interface actions:
– Accept:retain the current selected acceptance criteria without an ad-
ditional manual text edit;
– Edit:manually revise the criteria before finalization;
– Regenerate:request new candidate criteria for further review.
6.Finalize:produce and store the agreed acceptance criteria.
7.Log:record the interaction trace for analysis.
The workflow records the selected criteria, the feedback state, and the final
submission. These records make the reviewer interventions visible for later anal-
ysis. A final Accept state does not necessarily mean that all generated criteria
were retained, since the reviewer may have selected only a subset before sub-
mission. In this paper, ratification refers to the recorded final submission of the
reviewer-selected result. It makes the finalization decision observable, but it does
not independently establish the correctness of the criteria or agreement among
all relevant stakeholders.
Thecurrentprototypepresentscriteriafromdifferentmodelpanelsseparately
to preserve their source provenance and support comparison. However, different
models may generate criteria that describe similar expected behavior, increasing
theamountoftextreviewersneedtoinspect.Forexample,Figure3showssimilar
criteria concerning account-balance updates after transactions selected from two
model panels. The example in Figure 3 illustrates the current selection and
finalization workflow rather than an independently assessed set of high-quality
acceptance criteria. The retention of similar criteria in the reviewer-finalized
result also demonstrates that final submission does not necessarily eliminate
redundancy or ambiguity. These quality aspects require separate assessment and
motivate further investigation of human validation behavior.
A possible extension would group potentially similar criteria across model
panels while preserving the original wording and source-panel information for
each variant. Theinterface coulddisplaya representative criterionforeachgroup

Validating AI-Generated Acceptance Criteria 13
whileallowingreviewerstoinspectandselectindividualalternatives.Suchgroup-
ing should not automatically merge or discard criteria, because small differences
in conditions, constraints, or expected behavior may be important. Reviewers
would remain responsible for selecting and revising the final criteria. Whether
grouping reduces review effort without hiding meaningful differences would re-
quire empirical evaluation.
7 Preliminary Observations and Planned Evaluation
Theprototypedemonstratesthattheproposedvalidationworkflowcanbeimple-
mentedasafunctioninginteractivesystemandthatitcansystematicallycapture
the information needed for later empirical analysis. The system supports user-
story preparation, optional retrieval grounding, multi-model generation, human
selection and editing of acceptance criteria, explicit feedback actions, and final
submission of the agreed criteria. In this sense, the contribution of the current
work is not a completed evaluation of model quality, but an instrumented plat-
form for studying how validation of AI-generated requirements artifacts takes
place.
The implementation illustrates several design characteristics of the validation
workflow. The three input modes support different ways of preparing a user
story. Side-by-side model outputs allow reviewers to compare alternative criteria
before finalization. Retrieved context can be inspected when enabled, making
the information supplied during generation visible to the reviewer. Criterion-
level selection, editing, feedback states, and final submission provide observable
interaction records for later analysis.
Further empirical evaluation can examine four main dimensions of the val-
idation workflow. The first is intervention frequency, namely how often users
accept, edit, or regenerate outputs under different model and retrieval settings.
The second is the nature of human edits, including removal of unsupported cri-
teria, addition of missing constraints, clarification of ambiguous language, and
reformulation into more testable criteria. The third is validation effort, includ-
ing the number of selected criteria, manual edits, and time or interaction steps
required to reach a final agreed version. The fourth is model disagreement, es-
pecially whether disagreement between models predicts higher rates of human
revision.
Therefore, we do not claim that the prototype already improves correctness
or eliminates hallucination. Instead, it provides the workflow and data collec-
tion infrastructure needed to investigate those questions systematically in future
studies.
8 Discussion and Implications for Verification
The proposed approach reflects a broad interpretation of verification and vali-
dation in requirements engineering. Acceptance criteria are not executable code,
but they strongly influence downstream development and testing because they

14 M. A. Abbasi et al.
define expected system behavior. When such criteria are generated by AI, their
fluency does not guarantee correctness, completeness, or alignment with stake-
holder intent. Validation must therefore involve contextual grounding, human
review, and an explicit decision about whether the generated text is acceptable.
Retrieval contributes to the proposed workflow by supplying additional con-
textualmaterialduringgenerationandmakingthatmaterialavailableforhuman
inspection. Reviewers can examine the retrieved context when assessing gener-
ated criteria. However, retrieved examples should not be treated as authoritative
evidence of project-specific correctness. The current implementation therefore
supports inspection of the generation context rather than automatic verification
of the generated acceptance criteria.
The human-in-the-loop workflow provides the second component of the val-
idation process. Criteria generated by the models are treated only as candidate
criteria that need to be selected, edited, regenerated, or ratified by a user before
being finalized. This ratification stage is central to the system, because valida-
tion is not hidden as an informal correction activity but is represented as an
observable decision process.
The multi-model workflow also contributes to validation. Different models
may emphasize different aspects of the same user story, and their outputs may
reveal ambiguity, lack of context, or possible over-specification. Thus, differences
between model-generated criteria are not only a nuisance but also a useful indi-
cator that closer human inspection may be needed.
Overall, the proposed system shows that trustworthy AI support in require-
ments engineering does not depend only on generating better criteria through
more capable models. It also requires interfaces and logging mechanisms that
make generated artifacts inspectable, human decisions explicit, and validation
behavior analyzable. Instead of verifying generated artifacts through mathe-
matical proofs or automated testing, the proposed method supports validation
through retrieval grounding and human assessment. This is appropriate because
requirements engineering also relies on assessment, interpretation, and stake-
holder validation [12].
9 Conclusion and Future Work
This paper presented a validation-oriented method for AI-generated acceptance
criteria in requirements engineering. The main idea of this work is not only to
generate acceptance criteria from user stories, but to support their validation
before they are accepted as final requirements artifacts. For this purpose, the
proposed approach combines retrieval-based grounding, multi-model generation,
and human-in-the-loop validation.
The prototype shows how this idea can be implemented in practice. The sys-
tem allows users to prepare or enter a user story, select one or more models,
optionally enable retrieval augmentation, compare generated acceptance crite-
ria side by side, inspect retrieved context, and then accept, edit, or regenerate
the generated criteria. The reviewer-finalized acceptance criteria are stored to-

Validating AI-Generated Acceptance Criteria 15
gether with the interaction data, which makes it possible to analyze how humans
interact with AI-generated requirements artifacts.
The contribution is a working, instrumented validation workflow rather than
an empirical evaluation of model accuracy. Because fluent AI-generated criteria
may still be unsupported, incomplete, or hallucinated, the approach makes re-
trieved context inspectable and requires human review and explicit finalization.
Future research will focus on the empirical analysis of the collected data.
In particular, we plan to examine how retrieval configurations, model choice,
and user-story complexity influence human validation decisions. We also plan
to analyze the types of edits made by users, the frequency of accept, edit, and
regenerate actions, and whether retrieval augmentation affects the occurrence
of unsupported acceptance criteria, using independent assessments of generated
requirements quality. Another direction is to investigate provenance-preserving
grouping of similar criteria generated by different models. Future studies should
examine whether such grouping reduces review effort while retaining important
differences between candidate criteria.
A further direction is to extend the prototype from validating generated
acceptance criteria to identifying requirements gaps across related software ar-
tifacts. In addition to checking whether generated criteria are grounded and ac-
ceptable, future versions could support gap-oriented analysis, including missing
requirements, hidden assumptions, inconsistencies, decision voids, traceability
gaps, and stakeholder silence gaps. This would broaden the role of the system
from acceptance-criteria validation toward a more general form of AI-assisted
requirements quality analysis.
Acknowledgments.This work has been supported by FAST, the Finnish Soft-
ware Engineering Doctoral Research Network, funded by the Ministry of Edu-
cation and Culture, Finland. Support from Business Finland is also gratefully
acknowledged (Projects ANSE (1822/31/2025) and GENIUS (2545/31/2024)).
References
1. Abbasi, M.A., Ihantola, P., Mikkonen, T., Mäkitalo, N.: Reconsidering require-
ments engineering: Human–ai collaboration in ai-native software development. In:
Euromicro Conference on Software Engineering and Advanced Applications. pp.
164–180. Springer (2025).https://doi.org/10.1007/978-3-032-04190-6_11
2. Abbasi,M.A.,Ihantola,P.,Mikkonen,T.,Mäkitalo,N.:Towardshuman-aisynergy
in requirements engineering: A framework and preliminary study. In: 2025 Sixth
InternationalConferenceonIntelligentDataScienceTechnologiesandApplications
(IDSTA). pp. 81–88. IEEE (2025).https://doi.org/10.1109/IDSTA66210.2025.
11202850
3. Amershi, S., Weld, D., Vorvoreanu, M., Fourney, A., Nushi, B., Collisson, P., Suh,
J., Iqbal, S., Bennett, P.N., Inkpen, K., Teevan, J., Kikin-Gil, R., Horvitz, E.:
Guidelines for human-AI interaction. In: Proceedings of the 2019 CHI Conference
on Human Factors in Computing Systems. pp. 1–13. ACM (2019).https://doi.
org/10.1145/3290605.3300233

16 M. A. Abbasi et al.
4. Arora, C., Grundy, J., Abdelrazek, M.: Advancing requirements engineering
through generative ai: Assessing the role of llms. In: Generative AI for Effective
Software Development, pp. 129–148. Springer (2024).https://doi.org/10.1007/
978-3-031-55642-5_6
5. Arora, C., Herda, T., Homm, V.: Generating test scenarios from nl requirements
using retrieval-augmented llms: An industrial study. In: 2024 IEEE 32nd Inter-
national Requirements Engineering Conference (RE). pp. 240–251. IEEE (2024).
https://doi.org/10.1109/RE59067.2024.00031
6. Cheng, H., Husen, J.H., Lu, Y., Racharak, T., Yoshioka, N., Ubayashi, N.,
Washizaki, H.: Generative ai for requirements engineering: A systematic liter-
ature review. Software: Practice and Experience56(2), 141–170 (2026).https:
//doi.org/10.1002/spe.70029
7. Habib, M.K., Graziotin, D., Wagner, S.: Reqbrain: Task-specific instruction tuning
of llms for ai-assisted requirements generation. arXiv preprint arXiv:2505.17632
(2025)
8. Hey, T., Fuchß, D., Keim, J., Koziolek, A.: Requirements traceability link recovery
via retrieval-augmented generation. In: International Working Conference on Re-
quirements Engineering: Foundation for Software Quality. pp. 381–397. Springer
(2025).https://doi.org/10.1007/978-3-031-88531-0_27
9. Hou, X., Zhao, Y., Liu, Y., Yang, Z., Wang, K., Li, L., Luo, X., Lo, D., Grundy, J.,
Wang, H.: Large language models for software engineering: A systematic literature
review. ACM Transactions on Software Engineering and Methodology33(8), 1–79
(2024).https://doi.org/10.1145/3695988
10. Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H.,
Lewis, M., Yih, W.t., Rocktäschel, T., et al.: Retrieval-augmented generation for
knowledge-intensive nlp tasks. Advances in neural information processing systems
33, 9459–9474 (2020)
11. Li, Y., Keung, J., Yang, Z., Ma, X., Zhang, J., Liu, S.: SimAC: Simulating ag-
ile collaboration to generate acceptance criteria in user story elaboration. Au-
tomated Software Engineering31(2), 55 (2024).https://doi.org/10.1007/
s10515-024-00448-7
12. Nuseibeh, B., Easterbrook, S.: Requirements engineering: a roadmap. In: Proceed-
ings of the Conference on the Future of Software Engineering. pp. 35–46 (2000).
https://doi.org/10.1145/336512.336523
13. Theis,S.,Jentzsch,S.,Deligiannaki,F.,Berro,C.,Raulf,A.P.,Bruder,C.:Require-
ments for explainability and acceptance of artificial intelligence in collaborative
work. In: International conference on human-computer interaction. pp. 355–380.
Springer (2023).https://doi.org/10.1007/978-3-031-35891-3_22
14. Zadenoori, M.A., Dąbrowski, J., Alhoshan, W., Zhao, L., Ferrari, A.: Large lan-
guage models (llms) for requirements engineering (re): A systematic literature re-
view. arXiv preprint arXiv:2509.11446 (2025)
15. Zhao, L., Alhoshan, W., Ferrari, A., Letsholo, K.J., Ajagbe, M.A., Chioasca, E.V.,
Batista-Navarro, R.T.: Natural language processing for requirements engineer-
ing: A systematic mapping study. ACM Computing Surveys (CSUR)54(3), 1–41
(2021).https://doi.org/10.1145/3444689