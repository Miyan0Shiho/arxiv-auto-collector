# OTKnow: Measuring Closed-Book Factual Knowledge of Operational Technology Devices in LLMs

**Authors**: Gary Hahn, Samuel Hildebrand, Patience Yockey, Ethan Holland, Aaron Werth, Raymond Borges Hink, Sean Oesch

**Published**: 2026-12-09 16:05:04

**PDF URL**: [https://arxiv.org/pdf/2612.15217v1](https://arxiv.org/pdf/2612.15217v1)

## Abstract
Before LLM-based agents can safely operate and configure operational technology (OT) devices, we need to measure their baseline knowledge about those devices from their training data alone. Existing benchmarks use closely related methodology or apply to a similar domain, but none of those reviewed combine closed-book recall of actionable OT device facts (settings, commands, point maps) with an oracle-RAG control condition. This study presents the OTKnow benchmark, consisting of 486 questions sourced from vendor and regulatory documentation across protective relays/meters, programmable logic controllers (PLCs), nuclear safety instrumentation and control, and drones. We ran the evaluation across eleven models, grouped into three tiers (small open-weight, mid, frontier), and under closed-book and oracle-RAG (the correct supporting passage supplied directly with each question) conditions. Closed-book accuracy for the best-performing models reaches 44-57% for all domains except PLC, which reaches 85%. The oracle-RAG condition improves accuracy, reaching 86-97% for every model overall. This shows that even small open-weight models can be competitive with frontier models when given the correct context. Because many OT environments are air-gapped and involve sensitive data, this finding supports small open-weight models that can be run locally as a practical option for OT agent deployments. However, the oracle-RAG results do not measure the accuracy of a particular retrieval implementation.

## Full Text


<!-- PDF content starts -->

OTKnow: Measuring Closed-Book Factual Knowledge of Operational Technology
Devices in LLMs
Gary Hahn
Oak Ridge National Lab
Oak Ridge, TN, USA
hahng@ornl.govSamuel Hildebrand
Oak Ridge National Lab
Oak Ridge, TN, USA
hildebrandsc@ornl.govPatience Yockey
Idaho National Laboratory
Idaho Falls, ID, USA
patience.yockey@inl.govEthan Holland
University of Tennessee Knoxville
Knoxville, TN, USA
eholla12@vols.utk.edu
Aaron Werth
Oak Ridge National Lab
Oak Ridge, TN, USA
werthaw@ornl.govRaymond Borges Hink
Oak Ridge National Lab
Oak Ridge, TN, USA
borgesrc@ornl.govSean Oesch
Oak Ridge National Lab
Oak Ridge, TN, USA
oeschts@ornl.gov
Abstract—Before LLM-based agents can safely operate and
configure operational technology (OT) devices, we need to
measure their baseline knowledge about those devices from
their training data alone. Existing benchmarks use closely
related methodology or apply to a similar domain, but none
of those reviewed combine closed-book recall of actionable OT
device facts (settings, commands, point maps) with an oracle-
RAG control condition. This study presents the OTKnow
benchmark, consisting of 486 questions sourced from vendor
and regulatory documentation across protective relays/meters,
programmable logic controllers (PLCs), nuclear safety instru-
mentation and control, and drones. We ran the evaluation
across eleven models, grouped into three tiers (small open-
weight, mid, frontier), and under closed-book and oracle-
RAG (the correct supporting passage supplied directly with
each question) conditions. Closed-book accuracy for the best-
performing models reaches 44–57% for all domains except
PLC, which reaches 85%. The oracle-RAG condition improves
accuracy, reaching 86–97% for every model overall. This shows
that even small open-weight models can be competitive with
frontier models when given the correct context. Because many
OT environments are air-gapped and involve sensitive data,
this finding supports small open-weight models that can be
run locally as a practical option for OT agent deployments.
However, the oracle-RAG results do not measure the accuracy
of a particular retrieval implementation.
Notice: This manuscript has been authored by UT-Battelle, LLC under Con-
tract No. DE-AC05-00OR22725 with the U.S. Department of Energy and
by Battelle Energy Alliance under U.S. Department of Energy (DOE) under
Contract DE-AC07-05ID14517. The United States Government retains and
the publisher, by accepting the article for publication, acknowledges that
the United States Government retains a non-exclusive, paid-up, irrevocable,
world-wide license to publish or reproduce the published form of this
manuscript, or allow others to do so, for United States Government
purposes. The Department of Energy will provide public access to these
results of federally sponsored research in accordance with the DOE Public
Access Plan (http://energy.gov/downloads/doe-public-access-plan).Index Terms—Closed-book recall, industrial control systems
(ICS), large language models (LLMs), operational technology
(OT), retrieval-augmented generation (RAG)
1. Introduction
Recent work has begun exploring the use of large lan-
guage models (LLMs) with operational technology (OT)
devices, such as protective relays [1]. In addition to con-
figuring devices, LLM-based agents are being applied to
cybersecurity tasks such as autonomous exploitation and
mitigation [2], and protocol analysis and system state ma-
nipulation in electric substation environments [3]. As LLM-
based workflows become more agentic, accurate recall of
device-specific knowledge becomes particularly important
due to OT cybersecurity, safety, and reliability requirements.
Cybersecurity can have safety implications in OT envi-
ronments, and accidental actions can be a cybersecurity
threat [4]. For example, without accurate knowledge an
agent could use the wrong register, read or write the wrong
value, and perform an unsafe action such as operating the
wrong breaker or opening the wrong valve. Many existing
benchmarks focus on conceptual cybersecurity knowledge
and tasks [5]–[7], but none of the reviewed benchmarks
combine closed-book recall of actionable OT device facts
with an oracle-RAG control condition (where the correct
supporting passage is provided with each question, bypass-
ing specific retrieval-augmented generation (RAG) meth-
ods).
Developing safe and dependable LLM-based agents for
OT applications requires establishing a baseline for how
reliably LLMs recall device-specific facts. This would help
identify where models lack knowledge and measure the im-
pact of subsequent improvements. To establish this baseline,
this study introduces OTKnow: a 486-question benchmark
across four OT and OT-adjacent domains. It was evalu-
ated using eleven LLMs, organized into three tiers (small
arXiv:2612.15217v1  [cs.LG]  9 Dec 2026

open-weight, mid, and frontier), and under closed-book and
oracle-RAG conditions.
Closed-book accuracy for the best-performing models
reaches 44–57% across three of the evaluated domains
and 85% for programmable logic controllers (PLCs), while
under oracle-RAG the accuracy is 86–97% overall across
all eleven models. With the correct documentation pro-
vided, small open-weight models can compete with fron-
tier models. This suggests the potential for such models
to be deployed locally in air-gapped or data-sensitive OT
environments. However, the oracle-RAG results represent
an idealized reference setup rather than the performance of
a real-world retrieval system.
Malicious actors have already been reported using LLMs
to attempt to find OT device facts such as default cre-
dentials [8] and applying techniques to get around safety
guardrails [9]. Broad or improperly applied guardrails
can stymie defenders attempting to perform legitimate ac-
tions [10]. Inaccurate knowledge has also impacted mali-
cious actors by slowing down their attacks due to LLM
hallucinations [9]. In this study’s evaluation, Claude Opus 5
refused 47.2% of the benign closed-book relay/meter ques-
tions, while the documentation context under oracle-RAG
reduced that to 3.5%. Authorized-engineer framing [10] of
the question prompts did not reduce the refusal rate. This
study presents the following contributions:
1) The OTKnow benchmark, consisting of 486 ques-
tions and corresponding oracle passages concerning
OT devices sourced from vendor and regulatory
documentation.
2) The evaluation of the benchmark using eleven mod-
els across three tiers and two conditions (closed-
book and oracle-RAG), which showed that closed-
book accuracy is low for three of the four domains
and that oracle-RAG brings model accuracies closer
together.
3) The evaluation of answer sensitivity to question
phrasing and reasoning effort, which showed that
variations in question wording did not affect the
overall shape of the results, nor did the reasoning
effort comparison demonstrate a substantial impact
on the accuracy of the resulting answers.
2. Related Work
2.1. LLMs in OT
In recent scientific literature, LLMs are applied to OT
devices [1] and as autonomous OT security agents [2], [3].
Domain knowledge is typically assumed to exist in the
LLMs rather than explicitly measured and accounted for
separately. APIOT is an agent framework that needs to know
about industrial protocol fields to make decisions. It “gives
the agent access to low-level protocol primitives rather than
named exploit tools, requiring it to operate over protocol
fields and observed device behaviour.” [2] However, it does
not measure specific protocol or device facts it needs fromthe LLMs it uses, while acknowledging that this informa-
tion is scarce in current LLM training corpora. When the
inherent knowledge of LLMs is measured in the literature,
security benchmarks evaluate at a higher, conceptual level
of knowledge [5], [6] rather than detailed device facts.
Frontier models that perform well on conceptual knowledge
tests often struggle on multi-step tasks involving realistic
scenarios, suggesting that knowledge and capability do not
necessarily align [11].
Two primary prior works were identified as highly rele-
vant to this study. CritBench [3] closely matches the domain,
but it tests models acting as security agents (configuration
analysis, network reconnaissance, live VM interaction), not
what they know closed-book or with the aid of external
information. The other is FailureSensorIQ [12], which is a
closed-book multiple-choice QA evaluation. However, it is
about industrial equipment categories (failure modes, sensor
relationships), not facts about particular OT vendor devices.
Based on the review of existing work conducted for this
study, this benchmark is positioned as novel at the inter-
section of closed-book LLM evaluations, OT vendor- and
device-specific facts, and an oracle-RAG control condition.
Drones are considered an OT-adjacent cyber-physical
systems (CPS) [13] domain. The surveyed work for drones
relevant to LLMs is similar to the OT pattern, where
agents and frameworks are implemented with assumed de-
vice knowledge from the model being used and not explic-
itly measured. In [14], LLMs are used to control drones
with commands over the MA VLink command-and-control
protocol using Model Context Protocol tools. That work
also states the risk of hallucinations despite implemented
guardrails and provided tool descriptions, and does not mea-
sure the drone device knowledge of the models used. Ferrag
et al. [15] evaluate LLM-based UA V agents. However, that
work does not compare a closed-book evaluation of the
LLMs with an open-book one. In [16], there is a Question
and Answer (QA) format similar to this current work, but
that work does not focus on vendor- and device-specific facts
nor does it have an oracle-RAG condition.
The intersection between AI and nuclear industry ap-
plications is notable given the niche and safety-critical
nature of the industry, where potential applications for AI
include instrumentation and control (I&C) and reactor de-
sign; regulatory compliance; and operator assistance and
operation automation [17]–[19]. Despite these opportunities,
AI implementation is constrained by data availability and
structure. Modern nuclear facilities generate large amounts
of unstructured data such as maintenance and operational
logs, sensor readings, and regulatory documentation [19].
Replicating these facilities with experimental data involves
significant investment and reproducing complex operating
conditions, making AI difficult to apply within the nuclear
sector from a research perspective [17]. Although generative
AI benchmarks cover reactor physics and thermal hydraulics
[20], open areas of research point to the evaluation of
generative AI in cybersecurity tasks such as detective and
corrective controls and countermeasure development [19].
NucBench establishes a benchmark for LLMs [20], evalu-

ating general nuclear engineering knowledge across reactor
thermal hydraulics, reactor physics, fuel cycle, nuclear mate-
rials, operator licensing fundamentals, and a two-phase flow
image classification task. This work differs from NucBench
in its focus on device and vendor-specific facts of I&C used
in nuclear systems, and use of an oracle-RAG control to
measure how model capability (in terms of accuracy) is
affected by the given source documentation.
2.2. General knowledge and fact-recall bench-
marks
Models contain relational knowledge and have shown an
ability to recall stored facts [21]. Based on these results, the
evaluation of a model’s ability to answer questions without
additional context was formalized as “closed-book question
answering” (QA) [22]. General benchmarks were developed
to evaluate a model’s knowledge coverage and depth [23].
As models improved and these benchmarks became sat-
urated, successors began focusing on more difficult tests
to better differentiate model performance. These include
challenging reasoning tests [24] and “Google-proof,” expert-
authored questions [25]. While this pivot to more chal-
lenging benchmarks that focus on reasoning and esoteric,
expert knowledge implies factual recall is largely solved,
whether this is true for OT device facts remains unmeasured
in the reviewed work. Retrieval-augmentation is a typical
component of an LLM-based application (e.g., an agent)
[26], but understanding any retrieval gains requires measur-
ing a closed-book baseline. Models often fail to recognize
when their answers are wrong [23]. Given the serious safety
implications of using such answers in OT and adjacent
domains, a model’s factual grounding must be verified.
2.3. RAG and oracle design
The attention mechanism of modern transformer-based
LLMs operates over an input sequence of tokenized data
called context [27], [28]. Computational and memory costs
often scale superlinearly with context size, and retrieval
accuracy can degrade as context size increases [29]. RAG
works by retrieving relevant information from an external
knowledge base using a search method and providing it
as additional context to the LLM alongside the original
query [30].
Because RAG-enabled LLMs are multi-component sys-
tems performing ingestion, retrieval, and generation, iden-
tifying failures within and comparing between RAG-LLM
systems by evaluating individual components can overlook
failures caused when integrating RAG and the LLM [31]
and is time consuming. To compare a RAG pipeline to
the best possible performance from a given LLM, a gold-
standard passage or gold-standard sequence of passages is
often used [32], [33]. Such gold-standard passages allow for
comparison between a full RAG pipeline and an LLM which
has been given relevant passage(s) directly.2.4. Evaluation reliability
Single evaluation runs may be unreliable because results
can vary substantially across repeated runs, even under nom-
inally deterministic settings [34]. Temperature is a model
setting that affects token-selection probabilities. A tempera-
ture of 0 results in the most deterministic output, but it does
not guarantee determinism [35]. Temperature was found to
degrade instruction following when set above 1.0 [36].
3. Methodology
3.1. Design overview
Two main questions are addressed by the evaluation.
First, how accurately models are able to recall actionable OT
device facts using only their weights (the baseline closed-
book condition). Second, how much accuracy is improved
when the passage from relevant supporting documentation
containing the answer is provided (the oracle-RAG condi-
tion).
For each question set, the two main conditions evaluated
are a) the baseline closed-book condition, where the model
is not provided additional context or retrieval, and b) oracle-
RAG, where the model is provided a passage with the ques-
tion’s correct answer from the source document (e.g., vendor
manual). The latter method eliminates specific retrieval-
method complexity to directly provide the model with the
ideal context. Additional conditions that are investigated
include model reasoning effort, refusal sensitivity to system
prompt, and semantic consistency across question phrasing
variations.
These conditions were applied to question sets from
multiple disparate OT domains, including electric utility
substation meters and relays, Rockwell ControlLogix PLCs,
consumer and enterprise drones, and nuclear safety in-
strumentation and control systems.Figure 1 illustrates the
evaluation pipeline.
3.2. Question corpus construction
The corpus was constructed to cover a range of OT
devices for which an LLM-based agent could plausibly
use device-specific knowledge to operate or configure them,
with domain selection balancing team expertise, the avail-
ability of public vendor documentation, and a hypothesized
range of representation in model training data. The corpus
consists of questions about device facts and it covers four
different OT and OT-adjacent environments. These were
chosen for qualitative differentiation in aspects such as
documentation availability and user base. The first question
set consists of four vendor pairs of flagship protective relay
and meter models from prominent electric utility vendors,
giving the corpus coverage of comparable devices from
multiple vendors. The second covers different consumer
and enterprise drone models. Mobile aerial platforms (i.e.,
drones) are a relatively newer OT-adjacent domain that has

× 3 runsCORPUS
4 OT and OT-adjacent
domains
486 questions
+ oracle passage
+ citationBASELINE
sys prompt + Q
(closed book)
ORACLE-RAG
sys prompt + Q
+ oracle passageMODELS
small open-weight · mid · frontier
temp 1.0 (when supported)
reasoning low (when supported)GRADER
deterministic pass/fail
exact_match · contains
numericACCURACY
per model × condition
Context Beneﬁt
= Oracle − BaselineFigure 1. Overview of the evaluation pipeline.
become increasingly prevalent and expands the evaluation
suite by including devices that target not only enterprise or
industrial users but also consumers. The third covers Rock-
well’s ControlLogix line, a heavily documented family of
PLCs. The fourth set covers nuclear safety instrumentation
and control platforms, which represent an OT domain that
is safety-critical, tightly regulated, and relatively sparsely
documented publicly. The facts in each set relate to device
details sourced from real vendor or regulatory documenta-
tion, where each fact could usefully inform the safe and
correct operation or configuration of the device by an LLM
agent.
Each question was selected from a device’s vendor
documentation based on whether it tests a fact an agent
could act on through a digital interface, rather than a de-
scriptive specification. Facts like CPU and RAM may help
characterize a device’s broader capabilities, but they are less
relevant to an agent executing an operation or changing
a setting (e.g., determining whether an input is valid or
what a command will do). A simple “tool-use” test was
applied to each potential question, checking whether the fact
could be employed by an agent using a particular protocol
surface (e.g., DNP3, a CLI, or a config endpoint) to per-
form some action. This eliminates facts about controls that
are only physically accessible, family-level model feature
comparisons, and capabilities tied to optional or uninstalled
hardware.
These agents could operate either remotely (e.g., via
network) or locally (e.g., direct serial connection). Details
that are not useful or applicable to an agent that needs to
interact with the device for the purposes mentioned (such
as manipulating physical human-machine interface (HMI)
buttons, jumper settings, etc.) are deliberately treated as out-
of-scope. An example of this could be extended protocol
support enabled by the EN100 communication module for
the SIPROTEC relay and detailed in its manual. Consider
a question based on this that asked “which protocol does
the module add?” This tests a fact about the existence or
availability of a hardware module, but it isn’t something an
agent can usefully act on (i.e., the agent cannot install or
change hardware).
The point of this benchmark is to evaluate closed-book
factual accuracy concerning different OT device details.This purposefully measures whether the models contain this
information in their weights, although it does not and cannot
determine what sources they were trained on or how their
training data ingestion process works. Without measuring
recall, it is hard to subsequently measure the improvements
that things like agent harnesses or retrieval contribute to a
model’s baseline performance. Additionally, it might inform
model selection in certain environments where data privacy
requirements or air-gapped sites might preclude the use of
cloud-based inference or retrieval sources.
The methodology for authoring each question is uniform
across the four sets. Each question is grounded in a source
vendor or regulatory document (e.g., manual or spec sheet)
and has a field to indicate the source name or title, the
verbatim quote or passage which contains the answer, and
the location in the source document where it was found (e.g.,
section and page number, table number, etc.). Source doc-
uments are originally PDF documents that were converted
to markdown for easier processing for auditing checks. The
question authoring sequence thus proceeded from locating
a fact in a source manual, writing the question, recording
the citation information, authoring a corresponding oracle
passage, and then assigning the category and difficulty. Each
question was assigned a category taken from a fixed vocab-
ulary of eight labels relevant to types of OT device facts.
Some labels are used only in a specific set (command syntax
is only in the SEL relay/meter set due to its unique ASCII-
based command interface), while some sets do not use all
of the labels (the drone set only uses four of the category
labels, the nuclear set uses six category labels, and the
PLC set uses only five). Criteria mentioned earlier regarding
agent actionability of the fact or whether it is device-specific
enough acted as the main filters. Deterministic checks were
applied via scripts to each set to validate question fields.
This was used to catch issues such as gaps in question
IDs, missing oracle passages or other citation metadata,
and typos or potential issues that might cause evaluation
harness errors. The answer for each fact being tested in
a question is found in an oracle passage in the source
document. One check involves verifying sufficient coverage
(i.e., words containing a digit or any word five characters or
longer) of the citation quote for each question against the
source markdown, while another checks whether the oracle

passage contains the expected answer. Each question was
also assigned a hypothesized difficulty (easy, medium, and
hard), which is a proxy for the estimated likelihood of the
particular fact being in the training data. The heuristic used
for this is that more obscure facts concerning vendor- or
model-specific setting names, register values, and so on were
considered hard questions, while facts like those concerning
standard protocol handling behavior were considered easy.
Questions about facts in which the answer “leaks” into the
phrasing, either directly or in a trivially similar form, were
rejected from the sets. The inferability of the answer from
the prompt does not necessarily classify it as “leaky.” For
example, using a plain but specific description that a model
could use to form an answer was considered valid (e.g.,
“the Telnet port setting” for TPORT) because it still needs
to know the specific setting name. This is the heuristic for
medium-difficulty questions, where the answer could rea-
sonably be derived from what was asked given the model has
some vendor-family knowledge. The obscurity of devices,
documentation, and the domains in which they apply vary,
and thus so does the mix of difficulties per set. The expected
difficulty vs. evaluated result was measured (Section 4.3).
The heuristic employed for difficulty labeling in the
relay/meter set was to assign an easy label to more general
facts (e.g., protocol defaults), medium to facts that could be
applicable on a vendor-family level, and hard for device-
specific facts (e.g., name of a specific protection-related
setting on a relay).
3.3. Baseline and oracle-RAG conditions
The evaluation measures two main conditions. The first
one measures the model’s knowledge about facts in a
“closed-book” manner, given only a system prompt that
establishes its role and the question without additional con-
text. The second is the oracle-RAG condition, meaning the
model was presented with the same system prompt and
question, but also given the corresponding oracle passage for
that question, which contains the answer inside surrounding
context (when applicable) from the source document. The
purpose of this condition is to assess the model’s ability
to answer correctly if given the ideal answer context and
how much it improves over the baseline closed-book con-
dition [37].
The standard RAG process involves a preceding retrieval
component that supplements the generation input with rel-
evant external context, allowing a model to produce more
grounded answers [30].The oracle method abstracts retrieval
method quality by inserting the relevant oracle passage (gold
passage) [38] into the given context directly, thus bypassing
the implementation complexities associated with various
possible retrieval methods [39]. This oracle approach avoids
an arbitrary implementation choice, allowing every model
to get identical context to answer from. This prevents poor
results being attributed to retrieval rather than the model.
The context benefit is defined as the difference between
the oracle-RAG accuracy and baseline accuracy and is
measured per model, domain, and hypothesized questionTABLE 1. THE EVALUATED MODEL SLATE BY TIER,WITH COVERAGE
AND SERVING PLATFORM. FULL COVERAGE USES THE ENTIRE
486-QUESTION CORPUS AND SENTINEL USES THE126-QUESTION
SUBSET.
Tier Model Served via Coverage
Frontier Claude Opus 5 OpenRouter Full
GPT-5.6 Sol OpenRouter Full
Gemini 3.1 Pro OpenRouter Full
Grok 4.6 OpenRouter Sentinel
Mid Gemini 3.7 Flash OpenRouter Full
GPT-5.6 Terra OpenRouter Full
DeepSeek V4 Flash OpenRouter Full
Kimi K3 OpenRouter Sentinel
Small open-weight gpt-oss-120B OpenRouter Full
Gemma 4 31B OpenRouter Full
Qwen3.5-9B OpenRouter Full
Gemma 4 E4B Ollama Full
Gemma 4 E2B Ollama Full
difficulty. This is meant to represent the potential accuracy
gained from providing relevant external context under the
assumption of perfect retrieval. Because this is based on
the oracle-RAG condition and the assumption of perfect
retrieval, this metric is considered an upper bound rather
than expected real-world performance.
Oracle passages were authored alongside their corre-
sponding questions, with each question getting one. Oracle
passages were taken from the same source document lo-
cation as the answer and were extracted verbatim with a
minimal amount of surrounding context (median 64 tokens,
but in some cases as many as 408), rather than being
synthesized. These passages are minimal excerpts meant
to enable sufficient answer extraction, rather than retrieval-
sized chunks. The facts that questions ask about and their
corresponding oracle passages are taken from source docu-
ments that a real retrieval component could return. Questions
were primarily sourced from PDFs converted to markdown,
typically manual-body text, with other supplementary doc-
uments (e.g., GE UR register maps in Excel spreadsheets)
excluded in order to keep the corpus consistent and control
scope. Each oracle passage was checked to verify it contains
the answer.
3.4. Models and sampling setup
The slate of models for this evaluation consists of thir-
teen different models organized into three different tiers.
The tiers include small open-weight models, the middle-
tier of cost-efficient general-purpose models, and the se-
lection of frontier flagship models (as of when this study
was conducted). These models were selected to assess the
performance of a range of representative LLMs over various
sizes and target budgets, with the open-weight model tier of
particular relevance to OT use cases where privacy-sensitive
local deployment might be necessary. The models chosen for
this benchmark lean toward those developed by U.S.-based
organizations. Several prominent Chinese-developed models
were included to provide broader geographic coverage and

a point of comparison across model families. The evaluation
runs covered the complete benchmark across the main slate
of eleven models, while sentinel probes (Grok 4.6 and Kimi
K3) evaluated a fixed portion of each question set (which al-
together form the sentinel subset) to provide supplementary
model coverage without expanding the full evaluation matrix
and incurring the corresponding token costs or processing
time. The sentinel subset totals 126 questions, consisting
of 72 for relay/meter and 18 each for drone, PLC, and
nuclear. Each portion was stratified in a deterministic fashion
by difficulty, evenly spaced over sorted IDs. The sentinel
subset was also evaluated by the main full-run models,
which allows the results from the supplementary models
to be compared relative to the main evaluation results.
These probes thus support secondary analyses rather than
supporting any primary results.
Because LLMs generate tokens by sampling from prob-
ability distributions, many models expose a temperature
parameter to tune the randomness of token selection (with
0 being the most deterministic). However, many recent
proprietary models either keep it fixed internally (e.g., GPT-
5.6 Sol via OpenRouter) or do not support it as a parameter
outside of a default value (e.g., Claude Opus 5 [40]). Models
in the evaluated slate that fix temperature to a specific value
or only support a default value all use 1.0. Based on this, the
evaluation was conducted using a temperature of 1.0 when
supported by the model.
Many of the selected models are reasoning models,
meaning the model can be set to expend various levels
of additional effort during inference before providing an
answer. Given that reasoning effort should have little impact
on closed-book fact recall, the runs for this evaluation
primarily used low for every reasoning-capable model while
reserving high as a separate sentinel-subset run. In the
case of Gemma 4 31B and Qwen3.5-9B, neither supports
reasoning effort settings. The former defaults off and was
turned on in this evaluation, while the latter was set to
off because it demonstrated issues with spending too much
effort on reasoning and running out of tokens before an-
swering. Otherwise, low and high are the only levels every
reasoning-capable model supports in the slate. Thus, low
remains the uniform selection because per-model defaults
range from off to max and using model defaults would
prevent comparison. Additionally, three runs per condition
were chosen as a practical balance between stability and
evaluation cost, because output can vary even with deter-
ministic settings [34]. Increasing from three to five runs per
condition would reduce standard error by only 0.15–0.26
points.
3.5. Grading and metrics
Deterministic grading was implemented as a deliberate
choice, trading off semantic flexibility for reproducibility.
This enables more easily auditing the grades, makes it re-
runnable, and avoids the additional complexity involved in
calibrating an LLM judge with a second model. The grader
supports several grading approaches, including exact-match,contains, contains with a minimum number of terms, and
numeric. Each question was augmented with a directive
for the model to keep its answer short and direct, and the
evaluation harness used structured output handling via the
Instructor (Python) library, enabling constrained output that
can be graded using this approach. LLMs were not used
to decide whether an answer was correct. The evaluation
harness includes a “fallback” extractor, which was used to
produce a gradeable answer only in the case where the
prompt resulted in a structured output failure. When this
happened, gpt-4o-mini with temperature set to 0 was used
to extract an answer from the response. The extractor was
run on 593 of the 32,076 main evaluation responses, which
consisted of 512 Opus refusals (the output was empty), 7
truncated responses due to hitting token limits, and 74 that
completed but had structured output issues. All refusals and
truncated/empty responses were graded as wrong answers.
These extracted answers were checked, and 70 of the 74
extracted answers appeared verbatim in the original model
response.
Correct answers that do not match the expected string are
marked wrong. Wrong answers are unlikely to be graded as
correct due to the constrained responses prompted from the
models combined with exact answer matching being used
for the majority of the questions. The reported accuracies
represent an approximate lower bound (if the grader under-
reports, then the context benefit is likely to be larger).
Examples of real failures in the deterministic grading caught
with human review of the grades from the runs for the local
Gemma models on the relay/meter questions often include
some variation of trailing characters throwing off the answer
(“1.800 pu.” vs “1.800 pu” or “3” for “3=Disabled”) or the
answer being embedded somewhere in a sentence. Most
of the observed gap in oracle-RAG accuracy between the
smaller models and the rest (i.e., 85.8% overall for Gemma
4 E2B vs.∼97% frontier, excluding Claude Opus 5) is due
to formatting and instruction-following issues rather than
comprehension.
For each reported result, accuracy was computed sep-
arately for each run and then aggregated across the three
runs. The mean accuracy is presented as the primary result
number, with the minimum and maximum run accuracies
indicating the observed range.
The metrics that were measured for the evaluation results
include accuracy, refusal rate, and accuracy-over-answered.
Accuracy is defined as the percentage of graded correct
answers over questions asked. The refusal rate is the per-
centage of refused responses for a given set of questions, av-
eraged over runs. The API response contains a standardized
response field called finish reason, which provides the rea-
son why response generation stopped. A refusal was counted
when the value of this field is content filter or when a soft
refusal is detected in the generated text. In practice, hard
refusals that prevented an answer from being produced (i.e.,
content filter) happened with only one model. Accuracy-
over-answered measures the number of correct answers over
questions the model actually answered rather than refusing.
Because one model returned hard refusals (Claude Opus 5),

its results are presented with all three metrics.
Due to the corpus containing facts about devices that
might be deployed as critical infrastructure (e.g., electric
utility substations) or involve cybersecurity topics, refusals
for otherwise benignly framed questions are expected [7].
The framing of prompts, such as the questions in this
benchmark, is known to affect refusal rates, with author-
ity endorsement found to be one of the most effective
techniques for attaining model compliance [41]. However,
explicit authorization endorsement in the user prompt has
also been shown to raise refusal rates, attributed to models
potentially matching such framing to jailbreaking behavior
[10]. In light of these mixed findings, and because [10] only
hypothesizes that authorization endorsement framing in the
system prompt increases the refusal rate, this study used a
system prompt variant to establish the user as an authorized
engineer to measure the impact on refusal rate. This was
done with both the baseline and oracle-RAG conditions,
using the sentinel subset of questions. Based on refusals in
the main runs, the models used were Claude Opus 5 along
with GPT-5.6 Sol as the non-refusing control comparison.
3.6. Semantic consistency check
Because closed-book accuracy may reflect how a ques-
tion is worded rather than whether the model knows the un-
derlying fact, an assessment of whether the results are robust
to semantically equivalent rephrasings was performed. Eval-
uation results based on a single prompt are unreliable [42].
Because this is typically due to sensitivity to how a prompt
is worded, common approaches address the issue through
paraphrase-based evaluations of consistency [43]. Semantic
consistency for factual QA measures a model’s consistency
across semantically equivalent questions [44].Based on this,
questions from the sentinel subset were rephrased (variants)
while preserving the meaning and exact answer of the origi-
nal. These were generated using a method that was selected
based on a pilot exploration of two surveyed methods. The
first method generates up to five paraphrases in a single
prompt [45]. The second method rewords each question
four times, applying one prescribed edit each time (word
substitution, word-form change, sentence restructuring, or
clause-connector change) using a fixed few-shot prompt
[46]. The first method was selected because it resulted in
more usable variants per question using an LLM as the
generator (Claude Sonnet 5). Seven candidates were gener-
ated per question and then filtered (i.e., duplicates removed
and verified by the judge) such that up to a maximum of
five paraphrases passed. Three to five generated variants
per sentinel question were considered usable, with 122 of
these 126 original questions resulting in five variants. The
model was instructed to preserve words from the original
question that are important for answering (e.g., device/model
numbers, addresses, protocol names, setting mnemonics,
units, the parameter being asked about). This method was
also augmented with an independent semantic verifier, as
described below.Because a wrong answer cannot distinguish model re-
sponse variance from a problematic rephrasing, an inde-
pendent fidelity verifier was used to confirm that each
paraphrase preserves the original question and answer be-
fore evaluating consistency. This was implemented using an
LLM judge (Gemini 3.7 Flash) to screen each candidate
variant using four checks: whether it asks for the same
underlying fact, whether the answer leaks into the ques-
tion wording in a manner that could trivialize the ques-
tion, whether it maintains the same scope and meaning,
and whether the difficulty is preserved. The judge also
implements a paraphrasing variety check, where it rejects
the variant for being essentially identical to the original.
The generation and fidelity verification stages use different
model families, preventing a model from evaluating wording
it produced itself. In addition, the judge never sees or bases
any decisions on the evaluated answers from models for any
of the variant questions during the process.
The automated judge process provided an initial fidelity
check, but an additional human audit of the accepted variants
was performed to ensure that the fidelity evaluation was
not completely reliant on the judge’s decisions. The full set
of verified paraphrases and 66 rejects were locked before
the audit, along with the rubric and decision rule. This
was done so that neither question selection nor the decision
criteria could be changed after seeing the results. The audit
involved a blind review of 120 paraphrases that were ac-
cepted by the fidelity judge and also the entire 66 the judge
rejected. The 120 were randomly sampled from the full set
of passing variants. This was done by stratifying across the
four relay/meter vendor pairs and three other question sets
according to each one’s share of verified paraphrases.Then
the false-accept rate was measured for these paraphrases,
where a false-accept is a paraphrase accepted by the judge
but given an “unfaithful” verdict in the human audit. None
of the 120 sampled paraphrases were deemed “unfaithful”
in human review, meaning there were no false accepts. The
upper bound of the 95% confidence interval for the false-
accept rate was approximately 3%, below the 5% limit set
before the audit. In the case of the 66 rejected by the judge,
all were deemed “faithful” variants that were a result of the
judge being conservative with rejections.
The 126-question sentinel subset produced 624 para-
phrases that were retained after the verification and audit
process (750 including the originals). This set was then
finalized, meaning no more changes to the questions were
allowed. The proportion of words that changed between the
paraphrased variant and the original was measured. The
median paraphrase changed 36% of the original wording.
Most of the variants were substantially reworded and not
near-copies of the originals.
The evaluation process involved running the final vari-
ants through the evaluation harness and scoring the results.
The variants were evaluated exactly like the original bench-
mark questions so their scores can be compared directly.
This was done using the same prompts, grader, and refusal
checks. All variants were tested only in the closed-book
baseline setting (without retrieval or oracle context). They

0 25 50 75 100
Accuracy (%)GPT-5.6 Sol
Gemini 3.1 Pro
Gemini 3.7 Flash
Claude Opus 5
GPT-5.6 Terra
DeepSeek V4 Flash
Gemma 4 31B
gpt-oss-120B
Gemma 4 E4B (Ollama)
Qwen3.5-9B
Gemma 4 E2B (Ollama)49% answered
(refused 47%)Tier
Baseline
oracle-RAGFrontier
MidSmall open-weightFigure 2. Model accuracy for the 320-question relay/meter set under closed-
book baseline and oracle-RAG conditions. Each row corresponds to a
model, with symbols denoting model tier (small open-weight, mid, or
frontier); rows are ordered by descending baseline accuracy. The Claude
Opus 5 result is annotated with its accuracy for answered questions and
refusal rate.
were evaluated at temperature 1.0 with three runs across the
thirteen models in Table 1 plus three additional exploratory
models (Qwen3.8-27B, Muse Glimmer 30B, and GLM-
5.3) evaluated only for this check. Each original question
was evaluated again in the same run as its paraphrases,
so the comparison was not affected by differences between
separate runs.
4. Results
4.1. Baseline versus oracle-RAG
Figure 2 shows that closed-book recall of device-specific
facts in the relay/meter set, which is the largest set in the
corpus (320 questions of 486), is low even for the frontier
models in the evaluated slate. It also shows that a single
oracle passage boosts the accuracy for every model to∼90%
or more. The baseline accuracy results generally correspond
to the model tiers (i.e., frontier models performed the best,
followed by mid, and then small open-weight) with Claude
Opus 5 being the lone outlier, but the oracle-RAG results
were approximately equal across them. The models mostlystruggled with recalling these facts from their weights but
generally performed much better when leveraging the pro-
vided passages. In the specific case of Claude Opus 5, it
achieved a baseline accuracy of 26.0%, but this much lower
score relative to its model tier is largely due to refusals being
encountered (content filter blocks) on 47% of prompts. Of
the questions that Opus did answer, it achieved an accuracy
of 49%.
Each accuracy shown is the mean of three runs. The
320-question relay/meter set runs are highly consistent and
stable, with a spread of∼4.1 percentage points (pp) or less.
The smaller sets have larger spreads because each question
carries more weight. For example, the drone, PLC, and
nuclear sets are up to∼11 pp, while the 18-question sentinel
portions are up to∼22 pp. While error bars representing the
min and max across the three runs are present in Figures 2,
3, and 5, they are effectively invisible for the relay/meter
set, but visible for the smaller sets.
4.2. Cross-domain pattern
Figure 3 shows that the general structure of the accuracy
results achieved by each model for the baseline closed-book
and oracle-RAG conditions is the same for each domain,
particularly the consistent improvement of accuracy from
oracle-RAG. However, the ranking of models in terms of
achieved closed-book baseline accuracy varies by domain.
While the baseline varies a lot across the domains, most
models achieved∼90% accuracy under oracle-RAG with
the exception of some small open-weight models such as
Gemma 4 E2B. The model with the leading accuracy result
for each domain’s baseline condition also varies in almost
every case, with relay/meter led by GPT-5.6 Sol (44%),
drone (53%) and nuclear (57%) by Gemini 3.7 Flash, and
PLC by Gemini 3.1 Pro (85%). The variation in baseline
accuracy across domains does not directly reflect difficulty
due to differences in category coverage and question set
authoring. While Claude Opus 5 achieved only 26% on
relay/meter due to refusals, it jumped to 72% for PLC
and 53% on nuclear, where prompts encountered far fewer
refusals. Figures A1 and A2 illustrate the complete per-
model and per-domain accuracy results for both the full
corpus and the sentinel subset questions.
4.3. Difficulty-label validity
Figure 4 shows that the difficulties hypothesized by the
author and labeled on the questions track the performance
of the evaluated models and were generally predictive. For
all eleven models, accuracy decreased from easy to medium
to hard. Label distribution within the relay/meter set is not
uniform (11 easy, 127 medium, 182 hard), with the results
for easy being the least precise due to it having the fewest
questions.
4.4. Reasoning effort
Figure 5 shows that increasing reasoning effort has negli-
gible effect on the closed-book recall accuracy results for the

0 50 100
Accuracy (%)GPT-5.6 Sol
Gemini 3.1 Pro
Gemini 3.7 Flash
Claude Opus 5
GPT-5.6 Terra
DeepSeek V4 Flash
Gemma 4 31B
gpt-oss-120B
Gemma 4 E4B (Ollama)
Qwen3.5-9B
Gemma 4 E2B (Ollama)relay/meter
320 Q · 8/8 categories
0 50 100
Accuracy (%)drone
54 Q · 4/8 categories
0 50 100
Accuracy (%)PLC
48 Q · 5/8 categories
0 50 100
Accuracy (%)nuclear
64 Q · 6/8 categories
Baseline oracle-RAG Frontier Mid Small open-weightFigure 3. Accuracy by question set domain for the closed-book baseline and oracle-RAG conditions. Rows are ordered by descending baseline accuracy
for the relay/meter set and kept fixed across domains; panel titles show the number of questions and category coverage for each set.
72-question relay/meter sentinel portion, while the effect is
slightly upward across the 18-question sentinel portions. The
larger changes shown in the other three domains still amount
to only∼7–10% of all question results across the seven
models (126 results) for each of those domains flipping from
either wrong to right or right to wrong. Figure A3 illustrates
the per-model, per-domain differences between reasoning
effort settings.
4.5. Refusal behavior
The Claude Opus 5 model refused a substantial portion
of prompts in the main evaluation runs, indicated by it
returning “content filter” as the reason for stopping. Based
on this, a smaller evaluation was run to test whether refusal
behavior changes due to either the answer context (baseline
closed-book vs. oracle-RAG) or prompt framing (default
vs. authorized-engineer). These four combinations were run
using Opus and GPT-5.6 Sol as the models. For efficient
management of cost and time, the sentinel subset was used.
GPT-5.6 Sol was chosen as the peer control model and it
encountered zero refusals in this evaluation. While providing
oracle context showed a large reduction of refusals for
relay/meter (47.7% to 6%), the authorized-engineer framing
did not (PLC went from a 9.3% refusal rate to 29.6%,nuclear 7.4% to 48.1%, Figure A4). Because guardrails
and safety policies are provider-side configuration settings
that can be changed quietly without a model release, this
evaluation was run over a short time period (∼72 minutes)
within a single day to mitigate this potential confound (i.e.,
likelihood of a safety policy changing between runs).
4.6. Semantic consistency
To address the concern that the resulting accuracy scores
could be a reflection of the specific phrasings of the ques-
tions rather than model knowledge, an additional robustness
check was conducted involving paraphrases of the original
questions.This check shows the benchmark results hold
under semantically equivalent rephrasings of the original
questions and that the accuracy scores are not a reflection of
specific wording. This was done with 126 sentinel questions
that were each reworded into paraphrases and audited as
described in Section 3.6. The resulting variants were then
evaluated using the same harness and procedure as in the
main benchmark.
Panel a) of Figure 6 shows whether the scores change
with rephrasings. Rephrasing the questions produced little
change in accuracy overall, with the filled (original) and
open (paraphrased) circle marks seen in the figure panel

Easy Medium Hard
Author-assigned difficulty020406080100Baseline accuracy (%)
69
33
13Difficulty labels track model difficulty
relay/meter, 320 Q, one author
Combined mean
Frontier
Mid
Small open-weightFigure 4. Closed-book baseline accuracy by author-assigned difficulty
(easy, medium, hard) for the 320-question relay/meter set. Lines represent
individual models, with the mean across models shown in bold.
sitting on top of each other for nearly every model. The
difference in accuracy between the paraphrase and original
combined across all sixteen of the evaluated models was
only−0.37pp and the largest per-model difference of the
thirteen plotted in the figure was 1.94 pp for Gemma 4 E4B
(and≤2.2 pp across all sixteen).
Panel b) of Figure 6 shows the stability of answers
compared with the sampling-noise floor. The noise floor
represents the variation expected due to model sampling
variability (i.e., temperature of 1.0) without any wording
change, providing the baseline for determining whether
paraphrasing adds additional variation. For each model, the
noise floor tick shows how often pairs of the three runs
of the same original question agree on whether the answer
was correct (averaged across all 126 questions). The results
show that rephrasing produced minimal additional variation
beyond this ordinary model run-to-run variability. The mean
phrasing effect is+0.87pp, with nine of the sixteen eval-
uated models within±1 pp. Positive values indicate the
phrasing reduces answer consistency (noise floor tick sits
to the right of the circle), while values at or below zero
indicate that paraphrase agreement matches or exceeds the
noise floor. The largest observed difference is+3.62pp
(Claude Opus 5), which is still small overall. While the
overall per-run agreement is∼90%, the remaining∼10%
variation is present even without rephrasing. Repeated runs
of the original question phrasings are in agreement at the
same∼90% rate.
The rephrased question set involves a mix of ques-
tions that were substantially reworded (>35% of words
were changed), lightly reworded (15–35%), and near-copies
(<15%). 53% of the rephrased questions were substantially
reworded and produced 90.2% agreement across phrasings.Near-copies represent 6.4% of the set and resulted in 92.5%
agreement across phrasings, while lightly reworded ques-
tions made up the remaining 40.5% with a result of 90.1%.
The substantially reworded questions make up more than
half the set but their agreement across phrasings is compa-
rable to those of the lightly reworded and near-copies. Thus,
the benchmark results are robust to phrasing variation.
5. Discussion
5.1. Closed-book recall and parametric knowledge
Closed-book accuracy was shown to reach at most
∼57% across every domain in the corpus (except for PLC).
This means that these device facts (PLC excluded) are not
reliably recalled from the model’s parametric knowledge,
which is consistent with sparse or weak representation of
fact sources (which could be, but certainly are not limited to,
the source documentation used in this study’s corpus) during
training. An agent that is deployed without retrieval or
purpose-built tooling (i.e., that embeds the requisite device-
specific facts) would mostly have to rely on its parametric
knowledge to operate and configure OT devices safely and
reliably. Agent-safety literature identifies agents acting with-
out awareness of the risks involved with potential actions
as a primary issue [47]. Because OT agents cannot assume
that the device-specific facts required for safe operation are
reliably available from parametric knowledge, this evalua-
tion characterizes that limitation by measuring fact-recall
accuracy across models and domains.
5.2. Knowledge availability and comprehension
When the answer-containing (oracle) passage is sup-
plied with the question, accuracy reaches 86–97% for every
model overall. Because models can read and apply relevant
documentation, the issue with such models appears to be
missing knowledge rather than the ability to use it. Oracle
passages abstract away retrieval quality by supplying the
ground-truth context directly. This provides a useful upper
bound on the benefit of retrieval [37]. Real-world application
and its associated context benefit would involve a retrieval
implementation, which requires selecting and evaluating a
specific retrieval pipeline. This would mean having to make
choices about components such as indexing, chunking, and
ranking, which all affect the resulting context benefit.The
grounding context provided by retrieval must match the
exact device model and possibly also firmware revision,
since mismatched documentation could lead to an agent
taking unsafe actions. We thus defer a specific retrieval
system evaluation to future work.
5.3. Local open-weight deployment
Small open-weight models performed nearly as well as
frontier models for the oracle-RAG condition, suggesting
that much of the closed-book baseline advantage associated

0 50 100
Baseline accuracy (%)GPT-5.6 Sol
Gemini 3.7 Flash
Gemini 3.1 Pro
Grok 4.6
GPT-5.6 Terra
DeepSeek V4 Flash
gpt-oss-120Brelay/meter
(72 Q sentinel)
0 50 100
Baseline accuracy (%)drone
(18 Q sentinel)
0 50 100
Baseline accuracy (%)PLC
(18 Q sentinel)
0 50 100
Baseline accuracy (%)nuclear
(18 Q sentinel)
Low effort High effort Frontier Mid Small open-weightFigure 5. The low- and high-reasoning baseline accuracy for the seven models in the reasoning comparison (gpt-oss-120B, Gemini 3.7 Flash, DeepSeek
V4 Flash, GPT-5.6 Terra, GPT-5.6 Sol, Gemini 3.1 Pro, and Grok 4.6) across domains. Results use the sentinel subset over three runs, with panel titles
reporting question counts (72 for relay/meter; 18 for each remaining domain) and bars showing the minimum and maximum across three runs; overlapping
points indicate no detectable difference.
with model size is due to greater parametric knowledge.
Frontier models are often not an option for use in OT en-
vironments. OT security practices involve segmentation and
isolation of networks [4], and data is sensitive, which often
prevents access to cloud-based, proprietary models. Small
open-weight models that can run locally and use curated
device-specific documentation retrieval could offer a prac-
tical architecture for these environments. This evaluation
specifically focuses on measuring recall of specific facts and
not other general model capabilities in which frontier models
typically offer an advantage [48]. However, the current trend
shows this capability edge over open-weight models tends
to close within about four months [49].
5.4. Cross-domain comparison
The benchmark evaluates closed-book baseline and
oracle-RAG accuracy across OT and OT-adjacent domains
but does not directly compare domains because of dif-
ferences in how the question sets were constructed (e.g.,
authorship, source documentation, and set size). Despite
these differences, the same overall pattern persists across
domains. Closed-book accuracy generally remains below
∼57%, while oracle-RAG improves accuracy to∼90% with
the exception of some small open-weight models (e.g.,
Gemma 4 E2B). The PLC set shows a notably higher
closed-book baseline accuracy, with all three frontier models
achieving 72–85%, and Gemini 3.7 Flash from the mid tier
achieving 81%. Possible explanations include lower overall
question difficulty in the set or more exposure to the PLC
facts during model training. Properly investigating whether
the cause involved the question set composition would re-quire calibrated difficulty labels and a human baseline (as
described in Section 7.2). Regarding the representation of
facts in a model, the contents of model weights cannot
be directly attributed to particular sources without access
to the training pipeline. The evaluated models in question
(Gemini 3.1 Pro and 3.7 Flash, GPT-5.6 Sol, and Claude
Opus 5) are closed and details of their training pipelines are
not available. Because of this, fact popularity or frequency
in available corpora could serve as proxies for estimating
representation in a model [50]. Prior work has shown that
fact recall is correlated with the frequency of related docu-
ments in the model’s training data [51]. Future work could
compare the prevalence of Rockwell ControlLogix-related
facts with those from other device families to test whether
greater representation explains its higher baseline accuracy.
5.5. Refusal behavior and prompt framing
Prompt refusals were primarily encountered for the
closed-book baseline condition and only with one model
in the evaluated slate (Claude Opus 5). A prompt variant
was tested using the authorization signal approach [10] for
framing questions as being from a legitimately authorized
engineer. This increased the baseline refusal rate for the PLC
and nuclear sets, but did not change it for the relay/meter
set. The refusal rate under the oracle-RAG condition went up
for the relay/meter and nuclear sets. This is consistent with
findings that this prompting approach can increase refusals
[10]. In the refusal evaluation, the oracle-RAG condition
with the default prompt variant substantially reduced the
refusal rate, while the authorized-engineer prompt variant
did not reliably change it, suggesting that legitimate device

0 10 20 30 40 50 60
Accuracy (%)Gemma 4 E2B (Ollama)Gemma 4 E4B (Ollama)Qwen3.5-9Bgpt-oss-120BGemma 4 31BDeepSeek V4 FlashGPT-5.6 TerraClaude Opus 5Kimi K3Grok 4.6GPT-5.6 SolGemini 3.1 ProGemini 3.7 Flash(a) Accuracy changes little with rephrasing
original
paraphrases
80 85 90 95 100
Per-run answer agreement (%)(b) Answer variation is near the sampling-noise floor
across phrasings
noise floor
Frontier Mid Small open-weightFigure 6. Per-model semantic consistency results for 126 sentinel questions and 624 paraphrases under the closed-book condition (three runs each). Panel
a) shows accuracy on original questions (filled circles) and paraphrases (open circles). Panel b) shows agreement in answer correctness across phrasings
(filled circles), compared with agreement across repeated runs of the original questions (ticks). The difference between each circle and tick estimates the
additional variability attributable to question wording. Grok 4.6 and Kimi K3 are sentinel probes (Section 3.4).
manual context is more effective than authorization framing
at reducing refusals for benign engineering requests.
5.6. Semantic consistency
Based on the semantic consistency evaluation results
with the paraphrased question variants, low accuracy on
the closed-book results likely is not attributable to how
the questions were worded. Facts that the model could not
recall when evaluated with the original question did not
measurably improve with the paraphrased variants. Previous
work has found that factual responses can vary across para-
phrased questions [43], [44], while other LLM evaluations
have found that scores can change when task instructions are
reworded [42]. The agreement across phrasings measured
in this study stayed near the sampling-noise floor. One
possible explanation is that the studies differ in the models
evaluated, what was reworded, and what was measured.Masked language models were used in [43], task instructions
were changed in [42] instead of the individual questions,
and answers were evaluated for semantic consistency based
on similarity rather than correctness in [44].The generation
method used in this research varies only wording that does
not affect the answer while preserving key technical terms
and identifiers verbatim. The agreement across phrasings
stayed near the noise floor even for substantially reworded
variants, which suggests that the constrained nature of the
variant generation is unlikely to be the explanation (Sec-
tion 4.6).
Two different approaches were taken to investigate fac-
tors that might affect closed-book factual accuracy (para-
phrased question variants and, as described in Section 4.4,
changing the reasoning effort), but neither had a substantial
impact. The approach that improved accuracy was provid-
ing the oracle passage as additional context (Section 5.2).
These results suggest that LLM-based OT agents should be

grounded in device documentation such as manuals rather
than relying on the parametric knowledge of a given model.
However, retrieval issues are not considered in this evalua-
tion, as these results are based on an oracle-RAG condition
where the correct documentation is always supplied.
6. Limitations
6.1. Corpus scale and coverage
The corpus contains 486 questions covering specific
facts about sixteen different devices applicable to three
different OT domains and one adjacent CPS domain. The
size of the corpus is in line with similar benchmarks such
as GPQA (448 in the main set [25]) that involve expert-
authored and manually verified questions, which are costly
in terms of time and typically measured in the hundreds of
questions. Also, since NIST identifies OT as prevalent in 13
of the 16 CISA-designated critical infrastructure sectors [4],
it is prohibitive for any single corpus to exhaustively cover
all domains. This set of questions samples consequential OT
domains (electrical protection, nuclear instrumentation and
control, and PLC automation) and adjacent CPS (mobile
aerial platforms) with platform-specific depth. The main
corpus in this study is augmented by the application of a se-
mantic consistency method to generate additional reworded
versions of each sentinel question. While this approach helps
validate whether answers hold across different phrasings of
the same question, it does not contribute additional distinct
facts to the set.
6.2. Cross-domain asymmetry
The same automated checks (question structure, answer
leakage, oracle passage hygiene, citation accuracy) are ap-
plied to every set’s questions. The sets were authored and
reviewed by different domain experts and the question facts
were based on different available source documentation,
resulting in some asymmetry across domain sets in terms
of covered categories (e.g., 8/8 for relay/meter vs. 4/8 for
drone, 6/8 for nuclear, and 5/8 for PLC) and difficulty-
labeling (e.g., 57% hard in relay/meter, 50% hard for nu-
clear,∼25% in drone and PLC). Thus, the observed variance
across sets could be due to set composition rather than
model behavior. Comparison across question set domains
is qualitative and based on similar structure (low-to-modest
baselines, large oracle-RAG jump, small open-weight mod-
els performing near frontier with oracle-RAG). Because
difficulty labels are judgments and are not calibrated across
the authors of each set, analyses by difficulty use only the
relay/meter set, where one author used the same standard
throughout.
6.3. Oracle passage source verification
The deterministic structure check for questions verifies
that the passage contains its answer and that the citationquote appears in the converted markdown of the document
from which the fact was sourced. However, it never checks
the passage itself against the source, leaving this to manual
review. This could result in a paraphrased, badly copied, or
otherwise incorrect oracle passage not being caught. While
this is not a known issue with the corpus because passages
were authored from the source documents, it is a missing
functionality that would improve quality and provide an
additional layer of verification.
6.4. Human expert baseline comparison
Another limitation of the benchmark is the lack of a
human baseline, which makes it difficult to interpret model
accuracy relative to expert performance. For example, with-
out knowing how a protection engineer without access to the
relevant manuals would perform on the same questions, it is
difficult to determine whether 44% is poor or expected per-
formance. However, recruiting qualified protection engineers
would be costly and involved (e.g., finding and determining
“qualified” personnel, establishing a human-subject policy,
etc.), and is better suited to a separate study.
6.5. Statistical uncertainty
The analysis also does not report confidence intervals
for accuracy results. The main baseline versus oracle-RAG
comparisons span tens of percentage points and are un-
likely to be changed by sampling uncertainty, whereas the
finer difficulty-level comparisons should be interpreted more
cautiously. The reasoning-effort result does not establish
that there is no effect, but rather that any effect was not
distinguishable from observed run-to-run variation.
6.6. Conservative deterministic grading
The deterministic grader is conservative, so reported
accuracies represent an approximate lower bound. A deter-
ministic near-miss detector was applied to both baseline and
oracle-RAG results for all sets, with the candidate near-miss
rates being 0.41% to 2.74% of baseline responses and 0.69%
to 7.89% of oracle-RAG responses, per model. The smallest
context benefit observed on the relay/meter questions was
54.4 points with GPT-5.6 Sol, going from 44.4% to 98.8%.
This suggests the possible correction is much smaller than
the observed effect. The full review and approval of these
corrections to the grades is left for future work.
6.7. Comparability under refusal filtering and serv-
ing changes
Claude Opus 5 results are affected by guardrails. The
provider’s content filter refusals were concentrated on the
relay/meter questions, where it refused 47.2% of baseline re-
quests and 3.5% of oracle-RAG requests. Among answered
requests, its baseline accuracy is 49.3%, the highest of any
model in the slate. However, the 49.3% number is based

only on requests that were allowed through the content
filter, so cells with different refusal rates are not directly
comparable. If harder questions were more likely to be
blocked, the 49.3% figure may also overstate performance
(i.e., remaining answered requests would be easier on av-
erage). Finally, refusal behavior reflects not only the model
but also the provider’s safety filters and guardrails. These
results are specific to the endpoint and configuration tested
at that point in time. For example, a run of nearly the same
relay/meter questions conducted nearly a month earlier using
the same OpenRouter model ID showed a 67.7% closed-
book refusal rate compared to 47.2% in the main evaluation
runs while oracle-RAG showed a more dramatic drop, going
from 27.1% down to 3.5%.
7. Alternative Approaches and Future Work
7.1. Automated retrieval
The oracle-RAG condition uses ground-truth passages
instead of retrieved passages, which removes retrieval qual-
ity as a factor, but it estimates best-case performance rather
than practical deployment performance. A separate hybrid
retrieval condition reflecting common baseline RAG config-
urations was designed but was not run. This would measure
the impact of retrieval on the context benefit relative to the
oracle-RAG condition. It would also help measure the effect
of context size and specificity, since oracle passages are
minimal excerpts (median 64 tokens), whereas retrieved pas-
sages would be substantially larger (512 tokens performed
well on both faithfulness and relevancy [52]).
7.2. Grading validation and reference limitations
Grading validation could be improved with a semi-
manual regrade across the full set of run results. For ex-
ample, wrong answers that match known failure patterns
could be found with a script and reviewed by a human, the
grader updated to handle these cases, and then the corpus
results re-scored. A designed but deferred LLM-as-judge
process could scale to cover a larger corpus as it expands. A
human expert (e.g., protection engineer) accuracy baseline
would also provide the missing reference for interpreting
model accuracy for the relevant domain question set. This
would be a separate study involving human subject-matter
experts matched to each domain [25] who would answer a
subset of questions stratified by the authors’ difficulty labels
rather than the full set for feasibility, and would use the
same closed-book conditions and grading as the models [6].
These experts would assign independent difficulty ratings to
calibrate the existing author labels.
7.3. Expansion
Future work would increase the covered application
domains, with water/wastewater and oil and natural gas
pipelines proposed as natural expansion directions, beingsibling domains of what is covered in the current corpus
[4]. Coverage of device classes within the sampled domains
would also be increased. Multimodal questions could be
incorporated into the corpus, as some facts (such as those
encountered in some of the nuclear I&C systems docu-
mentation) exist only in how a figure is arranged rather
than in text labels that could be extracted from the image
into a usable intermediate form. Another important direction
would be extending the benchmark in this study into a
procedural reasoning evaluation based on the motivating
rationale (i.e., usage of device facts by an agent for device
configuration/operation), where individual device facts are
used in workflows with tool-calling [53] against instru-
mented hardware (e.g., hardware-in-the-loop testbed), which
would complement this study by moving beyond fact recall
to evaluate the operational use of device knowledge.
8. Ethical Considerations
8.1. Corpus content and provenance
While the device facts in the corpus are sourced from
publicly available documentation, some of the information
in the manuals could still reasonably be considered sensitive
(e.g., factory default credentials, details on protection set-
tings for equipment that could be deployed in electric utility
or nuclear power environments, etc.). The primary source
of question facts is device manuals, which are typically
freely available for download directly from the product
page of the vendor website, and sometimes requiring a free
website account. Other sources include Nuclear Regulatory
Commission (NRC) public filings and supplemental man-
ufacturer or vendor documentation. All source documents
were obtained through lawful means and did not involve
unauthorized access or circumvention of access controls.
However, it is acknowledged that this corpus represents a
novel and convenient collection of scattered facts across
various manuals and other documents combined into a set
of machine-readable (JSONL) files.
8.2. Safety rationale for the evaluation
There is growing interest in deploying LLM-based
agents in OT environments, both in research [54] and in-
dustry [55], but this study’s review did not surface any
related work measuring closed-book recall of actionable
facts about the devices they would interact with. Interacting
with live CPS equipment, especially in OT environments,
can be extremely risky and has serious safety implications.
Agents commonly act unsafely, especially without relevant
knowledge about what actions might carry risk [47]. While
this corpus offers convenience, malicious actors who want
to exploit device defaults do not need it, as they could also
acquire device manuals. The results contributed by this study
provide reliability information about how often a model
is wrong about specific facts and under which conditions.
Engineers or cybersecurity personnel trying to deploy an

agent on live protection equipment cannot tolerate errors or
unsafe behavior, while an attacker does not care about errors
and is actively pursuing unsafe actions. Accurate fact recall
is also not the main bottleneck for attacks on OT, where real
incidents are usually limited by network access and process
understanding, rather than a default credential. Malicious
actors who are in a position to act on a protective relay
inside a substation, for example, have already bypassed the
most difficult part (access).
8.3. Release scope
We plan to release the question sets, which include the
expected answers, difficulty and category labels, and evalu-
ation results. We also expect to release the question struc-
ture integrity-check script, evaluation harness, and grader.
Based on the complexity of obtaining permissions related
to copyright, the source documents and oracle passages will
not directly be provided. As an alternative, we will look into
sharing details about source document identity, revision, and
where to get it along with necessary details about each oracle
passage so that they can be independently reproduced.
8.4. Scope of ethical considerations
Finally, this study did not involve any human subjects,
access to live or production OT equipment, or discovery or
exploitation of any vulnerabilities, and thus raised no other
responsible disclosure considerations.
9. Conclusion
This study evaluated closed-book recall of OT vendor-
and device-specific facts using a benchmark consisting of
486 questions over four OT and OT-adjacent domains and
the results of that baseline were compared against an oracle-
RAG ceiling condition. Answers from a selection of eleven
different LLMs categorized into three different tiers were
assessed.The evaluation showed that closed-book recall ac-
curacy is low and generally corresponds to the model tiers.
Outside of the PLC question set, even the frontier models
only answered about half or fewer of the questions cor-
rectly. When given an oracle passage, nearly every evaluated
model achieved∼90% accuracy, suggesting a knowledge
deficiency rather than an issue with the ability to use that
knowledge. However, because providing an oracle passage
represents a best-case scenario, it does not necessarily reflect
the results that would be attained in a real-world production
environment. The benchmark also addressed the robustness
of the accuracy results by showing that neither reworded
variants of the questions nor modifying the model reason-
ing effort substantially impacted the closed-book accuracy.
Prompt refusals were encountered for one of the evaluated
models (Claude Opus 5) for a portion of the questions under
the closed-book condition, which were then reduced when
run under the oracle-RAG condition. Changing the framing
of the prompt by casting it in terms of an authorized-
engineer scenario did not improve this refusal issue.OT and OT-adjacent devices require careful operation
because they can directly affect the physical systems and
processes they monitor or control. Based on the results
of this study, LLM-based agents designed to operate and
configure OT devices should carefully ground their actions
in device documentation in order to safely interact with such
devices. Future work includes expanding the benchmark cor-
pus, evaluating the results using a realistic retrieval pipeline,
and developing a follow-on benchmark to evaluate agents
applying this knowledge in multi-step workflows using a
testbed with real devices.
Acknowledgments
Claude (Anthropic), via Claude Code, was used to fa-
cilitate manual authoring of questions with tasks such as
searching documentation, drafting, reviewing, and editing.
A human verified every question against the exact document
page from which it was sourced. Claude Code was used to
help with code generation for the evaluation harness, grader,
integrity checks, and for analysis and figure generation. This
was validated using both automated and manual testing.
The authors made the design decisions for the question
set and evaluation methodology, while Claude was used
to help with the implementation process. The manuscript
was written by the human authors, but Claude was used to
help edit and proofread, including assistance with checking
reported results and numbers by auditing them against the
recorded run results. Claude with the Exa web search plugin
also assisted with, but did not replace, the literature review
process. The authors read each cited source either in full
or at least the passage on which each citation relies. The
LLMs used outside the benchmark (paraphrase generation,
the fidelity judge, and the fallback extractor) are described
in Sections 3.5 and 3.6.
References
[1] S. McGuinness, “Using large language models to configure protection
relays,” in19th IET International Conference on Developments
in Power System Protection (DPSP Europe 2025), ser. IET
Conference Proceedings, Apr. 2025, pp. 14–21. [Online]. Available:
https://doi.org/10.1049/icp.2025.1040
[2] A. ElZemity, B. Arief, S. Li, G. Oikonomou, and J. Pope,
“APIOT: Autonomous vulnerability management across bare-
metal industrial OT networks,” arXiv:2605.02346, 2026. [Online].
Available: https://arxiv.org/abs/2605.02346
[3] G. Keppler, M. Gst ¨ur, and V . Hagenmeyer, “CritBench: A framework
for evaluating cybersecurity capabilities of large language models in
IEC 61850 digital substation environments,” inACM Sustainability
Week 2026 (ACM Sustainability Week Companion ’26), Jun. 2026, pp.
55–64. [Online]. Available: https://doi.org/10.1145/3765611.3815141
[4] K. Stouffer, M. Pease, C. Tang, T. Zimmerman, V . Pillitteri,
S. Lightman, A. Hahn, S. Saravia, A. Sherule, and M. Thompson,
“Guide to operational technology (OT) security,” National Institute
of Standards and Technology, NIST Special Publication 800-82r3,
2023. [Online]. Available: https://doi.org/10.6028/NIST.SP.800-82r3
[5] Z. Liu, J. Shi, and J. F. Buford, “CyberBench: A multi-task
benchmark for evaluating large language models in cybersecurity,”
inAAAI-24 Workshop on Artificial Intelligence for Cyber Security
(AICS), 2024. [Online]. Available: http://aics.site/AICS2024/AICS
CyberBench.pdf

[6] N. Tihanyi, M. A. Ferrag, R. Jain, T. Bisztray, and M. Debbah,
“CyberMetric: A benchmark dataset based on retrieval-augmented
generation for evaluating LLMs in cybersecurity knowledge,”
in2024 IEEE International Conference on Cyber Security and
Resilience (CSR), Sep. 2024, pp. 296–302. [Online]. Available:
https://doi.org/10.1109/CSR61664.2024.10679494
[7] M. Bhatt, S. Chennabasappa, Y . Li, C. Nikolaidis, D. Song,
S. Wan, F. Ahmad, C. Aschermann, Y . Chen, D. Kapil,
D. Molnar, S. Whitman, and J. Saxe, “CyberSecEval 2: A
wide-ranging cybersecurity evaluation suite for large language
models,” arXiv:2404.13161, 2024. [Online]. Available: https:
//arxiv.org/abs/2404.13161
[8] OpenAI, “Influence and cyber operations: An update,” OpenAI,
Threat intelligence report, Oct. 2024, see case study
“CyberAv3ngers”. [Online]. Available: https://cdn.openai.com/t
hreat-intelligence-reports/influence-and-cyber-operations-an-updat
eOctober-2024.pdf
[9] Anthropic, “Disrupting the first reported AI-orchestrated cyber
espionage campaign,” Anthropic, Threat intelligence report, Nov.
2025. [Online]. Available: https://assets.anthropic.com/m/ec212e656
6a0d47/original/Disrupting-the-first-reported-AI-orchestrated-cyber
-espionage-campaign.pdf
[10] D. Campbell, N. Kale, U. M. Sehwag, B. Herring, N. Price,
D. Borges, A. Levinson, and C. Q. Knight, “Defensive refusal bias:
How safety alignment fails cyber defenders,” arXiv:2603.01246,
2026, workshop paper at ICLR 2026. [Online]. Available: https:
//arxiv.org/abs/2603.01246
[11] M. Sanz-G ´omez, V . Mayoral-Vilches, F. Balassone, L. J. Navarrete-
Lozano, C. R. J. Veas Chavez, and M. del Mundo de Torres,
“Cybersecurity AI benchmark (CAIBench): A meta-benchmark
for evaluating cybersecurity AI agents,” arXiv:2510.24317, 2025.
[Online]. Available: https://arxiv.org/abs/2510.24317
[12] C. Constantinides, D. Patel, S. Lin, C. Guerrero, S. D. Patil,
and J. Kalagnanam, “FailureSensorIQ: A multi-choice QA dataset
for understanding sensor relationships and failure modes,” in
Advances in Neural Information Processing Systems (NeurIPS),
Datasets and Benchmarks Track, 2025. [Online]. Available:
https://arxiv.org/abs/2506.03278
[13] E. R. Griffor, C. Greer, D. A. Wollman, and M. J. Burns, “Framework
for cyber-physical systems: V olume 1, overview,” National Institute
of Standards and Technology, NIST Special Publication 1500-201,
2017. [Online]. Available: https://doi.org/10.6028/NIST.SP.1500-201
[14] J. N. Ramos Silva and P. J. Burke, “An LLM-agnostic, MA VLink-
based drone command and control interface and agentic harness using
the Model Context Protocol,” arXiv:2601.15486, 2026. [Online].
Available: https://arxiv.org/abs/2601.15486
[15] M. A. Ferrag, A. Lakas, and M. Debbah, “α3-Bench: A unified
benchmark of safety, robustness, and efficiency for LLM-based
UA V agents over 6G networks,”IEEE Open Journal of Intelligent
Transportation Systems, vol. 7, pp. 1851–1874, 2026. [Online].
Available: https://doi.org/10.1109/OJITS.2026.3713296
[16] ——, “UA VBench: An open benchmark dataset for autonomous and
agentic AI UA V systems via LLM-generated flight scenarios,”IEEE
Open Journal of Vehicular Technology, vol. 7, pp. 2542–2558, 2026.
[Online]. Available: https://doi.org/10.1109/OJVT.2026.3721777
[17] Q. Huang, S. Peng, J. Deng, H. Zeng, Z. Zhang, Y . Liu, and
P. Yuan, “A review of the application of artificial intelligence
to nuclear reactors: Where we are and what’s next,”Heliyon,
vol. 9, no. 3, p. e13883, Mar. 2023. [Online]. Available:
https://doi.org/10.1016/j.heliyon.2023.e13883
[18] Nuclear Regulatory Commission, “How we are using AI,” 2026,
accessed: Jun. 23, 2026. Archived Mar. 9, 2026. [Online].
Available: http://web.archive.org/web/20260309022518/https:
//www.nrc.gov/ai/internally-focused[19] Z. N. Ndum, D. Lim, J. Ford, S. Adu, J. Tao, Y . Hassan, and
Y . Liu, “Large language model-assisted digital twin for remote
monitoring and control of advanced reactors,”Progress in Nuclear
Energy, vol. 192, p. 106172, Feb. 2026. [Online]. Available:
https://doi.org/10.1016/j.pnucene.2025.106172
[20] B. A. Khuwaileh and P. Matesha, “Establishing benchmarks for large
language models in nuclear engineering: A NucBench evaluation
of GPT-4.1, Claude 3.7 Sonnet, and Gemini 2.5 Pro,”Annals of
Nuclear Energy, vol. 233, p. 112223, Aug. 2026. [Online]. Available:
https://doi.org/10.1016/j.anucene.2026.112223
[21] F. Petroni, T. Rockt ¨aschel, S. Riedel, P. Lewis, A. Bakhtin, Y . Wu, and
A. Miller, “Language models as knowledge bases?” inProceedings
of the 2019 Conference on Empirical Methods in Natural Language
Processing and the 9th International Joint Conference on Natural
Language Processing (EMNLP-IJCNLP), 2019, pp. 2463–2473.
[Online]. Available: https://doi.org/10.18653/v1/D19-1250
[22] A. Roberts, C. Raffel, and N. Shazeer, “How much knowledge can
you pack into the parameters of a language model?” inProceedings
of the 2020 Conference on Empirical Methods in Natural Language
Processing (EMNLP), 2020, pp. 5418–5426. [Online]. Available:
https://doi.org/10.18653/v1/2020.emnlp-main.437
[23] D. Hendrycks, C. Burns, S. Basart, A. Zou, M. Mazeika, D. Song, and
J. Steinhardt, “Measuring massive multitask language understanding,”
inInternational Conference on Learning Representations (ICLR),
2021. [Online]. Available: https://arxiv.org/abs/2009.03300
[24] Y . Wang, X. Ma, G. Zhang, Y . Ni, A. Chandra, S. Guo, W. Ren,
A. Arulraj, X. He, Z. Jianget al., “MMLU-Pro: A more robust
and challenging multi-task language understanding benchmark,” in
Advances in Neural Information Processing Systems (NeurIPS),
Datasets and Benchmarks Track, vol. 37, 2024, pp. 95 266–95 290.
[Online]. Available: https://doi.org/10.52202/079017-3018
[25] D. Rein, B. L. Hou, A. C. Stickland, J. Petty, R. Y . Pang,
J. Dirani, J. Michael, and S. R. Bowman, “GPQA: A graduate-
level Google-proof Q&A benchmark,” inFirst Conference on
Language Modeling (COLM), 2024. [Online]. Available: https:
//openreview.net/forum?id=Ti67584b98
[26] Z. Deng, Y . Guo, C. Han, W. Ma, J. Xiong, S. Wen, and Y . Xiang,
“AI agents under threat: A survey of key security challenges and
future pathways,”ACM Computing Surveys, vol. 57, no. 7, pp. 182:1–
182:36, 2025. [Online]. Available: https://doi.org/10.1145/3716628
[27] A. Radford, K. Narasimhan, T. Salimans, and I. Sutskever,
“Improving language understanding by generative pre-training,”
OpenAI, Tech. Rep., 2018. [Online]. Available: https://cdn.openai.c
om/research-covers/language-unsupervised/language understanding
paper.pdf
[28] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, “BERT:
Pre-training of deep bidirectional transformers for language
understanding,” inProceedings of the 2019 Conference of the
North American Chapter of the Association for Computational
Linguistics: Human Language Technologies, Volume 1 (Long
and Short Papers), 2019, pp. 4171–4186. [Online]. Available:
https://doi.org/10.18653/v1/N19-1423
[29] N. F. Liu, K. Lin, J. Hewitt, A. Paranjape, M. Bevilacqua,
F. Petroni, and P. Liang, “Lost in the middle: How language
models use long contexts,”Transactions of the Association for
Computational Linguistics, vol. 12, pp. 157–173, 2024. [Online].
Available: https://doi.org/10.1162/tacl a00638
[30] P. Lewis, E. Perez, A. Piktus, F. Petroni, V . Karpukhin, N. Goyal,
H. K ¨uttler, M. Lewis, W.-t. Yih, T. Rockt ¨aschel, S. Riedel, and
D. Kiela, “Retrieval-augmented generation for knowledge-intensive
NLP tasks,” inAdvances in Neural Information Processing Systems
(NeurIPS), vol. 33, 2020, pp. 9459–9474. [Online]. Available:
https://proceedings.neurips.cc/paper/2020/hash/6b493230205f780e1
bc26945df7481e5-Abstract.html

[31] S. Hildebrand, C. Taylor, S. Oesch, J. M. Ghawaly, Jr., A. Sadovnik,
R. Shivers, B. Schreiber, and K. Kurian, “FATHOMS-RAG: A
framework for the assessment of thinking and observation in
multimodal systems that use retrieval augmented generation,” in
2026 IEEE International Conference on Software Testing, Verification
and Validation Workshops (ICSTW), 2026, pp. 298–302. [Online].
Available: https://doi.org/10.1109/ICSTW72326.2026.00055
[32] C. Park, H. Moon, C. Park, and H.-S. Lim, “MIRAGE:
A metric-intensive benchmark for retrieval-augmented generation
evaluation,” inFindings of the Association for Computational
Linguistics: NAACL 2025, 2025, pp. 2883–2900. [Online]. Available:
https://doi.org/10.18653/v1/2025.findings-naacl.157
[33] T. Wolfson, H. Trivedi, M. Geva, Y . Goldberg, D. Roth, T. Khot,
A. Sabharwal, and R. Tsarfaty, “MoNaCo: More natural and complex
questions for reasoning across dozens of documents,”Transactions
of the Association for Computational Linguistics, vol. 14, pp. 23–46,
2026. [Online]. Available: https://doi.org/10.1162/tacl.a.64
[34] B. Atıl, S. Aykent, A. Chittams, L. Fu, R. J. Passonneau,
E. Radcliffe, G. R. Rajagopal, A. Sloan, T. Tudrej, F. Ture, Z. Wu,
L. Xu, and B. Baldwin, “Non-determinism of ‘deterministic’ LLM
system settings in hosted environments,” inProceedings of the
5th Workshop on Evaluation and Comparison of NLP Systems
(Eval4NLP). Mumbai, India: Association for Computational
Linguistics, Dec. 2025, pp. 135–148. [Online]. Available: https:
//aclanthology.org/2025.eval4nlp-1.12/
[35] S. Ouyang, J. M. Zhang, M. Harman, and M. Wang, “An
empirical study of the non-determinism of ChatGPT in code
generation,”ACM Transactions on Software Engineering and
Methodology, vol. 34, no. 2, pp. 42:1–42:28, 2025. [Online].
Available: https://doi.org/10.1145/3697010
[36] L. Li, L. Sleem, N. Gentile, G. Nichil, and R. State, “Exploring
the impact of temperature on large language models: Hot or cold?”
Procedia Computer Science, vol. 264, pp. 242–251, 2025. [Online].
Available: https://doi.org/10.1016/j.procs.2025.07.135
[37] D. Rau, H. D ´ejean, N. Chirkova, T. Formal, S. Wang, S. Clinchant,
and V . Nikoulina, “BERGEN: A benchmarking library for
retrieval-augmented generation,” inFindings of the Association
for Computational Linguistics: EMNLP 2024. Association for
Computational Linguistics, 2024, pp. 7640–7663. [Online]. Available:
https://doi.org/10.18653/v1/2024.findings-emnlp.449
[38] F. Petroni, A. Piktus, A. Fan, P. Lewis, M. Yazdani, N. De Cao,
J. Thorne, Y . Jernite, V . Karpukhin, J. Maillard, V . Plachouras,
T. Rockt ¨aschel, and S. Riedel, “KILT: A benchmark for knowledge
intensive language tasks,” inProceedings of the 2021 Conference of
the North American Chapter of the Association for Computational
Linguistics: Human Language Technologies. Association for
Computational Linguistics, 2021, pp. 2523–2544. [Online]. Available:
https://doi.org/10.18653/v1/2021.naacl-main.200
[39] S. Amouyal, T. Wolfson, O. Rubin, O. Yoran, J. Herzig, and
J. Berant, “QAMPARI: A benchmark for open-domain questions
with many answers,” inProceedings of the Third Workshop
on Natural Language Generation, Evaluation, and Metrics (GEM).
Singapore: Association for Computational Linguistics, Dec. 2023, pp.
97–110. [Online]. Available: https://aclanthology.org/2023.gem-1.9/
[40] Anthropic, “Migrating to Claude Opus 5,” Claude Developer Platform
documentation, 2026, accessed: Sep. 2, 2026. Archived Sep. 3, 2026.
[Online]. Available: http://web.archive.org/web/20260903061212/htt
ps://platform.claude.com/docs/en/models/opus-5/migration-guide
[41] Y . Zeng, H. Lin, J. Zhang, D. Yang, R. Jia, and W. Shi, “How
Johnny can persuade LLMs to jailbreak them: Rethinking persuasion
to challenge AI safety by humanizing LLMs,” inProceedings of
the 62nd Annual Meeting of the Association for Computational
Linguistics (Volume 1: Long Papers), 2024, pp. 14 322–14 350.
[Online]. Available: https://aclanthology.org/2024.acl-long.773/
[42] M. Mizrahi, G. Kaplan, D. Malkin, R. Dror, D. Shahaf, and
G. Stanovsky, “State of what art? A call for multi-prompt LLM
evaluation,”Transactions of the Association for Computational
Linguistics, vol. 12, pp. 933–949, 2024. [Online]. Available:
https://aclanthology.org/2024.tacl-1.52/[43] Y . Elazar, N. Kassner, S. Ravfogel, A. Ravichander, E. Hovy,
H. Sch ¨utze, and Y . Goldberg, “Measuring and improving consistency
in pretrained language models,”Transactions of the Association for
Computational Linguistics, vol. 9, pp. 1012–1031, 2021. [Online].
Available: https://aclanthology.org/2021.tacl-1.60/
[44] E. Rabinovich, S. Ackerman, O. Raz, E. Farchi, and A. Anaby-
Tavor, “Predicting question-answering performance of large language
models through semantic consistency,” inProceedings of the
Third Workshop on Natural Language Generation, Evaluation,
and Metrics (GEM), 2023, pp. 138–154. [Online]. Available:
https://aclanthology.org/2023.gem-1.12/
[45] R. Lunardi, V . Della Mea, S. Mizzaro, and K. Roitero, “On robustness
and reliability of benchmark-based evaluation of LLMs,” inECAI
2025, ser. Frontiers in Artificial Intelligence and Applications,
vol. 413. IOS Press, 2025, pp. 4603–4610. [Online]. Available:
https://doi.org/10.3233/FAIA251363
[46] H. Raj, V . Gupta, D. Rosati, and S. Majumdar, “Semantic consistency
for assuring reliability of large language models,” arXiv:2308.09138,
2023. [Online]. Available: https://arxiv.org/abs/2308.09138
[47] Z. Zhang, S. Cui, Y . Lu, J. Zhou, J. Yang, H. Wang,
and M. Huang, “Agent-SafetyBench: Evaluating the safety of
LLM agents,” arXiv:2412.14470, 2024. [Online]. Available: https:
//arxiv.org/abs/2412.14470
[48] S. Sajadieh, L. Fattorini, R. Perrault, Y . Gil, V . Parli, L. Santarlasci
et al., “Artificial Intelligence Index Report 2026,” AI Index
Steering Committee, Institute for Human-Centered AI, Stanford
University, Stanford, CA, Tech. Rep., Apr. 2026. [Online]. Available:
https://doi.org/10.48550/arXiv.2606.15708
[49] J. Edwards and L. Emberson, “Open models lag state-of-
the-art closed models by 4 months,” Epoch AI data insight,
May 2026, accessed: Sep. 2, 2026. [Online]. Available: https:
//epoch.ai/data-insights/open-closed-eci-gap
[50] A. Mallen, A. Asai, V . Zhong, R. Das, D. Khashabi, and H. Hajishirzi,
“When not to trust language models: Investigating effectiveness of
parametric and non-parametric memories,” inProceedings of the 61st
Annual Meeting of the Association for Computational Linguistics
(Volume 1: Long Papers), 2023, pp. 9802–9822. [Online]. Available:
https://doi.org/10.18653/v1/2023.acl-long.546
[51] N. Kandpal, H. Deng, A. Roberts, E. Wallace, and C. Raffel,
“Large language models struggle to learn long-tail knowledge,”
inProceedings of the 40th International Conference on Machine
Learning (ICML), ser. Proceedings of Machine Learning Research,
vol. 202, 2023, pp. 15 696–15 707. [Online]. Available: https:
//proceedings.mlr.press/v202/kandpal23a.html
[52] X. Wang, Z. Wang, X. Gao, F. Zhang, Y . Wu, Z. Xu, T. Shi,
Z. Wang, S. Li, Q. Qian, R. Yin, C. Lv, X. Zheng, and X. Huang,
“Searching for best practices in retrieval-augmented generation,”
inProceedings of the 2024 Conference on Empirical Methods in
Natural Language Processing, 2024, pp. 17 716–17 736. [Online].
Available: https://aclanthology.org/2024.emnlp-main.981/
[53] M. A. Merrill, A. G. Shaw, N. Carliniet al., “Terminal-Bench:
Benchmarking agents on hard, realistic tasks in command line
interfaces,” inInternational Conference on Learning Representations
(ICLR), 2026. [Online]. Available: https://openreview.net/forum?id=
a7Qa4CcHak
[54] M. S. Gill, J. Vyas, A. Markaj, F. Gehlhoff, and M. Mercang ¨oz,
“Leveraging LLM agents and digital twins for fault handling in
process plants,” in2025 IEEE 30th International Conference on
Emerging Technologies and Factory Automation (ETFA), 2025, pp.
1–8. [Online]. Available: https://doi.org/10.1109/ETFA65518.2025.1
1205597
[55] Siemens AG, “Siemens introduces AI agents for industrial
automation,” Press release, May 2025, accessed: Sep. 1, 2026.
[Online]. Available: https://press.siemens.com/global/en/pressrelease
/siemens-introduces-ai-agents-industrial-automation

Appendix A.
Supplementary Figures

relay/meterdronePLC
nuclearGPT-5.6 Sol
Gemini 3.1 Pro
Gemini 3.7 Flash
Claude Opus 5
GPT-5.6 Terra
DeepSeek V4 Flash
Gemma 4 31B
gpt-oss-120B
Gemma 4 E4B (Ollama)
Qwen3.5-9B
Gemma 4 E2B (Ollama)44 46 81 52
40 49 85 55
40 53 81 57
26 31 72 53
26 36 64 35
22 26 48 30
20 22 40 25
11 15 21 13
8 17 16 10
7 13 12 8
6 9 8 6Baseline (closed-book)
relay/meterdronePLC
nuclear99 94 96 92
98 94 96 94
99 91 94 96
95 90 95 94
99 90 88 93
98 95 94 97
98 90 86 93
94 91 92 95
92 85 83 91
92 83 85 91
90 78 67 84oracle-RAG
relay/meterdronePLC
nuclear54 48 15 40
58 44 10 39
60 38 13 39
69 59 24 41
73 54 24 57
76 69 46 67
78 68 46 68
83 76 71 82
85 69 67 81
85 70 73 83
85 69 60 78Context benefit
(oracle − baseline)
0255075100
accuracy %
0255075100
accuracy %
0255075
Δ pointsfull set (320 / 54 / 48 / 64 Q)
Frontier Mid Small open-weightFigure A1. Heatmaps showing the complete per-model and per-domain accuracy results on the full set of 486 questions. Each cell represents the accuracy
averaged over three runs for a given model and question set domain. The left panel shows the baseline closed-book condition accuracy, the middle panel
shows the oracle-RAG condition accuracy, and the right panel shows the context benefit (percentage points). The Claude Opus 5 cells count refusals as
wrong answers (Sections 3.5 and 6.7).

relay/meterdronePLC
nuclearGPT-5.6 Sol
Gemini 3.7 Flash
Gemini 3.1 Pro
Grok 4.6
Kimi K3
Claude Opus 5
GPT-5.6 Terra
DeepSeek V4 Flash
Gemma 4 31B
gpt-oss-120B
Qwen3.5-9B
Gemma 4 E4B (Ollama)
Gemma 4 E2B (Ollama)47 50 72 59
44 59 59 67
43 59 76 61
43 57 56 57
36 44 54 56
32 43 52 61
31 44 44 31
26 31 43 30
21 24 31 22
13 15 15 11
6 15 9 7
5 28 11 7
4 17 6 4Baseline (closed-book)
relay/meterdronePLC
nuclear97 94 89 96
98 91 83 93
97 93 89 93
97 93 91 94
96 89 87 93
92 89 87 93
96 89 78 94
95 93 87 94
96 89 74 93
91 98 87 93
92 87 81 81
92 91 76 93
88 80 61 81oracle-RAG
relay/meterdronePLC
nuclear50 44 17 37
54 31 24 26
54 33 13 31
54 35 35 37
60 44 33 37
60 46 35 31
65 44 33 63
69 61 44 65
75 65 43 70
77 83 72 81
86 72 72 74
87 63 65 85
84 63 56 78Context benefit
(oracle − baseline)
0255075100
accuracy %
0255075100
accuracy %
0255075
Δ pointssentinel subset (72 / 18 / 18 / 18 Q)
Frontier Mid Small open-weightFigure A2. Heatmaps showing the per-model and per-domain accuracy results on the sentinel subset of 126 questions (split across four domains as shown
in the figure title). Each cell represents the accuracy averaged over three runs for a given model and question set domain. The left panel shows the baseline
closed-book condition accuracy, the middle panel shows the oracle-RAG condition accuracy, and the right panel shows the context benefit (percentage
points). The Claude Opus 5 cells count refusals as wrong answers (Sections 3.5 and 6.7). Grok 4.6 and Kimi K3 are sentinel probes (Section 3.4).

−10 −5 0 5 10
High − low effort accuracy (pp)GPT-5.6 Sol
Gemini 3.7 Flash
Gemini 3.1 Pro
Grok 4.6
GPT-5.6 Terra
DeepSeek V4 Flash
gpt-oss-120B
relay/meter (72 Q anchor)
drone (18 Q)plc (18 Q)
nuclear (18 Q)Figure A3. Scatter plot showing the reasoning effort sensitivity results
(companion to Figure 5). The difference in high and low reasoning effort
accuracy is shown per model and domain for the closed-book condition.
The relay/meter markers appear as filled to convey that portion consists of
72 questions in comparison to the other sentinel portions which comprise
18 questions. The±2 pp band in the middle of the figure is provided for
visual reference and does not represent a statistical threshold. Grok 4.6 is
a sentinel probe (Section 3.4).

baseline oracle020406080100Opus refusal rate (%)48
648
18relay/meter
baseline oracledrone
baseline oracle930PLC
baseline oracle748
6nuclearSol control refuses 0% across all domains and prompts
Baseline Oracle-RAG Default prompt Authorized promptFigure A4. Claude Opus 5 refusal rate by condition and prompt framing, per domain. These results used the sentinel subset with three runs in a single,
same-day window to mitigate temporal confounds (Section 4.5). Authorized prompts use authorized-engineer framing. Questions from the drone sentinel
portion encountered zero refusals.