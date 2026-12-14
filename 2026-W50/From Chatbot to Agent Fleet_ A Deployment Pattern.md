# From Chatbot to Agent Fleet: A Deployment Pattern Taxonomy for Enterprise LLM Systems

**Authors**: Rudrendu Kumar Paul, Sourav Nandy

**Published**: 2026-12-11 00:36:14

**PDF URL**: [https://arxiv.org/pdf/2612.17804v1](https://arxiv.org/pdf/2612.17804v1)

## Abstract
Enterprise LLM deployment is evolving from single-model chatbots to multi-component agent fleets, but the literature that could guide this transition is split into two camps that rarely talk to each other. Architecture papers propose idealized target-state blueprints; industry surveys report aggregate adoption percentages. Neither connects a specific architectural pattern to the organizational conditions required to operate it safely in production. We synthesize evidence from recent empirical studies of production agent systems and industry research (Gartner, Menlo Ventures, McKinsey, Deloitte) into a six-pattern conceptual taxonomy of enterprise LLM deployments, ordered by the governance surface each pattern introduces: prompt-and-respond chatbots, RAG-augmented assistants, workflow automation agents, multi-agent orchestration systems, embedded copilots, and autonomous decision agents. For each pattern we characterize the architecture, the failures reported in the cited literature, and the governance implications of each added boundary. Read through the lens of environment interactivity (this is not an environment-design study), the enterprise IT and governance context functions as an interactive environment whose feedback and verification infrastructure becomes the binding constraint as agent autonomy scales. We argue that governance overhead compounds non-linearly as systems add components, and that organizations adopting multi-agent orchestration without first operating simpler patterns court predictable breakdowns rooted in missing observability and audit infrastructure. We illustrate the taxonomy with a hypothetical deployment scenario and propose a Deployment Pattern Maturity Model (DPMM), a qualitative diagnostic heuristic, not a validated predictive model, that maps organizational readiness indicators to recommended deployment patterns.

## Full Text


<!-- PDF content starts -->

From Chatbot to Agent Fleet: A Deployment Pattern
Taxonomy for Enterprise LLM Systems
Rudrendu Kumar Paul
Boston University
Boston, MA, USA
rudrendupaul2022@gmail.comSourav Nandy
University of Texas at Austin
Austin, TX, USA
sourav.nandy@gmail.com
Abstract
Enterprise LLM deployment is evolving from single-model chatbots to multi-
component agent fleets, but the literature that could guide this transition is split
into two camps that rarely talk to each other. Architecture papers propose idealized
target-state blueprints; industry surveys report aggregate adoption percentages.
Neither connects a specific architectural pattern to the organizational conditions
required to operate it safely in production. We synthesize evidence from recent em-
pirical studies of production agent systems and industry research (Gartner, Menlo
Ventures, McKinsey, Deloitte) into a six-pattern conceptual taxonomy of enterprise
LLM deployments, ordered by the governance surface each pattern introduces:
prompt-and-respond chatbots, RAG-augmented assistants, workflow automation
agents, multi-agent orchestration systems, embedded copilots, and autonomous
decision agents. This governance-surface ordering tracks architectural complexity
for five of the six patterns; embedded copilots are the deliberate exception, placed
by the distinct integration-lifecycle risk they introduce rather than by the com-
plexity of the underlying model call, which we make explicit where the pattern is
introduced. For each pattern we characterize the architecture, the failure modes
reported in the cited literature, and the governance implications of each added
architectural boundary. Read through the lens of environment interactivity, the
degree to which an agent acts, observes the consequences of its actions, and adapts
before a human intervenes, the six patterns also trace a progression in how much of
the enterprise’s operational context the agent is exposed to and permitted to change.
This paper is not an environment-design study; we do not construct or evaluate a
training environment. We do argue that the enterprise IT and governance context we
describe functions as a form of interactive environment in its own right, one whose
feedback and verification infrastructure, audit trails, approval gates, compliance
checks, becomes the binding constraint as agent autonomy scales. Drawing on this
synthesis, we argue that governance overhead compounds non-linearly as systems
add components, and that organizations adopting multi-agent orchestration without
first operating simpler patterns in production court predictable failure modes rooted
in missing observability and audit infrastructure. We illustrate the taxonomy with a
hypothetical deployment scenario. We also propose a Deployment Pattern Maturity
Model (DPMM): a qualitative diagnostic heuristic, not a validated predictive model,
that maps organizational readiness indicators to recommended deployment patterns
and gives practitioners a structured way to have the readiness conversation.
Accepted at the Managing Agents that Manage Agents: Workshop on Responsible Use of Meta-Agents, NeurIPS 2026.
Camera-ready version.
arXiv:2612.17804v1  [cs.AI]  11 Dec 2026

1 Introduction
Consider a hypothetical, illustrative scenario: an enterprise spends nine months building a four-agent
orchestration system for inventory forecasting, combining a demand-prediction agent, a supplier-
communication agent, a pricing agent, and a coordinating orchestrator. In this scenario the system
fails in its first week of production because the pricing agent’s outputs feed into the demand agent’s
context window, creating a feedback loop that generates increasingly unrealistic forecasts. The agents
perform well in isolation; the root cause lies in the organization, which has never operated even a
basic RAG pipeline in production and lacks the observability infrastructure to detect inter-component
semantic drift. We use this scenario throughout the paper to ground the taxonomy in a concrete
failure mode, a composite drawn from patterns reported across the cited literature.
The pressure to skip ahead to this kind of architecture is real and well documented. Gartner [2025]
projects that 40% of enterprise applications will embed task-specific AI agents by the end of 2026,
up from less than 5% in 2025. Yet Menlo Ventures [2025] reports that only 16% of enterprise
deployments qualify as true agents, meaning the model itself decides what to do next and adjusts
based on what happens rather than following a fixed script; the large majority of production systems
instead follow a predetermined sequence of steps, or simple routing logic, built around a single
underlying model call. The gap between where enterprises say they are headed and where production
systems actually sit is the subject of this paper.
That gap motivates a concrete intermediate layer: a map of the deployment patterns organizations
traverse in practice, the conditions under which each pattern becomes viable, and the failure modes
that emerge when organizations skip steps. Zaharia et al. [2024] identified the architectural shift from
standalone models to compound AI systems but did not taxonomize the deployment patterns within
that shift. Kandogan et al. [2025] proposed an enterprise blueprint architecture with streams, agent
registries, and planning layers, but characterized it as a single target state, leaving the progression
toward it unaddressed. Pan et al. [2025] surveyed 306 practitioners and ran 20 in-depth case studies;
among the subset of systems already deployed in production, 68% need a human to step in within the
first ten steps, though the study did not distinguish a spectrum of deployment complexity within that
category.
This paper is a deployment taxonomy, not an environment-design or reinforcement-learning study, but
the gap it addresses connects directly to what this workshop’s community studies. Each deployment
pattern below defines a different environment in which the agent operates: a distinct set of feedback
signals, verification mechanisms, and tolerances for autonomous action before a human must intervene.
A prompt-and-respond chatbot receives almost no structured feedback beyond the next user turn; an
autonomous decision agent operates inside an environment that must supply audit trails, compliance
checks, and exception reporting simply to remain legible, let alone safe. Naming and hardening that
infrastructure, we believe, is a precondition for scaling agent autonomy responsibly in production,
even though building or evaluating environments directly is outside this paper’s scope.
To make this claim concrete: standard RL testbed vocabulary maps directly onto enterprise governance
mechanics. In ALFWorld [Shridhar et al., 2021], an agent that issues an invalid action receives an
uninformative text observation, typically “Nothing happened,” and must revise its plan from that
signal alone. An enterprise agent operating at Pattern 3 or above encounters a structurally analogous
event when it attempts an action outside its permitted scope: a compliance hook returns an HTTP
403, an approval gate holds the request in a pending queue, or a policy engine rejects the tool call
and writes the rejection to an audit trail. Approval gates and permission scopes define the action
space the agent is allowed to explore. CI/CD checks and automated compliance tests function as the
pass/fail signal returned after an action executes. Audit logs serve as the environment’s persistent
state trace, the record an agent, or a human reviewing its behavior, can query to reconstruct what
happened and why. The vocabulary differs by convention, not by function: a simulated testbed
hand-authors these signals for a bounded task, while the enterprise environment inherits them from
governance infrastructure built for other purposes, regulatory audit, financial control, IT compliance.
That infrastructure was never designed as a training signal, but functionally it is the closest thing
enterprise agent deployments have to one, which is exactly why its coverage and quality become the
binding constraint as autonomy scales.
We fill this gap with three contributions:
2

1.A six-pattern taxonomy of enterprise LLM deployments, synthesized from architecture papers,
empirical studies of production agent systems, and industry surveys. The taxonomy is grounded
in architectural characteristics; it does not borrow vendor marketing categories.
2.A qualitative characterization of governance implications, failure modes, and organizational pre-
requisites for each pattern, informed by the findings reported in the cited literature and illustrated
with a hypothetical, clearly labeled example.
3.A Deployment Pattern Maturity Model (DPMM): a diagnostic heuristic mapping organizational
readiness indicators to recommended deployment patterns, offered as a starting point for practi-
tioner self-assessment and future empirical validation, with no claim to predictive validity.
2 Related work
Existing work falls into three tracks, none providing a deployment taxonomy that connects architec-
ture to organizational readiness.Architecture blueprints:Kandogan et al. [2024] and Kandogan
et al. [2025] proposed compound AI blueprints with streams, agent registries, and planning lay-
ers; Adimulam et al. [2026] formalized orchestration components and mapped them to MCP and
Agent2Agent protocols. These define target states; they leave the progression paths unaddressed.
Empirical studies:Pan et al. [2025] surveyed 306 practitioners, and among the deployed systems in
that sample, 70% of production agents use prompting without fine-tuning and 74% depend on human
evaluation, though the study treated agents as a single category. Liu et al. [2026] analyzed 42,000
commits across eight multi-agent frameworks, finding bugs (22%), infrastructure (14%), and agent
coordination (10%) as top issues.Industry surveys:McKinsey & Company [2025] found 71% gen
AI adoption, with fewer than one-third of organizations having implemented the workflow redesigns
needed to capture value; Deloitte [2026] reported 74% planning agentic deployment while only 21%
have mature governance; Menlo Ventures [2025] showed only 16% qualify as true agents. These
provide adoption rates without connecting architecture to organizational capability. Our contribution
is to integrate all three tracks into a single progression framework, and to be explicit about what in
that framework is drawn from cited evidence versus offered as an untested heuristic.
3 Approach
This paper is a synthesis and framework contribution; it presents no primary empirical study. We built
the six-pattern taxonomy by reading across three literatures: (1) architecture blueprint papers that
describe target-state enterprise AI systems [Kandogan et al., 2024, 2025, Adimulam et al., 2026]; (2)
empirical studies that measure properties of agents already running in production [Pan et al., 2025, Liu
et al., 2026]; and (3) industry survey research that reports adoption and governance statistics at scale
[Gartner, 2025, Menlo Ventures, 2025, McKinsey & Company, 2025, Deloitte, 2026]. We grouped
the architectural primitives these sources describe, ranging from a single model call, through retrieval
and tool integration, to multi-agent coordination and delegated decision authority, into six clusters
ordered by increasing governance surface area. We define governance surface area concretely as the
count of distinct control points, a new component boundary, a delegated decision, or an independently
updating integration, at which an organization must install a check (an approval gate, an audit log, a
compliance test, an incident-escalation path) to keep the pattern’s behavior legible and correctable;
a pattern’s position in the taxonomy tracks how many such control points its architecture requires;
the computational complexity of its underlying model calls plays no role in that ranking. This axis
tracks architectural complexity closely but not identically: Pattern 5 (embedded copilot) is placed by
the integration-lifecycle governance burden it introduces, itself a control point under this definition,
rather than by the complexity of its underlying model call, which can be as simple as Pattern 1 or as
complex as Pattern 3.
Not every control point in this count carries the same power. We distinguishpassivecontrol points,
which observe and record agent behavior without the ability to interrupt it (an audit log, a monitoring
dashboard), fromactivecontrol points, which can halt or hold execution pending review (a blocking
approval gate, a policy engine that rejects a tool call before it executes). A pattern that adds only
passive control points expands what an organization can see after the fact; a pattern that adds active
control points expands what it can stop before the fact, and the two are not interchangeable for
safety purposes. The DPMM’s G1–G3 indicators in Section 6 span both kinds, from G3’s audit trail
(passive) to G1’s approval workflow (active). The DPMM’s current scoring weights the two equally;
3

this section flags the distinction as a conceptual refinement to the definition, and the rubric itself
has not yet caught up to it. A natural first parameterization for future testing would apply a fixed
multiplier, for instance 1.5x, to indicators whose mature tier is defined by the ability to block or
hold execution (G1’s approval workflow, G2’s automated compliance checks, O3’s halt authority)
before summing into the cumulative score, since a control point that can stop an action carries more
risk-reducing weight than one that only records it; calibrating the exact multiplier empirically is left
to the validation study proposed in Section 6.
We did not collect a new dataset of enterprise deployments, conduct structured interviews, or run
statistical tests on primary data. Where the paper illustrates a pattern with a concrete scenario, that
scenario is explicitly marked as hypothetical: a composite built to make a documented failure mode
concrete, without claiming to be a measured case. Wherever we report a number, a percentage, or
a ratio, it is either (a) a citation to a specific external source, in which case the source is named in
the text, or (b) an explicitly qualitative, ordinal judgment (e.g., “low,” “high,” “compounds across
boundaries”) that we do not dress up with false precision. This discipline matters more for a paper
proposing a diagnostic framework than for one reporting a controlled experiment: a framework that
overclaims its evidentiary basis is actively harmful to the practitioners who might use it to make
deployment decisions.
4 The six deployment patterns
Table 1 summarizes the taxonomy. Governance overhead and failure-mode severity are qualitative,
ordinal judgments synthesized from the cited literature and from publicly described enterprise
architectures. We describe each pattern below, focusing on the architectural boundary that separates
it from the preceding pattern. The progression also tracks an increase in environment interactivity:
how much the system can act, observe the consequences of those actions, and adjust before a human
intervenes. P1 chatbots sit in an environment that returns almost no structured feedback signal; by P6,
the agent’s own actions materially change the state it will next observe, and governance mechanisms,
such as audit trails and approval gates, exist precisely to supply the verification signal that unmanaged
autonomy would otherwise lack.
Table 1: Enterprise LLM deployment pattern taxonomy. Governance overhead and failure-mode
severity are qualitative, ordinal judgments synthesized from the cited literature, not measured values
from a primary dataset.
Pattern Architecture Governance
overheadDominant failure mode New failure surface
vs. prior pattern
P1: Chatbot Single LLM + prompt
templateLow Prompt drift as query
distributions shiftN/A (baseline
pattern)
P2: RAG
assistantLLM + retriever + vector
storeLow-medium Retrieval/index drift, chunk
boundary errorsRetrieval corpus
P3: Workflow
agentLLM + tools +
single-agent loopMedium-
highTool-call errors, state/timeout
mishandlingAgent loop, tool
access
P4: Multi-agent Orchestrator + specialist
agentsHigh Inter-agent coordination failures
[Liu et al., 2026]Inter-agent
communication
P5: Embedded
copilotLLM integrated into
existing appMedium Host-application/model coupling
driftHost-app coupling
P6: Autonomous
agentAgent with decision
authorityVery high Unreviewed decision errors,
compounding autonomy riskDelegated decision
authority
Ordering reflects increasing governance surface area, not a measured production census; this tracks architectural complexity
for all patterns except Pattern 5, placed by integration-lifecycle governance burden rather than underlying model complexity
(see discussion below).
Pattern 1: Prompt-and-respond chatbot.A single LLM sits behind a prompt template with input
validation and output formatting, with no retrieval, no tools, and no agent loop. Menlo Ventures
[2025] find that most production systems still take this form: a fixed, pre-determined sequence of steps
around one underlying model invocation, short of an adaptive agent loop. Governance overhead stays
minimal, limited to prompt review cycles and output sampling. The dominant failure mode is prompt
drift as user query distributions shift over time, a mild instance of what the environment-design
literature calls non-stationarity: the distribution a system was tuned against shifts under it, even
4

though the chatbot itself takes no autonomous action in response. We name the term once here rather
than substitute it throughout the paper.
Pattern 2: RAG-augmented assistant.Adding a retriever (vector store with embedding search)
transforms the chatbot into a grounded assistant. The retriever introduces index maintenance,
embedding drift, and chunk boundary sensitivity as new failure surfaces. Governance overhead
increases because the retrieval corpus requires its own audit trail, versioning, and access controls, a
governance surface with no equivalent in the single-model chatbot pattern.
Pattern 3: Workflow automation agent.The critical jump: tool access and an agent loop (plan-
execute-observe-revise) transform a passive assistant into an active workflow participant. Pan et al.
[2025] find that over two-thirds of production agents hand control back to a person before reaching a
tenth step, consistent with organizations treating this boundary cautiously. The agent loop introduces
state management, error recovery, and timeout handling requirements absent from P1–P2, which
is why governance overhead rises sharply here: tool access requires audit trails and, typically,
human-in-the-loop approval gates.
Pattern 4: Multi-agent orchestration.Specialized agents coordinated by an orchestrator, as
described in the blueprint architectures of Kandogan et al. [2024, 2025] and Adimulam et al. [2026].
Inter-agent communication creates the coordination failure modes that Liu et al. [2026] documented
across 42,000 commits in open-source multi-agent frameworks, where agent-coordination issues
account for roughly 10% of all reported problems. The hypothetical inventory-forecasting scenario
in Section 4 illustrates this pattern: an orchestrator combining a demand agent, a supplier agent,
and a pricing agent, where a feedback loop between components produces compounding errors
that no single agent’s behavior would predict. This is the pattern where the enterprise deployment
context most closely resembles the multi-agent coordination problems that motivate this workshop’s
community: several actors observing and acting on a shared, changing state, with no single component
in full control of the outcome. The difference is that here the shared state consists of the organization’s
own operational systems, not a designed training environment: the resemblance is instructive, and
we stop short of importing the vocabulary wholesale. Set against this workshop’s own object of
study, a meta-agent that supervises and corrects other agents’ behavior from inside the automated
loop it governs, Pattern 4’s orchestrator exercises a narrower, human-anchored form of oversight:
it coordinates specialist agents programmatically, but the governance surface described here, its
audit trails and approval gates, still terminates in human review: no autonomous corrective action by
another agent ever enters that loop.
Pattern 5: Embedded copilot.An LLM integrated into an existing application’s workflow, for
example a code-review copilot surfacing suggestions inline in a developer’s IDE. Architecturally,
the underlying model call can be as simple as Pattern 1 or as complex as Pattern 3; what places
embedded copilots at P5 is governance surface, independent of architectural complexity. The host
application’s existing governance partially covers the copilot, but coupling failures arise when either
the model or the host application updates independently of the other, an integration-lifecycle risk with
no equivalent earlier in the taxonomy. The governance-surface axis and the architectural-complexity
axis diverge at exactly this point; we order the taxonomy by governance surface throughout and flag
the divergence explicitly here.
Pattern 6: Autonomous decision agent.An agent with delegated authority to act without per-
decision human approval, for instance a content-scheduling agent that publishes posts and reallocates
budget across channels within guardrails. This pattern carries the highest governance overhead of the
six: decision audit trails, financial controls, automated compliance checks, and mandatory exception
reporting all shift from optional safeguards to load-bearing requirements. Environment interactivity
is also highest here: the agent’s actions directly change the state it will next observe, which is exactly
the condition under which robust feedback and verification infrastructure matters most for scaling
autonomy safely.
5 Cross-cutting arguments
5.1 The Pattern 2–3 boundary is the primary adoption barrier
Across the architectures described in the cited literature, the largest qualitative drop in deployment
maturity occurs between Pattern 2 and Pattern 3: adding an agent loop and tool access. This is
5

consistent with, though not directly measured by, Deloitte [2026]’s finding that 74% of organizations
plan agentic AI deployment within two years while only 21% report mature governance models. We
argue, without claiming a controlled measurement of our own, that the barrier here is operational:
tool-invocation audit infrastructure, a process for human-in-the-loop approval of agent actions, and
the ability to reproduce and debug multi-step agent failures are all organizational capabilities. Closing
this gap is a matter of building that capability, independent of any further gains in model quality. Pan
et al. [2025] report a similar pattern: practitioners running agents in production identify reliability as
the leading challenge, ranking it above raw model capability.
5.2 Governance overhead compounds non-linearly across pattern boundaries
We argue that governance overhead compounds non-linearly with the number of architectural com-
ponents added at each pattern transition. Adimulam et al. [2026] identify policy enforcement and
quality operations as core orchestration costs that compound across component boundaries: each
new boundary between components introduces its own access control, data flow validation, and
output monitoring requirements, and these requirements interact with the requirements already in
place at the prior pattern, so the combined governance burden grows faster than a simple sum of
the individual costs. This is a conceptual argument grounded in the architectures described in the
cited literature. We do not have a dataset of measured governance hours per pattern, and we are
explicit that the specific multiplier an individual organization experiences will depend on its existing
tooling, industry, and regulatory context. The qualitative claim we are confident in is directional:
organizations planning a jump to Pattern 4 orchestration should budget governance effort well above
what a naive linear extrapolation from Pattern 1 or Pattern 2 would suggest. The cost driver is the
number of component boundaries; component count by itself is a poor predictor.
6 Deployment Pattern Maturity Model
We propose a Deployment Pattern Maturity Model (DPMM) that maps nine organizational readiness
indicators to recommended deployment patterns. The indicators fall into three categories:
Technical readiness(T1–T3): (T1) LLM observability infrastructure (logging, tracing, quality
metrics), (T2) retrieval system operations capability (index management, embedding monitoring,
relevance evaluation), (T3) tool integration and API gateway infrastructure.
Governance readiness(G1–G3): (G1) AI output review and approval workflows, (G2) automated
compliance checking for AI-generated content, (G3) decision audit trail and explainability infrastruc-
ture.
Organizational readiness(O1–O3): (O1) dedicated ML platform or AI operations team, (O2)
incident response playbook for AI-specific failure modes, (O3) cross-functional AI governance
committee with authority to halt deployments.
Read together, these nine indicators describe the infrastructure prerequisites for letting an agent act
with more autonomy inside its operating environment without losing the ability to observe and correct
what it does: technical readiness supplies the observability the environment must expose, governance
readiness supplies the verification and feedback loop that keeps autonomous action accountable, and
organizational readiness supplies the human capacity to interpret that feedback and intervene. None
of the nine indicators is agent-training infrastructure in the reinforcement-learning sense; they are the
enterprise analogue that this deployment context requires before autonomy can scale safely.
Table 2 defines a three-level scoring scale, absent (0), partial (1), or mature (2), for each indicator,
and suggests illustrative cumulative score bands that map to recommended patterns. As established in
Section 3, these bands are an untested heuristic rather than a calibrated predictor. Every indicator is
scored on this same 0–2 scale and weighted equally in the cumulative total, whether it names a discrete
technical capability, such as T2’s retrieval-operations tooling, or a structural organizational property,
such as O3’s cross-functional governance committee. Equal weighting here is a modeling convenience
for an explicitly untested heuristic: we have not established which indicators predict deployment
outcomes most strongly, so the rubric treats them alike until evidence says otherwise. Estimating the
empirically correct relative weights is exactly the kind of parameter the validation study proposed
below should determine. The P3/P4 boundary specifically is not evidence-free: Liu et al. [2026]’s
commit-log analysis of eight open-source multi-agent frameworks found agent-coordination failures
6

at roughly 10% of reported issues, a measured failure surface specific to inter-agent coordination with
no counterpart below Pattern 4. The DPMM’s higher Pattern 4+ threshold reflects that documented
risk; what remains untested is the numeric cutoff, not the existence of the jump. The DPMM’s value
is structural: it names the specific technical, governance, and organizational capabilities that the
literature associates with each deployment pattern, and gives teams a shared vocabulary for assessing
gaps before committing months of engineering effort to an architecture they are not ready to operate.
Validating the DPMM empirically, ideally with a prospective sample of organizations tracked over
time, is exactly the kind of follow-up work this position paper is intended to motivate. A concrete
version of that follow-up: a structured practitioner study that scores a cohort of organizations against
the nine indicators before they select a deployment pattern, then tracks each organization’s subsequent
deployment outcomes against its score band, testing whether the band predicts stable production
operation versus a pattern-skipping failure, rather than assuming it already does. Such a study would
still need to operationalize “stable production operation”; candidate dependent variables include
post-deployment incident rate, rollback frequency (how often an organization reverts to a simpler
pattern), and time-to-detection for governance failures. We propose these as a starting point for the
outcome measure, not as results from any study we have conducted. For the specific question of
whether the 0–18 cumulative score predicts post-deployment incident rate, we recommend an ordinal
logistic regression, treating the score band as the ordinal predictor and incident rate (binned into an
ordinal severity scale) as the outcome, since that model respects the DPMM’s band structure without
imposing the equal-interval assumption a plain linear regression would.
Table 2: DPMM scoring rubric. Score 0 = absent, 1 = partial, 2 = mature. Score bands mapping
cumulative totals to a recommended pattern are an illustrative starting heuristic; they have not been
empirically calibrated.
Indicator Absent (0) Partial (1) Mature (2)
T1 LLM calls unlogged Basic request logging, no qual-
ity metricsFull tracing with latency, to-
ken counts, quality scores
T2 Retrieval infrastructure not yet
deployedVector store deployed, no
monitoringIndex monitoring, embedding
drift detection, relevance eval
T3 API gateway not in place Ad-hoc tool calls, no gover-
nanceCentralized gateway with auth,
rate limiting, audit trail
G1 Reviews are not performed Spot-check reviews, no ap-
proval gatesFormal approval workflow
with documented sign-off
G2 Compliance checks do not ex-
istManual compliance spot-
checksAutomated compliance tests
in CI/CD
G3 Decisions leave no trace Request logs only, no decision
rationaleFull decision audit log with ra-
tionale and lineage
O1 Nobody owns this responsibil-
ityShared responsibility across
eng. teamDedicated ML platform or AI
ops team
O2 Playbooks have not been writ-
tenInformal on-call for AI inci-
dentsDocumented AI-specific inci-
dent playbooks
O3 Governance structure not yet
establishedInformal AI review meetings Cross-functional governance
committee with halt authority
Score bands (0–18 total): P1 (0–5), P2 (6–10), P3 (11–14), P4+ (15–18).
To make one band edge concrete rather than an arbitrary cutoff: consider a hypothetical, illustrative
organization, not a scored case from any study we conducted, that totals 10, one point below the P3
threshold of 11, with mature T1/T2 scores, partial T3/G1/G3/O1 scores, but absent G2 (no automated
compliance checks) and O2 (no AI-specific incident playbook). Those two zeros are not decorative:
without G2, nothing catches a policy-violating tool call before it executes; without O2, a failed Pattern
3 agent loop meets only improvised response, not a rehearsed playbook. Pattern 3’s agent loop takes
actions with real side effects between human checkpoints, exactly what G2 and O2 exist to govern.
Adopting Pattern 3 at a score of 10 reproduces, one pattern earlier, the missing-observability failure
mode illustrated in Section 4.
Illustrative application: scoring a framework’s default capabilities
The hypothetical organization above scores itself; a natural follow-up question is what the DPMM
says about the tools an organization might adopt to close such gaps. To illustrate, we apply the rubric
7

once to a single software artifact: the default, out-of-the-box capabilities that CrewAI, an open-source
multi-agent orchestration framework and one of the eight systems Liu et al. [2026]’s commit-log
study analyzed, documents in its own MIT-licensed repository and documentation [crewAIInc, 2026].
This worked example tests the rubric’s mechanics against a single artifact, not an organization, and
it leaves every organizational indicator (O1–O3) unscored on purpose: no framework can supply
a dedicated team, an incident playbook, or a governance committee on an adopting organization’s
behalf.
Six of the nine indicators describe capabilities a framework itself can plausibly provide, and CrewAI’s
open-source core scores unevenly across them. T3 (tool integration) reads as partial: agents call
built-in and custom tools directly, though the documentation stops short of describing a centralized
gateway with authentication, rate limiting, or an audit trail, the specific bar the mature tier sets. T2
(retrieval infrastructure) is also partial: Knowledge Sources ship with a built-in ChromaDB vector
store and configurable embeddings, but embedding-drift detection and relevance evaluation, the
capabilities that would move it to mature, go undocumented. G1 (approval workflows) is the most
interesting case. The framework’s human_input parameter is a genuine active control point in the
sense defined in Section 3: it halts a task pending human review, more than the rubric’s partial
tier (“spot-check reviews, no approval gates”) describes. CrewAI’s documentation stops short of
a persisted, sign-off-tracked workflow, though, so it falls short of the mature tier as written. This
ambiguity is itself an artifact of the rubric predating the active/passive distinction introduced in
Section 3: a task-level active gate without a sign-off record does not map cleanly onto either existing
tier. Refining G1’s tier language accordingly is left for future work; here we score it partial. G2
(automated compliance checking) is similarly partial: task guardrails run automated, active validation
on every output and can block or retry a failing result, but CrewAI’s documentation frames them as
general-purpose output validators rather than a compliance layer, so a team would still need to author
the compliance-specific checks the rubric’s mature tier assumes. T1 (observability) and G3 (audit
trail) both score absent for the open-source core. Tracing, structured logging, and decision audit
trails belong to the separate, commercial CrewAI AMP product; the open-source package scored
here ships without them. Summing the six framework-scorable indicators gives 4 of a possible 12
(T1: 0, T2: 1, T3: 1, G1: 1, G2: 1, G3: 0), short of what even a generous organizational contribution
on O1–O3 would need to clear the rubric’s Pattern 3 band. The exercise makes a point this paper
argues at the organizational level too: a well-documented framework changes what governance is
technically possible. The organizational capability the DPMM measures still has to be built separately.
Concretely, this closes neither of the two gaps that left the hypothetical score-10 organization
introduced above one point short of the Pattern 3 threshold: CrewAI’s task guardrails move G2 from
absent toward partial but stop at general-purpose validators, short of the compliance-specific layer the
mature tier requires, and O2’s incident playbook is organizational by construction, so no framework,
however well documented, can supply it on an adopting organization’s behalf.
7 Discussion and limitations
A literature synthesis.The paper synthesizes existing literature into a framework and reports no new
experimental results. The taxonomy, the qualitative governance judgments, and the DPMM are all
built from published architecture papers, empirical studies of production agents, and industry survey
research, plus our own reasoning about how these pieces fit together. We have not collected a novel
dataset of enterprise deployments; any specific numbers in this paper are either citations to named
external sources or explicit illustrative examples. Readers should treat the taxonomy and DPMM as
a structured hypothesis about how enterprise LLM deployment maturity works. The hypothesis is
worth testing empirically; it is not an already-validated finding.
Evidence base skews toward what gets published.The architecture papers, empirical agent studies,
and industry surveys we draw on over-represent organizations and researchers who publish; this likely
biases the picture toward larger, better-resourced enterprises and toward more sophisticated agent
deployments than the median organization is actually running.
Mechanism, not measurement.The causal claims in Section 4 and elsewhere illustrate a mechanism;
they do not measure one. Where we argue that skipping patterns causes specific failure modes, that
argument rests on the mechanisms described in the cited literature (missing observability, missing
audit infrastructure, coordination failures documented by Liu et al. [2026]) and on a hypothetical
scenario constructed to make the mechanism concrete. The argument offers a mechanistic inference;
8

it does not constitute a causal estimate from a comparison of organizations that did and did not skip
patterns.
Temporal dynamics.As vendor tooling fills governance gaps (built-in audit logging, compliance
checks), the Pattern 2–3 barrier described here may narrow. Our synthesis reflects the published
literature and industry surveys available as of early 2026.
Pattern 5 placement.As stated where Pattern 5 is introduced, embedded copilots are the one pattern
ordered by governance surface rather than architectural complexity; a reader who orders strictly by
underlying model architecture may reasonably place it earlier in the sequence.
Responsible Use Statement
The taxonomy and the DPMM carry two societal risks worth naming directly. First, an organization
could mistake the DPMM’s illustrative score bands for a validated certification, when Sections 3
and 6 describe them only as an untested heuristic, and make deployment decisions on that false
confidence. Second, a reader could invert the paper’s central argument, that governance overhead
compounds non-linearly and justifies operating simpler patterns before advancing, into a rationale for
skipping governance investment altogether, treating a documented risk as license to move faster when
it should read as a reason for caution. Both risks are mitigated in part by the paper’s own framing: the
DPMM is explicitly labeled a diagnostic starting point rather than a predictor, and Section 3 states
plainly that a framework overclaiming its evidentiary basis is harmful to the practitioners who rely on
it. We recommend that any organization applying the taxonomy or the DPMM pair it with its own
risk assessment, conducted by people accountable for the deployment, instead of treating either as a
substitute for that assessment or as a certification of readiness.
8 Conclusion
Enterprise LLM deployment follows a plausible progression of six architectural patterns, each sepa-
rated by a boundary that introduces new failure surfaces and governance requirements. Synthesizing
across architecture papers, empirical studies of production agents, and industry surveys, we argue
that the critical bottleneck is organizational infrastructure, specifically the Pattern 2 to Pattern 3
transition, where tool access, agent loops, and multi-step workflows demand audit trails, approval
gates, and debugging capabilities that most organizations have not yet built. Our Deployment Pattern
Maturity Model offers a starting framework for organizations to assess their own readiness before
committing to a deployment pattern, and we have deliberately avoided dressing up that framework in
statistics we do not have. The literature we synthesize points to a straightforward, if underappreciated,
takeaway: the fastest sustainable path to production agent fleets runs through months of operating
simpler patterns first. There is no shortcut around that period. We see empirically validating the
taxonomy and the DPMM against a tracked sample of real deployments as the natural next step, and
one this framework is explicitly designed to make tractable.
References
Apoorva Adimulam, Rajesh Gupta, and Sumit Kumar. The orchestration of multi-agent systems:
Architectures, protocols, and enterprise adoption.arXiv preprint arXiv:2601.13671, 2026. URL
https://arxiv.org/abs/2601.13671.
crewAIInc. CrewAI: Framework for orchestrating role-playing, autonomous AI agents. GitHub
repository and documentation, MIT License, 2026. URL https://github.com/crewAIInc/
crewAI . Open-source core documents task guardrails (function- and LLM-based output validators)
and a human_input parameter for routing task output to human review; audit logging, tracing, and
RBAC are documented as separate CrewAI AMP (Enterprise) features, not part of the open-source
package.
Deloitte. The state of AI in the enterprise, 2026. Deloitte Insights, 2026. URL https://www.
deloitte.com/us/en/about/press-room/state-of-ai-report-2026.html.
Gartner. Gartner predicts 40% of enterprise apps will feature task-specific AI agents by 2026. Gartner
Newsroom, 2025. URL https://www.gartner.com/en/newsroom/press-releases/2025-
9

08-26-gartner-predicts-40-percent-of-enterprise-apps-will-feature-task-
specific-ai-agents-by-2026-up-from-less-than-5-percent-in-2025.
Eser Kandogan, Sajjadur Rahman, Nikita Bhutani, Dan Zhang, Rafael Li Chen, Kushan Mitra, Sairam
Gurajada, Pouya Pezeshkpour, Hayate Iso, Yanlin Feng, Hannah Kim, Chen Shen, Jin Wang, and
Estevam Hruschka. A blueprint architecture of compound AI systems for enterprise.arXiv preprint
arXiv:2406.00584, 2024. URLhttps://arxiv.org/abs/2406.00584.
Eser Kandogan, Nikita Bhutani, Dan Zhang, Rafael Li Chen, Sairam Gurajada, and Estevam Hruschka.
Orchestrating agents and data for enterprise: A blueprint architecture for compound AI.arXiv
preprint arXiv:2504.08148, 2025. URLhttps://arxiv.org/abs/2504.08148.
Daniel Liu, Krishna Upadhyay, Vinaik Chhetri, A.B. Siddique, and Umar Farooq. A large-scale study
on the development and issues of multi-agent AI systems.arXiv preprint arXiv:2601.07136, 2026.
URLhttps://arxiv.org/abs/2601.07136.
McKinsey & Company. The state of AI: How organizations are rewiring to cap-
ture value. McKinsey & Company, QuantumBlack, March 2025. URL https:
//www.mckinsey.com/capabilities/quantumblack/our-insights/the-state-of-
ai-how-organizations-are-rewiring-to-capture-value . Survey conducted July 2024,
n=1,491; reports 71% gen AI adoption. Cited to this specific dated report rather than the evergreen
“the-state-of-ai” landing page, which reflects a later 2025 survey wave (88% adoption).
Menlo Ventures. 2025: The state of generative AI in the enterprise. Menlo Ventures Research,
2025. URL https://menlovc.com/perspective/2025-the-state-of-generative-ai-
in-the-enterprise/.
Melissa Z. Pan, Negar Arabzadeh, Riccardo Cogo, et al. Measuring agents in production.arXiv
preprint arXiv:2512.04123, 2025. URLhttps://arxiv.org/abs/2512.04123.
Mohit Shridhar, Xingdi Yuan, Marc-Alexandre Côté, Yonatan Bisk, Adam Trischler, and Matthew
Hausknecht. ALFWorld: Aligning text and embodied environments for interactive learning.
International Conference on Learning Representations (ICLR); arXiv preprint arXiv:2010.03768,
2021. URLhttps://arxiv.org/abs/2010.03768.
Matei Zaharia, Omar Khattab, Lingjiao Chen, Jared Quincy Davis, Heather Miller, Chris Potts,
James Zou, Michael Carbin, Jonathan Frankle, Naveen Rao, and Ali Ghodsi. The shift from
models to compound AI systems. Berkeley Artificial Intelligence Research Blog, 2024. URL
https://bair.berkeley.edu/blog/2024/02/18/compound-ai-systems/.
10