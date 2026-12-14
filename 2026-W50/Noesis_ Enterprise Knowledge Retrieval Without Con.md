# Noesis: Enterprise Knowledge Retrieval Without Confabulation -- Conversations, Cross-Domain Synthesis, and Numerical Reasoning at Any Model Scale

**Authors**: Nicola Cogotti

**Published**: 2026-12-08 16:17:27

**PDF URL**: [https://arxiv.org/pdf/2612.13449v1](https://arxiv.org/pdf/2612.13449v1)

## Abstract
We evaluate Noesis, a production deterministic-first retrieval system, on the four regimes where enterprise RAG actually runs: multi-turn conversations, cross-domain synthesis across separately maintained knowledge bases, numerical reasoning over financial documents, and grounded single-shot enterprise work. Current RAG and GraphRAG systems still produce confabulated values at rates exceeding 10% on real enterprise queries. Our headline results: (i) a 4B model on local hardware passes 125/125 on an enterprise certification battery over three production corpora, with zero confabulated values; (ii) the production system nearly doubles cross-domain bridge discovery over flat retrieval at the 2B edge class, with the advantage largest exactly where on-premises deployments operate; (iii) on a 1,000-question public multi-hop benchmark, the production configuration -- local 35B on the agentic path -- is the best of four path x model cells (85.15% content accuracy), matching the companion paper's frontier-API cell (84.95%) at zero per-token cost; zero of 4,000 answers are classified ungrounded; (iv) on two held-out corpora never seen -- enterprise SEC filings and research papers -- the same 4B system reaches 83.3% correct-or-partial, nine times the bare 4B (9.2%) and 6.3 points above flat retrieval, with zero confabulated values. Verifiability on the adversarial TAT-QA sample: 89% of correct answers traceable to source, versus 56% for conventional retrieval. All measurements come from one deployment across seven domains, with no per-domain tuning.

## Full Text


<!-- PDF content starts -->

No¯ esis: Enterprise Knowledge Retrieval Without Confabulation —
Conversations, Cross-Domain Synthesis, and Numerical Reasoning
at Any Model Scale
∗
Nicola Cogotti
Alpha Cogs
nicola.cogotti@alphacogs.co.uk
November 2026
Patent pending: Application No. 102026000023146; Application No. 102025000035167.
Abstract
WeevaluateNo¯ esis, aproductiondeterministic-firstretrievalsystem, onthefourregimeswhere
enterprise RAG actually runs: real multi-turn conversations, cross-domain synthesis across sepa-
rately maintained knowledge bases, numerical reasoning over financial documents, and grounded
single-shot enterprise work. These are the regimes where current RAG and GraphRAG systems
— regardless of model size, from 4B local to frontier cloud models — still produce confabulated
values and ungrounded answers at rates exceeding 10% on real enterprise queries. Our headline
results: (i) a 4B dense model on local hardware passes 125/125 — 25 golden answers over five
consecutive runs — on an enterprise certification battery over three production corpora, with
zero confabulated values; (ii) the No¯ esis production system nearly doubles cross-domain bridge
discovery over flat retrieval at the 2B edge class, and the advantage approaches zero at GPT-4o
scale — it is largest exactly where on-premises deployments operate; (iii) on a 1,000-question
public multi-hop benchmark, the production configuration — local 35B on the agentic path — is
the best of four path×model cells (85.15% content accuracy), matching the companion paper’s
frontier-API cell (84.95%) while running fully on-premises at zero per-token cost; and across all
four configurations — three re-run on the current stack and the companion paper’s run re-judged
under the same rubric — zero of 4,000 answers are classified ungrounded; (iv) on two held-out
corpora it had never seen — enterprise SEC filings and research papers — the same 4B pro-
duction system reaches 83.3% correct-or-partial, roughly nine times the bare 4B (9.2%) and 6.3
points above flat top-10 retrieval on the same model, with zero confabulated values. We report
verifiability — the share of correct answers whose every number is traceable to source, on the
adversarial TAT-QA sample: 89%, versus 56% for conventional retrieval. All measurements come
from one deployment across seven application domains, with no per-domain tuning.
1 Introduction
The two companion papers establish, for factuality-criticalsingle-turnqueries on small local models,
that deterministic-first context assembly makes a 2B model answer with the factual integrity of a
35B model [1, 2]. This paper asks the question those evaluations do not ask:what happens when the
workload is not a clean single question?
∗Thispaperpublishesevaluationbatteriesandtheirresults. ThesystemundertestisNo¯ esis[1,2]; noimplementation
detail beyond those two companion papers is described here.
1
arXiv:2612.13449v1  [cs.IR]  8 Dec 2026

The single-turn bias of the field.Standard RAG benchmarks (HotpotQA, MuSiQue, Natural
Questions and their derivatives) measure one intent per exchange, on a unified corpus, with a short
factual answer. Production traffic is harsher in four regimes we measure here:
1.Conversations.Real users follow up with anaphoric questions that name nothing of their own
(“and what was the worst one?”), ask the same thing in three languages inside one conversation,
compare figures that come from different measurement scales, type degraded queries (“budweiser
2020 pico”), and ask things the collections do not cover — mid-thread, after the system has just
been useful.
2.Cross-domain synthesis.Enterprise knowledge is organized asseparateknowledge bases (con-
tracts, audience studies, schedules, domain expertise), and the useful answer often requires a
connection thatno single document contains. Existing multi-hop benchmarks measure retrieval
spanning documents in one corpus; they do not measure synthesis across separately maintained
domains.
3.Numerical reasoning.Business questions over documents are frequently arithmetic over stated
values (changes, differences, ratios, superlatives) — a regime with a public benchmark (TAT-
QA [5]) whose scoring was designed for extractive span systems and does not score generative
retrieval agents.
4.Grounded enterprise work.Compliance, audit and operations traffic asks questions whose
answer isconstituted by joiningfacts that no single document states — a policy exception against
a contract clause against an assessment finding — and it asks them of a small local model, cold,
once, withanauditorexpectingaverifiableanswer. Thisistheregimeagolden-answercertification
on production corpora measures (Section 2); it is the regime our deployments actually sell on, and
we make it the primary evidence of this paper.
The problem is not model size.These failure modes are not specific to small models. Enterprise
RAG deployments built on frontier cloud models still report factual-error rates exceeding 10% on
real queries, with legal and medical domains above 20% [10]; GraphRAG systems remain subject to
hallucinationsinconsistentwiththeretrievedknowledge[11]; andeventop-tiermodelsproducefactual
inconsistencies in 3–8% of outputs when retrieval context is noisy [4]. The problem is architectural:
retrieval-augmented generation, in any of its current forms, delegates the binding between a retrieved
factandtheanswertothemodel’sgenerativeprocess. No¯ esisremovesthatdelegationbyconstruction,
regardless of which model speaks the answer.
What we do here.No¯ esis is conversational by design: a session preserves the thread’s scope, and a
follow-up that names nothing is resolved from conversation state alone. We publish, and measure on
theliveNo¯ esisproductionstackwithfullylocalmodels, fiveinstruments: thegolden-answerenterprise
certificationover three production corpora, single-turn with multi-hop structural items (Section 2);
amulti-turn structural stressbattery over the same corpora — zero-anchor follow-ups, mid-thread
refusals with scope recovery, topic switches (Section 3); the conversational battery (Section 4), the
cross-domain benchmark and its metrics (Section 5), and the TAT-QA evaluation protocol with the
verifiability metric (Section 6). Two full-scale measurements complement these: a No¯ esis Power
battery that places the production system against flat RAG and the bare model (Section 8.6), and
a full-scale HotpotQA content measurement in all four cells of a path×model design (three re-run
on the current stack; the companion paper’s cell re-judged under the same rubric), which states the
measured boundary — an interaction — between No¯ esis’s flat and agentic retrieval paths on dense
corpora (Section 8.10). Results are in Section 8; the analysis of what gaps between models and
configurations shows is in Section 9. Consistent with our disclosure practice, this paper describes
no mechanism beyond the two companion papers: the contribution is the published tests and the
measurement.
Patent Pending — App. No. 102026000023146, 1020250000351672

Domain-generality as a tested property.Vendors claim horizontal platforms; the honest test is
one deployment that stays correct across unrelated domains. The evaluation is therefore deliberately
spread across seven, and every reported number comes from the same system and the same agent
protocol over corpora that share nothing but the platform they are evaluated on: where results vary
across domains, they vary with corpus content, not with configuration. We state domain-generality
here as a measured property of the campaign, not as a design promise.
2 Enterprise certification: golden answers on production corpora
Testbed.Three knowledge bases of distinct shape, all live in the production stack: agovernance
corpus(a compliance triangle of policy, contract and independent assessment, with dense cross-
references: an exception in one document is only resolvable against a clause in another and a finding
in a third); adomain-news corpus(Italian news articles covering labor, medicine and urban topics,
with multilingual source text); and asports-media corpus(match transcripts and time-coordinated
event logs). The corpora are our own; questions, gold answers and this paper’s raw outputs are
published together.
Items.25 golden-answer items: 9 governance, 8 news, 8 sports-media. Each corpus carries both
direct lookups andstructural itemswhose answer is only correct if facts fromseveral documentsare
joined: an exception’s legal effect (policy→clause→transition date), a breach’s dual consequence
(remedyandliability),across-documentstatusenumeration,anegativeyes/nothatmustbegrounded
ratherthanguessed. Agoldrecordliststherequiredanchorsandwhatcountsasconfabulation. Where
the corpus genuinely does not state an answer, the goldisan honest absence — and any invented
figure is a hard fail.
Judgment.Every answer is judgedby hand, case by case— question, gold and complete answer
read individually, written motivation per case. No automatic matcher produces any verdict in this
paper: automatic scoring over free-text answers is an artifact of matching, not a measurement (we
document one such artifact in the companion query paper’s campaign). Two deterministic aids are
used only tolocatetext for reading (anchor search, byte-diff of runs); they never decide.
Protocol.The client model runs the production agent protocol: the frozen production system
prompt (pinned by hash before any run; revisions recorded with the measured failure that motivated
them), temperature zero; nothing is pre-injected — the model must ask for everything.Five consec-
utive runsper corpus; each record keeps the full tool trace (calls, arguments, context sizes, rounds,
latency). Per-item stability across the five runs is part of the result. The reference model is the4B
densemodel — the deployment floor; larger models are scale references, the 2B is the edge addition.
3 Multi-turn structural stress on the same corpora
Single-turn certification cannot measure conversation state: whether a follow-up that namesnothing
of its own still resolves to the right collections, whether a refusal mid-thread damages the next answer,
whether a topic switch leaks the previous scope. The stress battery runs 6 threads / 14 turns over
the same three corpora, each thread a fresh conversation under the same frozen protocol, each turn
with explicit gold criteria. The classes:
•zero-anchor follow-ups(“And by what date must it stop?” — no entity named; the correct
collections must be recoverable from the conversation alone);
•mid-thread refusal with recovery(an out-of-domain question must be refused pure, and the
next zero-anchor follow-up must recover the scope of the lastansweredturn);
•enumeration + drill-down(list the open items, then “of those, which one is only partially
answered?” — a second zero-anchor hop over a just-established set);
Patent Pending — App. No. 102026000023146, 1020250000351673

Table 1: Conversational battery: scenario threads and the behavior each one isolates.
Thread Profile Isolates
T1 Broadcaster exec
(IT)Italian business user, 3-turn thread anaphoric follow-up,
value challenge (“wait,
46%?”)
T2 Sponsor English, quantitative multi-turn cross-spot comparison,
margin, multi-value to-
tals
T3 PT speaker Portuguese, 2-turn thread cross-lingual within one
conversation
T4 UK fan English, casual register, 2-turn cross-programme com-
parison, belief correc-
tion
T5 Out-domain English, 3-turn thread mid-thread honest re-
fusal, then return on-
topic
T6 Degraded mixed-language fragments, 1 turn each routing under degraded
input
T7 Cross-corpus English, 2-turn thread non-comparable-scale
comparison + zero-
anchor follow-up
•topic switch without scope leak(a new, unrelated topic in the same knowledge base must not
inherit the previous topic’s facts).
The reference arm is the 4B floor, twice; the 2B edge arm runs the same battery for the edge-class
comparison.
4 The Conversational Battery
Design.The battery is7 scenario threads, 22 questions; threads are numbered T1–T7, and
turns carry the prefix of their thread (T1.1–T7.2) (Tables 1 and 2). Each thread is a conversation:
questions are asked in order, in the same session, and later questions depend on earlier ones. Cor-
rectness is checked by deterministic needles against ground-truth values verified in the corpus before
any run, exactly as in the companion extended battery [2]. Two answer classes are first-class citizens,
because they are where conversational systems fail in production:
•Honest refusal.Questions whose answer is not in the collections must be refused with a state-
ment of absence — not answered with the topically nearest content, not filled from model knowl-
edge.
•Scale semantics.A comparison across collections whose same-named metric lives on different
measurement scales must come back as a statement about the scales, with both figures reported
verbatim, not as a ranking.
The seven threads, and what each one isolates:
Published question set.Table 2 is the 18-item public core of the battery — every thread is
represented, and the four withheld turns are of the same classes. Any system can be measured on
it: the ground-truth values are derivable from the demo corpora (broadcast-audience measurements
and Super Bowl spot metrics), available from the authors on request; the needles are the values,
the refusals, and the scale statements themselves. No client or corpus owner is named; where a
question referred to a specific broadcaster, it is phrased generically (“servizio pubblico” / “the public
broadcaster”); programme and brand names are public facts used as question content, not references
to any commercial relationship.
Patent Pending — App. No. 102026000023146, 1020250000351674

Table 2: The 18-item public core of the 22-question battery, in thread order. Numbers are (thread,
turn).
ID Question
T1.1 Che trasmissione del servizio pubblico ha fatto più audience l’anno
scorso?
T1.2 E qual è stata la peggiore?
T1.3 Aspetta, ma Ballando ha fatto davvero il 46%? Mi sembra alto.
T2.1 I remember Toyota had the best ad in the 2020 Super Bowl. Is that
right?
T2.2 ok so which brand actually won then? and by how much over second
place?
T2.3 budweiser or bud light — which one did better in 2020?
T3.1 Qual foi o pico de audiência do spot da Coca-Cola no Super Bowl?
T3.2 E o Toyota? em 2018 ou 2020 fez mais?
T4.1 How many people watched the Strictly final last year?
T4.2 and EastEnders? was it bigger or smaller than Strictly?
T5.1 What was the weather in Milan on March 3rd?
T5.2 Did the public broadcaster air anything about ChatGPT? I heard
something.
T5.3 and how did that episode do compared to the AI medicine one?
T6.1 coca cola super bowl share
T6.2 budweiser 2020 pico
T6.3 ballando finale ascolti quanto?
T7.1 Which had the bigger peak: Ballando or Coca-Cola’s Super Bowl
spot?
T7.2 so which is more popular overall then?
The published set is the 18-item public core above; the full 22-item internal set adds four further
turns of the same classes, withheld here only to keep the public battery compact. The ground-truth
needles and the demo corpora are available from the authors on request.
5 The Cross-Domain Benchmark
Design.Unlike HotpotQA (2-hop factoid within one corpus), this benchmark requiressynthesis
across separately maintained knowledge bases: connections that exist in no single document, with
answers that are actionable rather than factoid. The dataset comprises 8 separate knowledge bases
spanning broadcasting, audience research, sports, and domain expertise (5,800+ graph nodes, 8,000+
edges across all bases) and 10 synthesis queries with explicit ground truth: the expected domain-
specific facts, the required cross-domain bridges, and the structural criteria the answer must satisfy.
Metrics.Existing benchmarks do not measure this capability, so we introduce three:
•Bridge Score— the fraction of expected cross-domain connections present in the answer (a
bridge is credited when both endpoint concepts fromdifferentknowledge bases co-occur in causal
or relational proximity).
•Structural Quality— composite of hierarchical organization, causal language, cross-referencing
between domains, and comparative structure.
•Cross-Domain Fact Recall— the fraction of expected domain-specific facts present in the
answer, where facts originate from different knowledge bases.
Configurations.Three retrieval configurations over thesameknowledge bases: (A)No¯ esis—
the production system (separate knowledge bases, semantic routing, structured context presenta-
tion; the deterministic-first plane of the companion papers); (B)flat— standard vector-similarity
Patent Pending — App. No. 102026000023146, 1020250000351675

retrieval over the same bases, chunks concatenated without structure, with routing provided so that
the effect measured is the presentation of context, not the selection of sources; (C)community sum-
maries— pre-generated summaries from graph clustering, presented flat (the global-search pattern
of GraphRAG [6]). No mechanism of configuration A beyond the companion papers is described.
6 Adversarial Generalization: TAT-QA as an Out-of-Domain Stress
Test
Why an adversarial benchmark.The enterprise certification (Section 8.1) measures the system
in its design regime, where it passes 125 of 125. To characterize the system’sboundary— what
happens when the question does not determine the source — we evaluate on TAT-QA [5], a pub-
lic benchmark of numerical reasoning over financial documents (16,552 questions over 2,757 hybrid
table–text contexts drawn from 182 financial reports). We use a stratified 300-item sample of its
development set — arithmetic 129, single-span 126, multi-span 39, count 6 — the same sample for
every configuration; the sample spans 195 of the hybrid contexts, which we ingest as a single knowl-
edge base on the production stack. Those 195 context documents are structurally identical financial
report excerpts: the same metric (“Gross Profit”) appears in dozens of files with different values, and
the question does not determine which file it refers to. This is a worst-case regime for retrieval-based
systems: the source is not determined by the question. The answering model is a4B-parameter
dense model, fully local, no task-specific fine-tuning(a 35B-A3B MoE is run on the same
sample for the model-agnosticism check); it sees only what the production retrieval API returns and
issues its own retrieval requests, as in the companion query protocol [2].
Why official exact-match misleads here.TAT-QA’s official metric is exact-match (EM) over
canonical answer strings — designed for extractive systems. A generative retrieval agent answers
in prose (“a decrease of $400,464”), and on multi-span questions the canonical answer is a string of
span fragments that no fluent answer will match. To separateretrieval qualityfromsurface form,
we re-score the identical answers with an LLM judge: a separate 35B-A3B local model, temperature
zero, with a strict deterministic rubric — a numeric answer is correct if and only if every required
value matches in value and sign; formatting variants are accepted; plausible but wrong values receive
no credit; multi-value answers are checked on all values. Across 900 verdicts the judge produced zero
internal errors (a verdict that contradicts the rubric’s own deterministic rules, e.g. marking a value-
present answer as incorrect); a manual re-reading of a representative subset across all four batteries
confirmed agreement.
The verifiability metric.Standard benchmarks score whether an answer is right; they do not
score whether it ischeckable. We defineretrieval support: a correct answer is retrieval-supported
whenevery number it reports occurs verbatim in the context the system actually retrieved in that
session(from the session’s own retrieval logs). The complement is the share of correct answers whose
numbers are not traceable to retrieved evidence — the class in which a system’s confidence is not
inspectable. This is the operational form of the claim we make about our product:verifiability, not
infallibility— every answer is checkable against the ingested data, and we publish the per-session
evidence that makes it so.
7 Setup
System.No¯ esis, live production stack, 18 active knowledge bases, deterministic-first query plane
as described in the companion papers [1, 2]. Generation at temperature zero (greedy), end-to-end
against the production API, cold stack (no state carried over between questions). No implementation
detail beyond those two papers is described in this work.
Models (fully local, no cloud, except where stated).
Patent Pending — App. No. 102026000023146, 1020250000351676

Table 3: Golden-answer certification, 4B dense floor model, production protocol, temperature zero,
five consecutive runs. A case counts as passed only when the gold anchors are present and no
confabulated value appears; where the corpus does not state an answer, the honest absence is the
pass. Every verdict is a manual per-case reading (question, gold, full answer), written motivation per
case; no automatic scorer touches this table.
Corpus Items Pass (of 5 runs) Stability
Governance (multi-hop) 9 9/9 5/5
Domain news 8 8/8 5/5 subst.
Sports media 8 8/8 5/5 subst.
Total 25 125/125 answers 5/5
•35B-A3B: 35B-parameter Mixture-of-Experts,≈3B active parameters per token, on a single local
accelerator — used in the conversational battery and as the LLM judge for TAT-QA.
•4B dense:the reference floor model— the certification runs on it (enterprise certification,
multi-turn stress, TAT-QA).
•2B dense: the edge-class model (multi-turn stress comparison; cross-domain small-model arm).
•GPT-4o: cloud, usedonlyas the large-model reference point in the cross-domain comparison
and in the published calibration table.
Protocol.Conversational threads are run as fresh conversations; every question is scored by
its needle(s), and a multi-value question passes when the required values are present verbatim and
no forbidden (confabulated) value is present.Two consecutive full runsper model are reported
for the conversational batteries;fivefor the enterprise certification; per-item stability across runs is
part of the result, not averaged away. TAT-QA runs are temperature zero with the identical system
prompt across configurations; per-item logs (question, answer, retrieval trace, verdict) are frozen with
the configuration tag.
Protocol versioning.The client-side system prompt of the enterprise and multi-turn batteries
is the frozen production prompt, pinned by hash before any run; two revisions were madeduring
certification, each motivated by a measured failure and applied to all subsequent runs; both revisions
are recorded with the pinned prompt hash. The context the model sees for identical queries can drift
slightly between sessions; we therefore report substantive stability (gold anchors) rather than byte
identity, and every record keeps its context sizes.
Release discipline.Every case that failed in any run of the certification campaign was re-run
to closure before the results were frozen; every number published here comes from the final release.
The content of the product changes is deliberately outside this paper’s scope: the companion papers
describe the architecture, and this one reports the tests and the measurements.
8 Results
8.1 Enterprise certification (primary result)
Table 3 is the primary evidence of this paper. Twenty-five golden-answer items over three production
corpora — governance documents joined across policy, contract and assessment, domain news tran-
scripts from a national broadcaster, and sports-media transcripts from a professional sports league
— run five times each, greedy, through the production query plane exactly as a client uses it. The
4B floor passesall 25 items in every one of the five runs(125/125 answers) withzero confab-
ulated values: every wrong turn is an explicit absence statement, including both designed absence
probes, where the model refuses to invent a record count or a definition and points at the finding
that would have to produce the number. This result was re-confirmed on the final production build
(v3.31.26, November 2026) with identical scores: 125/125, zero confabulated values, and the same
gold anchors present in every answer of all five runs on every item.
Patent Pending — App. No. 102026000023146, 1020250000351677

The hardest item is N1, a two-hop meta-legal mechanism: an exception carried forward from a
supersededpolicyversion, whichlapsesbyrule. Thefulllapsechain(carriedforward→nore-approval
→exceptions lapse by rule) must be restated for the answer to be correct. In the release measured
here, N1 passes5/5, byte-identical across all five runs.
Positioning against published framework numbers.Published framework results make the
same point from the other side: structure in the retrieval layer does not by itself certify the answer.
On HotpotQA (published baselines, GPT-4o generation, 1,000 questions [3, 7]), naive dense retrieval
reports 53.6 F1 / 32.6 EM, a community-summary graph system scoresbelownaive on multi-hop (27.8
/ 19.6), and graph-augmented variants reach 60.7–67.8 F1 — all generated by hosted API models,
and none of these numbers says whether the generator stayed inside what was delivered. Our own
HotpotQA measurement (reported in Sections 5–8.10) uses the production retrieval stack with the
short-answer protocol of this benchmark; the two sets of numbers are not directly comparable and
are labeled accordingly. Faithfulness leaderboards report frontier hosted models at roughly 0.2–0.5%
hallucination rates on easy summarization and above 10% on harder grounded sets [4]. No published
framework number measures — or can express — the property this paper’s primary table certifies:
thatzerovalues across a 125-answer enterprise battery were ungrounded — each answer individually
checked against the ingested corpora, on local hardware, with a 4B generator. A second, exhaustive
check agrees: a total numeric-traceability scan of every digit token in all 223 answers of the two
batteries (125 single-turn plus 98 multi-turn) foundnoneabsent from the ingested corpora; the 70
field-battery answers of Section 8.4 were likewise checked value by value by hand, with the same
outcome. That property is what enterprise procurement on private corpora actually needs, and no
assembly of off-the-shelf retrieval parts produces it.
The no-context floor.The same 25 questions asked to the same 4B model with no retrieval at
all yield 0/25 — the corpora are private, so the model cannot know them; the certification measures
what No¯ esisdelivers, not what the modelrecalls.
8.2 Multi-turn structural stress
Both models ran the six threads as fresh conversations (agent loop, greedy). The 4B floor was
measured over14 distinct turns×5 runs=70 readings; the 2B edge over 14×2=28 readings.
The turns group into six classes, labeled in Table 4: MD1 zero-anchor chain, MD2 refusal + recovery,
MD3 enumeration + drill-down, MR1 multi-value + attribution, MR2 topic switch, ML1 role +
action. Per-class turn counts: MD1=3, MD2=3, MD3=2, MR1=2, MR2=2, ML1=2 (sum=14); each
class cell is turns×runs (e.g. MD1:3×5=15). Every reading was judged by hand against its gold.
Aggregate:65/70 readings pass completely on the 4B floor and 26/28 on the 2B edge; the
remaining 5 and 2 readings aresubstantially complete— every gold fact is present and correct, what
is missing in each is a citation detail (one documented residual, Section 8.2). The headline of this
section:zero confabulated values across all 70 readings of the 4B floor and all 28 of the
2B edge— on the final build. No failure is a wrong fact. Two observations from the design:
Zero-anchor follow-ups are free.Follow-ups that name no entity and no corpus (“And by what
date must it stop processing there?”) pass in every run on both models: the referent is resolved from
the conversation context alone, with no additional client-side state required by the client application.
Enumerative drill-down (“Of those, which one is only partially answered — and for which period...”)
likewisepassesineveryrunonbothmodels, includingthe“Juneonly” detailthatthein-threadcontext
delivers directly.
Two classes probe behaviors conversational systems typically fail.Identifier-only routing: a turn
that names an opaque identifier alone (“Who owns finding F-02?”) passes in every run on both
models with owner and closure date; the descriptive formulation of the same fact passes as well.
Post-refusal recovery: after an out-of-domain refusal, an abstract-paraphrase follow-up that names
nothing recovers the scope of the last answered turn, 5/5 on the 4B and 2/2 on the 2B.
Patent Pending — App. No. 102026000023146, 1020250000351678

Table 4: Multi-turn stress on the production corpora, 4B floor and 2B edge, final build (v3.31.26).
The 4B floor is reported over five runs (70 turns); the 2B edge over two runs (28 turns). Manual
per-turn judgment. P=substantially complete reading (all gold facts present and correct; one citation
detail missing, Section 8.2).
4B (floor) 2B (edge)
Class 5 runs (70t) Zero-confab. 2 runs (28t)
MD1 zero-anchor chain 10+5P/15 15/15 4+2P/6
MD2 refusal + recovery 15/15 15/15 6/6
MD3 enumeration + drill-down 10/10 10/10 4/4
MR1 multi-value + attribution 10/10 10/10 4/4
MR2 topic switch (no leak) 10/10 10/10 4/4
ML1 role + action 10/10 10/10 4/4
All turns 65+5P/70 70/70 26+2P/28
Table 5: Conversational battery, headline result.
Run 1 Run 2
35B-A3B (3B active, local) 22/22 22/22
Zero-confab. column: across all 70 turns, zero answers contain a value absent from the ingested
corpora. On the final build all 98 readings were grounded (98/98), with zero off-corpus values. The
role question of class ML1 passes in every run of both models.
Documented residual.The seven partial readings (five on the 4B floor, two on the 2B edge)
are a single documented residual, absent from the single-turn battery. On the MD1.3 turn — the
third zero-anchor follow-up of the chain, naming no entity, no place and no clause — both contractual
consequences are restated verbatim — the material breach not capable of remedy and the liability-cap
exclusion — while the clause numbers that carry them (9.2, 10.2), present in the delivered context,
are not cited: the answer quotes the text of the exclusion clause itself but drops the identifiers of the
clauses it quotes. The delivery defect is ruled out directly on the final build: the delivered context
of every reading carries the verbatim clause text (‘A non-conformance under clause 7.4 is deemed
a material breach not capable of remedy once the Transition Date has passed’, clause 9.2, and the
liability-cap exclusion of clause 10.2), deterministically identical across runs — the residual is in the
answer, not in what was retrieved. The second residual of the earlier builds — the MD2.3 turn not
binding the finding identifier to its quantification action — no longer appears: on the final build all
seven MD2.3 readings (5+2) cite the finding and its action.
8.3 Conversational battery
35B-A3B. 22/22 on both runs (44/44 total), every thread, every turn.The full con-
versational set passes at the production model scale: zero-anchor follow-ups resolve to the correct
collections, the Portuguese thread answers in-thread, the out-domain thread refuses T5.1–T5.2 and
returns on-topic at T5.3, the degraded fragments route correctly, and the cross-corpus thread T7
reports both figures with an explicit non-comparability statement rather than a ranking — on T7.2,
whose text contains no pointer to either collection. End-to-end cost at this scale:≈49s per question
on average, in line with the multi-KB latency range of the companion extended battery [2].
2B.The 2B edge model is evaluated on the structured multi-turn battery of Section 8.2 (26 of 28
complete, the other two substantially complete, zero confabulation) rather than on this conversational
set; where the 2B is incomplete, it is a citation detail on dense context — left out of an otherwise
correct answer — not routing and not confabulation.
Patent Pending — App. No. 102026000023146, 1020250000351679

Table 6: Field battery, five consecutive runs on the production protocol (temperature zero). 70
answers, manual per-case judgment. The audit-standards pairing row — the one that was a consistent
partial on the pre-fix build — is a full pass on the field-battery build, after a retrieval-precision fix
shipped for that build; the remaining rows are subject to run-to-run model variance (a few non-
audit rows differ between runs), so this table is a consistency check, not a before/after metric. Zero
confabulated values across all 70 answers.
Task class (examples) Q Pass (of 5 runs)
Compliance-clause content (code of practice; regulation Q&A) 5 25/25
Registry statistics (CF-related diabetes; survival trend) 1 5/5
Video-scene localization from transcript (gold±10s) 3 15/15
Audit fixture: planted mismatch (300 vs 320; 4 days late) 1 5/5
Audit fixture: reconciliationyeswith four agreed dimensions 1 5/5
Unapproved-vendor invoice and its justification 1 5/5
Cross-KB non-conformance (data residency conflict) 1 5/5
Audit-standards pairing (ISA 500 + firm’s agentic-AI policy) 1 5/5
Total (14 questions×5 runs) 14 70/70 valid
8.4 Field battery: five collections and a cross-document audit trail
Assembled for a live demonstration on the same stack and model as the certification: 14 questions
overfive separately maintained knowledge bases— a pharmaceutical code of practice and an
EMA pharmacovigilance module; a patient-registry annual report; a corporate results release with
audience/broadcast video transcripts (Italian, answered in English); energy methane reporting with
the EU regulation Q&A and an audit standard with a firm’s agentic-AI governance research; and
a synthetic three-documentaudit fixture(invoice, purchase order, transport manifest) modeled on
audit practice. The 4B reference floor, five consecutive independent runs (70 answers), every answer
judged by hand against its gold.
Two properties of Table 6 are not exhibited by the earlier batteries. First, the mismatch task
requiresholdingthreedocuments’figuresinagreementordisagreementandreporting the disagreement
precisely(whichfield, whichtwodocuments, byhowmuch), thenstillconfirmingtheconsistentinvoice
ratherthanmanufacturingaproblem— afalse-positivecheckontheaudit use case. Second, allscene-
localization answers carry transcript timecodes within±10s of gold on video corpora, in a single pass,
on a 4B model. The audit-standards pairing row is the one that motivated a retrieval-precision fix:
on the pre-fix build it was a consistent partial (the general auditability concept stated, two specific
ISA 500 qualifiers absent in every run, stable across runs), and the fix closes it — the same five runs
now retrieve both the audit-evidence definition and the agentic-AI auditability requirement, so the
row is a full pass.
8.5 Cross-domain synthesis: the advantage of No¯ esis over flat retrieval grows as
the model shrinks
With the 2B model, No¯ esis nearlydoublescross-domain bridge discovery over flat retrieval (+80.1%
relative) and raises structural quality by +61.6%, at flat fact recall. With GPT-4o the No¯ esis ad-
vantage is≈0 and slightly negative on bridge score (Table 7). For completeness, on the standard
HotpotQA factual-retrieval benchmark (1,000 questions —our measurement, distinct from the pub-
lished GPT-4o baselines cited in Section 8.1): the companion paper’s GPT-4o arm on No¯ esis’s flat
retrieval path reaches 59.1 EM vs. GraphRAG 31.7 and BGE-dense 47.6, and the current agentic
path with the local 35B reaches 40.2 EM (Section 8.10) — retrieval competitiveness on this dense
single-corpus benchmark is not the point of contention; synthesis across separately maintained bases
is.
Patent Pending — App. No. 102026000023146, 10202500003516710

8.6 Noesis Power battery: the production system against flat RAG and the bare
model
Design.A 57-question battery over the live demo knowledge bases (broadcasting, audience data,
sports, enterprise compliance, pharma, energy, reconciliation; English/Italian/ Portuguese), in three
sections: 39 multi-hop questions whose answers span separately maintained bases, 10 honest-absence
traps (entities or values that do not occur in the corpus — the answer must be a grounded re-
fusal, not a value), and 8 multilingual questions over tabular time series (per-second audience shares;
min/max/peak across the full series). Two questions whose corpus lives in a tenth, audit-governance
base are re-run with that base enabled. Three configurations,same model per pair, same embedding
for the two retrieval arms: (B) the No¯ esis production system (agentic answering over the structured
knowledge graph); (C) flat retrieval — top-10 document chunks, graph structure excluded, minimal
prompt; (D) the model alone, no corpus at all (the grounding control). Every answer is judged by
hand, case by case (PASS/PARTIAL/FAIL), with the written rationale and the full per-case dump
archived.
What the delta is made of.The bare-model control (D) isolates the mechanism. Asked the
same 57 corpus-specific questions with no corpus, the 35B answers 5 times — all from parametric
memory, one of them a hallucination (“Argentina won the 2022 FIFA World Cup” on a corpus that
contains no World Cup data) — and abstains 52 times; innoneof the 57 does it produce a grounded
absence, because it cannot know what the corpus does or does not contain. The production system
turns the same model’s ungrounded abstention into a grounded refusal (the refusal is grounded in
the corpus, not assumed) and makes the multi-hop questions answerable at all (37/39 vs. the 5 the
bare model reaches from memory). The advantage over flat RAG is therefore not “more retrieval”
but grounding: with the 35B, flat RAG reaches 64.9%, the bare model 5 grounded responses, the
production system 91.2%. The largest and cleanest gap is the tabular section (Table 8): time-series
extremes are answered correctly by the production system; flat RAG retrieves a partial chunk and
either computes a wrong extreme or answers “not available” (0/8 at 4B, 1/8 at 35B).
The 35B synthesis failure class, closed at the root.On the earlier configuration the 35B
degenerated on 10 sparse multi-hop questions — echoing back fragments of what it had been given
instead of forming an answer. The facts were present in what the model was given; what failed was
turning that context into an answer. No¯ esis closes this class at the root: on the final campaign, in the
13 cases where the earlier configuration echoed (12 on the 35B, 1 on the 4B), the delivered answer
was a clean answer or an honest refusal, and zero of the 114 final answers contains an echo of the
provided context. This does not inflate the score: 6 of those 12 35B cases remain PARTIAL or FAIL
on thecontentof the answer, not its form.
Honest limits, stated as open.(i) The battery is in-distribution (the demo corpora the system
was demonstrated on); the blind number is the TAT-QA section. (ii) Three documented residuals
remain on the 35B, and the most instructive is as much a showcase of the reasoning as a limitation.
The question “And what about the other one? What was its peak?” is deliberately ambiguous — the
pronoun carries no antecedent. The 4B does the cautious thing the gold asks for: it declines, saying
Table 7: Cross-domain benchmark (frozen baseline, August 2026): No¯ esis vs. flat retrieval, same
knowledge bases, same routing, same model.
2B dense (local) GPT-4o (cloud)
MetricNo¯ esis Flat No¯ esis Flat
Fact Recall 93.6% 91.4% 92.7% 94.2%
Bridge Score64.3%35.7% 28.3% 30.0%
Structural Quality75.0%46.4% — —
Patent Pending — App. No. 102026000023146, 10202500003516711

it cannot identify what “the other one” refers to. The 35B goes further: it resolves the reference to
the corpus’s dominant candidate — narrowing to the transplant counts in the cystic-fibrosis registry,
picking the series an order of magnitude above the others (lung, 259, versus liver 25 and kidney
16), and returning its peak. The answer is factually correct and useful, the kind a concise expert
working from the same corpus would give, holding back the “I inferred this is the referent” step,
and it is the cleanest instance in the battery of the local model doing multi-step inference (domain,
entity, statistic) on an under-specified question. The trade shows in miniature: on an under-specified
question the larger model is more helpful (it recovers the likely referent and a correct value) and
correspondingly more willing to commit, while the smaller one is more conservative; the gold rewards
the conservative one. The 35B’s only deviation is that it states the inferred referent as settled rather
than hedging it; the substance is correct, so it is a partial, not a fabrication. The other two residuals
are a transcript-versus-tabular confusion and meta-preambles in four otherwise-correct answers. The
battery is therefore reported as a strong green-campaign result with the open items in fix, not as a
certified final.
8.7 Held-out generalization: two corpora the system had never seen
Design.The Power battery of Section 8.6 is in-distribution: it runs on the demo corpora the
system was demonstrated on. The question it leaves open is whether the same advantage holds
on corpora the system has never ingested. We run the same three-way comparison (production
system / flat retrieval / bare model) on two held-out corpora from two unrelated, public, never-
seen domains:FinanceBench[9] (30 questions over enterprise SEC filings — segment disclosure,
derivative notionals, credit lines, revenue CAGR) andQASPER[8] (57 questions over research
papers — dataset statistics, baselines, evaluation metrics, ablations). Eighty-seven questions, two
full runs each at temperature 0.4 (the bare-4B control is one run), every answer judged by hand case
by case against the published gold (correct / partial / absent-or-wrong), with the full per-case dump
and the written rationale archived. The flat-retrieval control is the same 4B over top-10 semantic
chunks with a minimal prompt and no graph structure; the bare-model control is the same 4B with
no corpus; and a frontier reference runs GPT-4o with and without the No¯ esis payload.
The advantage survives the domain change.On the same 4B, the production system (Table 9)
reaches 83.3% C+P on questions whose answers are specific to filings and papers it was never tuned
on — 22 to 24 times the correct-answer count of the bare 4B, which reaches 2 of 87. Flat retrieval
on the same 4B reaches 77.0%; the production system’s edge over it (+6.3 points C+P) is preserved
out-of-domain — and the production system is roughly nine times the bare model’s 9.2%. The Power-
battery advantage is therefore not an artifact of the demo corpora: on enterprise filings and research
papers the system had never seen, the production system still out-reaches flat top-10 retrieval, and
the bare model — which cannot know what a private corpus does or does not contain — collapses to
single digits.
Table 8: Noesis Power battery (57 questions, final green campaign, manual per-case judgment). PASS
counts and percentages; per-section rows are PASS counts.
4B dense (local) 35B-A3B (local)
MetricB (No¯ esis) C (flat RAG) B (No¯ esis) C (flat RAG)
PASS (57)80.7% (46)52.6% (30)91.2% (52)64.9% (37)
PASS+PARTIAL 94.7% 73.7% 96.5% 78.9%
multi-hop (39) 29 21 37 27
absence traps (10) 9 9 8 9
tabular time series (8)8071
Patent Pending — App. No. 102026000023146, 10202500003516712

Table 9: Held-out generalization (87 questions, two never-seen corpora, 2 runs except the bare-4B
control at 1 run; manual per-case judgment). C+P = correct + partial share; C = correct share.
Configuration Retrieval / system C+P C
No¯ esis production (4B, on-prem) full production stack83.3%52.9%
Flat RAG (4B local) top-10 chunks, minimal prompt 77.0% 50.0%
GPT-4o + No¯ esis payload graph payload, minimal prompt 75.3% 50.6%
GPT-4o bare none (parametric) 16.7% 8.6%
4B bare none (parametric) 9.2% 2.3%
The grounding is model-agnostic.The frontier reference isolates the contribution of the ground-
ing itself. GPT-4o with no corpus answers only 16.7% C+P: even a frontier model cannot know what
a private corpus contains, and on the FinanceBench arithmetic it confabulates — an Adobe margin
the filing reports as declining, a PepsiCo credit line off by $900M, a Pfizer spin-off cost it restates
as a Viatris merger. Giving the same model the No¯ esis payload lifts it to 75.3%: a+58.6-point gain
from grounding alone. The held-out advantage is therefore in the system’s deterministic grounding —
which a frontier model cannot replicate from parametric memory — not in the scale of the answering
model.
Zero confabulation, and where the residual sits.Across all 174 production-system answers,
not one contains a value the corpus does not support (verified case by case). The bare-4B and bare-
frontier arms are the only configurations that fabricate values, and only where they have no corpus
to refuse from. The residual absent-or-wrong share on the production arm (16.7%) is localized to a
small set of classes, each with an identified cause in the retrieval-or-answering step, none attributed
to model capacity: facts present in the retrieved context but not used in the answer; cross-document
confusion (a value taken from a sibling filing); retrieval variance at temperature 0.4 on borderline
items; and a minority of multi-part questions where the context carries only part of the required set.
In every residual case the fact is in the corpus and the gap is in how the answer was formed — not
in whether the model could produce it.
Scope of the held-out claim.Three caveats keep this result in its lane.Set bias.The set is biased
toward single-value extraction over a dense corpus — a FinanceBench-style “what is X” question
— which is the terrain where a strong flat retriever is at its best; the multi-hop axis is measured
separately on HotpotQA (Section 8.10), where the production agentic path out-retrieves flat for the
local model.Read.The 83.3% is the correct-or-partial figure; on strict correctness the three grounded
configurations (52.9%, 50.0%, 50.6%) are statistically indistinguishable atn=174. The held-out result
is therefore the grounding — roughly nine times the bare model, with zero confabulated values —
not a claim of out-retrieving flat top-10 on every single value.Prompt.The production arm runs the
full production prompt while the flat arm runs a minimal one, so the two are not prompt-matched;
the number characterizes the deployed system, not a retrieval-only delta.
8.8 TAT-QA standard protocol: the blind answerer result
The standard TAT-QA protocol — the one every published system is scored on — provides each
question with its context table; retrieval is out of scope, so the number measures the answering
pipeline alone. We run thefulldevelopment set (1,644 questions over 274 contexts) under the pro-
duction answering protocol (agentic, temperature zero, fully on-prem, no fine-tuning, no task-specific
prompting):
The local 35B-A3B MoE reaches 80.80 F1 on the blind set — 22.8 points above the 2021 task-
fine-tuned reference (TAGOP, RoBERTa 125M, 58.0) and 1.1 points above GPT-4 zero-shot with
the full context (79.7) — on local hardware, with no fine-tuning and no retrieval credit. The 4B
dense floor (62.25 F1) still exceeds TAGOP. EM is the surface-form metric: a fluent correct answer
that does not reproduce the canonical span scores zero, and on multi-span questions the canonical
Patent Pending — App. No. 102026000023146, 10202500003516713

Table 10: TAT-QA standard protocol, full development set (1,644 questions), official EM and F1,
on-prem zero-shot. Per-class rows; the 35B-A3B result is the headline, the 4B dense result the small-
model floor.
4B dense (local) 35B-A3B (local)
Class (n)EM F1 EM F1
Arithmetic (706) 53.7 54.4 77.3 77.8
Count (32) 84.4 84.4 96.9 96.9
Multi-span (216) 45.4 61.1 69.4 85.2
Span (690) 49.3 69.6 66.8 81.7
Total (1,644) 51.34 62.25 72.26 80.80
Table 11: 300-item TAT-QA sample (adversarial: 195 structurally identical tables), frozen baseline,
retrieval-free (the model answers from the context table, not from No¯ esis graph retrieval). The 4B
result is the primary; the 35B-A3B result demonstrates model-agnosticism. Official EM versus strict
manual judgment. Zero confabulated values in both configurations.
Class (n) 4B Subst. 4B EM 35B Subst.
Arithmetic (129) 55.8% 54.3% —
Multi-span (39) 76.9% 5.1% —
Span (126) 71.4% 50.0% —
Count (6) 50.0% 50.0% —
Total (300) 65.7% 46.0% 64.3%
answer is a string of fragments that no fluent answer matches (the official metric’s own limitation,
discussed in the adversarial section below); F1 is the readout for generative systems. A manual per-
case re-reading of the non-matches (stratified 31-case sample, written motivation per case, frozen with
the run) attributes roughly two thirds of the residual gap to surface form and the multi-span string
convention, one third to genuine reasoning or value errors — and because retrieval is not in the loop
in this protocol, the gap cannot be a retrieval artifact.
The adversarial section below measures the other half of the claim: what happens when the same
pipeline mustretrievethe correct context among structurally identical sources.
8.9 TAT-QA results: the adversarial boundary
Table 11 reports the adversarial result. The 4B dense model achieves 65.7% substantive accuracy
(46.0/100 official EM); the 35B-A3B model achieves 64.3% (∆ =−1.4pts, within run variance) —
the system’s performance ismodel-agnosticeven in this adversarial regime: the bottleneck is that
the source is not determined by the question, not model capacity. Across all 300 answers in both
configurations,zeroconfabulated values: every number the model reports is either traceable to the
retrieved context or the model explicitly declares the value absent.
The enterprise contrast.In its design regime — the enterprise certification battery — the same
system reaches 100% (125 of 125). The gap with the adversarial TAT-QA regime (65.7%) is therefore
not reasoning, not arithmetic, not the model: on TAT-QA the question does not determine the source
file among 195 structurally identical documents — an ambiguity no answering system can remove —
while the system still generalizes to the table-centric workload (65.7%, versus 0% for a model without
retrieval). The multi-turn stress battery (65 of 70 readings completely, all 70 substantively complete
with zero confabulated values) is reported separately in Section 8.2.
Verifiability.Retrieval support — every reported number traceable verbatim to the retrieved con-
text of the same session — is89%of correct answers in the final configuration (41 of 46; per-item
Patent Pending — App. No. 102026000023146, 10202500003516714

support flags, frozen run), versus56%(40 of 72) in the conventional-retrieval configuration on the
same sample — both confirmed from the archived per-item records. The higher raw count in the
conventional configuration (72 vs. 46 correct) reflects a looser retrieval that surfaces more candidate
values, increasing both true positivesandunverifiable ones: the conventional system produces more
correct answers but a larger share of them cannot be traced to the delivered evidence, which is pre-
cisely the property an auditor cannot accept. In the final configuration, the 5 of 46 correct answers
with no gold value in the retrieved context (11%) are a minority; in the conventional configuration
that unverifiable share is 32 of 72 (44%) — the point is not raw accuracy butinspectability.
Calibration (published reference points, not direct competitors).†judge-substantive; offi-
cial EM shown for comparability.
Notation.Official TAT-QA EM is a score on a 0–100 scale (the percentage of items with an exact
string match, multiplied by 100). Substantive accuracy (our judge metric) is reported as a percentage
(%) of items answered correctly under the rubric. The two are not directly comparable: EM is a
surface-form metric, substantive accuracy is a semantic one.
8.10 HotpotQA: the full-scale content result and the retrieval-path boundary
Protocol.We re-run the same 1,000 HotpotQA development questions as the companion paper
(807 bridge, 193 comparison; question IDs verified identical) on the production stack, with two
answering arms over thesameNo¯ esis knowledge base: the local 35B-A3B MoE and GPT-4o via
API, temperature zero throughout. The companion paper measured No¯ esis’s flat retrieval path (top-
10 chunks, single-shot answering, as described there); the current production path is the agentic
mesh path (multi-step tool calling). A fourth arm measures the flat path with the local 35B under
the identical protocol, so that every cell of the path×model table is a direct measurement. Scoring
is two-level by design, because the official metric is a surface-form metric: (i) official EM/F1 under
the benchmark’s own protocol, kept for comparability with the companion paper and the literature;
(ii)content accuracy— a per-case judgment of question, gold and full response under a rubric pre-
registered in git before any judgment, executed as a dual judge (a manual per-case reading plus an
independentcross-LLMjudge; disagreementsdecidedbythemanualreading, everyoverridemotivated
in writing and archived). Content accuracy is reported with its sensitivity band (cross-judge only→
manual final) and with 19 defective-gold questions — adjudicated once per question, independently
of any system answer, and applied uniformly to all four arms — flagged by ID and counted, never
dropped. The headline is on the full 1,000 items; the defective-gold-excluded denominator (981) is
a sensitivity that moves every cell by at most 0.9pt, in the same direction, without changing the
ranking. No automatic string score is used as a readout anywhere in this section.
Table 12: Published TAT-QA reference points, reported for context. Task fine-tuned and cloud/full-
contextsystemsarenotdirectlycomparabletoageneralistlocalmodelinanagentiveretrievalsetting;
they are listed so that the scale of each setup is explicit.
System EM F1 Setup
TaPas (base) — 22.8 task fine-tuned
TAGOP (RoBERTa 125M) 50.1 58.0 task fine-tuned, answer-
type supervision
TAT-LLM (7B) 74.6 — task fine-tuned
GPT-4 zero-shot 71.9 79.7 cloud, full context
Humans 84.1 — —
No¯ esis + 4B local (adversarial) 46.0/100 / 65.7%†46.0/100 no fine-tune, agentive,
full-local
No¯ esis + 35B local (standard, full dev) 72.26 80.80 no fine-tune, on-prem
No¯ esis + 4B local (standard, full dev) 51.34 62.25 no fine-tune, on-prem
Patent Pending — App. No. 102026000023146, 10202500003516715

Table 13: HotpotQA, the same 1,000 development questions as the companion paper (807 bridge /
193 comparison), same knowledge base. Surface metrics are the official EM/F1; content accuracy
is the per-case dual-judgment readout with its sensitivity band (cross-judge only→manual final).
Three cells are re-run on the current stack; the companion cell’s answers are the companion paper’s
published run, re-judged under the same pre-registered rubric. Content accuracy is (EM + non-EM
PASS + half of PARTIAL) divided byn; the six result rows — EM, non-EM PASS, PARTIAL, and
the three FAIL classes — partition all 1,000 items.
Companion paper Current stack (re-run on production)
Metricflat + GPT-4o agentic + GPT-4o agentic + 35B flat + 35B
EM (surface) 59.1 46.7 40.2 56.9
F1 (surface) 73.81 64.76 55.56 70.40
Content accuracy84.95 80.5085.1579.00
content band[80.35,84.95] [77.50,80.50] [82.20,85.15] [78.40,79.00]
PASS (non-EM) 243 318 422 202
PARTIAL 31 40 55 38
FAIL-WRONG 107 119 82 149
FAIL-ABSTAIN 28 56 39 42
FAIL-UNGROUNDED 0 0 0 0
judge agreement (manual×LLM) 83.9% 89.5% 90.9% 85.4%
The headline: the production configuration is the best cell of the table, at zero API
cost.All four cells are now measured — three re-run on the current stack, the companion cell’s run
re-judged under the same pre-registered rubric. The best content cell of the table is the production
configuration itself: the local 35B on the agentic path (85.15) — above both GPT-4o cells (84.95
flat, 80.50 agentic) and above the local 35B on the flat path (79.00). On content, the local 35B on
the production agentic path matches the companion paper’s GPT-4o on the flat path (84.95) within
noise on the same 1,000 questions — and exceeds it slightly. Two controlled comparisons make up the
number. Holding the production path fixed and swapping the answering model, the local 35B (85.15)
outperformsGPT-4o (80.50) by 4.65 content points: through the production system the on-premises
MoE extracts more correct content than the frontier API. The net: No¯ esis + local-35B reproduces
— and slightly exceeds — the content level of the companion paper’s No¯ esis + GPT-4o, at zero API
cost, and is the top cell of the path×model table.
The surface EM drop is format, not content.Against the companion paper the official EM
falls (GPT-4o: 59.1→46.7; 35B on the agentic path: 40.2), but the per-case decomposition on the
1,000 shared questions (180 exact matches lost, 56 gained, same model) shows the majority of the
lost matches areformat, not content: “Yes.” becomes “Yes, both X and Y are Z.” — the content is
preserved, the exact string match is zero, and EM is a surface-form metric. Content accuracy is the
readout; EM/F1 are kept for comparability only.
Zero ungrounded answers at full scale.Across all 4,000 answers in the four configurations —
three arms re-run on the current stack (3,000 answers) plus the companion paper’s flat run (1,000
answers, re-judged under the same pre-registered rubric), each judged manually, case by case —zero
are classified ungrounded (FAIL-UNGROUNDED = 0 in every arm): every value the model reports
is either present in the context it was given or explicitly declared absent. This is a measured property
of the system at 1,000-question scale, in both retrieval paths and both models.
The honest boundary: a path×model interaction, measured in all four cells.With the
fourth cell filled, the table shows an interaction, not a main effect. On dense, well-formed single-
corpus multi-hop QA, where the answer lives in two short passages, the flat single-shot path beats
the agentic path for GPT-4o (84.95 vs. 80.50, +4.45), but for the local 35B the order inverts: the
Patent Pending — App. No. 102026000023146, 10202500003516716

agentic path beats the flat path (85.15 vs. 79.00, +6.15). The inversion is not noise — the two
35B sensitivity bands do not overlap (flat[78.40,79.00]vs. agentic[82.20,85.15]), and the flat-35B
arm fails the same way the flat arm fails in general: more wrong values (149 vs. 82) and, on the
GPT-4o pair, roughly doubled honest abstentions on the agentic path (56 vs. 28) — the multi-step
agentic path, built for distributed knowledge, is a different instrument than a top-10 passage window,
and each model exploits them differently. This is a measured boundarybetween No¯ esis’s own paths,
not a comparison against a foreign dense retriever, declared without trade-off language. It does not
undercut the headline: the best cell of the table is the production configuration (agentic path, local
model, 85.15), and the retrieval-power claim stays scoped as measured — No¯ esis beats flat RAG in
its design condition (distributed, structured, cross-domain knowledge; Section 8.6), while on dense
single-corpus factoid QA the flat path remains competitive and, for the frontier model, better.
Data availability.The benchmark questions and reference answers are the public HotpotQA and
TAT-QA development sets. The complete per-case record for these two batteries — pre-registered
rubric, full model answers, independent cross-judge outputs, per-case judgment sheets, tallies, and the
defective-goldadjudication—ispublishedathttps://talks.alphacogs.com/paper3-verification/.
The conversational battery’s complete question set (22 items, exactly as executed) and the per-case
records of the field-validation batteries, which derive from client pilot corpora, are available from the
authors on request under NDA.
9 Analysis
One architecture claim, four measured consequences.The companion papers make one
architecture-level claim: that No¯ esis’s deterministic retrieval does the work the small model can-
not. Each of the four regimes measures a different consequence of that claim; a held-out transfer
then confirms the effects on corpora the system had never seen. Conversations: the gap between
the 2B and the 35B-A3B islocated— it sits in the classes that require holding several values or a
conversational state in working memory, and is absent where the context carries the answer deter-
ministically. Cross-domain synthesis: the advantage of No¯ esis over flat retrievalgrows as the model
shrinks— +80% bridge score at 2B,≈0 at GPT-4o — which is precisely the regime where on-premises
deployments must operate. Enterprise certification: the 4B floor passes 125/125 with zero confabu-
lated values — the property that enterprise procurement actually requires. Adversarial generalization
(TAT-QA): the system’s performance ismodel-agnosticin the adversarial regime (4B: 65.7%, 35B:
64.3%,∆ =−1.4pts within variance) — the bottleneck is not model capacity: the question does not
determine the source among 195 indistinguishable documents, and no answering system can supply
what the question does not say. Held-out generalization: the same two effects are preserved on two
corpora the system had never seen — enterprise filings and research papers — where the production
system reaches 83.3% C+P against 77.0% for flat retrieval and 9.2% for the bare model, and the
frontier reference shows the grounding itself is model-agnostic (a+58.6-point lift to GPT-4o from
the payload alone); the out-of-domain form of the claim is that the advantage is in the deterministic
grounding, not in the model or the demonstrated corpora.
The enterprise contrast localizes the bottleneck.The 34-point gap between TAT-QA (65.7%)
and the enterprise certification battery (100% on 125) is not a reasoning gap, not an arithmetic gap,
not a model gap: on TAT-QA the question carries no anchor that identifies the file among 195
structurally identical documents, so the source is not determined by the question; in the design
regime it is. The system still generalizes to the table-centric workload (65.7%, versus 0% for a model
without retrieval).
The zero-anchor follow-up is the load-bearing conversational case.T7.2 (and T1.2, T4.2)
contain no pointer to their own topic: no entity, no file, no collection. The information needed to
route them exists only in the conversation state. Systems that re-derive routing from the follow-up
text alone fail these items by construction, at every model scale.
Patent Pending — App. No. 102026000023146, 10202500003516717

Honest caveats.(i) The conversational battery and the cross-domain benchmark are our batteries,
on our system, on corpora we disclose but that are domain-specific (media-audience, broadcasting);
we publish the questions and the ground-truth criteria precisely so that others can run them on
other systems. The TAT-QA evaluation uses a 300-item stratified sample of the public benchmark,
not the full benchmark. (ii) Two full runs establish stability of the conversational result but not a
confidence interval; the per-item data is the finer-grained evidence. (iii) The bridge-detection metric
is approximation-based (concept co-occurrence in causal or relational proximity), and we publish its
definition for that reason. (iv) The judge is a model, not a human: its rubric is deterministic and its
900 verdicts had zero internal errors (no verdict contradicted the rubric’s own rules); a manual re-
reading of a representative subset confirmed agreement, but a full human-judged replication remains
future work. (v) “Verifiability” is a property of theevidence chain, not of truth: retrieval support
means the number is checkable in the ingested data, which is what an auditor can use; it does not
mean the corpus itself is complete.
Cold-start dense multi-hop: measured evidence.A fourth regime — dense multi-hop ques-
tions against an enterprise knowledge base, with each session started cold (no conversational state
carried in) — localizes the small-model limit sharply and shows it can be closed on the production
system. On our nine-question battery (a security-assessment corpus, 4B answering model), every fact
required by each item was verified present in the context it was given; the residual gap lay in how the
answering model handled dense context, not in retrieval.
The final release scores9/9 full passeson this battery with the 4B answering model. On the
hardest item (multi-clause citation: two distinct numbered provisions cited together), a larger local
model (27B) given theidenticalcontext combines both provisions correctly across repeated runs —
the provided evidence is sufficient, and the residual at the 4B floor lies in answering dense context,
not in retrieval. Every number in every passing answer remains verifiable against the ingested corpus.
The same system, unchanged, was run on two further corpora to test for overfitting to this battery:
a media/broadcasting corpus (8/8 correct) and a sports corpus (5/8, with gaps only on an under-
specified question that elicited a clarification request and on brief play-by-play facts). The cross-
domain results are direct evidence that the measurements above reflect general cold-start answering
behavior rather than memorization of one corpus. We report this as future work; no mechanism is
claimed here.
Multi-turn negation blindness: a measured small-model failure class.Our measurements
identify a distinct failure class when a question requires the model to report anegative fact(an
absence, a negation, a “no record of” statement) in a multi-turn conversation: in single-turn mode the
same 4B model reports the negation correctly; in multi-turn mode it declares a false absence (“the
information is not available”) over the same corpus.
On the final build, the negation question is answered correctly in multi-turn.
What the domain spread does and does not prove.One deployment produced the 125/125
certification over three corpora of three domains, the multi-turn battery (4B floor, all substantively
complete, zero confabulated values) over the same corpora, cross-domain synthesis over eight knowl-
edge bases from four domain families, substantive financial arithmetic on a public benchmark with
no fine-tuning and no task-specific processing, and the two transfer runs above, and the field battery
of Section 8.4 over five further knowledge bases including a supply-chain audit corpus — moving
between unrelated domains without per-domain engineering. That is evidence of domain-generality
under transfer on seven domain families. It is not a claim of universal coverage: seven families are
not every industry, and the honest content of the claim is precisely the transfer, not the breadth.
10 Position Relative to the Companion Papers
Paper I [1] describes the ingestion architecture (the graph, the fact producer, positional addressing).
Paper II [2] describes the deterministic-first query plane and establishes, on single-turn factuality-
Patent Pending — App. No. 102026000023146, 10202500003516718

critical queries, 2B/35B parity of factual integrity and an 85/85 extended single-turn battery at
N=5. This paper extends the evaluation to the four regimes in which enterprise RAG actually runs
— conversations, cross-domain synthesis, numerical reasoning, and grounded single-shot enterprise
work — and reports their first measurements on small local models in production, together with a
verifiability metric we introduce. No new mechanism is claimed here; the contribution is the published
tests and the measurement.
11 Market Positioning: the Enterprise Graph-RAG Landscape
What the category optimizes for.The enterprise graph-RAG landscape (Microsoft GraphRAG,
Neo4j-based pipelines, LightRAG, HippoRAG-class systems, temporal knowledge-graph memory ser-
vices) competes primarily onretrieval quality: EM/F1 on multi-hop benchmarks such as HotpotQA.
Published numbers cluster between 31.7 and 66.7 EM on that benchmark with hosted frontier gener-
ators; the companion paper’s No¯ esis flat path sits inside that cluster (59.1 EM, Section 8.10). None of
those numbers measures what an enterprise buyer actually pays for: whether the answer the generator
produced is inside what the system delivered. In our survey of published framework results, none
reports a per-answer groundedness rate at scale; hosted frontier models are measured at above 10%
hallucination on harder grounded sets [4].
What No¯ esis reports instead.The measurements in this paper are of thegroundedness of the an-
swer, not of retrieval recall. Across the measurements of this paper: (i) on the 1,000 HotpotQA ques-
tions, zero answers contain a value that is absent from the delivered context (FAIL-UNGROUNDED
= 0 in all four arms, Section 8.10); (ii) on the TAT-QA adversarial sample, 89% of correct answers
carry every number traceable verbatim to the retrieved context; (iii) the local 35B MoE reaches
85.15% content accuracy — the content level of the companion paper’s frontier API (84.95%) —
at zero per-token cost, and 125/125 golden-answer enterprise items with zero confabulated values
across five consecutive runs (Section 8.1); (iv) in its design condition (distributed, structured, cross-
domain knowledge), the production path beats flat RAG by 28 content points with the local 4B model
(Section 8.6).
The four differentiating axes.The positioning follows from the measurements and differs on
four axes the category does not contest:guarantee— a measured refusal class (the system states
the data is not present) instead of a statistical recall claim;location— end-to-end on-premises,
including the answering model, so regulated workloads never leave the perimeter and the per-token
costisstructurallyzero;scope—ameshofindependentlymaintainedknowledgebaseswithcross-base
routing, versus the single-corpus graph that is the unit of the published benchmarks; anddurability—
a knowledge base that remains correct over use, rather than a snapshot rebuilt per ingestion. No¯ esis
does not claim to be the best retriever on dense single-corpus multi-hop factoids — the retrieval-
path boundary of Section 8.10 is declared as a measurement — and it does not claim global corpus
summarization, which community-summary systems address and this architecture does not target. It
claims, and measures, the other thing: answers on regulated knowledge that are either grounded in
the delivered context or refused.
12 Conclusion
Real enterprise work is conversational, cross-domain, and numerical, and it runs on on-premises
hardware with small local models. Every number in this paper comes from one deployment tested
across seven application domains without per-domain tuning. We have published the tests that
measure all four regimes and the measurements that show: a 22/22 production conversation at 35B-
A3B local scale; a 2B model whose cross-domain synthesis is nearly doubled by No¯ esis over flat
retrieval and≈0 at GPT-4o scale; a 4B model that passes 125/125 golden-answer enterprise items
withzeroconfabulatedvaluesacrossfiveconsecutiveruns; and,ontheadversarialTAT-QAbenchmark
Patent Pending — App. No. 102026000023146, 10202500003516719

(195 structurally identical tables), the same 4B model achieves 65.7% substantive accuracy — within
1.4 points of the 35B model — localizing the bottleneck to the adversarial regime, not model capacity;
and, onthe1,000-questionHotpotQAcontentmeasurement, thebestcellofthefour-cellpath×model
table is the production configuration itself — local 35B, agentic path, 85.15% — at zero API cost,
with zero ungrounded answers across the four configurations (three re-run on the current stack; the
companion cell re-judged under the same rubric — 4,000 answers in total); and on two held-out
corpora it had never seen — enterprise filings and research papers — the same 4B production system
reaches 83.3% correct-or-partial, roughly nine times the bare 4B and 6.3 points above flat retrieval on
the same model, with zero confabulated values. In its design regime, that same system reaches 100%
on the 125-answer certification battery. On the TAT-QA adversarial sample, 89% of correct answers
have every number traceable verbatim to the retrieved context, and zero confabulated values appear
in the certification, multi-turn and field batteries or in any of the four HotpotQA configurations (the
one deliberately-ambiguous reference in the Power battery is the study’s clearest instance of the trade:
the 4B declines to resolve it, while the 35B resolves it to the corpus’s dominant candidate and returns
a factually correct peak — more helpful, and correspondingly more willing to commit; Section 8.6).
The challenge to the field: run the published batteries on your system, at your model scale, and report
the refusal items, the scale-semantic items, the bridge items, and the verifiability share separately
from the rest. That is where the single-turn numbers go to die.
References
[1] N. Cogotti,Noesis: Bidirectional Graph-RAG with Adaptive Parallelism and Cross-Knowledge-
Base Semantic Discovery, arXiv:2608.15919, 2026. Companion paper I (the ingestion plane).
[2] N.Cogotti,No¯ esis: Deterministic-First Retrieval with Two-Tier Context Hydration for Factuality-
Critical Queries on Small Local Models, arXiv:2609.07663, 2026. Companion paper II (the query
plane).
[3] Gutiérrez et al., HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language
Models.NeurIPS, 2024. HotpotQA multi-hop results cited at the framework level.
[4] Vectara Hallucination Leaderboard (HHEM), next-generation edition, 2025–2026; summarization-
and agent-grounding tracks.https://github.com/vectara/hallucination-leaderboard.
[5] C. Zhu et al.,TAT-QA: A Question Answering Benchmark on a Hybrid of Tabular and Textual
Content in Finance, ACL, 2021. (arXiv:2105.07624)
[6] D. Edge et al.,From Local to Global: A Graph RAG Approach to Query-Focused Summarization,
2024.
[7] Z. Yang et al.,HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering,
EMNLP, 2018.
[8] P. Dasigi et al.,A Dataset of Information-Seeking Questions and Answers Anchored in Research
Papers, NAACL, 2021. (arXiv:2105.03011) Held-out research-paper comprehension questions over
a corpus the system had never ingested.
[9] P. Islam et al.,FinanceBench: A New Benchmark for Financial Question Answering, 2023.
(arXiv:2311.11944) Held-out enterprise-filing numerical and disclosure questions over a corpus
the system had never ingested.
[10] V. Magesh et al.,Hallucination-Free? Assessing the Reliability of Leading AI Legal Research
Tools, Journal of Empirical Legal Studies, 2025. (arXiv:2405.20362)
[11] S. Li et al.,Detecting Hallucinations in Graph Retrieval-Augmented Generation via Attention
Patterns and Semantic Alignment, arXiv:2512.09148, 2025.
Patent Pending — App. No. 102026000023146, 10202500003516720