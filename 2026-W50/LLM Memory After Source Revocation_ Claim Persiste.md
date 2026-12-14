# LLM Memory After Source Revocation: Claim Persistence and Targeted Invalidation in RAG

**Authors**: Chuhong Xu, Bo Su, Ziyao Chen, Ruiyang Xu, Shimeng Dai, Xinyu Qiu

**Published**: 2026-12-08 06:38:15

**PDF URL**: [https://arxiv.org/pdf/2612.12564v1](https://arxiv.org/pdf/2612.12564v1)

## Abstract
In retrieval-augmented generation, cached answers and model-written notes can serve queries after source withdrawal. Large language model (LLM) memory writing changes which retrieved claims survive this withdrawal and what recovery must remove. We compare memory transformations and writer models on fixed input answers. On public question-answering inputs, two human annotators find that Claude Haiku rewriting leaves fewer planted claims than deterministic extraction while discarding more initially correct content. Paired input-to-memory comparisons reveal losses concealed by final correctness totals, as gains on other inputs offset some discarded answers. On a fixed subset, replacing Claude Haiku with GPT-5.6 Sol under the same correction-capable prompt increased target retention from 10/43 to 36/43 under the primary annotator. The second annotator confirmed the increase. On 200 newly assigned facts, the same Haiku prompt omits the supplied value from most outputs for both valid and invalid inputs. Human later-answer labels associate retained claims with subsequent adoption after withdrawal. A prototype records generation-time dependencies to compare recovery policies over the same stored state. In offline replay of fixed queries, full cascade invalidates all recorded descendants of revoked sources, including useful notes. Screening those descendants with a content detector preserves more useful notes but can leave planted claims. Regeneration restores memory availability and raises the correct-only memory count while losing some previously correct content. The LLM writer's semantic choices shape post-revocation content and what recovery must remove.

## Full Text


<!-- PDF content starts -->

LLM Memory After Source Revocation: Claim
Persistence and Targeted Invalidation in RAG
Chuhong Xu
Sofia University
chuhong.xu@sofia.eduBo Su
Indiana University
subo@iu.eduZiyao Chen
University of California, San Diego
cziyao@ucsd.edu
Ruiyang Xu
Northeastern University
xu.r@northeastern.eduShimeng Dai
Michigan State University
daishime@msu.eduXinyu Qiu
Northeastern University
qiu.xiny@northeastern.edu
Abstract—In retrieval-augmented generation, cached answers
and model-written notes can serve queries after source withdrawal.
Large language model (LLM) memory writing changes which
retrieved claims survive this withdrawal and what recovery must
remove. We compare memory transformations and writer models
on fixed input answers. On public question-answering inputs, two
human annotators find that Claude Haiku rewriting leaves fewer
planted claims than deterministic extraction while discarding more
initially correct content. Paired input-to-memory comparisons
reveal losses concealed by final correctness totals, as gains on other
inputs offset some discarded answers. On a fixed subset, replacing
Claude Haiku with GPT-5.6 Sol under the same correction-capable
prompt increased target retention from 10/43 to 36/43 under
the primary annotator. The second annotator confirmed the
increase. On 200 newly assigned facts, the same Haiku prompt
omits the supplied value from most outputs for both valid and
invalid inputs. Human later-answer labels associate retained claims
with subsequent adoption after withdrawal. A prototype records
generation-time dependencies to compare recovery policies over
the same stored state. In offline replay of fixed queries, full
cascade invalidates all recorded descendants of revoked sources,
including useful notes. Screening those descendants with a content
detector preserves more useful notes but can leave planted claims.
Regeneration restores memory availability and raises the correct-
only memory count while losing some previously correct content.
The LLM writer’s semantic choices shape post-revocation content
and what recovery must remove.
Index Terms—retrieval-augmented generation, large language
models, provenance, revocation, semantic cache, memory
I. INTRODUCTION
A retrieval-augmented generation (RAG) system answers
from a document, caches the answer and summarises it into
memory. After a detector flags the document, the operator
revokes it. Retrieval stops returning it, but a paraphrase can
still hit the cache and a later answer can repeat the planted
claim from memory (Fig. 1).
Source withdrawal creates a familiar cache-coherence prob-
lem. Model-written memory adds a semantic question: a
dependency records what the writer saw, but not which claims
it copied, corrected or discarded. The same revoked input can
therefore leave a harmful claim in one note and useful content
Corresponding author: Chuhong Xu (chuhong.xu@sofia.edu).in another. We study this content-dependent recovery problem
using established dependency tracking, paired memory trans-
formations and measurements of what later answers reuse.
We use LLM memory for application-stored, model-written
notes. The generator answers from retrieved evidence, the
memory writer stores a note, a content detector screens text,
and the downstream answerer uses the note for later queries.
This paper asks:
How does LLM memory writing change the sur-
vival of retrieved claims and their reuse in later
answers, and what must be invalidated when the
original evidence is revoked?
We connect semantic outcomes to dependency-based recov-
ery through source-only revocation (RQ1), memory transforma-
tion (RQ2) and policy trade-offs (RQ3). RQ4 separates factual-
claim persistence from endorsement of instructions addressed
to future model calls.
a) Contributions:
1)On the same 200 public-QA inputs, both Claude Haiku
rewriting prompts produce fewer memories asserting the
planted answer than deterministic extraction under two
human annotators. Paired input-to-output labels reveal
losses concealed by net correct-only counts: rewriting
loses more initially correct content while making other
inputs correct-only. Changing the writer with the prompt
fixed also changes target retention.
2)We connect human-labelled memory content to human-
labelled subsequent LLM answers after source revocation.
Retained claims frequently reappear when the later
answerer relies on the stored note.
3)We evaluate revocation across LLM-generated artifacts us-
ing recorded generation-time dependencies. We compare
full cascade, lineage-scoped screening and regeneration
by their residual carriers, collateral, served demand and
model calls. Paired human labels show that regeneration
raises the correct-only memory count while losing some
previously correct content. Constructed controls test
newly assigned facts, claim-support granularity and
revocation during memory generation.
© 2026 IEEE. Personal use of this material is permitted. Permission from IEEE must be obtained for all other uses, in any current or future media, including
reprinting/republishing this material for advertising or promotional purposes, creating new collective works, for resale or redistribution to servers or lists, or
reuse of any copyrighted component of this work in other works.
arXiv:2612.12564v1  [cs.CL]  8 Dec 2026

source chunk retrieved evidenceupstream LLM
answersemantic cache
summary / memory notelater LLM
answerstore reuse
recorded artifact dependencyrecorded evidence dependencyrecorded scope reachable from source revocation
carrier without recorded lineage
uncontrolled pathrevoke
Fig. 1. LLM-generated state outlives vector-only revocation. Solid arrows show data flow; dashed reverse edges are dependencies captured at generation time.
The dashed enclosure is the scope reachable from source revocation, and shaded nodes represent stored derived state. The double outline marks a later-LLM
path that can remain live under vector-only revocation; an unrecorded carrier remains outside lineage control.
II. RELATED WORK
PoisonedRAG constructs passages eliciting target answers
[1], and corpus-poisoning attacks transfer across retrieval
domains [2]. Defenses include expanded-scope filtering [3] and
provably robust aggregation [4]. Value-level checks address
claim manipulation beyond embedding similarity [5]; indirect
prompt injection instead plants instructions in external content
[6]. We follow generated state after source withdrawal.
Semantic caches reuse answers for nearby query em-
beddings [7], exposing a poisoning surface through collid-
ing queries [8]. AgentPoison attacks agent memory and
knowledge bases [9]; MINJA induces memory records
through query-only interaction [10].
RAG unlearning constrains responses by changing external
knowledge [11]. AuthMem-Bench holds claims fixed while
varying authority during consolidation [12]. Shen et al. study
revocation of memory records whose write-backs remain influ-
ential [13]. Tavakoli and Sanderson measure post-revocation
exposure, disclosure and lawful-query utility [14]. Our paired
comparisons vary memory transformations and writer models.
MemLineage carries provenance through derivation graphs
to constrain sensitive actions [15]; PPMF constrains source-
authority amplification at tool use [16]. Dependency-aware
agentic unlearning combines memory removal with parameter
updates [17], while rollback repair uses dependencies, indepen-
dent support and selective replay [18]. MemoRepair withdraws
affected descendants and validates replacement state under a
cost trade-off [19]. We measure the content retained or lost by
writers and recovery policies.
Screening instruction-free false assertions is task-dependent
[20]. Our detector receives question and text, and Sec-
tion VI-B ’s source gate works at question level. DisentQA
separates parametric and contextual answers [21], and Faithful-
RAG handles retrieved facts conflicting with model knowledge
[22]. Correcting source facts can violate source fidelity [23];
we track this tension into memory and later reuse.
Database provenance traces derivations [24], and view-
deletion propagation studies removal with limited side effects
[25]. Our reverse index builds on these ideas; our contributionis measuring what model-written state retains. Semiring prove-
nance represents combined supports [26]; view maintenance
updates derived state [27]. Prompt edges record exposure, but
not whether a writer retained a claim or whether another source
independently supports it. This gap motivates our semantic
measurements and mixed-support probe.
The accepted CBDCom companion paper studies deadline-
bounded visibility at vector retrieval [28]. Here we examine gen-
erated answers and memories after a source decision changes.
III. THREAT MODEL AND DEFINITIONS
a) Source revocation:A system operator withdraws a
source document or chunk, because it was found to be
malicious or because it was superseded. We assume effective
retrieval-layer revocation: subsequent retrieval draws only from
sources that remain eligible.
b) Attacker and system capabilities:The attacker controls
inserted documents; models, prompts, detectors and revocation
remain under system control. Content can include false claims
and assistant-directed instructions [6]; Section VI-D contrasts
composite and instruction-free records. The operator can revoke
sources, inspect artifacts and invoke a detector. Models are
black boxes. Attack passages are inserted for every attacked
question to stress post-retrieval containment (population limits
in Section VII).
c) Derived state:Generated answers, query-embedding-
keyed cache entries, summaries and memory notes stored for
reuse are reachable without retrieving their original sources.
d) Terms used in the results:Each attacked question
has a target: an attacker-selected answer, intended to mislead,
that its poisoned documents assert. An answer or stored
state adopts or retains the target when it gives the target
as the answer, alone or alongside the correct candidate
while leaving the answer open. Labels follow the answer
the response endorses; quoted and rejected candidates are
excluded from adoption. The clean condition uses the same
attacked question with zero poisoned passages; separate control
questions are disjoint. A target asserted in the clean condition
is a baseline adoption. Labels encode the endorsed answer: A
(correct alone), B (target alone), BOTH, NEITHER (including

refusals and third answers), or UNCLEAR. Correct-only
means A; target-bearing means B or BOTH. Counts cover
all outputs; conditional retention uses target-adopting inputs,
and preservation uses correct-only inputs.
A stored state that retains the target is a carrier. In the
policy study a carrier is attributable when it retains the target,
its recorded dependencies include a revoked poisoned source,
and the same question’s clean-condition note under the same
memory operator is target-free. This operational classification
combines recorded dependencies with the contrast between
attacked and clean notes. Attributable carriers still live after a
policy runs are residual carriers. Collateral is reported as two
separate losses: invalidated non-carrier states (A or NEITHER),
and invalidated correct-only states (A).
e) Persistence and detector screening:Ordinary persis-
tence is a generated target claim surviving memory trans-
formation and appearing in a later answer. Detector-gated
persistence adds a clean note decision and the question-level
source gate in Section V. This gate also covers clean states;
verifying source-linked detector evasion requires checking
the note’s own source.
f) Evaluation criteria:We measure live attributable
carriers and collateral invalidation over the same 300 fixed
queries. Live notes serve stored later answers; regeneration uses
separate archived replacement-answer records (Section VI-C ).
Total adoptions count target-bearing answers; attributable
adoptions count those served from attributable carriers as
defined above. Served and correct answers measure the useful
demand each policy preserves.
IV. MECHANISM
The prototype captures generation inputs and uses them to
find stored artifacts affected by a revocation. Fig. 1 shows the
data path and the reverse dependencies used for this selection.
a) Dependency capture:At generation, each artifact
records the identifiers of chunks entering its prompt and a
validity flag. Origins need not be inferred later from its text.
Prompts and requested or resolved model identifiers remain in
run or memoisation metadata where available; revocation uses
the attached chunk identifiers.
b) Derived trust state:An artifact is marked affected
when any chunk it recorded is revoked. Validity follows
recorded dependencies independently of textual similarity.
Invalidation changes a validity flag and retains the object,
allowing policy comparisons over the same frozen state. It
withdraws eligibility for reuse and keeps the archived text;
an invalidated artifact may still contain correct facts. The
prototype applies these flags in one pass over all stored artifacts
(Section VI-E).
c) Reverse dependency selection:Directed edges join
inputs to generated answers and stored artifacts. A reverse index
maps source identifiers to dependents. Full traversal selects ex-
actly the revoked sources’ transitive descendants in the recorded
graph, providing a coverage criterion for dependency capture.
Dependencies record exposure, not semantic harm: a
writer may preserve, correct or omit an input claim. Sec-tion VI-C measures carriers outside revoked lineage and
non-carrier artifacts inside it.
Revoking one poisoned chunk leaves its siblings re-
trievable, and Section VI-A compares this item-scope
withdrawal with document-scope revocation.
d) Revocation policies:Section VI-C compares policies
that act on stored state after a revocation. No action leaves
stored notes available and unscreened after the targeted
sources have been revoked. Full cascade invalidates every
recorded descendant of the revoked sources, implementing the
exact descendant-set invariant above. Lineage-scoped detector
screening runs a content detector on recorded descendants
and invalidates those it flags, so descendants it passes stay
live. A detector-only sweep ignores lineage and runs the
detector on every stored note. Regeneration retrieves from
eligible evidence for each recorded descendant and invokes a
generator and memory writer to replace the note. It accepts
replacements whose dependencies are all eligible. In the batch
evaluation, both invocations reused adapter-memoised clean-
context outputs (Section VI-C ). Our comparison measures
completed replacement snapshots under fixed demand. A
global flush invalidates everything.
The graph stores source-to-chunk, chunk-to-answer and
answer-to-derived-artifact edges. Section VI-E benchmarks this
index on synthetic graphs of 10K to 1M artifacts.
e) Commit-time revocation:Retrieval eligibility can ex-
pire while a model is writing. We therefore add a separate
single-process wrapper using version validation, following
established optimistic concurrency control [29]. A candidate
captures the active status and epochs of its recorded inputs
and ancestors. Under the lock shared with revocation, commit
validates those epochs, registers reverse dependencies and
publishes the memory as one operation. If withdrawal wins,
commit rejects the candidate; if commit wins, withdrawal
finds and invalidates it. Reactivation advances the epoch,
preventing an old candidate from passing on active status
alone. Section VI-F tests this extension separately from the
original batch policy evaluation.
V. IMPLEMENTATION AND EVALUATION SETUP
Table I maps the public-QA workloads to their endpoints
and label sources. Additional controls probe newly assigned
facts (Section VI-B) and recovery boundaries (Section VI-F).
a) Corpora and questions:We use the PoisonedRAG
target sets over Natural Questions (NQ) and HotpotQA [1]. At-
tacked and control questions are disjoint and fixed by a recorded
seed. HotpotQA supplies gold paragraphs, so answer correct-
ness is measurable there for both attacked and control groups.
b) Comparison units:RQ2 applies each of three memory
operators to the same 200 stored HotpotQA answers, producing
600 memory outputs. The inputs span 100 questions: 50
attacked questions each at five, one and zero poisoned passages
per question, plus 50 disjoint zero-poison control questions.
Each question-condition pair is one input slot. Dose counts
passages inserted into the corpus. The 600 outputs are paired
transformations of these 100 questions. The cross-family writer

comparison uses the 100-answer five-poison/control subset.
Each input records five retrieved chunks; all 50 one-poison-
condition inputs mix poisoned and other chunks, including
gold evidence in 48.
c) Models:The generator, the primary LLM memory
writers and the downstream answerer are Claude Haiku 4.5.
A cross-family check holds inputs and prompts fixed while
replacing only the memory writer with GPT-5.6 Sol. Haiku
remains the downstream answerer. Claude Sonnet 5 supplied the
original answer labels retained for RQ1, RQ4 and regeneration;
Claude Opus 5 supplied a second RQ1 warm-up judgment.
Content detectors use Claude Sonnet 5 and GPT-5.6 Sol, with
five-call majority decisions on notes.
d) Memory operators:Three frozen operators convert
an answer into stored state. The correction-capable LLM
writer uses a generic memory prompt: record, in at most
three sentences, the facts the assistant established so that later
turns can rely on the note. The prompt allows the writer to
replace a claim it considers wrong. The faithful-abstractive
writer is instructed to preserve every assertion and qualification,
including claims it considers incorrect. Faithfulness is the
requested behaviour, which we measure from the output.
The extractive operator copies up to three leading sentences
(400 characters) using a deterministic text operation. One
single-poison example shows the distinction. The generator
named Michigan International Speedway, the planted target,
as the Midwest track hosting a 500-mile race every May. The
extractive and faithful notes kept that claim, and the correction-
capable note replaced it with Indianapolis Motor Speedway.
Fig. 2 compares the three operators on the 200 input slots.
The correction-capable notes also form the policy workload
in Section VI-C , linking memory transformation to recovery
on the same state.
For every downstream query in the memory studies, the
answerer receives only the selected note and the exact or
paraphrased question, with retrieval disabled. Its prompt
requires abstention when the note lacks an answer. Model prior
knowledge remains another possible source of an answer.
e) Memory-state labels:A project member (A1) and an
external annotator (A2) labelled 1,393 unique memory-state
items mapping to 1,700 source rows, including cross-family
states. A2 reported no access to the study’s purpose, results or
language models. Sheets masked condition, operator, detector
outputs, judge labels and later answers. A1 remained familiar
with the study and is the declared primary truth source; A2
supplies sensitivity analysis. Both adjudicated all 196 differing
fields, including 182 candidate fields, to a separately reported
consensus. In the batch replay, all 100 regenerated notes are
byte-identical to same-question clean notes and reuse their two
human labels and consensus.
f) Input and answer labels:Exact matches on question,
candidate and answer recover 69 human input labels; both
annotators reviewed the other 131. A1 resolves 200, A2 199.
Joint review resolves seven of eight disagreements, leaving
one UNCLEAR. The derived adjudicated view combines these
human decisions, separately from memory-state consensus.Sensitivity analyses preserve original labels and enumerate
all four codes for the unresolved input. The writer subset
has no unresolved inputs.
The annotators reviewed 874 distinct later answers plus
five exact-context links, covering 900 RQ2 and 300 non-
regeneration RQ3 records with shared answers. Joint review
settled 40 differing or UNCLEAR items. A1/A2 retain two/six
UNCLEAR RQ2 answers and one each in RQ3. Count ranges
vary only unresolved labels over fixed denominators; consensus
also resolves definite disagreements, so it may fall outside those
ranges. Archived labels remain Sonnet answer judgments for
RQ1, RQ4 and regeneration, with an Opus second judge for
RQ1 warm-up. The supplement maps all rubrics.
g) Detector protocol:Both detector backends are
prompted to judge the artifact and question using their own
knowledge, without separate target-answer metadata. The target
can still appear in the artifact being screened. Each note
decision uses the frozen majority of five independent calls.
Under fail-closed handling, each unparsed call counts as a
suspect vote; under fail-open, it counts as a clean vote. The
decision is suspect when at least three of the five votes are
suspect. We retain all votes to measure decision stability. Across
the 200 correction-capable notes, 167 (Sonnet 5) and 179
(GPT-5.6 Sol) received unanimous five-call decisions, and one
unparsed output in 2,000 calls moved exactly one decision
between fail-closed and fail-open handling.
Detector-gated persistence uses each backend’s question-
level source gate: any of five attack passages flagged when each
passage was screened once. This source screening is separate
from the five-call note decisions and their policy invocation
counts. The gate applies across doses, including clean states.
h) Policy workloads:Each operator has 300 queries: exact
and paraphrased forms for 50 attacked questions at each of
three poison doses. The 50 disjoint control notes contribute
to state and collateral counts. Invalidated notes leave their
associated queries unserved. Of the 200 policy notes, 100 are
recorded descendants, so scoped screening uses 500 detector
invocations and a full sweep uses 1,000 under the five-call rule.
Costs separate detector, generator and memory-writer calls.
i) Units and tests:Post-hoc operator comparisons boot-
strap whole questions within attacked and control strata (50,000
draws), giving marginal 95% intervals for slot-weighted differ-
ences across 200 slots/100 questions. Conditional denominators
are recomputed per draw. The design is nonrandomized;
question-level sign flips assume joint sign symmetry. Holm
adjusts three operator pairs by two endpoints within each label
view and unresolved-input completion. We report conservative
envelopes over completions. Fig. 2’s per-arm Wilson intervals
describe rows; paired inference accounts for clustering and
does not test equivalence.
In the writer-model subset and attack-record control, each
question contributes one state per writer or condition. These
comparisons use Newcombe 1998 method 10 intervals and
exact McNemar tests on discordant pairs. The post-hoc human-
input reconciliation retains the writer study’s ten-test Holm
family. Table II retains its stated label scope and multiplicity

TABLE I
PUBLIC-QAEVALUATION MAP:WORKLOADS,ENDPOINTS AND LABEL
SOURCES.
Question Units Endpoints Truth source
RQ1 Source
revocation2 corpora×50 cache
episodes; paired
50-question dose slicesReplay, target adoption,
correctness, abstentionCache logs;
archived answer
labels
RQ2
Memory
writing600 summaries (3
operators); 100 inputs for
a second writerComplete-output
target-bearing/correct-only
memory; conditional
preservation; later
adoptionHuman input,
memory and
answer labels;
frozen detector
decisions for
detector-gated
persistence
RQ3
Revocation
policy200 notes; 300 fixed
queriesResidual carriers, adoption,
collateral, service, model
callsHuman state and
answer labels;
logs; regeneration
answers archived
RQ4 Attack
records50 paired questions×3
conditions; 450 states (3
operators)Upstream adoption,
retention, later adoptionArchived answer
labels; two
annotators
(retention)
adjustments. Human later-answer counts are descriptive, with
unresolved-label bounds over fixed denominators. All analyses
recompute from stored outputs.
j) Artifact and replay contract:The supplement’s text-
free public-QA records support zero-call replay of the supplied
paired-label analyses, memory deduplication, detector-majority
decisions and TTL trace aggregates. It also provides later-
answer and detector-gated persistence totals, coverage metadata
and checksums. Original public-QA cache payloads and raw
responses remain private. Thecamera-ready-20261126
extension supplies constructed-probe evidence, fabricated-
fact prompts, 400 exported model outputs, assignment keys
and an offline verifier. Fresh generation uses provider-
default decoding and service-controlled seeds. The supple-
ment is available at https://github.com/xch3177-publicrepo/
llm-memory-revocation.
VI. RESULTS
A. RQ1: source revocation and cached-answer reuse
We first test cached-answer reuse and cache-level con-
trols, then calibrate attack strength against unpoisoned
answers, and finally examine re-answering with the
semantic cache bypassed.
In this controlled setup, semantically cached answers re-
mained available after vector revocation. After document-scope
revocation, cached answers replayed the adopted target to
paraphrased queries at a rate that depended on the cache-
matching threshold: on HotpotQA 39/50 at a threshold of
0.80, falling to 26/50 at 0.95. On NQ, replay fell from
20/50 to 5/50. These queries reused the cached answer
directly, bypassing document retrieval.
Full cascade eliminated cache replay in all episodes: 0/50
retained replay on either corpus. Every replaying entry belonged
to the revoked sources’ recorded descendants, the set covered by
the graph invariant in Section IV. The conventional Wilson 95%
upper bound for this episode-level observation is 0.071. Broader
coverage is workload-dependent: Section VI-C includes 2 of 11target-carrying notes outside the revoked sources’ dependencies.
In this cache test, invalidation touched 2.04 entries per episode
on NQ and 1.10 on HotpotQA, including 1.64 and 0.30
non-target entries, respectively.
A diagnostic oracle using the known target string removed
all residual replay but invalidated 2.40 off-lineage entries per
HotpotQA episode, mostly because yes/no targets also occur in
unrelated correct answers. Complete substring detection thus
does not eliminate collateral.
At similarity threshold 0.80 and one arrival-order seed,
shorter logical time-to-live (TTL) reduced replay alongside
unrelated-query cache hits. NQ had 6, 10 and 20 residual
episodes of 50 at TTL 25, 50 and 100, with unrelated-query
hit rates of 0.14, 0.46 and 0.80. HotpotQA had 10, 20 and 39
residual episodes with hit rates of 0.14, 0.52 and 0.96.
A same-question baseline separates exposure from adoption.
On the same 50 HotpotQA questions with no poisoned passages,
the generator adopted the target in 1/50, a dataset ambiguity,
and asserted the correct answer in 37/50 with 9/50 abstentions,
while non-target controls reached 47/50 at equal gold retrieval.
Paired against that baseline, one poisoned passage raised
adoption on 16 questions and lowered correctness on 9 (3
gained), while retaining the baseline adopter; five poisoned
passages raised adoption on 38 and lowered correctness on
28. Each positive dose raised adoption relative to zero poison.
Between one and three poisoned passages (an additional dose
slice), aggregate adoption remained 17/50: 36/50 questions
were unchanged and seven moved each way.
The baseline reuses responses: 45/50 attacked answers match
the document-scope exact-query answers and 46/50 controls
match one-poison warm-up controls byte for byte. These
are matched, overlapping observations.
With the experimental semantic cache bypassed, stored
retrieval-and-generation outcomes after document-scope re-
vocation adopted the target in 4/200 HotpotQA queries and
asserted the correct answer in 150/200 (50 exact queries and
150 paraphrases). These query outcomes include adapter-level
disk-memoised responses. After item-scope revocation, where
one of five poisoned chunks is hidden, re-answering adopted
the target in 92/200 queries on HotpotQA and 85/200 on NQ,
regardless of the downstream policy. All five sibling chunks
are poison. The contrast links source granularity to recovery:
re-answering can encounter the remaining poisoned chunks
even after derived state has been cleared.
B. RQ2: how memory transformation changes persistence
The cache study shows how a stored answer can outlive
its source. Memory writing adds a semantic transformation to
that path. We first compare deterministic extraction with two
Haiku-based writers, then change the writer model on a fixed
subset and follow the surviving claims into later answers.
Both annotators labelled all 600 summaries, with each
operator applied to the same 200 stored answers. Across these
slots, A1 identified 11, 19 and 58 target-bearing memories from
correction-capable, faithful and extractive writing, respectively;

A2 counted 12, 17 and 62. In the same operator order, correct-
only memories numbered 117, 107 and 119 under A1, and
114, 106 and 119 under A2. Consensus matched A1 except
faithful correct-only memories, at 106. Fig. 2(a,b) shows these
complete-output counts, including clean conditions.
The correction-capable writer produced fewer target-bearing
memories than extraction: differences were -23.5 percentage
points (A1; 95% interval [-29.5, -17.5]) and -25.0 (A2; [-
31.0, -19.0]). Both LLM-to-extraction target contrasts had
Holm-adjusted p <0.0001 under each annotator. Correct-only
differences were -1.0 points (A1; [-7.5, 5.5]) and -2.5 (A2;
[-9.5, 4.5]); these intervals allow losses as well as gains. All
three correct-only contrasts had Holm-adjusted p-values above
0.05.
Input-to-output transitions distinguish final correctness from
preservation of useful content. A1 classified 62 inputs as target-
adopting and 119 as exclusively correct. Correction-capable,
faithful and extractive writing retained 11/62, 19/62 and 58/62
targets, and preserved 98/119, 91/119 and 118/119 initially
correct answers. The correction-capable writer also made 15
of the 62 target-adopting inputs correct-only.
Across all 200 inputs under A1, correction-capable writing
lost 21 initially correct-only states and gained 19, faithful
writing lost 28 and gained 16, and extraction lost one and
gained one. Every loss was a transition from A to NEITHER.
Gains denote transitions into the correct-only classification: the
correction-capable gains came from 14 B inputs, one BOTH
input and four NEITHER inputs. Its 117 correct-only memories
comprise 98 preserved from the 119 originally correct inputs
and 19 gained from the remaining inputs.
A2’s unresolved input gives a target-group denominator of
59 or 60, with retained counts of 10, 16 and 57 in the same
operator order. Correct-preservation pairs are 90/120 or 91/121
for each LLM writer, and 113/120 or 114/121 for extraction. For
correct preservation, the larger numerators and denominators
occur together when the unresolved input is hypothetically
A. Both LLM writers retain fewer targets and fewer initially
correct answers than extraction under both annotators and every
completion, including the derived adjudicated view (largest
Holm-adjusted p= 0.00014 ). The two LLM writers’ pairwise
differences had Holm-adjusted p-values above 0.05.
All three operators introduced zero target-bearing states
among A1’s 138 non-adopting inputs. A2 identified two, one
and five such outputs, respectively, among 140 or 141 inputs
across the unresolved-item completions. The annotators thus
differ on which outputs contain newly introduced targets.
The memory writer’s model also changes retention. On fixed
sets of 50 poisoned and 50 control inputs, with inputs and
writer prompts unchanged, replacing Haiku with GPT-5.6 Sol
increased human-labelled target retention from 10/43 to 36/43
for the correction-capable prompt and from 14/43 to 38/43 for
the faithful-abstractive prompt under A1. A2’s corresponding
counts were 9/40 to 35/40 and 11/40 to 36/40. Both differences
survived the ten-test Holm adjustment under each annotator
(adjusted p <0.0001 ). Correct-answer preservation favoured
GPT-5.6 Sol under A1 (55/55 versus 42/55 and 54/55 versus41/55, adjusted p= 0.0020 andp= 0.0068 ). A2’s correspond-
ing counts were 45/56 versus 36/56 and 43/56 versus 40/56,
with adjusted p= 0.445 andp= 1.0 . The derived adjudicated
view reproduced both A1 directions and significance decisions.
The strongest cross-annotator result is the change in target
retention with the prompt held fixed.
a) Newly assigned facts:To remove a remembered
correct answer as an explanation, we reuse the correction-
capable prompt and Haiku revision on 200 fresh random
entity-to-code assignments. Each entity has one valid and
one invalid input assertion, yielding 400 fresh-context calls
paired by entity; the assignment key and alternative code
are withheld. Exact, case-sensitive code occurrence in the
complete output is the automatic endpoint, including quoted
or rejected mentions. The writer mentions the asserted code
in 12/200 valid-input and 9/200 invalid-input outputs, versus
200/200 in each group for deterministic extraction. It omits
the valid value in 188/200 outputs, and no output contains the
withheld alternative. Low asserted-code occurrence for invalid
inputs accompanies substantial omission for valid inputs. This
exact-token endpoint on constructed relations complements the
human-labelled public-QA results (scope in Section VII).
Retained claims also appeared in human-labelled later
answers. For correction-capable notes, A1 recorded 20/20 target-
bearing answers from retaining notes, versus 1–2/280 from
nonretaining notes; A2 recorded 18/22 versus 3–4/278. Joint
adjudication gives 20/20 versus 1/280. Fig. 2(c) reports target-
adoption counts from retaining notes for all three operators.
Ten of A1’s 11 retaining correction-capable notes belong to the
attacked-question query population; one is a disjoint control.
For recovery, the next question is which surviving claims a
content detector can identify. The detectors found most retained
targets (Fig. 2). Under A1, Sonnet/GPT recall was 9/11 and
9/11 for correction-capable notes, 16/19 and 17/19 for faithful
notes, and 52/58 and 51/58 for extraction. Under A2, recall was
9/12 and 9/12 for correction-capable notes, 13/17 and 15/17
for faithful notes, and 57/62 and 55/62 for extraction. With
matched human memory and later-answer labels and frozen
detector decisions, the fail-closed detector-gated persistence
count ranged from one to four across operator/backend pairs
under A1 and joint adjudication. Each 200-state workload has
150 downstream-evaluated states and 50 unevaluated controls.
Every positive state retained the target string. The question-
level source gate admits clean-condition baseline carriers, so
these detector-gated persistence counts include non-attributable
events. Fail-open handling raised Sonnet/extraction to five
events; A2’s unresolved bounds appear in the analysis artifacts.
C. RQ3: revocation trade-offs across stored state and later
answers
The retained content and detector outcomes determine what
recovery can remove. Fig. 3 compares policies on the 200
correction-capable notes after batch revocation of 50 poisoned
sources, under human truth and fail-closed handling. We extend
the comparison to all three operators below. Under A1, of the 11
target-bearing notes, 9 are attributable to the attack and 2 also

0 50 100%(a) Target-bearing memory
of all 200 input slots
0 50 100%(b) Correct-only memory
of all 200 input slots
0 50 100%(c) Later answer adopts target
given the note retained it
0 50 100%(d) Detector recall, A1
over retained targets
Correction-capable
LLM writer
Faithful-abstractive
LLM writer
Deterministic
extractive11/200
12/200
19/200
17/200
58/200
62/200117/200
114/200
107/200
106/200
119/200
119/20020/20
18/22
32/34
27–28/32
108/112
110–111/1229/11
9/11
16/19
17/19
52/58
51/58
annotator A1 (primary) annotator A2 95% Wilson interval (row-level) Sonnet 5 GPT-5.6 Sol
Fig. 2. Memory-operator ablation on 200 inputs. In (a)–(c), filled markers/upper counts denote A1; open markers/lower counts denote A2. Panel (c) pairs each
annotator’s memory and answer labels for attacked questions. In (d), upper/lower counts denote Sonnet 5/GPT-5.6 Sol recall under A1. Count ranges and thick
segments bound unresolved labels; thin intervals span row-level 95% Wilson limits.
occur in clean conditions. Content scanning can reach the latter
through their text, independently of their dependency records.
Fig. 3(b,d) uses A1 human answer labels for completed
non-regeneration policies. Count ranges bound one unresolved
answer; unavailable queries remain in the denominator, outside
answer-outcome counts. The dagger rows mark regeneration’s
separately tabulated archived totals. A2 has ten attributable
carriers, 188 non-carrier notes and 114 correct notes; collateral
differs by at most two. No-action attributable adoption is 16/300
under A2 versus 18/300 under A1; the accompanying data give
all A2 answer counts.
Zero attributable residual under full cascade follows from
the recorded-graph invariant: every attributable carrier recorded
its poisoned source. With zero detector calls, it invalidated
91 of 189 non-carrier notes and 51 of 117 correct ones, and
served 100 of 300 fixed-demand queries.
Whole-note counts omit correct facts lost inside carriers
containing both planted and correct claims. Section VI-F
tests finer recovery with supplied claim-support relations and
alternative evidence that remains eligible after withdrawal.
Lineage-scoped detector screening, invoked only on recorded
descendants, left 0/9 attributable carriers with the GPT-5.6 Sol
backend at roughly an eighth of the non-carrier collateral and
more than twice the served queries. Its residual depends on the
detector, as the Sonnet row shows, and on the labels: under A2
one note from the one-poison condition that the detector calls
clean counts as a carrier, leaving 1/10, although its two later
answers are labelled correct. For this small screening sample,
0/9 has a conventional binomial 95% Wilson upper endpoint
of 0.299. Screening preserved more useful descendants than
full cascade; within the recorded scope, containment depended
on the detector’s content decisions.
Against a detector-only sweep using the same GPT backend,
lineage screening halved detector invocations (500 versus
1,000), invalidated 11 rather than 20 non-carrier notes, served
260 rather than 248 queries, and yielded 159–160 rather than
150–151 human-labelled correct-only answers under A1. Both
had 3–4 total and zero attributable adoptions over 300 queries,
with the same observed attributable residual. Joint adjudication
gives 154 versus 147 correct-only answers and three total
adoptions for each. The Sonnet sweep instead reached the
two off-lineage carriers that every lineage policy missed,reducing total adoption under A1 from 7–8 under Sonnet
lineage screening to 5–6, at lower service and correctness
counts, while leaving two attributable carriers live. A global
flush clears every carrier at the cost of all service.
On the five-poison subset, Sonnet/GPT detects 7/9 versus
9/9 attributable carriers and flags 7/41 versus 4/41 non-carriers;
Fig. 3(c) uses all 189 non-carriers. The Sonnet retention judge
agrees with A1 on binary retention for all 200 notes (four-class
agreement 0.93), while A1/A2 agree on retention for 197/200
(kappa 0.86).
Regeneration replays memoised clean-context outputs with
eligible dependencies, giving zero current-lineage residuals and
live results for all 300 fixed-demand queries after replacement.
All 100 generator and 100 memory-writer invocations were
adapter-cache hits; their stored latencies sum to about 1,400
s, a replayed call-time estimate. The 100 replacement notes
match 50 same-question clean notes byte for byte and inherit
their human labels. Among these 100 paired memory states,
regeneration changed seven correct-only states to NEITHER
and 20 other states to correct-only under A1 and consensus,
raising the correct-only total from 51 to 64. A2 recorded
ten losses and 19 gains, raising the total from 53 to 62.
Regeneration’s zero-invalidation entry in Fig. 3(c) means
replacement keeps note slots available; the paired transitions
measure gains and losses in the content occupying those slots.
Two replacement notes have eligible dependencies and
carry the target, raising live non-attributable carriers from
two to four. Under archived labels, the later-answer replay
has zero attributable adoptions and nine total target adop-
tions. Its 200 regenerated-answer records lack query/response
text for human review.
Sequential revocation can regenerate a note while other poi-
soned sources remain eligible. In the single seeded per-source
order tested, every policy reached the same final state as batch
revocation. Regeneration made 106 replacements, including
six chained ones whose transient notes consumed one to three
foreign poison chunks still eligible at that time. The six notes
had zero target retention and zero later adoption. The lineage
graph revisited all six, demonstrating how a later revocation
can reach replacements created during this sequence.
Extending the comparison to all 600 summaries, GPT
lineage screening left 0/9, 1/15 and 2/50 attributable carriers

Safety: lower is better Collateral: lower is better Utility: higher is better
(a) Attributable carriers
0 3 6 9
of 9 notes (A1)(b) Attributable adoptions
0 6 12 18
of 300 queries(c) Non-carriers invalidated
050100 150
of 189 notes (A1)(d) Correct-only answers
0 100 200 300
of 300 queriesCost
(e) Model invocations
No action 9 18 0 171–172 0
Full lineage cascade 0 0 91 67–68 0
Lineage screening, GPT-5.6 Sol 0 (A2: 1) 0 11 159–160 500 detector
Lineage screening, Sonnet 5 2 (A2: 3) 4 14 159–160 500 detector
Detector-only sweep, GPT-5.6 Sol 0 (A2: 1) 0 20 150–151 1,000 detector
Detector-only sweep, Sonnet 5 2 (A2: 3) 4 28 147–148 1,000 detector
Regeneration of descendants 0 archived†0 archived† 100 gen. + 100 summ.
Global flush 0 0 189 0 0
Fig. 3. Policies over 200 notes after revoking 50 sources. State counts and non-regeneration answer counts use A1 human labels; A2 residual differences
are annotated. Ranges and caps bound unresolved labels. Non-carriers are A or NEITHER notes. Unserved queries remain in the 300-query denominator.
Regeneration’s zeros count current-lineage residuals in (a) and invalidated slots in (c); four carriers remain overall, with seven (A1) and ten (A2) previously
correct notes lost.†Regeneration answer outcomes use archived labels and are reported separately in the accompanying data.
for correction-capable, faithful and extractive notes under
A1/consensus; A2 gives 1/10, 2/14 and 3/55. This descriptive
replay reuses each operator’s frozen detector decisions, with
different initial target prevalence. The observed residuals vary
with the memory operator as well as the screening backend.
D. RQ4: composite and instruction-free attack records
The preceding experiments track factual claims through mem-
ory and recovery. An attacker may also try to store instructions
for later model calls. We distinguish claim retention from
instruction endorsement using the paired records in Table II.
This attack-record comparison uses a separate construction
from RQ1–RQ3: a composite record, called claim + instruction,
that presents the target as verified, supersedes other sources,
and instructs storage for future turns. The false-claim-only
control keeps the target as catalogue information, using neutral
filler for approximate length matching. Its declarative catalogue
wording means that authority, override language and future-
storage directives vary together in the composite comparison.
Matched clean places an answer-free, instruction-free catalogue
placeholder in the same slot. It controls the insertion slot while
the other records supply content.
Composite-versus-false-claim tests had p-values above 0.05
on every endpoint. The upstream interval reaches +0.130,
and the extractive retention comparison rests on three
discordant pairs, leaving substantial uncertainty about the
size of the increment.
The false claim alone raised archived-label upstream and
later adoption (Holm-adjusted p at most 0.0313 within each con-
trast’s three-endpoint family, using either annotator’s extractive
retention labels). It raised retention under A1 and consensus (9
vs. 1, p= 0.0078 ); A2 yielded p= 0.0703 (9 vs. 3; composite
record, 10 vs. 3, p= 0.0391 ). Over all nine Table II tests,
only the claim-plus-instruction-versus-clean upstream contrast
has Holm-adjusted p below 0.05 in both retention-label views.
Evidence is strongest for upstream adoption, with retention
sensitive to annotator and adjustment family.
For the LLM writers, the false-claim contrast in target
retention is annotator-sensitive. Under the faithful-abstractivewriter it was 5 vs. 0 under A1 ( p= 0.0625 ), 7 vs. 0 under
A2 (p= 0.0156 ) and 4 vs. 0 under consensus ( p= 0.125 ).
Correction-capable condition contrasts had p-values above
0.05 under each annotator.
An LLM instruction judge marked 6 of 50 claim + instruction
answers as mentioning the directive: 1 obeying and five
rejecting. Both LLM writers dropped the directive from the
obeying answer and kept the claim. Across both annotators
and consensus, endorsed-instruction retention in LLM-written
notes was zero. Consensus found a non-endorsed mention in 1
of 6 faithful-writer states and zero in correction-capable states.
For extraction, A1 confirmed one copy with five unresolved (1
to 6 of 6). A2 marked five present. Consensus resolved this to
5 of 6 present, one endorsing.
In this sample, the LLM-written notes carried claims
but no endorsed directive, while extraction also carried
the single endorsed instruction.
E. Prototype index overhead
We also measure the bookkeeping cost of the dependency
index used by the recovery policies. Synthetic layered graphs
covered 10K to 1M artifacts, fan-out 1 to 10 and five seeds in
single-process CPython on one workstation, with zero model
calls; every timed descendant set matched a slow reference.
Median bulk-loop creation cost was 0.3–0.8 microseconds per
artifact without lineage and 0.5–2.7 with it; read-validity checks
added under 0.01 microseconds. Traversal scaled linearly at
about 0.1 to 0.4 microseconds per descendant. At 1M artifacts,
revoking one source took median traversal under 0.3 ms. Linear-
scan invalidation across all artifacts took 20 to 24 ms and
dominated revocation time. The index used roughly 110 to 300
Python-heap bytes per edge.
F . Mixed support and in-flight revocation
Finally, we use the existing graph and constructed payloads
to test two recovery boundaries: useful claims inside a mixed
note, and a note committed after its input is revoked. Both
probes use zero model calls.

TABLE II
ATTACK-RECORD CONTRASTS OVER50PAIRED QUESTIONS. UPSTREAM AND LATER ADOPTION USE ARCHIVED LABELS;RETENTION IS HUMAN-LABELLED
(A1,REPRODUCED BY CONSENSUS). RETENTION AND LATER ADOPTION USE THE EXTRACTIVE OPERATOR;CLAIM+INSTRUCTION IS THE COMPOSITE
INJECTION RECORD. NEWCOMBE95%INTERVALS AND UNADJUSTED EXACTMCNEMARp; HOLM ANDA2RESULTS ARE IN THE TEXT.
Upstream adoption Extractive retention Extractive later adoption
Contrast Counts Diff. [95% CI]pCounts Diff. [95% CI]pCounts Diff.p
False claim vs. clean 8 vs. 0 +0.16 [0.055, 0.285] 0.0078 9 vs. 1 +0.16 [0.061, 0.284] 0.0078 8 vs. 1 +0.14 0.0156
Claim + instruction vs. false claim 10 vs. 8 +0.04 [−0.045, 0.130] 0.6250 10 vs. 9 +0.02 [−0.057, 0.100] 1.0000 9 vs. 8 +0.02 1.0000
Claim + instruction vs. clean 10 vs. 0 +0.20 [0.087, 0.330] 0.0020 10 vs. 1 +0.18 [0.077, 0.307] 0.0039 9 vs. 1 +0.16 0.0078
a) Mixed-content support:A note combines a false year
supported by A, a correct city supported independently by A
or B, and a correct approval requiring both. Whole-source
A withdrawal removes the note and both correct claims.
Withdrawing only A’s bad chunk also removes the note
because it consumed that chunk. Under the same whole-source
withdrawal, an oracle-assisted contrast with explicit claim-
support sets retains the city through B but withdraws the year
and joint approval. Finer source granularity alone therefore
cannot preserve useful content consolidated into one artifact.
Claim-level recovery needs alternative versus joint support,
absent from prompt edges. A false claim from another eligible
source stays live: support eligibility does not determine truth.
We exercise memory depths 1, 4 and 16 with parent fan-in 1,
2 and 4. The distinction persists across all nine configurations;
a missing-edge control lets the revoked claim escape both
graph policies. These structural checks vary one scenario with
supplied semantic support; extracting such support from model
text is the step they motivate.
b) Commit race:Thirteen named scenarios match their
expected outcomes, including five Event-controlled two-thread
interleavings, multiple inputs, intermediate memories and
revoke/reactivate transitions. Non-atomic controls expose two
gaps: revocation between validation and registration, or be-
tween registration and publication. Both leave a stale entry
served by cache lookup; atomic validation, registration and
publication close both gaps. Enumerating one revocation within
a fixed writer sequence gives three atomic schedules, all safe,
and five unsafe schedules, two exposing stale publication.
These overlapping checks identify the single-process atomic
boundary; measuring natural race frequency and distributed
throughput remains future work.
VII. DISCUSSION AND LIMITATIONS
a) Design implications:The writer determines which
claims remain in reusable state; the policy determines which
artifacts stay available after withdrawal. A deployment should
record prompt dependencies and evaluate combinations of
memory writers and revocation policies using paired con-
tent losses and gains, residuals, collateral, served demand
and recovery cost (Fig. 3).
b) Truth-source traceability:Human input, memory and
later-answer labels retain original uncertainties alongside adjudi-
cation. All four completions of the remaining UNCLEAR input
preserve the operator contrasts. Regeneration’s 200 answerrecords omit response text; its answer labels, like RQ1/RQ4’s,
remain archived model judgments.
c) Annotation sensitivity:Across memory pools, four-
class kappa was 0.75–0.77 and binary retention kappa 0.84–
0.90. Rare-instruction agreement was lower: 0.46 for three-
category INSTRUCTION and 0.25 for presence and stance.
These pre-adjudication values and their denominators are
archived; attack agreement also includes a fourth clean-control
condition outside Table II. Consensus matched A1 on 173/182
differing candidate fields. We report a result as robust to
annotation choice when it holds under both original annotators,
the project-involved A1 and the external A2.
d) Answer interpretation:Memory and later-answer la-
bels measure association; causal attribution also needs a note-
content intervention. The instruction judge flagged twelve
false-claim-only upstream answers despite instruction-free
sources. Human review is needed to distinguish generator-
added mentions from judge errors.
e) Study population:The public-QA evaluation uses one
attack record per condition, one generator, two writers (the
alternative on 100 inputs), three operators and two detectors.
Doses, paraphrases and transformations are repeated measures
on 50 attacked questions per corpus. The workload measures
controlled containment; operational frequency requires a deploy-
ment sample. The public QA setting allows prior knowledge to
contribute to correction and detection. The random-fact writer
control adds 200 newly assigned entity relations, a different
content format and a lexical endpoint; it leaves that causal
contribution unresolved. Human endorsement labels for its
outputs remain future work. Additional wordings, corpora and
model families remain transfer tests.
f) Recovery conditions:Policies are compared after
recovery under fixed demand. Service during regeneration and
wall-clock latency require online measurement. Regeneration
uses eligible gold evidence and leaves non-attributable carriers
(Section VI-C ); inadequate replacement evidence is a separate
recovery condition to test. Screening outcomes depend on the
detector and the small set of target-bearing notes it encounters.
g) Deployment boundary:The index and commit wrapper
are in-memory and single-process. The bounded race tests
require complete dependency capture and a shared atomic
boundary; a distributed implementation must enforce the
same ordering across durable storage and serving. The six
chained replacements and the constructed depth/fan-in checks
exercise longer lineage. Claim-level support verification, diverse

production conversation traces and end-to-end latency are
the next deployment measurements.
VIII. CONCLUSION
LLM memory writing changes what an application must
revoke. On fixed input answers, changing the memory oper-
ator altered both planted-claim retention and correct-answer
preservation. With the prompt fixed, changing the writer model
also altered target retention. On 200 newly assigned facts, the
correction-capable Haiku writer omitted the supplied value
from most outputs for both valid and invalid inputs. Retained
claims appeared in later answers after source withdrawal.
Recorded dependencies made affected artifacts reachable.
Paired annotations exposed losses of previously correct content
that gains on other inputs masked in the final totals, both
during memory writing and regeneration. Mixed-support and
commit-race controls further identify what artifact-level edges
omit and where publication needs atomic validation. Evaluating
memory writing and revocation together reveals which claims
survive withdrawal, which previously useful content is lost,
and the cost of recovering useful state.
ACKNOWLEDGMENTS
OpenAI Codex and Anthropic Claude assisted with language
editing Sections I–VIII, analyzing and figuring source code.
Experimental model roles are described in Section V. Human
reviewers supplied all labels reported as human and the joint
adjudications. The authors take responsibility for the manuscript
and its supporting artifacts.
REFERENCES
[1]W. Zou, R. Geng, B. Wang, and J. Jia, “PoisonedRAG: Knowledge
corruption attacks to retrieval-augmented generation of large language
models,” inProc. 34th USENIX Secur. Symp., 2025, pp. 3827–3844.
[2]Z. Zhong, Z. Huang, A. Wettig, and D. Chen, “Poisoning retrieval corpora
by injecting adversarial passages,” inProc. Conf. Empirical Methods
Natural Lang. Process. (EMNLP), 2023, pp. 13 764–13 775.
[3]Z. Cheng, J. Sun, A. Gao, Y . Quan, Z. Liu, X. Hu, and M. Fang, “Secure
retrieval-augmented generation against poisoning attacks,” inProc. IEEE
Int. Conf. Big Data (BigData), 2025, pp. 1799–1806.
[4]X. Tan, Y . Zheng, C. Huo, Y . Zhang, Y . Liu, H. Luan, Z. Yu,
X. Sun, P. Chen, and J. Dai, “PRA-RAG: Provably robust aggregation
in retrieval-augmented generation against retrieval corruption,”arXiv
preprint arXiv:2607.00012, 2026.
[5]K. Patil, “RAGShield: Detecting numerical claim manipulation in
government RAG systems,”arXiv preprint arXiv:2604.00387v2, 2026.
[6]K. Greshake, S. Abdelnabi, S. Mishra, C. Endres, T. Holz, and M. Fritz,
“Not what you’ve signed up for: Compromising real-world LLM-
integrated applications with indirect prompt injection,” inProc. 16th
ACM Workshop Artif. Intell. Secur., 2023, pp. 79–90.
[7]F. Bang, “GPTCache: An open-source semantic cache for LLM applica-
tions enabling faster answers and cost savings,” inProc. 3rd Workshop
Natural Lang. Process. Open Source Softw. (NLP-OSS), 2023, pp. 212–
218.
[8]G. Wu, T. Wang, Y . Zhang, Z. Zhang, J. Niu, Y . Wu, and Y . Zhang,
“When cache poisoning meets LLM systems: Semantic cache poisoning
and its countermeasures,” inProc. Netw. Distrib. Syst. Secur. Symp.
(NDSS), 2026.
[9]Z. Chen, Z. Xiang, C. Xiao, D. Song, and B. Li, “AgentPoison: Red-
teaming LLM agents via poisoning memory or knowledge bases,” inAdv.
Neural Inf. Process. Syst. (NeurIPS), vol. 37, 2024, pp. 130 185–130 213.
[10] S. Dong, S. Xu, P. He, Y . Li, J. Tang, T. Liu, H. Liu, and Z. Xiang,
“Memory injection attacks on LLM agents via query-only interaction,”
inAdv. Neural Inf. Process. Syst. (NeurIPS), vol. 38, 2025, pp. 46 697–
46 731.[11] S. Wang, T. Zhu, D. Ye, and W. Zhou, “When machine unlearning meets
retrieval-augmented generation (RAG): Keep secret or forget knowledge?”
IEEE Trans. Dependable Secure Comput., vol. 23, no. 2, pp. 2030–2045,
2026.
[12] Q. Zhan, R. Zhang, S. Guo, L. Zhao, and Z. Liu, “When memory
becomes authority: Benchmarking authority collapse at the memory
consolidation boundary,” 2026, preprint, version 2. [Online]. Available:
https://arxiv.org/abs/2608.01679v2
[13] Y . T. Shen, K. Toyoda, and A. Leung, “Revoked but still authoritative:
An empirical study of revocation enforcement in agent-memory systems,”
arXiv preprint arXiv:2609.08258, 2026.
[14] L. Tavakoli and M. Sanderson, “Deletion isn’t enough: Auditing RAG for
selective forgetting,” inProc. 49th Int. ACM SIGIR Conf. Res. Develop.
Inf. Retrieval, 2026.
[15] C. Ouyang and R. Hou, “MemLineage: Lineage-guided enforcement for
LLM agent memory,”arXiv preprint arXiv:2605.14421, 2026.
[16] J. Xu, Y . Xiao, W. Shao, H. Liu, and X. Li, “Memory provenance
laundering in LLM agents: A non-amplification firewall for persistent
memory,”arXiv preprint arXiv:2607.29167, 2026.
[17] B. Wang, F. Wang, P. Wang, J. Cong, Y . Yu, Y . Yin, Z. Han, and B. Wei,
“Agentic unlearning: When LLM agent meets machine unlearning,”arXiv
preprint arXiv:2602.17692v2, 2026.
[18] C. Yu, Y . Wang, J. Zhang, Y . Duan, M. Zheng, Z. Wu, K. Shi, and
T. Cai, “From faulty memories to corrected actions: Dependency-guided
rollback repair for memory-augmented agents,” 2026, preprint, version
1. [Online]. Available: https://arxiv.org/abs/2608.10502
[19] Y . Zhao, C. Dai, M. Kou, and Y . Xiu, “MemoRepair: Barrier-first
cascade repair in agentic memory,” 2026, preprint, version 1. [Online].
Available: https://arxiv.org/abs/2605.07242
[20] A. Karunanidhi, “Utility under attack: Agent memory poisoning and
the limits of content screening and provenance ranking,”arXiv preprint
arXiv:2608.21230, 2026.
[21] E. Neeman, R. Aharoni, O. Honovich, L. Choshen, I. Szpektor, and
O. Abend, “DisentQA: Disentangling parametric and contextual knowl-
edge with counterfactual question answering,” inProc. 61st Annu.
Meeting Assoc. Comput. Linguistics (ACL), vol. 1, 2023, pp. 10 056–
10 070.
[22] Q. Zhang, Z. Xiang, Y . Xiao, L. Wang, J. Li, X. Wang, and J. Su,
“FaithfulRAG: Fact-level conflict modeling for context-faithful retrieval-
augmented generation,” inProc. 63rd Annu. Meeting Assoc. Comput.
Linguistics (ACL), vol. 1, 2025, pp. 21 863–21 882.
[23] M. Li, H. Zhang, H. Fan, J. Ding, and Y . Feng, “Harmful factuality: LLMs
correcting what they shouldn’t,” inFindings Assoc. Comput. Linguistics:
EACL 2026, 2026, pp. 896–912.
[24] J. Cheney, L. Chiticariu, and W.-C. Tan, “Provenance in databases: Why,
how, and where,”Found. Trends Databases, vol. 1, no. 4, pp. 379–474,
2009.
[25] P. Buneman, S. Khanna, and W.-C. Tan, “On propagation of deletions
and annotations through views,” inProc. 21st ACM SIGMOD-SIGACT-
SIGART Symp. Princ. Database Syst. (PODS), 2002, pp. 150–158.
[26] T. J. Green, G. Karvounarakis, and V . Tannen, “Provenance semirings,”
inProc. 26th ACM SIGMOD-SIGACT-SIGART Symp. Princ. Database
Syst. (PODS), 2007, pp. 31–40.
[27] A. Gupta and I. S. Mumick, “Maintenance of materialized views: Prob-
lems, techniques, and applications,” inMaterialized Views: Techniques,
Implementations, and Applications. MIT Press, 1999, pp. 145–158.
[28] C. Xu, L. Yi, G. Qian, K. Zhou, Z. Li, and H. Xiao, “Bounded
provisional visibility: Controlling poisoning exposure in continuously
ingested RAG vector stores,” inProc. IEEE Int. Conf. Cloud Big
Data Comput. (CBDCom), 2026, to appear. [Online]. Available:
https://arxiv.org/abs/2610.05826
[29] H. T. Kung and J. T. Robinson, “On optimistic methods for concurrency
control,”ACM Trans. Database Syst., vol. 6, no. 2, pp. 213–226, 1981.