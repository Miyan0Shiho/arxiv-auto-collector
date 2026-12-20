# Benchmarking and Advancing Physical Reasoning in Large Language Models Through Agents

**Authors**: Raghavendra Thakur, Bhavya Thakur

**Published**: 2026-12-16 03:46:35

**PDF URL**: [https://arxiv.org/pdf/2612.25837v1](https://arxiv.org/pdf/2612.25837v1)

## Abstract
A robot that handles objects needs some working knowledge of how they behave, and most language systems were not built for that. We ask whether an off-the-shelf large language model (LLM), given the right scaffolding, can act as a physical reasoning engine for robotics without any specialized training. We built a 200-case benchmark covering ten physics domains from manipulation and locomotion, and specified nine agent architectures, of which seven are scored: six LLM agents and one non-LLM simulator used as a reference. The LLM agents range from plain prompting and chain-of-thought to retrieval-augmented generation (RAG) and executable Python. A hybrid agent that combines retrieval, staged derivation, and code execution scores 0.676 on our composite metric, against 0.157 for the vanilla baseline. Its lead over the Python-only agent is only 0.018, though, and a tool-usage term in the rubric accounts for all of it: without that term the two agents are tied at 0.685 and 0.682. All results come from single runs. The data support the value of a stronger base model, retrieval, executable arithmetic, and a visible derivation. They do not show that stacking retrieval on code execution helps. The weakest categories for the best agents are safety-critical edge cases, grip-force constraints, and elastic deformation; multi-step problems are among the easiest.

## Full Text


<!-- PDF content starts -->

Benchmarking and Advancing Physical Reasoning
in Large Language Models Through Agents
Raghavendra Thakur1and Bhavya Thakur1
Abstract— A robot that handles objects needs some working
knowledge of how they behave, and most language systems
were not built for that. We ask whether an off-the-shelf large
language model (LLM), given the right scaffolding, can act as a
physical reasoning engine for robotics without any specialized
training. We built a 200-case benchmark covering ten physics
domains from manipulation and locomotion, and specified nine
agent architectures, of which seven are scored: six LLM agents
and one non-LLM simulator used as a reference. The LLM
agents range from plain prompting and chain-of-thought to
retrieval-augmented generation (RAG) and executable Python.
A hybrid agent that combines retrieval, staged derivation, and
code execution scores 0.676 on our composite metric, against
0.157 for the vanilla baseline. Its lead over the Python-only
agent is only 0.018, though, and a tool-usage term in the rubric
accounts for all of it: without that term the two agents are
tied at 0.685 and 0.682. All results come from single runs.
The data support the value of a stronger base model, retrieval,
executable arithmetic, and a visible derivation. They do not
show that stacking retrieval on code execution helps. The
weakest categories for the best agents are safety-critical edge
cases, grip-force constraints, and elastic deformation; multi-step
problems are among the easiest.
I. INTRODUCTION
A robot working in a home, a warehouse, or a factory has
to anticipate physics all the time. How hard will a box resist
when dragged across tile? How much force can a gripper
apply before a ceramic mug cracks? Is the stack it just built
about to fall? We call this abilityphysical reasoning. When
it fails, the result is a dropped object, a spilled liquid, or a
collision.
Robotics has traditionally handled this with control the-
ory, physics-based simulation, and reinforcement learning.
Model-based controllers plan against analytic dynamics, and
model-free policies learn from interaction, usually inside
simulators such as MuJoCo [17] and PyBullet [18] because
real-world trial and error is slow and costly [19]. Embodied
models such as PaLM-E [1], RT-2 [2], and SayCan [3] show
that one network can combine perception, language, and
control, but they rely on proprietary robot data and tight
hardware integration. That makes it hard to say how much of
their success comes from physical reasoning and how much
from memorized robot-specific behavior.
Frontier LLMs are now strong at multi-step reasoning and
code generation, and anyone with an API key can use them.
Many textbook physics problems are within their reach.
Whether that carries over to what a robot needs is a separate
question. The output has to be a control-relevant statement
1Independent researchers. Both authors contributed equally. Contact:
i.raghavendra.thakur@gmail.comabout forces, stability, and safety margins that could be
passed to a motion planner, not a multiple-choice letter.
Existing benchmarks cover parts of this, from the physical
commonsense of PIQA [13] to the numerical problems in
GSM8K [14], MATH [15], and Minerva [16]. The pattern
across them is that LLMs recognize what kind of problem
they are looking at but slip on arithmetic, units, and combin-
ing principles [6], [7]. A robot needs more: an instruction that
respects friction limits, force constraints, stability margins,
and safety thresholds together. Correct physics attached to
a wrong instruction is, for the robot, the same as wrong
physics.
Techniques for making LLM reasoning more structured
and reliable (Section II) were mostly developed outside
physics and robotics. We did not know whether combining
them would add up, overlap, or get in each other’s way. The
agents we study can also be read as small neuro-symbolic
pipelines. A neural model proposes a physical formulation,
and symbolic components (retrieved formulas and constants,
and executablenumpyandsympycode) carry out and check
the computation. The comparison therefore says something
about how neural and symbolic parts might be combined in
robot world models.
This paper makes four contributions. (1) A 200-case
physical reasoning benchmark for robotics, with ten domains,
three difficulty tiers, four answer formats, and analytically
derived ground truth. (2) A comparison of agent architectures
under one composite rubric, plus a tool-free variant of that
rubric that removes a built-in advantage for tool-using agents.
(3) Breakdowns by category, technique, and difficulty that
state which comparisons are confounded by model choice
or by the metric. (4) An account of how the agents fail, in
addition to how often.
II. RELATEDWORK
Embodied LLMs.SayCan lets an LLM plan for a real
robot by proposing candidate actions in language and re-
ranking them with a learned affordance model [3]. PaLM-E
takes images, robot state, and text in a single multimodal
model [1], and RT-2 emits actions as text tokens, inher-
iting knowledge from web-scale pretraining [2]. All three
need task-specific training, proprietary data, and coupled
hardware, and all are judged on end-to-end task success.
When one fails, the cause could be physics, perception,
or hardware. We remove perception and hardware and test
physical reasoning as a text-only module, using models
available through a standard API.
arXiv:2612.25837v1  [cs.AI]  16 Dec 2026

TABLE I
CASES PER CATEGORY AND DIFFICULTY LEVEL.
Category Cases L1 L2 L3
Mechanics & Motion 40 4 11 25
Force & Grip 20 0 6 14
Trajectory & Dynamics 20 0 6 14
Fluids & Pouring 20 0 4 16
Fluids & Spills 20 0 3 17
Elasticity & Deformation 19 0 5 14
Rotation & Torque 7 0 2 5
Energy & Heat 13 0 1 12
Multi-Step 11 0 0 11
Risk & Edge Cases 30 0 0 30
Total 200 4 38 158
Physics benchmarks.PIQA showed that language models
often miss scenarios people find obvious [13]. GSM8K [14]
and MATH [15] test multi-step numerical problem solving.
Minerva solved a meaningful share of undergraduate quan-
titative science problems without tools, but was sensitive to
phrasing and sometimes produced fluent, wrong derivations
[16].
Structured reasoning and tools.Chain-of-thought
prompting has a model write out intermediate steps [4],
and self-consistency samples several reasoning paths and
aggregates them [5]. Program-of-Thoughts and PAL move
arithmetic into an interpreter [6], [7], which suits physics,
where one sign error can flip an answer. Toolformer trains a
model to decide when a tool is worth calling [8], and ReAct
interleaves reasoning with actions [9]. RAG conditions the
output on retrieved documents instead of parametric memory
alone [10]. Multi-agent debate can improve factuality and
reasoning [11], and AutoGen provides shared state, roles,
and turn-taking for building such systems [12]. Our multi-
agent attempt broke down in exactly this machinery.
III. FRAMEWORK
A. Dataset
The 200 cases are spread over ten physics domains that
come up repeatedly in manipulation and locomotion, and
over three difficulty levels (Table I). Difficulty depends on
how many distinct principles a case needs, not on how
complicated the wording is. Level 1 applies one principle
once (e.g.,F=ma), Level 2 chains two or three steps,
and Level 3 combines three or more principles, often with
an implicit constraint. The benchmark is weighted heavily
toward the hard end: 158 of the 200 cases are Level 3, 38
are Level 2, and only 4 are Level 1. Multi-Step and Risk
& Edge Cases consist entirely of Level 3 cases. Category
sizes also vary widely, from 7 cases (Rotation & Torque) to
40 (Mechanics & Motion), which matters when reading the
per-category results.
There are four answer formats, so that the benchmark
is not only a numeric quiz:multiple choicefor conceptual
understanding;qualitative open-endedmotion predictions
(does the box slide, tip, or stay put);quantitative open-
endedquestions that need a number with units; androbotTABLE II
THE NINE AGENTS. A4ANDA5ARE NOT SCORED.
ID Name Model Key technique / tools
A1 Vanilla GPT-4o Direct single-call inference
A2 Reasoning GPT-5.1 Native internal reasoning (hidden)
A3 Chain-of-Thought GPT-4o Explicit CoT scaffolding
A4 Example-Prompted GPT-5.1 Few-shot worked examples
A5 Multi-Agent GPT-5.1 AutoGen 3-stage debate (failed)
A6 RAG Physics GPT-5.1 21,600-entry physics KB
A7 Python Tools GPT-5 Sandboxed code execution
A8 Simulation PyBullet Physics engine (non-LLM)
A9 Final Capstone GPT-5.1 Hybrid RAG + Python
instructions, step-by-step control commands with explicit
constraints such as joint speeds and safety margins. Ground
truth for every case comes from an analytic derivation in
classical mechanics or thermodynamics, not from simulator
output or crowd labels. Each derivation was checked by hand
for units and for limiting cases such as zero friction and zero
mass.
B. Agent Architectures
We specified nine agents (Table II): simple baselines,
prompt engineering, a multi-agent debate system, and three
kinds of tool augmentation. Seven are scored. A5 (multi-
agent) is excluded because it did not run reliably (Section IV-
E). A4 (example-prompted) was scored only in an earlier
development run and is not part of the final evaluation,
which covers the seven agents A1, A2, A3, A6, A7, A8, and
A9. After pilot runs, we chose the GPT-5 family for most
tool-augmented agents because it handled multi-step physics
more reliably. GPT-4o stayed on cost grounds for the vanilla
baseline A1 and the chain-of-thought agent A3, and those
results are reported as run, not repeated on the newer model.
A7 uses GPT-5 as its primary model, with GPT-4o-mini as
the fallback for its code-execution step. Because A1 and A3
use a different model from A2 and A6–A9, some technique
comparisons below are confounded with model choice, and
we say so where it applies.
Baselines (A1, A2).A1 is the floor: GPT-4o, a short
system prompt, and a JSON description of the scenario, with
no scaffolding, examples, or captured reasoning trace. A2
uses GPT-5.1’s built-in reasoning without exposing it, which
separates “the model reasons internally” from “the reasoning
is visible and can be scored.”
Prompt-engineered (A3, A4).A3 follows a five-stage
template [4], [5]: list knowns, unknowns, and units; identify
the relevant principle; apply the formulas; calculate step by
step; sanity-check the result. Five worked examples show the
structure, and the whole trace is exposed. A4 instead uses
category-specific worked examples that run from formula
selection through unit checking to a robot instruction.
Multi-agent (A5).A5 is a three-stage AutoGen pipeline
[12] modeled on debate-style setups [11]. ASolveranswers,
aCriticlooks for physics errors and missing constraints, and
aRefinerfolds in the critique. Context was not passed cor-
rectly between the roles, so A5 is left out of the quantitative

results.
Tool-augmented (A6–A8).A6 gives GPT-5.1 a knowl-
edge base of more than 21,600 curated entries covering
mechanics, thermodynamics, fluids, elasticity, rotation, and
energy: formulas, constants such asg= 9.81 m/s2, friction
coefficients, and unit conversions. Each case is embedded,
compared with the base by cosine similarity, and the top five
matches are added to the prompt [10]. A7 lets the model
write and run Python, following program-aided reasoning
[6], [7]. Code between<<<PY>>>delimiters runs in a
sandbox limited tomath,numpy, andsympy, and the
output is fed back into the reasoning trace. A8 is the
only non-LLM agent. A rule-based classifier sends each
case to a category-specific PyBullet [18] simulation, with
parameters pulled from the text by pattern matching. Its
numeric output is turned into language by a template step,
so on qualitative and instruction cases its text-based scores
reflect that template rather than any reasoning process. We
therefore treat A8 as a reference point, separate from the
LLM agents.
Hybrid capstone (A9).A9 combines the techniques that
worked, in six stages: (1) problem comprehension (knowns,
unknowns, units, goal); (2) physics recall through RAG;
(3) step-by-step symbolic derivation; (4) optional Python
execution for error-prone calculations; (5) a sanity check on
order of magnitude, limiting cases, and signs; (6) structured
JSON extraction of the answer and any robot instructions. A9
decides for each case whether Python is needed, and tags its
tool use with markers such as[RAG]and[PY]so it can be
audited later. A GPT-4o fallback is used only on rate limits
or API errors.
C. Evaluation Metrics
Each prediction receives one weighted composite,
Stotal= 0.20S num+0.15S mot+0.40S reas+0.25S tool−P,(1)
wherePpenalizes execution failures and malformed outputs.
Reasoning carries the largest weight on purpose. A correct
number from a process that would not generalize is worth
less to a robot than it looks.
Quantitative answers are scored by relative errorε=
|spred−s⋆|/|s⋆|: full credit forε≤0.05, graduated partial
credit from 5% to 50%, and none beyond that. Vector
quantities are scored per component and averaged. Motion
predictions (S mot) combine direction matching (40%; is the
sign of velocity or acceleration right), motion-label agree-
ment (30%; overlap in terms such as “slides,” “tips,” or
“oscillates”), and TF-IDF cosine similarity to the reference
description (30%). Reasoning traces (S reas) average six bi-
nary checks: structural markers (20%), the relevant formula
named (25%), consistent units (20%), separated steps (15%),
visible intermediate arithmetic (10%), and an explicit sanity
check (10%). Tool usage (S tool) gives +0.45 for a successful
Python execution, +0.45 for a successful RAG retrieval, and
a +0.25 bonus for both in one case. A failed tool call costs
−0.15.Two features of this rubric affect how the results should
be read. First, only agents with tools can earnS tool, so a
quarter of the score is out of reach for prompt-only agents,
and the hybrid bonus rewards using both tools by design.
Second,S reasscores thevisibletrace, so an agent that reasons
internally without exposing anything (A2) loses on that term
however well it reasons. We keep the composite because
process quality is what an operator would want to audit
before a robot acts. We also report atool-free composite
that dropsS tooland renormalizes the other weights,
Stool-free =0.20S num+ 0.15S mot+ 0.40S reas
0.75.(2)
It is computed from each agent’s mean component scores.
This ignoresP, which is small: recomputing the composite
from the component means matches the reported overall
score to within 0.004 for every agent.
D. Procedure
Each agent ran once on all 200 cases, with a fixed random
seed where the API allows one. Predictions were logged
in a common JSON schema covering numeric answers,
qualitative descriptions, and robot instructions, and scores
were aggregated by agent, category, difficulty, and answer
format. We report descriptive statistics only (means, ranks,
relative improvements). There are no repeated trials and no
inferential tests, sowe have no confidence intervals or run-
to-run variance. For that reason we do not draw conclusions
from differences of a few hundredths in composite score, and
we treat the category-level patterns as tentative. Everything
ran on one machine (Intel i7-12700K, 32 GB RAM) with
all LLM calls through the OpenAI API. The run took about
18 hours of wall-clock time and produced 1,400 predictions
(200 cases for each of seven scored agents). Runtime and
token cost were much higher for the CoT and tool-augmented
agents.
IV. RESULTS
A. Overall Performance
Table III gives the leaderboard. Its columns are the four
parts of the score:Numeric(are the numbers right),Motion
(is the predicted motion right),Reasoning(how complete the
shown working is), andTool use(did the agent use its tools
successfully). The three best LLM agents all use external
tools, and no prompt-only agent gets close. A9 is first at
0.676, about 4.3 times the vanilla baseline’s 0.157. Its lead
over the Python-only A7 is 1.8 points (0.676 versus 0.658),
and Section IV-B shows that this lead disappears when the
tool term is removed. A8 sits in its own block because its
text-based scores are not comparable with those of the LLM
agents (Section III-B).
The reasoning component, at 40% of the composite,
separates the agents most. A9 has the highest reasoning
score (0.645), and both baselines are near or below 0.12.
A3 shows the limit of that component: its reasoning score
(0.620) is close to the tool-using agents, while its numeric
accuracy (0.284) barely clears the vanilla floor. Scaffolding

TABLE III
AGENT SCORES(SINGLE RUN). BOLD IS THE BESTLLMAGENT IN EACH
COLUMN. TOOL-FREE IS THE OVERALL SCORE WITH THE TOOL TERM
REMOVED.
Agent Overall Tool-free Numeric Motion Reasoning Tool use
A9 Hybrid0.676 0.6850.802 0.6350.645 0.650
A7 Python 0.658 0.682 0.8070.6500.631 0.587
A6 RAG 0.548 0.6380.8110.648 0.548 0.277
A3 CoT 0.386 0.487 0.284 0.401 0.620 0.101
A2 Reasoning 0.278 0.361 0.685 0.570 0.120 0.034
A1 Vanilla 0.157 0.205 0.264 0.376 0.112 0.014
Non-LLM reference
A8 Simulation 0.378 0.482 0.652 0.566 0.366 0.065
A4, A5 not scored (Sections III-B, IV-E)
can produce an organized derivation, but it does not make the
arithmetic correct. A6 and A7 do edge out A9 on numeric
accuracy (0.811 and 0.807 versus 0.802), a difference a single
run cannot resolve.
B. What Drives the A9–A7 Margin?
The composite is linear, so the difference between two
agents splits exactly into weighted differences of compo-
nents. For A9 versus A7 (total+0.018) the pieces are: tool
usage+0.016, reasoning+0.006, numeric−0.001, motion
−0.002. The tool term alone is larger than the whole margin.
On the three task-quality components the agents are within
0.015 of each other, and A7 is ahead on two. Without the tool
term (Table III), A9 and A7 score 0.685 and 0.682, which
we cannot tell apart from run-to-run noise, and the gain over
vanilla falls from 4.3×to 3.3×for both.
The same split explains the step from A6 to A7. The
overall gain of+0.110comes mostly from the tool term
(+0.078, from 0.277 to 0.587) and from reasoning (+0.033).
Numeric accuracy is flat (−0.001). On the tool-free com-
posite the gap shrinks to 0.044 (0.682 versus 0.638). We
therefore do not claim that retrieval and code execution add
up. The composite’s evidence for that comes from a term that
rewards the combination by construction, and on the task-
quality components the hybrid is no better than Python alone.
A weaker claim does hold up: tool-augmented agents beat
prompt-only agents on the tool-free composite too (0.638–
0.685 versus 0.205–0.487 for A1–A3).
C. Performance by Physics Category
Table IV lists category scores for A9, A7, and A6, with
the mean over all seven scored agents. By that pooled mean
the easiest categories are Mechanics & Motion (0.467),
Multi-Step (0.457), and Trajectory & Dynamics (0.455).
The hardest are Fluids & Pouring (0.406), Elasticity &
Deformation (0.412), and Force & Grip (0.422). The full
range is only 0.06, and the pooled mean mixes agents of
very different strength, so we take it as a rough guide only.
The two strongest agents, which matter most in practice,
tell a different story. Risk & Edge Cases is the lowest
category for both (0.573 and 0.578), followed by Force &
Grip and Elasticity & Deformation. Multi-Step is thehighestTABLE IV
SCORES BY CATEGORY.nIS THE NUMBER OF CASES; MEAN IS OVER
ALL SEVEN SCORED AGENTS. BOLD IS THE BEST OF THE THREE.
CategorynA9 A7 A6 Mean
Multi-Step 11 0.7760.7800.650 0.457
Fluids & Spills 20 0.7580.7620.645 0.432
Mechanics & Motion 400.7540.740 0.625 0.467
Energy & Heat 130.7290.701 0.610 0.455
Trajectory & Dynamics 200.7270.710 0.641 0.455
Rotation & Torque 70.6840.671 0.588 0.441
Fluids & Pouring 20 0.6610.6650.555 0.406
Elasticity & Deform. 190.6380.625 0.541 0.412
Force & Grip 20 0.6330.6370.580 0.422
Risk & Edge Cases 30 0.5730.5780.512 0.428
category for both (0.780 and 0.776), although all 11 of its
cases are Level 3, and Fluids & Spills is second. Chaining
several principles is not by itself what makes a problem hard
here, though with only 11 Multi-Step cases (and 7 in Rotation
& Torque) these two categories are the least certain rows
in the table. The weak spots are safety-critical edge cases,
contact-force constraints, and elastic deformation. Fluids &
Pouring, last by the pooled mean, is only mid-table for the
top two agents.
A9 and A7 each lead in five of the ten categories. The
gap is 0.028 at most (Energy & Heat) and 0.005 or less
in five categories. We do not read this as specialization,
for example retrieval for rigid-body problems and code for
numeric constraints, because single runs cannot support that
reading. A6 is third everywhere, so retrieval alone gives
steady but lower performance.
D. Technique Effectiveness
Overall scores improve over the vanilla baseline by 77%
for hidden reasoning (A2), 146% for chain-of-thought (A3),
249% for RAG (A6), 319% for Python (A7), and 331% for
the hybrid (A9). These figures mix the effects of technique,
model, and rubric, so we take the controlled comparisons
one at a time.
Visible CoT (A3 vs. A1, same model).This is the cleanest
comparison. CoT raises the overall score from 0.157 to
0.386, but nearly all of the gain is in the reasoning component
(0.112 to 0.620). Numeric accuracy barely moves (0.264 to
0.284).
Hidden vs. visible reasoning (A2 vs. A3).The two differ in
model as well as technique. A3 scores higher overall (0.386
versus 0.278), yet A2 has much higher numeric accuracy
(0.685 versus 0.284) and motion score (0.570 versus 0.401).
A3 wins becauseS reasrewards an exposed trace, which A2
does not produce. This supports the practical point that a
visible trace can be audited before a robot acts on it. It does
not show that visible reasoning improves physical accuracy,
and on numeric accuracy the ranking reverses.
Retrieval (A6 vs. A2, same model).Retrieval raises nu-
meric accuracy from 0.685 to 0.811 and motion from 0.570
to 0.648. The reasoning score also rises, from 0.120 to 0.548,
but part of that comes from A6 exposing a trace and A2
not doing so. The numeric and motion gains are the cleaner

evidence. Comparing A6 with A3 (0.811 versus 0.284) looks
like a test of retrieval but is not one, since A3 runs on the
weaker GPT-4o. A2 reaches 0.685 with no retrieval at all, so
most of that gap is probably model quality.
Python (A7 vs. A6) and the hybrid (A9 vs. A7).As
Section IV-B shows, the 11-point gain from A6 to A7 (20%
relative) is mostly the tool term and the reasoning score, not
numeric accuracy. A9 and A7 are indistinguishable on the
tool-free composite.
Tool use looked like this. A6 retrieved 4.2 knowledge-base
entries per case on average, with a 92% retrieval success
rate. A retrieval counts as successful when at least one of
the top five entries contains the principle or formula the case
needs and is relevant enough to support the agent’s reasoning.
A7 ran code in 78% of cases (median script length 12
lines), most often for quadratic kinematics, numeric energy
integration, and vector arithmetic on forces and torques. A9
used RAG in 89% of cases, Python in 72%, and both in 68%,
so the hybrid bonus applied in 136 of 200 cases.
E. Failure Modes and Difficulty Scaling
The two baselines fail in predictable ways. Of their
errors, 42% come from choosing the wrong formula, 31%
from arithmetic, and 18% from unit inconsistencies such as
silently mixing m/s and km/h. The tool-augmented agents
fail at a higher level: 65% of their errors are constraints
that were missed entirely, such as nonzero kinetic friction
or an implicit torque limit; 22% come from simplifications
in the simulator (A8’s step size and contact model); and
13% are genuine edge cases such as division by a near-zero
mass. Some gaps show up in nearly every agent: incomplete
decomposition, such as missing tension or drag (27% of
cases); causal errors, treating correlation as causation (19%);
and constraint violations, such as a gripper force above a
stated limit (15%). We did not check whether these error
types persist on other benchmarks.
The AutoGen debate system [12] failed for a mundane rea-
son. Context was not shared properly between Solver, Critic,
and Refiner, so the last two often worked from unrelated
information, and only 8 of 200 cases finished with a usable
result. This tells us about the difficulty of orchestrating multi-
agent state, not about whether debate helps, since earlier
work reports gains when the setup is threaded correctly [11].
It does show how quickly engineering overhead can swallow
the benefit of an idea.
Casefg 014(Force & Grip) shows the difference be-
tween agents:a gripper must lift a 0.8 kg book withµ s=
0.4; what minimum normal force is needed?A1 answers
“apply 8 N,” mistaking the book’s weight for the normal
force and never using friction. A6 and A9 both compute
Ff=mg= 7.85 Nand then, fromF f=µ sFN, obtain
FN= 7.85/0.4 = 19.6 N. Both are correct, but A9’s
trace writes the constraintµ sFN≥7.85explicitly and calls
Python for the division, so the answer is tied to a constraint
someone can check.
Scores fall as difficulty rises for every agent, at different
rates. A9 loses about 25% of its score from Level 1 toLevel 3. A7 and A9 keep roughly 74–75% of their Level
1 performance at Level 3, against about 36% for the vanilla
baseline, and A3 keeps 53% against 40% for A2 (measured
on the composite, which rewards A3’s visible trace). These
ratios need a warning: the benchmark has only 4 Level
1 cases, so each Level 1 average rests on a handful of
predictions and the ratios are very noisy. We present them
as illustrative, not as evidence about how architectures scale
with difficulty. A proper test needs a benchmark with more
Level 1 and Level 2 cases.
V. DISCUSSION
We draw four tentative lessons. First, tool-augmented
agents with an exposed derivation beat prompt-only agents
on both the full and the tool-free composite, and a visible
trace can be audited before a robot acts. Second, the two
tools help in different ways. Retrieval improved numeric and
motion accuracy over the same model without it (A6 vs.
A2), which fits the idea that it fixes wrong formulas and
constants, the errors code execution is least able to catch.
Code execution helped mainly the process components of
the rubric, since numeric accuracy did not change between
A6 and A7. Third, stacking retrieval on code execution
showed no benefit beyond the tool term that rewards it, so
a second tool should be justified by a task-quality metric
instead of the composite. Fourth, the weakest categories for
the strongest agents are safety-critical edge cases, grip-force
constraints, and elastic deformation, which are the places
where a confident wrong answer costs a robot the most.
Limitations.We tested only two models, both from one
vendor (GPT-4o and GPT-5.1). With so few models we
cannot separate what belongs to an architecture from the
strengths and weaknesses of these particular models, and
technique is partly confounded with model (A1 and A3
versus the rest). The benchmark data are not released.
Whether the patterns hold for other model families or for
open-weight models is open. All results are single-run point
estimates with no variance, so small margins such as the
0.018 between A9 and A7, and the category differences,
should not be over-read. The benchmark is skewed toward
Level 3 (158 of 200 cases) and its categories range from 7
to 40 cases, so difficulty-scaling and small-category results
are weak evidence. The composite favors tool use and
visible traces by design, and its weights are one reasonable
choice among many. A4 was not scored and A5 failed
for an implementation reason, so the multi-agent result is
inconclusive, not negative. Ground truth is analytic, so sensor
noise, unmodeled friction, and mechanical compliance are
outside the benchmark. A8’s text-based scores are heuristic
and not comparable with the LLM agents.
Reproducibility.The scoring formulas and weights are
in Section III-C, and the agent designs are described in
Section III-B. The benchmark cases, prompts, and knowledge
base are not publicly released, so the results cannot currently
be reproduced by others.
Future work.The next steps are repeated runs with
variance for the top agents; a model-matched ablation that

uses one base model for every agent; other model families;
more coverage of contact mechanics, deformable bodies,
granular media, and multi-phase flow; tests of the best agents
on a real robot, which is the real check on whether text-only
reasoning transfers [19]; a corrected multi-agent system [11],
[12]; and a human baseline on the same 200 cases.
VI. CONCLUSION
On 200 robotics-oriented physics problems, LLM agents
with tools and a visible derivation clearly outperform prompt-
only agents: 0.676 versus 0.157 on the full composite for the
best and worst agents, and 0.685 versus 0.205 on the tool-
free version. We could not show that combining retrieval
with code execution beats code execution alone. The hybrid’s
0.018 lead is smaller than the contribution of a rubric term
that rewards the combination, and single runs cannot settle
the rest. The most consistent weaknesses are safety-critical
edge cases, grip-force constraints, and elastic deformation,
while multi-step problems were among the easiest. Deciding
which of these patterns belong to the architectures and which
to the two models we tested will take repeated runs and
other model families. As LLMs move into robotic systems,
knowing where they fail at physics will matter for building
robots that are safe around people.
REFERENCES
[1] D. Driess et al., “PaLM-E: An embodied multimodal language model,”
inProc. ICML, 2023, pp. 8469–8488.
[2] A. Brohan et al., “RT-2: Vision-language-action models transfer web
knowledge to robotic control,” inProc. CoRL, PMLR 229, 2023, pp.
2165–2183.
[3] M. Ahn et al., “Do as I can, not as I say: Grounding language in
robotic affordances,”arXiv:2204.01691, 2022.
[4] J. Wei et al., “Chain-of-thought prompting elicits reasoning in large
language models,”arXiv:2201.11903, 2022.
[5] X. Wang et al., “Self-consistency improves chain-of-thought reasoning
in language models,”arXiv:2203.11171, 2022.
[6] W. Chen, X. Ma, X. Wang, and W. W. Cohen, “Program of thoughts
prompting: Disentangling computation from reasoning for numerical
reasoning tasks,”arXiv:2211.12588, 2022.
[7] L. Gao et al., “PAL: Program-aided language models,” inProc. ICML,
2023.
[8] T. Schick et al., “Toolformer: Language models can teach themselves
to use tools,”arXiv:2302.04761, 2023.
[9] S. Yao et al., “ReAct: Synergizing reasoning and acting in language
models,”arXiv:2210.03629, 2022.
[10] P. Lewis et al., “Retrieval-augmented generation for knowledge-
intensive NLP tasks,” inProc. NeurIPS, vol. 33, 2020, pp. 9459–9474.
[11] Y . Du, S. Li, A. Torralba, J. B. Tenenbaum, and I. Mordatch, “Improv-
ing factuality and reasoning in language models through multiagent
debate,”arXiv:2305.14325, 2023.
[12] Q. Wu et al., “AutoGen: Enabling next-gen LLM applications via
multi-agent conversation framework,”arXiv:2308.08155, 2023.
[13] Y . Bisk, R. Zellers, R. Le Bras, J. Gao, and Y . Choi, “PIQA: Reasoning
about physical commonsense in natural language,” inProc. AAAI,
2020.
[14] K. Cobbe et al., “Training verifiers to solve math word problems,”
arXiv:2110.14168, 2021.
[15] D. Hendrycks et al., “Measuring mathematical problem solving with
the MATH dataset,” inProc. NeurIPS Datasets and Benchmarks, 2021.
[16] A. Lewkowycz et al., “Solving quantitative reasoning problems with
language models,” inProc. NeurIPS, 2022.
[17] E. Todorov, T. Erez, and Y . Tassa, “MuJoCo: A physics engine for
model-based control,” inProc. IROS, 2012, pp. 5026–5033.
[18] E. Coumans, “PyBullet: A Python module for physics simulation for
games, robotics and machine learning,” GitHub repository, 2016.
[19] J. Tobin et al., “Domain randomization for transferring deep neural
networks from simulation to the real world,” inProc. IROS, 2017.