# Influence Is Not Support: Detect Disagreement, Verify Support in Retrieval-Gated Medical QA

**Authors**: Prashanth Kumar Murali

**Published**: 2026-12-08 06:29:45

**PDF URL**: [https://arxiv.org/pdf/2612.12552v1](https://arxiv.org/pdf/2612.12552v1)

## Abstract
Counterfactual retrieval gates admit evidence when it changes a model's answer. We show that this signal measures influence, not support. We asked 500 PubMedQA questions (150 exploratory, 350 held out) with a 17-passage retrieval pool that held the question's source abstract, no abstract, or the abstract of a similar study with a different conclusion. On the held-out questions, gpt-4.1's answer moved on 32-33% of questions in each arm, and paired 90% intervals rule out differences larger than about 8 points. A cheap-scout gate built on movement admitted evidence at rates within the same bound (margin chosen post hoc). Movements helped when the source was present and mostly hurt when it was absent, and the gate cannot tell which. A verifier that must quote the passage establishing the answer accepted 74% of answers with the source abstract and 6-7% without it. Falling back to the closed-book answer when no support is found came within about 3 points of naive RAG where the source was present and closed-book where it was not. Verifying only answers that disagree with closed-book costs half as much as verifying everything, though still twice naive RAG. In the pre-registered test, all three primary hypotheses held after Holm correction, and two of them follow largely from the design. The pooled gain over naive RAG (0.635 vs. 0.538) reflects the experiment's mixture, in which two pools in three lack support, so we report it as a function of how often the source is present. In a post-hoc arm where the source abstract was edited to support another answer, answers followed the edit, and support verifiers accepted 70% (Sonnet) and 90% (gpt-4.1) of naive answers, about as often as with the unedited source, because they cannot tell that the passage itself is wrong. Answer movement can flag answers worth checking, but a separate support test must decide whether the passage backs the answer.

## Full Text


<!-- PDF content starts -->

Influence Is Not Support: Detect Disagreement, Verify Support
in Retrieval-Gated Medical QA
Prashanth Kumar Murali
Independent Researcher
prasmurali@microsoft.com
Abstract
Counterfactual retrieval gates admit evidence
when it changes a model’s answer. We show
that this signal measures influence, not sup-
port. We asked 500PubMedQA questions ( 150
exploratory, 350held out) with a 17-passage
retrieval pool that held the question’s source
abstract, no abstract, or the abstract of a similar
study with a different conclusion. On the held-
out questions, gpt-4.1 ’s answer moved on 32–
33% of questions in every arm, and paired 90%
intervals rule out differences larger than about
8points. A cheap-scout gate built on move-
ment admitted evidence at rates within the same
bound (margin chosen post hoc). Movements
helped when the source was present and mostly
hurt when it was absent, and the gate cannot tell
which. A verifier that must quote the passage
establishing the answer accepted 74% of an-
swers with the source abstract and 6–7%with-
out it. Falling back to the closed-book answer
when no support is found came within about
3points of naive RAG where the source was
present and closed-book where it was not. Be-
cause the fallback can only change answers that
differ from closed-book, verifying only those
disagreements costs half as much as verifying
everything, though still twice naive RAG. In the
pre-registered test, all three primary hypotheses
held after Holm correction, and two of them fol-
low largely from the design. The pooled gain
over naive RAG ( 0.635 vs.0.538 ) reflects the
experiment’s mixture, in which two pools in
three lack support, so we report it as a function
of how often the source is present. The neigh-
bouring study did not pull answers toward its
own conclusion, so it tests irrelevant evidence.
In a post-hoc arm where the source abstract was
edited to support another answer, answers fol-
lowed the edit, and support verifiers accepted
70% (Sonnet) and 90% (gpt-4.1 ) of naive an-
swers in that arm, about as often as with the
unedited source, because they judge an answer
against the passage and cannot tell that the pas-
sage is wrong. Answer movement can identifyanswers worth checking, but a separate support
test is needed to decide whether the passage
backs the answer. Code, logs, and the pre-
registration: https://github.com/PKM100/
influence-not-support.
1 Introduction
Retrieval-augmented generation (Lewis et al.,
2020) helps a model only when the retrieved text
supports a better answer than the model would give
alone. In medicine, where strong models already
carry much of the needed knowledge, plausible but
irrelevant passages can pull a correct answer off
course (Shi et al., 2023; Xie et al., 2024; Wu et al.,
2024). Adaptive retrieval methods therefore decide
whetherto use retrieved evidence (Mallen et al.,
2023; Jeong et al., 2024; Asai et al., 2024; Yan et al.,
2024). One family of such gates is counterfactual.
It asks the model with and without the evidence and
admits the evidence only when itchangesthe an-
swer (Murali, 2026a). Answer movement is cheap,
needs only black-box access, and measures the evi-
dence’s marginal influence on this question.
Influence is not support. An abstract can move
an answer because it settles the question, but also
because it is on-topic and persuasive about adif-
ferentquestion. Prior work found that movement
predicts the size of the evidence’s effect but not its
sign (Murali, 2026a). Here we test the distinction
directly, asking each PubMedQA (Jin et al., 2019)
question three times, with retrieval pools of the
same size that differ in one passage:
•thesourceabstract the question was written
from;
•noabstract;
•adifferent-label study: the most similar other
PubMedQA abstract whose study reached a
different conclusion (registered as the “con-
trary” arm).
1
arXiv:2612.12552v1  [cs.CL]  8 Dec 2026

Only the first arm contains support, so a signal
that tracks support should fire there and much less
elsewhere.
Contributions.
1.Movement by arm.Answer movement,
and the admission decisions of a cheap-scout
gate built on it, fire at rates within about 8
points of each other (paired 90% intervals)
whether or not the pool holds the supporting
abstract (margin chosen post hoc). Most an-
swer changes help when the source abstract
is present and harm when it is absent, and
the binary movement gate loses this direction
(§4.1).
2.Quote-level support.A model verifier that
must quote the passage establishing the an-
swer accepts most answers in the source arm
and few in the others. In the source arm it
accepts correct moved answers far more of-
ten than wrong ones, but this contrast partly
measures whether the question’s own study is
in the pool, and our only unassisted human
check disagreed with it (§4.2).
3.Verification and its trigger.Falling back to
closed-book when support is missing comes
within about 3points of naive RAG where the
source is present and closed-book where it is
absent, and we give its value as a function of
source prevalence. Verifying only the answers
that disagree with closed-book gives the same
accuracy as verifying everything at half the
cost. At an equal budget the answer model’s
own disagreement is a better trigger than a
weaker scout’s, though that comparison does
not separate signal from model strength (§4.3–
4.4).
4.A pre-registered test.We found these effects
on an exploratory sample of 150questions
(Appendix C), then registered three primary
hypotheses and tested them on 350fresh ques-
tions with Holm correction (§3). H1 and H3
largely follow from the arm design. H2 is
also partly implied, since movement marks
exactly the answers the fallback can change,
so it mainly measures how much a weaker
scout loses.
5.Two boundaries.The different-label neigh-
bour does not pull answers toward its ownconclusion, so the registered design tests ir-
relevant evidence. In a post-hoc arm where
the source abstract is edited to support another
answer, answers follow the edit and the sup-
port verifier accepts them (§4.5). In a small
exploratory MedQA run, quote-level support
did not reliably help with textbook evidence,
which supplies facts bearing on an answer
without stating it (§4.6).
We release the harness, prompts, pre-registration,
and per-question traces.
2 Influence, support, and verified gating
Answers and movement.For a question qwith
options, an answer model Mgives a closed-book
answer a0=M(q) and an evidence answer aE=
M(q,P) given a retrieval pool P.Naive RAGre-
turns aE.Movementis m=1[a E̸=a 0]: the pool
influenced the answer.
Movement gates.The flip gate of Murali (2026a)
returns a0when nothing moves. When the answer
moves, an evaluator filters the pool to the passages
that bear on the answer, and the model re-answers
on that filtered context. In acascade, a cheapscout
model runs the closed-book and full-pool probes.
If the scout’s answer moves, the expensive answer
model reads the filtered evidence, and otherwise
it answers closed-book. Either way, admission is
decided by influence.
Support verification.A verifier Vsees the ques-
tion, a candidate answer and the passages it was
given. It must return{supported, doc, quote}.
A “supported” verdict counts only if the quote is
non-empty and its first 120characters occur ver-
batim in a passage, after lower-casing and collaps-
ing whitespace and punctuation. Vcannot assert
support without pointing to it. An unparseable or
missing verdict counts as a rejection. Through-
out, “support” means this verdict: a model’s judg-
ment that a quoted passage states the answer. It
is judged against the passage, which may itself be
wrong, and we have not validated it against inde-
pendent human judgment (§4.2). When Vrejects
an evidence answer, the policy returns the answer
model’s closed-book answer a0. Our verifier is
claude-sonnet-5.5 , from a different model fam-
ily than the answer models. A similar verifier ap-
pears as an optional stage in a serving system (Mu-
rali, 2026b); we evaluate it independently here. A
same-family verifier is evaluated in §4.6.
2

Policies.We compare policies that differ inwhat
is verified andwhodecides:
•Verify all:verify every naive answera E.
•Verify disagreements:verify aEonly when
aE̸=a 0. Where aE=a 0, a rejection would
return the same answer, so this policy has ex-
actly the accuracy of verify-all and differs only
in cost.
•Gate + verifier:verify only the answers a
movement gate admits (4o-mini flip, or the
cascade with a 4o-mini scout and gpt-4.1
answers).
Thecondition-aware referenceanswers with naive
RAG when the source abstract is in the pool and
closed-book otherwise. It is not deployable, since
it is told which arm it is in, and either of its two
answers can still be wrong.
Triggers at equal budget.A trigger ranks an-
swers for verification. Given a budget b, the policy
verifies the top bfraction of answers, breaking ties
in a fixed random order, and returns naive answers
elsewhere. We compare four triggers:
•answer movement: gpt-4.1 ’s own aE̸=
a0.
•scout admission:the 4o-mini scout’s flip de-
cision.
•random.
•oracle:answers where verification changes
correctness for the better. This is an upper
bound.
Every trigger verifies the same answer, gpt-4.1
naive, so the comparison isolates the trigger.
3 Experimental design
Data and arms.We use the 1,000 expert-
labelled PubMedQA questions (Jin et al., 2019)
(yes/no/maybe). As in the original task, the con-
clusion section is withheld from the context. Each
pool has 17passages. The 16(or17) textbook pas-
sages are the top hits from the MedRAG textbook
corpus (Xiong et al., 2024). The three arms differ
only in the remaining passage:
•Source:the question’s own abstract, at a ran-
dom position.•None:one more textbook passage.
•Different-label study(“contrary” in the pre-
registration): the abstract of the PubMedQA
study whose question is most similar (Jac-
card over lower-cased alphanumeric tokens
minus a short stop list, mean 0.13) among
those whose labelled conclusion differs.
A different-label study is written in the same regis-
ter as the source, but it does not establish the answer
toq. Lexical similarity is low, so most neighbours
match the question’s topic but not its population or
intervention. The arm tests plausible but irrelevant
evidence, and we check below whether it also acts
as a conflict. In the none and different-label arms,
the right action is to ignore the evidence.
Models and cost.The answer model is gpt-4.1
and the scout is gpt-4o-mini , at temperature 0.
Costs are computed from logged tokens at list
prices and reported relative to gpt-4.1 naive RAG.
Verifying an answer means re-reading the passages.
Policies that fall back to a0also pay for a closed-
book call.
Exploratory and confirmatory samples.The
first150questions of a fixed shuffle (seed 1) formed
an exploratory study with the source and none arms
only (Appendix C). The effects in §1 were found
there, post hoc, among many comparisons. Before
analysing more data, we pre-registered three pri-
mary hypotheses (Appendix A; committed with a
timestamp while the new runs were in progress):
•H1:verify-disagreements beats naive RAG
on the three-arm mixture.
•H2:at the scout’s realised budget, the move-
ment trigger beats the scout trigger.
•H3:the verifier accepts more answers in the
source arm than in the contrary arm.
We test these hypotheses on questions 151–500.
Calls rejected by the provider’s rate limit were
retried until they succeeded, so no question was
excluded ( n=350 ). The tests use family-wise
α=0.05 with Holm correction. Everything else,
including every analysis added in revision (equiva-
lence bounds, signed movement, per-arm contrasts,
prevalence curves, tie robustness), is post hoc and
descriptive.
H1 and H3 follow largely from the design: an
arm without the source gives the verifier little to
3

Signal Source abstract No abstract Different-label study
gpt-4.1 answer moves 0.32 0.33 0.33
4o-mini scout admits (flip) 0.31 0.33 0.34
4o-mini flip admits 0.31 0.33 0.33
Verifier accepts naive answer 0.74 0.07 0.06
of moved answers 0.67 0.06 0.02
of scout admissions 0.81 0.07 0.06
Table 1: How often each signal fires, by arm (confirma-
tory sample). Rows 1–3 are influence signals and rows
4–6 the support check.
quote (H3), and a policy that reverts to closed-book
there must beat naive RAG on a mixture where
naive RAG is hurt (H1). They confirm that the
instrument works as intended. H2, the trigger com-
parison, is the one whose outcome the design does
not fix. The verifier prompt (Appendix B) was
designed after the exploratory logs had been seen.
Statistics.Every question appears in every arm,
so the question is the unit of analysis. For a policy
difference we average each question’s correctness
over the arms and report:
• the mean difference;
•a percentile bootstrap 95% CI over questions
(10k resamples);
• a two-sided sign-flip permutationp.
Rates in the same questions across two arms are
compared with exact McNemar tests.
4 Results
Unless stated otherwise, numbers are from the con-
firmatory sample ( n=350 questions, three arms
each). Table 1 gives the signals by arm, Table 2
what the moves and the verifier did, and Table 4
the policies.
4.1 Movement and admission by arm
gpt-4.1 ’s naive-RAG answer differed from its
closed-book answer on 32% of questions with the
source abstract, 33% with no abstract, and 33%
with a different-label study (McNemar: source vs.
none p=0.67 ; source vs. different-label p=0.87 ).
The scout gate admitted evidence on 31%,33%,
and34% (p=0.59 ;p=0.36 ). Because a non-
significant difference does not show equivalence,
we also report paired 90% bootstrap intervals,
which give a two one-sided test at the matching
margin (a margin that was not pre-registered). The
movement difference between the source and none
arms lies in [ −7.1,+4.0] points, and between
source and different-label in [ −6.6,+4.9]. Forscout admission the widest interval is [ −8.3,+2.0].
Any difference in how often these signals fire is
therefore at most about 8points, against a 68-point
difference in verifier acceptance.
The moves themselves are not alike (Table 2,
left). With the source, 77 of 111 moves turned a
wrong closed-book answer right and 16 turned a
right one wrong. Without it, the counts reverse: 22
helped and 74 hurt with no abstract, and 19 helped
and 69 hurt with the different-label study. Textbook
passages alone moved a third of yes/no/maybe an-
swers, and most of those moves leave “yes” ( 88
of 117, to “no” or “maybe”): general background
that does not report the finding seems to read as
evidence against it. Whether a changed answer
becomes correct or incorrect shows the direction
of the evidence’s effect, and the binary movement
indicator used by gates does not retain that infor-
mation.
Is the different-label study a conflict?If it ar-
gued against the answer, moves should land on
its label. In 37 of 114 moves they did (32%),
and across all questions the naive answer matched
the neighbour’s label (31%) about as often as the
closed-book answer did (29%; McNemar p=0.63 ).
On every measure we have (movement, direction,
accuracy) the arm behaves like the none arm, as
plausible but irrelevant evidence.
4.2 Support verification by arm
The verifier accepted the naive answer on 74%
of source-arm questions, 7%of none-arm ques-
tions, and 6%of different-label questions. Source
vs. different-label is H3 ( p<10−62;pHolm<10−61).
Restricted to answers that moved, acceptance was
67%,6%, and 2%. The different-label arm also
contains an abstract, yet its answers were accepted
no more often than in the none arm (p=0.3).
Within the source arm, the verifier accepted 84%
of correct moved answers and 26% of wrong ones
(Table 2, right). Of the source-arm moves it re-
jected, 13 were fixes and 12 were harms, so there
its net effect is nil. In the other arms rejections fixed
71 and 68 answers against 20 and 18 harms. These
are verdicts of one model checked against bench-
mark labels (see the limitations after Section 6).
A post-hoc support audit.One author labelled
120 confirmatory cells, stratified by arm, verdict
and correctness (Table 3). For each, they saw the
question, the naive answer and the passage the ver-
ifier cited (or, if it rejected, the source-slot abstract
4

Moved answers vs. closed-book Verifier on moved answers
Arm moved help hurt both accept: right / wrong reject: fix / harm / neutral
Source 111 77 16 18 65 9 13 12 12
No abstract 117 22 74 21 2 5 71 20 19
Diff.-label study 114 19 69 26 1 1 68 18 26
Table 2: What moved answers did, by arm (confirmatory sample).Help: closed-book wrong, naive right.Hurt: the
reverse.Both: both wrong. Right: the verifier’s verdict on the moved answers. A rejection reverts to closed-book
and is afixif that is right and the naive answer was wrong, aharmin the reverse case, andneutralif both are wrong.
or top textbook hit), blind to arm and verdict, and
rated whether the passage supports the answer. To
save effort, 100 items were pre-labelled by a model
of a third family ( gemini-4-argon ) for the anno-
tator to approve or correct, and 20 random items
were labelled from scratch to check anchoring. The
check failed: the annotator kept the suggested sup-
port label on 98 % of pre-filled items but matched it
on only 40 % of blank ones (direct vs. not: Cohen’s
κ=−0.01 ). On the blank items the annotator
agreed with the verifier on 6 of 20 (14 were source-
arm), the pre-labeller on 16. The pre-filled labels
therefore largely reflect a second model. We do
not report the audit as validation of the verifier, and
give no precision or recall: on this stratified, an-
chored sample they would measure model–model
agreement.
The audit shows three descriptive patterns,
which come from one anchored author-annotator
and are not independent evidence. First, in the
arms without the source, every rejected answer (15
none, 15 different-label) lacked direct support in
the shown passage. Second, supported answers
were not always correct: in the source arm, 16 of
25 wrong answers were rated directly supported by
the source abstract, and the annotator’s own answer
from the passage matched the PubMedQA label on
54 % of 59 source-arm items. A source abstract
often supports more than one of yes/no/maybe, and
the verifier’s 30 source-arm rejections included 19
rated directly supported, consistent with its nil net
effect there. Within the source arm, the verdict
carries little information, and the separation be-
tween arms comes mostly from whether the source
is present. Third, when the verifier accepted an
answer in an arm without the source, the passage it
cited usually supported that answer (12 of 15 none,
10 of 15 different-label), though it was almost never
the question’s own study.Arm VerifiernDirect Infer. Insuff. Contra. Same study
Source accept 30 24 4 1 1 26
Source reject 30 19 8 1 2 30
None accept 15 12 1 2 0 0
None reject 15 0 2 13 0 0
Different-label accept 15 10 2 3 0 1
Different-label reject 15 0 0 15 0 0
Table 3: Post-hoc support audit (one annotator, 100 of
120 items pre-labelled by a third-family model; see text
for anchoring). Columns give the annotator’s rating of
whether the shown passage supports the naive answer,
and how many passages came from the question’s own
study.
4.3 Verified policies
On the three-arm mixture, naive RAG scored
0.538 and closed-book 0.577 . Verifying disagree-
ments (H1) scored 0.635 (∆=+0.097 , 95% CI
[+0.062,+0.131] ,p<0.001 ;pHolm<0.001 ) and
beat closed-book by +0.058 [ +0.043, +0.074].
Its cost was 199% of naive RAG’s, half of verify-
all’s (403% ) but twice naive. Because the fallback
cannot change an answer that already agrees with
closed-book, verify-disagreements equals verify-
all by construction, and the saving is the share of
answers that do not move.
With the source, verify-disagreements was
close to naive RAG ( +0.003 [ −0.023, +0.031])
and kept its +0.174 lead over closed-book.
Without it, it was close to closed-book (none:
−0.003 [−0.014, +0.009]; different-label: +0.000
[−0.009, +0.009]) and recovered what naive RAG
lost. It matched the accuracy of the condition-
aware reference ( 0.635 ), which is told the arm. Its
improvement over naive RAG came from the none
and different-label arms, where it reverted answers
affected by irrelevant evidence.
The pooled numbers therefore depend on how
often the source is present. Fig. 1 reweights the
per-arm results, and naive RAG beats closed-book
only when more than 46% of pools hold the source.
Verify-disagreements is at or above closed-book at
every prevalence (equal at 0, ahead by +0.177 at
1) and never reliably below naive RAG, although
5

Policy Source abstract No abstract Different-label study All∆vs naive [95% CI]pCost
gpt-4.1 closed-book 0.577 0.577 0.577 0.577+0.039[−0.004,+0.081] 0.08 2%
gpt-4.1 naive 0.751 0.429 0.434 0.538 – – 100%
gpt-4o-mini naive 0.729 0.460 0.460 0.550+0.011[−0.025,+0.047] 0.57 8%
gpt-4o-mini flip 0.734 0.480 0.497 0.570+0.032[−0.005,+0.070] 0.10 10%
Cascade flip 0.677 0.500 0.531 0.570+0.031[+0.001,+0.061] 0.05 19%
gpt-4o-mini flip + verifier 0.729 0.551 0.546 0.609+0.070[+0.026,+0.116] 0.003 42%
Cascade flip + verifier 0.683 0.589 0.586 0.619+0.081[+0.043,+0.118]<0.001 52%
Verify disagreements 0.754 0.574 0.577 0.635+0.097[+0.062,+0.131]<0.001 199%
Verify all (gpt-4.1 naive) 0.754 0.574 0.577 0.635+0.097[+0.062,+0.131]<0.001 403%
Condition-aware reference0.751 0.577 0.577 0.635+0.097[+0.064,+0.129]<0.001 100%
Table 4: Accuracy by arm, the three-arm mean (“All”), and the difference from gpt-4.1 naive RAG with a question-
clustered bootstrap CI and permutation p(confirmatory sample, n=350 ). Only the H1 row (verify disagreements) is
a registered test. The others are descriptive. Cost is relative to gpt-4.1 naive RAG. The condition-aware reference
uses naive RAG in the source arm and closed-book otherwise. It needs to know the arm, so it is not a deployable
policy, and its cost entry is a placeholder.
0.0 0.2 0.4 0.6 0.8 1.0
fraction of queries whose pool holds the source0.450.500.550.600.650.700.75accuracy Closed-book
Naive RAG
Verify disagreements
Cascade + veri fier
Condition-aware ref.
Figure 1: Accuracy as the fraction of queries whose
pool holds the source abstract varies (the rest are split
between the none and different-label arms), from per-
arm confirmatory accuracies. The vertical line is the
experiment’s1/3.
its advantage over naive RAG shrinks to zero as
the source becomes always present. It is the better
default only when one does not know how often
retrieval finds the right source. The registered three-
arm mixture is an experimental prior and need not
match any deployment distribution.
Cheap gates without a verifier, the scout ( 0.570 )
and the cascade ( 0.570 ), stayed close to naive
(∆=+0.031 , 95% CI [+0.001,+0.061] ,p=0.05
for the cascade). Adding the verifier to the cascade
scored 0.619 at52% of naive cost, ∆=−0.016 ,
95% CI [−0.030,−0.003] ,p=0.031 against verify-
all, which makes it a cheaper operating point that
gives up a little accuracy.
4.4 Triggers at equal budget
A deployment may afford only some verifications.
Fig. 2 ranks answers by each trigger and verifies
the top fraction. The answer model’s own move-
0.0 0.2 0.4 0.6 0.8 1.0
fraction of answers veri fied0.540.560.580.600.620.640.660.68accuracy (all arms)random
answer movement (gpt-4.1)
scout admission (4o-mini flip)
oracle (upper bound)Figure 2: Accuracy as a function of the fraction of
answers sent to the verifier, under four triggers (con-
firmatory sample). Vertical lines mark each trigger’s
natural budget. The oracle verifies exactly the answers
the verifier would fix.
ment fires on 33% of answers, and the scout on
32%. At the scout’s budget, the movement trig-
ger beat the scout trigger (H2: ∆=+0.040 , 95%
CI[+0.017,+0.063] ,p=0.0011 ;pHolm=0.0011 ).
The registered test breaks ties among equally
ranked answers with one fixed random order. Over
1000 tie orders the difference ranged from +0.038
to+0.044 (mean +0.040), and every one gave
p≤0.004 , so H2 does not depend on the
seed. The gap is smaller than in the exploratory
sample ( ∆=+0.067 , 95% CI [+0.030,+0.107] ,
p<0.001), as expected after selection.
At the same budget, against random selection
(over 200random draws), the movement trigger
gained +0.066 [ +0.054, +0.079] and the scout
+0.026 [ +0.014, +0.038]. The scout is better than
random, contrary to the exploratory sample, but re-
covers well under half of what the answer model’s
6

own disagreement does. H2 compares two trig-
gers from different models, so it does not separate
the kind of signal from the strength of the model
that produces it. The answer model’s movement
also marks exactly the answers the fallback can
change, so it reaches verify-all’s accuracy at its
natural budget. The oracle, which verifies only
answers the verifier would fix, reaches 0.683 : the
verifier also overturns some correct answers, so
the remaining headroom depends on the verifier
itself. These trigger-budget costs count verification
calls only, and the movement trigger also needs the
closed-book call, which every fallback policy pays
anyway.
4.5 Post hoc: a synthetic conflict
Because the different-label study did not pull an-
swers toward its conclusion, we added two arms
after the confirmatory analysis, on 200of the con-
firmatory questions (Table 5). In thecounterfac-
tualarm, claude-sonnet-5.5 minimally edited
the source abstract so that the same study sup-
ports a different answer. A different-family check
(gpt-4o-mini , reading only the question and the
edit) gave the target answer for 168/197 (85%)
of usable edits and the original label for 76% of
unedited abstracts. In thesame-labelarm, the most
similar other abstract with thesamelabel replaced
the source, controlling for a neighbouring study
without a conflicting conclusion.
The edited abstract acts as a conflict. gpt-4.1 ’s
answer moved on 55% [48, 62] of questions,
against 35% [29, 42] with no abstract ( p<10−4).
Of these moves, 74% [65, 81] landed on the coun-
terfactual’s label, against 23% [15, 34] of no-
abstract moves landing on that same label. A paired
test of moving onto that label at all, counterfactual
against no abstract, gave p<10−18. Naive accuracy
fell to 12% [8, 17]. Restricted to validated edits,
80% [71, 87] of moves landed on the edit’s label
and naive accuracy was 6%[3, 11]. The same-label
study moved answers about as often as no abstract:
27% [20, 35] of the 132questions with complete
runs ( p=0.15 ), though naive accuracy was higher
(51% [42, 59] vs. 0.438 ,p=0.012 ). This is a pro-
visional result, not a test of equivalence.
Support verification also fails in this arm. The
edited abstract belongs to the question’s own study
and states the wrong answer, so Sonnet accepted
70% [63, 76] of naive answers in the counterfac-
tual arm ( 77% [70, 83] on validated edits), against
8%[5, 13] with no abstract. Sonnet also wrotethe edits, but the failure does not depend on that:
with the same prompt, gpt-4.1 accepted 90% [85,
93] (92% [86, 95] on validated edits). On the
128 questions with every arm available, verify-
disagreements scored 0.242 in that arm, above
naive RAG ( 0.102 ) but far below closed-book
(0.578 ). The movement gate also fails here: it
fires more often than in any other arm, admitting
the edited evidence. Our support measure only
checks the answer against the retrieved passage, a
limitation the post-hoc audit (§4.2) also points to.
Table 5 also reports two cheaper verifiers on the
registered arms. With gpt-4.1 as its own veri-
fier, acceptance was 90% [85, 93] in the source
arm and 16% [12, 22] and 18% [13, 23] without
it, against Sonnet’s 71%,8%and6%. The same-
family verifier is more lenient everywhere, with
a higher false-accept rate when the source is ab-
sent, and verify-disagreements with it scored below
Sonnet’s on the 195questions with both verifiers,
over the three registered arms and the counterfac-
tual arm ( ∆=+0.033 , 95% CI [+0.014,+0.055] ,
p=0.0042 ). A single-pass baseline, in which
gpt-4.1 answers and quotes in one call, produced
a verbatim quote on 99% [96, 100] of source-arm
questions but also on 52% [46, 59] without the
source. Quoting alone separates the arms only
weakly and passes about half of the answers that
lack the source, so the separate verification call
produces the sharper split. In accuracy, though, the
single-pass baseline was within noise of Sonnet
verify-disagreements on the arms where both were
collected ( ∆=+0.020 , 95% CI [−0.016,+0.059] ,
p=0.41 ), at about half its cost, so the case for the
second call rests on acceptance behaviour more
than on accuracy.
4.6 Textbook evidence (MedQA)
Quote-level support assumes that a passage can
state the answer. Textbook passages for MedQA vi-
gnettes rarely do: they supply facts from which the
answer follows. In the small exploratory MedQA
runs (Table 8, n=150 ), Sonnet accepted 4/46 scout
admissions, and adding it moved gpt-4o-mini flip
from0.727 to0.700 , a difference of four questions
that is well within noise. Verify-all on gpt-4.1
moved MedQA accuracy from 0.853 to0.880 , also
four questions and within noise. When no pas-
sage directly states the answer, the verifier often
rejects the evidence answer and returns the closed-
book answer, which can help only if closed-book
is strong. The small sample supports this reading
7

only as a hypothesis. Weaker verifiers did not help:
Haiku accepted 44/83 source-arm admissions and
gpt-4.1 accepted 70/83 but also 8/86 none-arm
ones.
5 Related work
Adaptive retrieval.Gates decide whether to re-
trieve from entity popularity (Mallen et al., 2023),
question complexity (Jeong et al., 2024), self-
knowledge (Wang et al., 2023), low-confidence
tokens (Jiang et al., 2023), reflection tokens (Asai
et al., 2024), or a retrieval evaluator (Yan et al.,
2024). Self-Route lets the model declare the con-
text insufficient (Li et al., 2024). Counterfactual
gating decides after seeing whether the evidence
moves the answer (Murali, 2026a). We test whether
this signal separates supporting from irrelevant evi-
dence.
Context sufficiency and knowledge conflict.
Joren et al. (2025) ask whether retrieved context
is sufficient to answer, and find that models often
answer, and err, when it is not. Work on knowl-
edge conflict shows that models follow coherent
counter-evidence (Xie et al., 2024; Longpre et al.,
2021). ClashEval quantifies when models adopt
wrong retrieved content over a correct prior (Wu
et al., 2024). Distractors degrade answers even
when irrelevant (Shi et al., 2023). Our registered
different-label arm, a real study about a neighbour-
ing question, turned out to act as an irrelevant dis-
tractor. A post-hoc arm with a minimally edited
source abstract supplies a synthetic conflict. We
measure what each does to a gate and a verifier as
well as to a reader.
Attribution and verification.Attribution evalua-
tion (Rashkin et al., 2023), citation generation (Gao
et al., 2023b) and post-hoc revision (Gao et al.,
2023a) ask whether output is supported by a source.
Context attribution (Cohen-Wang et al., 2024) and
context-aware decoding (Shi et al., 2024) measure
or amplify the context’s influence on the output,
the quantity a movement gate uses. Our verifier
is a strict, quote-constrained support test, and we
evaluate which answers should be sent to it and
measure the resulting accuracy and cost.
Cascades.FrugalGPT (Chen et al., 2024) and
AutoMix (Aggarwal et al., 2024) escalate from
cheap to expensive models on low confidence. Our
scout plays the same economic role for evidence
admission. We find that the scout’s influence signal,from a weaker model, is a worse trigger than the
answer model’s own (§4.4).
6 Conclusion
Answer movement is a cheap, black-box measure
of how much retrieved evidence matters to a ques-
tion. It is not a measure of whether the evidence
is right. A neighbouring study with a different
conclusion moves answers about as often as the
source abstract (within about 8points), gates built
on movement admit both, and the binary movement
signal discards the sign that distinguishes them. A
quote-level support check separates the arms, and
falling back to the closed-book answer when sup-
port is missing keeps naive RAG’s accuracy where
the source is present and closed-book’s where it is
absent. The two signals compose: movement says
which answers to check, and support says which to
keep. When the share of retrievals that find the right
source is unknown or modest, we recommend veri-
fying disagreements, at about twice naive RAG’s
cost. When it is reliably high, naive RAG is as ac-
curate and cheaper. Neither signal defends against
a passage that plausibly states a wrong answer.
Limitations
•What “support” means here.The verifier’s
verdicts are one model’s judgments. The
quote check guarantees only that the cited text
exists in a passage. It does not check entail-
ment, and the prompt asks for the study’s own
result, which the source abstract is constructed
to contain. Our evidence that the verifier mea-
sures support, and not recognition of the ques-
tion’s parent study, is indirect: in the source
arm it accepts correct moved answers far more
often than wrong ones. We attempted a hu-
man audit, but model pre-labelling anchored
it and on the 20 independently labelled items
the annotator agreed with the verifier only 6
times (§4.2). Item-level validity of the verifier
is therefore unestablished, and an unassisted,
multi-annotator expert audit remains the most
important missing piece.
•Conflicting evidence defeats both signals.
The registered different-label arm turned out
to supply irrelevant evidence without a con-
flict. A post-hoc counterfactual arm, in which
the source abstract was edited to support an-
other answer, pulled answers toward the edit,
and the support verifier accepted them (§4.5).
8

Neither movement nor quote-level support
protects against a passage that plausibly states
a wrong answer. This needs source credibil-
ity or cross-document checks that we do not
study. The edits are LLM-made and 85% val-
idated by a second model, and a verifier of
another family failed on them too.
•Mixture dependence.The registered H1 ef-
fect is for a 1:1:1 arm mixture. Per-arm results
and Fig. 1 show how it changes, but real re-
trieval prevalence is unknown.
•Scope.One benchmark (PubMedQA,
yes/no/maybe), one answer model and scout
pair, and one cross-family verifier that costs
more per token than the answer model. We
have not separated the effect of verification
from that of consulting a second, stronger
model. The MedQA boundary rests on a small
exploratory sample.
•Generalisation.Temperature 0 with a single
seed. Costs use list prices that change. Pro-
prietary models may be updated behind fixed
identifiers. We log exact model IDs and run
dates.
Ethical considerations
This work concerns medical question answering,
but no system described here is intended or vali-
dated for clinical use. Answers were scored against
benchmark labels and were not reviewed by clini-
cians. A verifier that rejects unsupported evidence
reduces one failure mode, following plausible but
irrelevant studies, while leaving the model’s para-
metric errors in place. All data are public research
benchmarks (PubMedQA, MIT licence; MedQA;
the MedRAG textbook corpus) and contain no pa-
tient information. Models were accessed through
commercial APIs under their terms of use. AI as-
sistants were used for coding, running experiments,
and drafting and editing text, and the author re-
viewed all content and takes full responsibility for
it.
References
Pranjal Aggarwal, Aman Madaan, Ankit Anand, et al.
2024. AutoMix: Automatically mixing language
models. InAdvances in Neural Information Process-
ing Systems.Akari Asai, Zeqiu Wu, Yizhong Wang, Avirup Sil, and
Hannaneh Hajishirzi. 2024. Self-RAG: Learning to
retrieve, generate, and critique through self-reflection.
InInternational Conference on Learning Representa-
tions.
Lingjiao Chen, Matei Zaharia, and James Zou. 2024.
FrugalGPT: How to use large language models while
reducing cost and improving performance.Transac-
tions on Machine Learning Research.
Benjamin Cohen-Wang, Harshay Shah, Kristian
Georgiev, and Aleksander M ˛ adry. 2024. ContextCite:
Attributing model generation to context. InAdvances
in Neural Information Processing Systems.
Luyu Gao, Zhuyun Dai, Panupong Pasupat, Anthony
Chen, Arun Tejasvi Chaganty, Yicheng Fan, Vin-
cent Zhao, Ni Lao, Hongrae Lee, Da-Cheng Juan,
and Kelvin Guu. 2023a. RARR: Researching and
revising what language models say, using language
models. InProceedings of ACL.
Tianyu Gao, Howard Yen, Jiatong Yu, and Danqi Chen.
2023b. Enabling large language models to generate
text with citations. InProceedings of EMNLP.
Soyeong Jeong, Jinheon Baek, Sukmin Cho, Sung Ju
Hwang, and Jong C. Park. 2024. Adaptive-RAG:
Learning to adapt retrieval-augmented large language
models through question complexity. InProceedings
of NAACL.
Zhengbao Jiang, Frank F. Xu, Luyu Gao, Zhiqing Sun,
Qian Liu, Jane Dwivedi-Yu, Yiming Yang, Jamie
Callan, and Graham Neubig. 2023. Active retrieval
augmented generation. InProceedings of EMNLP.
Qiao Jin, Bhuwan Dhingra, Zhengping Liu, William W.
Cohen, and Xinghua Lu. 2019. PubMedQA: A
dataset for biomedical research question answering.
InProceedings of EMNLP-IJCNLP.
Hailey Joren, Jianyi Zhang, Chun-Sung Ferng, Da-
Cheng Juan, Ankur Taly, and Cyrus Rashtchian. 2025.
Sufficient context: A new lens on retrieval augmented
generation systems. InInternational Conference on
Learning Representations.
Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio
Petroni, Vladimir Karpukhin, Naman Goyal, Hein-
rich Küttler, Mike Lewis, Wen-tau Yih, Tim Rock-
täschel, Sebastian Riedel, and Douwe Kiela. 2020.
Retrieval-augmented generation for knowledge-
intensive NLP tasks. InAdvances in Neural Informa-
tion Processing Systems.
Zhuowan Li, Cheng Li, Mingyang Zhang, Qiaozhu Mei,
and Michael Bendersky. 2024. Retrieval augmented
generation or long-context LLMs? A comprehen-
sive study and hybrid approach. InProceedings of
EMNLP: Industry Track.
Shayne Longpre, Kartik Perisetla, Anthony Chen,
Nikhil Ramesh, Chris DuBois, and Sameer Singh.
2021. Entity-based knowledge conflicts in question
answering. InProceedings of EMNLP.
9

Alex Mallen, Akari Asai, Victor Zhong, Rajarshi Das,
Daniel Khashabi, and Hannaneh Hajishirzi. 2023.
When not to trust language models: Investigating
effectiveness of parametric and non-parametric mem-
ories. InProceedings of ACL.
Prashanth Kumar Murali. 2026a. Marginal-utility gat-
ing: Context engineering by answer-movement, not
intrinsic relevance.Preprint, arXiv:2612.09200.
Prashanth Kumar Murali. 2026b. MUG-Serve: An in-
spectable, latency-aware service for retrieval-gated
medical question answering. In preparation.
Hannah Rashkin, Vitaly Nikolaev, Matthew Lamm,
Lora Aroyo, Michael Collins, Dipanjan Das, Slav
Petrov, Gaurav Singh Tomar, Iulia Turc, and David
Reitter. 2023. Measuring attribution in natural lan-
guage generation models.Computational Linguistics,
49(4).
Freda Shi, Xinyun Chen, Kanishka Misra, Nathan
Scales, David Dohan, Ed Chi, Nathanael Schärli,
and Denny Zhou. 2023. Large language models can
be easily distracted by irrelevant context. InInterna-
tional Conference on Machine Learning.
Weijia Shi, Xiaochuang Han, Mike Lewis, Yulia
Tsvetkov, Luke Zettlemoyer, and Wen-tau Yih. 2024.
Trusting your evidence: Hallucinate less with context-
aware decoding. InProceedings of NAACL.
Yile Wang, Peng Li, Maosong Sun, and Yang Liu. 2023.
Self-knowledge guided retrieval augmentation for
large language models. InFindings of EMNLP.
Kevin Wu, Eric Wu, and James Zou. 2024. ClashE-
val: Quantifying the tug-of-war between an LLM’s
internal prior and external evidence. InAdvances in
Neural Information Processing Systems Datasets and
Benchmarks Track.
Jian Xie, Kai Zhang, Jiangjie Chen, Renze Lou, and
Yu Su. 2024. Adaptive chameleon or stubborn sloth:
Revealing the behavior of large language models in
knowledge conflicts. InInternational Conference on
Learning Representations.
Guangzhi Xiong, Qiao Jin, Zhiyong Lu, and Aidong
Zhang. 2024. Benchmarking retrieval-augmented
generation for medicine. InFindings of ACL.
Shi-Qi Yan, Jia-Chen Gu, Yun Zhu, and Zhen-Hua Ling.
2024. Corrective retrieval augmented generation.
arXiv preprint arXiv:2401.15884.
A Pre-registered analysis plan
The plan below was committed to the project repos-
itory on 14 November 2026 at 01:16 PST, while
the E10 runs were in progress and before any con-
firmatory result had been computed. We reproduce
it in condensed form. The released repository has
the full text, unchanged, with the original commit
hash and time.•Sample.The first 500items of the seed-1
shuffle of PubMedQA’s labelled set. Items
1–150are exploratory (Appendix C). Items
151–500are confirmatory.
•Arms.Source, none, and contrary, as in §3.
•Models. gpt-4.1 answers, a gpt-4o-mini
scout, and a claude-sonnet-5.5 verifier,
with prompts unchanged from the exploratory
study.
•Primary hypotheses(Holm,α=0.05):
–H1:verify-disagreements beats gpt-4.1
naive on the three-arm mixture.
–H2:at the scout’s realised admission
rate, the movement trigger beats the
scout trigger. Ties are broken by a fixed
random order (seed 0).
–H3:the verifier accepts naive answers
more often in the source arm than in the
contrary arm (exact McNemar).
•Statistics.H1 and H2 are question-clustered:
the per-question mean over arms, a percentile
bootstrap CI, and a two-sided sign-flip permu-
tation test.
•Descriptive analyses.Per-arm movement and
admission rates, all policies by arm with costs,
the full budget curves, and the same analyses
on all500questions.
Deviations.The registered tests were run as
planned. API calls rejected by the provider’s rate
limit were retried by the resumable runner, as
planned. After retries no question had a failed
call, so all 350confirmatory questions were anal-
ysed. Departures from the plan’s reporting: (i) the
first draft omitted the registered all- 500descrip-
tive tables, now in Tables 6–7; (ii) the arm regis-
tered as “contrary” is reported as “different-label
study” because the direction test in §4.1 showed it
is not a demonstrated conflict; (iii) every analysis
in Table 2, Fig. 1, the equivalence bounds, the tie-
robustness check and the random-trigger intervals
was added after review and is post hoc, as is the sup-
port audit (Table 3), whose annotator is an author,
and the counterfactual and same-label arms (§4.5,
Table 5), which reuse the registered harness and
prompts on questions 151–350. We stopped E11
collection at a provider rate limit. Cells covering
under 90% of an arm are reported as not collected,
10

and the same-label arm has 132of200questions.
The exploratory appendix reports the original two-
arm runs. The different-label arm on questions
1–150was collected with the confirmatory runs
and appears only in the all-500tables.
B Prompts and settings
All calls used temperature 0through one provider,
between 12 and 15 November 2026. The post-
hoc arms (§4.5) and the gpt-4.1 self-verifier ran
on 14–15 November, after the confirmatory anal-
ysis was committed. Model identifiers: gpt-4.1 ,
gpt-4o-mini ,claude-sonnet-5.5 . Passages are
listed as “[Doc i] text”. The answer prompt is the
pool, then:“Answer the multiple-choice question
with ONLY the letter of the best option. Output a
single character and nothing else. ”, the question
and the options A. yes ,B. no ,C. maybe . Closed-
book omits the pool.
Verifier.“You are an independent evidence au-
ditor for a medical QA system. Another model
changed its answer after reading the references
below. Decide whether the references contain a
specific statement (a finding, result, number, or
explicit fact) that DIRECTLY establishes the pro-
posed answer to THIS question. Topical relevance,
background, or general plausibility is NOT enough;
for a study question the reference must report the
study’s own result. ”It is followed by the references,
the question, the proposed answer, and a request
for JSON {supported, doc, quote} . A verdict
counts as support only if supported is true and the
first120characters of the quote, after whitespace
and case normalisation, occur in a pool passage.
Post-hoc baselines (E11).The gpt-4.1 self-
verifier uses the verifier prompt above unchanged.
The single-pass baseline asks gpt-4.1 , given the
same pool, to answer and to “justify your an-
swer with ONE sentence copied VERBATIM from
the references above that directly supports it (a
finding, result, number or explicit fact, not back-
ground)”, or to return “none”. The answer is kept
if the quote has at least four words and passes the
same verbatim check. Otherwise the policy falls
back to closed-book. The counterfactual editor
(claude-sonnet-5.5 , temperature 0) is asked for
a minimal edit of the abstract that keeps popula-
tion, intervention and design but supports the target
answer.Scout gate.The cascade’s scout ( gpt-4o-mini )
answers with and without the pool. If its answer
moves, gpt-4.1 answers with the pool, otherwise
closed-book. The marginal-utility filter prompt is
in the released code.
C Exploratory study
The exploratory study used questions 1–150in the
source and none arms, plus the MedQA and Pub-
MedQA runs of a prior serving evaluation (Murali,
2026b), in which only the source condition exists.
Table 8 lists the verified policies on those runs.
We designed the verifier after seeing the unverified
logs, and chose the no-gate and disagreement con-
trols after seeing the gated results. Everything in
this appendix is therefore post hoc.
On the exploratory sample, the scout admitted
evidence in 27% of source-arm questions and 29%
of none-arm questions ( p=0.88 ). Answer move-
ment was 33% and32% (p=1). Sonnet accepted
69% and7%of naive answers ( p<10−26). Ver-
ifying disagreements scored 0.690 against 0.617
for naive ( ∆=+0.073 , 95% CI [+0.023,+0.127] ,
p=0.0091 ). At the scout’s budget, the movement
trigger beat the scout trigger ( ∆=+0.067 , 95% CI
[+0.030,+0.107] ,p<0.001 ). These are the effects
H1–H3 were registered to test.
11

Source No abstract Swap (diff. label) Counterfactual Same label
Influence and support signals
gpt-4.1 answer moves34% 35% 33% 55% 27%
4o-mini scout admits28% 32% 32% 44% 35%
gpt-4.1 naive accuracy73% 44% 48% 12% 51%
Sonnet accepts naive answer71% 8% 6% 70% 8%
gpt-4.1 self-verifier accepts90% 16% 18% 90%–
Single-pass quote verifies99% 52% 50%– –
Moves landing on injected label – –27% 74% 22%
placebo (no abstract) – –27% 23% 14%
Policy accuracy (cost vs. naive)
gpt-4.1 closed-book (2%;n=128) 0.578 0.578 0.578 0.578 0.578
gpt-4.1 naive (100%;n=128) 0.711 0.438 0.477 0.102 0.508
Verify-dis (Sonnet) (208%;n=128) 0.727 0.586 0.586 0.242 0.586
Verify-dis (gpt-4.1 self) (144%;n=195) 0.728 0.549 0.549 0.164 –
Quote-and-answer (gpt-4.1) (107%;n=200) 0.755 0.540 – – –
Table 5: Post-hoc conflict arms (§4.5) on 200confirmatory questions (same-label: 132, after collection stopped at a
rate limit). Signal rates use every question with data for that cell and are shown only if it covers at least 90% of
the arm. A policy row includes an arm only if the policy’s inputs cover at least 95% of it, and uses the questions
common to its included arms ( nper row), so a naive-accuracy signal cell and the naive policy row can differ.
Placebo: share of no-abstract moves that land on the same injected label. “–”: not collected or below threshold.
Signal Source abstract No abstract Different-label study
gpt-4.1 answer moves 0.33 0.34 0.32
4o-mini scout admits (flip) 0.30 0.31 0.32
4o-mini flip admits 0.30 0.32 0.32
Verifier accepts naive answer 0.71 0.07 0.06
of moved answers 0.64 0.05 0.01
of scout admissions 0.79 0.05 0.04
Table 6: Signals by arm on all 500questions (registered
descriptive analysis).
12

Policy Source abstract No abstract Different-label study All∆vs naive [95% CI]pCost
gpt-4.1 closed-book 0.584 0.584 0.584 0.584+0.039[+0.002,+0.076] 0.04 2%
gpt-4.1 naive 0.752 0.434 0.448 0.545 – – 100%
gpt-4o-mini naive 0.736 0.464 0.460 0.553+0.009[−0.021,+0.039] 0.60 8%
gpt-4o-mini flip 0.752 0.486 0.486 0.575+0.030[−0.002,+0.061] 0.07 10%
Cascade flip 0.696 0.510 0.536 0.581+0.036[+0.009,+0.063] 0.009 19%
gpt-4o-mini flip + verifier 0.740 0.562 0.560 0.621+0.076[+0.037,+0.114]<0.001 42%
Cascade flip + verifier 0.696 0.594 0.594 0.628+0.083[+0.051,+0.117]<0.001 51%
Verify disagreements 0.764 0.582 0.584 0.643+0.099[+0.068,+0.129]<0.001 200%
Verify all (gpt-4.1 naive) 0.764 0.582 0.584 0.643+0.099[+0.068,+0.129]<0.001 404%
Condition-aware reference0.752 0.584 0.584 0.640+0.095[+0.067,+0.123]<0.001 100%
Table 7: Policies on all 500questions (registered descriptive analysis; questions 1–150informed the hypotheses, so
these are not independent tests).
E7 (gold in pool) E8 (PubMedQA, same questions)
Policy MedQA PubMedQA Mixed $/1k q Gold No gold Mixed Admit (g/ng)
gpt-4.1 naive 0.853 0.753 0.803 $6.63 0.753 0.480 0.617 –
+ Sonnet verifier (no gate) 0.880 0.787 0.833 $27.99 0.787 0.593 0.690 69% / 7%
+ Sonnet verifier (disagreements only) 0.880 0.787 0.833 $11.05 0.787 0.593 0.690 88% / 69%
4o-mini flip 0.727 0.793 0.760 $0.63 0.793 0.500 0.647 29% / 29%
+ Sonnet verifier 0.700 0.767 0.733 $2.10 0.767 0.587 0.677 21% / 0%
+ Haiku verifier 0.687 0.713 0.700 $1.11 0.713 0.580 0.647 15% / 1%
+ gpt-4.1 verifier 0.713 0.760 0.737 $0.98 0.760 0.580 0.670 23% / 2%
Cascade flip 0.893 0.740 0.817 $1.14 0.740 0.553 0.647 27% / 29%
+ Sonnet verifier 0.887 0.733 0.810 $2.56 0.733 0.593 0.663 21% / 0%
Condition-aware reference (gpt-4.1)– – – – 0.753 0.593 0.673 100% / 0%
Table 8: Exploratory study: verified policies next to unverified ones. E7 has the source abstract in every PubMedQA
pool, and MedQA pools hold only textbook passages. E8 is questions 1–150in the source and none arms. “$/1k q”
is on the E7 mixed workload. “Admit” is the fraction of answers that used the evidence.
13