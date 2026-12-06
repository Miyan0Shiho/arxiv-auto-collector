# Beyond Global Top-k: Certified Soft Aggregation over Semantic Facets

**Authors**: Jiacheng Ding, Xiaofei Zhang

**Published**: 2026-11-30 22:57:35

**PDF URL**: [https://arxiv.org/pdf/2612.00507v1](https://arxiv.org/pdf/2612.00507v1)

## Abstract
Search, recommendation and RAG applications increasingly ask aggregate questions of semantically retrieved content, such as the average rating of reviews about battery life per category. The standard pipeline answers them with one global top-k vector search followed by aggregation. We show that a single global ranked list is a poor plan for this query shape: it guarantees neither facet coverage nor bounded omitted weight. On a 1.35M-review catalogue with 33 categories, a top-100 retrieval answers only ten, because semantically similar items concentrate in few facets, not because the budget is small. Per-facet (grouped) retrieval repairs coverage and is our strongest baseline, but it still reports no error bound.
  We treat grouped relevance-weighted (softmax) aggregation as a database operator: per group a Nadaraya-Watson kernel regression estimator, evaluated with the max-shifted online softmax accumulator under exact predicates. We contribute (i) an overflow-safe mergeable execution with 40 bytes of state per facet, where plain SQL fails differently in two engines and PostgreSQL aborts on underflow even in the textbook max-shifted rewrite; (ii) incremental maintenance in which insertion and ordinary deletion are constant-time state updates, four to five orders of magnitude cheaper than recomputation, while deleting a facet's anchor costs one pass over that facet; and (iii) a deterministic per-facet error bound, the omitted softmax weight times the group's value range, with a plan that proposes a truncation from a sketch, verifies it against the true omitted mass, and repairs any facet that misses. Measured in our engine on three corpora (Amazon Reviews, StackExchange, IMDb), every delivered answer met its declared error budget. A row-count analysis assuming a score-ordered per-facet candidate generator shows the same bound could certify answers while reading 0.6-9.3% of the rows.

## Full Text


<!-- PDF content starts -->

Beyond Global Top-𝑘: Certified Soft Aggregation over Semantic
Facets
Jiacheng Ding
University of Memphis
Memphis, Tennessee, USA
jding2@memphis.eduXiaofei Zhang∗
University of Memphis
Memphis, Tennessee, USA
xiaofei.zhang@memphis.edu
Abstract
Web applications increasingly ask aggregate questions of seman-
tically retrieved content: the average rating over reviews similar
to a concept, by category. The standard pipeline answers these
with one global top- 𝑘retrieval followed by application-side aggre-
gation. A global ranked list is a poor physical plan for this query
shape, guaranteeing neither facet coverage nor bounded omitted
weight: on a 1.35M-review catalogue with 33 categories, a top-100
retrieval answers ten, a shortfall caused by semantic concentration
rather than by budget. Retrieving per facet repairs coverage, and
we evaluate it as the strongest counter-design; it still reports no
bound.
We therefore treat grouped relevance-weighted aggregation as a
database operator. Its semantics are a per-group Nadaraya–Watson
estimator with a softmax kernel; its evaluation specialises the max-
shifted online softmax accumulator to relational grouping under
exact predicates. We contribute (i) an overflow-safe mergeable ex-
ecution whose per-facet state is 40 bytes, against SQL that fails
differently in two engines: PostgreSQL aborts on overflow in the
naive form and onunderflowin the textbook max-shifted form, so
only an explicitly guarded rewrite completes; (ii) a maintenance con-
tract in which insertion and non-anchor deletion are constant-time
state updates, four to five orders of magnitude cheaper than recom-
putation, while deleting a facet’s anchor costs one pass over that
facet; and (iii) a deterministic per-facet error bound, proportional
to the omitted weight and to the group’s own value range, with a
plan that proposes a truncation from a sketch, verifies it against
the true omitted mass, and repairs any facet that misses. Measured
through the engine on three corpora, every delivered answer met
its declared budget. In a row-count analysis that assumes a score-
ordered per-facet candidate generator, the same bound evaluated
before the scan certifies while reading 0.6–9.3% of the admitted
rows.
CCS Concepts
•Information systems →Retrieval models and ranking;Query
processing.
∗Corresponding author.
This work is licensed under a Creative Commons Attribution 4.0 International License.
WSDM 2027, Hong Kong, Hong Kong.
©2027 Copyright held by the owner/author(s).
ACM ISBN 979-8-4007-3117-4/2027/02
https://doi.org/10.1145/3862322.3863854Keywords
semantic search, faceted search, aggregation, retrieval-augmented
generation, approximate nearest neighbour, incremental mainte-
nance
ACM Reference Format:
Jiacheng Ding and Xiaofei Zhang. 2027. Beyond Global Top- 𝑘: Certified
Soft Aggregation over Semantic Facets. InProceedings of the Twentieth ACM
International Conference on Web Search and Data Mining (WSDM 2027),
February 15–19, 2027, Hong Kong, Hong Kong.ACM, New York, NY, USA,
10 pages. https://doi.org/10.1145/3862322.3863854
1 Introduction
Search engines are increasingly asked for summaries rather than
lists. A shopping site wants the average rating of reviewsabout bat-
tery life, broken down by product category; a community platform
wants the mean helpfulness of answersclose to a question, per topic.
Each is an aggregate over a set that retrieval defines: the items
relevant to a query, grouped by a facet, summarised by a number.
The standard way to answer such a question is to issue one
global top-𝑘retrieval for the query and aggregate whatever comes
back. We show that a single ranked list is a poor physical plan for
this query shape, for two reasons that a larger 𝑘does not cheaply
repair, and we then examine the plan that repairs the first of them.
It loses whole facets.Retrieving the 100 most similar items
from a catalogue of 1.35M admitted reviews produces an answer for
ten of its 33 product categories; the rest are simply absent, with no
indication that they are missing. On a 150-facet community corpus
the same budget answers twelve (§7).
The loss is caused by concentration, not by budget.Items
semantically similar to a query tend to belong to the same few
facets, so a ranked list looks in far fewer places than its budget
allows. Auniform randomdraw of the same 100 items would cover
91% of the categories where similarity retrieval covers 30% (§7).
Retrieving per facet repairs coverage, but not the residual.
The natural fix is to spend the same budgetwithineach facet: take
the𝑏≈𝑘/𝐺 best-scoring items of every facet, which deployed
vector stores expose as grouped retrieval. We evaluate it as the
strongest counter-design to our own thesis, and it is strong: at an
equal total budget it answers every facet and, from a thousand
candidates upward, is also the more accurate of the two (§7). What
it does not report is how much weight it omitted, so its number
still carries no error bar; on one corpus its worst facet was off by
0.62 on a five-point scale with nothing in the method saying so.
That residual is why we look at the aggregate rather than at
the retrieval in front of it. We treatgrouped relevance-weighted
aggregationas one operation: every item admitted by the query’s
exact predicates contributes to its facet’s aggregate, weighted by
arXiv:2612.00507v1  [cs.IR]  30 Nov 2026

WSDM 2027, February 15–19, 2027, Hong Kong, Hong Kong. Jiacheng Ding and Xiaofei Zhang
relevance, with a temperature controlling how sharply weight con-
centrates on the best matches. The estimator is mature (per group,
Nadaraya–Watson kernel regression [ 13,19] evaluated with the
online softmax accumulator [ 5,11]); what planning for the aggre-
gate buys is a state small enough to maintain under deletion and a
residual small enough to certify.
Contributions.
Semantics.We characterise grouped relevance-weighted aggre-
gation as a relational form of kernel regression and show why a
global ranked list guarantees neither facet coverage nor bounded
tail mass: on three corpora it answers 2–18% of facets at 𝑘=10,
and its facet ranking agrees with the exact answer’s top facet for
as few as 6% of queries (§2, §7).
The counter-design, measured.Per-facet top- 𝑏at equal total
budget attains full coverage and beats the global list on accuracy at
𝑘≥1000, which narrows our claim: it is theglobalranked list, not
truncation as such, that fails here. It still reports no bound (§7).
Stable, maintainable execution.We specialise the max-shifted
softmax accumulator to relational grouping under exact predicates,
with exact insertion and deletion including invalidation of a facet’s
anchor: 40 bytes per facet keep a 1.35M-item answer fresh, an edit
costing the state 0.13µs against 67 ms to recompute, and 10,000
updates leave it within2 ×10−14. Against SQL the textbook max-
shift is not sufficient, because PostgreSQL’s float8 exp raises on
underflow as well as overflow (§3–§4, §7).
Error-aware truncation, and what it costs.We derive the deter-
ministic per-facet bound 𝛿𝑔(𝑣max−𝑣min)and certify it from each
group’s own value range; execution proposes a truncation from a
sketch, verifies it against the true omitted mass, and repairs any
facet that misses. We report the price from the engine’s own exe-
cution trace: decline rate, repaired facets, 𝑘plan/𝑘oracle, and bound
slack (§5, §7).
2 Retrieval-Augmented Aggregation
2.1 The query shape
The questions in §1 share a form. A corpus holds items; each item
carries a facet label 𝑔𝑖(category, topic, community), a numeric
attribute𝑣𝑖(rating, score, engagement), and content from which an
embedding 𝑘𝑖is derived. A query supplies exact predicates and a
query embedding 𝑥. The answer is one number per facet: the mean
of𝑣over the items in that facet, weighted by how relevant each
item is to𝑥.
Three parameters fix an instance: amask 𝑀, the rows surviving
the query’s exact predicates; ascore 𝑠(𝑥,𝑘 𝑖); and atemperature 𝜀
saying how sharply weight concentrates on the best-scoring items:
𝐹𝑀,𝑠,𝜀(𝑥)
𝑔=Í
𝑖∈𝑀,𝑔 𝑖=𝑔𝑒𝑠(𝑥,𝑘 𝑖)/𝜀𝑣𝑖Í
𝑖∈𝑀,𝑔 𝑖=𝑔𝑒𝑠(𝑥,𝑘 𝑖)/𝜀.(1)
Read per group this is a Nadaraya–Watson kernel regression esti-
mator [ 13,19] whose kernel is the softmax of the similarity, and
for a dot-product score the scalar-value form of softmax attention.
We take it as the semantics, not as a contribution.
As𝜀grows the weights flatten toward the facet’s unweighted
mean; as it shrinks they concentrate on the best matches. The
temperature is declared by the query because it is part of whatthe query means: a question about reviewsabout battery lifeis a
different question when only reviews squarely on the topic count
than when everything counts a little.
This is one semantics among several. An application that asks for
“the average rating among the 100 most relevant reviews” has hard-
support semantics, and top-100 followed by aggregation is exactly
what it means. Our claim is narrower:when the intended answer is
a continuous relevance-weighted aggregate over every admitted item,
truncating a global ranked list is not a controlled approximation of it,
because neither the facets it drops nor the weight it omits is bounded.
2.2 What a global ranked list omits
The deployed plan retrieves the 𝑘highest-scoring admitted items
across the whole corpusand aggregates those. Written against Equa-
tion (1), it replaces the sum over {𝑖∈𝑀 :𝑔𝑖=𝑔} with a sum over
{𝑖∈top𝑘:𝑔𝑖=𝑔}. Three consequences follow, and none of them
is bounded by𝑘alone.
Facets can vanish.If no item of facet 𝑔is among the top 𝑘, the
answer contains no entry for 𝑔at all. This is not a numerical error
that shrinks as 𝑘grows; it is a missing row. A consumer of the
result cannot distinguish “this facet has no relevant items” from
“this facet was not retrieved”.
The residual is not bounded by anything the retrieval reports.For a
facet that does appear, the omitted items carry weight 𝛿𝑔, the share
of that facet’s total weight lying outside the top 𝑘. Nothing in a top-
𝑘retrieval reports 𝛿𝑔, and without it the error in the reported mean
cannot be bounded: the omitted items may carry values arbitrarily
far from those retained. A system that returns the truncated mean
and no𝛿𝑔has returned a number with no error bar and no way to
compute one.
Concentration, not budget, drives the loss.If the 𝑘retrieved items
were drawn uniformly at random from the admitted set, a facet
holding𝑛𝑔of the𝑁admitted items would be covered with probabil-
ity1−(1−𝑛𝑔/𝑁)𝑘, giving an expected coverage that depends only
on the facet size distribution and on 𝑘: a pure budget model with
no semantics in it. Measured against that reference (§7), similarity
retrieval covers far fewer facets than a random draw of identical
size, because items similar to a query cluster into few facets. The
gap between the two is the part of the failure that spending more
on retrieval does not efficiently buy back.
2.3 The plan that fixes coverage
Only the first of these is specific to the list beingglobal. Spending
the same total budget within each facet ( 𝑏≈𝑘/𝐺 items, or an
allocation proportional to facet size) makes it vanish whenever the
budget can reach every facet, that is for 𝑘≥𝐺 ; and deployed vector
stores expose exactly this as grouped retrieval, so it is a realistic
plan and the strongest opponent in this paper. We measure it in §7
at equal total budget.
The other two consequences survive it. A per-facet truncation
still reports a mean over a prefix of its facet with no statement of
the weight below the cut, so nothing it returns bounds that residual;
and it still needs its facets ordered by score, which is either 𝐺index
probes or the same full pass the exact answer needs.

Beyond Global Top-𝑘: Certified Soft Aggregation over Semantic Facets WSDM 2027, February 15–19, 2027, Hong Kong, Hong Kong.
A correct answer therefore needs every admitted item to con-
tribute or its omission to be bounded, every facet to appear, and
the answer to survive updates: §3–§5 take these in turn.
3 Computing the Answer Once
Equation (1)is a weighted mean, so its exact answer is one pass;
how that pass is organised decides the next two sections.
3.1 Three numbers per facet
Written directly, Equation (1)overflows. Scores are divided by a tem-
perature before exponentiation, so at the sharp settings that make
retrieval selective the exponent leaves double precision, which sat-
urates just above709 .78: at𝜀=10−3any score above0 .710suffices.
Systems that offer this computation in a query language inherit
the problem. Expressed as ordinary SQL over a vector extension
at𝜀= 10−3, PostgreSQL aborts the query with a floating-point
overflow, and DuckDB saturates to infinity so that the ratio of the
two sums becomes NaN (§7).
The standard remedy is to subtract a per-group anchor before
exponentiating, which is the max-shiftedonline softmaxaccumu-
lator [ 11] that FlashAttention [ 5] makes blockwise. We keep, for
each facet, an anchor 𝑚𝑔that upper bounds the scores seen, and
the two anchored sums
num 𝑔=∑︁
𝑖∈𝑀,𝑔 𝑖=𝑔𝑒(𝑠𝑖−𝑚𝑔)/𝜀𝑣𝑖,den 𝑔=∑︁
𝑖∈𝑀,𝑔 𝑖=𝑔𝑒(𝑠𝑖−𝑚𝑔)/𝜀,(2)
from which the answer for facet 𝑔isnum 𝑔/den 𝑔. No exponent
exceeds zero, so nothing overflows at any temperature, and the
state is three numbers per facet, independent of how many items
the facet holds. The specialisation to relational grouping is the
part that matters here: one anchor per group rather than one per
block, driven by a dictionary-encoded group column, under exact
predicates that decide which rows exist at all.
Overflow safety is not the whole of finite-precision behaviour,
and we do not claim exactness in floating point: terms far below a
facet’s anchor underflow to zero, so at very sharp temperatures the
state sums the numerically resolvable items rather than all of them.
The anchor keeps the denominator non-zero, so the computation is
stable, and we report measured agreement with a double-precision
reference (10−14in double,10−7in single) rather than assert ex-
actness. A SQL rewrite must confront the same behaviour, and §7
shows that the textbook max-shift does not confront it in Post-
greSQL.
3.2 Why the form matters more than the
arithmetic
That the state is small is convenient. That itcombinesis what the
rest of the paper rests on. Two partial states over disjoint sets of
items can be merged into the state of their union by re-anchoring
to the larger anchor and adding, which means the pass may be split
across threads or machines, may consume items in any order, and
(the property §4 uses) may absorb one more item at a time.
Order independence holds exactly in real arithmetic. In floating
point the fold is not associative, so we state the operational version:across the temperature range and over property-tested permuta-
tions of the input, results agree to10−12, and we report measured
error rather than claiming bitwise equality.
Mergeability decides whether an aggregate can be distributed,
streamed, or maintained. The contrast with a ranked list is narrower
than it is sometimes put: local top- 𝑘lists over disjoint partitionsdo
merge into the global top- 𝑘under a common score function. What
they do not do is any of the three things the rest of this paper needs.
A top-𝑘list is not invertible, so removing a retained item needs
state the list does not carry; it does not preserve per-facet mass, so
it cannot say which facets it under-covers; and it does not expose
the omitted per-facet weight, which §5 turns into a bound.
The pass reads the key column, so its cost is set by bytes scanned;
single-precision keys with double accumulation halve it at10−7
relative error (§7).
4 Keeping the Answer Fresh
Corpora move: reviews arrive, posts are edited, moderation removes
content, and regulation obliges an operator to delete a user’s contri-
butions on request. A retrieval system answers by re-indexing and
recomputing, because ranked retrieval has no aggregate to survive
an update.
The state in Equation (2)does have one, and it is additive. Adding
an item folds one term into (num 𝑔,den 𝑔); removing it subtracts the
same term; the answer after the edit is the state’s ratio, without
revisiting the facet’s other items.
4.1 Update complexity by case
Three cases cost different amounts, and a single figure for “dele-
tion” would hide the one that is expensive. Throughout, 𝑑is the
embedding dimensionality and 𝑛𝑔the number of admitted rows in
facet𝑔.
Insertionis𝑂(𝑑) : score the new item, fold it in. If its score exceeds
the facet’s anchor, the anchor rises and the two sums are rescaled
by a single factor, which is still𝑂(𝑑).
Deleting an ordinary itemis𝑂(𝑑): subtract its term.
Deleting the item that holds the anchoris 𝑂(𝑛 𝑔𝑑). The three
scalars record that some item attained 𝑚𝑔, not which item, nor
what the next-largest score is, so recovering a valid anchor requires
one pass over that facet’s surviving items. The cost is proportional
to the facet, not to the corpus, and it is paid only by deletions that
touch the anchor. We measure all three cases separately (§7).
The remaining casesreduce to these two. A change to an item’s
value, embedding, or facet label is a deletion of the old tuple fol-
lowed by an insertion of the new one, which requires the delete
stream to carry the old embedding and value rather than an identi-
fier alone; a row entering or leaving the predicate mask is likewise
an insertion or a deletion. An item in several facets (our corpora
use one label per item, Table 1) is one row per membership: the
state, the anchor counter and the bound apply per facet unchanged,
while an edit’s work and 𝑛𝑔grow with the item’s membership count.
Deleting the last row of a facet drives den𝑔to zero, and the facet is
reported as having no admitted items rather than as a division by
zero. NaN scores and values are the engine’s NULL encoding and
are skipped.

WSDM 2027, February 15–19, 2027, Hong Kong, Hong Kong. Jiacheng Ding and Xiaofei Zhang
Anchor detection and tiesneed one number the three scalars do
not carry. On a deletion the engine rescores the departing row and
compares with 𝑚𝑔, but equality does not by itself force a rescan,
since two rows can attain the anchor and removing one leaves it
valid. We keep a multiplicity counter alongside the anchor and
re-anchor only when it falls to zero. The maintained state per facet
is therefore the three numerical accumulators of Equation (2)as
float64 , 24 bytes, plus two 8-byte counters, the facet’s live row
count and the anchor multiplicity: 40 bytes in total, which is what
we report throughout. Because the state is never recomputed, we
test exactness under long randomised edit streams (§7).
4.2 What this does and does not buy
A maintained state answers the query it was built for, so this is the
economics of a materialised view [ 2,10]: worth keeping when a
query is asked repeatedly of a changing corpus. Standing queries
of this kind are common in the web setting, and it is these that pay
for the state.
What scales is their number, not the size of any one state. With
𝑄maintained query embeddings an inserted or deleted row must
be scored against all of them, so per-edit work is 𝑂(𝑄𝑑) and the
payload is𝑄times 40 bytes per facet; §7 reports the break-even as a
function of𝑄rather than at 𝑄= 1alone. These are aggregate-state
costs given a row that already has an embedding: they exclude
encoding new text, writing the base relation, and maintaining a
vector index, none of which this operator changes.
5 Approximating with a Guarantee
Retrieval is routinely approximate, and the field reports the trade
as an aggregate quality measure over a benchmark. What that does
not provide is a statement aboutthisquery. For an aggregate the
gap is sharper than for a ranking: a ranking that misses a relevant
document is degraded, whereas an aggregate computed over the
wrong subset is simply a different number, and §2.2 showed nothing
the retrieval returns bounds the discrepancy. A value domain always
admits the trivial bound 𝑣max−𝑣min; what a ranked list withholds
is the omitted mass that would make a bound useful.
5.1 The declared budget
The query supplies an absolute error budget 𝛽: how far the reported
facet mean may lie from the exact one, in the value’s own units.
Like the temperature it is asemanticparameter, not a knob for the
system to tune. Because the units differ across domains (five-point
ratings against community scores spanning thousands) we declare
𝛽in the experiments as a fraction of the admitted value range and
report it absolutely. Both parameters read directly: two items whose
scores differ by Δare weighted 𝑒Δ/𝜀apart, so at 𝜀=0.02a cosine
gap of0.1is a factor of148, and 𝛽=0.05on a five-point scale is the
precision of a displayed rating. The effective sample size1 /Í
𝑖𝑝2
𝑖of
a facet’s weights, one more sum in the same pass, tells a user how
many items an answer rests on at the chosen𝜀(§7.8).
Fix a facet𝑔and a truncation that retains a set 𝑅of its rows and
omits the rest, 𝑂. Write𝑊𝑅and𝑊𝑂for the softmax weight of each
part,𝜇 𝑅and𝜇 𝑂for the corresponding weighted means, and
𝛿𝑔=𝑊𝑂
𝑊𝑅+𝑊 𝑂for the share of the facet’s weight that was omitted. The exact
answer is the convex combination 𝐹𝑔=(1−𝛿𝑔)𝜇𝑅+𝛿𝑔𝜇𝑂, and the
truncated answer is b𝐹𝑔=𝜇𝑅, so
b𝐹𝑔−𝐹𝑔=𝛿 𝑔𝜇𝑅−𝜇𝑂≤𝛿 𝑔(𝑣max−𝑣min),(3)
because𝜇𝑅and𝜇𝑂are both convex combinations of values drawn
from[𝑣min,𝑣max]. A truncation is admissible when this is within 𝛽.
Equation (3)is tight, attained when the retained rows sit at one
end of the range and the omitted rows at the other, so it cannot be
improved without knowing more about the omitted values than
their range. Which range matters in practice: planning must use the
value column’s, not having seen the groups, while execution can use
each group’sownobserved range, which costs nothing because the
pass visits every row of the group anyway and is far narrower on
a skewed corpus. On our community corpus the median per-facet
range is86.5against a column range of8902.
5.2 Propose, verify, repair
The bound is a statement about a quantity the system does not
know before it looks. Three mechanisms, with different guarantees,
turn it into one the system can keep.
Proposal.The planner scores a fixed 1024-row uniform sketch of
the key column against the query, walks the sketch’s mass curve,
and scales the first index whose omitted mass certifies 𝛽into a
candidate𝑘. This is an estimate and we do not call it a certificate:
a bounded uniform sample under-resolves an extreme-value tail,
and when the whole budget is met inside fewer than eight sample
points the estimator reports that it cannot resolve the answer and
the planner falls back to the exact plan. Planning costs under0 .3ms
against a pass of44–190ms (§7).
Verification.The scores are computed during the pass regardless,
so the true𝛿𝑔of every facet is known exactly once the pass is done,
and Equation (3)is evaluated on it rather than on an estimate. This
is where the guarantee comes from.
Repair.Any facet whose verified bound exceeds 𝛽is re-folded
over all of its admitted rows. The division of labour is worth stating
plainly: the sketch improves efficiency when it predicts well, and
correctness never depends on it. The delivered answer therefore
satisfies the declared budget and contains every facet that has ad-
mitted items, and §7 reports how often repair is invoked rather
than treating it as an exception.
5.3 What the guarantee costs, and what it saves
Evaluated after a full pass the bound is a correctness result: the
scan has already scored every admitted row, so truncation saves the
accumulation and not the scan. We measure that regime completely,
in how often the planner declines, how many facets execution
repairs, how far the proposed 𝑘sits from the smallest that would
have sufficed, and how much slack Equation (3) carries (§7).
The same bound also pays before the scan rather than after it,
which is where the saving is. Let a candidate generator return each
facet’s rows in score order with a threshold 𝜏𝑔on everything it
withheld. Anchored at 𝑚𝑔, every unread row then weighs at most
𝑒(𝜏𝑔−𝑚𝑔)/𝜀, so facet𝑔’s omitted mass is at most (𝑛𝑔−𝑟𝑔)𝑒(𝜏𝑔−𝑚𝑔)/𝜀
with𝑛𝑔taken from the group statistics: a bound computedbefore
the tail is read, which turns Equation (3)from a post-hoc check

Beyond Global Top-𝑘: Certified Soft Aggregation over Semantic Facets WSDM 2027, February 15–19, 2027, Hong Kong, Hong Kong.
into an early-stopping condition. This is the threshold argument
of TA/NRA [ 6] with a different objective: there no unseen object
may enter a top- 𝑘under a monotone score aggregation, here every
unseen row contributes and the stopping rule bounds their total
weight. The range in Equation (3)must then also be known without
reading the tail: either the column’s, or a per-facet (𝑣min,𝑣max)kept
with𝑛𝑔as group statistics (16 bytes per facet, still a valid bound after
deletions until they are re-collected). Per-facet retrieval supplies 𝜏𝑔,
and §7 measures what the resulting plan reads under each range.
6 Implementation
The operator is implemented as a query layer over columnar stor-
age:1a Rust kernel with a Python surface, taking SQL in which
the aggregate is an ordinary function, SOFTAVG(value, SIM(key,
:q), eps) , with an optional fourth argument declaring the error
budget of §5. The exact predicates of the query are pushed below
the aggregate, so filtered items are never scored, and the facet col-
umn is dictionary-encoded at load so grouping is an array index
rather than a string comparison.
The planner enumerates the alternatives of the preceding sec-
tions (a single exact pass, a read from a maintained state, and a cer-
tified truncation), prices them with a bandwidth-based cost model,
and reports each candidate with the reason it was accepted or re-
jected. A truncation is enumerated only when the query declares
a budget, and is rejected when the sketch cannot resolve it (§5.2).
Executing one also returns its trace: per facet the retained 𝑘𝑔, the
true𝛿𝑔, the observed range, the bound, and whether it was repaired.
The write path accounts separately for the time spent updating
maintained state. Every number in RQ3 and RQ4 is read from these
two sources, so the system evaluated is the one described here.
Because the operator is an ordinary aggregate over a scan, it also
runs inside a relational engine: we implement it as a PostgreSQL
extension whose transition, combine and final functions are the
state and merge of Equation (2), which makes it parallel-safe.
7 Experiments
7.1 Setup
Corpora.Three (Table 1), chosen so a finding must survive a change
of domain, of scale, and of how many facets exist. Facet sizes are
heavily skewed in all three, which is the condition under which
a facet is easy to lose: a site holding 36 of StackExchange’s 500K
admitted questions is one a fixed-size retrieval has little chance of
reaching. Each corpus carries one numeric predicate, the same for
every query on it, chosen to be an ordinary recency or quality filter
rather than to be selective; §7.5 sweeps selectivity separately, since
a filtered index depends on it.
Query workloads.200 queries per corpus. The default workload
is drawn from the corpus itself: the opening sentence of an item, 4–
20 words, deduplicated, fixed seed. A query’s own source item stays
in the corpus, so every query has one very close match; §7.4 reports
the effect of removing it, and repeats the Amazon study with 200
realuser search queries from a public product-search benchmark
collected independently of this work.
1The engine, every experimental harness, all result files, and the script that re-derives
each numeric claim in this paper from them are at https://github.com/graphuofm/
bruce/tree/wsdm27.Table 1: Corpora.Admittedis the number of items surviving
the query’s exact predicate. Amazon Reviews: facet = prod-
uct category, value = star rating; StackExchange: facet = site,
value = answer score; IMDb: facet = primary genre, value =
user rating; predicates are review year ≥2015 (Amazon), ques-
tion score≥3 (StackExchange), release year ≥2000 (IMDb).
Every item carries one facet label: an IMDb title takes its
primary genre, and the 84,135 admitted titles recording no
genre form their own facet (IMDb’s largest).
facet size
corpus items admitted facets smallest largest
Amazon Reviews 1.52M 1.35M (89%) 33 3,244 49,988
StackExchange 1.20M 0.50M (42%) 150 36 34,775
IMDb 0.46M 0.23M (51%) 28 92 84,135
Encoders.MiniLM-L6-v2 (384-d) throughout, with the coverage
study and the baseline comparison repeated under MPNet-base-v2
(768-d), a different architecture and dimensionality (§7.4).
Score.𝑠(𝑥,𝑘 𝑖)is the inner product of 𝐿2-normalised embeddings,
so it is cosine similarity in [−1,1]and the temperature is comparable
across queries on one encoder but not across encoders whose score
distributions differ.
Metrics.For a query, let 𝐹be the exact answer of Equation (1)
andb𝐹a method’s answer.Coverageis the fraction of facets present
in𝐹that also appear in b𝐹; a method that returns no entry for a facet
is not credited with an error there, it is credited with a miss.Condi-
tional MAEis the mean absolute difference over facets both answers
contain. It is conditional in a way that flatters a method which drops
its hard facets, so we never report it without coverage, and we also
report theworst facet, the largest absolute difference over the facets
a method answered, which is the quantity a bound has to cover.Top-
facet agreementasks whether the method’s highest-valued facet is
the exact answer’s, restricted to queries where the exact answer
separates its winner from the runner-up by more than 0.05 in the
value’s own units, so that ties are not counted as failures. We also
report Spearman correlation between the exact and returned facet
orderings, with unanswered facets ranked last, since that is what a
consumer of the result would see.
Environment.One node: Intel Core i9-13900K (24 cores, 8 per-
formance and 16 efficient, 32 threads), 64 GB RAM, NVIDIA RTX
A5000 (used only to compute embeddings, never to time the opera-
tor), Ubuntu 22.04. Rust 1.95, Python 3.10.12, NumPy 2.2.6, PyTorch
2.7.1, DuckDB 1.5.3, PostgreSQL 18.4 with pgvector 0.8.3. The exact
environment and the machine conditions observed at each timing
are recorded in the artefacts alongside the results they produced.
Protocol.All numbers come from result files produced by the
committed harnesses. Latencies are medians over repeatedinde-
pendentruns, each in its own process with a settling interval and
a discarded warm-up, on an otherwise idle machine; a guard re-
fuses to record a timing when CPU or GPU use exceeds a threshold.
Correctness is checked against a double-precision max-anchored
reference on every run, so a latency is never reported for a wrong
answer.

WSDM 2027, February 15–19, 2027, Hong Kong, Hong Kong. Jiacheng Ding and Xiaofei Zhang
101102103104
retrieved items k0.000.250.500.751.00facet coverage
similarity retrieval covers up to
62 points fewer facets than a
random draw of the same sizecoverage, against a random draw
Amazon Reviews (33 facets)
IMDb (28 facets)
StackExchange (150 facets)same k, drawn at random
soft aggregation (exact)
Figure 1: A global ranked list does not answer the aggregation
query. Facet coverage against 𝑘, with the coverage a uniform
random draw of the same size would achieve (dotted): the ver-
tical gap is what concentration costs, and it is not explained
by the size of the retrieval budget.
7.2 RQ0: is the retrieval signal sound?
A weak retriever would concentrate for uninteresting reasons, so
we check it first. Ranking judged products by embedding similarity
on a public product-search benchmark with human relevance labels
gives nDCG@10 of 0.739 (MiniLM) and 0.733 (MPNet), re-ranking
each query’s judged set: not leaderboard figures, but a sound signal.
7.3 RQ1: what does a global ranked list return?
Figure 1 reports facet coverage against 𝑘. Retrieving 100 items
answers 30% of Amazon’s categories, 49% of IMDb’s genres and
8% of StackExchange’s sites. Even 𝑘=10,000, 0.74% of Amazon’s
1.35M admitted rows, leaves 6% of categories unanswered; coverage
does rise with 𝑘, but reaching completeness means reading a large
fraction of the corpus, at which point the efficiency argument for
truncating is gone.
The downstream consequence is larger than coverage suggests.
Asked which facet has the highest weighted mean, the global list
agrees with the exact answer on as few as 6% of Amazon queries
and 10% of StackExchange’s, over the 121, 200 and 182 of 200 queries
per corpus whose exact winner leads by more than0 .05; the rest
are excluded rather than scored as failures. Three explanations that
would make this an artefact (the query construction, each query’s
own source item, and the encoder) are tested in §7.4.
Why the facets are lost.A uniform random draw of the same 𝑘
items would cover 91% of Amazon’s categories where similarity
retrieval covers 30%, a gap of 62 percentage points: similar items
concentrate into few facets.
The alternatives at the same budget.Table 2 compares, at one
retrieval budget, the global list against uniform sampling, stratified
sampling, and per-facet top-𝑏.
Sampling covers more facets and pays for it in accuracy: stratified
sampling covers every facet by construction and is more accurate
than the global list at diffuse temperatures, while at sharp ones the
ordering reverses, because the answer is dominated by the best-
matching items and the global list’s bias aligns with the query even
while it is missing facets.Table 2: At one total candidate budget ( 𝑘=1000): coverage,
conditional MAE over the facets a method answered, and that
method’sworstfacet. Lowest MAE on all 3 corpora: per-facet
top-𝑏at the sharp setting, stratified sample at the diffuse one.
No truncation reports its own worst facet. Differences shown
are significant (paired Wilcoxon, Holm-corrected, 𝑝<10−3,
𝑛= 200); at intermediate temperatures the methods cross
over and 2 accuracy comparisons become indistinguishable.
sharp (𝜀=0.02) diffuse (𝜀=0.5)
corpus method cov. % MAE worst cov. % MAE worst
IMDbglobal top-𝑘87 0.10 0.82 87 0.57 2.31
per-facet top-𝑏100 0.01 0.09 100 0.27 0.86
uniform sample 92 1.40 4.19 92 0.50 2.30
stratified sample 100 1.22 3.98 100 0.21 0.63
StackExchangeglobal top-𝑘32 1.24 16.83 32 5.14 46.06
per-facet top-𝑏100 1.02 20.12 100 3.48 66.53
uniform sample 76 6.70 111.85 76 3.79 47.66
stratified sample 100 6.13 124.75 100 3.24 60.42
Amazonglobal top-𝑘64 0.09 0.63 64 0.57 1.70
per-facet top-𝑏100 0.03 0.17 100 0.41 0.97
uniform sample 100 0.67 2.83 100 0.20 1.01
stratified sample 100 0.69 2.91 100 0.17 0.51
Per-facet top- 𝑏is the strong opponent.Spending the same total
budget within each facet answers all of them and, from 𝑘=1000
upward, is also more accurate. On Amazon at 𝜀=0.02and𝑘=1000
it reaches full coverage against 64%, a conditional MAE of0 .030
against0.092, and identifies the exact answer’s top facet on 73%
of queries against 8.5%. Equal allocation beats a size-proportional
split throughout, which starves the small facets that are hard in the
first place. Three things qualify this. At 𝑘=100the ordering on
values reverses (0.154 against 0.101 on Amazon), so full coverage is
bought with accuracy when the budget is thin; at the diffuse setting
stratified sampling has the lower error on all three corpora; and
full coverage moves rather than removes the hardest cases, since
on StackExchange at 𝜀=0.02per-facet top- 𝑏has the lower average
error (1.02 against 1.24) but thelargerworst facet (20.1 against 16.8),
having to answer the thin facets the global list dropped. At every
budget it reports no residual: on Amazon its worst facet averaged
0.17and reached0 .62, with nothing in the method saying which
facet or by how much. The experiments thus separate two failures
a single global list conflates: group-aware retrieval settleswhich
facets are represented, and §5 addresseshow far a truncated per-facet
aggregate may still sit from its exact value. Differences discussed here
are significant under a paired Wilcoxon test with Holm correction
(𝑝<10−3); Table 2 records the intermediate temperatures where
the methods cross over.
7.4 Robustness of the finding
Three explanations would make the coverage result an artefact
rather than a property of retrieval, and all three are testable.
The query’s own item could be the artefact.Each default query is
the opening sentence of a corpus item that remains in the corpus,
and its similarity to that item is1 .000at the median, so every
query has one guaranteed perfect match that might concentrate the
retrieved set on that item’s facet. Removing the source row changes
coverage by at most0 .23percentage points at any 𝑘on any corpus,

Beyond Global Top-𝑘: Certified Soft Aggregation over Semantic Facets WSDM 2027, February 15–19, 2027, Hong Kong, Hong Kong.
1 5 25 100020406080100percent
(a) what the index returns
index fill, as shipped
facet coverage, as shipped
facet coverage, iterative scan
1 5 25 100101latency (ms)
(b) what it costs
index, as shipped
index + iterative scan
exact pass
predicate selectivity (% of rows admitted)
Figure 2: The filtered-index route against the exact pass as
the predicate tightens (IMDb, pgvector HNSW, 𝑘=1000). As
shipped, the index returns a small fraction of the rows it
was asked for once a predicate is applied, and loses facets
accordingly. Turning on the vendor’s iterative index scan
recovers the facets; whether it is then cheaper than the exact
pass depends on the selectivity, and in the middle of the
range it is not.
and removing every admitted row scoring above0 .9changes it by
at most the same.
The queries could be the artefact.The default workload is synthe-
sised from the corpus under test, which could favour items whose
text resembles others in the same facet. Repeating the Amazon
study with 200 real user search queries from a public product-
search benchmark gives the same trajectory: 12% coverage at 𝑘=10
against 10%, 80% against 64% at 𝑘=1000, and 99% against 95% at
𝑘=10,000. Real queries are broader and reach a given coverage
at slightly smaller 𝑘, which makes the comparison conservative
rather than favourable to us.
The encoder could be the artefact.A different architecture and
dimensionality changes coverage by at most 1.7 percentage points
at any𝑘(17.7% against 17.2% at 𝑘= 10; 99.4% against 99.2% at
𝑘=10,000), leaves the facet-ordering correlation unchanged to two
decimals, and preserves the temperature crossover of Table 2 to
within 0.03 MAE (compared by where the crossover falls, since the
score distributions differ).
The geometry could be the artifact.Both encoders share an embed-
ding geometry, so we also measure BM25 and their reciprocal-rank
fusion on 300K admitted Amazon rows. All three concentrate: at
𝑘=100the shortfall against the uniform reference is 33 percentage
points for BM25, 45 for the hybrid and 58 for the dense encoder.
Losing a third of the facets relative to a random draw is not a prop-
erty of embedding space, though the effect is strongest there, the
regime these pipelines run in.
7.5 RQ2: what does the exact answer cost?
One exact pass costs 40.8 ms on 1.35M admitted Amazon items with
single-precision keys (70.6 ms in double), 20.5 ms on StackExchange
and 9.6 ms on IMDb, agreeing with a double-precision reference to10−14(double) and10−7(single); independent warm runs agree to
within 8%.
Against SQL.We compare against three forms over 232,828 ad-
mitted rows: the naive expression, the standard max-shifted rewrite
a SQL author who knows the log-sum-exp trick would write, and
a guarded variant. The textbook remedy is not sufficient in Post-
greSQL: its float8 exp raises on underflow as well as overflow,
so max-shifting trades an overflow abort at 𝜀=10−3for an un-
derflow abort, and the two forms complete on only 25% and 5% of
queries there. Only an explicitly guarded rewrite completes at every
temperature, at 515 ms against 49 ms for the naive form. DuckDB
saturates to infinity instead, and there the max-shift does repair the
query (17 ms against 7 ms). Over the same precomputed similarities
the fused single pass is 2 ms, 6–10 times cheaper than either correct
SQL form.
Against a filtered index.Figure 2 sweeps the predicate’s selectivity,
since the behaviour that makes the deployed route incomplete
depends on it. As shipped, the index returns far fewer rows than
requested once a predicate applies: at 5% selectivity it returned
1.0% of the 1000 rows asked for and answered 18% of the facets.
Enabling the vendor’s iterative index scan recovers coverage to
81–89% across the sweep, and its cost relative to the exact pass
then depends on where the predicate sits:2 .6×the exact pass at 5%,
roughly at par between 10% and 50%, and0 .34×with no predicate,
where the exact pass reads the entire corpus. A complete answer
is therefore not always cheaper from a scan; what demanding it
does is remove most of the index’s advantage, and in a band of
selectivities all of it.
Why widening the search does not help.Repeating the sweep on a
second engine and a second index family says something stronger.
On FAISS, neither HNSW nor IVFFlat reaches 99% facet coverage
at any setting we tried: both plateau at 86–89%, and that plateau
is the coverage of theexacttop- 𝑘they approximate, 88.4% at 5%
selectivity and 86.1% at 25%. HNSW at efSearch =12800 pays 631×
the exact pass to buy four tenths of a percentage point over that
ceiling. The limit is the query shape, not the index, which is why
§2.3 changes the retrieval instead.
What coverage costs to buy with retrieval.Timed rather than
budget-matched, per-facet top- 𝑏lands at the cost of exactness rather
than below it:1 .07–1.39×the exact pass from one flat index per
facet, and1 .00–1.12×from a scan. It is the same retrieval that
supplies the thresholds §5 certifies against, which is where its cost
is repaid.
7.6 RQ3: what does staying fresh cost?
Everything here is the engine’s maintained view, created and read
through SQL and written through its write path; state sizes are
read from the engine and times from its accounting of the work
spent updating maintained state. Served from the view, an answer
reads in 12.5µs on Amazon (parse, plan and read) against 66.7 ms to
recompute it through the same SQL, a factor of5 .3×103, and1.4×103
on StackExchange. An insertion costs the state 0.13–0.15µs and
anordinarydeletion 0.10–0.13µs, four to five orders of magnitude
below a recomputation; the whole write call, which also updates
the in-memory base table and locates the deleted row by scanning
its id column, takes 1.2–1.3µs per insertion and 0.12–0.67 ms per

WSDM 2027, February 15–19, 2027, Hong Kong, Hong Kong. Jiacheng Ding and Xiaofei Zhang
Table 3: What the certified truncation costs, at the tightest
and loosest of the four budgets swept. The answer met the
budget on all 200 queries per corpus and dropped no facet, so
the other columns are the informative ones. Every column
is a decision the engine made, read from its execution trace.
decl.: planner declines, the 1024-row sketch being unable to
resolve the budget.repaired: facets execution re-folded ex-
actly.𝑘/𝑘∗: candidates proposed against the smallest number
that would have sufficed.cand.: share of admitted rows accu-
mulated.slack: bound over realised error.
budget𝛽decl. repaired cand.
corpus % abs. % %𝑘/𝑘∗% slack
IMDb0.5 0.045 29 36 3.4 3.8 11
10.0 0.9 72 17 9.0 1.2 11
StackExchange0.5 44.5 42 6 2.7 3.4 46
10.0 890 83 0 24.5 1.2 43
Amazon0.5 0.02 30 36 1.0 1.9 11
10.0 0.4 84 8 4.3 1.0 13
deletion. Deleting the item that holds a facet’s anchor re-scores that
facet’s survivors, 𝑂(𝑛 𝑔𝑑): 2.2–5.2 ms for facets of 35K–84K rows,
which is2.3–19×cheaper than a recomputation and scales with the
facet rather than the corpus, as §4 predicts; the cases are reported
separately and never averaged. The state for the whole Amazon
answer is 1320 bytes, 40 per facet ( size_of the engine’s group state,
which a test pins), plus the 3 KiB query vector the view keeps to
score deltas. Ten thousand randomised insertions and deletions
leave the SQL answer within2×10−14of recomputation.
With many standing queries.An edit belongs to one facet, so it
touches𝑄states rather than 𝑄×𝐺 . With𝑄views on the Amazon
table an insertion costs the state 0.13µs at 𝑄= 1, 0.91 at𝑄= 10, 8.1
at𝑄= 100and 89µs at 𝑄= 1000, so the per-query sharefallsfrom
0.13 to 0.08–0.09µs, while the group state grows linearly to 1.3 MB
(and the query vectors to 3.1 MB). Recomputing all 𝑄answers costs
the engine 0.35 s, 0.94 s and 6.9 s at 𝑄≤ 100, one pass per query; a
batched pass that scores every row against all 𝑄queries at once is
cheaper, 125 ms, 598 ms and 3.2 s, and at 𝑄=1000its𝑁×𝑄 score
matrix no longer fits in memory. Against the cheaper baseline,
maintenance stays five to six orders of magnitude cheaper per edit
across the range.
7.7 RQ4: what does the guarantee cost?
Every number in this subsection except the last paragraph is a
decision the engine made, read from its execution trace (§6). A
separate numpy implementation re-derived each of them on every
query at all four sketch sizes, 9,600 proposals and 272,181 per-facet
decisions (𝑘𝑔,𝛿𝑔, range, bound, repair), and disagreed on none.
Across three corpora, four declared budgets and 200 queries each,
the delivered answer satisfied the budget on all 2400 (query, budget)
pairs and dropped no facet. That follows from the theorem and
from verification, so Table 3 reports the rest of the picture.
Proposal.The planner declines on 29–84% of queries, more often
forlooserbudgets. The resolution guard explains the direction: aloose budget is met within very few sample points, and a 1024-row
uniform sample cannot resolve an extreme-value tail from so few.
Sample size is the knob that moves this; over 64, 256, 1024 and
4096 rows the median 𝑘plan/𝑘oracle falls monotonically on every
corpus, from41 .4to1.93on IMDb,21 .9to1.68on StackExchange
and10.5to0.69on Amazon. Planning takes 0.24–0.29 ms against
a contracted pass of 44–190 ms. On Amazon the ratio falls below
one, so the proposal isoptimistic, reading fewer candidates than
the budget requires; verification is what recovers the budget there.
Verification and repair.Execution re-folded 0.02–36% of facets
per query, most often on tight budgets and on corpora whose facets
are narrow.
Slack.The bound exceeds the realised error by a median factor
of 11–13 (IMDb, Amazon) and 43–47 (StackExchange). The factor
is exactly the facet’s value range over |𝜇𝑅−𝜇𝑂|(Equation (3)), and
the retained and omitted means differ by a median 2.2–8.8% of the
range: the omitted rows are not unusual, which is what makes
truncation safe and the worst case far. Knowing 𝜇𝑅after the pass,
𝛿𝑔max(𝜇 𝑅−𝑣min,𝑣max−𝜇𝑅)is still deterministic and attained, and
tightens the bound to a median 0.61 (IMDb) to 0.95 (Amazon) of
Equation (3); it cannot remove the rest without information about
the unread values. The bound itself is tight: a synthetic facet with
the retained values at 𝑣minand the omitted at 𝑣maxattains it to four
decimals at every𝛿we tried.
Where the time goes.The engine’s stage timings locate the cost in
one term: scoring takes 84–87% on all three corpora, accumulation
13–16%, planning and repair under 0.5% each. Truncation shrinks
accumulation; scoring is the term the pre-execution bound of §5
removes.
Paying the certificate before the scan.This paragraph is an anal-
ysis over exact scores, not an engine measurement: the engine
has no score-ordered per-facet candidate generator. Evaluating the
bound from a per-facet retrieval threshold, rather than from the
true omitted mass after a full pass, certifies the same budgets while
reading 0.6–9.3% of the admitted rows at 𝜀=0.02when each facet’s
value range is kept as a statistic (11–170 ×fewer rows scored), and
1.2–24% with the column’s range alone (4–82 ×), declining no facet
on any corpus at any budget. The threshold bound is 4.3–23 ×more
conservative than the true omitted mass, which is what not read-
ing the tail costs, and the reduction narrows as the temperature
diffuses because a diffuse answer does depend on every row. This is
a count of rows, not of milliseconds: the wall-clock version needs a
generator cheaper than the scan it replaces.
7.8 Could the error bar be had more cheaply?
Two simpler uncertainty estimates need none of §5’s machinery;
we run both at a matched budget of 1000 rows.
Bootstrap the truncation.Per-facet top- 𝑏already answers every
facet, so bootstrap its retained rows and read off a 95% interval.
Coverage is 0.96–1.00 at the sharp setting and 0.47–0.86 at the
diffuse one: calibrated at neither, and the direction it misses flips
with the temperature. The mechanism is in the weights, whose
effective sample size1 /Í
𝑖𝑝2
𝑖is 1.0–3.6 at 𝜀=0.02; a resampling
interval there describes a sample of size two. A Bayesian bootstrap,
which reweights rather than drops rows, moves the widths and not

Beyond Global Top-𝑘: Certified Soft Aggregation over Semantic Facets WSDM 2027, February 15–19, 2027, Hong Kong, Hong Kong.
the coverage, because resampling the retained set cannot see the
mass truncation removed.
Sample instead of truncating.The closest published system con-
verges by semantic stratified sampling [ 8]. It estimates an un-
weighted aggregate over a semantically admitted set, whereas our
target is a relevance-weighted ratio over every predicate-admitted
row, so running it unchanged would answer a different statistic. We
reproduce its estimator rather than running its system, retaining its
sampling design and replacing the estimator with the correspond-
ing weighted one. Two changes make the comparison conservative
rather than favourable to us: it is given the true facet labels rather
than made to infer them, and a stratified ratio estimator rather than
a sample-mean interval. It never loses a facet, and at the diffuse
setting it converges properly (0.82–0.83, and 0.94 on Amazon at ten
times this budget). At the sharp settings its interval covers 0.29–0.39
of the time against a nominal 0.95, and a thirty-fold larger sample
does not repair it: uniform sampling within a stratum rarely draws
the few rows carrying the weight.
Neither substitutes for a bound that holds. Over the same (query,
facet) pairs the nominal 95% resampling intervals range from 0.00
to 1.00 in empirical coverage, while Equation (3)held every time,
at both temperatures and on all three corpora; at the sharp settings
it is also the narrower of the two on two corpora, by up to33×.
8 Related Work
Kernel regression and stable softmax.We claim neither the esti-
mator [ 13,19] nor the accumulator [ 5,11]. We add what a relational
setting requires: grouping under exact predicates, an inverse update
with anchor repair, and a per-group error contract.
Aggregation over unstructured text.The closest published system
is online aggregation for text analytics [ 8]: numeric aggregates
over embedding-derived strata, refined progressively bystratified
sampling. It shares our problem shape and differs in the estimator,
sampling converging on a value with a probabilistic interval where
we weight every admitted item and bound the weight omitted; §7.8
measures that difference. A concurrent benchmark for aggregation
queries over text [ 23] targets entity-level set completeness rather
than aggregate values.
Closest in vocabulary from the data-management side is recent
work on approximateaggregatenearest-neighbour queries over
learned representations [ 18], which combines sampling, nearest
neighbours and an error analysis. The query differs: there the ag-
gregate is over a querysetand the target is its nearest neighbours,
whereas here every predicate-admitted row contributes a positive
weight to its own group’s aggregate, so there is no candidate set to
bound and the mass not read must be bounded instead.
Approximate query processing.Answering an aggregate from
part of the data with a confidence interval from sampling theory
is a long tradition [ 1,7]. Those systems weight tuples to make
asamplestatistically efficient rather than to express relevance,
and their guarantee is probabilistic over the value, whereas facet
coverage is not a quantity a confidence interval speaks to. Our
contract is a deterministic per-facet bound, verified at run time,
plus coverage that holds by construction.Incremental view maintenance.Maintaining a grouped aggregate
under a stream of deltas is standard practice [ 2,10], and §4 is an
instance of it. Two things are specific to this aggregate: its weights
depend on a query embedding, so a state belongs to a standing
query and the economics scale with how many are kept; and its
stable form carries a running maximum, which is not invertible,
so removing the last holder of a group’s anchor needs a bounded
repair pass that sum-like aggregates do not.
Filtered and hybrid vector search.Combining an exact predicate
with approximate nearest-neighbour search is an active systems
problem [ 15,22], and the behaviour it addresses (an index return-
ing fewer usable items than requested under a selective filter) is
the one that makes the deployed route incomplete in §7. Recent
measurement work [ 3] shows that engine, index family and selec-
tivity all move the outcome, which is why we sweep selectivity
and scope our comparison accordingly. This literature improves the
retrievalstep, not what happens after truncation. Deployed vector
databases expose exactly the two plans we measure. Weaviate’s
aggregate over a vector search must be capped by an object limit
or a distance threshold [ 20], i.e. it aggregates a global truncation;
Milvus and Qdrant group search results by a field and return the
best few per group [ 12,16], which is per-facet top- 𝑏without the ag-
gregate; Qdrant’s facet counts are unweighted by relevance. None
reports the relevance weight a truncation omitted, which is what
Equation (3) adds.
Diversity, fairness, and grouped retrieval.Selecting results that
spread across aspects or groups is well studied [ 17,21], and de-
ployed vector stores expose grouped retrieval directly. They change
which items are selected, as our per-facet top- 𝑏baseline does, which
repairs coverage but says nothing about the weight left unselected.
Semantic operator engines (LOTUS [ 14], Palimpzest [ 9]) and LLM-
orchestrated query systems [ 4] make model calls first-class rela-
tional operators; their aggregate is a hierarchical summarisation
rather than a weighted numeric statistic, and their guarantees gov-
ern proxy-cascade decisions rather than the value of an aggregate.
9 Conclusion
A single global ranked list is a poor physical plan for a per-facet
summary: similar items concentrate in few places, so it looks in
fewer of them than a random draw of the same size. Retrieving per
facet fixes that and fixes nothing else, since a truncated aggregate
still reports a number with no error bar and the error bars available
without a bound are calibrated at neither end of the temperature
range.
Treating the aggregate as a database operator closes that gap:
grouping under exact predicates, an inverse update that survives
deletion of a group’s anchor, and a measured residual give an ap-
proximation issued against a declared budget, verified, and repaired
where it misses. Evaluated from a retrieval threshold, the same
residual would certify while reading under a tenth of the rows.
Ethical Considerations
Erasure.When a contribution is withdrawn, an aggregate de-
rived from it should stop reflecting it. The maintained state makes
that a bounded operation rather than a deferred one: the state

WSDM 2027, February 15–19, 2027, Hong Kong, Hong Kong. Jiacheng Ding and Xiaofei Zhang
is updated in under a microsecond, or a few milliseconds when
the item held its facet’s anchor, and we verify that the corrected
answer equals one computed without it, so a withdrawal takes
effect at the next read instead of at the next full recomputation.
The operator’s scope is the derived statistic. Erasing the same item
from a vector index is a separate operation with its own literature,
and a deployment that owes complete erasure needs both; keeping
the two distinct is precisely what lets the aggregate be corrected
immediately rather than wait on the index.
Distributional effects of the temperature.The temperature decides
how sharply weight concentrates, and that decides whose contri-
butions a reported value reflects: a sharp setting can rest a facet’s
value on a few contributors, and a diffuse setting can dilute a mi-
nority signal into a majority mean. The operator is built so that
this is visible rather than hidden. Coverage holds by construction,
so a facet is never silently dropped from an answer; per-facet error
is reported rather than averaged away, so a value resting on thin
evidence can be seen as such; and the declared budget bounds how
far any reported facet mean can sit from the exact one. An applica-
tion concerned with minority signal can read the temperature, the
coverage and the per-facet bound together, rather than having to
infer any of them from a single average.
Data.The corpora are public research datasets of user-generated
content. We use only fields already public in those releases, do not
attempt to identify individuals, and compute aggregates at the level
of a product category or community rather than a person.
Use of AI assistance.Generative-AI tools were used for limited
coding assistance in the implementation and experimental infras-
tructure. All generated code was reviewed and validated by the
authors; experimental design, baseline selection, analysis and inter-
pretation were performed by the authors.
References
[1]Sameer Agarwal, Barzan Mozafari, Aurojit Panda, Henry Milner, Samuel Madden,
and Ion Stoica. 2013. BlinkDB: Queries with Bounded Errors and Bounded
Response Times on Very Large Data. InProc. EuroSys. doi:10.1145/2465351.
2465355
[2]Yanif Ahmad, Oliver Kennedy, Christoph Koch, and Milos Nikolic. 2012.
DBToaster: Higher-order Delta Processing for Dynamic, Frequently Fresh Views.
InProc. VLDB Endow., Vol. 5. 968–979. doi:10.14778/2336664.2336670
[3]Abylay Amanbayev et al .2026. Filtered Approximate Nearest Neighbor Search in
Vector Databases: System Design and Performance Analysis. arXiv:2602.11443.
[4]Asim Biswal, Liana Patel, Siddarth Jha, et al .2025. Text2SQL is Not Enough:
Unifying AI and Databases with TAG. InProc. CIDR.
[5]Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. 2022.
FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.
InNeurIPS. arXiv:2205.14135
[6]Ronald Fagin, Amnon Lotem, and Moni Naor. 2003. Optimal Aggregation Algo-
rithms for Middleware.J. Comput. Syst. Sci.66, 4 (2003), 614–656. doi:10.1016/
S0022-0000(03)00026-6
[7]Joseph M. Hellerstein, Peter J. Haas, and Helen J. Wang. 1997. Online Aggregation.
InProc. SIGMOD. doi:10.1145/253260.253291
[8]Chao Hui, Weizheng Lu, Yanjie Gao, Lingfeng Xiong, Yunhai Wang, and Yueguo
Chen. 2026. LLM-Driven Online Aggregation for Unstructured Text Analytics.
InProc. DASFAA. doi:10.1007/978-981-92-0366-6_35
[9]Chunwei Liu, Matthew Russo, Michael J. Cafarella, et al .2025. Palimpzest:
Optimizing AI-Powered Analytics with Declarative Query Processing. InProc.
CIDR.
[10] Frank McSherry, Derek G. Murray, Rebecca Isaacs, and Michael Isard. 2013.
Differential Dataflow. InProc. CIDR.
[11] Maxim Milakov and Natalia Gimelshein. 2018. Online Normalizer Calculation
for Softmax. arXiv:1805.02867.[12] Milvus. 2026. Grouping Search. https://milvus.io/docs/grouping-search.md.
Accessed November 2026.
[13] Elizbar A. Nadaraya. 1964. On Estimating Regression.Theory of Probability and
Its Applications9, 1 (1964), 141–142. doi:10.1137/1109020
[14] Liana Patel, Siddharth Jha, Melissa Pan, et al .2024. Semantic Operators: A
Declarative Model for Rich, AI-based Data Processing. arXiv:2407.11418.
[15] Liana Patel, Peter Kraft, Carlos Guestrin, and Matei Zaharia. 2024. ACORN: Per-
formant and Predicate-Agnostic Search Over Vector Embeddings and Structured
Data. InProc. SIGMOD. doi:10.1145/3654923
[16] Qdrant. 2026. Search: grouping, and the facet counts API. https://qdrant.tech/
documentation/search/search/. Accessed November 2026.
[17] Rodrygo L. T. Santos, Craig Macdonald, and Iadh Ounis. 2010. Exploiting Query
Reformulations for Web Search Result Diversification. InProc. WWW. doi:10.
1145/1772690.1772780
[18] Carrie Wang, Sihem Amer-Yahia, Laks V. S. Lakshmanan, and Reynold Cheng.
2026. On Efficient Approximate Aggregate Nearest Neighbor Queries over
Learned Representations.Proc. ACM Manag. Data4, 1 (2026). doi:10.1145/3786672
[19] Geoffrey S. Watson. 1964. Smooth Regression Analysis.Sankhy ¯a: The Indian
Journal of Statistics, Series A26, 4 (1964), 359–372.
[20] Weaviate. 2026. Aggregate data. https://docs.weaviate.io/weaviate/search/
aggregate. Accessed November 2026.
[21] Meike Zehlike, Francesco Bonchi, Carlos Castillo, Sara Hajian, Mohamed Mega-
hed, and Ricardo Baeza-Yates. 2017. FA*IR: A Fair Top- 𝑘Ranking Algorithm. In
Proc. CIKM. doi:10.1145/3132847.3132938
[22] Qianxi Zhang, Shuotao Xu, Qi Chen, et al .2023. VBASE: Unifying Online Vector
Similarity Search and Relational Queries via Relaxed Monotonicity. InProc. OSDI.
[23] Haojia Zhu, Qinyuan Xu, Haoyu Li, Yuxi Liu, Hanchen Qiu, Jiaoyan Chen, and
Jiahui Jin. 2026. Aggregation Queries over Unstructured Text: Benchmark and
Agentic Method. arXiv:2602.01355.