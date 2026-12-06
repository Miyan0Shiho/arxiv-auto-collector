# Web-to-Table: A Comparison of RAG Pipelines for Web-based Table Completion

**Authors**: Thu-Huong Vu, Christian Bizer

**Published**: 2026-12-02 11:09:41

**PDF URL**: [https://arxiv.org/pdf/2612.03623v1](https://arxiv.org/pdf/2612.03623v1)

## Abstract
Tables that describe entities by their attributes are a common way to collect and compare information, but the values needed to fill such tables are often spread over web pages that differ in format, recency and reliability. Retrieval-augmented generation (RAG) can fill table cells from the live web and link every value to the evidence that supports it, yet it is unclear how retrieval for this task is best organised. We compare three RAG pipelines within Web-to-Table, an evaluation framework in which all pipelines share entity matching, evidence-only extraction and deterministic data fusion, and differ mainly in their retrieval strategy. The value-wise pipeline searches once per cell, the record-wise pipeline once per entity, and the adaptive RAG pipeline performs additional searches, with queries written by the language model, wherever evidence remains insufficient. On W2T-Bench, a new benchmark of 1,200 cells on products, cities and athletes with multi-hop attributes and the reference sources excluded, the adaptive RAG pipeline was the most accurate on every dataset across three rounds. It reached 89.9% cell accuracy against 85.1% and 70.4%, while issuing 41% fewer searches and incurring approximately 26% lower cost than the value-wise pipeline. All pipelines achieved approximately 95% precision on filled cells, so they differed mainly in how many cells they could fill.

## Full Text


<!-- PDF content starts -->

Web-to-Table: A Comparison of RAG Pipelines for
Web-based Table Completion
Thu-Huong Vu
Data and Web Science Group
University of Mannheim
Mannheim, Germany
thu.vu@students.uni-mannheim.deChristian Bizer
Data and Web Science Group
University of Mannheim
Mannheim, Germany
christian.bizer@uni-mannheim.de
Abstract—Tables that describe entities by their attributes are a
common way to collect and compare information, but the values
needed to fill such tables are often spread over web pages that
differ in format, recency and reliability. Retrieval-augmented
generation (RAG) can fill table cells from the live web and link
every value to the evidence that supports it, yet it is unclear how
retrieval for this task is best organised. We compare three RAG
pipelines within Web-to-Table, an evaluation framework in which
all pipelines share entity matching, evidence-only extraction and
deterministic data fusion, and differ mainly in their retrieval
strategy. The value-wise pipeline searches once per cell, the
record-wise pipeline once per entity, and the adaptive RAG
pipeline performs additional searches, with queries written by
the language model, wherever evidence remains insufficient. On
W2T-Bench, a new benchmark of 1,200 cells on products, cities
and athletes with multi-hop attributes and the reference sources
excluded, the adaptive RAG pipeline was the most accurate on
every dataset across three rounds. It reached 89.9% cell accuracy
against 85.1% and 70.4%, while issuing 41% fewer searches
and incurring approximately 26% lower cost than the value-wise
pipeline. All pipelines achieved approximately 95% precision on
filled cells, so they differed mainly in how many cells they could
fill.
Index Terms—table completion, retrieval-augmented genera-
tion, adaptive RAG, table augmentation, benchmark
I. INTRODUCTION
Relational tables describe a set of entities, such as products,
cities or people, by a shared set of attributes, which makes
values comparable [1]. The rows and columns of such a table
are often defined before its values are known. An analyst who
compares cities as candidate office locations may ask for the
country, the population, the current mayor and whether the
city’s population exceeds that of its national capital. Some
of these values appear on almost every page about a city,
others rarely, and some nowhere as such. Pages may report the
metropolitan area instead of the city proper or a mayor who
has since left office, and a search for Berlin, New Hampshire,
may return pages about the German capital. For every cell,
the analyst searches, verifies the entity, normalises the value,
cross-checks it and leaves the cell empty if no page states it.
Gathering such information has long been described as highly
labour-intensive [2].
Large language models (LLMs) offer a shortcut, but their
parametricknowledge tends to be incomplete for less popular
entities [3], [4], can be outdated, and gives no indication ofwhere a value comes from [5]. For instance, [6] showed that
for the task of generating Wikipedia tables from parametric
knowledge, the F1 score of the best tested LLM only reached
30.9% even with the entity keys given. Besidesrecency, a
central motivation for retrieval is thereforetraceability. If
every filled value is connected to evidence from the web, such
as the page, its date and the cited passage, a user can check
whether this evidence supports each cell instead of trusting the
model. Retrieval-augmented generation (RAG) provides this
connection [5], [7] and has developed towards agentic systems
that search again when evidence is insufficient [8]–[10]. Most
RAG systems, however, produce free-form text.
This paper investigatesweb-based table completion[1]
using RAG pipelines. We address the following task: A user
provides a schema specifying the attributes of interest, each
with a type, a unit or format, and a short description, and a
list of entity names, possibly with some cells already known.
Every cell to be filled should receive the value that holds
for the entity, using only evidence retrieved from the web,
together with provenance information about the sources behind
it (Fig. 1). Unlike in question answering, values must be
normalised to a common format [19], retrieved pages may
concern another entity [17] or be outdated or differently
scoped [20], some attributes need facts about a second entity,
and a cell without evidence should stay empty [14]. These
are classical concerns of data integration [11], [12] and claim
verification [13].
Existing systems fill tables from web tables or knowledge
bases [2], [14] or impute values from data lakes in a single
pass [15]–[17], and agents that fill tables from the live web
complete only about 5% of the tables without an error [18].
To the best of our knowledge, no prior work has systemat-
ically compared cell-wise, entity-wise, and iterative retrieval
strategies for this task under otherwise identical conditions.
This paper investigates how different RAG pipelines for
web-based table completion affect accuracy, coverage, and
cost. We address two research questions. First, we investigate
how two static RAG pipelines, avalue-wisepipeline that
searches once per cell and arecord-wisepipeline that searches
once per entity, compare in terms of accuracy, coverage, and
cost to anadaptivepipeline that performs additional, targeted
searches when evidence is insufficient (RQ1). Second, we
arXiv:2612.03623v1  [cs.CL]  2 Dec 2026

(a) Input
City Country MayorExceeds
capital
Berlin
Berlin (New
Hampshire)?
??
??
??(c) Output
City Country MayorExceeds
capital
Berlin
Berlin (New
Hampshire)Germany Kai Wegner false
United States Robert Cone false
(b) Evidence for one cell
Provide whether the city proper’s population exceeds that of its country’s
capital as of 20261search
live webBerlin Berlin, NH Washington, D.C.
population 9.5k population 0.70M capital of Germany
reputation 0.92 reputation 0.47 reputation 0.88✓ ✓ 2match
9.5k<0.70M⇒false 3extractfalse (S2, S3)
false (S4)
true (S5)fusion resolver
(e.g., voting)4fuse
false
sources, dates,
resolver, rationale
Fig. 1. Web-based table completion for the cellpopulation exceeds national capitalof Berlin (New Hampshire). (a) Given a schema and a list of entities, the
pipelines attempt to fill every missing cell. (b)1A search sends a query to the web, from which the reference sources are excluded, and each source receives
a reputation score.2Entity matching removes a page about the German capital but keeps a page about Washington, D.C., since it is needed to answer the
query.3Extraction derives a candidate by comparing the two populations, while other sources yield further, possibly conflicting candidates.4A deterministic
resolver chooses one value. (c) Every filled value stays connected to its sources, dates, resolver and rationale.
investigate how the relative effectiveness of these pipelines
depends on attribute difficulty and entity web coverage (RQ2).
As a secondary analysis, we examine whether providing
known attribute values in partially completed tables improves
the retrieval of missing values.
The contributions of the paper are as follows:
1)An evaluation framework.We introduce Web-to-Table,
an evaluation framework in which pipelines share re-
trieval, entity matching, evidence-only extraction and
deterministic data fusion, so that every filled value
remains connected to its sources and every run can be
repeated on its cached evidence.
2)Three pipelines.We design value-wise, record-wise, and
adaptive RAG pipelines that differ in their retrieval
granularity and degree of flexibility. The adaptive RAG
pipeline has bounded flexibility: rules decide when to
search and stop, and the LLM only formulates targeted
queries.
3)A benchmark.We present W2T-Bench, a benchmark of
1,200 cells on products, cities and athletes of the 2026
Winter Olympics, with graded attribute difficulty and
entity coverage, multi-hop attributes, namesakes, time-
sensitive facts and cells without a true value, whose
reference sources are excluded from retrieval.
4)An empirical comparison.We compare the pipelines
across three rounds and trace every failing cell to the
stage where its evidence was lost. The results suggest
that the adaptive RAG pipeline is the most accurate, at
lower cost than per-cell retrieval. The qualitative error
analysis identifies insufficient, outdated and conflictingweb evidence as recurring causes of failures.
Section II describes the pipelines and the shared compo-
nents, Section III the benchmark and metrics, Section IV
the experimental setup and Section V the results. Section VI
discusses related work, and Section VII concludes the paper.
The code, benchmark and prompts are available in the project
repository on GitHub1.
II. THEPIPELINES
The three pipelines turn retrieved pages intocandidate
values, each representing a possible value of an attribute sup-
ported by one or more sources with its date, URL, reputation
and a short rationale. They share the same retrieval module,
matching and extraction stages and fusion step (Section II-D)
and differ mainly in how they organise retrieval (Fig. 2,
Table I). Since all pipelines process the retrieved sources with
the same stages, differences between them can largely be
attributed to their retrieval granularity and degree of flexibility.
Fig. 3 shows the three pipelines on the same entity from the
benchmark runs, the city of Antananarivo.
A. Value-Wise Pipeline (P1)
P1 treats table completion as a set of independent factual
questions, such aswho is the mayor of Antananarivo as of
2026?, resembling a cell-by-cell reading of claim verification
[13]. For every cell to be filled, P1 issues one search with a
templatecell querythat names the attribute, the entity and its
type, and a time clause, retrieves the topkpassages, filters
them by entity matching and extracts candidates with the
1https://github.com/wbsg-uni-mannheim/web-to-table/

Input:schema (type, unit/format, description, resolver)·entities·prefilled cells
Output:fuse (per-attribute resolver)→type cast→table assemble→write augmented table+run tracesP1: for each cell to be filled
Retrieve
cell query, top-k
Entity matching
query-aware
Extraction
cell template
one attribute, cross-sourceP2: for each entity
Retrieve
entity query, top-k
Entity matching
entity-only
Extraction
record template
all attributes, per sourceP3: for each entity, loop
Evaluate memory
tag attributes, choose turn
Entity turn
as P2Cell turn
as P1
Query generation (cell turn)
matching·extraction
Working memory (candidates)
until stop
Fig. 2. The three pipelines of Web-to-Table. They share retrieval (blue), the LLM stages (orange) and fusion. P3’s entity turns repeat P2’s sequence, and its
cell turns run P1’s sequence on a query written by the model, until every attribute is sufficient or the search budget is spent.
TABLE I
THE THREE PIPELINES FOR ONE ENTITY WITHmATTRIBUTES TO BE
FILLED(k:RESULTS PER SEARCH,B:SEARCH BUDGET PER ENTITY OF
P3).
P1 value P2 record P3 adaptive
Unit of retrieval cell entity entity, then cell
Query template per cell template per en-
titytemplate, then LLM-
written per attribute
Entity matching query-aware entity-only by turn type
Cross-source
derivationyes no cell turns only
Termination one pass one pass sufficiency or budget
Searchesm11toB
LLM calls≤2m≤2≤3B−QE
cell template. Every attribute thus receives its own sources,
so a rarely stated attribute is not crowded out by those that
dominate a profile page, and up tokdedicated sources per
cell can corroborate or outvote one another.
Entity matching runs in aquery-awaremode, so a page
needed to answer the cell query is kept even if it describes
another entity, such as the national capital for the attribute
population exceeds national capital. The cell template then
allows a value to be derived across sources if they share a
basis, that is, the same definition, scope and a comparable
time. For instance, the populations of a city and of its capital,
both for 2026, may come from different pages, and the derived
value cites the sources it combines in its rationale.
Example and expected behaviour.For the mayor of An-
tananarivo, P1’s five pages name two office holders, and fusion
keeps the more recent one (Fig. 3a). P1 should thus collect the
most candidates per filled cell, which may work best for time-
sensitive facts, where several current pages can outvote an
outdated one. A template query names only the target entity,
however, so facts about a second entity are retrieved only if
they are covered by the search results, and the cost grows
linearly with the number of cells to be filled.B. Record-Wise Pipeline (P2)
P2 follows the classical sequence of information extraction
and data integration. It issues oneentity querythat lists all
attributes to be filled, and each of thekretrieved pages yields
thepartial recordit states. Matching runs in anentity-only
mode, and extraction uses therecord template, which extracts
all attributes in one call and grounds every value, including a
derived one, in a single page. Sources retrieved to cover many
attributes at once may differ in scope, date or definition, so
combining facts across them risks comparing, for instance, a
city-proper population with a metropolitan one. Fusion then
reconciles the partial records attribute by attribute.
Example and expected behaviour.For Antananarivo, each
of P2’s five pages states part of the record, but none states the
mayor or the GDP trend (Fig. 3b). P2 thus casts a wide but
shallow net. A single search for all attributes may miss even
easy ones, and a multi-hop value is filled only if one page
states every fact it needs. On the other hand, P2 should be the
cheapest pipeline.
C. Adaptive RAG Pipeline (P3)
P1 and P2 commit to their retrieval before seeing any
evidence, and a single pass is often insufficient for multi-
step questions [9]. Iterative retrieval lets a system judge when
and what to retrieve next [21], but unrestricted autonomy may
lead to excessive tool calls, high and variable cost and limited
reproducibility [8], [22]. P3 therefore bounds its autonomy.
It starts with P2’s static sequence and adds targeted searches
only for attributes whose evidence remains insufficient, with
a fixed budget and an explicit stopping rule [8]. Rules decide
which action runs next and when to stop. The LLM decides
only the content of a targeted query.
Working memory and sufficiency.For each entity, P3
keeps the number of searches issued and, per attribute, its
candidates, the entity-level and cell-level queries that covered
it and the domains that already supplied it. LetC abe the
candidates of attributea,r(c)the reputation of the source of
candidatec(see Section II-D),y(c)the year of its timestamp

(a) P1, cellmayor, then the full row
Cell query:“Provide the mayor for the city Antananarivo as of 2026.”query-aware matching
[S1] rfi.fr 0.87·2026-04-22 match F. Ralambomanana
[S2] tanikomadagascar.com 0.05·2026-04-01 match F. Z. Rajonson
[S3] lexpress.mg 0.48·2026-04-16 match F. Ralambomanana
[S4] madagascartribune.com 0.03·2026-04-16 match F. Ralambomanana
[S5] 2424.mg 0.54·2026-04-16 match F. Ralambomananafusion:most recent
⇒F. Ralambo-
manana✓
countryfounding
yearcontinent pop. (M) density mayorexceeds
capitalGDP trend
Madagascar
5 cand.1625
6 cand.Africa
5 cand.1.28
out of tol.14491
out of tol.Ralambo-
mananafalse
5 cand.Increasing
3 cand.
Full row: 8 searches, 16 LLM calls, 6 of 8 cells correct.(b) P2, partial records of one entity search
Entity query:“Provide the following information about the city Antananarivo as of 2026: country, . . . , country
GDP per capita trend 2025–2026.”entity-only matching
countryfounding
yearconti-
nentpop.
(M)density mayorexceeds
capitalGDP
trend
[S1] macrotrends.net Madag. – – – – – – –
[S2] worldview-
data.comMadag. 1625 –1.28
(2018)14491
(2018)–false∗ –
[S3] worldstats.io Madag. – –1.35
(2026)– –false∗ –
[S4] ebsco.com Madag. 1610 – – – –false∗ –
[S5] worldfact-
books.comMadag. –Africa∗ – – –false∗ –
fused row (4 of 8) Madag. 1610 Africa 1.35 14491 empty false empty
V oting, with a reputation tiebreak for the founding year; most recent for population and density.∗derived within
one page.
(c) P3, tag of each attribute before each search, and the generated queries of the cell turns
#1
entity#2
entity#3
cell#4
cell#5
cell#6
cellfinal
country (E)
founding year (E)
continent (E)
population (M, ts)
density (M, ts)
mayor (M, ts)
exceeds capital (H)
GDP trend (H)E S S S S S S
E S S S S S S
E S S S S S S
E S S S S S SE E C C C S S
E E C C C C S
E E C S S S S
E E C C S S SMadagascar✓
1610✓
Africa✓
1.35×
14490×
F. Ralambomanana✓
false✓
Increasing✓fused value #3 mayor(no candidates yet): “Who is the current mayor governing the entire city of Antananarivo as of
2026, and what is their full name?”→5 candidates, incl. rfi.fr (r=0.87)⇒sufficient
#4 GDP trend(no candidates yet): “Which country is Antananarivo in, what are that country’s GDP
per capita estimates for 2025 and 2026 on the same measurement basis, and does the percentage
change indicate Increasing, Decreasing, or Stable . . . ?”→worldometers.info (r=0.85), statista.com
(r=0.92): Increasing, derived⇒sufficient
#5 continent: “On which continent is the city of Antananarivo located?”→3 candidates⇒sufficient
#6 density: “What is the latest available population density of Antananarivo city proper as of 2026 . . . ?”
→3 candidates⇒sufficient
Fig. 3. The three pipelines on Antananarivo, a rarely searched city with all eight cells to be filled (benchmark run, unfilled-table setting). (a) P1’s five pages
for the mayor name the interim mayor and her successor, and themost recentresolver keeps the successor. The full row below shows every fused value with
its number of candidates. (b) P2’s single search returns five pages, each yielding a partial record. No page states the mayor or the GDP trend. (c) P3’s two
entity turns settle four attributes, and four cell turns with generated queries settle the rest (tags: E entity-level, C cell-level, S sufficient; framed: target of the
search; E/M/H: difficulty; ts: time-sensitive). P1, P2 and P3 get 6, 4 and 6 of 8 cells right with 8, 1 and 6 searches.
andts(a)whetherais time-sensitive. P3 considers attributea
assufficientif
|Ca| ≥3∨max
c∈Car(c)≥0.5∨ 
ts(a)∧max
c∈Cay(c)≥2025
.
(1)
Three candidates give fusion a basis for consensus, a well-
linked domain counts as authoritative, and a recent candidate
may outweigh stale ones for a time-sensitive attribute. The
criterion measures the support for an attribute rather than its
correctness. It decides only when P3 stops searching, whereas
the value itself is chosen by the attribute’s fusion resolver, as
in P1 and P2.
Control.Before every turn, a deterministic step tags each
attribute assufficient, asentity-levelif fewer thanQEentity-
level queries covered it, ascell-levelif fewer thanQCcell-
level queries covered it, and asexhaustedotherwise. P3 stops
when every tag is terminal or the budget ofBsearches per
entity is spent. Otherwise, it runs oneentity turnfor all entity-
level attributes if any exist, and else onecell turnfor a single
cell-level attribute. An entity turn repeats P2’s sequence. The
first one issues P2’s query and, through the retrieval cache,
sees exactly P2’s sources, so P2 and P3 start from identical
evidence, and an entity settled by its first turn costs the same
searches and LLM calls as in P2. A second entity turn excludes
the domains that already supplied a candidate value for an
attribute, which broadens the pool of sources at the cost of
one search. Cell turns prioritize attributes without candidates
first, since only these would otherwise stay empty, and among
equals easier ones first.
Query generation.A cell turn runs P1’s sequence, with
query-aware matching and the cell template, on a free-form
query that the model writes after reviewing the queries alreadytried for the attribute. The model chooses between a multi-hop
decomposition, which names every sub-fact so that one search
can surface them together, and a direct lookup from a new
angle. Three constraints keep the query evidence-seeking: it
must not repeat an earlier query, must not embed facts that the
model believes, such as the name of a country’s capital, and
must not name a website, which could steer retrieval towards
the excluded reference sources.
Example and expected behaviour.For Antananarivo, the
first entity turn settles four attributes, and subsequent cell turns
target the mayor and GDP trend attributes, whose generated
query names every sub-fact (Fig. 3c). P3 is thus expected to
gain on multi-hop attributes and to cost between P2 and P1. Its
sufficiency rule may, however, accept a page that lags behind
a change. The population, for instance, became sufficient
through a single 2026 candidate from a weakly linked page.
D. Shared Components
Input.A table is given as a list of entities with any known
values and a schema. Each attribute has a type (numerical,
categorical, temporal or boolean), a target unit or format,
a one-sentence description with the required conventions, a
fusion resolver and a difficulty grade. The description fixes,
for instance, that a population refers to the city proper or that
a founding year is a bare year, so that extraction can normalize
candidate values to a single form.
Web retrieval.All pipelines access the web only through
the Exa search API,2which ranks pages by the meaning of a
query and returns the topkpassages with a publication date.
Template queries are built by rules as full sentences from the
2https://exa.ai

attribute, the entity and its type, a time clause such asas of
2026and, when known values exist, a disambiguation suffix
with up to three of them. Every search excludes the domains
from which the ground truth was compiled (Section III), and
search results are cached, so every run is repeatable on its own
evidence. Each source receives a reputationr∈[0,1]from its
domain’s Open PageRank score,3a proxy for link authority,
not for correctness.
Entity matching.After every search, one LLM call receives
the entity’s name, type and known values together with the
retrieved passages and labels each source as referring to
the target (match), positively identifying a different entity
(conflict) or not mentioning it (no signal), with a confidence.
Only a conflict with a confidence of at leastτremoves the
source. Keeping a page that does not mention the entity is
cheap, since extraction cannot use values the page does not
state, whereas discarding a relevant page of a rare entity is
costly.
Extraction.A second LLM call reads the admitted sources
and returns, as JSON, the candidates of every source for
the attributes to be filled, each with a value, unit, timestamp
and rationale. The prompt gives each attribute’s type, unit or
format and description from the schema, a few-shot example,
and four rules: extract what answers the attribute’s definition,
normalise the value to the target unit and format, use evidence
only, never world knowledge or estimates, and derive a value
only when every needed fact is stated and the computation
is deterministic, such as arithmetic or a comparison. The
model cites only the number of the source block, so URL
and reputation are attached from the retrieval result and every
cited source was actually retrieved. Matching and extraction
share a prompt prefix, so the second read of the sources can
be served from the provider’s input cache. All prompts and
few-shot examples are available in the repository.4
Fusion and trace.Fusion is implemented as code, since
LLM-based conflict resolution tends to over-trust less credible
sources [20]. It uses the PyDI data integration framework,5
which treats the candidates of an entity as records from
different sources and fuses them attribute by attribute. Each
attribute uses one resolver, either voting, median, average,
maximum, minimum ormost recent, which selects the latest
dated claim, makes an attribute time-sensitive and runs outside
PyDI. Ties are broken by reputation and then by timestamp,
and a cell without candidates remains empty. Every fused
value is then cast to the type and format of its attribute, and
a value that cannot be cast is kept as a cast error, which
lowers schema validity. The run trace stores the candidates,
resolver, winning source and rationale of every cell, so each
value remains connected to its evidence.
Implementation.Web-to-Table is implemented in Python.
The stages exchange typed Pydantic models, P3’s control loop
is a LangGraph state graph, and fusion uses PyDI. Exa was
3https://keywordseverywhere.com/openpagerank
4https://github.com/wbsg-uni-mannheim/web-to-table/
5https://github.com/wbsg-uni-mannheim/PyDITABLE II
THE THREE DATASETS. COVERAGE TIERS ARE SET BY THE AVERAGE
MONTHLYWIKIPEDIA PAGE VIEWS(JUNE2025TOMAY2026)OR,FOR
PHONES,BY THE HIT COUNT OF THE MODEL PAGE ONGSMARENA.
Product City Athlete
Entities from GSMArena Wikipedia Olympic results
Head / mid /
tail≥2.5M /≥100k /
<100k hits≥100k /≥50k /<50k
views≥30k /≥2k /<2k
views
Ground truth GSMArena,
WikipediaWikipedia, municipal
sites, IMF, World
Population ReviewOlympic results,
Wikipedia
Excluded do-
mainsgsmarena.com imf.org,
worldpopulation
review.comolympics.com
Main
challengeunits, identifier gran-
ularity, predecessorsnamesakes, city proper
vs. metro area, chang-
ing factsresults after model
cut-offs, changing
nationality
used in itsautomode with highlights and without a date filter.
All LLM stages used gpt-6.1-sol through the OpenAI API with
fixed prompts and few-shot examples.
III. THEW2T-BENCHBENCHMARK
W2T-Bench is designed to examine how the unit and
adaptivity of retrieval affect table completion. It stratifies
entities by their web coverage into head, mid and tail entities,
to vary how much evidence exists, and attributes by their
difficulty, from direct lookups to multi-hop comparisons, to
vary how hard the evidence is to retrieve and thus how much
a targeted search may help. The two dimensions are crossed,
so that their effects can be examined separately. To our
knowledge, existing table-filling benchmarks do not stratify
along these dimensions. WikiTabGen measures what models
remember about Wikipedia tables [6], and WideSearch and
DeepWideSearch combine entity discovery with filling and
restrict their ground truth to facts that are stable over time [18],
[23]. W2T-Bench instead provides the entities up front, so that
only table completion is tested, and includes facts that change
over time, so that values must be retrieved and integrated rather
than recalled from memory.
Datasets and entities.W2T-Bench has three datasets of
50 entities and eight attributes each, 1,200 cells in total
(Tables II and III). Each entity type stresses a different part
of the task.Productsare smartphones, whose specifications
appear in varying units and levels of detail, which stresses
extraction, normalisation and fusion, and whose predecessors
provide second entities.Citiesoffer many namesakes, several
defensible readings of the same attribute and facts that change,
which stresses entity matching and recency.Athletesof the
2026 Winter Olympics stress retrieval, since their results
postdate the training data of many current models.
Entities are stratified by web coverage into 20 head, 20
mid and 10 tail entities. For cities and athletes, coverage is
measured by page views as in PopQA [3], and phones are
tiered by the hit count of their model page, with the thresholds
set per dataset so that each tier received its quota. Within
each tier, entities were chosen by hand for diversity and to
include cases that exercise specific stages. The cities include

TABLE III
ATTRIBUTES OFW2T-BENCH BY DIFFICULTY. HARD ATTRIBUTES ARE
COMPARISONS(C)OR BRIDGE COMPARISONS(B)THAT NEED FACTS
ABOUT A SECOND ENTITY. TIME-SENSITIVE ATTRIBUTES ARE MARKED
WITH†.
Easy Medium Hard
Product launch OS, battery
capacity, screen sizechipset, GPU, GPU
designerlarger screen than prede-
cessor (B), battery dif-
ference from predecessor
(B)
City country, founding
year, continentpopulation†,
population density†,
mayor†population exceeds na-
tional capital (C), coun-
try GDP per capita trend
2025–26 (B)
Athlete represented country,
sport, birth dateOlympic appearances,
medals won, repre-
sents birth countrymedal change since pre-
vious Games (B), coun-
try ranked above host (B)
small namesakes of large cities (Berlin, New Hampshire,
Paris, Texas, and Milan, Tennessee), city-states (Singapore,
Monaco, Vatican City), a transcontinental city (Istanbul) and
cities whose population differs strongly between city proper
and metropolitan area (Tokyo, Mumbai). The phones in-
clude regional versions of one model, variants with different
specifications, shared name prefixes (iPhone 12, 12 Pro and
12 Pro Max) and models without a direct predecessor. The
athletes include changes of sporting nationality, Individual
Neutral Athletes and a sport new in 2026.
Attributes.Attributes are stratified by difficulty into three
easy, three medium and two hard attributes. Together they
cover four data types (numerical, categorical, temporal and
boolean), single and multiple true values, and both stable and
changing facts. Easy attributes have a single, stable answer
found by direct lookup, as in SimpleQA and PopQA [3], [4].
Medium attributes are stated by fewer sources, may change
over time or need one step of inference, such as the company
that designed a smartphone’s GPU. Hard attributes correspond
to comparison and bridge-comparison questions of multi-hop
QA [24], [25]. A comparison contrasts a property of two
entities, and a bridge comparison first identifies a second
entity, such as the predecessor of a phone or the host nation of
the Games, and then compares. Their value is rarely stated on
a page about the entity, so a single retrieval pass is expected
to miss part of the evidence. Difficulty and coverage are
crossed, so that every coverage tier contains all difficulty
levels in the same proportions within each domain. Population,
density and mayor are resolved bymost recentand are thus
time-sensitive, whereas Olympic appearances and medals are
resolved by their maximum, since a page written during the
Games can only undercount them. The founding year is easy
by its reasoning but was included as a fusion challenge, since
many cities have several dates that can each be called their
founding. Each attribute description fixes the conventions that
a difference in granularity might otherwise turn into a conflict,
such as the designer rather than the manufacturer of a GPU
or the city proper rather than the metropolitan area.
Ground truth.One ground-truth table per dataset wascompiled from the sources in Table II, normalised to the
schema and re-checked for recent changes shortly before the
runs. A cell holds a value, a set of accepted alternatives or
a null. Alternatives cover lexical variants (Adreno 850 and
Qualcomm Adreno 850), levels of a hierarchy (Scotland and
the United Kingdom for Dundee) and multiple truths (the two
continents of Istanbul). An alternative must appear in a primary
or reference source, and the line runs between a different form
of a fact, which is accepted, and a different fact, such as a
loss of precision, which is not. A null states that no value
exists, as for the medal change of a debutant or the GDP trend
of Monaco, for which the reference publishes no estimate,
and tests whether a pipeline leaves the cell empty instead of
fabricating a value [26]. In the unfilled-table setting, 24 of the
1,200 cells are null. Every search excludeswikipedia.org,
wikidata.organdwikimedia.org, together with the
dataset-specific domains of Table II. Since the most authori-
tative sources are absent by design, values have to be found
on and integrated from secondary pages.
Input conditions.We evaluate the RAG pipelines under
two input conditions. In the unfilled-table setting, only the
entity names and the schema are provided, and all attribute
values must be retrieved. In the partially filled-table setting,
50% of the attribute values are provided as input, allowing
the pipelines to use these known values when retrieving the
remaining values. Cells are masked from ground truth at
random with a fixed seed within each of the nine strata of
coverage tier and difficulty, so that the prefill rate cannot
confound either dimension, and a prefilled null is given as
a confirmed absence.
IV. EXPERIMENTALSETUP
Runs and rounds.Arunexecutes one pipeline on one
dataset under one input type. Round 1, the main round,
comprises 18 runs over all pipelines, datasets and both input
types, which gives each pipeline 1,800 evaluated cells, 34 of
them null. Rounds 2 and 3 repeat the nine unfilled-table runs,
which carry the main comparison, to test the robustness of the
whole framework end to end. Before each round, the retrieval
and reputation caches were emptied, so that every round saw
the web at its own time, and within a round the three pipelines
of a dataset ran on the same day. All searches were made in
October 2026.
Parameters.All runs set the number of results per search
tok= 5, in line with findings that more retrieved context did
not raise accuracy in retrieval-augmented imputation [16] and
that deep research agents can suffer from over-retrieval [10].
P3 may issue at mostB= 6searches per entity, withQE= 2
entity-level andQC= 2cell-level queries per attribute, so
it makes at most 16 LLM calls per entity. Entity matching
removes a source only for a conflict with a confidence of at
leastτ= 0.6. All constants were fixed before the benchmark
runs and are identical for every dataset.
Reporting.Results are reported descriptively for round 1
unless stated otherwise. Run-level metrics are averaged over
datasets without weighting. Variation is given as the standard

deviation over rounds 1 to 3, and where two pipelines are
compared on the same cells, we give the number of cells
solved by only one of them. Cost is estimated at list prices,
with searches at $0.007 each. Round 1 cost $72 in total, of
which $23 were searches, and took 13.8 hours.
Metrics.We organize the evaluation metrics into groups,
drawing inspiration from MaDI-Bench [27]. All metrics are
computed by code from the run traces and restricted to the
cells to be filled. No LLM acts as a judge.Output density
is the share of these cells that received a value, and, for
partially filled tables, thedensity gainits increase over the
input, measured on the whole table.Schema validityis the
share of filled cells that could be cast to the type and format
of their attribute, which shows how far extraction followed
the schema.Cell accuracyis computed over the cells with
a non-null reference. For each attribute, it is the share of
these cells that are filled correctly, where an empty cell counts
as wrong, and the shares are averaged without weighting, so
that every attribute counts equally regardless of its number of
null cells. Cells with a null reference are evaluated separately
by the outcomes. Stratified results instead report the share of
correct cells pooled over each slice. Correctness is decided
by type. Categorical values must match exactly after case
folding, booleans after coercion from forms such asyes/no,
dates as exact strings and static numbers at the precision of
the reference. The time-sensitive population and density must
lie within a relative tolerance of the reference [28], which we
set to 5%. Thefully-correct rateis the share of entities whose
every cell to be filled is correct, counting an empty null cell as
correct. Each cell further falls into one outcome, a correct or
incorrect fill, an incorrect or correct null, or a hallucination of
a value where the reference is null. From these, we report the
precision of filled cells, which separates how often a pipeline
finds a value from how often a value it commits to is right, the
null recall, that is, the share of null cells left empty, and the
null precision, the share of empty cells whose reference is null.
Costcomprises the LLM calls at the provider’s token prices
and the searches at the API’s list price, and is also reported
per filled cell.
V. RESULTS ANDDISCUSSION
This section first compares the pipelines overall (RQ1,
Section V-A), then by difficulty, coverage and input type (RQ2,
Section V-B), and finally traces the failing cells to their stages
and causes (Section V-C).
A. Overall Comparison
Correctness.P3 is the most accurate pipeline on every
dataset and under both input types (Table IV). In the unfilled-
table setting, it reaches a mean cell accuracy of 89.9%, against
85.1% for P1 and 70.4% for P2, and fills 92.1% of the cells,
against 87.9% and 71.7%. The paired comparison confirms
that the accuracy advantage is distributed across a substantial
number of cells. Of the 1,176 unfilled-table setting cells with
a non-null reference, P3 solves 90 that P1 does not, and P1
solves 35 that P3 does not. Against P2, the split is 233 to 5.The gap is largest on the strictest measure, as P3 gets every
cell of an entity right for 56.0% of the entities, P1 for 36.0%
and P2 for 7.3%. Since a single wrong or missing cell spoils
a row, this rate is particularly sensitive to failures on the two
hard attributes. The city dataset, with several time-sensitive,
multi-truth and multi-hop attributes, is the hardest for every
pipeline. It also exposes the limit of P2’s wide net, which
leaves 42% of the city cells empty.
Robustness.With fresh retrieval in every round, P3 had
the highest cell accuracy, output density and fully-correct
rate in every round and on every dataset, that is in all
27 combinations (Table V). The standard deviation of cell
accuracy over rounds 1 to 3 stays below two points for P1 and
P3 and reaches 5.4 points for P2 on the city dataset, whose
single entity query seems most exposed to a change in the top
five results. Since the three pipelines of a round searched the
web on the same day, P3’s advantage seems to stem from how
it spends its searches rather than from fresher evidence. An
earlier test round on the athlete dataset, with a retrieval cache
filled ten weeks before round 1, suggests that the age of the
evidence can matter as much. P1 reached 87.8% there, against
96.4–97.4% in rounds 1 to 3, mostly through the host-country
ranking (18% against 76–84%), possibly because federations
and statistics sites update their pages before the new winter
competing season.
Precision and empty cells.Table VI breaks every evaluated
cell down into its outcome. Of the cells they fill, all pipelines
are right in 95.1–96.4% of the cases, and in round 1, 101 of
the 102 null cells stayed empty. Rounds 2 and 3 filled 3 and
5 of their 72 null cells, mostly the GDP trend of Monaco
and Vatican City from aggregator pages whose estimates
the reference does not recognise. When a pipeline leaves a
cell empty, however, the cell usually had an answer. Under
unfilled-table setting, P2 leaves 26.8% of the answerable cells
empty, P1 10.3% and P3 6.0%, while incorrect fills are rare
and similar for all pipelines (2.6–4.4%). Of the 121 cells
that P1 left empty although they had an answer, P3 filled
66 correctly and none wrongly. The pipelines thus differ by
almost twenty points in accuracy at about the same precision,
mostly through empty cells. The evidence-only extraction rules
appear to support negative rejection in all pipelines, whereas
finding evidence for answerable cells depends on the workflow.
Efficiency.P2 is by far the cheapest pipeline, at about a
fifth of P1’s cost. P1 is the most expensive, with one search
and up to two LLM calls per cell, at $23.65 for the three
unfilled tables, of which searches make up 36%. P3 issues
41% fewer searches than P1 (704 against 1,200) and costs 26%
less ($17.46) while filling more cells correctly. The saving
holds in rounds 2 and 3, where P3 costs 23–24% less than
P1. In the partially filled-table setting, P3’s margin narrows,
since fewer cells share its entity-level searches while each cell
turn still costs three LLM calls. That the adaptive pipeline is
both cheaper and more accurate than the exhaustive one runs
against the usual trade-off between agency and cost [8]. P3
spends searches only where evidence is missing, a form of
budget-aware retrieval advocated in [9], whereas P1 spends

TABLE IV
RESULTS PER DATASET,INPUT TYPE AND PIPELINE IN ROUND1. UNFILLED-TABLE:ALL400CELLS PER DATASET, PARTIALLY FILLED-TABLE: 200
CELLS. MEAN:UNWEIGHTED MEAN OVER THE DATASETS. BOLD:BEST PIPELINE PER DATASET AND INPUT TYPE WHERE A DIRECTION IS MEANINGFUL.
Athlete City Product Mean
Unfilled-table Partially filled-table Unfilled-table Partially filled-table Unfilled-table Partially filled-table Unfilled-table Partially filled-table
MetricP1 P2 P3 P1 P2 P3 P1 P2 P3 P1 P2 P3 P1 P2 P3 P1 P2 P3 P1 P2 P3 P1 P2 P3
Coverage (%)
Output density 93.2 85.095.593.0 85.596.587.8 58.090.886.0 63.093.582.8 72.290.082.5 70.593.087.9 71.792.187.2 73.094.3
Density gain – – – 46.5 42.848.2– – – 43.0 31.546.8– – – 41.2 35.246.5– – – 43.6 36.547.2
Fusion ratio 89.0 80.9 75.7 87.1 80.7 77.7 90.6 71.1 78.0 85.5 72.2 75.4 83.4 82.0 83.3 88.5 85.8 86.0 87.7 78.0 79.0 87.0 79.6 79.7
Consistency (%)
Schema validity 100.0 100.0 100.0 100.0 100.0 100.0 99.7 99.6 99.7 100.0 99.2 99.5 100.0 100.0 100.0 100.0 100.0 100.0 99.9 99.9 99.9 100.0 99.7 99.8
Correctness (%)
Cell accuracy 96.4 88.598.895.4 87.498.976.9 51.582.177.4 56.084.382.1 71.288.781.1 69.490.085.1 70.489.984.6 70.991.0
Fully-correct rate 74.0 8.090.081.6 51.095.910.0 2.024.032.7 18.451.024.0 12.054.051.0 28.669.436.0 7.356.055.1 32.772.1
Null precision 51.9 23.377.842.9 20.785.74.1 1.25.4 3.61.4 0.0 11.6 7.220.08.6 5.121.422.5 10.634.418.3 9.035.7
Null recall 100 100 100 100 100 100 100 100 100 100 100 0 100 100 100 100 100 100 100 100 100 100 100 67
Efficiency
Cost (USD) 8.261.724.59 4.161.372.84 7.711.576.61 3.761.223.87 7.681.556.27 3.771.224.09 7.881.615.82 3.901.273.60
Tokens (M) 2.470.471.41 1.280.400.90 2.070.462.09 1.000.351.14 2.100.421.80 1.040.341.17 2.210.451.77 1.110.361.07
Searches 40050177 20049114 40050271 20049172 40050256 20049178 40050235 20049155
Runtime (h) 1.460.360.95 0.690.240.54 1.560.341.62 0.630.220.74 1.140.351.24 0.640.230.88 1.390.351.27 0.650.230.72
Cost/filled cell (ct) 2.210.511.20 2.230.801.47 2.200.671.82 2.190.962.07 2.320.541.74 2.290.862.20 2.240.571.59 2.240.881.91
Runtime/filled cell (s) 14.13.88.9 13.35.110.0 16.05.316.0 13.26.214.2 12.44.312.4 14.05.917.1 14.24.512.5 13.55.713.8
Cache hit rate 39.6 40.3 39.8 40.2 40.5 40.0 33.7 38.5 36.4 33.4 34.9 33.5 29.6 32.8 28.5 31.6 32.4 29.9 34.3 37.2 34.9 35.1 35.9 34.5
TABLE V
ROBUSTNESS OVER ROUNDS1–3 (UNFILLED-TABLE SETTING,FRESH
RETRIEVAL PER ROUND):MEAN±STANDARD DEVIATION(%).
Athlete City Product
Output P1 93.9±0.6 87.7±0.1 85.8±2.6
density P2 85.0±0.0 65.1±6.2 72.5±0.7
P395.8±0.493.1±2.191.2±1.0
Cell P1 97.0±0.5 77.1±0.1 84.0±1.9
accuracy P2 88.4±0.1 57.8±5.4 70.2±0.9
P399.1±0.483.5±1.587.9±0.8
Fully- P1 77.3±3.1 8.0±2.0 25.3±2.3
correct P2 8.0±0.0 1.3±1.2 10.7±2.3
rate P392.7±3.126.0±2.044.7±8.1
TABLE VI
OUTCOME OF EVERY EVALUATED CELL,ROUND1,POOLED OVER
DATASETS(COUNTS). CF/IF:CORRECT/INCORRECT FILL, IN/CN:
INCORRECT/CORRECT NULL, H:HALLUCINATION, PREC.:PRECISION OF
FILLED CELLS(%).
Input CF IF IN CN H Prec.
P1 Unfilled 1,003 52 121 24 0 95.1
Partial 501 22 67 10 0 95.8
P2 Unfilled 830 31 315 24 0 96.4
Partial 420 18 152 10 0 95.9
P3 Unfilled 1,058 47 71 24 0 95.7
Partial 538 27 25 9 1 95.2
one on every cell. The shared prompt prefix served 34.9% of
all input tokens from the cache.
B. Difficulty, Coverage and Input Type
Attribute difficulty.Accuracy falls from easy to hard
attributes for every pipeline and in every dataset (Table VII).
The pipelines differ little on easy and medium attributes and
diverge on hard ones, where P3’s advantage is concentrated.TABLE VII
CELL ACCURACY(%)BY ATTRIBUTE DIFFICULTY,ATTRIBUTE TYPE AND
ENTITY COVERAGE,ROUND1,POOLED OVER DATASETS AND INPUT
TYPES,OVER CELLS WITH A NON-NULL REFERENCE. MED.:MEDIUM,
CAT.:CATEGORICAL,NUM.:NUMERICAL,TEMP.:TEMPORAL,BOOL.:
BOOLEAN.n:EVALUATED CELLS PER PIPELINE,NULLS INCLUDED. BOLD:
BEST PER SLICE.
Difficulty Attribute type Entity coverage
easy med. hard cat. num. temp. bool. head mid tail
P1 97.2 88.6 60.1 89.1 85.598.067.9 85.7 85.8 82.7
P2 87.7 81.8 25.5 73.0 81.4 78.3 40.9 71.2 71.2 69.1
P398.5 91.7 75.0 94.1 89.496.180.1 93.1 90.8 84.1
n675 675 450 747 598 152 303 720 720 360
Of the 90 unfilled-table setting cells that P3 solves and P1
does not, 47 belong to a hard attribute. On hard attributes, the
pipelines rarely fill a cell with an incorrect value and instead
leave it empty, in 89%, 99% and 87% of their hard failures for
P1, P2 and P3. Failures on hard attributes thus appear to stem
mainly from missing evidence rather than from misreading
it, since their answer must be assembled from facts about a
second entity. The GDP trend of a city’s country is right in
69% of the unfilled-table setting cells for P3, 33% for P1
and 2% for P2, and the ranking of an athlete’s country above
the host nation in 92%, 76% and 8%. Neither fact is stated
on a page about the entity, and P3’s free-form queries name
every sub-fact explicitly, as in“Which country did Alysa Liu
represent at the 2026 Winter Olympics, which country hosted
those Games, and did her country finish above the host country
in the final medal table ranked by gold medals first?”Where
the second entity is itself hard to pin down, such as a phone’s
predecessor or the city-proper population of a capital, P3’s
gain over P1 is small or absent. P2’s low accuracy on hard
attributes may partly reflect its record template, which allows
derivation only from facts on one page.

Attribute type and reasoning.Direct lookups and infer-
ence attributes are solved well by P1 and P3 (93.1% and 94.4%
for direct lookups, 91.8% and 98.7% for inference), while
accuracy drops on comparisons (59.2% and 63.2%) and bridge
comparisons (60.3% and 77.6%), where the gap between P1
and P3 is largest. Among the attribute types (Table VII),
boolean attributes are the weakest type for every pipeline
(67.9%, 40.9% and 80.1% for P1, P2 and P3). This seems
to reflect difficulty rather than type, since three of the four
boolean attributes are comparisons. Temporal attributes, al-
though compared as exact strings, are among the most accurate
for P1 and P3 (98.0% and 96.1%), and their remaining errors
are mostly years of another founding event.
Where P3 is behind.On a few easy and medium attributes,
P1 is ahead in round 1, most clearly on the mayor (94% against
82%). A mayor can change at any time, and even reputable
pages may lag behind. A candidate from a reputable or recent
source makes such an attribute sufficient by (1), so P3 rarely
reaches a targeted query for it. Of the eight mayor cells that P1
answered correctly and P3 did not, seven never received a free-
form query. P1, by contrast, collects about four candidates per
mayor cell from sources retrieved for that cell alone, which
can outvote a lagging page. This advantage depends on the
state of the web, however, as P3 was ahead on the mayor in
rounds 2 and 3.
Sufficiency as a signal.Attributes that met (1) were correct
in 96% of the cases, against 43% for attributes that used up
their queries without becoming sufficient. All null cells are
among the latter, so P3 searched for a value that does not
exist until its queries ran out and then left the cell empty.
The tag could thus flag cells that need checking, although
it separates filled from empty cells far better than right from
wrong values. Of the 68 cells that were sufficient but wrong, 56
never received a free-form query, and most concern changing
figures such as populations.
Entity coverage.All pipelines lose less accuracy from head
to tail entities than from easy to hard attributes (Table VII),
and P3’s lead over P1 shrinks from 7.4 to 1.4 points. The
tiers are defined by page views on one site, while retrieval
searches the whole web, where a tail athlete may still have
a federation profile and a tail phone a specification page in
several shops. Matching removed about as many sources for
tail entities (3.0%) as for head entities (2.6%). What does
change with coverage is the agreement of the evidence. The
candidates of tail entities differ more often (25.6% of the cells
with at least two candidates, against 19.4% for head entities),
so a single weak page carries more weight. Within W2T-
Bench, retrieval-augmented table completion thus appears less
sensitive to popularity than parametric knowledge was reported
to be [3]. The special entities caused almost no wrong-entity
values. For the small namesakes of large cities, no pipeline
returned a value of the larger city, and for the regional variants
of phones, no pipeline filled a single wrong value.
Input type.On the 590 cells per pipeline that were to be
filled under both inputs, known values helped P2 most (+2.0
points), P3 slightly (+1.0) and left P1 unchanged (−0.2). ForTABLE VIII
FAILING CELLS,POOLED OVER DATASETS AND INPUT TYPES,ROUND1,
BY THE LAST CHECKPOINT THEIR EVIDENCE PASSED(SHARE OF THE
PIPELINE’S FAILURES IN%). NO CELL WAS A RETRIEVAL FAILURE.
Extraction
Failures Matching empty value Fusion
P1 262 0.4 71.4 15.6 12.6
P2 516 0.0 90.5 5.4 4.1
P3 171 0.0 56.1 24.6 19.3
P3, the gain was concentrated on tail entities (+5.9 points).
Known values make broad entity queries more specific and
leave more of P3’s budget per remaining cell, but add little
to cell queries that already target one attribute. They can also
mislead. For Mika ¨el Kingsbury, the suffixrepresented country
CAN, sport Freestyle Skiing, medals won 2steered P1’s search
towards all-time medal tables of freestyle skiing instead of the
2026 medal table.
C. Error Analysis
This subsection examines why cells fail, first by locating
the stage at which the evidence of a failing cell was lost, then
by identifying the causes behind these losses. Each failing cell
is attributed automatically to the last checkpoint its evidence
passed, namely retrieval, entity matching, extraction or fusion.
A cell with candidates shows that retrieval and matching
succeeded, and a fusion failure requires a correct candidate
that fusion did not choose, which separates values that were
never extracted from values that were extracted but not chosen.
To identify the causes, failing cells were sampled from every
checkpoint for diversity across dataset, difficulty and coverage,
and read against their sources until no new cause appeared.
This review shows which causes occur, not how often.
Stages.Little evidence is lost before extraction (Table VIII).
Every search returned five sources, matching labelled 3.2% of
16,325 sources as another entity, and it removed all retrieved
passages for a single cell in round 1: the mayor of Manchester,
whose five pages all concerned the elected Mayor of Greater
Manchester, while the city itself is led by its council leader.
Most failing cells reached extraction, which found no state-
ment of the attribute in the sources. These cells thus seem to
be failures ofretrieval relevance, where the search returned
pages about the right entity but not the page that answers the
attribute. P3 leaves 96 answerable cells empty, against 188 for
P1 and 467 for P2, while its number of wrong values (75) is
about the same as P1’s (74). Adaptive allocation of searches
thus seems to turn empty cells into filled ones without making
the values more reliable, and P3’s higher share of value and
fusion failures mainly reflects that it has fewer empty cells.
The failure rate grows with difficulty for every pipeline, from
2.8%, 12.3% and 1.5% of the easy cells to 36.9%, 68.9% and
23.3% of all hard cells including those with null reference
for P1, P2 and P3, and 87–99% of the hard failures are
empty extractions. Failures on medium attributes are rarer but

TABLE IX
REPRESENTATIVE CASES(UNFILLED-TABLE SETTING):EXPECTED VALUE,
OBSERVED OUTPUTS AND THE CAUSE OF THE FAILURE.
Cell (expected) Output Cause
Sidney Crosby,
ranked above
host (false)P1, P3: false
P2: emptyQuery–need mismatch (P2). The entity query returns
athlete profiles without a medal table. The cell
queries of P1 and P3 find it and derive the value
across two sources.
Benjamin Lynch,
ranked above
host (false)P1: false
P2, P3: emptyEvidence split across turns (P3). One cell turn finds
the delegation and the host, the next the final medal
table, but extraction reads each turn on its own.
Shanghai,
mayor (Zhu
Zhongming)P1: correct
P2, P3: Gong
ZhengTemporal lag (P2, P3). The mayor changed in
September 2026. P2’s page predates the change, and
P3 accepts the same candidate as sufficient, while
P1’s five sources include the change.
iPhone 11 Pro,
battery difference
(388)P1: 532
P2, P3: 388Erroneous source (P1). Some pages carry a ru-
moured pre-launch capacity, and the reputation
tiebreak chooses the best-linked of three values.
mostly wrong values, concentrated on the time-sensitive city
attributes, where evidence exists but disagrees.
Matching and extraction.Matching removed most sources
in the product dataset (6.5%), whose regional variants and
sibling models share most of their name with the entity, and the
manual review found no usable page among the rejected ones.
Of the 15,070 extracted candidates, about half were stated by a
source, a quarter derived and a fifth normalised to the schema.
Derivation is thus a regular part of extraction rather than an
exception, which the cross-source license of the cell template
makes possible for multi-hop attributes.
Fusion.Fusion was the last checkpoint for 87 cells, 9.2%
of all failures. By definition, each of them had a correct
candidate that fusion did not choose. In 24 cells, the correct
value had fewer supporting candidates than a wrong one, and
in 41 the two were tied, 21 of these ties being decided by
the reputation tiebreak. Only in 22 cells did the correct value
have a majority, all of them under themost recentresolver,
which by design prefers the newest dated claim. In nearly all
fusion failures, the resolver thus seems to have applied its
rule correctly to evidence in which the wrong value was at
least as well represented. Judged alone, fusion would appear
responsible for a tenth of the failures, which illustrates why
integration steps are best evaluated together [27].
Causes.The manual review suggests that empty cells trace
back mostly to retrieval and wrong values mostly to the content
of the pages (Table X). A query–need mismatch was the
most common cause of empty cells, above all for P2, whose
single query cannot express eight needs at once. Under the
evidence-only rule, such related but irrelevant context leads
to an empty cell rather than a contaminated answer. Wrong
values arose mostly from temporal lag, scope mismatches and
erroneous sources, which resemble the outdated values and
values at another level of detail that [28] found in fused web
data. They also interact with the resolvers, since the newest
page about a population is often an estimate for another scope.
Errors of the model were rare, and the review found no value
that contradicted the passages it cites and no case in whichTABLE X
FAILURE CAUSES FOUND IN THE MANUAL REVIEW OF200FAILING
CELLS,GROUPED BY WHERE THE CAUSE LIES. THE REVIEW SHOWS
WHICH CAUSES OCCUR,NOT HOW OFTEN.
Group Cause Example
Retrieval query–need
mismatchentity query returns profiles without the medal
table
scarce evidence predecessor screen areas, GPU named without its
designer
truncated passage flattened comparison table cut before the model
name
Source temporal lag a former mayor or delegation, earlier census
content scope mismatch metropolitan instead of city-proper population,
state instead of national GDP
erroneous source rumoured pre-launch battery capacity, copied by
later pages
Extraction derivation or nor-
malisation errorlong-term GDP trend applied to one year, “in
excess of 3 million” written as>3
Matching wrong-entity
evidenceall pages concern the Mayor of Greater Manchester
(correctly rejected)
Object reference definition several founding years, three capitals of South
Africa
Design budget constraint sub-facts retrieved in separate P3 turns
the model’s own belief overrode correct evidence. Table IX
follows four such cells through the pipelines.
Synthesis.Read together, the error analysis may explain the
comparison. Since almost no evidence is lost before extraction
and the manual review found few extraction errors, a pipeline’s
accuracy seems to be set mainly by how often its searches
reach a page that states the value or the facts it is derived
from. This would explain why the pipelines differ in output
density but hardly in precision, why P3’s gains concentrate
on hard attributes, whose evidence a template query rarely
reaches, and why tail entities differ mainly in the agreement
of their sources. It may also explain the limits of agency.
More searches can repair a query that misses the need, but
they cannot make outdated, differently scoped or erroneous
pages agree, so P1 and P3 commit about the same number
of wrong values. Retrieval quality and precise definitions of
each attribute’s scope and time thus seem to be the most direct
levers, before more autonomy.
VI. RELATEDWORK
Systems that fill table cells differ mainly in two respects,
namely where their values come from and how they control
retrieval. Values may come from structured stores such as web
tables and knowledge bases, from data lakes built to contain
the answer, from the model’s parametric knowledge, or from
the live web. Retrieval may be a static process or an agentic
loop that decides when and what to search next [8], [9]. Our
pipelines retrieve from the live web excluding the reference
sources, cover both static and adaptive control, and resolve
conflicting values by explicit fusion rather than inside the
generator, where LLMs tend to over-trust less credible sources
[20]. Table XI places the reported results of related systems
next to ours. Since their tasks and data differ, these results are
not directly comparable, and the comparison aims to place our
results in context rather than to rank them.

TABLE XI
REPORTED RESULTS OF RELATED SYSTEMS AND OF THIS PAPER
(UNFILLED-TABLE SETTING UNLESS STATED). THE TASKS AND DATA
DIFFER,SO THE RESULTS ARE NOT DIRECTLY COMPARABLE. CA:CELL
ACCURACY, PREC.:PRECISION OF FILLED CELLS, OD:OUTPUT DENSITY,
FCR:FULLY-CORRECT RATE.
System Source Reported result Closest here
Without retrieval
WikiTabGen [6] parametric
knowledgebest F1 30.9% with or-
acle keys–
Static workflows
RATA [15] data-lake tables,
trained readercell filling as ranking:
MRR 33.6–34.3–
Shi et al. [16] data lake, top-5
snippetsacc. 0.902–0.979 Partially filled-
table CA: P3
91.0%, P1 84.6%
LakeFill [17] data lake,
reranked tuplesexact match 0.907–
0.978as above
PRPMI [29] data lake or web,
top documentone categorical value:
acc. 86.9–100%easy attributes:
P3 98.4%, P1
96.9%
Lyu et al. [30] web search, ma-
jority voteone categorical column:
acc. 0.746–0.815as above
Agentic workflows
WideSearch [18] live web, agents table success≤5.1% FCR: P3 56.0%
DeepWideSearch
[23]live web, agents success 2.39% hard attributes:
P3 73.6%
Table-as-Search
[31]live web, planner
and sub-agentssuccess 3.5%, item F1
60.5%FCR and CA as
here
WebSwarm [32] live web, sub-
agentssuccess 7.0%, item F1
74.4%CA: P3 89.9%
TRACE [33] catalogue, then
webacc. 98.2% at 74.7%
coverageP3: Prec. 95.7%
at OD 92.1%
This paper live web, refer-
ence excludedCA 85.1 / 70.4 / 89.9%
(P1 / P2 / P3)
Table augmentation from structured sources.Before
LLMs, table completion methods searched corpora of struc-
tured data. InfoGather matches an incomplete table against
a web table corpus and takes the missing values from the
matching tables, targeting values that are themselves entities
[2]. InfoGather+ extends this to numerical and time-varying
attributes by annotating columns with their unit, scale and
year [19]. CellAutoComplete suggests values for an empty
cell from Wikipedia tables and a knowledge base, keeps the
evidence behind each value and may leave a cell empty [14].
These systems established what reconciling values requires,
but they can fill a cell only if a matching table or record
exists. Unstructured web pages and conflicting sources were
accordingly named as open challenges at the time [1], which
LLMs have since made practical to address.
Retrieval-augmented imputation.RATA retrieves related
tables from a corpus and reads them with a trained transformer,
treating cell filling as ranking [15]. The framework of Shi et
al. [16] and LakeFill [17] retrieve tuples or snippets from data
lakes and let an LLM fill the missing value, with reranking
in LakeFill. All three retrieve in a single, static pass from a
corpus that is built to contain the answer, and the data-lake
systems report high accuracies. Since imputation fills a partial
table, our partially filled-table setting is the closest counterpart.
P3 reaches 91.0% there, at the lower end of their range, and
98.9% on the athlete dataset, at its upper end. Our task seemsharder in three respects. The pipelines search the web without
the reference sources, a quarter of the cells belong to hard,
mostly multi-hop attributes, and identifiers and static numbers
are compared exactly. The two static systems we identified
that query a web search engine fill one categorical attribute per
tuple. PRPMI chooses among values seen in training, using the
top web document [29], and Lyu et al. let an LLM answer from
each top search result and take a majority vote, without entity
matching or normalisation [30]. P1 resembles the latter but
adds entity matching and typed fusion. On our easy attributes,
likewise single facts, P1 and P3 reach 96.9% and 98.4%, which
suggests that per-cell search with entity matching and rule-
based fusion carries over well to single-fact attributes.
Agentic table filling.Deep research agents browse the live
web over long trajectories [10]. WideSearch asks agents to
find the entities that satisfy a query and to fill their attributes
from the web, with ground truth restricted to facts that are
stable over time [18], and DeepWideSearch adds multi-hop
reasoning per entity [23]. Table-as-Search keeps the table in an
external database, where empty cells serve as a search plan for
sub-agents [31], and WebSwarm lets a root agent recursively
delegate sub-tasks to search agents [32]. Commercial services
that fill user-defined columns from the web, such as those
of Exa, neither disclose which methods they use nor publish
comparable evaluation results. In contrast to these systems,
P3 uses a deterministic controller with a fixed budget, and the
model only writes targeted queries. The agentic systems report
low table-level success rates (2.39–7.0%) but considerably
higher item-level scores. Our task differs in that the entity
list is given, so the fully-correct rate is a row-level rather than
a table-level measure, cells are scored by rules rather than by
an LLM judge, and the ground truth includes time-sensitive
facts. P3’s fully-correct rate of 56.0% and cell accuracy of
89.9% therefore suggest only that a bounded workflow reaches
a reliability on our task that open-ended agents do not yet
reach on the harder wide-search task. The structure of the
failures carries over more directly. WideSearch and Deep-
WideSearch trace theirs to planning, such as incomplete query
decomposition, to evidence, such as wrong-target evidence and
fallback on parametric knowledge, and to execution, such as
failed tool calls and context overflow. P3 was designed against
these modes, and the results are consistent with the design.
Its queries decompose hard attributes, namesakes produced
almost no wrong-entity values, no reviewed value overrode
its evidence, and the context of every call stayed bounded.
The remaining failures are evidence failures of another kind,
such as pages that do not state the fact, truncated passages and
sub-facts spread over separate turns.
Catalogue enrichment.TRACE seems closest to our work.
Its agents fill missing attributes of known products, use a
page only after checking that it describes the target product,
annotate values with their provenance, abstain when evidence
conflicts, and let a judge agent check each value [33]. Unlike
TRACE, our pipelines resolve conflicting candidates by fusion
instead of abstaining, and they draw only on the web rather
than on catalogue data first. Compared with TRACE, P3’s val-

ues are slightly less precise (95.7% against 98.2%) at a higher
output density (92.1% against 74.7% coverage). Restricting
P3 to the cells that met its sufficiency criterion changes this
only slightly, to 96.0% precision at 87.3% coverage, since the
criterion decides when to stop searching rather than verifying
values.
Discussion.Overall, the comparison seems to support the
premise that the live web can serve as an alternative to a
structured store as the source of table values in the studied
domains, at costs of under two US cents per filled cell for the
best pipeline, provided that values are extracted from evidence
and reconciled by fusion. The best pipeline’s accuracy lies
within the range reported for data-lake imputation, although
its evidence has to be found on the open web. Compared
with autonomous agents, the bounded design seems to avoid
most of the planning and execution failures they report, while
evidence failures remain. This places the bottleneck where the
agentic RAG literature expects it, since retrieval quality limits
all systems and agentic reasoning helps by improving retrieval
rather than by compensating for it [8].
VII. CONCLUSION
This paper investigated how the organisation of retrieval af-
fects the accuracy, coverage and cost of table completion using
data from the live web. Within Web-to-Table, an evaluation
framework in which pipelines share entity matching, evidence-
only extraction and deterministic fusion, every filled value
stays connected to its evidence. On W2T-Bench, a benchmark
of 1,200 cells with graded difficulty and entity coverage, all
three pipelines generated correct values for 95–96% of the
cells they filled, and almost all cells without a true value stayed
empty. The pipelines thus differed mainly in how many cells
they filled.
RQ1: Pipeline comparison.Among the static workflows,
the unit of retrieval mainly decides coverage. The value-
wise pipeline outperformed the record-wise pipeline in every
dataset and round (85.1% against 70.4% cell accuracy), almost
entirely through empty cells: the record-wise pipeline left
26.8% of the answerable cells empty against 10.3%. Per-
cell retrieval, however, cost about five times as much. The
adaptive RAG pipeline was the most accurate in every dataset,
input type and round, with 89.9% cell accuracy and 56%
of the rows complete without an error, against 36% for the
value-wise pipeline. It turned 66 of the 121 cells that the
value-wise pipeline left empty into correct values without
filling any of them wrongly, with 41% fewer searches and
approximately 26% lower cost, at about 1.6 US cents per filled
cell. Additional searches did not, however, make filled values
more reliable, and the sufficiency rule could accept an outdated
consensus on changing facts.
RQ2: Attribute difficulty and web coverage.The differ-
ences between the pipelines grew with attribute difficulty. On
easy attributes, the value-wise and adaptive RAG pipelines
were almost equally accurate (97.2% and 98.5%), whereas
on hard attributes the record-wise pipeline reached 25.5%,
the value-wise pipeline 60.1% and the adaptive RAG pipeline75.0%. The adaptive RAG pipeline’s advantage lay above all
on bridge comparisons, where its generated queries name each
sub-fact. Entity web coverage mattered less. From head to tail
entities, accuracy fell by 2–3 points for the static pipelines and
by 9.0 points for the adaptive RAG pipeline (93.1% to 84.1%),
whose lead over the value-wise pipeline shrank from 7.4 to
1.4 points. Tail entities were still found, but their candidate
values differed more often (25.6% against 19.4% of the cells
with at least two candidates), so a single weak page carried
more weight in fusion. In our experiments, additional targeted
searches helped most for attributes that combine facts about
two entities, and less where the evidence about an entity was
scarce or conflicting.
Partially filled tables.On the same cells in both settings,
known values of a partially filled table helped modestly, by
2.0 points for the record-wise and 1.0 point for the adaptive
RAG pipeline, and mainly for rare entities, where the adaptive
RAG pipeline gained 5.9 points. Disambiguation was rarely
the problem, as namesakes and regional variants produced
almost no wrong-entity values even from entity names alone,
and a known value could also narrow a query beyond what an
attribute needs.
Overall, how retrieval is organised seems to decide how
much of a table can be filled, whereas many of the remaining
wrong values seem to stem from the evidence, in outdated,
differently scoped or erroneous pages. This suggests investing
in retrieval quality and in precise definitions of each attribute’s
scope and time before granting more autonomy. The study is
limited to three well-documented domains, one search API
and one LLM, and the influence of the model’s parametric
knowledge was not studied systematically. Future work could
generate queries for all cells, extract across agentic turns, learn
source reliability across tables and extend the bounded adap-
tation design one decision at a time towards full autonomy.
Since values come from retrieved evidence only, the approach
may also carry over to internal document collections that no
LLM has seen.
REFERENCES
[1] S. Zhang and K. Balog, “Web table extraction, retrieval, and augmen-
tation: A survey,” ACM Trans. Intell. Syst. Technol., vol. 11, no. 2, pp.
1–35, 2020.
[2] M. Yakout, K. Ganjam, K. Chakrabarti, and S. Chaudhuri, “InfoGather:
Entity augmentation and attribute discovery by holistic matching with
web tables,” in Proc. ACM SIGMOD Int. Conf. Manage. Data, 2012,
pp. 97–108.
[3] A. Mallen et al., “When not to trust language models: Investigating
effectiveness of parametric and non-parametric memories,” in Proc. 61st
Annu. Meeting Assoc. Comput. Linguistics (ACL), 2023, pp. 9802–
9822.
[4] J. Wei et al., “Measuring short-form factuality in large language models,”
arXiv:2411.04368, 2024.
[5] Y . Gao et al., “Retrieval-augmented generation for large language
models: A survey,” arXiv:2312.10997, 2023.
[6] Y . Berkovitch, O. Glickman, A. Somech, and T. Wolfson, “Generating
tables from the parametric knowledge of language models,” in Proc.
4th Int. Workshop Knowledge-Augmented Methods for NLP, 2025, pp.
50–65.
[7] P. Lewis et al., “Retrieval-augmented generation for knowledge-intensive
NLP tasks,” in Advances in Neural Information Processing Systems, vol.
33, 2020, pp. 9459–9474.

[8] A. Singh, A. Ehtesham, S. Kumar, T. T. Khoei, and A. V . Vasilakos,
“Agentic retrieval-augmented generation: A survey on agentic RAG,”
arXiv:2501.09136, 2025.
[9] Y . Li et al., “Towards agentic RAG with deep reasoning: A survey of
RAG-reasoning systems in LLMs,” arXiv:2507.09477, 2025.
[10] Y . Huang et al., “Deep research agents: A systematic examination and
roadmap,” arXiv:2506.18096, 2025.
[11] J. Bleiholder and F. Naumann, “Data fusion,” ACM Comput. Surv., vol.
41, no. 1, pp. 1–41, 2009.
[12] A. Steiner and C. Bizer, “Automatic end-to-end data integration using
large language models,” in Proc. IEEE 42nd Int. Conf. Data Eng.
Workshops (ICDEW), 2026, pp. 142–150.
[13] A. Dmonte, R. R. Oruche, M. Zampieri, P. Calyam, and I. Augenstein,
“Claim verification in the age of large language models: A survey,” in
Proc. 64th Annu. Meeting Assoc. Comput. Linguistics (ACL), 2026, pp.
15–29.
[14] S. Zhang and K. Balog, “Auto-completion for data cells in relational
tables,” in Proc. 28th ACM Int. Conf. Inf. Knowl. Manage. (CIKM),
2019, pp. 761–770.
[15] M. Glass, X. Wu, A. R. Naik, G. Rossiello, and A. Gliozzo, “Retrieval-
based transformer for table augmentation,” in Findings Assoc. Comput.
Linguistics: ACL 2023, 2023, pp. 5635–5648.
[16] X. Shi, J. Wang, G. J. Chung, D. Julian, and L. Qiao, “Data imputation
based on retrieval-augmented generation,” Applied Sciences, vol. 15, no.
13, p. 7371, 2025.
[17] C. Yang et al., “Data imputation with limited data redundancy using
data lakes,” Proc. VLDB Endow., vol. 18, no. 10, pp. 3354–3367, 2025.
[18] R. Wong et al., “WideSearch: Benchmarking agentic broad info-
seeking,” in Proc. Int. Conf. Learn. Represent. (ICLR), 2026.
[19] M. Zhang and K. Chakrabarti, “InfoGather+: Semantic matching and
annotation of numeric and time-varying attributes in web tables,” in
Proc. ACM SIGMOD Int. Conf. Manage. Data, 2013, pp. 145–156.
[20] Z. Ge, Y . Wu, D. W. K. Chin, R. K.-W. Lee, and R. Cao, “Resolving
conflicting evidence in automated fact-checking: A study on retrieval-
augmented LLMs,” arXiv:2505.17762, 2025.
[21] Z. Shao et al., “Enhancing retrieval-augmented large language models
with iterative retrieval-generation synergy,” in Findings Assoc. Comput.
Linguistics: EMNLP 2023, 2023, pp. 9248–9274.
[22] R. Peeters, A. Steiner, L. Schwarz, J. Y . Caspary, and C. Bizer, “WebMall
– A multi-shop benchmark for evaluating web agents,” in Proc. 49th Int.
ACM SIGIR Conf. Res. Develop. Inf. Retrieval, 2026, pp. 3342–3348.
[23] T. Lan et al., “DeepWideSearch: Benchmarking depth and width in
agentic information seeking,” arXiv:2510.20168, 2025.
[24] Z. Yang et al., “HotpotQA: A dataset for diverse, explainable multi-hop
question answering,” in Proc. Conf. Empirical Methods Natural Lang.
Process. (EMNLP), 2018, pp. 2369–2380.
[25] X. Ho, A.-K. Duong Nguyen, S. Sugawara, and A. Aizawa, “Construct-
ing a multi-hop QA dataset for comprehensive evaluation of reasoning
steps,” in Proc. 28th Int. Conf. Comput. Linguistics (COLING), 2020,
pp. 6609–6625.
[26] J. Chen, H. Lin, X. Han, and L. Sun, “Benchmarking large language
models in retrieval-augmented generation,” in Proc. AAAI Conf. Artif.
Intell., vol. 38, 2024, pp. 17754–17762.
[27] A. Steiner, R. Peeters, and C. Bizer, “MaDI-Bench: An end-to-end data
integration benchmark,” arXiv:2606.30371, 2026.
[28] D. Ritze, O. Lehmberg, Y . Oulabi, and C. Bizer, “Profiling the potential
of web tables for augmenting cross-domain knowledge bases,” in Proc.
25th Int. Conf. World Wide Web (WWW), 2016, pp. 251–261.
[29] X. Huang and S. Hao, “Missing value imputation via pre-trained
language models with trainable prompt and retrieval augmentation,” in
Proc. VLDB Workshops, 2024.
[30] X. Lyu et al., “Improving retrieval-augmented large language models
via data importance learning,” arXiv:2307.03027, 2023.
[31] T. Lan et al., “Table-as-Search: Formulate long-horizon agentic infor-
mation seeking as table completion,” arXiv:2602.06724, 2026.
[32] X. Song et al., “WebSwarm: Recursive multi-agent orchestration for
deep-and-wide web search,” arXiv:2607.08662, 2026.
[33] R. Kumar et al., “TRACE: Agentic catalog enrichment with multi-source
evidence grounding,” arXiv:2608.20844, 2026.