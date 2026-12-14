# Biolab at TREC 2026 RAG Track: Evidence Preparation and Generator Choice After Retrieval

**Authors**: Yun Wang

**Published**: 2026-12-08 11:38:50

**PDF URL**: [https://arxiv.org/pdf/2612.12984v1](https://arxiv.org/pdf/2612.12984v1)

## Abstract
TREC RAG 2026 asks for long-form answers to persona-rich narratives over whole web documents. Many pipelines prepare the retrieved evidence before generation, for example by extracting claims, but whether such preparation can make up for a weaker generator is not known. Here, with retrieval and reranking fixed, we cross two generators, GPT-5.6 Terra and Gemma 4 31B, with two inputs, the reranked documents and claims extracted from them, and compare the answers pairwise with an LLM judge. With either generator the answer written from claims is preferred, by a similar margin, but claims do not make up for the weaker generator: GPT-5.6 Terra on documents beats Gemma 4 31B on claims on 116 of 119 narratives. We also find that no judge we tested is the most order-consistent on both of two close comparisons. Our submitted run, GPT-5.6 Terra writing from claims, has the highest nugget coverage of any evaluated run on the 25 narratives with nuggets written by NIST assessors. Our code will be available at https://github.com/fulaibaowang/trec-rag.

## Full Text


<!-- PDF content starts -->

Biolab at TREC 2026 RAG Track: Evidence Preparation and
Generator Choice After Retrieval
Yun Wang∗
University of Ljubljana, Faculty of Computer and Information Science
Ljubljana, Slovenia
yun.wang@fri.uni-lj.si
Abstract
TREC RAG 2026 asks for long-form answers to persona-rich nar-
ratives over whole web documents. Many pipelines prepare the
retrieved evidence before generation, for example by extracting
claims, but whether such preparation can make up for a weaker
generator is not known. Here, with retrieval and reranking fixed,
we cross two generators, GPT-5.6 Terra and Gemma 4 31B, with
two inputs, the reranked documents and claims extracted from
them, and compare the answers pairwise with an LLM judge. With
either generator the answer written from claims is preferred, by a
similar margin, but claims do not make up for the weaker gener-
ator: GPT-5.6 Terra on documents beats Gemma 4 31B on claims
on 116 of 119 narratives. We also find that no judge we tested is
the most order-consistent on both of two close comparisons. Our
submitted run, GPT-5.6 Terra writing from claims, has the highest
nugget coverage of any evaluated run on the 25 narratives with
nuggets written by NIST assessors. Our code will be available at
https://github.com/fulaibaowang/trec-rag.
1 Introduction
Retrieval-augmented generation (RAG) grounds a language model’s
answer in retrieved evidence [ 9]. In long-form synthesis [ 15], the
generator reads many documents and writes an answer of several
paragraphs, so the steps between retrieval and generation also
shape the answer. Many generation pipelines add such steps. GIN-
GER [ 8], for example, extracts claims from the retrieved text, groups
them into facets, ranks and summarises the facets, and only then
writes the answer, in order to maximise the coverage of the facts
a request needs. It scores well on nuggets, but its analysis swaps
each component for an alternative, so it does not show which step
contributes most, or whether the answers improve overall.
Evaluating such answers is itself difficult. Nugget scoring and
citation support ask whether an answer contains the facts a request
needs and whether its citations hold [ 13,16]. An answer can satisfy
both and still serve its reader poorly, for example when it lists facts
without weighing them, or gives a briefing where a piece of writ-
ing was requested. A preference judgment takes the answer as a
whole [ 3,21]; on search-augmented answers, nugget scores corre-
late with human preference in arena battles [ 14]. TREC RAG 2026
uses all three: arena battles, nugget scoring and citation support.
It is less clear what makes one answer preferred over another.
A system can be improved at its generator or at the pipeline that
prepares the generator’s input. TREC RAG 2026 retrieves whole web
documents from ClimbMix-400b, and much of what the generator
reads therefore does not bear on the request. Claim extraction,
a common pipeline step, aims to keep only what bears on the
∗ORCID: 0000-0002-2441-4182request, so the generator reads less noise and more evidence fits its
context [ 2,8,20]. However, a claim cut from its document can lose
qualifiers and the links between facts. The input can also partly
compensate for generator size: a larger retrieval corpus can match
some of the gain from a larger generator [ 11]. We ask whether
preparing the evidence can make up for a weaker generator. To
answer it, we hold retrieval and reranking fixed and vary only
the stages after them, so that two answers differ only in what
the generator reads or in the generator itself, and never in which
documents were found.
We cross two generators, the frontier model GPT-5.6 Terra and
Gemma 4 31B, a strong open-weight model a step below it, with
two inputs, the reranked documents and claims extracted from
them, and compare the answers pairwise with an LLM judge. In
these comparisons, changing the generator shifts preference far
more than changing the input. Claims help both generators by
about the same margin, but they do not make up for the weaker
one. Grouping the claims into facets makes no clear difference. A
prompt that asks for a briefing helps far more on narratives that
ask for advice than on those that ask for a piece of writing. Our
submission S1 combines the frontier generator, claims and that
prompt.
2 Task
Corpus.ClimbMix-400b [ 5], a web corpus built for language-
model pretraining. The retrieval unit is a whole document: the top
100 documents we retrieve for each narrative (11,900 in all) run
from 400 to 487,000 characters (median 3,900). The organizers host
a BM25 index, behind a Pyserini [10] REST API.
Narratives.The 119 test narratives (median 85 words) serve both
tasks and come from two sources. 82 are TREC narratives, writ-
ten from a persona and asking what to prioritise or how to weigh
options. The other 37 are prompts taken word for word from Re-
searchRubrics [15], which ask for a specific piece of writing.
Tasks.In RAG, a system returns a cited answer of at most 1,024
words; it is scored by arena battles, nugget rubric scoring and
citation support; Appendix A gives our battle and nugget scores.
In R, it returns the documents it predicts are relevant, at a depth
chosen per narrative, scored by set precision, set recall and nugget
gain. The organizers’ baseline RAG run, which we compare against,
reranks the BM25 top 1,000 with Qwen3-Reranker-8B and then
FIRST [ 6] with Qwen3-8B, and GPT-5.6 Sol writes the answer from
the top 100 with the baseline prompt the organizers publish with
this run, written for their Ragnarök-style generator [ 12] (https:
//github.com/TREC-RAG/trec-rag-data, commitbe206c5).
arXiv:2612.12984v1  [cs.IR]  8 Dec 2026

Yun Wang
Figure 1: System design. BM25 runs on the original narrative and on two rewrites of it. The cross-encoder box stands for two
stages, the top 5,000 and then the top 1,000; post-rerank fusion combines its ranking with the retrieved one. Dashed boxes are
steps not every system has: generation can read the reranked documents directly, and compaction is applied only in S1.
3 Systems
Below we describe the shared pipeline, the settings varied in our
experiments, and the submitted runs.
3.1 Shared pipeline
Figure 1 shows the system design. Retrieval and reranking are the
same in all our systems. The systems differ in what happens to the
reranked documents next, in claim extraction and generation, and
these two stages are what our experiments vary. Appendix B lists
the language models of these stages with their decoding settings.
Retrieval and reranking (fixed).These stages follow our earlier
pipelines for biomedical literature retrieval [ 18,19], with BM25
as the only first stage. Gemma 4 31B rewrites the narrative twice,
as a query decomposition and as a HyDE-style [ 7] lexical expan-
sion [ 17]; BM25 retrieves for the narrative and for both rewrites
from the hosted Pyserini API, and the three rankings are fused with
RRF [ 4]. Two cross-encoders rerank: BAAI/bge-reranker-v2-m3 the
top 5,000, then BAAI/bge-reranker-v2-gemma its top 1,000. The
smaller model screens the pool so that the larger, slower one scores
only 1,000 documents. Post-rerank fusion combines the reranker
ranking with the retrieved ranking by weighted RRF at BM25 weight
0.2, the setting of our earlier pipeline [ 18], checked on the 2025
TREC RAG test set and not tuned further. The top 100 documents
go on to the next stage.
Claim extraction and generation (varied).An LLM extracts claims
from each of the 100 documents, and a generator writes the answer,
from the claims or directly from the documents.
Submission steps.Compaction and citation attribution are needed
to meet the task’s length cap and citation requirement. We do not
study them in this note.3.2 Variants
Table 1 lists the settings we vary. Each is compared head to head,
with everything else held fixed, and they fall into two groups.
Main study.The main study crosses two settings of the genera-
tion stage.
Input.The generator reads either the reranked documents, the
first 1,000 words of each of the top 100, up to 72,000 in all, or claims
extracted from them. A claim is one short, self-contained sentence
stating a single fact from the document that bears on the narrative
(Appendix C gives the prompt). Gemma 4 31B extracts the claims
from up to the first 16,000 characters of each document ( ≈2,500
words), keeping also the claims of a first 4,000-character pass that
the longer one misses (Section 6.1). The claims are shorter than the
documents input but are drawn from more of each long document.
The documents input leaves 27% of the documents incomplete and
carries 52% of the retrieved text, whereas claim extraction leaves
10% incomplete and reads 71%. Documents under 1,000 words are
read whole by both.
Generator.GPT-5.6 Terra, a frontier model, or Gemma 4 31B, a
strong open-weight model a step below it.
All four combinations use the organizers’ baseline prompt (Sec-
tion 2), adapted only so that it asks for a single prose answer and
fits documents and claims alike.
Technical choices.Four further settings concern only the submit-
ted systems. Our prompt replaces the baseline prompt in S1. The
extractor model and the characters read per document decide which
claims S1 and S2 generate from, and S2 generates from facets of its
claims. Compaction and citation attribution are not compared.
3.3 Submitted runs
S1, S2, R1 and R2 are the official runs dictywrite-1 ,dictywrite-2 ,
dictywrite-r1 anddictywrite-r2 . Appendix B gives the model
behind each step below.

Biolab at TREC 2026 RAG Track: Evidence Preparation and Generator Choice After Retrieval
Table 1: Settings compared in our experiments. The main study crosses the two generation settings; each technical choice
behind S1 is settled by one comparison, with everything else fixed. Each setting is named by the stage in Figure 1 it belongs to.
Retrieval and reranking are fixed.
Stage Setting Compared Used in S1 Results
Main study
Generation input claims / reranked documents claims §5.1
model Gemma 4 31B / GPT-5.6 Terra GPT-5.6 Terra §5.1
Technical choices
Generation prompt baseline / ours ours §5.2
Claim extraction model Llama 3.3 70B / Gemma 4 31B Gemma 4 31B §6.1
characters read per
document4,000 / 4,000 merged with 16,000 merged §6.1
Facets†organisation claims / facets claims §6.2
†S2 only, between claim extraction and generation; not drawn in Figure 1.
3.3.1 S1.GPT-5.6 Terra generating from the Gemma 4 31B claims
of Section 3.2, with our prompt. Answers over 1,024 words are
compacted below the cap by a second LLM call. Each sentence
cites up to three of the source documents of the claims it uses; the
citations are then verified, and unsupported ones dropped.
3.3.2 S2.S2 departs from the shared design in more than the set-
tings of Table 1. Gemma 4 31B generates from claims extracted by
Llama 3.3 70B from the first 4,000 characters of each document.
Between claim extraction and generation, S2 adds a facet step fol-
lowing GINGER [ 8]: claims are clustered by similarity, each cluster
of two or more claims is summarised into one facet, and single
claims pass through unchanged. Llama 3.3 70B writes the sum-
maries. The answer is written from the facets and then rewritten
into self-contained sentences of one claim each; answers still over
the cap are trimmed at the tail. Citations go from each sentence’s
facet to its member claims and their source documents, and are
then verified.
3.3.3 R runs.Each R run is the reranked top 100 (Fig. 1) minus the
documents claim extraction found nothing in: R1 uses the Gemma 4
31B claims (94 documents per narrative on average, 20 to 100), R2
the Llama 3.3 70B claims (96, 65 to 100).
4 Evaluation Methods
We compare systems pairwise, as the track’s arena does, with an
LLM judge in place of the human assessors.
4.1 Arena protocol
The judge reads a narrative and two answers, with RAGDoll’s judge
prompt [ 1], and says which answer is better or that they tie. A judge
tends to favour one position [ 21], so every narrative is judged in
both orders, 238 battles per comparison. A narrative is a win (W)
or a loss (L) only when both orders agree, and a tie (T) otherwise;
where each order on its own favours a different system, we call
the comparison order-sensitive. A comparison’s battle score is the
share of its battles the first-named system wins, a tie counting
half: 0.5 is no preference, 1 a win in every battle. Intervals are 95%
narrative-bootstrap.4.2 Judge
Our system comparisons are judged by Gemma 4 31B. We compared
seven open-weight judges on three pairs of systems, with every
narrative judged in both orders (Table 2). In the easy pair one system
is clearly better, and every judge names it in both orders on almost
every narrative. In the two hard pairs the systems are close. On
the first, Gemma 4 31B, Kimi K2.6, GLM-5.2 and Qwen3.6 27B keep
the same winner on more than half of the narratives, the other
three on fewer, mostly by picking whichever answer is shown first.
We ran only these four on the second hard pair, where they differ
more: Kimi K2.6 keeps the same winner almost always, whereas
Gemma 4 31B and Qwen3.6 27B often pick whichever answer is
shown second. None of the four is the most consistent on both hard
pairs. Kimi K2.6 and GLM-5.2 come from model families outside all
of our generators; we keep Gemma 4 31B, with which our systems
were developed.
Repeatability.A judgment on a hard pair is not fully repeatable:
judged again in the same order, the four judges repeat 73–85% of
their judgments (Table 3). Order consistency varies as well: over
four passes on this pair, Gemma 4 31B names the same winner in
both orders on 72.6–81.2% of narratives, so differences of a few
points between judges are within the variation of a single judge.
Self-preference.Gemma 4 31B also generates some of our sys-
tems and extracts the claims, so it could favour its own output. On
the second hard pair it does: where it names the same winner in
both orders, it picks its own answer about half the time, Kimi K2.6
and GLM-5.2 almost never. In this note, self-preference is unlikely
to matter. Gemma 4 31B’s own answers lose almost every battle
against GPT-5.6 Terra and the organizers’ baseline, so a bias towards
them could only make those losses smaller. Where Gemma 4 31B’s
answers are compared with each other, from claims against from
documents, Qwen3.6 27B, from another model family, prefers the
answers from claims nearly as often as Gemma 4 31B does (battle
score 0.65 against 0.71).
Judge prompt version.The easy and the first hard pair were
judged with RAGDoll’s judge prompt at commit 78f7958 ; our re-
sults use the current judge prompt ( 1f06719 ), which adds criteria
for the requested format and for directness and a stricter tie rule.

Yun Wang
Table 2: Judges on three pairs of systems. Share of narratives
(%) by outcome when each is judged twice with the answers
swapped. Easy pair: Gemma 4 31B with the baseline prompt
against the organizers’ baseline (117 narratives). First hard
pair: two GPT-5.6 Terra systems that differ only in the gener-
ation prompt (118). Second hard pair: GPT-5.6 Terra against
Gemma 4 31B with answers of similar length, on TREC RAG
2025 narratives (154 narrative–input pairs). RAGDoll judge
prompt at commit 78f7958 , for the second hard pair 1f06719 .
Tie: the judge calls a tie in at least one order.
same first shown second shown
Judge winner wins twice wins twice tie
Easy pair
Gemma 4 31B 99.1 0.9 0.0 0.0
GLM-5.2 99.1 0.9 0.0 0.0
Kimi K2.6 100.0 0.0 0.0 0.0
Qwen3.6 27B 98.3 0.0 0.9 0.9
Qwen3-235B 100.0 0.0 0.0 0.0
Qwen3-235B, thinking 99.1 0.9 0.0 0.0
DeepSeek-R1 99.1 0.9 0.0 0.0
First hard pair
Gemma 4 31B 72.9 5.9 20.3 0.8
GLM-5.2 75.4 5.1 9.3 10.2
Kimi K2.6 63.6 4.2 22.0 10.2
Qwen3.6 27B 56.8 0.0 19.5 23.7
Qwen3-235B 46.6 39.0 2.5 11.9
Qwen3-235B, thinking 44.1 52.5 3.4 0.0
DeepSeek-R1 23.7 71.2 0.0 5.1
Second hard pair
Gemma 4 31B 55.8 1.9 32.5 9.7
Kimi K2.6 90.9 0.6 1.9 6.5
GLM-5.2 64.3 1.9 9.7 24.0
Qwen3.6 27B 37.0 1.3 50.0 11.7
Table 3: First hard pair of Table 2, by battle (%). Re-run: the
same order judged again, same judgment; for Gemma 4 31B,
pooled over all pairs of four passes. Gemma: the judgment
of Gemma 4 31B on the same battle.
Judge re-run Gemma
Gemma 4 31B 84.5 —
GLM-5.2 81.4 76.7
Kimi K2.6 73.7 75.4
Qwen3.6 27B 72.9 68.6
Qwen3-235B — 60.6
Qwen3-235B, thinking — 60.2
DeepSeek-R1 — 51.7
Re-judged with it, every comparison keeps its direction and the
largest battle-score change is 0.04 (S1 against the baseline run), but
more close narratives end in a tie. Gemma 4 31B remains more
order-consistent than Qwen3.6 27B: on claims against documents
it names the same winner in both orders on 63% of narratives,
Qwen3.6 27B on 40%.5 Results on 2026
We first cross the generator with the input, then follow the study to
the submitted system, and finally ask why the answer from claims
is preferred.
5.1 Claims help either generator but do not
replace the stronger one
Figure 2 crosses the two generators with the two inputs, all on
the baseline prompt. Each of the four systems is compared with
the organizers’ baseline, and each pair that differs in one setting is
compared head to head.
0.0 0.5 1.0
battle score of the first-named system (tie = ½), 95% CIAgainst the baseline
Claims vs documents
GPT-5.6 Terra vs Gemma 4 31BGemma 4 31B + documents 0115 4
475 / 680
Gemma 4 31B + claims 2113 4
510 / 680
GPT-5.6 T erra + documents 691535
954 / 680
GPT-5.6 T erra + claims 91721
 1034 / 680
with Gemma 4 31B 611444
510 / 475
with GPT-5.6 T erra 601148
1034 / 954
on documents 119 00
954 / 475
on claims 117 11
1034 / 510WLT
 mean words
Figure 2: Generator ×evidence on the baseline prompt. Battle
score of the first-named system: its share of the 238 battles
(119 narratives in both orders), a tie counting half, with a
95% narrative-bootstrap interval. Claims are extracted by
Gemma 4 31B in every row; the named model generates the
answer. W: the first-named system wins in both orders; L:
it loses in both; T (tie): every other narrative, i.e. the two
orders disagree or the judge calls a tie in either. Mean words:
first-named / second system, as generated, before any length
control.
Claims help with either generator.With the generator held fixed,
the answer written from claims wins far more narratives than it
loses against the answer written from documents, by about the same
battle score for both generators (Figure 2, claims vs documents).
Claims do not make up for the generator.Against the baseline,
both Gemma 4 31B systems lose on almost every narrative and
both GPT-5.6 Terra systems win on most. Head to head, GPT-5.6
Terra beats Gemma 4 31B 119–0–0 with documents and 117–1–1
with claims. The direct test, the weaker generator on claims against
the stronger generator on documents, goes the same way: GPT-5.6
Terra with documents beats Gemma 4 31B with claims 116–0–3
(W–L–T).

Biolab at TREC 2026 RAG Track: Evidence Preparation and Generator Choice After Retrieval
Length.GPT-5.6 Terra’s answers are about twice as long as
Gemma 4 31B’s, so the generator comparison confounds capability
with length. Answers from claims are longer than answers from
documents by about 35 words with Gemma 4 31B (510 against 475)
and 80 with GPT-5.6 Terra (1,034 against 954), so GPT-5.6 Terra’s
answers from claims exceed the 1,024-word cap. Gemma 4 31B’s
pair stays under it, and there claims are preferred 61–14–44.
5.2 From the study to the submitted system
S1 is GPT-5.6 Terra with claims (Figure 2) with our prompt in place
of the baseline prompt, and its answers compacted to the 1,024-
word cap. The design change is the prompt; compaction meets the
cap and is not compared on its own. Table 4 gives two comparisons
with the baseline, on all narratives and by source.
Our prompt (Appendix C) asks for a briefing with a fixed struc-
ture, dense with facts, in a set voice and length. The first row tests
the prompt alone: Gemma 4 31B generates from documents with
each prompt. Our prompt sets a length target (810–840 words)
where the baseline prompt only caps the answer, and the answers
average 620 and 440 words (a separate generation that reads the
whole top 100, as the baseline run does), so the row measures the
prompt as used, including its effect on length. The second row is
S1 as submitted (971 words) against the organizers’ baseline run.
Table 4: Our prompt against the baseline, W–L–T, on all narra-
tives and by source. Our prompt vs baseline prompt: Gemma 4
31B generating from documents with each. S1 vs baseline
run: S1 as submitted against the organizers’ baseline RAG
run.
All TREC ResearchRubrics
Comparison 119 82 37
Our prompt vs baseline prompt 92–10–17 75–2–5 17–8–12
S1 vs baseline run 76–8–35 58–0–24 18–8–11
Both win on most TREC narratives but by a much smaller margin
on the ResearchRubrics narratives, suggesting that a briefing suits
a narrative asking for advice better than one asking for a piece
of writing. Comparisons between two of our own systems differ
far less by source: the answer from claims scores 0.73 against the
answer from documents on the TREC narratives and 0.66 on the
ResearchRubrics narratives, with either generator, a gap within the
uncertainty of 37 narratives.
In the official evaluation, which covers only the 82 TREC narra-
tives, S1 has the higher battle rating of our two runs in both batches,
and on the batch-2 nuggets written by NIST assessors it scores the
highest of any evaluated run (Appendix A).
5.3 Why the answer from claims is preferred
remains open
Noise.The usual case for extraction is that it removes text that
does not bear on the narrative, so the generator reads a focused
context [ 20]. If the weaker generator is less able to ignore irrele-
vant text, it might gain more. We see no such difference; the two
generators’ battle scores for the answer from claims differ by +0.00
[−0.09,+0.10].Self-preference.Gemma 4 31B extracts the claims and judges ev-
ery battle, so the judge could prefer answers that reuse its own
wording. A judge from another model family prefers the answer
from claims nearly as often when Gemma 4 31B generates (Sec-
tion 4.2); the GPT-5.6 Terra pair has only the one judge.
Our comparisons cannot identify the source of the preference.
Besides being shorter and in a different form, the claims are ex-
tracted from up to 16,000 characters of each document, more than
the documents input carries.
6 Technical details
Here we report the arena comparisons behind the technical choices
of Table 1, each with the generator fixed.
6.1 Claim extraction
Extractor.Our first runs extracted claims with Llama 3.3 70B. We
moved to Gemma 4 31B because its claims are stable. Re-run on
the same documents at the same 4,000 characters, Gemma 4 31B
loses 0.4% of a document’s claims; Llama 3.3 70B, re-run on a serve
configured differently from its first run, loses 14%. An extractor
that does not reproduce itself adds noise to every comparison built
on its claims. Gemma 4 31B also finds more claims per narrative,
though it more often finds nothing to extract from a document. The
arena comparisons agree. With GPT-5.6 Terra generating, and both
extractors reading the same characters, the answer from Gemma 4
31B’s claims is preferred 40–10–69 (W–L–T), and with Gemma 4
31B generating, 68–19–32.
Characters read per document.Many ClimbMix-400b documents
are long: reading the first 4,000 characters cuts 46% of the top 100
documents, reading 16,000 only 10%. Reading further should find
evidence that the first pages do not contain. However, a single
16,000-character pass does not reproduce 13% of the claims of the
4,000-character pass, and read side by side, these are distinct facts
that the longer pass does not state. The longer read is therefore
a merge that keeps what the shorter read found: every 16,000-
character claim, plus each 4,000-character claim that none of them
already states, deduplicated across the narrative. We thus compare
less and more extraction, the 4,000-character claims against the
merge, which has 1.32 times as many; a single 16,000-character
pass was not compared. More extraction is preferred, 32–9–78 with
GPT-5.6 Terra generating and 43–26–50 with Gemma 4 31B; both
comparisons are order-sensitive.
6.2 Facets make no clear difference
S2 generates from facets, following GINGER [ 8]. We expected facets
to help for two reasons. GINGER, which generates from facets,
scores well on nuggets, one of the three official measures, and
clustering merges claims that state the same fact, so the generator
reads less repetition. Neither reason implies a better answer overall,
so we tested facets directly. Gemma 4 31B rewrites each cluster of
two or more similar claims as one statement, single claims pass
unchanged, and GPT-5.6 Terra with our prompt generates from
either the claims or their facets (0.74 of the claims’ words), both
built from the same Gemma 4 31B claims. Facets against claims
is 15–13–91 (W–L–T) and order-sensitive, which shows no clear
difference; S1 therefore generates from the claims directly. Because

Yun Wang
the facet writer and the generator differ from those of S2, this
comparison is not an ablation of S2.
7 Limitations
•Judge.Our system comparisons use one LLM judge, checked
by a second model family on one comparison. No judge is
the most order-consistent on both hard pairs. None of the
judges is validated against human judgments.
•Input coverage.The claims are drawn from more of each
document than the documents input carries (71% of the
retrieved text against 52%).
•Length.Answer length varies with the generator and, less,
with the input; neither comparison controls for it.
•Two generators.Too few to show how the benefit of claims
changes with generator strength.
•Grounding.We do not measure whether answers from claims
are better supported by their citations.
•Cost.Claim extraction costs one LLM call per document
and pass, which we do not weigh against its gain.
Acknowledgments
The author thanks Blaž Zupan for helpful discussions and guid-
ance on this work. This publication is co-funded by the European
Union’s Horizon Europe research and innovation program under
the Marie Skłodowska-Curie COFUND Postdoctoral Programme
grant agreement No. 101081355–SMASH, and by the Republic of
Slovenia and the European Union from the European Regional De-
velopment Fund. The author also thanks the FRIDA cluster at the
University of Ljubljana for providing the computational resources
used in this work.
Disclaimer.Co-funded by the European Union. Views and opin-
ions expressed are however those of the author(s) only and do
not necessarily reflect those of the European Union or European
Research Executive Agency. Neither the European Union nor the
granting authority can be held responsible for them.
References
[1] Castorini. 2026. RAGDoll. https://github.com/castorini/RAGDoll.
[2] Tong Chen, Hongwei Wang, Sihao Chen, Wenhao Yu, Kaixin Ma, Xinran Zhao,
Hongming Zhang, and Dong Yu. 2024. Dense X Retrieval: What Retrieval Gran-
ularity Should We Use?. InProceedings of the 2024 Conference on Empirical Meth-
ods in Natural Language Processing. 15159–15177. doi:10.18653/v1/2024.emnlp-
main.845
[3] Wei-Lin Chiang, Lianmin Zheng, Ying Sheng, Anastasios Nikolas Angelopoulos,
Tianle Li, Dacheng Li, Hao Zhang, Banghua Zhu, Michael Jordan, Joseph E.
Gonzalez, and Ion Stoica. 2024. Chatbot Arena: An Open Platform for Evaluating
LLMs by Human Preference. InProceedings of the International Conference on
Machine Learning (ICML).
[4] Gordon V. Cormack, Charles L. A. Clarke, and Stefan Buettcher. 2009. Reciprocal
Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.
InProceedings of the 32nd International ACM SIGIR Conference on Research and
Development in Information Retrieval. 758–759. doi:10.1145/1571941.1572114
[5] Shizhe Diao, Yu Yang, Yonggan Fu, Xin Dong, Dan Su, Markus Kliegl, Zijia Chen,
Peter Belcak, Yoshi Suhara, Hongxu Yin, Mostofa Patwary, Yingyan Lin, Jan Kautz,
and Pavlo Molchanov. 2025. Nemotron-CLIMB: CLustering-based Iterative Data
Mixture Bootstrapping for Language Model Pre-training. InAdvances in Neural
Information Processing Systems, Vol. 38. 29096–29124. doi:10.52202/085713-0865
[6] Revanth Gangi Reddy, JaeHyeok Doo, Yifei Xu, Md Arafat Sultan, Deevya Swain,
Avirup Sil, and Heng Ji. 2024. FIRST: Faster Improved Listwise Reranking with Sin-
gle Token Decoding. InProceedings of the 2024 Conference on Empirical Methods in
Natural Language Processing. 8642–8652. doi:10.18653/v1/2024.emnlp-main.491
[7] Luyu Gao, Xueguang Ma, Jimmy Lin, and Jamie Callan. 2023. Precise Zero-Shot
Dense Retrieval without Relevance Labels. InProceedings of the 61st AnnualMeeting of the Association for Computational Linguistics (Volume 1: Long Papers).
1762–1777. doi:10.18653/v1/2023.acl-long.99
[8] Weronika Łajewska and Krisztian Balog. 2025. GINGER: Grounded Information
Nugget-Based Generation of Responses. InProceedings of the 48th International
ACM SIGIR Conference on Research and Development in Information Retrieval.
2723–2727. doi:10.1145/3726302.3730166
[9]Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir
Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim
Rocktäschel, Sebastian Riedel, and Douwe Kiela. 2020. Retrieval-Augmented
Generation for Knowledge-Intensive NLP Tasks. InAdvances in Neural Informa-
tion Processing Systems. 9459–9474.
[10] Jimmy Lin, Xueguang Ma, Sheng-Chieh Lin, Jheng-Hong Yang, Ronak Pradeep,
and Rodrigo Nogueira. 2021. Pyserini: A Python Toolkit for Reproducible Infor-
mation Retrieval Research with Sparse and Dense Representations. InProceedings
of the 44th International ACM SIGIR Conference on Research and Development in
Information Retrieval. 2356–2362. doi:10.1145/3404835.3463238
[11] Jingjie Ning, Yibo Kong, Yunfan Long, and Jamie Callan. 2026. Less LLM, More
Documents: Searching for Improved RAG. InAdvances in Information Retrieval
(ECIR 2026) (Lecture Notes in Computer Science). Springer, 598–613. doi:10.1007/
978-3-032-21289-4_38
[12] Ronak Pradeep, Nandan Thakur, Sahel Sharifymoghaddam, Eric Zhang, Ryan
Nguyen, Daniel Campos, Nick Craswell, and Jimmy Lin. 2025. Ragnarök: A
Reusable RAG Framework and Baselines for TREC 2024 Retrieval-Augmented
Generation Track. InAdvances in Information Retrieval (ECIR 2025) (Lecture Notes
in Computer Science). Springer, 132–148. doi:10.1007/978-3-031-88708-6_9
[13] Ronak Pradeep, Nandan Thakur, Shivani Upadhyay, Daniel Campos, Nick
Craswell, Ian Soboroff, Hoa Trang Dang, and Jimmy Lin. 2025. The Great Nugget
Recall: Automating Fact Extraction and RAG Evaluation with Large Language
Models. InProceedings of the 48th International ACM SIGIR Conference on Research
and Development in Information Retrieval. 180–190. doi:10.1145/3726302.3730090
[14] Sahel Sharifymoghaddam, Shivani Upadhyay, Nandan Thakur, Ronak Pradeep,
and Jimmy Lin. 2025. Chatbot Arena Meets Nuggets: Towards Explanations and
Diagnostics in the Evaluation of LLM Responses. arXiv:2504.20006 [cs.IR]
[15] Manasi Sharma, Chen Bo Calvin Zhang, Chaithanya Bandi, Clinton Wang, Ankit
Aich, Huy Nghiem, Tahseen Rabbani, Ye Htet, Brian Jang, Sumana Basu, Aish-
warya Balwani, Denis Peskoff, Marcos Ayestaran, Sean M. Hendryx, Brad Ken-
stler, and Bing Liu. 2026. ResearchRubrics: A Benchmark of Prompts and Rubrics
For Evaluating Deep Research Agents. InInternational Conference on Learning
Representations.
[16] Nandan Thakur, Ronak Pradeep, Shivani Upadhyay, Daniel Campos, Nick
Craswell, Ian Soboroff, Hoa Trang Dang, and Jimmy Lin. 2025. Assessing Sup-
port for the TREC 2024 RAG Track: A Large-Scale Comparative Study of LLM
and Human Evaluations. InProceedings of the 48th International ACM SIGIR
Conference on Research and Development in Information Retrieval. 2759–2763.
doi:10.1145/3726302.3730165
[17] Liang Wang, Nan Yang, and Furu Wei. 2023. Query2doc: Query Expansion
with Large Language Models. InProceedings of the 2023 Conference on Empirical
Methods in Natural Language Processing. 9414–9423. doi:10.18653/v1/2023.emnlp-
main.585
[18] Yun Wang. 2026. A Multistage Evidence Retrieval System for BioASQ Task
14b: Hybrid Retrieval, Reranking, and Snippet Selection. InWorking Notes of
the Conference and Labs of the Evaluation Forum (CLEF 2026) (CEUR Workshop
Proceedings, Vol. 4283), Eva Sánchez Salido, Alberto Barrón-Cedeño, Alba Gar-
cía Seco de Herrera, Sean MacAvaney, and Julia Maria Struß (Eds.). CEUR-WS.org,
Jena, Germany, 778–793. https://ceur-ws.org/Vol-4283/paper49.pdf
[19] Yun Wang, Gad Shaulsky, Tomaž Curk, and Blaž Zupan. 2026. Benchmarking
Literature Retrieval for a Model Organism: ADictyosteliumCase Study. InDis-
covery Science (DS 2026) (Lecture Notes in Computer Science, Vol. 17130). Springer,
283–298. doi:10.1007/978-3-032-41086-3_19
[20] Fangyuan Xu, Weijia Shi, and Eunsol Choi. 2024. RECOMP: Improving Retrieval-
Augmented LMs with Context Compression and Selective Augmentation. In
International Conference on Learning Representations.
[21] Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Siyuan Zhuang, Zhanghao Wu,
Yonghao Zhuang, Zi Lin, Zhuohan Li, Dacheng Li, Eric P. Xing, Hao Zhang,
Joseph E. Gonzalez, and Ion Stoica. 2023. Judging LLM-as-a-Judge with MT-
Bench and Chatbot Arena. InAdvances in Neural Information Processing Systems
(Datasets and Benchmarks Track).
A Official results
Below are the organizers’ scores for our submitted runs in the RAG
and R tasks. The released scores cover the 82 TREC narratives only,
not the 37 ResearchRubrics prompts.

Biolab at TREC 2026 RAG Track: Evidence Preparation and Generator Choice After Retrieval
A.1 RAG
NIST assessors judged side-by-side battles on 42 narratives in two
batches, and GPT-6.1 Sol scored each answer on its own against
the assessor’s rubric (batch 1) or nuggets (batch 2), counting only
full support (Table 5). Only each team’s two priority runs were
battled, and Bradley–Terry ratings are comparable only within a
batch. On the nuggets written by NIST assessors (batch 2), S1 scores
the highest of any evaluated run; on the batch-1 rubrics it is within
0.012 of the best on vital items. It is above the median run on every
measure; S2 is below S1 on every measure, by most on the automatic
nuggets.
Table 5: Official RAG scores. Battles: wins–losses–ties of each
run against other runs, Bradley–Terry (BT) rating fitted per
batch. Rubric and nugget scores: share of vital items (V) and
of all items (A) fully supported, as scored by GPT-6.1 Sol.
Human: rubric or nuggets written by NIST assessors; auto:
generated automatically. Median and best are over all evalu-
ated runs.
S1 S2 median best
Batch 1, 17 narratives
Battles W–L–T 88–36–23 84–44–31
BT rating 1170 1130 1049 1258
Human rubric V / A .880 / .894 .846 / .774 .716 / .733 .892 / .912
Batch 2, 25 narratives
Battles W–L–T 157–57–22 130–61–25
BT rating 1189 1135 1025 1262
Human nuggets V / A .729 / .780 .618 / .656 .488 / .556 .729 / .780
Auto nuggets V / A .594 / .531 .217 / .190 .155 / .128 .666 / .584
A.2 Retrieval
R1 and R2 differ only in which documents claim extraction removed
from the reranked top 100. Table 6 compares R1 with 114 runs from
27 teams. The median mixes runs of depth 1 to 5,000, so it is not
a same-depth comparison. At our depth of about 100, precision
follows the number of relevant documents a narrative has (rank
correlation 0.88), and nugget gain needs only one supporting docu-
ment per nugget, so at this depth it is near its ceiling: 13 of the 25
narratives reach 1.00 with NIST’s nuggets.
Table 6: Official retrieval scores. Set precision and recall
against UMBRELA labels (grade ≥2); nugget gain is the
weighted share of nuggets supported by at least one submit-
ted document. R2 has the same gain as R1 on every narrative.
narratives R1 R2 median best
Set precision 82 0.509 0.505 0.350 0.730
Set recall 82 0.223 0.222 0.100 0.548
Gain, NIST nuggets 25 0.924 0.924 0.897 0.984
Gain, auto nuggets 25 0.620 0.620 0.627 0.923B Models
Table 7 lists the language models of claim extraction, generation,
the submission steps and the judge. Retrieval and reranking models
are named in Section 3.1.
Table 7: Language models by role. Open-weight models were
served with Ollama, Kimi K2.6 and GLM-5.2 (FP8 weights)
with vLLM; GPT-5.6 Terra (snapshot 2026-07-09) was called
through OpenRouter, pinned to OpenAI as provider. 𝑇: sam-
pling temperature. Repeat penalty: Ollama’s default, over
the last 64 tokens, applied because the model tag sets none.
Role Model Decoding
Claim extraction Gemma 4 31B thinking,𝑇=0
Llama 3.3 70B𝑇=0
Facets Llama 3.3 70B (S2)𝑇=0
Gemma 4 31B (§6.2) no thinking,𝑇=0
Generation Gemma 4 31B thinking,𝑇=0, repeat penalty 1.1
GPT-5.6 Terra reasoning effort medium
Compaction Cursor Composer 2.5 default
Citation check Qwen3.6 27B (S1) no thinking,𝑇=0
Gemma 4 31B (S2) no thinking,𝑇=0
Judge Gemma 4 31B thinking,𝑇=0
Qwen3.6 27B thinking,𝑇=0
Kimi K2.6 (§4.2) thinking,𝑇=1.0, top-𝑝0.95
GLM-5.2 (§4.2) thinking,𝑇=1.0, top-𝑝0.95
C Prompts
Both prompts are given verbatim; {query} and{passage} are filled
in per call.
C.1 Claim extraction
One call per document, with the narrative as the question and the
first 16,000 or 4,000 characters of the document as the passage.
System message:
You extract atomic factual claims from a passage to answer a
question. A claim is ONE short, self-contained sentence
stating a single fact, definition, cause, effect, number,
recommendation, condition, or caveat. Resolve pronouns and
references so each claim stands alone without the passage.
Use ONLY information present in the passage; do not add
outside knowledge. Keep ONLY claims relevant to the question;
drop navigation text, menus, ads, and boilerplate. If the
passage contains nothing relevant, return an empty list.
User message:
Question: {query}
Passage:
{passage}
Return valid JSON exactly in this format: {"claims": ["claim
one.", "claim two."]}
C.2 Our generation prompt
The user message is this prompt, then the narrative, then the evi-
dence (the claims, or the documents), each with an identifier; the

Yun Wang
identifier in the format example below is only a sample, and answers
cite the identifiers given with the evidence. The system message,
the same for every generation prompt, is:
You are an evidence-grounded assistant.
You MUST answer using ONLY the provided Evidence Contexts.
Use relevant evidence for generating answers.
If the evidence is insufficient or conflicting, say so
clearly.
Return ONLY valid JSON matching the schema. No extra text.
Do not include any keys other than the ones requested.
Our prompt:
You are writing an expert briefing for the specific person
and situation described in the question. Before writing, work
out what they are actually trying to decide or do, and which
decisions, tradeoffs, and constraints matter most to them.
Match the register to what the question asks for. If it asks
for advice or a plan, advise. If it asks for understanding,
explanation, or analysis, explain and analyze — do not turn
the answer into instructions or a tutorial for the reader.
If it asks for an artifact — an outline, a draft, a plan, a
script, exhibit or label text — produce the artifact itself,
not guidance about producing it. Everything below about
evidence, specificity, density, and length applies in every
case.
Structure:
- Open with a short, direct framing: the two or three things
that matter most for this user’s decision, and why.
- Organize the body around the user’s decisions and
priorities, not around the evidence: group related facts
into cohesive paragraphs, order them in the sequence the
user would act on them (or by priority), and connect them
with clear reasoning.
- For each major point, go beyond stating the fact: explain
the mechanism or implication ("why this matters for you"),
then make it concrete and practical — options, criteria,
what to watch for, what to avoid — as priorities and
tradeoffs the reader can act on.
- Support every point with the specific facts, numbers, and
examples from the evidence. Stay dense and specific, but
every statistic must serve a point — never a bare list of
facts.
- Do not add generic advice the evidence does not support;
every factual claim must come from the evidence.
- If the evidence conflicts, weigh both sides and say which
applies to this user’s situation. If part of the question is
not covered by the evidence, say so briefly.
- Close with a brief synthesis: what matters most, in what
order, and why — written as analysis, not as instructions to
the reader.
Voice: write as a senior colleague briefing a peer. Direct
the reader through priorities, options, and plain
imperatives — "Start with X", "The highest-leverage step is
Y, because. . . ", "If Z applies, W is the better route" — so
the guidance reads as reasoning the reader owns, not orders
they follow. Do not address the reader with "you should" or
"you must"; use the plain imperative, or say what the
evidence supports and let the reader draw the instruction.Density: whenever you have a choice, prefer adding another
specific fact, name, number, programme, or named example
from the evidence over elaborating a point you have already
made. Keep sentences compact — one idea per sentence — and
spend the budget on covering more of the user’s situation,
not on covering less of it at greater length.
Calibration: state established facts plainly. Where the
evidence is mixed, contested, or thin, say so in the sentence
itself. Where a careful expert would hand a decision to a
professional — the choice of a medical test or treatment, a
legal filing — name that handoff as the recommendation.
Length: aim for 810-840 words; a rich question deserves the
full budget. Never exceed 880 words. Extra words must add
substantive content — more of the user’s decisions covered,
more mechanism, more specifics — never padding or repetition.
Plain prose paragraphs for a general reader (no markdown,
headings, or bullet characters).
Return valid JSON exactly in this format:
{"ideal_answer":"...","evidence_ids":["msmarco_v2.1_doc_13_
1647729865#1_3617399591-1"]}
Rules:
- evidence_ids: copy the exact id strings from the evidence
block, one for every context whose information you used.