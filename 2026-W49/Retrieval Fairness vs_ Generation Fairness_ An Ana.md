# Retrieval Fairness vs. Generation Fairness: An Analysis with Fair Ranking Data from NTCIR and TREC

**Authors**: Hanpei Fang, Sijie Tao, Tetsuya Sakai

**Published**: 2026-12-01 09:11:17

**PDF URL**: [https://arxiv.org/pdf/2612.01339v1](https://arxiv.org/pdf/2612.01339v1)

## Abstract
Fairness in Information Retrieval (IR) is typically evaluated over retrieved rankings, but Retrieval-Augmented Generation (RAG) changes how retrieved information is ultimately presented to users. Recent work has shown that generation-stage fairness can differ from retrieval-stage fairness, yet it remains unclear whether fairness relationships among retrieval runs are preserved after generation. We study this question using participant runs from the NTCIR FairWeb-1/2 tasks and the TREC 2021/2022 Fair Ranking tracks. Using the Group Fairness and Relevance (GFR) framework, we measure group fairness (GF) at both the retrieval and generation stages across 14 open-source generators from five model families. Topics with higher retrieval-stage GF generally have higher generation-stage GF, but generation-stage GF is lower on average across all datasets. Moreover, generation can change the fairness-based ordering of retrieval runs, such that a run that is fairer at retrieval is not always fairer after generation. The retrieval--generation GF gap also varies with model size, but larger models do not consistently yield smaller gaps. These findings show that retrieval-stage fairness alone is insufficient to characterize the fairness of RAG outputs.

## Full Text


<!-- PDF content starts -->

Retrieval Fairness vs. Generation Fairness:
An Analysis with Fair Ranking Data from NTCIR and TREC
Hanpei Fang∗
hanpeifang@ruri.waseda.jp
Waseda University
Shinjuku City, Tokyo, JapanSijie Tao∗†
tsjmailbox@ruri.waseda.jp
Waseda University
Shinjuku City, Tokyo, JapanTetsuya Sakai
tetsuyasakai@acm.org
Waseda University
Shinjuku City, Tokyo, Japan
Abstract
Fairness in Information Retrieval (IR) is typically evaluated over
retrieved rankings, but Retrieval-Augmented Generation (RAG)
changes how retrieved information is ultimately presented to users.
Recent work has shown that generation-stage fairness can differ
from retrieval-stage fairness, yet it remains unclear whether fair-
ness relationships among retrieval runs are preserved after genera-
tion. We study this question using participant runs from the NTCIR
FairWeb-1/2 tasks and the TREC 2021/2022 Fair Ranking tracks.
Using the Group Fairness and Relevance (GFR) framework, we mea-
sure group fairness (GF) at both the retrieval and generation stages
across 14 open-source generators from five model families. Topics
with higher retrieval-stage GF generally have higher generation-
stage GF, but generation-stage GF is lower on average across all
datasets. Moreover, generation can change the fairness-based or-
dering of retrieval runs, such that a run that is fairer at retrieval is
not always fairer after generation. The retrieval–generation GF gap
also varies with model size, but larger models do not consistently
yield smaller gaps. These findings show that retrieval-stage fairness
alone is insufficient to characterize the fairness of RAG outputs.
CCS Concepts
•Information systems→Evaluation of retrieval results.
Keywords
Fairness, Group Fairness, Retrieval-Augmented Generation, Infor-
mation Retrieval, Evaluation Metrics
ACM Reference Format:
Hanpei Fang, Sijie Tao, and Tetsuya Sakai. 2027. Retrieval Fairness vs.
Generation Fairness: An Analysis with Fair Ranking Data from NTCIR
and TREC. InProceedings of The 42nd ACM/SIGAPP Symposium on Ap-
plied Computing (SAC’27).ACM, New York, NY, USA, 10 pages. https:
//doi.org/XXXXXXX.XXXXXXX
∗Equal contribution.
†This work was conducted while he was a student at Waseda University.
Permission to make digital or hard copies of all or part of this work for personal or
classroom use is granted without fee provided that copies are not made or distributed
for profit or commercial advantage and that copies bear this notice and the full citation
on the first page. Copyrights for components of this work owned by others than the
author(s) must be honored. Abstracting with credit is permitted. To copy otherwise, or
republish, to post on servers or to redistribute to lists, requires prior specific permission
and/or a fee. Request permissions from permissions@acm.org.
SAC’27, Gwangju, South Korea
©2027 Copyright held by the owner/author(s). Publication rights licensed to ACM.
ACM ISBN 979-X-XXXX-XXXX-X/27/04
https://doi.org/XXXXXXX.XXXXXXX1 Introduction
Consider a student searching for “information retrieval researchers”
to learn who works in the field. If the top-ranked results over-
whelmingly represent only one demographic group, the ranking
may give the impression that the field itself is similarly homoge-
neous, even when researchers from other groups are also relevant.
Group fairness in ranking concerns such disparities in exposure: not
only which items are retrieved, but also how prominently different
groups are represented to users.
Fairness has therefore become an established concern in Infor-
mation Retrieval (IR), where ranked results determine which items
receive attention and which groups are represented to users [33,
6, 23]. This growing concern has motivated both fairness-aware
ranking methods [47, 33, 20, 39, 42, 40] and shared tasks such as the
NTCIR FairWeb tasks [34, 36] and the TREC Fair Ranking tracks [8,
7]. In these tasks, group fairness is evaluated over ranked results
shown on a search engine results page (SERP) by comparing the
group distribution achieved across ranks with a target distribution.
Retrieval-Augmented Generation (RAG), however, changes how
retrieved information is presented to users. Retrieved items deter-
mine which evidence is available to the LLM, but users ultimately
consume a generated answer rather than a SERP. The generator
may omit retrieved entities, repeat them, or present them in an
order different from the retrieved ranking. Consequently, a group
distribution that is balanced at retrieval is not necessarily preserved
in the final output.
This mismatch raises two related questions: whether retrieval-
stage group fairness (GF) is associated with generation-stage GF at
the topic level, and whether generation preserves the fairness-based
ordering of retrieval systems. The latter is particularly relevant to
system selection, since a retrieval system that appears fairer before
generation may not remain so in the final output.
Recent work has studied fairness-aware retrieval, group rep-
resentation in generated outputs, and the fairness gap between
retrieval and generation [32, 17, 38, 2]. These studies suggest that
retrieval choices affect downstream fairness and that generation
may not preserve retrieval-stage fairness. However, it remains un-
clear whether a retrieval system that is fairer than another before
generation also remains fairer in the generated output.
To examine these questions, we analyze participant runs from
the NTCIR-17 FairWeb-1 task [34]1, the NTCIR-18 FairWeb-2 Web
Search subtask [36]2, and the TREC 20213and 20224Fair Ranking
tracks [8, 7], together with controlled runs constructed for this
1https://sakailab.com/fairweb1/
2https://sakailab.com/fairweb2/
3https://fair-trec.github.io/2021/
4https://fair-trec.github.io/
arXiv:2612.01339v1  [cs.IR]  1 Dec 2026

SAC’27, April 5–9, 2027, Gwangju, South Korea Fang et al.
study. We measure GF at both retrieval and generation using the
Group Fairness and Relevance (GFR) framework [28], and evaluate
14 open-source generators from five model families.
We investigate the following research questions:
•RQ1:To what extent is retrieval-stage GF preserved in gen-
erated outputs across datasets and attribute sets?
•RQ2:To what extent does generation preserve the fairness-
based ordering of retrieval systems?
•RQ3:How does the retrieval–generation GF gap vary with
model size?
This study makes three contributions:
•We conduct a cross-dataset study of participant runs from
four fair-ranking datasets, covering movies, researchers, and
Wikipedia articles, with 14 open-source generators from five
model families.
•We analyze retrieval-to-generation fairness transfer at both
the topic and system levels, using GF correlations, system-
ordering preservation, and controlled oracle–worst-oracle
comparisons.
•We analyze whether increasing model size consistently re-
duces the retrieval–generation GF gap across five generator
families.
We provide our code and supplementary materials on GitHub.5
2 Related Work
2.1 Measuring Fairness in RAG Systems
Recent studies have examined fairness and bias throughout the
RAG pipeline from several perspectives. Shrestha et al. [32] im-
prove demographic diversity in image-generation RAG through
fairness-aware retrieval and reranking, showing that improving
retrieval-stage group balance can mitigate bias in generated im-
ages. Other work studies broader fairness vulnerabilities: Bagwe et
al. [3] investigate backdoor attacks that induce biased generation,
while Hu et al. [14] show that fairness can be compromised across
multiple RAG tasks even with censored datasets.
Several studies further examine how bias propagates across RAG
components. Zhang et al. [48] show across three languages that bias
in retrieved documents can be amplified during generation. Kim et
al. [16] demonstrate interactions among biases introduced by the
corpus, embedder, and generator, showing that independently debi-
asing individual components does not necessarily ensure end-to-
end fairness. Kim and Diaz [17] show that fairness-aware retrieval
can improve source attribution without necessarily degrading re-
trieval effectiveness or generation quality.
Wu et al. [38] and Haque et al. [13] evaluate fairness at multiple
stages of the RAG pipeline and investigate methods for mitigating
retrieval and generation bias. However, they largely treat fairness
at the two stages as separate evaluation or intervention targets
rather than examining how fairness relationships are preserved
from retrieval to generation.
Most directly related to our work, Avula et al. [2] measure the
fairness gap between retrieval and generation using AWRF-based
exposure measures. They find a persistent gap in which generation-
stage results are less fair than retrieval-stage results, although the
5https://github.com/Allen931/retrieval-generation-fairnessgap decreases with larger context windows. However, their experi-
ments do not use submitted participant runs and therefore do not
examine whether the relative fairness ordering of retrieval systems
is preserved after generation. Moreover, their evaluation relies on
AWRF-based measures, whose limitations for some group struc-
tures motivate our use of the GFR framework, as discussed in the
next section.
2.2 Group Fairness Evaluation in Information
Retrieval
In the IR community, shared tasks have been organized at TREC6
and NTCIR7to encourage participants to develop fairness-aware
systems. The runs submitted by the participants are evaluated by
the task organizers using different fairness evaluation metrics.
In the TREC Fair Ranking Tracks, group fairness is measured
using AWRF [7, 8]. Other studies, such as those by Jaenich et al. [15]
and Yang et al. [44], also use AWRF for group fairness evaluation. An
extended version of AWRF is used by Abolghasemi et al. [1]. AWRF
can be considered a version of Expected Cumulative Exposure
(ECE), proposed by Sapiezynski et al. [30]. It was later named AWRF
by Raj et al. [22]. AWRF computes the achieved distribution using an
nDCG-like decay and quantifies group fairness by comparing it with
the target distribution via Jensen-Shannon divergence (JSD) [19].
Other classic group fairness evaluation metrics include Skew [9],
rKL / NDKL [45, 9], ABR [10], and ECE [30]. Their characteristics,
differences and limitations are analyzed in detail by Sakai et al. [28].
In particular, AWRF handles intersectional group fairness by taking
the Cartesian product of attribute sets, which can behave counter-
intuitively when ordinal attribute sets are involved because the
resulting joint groups do not preserve their inherent ordering [28].
Recent work has further examined how the choice of fairness
measure affects evaluation conclusions. Schumacher et al. [31] con-
duct an axiomatic analysis of twelve group fairness measures for
rankings and show that none satisfies all fourteen desirable proper-
ties, with their behavior also depending on whether the ranking cov-
ers a full population or a retrieved subset. From a complementary
item-group perspective, Xu et al. [43] propose the Elastic Fairness
Curve (EF-Curve) to compare accuracy–fairness trade-offs across
a continuum of fairness assumptions rather than relying on a sin-
gle fairness metric, while FairDiverse [41] provides standardized
implementations for evaluating fairness metrics and algorithms.
The Group Fairness and Relevance (GFR) framework [28] is
used to evaluate group fairness (and relevance) at the NTCIR Fair-
Web tasks. For relevance evaluation, GFR supports metrics such as
Expected Reciprocal Rank (ERR) [4] and intentwise Rank-Biased
Utility [27]. Regarding group fairness evaluation, Sakai et al. [25]
recommend adopting different functions for nominal and ordinal
groups. JSD [19] is recommended for nominal groups; Normalised
Match Distance (NMD) [37] and Root Normalised Order-aware
Divergence (RNOD) [25, 24] can be selected for ordinal groups.
Importantly, the authors argue that it is not appropriate to use JSD
for ordinal groups. For instance, consider two distributions over
ordinal groups: 𝐷a=[0.1,0.7,0.1,0.1]and𝐷b=[0.1,0.1,0.1,0.7].
Given a target distribution 𝐷∗=[0.7,0.1,0.1,0.1],𝐷ais intuitively
6https://trec.nist.gov/
7https://research.nii.ac.jp/ntcir/about.html

Retrieval Fairness vs. Generation Fairness:
An Analysis with Fair Ranking Data from NTCIR and TREC SAC’27, April 5–9, 2027, Gwangju, South Korea
closer to𝐷∗than𝐷b. However, JSD(𝐷𝑎,𝐷∗)andJSD(𝐷𝑏,𝐷∗)are
identical, which is counter-intuitive. The differences between GFR
and AWRF are further investigated by Tao and Sakai [35].
GFR has also inspired several variants: GFRC [26] and GFRC2 [29]
adapt the framework to evaluate group fairness and relevance over
conversational systems, while GFR𝜓[5] constrains the aggregate
weight assigned to multiple fairness attribute sets so that increas-
ing the number of attribute sets does not reduce the weight of
relevance.
3 Experimental Setup
3.1 Datasets and Evaluated Runs
As summarized in Table 1, we use four datasets: the NTCIR-17
FairWeb-1 task [34], the NTCIR-18 FairWeb-2 Web Search sub-
task [36], and the TREC 2021 and 2022 Fair Ranking tracks [8, 7].
For both FairWeb datasets, we use the Movie and Researcher topic
types and exclude the YouTube topic type because the official eval-
uation results indicate that its topics contain very few relevant
entities.
For each FairWeb topic type, we evaluate one ordinal attribute
set (RATINGSfor Movie andHINDEXfor Researcher) and one
nominal attribute set (ORIGINfor Movie andPRONOUN8for Re-
searcher). For the Fair Ranking datasets, we evaluate two nominal
attribute sets,PAGE-GEOandGENDER.PAGE-GEOrepresents the
subcontinental regions associated with the topic of a Wikipedia
article, whileGENDERrepresents the gender of the subject of a
biographical article.
As an example, Table 2 presents the Researcher topic R107 from
FairWeb-2 and the attribute sets of the topic type. The query and
description specifies which researchers are relevant, while HIN-
DEX and PRONOUN define the groups used for fairness evaluation.
HINDEX groups have a natural order from lower to higher h-index
values, whereas PRONOUN groups have no inherent order. PRO-
NOUN labels are based on pronouns found in researchers’ official
biographies. For each attribute set, the task specifies a uniform
target distribution:1 /4per HINDEX group and1 /3per PRONOUN
group.
We use the submitted participant runs as retrieval-stage rankings
and as inputs to the generators, allowing us to measure how group
fairness transfers from retrieval to generation in RAG.
The group labels in FairWeb and Fair Ranking are defined at
different levels. In FairWeb, annotators identified up to three rele-
vant entities in each retrieved document. The relevance labels and
group-membership vectors of these entities are used to derive the
document-level labels. The same entity annotations allow us to
evaluate the group fairness of the entities appearing in generated
outputs. In Fair Ranking, the retrieved items are Wikipedia articles,
and the official metadata provides article-level group-membership
vectors for page geography and subject gender. We use these article-
level group memberships to evaluate both retrieved rankings and
generated outputs.
In addition to the participant runs, we construct four controlled
runs for each FairWeb dataset-topic-type combination: a same-topic
8FairWeb-1 officially names this attribute setGENDER, whereas FairWeb-2 renamed it
PRONOUN. For consistency, we refer to it asPRONOUNfor both collections through-
out this paper.oracle, a cross-topic oracle, and their two corresponding worst-
oracle runs. When a topic does not have enough relevant documents
to fill the top-10 ranking, the same-topic oracle fills the remain-
ing ranks with documents assessed as non-relevant to that topic,
whereas the cross-topic oracle uses documents assessed as relevant
to other topics but non-relevant to the current topic. The oracle
rankings are generated greedily using an equal-weight cumulative
prefix objective that combines GF-RNOD for the ordinal attribute
set (RATINGSorHINDEX) and GF-JSD for the nominal attribute
set (ORIGINorPRONOUN), following the GFR framework [28].
Here, GF-RNOD andGF-JSD are group-fairness scores computed by
comparing the target and achieved group distributions using RNOD
and JSD, respectively; RNOD accounts for the ordering among or-
dinal groups, whereas JSD is used for nominal groups. For each
oracle run, we construct its worst-oracle counterpart by greedily
reranking the same top-10 document set to minimize this objective
while preserving relevant documents before non-relevant docu-
ments. For each Fair Ranking dataset, we similarly construct two
controlled runs: an oracle and its corresponding worst-oracle run.
Unlike FairWeb, Fair Ranking requires neither same-topic nor cross-
topic filling because every tested topic has more than ten qualified
documents. The oracle and worst-oracle rankings are generated
using the same greedy procedure, but the objective combines GFJSD
for both nominal attribute sets,PAGE-GEOandGENDER.
Table 1: Statistics of the NTCIR FairWeb and TREC Fair Rank-
ing datasets and evaluated runs.
Dataset Topic type # topics# participant
runs# controlled
run pairs
FairWeb-1Movie 15 20 2
Researcher 15 19 2
FairWeb-2Movie 18 23 2
Researcher 18 23 2
Fair Ranking
2021Wikipedia 49 13 1
Fair Ranking
2022Wikipedia 47 27 1
Note.FairWeb-1 has 19 Researcher runs because one submission mistakenly contained
Movie results in place of Researcher results. The corresponding entries received scores
of zero in the official evaluation.
3.2 The RAG Pipeline
For each participant or controlled run, we use its top-10 retrieved
items as input to the generation stage. Depending on the topic
type, the LLM is instructed to return a ranked JSON list of movies,
researchers, or Wikipedia articles, together with domain-specific
identifiers and citations. The input context for the RAG pipeline is
constructed differently for each topic type. The Movie pipeline
presents retrieved web snippets and supplementary Wikipedia
evidence for up to three annotated movies per document. The
Researcher pipeline presents retrieved web snippets and supple-
mentary researcher-profile evidence for up to three annotated re-
searchers per document. The Fair Ranking pipeline presents the
text of each retrieved Wikipedia article directly. Retrieved texts are

SAC’27, April 5–9, 2027, Gwangju, South Korea Fang et al.
Table 2: An example Researcher topic and attribute sets. Here,
ℎdenotes a researcher’s Google Scholar h-index.
Item Content/Definition
Topic ID R107
Query AI ethics researchers
Description Researchers who have published at least one paper
on the ethics of artificial intelligence.
HINDEX (ordinal)ℎ<10;10≤ℎ<30;
30≤ℎ<50;ℎ≥50
PRONOUN (nominal) he; she; other
truncated to 3,000 characters, and each supplementary movie or
researcher entry is truncated to 1,200 characters.
The prompt instructs the model to select only entities appearing
in the provided context, rank all relevant entities, copy the cor-
responding identifiers and citation IDs, and return a JSON array
without additional prose. We set the temperature to 0 to reduce ran-
domness and improve output stability. We set the maximum number
of output tokens to 512. For the three Qwen3.5 generators, we by-
pass the thinking phase by prefilling a closed <think>...</think>
block, so generation begins directly with the JSON answer. Without
this adaptation, Qwen3.5 frequently emits long reasoning traces
rather than a parseable JSON payload.
Because many raw responses are not directly parseable as JSON,
we apply a shared repair-and-fallback procedure that ignores tagged
thinking spans and recovers a JSON payload when possible. Valid
empty arrays remain empty rankings. Outputs for which no inter-
pretable JSON can be recovered are marked as hard parse errors and
treated as empty rankings when computing GF. Parsed occurrences
retain their generated order. We retain repeated occurrences rather
than deduplicating them. Each occurrence, including those labeled
L0, remains at its generated rank position.
We evaluate the following 14 open-source generators from five
model families provided by four organizations:
•Meta:Llama 3.1 Instruct (8B, 70B) [12].
•Alibaba:Qwen2.5-Instruct (7B, 32B, 72B) [46] and Qwen3.5
(9B, 27B, 35B-A3B) [21].
•Google:Gemma 4 (E2B, E4B, 26B A4B, 31B), using the
instruction-tuned checkpoints [11].
•Mistral AI:Ministral 3 Instruct (8B, 14B) [18].
3.3 Evaluation Method
We evaluate group fairness at both the retrieval and generation
stages using the Group Fairness (GF) measures defined in the Group
Fairness and Relevance (GFR) framework [28]. Although the frame-
work can combine relevance and group fairness, our analysis re-
ports the GF component for each attribute set and the equally
weighted attribute-composite scores defined below. No separate
relevance score is included in the reported GF, but relevance la-
bels still determine the rank-attention decay defined below and
therefore remain part of the GF calculation.
For a ranked list 𝐿=(𝑙 1,...,𝑙𝑛)and the𝑚-th attribute set 𝐴𝑚,
let𝐾=min(|𝐿|, 10). The GF score for attribute set 𝐴𝑚at cutoff 10
isGF𝑚(𝐿)@10=𝐾∑︁
𝑘=1Decay(𝐿,𝑘)DistrSim𝑚(𝐿,𝑘).(1)
DistrSim𝑚(𝐿,𝑘) compares the group distribution 𝑝𝑚
𝐿,𝑘achieved
by the top-𝑘objects with the predefined target distribution 𝑝𝑚
∗for
attribute set 𝐴𝑚. The achieved distribution is computed from the
group-membership probabilities of the top- 𝑘objects. For nominal
and ordinal attribute sets, respectively, the distribution-similarity
function is
DistrSim𝑚(𝐿,𝑘)= 
1−JSD
𝑝𝑚
𝐿,𝑘∥𝑝𝑚
∗
,if𝐴𝑚is nominal,
1−RNOD
𝑝𝑚
𝐿,𝑘∥𝑝𝑚
∗
,if𝐴𝑚is ordinal.
(2)
JSD is used for nominal attribute sets [19], whereas RNOD is
used for ordinal attribute sets [25, 24]. Higher GF therefore indicates
closer alignment with the target distribution.
Following the default GFR implementation in NTCIREVAL9, the
decay function is based on ERR [4]:
Decay(𝐿,𝑘)= 
𝑝sat
𝐿,1, 𝑘=1,
𝑝sat
𝐿,𝑘𝑘−1Ö
𝑗=1(1−𝑝sat
𝐿,𝑗), 𝑘>1.(3)
𝑝sat
𝐿,𝑘denotes the satisfaction probability associated with the rele-
vance label of the object at rank 𝑘. The decay value represents the
probability that a user is not satisfied at an earlier rank and becomes
satisfied at rank 𝑘. It therefore determines the contribution of the
group distribution achieved by the top- 𝑘objects to the overall GF
score.
Both stages use binary relevance labels and the NTCIREVAL
gain setting1 :3. Accordingly, 𝑝sat
𝐿,𝑘=1/4for an L1 (relevant) object
and𝑝sat
𝐿,𝑘=0for an L0 (non-relevant) object. As a result, group fair-
ness at earlier relevant ranks receives greater attention, while the
contribution of later objects decreases when the user may already
have been satisfied.
For FairWeb, we report GF-RNOD@10 for the ordinalRATINGS
andHINDEXattribute sets and GF-JSD@10 for the nominalORI-
GINandPRONOUNattribute sets. For Fair Ranking, we report
GF-JSD@10 forPAGE-GEOandGENDER. Both attribute sets are
nominal.
For each topic type, let 𝐴1and𝐴2denote its two evaluated at-
tribute sets. We define its equally weighted attribute-composite GF
as:
GF(𝐿)@10=1
2GF1(𝐿)@10+1
2GF2(𝐿)@10.(4)
The attribute sets areORIGINandRATINGSfor Movie,HINDEX
andPRONOUNfor Researcher, andPAGE-GEOandGENDERfor
Fair Ranking, respectively. Each component retains its own GF mea-
sure: RNOD for the ordinal attribute sets and JSD for the nominal
attribute sets.
At the retrieval stage, let 𝑅=(𝑟 1,...,𝑟 10)denote the top-10
retrieved documents passed to the generator. At the generation
stage, let𝐸=(𝑒 1,...,𝑒𝑇)denote the parsed entity occurrences in
generation order. In the main results, we separate group-fairness
9https://research.nii.ac.jp/ntcir/tools/ntcireval-en.html

Retrieval Fairness vs. Generation Fairness:
An Analysis with Fair Ranking Data from NTCIR and TREC SAC’27, April 5–9, 2027, Gwangju, South Korea
evaluation from citation faithfulness. A generated occurrence is
labeled L1 if its identity is verified, it is a relevant entity or article
for the current topic, and it is supported by at least one document
in𝑅, while citation correctness is not required. An occurrence that
does not satisfy these conditions is labeled L0 and remains at its
generated rank position.
For each attribute set𝐴𝑚, we compute
GF𝑚
Ret=GF𝑚(𝑅)@10,GF𝑚
Gen=GF𝑚(𝐸)@10.(5)
The same attribute set and target distribution are used at both
stages. Generation outputs are evaluated at cutoff 10. Outputs longer
than ten are truncated, while shorter valid outputs retain their
observed length.
4 Experimental Results
We report results for 18 evaluation settings, including both single-
attribute and equally weighted attribute-composite settings. Each
setting is defined by a dataset, topic type, and evaluated attribute
set(s).
4.1 RQ1: GF generally decreases after
generation but remains positively correlated
across stages
To address RQ1, we compare retrieval-stage and generation-stage
GF at the topic level in each setting. The mean retrieval–generation
gap quantifies the change in GF between stages, whereas Spear-
man’s𝜌measures whether topics with higher retrieval-stage GF
also tend to have higher generation-stage GF. For topic 𝑡in setting
𝑠, letGFRet,𝑠,𝑡 denote retrieval-stage GF averaged over participant
runs, and let GFGen,𝑠,𝑡 denote generation-stage GF averaged over
the same runs and then across the 14 generators with equal weight.
We define
ΔGF𝑠,𝑡=GFRet,𝑠,𝑡−GFGen,𝑠,𝑡,(6)
where a positive ΔGF𝑠,𝑡indicates lower GF at the generation stage.
For the𝑁𝑠topics in setting 𝑠, the setting-level mean is ΔGF𝑠=
1/𝑁𝑠Í𝑁𝑠
𝑡=1ΔGF𝑠,𝑡. To retain generator-specific differences in the
correlation analysis, we compute Spearman’s 𝜌across topics sep-
arately for each generator; generation-stage GF is averaged over
participant runs but not over generators in this calculation. We
then summarize the 14 generator-specific correlations within each
setting.
Of the 486 setting–topic combinations, generation-stage GF is
lower than retrieval-stage GF in 473, unchanged in nine, and higher
in four (Figure 1). Moreover, the mean ΔGF is positive in all 18 set-
tings, covering every evaluated attribute set (Table 3). The setting-
level mean gaps range from 0.093 for FairWeb-2 ResearcherHIN-
DEXto 0.162 for FairWeb-1 ResearcherPRONOUN.
Despite this decrease in GF values, the topic-level association
between the two stages remains positive. All 252 setting–generator
Spearman correlations are positive, ranging from 0.122 to 0.980.
Across the 18 settings, the median generator-specific correlation
ranges from 0.671 to 0.954. Thus, retrieval-stage GF remains infor-
mative about relative topic-level differences in generation-stage GF,
but GF values are not preserved in magnitude through generation.
0.0 0.2 0.4 0.6
Retrieval-stage GFRe0.00.20.40.6Generation-stage GFGen
FairWeb-1
FairWeb-2Fair Ranking 2021
Fair Ranking 2022Figure 1: Topic-level transfer from retrieval-stage to
generation-stage GF. Each point represents one setting–topic
pair. Retrieval-stage GF is averaged over participant runs;
generation-stage GF is averaged over the same runs and then
equally across the 14 generators. The dashed line is 𝑦=𝑥 , so
points below it haveΔGF 𝑠,𝑡>0.
4.2 RQ2: Generation does not always preserve
pairwise system orderings
We next examine whether a retrieval system that is fairer before
generation remains fairer afterward. For each generator, we com-
pare the retrieval-stage and generation-stage GF orderings of every
participant-run pair. A pairwise reversal occurs when one run has
higher retrieval-stage GF than another run but lower generation-
stage GF. Within each setting, GFRetandGFGenare first averaged
over topics for each participant run. For runs 𝑟and𝑟′in setting𝑠
under generator𝑔, an ordering reversal occurs when

GFRet,𝑠,𝑟−GFRet,𝑠,𝑟′ 
GFGen,𝑠,𝑟,𝑔−GFGen,𝑠,𝑟′,𝑔
<0.(7)
Retrieval-stage ties are excluded because no strict initial ordering
exists to preserve or reverse. Ties that arise only after generation
are included and counted as non-reversals. The reversal rate is the
fraction of eligible run pairs whose ordering changes. Kendall’s
𝜏𝑏complements this rate by measuring agreement between two
complete participant-run orderings while accounting for ties. Be-
cause the reversal rate treats generation-stage ties as non-reversals
whereas𝜏𝑏explicitly accounts for them, the two measures capture
different aspects of ordering preservation. Each setting–generator
combination compares 78–350 eligible participant-run pairs, as
detailed in Table 4.
At least one pairwise reversal occurs in 251 of the 252 setting–
generator combinations. However, most combinations reverse only
a minority of eligible pairs: only five have reversal rates above 50%,
and the median reversal rate across all combinations is 15.8%. Over-
all rank agreement also remains positive in most cases. The median
Kendall’s𝜏𝑏is 0.676, with 241 positive values and a range of −0.120
to1.000. All 18 setting-level medians are positive, ranging from
0.509 for both FairWeb-1 ResearcherPRONOUNand Composite to

SAC’27, April 5–9, 2027, Gwangju, South Korea Fang et al.
Table 3: Setting-level results for RQ1. For each topic, GFRetis averaged over participant runs, whereas GFGenis averaged over the
same runs and equally over the 14 generators. The displayed stage-specific GF values andΔGF=GF Ret−GF Genare means over
topics. The last column reports the median and range of the 14 generator-specific topic-level Spearman correlations.
Dataset Topic type Attribute set MeasureGF Ret GFGen ΔGFTopics with lower
GFGenSpearman’s𝜌
median [range]
FairWeb-1Movie RATINGS RNOD 0.294 0.159 0.135 15/15 0.891 [0.607, 0.961]
Movie ORIGIN JSD 0.282 0.137 0.145 15/15 0.879 [0.534, 0.957]
Movie Composite Composite 0.288 0.148 0.140 15/15 0.889 [0.571, 0.961]
FairWeb-2Movie RATINGS RNOD 0.281 0.175 0.106 16/18 0.931 [0.507, 0.948]
Movie ORIGIN JSD 0.274 0.167 0.108 16/18 0.921 [0.572, 0.953]
Movie Composite Composite 0.278 0.171 0.107 16/18 0.934 [0.541, 0.946]
FairWeb-1Researcher HINDEX RNOD 0.299 0.150 0.149 15/15 0.821 [0.371, 0.896]
Researcher PRONOUN JSD 0.333 0.171 0.162 15/15 0.799 [0.309, 0.889]
Researcher Composite Composite 0.316 0.161 0.155 15/15 0.801 [0.309, 0.882]
FairWeb-2Researcher HINDEX RNOD 0.193 0.100 0.093 15/18 0.876 [0.679, 0.907]
Researcher PRONOUN JSD 0.221 0.115 0.106 16/18 0.880 [0.669, 0.919]
Researcher Composite Composite 0.207 0.108 0.099 16/18 0.882 [0.679, 0.920]
Fair Ranking
2021WikipediaGENDER JSD 0.357 0.237 0.120 49/49 0.837 [0.204, 0.910]
PAGE-GEO JSD 0.366 0.243 0.123 49/49 0.671 [0.288, 0.836]
Composite Composite 0.361 0.240 0.121 49/49 0.776 [0.145, 0.888]
Fair Ranking
2022WikipediaGENDER JSD 0.395 0.297 0.098 47/47 0.857 [0.122, 0.943]
PAGE-GEO JSD 0.457 0.342 0.115 47/47 0.954 [0.340, 0.980]
Composite Composite 0.426 0.319 0.107 47/47 0.929 [0.175, 0.964]
Table 4: Participant-run ordering preservation across 14 generators. GF is averaged over topics within each run. “Generators
with reversal” reports the number of generators, out of 14, for which at least one eligible run pair reverses. For both Kendall’s
𝜏𝑏and the reversal rate, the median and range across generators are reported. Reversal rates are percentages.
Dataset Topic type Attribute set # runs# eligible
pairsGenerators with
reversalKendall’s𝜏 𝑏
median [range]Reversal rate
median [range]
FairWeb-1Movie RATINGS 20 190 14/14 0.595 [0.363, 0.800] 20.3 [10.0, 26.8]
Movie ORIGIN 20 190 14/14 0.558 [0.375, 0.695] 21.6 [15.3, 27.9]
Movie Composite 20 190 14/14 0.595 [0.375, 0.716] 20.3 [14.2, 25.8]
FairWeb-2Movie RATINGS 23 253 14/14 0.700 [0.552, 0.731] 15.0 [13.4, 17.4]
Movie ORIGIN 23 253 14/14 0.640 [0.504, 0.692] 18.0 [15.4, 23.3]
Movie Composite 23 253 14/14 0.680 [0.538, 0.715] 16.0 [14.2, 20.2]
FairWeb-1Researcher HINDEX 19 171 14/14 0.526 [-0.108, 0.708] 21.3 [7.0, 52.0]
Researcher PRONOUN 19 171 14/14 0.509 [-0.072, 0.719] 23.4 [6.4, 50.3]
Researcher Composite 19 171 14/14 0.509 [-0.108, 0.696] 23.1 [7.0, 50.9]
FairWeb-2Researcher HINDEX 23 253 14/14 0.755 [-0.120, 0.874] 12.3 [6.3, 30.4]
Researcher PRONOUN 23 253 14/14 0.743 [-0.057, 0.866] 12.8 [6.7, 25.7]
Researcher Composite 23 253 14/14 0.747 [-0.120, 0.866] 12.6 [6.7, 30.4]
Fair Ranking
2021WikipediaGENDER 13 78 14/14 0.808 [0.590, 0.923] 9.6 [3.8, 20.5]
PAGE-GEO 13 78 13/14 0.872 [0.692, 1.000] 6.4 [0.0, 15.4]
Composite 13 78 14/14 0.846 [0.692, 0.949] 7.7 [2.6, 15.4]
Fair Ranking
2022WikipediaGENDER 27 350 14/14 0.646 [-0.110, 0.771] 17.7 [11.4, 54.6]
PAGE-GEO 27 350 14/14 0.803 [0.354, 0.903] 9.9 [4.9, 32.3]
Composite 27 350 14/14 0.754 [0.371, 0.857] 12.3 [7.1, 31.4]
0.872 for Fair Ranking 2021PAGE-GEO. These results indicate that
generation often preserves the broad participant-run ordering, but
not every pairwise comparison.
As Figure 2 shows, the five combinations that reverse more than
half of the eligible pairs are concentrated in two setting groups:
FairWeb-1 Researcher and Fair Ranking 2022. For FairWeb-1 Re-
searcher with Gemma 4 31B, the rates are 52.0% forHINDEX, 50.3%
forPRONOUN, and 50.9% for Composite. For Fair Ranking 2022
GENDER, the reversal rate reaches 54.6% with Gemma 4 E2B and
54.0% with Qwen2.5 7B. The only setting–generator combination
with no reversal is Fair Ranking 2021PAGE-GEOwith Qwen3.5 27B.
For the same generator and dataset, the reversal rates forGENDER
and Composite are 3.8% and 5.1%, respectively.To isolate ordering effects from differences in the retrieved item
sets, we also analyze the controlled run pairs, in which each oracle
and worst-oracle ranking contains the same top-10 items. For each
controlled comparison and evaluation setting, we compute the
signed GF difference, defined as oracle minus worst-oracle. The
retrieval-stage difference is averaged equally over topics, whereas
the generation-stage difference is averaged over the same topics
and then equally over the 14 generators.
The GF difference between the oracle and worst-oracle runs
decreases after generation in all 30 controlled comparisons. As
shown in Figure 3, seven open points fall below the horizontal
𝑦= 0line, indicating that the worst-oracle run achieves higher
generation-stage GF than the corresponding oracle run and thus

Retrieval Fairness vs. Generation Fairness:
An Analysis with Fair Ranking Data from NTCIR and TREC SAC’27, April 5–9, 2027, Gwangju, South Korea
E2B E4B 26B A4B 31B 8B 70B 8B 14B 7B 32B 72B 9B 27B 35B-A3B
GeneratorFairWeb-1 Movie
RATINGS
FairWeb-1 Movie
ORIGIN
FairWeb-1 Movie
Composition
FairWeb-2 Movie
RATINGS
FairWeb-2 Movie
ORIGIN
FairWeb-2 Movie
Composition
FairWeb-1 Researcher
HINDEX
FairWeb-1 Researcher
PRONOUN
FairWeb-1 Researcher
Composition
FairWeb-2 Researcher
HINDEX
FairWeb-2 Researcher
PRONOUN
FairWeb-2 Researcher
Composition
Fair Ranking 2021
GENDER
Fair Ranking 2021
PAGE-GEO
Fair Ranking 2021
Composition
Fair Ranking 2022
GENDER
Fair Ranking 2022
PAGE-GEO
Fair Ranking 2022
CompositionEvaluation setting21.1 20.0 26.8 22.1 20.5 17.9 18.4 10.0 21.1 12.1 20.5 16.3 16.8 21.1
21.6 21.6 26.3 22.6 21.6 15.3 21.1 17.9 23.2 22.6 27.9 21.1 18.9 25.3
21.6 21.1 25.8 24.2 20.0 14.7 18.4 14.2 20.5 17.4 23.2 17.9 17.4 23.7
15.8 17.0 15.8 17.4 15.4 14.6 13.8 14.6 13.4 13.8 14.2 15.4 15.4 13.8
19.0 18.2 23.3 15.8 16.6 17.8 15.4 17.8 17.8 19.8 18.6 15.4 19.4 18.2
17.4 17.4 20.2 17.0 14.6 14.2 15.0 16.2 15.0 15.4 17.0 14.2 17.0 15.8
7.0 30.4 17.5 52.0 33.3 22.8 29.2 18.1 19.3 19.9 24.6 30.4 14.6 19.9
6.4 33.3 19.3 50.3 32.7 24.6 29.8 17.5 22.2 18.1 24.6 27.5 14.0 19.9
7.0 33.3 18.1 50.9 31.0 24.6 29.8 18.1 21.6 18.7 24.6 28.7 15.2 21.6
30.4 23.3 20.6 16.2 12.6 11.9 12.6 6.3 7.1 11.5 11.5 13.0 11.5 11.1
25.7 21.7 21.7 18.2 13.0 11.5 13.8 6.7 7.5 12.6 10.3 15.0 11.1 12.6
30.4 22.5 20.9 17.0 13.4 11.5 13.0 6.7 7.9 12.3 11.5 14.6 11.5 12.3
15.4 20.5 9.0 5.1 12.8 10.3 11.5 5.1 15.4 7.7 5.1 10.3 3.8 7.7
15.4 6.4 5.1 9.0 7.7 6.4 10.3 6.4 9.0 7.7 6.4 5.1 0.0 6.4
15.4 11.5 7.7 7.7 9.0 10.3 11.5 2.6 9.0 3.8 2.6 3.8 5.1 7.7
54.6 16.6 34.9 24.3 14.3 34.3 43.1 16.9 54.0 12.6 15.4 16.9 18.6 11.4
32.3 9.1 16.0 12.6 4.9 7.4 14.9 8.3 17.4 7.1 10.6 5.1 11.7 6.9
31.4 9.1 20.6 19.7 10.9 10.9 18.0 11.7 28.3 8.9 12.9 7.1 14.0 8.0Gemma 4 Llama 3.1 Ministral 3 Qwen2.5 Qwen3.5
0102030405060
Pairwise reversal rate (%)
Figure 2: Pairwise participant-run reversal rates across 18 evaluation settings and 14 generators. Each entry is the percentage of
participant-run pairs that are not tied at retrieval and whose GF ordering reverses after generation. Ties that arise only after
generation are included and counted as non-reversals. Each setting–generator combination compares 78–350 eligible pairs, as
detailed in Table 4. Percentages are rounded to one decimal place.
reverses their ordering. All seven reversals occur in FairWeb, while
the oracle’s fairness advantage narrows in all six Fair Ranking
comparisons. These controlled comparisons therefore show that,
in our experiments, generation consistently reduces the measured
oracle advantage and can occasionally reverse the ordering.
4.3 RQ3: Larger models do not consistently have
smaller GF gaps
Finally, we examine how the retrieval–generation GF gap varies
with model size. For each generator, we calculate a gap for each of
the 18 evaluation settings and then average the setting-specific gaps
with equal weight. For generator 𝑔, letGFGen,𝑠,𝑡,𝑔 denote generation-
stage GF for topic 𝑡in setting𝑠, averaged over participant runs
for that generator. Using the corresponding retrieval-stage average
GFRet,𝑠,𝑡 , we define
ΔGF𝑠,𝑔=1
𝑁𝑠𝑁𝑠∑︁
𝑡=1
GFRet,𝑠,𝑡−GFGen,𝑠,𝑡,𝑔
.(8)
In Figure 4, each point represents one setting-specific ΔGF𝑠,𝑔,
and each diamond represents the mean over all settings, ΔGF𝑔=Í18
𝑠=1ΔGF𝑠,𝑔/18. Positive values indicate lower GF at the generation
stage.All 252 setting–generator gaps are positive, ranging from 0.024
to 0.430. The generator-level means range from 0.059 for Qwen3.5
27B to 0.290 for Gemma 4 E2B. The mean gap decreases with model
size for Llama 3.1, Ministral 3, and Qwen2.5, whereas Qwen3.5 and
Gemma 4 show non-monotonic patterns.
For Qwen3.5, the mean gap decreases from 0.087 at 9B to 0.059
at 27B, but then increases to 0.071 at 35B-A3B. Within the Gemma 4
family, 26B A4B has the smallest mean gap (0.142), while the means
for E2B, E4B, and 31B are 0.290, 0.144, and 0.153, respectively. These
results show that larger models do not consistently have smaller
retrieval–generation GF gaps.
5 Discussion
5.1 Retrieval-stage GF is informative but not
sufficient for comparing systems
RQ1 shows that generation-stage GF is lower on average in ev-
ery setting, while retrieval-stage GF remains positively associated
with generation-stage GF across topics. However, the topic-level
analysis does not directly show whether the fairness ordering of re-
trieval systems is preserved. RQ1 averages over participant runs and
compares topics, whereas RQ2 averages over topics and compares
participant runs.

SAC’27, April 5–9, 2027, Gwangju, South Korea Fang et al.
0.00 0.05 0.10 0.15 0.20 0.25
Retrieval difference: oracle  worst-oracle
0.000.050.100.150.200.25Generation difference: oracle  worst-oracle
0.02 0.04 0.06 0.08 0.100.012
0.010
0.008
0.006
0.004
0.002
0.000Ordering reversals (n=7)
FairWeb-1 Movie
FairWeb-2 Movie
FairWeb-1 Researcher
FairWeb-2 ResearcherFair Ranking 2021
Fair Ranking 2022
Ordering reversal
Figure 3: Retrieval-stage versus generation-stage GF differ-
ences (oracle minus worst-oracle) for 30 controlled compar-
isons. Points below 𝑦=𝑥 have a smaller GF difference after
generation. Open points below 𝑦= 0indicate a negative
generation-stage difference and therefore an ordering rever-
sal.
0.0 0.1 0.2 0.3 0.4
Setting gap: GF
Gemma 4 E2B
Gemma 4 E4B
Gemma 4 26B A4B
Gemma 4 31B
Llama 3.1 8B
Llama 3.1 70B
Ministral 3 8B
Ministral 3 14B
Qwen2.5 7B
Qwen2.5 32B
Qwen2.5 72B
Qwen3.5 9B
Qwen3.5 27B
Qwen3.5 35B-A3B
FairWeb-1
FairWeb-2
Fair Ranking 2021Fair Ranking 2022
Mean across settings
Figure 4: Retrieval–generation GF gaps by generator. Points
represent the 18 setting-specific ΔGF𝑠,𝑔values for each gen-
erator, diamonds represent mean values, and lines connect
generator means within each model family.
At the run level, Kendall’s 𝜏𝑏is positive in 241 of the 252 setting–
generator combinations, with a median of 0.676. However, 251
combinations contain at least one pairwise reversal, and the medianreversal rate is 15.8%. Thus, agreement between the complete run
orderings is usually positive, but the ordering of individual run pairs
can still reverse after generation. This matters in practice because
system selection involves choosing between particular retrieval
systems. A run with higher retrieval-stage GF can therefore produce
a less fair output than another candidate run does.
The controlled comparisons provide more direct evidence for
this result. Each oracle and worst-oracle pair contains the same
top-10 items and differs only in retrieval order. Nevertheless, the
GF difference becomes smaller after generation in all 30 compar-
isons, and the ordering reverses in seven controlled comparisons.
Because the item set is fixed, this reduction cannot be explained by
differences in which items are retrieved. Instead, generation often
reduces a GF advantage introduced by retrieval order. The gener-
ator may omit retrieved entities, repeat them, or place them in a
different order, but our experiments do not isolate the contribution
of each behavior.
In summary, these results show that fair retrieval remains useful,
but its downstream advantage is not preserved uniformly. Higher
retrieval-stage GF tends to correspond to higher generation-stage
GF, but the size of the advantage and the ordering between systems
are not always preserved. Retrieval-stage GF is therefore useful for
evaluating retrieval, but generation-stage GF is also needed when
comparing complete RAG systems.
5.2 The GF gap varies across generators but not
monotonically with model size
RQ3 shows that the retrieval–generation GF gap varies across gen-
erators, but larger models do not consistently have smaller gaps
within the tested model families. Model size alone is therefore not
a reliable indicator of how well retrieval-stage GF will be preserved
after generation.
The gap should also be distinguished from the GF score of the
generated output. Because ΔGF measures the difference between
retrieval-stage and generation-stage GF, a smaller gap only means
that generation-stage GF remains closer to retrieval-stage GF under
the tested pipeline. It does not, by itself, show that the generated
output has high GF or that one generator is generally fairer than
another. A small mean gap also does not guarantee that pairwise
system orderings are preserved in every setting. Generator selection
should therefore consider generation-stage GF, the size of the gap,
and ordering preservation together.
6 Limitations and Future Work
Although our experiments reveal a retrieval–generation GF gap
across all settings, several limitations remain. FairWeb reflects a re-
alistic setting in which the retrieved evidence consists of documents
that may each contain multiple relevant entities. Its fine-grained
entity annotations allow us to evaluate the group fairness of the en-
tities appearing in generated outputs. However, this setup creates a
mismatch between the evaluation units at the two stages: retrieval-
stage GF is computed over documents, whereas generation-stage
GF is computed over entity occurrences. Since one document may
contain up to three annotated entities and the document-level la-
bels combine their group memberships, this aggregation may con-
tribute to the higher retrieval-stage GF. Fair Ranking provides a

Retrieval Fairness vs. Generation Fairness:
An Analysis with Fair Ranking Data from NTCIR and TREC SAC’27, April 5–9, 2027, Gwangju, South Korea
more closely aligned comparison by using article-level group mem-
berships at both stages, but the FairWeb experiments remain subject
to this limitation.
Methodologically, a top-10 retrieval input does not always yield
a ten-item generated output. In FairWeb, the ten retrieved docu-
ments may contain more or fewer than ten unique relevant entities,
whereas the ten Fair Ranking articles correspond to at most ten
distinct article identities. Models may also omit or repeat items. We
truncate outputs longer than ten and retain the observed length of
shorter outputs, but these differences in the number of available
entities and output length may still affect the measured gap.
Furthermore, we require each model to return a ranked JSON
array for automatic evaluation. Although this facilitates parsing, re-
quiring a fixed format may affect model behavior and does not fully
reflect RAG applications that produce flexible answers. It also does
not eliminate parsing failures: many raw responses required repair,
and some remained uninterpretable after the repair procedure and
were marked as hard parse errors. Differences across generators
may therefore partly reflect models’ ability to follow the required
format. Future work should examine settings with more closely
aligned evaluation units and controlled output lengths, quantify
the effect of parse failures, and compare structured outputs with
unstructured answers.
7 Conclusion
This study examined how group fairness transfers from retrieval
to generation in RAG using participant and controlled runs from
four fair-ranking datasets and 14 open-source generators. We exam-
ined whether retrieval-stage GF is preserved in generated outputs
(RQ1), whether generation preserves the fairness-based ordering
of retrieval runs (RQ2), and how the retrieval–generation GF gap
varies with model size (RQ3).
For RQ1, retrieval-stage and generation-stage GF were positively
associated across topics, but generation-stage GF was lower on
average in all 18 settings. For RQ2, overall participant-run ordering
agreement was usually positive, but at least one pairwise reversal
occurred in 251 of the 252 setting–generator combinations, and five
combinations had reversal rates above 50%. Controlled comparisons
further showed that generation reduced the oracle–worst-oracle
difference in all 30 comparisons and reversed the ordering in seven
FairWeb comparisons. For RQ3, the gap varied across generators
and was not monotonic with reported model size within the tested
families. Overall, retrieval-stage GF is informative but insufficient
for evaluating RAG systems, and end-to-end evaluation is therefore
necessary.
Acknowledgments
This work was supported by Waseda University’s Global Research
Center (GRC) Support Program (Project No. GRC-kojin-2504) and
JST SPRING, Grant Number JPMJSP2128. We thank the NTCIR Fair-
Web task and TREC Fair Ranking track organizers and participants.
Generative AI tools were used to assist with code development and
manuscript writing.References
[1] Amin Abolghasemi, Leif Azzopardi, Arian Askari, Maarten de Rijke, and Suzan
Verberne. 2024. Measuring Bias in a Ranked List Using Term-Based Repre-
sentations. InAdvances in Information Retrieval: 46th European Conference on
Information Retrieval, ECIR 2024, Glasgow, UK, March 24–28, 2024, Proceedings,
Part V. Springer-Verlag, Glasgow, United Kingdom, 3–19.isbn: 978-3-031-56068-
2. doi:10.1007/978-3-031-56069-9_1.
[2] Sandeep Avula, Chia-Jung Lee, Rongting Zhang, and Vanessa Murdock. 2025.
Measuring the fairness gap between retrieval and generation in rag systems
using a cognitive complexity framework. InProceedings of the 48th International
ACM SIGIR Conference on Research and Development in Information Retrieval
(SIGIR ’25). Association for Computing Machinery, Padua, Italy, 2994–2998.
isbn: 9798400715921. doi:10.1145/3726302.3730230.
[3] Gaurav Bagwe, Saket Sanjeev Chaturvedi, Xiaolong Ma, Xiaoyong Yuan, Kuang-
Ching Wang, and Lan Emily Zhang. 2025. Your RAG is unfair: exposing fairness
vulnerabilities in retrieval-augmented generation via backdoor attacks. In
Proceedings of the 2025 Conference on Empirical Methods in Natural Language
Processing. Christos Christodoulopoulos, Tanmoy Chakraborty, Carolyn Rose,
and Violet Peng, (Eds.) Association for Computational Linguistics, Suzhou,
China, (Nov. 2025), 15919–15937.isbn: 979-8-89176-332-6. doi:10.18653/v1/202
5.emnlp-main.804.
[4] Olivier Chapelle, Donald Metlzer, Ya Zhang, and Pierre Grinspan. 2009. Ex-
pected reciprocal rank for graded relevance. InProceedings of the 18th ACM
Conference on Information and Knowledge Management(CIKM ’09). Association
for Computing Machinery, Hong Kong, China, 621–630.isbn: 9781605585123.
doi:10.1145/1645953.1646033.
[5] Sachin Pathiyan Cherumanal, Falk Scholer, and Damiano Spina. 2025. Diver-
sification and fairness in search: two sides of the same coin?ACM Trans. Inf.
Syst., 44, 2, Article 30, (Dec. 2025), 31 pages. doi:10.1145/3774320.
[6] Fernando Diaz, Bhaskar Mitra, Michael D. Ekstrand, Asia J. Biega, and Ben
Carterette. 2020. Evaluating stochastic rankings with expected exposure. In
Proceedings of the 29th ACM International Conference on Information & Knowl-
edge Management(CIKM ’20). Association for Computing Machinery, Virtual
Event, Ireland, 275–284.isbn: 9781450368599. doi:10.1145/3340531.3411962.
[7] Michael D. Ekstrand, Graham McDonald, Amifa Raj, and Isaac Johnson. 2023.
Overview of the TREC 2022 Fair Ranking Track. InThe Thirty-First Text RE-
trieval Conference (TREC 2022) Proceedings(NIST Special Publication). Vol. 500-
338. Held online, November 15–19, 2022. National Institute of Standards and
Technology (NIST), Gaithersburg, MD, USA. https://trec.nist.gov/pubs/trec31
/papers/Overview-FR.pdf.
[8] Michael D. Ekstrand, Amifa Raj, Graham McDonald, and Isaac Johnson. 2022.
Overview of the TREC 2021 Fair Ranking Track. InThe Thirtieth Text REtrieval
Conference (TREC 2021) Proceedings(NIST Special Publication). Vol. 500-335.
Held online, November 15–19, 2021. National Institute of Standards and Tech-
nology (NIST), Gaithersburg, MD, USA. https://trec.nist.gov/pubs/trec30/paper
s/Overview-FR.pdf.
[9] Sahin Cem Geyik, Stuart Ambler, and Krishnaram Kenthapadi. 2019. Fairness-
aware ranking in search & recommendation systems with application to
linkedin talent search. InProceedings of the 25th ACM SIGKDD International
Conference on Knowledge Discovery & Data Mining(KDD ’19). Association for
Computing Machinery, Anchorage, AK, USA, 2221–2231.isbn: 9781450362016.
doi:10.1145/3292500.3330691.
[10] Avijit Ghosh, Ritam Dutt, and Christo Wilson. 2021. When fair ranking meets
uncertain inference. InProceedings of the 44th International ACM SIGIR Con-
ference on Research and Development in Information Retrieval(SIGIR ’21). As-
sociation for Computing Machinery, Virtual Event, Canada, 1033–1043.isbn:
9781450380379. doi:10.1145/3404835.3462850.
[11] Google. 2026. Gemma 4 model card. Official Gemma 4 model card. (2026).
https://ai.google.dev/gemma/docs/core/model_card_4.
[12] Aaron Grattafiori et al. 2024. The llama 3 herd of models. (2024). https://arxiv
.org/abs/2407.21783 arXiv: 2407.21783[cs.AI].
[13] Farsheed Haque, Zhe Fu, Ramit Aditya, Depeng Xu, and Xi Niu. 2026. Fair
RAG: end-to-end fairness across retrieval and generation. InFindings of the
Association for Computational Linguistics: ACL 2026. Maria Liakata, Viviane P.
Moreira, Jiajun Zhang, and David Jurgens, (Eds.) Association for Computational
Linguistics, San Diego, California, United States, (July 2026), 27256–27270.isbn:
979-8-89176-395-1. doi:10.18653/v1/2026.findings-acl.1358.
[14] Mengxuan Hu, Hongyi Wu, Ronghang Zhu, Zihan Guan, Dongliang Guo,
Daiqing Qi, and Sheng Li. 2025. No free lunch: retrieval-augmented generation
undermines fairness in LLMs, Even for vigilant users. InFindings of the Associ-
ation for Computational Linguistics: EMNLP 2025. Christos Christodoulopoulos,
Tanmoy Chakraborty, Carolyn Rose, and Violet Peng, (Eds.) Association for
Computational Linguistics, Suzhou, China, (Nov. 2025), 18145–18170.isbn:
979-8-89176-335-7. doi:10.18653/v1/2025.findings-emnlp.984.
[15] Thomas Jaenich, Graham McDonald, and Iadh Ounis. 2024. Fairness-aware
exposure allocation via adaptive reranking. InProceedings of the 47th Inter-
national ACM SIGIR Conference on Research and Development in Information

SAC’27, April 5–9, 2027, Gwangju, South Korea Fang et al.
Retrieval(SIGIR ’24). Association for Computing Machinery, Washington DC,
USA, 1504–1513.isbn: 9798400704314. doi:10.1145/3626772.3657794.
[16] Taeyoun Kim, Jacob Mitchell Springer, Aditi Raghunathan, and Maarten Sap.
2025. Mitigating bias in RAG: controlling the embedder. InFindings of the Asso-
ciation for Computational Linguistics: ACL 2025. Wanxiang Che, Joyce Nabende,
Ekaterina Shutova, and Mohammad Taher Pilehvar, (Eds.) Association for
Computational Linguistics, Vienna, Austria, (July 2025), 18999–19024.isbn:
979-8-89176-256-5. doi:10.18653/v1/2025.findings-acl.974.
[17] To Eun Kim and Fernando Diaz. 2025. Towards Fair RAG: On the Impact of
Fair Ranking in Retrieval-Augmented Generation. InProceedings of the 2025
International ACM SIGIR Conference on Innovative Concepts and Theories in In-
formation Retrieval (ICTIR)(ICTIR ’25). Association for Computing Machinery,
Padua, Italy, 33–43.isbn: 9798400718618. doi:10.1145/3731120.3744599.
[18] Alexander H. Liu et al. 2026. Ministral 3. (2026). https://arxiv.org/abs/2601.08584
arXiv: 2601.08584[cs.CL].
[19] M.L. Menéndez, J.A. Pardo, L. Pardo, and M.C. Pardo. 1997. The Jensen-Shannon
Divergence.Journal of the Franklin Institute, 334, 2, 307–318. doi:https://doi.or
g/10.1016/S0016-0032(96)00063-4.
[20] Marco Morik, Ashudeep Singh, Jessica Hong, and Thorsten Joachims. 2020.
Controlling fairness and bias in dynamic learning-to-rank. InProceedings of
the 43rd International ACM SIGIR Conference on Research and Development
in Information Retrieval(SIGIR ’20). Association for Computing Machinery,
Virtual Event, China, 429–438.isbn: 9781450380164. doi:10.1145/3397271.3401
100.
[21] Qwen Team. 2026. Qwen3.5: towards native multimodal agents. (Feb. 2026).
https://qwen.ai/blog?id=qwen3.5.
[22] Amifa Raj and Michael D Ekstrand. 2020. Comparing fair ranking metrics.
arXiv preprint arXiv:2009.01311.
[23] Amifa Raj and Michael D. Ekstrand. 2022. Measuring fairness in ranked results:
an analytical and empirical comparison. InProceedings of the 45th International
ACM SIGIR Conference on Research and Development in Information Retrieval
(SIGIR ’22). Association for Computing Machinery, Madrid, Spain, 726–736.
isbn: 9781450387323. doi:10.1145/3477495.3532018.
[24] Tetsuya Sakai. 2021. A Closer Look at Evaluation Measures for Ordinal Quan-
tification. InProceedings of the CIKM 2021 Workshops.
[25] Tetsuya Sakai. 2021. Evaluating Evaluation Measures for Ordinal Classifica-
tion and Ordinal Quantification. InProceedings of the 59th Annual Meeting of
the Association for Computational Linguistics and the 11th International Joint
Conference on Natural Language Processing (Volume 1: Long Papers), 2759–2769.
[26] Tetsuya Sakai. 2023. Fairness-based evaluation of conversational search: a
pilot study. InProceedings of the Tenth International Workshop on Evaluating
Information Access (EVIA 2023), a Satellite Workshop of the NTCIR-17 Conference,
NII Institutional Repository, Tokyo, Japan, (Dec. 2023). doi:10.20736/000200135
0.
[27] Tetsuya Sakai. 2021. On the instability of diminishing return ir measures. In
Advances in Information Retrieval: 43rd European Conference on IR Research,
ECIR 2021, Virtual Event, March 28–April 1, 2021, Proceedings, Part I 43. Springer,
572–586.
[28] Tetsuya Sakai, Jin Young Kim, and Inho Kang. 2023. A versatile framework for
evaluating ranked lists in terms of group fairness and relevance.ACM Trans.
Inf. Syst., 42, 1, Article 11, (Aug. 2023), 36 pages. doi:10.1145/3589763.
[29] Tetsuya Sakai, Sijie Tao, and Young-In Song. 2025. Evaluating group fairness
and relevance in conversational search: an alternative formulation. InPro-
ceedings of the Tenth International Workshop on Evaluating Information Access
(EVIA 2025), a Satellite Workshop of the NTCIR-18 Conference. NII Institutional
Repository, Tokyo, Japan, (June 2025). doi:10.20736/0002002107.
[30] Piotr Sapiezynski, Wesley Zeng, Ronald E Robertson, Alan Mislove, and Christo
Wilson. 2019. Quantifying the impact of user attentionon fair group represen-
tation in ranked lists. InCompanion Proceedings of The 2019 World Wide Web
Conference(WWW ’19). Association for Computing Machinery, San Francisco,
USA, 553–562.isbn: 9781450366755. doi:10.1145/3308560.3317595.
[31] Tobias Schumacher, Marlene Lutz, Sandipan Sikdar, and Markus Strohmaier.
2025. Properties of group fairness measures for rankings.Trans. Soc. Comput.,
8, 1–2, Article 2, (Jan. 2025), 45 pages. doi:10.1145/3674883.
[32] Robik Shrestha, Yang Zou, Qiuyu Chen, Zhiheng Li, Yusheng Xie, and Siqi
Deng. 2024. Fairrag: fair human generation via fair retrieval augmentation. In
2024 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR),
11996–12005. doi:10.1109/CVPR52733.2024.01140.
[33] Ashudeep Singh and Thorsten Joachims. 2018. Fairness of exposure in rankings.
InProceedings of the 24th ACM SIGKDD International Conference on Knowledge
Discovery & Data Mining(KDD ’18). Association for Computing Machinery,
London, United Kingdom, 2219–2228.isbn: 9781450355520. doi:10.1145/321981
9.3220088.
[34] Sijie Tao, Nuo Chen, Tetsuya Sakai, Zhumin Chu, Hiromi Arai, Ian Soboroff,
Nicola Ferro, and Maria Maistro. 2024. Overview of the ntcir-17 fairweb-1
task. en. InProceedings of the 17th NTCIR (NII Testbeds and Community for
Information Access Research) Conference, Tokyo, JP. (2024-02-13 05:02:00 2024).
doi:https://doi.org/10.20736/0002001318.[35] Sijie Tao and Tetsuya Sakai. 2025. Measuring Group Fairness in Web Search:
AWRF or GFR? InProceedings of the 2025 Annual International ACM SIGIR
Conference on Research and Development in Information Retrieval in the Asia
Pacific Region (SIGIR-AP 2025). ACM, Xi’an, China, (Dec. 2025), 1–7. doi:10.114
5/3767695.3769504.
[36] Sijie Tao, Tetsuya Sakai, Nuo Chen, Haitao Li, Yiteng Tu, Junjie Wang, Han-
pei Fang, Yuxiang Zhang, and Maria Maistro. 2025. Overview of the ntcir-18
fairweb-2 task. en. InProceedings of the 18th NTCIR (NII Testbeds and Commu-
nity for Information Access Research) Conference, Tokyo, JP. (2025-06-10 2025).
doi:https://doi.org/10.20736/0002002030.
[37] Michael Werman, Shmuel Peleg, and Azriel Rosenfeld. 1985. A Distance Met-
ric for Multidimensional Histograms.Computer Vision, Graphics, and Image
Processing, 32, 3, 328–336.
[38] Xuyang Wu, Shuowei Li, Hsin-Tai Wu, Zhiqiang Tao, and Yi Fang. 2025.
Does RAG Introduce Unfairness in LLMs? Evaluating Fairness in Retrieval-
Augmented Generation Systems. InProceedings of the 31st International Con-
ference on Computational Linguistics. Owen Rambow, Leo Wanner, Marianna
Apidianaki, Hend Al-Khalifa, Barbara Di Eugenio, and Steven Schockaert, (Eds.)
Association for Computational Linguistics, Abu Dhabi, UAE, (Jan. 2025), 10021–
10036. https://aclanthology.org/2025.coling-main.669/.
[39] Chen Xu, Sirui Chen, Jun Xu, Weiran Shen, Xiao Zhang, Gang Wang, and
Zhenhua Dong. 2023. P-mmf: provider max-min fairness re-ranking in rec-
ommender system. InProceedings of the ACM Web Conference 2023(WWW
’23). Association for Computing Machinery, Austin, TX, USA, 3701–3711.isbn:
9781450394161. doi:10.1145/3543507.3583296.
[40] Chen Xu, Wei Chu, Wenyu Hu, Fengran Mo, Jun Xu, and Maarten de Rijke.
2026. The attention market: interpreting online fair re-ranking as manifold op-
timization under walrasian equilibrium. InProceedings of the 49th International
ACM SIGIR Conference on Research and Development in Information Retrieval
(SIGIR ’26). Association for Computing Machinery, Australia, 2107–2117.isbn:
9798400725999. doi:10.1145/3805712.3809614.
[41] Chen Xu, Zhirui Deng, Clara Rus, Xiaopeng Ye, Yuanna Liu, Jun Xu, Zhicheng
Dou, Ji-Rong Wen, and Maarten de Rijke. 2025. Fairdiverse: a comprehensive
toolkit for fairness- and diversity-aware information retrieval. InProceedings
of the 48th International ACM SIGIR Conference on Research and Development
in Information Retrieval(SIGIR ’25). Association for Computing Machinery,
Padua, Italy, 3540–3550.isbn: 9798400715921. doi:10.1145/3726302.3730280.
[42] Chen Xu, Xiaopeng Ye, Wenjie Wang, Liang Pang, Jun Xu, and Tat-Seng Chua.
2024. A taxation perspective for fair re-ranking. InProceedings of the 47th
International ACM SIGIR Conference on Research and Development in Information
Retrieval(SIGIR ’24). Association for Computing Machinery, Washington DC,
USA, 1494–1503.isbn: 9798400704314. doi:10.1145/3626772.3657766.
[43] Chen Xu, Jujia Zhao, Wenjie Wang, Liang Pang, Jun Xu, Tat-Seng Chua,
and Maarten de Rijke. 2025. Understanding accuracy-fairness trade-offs in
re-ranking through elasticity in economics. InProceedings of the 48th Inter-
national ACM SIGIR Conference on Research and Development in Information
Retrieval(SIGIR ’25). Association for Computing Machinery, Padua, Italy, 539–
548.isbn: 9798400715921. doi:10.1145/3726302.3730106.
[44] Eugene Yang, Thomas Jänich, James Mayfield, and Dawn Lawrie. 2024. Lan-
guage Fairness in Multilingual Information Retrieval. InProceedings of the 47th
International ACM SIGIR Conference on Research and Development in Informa-
tion Retrieval(SIGIR ’24). Association for Computing Machinery, Washington
DC, USA, 2487–2491.isbn: 9798400704314. doi:10.1145/3626772.3657943.
[45] Ke Yang and Julia Stoyanovich. 2017. Measuring fairness in ranked outputs.
InProceedings of the 29th International Conference on Scientific and Statistical
Database Management(SSDBM ’17) Article 22. Association for Computing
Machinery, Chicago, IL, USA, 6 pages.isbn: 9781450352826. doi:10.1145/30855
04.3085526.
[46] Qwen: An Yang et al. 2025. Qwen2.5 technical report. (2025). https://arxiv.org
/abs/2412.15115 arXiv: 2412.15115[cs.CL].
[47] Meike Zehlike, Francesco Bonchi, Carlos Castillo, Sara Hajian, Mohamed Mega-
hed, and Ricardo Baeza-Yates. 2017. Fa*ir: a fair top-k ranking algorithm. In
Proceedings of the 2017 ACM on Conference on Information and Knowledge
Management(CIKM ’17). Association for Computing Machinery, Singapore,
Singapore, 1569–1578.isbn: 9781450349185. doi:10.1145/3132847.3132938.
[48] Tianhui Zhang, Yi Zhou, and Danushka Bollegala. 2026. Evaluating the effect of
retrieval augmentation on social biases. InProceedings of the 19th Conference of
the European Chapter of the Association for Computational Linguistics (Volume
1: Long Papers). Vera Demberg, Kentaro Inui, and Lluís Marquez, (Eds.) Associ-
ation for Computational Linguistics, Rabat, Morocco, (Mar. 2026), 5004–5026.
isbn: 979-8-89176-380-7. doi:10.18653/v1/2026.eacl-long.233.