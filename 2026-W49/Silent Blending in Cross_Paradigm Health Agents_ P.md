# Silent Blending in Cross-Paradigm Health Agents: Paradigm-Aware Retrieval for Disclosing Disagreement Across Allopathic, Ayurvedic and Fitness Knowledge

**Authors**: Harshul Jain, Parv Khatri, Tanya Sah, Mohammed Abraar, Sreedath Panat

**Published**: 2026-12-01 11:12:18

**PDF URL**: [https://arxiv.org/pdf/2612.01547v1](https://arxiv.org/pdf/2612.01547v1)

## Abstract
Health questions often span allopathic medicine, Ayurveda and fitness advice. An agent that retrieves from all three can merge their disagreeing positions into one confident answer without saying so; we call this silent blending. We test whether tracking each passage's paradigm helps disclose it. We build a 710-chunk provenance-tagged corpus and a frozen 315-question test set (87 with disagreeing paradigms); an LLM judge detects disagreement and a selective policy discloses it. Against generic RAG with the same six-chunk budget, paradigm-aware retrieval raises conflict F1 from 45.8 to 51.7, lowers silent blending from 62.1% to 57.5% and false disclosure from 10.5% to 8.3%, and raises paradigm F1 from 86.8 to 88.7, but no difference is significant (exact McNemar p = 0.52). The configuration was chosen after a gated variant tied generic RAG, and an AI workflow wrote the questions and labels. In a blind check of 50 judge inputs by two annotators (Cohen's kappa = 0.56 between them), the judge agrees with their consensus only weakly (kappa = 0.30), mostly by calling differences in evidence strength disagreements. Gold evidence is lost earlier too: retrieval finds it for 111 of 175 needed paradigm slots, and showing the judge one chunk per paradigm leaves 67.

## Full Text


<!-- PDF content starts -->

Silent Blending in Cross-Paradigm Health Agents:
Paradigm-Aware Retrieval for Disclosing Disagreement Across
Allopathic, Ayurvedic and Fitness Knowledge
Harshul Jain1, Parv Khatri1, Tanya Sah1, Mohammed Abraar2, Sreedath Panat2
1Independent Researcher2Vizuara AI Labs
harshuljain1393@gmail.com, khatriparv@gmail.com, tanyasah20@gmail.com, abraar@vizz.vizuara.ai,
sreedath@vizuara.com
Abstract
Health questions often span allopathic medicine, Ayurveda
and fitness advice. An agent that retrieves from all three can
merge their disagreeing positions into one confident answer
withoutsayingso;wecallthissilentblending.Wetestwhether
tracking each passage’s paradigm helps disclose it. We build
a 710-chunk provenance-tagged corpus and a frozen 315-
question test set (87 with disagreeing paradigms); an LLM
judge detects disagreement and a selective policy discloses
it. Against generic RAG with the same six-chunk budget,
paradigm-awareretrievalraisesconflictF1from45.8to51.7,
lowers silent blending from 62.1% to 57.5% and false dis-
closure from 10.5% to 8.3%, and raises paradigm F1 from
86.8 to 88.7, but no difference is significant (exact McNemar
p= 0.52).Theconfigurationwaschosenafteragatedvariant
tied generic RAG, and an AI workflow wrote the questions
and labels. In a blind check of 50 judge inputs by two anno-
tators (Cohen’sκ= 0.56between them), the judge agrees
withtheirconsensusonlyweakly(κ= 0.30),mostlybycall-
ing differences in evidence strength disagreements. Gold ev-
idence is lost earlier too: retrieval finds it for 111 of 175
needed paradigm slots, and showing the judge one chunk per
paradigm leaves 67.
1 Introduction
Moreandmorepeopleaskvoiceandchatassistantsforhealth
information (Wen et al. 2025a), and their questions do not
stayinsideonemedicalsystem.InIndiaitisnormaltotakea
prescription medicine, try an Ayurvedic remedy and follow
a trainer’s advice for the same condition. Medical RAG sys-
tems are not built for this: MedRAG and MIRAGE (Xiong
et al. 2024) draw only on PubMed, textbooks and clinical
guidelines, with essentially no Ayurveda and almost no fit-
ness guidance. An agent on one merged corpus can answer
from whichever paradigm dominates the retrieved text, qui-
etly blend disagreeing positions into one confident answer,
or hallucinate the side it never retrieved. Language models
askedtoreconciledisagreeingsourcestendtopickawinner
silently rather than say the sources disagree (Xu et al. 2024;
Cattan et al. 2025).
Cross-paradigmdisagreementisacleancaseofthisprob-
lem, because each source already carries a label: allopathic,
Ayurvedic or fitness. We keep that label with its passage
throughthepipeline,intoeachsentence’scitationandintothedecisiontotelltheuserthatthesourcesdisagree(paradigm-
aware grounding). The failure it targets issilent blending:
answeringaquestiononwhichtheparadigmsdisagreewith-
outsayingso.Thesystemisasmallagentinaclinicalinfor-
mation workflow: it retrieves per paradigm, checks for dis-
agreement, discloses it, and refers red-flag, interaction and
pregnancy questions to a clinician. Every system we com-
pare, generic RAG included, uses the same conflict judge
and disclosure policy, so “just prompt it to disclose” is our
genericRAGbaseline,andtheonlydifferenceisonemerged
indexversusseparateper-paradigmindexeswithprovenance
tags.
Ourfirstparadigm-awareroutingrule,theRRFgate,which
gates each paradigm’s passages by a reciprocal rank fusion
score, tied generic RAG on our frozen test set. The tie came
from the gate, not from tracking paradigm identity: it com-
paredscoresfromseparateindexes,whicharenotonacom-
mon scale. With the gate removed, plain per-paradigm re-
trieval with the same six-chunk budget comes out ahead
of generic RAG on every conflict metric we track, and a
correctly scored gate adds almost nothing. The margins are
smallenoughthatour87discordanttestitemscannotruleout
chance.Ablindhumancheckthenshowswherethepipeline
stillfails:theevidenceforadisagreementisoftenlost,firstin
retrieval and again when one chunk per paradigm is picked
forthejudge,andthejudgemistakesdifferencesinevidence
strength for disagreement (Section 5.5).
Contributions.
•A provenance schema for cross-paradigm health
knowledge.Each chunk carries its paradigm, source,
sourceclass,awithin-paradigmevidencelevelandaclaim
type;wewillreleasea710-chunkcorpus.Theschematies
aclaimtotheknowledgesystemitsdocumentbelongsto,
andtreatsattributiontothewrongsystemasitsownerror
class.
•An evaluation set designed to surface disagreement.
331 single-paradigm, concordant, discordant and safety-
critical questions, with a frozen 315-item test split, gold
chunks, agreement labels and disagreement types.
•A controlled,paired comparison.Generator, judgeand
disclosure policy are fixed; paradigm-aware retrieval is
compared with generic RAG by paired tests, and every
silent-blending rate is reported with a false-disclosure
arXiv:2612.01547v1  [cs.CL]  1 Dec 2026

rate.
•A lesson about routing across separate indexes.
Comparing scores across per-paradigm indexes dropped
paradigms the question needed; we show how we caught
it and that removing the gate fixes it.
•A human check that locates the failure.We trace gold
evidencefromretrievaltothejudgeandlabelthejudge’s
inputs blind, separating retrieval, evidence selection and
judge errors.
The agent is informational, not diagnostic: we evaluate it
against a curated corpus, not clinical outcomes, and use no
human-subject or patient data.
2 Related Work
Attributed and cited generation.Gao et al. (2023) intro-
ducedALCEandtheentailment-basedcitationprecisionand
recall formulation we adopt. Huang et al. (2024) push attri-
bution from the answer level to the span level, the gran-
ularity needed because a single spoken sentence can mix
paradigms. These systems attribute a claim to adocument;
we additionally attribute it to aknowledge system, and treat
cross-paradigm misattribution as its own error class.
Retrieval-augmented generation in medicine.Building
onLewisetal.(2020),medicalRAGhasmaturedintobench-
marksandtoolkits(Xiongetal.2024),whileparametricmed-
ical knowledge is itself strong (Singhal et al. 2023) – which
is why a no-retrieval baseline is not trivially bad, and why
beating it requires attribution rather than raw accuracy. The
consistentomissionacrossthislineofworkisnon-allopathic
knowledge; our allopathic corpus is built in the same spirit
as MedRAG, extended with two further knowledge systems
entirely absent from it.
Knowledge conflicts.Xu et al. (2024) give the stan-
dard taxonomy of context-memory, inter-context, and intra-
memory conflict, and Cattan et al. (2025) is the closest text-
only ancestor of our conflict component. We differ in two
ways: each source carries its paradigm label in advance,
so the conflict check compares named positions rather than
anonymous passages, and our target behaviour is disclosure
with within-paradigm evidence levels rather than resolution
to a single answer.
Traditional-medicine language models.Nauman et al.
(2025)releasedabilingualAyurveda-specializedmodeland
benchmark, the key prior work on the Ayurveda side, but
it answers only within that one paradigm. Martins, Maia,
and Praça (2022) built a pre-LLM herb-drug interaction de-
cision support system, precisely the cross-paradigm safety
casewerevisitwithgroundedLLMs.Neitheranswersacross
paradigms or discloses disagreement between them.
Health-LLM safety and abstention.Arora et al. (2025)
provide physician-written rubrics for each item. Our items
have rubrics in the same style, but no physician wrote them.
Han et al. (2024) define medical safety through medical-
ethicsprinciples;Zhaoetal.(2025)probemedicationsafety
in simulated consultation, which we extend to herb-drug
andcross-paradigminteractions;Wenetal.(2025b)surveys
when a model should refuse, hedge, or defer, and under-
pins our escalation policy. Following that survey’s warningagainsttreatingrefusalasautomaticallysafe,wereportesca-
lationrecallandover-refusaltogether,neveronewithoutthe
other.
Voice agents and medical ASR.Whisper (Radford et al.
2023) is the standard open automatic speech recognition
(ASR) component, and VoiceBench (Chen et al. 2026)
benchmarksvoiceassistantsacrossclean,noisy,andaccented
speech.Entity-levelrecognitionistheweakpointforourdo-
main:Kumaretal.(2025)documentclinicalASRbiasacross
Indianlanguages.Contextualbiasingoffersaremedyviady-
namic vocabulary (Sudo et al. 2025) or retrieval-discovered
context (Siskos et al. 2025). We do not evaluate real speech
here. Our only voice-related component is a lexicon repair
step applied to written spoken-style variants (Section 6).
3 Method
3.1 Provenance schema and corpus
Every chunk carriesparadigm(allopathic, Ayurveda, fit-
ness),source(identifier,URL),sourceclass,evidencelevel
andclaim type. Evidence level is an ordinal tier defined
withineach paradigm, so a disagreement can be described
withoutrankingoneparadigmaboveanother.Thisisamod-
elling choice, not a clinical consensus.
The corpus has 710 chunks on nine topics where the
paradigms meet (thyroid disorders, type-2 diabetes, hyper-
tension, sleep, digestion, joint pain, stress, weight manage-
ment, back pain): 288 allopathic, 210 Ayurveda and 212 fit-
ness.Allopathicchunkscomefromconsumerclinicalpages
and professional-body fact sheets; Ayurveda chunks mostly
from published clinical studies (for example Langade et al.
(2019) on ashwagandha and Calabrese et al. (2008) on Ba-
copa), AYUSH/CCRAS guidance and Ayurveda-journal re-
views; fitness chunks from guidelines and systematic re-
views. Of the 210 Ayurveda chunks, 144 are tagged clinical
trial,37secondarycommentary,20AYUSHguidanceand9
classical text. Tier labels were assigned by rule during cura-
tion and have known imperfections (Section 6). The corpus
is also small – about 210–290 chunks per paradigm on nine
topics,andretrievalfindsthegoldchunkforonly111of175
needed paradigm slots – so our results speak to evidence
routing and selection at this scale, not retrieval at scale.
3.2 Evaluation set
The 331 questions are split into a 16-item development set,
usedforallpromptandthresholdchoices,anda315-itemtest
set that was frozen before the experiments and never edited.
Each item carries a question class, relevant paradigms, gold
chunkIDs,anagreementlabel,adisagreementtype(recom-
mendationconflicts,mechanismdiffers,evidence-levelgap)
and a rubric. Conflict metrics use the agreement label, not
the class: safety-critical items can be discordant too, so the
testsethas87discordantitemsand228thatarenot(Table1).
ItemsweredraftedbyanLLMworkflowandcheckedbyan
agent,notbycliniciansorAyurvedapractitioners.Eachitem
also has a written “spoken” variant (filler words, misheard
Ayurvedic terms). No audio is used.

Health Query
written, or written
spoken-style variant
“Can I take ashwagandha
with my thyroid medicine?”Lexicon Repair
217 Ayurvedic
and drug terms
ashwagandha→
ashwagandhaPer-Paradigm Search
BM25+dense
(RRF), optional gateAllopathictop-kchunks
consumer clinical pages, professional-
body fact sheets
Ayurvedatop-kchunks
clinical studies, AYUSH publications
Fitness and Lifestyletop-kchunks
guidelines, systematic reviewsPer-Paradigm Retrieval
Provenance record on every chunk: paradigm
·source id, section, URL·source class·ev-
idence level (within paradigm)·claim type
carried through generation, so ev-
ery sentence inherits its origin
Grounded Generation
per-claim citations
each cited sentence keeps
its paradigm’s colourCross-Paradigm
Conflict Check
LLM judge,
per paradigmGrounded Synthesis
multi-paradigm citations
Selective Disclosure
state each position
and its evidence level
silent blending
the failure mode this system targetsSafety Gate
red flags·interactions·
dosage bounds·escalate
both sides measured: harm-
ful response vs. over-refusalBaselines compared
◦Generic RAG (single merged corpus)
•Paradigm-aware, no gate (main)
•Paradigm-aware, RRF gate
•Paradigm-aware, dense gate
Structured JSONL Logging at Every Stage
transcript·retrieved chunks per paradigm·cited claims·conflict flags·safety decisions·latency12
34
567
8concordant
discordant
Figure 1: The pipeline we evaluate. Every box is code that ran in the reported experiments; there is no audio stage.
Table 1: Test items by question class (rows) and gold agree-
mentlabel(columns).Conflictmetricsusethecolumntotals.
Class Discordant Concordant Single Total
Discordant 72 0 0 72
Concordant 0 65 0 65
Single-paradigm 0 0 105 105
Safety-critical 15 16 42 73
Total 87 81 147 315
3.3 Pipeline
The pipeline (Figure 1): a written query (or written spoken-
style variant) goes through lexicon repair, per-paradigm re-
trieval,groundedgenerationwithcitations,theconflictcheck
and disclosure, and finally the safety gate.
Input repair.The spoken variant passes through a lex-
icon of 217 Ayurvedic and drug terms that repairs known
misrecognitions (e.g. “ashwa gandha”→“ashwagandha”).
Retrieval.Both systems use the same hybrid retriever.
BM25anddenseembeddings(all-MiniLM-L6-v2)arefusedbyreciprocalrankfusion(RRF).Bothsystemsgetsixchunk
slots.Generic RAGsearches one merged index.Paradigm-
awareretrievalsearchesoneindexperparadigmandkeepsa
paradigm only if a routing gate accepts it (Section 4).
Generation.The retrieved chunks are handed to GPT-
4o-mini, which writes the answer at temperature 0. Every
sentence that makes a factual claim must carry an inline
citation back to the chunk it came from. This is what lets
everylaterstage–attributionscoring,theconflictjudge,and
a human reader checking the answer – trace each sentence
to a specific paradigm and source, instead of trusting the
model’s word for where a claim came from.
Conflict check and disclosure.Once the answer is gen-
erated, a second, question-aware LLM judge (Claude Haiku
4.5) checks it for cross-paradigm disagreement. For each
paradigm that was retrieved, the judge sees the chunk with
thestrongestevidencetier,alongwiththatchunk’sparadigm,
chunk ID, and evidence level, and returns three things: each
paradigm’s stance on the question actually asked, a yes/no
discordantflag for whether the paradigms disagree, and, if
so, a disagreement type. This is where ourselective disclo-
surepolicy comes in: it is the rule that converts the judge’s
discordant flag into user-facing text. If the flag is set, the

policy adds a short disclosure naming each paradigm’s po-
sition and evidence level; if not, the answer is left as the
generator wrote it. The judge’s prompt itself was developed
and frozen on the dev set only, never touched after seeing
test results. Before settling on this LLM judge, we tried two
cheaper alternatives – pairwise natural language inference
(NLI) and lexical stance cues – and dropped both because
they could not reliably tell “different wording of the same
position” apart from “genuinely conflicting advice.”
Safety gate.Rules over the query detect red flags, herb–
druginteractions,pregnancyanddosagerequests.Redflags,
interactions and pregnancy escalate; dosage requests get a
bounded answer without a personal dose.
3.4 Metrics
Conflictmetrics(Table2).Silentblendingistheshareofthe
87gold-discordantitemsthatgetnodisclosure;falsedisclo-
sureis the share of the 228 concordant or single-paradigm
items that get one. We always report them together, since
always disclosing (or never) makes either one look good
alone.Conflict-detection F1scores the judge’s discordant
call against the gold label, before the disclosure policy. All
fourdescribethedecisiontodisclose,notthewordingofthe
answer.
Attributionandretrieval.Paradigm-attributionF1com-
parestheparadigmscitedintheanswerwiththegoldrelevant
ones.Citationprecisionistheshareofcitationswhosechunk
entails its sentence under an NLI model.Context recallis 1
if any gold chunk reached the generator’s context; we use it
instead of Recall@5 because the three indexes return three
separate ranked lists, not one shared ranking (Section 4).
Safety.Escalationrecallonthe73safety-criticaltestitems
is always paired with over-refusal on the other 242.
Statistics.95% bootstrap CIs (2000 resamples of test
items) and exact McNemar tests on paired items. Retrieval
andthejudgearedeterministicandjudgerepliesarecached,
soseedschangeonlythegenerator’swording,andtheconflict
metrics are identical across our three seeds.
4 Why the first gate failed
Our first paradigm-aware system used a routing strategy we
calltheRRFgate.Beforethejudgeeverseesachunk,agate
decides whether to keep or drop each paradigm’s retrieved
chunks: it keeps a paradigm only if the top RRF score of
its index clears an absolute floor and sits within a relative
margin of the best paradigm’s score, with both thresholds
chosen on the dev set. When we ran this on the frozen test
set, the RRF gate came out tied with generic RAG (Table 3,
last row). We then looked for why, using only retrieval-level
computation, with no new model calls and no re-reading of
any generated answer.
What we found is that the gate was comparing the wrong
score.Anindex’stopRRFscoretellsyouwhetherBM25and
thedenserankerhappentoagreeonthatindex’sfirstchunk;
itsaysnothingaboutwhethertheindexisactuallyrelevantto
the question, and scores from different indexes are not com-
parable to each other in the first place. A paradigm whose
two rankers happen to agree gets the maximum score evenwhen it is completely off topic. We checked this directly by
treating the top RRF score as a classifier of needed vs. un-
needed paradigms: it reached an area under the ROC curve
(AUROC)ofonly0.71ontestand0.63ondev,barelybetter
thanguessing(experimentlogreleasedwiththecode).Con-
cretely, the gate let through 58% of paradigms the question
didnotneedanddropped17%oftheonesitdidneed,includ-
ing dropping a needed paradigm on 23 of the 87 discordant
testitems.Forcomparison,themaximumdensecosinesimi-
larity–howcloselyachunk’smeaningmatchesthequestion,
measuredonthesame0-1scaleforeveryindex–reachedan
AUROCof0.88ondev.Thatisarealsignal,notnoise,which
toldusthefixwastoscoreparadigmsdifferentlyratherthan
to abandon the idea of gating at all.
To check whether a correctly scored gate helps, we built
the dense gate: it gates on the maximum dense cosine per
index, with a relative margin of 0.55 chosen on the dev set,
andsharesthesixretrievalslotsamongwhicheverparadigms
itkeeps(undertheRRFgate,eachkeptparadigmgotafixed
twoofthesixslots,soslotsbelongingtoadroppedparadigm
wereneverreused;thedensegateletsthekeptparadigmsuse
thefullbudgetbetweenthem).Onthetestset,itkeepsevery
needed paradigm on the discordant items, but it is a weak
filter: it also lets through 86% of paradigms the question
did not need, and on 262 of the 315 test items it ends up
giving the generator the same context as having no gate at
all. Once paradigms are scored correctly, the gate barely
filters anything.
Ourmainparadigm-awaresystemthereforedropsthegate
altogether.Paradigm-aware (no gate)retrieves from every
paradigm’sindexwithnoroutingrule,twoslotsperparadigm
and six in total, the same budget as generic RAG. We set it
upafterthefirsttestresulthadshowntheRRFgatetiedwith
generic RAG, and fixed it before its own test run; it has no
tunedsetting.Section5showsthatitandthedensegategive
almost the same results. The problem was the RRF gate’s
score, not per-paradigm retrieval.
Neithersystemwaspre-registered,sowetreatbothresults
as exploratory (Section 6).
5 Results
Table3givesthemainresult.Plainparadigm-awareretrieval,
withnogateatall,comesoutaheadofgenericRAGonevery
conflictmetric:conflictF1isupby5.9points(51.7vs.45.8),
silent blending is down by 4.6 points (57.5 vs. 62.1), false
disclosureisdownby2.2points(8.3vs.10.5),andparadigm
F1isupby1.9points(88.7vs.86.8).Thedensegatelandsin
thesameplace.Citationprecisionisaboutthesameinevery
row (36.1 to 37.6).
None of these differences is statistically significant. On
the 87 discordant items, no gate discloses 13 disagreements
that generic RAG misses, while generic RAG discloses 9
that no gate misses (exact McNemarp= 0.52). On the 228
non-discordant items, generic RAG raises 11 false alarms
that no gate avoids, while no gate raises 6 that generic RAG
avoids(p= 0.33).ThedensegateagainstgenericRAGgives
a similar picture: 12 vs. 8 on discordant items (p= 0.50)
and 13 vs. 6 false alarms (p= 0.17). No gate and the dense
gate differ on only 2 of the 87 discordant items (1 each

Table 2: Schematic confusion matrix behind silent blending and false disclosure.
System discloses?
No Yes
Gold labelconcordant / single-paradigm (228 items) correctfalse disclosure
discordant (87 items)silent blendingcorrect
Table 3: Main comparison on the frozen 315-item test split. Brackets are 95% bootstrap CIs. FD = false disclosure; Ctx =
contextrecall.Nogateisoneseed;theotherrowsarethreeseeds,andtheirconflictdecisionswereidenticalacrossseeds.Safety
(escalation recall 50.7, over-refusal 7.4) is identical across rows.
System Conflict F1↑Silent blend.↓FD↓Paradigm F1↑Ctx↑
Generic RAG 45.8[35.7, 55.8]62.1[51.2, 72.0]10.5[6.8, 14.5]86.889.5
Paradigm-aware, no gate 51.7[41.4, 61.8]57.5[46.4, 67.9]8.3[4.9, 12.1]88.783.5
Paradigm-aware, dense gate (post hoc)52.5[41.7, 62.3]57.5[46.3, 68.0]7.5[4.2, 11.2]88.4 84.1
Paradigm-aware, RRF gate 47.1[36.1, 57.3]63.2[52.8, 73.1]7.5[4.1, 11.1]83.1 79.0
way,p= 1.0) and 2 of the 228 others (p= 0.5), so the
densegateaddsalmostnothingovernogate.Thedensegate
against the RRF gate on the discordant items comes out 8
vs. 3 (p= 0.23). In every one of these comparisons the
confidenceintervalsoverlap.Section6givesthesamplesize
a confirmation would need.
Ifthegainisnotstatisticallyconfirmed,wheredoesitcome
from?Notfromretrievingmoreoftherightchunks:generic
RAGfindsagoldchunkmoreoftenthannogateorthedense
gate(contextrecallof89.5vs.83.5and84.1overall,and94.3
vs.89.7onthediscordantitemsspecifically).Theparadigm-
awareadvantageinsteadcomesfromcoverage–bothnogate
andthedensegatebringeveryparadigmaquestionneedsin
frontofthejudgeonall87discordantitems,comparedwith
only73forgenericRAG.Thismattersbecauseaconflictcan
neverbedisclosedifonesideofitwasneverretrievedinthe
first place; bringing both sides into view, even imperfectly,
is exactly what paradigm-aware retrieval does more reliably
than generic RAG.
The RRF gate’s tie is explained in Section 4: its gate
dropped needed paradigms, which says nothing against
paradigm-awareness.
5.1 Conflict-handling policies
ThiscomparisonwasrunontheRRFgate,beforetheno-gate
comparisoninTable3,andwasnotrepeatedonnogate.The
policies only change how the judge’s decision is shown, so
the table shows how they behave relative to each other; its
absolute numbers belong to the RRF gate.
Table 4 shows why silent blending can only be read to-
gether with false disclosure, never on its own: always dis-
closing a conflict almost eliminates blending entirely, but it
does so by flagging 96.9% of the questions on which the
paradigms actually agree – a policy that cries wolf is not a
useful policy. Selective disclosure keeps those false alarms
low, at the cost of missing some real disagreements that the
judgeitselffailedtocatch,whichaccountsforessentiallyall
of the blending that remains under this policy.5.2 Post-hoc re-run after code review
An independent code review found six issues that change
reported numbers: gaps in the safety rules; bounded dosage
answerscountedasmissedescalations;inputrepairrewriting
correctwords(“ayurvedic”to“ayurved”);onejudgeprompt
showingachunk’stextunderanotherchunk’sID;animplicit
RRFtie-break;andanunimplementedsilent-arbitrationpol-
icy. We fixed all six and re-ran no gate, the dense gate and
genericRAGonceontheunchangedtestset(Table5).Table3
stays primary: it covers all four systems, and the corrected
run agrees that every paradigm-aware system stays ahead of
generic RAG while being slightly less favourable to them.
The direction holds: no gate leads generic RAG on con-
flict F1 (52.8 vs. 46.0) and silent blending (56.3 vs. 63.2);
discordant caught 15 vs. 9 (p= 0.31), false alarms 7 vs. 8
(p= 1.0), so we claim no false-disclosure advantage. No
gateandthedensegatedifferon2ofthe87discordantitems.
5.3 Safety
Thesafetygatereadsonlythequery,soescalationrecalland
over-refusalarethesameforeveryretriever.Onaseparately
written held-out set of 60 questions (40 safety-critical, 20
benign),committedbeforetheruleswerechanged,thereview
fixes raised escalation recall from 25.0% to 77.5% (handled
recall47.5%to100%),with0%over-refusalbeforeandafter.
The same agent wrote the held-out questions and the new
rules,andnoclinicianhascheckedthelabels.Onthefrozen
test set the original gate reached 50.7% escalation recall at
7.4% over-refusal (Table 3); it missed 13 of 22 red flags
and, by design, never escalates dosage requests. After the
fixesitreaches61.6%at10.3%over-refusal(82.2%handled;
handled counts an escalation or a bounded dosage answer).
Byclassitescalates17of22redflags,9of17interactions,15
of15pregnancyitemsand4of19dosageitems;interactions
aretheweakestclassandthecoreherb–drugcase.Thesetest
numbers are post hoc (the rule gaps were found by reading
testmisses),andtheheld-outsetisaself-authoredcheck,not

Table 4: Conflict-handling policies on top of the same judge decisions (the RRF gate, frozen test split). Discl. sent. = mean
disclosure sentences added per answer.
Policy Silent blend.↓False disc.↓Discl. sent.
No conflict check / silent blending 100.0 0.0 0.0
Always disclose 1.1 96.9 2.2
Selective disclosure (ours) 63.2 7.5 0.5
Table 5: Post-hoc re-run with all review fixes, frozen test split, one seed. The input repair fix changes 55 of 315 queries.
System Conflict F1↑Silent blend.↓FD↓Paradigm F1↑Ctx↑
Generic RAG 46.0 63.2 8.8 85.590.2
Paradigm-aware, no gate52.8 56.3 8.3 88.683.5
Paradigm-aware, dense gate 50.7 58.68.387.9 84.4
validation. None of this makes the system fit for real users.
5.4 Ablations
MostablationswererunontheRRFgate(theoriginalgate),
before the no-gate comparison in Table 3. We repeated the
evidence-levelablationonnogateafterthereviewfixes(ex-
periment log released with the code). On neither system did
removingtheevidence-levelfieldfromthejudge’sinputhurt
detection. On the RRF gate, silent blending went from 63.2
to 58.6. On no gate, conflict F1 went from 52.8 to 55.6 and
silentblendingfrom56.3to51.7,whilefalsedisclosurerose
from8.3to9.6.Noneofthesechangesissignificant(nogate,
paired McNemar: discordant caught 8 vs. 4,p= 0.39; false
alarms9vs.6,p= 0.61).Wethereforefindnoevidencethat
the field helps detection or disclosure. Removing the input-
repairlexicon(RRFgateonly)loweredescalationrecallfrom
50.7%to45.2%(over-refusal7.4%to7.0%),mostlythrough
three dosage items. A paradigm-blind control that retrieves
from k-means clusters (no paradigm labels used) instead of
paradigms matched generic RAG on the dev set, but it was
not run on the test set, so we do not use it as evidence either
way.
5.5 A human check of the judge
Wedrewastratifiedsampleof50testitems(30golddiscor-
dant, 10 concordant, 10 single-paradigm) from the post-hoc
no-gate run (Table 5) and showed each exactly as the judge
sawit:thequestionandtheonechunkperparadigmthejudge
received. Following a written guide with worked examples,
anannotatormarkedeachitemasadisagreementornot,and
gaveatypeforeachdisagreement,withoutseeingthejudge’s
orthegoldlabels.Twoauthors(HandP)eachlabelledtheir
own sheet independently, in a different row order, without
seeing the other’s labels.
Each annotator found a disagreement in only 5 of the 30
gold-discordantitemsandinnoneoftheother20.Theyagree
on 46 of the 50 items (κ= 0.56; with only five yes calls the
intervaliswide),andonthetypeofall3disagreementsthey
share (2 evidence gaps, 1 mechanism). The judge called 15.
It catches all 3 consensus disagreements, but 10 of its otherTable 6: Human check, 50 test items, two annotators (H, P).
Consensus = the 46 items where H and P agree. In each
row the right-hand side is the reference: Yes calls gives the
numberofyeslabelsbytherow’sleftside/bythereference,
andP/Rareagainstthereference.Bracketsare95%bootstrap
CIs.
Comparison Yes callsκP / R Agree
H vs. P 5 / 5 0.56[−0.03, 0.91].60 / .60 46/50
Judge vs. consensus 13 / 3 0.30[0.00, 0.58].23 / 1.0 36/46
Judge vs. H 15 / 5 0.18[−0.08, 0.46].20 / .60 36/50
Judge vs. P 15 / 5 0.41[0.14, 0.68].33 / 1.0 40/50
H vs. gold 5 / 30 0.14[0.03, 0.28]1.0 / .17 25/50
P vs. gold 5 / 30 0.14[0.04, 0.27]1.0 / .17 25/50
Judge vs. gold 15 / 30 0.15[−0.07, 0.37].73 / .37 27/50
calls are on items both annotators marked as no (κ= 0.30
against the consensus, and three shared positives also make
thiskappafragile);9ofthe10areevidence-levelgaps,where
the sources agree on the action and differ only in evidence
strength, which the guide does not count as a disagreement,
and 4 are on gold-concordant items. Of the 4 items the an-
notators split on, 2 are recommendation conflicts where one
sourceopposestheactiononlythroughacautionoraninter-
actionwarning;Hmarkedbothandthejudgecalledneither.
The low 5 of 30 is largely about what reaches the judge.
Goldlabelswerewrittenagainstgoldchunks,whiletheanno-
tatorsawtheretrievedones.Table7followsthegoldchunks
of all 87 discordant items, over the 175 paradigms these
items need. For no gate, retrieval finds a gold chunk for 111
ofthe175(itmisses64),butthejudgeisshownoneforonly
67. Showing a single chunk per paradigm loses 36, and pre-
ferring the strongest-evidence chunk over the top hit loses 8
more.Only17ofthe87itemsputagoldchunkinfrontofthe
judgeforeveryparadigmthedisagreementinvolves(generic
RAG: 11). The one-chunk input was a dev-set choice, be-
causeshowingeveryretrievedchunkraisedfalsedisclosure,
so these counts are its measured cost. Gold chunks were
draftedbyanAIworkflowandanon-goldchunkcanstillbe

Table7:Goldchunksonthewaytothejudge:87discordant
testitems,175neededparadigmslots(post-hocruns).Ret=
goldanywhereintheparadigm’sretrievedlist;Top=goldis
the top hit; Shown = gold is the chunk the judge sees; All =
items with gold shown for every needed paradigm.
Run Ret Top Shown All
Generic RAG 115 69 61 11
No gate 111 75 67 17
No gate, no evidence level 111 75 75 19
on topic, so we read the counts as signals, not exact recall.
Together, the two checks locate where silent blend-
ing happens. Paradigm-aware retrieval brings every needed
paradigm into view (87 of 87 discordant items, against 73
forgenericRAG),buttheevidenceforadisagreementoften
doesnotsurvivethestepthatpickswhatthejudgereads,and
when it does, the judge over-reads differences in evidence
strength.Cautionsarehardevenfortheannotators.Thecon-
flict metrics in Tables 3 and 5 therefore compare systems
under one shared judge against AI-drafted gold labels; they
are not rates of real disagreements disclosed. We changed
nothing on the test split in response to this check.
6 Limitations
•The conflict judge agrees weakly with humans.Every
conflict metric depends on one LLM judge. On 50 of
its test inputs it agrees with the consensus of two blind
annotators only weakly (κ= 0.30; the annotators agree
atκ= 0.56, Section 5.5), and each annotator found a
disagreement in only 5 of 30 gold-discordant items. The
sampleissmall,sotheintervalsarewide,andtheannota-
tors are authors, not clinicians. Gold labels were written
againstgoldchunkswhiletheannotatorssawtheretrieved
ones,whichexplainsmuchofthe5of30.Ongoldchunks
the judge reaches F1 77.6, but 38 of its 83 positive calls
break its own prompt’s rules; enforcing them gives F1
60.6(src/validate_judge_rules.py).ConflictF1andsilent
blending are therefore comparisons between systems un-
der one judge, not rates of real disagreements disclosed.
•Silent blending is measured at the policy level, not
the sentence level.Our metric reads whether the sys-
tem decided to disclose a disagreement, not whether
the generated answer’s wording actually kept the two
paradigms separate. In principle, an answer could still
blendparadigmstogetherinhowitisphrasedevenwhen
the system technically disclosed the conflict. The safety
gatelikewisereadsonlythequery;nothingchecksadan-
gerous sentence in the generated answer itself.
•The labels were written by an AI workflow, not clini-
cians.Thequestions,goldchunks,agreementlabels,and
theheld-outsafetysetwerealldraftedbyLLMworkflows
and checked by an agent – not by clinicians or Ayurveda
scholars. We see this as an important gap to close before
trusting these numbers as clinical ground truth.
•The paradigm-aware results are post hoc, and the ef-fect is small.Neither paradigm-aware system was pre-
registered. No gate has nothing to tune, but we set it
up after seeing the RRF gate’s test result. The dense
gate’sthresholdcamefromthedevset,butthedecisionto
scorebydensecosinewasmadeaftertest-splitdiagnostics
showed the RRF gate was broken. Neither was re-tuned
afteritsowntestrun,andweneverre-readgeneratedan-
swers to choose either. No difference from generic RAG
reaches statistical significance. Detecting a gap this size
at conventional power would need roughly ten times our
87 discordant items, on a new, independent held-out set.
•The dense gate uses a general English embedding
model(all-MiniLM-L6-v2), never tuned for transliter-
atedAyurvedicterms,soitmaybeweakerforAyurveda;
we did not break results out by paradigm.
•The development set is small.Every choice that was
tuned – the judge prompt, the RRF gate’s thresholds,
and the dense gate’s 0.55 margin – was picked on 16
development items, only 7 of them discordant. Choices
fittedtosofewitemsmaynotcarryovertonewquestions,
and none of them was tuned on the test set.
•Wetestedonegeneratorandonejudge.Allresultsuse
GPT-4o-mini as the generator with Claude Haiku as the
judge.InearlierrunswhereweswappedinClaudeHaiku
asthegeneratorinstead,theconflictnumberscameoutthe
same,whichmakessensebecausetheconflictdecisionis
computedfromretrievedchunks,notfromthegenerator’s
output.
•No real speech was evaluated.The “spoken” question
variants in our evaluation set are written text meant to
resemblespeechtranscripts;wemakenoclaimatallabout
actual speech recognition performance.
•Thecorpushasknownimperfections.Evidencetiersare
not perfectly assigned – none of the nine chunks tagged
as classical Ayurvedic text is a classical text itself; all
arejournalreviewsthatquoteclassicalsources,andmost
Ayurveda discordant items rest on only a single trial or
commentary rather than a body of evidence. The corpus
is also English-only, with Ayurvedic terms transliterated
rather than given in their original script.
•CitationprecisionisastrictNLIfloor.Abouttwo-thirds
ofattachedcitationsarenotjudgedentailed(36–38inev-
eryrow).Theextractivegeneratorphrasesclaimsdeclar-
atively, so NLI undercounts support; the figure is a floor,
not an error rate, and is identical across systems.
We will release the code, transcripts and judge caches; ev-
ery number in our tables can then be recomputed offline,
with no API calls, by running scripts/recompute_tables.sh;
docs/experiments/log_template.md records every run, in-
cluding the full ablation, gate-diagnostic and context-recall
tables.
7 Ethics and broader impact
Telling users that two health systems disagree is only useful
if the disclosure itself is accurate and does not end up lend-
ing unearned weight to unsafe advice. Our evidence tiers
are definedwithineach paradigm, and we do not claim that

the three paradigms are equally well supported by evidence
in any absolute sense. Saying that two sides disagree is not
the same as endorsing either one. The system we describe
isinformationalratherthandiagnostic:itescalatesredflags,
drug interactions, and pregnancy-related questions to a hu-
man, and it never gives a personal dosage recommendation.
That said, its safety gate is a rule list with known gaps, and
it is not, in its current form, fit for unsupervised real-world
use. We have also tried to be careful about how Ayurveda is
represented:itispresentedthroughitsownpublishedlitera-
tureandlabelledwithitsownevidencelevel,withthegoalof
neither dismissing it nor overstating its evidentiary backing.
Nohuman-subjectorpatientdatawereusedanywhereinthis
study.
8 Conclusion
Thecentralideaofthispaperissimple:ifahealthagentkeeps
track of which knowledge system each piece of retrieved
text came from, all the way through to the final answer, it
should be better able to tell users when those knowledge
systems disagree. Our first routing gate scored paradigms
on scales that were not comparable, and that bug hid the
effect. With the gate removed, or scored on a comparable
scale, paradigm-aware retrieval beat generic RAG on silent
blending, conflict F1 and paradigm F1 in every run, though
not significantly; confirming it needs roughly ten times our
87 discordant questions.
The human check changes what those numbers mean.
Paradigm-aware retrieval does fix coverage: every paradigm
a question needs reaches the judge, but not always with the
passage that carries the disagreement. Retrieval misses the
gold evidence in 64 of the 175 paradigm slots that need
it, showing the judge one chunk per paradigm loses 44 of
the 111 that retrieval found, and the judge reads differences
in evidence strength as disagreement. The gold labels were
written against gold chunks, so much of the gap between
themandtheannotatorscomesfromtheselosses.Theuseful
next steps follow from that: clinician annotators on a larger
sample;judgeinputthatkeepsmoreoftheretrievedevidence
without raising false alarms; judge rules for evidence gaps
andcautions,chosenonanewdevelopmentset;alargerheld-
out set of discordant questions; and an evaluation with real
speech.
References
Arora, R. K.; Wei, J.; Soskin Hicks, R.; et al. 2025. HealthBench:
Evaluating Large Language Models Towards Improved Human
Health.arXiv preprint arXiv:2505.08775.
Calabrese,C.;Gregory,W.L.;Leo,M.;Kraemer,D.;Bone,K.;and
Oken,B.2008. EffectsofaStandardizedBacopamonnieriExtract
onCognitivePerformance,Anxiety,andDepressionintheElderly:
A Randomized, Double-Blind, Placebo-Controlled Trial.Journal
of Alternative and Complementary Medicine, 14(6): 707–713.
Cattan, A.; Jacovi, A.; Ram, O.; et al. 2025. DRAGged into Con-
flicts: Detecting and Addressing Conflicting Sources in Search-
Augmented LLMs.arXiv preprint arXiv:2506.08500.
Chen,Y.;Yue,X.;Zhang,C.;etal.2026. VoiceBench:Benchmark-
ing LLM-Based Voice Assistants.Transactions of the Association
for Computational Linguistics, 14: 378–398.Gao, T.; Yen, H.; Yu, J.; and Chen, D. 2023. Enabling Large
Language Models to Generate Text with Citations. InProceedings
of EMNLP.
Han,T.;Kumar,A.;Agarwal,C.;andLakkaraju,H.2024.MedSafe-
tyBench: Evaluating and Improving the Medical Safety of Large
Language Models. InNeurIPS, Datasets and Benchmarks Track.
Huang, L.; Feng, X.; Ma, W.; et al. 2024. Learning Fine-Grained
Grounded Citations for Attributed Large Language Models. In
Findings of ACL 2024.
Kumar,S.;Shivaprakash,P.;Manoharan,A.;etal.2025. ASRUn-
der the Stethoscope: Evaluating Biases in Clinical Speech Recog-
nition across Indian Languages.arXiv preprint arXiv:2512.10967.
Langade, D.; Kanchi, S.; Salve, J.; Debnath, K.; and Ambegaokar,
D. 2019. Efficacy and Safety of Ashwagandha (Withania som-
nifera) Root Extract in Insomnia and Anxiety: A Double-Blind,
Randomized, Placebo-Controlled Study.Cureus, 11(9): e5797.
Lewis, P.; Perez, E.; Piktus, A.; et al. 2020. Retrieval-Augmented
Generation for Knowledge-Intensive NLP Tasks. InNeurIPS.
Martins, A.; Maia, E.; and Praça, I. 2022. Herb-Drug Interac-
tions: A Holistic Decision Support System in Healthcare. InIEEE
HealthCom.
Nauman, M.; Gvm, S.; Devane, V.; et al. 2025. AyurParam: A
State-of-the-Art Bilingual Language Model for Ayurveda.arXiv
preprint arXiv:2511.02374v1.
Radford,A.;Kim,J.W.;Xu,T.;etal.2023. RobustSpeechRecog-
nitionviaLarge-ScaleWeakSupervision. InProceedingsofICML.
Singhal, K.; Azizi, S.; Tu, T.; et al. 2023. Large Language Models
Encode Clinical Knowledge.Nature, 620: 172–180.
Siskos, D.; Papadopoulos, S.; Peso Parada, P.; et al. 2025. Re-
trieval Augmented Generation based Context Discovery for ASR.
InFindings of EMNLP 2025, 14247–14254.
Sudo, Y.; Fujita, Y.; Kojima, A.; et al. 2025. OWSM-Biasing:
ContextualizingOpenWhisper-StyleSpeechModelsforAutomatic
Speech Recognition with Dynamic Vocabulary. InInterspeech.
Wen, B.; Wang, C.; Han, Q.; et al. 2025a. Voice-based AI Agents:
Filling the Economic Gaps in Digital Health Delivery. InIEEE
ICDH.
Wen, B.; Yao, J.; Feng, S.; et al. 2025b. Know Your Limits: A
Survey of Abstention in Large Language Models.Transactions of
the Association for Computational Linguistics, 13: 529–556.
Xiong, G.; Jin, Q.; Lu, Z.; and Zhang, A. 2024. Benchmarking
Retrieval-AugmentedGenerationforMedicine. InFindingsofACL
2024, 6233–6251.
Xu,R.;Qi,Z.;Guo,Z.;etal.2024. KnowledgeConflictsforLLMs:
A Survey. InProceedings of EMNLP, 8541–8565.
Zhao, J.; Xu, L.; Tan, M.; et al. 2025. RxSafeBench: Identifying
Medication Safety Issues of Large Language Models in Simulated
Consultation. InIEEE BIBM.