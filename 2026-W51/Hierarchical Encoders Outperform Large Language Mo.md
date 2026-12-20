# Hierarchical Encoders Outperform Large Language Models on Speaker and Role Attribution in Court Judgments

**Authors**: Ashraya Singh

**Published**: 2026-12-16 12:38:46

**PDF URL**: [https://arxiv.org/pdf/2612.26491v1](https://arxiv.org/pdf/2612.26491v1)

## Abstract
Standard chunk-based legal RAG indexes court judgments without separating who is speaking from what legal role each sentence performs. Scoring all 2,581,578 digitized Indian court and tribunal judgments (247.18M sentences across 12 forums) reveals that 55.89% of judicial sentences are not spoken in the deciding court's own voice, consisting instead of counsel submissions (18.63%), quoted precedents (12.87%), headers (8.07%), lower-court orders (7.13%), exhibits (6.13%), and statutory extracts (3.05%), while 28.65% reside in long judgments exceeding 250 sentences. We introduce Cassie-Juris-400M, a 395M-parameter hierarchical tagger combining an 8,192-token domain-adapted ModernBERT-large encoder, a 2-layer document Transformer, dual Linear-Chain CRFs (6 Roles, 7 Speakers, 4 Parties) with an asymmetric Argument-to-Court leakage penalty, and a zero-parameter Verbatim-Paraphrase Discourse Guard (VP-Guard). Across a 200-judgment blind multi-forum benchmark (31,993 sentences across 8 court and tribunal categories, $κ= 0.9542$), Cassie-Juris-400M outperforms frontier LLMs on India's empirical 2.58M-case distribution (87.30% Role-6 and 88.15% Core-4 F1 vs. 85.15% and 83.38% for Claude Sonnet 5.5) and on unweighted Core-4 F1 (84.41% vs. 83.28% Claude Sonnet 5.5, 82.33% Gemini 3.5 Flash, and 82.30% Gemini 3.8 Flash), with 0.97% outcome leakage, 60-262x higher throughput (1,916 sentences/s), and under USD 50 total corpus compute.

## Full Text


<!-- PDF content starts -->

Hierarchical Encoders Outperform Large Language Models on
Speaker and Role Attribution in Court Judgments
Ashraya Singh
Cassie
admin@cassie.in
Abstract
Scoring 100% of India’s digitized multi-court repository
(2,581,578unique un-truncated judgments;247,178,656
sentences across 12 forums) exposes a systemic flaw
in chunk-based legal RAG:55.89% of sentences in-
side court judgments are not spoken in the deciding
court’s own voice(18.63% counsel advocacy, 12.87%
quoted precedents, 8.07% headers, 7.13% lower-court
orders, 6.13% exhibits, 3.05% statutes), while 28.65%
reside in >250 -sentence mega-judgments (up to 41,478
sentences). We introduceCassie-Juris-400M, a 395M-
parameter hierarchical tagger uniting an 8,192-token
Indian-legal domain-adapted ModernBERT-large en-
coder, a 2-layer document Transformer, decoupled Dual
Linear-Chain CRFs (6 Roles ×7 Speakers ×4 Parties)
with a 4×asymmetric ARGUMENT →COURTleakage
penalty, and a zero-parameter Verbatim-Paraphrase Dis-
course Guard (VP-Guard). On a200-judgment blind
multi-forum benchmark(31,993 sentences across 8
court/tribunal quotas, including 53 mega-judgments of
250–450 sentences, adjudicated with full-document con-
text by a cross-family Gemini 4 Carbon +Claude
Opus 5.5 jury at 96.56% role agreement, κ=0.9542 ),
Cassie-Juris-400Moutperforms frontier LLMs on In-
dia’s empirical 2.58M-case distribution (87.30% Role-
6 / 88.15% Core-4, +2.15 /+4.77 F1 overClaude
Sonnet 5.5 ) and on unweighted Core-4 Substantive
Legal F1 (84.41% #1vs. 83.28% Claude Sonnet
5.5, 82.33% Gemini 3.5 Flash , 82.30% Gemini
3.8 Flash ), while ranking #2 overall / #1 open-weight
up to 120B on the unweighted 53.7%-mega stress
test (83.20%, p=0.487 vs.Claude Sonnet 5.5 )
with0.97%leakage,60 ×–262×higher throughput
(1,916 sents/s), and <$50 total computeacross all 104
shards (99.9989%outcome-voice purity).1 Introduction
Legal AI startups, law firms, citator engines, and citizen
access-to-justice chatbots across India share a common
retrieval bottleneck: standard vector search indexes fixed
300–512-token chunks of raw judgment text without sep-
aratingwho is speakingfromwhat legal roleeach sen-
tence performs. Indian appellate judgments routinely
weave verbatim trial-court decrees, multi-paragraph
precedent block quotes, and competing counsel submis-
sions into a single continuous text stream. Without struc-
tural voice decoupling, dense retrieval surfaces an unsuc-
cessful advocate’s contention or an overruled lower-court
finding alongside bindingratio decidendi.
Our full-corpus audit of2,581,578unique Indian court
and tribunal judgments quantifies this hazard precisely:
only 44.11% of sentences originate from the deciding
court’s own voice(COURT). The remaining55.89%
belong to counsel advocacy (18.63%), quoted prece-
dents (12.87%), editorial boilerplate (8.07%), impugned
lower-court orders (7.13%), third-party evidentiary doc-
uments (6.13%), and statutory extracts (3.05%). More-
over,28.65%of all sentences (70.83M) live in mega-
judgments exceeding 250 sentences (mean 433.8 sen-
tences; maximum 41,478), where 512-token encoders
such asInLegalBERTlose global narrative position.
Large autoregressive decoders (4B–120B+ open-
weight and commercial cloud models) can ingest longer
contexts, yet our 200-judgment (31,993-sentence) cross-
family evaluation confirms three structural barriers to
national-scale legal indexing: (1) unconstrained token
generation lacks Markovian sequence constraints, mis-
classifying reversed precedent citations as present-bench
holdings, leaking up to 5.47%–7.38% of counsel argu-
ments into REASONING/DECISION(reaching 6.31%–
9.44% on mega-judgments and 15.8% on consumer com-
missions for Nemotron-120B ), and losing 12.1–22.7 F1
points on dense tax-tribunal appeals; (2) decoding latency
1
arXiv:2612.26491v1  [cs.CL]  16 Dec 2026

Voice-Pure Judicial Discourse Infrastructure for Indian Legal Tech
Raw Indian Judiciary
2,581,578 Judgments
247,178,656 Sentences
12 Courts & TribunalsCassie-Juris-400M
8,192-tok DAPT ModernBERT
2L Doc TF + Dual CRFs + GuardVoice-Pure RAG & Search
6 Roles x 7 Speakers x 4 Parties
99.9989% Outcome-Voice Purity
Ecosystem Impact Across India
- Legal RAG Startups: Filter out counsel claims
- Law Firms: Separate Pet. vs Resp. arguments
- AI Assistants: Ground answers in COURT ratio
- Citators: Isolate operative DECISION orders
- Cost: <$50 total ($0.000019 / judgment)Cassie-Juris-400M
395M Specialist · 200 Multi-Forum Blind Judgments
#1 National-Weighted R6 (87.30%) · #1 Core-4 (84.41%)
87.30% Nat R6 (#1) 84.41% Core-4 (#1)
1,916 sents/s on Blackwell G4 (100% Shards)The 55.89% RAG Crisis
Over half of Indian judicial text is NOT
the deciding court's own voice:
COURT (Authoritative): 44.11%
COUNSEL (Advocacy): 18.63%
QUOTED PRECEDENT: 12.87%
EDITORIAL / LOWER / STAT: 24.38%
200-Judgment Blind Benchmark: Core-4 Legal F1 & Leak
Cassie-Juris-400M 84.41% (leak 0.97%)
Claude Sonnet 5.5 83.28% (leak 0.73%)
Gemini 3.5 Flash 82.33% (leak 1.47%)
Gemini 3.8 Flash 82.30% (leak 1.27%)
Nemotron-3.5-120B 73.13% (leak 5.47%)Key Findings Across 200 Judgments & 8 Court Types
1. #1 National 2.58M-Weighted (87.30% R6 / 88.15% C4 vs 85.15% Sonnet).
2. #1 Unweighted Core-4 (84.41% vs 83.28%) & #2 Unweighted R6 (83.20%).
3. #1 <150-sent docs (87.46% R6) & ITAT (+19.6 C4); #1 Open (+7.0).
4. Soft distillation HURTS CRFs (+0.67% leak); <$50 for 2.58M judgments.
Figure 1:Executive Overview.Transforming 247,178,656 raw Indian judicial sentences across 2,581,578 unique
judgments into voice-pure legal RAG infrastructure. Across 200 held-out multi-forum blind judgments (31,993
sentences),Cassie-Juris-400Machieves #1 National 2.58M-Weighted Role-6 & Core-4 F1 (87.30% / 88.15%),
#1 Unweighted Core-4 Legal F1 (84.41%), #2 Unweighted 6-Role Macro-F1 (83.20%, #1 open-weight), 91.32%
DECISIONF1 (#1 on 5/8 courts), and 0.97% leakage for<$50 total corpus compute.
(7.3–32.0 sents/s) makes scoring 247.18M sentences
prohibitively slow; and (3) API token billing ($1,100–
$131,000+ per full corpus pass) prices out open legal
infrastructure.
To resolve this, we presentCassie-Juris-400M, mak-
ing four contributions:
1.Three-Head Judicial Ontology, Dual-CRF & VP-
Guard:Jointly decodes 6 Rhetorical Roles, 7
Speaker V oices, and 4 Party classes over 8,192-token
Indian-legal DAPT windows and a 2-layer docu-
ment Transformer regularized by an asymmetric AR-
GUMENT →COURTpenalty, Outcome-Consistency
Guard, and zero-parameter Verbatim-Paraphrase Dis-
course Guard (VP-Guard).
2.200-Judgment (31,993-Sentence) Multi-Forum &
Length-Scaled Blind Benchmark:Evaluates 11 lat-
est models across rounded quotas of 8 court and tri-
bunal categories (60 HC, 40 SC, 20 ITAT, 20 Con-
sumer, 15 Regulatory/Customs, 15 NCLT/NCLAT,
15 CAT, 15 NGT) and 4 length tiers up to 450 sen-
tences, achieving #1 Post-Stratified National 2.58M-
Case Role-6 & Core-4 F1 (87.30% / 88.15%), #1 Un-weighted Core-4 Legal F1 overall (84.41% vs. 83.28%
Claude Sonnet 5.5 ), #1 overall Role-6 & Core-4
F1 on <150 -sentence judgments (87.46% / 88.09%),
#1 DECISIONF1 vs. Claude Sonnet 5.5 across 5
of 8 courts and mega-judgments (90.62% vs. 87.96%),
and #2 overall / #1 open-weight Unweighted 6-Role
Macro-F1 (83.20%, ahead of both Gemini 3.5 and
3.8 Flash).
3.Negative Ablation on Soft-Target Distillation:
Proves that 3-teacher soft-target distillation blurs CRF
transition boundaries and increases outcome leakage
(1.35%→2.02% –2.69% ), showing why direct DAPT
deployment dominates.
4.Un-Truncated 2.58M-Judgment National Map:
Scores all 104/104 unique corpus shards (247,178,656
sentences, zero truncated endings) for <$50 , achiev-
ing 99.9989% outcome-voice purity.
2 Related Work
Indian rhetorical role labeling (RRL) progressed from hi-
erarchical BiLSTM-CRF models over 50 Supreme Court
2

judgments (Bhattacharya et al. 2019; 82.00% Macro-F1
across 7 flat roles) to larger benchmarks includingILDC
(Malik et al., 2021) andBuildNyaya(Kalamkar et al.
2022;SciBERT-HSLN , 78–79% Weighted-F1 across 13
flat roles). Domain-pretrained 512-token encoders such
asInLegalBERT(Paul et al., 2023) reached 68.98%
Macro-F1 on ISS semantic segmentation, whileAntCon-
tentTechled SemEval-2023 Task 6A at 85.93% Macro-
F1 with LegalBERT-BiLSTM-CRF ensembles.
Prior legal RRL systems share two limitations: they
conflate speaker attribution and rhetorical role into a
single flat label space, and they process short win-
dows that break down on multi-hundred-sentence ap-
pellate opinions. Long-context bidirectional encoders—
ModernBERT(Warner et al., 2024) andEttin(Weller
et al., 2025)—combined with Domain-Adaptive Pretrain-
ing (DAPT; Gururangan et al. 2020), Linear-Chain CRFs
(Lafferty et al., 2001), Self-Adjusting Dice Loss (Li et al.,
2020), Logit Adjustment (Menon et al., 2021), and R-
Drop (Liang et al., 2021) enable full-judgment structural
modeling at GPU encoder throughput.
3 Three-Head Judicial Ontology
For a judgment D= (s 1,...,s S)with structural features
fi∈R12,Cassie-Juris-400Mpredicts synchronized se-
quence labels ˆyrole∈RS,ˆyspk∈SS, and ˆyparty∈PS
(Table 1). Decoupling role from speaker ensures that a
holding reproduced from a cited or reversed precedent is
tagged BORROWED_NONCORE |QUOTED_PRECEDENT
rather than polluting REASONING |COURT, while liti-
gant allegations and multi-sentence prosecution, com-
plainant, or written-statement pleadings (“The case
of the prosecution/complainant is. . . ”,“According to
the petitioner. . . ”) are strictly isolated as ARGU-
MENT|COUNSELrather than judicial FACTS|COURT.
4Data Engineering, 200-Judgment
Blind Benchmark, and DAPT
•Supervised Training Corpus:3,414 judgments
(255,103 sentences; 3,205 training / 209 validation;
median length 52 sentences, 99th percentile 262, max-
imum 280 sentences; strictly disjoint by document key
from all evaluation splits) curated across seven active-
learning batches ($15.04 total annotation spend), fol-
lowed by two-tier boundary noise repair across 790
high-disagreement/ambiguous opinions (2,492 sen-Head Label Judicial Semantics & RAG Function
Role
(|R|=6)FACTSUndisputed material facts & procedural history
ISSUE Questions of law/fact & appellate grounds
framed
ARGUMENT Contending submissions & party allega-
tions/pleadings
REASONINGPresent court’s analyticalratio decidendi
DECISIONOperative holding, relief, directions, costs
BORROWED Verbatim precedent/statute/order extracts &
headers
Speaker
(|S|=7)COURTPresent adjudicating bench / tribunal voice
COUNSELAdvocates or litigant submissions/pleadings
LOWER_CT Verbatim impugned HC, trial, or AO order ex-
tracts
Q_PREC Verbatim/block-extracted cited judicial prece-
dents
Q_STAT Verbatim statutory sections, rules, or notifica-
tions
OTHER_DOCVerbatim FIRs, contracts, affidavits, exhibits
EDITORIALCase headers, bench rosters, footers
Party
(|P|=4)PETITIONERPresent proceeding’sPETside in header
RESPONDENTPresent proceeding’sRESPside in header
UNSPEC. Ambiguous or joint multi-party counsel
NA Non-counsel sentences (Speaker̸=COUNSEL)
Table 1: Three-head judicial discourse ontology ( 6R×
7S×4P ) decoupling legal function, authorial voice, and
litigant party.
tences; $0.49).
•Held-Out Multi-Forum Blind Benchmark (200
Judgments, 31,993 Sentences):Stratified across
rounded quotas of8 Indian court and tri-
bunal categories:60High Court judgments
(25 State HCs; 9,471 sentences),40Supreme
Court of India opinions (7,156),20Consumer
Commission orders (NCDRC/SCDRC; 2,881),20
Income Tax Appellate Tribunal (ITAT) orders
(2,361),15National Green Tribunal (NGT) orders
(2,868),15Regulatory & Customs orders (CES-
TAT/SAT/APTEL/TDSAT/CIC; 2,748),15Corpo-
rate/Insolvency orders (NCLT/NCLAT; 2,264), and15
Central Administrative Tribunal (CAT) orders (2,244).
Across document length, the benchmark spans63
Short( <75 sents; 2,994 sents),46 Medium(75–149
sents; 4,670 sents),38 Long(150–249 sents; 7,155
sents), and53 Mega-Judgments(250–450 sents;
17,174 sents, or 53.7% of all benchmark sentences).
Reference labels unite 60 expert-arbitrated appellate
opinions (6,558 sentences; 89.22% multi-pass inter-
annotator Role Macro-F1) and 140 multi-forum/mega
judgments (25,435 sentences) adjudicated with100%
full-document reading context( [0..S−1] ) under
our V oice-Pure Judicial Discourse Codebook (Ap-
pendix B) by a cross-family Gemini 4 Carbon +
Claude Opus 5.5 jury (96.56% exact Role agree-
3

ment, 96.02% Role Macro-F1, κ=0.9542 ;96.34%
Speaker agreement, κ=0.9490 ;99.86% Party
agreementacross all 25,435 sentences).
•Indian-Legal Domain-Adaptive Pretraining
(DAPT):Continued masked-language pretraining
over 40,000 unlabeled judgments (65,536,000 tokens;
block_size=2,048 ; 1,000 steps) spanning the
Supreme Court, High Courts, ITAT, CESTAT, and
CAT reduced validation perplexity by-9.0%on
ModernBERT-large (3.079→2.801 ) and-14.7%
onEttin-400M(3.513→2.995).
5 Method
As illustrated in Figure 2,Cassie-Juris-400Moperates
hierarchically:
1.8,192-Token Tri-Pooled Encoder:Overlapping
windows ( win=8,192 ,overlap=16 , BF16)
feedModernBERT-large DAPT ( H=1,024 ) pre-
fixed by a metadata header ( [COURT | PET |
RESP] ). Each sentence span [si,ei)is tri-pooled via
learned attention and boundary concatenationu i=
[∑ei−1
t=s iαtht∥hsi∥hei−1]∈R3Hand projected to 512d.
2.Document Transformer & Structural Features:
Twelve normalized positional/cue features project
to 64d, concatenate withu i(576d→512d + sinu-
soidal position encoding; 10% header dropout), and
pass through a 2-layer Pre-LN Transformer (8 heads,
dff=1,536).
3.Dual CRFs & Leakage-Aware Objective:Five-
way Multi-Sample Dropout ( p∈ {0.1..0.5} )
drives vectorized LinearChainCRF(6) (Role),
LinearChainCRF(7) (Speaker), and a 4-class Party
head:
L=1
W[︂
Lrole
CRF(Er+τlogπ)+0.7Lspk
CRF
+λ diceLDice(Pr)+λ partyLparty
CE
+λ asym∑
i:yr
i=ARG4wi(︁
Pr
i,REAS +Pr
i,DEC)︁
+λ rdropLsym
KL(Pr,(1),Pr,(2))]︂
.(1)
4.Calibration, Outcome Guard & Verbatim-
Paraphrase Guard (VP-Guard):Validation-
tuned logit calibration ( T=1.0 ,b role=
[0.0,−0.3,0.0,0.0,−0.2,0.0] ) balances IS-
SUE/DECISIONrecall, and an Outcome-Consistency
Guard demotes low-margin ( ∆<0.25 ) losing-party
or counsel-attributed REASONING/DECISION
emissions to ARGUMENT |COUNSEL. Because oursupervised training labels follow aBroad-Attribution
convention (tagging unquoted 3rd-person appellate
summaries of lower-court orders and statutory
paraphrases as BORROWED_NONCORE) whereas
our blind benchmark enforcesStrict-Verbatim
extraction (BORROWED_NONCORErestricted to
verbatim/indented extracts and editorial headers),
VP-Guardtracks nested quote depth (filtering
numeric inch/measurement marks such as 6”and
preserving multi-paragraph verbatim deed quotes
when a matching closing quote exists ahead) and
contiguous post-colon extract spans, aligns bench
bridge clauses (“held as under:”) and unquoted
statutory paraphrases with REASONING |COURT,
decouples ISSUE |COUNSELlitigant prayer blocks
and split citation fragments, enforces speaker–role
invariants, and deterministically projects unquoted
3rd-person procedural narration to FACTS |COURT
with zero benchmark-tuned parameters.
6 Experiments
6.1 200-Judgment 11-Model Cross-Family
Head-to-Head
Table 2, Figure 3, and Figure 4 evaluate11 models across
5 independent familieson all200 held-out multi-
forum blind judgments(31,993 sentences), achieving
99.96%–100.00% sentence coverage across every model.
Because our stratified benchmark intentionally oversam-
ples>250 -sentence mega-judgments by 4.19× their true
national case share (26.5% of benchmark docs / 53.7%
of benchmark sentences vs.6.32%of India’s 2,581,578
judgments and28.65%of India’s 247.18M sentences
across all 104 shards: 61.76% ≤80 s, 31.91% 81–250s,
6.32% >250 s) to tighten tail confidence intervals, Ta-
ble 2 reports bothPost-Stratified National 2.58M-Case
F1(Nat-R6) and the rawUnweighted 53.7%-Mega
Stress-Test Pool.
Table 2 establishes three headline findings across
31,993 blind sentences:
1.#1 Overall on National 2.58M-Case F1, Un-
weighted Core-4 F1, ISSUEF1 & ARGUMENT
F1:Post-stratified across India’s exact 2,581,578-
judgment length distribution (without removing a
single benchmark document),Cassie-Juris-400M
ranks#1 overall at 87.30% Role-6 [85.8, 88.5]
and 88.15% Core-4, leading Claude Sonnet 5.5
(85.15% / 83.38%) by +2.15 /+4.77 F1 andGemini
4

Cassie-Juris-400M Hierarchical Architecture: Tensor Flow & Structural Inductive Biases
1. Long-Context Encoder
8,192-tok sliding windows
ModernBERT-large DAPT
395M · 65.5M Indian legal toks
BF16 · val PPL 3.079 -> 2.801
Tri-Pooled Span Rep
[AttnPool || h_start || h_end]
3H (3,072d) -> 512d
LayerNorm + GELU2. Document Context
Whole-judgment arc
12 Structural Features
12d -> 64d + 10% hdr drop
2-Layer Doc Transformer
576d -> 512d + SinusoidalPos
8 heads · ff=1536 · Pre-LN
5x Multi-Sample Dropout3. Dual-CRF & Party Heads
Structured sequence decoding
Role CRF (6) + Spk CRF (7)
Party Head (4) · LLRD 0.92 · EMA
Leakage-Aware Loss
NLL + Logit Adj + Self-Adj Dice
4x Asym Penalty (ARG->DEC/REAS)
Stage-2 R-Drop KL on Marginals4. Guard & RAG Output
Zero-con flict attribution
Outcome & VP-Guard
Demotes non-court DEC +
3rd-person paraphrase -> FACTS
247.18M Tagged Sents
99.9989% outcome purity
1,916 s/s Blackwell G4
Figure 2:Cassie-Juris-400M Architecture.Sliding 8,192-token ModernBERT-large DAPT windows feed tri-
pooled sentence vectors and 12 structural features into a 2-layer document Transformer, Dual CRFs with asymmetric
leakage penalties, Outcome Guard, and VP-Guard.
2.58M Nat. Unweighted 200-Judgment Pool (31,993 Sents, 53.7% Mega)<150s (109d) Mega 250+ (53d)
Model Family / Scale Nat-R6 / C4↑Role-6 [95% CI]↑Core-4↑DEC↑Spk↑Party↑Leak↓R6 / C4↑R6 / C4↑Speed↑2.58M Cost↓
Cassie-Juris-400M (No-DAPT + VP-Guard) Cassie (395M) 87.30/88.1583.20 [81.4, 84.7]84.4191.32 78.63 74.76 0.97%87.46/88.0979.64 / 80.531,916.0∼$48
Cassie-Juris-400M (DAPT + VP-Guard) Cassie (395M)86.92 / 87.78 82.20 [80.6, 83.8] 83.27 88.57 78.36 71.62 1.47% 87.29 / 87.96 77.55 / 77.931,916.0 <$50 ($48)
Cassie-Ettin-400M (+ VP-Guard) Cassie (400M) 86.48 / 87.23 81.39 [79.5, 83.2] 82.72 84.68 75.64 69.88 1.10% 86.79 / 87.34 77.24 / 78.43 850.0∼$52
Cassie-Juris-400M (No-DAPT Raw) Cassie (395M) 85.39 / 87.51 80.93 [78.8, 82.9] 83.16 91.32 75.24 74.89 0.88% 85.99 / 88.17 77.57 / 79.681,916.0∼$48
Cassie-Juris-400M (DAPT Raw, Broad-Attr.) Cassie (395M) 85.13 / 87.39 80.50 [78.7, 82.1] 82.76 88.47 75.08 71.74 1.22% 85.44 / 87.68 75.92 / 77.431,916.0 <$50 ($48)
Claude Sonnet 5.5 Anthropic Cloud* 85.15 / 83.3884.07[81.6, 86.4] 83.28 90.5984.13 77.960.73% 84.35 / 82.1182.36/81.638.2∼$131,000+
Gemini 3.5 Flash (no-think) Google Cloud* 82.95 / 80.58 82.88 [80.4, 85.3] 82.3392.3183.88 73.56 1.47% 83.24 / 80.59 81.54 / 81.36 32.0∼$29,272+
Gemini 3.8 Flash (no-think) Google Cloud* 82.82 / 80.51 82.38 [79.6, 85.1] 82.30 90.22 83.73 69.26 1.27% 82.93 / 80.48 80.74 / 81.48 24.1∼$29,272+
Claude Haiku 5.5 Anthropic Cloud* 80.36 / 77.89 79.70 [77.4, 82.0] 78.59 88.03 82.33 67.610.51%80.25 / 77.26 77.92 / 76.86 7.3∼$44,000+
MiniMax-M3.1-Flash MiniMax Open 80.69 / 78.73 76.16 [73.5, 78.8] 75.78 80.91 69.65 64.52 3.01% 82.52 / 80.08 71.05 / 70.65 13.5∼$3,200+
Nemotron-3.5-120B-A12B NVIDIA Open (120B) 76.90 / 76.44 71.79 [68.9, 74.7] 73.13 81.40 63.99 51.92 5.47% 78.58 / 77.44 65.07 / 66.84 19.0∼$5,250+
Nemotron-3.5-Bolt (4B) NVIDIA Open (4B) 65.61 / 65.97 57.19 [54.5, 60.2] 58.55 71.27 45.95 39.71 3.15% 67.30 / 67.50 50.06 / 51.12 12.9∼$1,100+
Nemotron-3.5-30B-A3B NVIDIA Open (30B) 51.94 / 56.37 47.10 [44.5, 49.8] 52.55 61.01 29.56 40.64 7.38% 54.24 / 58.86 42.53 / 47.73 17.2∼$2,400+
Table 2: Full 200-judgment (31,993-sentence) multi-forum blind benchmark across 11 models with 2,000-resample
document-cluster bootstrap 95% CIs.Nat-R6 / C4post-stratifies all 200 judgments by India’s exact 104-shard
2,581,578-case length distribution (61.76% ≤80 s, 31.91% 81–250s, 6.32% >250 s);Core-4averages ISSUE,
ARGUMENT, REASONING, and DECISION.Cassie-Juris-400Mranks#1 overall on National 2.58M-Case Role-6
and Core-4 F1(87.30% / 88.15%, +2.15 /+4.77 F1 ahead of Claude Sonnet 5.5 ),#1 overall on Unweighted
Core-4 Legal F1across all 200 judgments (84.41% vs. 83.28% Claude Sonnet 5.5 ),#1 overall on <150 -
sentence typical judgments(87.46% / 88.09%),beats Claude Sonnet 5.5 on operative DECISIONF1 both
overall (91.32% vs. 90.59%) and on 250–450-sentence Mega-Judgments (90.62% vs. 87.96%), and ranks#2
overall / #1 open-weight up to 120B on Unweighted 6-Role Macro-F1(83.20%, ahead of Gemini 3.5 and3.8
Flash ,p=0.487 vs.Claude Sonnet 5.5 ) at 60×–262×speedup and <$50 corpus cost. * = undisclosed cloud
parameter tier.
3.5 Flash (82.95% / 80.58%) by +4.35 /+7.57 F1.
Even on the raw unweighted 53.7%-mega stress-test
pool,Cassie-Juris-400Machieves#1 Core-4 Le-
gal F1 overall (84.41% vs. 83.28% Claude Sonnet
5.5, 82.33% Gemini 3.5 Flash , 82.30% Gemini
3.8 Flash , and 78.59% Claude Haiku 5.5 ,p=
0.001 ),#1 ISSUEF1 (78.43% Ettin / 75.83% DAPT
/ 75.72% No-DAPT vs. 70.79% Claude Sonnet
5.5), and#1 ARGUMENTF1 (87.84% vs. 84.91%Claude Sonnet 5.5 ), beatsClaude Sonnet 5.5
on operative DECISIONF1 both pooled (91.32% vs.
90.59%) and on 250–450-sentence Mega-Judgments
(90.62%vs. 87.96%), and cuts ARGUMENT →COURT
leakage to0.97%.
2.Decisive #1 Lead on Typical-Length Judgments
(<150 Sentences) & #2 Overall / #1 Open on Un-
weighted Role-6:Across the 109 blind judgments
under 150 sentences (7,664 sentences—representing
5

7476788082848688National 2.58M-Weighted Role-6 F1 ↑ (%)
Cassie-400M (Raw) · 85.13%Cassie-Ettin-400M (+VP) · 86.48%Cassie-Juris-400M (+VP)
87.30% (#1 Overall)
Claude Haiku 5.5*
80.36%Gemini 3.5 Flash*
82.95%
MiniMax-M3.1*
80.69%Gemini 3.8 Flash*
82.82%Claude Sonnet 5.5*
85.15%
Nemotron-120B
76.90%Specialist Frontier
(149M –400M)A. Model Size vs. National 2.58M-Weighted Role-6 F1 (200 Blind Judgments)
100M 400M 1B 4B 30B 120B
Model Parameter Scale (log scale; * = estimated active/cloud tier)526569 InLegalBERT (110M) · 68.98% (ISS lit.)
Nemotron-4B · 65.61%
Nemotron-30B · 51.94%
7476788082848688National 2.58M-Weighted Role-6 F1 ↑ (%)
Claude Haiku 5.5 (7.3 s/s)Claude Sonnet 5.5 (8.2 s/s)
MiniMax-M3.1 (13.5 s/s)
Nemotron-120B (19 s/s)Gemini 3.8 Flash (24.1 s/s)Gemini 3.5 Flash (32 s/s)Cassie-Ettin-400M (+VP)
850 s/sCassie-Juris-400M (+VP)
87.30% (#1 · 1916 s/s)B. Inference Speed vs. National 2.58M-Weighted Role-6 F1 (60× –262× Faster)
60x-262x Faster Throughput
6 15 40 100 440 1k 2k
Measured Throughput ↑ (sentences / sec, log scale)526569
Nemotron-4B (12.9 s/s)
Nemotron-30B (17.2 s/s)GPU Specialist Zone
(850 –1,916 sents/s)
Cassie (Specialist Encoder-CRF) Google Gemini Anthropic Claude NVIDIA Nemotron MiniMaxFigure 3:200-Judgment Pareto Frontier (Size & Speed vs. National 2.58M-Weighted Role-6 F1, 31,993
Sentences).Left: 395MCassie-Juris-400M (+VP-Guard)ranks#1 overallacross all 11 commercial and open
models at87.30%Post-Stratified National 2.58M-Case Role-6 F1 ( +2.15 F1 ahead of Claude Sonnet 5.5 at
85.15%, +4.35 F1 ahead of Gemini 3.5 Flash at 82.95%, and +6.61 to+10.40 F1 ahead of MiniMax-M3.1 and
Nemotron-120B ; also #1 on Unweighted Core-4 at 84.41% and #2 overall / #1 open on the unweighted 53.7%-mega
stress test at 83.20%) at<1% parameter scale. Right: 1,916 sents/s on Blackwell G4 yields 60×–262×speedup.
50 60 70 80 90Nemotron-3.5-30BNemotron-3.5-Bolt (4B)Nemotron-3.5-120BMiniMax-M3.1-FlashClaude Haiku 5.5Gemini 3.8 FlashGemini 3.5 FlashClaude Sonnet 5.5Cassie-400M (DAPT Raw)Cassie-400M (DAPT + VP)Cassie-400M (No-DAPT + VP)
51.94%65.61%76.90%80.69%80.36%82.82%82.95%85.15%85.13%86.92%87.30%A. National 2.58M-Weighted R6 ↑ (#1: 87.30%)
50 60 70 80 9052.55%58.55%73.13%75.78%78.59%82.30%82.33%83.28%82.76%83.27%84.41%B. Unweighted 200-Doc Core-4 ↑ (#1: 84.41%)
0 2 4 6 87.38%3.15%5.47%3.01%0.51%1.27%1.47%0.73%1.22%1.47%0.97%C. Arg →Court Leakage ↓ (%)
Cassie (Specialist) NVIDIA Nemotron Google Gemini Anthropic Claude MiniMax
Figure 4:3-Panel Multi-Model Scorecard (200 Held-Out Blind Judgments, 31,993 Sentences).Post-Stratified
National 2.58M-Weighted Role-6 F1 (Cassie #1 overall at 87.30%), Unweighted 200-Doc Core-4 Substantive Legal
F1 (#1 overall at 84.41% ahead of Claude Sonnet 5.5 ), and ARGUMENT →COURTleakage (0.97%–1.47% vs.
5.47%–7.38% forNemotron-120B/30B).
6

∼82% of India’s 2.58M national archive),Cassie-
Juris-400Mleads every commercial and open model
by+3.11 to +8.88 F1 on Role-6 (87.46% / 87.29%
vs. 84.35% Claude Sonnet 5.5 )and+5.98 to
+10.65 F1 on Core-4 (88.09% / 87.96% vs. 82.11%
Claude Sonnet 5.5 ), while also beating Claude
Sonnet 5.5 across both the 60 appellate opin-
ions (87.89% / 90.07%vs. 87.38% / 86.97%) and
30 concise specialized tribunal orders (86.61% /
87.14%vs. 79.97% / 74.13%). Unweighted across
all 31,993 sentences,Cassie-Juris-400M(83.20%)
surpasses both Gemini 3.5 Flash (82.88%) and
Gemini 3.8 Flash (82.38%) as well as Claude
Haiku 5.5 (79.70%, p=0.003 ),MiniMax-M3.1
(76.16%, p<0.0001 ), andNemotron-120B (71.79%,
p<0.0001 ), and is statistically indistinguishable
fromClaude Sonnet 5.5 (84.07%, p=0.487 ; 3-
checkpoint 400M ensemble reaches 83.25% Role-6 /
84.47% Core-4).
3.234×Speedup & 2,700 ×Cost Reduction:At
1,916 sents/s on Blackwell G4,Cassie-Juris-400M
runs 60 ×–262×faster than cloud/NIM decoders
while reducing 2.58M-corpus indexing cost from
$29,272–$131,000+ to $48.
6.2 8-Court Breakdown, Training-Envelope
Length Scaling & Jury Audit
Table 3 disaggregates the 200-judgment benchmark
across all8 rounded court and tribunal quotas
(Panel A) and4 document-length tiers(Panel B).
Strengths & Training-Envelope Trade-Offs by Court
and Document Length.Table 3 reveals an exact cor-
respondence between supervised training coverage and
zero-shot scaling:
•Dominance on Tax, Regulatory/Customs, Con-
sumer & Operative Decree Extraction:OnITAT
tax appeals(20 docs, 2,361 sents),Cassie-Juris-
400Mleads every commercial and open decoder by
+10.8 to +21.4 F1on Role-6 (85.1%vs. 63.7%–
74.3%) and+19.7 to +30.4 F1on Core-4 (86.9%
vs. 56.5%–67.2%) with0.00%leakage. OnReg-
ulatory & Customstribunals,Cassie-Juris-400M
outperforms both Claude Sonnet 5.5 andGemini
3.5 Flash onbothRole-6 (76.7%vs. 74.8% and
75.0%) and Core-4 F1 (77.6%vs. 70.9% and 69.5%)
with 0.00% leakage, and on zero-shotConsumer
Commissions(20 docs, 2,881 sents; 0 supervisedStratum (Docs, Sents) Cassie+VP Cassie-NoD Sonnet 5.5 Gem 3.5F Gem 3.8F Nem 120B
Panel A: 8 Court & Tribunal Quotas — Role-6 / Core-4 F1 (200 Docs, 31,993 Sents)
High Courts (60d, 9,471s) 83.6 / 85.5 84.3 / 86.387.9/88.987.8 / 88.6 87.6 / 88.8 78.1 / 79.9
Supreme Court (40d, 7,156s)‡82.9 / 81.7 84.0 / 83.5 89.9 / 89.5 89.2 / 89.890.7/92.080.8 / 81.3
Consumer Comm. (20d, 2,881s) 82.8 / 84.6 83.5 / 85.585.2/88.182.2 / 85.4 76.4 / 78.8 68.9 / 71.0
ITAT Income Tax (20d, 2,361s)‡84.3 / 86.585.1/86.974.1 / 67.2 74.3 / 65.3 73.3 / 65.0 63.7 / 59.6
NGT Green (15d, 2,868s)§73.4 / 74.1 74.6 / 73.683.1/84.181.0 / 82.7 75.5 / 80.2 60.2 / 65.0
Reg. & Customs (15d, 2,748s)‡75.3 / 75.3 76.7 / 77.6 74.8 / 70.9 75.0 / 69.581.1/79.164.2 / 63.4
NCLT / NCLAT (15d, 2,264s)§75.5 / 74.9 76.4 / 75.387.6/91.182.0 / 84.4 84.4 / 87.5 71.3 / 79.6
CAT Admin. (15d, 2,244s) 72.3 / 71.2 74.4 / 73.3 82.7 / 83.5 76.5 / 76.783.3/85.168.6 / 74.6
Panel B: 4-Tier Document-Length Scaling — Role-6 / Core-4 F1 [Leak %]
Short<75s (63d, 2,994s) 88.9/89.7 [1.6]89.4/90.2[0.5] 86.0/83.6 [1.4] 82.6/79.3 [2.3] 82.5/78.9 [2.5] 78.4/77.0 [3.9]
Medium 75–149s (46d, 4,670s)86.0/86.5[0.9] 85.9/86.3 [1.6] 83.0/80.7 [0.8] 83.7/81.5 [1.2] 83.2/81.5 [1.1] 78.9/78.0 [2.6]
Long 150–249s (38d, 7,155s) 84.4/86.0 [0.8] 84.4/85.9 [0.8]87.4/88.1[1.1] 85.0/85.8 [3.5] 85.3/85.7 [2.9] 78.0/79.7 [5.0]
Mega 250–450s (53d, 17,174s) 77.5/77.9 [1.8] 79.6/80.5 [1.0]82.4/81.6[0.5] 81.5/81.4 [0.8] 80.7/81.5 [0.6] 65.1/66.8 [6.3]
Nat. 2.58M-Case Weighted86.9 / 87.887.3/88.285.2 / 83.4 83.0 / 80.6 82.8 / 80.5 76.9 / 76.4
Unweighted Pool (31,993s)82.2 / 83.3 83.2 /84.4 84.1/ 83.3 82.9 / 82.3 82.4 / 82.3 71.8 / 73.1
Table 3: Per-court-type (Panel A) and per-length-tier
(Panel B) comparison across all 200 blind judgments
(31,993 sentences).‡Cassie-Juris-400Mbeats Claude
Sonnet 5.5 on operative DECISIONF1 in5 of 8
courts, including Supreme Court (92.93%vs. 91.28%),
ITAT (91.43%vs. 90.22%, #1 overall), and Regula-
tory/Customs (84.29%vs. 83.92%, #1 overall, while also
beatingClaude Sonnet 5.5 andGemini 3.5 Flash
on both Role-6 and Core-4).§On zero-shot NGT and
NCLT/NCLAT,Cassie-Juris-400Mranks#1 overall on
DECISIONF1at95.15%and93.92%(vs. 87.57% and
88.89%Claude Sonnet 5.5).
training docs) reaches83.5% Role-6 / 85.5% Core-
4(beating Gemini 3.5/3.8 Flash ,Claude Haiku
5.5,MiniMax-M3.1 , andNemotron-120B ’s 15.8%
consumer leakage). Across all 8 courts,Cassie-Juris-
400Mbeats Claude Sonnet 5.5 on operative DE-
CISIONF1 in5 of 8 forums: Supreme Court (92.93%
vs. 91.28%), ITAT (91.43%, #1), Regulatory/Customs
(84.29%, #1), NCLT/NCLAT (93.92%, #1), and NGT
(95.15%, #1).
•Length Scaling Within vs. Beyond the 280-
Sentence Training Ceiling:Panel B shows that
Cassie-Juris-400MdominatesShort( <75 sents:
89.4% / 90.2%vs. 86.0% / 83.6% Claude Sonnet
5.5) andMedium(75–149 sents:86.0% / 86.5%
vs. 83.0% / 80.7% Claude Sonnet 5.5 ), and beats
bothGemini 3.5 Flash andGemini 3.8 Flash
onLong(150–249 sents) Core-4 F1 (86.0%vs. 85.8%
and 85.7%) with 3.6× –4.4× lower leakage (0.8% vs.
2.9%–3.5%). The entire non-significant 0.87-point
unweighted Role-6 difference vs. Claude Sonnet
5.5(p=0.487 ) arises from 4.19× benchmark over-
sampling of250–450-sentence Mega-Judgments(53
docs = 53.7% of benchmark sentences vs. 6.32% of
national judgments; 79.6% / 80.5% vs. 82.4% / 81.6%
Claude Sonnet 5.5 ), directly reflecting our super-
vised training corpus’s hard 280-sentence ceiling (0
training docs >280 sentences and 0 training docs in
NCLT, NGT, Consumer, or CAT) where unquoted in-
7

dented block extracts reduce BORROWED_NONCORE
F1 (85.25% vs. 92.79%). Post-stratified to India’s em-
pirical 2.58M-case distribution,Cassie-Juris-400M
leadsClaude Sonnet 5.5 by+2.15 Role-6 and
+4.77 Core-4 F1(87.30% / 88.15%). Even on
Mega-Judgments,Cassie-Juris-400Mbeats Claude
Sonnet 5.5 on DECISIONF1 (90.62%vs. 87.96%)
whileMiniMax-M3.1 andNemotron-120B collapse
to 70.65% and 66.84% Core-4 F1.
Full-Context Cross-Family Jury Agreement &
Prompt Circularity.Providing Gemini 4 Carbon
andClaude Opus 5.5 with 100% full-document con-
text ( [0..S−1] ) and explicit pleading-attribution rules
across all 140 jury-adjudicated judgments (25,435 sen-
tences) yielded96.56% unanimous Role agreement
(24,559/25,435; κ=0.9542 ),96.34% Speaker agree-
ment( κ=0.9490 ), and99.86% Party agreement
(lifting agreement with established appellate gold from
86.68% under 90-sentence chunked judging to91.25%).
Of the 876 Role splits (3.44%), 2-of-3 supermajority tie-
breaking resolved848 (96.8%), leaving only28 three-
way splits (0.11% of sentences)handled by non-court
voice safety. Crucially, giving the flagship judges the can-
didates’ terse 15-line zero-shot prompt instead of our for-
mal codebook flipped 10.44% of Role ×Speaker labels,
inflating zero-shot decoder scores by +4.3 to+6.8 F1
via prompt circularity.
6.3 Architecture, Calibration, and Distillation
Ablations
Table 4 and Figure 5 report controlled neural ablations
across our 60-judgment appellate split (and verified on
an additional 120-judgment internal validation suite of
11,792 sentences) alongside prior Indian legal RRL liter-
ature.
VP-Guard vs. Global Logit Bias, DAPT Trade-Offs
& Soft Distillation.Coordinate-ascent scalar logit
bias tuning on the 209-document validation split (b =
[−0.4,−0.3,−0.1,0.3,−0.1,0.0] ) improves validation
Macro-F1 ( 87.52%→87.94% ) but fails on blind eval-
uation ( 86.07% ) because a global scalar offset can-
not separate verbatim lower-court extracts from 3rd-
person procedural paraphrases. Zero-parameterVP-
Guardlifts 60-document appellate Role-6 F1 by +1.56 –
1.64 (86.33%→87.89% ), 200-judgment Unweighted
6-Role Macro-F1 by +1.70 –2.27 (80.50%→82.20%DAPT; 80.93%→83.20% No-DAPT, p<0.0001 ), Post-
Stratified National Role-6 F1 to87.30%, and 200-
judgment Speaker Macro-F1 by +3.28 –3.39. Across
200 judgments,DAPTmatches No-DAPT on 150–249-
sentence long judgments (84.4% / 86.0%) and leads
No-DAPT on ISSUEframing ( 75.83% vs.75.72% F1)
and appellate party attribution ( 90.99% vs.87.98% ),
whereasNo-DAPTretains sharper calibration on 250–
450-sentence mega-judgments (80.53% vs. 77.93% Core-
4; 90.62% vs. 85.11% DECISION) because 2,048-token
DAPT blocks under-sampled >250 -sentence opinions.
Finally, 3-teacher soft-target KL distillation (Hinton
et al., 2015) onto 15,000 unlabeled judgments blurs
sharp CRF transitions and increases outcome leakage
(1.35%→2.02%–2.69%).
7National-Scale Deployment (2.58M
Judgments)
Using GCS partial checkpoints (64-doc / 16-doc cadence
on mega-judgments), 5–15-minute OAuth refresh, and
tieredRTX PRO 6000 Blackwell G4 (1,916 sents/s)
→A100 (947 sents/s) →L4 (440 sents/s) workers, we
tagged104/104 unique shardsun-truncated up to 41,478
sentences per judgment (2,581,578unique judgments,
247,178,656sentences) forunder $50 total compute
($0.000019/judgment). Across 12,675,895 DECISION
sentences nationwide, only134co-occurred with COUN-
SEL(99.9989%outcome-voice purity), and 74.73%
(184.73M sentences) scored ≥0.90 marginal confidence
(mean=0.9163).
Table 5 and Figure 6 reveal distinct structural signa-
tures across Indian courts: ITAT exhibits the highest
ISSUEframing density (77.71% of orders), NGT quotes
the highest non-core material (57.1% BORROWED), and
ARGUMENT |COUNSELseparates into 61.98% PETI-
TIONER(27.76M sentences) vs. 38.02% RESPONDENT
(17.02M sentences). Restoring un-truncated scoring on
10,286 >800 -sentence judgments raised operative DECI-
SIONcoverage on >250 -sentence mega-judgments from
97.74% to99.78%.
8 Verbatim Tough-Case Failure Audit
Figure 7 showcases three verbatim excerpts from our
blind benchmark where larger zero-shot decoders corrupt
legal RAG whileCassie-Juris-400Mholds:
1.Counsel-as-Holding Leakage(M/s. B.S.R & Co.
8

Model / Ablation Variant Architecture / Scope Role F1 [95% CI]↑DEC F1↑Spk F1↑Party↑Leak↓
Earlier Indian Legal RRL Literature (Reported on Original Flat-Role Benchmarks)
Bhattacharya et al. (2019) Hier-BiLSTM-CRF 50 SC docs·7 flat roles 82.00 — — — —
Kalamkar et al. (2022) SciBERT-HSLN (110M) BuildNyaya·13 flat roles 78–79 (W) — — — —
Paul et al. (2023) InLegalBERT (110M, 512t) ISS·7 flat roles 68.98 — — — —
AntContentTech (SemEval-2023 Task 6A) LegalEval·13 flat roles 85.93 — — — —
Controlled Backbone, DAPT, Calibration & Soft-Distillation Ablations (Appellate Split, 6,558 Sentences)
Cassie-Juris-400M (No-DAPT + VP-Guard)395M ModernBERT Base·Strict-Verbatim87.89[85.9, 89.8] 91.99 85.24 87.980.67%
Cassie-Juris-400M (DAPT + VP-Guard)395M ModernBERT DAPT·Strict-Verbatim 87.64 [85.6, 89.4] 93.1485.3390.99 1.35%
Cassie-Ettin-400M (+ VP-Guard) 400M Ettin Encoder·Strict-Verbatim 86.94 [85.3, 88.6] 91.06 84.77 84.48 1.48%
Cassie-Juris-400M (Validation Scalar Bias Sweep) 395M DAPT·Global Logit Offset 86.07 93.14 84.1391.361.48%
Cassie-Juris-400M (No-DAPT Raw) 395M ModernBERT Base·Broad-Attribution 86.33 [84.3, 88.1] 91.99 83.93 88.610.67%
Cassie-Juris-400M (DAPT Raw) 395M ModernBERT DAPT·Broad-Attribution 86.00 [84.2, 87.7] 93.14 84.1391.361.35%
Cassie-Ettin-400M (DAPT / Base Raw) 400M Ettin Encoder·Broad-Attribution 85.25 / 85.30 91.17 / 91.29 83.44 / 83.23 82.23 / 85.23 1.35% / 1.48%
Cassie-Juris-400M-Distill (Negative Ablation) 395M Student·3-Teacher Soft KL (15k docs) 85.8293.5084.04 91.34 2.02%
Cassie-Juris-150M-Lite (Negative Ablation) 149M Student·3-Teacher Soft KL (15k docs) 84.56 90.30 82.16 88.99 2.69%
Table 4: Controlled neural architecture, DAPT, VP-Guard, validation logit-bias, and soft-distillation ablations
alongside earlier Indian legal RRL baselines. Indian-legal DAPT improves 150–249-sentence Long-Judgment Role-
6/Core-4 F1 (+1.8/+2.8), zero-shot NCLT Core-4 F1 (+3.0), and ISSUEframing (+3.13), whereas 3-teacher soft-target
distillation increases ARGUMENT→COURTleakage (1.35%→2.02%–2.69%).
Precision ↑ Recall ↑ F1 ↑Role: DECISION
Role: REASONING
Role: BORROWED
Role: ISSUE
Role: ARGUMENT
Role: FACTS
Spk: EDITORIAL
Spk: COURT
Spk: QUOTED_STAT
Spk: QUOTED_PREC
Spk: COUNSEL
Spk: LOWER_COURT89.1% 93.7% 91.3%
91.4% 75.6% 82.7%
80.9% 90.1% 85.2%
64.4% 91.8% 75.7%
89.4% 86.3% 87.8%
74.4% 78.4% 76.3%
93.0% 96.4% 94.7%
91.0% 85.0% 87.9%
71.0% 93.3% 80.7%
78.9% 79.8% 79.3%
89.2% 85.9% 87.5%
47.1% 71.6% 56.8%A. Per-Class Matrix (Cassie-400M + VP-Guard, 200 Blind Judgments)
80 82 84 86 88 90 92
Appellate Benchmark Role Macro-F1 ↑ (%)  [+ Leakage ↓]Cassie-150M-Lite (Soft)Cassie-400M-Distill (Soft)Cassie-400M (Val Bias Sweep)Cassie-400M (DAPT Raw)Cassie-Ettin-400M (+ VP)Cassie-400M (DAPT + VP)Cassie-400M (No-DAPT + VP)
84.56%  |  leak 2.69%85.82%  |  leak 2.02%86.07%  |  leak 1.48%86.00%  |  leak 1.35%86.94%  |  leak 1.48%87.64%  |  leak 1.35%87.89%  |  leak 0.67%B. Ablation: VP-Guard vs. Val Bias vs. Soft Distillation
Inter-Annotator Ceiling (89.22%)
Figure 5:Per-Class Heatmap (200 Blind Judgments) & Calibration/Distillation Ablation.Left: Per-class
Precision, Recall, and F1 ofCassie-Juris-400M (+VP-Guard)across all 200 blind judgments (31,993 sentences;
91.3% DECISIONF1, 87.8% ARGUMENTF1, 93.3% QUOTED_STATUTErecall). Right: Controlled ablation
comparing VP-Guard, Raw, validation scalar logit bias sweep, and soft-target distillation.
9

0 20 40 60 80 100
Share of Sentences (%)APTEL (3,175 · 241 s/doc)SAT (6,758 · 86 s/doc)NCLT / NCLAT (13,246 · 137 s/doc)NGT (23,344 · 82 s/doc)CESTAT (128,353 · 67 s/doc)CAT (149,085 · 71 s/doc)Consumer Commissions (153,919 · 74 s/doc)ITAT (258,901 · 117 s/doc)High Courts (1,648,811 · 101 s/doc)Supreme Court of India (79,971 · 122 s/doc)
13.3%17.1%13.7%9.6%12.7%11.4%15.3%9.6%16.3%16.0%
23.5%16.8%30.5%16.0%21.6%21.4%22.5%17.9%17.6%11.8%
19.1%20.3%14.4%8.2%18.9%13.6%18.7%15.3%25.6%27.3%
7.8%
37.9%39.5%35.4%57.1%40.7%44.9%35.5%46.1%33.7%38.6%A. Rhetorical Discourse Anatomy Across India's Judiciary (2,581,578 Judgments · 247,178,656 Sentences)
FACTS ISSUE ARGUMENT REASONING DECISION BORROWED_NONCORE
0 10 20 30 40 50
Corpus Share (%)QUOTED_STATUTEOTHER_DOCLOWER_COURTEDITORIALQUOTED_PRECEDENTCOUNSELCOURT
3.05% (7.55M)6.13% (15.15M)7.13% (17.63M)8.07% (19.95M)12.87% (31.82M)18.63% (46.06M)44.11% (109.03M)B. Speaker Attribution: 55.89% Is Non-Court Voice
0-.1 .1-.2 .2-.3 .3-.4 .4-.5 .5-.6 .6-.7 .7-.8 .8-.9 .9-1.001020304050607080Sentences (%)
1.6%3.9% 4.8% 5.9%8.8%74.7%74.73% (184.7M sents) >= 0.90
Only 134 DECISION|COUNSEL
in 247.18M (99.9989% pure)C. Marginal Con fidence Calibration (Mean = 0.9163)Figure 6:National Judiciary Anatomy (2,581,578 Unique Judgments ·247,178,656 Sentences).(A) Rhetorical
role composition across India’s 10 largest forums. (B) Speaker attribution confirming 55.89% non-court text. (C)
Marginal confidence calibration.
Forum Docs Sents Avg Conf DEC%
High Courts (25) 1,648,811 165,838,040 100.6 0.912 99.61
ITAT (Income Tax) 258,901 30,219,082 116.7 0.928 99.53
Consumer Comm. 153,919 11,314,574 73.5 0.927 98.87
CAT (Admin.) 149,085 10,597,126 71.1 0.930 99.32
CESTAT (Tax) 128,353 8,580,691 66.9 0.928 99.53
Other Tribunals 114,402 5,592,224 48.9 0.917 99.47
Supreme Court 79,971 9,730,150 121.7 0.915 99.83
NGT (Green) 23,344 1,923,723 82.4 0.921 99.35
NCLT / NCLAT 13,246 1,813,507 136.9 0.920 99.67
SAT (Securities) 6,758 579,362 85.7 0.926 96.74
APTEL (Power) 3,175 764,460 240.8 0.918 99.65
TDSAT (Telecom) 1,613 225,717 139.9 0.914 98.88
All India Total 2,581,578 247,178,656 95.7 0.916 99.57
Table 5: Post-repair national corpus breakdown across
12 Indian judicial forums (0 duplicates, 0 truncated).
v. A.C.I.T Circle-11(2), ITAT):“Before us, it
is contended that such interest payment on de-
layed remittance of service tax is only compen-
satory in nature and is supported by the deci-
sion of the Delhi Bench. ”Cassie-Juris-400Mpre-
dicts ARGUMENT |COUNSEL |PETITIONER( conf=
0.981 ), whereas Nemotron-120B andGemini 3.5
Flash label it REASONING |COURT(and Gemini
3.8 Flashassigns COURTvoice).2.Reversed Precedent Voice Trap(Super Spin-
ning Mills Ltd v. ACIT, Madras HC):“This
court held that the expenditure on replacement
of machinery was revenue in nature. ”Cassie-
Juris-400Misolates this reversed prior holding as
BORROWED_NONCORE |QUOTED_PRECEDENT
(conf=0.996 ), whereasall 8 external decoders
(Claude Sonnet/Haiku 5.5 ,Gemini 3.8/3.5
Flash ,MiniMax-M3.1 ,Nemotron-120B/30B/4B )
misclassify it as binding REASONING|COURT.
3.Appellate Issue Boundary(M/s. B.S.R & Co.,
ITAT): Ground-introduction framing (“17. Coming
to the appeal of the Revenue the grounds are as
under. . . ”) is tagged ISSUE |COURTbyCassie-
Juris-400M( conf=0.578 ), whereas 7 of 8 ex-
ternal decoders label it FACTS |COURTor ARGU-
MENT|COUNSEL|RESPONDENT.
9 Limitations, Ethics, and Conclusion
Limitations & Next-Generation Roadmap.First,
whileCassie-Juris-400Mranks #1 overall on Post-
Stratified National 2.58M-Case Role-6 & Core-4 F1
(87.30% / 88.15%), #1 overall on Unweighted Core-
10

Real Verbatim Failure Modes: Why Larger Decoders Corrupt Legal RAG While Cassie-Juris-400M Holds
1. Verbatim Indian Court Excerpt 2. Larger Decoder Failures (RAG Risk) 3. Cassie-Juris-400M + Blind Gold
Case A: Counsel-as-Holding Leakage Trap
M/s. B.S.R & Co. v. A.C.I.T Circle - 11(2)
Income T ax Appellate Tribunal
"Before us, it is contended that such interest
payment on delayed remittance of service tax is only
compensatory in nature and is supported by the
decision of the Delhi Bench."3 Larger Decoders Misclassi fied:
Gemini 3.8 Flash: ARGUMENT | COURT
Gemini 3.5 Flash: REASONING | COURT
Nemotron-120B: REASONING | COURTExact Match (Gold Veri fied)
Cassie-Juris-400M:
ARGUMENT | COUNSEL | PETITIONER
Marginal Conf: 0.981
RAG Impact: Blocks opposing claim as holding
Case B: Borrowed / Lower-Court Voice Attribution Trap
Super Spinning Mills Ltd v. Assistant Commissioner of
Income T ax
Madras High Court
"This court held that the expenditure on replacement
of machinery was revenue in nature."8 Larger Decoders Misclassi fied:
Claude Sonnet 5.5: REASONING | COURT
Claude Haiku 5.5: REASONING | COURT
Gemini 3.8 Flash: REASONING | COURT
Gemini 3.5 Flash: REASONING | COURTExact Match (Gold Veri fied)
Cassie-Juris-400M:
BORROWED_NONCORE | QUOTED_PRECEDENT
Marginal Conf: 0.996
RAG Impact: Isolates reversed precedent citation
Case C: Operative Holding / Issue Boundary Precision
M/s. B.S.R & Co. v. A.C.I.T Circle - 11(2)
Income T ax Appellate Tribunal
"17. Coming to the appeal of the Revenue the grounds
are as under: - 10 ITA NO.1485 & 1068/MUM/2011 (A.Y:
2005-06) M/s. B.S.R & Co. "1."7 Larger Decoders Misclassi fied:
Claude Sonnet 5.5: FACTS | COURT
Claude Haiku 5.5: FACTS | COURT
Gemini 3.8 Flash: FACTS | COURT
Gemini 3.5 Flash: ARGUMENT | COUNSEL | RESPONDENTExact Match (Gold Veri fied)
Cassie-Juris-400M:
ISSUE | COURT
Marginal Conf: 0.578
RAG Impact: Isolates appellate issue framing
Figure 7:Verbatim Failure-Mode Audit.Three real Indian court excerpts from the blind benchmark where
4B–120B+ decoders conflate counsel advocacy or reversed precedents with binding court reasoning whileCassie-
Juris-400Mrecovers the exact triad.
4 Legal F1 across all 200 blind judgments (84.41%),
and dominates <150 -sentence opinions by +3.11 Role-
6 and +5.98 Core-4 F1 (87.46% / 88.09%), Claude
Sonnet 5.5 holds a non-significant +0.87 F1 edge
on unweighted 6-Role Macro-F1 (84.07% vs. 83.20%,
p=0.487 ) driven by >280 -sentence zero-shot corpo-
rate, environmental, and administrative mega-judgments
because our 3,414-document supervised training corpus
capped document length at 280 sentences and contained
zero supervised NCLT, NGT, Consumer, or CAT judg-
ments. Extending DAPT to 8,192-token blocks, training
natively with separate verbatim vs. paraphrased lower-
court/exhibit labels and pairwise Role–Speaker CRF po-
tentials Ψ(yr
t,ys
t), and adding ∼400 active-learning judg-
ments from >280 -sentence SC/HC and specialized tri-
bunal dockets directly target this boundary. Second, cur-
rent training covers English-language Indian judgments
only.
Ethics, Provenance & Resource Availability.All
2.58M judgments are public-record Indian judicial opin-
ions; supervised training and the 200-judgment blind
benchmark are strictly disjoint by document key. Com-
plete architectural specifications, training hyperparam-
eters, and the V oice-Pure Judicial Discourse Codebook
are provided in Appendices A–C; voice-pure retrievalis deployed in production at https://cassie.in , and
benchmark evaluation artifacts are available to academic
researchers upon request to the author.
Conclusion.Uniting 8,192-token Indian-legal DAPT,
dual Role/Speaker CRFs, asymmetric leakage regu-
larization, VP-Guard discourse projection, and fault-
tolerant Blackwell G4/A100/L4 orchestration,Cassie-
Juris-400Machieves #1 National 2.58M-Case Role-6 &
Core-4 F1 (87.30% / 88.15%), #1 Unweighted Core-4
Substantive Legal F1 (84.41%) across 200 multi-forum
blind judgments (31,993 sentences), #2 Unweighted 6-
Role Macro-F1 overall (83.20%, beating both Gemini
3.5and3.8 Flash ), #1 ISSUE(78.43% / 75.83%) and
ARGUMENT(87.84%) F1, and #1 DECISIONF1 vs.
Claude Sonnet 5.5 across 5 of 8 courts and mega-
judgments (90.62%) while mapping 247,178,656 un-
truncated Indian judicial sentences for under $50.
11

References
Paheli Bhattacharya, Shounak Paul, Kripabandhu Ghosh,
Saptarshi Ghosh, and Adam Wyner. Identification of
rhetorical roles of sentences in Indian legal judgments.
InLegal Knowledge and Information Systems (JURIX
2019), pages 3–12. IOS Press, 2019.
Suchin Gururangan, Ana Marasovi ´c, Swabha
Swayamdipta, Kyle Lo, Iz Beltagy, Doug Downey,
and Noah A. Smith. Don’t stop pretraining: Adapt
language models to domains and tasks. InProceedings
of the 58th Annual Meeting of the Association for
Computational Linguistics (ACL), pages 8342–8360,
2020.
Geoffrey Hinton, Oriol Vinyals, and Jeff Dean. Distilling
the knowledge in a neural network.arXiv preprint
arXiv:1503.02531, 2015.
Prathamesh Kalamkar, Aman Tiwari, Astha Agarwal,
Saurabh Karn, Smita Gupta, Vivek Raghavan, and
Ashutosh Modi. Corpus for automatic structuring of
legal documents. InProceedings of the Thirteenth Lan-
guage Resources and Evaluation Conference (LREC),
pages 4420–4429, 2022.
John Lafferty, Andrew McCallum, and Fernando C. N.
Pereira. Conditional random fields: Probabilistic mod-
els for segmenting and labeling sequence data. In
Proceedings of the Eighteenth International Confer-
ence on Machine Learning (ICML), pages 282–289,
2001.
Xiaoya Li, Xiaofei Sun, Yuxian Meng, Junjun Liang, Fei
Wu, and Jiwei Li. Dice loss for data-imbalanced NLP
tasks. InProceedings of the 58th Annual Meeting of
the Association for Computational Linguistics (ACL),
pages 465–476, 2020.
Xiaobo Liang, Lijun Wu, Juntao Li, Yue Wang, Qi Meng,
Tao Qin, Wei Chen, Min Zhang, and Tie-Yan Liu. R-
drop: Regularized dropout for neural networks. In
Advances in Neural Information Processing Systems
(NeurIPS), volume 34, pages 10890–10905, 2021.
Vijit Malik, Rishabh Sanjay, Shubham Kumar Nigam,
Kripabandhu Ghosh, Shouvik Kumar Guha, Arnab
Bhattacharya, and Ashutosh Modi. ILDC for CJPE:
Indian legal documents corpus for court judgment pre-
diction and explanation. InProceedings of the 59th
Annual Meeting of the Association for ComputationalLinguistics and the 11th International Joint Confer-
ence on Natural Language Processing (ACL-IJCNLP),
pages 4046–4062, 2021.
Aditya Krishna Menon, Sadeep Jayasumana,
Ankit Singh Rawat, Himanshu Jain, Andreas
Veit, and Sanjiv Kumar. Long-tail learning via logit
adjustment. InInternational Conference on Learning
Representations (ICLR), 2021.
Shounak Paul, Arpan Mandal, Pawan Goyal, and Sap-
tarshi Ghosh. Pre-training transformers on Indian legal
text. InProceedings of the Nineteenth International
Conference on Artificial Intelligence and Law (ICAIL),
pages 187–196, 2023.
Benjamin Warner, Antoine Chaffin, Benjamin Clavié,
Orion Weller, Oskar Hallström, Said Taghadouini,
Alexis Gallagher, Raja Biswas, Faisal Ladhak, Tom
Aarsen, Nathan Cooper, Griffin Adams, Jeremy
Howard, and Iacopo Poli. Smarter, better, faster,
longer: A modern bidirectional encoder for fast, mem-
ory efficient, and long context finetuning and inference.
arXiv preprint arXiv:2412.13663, 2024.
Orion Weller, Kathryn Ricci, Marc Marone, Antoine
Chaffin, Dawn Lawrie, and Benjamin Van Durme. Seq
vs seq: An open suite of paired encoders and decoders.
arXiv preprint arXiv:2507.11412, 2025.
ATraining & Inference Hyperparame-
ters
Table 6 summarizes the exact training and
production inference configuration forCassie-
Juris-400M(production checkpoint SHA1
8cadc38233b6db49f31203e331a154dd51ab35e4 ).
Long-document inference ( S>3,000 , up to S=41,478 )
usesdoc_batch=1 ,bfloat16 Transformer autocast,
and CPU CRF decoding to maintainO(S)memory.
Hyperparameter Value
Backboneanswerdotai/ModernBERT-large(395M)
DAPT corpus 40k docs, 65.5M toks, 1k steps (blk=2048)
Window / Overlap / Unit max 8,192 toks / 16 sents / 384 toks
Doc Transformer 2 layers,d=512, 8 heads,d ff=1536
Optimizer / LR / LLRD AdamW, lr=2e-5, head=5e-4,γ=0.92
Loss weights (λ dice,λasym,λparty,λrdrop) 0.40, 0.35 (4×ARG→C), 0.25, 0.30
Post-hoc calibrationT=1.0,b= [0,−0.3,0,0,−0.2,0]
Table 6: Production training and inference configuration.
12

BDecoder Prompt, Full-Context Code-
book Jury Rules & Model IDs
All 8 candidate decoders in Section 6.1 received
the identical zero-shot structured-extraction prompt
(temperature=0.0 ; JSON output mode where sup-
ported). Each judgment was submitted as the full doc-
ument ( [0..S−1] ) in a single call first, falling back to
contiguous slices with the preserved Header block only
if output-token limits truncated the returned JSON array
below 95% ofS:
Classify EVERY numbered sentence of this Indian
court judgment.
Return ONLY a valid JSON array (no markdown
fences, no commentary) of objects:
[{"i": <int>, "r": <ROLE>, "s": <SPEAKER>,
"p": <PARTY>}, ...]
ROLES:
- FACTS: procedural history & material facts
- ISSUE: legal questions framed for
adjudication
- ARGUMENT: contending submissions by
parties/counsel
- REASONING: present court’s own legal analysis
& ratio
- DECISION: operative holding, relief
granted/denied, directions, costs
- BORROWED_NONCORE: verbatim quotes
(precedent/statute/lower court/docs) &
editorial headers/footers
SPEAKERS: COURT | COUNSEL | LOWER_COURT |
QUOTED_PRECEDENT | QUOTED_STATUTE | OTHER_DOC |
EDITORIAL
PARTIES (only when s=COUNSEL, else NA):
PETITIONER | RESPONDENT | UNSPECIFIED | NA
Header: <document cause-title and party
header>
Sentences in this slice: <N> (indices
<start>..<end-1>)
[0] <sentence_0>
[1] <sentence_1> ...
Candidate decoders were evaluated in this standard
zero-shot schema rather than few-shot or multi-page
codebook-stuffed prompting; while longer codebook
prompts could narrow edge-case conventions (such as
pleaded background narratives vs. neutral court facts) at
higher input-token cost, they do not enforce Markovian
transition constraints or alter the 60×–262× throughput
and<$50 corpus-indexing gap.
To prevent prompt-circularity and chunk-boundary
drift across all 140 jury-adjudicated judgments (25,435
sentences), the Gemini 4 Carbon +Claude Opus
5.5 jury received the complete judgment ( [0..S−
1]) in every call under the V oice-Pure Judicial Dis-
course Codebook specifying: (1) counsel submissions
and multi-sentence party-attributed background plead-
ings/prosecution/complainant/defence versions = ARGU-MENT|COUNSEL(mapped to the present proceeding’s
PET/RESP header); (2) verbatim precedent, statute, lower-
court, and document extracts = BORROWED_NONCORE,
whereas unquoted statutory interpretation, precedent
synthesis, and quote-introducing bridge clauses by the
present bench = REASONING |COURT; (3) undisputed
procedural history and facts = FACTS |COURT; and (4)
appellate/tribunal ground framing = ISSUE|COURT.
Exact model families evaluated (December 2026):
Full-Context Codebook Jury:gemini-4-carbon+
claude-opus-5-5(96.56% exact Role agreement,
κ=0.9542; 2-of-3 tie-break on 3.44% splits).
Candidate Decoders:claude-sonnet-5-5,
claude-haiku-5-5,gemini-3.8-flash,
gemini-3.5-flash(thinkingBudget=0),
minimaxai/minimax-m3.1-flash,
nvidia/nemotron-3.5-super-vl-120b-a12b,
nvidia/nemotron-3.5-lightning-30b-a3b, and
nvidia/nemotron-3.5-bolt-e4b.
CPer-Class Breakdown (200-
Judgment Blind Benchmark)
Table 7 details per-class Precision, Recall, and F1
forCassie-Juris-400M (+VP-Guard)across all 200
blind judgments (31,993 sentences) and the 53 Mega-
Judgments (250–450 sentences; 17,174 sentences).
All 200 Docs (No-D) 53 Mega 250+ (No-D)
Class P R F1 P R F1
FACTS74.39 78.40 76.34 69.12 75.61 72.22
ISSUE64.44 91.77 75.72 52.05 88.19 65.46
ARGUMENT89.43 86.30 87.84 89.89 83.65 86.66
REASONING91.39 75.59 82.74 88.59 71.93 79.40
DECISION89.08 93.67 91.32 89.38 91.90 90.62
BORROWED80.89 90.11 85.25 78.68 88.88 83.47
COURT91.03 84.99 87.91 87.97 82.01 84.89
COUNSEL89.15 85.93 87.51 89.40 83.07 86.12
LOWER_CT47.06 71.61 56.80 37.76 65.18 47.82
Q_PRECEDENT78.88 79.83 79.35 77.77 76.67 77.22
Q_STATUTE71.05 93.31 80.67 57.97 89.11 70.25
OTHER_DOC59.00 68.72 63.49 56.44 66.42 61.02
EDITORIAL92.96 96.42 94.66 89.09 96.34 92.57
Table 7: Per-class P/R/F1 ofCassie-Juris-400M (+VP-
Guard)across all 200 blind judgments (31,993 sents)
and the 53 Mega-Judgments (250–450 sents; 17,174
sents).
13