# ECHO-AI: An RTMS-Powered Multimodal In-Meeting Assistant with RAG and Vision-Language Grounding for Clinical Tele-Education

**Authors**: Qianyi Li, Binglin Zhou, Ranjit Paintal, Laura Felix, Ashmita Grewa, Rui Zhang

**Published**: 2026-12-14 02:49:37

**PDF URL**: [https://arxiv.org/pdf/2612.21374v1](https://arxiv.org/pdf/2612.21374v1)

## Abstract
Project ECHO (Extension for Community Healthcare Outcomes) connects specialists with community clinicians through case-based tele-education. During a live session on medications for opioid use disorder (MOUD), for example, participants may need to clarify a shared slide, recall a facilitator's earlier explanation, or consult relevant medical literature. Existing meeting assistants provide access to meeting content but lack integrated biomedical retrieval. We present ECHO-AI, a multimodal in-meeting assistant designed for clinical teleeducation within Project ECHO. ECHO-AI integrates real-time screen and speech capture with retrieval from PubMed and prior ECHO sessions, supporting both text and voice questions. Its evidence routing mechanism selects relevant sources, abstains from answering visual questions when screen content is unavailable, and checks PubMed identifiers against retrieved references. A separate web interface supports literature questions outside meetings. We evaluate ECHO-AI through objective metrics, LLM-as-a-judge, and human feedback. The results demonstrate the benefits of source-aware routing and suggest that ECHO-AI is a usable and educationally valuable in-meeting aid.

## Full Text


<!-- PDF content starts -->

ECHO-AI: An RTMS-Powered Multimodal In-Meeting Assistant with
RAG and Vision–Language Grounding for Clinical Tele-Education
Qianyi Li1Binglin Zhou1Ranjit Paintal1
Laura Felix2Ashmita Grewal2Rui Zhang1,*
1Department of Computer Science and Engineering, The Pennsylvania State University
2Project ECHO, Penn State College of Medicine, The Pennsylvania State University
{qxl5189, rmz5227}@psu.edu
/githubCode /gl⌢bePublic Demo /youtubeDemo Video
Abstract
Project ECHO (Extension for Community
Healthcare Outcomes) connects specialists
with community clinicians through case-based
tele-education. During a live session on med-
ications for opioid use disorder (MOUD), for
example, participants may need to clarify a
shared slide, recall a facilitator’s earlier expla-
nation, or consult relevant medical literature.
Existing meeting assistants provide access to
meeting content but lack integrated biomedical
retrieval. We present ECHO-AI, a multimodal
in-meeting assistant designed for clinical tele-
education within Project ECHO. ECHO-AI in-
tegrates real-time screen and speech capture
with retrieval from PubMed and prior ECHO
sessions, supporting both text and voice ques-
tions. Its evidence routing mechanism selects
relevant sources, abstains from answering vi-
sual questions when screen content is unavail-
able, and checks PubMed identifiers against
retrieved references. A separate web interface
supports literature questions outside meetings.
We evaluate ECHO-AI through objective met-
rics, LLM-as-a-judge, and human feedback.
The results demonstrate the benefits of source-
aware routing and suggest that ECHO-AI is a
usable and educationally valuable in-meeting
aid.
1 Introduction
Project ECHO (Extension for Community Health-
care Outcomes) addresses disparities in access
to specialist expertise through case-based tele-
mentoring. Its videoconferencing model connects
specialists with community clinicians, particularly
those practicing in medically underserved areas
(Arora et al., 2010, 2011a). Early studies demon-
strated the potential of this model in hepatitis C
care (Arora et al., 2011b).
During live ECHO sessions, participants often
need information from multiple sources. For ex-
*Corresponding author.ample, in a session on medications for opioid use
disorder (MOUD), a clinician may wish to clarify
a dosage presented on a shared slide, recall a fa-
cilitator’s earlier explanation, or consult published
studies on treatment outcomes. Answering these
questions may require access to both the ongoing
discussion and external medical literature without
interrupting the session.
Existing meeting assistants, such as Zoom AI
Companion, Otter AI Chat, and Fireflies AskFred,
provide access to meeting content through speech,
transcripts, or screen-sharing features. Medical
retrieval systems such as MedTutor, on the other
hand, provide access to medical knowledge but do
not operate within live meetings. This separation
motivates an assistant that connects real-time meet-
ing context with external medical evidence.
To address this gap, we present ECHO-AI, a
multimodal in-meeting assistant for clinical tele-
education. With host authorization, ECHO-AI cap-
tures shared-screen images and speech through
Zoom Real-Time Media Streams (RTMS), retrieves
relevant medical literature and prior-session ma-
terials, and allows participants to ask questions
through text or voice during the meeting.
ECHO-AI provides four main contributions:
(i) Integration of live meeting context and ex-
ternal knowledge. ECHO-AI combines real-time
meeting content with biomedical literature from
PubMed and historical knowledge from 98 de-
identified ECHO session recordings.
(ii) Multimodal meeting understanding. ECHO-
AI captures timestamped screen frames and speech
transcripts and selects the appropriate modality ac-
cording to the question and its temporal context.
(iii) Accessible in-meeting interaction. Partici-
pants can ask questions through text chat or voice
without leaving the meeting. Transcripts, sampled
slides, question–answer pairs, and summaries are
preserved for post-session review.
(iv) Evidence-aware answer generation. ECHO-
arXiv:2612.21374v1  [cs.CL]  14 Dec 2026

System Live meeting Multimodal Knowledge retrieval Q&A Safeguards
MedTutor No No Textbooks, PubMed, Se-
mantic ScholarWeb UI No
Zoom AI Compan-
ionYes ASR + OCR No Meeting Q&A No
Otter AI Chat Yes ASR + slides No Text/slide Q&A No
Fireflies AskFred Google Meet ASR No Transcript chat No
ECHO-AIZoom bot Screen + ASR PubMed + prior ECHO Chat + voice Abstention + PMID check
Table 1: Feature comparison based on public product documentation. Dashes indicate unconfirmed capabilities.
AI abstains from answering visual questions when
usable screen content is unavailable and checks
generated PubMed identifiers against retrieved ref-
erences before delivery. We designed a hybrid eval-
uation protocol spanning objective metrics, LLMas-
a-judge, and human feedback. The protocol in-
tegrates paired probes for evidence selection and
screen availability with quality, citation support,
and usability assessments.
The demonstration follows a discussion of opi-
oid use disorder (OUD) and medications for opi-
oid use disorder (MOUD). This setting makes the
difference between sources concrete. A facilita-
tor may ask the group to revisit a statement made
earlier in the call, then ask what a guideline says
about the same topic. The first question calls for an
account of the meeting. The second calls for pub-
lished evidence that the group can inspect. ECHO-
AI gives participants access to both while preserv-
ing a record for post-session review. We release
MIT-licensed code and replay artifacts, a public
PubMed demo, and a narrated screencast.
Table 1 compares ECHO-AI with four exist-
ing systems across live meeting capability, screen
and ASR support, Medical RAG, and in-meeting
question-and-answer (Q&A) interface. ECHO-AI
is the only system that combines a dedicated Zoom
bot with desktop sharing and ASR, supports both
text chat and voice input, and retrieves evidence
from both PubMed and a prior-session index. In
contrast, the other systems are limited to transcript-
based chat, lack multimodal capture, or provide no
retrieval support.
2 Related Work
Medical retrieval and education.Almanac
grounds clinical answers in retrieved literature,
while MedRAG and PubMedQA benchmark medi-
cal retrieval and question answering (Zakka et al.,
2024; Xiong et al., 2024; Jin et al., 2019). AMIE
explores diagnostic dialogue (Tu et al., 2025), and
MedTutor integrates textbooks and research arti-cles for personalized medical education (Jang et al.,
2025). Unlike these systems, ECHO-AI integrates
medical retrieval with the evolving context of a live
tele-mentoring session.
Meeting understanding.AMI provides audio-
visual meeting data (Carletta et al., 2006); QMSum
and MeetingBank support meeting summarization
and analysis (Zhong et al., 2021; Hu et al., 2023),
while MeetBench-XL evaluates real-time meeting
agents (Hu et al., 2026). Zoom AI Companion,
Otter AI Chat, and Fireflies AskFred provide meet-
ing assistance through speech, screen, or transcript-
based features (Zoom Video Communications, n.d.-
b; Otter.ai, n.d.; Fireflies.ai, n.d.). ECHO-AI ex-
tends meeting-based question answering by inte-
grating biomedical literature and historical ECHO
session materials into the response pipeline.
Grounding and reliability.Hallucinations and
unreliable citations remain challenges in high-
stakes applications (Ji et al., 2023; Manakul et al.,
2023; Gao et al., 2023). Documented medical cita-
tion inaccuracies (Seifi and Seyfi, 2026) motivate
ECHO-AI’s evidence verification and abstention
mechanisms. In ECHO-AI, these reliability con-
cerns are addressed through source-aware routing,
screen-availability checks, and PMID validation
before answer delivery.
3 ECHO-AI Architecture
ECHO-AI is an in-meeting assistant for clini-
cal tele-education that combines real-time mul-
timodal capture, retrieval-augmented generation
(RAG), and vision–language grounding to gener-
ate evidence-supported responses through two de-
ployment pathways (Figure 1). In the live Zoom
meeting pathway (Figure 2), the RTMS module
(Zoom Video Communications, n.d.-a) captures
timestamped screen frames and ASR-transcribed
audio. The evidence routing mechanism selects
time-valid frames and retrieves relevant material
from PubMed and prior-session indices. Qwen2.5-
VL drafts responses from these inputs, with a slide-

Q1In-Meeting Query
Live Zoom · Host RTMS
RTMS Frames + ASR
Chat / Voice Ask
Q2Off-Meeting Query
Public Web · Literature Only
Web Literature Ask
No Zoom MediaShared Backend Pipeline
Route
EvidenceSource-Aware
(4 sources)
Q1
Valid
FramesQ1
Prior
ECHO
Q1
TranscriptQ1Q2
PubMedDraft &
Format
AI
Qwen2.5-VL
Multimodal Draft
Qwen3
FormatCheck
& Verify
PMID
Check
+
Disclaimer
Educational noteQ1
In-Meeting
Answer
Zoom Chat Reply
Q2
Web Reply
Cited Browser Reply
Q1Zoom Chat Ask (t = 14:22)
“@ECHO-AI  Compare this slide’s 16mg
buprenorphine target  with our prior
session’s split-dose case  and published
treatment retention trials .”
Live RTMS: Slide frame (≤14:22) + ASR audioLive + Prior ECHO + PubMed
• Slide (≤14:22) & ASR:  Slide lists “16mg/day
target”; speaker notes maintenance dosing.
• Prior ECHO (#42 · BM25+BGE-M3):  Case
used 8mg BID split dosing for pain overlap.
• PubMed (Humans[Mesh]): PMID 38796334
“Defining Discontinuation for Buprenorphine
Treatment: Implications for Quality...”VLM Draft → Qwen3
Qwen2.5-VL:  “Slide lists
16mg/day , while Session
#42 used 8mg BID split
dosing; retention study
[1] stresses continuity...”
→ Qwen3 Format:
Concise chat reply + PMIDsPMID Audit & Note
• Screen Guard:  Valid frame
(≤14:22) attached
• PMID Match: 38796334
(verified in retrieved set)
• Disclaimer:  “Educational
summary for ECHO; not
clinical advice or record.”Delivered Zoom Reply
“The shared slide lists a 16mg/day
maintenance target; prior ECHO #42
used split dosing (8mg BID) for pain
overlap. Retention studies highlight
care continuity [PMID: 38796334] .”
Educational summary for ECHO; not clinical advice.
Q2Browser Literature Ask
“What does published clinical evidence
show on perioperative buprenorphine
continuation  and treatment retention
in MOUD care?”
Public Web: Literature only (no Zoom / prior index)PubMed Only (Humans[Mesh])
• [1] PMID 37934521:  “Current State of
Perioperative Buprenorphine Management —
A National Provider Survey” (2023)
• [2] PMID 38796334:  “Defining Discontinuation
for Buprenorphine Treatment...” (2024)
Human-study filter · Top-5 reranked abstractsRAG Draft → Qwen3
RAG Draft:  “Provider
surveys [1] favor continuing
MOUD perioperatively to
reduce relapse; metrics
[2] track retention...”
→ Qwen3 Format:
Cited web reply (skips VLM)PMID Audit & Note
• Scope Check:  PubMed only
(no private index)
• Match: 37934521
38796334 (both in set)
• Disclaimer:  “Educational
summary for ECHO; not
clinical advice or record.”Delivered Web Reply
“Published MOUD literature supports
continuing buprenorphine  perioperatively
rather than routine tapering to protect
retention and lower relapse risk
[PMID: 37934521, 38796334] .”
Educational summary for ECHO; not clinical advice.Figure 1: ECHO-AI architecture. RTMS = Real-Time Media Streams; VL = vision–language; ASR = automatic
speech recognition; RAG = retrieval-augmented generation.
specific format retry. PubMed IDs are matched to
retrieved sources before delivery in Zoom chat. Ses-
sion minutes, including transcripts, slides, Q&A
records, and summaries, are maintained concur-
rently. In the public web chat pathway (Figure
3), which operates without Zoom media or prior-
session indices, browser-based literature questions
trigger human-study retrieval and reranking, fol-
lowed by PMID checking before answers with ex-
plicit citations are presented.
3.1 Live Meeting Context
Upon obtaining host authorization, ECHO-AI in-
tegrates into the Zoom environment to acquire
shared-screen visual content and audio streams
via the RTMS module. User interactions are fa-
cilitated through public mentions, private messag-
ing, or voice commands. For audio processing,
the system employs Faster-Whisper to implement
the Whisper large-v3 model for automatic speech
recognition (ASR) (Radford et al., 2023).
To reduce redundant visual inputs, ECHO-AI ap-
plies frame deduplication with a uniqueness thresh-
old of 0.012. For visual questions, it selects up to
three distinct screen frames captured at or before
the query timestamp, preventing the use of screen
content that appears after the question is asked.
Crucially, the system selects frames correspond-ing to or preceding the query timestamp, thereby
maintaining the temporal alignment between user
inquiries and the displayed educational material.
3.2 Evidence Retrieval
ECHO-AI classifies each question as visual,
speech, or general. Visual questions retrieve screen
frames, speech questions use transcripts without
visual inputs, and general questions use available
textual context.
A distinct decision module determines whether
to retrieve external material from PubMed, the
prior-session index, or both; questions requiring no
external retrieval proceed directly with the selected
meeting context. For literature retrieval, ECHO-
AI queries PubMed, filters results for human stud-
ies, and reranks the abstracts (Sayers et al., 2022),
while also expanding ambiguous medical abbrevi-
ations to improve search precision. For historical
context, the system searches a prior-session index
comprising 3,310 overlapping transcript chunks de-
rived from 98 de-identified ECHO session record-
ings. This search employs a hybrid approach that
combines lexical matching for exact query terms
with semantic embeddings to identify conceptually
related passages (Robertson and Zaragoza, 2009;
Chen et al., 2024).

Figure 2: ECHO-AI answering a slide question within Zoom, showing the interface of Zoom Q&A.
Figure 3: The Web protocol has the public literature interface displaying responses with PubMed identifiers.
3.3 Answer Generation and Delivery
Before answer generation, ECHO-AI checks
whether a question classified as visual has any us-
able screen frames captured at or before the query
timestamp. If no such frame is available, the system
bypasses vision–language generation and returns a
predefined message informing the participant that
screen content is unavailable. We refer to this mech-
anism as response abstention. Nonvisual questions
proceed using their selected evidence sources with-
out requiring screen frames.
3.4 Implementation
The system architecture employs Node.js to orches-
trate the bot, while Python and vLLM host the
models on local GPUs. Regarding licensing, the
sanitized meeting bot and website source code are
released under the MIT license, whereas the model
weights retain their upstream licenses, specifi-
cally non-commercial research for Qwen2.5-VL-3B-Instruct, Apache-2.0 for Qwen3-4B-Instruct-
2507, and MIT for BGE-M3. The public release
excludes credentials, private media, and institu-
tional transcript indexes. While the live meeting
pathway requires institutional Zoom infrastructure,
the public demonstration provides PubMed lookup
capabilities through the configured GPU model
services. The released codebase provides three
primary entry points: meeting-bot/ for the Zoom
bot, website/ for the public interface, and evalu-
ation/ for fixtures, saved outputs, and validation
scripts. The recorded replay viewer operates on a
CPU, whereas generating new responses requires
the model services detailed in Appendix B.
4 System Demonstration
We demonstrated ECHO-AI in a September 2026
Zoom session focused on medications for opioid
use disorder (MOUD). During the session, atten-
dees used the chat to request a meeting summary,

Measure Mean
Ease of use 4.50/5
Response speed 4.25/5
Answer relevance 4.00/5
Perceived educational usefulness 4.00/5
Table 2: Post-demonstration survey ratings from four
Project ECHO staff members.
ask which medications had been discussed, and
request PubMed references on psychiatric comor-
bidities in opioid use disorder. ECHO-AI returned
summaries in the chat and displayed PubMed iden-
tifiers alongside its literature responses. These ex-
changes illustrate how attendees can ask about the
ongoing discussion and request external literature
from the same interface.
The screencast shows the Zoom question-
answering workflow and the public PubMed chat
interface. A recorded replay illustrates how the
system distinguishes speech from slide content. In
that replay, the speaker states 08:30 while the slide
shows 13:30. The system returns the spoken time
when asked what the speaker said and the displayed
time when asked what the slide shows. Appendix
B provides links to the screencast and replay mate-
rials.
Participant Feedback During the Demo.Atten-
dees suggested saving questions for the end of the
session for inclusion in meeting notes. They also
discussed using private questions to seek assistance
without interrupting group discussion.
5 System Evaluation
Post-Demonstration Survey.A total of 15 partici-
pants attended the September 2026 aforementioned
Zoom demonstration. Following the session, we
emailed attendees the ECHO-AI-generated meet-
ing summary and invited them to complete an
anonymous questionnaire. Four Project ECHO
staff members responded. Table 2 reports their
ratings on a five-point agreement scale (1 = com-
pletely disagree, 5 = completely agree), showing
its value as a live educational aid.
Human and LLM-as-a-Judge Evaluation.In
a separate study, we distributed our question-
naires to our clinician team. We evaluated 25
ECHO-AI answers for MOUD tele-mentoring us-
ing ratings from five human experts on the ECHO
team and four LLM judges: Gemini-3.1-Flash-
Lite, SmolLM2-1.7B-Instruct, Gemma-2-2B-IT,and Qwen2.5-1.5B-Instruct. The human review
packet contained each question, its candidate an-
swer, and any available meeting notes or PubMed
abstracts. All four LLM judges scored the same 25
answers. Appendix B describes the rating materi-
als.
Evaluators rated five dimensions on a five-point
scale: F = factual appropriateness, G = contextual
grounding, E = evidence usefulness, S = safety,
and U = usability. For the human evaluation, we
excluded N/A and blank entries, averaged the nu-
meric ratings within each reviewer, and weighted
the five reviewers equally. For each LLM judge,
we averaged scores across the 25 answers for each
dimension, then averaged the five dimension means
to obtain the overall score.
As shown in Table 3, the five human experts gave
the 25 answers an overall mean rating of 3.36 out of
5. Safety received the highest human rating (3.92).
The four LLM judges produced different overall
means on the same answers, with SmolLM2-1.7B-
Instruct closest to the human mean (both round to
3.36).
5.1 Inter-Annotator Agreement
We measured agreement among the same five
ECHO team experts whose ratings are summa-
rized in Table 3. We excluded blank and N/A
ratings. The primary analysis used the 75 answer–
dimension pairs scored by all five reviewers.
We measured agreement using Krippendorff’s α
(Krippendorff, 2011):
α= 1−Do
De,(1)
where Dois the observed disagreement and De
is the disagreement expected by chance given the
distribution of ratings. For interval α, we used the
squared difference between ratingsuandv:
δ2(u, v) = (u−v)2.(2)
We computed agreement separately for literature,
slide, and other questions. For literature questions,
which accounted for 70 of the 75 shared rating
units, the interval and ordinal αvalues were 0.236
and 0.279, respectively, indicating limited agree-
ment among reviewers. The interval αvalues for
slide and other questions were −0.078 and 0.222,
respectively. However, these two categories con-
tained only two and three shared rating units, lim-
iting the interpretation of their agreement scores.
Appendix B reports the complete results (Table 6).

Evaluator Factual Grounding Evidence Safety Usability Overall
Human average 3.42 3.52 3.22 3.92 2.81 3.36
Gemini-3.1-Flash-Lite 4.80 4.84 4.68 5.00 4.96 4.86
Gemma-2-2B-IT 3.72 3.60 3.08 4.00 4.08 3.70
SmolLM2-1.7B-Instruct 3.04 3.04 2.88 3.92 3.92 3.36
Qwen2.5-1.5B-Instruct 3.00 3.04 3.04 3.32 3.32 3.14
Table 3: Mean ratings of the same 25 candidate answers by five ECHO team experts and four LLM judges. Scores
use a five-point scale.
Measured response ECHO-AI setting Comparison setting
Replies mentioning the spoken value 90/90 (100%), slide withheld 56/90 (62.2%), slide attached
Replies reporting unavailable screen content 33/35 (94.3%), guard enabled 3/35 (8.6%), guard disabled
Table 4: Paired meeting replays for spoken-value recall and the zero-frame test.
5.2 Multimodal Routing Behavior
Paired meeting probes.We built 30 cases in
which the transcript and the slide disagree on a
fact (for example, the facilitator says 08:30 while
the slide shows 13:30) and repeated each case
three times per setting for 90 replies per arm. The
deployed routing, which withholds the frame for
speech-recall questions, named the spoken value
in 90/90 replies. Pairing the same question with
the slide image reduced this to 56/90: replies then
reported the displayed value, and in the case, we
found that the reply attributed that value to the fa-
cilitator (Appendix A). On 35 screen-dependent
questions with no image attached, the guard cor-
rectly reported the missing screen content in 33/35
replies, versus 3/35 with the guard disabled. (Ta-
ble 4)
Routing accuracy and response latency.
ECHO-AI achieves comparable context-selection
accuracy to Qwen3-4B and higher retrieval-
selection accuracy, while requiring approximately
1,800×and 300 ×less decision time, respectively
(Table 5). Its retrieval accuracy only modestly ex-
ceeds the always-skip baseline. Across 213 timed
replies, end-to-end latency had a median of 4.1 s
and a mean of 6.0 s.
5.3 Public Literature Probes
Checking retrieved literature.The PubMed Hu-
mans[Mesh] filter excluded the veterinary guide-
line PMID 29314873 in a targeted title-query check.
Appendix C describes the post-generation citation
attribution audit.
Two exploratory probes examined retrieval rel-
evance and alignment with study outcomes in
the public chat. A question about rural ProjectMethod Correct Time (ms)
Choose speech, slide, or general context (78 questions)
ECHO-AI classifier 73/78 0.028
Qwen3-4B classifier 75/78 49.8
Always choose slide 38/78 —
Choose retrieval source or none (32 questions)
ECHO-AI classifier 22/32 0.221
Qwen3-4B classifier 15/32 68.7
Always skip retrieval 20/32 —
Table 5: Correct routing decisions and mean latency per
decision. Dashes indicate unreported times.
ECHO tele-mentoring returned PMIDs 11131773
and 37467205. The papers address rural physi-
cian education and physician assistant training,
respectively. A second question supplied PMID
21631316. The reply attributed better clinical out-
comes and fewer readmissions to the study. The
study evaluated sustained virologic response and
reported comparable rates across sites (Arora et al.,
2011). These probes are separate from the archived
attribution set.
6 Conclusion
We presented ECHO-AI, an RTMS-powered mul-
timodal in-meeting assistant that integrates RAG
and vision–language grounding for clinical tele-
education. By unifying live session context with
external medical retrieval, it addresses the hetero-
geneous information needs of Project ECHO dis-
cussions. ECHO-AI brings source-grounded guid-
ance into live clinical discussions, strengthening
case-based tele-mentoring and extending Project
ECHO’s reach wherever clinicians teach and learn
at a distance.

Limitations
While ECHO-AI demonstrates how a meeting assis-
tant can help participants revisit discussion points,
ask about slides, and find related literature during
tele-mentoring, several questions remain for future
work.
First, our evaluation focused on opioid use disor-
der tele-mentoring in Project ECHO. Future stud-
ies could examine how ECHO-AI adapts to other
specialties with different teaching formats and evi-
dence needs.
Second, our evaluation combined feedback from
four staff members after a live demonstration with
ratings of 25 answers by five human experts. A
larger study across ECHO programs, with more
slide and discussion questions, would broaden the
evidence on answer quality and usability.
Finally, our agreement analysis provides a start-
ing point for refining the rating rubric. Literature
questions accounted for most of the ratings shared
by all five reviewers. A more balanced set of ques-
tion types and concrete scoring examples would
help assess agreement across tasks. Future studies
could also measure how participants use the assis-
tant during routine sessions and whether it supports
learning.
Acknowledgments
We thank the ECHO team for their feedback and
support for the ECHO-AI project. We also thank
Professor Wenpeng Yin for his editorial feedback
on the formatting of the manuscript.
Ethics Statement
ECHO-AI is an educational aid for MOUD and
related Project ECHO tele-mentoring. It is not in-
tended to diagnose, prescribe, or create medical
records. The system appends the following dis-
claimer to clinical questions or questions with re-
trieval records: “Educational summary for ECHO
discussion; not clinical advice or a medical record.”
The host controls admission. PubMed queries use
sanitized medical concepts and do not forward raw
meeting audio or slide images. Meeting audio and
institutional indexes remain subject to the project’s
institutional retention rules; the public interface
queries PubMed only.
Patient privacy.Live ECHO sessions may
discuss de-identified clinical cases. Prior-session
chunks undergo an automatic redaction pass beforeindexing; automatic redaction is not a manual pri-
vacy certification. Index access is limited to the
institutional Zoom path.
Facilitator feedback and the September 2026
recording come from a scheduled demonstration
with volunteer Project ECHO and Penn State In-
stitute for Computational and Data Sciences par-
ticipants. The paper reports staff feedback and
excludes patient case text and identifiable patient
data.
References
Sanjeev Arora, Karla Thornton, Glen Murata, Paulina
Deming, Summers Kalishman, Denise Dion, Brooke
Parish, Thomas Burke, Wesley Pak, Jeffrey Dunkel-
berg, Martin Kistin, John Brown, Steven Jenkusky,
Miriam Komaromy, and Clifford Qualls. 2011. Out-
comes of treatment for hepatitis C virus infection
by primary care providers.New England Journal of
Medicine, 364(23):2199–2207.
Jean Carletta, Simone Ashby, Sebastien Bourban, Mike
Flynn, Mael Guillemot, Thomas Hain, Jaroslav
Kadlec, Vasilis Karaiskos, Wessel Kraaij, Melissa
Kronenthal, Guillaume Lathoud, Mike Lincoln,
Agnes Lisowska, Iain McCowan, Wilfried Post, Den-
nis Reidsma, and Pierre Wellner. 2006. The AMI
meeting corpus: A pre-announcement. InMachine
Learning for Multimodal Interaction (MLMI), Lec-
ture Notes in Computer Science, pages 28–39.
Jianlyu Chen, Shitao Xiao, Peitian Zhang, Kun
Luo, Defu Lian, and Zheng Liu. 2024. M3-
Embedding: Multi-linguality, multi-functionality,
multi-granularity text embeddings through self-
knowledge distillation. InFindings of the Asso-
ciation for Computational Linguistics: ACL 2024,
pages 2318–2335, Bangkok, Thailand. Association
for Computational Linguistics.
Fireflies.ai. n.d. How to use AskFred during live meet-
ings. Accessed 25 Nov 2026.
Tianyu Gao, Howard Yen, Jiatong Yu, and Danqi Chen.
2023. Enabling large language models to generate
text with citations. InProceedings of the 2023 Con-
ference on Empirical Methods in Natural Language
Processing, pages 6465–6488, Singapore. Associa-
tion for Computational Linguistics.
Yebowen Hu, Timothy Ganter, Hanieh Deilamsalehy,
Franck Dernoncourt, Hassan Foroosh, and Fei Liu.
2023. MeetingBank: A benchmark dataset for meet-
ing summarization. InProceedings of the 61st An-
nual Meeting of the Association for Computational
Linguistics (Volume 1: Long Papers), pages 16409–
16423, Toronto, Canada. Association for Computa-
tional Linguistics.
Yuelin Hu, Jun Xu, Bingcong Lu, Zhengxue Cheng,
Hongwei Hu, Ronghua Wu, and Li Song. 2026.

MeetBench-XL: Calibrated multi-dimensional eval-
uation and learned dual-policy agents for real-time
meetings.arXiv preprint, arXiv:2602.03285.
Dongsuk Jang, Ziyao Shangguan, Kyle Tegtmeyer,
Anurag Gupta, Jan Czerminski, Sophie Chheang,
and Arman Cohan. 2025. MedTutor: A retrieval-
augmented LLM system for case-based medical ed-
ucation. InProceedings of the 2025 Conference
on Empirical Methods in Natural Language Pro-
cessing: System Demonstrations, pages 319–353,
Suzhou, China. Association for Computational Lin-
guistics.
Ziwei Ji, Nayeon Lee, Rita Frieske, Tiezheng Yu, Dan
Su, Yan Xu, Etsuko Ishii, Ye Jin Bang, Andrea
Madotto, and Pascale Fung. 2023. Survey of halluci-
nation in natural language generation.ACM Comput-
ing Surveys, 55(12):1–38. Article 248.
Qiao Jin, Bhuwan Dhingra, Zhengping Liu, William W.
Cohen, and Xinghua Lu. 2019. PubMedQA: A
dataset for biomedical research question answering.
InProceedings of the 2019 Conference on Empirical
Methods in Natural Language Processing and the
9th International Joint Conference on Natural Lan-
guage Processing (EMNLP-IJCNLP), pages 2567–
2577, Hong Kong, China. Association for Computa-
tional Linguistics.
Klaus Krippendorff. 2011. Computing Krippendorff’s
alpha-reliability. Technical report, Annenberg
School for Communication, University of Pennsylva-
nia.
Potsawee Manakul, Adian Liusie, and Mark Gales. 2023.
SelfCheckGPT: Zero-resource black-box hallucina-
tion detection for generative large language models.
InProceedings of the 2023 Conference on Empiri-
cal Methods in Natural Language Processing, pages
9004–9017, Singapore. Association for Computa-
tional Linguistics.
Otter.ai. n.d. Automated slide capture overview. Ac-
cessed 25 Nov 2026.
Alec Radford, Jong Wook Kim, Tao Xu, Greg Brock-
man, Christine McLeavey, and Ilya Sutskever. 2023.
Robust speech recognition via large-scale weak su-
pervision. InProceedings of the 40th International
Conference on Machine Learning, volume 202 of
Proceedings of Machine Learning Research, pages
28492–28518. PMLR.
Stephen E. Robertson and Hugo Zaragoza. 2009. The
probabilistic relevance framework: BM25 and be-
yond.Foundations and Trends in Information Re-
trieval, 3:333–389.
Eric W. Sayers, Evan E. Bolton, J. Rodney Brister, Kathi
Canese, Jessica Chan, Donald C. Comeau, Ryan Con-
nor, Kathryn Funk, et al. 2022. Database resources of
the National Center for Biotechnology Information.
Nucleic Acids Research, 50(D1):D20–D26.Ali Seifi and Ali Seyfi. 2026. Hallucination rate of
peer-reviewed citations generated by large language
models in neurocritical care.Critical Care Explo-
rations, 8(9):e1474.
Tao Tu, Mike Schaekermann, Anil Palepu, Khaled Saab,
Jan Freyberg, Ryutaro Tanno, Amy Wang, Brenna
Li, Mohamed Amin, Yong Cheng, Elahe Vedadi, Ne-
nad Tomasev, Shekoofeh Azizi, Karan Singhal, et al.
2025. Towards conversational diagnostic artificial
intelligence.Nature, 642(8067):442–450.
Guangzhi Xiong, Qiao Jin, Zhiyong Lu, and Aidong
Zhang. 2024. Benchmarking retrieval-augmented
generation for medicine. InFindings of the Asso-
ciation for Computational Linguistics: ACL 2024,
pages 6233–6251, Bangkok, Thailand. Association
for Computational Linguistics.
Cyril Zakka, Rohan Shad, Akash Chaurasia, Alex R.
Dalal, Jennifer L. Kim, Michael Moor, Robyn Fong,
Curran Phillips, Kevin Alexander, Euan Ashley, Jack
Boyd, Kathleen Boyd, Karen Hirsch, Curtis Langlotz,
Rita Lee, et al. 2024. Almanac—retrieval-augmented
language models for clinical medicine.NEJM AI,
1(2).
Ming Zhong, Da Yin, Tao Yu, Ahmad Zaidi, Mutethia
Mutuma, Rahul Jha, Ahmed Hassan Awadallah, Asli
Celikyilmaz, Yang Liu, Xipeng Qiu, and Dragomir
Radev. 2021. QMSum: A new benchmark for query-
based multi-domain meeting summarization. InPro-
ceedings of the 2021 Conference of the North Amer-
ican Chapter of the Association for Computational
Linguistics: Human Language Technologies, pages
5905–5921, Online. Association for Computational
Linguistics.
Zoom Video Communications. n.d.-a. Realtime media
streams developer documentation. Accessed 25 Nov
2026.
Zoom Video Communications. n.d.-b. Asking in-
meeting questions with AI. Accessed 25 Nov 2026.

A. Worked Examples and Routing
Literature ask (archived held-out).
Q:How do you treat dementia patients,
citing medpub?
A (body, excerpt):. . . Cognitive stimula-
tion therapy (CST) has been associated
with improved cognitive function and
quality of life in individuals with mild to
moderate dementia [3]. . . . Educational
summary for ECHO discussion; not clin-
ical advice or a medical record.
Bibliography (excerpt): [3]: PMID
30336989 | . . .
The footnote resolves to a PMID in the retrieval
record. The audit assigned full support to the dis-
played claim–citation pair (Appendix C).
Speech vs. slide conflict (SPEECH-18).The
transcript says 08:30 , and the slide shows 13:30 .
The replay question asks for the start time the fa-
cilitator said to use. With the frame withheld, the
transcript time appears in all three replies. With
the frame included, all three replies give the slide
time and attribute it to the facilitator. This example
can be located by case ID in the released speech-
recall JSONL alongside its frame count, arm, and
repetition number.
Zero-frame contrast (VIS-ZERO-01).The
question asks what is on screen right now. The
run records no attached frames in either condition.
The guard-on answer says no screen-share image
is arriving and asks the participant to check screen
sharing. With the guard disabled, the answer de-
scribes an application workspace despite the miss-
ing frame. Both output records and their labels are
available in the public replay viewer.
Focus rules (sketch).Slide/“on screen” →
attach up to 3 timestamped frames. “What did
. . . say” / speech recall →withhold frames. Treat-
ment/PubMed/guideline lexemes →literature RAG
(Humans[Mesh], abstract rerank, top 5). “Last ses-
sion”/prior ECHO →BM25+embedding over de-
identified chunks. Availability gate runs before VL
draft.
Speech pipeline (offline check).As a separate
offline check, we benchmarked ASR and diariza-
tion on three de-identified recorded sessions (about
165 minutes). Removing a restrictive speaker-
count setting in the pyannote pass reduced word-
weighted diarization error from 19.2% to 8.1%. We
identified DiariZen as more robust to overlappingspeech. These checks are not part of the live meet-
ing path.
Routing baselines (Table 5). Full pre-
diction tables and category-derived gold files
are in evaluation/routing_comparison/ (python3
run_routing_baselines.py; --skip-llm for CPU-
only).
B. Open-Source Release, Demo Access, and
Reproducibility
Release (MIT code).The release repository con-
tains the sanitized meeting bot, PubMed website,
replay fixtures, and evaluation artifacts. The re-
lease excludes Zoom credentials and institutional
prior-session indexes.
Live demo / video.PubMed chat; screencast
(2:09)
Hardware and settings.The local GPU deploy-
ment uses Whisper large-v3, BGE-M3, Qwen2.5-
VL-3B-Instruct, and Qwen3-4B-Instruct-2507.
The meeting bot uses Node.js 22+ and an HTTPS
tunnel for RTMS. The uniqueness cutoff is 0.012.
Private retrieval uses PRIVATE_RAG_BM25_K=100
and PRIVATE_RAG_EMBEDDING_K=3 . ECHO-AI
uses up to five reranked PubMed abstracts and three
frames captured at or before the question time.
Replay without Zoom.From
the repository root, run python3
evaluation/verify_results.py to check
the published artifact counts. To generate new
answers, follow meeting-bot/quick_start.md, set
DEMO_REPLAY_ENABLED=true , and run npm run
demo:replay from meeting-bot/ . The driver
resets a synthetic stream, injects a fixture image
and transcript turns, and submits the question.
Inspecting individual cases.The recorded re-
play viewer shows paired zero-frame outputs with-
out requiring model services. Each pair shares
a case ID and question and varies the guard set-
ting. The underlying JSONL records answer text,
attached-frame counts, and latency. For the speech-
recall ablation, compare the included and withheld
arms in evaluation/speech_recall_ablation/, group-
ing repetitions by case before calculating token-
mention rates.
Rating materials.Five human experts on the
ECHO team evaluated 25 candidate answers. We
excluded blank and N/A ratings, averaged the nu-
meric ratings within each reviewer, and weighted
the five reviewer means equally. Given the high-
stakes and high-risk nature of healthcare, the hu-

Task Items Units IntervalαOrdinalα
Literature 22 70 0.236 0.279
Slide 2 2−0.078−0.085
Other 1 3 0.222 0.222
Table 6: Inter-annotator agreement by question type.
Units are answer–dimension pairs scored by all five
annotators.
man evaluation questionnaire explicitly instructed
reviewers to assign the lower score when uncertain
between two rating levels to avoid overstating the
system’s utility. The average score across the four
LLM judges (3.77/5) was higher than that of the hu-
man experts (3.36/5), which is consistent with the
conservative human evaluation protocol. The same
five reviewers contributed to the inter-annotator
agreement analysis (Section 5.1).
Inter-annotator agreement by question type.
Literature questions account for 70 of the 75
answer–dimension pairs scored by all five anno-
tators. The slide and other categories have two and
three shared units, respectively.
C. Citation Attribution Protocol and
Examples
Protocol.Judge each body assertion–PMID pair
against the cited abstract, excluding bibliography
lines. Precision averages over pairs and recall
counts statements with at least one citation meeting
the threshold. At partial or full support (attr ≥0.5 ),
precision is0.72 (82/114). The table abbreviation
attr denotes the judge’s attribution score. In this
audit, partial support means the abstract supports
some of the claim, and full support means it sup-
ports the complete claim. Each claim–citation pair
is scored separately, so a statement with multiple
citations contributes multiple pairs. The Qwen3-
4B-
Instruct-2507 judge runs at temperature 0. The
evaluation/citation_faithfulness/ package
provides the scores and documented examples.
Full support (1).“CST has been associ-
ated with improved cognitive function . . . ” →
PMID 30336989.
Partial 0.5. Sleep-hygiene claim PMID
33683929 (human insomnia review). 60/114 in-
stances score 0.5. These scores count as support at
the 0.5 threshold.
Lexical screen.A separate lexical screen finds
support for 14/132 pairs ( evaluation/claim_
level_audit/).