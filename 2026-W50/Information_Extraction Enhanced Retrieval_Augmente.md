# Information-Extraction Enhanced Retrieval-Augmented Generation for Input-Query Determination of Surgical Risk Calculation Tools

**Authors**: Bo Yang, Konosuke Temmei, Shinji Takamune, Rui Sugeta, Miho Hashimoto, Akinori Kuriyama, Kengou Higashi, Toshiharu Sassa, Hideyuki Tanaka, Sumihiro Shirai, Hidehisa Soejima, Koichi Nakao, Shuhei Noyori, Junko Watanabe, Mieko Shimizu, Keiichirou Okamoto, Masahiro Kubo

**Published**: 2026-12-09 12:06:03

**PDF URL**: [https://arxiv.org/pdf/2612.14857v1](https://arxiv.org/pdf/2612.14857v1)

## Abstract
It is inefficient and expensive to have clinicians manually pull information from electronic medical records (EMRs) and decide the inputs for systems like surgical risk calculators, such as extracting relevant information from multiple EMR notes for deciding whether to input "yes" or "no" for "hypertension history" or "smoking history". Recent advances in large language models (LLMs) enable context aware extraction of relevant information from EMRs, but performance is suboptimal without task-specific fine-tuning. We propose a novel pipeline with retrieval-augmented generation (RAG) enhanced by related information extracted on the basis of named entity recognition (NER) and LLMs, for determining the input queries of surgical risk calculators automatically. The proposed methodology consists of two stages with a simple idea: the first stage identifies the scope of relevant information from a certain text, while the second stage makes decisions based on the information extracted in the first stage. Using anonymized real-world hospital data, we demonstrated the effectiveness of an information-extraction-based RAG approach that identifies input values by retrieving similar information together with examples of input values achieved precision, recall, and f1-score of 0.8258, 0.8356, and 0.8073, respectively, outperforming the best baseline that uses LLMs directly, which achieved 0.6404, 0.7009, and 0.6067.

## Full Text


<!-- PDF content starts -->

Information-Extraction Enhanced Retrieval-Augmented Generation
for Input-Query Determination of Surgical Risk Calculation Tools
Bo Yang1, Konosuke Temmei1, Shinji Takamune3, Rui Sugeta3, Miho Hashimoto3,
Akinori Kuriyama3, Kengou Higashi3, Toshiharu Sassa3, Hideyuki Tanaka3, Sumihiro Shirai3,
Hidehisa Soejima3, Koichi Nakao3, Shuhei Noyori1, Junko Watanabe1,
Mieko Shimizu1, Keiichirou Okamoto2, Masahiro Kubo1
Abstract— It is inefficient and expensive to have clinicians
manually pull information from electronic medical records
(EMRs) and decide the inputs for systems like surgical risk
calculators, such as extracting relevant information from mul-
tiple EMR notes for deciding whether to input "yes" or
"no" for "hypertension history" or "smoking history". Recent
advances in large language models (LLMs) enable context-
aware extraction of relevant information from EMRs, but
performance is suboptimal without task-specific fine-tuning. We
propose a novel pipeline with retrieval-augmented generation
(RAG) enhanced by related information extracted on the basis
of named entity recognition (NER) and LLMs, for determining
the input queries of surgical risk calculators automatically. The
proposed methodology consists of two stages with a simple idea:
the first stage identifies the scope of relevant information from
a certain text, while the second stage makes decisions based on
the information extracted in the first stage. Using anonymized
real-world hospital data, we demonstrated the effectiveness of
an information-extraction-based RAG approach that identifies
input values by retrieving similar information together with
examples of input values achieved precision, recall, and f1-score
of 0.8258, 0.8356, and 0.8073, respectively, outperforming the
best baseline that uses LLMs directly, which achieved 0.6404,
0.7009, and 0.6067.
I. INTRODUCTION
Determining input values for risk calculation tools—such
as surgical or health risk calculators—requires clinicians to
manually review relevant patient information in the electronic
medical records (EMRs) or electronic health records (EHRs),
a time-consuming process that increases their workload.
Hence, an effective and robust AI system is strongly de-
manded that can streamline documentation, reduce clinician
burden, and enable consistent staging. Recent progress in
deep learning-based generative AI, has enabled input queries
for risk calculators to be automatically determined by ana-
lyzing corresponding data from EHRs or EHRs [1][2]. Al-
though information-extraction technologies—such as named
1NEC Corporation, Tokyo, 108-8001 Japanbo-yang@nec.com
2NEC Solution Innovators, Ltd., Fukuoka city, Fukuoka, 810-0001 Japan
3Saiseikai Kumamoto Hospital, Kumamoto city, Kumamoto, 861-4193
Japan
© 2026 IEEE. Personal use of this material is permitted. Permission from
IEEE must be obtained for all other uses, in any current or future media,
including reprinting/republishing this material for advertising or promotional
purposes, creating new collective works, for resale or redistribution to
servers or lists, or reuse of any copyrighted component of this work in
other works.entity recognition (NER), relation extraction (RE), and event
extraction (EE)—offer effective means of converting unstruc-
tured plain text into structured knowledge, it remains chal-
lenging to accurately determine the input queries required
for downstream applications, including surgical and health
risk calculators [3].
Traditional approaches for extracting clinical information
are predominantly rule-based or dictionary-based, perform-
ing reasonably across many tasks [4]. Nevertheless, hand-
crafted rules often struggle to accommodate the broad vari-
ability inherent in clinical language. As machine learning has
rapidly advanced, bidirectional long short-term memory (Bi-
LSTM) networks have emerged as an effective approach for
NER to identify medical entities in unstructured text, owing
to their ability to capture both local and long-range contex-
tual relationships [5]. Bidirectional Encoder Representations
from Transformers (BERT) [6] and robustly optimized BERT
approach (RoBERTa) [7] are pretrained language models
widely used for extracting information; trained on large-scale
corpora, they yield semantically rich contextual embeddings
that benefit not only NER but also RE and EE tasks.
Recently, large language models (LLMs) trained on massive
unlabeled corpora have demonstrated impressive capabilities
on tasks such as information extraction, summarization,
and dialogue generation, often requiring little or no task-
specific annotation [8]. Despite these advances, for down-
stream training for specific domain adaptation, state-of-the-
art methods still depend on substantial, carefully annotated
datasets, which are costly and labor-intensive to create.
To address these challenges, Jimenez et al. proposed
PANDORA to retrieve relevant information and constructed
a knowledge base to support the implementation of clinical
risk scores [9]. However, directly applying zero-shot, non-
fine-tuned LLMs for information extraction has been shown
to under perform BERT-based models on complex and chal-
lenging information-extraction tasks [10]. Lopez et al. pro-
posed clinical entity augmented retrieval (CLEAR), which
uses regular expressions (RegEx) to retrieve note chunks
containing clinical named entities without additional training
[11]. The retrieved note chunks are then used to support
retrieval-augmented generation (RAG) [12] for downstream
queries. However, this approach relies on an ontology such
as unified medical language system (UMLS) [13], and the
retrieved note chunks still contain substantial noise, which
1
arXiv:2612.14857v1  [cs.AI]  9 Dec 2026

Fig. 1.Overview of the proposed two-stage pipeline, illustrated with the query “Does the patient have a history of myocardial infarction (MI)?”
Stage 1: An NER model extracts entities from EMR notes, which an LLM consolidates into a keyword list. Stage 2: Sentences matching these keywords are
used to retrieve similar, labeled examples from pre-annotated EMR notes, and the LLM generates the final answer to the query using a few-shot method.
degrades performance on downstream tasks.
In this study, we propose a two-stage pipeline for automat-
ically determining input queries for surgical risk calculators.
In the first stage, we combine NER with LLMs for extracting
relevant information at the sentence level: a NER model
pre-trained on Japanese medical corpora extracts medical
entities from EMR notes, and an LLM then organizes them
by classifying entities into categories (e.g., symptoms, dis-
eases), augmenting them with synonymous or closely related
terms, and removing duplicates. Subsequently, all augmented
entities are consolidated into a keyword list, which is then
used to identify sentences relevant to these entities. In the
second stage, we treat the extracted relevant sentences as
queries to retrieve similar example sentences from a labeled
corpus and use their pre-annotated labels as answers to the
surgical risk calculator’s input queries. We also adopt a RAG
approach, prompting an LLM with both the retrieved labeled
examples and noisy sentences to generate the final input
query for the surgical risk calculator. The proposed pipeline
outperformed baselines that directly apply an LLM without
fine-tuning for both extracting information and determining
input-query. These findings highlight the potential of the
proposed pipeline to not only address the challenges of
automating inputs for surgical risk calculators but also set
a new standard for similar query-determination tasks by
extracting structured information from unstructured text.II. PROPOSED METHOD
Overview of the proposed two-stage pipeline is illustrated
inFig. 1.with the query “Does the patient have a history of
myocardial infarction (MI)?”
A. Stage 1: Combining NER and LLMs for information
extraction
We apply a NER model pretrained on Japanese clinical
text to extract medical entities (e.g., symptoms, diagnoses,
diseases, medications) from EMR notes [14]. As a baseline,
we consider the CLEAR pipeline, which performs LLM-
based zero-shot NER, and the performances of these ap-
proaches are compared in our experiments. Because NER
is run line by line on EMR notes, the extracted entities often
appear as duplicates, and many are unrelated to the target
phenotype, MI.
Unlike CLEAR, which leverages the UMLS ontology
to filter relevant entities, we use open-source LLMs (e.g.,
Claude Sonnet-4 [15]) to organize the extracted entities
into semantically coherent categories—directly MI-related,
angina pectoris–related, cardiovascular medications, and so
forth—guided by the prompt shown inFig. 2.We attempted
two- and three-prompt strategies to achieve our objectives,
but found that zero-shot chain-of-thought (CoT) prompt-
ing alone performed sufficiently well, categorizing entities,
augmenting the entity set, and consolidating duplicates. All
augmented entities are consolidated into a keyword list,
which is then used to identify myocardial-infarction–related
2

sentences in EMR notes through regular-expression (RegEx)
matching.
User Prompt (medical entities argumentation)
A comma-separated list comprising short phrases and
keywords is provided below.
First, carefully review this list andextract information
that is informative for assessing the possibility of a
prior history of myocardial infarction(MI).
Subsequently, with reference to the extracted items,judi-
ciously augment the list with entries pertaining to heart
disease, including diagnoses, symptoms, medications,
and treatments.
Finally, for all keywords, append and enumerate any
synonyms and abbreviations, distinguishing uppercase and
lowercase forms, andpresent the consolidated list.
{entities obtained by NER}
Fig. 2.User Prompt for medical entities argumentation.This prompt
leverages chain-of-thought (CoT) reasoning to categorize entities, augment
the entity set, and de-duplicate entity mentions.
B. Stage 2: Information extraction enhanced RAG
Unlike PANDORA, which feeds entire EMR notes to a
LLM, and CLEAR, which supplies entity-augmented re-
trieved note chunks, our approach restricts the context to
the sentences in single lines retrieved via entity matching in
Stage 1 to minimize noise when determining the required
input variables. We cast the extraction of inputs needed by
risk calculators as a question-answering (Q&A) task and
prompt local LLMs specifically fine-tuned for Japanese (e.g.,
Llama-3.3 Swallow-8B [16], Llama-3.3 Swallow-70B [17])
as well as models with strong Japanese capabilities (e.g.,
Qwen-32B [18]). In our experiments, providing only the
selected sentences and prompting the LLM to output an
answer (e.g., “yes” or “no”) to a predefined question such
as “Does the patient have a history of myocardial infarction
(MI)?” often outperformed using entire EMR notes as input.
Nevertheless, certain items in the risk calculators remain
challenging, likely because the models lack task-specific
knowledge in a zero-shot setting, even when elaborately
handcrafted decision criteria are provided in the user prompt
as shown inFig. 3.
To mitigate these failure modes without incurring the cost
of fine-tuning, we adopt few-shot prompting. Accordingly,
we annotate a small subset of real-world EMR records
at the sentence level with labels indicating whether each
sentence answers the input query. We then perform RAG
with semantic search to retrieve similar exemplars from
the annotated EMR corpus, conditioning on the sentences
selected in Stage 1 as shown inFig. 3. Inspired by Ext2Gen
[19], we include both sentences labeled “yes” and “no” in the
exemplars. Although doing this introduces controlled noise,User Prompt (answer generation for input query)
Medical Record:
{sentences retrieved from Stage 1}
Keywords related to "History of Myocardial Infarc-
tion":
{keywords obtained from Stage 1}
Decision criteria for the Risk Calculator item "History
of Myocardial Infarction":
1. If the medical record contains any of the above key-
words related to a history of myocardial infarction and it
allows definitive confirmation that the patient suffered a
prior myocardial infarction, classify as "Yes".
2. If the medical record contains none of the above
keywords, classify as "No".
3. Even if generic terms such as "heart disease" appear,
if a prior myocardial infarction cannot be definitively
established, classify as "No".
4. If expressions such as "suspected myocardial infarction"
are present, because a prior myocardial infarction cannot
be confirmed, classify as "No".
Examples of Determining Input Variables from Elec-
tronic Medical Record (EMR) Information:
{similar samples (with labels as the answer) retrieved from
the pre-annotated EMR notes}
For the input value of the Risk Calculator item
"History of Myocardial Infarction", choose only one
of the following options:
A. Yes
B. No
Fig. 3.User Prompt for input query answer generation.Three factors
needed to be put into the prompt: sentences retrieved from Stage 1, keywords
obtained from Stage 1, and similar samples (with labels as the answer)
retrieved from the pre-annotated EMR notes.
this mixture improves robustness and reduces overfitting in
generation.
Within the system prompt, we specify a structured output
schema and a templated scaffold that constrains the model’s
responses to two fields ("Judgment" and "Reason"), as shown
inFig. 4. "Judgment" denotes the final answer to the input
query, whereas "Reason" articulates the supporting rationale,
thereby enhancing transparency and somewhat mitigating the
black-box opacity of LLMs.
III. EXPERIMENTS
We conducted experiments for Stage 1 and Stage 2 sep-
arately. We used the Japanese National Clinical Database
(NCD) risk calculator (NCD risk calc.), which has per-
formed effectively across multiple studies and, reliably esti-
mates postoperative risks, including operative mortality, re-
operation for bleeding, and stroke [20][21]. The primary
objective was to validate a method for automatically deter-
mining input values for items in the NCD risk calc. from
unstructured clinical narratives recorded in the EMR system.
We analyzed 1,202 initial outpatient visit records for pa-
tients who underwent surgical resection for malignant gastric
3

System Prompt (answer generation for input query)
As a knowledgeable physician, please determine the input
value of the Risk Calculator item on the basis of the med-
ical record and decision criteria provided. Please return
a JSON object with the keys "Judgment" and "Reason"
containing the classification and the rationale.
Response Template:
{
"Judgment": "answer to the input query",
"Reason": "rationale for choosing the answer"
}
Fig. 4.System Prompt for input query answer generation.The
prompt explicitly specifies a JSON-formatted output consisting of two fields:
"Judgment" and "Reason", which denote "answer to the input query" and
"rationale for choosing the answer", respectively.
tumors at Saiseikai Kumamoto Hospital between October
2011 and March 2024, covering 16 items selected from
around 50 NCD risk calc. items. The data were annotated
under the supervision of board certified surgeon in gastroen-
terology at the hospital. Every line of the target EMR notes
is prefixed with a line number, as illustrated inFig. 5. Each
line is evaluated for information relevant to the NCD risk
calc. item. When such information is present, we annotate the
corresponding input value (e.g., “yes,” “no,” or the number
of cigarettes) as the label and record the associated line
number(s); when absent, the line number is recorded as “x.”,
as illustrated inTABLE I.
Annotation Sample
1.Current Medical History
2. Patient has been under regular medical care forhyper-
tensionat a local clinic.
3. During a routine health check, an irregularity in the
gastric mucosa was detected. The patient was referred for
further evaluation and treatment today.
4.Smoking History
5.Smokes(+) from 20 to 30 years old.10 cigarette
6. Discussed the need for smoking cessation and weight
loss (approximately -10 kg).
7.Past Medical History
8.Hypertension (+, medication)
9. Respiratory disease
10. History ofPCI (percutaneous coronary interven-
tion). Currently takingaspirin.
11. ASD (atrial septal defect) closure surgery.
12. heart disease (+, medication), allergy (-), asthma (-),
liver disease (-)
12.Family History
13. Mother: Bladder cancer; Brother: Gastric cancer
14.Treatment History
15. ...
Fig. 5.Annotation samples from EMR notes.Each line in the annotation
examples is prefixed with its line number. We then use the Stage-1 keyword
list to identify relevant sentences via RegEx matching on the keywords in
each sentence, which are identified by the NER model.TABLE I
ANNOTATION LABEL SAMPLES
NCD item label line No.
History of hypertension yes 2, 8
History of smoking yes 5
number of cigarettes smoked 10 5
History of PCI yes 10
History of cardiac surgery yes 11
history of myocardial infarction no 12
history of PAD-related surgery none x
A. Experiment settings for Stage 1
As a baseline for information extraction, for each clinical
note, we prompted an LLM to locate and return the exact
EMR lines needed to determine the corresponding input
value. We designed item-specific prompts for each variable
in the NCD risk calc., all instantiated from a shared template.
Although the EMR data were anonymized, we executed
this method exclusively on locally hosted LLMs (Llama-
3.1 Swallow-8B, Llama-3.3 Swallow-70B, and Qwen-32B)
to further safeguard real-world hospital EMRs. For our
proposed pipeline combing NER with LLM, we used a
medical NER model pretrained by NEC Biometric Research
and employed the Claude Sonnet-4 model to perform entity
augmentation. To assess the utility of LLM-based augmenta-
tion, we also evaluated a NER-only baseline that relied solely
on the raw NER outputs.
Because the NER model tended to over-generate low-
frequency entities, we applied frequency filtering and re-
tained only entities appearing more than twice; this empiri-
cally yielded the best performance for the NER-only variant.
To illustrate with a concrete example, low-frequency terms
such as “coronary artery bypass grafting” and “pacemaker
implantation” (occurring fewer than twice in the corpus)
are typically discarded by an NER-only baseline, whereas
they are retrained by our proposed method. Furthermore, our
method expands coverage to clinically salient but sparsely
observed entities that the NER-only baseline fails to learn;
for example, it captures the association between the med-
ication “rivaroxaban” and “myocardial infarction,” thereby
extracting more accurate information.
B. Experiment results for Stage 1
TABLE II
EXPERIMENT RESULTS OFSTAGE1: BASELINES USINGLLMS
Precision Recall F1-score
Llama-3.1 Swallow-8B .7825 .6441 .6634
Llama-3.3 Swallow-70B .7611 .6647 .6744
Qwen-32B .7621 .6629 .6717
To evaluate each method, we compared the extracted infor-
mation against the annotated labels and computed precision,
recall, and f1-score for two classes—"NCD-item-relevant"
and "NCD-item-irrelevant"—using a partial-match criterion
at the row level. We performed 5-fold cross-validation to
4

TABLE III
EXPERIMENT RESULTS OFSTAGE1: NER-ONLY METHOD AND
PROPOSED METHODS USINGNERANDLLM
Precision Recall F1-score
NER-only.8638±.025.8419±.021.8417±.019
Proposed.9058±.016.9278±.017.9154±.013
ensure a fair assessment and report the average across folds
as the final result. As shown inTABLE IIandTABLE III,
the proposed method substantially outperforms all baseline
configurations using open-source LLMs. Relative to the
NER-only variant, it achieves the highest precision, recall,
and f1-score. These results demonstrate not only that the
proposed method has superior information-extraction accu-
racy in Stage 1 but also that LLM-based entity augmentation
materially improves performance.
C. Experiment settings for Stage 2
For a baseline method, we concatenate a single EMR note
with the description of one NCD risk calc. item and prompt
a LLM to infer the item’s input value. For the proposed
method, we prompt an LLM with the text span of the relevant
EMR line extracted in Step 1 of our pipeline, a concise
explanation of the target item, including salient keywords,
and a small set of retrieved in-context examples. The model
then outputs the item’s value. As illustrated inFig. 1., the
retrieval component selects top-6 in-context examples (for
example, top-3 for "yes" and top-3 for "no") that support
both possible answers to the query “Does the patient have
a history of myocardial infarction (MI)?”. For instance,
“complete atrioventricular block” is associated with a “yes”
label, whereas “complete atrioventricular block (-)” supports
“no.” Because these strings are lexically similar and differ
only by subtle polarity markers, they are difficult for an LLM
to disambiguate in isolation. Providing representative few-
shot examples in context helps the model attend to these
cues and improves labeling accuracy.
As for ablation, to isolate the contribution of in-context
examples, we include a zero-shot variant that omits the exam-
ples while keeping the other prompt components unchanged.
We evaluate the baseline, zero-shot, and few-shot variants
across four locally hosted LLMs: Llama 3.1 Swallow-
8B, Llama 3.3 Swallow-70B, and Qwen-32B. We employ
Qwen-Embedding-8B to compute sentence embeddings and
perform semantic retrieval via cosine similarity [22]; the
resulting annotation embeddings are stored in ChromaDB,
which serves as the vector database [23].
D. Experiment results for Stage 2
We evaluate LLM-inferred input values for NCD risk
calc. items as a multiclass classification task, scoring ex-
act matches against gold-standard annotations and reporting
precision, recall, and f1-score. Among the 16 items, 2 are
binary, 11 are three-class, and 11 are four-class. Numeric
fields (e.g., years smoked, cigarettes per day) are assessed
under a binary exact-match criterion (correct vs incorrect).TABLE IV
EXPERIMENTRESULTS OFSTAGE2
Precision Recall F1-score
Baseline (Swallow-8B) .5491 .6073 .4678
Baseline (Swallow-70B) .5893 .7156 .5639
Baseline (Qwen-32B) .6404 .7009 .6067
zero-shot (Swallow-8B) .7348 .7770 .7267
zero-shot (Swallow-70B) .7923 .8174 .7759
zero-shot (Qwen-32B) .8133 .8064 .7854
Proposed (Swallow-8B) .7964 .7919 .7681
Proposed (Swallow-70B).8258 .8356 .8073
Proposed (Qwen-32B) .8255 .8075 .7945
As shown inTABLE IV, the proposed method consistently
and greatly outperforms the baseline across all open-source
LLMs. Moreover, adding few-shot exemplars yields sub-
stantial additional gains over the zero-shot variant. These
results indicate that our information extraction enhanced
RAG pipeline improves input-value determination for sur-
gical risk calculators, and that in-context examples provide
complementary benefits beyond the zero-shot setting.
IV. DISCUSSION
A. Information extraction
The Baseline method is effective at extracting similar or
paraphrased expressions but unstable for extracting named
entities, while NER-only method is strong at extracting
named entities but poor at extracting similar expressions. In
contrast, the proposed method executes entity augmentation
on the basis of the entity extraction of NER and extracts
higher-precision information. On the basis of the extraction
results for each NCD risk calc. item, from expressions in
medical documents such as “smoking” and “hypertension,”
the proposed method can directly determine whether in-
formation related to “smoking history” or “hypertension”
is present or absent, resulting in extracting more accurate
information. Conversely, for descriptions related to “history
of myocardial infarction” and “history of cardiac surgery”,
the proposed method makes judgments using indirect expres-
sions such as “coronary artery bypass grafting (CABG)” and
“angina,” resulting in extracting less accurate information.
Employing LLMs for entity augmentation yields a richer
set of entity mentions by enumerating semantically simi-
lar expressions and orthographic variants, including case-
normalized forms, abbreviations, and spelled-out equivalents.
B. Information extraction enhanced RAG
In the input-value determination task, the proposed method
outperforms the baselines in both zero-shot and few-shot
settings, largely because Step 1 constrains the candidate
information span and thus reduces the search space. Based
on the input value determination results for each NCD risk
calc. item, and being influenced by Step 1, we observed a
general trend: items with high information-extraction accu-
racy tend to have high input value determination accuracy,
while items with low information-extraction accuracy tend
to have low input value determination accuracy, as shown in
5

theTABLE VIandTABLE VIIinAPPENDIX. On the
other hand, although item such as “advanced cancer” shows
high extraction accuracy (f1-score: 0.8543) in Step 1, their
input value determination accuracy is low (f1-score: 0.5033);
we believe this is because the decision-rule logic is complex,
which limits the generative performance of the lightweight
LLM. Moreover, the proposed pipeline benefits from few-
shot examples containing noise (e.g., “mother, myocardial
infarction”), which help the LLM assign “no” rather than
"yes" because the evidence pertains to a family member
rather than the patient.
C. Limitations
This study has several limitations. First, all experiments
were conducted in a resource-constrained setting without
enough GPU resources or external network access, ne-
cessitating the use of a lightweight, locally hosted LLM.
Second, the dataset exhibits pronounced imbalance in the
occurrence frequencies of individual NCD items, which may
affect performance and generalizability. Third, we evaluated
our method only on EMR notes from Saiseikai Kumamoto
Hospital; in future work, we will validate it on multi-
institutional datasets from diverse hospitals. Fourth, while
we primarily report results on outpatient visit records for
patients who underwent surgical resection for malignant
gastric tumors, we also evaluated the approach on other EMR
modalities, including outpatient intake and follow-up records.
Nevertheless, for a given NCD item, the input query should
ideally be constructed from multiple EMR documents for the
same patient; developing and assessing such multi-document
query mechanisms is beyond the scope of this study and
remains an avenue for future work.
V. CONCLUSIONS
In this research, we introduced an information-extraction
enhanced retrieval-augmented generation (RAG) pipeline for
determining the inputs required by surgical risk calcula-
tors. Experiments on real-world hospital electronic medi-
cal records (EMRs), spanning two principal stages of the
pipeline, demonstrate consistent effectiveness at each stage
and for every essential component. Although our experiments
focus on automating input determination for surgical risk
calculators such as "yes" for input of "hypertension history",
the approach generalizes to analogous query-determination
tasks. Our results indicate that extracting information up-
front effectively narrows the scope of relevant evidence for
final decision-making, enabling the large language models
(LLMs) to reach more reliable conclusions. A key advantage
of the pipeline is that none of its constituent models requires
task-specific fine-tuning. Overall, these findings highlight the
potential of the proposed pipeline to not only address the
challenges of automating inputs for surgical risk calculators
but also establish a generalizable framework for extracting
structured signals from unstructured clinical text, such as
automatically determining case-registration input data.APPENDIX
Abbreviations and explanations for 16 NCD risk calc.
items can be found inTABLE V.
TABLE V
ABBREVIATIONS AND EXPLANATIONS FOR16 NCDITEMS.
Abbreviations Explanations
HS history of smoking
NCS number of cigarettes smoked
NYS number of years of smoking
DH drinking habits
ADL activities of daily living
HA history of ascites
HTN hypertension
MI history of myocardial infarction
PCI history of percutaneous coronary intervention
CTS history of cardiac surgery
PAD peripheral artery disease
PADS history of PAD-related surgery
HCD history of cerebrovascular disease
AC advanced cancer
LTST long-term steroid therapy
WL weight loss
In Stage 1, evaluation results of the proposed method
combining NER and LLM (Claude Sonnet-4) for information
extraction of different NCD risk calc. items are shown in
TABLE VI.
TABLE VI
EVALUATION RESULTS OF THE PROPOSED METHOD INSTAGE1
Precision Recall F1-score
HS.9835±.003.9719±.007.9772±.005
NCS.8472±.023.8899±.018.8653±.013
NYS.8105±.011.8669±.010.8346±.010
DH.9640±.009.9745±.008.9690±.008
ADL.9860±.002.9889±.002.9874±.002
HA.9201±.012.9952±.010.9538±.007
HTN.9829±.004.9837±.004.9832±.004
MI.9010±.009.9268±.007.9127±.006
PCI.9543±.012.9474±.027.9490±.017
CTS.8315±.024.8663±.032.8446±.023
PAD.7995±.039.8800±.022.8276±.028
PADS.8904±.074.8817±.073.8619±.068
HCD.9728±.015.9501±.012.9607±.012
AC.8467±.009.8886±.008.8543±.010
LTST.8321±.008.9282±.009.8703±.008
WL.9706±.003.9048±.008.9333±.004
In Stage 2, evaluation results of the proposed method for
few-shot RAG of different NCD risk calc. items using Llama-
3.3 Swallow-70B are shown inTABLE VII.
ETHICALCONSIDERATION
The research protocols were approved by the institu-
tional review board at Saiseikai Kumamoto Hospital (ap-
proval number: 1287). All analyses were conducted using
anonymized data processed to exclude personal information,
in accordance with Japanese laws and regulations.
6

TABLE VII
EVALUATION RESULTS OF THE PROPOSED METHOD INSTAGE2
(LLAMA-3.3 SWALLOW-70B)
Precision Recall F1-score
HS.9309±.009.8256±.012.8515±.014
NCS.9722±.002.8172±.015.8731±.012
NYS.9600±.001.7101±.012.7742±.013
DH.8708±.023.9299±.022.8971±.022
ADL.9034±.031.9053±.028.8978±.022
HA.8363±.062.9170±.071.8684±.065
HTN.9105±.023.9059±.021.8977±.012
MI.7689±.013.8493±.030.8013±.019
PCI.8296±.037.7807±.051.7710±.048
CTS.6924±.027.8177±.021.7329±.021
PAD.6853±.031.8101±.031.7304±.030
PADS.6992±.063.7969±.082.7314±.067
HCD.9110±.063.8278±.068.8600±.064
AC.7029±.011.7067±.041.5033±.023
LTST.8124±.016.9137±.019.8493±.016
WL.9022±.012.8560±.016.8767±.013
REFERENCES
[1] J. R. Ayala Solares, F. E. D. Raimondi, Y . Zhu, F. Rahimian, D.
Canoy, J. Tran, A. C. Pinho Gomes, A. H. Payberah, M. Zottoli,
M. Nazarzadeh, N. Conrad, K. Rahimi, and G. Salimi-Khorshidi,
Deep learning for electronic health records: A comparative review of
multiple deep neural architectures. Journal of Biomedical Informatics,
vol. 101, pp. 103337, 2020.
[2] J. Xu, X. Xi, J. Chen, V . S. Sheng, J. Ma, and Z. Cui, A survey of
deep learning for electronic health records. Applied Sciences, vol. 12,
no. 22, art. 11709, 2022.
[3] D. Xu, W. Chen, W. Peng, C. Zhang, T. Xu, X. Zhao, X. Wu, Y .
Zheng, Y . Wang, and E. Chen, Large language models for generative
information extraction: a survey. Frontiers of Computer Science, vol.
18, no. 6, art. 186357, 2024.
[4] Y . Wang, L. Wang, M. Rastegar-Mojarad, S. Moon, F. Shen, N. Afzal,
S. Liu, Y . Zeng, S. Mehrabi, S. Sohn, and H. Liu, et al., Clinical
information extraction applications: a literature review. Journal of
Biomedical Informatics, vol. 77, pp. 34-49, 2018.
[5] Z. Huang, W. Xu, and K. Yu, Bidirectional LSTM-CRF Models for
Sequence Tagging. arXiv preprint arXiv:1508.01991, 2015.
[6] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, BERT: Pre-training
of Deep Bidirectional Transformers for Language Understanding.
Proceedings of the 2019 Conference of the North American Chapter
of the Association for Computational Linguistics: Human Language
Technologies (NAACL-HLT 2019), pp. 4171-4186, 2019.
[7] L. Zhuang, W. Lin, Y . Shi, and J. Zhao, A Robustly Optimized
BERT Pre-training Approach with Post-training. Proceedings of the
20th Chinese National Conference on Computational Linguistics (CCL
2021), pp. 1218-1227, 2021.
[8] H. Naveed, A. U. Khan, S. Qiu, M. Saqib, S. Anwar, M. Usman,
N. Akhtar, N. Barnes, and A. Mian, A comprehensive overview of
large language models. ACM Transactions on Intelligent Systems and
Technology, vol. 16, no. 5, pp. 1-72, 2025.
[9] D. Jimenez, N. Castano-Villegas, I. Llano, J. Martinez, L. Ortiz, L. Ve-
lasquez, and J. Zea, Pandora: an AI model for the automatic extraction
of clinical unstructured data and clinical risk score implementation.
2025 IEEE Conference on Artificial Intelligence (CAI), pp. 1682-1688,
2025.
[10] B. Li, G. Fang, Y . Yang, Q. Wang, W. Ye, W. Zhao, and S. Zhang, Eval-
uating ChatGPT’s information extraction capabilities: an assessment
of performance, explainability, calibration, and faithfulness. arXiv
preprint arXiv:2304.11633, 2023.
[11] I. Lopez, A. Swaminathan, K. Vedula, S. Narayanan, F. Nateghi
Haredasht, S. P. Ma, A. S. Liang, S. Tate, M. Maddali, R. J. Gallo,
N. H. Shah, and J. H. Chen, Clinical entity augmented retrieval forclinical information extraction. npj Digital Medicine, vol. 8, no. 1, pp.
45, 2025.
[12] P. Zhao, H. Zhang, Q. Yu, Z. Wang, Y . Geng, F. Fu, L. Yang, W.
Zhang, J. Jiang, and B. Cui, Retrieval-augmented generation for AI-
generated content: A survey. arXiv preprint arXiv:2402.19473, 2024.
[13] O. Bodenreider, The unified medical language system (UMLS): inte-
grating biomedical terminology. Nucleic Acids Research, vol. 32, no.
suppl_1, pp. D267-D270, 2004.
[14] Y . Uno, R. Ishii, D. Shibata, K. Ishikawa, K. Sadamasa, K. Shibuya,
M. Tsujikawa, A. Nakagawa, M. Oyamada, M. Kubo, and Y . Katori,
A Prototype of AI Assistant for Summarizing Treatment Progress
with Large Language Models. JSAI2024, pp. 3S5OS7c02-3S5OS7c02,
2024.
[15] A. Claude, Claude Sonnet 4. Anthropic. Available online:
https://www.anthropic.com/claude/opus.
[16] L. Swallow, Llama 3 Swallow. Available online: https://swallow-
llm.github.io/llama3-swallow.ja.html.
[17] L. Swallow, Llama 3.3 Swallow 70B v0.4. Available online:
https://swallow-llm.github.io/llama3.3-swallow.ja.html.
[18] A. Yang, A. Li, B. Yang, B. Zhang, B. Hui, B. Zheng, B. Yu, C. Gao,
C. Huang, C. Lv, C. Zheng, D. Liu, F. Zhou, F. Huang, F. Hu, H.
Ge, H. Wei, H. Lin, J. Tang, J. Yang, J. Tu, J. Zhang, J. Yang, J.
Yang, J. Zhou, J. Zhou, J. Lin, K. Dang, K. Bao, K. Yang, L. Yu, L.
Deng, M. Li, M. Xue, M. Li, P. Zhang, P. Wang, Q. Zhu, R. Men,
R. Gao, S. Liu, S. Luo, T. Li, T. Tang, W. Yin, X. Ren, X. Wang, X.
Zhang, X. Ren, Y . Fan, Y . Su, Y . Zhang, Y . Zhang, Y . Wan, Y . Liu,
Z. Wang, Z. Cui, Z. Zhang, Z. Zhou, and Z. Qiu, Qwen3 technical
report. arXiv:2505.09388 [cs.CL], 2025.
[19] H. Song, J. Choi, and M. Kim, Ext2Gen: Alignment through Unified
Extraction and Generation for Robust Retrieval-Augmented Genera-
tion. arXiv preprint arXiv:2503.04789, 2025.
[20] Y . Kondo, Y . Matsuura, Y . Kawaguchi, J. Ichinose, M. Nakao, S.
Okumura, Y . Satoh, and M. Mun, Validation of the Japanese National
Clinical Database Risk calculator for lung cancer surgery focused on
postoperative morbidity. General Thoracic and Cardiovascular Surgery,
vol. 69, no. 8, pp. 1222–1229, 2021.
[21] T. Kawaguchi, F. Watanabe, K. Adachi, H. Kuru, H. Tarumi, C.
Tsuji, S. Iwanaka, Y . Sakakura, T. Nishimura, M. Naito, and H. Ibata,
EP07.01-05 A Study of the Characteristics of Lung Cancer Surgery
Cases in the Elderly and the Usefulness of the Japanese NCD risk
calculator. Journal of Thoracic Oncology, vol. 18, no. 11, suppl., pp.
S508–S509, 2023.
[22] Y . Zhang, M. Li, D. Long, X. Zhang, H. Lin, B. Yang, P. Xie, A. Yang,
D. Liu, J. Lin, F. Huang, and J. Zhou, Qwen3 Embedding: Advancing
Text Embedding and Reranking Through Foundation Models. arXiv
preprint arXiv:2506.05176, 2025.
[23] Chroma-Core, Chroma: Open-source vector database for AI appli-
cations. GitHub repository, https://github.com/chroma-core/chroma.
Apache-2.0 License.
7