# Automated Arabic Employment Contract Compliance Review under the Saudi Labor Law: The AraEmpCont Dataset and a Comparison of Fine-Tuning, RAG, and Hybrid LLM Approaches

**Authors**: Lulwah Al-Harigy, Hana Al-Nuaim

**Published**: 2026-12-09 12:56:23

**PDF URL**: [https://arxiv.org/pdf/2612.14920v1](https://arxiv.org/pdf/2612.14920v1)

## Abstract
Many organizations lack affordable legal expertise to review employment contracts for compliance, and manual review is slow and error-prone. To our knowledge, no prior work has addressed automated compliance checking of Arabic employment contracts under the Saudi Labor Law, and no dataset exists for this purpose. We introduce AraEmpCont, the first publicly released LLM-generated (GPT-4.1) dataset for clause-level compliance checking of Arabic employment contracts, comprising 627 clauses for fine-tuning and 227 expert-validated clauses for evaluation (93.6% reviewer agreement on 250 candidate clauses). The proposed system combines Large Language Models (LLMs) with Retrieval-Augmented Generation (RAG) over a FAISS index of the Saudi Labor Law, grounding each verdict in cited articles. Four approaches (Baseline, Fine-tuned, RAG, and Hybrid) were evaluated across eighteen model configurations using six metrics: Factual Correctness, Answer Accuracy, Semantic Similarity, Exact Match, Answer Relevancy, and BLEU. The Hybrid approach, combining a fine-tuned GPT-4.1 or GPT-4.1-mini model with RAG and self-critique validation, performed best, reaching 98.4% semantic similarity, 78.7% factual correctness, and 72.6% answer accuracy, and reviewing a contract in 40-45 seconds at $0.12-$0.22, compared with 0.5-2 hours at $266-$533 per hour for senior lawyers. RAG improved answer accuracy by 9.4-85.6% and factual correctness by 11.3-74.3% across configurations. These results demonstrate the feasibility of AI-assisted Arabic legal compliance review as a scalable, cost-effective decision-support tool.

## Full Text


<!-- PDF content starts -->

Automated Arabic Employment Contract Compliance Review 
under the Saudi Labor Law: The AraEmpCont Dataset and a 
Comparison of Fine-Tuning, RAG, and Hybrid LLM Approaches
Lulwah Al-Harigy1*, Hana Al-Nuaim1
1Department of Computer Science, Faculty of Computing and Information Technology, King 
Abdulaziz University, Jeddah, Saudi Arabia
* Correspondence:
Lulwah Al-Harigy
lalharigy@kau.edu.sa
Keywords: employment contract analysis, contract compliance checking, retrieval augmented 
generation, large language models, Saudi Labor Law
ABSTRACT
Many organizations lack access to specialized legal expertise for reviewing the compliance of  
employment contracts that is either unavailable or prohibitively expensive, while manual review is  
slow and error-prone. To our knowledge, no prior research has addressed automated compliance  
checking for Arabic employment contracts governed by the Saudi Labor Law, and no specialized  
datasets exist for this purpose. This research introduces AraEmpCont, the first publicly released  
LLM-generated (GPT-4.1) dataset for clause-level compliance checking of Arabic employment  
contracts under the Saudi Labor Law. AraEmpCont comprising 627 clauses for fine-tuning and  
227 expert-validated clauses for evaluation (93.6% reviewer agreement on 250 candidate clauses).  
The  proposed  system  integrates  Large  Language  Models  (LLM)  with  Retrieval-Augmented  
Generation (RAG) and FAISS-based vector retrieval over the Saudi Labor Law corpus, providing  
explicit legal grounding through in-prompt article citations. To evaluate the proposed system, four  
experimental approaches using Baseline, Fine-tuned, RAG, and Hybrid, were assessed across  
eighteen model configurations using six metrics: Factual Correctness, Answer Accuracy, Semantic  
Similarity, Exact Match, Answer Relevancy, and BLEU Score. The Hybrid approach, combining a  
fine-tuned GPT-4.1 or GPT-4.1-mini model with RAG and a self-critique validation mechanism,  
achieved the best results, with up to 98.4% semantic similarity, 78.7% factual correctness, and  
72.6% answer accuracy, completing each contract in 40–45 seconds at $0.12–$0.22 per contract,  
compared to 0.5–2 hours at $266–$533 per hour for senior lawyers. RAG integration improved  
answer accuracy by 9.4–85.6% and factual correctness by 11.3–74.3% across all configurations.  
These results demonstrate the feasibility of AI-assisted Arabic legal compliance verification as a  
scalable, cost-effective decision-support tool for organizations operating under the Saudi Labor  
Law.
1

1.INTRODUCTION
In recent years, AI and LLMs have evolved from specialized research into a general-purpose  
technology  driving  innovation  across  the  public  and  private  sectors,  including  healthcare,  
education, finance, and legal services (Maslej et al., 2025; Siino et al., 2025).
As the digital tools touch almost every domain and sector, the legal sector has been reshaped by  
AI by increasingly being used to streamline legal procedures, enhance efficiency, and deliver more  
effective services (Quteishat et al., 2024). Integrating natural language processing (NLP) and legal  
processes  has  the  potential  to  alter  how  practitioners  and  judges  operate,  manage  dispute  
resolution, and gather case  information for decision-making (Siino et  al., 2025). The  legal  
Applications now cover the entire lifecycle of a legal practice starting from rapid legal research and  
case-law analysis; electronic discovery and evidence verification to contract review and clause  
extraction; compliance monitoring and organizational mapping; and case management (Quteishat  
et al., 2024). By automating tasks that require human intensive effort, such as document review and  
case analysis, AI allows lawyers to focus on higher-value activities, including strategy, advising,  
and negotiation. Furthermore, AI-powered predictive analytics can help assess case trajectories,  
estimate settlement ranges, and guide litigation strategy with unprecedented precision (Quteishat et  
al., 2024).
Employment contracts are widely used to formalize the terms agreed between employers and  
their employees. Identifying invalid or unfair clauses in these agreements requires extensive  
knowledge of legal principles and specific language of the legal field. The dramatic increase in the  
number of contracts that organizations must process has made manual reviewing clause-by-clause  
individually an impractical and extremely costly task for both legal departments and law firms. As  
a result, the automated classification of legal clauses using NLP and AI has emerged as a  
significant area of academic research and a growing requirement in the legal and business sector  
(Katz et al., 2023). Recent developments in the areas of NLP and AI offer a promising path for  
enhancing contract reviewing and evaluation processes (Wardas and Matthes, 2025). AI and ML  
are revolutionizing the fields of legal documents, contract review, and the legal compliance  
automation across legal systems worldwide. The integration of AI into legal practice represents a  
fundamental  shift,  transitioning  from  traditional,  labor-intensive  methods  to  cost-effective,  
scalable automated solutions, thereby opening new avenues for research into key areas that remain  
largely unexplored (Somwanshi et al., 2024).
AI applications in the legal field are expanding to encompass various areas, including contract  
drafting, clause extraction, risk assessment, compliance verification, and the prediction of legal  
outcomes (Shaligar et al., 2024). Notably, there is a clear gap in exploratory and empirical studies  
examining the capabilities of Generative AI (GenAI) and LLMs to identify and detect legal issues  
(Martin et al., 2024) . Addressing this gap is crucial for understanding when and how generative  
models can responsibly enhance legal analysis, moving beyond mere retrieval and summarization,  
while incorporating necessary safeguards to mitigate risks such as bias, privacy violations, and  
ambiguity.
2

The Arabic language, spoken across Arab world, whose population approaches 500 million  
(World Bank, 2024) , serves  as a  prime  example  of the  urgent  need for multilingual  LLM  
capabilities. Consequently, both bilingual and Arabic-specific LLMs, ranging from closed-source  
to open-source models, have been released (Al-Khalifa et al., 2025) . While English-speaking users  
have  benefited  from  these  advancements,  the  Arabic  speaking-world  faces  challenges  in  
developing Arabic-specific LLMs (Al-Khalifa et al., 2025) . Parallel to the progress made in Arabic  
LLMs, corresponding efforts have emerged to establish comprehensive benchmarks for evaluating  
Arabic language performance (Alzubaidi et al., 2025) . Developing an Arabic-specific benchmark  
model presents unique challenges due to data scarcity and limited diversity of Arabic web content  
which increase the cost and effort required for benchmark creation. To overcome these limitations,  
researchers adopted three primary methodologies: translating established English benchmarks into  
Arabic, generating synthetic data utilizing advanced LLMs, and the compiling original Arabic  
content.  However,  each  methodology  entails  significant  trade-offs;  translation  can  yield  
benchmarks that are culturally incompatible, thereby compromising the robustness evaluation  
processes. Synthetic generation risks propagating the bias of the generating model and may result  
in questions that encourages circular reasoning. Both methodologies face challenges regarding  
cultural misalignment, often necessitating extensive human verification and iterative refinement  
(Alzubaidi et al., 2025) .
The power of LLMs relies on their ability to learn from huge amounts of unlabeled data during  
pre-training. Annotating massive amounts of data is time-consuming and costly, as it requires,  
domain specialists, an approach that is incompatible with the rapid growth of data and expansion  
rate of the model parameters. On the other hand, restrictions imposed on data crawling from  
various applications and websites have led the researchers to employ new techniques as generating  
new datasets (Kumar et al., 2024) or translating existing ones (Alzubaidi et al., 2025) to speed up  
model iteration and lower annotation expenses. However, translating datasets between languages  
often affects meaning due to language-specific semantics and pragmatics. The effect is especially  
pronounced in legal corpora, where jurisdictional laws and regulated terms differ across countries  
(Stepanova et al., 2018). Another approach employed by researchers is generating synthetic data  
from generative AI to increase the size of the dataset or even generate new dataset. In contrast, 
synthetic data should be treated with caution: due to LLM hallucinations and other errors, it often  
requires domain-expert curation and validation (Veselovsky et al., 2023).
The use of AI in the legal field comes with both benefits and drawbacks. Given these risks,  
expert  human-in-the-loop  (HITL)  oversight  remains  necessary  to  verify  the  accuracy  and  
contextual validity of automated contract review (Martin et al., 2024). One key part of this is  
making sure the data we use to train AI systems is correct and relevant. This is where human  
oversight is crucial, especially when AI is reviewing contracts.
Therefore, the objective of this research was to design a system to automate the review of user-
submitted contracts, analyzing them clause by clause, and compare them against the Saudi Labor  
Law. The system aims to highlight strengths and weaknesses, identify non-compliant or missing  
clauses while citing relevant legal articles, and provide clear, actionable recommendations. The  
3

proposed system’s role extends beyond mere clause classification to include providing legal  
explanations such as citing relevant articles from the Saudi Labor Law. Furthermore, the proposed  
system generates a summary report of the revised clauses. For the sake of this research, an  
AraEmpCont benchmark dataset is generated, using GPT-4.1 and few-shot seeds of Arabic clauses  
from real employment contracts under the Saudi Labor Law, to train and validate the proposed  
system. AraEmpCont consists of 627 generated clauses for training and 227 expert-validated  
clauses for testing the proposed system. The proposed system aims to help legal professionals, HR  
teams, and compliance officers to reduce time and cost in determining whether individual contract  
clauses comply with or violate labor regulations. The contributions of this research are as follows:
1-Introduce AraEmpCont dataset (627 training +227 expert-validated test clauses; Al-Harigy,  
2026)
2-A RAG+fine-tuning pipeline with article level citations
3-A controlled comparison of 18 configurations
4-A cost/time analysis
This paper is organized as follows: Section 2 will review the related works for using AI and  
LLM in Arabic contract reviews, as well as publicly available datasets of employment contracts.  
Section 3 will explain the methodology and the different phases involved in designing the proposed  
system, while Section 4 will discuss the system evaluation. Section 5 will address data analysis and  
results, and Section 6 will present the conclusion and the future work.
2.LITERATURE REVIEW
This section addresses the intersection of LLMs, Gen AI, and legal technology, focusing  
specifically on the review and drafting of employment contract. The rapid evolution of LLM and  
Retrieval Augmented Generation (RAG) technology has opened new possibilities for automating  
complex legal document analysis tasks that traditionally required specialized human expertise.  
This section reviews prior works across five interconnected areas that collectively motivate and  
contextualize the proposed system: (1) the available employment contract benchmark datasets, (2)  
the development of clause classification and recommendation systems, (3) integrating NLP in  
Arabic legal domain, (4) the performance of LLM on reviewing legal contracts, and (5) the  
benchmark and specialized legal architecture . Through this review, we identify the critical gaps  
that the present work addresses: the absence of specialized Arabic employment contract datasets,  
the lack of automated compliance verification systems for the Saudi Labor Law, and the limited  
systematic evaluation of LLMs on Arabic legal text.
2.1Employment Contract Datasets and Benchmarks
The huge advancements in AI led to growing interest in its applications in legal sector, such as  
contract analysis and review; however, most publicly available datasets are in English and focus on  
commercial agreement rather than employment contracts. Hendrycks et al. (2021) introduced the  
“Contract Understanding Atticus Dataset” (CUAD), an English language dataset annotated by  
experts to automate legal contract review. The dataset comprises 510 contracts across 25 types,  
4

containing 13,101 annotations distributed among 41 categories  such as Governing Law, Anti-
Assignment, Renewal Term (Hendrycks et al., 2021). CUAD was designed for extractive question  
answering, independent of any specific law system, used for evaluating the contracts. While  
CUAD considered as a foundational benchmark for contract analysis, it is restricted to English  
contracts with no multilingual or Arabic support. The dataset focuses exclusively on clause  
extraction without performing legal reasoning, and it lacks the ability to verify compliance with  
jurisdictional requirements such as those mandated by the Saudi Labor Law.
ContractNLI is a dataset introduced by Koreeda and Manning (2021) that frames contract  
review as a document-level Natural Language Inference (NLI) task. The system task is to classify  
if a given hypothesis is entailed by, contradicts, or is neutral to a given contract with identifying the  
spans that  serve  as supporting evidence. The  dataset  contains 607 annotated English Non-
Disclosure Agreements (NDAs) collected from EDGAR and other publicly available resources,  
each annotated against a fixed set of 17 hypothesis. They proposed Span NLI BERT model as a  
baseline model that treats evidence identification as multi-label classification and outperform other  
models in both evidence identification and NLI classification, although contradiction labels  
remained challenging due to class imbalance. However, the dataset is limited to English NDAs,  
and the system relies on predefined hypotheses rather than proactive compliance checking, it lacks  
support for Arabic legal texts or jurisdiction-specific legal requirements such as the Saudi Labor  
Law.
Addressing the Arabic legal domain, Hijazi et al. (2024) introduced ArabLegalEval, a  
multitask benchmark dataset for evaluating Arabic legal knowledge in LLMs. Their benchmark  
consists of three types of task: 10,583 synthetic multiple-choice questions (MCQs) generated from  
Ministry of Justice and the Bureau of Experts Document in Saudi Arabia; NajizQA derived from  
published FAQs; and Arabic machine translations of four LegalBench tasks on consumer contracts  
and  privacy  policy  (Hijazi  et  al.,  2024).  However,  ArabLegalEval  focused  exclusively  on  
evaluating legal comprehension through question-answering tasks rather than supporting contract  
review, and its only contract related data are translated English consumer agreements, leaving  
native Arabic employment contracts and Saudi Labor Law compliance uncovered.
2.2Clause Classification and Recommendation Systems
Beyond dataset construction, several studies have focused on automating the classification  
and recommendation of legal clauses. Aggarwal et al. (2021) introduced ClauseRec, a clause  
recommendation framework that uses BERT to predict relevant clause types and BART to either  
retrieve or generate specific clause text for contract drafting (Aggarwal et al., 2021). They  
proposed CONTRACTBERT by further pretraining BERT on 250,000 legal contracts using two  
additional domain-specific tasks. The resulting model was then applied to the LEDGAR dataset,  
introduced by (Tuggener et al., 2020) and contains 12,608 clause types and 846,274 clauses from  
around 80,000 contracts from the U.S. Securities and Exchange Commission (SEC) filings  
website, for clause relevance prediction and content generation tasks.
Joshi et al. (2022) extended the CLAUSEREC framework by incorporating representations  
from  semantically  similar  contracts  retrieved  via  FAISS  (Facebook  AI  Similarity  Search)  
5

indexing,  demonstrating  that  augmenting  contract  context  with  related  contract  information  
improves clause generation quality across 15 common clause types in the LEDGAR dataset (Joshi  
et al., 2022). Despite these advances, both systems proposed by (Aggarwal et al., 2021) and (Joshi  
et al., 2022) share fundamental drawback that limit their practical applicability; neither verifies  
legal compliance or jurisdictional requirements, as both rely on pattern matching from existing  
contract corpora rather than explicit legal reasoning. Furthermore, support is limited to English-
language contracts, and both systems require an initial draft as input, making them susceptible to  
the “cold-start problem”, while failing to guarantee legal soundness without verification by human  
expert.
In a similar vein, Tewari (2024) proposed LegalPro-BERT, a fine-tuned BERT transformer  
architecture for classifying legal provisions and clauses in English contracts (Tewari, 2024).  
Although LegalPro-BERT achieved superior performance compared to previous benchmarks  
(micro-F1:  0.93),  the  research  focuses  exclusively  on  English-language  contracts  and  U.S.  
regulatory frameworks, leaving a significant gap in addressing Arabic employment contract review  
and compliance with the Saudi Labor Law.
2.3Arabic Legal NLP
While the aforementioned systems operate exclusively in English, a parallel body of work has  
emerged to address Arabic legal text processing. Al-Qurishi et al. (2022) built AraLegal-BERT,  
pre-trained from scratch on 4.5GB of manually collected Arabic legal corpora including judicial  
documents, legislative texts, and legal contracts, and fine-tuned and evaluated on three natural  
language understanding tasks: legal text classification, keyword extraction, and named entity  
recognition, outperforming general Arabic BERT models across all the three tasks (Al-Qurishi et  
al., 2022). However, AraLegal-BERT remains an understanding model and does not generate or  
review employment contracts for compliance with the Saudi Labor Law.
2.4LLM Performance on Legal Contract Review and Generation
The incorporation of AI technologies into legal practice has created new opportunities for  
legal  service  delivery,  yet  research  reveals  a  notable  absence  of  investigations  specifically  
examining  how  Gen  AI  and  LLMs  perform  in  identifying  and  analyzing  legal  issues  in  
employment contracts. Martin et al. (2024) addressed this gap by evaluating and comparing six  
LLMs, GPT-4-1106, GPT-4-32k, GPT-3.5-turbo, Claude 2.0, Claude 2.1, and PaLM 2 text-bison,  
against  junior  lawyers  and  legal  process  outsourcers  (LPOs)  on  two  critical  tasks:  issue  
determination and issue location (Martin et al., 2024). Using ten real-world English-language  
procurement contracts from US and New Zealand jurisdictions with senior lawyers establishing  
ground truth, GPT-4-1106 achieved an F-score of 0.87 for issue determination while completing  
reviews in minutes at 99.97% lower cost than junior lawyers. Although the study demonstrated  
LLM effectiveness for general commercial contracts, it did not address employment-specific  
contract review or compliance with labor law regulations such as Saudi Labor Law.
Extending this line of inquiry to contract generation, Williams (2024) offered a proof-of  
concept case study using GPT-4 with simple consumer accessible prompts to draft entire English  
6

contracts, including a car sale contract and an employment agreement (Williams, 2024). Despite  
generating  functional  and  enforceable  drafts,  this  approach  remains  generic  and  lacks  
specialization for the Saudi Labor Law or jurisdiction-specific employment contract compliance.
Giampieri (2025) further examined the ability of AI tools in drafting legal contracts across  
different legal systems and languages, examined and evaluated how reliably ChatGPT and Gemini  
produced supply contracts for two jurisdictions: England and Wales versus the Republic of Italy  
(Giampieri, 2025). Both contracts were drafted in English, and the study found that the AI-
generated  contract  pairs  were  nearly  identical,  disregarding  jurisdiction-specific  legal  
requirements, resulting in drafts that were incomplete or contained redundant and inapplicable  
clauses. The study concluded that human intervention and supervision remain necessary to address  
AI-generated contract shortcomings.
2.5Specialized Legal AI Frameworks and Benchmarks
More recent research has shifted toward developing specialized frameworks and benchmarks  
for jurisdiction-specific legal AI. Wardas and Matthes (2025) released an anonymized, expert  
annotated benchmark for reviewing the legality and fairness of German employment contract  
clauses, including 1,094 clause samples annotated with a legality/fairness label (valid, unfair, or  
void), one of 14 clause categories, and a legal reasoning explanation for unfair or void cases  
(Wardas and Matthes, 2025).  Annotation quality was high, with 96.4% inter-annotator agreement  
on legality/fairness labels and 100% on category assignment, positioning this dataset as a starting  
point  for  AI-assisted  employment  contract  review  under  German  law.  While  this  work  
demonstrates the value of jurisdiction-specific benchmarks for employment contract review, it  
remains limited to German Labor Law and does not address Arabic employment contracts or The  
Saudi Labor Law compliance.
Recognizing that retrieval quality is a critical yet underexplored bottleneck in legal RAG  
systems, Pipitone and Houir Alami (2024) introduced LegalBench-RAG, the first benchmark  
specifically designed to evaluate the retrieval step of RAG pipelines in the legal domain (Pipitone  
and Houir Alami, 2024). Constructed by tracing the context used in LegalBench queries back to  
their original locations within a legal corpus, the benchmark comprises 6,858 human-annotated  
query-answer  pairs  spanning  over  79  million  characters  of  legal  text.  Their  evaluation  
demonstrated that advanced chunking techniques, such as the Recursive Text Character Splitter  
(RTCS), significantly enhance retrieval performance, while general-purpose rerankers such as  
Cohere's model showed notable limitations in the legal domain, underscoring the need for domain-
specific retrieval tools. However, LegalBench-RAG is restricted to English legal text and assumes  
that each query is answered by exactly one document, precluding evaluation of cross-document  
reasoning, a critical requirement for complex, multi-article compliance tasks such as those arising  
under the Saudi Labor Law.
Shaligar et al. (2024) further examined AI applications in the production and analysis of  
digital documents and electronic evidence in civil and criminal litigation, reviewing how NLP,  
computer vision, and machine learning technologies can enhance the accuracy of digital evidence  
analysis in judicial processes (Shaligar et al., 2024). Their findings confirm that AI can effectively  
7

identify, extract, and analyze digital evidence, improving transparency in court proceedings.  
However, the study still doesn’t go beyond just theory, it doesn’t actually propose or test a real AI  
system, or check if it meets the rules of specific laws like the Saudi Labor Law.
Raptopoulos et al. (2025) proposed PAKTON, a modular multi-agent RAG framework for  
question-answering over long English legal agreements, comprising three collaborative agents, the  
Archivist,  the  Researcher,  and  the  Interrogator,  that  simulate  legal  professional  workflows  
(Raptopoulos et al., 2025). PAKTON is model-agnostic and demonstrated state-of-the-art retrieval  
and classification accuracy across multiple backbone LLMs on the ContractNLI benchmark, using  
hybrid retrieval combining BM25, dense embeddings, and graph-aware methods.
The literature review reveals three critical gaps that motivate this research. First, despite the  
proliferation of legal AI systems for English contracts, no publicly available Arabic employment  
contract datasets exist to support training and evaluation of automated contract analysis systems.  
Second, while legal technology has advanced significantly in Western legal contexts, research  
remains limited on automating compliance verification for the Saudi Labor Law, a comprehensive  
regulatory  framework  governing  millions  of  employment  relationships.  Third,  despite  the  
remarkable capabilities of LLMs in various legal tasks, their performance on Arabic legal text  
processing has not been systematically evaluated, particularly for specialized domains such as  
employment law. These gaps collectively hinder the development of practical AI solutions for  
Arabic-speaking legal practitioners and organizations operating under the Saudi Labor Law.  
Addressing these limitations not only requires the creation of benchmark datasets but also the  
development and rigorous evaluation of AI-powered systems specifically designed for Arabic legal  
compliance  tasks.  This  research  aims  to  bridge  these  gaps  by  introducing  the  first  Arabic  
employment contract dataset “AraEmpCont” tailored to the Saudi Labor Law, developing a  
framework for automated contract compliance review, and systematically evaluating multiple  
LLM approaches for Saudi Labor Law compliance verification.
3.METHODOLOGY AND SYSTEM ARCHITECTURE
This section explains the methodology conducted for the proposed system and the framework  
phases for reviewing and analyzing the employment contract clauses, with generating report for the  
compliance of the clauses against the Saudi Labor Law. To reach the final workflow of the  
proposed system, three main phases were followed:
Data Collection and Preparation:  Generating an  employment contract clauses dataset in  
accordance with the Saudi Labor Law building on real-world employment contract sources and  
annotated using domain experts.
System  Development  and  Features:  Developing  a  specialized  AI  system  for  contract  
analysis, using fine-tuned LLMs and Retrieval-Augmented Generation (RAG).
System  Evaluation:  Systematically  assessing  the  model’s  performance  against  human  
experts.
8

3.1Preparation of The Saudi Labor Law Corpus
Before starting developing the proposed system,  a pre-processing step was conducted to  
prepare the Saudi Labor Law document and converting it from its original format (.pdf) into a  
structured JSONL file.
The Saudi Labor Law (   نظامالعملالسعودي  )document is the primary source of data for this  
research; it was issued by Royal Decree No. (M/51) dated 23/8/1426 AH (corresponding to  
27/9/2005) along with its subsequent amendments (Ministry of Human Resources and Social  
Development, 2025). Originally, the document consisted of 245 articles organized into 16 parts.  
The consolidated text issued by the Ministry of Human Resources and Social Development1 notes 
that, before 2024, 31 articles had been repealed (Articles 14; 149, 150, 152, 156; 210–228; 236–
242) and two articles had been added (Articles 11 bis and 131 bis). The amendments approved on 6  
August 2024 (Royal Decree No. M/44), effective 19 February 2025, repealed seven further articles  
(195, 197, 203, and 205–208) and added two new articles (79 bis and 229 bis), leaving 211 articles  
in force. Article 1 (the title of the law) and Article 245 (publication and entry into force) were  
excluded because they contain no substantive provisions, giving the 209 articles used in this  
research to generate the contract clauses.
To make this document compatible with LLM, we utilized Microsoft Azure Document  
Intelligence, a cloud-based cognitive service employing advanced optical character recognition  
(OCR) and NLP techniques optimized for Arabic text extraction. This service was applied to the  
Saudi Labor Law PDF document, resulting a structured JSONL file in which each entry represents  
a single article containing its official number, chapter name, and full legal text. The conversion  
process involved intelligent document layout analysis to extract and align three key elements for  
each legal article:
Article Number: the article number as a string (e.g., "  المادة74 " / "Article 74")
Chapter  Name:  the  chapter  the  article  belongs  to  (e.g.,  " :  الفصلالثانياألحكام  
العامة" / "Chapter two: General Provisions")
Full Article Text: the cleaned article text as in the original document
JSONL format is a structured file widely compatible with large language models including GPT-
based architectures. The generated JSONL file was then reviewed manually by a domain expert  
(Saudi Labor Law practitioner) against the original Saudi Labor Law document to verify the  
accuracy, correct residual OCR errors, and ensure consistency. The subsequent preprocessing step  
involved cleaning the JSONL file by removing administrative annotations (such as amendment  
tags, e.g., 'عدلت…  'meaning 'amended…'), footnotes, duplicate entries, and unwanted data (noise).  
Additionally, consecutive blank lines were merged and whitespace was normalized throughout the  
file. Articles that became empty following the cleaning process were excluded from the final  
dataset. The final processed JSONL file consists of three fields, shown in Figure 1:
1 https://www.hrsd.gov.sa/sites/default/files/2025-11/labor-law.pdf  
9

3.2AraEmpCont Dataset Generation
As indicated in the literature review (Section 2), there is no publicly available Arabic dataset  
for employment contract clauses dedicated to verifying the compliance against the Saudi Labor  
Law, highlighting a significant gap in legal NLP research for the Arabic language. To address this  
gap,  we  developed  an  innovative  dataset  for  Arabic  employment  contract  clauses  named  
“AraEmpCont”, comprising contract clause samples, both compliant and non-compliant, based on  
the Saudi Labor Law. The dataset was validated by domain expert practitioners specializing in the  
Saudi Labor Law to ensure the legal accuracy and validity of the annotated label.
The proposed dataset AraEmpCont, which contains both training (fine-tuning) and testing  
sets, was generated by GPT-4.1 model using a few-shot prompting approach, based on actual  
contract clauses derived from ten real Saudi employment contracts provided by a Saudi domain  
expert specializing in the Saudi Labor Law. Each clause was labeled by the expert as either  
compliant or non-compliant, with identifying the specific legal article violated in non-compliant  
cases. These labeled examples served as few-shot examples in the generation prompts, which  
enable the model GPT-4.1 to produce clauses that are both legally accurate and contextually  
appropriate.
Due to the similarity in the structure of employment contract clauses, very low temperatures  
produced near-duplicate outputs, while temperatures ≥ 0.7 increased the risk of legally incorrect  
clauses and hallucinated citations. Preliminary runs with T  {0.0 to 0.8}∈ showed that T = 0.3 gave 
the best balance between output consistency and sufficient linguistic variation.
Two different prompt templates were used to generate the labeled clause samples for each  
legal article ( مادةقانونية )in the Saudi Labor Law JSONL file. Each prompt template was provided to  
the model with specific generation instructions alongside with three few-shot examples derived  
from actual employment contract templates supplied by the domain expert, to ensure that the  
generated clauses reflected authentic Saudi employment contract language and structure. The  
actual employment contracts provided by the expert lawyer were merely templates and didn’t  
contain any client-personal data.
This  dual-template  approach  yielded  two  templates  that  produced  compliant  and  non-
compliant clauses, which were combined and divided into a fine-tuned set and a test set (shown in  
Table 1).{"  "رقمالمادة : "45"" "  ,المادة: " عقدالتأهيل  
     والتدريبعقديلتزمبمقتضاهصاحبالعمل  
      بتأهيلأوتدريبشخصإلعدادهفيمهنة  
."معينة, " " اسمالفصل : "  عقدالتأهيلوالتدريب  
}"      معغيرالعاملينلدىصاحبالعمل 
{"  "رقمالمادة : "50"" " ,المادة : "   عقدالعملهوعقد  
      مبرمبينصاحبعملوعامل،يتعهداألخير  
       بموجبهأنيعملتحتإدارةصاحبالعملأو  
  ." إشرافهمقابلأجر , " " اسمالفصل : "عقد 
}"العملFigure 1: Sample of the Saudi Labor Law 
JSONL file
10

The first template, termed the "correct prompt template," generated compliant contract  
clauses that adhered to the law, with each output specifying the relevant chapter name and article  
number to maintain traceability to the source legal provision. The prompt used to generate  
compliant cases is as follows:
# --- PROMPT TEMPLATES ---
CORRECT_TEMPLATE = """
       أنتخبيرفيصياغةومراجعةعقودالعملالسعودية .
مهمتك:
1.            غفقرةواقعيةمنعقدعملسعودي،مستندةفقطإلىمضمونالمادةالقانونية 4ص 
     امن 5مأدناه،بحيثتكونخاليةتما      الثغراتالقانونيةأوالغموض،وصالحة  
   لالستخدامالفعليفيالعقود .
2.           التذكررقمالمادةأونصالقانونبشكلمباشرداخلنصالعقد .
3.          امعأفضلالممارساتالقانونيةفيالمملكة 5يا،ومتماش 5قا،دقي 5حاجعلالنصواض  
 العربيةالسعودية .
-        ركزعلىتحويلمضمونالمادةإلىصياغةعقديةعملية .
-        تجنبأيعباراتعامةأوتكرارلألمثلةأوالتعليمات .
The second template, termed the "issue prompt template," complemented the first by  
generating non-compliant contract clauses that violated specific provisions of the Saudi Labor  
Law, with each output specifying the relevant chapter name, violated article number, and a detailed  
explanation of the specific legal violation. The prompt used to generate non-compliant clauses is as  
follows:
ISSUE_TEMPLATE = """
أنت خبير في مراجعة عقود العمل السعودية .
مهمتك:
1. اكتب ا5عمقط ا5يواقع من عقد عمل سعودي، بحيث يحتوي على جزء طبيعي (سليم) وجزء  
فيه مخالفة واضحة لنظام العمل، 5ءبنا على المادة أدناه .
2.          بعدالمقطعمباشرة،اكتبإجابةقانونيةموجهةلصاحبالعمل،تبدأبعبارة   :
" النقطة القانونية مخالفة للمادة{ رقم_المادة }من نظام العمل بسبب    "...
ثم حVضو السبب باختصار وبدقة .
- ال تذكر رقم المادة أو نص القانون داخل مقطع العقد نفسه .
-        زالمخالفةعلىمضمونالمادةالمعطاة Vكا،ور 5ياجعلالعقدواقع .
-          يجبأنتكونصياغتكواضحةودقيقةوقابلةلالستخدامالمباشرفينموذج  
 تدقيقالعقود .
-     ' :'   اكتابةجملةالنقطةالمخالفةبعدنصالعقد 5ميجبعليكدائ .
To ensure that the proposed system performance is tested on valid and accurate data,  the 
generated test set was reviewed by a domain expert practitioner, then verified by a senior lawyer  
specializing in Saudi Labor Law; which make the test set a gold-standard benchmark for evaluating  
the proposed system’s performance. The review process conducted by the experts is to confirm that  
the clauses classified as "compliant" are indeed legally valid under the Saudi Labor Law and the  
clauses classified as "non-compliant" include explanations of violations and references to legal  
articles. This intense verification process, conducted by two experts, ensures the reliability of the  
11

test set as an authoritative benchmark for evaluating automated systems designed for Saudi Labor  
Law compliance.
Each clause sample in both the fine-tuning and test datasets was labeled as either compliant (
 النقطةالقانونيةصحيحة " / The  legal  point  is  correct")  or  non-compliant  ( النقطة 
    القانونيةمخالفةمعذكرالمخالفة  " / The  legal  point  is  non-compliant  with  
identification of the violation”). The fine-tuning dataset comprises 627 annotated clause samples,  
while the test set comprises 250 samples (reduced to 227 after expert review; Section 3.2.3). The  
250 candidate clauses were balanced (125 compliant, 125 non-compliant). After expert review, the  
final test set contains 114 compliant and 113 non-compliant clauses. The input-output structure for  
each category is as follows:
-Compliant Clauses: The user message contains a standalone Arabic contract clause that is  
legally  compliant  with  a  specific  Saudi  Labor  Law  article.  The  corresponding  assistant  
response consists solely of the fixed phrase "   النقطةالقانونيةصحيحة "( "The legal 
point is correct"), enforcing a strictly constrained output format to enable reliable automated  
evaluation, as illustrated in Figure 2.
-Non-Compliant Clauses: The user message contains a realistic Arabic contract clause that  
deliberately violates a specific Saudi Labor Law article. The assistant response begins with the  
fixed phrase "     } {    النقطةالقانونيةمخالفةللمادةرقممننظامالعملبسبب 
"( "...The legal point violates Article {number} of the Labor Law because..."), followed by a  
concise and legally precise explanation of the violation grounded in the substance of the  
relevant article (e.g., "     النقطةالقانونيةمخالفةللمادة77 ..."), as demonstrated in Figure 3.{"messages": [
    {"role": "user",
      "content": "      اتفقالطرفانعلىأنأجرالبحار 
       عنمدةالرحلةالبحريةالمحددةبالعقد، <اًلصرفكام Aي 
      واليؤثراختصارمسارالرحلةعلىاستحقاقه ".
    },
    {"role": "assistant",
      "content": "  النقطةالقانونيةصحيحة "} ] }
Figure 2: Compliant clause sample
12

3.2.1AraEmpCont Training Set (Fine-tuning dataset)
The training (fine-tuning) dataset is the core component of the AraEmpCont benchmark  
which consists of 627 annotated clause samples distributed as 418 compliant (66.7%) and 209 non-
compliant (33.3%) clauses that cover all the applicable articles of the Saudi Labor Law. Unlike the  
test set, the training set wasn’t expert reviewed. The training set is approximately 2.8 times larger  
than the final reviewed test set (627 vs. 227), which provides the model with sufficient diversity of  
examples to learn robust compliance patterns. The dataset is converted to JSON file, where each  
record consists of two fields:
-User role → a standalone Arabic contract clause, with explicit article references removed to  
prevent label leakage during inference.
-Assistant role → a gold-standard legal verdict comes from the generation template and expert  
review for the test set that formatted according to strict compliance templates (demonstrated in  
Figures 2 and 3):
oCompliant: "   النقطةالقانونيةصحيحة "( "The legal point is correct")
oNon-compliant: "     النقطةالقانونيةمخالفةللمادة {  }رقممننظام  
 العملبسبب … "( "The legal point violates Article {number} of the Labor Law  
because...")
This dataset is used to train the model and specifically adapt its weights for the task of reviewing  
compliance in Arabic employment contract against the Saudi Labor Law. The fine-tuning dataset  
directly shapes model behavior, which enable the proposed system to identify compliance issues  
within contract clauses, generate legally structured responses aligned with the Saudi legal practice,  
and accurately apply and cite the relevant articles from the Saudi Labor Law.{"messages": [
    {"role": "user",
      "content": "   )  (   يلتزمالطرفاألولصاحبالعملبدفعجميع 
   ()     قةالتعاقدية اًلمستحقاتالطرفالثانيالعاملعندانتهاءالع 
        .  امنتاريخانتهاءالخدمةوفي <مثينيو اًللمدةأقصاهاث اًلخ
          لاًلحالإنهاءالعقدمنقبلالعامل،يتمدفعمستحقاتهخ 
   .       شهرمنتاريخاإلنهاءويحقللطرفاألولحسمأيديون 
     مستحقةلهمنالمبالغالمستحقةللعامل ".},
    {"role": "assistant",
      "content": "    النقطةالقانونيةمخالفةللمادة 88   مننظام 
        العملبسببتجاوزالمدةالنظاميةالمحددةلتصفيةحقوق 
         العاملبعدانتهاءالخدمة،حيثيجبدفعاألجوروتصفية 
          قةإذاأنهىصاحبالعمل اًللأسبوعمنانتهاءالع اًلالحقوقخ 
         لاًللأسبوعينإذاأنهىالعاملالعقد،وليسخ اًلالعقد،وخ 
     اكماوردفيالعقد <مثينيو اًلث".} ] }
Figure 3: Non-compliant clause sample
13

3.2.2AraEmpCont Testing Set
The testing set constitutes the second component of the AraEmpCont benchmark dataset,  
validated and corrected by the Saudi Labor Law experts. All the synthetic clauses were filtered  
through a validation process before inclusion in the final evaluation set. Each clause was reviewed  
by a domain expert to ensure the validity of clause text, its legally mapped, and all labels were  
consistent and legally accurate. All the clauses that have unclear language, weak rationale, or  
misaligned article mapping were either corrected or removed.
The domain expert was provided with an Excel sheet containing the following fields: Case,  
Corrected Case, Labor Law Content, Chapter Name, Reviewer Comments, Ground Truth Answer,  
Reviewer  Decision  after  Edit,  Labor  Law  Number,  and  Reviewer  Decision.  The  reviewer  
determined whether each case should Pass (correct and retained), Needs Revision (requires  
modification but retained after correction), Not Needed (article inapplicable to employment  
contracts, excluded), Fail (poor quality, excluded), or Corrected (corrected by the expert). These  
decisions were verified through consultation with a senior labor law practitioner.
To ensure traceability, each case was linked back to its article number and chapter. Figure 4  
presents a sample of the Excel file provided to the domain expert. Each row corresponds to a single  
candidate clause paired with its human evaluation record as follows:
Case: the original generated clause text in Arabic, without embedded article number reference.
Corrected Case: reviewer-edited version incorporating textual refinements (e.g., grammar,  
clarity, alignment with article intent).
labor law content: the reference Saudi Labor Law article text grounding the case.
chapter_name: the chapter of the Saudi Labor Law from which the article was derived (e.g., "
األجور“ / "Wages”).
Reviewer Comments : documenting issues, ambiguities, or justifications for edits written by  
the experts.
Ground Truth Answer : the gold-standard compliance verdict (“  النقطةالقانونية  
صحيحة” or “   النقطةالقانونيةمخالفةللمادة  ”….)
Reviewer Decision after Edit : final decision after revision (Pass, Corrected, Needs Revision,  
Not Needed, or Fail).
Labor Law Number : the official article number (numeric).
Reviewer Decision : the final adjudicated outcome (Pass = retained, Fail = excluded) following  
consultations with a senior labor law practitioner.
14

Figure 4: Sample of the excel file provided to the domain experts
After completing the reviewing process, 227 of the 250 candidate clauses were retained, with 23  
cases excluded due to ambiguity, weak formulation, or non-alignment with the relevant legal  
articles. These 227 validated clauses form the gold-standard core for the downstream tasks  
evaluation  and  serve  as  benchmark  for  evaluating  legal  compliance  detection  in  Arabic  
employment contract clauses under the Saudi Labor Law.
The test set is converted to JSON file where each record follows the same two-turn dialogue  
structure as the fine-tuning dataset. The final test set comprises 227 gold-standard clauses (114  
compliant and 113 non-compliant), serving as the cornerstone evaluation resource for evaluating  
the performance of the proposed system in the different approaches. Table 1 demonstrates the  
distribution of AraEmpCont dataset.
Table 1: Class Distribution of AraEmpCont dataset
Component Total Compliant Non-compliant
Fine-tuning set 627 418 209
Test set 227 114 113
Total 854 532 322
3.2.3Test Set Validation and Annotation Quality
To ensure the reliability and legal validity of the AraEmpCont test benchmark, all 250  
candidate clauses were reviewed by two domain experts. First, a domain expert practitioner  
reviewed the clauses, then a senior expert specializing in Saudi Labor Law re-reviewed the  
practitioner decisions. The two reviewers achieved 93.6% raw agreement on re-review disposition  
(234/250 cases). The 16 disagreements (6.4%) were confined to two systematic boundary patterns:  
five cases where the practitioner assigned Not Needed but the senior expert determined Needs  
Revision, reflecting a difference in article applicability assessment; and eleven cases where the  
15

practitioner assigned Corrected but the senior expert assigned Fail, indicating the application of a  
stricter quality threshold by the more experienced reviewer. All the disagreement clauses were  
resolved through senior expert adjudication, whose final decisions constitute the ground truth  
labels. After finishing this process, 23 clauses were excluded (11 compliant and 12 non-compliant),  
yielding the final AraEmpCont test set of 227 clauses (114 compliant and 113 non-compliant).
3.3System Development and Features
This section describes the architecture of the proposed system and the methodology followed  
through developing the system which comprises four key components: structured data reformatting  
and preprocessing, fine-tuning of GPT models on Saudi Labor Law contract pairs, Retrieval-
Augmented Generation (RAG) infrastructure, and a hybrid pipeline combining fine-tuning and  
retrieval for automated Arabic employment contract compliance review.
3.3.1Fine-Tuning Configuration
Two models were fine-tuned through the OpenAI fine-tuning API: GPT-4.1 (snapshot gpt-4.1-
2025-04-14) and GPT-4.1-mini (snapshot gpt-4.1-mini-2025-04-14). Both used the same training  
set of 627 clause–verdict pairs. Each example is a user message containing a contract clause, paired  
with an assistant response in the constrained verdict format described in Sections 3.2 and 3.2.1. A  
separate set of 119 examples, with no overlap with the training data, was used for validation during  
training. Model performance was then evaluated on a held-out test set of 227 clauses, which was  
used in neither training nor validation.
3.3.2Experimental Model Configurations
To  identify  the  optimal  model  configuration  for  the  proposed  system,  four  distinct  
approaches  were  systematically  developed  and  evaluated:  (1)  Approach  A:  Baseline  
Configuration,  (2)  Approach  B:  Fine-tuned  model  Configuration,  (3)  Approach  C:  RAG  
Configuration, and (4) Approach D: Hybrid Configuration. Each approach was evaluated using the  
gold-standard AraEmpCont test set to determine its effectiveness for legal compliance detection.
Approach A: Baseline Configuration
In this approach, seven general-purpose GPT models, GPT-3.5-turbo, GPT-4.1-mini, GPT-
4.1, GPT-4o, GPT-5-mini, GPT-5-nano, and o4-mini, were examined and evaluated on a contract  
compliance classification task, without domain adaptation by fine-tuning the models or using RAG  
for retrieving. This approach aims to assess the capabilities of the inherent legal reasoning of these  
models and use them to establish a baseline for measuring their performance against using fine-
tuning and RAG in other approaches.
The workflow begins with using the model GPT-4o to segment the uploaded employment contract  
into individual legal clauses using the prompt: "       قسمنصالعقدإلىبنودقانونيةكل  
 بندبسطر "
"(Segment the contract into legal clauses, each clause on a separate line").
Each clause is then submitted directly to the baseline model using Zero-shot strategy prompting.  
Zero-shot strategy: the model receives each clause without any prior examples, relying entirely on  
16

its pre-existing general knowledge to classify the clause as compliant or non-compliant against the  
Saudi Labor Law.
The models in this approach rely entirely on parametric knowledge acquired during pre-training  
without using any retrieval mechanism. Once all clauses are analyzed, GPT-4o is used to generate  
a three-part compliance summary report covering: (1) a general contract overview, (2) contractual  
strengths, and (3) improvement points with actionable recommendations.
Approach B: Fine-tuned Configuration
This approach employs AraEmpCont fine-tuning dataset (627 annotated samples) to fine-
tune two GPT models, GPT-4.1 (gpt-4.1-2025-04-14) and GPT-4.1-mini (gpt-4.1-mini-2025-04-
14) to adapt their weights to the specialized task of Arabic employment contract compliance review  
under the Saudi Labor Law . 
The workflow begins with structuring the data by reformatting each contract clause and its  
corresponding gold-standard verdict from the AraEmpCont fine-tuning dataset as message-based  
training pairs in JSONL format following the current OpenAI fine-tuning structure:
}"messages": [
}"role": "user", "content": "<CLAUSE>" {,
}"role": "assistant", "content": "<verdict>" {
]{
This structured format enables the model to learn the mapping between a given clause and  
its correct legal verdict. The 627 annotated training pairs were uploaded to the OpenAI platform via  
the API, then each model (GPT-4.1 and GPT-4.1-mini) was fine-tuned separately, to compare their  
performance  under  identical  conditions.  During  fine-tuning  phase,  different  key  training  
indicators, validation accuracy, training loss, and signs of overfitting, were monitored.
At inference time, temperature was set to 0 and the pipeline follows the same structure as Approach  
A. GPT-4o first segments the uploaded contract into individual legal clauses, then each clause is  
submitted to the fine-tuned model (ft-GPT-4.1 or ft-GPT-4.1-mini) using a two-message prompt  
comprising the full contract text and the individual clause under review:
System: ANALYZE_CHUNK_PROMPT
User:
"====   نصالعقدكامل  : ====
}full contract text {
====  بنودالعقد  : ====
}current clause {"
The fine-tuned model generates a compliance verdict in the constrained output format:
-Compliant: "   النقطةالقانونيةصحيحة "
-Non-compliant: "    } {    النقطةالقانونيةمخالفةللمادةرقممننظامالعمل  
بسبب"...
Once all clauses are analyzed and validated, GPT-4o generates a three-part compliance  
summary report. This approach evaluates the extent to which fine-tuning the models on the Saudi  
17

Labor Law contract clauses improves classification accuracy over the general-purpose baseline,  
without relying on external retrieval mechanisms.
Approach C: RAG-augmented with GPT Models
This approach combines each GPT model with a RAG pipeline, linking compliance  
assessments to approved articles of the Saudi Labor Law during the inference time, without  
domain-specific fine-tuning. RAG system combines information retrieval with generative models,  
significantly enhancing the quality and accuracy of responses in various applications (Genesis and 
Keane, 2025).
For each contract clause, a retrieval module searches a vector index Facebook AI Similarity  
Search (FAISS), built from 209 Saudi Labor Law articles and returns the five articles most  
semantically similar to the clause with k=5. Each retrieved article is formatted with its article  
number (_رقمالمادة  ,)article text (المادة ,)and chapter name ( _اسمالفصل  .))The clause 
and the retrieved articles are then combined in a prompt consisting of two messages:
System: ANALYZE_CHUNK_PROMPT_RAG
User:
"====  بنودالعقد  ====
}clause{
====     نصوصنظامالعملذاتالصلة  ====
المادة }number{ )}chapter{(:
}article text { 
..."
The system prompt instructs the model to act as a Saudi Labor Law consultant and to return its  
verdict in a constrained format: “   النقطةالقانونيةصحيحة  ”for a compliant clause, or “
} {    النقطةالقانونيةمخالفةللمادةرقم ...  ”followed by the reason for a non-
compliant clause.  Unlike Approach D, Approach C uses plain top-5 cosine retrieval, with no  
MMR, no self-critique and no reformulation cycles.
Seven base models were evaluated in this configuration: GPT-3.5-turbo, GPT-4.1-mini, GPT-4.1,  
GPT-4o, GPT-5-mini, GPT-5-nano, and o4-mini. GPT-3.5-turbo and the GPT-4 family used a  
temperature of 0; o4-mini and the GPT-5 models were run with their default settings, as they do not  
accept a temperature parameter. In the evaluation, each model was applied to the 227 clauses of the  
test set, which were provided already segmented. In the deployed system, the uploaded contract is  
first segmented into clauses by GPT-4o, as in Approaches A and B.
Retrieval Infrastructure: FAISS-Based Vector Indexing
Facebook AI Similarity Search (FAISS) is a vector-based retrieval infrastructure that  
provides efficient similarity search over large collections of dense vectors (Johnson et al., 2021) . 
FAISS offers high performance capabilities for similarity search across large-scale dense vector  
representations, essential for grounding language model responses in authoritative legal text. Each  
of the 209 Saudi Labor Law articles was processed and converted into vector representations  
(embeddings) using OpenAI's text-embedding-3-large model and then indexed in FAISS to create  
a searchable legal knowledge base. During the evaluation phase, the RAG system queries the  
18

FAISS index to identify the five articles most semantically similar for each contract clause; these  
articles  are  then  incorporated  into  the  prompt  and  sent  to  the  GPT  model  for  compliance  
assessment.
Approach D: Hybrid (Fine-tuned GPT + RAG)
This approach combines the fine-tuned models used in Approach B with the RAG system,  
while integrating a self verification step (self-critique) using GPT-4o-mini; this configuration is the  
most comprehensive among the evaluated options. The self-critique step is used to validate each  
RAG-generated verdict against the retrieved legal articles, to prevent hallucinations and ensure  
legally accurate compliance assessments. The workflow extends the Approaches B and C with  
using the fine-tuned model from Approach B (ft-GPT4.1 or ft-GPT4.1-mini) to generate the  
compliance verdict using the retrieved articles, and then validate that verdict by GPT-4o-mini.
The workflow starts with GPT-4o segmenting the uploaded contract into individual legal  
clauses. For each clause, the FAISS retrieval module performs a search based on Maximum  
Marginal  Relevance  (MMR),  using  settings  (k=5,  fetch_k=32)  with  cosine  similarity  as  an  
alternative, to retrieve the top five most relevant Saudi Labor Law articles. MMR search was  
selected to strike a balance between relevance and diversity while avoiding the retrieval of  
redundant  articles.  Each  retrieved  article  is  formatted  to  include  the  article  number  ( رقم 
المادة )and chapter name (  اسمالفصل  )to maintain full information traceability.
The top five retrieved articles and the clause text, from the uploaded contract, are combined in a  
structured two-section prompt and submitted to the fine-tuned GPT-4.1 for initial compliance  
verdict generation:
System: ANALYZE_CHUNK_PROMPT
User:
"====   نصالعقدكامل  : ====
}full contract text {
====   البندمحلالمراجعة  : ====
}current clause {
==== )  (    نصوصالنظامذاتالصلةمناالسترجاع  ==== 
المادة }number{ )}chapter{(:
}article text { ..."
The fine-tuned model generates a compliance verdict in the constrained output format:
-Compliant: "   النقطةالقانونيةصحيحة "
-Non-compliant:  "   } {     النقطةالقانونيةمخالفةللمادةرقممننظام  
 العملبسبب ."...
The initial verdict and the retrieved articles are passed to GPT-4o-mini using the following self-
critique prompt:
SELF_CRITIQUE_VERDICT_PROMPT = )
"  .        .   أنتمراجعقانونيتحققمنتطابقالحكممعالموادالمسترجعةإنوجدت  
   حالحكمبإيجاز Vحا،ص 5ضتناق.\n"
19

"أخرج JSON  بالمفاتيح : is_consistent,  notes  )list(,  revised 
)string(."
"[المواد]\n}context{\n\n"
"[الحكم]\n}verdict{\n"(
("You are a legal reviewer. Verify that the verdict is consistent with the retrieved articles. If a  
contradiction exists, briefly correct the verdict. Output JSON with keys: is_consistent, notes (list),  
revised (string).").
GPT-4o-mini reads both the initial verdict and the retrieved legal articles and determines  
whether they are consistent. The self-critique returns a structured JSON response with three fields:
-is_consistent:  boolean indicating whether the verdict aligns with the retrieved  
articles
-notes: a list of identified contradictions or observations
-revised: a corrected verdict if inconsistency is detected.
If is_consistent is true, the original verdict is retained as the final output and the pipeline  
proceeds immediately to the next clause without additional retrieval cycles. If is_consistent is  
false, the contract clause is reformulated by GPT-4o and the steps are repeated for up to three  
cycles. If is_consistent is still false, GPT-4o-mini directly provides the corrected verdict in the  
revised field in a single pass, which immediately replaces the original verdict. If the JSON response  
cannot be parsed due to a formatting error, the original verdict is retained as a fallback.
Once all clauses have been processed and validated, GPT-4o aggregates the non-compliant clause  
verdicts into a three-part compliance summary report covering: (1) a general contract overview and  
overall  compliance  status,  (2)  contractual  strengths  and  legally  sound  provisions,  and  (3)  
improvement points identifying specific violations with actionable recommendations.
The final output is a structured JSON object containing the compliance summary and per-
clause details including the validated verdict, original clause text, and referenced Saudi Labor Law  
article numbers.
As discussed in subsection 3.3.2, four different model configurations were evaluated to  
develop  the  final  proposed  system.  Different  experiments  were  conducted  among  the  four  
approaches using six evaluation metrics, the proposed system (Hybrid configuration) combining a  
Fine-tuned GPT model with RAG (Approach D) achieved the highest performance (Section 5).  
Figure  5  illustrates  the  complete  workflow  of  the  proposed  system  based  on  Approach  D  
incorporating multiple mechanisms such as data preparation, model development, evaluation, and  
development, which ensure the proposed system is accurate, reliable, and scalable, as well as  
capable of being refined for practical application within the context of the Saudi Labor Law.
20

Figure  5: Proposed system framework Hybrid Configuration using RAG + Fine-tuned Model  
(Approach D)
3.3.3Structured LLM Pipelines and Context Preservation
Dealing and managing long, complex legal  documents, such as  Arabic  employment  
contracts, requires a structured approach to avoid issues related to token limit and loss of context,  
which prevent the processing of the entire contracts in a single pass (Davenport, 2025). These  
challenges are particularly acute in Arabic legal documents, where morphological complexity and  
specialized terminologies make it difficult to maintain contextual coherence throughout long texts.  
To overcome these limitations, we employed a structured pipeline that prioritizes individual  
clauses and maintains explicit awareness of metadata throughout the contract review process. This  
approach addresses three main challenges:
1.Contextual Stability: maintaining a specific level of detail regarding individual clauses  
ensures that the model’s processing pipeline remains aligned with the articles and chapters  
of the Saudi Labor Law. This mechanism guarantees that compliance assessments are  
grounded in the appropriate legal framework, thereby preventing contextual drift and  
avoiding the conflation of unrelated contractual obligations.
2.Enhancing Traceability: each decision related to the compliance of the verdict can be traced  
back to the specific legal articles retrieved. The processing mechanism records the articles  
21

of the Saudi Labor Law that were referenced during the evaluation of each clause, thereby  
establish an audit record that supports legal position and enables human verification.
3.Hallucination Mitigation: injecting retrieved article text and explicit article number into the  
prompt context helps the pipeline constrains the model's reasoning to authoritative legal  
sources rather than potentially outdated parametric knowledge. This is especially critical  
for Arabic legal text, where morphological complexity and domain-specific terminology  
can lead to misinterpretation.
Document Segmentation and Arabic Text Preprocessing
The clause segmentation process decomposes contracts into atomic legal units using the  
instruction: 
"        قسمنصالعقدإلىبنودقانونيةكلبندبسطر  "
"(Segment the contract text into legal clauses, each clause on a separate line").
This clause-level segmentation maintains focus on individual provisions, which produce cleaner  
compliance verdicts while reducing cross-contamination between unrelated obligations.
Due to special characteristics of Arabic words, Arabic employment contracts present  
unique  segmentation  challenges  due  to  their  stacked  verbal  constructions  ( / /يحقيلتزمال  
/يجوزيتحمل  – is entitled/ is obligated/is not permitted/bears responsibility) that can merge  
multiple obligations if simplistically segmented. To address this challenge, the system employs a  
hybrid approach which combines the rule-based preprocessing with the LLM-based refinement.  
Rule-based segmenters divide the text into legal triggers, Arabic bullets points, and semicolons  
before  LLM  refinement.  For  clauses  that  contain  cross-references  (e.g.,  "  وفقالمادة  
 المذكورةأعاله " / "according to the article mentioned above"), overlapping sliding windows of  
10-20% overlap ensure boundary references remain interpretable.
Normalization of the Arabic text was applied to ensure consistent processing, which  
includes: removal of tatweel ( ــ ,)an extension of a decorative character that causes identical words  
to be treated as distinct tokens (e.g., "نظام "vs. "نظـــام ;)"the removal of diacritical marks  
(e.g., "`ب`ت`ك" → "كتب ,)"which are generally omitted in contemporary Arabic legal documents;  
normalization  of  Eastern  Arabic-Indic  numerals  ( ٠-٩ ) to  Western  numerals  (0-9);  and  
standardization of spacing for consistent tokenization.
Legal Knowledge Retrieval and Metadata Injection
Following the segmentation phase, the RAG component retrieves relevant legal provisions  
from the Saudi Labor Law corpus indexed in FAISS and injects the structured metadata into the  
evaluation context. For each clause, the system retrieves the top five most relevant articles and  
integrates three metadata components: article number (  رقمالمادة  ,)chapter name ( اسم 
الفصل ,)and article text (  نصالمادة  .)Explicit article numbers and chapter names (e.g., "(
 المادة175 ( العملالبحري " / "Article 175 (Maritime Employment)") serve as reference  
points that prevent article deviation and guide the model toward the appropriate legal domain.
The  system  incorporates  several  reliability  enhancements  including:  pre-filtering  of  
lexicon using domain-specific keywords reduces false citations for near-number (e.g., Article 175  
22

vs. 176); reranking of retrieved candidates reduces irrelevant results; and primary article identifiers  
enable post-processing validation to detect hallucinated article numbers.
To prevent overconfident errors when retrieval quality is insufficient, the system applies a  
similarity threshold. If no retrieved article exceeds a cosine similarity of ( cos ≥ 0.35), the system 
returns the following response instead of generating an unreliable answer:
"'  –   ' :       ايلزممراجعة 5مإنلمتجدمادةداعمةبوضوح،أعدغيرواضحنظا  
بشرية"
"(If no clearly supporting article is found, return: 'Not clear under the law — human review  
required'").
Compliance Assessment and Output Formatting
The pipeline enforces constrained output formats to ensure consistency and parseability:
-Compliant clauses: "   النقطةالقانونيةصحيحة "( "The legal point is correct")
-Non-compliant clauses: "    النقطةالقانونيةمخالفةللمادة  <رقم> ... 
< السببالمختصر <"( "The legal point violates Article >number <... >brief reason <")
The system validates outputs against a JSON schema specifying required fields ( clause_id, 
verdict, article, chapter, reason, confidence ), as shown in Figure 6, and automatically re-prompts  
if validation fails ("format-fix loop").
 
The prompting strategy employs a hidden scratchpad approach to balance reasoning 
depth with output conciseness:
"        ا،لكنأعدالمخرجاتبالصيغةالمحددةفقط 5ييمكنكالتفكيرداخل "( "You 
may think internally but return outputs in the specified format only").
Negative instructions prevent hallucination: "       التذكرموادغيرمعروضةفيسياق  
االسترجاع.       '  ا5مإنلمتوجدمادةداعمة،استخدمغيرواضحنظا '"( "Do not 
mention articles not in the retrieval context. If no supporting article exists, use 'Not clear under 
the law'").
Contract-Level Synthesis and Reporting
At the contract level in Approach D, the system aggregates clause-level verdicts into a  
comprehensive  compliance  report.  Violations  are  grouped  by  legal  domain  { "clause_id": "<uuid>",
  "verdict": "| صحيحةمخالفة ,"
  "article": "175|—",
  "chapter": " العملالبحري |—",
  "reason": "≤ 2 جمل,"
"  confidence": 0.0}
Figure 6: structured outputs using JSONL schema 
validation
23

(wages/women/minors/maritime/  disciplinary/safety)  and  weighted  by  severity  into  three  
categories:
-Critical ( حرجةاآلن  :)statutory violations with immediate legal consequences.
-Amendment Required (  تعديلمطلوب  :)procedural non-compliance requiring correction.
-Optional Improvements (  تحسيناتاختيارية  :)best-practice recommendations.
Each summary item includes explicit tracebacks linking clause IDs to specific Saudi Labor Law  
articles, enabling quantitative audits, comparative studies across contract types, and efficient  
human review. The contract summary follows a strict template:
"  (  أبرزالمخالفاتحتى 5  )،كلسطر { : { – }  { :}المادةعنوانالمخالفةإصالح  
 ≤ مقترح12 كلمة} " ("Top violations (up to 5), each line: {Article}: {Violation title} –  
{Proposed fix ≤ 12 words}")
Computational Efficiency Strategies
To manage latency and minimize API costs while maintaining context quality, the pipeline  
employs several efficiency strategies:
-Batch Retrieval Caching: stores results for similar clauses (e.g., all maritime employment  
provisions), avoiding redundant FAISS queries.
-Adaptive k-Scheduling: begins with k=5 retrieved articles; if no satisfactory answer is  
found, the RAG system reformulates the query and repeats the cycle up to three times,  
retrieving up to 15 articles total (5 per cycle).
-Context  Aggregation:  for  standard  contexts  (k≤5),  the  "stuff"  strategy  combines  all  
retrieved articles into a single prompt; for larger contexts, map-reduce methods limit token  
usage at the cost of additional API calls.
-Clause Deduplication: uses normalized clause hashes to detect near-duplicate provisions  
across contracts, preventing redundant analysis in contract portfolios.
This structured pipeline forms the foundation for all experimental evaluations in Section 4,  
where Baseline (A), Fine-Tuning (B), RAG (C), and Hybrid (D) configurations are evaluated using  
six  metrics:  Exact  Match,  BLEU  Score,  Semantic  Similarity,  Factual  Correctness,  Answer  
Accuracy, and Answer Relevancy.
3.3.4System Output
The system outputs a structured JSON object containing the compliance summary and per-clause  
details including the compliance verdict, original clause text, and referenced Saudi Labor Law  
article numbers, as illustrated in Figures 7 and 8.
Results are presented through two interface views (shown in Figures 7 and 8) and are available for  
CSV  export  to  enable  further  review  and  documentation  by  legal  practitioners.  Figure  7  
demonstrates that the Dashboard shows: total clauses analyzed, non-compliant clauses, compliant  
clauses. In addition, the summary report consists of three main sections: (1) general contract  
overview (2) contractual strengths (3) improvement points with recommendations. The contract  
review pipeline produces a structured output comprising two components:
24

1.Compliance Summary: a comprehensive Arabic-language report generated by GPT-4o, 
covering (demonstrated in Figure 7).
-Total number of reviewed clauses.
-Number of compliant and non-compliant clauses.
-Overview of contract strengths.
-Identified violations with actionable recommendations.
2.Per-Clause Details: for each analyzed clause, the system records (demonstrated in Figure 8):
-Clause text (original Arabic) - Compliance verdict:
Compliant: "   النقطةالقانونيةصحيحة "
Non-compliant: " } {    النقطةالقانونيةمخالفةللمادةرقم 
بسبب ."...For each non-compliant clause, the original Saudi Labor Law article 
text is displayed alongside the verdict.
-Referenced Saudi Labor Law articles.
-Self-critique metadata (Approach D only)
Figure 7: Summarization results from the proposed system
25

Figure 8: Contract clauses details result from the system
4.SYSTEM EVALUATION
To assess and optimize the system performance, a comprehensive evaluation framework  
was conducted using six-metric framework covering surface-level alignment, semantic closeness,  
and legal fidelity, with overall performance summarized using the mean evaluation metric scores.  
All model configurations were evaluated against the AraEmpCont gold-standard test set, with cost  
and processing time compared against human legal expert benchmarks established in prior studies  
(Martin et al., 2024; Whitehouse et al., 2025).
We structured systematic comparisons between human legal experts and multiple AI model  
configurations to benchmark how different approaches perform relative to traditional human  
review. Following previous studies of LLM-based contract and invoice review (Martin et al., 2024;  
Whitehouse et al., 2025) , we adapted their benchmarking framework to the context of Arabic  
employment contract review under the Saudi Labor Law.
4.1Model Refinement and Benchmarking Methodology
The model refinement process follows an iterative approach designed to continuously improve  
performance after initial training. The refinement cycle incorporates two key components:
Accuracy assessment: where model outputs are regularly evaluated against expert-validated  
gold labels to identify performance gaps and systematic errors.
Performance metrics: cost-efficiency, accuracy, and processing speed are tracked following  
benchmarks  established  in  Better  Call  GPT  (Martin  et  al.,  2024)  and  Better  Bill  GPT  
(Whitehouse et al., 2025).
In contract review, Martin et al. (2024) found that the best LLM (GPT-4-1106) achieved an F-score  
of 0.87 for issue determination, comparable to legal process outsourcers and close to junior  
lawyers, while being up to 77 times faster than junior lawyers and reducing cost by more than  
99.97% (Tables 2, 4 and 5). In a follow-up study on legal invoice review, Whitehouse et al. (2025)  
26

reported F-scores of up to 0.92, review speeds 50–80 times faster than human reviewers, and cost  
reductions of over 99% (Tables 1, 3 and 4).
Domain  Adaptation  for  Arabic  Legal  Context.  Our  evaluation  compares  AI  model  
configurations against junior and senior labor-law practitioners whose review time and cost were  
obtained through a structured survey (Section 5.4). The comparison covers seven key dimensions :
Compliance accuracy:  the frequency with which the model’s output matches the reference  
classification established by experts, which is quantified using six evaluation metrics (Tables 2  
and 3).
Style clarity: the readability, structure and professional tone of the model's output relative to  
human legal writing.
Hallucination risk:  the probability that the model cites non-existing or irrelevant Saudi Labor  
Law articles or gives legally unsupported justifications.
Consistency: the degree to which the same input yields the same verdict across runs and  
reviewers.
Scalability: the ability to handle growing contract volumes and to remain current with  
amendments to the Saudi Labor Law .
Time per Contract:  the processing time needs to review one employment contract.
Cost per Contract:  the financial cost of reviewing one contract using API costs for AI systems  
and hourly rates for human reviewers.
Metrics were computed using the RAGAS evaluation framework, with GPT-4o-mini serving as the  
evaluator  language  model  for  LLM-based  metrics  and  OpenAI’s  text-embedding-ada-002  
embeddings (Subsection 4.2) for semantic similarity calculation.
To systematically evaluate the proposed system, we conducted comprehensive experiments  
comparing four distinct model configuration families: LLM baseline models (general-purpose  
LLMs without fine-tuning or retrieval), fine-tuned LLMs (domain-specialized through training on  
the AraEmpCont dataset), RAG-enhanced models (combining LLMs with FAISS-based retrieval  
of relevant Saudi Labor Law provisions), and hybrid models (combining fine-tuned LLM with  
RAG). The detailed architecture and rationale for each configuration are presented in Subsection  
3.3.2, with experimental results Subsection 5.3.
4.2Evaluators
To ensure consistent and unbiased scoring across all experimental configurations, a single  
evaluator  model  was  applied  uniformly  to  all  fine-tuned,  RAG,  Hybrid,  and  Baseline  
configurations, avoiding interpretation bias that could arise from using different evaluators for  
different model families.
GPT-4o-mini  served  as  the  sole  evaluator  model,  deployed  within  the  RAGAS  evaluation  
framework (Es et al., 2024) with temperature set to 0 to ensure deterministic, reproducible scoring.  
RAGAS  (Retrieval-Augmented  Generation  Assessment)  is  an  LLM-as-judge  evaluation  
framework that employs language models as judges to assess the quality of RAG system outputs.  
In this study, all metrics were computed against the gold-standard reference.
27

Retry  mechanisms  ( max_retries=4 )  and  timeout  safeguards  (350  seconds  per  
evaluation call) were configured to ensure evaluation stability and prevent failures due to API rate  
limits or network variability. Parallel evaluation was configured with up to four concurrent  
workers (max_workers=4 ) to accelerate metric computation across the test set.
For semantic similarity calculation, OpenAI's text-embedding-ada-002 model, the default  
OpenAI embedding model, was used to encode both generated and gold-standard reference outputs  
into dense vector representations for cosine similarity computation within the RAGAS framework.  
This evaluation embedding model is separate from the retrieval embedding model: the FAISS  
index (Section 3.3.2) was built with text-embedding-3-large, whereas text-embedding-ada-002  
was used only for computing the Semantic Similarity metric. Using a different model for scoring  
avoids rewarding outputs simply for sharing the retriever's embedding space.
All evaluation results are systematically stored as structured CSV files in two formats: per-
sample results containing individual clause-level metric scores for each model configuration, and  
aggregated performance summaries containing mean scores across all test samples to facilitate  
cross-model comparison, reproduction, and downstream analysis.
4.3Evaluation Metrics
The  evaluation  pipeline  consistently  applied  six  metrics  across  all  experimental  
configurations, Baseline, Fine-Tuned, RAG, and Hybrid, ensuring full comparability across model  
families and experiment types. All six metrics were implemented using the RAGAS evaluation  
framework. The following describes each metric with its rationale and application to Arabic  
employment contract compliance review:
1.Exact Match:
-Definition: A strict binary metric that checks if the model’s output matches the gold  
reference character by character.
-Application to Arabic contracts review: Particularly useful when the expected answers  
are short categorical verdicts such as:
a."  النقطةالقانونيةصحيحة "
b."    النقطةالقانونيةمخالفةللمادة 93 "
-Limitation: Overly rigid. It penalizes outputs that are semantically correct but worded  
differently (e.g.,  " النقطةصحيحة  "vs. "  النقطةالقانونيةصحيحة  ,)"both 
conveying the same meaning but scoring as incorrect.
-Interpretation:
a.Higher values → strong alignment with the gold labels, especially for fine-
tuned models trained on these exact phrases.
b.Lower values → does not necessarily indicate an incorrect output; the model  
may be using different but legally valid wording.
28

2.BLEU Score:
-Definition: Measures n-gram overlap between the model output and the gold-standard  
reference.
-Purpose: Captures partial correctness by rewarding outputs that share overlapping word  
sequences even if the entire output is not identical.
-Application to Arabic contracts review: Useful for the Saudi Labor Law compliance  
review  where  legal  phrases  are  often  rigid  and  precise  wording  carries  legal 
significance.
-Limitation: Fails to capture meaning when synonyms or paraphrasing are used; two  
sentences with identical meaning but different words get low scores.
-Interpretation:
a.Higher values → model outputs closely mirror the surface form of legal  
phrasing in the gold standard.
b.Lower values → model either paraphrased excessively or diverged from  
canonical legal language.
3.Semantic Similarity:
-Definition: A metric that measures whether two sentences express the same meaning  
regardless of wording differences. It is computed using OpenAI's text-embedding-ada-
002 model to measure the cosine similarity between vector representations of generated  
and reference outputs .
-Purpose:  Checks  whether  outputs  are  semantically  aligned  with  gold-standard  
references even when phrased differently.
-Application  to  Arabic  contracts  review:  Essential  for  Arabic  contracts,  where  
equivalent legal judgments can be expressed using different vocabulary or syntactic  
structures.
-Example: "صحيح "vs. "  متوافقمعالنظام " → different wording, same meaning.
-Limitation: Performance depends on the quality of the embedding model; embeddings  
trained  on  general  text  may  underperform  on  domain-specific  Arabic  legal  
terminology.
-Interpretation:
a.Higher values → strong semantic alignment, ideal for fine-tuned models and  
RAG-generated explanations.
b.Lower values → model  diverged semantically, producing misleading or  
contextually irrelevant content.
29

4.Factual Correctness:
-Definition: An LLM-based evaluation where the evaluator (GPT-4o-mini) assesses  
whether legal claims in the output are factually valid.
-Purpose: Ensures that references to Saudi Labor Law articles are not hallucinated and  
correspond to actual statutory provisions .
-Application to Arabic contracts review: Especially important in RAG and hybrid  
setups, where retrieval is expected to ground verdicts in authoritative legal text .
-Limitations:
a.Relies on the evaluator LLM's legal knowledge, which may be imperfect .
b.May miss subtle legal errors requiring deep domain expertise .
-Interpretation:
a.Higher values → the model not only predicts the correct compliance verdict  
but  also  supports  it  with  accurate  legal  reasoning  and  correct  article  
references.
b.Lower  values  →  indicates  hallucinations,  fabricated  article  citations,  or  
misinterpretation of retrieved content.
5.Answer Accuracy:
-Definition: An LLM-judged metric (RAGAS AnswerAccuracy, with GPT-4o-mini as  
judge) that measures agreement between the model's output and the gold-standard  
reference. Two independent judge prompts each rate the output 0 (no match), 2 (partial  
match) or 4 (full match), and the two normalized ratings are averaged, giving a per-
clause score of 0, 0.25, 0.5, 0.75 or 1 .
-Purpose: Core classification metric, the primary task is determining whether a clause is  
legally acceptable or violates the Saudi Labor Law.
-Example:
a.Gold: "  مخالفةللمادة 77 "
b.Model: "  النقطةالقانونيةصحيحة  → "scored 0 (verdict contradicts  
the reference).
-Limitations:
a.Doesn't capture explanation quality.
30

b.Assigns partial credit, so a score below 1 may reflect a correct verdict with an  
incomplete justification; it is therefore not a pure classification accuracy, and  
depends on the judgement of the evaluator LLM .
-Interpretation:
a.Higher values → reliable compliance classification, the model consistently  
agrees with human-labeled ground truth.
b.Lower  values  →  high-risk  in  deployment  contexts,  as  frequent  
misclassification  of  non-compliant  clauses  as  compliant  could  result  in  
undetected labor law violations.
6.Answer Relevancy:
-Definition: Measures whether the model output is focused, concise and relevant to the  
input contract clause.
-Purpose: Detects verbose, generic, or off-topic outputs that do not directly address the  
clause under review .
-Application to Arabic contracts review: Critical for RAG configurations, ensuring the  
model does not drift into unrelated retrieved articles or generate content outside the  
contract context.
-Limitations:  May penalize thorough but verbose explanations that are technically  
correct, as length is treated as a potential indicator of irrelevance .
-Interpretation:
a.Higher values → concise, on-topic answers grounded in the contract clause  
and retrieved Saudi Labor Law provisions.
b.Lower values→ indicates “noise” in model outputs such as generic legal filler,  
irrelevant details, or misuse of retrieved context.
Using all six metrics together provides a comprehensive view of model performance across  
complementary dimensions. A model may achieve high semantic similarity but low factual  
correctness; producing outputs that are linguistically plausible but cite incorrect or hallucinated  
legal articles. Conversely, a model may achieve high answer accuracy but low answer relevancy,  
indicating a correct compliance verdict accompanied by an unfocused or off-topic explanation.  
This multi-metric framework ensures that no single dimension of performance is evaluated in  
isolation, providing a complete and balanced assessment of each model configuration’s strengths  
and limitations.
31

5.RESULTS ANALYSIS AND DISCUSSION
This section presents the results of experiments conducted to evaluate the performance of  
the proposed system for automated Arabic employment contract compliance review under the  
Saudi Labor Law. We evaluated eighteen model configurations across six metrics to assess the  
individual and combined effects of fine-tuning and RAG on compliance detection performance.  
The configurations comprised nine models: seven baseline models (GPT-3.5-turbo, GPT-4.1-mini,  
GPT-4.1, GPT-4o, GPT-5-mini, GPT-5-nano, and o4-mini) and two fine-tuned variants (ft-GPT-
4.1-mini and ft-GPT-4.1). Each model was evaluated both with and without RAG augmentation,  
yielding eighteen total configurations.
Evaluation Methodology.  All configurations were evaluated on a reserved test set comprising 227  
employment contract clauses drawn from the Saudi Labor Law. Each clause was individually  
reviewed against its corresponding Saudi Labor Law articles, with ground truth labels established  
through a multi-stage human-in-the-loop annotation pipeline: GPT-4.1 generated initial candidate  
labels, a domain expert practitioner reviewed all 250 candidate clauses, and a senior practitioner  
lawyer  conducted  a  comprehensive  re-review,  achieving  93.6%  raw  agreement  on  review  
disposition. The senior expert's final decisions constitute the definitive ground truth labels used for  
evaluation.
Evaluation Metric.  Model performance was assessed using six complementary metrics covering  
three evaluation dimensions. The first dimension captures surface-level text alignment through  
Exact Match, which checks whether the generated output is identical character by character, to the  
reference output (Subsection 4.3), and BLEU Score, which quantifies n-gram overlap between the  
two. The second dimension captures semantic closeness through Semantic Similarity, computed  
using OpenAI embeddings (text-embedding-ada-002) to measure the cosine similarity between  
vector representations of generated and reference outputs. The third dimension captures legal and  
factual fidelity through three LLM-based metrics, Factual Correctness, Answer Accuracy, and  
Answer Relevancy, all evaluated using GPT-4o-mini as a single unified evaluator to ensure fair  
and consistent comparisons across all configurations. Together, these six metrics ensure that  
models are not rewarded for reproducing surface phrasing at the expense of legal accuracy.
To contextualize AI performance against real-world legal practice, each model configuration was  
compared with human legal practitioners along the seven dimensions defined in Section 4.1:  
compliance  accuracy,  style  clarity,  hallucination  risk,  time  per  contract,  cost  per  contract,  
consistency and scalability. Compliance accuracy is reported quantitatively in Tables 2 and 3. The  
remaining dimensions are summarized in Table 4, and style is discussed further in Table 5.
5.1Experimental Setup
The system was implemented in Python using the OpenAI API for model inference and the  
LangGraph framework for pipeline orchestration. The contract review pipeline is structured as a  
directed  state  graph  comprising  five  sequential  processing  nodes:  contract  loading,  clause  
segmentation, compliance analysis, loop control, and summary generation.
32

The system accepts employment contracts in PDF, DOCX, and plain text formats, using  
pdfplumber for PDF text extraction, python-docx for DOCX processing, and UTF-8 encoding for  
Arabic plain text files. Contract segmentation is performed by GPT-4o at the legal clause level  
rather than fixed token boundaries, ensuring each segment corresponds to a complete and coherent  
legal provision. All model inference calls were configured with temperature=0,  except o4-mini  
and the GPT-5 models, which do not accept a temperature parameter and were run at default  
settings (GPT-5 with minimal reasoning effort).
5.2Experimental Approaches and Model Selection
The four approaches described in Section 3.3.2 were evaluated as follows. Approach A tested  
seven general-purpose models (GPT-3.5-turbo, GPT-4.1-mini, GPT-4.1, GPT-4o, GPT-5-mini,  
GPT-5-nano, and o4-mini) under zero-shot prompting, spanning three model generations and  
several capacity tiers. Approach B fine-tuned GPT-4.1-mini and GPT-4.1, which were selected  
because they were fine-tunable at the time of experimentation, cover the size range of the GPT-4.1  
family, and allow direct comparison with their baseline counterparts. Approach C combined the  
same seven models with the RAG system. Approach D combined the two fine-tuned models with  
RAG and self-critique validation, enabling a four-way comparison for each base model (baseline,  
fine-tuned, RAG, and Hybrid). Hybrid configurations were not built for the other five models  
because they were not fine-tuned. Because the Hybrid also adds self-critique and MMR retrieval,  
its gains over Approach C are not attributable to fine-tuning alone .
5.3Overall Performance Analysis
We adopt the following naming convention throughout this analysis: the "ft-" prefix  
indicates fine-tuned models (e.g., ft-GPT-4.1), Table 2 presents mean evaluation metric scores for  
configurations with RAG augmentation, and Table 3 presents mean evaluation metric scores for  
configurations without RAG augmentation. Thus, "ft-GPT-4.1" in Table 2 refers to the fine-tuned  
GPT-4.1 model with RAG, while "ft-GPT-4.1" in Table 3 refers to the same model without RAG.  
Tables 2 and 3 present the mean evaluation metric scores for all eighteen model configurations  
with and without RAG augmentation respectively, computed across the 227 AraEmpCont gold-
standard test clauses.
Results demonstrate that using fine-tuned models with RAG augmentation achieved the  
highest semantic similarity, factual correctness and answer accuracy of all configurations as shown  
in Table 2. The ft-GPT-4.1 reached 98.4% semantic similarity and 78.7% factual correctness,  
while  ft-GPT-4.1-mini  reached the  highest  answer accuracy (72.58%). In contrast, Table  3  
demonstrates  the  performance  of  the  models  without  using  RAG.  The  ft-GPT-4.1  model  
outperformed its base model on semantic similarity, factual correctness and answer accuracy. On  
the other hand, ft-GPT-4.1-mini model scored below its base model on these metrics. This  
indicates that fine-tuning on the AraEmpCont dataset is most effective when combined with  
retrieved statutory text, and that the smaller model in particular depends on retrieval to apply the  
patterns learned during fine-tuning. The synergistic combination of learned domain expertise and  
33

explicit legal grounding enables the Hybrid model to produce more accurate, factually correct, and  
legally defensible compliance assessments than either approach alone.
Table 2: Mean evaluation metric scores for model configurations with RAG augmentation
Metrics EMBLEUSSFCAAAR
Models
ft-GPT-4.1-mini 0.49780.13210.98190.77780.72580.8157
ft-GPT-4.1 0.49780.13860.98400.78700.71040.8135
GPT-4.1-mini 0.48020.13720.98220.75600.70700.8151
GPT-4.1 0.24230.23230.97320.74870.66630.8139
GPT-3.5-turbo 0.02220.30260.95280.58540.60440.8169
GPT-4o 0.08810.33820.97320.72130.64320.8128
GPT-5-mini 0.48460.06650.97250.71550.67620.8067
GPT-5-nano 0.45810.05620.96690.65590.59690.7977
o4-mini 0.49340.01050.96030.63730.55390.8081
EM=Exact  Match,  SS=Semantic  Similarity,  FC=Factual  Correctness,  AA=Answer  Accuracy,  
AR=Answer Relevancy
Table 3: Mean evaluation metric scores for model configurations without RAG augmentation
Metrics EMBLEUSSFCAAAR
Models
ft-GPT-4.1-mini 0.28190.10390.94790.44620.39110.8272
ft-GPT-4.1 0.48890.11620.97710.69940.62560.8154
GPT-4.1-mini 0.42290.33000.95010.54910.51540.8179
GPT-4.1 0.48890.37240.96090.67290.60900.8173
GPT-3.5-turbo 00.19090.92190.37190.46810.8387
GPT-4o 0.45370.34610.95630.61590.55390.8138
GPT-5-mini 0.40970.08660.95990.64190.58590.8109
GPT-5-nano 0.29200.05200.93190.51610.43250.5780
o4-mini 0.25220.13110.94690.49480.48890.8158
EM=Exact  Match,  SS=Semantic  Similarity,  FC=Factual  Correctness,  AA=Answer  Accuracy,  
AR=Answer Relevancy
The analysis of Tables 2 and 3 demonstrates that RAG improves semantic similarity,  
factual correctness and answer accuracy for all nine models, although exact match, BLEU and  
answer relevancy decreased for several models. GPT-4.1 achieved 66.63% answer accuracy with  
RAG (Table 2) compared to 60.90% without RAG (Table 3), representing a 5.73 percentage point  
improvement (9.4% relative gain). GPT-3.5-turbo showed a more pronounced improvement, rising  
from 46.81% to 60.44% answer accuracy (+13.63 percentage points, +29.1% relative gain),  
confirming that explicit legal grounding particularly benefits models with weaker parametric  
knowledge. These results confirm that retrieval augmentation provides substantial value even for  
models not domain-specialized through fine-tuning.
34

The fine-tuned models demonstrated strong performance even without RAG augmentation.  
ft-GPT-4.1 achieved 62.56% answer accuracy without RAG (Table 3), outperforming most  
baseline models. However, performance increased to 71.04% when combined with RAG (Table 2),  
demonstrating that domain specialization and explicit retrieval grounding provide complementary  
benefits. Fine-tuning teaches the model to recognize legal patterns and compliance structures,  
while RAG provides the specific statutory text needed to ground those patterns in authoritative  
legal sources, yielding superior performance when both approaches are combined.
Effect of Fine-Tuning.  With RAG, the fine-tuned models outperformed all baseline models on  
factual correctness and answer accuracy. With RAG augmentation, ft-GPT-4.1 achieved 78.7%  
factual correctness compared to 75.60% for the best baseline model (GPT-4.1-mini), a 3.10  
percentage point advantage (4.1% relative). Without RAG, the gap narrowed to 2.65 percentage  
points: ft-GPT-4.1 reached 69.94% factual correctness while baseline GPT-4.1 achieved 67.29%  
and GPT-4.1-mini achieved 54.91%. For answer accuracy, ft-GPT-4.1 with RAG achieved 71.04%  
compared to 66.63% for baseline GPT-4.1 with RAG, representing a 4.41 percentage point  
improvement (6.6% relative gain).
Fine-tuned models maintained semantic similarity above 0.947 across all experimental  
conditions, while baseline models ranged from 0.922 to 0.982, confirming that fine-tuning did not  
reduce semantic coherence. Fine-tuned models demonstrated three key strengths: first, domain-
specific training reduced hallucinations and strengthened factual correctness; second, ft-GPT-4.1  
exhibited strong semantic reliability, maintaining alignment with intended compliance judgments  
across varied response wording; third, these models showed enhanced robustness in detecting  
direct legal violations, such as incorrect termination compensation calculations under Article 77 (
 المادة٧٧ ,)consistently identifying both the violation and the governing statutory provision.
RAG's  Differential  Impact.  RAG  substantially  improved  performance  across  all  model  
configurations, with smaller models and those lacking domain expertise demonstrating the greatest  
gains. The most dramatic improvement occurred with ft-GPT-4.1-mini, which increased from  
44.62% to 77.78% factual correctness (+74.3% relative improvement) and from 39.11% to 72.58%  
answer accuracy (+85.6% relative improvement) when combined with RAG. This substantial gain  
enabled the smaller model to match ft-GPT-4.1: 0.92 points lower on factual correctness and 1.54  
points higher on answer accuracy.
Baseline models demonstrated consistent but more modest improvements with RAG  
augmentation: GPT-4.1-mini showed +37.7% relative improvement in factual correctness (54.91%  
to 75.60%), GPT-3.5-turbo showed +57.4% (37.19% to 58.54%), and o4-mini showed +28.7%  
(49.48% to 63.73%). RAG augmentation proved especially effective for nuanced legal violations,  
including termination compensation calculations, wage deduction caps, and staged sick-leave  
provisions, where models consistently cited correct statutory articles and tied compliance verdicts  
to specific operative conditions. This capability manifested in higher factual correctness scores and  
stable answer relevancy (ranging approximately 80–82%) across all RAG configurations.
Synergistic Mechanisms (Hybrid Approach). The combination of fine-tuning and RAG  
addresses complementary aspects of legal reasoning, producing performance gains in factual  
35

correctness  and  answer  accuracy  that  surpassed  both  the  fine-tuned-only  and  RAG-only  
configurations of the same base model. Fine-tuning provides domain expertise including: legal  
reasoning patterns aligned with how legal experts assess contract compliance; compliance decision  
boundaries corresponding to specific regulatory thresholds (e.g., "      يخضعالطرفالثانيلفرتةتجربةبحد  
 أقىص٠٨١ 0ايوم ;)"and response structures specific to Saudi Labor Law that mirror professional legal  
assessment format. RAG provides authoritative legal evidence through retrieved statutory text and  
enables explicit article citations that ground compliance verdicts in specific legal provisions.
This synergy is most clearly demonstrated by the performance trajectory of ft-GPT-4.1-
mini across configurations. Fine-tuning alone (Table 3) achieved only 44.62% factual correctness  
and 39.11% answer accuracy — insufficient for production deployment. Adding RAG to baseline  
GPT-4.1-mini (Table 2) raised factual correctness to 75.60% and answer accuracy to 70.70%,  
demonstrating RAG's substantial standalone contribution. Combining ft-GPT-4.1-mini with RAG  
yielded 77.78% factual correctness and 72.58% answer accuracy, representing absolute gains of  
+33.16 and +33.47 percentage points over fine-tuning alone, and within 0.92 percentage points of  
the larger ft-GPT-4.1 (78.7%) on factual correctness despite being the smaller model.
The larger model's improvement from RAG was less dramatic in relative terms: ft-GPT-4.1  
improved from 69.94% to 78.7% factual correctness with RAG (+12.5% relative improvement),  
compared to ft-GPT-4.1-mini's +74.3% relative gain. This reflects that ft-GPT-4.1's stronger  
baseline  already  incorporates  robust  domain  expertise  from  fine-tuning,  so  RAG  primarily  
provides evidential grounding and citation support rather than compensating for fundamental  
knowledge gaps. For the smaller model, RAG both compensates for limited parametric capacity  
and provides explicit legal grounding, yielding substantially larger relative gains. Across both  
Hybrid configurations, semantic similarity reached 0.9819–0.9840, comparable to the best RAG-
only configuration (GPT-4.1-mini, 0.9822), indicating that Hybrid’s gains in factual correctness  
and answer accuracy were achieved without any loss of semantic alignment with the reference  
answers. These results establish the Hybrid configuration as the state-of-practice approach for  
Arabic labor law clause compliance checking, with the FAISS retrieval index and fine-tuning  
serving as complementary rather than redundant components.
Metric Interpretation.  Traditional NLP metrics reveal counterintuitive patterns when applied to  
legal compliance tasks. Fine-tuned models with RAG exhibited lower BLEU scores (0.132–0.139)  
despite superior semantic similarity and factual correctness, while baseline models showed higher  
BLEU scores (GPT-4.1: 0.232, GPT-4o: 0.338). This inverse relationship reflects fine-tuned  
models' appropriate prioritization of semantic correctness and explicit legal citations over surface-
level text matching. This finding confirms that BLEU score is an inappropriate metric for  
evaluating Arabic legal compliance systems and should not be used as a primary performance  
indicator in this domain.
Answer relevancy showed minimal variation across most configurations (range: 0.798–
0.839, SD: 0.009), with one notable exception: GPT-5-nano without RAG (57.80%), likely  
reflecting limited capacity for maintaining task focus without retrieval augmentation. Excluding  
this outlier, the consistency of answer relevancy indicates that neither fine-tuning nor RAG  
36

significantly affects task focus or output conciseness for adequately capable models. In contrast,  
factual correctness (SD: 0.119) and answer accuracy (SD: 0.093) varied substantially across the  
same 17 configurations, approximately 14× and 11× the variation in answer relevancy, confirming  
these as the most discriminative indicators of system capability for Arabic legal compliance  
detection.  Standard  deviations  are  sample  standard  deviations  computed  over  the  17  
configurations, excluding GPT-5-nano without RAG.
Deployment Implications. The results indicate that fine-tuning is most valuable when  
combined with retrieval. Using fine-tuning without RAG improved GPT-4.1 only slightly and  
reduced  the  performance  of  GPT-4.1-mini,  whereas  with  RAG  both  fine-tuned  models  
outperformed their base models. ft-GPT-4.1-mini with RAG (77.78% factual correctness, 72.58%  
answer accuracy) performed nearly equivalently to the larger ft-GPT-4.1 (within 1–2 percentage  
points), demonstrating that smaller, more cost-effective models can achieve production-grade  
performance when equipped with both domain expertise and retrieval augmentation.
However, the 71–73% answer accuracy achieved by the best-performing configurations  
indicates  that  fully  autonomous  deployment  remains  premature.  The  27–29%  error  rate  
necessitates a human-in-the-loop deployment model in which the system serves as a decision  
support tool rather than an autonomous adjudicator. In practical implementation, the system should  
flag potentially non-compliant clauses with specific article citations, enabling legal professionals  
to efficiently validate flagged provisions by consulting the authoritative sources directly. This  
hybrid human-AI workflow leverages the speed and coverage of the automated system while  
maintaining the legal expertise and judgment necessary for high-stakes compliance decisions.
5.4Comparative Performance of AI Models and Human Legal Experts
A structured comparison across compliance accuracy, hallucination risk, time per contract,  
cost per contract, consistency and scalability (Table 4) reveals a clear performance hierarchy  
among the evaluated configurations relative to human legal expertise.
Human lawyers remain the gold standard for legal alignment, estimated by the surveyed  
practitioners at ≥95%, with strong contextual judgment, nuanced reasoning, and low hallucination  
risk. Based on a structured survey conducted with three senior labor law practitioners, a junior  
lawyer specializing in labor law requires 1–3 hours to review an employment contract at a cost of  
300–500 Saudi Riyals (~$80–$133) per hour, while a senior lawyer requires 30 minutes to 2 hours  
at a cost of 1,000–2,000 Saudi Riyals (~$266–$533) per hour.
As shown in Table 4, expert lawyers set the stylistic benchmark with balanced and  
persuasive outputs. GPT-4.1 and GPT-4o were closest to human legal writing, while GPT-3.5-
turbo and GPT-4.1-mini produced minimal and robotic responses lacking legal nuance. Fine-tuned  
models were concise and domain-precise, whereas RAG configurations tended toward verbosity.  
Regarding hallucination risk, expert lawyers demonstrated very low risk due to professional  
judgment, while RAG and Hybrid configurations also achieved very low hallucination risk through  
explicit article citations grounding each verdict in authoritative statutory text.
37

Table 4: Performance comparison between AI model configurations and human expert
FactorExpert 
LawyerGPT-
3.5 
TurboGPT-
4.1-miniGPT-4.1GPT-4oGPT-5-
miniFine-
tuned 
ModelsRAG  / 
Hybrid
Style ClarityBalanced, 
persuasiveMinimal
, bluntRobotic, 
formulai
cBalanced, 
professiona
lNatural, 
polishedVerbose, 
over-
explainsMinimal 
but 
preciseVerbose, 
academic
Hallucinatio
n RiskVery lowHighMedium-
HighMedium-
LowLowMediumLowVery low 
(citations
)
Avg.  Time 
per Contract0.5  –  2 
hours~20 sec~20 sec~27 sec~27 sec~35 sec~27–35 
sec~40–45 
sec
Cost  per 
Contract~$133–
$1,066$0.008–
0.01$0.009–
0.012$0.10–0.15$0.09–
0.17$0.08–
0.09$0.12–
0.17 
(training 
amortized
)$0.12–
0.22 
(retrieval 
cost)
ConsistencyHigh  but 
human-
dependentLowLow-
MediumMediumMedium
-HighMediumHighVery 
High
ScalabilityLow 
(manual 
effort)Very 
highVery 
highHighHighHighMedium 
(needs 
updating)Medium-
High
Strengths
Judgment, 
nuance, 
liabilitySpeed, 
cheapCheap, 
small 
footprintReliable, 
conciseSmooth 
balance 
of  style 
& 
accuracyThorough
, context-
richDomain-
specialist 
accuracyMost 
fact-
grounded
WeaknessesExpensive
,  time-
limitedShallow, 
error-
proneRobotic, 
less 
nuancedStill misses 
subtletiesCostlier 
than 
miniOverlong, 
messyNot 
flexible 
outside 
domainVerbose, 
slower
For processing time, the expert lawyer spends 0.5–2 hours per contract at $266–$533 per  
hour (approximately $133–$1,066 per contract), whereas baseline models completed reviews in  
20–35 seconds at a cost below $0.20. RAG and Hybrid configurations required 40–45 seconds due  
to retrieval overhead, but remained at least 40× faster than the fastest human reviewer (45 s vs. 30  
min).
In  terms  of  consistency,  expert  lawyers  demonstrated  high  but  human-dependent  
performance, as review quality can vary depending on who is reviewing the contract and workload  
at the time. Baseline models showed low-to-medium consistency due to high error rates, while  
fine-tuned and RAG/Hybrid configurations achieved the highest consistency among all evaluated  
systems due to deterministic, temperature-zero inference.
In terms of scalability, automated models can process far more contracts simultaneously  
than a human reviewer. Baseline models support the highest throughput with no additional setup,  
38

while fine-tuned and RAG configurations maintain high throughput via API deployment but  
require periodic model updates and FAISS index maintenance respectively to remain current with  
regulatory changes.
Expert lawyers offer irreplaceable judgment and legal accountability but are expensive and  
time-limited. Baseline models are fast and cheap but shallow and error-prone, while GPT-4.1 and  
GPT-4o offer a reliable balance of accuracy and cost. Fine-tuned models achieve domain-specialist  
precision but lack flexibility outside the training domain, while RAG and Hybrid configurations  
are the most fact-grounded. The Hybrid configuration, combining fine-tuned legal reasoning with  
RAG retrieval and self-critique validation, represents the optimal balance of these properties,  
delivering  domain  specialization,  fact-grounded  retrieval,  and  quality  assurance  in  a  single  
cohesive pipeline at $0.12–$0.22 per contract and 40–45 seconds per review.
5.5Output Style and Verbosity
Beyond quantitative performance metrics, the evaluated models exhibited distinct stylistic  
profiles with practical implications for legal document usability. Table 5 summarizes the style and  
verbosity characteristics of each configuration.
Table 5: Output style and verbosity profiles across model configurations
Models Style Profile Verbosity Level
Human Expert Persuasive, contextualized, practical Balanced
GPT-3.5 Minimal, blunt (“ صحيحة/مخالفة”)Minimal
GPT-4.1-mini Robotic, formal, lacks nuance Minimal-Medium
GPT-4.1 Structured, professional, closer to legal reasoning Balanced
GPT-4o Polished, smoother language, still concise Balanced
GPT-5-mini Verbose, repetitive, sometimes circular Verbose
Fine-tuned Domain-specific, technical precision Minimal (to the point)
RAG Cautious, academic, citation-heavy Verbose
Expert  lawyers  produced  balanced,  persuasive,  and  contextually  grounded  outputs  
reflecting their expertise in Saudi labor law and regulatory practice. GPT-3.5-turbo generated  
minimal, blunt responses often reduced to single-word verdicts such as " صحيحة "or "مخالفة," 
while GPT-4.1-mini produced robotic and formulaic outputs lacking legal nuance, both occupying  
the minimal end of the verbosity spectrum.
GPT-4.1  and  GPT-4o  occupied  the  balanced  middle  ground,  generating  structured,  
professional, and polished outputs closest in style to human legal writing, making them the most  
readable among the baseline configurations. GPT-5-mini produced verbose and at times repetitive  
responses that, though thorough, slowed comprehension without proportional accuracy gains.  
Fine-tuned models generated minimal but domain-precise outputs, prioritizing technical accuracy  
and  legal  specificity  over  stylistic  elaboration,  appropriate  for  automated  compliance  
classification.  RAG  and  Hybrid  configurations  produced  cautious,  citation-heavy,  and  
academically toned responses that were more verbose but maximally fact-grounded, with each  
verdict explicitly linked to a specific Saudi Labor Law article.
39

In summary, the style spectrum ranges from the minimal precision of GPT-3.5-turbo and  
fine-tuned models, through the balanced readability of GPT-4.1 and GPT-4o, to the verbose  
thoroughness  of  GPT-5-mini  and  RAG  configurations.  Human  expert  output  represents  the  
practical benchmark that combines conciseness, persuasiveness, and legal authority. Among the  
automated approaches, the Hybrid configuration comes closest in legal authority, being the most  
fact-grounded owing to its explicit article citations, although its outputs remain more verbose than  
those of human experts.
5.6Summary
Overall, the choice of configuration depends on deployment priorities. Where speed and  
cost  dominate, GPT-3.5-turbo and GPT-4.1-mini  are  the  cheapest  options, but  their answer  
accuracy of 46–52% carries substantial compliance risk. GPT-4.1 and GPT-4o offer a practical  
balance (55–67% answer accuracy) with a professional output style. Where statutory accuracy is  
critical,  the  Hybrid  configurations  are  the  most  appropriate  choice  (up  to  72.58%  answer  
accuracy), at the cost of additional retrieval latency and index maintenance. In all cases, the system  
should support, not replace, human legal review.
6.CONCLUSION AND FUTURE WORK
Despite advances in legal AI for English-language legal systems and in Arabic NLP, no  
prior work had addressed the automated verification of Arabic employment contracts against the  
Saudi Labor Law. Existing contract datasets and models are limited to English (Hendrycks et al.,  
2021;  Koreeda  and  Manning,  2021;  Aggarwal  et  al.,  2021;  Tewari,  2024)  or  to  Arabic  
comprehension tasks (Al-Qurishi et al., 2022). This research addressed this gap by introducing  
AraEmpCont  and  evaluating  fine-tuning,  RAG,  and  Hybrid  approaches  for  clause-level  
compliance review .
This study developed a structured workflow that begins by processing contract clauses,  
combining  domain  specific  fine-tuning  with  RAG  based  on  FAISS  index  to  ensure  legal  
grounding,  legislative  traceability,  and  compliance  accuracy.  The  system  processes  Arabic  
employment contracts using structured, five-stage workflow implemented through the LangGraph  
framework,  detailed  in  Section  5.1,  which  including  contract  loading,  clause  segmentation,  
compliance analysis, processing loop control, and summary generation, while supporting inputs  
PDF, docx, or plain text format.
AraEmpCont comprises 627 clauses for fine-tuning and 227 expert-validated test clauses,  
each labeled as compliant or non-compliant with reference to the relevant Saudi Labor Law article.  
Eighteen configurations across four approaches (Baseline, Fine-tuned, RAG, and Hybrid) were  
evaluated with six RAGAS-based metrics, using GPT-4o-mini as a single evaluator.
The experimental results yielded four principal findings. The first indicates that the use of  
baseline GPT models without adaptation performed poorly on the Saudi Labor Law compliance  
tasks, with factual correctness ranging from 37–67% and answer accuracy ranging from 43–61% . 
40

This  confirmed  that  general-purpose  LLMs  are  insufficient  for  jurisdiction-specific  legal  
compliance in Arab world without domain adaptation.
Second, fine-tuning alone gave mixed results as ft-GPT-4.1 achieved 69.94% factual  
correctness compared to 67.29% for the baseline GPT-4.1, whereas ft-GPT-4.1-mini scored below  
its  base  model  (44.62%  vs.  54.91%),  indicating  that  fine-tuning  without  explicit  statutory  
grounding is insufficient.
Third,  using  the  retrieval  mechanism  RAG  demonstrated  that  retrieval  substantially  
compensates for the absence of fine-tuning, with RAG+GPT-4.1-mini achieving 75.60% factual  
correctness and 70.70% answer accuracy. These experiments confirmed that access to authoritative  
statutory text at inference time is a critical driver of legal accuracy.
Fourth, and most significantly, Hybrid configurations combining fine-tuning and RAG  
consistently achieved the highest factual correctness and answer accuracy: ft-GPT-4.1 with RAG  
reached 78.7% factual correctness and 71.0% answer accuracy, while ft-GPT-4.1-mini with RAG  
achieved 77.78% factual correctness and 72.58% answer accuracy, 0.92 percentage points below  
the larger model in factual correctness but 1.54 points higher in answer accuracy, demonstrating  
that smaller, cost-effective models can match the performance of larger models when augmented  
with effective retrieval and domain specialization.
An important ancillary finding was the inverse relationship between BLEU scores and legal  
accuracy:  Hybrid  and  fine-tuned  models  achieved  modest  BLEU  scores  (≈0.13–0.14)  yet  
outperformed all other configurations on factual correctness and answer accuracy, confirming that  
surface-level lexical overlap is an unreliable evaluation signal for Arabic legal compliance tasks  
where correct but succinctly formulated verdicts differ lexically from reference text.
Compared to human legal experts, who achieve 95%+ accuracy but require 0.5–2 hours and  
$266–$533 per hour, the Hybrid configuration delivers 71–73% answer accuracy and 77–79%  
factual correctness (Table 2) in 40–45 seconds at $0.12–$0.22 per contract, reducing cost by over  
99% and processing time by over 97%.
6.1Limitations and Future Work
Even with the contributions of this research, several limitations constrain the scope of this  
research which can shape future research directions .  The proposed system achieves a factual  
correctness of 77–79% and an answer accuracy of 71–73%, which implies that approximately one  
in four compliance-related decisions remains incorrect. This error rate prevents fully autonomous  
deployment and makes the system suitable as a decision-support tool within a HITL workflow,  
where the legal lawyers need to verify the legal clauses and articles cited by the AI before making  
any binding decision.
Furthermore, the proposed system only supports contracts written in Arabic, whereas many  
employment contracts in Saudi Arabia are bilingual (in both Arabic and English). Therefore,  
extending the scope of the system to include the analysis of bilingual contracts, in compliance of  
the Saudi Labor Law, is an essential practical requirement for effective real-world implementation.
Addressing these limitations will be essential to advancing Arabic legal AI technologies,  
transitioning them from preliminary research models to reliable, scalable, and deployable tool,  
41

thereby tangibly enhancing access to legal services for the millions of employees and employers  
subject to the Saudi Labor Law system.
In conclusion, this research demonstrates both the potential and the limitations of AI  
systems in reviewing Arabic employment contract under the Saudi Labor Law. The significant  
performance improvements achieved through fine-tuning and the implementations of RAG system  
highlight the technical feasibility and practical value of AI assistance. The proposed system serves  
as a valuable decision-support tool capable of substantially enhancing the productivity of legal  
professionals while preserving the essential human expertise required for critical legal decisions.  
As discussed previously, future research should focus on bridging the remaining performance gap  
by refining retrieval mechanisms, strengthening reasoning capabilities, supporting multilingual,  
and conducting systematic error analysis to address specific failure modes. Such efforts will  
contribute to the evolution of AI-powered legal compliance systems and transforming them from  
mere assistive tools into reliable and trustworthy solutions.
DATA AVAILABILITY STATEMENT
The AraEmpCont dataset generated for this study is publicly available on Hugging Face at  
https://doi.org/10.57967/hf/12324  (Al-Harigy, 2026). The code used in this study is available from  
the corresponding author on reasonable request.
ETHICS STATEMENT
Ethical approval was not required for this study because it did not involve human participants,  
patients, or personal data. The AraEmpCont clauses were generated from the publicly available  
Saudi Labor Law, and the legal experts who validated the test set and the practitioners who  
provided time and cost estimates did so voluntarily as research collaborators, without any personal  
data being collected.
AUTHOR CONTRIBUTIONS
LA-H: Conceptualization, Methodology, Supervision, Writing – original draft, Writing – review  
and editing, Software, Data curation, Formal analysis, Validation. HAl-N: Writing – review and  
editing, Conceptualization, Formal Analysis. All authors contributed to the article and approved  
the submitted version.
FUNDING
The author(s) declare that no financial support was received for the research and/or publication of  
this article.
42

CONFLICT OF INTEREST
The authors declare that the research was conducted in the absence of any commercial or financial  
relationships that could be construed as a potential conflict of interest.
GENERATIVE AI STATEMENT
The authors declare that generative AI was used in this research. GPT-4.1 (OpenAI) was used to  
generate the AraEmpCont clauses; the evaluated OpenAI models (GPT-3.5-turbo, GPT-4o, GPT-
4.1,  GPT-4.1-mini,  o4-mini,  GPT-5-mini,  and  GPT-5-nano)  produced  the  outputs  under  
evaluation;  GPT-4o  (OpenAI)  segmented  contracts  into  clauses  and  generated  compliance  
summaries within the proposed system; and GPT-4o-mini (OpenAI) served as the evaluator for the  
LLM-based metrics, as described in Section 4.2. Claude (Anthropic) was used for proofreading  
and language editing. The authors reviewed all AI-assisted outputs and take full responsibility for  
the content of this article.
REFERENCES
Aggarwal, V., Garimella, A., Srinivasan, B. V., Anandhavelu, N., and Jain, R. (2021). 
"ClauseRec: a clause recommendation framework for AI-aided contract authoring," in 
Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing  
(Online and Punta Cana: Association for Computational Linguistics), 8770–8776. doi: 
10.18653/v1/2021.emnlp-main.691
Al-Harigy, L. (2026). AraEmpCont: An Arabic Employment Contract Compliance Dataset under  
the Saudi Labor Law [Dataset]. Hugging Face. doi: 10.57967/hf/12324
Al-Khalifa, S., Durrani, N., Al-Khalifa, H., and Alam, F. (2025). The landscape of Arabic large 
language models (ALLMs): a new era for Arabic language technology. arXiv [Preprint]. doi: 
10.48550/arXiv.2502.01340
Al-Qurishi, M., Alqaseemi, S., and Souissi, R. (2022). "AraLegal-BERT: a pretrained language 
model for Arabic legal text," in Proceedings of the Natural Legal Language Processing 
Workshop 2022 (Abu Dhabi: Association for Computational Linguistics), 338–344. doi: 
10.18653/v1/2022.nllp-1.31
Alzubaidi, A., Alsuwaidi, S., Boussaha, B. E. A., AlQadi, L., Alkaabi, O., Alyafeai, M., et al. 
(2025). Evaluating Arabic large language models: a survey of benchmarks, methods, and 
gaps. arXiv [Preprint]. doi: 10.48550/arXiv.2510.13430
Davenport, M. J. (2025). Enhancing legal document analysis with large language models: a 
structured approach to accuracy, context preservation, and risk mitigation. Open J. Mod. 
Linguist. 15. doi: 10.4236/ojml.2025.152016
Es, S., James, J., Espinosa Anke, L., and Schockaert, S. (2024). "RAGAS: automated evaluation 
of retrieval augmented generation," in Proceedings of the 18th Conference of the European 
Chapter of the Association for Computational Linguistics: System Demonstrations  (St. 
43

Julian's: Association for Computational Linguistics), 150–158. doi: 10.18653/v1/2024.eacl-
demo.16
Genesis, J., and Keane, F. (2025). Integrating knowledge retrieval with generation: a 
comprehensive survey of RAG models in NLP. Preprints [Preprint]. doi: 
10.20944/preprints202504.0351.v1
Giampieri, P. (2025). AI-powered contracts: a critical analysis. Int. J. Semiot. Law 38, 403–420. 
doi: 10.1007/s11196-024-10137-z
Hendrycks, D., Burns, C., Chen, A., and Ball, S. (2021). "CUAD: an expert-annotated NLP 
dataset for legal contract review," in Proceedings of the Neural Information Processing 
Systems Track on Datasets and Benchmarks . doi: 10.48550/arXiv.2103.06268
Hijazi, F., AlHarbi, S., AlHussein, A., Abu Shairah, H., AlZahrani, R., AlShamlan, H., et al. 
(2024). "ArabLegalEval: a multitask benchmark for assessing Arabic legal knowledge in large  
language models," in Proceedings of the Second Arabic Natural Language Processing 
Conference (Bangkok: Association for Computational Linguistics), 225–249. doi: 
10.18653/v1/2024.arabicnlp-1.20
Johnson, J., Douze, M., and Jégou, H. (2021). Billion-scale similarity search with GPUs. IEEE 
Trans. Big Data 7, 535–547. doi: 10.1109/TBDATA.2019.2921572
Joshi, S., Balaji, S., Thomas, J., Garimella, A., and Varma, V. (2022). "Investigating strategies 
for clause recommendation," in Legal Knowledge and Information Systems (JURIX 2022) , 
Frontiers in Artificial Intelligence and Applications, Vol. 362 (Amsterdam: IOS Press), 73–
82. doi: 10.48550/arXiv.2301.10716
Katz, D. M., Hartung, D., Gerlach, L., Jana, A., and Bommarito, M. J. (2023). Natural language 
processing in the legal domain. arXiv [Preprint]. doi: 10.48550/arXiv.2302.12039
Koreeda, Y., and Manning, C. D. (2021). "ContractNLI: a dataset for document-level natural 
language inference for contracts," in Findings of the Association for Computational 
Linguistics: EMNLP 2021  (Punta Cana: Association for Computational Linguistics), 1907–
1919. doi: 10.18653/v1/2021.findings-emnlp.164
Kumar, S., Datta, S., Singh, V., Datta, D., Singh, S. K., and Sharma, R. (2024). Applications, 
challenges, and future directions of human-in-the-loop learning. IEEE Access 12. doi: 
10.1109/ACCESS.2024.3401547
Martin, L., Whitehouse, N., Yiu, S., Catterson, L., and Perera, R. (2024). Better call GPT, 
comparing large language models against lawyers. arXiv [Preprint]. doi: 
10.48550/arXiv.2401.16212
Maslej, N., Fattorini, L., Perrault, R., Gil, Y., Parli, V., Kariuki, N., et al. (2025). Artificial 
Intelligence Index Report 2025 . Stanford, CA: Stanford Institute for Human-Centered 
Artificial Intelligence. doi: 10.48550/arXiv.2504.07139
44

Ministry of Human Resources and Social Development (2025). Labor Law, issued by Royal 
Decree No. M/51 dated 23/8/1426H, as amended . Available at: 
https://www.hrsd.gov.sa/sites/default/files/2025-11/labor-law.pdf
Pipitone, N., and Houir Alami, G. (2024). LegalBench-RAG: a benchmark for retrieval-
augmented generation in the legal domain. arXiv [Preprint]. doi: 10.48550/arXiv.2408.10343
Quteishat, E. M. A., Qtaishat, A., and Quteishat, A. M. A. (2024). Exploring the role of AI in 
modern legal practice: opportunities, challenges, and ethical implications. J. Electr. Syst. 20, 
3040–3050. doi: 10.52783/jes.3320
Raptopoulos, P., Filandrianos, G., Lymperaiou, M., and Stamou, G. (2025). "PAKTON: a multi-
agent framework for question answering in long legal agreements," in Proceedings of the 
2025 Conference on Empirical Methods in Natural Language Processing  (Suzhou: 
Association for Computational Linguistics), 7948–7984. doi: 10.18653/v1/2025.emnlp-
main.403
Shaligar, S., Arefnia, T., and Amiri, M. M. (2024). Applications of artificial intelligence in the 
production and use of digital documents and electronic evidence as proof in civil and criminal  
litigation. Leg. Stud. Digit. Age  3(2).
Siino, M., Falco, M., Croce, D., and Rosso, P. (2025). Exploring LLMs applications in law: a 
literature review on current legal NLP approaches. IEEE Access 13, 18253–18276. doi: 
10.1109/ACCESS.2025.3533217
Somwanshi, K., Alfatmi, K., Vibhandik, A., Karbhari, D., Jarsodiwala, G., Relan, R., et al. 
(2024). "Simplifying legal language: an AI-powered approach to enhance document 
accessibility," in Advances in AI for Biomedical Instrumentation, Electronics and Computing  
(Boca Raton, FL: CRC Press), 445–458.
Stepanova, V. V., Meshkova, I. N., and Sheremetieva, O. A. (2018). Interference in legal 
translation: addressing challenges. XLinguae 11, 294–301. doi: 10.18355/XL.2018.11.01.24
Tewari, A. (2024). LegalPro-BERT: classification of legal provisions by fine-tuning BERT large  
language model. arXiv [Preprint]. doi: 10.48550/arXiv.2404.10097
Tuggener, D., von Däniken, P., Peetz, T., and Cieliebak, M. (2020). "LEDGAR: a large-scale 
multi-label corpus for text classification of legal provisions in contracts," in Proceedings of 
the Twelfth Language Resources and Evaluation Conference  (Marseille: European Language 
Resources Association), 1235–1241.
Veselovsky, V., Horta Ribeiro, M., Arora, A., Josifoski, M., Anderson, A., and West, R. (2023). 
Generating faithful synthetic data with large language models: a case study in computational 
social science. arXiv [Preprint]. doi: 10.48550/arXiv.2305.15041
Wardas, O., and Matthes, F. (2025). AI-assisted German employment contract review: a 
benchmark dataset. Jusletter IT, 443–451. doi: 10.38023/a3788d39-3278-4ae5-b5b7-
c73b01e6a6f2
45

Whitehouse, N., Lincoln, N., Yiu, S., Catterson, L., and Perera, R. (2025). Better bill GPT: 
comparing large language models against legal invoice reviewers. arXiv [Preprint]. doi: 
10.48550/arXiv.2504.02881
Williams, S. (2024). Generative contracts. Ariz. State Law J. 56, 1503.
World Bank (2024). Population, total – Arab World . Available at: 
https://data.worldbank.org/indicator/SP.POP.TOTL?locations=1A (Accessed February 18, 
2026).
46