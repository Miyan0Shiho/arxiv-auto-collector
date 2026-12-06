# Enhancing sLLM Translation for the Construction Domain via Fine-tuning and Retrieval-Augmented Generation

**Authors**: Min-Young Yu, Hanul Kim

**Published**: 2026-11-30 05:12:48

**PDF URL**: [https://arxiv.org/pdf/2611.40458v1](https://arxiv.org/pdf/2611.40458v1)

## Abstract
Communication barriers between site managers and a growing foreign workforce are a serious safety risk on construction sites. General-purpose translation applications misread construction-specific terminology, including Japanese-derived site slang, and such errors can become a latent cause of serious accidents. We propose a real-time, domain-specific translation system that combines a small language model (sLLM) with retrieval-augmented generation (RAG). Using LLM-based synthetic data generation, we build a Korean-English parallel corpus of 750 sentences centered on 50 key construction terms, and compare six configurations: a multilingual NMT baseline (M2M100 1.2B), its LoRA fine-tuned variant, a general-purpose sLLM (Gemma 3 4B), a fine-tuned Gemma 3 4B, the fine-tuned model with RAG, and the proposed Gemma 3 4B with RAG, which retrieves exact term translations from an external knowledge base. On 250 held-out sentences, the proposed model attains the highest semantic accuracy (COMET 0.846, against 0.833 for the fine-tuned sLLM and 0.770 for the zero-shot sLLM) without any parameter update, while fine-tuning yields the highest lexical overlap (BLEU 23.35, chrF 59.20). Adding RAG to an already fine-tuned model brings no gain, which we interpret as redundant knowledge. A qualitative case study of a safety-relevant term shows that RAG avoids the transliteration and unrelated-word errors of the other systems. These results suggest that RAG is an efficient and easily maintainable route to on-device, domain-specific translation in safety-critical settings.

## Full Text


<!-- PDF content starts -->

Enhancing sLLM Translation for the Construction Domain via
Fine-tuning and Retrieval-Augmented Generation
Min-Young Yu
Dept. of Applied Artificial Intelligence
Seoul National University of Science and Technology
minyoung@seoultech.ac.krHanul Kim
Dept. of Applied Artificial Intelligence
Seoul National University of Science and Technology
hukim@seoultech.ac.kr
Abstract
Communication barriers between site managers and a growing foreign workforce are a
serious safety risk on construction sites. General-purpose translation applications misread
construction-specific terminology, including Japanese-derived site slang, and such errors
can become a latent cause of serious accidents. We propose a real-time, domain-specific
translation system that combines a small language model (sLLM) with retrieval-augmented
generation (RAG). Using LLM-based synthetic data generation, we build a Korean–English
parallel corpus of 750 sentences centered on 50 key construction terms, and compare
six configurations: a multilingual NMT baseline (M2M100 1.2B), its LoRA fine-tuned
variant, a general-purpose sLLM (Gemma 3 4B), a fine-tuned Gemma 3 4B, the fine-tuned
model with RAG, and the proposed Gemma 3 4B with RAG, which retrieves exact term
translations from an external knowledge base. On 250 held-out sentences, the proposed
model attains the highest semantic accuracy (COMET 0.846, against 0.833 for the fine-
tuned sLLM and 0.770 for the zero-shot sLLM) without any parameter update, while fine-
tuning yields the highest lexical overlap (BLEU 23.35, chrF 59.20). Adding RAG to an
already fine-tuned model brings no gain, which we interpret as redundant knowledge. A
qualitative case study of a safety-relevant term shows that RAG avoids the transliteration
and unrelated-word errors of the other systems. These results suggest that RAG is an
efficient and easily maintainable route to on-device, domain-specific translation in safety-
critical settings.
1 Introduction
THE Korean construction industry is undergoing an un-
precedented demographic transition. A shrinking, age-
ing domestic workforce and a growing aversion to so-
called “3D” (dirty, dangerous, difficult) jobs have produced
a chronic labor shortage, which is being filled rapidly by
foreign workers. This is more than a substitution of labor:
it changes the basic operating structure of a construction
site. According to the Construction Workers Mutual Aid
Association [1], about 229,500 foreign workers, 14.7% of the
workforce, were counted on construction sites in 2024, up
from 11.8% in 2020. The same survey indicates that many of
them are ethnic Koreans from China, so a Korean-language
This paper is an English adaptation of the first author’s M.Eng. thesis
(Seoul National University of Science and Technology, February 2026).
Preprint.barrier does not apply to every foreign worker; but a growing
number of workers speak Vietnamese, Thai, Khmer, Russian,
or other languages, which makes the barrier a rising concern.
This shift introduces a new hazard: the language barrier. A
construction site mixes heavy equipment, work at height, and
hazardous chemicals, so immediate and exact communica-
tion of work orders, safety warnings, and emergency alerts is
a matter of life and death. Linguistic misunderstanding dis-
ables these safety mechanisms. We view this as a structural
problem, the collapse of the channel that recognizes and con-
veys hazards, rather than a matter of individual carelessness
or ignorance of safety rules.
Limits of existing solutions.Communication tools in current
use fall short of this safety problem in three ways. (i)Errors
of general-purpose NMT.Translation applications such as
Google Translate and Naver Papago are trained on vast data
arXiv:2611.40458v1  [cs.CL]  30 Nov 2026

but are weak on domain terminology. They transliterate the
term for squared timber used as a brace as “gakumok” instead
of translating it, or rendergombang(carrying materials by
hand) as “bear room.” Where safety is at stake, such errors
are not mere failures of information transfer but potential
causes of accidents. (ii)Network dependence and security.
Translation with high-performance LLMs (e.g., GPT-4) relies
on cloud APIs and therefore on an Internet connection,
which is unavailable in underground tunnels, inside high-
rise buildings, and at remote sites. Sending site drawings or
confidential documents to an external server is also a serious
weakness for corporate security. (iii)Inefficiency of human
interpretation.Stationing professional interpreters is costly,
and covering Vietnamese, Thai, Khmer, Russian, and other
languages in real time on a multinational site is physically
impossible.
This work.We propose an sLLM-based RAG translation
system that offers both the accuracy needed to ensuresafety
and the availability needed for immediate useon site. Built
on Google’s Gemma 3 4B, it is designed to run in real time
on handheld devices. Our contributions are as follows.
(1)Data construction methodology.For the low-resource
construction domain, we design a pipeline that builds a
high-quality synthetic parallel corpus with LLMs. We
construct 750 Korean–English sentences around 50 key
site terms (Section 4.2).
(2)Edge-oriented model validation.Using the recent
lightweight Gemma 3 4B, we examine whether on-
device AI that runs on a mobile device without a large
server is effective for this task (Section 4).
(3)Comparison of adaptation techniques.We compare
the two mainstream approaches to domain adaptation,
parametric adaptation (fine-tuning, LoRA) and non-
parametric knowledge injection (RAG), with COMET,
BLEU, and chrF and with a qualitative error analysis
(Section 5).
The remainder of this paper is organized as follows. Section 2
reviews related work, Section 3 provides background on
site terminology, parameter-efficient fine-tuning, retrieval-
augmented generation, and evaluation metrics, Section 4
describes the proposed system, the dataset, and the compared
models, Section 5 presents quantitative and qualitative re-
sults, and Section 6 discusses limitations and future work.
2 Related Work
2.1 From Statistical to Neural Machine Translation
Machine translation has progressed from rule-based systems
through statistical machine translation (SMT) to neural ma-
chine translation (NMT), and each transition changed how
language is modeled mathematically. Phrase-based SMT [2]
splits a sentence into phrases, scores their alignments, andcombines a translation model with a language model through
Bayes’ rule, which sharply improved accuracy within local
contexts. Because phrases are treated as independent units,
however, such models ignore sentence-level context [3]. For
language pairs with very different word order, such as Korean
and English, or for long-distance dependencies, they reorder
by statistical frequency rather than linguistic structure and
yield unnatural or fragmented output. SMT also suffers from
data sparsity: n-grams absent from the training data receive
zero or heavily smoothed probabilities. In a specialized do-
main such as construction, where terminology and slang
never seen in general corpora are frequent, this appears as the
out-of-vocabulary (OOV) problem, and subword units were
later proposed to address rare words [4].
Sequence-to-sequence learning [5] replaced this pipeline
with an end-to-end network in which an encoder (an RNN,
LSTM, or GRU) compresses a variable-length input into a
fixed-size context vector and a decoder generates the tar-
get sequence. Quality of these early models degrades as
sentences grow longer; the fixed-size vector acts as an in-
formation bottleneck, and vanishing gradients hamper the
learning of long-term dependencies [6]. The Transformer [7]
removes recurrence and convolution entirely and relies on
attention alone. Self-attention relates every token to every
other token through matrix operations, so the path length
between any two positions is constant,O(1), instead ofO(n)
in an RNN, and all tokens can be processed in parallel.
Prepending a target-language token lets a single model learn
several language pairs at once [8]; knowledge learned from
high-resource pairs then transfers to low-resource pairs, an
observation that matters for a data-poor domain such as
construction. In the authors’ human side-by-side evaluation
on simple sentence sets, Google’s GNMT reduced translation
errors by 60% on average relative to Google’s production
phrase-based system [9].
2.2 Machine Translation Adaptation for Specialized
Domains
Model-centric adaptation.Training from scratch on little
data is inefficient, so the standard strategy is to initialize from
a model pre-trained on large general corpora and continue
training on a small in-domain set. Luong and Manning [10]
showed that a few epochs of in-domain training sharply
raise BLEU. Over-optimizing on domain data, however, risks
catastrophic forgetting[11]: fluency drops, and quality on
out-of-domain input collapses. Remedies include mixed fine-
tuning of domain and general data [12] and regularization
that keeps parameters close to their original values, such as
elastic weight consolidation [13].
Constrained translation and terminology consistency.In
domains tied to safety, exact terminology often matters more
than fluency, yet a probabilistic generator may drop a term
or replace it with a synonym. Dynamic beam allocation
[14] forces user-specified words or phrases into the output
2

during beam search; it guarantees consistency by pruning
hypotheses that lack the terms, but it is a hard constraint
applied at decoding time. Soft constraints inject target terms
into the training data, for example by appending them to the
source sentence as inline annotations, so that the model learns
to copy them [15]. This does not raise run-time complexity
and is attractive for real-time industrial translation.
2.3 LLM-based Translation
Large language models (LLMs) can translate without pa-
rameter updates. With in-context learning, a handful of
source–target examples placed in the prompt are enough
for the model to infer the task; Brown et al. [16] reported
that few-shot translation quality improves as the number of
demonstrations grows, which is attractive where there are
too few data to train a supervised system. Because LLMs
accept long context windows, they can also use document-
level context, which improves consistency over sentence-
level translation, although critical errors persist [17]. Trained
on multilingual tokens, LLMs further acquire cross-lingual
transfer: knowledge learned in one language carries over
to tasks in another [18]. Evaluations of GPT models show
that they are competitive with commercial systems on high-
resource language pairs but lag on low-resource and distant
pairs [19], [20], so general ability alone does not remove
the need for domain support. Instruction tuning [21] allows
control of register and style, for instance by asking for polite,
colloquial, or report-style output. In specialized domains,
where ordinary words take unusual meanings (“nut” as a
fastener rather than food), supplying domain information in
the prompt before translation, such as dictionary hints for
the words in the source sentence or retrieved examples, can
improve quality without additional training [22], [23].
2.4 Construction-Domain Translation
Most MT research targets formal text such as news and
meeting minutes; the language of construction sites and
similar industrial settings has long been a blind spot because
of data scarcity and linguistic difficulty. Four properties set
it apart. First, it behaves like a closed sociolect: it contains
many Japanese-derived words and site-specific slang and ab-
breviations (Section 3.1), such asgonguri(concrete),narasi
(leveling), andbansaeng(binding wire), often in preference
to standard Korean words. General-purpose models trained
on standard-language corpora treat such words as out-of-
vocabulary (OOV) and may mistake them for proper nouns
or render them as unrelated words. Second, written regis-
ters such as specifications and safety manuals coexist with
fragmented spoken registers (work orders, radio calls) in
which subjects and objects are dropped and word order is
ungrammatical; the intent of an utterance (command, request,
or warning) is then left implicit. Third, translation in a safety-
critical setting demands more than average quality: meaning
reversals, such as turning “do not open the valve” into “openthe valve,” must be driven toward zero, so semantic preserva-
tion matters more than surface overlap. Fourth, commercial
translators trained on general web data suffer from domain
mismatch [24]: a model prefers the most frequent sense,
so “nut” (a fastener) may become a food and “beam” (a
structural member) a light ray. Earlier domain-adaptation
attempts do not fully resolve this: glossary enforcement in the
SMT era tended to hurt fluency, and early NMT fine-tuning
on small in-domain data risked overfitting and forgetting. A
survey of domain adaptation [25] discusses how little parallel
data exist in many specialized domains and the limits of plain
fine-tuning there, which motivates architectures that inject
external knowledge, such as LLMs with RAG.
3 Preliminaries
3.1 Japanese-mediated Site Terminology
Many terms used on Korean construction sites are Japanese-
derived, and public bodies have run campaigns to replace
them with Korean words; the National Institute of Korean
Language compiled a collection of such terms for purification
[26], and a 2019 agreement between the Korea Land and
Housing Corporation and the Institute launched a campaign
to rewrite site terms in plain Korean [27]. Such words were
reshaped by the Korean sound system.Gonguri(concrete),
for example, can be traced to Englishconcrete, which became
konkuriitoin Japanese and was simplified togongurion
sites instead of settling as the standard loanwordkonkeuriteu.
Yarikkiri(a piece-rate arrangement in which workers leave
once the assigned work is done) combines the Japanese verbs
yaru“to do” andkiru“to finish,” andnarasi(leveling the
ground) comes fromnarasu“to level” without any change in
sound. Phonologically they show typical traits of site slang:
shortening of multisyllabic loanwords and tensification of
consonants. Because such words are passed on by ear rather
than in text, they are poorly covered by the textual corpora
used to train translation models.
3.2 Transformer and Attention
The Transformer’s core operation, scaled dot-product atten-
tion, takes query (Q), key (K), and value (V) matrices and
computes
Attention(Q, K, V) = softmaxQK⊤
√dk
V,(1)
whered kis the key dimension. The1/√dkscaling is nec-
essary for stable training: whend kis large, the dot products
grow in magnitude and push the softmax into regions with
near-zero gradient [7]. Multi-head attention projectsQ,K,
andVwithhdifferent linear maps into separate subspaces
and attends in parallel, letting the model look at different
positions from several viewpoints. Because the architecture
has no recurrence, positional information is injected through
3

sinusoidal positional encodings added to the input embed-
dings.
3.3 Parameter-Efficient Fine-tuning
The pre-train/fine-tune paradigm [28] internalizes grammati-
cal and semantic knowledge during pre-training and then fits
the distribution of task-specific data. The theoretical basis for
parameter-efficient fine-tuning (PEFT) is theintrinsic dimen-
sionhypothesis: the larger a pre-trained model, the lower the
intrinsic dimension of the objective needed to solve a task,
so a low-dimensional projection can reach more than 90% of
full fine-tuning performance [29]. LoRA [30] engineers this
idea by freezing the pre-trained weightsW 0∈Rd×kand
approximating the update∆Wby a product of two low-rank
matricesB∈Rd×randA∈Rr×kwithr≪min(d, k):
h=W 0x+ ∆Wx=W 0x+α
rBAx,(2)
whereAis initialized from a Gaussian andBat zero so that
∆W= 0at the start of training, andαis a scaling constant.
The number of trainable parameters falls sharply (up to a
two-thirds reduction in GPU memory for GPT-3 175B), and
sinceW 0+α
rBAcan be merged beforehand, inference
incurs no extra latency. QLoRA [31] adds 4-bit NormalFloat
quantization of the frozen weights, double quantization of the
quantization constants (about 0.37 bit per parameter saved),
and paged optimizers, and fine-tunes a 65B-parameter model
on a single 48 GB GPU.
3.4 Retrieval-Augmented Generation
RAG [32] combines knowledge stored in model weights
(parametric memory) with an external corpus accessed
through a vector index (non-parametric memory). Given an
inputx, a retriever returns relevant documentsz, which are
fed withxto a generator that producesy. In the RAG-
Sequence formulation a single retrieved document is as-
sumed to condition the whole output, and the probability is
approximated by summing over the top-Kdocuments,
p(y|x)≈X
z∈top-K p η(·|x)pη(z|x)p θ(y|x, z),(3)
whereas RAG-Token lets a different document influence
each token and marginalizes per token. Retrieval usually
relies on dense passage retrieval (DPR) [33], in which in-
dependent BERT encoders map a question and a passage
tod-dimensional vectors and similarity is the dot product
sim(q, p) =E Q(q)⊤EP(p). Compared with sparse retrieval
such as TF-IDF and BM25, dense retrieval captures syn-
onyms and paraphrases. Retrieved text can conflict with the
model’s parametric knowledge, so reranking with a cross-
encoder, natural-language-inference filtering, and context
compression are used to reduce hallucination [34].3.5 Evaluation Metrics
BLEU [35] and ROUGE score n-gram overlap with a refer-
ence, so they penalize a correct translation that uses different
words or a different order (lexical mismatch) and correlate
poorly with human judgment [36]. chrF is a character n-gram
F-score [37]. BERTScore [36] compares contextual BERT
embeddings of every token pair by cosine similarity with
greedy matching and is robust to synonyms and reordering.
COMET [38] goes further: it is trained directly on human
direct-assessment scores and takes the source, the hypothesis,
and the reference as input, using a pre-trained multilingual
encoder such as XLM-RoBERTa, pooling, and concatenation
to predict quality. Because it also sees the source, COMET
judges better than earlier metrics whether the meaning of the
source is preserved, which is why we treat it as the primary
metric for safety-oriented translation.
4 Proposed System
4.1 Overview
The proposed system uses Google’s Gemma 3 4B [39] as its
translation engine and is lightweight enough to run in real
time. A RAG module is attached to maximize the accuracy of
construction terms; its operation is shown in Figure 1. First,
we build an external knowledge base (KB) in the form of
a simple dictionary of Korean:English pairs for the 50 key
terms. When a translation request arrives, the system searches
the input sentence for terms registered in the KB. If a term
is found, the exact translation pair is retrieved and injected
into the prompt of the Gemma 3 4B model as an explicit
instruction, for example “Translate the following sentence.
Note thatbigyemust be translated as ‘scaffolding.’ ” to guide
generation.
This architecture raises translation accuracy while remaining
easy to extend. When a new safety regulation or term is
added in construction, fine-tuning (FT) requires parameter
re-training, but with RAG it is enough to update a knowledge
base kept as text files, and the change takes effect immedi-
ately. This helps respond to fast-changing industrial sites and
keeps maintenance cost low.
4.2 Dataset Construction
To build a specialized-domain translation model we applied
LLM-based synthetic data generation and augmentation (Fig-
ure 2).
Key-term selection.Referring to reliable sources such as
the Korean Building Owners Association’s glossary of plain-
Korean construction terms, we selected 50 key terms that are
frequent on site and prone to mistranslation (Table 4).
Source corpus generation.To compensate for the absence
of a construction parallel corpus, we used GPT-4 as ateacher
4

Input
Worker speech
or text
“가꺼목  가져와 ”Retrieval module
Term KB
50 KO→EN term files
Term match
“가꺼목 ” → “timber braces”Prompt augmentation
Context: “ 가꺼목 ”
means “timber braces”.
Translate this…Inference
Gemma 3 4B
(frozen,
quantized)
on-deviceOutput
“Bring the
timber
braces.”
source sentenceFigure 1: Prompt augmentation through RAG. A spoken or typed instruction (here, “bring thegakkumok”) is checked against the term
knowledge base; the matched term translation is inserted into the prompt together with the source sentence, and a frozen, quantized Gemma
3 4B model on the device produces the translation.
model. For each of the 50 terms we prompted the strong
teacher LLM to write 10 Korean example sentences reflecting
realistic contexts such as work orders, safety warnings, and
situation reports, giving 750 high-quality Korean sentences
in total.
Reference translations.English translations were obtained
for 500 of the generated sentences with two top commercial
LLMs, ChatGPT (GPT-4 based) and Gemini Pro. The outputs
were cross-reviewed and corrected where necessary, and the
most accurate and natural translation was fixed as the ground
truth, which gives the effect of knowledge distillation.
Gunasekar et al. [40] showed that data quality matters more
than quantity: synthetic, textbook-quality data generated by
an LLM improves model performance more than noisy web
data. We expect the same in construction. Rather than train-
ing on the raw language of the site, it is more efficient to
generate a refined and structured “construction-terminology
textbook” with an LLM and train on it.
4.3 Term-level Knowledge Decomposition for RAG
To interpret domain-specific terms (site slang and technical
terms) precisely and improve multilingual translation, we
manage knowledge as one Markdown file per term (term-
level knowledge decomposition). Each file is named after the
source term (e.g.,darukki.mdfordarukki) and holds the
following structured fields: the original term, the standard
Korean counterpart, the English translation (standard techni-
cal term), example sentences from site dialogue and technical
documents, and optionally similar or confusable terms.
This file-per-term layout serves three purposes. (i)Minimal
retrieval unit.Separating knowledge by term rather than by
document removes unnecessary context noise from the RAG
pipeline and improves retrieval accuracy. (ii)Translation-
oriented knowledge injection.Supplying the sense-basedtranslation actually used in construction, rather than a plain
dictionary gloss, mitigates the semantic distortion of general
translation models. (iii)Dynamic semantic lookup.When a
term is detected in the user’s input, the Markdown file with
the same name is designated as a priority retrieval target and
injected into the context.
The RAG flow is: (1) extract term candidates from the input
sentence by morphological analysis or NER; (2) match them
against a pre-built term index; (3) retrieve the matching
{term}.mdfirst; (4) insert that document into the LLM
prompt as retrieval context; (5) generate the translation, ex-
planation, or sentence on the basis of that information. The
system thereby gains higher domain-specific translation ac-
curacy, fixed meanings for ambiguous expressions, a shorter
RAG context with better token efficiency, and the ability to
add a new term by adding a file.
4.4 Compared Models
Of the 750 constructed pairs, 500 were used for training
(fine-tuning) and the remaining 250 served as a separate
test set for an objective evaluation. To verify the proposed
model we compare the six configurations in Table 1; M1
and M2 use the multilingual M2M100 model [41]. In M6,
the proposed model, Gemma 3 is kept frozen, key terms in
the input are retrieved from the knowledge base, and each is
injected into the prompt in the form “Context: ‘[term]’ means
‘[translation]’.”
5 Experiments and Results
5.1 Quantitative Results
The six models were evaluated on the 250-sentence test
set with three standard metrics: lexical similarity (BLEU),
character-level similarity (chrF), and semantic accuracy
5

Core-term selection
50 terms from a
construction glossaryData generation and refinement
Teacher LLM
10 KO sentences
per termLabeling
GPT-4 / Gemini
EN translationVerification
cross-check and
correctFinal corpus
750 KO–EN
sentence pairsFigure 2: Corpus construction process. Fifty core terms are selected; a teacher LLM writes Korean sentences for each term, commercial
LLMs provide English translations, and the pairs are cross-checked and refined into the final 750-pair corpus.
Table 1: The six model configurations compared.
ID Model Base model Training Purpose
M1 Baseline M2M100 1.2B Zero-shot Measures the baseline performance of an existing
multilingual NMT model
M2 LoRA FT M2M100 1.2B LoRA fine-tuning Measures the effect of parameter adaptation with
a small dataset
M3 sLLM baseline Gemma 3 4B Zero-shot Evaluates the built-in translation and reasoning
ability of a recent sLLM
M4 sLLM FT Gemma 3 4B Full fine-tuning Gives the upper bound of internalizing domain
knowledge in the weights
M5 sLLM FT+RAG Gemma 3 4B FT + RAG (zero-shot) Analyzes knowledge redundancy and conflict
M6 Proposed Gemma 3 4B RAG (zero-shot) Verifies semantic accuracy and efficiency through
external knowledge injection
(COMET). Higher is better for all metrics. Results are given
in Table 2.
5.2 Analysis
Effect of domain-adaptive training.The LoRA fine-tuned
M2M100 (M2) improves over the baseline (M1) in COMET
(+0.021) and chrF (+3.59), while BLEU is essentially un-
changed (−0.12). This suggests that PEFT on a small dataset
yields a semantic gain without full retraining.
Potential of an sLLM.The zero-shot Gemma 3 4B (M3,
COMET 0.7702) scores far above both the M2M100 baseline
(0.6702) and the LoRA-tuned M2M100 (0.6913). A recent
lightweight language model thus already carries strong gen-
eral translation ability from its large-scale pre-training and is
a sound base model for a domain-specific solution.
Fluency from fine-tuning.The fine-tuned Gemma 3 4B
(M4) reaches the highest BLEU (23.35) among the models
without RAG and a chrF of 59.20, close to the best chrF
overall. Fine-tuning internalizes domain knowledge in the
weights and is therefore the strongest way to imitate the style
and n-gram patterns of the training data; it raises overall
fluency.
Knowledge redundancy and conflict.Adding RAG to the
fine-tuned model (M5) brings no gain, and COMET drops
slightly (0.8329 to 0.8323). We interpret this asknowledgeredundancy or conflict: when the model has already internal-
ized the construction terms through fine-tuning, re-injecting
the same information through the prompt may act as noise
or disturb the best inference path. The analysis supports
using RAG either as a replacement for expensive fine-tuning
or to add factual grounding to a lightweight model whose
knowledge has not been internalized.
The proposed sLLM+RAG model.The proposed Gemma
3 4B + RAG (M6) records the highest COMET of all models
(0.8462), 0.076 above the zero-shot model and 0.013 above
the fine-tuned one, with no fine-tuning. M6’s BLEU (15.66)
is about equal to the zero-shot model’s, but its chrF rises from
47.26 to 55.90. Semantic accuracy is the factor that matters
most for construction-site safety, and RAG combines the
fluency of Gemma 3 4B with externally verified knowledge
in real time. M6 therefore achieves the best semantic accu-
racy while remaining the most maintainable and extensible
option; it does not, however, match the lexical overlap with
the references (BLEU, chrF) of the fine-tuned models. The
differences are measured on a single 250-sentence test set
and are not accompanied by significance tests.
5.3 Qualitative Analysis
To back the quantitative results and make the reliability gap
on specialized terms explicit, we examine the translations of
a sentence containing the high-risk termgakkumok, Table 3.
6

Table 2: Translation performance of each model on the 250-sentence test set. Best value per metric in bold.
Model Parameters COMET↑BLEU↑chrF↑
M1: M2M100 baseline 1.2B 0.6702 10.45 34.08
M2: M2M100 + LoRA 1.2B + 4M 0.6913 10.33 37.67
M3: Gemma 3 4B (zero-shot) 4B 0.7702 15.64 47.26
M4: Gemma 3 4B FT 4B (tuned) 0.832923.3559.20
M5: Gemma 3 4B FT + RAG 4B (tuned) 0.8323 23.2359.27
M6: Gemma 3 4B + RAG (ours) 4B0.846215.66 55.90
The source sentence is “Jeojjok byeokche sujigi an majeuni
gakkumogeul daeseo barojabeuseyo” (“The wall over there
is not plumb, so fix it by bracing withgakkumok”).
This case shows that RAG provides far more reliable and ac-
curate translation of concrete, important site terms. Whereas
the LoRA-tuned model distorted the meaning with an inac-
curate translation (“curtain”), RAG avoided that risk of fine-
tuning and secured a correct translation through externally
verified knowledge. The evidence is a single illustrative
example and should not be read as a measure of error rates.
6 Limitations, Future Work, and Conclusion
Limitations and future work.The proposed sLLM+RAG
system is a tool that translates passively whatever the user
inputs. To raise site safety more fundamentally it should
become proactive. As future work we propose acognitive
personal protective equipment (Cognitive PPE): the system
is additionally trained on safety guidelines so that it sup-
plies safety rules actively rather than only translating. For
example, given the input “start work at height,” the system
could append to its translation an automatic warning such as
“Warning: Ensure fall protection is in place.” Such a function
would provide, in real time, preventive measures against the
accident types that recur in construction disaster statistics and
would turn the translation system from a mere communica-
tion tool into something like essential protective equipment
for workers, a next-generation safety-management paradigm
that recognizes and prevents hazards beforehand.
Conclusion.With the goal of preventing accidents on con-
struction sites, we proposed a real-time domain-specific
translation system that combines a lightweight language
model (sLLM) with retrieval-augmented generation (RAG)
and verified it empirically. We presented a methodology for
efficiently building a construction-domain dataset with LLM-
based synthetic data generation. The proposed Gemma 3 4B
+ RAG model achieved the highest COMET score, the metric
of semantic accuracy, among all compared models, includ-
ing the multilingual translation models and the fine-tuned
models, while the fine-tuned models retained higher BLEU
and chrF. For a task in which exact terminology matters,
referencing externally verified knowledge in real time is thus
a more efficient and maintainable solution than internalizing
knowledge in the model parameters through fine-tuning. Thestudy offers a practical and extensible framework for com-
munication tools in industrial settings with strong specificity
and safety requirements, and we expect the proposed system
to contribute to both safety and productivity on site.
References
[1] Construction Workers Mutual Aid Association, “Construction site report:
Foreign workers (in korean),” 2025, survey of foreign construction work-
ers, 2024 basis.
[2] P. Koehn, F. J. Och, and D. Marcu, “Statistical phrase-based translation,”
inProc. HLT-NAACL, 2003, pp. 127–133.
[3] D. Chiang, “A hierarchical phrase-based model for statistical machine
translation,” inProc. ACL, 2005, pp. 263–270.
[4] R. Sennrich, B. Haddow, and A. Birch, “Neural machine translation of rare
words with subword units,” inProc. ACL, 2016.
[5] I. Sutskever, O. Vinyals, and Q. V . Le, “Sequence to sequence learning with
neural networks,” inAdvances in Neural Information Processing Systems
(NIPS), 2014.
[6] K. Cho, B. van Merriënboer, D. Bahdanau, and Y . Bengio, “On the
properties of neural machine translation: Encoder–decoder approaches,”
inProc. SSST-8, 2014, arXiv:1409.1259.
[7] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez,
Ł. Kaiser, and I. Polosukhin, “Attention is all you need,” inAdvances in
Neural Information Processing Systems (NIPS), 2017.
[8] M. Johnson, M. Schuster, Q. V . Le, M. Krikun, Y . Wu, Z. Chen, N. Thorat,
F. Viégas, M. Wattenberg, G. Corrado, M. Hughes, and J. Dean, “Google’s
multilingual neural machine translation system: Enabling zero-shot trans-
lation,”Transactions of the Association for Computational Linguistics,
vol. 5, pp. 339–351, 2017.
[9] Y . Wuet al., “Google’s neural machine translation system: Bridging the
gap between human and machine translation,” 2016, arXiv:1609.08144.
[10] M.-T. Luong and C. D. Manning, “Stanford neural machine translation
systems for spoken language domains,” inProc. IWSLT, 2015, pp. 76–79.
[11] R. M. French, “Catastrophic forgetting in connectionist networks,”Trends
in Cognitive Sciences, vol. 3, no. 4, pp. 128–135, 1999.
[12] C. Chu, R. Dabre, and S. Kurohashi, “An empirical comparison of domain
adaptation methods for neural machine translation,” inProc. ACL (Short
Papers), 2017, pp. 385–391.
[13] J. Kirkpatricket al., “Overcoming catastrophic forgetting in neural net-
works,”Proceedings of the National Academy of Sciences, vol. 114, no. 13,
pp. 3521–3526, 2017.
[14] M. Post and D. Vilar, “Fast lexically constrained decoding with dynamic
beam allocation for neural machine translation,” inProc. NAACL-HLT,
2018, pp. 1314–1324.
[15] G. Dinu, P. Mathur, M. Federico, and Y . Al-Onaizan, “Training neural
machine translation to apply terminology constraints,” inProc. ACL, 2019,
pp. 3063–3068.
[16] T. B. Brownet al., “Language models are few-shot learners,” inAdvances
in Neural Information Processing Systems (NeurIPS), 2020.
[17] M. Karpinska and M. Iyyer, “Large language models effectively leverage
document-level context for literary translation, but critical errors persist,”
inProc. Eighth Conference on Machine Translation (WMT), 2023, pp.
419–451.
[18] X. V . Linet al., “Few-shot learning with multilingual generative language
models,” inProc. EMNLP, 2022, pp. 9019–9052.
[19] W. Jiao, W. Wang, J. tse Huang, X. Wang, S. Shi, and Z. Tu, “Is ChatGPT a
good translator? Yes with GPT-4 as the engine,” 2023, arXiv:2301.08745.
7

Table 3: Qualitative comparison on a sentence containing the key termgakkumok(squared timber used as a brace). The correct counterpart is
“timber braces.”
Model Translation Qualitative analysis
M2M100 baseline “If the wall does not fit, repair it.” Fails on the key term. Oversimplifies the context and does
not convey a concrete work instruction.
M2M100 + LoRA “If the vertical wall does not fit, correct
the curtain.”Mistranslates the term as the unrelated word “curtain,”
exposing the risk of small-scale fine-tuning.
Gemma 3 4B (zero-shot) “Please adjust the position of the
gaguk. . . ”Transliterates the term as “gaguk” and fails to convey
its professional meaning; sentence structure is compar-
atively preserved.
Gemma 3 4B + RAG (proposed) “The vertical of the wall on that side is
not aligned, so brace it with timber braces
and fix it.”Retrieves the exact counterpart “timber braces” from
the knowledge base and translates the instruction most
precisely and clearly.
[20] A. Hendyet al., “How good are GPT models at machine translation? a
comprehensive evaluation,” 2023, arXiv:2302.09210.
[21] J. Weiet al., “Finetuned language models are zero-shot learners,” inProc.
ICLR, 2022.
[22] M. Ghazvininejad, H. Gonen, and L. Zettlemoyer, “Dictionary-based
phrase-level prompting of large language models for machine translation,”
2023, arXiv:2302.07856.
[23] Y . Moslem, R. Haque, J. D. Kelleher, and A. Way, “Adaptive machine
translation with large language models,” inProc. EAMT, 2023, pp. 227–
237.
[24] P. Koehn and R. Knowles, “Six challenges for neural machine translation,”
inProc. First Workshop on Neural Machine Translation, 2017, pp. 28–39.
[25] D. Saunders, “Domain adaptation and multi-domain adaptation for neural
machine translation: A survey,”Journal of Artificial Intelligence Research,
vol. 75, pp. 351–424, 2022.
[26] National Institute of Korean Language,Collection of Japanese-style Terms
for Purification (in Korean). National Institute of Korean Language,
2005.
[27] Korea Land and Housing Corporation and National Institute of Korean
Language, “Business agreement and campaign “construction terms in
plain korean” (in korean),” 2019, announced 8 October 2019.
[28] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, “BERT: Pre-training
of deep bidirectional transformers for language understanding,” inProc.
NAACL-HLT, 2019, pp. 4171–4186.
[29] A. Aghajanyan, L. Zettlemoyer, and S. Gupta, “Intrinsic dimensionality
explains the effectiveness of language model fine-tuning,” inProc. ACL,
2021.
[30] E. J. Hu, Y . Shen, P. Wallis, Z. Allen-Zhu, Y . Li, S. Wang, L. Wang, and
W. Chen, “LoRA: Low-rank adaptation of large language models,” inProc.
ICLR, 2022.
[31] T. Dettmers, A. Pagnoni, A. Holtzman, and L. Zettlemoyer, “QLoRA: Ef-
ficient finetuning of quantized LLMs,” inAdvances in Neural Information
Processing Systems (NeurIPS), 2023.
[32] P. Lewiset al., “Retrieval-augmented generation for knowledge-intensive
NLP tasks,” inAdvances in Neural Information Processing Systems
(NeurIPS), 2020.
[33] V . Karpukhin, B. O ˘guz, S. Min, P. Lewis, L. Wu, S. Edunov, D. Chen, and
W. tau Yih, “Dense passage retrieval for open-domain question answer-
ing,” inProc. EMNLP, 2020, pp. 6769–6781.
[34] Y . Gaoet al., “Retrieval-augmented generation for large language models:
A survey,” 2023, arXiv:2312.10997.
[35] K. Papineni, S. Roukos, T. Ward, and W.-J. Zhu, “BLEU: A method for
automatic evaluation of machine translation,” inProc. ACL, 2002, pp. 311–
318.
[36] T. Zhang, V . Kishore, F. Wu, K. Q. Weinberger, and Y . Artzi, “BERTScore:
Evaluating text generation with BERT,” inProc. ICLR, 2020.
[37] M. Popovi ´c, “chrF: Character n-gram f-score for automatic MT evalua-
tion,” inProc. Tenth Workshop on Statistical Machine Translation, 2015,
pp. 392–395.
[38] R. Rei, C. Stewart, A. C. Farinha, and A. Lavie, “COMET: A neural
framework for MT evaluation,” inProc. EMNLP, 2020, pp. 2685–2702.
[39] Gemma Team, “Gemma 3 technical report,” 2025, arXiv:2503.19786.
[40] S. Gunasekaret al., “Textbooks are all you need,” 2023,
arXiv:2306.11644.
[41] A. Fanet al., “Beyond english-centric multilingual machine translation,”
Journal of Machine Learning Research, vol. 22, no. 107, pp. 1–48, 2021.A Key Construction Terms in the Knowledge
Base
Table 4 lists the 50 terms of the knowledge base. Terms are
given in Revised Romanization; the Korean forms are pro-
vided in the accompanying term list (terms_ko_en.csv).
“Meaning” is the standard Korean counterpart rendered in
English, “English” is the translation stored in the knowledge
base, and the definitions have been translated from Korean.
8

Table 4: The 50 site-slang terms used in the study.
# Term Meaning English Definition
1gakkumoksquared lumber Timber Brace Squared timber used for structural reinforcement
2gadawakkuformwork Formwork Temporary mold that shapes poured concrete or structures
3gabewall Wall Vertical structure that divides space or bears load
4gappawaterproof sheet Tarpaulin Waterproof cover that protects materials and equipment from rain and mois-
ture
5gombangmanual carrying Manual Transport Carrying materials directly by hand or with a handcart
6darukkirafter Rafter Inclined timber member supporting a roof structure
7demodoassistant worker Helper Worker who assists skilled tradespeople on site
8dekobokouneven surface Uneven Surface Surface that is not level and needs leveling work
9denjoceiling Ceiling Structure or finished surface forming the top of an interior space
10dokkidasiterrazzo finish Terrazzo Finish Floor finishing method using marble or stone chips mixed in
11dobihauling worker Heavy Lifter Worker specialized in carrying heavy equipment or large materials
12redyusyapipe reducer Reducer Reducing fitting that joins pipes of different diameters
13rubecubic meter Cubic Meter (m3) Unit of volume, 1 m×1 m×1 m
14mejijoint Grout Material that fills the gaps between bricks or tiles
15midasiconcrete finishing Finishing Concrete Smoothing the surface of placed concrete
16barasidismantling Demolition Taking apart structures, formwork, and the like
17bandosling belt Sling Belt Belt used when lifting materials with a crane
18bansaengbinding wire Binding Wire Wire used to tie and fix rebar
19borubangbench drill Drill Press Stationary drill for precision holes
20beurekkaconcrete breaker Breaker Equipment that breaks up concrete or asphalt
21ppadeputty Putty Material that fills gaps or holes before painting or finishing
22ppalupry bar Crowbar Lever used for demolition and nail removal
23sappodoformwork support Formwork Support Structure that fixes and supports formwork
24sasikkomiembedded outlet or insert Inserted Fitting Electrical outlet or fitting embedded in walls
25sanseunggakthree-sun lumber Square Timber Lumber with a cross-section of about 3 sun (about 9 cm)
26seumiink line Ink Line Reference line marked for drawing straight lines
27seupesyaspacer Spacer Part that keeps rebar spacing constant
28seullabeuconcrete slab Slab Horizontal concrete structure forming floors or roofs
29sirusimarking Marking Mark that indicates a work position or reference
30siagefinishing Finishing Final finishing work that completes the appearance of a structure
31sseumistacking Stacking Stacking materials in an orderly way
32asibascaffold Scaffold Temporary working platform for work at height
33amrolbakseuwaste container Dump Container Large steel box for collecting and hauling construction waste
34yagiriwall formwork Wall Formwork Large formwork for placing wall concrete
35yarigadaposition and height reference frame Guideline Frame Reference frame that sets the position and height of a building
36yarikkirileave-when-done contract work Task-based Daily Work System in which workers leave once the assigned workload is finished
37odoribastair landing Stair Landing Flat resting area midway on a staircase
38obikkithree-sun lumber Square Timber Lumber of the same size as sanseunggak
39umasawhorse Horse Scaffold Small movable scaffold for low work
40umemodosibackfilling Backfilling Refilling an excavation with soil or gravel
41yukafloor Floor Floor structure that people walk on
42jendaibrick shelf Brick Shelf Shelf built into a wall by masonry
43tubai2×4-inch lumber 2×4 Timber Standard lumber widely used in wood framing
44habakkibaseboard Skirting Board Finishing material at the junction of wall and floor
45haseuriremoval of protrusions Chipping Removing protrusions from a concrete surface
46hanggong madaelarge sack Jumbo Bag Bag for large quantities of materials or waste
47heraputty spreader Putty Knife Tool for applying putty or mortar
48hebesquare meter Square Meter Unit of area (m2)
49huangventilation opening Ventilation Fan Device that circulates and exhausts indoor air
50hisasieaves or canopy Eaves, Canopy Projecting roof structure that shields from sun and rain
9