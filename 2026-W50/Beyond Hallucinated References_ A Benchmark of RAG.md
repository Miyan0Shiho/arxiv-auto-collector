# Beyond Hallucinated References: A Benchmark of RAG and Agentic Approaches for Claim Verification

**Authors**: Manuela Bergau, Moritz Lange, Rafet Sifa

**Published**: 2026-12-09 08:10:52

**PDF URL**: [https://arxiv.org/pdf/2612.14537v1](https://arxiv.org/pdf/2612.14537v1)

## Abstract
As AI-assisted writing becomes common, checking whether cited sources truly support scientific claims is increasingly important. Existing tools can detect non-existent references, but they do not address claim-source mismatch when citations are real but misused. We benchmark citation-grounded claim verification with two settings: standard retrieval-augmented generation (RAG) and an agentic RAG variant with iterative tool-based retrieval. Across three datasets (FEVER, MMLongBench, and the scientific Error Detection dataset) and four LLMs, performance drops substantially with task complexity. Agentic retrieval is not universally better than standard RAG: with Gemma-4 31B the former is consistently better, but with Qwen3.6-35B-A3B and GPT-OSS 120B it is only better on the two more complex datasets. GPT 5.4-mini degrades except on Error Detection. Increasing retrieval depth does not reliably improve Macro-F1 on the harder datasets, indicating that quantity of evidence alone is not the limiting factor; distinguishing retrieval quality from evidence interpretation requires oracle-evidence experiments that we leave to future work. Overall, robust citation verification requires reliable retrieval, strict output control, and model-specific agent design.

## Full Text


<!-- PDF content starts -->

BEYONDHALLUCINATEDREFERENCES: A BENCHMARK OF
RAGANDAGENTICAPPROACHES FORCLAIMVERIFICATION
Manuela Bergau *1,2,3, Moritz Lange2,3, and Rafet Sifa1,2,3
1University of Bonn, Bonn, Germany
2Lamarr-Institute for Machine Learning and Artificial Intelligence, Bonn, Germany
3Fraunhofer IAIS, Sankt Augustin, Germany
ABSTRACT
As AI-assisted writing becomes common, checking whether cited sources truly support scientific
claims is increasingly important. Existing tools can detect non-existent references, but they do not
address claim-source mismatch when citations are real but misused. We benchmark citation-grounded
claim verification with two settings: standard retrieval-augmented generation (RAG) and an agentic
RAG variant with iterative tool-based retrieval. Across three datasets (FEVER, MMLongBench, and
the scientific Error Detection dataset) and four LLMs, performance drops substantially with task
complexity. Agentic retrieval is not universally better than standard RAG: with Gemma-4 31B the
former is consistently better, but with Qwen3.6-35B-A3B and GPT-OSS 120B it is only better on the
two more complex datasets. GPT 5.4-mini degrades except on Error Detection. Increasing retrieval
depth does not reliably improve Macro-F1 on the harder datasets, indicating that quantity of evidence
alone is not the limiting factor; distinguishing retrieval quality from evidence interpretation requires
oracle-evidence experiments that we leave to future work. Overall, robust citation verification requires
reliable retrieval, strict output control, and model-specific agent design.
1 Introduction
Reliability is becoming increasingly important as AI-generated papers and AI-assisted writing become more common
in scientific publications. Researchers necessarily build on prior work, yet the scale of the literature makes it infeasible
to manually check every citation and the claim attached to it.
Existing tools like GPTZero can detect whether a cited paper actually exists and are therefore useful for finding
hallucinated references, as illustrated by recent hallucination cases in accepted NeurIPS 2025 papers [ 1]. However, this
only addresses one part of the problem: a citation may point to a real paper while still misrepresenting its findings. Such
cases are harder to detect, because the reference appears valid unless the source is examined in detail. [ 2] examined
eight prominent psychology journals and found that out of 3,347 citations from 89 articles, only 81.2% were accurate,
9.3% left out important nuances and 9.5% completely mischaracterised the cited findings. Verifying scientific citation
claims is especially difficult because they often require multiple pieces of evidence and careful, line-by-line reading of
the source material rather than simple fact matching [3, 4].
Citation misuse can arise in several ways. Authors may cite a paper based on how another paper described it, without
reading the original. Claims can also drift from their source over successive revisions, and AI-assisted drafting can
insert references that fit the context but were never checked. In all these cases the reference itself exists, so tools that
only check existence find nothing.
Checking such a claim means finding the part of the cited source it refers to. Whole papers can be loaded into the
context of current LLMs, but this is expensive at scale and does not identify which passage supports the claim. Retrieval-
augmented approaches instead select a few candidate passages, at the cost of adding complexity to the verification
system.
∗manuela.bergau@iais.fraunhofer.de, ORCID-ID: 0009-0003-7167-8329
arXiv:2612.14537v1  [cs.IR]  9 Dec 2026

A Benchmark of RAG and Agentic Approaches for Claim Verification
While being part of the problem, LLMs may also help address it. Previous work [ 5] has already studied the out-of-
the-box ability of LLMs to detect reference errors and verify scientific claims. Agentic approaches extend this idea
by allowing a model to iteratively search for, retrieve, and reassess evidence through tool use instead of relying on a
single fixed context [ 6]. This could be useful for citation verification, where extensive reasoning and strategic additional
evidence retrieval may be required.
In this work, we benchmark multiple LLMs on the claim verification task using three datasets ranging from classical to
scientific claims. We evaluate a standard retrieval-augmented generation (RAG) pipeline and an agentic approach across
multiple LLMs under matched conditions. Our goal is to assess whether iterative, tool-based verification provides
advantages over standard RAG, particularly for the more complex claims that arise in scientific writing.
We make four contributions:
1.We assemble a benchmark for citation-grounded claim verification from three datasets of increasing difficulty.
2. We compare a standard RAG pipeline and an agentic approach across four LLMs under matched conditions.
3. We evaluate end to end, counting failures of tool use and formatting as errors.
4. We report resource consumption and cost-normalised performance.
2 Related Work
Automated claim verification has received increasing attention as manual citation checking becomes infeasible at scale.
[7] provided a taxonomy of LLM-based claim verification, showing how RAG and claim decomposition address
limitations of traditional pipelines while identifying hallucinations and knowledge conflicts as persistent challenges.
The survey covers open-domain claim verification where the supporting evidence needs to be located in a database or
external sources, whereas in our setting the source is given and supporting evidence may or may not be within it. [ 5]
demonstrated that LLMs can detect citation errors out-of-the-box without domain-specific fine-tuning, but they supply
the reference abstract directly as context, so retrieval is not part of the task. We include the retrieval in our end-to-end
performance evaluation. [ 8] studied the same task under the name ‘quotation error detection’ and showed that LoRA
fine-tuning outperforms prompt-based approaches on SciFact and NealSmith. They also report that retrieval-augmented
prompting does not consistently help: on SciFact, whose annotation is derived from abstracts, adding retrieved full-text
passages lowers Macro-F1 by more than ten points compared to zero-shot prompting. We evaluate models without
fine-tuning and add iterative tool-based retrieval, which they list as an unexplored option. [ 9] advocated for moving
beyond abstract-only verification toward full-text parsing with citation tracking and temporal filtering. Their setting
still requires the evidence document to be identified within a large corpus, whereas in citation-grounded verification
the source is given and only the relevant passage inside it has to be located. [ 10] presented SemanticCite, a full-text
citation verification system combining hybrid dense and sparse retrieval with neural reranking and fine-tuned Qwen3
models, together with a dataset of 1,111 citations across eight disciplines annotated with a four-class scheme that adds
anUncertaincategory. Their pipeline performs a single retrieval pass rather than iterative tool use, and their models are
fine-tuned for the task, whereas we evaluate off-the-shelf models and vary only the retrieval paradigm.
Recent work integrates agentic frameworks for verification. [ 11] proposed a multi-agent system showing that streamlined
agent architectures can outperform more complex designs. Instances for which no single label is returned are excluded
from their scores, at rates between 1.8% and 10.65% depending on the configuration. We count such cases as errors
instead. Furthermore, the authors vary the agent architecture while holding the underlying model fixed, whereas we hold
the architecture fixed and vary the model. [ 12] introduced claim decomposition linked to specific verifiable evidence
in primary literature, achieving superior attribution accuracy, whereas our agent performs no claim decomposition
by design, so our results give a lower bound on what agentic verification achieves without task-specific engineering.
[13] presented an agentic platform that routes queries to trusted academic repositories, mitigating hallucination during
scientific drafting. This approach targets reference discovery rather than verification of an existing citation.
Regarding system transparency, [ 14] highlighted a gap between local prediction justifications and global model
transparency in fact-checking systems, calling for explanation-learning-friendly datasets.
Agentic retrieval has also been studied more broadly [ 15], for example through iterative retrieve-and-reason loops
[16,17] and self-reflective retrieval [ 18]. We do not aim to improve on these designs, but to measure what a standard
tool-use agent achieves on citation verification compared to single-pass retrieval under the same conditions.
2

A Benchmark of RAG and Agentic Approaches for Claim Verification
Table 1: Label distributions across datasets.
Dataset Label Count %
FEVERSupports 3,333 33.3
Refutes 3,333 33.3
Not Enough Info 3,333 33.3
MMLongBenchFully substantiate 80 48.2
Unsubstantiate 86 51.8
Error DetectionFully substantiate 105 50.5
Partially substantiate 10 4.8
Unsubstantiate 93 44.7
3 Method
3.1 Task Definition
In contrast to classical fact-checking, where the source underlying a claim is unknown, scientific writing includes an
explicit citation for each claim. However, a claim may be true in general but not supported by the cited source. Blindly
trusting citations creates a false sense of correctness. We therefore describe our task as follows. Given a claim cand its
cited sourced, a verifierfpredicts a label
ˆy=f(c, d)∈ Y,(1)
where the evidence supporting the decision has to be found within C(d) , the set of retrievable passages of d. In contrast
to open-domain fact-checking, dis known; the difficulty lies in locating the relevant evidence inside it and in judging
the claim against that evidence rather than against world knowledge.
3.2 Datasets
We performed our experiments on three datasets. To our knowledge, only one public dataset from prior work contains
scientific papers paired with citation claims [ 5]. Therefore, for a more in-depth analysis, we created two additional
datasets based on FEVER and MMLongBench. Table 1 reports the label distribution of each dataset.
FEVERThe Fact Extraction and VERification (FEVER) dataset is generated from Wikipedia sentences and is
intended for retrieving the evidence needed for verification [ 19]. Claims are classified as ‘Supported’, ‘Refuted’, or ‘Not
Enough Info’. Because our setting assumes a known source citation, we constructed documents by grouping multiple
evidence texts and appending a citation marker to each sentence. Each document contains a fixed set of 50 evidence
texts. We use the provided development and test splits, each containing 9,999 claims.
Grouping evidence texts into documents reproduces the retrieval setting of our task while keeping the gold evidence
identifiable, and assigning a random document to ‘Not Enough Info’ claims imitates a citation that is unrelated to the
claim rather than one that misrepresents it. We therefore use FEVER as a control condition, in which the evidence
is short and its presence or absence is determined by construction. It is not intended as a model of scientific citation
misuse and contains no partially supported claims.
MMLongBenchThe MMLongBenchDoc dataset is intended as a benchmark for long-context document understand-
ing [ 20] and consists of question-answer pairs over documents. We filtered it by document type (‘academic_paper’)
and excluded questions about document style (e.g., heading color, number of images) retaining only content-based
questions. This resulted in 97 question-answer pairs. Based on these pairs, we used Qwen-Coder-Next-FP8 [ 21] to
formulate one correct and one incorrect claim in a style resembling method-section statements. The prompts are given
in appendix C.2 and some examples can be found in table 7. All generated claims were reviewed manually by one of
the authors. Claims were removed if they were nonsensical, could not be decided from the source, or did not resemble a
method-section statement. Inspired by [5], the labels are ‘Fully substantiate’ and ‘Unsubstantiate’.
Scientific Error DetectionWe use the dataset from [ 5]. However, we could not access all PDFs and some available
PDFs were retracted versions with overlaid notices, which may introduce parsing artifacts. For 36 of 244 claims, the
PDF was unavailable. As a result, our findings are not directly comparable to [ 5]. A further difference is that [ 5] provide
the source abstract directly as context, while our models have to retrieve the evidence themselves.
3

A Benchmark of RAG and Agentic Approaches for Claim Verification
Figure 1: Illustration of the two approaches. In the RAG baseline, retrieval is done once with the claim as query, while
in the agentic RAG approach the agent can formulate multiple queries.
The three datasets form a difficulty gradient. FEVER pairs claims from an existing fact-verification benchmark with short
Wikipedia evidence: for the ‘Supported’ and ‘Refuted’ classes the evidence is contained in the constructed document
by design, while ‘Not Enough Info’ claims are paired with a document that does not contain it. MMLongBench and
the Error Detection dataset both use academic papers, where the relevant evidence is spread in small parts over a long
document and may appear in text, tables or figures. They differ in the origin of their claims: those in MMLongBench
are generated from question-answer pairs, while the Error Detection dataset contains real citation claims.
For the two academic datasets, reliable retrieval evaluation is not easily possible. MMLongBench annotates evidence at
page level and the answers are not verbatim quotes from the source. Matching an annotated answer against retrieved
chunks yields neither a sound hit criterion nor a sound recall criterion. A chunk-level gold standard would require
manual annotation. Error Detection provides no evidence annotation at all. We therefore report end-to-end verification
performance only, and note that evaluating retrieval on these benchmarks is itself an open problem.
4 Experimental Setup
We compare two retrieval-augmented generation settings, a standard RAG baseline and an agentic RAG approach, across
three datasets and four LLMs. To isolate the effect of reasoning strategy from model choice, all pipeline components
are held constant. Models use the same base prompt template throughout, varying only in its label instructions by
dataset and its retrieval instructions by setting. Decoding parameters (temperature, max tokens, stop criteria) are fixed
per model across all conditions. The full prompt templates are given in appendix C.1. The setup is illustrated in fig. 1.
The model output is parsed as JSON with a label and a reason. A prediction is counted as unusable if no output was
produced within the message limit, or if the returned label is not in the label set of the dataset. Tool calls and output
validation are retried up to three times. Unusable predictions are counted as errors in all reported scores.
4.1 Models
We evaluate four LLMs spanning different model families, architectures, and scales: GPT-OSS 120B [ 22] (open-weight,
dense), Gemma-4 31B [ 23] (open-weight, dense), Qwen3.6-35B-A3B [ 24] (open-weight, mixture-of-experts, 35B total
/ 3B active parameters), and GPT 5.4-mini (closed-weight, API-based). This selection covers open- and closed-weight
models as well as dense and sparse architectures across varying scales. GPT-OSS 120B, Gemma-4 31B, and Qwen3.6-
35B-A3B are hosted locally using vLLM;2GPT 5.4-mini is accessed via API. All experiments use temperature = 0
to ensure reproducibility. For GPT 5.4-mini, we select the reasoning level based on a preliminary ablation on Error
Detection (RAG; see table 6). We find that higher reasoning levels degrade performance as the model expands its
2https://github.com/vllm-project/vllm
4

A Benchmark of RAG and Agentic Approaches for Claim Verification
Table 2: Fact verification performance (Accuracy / Macro-F1, in %) across datasets and settings. Values after ±are the
half-width of the 95% bootstrap confidence interval for Macro-F1 (B=10,000, percentile method). By default, failed
predictions count as wrong; scores in brackets exclude them.
FEVER MMLongBench Error Detection
ModelRAG Agentic RAG Agentic RAG Agentic
GPT-OSS 120B 92.8 / 92.7±0.5 82.5 / 87.6±0.6 (93.5 / 93.5) 66.9 / 67.6±7.3 63.3 / 69.1±7.1 (71.0 / 73.5) 46.6 / 35.6±5.2 45.7 / 39.0±6.6 (51.1 / 41.4)
Gemma-4 31B 94.2 / 94.2±0.594.7 / 94.7±0.4 68.7 / 67.4±7.473.5 / 73.0±6.9 51.0 / 38.0±6.158.2/ 44.1±8.7
Qwen3.6-35B-A3B 94.5 / 94.5±0.5 81.0 / 81.1±0.8 (81.1 / 81.2) 63.3 / 63.0±7.6 69.3 / 71.9±6.9 (71.0 / 72.9) 49.0 / 36.1±5.5 48.6 / 38.3±6.0 (50.0 / 38.9)
GPT 5.4-mini 92.9 / 92.9±0.5 88.3 / 88.3±0.6 62.7 / 63.3±7.6 48.8 / 51.9±7.8 43.8 / 32.5±4.7 56.7 /48.5±6.1
verification scope beyond the cited content. AlthoughNo reasoningperformed best in the ablation, we usedlow
reasoning for comparability because the other evaluated models also perform non-trivial reasoning by design.
4.2 Experiments
Across both settings, retrieval uses hybrid Elasticsearch search (lexical + dense with Reciprocal Rank Fusion), with
sentence-transformers/all-MiniLM-L6-v2 embeddings over 150-token chunks with a minimum overlap of 5
tokens and top- k= 3 . Chunk size, overlap and retrieval depth follow common practice rather than dataset-specific
tuning; the effect of retrieval depth is reported in appendix A.
4.2.1 RAG Baseline
The baseline pipeline follows a conventional two-stage design. Given a claim, the system first retrieves the top- k
relevant passages from the indexed corpus, then provides the claim and retrieved passages to an LLM, which outputs a
verification label and rationale. This baseline performs single-pass retrieval and inference without iterative tool use.
4.2.2 Agentic RAG
Unlike standard RAG, the agentic system does not receive the top- krelevant passages in the first prompt. Instead, the
agent has access to a retrieval tool that returns passages for a given query. This allows the agent to adapt queries based
on information needs and refine retrieval over multiple steps.
Our agentic setup is deliberately minimal: the agent receives a single retrieval tool over the same index as the RAG
baseline, without task-specific planning or claim decomposition. This separates the effect of iterative retrieval from that
of agent design and gives a lower bound on agentic performance. Our results therefore describe this type of agent rather
than agentic RAG in general.
The two settings differ in more than whether retrieval is iterative. The RAG baseline receives its passages directly,
while the agent has to decide how to search, and can additionally fail through tool use or message limits. We report
end-to-end scores for this reason, but the comparison does not isolate iterative retrieval alone.
5 Results
5.1 Overview
Table 2 summarizes performance across all datasets and settings. We highlight our key findings.
Performance degrades with complexityAll models exceed 92% Macro-F1 on FEVER (RAG) but drop to 52%–73%
F1 on MMLongBench and below 50% F1 on Error Detection. The widening gap between Accuracy and Macro-F1
on Error Detection indicates class-collapsed predictions. In the agentic setting, Gemma-4 31B achieves the highest
Accuracy (58.2%) on Error Detection while GPT 5.4-mini achieves the highest Macro-F1 (48.5%). This divergence
reflects GPT 5.4-mini’s tendency to overpredictPartially substantiate, which boosts recall on this rare class (4.8% of
instances) at the cost of overall accuracy.
Agentic gains are model-dependentExcept for GPT 5.4-mini, all models improve in the agentic setting on the two
more complex datasets: GPT-OSS 120B degrades significantly on FEVER ( ∆F1 = -5.1 ±0.6), with positive point
estimates on MMLongBench (+1.5 ±7.7) and Error Detection (+3.4 ±6.9) that are within noise. Qwen3.6-35B-A3B
degrades significantly on FEVER ( ∆F1 = -13.4 ±0.8), gains significantly on MMLongBench (+8.9 ±6.5), and shows a
non-significant point-estimate gain on Error Detection (+2.0 ±7.2). GPT-OSS 120B’s degradation on FEVER is caused
5

A Benchmark of RAG and Agentic Approaches for Claim Verification
by failed predictions: excluding them, it reaches 93.5% F1, slightly above its RAG result. For Qwen3.6-35B-A3B the
score remains at 81.2% F1 when failures are excluded, indicating a loss in verification quality rather than a robustness
problem. Gemma-4 31B gains +0.5 F1 on FEVER (±0.3, significant), with positive point estimates on MMLongBench
(+5.6 ±6.3) and Error Detection (+5.8 ±6.6) that are within the 95% CI of zero. In contrast, GPT 5.4-mini degrades
significantly from 92.9 to 88.3 F1 on FEVER ( ∆F1 = -4.6 ±0.7) and from 63.3 to 51.9 on MMLongBench ( ∆F1 =
-11.4±7.9), suggesting that its current agent interaction pattern is less effective for these datasets.
Formatting and tool-use errors conflate reasoning evaluationGPT-OSS 120B fails to produce a prediction for
∼11% of claims in the agentic setting across all three datasets, caused by repeated hallucination of non-existent
tool names that exhaust the retry limit (3 attempts). Qwen3.6-35B-A3B exhibits lower failure rates (2–3% on
MMLongBench and Error Detection) due to exceeding the maximum message limit. On FEVER, Qwen3.6-35B-A3B
produces occasional invalid labels at negligible rates ( <0.05%). Gemma-4 31B produces valid predictions for all
claims across all settings. These failures are model-specific in kind, not only in rate: tool-name hallucination and
message-limit exhaustion call for different countermeasures. A configuration tuned for one model therefore does not
transfer to another.
5.2 Resource Usage and Efficiency
Table 3 reports average input tokens, output tokens, and tool calls per claim across all datasets and settings. In the RAG
setting, input token counts are comparable across models ( ∼550–660), as they are largely determined by the retrieval
context. Output tokens, however, vary substantially: Qwen3.6-35B-A3B produces 15–20 ×more output tokens than
Gemma-4 31B even in the RAG setting (e.g., 1,881 vs. 89 on Error Detection), reflecting excessive verbosity without
corresponding performance gains.
In the agentic setting, differences amplify. Qwen3.6-35B-A3B consumes up to 61.5k input tokens and 9.9k output
tokens per claim on Error Detection—roughly 20 ×more than Gemma-4 31B (3.0k input, 173 output)—while achieving
substantially lower Macro-F1 (38.3 vs. 44.1). This is driven by a higher number of tool calls (7.8 vs. 3.2), many of
which appear to be redundant or poorly targeted. GPT-OSS 120B falls between the two extremes in token usage but,
like Qwen3.6-35B-A3B, converts additional computation into only modest performance gains. Gemma-4 31B emerges
as the most cost-effective model, achieving the highest Macro-F1 on FEVER and MMLongBench with the fewest
tokens and tool calls.
Table 4 reports cost-normalised performance (Macro-F1 per 1,000 total tokens). GPT 5.4-mini achieves the highest
efficiency on FEVER (149.4), while Gemma-4 31B dominates on MMLongBench (96.4) and Error Detection (53.0) in
the RAG setting. Across all datasets, the agentic setting is substantially less cost-efficient than RAG. In the agentic
setting, Gemma-4 31B is most efficient on FEVER (79.1), while GPT 5.4-mini’s low token usage makes it the most
efficient agentic model on MMLongBench (36.2) and Error Detection (26.8). Qwen3.6-35B-A3B is consistently the
least efficient in both settings, consuming up to 71k tokens per claim for the lowest Macro-F1 of any model.
Table 3: Average resource usage per claim (input tokens / output tokens / tool calls). Tool calls are only applicable in
the Agentic setting.
FEVER MMLongBench Error Detection
Model SettingIn Out Calls In Out Calls In Out Calls
GPT-OSS 120BRAG 594 167 – 599 307 – 660 338 –
Agentic 4,594 510 2.8 13,460 1,006 5.2 8,640 903 4.4
Gemma-4 31BRAG 593 62 – 610 89 – 629 89 –
Agentic 1,111 85 2.1 4,548 207 3.8 3,034 173 3.2
Qwen3.6-35B-A3BRAG 571 953 – 554 1,667 – 622 1,881 –
Agentic 6,175 2,476 3.1 45,479 6,470 6.8 61,536 9,914 7.8
GPT 5.4-miniRAG 531 91 – 536 181 – 597 196 –
Agentic 1,479 93 2.3 1,317 115 2.1 1,676 137 2.3
6

A Benchmark of RAG and Agentic Approaches for Claim Verification
Table 4: Cost-normalised performance: Macro-F1 per 1k total tokens (higher = more efficient).
F1 / 1k tokens
Model SettingFEVER MML ErrDet
GPT-OSS 120BRAG 121.9 74.6 35.7
Agentic 17.2 4.8 4.1
Gemma-4 31BRAG 143.796.4 53.0
Agentic 79.1 15.3 13.8
Qwen3.6-35B-A3BRAG 62.0 28.4 14.4
Agentic 9.4 1.4 0.5
GPT 5.4-miniRAG149.488.3 41.0
Agentic 56.2 36.2 26.8
5.3 Model Ranking
On Macro-F1, Gemma-4 31B performs best on FEVER (94.7%) and MMLongBench (73.0%) in the agentic setting,
while GPT 5.4-mini achieves the highest Macro-F1 on Error Detection (48.5%, Agentic) (though this is partially driven
by liberal over-prediction ofPartially substantiaterather than genuine identification of partial support). Considering
overall robustness, Gemma-4 31B remains the most consistent model: it is the only one whose point estimate improves
across all three datasets under the agentic setting without failed prediction attempts, though only the FEVER gain is
significant and the MMLongBench and Error Detection improvements are within the 95% CI of zero. GPT-OSS 120B
is competitive in RAG but systematically fails to produce predictions in the agentic setting.
GPT 5.4-mini uses the fewest tool calls across all datasets ( ∼2.1–2.3), with little variation by task complexity. By
contrast, the other three models adapt retrieval effort to task complexity (Gemma-4 31B: 2.1 calls on FEVER, 3.8 on
MMLongBench, 3.2 on Error Detection). Despite this minimal retrieval, GPT 5.4-mini achieves the best Macro-F1 on
Error Detection (Agentic), consistent with the hypothesis that selective, targeted evidence gathering can outperform
exhaustive retrieval. On the other hand, its lower scores on MMLongBench indicate this strategy does not generalize
across all tasks. Qwen3.6-35B-A3B has substantially higher token usage in both settings.
5.4 Comparison to Prior Work
[5] reported substantially higher Accuracy on the Error Detection dataset using a RAG setting where the source abstract
is directly provided as context. In our setup, models must retrieve evidence via Elasticsearch queries, adding retrieval as
a potential failure point. The performance gap between these configurations suggests that the source abstract provides
sufficient context for citation verification, and that supplying it directly avoids retrieval as a failure point. This is only
partly corroborated by our top- kablation (table 5): increasing retrieval depth from k=3 tok=5 on Error Detection
improves Macro-F1 by 5.0 points in the RAG setting ( ∆F1 = +5.0 ±5.0, 95% CI excludes 0), but performance remains
far below what is reported when the abstract is supplied directly. Distinguishing retrieval quality from evidence
interpretation would require the correct evidence to be known, which the Error Detection dataset does not annotate.
6 Discussion
Our results indicate that the difficulty of citation verification is not mainly one of retrieval volume: increasing retrieval
depth does not reliably improve class-balanced performance, and the models with the highest token usage are not the
ones that score best. Where the remaining difficulty lies, whether in the retrieved passages, in reading them, or in the
label decision, cannot be answered from our experiments. Separating these would require the correct evidence to be
known, and the Error Detection dataset, which is closest to real citation verification, provides no such annotation.
The agentic setting also shows differences between models that the RAG setting does not. These are differences in how
the models fail rather than in verification ability, and they require different countermeasures rather than a better prompt.
Message budgets, retry policies and output constraints therefore have to be set per model.
For practical use, end-to-end reliability deserves as much attention as verification accuracy. A system that answers nine
claims correctly and fails on the tenth is not equivalent to one that answers all ten slightly less accurately, especially
when the output informs editorial decisions.
7

A Benchmark of RAG and Agentic Approaches for Claim Verification
Overall, agentic retrieval outperforms standard RAG in the majority of the configurations we evaluate, but the advantage
is neither universal nor large: it depends on the dataset and the model, and several of the individual-cell improvements
we observe are within the 95% CI of zero. This has to be weighed against its cost: measured per token, standard RAG
is more efficient in every configuration we evaluate (Table 4). Furthermore, the additional freedom the agent is given
introduces failure modes that a single retrieval pass does not have, since every tool call is another opportunity to produce
an unusable output. We hypothesize that agentic retrieval is only worth the overhead if the verification task is hard
enough that a single retrieval pass is insufficient.
7 Conclusion and Future Work
We presented a comparative study of citation-grounded claim verification using standard RAG and agentic RAG
across three datasets and four LLMs. While all models perform strongly on FEVER, performance drops markedly on
MMLongBench and Error Detection, indicating that scientific citation verification remains challenging when evidence
is long, nuanced, and difficult to retrieve.
Across settings, agentic retrieval yields conditional rather than universal gains. Gemma-4 31B improves consistently,
GPT-OSS 120B and Qwen3.6-35B-A3B improve mainly on the more complex datasets, and GPT 5.4-mini degrades on
FEVER and MMLongBench while improving on Error Detection. Importantly, end-to-end quality depends not only on
reasoning accuracy but also on system robustness: tool-use and formatting failures materially affect overall outcomes in
the agentic setting.
Our ablation further suggests that retrieval depth alone is not the limiting factor on harder datasets, as its effect varies by
dataset and setting.
Overall, agentic retrieval outperforms standard RAG in the majority of the configurations we evaluate, but the advantage
is neither universal nor large. Weighted against its costs agentic retrieval is only worth the overhead when a single
retrieval pass is insufficient for the verification task.
Future work should prioritize citation-aware retrieval, stricter output and tool-use constraints, and model-specific agent
policies. For stronger end-to-end evaluation, the field needs specialized datasets with fully annotated scientific papers
and citation-span-level supervision. Such annotation would also make it possible to separate retrieval failure from
evidence interpretation. Datasets such as SemanticCite [ 10], which annotate citations with evidence snippets across
disciplines, provide a basis for the oracle-evidence experiments our current datasets do not support.
8 Limitations
Our study has several limitations. First, dataset availability is constrained: only one publicly available benchmark
directly targets scientific citation error detection, and missing or retracted PDFs reduce comparability with prior work.
Second, class imbalance in Error Detection means that high Macro-F1 can be influenced by overprediction of rare
classes (especiallyPartially substantiate), which may overstate practical robustness. Third, although prompts were
controlled across settings, they may not be individually optimal for every dataset-model pair; targeted prompt adaptation
could change absolute performance and relative model rankings. Fourth, the generated MMLongBench claims were
reviewed by a single author without a formal guideline, so no annotation agreement can be reported. Fifth, we evaluate
a single, minimal agentic architecture; agent designs developed specifically for verification may behave differently.
Finally, we cannot isolate the contribution of retrieval quality, as this would require the correct evidence to be known
and the Error Detection dataset provides no evidence annotation.
9 Ethics and Broader Impact
Automated citation verification carries an asymmetric risk. Wrongly confirming an unsupported citation leaves an error
in place, while wrongly flagging a valid one raises doubt about a specific author’s work. The accuracies reported here
are far below what unsupervised use would require, and we see such systems as a way to direct human attention to
citations worth checking rather than as a replacement for it.
Acknowledgment
This research has been partially funded by the Lamarr Institute for Machine Learning and Artificial Intelligence, which is
funded by the Federal Ministry of Research, Technology and Space (BMFTR) and the state of North Rhine-Westphalia.
8

A Benchmark of RAG and Agentic Approaches for Claim Verification
The authors used Claude (Anthropic) to assist with the development of data-analysis scripts and with language editing
of portions of the manuscript. All AI-assisted content was reviewed and verified by the authors.
References
[1]Nazar Shmatko, Alex Adam, and Paul Esau. GPTZero finds 100 new hallucinations in NeurIPS 2025 accepted
papers.https://gptzero.me/news/neurips/, 2026. Accessed 2026-05-11.
[2]Charles L. Cobb, Brandon Crumly, Pablo Montero-Zamora, Seth J. Schwartz, and Charles R. Martínez Jr. The
problem of miscitation in psychological science: Righting the ship.American Psychologist, 79(2):299–311, 2024.
doi:10.1037/amp0001138.
[3]Ashok Agarwal, Mohamed Arafa, Tomer Avidor-Reiss, Taha Abo-Almagd Abdel-Meguid Hamoda, and Rupin
Shah. Citation errors in scientific research and publications: Causes, consequences, and remedies.World
Journal Men’s Health, 41(3):461–465, 2023. ISSN 2287-4208. doi:10.5534/wjmh.230001. URL https:
//doi.org/10.5534/wjmh.230001.
[4]Liangming Pan, Xiaobao Wu, Xinyuan Lu, Anh Tuan Luu, William Yang Wang, Min-Yen Kan, and Preslav
Nakov. Fact-checking complex claims with program-guided reasoning. In Anna Rogers, Jordan Boyd-Graber, and
Naoaki Okazaki, editors,Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics
(Volume 1: Long Papers), pages 6981–7004, Toronto, Canada, 2023. Association for Computational Linguistics.
doi:10.18653/v1/2023.acl-long.386. URLhttps://aclanthology.org/2023.acl-long.386/.
[5]Tianmai M. Zhang and Neil F. Abernethy. Detecting reference errors in scientific literature with large language
models, 2024. URLhttp://arxiv.org/abs/2411.06101. arXiv:2411.06101 [cs].
[6]Kun Chen, Qingchao Kong, Zhao Feifei, and Wenji Mao. APEX-searcher: Augmenting LLMs’ search capabilities
through agentic planning and execution, 2026. URLhttps://arxiv.org/abs/2603.13853.
[7]Alphaeus Dmonte, Roland Oruche, Marcos Zampieri, Prasad Calyam, and Isabelle Augenstein. Claim veri-
fication in the age of large language models: A survey, 2025. URL http://arxiv.org/abs/2408.14317 .
arXiv:2408.14317 [cs].
[8]Bei Huang, Yingyi Zhang, Shenghao Huang, and Chengzhi Zhang. Detection and interpretability analysis of
quotation errors by large language models.The Electronic Library, 44(4):876–893, 2026. ISSN 0264-0473.
doi:10.1108/EL-11-2025-0464. URLhttps://doi.org/10.1108/EL-11-2025-0464.
[9]Xingyu Deng, Xi Wang, and Mark Stevenson. The next phase of scientific fact-checking: Advanced evidence
retrieval from complex structured academic papers. InProceedings of the 2025 International ACM SIGIR
Conference on Innovative Concepts and Theories in Information Retrieval (ICTIR), pages 436–448, 2025.
doi:10.1145/3731120.3744614. URLhttp://arxiv.org/abs/2506.20844. arXiv:2506.20844 [cs].
[10] Sebastian Haan. SemanticCite: Citation verification with AI-powered full-text analysis and evidence-based
reasoning.arXiv.org, 2025. doi:10.48550/arXiv.2511.16198. URLhttps://arxiv.org/abs/2511.16198.
[11] Guiseppe Fenza, Domenico Furno, Vincenzo Loia, and Pio Pasquale Trotta. Multi-LLM agents architecture
for claim verification. InCEUR Workshop Proceedings, volume 3962, 2025. URL https://ceur-ws.org/
Vol-3962/paper20.pdf.
[12] Neset Tan, Minghao Li, and Mark Gahegan. SciTrue: Evidence-grounded claim verification in science. In
Proceedings of the 19th Conference of the European Chapter of the Association for Computational Linguistics
(Volume 3: System Demonstrations), pages 397–406, Rabat, Marocco, 2026. Association for Computational
Linguistics. doi:10.18653/v1/2026.eacl-demo.27. URLhttps://aclanthology.org/2026.eacl-demo.27.
[13] Mengze Hong, Di Jiang, Chen Jason Zhang, Zichang Guo, Yawen Li, Jun Chen, Shaobo Cui, and Zhiyang Su.
CiteLLM: An agentic platform for trustworthy scientific reference discovery, 2026. URL http://arxiv.org/
abs/2602.23075. arXiv:2602.23075 [cs].
[14] Manju Vallayil, Parma Nand, Wei Qi Yan, and Héctor Allende-Cid. Explainability of automated fact ver-
ification systems: A comprehensive review.Applied Sciences, 13(12608):12608, 2023. ISSN 2076-3417.
doi:10.3390/app132312608. URLhttps://www.mdpi.com/2076-3417/13/23/12608.
[15] Aditi Singh, Abul Ehtesham, Saket Kumar, Tala Talaei Khoei, and Athanasios V . Vasilakos. Agentic retrieval-
augmented generation: A survey on agentic RAG, 2025.
[16] Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, and Yuan Cao. ReAct:
Synergizing reasoning and acting in language models, 2022.
9

A Benchmark of RAG and Agentic Approaches for Claim Verification
[17] Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot, and Ashish Sabharwal. Interleaving retrieval with
chain-of-thought reasoning for knowledge-intensive multi-step questions. InProceedings of the 61st Annual
Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 10014–10037, Toronto,
Canada, 2023. Association for Computational Linguistics. doi:10.18653/v1/2023.acl-long.557.
[18] Akari Asai, Zeqiu Wu, Yizhong Wang, Avirup Sil, and Hannaneh Hajishirzi. Self-RAG: Learning to retrieve,
generate, and critique through self-reflection, 2023.
[19] James Thorne, Andreas Vlachos, Christos Christodoulopoulos, and Arpit Mittal. FEVER: a large-scale dataset
for fact extraction and VERification. InProceedings of the 2018 Conference of the North American Chapter of
the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long Papers), pages
809–819, 2018. doi:10.18653/v1/n18-1074.
[20] Yubo Ma, Yuhang Zang, Liangyu Chen, Meiqi Chen, Yizhu Jiao, Xinze Li, Xinyuan Lu, Ziyu Liu, Yan Ma, Xiaoyi
Dong, et al. MMLongBench-Doc: Benchmarking long-context document understanding with visualizations, 2024.
URLhttps://arxiv.org/abs/2407.01523.
[21] Qwen Team. Qwen3-Coder-Next technical report. Technical report. URL https://github.com/QwenLM/
Qwen3-Coder/blob/main/qwen3_coder_next_tech_report.pdf. Accessed: 2026-02-03.
[22] OpenAI, Sandhini Agarwal, et al. gpt-oss-120b & gpt-oss-20b model card.arXiv preprint arXiv:2508.10925,
2025. URLhttps://arxiv.org/abs/2508.10925.
[23] Google DeepMind. Gemma 4: Our most capable open models to date. https://blog.google/
innovation-and-ai/technology/developers-tools/gemma-4/, 2026. Accessed: 2026-05-06.
[24] Qwen Team. Qwen3.6-35B-A3B: Agentic coding power, now open to all, April 2026. URL https://qwen.ai/
blog?id=qwen3.6-35b-a3b.
A Retrieval Depth Ablation
We investigate the effect of increasing retrieval depth from k=3 tok=5 for Gemma-4 31B on the two more complex
datasets (Table 5). The effect depends on both dataset and setting. On MMLongBench, additional context benefits the
agentic setting significantly ( ∆F1 = +3.5 ±3.4) while RAG does not ( ∆F1 = +0.6 ±4.5, within the 95% CI of zero),
suggesting that the agent can selectively leverage relevant information from a larger evidence pool. On Error Detection
the pattern is reversed: RAG improves significantly by +5.0 F1 (±5.0), while the agentic setting remains essentially
unchanged ( ∆F1≈0, 95% CI ±8.4). In both datasets the agent issues fewer tool calls when each call returns more
passages (2.7 vs. 3.2 on Error Detection, 3.3 vs. 3.8 on MMLongBench), substituting additional context for additional
retrieval steps. Overall, increasing retrieval depth yields inconsistent gains across datasets and settings, and even the
largest improvement leaves performance far below that on FEVER.
Table 5: Effect of retrieval depth (top- k) on Gemma-4 31B. Accuracy / Macro-F1 (%). Values after ±are the half-width
of the 95% bootstrap CI for Macro-F1.
Setting
Dataset top-kRAG Agentic
MMLongBenchk= 368.7 / 67.4±7.5 73.5 / 73.0±6.9
k= 568.7 /68.0±7.576.5 / 76.5±6.6
Error Detectionk= 351.0 / 38.0±6.158.2 / 44.1±8.7
k= 554.3 / 43.0±6.5 57.7 / 43.7±8.1
B Reasoning Ablation for GPT 5.4-mini
An ablation on reasoning levels (table 6) reveals that increased reasoning is counterproductive for GPT 5.4-mini
on Error Detection: performance decreases from no reasoning to xHigh reasoning. Claims in this dataset are real
sentences from scientific papers that often contain authorial additions alongside the cited content. With higher reasoning,
GPT 5.4-mini increasingly verifies the entire sentence—including parts not attributed to the citation—against the
source, leading to systematic over-prediction ofPartially substantiate. Other models handle this scope distinction more
robustly, suggesting that GPT 5.4-mini’s reasoning disproportionately amplifies a holistic verification strategy rather
than focusing on the cited portion. This behaviour is also expensive: average output length grows from 79 tokens
without reasoning to 2,923 tokens at the xHigh level, a factor of 37 for no gain in either metric.
10

A Benchmark of RAG and Agentic Approaches for Claim Verification
Table 6: Effect of reasoning level on GPT 5.4-mini (Error Detection, RAG setting). Output tokens are averaged per
claim.
Reasoning Level Acc (%) Macro-F1 (%) Out tokens
None53.4 44.679
Low 43.8 32.5 196
Medium 43.3 31.6 356
xHigh 41.6 32.7 2,923
C Implementation Details
C.0.1 MMLongBench claim examples
table 7 gives some examples of generated claims from the MMLongBench dataset, generated with the prompt C.2.
C.1 Prompt Template
The base of the prompt instructing the task is the same for the RAG and agentic setting. Only the last part is setting-
dependent. For the MMLongBench and Scientific Error Detection datasets the label explanation from the prompt
template of [5] was used.
C.1.1 Base
MMLongBench and Scientific Error Detection
### GOAL
Judge the citation quality .
### PROCESS
Given a claim and an abstract determine if the claim is covered by the provided
source . Possible labels are " Fully substantiate ", " Partially substantiate " or
" Unsubstantiate ".
" Fully substantiate ": The reference article fully
substantiates the relevant part of the statement
from the present article .
" Partially substantiate ": According to the reference article , there is a minor
error in the statement
but the error does not invalidate the purpose of the
statement .
" Unsubstantiate ": The reference part does not
substantiate any part of the statement . This could
be because the statement is contradictory to ,
unrelated to , or simply missing from the reference
article .
FEVER
### GOAL
Judge the citation quality .
### PROCESS
Given a claim and an abstract determine if the claim is covered by the provided
source . Possible labels are " SUPPORTS ", " REFUTES " or "NOT ENOUGH INFO ".
" SUPPORTS ": The reference article fully substantiates the relevant part of the
statement from the present article .
" REFUTES ": The reference article contradicts the statement .
"NOT ENOUGH INFO ": the statement is unrelated to , or simply missing from the
reference article .
11

A Benchmark of RAG and Agentic Approaches for Claim Verification
C.1.2 Agentic Instructions
If the abstract does not contain enough information use the tool to search for
relevant information in the document . Be as specific as possible in your search
query and only use it if you think the abstract does not contain enough
information to verify the claim .
Be efficient : Use as little tool calls as possible .
ONLY use the provided information to judge the claim , nothing else !
C.1.3 RAG Instructions
ONLY use the provided information to judge the claim , nothing else !
### OUTPUT
JSON only with the keys label and reason
C.2 MMLongBench claim generation prompts
SYSTEM PROMPT :
You generate one correct and one incorrect claim from a question and answer pair .
The claims should be structured as if they come from a scientific paper that is
cited with the citation identifier [A]. The correct claim must be factually
supported by the answer , while the incorrect claim should be plausible but not
supported or contradicted by the answer . Do not use any information that is not
contained in the question and answer .
Return JSON only .
USER PROMPT TEMPLATE :
Question : { question }
Answer : { answer }
Generate :
1) one factually correct claim supported by the answer
2) one plausible but factually incorrect claim contradicted by or unsupported by
the answer
Return ONLY a JSON object with keys :
- correct_claim
- wrong_claim
D Agent
We used Pydantic AI agents for the implementation with the ‘exhaustive’ end strategy, 3 retries for tool calls and output
validation and a maximum of 50 messages per agent run.
12

A Benchmark of RAG and Agentic Approaches for Claim Verification
Table 7: Examples of original questions and answers from the MMLongBench datasets together with the generated
claims.
SourceQuestion Answer Correct claim Incorrect claim
2310.05634v2.pdfFrom the paper, which
temperature gives
ChatGPT the highest
alignment score?0.1 According to [A],
ChatGPT achieves its
highest alignment score
at a temperature of 0.1.According to [A],
ChatGPT achieves its
highest alignment score
at a temperature of 0.7.
2310.05634v2.pdf According to the authors’
definition of conscious
incompetence, when can
a sentence map to both
[NA] and a list of
sub-graph knowledge?If it can be partially
verified by the
knowledge graph GAccording to the authors’
definition of conscious
incompetence, a
sentence can map to both
[NA] and a list of
sub-graph knowledge
when it can be partially
verified by the
knowledge graphG[A].According to the authors’
definition of conscious
incompetence, a sentence
maps to both [NA] and a
list of sub-graph
knowledge only when it
is fully verifiable by the
knowledge graphG[A].
2311.16502v3.pdfTell me all the subfields
in Energy & Power
subject for this dataset.[’Thermodynamics’,
’Heat Transfer’,
’Fluid Mechanics’]The Energy & Power
subject in this dataset
includes the subfields
Thermodynamics, Heat
Transfer, and Fluid
Mechanics [A].The Energy & Power
subject in this dataset
includes the subfield
Renewable Energy
Systems [A].
2303.05039v2.pdfHow many items in total
of Shopee related
datasets in the paper?
Please write the answer
in int format.Not answerable The paper does not
specify the total number
of Shopee-related
datasets included [A].The paper explicitly lists
three Shopee-related
datasets: Shopee-Item,
Shopee-Review, and
Shopee-User [A].
13