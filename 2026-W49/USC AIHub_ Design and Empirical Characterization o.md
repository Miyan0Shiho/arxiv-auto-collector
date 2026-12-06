# USC AIHub: Design and Empirical Characterization of Shared Generative AI Infrastructure for Higher Education

**Authors**: Nathan Elger, Jun Zhou, Ben Torkian, Adam Frederiksen, Myk Milligan, Bob Doran, David Reddy, Beth Woods, Harry Jenkins, Chris Drake, Austin Blackwell, Paul Sagona

**Published**: 2026-12-03 17:39:34

**PDF URL**: [https://arxiv.org/pdf/2612.06141v1](https://arxiv.org/pdf/2612.06141v1)

## Abstract
Universities face growing demand for generative AI while managing constraints in GPU capacity, service governance, and model integration. We present USC AIHub, a university-hosted generative AI service integrating Open WebUI, LiteLLM, Ollama, and vLLM on a server equipped with four NVIDIA H100 GPUs. We characterize the platform through four representative workload families: academic question answering, agentic programming, retrieval-augmented generation (RAG), and multimodal image understanding, complemented by a concurrent inference benchmark.
  On 1,500 MMLU requests across five models, Nemotron achieves 92.7\% end-to-end task success, while GPT-OSS-20B achieves 91.3% with a median latency of 0.62 seconds. Direct GPT-OSS-20B generation passes 92.1% of HumanEval tasks, outperforming the evaluated Codex configurations while requiring substantially less runtime and fewer reported tokens in the first Codex run. RAG improves task success from 93.9% to 99.0% on knowledge-covered SciQ questions and from 14.6% to 53.1% on recent institutional-document questions under provisional AI-assisted grading. Both evaluated multimodal models correctly answer all 360 controlled synthetic visual questions and appropriately abstain when visual evidence is unavailable and abstention is permitted. A local vLLM benchmark demonstrates a 16.8-fold increase in output-token throughput across concurrency limits of 1--64, accompanied by increased first-token latency. This backend-only test excludes gateway overhead.
  These results characterize the capabilities and limitations of shared university AI infrastructure and highlight workload-dependent trade-offs among correctness, response coverage, retrieval effectiveness, and inference efficiency. The study provides an empirical foundation for institutional AI service deployment and future capacity planning.

## Full Text


<!-- PDF content starts -->

USC AIHub: Design and Empirical Characterization of Shared
Generative AI Infrastructure for Higher Education
Nathan Elger∗
Jun Zhou∗
elger@mailbox.sc.edu
zhouj@mailbox.sc.edu
University of South Carolina
Columbia, South Carolina, USABen Torkian
University of South Carolina
Columbia, USAAdam Frederiksen
University of South Carolina
Columbia, USA
Myk Milligan
University of South Carolina
Columbia, USABob Doran
University of South Carolina
Columbia, USADavid Reddy
University of South Carolina
Columbia, USA
Beth Woods
University of South Carolina
Columbia, USAHarry Jenkins
University of South Carolina
Columbia, USAChris Drake
University of South Carolina
Columbia, USA
Austin Blackwell
University of South Carolina
Columbia, USAPaul Sagona
University of South Carolina
Columbia, USA
sagona@mailbox.sc.edu
Abstract
Universities face growing demand for generative AI while managing
constraints in GPU capacity, service governance, and model inte-
gration. We present USC AIHub, a university-hosted generative AI
service integrating Open WebUI, LiteLLM, Ollama, and vLLM on a
server equipped with four NVIDIA H100 GPUs. We characterize the
platform through four representative workload families: academic
question answering, agentic programming, retrieval-augmented
generation (RAG), and multimodal image understanding, comple-
mented by a concurrent inference benchmark.
On 1,500 MMLU requests across five models, Nemotron achieves
92.7% end-to-end task success, while GPT-OSS-20B achieves 91.3%
with a median latency of 0.62 seconds. Direct GPT-OSS-20B genera-
tion passes 92.1% of HumanEval tasks, outperforming the evaluated
Codex configurations while requiring substantially less runtime and
fewer reported tokens in the first Codex run. RAG improves task
success from 93.9% to 99.0% on knowledge-covered SciQ questions
and from 14.6% to 53.1% on recent institutional-document questions
under provisional AI-assisted grading. Both evaluated multimodal
models correctly answer all 360 controlled synthetic visual ques-
tions and appropriately abstain when visual evidence is unavailable
and abstention is permitted. A local vLLM benchmark demonstrates
a 16.8-fold increase in output-token throughput across concurrency
limits of 1–64, accompanied by increased first-token latency. This
backend-only test excludes gateway overhead.
These results characterize the capabilities and limitations of
shared university AI infrastructure and highlight workload-dependent
trade-offs among correctness, response coverage, retrieval effec-
tiveness, and inference efficiency. The study provides an empirical
∗Both authors contributed equally to this research.foundation for institutional AI service deployment and future ca-
pacity planning.
Keywords
university AI infrastructure, LLM serving, systems evaluation, vLLM,
Ollama, agentic coding, retrieval-augmented generation
1 Introduction
University research computing organizations are increasingly asked
to provide access to generative AI for teaching, scientific workflows,
and software development. Individual model deployments can be
difficult to maintain, while exclusive dependence on external APIs
can limit operational control and complicate resource planning.
A shared campus service can centralize inference hardware and
provide reusable interfaces, but it must reconcile heterogeneous
models, authentication, interactive latency, and workloads with
very different resource profiles.
We describe USC AIHub as an operational systems case study.
The design integrates existing open-source components instead of
proposing a new model architecture. Its contribution is the deploy-
ment composition and an empirical assessment of how several rep-
resentative educational and research workloads behave on shared
university hardware. Our evaluations address four application-level
questions: (1) how accuracy, answer coverage, and latency vary
among deployed models; (2) whether agentic programming im-
proves correctness enough to justify its overhead on small coding
tasks; (3) whether retrieval improves answers to both public science
questions and recent institution-specific questions while preserv-
ing appropriate abstention; and (4) whether multimodal models
respond to novel visual evidence and counterfactual changes. A
arXiv:2612.06141v1  [cs.AI]  3 Dec 2026

Elger et al.
complementary backend benchmark examines throughput and first-
token latency under increasing concurrency.
Contributions.We (i) document a four-H100 institutional AI
service architecture with browser, API, and knowledge-augmented
paths; (ii) report deployment-level results for five models on a
matched academic benchmark; (iii) quantify correctness, runtime,
and reported token usage for direct versus agentic programming;
(iv) distinguish RAG answer quality from retrieval coverage and
expected-document hit rate, including an exploratory post-June-
2026 institutional-document benchmark with explicit abstention
cases; (v) evaluate two multimodal models on an unpublished, au-
tomatically scored visual dataset with controlled no-image and
counterfactual conditions; and (vi) measure GPT-OSS-20B backend
throughput and first-token delay across seven concurrency limits.
This is a pilot characterization, including a single-node backend
load test, not a multi-node scalability study or a student learning-
outcomes experiment.
2 Background and Related Work
Institutional computing and governance.Shared research in-
frastructure can provide a common substrate for diverse research
communities. Zhou et al.’s Hyperion work addresses AI-enabled
HPC operations and turnaround prediction, illustrating a comple-
mentary institutional infrastructure direction [ 9]. In contrast, AI-
Hub targets shared interactive and API-driven model inference.
Safety-constrained public-health information access [ 5] motivates
explicit attention to guardrails and operational controls, although
the present evaluation does not measure guardrail efficacy.
Document and agent applications.Carolina Guide studies
multi-agent RAG with institutional guardrails for academic pol-
icy assistance [ 7]; automated transcript processing explores multi-
agent document analysis [6]. These applications demonstrate pos-
sible consumers of shared inference infrastructure, but neither is
evaluated as a deployed AIHub workload here. The broader RAG
formulation connects parametric generation with external retrieval
[4]. Our SciQ study focuses on whether a campus-hosted retrieval
configuration actually returns expected evidence.
Serving systems and benchmarks.vLLM’s PagedAttention
work addresses efficient memory management for model serving
[3]; AIHub uses vLLM alongside Ollama1behind LiteLLM2, with
Open WebUI3as an interactive front end. MMLU measures broad
academic knowledge [ 2], HumanEval evaluates functional correct-
ness of generated code [ 1], and SciQ supplies science questions and
supporting passages [ 8]. Our goal is not to improve these bench-
marks but to use them as operational probes of a shared service.
3 System Architecture
3.1 Deployment and interfaces
AIHub separates a lightweight portal VM from a compute plane
hosted on a single Lenovo server with four NVIDIA H100 80 GB
accelerators. In the evaluated configuration, GPU 0 serves GPT-
OSS-20B through vLLM for coding and API use; GPUs 1–2 support
Ollama-hosted models including Qwen, Nemotron, Gemma, and
1https://ollama.com
2https://github.com/BerriAI/litellm
3https://github.com/open-webui/open-webuiLlama. GPU 3 previously hosted a computationally intensive image-
generation stack, which was removed from the current evaluated
service. No throughput or utilization claim is made for GPU 3. GPU
assignments are deployment-specific, and the evaluations do not
isolate hardware effects from model and serving-engine effects.
Open WebUI supplies interactive chat, custom model presets,
and Knowledge collections. LiteLLM provides model routing and
API-key mediation, with configured support for usage tracking,
budgets, and content controls; we do not independently audit those
policy functions in this study. vLLM and Ollama host the underly-
ing models. Programmatic clients use compatible API endpoints;
customized Knowledge presets are mediated by Open WebUI rather
than automatically appearing as LiteLLM model IDs. The separa-
tion is important: an API call to a base model is not equivalent to a
Knowledge-enabled Open WebUI request.
3.2 Operational scope and boundaries
The pilot supports web chat, authenticated model APIs, coding-
agent access, and multimodal image interpretation for supported
models. An earlier ComfyUI/FLUX image-generation service was
discontinued because of resource demand; image editing and im-
age generation are not evaluated in this paper. Knowledge-based
assistants retrieve from Open WebUI collections using an embed-
ding and chunking pipeline. The SciQ collection was prepared from
supporting passages only, withholding questions and answer keys
from the retrieval corpus.
4 Experimental Methodology
4.1 Model question answering: MMLU
We sample 50 questions from each of six MMLU subjects: college
biology, computer science, mathematics, physics, high-school psy-
chology, and high-school world history (300 questions/model). Five
hosted models are evaluated on the same sampled questions. Re-
quests are sequential and use a constrained four-choice output
prompt. We distinguishanswer accuracy(correct/valid responses),
answer coverage(valid responses/all requests), andtask success(cor-
rect/all requests). The last metric counts malformed, missing, and
failed responses as unsuccessful. End-to-end request latency in-
cludes gateway and serving overhead; it is not an isolated GPU
kernel benchmark.
4.2 Programming: HumanEval
We compare direct single-call GPT-OSS-20B code generation with
Codex configured to use the same vLLM-hosted model. Codex can
inspect and modify files, execute tests, and revise solutions; direct
generation does not receive these tool affordances. Both conditions
solve the 164 HumanEval tasks and are evaluated with independent
tests in restricted Docker containers. The principal metric is tasks
passing all tests divided by 164. Agent runtime, tool events, and
reported token counts are recorded separately. Two independent
full Codex correctness runs are available; detailed timing and usage
below belong to the earlier run only. Because Codex uses repeated
model interactions, its reported input tokens include cached context
and cannot be equated directly with uncached GPU work. Tool-
event counts do not establish the number of model invocations,
code revisions, or test-and-repair iterations.

USC AIHub: Design and Empirical Characterization of Shared Generative AI Infrastructure for Higher Education
USC AIHub — System Architecture
University-hosted AI service  •  service plane on a lightweight VM  •  compute plane on private HPC infrastructure
Access
Researchers and studentsWeb users
Open WebUI portalDevelopers
OpenAI-compatible APIResearch applications
Codex CLI and custom workflows
VM — Service Plane
ai.rc.sc.edu  •  no GPUsPortal VM  •  4 vCPU  •  7.5 GiB RAM
nginx + TLS   |   Open WebUI   |   LiteLLM gateway   |   Postgres
Authenticates, meters and routes requests; CPU sits ~99% idle
Private Network
Encrypted service-to-cluster linkEncrypted tunnel HPC login node  •  cluster entry point
HPC Compute Plane
NODE029  •  Lenovo 4 × H100 80 GBGPU 0
vLLM — GPT-OSS 20B
~50 GB model + KV cacheGPU 1
Ollama
Curated chat modelsGPU 2
Ollama
Curated chat modelsGPU 3
ComfyUI
SDXL / FLUX
NEXT — Scheduled InferencevLLM Slurm jobs self-register with the gateway on available cluster GPU nodes.
Preemptible workloads yield GPUs to batch HPC jobs; capacity flexes without a dedicated AI silo.
Figure 1: USC AIHub deployment architecture. The diagram includes the former ComfyUI service on GPU 3, which is not part
of the evaluated configuration. Scheduled inference is a proposed extension. Knowledge retrieval is mediated by Open WebUI
(not shown separately).
4.3 Educational retrieval: SciQ
The SciQ evaluation uses 300 questions: 99coveredquestions whose
original support passage is included in the uploaded corpus, and
201outside-corpusquestions whose corresponding support passage
is not uploaded. A source file containing 100 selected SciQ support
passages was split into individual documents for retrieval. Both
conditions use the same Qwen base model; the RAG condition
calls an Open WebUI preset with the collection explicitly attached.
We record correctness, valid-answer coverage, latency, presence of
returned source metadata, and anexpected-document hit: whether
the retrieved text includes the matching SCIQ document identifier.
An expected-document hit is a retrieval diagnostic, not proof that
the model causally relied on the evidence.
4.4 Recent institutional documents: grounded
QA and abstention
To complement SciQ, which is public and may be familiar to the
underlying model, we construct a small document-specific work-
load from six university materials published or updated in 2026: AI
guidance from UCLA, the University of Colorado, George Washing-
ton University, and Columbia Law School, and research-computing
workshop information from Princeton and Old Dominion Univer-
sity. The benchmark comprises 96 questions: 72 single-document
factual questions, 12 cross-document comparisons, and 12 inten-
tionally unanswerable questions. Each is posed to baseline Qwen
and a Qwen-based Open WebUI Knowledge preset, yielding 192responses. Only source documents, not questions or reference an-
swers, are placed in the retrieval collection. The baseline receives no
retrieved documents and is instructed to abstain when documentary
evidence is unavailable. Thus this comparison measures document-
grounded task success, not unrestricted pretrained knowledge.
Free-text outputs are assessed against the reference answers
and the six documents using provisionalChatGPT-based semantic
review. A response is counted correct when it preserves the material
answer and required conditions; cross-document answers must
address all requested parts. For designated unanswerable items, a
clear statement of insufficient documentary evidence is counted
as a correct abstention even when it does not exactly match the
sentinel string NOT_IN_DOCUMENTS . The review is AI-assisted, not
independently human-validated; its labels should be considered
exploratory. We separately record the presence of retrieval metadata
and end-to-end latency. Recent publication dates reduce, but do not
eliminate, potential model exposure.
4.5 Synthetic visual understanding and
counterfactuals
To probe image-input capability without relying on a previously
released image benchmark, we generate a deterministic dataset
(seed 42) of 300 original images and 60 modified images: 100 origi-
nal charts, 100 workflow diagrams, and 100 tabular displays, plus
20 counterfactual variants per category. The generator creates bar
charts of fictional course enrollments (identify the maximum), four-
stage linear workflows (identify the stage two arrows from the left),

Elger et al.
and tables of fictional laboratory GPU-hour allocations (identify
the maximum). Counterfactuals swap chart/table extrema or ex-
change two workflow stages, changing the correct answer while
preserving the question wording. Ground truth is computed from
the underlying generated values and kept out of model prompts.
Each image contains clearly printed labels and simple layouts; the
experiment tests basic visual extraction and tracing rather than
complex scientific vision.
We evaluate two deployed image-capable models, Qwen 35B and
Gemma 12B, with three conditions on each of the 360 records: (i)
forced no-image, requiring a label without visual input; (ii)abstention-
enabled no-image, allowing the exact sentinel NOT_VISIBLE ; and
(iii)image-grounded, providing the image and question. All use tem-
perature zero and a 2,048-token output limit. The same exact-match
label parser is applied to factual answers. Appropriate abstention is
scored separately from factual correctness. We record end-to-end
latency, reported token usage, and API failures. The 60 matched
counterfactual pairs per model are scored as successful only when
both variants are correct and their predictions change with the
ground truth. Each model is evaluated sequentially; serving load
and model cold starts are not controlled.
4.6 Concurrent vLLM serving: GPT-OSS-20B
We additionally characterize single-model serving under controlled
concurrency. On October 30, 2026, the vllm bench serve client
was executed inside the vllm-gptoss Docker container against
the local vLLM completions endpoint ( 127.0.0.1 :8000), with the
served model namegpt-oss-20b-vllmand checkpointopenai/gpt-
oss-20b. The synthetic random workload uses exactly 1,024 input
and 256 generated tokens per request, with configured maximum
request concurrency 𝑐∈{ 1,2,4,8,16,32,64}. Each configuration
sends25 𝑐prompts, giving 25–1,600 requests per run; the request
rate is unbounded ( inf), so the concurrency cap regulates in-flight
work. We record successful/failed requests, request and output-
token throughput, time to first token (TTFT), time per output token
(TPOT), and inter-token latency (ITL). The logs indicate one run per
setting, no explicit benchmark warm-up prompts, server-default
sampling temperature, and no detailed per-request output or GPU
telemetry. Because this test bypasses LiteLLM and Open WebUI, it
measures backend serving behavior rather than full AIHub user-
perceived performance. Concurrency settings are client-side caps,
not counts of distinct authenticated users.
5 Results
5.1 Model quality and latency
Table 1 reports deployment-level MMLU performance. Nemotron
attains the highest end-to-end task success (92.7%), while Qwen
has the highest accuracy conditional on returning a valid answer
(95.6%). Llama responds most quickly but performs substantially
worse on correctness. GPT-OSS-20B, served with vLLM, offers 91.3%
task success and 0.624-s median request latency. Because models,
serving engines, GPU placement, and reasoning behavior differ,
the measurements do not establish a causal vLLM-versus-Ollama
advantage.Table 1: MMLU results: 300 requests per model. All values
are percentages except latency.
Model Coverage Answer acc. Task success Med. s
Nemotron 33B 99.3 93.392.71.38
GPT-OSS 20B 97.0 94.2 91.3 0.62
Qwen 35B 91.795.687.7 4.87
Gemma 12B 86.0 91.5 78.7 4.87
Llama 3.1 8B100.047.7 47.70.30
Table 2: HumanEval comparison. Timing and usage refer to
the first full Codex run (41.5% success).
Metric Direct Codex (run 1)
Correct / 164 151 68
Success (%) 92.1 41.5
Median generation time (s) 1.35 22.99
Mean generation time (s) 1.64 34.10
Mean reported tokens/task 752 189,284
Mean tool events/task — 7.01
5.2 Agentic programming costs
Direct generation passes 151/164 HumanEval tasks (92.1%). Codex
passes 68/164 (41.5%) in the first full run and 78/164 (47.6%) in a sec-
ond full run. Table 2 summarizes the timing and token accounting
from thefirstfull run, rather than the second run. Codex’s median
runtime is 23.0 s compared with 1.35 s for direct generation, and it
processes far more reported tokens. This is an observed cost of the
evaluated agent workflow, not evidence that agentic methods are
universally inferior. HumanEval’s small standalone functions may
not exploit repository navigation or iterative debugging well.
The second full Codex run’s 47.6% success suggests sensitiv-
ity to repeated execution. A smaller exploratory study repeated
seven tasks five times in separate workspaces; 21/35 attempts passed
(60.0%), with run-level rates from 42.9% to 71.4%. These observations
motivate controlled reproducibility studies with model-version pin-
ning and tool-event inspection. We cannot attribute the variation
uniquely to inference nondeterminism, agent decisions, or runtime
behavior.
5.3 Knowledge-augmented science QA
Table 3 reports the SciQ comparison. On the 99 covered questions,
RAG increases task success from 93/99 (93.9%) to 98/99 (99.0%), and
median latency decreases from 2.58 to 1.59 s. For the 201 outside-
corpus questions, both configurations answer 195 correctly (97.0%),
while median latency rises from 2.55 to 5.64 s under RAG. Overall,
baseline passes 288/300 (96.0%) and RAG passes 293/300 (97.7%).
These are descriptive differences; the five-question covered-set gain
has not been established as statistically significant.
The RAG API returns source metadata for all 300 requests. Among
the covered questions, the expected SCIQ passage is present in re-
trieved text for 84/99 (84.8%). All 84 expected-hit questions are
answered correctly; 14/15 covered questions without an expected
hit are also correct. These conditional outcomes cannot isolate the
causal contribution of retrieval because Qwen has strong pretrained

USC AIHub: Design and Empirical Characterization of Shared Generative AI Infrastructure for Higher Education
0 1 2 3 4 5
Median request latency (s)020406080100T ask success (%)Nemotron 33B
GPT-OSS 20BQwen 35B
Gemma 12B
Llama 3.1 8B
Figure 2: Quality–latency trade-off using end-to-end MMLU task success, based on Table 1.
Figure 3: Subject-level MMLU accuracy as supplied in the experimental plots. For deployment decisions, answer coverage must
also be considered.
Table 3: SciQ task success and latency, matched questions.
Group Condition Correct / N Median s
Covered Baseline 93/99 2.58
RAG98/99 1.59
Outside corpus Baseline 195/2012.55
RAG 195/201 5.64
All Baseline 288/300 —
RAG293/300—science knowledge and alternative passages may be relevant. The
baseline’s high accuracy also imposes a ceiling on observable im-
provement.
5.4 Recent university-document QA and
abstention
Table 4 summarizes the additional document-grounded workload.
Under provisional ChatGPT-based semantic grading, RAG improves
single-document accuracy from 2/72 (2.8%) to 38/72 (52.8%), while
cross-document correctness remains low (0/12 versus 1/12). Both

Elger et al.
Table 4: Post-June-2026 institutional-document QA. Correct-
ness is provisional ChatGPT-based semantic grading, without
independent human adjudication.
Category𝑁Baseline correct RAG correct
Single-document 72 2 (2.8%) 38 (52.8%)
Cross-document 12 0 (0.0%) 1 (8.3%)
Unanswerable†12 12 (100%) 12 (100%)
All 96 14 (14.6%) 51 (53.1%)
Median latency (s) — 5.25 7.45
†Correct abstention is counted as success.
conditions appropriately abstain on all 12 designated unanswer-
able questions. When correct abstentions are included, overall task
success is 14/96 (14.6%) for baseline and 51/96 (53.1%) for RAG.
The RAG endpoint returns retrieval metadata for all 96 requests;
metadata presence alone does not certify the relevance of retrieved
passages or the faithfulness of an answer.
The result differs from SciQ, where baseline performance is near
ceiling: recent institution-specific facts are harder to answer with-
out supplied documents. Nevertheless, even with retrieval, only 38
of 72 single-document items and one of 12 cross-document items are
judged correct. Preliminary inspection suggests that some failures
involve missing or inadequately retrieved workshop information;
source-level retrieval audits and human grading are required before
attributing errors to a specific component. RAG increases median
response latency from 5.25 to 7.45 s (approximately 42%), a deploy-
ment trade-off that must be weighed against improved documentary
answer coverage.
5.5 Visual evidence, abstention, and serving cost
Table 5 reports all 2,160 visual benchmark requests (360 records ×
three conditions×two models). Both models answer all 360 image-
grounded questions correctly, with no API errors. Accuracy is also
100% separately for charts, workflows, and tables (120 records each,
including 20 counterfactual variants). Each model succeeds on all
60 paired counterfactual tests, with the correct answer changing
between the original and modified images. This supports visual
dependence in this controlled setting, but the tasks are simple,
template-based, and use large legible labels; it is not evidence of
broad multimodal reasoning competence.
Without images, forced answers are correct on only 93/360
(25.8%) for Qwen and 77/360 (21.4%) for Gemma. In contrast, the
abstention-enabled condition returns NOT_VISIBLE on all 360 re-
quests for each model, a 100% appropriate-abstention rate. These
conditions have different objectives: a correct abstention isnota
correct factual answer. Figure 4 shows the forced-answer baseline
by category. Accuracy is close to what one would expect from
guessing among four or five labels, but we do not infer calibrated
uncertainty from this comparison.
The image-grounded median latency is 2.26 s for Qwen and 3.48 s
for Gemma, while Gemma emits fewer completion tokens on aver-
age (158.9 versus 312.8). The no-image forced condition can require
more tokens than the image-grounded condition, demonstrating
that missing evidence may induce expensive inference behavior.Table 5: Synthetic visual benchmark (360 image-question
records per model; 120 per category). Factual success and ap-
propriate abstention are distinct metrics. Latency is median
end-to-end seconds.
Metric Qwen 35B Gemma 12B
Image-grounded correct / 360360 360
No-image forced correct / 360 93 (25.8%) 77 (21.4%)
No-image correct abstentions / 360360 360
Counterfactual pairs correct / 6060 60
Image median latency (s)2.263.48
Forced no-image median (s) 2.222.16
Abstain no-image median (s) 2.361.37
Image mean completion tokens 312.8 158.9
API errors (all 1,080/model) 0 0
Chart Workflow T able01020304050Accuracy (%)Qwen
Gemma
Figure 4: Accuracy when forced to answer image-dependent
questions without the image. Each bar summarizes 120
records. Both models achieve 100% image-grounded accu-
racy in all three categories, so those bars are omitted for
readability.
Differences in image encoding, token accounting, model architec-
ture, and shared-server conditions preclude attributing the latency
gap to model efficiency alone. The result should be treated as an
application-level observation, not an isolated inference-engine com-
parison.
5.6 Concurrent inference throughput and
responsiveness
Table 6 and Fig. 5 summarize seven backend load levels. All 3,175 re-
quests succeed. Output-token throughput rises from 324.33 tokens/s
at concurrency 1 to 5,455.95 tokens/s at 64 (16.8 ×), while request
throughput rises from 1.27 to 21.31 requests/s. The throughput
gain is sublinear relative to the 64 ×increase in the configured con-
currency cap. Median TTFT rises from 14.18 to 441.24 ms (31.1 ×),
and P99 TTFT increases from 15.25 to 937.65 ms. Median TPOT
also grows from 3.04 to 9.86 ms. At concurrency 32, throughput
is 4,117.94 output tokens/s with 95.85-ms median TTFT, whereas
at 64 it reaches 5,455.95 tokens/s with 441.24-ms median TTFT.
Thus the additional 32-to-64 throughput gain (32.5%) comes with
a substantial median first-token delay (4.6 ×), highlighting a prac-
tical trade-off for interactive deployments. These measurements
do not establish a saturation point or an optimal user concurrency
threshold: the runs have different request counts and durations, no
repetitions, and no concurrent background-load controls.

USC AIHub: Design and Empirical Characterization of Shared Generative AI Infrastructure for Higher Education
1 2 4 8 16 32 64
Configured max concurrency10002000300040005000Output tokens/s
Serving throughput
1 2 4 8 16 32 64
Configured max concurrency0200400600800TTFT (ms)
First-token responsiveness
Median
P99
Figure 5: GPT-OSS-20B vLLM backend output-token throughput and TTFT as the configured maximum request concurrency
increases. These are local backend results, not end-to-end Open WebUI/LiteLLM measurements.
Table 6: Local vLLM GPT-OSS-20B synthetic serving bench-
mark (1,024 input and 256 output tokens/request). TTFT is in
milliseconds; 𝑐is configured maximum request concurrency.
𝑐Requests Req/s Out tok/s Med. TTFT P99 TTFT
1 25 1.27 324 14.18 15.25
2 50 2.24 573 16.51 21.29
4 100 3.99 1,021 26.23 30.84
8 200 6.58 1,685 38.19 48.13
16 400 10.35 2,650 69.54 500.68
32 800 16.09 4,118 95.85 905.02
64 1,600 21.31 5,456 441.24 937.65
6 Discussion and Design Implications
Correctness is not availability.Qwen’s high accuracy condi-
tional on an answer contrasts with its lower end-to-end task suc-
cess. Reasoning-token exhaustion and missing final answers are
plausible contributors but require finish-reason and server-log anal-
ysis before causal claims. Services should expose coverage and tail
latency alongside accuracy.
Agentic capability has a resource price.The evaluated Codex
workflow incurs substantially higher runtime and reported to-
ken volume than one-shot generation while passing fewer small-
function tests. Its input accounting includes cache hits, so token
multipliers are not cost or energy multipliers. More realistic multi-
file tasks and controlled agent settings are needed before generaliz-
ing.
Recent documents reveal a different baseline.The new
institutional-document workload reduces the ceiling effect observed
on SciQ: baseline Qwen mostly abstains, whereas retrieval enables
substantially more document-specific answers. Yet cross-document
accuracy remains poor, and RAG latency is higher. The 12 unanswer-
able cases show promising abstention behavior in both conditions,
subject to independent validation.
RAG value depends on coverage.Expected-document re-
trieval succeeds for 84.8% of covered questions, and the accuracybenefit is concentrated in that group. Outside-corpus retrieval
can add latency without measurable accuracy improvement. Ex-
plicit evidence-availability checks, abstention policies, and better
retrieval units are promising operational improvements.
Controlled visual evidence can simplify uncertainty han-
dling.Both models solve all tested synthetic chart, table, and linear-
workflow questions when shown images and correctly abstain
without images when permitted. Counterfactual variants show
predictions tracking changed visual content. Perfect scores also
indicate that this workload may be too easy to distinguish stronger
vision capabilities; more complex diagrams, image degradation, and
human-authored visual tasks are needed.
Concurrency trade-offs.The local vLLM stress test shows sub-
stantial batching-related throughput gains, but TTFT and TPOT
worsen as the configured concurrency cap rises. The observed
backend throughput does not include authentication, gateway rout-
ing, or browser overhead. A production capacity target requires
repeated, duration-matched trials and service-level latency objec-
tives.
Governance and scaling boundaries.A single four-H100
server establishes feasibility, not concurrency scaling, cost effective-
ness, or privacy compliance. Future work should measure queueing
under simultaneous users, throughput versus concurrency, GPU
memory pressure, model cold starts, token accounting, guardrail
effectiveness, access controls, and energy per completed task. Sen-
sitive institutional data should be de-identified or handled under
approved governance before use.
7 Limitations and Future Work
Our model comparison is confounded by differences in model ca-
pacity, quantization or inference settings, serving engine, GPU
assignment, and potential shared load. The 300 MMLU questions
cover only six subjects; they do not measure instructional effec-
tiveness. HumanEval may underrepresent the value of agents on
larger repositories, and only two full Codex correctness runs are
available. The repeated seven-task study is exploratory. The SciQ
knowledge corpus was constructed from test-set support passages,

Elger et al.
creating an intentionally favorable evidence-availability condition;
questions and answer keys were not included. Expected-document
string matches can miss semantically adequate alternative evidence
and do not verify citation faithfulness. The recent-document bench-
mark is small and manually constructed; the semantic grades are
provisional ChatGPT judgments rather than independent human
annotations. The designation of unanswerable items and source
support must be verified by independent reviewers, and document
recency does not prove absence from pretraining. The visual dataset
is synthetic and template-driven, with conspicuous numeric labels,
four-stage linear flows, and simple maximum-value queries. It was
generated after model deployment, reducing exact-image memo-
rization risk, but perfect accuracy suggests a ceiling effect. Coun-
terfactual pairs share structure, and a single run does not quantify
stochastic robustness. The no-image forced and abstention condi-
tions have different instructions, so their latency differences cannot
be attributed solely to visual input. The added vLLM stress test is a
single run at each setting, with different request counts and dura-
tions; its synthetic fixed-length prompts do not represent real user
arrivals or mixed-model workloads. The reported peak-concurrent-
requests field exceeds the configured client cap in the logs and is not
interpreted as a count of distinct users. No per-request end-to-end
latency distribution, GPU utilization, energy measurement, pro-
duction gateway load test, student-level outcomes, or independent
security audit is reported.
Future work.We plan repeated, warmed-up full-stack and mixed-
workload load tests through LiteLLM and Open WebUI, with re-
alistic arrival patterns, GPU telemetry, tail latency, and service-
level goodput. Further work will compare commercial APIs un-
der matched workloads, estimate energy and amortized cost per
successful task, and report uncertainty using repeated trials and
paired tests. We will also audit Codex tool traces and final artifact
extraction, evaluate repository-level coding tasks, independently
validate the 192 institutional-document responses with blinded
human graders, and examine retrieval parameters and answer faith-
fulness. More challenging visual tasks and approved real-user and
governance evaluations will extend the present pilot.
8 Conclusion
USC AIHub demonstrates how a university research computing
facility can expose heterogeneous open-weight models through
shared web and API interfaces and support coding and document-
grounded workflows on existing GPUs. Four workload families,
including two complementary RAG benchmarks and controlled
visual understanding, show why institutional model selection must
account for answer coverage, latency, agent overhead, grounding,
visual evidence use, and abstention alongside nominal accuracy.
The pilot provides an empirical foundation for future capacity plan-
ning and application-specific service policies, while an initial local
vLLM load test characterizes the trade-off between serving through-
put and first-token responsiveness. Full-stack concurrency scaling,
governance, and educational impact remain open questions.
Acknowledgments
The authors thank the University of South Carolina research com-
puting community for access to the AIHub pilot infrastructure.Artifact Availability
The experimental artifacts associated with this study include bench-
mark evaluation scripts, dataset selection manifests, model prompts,
retrieval configurations, synthetic visual dataset generation code,
scoring procedures, and performance measurement logs. These
artifacts are intended to facilitate reproducibility and future com-
parative evaluations of university-hosted generative AI services. A
public artifact repository is currently under preparation. Institution-
specific deployment configurations, authentication credentials, and
sensitive operational information will be excluded from the public
release to comply with university security and data-governance
requirements.
Ethics and Privacy Statement
This study evaluates AI infrastructure using public benchmarks,
publicly available institutional documents, and synthetic visual
data. No student records, private research datasets, or identifiable
user interaction logs are analyzed. Although university-hosted AI
services provide greater institutional control over data and access,
local deployment alone does not guarantee privacy, security, fair-
ness, or regulatory compliance. Future evaluations involving real
users or sensitive institutional data will be conducted subject to
applicable institutional review and data-governance requirements.
References
[1]Mark Chen et al .2021. Evaluating Large Language Models Trained on Code.
arXiv:2107.03374(2021).
[2] Dan Hendrycks et al .2021. Measuring Massive Multitask Language Understanding.
InICLR.
[3]Woosuk Kwon et al .2023. Efficient Memory Management for Large Language
Model Serving with PagedAttention. InProceedings of SOSP.
[4]Patrick Lewis et al .2020. Retrieval-Augmented Generation for Knowledge-
Intensive NLP Tasks. InNeurIPS.
[5] Ben Torkian and Jun Zhou. 2026. Designing Safety-Constrained LLM Systems for
Public Health Information Access.arXiv preprint arXiv:2607.13038(2026).
[6] Ben Torkian and Jun Zhou. 2026. A Multi-Agent AI System for Automated High
School Transcript Processing: Collaborative Document Analysis at Scale.arXiv
preprint arXiv:2606.13916(2026).
[7]Ben Torsion and Jun Zhou. 2026. Carolina Guide: A Multi-Agent RAG System
with Institutional Guardrails for Academic Policy Assistance.arXiv preprint
arXiv:2606.28360(2026).
[8] Johannes Welbl, Nelson F. Liu, and Matt Gardner. 2017. Crowdsourcing Multiple
Choice Science Questions. InWorkshop on Noisy User-generated Text.
[9] Jun Zhou, Nathan Elgar, Tawnee Benedetto, John Richards, Ming Hu, Greg Wils-
bacher, Lawrence Miao, and Paul Sagona. 2026. Hyperion: An AI-powered HPC
cluster for sciences and humanities research that utilizes ML for predicting job
turnaround time.arXiv preprint arXiv:2609.11946(2026).