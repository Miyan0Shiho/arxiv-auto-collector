# Student-Aware Distillation for Retrieval-Augmented Generation via Joint Fine-Tuning

**Authors**: Ruijie Du, Yanning Shen

**Published**: 2026-12-07 08:56:31

**PDF URL**: [https://arxiv.org/pdf/2612.10638v1](https://arxiv.org/pdf/2612.10638v1)

## Abstract
Retrieval-Augmented Generation (RAG) improves language model generation by incorporating external documents, but most RAG systems rely on large language models (LLM) that are costly to deploy and difficult to fine-tune. Knowledge distillation provides a natural way to transfer the capability of a large teacher model to a smaller student model. However, existing distillation methods mainly focus on the generator and neglect the interaction between retrieval and generation. In RAG, a retriever optimized for the teacher may not be optimal for the student, since smaller models can have different reasoning capacity and may require different retrieved evidence. In this paper, we study student-aware retrieval distillation for RAG, where both the student language model and retriever are trainable. We propose a joint distillation objective that transfers teacher knowledge while adapting the retriever to better support the student generation process. Experiments show that the proposed method outperforms pure distillation, and that models trained on individual datasets can generalize to mixed-source QA settings. Perplexity results also show clear improvements under the proposed objective, indicating that the retriever provides context more compatible with the student generation behavior.

## Full Text


<!-- PDF content starts -->

Student-Aware Distillation for Retrieval-Augmented Gener-
ation via Joint Fine-Tuning
Ruijie Du ruijied@uci.edu
Department of Electrical Engineering and Computer Science
University of California, Irvine
Yanning Shen yannings@uci.edu
Department of Electrical Engineering and Computer Science
University of California, Irvine
Abstract
Retrieval-Augmented Generation (RAG) improves language model generation by incorpo-
rating external documents, but most RAG systems rely on large language models (LLM)
that are costly to deploy and difficult to fine-tune. Knowledge distillation provides a natural
way to transfer the capability of a large teacher model to a smaller student model. How-
ever, existing distillation methods mainly focus on the generator and neglect the interaction
between retrieval and generation. In RAG, a retriever optimized for the teacher may not
be optimal for the student, since smaller models can have different reasoning capacity and
may require different retrieved evidence. In this paper, we study student-aware retrieval
distillation for RAG, where both the student language model and retriever are trainable.
We propose a joint distillation objective that transfers teacher knowledge while adapting the
retriever to better support the student generation process. Experiments show that the pro-
posed method outperforms pure distillation, and that models trained on individual datasets
can generalize to mixed-source QA settings. Perplexity results also show clear improvements
under the proposed objective, indicating that the retriever provides context more compatible
with the student generation behavior.
1 Introduction
Retrieval-Augmented Generation (RAG) has become a widely used paradigm for improving the factuality,
adaptability and knowledge coverage of language models (LMs) by incorporating external documents into the
generation process Izacard et al. (2023). Instead of solely relying on knowledge stored in model parameters,
a RAG system retrieves relevant evidence from an external corpus and conditions the language model on
both the query and the retrieved context Muralidharan et al. (2024); Zhou & Chen (2025). This design
has shown strong performance across open-domain question answering Zhou & Chen (2025); Kang et al.
(2023); Kujanpää et al. (2025), knowledge-intensive reasoning Chen et al. (2025); Kujanpää et al. (2025);
Muralidharan et al. (2024), and domain-specific applications Zhang et al. (2024a).
Modern RAG systems often rely on large language models (LLMs) as generators Achiam et al. (2023);
Liu et al. (2024); Shi et al. (2024); Lewis et al. (2020), which introduces substantial computational and
deployment costs. Large generators require significant memory, inference latency, and serving resources,
making them difficult to deploy in resource-constrained environments. Moreover, many powerful LLMs are
onlyaccessiblethroughblack-boxAPIsandcannotbedirectlyfine-tunedfordownstreamapplications. These
limitations motivate the use of small language models (SLMs) as efficient alternatives in RAG systems Kang
et al. (2026; 2023). However, directly replacing the LLM generator with an SLM is nontrivial. Compared
with LLMs, SLMs typically have weaker reasoning ability, smaller context utilization capacity, and different
sensitivity to retrieved evidence. As a result, a retrieval strategy that works well for an LLM may not be
1
arXiv:2612.10638v1  [cs.CL]  7 Dec 2026

optimal for an SLM. The student model may require more concise, direct, or differently ranked evidence to
generate accurate answers.
Knowledge distillation provides an approach to transferring the capability of a large teacher model to a
smaller student model Kang et al. (2026). In standard LM distillation, the student is trained to imitate
the teacher’s output behavior through objectives such as distribution matching, supervised fine-tuning on
teacher-generated responses Muralidharan et al. (2024); Izacard & Grave (2021); Zhang et al. (2023); Kang
et al. (2023), or reinforcement learning with teacher-derived feedback Liu et al. (2024). While these methods
are effective for compressing generative models, they mainly focus on the language model itself and do not
explicitly consider the mismatch of retrieval.
We study the problem of distilling RAG systems from a large teacher model to a smaller student model.
Unlike conventional distillation methods that focus primarily on the generator, we explicitly consider both
the student language model and the student retriever as trainable components. Our goal is to develop a
student-aware RAG distillation framework in which the retriever and generator are optimized together so
that the retrieved context is useful not only from the teacher’s perspective, but also for the student model’s
own generation process.
We propose a unified objective that combines teacher-response distillation, ground-truth supervision, joint
retrieval-generation distillation, and retrieval-level distillation. These terms allow the student model to learn
from teacher-generated trajectories while also adapting its retriever to provide evidence that supports its
own generation. This formulation explicitly captures the coupling between retrieval and generation, rather
than treating retrieval as a fixed preprocessing step.
Our contributions are summarized as follows:
•We formulate the problem of student-aware RAG distillation, emphasizing the mismatch between
teacher-oriented retrieval and student-oriented generation.
•We propose a distillation objective that jointly considers generation distillation, ground-truth su-
pervision, retrieval-aware generation, and retriever distillation.
•Weevaluatetheproposedframeworkonmultiplequestion-answeringdatasetsandshowthatstudent-
aware retrieval distillation improves over pure distillation.
2 Relevant Work
Retrieval-Augmented Generation (RAG) for LMs.Retrieval-AugmentedGeneration(RAG)enhances
language models by incorporating external knowledge into the generation process Lewis et al. (2020). In-
stead of relying only on parametric knowledge stored in model weights, RAG systems first retrieve relevant
documents from an external corpus and then condition the generator on the retrieved context. This strategy
has been widely applied to open-domain question answering, knowledge-intensive reasoning, and domain-
specific generation tasks Shi et al. (2024); Fan et al. (2025); Zhou & Chen (2025). RAG methods typically
combine dense retrieval with generation, showing that retrieval can improve factual accuracy and reduce
hallucination by grounding model outputs in external evidence Lewis et al. (2020); Izacard et al. (2023); Shi
et al. (2026). Recent work further improves different components of the RAG pipeline, including retriever
training, document reranking, context fusion, and retrieval-aware generation Shi et al. (2026); Jia et al.
(2025); Kang et al. (2026); Gao et al. (2025); Cao et al. (2025).
Since most large language models are inaccessible to parameters and not trainable Shi et al. (2024), re-
cent studies also explored how to better align retrieval with black-box or frozen language models. These
approaches are especially useful when the generator is a powerful LLM that cannot be directly fine-tuned.
However, most existing RAG optimization methods focus on improving retrieval for a fixed generator, often
assuming that the same retrieved evidence is suitable for any downstream model.
Knowledge Distillation for LLMs.Knowledge distillation aims to transfer the capabilities of a large
teachermodeltoasmallerstudentmodel, enablingmoreefficientinferencewhilepreservingstronggeneration
2

performance Kang et al. (2023). Conventional distillation methods train the student to match the teacher’s
output distribution Izacard & Grave (2021). For language models, this idea has been extended to token-
level and sequence-level generation tasks, where the student is trained to imitate teacher predictions, hidden
representations, or generated responses Chen et al. (2025); Kujanpää et al. (2025); Muralidharan et al.
(2024). In recent LLM distillation, supervised fine-tuning on teacher-generated outputs has become a simple
and effective approach, especially when the teacher model is only accessible through a black-box API Lawton
et al. (2025); Izacard et al. (2023); Izacard & Grave (2021); Fan et al. (2025). Beyond supervised learning,
recent work also incorporates reinforcement learning into distillation Kang et al. (2023); Xiao et al. (2026),
where reward signals derived from teacher feedback are used to improve student generation.
However, most LM distillation methods focus on the generator alone and assume that the input context is
fixed. This assumption does not directly apply to RAG systems, where the quality of generation depends
heavily on the retrieved documents Shi et al. (2024); Jia et al. (2025); Randl et al. (2026). In this setting,
distilling only the LM may transfer the teacher’s output behavior, but it does not ensure that the student
receives context suitable for its own capacity and reasoning process. Directly reusing or imitating the teacher
retriever may overlook the mismatch between teacher-oriented retrieval and student-oriented generation.
3 Problem Statement
We consider a retrieval-augmented generation (RAG) framework that consists of a parametric language
model and a neural retriever. Letq∈Qdenote a query question,a∈Adenote the ground-truth answer,θ
denote the parameters of the language model (LM), andϕdenote the parameters of the retriever.
RAG for LMs.Given a queryq, the retriever defines a distribution over documents:p ϕ(d|q), d∈D,
and generates a set of top-K documents that are selected:D K(q;ϕ) :={d 1,···,dK}. The language model
generates answers based on both the query and the retrieved documents:
pθ(y|q,Dk),
whereydenotes the generated responses. The final response is
ˆy∼pθ(·|q,Dk).
The goal is to learn(θ,ϕ)to minimize the generation loss:
min
θ,ϕLgen(pθ(·|q,Dk(q;ϕ)),a).(1)
However, in practice, optimizing both components, i.e.,θandϕ, jointly is challenging. The LLM is of-
ten inaccessible for fine-tuning, and the retrieval process is non-differentiable, thus unsuitable for direct
gradient-based optimization. As a result, many existing approaches fix the LM and focus solely on improv-
ing the retriever, which neglects the strong dependency between retrieval quality and downstream generation
performance Izacard et al. (2023); Lawton et al. (2025); Cao et al. (2025).
Distillation for LMs.Knowledge distillation (KD) enables smaller student models to learn from larger
teacher models by matching softened output distributions. We first consider the standard knowledge dis-
tillation setting without retrieval. Let a teacher model with parametersθ T, usually a frozen LLM, and a
student model with parametersθ S. The goal of distillation is to transfer the knowledge of the teacher into
the student by encouraging the student to imitate the teacher’s output behavior. Given a queryq, the
teacher produces a distribution over outputsp θT(·|q), and the student is trained to match this distribution
by minimizing a distillation loss:
min
θSLdistill (pθT(·|q),pθS(·|q)).(2)
The lossL distillcan take various forms. A common choice is the divergence between teacher and student
output distributions (e.g., KL divergence and cross-entropy) to capture the behavior of the teacher model
3

Izacard & Grave (2021). In practice, a simpler and widely adopted alternative is supervised fine-tuning using
teacher-generated responses, which reduces to a cross-entropy loss on sampled trajectories Muralidharan
et al. (2024). Recent advances incorporate reinforcement learning into the distillation framework, where
reward signals derived from teacher feedback enable effective policy distillation and lead to strong student
performance Liu et al. (2024).
This formulation focuses purely on aligning the generative behavior of the student model with that of the
teacher model, without considering any external retrieval mechanism. It implicitly assumes that all necessary
knowledge is contained within the model parameters or the input query.
Distillation with Retrieval.We now extend the distillation framework to the RAG setting, where model
outputs depend not only on the query but also on retrieved external knowledge. In this case, both the teacher
and the student are equipped with retrieval components, with parametersϕ TandϕSrespectively. Given a
queryq, the teacher produces an output distribution conditioned on its retrieved documents:
pθT(y|q,DK(q;ϕT)),
while the student generates outputs based on its own retrieved context:
pθS(y|q,DK(q;ϕS)).
A common assumption is that the retriever is fixed and shared between teacher and student,i.e.,ϕ S=ϕT,
reducing the problem to standard LM distillation with augmented inputs. This assumption ignores that
retrieval quality affects the ability of the student.
A straightforward extension with retrieval is to additionally distill the retriever by matching the teacher’s
retrieval behavior: for example, minimizing a divergence betweenp ϕT(·|q)andp ϕS(·|q). However, this kind
of objective enforces imitation of the teacher’s retrieval policy without accounting for the student model’s
capacity or its downstream generation objective. As a result, the retriever may not be optimal for the
student, even if they are optimal for the teacher:ϕ T/∈arg min ϕE[L gen(q,a|θS,ϕ)].
To address this mismatch, we can first formulate a joint distillation objective that aligns the end-to-end
behavior of the student model and the teacher model:
min
θS,ϕSLdistill (pθT(·|q,DK(q;ϕT)),pθS(·|q,DK(q;ϕS))).(3)
This formulation allows the retriever to adapt jointly with the student model, enabling the learned retrieval
strategy to better match the representational capacity and generation behavior of the student model. Con-
sequently, it provides a more faithful and effective transfer of knowledge from the teacher RAG. However, it
may still be insufficient to fully align retrieval behavior, generation behavior, and their interaction.
The key challenge is therefore to define a unified distillation objective for RAG that captures the interaction
between retrieval and generation. Designing effective objectives that appropriately balance teacher imitation
and task-driven optimization is critical to achieving efficient and robust knowledge transfer in RAG systems.
4 Student-Aware Retrieval Distillation for RAG
As both the student language model and the retriever are trainable, we consider optimization strategies that
jointly or sequentially update(θ S,ϕS)to bridge the gap between teacher and student RAG systems. Let
yT= [yT
1,···,yT
n]denote the teacher-generated responses,a= [a 1,···,am]denote the ground-truth answer.
4

Our design includes 4 terms:
Lgen
distill(θS) =E
−1
|yT||yT|/summationdisplay
t=1logpθS(yt|y<t,q,Dk(q;ϕT))
,(4)
Lground (θS,ϕS) =E
−1
|a||a|/summationdisplay
t=1logpθS(at|a<t,q,Dk(q;ϕS))
,(5)
Ljoint
distill(θS,ϕS) =E
−1
|yT||yT|/summationdisplay
t=1logpθS(yt|y<t,q,Dk(q;ϕS))
,(6)
Lret
distill(ϕS) =KL(p T(D|q)||pS(D|q)).(7)
These four terms capture aspects of distillation: (i) teacher imitation with context retrieved byϕ T, (ii)
ground-truth answers under retrieved context, (iii) alignment with teacher-generated trajectories under dis-
tilled retrieval, and (iv) direct distillation for the retriever. Together, these objectives encourage the student
RAG system not only to reproduce the teacher’s output behavior but also to learn retrieval strategies com-
patible with the student model’s representational capacity. In particular,Lgen
distillprovides supervision under
retrieval from the teacher RAG system, whileLjoint
distillbridges the gap between teacher and student by re-
quiring the student LM to imitate the teacher using its own retrieved context. Meanwhile,L groundanchors
optimization to the task objective and mitigates error propagation from imperfect teacher generations. Fi-
nally,Lret
distillaims to transfer retrieval behavior from the teacher retriever to the student, ensuring that the
retrieved context remains relevant and does not deviate significantly from the evidence by the teacher RAG
system.
The proposed framework can be summarized into two tightly coupled components. The first component
focuses on distillation, where the student LM and retriever are optimized to imitate the end-to-end behavior
of the teacher RAG system through teacher-generated trajectories and retrieval supervision. The second
component focuses on joint optimization, where the student LM and retriever are further adapted using task-
driven objectives. Unlike conventional distillation pipelines that assume a fixed retriever, our formulation
explicitly models the interaction between retrieval and generation, enabling both the retriever and LM to
adapt during fine-tuning with a small amount of data. This design allows the student retriever to learn
retrieval strategies that are not only similar to the teacher retriever, but also better suited for the generation
model.
Joint Fine-tuningIn the joint fine-tuning strategy, all components are optimized simultaneously by
directly minimizing the full objective:
min
θS,ϕSL=Lgen
distill(θS) +αLjoint
distill(θS,ϕS) +βL ground (θS,ϕS) +λLret
distill(ϕS).(8)
This objective jointly updates the student LM and retriever under both teacher-guided and task-driven
supervision. The teacher-context distillation term,Lgen
distill, provides the teacher-imitation signal using the
context retrieved by the teacher retriever: since the context is generated byϕ T, the student LM acquires the
teacher’s reasoning behavior before relying entirely on its own retrieved documents. The joint distillation
and grounding terms,Ljoint
distillandL ground, require the student to generate high-quality responses using its
own retrieved context. Meanwhile, the retrieval distillation term,Lret
distill, constrains the student retriever
to inherit the teacher’s retrieval behavior, preventing the retrieved evidence from deviating substantially
from the teacher RAG system. The detailed procedure is shown in Algorithm 2. We start from a student
LMθSand retrieverϕ S. At each iteration, the current retriever is used to retrieve the top-K documents
DKfrom the corpus index. The four loss terms are then computed using the teacher responseyT
iand the
ground-truth answera i. The student LM and retriever are updated jointly by taking gradient steps on
the combined objective. A practical issue in joint retriever fine-tuning is that updatingϕ Schanges the
document embeddings used for retrieval. Therefore, the corpus index must be refreshed periodically to
remain consistent with the current retriever. In Algorithm 2, this is controlled by the refresh intervalR:
5

the corpus is re-encoded using the updated student retriever everyRiterations. This step is necessary for
retrieval-aware optimization, but it also introduces additional computational overhead, which we will further
discuss in Section 5.
Through the joint optimization, the retriever learns to provide context that is most useful for the evolving
student model, while the LM continuously adapts to the retrieved information. This enables retrieval and
generationtoadaptsimultaneouslyduringfine-tuning. However, jointoptimizationmayintroduceinstability
due to the strong coupling betweenθ SandϕS. To mitigate this issue, we initialize both components with
warm-start models via few-sample distillation, which provides stable initial generation and retrieval behavior
at an early stage.
5 Experiments
5.1 Experimental Setup
Datasets.We evaluate the proposed framework on four commonly used question-answering datasets: Hot-
PotQA, PopQA, and RetrievalQA Zhang et al. (2024b); Mallen et al. (2023); Yang et al. (2018). These
datasets cover different types of knowledge-intensive reasoning and retrieval requirements. HotPotQA em-
phasizes multi-hop reasoning over multiple supporting documents, PopQA focuses on factual knowledge
questions involving long-tail entities. In the main experiments, we fine-tune the student RAG system on
HotPotQA and PopQA, respectively. RetrievalQA is used only as a benchmark to evaluate the generality
of the trained student RAG systems across mixed QA sources Zhang et al. (2024b). We use the notation
RetrievalQA (H) to denote evaluation on RetrievalQA using a model trained on HotPotQA, and RetrievalQA
(P) to denote evaluation using a model trained on PopQA. This diverse set of datasets allows us to examine
whether the proposed student-aware RAG distillation framework is effective across different retrieval and
generation settings.
Base Models.Unless otherwise specified, we use Qwen2.5-1.5B as the student language model and bge-
small-en-v1.5 as the retriever Team (2024). The student model is selected to represent a compact language
model suitable for efficient deployment, while the retriever provides a lightweight retrieval backbone. For
the teacher model, we use GPT-4o-mini in a black-box setting, where only generated outputs and retrieval-
related feedback are available Shi et al. (2024). This setting reflects a practical scenario in which powerful
LLMs can be queried but cannot be directly fine-tuned.
BaselinesSince existing work has not, to the best of our knowledge, specifically studied the same set-
ting of jointly distilling both the generator and retriever for student-aware RAG, we compare against two
representative baseline settings:
•The first baseline follows a black-box LLM RAG setting inspired by REPLUG-style retrieval opti-
mization Shi et al. (2024). In this setting, GPT-4o-mini is used as the generator Hurst et al. (2024);
Achiam et al. (2023), while the retriever ranks candidate documents according to their contribution
to the black-box LLM’s generation likelihood or scoring signal Shi et al. (2024). This baseline rep-
resents a teacher-oriented RAG system, where retrieval is optimized for a strong LLM rather than
for the student model.
•The second baseline is a pure distillation setting. Here, the student models, both the generator
and the retriever, are trained with supervised learning on teacher-generated responses. It captures
a standard distillation pipeline in which the student learns to imitate teacher outputs, but the
interaction between the student LM and the retriever is not jointly optimized. We refer to this
baseline asPure Distillation (PD).
•The third baseline is the base student model with RAG, where Qwen2.5-1.5B is combined with the
retriever but is not fine-tuned with the proposed distillation objectives. This baseline measures the
benefit of distillation and student-aware retrieval fine-tuning over simply applying a pre-trained SLM
in a RAG pipeline.
6

Our proposed method differs from the second baseline, PD, by explicitly optimizing the student LM and
retriever under a joint retrieval-generation objective. In particular, the retriever is not only encouraged to
inherit teacher-relevant evidence selection behavior, but is also adapted to provide context that is useful
for the student model’s own generation process. This allows us to evaluate whether student-aware retrieval
refinement improves over both teacher-oriented retrieval and generator-only distillation.
Metrics.We evaluate answer quality using standard question-answering metrics, including Exact Match
(EM), F1 score, Precision, and Recall. These metrics allow us to assess both strict answer accuracy and more
flexible overlap between predicted and reference answers. In addition, for Pure Distillation and our proposed
method, we report perplexity to measure the student model’s generation quality under the corresponding
training objectives.
5.2 Results
Overall, joint optimization improves the performance of the student RAG system across datasets, showing
that even a compact student model can approach or surpass the black-box teacher RAG system when trained
on task-specific contexts. In particular, the proposed joint optimization consistently improves over the Pure
Distillation (PD) baseline on PopQA and HotPotQA, suggesting that explicitly modeling the interaction
between retrieval and generation is beneficial for student-aware RAG distillation.
Table 1: Exact Match (EM) across datasets and training settings. RetrievalQA (H) and RetrievalQA (P)
report performance on RetrievalQA for models trained on HotPotQA and PopQA.
Teacher PD Joint-opt Base model with RAG
RetrievalQA (H) 0.2952 0.3138 0.358 0.0316
RetrievalQA (P) 0.2952 0.2668 0.3566 0.0316
PopQA 0.62 0.63 0.72 0.0685
HotPotQA 0.3 0.262 0.414 0.08
Table 2: F1 score across datasets and training settings. RetrievalQA (H) and RetrievalQA (P) report
performance on RetrievalQA for models trained on HotPotQA and PopQA.
Teacher PD Joint-opt Base model with RAG
RetrievalQA (H) 0.44 0.434 0.4739 0.1416
RetrievalQA (P) 0.44 0.4116 0.4889 0.1416
PopQA 0.77 0.77 0.84 0.3512
HotPotQA 0.4599 0.388 0.564 0.1823
On PopQA, joint optimization provides a clearer improvement, as shown as Table 1 and Table 2. Since
PopQA focuses on factual knowledge involving long-tail entities, these results suggest that adapting the
retriever to the student model can help the student access more useful evidence and better exploit retrieved
context.
Table 3: Precision across datasets and training settings. RetrievalQA (H) and RetrievalQA (P) report
performance on RetrievalQA for models trained on HotPotQA and PopQA.
Teacher PD Joint-opt Base model with RAG
RetrievalQA (H) 0.3954 0.405 0.4484 0.1516
RetrievalQA (P) 0.3954 0.3749 0.4584 0.1516
PopQA 0.72 0.716 0.8 0.2537
HotPotQA 0.4146 0.3576 0.5293 0.1427
7

TheimprovementismostsignificantonHotPotQA,showninTable1, asthetaskrequiresmulti-hopreasoning
over multiple pieces of evidence. These results support our motivation that retrieval and generation should
not be optimized independently. For reasoning-intensive tasks, the retrieved context must be not only
relevant in general, but also suitable for the student model’s reasoning and answer generation process. For
HotPotQA, the retrieved context must not only be generally relevant, but also useful for supporting the
student model’s multi-hop reasoning process.
We further evaluate generality on RetrievalQA, which is not used during training. Both models trained
on HotPotQA and PopQA generalize well to RetrievalQA. RetrievalQA shares the same retrieval corpus
as HotPotQA and also includes questions sourced from PopQA. These results, Table 1 to 4, suggest that
the proposed framework does not merely memorize the training dataset, but can improve the student RAG
system’s general retrieval-generation ability.
Compared with the base model with RAG, the proposed method provides large improvements across all
datasets. This confirms that simply combining a pre-trained SLM with a retriever is insufficient. Instead,
the student model must be explicitly adapted to use retrieved evidence, and the retriever should be tuned
to provide context suitable for the student LM.
We further report perplexity for PD and Joint-opt in Table 5. On both PopQA and HotPotQA, joint opti-
mizationreducesperplexity, whichindicatesretrieval-awareobjectiveimprovesthestudentmodel’slikelihood
of the target responses. By providing additional evidence, joint retrieval-generation fine-tuning benefits the
student model beyond surface-level QA metrics.
Table 4: Recall across datasets and training settings. RetrievalQA (H) and RetrievalQA (P) report perfor-
mance on RetrievalQA for models trained on HotPotQA and PopQA.
Teacher PD Joint-opt Base model with RAG
RetrievalQA (H) 0.68 0.6088 0.6073 0.5585
RetrievalQA (P) 0.68 0.6142 0.6243 0.5585
PopQA 0.98 0.96 0.98 0.7592
HotPotQA 0.7512 0.601 0.766 0.4696
Table 5: Perplexity across datasets and training settings. RetrievalQA (H) and RetrievalQA (P) report
performance on RetrievalQA for models trained on HotPotQA and PopQA.
PD Joint-opt
RetrievalQA (H) 965.34 565.09
RetrievalQA (P) 885.92 468.23
PopQA 52.77 26.52
HotPotQA 58.83 16.84
Table5reportstheperplexityofPDandtheproposedjointoptimizationmethodacrossdatasetsandtraining
settings. ComparedwiththemetricsinTables1–4,perplexityshowsaclearerimprovementfromtheproposed
method. These results suggest that the proposed retrieval-aware objective improves the student model’s
likelihood of target responses, even when the improvement in EM or F1 is less obvious. We also observe that
the perplexity values on RetrievalQA are substantially higher than those on PopQA and HotPotQA. One
possible reason is that RetrievalQA contains questions from multiple sources with different answer styles, and
perplexity can be especially sensitive when answers are short. Therefore, the high perplexity on RetrievalQA
may indicate potential generalization challenges, although other metrics show that the model still maintains
strong answer-level performance.
Finally, we observe that the major computational bottleneck is not the LoRA-based fine-tuning of the LM or
retriever, but the cost of re-encoding the corpus and refreshing the retrieval index as the retriever changes.
This retrieval corpus becomes significant especially for datasets with large-scale or long evidence collections,
such as HotPotQA.This suggests a limitation of dense retriever fine-tuning in RAG distillation.
8

5.3 Ablation Study
We conduct ablation studies to better understand the contribution of each component in the proposed
objective. Specifically, we evaluate variants by removing one term at a time from the full joint objective.
We consider 4 main ablation settings:
•Removing direct teacher-response supervisionLgen
distill(θS)
•Removing the grounding lossL ground (θS,ϕS)
•Removing the joint distillation lossLjoint
distill(θS,ϕS)
•Removing the retrieval distillation lossLret
distill(ϕS)
These ablations allow us to examine whether the performance gain comes mainly from teacher imitation,
ground-truth supervision, retrieval distillation, or their combination.
On HotPotQA, shown as Table 7, removing the grounding loss, i.e.,β= 0, leads to the most significant
degradation. This suggests that ground-truth supervision is particularly important for multi-hop reasoning
tasks, where teacher-generated trajectories may not always exactly match the gold answer and the model
needs explicit task-level grounding. Meanwhile, removing the joint distillation term or retrieval distillation
term does not significantly hurt HotPotQA performance in the current results. This indicates that, under
the current setting, the grounding loss may already provide a strong generation-aware signal for retrieval
and answer prediction. However, this does not necessarily imply thatLjoint
distill(θS,ϕS)andLret
distill(ϕS)are
unnecessary. In Table 4, Joint-opt achieves higher Recall scores across 3 datasets, indicating better retrieval
performance.
On PopQA, shown as Table 6, we observe a similar pattern. Since PopQA primarily evaluates factual
knowledgeoverentities, gold-answersupervisionhelpspreventthestudentfromoverfittingtoteacheroutputs
that may be plausible but not exactly aligned with the reference answer.
Table 6: Ablation study. Testing with 2000 random questions required retrieving documents in the PopQA
dataset.
EM F1 Precision Recall
w/oLgen
distill(θS)0.725 0.8274 0.792 0.971
w/oLjoint
distill(θS,ϕS)0.7155 0.8236 0.7862 0.9819
w/oL ground (θS,ϕS)0.6615 0.7832 0.7414 0.9612
w/oLret
distill(ϕS)0.715 0.8241 0.7864 0.9821
Table 7: Ablation study. Testing with 2000 random questions required retrieving documents from the
HotPotQA dataset.
EM F1 Precision Recall
w/oLgen
distill(θS)0.42 0.58 0.543 0.7695
w/oLjoint
distill(θS,ϕS)0.4305 0.5855 0.5475 0.7824
w/oL ground (θS,ϕS)0.262 0.4068 0.3687 0.6498
w/oLret
distill(ϕS)0.4145 0.58 0.5396 0.6498
The results of Table 6 and Table 7 suggest that the main improvement from either pure distillation or joint
optimization is robust across several variants, but the complete objective provides the best overall balance
acrossEM,F1, andprecision. Inparticular, thefullobjectiveachievesthehighestF1andprecisionamongthe
tested PopQA settings, indicating that combining teacher-guided generation, grounding, and retrieval-level
supervision can improve the quality of generated answers beyond exact-match accuracy.
9

Overall, the ablation results suggest thatL ground (θS,ϕS)is the most critical component. The current results
also indicate that the relative importance of these terms may vary across datasets, which motivates further
investigation of loss weighting and dataset-specific retrieval difficulty.
6 Conclusion
In this paper, we studied student-aware retrieval distillation for RAG, where both the student language
model and retriever are trainable. We showed that a retriever optimized for a large teacher model may
not be optimal for a smaller student model, motivating joint optimization of retrieval and generation. We
proposed a unified distillation objective combining teacher-response distillation, ground-truth supervision,
joint retrieval-generation distillation, and retrieval-level distillation. Experiments on PopQA and HotPotQA
show that the proposed method improves over PD and the base student RAG model. Generality evaluation
on RetrievalQA further suggests that the learned student RAG system can transfer to mixed-source QA.
Our results also show that repeatedly re-encoding the corpus and refreshing the retrieval index can result in
high costs, which remains a limitation to address in future work.
References
Josh Achiam, Steven Adler, Sandhini Agarwal, Lama Ahmad, Ilge Akkaya, Florencia Leoni Aleman, Diogo
Almeida, Janko Altenschmidt, Sam Altman, Shyamal Anadkat, et al. Gpt-4 technical report.arXiv
preprint arXiv:2303.08774, 2023.
Hongyu Cao, Yuxuan Wu, Yucheng Cai, Xianyu Zhao, and Zhijian Ou. Improving end-to-end train-
ing of retrieval-augmented generation models via joint stochastic approximation.arXiv preprint
arXiv:2508.18168, 2025.
Jennifer Chen, Aidar Myrzakhan, Yaxin Luo, Hassaan Muhammad Khan, Sondos Mahmoud Bsharat, and
Zhiqiang Shen. DRAG: Distilling RAG for SLMs from LLMs to transfer knowledge and mitigate hallucina-
tionviaevidenceandgraph-baseddistillation. InProceedings of the 63rd Annual Meeting of the Association
for Computational Linguistics (Volume 1: Long Papers), pp. 7240–7260. Association for Computational
Linguistics, July 2025.
Tianyu Fan, Jingyuan Wang, Xubin Ren, and Chao Huang. Minirag: Towards extremely simple retrieval-
augmented generation.arXiv preprint arXiv:2501.06713, 2025.
Guangze Gao, Zixuan Li, Chunfeng Yuan, Jiawei Li, Wu Jianzhuo, Yuehao Zhang, Xiaolong Jin, Bing Li,
and Weiming Hu. D-rag: Differentiable retrieval-augmented generation for knowledge graph question
answering. InProceedings of the 2025 Conference on Empirical Methods in Natural Language Processing,
pp. 35386–35405, 2025.
Aaron Hurst, Adam Lerer, Adam P Goucher, Adam Perelman, Aditya Ramesh, Aidan Clark, AJ Ostrow,
Akila Welihinda, Alan Hayes, Alec Radford, et al. Gpt-4o system card.arXiv preprint arXiv:2410.21276,
2024.
Gautier Izacard and Edouard Grave. Distilling knowledge from reader to retriever for question answering.
InInternational Conference on Learning Representations, 2021.
Gautier Izacard, Patrick Lewis, Maria Lomeli, Lucas Hosseini, Fabio Petroni, Timo Schick, Jane Dwivedi-Yu,
Armand Joulin, Sebastian Riedel, and Edouard Grave. Atlas: Few-shot learning with retrieval augmented
language models.Journal of Machine Learning Research, 24(251):1–43, 2023.
Pengyue Jia, Derong Xu, Xiaopeng Li, Zhaocheng Du, Xiangyang Li, Yichao Wang, Yuhao Wang, Qidong
Liu, Maolin Wang, Huifeng Guo, Ruiming Tang, and Xiangyu Zhao. Bridging relevance and reasoning:
Rationale distillation in retrieval-augmented generation. InFindings of the Association for Computational
Linguistics: ACL 2025, pp. 4242–4256. Association for Computational Linguistics, 2025.
10

Minki Kang, Seanie Lee, Jinheon Baek, Kenji Kawaguchi, and Sung Ju Hwang. Knowledge-augmented rea-
soning distillation for small language models in knowledge-intensive tasks.Advances in Neural Information
Processing Systems, 36:48573–48602, 2023.
Minki Kang, Jongwon Jeong, Seanie Lee, Jaewoong Cho, and Sung Ju Hwang. Distilling llm agent into
small models with retrieval and code tools.Advances in Neural Information Processing Systems, 38:
106501–106538, 2026.
Kalle Kujanpää, Pekka Marttinen, Harri Valpola, and Alexander Ilin. Efficient knowledge injection in LLMs
via self-distillation.Transactions on Machine Learning Research, 2025.
Neal Gregory Lawton, Alfy Samuel, Anoop Kumar, and Daben Liu. A comparison of independent and joint
fine-tuning strategies for retrieval-augmented generation.arXiv preprint arXiv:2510.01600, 2025.
Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich
Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, et al. Retrieval-augmented generation for knowledge-
intensive nlp tasks.Advances in neural information processing systems, 33:9459–9474, 2020.
Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng,
Chenyu Zhang, Chong Ruan, et al. Deepseek-v3 technical report.arXiv preprint arXiv:2412.19437, 2024.
Alex Mallen, Akari Asai, Victor Zhong, Rajarshi Das, Daniel Khashabi, and Hannaneh Hajishirzi. When
not to trust language models: Investigating effectiveness of parametric and non-parametric memories. In
Anna Rogers, Jordan Boyd-Graber, and Naoaki Okazaki (eds.),Proceedings of the 61st Annual Meeting of
the Association for Computational Linguistics (Volume 1: Long Papers), pp. 9802–9822, Toronto, Canada,
July 2023. Association for Computational Linguistics.
Saurav Muralidharan, Sharath Turuvekere Sreenivas, Raviraj Joshi, Marcin Chochowski, Mostofa Patwary,
Mohammad Shoeybi, Bryan Catanzaro, Jan Kautz, and Pavlo Molchanov. Compact language models via
pruning and knowledge distillation.Advances in Neural Information Processing Systems, 37:41076–41102,
2024.
Korbinian Randl, Guido Rocchietti, Aron Henriksson, Ziawasch Abedjan, Tony Lindgren, and John
Pavlopoulos. Quantifying retriever-generator alignment in RAG with local explanations. InFindings
of the Association for Computational Linguistics: EMNLP 2026, pp. 52217–52241. Association for Com-
putational Linguistics, 2026.
Weijia Shi, Sewon Min, Michihiro Yasunaga, Minjoon Seo, Richard James, Mike Lewis, Luke Zettlemoyer,
and Wen-tau Yih. REPLUG: Retrieval-augmented black-box language models. InProceedings of the 2024
Conference of the North American Chapter of the Association for Computational Linguistics: Human Lan-
guage Technologies (Volume 1: Long Papers), pp. 8371–8384. Association for Computational Linguistics,
2024.
ZhengliangShi, LingyongYan, WeiweiSun, YueFeng, PengjieRen, XinyuMa, ShuaiqiangWang, DaweiYin,
Maarten de Rijke, and Zhaochun Ren. Direct retrieval-augmented optimization: Synergizing knowledge
selection and language models.ACM Transactions on Information Systems, 44(4):1–30, 2026.
Qwen Team. Qwen2.5 technical report.arXiv preprint arXiv:2412.15115, 2024.
Zilin Xiao, Qi Ma, Chun-cheng Jason Chen, Xintao Chen, Avinash Atreya, Hanjie Chen, and Vicente Or-
donez. Learning to reason by analogy via retrieval-augmented reinforcement fine-tuning. InFindings of
the Association for Computational Linguistics: EMNLP 2026, pp. 28723–28740. Association for Compu-
tational Linguistics, 2026.
Zhilin Yang, Peng Qi, Saizheng Zhang, Yoshua Bengio, William Cohen, Ruslan Salakhutdinov, and Christo-
pher D. Manning. HotpotQA: A dataset for diverse, explainable multi-hop question answering. In Ellen
Riloff, David Chiang, Julia Hockenmaier, and Jun’ichi Tsujii (eds.),Proceedings of the 2018 Conference on
Empirical Methods in Natural Language Processing, pp. 2369–2380, Brussels, Belgium, October-November
2018. Association for Computational Linguistics.
11

JianyiZhang, AashiqMuhamed, AdityaAnantharaman, GuoyinWang, ChangyouChen, KaiZhong, Qingjun
Cui, Yi Xu, Belinda Zeng, Trishul Chilimbi, et al. Reaugkd: Retrieval-augmented knowledge distillation
for pre-trained language models. InProceedings of the 61st Annual Meeting of the Association for Com-
putational Linguistics (Volume 2: Short Papers), pp. 1128–1136, 2023.
TianjunZhang, ShishirGPatil, NamanJain, ShengShen, MateiZaharia, IonStoica, andJosephE.Gonzalez.
RAFT: Adapting language model to domain specific RAG. InFirst Conference on Language Modeling,
2024a.
Zihan Zhang, Meng Fang, and Ling Chen. Retrievalqa: Assessing adaptive retrieval-augmented generation
for short-form open-domain question answering, 2024b.
Jiawei Zhou and Lei Chen. Openrag: Optimizing rag end-to-end via in-context retrieval learning. InICLR
Workshop on Navigating and Addressing Data Problems for Foundation Models, 2025.
A Method pipeline
Algorithm 1Pure Distillation for generation
1:Input:(Warm-started) student LMθ S, (warm-started) student retrieverϕ S; teacher retrieverϕT,
training data{(q i,ai,yT
i)}N
i=1learning ratesη θ,ηϕ; hyperparameterλ; index refresh intervalR
2:Initialize corpus index withϕ S
3:foriterationsi= 1,...,Ndo
4:ifi>0andimodR= 0then
5:Re-encode corpus for documentsDwith currentϕ S
6:end if
7:DK(qi;ϕS)←Top-Kdocuments from index
8:L←Lgen
distill +λLret
distill
9:Updateθ S←θS−ηθ∇θSLgen
distill
10:Updateϕ S←ϕS−ηϕ∇ϕSLret
distill
11:end for
12:Return: Student LMθ S, student retrieverϕ S
Algorithm 2Joint fine-tuning for generation and retrieval
1:Require:(Warm-started) student LMθ S, (warm-started) student retrieverϕ S, teacher retrieverϕT,
training data{(q i,ai,yT
i)}N
i=1
2:Require:hyperparameterα,β,λ; learning ratesη θ,ηϕ; index refresh intervalR
3:Initialize corpus index withϕ S
4:foriterationsi= 1,...,Ndo
5:ifi>0andimodR= 0then
6:Re-encode corpus for documentsDwith currentϕ S
7:end if
8:DK(qi;ϕS)←Top-Kdocuments from index
9:ComputeLgen
distill,Ljoint
distill,Lret
distill,Lground
10:L←Lgen
distill +αLjoint
distill +βL ground +λLret
distill
11:Updateθ S←θS−ηθ∇θSL
12:Updateϕ S←ϕS−ηϕ∇ϕSL
13:end for
14:Return: Student LMθ S, student retrieverϕ S
12

B Implementation details
PromptIn experiments, we use the following prompt for the generative model to generate an answer given
a question and concatenated context documents.
Table 8: Prompts for QA datasets.
System Prompt:You are an expert problem-solving agent with access to retrieved documents. Use
the provided context to answer the question. You may reason step-by-step.
Format each reasoning as:
Thought:<your reasoning>
Repeat Thought as many times as needed, then finish with:
Final Answer:<concise answer to the original question>
C Additional Results
Figure 1: RetrievalQA results across evaluation metrics. (H) and (P) report performance on RetrievalQA
for models trained on HotPotQA and PopQA.
Table 9: RetrievalQA: EM by Data Source.
Base model with RAG Model trained on HotPotQA Model trained on PopQA
freshqa 0 0.0741 0.1852
popqa 0.0229 0.4042 0.3682
realtimeqa 0.0904 0.2926 0.3883
toolqa 0.0267 0.2667 0.1333
triviaqa 0.0367 0.3185 0.3586
Generality across RetrievalQA data sources.We will further evaluate the generality of the proposed
method by analyzing RetrievalQA results across data sources including FreshQA, PopQA, RealtimeQA,
13

Figure 2: PopQA results across evaluation metrics. Joint optimization achieves consistent improvements
over PD.
Figure 3: HotPotQA results across evaluation metrics. Joint optimization achieves consistent improvements
over PD.
ToolQA, and TriviaQA. This analysis can help determine whether student-aware retrieval distillation im-
proves uniformly across different types of QA tasks, or whether the gain is concentrated in specific subsets
with stronger retrieval dependence. The results are shown in Tables 9, 10, 11, and 12. An interesting
observation is that the model trained on HotPotQA achieves better performance on the PopQA subset of
RetrievalQA than the model trained on PopQA. One possible reason is that RetrievalQA shares its retrieval
corpus with HotPotQA, so training on HotPotQA may improve the model’s ability to retrieve evidence
from the same corpus. In addition, the PopQA subset in RetrievalQA differs from the original PopQA in
formatting or retrieval difficulty.
14

Table 10: RetrievalQA: F1 by Data Source.
Base model with RAG Model trained on HotPotQA Model trained on PopQA
freshqa 0.0872 0.1984 0.2581
popqa 0.2095 0.5253 0.5199
realtimeqa 0.1857 0.4072 0.5174
toolqa 0.1335 0.3770 0.3862
triviaqa 0.2024 0.4226 0.4511
Table 11: RetrievalQA: Precision by Data Source.
Base model with RAG Model trained on HotPotQA Model trained on PopQA
freshqa 0.0537 0.1742 0.2474
popqa 0.1429 0.5004 0.4853
realtimeqa 0.0535 0.3781 0.4935
toolqa 0.0899 0.3493 0.3140
triviaqa 0.1466 0.3968 0.4289
Table 12: RetrievalQA: Recall by Data Source.
Base model with RAG Model trained on HotPotQA Model trained on PopQA
freshqa 0.3117 0.3333 0.3086
popqa 0.5848 0.6518 0.6764
realtimeqa 0.4873 0.6256 0.6230
toolqa 0.4167 0.5156 0.6233
triviaqa 0.5542 0.5497 0.5525
15