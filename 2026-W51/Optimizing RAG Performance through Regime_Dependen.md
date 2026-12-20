# Optimizing RAG Performance through Regime-Dependent Causal Modeling

**Authors**: Wioletta Stobieniecka, Łukasz Wolański, Zmnako Awrahman, Bartosz Wieciech, Marcin Czelej, Victor Hugo Jaramillo Velasquez

**Published**: 2026-12-16 10:13:02

**PDF URL**: [https://arxiv.org/pdf/2612.26285v1](https://arxiv.org/pdf/2612.26285v1)

## Abstract
Retrieval-Augmented Generation (RAG) systems combine information retrieval with large language models to improve grounding, factual consistency, and domain adaptation. In practice, RAG performance depends on a heterogeneous set of interacting design choices, including chunking strategy, embedding models, retrieval methods, reranking, and generator selection, making configuration optimization costly and difficult to interpret.
  We propose a regime-dependent causal modeling framework for analyzing how RAG configurations affect downstream performance. The framework represents the RAG pipeline as a Structural Causal Model, in which discrete architectural choices define operational regimes and continuous hyperparameters act conditionally within those regimes. To estimate the performance mechanism, we employ an interaction-aware generalized additive model that captures nonlinear and regime-dependent effects while supporting interventional and counterfactual reasoning over structurally valid configuration changes.
  Using 315 experimentally generated RAG configurations evaluated on the COVID-QA benchmark, we demonstrate that estimated performance effects are highly configuration-dependent. Counterfactual analysis of the top-7 retained alternatives per configuration identifies language model selection, chunking strategy, and retrieval strategy as the main sources of estimated improvement potential. Language model modifications exhibit the largest average counterfactual gains, while chunking modifications provide broadly applicable improvement opportunities. Retrieval strategy exhibits substantial effect heterogeneity, whereas retrieval depth offers more moderate improvements and reranker selection shows comparatively limited benefits. These findings demonstrate how regime-aware causal modeling can identify promising configuration changes and support configuration-specific RAG optimization.

## Full Text


<!-- PDF content starts -->

Optimizing RAG Performance through
Regime-Dependent Causal Modeling
Wioletta Stobieniecka∗Lukasz Wolanski†Zmnako Awrahman
Bartosz Wieciech Marcin Czelej Victor Hugo Jaramillo Velasquez
Amazon Web Services (AWS)
Abstract
Retrieval-Augmented Generation (RAG) systems combine information retrieval
with large language models to improve grounding, factual consistency, and domain
adaptation. In practice, however, RAG performance depends on a heterogeneous
set of interacting design choices, including chunking strategy, embedding mod-
els, retrieval methods, reranking, and generator selection, making configuration
optimization costly and difficult to interpret.
We propose a regime-dependent causal modeling framework for analyzing how
RAG component configurations affect downstream system performance. The
framework represents the RAG pipeline as a Structural Causal Model (SCM), in
which discrete architectural choices define operational regimes and continuous
hyperparameters act conditionally within those regimes. To estimate the perfor-
mance mechanism, we employ an interaction-aware generalized additive model that
captures nonlinear and regime-dependent effects while supporting interventional
and counterfactual reasoning over structurally valid configuration changes.
Using 315 experimentally generated RAG configurations evaluated on the COVID-
QA question-answering benchmark, we demonstrate that estimated performance
effects are highly configuration-dependent. Counterfactual analysis of the top- 7re-
tained alternatives per configuration identifies language model selection, chunking
strategy, and retrieval strategy as the main sources of estimated improvement poten-
tial. Language model modifications exhibit the largest average counterfactual gains,
while chunking modifications provide broadly applicable improvement opportuni-
ties. Retrieval strategy exhibits substantial effect heterogeneity, whereas retrieval
depth offers more moderate improvements and reranker selection shows compar-
atively limited benefits. These findings demonstrate how regime-aware causal
modeling can move beyond predictive performance estimation to identify promis-
ing configuration changes and support more principled, configuration-specific
optimization of RAG systems.
Keywords:Retrieval-Augmented Generation, structural causal models, causal inference, counterfac-
tual reasoning, chunking, hybrid search, reranking, large language models
1 Introduction
Retrieval-Augmented Generation (RAG) has emerged as a widely adopted architecture for building
knowledge-grounded large language model (LLM) applications [ 1,2]. In a typical RAG pipeline,
source documents are transformed into searchable representations during ingestion and relevant
evidence is retrieved at inference time to condition the response generation process. By augmenting
∗Main contributor. Email:splwis@amazon.com
†Main contributor
arXiv:2612.26285v1  [cs.LG]  16 Dec 2026

autoregressive language models with external retrieval mechanisms, RAG systems can improve
factual consistency, reduce reliance on purely parametric knowledge, and support adaptation to
evolving or domain-specific corpora [ 3]. However, this architecture also introduces a large and highly
structured configuration space spanning chunking strategies, embedding models, retrieval regimes,
reranking components, and generation models.
A practical RAG system includes multiple interacting components: document parsing, chunking,
dense or sparse embedding, vector indexing, retrieval, optional reranking, and answer generation.
Each component exposes configuration choices and hyperparameters, such as chunk size, overlap,
embedding model, search type, number of retrieved documents, utilized reranker model, and generator
model. These choices do not act independently. For example, the effect of chunk size depends on
the chunking strategy, the effect of a dense embedding model depends on whether the system uses
dense or hybrid search, and the benefit of reranking depends on the retrieval regime and number of
retrieved passages.
This conditional structure makes RAG optimization difficult. Exhaustively evaluating all admissible
configurations is often computationally infeasible due to the size and conditional structure of the
intervention space and the choice of one setting impacts the choice of settings in the downstream
dependant elements. At the same time, purely correlational analyses provide limited insight into
which configuration changes actually drive downstream performance differences. In practice, a
relevant question is often not only which configurations performed well in observed experiments,
but what would happen if a specific system were modified in a particular way while preserving the
surrounding operational regime.
To address this problem, we model the RAG configuration analysis as a structured intervention-
response modeling task. We use a limited number of experimentally evaluated configurations to
estimate a regime-dependent structural response model that can subsequently be used for scalable
counterfactual evaluation over previously unevaluated but admissible configurations. Each configura-
tion variable is interpreted as a potential intervention target, while the downstream evaluation metric
is treated as the system outcome.
Because many hyperparameters are only meaningful under specific upstream design choices, we
represent the RAG pipeline as a regime-dependent Structural Causal Model (SCM), where discrete
architectural decisions define operational regimes and continuous or quasi-continuous hyperparame-
ters act conditionally within those regimes. Unlike classical observational causal inference settings,
the upstream intervention structure in the present framework is specified by experimental design
rather than inferred from observational data. Consequently, the SCM is used primarily as a formal
framework for modeling structured interventions, regime-dependent response mechanisms, and
counterfactual configuration changes in configurable RAG systems.
Structural Causal Models (SCMs) provide a principled framework for reasoning about interven-
tions, counterfactuals, and heterogeneous response mechanisms [ 5,6]. To estimate the downstream
structural response equation, we employ a Generalized Additive Model (GAM), a semiparametric
modeling framework originally introduced by Hastie and Tibshirani [ 7] and later extensively devel-
oped by Wood [ 8]. GAMs are particularly well suited for this setting because they combine nonlinear
expressiveness with interpretable smooth effects, allowing localized analysis of regime-dependent
configuration effects while avoiding the opacity of highly overparameterized black-box estimators.
Our contributions are as follows:
•We formulate RAG configuration analysis as a regime-dependent structural intervention
problem in which valid configuration changes are constrained by operational retrieval and
chunking regimes.
•We introduce a hybrid semiparametric Structural Causal Model (SCM) for configurable
RAG systems, combining experimentally specified intervention mechanisms with a learned
regime-dependent structural response equation.
•We estimate the downstream response mechanism using an interaction-aware generalized
additive model (GAM), enabling interpretable modeling of nonlinear and heterogeneous
configuration effects.
2

Figure 1: Stages and components of a RAG system. The vector database connects ingestion and
inference by storing document chunks as searchable representations.
•We demonstrate how a limited number of experimentally evaluated RAG configurations
can be used to construct a structural response model supporting scalable counterfactual
evaluation over previously unevaluated admissible configurations.
•We provide empirical evidence that RAG performance effects are strongly regime-dependent,
with chunking strategy and retrieval regime changes often producing substantially larger
effects than isolated local hyperparameter adjustments.
2 Background
2.1 Retrieval-Augmented Generation
A RAG system can be divided into two phases: ingestion and inference.
During ingestion, documents are parsed, split into chunks, embedded into vector representations, and
stored in a searchable knowledge base. The complexity of this phase depends on document structure,
file format, modality, domain-specific semantics, and the chunking strategy used to segment the
content.
During inference, the system receives a user query and executes two high-level steps. First, a retriever
identifies passages or documents that are likely to be relevant to the query. Second, a generator
conditions on the query and retrieved evidence to produce an answer.
Modern retrieval pipelines may use sparse search, dense search, or a hybrid combination of both.
Dense retrieval typically relies on bi-encoder embedding models trained with contrastive learning,
while sparse retrieval may use classical or transformer-based sparse representations. Hybrid search
combines both views of relevance and requires a fusion mechanism. A reranker may then be applied
as a refinement step. Unlike bi-encoders, rerankers commonly use cross-encoder architectures that
jointly encode the query and each candidate passage, producing more precise relevance scores at
higher computational cost.
Reranking is especially relevant because simply increasing the number of retrieved documents does
not necessarily improve final answer quality. Prior work on long-context behavior shows that language
models may fail to use relevant information effectively when it appears in unfavorable positions or
when the context window becomes saturated [ 9]. Thus, retrieval recall, context length, reranking
quality, and generation behavior interact in nontrivial ways.
2.2 Structural Causal Models
A Structural Causal Model represents a system through variables, structural equations, and exogenous
noise terms. For variablesX 1, . . . , X n, each variable is generated as
Xi=fi(Pa(X i), Ui),
3

where Pa(X i)denotes the direct causes of XiandUidenotes exogenous factors not explicitly mod-
eled such as difficulty of individual questions or randomness in LLM generation. The corresponding
Directed Acyclic Graph (DAG) encodes assumed causal dependencies between variables.
SCMs support reasoning about interventions. While observational conditioning, P(Y|X=x) ,
describes associations in observed data, interventional quantities, P(Y|do(X=x)) , describe the
effect of actively setting a variable to a value. This distinction is central when the goal is to evaluate
hypothetical configuration changes rather than merely summarize correlations among observed
configurations.
The proposed SCM is estimated from experimentally generated RAG configurations rather than
passive observational data. Consequently, causal effects are interpreted as responses to explicit system
design interventions within a constrained configuration space.
Our formulation is additionally related to modern semiparametric causal inference frameworks [ 6],
where structural equations may be approximated using flexible statistical estimators rather than
strictly parametric models. In this work, the downstream RAG performance mechanism is estimated
empirically while preserving the intervention and counterfactual semantics of the SCM.
2.3 Regime-Dependent Configuration Spaces
RAG hyperparameters form a structured intervention space. Some variables are globally defined,
such as generator model or search type. Others are only active in specific regimes. For example,
chunk size and overlap may be defined for word-based or sentence-based chunking, while semantic
chunking introduces different parameters such as breakpoint threshold, buffer size, and minimum
chunk size.
We therefore use the term regime-dependent SCM to describe an SCM in which at least one structural
equation varies as a function of discrete configuration variables. In this setting, causal effects are
conditional on the regime in which they are evaluated. A change in chunk size cannot be interpreted
independently of the active chunking strategy, and a change in embedding model cannot be interpreted
independently of the active search mode.
3 Related Work
Recent work has investigated how RAG configuration choices affect downstream performance. Hsia
et al. [ 11] introduce RAGGED, a framework for systematic RAG evaluation through controlled exper-
iments, component ablations, and large-scale benchmarking. Their work highlights the importance of
studying interactions between retrievers, language models, and context settings. Broader surveys of
retrieval-augmented generation systems further emphasize that retrieval quality, chunking strategy,
retrieval depth, and retrieval-conditioning mechanisms remain central determinants of downstream
generation performance [2, 4].
Kreß et al. [ 12] focus on retrieval-level evaluation and introduce a component-level benchmarking
framework for analyzing retrieval quality, retrieval size, and configuration sensitivity. Their results
emphasize that retrieval design is a major determinant of end-to-end RAG performance.
Li et al. [ 13] evaluate core RAG components, including retrieval granularity, chunking, retrieval
strategy, and model scale. They find that retrieval relevance and chunk-level design have substantial
impact on factuality and coherence, often producing larger gains than increasing generator model
size.
Ammar et al. [ 14] analyze how RAG hyperparameters affect both performance and efficiency. Their
experiments compare retrieval backends, chunking policies, overlap, reranking, and generation
parameters across multiple evaluation metrics. They show that retrieval backend and chunking policy
are among the strongest drivers of performance, while generation hyperparameter tuning often yields
diminishing returns after retrieval quality is improved.
These studies provide valuable empirical evidence, but they primarily rely on benchmarking and
correlational comparisons. In contrast, our work explicitly formulates RAG configuration analysis
as a causal problem, enabling valid reasoning about interventions and counterfactual configuration
changes under regime-specific constraints.
4

Table 1: RAG configuration space used for causal analysis. Ranges are written as (min,max,step)
where applicable.
Component Variable Values Active regime
Chunking Type semantic, sentence, word, recursive global
Chunking Chunk size word:(100,400,10); recursive:
(400,2500,50); sentence:(2,15,1)non-semantic
chunkers
Chunking Overlap bounded by chunk size word, sentence
Chunking Breakpoint threshold(60,90,5)semantic
Chunking Minimum chunk size(300,800)semantic
Chunking Buffer size(0,2)semantic
Dense embedding Model qwen3-0.6B [18], jina-embeddings-v2-base-en
[19]dense or hybrid
search
Sparse embedding Model splade-v3 [20] sparse or hybrid
search
Search Type dense, sparse, hybrid global
Search Retrieved documents(5,20,5)global
Reranking Model cohere.rerank-v3 [ 21], amazon.rerank-v1 [ 22], n/a inference
Generation LLM Claude Haiku 4.5 [23], Amazon Nova Pro [24] inference
4 Methodology
4.1 Experimental Data
The data used in this study consist of two components. The first component contains question-
answer pairs and reference documents for RAG evaluation. We use a dataset from RAGBench [ 15],
specifically Covid-QA [ 16], a question-answering dataset derived from scientific literature on COVID-
19 and annotated by biomedical experts.
The second component consists of sampled RAG configurations. In the ingestion stage, we sam-
ple configurations for document chunking and embedding. In the inference stage, we sample
configurations for retrieval, reranking, and generation. Generated answers are evaluated using
answer correctness and answer accuracy metrics from RAGAS [ 17] (version 0.3.9 ), which com-
bines LLM-based assessment with retrieval-oriented evaluation criteria. The evaluation employed
amazon.nova-micro-v1:0 as the language model judge, with temperature set to 0. Configuration-
level performance was computed by aggregating evaluation scores across the benchmark questions.
This aggregated score served as the outcome variable in the subsequent causal analysis.
4.2 Configuration Space
Table 1 summarizes the configuration space considered in this work. The space is not fully factorial, as
several variables are conditionally active depending on upstream architectural choices. For example,
semantic chunking activates breakpoint threshold, buffer size, and minimum chunk size, whereas
word, sentence, and recursive chunking activate chunk-size parameters with different units.
The dense embedding models also differ substantially in capacity: Qwen3-Embedding-0.6B con-
tains approximately 600 million parameters, compared with approximately 137 million for Jina
Embeddings v2 Base EN. Although these differences may affect retrieval quality and computational
requirements, model size is not treated as an independent causal variable. Instead, embedding model
selection is modeled as a categorical configuration choice.
4.3 Notation and Regime Structure
Let
X= (X(c), X(r), X(g))
represent the full configuration vector, where:
•X(c)denotes chunking-related variables,
•X(r)denotes retrieval and reranking variables,
5

•X(g)denotes generation-related variables.
We further define discrete governing regime variables
R= (R c, Rr),
whereR cdenotes the chunking regime andR rdenotes the retrieval regime.
Each regime activates a valid intervention subspace
X(R)⊆ X,
whereXdenotes the global configuration space.
For example:
• semantic chunking activates breakpoint threshold, buffer size, and minimum chunk size;
• word and sentence chunking activate chunk-size and overlap variables;
• dense retrieval activates dense embedding variables;
• sparse retrieval activates sparse embedding variables;
• hybrid retrieval activates both dense and sparse representations.
Inactive variables are treated as undefined rather than missing.
Definition (Admissible Intervention)
An intervention do(X=x) is admissible if all activated variables belong to the valid parameter
subspace induced by the governing regime variables:
x∈ X(R).
This formulation differs from unconstrained hyperparameter optimization because interventions are
evaluated conditionally within regime-specific configuration spaces.
4.4 Causal Formulation
LetYdenote the RAG performance outcome, measured as mean answer correctness. Let Xdenote
the vector of configuration variables.
We model the system as a regime-dependent Structural Causal Model (SCM) in which at least one
structural equation varies as a function of governing regime variables.
The upstream configuration variables are known by construction because they are sampled or de-
terministically constrained by the experimental design. The unknown component is the outcome
mechanism governing downstream RAG performance.
The outcome equation is written as
logit(Y) =f θr(Xr) +ε r,
where:
•rindexes the active configuration regime,
•Xrdenotes the active regime-specific configuration subspace,
•fθrdenotes the regime-dependent structural equation,
•εrdenotes an exogenous disturbance term.
This formulation explicitly allows different regimes to induce different structural mechanisms.
Consequently, causal effects are not assumed to be globally invariant across all RAG configurations.
The resulting SCM is hybrid in nature: upstream mechanisms are specified by experimental design,
while the downstream outcome mechanism is estimated empirically.
6

4.5 Outcome Model
We estimate the structural equation governing RAG performance using a Generalized Additive Model
(GAM) with a logit link.
The model is interpreted not merely as a predictive estimator but as an empirical approximation of
the structural mechanism associated with the outcome variable within the SCM.
The structural equation is given by
logit(Y) =β 0+∑︂
jfj(Xj) +∑︂
k,lfkl(Xk, Xl) +ε,
where:
•fj(·)denotes nonlinear smooth effects,
•fkl(·,·)denotes interaction smooths,
• andεdenotes an additive latent disturbance term.
Categorical variables include chunking type, retrieval type, embedding model, reranker model, and
generator model. Inactive variables are represented explicitly through regime-aware activation rules
rather than generic missing-value imputation.
Numerical variables are normalized within valid regime-specific ranges. For example, chunk size is
normalized separately for word, sentence, and recursive chunking strategies, while semantic-only
parameters remain inactive outside semantic chunking regimes.
The model includes:
• categorical main effects;
• global smooth effects for retrieval depth;
• chunking-regime-specific smooth functions;
• semantic-regime-specific smooth functions;
• interaction terms capturing retrieval-embedding and regime-dependent effects.
This formulation follows the broader class of semiparametric additive models introduced by Hastie
and Tibshirani [ 7] and later formalized extensively by Wood [ 8]. Within the present framework,
the GAM is interpreted not merely as a predictive model but as an empirical approximation of the
regime-dependent structural equation governing the downstream outcome variable. The use of GAMs
is motivated by several considerations.
First, GAMs provide nonlinear expressiveness while preserving interpretability of localized causal
effects. The use of flexible semiparametric estimators within structural causal frameworks is con-
sistent with modern causal inference literature emphasizing nonlinear and heterogeneous causal
mechanisms [5, 6].
Second, smooth terms allow visualization of regime-specific effects and interaction surfaces.
Third, interaction-aware smooths allow structural mechanisms to vary across operational regimes
rather than assuming globally invariant treatment effects.
Finally, GAMs provide substantially greater transparency than highly overparameterized black-box
estimators. Although neural architectures could approximate more complex nonlinear relationships,
they complicate interpretation of individual interventions and counterfactual responses.
4.6 Modeling Assumptions
The proposed SCM relies on the following assumptions.
Assumption 1 (Acyclicity).The configuration graph is a Directed Acyclic Graph (DAG).
Assumption 2 (Regime Validity).Activated variables are conditionally independent of inactive
variables given the governing regime variables.
7

Assumption 3 (Latent Additivity).The exogenous disturbance associated with the outcome variable
is additive on the latent logit scale.
Assumption 4 (Regime Stability).The learned structural equation is locally stable within the
evaluated configuration regimes.
Assumption 5 (Measurement Adequacy).The observed evaluation metrics provide sufficiently
informative approximations of downstream RAG quality.
4.7 Counterfactual Procedure
Counterfactual evaluation follows the standard three-step SCM procedure.
First, in the abduction step, we infer the unit-level disturbance from the observed configuration:
UY= logit(Y obs)−f θ(Xobs).
Second, in the intervention step, we apply a valid configuration change do(X=x cf). Regime
constraints are enforced during this step. For example, switching from sentence chunking to semantic
chunking deactivates sentence-specific chunk size and overlap variables and activates semantic-
specific parameters.
Third, in the prediction step, we evaluate the counterfactual outcome:
Ycf=σ(f θ(Xcf) +U Y),
whereσ(·)denotes the sigmoid function. The individual counterfactual effect is then
∆i=Y cf−Yobs,reconstructed .
We additionally define the expected regime-conditional intervention effect as
τ(r, x) =E[Y(do(X=x))−Y|R=r],
which measures the expected effect of an admissible intervention within a fixed operational regime.
This formulation follows the standard SCM interpretation of counterfactual reasoning introduced
by Pearl [ 5], where interventions modify structural equations while preserving latent exogenous
disturbances inferred during the abduction step.
5 Results
5.1 Model Diagnostics
We evaluate the fitted outcome model on both the latent logit scale and the observed outcome scale.
The latent residuals,
ε= logit(Y)−f θ(X),
are approximately centered around zero across fitted values and numerical predictors. Residual plots
do not show strong remaining nonlinear trends or major heteroskedasticity, suggesting that the model
captures the dominant structure in the evaluated configuration space.
The latent noise distribution is approximately Gaussian in the central quantiles, with moderate
deviations in the tails. Observed-scale residuals,
Y−σ(f θ(X)),
are also centered around zero and do not exhibit major calibration artifacts.
The fitted model achieves:
R2= 0.9318,RMSE = 0.0078,MAE = 0.0062.
These diagnostics support the use of the GAM-based structural equation for interventional and
counterfactual analysis within the sampled configuration space. However, effects in sparsely sampled
regimes should still be interpreted with appropriate caution.
8

5.2 Counterfactual Experiments
To investigate the potential for improving individual RAG pipeline configurations, we conducted
counterfactual experiments using the fitted structural causal model (SCM). For each observed config-
uration, we generated feasible counterfactual alternatives by modifying pipeline components while
preserving the estimated exogenous factors inferred during the abduction step. This abduction–action–
prediction procedure enables configuration-specific comparisons between observed and counterfactual
outcomes under the fitted model.
Counterfactual modifications were constrained by the structural dependencies of the RAG pipeline.
In particular, changes to higher-level architectural decisions required compatible assignments of
dependent hyperparameters, ensuring that the resulting configurations remained feasible.
For each observed configuration, candidate counterfactuals were ranked according to their estimated
individual effects on answer accuracy. The top- kalternatives were retained, with k= 7 . To examine
optimization opportunities at the component level without disclosing individual model comparisons,
the retained counterfactual modifications were grouped into five categories: language model selection,
chunking strategy, retrieval strategy, retrieval depth, and reranker selection.
For each observed configuration and component group, we identified the retained counterfactual
alternative with the largest estimated individual effect. This ensures that each configuration contributes
at most one observation to the component-level analysis, avoiding disproportionate weighting of
configurations with multiple retained alternatives from the same group. The selected effects were
subsequently aggregated across configurations.
Table 2 reports the coverage of each component group among the retained top- 7alternatives, the mean
baseline and counterfactual accuracy, the mean and median best counterfactual effects, their standard
deviations, the mean relative lift, and the percentage of configurations exhibiting a positive best effect.
For comparison, the table also reports the mean effect across retained alternatives, averaged first
within each configuration–component pair and then across configurations.
The mean observed accuracy across all 315 configurations is 37.39%. Counterfactual effects are com-
puted relative to the reconstructed outcome of each observed configuration, which, by construction,
recovers the observed outcome through the abduction step of the SCM. For each component group,
baseline accuracy is defined as the mean observed accuracy across configurations contributing to that
group’s aggregate, whereas counterfactual accuracy corresponds to the mean estimated outcome under
the best retained alternative within each configuration–component pair. Relative lift is calculated at
the individual configuration level before aggregation.
Except for coverage, all reported statistics are conditional on the component group appearing among
the retained top- 7alternatives. Consequently, component-specific baseline accuracies may differ due
to differences in the sets of contributing configurations. The reported statistics therefore characterize
the estimated optimization opportunities identified by the counterfactual selection procedure rather
than unconditional causal effects of modifying a component across all configurations.
Interpretation
The counterfactual analysis reveals differences in both the magnitude and prevalence of estimated
optimization opportunities across RAG pipeline components.
First, language model selection exhibits the largest mean best counterfactual improvement among
the examined component groups. Language model modifications appear among the retained top- 7
alternatives for 52.06% of evaluated configurations. Within this subset, mean accuracy increases
from an observed baseline of 36.13% to an estimated counterfactual accuracy of 38.26%, yielding a
mean best improvement of +2.12 percentage points and a mean relative lift of 6.27%. Furthermore,
82.93% of the covered configurations exhibit a positive estimated effect. However, the relatively
large standard deviation (2.48 pp) indicates substantial heterogeneity in the magnitude of these
improvements. Thus, language model selection represents an important optimization dimension,
although its benefits depend on the surrounding pipeline configuration.
Second, chunking strategy emerges as a particularly promising and broadly applicable optimization
dimension. Chunking-related modifications appear among the retained top- 7alternatives for all
evaluated configurations. Mean accuracy increases from an observed baseline of 37.39% to an
9

Table 2: Component-level counterfactual improvement analysis based on the top- 7retained alterna-
tives per observed configuration ( k= 7 ). Coverage denotes the percentage of configurations with at
least one retained alternative in the corresponding component group. Baseline and counterfactual
accuracy denote the mean observed and estimated counterfactual outcomes, respectively, across
contributing configurations. Best-effect statistics are calculated using the highest estimated individual
effect within each configuration–component pair. Mean candidate effect is calculated by first averag-
ing retained alternatives within each pair and then across configurations. Absolute effects are reported
in percentage points (pp). All outcome and effect statistics are conditional on component-group
coverage.
Component group Coverage (%) Baseline (%) CF accuracy (%) Mean best (pp) Median best (pp) SD (pp) Lift (%) Improved (%) Mean cand. (pp)
LLM selection 52.06 36.13 38.26 +2.12 +3.23 2.48 +6.27 82.93 +2.12
Chunking strategy 100.00 37.39 39.06 +1.67 +1.49 1.58 +4.63 90.48 +1.06
Retrieval strategy 97.78 37.46 38.76 +1.30 +0.14 1.88 +3.77 69.48 +1.26
Retrieval depth 97.46 37.46 38.03 +0.57 +0.89 0.89 +1.58 78.18 +0.57
Reranker selection 96.51 37.60 37.71 +0.11 +0.06 0.17 +0.31 67.11 0.00
estimated counterfactual accuracy of 39.06%. The mean best improvement reaches +1.67 percentage
points, with a median improvement of +1.49 percentage points and a mean relative lift of 4.63%.
Notably, 90.48% of configurations exhibit a positive best counterfactual effect, the highest proportion
among the examined component groups. These findings suggest that adjustments to document
segmentation can frequently improve downstream answer accuracy. Nevertheless, the standard
deviation of 1.58 pp indicates that the magnitude of these benefits remains configuration-dependent.
Third, retrieval strategy also contributes substantially to counterfactual improvement potential.
Retrieval-related modifications appear among the retained alternatives for 97.78% of configura-
tions. Within this subset, mean accuracy increases from an observed baseline of 37.46% to an
estimated counterfactual accuracy of 38.76%, yielding a mean best improvement of +1.30 percentage
points and a mean relative lift of 3.77%. However, the median best effect is only +0.14 pp, consider-
ably smaller than the mean, while the standard deviation reaches 1.88 pp. This difference indicates an
uneven distribution of estimated effects, with relatively large improvements in some configurations
and much smaller effects in others. Moreover, 69.48% of covered configurations exhibit positive
effects. These results reinforce the importance of configuration-dependent retrieval optimization
rather than assuming that a particular retrieval strategy is universally superior.
Fourth, retrieval depth provides more moderate improvement opportunities. Modifications to the
number of retrieved documents appear among the retained alternatives for 97.46% of configurations.
The mean best improvement is +0.57 percentage points, with a median effect of +0.89 pp and a
mean relative lift of 1.58%. Positive effects occur in 78.18% of covered configurations. Compared
with chunking and retrieval strategy, retrieval depth exhibits a lower standard deviation (0.89 pp),
suggesting a narrower distribution of estimated effects. These findings indicate that retrieval depth
can serve as an incremental optimization parameter, although improvements are not guaranteed across
all configurations.
Finally, reranker selection exhibits the smallest mean best counterfactual effect. Although reranker-
related modifications appear among the retained top- 7alternatives for 96.51% of configurations, the
mean best improvement is only +0.11 percentage points, corresponding to a 0.31% relative lift. The
median best effect is +0.06 pp, and 67.11% of covered configurations exhibit a positive effect. The
mean effect across retained reranker alternatives is approximately zero, indicating that the modest
benefits of the best selected modifications do not translate into a substantial average effect across
the evaluated alternatives. These results suggest that reranker selection offers comparatively limited
improvement potential within the examined configuration space.
Overall, the counterfactual experiments identify language model selection, chunking strategy, and
retrieval strategy as the most influential component groups in terms of estimated configuration-specific
improvement potential. Language model modifications yield the largest mean best effects, whereas
chunking modifications combine substantial estimated gains with universal coverage among the re-
tained alternatives and a high proportion of positive effects. Retrieval strategy exhibits meaningful but
more heterogeneous improvement opportunities, while retrieval depth provides smaller, incremental
benefits. Reranker selection shows comparatively limited gains.
10

Importantly, these findings do not imply that any individual component setting is universally optimal.
Rather, the variability of counterfactual effects demonstrates that performance improvements depend
on the observed pipeline configuration. The results therefore support the use of configuration-specific,
causally informed optimization strategies for RAG systems.
6 Limitations
The validity of counterfactual reasoning depends on the correctness of the assumed causal graph, the
regime structure, and the learned outcome mechanism. Although upstream variables are controlled
by experimental design, the outcome mechanism is estimated empirically and may omit higher-order
interactions or unmeasured sources of variation.
The present study also focuses on a limited configuration space and one public benchmark dataset.
Results may differ across domains, document types, retrieval backends, evaluation metrics, and
production constraints. In particular, sparse regimes with fewer observations may exhibit higher
uncertainty.
Finally, this work focuses on descriptive and diagnostic causal reasoning. It estimates the effects of
configuration changes but does not yet solve a full prescriptive optimization problem. Future work
could extend the framework toward constrained causal optimization, incorporating objectives such as
latency, cost, memory footprint, fairness, or environmental impact.
7 Future Work
Future work can extend the framework in several directions. First, broader benchmark coverage
would allow evaluation across domains with different document structures, retrieval characteristics,
and query distributions. Second, uncertainty-aware semiparametric causal estimation could provide
confidence intervals for interventional and counterfactual effects, improving the reliability of down-
stream decision-making under limited experimental budgets. Third, the SCM could be integrated with
multi-objective optimization to recommend admissible configurations under explicit cost, latency,
and quality constraints. Such an approach would support budget-aware RAG optimization, where
only a limited subset of configurations can be evaluated experimentally. Another promising direction
is reinforcement learning under causal and regime-dependent intervention constraints, where the
system learns adaptive configuration policies while respecting valid configuration dependencies. This
would enable continual RAG optimization in production environments where workloads, retrieval
conditions, and document collections evolve over time.
8 Conclusion
We presented a regime-dependent causal framework for analyzing and optimizing Retrieval-
Augmented Generation (RAG) systems. By representing the RAG pipeline as a Structural Causal
Model (SCM) and estimating its performance mechanism using an interaction-aware generalized
additive model, the framework enables interventional and counterfactual reasoning over structurally
valid configuration changes.
The empirical analysis demonstrates that RAG performance effects are highly configuration-
dependent. The counterfactual experiments identify language model selection, chunking strategy,
and retrieval strategy as the principal sources of estimated improvement potential. Language model
changes yield the largest average gains, while chunking modifications offer broadly applicable
improvement opportunities. Retrieval strategy exhibits substantial effect heterogeneity, whereas
retrieval depth provides more moderate gains and reranker selection shows comparatively limited
improvement potential. These findings suggest that RAG optimization should not be treated as
independent hyperparameter tuning, but rather as a structured causal problem governed by component
interactions and regime-specific constraints.
Overall, the proposed methodology provides a foundation for diagnosing RAG behavior, identifying
promising configuration changes, and prioritizing optimization experiments. Future work will investi-
gate the use of causal effect estimates for prescriptive configuration selection under computational,
11

latency, and operational constraints, as well as the generalizability of the framework across datasets
and RAG architectures.
References
[1]P. Lewis, E. Perez, A. Piktus, F. Petroni, V . Karpukhin, N. Goyal, H. Küttler, M. Lewis, W.-t.
Yih, T. Rocktäschel, S. Riedel, and D. Kiela. Retrieval-Augmented Generation for Knowledge-
Intensive NLP Tasks. InAdvances in Neural Information Processing Systems, volume 33, pages
9459–9474, 2020.
[2]Y . Gao, Y . Xiong, X. Gao, K. Jia, J. Pan, Y . Bi, Y . Dai, J. Sun, M. Wang, and H. Wang.
Retrieval-Augmented Generation for Large Language Models: A Survey.arXiv preprint
arXiv:2312.10997, 2023.
[3]U. Khandelwal, O. Levy, D. Jurafsky, L. Zettlemoyer, and M. Lewis. Generalization through
Memorization: Nearest Neighbor Language Models. InInternational Conference on Learning
Representations (ICLR), 2020.
[4]A. Sharma et al. Retrieval-Augmented Generation: A Comprehensive Survey of Architectures,
Enhancements, and Robustness Frontiers.arXiv preprint arXiv:2506.00054, 2025.
[5]J. Pearl.Causality: Models, Reasoning, and Inference. Cambridge University Press, 2nd edition,
2009.
[6]J. Peters, D. Janzing, and B. Schölkopf.Elements of Causal Inference: Foundations and
Learning Algorithms. MIT Press, 2017.
[7]T. Hastie and R. Tibshirani. Generalized Additive Models.Statistical Science, 1(3):297–318,
1986.
[8]S. Wood.Generalized Additive Models: An Introduction with R. Chapman and Hall/CRC, 2nd
edition, 2017.
[9]N. Liu, K. Lin, J. Hewitt, A. Paranjape, M. Bevilacqua, F. Petroni, and P. Liang. Lost in the
Middle: How Language Models Use Long Contexts.arXiv:2307.03172, 2023.
[10] A. J. Oche, A. G. Folashade, T. Ghosal, and A. Biswas. A Systematic Review of Key Retrieval-
Augmented Generation Systems: Progress, Gaps, and Future Directions.arXiv:2507.18910,
2025.
[11] J. Hsia, A. Shaikh, Z. Wang, and G. Neubig. RAGGED: Towards Informed Design of Scalable
and Stable RAG Systems.arXiv:2403.09040, 2024.
[12] A. Kreß, A. Lawall, and T. Zöller. Retrieval Performance in RAG Systems: A Component-Level
Evaluation Framework.arXiv:2501.12345, 2025.
[13] S. Li, L. Stenzel, C. Eickhoff, and S. A. Bahrainian. Enhancing Retrieval-Augmented Genera-
tion: A Study of Best Practices.arXiv:2501.07391, 2025.
[14] A. Ammar, A. Koubaa, O. Nacar, and W. Boulila. Optimizing Retrieval-Augmented Generation:
Analysis of Hyperparameter Impact on Performance and Efficiency.arXiv:2505.08445, 2025.
[15] R. Friel, M. Belyi, and A. Sanyal. RAGBench: Explainable Benchmark for Retrieval-Augmented
Generation Systems.arXiv:2407.11005, 2025.
[16] T. Möller, A. Reina, R. Jayakumar, and M. Pietsch. COVID-QA: A Question Answering Dataset
for COVID-19. InProceedings of the 1st Workshop on NLP for COVID-19 at ACL 2020, 2020.
[17] S. Es, J. James, L. Espinosa-Anke, and S. Schockaert. RAGAS: Automated Evaluation of
Retrieval Augmented Generation.arXiv:2309.15217, 2023.
[18] Y . Zhang, M. Li, D. Long, X. Zhang, H. Lin, B. Yang, P. Xie, A. Yang, D. Liu, J. Lin, F.
Huang, and J. Zhou. Qwen3 Embedding: Advancing Text Embedding and Reranking Through
Foundation Models.arXiv:2506.05176, 2025.
12

[19] M. Günther, J. Ong, I. Mohr, A. Abdessalem, T. Abel, M. K. Akram, S. Guzman, G. Mastrapas,
S. Sturua, B. Wang, M. Werk, N. Wang, and H. Xiao, “Jina Embeddings 2: 8192-Token
General-Purpose Text Embeddings for Long Documents,”arXiv preprint arXiv:2310.19923,
2023.
[20] C. Lassance, H. Déjean, T. Formal, and S. Clinchant. SPLADE-v3: New Baselines for SPLADE.
arXiv:2403.06789, 2024.
[21] Cohere Inc. Rerank-v3: Text Re-ranking Model. Technical documentation, 2024.
[22] Amazon Web Services. Amazon Rerank 1.0. Technical documentation, 2024.
[23] Anthropic. Claude Haiku 4.5 System Card. Technical report, 2025.
[24] Amazon Web Services. Amazon Nova Pro Model Card. Technical documentation, 2025.
13