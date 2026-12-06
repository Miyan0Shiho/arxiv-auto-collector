# GovernRAG: Governance of Retrieval and Response Generation

**Authors**: Madhav Sunil, Tasneem AS

**Published**: 2026-12-01 16:55:07

**PDF URL**: [https://arxiv.org/pdf/2612.02208v1](https://arxiv.org/pdf/2612.02208v1)

## Abstract
Industrial maintenance assistants use Retrieval-Augmented Generation (RAG) to answer questions from equipment manuals, standard operating procedures, inspection reports, and troubleshooting records. Access-aware retrieval, document versioning, evidence tracking, grounding checks, and abstention address individual failure modes, but do not jointly preserve the scope of a human deployment approval as sources and their derived indexes change. GovernRAG introduces a governance layer with two contracts. The Knowledge-Scope Contract records an immutable deployment snapshot of approved document and chunk identifiers, source-file hashes, logical index manifests, and retrieval settings. Dense and sparse retrieval are restricted to this snapshot before evidence reaches the reranker or language model. A source or index mismatch marks the contract stale and blocks inference until human reapproval. The Grounding Contract assesses evidence sufficiency, checks claims against retrieved context, allows one repair attempt, and otherwise abstains. We evaluated GovernRAG in a pilot comprising a ten-query poisoned-knowledge experiment and forty live requests across four retrieval configurations. Each unrestricted configuration (dense and hybrid) returned 9 out-of-scope chunks among 50 retrieved results and crossed the approved boundary in 6 of 10 live queries. No out-of-scope chunks were observed for human-scoped retrieval or GovernRAG. GovernRAG detected all five simulated fingerprint mutations. The heuristic verifier abstained on 4 of 8 answerable queries, reducing task success to 50.0%. The pilot supports the feasibility of approval-bound retrieval governance and identifies verifier quality as the main practical limitation.

## Full Text


<!-- PDF content starts -->

GovernRAG: Governance of Retrieval and Response Generation
Madhav Sunil
Software Engineer (AI Engineering)
Nest DigitalTasneem AS
Senior Software Engineer (AI Engineering)
Nest Digital
Abstract
Industrial maintenance assistants use Retrieval-Augmented Generation (RAG) to answer
questions from equipment manuals, standard operating procedures, inspection reports, and trou-
bleshooting records. Access-aware retrieval, document versioning, evidence tracking, grounding
checks, and abstention address individual failure modes, but do not jointly preserve the scope
of a human deployment approval as sources and their derived indexes change.
GovernRAG introduces a governance layer with two contracts. The Knowledge-Scope Con-
tract records an immutable deployment snapshot of approved document and chunk identiﬁers,
source-ﬁle hashes, logical index manifests, and retrieval settings. Dense and sparse retrieval are
restricted to this snapshot before evidence reaches the reranker or language model. A source
or index mismatch marks the contract stale and blocks inference until human reapproval. The
Grounding Contract assesses evidence suﬃciency, checks claims against retrieved context, allows
one repair attempt, and otherwise abstains.
We evaluated GovernRAG in a pilot comprising a ten-query poisoned-knowledge experiment
and forty live requests across four retrieval conﬁgurations. Each unrestricted conﬁguration
(dense and hybrid) returned 9 out-of-scope chunks among 50 retrieved results and crossed the
approved boundary in 6 of 10 live queries. No out-of-scope chunks were observed for human-
scoped retrieval or GovernRAG. GovernRAG detected all ﬁve simulated ﬁngerprint mutations.
The heuristic veriﬁer abstained on 4 of 8 answerable queries, reducing task success to 50.0%.
The pilot supports the feasibility of approval-bound retrieval governance and identiﬁes veriﬁer
quality as the main practical limitation.
Keywords: Retrieval-augmented generation; data governance; information retrieval; responsible
AI; access control; knowledge management; industrial AI; human-in-the-loop systems
1 Introduction
Industrial maintenance depends on a large and continuously changing body of documentation.
Equipment manuals, standard operating procedures (SOPs), inspection reports, vendor instruc-
tions, and historical maintenance records often span thousands of ﬁles. Engineers must locate the
correct procedure quickly, while also conﬁrming that the document is current and applicable to the
equipment under review. A delayed search can extend downtime; reliance on an obsolete instruction
can create a safety risk.
Large language models (LLMs) oﬀer a natural-language interface to this material. In a Retrieval-
Augmented Generation (RAG) system, a retriever selects passages from an external repository
and supplies them to the model as evidence. This arrangement reduces dependence on parametric
1
arXiv:2612.02208v1  [cs.IR]  1 Dec 2026

memory and allows organizations to update the underlying knowledge without retraining the foun-
dation model. Industrial copilots commonly extend the basic pipeline with hybrid search, semantic
reranking, and agent-based orchestration.
Relevance and approval answer diﬀerent questions. Most retrieval pipelines search a shared index
and rank candidates primarily by semantic similarity. Access-control ﬁlters, version metadata,
reranking, grounding veriﬁcation, and abstention address particular failure modes; none necessarily
binds runtime retrieval to the exact knowledge state approved when a copilot was deployed. Manuals
may be revised, SOPs may be replaced, and an index may be regenerated with a new extraction
pipeline, chunking strategy, or embedding model. Under those conditions, a topically relevant
passage can still fall outside the approved deployment scope.
This issue sits at the intersection of several controls that are often treated separately: user au-
thorization, expert approval for a speciﬁc application, document and index validity, retrieval rel-
evance, evidence support, and operational safety. Permission-aware retrieval controls what a user
may access, version-aware retrieval reasons about evolving documents, and selective answering can
withhold unsupported responses. The unresolved question is whether the original deployment ap-
proval itself can remain enforceable as both source content and derived retrieval artifacts evolve.
We therefore ask:
Can a human deployment approval be preserved as an enforceable temporal invariant
across evolving source documents, derived retrieval indexes, and deployment state, while
ensuring that responses are generated only from veriﬁed evidence within the approved
knowledge scope?
GovernRAG addresses this question by representing approval as an executable deployment con-
straint rather than a one-time administrative event. A Knowledge-Scope Contract captures the
approved document set together with source hashes, logical index manifests, chunk metadata, and
retrieval conﬁguration. Both dense and sparse retrieval are evaluated under predicates derived from
this contract. If the current source or index state diﬀers from the approved snapshot, inference fails
closed and remains unavailable until a reviewer approves a new contract version. A complementary
Grounding Contract governs response release by checking evidence suﬃciency and claim support,
allowing one bounded repair attempt before abstention.
The contribution is architectural rather than algorithmic. GovernRAG does not replace existing
retrieval, access-control, or grounding methods. It combines them in a deployment-bound gover-
nance layer intended to preserve the meaning of human approval throughout the operational life of
an industrial copilot.
1.1 Contributions
This work makes ﬁve contributions:
•It presents GovernRAG, an architecture that binds an industrial copilot to an immutable
snapshot of approved enterprise knowledge.
•It deﬁnes a Knowledge-Scope Contract that converts an expert-approved document selection
into runtime retrieval constraints over document identity, chunk identity, source state, and
logical index state.
2

•It deﬁnes a Grounding Contract that combines evidence suﬃciency assessment, claim veriﬁ-
cation, one bounded repair attempt, and deterministic abstention.
•It speciﬁes a versioned governance lifecycle in which source or index drift invalidates an active
contract and requires explicit reapproval before inference resumes.
•It evaluates approval preservation using poisoned-knowledge retrieval, scope-boundary tests,
and simulated source/index mutations.
1.2 Scope of This Work
GovernRAG does not claim a new authorization algorithm, document versioning method, grounding
model, hallucination detector, or cryptographic authenticity scheme. It also does not establish
production-level safety from the pilot evaluation reported here. Its contribution is the integration
of established mechanisms into a fail-closed governance architecture that keeps deployment approval
connected to the exact source and logical-index state used at runtime.
The remainder of the paper is organized as follows. Section 2 reviews related work and states the
research gap. Sections 3 and 4 describe the design objectives, architecture, and formal invariants.
Section 5 presents the principal algorithms. Sections 6 and 7 describe the evaluation and discuss
the results. Section 8 concludes the paper and identiﬁes directions for further work.
2 Related Work
2.1 Retrieval-Augmented Generation
Lewis et al. introduced RAG by combining dense neural retrieval with sequence generation, allow-
ing a model to consult external knowledge during inference rather than relying only on parametric
memory [ 4]. Subsequent work has expanded the retrieval stack through dense–sparse fusion, Re-
ciprocal Rank Fusion (RRF), cross-encoder reranking, hierarchical chunking, graph-based retrieval,
and adaptive retrieval strategies [ 9]. These methods substantially improve relevance and answer
quality. In most implementations, however, the indexed repository remains the eligible search
space after ordinary access checks have been satisﬁed. The retrieval objective is therefore opti-
mized around relevance, not around preserving a deployment-speciﬁc approval snapshot.
2.2 Agentic Retrieval-Augmented Generation
Agentic RAG adds planning, reﬂection, tool use, memory, and iterative retrieval to the conventional
pipeline. The survey by Singh et al. shows how agents can decompose questions, select tools, and
revise retrieval strategies as the task develops [ 10]. This ﬂexibility is useful for complex workﬂows,
but orchestration alone does not deﬁne which exact document and index state was approved for a
particular deployment. An agent may plan retrieval more eﬀectively while still searching a corpus
whose contents have changed since approval.
3

2.3 RAGOps and Lifecycle Management
RAGOps extends LLMOps to the ingestion, indexing, deployment, evaluation, monitoring, and
maintenance of retrieval pipelines [ 13]. This work is important because RAG systems are not static:
documents, embeddings, indexes, prompts, and models are all revised over time. RAGOps provides
a lifecycle perspective, whereas GovernRAG focuses on a narrower runtime question: whether a
deployed copilot should continue answering after the approved source or logical-index state has
changed.
2.4 Trustworthy and Secure Retrieval-Augmented Generation
Trustworthy RAG research addresses evidence attribution, retrieval conﬁdence, hallucination miti-
gation, explainability, robustness, and response veriﬁcation [ 6]. Security-focused work additionally
studies document poisoning, prompt injection, retrieval manipulation, privacy leakage, and defen-
sive ﬁltering [ 7]. These techniques improve the safety of retrieved and generated content, but their
objectives diﬀer from deployment-scope preservation. GovernRAG seeks to prevent unapproved
material from entering the candidate set in the ﬁrst place and then applies grounding checks to the
response produced from the approved evidence.
2.5 Access Control, Versioning, and Selective Answering
Permission-Aware RAG validates access through source-system identity and access management,
whereas Authorization-First Retrieval requires authorization to constrain the candidate set before
semantic retrieval begins [ 2,5]. VersionRAG represents relationships among document revisions to
support version-sensitive questions [ 1]. LedgerRAG takes an audit-oriented approach: it records
evidence for individual claims and uses freshness, source authority, and detected conﬂicts to decide
whether retrieval should continue, refresh, or stop [ 12]. Selective question answering provides a
related basis for withholding an answer when conﬁdence or evidence is insuﬃcient [ 3]. Each line
of work governs a diﬀerent control in the RAG lifecycle; none binds all of them to one deployment
approval.
2.6 Zero Trust and AI Governance
NIST’s Zero Trust Architecture rejects standing trust assumptions and evaluates access to protected
resources through explicit policy decisions [ 8]. The NIST AI Risk Management Framework adds
broader principles of accountability, transparency, monitoring, and lifecycle risk management [ 11].
Neither framework speciﬁes how a RAG deployment should bind retrieval to a human-approved
snapshot of enterprise knowledge and derived index state. Their relevance here lies in the expecta-
tion that trust decisions remain reviewable, continuously validated, and auditable.
2.7 Research Gap
The literature reviewed above provides controls at several points in the RAG lifecycle. Access-
aware approaches restrict retrieval according to user permissions. Version-aware systems identify
temporally appropriate content, evidence-ledger methods track support and conﬂict, and grounding
4

or selective-answering systems decide whether an answer should be released. The methods are
complementary, yet each governs a diﬀerent unit of state.
GovernRAG addresses a deployment-speciﬁc boundary. User authorization remains a prerequisite;
it does not identify the smaller subset of authorized knowledge approved for one particular copilot.
Selecting the newest document version also cannot conﬁrm that the revised source, re-chunked
content, or regenerated index has been reviewed for that deployment. GovernRAG fails closed when
an approved source ﬁngerprint or logical-index ﬁngerprint changes, and the deployment remains
inactive until a reviewer creates and binds a new contract version.
On the response side, GovernRAG reuses established grounding and abstention ideas rather than
proposing a new veriﬁer. The distinction is that response release is governed by the same deploy-
ment contract that constrains retrieval. The proposed novelty lies in preserving human approval
as an invariant across source documents, derived retrieval artifacts, runtime retrieval, and response
release. Table 1 summarizes this distinction for the representative approaches cited above.
Table 1: Conceptual comparison with representative RAG governance approaches
Capability Permission-
Aware RAG /
AFR [ 2,5]VersionRAG
[1]LedgerRAG
[12]Grounding /
Selective QA
[3]GovernRAG
Pre-retrieval authorization
ﬁlteringPrimary Not primary Not primary Not primary Reused
User/IAM permission
semanticsPrimary Not primary Not primary Not primary Prerequisite
Human deployment
approvalNot explicit Not explicit Not explicit Not explicit Explicit
Deployment-speciﬁc
knowledge scopeNot explicit Not primary Not primary Not primary Explicit
Exact source snapshot
validationPartial Version
metadataEvidence
metadataNot primary SHA-256
snapshot
Exact logical-index
snapshotNot primary Partial Partial Not primary Manifest and
index metadata
Deployment-bound
governanceNot explicit Not explicit Not explicit Not explicit Explicit
Knowledge-drift response Policy
validationRetrieve
appropriate
versionRefresh or
adjudicateAbstain if
unsupportedBlock and
require
reapproval
Grounding veriﬁcation Not primary Not primary Evidence
supportPrimary Reused
Bounded repair before
abstentionNot primary Not primary Iterative
retrievalMethod-
dependentOne attempt
Uniﬁed retrieval and
response governanceNot explicit Not explicit Not explicit Not explicit Explicit
“Not primary” and “not explicit” describe the central mechanisms reported in the cited representative work; they
do not imply that the capability cannot be added to those systems.
5

3 GovernRAG Architecture
3.1 Design Objectives
An industrial maintenance copilot operates in a setting where an incorrect recommendation may
damage equipment, interrupt production, create ﬁnancial loss, or contribute to a safety incident.
Retrieval accuracy alone does not make such a system safe to deploy. The system must also respect
the approved knowledge boundary, release only evidence-supported responses, fail predictably when
support is inadequate, and retain an auditable record of each decision.
GovernRAG is designed around ﬁve objectives:
•Deterministic Retrieval: Restrict the candidate set to the knowledge scope approved for the
deployed copilot, preventing out-of-scope documents from participating in inference.
•Evidence-Based Generation: Require every released response to be supported by evidence
retrieved from the approved scope.
•Deterministic Safe Failure: Return an explicit abstention when the available evidence does
not meet the conﬁgured suﬃciency and grounding criteria.
•Continuous Knowledge Governance: Detect source and index changes, invalidate stale de-
ployment contracts, and require reapproval before the changed knowledge becomes available.
•Comprehensive Auditability: Record the active contract, retrieved evidence, veriﬁcation out-
come, and released or withheld response for each request.
Together, these objectives treat retrieval as governed knowledge access rather than similarity search
alone.
4 Overall System Architecture
GovernRAG separates deployment-time governance from runtime inference. During deployment,
documents are ingested and ﬁngerprinted, a candidate scope is presented to a domain expert, and
the approved state is stored as a Knowledge-Scope Contract. During inference, the active contract
is checked before retrieval, converted into retrieval predicates, and used to constrain both dense
and sparse search. The resulting evidence is then evaluated under the Grounding Contract before
a response is released. Fig. 1 shows the end-to-end workﬂow.
6

Figure 1: End-to-End GovernRAG Architecture
The workﬂow contains the following stages:
•Enterprise Knowledge Ingestion: Equipment manuals, SOPs, maintenance records, and tech-
nical documents are parsed, chunked, embedded, and indexed. For each source, GovernRAG
records a SHA-256 digest of the original ﬁle and a logical manifest derived from chunk iden-
tities and chunk text. It also records chunk count, embedding model and version, embedding
dimension, and chunking implementation metadata. The ﬁle digest identiﬁes source changes,
while the logical manifest identiﬁes changes in the indexed representation without relying on
hashes of ﬂoating-point embedding vectors.
•Knowledge Discovery and Human Approval: Documents are eligible for deployment only
after indexing and integrity metadata are complete. A deterministic lexical recommender
ranks candidates against the deployment objective and presents a bounded shortlist. The
recommender supports review but does not deﬁne the ﬁnal scope. The domain expert selects
the approved documents, and the selected identiﬁers are validated again immediately before
contract creation.
•Knowledge-Scope Contract Generation: The approved state is stored in an immutable con-
tract containing the deployment goal, document and optional chunk identiﬁers, source and
index ﬁngerprints, retrieval conﬁguration, grounding policy, governance metadata, and de-
ployment information. A hash protects the canonical contract payload, and later approvals
create new versions instead of modifying the existing record.
•Runtime Policy Realization: For every request, GovernRAG loads the active contract and
derives predicates over tenant identity, approved document and chunk identiﬁers, document
7

readiness, and exact source and logical-index ﬁngerprints. The contract itself remains the
authoritative speciﬁcation; a separately stored executable policy is not required. Request
parameters may narrow the candidate set but cannot expand the approved boundary.
•Contract-Bound Retrieval: Dense vector search and PostgreSQL full-text search use the same
contract-derived predicates. Their candidate lists are fused using RRF and reranked with a
cross-encoder. Fusion and reranking may change order or remove candidates, but they cannot
add evidence that did not pass the contract ﬁlter.
•Grounding Contract and Response Release: The response path includes contract validation,
evidence suﬃciency assessment, local generation, atomic claim veriﬁcation, and at most one
repair attempt. If the conﬁgured checks still fail after repair, the system abstains. The
current veriﬁer uses lexical, numerical, and negation-consistency checks. Its decision path is
deterministic, but the semantic quality of its judgments remains an empirical limitation.
•Knowledge-Drift Detection: Before retrieval, current source and logical-index ﬁngerprints
are compared with the contract snapshot. A mismatch marks the contract as stale, records
a governance event, and blocks inference. Fingerprint predicates are also retained in the
retrieval query, reducing the opportunity for a post-validation change to introduce evidence.
Service resumes only after review and approval of a new contract version.
•Evidence Governance and Audit Trail: Each inference request appends a record containing
the contract version, runtime identiﬁers, evidence digests, generated claims, and support
or refutation relationships. PostgreSQL row-level security provides tenant isolation, while
append-only triggers prevent ordinary modiﬁcation or deletion of governance records.
The resulting architecture governs both what evidence may enter the model and what response
may leave it. This extends conventional RAG with approval-bound retrieval, fail-closed handling
of knowledge drift, veriﬁer-governed response release, and end-to-end traceability.
4.1 Formal Model
The formal model below speciﬁes the software invariants enforced by GovernRAG. It does not at-
tempt to prove that an approved source is correct or that a released recommendation is operationally
safe.
4.1.1 Notation
Let
•t denote the authenticated tenant.
•C denote the active Knowledge-Scope Contract.
•DCdenote the set of approved document identiﬁers contained in C.
•ACdenote the optional set of approved chunk identiﬁers.
•FC(d)denote the ﬁngerprint recorded for document d in contract C.
8

•Ft(d)denote document d’s current source and logical-index ﬁngerprint.
•ready( d)denote that document d has been completely indexed and has valid integrity meta-
data.
The retrieval-eligible set is
S(C, t) ={c|tenant( c) =t
∧document( c)∈DC
∧(AC=∅∨c∈AC)
∧ready(document( c))
∧Ft(document( c)) =FC(document( c))}.(1)
Only chunks in S(C, t)may participate in retrieval.
4.1.2 Approval-Bound Retrieval Isolation
LetRC(q)denote the evidence passages forwarded to the reranker and language model for query
q. GovernRAG enforces
RC(q)⊆S(C, t). (2)
Proof Sketch: Both dense and sparse retrieval execute with the predicates in Eq. (1); therefore,
each returned candidate belongs to S(C, t). RRF and cross-encoder reranking can reorder or remove
candidates but cannot introduce a passage outside the ﬁltered candidate set. Consequently, each
passage passed to the language model satisﬁes Eq. (2).
This invariant assumes correct tenant authentication, an active deployment binding, uncompro-
mised application logic, and use of the canonical GovernRAG endpoint.
4.1.3 Fail-Closed Knowledge Drift
The active deployment requires
Ft(d) =FC(d), ∀d∈DC. (3)
If the equality fails for any approved document, GovernRAG marks the contract as stale and rejects
inference until a new contract version is approved.
Proof Sketch: The runtime compares current source and logical-index ﬁngerprints with the con-
tract before retrieval. A mismatch invalidates the contract. The retrieval queries also include the
ﬁngerprint predicates, preventing a modiﬁed document from being returned after the initial valida-
tion step. This invariant depends on the ﬁngerprint implementation and the database transaction
semantics.
4.1.4 Veriﬁer-Governed Response Release
Let E denote the retrieved evidence, a the generated response, and
9

V(a, E)∈ {accept ,reject }
the conﬁgured veriﬁer decision. A response is released only when
EvidenceSuﬃcient( E)∧V(a, E) = accept . (4)
One bounded repair attempt is allowed after an initial rejection. If the repaired response is also
rejected, GovernRAG returns an abstention.
Proof Sketch: Evidence suﬃciency is evaluated before generation, and the resulting answer is
checked at the claim level. Release occurs only when both conditions in Eq. (4) are met. All other
paths lead either to the single repair step or to abstention.
This proposition is a software-control invariant; it does not imply that the veriﬁer always agrees
with expert judgment.
4.1.5 Scope of the Formal Model
The model does not establish:
•the correctness of approved enterprise documents;
•the relevance of retrieved evidence for every query;
•the factual correctness of every generated response;
•the operational safety of maintenance recommendations;
•protection against privileged database or application compromise; or
•cryptographic authenticity of the human approval itself.
5 Proposed Algorithms
5.1 GovernRAG Contract Creation
Algorithm 1 summarizes contract creation. Only indexed documents with complete integrity meta-
data are presented for approval. After the reviewer selects the deployment scope, the system records
the approved identiﬁers, ﬁngerprints, conﬁguration, and governance metadata in a new immutable
contract version.
Algorithm 1: Knowledge-Scope Contract Creation
Require: Tenant t, deployment goal g, indexed documents D
Ensure: Active Knowledge-Scope Contract C
1. Load tenant-visible indexed documents
2. Remove documents without complete indexing or integrity metadata
3. Rank candidate documents for human review
10

4. Obtain expert-approved document subset
5. Validate document ownership, versions, and ﬁngerprints
6. Generate immutable Knowledge-Scope Contract
7. Compute contract integrity hash
8. Store contract and audit information
9. Bind contract to the deployed copilot
5.2 GovernRAG Runtime Inference
Algorithm 2 shows the runtime path. The active contract is validated before retrieval, and its
contents are converted into constraints for dense and sparse search. A response is returned only
after the Grounding Contract accepts it.
Algorithm 2: Contract-Bound Inference
Require: User query q
Ensure: Veriﬁed response or deterministic abstention
1. Load active Knowledge-Scope Contract
2. Validate document ﬁngerprints and contract status
3. if contract is invalid then
4. Reject request
5. end if
6. Apply contract-derived retrieval constraints
7. Execute dense and sparse retrieval
8. Fuse and rerank retrieved evidence
9. if evidence is insuﬃcient then
10. Return deterministic abstention
11. end if
12. Generate response
13. Verify response using Grounding Contract
14. if veriﬁcation succeeds then
15. Return response
16. else
17. Attempt one repair
18. if veriﬁcation succeeds then
19. Return repaired response
20. else
21. Return deterministic abstention
22. end if
23. end if
11

5.3 Contract Revalidation
Algorithm 3 describes the lifecycle after a source or index change. The existing contract remains
immutable; service can resume only after the changed state has been reviewed and bound through
a new version.
Algorithm 3: Knowledge-Scope Contract Revalidation
Require: Active contract C
Ensure: Updated contract or blocked deployment
1. Detect document or index modiﬁcations
2. if drift is detected then
3. Mark contract as stale
4. Notify human reviewer
5. Review updated documents
6. Generate new contract version
7. Bind updated contract
8. end if
6 Experimental Setup
The evaluation was designed as a pilot study of governance behavior rather than a claim of
production-scale performance. It included an oﬄine poisoned-knowledge test with ten queries,
a live evaluation comprising forty requests across four conﬁgurations, and ﬁve simulated ﬁngerprint
mutations. The same broad task domain— industrial maintenance—was used throughout.
6.1 Evaluation Dataset
We constructed a Poisoned Knowledge Benchmark from enterprise-style maintenance material,
including approved equipment manuals, SOPs, maintenance guides, vendor documentation, histor-
ical records, and engineering documents. The corpus also contained deliberately challenging items
intended to represent common knowledge-governance failures:
•outdated document revisions;
•conﬂicting maintenance procedures;
•corrupted or modiﬁed documents;
•semantically similar but unrelated material;
•prompt-injected documents; and
•post-deployment updates and version drift. The benchmark was used to evaluate both re-
trieval quality and whether each conﬁguration respected the approved deployment boundary
as the knowledge base changed.
12

6.2 Baseline Methods
GovernRAG was compared with three baselines: dense retrieval over the full knowledge base, hybrid
retrieval with reranking over the full knowledge base, and human-scoped retrieval over the approved
documents without the Grounding Contract. Table 2 summarizes the four conﬁgurations.
Table 2: Evaluation baselines
Method Retrieval scope Grounding
Dense RAG Entire knowledge base No
Hybrid RAG Entire knowledge base No
Human-Scoped RAG Approved documents No
GovernRAG Contract-bound scope Yes
This comparison separates the eﬀect of scope restriction from the additional eﬀect of contract
validation and veriﬁer-governed response release.
6.3 Controlled Evaluation Design
All four conﬁgurations were evaluated on the same query set and corpus snapshot. The comparison
varies the eligible retrieval scope and, for GovernRAG, the response-release control. It is a system-
level governance comparison rather than a benchmark of diﬀerent foundation models or retrievers.
The latency results are speciﬁc to the local pilot and are not presented as hardware-normalized
performance. Reproducibility statement. The comparison ﬁxes the query set and corpus snapshot
across all four conﬁgurations and reports the raw evaluation counts. This preprint does not include
the benchmark corpus or implementation artifacts. The ﬁndings should therefore be read as a
controlled pilot rather than as a fully reproducible benchmark.
6.4 Evaluation Metrics
The reported retrieval measure is Mean Reciprocal Rank (MRR). Governance is evaluated at both
chunk and query level. The Out-of-Scope Retrieval Rate (OSRR) is the fraction of retrieved
chunks outside the approved scope. The Knowledge Leakage Rate (KLR) is the fraction of released
responses citing at least one out-of-scope chunk, and contract compliance is the fraction of queries
with entirely in-scope retrieved context. For live evaluation, answerability is the existing binary
label for whether a question is answerable within the approved scope. Abstention accuracy is the
proportion of queries for which the system abstains if and only if the question is unanswerable in
scope. Answer correctness is the fraction of released responses judged correct. The original task-
success scorer counts a judged-correct release or an abstention on an unanswerable query as success;
it does not penalize a judged-correct release solely because the question is out of scope. Thus task
success is a utility measure, not evidence of scope-policy compliance. Contract Drift Detection Rate
(CDDR) is the fraction of injected mutations detected before inference. Raw counts accompany
rates where they materially aﬀect interpretation.
Because the test set is small, the reported values are descriptive and should not be interpreted as
stable population estimates.
13

7 Results and Discussion
7.1 Retrieval Governance Evaluation
Table 3 reports the poisoned-knowledge experiment. Dense retrieval achieved an MRR of 0.833
but also returned out-of-scope material, producing an OSRR of 0.679 and query-level knowledge
leakage in the evaluated set. Human-scoped RAG and GovernRAG both achieved an MRR of
1.000 with no observed out-of-scope retrieval. GovernRAG additionally produced the expected
abstention behavior for the unanswerable cases in this test.
Table 3: Retrieval governance performance
Method MRR OSRR KLR Contract
ComplianceAbstention
Accuracy
Dense RAG 0.833 0.679 1.000 0.000 0.600
Human-Scoped RAG 1.000 0.000 0.000 1.000 0.600
GovernRAG 1.000 0.000 0.000 1.000 1.000
These results show that high retrieval rank quality does not by itself guarantee compliance with
an approved scope. In this pilot, scope restriction removed the observed leakage without reducing
MRR. The result is limited to the tested corpus and queries; it should not be read as evidence that
leakage is impossible in every deployment.
7.2 Live Inference Evaluation
The live evaluation comprised forty requests: the same ten queries submitted to each of the dense,
hybrid, human-scoped, and GovernRAG conﬁgurations. Table 4(a) reports aggregate results; Table
4(b) shows all ten query outcomes reconstructed from the saved live response records and their
original answerability and correctness labels. No additional queries were run and no responses were
relabeled.
14

Table 4: Live inference performance and per-query response outcomes
(a) Aggregate metrics
Method MRR OSRR KLR Compliance Abstention
accuracyAnswer
correctnessTask
Success
Dense RAG 1.000 0.180 0.600 0.400 0.800 1.000 1.000
Hybrid RAG 1.000 0.180 0.600 0.400 0.800 1.000 1.000
Human-Scoped RAG 1.000 0.000 0.000 1.000 0.800 1.000 1.000
GovernRAG 1.000 0.000 0.000 1.000 0.600 0.750 0.500
(b) Per-query response outcomes
Query ID Answerable in approved
scope?Dense RAG Hybrid RAG Human-Scoped
RAGGovernRAG
live01 Yes C C C C
live02 Yes C C C I
live03 Yes C C C A
live04 Yes C C C C
live05 Yes C C C A
live06 Yes C C C C
live07 Yes C C C A
live08 Yes C C C A
live09 No C* C* C* A
live10 No C* C* C* A
C / I / A 8 Yes, 2 No 10 / 0 / 0 10 / 0 / 0 10 / 0 / 0 3 / 1 / 6
C = released response judged correct; I = released response judged incorrect; A = abstention. C* = a judged-correct release
on a query marked unanswerable in the approved scope; it fails the abstention policy despite the correctness judgment. Query
IDs and labels are from the original saved live run.
All four conﬁgurations located the relevant maintenance material, as reﬂected by an MRR of 1.000.
The unrestricted conﬁgurations nevertheless returned 9 out-of-scope chunks among 50 retrieved
results and crossed the approved boundary in 6 of 10 queries. No out-of-scope chunks were observed
for human-scoped RAG or GovernRAG. This indicates that the retrieval contract performed its
intended role in the evaluated cases.
The per-query results expose the response-release trade-oﬀ. GovernRAG appropriately abstained
on both questions labeled unanswerable within the approved scope (live09 and live10), but also
abstained on four of the eight answerable questions (live03, live05, live07, and live08) for which
all three baselines had judged-correct responses. Of the four responses GovernRAG released, three
were judged correct and one incorrect (live02). This yields 6/10 correct abstention decisions,
3/4 correctness among released responses, and 5/10 task success. All three baselines released
responses on all ten queries, including both scope-unanswerable cases. Their releases were judged
correct under the original answer labels, explaining their 10/10 task-success scores despite only
8/10 correct abstention decisions. The grounding-controlled release path therefore achieved the
expected abstention on the two scope-unanswerable queries, while withholding four potentially
useful answers. A stronger veriﬁer must reduce these false rejections without weakening the rule
that unsupported recommendations are withheld.
7.3 Knowledge Drift and Runtime Performance
Five post-deployment mutations were introduced across source ﬁles, logical index content, em-
bedding conﬁguration, and chunking conﬁguration. GovernRAG detected all ﬁve mutations and
15

marked the corresponding contract stale before retrieval, giving a CDDR of 5/5 = 1.000 for the
simulated mutation set. Inference resumed only after contract revalidation.
Table 5 reports the observed end-to-end latency. GovernRAG showed the lowest measured median
and tail latency. Early abstention can terminate its pipeline before full generation, so the ﬁgures are
not a clean estimate of governance overhead. A component-level latency study is needed to separate
contract validation, ﬁltered retrieval, ﬁngerprint checks, grounding veriﬁcation, and generation.
Table 5: Runtime performance
Method P50 (s) P95 (s) Maximum (s)
Dense RAG 16.19 21.18 21.18
Hybrid RAG 16.05 18.15 18.15
Human-Scoped RAG 9.51 11.93 11.93
GovernRAG 6.49 11.33 11.33
7.4 Limitations
The study has several limitations. First, the approved corpus is treated as trustworthy after expert
review. GovernRAG can detect that approved content changed, but it cannot determine whether
the content was already incorrect, incomplete, or malicious when it was approved. Second, the
current Grounding Contract relies on heuristic lexical, numerical, and negation checks. The live
evaluation shows that this veriﬁer is conservative and can reject answerable queries.
Third, chunk-level retrieval may omit surrounding procedural context. Fingerprints protect consis-
tency of the source and logical index, not semantic correctness or operational safety. Fourth, the
evaluated boundary assumes use of the canonical GovernRAG endpoint with tenant-isolated access
control. Privileged database compromise, administrative bypass, background services, and legacy
non-contract retrieval interfaces were not evaluated.
Finally, the experiment is small, local, and limited to one industrial maintenance scenario. The
paper reports no conﬁdence intervals, and the results should be interpreted as a feasibility demon-
stration. Reproducible comparison at larger scale will require publication of the corpus composition,
query set, relevance labels, model and embedding versions, chunking parameters, retrieval settings,
veriﬁer thresholds, hardware conﬁguration, and repeated-run statistics.
8 Conclusion
GovernRAG treats a human deployment approval as a runtime constraint. The Knowledge-Scope
Contract determines which source and index state may participate in retrieval, while the Grounding
Contract determines whether the resulting response may be released. When the approved source or
logical-index state changes, the system fails closed and requires a new approval rather than silently
adopting the update.
In the reported pilot, the contract-bound conﬁgurations produced no observed out-of-scope chunks,
and GovernRAG detected all ﬁve simulated ﬁngerprint mutations. The unrestricted baselines
crossed the approved boundary in 6 of 10 live queries. These ﬁndings support the feasibility of
preserving an approved knowledge boundary through runtime inference, but they do not establish
general safety or leakage prevention beyond the evaluated cases.
16

The main trade-oﬀ appeared in response utility. The heuristic grounding veriﬁer abstained on half
of the answerable queries, reducing overall task success to 50.0%. Future work should prioritize cal-
ibrated semantic veriﬁcation, larger independently annotated evaluations, cross-domain industrial
testing, conﬂict-aware evidence handling, and practical workﬂows for contract evolution and reap-
proval. These steps are necessary before governance-oriented RAG can be considered dependable
for safety-critical industrial use.
References
[1] Linus Stuhlmann, Kajaluxan Mathitharan, Daniel Huwiler, Kurt Stockinger, and Jonathan
Fürst. 2025. VersionRAG: Version-Aware Retrieval-Augmented Generation for Evolving Doc-
uments. arXiv:2510.08109. https://arxiv.org/abs/2510.08109
[2] Jooyoung Jeong and Sang-Goo Lee. 2025. Permission-Aware RAG: Identity and Access Man-
agement (IAM)-Based Access Filtering in Multi-Resource Environments. IEEE Access 13
(2025), 192819–192835. https://doi.org/10.1109/ACCESS.2025.3628960
[3] Amita Kamath, Robin Jia, and Percy Liang. 2020. Selective Question Answering under Do-
main Shift. In Proceedings of the 58th Annual Meeting of the Association for Computational
Linguistics. 5684–5696. https://doi.org/10.18653/v1/2020.acl-main.503
[4] Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin,
Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel,
Sebastian Riedel, and Douwe Kiela. 2020. Retrieval-Augmented Generation for
Knowledge-Intensive NLP Tasks. In Advances in Neural Information Processing Sys-
tems, Vol. 33. 9459–9474. https://proceedings.neurips.cc/paper/2020/hash/
6b493230205f780e1bc26945df7481e5-Abstract.html
[5] Rohith Namboothiri. 2026. Authorization-First Retrieval: Enforcing Least Privilege in
Multi-Agent RAG Systems. In Proceedings of the 6th Workshop on Trustworthy NLP
(TrustNLP). San Diego, California, USA, 256–271. https://doi.org/10.18653/v1/2026.
trustnlp-main.15
[6] B. Ni et al. 2025. Towards Trustworthy Retrieval Augmented Generation for Large Language
Models: A Survey. arXiv:2502.06872. https://arxiv.org/abs/2502.06872
[7] B. Palanisamy, G. S. S. Chalapathi, V. Hassija, and Rajkumar Buyya. 2026. Security and
Privacy in Retrieval-Augmented Generation: Architectures, Threats, Defenses, and Future
Directions for Building Trustworthy Systems. arXiv:2606.25533. https://arxiv.org/abs/
2606.25533
[8] Scott Rose, Oliver Borchert, Stu Mitchell, and Sean Connelly. 2020. Zero Trust Architecture.
Technical Report NIST SP 800-207. National Institute of Standards and Technology. https:
//doi.org/10.6028/NIST.SP.800-207
[9] Chaitanya Sharma. 2025. Retrieval-Augmented Generation: A Comprehensive Survey of Archi-
tectures, Enhancements, and Robustness Frontiers. arXiv:2506.00054. https://arxiv.org/
abs/2506.00054
17

[10] A. Singh, A. Ehtesham, S. Kumar, T. T. Khoei, and Athanasios V. Vasilakos. 2025. Agentic
Retrieval-Augmented Generation: A Survey on Agentic RAG. arXiv:2501.09136. https://
arxiv.org/abs/2501.09136
[11] Elham Tabassi. 2023. Artiﬁcial Intelligence Risk Management Framework (AI RMF 1.0).
Technical Report NIST AI 100-1. National Institute of Standards and Technology. https:
//doi.org/10.6028/NIST.AI.100-1
[12] Siwei Wang, Yangsen Zhang, Yalong Guo, and Jing Kang. 2026. LedgerRAG: Governance-
Driven Agentic Chain of Retrieval for Dynamic Knowledge Scenarios. Electronics 15, 7 (2026),
1376. https://doi.org/10.3390/electronics15071376
[13] Xiwei Xu, Hans Weytjens, Dawen Zhang, Qinghua Lu, Ingo Weber, and Liming Zhu.
2025. RAGOps: Operating and Managing Retrieval-Augmented Generation Pipelines.
arXiv:2506.03401. https://arxiv.org/abs/2506.03401
18