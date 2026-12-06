# ENCORE: Private Retrieval Beyond Vector Similarity

**Authors**: Yunki Kim, Sunpill Kim, Hyunjung Son, Jae Hong Seo

**Published**: 2026-12-02 10:51:57

**PDF URL**: [https://arxiv.org/pdf/2612.03596v1](https://arxiv.org/pdf/2612.03596v1)

## Abstract
Information retrieval (IR) is widely used to obtain information relevant to a query, and a query reveals what its user intends to do; in retrieval-augmented generation (RAG), every user prompt becomes such a query. Private retrieval (PR) hides the query from the IR server, but so far at a large cost in retrieval quality: with the same encoder, Tiptoe, PACMANN and PILLAR reach only 30-47%, 54-77% and 73-91% of the nDCG@10 of non-private exhaustive search on seven text corpora. All three decide their final order by vector similarity. IR systems, in contrast, generally add a second stage that reranks the candidates with a stronger scorer, such as a cross-encoder, and adding such a stage to an existing PR protocol is not enough, since its candidates miss too many relevant documents.
  This paper presents ENCORE, a two-stage PR protocol that selects candidates with quantized embedding vectors and reranks them with a cross-encoder; the client fetches the records of both stages through private information retrieval (PIR).
  Because ranking is the cross-encoder's job, finer quantization buys almost nothing: on NQ, raising the bit budget from one to four bits per dimension lifts ANN recall@10 from 73.4% to 90.0% and moves final nDCG@10 by at most 0.75 points. With two bits, the first-stage database is 12.6-13.0 times smaller than at full precision, and ENCORE reaches 94-109% of the nDCG@10 of non-private exhaustive search on the seven text corpora. Across these corpora, of up to 32.9M passages, and two cross-modal workloads, ENCORE has the highest nDCG@10 on eight of the nine, even when the same cross-encoder reranks the other protocols' candidates. On the text corpora and costed on the same PIR, the two protocols closest to it in quality need 2.8-31.7 times its communication and 1.0-14.5 times its server computation.

## Full Text


<!-- PDF content starts -->

ENCORE: Private Retrieval Beyond Vector Similarity
Yunki Kim∗†
Hanyang University
Seoul, South Korea
yunki@hanyang.ac.krSunpill Kim∗‡
Sookmyung Women’s
University
Seoul, South Korea
ksp0352@sookmyung.ac.krHyunjung Son†
Hanyang University
Seoul, South Korea
dk9050rx@hanyang.ac.krJae Hong Seo†§
Hanyang University
Seoul, South Korea
jaehongseo@hanyang.ac.kr
Abstract
Information retrieval (IR) is widely used to obtain information
relevant to a query, and a query reveals what its user intends to
do; in retrieval-augmented generation (RAG), every user prompt
becomes such a query. Private retrieval (PR) hides the query from
the IR server, but so far at a large cost in retrieval quality: with the
same encoder, Tiptoe, PACMANN and PILLAR reach only 30–47%,
54–77% and 73–91% of the nDCG@10 of non-private exhaustive
search on seven text corpora. All three decide their final order by
vector similarity. IR systems, in contrast, generally add a second
stage that reranks the candidates with a stronger scorer, such as a
cross-encoder, and adding such a stage to an existing PR protocol is
not enough, since its candidates miss too many relevant documents.
This paper presents ENCORE, a two-stage PR protocol that se-
lects candidates with quantized embedding vectors and reranks
them with a cross-encoder; the client fetches the records of both
stages through private information retrieval (PIR).
Because ranking is the cross-encoder’s job, finer quantization
buys almost nothing: on NQ, raising the bit budget from one to four
bits per dimension lifts ANN recall@10 from 73.4% to 90.0% and
moves final nDCG@10 by at most 0.75 points. With two bits, the
first-stage database is 12.6–13.0 times smaller than at full precision,
and ENCORE reaches 94–109% of the nDCG@10 of non-private
exhaustive search on the seven text corpora. Across these corpora,
of up to 32.9M passages, and two cross-modal workloads, ENCORE
has the highest nDCG@10 on eight of the nine, even when the
same cross-encoder reranks the other protocols’ candidates. On the
text corpora and costed on the same PIR, the two protocols closest
to it in quality need 2.8–31.7 times its communication and 1.0–14.5
times its server computation.
1 Introduction
Information retrieval (IR) is a fundamental building block in a wide
range of data-driven applications, including web search (e.g., Google
Search), e-commerce search [ 43], code search (e.g., GitHub Code
Search) [ 14], and retrieval-augmented generation (RAG) [ 33]. In
these applications, service providers maintain large collections
of data sources, allowing users to retrieve information relevant
to their needs. Users do not hold a copy of these collections: the
provider may not offer them for download, and even when it does, a
collection of millions of documents is large and keeps changing. In-
stead, they submit queries to providers, which search their corpora.
Providing high-quality search results that accurately reflect users’
∗Yunki Kim and Sunpill Kim contributed equally to this work.
†Department of Mathematics & Research Institute for Natural Science.
‡Department of Computer Science.
§Corresponding author.needs is essential for IR systems. To this end, they assign relevance
scores to data based on the user’s query and rank them. However,
scoring all data items exactly can be computationally expensive. To
balance retrieval quality and computational cost, IR systems often
employ an efficient method to select a set of candidates, followed by
a more accurate but computationally expensive method to rerank
them. A common reranker is a cross-encoder, a language model
that processes the query and each candidate together to capture
their contextual relationship [44].
Beyond retrieval quality, IR systems must also protect query pri-
vacy, as the queries may reveal sensitive information. Specifically,
web search queries may directly contain personal information (e.g.,
through ego-surfing) or indirectly reveal users’ health conditions
(e.g., medication searches), or interests (e.g., political issues) [ 27,45].
Query privacy requires more than simply hiding the original query
text; a query embedding can be used for embedding inversion at-
tacks to reconstruct the text [ 40]. Moreover, access patterns, such
as which data items are accessed during retrieval, may also re-
veal information about the query [ 8,21,32]. Therefore, it requires
concealing all the query representations and query-dependent in-
formation exposed during the retrieval process. We refer to IR with
query privacy asprivate retrieval(PR): The client obtains data rel-
evant to its query from a server-hosted corpus without revealing
any information about the query to the server. Only the query is
protected: the client learns the records it fetches, and we do not
hide the corpus from the client.
Recently, efficient PR protocols [ 19,42,67] over large corpora
have been proposed. However, these protocols can suffer substantial
losses in retrieval quality, as measured by normalized discounted
cumulative gain (nDCG) [ 23]. Specifically, Tiptoe [ 19] and PAC-
MANN [ 67] rank documents based on the similarity between query
and document embedding vectors, and achieve only 30–47% and
54–77% of the nDCG@10 of non-private exhaustive search with
the same encoder, respectively. Meanwhile, PILLAR [ 42] adopts a
two-stage hybrid approach that selects candidates with BM25 [ 49],
a keyword-based ranking, and reranks them by embedding sim-
ilarity, resulting in a 9–27% loss in nDCG@10 against the same
reference. These protocols share one feature: vector similarity de-
cides their final ranking. Adding a cross-encoder does not close
the gap. When the same cross-encoder reranks each protocol’s top
32 on NQ, Tiptoe, PACMANN and PILLAR reach 31.39, 54.21 and
56.38 nDCG@10 where ENCORE reaches 61.24, since a reranker
can only reorder what it receives: their 32 candidates hold 40.31,
73.08 and 76.60% of the judged-relevant documents, ours 84.04%.
Our key observation is that a first stage followed by a cross-
encoder has a different job. It does not have to rank well; it only has
to keep the relevant documents among its candidates, and coarse
codes are enough for that. On NQ, going from one to four bits per
arXiv:2612.03596v1  [cs.CR]  2 Dec 2026

Yunki Kim, Sunpill Kim, Hyunjung Son, and Jae Hong Seo
Query:Robotics. Etymology. The word robotics was derived from the word robot, which was introduced to the public by Czech writer Karel Čapek in his play R.U.R. (Rossum’s Universal Robots), which
was published in 1920. The word robot comes from the Slavic word robota, which means work/job. The play begins in a factory that makes artificial people called robots, creatures who can be mistaken
for humans – very similar to the modern ideas of androids. . . .
ENCORErelevant, grade 2PILLARnot relevantPACMANNnot judgedTiptoenot judged
Query:Ganges. Geology. . . . The subcontinent’s subsequent collision with the Eurasian Plate and subduction under it, gave rise to the Himalayas, the planet’s highest mountain ranges. In the former
seabed immediately south of the emerging Himalayas, plate movement created a vast trough, which, having gradually been filled with sediment borne by the Indus and its tributaries and the Ganges and
its tributaries, now forms the Indo-Gangetic Plain. . . .
ENCORErelevant, grade 1PILLARnot relevantPACMANNnot judgedTiptoenot judged
Figure 1: Top-ranked image for two AToMiC text-to-image queries after the same reranker, jina-reranker-m0 , orders each
system’s top 32 images (Section 6.3). Frames give the NIST judgment: green for relevant, red for not relevant, and gray for
unjudged. Blue marks our emphasis in the query. Image credits: Appendix D.
dimension raises ANN recall@10 from 73.4% to 90.0% but moves
final nDCG@10 by at most 0.75 points. Two-bit records are 12.6 to
13.0 times smaller than full-precision ones, so at the same PIR cost
the client examines far more documents and fetches only 32 texts.
In this paper, we propose ENCORE (cross-ENCOder REranking),
a high-quality PR protocol for server-hosted corpora and clients
that keep no copy of the corpus and no PIR hint, only 0.04 to
0.41 GiB of public metadata. It combines efficient private candidate
selection with a cross-encoder. First, the client privately retrieves
quantized embeddings of candidate documents and narrows down
the candidates by estimating their vector similarity to the query. To
reduce the size of data the client retrieves, we employ segmented
code adjustment quantization (SAQ) [ 34], which enables candidate
selection without retrieving full-precision embeddings. Next, the
client privately retrieves the original documents of the selected
candidates and reranks them locally using a cross-encoder. To hide
the accessed indices, we use private information retrieval (PIR) [ 13],
which allows the client to retrieve the data without revealing their
indices to the server. Both stages use hintless, server-preprocessing
batch PIR. PACMANN and PILLAR build on client-preprocessing
PIR, whose client streams the whole PIR database before its first
search (2.3 to 18.7 GiB on NQ and MS MARCO), streams it again
whenever its queries have used up the hint, and has to repair the
hint whenever the corpus changes. A provider that does not release
its corpus cannot stream it to every client, and one that does can
publish the 2-bit index of ENCORE (0.61 and 2.01 GiB) instead,
after which the client needs no PIR in the first stage. We thereforecompare the protocols without client-side hints and run PACMANN
and PILLAR on the PIR that ENCORE uses (Section 4.3).
1.1 Contributions
Our contributions are as follows.
•We propose ENCORE, a high-quality PR protocol that em-
ploys SAQ to efficiently examine a large pool of documents
through the private retrieval of compressed embeddings
and select promising candidates for local cross-encoder
reranking. This approach enables high-quality candidate
selection while limiting the number of original documents
privately retrieved for reranking, thereby reducing retrieval
costs without sacrificing final retrieval quality.
•We extensively evaluate ENCORE against existing PR pro-
tocols on seven large-scale text and two cross-modal re-
trieval workloads (Fig. 1), including applying the same cross-
encoder to candidates selected by the protocols. ENCORE
has the highest nDCG@10 on eight of the nine workloads.
Even with the same cross-encoder, Tiptoe and PACMANN
stay 8.34–50.64 and 3.68–26.83 points below ENCORE on
every workload; PILLAR stays 0.52–10.77 points below on
seven of its eight workloads and leads by 1.71 points on
DBpedia, at about 20 times the communication.
•ENCORE costs 197–527 MiB and 232–753 server core-seconds
on the text corpora. Costed on the same PIR as ENCORE,
PACMANN and PILLAR need 2.8–5.2 and 13.8–31.7 times
our communication and 1.0–2.5 and 5.1–14.5 times our
server computation there. Tiptoe with the same cross-encoder

ENCORE: Private Retrieval Beyond Vector Similarity
needs only 15–34% of our communication on the text cor-
pora but scores 17.93–50.64 points lower there, so on no
workload is any protocol both more accurate and cheaper
than ENCORE.
•We build a private late-interaction protocol around Col-
BERTv2 [ 52] and LateOn [ 55], which score with token-level
embeddings of queries and documents, and measure what
a token-level index costs under PIR. On NQ, reading the
token index alone costs 1.8 to 2.9 times the whole first stage
of ENCORE, and a search at ColBERTv2’s released candi-
date budget costs 20 to 21 times a search of ENCORE. In
quality the two designs are close: LateOn scores 0.78 to 2.87
nDCG@10 points above ENCORE on five of the six corpora
and 5.83 below on the sixth.
2 Related Work
PR has been studied under various threat models and settings. This
section covers systems whose assumptions or scenarios differ from
ours, including private approximate nearest neighbor search.
Additional Trust Assumptions.Other systems use trusted execution
environments, as in Onyx [ 46], or non-colluding servers [ 39,54,70].
We assume neither: our privacy rests on cryptography alone.
Different Scenarios.Protocols designed for the outsourcing model,
such as Compass [ 68], consider that the client encrypts its own
database before outsourcing it to a server, whereas we consider
server-owned public data. Private key-value retrieval systems, such
as Pantheon [ 4], require the client to specify the key of the desired
record, whereas we retrieve documents based on their relevance to a
query. Moreover, protocols designed for the federated setting, such
as C-FedRAG [ 2], consider a corpus distributed across mutually
distrusting data owners that cannot centralize their data, whereas
we consider a single server hosting the entire corpus and serving
clients that hold no local copy.
Database Privacy.Some systems additionally protect the database
from the client, which learns nothing beyond the query result [ 9,35,
61,64]. These systems target a strictly harder problem than ours:
the scoring and ranking computation must run under homomor-
phic encryption or secure multi-party computation, which incurs
considerably more computation or communication than our setting
requires.
Our Setting.Wally [ 7] and RemoteRAG [ 12] in Table 1 bound query
leakage using differential privacy; we exclude them from direct
comparison. The others meet our definition. Section 4 discusses all
of these protocols in detail.
3 Background and Threat Model
3.1 Scorers in Information Retrieval
An IR system measures the relevance between a query and doc-
uments, and outputs the most relevant documents. Ascoreris a
scoring function that assigns a relevance score to a query-document
pair. For example, a language model that outputs a relevance score
is a scorer. With some abuse of terminology, we also call a language
model that outputs embeddings a scorer; its relevance score is the
similarity between its embeddings of the query and the document.Classical scorers are term-based, such as tf-idf [ 51] and BM25 [ 49],
which compute a score by how often the query terms appear in
the document. Since language models capture semantic meaning
beyond exact term matches, scorers built on language models have
recently been studied [ 69]. Scorers using language models differ in
how much of their computation must be done at query time [ 28]. A
bi-encoder is a language model that embeds the query and each doc-
ument separately into a single vector each; its similarity function is
a vector similarity, such as the cosine similarity or 𝐿2distance of the
two vectors [ 48]. Since document embeddings are computed offline,
a bi-encoder can search a large corpus efficiently. A cross-encoder,
in contrast, is a language model that takes the concatenation of a
query and a document as its input and outputs the relevance score.
It scores more accurately but requires a full forward pass for every
query-document pair [ 57]. Late interaction lies between the two: it
encodes the query and the document separately into one embed-
ding vector per token, precomputing the document side offline; its
similarity function sums, over the query token embeddings, each
one’s maximum similarity to the document token embeddings [ 28].
It scores more accurately than a bi-encoder, at the cost of storing
an embedding per token and comparing every query token with
every document token [57].
3.2 Notation
LetDdenote the set of all possible documents and queries, and let
[𝑁]:={1,...,𝑁} .|·|denotes the number of elements in its input,
andsize(·) denotes the number of bits required to represent its input.
A query is an element query∈D , a database is a tuple DB∈D𝑁,
and we write DB[𝑖] for its𝑖-th document, 𝑖∈[𝑁] . We extend it to an
index sequence 𝐼∈[𝑁]𝐵byDB[𝐼] :=(DB[𝐼[ 1]],...,DB[𝐼[𝐵]]) .
A bi-encoder Embed :D →R𝑑maps an element of Dto a𝑑-
dimensional real vector; we overload it to Embed :D𝑁→R𝑁×𝑑
element-wise. A cross-encoder Cross :D×D→R takes as input
a query and a document, in that order, and outputs a relevance
score for the pair. We write DB′:=Embed(DB)∈R𝑁×𝑑and de-
note vectors in bold:q: =Embed(query) is the query vector,da
quantization code, andc 𝑖a cluster centroid.
3.3 Threat Model
A PR protocol runs between two parties, a client and a server. The
server holds a database DBof𝑁documents, and the client issues
at most𝑄queries, each returning 𝐾documents. The parameters 𝑁,
𝑄, and𝐾are fixed by the protocol and known to both parties. Let
Setup be a procedure that is run once, before any query, and that
outputs a public parameter ppand an encoded database cDB. The
server is semi-honest: it follows the protocol and tries to learn the
queries from what it sees. Query privacy requires that the server
learns nothing about queries; we define it by simulation.
Definition 3.1 (Query privacy).A private retrieval protocol is
query privateif there exists a simulator Simsuch that for every
database DBand every probabilistic polynomial-time (PPT) adver-
saryAacting as the server, the views View RealandView Idealbelow
are computationally indistinguishable in the security parameter 𝜆,
where(pp, cDB)←Setup(1𝜆,DB):

Yunki Kim, Sunpill Kim, Hyunjung Son, and Jae Hong Seo
•View Realis the view ofA(1𝜆,DB,pp, cDB) when it inter-
acts with the real client, where Afollows the protocol and
chooses the client’s queries adaptively.
•View Idealis the view ofA(1𝜆,DB,pp, cDB) interacting with
Sim( 1𝜆,pp) instead of the client; Afollows the protocol
and adaptively chooses the client’s queries.
The simulator Simreceives the public parameter ppbut no query,
so the server’s view is independent of what the client searches for,
even when the queries are chosen adaptively by the adversary.
The view consists of the messages the client sends, including their
number, sizes and order; side-channel attacks, including timing
attacks, are out of scope. Correctness here is not a cryptographic
guarantee: the protocol ensures that the client obtains 𝐾documents,
and Section 6 measures how relevant they are.
3.4 Batch Private Information Retrieval (Batch
PIR)
PIR [ 13] lets a client retrieve the record at a chosen index of a
database without revealing the index. The database may be held by
a single server, giving single-server PIR [ 30], or replicated across
several servers assumed not to collude; this paper considers only
the single-server setting. Unlike PR, where the client wants the doc-
uments relevant to a query, the client here specifies theexact index
of the record it wants. Batch PIR retrieves 𝐵records at once. We
use probabilistic batch codes (PBC) [ 6]. Three public hash functions
give every index three candidate buckets among ⌈1.5𝐵⌉buckets,
and every database record is stored in each of its candidate buckets
(fewer than three when two hashes coincide). The client assigns its
𝐵indices to distinct candidate buckets, reassigning placed indices
where needed as in cuckoo hashing. It then runs one single-query
PIR per bucket, querying a dummy index in each bucket that re-
ceived no index. The number and sizes of the queries are therefore
fixed by𝐵; with small probability, the hashing fails to place every
index, and the definition below includes this probability in𝛿.
Definition 3.2 (Single-Server Batch PIR).A batch PIR scheme Π
with batch size𝐵for a databaseDB PIR∈Σ𝑛has four algorithms:
• (pp, cDBPIR)←BatchPIR.Setup( 1𝜆,DB PIR,𝐵)is probabilis-
tic: it takes security parameter 𝜆, database DBPIR, and batch
size𝐵, and outputs publicppand encoded cDBPIR.
• (q PIR,s)←BatchPIR.Query(pp,𝐼) is probabilistic: it takes
public parameter ppand index sequence 𝐼∈ [𝑛]𝐵, and
outputs queryq PIRand per-query client states.
•a←BatchPIR.Answer(pp, cDBPIR,qPIR)is deterministic: it
takes public parameter pp, encoded database cDBPIR, and
queryq PIR, and outputs answera.
•D←BatchPIR.Recon(pp, s,a)is deterministic: it takes
public parameter pp, per-query client states, and answera,
and outputs record sequenceD∈Σ𝐵.
The schemeΠis(1−𝛿)-correct if for all PPT adversariesA,
Pr
Expcorr
Π,A(1𝜆)=1
≥1−𝛿,
where Expcorr
Π,Ais defined in Fig. 2. Πis𝑄BatchPIR -query secure if for
all PPT adversariesAmaking at most𝑄 BatchPIR queries toQ 𝑏,
Pr
Exp0
Π,A(1𝜆)=1
−Pr
Exp1
Π,A(1𝜆)=1≤negl(𝜆),Expcorr
Π,A(1𝜆)
(DB PIR,𝐼)←A(1𝜆)
(pp,cDBPIR)←BatchPIR.Setup(1𝜆,DB PIR,𝐵)
(qPIR,s)←BatchPIR.Query(pp,𝐼)
a←BatchPIR.Answer(pp, cDBPIR,qPIR)
D←BatchPIR.Recon(pp,s,a)
return
D=DB PIR[𝐼]
Exp𝑏
Π,A(1𝜆)
DBPIR←A(1𝜆)
(pp,cDBPIR)←BatchPIR.Setup(1𝜆,DB PIR,𝐵)
returnAQ𝑏 1𝜆,DB PIR,pp,cDBPIR∈{0,1}
Q𝑏(𝐼0∈[𝑛]𝐵,𝐼1∈[𝑛]𝐵)
(qPIR,s)←BatchPIR.Query(pp,𝐼 𝑏)
returnq PIR
Figure 2: Correctness (top) and security (bottom) experiments
for batch PIR. In the security experiment, the adversary A
adaptively makes at most 𝑄BatchPIR queries toQ𝑏, each with a
pair of index sequences.
whereExp𝑏
Π,A(1𝜆)is defined in Fig. 2.
In the definition of (1−𝛿)-correctness, 𝛿includes the failure
probability of the batching construction. If batching fails, the client
drops unassigned indices and issues dummy queries to buckets
with no assigned index; a failure changes retrieval, not the server
view; supplementary Section C.9 reports simulated failure rates.
3.5 Approximate Nearest Neighbor Search
(ANNS)
Given a query vectorq ∈R𝑑and a vector database DB′∈R𝑁×𝑑,
nearest neighbor search (NNS) returns the 𝐾vectors in DB′most
similar toq. NNS computes an exact similarity between the query
and every vector in DB′, while ANNS relaxes how many similarities
are computed, how precisely, or both, to cut computation cost. These
relaxations are independent; we describe each below.
The first is to compare against only part of the database rather
than all. IVF [ 25] partitions the vectors into 𝐿clusters with centroids
c1,..., c𝐿and, for a query, scores only the 𝑝clusters whose centroids
are nearest to it. A graph-based method [ 38,60] connects each
vector to nearby ones to build a proximity graph. A search moves
from vertex to vertex, at each step computing similarities only for
the neighbors of the current vertex and moving to the most similar
one so that only a small fraction of the database is ever scored.
The second is to reduce the cost of a single score. A quantization-
based method [ 3,17,34] is one such approach: it encodes each vector
into a quantization code so that a similarity can be estimated from
a query, a code, and the parameters produced during quantization,
more cheaply than from the original vectors. A code may also carry
the index of its document; ENCORE needs this, because the client
must name, by index, the documents it fetches in the next stage.
We describe quantization by two algorithms:

ENCORE: Private Retrieval Beyond Vector Similarity
• (params,DB′′) ←Quant(DB′)is probabilistic: it takes
vector database DB′, and outputs parameters params and
database of quantization codesDB′′.
•sim←Esti(params, q,d)is deterministic: it takes param-
eters params , query vectorq, and quantization coded ∈
DB′′, and outputs an estimated similaritysim.
With IVF, Quant also takes the centroids, quantizes each vector
against the centroid of its cluster, and includes the centroids in
paramsso thatEstican use them.
4 Previous PR Protocols and Their Limitations
Table 1 compares the protocols of our setting with ENCORE. We
examine three choices they make, the retrieval structure, the PIR
beneath it and the scorer, and their costs.
4.1 PR Protocols with Retrieval Structures
Chosen on ANN Recall and Private Cost
Tiptoe [ 19], PIR-RAG [ 59], RAGtime-PIANO [ 22] and PACMANN [ 67]
fix their retrieval structure on the trade-off between the ANNS re-
call and the cost of executing it privately with HE or PIR. Tiptoe
and PIR-RAG score only the single nearest cluster, and this choice
bounds the quality they can reach: a document outside that cluster
is never scored (Tiptoe duplicates 20% of its documents into two
clusters to soften this). Moreover, PIR-RAG fetches the original
documents of the nearest cluster rather than their embeddings to
reduce its PIR cost by avoiding an additional round that fetches
the documents’ embeddings. Without the embeddings, however,
the client must then run a full forward pass of the bi-encoder over
every document in the cluster before ranking them, which is slow
and grows with the cluster size. RAGtime-PIANO scores 𝑝clusters,
which raises quality, but fetches every embedding of those clusters
as a full-precision record, so its PIR communication grows with
the plaintext it requests. PACMANN walks a proximity graph: each
step’s PIR query depends on the vectors returned by the previous
one, so the queries of different steps cannot be batched, and every
step costs a network round, 20 rounds on a 3M corpus and 32 on
a 100M corpus to reach 90% of the quality of non-private ANNS.
The rounds return only indices, so a further PIR fetches the docu-
ments. Because these structures are fixed for the recall of ANNS,
attaching a cross-encoder to them afterwards does not reach EN-
CORE. A cross-encoder cannot recover a relevant document that the
structure never fetched: with the same cross-encoder as ENCORE
reranking their own candidates, Tiptoe and PACMANN remain be-
low ENCORE on every corpus we ran (Section 6.3). Moreover, since
the cross-encoder decides the final order, fetching the embeddings
at full precision before it spends far more PIR cost than quantized
embeddings for little gain in retrieval quality (Sections 6.2 and 6.5).
4.2 PR Protocols Using Term-Based Retrieval
Coeus [ 5] and PILLAR [ 42] use term-based methods. Coeus [ 5]
scores every document over a dictionary of 65,536 tf-idf keywords,
so its vectors have far higher dimension than bi-encoder embed-
dings, its client downloads a score per document, and tf-idf un-
derperforms a bi-encoder in retrieval quality [ 19]. PILLAR selects
candidates with BM25 [ 49] and then reranks them by the similarity
of their embedding vectors, so it uses two scorers.Table 1: Comparison of previous private retrieval protocols
with ENCORE. Scored per query: what a query is scored
against; ENCORE scores 𝑝clusters with the SAQ estimator,
then𝑅documents with the cross-encoder. Scorer: tf−idf de-
notes the tf-idf scorer, BM25 the BM25 scorer, bia bi-encoder,
andcross a cross-encoder.⃝: query privacy in Definition 3.1;
△: differential privacy.
Protocol Scored per query Scorer Rounds Privacy
Wally [7] 1 clusterbi2△
RemoteRAG [12] DP candidate setbi2△
Coeus [5] all documentstf−idf3⃝
Tiptoe [19] 1 clusterbi2⃝
PACMANN [67] ℓ-hop graph walkbiℓ+1⃝
PIR-RAG [59] 1 clusterbi1⃝
RAGtime-PIANO [22] 𝑝clustersbi3⃝
PILLAR [42] ℎ-level tree→leaf documentsBM25,biℎ+2⃝
ENCORE 𝑝clusters→𝑅documentsbi,cross2⃝
None of the protocols in Table 1 adopts a stronger scorer such
as a cross-encoder or late interaction: Coeus scores with tf-idf, and
the others decide their final order by bi-encoder similarity. Their
retrieval quality therefore remains below that of state-of-the-art
IR [52, 55, 56].
4.3 Client-Preprocessing PIR
PACMANN, RAGtime-PIANO and PILLAR build on client-prepro-
cessing PIR such as Piano [ 66]. A Piano client must stream the whole
PIR database before it can search, so the first search of PACMANN
and PILLAR transfers 2.3 to 18.7 GiB on NQ and MS MARCO, and
the client then keeps a hint of 0.5 to 49 GiB. It streams the data-
base again whenever its queries have consumed the hint, every
41 searches for PACMANN on NQ and every 82 on MS MARCO.
When the corpus changes, every client must receive the change and
repair or rebuild its hint. A provider that does not release its corpus
cannot stream it to every client. Where it does, a client that receives
and keeps this much does not need PIR for the first stage at all: the
entire 2-bit index of ENCORE takes 0.61 GiB on NQ and 2.01 GiB on
MS MARCO, 1.2 and 2.0 times PACMANN’s hint and a fraction of
PILLAR’s, and a client that holds it scans it locally (Section 6.5). Our
setting thus excludes client-preprocessing PIR, and we cost PAC-
MANN and PILLAR on the hintless PIR that ENCORE uses. There,
a search of PACMANN costs 2.8 to 5.2 times the communication of
ENCORE and 1.0 to 2.5 times its server computation on the seven
text corpora, and a search of PILLAR 13.8 to 31.7 and 5.1 to 14.5
times (Section 6.3). The supplement reports their costs as designed
and examines RAGtime-PIANO (Section C.6).
5 Our Method
We present ENCORE, a PR protocol whose two scorers are chosen
together and applied in sequence: a bi-encoder selects candidates,
and a cross-encoder reranks them. This section explains each design
choice and then gives the full protocol. ENCORE, like PACMANN,
RAGtime-PIANO and PILLAR, scores on the client and makes every
fetch by PIR. We first determine which PIR scheme it uses.

Yunki Kim, Sunpill Kim, Hyunjung Son, and Jae Hong Seo
5.1 Selecting the PIR Scheme
Practical state-of-the-art single-server PIR schemes rely on prepro-
cessing and differ in which party performs it. Server-preprocessing
schemes have the server preprocess its own database [ 36], whereas
client-preprocessing schemes have the client stream the entire data-
base once and preprocess it into a local hint [ 66]. Client-preprocessing
schemes are efficient, with the server’s computation sublinear in
the PIR database size 𝑛, but they do not fit our scenario. The client
has to stream the whole database before its first search and store
the hint, a burden for a personal user. It has to repeat the pre-
processing once a fixed budget of queries has consumed the hint,
and whenever the corpus changes, every client has to receive the
change and repair or rebuild its hint (Section 4.3). With server-
side preprocessing, the server alone re-preprocesses the affected
buckets in periodic batches (Section 6.5). We therefore use hintless
server-preprocessing PIR; both stages use PBC (Section 3.4).
In the hintless server-preprocessing schemes we consider, both
the answer the client downloads and the server’s work grow with
the size of the records in the PIR database. We therefore look for
ways to reduce size(DB PIR). The document database DBto be re-
turned cannot be altered, so we instead reduce size(DB′), the vector
database produced by the first-stage bi-encoder.
5.2 Utilizing Quantization-Based ANNS
To reducesize(DB′), we employ quantization-based ANNS. Many
quantization-based ANNS use the codes only to shortlist: it recom-
putes the similarity of the top-scoring documents from the exact
vectors and ranks on those. Under PIR that step would need a second
query over the full-precision DB′, which is the fetch we quantize to
avoid. We therefore need a quantization accurate enough to select
candidates from the codes alone without an exact vector.
ENCORE adopts SAQ [ 34], a state-of-the-art quantization-based
ANNS method. Its estimator, inherited from RaBitQ [ 16,17], applies
a random orthogonal projection to the vectors and estimates their
inner product with a theoretical error bound. SAQ further projects
the vectors with principal component analysis (PCA) and spends
more bits on the dimensions with higher variance, which lowers
the approximation error at the same bit budget. It thus attains
competitive ANN recall without the exact vectors.
5.3 ENCORE
We present ENCORE in Fig. 3: a setup phase and two stages. The
first stage fetches the quantized records of the 𝑝clusters nearest
the query by batch PIR and keeps the 𝑅>𝐾 candidates with the
largest Estiscores. The second stage fetches those 𝑅documents by
batch PIR and ranks them with the cross-encoder, returning the top
𝐾. The figure leaves three decisions implicit.
Records Have a Fixed Capacity.A batch PIR answer must not
depend on which records were fetched, so every cluster record
has the same length. The plain way is to pad every cluster to the
largest one, which would make the padded cluster database 4.0–
7.2 times its unpadded size on our six corpora. The alternative
is to balance the clustering itself, with balanced 𝑘-means [ 37] or
the capacity-constrained posting lists of SPANN [ 10]. We take a
simpler approach: the centroids come from plain 𝑘-means, and each
document is assigned to the nearest cluster with room among its64 nearest centroids under a capacity 𝑐=⌈ 1.5𝑁/𝐿⌉ (Section 6.1).
The padded cluster database is then 1.5 times the original rather
than 4.0–7.2 times; 5.0–8.7% of the documents leave their nearest
centroid, and the final nDCG@10 moves by at most 0.25 points
against the unconstrained assignment at the same 𝑝and𝑅on all six
corpora. The factor 1.5 is a choice, not an optimum. It bounds the
capacity-padded cluster database at1 .5𝑁slots for𝑁documents,
and a balanced clustering could decrease that factor, at the price of
re-clustering.
Batch Sizes Are Public.The client issues one PIR query for each
of the⌈1.5𝑝⌉and⌈1.5𝑅⌉buckets, with dummy queries where the
batching leaves a bucket empty or an index unassigned (Section 3.4),
so the number and the sizes of its messages do not depend on the
query; the proof of Section 5.4 rests on this.
Codes Carry Document Indices.Stage 1 must select 𝐼2∈[𝑁]𝑅,
the documents to fetch in the second stage, so each code stores its
document’s index; the cluster is implicit in the record.
The communication and computation costs of ENCORE depend
on𝐿,𝑝,𝑅and the code length 𝑚; Section 6.2 chooses 𝑝,𝑅and the
bit budget by final retrieval quality.
5.4 Security Proof of ENCORE
We sketch a proof that the protocol in Fig. 3 is query private under
Definition 3.1. The only messages the client sends to the server
are the one batch PIR query of Stage 1 and the one batch PIR
query of Stage 2, and their batch sizes are fixed by the protocol
parameters rather than by the query . The number of messages is
independent of whether the batching succeeds, because on a failure
the client queries dummies in the buckets of the indices it could
not place. The simulator therefore runs BatchPIR.Query on a fixed
index sequence for each stage. By the 𝑄BatchPIR -query security of
Definition 3.2, a batch PIR query generated for one index sequence
is computationally indistinguishable from one generated for any
other, so the two views are indistinguishable; the full proof appears
in the supplementary material. Correctness needs no cryptography:
unless a batching fails, a search returns what the plaintext pipeline
of Fig. 3 returns on the same inputs, so it does with probability at
least1−(𝛿 1+𝛿2)per search and1−𝑄(𝛿 1+𝛿2)over𝑄searches,
where𝛿 1and𝛿 2are the two stages’ batching failure probabilities.
5.5 Comparison with Late Interaction
A cross-encoder scores a query-document pair with a full forward
pass, so ranking 𝑅candidates costs 𝑅forward passes. This cost is
what late interaction was proposed to avoid [ 28]: like a bi-encoder,
a late-interaction model represents documents as vectors offline, so
no forward pass over a document is needed at query time. Unlike a
bi-encoder, it produces one vector per token rather than one per
document and computes the score of a query-document pair from
the query and document token vectors.
To justify our choice of a cross-encoder, we build a baseline PR
protocol that scores with ColBERTv2 [ 52], a late-interaction model,
and compare it with ENCORE. The protocol follows the retrieval
procedure of ColBERTv2 and makes every fetch by batch PIR. The
client issues a first batch PIR for the quantized vectors assigned
to the clusters nearest to its query token vectors and selects 𝑅
candidates. It then issues a second batch PIR for all token vectors of

ENCORE: Private Retrieval Beyond Vector Similarity
Parameters:CandSdenote the client and the server. Cruns the protocol for at most 𝑄queries. Embed denotes the bi-encoder, Cross
the cross-encoder, Quant the SAQ quantizer, and Estiits cosine-similarity estimator. 𝜆denotes the security parameter, 𝐿the number of
clusters,𝑐the capacity of a cluster record, 𝑝the number of clusters the client retrieves, 𝑅the number of candidates, 𝐾the number of
documents the client outputs, and𝑚the code length of a quantized vector.
Setup:
• Sembeds its database asDB′←Embed(DB), forms𝐿clusters of at most𝑐vectors, and computes centroids{c 𝑖}𝑖∈[𝐿] .
• S quantizes each vector against the centroid of its cluster as (params,DB′′)←Quant(DB′,{c𝑖}𝑖∈[𝐿]), where every code has 𝑚
bits. For each cluster,Sconcatenates its codes and pads to𝑐𝑚bits, giving DB∈{0,1}𝐿×𝑐𝑚.
• Sruns(pp1,cDB1)←BatchPIR.Setup(1𝜆,DB,𝑝)and(pp2,cDB2)←BatchPIR.Setup(1𝜆,DB,𝑅).
• Ssendspp1,pp2, andparamstoC.
Stage 1 (Candidate Selection):
• Ccomputesq←Embed(query)and selects indices𝐼 1∈[𝐿]𝑝of the𝑝centroids nearest toqby cosine similarity.
• Cruns(q 1,s1)←BatchPIR.Query(pp1,𝐼1)and sendsq 1toS.
• Srunsa 1←BatchPIR.Answer(pp1,cDB1,q1)and returnsa 1toC.
• C runs BatchPIR.Recon(pp1,s1,a1)and parses it into the codes {d𝑗}𝑗of the vectors in the 𝑝fetched clusters.Ccomputes
Esti(params,q,d 𝑗)for each𝑗and selects the index sequence𝐼 2∈[𝑁]𝑅of the𝑅largest similarities.
Stage 2 (Reranking):
• Cruns(q 2,s2)←BatchPIR.Query(pp2,𝐼2)and sendsq 2toS.
• Srunsa 2←BatchPIR.Answer(pp2,cDB2,q2)and returnsa 2toC.
• Cruns(doc 1,...,doc𝑅)←BatchPIR.Recon(pp2,s2,a2).
• CcomputesCross(query,doc 𝑗)for each𝑗∈[𝑅]and outputs the𝐾documents with the largest scores.
Figure 3: The ENCORE protocol
those candidates, scores them, and a third batch PIR for the top-𝐾
documents it returns. The supplement gives the full protocol.
A late-interaction model stores one vector per document to-
ken, so its PIR database is several times a bi-encoder’s even under
the residual compression of ColBERTv2, and a linear-time server-
preprocessing PIR pays that size on every search; a cross-encoder
leaves the PIR database unchanged and spends client computa-
tion instead. Section 6.4 compares quality and communication, and
Section 6.5 measures the client computation.
6 Evaluation
6.1 Experimental Setup
Experimental environment.All experiments run on one server with
two Intel Xeon Gold 6448H processors (32 physical cores each),
512 GiB of RAM and Ubuntu 24.04. PIR and client-component tim-
ings are measured on CPU. For PIR, we use the public implemen-
tation of InsPIRe [ 36]1, the hintless server-preprocessing scheme
described in Section 5. We adopt the lattice parameters selected
by its authors for 128-bit security level, as estimated using the lat-
tice estimator: ring dimension211, ciphertext modulus ≈256, and
plaintext modulus 65,535. We change only its command-line dri-
ver, which reuses packing tables across calls and encodes, checks
and times each request; every request carries fresh keys. For PIR
measurements, the client and server run as separate processes on
the same physical server, connected by a local socket, so the mea-
sured runtimes include serialization overhead but exclude network
1https://github.com/google/private-membership/tree/main/research/InsPIRetransmission time. For quantization, we use the public implemen-
tation of SAQ [ 34]2with a one-line correction, without which it
stores no code for a dimension segment allotted exactly one bit.
The supplement details both changes.
Data.We use the six BEIR [ 57] corpora that are publicly avail-
able and hold more than one million documents: NQ [ 31], Hot-
potQA [ 63], MS MARCO [ 41], FEVER [ 58], Climate-FEVER [ 15],
and DBpedia-Entity [ 18]. Their corpus sizes are reported in Table 2.
In Section 6.3, we further evaluate ENCORE on MIRACL [ 65], com-
prising 32,893,221 English Wikipedia passages, and two cross-modal
retrieval workloads. The first is image-to-text retrieval, which uses
InfoSeek [ 11] image queries to retrieve Wikipedia articles from
Wiki6M [ 20], a knowledge base of 6,084,491 articles. Each article is
represented by the first 2 KiB of its title and text, and each query has
one relevant article corresponding to its annotated entity. The sec-
ond is the text-to-image task of the TREC 2023 AToMiC track [ 62],
for which we evaluate 74 NIST-judged queries over 11,019,202 im-
ages. Each query consists of a Wikipedia page title, section title,
and section text, with relevance judgments on three levels.
For the six BEIR corpora, unless stated otherwise, we use 400
queries per corpus, selected from the supplied relevance judgments
(development judgments for MS MARCO). Specifically, we sort the
𝑁𝑞labeled query identifiers as strings and select those at positions
⌊𝑗𝑁𝑞/400⌋for𝑗= 0,..., 399. For DBpedia, the evaluation split
contains exactly 400 queries, so we use all of them. We use these
400-query subsets to select retrieval parameters and compare EN-
CORE with existing PR protocols. We then evaluate ENCORE on
all queries of each corpus using the selected parameters. MIRACL
2https://github.com/howarlii/SAQ

Yunki Kim, Sunpill Kim, Hyunjung Son, and Jae Hong Seo
Table 2: Final nDCG@10 ( ×100) at the selected 𝑝and𝑅=32,
400 queries per corpus (MIRACL: 799).
Without CE With CE
Corpus𝑁 𝑝Exhaustive Estimator FP32 SAQ1 SAQ2
NQ 2.68M 128 57.81 53.97 61.28 60.54 61.24
HotpotQA 5.23M 128 75.00 70.05 76.56 75.73 76.31
MS MARCO 8.84M 64 44.21 41.58 41.47 40.11 41.49
FEVER 5.42M 128 90.94 87.55 89.41 89.33 89.33
Climate-FEVER 5.42M 64 36.78 36.65 40.53 40.26 40.20
DBpedia 4.64M 128 44.55 40.65 42.79 42.80 42.81
MIRACL 32.89M 128 54.50 49.32 54.54 54.00 54.39
uses all 799 development queries and Wiki6M 400 test images. Ev-
ery measurement involving randomness (clustering, assignment,
quantization, baseline runs, and late-interaction index builds) is
repeated three times, and we report the mean.
Models.For text retrieval, we use DenseOn [ 55] as the bi-encoder
andettin-reranker-17m-v1 [1] as the cross-encoder. DenseOn
is a 149M-parameter ModernBERT model that outputs normalized
768-dimensional vectors. Both models run at 32-bit floating-point
precision (FP32). Both were trained on data from NQ, HotpotQA,
MS MARCO and FEVER [ 53,55], so their scores on these four cor-
pora are in-domain and should not be compared with those on
Climate-FEVER and DBpedia, which neither model saw. Compar-
isons between systems on the same corpus are unaffected, because
every adaptation uses the same two models as ENCORE. The cross-
encoder scores the first 2 KiB of each document returned by Stage 2,
truncated at a character boundary. For both cross-modal tasks, we
use jina-clip-v2 [ 29] to encode queries, articles, and images into
768-dimensional embeddings and jina-reranker-m0 [ 26] to rerank.
Metrics.We measure retrieval quality with MRR@ 𝐾and nDCG@ 𝐾
at𝐾=10against the relevance judgments, using each document’s
graded relevance label as its gain in nDCG. Both metrics are aver-
aged over queries and multiplied by 100. We use two recall metrics.
ANN recall@ 𝐾, written recall@ 𝐾, is the fraction of the exact top- 𝐾
nearest neighbors that appear among the top 𝐾returned by the
ANNS.Candidate recall@ 𝑅, written Crecall@ 𝑅, is the fraction of a
query’s judged-relevant documents that appear among its 𝑅candi-
dates. A document outside the 𝑝clusters fetched in Stage 1 can be
neither a candidate nor an output. On AToMiC, whose judging pool
our runs did not contribute to, we also report Judged@10, the share
of a system’s top 10 that has a NIST judgment, and the condensed
nDCG′@10, which removes unjudged images before scoring [50].
Clustering and representation.We use 𝐿=4,096centroids, and
𝐿= 16,384on MIRACL so that a cluster holds about as many
passages as on MS MARCO, and limit each cluster’s capacity to
𝑐=⌈ 1.5𝑁/𝐿⌉ for corpus size 𝑁. Each document is assigned to the
nearest non-full cluster among its 64 nearest centroids. Compared
with unconstrained assignment, this capacity constraint changes
nDCG@10 by−0.25to+0.06points across the six BEIR corpora
when using FP32 embeddings. We denote SAQ with one and two
bits per dimension as SAQ1 and SAQ2. Reported storage includes
quantized embeddings and their estimator metadata (or FP32 em-
beddings), document identifiers, and padding to 𝑐entries per cluster.
Baselines.We compare with Tiptoe [ 19], PACMANN [ 67] and
PILLAR [ 42]. AReleasedrow runs the public implementation withits released encoder and parameters, which the supplement lists.
PILLAR’s released code sends a query-dependent number of PIR
requests, so all its rows come from our re-implementation of the
Tree configuration C3 of its paper; itsReleasedrow keeps its MiniLM
encoder but not its batch PIR, which drops the lookups beyond
two per partition. An adaptation keeps the protocol’s transform,
retrieval structure and scorer but takes our embeddings, the same
vectors as ENCORE, and a + CE row reranks the system’s own
top 32 documents with the same cross-encoder as ENCORE. Each
baseline follows its released configuration, including its reduction
to 192 dimensions (our ablation at 768 dimensions: supplementary
Table S12). PACMANN and PILLAR are costed, not run, on InsPIRe
with the same PBC batching as ENCORE (Section 4.3). For PILLAR
we keep its Tree structure: its Bin structure needs only five bucket
queries in the first stage, but its PIR database stores the embeddings
of 2,500 documents for each of106keyword bins, about 300 times
the PIR database of ENCORE on NQ, and its nDCG@10 is 2.4 to 34
points below that of ENCORE. Every row keeps its NQ parameters
on all workloads, except that Tiptoe’s cluster count grows with the
corpus. All three protocols return document identifiers, so every
baseline row also pays the same 𝐾=10InsPIRe document round,
8.14 to 19.57 MiB, and a + CE row pays the 𝑅=32round of ENCORE
instead, 20.06 to 38.06 MiB: 12 to 18 MiB more per search for every
baseline, and from 7 fewer to 29 more server core-seconds.
6.2 Retrieval Structure Selection
Fetching more clusters increases retrieval quality, but with sharply di-
minishing returns.A reranker can only order the candidates selected
in Stage 1. With FP32 embedding vectors and the fixed number of
candidates𝑅=32, raising the number of clusters 𝑝from 1 to 128
improves nDCG@10 from 27.43 to 61.28 on NQ and from 25.57 to
76.56 on HotpotQA. These improvements result only from retriev-
ing more clusters. However, the gains diminish as 𝑝increases, as
shown in Fig. 4: on NQ, doubling 𝑝from 64 to 128, from 128 to 256
and from 256 to 512 improves nDCG@10 by only 1.97, 1.33 and 0.67
points, respectively. We therefore cap 𝑝≤128to balance retrieval
quality and cost. Within this range, we take the smallest tested 𝑝
for which MRR and nDCG@10 are within 0.5 points of their best
values, based on the first clustering seed. This yields 𝑝=128on
NQ, HotpotQA, FEVER and DBpedia, 𝑝=64on MS MARCO and
Climate-FEVER. By the same rule we select 𝑝=128on MIRACL,
on 400 of its training queries, and 𝑝=64on Wiki6M, on 400 devel-
opment images disjoint from the test images (144 of the 243 test
entities also appear among them); on AToMiC we report 𝑝=64
and𝑝=128. The 0.5-point tolerance is our choice; without the cap,
every corpus selects a larger𝑝(supplementary Table S1).
Reranking more candidates does not increase retrieval quality.At
𝑝=128with SAQ2, increasing 𝑅from 32 to 256 lowers nDCG@10
on five of six corpora (supplementary Table S4). HotpotQA is the
only exception, gaining 2.65 points of nDCG@10 at 𝑅=256. We
thus select𝑅=32for all corpora, accepting the lower nDCG@10 on
HotpotQA in exchange for retrieving eight times fewer candidate
documents and scoring eight times fewer pairs.
Retrieval quality does not track ANN recall.On NQ, raising the
quantization bit width from one to four at fixed 𝑝and𝑅increases

ENCORE: Private Retrieval Beyond Vector Similarity
1 4 16 64 512
Probed clusters, p0204060nDCG loss (points)
(a) FP32, relative to p = 512
32 128 5120612
 Zoom
0.5 1 2 3 4
Average bits / dimension0.02.55.07.510.0nDCG loss (points)
(b) Relative to matched FP32
1 2 3 40.00.61.2
 Zoom
0.5 1 2 3 4
Average bits / dimension20406080100ANN recall@10 (%)
(c) ANN recallNQ HotpotQA MS MARCO FEVER Climate-FEVER DBpedia
Figure 4: (a) FP32 nDCG@10 at 𝑝=512minus that at each 𝑝; dotted line: cap 𝑝=128. (b) FP32 minus SAQ nDCG@10 at the
selected𝑝. (c) ANN recall@10 of the SAQ first stage against exhaustive FP32 search.𝑅=32, 400 queries per corpus.
Table 3: Retrieval quality ( ×100, means of three runs); text corpora in order of size. A + CE row reranks the row above and
shares its Crecall@32.†Our re-implementation. Bold: best per column.
Query→output Text→text Image→text Text→image
Dataset NQ DBpedia HotpotQA FEVER C-FEVER MS MARCO MIRACL Wiki6M AToMiC
𝑁(millions) 2.68 4.64 5.23 5.42 5.42 8.84 32.89 6.08 11.02
System nDCG Crec. nDCG Crec. nDCG Crec. nDCG Crec. nDCG Crec. nDCG Crec. nDCG Crec. nDCG Crec. nDCG Crec.
Released
Tiptoe [19] 17.28 31.29 14.15 10.45 14.21 16.08 16.33 20.51 7.13 13.48 14.56 32.25 14.08 22.18 n/a n/a n/a n/a
PACMANN [67] 27.71 54.31 24.57 22.15 11.42 16.12 12.75 24.39 7.17 16.84 25.05 54.38 18.95 35.10 n/a n/a n/a n/a
PILLAR†[42] 39.09 68.33 30.38 26.71 42.49 48.08 61.92 83.31 16.90 28.83 36.79 69.50 35.24 56.54 n/a n/a n/a n/a
Our adaptations
[19] 25.5740.3121.0514.4522.1626.1236.8739.3516.6622.4720.2240.0820.7029.577.3116.752.861.81[19] + CE 31.39 23.83 28.17 38.69 19.66 23.56 25.66 10.86 5.22
[67] 43.9173.0829.5225.8040.1947.9664.1871.5728.4244.3229.8462.2139.7559.5911.1726.836.383.59[67] + CE 54.21 36.38 49.48 69.00 36.52 34.42 47.65 16.77 8.16
[42] 47.9576.6038.3935.3154.9962.3382.3789.1728.0337.6237.4272.0444.4164.71n/an/a7.545.05[42] + CE 56.3844.5265.54 86.35 31.90 40.97 51.98 n/a 11.90
Ours SAQ1 60.54 81.35 42.80 34.10 75.73 75.5089.3392.9240.2651.48 40.11 72.42 54.00 70.63 21.62 34.08 13.47 5.80
Ours SAQ2 61.24 84.0442.81 34.9776.31 76.79 89.33 93.0740.2052.74 41.49 75.75 54.39 72.29 22.11 34.42 13.56 6.21
ANN recall@10 from 73.40% to 89.97%, while nDCG@10 stays be-
tween 60.54 and 61.29. The other five corpora show the same pat-
tern (Fig. 4). Therefore, the quantization bit width should be chosen
based on final retrieval quality and cost, rather than ANN recall,
which is a quality metric of vector similarity search.
Table 2 compares SAQ2 with FP32 at the same selected 𝑝and𝑅.
Compared with FP32, SAQ2 loses at most 0.33 points of nDCG@10
and 0.62 points of MRR@10 (supplementary Table S6), so two-bit
quantization per dimension only slightly lowers retrieval quality.
Below one bit per dimension, the loss grows: at 0.5 bits, nDCG@10
drops by 1.5–10.6 points on the six corpora (Fig. 4).
SAQ reduces Stage 1 storage: a SAQ2 entry takes 236–244 bytes
with its identifier and metadata, against 3,076 for FP32, shrinking the
padded cluster database 12.6–13.0 times (supplementary Table S11).
Smaller records lower Stage 1 server computation and response
size, not request size (supplementary Table S19).
What the reranker contributes.With the retrieval structure se-
lected above, the cross-encoder raises nDCG@10 by 1.78–7.27
points over the Stage 1 ranking alone on six corpora, and changes
it by−0.09points on MS MARCO (supplementary Table S6). OnNQ, HotpotQA and Climate-FEVER, the reranked result also scores
higher than exhaustive vector search, which returns the 10 nearest
neighbors among all 𝑁documents by FP32 DenseOn similarity, and
lower on the other four (Table 2). On all 26,438 evaluation queries,
with the same structure, SAQ2 loses at most 0.35 nDCG@10 points
against FP32, the cross-encoder raises nDCG@10 on all six corpora
(by 1.63 points on MS MARCO), and removing the 400 queries used
for selection changes SAQ2 by at most 0.80 points (supplementary
Table S8). The comparisons below use the 400-query subsets, on
which the baselines were run.
6.3 Comparison with Previous PR Protocols
Table 3 reports retrieval quality and Table 4 cost. TheReleasedrows
show each system as its authors released it, and the adaptations are
the rows we compare with (Section 6.1).
Released systems.Each released row lies below its adaptation on
every text corpus. Our embeddings raise Tiptoe by 5.66 to 20.54
nDCG@10 points, PILLAR by 0.63 to 20.45 and, with the batching

Yunki Kim, Sunpill Kim, Hyunjung Son, and Jae Hong Seo
Table 4: Cost per search: communication (MiB) and server
computation (core-s). Adaptations without CE.
NQ MS MARCO MIRACL
System MiB core-s MiB core-s MiB core-s
Tiptoe [19]48.93 21.0 52.87 37.2 61.31 102.1
PACMANN [67] 1,031.89 571.9 1,215.64 556.6 1,583.32 1,105.1
PILLAR [42] 6,151.39 3,291.5 6,338.24 3,442.6 7,250.04 3,861.0
Ours SAQ2 218.81 232.4 286.31 422.2 527.06 753.5
correction below, PACMANN by 4.79 to 51.43. We thus compare EN-
CORE with our adaptations. The released encoders take no images,
so cross-modal workloads have no released row.
Quality and cost.ENCORE with SAQ2 has the highest nDCG@10
on eight of the nine workloads, by 0.52 to 10.77 points over the best
baseline row. On DBpedia, PILLAR with the same cross-encoder
scores 1.71 points higher (Table 3) at about 20 times the communica-
tion (6,228.66 against 319.31 MiB). On no workload is any protocol
both more accurate and cheaper than ENCORE (Table 4). Tiptoe
is the cheap end and stays 8.34 to 50.64 points below. On the same
PIR, PACMANN and PILLAR make 2,895 and 19,887 bucket queries
per search on NQ where ENCORE makes 240, and a bucket query
costs at least 0.31 MiB and 0.15 server core-seconds whatever its
size. PACMANN thus pays 2.8 to 5.2 times our communication
and 1.0 to 2.5 times our server computation on the seven text cor-
pora, and PILLAR 13.8 to 31.7 and 5.1 to 14.5 times (supplementary
Table S21). ENCORE and Tiptoe each take two communication
rounds, PACMANN 21. With SAQ1, ENCORE sends 158.06, 180.56
and 329.06 MiB on the corpora of Table 4 (supplementary Table S16).
The same reranker on each baseline’s own candidates.PACMANN’s
released batching returns only 71.92% of the records its walk re-
quests on NQ with our embeddings; its adaptation receives every
record it requests. Even with the cross-encoder on their own top
32, Tiptoe and PACMANN stay below ENCORE with SAQ2 on ev-
ery workload, by 8.34 to 50.64 and 3.68 to 26.83 nDCG@10 points.
PILLAR with the cross-encoder stays below on seven of its eight
workloads, by 0.52 to 10.77 points, and leads on DBpedia by 1.71. The
candidates explain the gaps: ENCORE has the highest Crecall@32
on every workload except DBpedia, where PILLAR’s candidates
hold 35.31 against our 34.97; elsewhere it is ahead of PACMANN
by 2.62 to 28.83 points and of PILLAR by 1.16 to 15.12. The mar-
gin over PILLAR is narrowest on MS MARCO and AToMiC, 0.52
and 1.66 points, where our Crecall@32 leads by 3.71 and 1.16, and
widest on HotpotQA, 10.77, where it leads by 14.46. Climate-FEVER
and DBpedia are the two text corpora outside the training data of
DenseOn and Ettin, which every adaptation shares with ENCORE.
A structure chosen without a reranker therefore limits the reranker
it is later given, which is the claim of Section 4 as a measurement;
what a retuned baseline could reach stays open.
Text queries over images.PILLAR’s BM25 stage reads the images’
caption fields, the only text in this corpus, which the other systems
do not use. On average at most 46% of a system’s top 10 is judged,
and nDCG@10 counts every unjudged image as not relevant, so
Table 5 also reports nDCG′@10 and Judged@10. Under both mea-
sures, with or without the reranker, ENCORE at 𝑝= 128ranks
above the three baselines and reaches 89.5 to 93.3% of exhaustivesearch. PILLAR comes closest, 1.73 to 3.53 points below, then PAC-
MANN, 4.08 to 6.81 below, and Tiptoe, 7.60 to 11.49 below. Fig. 1
shows two queries on which only our top image is relevant, in at
least one build of every system (supplementary Fig. S2 shows three
more); such queries are a minority, as ENCORE and PILLAR each
rank a relevant image first, in at least two of three builds, on 20 of
the 74 queries. We report retrieval quality only on this corpus: its
documents are images, and we did not size a Stage 2 to fetch them.
6.4 Comparison with Private Late Interaction
We instantiate the protocol of Fig. S1 around colbert-ir/colbertv2.0 ,
with its native 1- and 2-bit codecs, two cluster probes per query
token and a candidate budget of 𝑅=8,192, on the same queries; the
supplement gives the remaining settings and the published BEIR
values our runs reproduce [ 52]. The pipelines differ in pretraining
as well as scorer, so Table 6 compares pipelines, not scorer families.
The table lists ColBERTv2’s published values first, then our runs
at its released budget and at the smaller budget we chose. On the
five corpora with a published value, our 2-bit runs at the released
budget lie within 0.73 points of it, although the published values
use all test queries. At the released budget ENCORE leads on four
corpora and ColBERTv2 on MS MARCO and DBpedia.
Why a token-level index is expensive to read privately.ColBERTv2
keeps one vector per documenttokenwhere ENCORE keeps one
per document, and the costs below all scale from that choice. After
indexing, a document leaves 59.4 to 93.7 tokens behind, depending
on the corpus. The index does not hold those token vectors directly:
each token becomes the identifier of the centroid it was assigned to,
plus a residual quantized to one or two bits per dimension. Counting
only those two fields, and at the cheaper 1-bit setting, the result
already occupies 3.24 to 5.12 times our whole capacity-padded SAQ2
cluster database (supplementary Table S10). The multiple moves
with the residual width and our own bit budget, but a per-token
index stays several times larger at every setting.
What a private system pays for is the bytes it reads rather than
the bytes it stores, so we measured those as well. Our implemen-
tation keeps the token records of a cluster in fixed 64 KiB pages
and fetches a publicly fixed page count, not the count the query’s
own clusters need, which would itself reveal the query. Reading the
token index costs 355.30 MiB at one bit and 578.06 at two, against
198.75 MiB for our own first stage, so 1.8 and 2.9 times. That figure
does not move with the candidate budget, so it is the part that be-
longs to late interaction itself. The totals do move: at ColBERTv2’s
released budget of 𝑅=8,192a search costs 4,299.44 and 4,666.20 MiB
against our 218.81, 20 and 21 times, but nearly all of the difference
is fetching the 8,192 candidates.
That budget is far from our 𝑅=32, so we also measured a closer
one, though 256 against 32 is still not matched. Dropping the 2-bit
codec to 256 candidates, a point from its own sweep rather than
its released setting, moves it by −2.40to0.00points and leaves
us ahead on five corpora rather than four, so the ranking verdict
holds at either budget. The cost is not: we rebuilt the layout at 256
and measured 528.44 and 755.70 MiB, still 2.4 and 3.5 times ours,
of which the token index is now 67 and 76%. At 256 candidates we
lead on five corpora under both codecs.

ENCORE: Private Retrieval Beyond Vector Similarity
Table 5: Text-to-image retrieval on AToMiC ( ×100, means
of three runs). Own: the system’s ranking; + CE: its top 32
reranked. Bold: best PR protocol.
nDCG@10 nDCG′@10 Judged@10
System Own + CE Own + CE Own + CE Crec.@32
Exhaustive 11.62 15.23 20.33 21.51 38.11 45.81 7.04
Tiptoe 2.86 5.22 7.79 8.58 13.60 17.16 1.81
PACMANN 6.38 8.16 12.21 13.26 24.59 29.23 3.59
PILLAR 7.54 11.90 15.40 16.71 20.05 26.98 5.05
ENCORE,𝑝=6410.18 13.56 18.49 19.77 36.22 42.48 6.21
ENCORE,𝑝=12810.46 13.63 18.93 20.0736.40 42.976.33
Table 6: Pipeline nDCG@10.Reported: ColBERTv2’s pub-
lished BEIR values [ 52] on all test queries, none for
MS MARCO. CB1, CB2: its released checkpoint with 1- and
2-bit residuals in our private instantiation, 400 queries, at its
released and at our candidate budget. ENCORE: SAQ2, 𝑅=32.
Released Ours
𝑅=8,192𝑅=256
Corpus Reported CB1 CB2 CB1 CB2 ENCORE
NQ 56.2 54.58 56.35 54.18 56.25 61.24
HotpotQA 66.7 65.16 66.45 62.57 64.05 76.31
MS MARCO – 44.24 44.83 43.04 43.92 41.49
FEVER 78.5 77.83 79.23 77.04 78.59 89.33
Climate-FEVER 17.6 16.89 18.12 17.06 18.12 40.20
DBpedia 44.6 43.37 44.33 41.01 42.31 42.81
A late-interaction model of the same generation.ColBERTv2 pre-
dates our encoder, so part of that gap measures checkpoint age.
LateOn is the multi-vector model released alongside DenseOn [ 55],
which removes that confound, and we ran it on all six corpora
(supplementary Table S13). At two bits it ranks above ENCORE on
FEVER and DBpedia, by 2.87 and 2.37 nDCG, below us on Climate-
FEVER by 5.83, and within 1.5 points of us on NQ, HotpotQA and
MS MARCO. Climate-FEVER and FEVER are the same corpus and
differ only in queries, so the query set decides that comparison,
not the design. Volume decides in one direction everywhere: La-
teOn’s 2-bit payload is 6.5 to 11.0 times our SAQ2 cluster database
and its index 15.6 to 26.3 times. With a padded page layout built
for it, a search on NQ at its default of eight cluster probes per to-
ken and𝑅=8,192costs 5,815.72 MiB, 26.58 times our 218.81 MiB
(4,728.33 MiB, 21.61 times, at two probes). Late interaction does
not lose on ranking; the private cost of reading its first stage and
candidates is what separates the designs.
6.5 Client, Server and Communication Costs
Communication by stage.PBC uses⌈1.5𝐵⌉equally padded buckets
and queries each once with a real or dummy request, storing one
copy where hash destinations coincide, so counts and sizes are
public constants. NQ SAQ2 at 𝑝=128,𝑅= 32issues 192 cluster
and 48 text buckets accounting for 198.75 and 20.06 MiB, at the
per-bucket sizes of Table 7. The cluster stage is 90.8% of the total,
which is why 𝑝is capped and 𝑅is not the expensive parameter, and
fresh keys contribute 22.50 MiB, since we assume no key reuse from
one search to the next. Climate-FEVER and FEVER share nearly the
same corpus and cost 197.44 and 368.81 MiB at 𝑝=64and𝑝=128.Table 7: NQ per-bucket means, four cores per party. ENCORE
uses Clusters and Candidate documents; Final documents is
the baselines’ 𝐾=10round. Client excludes server wait; Wall
is the client-clock round; upload includes fresh keys.
Per-bucket quantity Clusters Candidate documents Final documents
Buckets/search 192 48 15
Client (s) 0.138 0.103 0.110
Server evaluation (s) 1.088 0.421 0.575
Wall (s) 1.251 0.553 0.720
Server preprocessing (s) 267.15 73.49 85.82
Upload (KiB) 304 416 544
Download (KiB) 756 12 12
Computation by party.A larger cross-encoder buys relevance
without touching private access, since the candidates and texts are
identical: on NQ, with the candidates of our first clustering seed, the
17M model reaches 61.65 and a 400M one 67.98, and the supplement
gives the ladder. On four pinned cores, query embedding, selection
and rotation, SAQ scoring and cross-encoding take 0.039, 0.010,
0.056 and 0.802 s, or 0.906 s in total before component rounding,
excluding PIR, networking and one-time model loading.
Table 7 measures InsPIRe [ 36] on one real bucket per public
shape and three targets, after one warmup; every response passed
field and byte equality. Server evaluation of a bucket is effectively
single-threaded, so the server column is about one core-second
per cluster bucket. Summed over the fixed bucket counts, a search
costs about 232 server core-seconds; with one worker per bucket,
its latency is at least 1.53 s, since the two stages run in sequence.
The client spends 5.17 s on four cores, or 1.24 s when its keys are
generated ahead of the query. On the same cores and the same PIR,
PACMANN and PILLAR spend 572 and 3,292 server core-seconds
per search on NQ (Table 4), and Tiptoe, on its own scheme, 0.12
online plus 10.72 of query-independent hint work. As designed
on Piano, PACMANN spends 0.59: a hintless PIR costs every pro-
tocol server work that grows with its database. Supplementary
Section C.7 gives the components.
Client storage.No compared system holds a database-dependent
PIR hint. The NQ client stores 568 and 64 MiB of model weights
and about 45 MiB of public metadata, 678 MiB in all before run-
time buffers. Tiptoe’s 1,098 MiB SimplePIR hint is server-side. On
Piano, PACMANN and PILLAR would keep hints of 0.52 and 4.55
to 30.92 GiB on NQ (supplementary Table S17).
Downloading the index.A client can skip Stage 1 by downloading
the 2-bit index once (236–244 B per document: 0.61–2.01 GiB on
the six BEIR corpora and 7.47 GiB on MIRACL), scanning it locally
and fetching the top 𝑅texts by PIR; on the six BEIR corpora, with
the same cross-encoder, it ranks within 0.31 nDCG@10 points of
exhaustive FP32 search. Table 8 divides the index size by each
first stage’s communication per search: on NQ and MS MARCO,
downloading becomes cheaper than every private first stage within
51 searches, and within 2 for PACMANN and PILLAR. This changes
with corpus size, because the index grows linearly with 𝑁while the
per-search cost of a private first stage need not. Tiptoe’s is 40.79 MiB
on NQ and 40.98 MiB on MS MARCO, and its paper reports 56.9 MiB
per query in all at 364M documents; PACMANN’s grows by 18%
from NQ to MS MARCO. ENCORE shares this only if the cluster

Yunki Kim, Sunpill Kim, Hyunjung Son, and Jae Hong Seo
Table 8: Searches after which one download of the 2-bit index
costs less than the private first stage.
NQ (index 0.61 GiB) MS MARCO (2.01 GiB)
First stage MiB/search Searches MiB/search Searches
Tiptoe [19] 40.79 15.3 40.98 50.2
PACMANN [67] 1,023.75 0.6 1,203.75 1.7
PILLAR [42] 6,143.25 0.1 6,326.35 0.3
ENCORE,𝐿=4,096198.75 3.1 260.25 7.9
ENCORE,𝑁/𝐿=540,𝑝=256– – 348 5.9
size, not𝐿, is fixed. With 𝐿fixed, every cluster record grows with
𝑁and the break-even stays below 9 searches. With 𝑁/𝐿= 540, the
record and bucket shapes do not change, so at 𝑝=256Stage 1 costs
348 MiB per search at every size and the break-even grows with 𝑁.
We measured the loss against exhaustive search on subsamples of
our two largest corpora (three runs each, every relevant document
kept). On MS MARCO, from 1.1M to 8.8M documents, it does not
grow: 1.7–2.4 points at 𝑝= 256and 0.7–1.4 at 𝑝= 512, and the
break-even reaches 5.9 searches at 8.8M. On MIRACL, from 1.1M
to 32.9M passages, the loss at 𝑝=256rises from 1.7 to 4.6 points
up to 8.8M and then levels off at 5.4, while the fraction read falls
thirtyfold, and the break-even reaches 22.0 searches at 32.9M.
Corpus updates.PBC stores each record in three buckets, so
changing one document in place re-preprocesses six buckets, three
cluster and three text buckets, which took 1,155.62 s; a bucket’s cost
does not depend on how many of its records changed, so updates
are best batched into periodic re-preprocessing.
Supplementary Section C.9 states what each figure in this section
is and is not, including which totals are arithmetic over measured
parts, what the batch-placement audit does and does not bound,
and that no end-to-end search latency is measured for any system.
7 Discussion
Against a Malicious Server.Theorem A.1 is proved for a semi-honest
server. The client’s only messages are batch PIR queries, and their
number, sizes and order do not depend on the answers it receives:
after a malformed answer the client still selects 𝑅indices and sends
a Stage 2 batch of the same shape. The indices it requests in Stage 2
do depend on the Stage 1 answer, but only through a batch PIR
query, which hides them. Query privacy therefore extends to a
server that deviates in what it stores or answers, provided that the
lattice parameters and the public randomness of the PIR are fixed
by the client or derived from a public seed rather than chosen by
the server; we state this as a condition, not a theorem. To achieve
correctness against a malicious server, the client would have to
check every step the server performs. A verifiable PIR scheme [ 47]
covers the answers of both stages: it allows the client to check that
an answer matches the PIR database. The client would also have
to verify the setup phase, where the server embeds, quantizes, and
clusters the corpus. Verifying it would require a general-purpose
proof system such as a SNARK.
Combination with Graph-Based ANNS.The first stage of ENCORE
uses IVF and SAQ, and the choice of IVF is what makes its PIR
queries non-adaptive: the client picks 𝑝clusters from the centroids
it already holds, and issues all 𝑝queries at once. Quantization isorthogonal to this choice, and graph-based ANNS is combined with
quantization in the non-private setting [ 24], where the traversal
computes its similarities from compressed vectors rather than the
original ones. A graph-based method, however, moves from vertex
to vertex, at each step computing similarities only for the neighbors
of the current vertex. In private retrieval, the client therefore learns
which vertices to visit next only after the current step returns. Each
step therefore has to be a separate PIR query, as in PACMANN
(Section 4), and under a server-preprocessing PIR the server’s com-
putation is the number of steps times the cost of one query over
DBPIR. We leave to future work a graph-based method for private
retrieval that either converges in few steps or makes the server’s
computation independent of the number of steps.
8 Conclusion
We presented ENCORE, a private retrieval protocol that chooses
its retrieval structure and its scorer together: a bi-encoder selects
candidates by using vector similarity in the first stage, and a cross-
encoder ranks them in the second. Every previous private retrieval
system scores with vector similarity alone, and ENCORE shows that
a stronger scorer is available to a client that computes the scores
itself. To improve efficiency in the first stage, ENCORE stores the bi-
encoder vectors quantized with SAQ, a state-of-the-art quantization-
based ANNS method, which reduces the size of the database that
PIR runs over. Across six full corpora, a nominal 2-bit representation
preserves at least 99.1% of the matched FP32 pipeline’s nDCG on
our 400-query subsets, and 99.5% over the full evaluation splits,
while reducing its padded cluster database by 12.6–13.0 times. On
seven text corpora and two cross-modal workloads, ENCORE has
the highest nDCG@10 on eight of the nine workloads, at 197 to
527 MiB of communication per search on the text corpora. With
the same cross-encoder reranking their own candidates, Tiptoe
and PACMANN stay 8.34 to 50.64 and 3.68 to 26.83 points behind
on every workload, and PILLAR stays 0.52 to 10.77 points behind
on seven of its eight workloads and leads on DBpedia by 1.71, at
about 20 times the communication. Costed on the same PIR as
ENCORE, PACMANN and PILLAR need 2.8 to 5.2 and 13.8 to 31.7
times its communication per search. ENCORE also scores higher
than a private ColBERTv2 protocol on four of the six corpora, and
on NQ, reading that protocol’s token index alone costs 1.8 to 2.9
times what our whole first stage spends. LateOn ranks at or above
ENCORE on five of the six corpora and holds six to eleven times
the data to do it, and private retrieval has to read that data through
PIR. These results support choosing precision for the final scorer
rather than maximizing ANN recall alone.
References
[1] Tom Aarsen. 2026. Introducing the Ettin reranker family. https://huggingface.
co/blog/ettin-reranker modelcross-encoder/ettin-reranker-17m-v1.
[2] Parker Addison, Minh-Tuan H Nguyen, Tomislav Medan, Jinali Shah, Moham-
mad T Manzari, Brendan McElrone, Laksh Lalwani, Aboli More, Smita Sharma,
Holger R Roth, Isaac Yang, Chester Chen, Daguang Xu, Yan Cheng, Andrew Feng,
and Ziyue Xu. 2024. C-FedRAG: A confidential federated retrieval-augmented
generation system.arXiv:2412.13163(2024).
[3] Cecilia Aguerrebere, Ishwar Singh Bhati, Mark Hildebrand, Mariano Tepper, and
Theodore Willke. 2023. Similarity search in the blink of an eye with compressed
indices.Proceedings of the VLDB Endowment16, 11 (2023), 3433–3446.
[4] Ishtiyaque Ahmad, Divyakant Agrawal, Amr El Abbadi, and Trinabh Gupta. 2022.
Pantheon: Private retrieval from public key-value store.Proceedings of the VLDB
Endowment16, 4 (2022), 643–656.

ENCORE: Private Retrieval Beyond Vector Similarity
[5]Ishtiyaque Ahmad, Laboni Sarker, Divyakant Agrawal, Amr El Abbadi, and
Trinabh Gupta. 2021. Coeus: A system for oblivious document ranking and
retrieval. InProceedings of the ACM SIGOPS 28th Symposium on Operating Systems
Principles. 672–690.
[6] Sebastian Angel, Hao Chen, Kim Laine, and Srinath Setty. 2018. PIR with com-
pressed queries and amortized query processing. In2018 IEEE Symposium on
Security and Privacy (SP). 962–979.
[7] Hilal Asi, Fabian Boemer, Nicholas Genise, Muhammad Haris Mughees, Tabitha
Ogilvie, Rehan Rishi, Guy N. Rothblum, Kunal Talwar, Karl Tarbe, Akshay Wadia,
Ruiyu Zhu, and Marco Zuliani. 2024. Wally: Batched private nearest neighbor
search at scale.arXiv:2406.06761(2024).
[8] David Cash, Paul Grubbs, Jason Perry, and Thomas Ristenpart. 2015. Leakage-
abuse attacks against searchable encryption. InProceedings of the 22nd ACM
SIGSAC Conference on Computer and Communications Security. 668–679.
[9]Hao Chen, Ilaria Chillotti, Yihe Dong, Oxana Poburinnaya, Ilya Razenshteyn,
and M Sadegh Riazi. 2020. SANNS: Scaling up secure approximate k-nearest
neighbors search. In29th USENIX Security Symposium. 2111–2128.
[10] Qi Chen, Bing Zhao, Haidong Wang, Mingqin Li, Chuanjie Liu, Zengzhong Li,
Mao Yang, and Jingdong Wang. 2021. SPANN: Highly-efficient billion-scale
approximate nearest neighborhood search. InAdvances in Neural Information
Processing Systems, Vol. 34. 5199–5212.
[11] Yang Chen, Hexiang Hu, Yi Luan, Haitian Sun, Soravit Changpinyo, Alan Ritter,
and Ming-Wei Chang. 2023. Can pre-trained vision and language models answer
visual information-seeking questions?. InProceedings of the 2023 Conference on
Empirical Methods in Natural Language Processing (EMNLP 2023). 14948–14968.
[12] Yihang Cheng, Lan Zhang, Junyang Wang, Mu Yuan, and Yunhao Yao. 2025.
RemoteRAG: A privacy-preserving LLM cloud RAG service. InFindings of the
Association for Computational Linguistics: ACL 2025. 3820–3837.
[13] Benny Chor, Eyal Kushilevitz, Oded Goldreich, and Madhu Sudan. 1998. Private
information retrieval.J. ACM45, 6 (1998), 965–981.
[14] Timothy Clem. 2023. The technology behind GitHub’s new code search. GitHub
Engineering Blog. https://github.blog/engineering/the-technology-behind-
githubs-new-code-search/
[15] Thomas Diggelmann, Jordan Boyd-Graber, Jannis Bulian, Massimiliano Cia-
ramita, and Markus Leippold. 2020. CLIMATE-FEVER: A dataset for verification
of real-world climate claims.arXiv:2012.00614(2020).
[16] Jianyang Gao, Yutong Gou, Yuexuan Xu, Yongyi Yang, Cheng Long, and Raymond
Chi-Wing Wong. 2025. Practical and asymptotically optimal quantization of
high-dimensional vectors in Euclidean space for approximate nearest neighbor
search.Proceedings of the ACM on Management of Data3, 3, Article 202 (2025),
26 pages.
[17] Jianyang Gao and Cheng Long. 2024. RaBitQ: Quantizing high-dimensional
vectors with a theoretical error bound for approximate nearest neighbor search.
Proceedings of the ACM on Management of Data2, 3, Article 167 (2024), 27 pages.
[18] Faegheh Hasibi, Fedor Nikolaev, Chenyan Xiong, Krisztian Balog, Svein Erik
Bratsberg, Alexander Kotov, and Jamie Callan. 2017. DBpedia-Entity v2: A test
collection for entity search. InProceedings of the 40th International ACM SIGIR
Conference on Research and Development in Information Retrieval. 1265–1268.
[19] Alexandra Henzinger, Emma Dauterman, Henry Corrigan-Gibbs, and Nickolai
Zeldovich. 2023. Private web search with Tiptoe. InProceedings of the 29th
Symposium on Operating Systems Principles. 396–416.
[20] Hexiang Hu, Yi Luan, Yang Chen, Urvashi Khandelwal, Mandar Joshi, Kenton
Lee, Kristina Toutanova, and Ming-Wei Chang. 2023. Open-domain visual entity
recognition: Towards recognizing millions of Wikipedia entities. InProceedings of
the IEEE/CVF International Conference on Computer Vision (ICCV). 12065–12075.
[21] Mohammad Saiful Islam, Mehmet Kuzu, and Murat Kantarcioglu. 2012. Access
pattern disclosure on searchable encryption: Ramification, attack and mitigation.
In19th Annual Network and Distributed System Security Symposium (NDSS).
[22] Antonia Januszewicz, Jiachen Zhao, Meng Jiang, and Taeho Jung. 2026. RAGtime-
PIANO: Efficient secure remote RAG. Cryptology ePrint Archive, Paper 2026/231.
https://eprint.iacr.org/2026/231
[23] Kalervo Järvelin and Jaana Kekäläinen. 2002. Cumulated gain-based evaluation
of IR techniques.ACM Transactions on Information Systems20, 4 (2002), 422–446.
[24] Suhas Jayaram Subramanya, Fnu Devvrit, Harsha Vardhan Simhadri, Ravishankar
Krishnawamy, and Rohan Kadekodi. 2019. DiskANN: Fast accurate billion-point
nearest neighbor search on a single node. InAdvances in Neural Information
Processing Systems, Vol. 32.
[25] Hervé Jégou, Matthijs Douze, and Cordelia Schmid. 2011. Product quantization
for nearest neighbor search.IEEE Transactions on Pattern Analysis and Machine
Intelligence33, 1 (2011), 117–128.
[26] Jina AI. 2025. jina-reranker-m0: Multilingual multimodal document reranker.
https://huggingface.co/jinaai/jina-reranker-m0
[27] Rosie Jones, Ravi Kumar, Bo Pang, and Andrew Tomkins. 2007. "I know what
you did last summer": Query logs and user privacy. InProceedings of the 16th
ACM Conference on Information and Knowledge Management. 909–914.
[28] Omar Khattab and Matei Zaharia. 2020. ColBERT: Efficient and effective passage
search via contextualized late interaction over BERT. InProceedings of the 43rd
International ACM SIGIR Conference on Research and Development in InformationRetrieval. 39–48.
[29] Andreas Koukounas, Georgios Mastrapas, Sedigheh Eslami, Bo Wang, Moham-
mad Kalim Akram, Michael Günther, Isabelle Mohr, Saba Sturua, Nan Wang, and
Han Xiao. 2024. jina-clip-v2: Multilingual multimodal embeddings for text and
images.arXiv:2412.08802(2024).
[30] Eyal Kushilevitz and Rafail Ostrovsky. 1997. Replication is not needed: Single
database, computationally-private information retrieval. InProceedings of the
38th Annual Symposium on Foundations of Computer Science. 364–373.
[31] Tom Kwiatkowski, Jennimaria Palomaki, Olivia Redfield, Michael Collins, Ankur
Parikh, Chris Alberti, Danielle Epstein, Illia Polosukhin, Jacob Devlin, Kenton Lee,
Kristina Toutanova, Llion Jones, Matthew Kelcey, Ming-Wei Chang, Andrew M.
Dai, Jakob Uszkoreit, Quoc Le, and Slav Petrov. 2019. Natural Questions: A
benchmark for question answering research.Transactions of the Association for
Computational Linguistics7 (2019), 452–466.
[32] Marie-Sarah Lacharité, Brice Minaud, and Kenneth G Paterson. 2018. Improved
reconstruction attacks on encrypted data using range query leakage. In2018
IEEE Symposium on Security and Privacy (SP). 297–314.
[33] Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir
Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim
Rocktäschel, Sebastian Riedel, and Douwe Kiela. 2020. Retrieval-augmented gen-
eration for knowledge-intensive NLP tasks. InAdvances in Neural Information
Processing Systems, Vol. 33. 9459–9474.
[34] Hui Li, Shiyuan Deng, Xiao Yan, Xiangyu Zhi, and James Cheng. 2025. SAQ:
Pushing the limits of vector quantization through code adjustment and dimension
segmentation.Proceedings of the ACM on Management of Data3, 6, Article 359
(2025), 25 pages.
[35] Jingyu Li, Zhicong Huang, Min Zhang, Cheng Hong, Jian Liu, Tao Wei, and
Wenguang Chen. 2025. PANTHER: Private approximate nearest neighbor search
in the single server setting. InProceedings of the 2025 ACM SIGSAC Conference
on Computer and Communications Security. 365–379.
[36] Rasoul Akhavan Mahdavi, Sarvar Patel, Joon Young Seo, and Kevin Yeo. 2026.
InsPIRe: Communication-efficient PIR with server-side preprocessing. In2026
IEEE Symposium on Security and Privacy (SP). 1463–1482.
[37] Mikko I. Malinen and Pasi Fränti. 2014. Balanced k-means for clustering. In
Structural, Syntactic, and Statistical Pattern Recognition (S+SSPR). 32–41.
[38] Yu A Malkov and Dmitry A Yashunin. 2018. Efficient and robust approximate
nearest neighbor search using hierarchical navigable small world graphs.IEEE
Transactions on Pattern Analysis and Machine Intelligence42, 4 (2018), 824–836.
[39] Yulong Ming, Mingyue Wang, Jijia Yang, Jie Xu, Zihan Wu, Cong Wang, and
Xiaohua Jia. 2026. P2RAG: Efficient privacy-preserving RAG service supporting
arbitrary top-𝑘retrieval.arXiv:2603.14778(2026).
[40] John Morris, Volodymyr Kuleshov, Vitaly Shmatikov, and Alexander M Rush.
2023. Text embeddings reveal (almost) as much as text. InProceedings of the 2023
Conference on Empirical Methods in Natural Language Processing. 12448–12460.
[41] Tri Nguyen, Mir Rosenberg, Xia Song, Jianfeng Gao, Saurabh Tiwary, Rangan
Majumder, and Li Deng. 2016. MS MARCO: A human generated MAchine
reading COmprehension dataset. InProceedings of the Workshop on Cognitive
Computation: Integrating Neural and Symbolic Approaches.
[42] Truong Son Nguyen, Daniel Blackley, Ni Trieu, and Evgenios M Kornaropoulos.
2026. PILLAR: Private inverted-index lexical lookup for augmented retrieval.
arXiv:2609.36326(2026).
[43] Priyanka Nigam, Yiwei Song, Vijai Mohan, Vihan Lakshman, Weitian Ding, Ankit
Shingavi, Choon Hui Teo, Hao Gu, and Bing Yin. 2019. Semantic product search.
InProceedings of the 25th ACM SIGKDD International Conference on Knowledge
Discovery & Data Mining. 2876–2885.
[44] Rodrigo Nogueira and Kyunghyun Cho. 2019. Passage re-ranking with BERT.
arXiv:1901.04085(2019).
[45] Sai Teja Peddinti and Nitesh Saxena. 2014. Web search query privacy: Evaluating
query obfuscation and anonymizing networks.Journal of Computer Security22,
1 (2014), 155–199.
[46] Deevashwer Rathee, Jean-Luc Watson, Zirui Neil Zhao, G Edward Suh, and
Raluca Ada Popa. 2026. Onyx: Cost-efficient disk-oblivious ANN search.
arXiv:2604.20401(2026).
[47] Mayank Rathee, Keewoo Lee, and Raluca Ada Popa. 2026. Verifiable PIR with
small client storage. In2026 IEEE Symposium on Security and Privacy (SP). 1423–
1442.
[48] Nils Reimers and Iryna Gurevych. 2019. Sentence-BERT: Sentence embeddings
using siamese BERT-networks. InProceedings of the 2019 Conference on Empirical
Methods in Natural Language Processing and the 9th international joint conference
on natural language processing (EMNLP-IJCNLP). 3982–3992.
[49] Stephen Robertson and Hugo Zaragoza. 2009. The probabilistic relevance frame-
work: BM25 and beyond.Foundations and Trends in Information Retrieval4, 1–2
(2009), 1–174.
[50] Tetsuya Sakai. 2007. Alternatives to Bpref. InProceedings of the 30th Annual
International ACM SIGIR Conference on Research and Development in Information
Retrieval. 71–78.

Yunki Kim, Sunpill Kim, Hyunjung Son, and Jae Hong Seo
[51] Gerard Salton and Christopher Buckley. 1988. Term-weighting approaches in
automatic text retrieval.Information Processing & Management24, 5 (1988),
513–523.
[52] Keshav Santhanam, Omar Khattab, Jon Saad-Falcon, Christopher Potts, and Matei
Zaharia. 2022. ColBERTv2: Effective and efficient retrieval via lightweight late
interaction. InProceedings of the 2022 Conference of the North American Chapter
of the Association for Computational Linguistics: Human Language Technologies.
3715–3734.
[53] Sentence Transformers. 2026. Ettin reranker v1 training data. https:
//huggingface.co/datasets/cross-encoder/ettin-reranker-v1-data
[54] Sacha Servan-Schreiber, Simon Langowski, and Srinivas Devadas. 2022. Private
approximate nearest neighbor search with sublinear communication. In2022
IEEE Symposium on Security and Privacy (SP). 911–929.
[55] Raphael Sourty, Antoine Chaffin, Orion Weller, Paulo Demoura, and Amelie
Chatelain. 2026. DenseOn with the LateOn: Open state-of-the-art single and
multi-vector models. https://huggingface.co/blog/lightonai/denseon-lateon
modellightonai/DenseOn.
[56] Weiwei Sun, Lingyong Yan, Xinyu Ma, Shuaiqiang Wang, Pengjie Ren, Zhumin
Chen, Dawei Yin, and Zhaochun Ren. 2023. Is ChatGPT good at search? inves-
tigating large language models as re-ranking agents. InProceedings of the 2023
Conference on Empirical Methods in Natural Language Processing. 14918–14937.
[57] Nandan Thakur, Nils Reimers, Andreas Rücklé, Abhishek Srivastava, and Iryna
Gurevych. 2021. BEIR: A heterogeneous benchmark for zero-shot evaluation of
information retrieval models. InProceedings of the Neural Information Processing
Systems Track on Datasets and Benchmarks, Vol. 1.
[58] James Thorne, Andreas Vlachos, Christos Christodoulopoulos, and Arpit Mittal.
2018. FEVER: A large-scale dataset for fact extraction and VERification. In
Proceedings of the 2018 Conference of the North American Chapter of the Association
for Computational Linguistics: Human Language Technologies. 809–819.
[59] Baiqiang Wang, Qian Lou, Mengxin Zheng, and Dongfang Zhao. 2025. PIR-RAG:
A system for private information retrieval in retrieval-augmented generation.
arXiv:2509.21325(2025).
[60] Mengzhao Wang, Xiaoliang Xu, Qiang Yue, and Yuxiang Wang. 2021. A com-
prehensive survey and experimental comparison of graph-based approximate
nearest neighbor search.Proceedings of the VLDB Endowment14, 11 (2021),
1964–1978.
[61] Moyang Xie, Jiacheng Gao, Yuan Zhang, and Sheng Zhong. 2026. CoSecRAG:
Efficient Vector Similarity Search with Database and Query Privacy for RAG.
Cryptology ePrint Archive, Paper 2026/1442(2026).
[62] Jheng-Hong Yang, Carlos Lassance, Rafael Sampaio de Rezende, Krishna Srini-
vasan, Miriam Redi, Stéphane Clinchant, and Jimmy Lin. 2023. AToMiC: An
image/text retrieval test collection to support multimedia content creation. In
Proceedings of the 46th International ACM SIGIR Conference on Research and
Development in Information Retrieval. 2975–2984.
[63] Zhilin Yang, Peng Qi, Saizheng Zhang, Yoshua Bengio, William W. Cohen, Ruslan
Salakhutdinov, and Christopher D. Manning. 2018. HotpotQA: A dataset for
diverse, explainable multi-hop question answering. InProceedings of the 2018
Conference on Empirical Methods in Natural Language Processing. 2369–2380.
[64] Fahong Zhang, Weijie Jin, Lixu Wang, Ning Luo, Xiao Wang, and Wei Dong. 2026.
HNSecW: A logarithmic-time MPC protocol for approximate nearest neighbor
search.Proceedings of the VLDB Endowment20, 2 (2026), 284–297.
[65] Xinyu Zhang, Nandan Thakur, Odunayo Ogundepo, Ehsan Kamalloo, David
Alfonso-Hermelo, Xiaoguang Li, Qun Liu, Mehdi Rezagholizadeh, and Jimmy Lin.
2023. MIRACL: A multilingual retrieval dataset covering 18 diverse languages.
Transactions of the Association for Computational Linguistics11 (2023), 1114–1131.
[66] Mingxun Zhou, Andrew Park, Wenting Zheng, and Elaine Shi. 2024. Piano:
Extremely simple, single-server PIR with sublinear server computation. In2024
IEEE Symposium on Security and Privacy (SP). 4296–4314.
[67] Mingxun Zhou, Elaine Shi, and Giulia Fanti. 2025. PACMANN: Efficient private
approximate nearest neighbor search. InInternational Conference on Learning
Representations (ICLR).
[68] Jinhao Zhu, Liana Patel, Matei Zaharia, and Raluca Ada Popa. 2025. Compass:
Encrypted semantic search with high accuracy. In19th USENIX Symposium on
Operating Systems Design and Implementation (OSDI). 915–938.
[69] Yutao Zhu, Huaying Yuan, Shuting Wang, Jiongnan Liu, Wenhan Liu, Chenlong
Deng, Haonan Chen, Zheng Liu, Zhicheng Dou, and Ji-Rong Wen. 2025. Large
language models for information retrieval: A survey.ACM Transactions on
Information Systems44, 1, Article 12 (2025), 54 pages.
[70] Guy Zyskind, Tobin South, and Alex Pentland. 2024. Don’t forget private retrieval:
Distributed private similarity search for large language models. InProceedings of
the Fifth Workshop on Privacy in Natural Language Processing. 7–19.

ENCORE: Private Retrieval Beyond Vector Similarity
Supplementary Material
ENCORE: Private Retrieval Beyond Vector Similarity
A Security Proof
We now prove the query privacy of ENCORE. In ENCORE, the
client runs the protocol at most𝑄times.
Theorem A.1.Let Π1andΠ2be the batch PIR schemes in Fig. 3 for
DBwith batch size 𝑝and for DBwith batch size 𝑅. IfΠ1is𝑄1-query
secure, Π2is𝑄2-query secure, and 𝑄≤min(𝑄 1,𝑄2), then ENCORE
is query private under Definition 3.1.
Proof. We construct Simand use hybrids to show that View Real
andView Idealare indistinguishable.
In ENCORE, Setup embeds DB, clusters the resulting vectors
into𝐿clusters, quantizes each vector against the centroid of its
cluster, and concatenates the codes of each cluster into one record
ofDB. It then runs BatchPIR.Setup twice, on DBwith batch size
𝑝and on DBwith batch size 𝑅. Its output is the public parameter
pp=(pp1,pp2,params) , which both parties get, and the encoded
database cDB=( cDB1,cDB2), whichSgets. The sizes 𝐿,𝑁and batch
sizes𝑝,𝑅are inpp.
In each execution,Csends exactly two messages: the queryq 1of
Stage 1, an output of BatchPIR.Query(pp1,𝐼Real,1), and the queryq 2
of Stage 2, an output of BatchPIR.Query(pp2,𝐼Real,2). By the conven-
tion of Definition 3.2, this holds also when the batching construction
fails, since the failure is handled insideBatchPIR.Query.
Sim( 1𝜆,pp) fixes index sequences 𝐼Ideal,1∈ [𝐿]𝑝and𝐼Ideal,2∈
[𝑁]𝑅. In each execution, Simacts asCdoes, except that it calls
BatchPIR.Query on𝐼Ideal,1 and𝐼Ideal,2 instead of𝐼Real,1 and𝐼Real,2,
and discards the answers it receives. It matches C’s message count
and order.
We define three hybrid views. LetH 0:=View Real, in whichC
generates the messages of both stages. LetH 1be the view in which
Cgenerates the message of Stage 1 and Simgenerates the message
of Stage 2. LetH 2:=View Ideal, in which Simgenerates the messages
of both stages.
H0andH 1.LetAbe a probabilistic polynomial-time adversary
acting as the server which distinguishesH 0fromH 1. We buildB1
against the query security of Π2usingA. On input DB,B1submits
DBto its challenger and receives (pp2,cDB2). It performs the remain-
ing steps of Setup itself: it embeds DB, clusters, quantizes, builds DB
andparams , and runs(pp1,cDB1)←BatchPIR.Setup( 1𝜆,DB,𝑝) . It
gives(1𝜆,DB,pp, cDB) toA. In each of the 𝑄executions,B1re-
ceives the query chosen by A, runs Stage 1 exactly as Cdoes, and
recovers from BatchPIR.Recon the index sequence 𝐼Real,2 thatC
would use in Stage 2. Instead of running BatchPIR.Query itself,B1
submits(𝐼Real,2,𝐼Ideal,2)toQ𝑏and forwards the returned query to
Aas the message of Stage 2.B 1outputs whateverAoutputs.
The setup values and the Stage 1 messages are distributed exactly
as in the protocol, so AseesH 0when𝑏=0andH 1when𝑏=1.
Over the𝑄executionsB1makes at most 𝑄≤𝑄 2queries toQ𝑏,
hence
Pr[A(H 0)=1]−Pr[A(H 1)=1]≤negl(𝜆).
H1andH 2.LetAdistinguishH 1fromH 2. In both hybrids, the
message of Stage 2 is an output of BatchPIR.Query(pp2,𝐼Ideal,2).We buildB2against the query security of Π1usingA. On input
DB,B2embeds, clusters and quantizes as Setup does, builds DB
andparams , and submits DBto its challenger, receiving (pp1,cDB1).
It runs(pp2,cDB2)←BatchPIR.Setup( 1𝜆,DB,𝑅) itself and gives
(1𝜆,DB,pp, cDB) toA. In each of the 𝑄executions,B2receives the
query chosen byA, computes the index sequence 𝐼Real,1∈[𝐿]𝑝as
Cdoes, submits(𝐼Real,1,𝐼Ideal,1)toQ𝑏, and forwards the returned
query toAas the message of Stage 1. It then discardsa 1and, as Sim
does in both hybrids, runs (q2,·)←BatchPIR.Query(pp2,𝐼Ideal,2)
and sendsq 2as the message of Stage 2. It outputs whatever A
outputs.AseesH 1when𝑏=0andH 2when𝑏=1, andB2makes
at most𝑄≤𝑄 1queries toQ 𝑏, hence
Pr[A(H 1)=1]−Pr[A(H 2)=1]≤negl(𝜆).
Combining the two bounds, for every probabilistic polynomial-
timeA,
Pr[A(View Real)=1]−Pr[A(View Ideal)=1]≤negl(𝜆).
□
B Private Retrieval with ColBERTv2
We describe the full private retrieval protocol that scores with
ColBERTv2 [ 52] in Fig. S1. Every record of DB1holds𝑀codes and
every record of DB2holds𝑇𝑑codes, so that the size of a batch PIR
answer does not depend on which record the client fetches. The
implementation measured in Section 6.4 stores each cluster’s codes
as 64 KiB pages instead and fetches a public, query-independent
page budget per search, the sum of the largest per-cluster page
counts over the 𝑝𝑇𝑞probed clusters (446 pages at one bit and 722
at two on NQ), so its Stage 1 batch is larger than 𝑝𝑇𝑞; the figure
keeps the one-record-per-cluster abstraction. The protocol is query
private under Definition 3.1 by the same argument as ENCORE,
since the client sends only batch PIR queries and their batch sizes are
fixed by𝑝,𝑇𝑞,𝑅, and𝐾. In this protocol, a code in DB1includes both
the cluster index and the document index; since DB2is arranged
by document, its codes need not include the document index.
C Evaluation Detail
This supplement retains the full operating-point data and separates
the current low-budget setting from earlier controls. Main-text
communication accounting is on NQ; physical storage is reported on
all six corpora. The NQ PIR parameters do not determine message
lengths on another corpus without constructing its padded bucket
shapes. Capacity padding below means what it means in the main
text: every cluster record is padded to 𝑐=⌈ 1.5𝑁/𝐿⌉ slots so that
all records are the same length, which makes a reported database
size half again the documents it holds.
C.1 Cluster Probe, Precision and Candidate
Sweeps
Tables S1 and S3 give the FP32 cluster probe sweep at 𝑅= 32
and the SAQ2 candidate sweep at 𝑝=64,128, respectively; they

Yunki Kim, Sunpill Kim, Hyunjung Son, and Jae Hong Seo
Parameters:CandSdenote the client and the server. Cruns the protocol for at most 𝑄queries. EncQ :D→R𝑇𝑞×𝑑andEncD :D𝑁→
R𝑁𝑇𝑑×𝑑denote the ColBERTv2 query and document encoders, which output one 𝑑-dimensional vector per token, where a query is padded
to𝑇𝑞tokens and a document to 𝑇𝑑tokens; Quant denotes the ColBERTv2 quantizer. 𝜆denotes the security parameter, 𝐿the number of
clusters,𝑀the number of token vectors in the largest cluster, 𝑝the number of clusters the client retrieves per query token, 𝑅the number
of candidates,𝐾the number of returned documents, and𝑚the code length of a quantized token vector.
Setup:
• Sencodes its database asDB′←EncD(DB), clustersDB′into𝐿clusters, and computes the centroids{c 𝑖}𝑖∈[𝐿] .
• S quantizes each vector against the centroid of its cluster as (params,DB′′)←Quant(DB′,{c𝑖}𝑖∈[𝐿]), where every code has 𝑚
bits. For each cluster,Sconcatenates its codes and pads to𝑀𝑚bits, giving DB1∈{0,1}𝐿×𝑀𝑚.
• SrearrangesDB′′∈{0,1}𝑁𝑇𝑑×𝑚by document, giving DB2∈{0,1}𝑁×𝑇𝑑𝑚.
• S runs(pp1,cDB1) ←BatchPIR.Setup( 1𝜆,DB1,𝑝𝑇𝑞),(pp2,cDB2) ←BatchPIR.Setup( 1𝜆,DB2,𝑅), and(pp3,cDB3) ←
BatchPIR.Setup(1𝜆,DB,𝐾).
• Ssendspp1,pp2,pp3, andparamstoC.
Stage 1 (Candidate Selection):
• C encodes its query by EncQ , and for each of the 𝑇𝑞resulting vectors, selects the indices of the 𝑝centroids with the largest cosine
similarity to it. Let𝐼 1∈[𝐿]𝑝𝑇𝑞be the resulting index sequence.
• Cruns(q 1,s1)←BatchPIR.Query(pp1,𝐼1)and sendsq 1toS.
• Srunsa 1←BatchPIR.Answer(pp1,cDB1,q1)and returnsa 1toC.
• C runs BatchPIR.Recon(pp1,s1,a1)and parses it to obtain the document indices and the codes of the vectors in the 𝑝𝑇𝑞fetched
clusters. From these document indices and codes, Cscores each document appearing in them against its query as ColBERTv2 does,
and selects the index sequence𝐼 2∈[𝑁]𝑅of the𝑅highest-scoring documents.
Stage 2 (Reranking):
• Cruns(q 2,s2)←BatchPIR.Query(pp2,𝐼2)and sendsq 2toS.
• Srunsa 2←BatchPIR.Answer(pp2,cDB2,q2)and returnsa 2toC.
• C runs BatchPIR.Recon(pp2,s2,a2)and parses it to obtain the codes of all tokens of DB[𝐼 2]. From all of these codes, Cscores the
𝑅documents against its query as ColBERTv2 does, and selects the index sequence 𝐼3∈[𝑁]𝐾of the𝐾highest-scoring documents.
Stage 3 (Document Retrieval):
• Cruns(q 3,s3)←BatchPIR.Query(pp3,𝐼3)and sendsq 3toS.
• Srunsa 3←BatchPIR.Answer(pp3,cDB3,q3)and returnsa 3toC.
• Cruns(doc 1,...,doc𝐾)←BatchPIR.Recon(pp3,s3,a3)and outputs these𝐾documents.
Figure S1: A private retrieval protocol with ColBERTv2
vary different controls. Selection on these queries is descriptive; the
probe cap𝑝≤128is imposed before the 0.5-point rule, not obtained
from that rule. The precision sweep in Table S2 also reports the
absolute MRR, nDCG and ANN recall@10 behind the figure.
C.2 Matched Precision and Estimator Ablation
Tables S6 and S7 supplement the main nDCG table. The SAQ2-
versus-FP32 minimum retention, computed from the three-seed
means, is 99.19%.
C.3 Full Evaluation Splits and
Development/Test Control
Full-split query counts, MRR, exhaustive FP32 and estimator-only
scores, and results excluding the 400-query subsets used for selec-
tion are preserved in the accompanying summary.
Because we selected the retrieval structure on the 400-query
subsets, we re-measure nDCG@10 on all evaluation queries with the
same retrieval structure and cross-encoder (Table S8). SAQ2 loses at
most 0.35 points of nDCG@10 against FP32 on the six corpora. Thecross-encoder now increases nDCG@10 over the Stage 1 ranking
alone on all six corpora; on MS MARCO, its change of −0.09points
on the subset becomes +1.63. All evaluation queries include the
400 queries used for selection, and removing them changes SAQ2
nDCG@10 by at most 0.80 points (last column of Table S8).
A separate selection study uses 400 further queries on NQ, Hot-
potQA and Climate-FEVER, disjoint from the main 400-query sub-
sets and split into 200 development and 200 test queries. On FP32
development results, the rule selects (𝑝,𝑅) within 0.5 points of
both best metrics, preferring smaller 𝑝and then𝑅; if infeasible,
it minimizes the larger metric regret. It then selects the smallest
SAQ bit budget meeting the matched-FP32 criterion or retains FP32.
This study does not apply the main 𝑝≤128cap. The decisions are
frozen before test scoring, but these queries had appeared in earlier
baseline experiments and are not a project-wide untouched test set.
On NQ the selected setting has 7.00 points lower candidate re-
call and 1.85 points higher nDCG than FP32 at 𝑝=512,𝑅= 256.
HotpotQA’s selected SAQ2 setting loses 0.93 points nDCG to its
matched FP32 setting. Climate-FEVER retains FP32 because neither

ENCORE: Private Retrieval Beyond Vector Similarity
Table S1: FP32 cluster probe sweep at 𝑅=32, 400 queries per corpus. Cells report MRR/nDCG/ANN recall at 10 ( ×100). These
descriptive values expose the𝑝≤128probe cap and the joint 0.5-point selection rule.
𝑝NQ HotpotQA MS MARCO FEVER Climate-FEVER DBpedia
1 26.85/27.43/36.78 36.49/25.57/25.53 18.33/20.89/43.02 36.64/35.26/25.78 33.28/22.51/43.25 48.31/22.48/28.25
4 41.32/42.90/59.93 58.52/44.21/47.26 26.83/31.04/65.42 62.06/60.29/47.15 45.50/32.92/69.24 62.76/32.23/48.16
16 50.38/52.95/76.84 76.11/60.93/68.54 32.17/37.66/80.79 79.21/77.43/65.65 51.03/38.11/84.05 70.99/38.51/65.65
32 52.81/55.86/82.61 82.79/67.50/77.17 34.08/39.81/86.29 84.55/82.90/73.59 52.29/39.50/89.26 72.89/40.31/72.61
64 55.83/59.31/87.80 88.22/72.87/84.78 35.44/41.47/90.33 88.37/86.85/80.37 53.33/40.53/92.87 74.48/41.73/78.93
100 57.02/60.62/90.72 90.75/75.56/88.76 35.88/42.00/92.33 90.41/88.99/83.94 53.33/40.57/94.58 75.14/42.22/82.63
128 57.64/61.28/92.38 91.48/76.56/90.73 36.04/42.21/93.47 90.80/89.41/85.92 53.54/40.76/95.38 75.89/42.79/84.49
256 58.67/62.61/95.74 92.83/78.64/94.87 36.59/42.98/96.07 92.67/91.36/91.03 53.80/40.92/97.16 76.82/44.21/89.31
512 59.17/63.28/97.77 93.30/79.45/97.39 37.34/43.89/97.88 93.71/92.38/95.20 53.98/41.10/98.32 77.46/45.22/93.62
Table S2: Complete precision sweep at the selected 𝑝,𝑅=32. Each cell reports MRR/nDCG/ANN recall at 10 ( ×100), on the same
400 queries. The first column is nominal SAQ bits per dimension. Matched FP32 final quality is in Table 2.
Bits NQ HotpotQA MS MARCO FEVER Climate-FEVER DBpedia
0.5 55.63/58.48/54.17 82.81/66.00/40.02 34.39/39.94/55.43 88.38/86.56/49.46 51.37/37.94/47.06 74.15/41.20/47.59
1 57.15/60.54/73.40 91.33/75.73/65.38 34.35/40.11/68.24 90.90/89.33/68.32 53.46/40.26/68.88 75.66/42.80/66.04
1.5 57.62/61.25/80.14 91.46/76.50/73.65 35.40/41.44/79.68 90.83/89.28/74.23 53.59/40.49/75.76 75.06/42.66/72.42
2 57.60/61.24/83.93 91.40/76.31/78.42 35.44/41.49/83.41 90.92/89.33/78.59 52.95/40.20/81.57 75.27/42.81/75.44
3 57.73/61.29/88.14 91.30/76.31/85.43 35.24/41.21/86.69 90.84/89.37/82.33 53.19/40.35/86.94 75.36/42.72/80.48
4 57.49/61.09/89.97 91.50/76.39/87.78 35.54/41.54/88.34 90.80/89.41/83.96 53.11/40.42/90.05 75.59/42.77/82.50
Table S3: SAQ2 across cluster probe and candidate budgets,
400 queries per corpus; each entry is MRR@10/nDCG@10
(×100).
Corpus𝑝 𝑅=32𝑅=64𝑅=128𝑅=256
NQ 64 55.72/59.17 55.98/59.40 55.57/59.03 55.35/58.72
128 57.60/61.24 57.82/61.40 57.27/60.91 57.05/60.59
HotpotQA 64 88.12/72.76 88.21/73.69 88.33/74.50 88.58/75.04
128 91.40/76.31 91.56/77.52 91.57/78.32 91.87/78.96
MS MARCO 64 35.44/41.49 34.98/40.70 35.00/40.62 34.92/40.49
128 36.17/42.41 35.74/41.63 35.62/41.39 35.58/41.36
FEVER 64 88.49/86.79 88.05/86.61 87.64/86.19 87.42/86.03
128 90.92/89.33 90.55/89.19 90.04/88.62 89.77/88.40
Climate-FEVER 64 52.95/40.20 53.00/39.99 52.24/39.23 50.83/37.90
128 53.10/40.48 52.95/40.24 52.25/39.42 50.82/38.04
DBpedia 64 73.72/41.43 73.85/40.92 73.09/40.41 72.47/40.01
128 75.27/42.81 75.27/42.28 74.41/41.78 73.63/41.33
Table S4: Candidate-budget control: SAQ2 at fixed 𝑝=128,
400 queries. Scores are nDCG@10; Δis𝑅=32minus𝑅=256
(points). The main setting instead uses 𝑝=64on MS MARCO
and Climate-FEVER.
Corpus𝑅=256𝑅=32Δ
NQ 60.59 61.24 +0.65
HotpotQA 78.96 76.31 -2.65
MS MARCO 41.36 42.41 +1.05
FEVER 88.40 89.33 +0.93
Climate-FEVER 38.04 40.48 +2.44
DBpedia 41.33 42.81 +1.48
compressed budget meets the development criterion. Precision is
corpus-dependent; two bits do not always suffice.Table S5: Scorer-size trade-off on the same SAQ2/ 𝑅=32can-
didates. Each cell is nDCG@10 / CPU seconds / GPU millisec-
onds. Quality uses 400 queries; times are five-query means
after warmup, including tokenization, on four CPU cores or
one L40S. This harness differs from the client replay.
Corpus 17M 150M 400M
NQ 61.65/0.41/20 66.21/7.68/136 67.98/21.81/350
HotpotQA 76.25/0.23/14 77.20/4.20/81 77.90/12.04/204
MS MARCO 41.96/0.14/11 45.15/2.81/62 44.80/7.77/151
FEVER 88.96/0.60/24 89.81/10.47/168 89.83/27.09/432
Climate-FEVER 40.33/0.57/24 43.85/10.39/171 43.50/27.34/437
DBpedia 42.13/0.28/14 44.90/5.30/93 45.63/13.90/230
Table S6: MRR@10 for matched pipelines, and the nDCG
effect of adding the default cross-encoder to SAQ2 estimator-
only ranking at selected 𝑝,𝑅=32.Δ𝐶𝐸is CE minus estimator-
only.
Corpus FP32 SAQ1 SAQ2Δ 𝐶𝐸
NQ 57.64 57.15 57.60 +7.27
HotpotQA 91.48 91.33 91.40 +6.26
MS MARCO 35.44 34.35 35.44 -0.09
FEVER 90.80 90.90 90.92 +1.78
Climate-FEVER 53.33 53.46 52.95 +3.55
DBpedia 75.89 75.66 75.27 +2.16
C.4 Models and Token Representations
DenseOn’s training sources and the Ettin reranker data mixture
include evaluation-domain training data [ 53,55]. The released Col-
BERTv2 checkpoint is trained on MS MARCO [ 52]. Within-pipeline
precision contrasts keep the model fixed; cross-pipeline results also
reflect different models and training.

Yunki Kim, Sunpill Kim, Hyunjung Son, and Jae Hong Seo
Table S7: Additional nDCG contrasts (differences in points)
at selected 𝑝,𝑅=32. SAQ1/SAQ2/SAQ4 denote nominal SAQ
bits.
Corpus SAQ1−FP32 SAQ2−SAQ1 SAQ4−SAQ1
NQ−0.74 0.70 0.55
HotpotQA−0.83 0.58 0.66
MS MARCO−1.36 1.38 1.43
FEVER−0.08 0.00 0.08
Climate-FEVER−0.27−0.06 0.16
DBpedia0.01 0.01−0.03
Table S8: nDCG@10 ( ×100) on all 26,438 evaluation queries,
with the settings of Table 2; Δ𝐶𝐸is SAQ2 CE minus estimator-
only. The last column drops the 400 queries that fixed 𝑝and
𝑅, which leaves no DBpedia query. MS MARCO uses develop-
ment judgments.
Corpus Queries FP32 CE SAQ2 CEΔ 𝐶𝐸 SAQ2 CE†
NQ 3,452 60.84 60.74 +4.33 60.68
HotpotQA 7,405 75.42 75.07 +6.17 75.00
MS MARCO 6,980 42.23 42.17 +1.63 42.21
FEVER 6,666 88.71 88.74 +2.16 88.70
Climate-FEVER 1,535 42.42 42.46 +5.16 43.26
DBpedia 400 42.79 42.81 +2.16 –
Table S9: Separate development-selected configurations on
200 test queries per corpus. 𝑏=32is FP32. This uncapped
rule differs from the main operating-point choice.
Corpus𝑝 𝑅 𝑏MRR nDCG Crecall@𝑅
NQ 512 32 2 54.03 59.96 90.75
HotpotQA 512 128 2 92.27 78.97 84.75
Climate-FEVER 256 64 32 56.19 42.91 62.98
The main-text scorer ladder uses identical selected SAQ2/ 𝑅=32
candidates and text across its three cross-encoder sizes. Table S10
retains per-corpus native token storage.
Table S10: Stored representation volumes, in GiB. Native Col-
BERTv2 counts unpadded centroid IDs and packed residuals;
ENCORE counts SAQ2 entries with capacity padding. Native
posting lists, document offsets, and codec parameters are
excluded. Neither column includes text, PBC replication, or
cryptographic expansion. This is not a complete-index or
PIR-latency comparison.
Stored tokens Native payload ENCORE
Corpus per document 1-bit 2-bit SAQ2
NQ 92.5 4.62 8.32 0.91
HotpotQA 59.4 5.79 10.42 1.78
MS MARCO 67.5 11.12 20.01 3.01
FEVER 93.7 9.46 17.02 1.85
Climate-FEVER 93.7 9.46 17.02 1.85
DBpedia 64.2 5.54 9.98 1.53Table S11: Physical first-stage storage. Entry sizes include
identifiers and SAQ metadata. Database sizes include capacity
padding, before PBC replication and cryptographic encoding;
document text is a separate database.
Entry bytes Cluster database (GiB) Reduction
Corpus SAQ1/2 FP32 SAQ2 FP32/SAQ2
NQ 140/244 11.52 0.91 12.61×
HotpotQA 132/244 22.49 1.78 12.61×
MS MARCO 132/244 37.99 3.01 12.61×
FEVER 140/244 23.28 1.85 12.61×
Climate-FEVER 140/244 23.28 1.85 12.61×
DBpedia 132/236 19.92 1.53 13.03×
The SAQ encoder correction is at its 1-bit guard, from num_bits_
> 1tonum_bits_ > 0 . On the six BEIR corpora, capacity-bounded
assignment moved 5.04–8.73% of documents off their nearest cen-
troid and never needed a fallback beyond their 64 nearest centroids;
MIRACL needed one. The NQ client’s approximately 45 MiB of pub-
lic metadata includes 12 MiB of centroids, a 30.05 MiB directory and
2.25 MiB of rotation, and the client component times exclude fixture
materialization. At 𝑝=64,𝑅= 32the protocol moves 119.44 MiB.
Message lengths must be re-measured whenever a budget change
changes the bucket shape.
For the baselines, Tiptoe scores one cluster under PCA-192 with
five-bit integer slots and encoder-specific scaling, and its decrypted
rankings match an exact integer-score oracle on all 400 queries;
PACMANN walks its degree-32 graph for 20 steps along three
paths toward 𝑘=100, under its native PCA-192 pipeline or our 768-
dimensional adaptation. With their released encoder on NQ, the two
reach 15.65 and 24.70 MRR@10 beside the released rows of Table 3,
as means of three runs, and in the run we timed spend 0.144 and
0.080 s per search in their online nearest-neighbor stage, PACMANN
spending 0.0846 s on DenseOn under the same PCA; these times
exclude document retrieval and recurring preprocessing, and we
measured nothing comparable for ENCORE, whose costs Section 6.5
accounts for by component. With the released batching, 68.38% of
the requested records arrive on NQ (68.39, 68.63 and 68.13% in the
three runs), 80.99% on MS MARCO, 78.23% on HotpotQA, 57.58%
on FEVER, 57.50% on Climate-FEVER and 60.02% on DBpedia, and
552,377 of 768,000 on DenseOn at PCA-192 on NQ; in each of the
three corrected runs all 768,000 requested records were issued, with
graph-walk seeds 1, 2 and 3. Applying Piano to our own padded
cluster database would give hints of 0.97, 1.69 and 21.25 GiB for
SAQ1, SAQ2 and FP32 on NQ, allowing 532 accesses per epoch.
The candidate recall after each slash in Table 3 compares the
candidate sets themselves. ENCORE with SAQ2 holds a larger share
of the relevant documents among its 32 candidates than every
baseline on every corpus except DBpedia, where PILLAR holds
more, and leads PACMANN 768 by 0.67 points on DBpedia to 22.58
on HotpotQA. With SAQ1 it holds the same share as PACMANN
768 on MS MARCO and less on Climate-FEVER and DBpedia, by
0.08 and 0.20 points, yet reranks to a higher nDCG@10 on all three,
so candidate recall alone does not account for every difference in
nDCG@10.
Our ColBERTv2 instance uses 128-dimensional token embed-
dings, documents capped at 180 tokens on MS MARCO and 300

ENCORE: Private Retrieval Beyond Vector Similarity
Table S12: 768-dimensional configurations of PACMANN and PILLAR, which we built: our embeddings without the PCA-192
transform, otherwise as the adaptations of Table 3, whose format this table follows; the two ENCORE rows are repeated from it
for reference. Bold: the best value of each column, lowest for MiB and GiB.
NQ HotpotQA MS MARCO FEVER C-FEVER DBpedia Wiki6M NQ
System nDCG Crec. nDCG Crec. nDCG Crec. nDCG Crec. nDCG Crec. nDCG Crec. nDCG Crec. MiB GiB
[67] 768 50.4178.0050.2554.2139.1772.4273.9478.9334.7651.5638.8334.3014.4132.83320.541.85[67] 768 + CE 55.75 54.59 38.76 75.44 38.62 40.55 20.46 332.46
[42] 768 51.9877.2464.0766.0842.2375.1784.8689.5929.7439.6743.5139.12n/an/a98.3462.56[42] 768 + CE 56.44 68.25 41.25 86.52 32.4545.07n/a 110.26
Ours SAQ1 60.54 81.35 75.73 75.50 40.11 72.4289.3392.9240.2651.48 42.80 34.10 21.62 34.08 158.060.04
Ours SAQ261.24 84.04 76.31 76.7941.4975.75 89.33 93.0740.2052.7442.81 34.9722.11 34.42218.810.04
elsewhere, queries at 32 except 64 on Climate-FEVER, FP16 en-
coding with FP32 normalization and MaxSim, and partial-MaxSim
candidate generation without PLAID pruning. Its published BEIR
nDCG@10 values are 56.2, 66.7, 78.5, 17.6 and 44.6 on NQ, Hot-
potQA, FEVER, Climate-FEVER and DBpedia, which our runs re-
produce closely enough to rule out a weakened instance.
For the private late-interaction implementation, each 64 KiB
page has an 8-byte header and as many token records as fit. Pages
preserve the abstract cluster membership of Fig. S1. The number
requested is a public upper bound, rather than the actual count for
the selected clusters. At NQ, two cluster probes/token and 𝑇𝑞=32,
the first of the three index builds produces 669/1,083 Stage 1 buckets
for 1-/2-bit residuals, respectively. Stage 2 uses 12,288 buckets at
𝑅=8,192, and Stage 3 uses 15 for 𝐾= 10. Those stages account
for 339.73, 3,936.00 and 8.14 MiB per search at one bit, and 549.96,
4,080.00 and 8.14 at two, the document retrieval round being shared.
A 96 KiB fresh key rides on each of the 12,972 and 13,386 requests,
1,216.13 and 1,254.94 MiB of the totals. Full-field and byte equality
were checked on the measured representative shapes. Quality at
𝑅= 256comes from the candidate sweep. The 𝑅= 256figures
are a separate build and measurement, not the same shapes at a
smaller count. Stage 2 there uses 384 buckets of 21,277 records
against 12,288 buckets of 746, so its request grows from 311,296 to
425,984 bytes while its response is unchanged, and the per-search
totals are 512.87 and 727.61 MiB rather than the 471 and 686 that
holding the shapes fixed would predict. Over the three builds the
Stage 1 bucket counts average 699.7 and 1,138.3, and the per-search
totals are 4,299.44 and 4,666.20 MiB at 𝑅= 8,192and 528.44 and
755.70 MiB at 𝑅=256. Stages 1 and 3 are untouched, since their
bucket counts do not depend on 𝑅; we confirmed their directories
and record counts are bit-identical, and the correctness gate passed
91 of 91 field-parity and byte-equality checks per configuration.
The budgets are still not matched against our𝑅=32.
C.5 The LateOn Comparison
LateOn is a different checkpoint from ColBERTv2, so its token
encodings and index are ours rather than reused; only the corpus
text, query identifiers and relevance judgments are shared with the
rest of this evaluation. It emits 128-dimensional token vectors at a
document length of 300 and a query length of 32, and it stores 65.7
to 111.7 tokens per document across the six corpora, 266M on NQ
and 627M on MS MARCO.Table S13: LateOn against ENCORE on all six corpora, ev-
ery document and the same 400 queries. nDCG@10 ×100;
ENCORE is SAQ2 at 𝑅=32.Payloadis LateOn’s stored cen-
troid identifiers and residuals,Indexthe shards we built, both
in GiB, beside our capacity-padded SAQ2 cluster database.
Neither is a PIR layout; the per-search communication of a
padded LateOn layout is in Section 6.4.
nDCG@10 GiB
Corpus ENCORE 1-bit 2-bit ENCORE Pay. Index
NQ 61.24 60.09 62.02 0.91 8.93 21.41
HotpotQA 76.31 75.05 77.76 1.78 11.52 27.85
MS MARCO 41.49 40.76 42.52 3.01 21.02 50.34
FEVER 89.33 90.71 92.20 1.85 20.29 48.57
Climate-FEVER 40.20 31.39 34.37 1.85 20.29 48.57
DBpedia 42.81 42.75 45.18 1.53 11.01 26.83
The differences of LateOn minus ENCORE SAQ2 on the same 400
queries at two bits are +2.87nDCG on FEVER, +2.37on DBpedia,
−5.83on Climate-FEVER, +0.78on NQ,+1.45on HotpotQA and
+1.03on MS MARCO. At one bit LateOn loses Climate-FEVER by
8.81 points.
Two implementation facts qualify Table S13. First, each cor-
pus is indexed as independent shards of about 425,000 to 450,000
documents, because the indexer returns the growing index to the
accelerator on every addition and a single index stalled past 1.35M
documents; each shard is built by one create call, searched, mea-
sured and deleted before the next, and retrieval takes the top 100
from every shard and merges them by MaxSim score. The shards
therefore hold one centroid table each, so the index column is
slightly above what one index would occupy, and the merge is an
approximation on top of the per-shard approximation. For the five
corpora beyond NQ no full index was ever resident: the column
sums per-shard measurements. Climate-FEVER’s 2-bit index alone
is larger than the free space the run started with, so building shard
by shard was necessary rather than preferable. The reported quality
averages three independent index builds. Second, the payload col-
umn applies the accounting of Table S10 to those token counts, so it
is comparable with the ColBERTv2 rows; the gap between the two
columns, a factor of about 2.4 at two bits, is what posting structure
and identifier mappings add to a payload count in a real index.

Yunki Kim, Sunpill Kim, Hyunjung Son, and Jae Hong Seo
Section 6.4 reports the per-search communication of a padded page
layout built for it.
C.6 The Released RAGtime-PIANO Backend
A client-preprocessing PIR such as Piano [ 66] trades a stored hint
for cheap online queries, and how that trade goes depends on how a
design cuts its corpus into records. The hint holds Θ(√𝑛polylog𝑛)
parities over 𝑛records while the database holds 𝑛, and both scale
with the record width, so the record count alone decides their ratio.
ENCORE packs a padded cluster into one record, 4,096 of them
on NQ, and Piano would hold a 1.69 GiB hint against a 0.91 GiB
database, enough for about four searches per epoch. RAGtime-
PIANO [ 22] stores one record per vector, 2.68M of them, so we built
and ran its released Piano backend: its hint stays small, 2.34 GiB
against a 20.46 GiB database, and is not what makes it expensive.
The epoch budget is. Its released path requests every vector of every
selected cluster rather than padding to a public count. Projected
onto NQ at the 4,096 clusters and 100 cluster probes its own paper
uses, a search asks for roughly 65,500 records against the 24,238 an
epoch allows: it spends nearly three epochs on one search, each re-
streaming that database in 45.9 s, where we take about four searches
from one.
We ran the public Piano backend of RAGtime-PIANO on syn-
thetic databases of known content, one record per vector at its fixed
8 KiB record width. The record width is a compile-time constant
independent of what a record holds, and the client’s vector path
decodes a record as 768 double-precision values.
The correctness check inside the released client is commented
out, so we compared its recovered records with the source ourselves.
At𝑛=4,096,1,048,576and2,681,468, all twenty requested records
matched byte for byte. Asking for more records than one hint epoch
allows produces no error: at 𝑛=4,096, whose epoch allows 532
accesses, a list of 700 indices returned 532 correct records and the
client reported normal completion, dropping the remaining 168.
Any run whose request list exceeds the epoch budget therefore
reports quality and timing for a truncated workload.
Table S14 gives what the client reports at two database sizes.
The hint column is the persistent client storage the client reports
for itself, which counts a replacement database record for every
backup set in addition to the two sets of parities, and matches the
accounting behind our own cluster figures above; at the larger size
the measured resident set is 5.01 GiB, 2.14 times that hint, in line
with the 2.16 to 2.18 we observed on our cluster layout. The released
build completes setup at the smaller size unmodified, and fails at the
larger one inside its own transport layer, attempting a 16,471,425-
byte chunk against a 12,582,912-byte limit. We raised that constant
to 96 MiB in both binaries, changing two lines and nothing else,
to obtain the second column. We did not build its homomorphic
centroid stage, and we report no retrieval quality for it. The fetch
count the main text projects uses its own published 4,096 clusters
and 100 cluster probes and the mean occupancy those give on NQ,
654.7 vectors per cluster, rather than our capacity-padded 982; its
own evaluation is at 65,000 documents, so carrying that layout to
2.68M is our extrapolation.Table S14: The released RAGtime-PIANO backend at two
database sizes, one 8 KiB record per vector.Budget: accesses
per hint epoch,⌊√𝑛ln𝑛⌋ ;Hint: the persistent client storage
the client reports;Peak: its measured resident set. The larger
size needed the transport constant raised from 12 to 96 MiB.
𝑛=1,048,576𝑛=2,681,468
Epoch budget 14,195 24,238
Local sets 77,824 159,744
Backup sets 49,152 73,472
Hint (GiB) 1.35 2.34
Client peak (GiB) – 5.01
Database (GiB) 8.00 20.46
Setup (s) 20.9 45.9
Setup streamed (MiB) 8,192 20,949
C.7 Baseline Communication, PIR Shapes and
Timing Detail
Table S15: NQ communication accounting (MiB/search). On-
line is query-dependent; Pre. is per-search precomputable
material; Epoch is recurring hint streaming. Totals use un-
rounded counters. Both document-retrieval endpoints are
composed from measured message shapes, not integrated
baseline timings.
System Online Pre. Epoch Total
Tiptoe 7.36 41.57 0.00 48.93
Tiptoe + CE 16.18 44.66 0.00 60.85
PACMANN PCA-192 52.21 1.41 55.84 109.45
PACMANN PCA-192 + CE 61.03 4.50 55.84 121.37
PACMANN 768 119.71 1.41 199.43 320.54
PACMANN 768 + CE 128.53 4.50 199.43 332.46
ENCORE SAQ1 135.56 22.50 – 158.06
ENCORE SAQ2 196.31 22.50 – 218.81
SAQ2 minus baseline + CE nDCG (points): Tiptoe +29.85; PACMANN PCA-192 +7.03;
PACMANN 768+5.49.
Table S16 repeats this accounting on the six BEIR corpora and
Wiki6M. Each InsPIRe round is measured on its fullest public bucket:
text rounds hold the corpus’s own 2 KiB records, and cluster rounds
hold random records of the exact padded width, since message sizes
depend only on the public shape; on NQ the real SAQ2 cluster store
gives the same bytes. Every message size was identical across the
three measured queries. PACMANN’s online traffic counts the sub-
queries its corrected client issues. Table S19 retains representative-
bucket measurements. The four-core group measures three targets
once each after one excluded warmup and preprocesses the data-
base once per shape. The older 60-core group is a separate control;
core allocations are resources made available, not measurements
of utilized CPU time. The backend uses invertible 15-bit record
encoding at plaintext modulus 65,535 and the measured interpola-
tion/packing path. Fresh key material is serialized per bucket. These
checks add no security guarantee beyond the main protocol’s batch
PIR assumptions.
The current NQ Stage 1 shape has 88 padded records of 239,612
bytes; Stage 2 has 164,995 records of 2,048 bytes. Duplicate hash
destinations are stored only once, explaining why total occupied
slots can be below3 𝑁. Every query nevertheless accesses all the

ENCORE: Private Retrieval Beyond Vector Similarity
Table S16: Communication on seven workloads (MiB/search): online, per-search precomputable and amortized epoch traffic, as
in Table S15, with the rows and parameters of Table 3.
System NQ HotpotQA MS MARCO FEVER Climate-FEVER DBpedia Wiki6M
Released
Tiptoe [19] 48.93 49.01 52.87 52.77 52.77 48.99 n/a
PACMANN [67] 66.83 84.85 107.78 89.74 89.74 81.08 n/a
Our adaptations (our embeddings)
[19] 48.93 49.01 52.87 52.77 52.77 48.99 52.79
[19] + CE 60.85 66.93 67.04 66.93 66.93 66.91 66.95
[67] PCA-192 109.45 127.04 162.27 132.81 132.81 121.51 138.93
[67] PCA-192 + CE 121.37 144.96 176.44 146.97 146.97 139.42 153.10
[67] 768 320.54 384.55 466.98 393.10 393.10 369.62 408.94
[67] 768 + CE 332.46 402.47 481.15 407.27 407.27 387.53 423.11
Ours SAQ1 158.06 231.56 180.56 247.31 136.69 215.81 141.19
Ours SAQ2 218.81 357.56 286.31 368.81 197.44 319.31 208.69
Table S17: Communication (MiB/search) and client storage
(GiB) as designed, with PACMANN and PILLAR on Piano.
Adaptations with CE.
NQ MS MARCO MIRACL
System MiB GiB MiB GiB MiB GiB
Released
Tiptoe [19]48.93<0.01 52.87<0.01 61.31<0.01
PACMANN [67] 66.83 0.52 107.78 1.02 186.73 2.13
PILLAR†[42] 98.42 4.55 134.33 8.07 287.21 17.25
Our adaptations
[19] + CE 60.85<0.0167.04<0.0179.80<0.01
[67] + CE 121.37 0.52 176.44 1.02 285.20 2.13
[42] + CE 59.54 30.92 81.00 49.39 143.25 123.86
Ours SAQ1 158.06 0.04 180.56 0.11 329.06 0.41
Ours SAQ2 218.81 0.04 286.31 0.11 527.06 0.41
public buckets. The fixed-shape byte accounting includes the empty-
bucket dummies.
Using the representative means, the sequential server evaluation
estimate is
192(1.087986)+48(0.420566)=229.08 s,
and the client-local PIR estimate is
192(0.138012)+48(0.103445)=31.46 s.
The latter includes key/query generation, serialization and answer
recovery, and excludes server wait. Subtracting server evaluation
from client-clock round time would mix other server and transport
work into the client estimate. Likewise, equal bucket times with
different allocated core counts do not by themselves establish CPU
core-seconds or ideal parallel speedup. Measured as CPU time,
server evaluation costs 1.062 core-seconds per cluster bucket and
0.432 per text bucket, so a search requires about 225 server core-
seconds. The database-dependent server preprocessing measured
per bucket in Table 7 gives the sequential estimate
192(267.154526)+48(73.492403)
=54,821.30 s≈15.2 hours.The terms count the 192 cluster and 48 candidate-text buckets, each
preprocessed once. This is a sum of representative-bucket timings
before online queries, excluding embedding and indexing; it is not
parallel wall-clock time.
Table S17 gives the cost of each system as designed, with PAC-
MANN and PILLAR on Piano, and Table S18 the per-bucket mea-
surements behind the main cost table, where both are costed on
InsPIRe with the PBC batching of ENCORE: PACMANN issues 144
bucket queries in each of its 20 graph rounds, and PILLAR one
query per bucket of each tree level and of its embedding database;
a baseline row adds the 𝐾= 10document round and a + CE row
the𝑅=32round instead. Table S20 gives the same measurements
for the other four text corpora and Table S21 the resulting cost per
search on all seven. The server time of the graph-record bucket of
PACMANN moved by up to 25% between runs, so its rows are the
mean of three runs; every other bucket was measured in one run.
Each PIR database is measured on its fullest bucket, with random
records of the exact width, on the cores and with the binary of
Table S19; for databases above 40 million rows the bucket holds
the mean load plus four standard deviations. One-time server pre-
processing, summed over the buckets of the first stage, takes 1.7
core-hours for PACMANN, 133.8 for PILLAR and 49.0 for ENCORE
on NQ, and its peak resident memory, summed over those buckets,
is 0.27, 24.3 and 4.8 TiB: PACMANN’s small records are cheaper to
preprocess than our cluster records. The PACMANN adaptation
rows of the main quality tables use its graph walks with every re-
quested record delivered, as a PIR without hint misses returns them;
with its Piano client, which loses 0.07 to 0.72% of the issued records,
nDCG@10 differs by at most 0.26 points and Crecall@32 by at
most 0.28. The 768-dimensional PACMANN rows of Table S12 were
measured with the Piano client. For ENCORE this measurement
gives 232 server core-seconds per search on NQ, against 225 in the
earlier run above. The two PILLAR Bin rows measure scaled-down
buckets of its 𝑡=250configuration at 192 dimensions; a full bucket
holds 600,000 such rows.

Yunki Kim, Sunpill Kim, Hyunjung Son, and Jae Hong Seo
Table S18: InsPIRe per bucket query on each PIR database: the fullest bucket, ten queries after one warmup. Queries: bucket
queries per search (PACMANN asks its 144 buckets in each of 20 rounds). Server, client and setup in core-seconds, peak memory
in GiB and message sizes in KiB, all per bucket.
Corpus PIR database Queries Records×bytes Server Client Setup Memory Up Down
NQ PACMANN graph records 2,880 56,022×896 0.195 0.116 42.7 1.9 352 12
PILLAR tree level 0 24 183,750×136 0.184 0.124 39.2 2.1 320 12
PILLAR tree level 1 264 46,916×136 0.168 0.113 24.4 1.2 304 12
PILLAR tree level 2 9,600 8,618×136 0.165 0.112 23.8 1.2 304 12
PILLAR tree leaves 9,600 47,250×10 0.166 0.112 24.0 1.2 304 12
PILLAR embedding blocks 384 2,765×6,144 0.149 0.125 39.1 2.1 320 24
ENCORE clusters 192 88×239,612 1.103 0.137 918.2 25.6 304 756
Documents,𝑅=3248 164,995×2,048 0.428 0.130 269.6 8.7 416 12
Documents,𝐾=1015 502,243×2,048 0.676 0.139 343.2 9.6 544 12
MS MARCO PACMANN graph records 2,880 183,828×896 0.184 0.120 75.2 3.7 416 12
PILLAR tree level 0 24 308,052×136 0.185 0.112 39.4 2.0 352 12
PILLAR tree level 1 816 33,167×136 0.165 0.112 23.9 1.2 304 12
PILLAR tree level 2 9,600 16,441×136 0.165 0.112 23.5 1.2 304 12
PILLAR tree leaves 9,600 94,073×10 0.169 0.113 23.9 1.2 304 12
PILLAR embedding blocks 384 8,828×6,144 0.190 0.114 70.4 3.4 352 24
ENCORE clusters 96 147×790,076 3.827 0.197 2969.9 80.3 304 2472
Documents,𝑅=3248 542,549×2,048 1.142 0.129 622.0 17.6 544 12
Documents,𝐾=1015 1,654,074×2,048 1.719 0.145 897.9 21.4 800 12
MIRACL PACMANN graph records 2,880 682,610×896 0.353 0.121 154.2 6.0 544 12
PILLAR tree level 0 24 1,127,762×136 0.214 0.124 74.1 3.7 416 12
PILLAR tree level 1 3,024 63,085×136 0.166 0.112 23.9 1.2 320 12
PILLAR tree level 2 9,600 89,076×136 0.166 0.112 24.0 1.2 320 12
PILLAR tree leaves 9,600 461,718×10 0.166 0.124 23.8 1.2 304 12
PILLAR embedding blocks 384 32,490×6,144 0.210 0.114 74.7 3.7 416 24
ENCORE clusters 192 286×734,932 3.498 0.191 2785.4 75.0 304 2304
Documents,𝑅=3248 2,015,507×2,048 1.704 0.134 1116.5 21.7 800 12
Documents,𝐾=1015 6,152,754×2,048 5.951 0.148 3683.9 57.7 1312 24
PILLAR Bin, 2,048 of 600,000 rows – 2,048×193,000 0.955 0.133 753.7 20.9 304 612
PILLAR Bin, 4,096 of 600,000 rows – 4,096×193,000 1.032 0.132 759.7 21.7 320 612
Table S19: Warm InsPIRe measurements per representative
NQ bucket, not search latency.Records,B/record: the padded
public shape; times in seconds;Upload/Downloadin KiB, the
upload including a 96 KiB fresh key. First group: the 𝑅=32
setting and the 𝐾=10document round, four server and four
client cores; second group: the full-budget control and the
ColBERTv2 stages, 60 server cores.
Stage Records B/recordServer
preprocessingServer
evaluation WallUpload/
Download
ENCORE SAQ2,𝑅=32, four server cores
Clusters𝑝=64147 239,612 264.88 1.078 1.238 304/756
Clusters𝑝=12888 239,612 267.15 1.088 1.251 304/756
Candidate
documents𝑅=32164,995 2,048 73.49 0.421 0.553 416/12
Final
documents𝐾=10502,243 2,048 85.82 0.575 0.720 544/12
SAQ1,𝑝=𝑅=256, 60 server cores
Cluster 47 137,484 61.63 0.687 0.831 304/432
Text 21,277 2,048 18.63 0.132 0.273 352/12
SAQ2,𝑝=𝑅=256, 60 server cores
Cluster 47 239,612 104.78 1.083 1.237 304/756
ColBERTv2 1-bit, 60 server cores
Cluster 842 65,536 32.56 0.370 0.519 304/216
Tokens 746 6,004 15.31 0.147 0.287 304/24
Text 502,243 2,048 46.11 0.569 0.714 544/12
ColBERTv2 2-bit, 60 server cores
Cluster 695 65,536 29.31 0.358 0.507 304/216
Tokens 746 10,804 19.20 0.137 0.280 304/36C.8 More AToMiC Examples
Fig. S2 shows three AToMiC queries beyond the two of Fig. 1, in
the same format and after the same reranker.
C.9 What Each Figure Is, Placement Simulation
and Reproducibility Scope
Quality figures are ranked outputs on the stated queries and times
are arithmetic means under the stated core allocations. Commu-
nication is computed from measured serialized lengths and fixed
padded counts, including dummies and keys but excluding trans-
port framing. The baselines’ document-retrieval composition, their
epoch amortization, our sequential sums and the RAGtime-PIANO
epoch projection are arithmetic over measured parts rather than
integrated runs, and no end-to-end search latency is measured for
any system in this paper. Maximum matching placed every request
in all 5,600 audited query-stage cases. Neither that audit nor the
simulation below bounds the 𝛿of Definition 3.2, which quantifies
over an index sequence an adversary picks, and a failed placement
drops the unplaceable indices while every fixed-shape bucket is
still queried, costing correctness rather than privacy. Finally, the
evaluation measures retrieval rather than the answer quality of a
RAG deployment that would consume the returned documents.
A separate random-placement simulation reports 3,595, 64 and
zero failed batches in one million trials each at 𝐵=10,32,128, re-
spectively, using⌈1.5𝐵⌉buckets, three hash choices and maximum
matching. Unplaced indices are dropped; every public bucket is still
accessed. The observed frequencies are3 .595×10−3,6.4×10−5and
zero. This is a Monte Carlo statement about random placement, not

ENCORE: Private Retrieval Beyond Vector Similarity
Table S20: As Table S18, for the other four text corpora.
Corpus PIR database Queries Records×bytes Server Client Setup Memory Up Down
HotpotQA PACMANN graph records 2,880 109,231×896 0.155 0.115 72.2 3.6 352 12
PILLAR tree level 0 24 482,883×136 0.156 0.114 72.0 3.3 352 12
PILLAR tree level 1 480 68,240×136 0.168 0.114 24.2 1.2 320 12
PILLAR tree level 2 9,600 12,731×136 0.168 0.114 24.4 1.2 304 12
PILLAR tree leaves 9,600 49,157×10 0.166 0.115 24.0 1.2 304 12
PILLAR embedding blocks 384 5,316×6,144 0.194 0.115 39.3 2.1 352 24
ENCORE clusters 192 88×467,752 2.207 0.192 1797.7 48.3 304 1464
Documents,𝑅=3248 321,557×2,048 0.628 0.128 307.1 9.4 544 12
Documents,𝐾=1015 979,859×2,048 1.276 0.130 643.1 17.4 544 12
FEVER PACMANN graph records 2,880 112,967×896 0.168 0.119 72.7 3.6 352 12
PILLAR tree level 0 24 614,340×136 0.190 0.124 71.8 3.6 352 12
PILLAR tree level 1 504 87,981×136 0.169 0.117 24.3 1.2 320 12
PILLAR tree level 2 9,600 18,520×136 0.165 0.114 23.9 1.2 304 12
PILLAR tree leaves 9,600 85,583×10 0.170 0.116 23.9 1.2 304 12
PILLAR embedding blocks 384 5,503×6,144 0.195 0.116 39.9 2.1 352 24
ENCORE clusters 192 88×484,100 2.188 0.172 1851.1 50.1 304 1524
Documents,𝑅=3248 332,704×2,048 0.594 0.131 309.5 9.5 544 12
Documents,𝐾=1015 1,013,899×2,048 0.955 0.135 401.5 11.5 800 12
Climate-FEVER PACMANN graph records 2,880 112,968×896 0.155 0.114 71.3 3.3 352 12
PILLAR tree level 0 24 614,340×136 0.154 0.112 72.7 3.7 352 12
PILLAR tree level 1 504 88,082×136 0.169 0.114 24.4 1.3 320 12
PILLAR tree level 2 9,600 18,533×136 0.169 0.112 24.3 1.3 304 12
PILLAR tree leaves 9,600 85,581×10 0.171 0.119 24.2 1.3 304 12
PILLAR embedding blocks 384 5,503×6,144 0.191 0.114 39.0 1.9 352 24
ENCORE clusters 96 147×484,100 2.189 0.171 1867.9 50.1 304 1524
Documents,𝑅=3248 332,704×2,048 0.575 0.124 306.6 9.5 544 12
Documents,𝐾=1015 1,013,903×2,048 0.907 0.138 389.6 11.4 800 12
DBpedia PACMANN graph records 2,880 96,704×896 0.165 0.113 70.3 3.4 352 12
PILLAR tree level 0 24 495,285×136 0.152 0.112 71.5 3.6 352 12
PILLAR tree level 1 432 72,734×136 0.180 0.118 24.2 1.2 320 12
PILLAR tree level 2 9,600 12,196×136 0.162 0.112 24.9 1.2 304 12
PILLAR tree leaves 9,600 47,675×10 0.167 0.113 24.0 1.2 304 12
PILLAR embedding blocks 384 4,729×6,144 0.182 0.116 68.6 3.1 320 24
ENCORE clusters 192 88×400,732 1.815 0.163 1552.6 41.6 304 1260
Documents,𝑅=3248 284,939×2,048 0.613 0.133 305.4 9.8 544 12
Documents,𝐾=1015 867,909×2,048 1.131 0.130 635.3 17.6 544 12
Table S21: Cost per search on the PIR of ENCORE, seven text corpora, adaptations without CE: MiB and server core-s, multiples
of ENCORE in parentheses.
PACMANN [67] PILLAR [42] Ours SAQ2
Corpus MiB core-s MiB core-s MiB core-s
NQ 1,031.89 (4.7) 571.9 (2.5) 6,151.39 (28.1) 3,291.5 (14.2) 218.81 232.4
HotpotQA 1,031.89 (2.9) 465.4 (1.0) 6,238.30 (17.4) 3,389.8 (7.5) 357.56 453.8
MS MARCO 1,215.64 (4.2) 556.6 (1.3) 6,338.24 (22.1) 3,442.6 (8.2) 286.31 422.2
FEVER 1,035.64 (2.8) 498.6 (1.1) 6,249.83 (16.9) 3,395.1 (7.6) 368.81 448.5
Climate-FEVER 1,035.64 (5.2) 459.7 (1.9) 6,249.83 (31.7) 3,435.9 (14.5) 197.44 237.7
DBpedia 1,031.89 (3.2) 492.2 (1.3) 6,210.74 (19.5) 3,335.5 (8.8) 319.31 377.9
MIRACL 1,583.32 (3.0) 1,105.1 (1.5) 7,250.04 (13.8) 3,861.0 (5.1) 527.06 753.5
a guarantee for every batch under a fixed public hash layout. The
data include the log and its hash.
The machine-readable evidence accompanying this evaluation
records query identifiers, per-query contrasts, source hashes, con-
figuration metadata and component summaries used to regenerate
its tables and figure. Estimator-only metrics are stored per query.
Baseline + CE controls use each baseline’s actual ranked outputs
and the same 400 query identifiers. The PACMANN PCA-192 rerun
additionally records the unmodified public configuration and its
observed record-recovery counter.
D Image Credits
The images in Fig. 1 and Fig. S2 are Wikimedia files distributed with
AToMiC [ 62], used under their own licenses and not covered bythe license of this paper. Images not listed below are in the public
domain. Robotics, PILLAR: ESA, “Justin and Paolo ESA383363”, CC
BY-SA 3.0 IGO; Ganges, ENCORE: Nataraja, “River Ganges and
tributaries”, CC BY-SA 3.0; Feminism, ENCORE: Dianakc, “Woman-
power-logo”, CC BY-SA 4.0; Feminism, PACMANN: BrendelSigna-
ture, “Homeownership by household type”, CC BY-SA 3.0; Femi-
nism, Tiptoe: Braginjohn, population pyramid of Nauru, 2011, CC
BY-SA 4.0; Organism, PILLAR: Sarahalyceh, “Homoplasmy”, CC
BY-SA 4.0; Organism, PACMANN: Losos et al., “Biodiversity infor-
matics”, CC BY 2.5; State (polity), ENCORE: Federalunion, “The
pathway of regional integration or separation”, CC BY-SA 3.0.

Yunki Kim, Sunpill Kim, Hyunjung Son, and Jae Hong Seo
Query:Feminism. Demographics. According to 2014 Ipsos poll covering 15 developed countries, 53 percent of respondents identified as feminists, and 87 percent agreed that “women should be treated
equally to men in all areas based on their competency, not their gender”. However, only 55 percent of women agreed that they have “full equality with men and the freedom to reach their full dreams and
aspirations”. . . .
ENCORErelevant, grade 1PILLARnot judgedPACMANNnot judgedTiptoenot judged
Query:Organism. Definitions. An organism may be defined as an assembly of molecules functioning as a more or less stable whole that exhibits the properties of life. Dictionary definitions can be
broad, using phrases such as “any living structure, such as a plant, animal, fungus or bacterium, capable of growth and reproduction”. Many definitions exclude viruses and possible man-made
non-organic life forms, as viruses are dependent on the biochemical machinery of a host cell for reproduction. . . .
ENCORErelevant, grade 1PILLARnot judgedPACMANNnot relevantTiptoenot judged
Query:State (polity). Definition. There is no academic consensus on the definition of the state. The term “state” refers to a set of different, but interrelated and often overlapping, theories about a certain
range of political phenomena. According to Walter Scheidel, mainstream definitions of the state have the following in common: “centralized institutions that impose rules, and back them up by force, over
a territorially circumscribed population; a distinction between the rulers and the ruled; . . .
ENCORErelevant, grade 1PILLARnot relevantPACMANNnot judgedTiptoenot judged
Figure S2: Three more AToMiC queries in the format of Fig. 1, on which the top image of ENCORE is judged relevant and none
of the others’ is, in all three builds of every system. With the Robotics query of Fig. 1, they are four of the five queries where
this holds in all builds; in the fifth, unjudged baseline images show the queried subject. Image credits: Appendix D.