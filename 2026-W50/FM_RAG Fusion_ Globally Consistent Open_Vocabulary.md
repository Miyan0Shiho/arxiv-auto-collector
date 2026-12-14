# FM-RAG Fusion: Globally Consistent Open-Vocabulary Hierarchical Spatial Memory for Online Robots

**Authors**: Zhenhao Chen, Shuo Yang, Dawei Li, Hao Xu

**Published**: 2026-12-07 15:30:18

**PDF URL**: [https://arxiv.org/pdf/2612.11304v1](https://arxiv.org/pdf/2612.11304v1)

## Abstract
Open-vocabulary perception lets robots name objects beyond fixed taxonomies, yet maintaining a persistent spatial memory online remains difficult: changing viewpoints rename the same object, detector masks omit structural boundaries, and loop closures shift mapped rooms. In this paper, we present FM-RAG Fusion, an online RGB-D system that builds a globally consistent open-vocabulary hierarchical spatial memory. Our key idea is to decouple semantic certainty from geometric reliability: multi-view masked-RGB OpenCLIP verification and incremental semantic clusters gate canonical instance integration, while pose-anchored depth submaps isolate unresolved observations and supply unsegmented surfaces for loop registration and floor-room partitioning. Pose updates refresh the floor-room-entity hierarchy and synchronize room functions and visual attributes for language queries. On drifted HM3DSem sequences, FM-RAG Fusion reduces mean trajectory ATE from 0.659 m to 0.134 m, raises Top-1 object accuracy from 30.00% without backend optimization to 45.45% (versus 8.03% for HOV-SG), and lifts room-region recall from 67.17% to 81.83% over instance-only partitioning. On a 100-question localization benchmark, hierarchical and visual evidence raise complete supported answers from 30.00% to 40.00%, while asynchronous single-pass mapping cuts the frame cycle from 1178.81 ms in FM-Fusion to 272.44 ms. Code and protocols will be released as open source.

## Full Text


<!-- PDF content starts -->

1
FM-RAG Fusion: Globally Consistent Open-V ocabulary Hierarchical
Spatial Memory for Online Robots
Zhenhao Chen1, Shuo Yang2, Dawei Li1,†, and Hao Xu3,†
1 · Online Perception & Optimization
Streamed RGB-D
RGB frame Depth + pose
OpenCLIP Instance Fusion
OpenCLIP
Multi-view prototype gate
Global Pose Optimization
Submap ICP + iSAM22 · Hierarchical Spatial Memory
Room R6
bedroom
Floor 2 (F2)
Floor 1 (F1)
Floor Room Entity3 · Referential Query & Grounded Target
QUERY “Where is the dresser?”
Planner + RRF (FAISS · OpenCLIP · Qwen3-VL)
ANSWERFloor 2 (F2) → bedroom (R6)
→ dresser (E2132)
Queried Target  ·  dresser (Entity E2132)
Masked RGB view
3-D instance cloud
Grounded in Floor 2 (F2)  ·  bedroom (R6)
Fig. 1.Overview of FM-RAG Fusion.Streamed RGB-D observations undergo multi-view OpenCLIP instance fusion and submap-anchored pose optimization
to build a globally consistent hierarchical spatial memory for referential language queries. Separated floor cutaways show recorded room membership and
representative entities; magenta links the queried dresser to its room, floor, and magnified target view.
Abstract—Open-vocabulary perception lets robots name ob-
jects beyond fixed taxonomies, yet maintaining a persistent spatial
memory online remains difficult: changing viewpoints rename
the same object, detector masks omit structural boundaries, and
loop closures shift mapped rooms. In this letter, we present FM-
RAG Fusion, an online RGB-D system that builds a globally
consistent open-vocabulary hierarchical spatial memory. Our key
idea is to decouple semantic certainty from geometric reliability:
multi-view masked-RGB OpenCLIP verification and incremental
semantic clusters gate canonical instance integration, while pose-
anchored depth submaps isolate unresolved observations and
supply unsegmented surfaces for loop registration and floor-
room partitioning. Pose updates refresh the floor-room-entity
hierarchy and synchronize room functions and visual attributes
for language queries. On drifted HM3DSem sequences, FM-RAG
Fusion reduces mean trajectory ATE from 0.659 m to 0.134 m,
raises Top-1 object accuracy from 30.00% without backend
optimization to 45.45% (versus 8.03% for HOV-SG), and lifts
room-region recall from 67.17% to 81.83% over instance-only
partitioning. On a 100-question localization benchmark, hierar-
chical and visual evidence raise complete supported answers from
30.00% to 40.00%, while asynchronous single-pass mapping cuts
the frame cycle from 1178.81 ms in FM-Fusion to 272.44 ms.
Code and protocols will be released as open source.
Index Terms—Semantic scene understanding, mapping, RGB-
D perception, object detection, segmentation and categorization.
I. INTRODUCTION
†Corresponding authors: Dawei Li and Hao Xu.
1Zhenhao Chen and Dawei Li are with Beihang University. Emails:
zy2403503@buaa.edu.cn,david@buaa.edu.cn.
2Shuo Yang is with Mondo Robotics. Email:
shuo.yang@mondorobotics.com.
3Hao Xu is with Nanjing University. Email:xuhao3e8@nju.edu.cn.OPEN-VOCABULARY perception enables robots to rec-
ognize objects beyond a task-specific detector taxonomy,
yet persistent spatial memory requires more than accumulating
detections. Different viewpoints often produce different names
for the same object, whereas overlapping masks may belong
to distinct objects. Odometry drift alters room membership,
and unsegmented structural surfaces leave boundary gaps in
instance-only maps. An online spatial memory must reconcile
these observations while preserving grounded evidence for
language queries (Fig. 1).
Three limitations motivate our approach. First, a closed-set
label-likelihood matrix, as in FM-Fusion [1], restricts proba-
bilistic fusion to a predefined vocabulary and cannot reconcile
novel open-set synonyms. Second, instance-only maps miss
walls and room dividers omitted by object detectors. Third,
flat retrieval treats finding an entity, finding a functional room,
and finding an entity inside a constrained room as identical
searches, whereas they require distinct traversals of a loop-
consistent hierarchy.
FM-RAG Fusion couples multi-view visual verification,
submap-anchored depth geometry, and a revision-consistent
hierarchical memory (Fig. 2). Multi-view OpenCLIP features
verify geometric associations before canonical TSDF integra-
tion, while unresolved observations remain isolated in staging
tracks. Pose-anchored depth submaps complement detected
instances and deform rigidly with pose-graph optimization.
Each hierarchy refresh recomputes room boundaries from
corrected geometry while transferring stable room identities by
overlap, keeping room functions, visual attributes, and entity
membership synchronized for referenced answers.
The contributions of this letter are:
arXiv:2612.11304v1  [cs.RO]  7 Dec 2026

2
1) A multi-view open-vocabulary fusion and merge method
replacing fixed label-likelihood matrices with masked-
RGB OpenCLIP verification, incremental semantic clus-
ters, and effective support, achieving 45.45% Top-1
object accuracy under drift versus 8.03% for HOV-SG.
2) An optimization-consistent floor-room hierarchy com-
bining pose-anchored depth submaps with semantic
structural barriers, reducing mean drifted ATE from
0.659 m to 0.134 m and raising room-region pre-
cision/recall from 72.81%/67.17% (instance-only) to
78.79%/81.83%.
3) A revision-consistent hierarchical multimodal memory
linking fused entities, functional room descriptions, and
visual evidence to planner-guided traversals, reaching
59.41% Sem@1 room classification and raising com-
plete supported QA answers from 30.00% to 40.00%.
4) An online asynchronous system combining Edge-
SAM mask partitioning, single-pass spatial-hash TSDF
lookup, ROI-cropped integration, and submap-block
merging, cutting active-map query time from 447.45 ms
to 146.78 ms and per-frame cycle time from 1178.81 ms
in FM-Fusion to 272.44 ms (3.67 Hz).
II. RELATEDWORK
A. Open-Vocabulary Instance Mapping
RAM, Grounding DINO, and promptable segmentation sup-
ply image tags, boxes, and masks [2]–[6]. ConceptFusion and
ConceptGraphs associate open-set features or object nodes
across views [7], [8], whereas FM-Fusion maintains per-
instance TSDF volumes with a fixed Bayesian label matrix [1].
We retain volumetric instances but replace closed-set matrix
updates with OpenCLIP-based [9], [10] verification of both
incoming observations and instance merges.
Recognizing a tag in one frame differs from committing to a
persistent 3-D identity [1], [8]. Our linguistic-role filter retains
physical object and structure names rather than projecting
detections onto evaluation classes, allowing visual evidence to
maintain one object across varying grounded names. Because
false geometric merges irreversibly corrupt accumulated TSDF
surfaces, we enforce visual compatibility before canonical
integration as well as before final owner merging.
B. Scene Graphs and Long-Term Spatial Memory
Hydra constructs and optimizes real-time hierarchical 3-D
scene graphs [11]; HOV-SG attaches floor-, room-, and object-
level open-vocabulary embeddings [12], Clio forms task-
driven open-set graphs online [13], and Open3DSG predicts
open-vocabulary relations from point clouds [14]. S-Graphs+
couples structural room planes with factor-graph SLAM [15].
Khronos tracks spatio-temporal geometric changes [16], while
DAAAM schedules batched localized captioning for a 4-D
scene graph [17]. In contrast, we target an online detector-
driven volumetric map whose floor-room topology, room func-
tions, and visual attributes remain synchronized with pose-
corrected geometry.
Unsegmented depth and semantic instances play comple-
mentary roles in indoor hierarchy construction. Raw depthcaptures walls and dividers omitted by open-set detectors,
whereas structural masks help bridge doorway/window gaps
and member objects characterize room function. By anchoring
both representations to the pose graph, we recompute room
partitions from corrected geometry while transferring room
IDs by overlap rather than freezing outdated boundaries.
C. Loop Closure and Retrieval-Augmented Reasoning
We combine Grounding DINO appearance descriptors and
spatial-relation embeddings for loop proposals, depth-submap
registration for geometric verification, and iSAM2 [18] for in-
cremental pose optimization. While RAG [19] grounds gener-
ation in external text, embodied spatial queries further require
topological constraints. ReMEmbR, BBQ, and GraphEQA ex-
plore spatio-temporal memory retrieval, scene-graph ground-
ing, and embodied QA [20]–[22]; we evaluate ReMEmbR and
BBQ under controlled shared-memory adaptations in Sec. VII.
III. SYSTEMOVERVIEW
Given streamed RGB imagesI t, depth mapsD t, and odom-
etry poses ¯Tt, FM-RAG Fusion maintains optimized keyframe
poses, volumetric instances, a floor-room hierarchy, and tem-
poral events at a committed map revision. Bounded asyn-
chronous queues drop superseded frames rather than blocking
sensor intake. Qwen3-VL [23] enriches rooms and selected
entity crops asynchronously at low rate during mapping, and
downstream QA queries the committed memory. Instance
TSDF blocks and depth submaps share pose-graph anchors,
while modality-specific FAISS [24] indexes stay separated by
encoder.
Image keyframes record global appearance, object relations,
and anchored instance references, whereas depth submaps ac-
cumulate unsegmented surfaces under independent motion and
extent triggers. Unsegmented walls thus constrain both loop
registration and room segmentation. Pose-graph updates trig-
ger hierarchy recomputation and invalidate stale membership-
dependent descriptions so downstream stages always read a
consistent revision.
IV. OPEN-VOCABULARYINSTANCEMAPPING
A. Multi-View Open-Vocabulary Instance Fusion
RAM [2] supplies raw image tags to Grounding DINO
[3], and EdgeSAM [5] segments the grounded boxes [6]. A
linguistic-role filter removes scene-level and attribute words
while preserving open-set physical names without remapping
them to benchmark classes; confirmed labels are cached briefly
as short-lived prompts.
OpenCLIP [9], [10] encodes each masked RGB crop against
a neutral background in asynchronous GPU microbatches.
For observationo, its unit visual embedding and view-cluster
prototype are
vo= normF img(crop(I t⊙m o)),
µk= normX
o∈kaovo(1)
wherea ocombines crop quality and association reliability.
Each owner maintains a bounded bank of direction-compatible

3
1 · Asynchronous Open-Vocabulary Fusion 2 · Submap-Anchored Global Optimization 3 · Hierarchical Spatial Memory & Grounded QA
RGB + Detection (It) Depth & Pose (Dt, T̄t)
RAM – Grounding DINO – EdgeSAM
Bounded async queues  •  Area-priority masks m ̃k
Multi-view masked cropsOpenCLIP
Image & text prototypes
Spatial-Hash & Gate
Single-pass hash H(up)
Effective support Neff,cIncremental Clusters
Supported (μk)Conflict / noise
Canonical Owner
ROI Submap TSDF (TSC)Provisional Track
Isolated stagingHybrid Pose-Anchored 3-D Map
Instance Blocks
Submap TSDF Bi
Depth Submaps
Unsegmented walls S
Rigid update:  pW* = ΔTa(S)T̄WSpS   (zero TSDF re-integration)
Keyframes & S ΔTa(S) update
DINO + S-BERT Relations  →  Point-to-Plane ICP  →  iSAM2
Loop LX1 Xt
Keyframe Xi Anchored submap Loop factor L
Floor Room Entity
Domain Ωf, barriers Bf  •  IoU ID transfer
Floor 2 (F2)
Room R6: bedroom
Entity E2132: dresser
Floor 1 (F1)
Async Qwen3-VL: Room functions & visual captions  •  Separate FAISS
QUERY “Where is the dresser?”
Planner + Multi-Channel RRF (FAISS)
Grounded Answer:
Floor 2 (F2) → bedroom (R6) → dresser (E2132)
Target E2132
Stage 1 → 2:  Open names, visual prototypes & TSDF blocks Stage 2 → 3:  Corrected geometry pW* refreshes hierarchy
Fig. 2. System overview: masked-RGB OpenCLIP verification gates canonical instance integration, while instances and depth submaps support loop registration
and iSAM2 optimization. Corrected geometry refreshes the floor-room-entity hierarchy, which Qwen3-VL enriches with room functions and visual attributes
for retrieval. Feature and factor blocks are schematic; the map, hierarchy, and queried target come from the same optimized scene snapshot.
1 · Multi-View 3-D Observations 2 · Masked Crops & OpenCLIP 3 · Prototype & Support Gate 4 · Committed 3-D Instance
Recorded Poses & Camera Frustums
Pass 1 (v1,v2) Revisit (v3) Target
Spatial-Hash Candidate Association
Single-pass lookup A(p) in H(up)
Routes residuals within τs and r* + δrv1 Frame 738
Tags: dresser, vanity
v2 Frame 759
Tags: cabinet, dresser
v3 Frame 831
Tags: cabinet, dresserOpenCLIP Image
Masked crop It ⊙ mo
Async GPU microbatches
v1
v2
v3
Unit visual vector vo
Crop quality & assoc.
weight ao (Eq. 1)
OpenCLIP Text
Role-filtered open tags ℓ
No closed-set class map
“dresser”  →  tℓ
“cabinet”  →  tℓ
“vanity”  →  tℓ
Naming Score (Eq. 2)
zoℓ = α (voTtℓ + 1)/2
+ (1 − α) soℓIncremental View Prototype Bank
μk = norm Σ aovo   (preserves distinct angles)
Supported Owner Bank
μ1 (v1)
μ2 (v2, v3)
Visual sim svis ≥ τv,  margin ≥ δvConflict /
Clutter
Effective Support & Volumetric Gate
Rc = z̄c (1 − e−Neff,c / Nmin)   •   Neff,c = (Σwo)2 / Σwo2
“dresser” Confirmed
“cabinet” Rejected (margin)
Requires z ̄c ≥ τz,  Neff,c ≥ Nmin,  margin ≥ δc
Verified Association / Merge Gate
Accept  →  Update Canonical Submap TSDF
Provisional Staging Track
Isolate contested / noisy crops (host TSDF safe)Reconstructed 3-D Instance
Surface cloud & oriented 3-D box
Fused Label:  dresser
Submap-Anchored ROI TSDF
TSC = T̄WS−1T̄WC  •  Blocks Bi
Persistent Memory
Prototypes μk & visual templates
Fig. 3. Open-vocabulary instance fusion. Three viewpoints of one dresser yield masked-RGB crops encoded by OpenCLIP; view-compatible prototype
matching and effective observation support verify the association before canonical TSDF integration, producing the reconstructed instance cloud, oriented box,
and fused label. Feature strips, clusters, and support bars are schematic.
prototypes and raw-view templates (Fig. 3), preventing distinct
viewing angles from collapsing into a single mean vector.
Crop quality weights grounded confidence, mask area, and
image centrality by0.50/0.25/0.25. Incremental clustering
operates locally within active geometrically eligible owners
rather than globally across the map. Each stored feature
records its encoder, crop preprocessing, and precision so
downstream visual queries apply the identical representation.
For grounded labelℓwith detector scores oℓ, the OpenCLIP
text encoder suppliest ℓ, and per-observation naming scores
zoℓ=α(vT
otℓ+ 1)/2 + (1−α)s oℓ (2)
withα= 0.75. The top-scoring label updates its nearest text
cluster (visual/text cosine thresholdsτ vc, τtc= 0.82,0.88;bank limits8/16). We compute cluster confidence from
weighted agreement and effective support:
¯zc=PwozoPwo, N eff,c=(Pwo)2
Pw2o,
Rc= ¯zc(1−e−N eff,c/Nmin)(3)
wherew o= ¯qo¯romax(s min, soℓ)(smin= 0.25), with¯q o,¯ro
clipped to[0.05,1]. Semantic confirmation requires¯z c≥τz,
Neff,c≥N min, and margin≥δ c(τz= 0.55,N min= 1.25,
δc= 0.05) with hysteresis; the highest-weight observed phrase
in the winning cluster becomes the fused label without any
closed-set likelihood matrix.
Effective supportN eff,c prevents a single high-confidence
frame from dominating confirmation, while synonymous open-

4
set tags consolidate into one text cluster rather than fragment-
ing identity. OpenCLIP thus ranks observed detector labels
rather than hallucinating unconstrained words.
Two visual gates protect TSDF geometry. First, contested
or rescue updates to a canonical owner require geometric
overlap plus OpenCLIP visual similaritys vis≥τ vwith
margin≥δ v(τv= 0.70,δ v= 0.03), whereas unambiguous
primary matches integrate directly and unmatched detections
enter bounded provisional tracks. Second, instance merges
require directional voxel coverage, semantic compatibility,
visual similarity≥τ m(τm= 0.75), and no same-frame co-
detection conflict. Separating provisional geometry prevents
foreground objects resting on or inside larger structures from
corrupting the host TSDF, while allowing geometrically con-
sistent tracking across temporary naming noise.
B. Observation Quality and Submap-Anchored Geometry
We decouple geometric reliability from semantic confirma-
tion. Each observation records valid-depth ratio, point count,
truncation, centrality, and detector score, and anchors its
reference to the originating submap rather than a shifting
global centroid. Inspired by submap-based SDF mapping [25],
accepted masks integrate into submap-local TSDF blocks via
TSC=¯T−1
WS¯TWC (4)
whereSdenotes the depth submap active at capture time
andCthe source camera frame, preserved across delayed
asynchronous verification. Each global instance maintains a
list of submap-anchored TSDF blocks that deform rigidly with
pose-graph updates.
C. Online Asynchronous Pipeline and Volumetric Acceleration
Bounded asynchronous producer-consumer queues decouple
front-end perception, microbatched OpenCLIP [10] verifica-
tion, volumetric mapping, loop optimization, and low-rate
VLM [23] enrichment across concurrent workers, dropping
superseded frames under backpressure rather than stalling
sensor intake. In the front end, replacing SAM ViT-H [4]
with EdgeSAM [5] removes the main segmentation bottle-
neck. Sorting theKframe masks by ascending pixel area
(|m1| ≤ ··· ≤ |m K|) yields mutually exclusive regions before
back-projection,
˜mk=m k\[
j<k˜mj,(5)
preventing broad structural masks from absorbing foreground
objects.
Three volumetric optimizations further accelerate map-
ping over FM-Fusion [1]. First, instead ofO(N targetP)per-
instance TSDF scans overPscan points, each submap block
caches its world volume-unit cells [26] across pose revisions
to maintain an inverted spatial hashH:Z3→2I. A single
O(P)pass evaluates submap-local TSDF residualsr i(p) =
minb∈Bi|ϕi,b(T−1
WSbp)|in cellu p=⌊(p−1
2ℓv1)/L u⌋and
routespto at mostK o= 2owners withinδ r= 0.05of
r⋆= min j∈H(u p)rj(p):
A(p) ={i∈ H(u p)|ri(p)< τ s, ri(p)≤r ⋆+δr}1:Ko.(6)Second, each accepted mask crops its padded bounding-box
ROI[u 0, u1]×[v 0, v1]inO(1)with shifted intrinsics(c x−
u0, cy−v0)rather than scanning and integrating full-frame
depth buffers. Third, when instances merge, the target absorbs
the source’s submap blocksB jand cached surfaces inO(|B j|)
without re-integrating historical depth frames.
D. Adaptive Keyframes and Spatial Relations
Camera motion, elapsed time, and active-instance changes
trigger image keyframes storing anchored references, Ground-
ing DINO global features, and spatial relations. Scale-
normalized distance, vertical offset, and bounding-box overlap
form view-invariant relation phrases encoded by Sentence-
BERT (all-MiniLM-L6-v2) [27] for loop retrieval, kept
separate from OpenCLIP and Qwen embeddings. Depth
submaps close under independent motion, spatial-extent, and
point-budget triggers.
V. SEMANTIC-GEOMETRICLOOPCLOSURE ANDGLOBAL
OPTIMIZATION
A. Reliability-Weighted Candidate Retrieval
We score loop candidates by combining normalized Ground-
ing DINO appearance similaritys dand S-BERT relation
similaritys rasS(q, c) =ω dsd+ωrsr, where query relation
support scalesω r; if a modality is absent, its term contributes
zero without per-candidate renormalization. After excluding
temporal neighbors and clustering nearby keyframes, top can-
didates advance to geometric verification; descriptor similarity
alone never inserts a factor.
B. Frozen Local Maps and Geometric Verification
Processed depth frames accumulate into downsampled
submaps (capped at 12,000 points) independently of instance
masks. Adjacent sealed submaps supply odometry-refinement
factors, while retrieved revisits supply loop candidates. Point-
to-plane ICP [28] estimates relative transforms in raw submap
coordinates (0.25m correspondence radius) and accepts
matches passing support, fitness (≥0.50), residual (≤0.09m),
and initial-deviation (≤1.0m,10◦) gates.
Spatially balanced point-to-plane Jacobians approximate
Fisher information for accepted registrations, yielding
residual-scaled, bounded covariances in the factor frame. Each
submap stores its frozen local cloud, raw pose ¯TWS, and
keyframe anchora(S). After optimization, downstream room
segmentation transforms cached submap points rigidly via
p⋆
W= ∆T a(S)¯TWSpS (7)
maintaining global geometric consistency without storing or
re-fusing raw depth streams, while keeping loop verification
strictly causal.
C. Pose Graph and Anchored Instance Geometry
We optimize keyframe posesX iincrementally with iSAM2
[18]:
min
X∥rp∥2+X
O∥ro∥2
+X
Lρl(∥rl∥2) +X
Sρs(∥rs∥2)(8)

5
where covariance-weighted residuals cover the priorr p,
odometryO, Huber-robust verified loopsL, and adjacent-
submap constraintsS. Instance anchors follow their associated
keyframes without introducing map-derived pseudo-factors
that would reinforce drift.
D. Post-Optimization Committed Instance State
Applying∆T i=X⋆
i¯T−1
ito each instance’s submap-block
anchors updates its composite surface cloud, bounding box,
floor support, and active projection geometry in one step.
Inter-submap drift is thus corrected without historical TSDF
re-integration, and pose updates are never misclassified as
dynamic object motion.
VI. HIERARCHICALCHANGE-AWARESPATIALMEMORY
A. Direct-Only Temporal Evidence and Revisit Consistency
Only observations that are directly detected and associated
update temporal hit windows; projected map priors never count
as fresh detections. Persistent hit/miss windows under loop-
corrected visibility classify instances as kept, appeared, disap-
peared, or reappeared, preserving history across alias merges
and logging confirmed changes into revisioned memory.
B. Floor-Room-Entity Hierarchy
Because floor and carpet masks occasionally leak onto
lower walls, we extract horizontal connected components with
upward-consistent normals and score independent XY support
cells to form elevation hypotheses, ordered from bottom to top
(F1–FN) across multi-story scenes.
Within each floor bandf, pose-corrected submap BEV
supportA fand eligible instance supportAinst
fdefine the room
domainΩ fand joint barrier mapB f:
Ωf= Morph(A f∪Ainst
f)(9)
Bf= Morph 
Joint(Vlow
f, Vhigh
f)∪Sstruct
f
(10)
whereVlow
f andVhigh
fdenote lower and upper vertical-
occupancy slices andSstruct
f denotes narrow wall, door, and
window footprints. Joint slice extraction preserves partial walls
while suppressing interior furniture except where protected by
structural evidence.
Distance-transform maxima onΩ f\ Bfseed marker-
controlled watershed, followed by bounded separator recovery
so shared walls are not absorbed into a single room (Fig. 4).
Each refresh replaces the partition from latest geometry while
transferring prior room IDs by maximum IoU overlap.
We assign entities to floors before rooms using polygon con-
tainment, falling back to footprint coverage (>60%support
with a 20-point best-second margin) and centroid proximity.
Periodic, floor-exit, post-loop, and shutdown triggers refresh
the hierarchy. Qwen3-VL [23] infers each room’s open-ended
category and functional description from member labels and
visual attributes, storing concurrent functions separately from
ranked category alternatives and invalidating stale descriptions
via revision hashes.
Functional descriptions let queries such as “a place to
rest” match a suitable room without requiring exact categoryTABLE I
SEMANTIC AND INSTANCE MAPPING ON3RSCAN(%)
Method mAcc↑mIoU↑P↑R↑PQ↑
ConceptFusion†6.22 3.72 – – –
ConceptGraphs†6.11 4.02 7.182.08 2.06
FM-Fusion 4.60 3.29 6.80 3.55 2.79
FM-RAG Fusion (Ours) 7.54 5.16 6.86 4.69 3.45
wording, while compositional queries traverse room-to-entity
or entity-to-room links and explicitly report unmet constraints
when only a broader match exists.
C. Authoritative Scene Graph and RAG Synchronization
A transactional store maintains floor-room-entity topol-
ogy, fused names, aliases, 3-D bounds, relations, temporal
states, room functions, visual descriptions, and OpenCLIP
templates, keyed by stable UIDs and monotonic revisions.
High-quality masked crops receive asynchronous Qwen3-VL
visual captions, and content/model hashes trigger incremental
re-indexing.
Separate FAISS [24] indexes storeall-MiniLM[27]
loop relations, OpenCLIP visual/phrase features, and Qwen3-
VL [23] text embeddings so incompatible vector spaces are
never mixed directly. A query planner selects among four
graph traversals (entity, room, room-then-entity, and entity-
then-parent-room) and fuses channel ranks via reciprocal rank
fusionS(o) =P
m:o∈L mwm/(kRRF+ rank m(o)), returning
grounded UIDs, metric coordinates, and explicit qualification
whenever room constraints remain uncertain.
VII. EXPERIMENTALEVALUATION
A. Datasets and Protocol
We first evaluate semantic and instance mapping on 46 held-
out 3RScan scenes [29] (2,799 RGB-D frames) using shared
frozen detections and reference poses; baselines marked with
†use 64-D label-feature adaptations on the same masks.
We evaluate hierarchical mapping and open-vocabulary ob-
ject semantics on eight HM3DSem walks [12], [30] containing
15 annotated floors and 125 regions. All online methods
receive every tenth source frame under asynchronous play-
back. Floor and region geometry are evaluated across all
eight scenes, whereas room classification reports seven formal
scenes (101 regions) separately from the 24-region develop-
ment scene. Ground-truth room types never enter mapping or
classification prompts.
Downstream localization QA is evaluated on 100 questions
across 14 HM3D scenes [31] covering entities, functional
rooms, and floor-room constraints over shared frozen memo-
ries. Finally, we benchmark per-module runtime on a complete
1,124-frame HM3D RGB-D sequence on a single NVIDIA
RTX 5080 GPU. Best and second-best results in Tables I–VII
are shown inboldand underlined text, respectively.
B. Instance and Hierarchical Mapping
Table I reports 3RScan NYU40 semantic (mAcc, mIoU
excluding label 0) and 3-D instance metrics (IoU≥0.5) within

6
1 · Multi-Story Floor Segmentation
Pose-Corrected 3-D Geometry
Depth Submaps
Corrected walls S
Instance Clouds
Floor & carpet surfaces
Upward Surfaces
Normal nz & XY cellsValid Horizontal Floor Surfaces
Floor 2 (F2)
Floor 1 (F1)
Height Grouping
Ordered stories F1–FNStory-Separated Point Clouds
Floor 2 (F2)
Floor 1 (F1)
Select floor band f  →  Project surfaces & instances to 2-D BEV
2 · Single-Floor BEV Room Segmentation
1Room Domain 2Vertical Slices 3Joint Barrier 4EDT & Markers 5Watershed 6Final Rooms
Observed Domain Ωf
Morph(Af ∪ Afinst) (Eq. 9)
Lower Vflow Upper Vfhigh
Vertical Candidates
Height slices + furniture filter
Joint Barrier Bf
Joint slices ∪ Sfstruct (Eq. 10)
EDT (Ωf \ Bf) Seed Markers
Distance & Seeds
Local maxima on free space
Watershed Regions
Marker-controlled basin growth
Final Aligned Rooms
Bounded fill + max-IoU ID
Polygon containment & footprint support assign member entities to rooms
3 · Room Semantics & Revision-Consistent Memory
Room Member Instances & Visual Evidence
armchair couch fireplace table lamp
Fused open-set member labels + cached crop visual descriptionsAsync
low-rateAsync Qwen3-VL
Open-ended category & function
inference from member evidence
(no ground-truth room priors)Enrich
& indexCategory: living space Ranked alternatives
Concurrent Functions:  resting, social gathering, reading
Persist under Floor → Room → Entity  •  Synced via revision hash
Fig. 4. Floor-room construction. Optimized submap and floor-surface evidence establish story elevations, after which one floor’s observed domain, vertical
slices, joint barriers, distance-transform markers, watershed regions, and IoU identity transfer produce the room hierarchy enriched by Qwen3-VL. Story
heights are separated for display; the classification branch is schematic.
(a) Global 3-D Reconstructions (b) Magnified Target (Dresser)
HOV-SG HOV-SG ConceptGraphs ConceptGraphs Ours (Before) Ours (Before) Ours (After) Ours (After)
XY
XZ
YZ
Global colors: 3-D object instances   •   Dashed boxes:  magnified target region in (b) at a common metric scale Baseline colors: instances  •  Ours:  contributing submaps (aligned after opt.)
Fig. 5. Qualitative reconstructions on a drifted HM3DSem sequence comparing baselines and FM-RAG Fusion before and after global pose optimization
across orthogonal projections at a common metric scale.
TABLE II
FLOOR AND REGION SEGMENTATION ONHM3DSEM(%)
Method Floor Acc.↑Region P↑Region R↑
HOV-SG100.00 85.17 83.56
Ours (instance-only) 87.50 72.81 67.17
FM-RAG Fusion (Ours) 87.50 78.79 81.83
0.10 m point correspondence without post-hoc alignment.
Semantic-only ConceptFusion omits object instances; FM-
RAG Fusion outperforms FM-Fusion [1] across all semantic
and instance metrics and achieves the highest overall mAcc
(7.54%), mIoU (5.16%), recall (4.69%), and PQ (3.45%).Table II evaluates floor accuracy (0.5 m height tolerance;
count mismatches score zero) and Hydra-style best-overlap
region precision and recall [11], [12]. Adding pose-anchored
unsegmented depth submaps to semantic barriers improves
region precision from 72.81% to 78.79% and recall from
67.17% to 81.83% over our instance-only variant on the same
maps. Offline HOV-SG remains higher because missing one
floor in a two-story walk merges vertical regions in our online
run.

7
TABLE III
ROOM SEMANTICS ON ANNOTATED REGIONS(%)
Method Exact↑Sem@1↑Sem@5↑
HOV-SG views50.5050.50 70.30
Ours (labels only) 46.53 53.47 69.31
Ours (labels + visual) 46.53 54.46 69.31
FM-RAG Fusion (Ours) 46.53 59.41 75.25
C. Room and Object Semantics
Following HOV-SG [12], all room classifiers in Table III re-
ceive identical ground-truth region boundaries without ground-
truth object or room labels. Using Qwen3-VL-4B [23] for gen-
eration and Qwen3-VL-Embedding-2B to rank 15 evaluation
room types, combining member labels, visual descriptions,
and open-ended functional text raises Sem@1 to 59.41% and
Sem@5 to 75.25%, while view-embedding HOV-SG retains
higher exact accuracy.
TABLE IV
OBJECT-LEVEL SEMANTICS ONHM3DSEM(%)
Method Top-1↑Top-5↑Top-25↑AUC↑
HOV-SG (Ref.) 10.02 30.29 62.33 95.51
HOV-SG (D) 8.03 26.46 55.66 93.51
ConceptGraphs (Ref.) 7.91 29.20 59.15 94.22
ConceptGraphs (D) 3.79 20.45 46.97 89.23
FM-RAG Fusion (D, w/o Backend) 30.00 44.00 58.00 90.47
FM-RAG Fusion (D) 45.45 54.55 65.91 91.90
Ref. uses dataset poses; D uses shared drifted inputs. w/o Backend disables
all pose-graph optimization (using raw drifted odometry).
Table IV compares 1,624-category object retrieval over
Hungarian-matched instances (2 cm directional overlap>0.5)
under reference dataset poses (Ref.) and shared cumulative
odometry drift (D; Sec. VII-D). Using consistent fp16 Open-
CLIP [10] visual and text prototypes, FM-RAG Fusion reaches
30.00% Top-1 accuracy under drift without backend optimiza-
tion, and enabling global submap optimization raises Top-
1/Top-5/Top-25 to 45.45%/54.55%/65.91% (91.90% AUC),
outperforming HOV-SG (8.03%) and ConceptGraphs (3.79%).
D. Backend Optimization
TABLE V
BACKEND TRAJECTORY OPTIMIZATION ON DRIFTEDHM3DSEM
ATE RMSEzRPE
Configuration (m)↓(m)↓(cm)↓
ORB-SLAM3 (RGB-D)†[32] 7.103 – 3.25
Drifted Odometry (Input) 0.659 0.345 1.26
Open3D Multiway [33] 0.315 0.1561.15
SALAD [34] + Submap iSAM20.1100.084 1.38
FM-RAG Fusion (w/o Loop) 0.471 0.163 1.21
FM-RAG Fusion (Full) 0.134 0.080 1.35
ATE/RPE (RMSE) andz-axis RMSE averaged over full sequences.†Pure
RGB-D SLAM without odometry prior.
While Table IV verifies backend optimization for instance
semantic retrieval, Table V directly evaluates trajectory er-
rors across two full HM3DSem sequences under synthetic
odometry drift (2% scale error, 0.005 m/m and0.1◦/m biases,
and 0.005 m/√mand0.2◦/√mrandom walks). Pure RGB-
D ORB-SLAM3 [32] suffers multi-map resets on low-texturewalls (7.103 m ATE). Relative to raw Drifted Odometry (i.e.,
w/o Backend in Table IV), adjacent-submap iSAM2 without
revisit loops (FM-RAG Fusion w/o Loop) lowers ATE from
0.659 m to 0.471 m andz-axis RMSE from 0.345 m to
0.163 m, while adding Grounding DINO and S-BERT loops
(FM-RAG Fusion Full) reaches 0.134 m ATE (0.127 m vs.
0.133 m for SALAD [34] on the larger sequence) and the
lowestz-axis RMSE (0.080 m) for floor slicing, outperforming
Open3D multiway registration [33] (0.315 m ATE, 0.156 m
RMSEz) without an extra place-recognition model (Fig. 5).
E. Spatial QA and Processing Time
TABLE VI
SPATIALQAABLATION
H V Complete (%)↑Relaxed (%) Time (s)↓
0 0 30.00 3.00 4.24
1 0 36.00 3.004.21
0 1 31.00 4.00 5.45
1 1 40.00 4.00 5.26
Table VI ablates hierarchical traversal guidance (H) and
direct visual descriptions (V) over 100 localization questions
using Qwen3-VL-4B and fp16 OpenCLIP. Combining both
raises complete constraint-satisfying answers from 30.00% to
40.00%; reported time is the mean query latency.
TABLE VII
LOCALIZATION EVIDENCE SUPPORT
Method Questions Support (%)↑
Retrieval objectCandidate Target Candidate Target
ReMEmbR 100 – 25.00 –
BBQ – 60 – 18.33
FM-RAG Fusion 100 60 44.00 50.00
Table VII compares question-level candidate support (100
questions) and verified 3-D entity target support (60-question
entity subset) against controlled adaptations of ReMEmbR
[20] and BBQ [21] sharing the same scene memories and
language model; dashes mark unevaluated splits. FM-RAG
Fusion reaches 44.00% candidate and 50.00% target support.
TABLE VIII
PER-MODULE PROCESSING TIMES ONHM3D (MS)
FM-Fusion FM-RAG Fusion
Stage Operation Base Scal. Base Scal.
Found.
ModelsRAM34.95– 41.86 –
Grounding DINO138.75– 181.15 –
SAM / EdgeSAM 668.94 –12.49–
OpenCLIP batch – – 70.66 –
MappingMask partition – – 7.44 –
Map query / proj. 447.45 –146.78–
Data association2.88 0.615.91 0.88
Integration / defer 15.85 3.385.72 0.86
Async. verification – – 9.38 1.60
Total Pipeline cycle 1178.81 –272.44–
Table VIII compares per-module execution time (Base, in
ms) and per-observation cost (Scal., in ms/obs; “–” if inappli-
cable or absent) against original FM-Fusion [1] on the same
856 matched frames of the 1,124-frame sequence. Concurrent

8
GPU execution with OpenCLIP and global descriptor extrac-
tion slightly increases RAM and Grounding DINO latency,
whereas replacing SAM ViT-H [4] with EdgeSAM [5] cuts
segmentation from 668.94 ms to 12.49 ms, single-pass spatial-
hash lookup reduces active-map query time from 447.45 ms
to 146.78 ms, and ROI-cropped integration lowers instance
fusion from 15.85 ms to 5.72 ms. Overall, our asynchronous
pipeline reduces the effective per-frame cycle (inverse online
mapper completion throughput, excluding final export) from
1178.81 ms (0.85 Hz) in sequential FM-Fusion to 272.44 ms
(3.67 Hz).
VIII. CONCLUSION
We presented FM-RAG Fusion, an online RGB-D frame-
work uniting multi-view OpenCLIP instance fusion, submap-
anchored loop optimization and floor-room segmentation, and
revision-consistent hierarchical RAG memory. Experiments
show substantial gains in drifted open-vocabulary object accu-
racy, joint depth-instance room recall, localization QA support,
and per-frame runtime over FM-Fusion. Remaining limitations
include exact room-label mismatches under open-ended gen-
eration, missed detections on sparse views, and higher local
keyframe RPE at loop closures. Future work will evaluate
online dynamic-object reasoning in changing multi-session
environments.
REFERENCES
[1] C. Liu, K. Wang, J. Shi, Z. Qiao, and S. Shen, “FM-Fusion: Instance-
aware semantic mapping boosted by vision-language foundation mod-
els,”IEEE Robotics and Automation Letters, vol. 9, no. 3, pp. 2232–
2239, Mar. 2024.
[2] Y . Zhang, X. Huang, J. Maet al., “Recognize Anything: A strong image
tagging model,” inProc. IEEE/CVF Conf. Computer Vision and Pattern
Recognition Workshops, 2024, pp. 1724–1732.
[3] S. Liu, Z. Zeng, T. Renet al., “Grounding DINO: Marrying DINO with
grounded pre-training for open-set object detection,” inProc. Eur. Conf.
Computer Vision, 2024, pp. 38–55.
[4] A. Kirillov, E. Mintun, N. Raviet al., “Segment Anything,” inProc.
IEEE/CVF Int. Conf. Computer Vision, 2023, pp. 4015–4026.
[5] C. Zhou, X. Li, C. C. Loy, and B. Dai, “EdgeSAM: Prompt-in-the-loop
distillation for on-device deployment of SAM,”International Journal of
Computer Vision, vol. 133, pp. 8452–8468, 2025.
[6] T. Ren, S. Liu, A. Zenget al., “Grounded SAM: Assembling open-world
models for diverse visual tasks,”arXiv preprint arXiv:2401.14159, 2024.
[7] K. M. Jatavallabhula, A. Kuwajerwala, Q. Guet al., “ConceptFusion:
Open-set multimodal 3D mapping,” inProc. Robotics: Science and
Systems, 2023.
[8] Q. Gu, A. Kuwajerwala, S. Morinet al., “ConceptGraphs: Open-
vocabulary 3D scene graphs for perception and planning,” inProc. IEEE
Int. Conf. Robotics and Automation, 2024, pp. 5021–5028.
[9] A. Radford, J. W. Kim, C. Hallacyet al., “Learning transferable visual
models from natural language supervision,” inProc. Int. Conf. Machine
Learning, 2021, pp. 8748–8763.
[10] M. Cherti, R. Beaumont, R. Wightmanet al., “Reproducible scaling
laws for contrastive language-image learning,” inProc. IEEE/CVF Conf.
Computer Vision and Pattern Recognition, 2023, pp. 2818–2829.
[11] N. Hughes, Y . Chang, and L. Carlone, “Hydra: A real-time spatial
perception system for 3D scene graph construction and optimization,”
inProc. Robotics: Science and Systems, 2022.
[12] A. Werby, C. Huang, M. Büchner, A. Valada, and W. Burgard, “Hier-
archical open-vocabulary 3D scene graphs for language-grounded robot
navigation,” inProc. Robotics: Science and Systems, 2024.
[13] D. Maggio, Y . Chang, N. Hugheset al., “Clio: Real-time task-driven
open-set 3D scene graphs,”IEEE Robotics and Automation Letters,
vol. 9, no. 10, pp. 8921–8928, 2024.[14] S. Koch, N. Vaskevicius, M. Colosi, P. Hermosilla, and T. Ropinski,
“Open3DSG: Open-vocabulary 3D scene graphs from point clouds with
queryable objects and open-set relationships,” inProc. IEEE/CVF Conf.
Computer Vision and Pattern Recognition, 2024, pp. 14 183–14 193.
[15] H. Bavle, J. L. Sanchez-Lopez, M. Shaheer, J. Civera, and H. V oos,
“S-Graphs+: Real-time localization and mapping leveraging hierarchical
representations,”IEEE Robotics and Automation Letters, vol. 8, no. 8,
pp. 4927–4934, 2023.
[16] L. Schmid, M. Abate, Y . Chang, and L. Carlone, “Khronos: A unified
approach for spatio-temporal metric-semantic SLAM in dynamic envi-
ronments,” inProc. Robotics: Science and Systems, 2024.
[17] N. Gorlo, L. Schmid, and L. Carlone, “Describe anything anywhere at
any moment,” inProc. IEEE/CVF Conf. Computer Vision and Pattern
Recognition, 2026, pp. 35 002–35 013.
[18] M. Kaess, H. Johannsson, R. Robertset al., “iSAM2: Incremental
smoothing and mapping using the Bayes tree,”The International Journal
of Robotics Research, vol. 31, no. 2, pp. 216–235, Feb. 2012.
[19] P. Lewis, E. Perez, A. Piktuset al., “Retrieval-augmented generation
for knowledge-intensive NLP tasks,” inAdvances in Neural Information
Processing Systems, vol. 33, 2020, pp. 9459–9474.
[20] A. Anwar, J. Welsh, J. Biswas, S. Pouya, and Y . Chang, “ReMEmbR:
Building and reasoning over long-horizon spatio-temporal memory for
robot navigation,” inProc. IEEE Int. Conf. Robotics and Automation,
2025, pp. 2838–2845.
[21] S. Linok, T. Zemskova, S. Ladanovaet al., “Beyond bare queries: Open-
vocabulary object grounding with 3D scene graph,” inProc. IEEE Int.
Conf. Robotics and Automation, 2025, pp. 13 582–13 589.
[22] S. Saxena, B. Buchanan, C. Paxtonet al., “GraphEQA: Using 3D
semantic scene graphs for real-time embodied question answering,” in
Proc. Conf. Robot Learning, vol. 305, 2025, pp. 2714–2742.
[23] S. Bai, Y . Cai, R. Chenet al., “Qwen3-VL technical report,”arXiv
preprint arXiv:2511.21631, 2025.
[24] J. Johnson, M. Douze, and H. Jégou, “Billion-scale similarity search
with GPUs,”IEEE Transactions on Big Data, vol. 7, no. 3, pp. 535–
547, 2021.
[25] V . Reijgwart, A. Millane, H. Oleynikovaet al., “V oxgraph: Globally
consistent, volumetric mapping using signed distance function submaps,”
IEEE Robotics and Automation Letters, vol. 5, no. 1, pp. 227–234, Jan.
2020.
[26] M. Nießner, M. Zollhöfer, S. Izadi, and M. Stamminger, “Real-time
3D reconstruction at scale using voxel hashing,”ACM Transactions on
Graphics, vol. 32, no. 6, pp. 1–11, 2013.
[27] N. Reimers and I. Gurevych, “Sentence-BERT: Sentence embeddings
using Siamese BERT-networks,” inProc. Conf. Empirical Methods in
Natural Language Processing, 2019, pp. 3982–3992.
[28] Y . Chen and G. Medioni, “Object modelling by registration of multiple
range images,”Image and Vision Computing, vol. 10, no. 3, pp. 145–
155, 1992.
[29] J. Wald, A. Avetisyan, N. Navab, F. Tombari, and M. Nießner, “RIO:
3D object instance re-localization in changing indoor environments,” in
Proc. IEEE/CVF Int. Conf. Computer Vision, 2019, pp. 7658–7667.
[30] K. Yadav, R. Ramrakhya, S. K. Ramakrishnanet al., “Habitat-Matterport
3D semantics dataset,” inProc. IEEE/CVF Conf. Computer Vision and
Pattern Recognition, 2023, pp. 4927–4936.
[31] S. K. Ramakrishnan, A. Gokaslan, E. Wijmanset al., “Habitat-
Matterport 3D dataset (HM3D): 1000 large-scale 3D environments
for embodied AI,” inProc. Neural Inf. Process. Syst. Datasets and
Benchmarks Track, 2021.
[32] C. Campos, R. Elvira, J. J. G. Rodríguez, J. M. M. Montiel, and
J. D. Tardós, “ORB-SLAM3: An accurate open-source library for visual,
visual–inertial, and multimap SLAM,”IEEE Transactions on Robotics,
vol. 37, no. 6, pp. 1874–1890, 2021.
[33] S. Choi, Q.-Y . Zhou, and V . Koltun, “Robust reconstruction of indoor
scenes,” inProc. IEEE Conf. Computer Vision and Pattern Recognition,
2015, pp. 5556–5565.
[34] S. Izquierdo and J. Civera, “Optimal transport aggregation for visual
place recognition,” inProc. IEEE/CVF Conf. Computer Vision and
Pattern Recognition, 2024, pp. 17 658–17 668.