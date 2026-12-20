# Evaluating Foundation Models and Language Reasoning over Explicit and Implicit Command Understanding for Indoor Navigation

**Authors**: Wei Liu, Jianyang Tang, Leia Stirling

**Published**: 2026-12-16 19:24:09

**PDF URL**: [https://arxiv.org/pdf/2612.27440v1](https://arxiv.org/pdf/2612.27440v1)

## Abstract
Indoor robots typically rely on predefined, region-based navigation, which limits their capability of interpreting natural language commands. This paper presents a two-stage, lightweight pipeline that integrates foundation models including GroundingDINO, Segment Anything Model (SAM), and Contrastive Language-Image Pre-Training (CLIP) with a structured scene graph and LLM-based reasoning with Retrieval-Augmented Generation (RAG) mechanism. The system interprets both object-driven, explicit commands and users' intent-driven, implicit commands. We systematically evaluate four factors: perception backbones, reasoning retrieval depth, command types, and objects' relation attributes. Our experimental results demonstrate that the downstream navigation performance is primarily subject to perception fidelity and scene graph quality rather than retrieval depth. Adding CLIP-embedding did not consistently improve our semantic map quality. Object-wise adjacency relationships led to increased success rates when using explicit commands. Implicit commands achieved higher success rates than explicit ones due to multiple appropriate truth outcomes. As users will have specific goals in mind, these findings suggest that intent-driven navigation systems need to consider methods for achieving goals even with language ambiguity. These observations highlight that robust perception and structured representation serve as critical foundations for natural language-driven indoor navigation.

## Full Text


<!-- PDF content starts -->

Evaluating Foundation Models and Language Reasoning over Explicit
and Implicit Command Understanding for Indoor Navigation
Wei Liu1, Jianyang Tang1, Leia Stirling1,2
Abstract— Indoor robots typically rely on predefined, region-
based navigation, which limits their capability of interpret-
ing natural language commands. This paper presents a two-
stage, lightweight pipeline that integrates foundation models
including GroundingDINO, Segment Anything Model (SAM),
and Contrastive Language-Image Pre-Training (CLIP) with
a structured scene graph and LLM-based reasoning with
Retrieval-Augmented Generation (RAG) mechanism. The sys-
tem interprets both object-driven, explicit commands and users’
intent-driven, implicit commands. We systematically evaluate
four factors: perception backbones, reasoning retrieval depth,
command types, and objects’ relation attributes. Our exper-
imental results demonstrate that the downstream navigation
performance is primarily subject to perception fidelity and
scene graph quality rather than retrieval depth. Adding CLIP-
embedding did not consistently improve our semantic map
quality. Object-wise adjacency relationships led to increased
success rates when using explicit commands. Implicit com-
mands achieved higher success rates than explicit ones due
to multiple appropriate truth outcomes. As users will have
specific goals in mind, these findings suggest that intent-driven
navigation systems need to consider methods for achieving goals
even with language ambiguity. These observations highlight that
robust perception and structured representation serve as critical
foundations for natural language-driven indoor navigation.
I. INTRODUCTION
A fundamental requirement for home robots is the ability
to navigate the indoor environment in response to human
commands [1]. Robot systems such as Amazon Astro, San-
bot, and DJI ROMO can use a stored map of the home
environment to navigate to some predefined locations [2].
However, they typically rely on user-specific commands
tied to predefined region segmentation such as “kitchen”,
“bedroom”, and “living room” [15], [27]. As a result, they
lack a semantic understanding of the environment and are
unable to interpret natural language instructions grounded
in objects, prior knowledge, or context [29], which limits
their utility for context-aware, everyday interaction when the
initial novelty wears off [9].
A typical approach to improve semantic understanding
is by incorporating an external memory module fed by
perception modules [18], which enables robots to accumulate
object-centric representation over time [6], [11], [19], [30],
This work was conducted as part of ROB 490 (Directed Study) at the
University of Michigan, Ann Arbor
1Wei Liu is with the Robotics Department, University of Michigan, Ann
Arbor, MI, 48109 USA.weiliutb@umich.edu
1Jianyang Tang is with the Robotics Department, University of Michigan,
Ann Arbor, MI, 48109 USA.tangjoe@umich.edu
2Leia Stirling is with the Department of Industrial and Operations
Engineering, Robotics Department, University of Michigan, Ann Arbor, MI,
48109 USA.leias@umich.edu
Fig. 1. The robot builds an occupancy map first, localizes object instances
using perception pipeline, and fuses poses and categories into a structured
scene graph.
[33]. Conventional perception modules based on CNN or
YOLO series [22], [23], [24] offer real-time semantic de-
tection but generalize poorly to novel or cluttered scenes.
These limitations highlight the need for perception systems
to produce richer, more generalized semantic representations
that reduce reliance on a fixed training dataset. Such seman-
tic representations can then be integrated into a structured
semantic map, which is then interfaced with large language
model to support higher-level reasoning over objects, spatial
relationship, and task-specific context. Foundation models,
which undergo general-purpose pretraining on vast amount
of diverse dataset, are an ideal fit for constructing gener-
alized perception modules due to their excellence in zero-
shot scenario and the ability of open-vocabulary object
detection [16], [5]. Common foundation models such as
Segment Everything Everywhere Model (SEEM) [34], Con-
trastive Language-Image Pre-training (CLIP) [20], Segment
Anything (SAM) [10], DINOs [3], [17], [28], and Ground-
ingDINO [14]. address this generalization problem by open-
vocabulary and zero-shot detection, providing rich semantic
information for the semantic map.
These maps could then serve as the memory module
to understand the environment, reasoning about the object-
wise relations and executing context-aware navigation [26].
While models like CLIP and DINO improve open-vocabulary
arXiv:2612.27440v1  [cs.RO]  16 Dec 2026

detection, their integration into structured semantic maps still
require careful design. The semantic mapping system must
ensure consistency by preventing object duplication across
frames and maintaining stable identities over time. Addition-
ally, it should be interpretable, meaning that category labels,
object attributes, and spatial relations are represented in a
format that downstream reasoning modules can use.
Large Language Models (LLMs) have been increasingly
integrated with semantic maps for language grounded naviga-
tion [31], [21]. ConceptGraph [7] constructs 3D scene graphs
for open-vocabulary planning and zero-shot navigation but
lack systematic evaluation of each individual components.
SG-Nav [32] feeds LLMs with an online 3D scene graph to
support zero-shot object searching but is unable to process
intent-oriented navigation queries. Dai et al. [4] leverages
scene graph representation as a structured search space
for task planning. Most methods are typically limited to
explicit object-level navigation such as object finding and
localization, while humans naturally use both explicit and
implicit instructions that rely on context, habits, or spatial
relations (e.g., “I am hungry” or “go to a relaxing spot”).
This paper presents a two-stage pipeline combining foun-
dation model perception with LLM-driven reasoning over
structured scene graphs. The pipeline allows extraction of ob-
jects with semantic attributes detected from the environments
based on the occupancy maps constructed, reasoning over
both explicit commands with relations added and implicit
commands 1. We systematically evaluates four factors that
influences navigation performance: 1) the impact of the
perception backbone on the quality of the semantic map,
2) how much context the system requires to reach high
reasoning accuracy and navigation success rate, 3) the dif-
ference between explicit object-goal commands and implicit,
and 4) which components have the prominent impact on
the overall navigation performance. By enabling the robot
to interpret different types of human commands within
structured semantic representations, such systems can move
closer to achieving intuitive, context-aware, and collaborative
interaction in everyday environments.
II. METHODS
A. Pipeline Overview
Given the RGB-D frames from the robot’s head camera
and language queries, the system outputs a target pose
(position and orientation), and the Robot Operating System
(ROS) navigation stack generates the full path. The pipeline
consists of two stages:
1)Perception and Semantic Mapping (Fig. 2)We lever-
age the combination of foundation models including
GroundingDINO, SAM, and CLIP as the robot’s per-
ception modules to process RGB-D input, detecting
objects with their semantic information. This informa-
tion is integrated into a scene graph - a structured,
node-based scene representation of the navigation en-
vironment.
2)Reasoning and Navigation (Fig. 3)The scene graph
generated from the previous stage serves as the inputfor the LLM (GPT-4o-mini) to interpret. Perfor-
mance of the system in downstream navigation tasks
is evaluated using both explicit and implicit human
commands within the context of indoor navigation.
B. Object Detection and Segmentation
Home environment configurations included objectsC(e.g.,
“table”, “chair”, “sofa”, etc.) in different locations and poses
(Section III-A includes details on the specific configurations).
Cmay vary across different environments. This flexibility
ensures that the open-vocabulary detectors operate within
a contextually meaningful subset of categories instead of
relying on a fixed training taxonomy. For each RGB-D
frameI rgb, the GroundingDINO detector returns a set of
bounding boxesB={B i}, confidence scoreF={F i},
and corresponding class labelsC={C i}:
fGD: (I rgb,C)→ {(B i, Fi, Ci)}(1)
To achieve pixel-accurate segmentation, we refine these
coarse detections using SAM, which produces binary masks
Mi(u, v)∈[0,1]for eachB iwhere pixels(u, v)belong to
theithobject detected:
fSAM: (I rgb, Bi)→M i (2)
To reduce false positives, detected objects withF i<0.5
or bounding boxes exceeding half the image area are filtered
out.
C. Embedding-based Classification Refinement
We added a CLIP embedding as an optional refinement
module. For each detected object with bounding boxB i, we
crop the corresponding image region and extract its CLIP
visual embedding using CLIP’sViT-B/32encoder. The
embeddings, generated ast cby CLIP is classified via cosine
similarity, which is computed in CLIP’s contrastive space:
CosineSim=vi·tc
||vi||||tc||(3)
If this classification is different from the initial Ground-
ingDINO’s prediction, we update the object category.
D. Object Pose Back Projection
To localize objects detected from the environment, we
perform pose estimation by projecting the 2D image from
the RGB–D camera into the map frame. LetD(u, v)denote
the depth at pixel(u, v). With the maskM(u, v)produced
by SAM, we first isolate the object’s pixels via element-wise
multiplication to only extract the depth value that belongs to
each object:
D′(u, v) =D(u, v)×M(u, v)(4)
We define the set of valid object pixelsP={(u, v)|
M(u, v) = 1, D′(u, v)>0}. For each(u, v)∈ P, we back-
project to a 3D point in camera coordinates using the pinhole
camera model. We obtain the camera intrinsics matrixKto
encapsulate the robot’s head camera’s internal parameters

Fig. 2. Perception stage: RGB–D observations are processed by GroundingDINO and SAM for object detection and segmentation. CLIP embeddings and
back-projected 3D poses are fused into a structured scene graph for reasoning stage.
with focal length (f x, fy) and principal points (p x, py) ,
which projects the coordinates from the 3D frame to 2D
images.
K=⎡
⎣fx0p x
0f ypy
0 0 1⎤
⎦ (5)
To back project the points, we invert the projection to
obtain the object’s coordinater cin camera frame:
rc=⎡
⎣xc
yc
zc⎤
⎦=D′(u, v)K−1⎡
⎣u
v
1⎤
⎦ (6)
Each point from the camera frame is then transformed into
the robot’s base frame by the homogeneous transformation
matrixT cam→base , and further into the map frame via
Tbase→map :
rm={︁
Tbase→map Tcam→base rc(u, v)|(u, v)∈ P}︁
(7)
We take the object’s pose to be the centroidp iof these
transformed points,
pi=1
|P|∑︂
(u,v)∈Prm(u, v)(8)
To prevent duplicate estimations,p iis inserted into the
semantic map only if it is at least a distanceδ(typically
0.5–1.0 m) away from all previously recorded poses in the
same category, i.e.∥p i−pj∥2≥δfor all existingp j. This
means that some of the redundant poses are filtered out.
E. Scene Graph Construction
Detected instances are represented as graph nodesv i∈
V. Each vertex stores bounding boxB i, class labelC i,
segmentation maskM i, and the 3D posep i. Valid detected
objects would be inserted intoVasv i. The resulting graph
thus contains one node per unique object instance.To determine the spatial relationship between each nodeV,
edges based on the 3D Euclidean proximity between objects
are added. For every pair of nodes(v i, vj)∈ V, their poses
piandp jare extracted to calculate the Euclidean distance:
dij=||p i−pj||(9)
The edgese ij∈ Ewill be added to the graph if and only
if the pair is less than a distance thresholdτ.
eij∈ E ⇐⇒d ij≤τ(10)
The resulting scene graphGprovides a compact and
structured semantic map that ties together the detection
bounding box, segmentation mask, category label, and object
poses. It then serves as the basis for the high-level reasoning
modules to reason over. The robot can then interpret natural
language queries, locate objects, and plan navigation in the
subsequent pipeline stages.
F . LLM-based Reasoning for Navigation
Given the graphGconstructed from the perception stage,
the objective for the high level navigation stage is to infer a
navigation posep∗= [x∗, y∗, z∗]⊤with the natural language
queryQ. We adopted a Retrieval-Augmented Generation
(RAG) framework [12] to feed only the most query-relevant
information to the LLM.
Each nodeV ∈ Gis converted into a textual representation
di, which is segmented into overlapping fragments with the
text-splitting operatorσwith a fixed maximum length:
S=⋃︂
iσ(di)(11)
An embedding functionE:S →Rd(e.g., OpenAI’s
text-embedding-3-large) maps each fragments i∈
Sto ad-dimensional vector embeddingsv i=E(s i). The set
of embeddings forms a searchable vector storeV={v i}.

Fig. 3. Reasoning and navigation stage: the scene graph is embedded into a vector for top-kretrieval via Retrieval-Augmented Generation (RAG).
Retrieved context and the user query fed into LLM to infer a navigation goal, which the motion controller then executes.
Explicit Commands Implicit Commands
Go to the fridge in the kitchen I’m hungry
Navigate to the door table near
the kitchenI want to cook something
Go to the kitchen sink I need a drink
Go to the dining table I want to relax
Navigate to the sofa near TV Movie time
Go to the TV I’m tired
Go to the bed I need to study
Navigate to the nightstand I need to work quietly
Go to the office I need to wash my hands
Navigate to the bedroom I need to use the bathroom
Go to the toilet Time for a shower
Navigate to the shower Go check my email
Go to the washing machine Let’s eat
Navigate to the trash in bed-
roomI need to throw this away
Go to the table in front of TV Find a comfortable spot
TABLE I
EXPLICIT AND IMPLICIT COMMAND SUITES USED FOR EVALUATION.
The query provided by the user is also embedded asq=
E(Q)which is used to retrieve the topksimilar fragment
CfromV:
C=Retrieve k(q, V).(12)
This retrieved contextCand the query⨿are then com-
bined into a structured prompt to be fed into the LLM. The
response from the LLM contains a predicted posep∗along
with a label of the space and an explanation of the decision
making.p∗is then parsed to the motion execution module.
G. Motion Execution
The target posep∗is passed to the ROS navigation stack
via themove baseaction interface, outputting a goal mes-
sage. With the goal received, the navigation stack perform
collision-free trajectory planning using a global and local
planner. Execution success is determined when the robot’s
current posep csatisfies||p c−p final|| ≤ϵwhereϵdenotes
the convergence threshold.
Fig. 4. Explicit vs. implicit command example: explicit commands directly
map the location to specific semantic objects while implicit commands
require reasoning over contextual cues to infer the intended location.
III. EXPERIMENT
A. Experimental Setup
Experiments were conducted in Gazebo with a Fetch
mobile manipulator URDF. The main experimental base en-
vironment was an AWS Robomaker Small House World [25],
integrated in ROS Noetic on a NVIDIA GeForce RTX 3070
GPU. Three environmental complexities were defined: low,
medium, and high. A configuration refers to one specific
version of the test world file. It uses the same base world
but may differ in object counts, clutter, and number of
semantic categories. Each category refers to an object class
label used by the perception models such as “chair” and
“microwave”. Three complexity levels (low, medium, and
high) were defined by object counts and clutter density.
About 30 objects that are too small or poorly oriented for
the foundation models to detect were excluded from the total
number of objects in each configuration. Therefore, each low
complexity configuration contains 10-20 detectable objects
within 5-10 categories, medium configuration contains 25-45
detectable objects within 10-20 categories, and high config-

Fig. 5. Top-down simulation environment with different complexities: low-complexity configuration on the left; medium-complexity configuration in the
middle; high-complexity configuration on the right.
uration with 45-60 objects within 20+ categories (Fig. 5).
Each object belongs to one of the categories. We made 3
configurations per complexity level with 9 configurations in
total for the experiment.
B. Explicit vs. Implicit Command Suites
For downstream navigation tasks, we tested our system
using both explicit (target-driven) and implicit (intent-driven)
natural language commands (Fig 4). Explicit commands
directly specify going or navigating to a named target, while
implicit commands describe needs and or intents of the user,
which requires the robot to infer the navigation target. We
used 30 commands in total, including 15 explicit commands
and 15 implicit commands (TABLE I). Each command was
used to prompt the navigation task from a random starting
pose and a desired ground truth terminal pose to which the
robot should navigate.
C. Perception Comparison Metrics
To quantify the difference across varied perception back-
bones, we performed an ablation study to examine how
the CLIP-refinement modules with embeddings produced
would affect the instance classification accuracy, contributing
to the semantic map quality (represented by F1 score).
We manually labeled the objects detected as true posi-
tive (TP) if the object is correctly detected, false posi-
tive (FP) if the object is detected but the category label
was incorrect. Those objects that are not detected are la-
beled as false negative (FN). We evaluate detection quality
using precision, recall, and F1 score on two backbones:
baseline (GroundingDINO+SAM) and refined (Ground-
ingDINO+SAM+CLIP), where Precision=TP/(TP+FP)
and Recall=TP/(TP+FN), giving:
F1= 2·Precision·Recall
Precision+Recall(13)
D. Retrieval Comparison Design
For the reasoning comparison, we evaluate the impact
of different levels of retrieval on the navigation perfor-
mance while using the full navigation system. We varied
the Retrieve kvalue from 1 to 9 to control the amount ofknowledge available to the language model. We evaluate
performance with varyingk∈ {1,3,5,7,9}, recording
reasoning accuracy RA, the percentage of trials where the
LLM identify the correct space label, and success rate, the
percentage of trials where the robot reaches the correct
location as the ground truth.
E. Overall Navigation Evaluation
To assess the robot’s overall performance, we prompted
it to navigate using both explicit and implicit commands,
integrated with the defined perception backbones. In addition
to evaluating the two perception backbones, which produced
only a semantic map without object-wise relations, we also
evaluated navigation with adjacency relations among objects
added: 1) GroundingDINO + SAM + Relations, 2) Ground-
ingDINO + SAM + CLIP + Relations. We recorded the
robot’s success rate across different levels of complexity.
Navigation is considered successful if the robot reaches a
location that matches the ground truth space label and target
pose.
IV. RESULTS
A. Perception Backbone Ablation
Perception performance degrades with increasing environ-
mental complexities with both false positive (FP) and false
negative (FN) rising (TABLE II). While the CLIP-refined
backbone achieved higher recall than the baseline in some
conditions, this came with a cost of lower precision and F1.
The lower F1 indicates a lower semantic map quality, which
directly impacted the downstream reasoning accuracy since
the LLM depends on correct object labels and poses to infer
the navigation targets.
B. Retrieval Analysis
Across different retrieval depth, there was limited change
in success rate (TABLE III). SR varied by less than2%
for both explicit commands (from about 0.81 to 0.83) and
implicit commands (from about 0.93 to 0.97). This result
indicates that the downstream navigation task performance
has a greater influence from the semantic map represen-
tation rather than the retrieval depth. The LLM performed

TABLE II
PERCEPTION BACKBONE ABLATION.
Perception Backbone Env. Complexity Avg. Objs. Detected. Avg.TP Avg.FP Avg.FN Precision Recall F1
GroundingDINO+SAM Low 27 21 4 2 0.840 0.913 0.875
GroundingDINO+SAM Med 33 20 8 5 0.714 0.800 0.755
GroundingDINO+SAM High 45 22 12 11 0.647 0.667 0.657
GroundingDINO+SAM+CLIP Low 23 14 7 2 0.667 0.875 0.757
GroundingDINO+SAM+CLIP Med 32 18 7 7 0.642 0.720 0.720
GroundingDINO+SAM+CLIP High 43 25 11 7 0.694 0.781 0.643
TABLE III
REASONING BACKBONE ABLATION WITH VARYING RETRIEVAL DEPTHk(FIXED PERCEPTION: GROUNDINGDINO + SAM).
kExplicit Implicit Combined
RA SR RA SR RA SR
1 121/135 (0.896) 110/135 (0.815) 130/135 (0.963) 129/135 (0.956) 251/270 (0.930) 239/270 (0.885)
3 119/135 (0.881) 110/135 (0.815) 130/135 (0.963) 129/135 (0.956) 249/270 (0.922) 239/270 (0.885)
5 122/135 (0.904) 112/135 (0.830) 130/135 (0.963) 129/135 (0.956) 252/270 (0.933) 241/270 (0.893)
7 118/135 (0.874) 111/135 (0.822) 127/135 (0.941) 127/135 (0.941) 245/270 (0.907) 238/270 (0.881)
9 116/135 (0.859) 109/135 (0.807) 129/135 (0.956) 129/135 (0.956) 245/270 (0.907) 238/270 (0.881)
TABLE IV
OVERALL SUCCESS RATE ACROSS VARIED ENVIRONMENTAL COMPLEXITY.
Backbone Type Low Med High Overall
GroundingDINO+SAM explicit 44/45 (0.978) 36/45 (0.800) 35/45 (0.778) 115/135 (0.852)
GroundingDINO+SAM implicit 45/45 (1.000) 44/45 (0.978) 42/45 (0.933) 131/135 (0.970)
GroundingDINO+SAM+CLIP explicit 43/45 (0.956) 35/45 (0.778) 34/45 (0.756) 112/135 (0.830)
GroundingDINO+SAM+CLIP implicit 45/45 (1.000) 41/45 (0.911) 38/45 (0.844) 124/135 (0.919)
GroundingDINO+SAM+Relations explicit 44/45 (0.978) 39/45 (0.867) 39/45 (0.867) 122/135 (0.904)
GroundingDINO+SAM+Relations implicit 44/45 (0.978) 41/45 (0.911) 42/45 (0.933) 127/135 (0.941)
GroundingDINO+SAM+CLIP+Relations explicit 44/45 (0.978) 36/45 (0.800) 34/45 (0.756) 114/135 (0.844)
GroundingDINO+SAM+CLIP+Relations implicit 45/45 (1.000) 39/45 (0.867) 38/45 (0.844) 122/135 (0.904)
TABLE V
EFFECT OF RELATIONAL ATTRIBUTES ADDED ON REASONING
ACCURACY WITH VARYING RETRIEVAL DEPTHk.
k Type Without Relations With Relations∆
1explicit 115/135 (0.852) 121/135 (0.896) +0.044
implicit 130/135 (0.963) 130/135 (0.963) 0.000
3explicit 115/135 (0.852) 119/135 (0.881) +0.030
implicit 130/135 (0.963) 130/135 (0.963) 0.000
5explicit 116/135 (0.859) 122/135 (0.904) +0.044
implicit 130/135 (0.963) 130/135 (0.963) 0.000
7explicit 115/135 (0.852) 118/135 (0.874) +0.022
implicit 130/135 (0.963) 127/135 (0.941) -0.022
9explicit 114/135 (0.844) 116/135 (0.859) +0.015
implicit 129/135 (0.956) 129/135 (0.956) 0.000
consistently across retrieval depth with (SR explicit >0.8and
SR implicit >0.9). The optimal retrieval depth for explicit
commands wask= 5, achievingSR= 0.83andRA=
0.91, even though this is not remarkable compared to trials
of otherkvalues. Performance for implicit commands was
even more stable between about 0.93 to 0.97 across allk
tested.
C. Overall Navigation Performance
Environmental complexities affect performance using ex-
plicit commands more than that using the implicit ones,
declining from around 0.97 to 0.76 for explicit commands
versus only about 10% (from 1.0 to about 0.90) for implicitcommands (TABLE IV). With different systems’ configura-
tion, navigation performance degrades as the environmen-
tal complexity increases from SR-Low to SR-High. The
observed degradation in navigation performance indicates
that the increasing perceptual and reasoning challenges were
introduced by the cluttering, occlusions, and greater instance
density. The GroundingDINO+SAM system demonstrated
the most consistent performance across complexity levels for
implicit commands, maintaining an above 0.90 SR even in
the high complexity environment. Even though the perfor-
mance of the same system dropped from about 0.97 to 0.77
as the complexities increase, adding the relation attributes
improve the performance, especially the performance using
explicit commands in medium and high complexity settings
(TABLE V).
V. DISCUSSION
The following discussion examines the interplay between
perception accuracy, scene graph fidelity, retrieval depth,
and commands types in shaping navigation performance,
We analyzed how each design choice contributes or limits
the system ability to interpret natural language commands,
examining implication for designing language-driven indoor
navigation systems.
Even though the CLIP embedding added the raw visual
feature of the object detected, it did not necessarily improve
the quality of the semantic map. While the CLIP-based object

classification can be more accurate than GroundingDINO-
based method on static images, such advantage does not con-
sistently transfer to mobile robotic settings. The embeddings
captured after the GroundingDINO detection may suffer
from suboptimal viewpoints, occlusions, or poor orientation.
The CLIP-refinement modules may occasionally replace the
correct categories with the incorrect categories, reducing
F1 score of the detection. Navigation performance was
primarily affected by perception accuracy and scene graph
fidelity rather than retrieval depth. Increasing clusters and
occlusions of objects degraded the semantic map quality that
is used by the downstream reasoning. This performance de-
pendency suggests that to enhance the system performance,
one should prioritize enhancing perception robustness and
richer relational attributes rather than relying on context
retrieval mechanisms. In our system, each retrieved item was
not just the raw text snippet or a single object label but
already represented a structured scene graph node containing
rich semantic information, which provided sufficient context
for the system to reason over to determine the navigation
goal. Because of this compact well-structured retrieval, we
found that the top-1 result was already relevant for the user
command.
The performance difference between using explicit and
implicit commands indicates a essential trade-off for system
design. This difference is caused by implicit commands
corresponding to multiple valid ground-truth interpretations,
whereas explicit commands involved relational descriptions
and only had a single ground truth. For example, commands
such as ”I am hungry” had multiple valid ground truth targets
including the kitchen table, refrigerator, or dining area,
which all satisfy this hunger-related query. Such flexibility in
acceptable reasoning outcomes may yield a greater success
rate when considering the appropriateness of the selection.
However, while implicit commands can have multiple ap-
propriate navigation outcomes from a simulation evaluation
perspective, users typically have a specific location in mind
when providing implicit commands. In these cases, had the
system been forced to commit to a single target location, the
performance of using the implicit commands may be worse
than using the explicit commands due to ambiguity in intent-
to-location mapping. By contrast, the explicit commands
such as “go to the table in front of TV” have a single,
rigid ground truth target, which makes the reasoning more
stringent than the implicit cases. The ambiguity presented
in the implicit commands highlights a critical challenge:
implicit commands may require a clarification mechanism
such as a multi-turn dialogue [8], [13] that guides the robot
to interactively resolve ambiguity to confirm users’ intended
target location before the navigation.
Relational attributes benefited the explicit command-based
performance, indicating the importance of spatial relation-
ships for applications which requires object-specific naviga-
tion. In particular, these relationships supported improved
success rates of explicit commands that involved relational
description such as “go to the table in front of the TV ,” and
“find a chair in the kitchen.” These result demonstrates thatthe relational representation strengthens the object-grounded
navigation. This performance gain due to incorporating the
adjacency relations attributes to the structured nature of
the explicit commands. These explicit commands involving
relational description such as “table in front of the TV ,”
and “chair in the kitchen” are inherently graph-structured
queries. With those relations entities added, the system shifts
the problem from pure semantic grounding to structured
graph reasoning tasks, which enables precise constraints
satisfaction and target reasoning.
This work has three main limitations that indicates poten-
tial future works. First, navigation failure lacks an automated
error attribution across different pipeline stages. It is un-
known whether the error of a trial originated from incorrect
detection and classification from perception stage, missing
object relations from scene graph construction, or LLM’s
misinterpretation from reasoning stage. Future work should
focus on incorporating automatic error tracing and failure
analysis mechanism, attributing errors to specific pipeline
components. Second, all experiments were conducted in
simulation with controlled conditions, which leaves real-
world generalization untested. Future work should validate
the pipeline on physical robots in real-world scenarios that
contain dynamic obstacles, human presence, sensor noise,
and visual appearances that may not be well represented in
foundation models’ training data. Third, the pipeline does
not support object manipulation, which represents a critical
direction for home assistive robots. Expanding our current
framework to incorporate manipulation planning and inter-
action such as opening doors and rearranging items based
on users’ commands represents a critical future direction for
achieving useful home assistive robots.
VI. CONCLUSION
We presented a two-stage semantic mapping pipeline by
integrating foundation model perception with LLM-driven
reasoning over structured scene graphs, supporting both ex-
plicit and implicit command reasoning for indoor navigation.
This formulation demonstrated higher success rates using the
implicit commands that contains linguistic ambiguity than
the explicit ones as the implicit commands could include
multiple appropriate target locations. Simulation experiments
demonstrated that the navigation performance was primarily
affected by perception fidelity and scene graph quality rather
than retrieval depth. These findings suggests that for intent-
driven navigation, one should design systems that support
users’ intended goal with the presence of language am-
biguity, which would be more practical than single-target
grounding. Future work should extend this approach to real-
world environments, multi-robot settings, and object manipu-
lation tasks to allow richer human-robot interaction in various
operation domain.
REFERENCES
[1] Raghad Alqobali, Maha Alshmrani, Reem Alnasser, Asrar Rashidi,
Tareq Alhmiedat, and Osama Moh’d Alia. A survey on robot seman-
tic navigation systems for indoor environments.Applied Sciences,
14(1):89, 2023.

[2] Cesar Cadena, Luca Carlone, Henry Carrillo, Yasir Latif, Davide
Scaramuzza, Jos ´e Neira, Ian Reid, and John J Leonard. Past, present,
and future of simultaneous localization and mapping: Toward the
robust-perception age.IEEE Transactions on robotics, 32(6):1309–
1332, 2017.
[3] Mathilde Caron, Hugo Touvron, Ishan Misra, Herv ´e J´egou, Julien
Mairal, Piotr Bojanowski, and Armand Joulin. Emerging properties in
self-supervised vision transformers. InProceedings of the IEEE/CVF
international conference on computer vision, pages 9650–9660, 2021.
[4] Zhirui Dai, Arash Asgharivaskasi, Thai Duong, Shusen Lin, Maria-
Elizabeth Tzes, George Pappas, and Nikolay Atanasov. Optimal scene
graph planning with large language model guidance. In2024 IEEE
International Conference on Robotics and Automation (ICRA), pages
14062–14069. IEEE, 2024.
[5] Roya Firoozi, Johnathan Tucker, Stephen Tian, Anirudha Majumdar,
Jiankai Sun, Weiyu Liu, Yuke Zhu, Shuran Song, Ashish Kapoor,
Karol Hausman, et al. Foundation models in robotics: Applications,
challenges, and the future.The International Journal of Robotics
Research, 44(5):701–739, 2025.
[6] Cipriano Galindo, Alessandro Saffiotti, Silvia Coradeschi, P ¨ar
Buschka, Juan-Antonio Fernandez-Madrigal, and Javier Gonz ´alez.
Multi-hierarchical semantic maps for mobile robotics. In2005
IEEE/RSJ international conference on intelligent robots and systems,
pages 2278–2283. IEEE, 2005.
[7] Qiao Gu, Ali Kuwajerwala, Sacha Morin, Krishna Murthy Jataval-
labhula, Bipasha Sen, Aditya Agarwal, Corban Rivera, William Paul,
Kirsty Ellis, Rama Chellappa, et al. Conceptgraphs: Open-vocabulary
3d scene graphs for perception and planning. In2024 IEEE Interna-
tional Conference on Robotics and Automation (ICRA), pages 5021–
5028. IEEE, 2024.
[8] Leekyeung Han, Hyunji Min, Gyeom Hwangbo, Jonghyun Choi, and
Paul Hongsuck Seo. Dialnav: Multi-turn dialog navigation with
a remote guide. InProceedings of the IEEE/CVF International
Conference on Computer Vision, pages 8514–8523, 2025.
[9] Anna Henschel, Guy Laban, and Emily S Cross. What makes a robot
social? a review of social robots from science fiction to a home or
hospital near you.Current Robotics Reports, 2(1):9–19, 2021.
[10] Alexander Kirillov, Eric Mintun, Nikhila Ravi, Hanzi Mao, Chloe
Rolland, Laura Gustafson, Tete Xiao, Spencer Whitehead, Alexander C
Berg, Wan-Yen Lo, et al. Segment anything. InProceedings of the
IEEE/CVF international conference on computer vision, pages 4015–
4026, 2023.
[11] Benjamin Kuipers. The spatial semantic hierarchy.Artificial intelli-
gence, 119(1-2):191–233, 2000.
[12] Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni,
Vladimir Karpukhin, Naman Goyal, Heinrich K ¨uttler, Mike Lewis,
Wen-tau Yih, Tim Rockt ¨aschel, et al. Retrieval-augmented generation
for knowledge-intensive nlp tasks.Advances in neural information
processing systems, 33:9459–9474, 2020.
[13] Xingyao Lin, Xinghao Zhu, Tianyi Lu, Sicheng Xie, Hui Zhang,
Xipeng Qiu, Zuxuan Wu, and Yu-Gang Jiang. Ask-to-clarify: Resolv-
ing instruction ambiguity through multi-turn dialogue.arXiv preprint
arXiv:2509.15061, 2025.
[14] Shilong Liu, Zhaoyang Zeng, Tianhe Ren, Feng Li, Hao Zhang,
Jie Yang, Qing Jiang, Chunyuan Li, Jianwei Yang, Hang Su, et al.
Grounding dino: Marrying dino with grounded pre-training for open-
set object detection. InEuropean conference on computer vision, pages
38–55. Springer, 2024.
[15] John McCormac, Ankur Handa, Andrew Davison, and Stefan
Leutenegger. Semanticfusion: Dense 3d semantic mapping with
convolutional neural networks. In2017 IEEE International Conference
on Robotics and automation (ICRA), pages 4628–4635. IEEE, 2017.
[16] Matthias Minderer, Alexey Gritsenko, Austin Stone, Maxim Neumann,
Dirk Weissenborn, Alexey Dosovitskiy, Aravindh Mahendran, Anurag
Arnab, Mostafa Dehghani, Zhuoran Shen, et al. Simple open-
vocabulary object detection. InEuropean conference on computer
vision, pages 728–755. Springer, 2022.
[17] Maxime Oquab, Timoth ´ee Darcet, Th ´eo Moutakanni, Huy V o, Marc
Szafraniec, Vasil Khalidov, Pierre Fernandez, Daniel Haziza, Francisco
Massa, Alaaeldin El-Nouby, et al. Dinov2: Learning robust visual
features without supervision.arXiv preprint arXiv:2304.07193, 2023.[18] Emilio Parisotto and Ruslan Salakhutdinov. Neural map: Struc-
tured memory for deep reinforcement learning.arXiv preprint
arXiv:1702.08360, 2017.
[19] Andrzej Pronobis and Patric Jensfelt. Large-scale semantic mapping
and reasoning with heterogeneous modalities. In2012 IEEE inter-
national conference on robotics and automation, pages 3515–3522.
IEEE, 2012.
[20] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh,
Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela
Mishkin, Jack Clark, et al. Learning transferable visual models from
natural language supervision. InInternational conference on machine
learning, pages 8748–8763. PmLR, 2021.
[21] Krishan Rana, Jesse Haviland, Sourav Garg, Jad Abou-Chakra, Ian
Reid, and Niko Suenderhauf. Sayplan: Grounding large language
models using 3d scene graphs for scalable robot task planning.arXiv
preprint arXiv:2307.06135, 2023.
[22] Joseph Redmon, Santosh Divvala, Ross Girshick, and Ali Farhadi. You
only look once: Unified, real-time object detection. InProceedings
of the IEEE conference on computer vision and pattern recognition,
pages 779–788, 2016.
[23] Joseph Redmon and Ali Farhadi. Yolo9000: better, faster, stronger. In
Proceedings of the IEEE conference on computer vision and pattern
recognition, pages 7263–7271, 2017.
[24] Joseph Redmon and Ali Farhadi. Yolov3: An incremental improve-
ment.arXiv preprint arXiv:1804.02767, 2018.
[25] AWS Robotics. Aws robomaker small house
world.https://github.com/aws-robotics/
aws-robomaker-small-house-world, 2020. Accessed:
2026-02-02.
[26] A Rosinol, A Gupta, M Abate, J Shi, and L Carlone. 3d dynamic
scene graphs: Actionable spatial perception with places, objects, and
humans. arxiv 2020.arXiv preprint arXiv:2002.06289, 2020.
[27] Antoni Rosinol, Marcus Abate, Yun Chang, and Luca Carlone.
Kimera: an open-source library for real-time metric-semantic localiza-
tion and mapping. In2020 IEEE international conference on robotics
and automation (ICRA), pages 1689–1696. IEEE, 2020.
[28] Oriane Sim ´eoni, Huy V V o, Maximilian Seitzer, Federico Baldas-
sarre, Maxime Oquab, Cijo Jose, Vasil Khalidov, Marc Szafraniec,
Seungeun Yi, Micha ¨el Ramamonjisoa, et al. Dinov3.arXiv preprint
arXiv:2508.10104, 2025.
[29] Stefanie Tellex, Thomas Kollar, Steven Dickerson, Matthew Walter,
Ashis Banerjee, Seth Teller, and Nicholas Roy. Understanding natural
language commands for robotic navigation and mobile manipulation.
InProceedings of the AAAI conference on artificial intelligence,
volume 25, pages 1507–1514, 2011.
[30] Pooja Viswanathan, David Meger, Tristram Southey, James J Little,
and Alan K Mackworth. Automated spatial-semantic modeling with
applications to place labeling and informed search. In2009 Canadian
conference on computer and robot vision, pages 284–291. IEEE, 2009.
[31] Wenshan Wu, Shaoguang Mao, Yadong Zhang, Yan Xia, Li Dong,
Lei Cui, and Furu Wei. Mind’s eye of llms: visualization-of-thought
elicits spatial reasoning in large language models.Advances in Neural
Information Processing Systems, 37:90277–90317, 2024.
[32] Hang Yin, Xiuwei Xu, Zhenyu Wu, Jie Zhou, and Jiwen Lu. Sg-
nav: Online 3d scene graph prompting for llm-based zero-shot object
navigation.Advances in neural information processing systems,
37:5285–5307, 2024.
[33] Youcai Zhang, Xinyu Huang, Jinyu Ma, Zhaoyang Li, Zhaochuan
Luo, Yanchun Xie, Yuzhuo Qin, Tong Luo, Yaqian Li, Shilong Liu,
et al. Recognize anything: A strong image tagging model. In
Proceedings of the IEEE/CVF Conference on Computer Vision and
Pattern Recognition, pages 1724–1732, 2024.
[34] Xueyan Zou, Jianwei Yang, Hao Zhang, Feng Li, Linjie Li, Jianfeng
Wang, Lijuan Wang, Jianfeng Gao, and Yong Jae Lee. Segment
everything everywhere all at once.Advances in neural information
processing systems, 36:19769–19782, 2023.