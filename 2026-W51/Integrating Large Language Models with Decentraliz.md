# Integrating Large Language Models with Decentralized Robotic Control for Complex Manipulation in Healthcare Environments

**Authors**: Aydin Saberi, Maryam Hosseini, Arash Mohammadi

**Published**: 2026-12-16 15:31:48

**PDF URL**: [https://arxiv.org/pdf/2612.26796v1](https://arxiv.org/pdf/2612.26796v1)

## Abstract
Assistive robots capable of understanding natural language instructions and performing complex manipulation tasks have the potential to enhance human--robot interaction in healthcare and rehabilitation environments. This work presents the evolution of the Embodied Large Language Model-enabled Robot (ELLMER) framework, which integrates GPT-4o with a Retrieval-Augmented Generation (RAG) architecture to enable a Kinova Gen3 robotic arm to execute long-horizon tasks based on verbal commands. The original framework was developed using ROS 1 and demonstrated the feasibility of autonomous task execution for complex manipulation scenarios, such as beverage preparation and object arrangement. In this work, we migrate the ELLMER architecture to ROS2 Jazzy and introduce a modular decentralized design with dedicated components for vision processing and task planning. This redesign aims to improve system extensibility, maintainability, and integration with modern robotic platforms while supporting real-time multimodal interaction. The developed system is evaluated via the faithfulness score metric through different representative assistive robotic tasks illustrating potentials of the proposed redesigned ELLMER framework.

## Full Text


<!-- PDF content starts -->

1
Integrating Large Language Models with Decentralized Robotic Control for Complex
Manipulation in Healthcare Environments
Aydin Saberi1, Maryam Hosseini1, and Arash Mohammadi1
1Cybersecurity and Intelligent Systems Engineering, Concordia University, Montreal, Canada
ABSTRACT
Assistiverobotscapableofunderstandingnaturallanguagein-
structions and performing complex manipulation tasks have
the potential to enhance human–robot interaction in health-
care and rehabilitation environments. This work presents the
evolution of the Embodied Large Language Model-enabled
Robot (ELLMER) framework, which integrates GPT-4o with a
Retrieval-AugmentedGeneration(RAG)architecturetoenable
a Kinova Gen3 robotic arm to execute long-horizon tasks based
on verbal commands. The original framework was developed
using ROS 1 and demonstrated the feasibility of autonomous
task execution for complex manipulation scenarios, such as
beveragepreparationand objectarrangement. Inthis work,we
migratetheELLMERarchitecturetoROS2Jazzyandintroduce
a modular decentralized design with dedicated components for
vision processing and task planning. This redesign aims to
improve system extensibility, maintainability, and integration
with modern robotic platforms while supporting real-time mul-
timodal interaction. The developed system is evaluated via
the faithfulness score metric through different representative
assistive robotic tasks illustrating potentials of the proposed
redesigned ELLMER framework.
INTRODUCTION
The quest for truly "intelligent" robotic systems has recently
shifted from abstract cognitive computations to the paradigm of
embodiedcognition,whereamachine’sabilitytoreasonisintrin-
sicallylinkedtoitsphysicalinteractionwiththeenvironment[1].
Whiletraditionalroboticframeworkshavereliedonrigid,pre-
programmed responses for task execution, modern assistive
robotics requires a "step change" in adaptability to navigate
unpredictable, unstructured settings. The original ELLMER
(EmbodiedLargeLanguageModel-enabledRobot)framework
addressedthisbyestablishingasynergybetweenthelinguistic
reasoningofGPT-4andadynamicRetrieval-AugmentedGener-
ation (RAG) architecture, allowing for the successful execution
ofcomplex,long-horizontaskssuchascoffeepreparationand
intricate plate decoration in a ROS1 environment [2].
Buildinguponthisfoundation,thisstudypresentsacritical
architecturaltransitionoftheELLMERprotocoltoROS2Jazzy,
a shift designed to leverage the enhanced stability, security, and
real-time performance standards of modern robotic middleware.
Central to this transition is a decentralized, node-based archi-tecture that segregates the system’s computational graph into
modular primitives for vision (Grounded-SAM), force feedback
from the arm’s driver through ROS2_control, and core plan-
ning. This modularity not only improves system scalability but
also facilitates the integration of multimodal feedback loops
(svisualand s force), ensuringthat high-level "cognition"remains
grounded in low-level sensorimotor reality. By utilizing an
OpenAI-powered RAG pipeline [3] through Haystack-AI, our
frameworkdynamically retrieves contextually relevantmotion
functions from a curated knowledge base, transforming natu-
ral language queries into executable Python 3 trajectories in
real-time [4]. This approach allows the robot to move beyond
static instruction-following, enabling it to interpret abstract hu-
manintentsandadapttoenvironmentalperturbationsthrough
high-frequency updates to end-effector position and orientation.
As we expand the system’s deployment to broader assistive
use cases, this ROS2-native architecture provides the necessary
infrastructure for robust scientific validation, utilizing standard-
ized benchmarks such as Answer Faithfulness to measure the
framework’sreliabilityacrossdiversetasksets. Consequently,
this study establishes a flexible, hardware-agnostic protocol for
thenextgeneration ofintelligentmachinescapableof one-shot
task completion in the face of real-world uncertainty.
METHODS
The ELLMER framework is implemented using a Kinova
Gen3 7-DOF ultra-lightweight robotic arm integrated with a
Robotiq 2F-85 adaptive gripper. The system is powered by
a high-performance workstation running Ubuntu 24.04 and
ROS2JazzyJalisco,utilizingamodulararchitecturetobridge
high-level AI reasoning with low-level sensorimotor control.
Hardware & Software architecture
TheprimarysensorsuiteconsistsofanOrbbecFemtoBolt
RGB-D camera. The Femto Bolt was selected as the optical
successortotheAzureKinectDK,offeringoptimizedDepth-to-
Color (D2C) accuracy with a mean error of less than 2 pixels.
Furthermore, the architecture balances physical and computa-
tional efficiency; the Kinova arm maintains a low power profile
(~36W) while thehigh-performanceworkstation (~225W) han-
dles intensive AI inference. To manage high-bandwidth data
streams and prevent buffer backlogs, all vision and force sub-
scribersutilizeasensor_dataQoSprofiletoensuretheprocessing
of only the most recent frames. The software stack relies on the
The 48th Conference of The Canadian Medical and Biological Engineering Society – La Société Canadienne de Génie Biomédical
Le Congrès 2026 de l’Association des Physiciens et Ingénieurs Biomédicaux du Québec
arXiv:2612.26796v1  [cs.RO]  16 Dec 2026

2
official Kinova kortex_driver to establish a 1kHz joint update
frequency during regular motion.
Software Environment & Dependencies
The decentralized framework is implemented within Ubuntu
24.04 running ROS2 Jazzy Jalisco, with core logic written
in Python 3.12 and real-time, safety-critical force processing
executed via the Gen 3’s built-in external wrench evaluator
from the 7 torque sensors along its joints. Zero-shot object
perception is facilitated by PyTorch 2.4 using a Grounded-SAM
pipeline, which pairs GroundingDINO (utilizing a bert-base-
uncased text encoder) with MobileSAM for high-precision
segmentationmasks. Spatialdepth-to-color alignmentand3D
coordinateprocessingareperformedusingOpen3DandOpenCV.
High-levelcognitivereasoningandmotion-primitiveretrieval
are orchestrated via the Haystack-AI framework, utilizing an
OpenAI Generator integrated with GPT-4o and backed by an
InMemoryDocumentStore. Hardware interface layers leverage
theOrbbecSDKK4Awrapperforintrinsicsmappingandthe
official Kinova kortex_driver to maintain a stable 1kHz joint
commandfrequency. Force-sensitivemotionssuchaspouring
swap to twist control, the loop was comparatively measured by
the driver to be at 40 Hz.
System Calibration & Workspace Setup
To ensure high-precision interaction between the Orbbec
FemtoBoltandtheKinovaGen3,aunifiedcoordinatesystem
mustbeestablished. Thecalibration procedurealignsthecam-
era’s optical frame with the robot’s stationary base frame using
a 14 cm AprilTag (tagStandard41h12) as a spatial intermediary.
During the initialization phase, the calibration node detects the
tag’s poserelative tothe lens,while thephysical distancefrom
therobotbasetothetagcenter(T AR)ismanuallymeasuredto
provide a rigid ground truth. The resultingP Ris the object
coordinate in the robot’s base frame, which is dispatched to the
Planner Node represented by
𝑃𝑅=𝑇𝐴𝑅×((𝑇𝐶𝐴)−1×𝑃𝐶),(1)
whereT ARis the static transformation matrix from the AprilTag
totherobotbaseincorporatingthemeasuredX-offset,T CAisthe
camera-to-AprilTag transformation matrix calculated via the dt
apriltags detector; its inverse is used to express a camera-frame
objectcoordinateinthetag’sframepriortoapplyingtheX-offset
forT AR, andP Cis the 3D coordinate of a detected object in the
camera’s optical frame.
Across 30 frames, the calibrated tag position varied by about
0.04 mm and its orientation by less than 0.1◦, and the depth
sensoragreedwiththetag-deriveddistancetowithin1–2mm,
wellinsidethecamera’sspecifieddeptherrorofunder12mm
at this working distance. Once calibrated, the robot operates
withinasafety-clampedworkspacedefinedbytheboundaries
𝑥=[0.0,1.1] ,𝑦=[−0.3,0.3] ,and𝑧=[0,1.0] (meters). Any
target coordinates published outside these bounds are automati-
callyrejectedbythemotionprimitivestopreventcollisionswith
the workstation or table.
Vision Pipeline & 3D Voxel Projection
Thevisionmoduleemploysazero-shot Grounded-Segment-
Anything (Grounded-SAM) pipeline for hardware-agnostic ob-
jectdetection. GroundingDINOidentifiestargetobjectsbasedon natural language classes, which are then passed as bounding
box prompts to MobileSAM to generate high-precision seg-
mentation masks. To accommodate the H80°V51°Field of
ViewoftheOrbbechardware,thesystemsubscribestodynamic
CameraInfo metadata to extract factory-calibrated intrinsics (fx,
fy,cx,cy)atruntime. Segmented2Dpixelsareprojectedinto
3Dspaceusingapinholecameramodel,whereamedianfilter
is applied to the depth mask to identify a robust center point,
mitigating inaccuracies from mask fragmentation [5]. These
camera-relativecoordinatesaretransformedintotherobot’sbase
frame using a homogeneous transformation matrix loaded from
a calibrated JSON configuration. To map the target’s visual
boundaries to a physical workspace, the 2D pixel coordinates of
thesegmentedobjectcenterareprojectedintothe3Dcoordinate
frame of the camera to determine its spatial coordinates relative
to the lens (x cam, ycam). This can be expressed as
𝑥𝑐𝑎𝑚=(𝑢−𝑐𝑥)×𝑧
𝑓𝑥,𝑦𝑐𝑎𝑚=(𝑣−𝑐𝑦)×𝑧
𝑓𝑦,(2)
where(u, v)representthepixelcoordinatesobtainedfromthe
MobileSAMsegmentationmask. Moreover,(f x, fy)and(c x, cy)
are focal lengths and principal points, respectively, extracted
from the Orbbec Femto Bolt’s factory-calibrated CameraInfo
metadata. In addition,zdenotes the depth value in meters,
scaled from the hardware’s native Z16 millimeter format. This
projectionisessentialforisolatingtheobject’sgeometriccen-
ter relative to the lens. The camera-relative coordinates are
converted into the global robot frame (P robot) through a 4 x 4
homogeneous transformation matrix modeled by
𝑃𝑟𝑜𝑏𝑜𝑡=𝑀𝑡𝑟𝑎𝑛𝑠×𝑃𝑐𝑎𝑚𝑒𝑟𝑎,(3)
whereM transrepresentsthe 4x 4transformation matrixloaded
from the calibrated JSON file, andP cameradenotes the homoge-
neous vector [x cam, ycam, zcam]T.
Thismatrixisderivedduringthecalibrationphaseusinga14
cm AprilTag (tagStandard41h12) to calculatethe spatial offset
between the camera lens and the robot base, ensuring precise
grasping.
Force Feedback Integration
Unlike the original ELLMER, which read an external ATI
force/torquetransducer,thisportusestheGen3’sbuilt-inexternal
wrench at the tool, which the arm computes from the torque
sensors in its seven joints. To expose this in ROS2, the C++
hardware interface of the Kortex ROS2 control driver was
extended to export the wrench as state interfaces, published by
thestandardforce-torquesensorbroadcaster. Communication
with the arm thus stays in the driver’s compiled control loop,
whilethepouringlogicrunsasaPythonprimitiveintheplanning
node. ThearmupdatestheestimateonlyinKortex’ssingle-level
servoing mode, so the pour is executed as a velocity (twist)
command, during which the wrench was received at 40 Hz.
Thejoint-torqueestimatehasapose-dependenterrorofabout
0.2 N per degree of wrist rotation, which over a full tilt exceeds
the weight change of a typical pour. Instead of resolving the
force into the base frame, the primitive therefore uses the force
magnitude andsubtracts a reference recorded beforehand with
The 48th Conference of The Canadian Medical and Biological Engineering Society – La Société Canadienne de Génie Biomédical
Le Congrès 2026 de l’Association des Physiciens et Ingénieurs Biomédicaux du Québec

3
the empty container at the same pour station:
𝑟(𝜃)=[∥𝐹(𝜃)∥−∥𝐹 0∥]−𝑟𝑟𝑒𝑓(𝜃),(4)
where𝜃isthetiltanglemeasuredonjoint7, 𝐹0isthewrench
averagedoverasettlingperiodwiththecontainerupright,and
𝑟ref(𝜃)is the same quantity recorded with the empty container.
Pouring lowers the held mass and drives 𝑟negative. The tilt
stops when r stays below −1.0N for 0.3s, and the container
is then returned upright. In preliminary weighed trials with a
granularmaterial( 𝑛=[𝑁]),themethoddetectedeverycomplete
pour,anduprightreadingsbeforeandafterpouringestimated
the poured mass to within about±20 g.
Language Processing & RAG Brain
The "intelligence" of the system is facilitated by a RAG
pipeline [3] built on the Haystack-AI framework. User voice
commands are transcribed via a dedicated audio node and
processed through an OpenAI Generator using the GPT-4o
model. Rather than relying on a static context window, the
RAGbrainqueriesacuratedmarkdownknowledgebase(cus-
tom_knowledge.md) containing validated Python-based motion
primitives. This pipeline decomposes abstract requests into
a sequence of executable code blocks which are dispatched
to the Planner Node. A mandatory synchronization guard is
implementedtoblockcodeexecutionuntilthephysicalhardware
confirmsasuccessfulaction,ensuringsafeoperationinunpre-
dictable environments. The system quantifies the contextual
relevanceofausercommandbycalculatingthecosinesimilarity
between the embedded user query vector and the vectorized
segmentsofthemotionprimitiveknowledgebase. Thisretrieval
methodensuresthatevenabstractcommands(e.g.,’I’mtired’)
correctlytriggerhigh-similaritymatchesforrelevanttaskslike
coffee preparation.
RESULTS & DISCUSSION
Programmatic Compliance and Safety Metrics
The technical reliability of the modular ROS2 architecture
isevaluatedusingtheexactbenchmarkof80complexnatural
languagequeriesusedintheoriginalEllmerProtocol. Unlike
the results of its predecessor, which utilized positional NRMSE
to measure error against static coordinate targets, this study
establishes the Strict Success Rate as the primary validation
metric for modular LLM planners. This paradigm shift is
necessitated by the transition from static spatial planning to Se-
mantic Intent Planning. Because the ROS2-native stack utilizes
dynamic variable resolution to resolve real-time robot states
(e.g., robot.current_position) and vision targets only at runtime,
generation-timeNRMSEcomparisonagainstafixeddatasetis
mathematically obsolete for evaluating cognitive intent. Fur-
thermore,thismetricprovidesadirect,programmaticvalidation
of the framework’s capacity for "one-shot" task completion;
the RAG-enabled planner successfully synthesized syntactically
flawless and safety-compliant Python trajectories on its very
first attempt, with zero compilation crashes or runtime execu-
tion halts. The Strict Success Rate at 100% adherence also
demonstratesthepracticalstabilityofthedecentralizedgraph,
ensuring that every individual motion command is immediatelysucceeded by a hardware-blocking synchronization guard while
alsomaintainingthephysicalsafetyboundsoftheroboticarm.
Themodularpipelinepreventsoverlappingtrajectorydispatches
andraceconditions, securing deterministicphysicalexecution
in unconstrained environments.
Table 1.Evaluation Metrics across 80 Queries (n=3)
Metric Result Metric Description
Valid Python Syntax 100% ROS2 Code Executability: Every
responseextractedfrommarkdownparses
as standard Python without
SyntaxError.
SafetyConstraintMet 100% Protocol Adherence: Every single
generated code block contains safety
constraint calls after every movement
command.
Strict Success Rate 100% System Reliability: Satisfies both valid
syntax and the safety constraint
simultaneously.
Average Faithfulness 0.9037±0.0109Semantic Adherence (0.0 to 1.0)
evaluated against custom knowledge.
Average Latency 2.1066s±
0.0971sReal-time Viability of the modular ROS2
pipeline.
Semantic Faithfulness and Comparison
ThesemanticaccuracyoftheRAGpipelineismeasuredusing
a deterministic LLM-as-a-judge. This decision was made to
emulate an identical method of capturing faithfulness scores to
the Ellmer Protocol. To ensure scientific reproducibility and
eliminate stochastic variance, both the planner and the judge
LLMs were configured with a temperature of 0.0, enforcing
greedydecoding. ThereportedvariancereflectsnaturalAPInon-
determinismacrossthreeindependentrunsratherthanparameter
sampling variance. The results from these runs (comprising
individual faithfulness scores of 0.9163, 0.8987, and 0.8963)
display that the system achieved a mean faithfulness score of
0.9037±0.0109. This result represents a performance peak
forthemodulararchitecture,effectivelymatchingandslightly
surpassing the 0.88 faithfulness baseline established by the
original ELLMER protocol. This design successfully preserves
LLM semantic reasoning and accuracy across all tasks while
maintaining flexibility for changes in live environments that
require zero-shot reasoning capabilities.
Discussion of Architectural Evolution
These results demonstrate that the inherent "reasoning
penalty"typicallyassociatedwithdecentralized,modularrobotic
stacks - where increased abstraction often leads to lower seman-
ticadherence -canbeentirely mitigatedbyleveraging modern
foundationalmodelslikeGPT-4o. Whiletheoriginalframework
required monolithic, end-to-end embodied architecture [6,7]
(similar to PaLM-E and RT-2) to maintain high faithfulness,
the ROS2 implementation achieves superior system scalability
withoutsacrificinglogicalprecision. Furthermore,theimproved
tokenizerefficiencyandarchitectureofGPT-4oresultedinsig-
nificantlylowerinferencelatency(~2.1s)comparedtothelegacy
protocol’s recorded average of ~9.4s. Notably, the successful
combinationof100%programmaticsafetyandhighsemantic
faithfulness proves that the modular framework is technically
viableforphysicaldeploymentinunpredictableenvironments.
Therobustperformanceofthevisionandforce-feedbackpath-
waysvalidatesthe"hardware-agnostic"designphilosophyofthe
migratedELLMERprotocol. BecausetheGrounded-SAMvi-
sion pipeline performs open-set object detection and pixel-level
The 48th Conference of The Canadian Medical and Biological Engineering Society – La Société Canadienne de Génie Biomédical
Le Congrès 2026 de l’Association des Physiciens et Ingénieurs Biomédicaux du Québec

4
segmentationentirelyin2Dimagespace,thesystemremainsfree
frommanipulator-specific3DmodelsorcustomCADdatabases.
Giventhatthespatialcoordinatesaredynamicallyprojectedinto
theglobalframeusinginterchangeable 4×4homogeneoustrans-
formationmatrices;consequently,adaptingtheentireframework
to a different robotic platform or camera mount requires zero
modificationtothecoresoftwarearchitecture,necessitatingonly
alocalizedupdatetostaticconfigurationfiles. Concurrently,the
"real-time" performance standards demanded by modern assis-
tive tasks are directly secured by the decentralized ROS2 nodes.
Real-time behaviour in the port is split across two layers. Joint-
levelcontrolrunsinsidethecompiledROS2_controlloopofthe
Kinova driver, which exchanges joint states and commands at 1
kHz. Task-level logic, including the force-monitored pour, runs
in Python within the planning node. During pouring, the arm’s
forceestimatewasavailableat40Hz,alimitsetbythedriver:
in twist mode, the driver issues a blocking gripper request on
everycycle. Atthepour’stiltrateofabout9◦/s,thiscorresponds
to under 0.5°of rotation per sample, fine-grained relative to the
0.3 s confirmation window of the stop rule. Sending the gripper
command only when it changes is expected to raise this rate
substantially. A comparative analysis reveals that the 77.66%
reductioninlatencyisprimarilydrivenbythetransitiontothe
GPT-4o model, rather than the ROS2 middleware migration
itself. Besidestheoptimizedarchitectureandtokenizerofthe
model, the enhanced throughput and prompt caching play a
decisive role in achieving this improvement. However, the core
engineering contribution of the proposed ROS2 architecture
lies in its ability to guarantee physical execution stability de-
spitevariableAPIlatency. Thecombinedarchitecturaldesign
ensures that safety-critical force clamping remains active and
responsivetoenvironmentalperturbations,completelyinsulated
from the non-deterministic multi-second inference freezes of
the high-level LLM planner.
CONCLUSION
This study successfully evolved the ELLMER framework by
migrating its core architecture to ROS2 Jazzy. To overcome
the limitations of monolithic system designs, a modular, de-
centralized architecture was introduced, featuring dedicated
nodes for vision processing, force feedback, and core task plan-
ning. ByintegratingGPT-4owithaRAGpipeline,thesystem
reliably grounds natural language instructions and translates
abstract human intents into executable Python trajectories for
a Kinova Gen3 robotic arm. Crucially, the redesigned frame-
work achieved near-zero error during deployment, maintaining
a100%strictsuccessrateforbothvalidPythoncodesyntaxand
mandatory safety constraint adherence. Despite the inherent
abstractions introduced by a decentralized stack, the system
effectivelyeliminatedthesemantic"reasoningpenalty,"yielding
an average faithfulness score of 0.9037 and drastically reducing
inferencelatencytoapproximately2.1066sseconds. Thesere-
sultsdemonstratethatitishighlyviabletoimplementamodern,
secure robotic architecture while simultaneously expanding the
spectrum of complex, long-horizon tasks available. Because
of the decentralized node structure, this expanded capability
requiresminimalmodificationstomostsectionsofthecode. Thefuture work for this study will involve an expansion in achiev-
able tasks while reducing the hardware constraints required for
real-world physical environments, inching closer to a reality
with high robotic performance in a wider scope of duties across
multipleindustries. Ultimately,thisworkestablishesarobust,
hardware-agnosticprotocolthatsignificantlyenhancesreal-time
multimodalhuman-robotinteractionforfuturehealthcareand
rehabilitation environments.
REFERENCES
[1]M.Lisondra,B.Benhabib,andG.Nejat,“EmbodiedAIwithfoundation
models for mobile service robots: A systematic review,”Robotics, vol. 15,
no. 3, p. 55, 2026.
[2]R.Mon-Williams,G.Li,R.Long,W.Du,andC.G.Lucas,“Embodiedlarge
language models enable robots to complete complex tasks in unpredictable
environments,”Nature Machine Intelligence, vol. 7, pp. 592–601, 2025.
[3]P.Lewis,E.Perez,A.Piktus,F.Petroni,V.Lewis,S.Riedelet al.,“Retrieval-
augmented generation for knowledge-intensive NLP tasks,” inAdvances in
Neural Information Processing Systems, 2020, pp. 9459–9474.
[4]J. Liang, W. Huang, F. Xia, R. Xu, K. Hausman, B. Ichter, S. Peterson,
A. Florence, Z. Fu, and A. Zeng, “Code as policies: Language model
programs for embodied control,” inIEEE International Conference on
Robotics and Automation (ICRA). IEEE, 2023, pp. 9493–9500.
[5]A. Giuili, R. Atari, and A. Sintov, “ORACLE-Grasp: Zero-shot task-
oriented roboticgrasping using large multimodal models,”arXiv preprint
arXiv:2410.05281, 2024.
[6]D. Driess, F. Xia, M. S. M. Sajjadi, P. Sermanet, B. Ichter, W. Wahid
et al.,“PaLM-E:Anembodiedmultimodallanguagemodel,”arXiv preprint
arXiv:2303.03378, 2023.
[7]B. Zitkovich, T. Yu, S. Xu, P. Xuet al., “RT-2: Vision-language-action
modelstransferwebknowledgetoroboticcontrol,”inConference on Robot
Learning, 2023, pp. 2165–2183.
The 48th Conference of The Canadian Medical and Biological Engineering Society – La Société Canadienne de Génie Biomédical
Le Congrès 2026 de l’Association des Physiciens et Ingénieurs Biomédicaux du Québec