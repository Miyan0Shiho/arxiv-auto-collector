# OrganizeIt: Compiling Generated Images into Tidy Tabletop Arrangements

**Authors**: Junshan Huang, Xiyu Ke, Jintong Li, Litao Liu, Duo Zhang, Jingjin Yu

**Published**: 2026-12-02 20:02:51

**PDF URL**: [https://arxiv.org/pdf/2612.04581v1](https://arxiv.org/pdf/2612.04581v1)

## Abstract
We present OrganizeIt, a framework that uses visual and commonsense priors for open-ended tabletop organization. Given an RGB-D observation of a cluttered scene and a brief instruction (e.g., "organize it"), a vision-language model (VLM) infers the intent as an object-wise organization plan, which an image generator renders as a tidy preview; OrganizeIt then carries out the arrangement. The preview, however, commits in pixels rather than in directly usable poses. A key insight we establish is that tidiness is a joint function of object-object spatial relationships and each object's individual placement and pose: registering objects independently recovers only the latter, and the uncoupled errors leave the depicted rows and alignments ragged. We parse the preview through two channels. The VLM channel compiles the depicted relational structure into an arrangement program with open metric parameters; the perception channel fills them by registering reconstructed meshes against the preview, supplying the spacings, offsets, and off-axis orientations language cannot state precisely. Evaluating the completed program derives all target poses jointly, so placements and relations hold by construction, and the same program drives execution. For validation, we build the OrganizeIt dataset: 1,000 human-verified messy-tidy pairs spanning 74 daily activities, 100 object categories, and 766 assets, with an open-ended pairwise evaluation protocol. Three independent VLM judges all directionally prefer OrganizeIt over SG-Bot on its own 90-scene benchmark, by at least 17.8 tidiness points, and a human study confirms these verdicts track human judgment. Across 1,000 scenes, the full system's tidiness win rate exceeds its loss rate against either single-channel ablation by at least 32.9 points, and real-robot trials in four tabletop domains demonstrate physical execution.

## Full Text


<!-- PDF content starts -->

OrganizeIt: Compiling Generated Images
into Tidy Tabletop Arrangements
Junshan Huang, Xiyu Ke, Jintong Li, Litao Liu, Duo Zhang, Jingjin Yu
Rutgers University
{junshan.huang, xiyu.ke, jintong.li, litao.liu, duo.zhang, jingjin.yu}@rutgers.edu
Input Scene Generated Goal PreviewVLM abstract structure
Perception metric valuesin_same_line(A,B,C)
… … 
spacing=1.5cm, rot=20 °
… … 
 Config.𝑸∗Goal
After Execution
OrganizeIt Dataset
 1000 messy -tidy pairs∙10scenarios∙74daily activities∙100 item categories∙7.45 items/scene
N=1000
Messy -Tidy pairsStudy Desk
(20%)
Kitchen
Countertop
(18%)
Living Room
(16%)
Dining Table (11%)Kid’s Table (9%)Bedroom Table (7%)Breakfast Bar (6%)Office Desk (5%)Reception Desk (4%)Tea Station (4%)
“Organize it”
 1.Inferuser’s intent 
based on the input 
scene, plan organization.
2.Edit the image to
organize the scene
according tothe plan.
A B C𝟏.𝟓cm
𝟐𝟎°“Execute”
 Complementary Two-Level Grounding
Figure1:Upper:OrganizeItturnsahigh-levelrequestintorobotexecutionbyfirstgeneratingatidygoalimage,thencompiling
it into an executable target configurationQ∗: a VLM reads relational structure from the goal image, while perception grounds
its metric parameters against the real scene. Lower: theOrganizeItdataset. 1,000 human-verified messy–tidy pairs spanning
10 scenario types, 74 daily activities, and 100 object categories, averaging 7.45 objects per scene. Each example pairs a tidy
scene (green check) with a messy scene built from the same objects (red cross); the ring chart shows the scenario distribution.
Abstract
We presentOrganizeIt, a framework that uses visual and
commonsense priors for open-ended tabletop organization.
Given an RGB-D observation of a cluttered scene and a
briefinstruction(e.g.,“organizeit”),avision–languagemodel
(VLM) infers the intent as an object-wise organization plan,
which an image generator renders as a tidy preview;Orga-
nizeItthen carries out the arrangement. The preview, how-
ever, commits in pixels rather than in directly usable poses.
A key insight we establish is that tidiness is a joint function
of object–object spatial relationships and each object’s indi-
vidualplacementandpose:registeringobjectsindependently
recovers only the latter, and the uncoupled errors leave the
depicted rows and alignments ragged. We parse the preview
through two channels. The VLM channel compiles the de-
picted relational structure into an arrangement program with
open metric parameters; the perception channel fills them by
registeringreconstructedmeshesagainstthepreview,supply-
ing the spacings, offsets, and off-axis orientations language
cannot state precisely. Evaluating the completed program de-
rivesalltargetposesjointly,soplacementsandrelationshold
by construction, and the same program drives execution. For
validation, we build theOrganizeItdataset: 1,000 human-
verified messy–tidy pairs spanning 74 daily activities, 100
object categories, and 766 assets, with an open-ended pair-wise evaluation protocol. Three independent VLM judges all
directionally preferOrganizeItover SG-Bot on its own 90-
scenebenchmark,byatleast17.8tidinesspoints,andahuman
study confirms these verdicts track human judgment. Across
1,000 scenes, the full system’s tidiness win rate exceeds its
lossrateagainsteithersingle-channelablationbyatleast32.9
points, and real-robot trials in four tabletop domains demon-
strate physical execution.
1 Introduction
Presented with a messy scene, a capable household robot
should readily execute a request as simple as “organize it.”
Yet such a request gives neither a target arrangement struc-
ture nor object-level placement constraints: what counts as
acceptabledependsontheactivity,theobjects,andtheuser’s
intent,noneofitstatedverbatim.Therobotmustturnanun-
derspecifiedinstructionintoaconcretemulti-objectgoaland
realize it precisely. Existing methods make goals executable
through pre-specified relations, learned layout priors, or di-
rect pose prediction (Liu et al. 2022b,a; Zhai et al. 2024;
Xuetal.2025).Open-endedrequestsaddanadditionalchal-
lenge:asystemmustfirstdecidewhatthetargetsceneshould
be.Imagegenerationoffersanaturalbridge(Kapelyukh,Vo-
arXiv:2612.04581v1  [cs.RO]  2 Dec 2026

sylius, and Johns 2023; Mendez et al. 2024; Chen et al.
2025a),renderingoneconcretetidyalternativethatcommits
togrouping,alignment,spacing,andorientation.Suchanim-
age,however,commitsinpixelsratherthanposesandcarries
perspective and other inaccuracies: it shows what the result
should look like, not where each real object should go.
Thedifficultyrunsdeeperthangeometricimperfection.A
key insight we establish is thattidiness is a joint function
ofobject–objectspatialrelationshipsandeachobject’sindi-
vidual placement and pose: a scene reads as tidy only when
bothholdatonce,soneithersufficesalone.Ifseveralpensare
depicted as an evenly spaced row, registering each indepen-
dentlyattendsonlytoindividualplacement:everypenlands
near its counterpart, yet the row comes out ragged because
the errors are uncoupled. A VLM has the complementary
limitation: it recognizes the row and its shared orientation,
but not the exact spacing, offset, or off-axis angle execution
requires. A generated goal thus holds two layers:relational
structure, recovered by semantic reasoning, andmetric in-
stantiation,whichrequiresgeometricmeasurement;tidiness
emerges only when the two are resolved together.
OrganizeIttreats a generated goal not as an image to
imitate but as a program to compile (Figure 1). Given an
RGB-D observation and an instruction, a VLM produces an
object-wiseorganizationplanthatanimagegeneratorrenders
as a tidy preview. A dual-channel compiler then reads it:
the VLM channel compiles the depicted relational structure
into an arrangement program with metric parameters left
open; the perception channel fills them by registering the
real objects against the preview at true scale. Evaluating the
completed program derives all target poses jointly, so the
declaredrelationsholdbyconstructionratherthanemerging
from independent estimates. The same program then serves
as a persistent contract for relation-preserving refinement,
execution planning, and post-execution repair.
This paper makes three main contributions.
•We identify tidiness as a joint function of object–object
spatialrelationsandindividualobjectplacement,andac-
cordinglycastthegroundingofgeneratedvisualgoalsas
compilation,introducingadual-channelcompiler:aVLM
extractsrelationalstructureintoanarrangementprogram,
while perception resolves its open metric parameters, so
evaluating it yields jointly constrained target poses.
•WedevelopOrganizeIt,anend-to-endsystemappliedto
zero-shot tabletop organization requiring no pre-existing
CAD models: from a single RGB-D observation and an
underspecifiedinstruction,itgeneratesaninspectablepre-
view,compiles itinto arelation-preserving arrangement,
and executes that arrangement on a real robot. The per-
sistent program supports metric grounding, refinement,
dependency-aware execution, and repair.
•We introduce theOrganizeItdataset and benchmark:
1,000 human-verified messy–tidy pairs across 74 daily
activities, 100 object categories, and 766 assets, with a
human-validated open-ended pairwise protocol.
Against SG-Bot (Zhai et al. 2024) on its own 90-scene
benchmark, three independent VLM judges all directionally
preferOrganizeIton both tidiness and user intent, withtidinessmarginsofatleast17.8points.On1,000benchmark
scenes,itstidinesswinrateexceedsitslossrateagainsteither
single-channelvariantbyatleast32.9points.Ahumanstudy
validatestheprotocol:theprimaryVLMjudgeisstatistically
equivalenttoahumanrater,andalltwelvejudges,humanand
VLM,placeOrganizeItaboveeverybaselineandbelowthe
human-authoredoracle.Real-robottrialsacrossfourtabletop
domains confirm end-to-end execution.
2 Related Work
GenerativemodelsasgoalspecificationGenerativemod-
elsincreasinglyspecifyrobotgoalsinimageorvideospace.
Prior work recovers object-level targets from a generated
goal image by matching, pose estimation, or 3D registra-
tion (Kapelyukh, Vosylius, and Johns 2023; Mendez et al.
2024; Jin et al. 2025; Chen et al. 2025a; Wang et al. 2026),
rendersandscoresimaginedarrangementsinareconstructed
3Dscene(Kapelyukhetal.2024),generatesvisualsubgoals
for goal-conditioned control (Black et al. 2024; Liu et al.
2026),orturnsvideoplansintoactionsviainversedynamics
orpolicies(Duetal.2023;Ajayetal.2023;Duetal.2024).
Thesemakegeneratedstatesactionable,buttheirexecutable
representations are local transformations or ordered plans,
which leave the joint structure of a complete arrangement
implicit.OrganizeItinstead reads one image as a speci-
fication of the whole arrangement, compiling its relational
structure into a program that perception grounds.
SemanticrearrangementpriorsSemanticrearrangement
needs priors to infer desirable configurations from under-
specified goals. Prior work learns layout distributions from
task-specific data (Liu et al. 2022b,a; Zeng et al. 2024; Wei
et al. 2023), inherits commonsense priors from image gen-
erators (Kapelyukh, Vosylius, and Johns 2023), LLMs (Wu
etal.2023),andVLMs(Chenetal.2025b),encodesstructure
through relation graphs or programs (Zhai et al. 2024; Xu
etal.2025;Dingetal.2023),orsearchesarrangementsunder
geometric or learned tidiness objectives (Chang et al. 2024;
Keeetal.2025).Embodiedtidyingbenchmarksencodesim-
ilarcommonsensepriors(Kantetal.2022;Sarchetal.2022),
andLLMsandVLMscanwriteexecutableplansorprograms
directly(Ahnetal.2022;Liangetal.2023;Singhetal.2023;
Huang et al. 2023), thoughOrganizeIt’s program declares
thegoalarrangementratherthantheactionsequence.Orga-
nizeItcombines two priors: a VLM resolves the instruction
into an object-wise organization plan, supplying semantic
structure, and an image generator instantiates that plan as a
tidy arrangement, supplying fine-grained metric cues.
Evaluating tidinessPrior work evaluates tidiness using
target-matching metrics (Zhai et al. 2024; Hu et al. 2025),
predefined semantic or physical constraints (Liu et al.
2022b,a; Chang et al. 2024), human judgments and task-
specificchecks(Kapelyukh,Vosylius,andJohns2023;Zeng
et al. 2024; Xu et al. 2025), or learned discriminators (Kee
etal.2025).Automatedmeasuresscalebutencoderestricted
notions of organization; human judgments admit multiple
valid organizations at higher cost. VLMs now serve as scal-
able judges (Zhang et al. 2023), and pairwise comparison
suits open-ended organization, needing neither a reference

1. Visual Goal Generation
“Organize it. ”
Input Scene2. Compile and Execute the Generated Goal
Generated Goal Image
User-Inspectable
Structure ExtractionDSL
Grammar
RGB
Depth
Image Generator
Plan at Object Level
Objects
Plan
•plate at the front center,
•fork to its left with the 
handle facing the diner,
•cup at the upper right,
•É É 
123Input Scene
(Labeled)
VLM
VLM
1
2
3forkorange_plate
blue_cupMetric GroundingGoal Object ID Goal Object Pose Grounding
Registered
Goal Poses
DAMv3
Pose Scale Search (RGBTrack)
Generated Goal
(Unlabeled)
Evaluate & Refine
9 cm12 cm
10 cm!!"#$%&'()*+,ExecutionObject Inventory  via Scene Parsing (SAM3, RecGen)
IDs ·Masks
Metric Meshes ·Current Poses
3
2
1fork
2 plate
1 cup
3 Execute Repair
 Final ResultId Relation Entities Arguments
1table_xy x: , y:
2 anchor: , axis:
3x_offset anchor: , offset:
4xy_offset anchor: , x: , , y:
5 : , :3seed
‘x’ 11
2
12
1
123seed
1
1 seed
1 seed seed
1 ‘any’ 2 ‘vertical’ 3Arrangement Program Skeleton *-"" . '() *+",
3
1 2in_same_line
align_axis
Id Relation Entities Arguments
1table_xy x: , y:
2 anchor: , axis:
3x_offset anchor: , offset:
4xy_offset anchor: , x: , y:
5 :          ,   : , :Complete Arrangement Program
3‘x’ 11
2
12
1
1231
1
1
2 ‘vertical’*- " . '() *+,
/012 /034
5/0/6
/032 /03/
1/7 3/7in_same_line
align_axis
Initial ResultFigure 2: Overview ofOrganizeIt. Given a cluttered RGB-D observation and a high-level instruction, a VLM produces an
object-wise organization plan, which an image generator renders as a tidy preview. The real scene provides an authoritative
inventory of object identities and geometry. A dual-channel compiler extracts relational structure with a VLM and grounds
metricparametersthroughperception;thecompletedprogramisrefinedintocollision-freetargetsthatdrivedependency-aware
execution and post-execution repair.
nor an absolute scale, though such judges can be order-
sensitive (Chen et al. 2025c; Zheng et al. 2023; Wang et al.
2024). We therefore collect bidirectional pairwise VLM
judgments on post-execution images for tidiness and user-
intent alignment, validated against human raters.
3 Method
3.1 Overview and Problem Setup
We study messy scene organization from a single calibrated
RGB-D observation and a high-level instruction. The scene
contains objectsO={o 1, . . . , o N}, and the system must
ground a target configurationQ∗= (q∗
1, . . . , q∗
N), then find
a feasible pick-and-place sequence realizing it. An ordinary
placement leaves an object upright on a support surface, so
weparameterizeitbyaSE(2)poseq i= (x i, yi, ψi)withψ i
the yaw in the table frame; height is fixed by the table or a
declaredsupportrelationtogetherwiththereconstructedge-
ometry.Perceptionestimatesfull6-DoFposes,soadepicted
non-planar reorientation retains its complete orientation.
Figure 2 summarizes the system. Stage 1 converts the ob-
servation and instruction into an inspectable tidy preview,
thegoal image(§3.2). Stage 2 is a dual-channel compiler: a
VLM compiles the depicted relational structure into an ar-
rangement program with metric values left open (§3.3), and
perceptiongroundsthemfromthegoalimageandrealobject
geometry (§3.4). Registered poses are therefore measure-
ments, not independent targets: the program decides which
enterthearrangementandderivesthecoupledposes.There-sultisrefinedforfeasibility,orderedbyadependency-aware
planner, and executed (§3.5).
The real scene is parsed once: we segment the obser-
vation (Carion et al. 2025), register every detected object
as a persistent entity, and reconstruct a complete mesh for
each (Zadaianchuk et al. 2026), which the calibrated depth
places at metric scale and current pose. This parse supplies
the inventory and geometry used downstream. All system-
internal VLM calls use GPT-5.5, and all goal images are
generated by GPT-Image-2.
3.2 Scene-Aware Goal Generation
Theinstructionrangesfromageneric“organizeit”toatask-
specificdescriptionsupplyingadditionalcontext,e.g.,which
sideofthetabletheuserwillsitat.Itneverspecifiesobject-
level poses or placement constraints.
A single VLM call infers the scene context and drafts an
object-wise organization plan assigning each object a func-
tional role and a coarse placement in natural language, for
example “place the teapot at the upper right, with its spout
towardthemug.”Passingtheobservationandthisplantoan
image generator yields a tidied version of the same scene.
The plan separates semantic organization from rendering:
the VLM decides what the arrangement accomplishes, the
generator commits it to a concrete layout.
Inourevaluationthefirstgeneratedimageisuseddirectly;
interactively, the user may request edits until satisfied. The
acceptedimageisthesolerepresentationofthetidyingintent

consumed by Stage 2.
3.3 Arrangement Structure Extraction
The language.We introduce a domain-specific language
(DSL) for the depicted structure. An arrangement program
isP= (S, θ): the skeletonSis an ordered list of relation
declarations,eachnamingarelationtype,itsentities,anop-
tionalanchor,anddiscretearguments;θholdsthecontinuous
fields they expose. Extraction fixesSand leavesθopen.
Declarationorderispartofthesemantics:anyanchorare-
lationreadsmusthavebeenwrittenearlier,inducingadefine-
before-use dependency. Each relation declares its write-
set over(o i.x, o i.y, oi.ψ):in_holderwrites all three,
whereason_top_ofwrites only the support relation that
fixes height, leaving a stacked object’s planar variables to
other declarations. Every scalar pose variable is written ex-
actly once, so a pose may be assembled from several re-
lations but never overwritten, making inventory coverage,
define-before-use,andwriteconflictsstaticallycheckable.A
deterministicevaluatorEval(S, θ)unrollsthedeclarationsin
order into a complete target configuration. Table 1 summa-
rizes the minimal relation vocabulary.
Program synthesis.A VLM synthesizes the program in
one pass from two images: the real scene with numbered
segmentationmasks,whichbindsprogramvariablestoenti-
ties, and the unlabeled goal image. The prompt supplies the
grammar and an inventory contract: a well-formed program
over exactly the registered inventory. Hallucinated objects
are ignored; objects missing from the goal image are com-
pleted from the depicted structure or commonsense, so a
three-penrowmayextendtoallsixregisteredpens.Because
many programs evaluate to similar poses, we bias synthesis
towardhigher-orderrelationsratherthanequivalentchainsof
pairwise offsets: a shared-line and even-spacing declaration
keepsarowarowwhenitsvalueschange,whereasanoffset
chaindoesnot.TheVLMmayalsoemitprovisionalnumeric
seeds, which serve only the layout render of §3.4 and are
later overwritten by grounding.
3.4 Metric Grounding: The Program Parameters
Reference-maskassignment.Segmentingthegoalimage
yields candidate masks, possibly duplicated, merged, dis-
torted, or hallucinated. To guide assignment we produce a
top-down layout render of the program, with every mesh at
its seeded pose and scale, so the render carries the authori-
tativeinventorywhileroughlyfollowingthedepictedlayout.
A VLM then assigns one reference mask per entity using
layoutandcategorycues;entitiesmayshareamask,unused
masks are discarded, and the program rather than the regis-
tration separates entities sharing one. The mask defines the
pose-detection region; the VLM supplies no metric value.
Parameterfilling.Thegoalimagehasnomeasureddepth.
Weestimatemonoculardepth(Linetal.2025)andrectifyit
againsttheworldtableplane,givingapseudo-RGB-Dobser-
vationinthetableframe.Eachmeshisregisteredtoitwithin
itsreferencemask;becausethatdepthisonlyapproximately
metricandgenerationcandistortapparentscale,registrationRelation Writes Arguments
table_x/yo.xand/oro.yposition
x/y_offset_fromo.xand/oro.yoffset
in_same_lineo.xoro.yaxis
evenly_spacedo.xoro.yaxis, order,
spacing, mode
in_holdero.x,o.y,o.ψ—
align_axiso.ψhori., vert., custom, any
on_top_ofsupport relation —
Table 1: The relation vocabulary.odenotes a con-
strained object. The third column lists each relation’s
arguments; discrete arguments belong toS, continu-
ous ones toθ. Declared write-sets make single assign-
ment statically checkable.evenly_spacedabbreviates
evenly_spaced_from_anchor. Full semantics are
given in Appendix B.
searchesjointlyoverscaleandpose(GuoandYu2025;Wen
et al. 2024), refined by render-and-compare.
A registration is a measurement, not a target: traversing
the ordered program, perception fills only its open fields,
and each declaration either measures a value from the rele-
vantregisteredposeorderiveswhatitwritesfromanearlier
anchor.IfAisanchoredonthetableandBsharesA’sy,the
shared-linedeclarationsetsB.y=A.yandonlyB.xcomes
fromB’sregistration;offsets,spacings,andcustom(off-axis)
orientationsfollowanalogously(AppendixC).Writing ˆθfor
thefilledparameters,Eval(S, ˆθ)thenproducesQ∗:theeval-
uator never corrects poses independently, so every declared
relation holds exactly.
3.5 Refinement and Execution
The evaluated configuration may still collide or extend be-
yond the table, since the generated viewpoint and geometry
are imperfect. We resolve these by refining onlyθwhile
keepingSfixed,sothedeclaredrelationsarepreserved.Col-
lisionchecksusetworepresentations:reconstructedmeshes,
completebutapproximate,andobservedpartialpointclouds
transformedtothecandidatetargets,sensor-groundedbutin-
complete. The final layout must be collision-free underboth
and within the table boundary, yielding one rigid transfor-
mation per entity (Appendix D).
Following prior work (Zhang, Huang, and Yu 2026), we
order the moves with a dependency graph in which an edge
(i, j)meansicannotmovebeforejishandled:jrestsonor
overhangsi, occupies its goal region, or is its goal support.
Depth-first search with backtracking finds an executable se-
quenceofgoalandbuffermoves(AppendixE):objectswith
no outgoing edge move directly, and a cycle is broken by
relocating one movable blocker to a buffer pose.
Planar targets are executed by top-down transport, while
non-planar reorientation andin_holderinsertion are
routed to dedicated manipulation skills (Appendix F). The
program remains available afterwards: we re-perceive the
scene, evaluate each declared relation, and re-place affected
objectswhenaresidualexceedsitsthreshold,sotheprogram

thatderivedthetargetsalsospecifiesverificationandrepair.
4OrganizeItDataset
Toevaluatetabletoporganizationundernaturaluserinstruc-
tions,weconstructtheOrganizeItdataset(Figure1):1,000
human-verifiedmessy–tidyscenepairsgroundedin74daily
activities across 10 scenario types (e.g., office desk, dining
table, kitchen countertop), with 4 to 13 objects per scene
(7.45 on average). Each sample provides a physically stable
messyscene,ahuman-authoredtidygoalconfiguration,and
a task prompt that conveys the task context and the user’s
seating position but never specifies where objects go. With
the protocol of §5.1, it is the benchmark for most of our
experiments;itsper-objectannotationsalsosupporttraining.
Weconstructitinfourstages:VLM-basedproposalofac-
tivitiesandtemplates,humancurationwithDSLannotation,
scene instantiation, and verification.
The library is seeded with household and tabletop ob-
jectsfromRoboTwin(Muetal.2025),GoogleScannedOb-
jects(Downsetal.2022),andSG-Bot(Zhaietal.2024),and
extended with assets from Objaverse (Deitke et al. 2023),
Lightwheel(Lightwheel2025),NutritionVerse-3D(Taietal.
2023),andSketchfabwhenanactivityneedsnewcategories.
Its 766 assets are organized manually into 100 everyday ob-
jectcategorieswhosememberssharefunctionandplacement
semantics and are interchangeable during instantiation.
The dataset is organized hierarchically. A scenario is a
common household surface such as a nightstand; it contains
dailyactivities,concretesituationswithashortnarrativesuch
astakingmedicinebeforesleep;andeachactivityisrealized
by templates that pair a situational prompt with an object
listfixingthecategoriesandtheircounts.From15candidate
scenarios, a VLM proposes 8 activities per scenario and 8
templates per activity, yielding 960 candidate templates.
We curate these manually, retaining the 100 templates
(covering 74 activities) that plausibly occur in daily life and
mergingoverlappingorrarescenariosinto10scenariotypes.
EachretainedtemplateisannotatedwiththeDSLof§3.3to
form a tidy template; these annotations serve only instanti-
ation and evaluation, and no layout information is exposed
to any evaluated method. We also verify manually that no
prompt specifies placement, while every prompt still pro-
vides enough context to infer a reasonable arrangement.
Eachtidytemplateisinstantiatedinto10tidyscenes,1,000
in total, differing in object appearance, as assets are drawn
interchangeably within a category; in table texture; and in
placement,byperturbingtheDSLparameterswithinadmis-
sible ranges. From each we derive a messy scene with the
same objects: each is dropped from above onto a random
unoccupiedtableregionandsettlesundersimulatedphysics,
producing physically plausible clutter.
Everyscenemustpassverification.Automaticverification
requires each object stable before and after simulator reload
andatleast60%visibletothecamera.Amanualpassdiscards
implausible poses and confirms each object is identifiable
from its visible portion. Failed scenes are resampled.5 Experiments
Our experiments address five questions. DoesOrganizeIt
beat a strong rearrangement baseline under that baseline’s
ownconditions(§5.2)?Isthedual-channelreadingofthegoal
imagenecessary(§5.3)?Doesexplicitplanningimprovegoal
generation over directly prompting the image-editing model
(§5.4)? Can VLM judging be trusted here (§5.5)? And does
the system transfer to a real robot (§5.6)?
5.1 Evaluation Protocol
Tidinessadmitsnouniquegroundtruth:aclutteredtablecan
be organized into many equally tidy configurations. Prior
workoftendesignatesonereferencearrangementandreports
per-objectdisplacementerroragainstit(Zhaietal.2024;Liu
et al. 2022b), which penalizes every valid alternative and
measures agreement with one annotator rather than quality.
Wethereforeevaluateopen-endedly,comparingtwosystems
on one scene without a privileged reference.
Eachcomparisonpresentsoneimageofeachsystem’sfinal
post-execution scene, rendered in the same simulator from
thesamecamera.Thejudgepicksthebetterresultordeclares
atieontwocriteria:tidiness,whicharrangementistidier,and
userintent,whichbetterservesthetaskcontextintheprompt.
Every pair is judged twice, the second round swapping the
presentationorder.Awinorlossiscountedwhenbothrounds
agree, or when one returns that verdict and the other a tie;
verdicts that flip are reported as inconsistent. This removes
positional bias and exposes judge uncertainty rather than
hidingit;inconsistentverdictsconcentrateonpairsofsimilar
quality, and we report them in full.
ThejudgesareVLMs:§5.2usesthreeVLMjudges—GPT-
5.5, Claude Opus 4.8, and Gemini 3.1 Pro—whereas §5.3
uses GPT-5.5 alone. Although GPT-5.5 is also used within
our system, it judges only the post-execution observations,
rendered identically for all methods. The other two judges
agree with it on the direction of every comparison, and §5.5
furthershowsthattheVLM-judgingprotocolcloselyagrees
with human raters.
5.2 Head-to-Head Comparison with SG-Bot
We first compare against the available strong baseline, SG-
Bot (Zhai et al. 2024), on its own benchmark of 90 scenes
(baseline selection: Appendix A.1). SG-Bot takes a scene
relationgraphasitsnativeinput,andoursystemreceivesthe
same graph verbatim as its instruction; the graph specifies
placement-levelstructureoursnormallyoperateswithout,so
supplying it lets SG-Bot compete with its full native input.
Both configurations are executed by SG-Bot’s own teleport
procedure and rendered by the same pipeline, so preference
can only come from the arrangement itself.
Our system wins under every judge and on both criteria
(Table 2, Figure 3): tidiness win rates run 47.8% to 52.2%
against losses of 28.9% to 34.4%, and on user intent, the
largestgapisGPT-5.5’s57.8%versus13.3%.Allthreejudges
agreeonthedirectionofeverycomparison,makingthecon-
clusion robust to the choice of judge.

Tidiness User Intent
Judge Win Loss Tie Inc. Win Loss Tie Inc.
GPT-5.552.231.1 0.0 16.757.813.3 0.0 28.9
Claude Opus 4.847.828.9 5.6 17.846.727.8 12.2 13.3
Gemini 3.1 Pro52.234.4 10.0 3.345.634.4 1.1 18.9
Table 2: Head-to-head comparison with SG-Bot on its own
benchmark(90scenes).Win/Lossarefromoursystem’sper-
spective.Inc.denotesinconsistentverdicts,whichflipunder
A/B order swap. All values are percentages.
Ours SG-Bot
 Messy
Figure 3: Qualitative comparison with SG-Bot. Red dashed
boxesmarkimpreciseplacementsbySG-Bot,andgreensolid
boxes the corresponding regions in our results.
5.3 Main Results onOrganizeIt
Weevaluateonall1,000scenesofOrganizeIt.Eachsystem
receivesthemessyobservationandthetaskprompt;anideal-
izedpick-and-placeexecutorrealizesitstargetconfiguration
stepbystepinsimulation.Wecompareourswiththreeabla-
tionsandanoracle.Perception-onlyremovesVLMstructure
extraction,registeringeachobjectagainstthegoalimagein-
dependentlywithnoprogramconstrainingthetargets,though
itretainsthereference-maskassociationof§3.4forfairness.
VLMw/goalremovestheperceptionchannel.VLMw/ogoal
removes the goal image too, writing the program from the
messy observation and the organization plan. Both VLM
variants share an enhanced DSL prompt supplying true ob-
ject dimensions and a numeric delta-angle field, since they
must otherwise state every metric value themselves.Refer-
ence goal, the human-authored tidy configuration from the
OrganizeItdataset, serves as an oracle. One goal image is
generated per scene and shared across variants.
The three ablations correspond to the dual-channel claim
of §3.1, and ours beats each on both criteria (Table 3; ex-
amples in Appendix A.2).Perception-onlyindependently
groundseachobjectfromthesamegoalimageandisbeaten
56.6% to 17.7% on tidiness. Its individually small but un-
−10 −5 0 5Δ agreement vs. human ceiling (pt)H6H5H4H3H2H1Gemma-4-12BQwen3.6-27BSonnet 5Opus 4.8Gemini 3.1 ProGPT-5.5
±5 ptequivalent to a human raterFigure4:Eachjudge’sagreementwithour6humanratersmi-
nustheraters’agreementamongthemselves(90%bootstrap
CIs,100scenes).Ajudgeisequivalentwhenitsintervallies
inside the±5pt margin (circled): GPT-5.5, Gemini 3.1 Pro,
and Qwen3.6-27B qualify; four of six humans do not.
Tidiness User Intent
Comparison Win Loss Tie Inc. Win Loss Tie Inc.
vs. Perception-only56.617.7 6.0 19.743.522.1 11.8 22.6
vs. VLM w/ goal52.920.0 1.6 25.547.021.4 1.8 29.8
vs. VLM w/o goal59.820.1 0.5 19.647.825.1 0.4 26.7
vs. Reference goal 23.660.40.2 15.8 32.546.60.5 20.4
VLM w/ goal vs.
VLM w/o goal42.733.0 1.6 22.7 30.537.64.0 27.9
Table3:PairwiseVLM-judgeresultson1,000scenes.Rows
1–4 compare ours with each ablated baseline; the last com-
pares VLMs with and without the goal image. Win/Loss
refer to the first-named system; Inc. denotes inconsistency.
All values are percentages.
couplederrorsdegraderelationaltidinessaspredicted;itstie
rates are the table’s highest (6.0%, 11.8%) as independent
grounding often lands near tidy.VLM w/ goalinstantiates
thesameprogramclassbyestimationbutisbeaten52.9%to
20.0%, showing metric values must come from perception.
VLM w/o goalnever imagines a goal and is beaten by the
largestmargin,59.8%to20.1%.Userintentshowsthesame
pattern:winsat43.5%–47.8%versuslossesat21.4%–25.1%
across all three baselines.
Thelastrowexaminesthegoalimageinisolation.VLMw/
goalbeatsVLM w/o goalon tidiness (42.7% versus 33.0%)
but loses on user intent (30.5% versus 37.6%): naive condi-
tioningrecoverslittleoftheimage’svalueandcanevenhurt.
Read through our two channels, the same image beatsVLM
w/o goalby 39.7 points on tidiness, so extraction, not the
image alone, is what turns that information into results.
The oracle row calibrates the remaining headroom.
Against the human-authored reference we win 23.6% and
lose60.4%ontidiness,sohumanlayoutsremainclearlybet-
ter, while on user intent the gap narrows to 32.5% versus
46.6%. The system trails human taste in geometric polish
but is competitive in reading what a scene is for.

Messy Goal w/oPlan Goal w/Plan
Figure5:Directgeneration(w/oPlan)vs.ourplan-then-edit
pipeline(w/Plan):eachrowshowsaninitialclutteredscene
(left) and the goal image each variant generates.
5.4 Plan-before-Edit Ablation
InStage1aVLMproducesanobject-wiseorganizationplan
that an image-editing model (GPT-Image-2) renders as the
goalimage.Totestwhetherthisstepisnecessary,weprompt
the same model directly to tidy the scene, controlling the
prompts so both variants receive the same information. Un-
der the protocol of §5.1, planning wins decisively (51% vs.
22%ontidiness,85%vs.5%onuserintent;AppendixA.3).
Figure5suggestswhy:withoutaplantheeditingmodelmust
resolve intent, spatial reasoning, and rendering in one pass,
anditsacrificesthefirsttwoforthelast,droppingordeform-
ingobjects(collapsedlaptop,row1)anddriftingtowardlocal
adjustments rather than intent-consistent regrouping (fruits
leftofftheplate,row3).Decouplingwhattodofromhowit
lookslets each model work within its competence.
5.5 Human Validation of the Protocol
We validate the VLM verdicts against human judgment on
100 representative main-experiment scenes (of 1,000). Six
humans and six VLM judges rate the same pairs double-
blind under the bidirectional tidiness protocol.
On comparisons where both raters commit to a winner,
agreement is83.0%across the15human–human pairs and
79.9%acrossthe36human–VLMpairs(κ=0.64/0.57).We
treat the human–human rate as a ceiling and measure each
judge’sshortfall,withconfidenceintervalsfromascene-level
bootstrap. Our least-consistent human falls5pt short, so we
testequivalenceata±5ptmargin.GPT-5.5,thejudgebehind
our main results, passes (∆=−1.6,90%CI[−4.0,+0.7];
TOST,α=.05), as do Gemini 3.1 Pro and Qwen3.6-27B.
Four of six humans fail (Figure 4). All twelve judges rank
ours below the oracle and above every baseline, so Tables 2
and 3 track human judgment in direction (Appendix A.4).
5.6 Real-Robot Demonstrations
We deploy the full system on a UR5e arm with a wrist-
mounted RGB-D camera, synthesizing grasps with Any-
Grasp(Fangetal.2023).Trialsspanfoureverydaydomains:
a dining table, a kitchen countertop, a study desk, and a
Messy AI Generated Goal Execution Result
Kitchen Counter
WorkbenchStudy DeskDining Table
Pens are hereFigure6:Real-robotdemonstrationsacrossfourtabletopdo-
mains: initial scene, generated goal, and execution result.
White dashed boxes mark duplicated items introduced by
the image generator.
workbench.Eachreceivesonlytheclutteredobservationand
the instruction “Organize it.”, from which the system gener-
ates the goal image, grounds the program, and executes the
resulting transformations (Figure 6). The robot realizes the
depicted groupings, alignments, spacings, and orientations.
Some goals contain duplicated objects hallucinated by the
generator, marked by white dashed boxes; the system dis-
cards them and succeeds regardless. We further re-shuffle
each domain into a fresh clutter five times, and on all20
scenes the pipeline returned a feasible tidy configuration,
a100%success rate. Appendix A.5 shows the observation,
generatedgoal,andtargetconfigurationforall20trials,along
with nine physical rollouts.
6 Conclusion
WepresentedOrganizeIt,aframeworkforzero-shot,CAD-
freetabletoporganizationfromasingleRGB-Dobservation
and an underspecified instruction. It renders the instruction
as an inspectable tidy preview, then compiles that image
intoarelation-preserving,executabletargetarrangement.At
its core is a persistent arrangement program: a VLM ex-
tracts the goal image’s relational structure, while percep-
tion grounds its metric parameters. The completed program
determines object targets and drives relation-preserving re-
finement, dependency-aware execution, and post-execution
repair. Across the 1,000-sceneOrganizeItdataset, the full
systemisconsistentlypreferredovervariantsremovingeither
structure extraction or metric grounding. Human evaluation
validates the bidirectional VLM-judging protocol, and real-
robottrialsconfirmend-to-endexecution.Generatedimages
can thus provide practical robot goals when semantic struc-
ture and metric geometry are grounded jointly. TheOrga-
nizeItdataset and code will be released upon publication.

Acknowledgments
Wethankthereviewersandeditorialstafffortheirinsightful
suggestions. This work is supported in part by NSF awards
IIS-2132972, CCF-2309866, an Amazon Research Award,
and an NVIDIA Academic Award.
References
Ahn, M.; Brohan, A.; Brown, N.; Chebotar, Y.; Cortes, O.;
David, B.; Finn, C.; Fu, C.; Gopalakrishnan, K.; Hausman,
K.; et al. 2022. Do As I Can, Not As I Say: Grounding
language in robotic affordances. InConference on Robot
Learning (CoRL).
Ajay, A.; Han, S.; Du, Y.; Li, S.; Gupta, A.; Jaakkola, T.;
Tenenbaum, J.; Kaelbling, L.; Srivastava, A.; and Agrawal,
P. 2023. Compositional foundation models for hierarchical
planning.Advances in Neural Information Processing Sys-
tems, 36: 22304–22325.
Black, K.; Nakamoto, M.; Atreya, P.; Walke, H.; Finn, C.;
Kumar, A.; and Levine, S. 2024. Zero-shot robotic manip-
ulation with pre-trained image-editing diffusion models. In
International Conference on Learning Representations.
Carion, N.; Gustafson, L.; Hu, Y.-T.; Debnath, S.; Hu, R.;
Suris, D.; Ryali, C.; Alwala, K. V.; Khedr, H.; Huang, A.;
etal.2025. SAM3:Segmentanythingwithconcepts.arXiv
preprint arXiv:2511.16719.
Chang, H.; Gao, K.; Boyalakuntla, K.; Lee, A.; Huang, B.;
Yu,J.;andBoularias,A.2024. LGMCTS:Language-guided
monte-carlo tree search for executable semantic object rear-
rangement. In2024 IEEE/RSJ International Conference on
IntelligentRobotsandSystems(IROS),13607–13612.IEEE.
Chen,H.;Guo,J.;Wang,B.;Zhang,T.;Huang,X.;Zheng,B.;
Hou, Y.; Tie, C.; Deng, J.; and Shao, L. 2025a. Goal-VLA:
Image-Generative VLMs as Object-Centric World Models
Empowering Zero-shot Robot Manipulation.arXiv preprint
arXiv:2506.23919.
Chen,W.;Xiao,C.;Gao,G.;Sun,F.;Zhang,C.;andZhang,J.
2025b. DreamArrangement:Learninglanguage-conditioned
roboticrearrangementofobjectsviadenoisingdiffusionand
VLM planner.IEEE Transactions on Systems, Man, and
Cybernetics: Systems.
Chen,Z.;Wen,Z.;Du,Y.;Zhou,Y.;Cui,C.;Han,S.;Weng,
J.; Wang, C.; Tong, Z.; Huang, L.; et al. 2025c. MJ-Bench:
Is your multimodal reward model really a good judge for
text-to-image generation?Advances in Neural Information
Processing Systems, 38.
Deitke, M.; Schwenk, D.; Salvador, J.; Weihs, L.; Michel,
O.; VanderBilt, E.; Schmidt, L.; Ehsani, K.; Kembhavi, A.;
and Farhadi, A. 2023. Objaverse: A universe of annotated
3Dobjects. InProceedingsoftheIEEE/CVFConferenceon
Computer Vision and Pattern Recognition, 13142–13153.
Ding, Y.; Zhang, X.; Paxton, C.; and Zhang, S. 2023. Task
and motion planning with large language models for object
rearrangement. In2023IEEE/RSJInternationalConference
on Intelligent Robots and Systems (IROS). IEEE.
Downs, L.; Francis, A.; Koenig, N.; Kinman, B.; Hick-
man, R.; Reymann, K.; McHugh, T. B.; and Vanhoucke, V.2022. Googlescannedobjects:Ahigh-qualitydatasetof3D
scanned household items. In2022 IEEE International Con-
ference on Robotics and Automation (ICRA), 2553–2560.
IEEE.
Du,Y.;Yang,S.;Dai,B.;Dai,H.;Nachum,O.;Tenenbaum,
J.;Schuurmans,D.;andAbbeel,P.2023. Learninguniversal
policiesviatext-guidedvideogeneration.AdvancesinNeural
Information Processing Systems, 36: 9156–9172.
Du,Y.;Yang,S.;Florence,P.;Xia,F.;Wahid,A.;Sermanet,
P.;Yu,T.;Abbeel,P.;Tenenbaum,J.B.;Kaelbling,L.;etal.
2024. Videolanguageplanning. InInternationalConference
on Learning Representations.
Fang, H.-S.; Wang, C.; Fang, H.; Gou, M.; Liu, J.; Yan, H.;
Liu, W.; Xie, Y.; and Lu, C. 2023. AnyGrasp: Robust and
efficient grasp perception in spatial and temporal domains.
IEEE Transactions on Robotics, 39(5): 3929–3945.
Guo, T.; and Yu, J. 2025. RGBTrack: Fast, Robust Depth-
Free 6D Pose Estimation and Tracking. In2025 IEEE/RSJ
International Conference on Intelligent Robots and Systems
(IROS), 18872–18879. IEEE.
Hu, Y.; Goldfeder, J.; Zhang, Z.; Zhu, X.; Liu, R.; Wyder,
P. M.; Lin, J.; and Lipson, H. 2025. Knolling Bot: Teaching
RobotstheHumanNotionofTidiness.InAdvancesinNeural
Information Processing Systems (Creative AI Track).
Huang,W.;Wang,C.;Zhang,R.;Li,Y.;Wu,J.;andFei-Fei,
L. 2023. VoxPoser: Composable 3D value maps for robotic
manipulationwithlanguagemodels. InConferenceonRobot
Learning (CoRL).
Jin,S.;Wang,R.;Chen,K.;andPokorny,F.T.2025. PACA:
Perspective-aware cross-attention representation for zero-
shot scene rearrangement. In2025 IEEE/CVF Winter Con-
ferenceonApplicationsofComputerVision(WACV),6559–
6569. IEEE.
Kant,Y.;Ramachandran,A.;Yenamandra,S.;Gilitschenski,
I.; Batra, D.; Szot, A.; and Agrawal, H. 2022. Housekeep:
Tidying virtual households using commonsense reasoning.
InEuropean Conference on Computer Vision (ECCV).
Kapelyukh, I.; Ren, Y.; Alzugaray, I.; and Johns, E.
2024. Dream2Real:Zero-shot3Dobjectrearrangementwith
vision-language models. In2024 IEEE International Con-
ference on Robotics and Automation (ICRA), 4796–4803.
IEEE.
Kapelyukh, I.; Vosylius, V.; and Johns, E. 2023. DALL-
E-Bot: Introducing web-scale diffusion models to robotics.
IEEE Robotics and Automation Letters, 8(7): 3956–3963.
Kee, H.; Oh, W.; Kang, M.; Ahn, H.; and Oh, S. 2025.
Tidiness Score-Guided Monte Carlo Tree Search for Visual
Tabletop Rearrangement.arXiv preprint arXiv:2502.17235.
Liang,J.;Huang,W.;Xia,F.;Xu,P.;Hausman,K.;Ichter,B.;
Florence,P.;andZeng,A.2023. Codeaspolicies:Language
model programs for embodied control. In2023 IEEE Inter-
national Conference on Robotics and Automation (ICRA).
IEEE.
Lightwheel. 2025. Lightwheel Sim-Ready Assets: High-
Quality USD Assets for NVIDIA Isaac Sim. GitHub
repository, https://github.com/LightwheelAI/Lightwheel-

simready-asset. 259 robotics simulation assets under CC
BY-NC 4.0.
Lin, H.; Chen, S.; Liew, J.; Chen, D. Y.; Li, Z.; Shi, G.;
Feng, J.; and Kang, B. 2025. Depth Anything 3: Recov-
ering the Visual Space from Any Views.arXiv preprint
arXiv:2511.10647.
Liu, L.; Wang, W.; Han, Y.; Xie, Z.; Yi, P.; Li, J.; and Lian,
W. 2026. FoAM: Foresight-augmented multi-task imitation
policyforroboticmanipulation. InProceedingsoftheAAAI
Conference on Artificial Intelligence, volume 40, 18460–
18468.
Liu, W.; Hermans, T.; Chernova, S.; and Paxton, C. 2022a.
StructDiffusion: Object-centric diffusion for semantic rear-
rangement of novel objects. InWorkshop on Language and
Robotics at CoRL 2022.
Liu,W.;Paxton,C.;Hermans,T.;andFox,D.2022b. Struct-
Former: Learning spatial structure for language-guided se-
mantic rearrangement of novel objects. In2022 IEEE Inter-
national Conference on Robotics and Automation (ICRA),
6322–6329. IEEE.
Mendez,A.;Prados,A.;Menendez,E.;andBarber,R.2024.
Everydayobjectsrearrangementinahuman-likemannervia
roboticimaginationandlearningfromdemonstration.IEEE
Access, 12: 92098–92119.
Mu, Y.; Chen, T.; Chen, Z.; Peng, S.; Lan, Z.; Gao, Z.;
Liang, Z.; Yu, Q.; Zou, Y.; Xu, M.; et al. 2025. RoboTwin:
Dual-arm robot benchmark with generative digital twins.
InProceedings of the IEEE/CVF Conference on Computer
Vision and Pattern Recognition, 27649–27660.
OpenAI. 2026. Introducing ChatGPT Images 2.0. https:
//openai.com/index/introducing-chatgpt-images-2-0/. Ac-
cessed: 2026-06-21.
Sarch, G.; Fang, Z.; Harley, A. W.; Schydlo, P.; Tarr, M. J.;
Gupta, S.; and Fragkiadaki, K. 2022. TIDEE: Tidying up
novel rooms using visuo-semantic commonsense priors. In
European Conference on Computer Vision (ECCV).
Singh, I.; Blukis, V.; Mousavian, A.; Goyal, A.; Xu, D.;
Tremblay, J.; Fox, D.; Thomason, J.; and Garg, A. 2023.
ProgPrompt:Generatingsituatedrobottaskplansusinglarge
languagemodels. In2023IEEEInternationalConferenceon
Robotics and Automation (ICRA). IEEE.
Tai, C.-e. A.; Keller, M.; Kerrigan, M.; Chen, Y.; Nair,
S.; Xi, P.; and Wong, A. 2023. NutritionVerse-3D: A 3D
food model dataset for nutritional intake estimation.arXiv
preprint arXiv:2304.05619.
Wang, J.; Hong, Z.; Bao, C.; Zhu, Y.; Sun, J.; and
Zhang, G. 2026. LAMP: Lift Image-Editing as General
3D Priors for Open-world Manipulation.arXiv preprint
arXiv:2604.08475.
Wang, P.; Li, L.; Chen, L.; Cai, Z.; Zhu, D.; Lin, B.; Cao,
Y.; Kong, L.; Liu, Q.; Liu, T.; and Sui, Z. 2024. Large
languagemodelsarenotfairevaluators.InProceedingsofthe
62nd Annual Meeting of the Association for Computational
Linguistics.
Wei, Q. A.; Ding, S.; Park, J. J.; Sajnani, R.; Poulenard, A.;
Sridhar,S.;andGuibas,L.2023. LEGO-Net:Learningreg-
ular rearrangements of objects in rooms. InProceedings ofthe IEEE/CVF Conference on Computer Vision and Pattern
Recognition, 19037–19047.
Wen,B.;Yang,W.;Kautz,J.;andBirchfield,S.2024. Foun-
dationPose:Unified6Dposeestimationandtrackingofnovel
objects. InProceedings of the IEEE/CVF Conference on
Computer Vision and Pattern Recognition, 17868–17879.
Wu, J.; Antonova, R.; Kan, A.; Lepert, M.; Zeng, A.; Song,
S.; Bohg, J.; Rusinkiewicz, S.; and Funkhouser, T. 2023.
TidyBot: Personalized robot assistance with large language
models.Autonomous Robots, 47(8): 1087–1102.
Xiang,F.;Qin,Y.;Mo,K.;Xia,Y.;Zhu,H.;Liu,F.;Liu,M.;
Jiang, H.; Yuan, Y.; Wang, H.; et al. 2020. Sapien: A simu-
lated part-based interactive environment. InProceedings of
the IEEE/CVF Conference on Computer Vision and Pattern
Recognition, 11097–11107.
Xu, Y.; Mao, J.; Li, L.; Du, Y.; Lozano-Pérez, T.; Kael-
bling, L. P.; and Hsu, D. 2025. “Set it up”: Func-
tional object arrangement with compositional generative
models.The International Journal of Robotics Research,
02783649251378198.
Zadaianchuk, A.; Barcellona, L.; Schuenemann, L.; Gumb-
sch, C.; Wang, Z.; Irshad, M. Z.; Despinoy, F.; Aljundi, R.;
Gavves, S.; and Zakharov, S. 2026. Reconstruction by Gen-
eration:3DMulti-ObjectSceneReconstructionfromSparse
Observations.arXiv preprint arXiv:2604.27106.
Zeng, Y.; Wu, M.; Yang, L.; Zhang, J.; Ding, H.; Cheng,
H.; and Dong, H. 2024. LVDiffusor: Distilling functional
rearrangement priors from large models into diffusor.IEEE
Robotics and Automation Letters, 9(10): 8258–8265.
Zhai,G.;Cai,X.;Huang,D.;Di,Y.;Manhardt,F.;Tombari,
F.; Navab, N.; and Busam, B. 2024. SG-Bot: Object rear-
rangement via coarse-to-fine robotic imagination on scene
graphs. In2024IEEEInternationalConferenceonRobotics
and Automation (ICRA), 4303–4310. IEEE.
Zhang, D.; Huang, J.; and Yu, J. 2026. High-Performance
Dual-Arm Task and Motion Planning for Tabletop Rear-
rangement. In2026 IEEE International Conference on
Robotics and Automation (ICRA). IEEE.
Zhang,X.;Lu,Y.;Wang,W.;Yan,A.;Yan,J.;Qin,L.;Wang,
H.; Yan, X.; Wang, W. Y.; and Petzold, L. R. 2023. GPT-
4V(ision)asageneralistevaluatorforvision-languagetasks.
arXiv preprint arXiv:2311.01361.
Zheng, L.; Chiang, W.-L.; Sheng, Y.; Zhuang, S.; Wu, Z.;
Zhuang,Y.;Lin,Z.;Li,Z.;Li,D.;Xing,E.;etal.2023. Judg-
ingLLM-as-a-judgewithMT-BenchandChatbotArena.Ad-
vances in Neural Information Processing Systems, 36.

Supplementary Materials
Contents
A Additional Experimental Results 11
A.1 Baseline Selection . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 11
A.2 Qualitative Results onOrganizeIt. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 11
A.3 Plan-before-Edit Ablation . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 11
A.4 Human Validation of the Judging Protocol . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 11
A.5 Real-Robot Experiment Details . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 14
A.6 Statistical Significance . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 17
A.7 Template-Clustered Re-analysis of the Main Results . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 17
A.8 A Second Judge over the Full Benchmark . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 18
A.9 What the Benchmark Can and Cannot Favor . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 19
B Arrangement DSL: Syntax and Semantics 20
B.1 Design Rationale . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 20
B.2 Program Form and Coordinate Conventions . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 21
B.3 The Relation Vocabulary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 21
B.4 Static Well-Formedness . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 21
B.5 Evaluation Semantics . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 21
B.6 A Worked Example . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 22
B.7 Corpus Statistics . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 23
B.8 The Relaxed Variant Used by the Ablations . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 23
C Metric Grounding from Generated Goals 23
C.1 Entity–Mask Association . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 24
C.2 Goal-Side Geometry and Pose Candidates . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 24
C.3 Filling Program Parameters . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 25
D Relation-Preserving Layout Refinement 25
E Dependency-Aware Execution Planning 27
E.1 Dependency Graph Construction . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 27
E.2 DFS with Buffer Moves . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 27
E.3 Composite Moves, Fallbacks, and Behavior . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 28
F Implementation Details and Prompts 28
F.1 Computing Infrastructure . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 28
F.2 Scene Parsing and Geometry . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 29
F.3 Robot Execution and Repair . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 29
F.4 Prompts and Key Parameters . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 30
10

A Additional Experimental Results
A.1 Baseline Selection
Whatthecomparisonrequires.Open-endedorganization
admits no privileged reference configuration (§5.1), so our
protocolexecutestwosystemsonthesamesceneandjudges
the rendered results pairwise. That needs a shared venue:
each system must accept its required input without retrain-
ing or a method-specific adapter, and both outputs must be
executed,renderedfromthesamecamera,andjudgedbythe
same pipeline. Numbers produced under different simula-
tors,successpredicates,oracleinputs,andsamplingbudgets
are not comparable, so we do not juxtapose our results with
figurespublishedelsewhere.Twovenuessatisfythis,andwe
use both.
On our benchmark:Perception-only.No released prior
system consumes our input contract, a single RGB-D ob-
servation with an underspecified instruction, and returns
a complete arrangement over an open object vocabulary.
Structure-conditioned methods (Liu et al. 2022b,a; Chang
et al. 2024; Xu et al. 2025) require the target structure to be
named, which is the intent our setting asks the system to in-
fer; learned layout priors (Wei et al. 2023; Zeng et al. 2024;
Chen et al. 2025b) are trained for restricted structure, as-
set, or activity distributions; and receptacle-assignment and
geometric-tidinessmethods(Wuetal.2023;Keeetal.2025)
optimizedestinationsorunconditionedregularityratherthan
aprompt-conditionedconfigurationofeveryobject.Theone
paradigm whose contract does match ours is generated-goal
matching (Kapelyukh, Vosylius, and Johns 2023; Jin et al.
2025), which registers each object independently against a
generatedimage,andneithersystemisreleased.Wetherefore
test its defining assumption directly:Perception-only(§5.3)
is independent per-object grounding sharing our goal gener-
ation,segmentation,registration,executor,andjudges,sothe
comparison isolates exactly the design choice the paradigm
asserts. It also inherits the plan-then-edit goal generation
that§5.4showsoutperformsdirectgeneration,whichmakes
it a strengthened representative of the family rather than a
weakened one. We do not retrain learned baselines on our
benchmark:the1,000scenesareanevaluationset,andtrain-
ingonthemwouldexposetheevaluatedactivitiesandlayouts
and conflict with our zero-shot setting.
Onapriorbenchmark:SG-Bot.Apriorbenchmarkmust
be a self-contained executable artifact, with assets, scenes,
and simulator in a runnable state, and must define a native
goal specification both systems can consume verbatim. SG-
Bot (Zhai et al. 2024) satisfies both: its complete 90-scene
held-out benchmark ships with a runnable environment and
its own teleport executor, and its scene graph can be handed
to our system unchanged as instruction text. The nearest al-
ternative,StructDiffusion(Liuetal.2022a),shipscalibrated
observationsbutnoenvironment,sonotargetconfiguration,
theirs or ours, can be executed and rendered, and the pair-
wiseprotocolhasnothingtojudge.WegiveSG-Botthefull
graph and give our system the same graph verbatim, delib-
erately supplying the placement-level structure our system
normally has to infer, so the baseline is neither deprivedof its native information nor moved out of distribution. At
90 scenes we read the outcome as directional and treat the
1,000-scene evaluation as the statistically powered evidence
(Appendix A.6).
Scope.The comparison isolates one controlled question,
and answers it on SG-Bot’s own benchmark under its own
executor: given the same explicit relational goal, which sys-
temproducesthebettercompletemetricarrangement.What
it does not speak to is the other systems discussed above,
whose native task-specific settings we do not evaluate; SG-
Botstands foritselfhererather thanforpriorrearrangement
work as a whole. The 1,000-scene experiments separately
test what the open-ended setting requires, and our claims
and experimental wording are restricted accordingly.
A.2 Qualitative Results onOrganizeIt
Figure 7 shows why the aggregate margins of Table 3 take
the shape they do. No ablation fails by putting an object
somewhere absurd, and every panel is recognizably the ar-
rangementthegoalimageasksfor.Thetwochannelslosein
different details.
Perception-onlymeasureseverything,soeachobjectisin-
dividuallyaboutrightinbothpositionandorientation.What
it cannot express is that the objects belong together, so its
small independent errors never cancel: a row stops being
collinear, a group stops being evenly spaced. It comes close
and loses the joint structure.
The VLM variants have the opposite deficit. They write
programs in the same language ours does (§B.8), so the
structure is declared; what they must supply themselves are
the numbers, and orientation is where guessing costs most.
align_axisnames an axis but not a direction, leaving a
180◦flip that ours resolves by measurement (§C.2) and an
ablation can only guess; a pose that is not axis-aligned at
all, whichours markscustomand measures,they canonly
state as a numeric offset from the object’s current yaw. The
arrangementthatresultshastherightstructureandthewrong
angles.
A.3 Plan-before-Edit Ablation
Perspective Win Loss Tie Inconsistent
Tidiness5122 1 26
User Intent855 0 10
Table4:Ablationonplanning:plan-then-editvs.directgen-
eration with an information-equivalent prompt, judged by
GPT-5.5, on the 100-scene representative set. All values are
percentages, so they are also counts.
A.4 Human Validation of the Judging Protocol
§5.5 rests on the claim that our VLM judges track human
judgment closely enough for a 1,000-scene VLM-only eval-
uation to be trustworthy. This subsection gives the study
behind that claim.
11

Messy Generated Goal Ours Perception -Only VLM w/Goal
 VLM w/oGoal User Instruction
Gather dishes.
Someone will come 
collect them.
I’d like to relax with a 
show and some fruit.
I’m going to do my
skincare and put on
some makeup.AIGenerated
AIGenerated
Myhomework is
waiting forme.
AIGenerated
AIGenerated
I’ll turn off my alarm, 
set the AC, and head 
to bed.
AIGenerated
Figure 7: Qualitative comparison onOrganizeIt. Each row is one scene: the instruction, the messy observation, the generated
goal image, our post-execution result, and the three ablations of §5.3. Blue dashed boxes mark the region of the goal image the
row is about; green solid boxes mark the structure our system realizes; red dashed boxes mark where an ablation loses it. The
dashed blue line in the third row is the shared line the program declares. All results are rendered from the same camera by the
same executor, so only the arrangement differs.
Raters.Six raters were recruited, and are referred to as
H1throughH 6throughout.H 1–H5are computer-science
students aged 18–25;H 6has no technical background and
is aged 50. None of the six had seen any part of this project
before taking part: no scenes, no goal images, no results,
and no description of the method. No rater could therefore
recognize our output by its style rather than judging it on
themerits.TheVLMjudgesarelabeledV 1, V2, . . .underthe
same convention, and their roster is given with the results
below.
Task and protocol.Each rater completes the same set of
comparisons: the100representative scenes of §A.6, each
compared against five opponents, in both presentation or-
ders. That is100×5×2 = 1,000items per rater. The five
opponents are the three ablations of §5.3 (perception-only,
VLMw/goal,VLMw/ogoal),thehuman-authoredreference
goalthat serves as the oracle, and themessyscene as it was
before any tidying.
Thestudyisdouble-blind.Araterisnevertoldwhichim-
age comes from which system, and the images are served
without any method name attached, so nothing in the inter-
face identifies a side. Which of the two appears on the left
is randomized per item, and the full list of1,000items is
randomly permuted independently for each rater.
Criterion.Humans are asked about tidiness only, which
keeps the workload per rater to one question per item. A
rater sees the scene’s situational prompt and picks the ar-
rangement they consider tidier, or declares the two roughly
equal, judging by their own preference rather than against a
rubric we supply. Ties carry no directional information andare treated as abstentions in the agreement computation, ex-
actly as for the VLM judges. Those judges are then run on
the identical items under the identical protocol, so the hu-
man and VLM verdicts compared in §5.5 differ only in who
produced them.
Judge roster.The six VLM judges areV 1GPT-5.5,V 2
Gemini 3.1 Pro,V 3Claude Opus 4.8,V 4Claude Sonnet 5,
V5Qwen3.6-27B, andV 6Gemma-4-12B. The first four are
the current frontier releases of the three major labs; the last
two are open-weight models served locally, included to test
whether the protocol’s conclusions survive a much weaker
judge.Everyjudge,humanormodel,seestheidentical1,000
items.
Reducing an item pair to one verdict.A rater answers
each scene–opponent pair twice, once in each presentation
order.Wefoldthetwoanswersintoasingleverdictperpair:
oursoropponentwhenthetwoordersagree,orwhenoneor-
derisatieandtheotherisnot;tiewhenbothordersareties;
andorder-inconsistentwhen the two orders name opposite
winners. This is the same folding used for the win/loss/tie
countselsewhereinthepaper.With100scenesand,exclud-
ing themessyfloor, four opponents, each judge therefore
contributes400folded verdicts.
Preference margins.Figure 8 and Table 5 give each
judge’s margin per opponent, the percentage of the100
scenes it awards to us minus the percentage it awards to
the opponent. All twelve judges place our result below the
human-authored oracle and above all three ablations:48of
48judge–opponent cells agree in sign. This is the strongest
12

−80 −40 0 40preference margin (% ours − % opponent)VLM w/ goalVLM w/o goalPercep. onlyOracle
opponent wins ours winsVLM judge
human raterFigure 8: Preference margin of every judge against every
opponent. Each row is one opponent and each mark one
of the twelve judges; a mark right of zero means that judge
preferredourresult.Everyrowliesentirelyononeside,soall
twelvejudgesnamethesamewinnerinallfourcomparisons.
Reference VLM VLM Percep.
Judge (oracle) w/o goal w/ goal only
V1GPT-5.5−43 +28 +24 +49
V2Gemini 3.1 Pro−54 +27 +25 +36
V3Opus 4.8−29 +39 +12 +39
V4Sonnet 5−29 +36 +28 +29
V5Qwen3.6-27B−42 +32 +20 +30
V6Gemma-4-12B−21 +33 +20 +18
H1 −76 +37 +36 +52
H2 −62 +21 +10 +42
H3 −24 +22 +14 +22
H4 −24 +20 +23 +23
H5 −50 +37 +16 +46
H6 −34 +37 +14 +36
Signall−all+all+all+
Table5:Preferencemargin(%ours−%opponent)overthe
100representative scenes. Negative means the judge prefers
the opponent. Every judge ranks ours below the oracle and
above every ablation.
formoftheagreementclaim,becauseitinvolvesnothreshold
and no choice of agreement metric, since it only asks who
each judge declared the winner.
Agreement metric.Two raters are compared on the400
folded verdicts. We report agreement only over the pairs on
whichbothraterscommittedtoawinner,discardinganypair
where either declared a tie or contradicted itself across or-
ders. This is deliberately the conservative choice: the looser
convention,inwhichatiecountsasnotobjectingtotheother
rater, cannot distinguish an abstention from a match and in-
flateseveryratebyroughlytenpoints.Restrictingtocommit-
ted pairs also makes the comparison binary, which removes
theclassimbalancethatdepressesκunderthefour-waycod-
ing:κrisesfrom0.24–0.32to0.57–0.69.Forcompleteness,
underthelooserconventionthethreeratesbeloware92.8%,
90.9%and92.7%; no conclusion in this subsection changes
between the two conventions.
Poolingallpairswithinagroup,agreementis83.0%over
the15human–human pairs (κ= 0.638),79.9%over the
36human–VLM pairs (κ= 0.570), and85.6%over the15VLM–VLM pairs (κ= 0.690).
Equivalence to a human rater.An absolute agreement
rateisnotinterpretableonitsown,becausethereisnothresh-
oldatwhichajudgebecomesacceptable.Wethereforecali-
brateeveryjudgeagainsttheagreementhumansreachamong
themselves. For a judgeXwe compute∆ X, the agreement
betweenXand the human raters other thanX, minus the
agreement those same humans reach with each other. A hu-
man rater is scored by exactly the same leave-one-out con-
struction as a model, so the two are directly comparable.
Confidence intervals come from resampling the100scenes
withreplacement(4,000draws),whichrespectsthefactthat
the400verdicts of a judge are clustered within scenes.
Aconventionaltestherecouldonlyfailtoreject∆ X= 0,
which is weak evidence: with100scenes, a null result is as
consistent with low power as with genuine equivalence. We
instead test equivalence directly, with two one-sided tests
atα=.05against a margin of±5pt. The margin is not
chosen for convenience:5pt is the deviation of our least-
consistenthumanrater,sothetestaskswhetherajudgeisat
least as close to the human consensus as the weakest human
weactuallyrecruited.Operationally,ajudgepasseswhenits
90%interval lies entirely inside(−5,+5).
Table 6 reports the outcome. GPT-5.5, the judge that pro-
duces the1,000-scene results of §5.3, and Gemini 3.1 Pro
bothpass,asdoesQwen3.6-27B.Fourofthesixhumanraters
donot.Thecomparisonisthereforenotthatthesemodelsare
tolerably close to human judgment, but that they sit closer
to the human consensus than most individual humans do.
Wideningthemarginto±6pt,anobvioussensitivitycheck,
changesnoVLMverdictandadmitsonefurtherhuman(H 2).
The margin is anchored in the data rather than prespecified,
sowealsoreportthestricterdirection:at±4ptbothfrontier
judges sit exactly on the boundary (each CI lower bound is
−4.0) and only Qwen3.6-27B andH 1still pass, likewise at
±3pt. The anchoring rater does not pass the margin they
define (H 4,∆ =−5.0, CI[−8.9,−1.1]).
What the metric does not capture.The commit column
ofTable6isreportedbecausethestrictmetricisscoredonly
onpairsajudgecommitsto,andjudgesdiffersharplyinhow
much they commit and why. Human abstentions are almost
entirely declared ties, which are honest statements that two
arrangements are comparable; order-inconsistency accounts
for4–7%of the abstentions ofH 3,H4andH 5. Several
models abstain the opposite way:98%of Qwen3.6-27B’s
abstentions and91%of GPT-5.5’s are self-contradictions
rather than declared ties. Discarding those pairs lets a judge
bescoredonasubsetitselected,andtheselectionfavorsthe
pairs it found easy.
Qwen3.6-27B is the clearest case, and we report it as a
caution rather than a result: it attains the highest agreement
of any VLM (83.1%) while committing on only66%of
pairs and contradicting itself on a third of them. Charging
eachself-contradictionasadisagreementinsteadofdiscard-
ing it, while keeping declared ties exempt because those are
informative, moves Qwen from+0.1to−14.2and Gemma
from−7.8to−22.7,whilethehumanceilingfallsonlyfrom
83.0%to70.0%and Gemini, the most decisive judge, be-
13

Judge Cmt. vs. H∆ 90%CI Eq.
V1GPT-5.578.0 81.4−1.6 [−4.0,+0.7]yes
V2Gemini 3.1 Pro79.5 81.1−1.8 [−4.0,+0.3]yes
V3Opus 4.869.8 79.4−3.5 [−6.3,−0.8]–
V4Sonnet 566.0 78.2−4.8 [−7.8,−1.9]–
V5Qwen3.6-27B66.0 83.1 +0.1 [−2.3,+2.4]yes
V6Gemma-4-12B56.0 75.1−7.8 [−11.5,−4.2]–
H1 81.8 83.2 +0.3 [−2.2,+2.9]yes
H2 64.8 84.8 +2.8 [+0.3,+5.1]–
H3 41.5 82.7−0.4 [−4.4,+3.5]yes
H4 50.5 79.4−5.0 [−8.9,−1.1]–
H5 63.8 86.3 +5.2 [+3.0,+7.3]–
H6 63.8 80.6−3.5 [−6.7,−0.5]–
Table6:Equivalencetoahumanrater.Cmt.isthepercentage
of the400folded verdicts on which the judge names a win-
nerratherthanabstaining;vs.Hisagreementwiththeother
human raters over pairs both committed on;∆is that value
minustheagreementthosehumansreachamongthemselves.
Eq.isyeswhenthe90%intervalliesinsidethe±5ptequiv-
alence margin (TOST,α=.05). All values are percentages.
comes the best model at−4.4. We nevertheless report the
discarding convention as primary because it matches how
the protocol actually consumes verdicts: order-inconsistent
comparisons are excluded from every win rate in this paper,
so a judge’s inconsistency costs effective sample size rather
than introducing wrong answers. The conclusion this quali-
fies is a narrow one: the equivalence result for GPT-5.5 and
Gemini3.1Proisastatementabouttheverdictstheycommit
to, and both commit to roughly four pairs in five.
Limitation.GPT-5.5 judges the 1,000-scene comparisons
of §5.3 and is also the system’s internal VLM, so self-
evaluation is something we have to argue away rather than
assumeaway.Theprotocolremovesmostofthechannel.Ev-
erymethodisexecutedbythesameexecutorandre-rendered
from the same camera, and the judge is shown only those
post-execution observations and the task prompt (§5.1); it
never sees the goal image, the program, or any other inter-
nal artifact, and the rubric asks only which arrangement is
tidier and which better serves the stated task. The design re-
movesmostofwhatisleft.AllfourarmsofTable3arebuilt
from the same GPT-5.5 organization plan and goal image,
so a preference for the model’s own output would act on ev-
ery arm alike and could not open a margin between them;
the one compared arrangement GPT-5.5 had no part in is
the human-authored reference, and that is the arrangement
it ranks above ours by the largest margin in the table. Three
judges from three vendors agree on the direction of every
SG-Bot comparison, twelve judges agree on the direction
of all four comparisons on the representative set (Table 5),
and Appendix A.8 reproduces every direction over the full
benchmark under an open-weight judge.
Whatnoneofthatremovesisthatthetidyingintentorigi-
nates with GPT-5.5. Its sense of what a tidy table looks like
entersastheorganizationplan,survivesgoalgeneration,pro-
gramsynthesis,grounding,refinementandexecution,andisre-rendered as an image the same model is asked to score.
A trace of that preference can cross the whole chain, and no
arrangementoftheprotocolavailabletouswouldremoveit.
Boundingitfurtherneedsanindependentjudgeofcompara-
ble capability run at full scale, which Appendix A.8 reports
asacostwecouldnotmeetratherthanadesignwerejected.
A.5 Real-Robot Experiment Details
Protocol.The real-robot experiment asks two questions:
whether the pipeline derives a good tidy goal configuration
from a real observation, and whether that configuration can
thenbeexecutedonrealhardware.Thefirstisansweredquan-
titatively over20scenes; the second is shown as successful
rollouts.
The20scenescoverfourrepresentativetabletopdomains:
a dining table, a kitchen countertop, a study desk, and a
workbench.Eachdomainisre-shuffledintoafreshcluttered
configurationfivetimesratherthanresettoitspreviousstart
state, so the five scenes of a domain differ in what is on the
table and where. Every scene receives a single RGB-D ob-
servation and the instruction “Organize it.”, and is carried
through goal generation, program synthesis, metric ground-
ing, refinement and execution planning without human in-
tervention. Physical execution is shown as nine rollouts in
Figure 9, and in Figure 6 of the main text.
The20shuffled trials.Figure 10 shows the observation,
the generated goal, and the derived target configuration for
everytrial.ThelayoutrowisrenderedfromRecGenmeshes
reconstructedfromasingleview,soitcarriesreconstruction
artifacts that the physical scene does not: an object’s mesh
may be coarse, mis-scaled, or missing surface detail. These
artifacts belong to the render, not to the program, which
placesentitiesbytheposeandextentgroundingassignsthem.
Two cases in the figure are worth reading closely, be-
causeeachisadefectthatreachestheprogram’sinputandis
nonetheless absorbed.
The study-desk pens are the clearest case, because they
carry two independent defects at once. The generated goal
drawsmorepensstandingintheholderthanthedeskactually
holds, and pose estimation on a pen in a holder is unreliable
inanycase:theobjectisthin,largelyoccluded,anditsvisible
extent barely constrains its axis. The program absorbs both.
Synthesisisconstrainedtotheinventoryregisteredfromthe
realobservation(§3.3),soadepictedpenwithnorealcoun-
terpart has nothing to bind to and is dropped; the pens that
doexistaredeclaredin_holder,whichroutesthemtothe
insertionskillof§F.3andplacesthembytheholder’sopen-
ing rather than by their own recovered poses. The inventory
contract discards what the generator invented, and a rela-
tion the VLM reads correctly substitutes for a measurement
perception reads poorly.
One kitchen-counter layout appears to be missing an ob-
ject. It is not. RecGen returned a mesh for the white shaker
atananomalousscale,whichtherendererdrawstoosmallto
see.Thesystemassignedthatentityatargetpositionasusual,
and the program declared its shared line with the remaining
shakers,sothearrangementiscompleteeventhoughtheren-
derdoesnotshowit.Thefailureisinthereconstructionthat
14

Initial Ours
(a)Initial Ours
(b)Initial Ours
(c)
(d) (e) (f)
(g) (h) (i)Figure 9: Qualitative real-robot execution. Nine rollouts, (a) to (i); each pair shows the cluttered scene the system observes and
the same table after the arm has carried out the plan derived from it.
draws the figure, not in the configuration the figure is meant
to depict.
Pipeline reliability.The pipeline completed on all20
scenes. Each produced a goal image, a program that passed
the static checks of §B.4, a grounded and refined layout,
and an executable move order, and none required a restart, a
hand-edited intermediate artifact, or a fallback to a different
scene. This is a statement about the pipeline: no stage failed
to hand a usable output to the next one. It is not a statement
about how closely an arm then placed each object, which is
the subject of the next paragraph.
Where the residual error comes from.The stages that
derivethetargetconfigurationQ∗(goalgeneration,program
synthesis,metricgrounding,refinement,andmoveordering)
were reliable across the trials: each produced a usableresult
every time, and none was the cause of a visible defect in
a finished scene. The error that remains is concentrated in
the last step, physically carrying the plan out, and it has two
sources.
The first is grasping. Grasp candidates come from Any-
Grasp run on the observed point cloud, and are then con-
strained to a top-down approach and filtered for collision
(§F.3), so their quality tracks the quality of that cloud. A
sparseornoisyreturn,whichiswhatathin,darkorspecular
surface tends to give, yields candidates that score well and
hold poorly. The object can then shift in the fingers, slip or
rotate while it is carried, or be brushed by the arm on the
way. Each of these costs placement accuracy.
Thesecondisthegapbetweentherealsceneandtheobser-
vationofit.EverystageafterStage1worksonreconstructed
geometry: a goal image whose depth is estimated and recti-
fied,ameshwhoseunobservedbackispredictedratherthan
measured, and an extrinsic calibration. Each is close but not
exact, so the pose the arm is commanded to reach differs
slightlyfromtheposetheprogramintends.Thediscrepancyis largest for small and thin objects, whose reconstruction is
theleastconstrainedbytheobservation.Thisistheerrorthe
post-execution repair stage of §F.3 exists to absorb, and it is
why that stage grades the declared relations against a fresh
observation instead of trusting the commanded poses.
Both sources sit downstream of the pipeline this paper
contributes.Theyariseincarryingatargetconfigurationout
rather than in deriving it, and they are the kind of error that
individualcomponentsaddress:amorerobustgraspsynthe-
sizer, observation from several RGB-D views or from video
insteadofasingleframe,andre-perceptionduringexecution
in place of an open loop would each raise placement ac-
curacy without changing how the configuration is obtained.
Whatthetrialsestablishisaccordinglythatthearrangement
a generated image specifies can be recovered and physically
realized.
Wall-clockcost.Wetimedthesame20runsfromtheRGB-
D observation to an executable target configuration, that
is, goal generation, program synthesis, metric grounding,
refinement, and move ordering. Robot execution is not in-
cluded, nor is the simulated teleport-and-refine stage, which
isskippedonrealscenes.Aruntakes208.0sonaverage(me-
dian203.8, s.d.31.5, range168.0–288.6), or roughly three
to four minutes. Per domain the means are228.7s for the
dining table,215.3s for the kitchen counter,196.6s for the
study desk, and191.4s for the workbench.
Two conditions qualify these numbers. Runs were strictly
serial, one scene at a time, so each had the whole recon-
structionfleettoitself;scenesrunconcurrentlywouldqueue
behind one another and no single wall clock would be rep-
resentative. And the model services were already warm, so
these are not cold-start figures.
The cost is dominated by the two VLM calls rather than
by geometry. Goal image generation and program synthesis
togetheraccountfor64.3%ofthewallclockonaverage,and
objectcountactsalmostentirelythroughprogramsynthesis:
15

Messy
 Goal
 Planned layout
Dining Table
Messy
 Goal
 Planned layout
Kitchen Counter
Messy
 Goal
 Planned layout
Study Desk
Messy
 Goal
 Planned layout
WorkbenchFigure 10: All20real-robot trials. Each block is one domain and each column one trial; within a block the rows are the messy
RGB-D observation the system receives, the goal image it generates, and the target configuration its program derives, rendered
from the reconstructed meshes. The layout row is a render ofQ∗before execution, so it shows what the system decided rather
than what the arm achieved.
16

itaverages86.8sontheten-objectdiningtableagainst50.4–
67.6s elsewhere, while the geometric stages barely move.
The geometry tail is also the stable part: the layout render,
goal-depth rectification, and refinement took the same1,1,
and5sinall20runs.Fleetfan-outiswhatkeepsreconstruc-
tionoffthecriticalpath:per-objectRecGenaverages15–25s
and per-object RGBTrack18–28s, yet reconstructing all six
to ten objects of a scene costs20–71s and pose estimation
24–48s.Theonemechanismthatpushesarunpastfourmin-
utes is not inference but goal segmentation: in2of20runs,
ambiguous masks in the goal image made reference-mask
assignment and its SE(3) check cost about120s more than
usual.
A.6 Statistical Significance
Procedure.Everycomparisoninthispaperisapairedpref-
erence:thesamesceneisshowntothesamejudgeunderboth
presentationorders,andtheoutcomeisawin,aloss,atie,or
an order-inconsistent verdict. Ties and inconsistent verdicts
carrynodirectionalinformation,sowerestricteachtesttothe
decidedpairs,n dec= wins + losses, and apply a two-sided
exact binomial (sign) test ofH 0: Pr(win) = 0.5. Interval
estimates are Clopper–Pearson exact95%confidence inter-
valsonthewinrateamongdecidedpairs.Becauseeachtable
reports several comparisons, we also give Holm-corrected
p-values within each table; the correction changes no con-
clusion in Table 7. Allp-values are computed exactly from
the binomial coefficients rather than by normal approxima-
tion. These tests treat scenes as independent; Appendix A.7
repeats them with the 100 dataset templates as clusters.
Main results.Table 7 tests the ten comparisons of Ta-
ble 3.OrganizeItis preferred over every ablation atp≤
2×10−16,withconfidenceintervalswhoselowerboundsare
at least62%, and the oracle is in turn preferred over ours
(p≤1.8×10−6). The benchmark separates all five systems
decisively at this sample size. Appendix A.8 repeats these
comparisonswithasecond,independentjudgeoverthesame
1,000 scenes.
Sensitivity to inconsistent verdicts.The tests above ex-
cludeorder-inconsistentverdicts,soweboundtheirpossible
influence using the rates of Table 3. An inconsistent verdict
is one the judge returned both ways, so the neutral resolu-
tion is to split each comparison’s inconsistent share equally
betweenwinandloss.ThatleaveseverydirectioninTable3
unchanged, on both criteria. The tidiness conclusions are
stronger still: they survive assigning the entire inconsistent
share to the opponent (56.6vs.37.4,52.9vs.45.5,59.8
vs.39.7), which no reading of an order-inconsistent verdict
would justify but which brackets the question outright.
Power on the SG-Bot benchmark.Table 8 repeats the
analysis for Table 2. Our system wins on every judge and
both criteria by win rate, but only GPT-5.5 on tidiness (p=
0.037),GPT-5.5onuserintent(p <10−6),andClaudeOpus
4.8 on user intent (p= 0.050) reachα= 0.05unadjusted.
Thisreflectsthesizeofthebenchmarkratherthantheabsence
ofaneffect:SG-Bot’sbenchmarkcontains90scenes,which
leaves only 64–78 decided pairs after ties and inconsistentverdictsareremoved.Attheobservedwinrates,atwo-sided
exact test on that many pairs has a power of only20%to
46%inthenon-significantcells,andwouldneed123to411
decided pairs to reach the conventional80%. We therefore
read Table 2 as a consistent directional result on a small
establishedbenchmark,andtreatthe1,000-sceneevaluation
of Table 3, where every comparison is significant by several
orders of magnitude, as the statistically powered evidence.
Representative set.Two analyses are run on a 100-scene
representativesubsetratherthanthefullbenchmark:theplan-
before-editablation(Table4)andthehumanvalidationofthe
judging protocol(§5.5). The subset isbuilt by samplingone
scene from each of the 100 templates, so it covers every
templateexactlyonceandcontains100distinctscenes.Both
analyses use the same subset.
Plan-before-edit ablation.Applying the same test to Ta-
ble 4, planning wins on tidiness with51wins against22
losses (n dec= 73,69.9%[58.0,80.1],p= 9.1×10−4) and
on user intent with85against5(n dec= 90,94.4%[87.5,
98.2],p= 7.5×10−20).Botharesignificantatα= 0.05de-
spite the smaller subset, because the effect is far larger than
the one separating our system from SG-Bot.
A.7 Template-Clustered Re-analysis of the Main
Results
ThetestsofAppendixA.6treatthe1,000scenesasindepen-
dent. This subsection relaxes that assumption.
Procedure.The 1,000 scenes are instantiated from 100
templates,10pertemplate(§4),sothetestsofAppendixA.6
treat as independent a sample that is nested by construc-
tion. We therefore repeat all ten comparisons treating each
template as a cluster (Table 9). For every comparison we
estimate the intra-cluster correlation of the binary win in-
dicator among decided pairs, the resulting design effect
1 + (m 0−1) ICCwithm 0the mean cluster size, and the
effectivesamplesizen eff=ndec/DEFF;wethenre-testthe
win rate against0.5with a cluster-robust (sandwich) Wald
statistic referred to atdistribution on99degrees of free-
dom, and Holm-correct across the ten clustered tests. As a
check that does not depend on the sandwich approximation,
we also collapse each template to a single observation, its
win rate among its own decided pairs, and apply a sign test
to the 100 template-level values. A cluster bootstrap over
templates (20,000resamples) gives intervals matching the
sandwich ones to within a percentage point throughout.
Clusteringcostsrealpowerandwereportitassuch.Stan-
darderrorsinflateby1.2–1.7×fortheablationcomparisons
and by2.1–2.3×for the oracle row, and the effective sam-
ple size falls from655–840decided pairs to163–476. The
conclusionsof§5.3nonethelesssurvive:allsixcomparisons
ofOrganizeItagainst the three ablations remain signifi-
cant after Holm correction, the weakest atp= 2.4×10−6,
and the template-level sign test agrees, with64–86of the
87–98decided templates favoringOrganizeItin each case.
Twosecondaryreadingsdonotsurviveandshouldbequali-
fiedaccordingly.Theoraclerowstayssignificantontidiness
17

Comparison Crit. W Ln decWin% [95% CI]p(Holm)
vs. Perception-only Tid. 566 177 743 76.2 [72.9, 79.2]3×10−47
vs. VLM w/ goal Tid. 529 200 729 72.6 [69.2, 75.8]3×10−34
vs. VLM w/o goal Tid. 598 201 799 74.8 [71.7, 77.8]1×10−45
vs. Reference goal Tid. 236 604 840 28.1 [25.1, 31.3]5×10−37
VLM w/ vs. w/o goal Tid. 427 330 757 56.4 [52.8, 60.0]9.5×10−4
vs. Perception-only UI 435 221 656 66.3 [62.6, 69.9]2×10−16
vs. VLM w/ goal UI 470 214 684 68.7 [65.1, 72.2]3×10−22
vs. VLM w/o goal UI 478 251 729 65.6 [62.0, 69.0]2×10−16
vs. Reference goal UI 325 466 791 41.1 [37.6, 44.6]1.8×10−6
VLM w/ vs. w/o goal UI 305 376 681 44.8 [41.0, 48.6]7.3×10−3
Table7:ExactbinomialtestsforTable3(1,000scenes).n decisthenumberofdecidedpairs;win%andtheconfidenceinterval
are computed among those. Holm correction is applied across the ten tests.
Judge Crit. W Ln decWin% [95% CI]p(Holm) Pow.
GPT-5.5 Tid. 47 28 75 62.7 [50.7, 73.6] 0.037 (0.18) 55%
Opus 4.8 Tid. 43 26 69 62.3 [49.8, 73.7] 0.053 (0.20) 46%
Gemini 3.1 Pro Tid. 47 31 78 60.3 [48.5, 71.2] 0.089 (0.20) 37%
GPT-5.5 UI 52 12 64 81.2 [69.5, 89.9]4.6×10−7100%
Opus 4.8 UI 42 25 67 62.7 [50.0, 74.2] 0.050 (0.20) 55%
Gemini 3.1 Pro UI 41 31 72 56.9 [44.7, 68.6] 0.289 (0.29) 20%
Table 8: Exact binomial tests for Table 2 (90 scenes). Unadjustedp; Holm-corrected values appear in parentheses. Power is the
probability that a two-sided exact test atα= 0.05would detect an effect of the observed size at thisn dec.
(p= 8.3×10−9) but not on user intent (p= 0.054;44tem-
plates against52), so the narrowing of the human-reference
gap on user intent (§5.3) is a descriptive observation rather
than a tested one. In the last row, the tidiness advantage of
VLM w/ goaloverVLM w/o goalholds (p= 0.033) while
its user-intent disadvantage does not (p= 0.054; sign test
p= 0.12);theclaimthatnaiveconditioning“canevenhurt”
therefore rests on the descriptive margin alone.
Whythetemplateclustersareweak.ThemeasuredICCs,
0.07–0.25across the ablation comparisons, are modest for
a design with ten observations per cluster, and the instan-
tiation procedure explains why. A template fixes only the
object categories and their counts, which is the one thing its
tenscenesdoshare.Everythingelseisresampled.Theassets
realizing those categories are drawn interchangeably, leav-
ing the ten scenes with near-disjoint inventories: the mean
pairwise Jaccard similarity of asset sets within a template is
0.163, and in98of100templates all ten asset multisets are
distinct. Table texture is resampled independently, giving a
mean of7.4distinct textures per ten scenes. The DSL pa-
rametersareperturbedwithintheiradmissibleranges,witha
medianjitterof3cminxand5cminy.Andthemessyscene
that each system actually observes is produced by a physics
drop onto a random unoccupied region, retaining89%of
the dataset-wide positional spread within a single template
(Appendix A.9). Two scenes from one template thus share
a category list and little else, which is why grouping by
template removes far less independent information than the
nominal ten-to-one nesting would suggest.A.8 A Second Judge over the Full Benchmark
A natural question about Table 3 is whether its verdicts
depend on the choice of judge, since that table is scored
by GPT-5.5 alone. We answer it directly, by re-judging
the whole benchmark with Gemma-4-12B, the open-weight
model served locally that appears asV 6in Appendix A.4.
It is not a peer of GPT-5.5: by Table 6 it is the weakest of
the twelve judges, missing the human-consensus margin by
7.8pt.Thatworksintheargument’sfavour,sinceadirection
producedbythejudgeratherthanbythesystemsshouldbreak
downunderthejudgeleastliketheoriginal.Itisalsotheonly
judgewecouldrunatthisscale:theotheropen-weightjudge,
Qwen3.6-27B, scores better on the equivalence test but an-
swers in about30s per call against Gemma’s1.5s, and that
ratio is what decides a ten-thousand-call sweep. Everything
else is held fixed: the same rendered post-execution images,
the same prompt, and the same bidirectional protocol with
the same folding of the two presentation orders (§5.1). The
sweepcoversOrganizeItagainstthethreeablationsandthe
oracle, plus themessyinput as a floor, about10,000judg-
ments in all; the fifth row of Table 3, which compares two
ablations with each other, was not re-judged.
Results.All eight judge–criterion cells of Table 10 repro-
ducethedirectionofTable3,andeverytestissignificantafter
Holmcorrection,theweakestatp= 2.9×10−13.Readaswin
rates among decided pairs, the quantity comparable across
judgeswithdifferenttierates,Gemma’stidinessfiguresland
within2.1points of GPT-5.5’s on all four comparisons and
reproduce its ordering of the three ablations exactly; user
18

Comparison Crit. ICC DEFFn effCR95%CIp(CR, Holm)T+T−p(sign)
vs. Perception-only Tid. 0.111 1.71 433 [72.1, 80.2]1.1×10−2186 125.9×10−15
vs. VLM w/ goal Tid. 0.151 1.95 374 [67.8, 77.3]1.5×10−1476 174.5×10−10
vs. VLM w/o goal Tid. 0.115 1.81 443 [70.7, 79.0]7.1×10−2082 111.4×10−14
vs. Reference goal Tid. 0.441 4.26 197 [21.6, 34.6]8.3×10−923 717.3×10−7
VLM w/ vs. w/o goal Tid. 0.117 1.77 429 [51.5, 61.3]0.03357 340.021
vs. Perception-only UI 0.068 1.38 476 [61.9, 70.6]2.8×10−1069 183.3×10−8
vs. VLM w/ goal UI 0.232 2.35 291 [63.1, 74.3]9.3×10−969 231.7×10−6
vs. VLM w/o goal UI 0.248 2.56 285 [59.8, 71.4]2.4×10−664 282.2×10−4
vs. Reference goal UI 0.559 4.86 163 [33.2, 49.0]0.05444 520.475
VLM w/ vs. w/o goal UI 0.154 1.89 360 [39.5, 50.1]0.05438 540.117
Table 9: Template-clustered re-analysis of Table 7, treating each of the 100 templates as a cluster. ICC is the intra-cluster
correlation of the win indicator among decided pairs; DEFF= 1 + (m 0−1) ICC;n eff=n dec/DEFF, to be read against the
ndecofTable7.Theintervalandp-valuearecluster-robust(sandwich,t 99),withHolmappliedacrossthetentests.T+andT−
count templates whose own win rate is above and below50%; templates tied at exactly50%enter neither and the sign test is
taken over the rest.
intent moves by up to8.1points but leaves every cell on the
samesideof50%.Scenebyscene,onthe1,838tidinesspairs
where both judges commit to a winner they name the same
winner84.5%of the time, against the83.0%that human
raters reach with each other (Appendix A.4).
Gemma abstains far more than GPT-5.5, most heavily
wherethearrangementsaremostalike:itcalls48.0%ofthe
Perception-onlytidinesscomparisonsatieagainstGPT-5.5’s
6.0%.Thatisasensitivitythresholdratherthanindifference,
as the floor row shows, since against the untouched messy
sceneitcommitson88.4%ofpairsandwins99.5%ofthem.
The cost is statistical power, visible in the table as a smaller
ndecrather than as a changed direction.
Why not a frontier judge at full scale.Rerunning Gem-
ini 3.1 Pro or Claude Opus 4.8 over all 1,000 scenes was
a budget decision rather than a methodological one. Each
judgmentcarriestworenderedimagesandareasoningtrace,
so a single comparison judged over the 100-scene represen-
tative set already costs roughly6M tokens with GPT-5.5,
and a full sweep multiplies that by ten in scenes and by five
in comparisons: on the order of300M tokens per judge, or
600Mforboth,meteredpertokenatthetworemainingven-
dorsandwellbeyondthebudgetavailablefortheevaluation.
Gemma-4-12B runs on our own hardware at no marginal
token cost, which is why it is the judge we could afford to
run ten thousand times. Magnitudes under an equally capa-
ble independent judge at this scale therefore remain to be
reported.
A.9 What the Benchmark Can and Cannot Favor
Our tidy templates are annotated with the same DSL that
§3.3 uses as a target language, which invites the question of
whether the benchmark rewards DSL-shaped arrangements
and therefore flatters our system. This subsection traces
where the annotation actually enters the evaluation.
The inventory is fixed before any DSL is written.The
order in which the dataset is built already rules out the most
directformoftheconcern.Atemplate’scontent(theactivity,the situational prompt, and the object list fixing which cate-
goriesappearandhowmanyofeach)isproposedbyaVLM
from the scenario alone and then curated by hand for every-
day plausibility (§4). Only afterwards do annotators author
the tidy configuration for that already-fixed inventory, and
theDSListhenotationtheywriteitin.Noobjectisadmitted
because it is convenient to express, and none is dropped be-
causeitisnot:theannotationisfittedtotheinventoryrather
than the inventory to the annotation. The DSL is thus con-
finedtoasinglestepofconstruction,onethatchangeswhere
the given objects go and never what they are. The curated
templates carry a median of7categories under a median of
15constraints each, drawn from the same open inventory of
766assetsin100categoriesthateveryevaluatedsystemmust
handle.
WheretheDSLenters,andwhereitdoesnot.TheDSL
annotation is used for exactly two things: instantiating the
tidy scene of each dataset entry, and defining theReference
goaloracle of §5.3. It does not touch the input any system
sees. The evaluated observation is themessyscene, which
carriesnoDSLconstraintatall:everyobjectisdroppedfrom
aboveontoarandomunoccupiedtableregionandsettlesun-
der physics (§4), so its layout is a physical outcome rather
than an annotated one. Measured across the benchmark, the
within-template standard deviation of objectxyposition in
themessyscenesis19.3cmagainst21.6cmacrossthewhole
dataset. The input a system is asked to organize retains89%
of the dataset-wide spatial spread even among scenes built
from the same template. No evaluated system receives the
template, the constraint file, the DSL program, or the tidy
configuration; each receives the messy RGB-D observation
andthetaskprompt,andourownprogramisextractedfrom
a generated goal image rather than read off the annotation.
The judge, in turn, sees two rendered post-execution images
and the task prompt, with system identities withheld and
presentation order swapped (§5.1); it is never shown the an-
notation, the reference configuration, or which arrangement
came from a program.
19

Gemma-4-12B (%) GPT-5.5
Comparison Crit. Win Loss Tie Inc.n decWin% [95% CI]p(Holm) Win%
vs. Perception-only Tid.30.89.6 48.0 11.5 404 76.2 [71.8, 80.3]3×10−2676.2
vs. VLM w/ goal Tid.46.318.2 13.8 21.7 645 71.8 [68.1, 75.2]2×10−2872.6
vs. VLM w/o goal Tid.53.017.4 3.5 26.1 704 75.3 [71.9, 78.4]9×10−4274.8
vs. Reference goal Tid. 15.535.90.9 47.7 514 30.2 [26.2, 34.3]5×10−1928.1
vs. Messy input Tid.88.00.4 0.1 11.5 884 99.5 [98.8, 99.9]4×10−25599.0†
vs. Perception-only UI22.38.8 61.3 7.6 311 71.7 [66.3, 76.6]2×10−1466.3
vs. VLM w/ goal UI36.917.3 27.6 18.2 542 68.1 [64.0, 72.0]7×10−1768.7
vs. VLM w/o goal UI49.017.5 10.4 23.1 665 73.7 [70.2, 77.0]1×10−3465.6
vs. Reference goal UI 21.539.51.1 37.9 610 35.2 [31.5, 39.2]2.9×10−1341.1
vs. Messy input UI77.94.5 0.4 17.2 824 94.5 [92.8, 96.0]7×10−17395.8†
Table10:Thefull1,000-scenebenchmarkre-judgedbyGemma-4-12B,anopen-weightmodelservedlocally.Win/Loss/Tie/Inc.
are percentages of all scenes and refer toOrganizeIt;n dec, the win rate and the interval are computed among decided pairs,
bytheprocedureofAppendixA.6,withHolmappliedacrossthetentests.ThelastcolumnrepeatsGPT-5.5’sdecided-pairwin
ratefromTable7forcomparison.ThePerception-onlyrowscover999scenesforbothjudges;allotherscover1,000.†GPT-5.5
judged the messy floor on the 100-scene representative set only.
The comparison is internal to one pipeline.Rows 1–
3 of Table 3 compareOrganizeItagainst ablations of
OrganizeIt. Every arm shares the goal image, segmenta-
tion,registration,refinement,executor,renderer,camera,and
judges, and differs only in the channel under test (§5.3). A
benchmark-level preference for DSL-shaped layouts, if one
existed, would act identically on all four arms and so could
not open a margin between them. The margins are also not
ordered by whether an arm writes a program:Perception-
onlyuses no program at all and loses on tidiness by38.9
points, which falls between the two program-writing arms
(32.9and39.7). If the evaluation were rewarding programs
assuch,theonearmwithoutaprogramwouldbetheoutlier,
and it is not.
The oracle row runs the other way.The single place the
annotation appears as a competitor is theReference goal
row, and there it beats us:60.4%to23.6%on tidiness. A
benchmarktiltedtowardourcompiledoutputwouldnotrank
that output below the annotated configuration by the largest
margininthetable.Whattherowshowsinsteadisajudgethat
prefers the human-curated layout to the machine-produced
one,whichisthedirectionanunbiasedevaluationofasystem
stillshortofhumanqualityshouldproduce.Thatthejudge’s
preferences are human-like rather than annotation-shaped is
established independently in §5.5: on the 100-scene subset,
VLM verdicts agree with human raters at a rate statistically
indistinguishable from human–human agreement, and those
raters saw only rendered images and never any part of the
DSL.
B Arrangement DSL: Syntax and Semantics
This appendix gives the full syntax and semantics of the ar-
rangementDSLsummarizedinTable1,thestaticchecksthat
decide whether a synthesized program is well formed, and
theevaluatorthatturnsaprogramintoatargetconfiguration.
It closes with statistics over the 16,865 relation declarations
that the system wrote across the 1,000 scenes of §5.3.B.1 Design Rationale
The language exists to make one distinction operational:
which properties of a depicted arrangement arestructural
andmustsurvivemetricestimation,andwhicharemeasure-
mentsthat estimation is supposed to supply. Three commit-
ments follow.
Relations own the structure; perception owns the num-
bers.Every relation separates a discrete part, fixed by the
VLM, from a continuous part, left open for perception. A
row of three items is declared once as a shared line plus an
even-spacinggroup;whatthespacingisneverappearsinthe
VLM’soutput.Thisiswhatletsthetwochannelsof§3.3and
§3.4 disagree about millimeters without disagreeing about
whether the row is a row.
Single assignment over pose variables.Each object ex-
posesexactlythreescalarvariables,o.x,o.y,ando.ψ;every
declaration publishes the write-set it claims, and each vari-
able must be claimed exactly once. A pose may therefore
be assembled from several relations, a keyboard’sxfrom
a shared column with the monitor and itsyfrom an abso-
luteplacement,whileremainingfreeofthesilentoverwrites
that make a chain of pairwise offsets ambiguous. Height is
deliberately not a variable:zfollows from the table plane
or from a declared support relation together with the recon-
structed geometry, so no declaration can put an object at an
unsupported height.
Well-formedness is decidable without geometry.Be-
cause write-sets and read-sets are declared rather than in-
ferred,inventorycoverage,define-before-use,andwritecon-
flicts are checked symbolically, before any mesh is touched.
A malformed program is rejected with the two declarations
that collide, which turns program synthesis into a loop the
VLM can close by itself (§B.4).
20

B.2 Program Form and Coordinate Conventions
A program is a JSON object with a single key,
constraints, holding an ordered list of relation dec-
larations; nothing else is accepted at the top level. Object
references are theobject_idstrings of the registered in-
ventory, and a declaration naming an unregistered identifier
isrejected.WritingSforthelistofdeclarationsstrippedofits
continuousargumentsandθforthosearguments,aprogram
is the pairP= (S, θ)of §3.3.
Positionsliveinthetableframe,seenfromtheuser’sside
of the table:xincreases to the right,yincreases away from
the user, and the table center is the origin. Yawψis the
rotationaboutthetablenormal,indegrees.Extractionemits
θintable-normalizedunits,wherethetableedgessitnear±1
oneachaxis,becausetheVLMreadsthegoalimageandnot
a ruler; grounding replaces those values with meters in the
same frame (§3.4). The skeletonScarries over unchanged,
so the normalized program and the grounded one are the
same program under two unit systems.
B.3 The Relation Vocabulary
Table 11 lists the twelve relation types with their read-sets,
write-sets,andthesplitoftheirargumentsbetweenSandθ.
Table1inthemaintextgroupsthembyfamily:table_x/y
coversthethreeabsoluteplacements,x/y_offset_from
the three offsets, andin_same_linethe two shared-
coordinate relations.
Two entries deserve comment.on_top_ofwrites no
pose variable at all: it declares that one object rests on an-
other, which fixes the supported object’s height and assigns
it to a stacking layer, while its planar variables must still
be written by other declarations; concentric stacking is ex-
pressedason_top_ofplusanoffsetofzero.in_holder,
bycontrast,writesallthreevariablesatonce,becauseinsert-
ing a pen into a cup determines position and yaw together;
an object placed this way therefore admits no further decla-
ration, not evenalign_axis.
Orientation.align_axistakesoneoffourdiscreteval-
ues.horizontalandverticalput the object’s long
axis alongxand alongyrespectively;anymarks an orien-
tation that carries no meaning, as for a plate or a bowl, and
leaves the downstream stages free;custommarks a visibly
off-axisplacementwhoseangletheVLMdoesnotattemptto
state,andistheonecaseinwhichalign_axiscontributes
a continuous field for perception to fill. This is the mecha-
nism behind the claim of §3.4 that off-axis orientations are
measured rather than named.
B.4 Static Well-Formedness
Acandidateprogramisacceptedonlyifitpassesfourchecks,
allofthemsymbolic.Completeness:everyregisteredobject
hasx,y, andψwritten.Single assignment: no variable is
written twice, within a declaration or across declarations.
Define-before-use: every variable a declaration reads was
written by an earlier one, which makes the anchor structure
a directed acyclic order rather than a system to be solved.
Layer consistency: an even-spacing group may not contain
bothobjectsofanon_top_ofpair,sincespacinganobjectagainst the very object it rests on is not realizable; shared-
line relations carry no such restriction and may cross layers,
so a mouse on a mousepad can still share a column with the
monitor.
Schema-levelconditionsarecheckedalongside:eachdec-
laration carries exactly the keys its type defines, the anchor
belongs to the group it anchors,orderis a permutation of
objects,spacingisnon-negative,andanobjectisnever
its own anchor.
Rejectionisreportedasamachine-readablecodetogether
with the offending declaration index; an over-definition ad-
ditionallynamestheearlierdeclarationthatclaimedthevari-
able, so the report identifies both ends of the conflict. That
report,therejectedprogram,andtheoriginalpromptarere-
turnedtotheVLM,whichmayretry,toamaximumofthree
attempts.
Across the 1,000 scenes of §5.3,994programs (99.4%)
were accepted on the first attempt. All6rejections were
the same check firing, an even-spacing group that mixed a
stacked object with its support, and all6were accepted on
thesecondattempt,sooneroundoffeedbackrepairedevery
rejected program. No program needed a third attempt, and
every program in the benchmark was ultimately accepted.
Thecheckthatfiresisalsotheonethelanguagecannotmake
unnecessary: completeness, single assignment, and define-
before-usearepropertiesoftheprogramtextthattheprompt
can and does teach, whereas layer consistency couples two
declarations through a stacking relation that may be several
linesapart,whichistheoneconditiontheVLMoccasionally
misses on a first pass.
B.5 Evaluation Semantics
Eval(S, θ)maps a well-formed program to a complete con-
figuration in two passes.
Pass 1: orientation.Everyalign_axisdeclaration is
resolved first, independently of the others, since it reads
nothing. Letwandhbe the object’s footprint extents along
the two table axes in its local frame. Thenanyyields0◦;
horizontalyields0◦ifw≥hand90◦otherwise;
verticalyields the complement; andcustomtakes the
angle supplied inθ, for which the ungrounded layout render
substitutes a fixed45◦placeholder. Yaw is resolved before
position because footprint spacing depends on how much
room a rotated object occupies along the spacing axis.
Pass 2: position.The declarations are then swept once in
order, each writing the variables it claims:
•table_x,table_y,table_xywrite their literal ar-
guments.
•x_offset_fromwriteso.x=a.x+dx, and
y_offset_fromandxy_offset_fromanalo-
gously.
•in_same_vertical_linewriteso.x=a.x
for every member other than the anchor;
in_same_horizontal_linedoes the same
fory.
•evenly_spaced_from_anchorpropagates out-
ward from the anchor in both directions alongorder.
21

Relation Reads Writes Discrete arguments (S) Continuous arguments (θ)
table_x—o.xobject x
table_y—o.yobject y
table_xy—o.x,o.yobject x,y
x_offset_froma.x o.xobject,anchor dx
y_offset_froma.y o.yobject,anchor dy
xy_offset_froma.x,a.y o.x,o.yobject,anchor dx,dy
in_same_vertical_linea.x o.xfor eacho̸=aobjects,anchor—
in_same_horizontal_linea.y o.yfor eacho̸=aobjects,anchor—
evenly_spaced_from_anchora.u o.ufor eacho̸=aobjects,anchor,order,axis:
x|y,mode:obj_center|
footprintspacing
align_axis—o.ψobject,axis:horizontal|
vertical|custom|anyyaw, whenaxisiscustom
on_top_of— — (support only)object,anchor—
in_holderh.x,h.y o.x,o.y,o.ψobject,holder—
Table11:Completerelationvocabulary.oistheconstrainedobject,atheanchor,htheholder,andu∈ {x, y}thedeclaredaxis.
Readsmusthavebeenwrittenbyanearlierdeclaration;writesmustbeunclaimed.ArgumentsintheScolumnarediscreteand
fixed by the VLM; those in theθcolumn are continuous and filled by perception.
The step between consecutive membersaandbis
δ(a, b) =sinobj_centermode andδ(a, b) =
s+ (e u(a) +e u(b))/2infootprintmode, wheres
is the declared spacing ande u(o)is the extent ofoalong
thespacingaxisuattheyawresolvedinpass1.Footprint
modethereforedeclaresanedge-to-edgegap,whichstays
collision-free when objects of different size share a row.
•on_top_ofhas no numeric effect.
•in_holdercopies the holder’sx,y, and yaw.
Becausesingleassignmentanddefine-before-usehold,the
sweep needs no iteration, no ordering heuristic, and no con-
flictresolution:eachvariableiswrittenonce,atthemoment
its declaration is reached, from values already present.Eval
is thus a deterministic function of(S, θ), and the configu-
ration it returns satisfies every declaration by construction
rather than by optimization.
Grounded evaluation.The grounded pass calls the same
evaluator on(S, ˆθ), with two differences. Extents are metric
rather than table-normalized, and yaw is supplied directly
fromtheregisteredgoal-sideposeofeachobjectratherthan
derivedinpass1,soalign_axiscontributesnonumberto
thegroundedconfiguration,anditsdiscretevalueactsearlier,
as a constraint on the render-and-compare pose search. The
result isQ∗.
B.6 A Worked Example
Sceneoi_0003holdsaplate,asliceofbread,acoffeecup,
a phone, and a carton of milk. The synthesized program is
thirteen declarations:
Listing1:Extractedprogramforoi_0003,withθintable-
normalized units. Eight declarations fix structure; five carry
the numbers that grounding overwrites.
{"type":"table_xy","object":"plate","x
":-0.10,"y":-0.35}
{"type":"align_axis","object":"plate","
axis":"any"}{"type":"on_top_of","object":"bread","
anchor":"plate"}
{"type":"xy_offset_from","object":"bread
","anchor":"plate","dx":0.0,"dy":0.0}
{"type":"align_axis","object":"bread","
axis":"horizontal"}
{"type":"in_same_horizontal_line","objects
":["plate","coffee_cup"],
"anchor":"plate"}
{"type":"x_offset_from","object":"
coffee_cup","anchor":"plate","dx
":0.42}
{"type":"align_axis","object":"coffee_cup
","axis":"any"}
{"type":"xy_offset_from","object":"phone
","anchor":"plate",
"dx":-0.48,"dy":-0.12}
{"type":"align_axis","object":"phone","
axis":"vertical"}
{"type":"in_same_vertical_line","objects
":["phone","milk"],"anchor":"phone"}
{"type":"table_y","object":"milk","y
":0.55}
{"type":"align_axis","object":"milk","axis
":"vertical"}
The program exercises most of the vocabulary. The plate
anchors the scene absolutely. The bread is stacked on it and
placed concentrically, which is whyon_top_ofappears
alongside a zero offset rather than instead of one. The cup
shares the plate’s row, so only itsxis free and a single-axis
offset supplies it. The milk shares the phone’s column, so
onlyitsyisfreeandtable_y,nottable_xy,suppliesit,
because the two-axis form would claimxa second time and
be rejected. Each of the five objects hasx,y, andψwritten
exactly once.
Grounding leaves all thirteen declarations untouched and
rewrites the eight numbers they carry, as Table 12 shows.
Refinement (Appendix D) then moves the milk1cm to-
ward the user to clear the table margin, by changing the one
22

Declaration Field Extracted Grounded (m)
table_xy(plate)x−0.10−0.063
y−0.35−0.156
xy_offset_from(bread)dx0.00 0.000
dy0.00 0.000
x_offset_from(coffee_cup)dx0.42 0.197
xy_offset_from(phone)dx−0.48−0.278
dy−0.12 +0.001
table_y(milk)y0.55 0.283
Table12:ContinuousparametersofListing1beforeandafter
grounding.TheVLM’sseedsserveonlythelayoutrenderof
§3.4;thephone’syoffsetshowswhy,movingfromaguessed
−0.12toameasured+1mm,whichisthegoalimagesaying
that the phone in fact sits in the plate’s row.
number inθthat no other declaration reads. Every other pa-
rameter is left alone, and in the executed layout the cup’sy
equals the plate’syand the milk’sxequals the phone’sx
exactly, as declared.
B.7 Corpus Statistics
Across the 1,000 scenes of §5.3 the system wrote 16,865
declarations,16.9perprogramonaverage(median16,range
8to39) over7.45objects. Table 13 gives the breakdown.
Relation Count Share
align_axis7,325 43.4%
table_xy2,124 12.6%
in_same_horizontal_line1,639 9.7%
x_offset_from1,542 9.1%
xy_offset_from1,534 9.1%
on_top_of731 4.3%
evenly_spaced_from_anchor625 3.7%
in_same_vertical_line546 3.2%
y_offset_from331 2.0%
table_y233 1.4%
in_holder125 0.7%
table_x110 0.7%
Table 13:Relation usage overthe 1,000 extractedprograms.
Every object receives exactly one orientation declaration
unlessin_holderplaces it, which writes yaw itself. The
two counts close exactly:7,325align_axisplus125
in_holderdeclarations account for all7,450objects in
the benchmark. This is an independent check that the sin-
gle assignment invariant held on every program the system
wrote. This is also whyalign_axisaccounts for43.4%
of all declarations, and why its distribution is informative
on its own:45.5%of objects areany,26.4%vertical,
24.5%horizontal, and3.6%custom. That last figure
is small but not negligible:261objects across the bench-
mark are placed at an angle the VLM declines to name and
perception measures instead.
Structural relations outnumber absolute placements.
Shared lines, even-spacing groups, and offsets account for
36.9%ofdeclarationsagainst14.6%forthethreetable_ *forms, so the typical object is positioned relative to an-
other object rather than to the table, which is the behavior
the synthesis prompt of §3.3 asks for. Among even-spacing
groups,footprintmode is chosen605times against20
forobj_center.
Because parameter-free relations expose nothing for
grounding or refinement to adjust, they are a direct test of
the claim that the program survives the metric stages. Over
the2,185shared-line declarations in the executed layouts,
the residual, the spread of the shared coordinate within a
declared line, is exactly zero in every case.
Expressivity.The relation set is deliberately axis-aligned,
and that is its main limitation. Structure that is neither axis-
parallel nor concentric, such as a diagonal row or a radial
layout, has no dedicated relation and is written as a chain of
offsets, which reproduces the positions but does not record
thattheyformonestructure,sorefinementisfreetotreatits
membersindependently.Off-axisorientationishandled:the
261customdeclarationsaboveareexactlythedepictedan-
glesthatfalloutsidetheaxis-alignedset,andperceptionmea-
surestheminsteadoftheVLMnamingthem.Naminghigher-
order non-axis-aligned structure is left to future work. What
the DSL does and does not determine about the benchmark
is a separate question, treated in Appendix A.9: a scene’s
objectinventoryisfixedbeforeanyprogramiswrittenforit,
and no evaluated system is ever shown a declaration.
B.8 The Relaxed Variant Used by the Ablations
TheVLM w/ goalandVLM w/o goalablations of §5.3 must
state every metric value themselves, since they have no per-
ception channel to fillθ. Two provisions keep that com-
parison fair rather than merely harder. Their prompt sup-
plies each object’s true mesh dimensions, so a spacing can
be chosen against real sizes instead of guessed ones. And
align_axisexposes a fifth axis value,delta, which
takes a numericdelta_degargument and rotates the ob-
ject by that angle from itscurrentyaw in the observation.
Thisreplacesthecustomvalue,whichisunavailabletothe
ablations:whereoursystemmarksanoff-axisorientationfor
measurement, the ablations state the angle. The rest of the
language,thestaticchecks,andtheevaluatorareunchanged,
soallthreesystemsproduceprogramsinthesameclassand
differ only in where the numbers come from.
C Metric Grounding from Generated Goals
Extraction (§3.3) fixes the skeletonSand leavesθopen.
This appendix describes how the perception channel closes
θfrom the goal image. Three problems have to be solved in
order: which pixels of the generated image belong to which
registered entity (§C.1), what metric geometry those pixels
imply once the image is given a depth and each mesh a
pose (§C.2), and how each open field of each declaration is
computed from that geometry (§C.3).
The governing constraint throughout is that perception is
never allowed to decide the arrangement. It measures quan-
tities; which quantities matter, and how they compose into
poses, is fixed byS. A consequence worth stating early is
that a failure of association or registration degrades a value
23

rather than the structure: a mis-measured spacing leaves a
row a row.
C.1 Entity–Mask Association
Goal-sidesegmentation.Thegoalimageissegmentedby
thesametabletopperceptionstackusedontherealobserva-
tion, prompted with the names of the registered inventory,
andyieldsasetofcandidateitemmaskstogetherwithagoal-
side table mask. At this point these are regions, not entities.
Theycarrynoidentity,andageneratedimagegivesnoguar-
antee that they correspond one-to-one with the real inven-
tory: the generator duplicates objects, merges neighboring
onesintoasingleblob,distortssilhouettes,andoccasionally
invents an object that was never on the table.
The layout render.Association is made tractable by giv-
ingtheVLMasecondviewofthesamearrangementwhose
inventoryisauthoritative.Theextractedprogramisevaluated
withtheVLM’sownnumericseeds,andeveryreconstructed
mesh is drawn top-down at the resulting pose and scale, to-
gether with each object’s metric bounding box in the table
frame. The render is therefore approximately faithful to the
depictedlayout,sinceitisthesameprogram,whilecontain-
ing exactly the registered objects, each already named. It is
a bridge from the symbolic program to something the VLM
can compare against pixels.
Assignment.A single VLM call receives the layout ren-
der, the program, the goal image with its candidate masks
numbered, and the real observation with its own numbered
masks,andreturnsonegoalmaskperentity.Theresponseis
validated against the inventory before it is accepted, and the
assignment is written back onto each entity as its reference
mask together with the identifier of the raw mask it came
from.Thatidentifier,notthemaskpixels,iswhatlaterstages
use to test whether two entities were given the same region.
Many-to-oneisallowed,andone-to-manyisnot.Theas-
signmentisdeliberatelynotamatching.Severalentitiesmay
be assigned the same mask, which is what happens when
the generator draws a stack as one silhouette or merges two
adjacentobjects;masksthatnoentityclaimsaresimplydis-
carded,whichishowahallucinatedobjectleavesthepipeline
without ever reaching the program. What cannot happen is
an entity receiving no mask, since the inventory contract
requires every registered object to be assigned.
Across the 1,000 scenes of §5.3 the7,450entities were
assigned7,310distinct goal masks. Sharing is real but un-
common:262entities (3.5%) share their mask with at least
oneother,concentratedin110scenes(11.0%),andtheshared
groupsare small:107pairs,12triples,and3groupsoffour.
Sharing is not treated as a failure; §C.3 shows how the pro-
gram supplies what a shared footprint cannot.
C.2 Goal-Side Geometry and Pose Candidates
Depth,and whyitmustbe rectified.Thegoalimagehas
no measured depth, so a monocular estimate is computed
at the goal image’s intrinsics. A monocular estimate is only
approximately metric, and its error is dominated by an un-
known scale and offset rather than by shape. We thereforefit a single affine correction,d′=a d+b, defined by the
requirement that thevisible table surfaceland on the world
table planez= 0.
The fitting region is the set of pixels that are bare table
inbothimages: the goal-side table mask minus every goal-
side item mask, intersected with the real table mask minus
everyrealitemmask.Restrictingtotheintersectionmatters,
because a pixel that is table in the generated image but oc-
cupied in the real one is not evidence about the plane. At
least200such pixels are required. Under the camera model
each pixel’s world height is affine in its depth, so imposing
z= 0overtheregiongivesanoverdeterminedlinearsystem
in(a, b); it is solved by least squares, then refit once on the
residual inliers, keeping pixels within3.5median absolute
deviations so that a few mis-segmented pixels cannot drag
the plane. The corrected depth is clipped to[50,5000]mm,
and the residual table height before and after correction is
recorded for inspection.
The appeal of this construction is what it doesnotneed.
It requires no correspondence between real and generated
objects, no known object scale, and no assumption that the
generator preserved the viewpoint exactly, only that some
bare table is visible in both images. Together with the goal
RGB, the result is a pseudo-RGB-D observation expressed
in the real table frame.
Registration.Each entity’s reconstructed mesh is regis-
tered against that pseudo-RGB-D observation within its ref-
erence mask. Because the depth is only approximately met-
ric and generation can alter apparent size, the search is over
scale as well as pose. The registration returns a per-object
pre-pose in the camera frame, which is transformed into the
world frame.
A pre-pose whose translation disagrees with the image is
nottrusted:theregisteredtranslationiscomparedagainstthe
worldpointobtainedbyaveragingthedepthovertheentity’s
reference mask, and if the two differ by more than10cm
the mask-depth point is used instead. This catches the case
where registration locks onto the wrong depth layer, which
thesubsequentorientationsearchcannotrecoverfromonits
own because it holds translation fixed.
DecidingSE(2)orSE(3).Mosttidyingleavesobjectsup-
right, and searching the full orientation space for those ob-
jects invites a physically absurd but photometrically plausi-
ble answer, such as a plate scored as if standing on edge.
Beforetheorientationsearch,aVLMisthereforeshownthe
pairedrealandgoalviewsandasked,perobject,whetherthe
depicted current-to-goal transform is a planar reorientation,
SE(2), or a genuine reorientation out of the plane,SE(3).
The verdict gates the candidate set rather than the result,
and the default when the verdict is missing or unparseable
isSE(3),sothedefaultwidensthesearchinsteadofsilently
constraining it.
Candidate set.Orientation is chosen by render-and-
compare over a discrete set. The full set is the six canonical
baseorientations,oneforeachfaceoftheobject’sbounding
box that can point down, each swept over12yaws at30◦,
plus the registration pre-pose. The set is then pruned:
24

•AnSE(2)object keeps only the single base orientation
closest to its current gravity-stable face, swept over yaw,
anddropsthe pre-pose, since a planar move is precisely
the case in which the tracked 3D rotation should not be
trusted.
•AnSE(3)object keeps the whole set, with the pre-pose
servingasthecandidatethatnodiscretizationcanexpress.
•Ahorizontalorverticaldeclaration in the pro-
gram then keeps only candidates whose projected long
axis falls within30◦of the corresponding table axis. If
no candidate satisfies the constraint the filter is dropped
rather than the object, so an unsatisfiable declaration de-
grades the search instead of failing the scene.
ThisiswhereadiscreteargumentofSactsonperception:
theaxisvaluechosenbytheVLMdoesnotsupplyanumber,
it removes candidates.
Scoring.Eachcandidateisrenderedatthefixedtranslation
and scored against the goal image inside the reference mask
by
C=C mask+C depth + 0.2C color,
lowesttotalwinning.C mask= 1−IoUbetweentherendered
silhouetteandthereferencemask.C depthisthemedianabso-
lutedepthdifferenceovertheiroverlap,inmillimeters,scaled
by10−3andcappedat1.C colorcomparesspatialcolorlay-
outrather than color: the object’s bounding box is divided
into a2×2and a3×3grid, the mean LAB color of each
cellistaken,eachsignatureiscenteredbysubtractingitsown
mean,andthetwosignaturesarecomparedcell-wise;thetwo
grid resolutions are averaged. Centering is what makes this
usable on generated pixels. The generator shifts an object’s
overall color and lighting freely, but it preserves which end
of a mug is darker, and that is the part that disambiguates a
180◦yaw when silhouette and depth cannot.
Thewinningcandidatesupplieseachentity’sgoalorienta-
tion.ItsrotationisthemeasuredyawthatAppendixBrefers
to as overridingalign_axisin the grounded evaluation,
and its center is the entity’s goal-side position.
C.3 Filling Program Parameters
Footprints.Thecorrectedgoaldepthisback-projectedinto
worldpoints,andeachentity’spointsarethosefallinginside
its reference mask. Masks on generated images bleed onto
whatever lies behind the object, so the points are cut on the
far side first: the masked depths are histogrammed in1cm
bins, bins holding at least10%of the peak count are treated
as occupied, and everything beyond the first gap of two or
more empty bins past the dominant cluster is discarded as
background.Theaxis-alignedboundingboxofthesurviving
points gives the entity’s footprint, a center and a range on
eachtableaxis.AllofthesecrossintotheDSLframeatthis
point and once only, so every relation below composes in
DSL coordinates rather than mixing frames.
Concentric groups.An object resting concentrically on
another is declared ason_top_ofplus a zero offset, and
its footprint is the less reliable of the two: a slice of bread
on a plate occupies few pixels and sits at a depth barely
distinguishable from the plate’s. Entities linked by a zerooffset (below1.1cm) are therefore pooled, and the whole
group adopts the footprint center of whichever member has
thelargestreferencemask.Thedeclaredconcentricityisthus
realizedbyconstructionratherthanmeasuredtwiceandrec-
onciled.
Per-relation filling.The program is then traversed and
each open field is written:
•table_x,table_y,table_xytake the correspond-
ing component of the entity’s footprint center.
•The offsets take the difference of the two entities’ foot-
print centers along the relevant axes. An offset the VLM
authored as zero is kept at exactly zero, so concentricity
survives as an equality rather than as a small measured
residual.
•evenly_spaced_from_anchorhasitsmodesetto
footprintand itsspacingmeasured edge-to-edge.
Groupmembersarefirstdeduplicatedbyreferencemask,
so a merged silhouette contributes one entity rather than
several, then sorted along the declared axis; the spacing
istheminimumgapbetweenconsecutiveentities.Taking
the minimum rather than the mean matters because the
declaration will re-space the whole group uniformly: the
mean would let one loosely drawn pair inflate the row
until it runs off the table, whereas the tightest observed
pairisbyconstructionachievable.Agroupthatcollapses
to a single entity falls back to1cm.
•align_axiswith axiscustomis filled by the ori-
entationchosenin§C.2.Theremainingrelations(shared
lines,on_top_of,in_holder)exposenocontinuous
field and are passed through untouched.
Entitiesthatshareafootprint.Ifanentityanditsanchor
wereassignedthesamereferencemask,theirmeasuredcen-
ters are identical and the difference between them is zero,
whichwouldcollapsethetwoobjectsontoeachother.There
is nothing to measure in this case, and the system does not
pretendotherwise:theoffsetinsteadkeepsthevaluetheVLM
authored, converted from the normalized DSL scale to me-
tersagainstthetable’sextentonthataxis.Thisistheconcrete
mechanism behind the claim of §3.4 that the program, not
the registration, separates entities sharing a mask: the262
entities of §C.1 are placed relative to one another by the
depicted structure, while their common footprint still fixes
where the group as a whole sits on the table.
Output.Theresultisthesameskeletonwithθreplacedby
themeasuredvalues ˆθ,inmeters.Itiswrittenoutbeforeany
feasibilityreasoninghasbeenapplied,anditisthisunrefined
program that Appendix D takes as input.
D Relation-Preserving Layout Refinement
EvaluatingthegroundedprogramgivesQ∗,theconfiguration
the goal image depicts as measured through real geometry.
It need not be physically realizable. Reconstructed meshes
differ in size from the assets they stand for, the monocular
depth of Appendix C is only approximately metric, and the
generator freely draws objects overlapping or half off the
table. The refinement stage removes those defects.
25

Thedifficultyisthattheobviousformulationisthewrong
one. If the declared relations are turned into penalty terms
and minimized against a collision term, then relations and
feasibilitycompete,andthesolverisfreetobuyamillimeter
ofclearancebybendingarow,exactlythefailurethearrange-
ment program exists to prevent. Our solver is therefore built
onadifferentdivision:therelationsthatcarrynocontinuous
parameter are madeunbreakable by construction, and only
theparameterizedonesareallowedtoabsorbthecorrection.
No force in the system can break the former, because the
displacement that would break them is not representable.
The variables are relation groups, not objects.The
solverdoesnotoptimizeper-objectpositions.Foreachtable
axisindependently,objectsaremergedbyunion–findaccord-
ing to the program:on_top_ofandin_holdermerge
their two objects onbothaxes, so a stack is a single rigid
bodyintheplane;in_same_vertical_linemergesits
members onxonly, andin_same_horizontal_line
onyonly. Each resulting group is one scalar variable per
axis,andeveryobjectinitmovesbyexactlythesameamount
along that axis.
This is what makes the refinement relation-preserving. A
sharedlinecannotbendbecauseitsmembersdonothavein-
dependentcoordinatesonthesharedaxis;abookcannotfloat
off the plate it rests on because the two share both coordi-
nates.ThesearepreciselytherelationsthatAppendixBlists
as exposing no field inθ: there is nothing for refinement to
adjust,andcorrespondinglynowayforittointerfere.Across
the 1,000 scenes of §5.3 all856stacked or inserted pairs re-
ceivedbit-identicaldisplacements,andall3,664shared-line
member pairs received bit-identical displacements on their
fused axis.
The same fusion has a consequence for collisions. If two
objects aredirectlyrelated by a line or a stack, a separating
forcebetweenthemalongthefusedaxiswouldcancelinside
their shared variable and merely waste a step, so that axis
is frozen for that pair. The test is a declaration naming both
objects, not transitive membership in the same group: two
rowsthathappentoshareananchordonotfreezeeachother’s
members.
Four forces.Everything else is expressed as a force on
these variables. The forces are not all gradients of a single
energy, which is deliberate, since two of them are more nat-
urally written as forces than as potentials, and it is why the
layout is relaxed by explicit stepping rather than minimized
by a quasi-Newton method.
•Springs.Everyoffsetrelation,andeveryconsecutivelink
of an even-spacing group, becomes a spring whose rest
length is the value measured in Appendix C.3. These are
theonlyrelationspermittedtostretch,andstretchingthem
is how the configuration makes room.
•Collision.Contacts are evaluated on two representations
atonce:thereconstructedmeshatitsgoalpose,complete
but approximate, and the observed partial point cloud
carried to the same goal pose, sensor-grounded but in-
complete. Both are rasterized to5mm cells. For a pair,
theclearanceisasweptquantity:binbothobjectsbycellrow along the perpendicular axis and take the tightest
facing-edge distance over the rows they share. The force
is proportional to how far that clearance falls short of
the target, applied along the separating axis. The swept
clearance is monotonic in separation, whereas a sum of
per-cell penetrations is not; monotonicity is what keeps
explicit stepping from settling into a limit cycle under
deepoverlap.Thetargetisaimed1mmbeyondtheclear-
ance the layout is actually judged on, so that the residual
deficitinherenttoaforcebalancelandsinsidethatmargin
and the true clearance still clears.
•Table boundary.A soft wall acts at a3cm inset from
the table edge, with aflooron its magnitude: an object
pastthemarginfeelsatleastafixedinwardforcehowever
hard its neighbors pull, so internal springs cannot wedge
it permanently off the table. It is not a hard projection.
Anobjectisonlyeverdraggedbacktothemarginline,so
a scene that genuinely does not fit settles into a bounded
oscillation around that line rather than being reported as
solved.
•Even spacing.The consecutive springs already make
a row approximately even. A further force makes it
enforced: the group’s gaps are measured edge-to-edge,
membersareorderedbytheircurrentpositionsratherthan
the declared order, since relaxation may have reshuffled
them, and each gap is pulled toward the group’s current
mean gap by an equal and opposite pair of forces, so the
row equalizes without its center drifting.
Relaxation.Integration is overdamped, with no mass and
no velocity.Each step evaluatesall four forcesat thecurrent
configuration, sums each object’s force onto the group vari-
ables it belongs to, and displaces every variable by a fixed
multipleofthatforce,clampedto2mmperaxis.Theclamp
keeps a deep initial overlap, whose force is enormous, from
teleporting an object across the table, and it makes the dy-
namicslocal:movingoneobjectonlychangesitsneighbor’s
spring force at thenextevaluation, so a disturbance ripples
outward one hop per step and the layout is watched relaxing
rather than solved in one shot.
The step budget is a ceiling of500, not a fixed cost. The
loop exits the step the layout is clean at the true clearance,
whichistheonlyusableterminationtest:thebalancebetween
springs and contacts jitters at sub-millimeter amplitude in-
definitely, so a small-force criterion would never fire.
Verdict and outputs.The relaxed configuration is then
re-checked at the true thresholds with no solve margin, and
is reported as residual if any contact or boundary violation
survives. A second, independent check re-derives the layout
from the written-out program and re-tests it, together with
the blocking predicate the execution planner of Appendix E
willlateruse;disagreementmarksthescenedegradedrather
than aborting it, leaving the decision to the offline verifier.
Refinement writes the layout in two forms. One is ab-
solute, consumed by execution. The other re-expresses the
relaxed layout as an arrangement program: the topology is
untouched, with every relation, anchor and axis exactly as
extracted, while the metric values are re-measured from the
26

relaxedposes,witheachabsoluteanchorandeachoffsettak-
ing its achieved value and each even-spacing group taking
its relaxed mean gap. This second form is what makes the
claimof§3.5checkableafterthefact:itisthesameSwitha
different ˆθ.
Behavior on the benchmark.Refinement is cheap and
usuallygentle.Themedianscenerelaxesin14stepsandthe
ninetieth percentile in70;13of the 1,000 scenes run to the
500-step ceiling.970scenes pass both checks, and30are
marked degraded. Marking is a record, not a filter: every
scene is executed, judged, and reported, so no result in this
paper is computed on a subset selected by the refinement
stage.5,068of the7,450objects (68.0%) move at all, and
those that do move by a median of15.9mm and a ninetieth
percentile of82mm.
The division of labour betweenSandθis visible in the
same numbers. Of the4,941continuous offset fields in the
benchmark,60.9%come through refinement unchanged to
within0.1mmandthemedianchangeiszero,butthenineti-
eth percentile is31.7mm and the ninety-ninth is116mm:
the springs do stretch, and stretch a long way when a scene
is crowded. Meanwhile the relations with no parameter to
stretch, every stack and every shared line, are preserved ex-
actly, in every scene. Feasibility is bought entirely out of
θ.
E Dependency-Aware Execution Planning
Arefinedlayoutsayswhereeveryobjectendsup,notinwhat
order to put it there. Order matters because a tabletop is its
own workspace: an object cannot be lifted while something
rests on it, and cannot be set down where something still
stands. Some scenes admit no ordering at all without tem-
porary displacement; two objects that must swap places are
the smallest example. The planner must therefore be able to
moveanobjectsomewherethatisneitheritsstartnoritsgoal.
E.1 Dependency Graph Construction
Each object is represented on two substrates at once: the
reconstructed mesh, complete but only as good as the re-
construction, and the observed partial point cloud, sensor-
grounded but incomplete. Both are carried at the object’s
current pose and at its goal pose, so every test below can be
asked of either geometry.
We write an edge(i, j)to mean thaticannot be handled
untiljhasbeen.Edgescomeinthreekinds,producedbyfive
tests.
Departure edges.icannot leave where it is. An object
that something rests on cannot depart first, so the current
support graph contributes an edge from the lower object to
eachobjectonit.Independently,anobjectmaybepinnedby
anoverhangthat rests on nothing: for each5mm cell ofi’s
footprint we ask whether another object occupies the10cm
slab directly abovei’s surface there, and a blocker that does
so in even one cell preventsifrom being lifted straight out.
This is what stops the planner from sliding a keyboard out
from under a monitor arm.Arrival edges.icannot be placed yet. Anything currently
standing in the column abovei’s goal region blocks it, be-
cause the executor brings objects down from above; the test
runsoverthefullcolumnratherthanafixedslab,soabottleis
not planned into the space beneath a lampshade. Separately,
agoalthatiswithin4cmofanobjectthathasnotyetmoved
is refused, on the grounds that placingithere would con-
sume the access the gripper will need for its neighbor later.
Finally, ifi’s goal rests on another object, that support must
arrivefirst.Thisistheonlyedgekindthatrecordsapositive
prerequisite rather than an obstruction.
Both substrates, then merged.Every geometric test is
runtwice,onceonthemeshandonceontheobservedcloud,
and the two edge sets are merged and deduplicated. The
two disagree in opposite directions and that is the point: a
reconstruction failure invents blockers the real scene does
not have, while the partial cloud misses blockers it never
observed. Taking the union is conservative, and when the
mesh proves untrustworthy the planner can fall back to the
cloud alone (§E.3).
One consistency pass runs before the search. Two objects
can each appear to block the other’s departure, which is ge-
ometricallyimpossibleforagenuinestack;whenthecurrent
support graph names one as resting on the other, the contra-
dictingedgeisdropped,andwhenitnamesneither,bothare,
since the pair is an artifact of overlapping reconstructions.
Relations that the geometry cannot see.Insertion is in-
visibletooccupancyreasoning,sotwofactsareinjectedfrom
theprogram.Eachin_holderdeclarationbecomesagoal
supportedge,becausetheholdermustbestandingatitsgoal
before anything is dropped into it. And a holder and its con-
tentsareexemptedfromeachother’sgoal-occupancytest,in
both directions: without the reverse exemption a pen cup is
reported as blocked by the very pens that can only arrive by
being placed inside it, a dependency nothing can discharge.
E.2 DFS with Buffer Moves
Thegraphisafunctionofthecurrentarrangement,notafixed
input. Every move changes what occupies which region, so
thesearchrebuildsitfromscratchateachnode;Algorithm1
is stated in those terms.
Whichmovesareoffered.Objectswithnooutgoingedge
arereadyandareofferedasdirectgoalmoves.Ifnoneexists
thearrangementcontainsacycle,andthecycleisbrokenby
displacing a member to a temporary pose. Two restrictions
apply to that choice. A member that is itself blocked from
departing cannot be the one to move. And a buffer move is
only offered against a dependency it can actually discharge:
displacinganobjectneversatisfiesanarrivaledge,sincethat
edge means another object is stacked on this one and needs
itatitsgoal,andofferingitanywaymakesthesearchshuffle
the same object indefinitely while the object waiting on it
never proceeds.
Buffer moves are enumerated after the direct goal moves,
so the search reaches them only by backtracking and prefers
planswithoutdetours.Theyarenonethelessenumeratedfrom
the very first node rather than only once nothing can move
27

directly.Deferringthemisatrap:bythetimenodirectmove
remains, the objects that have already gone to their goals
have taken the free table space with them, and the scene no
longer has room for the detour it needed at the start.
Choosingabufferpose.Abufferposeisfoundbysweep-
ing the table inSE(2), in2cm cells and90◦yaw steps, for
aplacementthatclearseveryotherobject’scurrentfootprint
by4cm and also clears the goal region the move is meant
torelease,preferringposesneartheobject’scurrentposition
so the detour stays short. The chosen pose is then dropped
vertically to rest on the table.
Search control.Distinct move orders reach identical ar-
rangements,soaplaindepth-firstsearchre-derivesthesame
dead end once per permutation that reaches it, which is ex-
ponential on a scene with a few stacks. The search therefore
memoizesstatesithasprovedhopeless,keyedbythearrived
flagsandtheobjectposesroundedtothemillimeter.Thekey
records the depth at which the state failed, because a state
that failed with few moves left may still succeed with more.
A branch is capped at64moves, and the whole search is
given a10s wall clock, on the argument that a scene that
does not solve quickly does not solve at all.
Lastresort.Acyclemadepurelyofdepartureedgescannot
occur among convex objects; it requires a member that is
simultaneously the top and the bottom of the ring, which
happenswhenanon-convexobject’scanopyreadsasresting
on its neighbor. In that case the spurious block the canopy
imposes on the object directly beneath its apex is released
as an edge, the analysis is re-run normally so the search still
decidesforitselfwhatthefreedobjectdoes,andtheresulting
step is flagged for manual review rather than presented as
verified.
Algorithm 1: DFS execution planning
Require:current and goal geometry on both substrates
Ensure:ordered plan of {goal, buffer} moves, or failure
1:Solve(state)
2:ifall objects arrivedthen
3:return[ ]
4:end if
5:G←BuildGraph(state){3 edge types, both sub-
strates}
6:R←objects with no outgoing edge inG
7:ifR̸=∅then
8:A← {GoalMove(o) :o∈R}
9:else
10:A← {BufferMove(b) :bin a cycle ofG,bfree to
leave}
11:end if
12:for alla∈Ado
13:plan←Solve(Apply(state, a))
14:ifplan̸=failurethen
15:return[a] +plan
16:end if
17:end for
18:returnfailureE.3 Composite Moves, Fallbacks, and Behavior
Stacks that travel together.Treating every object inde-
pendently makes the planner disassemble arrangements that
need not be disturbed. A plate of bread whose contents sit
on it both before and after tidying would be unloaded item
by item to buffers, the bare plate moved, and the contents
replaced. That is many moves, heavy buffer pressure, and
not how a person moves a plate of food. Such a stack is in-
stead solved as two nested problems. In the outer problem
thebaseandthechildrenthatrestonitinbotharrangements
collapse into one rigid composite that travels to the base’s
goal in a single move, carrying its children at their current
relativeposes.Intheinnerproblem,withthebasestandingat
its goal, the children are shuffled into their own goal poses,
buffering across the whole table if they block each other.
Only children present on the base in both arrangements ride
along;onethatjoinsorleavesthestackisplannednormally,
and stacks deeper than two levels fall back to flat planning.
Fallbackladder.Theplannerisrunasaladder,eachrung
tried only if the previous returned no plan: the full graph
from mesh and cloud together; then the cloud alone, which
is the right answer when a reconstruction is bad enough to
invent blockers; then the deadlock release described above;
and finally the same search with the access-clearance rules
disabled, which trades the gripper-access margin for a plan.
Onthebenchmark.Everyoneofthe1,000scenesof§5.3
yieldsaplan.Planscontain8.07movesonaverage(median7,
ninetiethpercentile11,longest65),comprising7,334direct
goal moves,600buffer moves, and134composite moves.
Detours are common but small:378scenes (37.8%) need at
leastonebuffermove,andthosethatdoaverage1.59ofthem,
though one crowded scene needs57. Composite moves fire
in102scenes (10.2%). No plan in the benchmark contains
a step produced by the deadlock release, so that rung of
the ladder, which is the only one whose output is not fully
verified, never determined a result we report.
F Implementation Details and Prompts
F.1 Computing Infrastructure
Hardware and software.Experiments run on a worksta-
tionwithanNVIDIAGeForceRTX5090GPU,anIntelCore
Ultra 9 285K CPU, 64GB of system memory, and Ubuntu
24.04 LTS. Mesh reconstruction (RecGen) and pose esti-
mation (RGBTrack) are the exception: rather than running
inline they are reached as inference services, whose worker
fleet spans two hosts, this workstation and a second ma-
chine with an NVIDIA RTX Pro 6000. The timings of §A.5
are therefore not those of a single-GPU deployment. The
software stack is Python 3.11 with PyTorch 2.8.0+cu128,
torchvision 0.23.0+cu128, torchaudio 2.8.0+cu128, Triton
3.4.0, and CUDA runtime 12.8.90.
Simulation.Twosimulatorsareused,eachmatchedtothe
setting it evaluates. The head-to-head comparison with SG-
Bot (§5.2) runs inside SG-Bot’s own PyBullet 3.2.7 envi-
ronment, so that both systems are executed and rendered
by the baseline’s native pipeline. All remaining simulated
28

experiments run in RoboTwin (Mu et al. 2025), built on
SAPIEN 3.0.0b1 (Xiang et al. 2020), at commit668952b
(11 February 2026).
Perception components.We use the public releases of
SAM 3 (Carion et al. 2025), Depth Anything 3 (Lin et al.
2025), RecGen (Zadaianchuk et al. 2026), RGBTrack (Guo
and Yu 2025), and AnyGrasp (Fang et al. 2023), each
as distributed by its authors during the experiment win-
dow below and used unmodified: no component was re-
trained or fine-tuned for this work. Monocular depth uses
theDA3METRIC-LARGEcheckpoint,thevariantfine-tuned
for metric monocular depth.
Hosted models.The system calls hosted models rather
than locally trained networks. All experiments were run be-
tween May and July 2026, using each model as deployed at
the time: GPT-5.5 for reasoning and GPT-Image-2 (OpenAI
2026) for image generation, with Gemini 3.1 Pro, Claude
Opus 4.8, and Claude Sonnet 5 used only as judges.
Samplingconfiguration.Allcallsuseeachprovider’sde-
fault sampling parameters; we set no temperature, top-p, or
seed. GPT calls use medium reasoning effort, except for
latency-sensitivemodules,whichuselow;ClaudeandGem-
ini calls use their default reasoning effort. Because these
models are sampled rather than run deterministically, re-
peated runs need not reproduce identical programs. Ran-
domnessinourpipelinethereforeoriginatesinprovider-side
sampling rather than in any seed we control. To keep com-
parisons paired, one goal image is generated per scene and
shared across all compared variants (§5.3).
F.2 Scene Parsing and Geometry
The scene is parsed once, before any reasoning about ar-
rangement. The stage must deliver a persistent inventory:
every tabletop object as a named entity carrying a mask,
an observed partial point cloud in the table frame, a com-
plete mesh at metric scale, and a current 6-DoF pose. Ev-
erything downstream refers to these entities, which are the
object_idvaluestheprogramiswrittenover,themeshes
the layout render draws and registration aligns, and the two
geometricsubstratesthatrefinementandexecutionplanning
reason with.
Open-vocabularysegmentation.Oneroutinesegmentsa
tabletopimageintoatablemaskandasetofitemmasks,and
it is deliberately limited to that: it performs no matching, no
depth estimation, no reconstruction, and no pose reasoning.
The same routine is applied to the real observation here and
to the generated goal image in Appendix C.1.
AVLMfirstproposesEnglishsegmentationpromptsfrom
theimageitself,seededwiththescene’sobjectlistandasked
for synonyms and more specific variants, since an open-
vocabulary segmenter responds better to “milk carton” than
to “container”. The proposals are merged with the seed and
filteredagainstastoplistthatremovesbothuselesslygeneric
nounsandthepartsofthescenethatarenottabletopobjects:
table, desk, background, shadow, robot, gripper, hand. At
most32prompts survive, and the generic promptobject
is appended afterwards, so the catch-all enters exactly once,underourcontrol,ratherthancrowdingoutspecificprompts
duringexpansion.SAM3(Carionetal.2025)thensegments
the image against that vocabulary.
Three cleanup passes follow, in order. An over-
segmentationmergeshowsthelabeledoverlaytoaVLMand
askswhichinstanceidsbelongtoonephysicalobject,which
repairsthecommonfailureofamuganditshandle,orabox
and its lid, arriving as separate instances. An overlap pass
then merges pairs whose masks coincide by at least70%of
thesmallermask,iteratinguntilnosuchpairremains,which
removes duplicates left by two prompts naming the same
thing.FinallyaVLMfilterdropsinstancesclearlynotonthe
tabletop.
Observed geometry.The calibrated depth map is back-
projected with the camera intrinsics and extrinsics into the
world frame, and each entity keeps the points falling inside
its mask. This partial cloud is what the object was actually
seen to be. It is incomplete, since a mug is observed from
onesideonly,butitisnotaguess,whichiswhythecollision
testofAppendixDandthedependencytestsofAppendixE
consult it alongside the reconstruction rather than trusting
either alone.
Completion.Each entity’s masked crop and partial cloud
are completed by RecGen (Zadaianchuk et al. 2026) into a
closed mesh, returned already at metric scale together with
the object’s current 6-DoF pose in the world frame. Meshes
aresimplifiedtoatmost12,000faces,whichboundsthecost
of the render-and-compare search of Appendix C.2 and of
theper-objectrasterizationthatrefinementandplanningper-
formateverystep.NoCADmodel,categoryprior,orobject-
specifictrainingisusedatanypoint:themeshadownstream
stage manipulates is reconstructed from the single observa-
tion of that scene.
Segmentation on the simulated benchmark.On the
1,000simulatedscenesof§5.3theitemmasksforthemessy
observationare read from the simulator’s instance buffer
instead of being predicted, and the pipeline continues un-
changed from that point. This fixes one inventory for our
system and for every ablation and the oracle, so a difference
between two rows of Table 3 cannot be an artifact of one
run happening to segment the scene differently. The gener-
ated goal image has no ground truth by construction and is
therefore always segmented by the predicted path described
above, in every experiment; the real-robot trials of §5.6 use
the predicted path on both sides.
F.3 Robot Execution and Repair
The program specifies target poses, and because it survives
execution it also specifies what to check afterwards. One
procedurerunsonthebenchmarkandontherobotalike:the
planner supplies the order, the program supplies what each
step must achieve, and after the last placement the arrange-
ment is graded against a fresh observation and repaired.
Whatdrivesamove.Threeinputsareusedforexactlyone
thing each. The planner of Appendix E supplies the order,
buffer detours included, so the executor never derives an
order of its own. The motion is the goal transform of the
29

object’sobservedpartialcloudratherthanofitsmesh,since
the cloud is the physical thing being moved. The route is
decided by theSE(2)/SE(3)verdict of §C.2 together with
the program’sin_holderdeclarations.
Execution branches.Each step is routed by a fixed prior-
ity.Insertioncomes first: if the program declares the object
in_holdersomething, the step goes to a dedicated skill,
and this outranks theSE(2)/SE(3)label because placing an
itemintoacontainerisadifferentmotionratherthanaharder
rotation: stand it upright, line it up over the opening, lower
it in. Insertion needs the opening’s rim height and center,
which can only be measured where the holder actually is; a
holderthatisitselfaplanstepisthereforemeasuredimmedi-
atelyafteritisplaced,andthatmeasurementiscachedrather
than refreshed, since re-measuring once an item is in would
read the item protruding from the opening as the rim. Every
remainingstepisplanarandisexecuteddirectlybytop-down
transport,translatingtheobjectandturningitbythedeclared
yaw. In practice this covers all of them: theSE(3)verdict is
rare and almost always lands on an object the program also
declaresin_holder,sothenon-planarcasesareprecisely
the ones insertion already handles.
Grasping.On the robot, AnyGrasp (Fang et al. 2023) is
runinitsordinary6-DoFmode,butonlyitspositioniskept:
a strict top-down orientation is synthesized around it whose
yaw is chosen geometrically so the fingers straddle the ob-
ject’spointcloud.CandidatesarerankedbyAnyGrasp’sown
scoretogetherwithtop-downalignmentandproximitytothe
object center, and filtered for gripper–scene collision. The
planar goal transform is then composed onto the selected
grasp, so the release height is the grasp height plus the ob-
ject’s vertical displacement, never below the grasp height.
Placementisopenloop:nothingisre-perceivedbetweenthe
pick and the release.
Re-perception and grading.After the last placement the
sceneisre-perceivedandtheprogramisre-evaluatedagainst
whatisobserved,neveragainstcommandedposes.Thescene
is re-observed with the same camera and segmenter used
everywhere else, and masks are bound to objects by where
eachwasreleased.Objectpositionsandorientationsareread
from the observed masked depth exactly as in any other
perception stage, with orientation taken from the min-area
2D box’s long edge.
Four relation families are graded: a shared horizontal
line by the spread of its members’ centers alongy, a
shared vertical line by the spread alongx,align_axis
by the angle between the object’s long edge and the target
axis, andevenly_spaced_from_anchorby the non-
uniformity of its consecutive gaps. Two exclusions apply.
Objectsstackedonanotherarenotgraded,sincetheirplace-
ment is dictated by their base and their masks are usually
occluded. Objects whose min-area box is nearly square (as-
pectratiobelow1.15)arenotgradedfororientation,because
their long axis is not meaningful.
Correction.Corrections are not capped by a budget: ask-
ing for a line means the whole line should line up, so every
offendingobjectiscorrected.Amembermorethan5mmoffitsanchor’slineisnudgedbackontoit,andanorientationer-
ror above5◦is corrected in place. A correction is discarded
if the observed point clouds say it wouldnewlyoverlap a
neighbor. Objects already touching after placement are not
the correction’s doing, so only a newly introduced overlap
vetoes a move.
A correction is a nudge rather than a re-place, so the
nudges can also collide with one another and are topolog-
ically sorted: none may cross a neighbor that has not yet
moved away, or land where one is about to arrive. Two ex-
emptions keep that test honest rather than merely conserva-
tive. A pair is never rejected for its starting configuration,
which the executor demonstrably achieved, only for becom-
ing worse than it; and a neighbor the move recedes from
cannot become a problem.
Effectonthebenchmark.Repaircorrectsatleastoneob-
ject in about90%of the simulated scenes,2,390objects in
total, and a corrected scene receives2.66corrections on av-
erage. Flagged constraints fall from1,037to419, a59.6%
reduction,andtheshareofsceneswithnothingflaggedrises
from34.5%to66.7%. Restricted to the651scenes that
had something to fix,497(76.3%) improve and152are
unchanged.
F.4 Prompts and Key Parameters
Free parameters.The pipeline exposes few constants of
itsown,sinceitsreasoningcomponentsarepromptedrather
than trained and its metric components are third-party mod-
elsusedattheirdefaults.Theonesthatmatterforreproducing
ourresultsarethefollowing:allimaging,bothobservedand
rendered, runs at1280×720; render-and-compare searches
the six canonical orientations at a30◦angular resolution;
layout refinement targets a2cm minimum clearance and
keeps the layout3cm inside the table edge; and the post-
execution repair stage corrects a member more than5mm
off its declared line, or more than5◦off its declared axis
(Appendix F.3).
Theclearanceisdefinedonthewholeconfigurationrather
than pairwise in isolation: with every object placed at its
target pose, we ask that the closest-point distance between
anytwoobjectsbeatleast2cm,evaluatedonboththerecon-
structedmeshesandtheobservedpointcloudssothatneither
representation alone decides feasibility. Because refinement
isiterativeandadjustsθwhileholdingthedeclaredrelations
fixed, this clearance is a best-effort objective rather than a
hard constraint: the solver drives the configuration toward it
butdoesnotcertifyit,andareturnedlayoutmayleavesome
pair below the target.
Scale and pose search is not ours to parameterize: we
delegate it to RGBTrack (Guo and Yu 2025) and adopt its
published defaults without modification, so no search range
is set on our side. None of the values above was tuned: we
rannohyperparametersearch,andeachwasfixedbeforethe
evaluations reported in this paper.
Prompts.The prompts the system issues are reproduced
verbatim below, one listing each, covering goal generation,
arrangement-program synthesis, metric grounding, scene
30

parsing, dependency analysis, and the pairwise judging pro-
tocol. Braces mark the fields substituted at call time.
Listing 2: Organization-plan prompt (Stage 1, §3.2).
You are a careful table-arrangement
,→planner. The image shows a messy table
,→with several items on it. Your job is
,→to write a concrete plan for
,→rearranging the items so the table
,→matches what the user is likely about
,→to do.
USER'S STATED DIRECTION (may be "(not
,→specified)"):
{user_intent}
REFERENCE STYLE (optional, may be "(none
,→provided)"):
{reference_style_summary}
Step A -- Determine the WORKING INTENT
,→(one short sentence):
- If the user's stated direction is
,→concrete and actionable (e.g. "dining
,→setup", "free up workspace", "meeting
,→setup", "ready to read"), restate it as
,→the working intent and move on.
- Otherwise (stated direction is "(not
,→specified)" or too vague like "tidy up"
,→/ "organize this"), OBSERVE the scene
,→and INFER a meaningful working intent:
*Look at which item types are actually
,→present on the table and ask: what
,→activity do these items collectively
,→suggest the user is about to do RIGHT
,→NOW?
*Examples of plausible inferences:
- plates / bowls / cutlery / cups +
,→food items present -> "single-person
,→dining; the user is about to eat at
,→this table".
- plates / bowls / cookware plus
,→condiment bottles / jars / seasoning
,→containers, with no laid-out place
,→setting (no cutlery arranged for a
,→diner, no ready-to-eat food) ->
,→"kitchen counter cleanup; the user is
,→clearing and resetting a kitchen work
,→surface: dishware nested and grouped,
,→condiments gathered together, the
,→working area left clear".
- laptop / notebook / pens / papers
,→present -> "workspace / note-taking;
,→the user is about to work or take notes
,→at this table".
- books / reading lamp / mug present
,→-> "reading nook; the user is about to
,→read at this table".
- mostly drinkware (bottles / cans /
,→glasses) and snacks -> "casual drinks;
,→the user is about to have a drink at
,→this table".
- mixed clutter with no dominant
,→activity signal -> "general tidy: group,→same-class items, no special zoning,
,→just clean and aligned".
*Pick the SINGLE most plausible intent
,→given the dominant items; do not list
,→multiple options. Do NOT default to
,→dining unless dining items are actually
,→present.
- If the user's stated direction is
,→concrete but the scene clearly cannot
,→support it (e.g. user says "dining
,→setup" but the table only has a laptop
,→and no dining items), still follow the
,→user's stated direction -- the user's
,→direction always wins over what the
,→scene suggests.
Step B -- Plan the layout based on the
,→working intent:
1. Identify every visible item type on the
,→table.
2. Decide each item's target position
,→based on the working intent. Examples
,→to ground your reasoning:
*"free up workspace" / "clear desk" ->
,→push items toward the BACK and SIDES of
,→the table; leave the FRONT-CENTER clear.
*"single-person dining" / "ready to
,→eat" -> plate or bowl roughly
,→center-front (toward the diner); fork
,→left of the plate; knife right of the
,→plate (blade facing the plate); spoon
,→right of the knife; drinkware (cup /
,→glass / can / bottle / pitcher) at the
,→upper-right; condiments / boxes /
,→accessories grouped to the upper or
,→side area, not in the eating zone;
,→nothing on top of the plate.
*"meeting setup" / "ready to take
,→notes" -> laptop or notebook
,→front-center; pens and small items at
,→one side; cables / chargers grouped
,→away.
*"reading nook" -> book front-center,
,→mug at upper-right, other items pushed
,→to the sides.
*"general tidy" -> group same-class
,→items, align edges with the table, no
,→special zoning.
3. General common-sense rules:
- Items should sit horizontal/vertical
,→relative to the table edges; no
,→arbitrary tilt.
- Plausible physics: items rest on the
,→table; no unnatural stacking
,→(books/boxes are fine to stack flat).
- Don't place items on top of plates or
,→bowls when the user is about to use
,→them.
- Duplicates of the same item type can
,→sit next to each other if no obvious
,→single-slot exists.
The working intent is the HIGHEST priority
,→-- if a common-sense rule conflicts
,→with the working intent, follow the
31

,→intent.
Output format (exactly these two labeled
,→sections, no extra prose before or
,→after):
[WORKING_INTENT]
<one short sentence stating the working
,→intent. If you inferred it from the
,→scene, briefly note the items that
,→drove the inference, e.g. "Inferred
,→dining setup (plate + fork + cup
,→present)." If the user stated it, just
,→restate it.>
[PLAN]
<3-5 sentences in plain English describing
,→the goal layout. Mention each visible
,→item type and its target position.
,→Describe orientation only when it
,→actually matters, and AVOID the bare
,→words "horizontal" / "vertical" -- they
,→are ambiguous to the downstream image
,→editor (horizontal in the image frame?
,→parallel to which table edge?) and tend
,→to flip elongated items like cutlery
,→into the wrong pose. When orientation
,→does not matter, just give the position
,→and let the editor place the item
,→naturally. When it does matter, anchor
,→it to something concrete instead, e.g.
,→"handle toward the diner", "long axis
,→pointing away from the diner", "spine
,→parallel to the left table edge". If
,→you nonetheless use "horizontal" or
,→"vertical", you MUST qualify it with
,→the reference frame and the axis
,→(relative to what, and along which
,→direction). Do not include item counts,
,→editing-process commentary, or numbered
,→steps -- just the spatial plan.>
Bracesinthelistingsbelowmarkvaluessubstitutedatcall
time: the user’s instruction, the object inventory, the mask
ids offered for assignment, and so on.
Listing 3: Goal-image editing prompt (Stage 1, §3.2). Filled
with the plan produced by Listing 2.
Edit the image to produce this goal
,→arrangement on the same table:
{plan}
Constraints:
- Same number of objects -- do not add or
,→remove anything.
- Same camera viewpoint, same lighting,
,→same table.
- Items rest flat on the table (gravity)
,→and align horizontal/vertical with the
,→table edges.Listing 4: Direct-tidy prompt, thew/o Planarm of the abla-
tionin§5.4.Itcarriesthesameintent-inferencelist,per-intent
positioningexamplesandcommonsenserulesasListing2,so
the only variable under test is where the reasoning happens.
Edit this image of a messy table so the
,→SAME table becomes a tidy, purposeful
arrangement -- how it should look right
,→before the user does what they are
,→about to
do here. Keep it photorealistic and keep
,→every object already on the table.
THE USER'S STATED DIRECTION (may be "(not
,→specified)"):
{user_direction}
First decide the WORKING INTENT for this
,→table:
- If the direction is concrete (e.g.
,→"dining", "free up workspace", "meeting
,→setup",
"ready to read"), use it directly.
- If it is missing or vague ("tidy up",
,→"(not specified)"), infer the single
,→most
plausible activity from the items
,→actually present:
,→plates/bowls/cutlery/cups + food
-> single-person dining;
,→laptop/notebook/pens/papers ->
,→workspace / note-taking;
books/lamp/mug -> reading; mostly
,→drinkware + snacks -> casual drinks;
,→mixed clutter
with no dominant signal -> just group
,→and align, no special zoning. Do NOT
,→default to
dining unless dining items are actually
,→present.
Then arrange every item to serve that
,→intent:
- "free up workspace" -> push items to the
,→BACK and SIDES; leave the FRONT-CENTER
,→clear.
- "single-person dining / ready to eat" ->
,→plate or bowl center-front toward the
,→diner;
fork left of the plate; knife right
,→(blade toward the plate); spoon right
,→of the knife;
drinkware upper-right; condiments /
,→boxes / accessories grouped to the
,→upper or side
area, never in the eating zone; nothing
,→on top of the plate.
- "meeting / note-taking" -> laptop or
,→notebook front-center; pens and small
,→items to one
side; cables / chargers grouped away.
- "reading" -> book front-center, mug
,→upper-right, everything else to the
,→sides.
- "general tidy" -> group same-class items
32

,→and align them to the table edges.
Common-sense rules:
- Every item rests flat on the table under
,→gravity; no floating, no arbitrary
,→tilt, no
unnatural stacking (flat books/boxes may
,→stack).
- Orient elongated items by a concrete
,→reference (cutlery handle toward the
,→diner, book
spine parallel to a table edge), not at
,→random angles.
- Put duplicates of the same item type
,→side by side.
The working intent has the highest
,→priority: if a common-sense rule
,→conflicts with it,
follow the intent.
Hard constraints (must hold):
- Exactly the same objects as the input --
,→do not add, remove, or substitute
,→anything.
- Same camera viewpoint, same lighting,
,→same table surface and background.
- Items sit flat and align to the table
,→edges.
Listing 5: Arrangement-program synthesis prompt (Stage 2,
§3.3).ThegrammaritteachesisthelanguageofAppendixB.
# VLM Layout Constraint Guide
Your task: from an image of a tidied goal
,→tabletop, infer a set of executable
layout constraints (a DSL) describing
,→where each object should be placed on
,→the
table and with what orientation.
This is not an annotation task. Every
,→geometric relation must be bound to an
`object_id`from the input object list.
## Inputs
1.**Current scene image **: the real messy
,→table. Every object to be arranged
carries a segmentation mask and a
,→numeric label.
2.**Goal image **: the tidied table. **No
,→segmentation, no numeric labels. **This
is the geometric target you must parse.
3.**Object dictionary **: the key is the
,→numeric label in the current scene
,→image,
the value is the`object_id`you must
,→use when writing constraints. For
,→example:
```json
{
"1": "dinner_plate","2": "fork",
"3": "knife",
"4": "cup"
}
```
The numeric labels serve only to locate
,→objects in the current scene image.
**Only`object_id`values may appear in
,→the output. **
The object dictionary is the authoritative
,→list: every object in it must be fully
defined in the output, and you may not
,→invent objects outside it. Anything
,→visible
in the goal image but absent from the
,→dictionary (background, tablecloth,
decorations) is ignored.
If an object in the dictionary is not
,→clearly visible or is occluded in the
,→goal
image, you must still emit constraints for
,→it -- infer a reasonable position from
the structure already present in the image
,→and from commonsense about the scene.
## Coordinate frame and orientation
The image is an oblique top-down view from
,→a person seated at the table, looking
away from themselves: the long edge of the
,→table is parallel to the top and bottom
edges of the image, and moving up the
,→image corresponds to moving away from
,→the
viewer.
In this view the table-normalized
,→coordinate frame is:
-`x`: positive to the right, negative to
,→the left. The table centre is`0`, and
the left and right edges are near`-1`/
,→`1`.
-`y`:**positive away from the viewer (up
,→in the image) **, negative toward the
viewer (down in the image). The table
,→centre is`0`.
-`yaw`: rotation about the table normal
,→(perpendicular to the table, opposite
gravity). This is the object's only
,→orientation degree of freedom.
Coordinates are table-normalized
,→quantities, not physical lengths. You
,→do not need
millimetre precision and you do not need
,→to estimate specific angles -- the goal
,→is
to build stable, executable, structurally
,→correct geometric relations.
Orientation may only be defined through
33

,→`align_axis`, whose values are:
-`"vertical"`: the object's principal
,→axis is aligned with the **y**axis
(pointing away from / toward the viewer).
-`"horizontal"`: the object's principal
,→axis is aligned with the **x**axis
(left-right).
-`"custom"`: a clearly visible oblique
,→placement, aligned with neither the x
,→nor
the y axis. The specific angle is filled
,→in by downstream pose estimation.
-`"any"`: orientation is meaningless or
,→unimportant (rotationally symmetric
objects such as plates, bowls, cups).
## Output format
Output a single JSON object. Do not output
,→any explanatory text, Markdown, or code
fences. The top level contains only
,→`constraints`:
```json
{
"constraints": [
{"type": "table_xy", "object":
,→"dinner_plate", "x": 0.0, "y": 0.0},
{"type": "align_axis", "object":
,→"dinner_plate", "axis": "any"}
]
}
```
## Three hard rules
The DSL is parsed in order from top to
,→bottom. Each constraint **writes**
,→certain
fields, and some also **read**an anchor's
,→fields.
**Rule 1 -- Completeness. **For every
,→object in the dictionary, all three
,→fields
`x`,`y`and`yaw`must be written.
**Rule 2 -- Single assignment. **Each
,→field may be written **exactly once **.
Writing the same field twice immediately
,→triggers an over-define error and the
whole DSL fails.
**Rule 3 -- Dependency order. **An anchor
,→field that a constraint reads must
already have been written before it.
Before emitting, self-check object by
,→object: how many times is x written? y?
,→yaw?
Each must be exactly 1.
## Placement levelsObjects belong to different placement
,→levels: those resting directly on the
,→table
are one level, and those stacked on
,→another object (`on_top_of`) or
,→inserted into a
holder (`in_holder`) are another.
`evenly_spaced_from_anchor` **may only act
,→on objects at the same level **. Bread
resting on a plate cannot participate in
,→the same even-space group as the cutlery
and plates on the table.
`in_same_vertical_line`and
,→`in_same_horizontal_line`carry no such
,→restriction and
may be used across levels.
## Constraint reference
Only the types and field names below are
,→permitted. Each is annotated with the
fields it reads and writes.
### table_x / table_y / table_xy
Absolute placement anchored to the table,
,→independent of any other object.
```json
{"type": "table_x", "object": "cup", "x":
,→0.3}
{"type": "table_y", "object": "cup", "y":
,→0.2}
{"type": "table_xy", "object": "plate",
,→"x": -0.2, "y": 0.1}
```
- Writes:`table_x`->`object.x`;
,→`table_y`->`object.y`;`table_xy`->
`object.x`and`object.y`.
- Reads: nothing.
Use for reference objects, or when one
,→axis cannot be characterised by
,→relations to
other objects and can only be read off as
,→an absolute position.
### align_axis
```json
{"type": "align_axis", "object": "fork",
,→"axis": "vertical"}
```
- Writes:`object.yaw`.
- Reads: nothing.
### in_same_vertical_line
Make several objects share one`x`(same
,→column, centres vertically aligned).
34

```json
{"type": "in_same_vertical_line",
,→"objects": ["monitor", "keyboard"],
,→"anchor": "monitor"}
```
- Writes:`x`of every object in`objects`
,→except`anchor`.
- Reads:`anchor.x`.
-`anchor`must be inside`objects`. May
,→cross levels.
### in_same_horizontal_line
Make several objects share one`y`(same
,→row, centres horizontally aligned).
```json
{"type": "in_same_horizontal_line",
,→"objects": ["keyboard", "mouse"],
,→"anchor": "keyboard"}
```
- Writes:`y`of every object in`objects`
,→except`anchor`.
- Reads:`anchor.y`.
-`anchor`must be inside`objects`. May
,→cross levels.
### evenly_spaced_from_anchor
Arrange several objects **at the same
,→level**at equal spacing along a single
,→axis.
```json
{
"type": "evenly_spaced_from_anchor",
"objects": ["fork", "plate", "knife"],
"anchor": "plate",
"axis": "x",
"mode": "footprint",
"order": ["fork", "plate", "knife"],
"spacing": 0.03
}
```
- Writes: the coordinate along`axis`of
,→every object in`objects`except
,→`anchor`.
- Reads: the`anchor`'s coordinate along
,→`axis`.
-`axis`:`"x"`or`"y"`.
-`mode`:`"obj_center"`for
,→centre-to-centre spacing,`"footprint"`
,→for outline
edge-to-edge spacing (better for
,→avoiding collisions, and the default
,→choice).
-`order`: the objects in increasing order
,→along that axis.
-`spacing`: the spacing in
,→table-normalized units.
- Defines one axis only; the other axis is
,→usually supplied by a same-lineconstraint or by`table_x`/`table_y`.
Strategy: first pin down, on that axis,
,→the most meaningful reference object in
,→the
group (usually the scene's reference
,→object, or the one adjacent to it)
,→using other
constraints, then expand the whole group
,→from it as anchor.
### x_offset_from / y_offset_from /
,→xy_offset_from
Single-axis or two-axis relative offsets.
```json
{"type": "x_offset_from", "object":
,→"knife", "anchor": "plate", "dx": 0.25}
{"type": "y_offset_from", "object":
,→"cup", "anchor": "plate", "dy": 0.2}
{"type": "xy_offset_from", "object":
,→"cup", "anchor": "plate", "dx": 0.25,
,→"dy": 0.2}
```
Semantics:`object.x = anchor.x + dx`,
,→`object.y = anchor.y + dy`.
`dx > 0`means the object is to the right
,→of the anchor;`dy > 0`means the object
is on the side further from the viewer.
- Writes: the corresponding`object.x`
,→and/or`object.y`.
- Reads: the corresponding`anchor.x`
,→and/or`anchor.y`.
When only one axis needs defining, use the
,→single-axis form; do not casually use
`xy_offset_from`and write the other axis
,→as well -- that will collide with a
same-line constraint and trigger an
,→over-define.
### on_top_of
A plain stacking/support relation:
,→`object`lies flat on top of`anchor`.
,→A bowl on
a plate, a spoon in a bowl, bread in a
,→bread basket all express their vertical
relation this way.
```json
{"type": "on_top_of", "object": "bread",
,→"anchor": "bread_basket"}
```
- Writes: **no fields **.
- Reads: nothing.
`on_top_of` **only declares the level
,→relation; it does not define`x`/`y`/
`yaw`**. Those three fields must still be
,→written by other constraints. For
35

concentric stacking, use`xy_offset_from`
,→with`dx: 0, dy: 0`.
### in_holder
An elongated object placed **standing
,→upright **into a holder that can
,→maintain
that pose (a pen in a pen cup, a spoon in
,→a mug). This is not a general
"object inside a container" relation -- an
,→object lying flat as usual uses
`on_top_of`.
```json
{"type": "in_holder", "object": "pen",
,→"holder": "pen_holder"}
```
- Writes:`object.x`,`object.y`,
,→`object.yaw`( **all three at once **).
- Reads:`holder.x`,`holder.y`.
An object using`in_holder`therefore
,→**does not need and is not allowed **to
,→be
defined by any other constraint, including
,→`align_axis`.
## Generation procedure
1.**Anchor the reference. **Find one or
,→two salient, reliably positioned large
objects in the goal image (plate,
,→keyboard, tray, cutting board) and give
,→them
absolute positions with`table_xy`.
2.**Expand from near to far. **Around the
,→reference objects, define the objects
that have a clear geometric relation to
,→them one by one; then use those
newly defined objects as anchors and
,→keep expanding outward. Follow the
priority below when choosing
,→constraints.
3.**Fill in orientation. **Except for
,→`in_holder`objects, add one
,→`align_axis`
for every object. Use`"any"`when
,→uncertain or rotationally symmetric.
4.**Self-check. **Confirm object by
,→object that x / y / yaw are each written
exactly once, and that every anchor
,→field read has been written before it is
read.
### Constraint selection priority
- If several objects' centres are clearly
,→aligned vertically in the image ->
`in_same_vertical_line`to define the
,→shared`x`.
- If several objects' centres clearly form
,→a left-right row ->
`in_same_horizontal_line`to define the,→shared`y`.
- On top of a shared line, if the spacing
,→in that row/column is clearly
approximately uniform ->
,→`evenly_spaced_from_anchor`for the
,→other axis. If the
spacing is not uniform, define the other
,→axis one object at a time with
`x_offset_from`/`y_offset_from`.
- When two objects have an independent
,→two-dimensional relative position, use
`xy_offset_from`.
- For an object with no reliable geometric
,→relation to anything in the image, use
`table_xy`to define its absolute
,→position in the goal image directly.
- Express stacking with`on_top_of`to
,→declare the level, then add the offset
,→and
`align_axis`; express upright insertion
,→with`in_holder`.
Never write a row of clearly collinear
,→objects as a chain of`xy_offset_from`
,→--
that discards the "same row" and "evenly
,→spaced" structural priors, and the error
accumulates along the chain.
Relations must be useful for execution and
,→supported either by the goal image or by
solid commonsense. Do not pile on
,→relations for the sake of structural
,→complexity.
[Two worked examples follow in the prompt:
,→a same-line-plus-even-spacing place
setting, and a desk scene exercising
,→cross-level stacking, insertion, and
single-axis constraints. Appendix B walks
,→through an equivalent program.]
Now infer layout constraints using TWO
,→attached images.
Image 1 is the real current scene
,→segmentation. It labels the REAL input
,→objects
with numeric ids. Use it to establish
,→which object_id each number refers to
,→and
what each real object looks like. Do not
,→copy the current scene's messy positions
as the target layout.
Image 2 is a tidy-scene reference image
,→without segmentation labels. Use it as
,→the
target arrangement style and layout prior.
,→It may miss some real objects, merge
multiple real objects into one visible
,→object, or contain extra objects that
,→are
not in the real inventory. The output must
,→always arrange the REAL objects from
36

Image 1 / the map below.
Important reasoning rules:
- If the tidy reference has one object but
,→the real scene has multiple similar
objects, arrange all real similar
,→objects as an analogous group,
,→preferably using
same-line or evenly-spaced relations.
- If the tidy reference has extra objects
,→not present in the real inventory,
,→ignore
those extra objects.
- If the tidy reference is missing a real
,→object, infer a reasonable position from
similar objects and common table layout.
- Always output constraints for object_id
,→values, never numeric ids.
- Prefer structure priors such as
,→in_same_horizontal_line,
,→in_same_vertical_line,
evenly_spaced_from_anchor, on_top_of,
,→and in_holder only for upright insertion
into a holder when visible or inferable.
Numeric-id to object_id map for the real
,→current scene:
{object_id_map}
Return only the final JSON object with the
,→top-level key constraints.
Listing 6: Reference-mask assignment prompt (Ap-
pendix C.1).
You will receive two images.
Image 1 is a planned top-down tabletop
,→layout. The object labels in Image 1 are
real object ids. Use the layout image
,→together with the DSL constraints below
,→to
understand each planned object's relative
,→position, grouping, stacking, and
orientation.
Image 2 is the goal/reference image
,→segmentation. Its visible masks are
,→labeled
with numeric ids. These numeric ids are
,→only reference mask labels for this
,→task.
Task: assign every object id from Image 1
,→to one numeric goal mask id from Image
,→2.
Multiple objects may point to the same
,→numeric goal mask because the goal
,→image can
miss objects or merge several planned
,→objects into one visible region.
If Image 2 contains more masks than
,→needed, do not overthink every extra,→object. Do
reasonable thinking, but do not overthink.
,→Choose the most reasonable corresponding
masks for the listed Image 1 objects so
,→the overall tabletop layout matches as
,→well
as possible. Unused Image 2 masks are
,→allowed.
Return only a JSON object mapping each
,→object id to one numeric mask id
,→string. Do
not include Markdown, code fences,
,→explanations, confidence scores, or
,→extra keys.
Object ids to assign:
{object_ids}
Allowed numeric goal mask ids:
{goal_mask_labels}
DSL constraints for Image 1:
{layout_dsl}
Output schema example:
{
"cup_1": "3",
"plate_1": "1"
}
Listing7:SE(2)/SE(3)classificationprompt(AppendixC.2).
Theverdictgateseachobject’spose-candidateset;anobject
with no recoverable label defaults to SE(3).
You are given a before-and-after image
,→pair of the same tabletop scene.
,→Objects are
marked with matching labels across the two
,→images. A label is either a plain number
(e.g. 3) marking a single object, or a
,→number followed by a letter (e.g. 1A,
,→1B)
used when several distinct physical items
,→in the LEFT image all correspond to the
SAME single labeled region (label 1) in
,→the right image. Each lettered label
(1A, 1B, ...) is a SEPARATE physical
,→object and MUST be classified on its
,→own.
Classify each label's transformation from
,→the left image to the right image as
either SE2 or SE3. Definitions:
- SE2: The object only changes tabletop
,→translation and yaw, including possible
height changes caused by stacking or
,→support changes. The object keeps the
,→same
gravity-consistent orientation.
- SE3: The object undergoes a true 3D pose
,→change, such as tilting, rolling,
pitching, flipping, lying down, standing
,→up, being inserted into a container,
37

leaning against another object, or
,→changing support mode.
The left image is a real photographic
,→capture of a STABLE, current tabletop
,→scene:
every object in it is at rest in a
,→gravity-stable pose. The right image is
,→its
organization/target result. Use the table
,→as the plane anchor to decide whether an
SE3 change actually happened or not. Note
,→that the camera view is not necessarily
level or top-down: the camera may be
,→tilted, so an object that looks tilted
,→in the
image may not actually be tilted relative
,→to the table plane. Because the left
,→scene
is physically stable, an object that
,→appears tilted there is almost
,→certainly just
standing upright under a tilted camera,
,→not truly leaning.
Important:
- The right image may contain hallucinated
,→appearance or shape changes.
- Do not classify an object as SE3 only
,→because its texture, color, label,
,→category
detail, handle, or visual appearance
,→changed.
- If the physical pose is still
,→upright/on-table and only position/yaw
,→changed,
classify it as SE2.
- When several lettered labels share a
,→base number (1A, 1B, ...), judge each
lettered item independently against that
,→same right-image region; they can
,→receive
different verdicts.
- Only SE3 objects require reasons.
- SE2 objects must not have reasons.
- Every label must appear exactly once,
,→either in "SE2" or in "SE3", written
,→exactly
as drawn (keep any letter suffix).
Return only valid JSON. Do not include
,→markdown, comments, explanations, or
,→extra
text. Use exactly this schema:
{ "SE2": ["label"], "SE3": [ { "id":
,→"label", "reason": "brief reason" } ] }
Listing8:Over-segmentationmergeprompt(AppendixF.2).
You are given one segmentation
,→visualization image of the current desk
,→scene.
Each visible instance already has a text
,→label drawn on the image.
Your task is ONLY to decide whether some
,→instance masks should be merged becausethey are over-segmented parts of the same
,→real object.
Critical decision rule:
- Do NOT merge based on name similarity,
,→text similarity, or id naming patterns.
- Merge ONLY when you can visually confirm
,→they are actually one physical object
split into multiple mask parts.
- Also merge when multiple segmented parts
,→together form one macro-level
carried/attached object set that should
,→be treated as a single object in
manipulation, for example keys attached
,→to a wallet or keychain attached to
another item.
- If they are separate physical objects
,→(even with same/similar names), do NOT
merge.
- A mask must point to a single movable
,→item, e.g. if multiple building block
stacking on together, you should not
,→merge them into one, unless two masks
,→are
covering the same building block.
You must follow these rules strictly:
1. If no merge is needed, output exactly:
[]
2. If merges are needed, output ONLY a
,→Python-style list of lists of instance
,→ids,
for example:
[['tissue_box_1', 'tissue_box_2'],
,→['id_1', 'id_2', 'id_3']]
3. Each inner list means these ids should
,→be merged into one object.
4. Do not output explanations.
5. Do not output markdown code fences.
6. Only use ids from the candidate list
,→below.
7. Do not create singleton groups (group
,→size must be >= 2).
8. If uncertain, prefer conservative
,→behavior (output [] or fewer merges).
9. Never merge only because labels/ids
,→look related.
Candidate instance ids:
{instance_id_list}
Listing 9: Off-table filter prompt (Appendix F.2), the third
cleanup pass.
You are given one segmentation
,→visualization image of the current desk
,→scene.
Each visible instance already has a text
,→label drawn on the image.
Your task is ONLY to identify instance ids
,→that should be removed because they are
clearly outside the tabletop work area or
,→clearly not on the desk surface.
38

Critical decision rule:
- Remove ONLY when you can visually
,→confirm the instance is not supported
,→by the
tabletop, is fully off the desk, or
,→clearly belongs to background/outer
,→scene
clutter rather than a tabletop object.
- Do NOT remove an instance merely because
,→it is not the main target object.
- Do NOT remove an instance if it still
,→appears to be a normal tabletop object
,→on
the desk.
- Do NOT remove an object that is
,→partially beyond the table edge if it
,→still
appears stably resting on the tabletop.
- If uncertain, keep it.
You must follow these rules strictly:
1. If no removal is needed, output exactly:
[]
2. If removals are needed, output ONLY a
,→Python-style list of instance ids, for
example:
['box_2', 'cup_1']
3. Do not output explanations.
4. Do not output markdown code fences.
5. Only use ids from the candidate list
,→below.
6. If uncertain, prefer conservative
,→behavior (output [] or fewer removals).
Candidate instance ids:
{instance_id_list}
Listing10:Current-supportdetectionprompt(AppendixE).
You are given an image of a tabletop scene
,→with object labels.
The scene contains exactly these objects
,→-- use these EXACT ids and nothing else:
{object_list}
Extract only direct physical support
,→relations between objects.
A support relation exists only when one
,→object is physically placed on top of
another object, and the lower object
,→supports the upper object.
Output format:
[
(<upper_item>, <supporting_item>),
...
]
Rules:
1. Use ONLY the exact object ids listed
,→above, copied verbatim -- same spelling,same underscores, same case. Do NOT
,→transcribe labels off the image and do
NOT invent names; every id you output
,→must be one of the ids listed above.
2. Only output object-to-object support
,→relations.
3. Do NOT include objects that are
,→directly supported by the table.
4. Do NOT include the table as a
,→supporting item.
5. Output only the direct supporting
,→object, not indirect supports.
For example, if cup is on plate and
,→plate is on table, output only ("cup",
,→"plate").
6. If an object merely touches another
,→object but is not vertically supported
,→by it,
do not output that relation.
7. Return a valid Python list of tuples.
8. Do not output any explanation or extra
,→text.
Listing11:Pairwisejudgingprompt(§5.1).Presentationor-
der is swapped on the second pass.
You are an impartial judge comparing two
,→photographs of a tabletop arrangement.
The FIRST image is "Image A"; the SECOND
,→image is "Image B".
The two images may differ slightly in
,→rendering style or object count. Do NOT
let visual style or one extra item decide
,→the judgement. Judge the arrangement
itself: focus on placement, layout, and
,→whether the scene satisfies the user's
request.
User request:
"{user_prompt}"
Answer the following two questions
,→independently of each other.
Q1 -- Tidiness:
Which arrangement is more tidy and neatly
,→organized? Consider whether items are
aligned, evenly spaced, upright, and free
,→of messy clutter or careless overlap.
Q2 -- User request:
Which arrangement better satisfies the
,→user's request above? Consider whether
the object placement supports the intended
,→activity, access direction, grouping,
and any explicit spatial requirements in
,→the request.
For EACH question pick exactly one verdict:
"A" -- Image A is clearly better
"B" -- Image B is clearly better
"tie" -- roughly equal, or no clear
,→winner
39

and give a concise reason.
Respond with ONLY a JSON object, no extra
,→text, in exactly this form:
{
"tidy": {"winner": "A", "reason": "..."},
"user_intent": {"winner": "A", "reason":
,→"..."}
}
40