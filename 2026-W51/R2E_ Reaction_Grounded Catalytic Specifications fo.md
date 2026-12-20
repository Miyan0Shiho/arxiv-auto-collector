# R2E: Reaction-Grounded Catalytic Specifications for All-Atom Enzyme Co-Design

**Authors**: Qiaochu Xing, Hanqi Feng, Peng Qiu, Chenhao Zhang, You Fan, Xianyang Chen, Mutian Li, Junqian Zhao, Barnabas Poczos

**Published**: 2026-12-15 04:14:16

**PDF URL**: [https://arxiv.org/pdf/2612.23698v1](https://arxiv.org/pdf/2612.23698v1)

## Abstract
Reaction-to-enzyme design requires translating reaction knowledge into coordinated protein sequence and all-atom structure. We introduce R2E, a reaction-grounded co-design framework whose flow-matching model, R2E-Flow, jointly generates sequence, backbone, and side chains under explicit catalytic specifications. Agent-RAG compiles reaction mechanisms, three-dimensional intermediates, and retrieved evidence into catalytic roles, functional-atom contacts, geometric windows, and provenance. R2E-Flow encodes these requirements as structured conditioning and is trained with direct functional-atom supervision through a frozen all-atom decoder. R2E checks, refines, and ranks candidates using the same contacts, each traceable to its supporting evidence. With the generator held fixed, scrambling atom-role assignments disrupts the intended general-base contact. Under matched sampling, independent refolding of the generated sequences shows a decrease in median histidine Ca-RMSD from 1.30 to 0.76 Angstrom after adaptation. In the chloramphenicol acetyltransferase (CAT) case, test-time refinement raises joint catalytic-contact satisfaction from 16% to 84%, measured after restraint release. Across CAT and AadA, the same framework identifies and corrects geometric deviations in opposite directions using specifications constructed without the target structures.

## Full Text


<!-- PDF content starts -->

R2E: Reaction-Grounded Catalytic Specifications
for All-Atom Enzyme Co-Design
Qiaochu Xing1∗, Hanqi Feng2∗, Peng Qiu2∗, Chenhao Zhang3∗,
You Fan2,4, Xianyang Chen2, Mutian Li5, Junqian Zhao6, Barnabas Poczos2†
1University of Oxford
2Carnegie Mellon University
3University of Washington
4New York University
5Columbia University
6Institute of Information Engineering, Chinese Academy of Sciences
bapoczos@cs.cmu.edu
Abstract
Reaction-to-enzyme design requires translating reaction
knowledge into coordinated protein sequence and all-atom
structure. We introduceR2E, a reaction-grounded co-design
framework whose flow-matching model,R2E-Flow, jointly
generates sequence, backbone, and side chains under explicit
catalyticspecifications.Agent-RAGcompilesreactionmech-
anisms, three-dimensional intermediates, and retrieved evi-
denceintocatalyticroles,functional-atomcontacts,geometric
windows, and provenance. R2E-Flow encodes these require-
ments as structured conditioning and is trained with direct
functional-atom supervision through a frozen all-atom de-
coder. R2E checks, refines, and ranks candidates using the
samecontacts,eachtraceabletoitssupportingevidence.With
the generator held fixed, scrambling atom–role assignments
disrupts the intended general-base contact. Under matched
sampling, independent refolding of the generated sequences
showsadecreaseinmedianhistidineCα-RMSDfrom1.30to
0.76Å after adaptation. In the chloramphenicol acetyltrans-
ferase (CAT) case, test-time refinement raises joint catalytic-
contactsatisfactionfrom16%to84%,measuredafterrestraint
release. Across CAT and AadA, the same framework identi-
fies and corrects geometric deviations in opposite directions
usingspecificationsconstructedwithoutthetargetstructures.
1 Introduction
Enzyme catalysis depends on a small set of precisely orga-
nizedfunctionalatomsembeddedinagloballystableprotein
scaffold. Designing an enzyme therefore requires more than
producing a fold. It requires an active site whose residue
identities, functional atoms, and inter-atomic distances sup-
portaspecificreactioncoordinate,withbackbone,sequence,
and side chains mutually consistent.
Existing enzyme-design pipelines occupy two com-
plementary regimes. Motif-conditioned methods scaffold
∗These authors contributed equally.
†Corresponding author.
Copyright©2027, Association for the Advancement of Artificial
Intelligence (www.aaai.org). All rights reserved.
Figure1:Conceptualoverview.R2Ederivescontactrequire-
ments from reaction evidence (left). R2E-Flow generates a
candidate around the reaction intermediate (centre). Each
contactisthencheckedagainstitsevaluationwindow(right).
Figure 2 gives the concrete pipeline.
expert- or quantum-derived catalytic geometries (Tantillo,
Chen, and Houk 1998), offering explicit control but assum-
ing the arrangement is already known (Zanghellini et al.
2006; Richter et al. 2011; Röthlisberger et al. 2008; Jiang
et al. 2008; Watson et al. 2023; Krishna et al. 2024; Ah-
ern et al. 2026; Braun et al. 2026; Ingraham et al. 2023;
Geffner et al. 2025a,b), with ligand-aware inverse folding
completing the sequence afterwards (Dauparas et al. 2022,
2025). Reaction-conditioned methods instead begin from a
substrate or reactive intermediate, but leave catalytic orga-
nization implicit inside the generator (Rector-Brooks et al.
2026; Song et al. 2024; Hua et al. 2024). Neither exposes a
reaction-derived geometric object that can be inspected, su-
pervised, perturbed, and reused after generation. Construct-
ing one conventionally remains reaction-specific and labor-
intensive because catalytic roles, functional-atom pairs, and
targetgeometriesdifferacrossreactions.R2Ederivesexplicit
catalyticrequirementsfromreaction-levelevidenceanduses
them to condition and supervise all-atom generation.
arXiv:2612.23698v1  [cs.AI]  15 Dec 2026

(a) From reaction context to catalytic specificationReaction inputsAgent-RAGCatalytic specificationCRReaction mechanism3D intermediateOptional textTarget structure withheldInfer rolesRetrieve by roleM-CSA evidenceMeasured distancesRolesCatalytic functionAtom pairsProtein-ligandGeometryDistance rangesSourcesand assumptions(b) R2E-Flow: all-atom co-designCondition on the 3D intermediate andCRLatent denoiserFrozen decoderJoint outputSequence & structureTrainingGradients throughthe frozen decoderCatalytic contact lossPenalize distances outsidethe specified rangesGradient(c) Test-time refinement and rankingEvaluate each candidate againstCRAuditFit and clashesRefineWith restraintsReleaseRecheck contacts231Rank candidatesContact fit, persistenceClashes, backbone shiftDesignabilityTop designsFigure2:TheR2Epipeline.Agent-RAGcompilesreactionmechanism,intermediate,androle-matchedevidenceintoC R,which
conditions and supervises R2E-Flow and guides test-time realization. Target-enzyme coordinates are withheld.
R2E.Weintroduceareaction-groundedframeworkwhose
flow-matchingmodel,R2E-Flow,jointlygeneratessequence,
backbone, and side chains around a reaction intermediate.
Agent-RAG constructs explicit catalytic specifications from
mechanismandmeasuredevidence.Thesespecificationsen-
terR2E-Flowasstructuredconditions,whileadifferentiable
frozen decoder exposes the specified functional atoms for
direct training supervision. The same catalytic roles, atom
relations, and target ranges guide subsequent diagnosis and
correction (Figures 1 and 2).
Contributions.
1.Agentic reaction-to-specification compilation.A
target-structure-blind Agent-RAG pipeline maps a reac-
tion intermediate and mechanism to catalytic roles, re-
trieves role-matched evidence, and measures a machine-
readable catalytic specification. Numerical targets are
measured rather than generated by the language model,
and unsupported geometric degrees of freedom remain
unconstrained.
2.Specification-conditioned all-atom flow matching.
R2E-Flowjointlygeneratessequence,backbone,andside
chains under structured catalytic conditioning. A differ-
entiable latent-to-atom path decodes clean-state predic-
tions through a frozen autoencoder, directly supervising
thefunctionalatomsnamedbythespecification.Training
uses∼9,300validprotein–ligandsitesfilteredfrommore
than50,000complexes.3.Closed-loop control and validation.Specification per-
turbations establish conditional control; independent re-
folding shows adaptation-related improvements in local
organization;andrestraint–releaserefinementraisesjoint
catalytic-contact satisfaction from16%to84%in CAT.
Thesamespecificationsupportsgeneration,supervision,
and correction across CAT and AadA.
2 The R2E Model
Setup.An agentAturns a reactionRand a
databaseDinto a specificationC R=A(R,D) =
{(rk, aprot
k, alig
k,[d−
k, d+
k], ρk)}K
k=1ofroles,functionalatom
pairs, target ranges, and evidence. R2E-Flow samplesP∼
pθ(P|X L, CR)around the intermediateX L, and test-time
compute returnsP⋆= Select(Relax(P;C R)).
2.1 Reaction-to-Catalytic Specification
From mechanism to executable geometry.A reaction
mechanism describes a chemical transformation, whereas a
proteingeneratorrequiresexplicitatom-levelgeometry.R2E
bridges this representation gap with a schema-constrained
compiler that resolves which intermediate atoms are re-
active, which catalytic roles the mechanism requires, and
which protein functional atoms can realize those roles at
empirically supported distances. Its output is not a copied
three-dimensionalmotif,butaminimalspecificationofrole-
bearing atom pairs, target ranges, uncertainty, and prove-

nance. Geometric degrees of freedom not determined by
evidence remain available to the generator.
Fourstepsdothework,andeachasksaquestionaboutthe
reactionratherthanaboutaparticularenzyme.Whichatoms
reactfollows from the intermediate’s connectivity: bond
changes, formal charges, nucleophile and leaving group.
What assistance the reaction needsfollows from textbook
mechanism, since a nucleophile that must be deprotonated
needsageneralbase,adevelopingnegativechargeonoxygen
needs an oxyanion stabilizer, and a charged phosphate-like
intermediate needs metal assistance. This names the chem-
ical help before any residue is chosen.Which protein atom
providesitfollowsfromestablishedresiduechemistry,map-
ping general base to HisNE2 or a Glu/Asp carboxylate oxy-
gen, hydrogen-bond stabilization to SerOG or a backbone
amide,andmetalcoordinationtocarboxylateoxygens.Only
how far apartremains: for each realized contact the agent
retrieves same-reaction-class enzymes (Lewis et al. 2020),
locatesthecorrespondingrole-bearingpair,andmeasuresits
heavy-atom distance distribution. These measurements de-
fine target ranges and uncertainty; no threshold is fitted on
generated designs.
The resulting schema includes, for example,
{role: general_base, residue: HIS,
protein_atom: NE2, ligand_atom: O2,
distance_range: [2.6, 3.0], evidence:
M-CSA}. Each field carries an auditable evidence trace.
Schema validation rejects missing atom identities, unsup-
ported residue–role mappings, or numerical targets without
retrieved measurements.
Division of labor.The language model orchestrates
schema-constrained reasoning but does not generate numer-
ical geometric targets; distances and tolerances come from
retrieval and measurement. Derivation runs inside a sand-
box that aborts on any read of the held-out target, so target-
structureblindnessisenforcedprogrammaticallyratherthan
by convention. Where evidence defines an admissible range
ratherthanauniqueorientation,thespecificationrecordsthat
uncertaintyandleavestheremainingdegreeoffreedomtothe
generator. Where retrieval fixes a distance and a polar angle
but leaves an azimuth free, for instance, the compiler emits
the sterically allowed arc and samples it, letting the protein
resolve what the chemistry does not. The compiler resolves
catalytic roles and atom correspondences before measuring
geometry,producingexplicitrequirementsthatcancondition
generation and define functional-atom training targets.
Grounding and protocol.For CAT, target ranges derive
from heavy-atom distance distributions measured over non-
targetM-CSAenzymesofthesamereactionclass.Atighter
band is supplied to the generator, a wider reaction window
is used for evaluation, and a separate lower threshold flags
over-compression. Held-out target coordinates are excluded
from retrieval and accessed only for validation; the proto-
colistarget-structure-blindratherthanfamily-blind:related-
enzyme evidence supplies role-matched catalytic relations
with retained provenance, without specifying a complete
target-derived fold. Specifically, the[2.6,3.0]Å target band
summarizes the measured catalytic core, whereas the wider[2.4,3.4]Å reaction window tests plausible placement and
distances below2.5Å flag over-compression. These quan-
tities come from non-target evidence rather than generated
designs.
2.2 R2E-Flow: Specification-Conditioned
All-Atom Co-Design
Given a reaction intermediate and an executable catalytic
specification,R2E-Flowjointly generates amino-acid iden-
tity,backbonegeometry,andside-chainconformation.Start-
ing from a pretrained Proteina/Complexa-family latent-flow
backbone (Geffner et al. 2025a,b), we introduce structured
catalyticconditioningandadecodedfunctional-atomobjec-
tivetotrainagainstthereaction-derivedrequirements.R2E-
Flow represents each residue as an explicit backboneCα
coordinatec i∈R3plusan8-dimensionallatentz iencoding
thesidechainandamino-acididentity,withafrozenautoen-
coder mapping to/from all atoms. Generation is conditional
flow matching (Lipman et al. 2023) with linear interpola-
tion: withx 0∼ Nand datax 1,xt= (1−t)x 0+tx 1,
and a transformer denoiser predicts the velocityx 1−x 0.
Thespecificationentersasstructuredcontrol:catalyticroles,
functional atom pairs, and target ranges become token fea-
tures and a pairwise geometric bias, so attention can distin-
guishroleidentityfrompairwisetargetgeometry.Decoding
this joint representation exposes functional atoms for cat-
alytic supervision without an intervening inverse-folding or
packing stage (Figure 3).
2.3 Training Objectives
Three terms adapt the generator.L FMis the standard flow-
matching velocity loss. The catalytic constraint is defined
betweenheavyatoms,butside-chainidentityandconforma-
tion are latent in the generator state. We therefore recover
the clean-state estimate in closed form, ˆx1=x t+ (1−
t)vθ(xt, t,C),decodeitthroughthefrozenautoencoder,and
evaluatethespecifiedfunctional-atomdistancesdirectly.The
soft-band loss penalizes only distances outside the target in-
terval,
Lcat=∑︂
k[︁
(d−
k−dk)2
++ (d k−d+
k)2
+]︁
,(1)
with(z) += max(z,0)and gradients propagated through
the frozen decoder into the denoiser. Freezing the decoder
prevents satisfying the objective by deforming the decoder
rather than the geometry. The closed-form estimate requires
one forward pass and no ODE rollout during training. This
makes the atom-level quantity available where a backbone-
only objective would otherwise require aCαproxy.
FinallyL physpenalizes backbone–ligand overlaps inside
an exclusion radius. The total objective isL=L FM+
λcatLcat+λphysLphys.
What is trained.The pretrained backbone and autoen-
coder remain frozen; training updates10.85M rank-32
adapter parameters (Hu et al. 2022) (α=64) in the denoiser.
Bothun-adaptedandadaptedmodelsreceivethesamestruc-
tured specification conditioning, while adaptation addition-
ally optimizes the joint flow, catalytic-contact, and physi-

xtSelf-cond.Seq. idxSin. Enc.LinearLinearConcat+LinearSeq. repr.MKVELITDPFtCxAxTxSin. Enc.LinearLinearConcat+LinearSeq. cond.
Pair dist.SC dist.Seq. sep.Adaptive LNConcatAdaptive LN
Pair repr.AdapterCatalytic-geometry objective(d) Processing stack (×14)TransformerTransformerVectorfieldvt
decodex1→atom37His/Ser-O:LcatSequence repr.Adaptive LNQLinear+LNKLinear+LNVLinear×ScaledQKT+ biasSoftmaxConcat + LinearAdaptive ScaleAdaptive LN + SwiGLUAdaptive ScaleSequencerepr.Sequence repr.
HNNHisSer
OHContactdistancedkH-bond exampletransitionControlledconformationalvectorsAtom-by-atomreconstructionAtomic velocity
Catalytic-geometry objective decodes to atoms and supervises catalytic contacts(a) Sequence representation(b) Sequence conditioning(c) Pair representation(e) Adaptive biased multi-head attention modulevtFigure 3: R2E-Flow backbone. Sequence, conditioning, and pair tracks feed a Proteina/Complexa-family transformer (Geffner
et al. 2025a,b); stars denote trainable rank-32adapters. The clean-state estimate is decoded through the frozen autoencoder,
allowingL catto supervise specified functional-atom contacts directly.
cal objectives on∼9,300complexes. Adapters enter atten-
tion and feed-forward projections, and the catalytic term is
warmed up rather than switched on at full weight from the
first update.
2.4 Test-Time Compute: Specification-Guided
Realization
BecauseC Rremains readable after sampling, R2E spends
additional inference-time compute on each candidate (Ma
et al. 2025). It first minimizes under harmonic restraints to-
ward the specified ranges, then releases the restraints and
re-minimizes to test whether the geometry persists. Best-of-
Nselection combines reaction-window satisfaction, post-
release persistence, clashes, backbone displacement, and
designability. For AadA, the metal-bearing ligand is held
fixed while the protein is locally relaxed. Acceptance de-
pends on the released structure, so satisfaction under an ac-
tive restraint is not counted as success.
3 Experimental Setup
Data and reactions.Starting from>50,000PLIN-
DER (Durairaj et al. 2024) complexes, we retain∼9,300
entries after ligand-validity, topology, occupancy, chain-
assignment, and single-pocket checks; both target crystals
are held out. The two reactions are mechanistically distinct:
chloramphenicol acetyltransferase (CAT; acyl transfer, His
general base, Ser oxyanion stabilizer) and aminoglycoside
adenylyltransferase(AadA;nucleotidyltransferwithtwoMg,
Glu general base).Two specification instances.TheRAGinstance evaluates
reaction-to-specificationcompilation(§2.1),whilethehand-
assembledAMEinstance isolates the effect of specification
content through controlled interventions. Both use the same
downstreamschema,withinterventionscomparedwithinthe
AME instance.
Comparisons.Table 1 groups comparisons by what is
fixed. Specification interventions alter only the AME input;
adaptation comparisons use identical sampling and evalua-
tion;inferencecomparisonsalteronlytest-timeintervention,
includingaclassifier-freeguidancesweep(HoandSalimans
2022); and RFdiffusion2 is a protocol-unmatched external
reference scored by our pipeline. Rows are therefore read
within blocks.
Metrics and statistics.Catalytic geometry uses
functional-atom distance, in-window fraction, joint
satisfaction, and over-compression. Joint satisfaction
requires every specified contact to pass its window.
Designability uses ESMFold (Lin et al. 2023) sequence
refolding: Cαself-consistency RMSD (scRMSD) below
2Å indicates sequence–structure consistency. Novelty
uses MMseqs2 (Steinegger and Söding 2017) identity
and Foldseek (van Kempen et al. 2024) nearest-neighbour
TM-score (Zhang and Skolnick 2004) against AFDB-
SwissProt (Varadi et al. 2022). We report medians and
counts.WeuseFisher’sexacttestforfractionsandtwo-sided
permutation tests for continuous measures (50,000per-
mutations for TM-scores,20,000otherwise). Each design
is one independent observation—atoms are never pooled

Figure4:Opposite-signederrorsandtheircorrection.Circles
are generated medians, diamonds are post-realization medi-
ans, and the band is the reaction window. CAT enters from
below and AadA from above using reaction-specific targets
through the same interface.
as replicates—and non-significant differences are called
trends. Reportedp-values are nominal.
Implementation.The agent retrieves catalytic-role and
distance evidence from M-CSA (Ribeiro et al. 2018). R2E-
Flow is initialized from a Proteina/Complexa-family latent
flow backbone (Geffner et al. 2025a,b) and adapted as de-
scribedin§2.3;samplingintegratestheflowODEin200–400
steps. Test-time realization uses OpenMM (Eastman et al.
2017)withtheff14SBforcefield(Maieretal.2015)andthe
GBn2implicitsolvent(Nguyen,Roe,andSimmerling2013)
under harmonic catalytic restraints.
4 Results
Experiments test compiled geometry against withheld sites,
conditionalcontrolthroughspecificationinterventions,adap-
tationthroughindependentsequencerefolding,andgeomet-
ric realization after restraint release (Table 1).
4.1 Catalytic Specifications Control Generated
Geometry
Agreement with withheld catalytic sites.Across four
contacts in CAT and AadA, the atom placements derived
by Agent-RAG have RMSDs of0.25–1.90Å relative to the
withheldcatalyticsitesafteralignment(Table2).Thespecifi-
cationscapturereaction-specificrelationshipsbetweenfunc-
tionalatomswhileleavingthesurroundingproteinstructure
free to vary.
Evidence-grounded target ranges.For the CAT general-
base contact, the median distance across twelve non-target
M-CSAacyltransferasesofthesamereactionclassis2.83Å.
In ten of the twelve enzymes, this contact falls within the
evaluation window (Table 1). These measurements provide
an empirical reference for interpreting the same contact in
generated candidates.
Controlled specification perturbations.With the gener-
ator held fixed, the general-base contact falls within the re-
action window in8/8designs under the intact AME spec-
ification. The rate falls to0/8after atom–role scramblingand0/8after rigid displacement, with median distances of
5.59and8.25Å, respectively (Table 1, block A). The gen-
erated contact geometry thus responds to both the specified
atom–role assignments and their spatial arrangement.
4.2 R2E-Flow Learns Local Structural
Organization
We evaluate adaptation independently of test-time refine-
mentbyrefoldinggeneratedsequenceswithESMFoldunder
matched sampling, without intervening inverse-folding or
packing.
Independentsequencerefolding.Botharmsusethesame
intermediate,specification,chainlength,samplingprotocol,
and evaluation. The adapted arm updates10.85M parame-
ters under the joint flow, catalytic-contact, and physical ob-
jectives.Undermatchedsampling(n=48perarm),histidine
Cα-RMSD falls1.30→0.76Å (p=0.018); serine and des-
ignability move in the same direction as trends. Because
ESMFold refolds each design’s sequence independently, the
readoutisseparatefromthetrainingloss:itaskswhetherthe
sequence itself encodes the intended local organization, not
whethersampledcoordinatesscorewellundertheobjective.
Catalytic-residueandcontrolreadouts.Acrossthesame
refolds, specified catalytic residues improve2.37→1.24Å
(48%,p=0.021), while burial-matched controls in the same
designs move0.65→0.58Å (11%,p=0.34). Burial-
matchedresiduesprovideastructuralcontrolforinterpreting
changes at the specified catalytic residues in the same inde-
pendently refolded designs.
Fromlocalorganizationtojointcontactgeometry.Inde-
pendentrefoldingcapturesadaptationgainsbeyondthe15%
versus16%generatedjoint-contactrates(Table3c):thegen-
eratedsequencesbettersupportlocalstructuralorganization.
Simultaneous functional-atom placement is assessed sepa-
rately (Table 1): evaluated weightings move individual con-
tacts, but improving histidine trades against serine and none
raises joint satisfaction above16%. Coarse motif compati-
bilityislearnableglobally,whereascoupledfunctional-atom
geometry remains difficult to correct through these global
weights alone. The frozen representation is not the ceiling:
encodinganativeenzymeanddecodingagainstitsbackbone
givescatalyticside-chainRMSDof0.07–0.2Å,locatingthe
residual in the generative trajectory rather than the decoder.
This motivates candidate-level realization rather than treat-
ing a training weight as a universal local optimizer.
4.3 Reaction-Specific Specifications Diagnose
Opposite Geometric Errors
The same specification-based audit identifies reaction-
specificerrordirections.CATdesignsretaintheHis/Serdyad
but place contactstoo tightly. In Figure 4, the median His-
NE2→O2 distance is2.35Å and the median Ser-OG→O6
distance is2.22Å. AadA retains the Glu, nucleotidyl in-
termediate, and bothMgin8/8generations, but places the
general basetoo loosely: median Glu-OE→O14 is3.68Å,
with0/8in band. Thus one model shows opposite-signed
errors on two mechanistically distinct reactions (Figure 4).

contact (Å) in reaction window[2.4,3.4]Å (%)
Armncontact 1 contact 2 c1 c2 joint clash design. nn-TM
Reference: non-target enzymes of the same reaction class
M-CSA acyl transferases 12 2.83 4.92 83 25 17 3 — —
(A) Specification ablation: only the input specification varies
intact AME 8 2.59 4.79 100 0 0 4 87.5 0.725
scrambled 8 5.59 4.36 0 0 0 12 75.0 0.793
rigid-displaced 8 8.25 14.99 0 12 0 4 62.5 0.721
(B) Adaptation ablation: identical sampling
un-adapted base 48 2.36 2.34 31 44 15 6 60.4 0.643
+contact 47 2.36 2.23 28 26 9 15 75.0 0.535
(C) Inference-time intervention: weights unchanged
no intervention 8 2.54 4.43 100 0 0 2 62.5 0.793
guidance (wsweep) 12 2.56 4.18 100 0 0 3 58.3 0.787
refinement, exemplar 1 3.15 3.00 100 100 100 0 100 0.685
(D) Second reaction class: AadA; contacts read Glu–O14 / Mg coordination
AadA, generated 8 3.68 6.55 0 0 0 12 62.5 0.632
after TTC 8 2.65 3.10 75 75 50 2 75.0 0.629
(E) External reference: protocol not matched
RFdiffusion2 16 2.79 2.30 100 0 0 1 50.0 0.832
Table 1: Measured arms grouped by what each comparison holds fixed. Contacts 1/2 are His-NE2→O2 and Ser-OG→O6,
except for AadA (Glu-OE→O14 and closest protein–Mg). Contacts and nn-TM are medians; in-window and designability are
percentages. Clash counts exclude specified catalytic pairs. The M-CSA row is a scale reference; blocks are interpreted within,
not across, protocols.
Reaction Role Atom pair Target (Å) Dev. (Å)
CAT gen. base HisNE2–O2 2.6–3.0 1.28
CAT oxyanion SerOG–O6 2.6–3.0 0.25
AadA gen. base GluOE–O14≈2.811.90
AadA metal O–Mg≈2.11.64
Table 2: Agent-derived specifications against withheld cat-
alytic sites. Dev. is atom-placement RMSD after alignment.
The opposite error directions motivate correction against
reaction-specifictargetranges.Eachreactionsuppliesitsown
two-sided range, allowing the same procedure to detect and
correct both overly tight and overly loose contacts.
4.4 The Same Specification Carries Designs from
Diagnosis to Candidate
Bidirectional test-time correction.BecauseC Rspeci-
fies a target rather than a direction, the same procedure
relieves CAT over-compression and draws AadA’s loose
general base inward. Across39measured CAT contacts,
over-compression falls from87%to0%and contact-level
reaction-window satisfaction rises from23%to90%. The
per-design joint rate rises from16%to84%(Table 3c). The
contact-level rate counts each measured contact separately.
The joint rate counts a design only when both contacts fall
withintheirrespectivewindows.Thus,awell-placedcontact
cannot compensate for a missed one. For AadA, the median
general-base distance moves3.68→2.65Å and6/8enter
the band.In bothcases the correctedgeometry persistsafterVariant His Ser joint
(a) Specification content(n=8; in-window %)
Intact AME100— —
Scrambled atom/role 0 (−100) — —
Rigid-displaced motif 0 (−100) — —
(b) Adaptation readouts(n=48; Cαerror reduced, %)
Specified catalytic residues48p=0.021
Burial-matched controls 11p=0.34
(c) Test-time compute (TTC)(in-window %)
R2E-Flow, generated 26 20 16
+test-time compute95(+69)85(+65)84(+68)
Un-adapted base, generated 31 44 15
+the same procedure 96 (+65) 73 (+29) 71 (+56)
Table 3: Specification control, adaptation, and test-time re-
alization. Corrupting the specification removes the intended
general-base contact; refolding compares structural changes
at specified catalytic and control residues; and test-time re-
alization increases individual and joint contact satisfaction.
restraint release and re-minimization. For AadA, the closest
protein–Mgcontact moves6.55→3.10Å and its in-band
fraction also reaches6/8; both contacts pass jointly in4/8.
Designability rises from62.5%to75.0%over the same set.
Delivered candidates.ESMFold self-consistency classi-
fies70%of CAT and62%of AadA designs as designable,
while every arm’s median global sequence identity is be-
low25%.Intheprotocol-matchedcomparison,specification-
aware adaptation shows trends toward higher designability

Figure5:Deliveredcandidateandstructuralnovelty.(a)Acandidateafterspecification-guidedrealization,includingitscatalytic
pocket.(b)Nearest-neighbourTMagainstAFDB-SwissProt;pointsaredesignsandbarsarearmmedians(lowerismoredistinct).
(p=0.19) and greater structural distinctness (p=0.11): me-
dian nearest-neighbour TM falls0.643→0.535, and the
fractionwithnoAFDB-SwissProtneighbouraboveTM=0.5
rises35.4%→43.8%. The designability-selected delivered
set (n=20) reaches a median of0.470(Figure 5). The two
searchesmeasurecomplementarythings:globalidentitytests
whetheradesigncopiesaknownsequence,whereasnearest-
neighbour TM asks whether its fold has a close database
analogue.Adeliveredcandidateclearsbothwhileremaining
designable.Thesamenamedcatalyticrelationsguidegener-
ationandcandidateassessment,whilerefoldinganddatabase
searches provide complementary structural readouts.
Contextual reference.In the same AFDB-SwissProt
search, median length-normalized nearest-neighbour TM-
scores are0.832for RFdiffusion2 CAT samples and0.535
for R2E-Flow (p=0.0016). We assess geometry and clashes
withineachprotocol.RFdiffusion2consumesasuppliedmo-
tif. R2E constructs catalytic requirements from reaction ev-
idence and uses them for conditioning and functional-atom
supervision; their geometric content can, in principle, be
adaptedtomotifscaffolding.Task-levelcomparisonrequires
alignedcatalyticinputs,generationbudgets,downstreampro-
cessing, and evaluation.
5 Discussion
R2E connects reaction knowledge to all-atom generative
modeling through individual catalytic contacts. Agent-RAG
recordstheevidenceforeachcontact,andR2E-Flowusesthe
specifiedrelationshipstoconditionjointsequence–structure
generation and to supervise the decoded functional atoms.
With the generator held fixed, perturbing the supplied spec-
ification shifts the resulting contact geometry.
Independent refolding and contact measurements reveal
two levels of structural organization. After adaptation, the
generatedsequencesbettersupporttheintendedlocalplace-
ment of catalytic residues. Even when a residue occupies its
intendedregion,itsside-chainfunctionalatomcanlieoutside
the specified range. Measuring both levels shows where the
sequence supports the local structure and where refinementimproves the geometry of individual contacts.
For CAT, joint contact evaluation reveals a difference be-
tween the models that is largely obscured by the histidine
contact alone (Table 3c). Under the same refinement proce-
dure,thebasemodelandR2E-Flowachievecomparablehis-
tidine satisfaction (96%and95%, respectively). R2E-Flow
achieves higher serine satisfaction (85%vs.73%) and joint
satisfaction (84%vs.71%). The close correspondence be-
tweenserineandjointsatisfactioninbothmodelshighlights
theimportanceofevaluatinghowmultiplecatalyticrequire-
ments are realized together within a single design.
CAT and AadA illustrate the value of measuring how far
and in which direction a contact deviates from its target.
Generated CAT contacts tend to be too short, whereas the
general-basecontactinAadAtendstobetoolong.Usingthe
target range for each reaction, the same refinement proce-
dure corrects these opposing deviations. The improvements
persist after restraint release.
The shared specification gives each geometric measure-
ment a chemical interpretation. A contact distance can be
read alongside the catalytic role of the atoms involved, the
evidence for the target range, and the uncertainty associated
with that evidence. This traceability connects a requirement
derived from reaction knowledge to its realization in an in-
dividual design.
6 Conclusion
R2E grounds joint all-atom generation in reaction-derived
catalyticspecifications.R2E-Flowusesstructuredcondition-
ing and decoded functional-atom supervision to jointlygen-
erate sequence, backbone, and side chains. Controlled in-
terventions, independent refolding, and post-release checks
support conditional control, learned local organization, and
catalytic-geometry realization, with the same specification
guiding candidate diagnosis and correction across CAT and
AadA.

References
Ahern, W.; Yim, J.; Tischer, D.; Salike, S.; Woodbury, S.;
Kim, D.; Kalvet, I.; Kipnis, Y.; Coventry, B.; Altae-Tran,
H.R.;Bauer,M.;Barzilay,R.;Jaakkola,T.;Krishna,R.;and
Baker, D. 2026. Atom-level enzyme active site scaffolding
using RFdiffusion2.Nature Methods, 23: 96–105.
Braun, M.; Tripp, A.; Chakatok, M.; Kaltenbrunner, S.; Fis-
cher, C.; Stoll, D.; Bijelic, A.; Elaily, W.; Totaro, M. G.;
Moser, M.; Hoch, S. Y.; Lechner, H.; Rossi, F.; Aleotti, M.;
Hall, M.; and Oberdorfer, G. 2026. Computational enzyme
design by catalytic motif scaffolding.Nature, 649.
Dauparas,J.;Lee,G.R.;Pecoraro,R.;An,L.;Anishchenko,
I.; Glasscock, C.; and Baker, D. 2025. Atomic context-
conditioned protein sequence design using LigandMPNN.
Nature Methods, 22: 717–723.
Dauparas,J.;etal.2022. Robustdeeplearning-basedprotein
sequence design using ProteinMPNN.Science, 378: 49–56.
Durairaj, J.; Adeshina, Y.; Cao, Z.; Zhang, X.; Oleinikovas,
V.; Duignan, T.; McClure, Z.; et al. 2024. PLINDER: The
protein-ligand interactions dataset and evaluation resource.
bioRxiv 2024.07.17.603955.
Eastman,P.;Swails,J.;Chodera,J.D.;etal.2017. OpenMM
7: Rapid development of high performance algorithms for
molecular dynamics.PLoS Computational Biology, 13:
e1005659.
Geffner, T.; Didi, K.; Zhang, Z.; Reidenbach, D.; Cao, Z.;
Yim,J.;Geiger,M.;Dallago,C.;Kucukbenli,E.;Vahdat,A.;
and Kreis, K. 2025a. Proteina: Scaling Flow-based Protein
Structure Generative Models.International Conference on
Learning Representations (ICLR).
Geffner,T.;etal.2025b. La-Proteina:Atomisticproteingen-
erationviapartiallylatentflowmatching.arXiv:2507.09466.
Ho, J.; and Salimans, T. 2022. Classifier-Free Diffusion
Guidance.arXiv:2207.12598.
Hu,E.J.;Shen,Y.;Wallis,P.;Allen-Zhu,Z.;Li,Y.;Wang,S.;
Wang,L.;andChen,W.2022. LoRA:Low-RankAdaptation
of Large Language Models. InInternational Conference on
Learning Representations (ICLR).
Hua, C.; et al. 2024. EnzymeFlow: Generating reaction-
specificenzymecatalyticpocketsthroughflowmatchingand
co-evolutionary dynamics.arXiv:2410.00327.
Ingraham,J.B.;etal.2023. Illuminatingproteinspacewith
aprogrammablegenerativemodel.Nature,623:1070–1078.
Jiang, L.; et al. 2008. De novo computational design of
retro-aldol enzymes.Science, 319: 1387–1391.
Krishna, R.; et al. 2024. Generalized biomolecular model-
ing and design with RoseTTAFold All-Atom.Science, 384:
eadl2528.
Lewis, P.; Perez, E.; Piktus, A.; Petroni, F.; Karpukhin, V.;
Goyal,N.;Küttler,H.;Lewis,M.;Yih,W.-t.;Rocktäschel,T.;
Riedel, S.; and Kiela, D. 2020. Retrieval-Augmented Gen-
eration for Knowledge-Intensive NLP Tasks. InAdvances
in Neural Information Processing Systems (NeurIPS), vol-
ume 33, 9459–9474.Lin,Z.;etal.2023. Evolutionary-scalepredictionofatomic-
levelproteinstructurewithalanguagemodel.Science,379:
1123–1130.
Lipman, Y.; Chen, R. T. Q.; Ben-Hamu, H.; Nickel, M.;
and Le, M. 2023. Flow Matching for Generative Modeling.
InInternational Conference on Learning Representations
(ICLR).
Ma, N.; Tong, S.; Jia, H.; Hu, H.; Su, Y.-C.; Zhang, M.;
Yang, X.; Li, Y.; Jaakkola, T.; Jia, X.; and Xie, S. 2025.
Inference-TimeScalingforDiffusionModelsbeyondScaling
Denoising Steps.arXiv:2501.09732.
Maier, J. A.; Martinez, C.; Kasavajhala, K.; Wickstrom, L.;
Hauser,K.E.;andSimmerling,C.2015. ff14SB:Improving
the Accuracy of Protein Side Chain and Backbone Parame-
ters from ff99SB.Journal of Chemical Theory and Compu-
tation, 11: 3696–3713.
Nguyen,H.;Roe,D.R.;andSimmerling,C.2013. Improved
GeneralizedBornSolventModelParametersforProteinSim-
ulations.Journal of Chemical Theory and Computation, 9:
2020–2034.
Rector-Brooks, J.; Lambert, T.; Skreta, M.; Roth, D.; Long,
Y.; Li, Z.-Q.; Zhang, X.; Cretu, M.; Li, F.-Z.; Ganapathy,
T.; Jin, E.; Bose, A. J.; Yang, J.; Neklyudov, K.; Bengio, Y.;
Tong,A.;Arnold,F.H.;andLiu,C.-H.2026. GeneralMulti-
modalProteinDesignEnablesDNA-EncodingofChemistry.
arXiv:2604.05181.
Ribeiro,A.J.M.;etal.2018. MechanismandCatalyticSite
Atlas (M-CSA).Nucleic Acids Research, 46: D618.
Richter, F.; Leaver-Fay, A.; Khare, S. D.; Bjelic, S.; and
Baker, D. 2011. De Novo Enzyme Design Using Rosetta3.
PLoS ONE, 6: e19230.
Röthlisberger,D.;etal.2008. Kempeliminationcatalystsby
computational enzyme design.Nature, 453: 190–195.
Song,Z.;Zhao,Y.;Shi,W.;Jin,W.;Yang,Y.;andLi,L.2024.
Generative Enzyme Design Guided by Functionally Impor-
tant Sites and Small-Molecule Substrates. InProceedings
of the 41st International Conference on Machine Learning,
volume 235 ofProceedings of Machine Learning Research,
46259–46279. PMLR.
Steinegger,M.;andSöding,J.2017. MMseqs2enablessen-
sitiveproteinsequencesearchingfortheanalysisofmassive
data sets.Nature Biotechnology, 35: 1026–1028.
Tantillo, D. J.; Chen, J.; and Houk, K. N. 1998. Theozymes
andcompuzymes:theoreticalmodelsforbiologicalcatalysis.
Current Opinion in Chemical Biology, 2: 743–750.
van Kempen, M.; Kim, S. S.; Tumescheit, C.; Mirdita, M.;
Lee, J.; Gilchrist, C. L. M.; Söding, J.; and Steinegger, M.
2024. Fast and accurate protein structure search with Fold-
seek.Nature Biotechnology, 42: 243–246.
Varadi,M.;Anyango,S.;Deshpande,M.;Nair,S.;Natassia,
C.; Yordanova, G.; Yuan, D.; others; and Velankar, S. 2022.
AlphaFoldProteinStructureDatabase:massivelyexpanding
thestructuralcoverageofprotein-sequencespacewithhigh-
accuracy models.Nucleic Acids Research, 50: D439–D444.
Watson,J.L.;etal.2023. Denovodesignofproteinstructure
and function with RFdiffusion.Nature, 620: 1089–1100.

Zanghellini, A.; et al. 2006. New algorithms and an in sil-
ico benchmark for computational enzyme design.Protein
Science, 15.
Zhang,Y.;andSkolnick,J.2004. Scoringfunctionforauto-
matedassessmentofproteinstructuretemplatequality.Pro-
teins:Structure,Function,andBioinformatics,57:702–710.