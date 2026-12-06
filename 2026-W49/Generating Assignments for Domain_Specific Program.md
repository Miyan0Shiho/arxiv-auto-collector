# Generating Assignments for Domain-Specific Programming Languages with Retrieval-Augmented Generation

**Authors**: Rahad Arman Nabid, Jeni Sorathiya, Stephen MacNeil

**Published**: 2026-12-01 19:41:04

**PDF URL**: [https://arxiv.org/pdf/2612.02668v1](https://arxiv.org/pdf/2612.02668v1)

## Abstract
Large language models (LLMs) can help instructors quickly draft programming assignments, but it can be challenging to ensure that these assignments are fully aligned with course goals, course-specific software, and programming patterns. This is especially true when instructors use pedagogical libraries or teaspoon languages. We investigate the use of retrieval-augmented generation (RAG) to generate assignments based on BRIDGES, a research toolkit and API designed to support the visualization of data structures. Results show that RAG reduces both the iterations needed to produce functional assignments and the hallucination rate, although some hallucinations persist. These preliminary results suggest that RAG may help streamline assignment creation for libraries and languages that are not well represented in LLM training data.

## Full Text


<!-- PDF content starts -->

Generating Assignments for Domain-Specific Programming
Languages with Retrieval-Augmented Generation
Rahad Arman Nabid
rahad.arman.nabid@temple.edu
Temple University
Philadelphia, Pennsylvania, USAJeni Sorathiya
jeni.sorathiya@temple.edu
Temple University
Philadelphia, Pennsylvania, USAStephen MacNeil
stephen.macneil@temple.edu
Temple University
Philadelphia, Pennsylvania, USA
Abstract
Large language models (LLMs) can help instructors quickly draft
programming assignments, but it can be challenging to ensure
that these assignments are fully aligned with course goals, course-
specific software, and programming patterns. This is especially true
when instructors use pedagogical libraries or teaspoon languages.
We investigate the use of retrieval-augmented generation (RAG) to
generate assignments based on BRIDGES, a research toolkit and
API designed to support the visualization of data structures. Re-
sults show that RAG reduces both the iterations needed to produce
functional assignments and the hallucination rate, although some
hallucinations persist. These preliminary results suggest that RAG
may help streamline assignment creation for libraries and languages
that are not well represented in LLM training data.
ACM Reference Format:
Rahad Arman Nabid, Jeni Sorathiya, and Stephen MacNeil. 2027. Generating
Assignments for Domain-Specific Programming Languages with Retrieval-
Augmented Generation. InProceedings of the 58th ACM Technical Symposium
on Computer Science Education V.2 (SIGCSE TS 2027), February 17–20, 2027,
Sacramento, CA, USA.ACM, New York, NY, USA, 2 pages. https://doi.org/
10.1145/3857223.3863002
1 Introduction and Motivation
Instructors are increasingly using LLMs to generate programming
exercises for their students [ 7]. To further customize these exer-
cises to the programming patterns used in the course and to align
them with learning objectives, researchers have investigated using
retrieval-augmented generation (RAG) to provide course context
to the LLM [ 3,8]. However, generating programming exercises can
be particularly challenging for low-resource programming environ-
ments, where APIs and code examples are less frequently repre-
sented in training data. LLMs may therefore hallucinate nonexistent
function calls when generating exercises for these environments.
Many introductory computing courses use simplified programming
environments and libraries designed to support novice program-
mers. Guzdial et al. describe these asteaspoon languages[ 6], which
provide a constrained language that allows students to do mean-
ingful things without the complexity of general-purpose languages.
Examples include teaspoon languages such as Pixel Equations and
Charla-bot [ 6], as well as educational APIs such as BRIDGES [ 2],
Media Computation [ 5], and Turtle graphics [ 1]. In this paper, we
This work is licensed under a Creative Commons Attribution 4.0 International License.
SIGCSE TS 2027, Sacramento, CA, USA
©2027 Copyright held by the owner/author(s).
ACM ISBN 979-8-4007-3076-4/2027/02
https://doi.org/10.1145/3857223.3863002investigate whether RAG can support the generation of program-
ming assignments for these environments. Using the BRIDGES API,
a library that helps students create visualizations to understand
data structure and algorithm concepts, we compare RAG with a
baseline LLM without retrieval to answer these research questions:
RQ1: How effective is RAG in improving the quality of program-
ming assignments?
RQ2: How cost-effective are RAG-generated programming assign-
ments?
2 Methodology
2.1 Assignment Generation
We generated 100 programming assignments with the help of a data
structures and algorithms instructor from an R1 university. The
instructor reviewed the prompts to ensure that they reflected their
approach. Half of the assignments were generated with the LLM
(GPT-5) alone and half with RAG, using combinations of 25 ACM
curricular topics [ 4] and ten BRIDGES datasets selected at random.
In both conditions, the LLM first generated the assignment descrip-
tion and then the corresponding code solution. Each code solution
was executed in the BRIDGES environment to check whether it
ran without errors and produced the expected visualization. If the
code failed, we iterated up to three times, refining the assignment
description each time. In the RAG condition, each generation step
retrieved the five most relevant API documentation chunks.
2.2 Evaluating Quality and Costs
We evaluated the quality of the generated assignments using three
metrics: API utilization, hallucination rate, and functionality [ 7].
We consider technical correctness a prerequisite for pedagogical
usefulness because assignments containing nonexistent APIs or
nonfunctional solutions may be difficult for instructors to identify.
API utilizationmeasures the proportion of relevant APIs used;
hallucination ratemeasures the proportion of referenced APIs
absent from the BRIDGES documentation; andfunctionalityindi-
cates whether the solution was executable initially or within three
repair attempts. We also recorded whether any attempt produced a
logged error or exception, and we manually coded these errors us-
ing a deductive approach. To assess cost-effectiveness, we recorded
input and output tokens, completion time, and estimated token
costs. We compared the RAG and LLM-only conditions on each
metric using Fisher’s exact tests for binary outcomes and Mann–
Whitney U tests for numerical outcomes. We applied the Holm
correction to control for false positives from multiple comparisons.
arXiv:2612.02668v1  [cs.IR]  1 Dec 2026

SIGCSE TS 2027, February 17–20, 2027, Sacramento, CA, USA Rahad Arman Nabid, Jeni Sorathiya, and Stephen MacNeil
Figure 1: Programming assignment generation pipeline with the LLM and RAG
Figure 2: LLM vs. RAG assignments: (a) quality (API utiliza-
tion, hallucination rate) and (b) cost (input/output tokens).
3 Preliminary Results
RQ1: Assignment Quality.RAG produced more functional assign-
ments than the LLM (88% vs. 68%). LLM-generated assignments
frequently failed to produce a BRIDGES visualization link or pro-
duced errors that prevented the code solution from running. Among
successful runs, RAG required a median of one attempt, whereas
the LLM required a median of two attempts.
Higher functionality did not translate into consistently better API
utilization. RAG-generated assignments had higher API utilization
than LLM-generated assignments ( ˜𝑥=33.3%vs.5 .9%; Figure 2(a)),
which is expected because RAG retrieves relevant APIs from the
ChromaDB database, though the difference was not statistically
significant. Investigating the cause of low utilization further, we
found that RAG may favor one concept while overlooking others.
Assignments covering multiple concepts had lower median API
utilization than those covering one concept. For example, an as-
signment onGraph RepresentationsandSortingreferenced graph
APIs but missed sorting-associated APIs.
Finally, RAG-generated assignments also had slightly lower hal-
lucination rates than LLM-generated assignments ( ˜𝑥= 9.09%vs.
14.29%). API hallucination was common across both approaches
(79/100 assignments with logged errors or exceptions, including
some that subsequently succeeded), most often through unavailable
methods or attributes (e.g., GraphAdjList.add_node() ), unsup-
ported arguments (e.g., assignment_number inBridges() ), and
undefined names. Because RAG retrieves only the top five relevant
documents, we hypothesize that incomplete retrieval leaves gaps
that the LLM fills with plausible but undocumented API references.
RQ2: Cost-Effectiveness.RAG-generated assignments required fewer
resources than those generated by the LLM. RAG reduced inputtoken consumption ( ˜𝑥=17,587vs.24 ,082) and output token con-
sumption ( ˜𝑥=9,490vs.22 ,419). These reductions translated into
a lower estimated generation cost per assignment ( ˜𝑥=$0.0047vs.
$0.0101), a reduction of approximately 54%, particularly because
output tokens are more expensive than input tokens. Finally, RAG
also required less generation time ( ˜𝑥=89.9vs.176.7seconds).
4 Implications and Future Work
Our results suggest that RAG could help instructors generate as-
signments that adhere to course-specific APIs, such as BRIDGES.
However, our initial findings suggest that RAG does not consis-
tently improve API utilization or reduce hallucinations. Further-
more, BRIDGES is not entirely private; some information about it is
available online, which might affect hallucinations. Our evaluation
was limited to assignments generated in collaboration with one
instructor using a single dataset. Future work will involve expert
evaluation with multiple datasets to measure pedagogical value,
followed by classroom studies examining student learning.
References
[1]Harold Abelson and Andrea diSessa. 1986.Turtle Geometry: The Computer as a
Medium for Exploring Mathematics. MIT Press. doi:10.7551/mitpress/6933.001.0001
[2]David Burlinson, Mihai Mehedint, Chris Grafer, Kalpathi Subramanian, Jamie Pay-
ton, Paula Goolkasian, Michael Youngblood, and Robert Kosara. 2016. BRIDGES:
A System to Enable Creation of Engaging Data Structures Assignments with
Real-World Data and Visualizations. InProceedings of the 47th ACM Techni-
cal Symposium on Computing Science Education(Memphis, Tennessee, USA)
(SIGCSE ’16). Association for Computing Machinery, New York, NY, USA, 18–23.
doi:10.1145/2839509.2844635
[3]Sagnik Dakshit. 2024. Faculty Perspectives on the Potential of RAG in Computer
Science Higher Education. InProceedings of the 25th Annual Conference on In-
formation Technology Education(El Paso, TX, USA)(SIGITE ’24). Association for
Computing Machinery, New York, NY, USA, 19–24. doi:10.1145/3686852.3686864
[4]Alec Goncharow, Matthew Mcquaigue, Erik Saule, Kalpathi Subramanian, Jamie
Payton, and Paula Goolkasian. 2021. Mapping Materials to Curriculum Standards
for Design, Alignment, Audit, and Search. InProceedings of the 52nd ACM Technical
Symposium on Computer Science Education(Virtual Event, USA)(SIGCSE ’21).
Association for Computing Machinery, New York, NY, USA, 295–301. doi:10.1145/
3408877.3432388
[5]Mark Guzdial. 2003. A media computation course for non-majors. InProceedings
of the 8th Annual Conference on Innovation and Technology in Computer Science Ed-
ucation(Thessaloniki, Greece)(ITiCSE ’03). Association for Computing Machinery,
New York, NY, USA, 104–108. doi:10.1145/961511.961542
[6]Mark Guzdial, Emma Dodoo, Bahare Naimpour, Tamara Nelson-Fromm, and
Aadarsh Padiyath. 2023. Putting a Teaspoon of Programming into Other Subjects.
Commun. ACM66, 5 (April 2023), 24–26. doi:10.1145/3587926
[7]Sven Jacobs, Henning Peters, Steffen Jaschke, and Natalie Kiesler. 2025. Unlimited
Practice Opportunities: Automated Generation of Comprehensive, Personalized
Programming Tasks. InProceedings of the 30th ACM Conference on Innovation
and Technology in Computer Science Education V. 1 (ITiCSE 2025). ACM, 319–325.
doi:10.1145/3724363.3729089
[8]Mihran Miroyan, Chancharik Mitra, Rishi Jain, Gireeja Ranade, and Narges
Norouzi. 2025. Analyzing Pedagogical Quality and Efficiency of LLM Responses
with TA Feedback to Live Student Questions. InProceedings of the 56th ACM
Technical Symposium on Computer Science Education V. 1(Pittsburgh, PA, USA)
(SIGCSETS 2025). Association for Computing Machinery, New York, NY, USA,
770–776. doi:10.1145/3641554.3701965