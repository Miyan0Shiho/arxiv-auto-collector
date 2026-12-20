# Multi-Agent Zero Trust Framework for Cyber Attacks Detection and Mitigation

**Authors**: Shovan Roy, Lopamudra Praharaj, Maanak Gupta

**Published**: 2026-12-15 18:20:46

**PDF URL**: [https://arxiv.org/pdf/2612.25038v1](https://arxiv.org/pdf/2612.25038v1)

## Abstract
Zero Trust Architecture (ZTA) requires continuous verification of users, devices, and active sessions to enforce least-privilege access. However, most existing access control approaches evaluate trust only at initial authorization, leaving active sessions vulnerable to post-authentication cyber attacks such as device posture drift, credential cloning, insider command injection, and sensor telemetry fabrication. Extending our prior Agentic-ZTA framework, this paper presents a Retrieval-Augmented Generation (RAG) grounded multi-agent architecture for continuous cyber attack detection and autonomous threat mitigation. A central Policy Engine (PE) agent orchestrates specialized core and supporting LLM agents that continuously monitor live session telemetry, retrieve relevant security policies, system logs, and cyber threat intelligence (CTI), and fuse risk assessments through a confidence-weighted trust algorithm to trigger automated containment actions. We evaluate the framework on a five-zone Internet of Battlefield Things (IoBT) coalition testbed across four MITRE ATT&CK-mapped post-authentication attack scenarios. Across 602 evaluation samples, Agentic-ZTA achieves 95.7% overall detection accuracy, 94.9% precision, 97.7% recall, and a 96.2% F1-score with a 6.9% false positive rate, demonstrating reliable, auditable, and autonomous post-authentication defense.

## Full Text


<!-- PDF content starts -->

This paper is accepted at the 2026 IEEE International Conference on Big Data (IEEE BigData 2026).
© 2026 IEEE. Personal use of this material is permitted. Permission from IEEE must be obtained for all other uses, including reprinting/republishing this
material for advertising or promotional purposes, collecting new collected works for resale or redistribution to servers or lists, or reuse of any copyrighted
component of this work in other works.Multi-Agent Zero Trust Framework for
Cyber Attacks Detection and Mitigation
Shovan Roy∗, Lopamudra Praharaj†, and Maanak Gupta∗
∗Department of Computer Science, Tennessee Tech University, Cookeville, TN, USA
sroy42@tntech.edu, mgupta@tntech.edu
†Department of Computer Science, University of North Carolina Pembroke, Pembroke, NC, USA
lopamudra.praharaj@uncp.edu
Abstract—Zero Trust Architecture (ZTA) requires continuous
verification of users and devices to maintain secure access to
network resources. However, many existing approaches primarily
evaluate trust when access is first granted, leaving active sessions
vulnerable to attacks that occur afterward. Recently, Roy et al.
[1] proposed Agentic-ZTA, a multi-agent architecture, and estab-
lished how Agentic AI can be used for Zero trust enforcement.
This paper extend Agentic-ZTA framework to support contin-
uous cyber attack detection and autonomous mitigation. The
framework uses a Policy Engine (PE) agent to coordinate special-
ized core and supporting agents that monitor active sessions and
assess security conditions. Each agent uses Retrieval-Augmented
Generation (RAG) to retrieve relevant security policies, system
logs, and cyber threat intelligence to support its decisions. We
evaluate the framework on a simulated Internet of Battlefield
Things (IoBT) [2] testbed consisting of four representative attack
scenarios. Across 602 evaluation samples covering four attack
scenarios, Agentic-ZTA achieves an overall detection accuracy
of 95.7% and an F1-score of 96.2%, with 97.7% recall and a
false positive rate of 6.9%. These results show that Agentic-
ZTA can detect and respond to threats that emerge after initial
authorization.
Index Terms—Zero Trust Architecture, Multi-Agent Systems,
Agentic AI, Autonomous Attacks Detection and Mitigation,
Retrieval-Augmented Generation, Cyber Threat Intelligence.
I. INTRODUCTION ANDMOTIVATION
Zero Trust Architecture (ZTA) [3] is a cybersecurity frame-
work based on the principle of “never trust, always verify.”
Unlike traditional security models, ZTA does not grant implicit
trust to users, devices, or services based on their network lo-
cation, organizational affiliation, or ownership. Instead, it pro-
tects critical resources, such as devices, services, workflows,
and network accounts, by enforcing least-privilege access,
fine-grained authorization, and dynamic security policies [4]–
[8]. However, Zero Trust is not limited to initial access
authorization. It also requires continuous monitoring of active
sessions, with reauthentication or reauthorization performed
when security conditions change [9].
These requirements create a close relationship between
attacks detection and access control. An access decision is only
as informative as the evidence available to the decision pro-
cess, and an initially legitimate session may subsequently ex-
hibit behavior that needs further investigation or access restric-
tion. National Institute of Standards and Technology(NIST)
therefore identifies threat intelligence, activity logs, identity
information, and asset-security posture as relevant inputs toZero Trust policy decisions [3]. It also outlines a contin-
uous cycle of assessing threats, adjusting security controls,
and reevaluating trust during ongoing communication. The
resulting architectural challenge is not simply to classify an
individual request as allow or deny, but to translate evolving
security observations into timely, evidence-supported decisions
about continued access.
In our prior work, we introduced Agentic-ZTA, a multi-
agent framework that operationalizes the NIST Policy Deci-
sion Point (PDP)-Policy Enforcement Point (PEP) control loop
with LLM agents for autonomous Zero Trust access control
decisions [1].A Policy Engine (PE) agent orchestrates two
groups of specialized agents: 1) Core agent which may include
Identity Management agent, Public Key Infrastructure (PKI)
agent, and Threat Detection agent 2) Supporting agent which
may include Data Access Policy agent, Security Information
and Event Management (SIEM) agent, Continuous Diagnostics
and Mitigation (CDM) agent, Compliance agent, and Activity
and Logs Monitoring agent. At first, core agent(s) evaluate the
request. A DENY from a core agent is enforced immediately.
If no DENY from core agents, supporting agent(s) are invoked,
and a confidence-weighted trust algorithm fuses all agent trust
evaluation to reach a decision [1]. This framework, like other
LLM-driven access control systems, evaluates trust only at the
moment access is requested [10]–[12]. Policy reasoning stops
once a session is authorized. This leaves two gaps:
1)Reasoning stops at approval.An entity that passes
every security check at initial authorization can become
compromised later in the session. For example, a device
with a valid initial posture may experience firmware
integrity failure minutes afterward. Static, one-time de-
cisions cannot detect subsequent security failures, such
as runtime firmware tampering or posture drift [13].
2)Lack of autonomy.Current LLM-driven security sys-
tems cannot initiate containment or coordinate multi-step
remediation across a live session [14].
This paper extends one-time access decision into au-
tonomous attack detection over the life of a session. We
reuse the PE agent as orchestrator and the core-and-supporting
agent structure. Instead of evaluating a request once at initial
access, the PE agent do scheduled check-ins. If no core
agent detects an attack, the PE agent invokes the supporting
arXiv:2612.25038v1  [cs.CR]  15 Dec 2026

agents. All invoked agents’ assessments are combined using
the confidence-weighted trust algorithm. A fused trust score
at or above the zone threshold means no attack is identified
and the session continues. A score below the threshold, or
an explicit DENY from any core agent, triggers immediate
isolation. This turns the Zero-trust access-control decision
loop into a continuous monitoring loop that re-evaluates trust
continuously, not only at session start.
To ground agent reasoning in verifiable evidence and reduce
hallucinations, we integrate Agentic AI [15] with Retrieval-
Augmented Generation (RAG) [16]. RAG retrieves top-k
relevant policy and cyber threat intelligence (CTI) from a
vectorized knowledge base at inference time, reducing hal-
lucination and keeping agent assessments current with live
telemetry. Beyond decision-making, agents can autonomously
invoke tools to isolate compromised sessions, revoke certifi-
cates, or flag suspicious entities for further review once an
attack is confirmed. This enables rapid threat mitigation and
automated security enforcement without relying on manual
intervention [17], [18].
Our design is motivated by three research questions:
•RQ1:Can the multi-agent architecture be extended to
continuous session monitoring and detecting emerging
threats and mitigating attacks?
•RQ2:Can AI agents make auditable and explainable
decisions to support autonomous threat detection?
•RQ3:Is the inference latency introduced by multi-agent
orchestration low enough for real-time attack detection?
The key contributions of this work are as follows:
1) We extend Agentic-ZTA [1] to autonomous attack detec-
tion by grounding multi-agent reasoning with integrating
real-time telemetry and threat intelligence.
2) We present a threat model with four representative
attack scenarios, each involving legitimately provisioned
entities whose malicious activity can only be detected
and mitigated through continuous, multi-dimensional
evidence correlation.
3) We evaluate Agentic-ZTA across these four scenarios re-
porting accuracy, precision, recall, F1 and false positive
rate.
4) We calculate round-trip latency, PE processing time, and
throughput across concurrency levels to assess whether
the continuous-monitoring loop is feasible for real-time
deployment in a representative IoBT use case.
The remainder of this paper is organized as follows. Section-
II reviews background and related work on Zero Trust Archi-
tecture, RAG-grounded policy reasoning, multi-agent systems
for cyber defense, and reviews the Agentic-ZTA architecture.
Section-III defines the adversary model and threat taxonomy.
Section-IV presents four representative threat scenarios on an
IoBT testbed. Section-V reports detection performance results.
Section-VI concludes the paper.II. BACKGROUND ANDPRELIMINARIES
A. Zero Trust Architecture
The NIST Zero Trust Architecture (ZTA) defines a security
model in which access decisions are based on identity, device
posture, security policies, and contextual information [3]. The
architecture consists of the main logical components: the
Policy Engine (PE), and Policy Enforcement Point (PEP).
The PE evaluates access requests using a trust algorithm,
while the PEP controls access to protected resources based
on the decisions received [3]. The PE relies on supporting
information sources, including identity management systems,
Public Key Infrastructure (PKI), Security Information and
Event Management (SIEM), Continuous Diagnostics and Mit-
igation (CDM), threat intelligence, and network activity logs.
These sources provide security information for risk-based
access decisions and continuous trust reassessment [9]. This
architecture supports fine-grained access control and dynamic
policy enforcement across enterprise, cloud, and IoT environ-
ments [4]–[6], [8], [19], [20]. Consequently, ZTA has become
the dominant access-control paradigm for enterprise, cloud,
and operational environments, codified in U.S. federal policy
and adopted across regulated industries [19], [20]. Its core
requirement is: every access request must be authenticated,
authorized, and continuously re-evaluated through a PDP-PEP
control loop, with no trust granted implicitly on the basis of
network location or prior authorization state.
B. Retrieval-Augmented Generation (RAG) and Policy
Grounding
Lewis et al. [16] introduced Retrieval-Augmented Gen-
eration (RAG), which grounds language model outputs in
retrieved external knowledge, providing a mechanism for
improving factual accuracy. However, LLM-based security ap-
plications remain vulnerable to hallucinations and inconsistent
outputs, raising concerns about the reliability of automated
security decisions [21]. To address these challenges, Agentic-
ZTA [1] employs top-kvector retrieval from a policy knowl-
edge base and greedy decoding (temperature= 0) during
agent inference. The former provides relevant policy evidence
for decision-making, while the latter reduces randomness in
generated responses. Together, these mechanisms promote
more consistent and evidence-grounded agent assessments.
C. Multi-Agent Systems for Autonomous Cyber Defense
Multi-agent systems (MAS) distribute reasoning and op-
erational tasks across specialized autonomous agents, each
maintaining domain-specific operational contexts [22]. In cy-
bersecurity, MAS architectures have been applied to intrusion
detection [23], network traffic classification, and automated
incident response. Early designs relied heavily on static rule
engines. Subsequent work replaced these with reinforcement
learning (RL) and multi-agent RL (MARL) algorithms [24].
However, RL-based approaches show critical drawbacks in
security-sensitive deployments. Formulating well-calibrated

reward functions is challenging, sparse feedback delays train-
ing convergence, and learned policies frequently fail to gen-
eralize against unseen attack scenarios [25], [26].
Deng et al. [18] surveyed vulnerabilities specific to
LLM-driven agent deployments, identifying prompt injection,
knowledge-base poisoning, and orchestration-layer hijacking
as primary threat vectors. Agentic-ZTA [1] reduces hallu-
cination by grounding agent assessments in domain-specific
policies retrieved from a vector knowledge base and employing
greedy decoding to improve response consistency. Each agent
evaluates security evidence, including relevant policies and
telemetry to support evidence-based access decisions.
Beyond reasoning, separation of duties is a fundamental
security principle in multi-agent threat detection. Rather than
allowing a single agent to independently authorize access,
security decisions should incorporate assessments from multi-
ple specialized agents. This approach follows the separation-
of-duties principle established in role-based access control
(RBAC), which distributes responsibilities to reduce the risk
of misuse, fraud, and single-point compromise [27]–[29].
Agentic-ZTA enforces this separation directly within its or-
chestration workflow. Discrete detection tasks, including iden-
tity verification, cryptographic validation, behavioral anomaly
tracking, and policy checks are decoupled into specialized
autonomous agents. To ensure a default-deny policy, any
core agent that flags a confirmed attack triggers immediate
enforcement. Clearing a request as benign requires multi-agent
consensus through formal trust algorithm. Consequently, a
compromised agent can at worst cause an unnecessary deny,
but can never unilaterally allow a genuine threat.
D. Agentic ZTA Architecture
Agentic-ZTA separates policy decision-making from en-
forcement, following the NIST SP 800-207 reference model
[1], [3]. A Policy Engine (PE) agent coordinates two groups
of specialized agents to continuously assess trust throughout
active sessions.
Core agentsare invoked first to identify critical security
threats. If any core agent detects an attack, it issues a DENY ,
and the PE agent triggers immediate enforcement without
invoking supporting agents or performing further trust eval-
uation.
Supporting agentsare invoked only when no core agent
returns a DENY decision. A DENY from any core agent takes
precedence and triggers immediate enforcement through the
PEP, following a fail-safe approach consistent with Zero Trust
principles. Otherwise, the PE combines agent assessments
using a confidence-weighted trust algorithm to determine the
final ALLOW or DENY decision [1]. Each agent grounds its
assessment in relevant evidence retrieved through RAG from
its designated knowledge sources, including policies, teleme-
try, logs, and threat intelligence. The complete architecture,
agent specifications, and trust fusion algorithm are presented
in our companion paper [1]. For completeness, we summarize
the trust fusion algorithm in the Appendix.This paper focuses on evaluating the Agentic-ZTA architec-
ture against concrete attack scenarios.
Inter-Agent CommunicationAgentic-ZTA follows a hub-
and-spoke communication model, where the PE agent coor-
dinates communication with specialized agents through asyn-
chronous HTTP requests. For each access request, the PE
agent sends a structured JSON message to the selected agents
through theiranalyzeendpoints.
III. THREATMODELING ANDATTACKTAXONOMY
A. Adversary Profile and Capabilities
We assume a network-level adversary consistent with
Dolev-Yao model [30]. The adversary can observe, intercept,
modify and inject network packets. However, the adversary
cannot break standard encryption or forge valid digital cer-
tificates. Instead, the adversary steals valid credentials, com-
promises endpoints remotely, or manipulates sensor read-
ings. Our threat scenarios focus on attacks that emerge after
initial authentication, when legitimate sessions are already
active. These scenarios highlight the limitations of one-time
authorization and emphasize the need for continuous trust
verification throughout active sessions, as recommended by
NIST Zero Trust Architecture [3].
B. Threat Taxonomy and Attack Mapping
We model threat behavior using the MITRE ATT&CK®
framework [31], categorizing threats into four distinct classes
(Fig. 1). The four threat classes were evaluated in Section IV:
1)T1: Device Posture Drift or Compromised device
(Class A):Mapped toImpair Defenses(T1562) [31].
A previously verified edge device experiences remote
privilege escalation or firmware tampering mid-session
[32], while continuing to transmit with valid credentials.
2)T2: Concurrent Credential Reuse (Class B):Mapped
toValid Accounts(T1078) andUse Alternate Authentica-
tion Material(T1550) [31]. Valid private keys are cloned
to operate a rogue node concurrently with an authorized
entity from a geographically inconsistent location [33].
3)T3: Insider Command Injection (Class C):Mapped
toCommand and Scripting Interpreter(T1059) and
Exploitation for Client Execution(T1203) [31]. An
authorized user account transmits an operational payload
with unauthorized parameters that violate mission Rules
of Engagement (ROE).
4)T4: Fabricated Sensor Telemetry (Class D):Mapped
toData Manipulation(T1565.001) [31]. A physically
captured sensor continues to authenticate legitimately
but publishes synthetic, low-variance readings to mask
tactical activity [34].
C. Trust Boundaries and Scope
The testbed defines trust boundaries across five network
enclaves: Nation A Tactical, Nation B Tactical, Mission HQ,
Mission Partner, and the Shared Data Fabric [3], [35], as more
detailed in Section IV. Distributed PEP gateways terminate
each boundary. They extract live session telemetry and query

Fig. 1. Agentic-ZTA threat model and multi-agent defense workflow. Top: Adversary capabilities and four post-authentication threat classes (T1: Posture
Drift, T2: Credential Reuse, T3: Command Injection and T4: Data Fabrication) mapped to MITRE ATT&CK techniques. Bottom: The Policy Engine (PE)
coordinates continuous session verification through core and supporting agents, both of which ground their assessments in evidence retrieved through RAG.
A DENY from any core agent triggers immediate enforcement; otherwise, the PE combines agent assessments using confidence-weighted trust algorithm and
compares the resulting trust score against the zone-specific threshold (T≥τ z) to determine whether access continues or is revoked.
the PE Agent. Each zone enforces an independent trust thresh-
oldτ zto reflect its sensitivity requirements.
We assume that PEP gateways, the PE orchestrator, and
local vector stores are securely deployed and uncompromised.
Our evaluation focuses on network, device, and session-level
attacks (T1–T4). Direct adversarial attacks against the agent
framework itself such as direct prompt injection, indirect
prompt injection [36], [37] or RAG poisoning [38] fall outside
of the scope of this study.
IV. USECASETHREATSCENARIOS
To evaluate Agentic-ZTA, we deployed four representative
threat scenarios within an Internet of Battlefield Things (IoBT)
testbed (Fig.2). The network connects five enclaves: Nation A
Tactical, Nation B Tactical, Mission HQ, Mission Partner, and
the Shared Data Fabric.
In all four scenarios, the subject passes initial authentication.
Initial access is granted because credentials, certificates, and
user roles are authentic at session start. The threat emergeslater in the session. These scenarios demonstrate how Agentic-
ZTA detects post-authorization attacks and takes autonomous
action. Note that the trust scores are calculated using the trust
algorithm proposed in Roy et al [1], as mentioned in the
Appendix.
A. Use Case 1: Device Compromise (Class A)
Initial Access:An unmanned aerial vehicle (UAV-04) in
Nation A establishes a telemetry stream to the Shared Data
Fabric. During initial authentication, the UA V presents a valid
digital certificate and a verified firmware integrity status. Upon
successful verification, access is granted.
Attack Event:After the session is established, an adversary
exploits an unpatched software vulnerability on the UA V ,
compromising its system integrity. The attack modifies critical
configuration files, causing the device’s firmware integrity hash
to differ from its previously verified baseline, despite the
session remaining authenticated.
Agentic-ZTA Detection Workflow:

Fig. 2. Five-zone IoBT coalition testbed topology. Distributed Policy Enforcement Point (PEP) intercept every access request and query the Policy Engine
(PE) Agent for threat verification
1) During the active session, the PEP forwards updated
UA V security posture information to the PE Agent for
continuous trust evaluation.
2) The PE Agent first invokes the core agents, which val-
idate the UA V’s identity, credentials, and threat indica-
tors. Since no core agent returns aDENY, the evaluation
proceeds to the supporting agents.
3) The PE Agent then calls the supporting agents. The
CDM Agent retrieves the UA V’s expected firmware
baseline via RAG and flags configuration drift.
4) The confidence-weighted trust score drops below the
zone threshold.
5) The PE Agent issues aDENYdecision. It calls
isolate_subject()to close the session and
cut_off_network()to block the UA V .
B. Use Case 2: Duplicate Identity (Class B)
Initial Access:A reconnaissance UA V (UAV-01) operates
within the Nation A Tactical Network, holding an active,
authenticated session with the local Command-and-Control
(C2) server.
Attack Event:An adversary compromisesUAV-01and
obtains its private key and digital certificate. The stolen
credentials are then installed on a rogue UA V (UAV-045)
operating within the same tactical zone. While the legitimateUAV-01maintains an active session with the C2 server, the
rogue UA V attempts to establish a separate session using
the cloned credentials, resulting in concurrent authentication
attempts under the same identity.
Security Rule Evaluation:Although the presented certifi-
cate is cryptographically valid, the PKI Agent detects its
concurrent use across sessions originating from conflicting
network contexts. By correlating active session records with
identity security policies retrieved through RAG, the agent
identifies a potential credential-cloning attack. The conflicting
session evidence triggers aDENYverdict, which the PE Agent
prioritizes for immediate enforcement.
Agentic-ZTA Detection Workflow:
1) Upon receiving the new authentication request, the PE
Agent invokes the core agents to evaluate identity,
certificate validity, and potential security threats.
2) The PKI Agent queries active session records in its
RAG vector store. It discovers that the exact certificate
fingerprint is already transmitting from an incompatible
network address.
3) Certificate cloning is a direct indicator of compromise.
The PKI core agent immediately returns a DENY verdict
(dPKI= 1) with high confidence [1].
4) PE Agent terminates further evaluation without invoking
supporting agents.

5) The PE Agent halts the request. It executes
cut_off_network()to suspend the connection and
triggersrevoke_credentials()to blacklist the
stolen certificate.
C. Use Case 3: Command Injection (Class C)
Initial Access:An authorized analyst at Mission HQ es-
tablishes an authenticated session with the tactical network
using theCmd-Analystrole. The analyst is permitted to
issue operational commands to units in Nation B through the
Shared Data Fabric.
Attack Event:An insider (or hijacked workstation) injects
modified target coordinates into a command packet, redirecting
the intended operation toward an unauthorized location. Al-
though the command originates from a valid user session, the
modified coordinates violate operational Rules of Engagement
(ROE).
Agentic-ZTA Detection Workflow:
1) The PE Agent first invokes the core agents to verify
the analyst’s identity, credentials, and relevant threat
indicators. Since no core agent returns aDENY, the PE
proceeds to evaluate the supporting agents.
2) The Data Access Policy Agent retrieves relevant autho-
rization policies and ROE constraints through RAG. It
identifies that the modified target coordinates fall outside
the permitted operational boundaries, indicating a policy
violation.
3) The SIEM Agent correlates the command activity with
historical logs and identifies an unusual burst of com-
mands, providing additional evidence of suspicious be-
havior.
4) The PE Agent combines the agents’ trust scores and
confidence values through weighted trust fusion. The
resulting trust score falls below the configured zone-
specific threshold.
5) The PE Agent halts the request issuing aDENYdecision.
It callesisolate_subject()and prevent further
malicious activity.
D. Use Case 4: Fabricated Sensor Telemetry (Class D)
Initial Access:An unattended ground sensor (UGS) peri-
odically transmits acoustic and motion telemetry to Mission
Partner forces using valid credentials.
Attack Event:Adversaries compromise the UGS and ma-
nipulate its telemetry output to conceal troop movements.
Instead of reporting actual acoustic and motion activity, the
compromised sensor continuously transmits fabricated, con-
stant readings with zero variance, creating a false impression
of inactivity.
Agentic-ZTA Detection Workflow:
1) Core agents validate the sensor’s identity and certifi-
cates. As no core agent returnsDENY, the request
proceeds to supporting agents.
2) The PE Agent invokes the Activity and Logs Monitoring
Agent, which retrieves historical telemetry patterns viaRAG and compares them with the incoming sensor
readings.
3) The agent identifies near-zero variance (σ2≈0) over
consecutive readings and inconsistencies with neighbor-
ing sensors, indicating potentially fabricated telemetry.
4) The PE Agent combines the agents’ assessments through
confidence-weighted trust fusion. The resulting trust
score falls below the zone-specific threshold.
5) The PE Agent returnsDENYand calls
isolate_subject(). The compromised UGS’s
session is terminated, and further telemetry transmission
is blocked.
V. EXPERIMENTALEVALUATION
A. Testbed and Dataset Generation
The testbed was deployed on virtual machines (VMs) run-
ning Linux with multiple lightweight Linux Containers (LXC)
running within the VMs to host the individual components. All
agents shared a single locally hosted LLM backend, powered
byLlama 3.1:8Bthrough Ollama. Rather than deploying
separate models for individual agents, the framework used
a common LLM instance to support inference across all
specialized agents.
We evaluate Agentic-ZTA using 602 labeled samples gen-
erated on the testbed. The dataset spans the four threat
classes detailed in Section IV. To thoroughly test the system
against both obvious attacks and subtle anomalies, we applied
stratified sampling across four distinct traffic conditions: strong
threat signals, weak threat signals, noisy benign traffic, and
clean baseline traffic.
Ground-truth labels were assigned by simulation scripts
during generation. Across all evaluation metrics,THREATas
the positive class andBENIGNas the negative class.
Usingall-MiniLM-L6-v2[39] embeddings and cosine
similarity, we comparedk∈ {1,3,5,7}. Atk= 3, Recall
and Hit Rate reached 1.0, with MRR of 0.9286 and nDCG of
0.9473. Increasingkprovided no additional recall but reduced
precision. Thus,k= 3was selected to balance retrieval
coverage and contextual overhead, although these findings are
limited to the seven-query evaluation set.
B. Detection Quality
Table I summarizes the confusion counts and classification
metrics for Agentic-ZTA across all four threat classes The
evaluation uses stratified sampling across four traffic condi-
tions: strong threat signals, weak threat signals, benign noisy
traffic, and clean baselines. This structure ensures that the
system is tested on obvious attacks as well as subtle, edge-case
anomalies.
1) Class A: Compromised Device:Agentic-ZTA identified
all 89 compromised device events without a single false nega-
tive, achieving a 100% recall rate. It produced 5 false positives
out of 141 requests, reaching 96.5% accuracy and an F1-score
of 0.973. In operational networks, eliminating false negatives
is critical. The framework ensures that hijacked endpoints
cannot remain active after post-authentication posture drift.

TABLE I
AGENTIC-ZTADETECTION RESULTS:CONFUSION COUNTS AND CLASSIFICATION METRICS ACROSS ALL FOUR THREAT CLASSES. THREAT =POSITIVE
CLASS.
Class TP TN FP FN Acc Prec Rec F1 FPR
A: Compromised device (n=141) 89 47 5 0 0.965 0.947 1.000 0.973 0.096
B: Duplicate identity (n=141) 66 69 1 5 0.957 0.985 0.930 0.957 0.014
C: Command injection (n=160) 80 72 6 2 0.950 0.930 0.976 0.952 0.077
D: Fabricated telemetry (n=160) 98 55 6 1 0.956 0.942 0.990 0.966 0.098
Overall (n=602) 333 243 18 8 0.957 0.949 0.977 0.962 0.069
2) Class B: Duplicate Identity:For credential reuse and
certificate cloning, the framework achieved 95.7% accuracy
and 98.5% precision. It recorded the lowest false positive
rate across all categories at 1.4%, with only a single false
alarm across 141 samples. High precision is vital in tactical
deployments. It ensures that friendly mission units are not
locked out of communications by mistake.
3) Class C: Command Injection:Agentic-ZTA achieved
95.0% accuracy and 97.6% recall on command injection
attacks. The system successfully flagged 80 true positives,
with 6 false positives and 2 false negatives. The two missed
threats occurred under weak-signal conditions where payload
variations closely mirrored benign commands. Nonetheless,
the 0.952 F1-score demonstrates that content-aware inspection
reliably catches malformed payloads and authorization over-
rides.
4) Class D: Fabricated Sensor Telemetry:For fabricated
sensor telemetry attacks, the framework achieved 95.6% ac-
curacy, 99.0% recall and an F1-score of 96.6%. It detected 98
of the 99 malicious events, missing only one instance. Among
61 benign events, 55 were correctly classified, while six were
incorrectly flagged as threats, resulting in a false positive
rate of 9.8%. These results demonstrate the framework’s
effectiveness in detecting fabricated sensor telemetry while
maintaining a relatively low false positive rate.
5) Overall Performance:Across all 602 evaluation sam-
ples, Agentic-ZTA delivered 95.7% overall accuracy, 94.9%
precision, and 97.7% recall. The overall false positive rate
was kept at 6.9%, leading to an aggregate F1-score of 0.962.
These metrics confirm that coordinated multi-agent reasoning
provides dependable detection across varied operational sce-
narios, balancing high sensitivity with a low false alarm rate.
C. Performance Evaluation
We evaluate Agentic-ZTA across three key performance
metrics: Round-Trip Latency (RTL), PE Agent execution
time and throughput. Measurements were collected on the
containerized testbed under concurrent request batchesn∈
{1,5,10,20,30,40,50,60}.
Timing begins the moment the PEP intercepts and dis-
patches a normalized request to the PE Agent, and concludes
when the PEP receives the policy verdict and executes en-
forcement. Total RTL is divided into two primary parts:1)PE Processing Time (PE):The duration of orchestrator
reasoning, sub-agent invocations, and trust fusion calcu-
lations.
2)System Overhead (OH):The auxiliary latency from
vector database similarity searched (RAG retrieval), PEP
request normalization, inter-container network transit
and tool calling.
Fig. 3. Agentic-ZTA performance characteristics across concurrency levels
n∈ {1, . . . ,60}: Decomposition of Round-Trip Latency into PE Agent
processing time and system overhead.
1) Round-Trip Latency:Table II presents the mean latency
profile and request success rate as concurrency scales from
n= 1ton= 60. At single request load (n= 1), Agentic-
ZTA achieves a mean RTL of 44.56 s, with PE reasoning
taking 18.92 s and system overhead accounting for 25.64 s.
As concurrent load scales ton= 60, mean RTL reaches
2,242.39 s due to resource competition across containerized
microservices.
Across all evaluation tiers, system overhead consistently
represents 51.9% to 60% of total round-trip latency, while PE
agent reasoning accounts for the remaining 40% to 48%. The
overhead growth is primarily driven by concurrent ChromaDB
vector lookups and inter-process socket I/O rather than policy
deadlocks. The evaluation pipeline demonstrated high reliabil-
ity under load, maintaining a 100% success rate across most
concurrency tiers and dipping only slightly to 97% atn= 30
and 99% atn= 40.

TABLE II
AGENTIC-ZTAROUND-TRIP LATENCY(RTL),EXECUTION BREAKDOWN,
AND THROUGHPUT ACROSS CONCURRENCY LEVELS. ALL LATENCY
VALUES ARE IN SECONDS. SR = SUCCESSRATE.
nSR RTL PE OH s/req req/min
1 100% 44.56 18.92 25.64 44.56 1.35
5 100% 183.26 82.24 101.02 36.65 1.64
10 100% 354.48 141.75 212.73 35.45 1.69
20 100% 743.81 357.77 386.04 37.19 1.61
30 97% 1111.89 528.39 583.50 37.06 1.62
40 99% 1471.34 648.51 822.83 36.78 1.63
50 100% 1929.29 894.09 1035.20 38.59 1.55
60 100% 2242.39 980.64 1261.74 37.37 1.61
OH = Overhead (vector retrieval + PEP mediation + network I/O).
2) Throughput:The calculated throughput remains rel-
atively stable across increasing concurrency levels, rang-
ing from 1.35 to 1.69 req/min. Atn= 1, throughput is
1.35 req/min, increasing to 1.64 req/min atn= 5and reaching
its maximum of 1.69 req/min atn= 10. Beyondn= 10,
throughput stabilizes within 1.55–1.63 req/min acrossn∈
{20,30,40,50,60}, indicating that increasing concurrency
does not yield substantial additional throughput.
Although round-trip latency increases from 44.56 s atn= 1
to 2242.39 s atn= 60, the framework maintains a success
rate of 97–100% across all concurrency levels. These findings
suggest that the multi-agent orchestration pipeline remains
operational under increasing workloads, but experiences lim-
ited throughput scalability. The growing latency highlights the
computational and communication overhead associated with
concurrent agent execution, emphasizing the need for further
optimization to support time-sensitive Zero Trust enforcement.
These findings complement our three research questions.
Agentic-ZTA’s two-stage core/supporting agent design enables
continuous verification while maintaining high detection ac-
curacy and a low false-positive rate (RQ1). RAG grounding
supports evidence-based and auditable access-control deci-
sions through retrieved security policies and threat intelligence
(RQ2). Finally, the latency and throughput evaluation demon-
strates the framework’s ability to process concurrent requests
up ton= 60, while revealing that orchestration overhead
and increasing response latency remain important challenges
for achieving real-time autonomous Zero Trust enforcement
(RQ3).
VI. CONCLUSION
This paper extends the Agentic-ZTA framework to support
post-authentication threat detection and autonomous mitigation
in Zero Trust environments. The Policy Engine (PE) coordi-
nates core and supporting agents, each grounding its assess-
ments in security evidence retrieved through RAG, includ-
ing policies, telemetry, system logs, and threat intelligence.
A DENY from any core agent triggers immediate enforce-
ment, while requests without a core-agent DENY undergo
confidence-weighted trust fusion to determine whether access
should continue or be revoked.We evaluated Agentic-ZTA in a virtualized Internet of Bat-
tlefield Things (IoBT) testbed across four post-authentication
attack scenarios: device compromise, duplicate identity, com-
mand injection, and fabricated sensor telemetry. Across 602
labeled samples, the framework achieved 95.7% accuracy,
94.9% precision, 97.7% recall, and a 96.2% F1-score, with
a false positive rate of 6.9%. Recall remained above 93% and
the false positive rate below 10% across all four threat classes.
These findings demonstrate the feasibility of coordinated,
RAG-grounded multi-agent assessment for detecting attacks
that emerge after initial authentication.
As a PoC implementation, the current evaluation focuses
on event-level detection rather than continuous session-level
performance in operational environments. Future research will
investigate reducing detection-to-containment latency, false-
isolation rates, and improving performance. We also plan
to examine the framework’s resilience against agent-targeted
attacks including prompt injection, RAG knowledge-base poi-
soning, and malicious agent responses.
ACKNOWLEDGMENT
This work is partially supported and developed under the
National Science Foundation Research Traineeship (NRT)
award # 2346001, NSF grant # 2416990, and National Se-
curity Agency award H98230-24-1-0102 at Tennessee Tech
University.
REFERENCES
[1] S. Roy, L. Praharaj, M. Gupta, and B. Thuraisingham, “Agentic-zta: A
multi-agent architecture for autonomous zero trust enforcement,” 2026.
[Online]. Available: https://arxiv.org/abs/2610.05782
[2] T. Abdelzaheret al., “Toward an internet of battlefield things: A
resilience perspective,”Computer, vol. 51, no. 11, pp. 24–36, Nov. 2018.
[3] S. Rose, O. Borchert, S. Mitchell, and S. Connelly, “Zero trust archi-
tecture,” National Institute of Standards and Technology, Gaithersburg,
MD, USA, Tech. Rep. NIST Special Publication 800-207, Aug. 2020.
[4] S. Ameer, L. Praharaj, R. Sandhu, S. Bhatt, and M. Gupta, “Zta-iot: A
novel architecture for zero-trust in iot systems and an ensuing usage
control model,”ACM Trans. Priv. Secur., vol. 27, no. 3, Aug. 2024.
[Online]. Available: https://doi.org/10.1145/3671147
[5] S. Ameer, M. Gupta, S. Bhatt, and R. Sandhu, “Bluesky: Towards
convergence of zero trust principles and score-based authorization for
IoT enabled smart systems,” inProc. 27th ACM Symposium on Access
Control Models and Technologies (SACMAT), 2022, pp. 235–244.
[6] C. Katsis and E. Bertino, “Zt-sdn: an ml-powered zero-trust architecture
for software-defined networks,”ACM Transactions on Privacy and
Security, vol. 28, no. 2, pp. 1–35, 2025.
[7] ——, “Zt-xpn: An end-to-end zero-trust architecture for next generation
programmable networks,” in2025 IEEE 11th International Conference
on Network Softwarization (NetSoft), 2025, pp. 528–536.
[8] R. Chandramouli and Z. Butcher, “A zero trust architecture model for ac-
cess control in cloud-native applications in multi-location environments,”
National Institute of Standards and Technology, Tech. Rep., 2023, nIST
Internal Report.
[9] O. Borchert, G. Howell, A. Kerman, S. Rose, M. Souppayaet al.,
“Implementing a zero trust architecture: High-level document,” National
Institute of Standards and Technology, Gaithersburg, MD, USA, Tech.
Rep. NIST Special Publication 1800-35, Jun. 2025.
[10] S. Roy, “Agenticcyber: a genai-powered multi-agent system for multi-
modal threat detection and adaptive response in cybersecurity,”arXiv
preprint arXiv:2512.06396, 2025.
[11] C. E. Rubio-Medrano, A. Kotak, W. Wang, and K. Sohr, “Pairing human
and artificial intelligence: Enforcing access control policies with llms
and formal specifications,” inProc. 29th ACM Symposium on Access
Control Models and Technologies (SACMAT), 2024, pp. 105–116.

[12] Y . Chenget al., “Say what you mean: Natural language access control
with large language models for internet of things,”arXiv preprint
arXiv:2505.23835, 2025.
[13] I. De Oliveira Nunes, S. Jakkamsetti, N. Rattanavipanon, and G. Tsudik,
“On the toctou problem in remote attestation,” inProceedings of
the 2021 ACM SIGSAC conference on computer and communications
security, 2021, pp. 2921–2936.
[14] S. N. Zisad and R. Hasan, “Llmac: A global and explainable access
control framework with large language model,” in2026 IEEE 23rd
Consumer Communications & Networking Conference (CCNC). IEEE,
2026, pp. 1–6.
[15] N. Kshetri, “Transforming cybersecurity with agentic ai to combat
emerging cyber threats,”Telecommunications Policy, p. 102976, 2025.
[16] P. Lewiset al., “Retrieval-augmented generation for knowledge-
intensive NLP tasks,” inAdvances in Neural Information Processing
Systems (NeurIPS), vol. 33, 2020, pp. 9459–9474. [Online]. Available:
https://arxiv.org/abs/2005.11401
[17] S. Yaoet al., “ReAct: Synergizing reasoning and acting in
language models,” inProc. International Conference on Learning
Representations (ICLR), Kigali, Rwanda, May 2023. [Online]. Available:
https://arxiv.org/abs/2210.03629
[18] Z. Deng, Y . Guo, C. Han, W. Ma, J. Xiong, S. Wen, and Y . Xiang,
“AI agents under threat: A survey of key security challenges and future
pathways,”ACM Computing Surveys, vol. 57, no. 7, pp. 1–36, 2025.
[19] National Security Agency (NSA), “Embracing a zero trust
security model,” National Security Agency, Fort Meade, MD,
USA, Cybersecurity Information Sheet, Feb. 2021. [Online].
Available: https://media.defense.gov/2021/Feb/25/2002588479/-1/-1/0/
CSI EMBRACING ZTSECURITY MODEL UOO115131-21.PDF
[20] R. Ward and B. Beyer, “BeyondCorp: A new approach to enterprise
security,”USENIX ;login:, vol. 39, no. 6, pp. 6–11, Dec. 2014. [Online].
Available: https://www.usenix.org/publications/login/dec14/ward
[21] Y . Yaoet al., “A survey on large language model (LLM) security and
privacy: The good, the bad, and the ugly,”High-Confidence Computing,
vol. 4, no. 2, p. 100211, 2024.
[22] R. C. Cardoso and A. Ferrando, “A review of agent-based programming
for multi-agent systems,”Computers, vol. 10, no. 2, p. 16, 2021.
[23] T. Zhang, Y . Wang, and Z. Wei, “Multi-agent deep reinforcement learn-
ing for collaborative intrusion detection in heterogeneous networks,” in
Proc. IEEE International Conference on Communications (ICC), 2023.
[24] K. Hammar and R. Stadler, “Learning security strategies through game
play and optimal stopping,” inProc. IEEE International Conference on
Machine Learning and Applications (ICMLA), 2022.
[25] G. Apruzzese, P. Laskov, E. M. de Oca, W. Mallouli, L. B. Rapa, A. V .
Grammatopoulos, and F. D. Franco, “The role of machine learning in
cybersecurity,”Digital Threats: Research and Practice, vol. 4, no. 1, pp.
1–38, 2023.
[26] D. Arp, E. Quiring, F. Pendlebury, A. Warnecke, F. Pierazzi, C. Wress-
negger, L. Cavallaro, and K. Rieck, “Lessons learned on machine
learning for computer security,”IEEE Security & Privacy, vol. 21, no. 5,
pp. 72–77, 2023.
[27] R. S. Sandhu and P. Samarati, “Access control: Principles and practice,”
IEEE Communications Magazine, vol. 32, no. 9, pp. 40–48, 1994.
[28] R. T. Simon and M. E. Zurko, “Separation of duty in role-based
environments,” inProceedings of the 10th IEEE Computer Security
Foundations Workshop (CSFW’97). IEEE, 1997, pp. 183–194.
[29] R. A. Botha and J. H. P. Eloff, “Separation of duties for access control
enforcement in workflow environments,”IBM Systems Journal, vol. 40,
no. 3, pp. 666–682, 2001.
[30] D. Dolev and A. Yao, “On the security of public key protocols,”IEEE
Transactions on Information Theory, vol. 29, no. 2, pp. 198–208, 1983.
[31] The MITRE Corporation, “MITRE ATT&CK®: Enterprise and
Mobile Tactics and Techniques,” 2023. [Online]. Available: https:
//attack.mitre.org/
[32] S. Hristozov, M. Wettermann, and M. Huber, “A toctou attack on dice
attestation,” inProceedings of the Twelfth ACM Conference on Data and
Application Security and Privacy, 2022, pp. 226–235.
[33] J. R. Douceur, “The sybil attack,” inInternational workshop on peer-
to-peer systems. Springer, 2002, pp. 251–260.
[34] V . P. Illiano and E. C. Lupu, “Detecting malicious data injections in
wireless sensor networks: A survey,”ACM Computing Surveys, vol. 48,
no. 2, pp. 24:1–24:33, 2015.
[35] A. Kott, A. Swami, and B. J. West, “The internet of battlefield things,”
Computer, vol. 49, no. 12, pp. 70–75, Dec. 2016.[36] F. Perez and I. Ribeiro, “Ignore previous prompt: Attack techniques for
language models,” inNeurIPS Workshop on Machine Learning Safety,
2022. [Online]. Available: https://arxiv.org/abs/2211.09527
[37] K. Greshake, S. Abdelnabi, S. Mishra, C. Endres, T. Holz, and
M. Fritz, “Not what you’ve signed up for: Compromising real-world
llm-integrated applications with indirect prompt injection,” inProc. 16th
ACM Workshop on Artificial Intelligence and Security (AISec), 2023, pp.
79–90.
[38] W. Zou, R. Geng, B. Wang, and J. Jia, “PoisonedRAG: Knowledge
corruption attacks to retrieval-augmented generation of large language
models,” inProc. 33rd USENIX Security Symposium, 2024. [Online].
Available: https://arxiv.org/abs/2402.07867
[39] Sentence-Transformers, “all-MiniLM-L6-v2,” https://huggingface.co/
sentence-transformers/all-MiniLM-L6-v2, 2021, hugging Face model
repository. Accessed: 2026-09-15.
[40] J. H. Saltzer and M. D. Schroeder, “The protection of information in
computer systems,”Proceedings of the IEEE, vol. 63, no. 9, pp. 1278–
1308, Sep. 1975.
APPENDIX
TRUSTALGORITHM[1]
The PE Agent receives an independent assessment from
each invoked agent, and these assessments can differ in score
and confidence. A trust algorithm converts them into one
auditable ALLOW or DENY decision. It addresses three
needs. First, it gives the PE Agent a deterministic, reproducible
fusion step, so the final decision does not rest on LLM
judgment alone. Second, it weights each assessment by the
agent’s stated confidence, so uncertain agents influence the
decision less. Third, it enforces the default-deny principle: a
core-agent DENY overrides fusion, and an empty agent set
defaults to DENY [40].
Algorithm 1Trust Algorithm
Require:Access requestq, core agent setC, supporting agent
setS, destination zonez(q), zone thresholdτ z(q)
Ensure:Decision∈ {ALLOW, DENY}with provenanceΠ
1:InvokeCin parallel forq, collect triples{⟨d i, si, ci⟩}i∈C q,
whereC q⊆ Cis the set of core agents that responded
2:if|C q|= 0then
3:return⟨DENY,Π =
{no core agent, fail-safe default}⟩
4:end if
5:for alli∈ C qdo
6:ifd i= 1then
7:return⟨DENY,Π={denied bya i}⟩
8:end if
9:end for
10:InvokeSin parallel forq, collect triples{⟨d i, si, ci⟩}i∈S q
11:A q← C q∪ Sq
12:ComputeTvia Eq.(1)
13:ifT≥τ z(q)then
14:return⟨ALLOW,Π={T, τ z(q)}⟩Eq.(2)
15:else
16:return⟨DENY,Π={T, τ z(q)}⟩
17:end if

A. Inputs and Notation
For an access requestq, invocation proceeds in two stages.
The PE agent first invokes thecoreagentsC ⊂ {a 1, . . . , a 8}in
parallel, yielding responses fromC q⊆ C. Eacha i∈ Cqreturns
a triple⟨d i, si, ci⟩, whered i∈ {0,1}is its recommended
action (1=DENY),s i∈[0,1]is itstrust score(higher
=more trustworthy), andc i∈[0,1]is its self-reported
confidence. A DENY action from any core agent is final and
is directly enforceable by the PEP. Thesupportingagents
S={a 1, . . . , a 8} \ Care not invoked in this case, and trust
fusion is not performed. Only if no core agent returns DENY
does the PE agent invokeSin parallel, yieldingS q⊆ S, each
returning a triple in the same format. We writeA q=C q∪ Sq
for the full set of agents that responded for queryq.τ z∈[0,1]
is the zone-specific trust threshold assigned to the destination
zonez.
B. Aggregated Trust Score Calculation
When no core agents issue a DENY , the aggregate trust
scoreTis the confidence-weighted mean of trust scores across
allinvoked agents:
T=∑︂
i∈A qcisi
∑︂
i∈A qci.(1)
C. Final Trust Decision
Algorithm 1 presents the complete trust fusion procedure.
Two decision branches are evaluated in priority order.
Fail-safe default.If no core agents are invoked for a given
request, the system returns DENY immediately, consistent
with the fail-safe default principle [40].
Core-agent DENY.If any agenta i∈ A q∩ Crecommends
denial (d i= 1), the system issues a DENY decision immedi-
ately, without waiting for the remaining agents’ assessments.
IAM, PKI, and Threat Detection act as core agents. A DENY
from any one of these agents applies to cases such as a
confirmed identity anomaly, a compromised certificate, or an
active threat, and the agent enforces the DENY action directly.
Trust fusion does not run in these cases, andTis undefined.
This follows the fail-safe default principle [40].
Threshold decision:Otherwise, the final decision is de-
termined by the trust thresholdτ zof the zone hosting the
requested resource:
Decision(q) ={︄
ALLOW, T≥τ z,
DENY, T < τ z.(2)
Stricter zones have a higher trust threshold: the same request
that is allowed atτ z=0.70in a low-sensitivity zone is denied
againstτ z=0.85in a high-sensitivity zone.
Every decision is accompanied by a provenance recordΠ
containingT(when computed) and the agentic rationale.D. Continuous validation
Once the PE agent grants access, the session is not treated
as a one-time decision. Sessionkgranted at timet 0remains
subject to periodic re-evaluation at interval∆t= 10min: at
each checkpointt j=t0+j∆t, the PE agent re-invokes the
same agent setA q=C q∪ Sqagainst the session’s current
state and recomputes trustT jvia Eq. (1).