# Squadron Hinton — Conversational AI Missions

**Course:** 14013 Conversational Artificial Intelligence: History, Application, Future — WiSe 26/27
**Instructor repo:** [Unisvet/couse-c-ai](https://github.com/Unisvet/couse-c-ai)

Our solutions, one folder per mission, matching the instructor repo's layout.

| Mission | Sector Waypoint | Focus | Folder | Due |
|---|---|---|---|---|
| **Mission 01** | *Alpha Centauri* | Socratic Elenchus & Galilean 3-Persona Debate | [`mission-01/`](./mission-01/) | 2026-10-18 |
| **Mission 02** | *Sirius Binary System* | FST Dialogue Systems, Lovelace's Objection & Shannon Noisy Channel | [`mission-02/`](./mission-02/) | 2026-10-25 |
| **Mission 03** | *Pleiades Open Cluster* | Multi-Head Attention, RoPE & Grouped-Query KV-Cache | [`mission-03/`](./mission-03/) | 2026-11-01 |
| **Mission 04** | *Betelgeuse & Orion Molecular Cloud* | DPO, SimPO Verbosity Regularisation & Activation Steering | [`mission-04/`](./mission-04/) | — |
| **Mission 06** | *Eta Carinae & Homunculus Nebula* | Agent State Machine, Tool Dispatcher, MDP Returns & Loop Sentinel | [`mission-06/`](./mission-06/) | — |
| **Mission 07** | *Sagittarius A\** | Tree-of-Thoughts, MCTS/PUCT, Process Reward Model & Event Horizon Pruner | [`mission-07/`](./mission-07/) | — |
| **Mission 08** | *Cygnus X-1 & Veil Nebula* | ReWOO Planner, Reflexion Surgeon, MemGPT Pager & Sandbox Guardian | [`mission-08/`](./mission-08/) | — |
| **Mission 09** | *Tarantula Nebula (LMC)* | Adaptive RAG Router, CRAG / Self-RAG, bfloat16 ColBERT Indexer & Route-Hijack Sentinel | [`mission-09/`](./mission-09/) | — |
| **Mission 10** | *Boötes Deep Void* | OpenTelemetry Tracer, Dual-LLM / CaMeL Defence, Semantic Entropy & Red-Team RBAC Sentinel | [`mission-10/`](./mission-10/) | — |
| **Mission 11** | *Andromeda Galaxy Core* | State Graph, Handoff Contracts, Blackboard & Debate Consensus, Deadlock / Byzantine Sentinel | [`mission-11/`](./mission-11/) | 2027-01-10 |
| **Mission 12** | *Triangulum Galaxy* | MCP Stateless Server, JSON-RPC Sanitizer, Progressive Disclosure & Armor Sentinel | [`mission-12/`](./mission-12/) | 2027-01-11 |
| **Mission 13** | *Sombrero Galaxy* | Agent Skills Loader & Router, A2A Cards and Tasks, SkillScan Sentinel | [`mission-13/`](./mission-13/) | 2027-01-18 |
| **Mission 14** | *Virgo Supercluster* | Open Agent Spec, Human-in-the-Loop Gate, Conversational SRE & Ethical Audit | [`mission-14/`](./mission-14/) | 2027-02-01 |

Each mission folder has its own README with the roster, deliverables, run instructions and station sign-offs.

## Squad

Mohid, Shayan, Sharjeel, Ahmed.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # add the key for your LLM provider; never commit .env
```

`requirements.txt` and `.env.example` are shared by all missions.
