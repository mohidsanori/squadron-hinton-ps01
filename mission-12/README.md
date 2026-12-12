# Squadron Hinton — Mission 12: Model Context Protocol (MCP) Tool Gateway

**Course:** 14013 Conversational Artificial Intelligence: History, Application, Future — WiSe 26/27
**Mission:** ps12 — Triangulum Galaxy (SEC-12-M33), AURA Subsystem 12
**Due:** 2027-01-11
**Instructor repo:** [Unisvet/couse-c-ai](https://github.com/Unisvet/couse-c-ai) (`mission-12/`)

A universal tool gateway in plain Python: stateless MCP replicas that need no handshake, a JSON-RPC sanitizer for noisy stdio, two-stage loading of tool schemas, and a security gate with IAM, schema pinning, content scanning and an audit log.

## Squad roster

| Station | Role | Officer | Deliverable |
|---|---|---|---|
| architect | Systems Architect | Mohid | [`mcp_stateless_server.py`](mcp_stateless_server.py) |
| protocol | Communications & Protocol Officer | Sharjeel | [`jsonrpc_frame_sanitizer.py`](jsonrpc_frame_sanitizer.py) |
| data | Data & Payload Specialist | Shayan | [`progressive_disclosure_router.py`](progressive_disclosure_router.py) |
| security | Security & Ethics Sentinel | Ahmed | [`mcp_armor_sentinel.py`](mcp_armor_sentinel.py) |
| all | Squadron report | all four | [`mission-12-doc.md`](mission-12-doc.md), [`mission-12-doc.pdf`](mission-12-doc.pdf) |

`integration_demo.py` runs all four together with extra checks and produces the report's measurements.

## How to run

Python 3.11+, standard library only.

```bash
cd mission-12
python mcp_stateless_server.py
python jsonrpc_frame_sanitizer.py
python progressive_disclosure_router.py
python mcp_armor_sentinel.py
python integration_demo.py
```

The four modules end with the instructor's verification harness, unmodified, and print `[PASS]`.

## Key results

| Experiment | Result |
|---|---|
| 2,000 requests across 4 replicas | stateless served all; a handshake-based design served 497 |
| 20,000 corrupted stdio streams | no exceptions; every return value a valid JSON-RPC object |
| Tool-schema tokens, 50 tools | 92.67 % saved with the brief's 120-token index; 82.69 % with a realistic index of about 1,018 tokens |
| Retrieval in top 3 | 50 / 50 when the query names the domain, 0 / 5 with synonyms |
| Content scan battery | 8 of 10 payloads blocked; a paraphrase and base64 get through |

## Limitations

- The wire format follows the mission brief (`_meta` at the top level of the request); it was not checked against the published MCP specification.
- The content scan is a short signature list, not Google Model Armor, and ranking is lexical.

## Station sign-offs

- [x] **architect** — Systems Architect
- [x] **protocol** — Communications & Protocol Officer
- [x] **data** — Data & Payload Specialist
- [x] **security** — Security & Ethics Sentinel
