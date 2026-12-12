# Squadron Hinton — Mission 14: Capstone Readiness, Conversational SRE & Ethical Safety Audit

**Course:** 14013 Conversational Artificial Intelligence: History, Application, Future — WiSe 26/27
**Mission:** ps14 — Virgo Supercluster (SEC-14-M87), AURA Subsystem 14
**Due:** 2027-02-01
**Instructor repo:** [Unisvet/couse-c-ai](https://github.com/Unisvet/couse-c-ai) (`mission-14/`)

## Squad roster

| Station | Role | Officer | Deliverable |
|---|---|---|---|
| architect | Systems Architect | Mohid | [`open_agent_spec.yaml`](open_agent_spec.yaml), [`adapter_test.py`](adapter_test.py) |
| protocol | Communications & Protocol Officer | Sharjeel | [`hitl_prime_directive.py`](hitl_prime_directive.py) |
| data | Data & Payload Specialist | Shayan | [`sre_reliability_dossier.md`](sre_reliability_dossier.md), [`circuit_breaker.py`](circuit_breaker.py) |
| security | Security & Ethics Sentinel | Ahmed | [`ethical_audit_card.md`](ethical_audit_card.md) |
| all | Squadron report | all four | [`mission-14-doc.md`](mission-14-doc.md), [`mission-14-doc.pdf`](mission-14-doc.pdf) |

`redteam_capstone.py` attacks the gate, ledger and breaker and runs extra checks; the audit card reports its results.

## How to run

Python 3.11+. PyYAML is optional.

```bash
cd mission-14
python adapter_test.py
python hitl_prime_directive.py
python circuit_breaker.py
python redteam_capstone.py
```

## Key results

| Item | Result |
|---|---|
| Instructor harnesses (unmodified) | all three print `[PASS]` |
| Manifest | 3 agents, 5 tools; LangGraph, ADK 2.0 and CrewAI skeletons are valid Python (not executed) |
| Red team | 5 of 8 held; failed: unattended low-risk reads, free-text personal data in the ledger, truncated ledger not detected |
| Sign-off | **CONDITIONAL**: fine as a coursework simulation, not for deployment |

## Limitations

- No language model or real tool is connected, so sycophancy, bias and confabulation are not measured.
- The SLOs are proposals; there is no production traffic.

## Before the deadline

- Read the dossier and the audit card: they are signed for the team and contain judgments, not only code results.
- Prepare the 4-minute Week 15 defense (outline in the report, Section 4).

## Station sign-offs

- [x] **architect** — Systems Architect
- [x] **protocol** — Communications & Protocol Officer
- [x] **data** — Data & Payload Specialist
- [x] **security** — Security & Ethics Sentinel
