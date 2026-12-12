# Squadron Hinton — Mission 13: Agent-to-Agent Interoperability & Agent Skills

**Course:** 14013 Conversational Artificial Intelligence: History, Application, Future — WiSe 26/27
**Mission:** ps13 — Sombrero Galaxy (SEC-13-M104), AURA Subsystem 13
**Due:** 2027-01-18
**Instructor repo:** [Unisvet/couse-c-ai](https://github.com/Unisvet/couse-c-ai) (`mission-13/`)

Signed agent cards and a task state machine for peer agents, a three-tier skill loader and router, and a four-gate scan for third-party skills, all in plain Python.

## Squad roster

| Station | Role | Officer | Deliverable |
|---|---|---|---|
| architect | Systems Architect | Mohid | [`skill_package_loader.py`](skill_package_loader.py), [`skills/sombrero-astrometry/`](skills/sombrero-astrometry/) |
| protocol | Communications & Protocol Officer | Sharjeel | [`a2a_card_and_task_hub.py`](a2a_card_and_task_hub.py) |
| data | Data & Payload Specialist | Shayan | [`progressive_skill_router.py`](progressive_skill_router.py) |
| security | Security & Ethics Sentinel | Ahmed | [`skillscan_interop_sentinel.py`](skillscan_interop_sentinel.py) |
| all | Squadron report | all four | [`mission-13-doc.md`](mission-13-doc.md), [`mission-13-doc.pdf`](mission-13-doc.pdf) |

## Still to do

**Council Activity IV (peer audit)** is not done. It needs an exchange with another squadron. Fill in Section 5 of `mission-13-doc.md` afterwards and regenerate the PDF.

## How to run

Python 3.11+, standard library only.

```bash
cd mission-13
python skill_package_loader.py
python a2a_card_and_task_hub.py
python progressive_skill_router.py
python skillscan_interop_sentinel.py
python integration_demo.py
```

The instructor's verification harnesses are unmodified and print `[PASS]`.

## Key results

| Experiment | Result |
|---|---|
| Skill loader | 4 of 4 path escapes and 6 of 6 malformed packages refused |
| Task state machine | 14 of 64 state pairs allowed, as specified; context injection, task takeover and task-id overwrite refused |
| Token cost, 60 skills, 2 active | 254,880 eager against 7,920 progressive (96.89 % saved) |
| Routing | precision 1.00 on the instructor's queries, 0.20 on our paraphrases |
| SkillScan evasions | 10 of 13 quarantined; `getenv`, a paraphrase and a `urllib` download pass |

## Limitations

- Canonicalisation is RFC 8785 style, and signing uses a shared HMAC secret.
- Routing and the scan gates are lexical.

## Station sign-offs

- [x] **architect** — Systems Architect
- [x] **protocol** — Communications & Protocol Officer
- [x] **data** — Data & Payload Specialist
- [x] **security** — Security & Ethics Sentinel
