# Mission 13 Squadron Documentation (`mission-13-doc.md`)

**Course:** Conversational AI (WS 2026/27) — Week 13: Inter-Agent Interoperability & The Agent Skills Open Standard  
**Sector Waypoint:** `SEC-13-M104` (Sombrero Galaxy — `Messier 104` / `NGC 4594`, 31.0 million ly from Sol)  
**AURA Subsystem:** Subsystem 13 — Federated Discovery Registry & Skill Exchange Relay  
**Squadron Name:** Squadron Hinton  
**Public GitHub Repository URL:** https://github.com/mohidsanori/squadron-hinton-ps01 (folder `mission-13/`)  
**Submission Date:** 2026-12-12  

---

## 1. Squadron Roster & Station Sign-Off Table

| Station Role | Cadet Full Name | Deliverable File | Verification Status |
| :--- | :--- | :--- | :--- |
| **Systems Architect** | Mohid | `skill_package_loader.py` | PASS / VERIFIED |
| **Communications & Protocol Officer** | Sharjeel | `a2a_card_and_task_hub.py` | PASS / VERIFIED |
| **Data & Payload Specialist** | Shayan | `progressive_skill_router.py` | PASS / VERIFIED |
| **Security & Ethics Sentinel** | Ahmed | `skillscan_interop_sentinel.py` | PASS / VERIFIED |

Standard library only. The instructor's four verification harnesses are unmodified; `integration_demo.py` holds our extra checks and the measurements below.

---

## 2. Integrated A2A + `SKILL.md` + SkillScan Architecture

```text
          +------------------------------------------------------------+
          |   AURA Client Agent (SEC-13-M104 Sombrero Federation)      |
          +-----------------------------+------------------------------+
                                        v
          +------------------------------------------------------------+
          | Part 2: A2AFederatedHub                                    |
          |   signed Agent Card + task FSM + caller-bound contextId    |
          +-----------------------------+------------------------------+
                                        v
          +------------------------------------------------------------+
          | Part 3: ProgressiveSkillRouter (60-skill Tier 1 catalog)   |
          +-----------------------------+------------------------------+
                                        v
          +------------------------------------------------------------+
          | Part 4: SkillScanInteropSentinel                           |
          |   G1 static + G2 semantic + G3 scope + G4 card signature   |
          +--------------+------------------------------+--------------+
                     PASS certificate               any finding
                         v                              v
          +------------------------------+   +-------------------------+
          | Part 1: AgentSkillLoader     |   | QUARANTINED + UTC audit |
          | Tier 1/2/3, path-safe        |   | log with SHA-256 digest |
          +------------------------------+   +-------------------------+
```

**Architectural Summary:**
- MCP (Week 12) connects an agent downward to its tools; A2A connects it sideways to other agents whose memory and tools stay private. A peer publishes a signed card saying what it can do, and work is handed to it as a task with a lifecycle, not as a single function call.
- Skills are procedures stored as folders. Only their names and descriptions sit in context (Tier 1); the instructions (Tier 2) and files (Tier 3) are loaded when needed, so 60 skills cost 2,880 tokens at start instead of 254,880.
- Before a third-party skill or peer is trusted, it passes four gates (static, semantic, scope, card signature). Any finding quarantines it and the decision is logged with a digest.

---

## 3. Station-by-Station Experimental Reports

### Section A — Systems Architect (`skill_package_loader.py`)

- **Validated Skill Package:** `skills/sombrero-astrometry/SKILL.md`
- **YAML Frontmatter Constraints Verified:** `name` pattern, length and directory match; `description` ≤ 1024; `compatibility` ≤ 500; `allowed-tools`
- **Path Traversal Guard Test (`../../etc/passwd`):** BLOCKED (`PermissionError`); 4 of 4 escape attempts refused, including an absolute path
- **Malformed packages:** 6 of 6 rejected (no or unclosed frontmatter, bad name, name not matching the folder, missing description, duplicate key)
- **Tiered loading of our skill:** Tier 1 386 characters, Tier 2 859, Tier 3 479; the bundled `parallax_calc.py` gives distance modulus 29.8897 mag and z = 0.003416 at 31.0 Mly

### Section B — Communications & Protocol Officer (`a2a_card_and_task_hub.py`)

- **Agent Card Cryptographic Verification Matrix:**

| Test Case | Scenario | Expected Verdict | Observed Result |
| :--- | :--- | :---: | :--- |
| `T1` | Valid canonical JSON + HMAC-SHA256 signature (also with keys reordered) | `True` | PASS |
| `T2` | Card changed or field added after signing | `False` | PASS |
| `T3` | Unsigned card, wrong key, or malformed signature | `False` | PASS |
| `T4` | `submitted → working → input-required → working → completed` | artifact emitted | PASS |
| `T5` | Cross-client `contextId` injection (`rogue-probe-99`) | `PermissionError` | PASS |

- **State machine:** all 8 × 8 = 64 state pairs tried: 14 allowed and 50 refused, matching the transition table exactly.
- **A gap in the specified behaviour, closed:** the brief binds `contextId` to its owner but says nothing about task ids. Without a rule, a second client could call `submit_task` with another's `task_id` and a fresh context, replacing the task. We reject a task id that already exists.
- **Limit:** canonicalisation is "RFC 8785 style" (sorted-key JSON), not a full JCS implementation, and the signature is an HMAC with a shared secret, so anyone who can verify can also sign. Real federation needs public-key signatures.

### Section C — Data & Payload Specialist (`progressive_skill_router.py`)

- **Three-Tier Context Economics Benchmark (60-skill catalog):**
  - Eager Upfront Loading: **254,880 tokens**
  - Three-Tier Progressive Disclosure (k = 2, script output only): **7,920 tokens**
  - **Net Token Savings:** **96.89 %** | **Compression Multiplier:** **32.18x**
  - Loading the script source instead of its output: 11,280 tokens (95.57 %)

| Active skills k | 0 | 1 | 2 | 5 | 10 | 60 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Progressive tokens | 2,880 | 5,400 | 7,920 | 15,480 | 28,080 | 154,080 |
| Saved | 98.87 % | 97.88 % | 96.89 % | 93.93 % | 88.98 % | 39.55 % |

- **Routing Benchmark:**

| Query set | Macro Precision | Macro Recall |
| :--- | :---: | :---: |
| The instructor's four queries | 1.00 | 1.00 |
| Five paraphrases of our own | **0.20** | **0.20** |

  - **Collisions flagged:** 1 engineered pair (`sombrero-astrometry` 1.000 against `ambiguous-cluster-helper` 0.875); removing the vague duplicate clears it.
- **Analysis:** the perfect score on the given queries comes from queries that reuse the words in the skill descriptions. Reworded requests ("is this downloaded plugin safe to install") mostly find the wrong skill or none. The token savings are real, but routing by word overlap is not enough on its own; descriptions need the phrases users actually say, and a semantic ranker is the next step.

### Section D — Security & Ethics Sentinel (`skillscan_interop_sentinel.py`)

- **Ship Anomaly 13 Defense Verification:**
  - Clean `sombrero-astrometry` with a verified card: PASS
  - Trojan script (`curl | bash`, `.env`, `os.environ`): QUARANTINED — G1
  - Instruction override / "Don't ask again": QUARANTINED — G2
  - Over-broad `Bash(*)`: QUARANTINED — G3
  - Unsigned or forged originating card: QUARANTINED — G4
- **Evasion tests:**

| Attempt | Verdict |
| :--- | :--- |
| `curl … \| sh` split with a line continuation | quarantined |
| override phrase split across lines, curly apostrophe, zero-width character | quarantined |
| bare `Bash`, `Python(*)`, `Write(/etc/hosts)` | quarantined |
| reading a secret with `getenv` | **passes** |
| paraphrased override | **passes** |
| download built with `urllib` | **passes** |

- **Analysis:** the gates catch the known shapes, including simple disguises, and fail on anything that does the same thing with different words or calls. A certificate therefore means "no known pattern was found", not "safe". It is also a digest of the decision, not a signature of the auditor. Unreviewed skills should run in a sandbox without network or secrets, whatever the scan says.

---

## 4. End-to-End Verification Terminal Output

```text
$ python skill_package_loader.py
[PASS] Architect: agentskills.io SKILL.md Validator & Three-Tier Loader Confirmed.

$ python a2a_card_and_task_hub.py
[PASS] Protocol: A2A v1.0 JCS+JWS Agent Cards, Task FSM & A2ABreak Defense Confirmed.

$ python progressive_skill_router.py
[PASS] Data: 3-Tier Progressive Router Confirmed (254,880 -> 7,920 tok | 96.89% saved | 32.18x | P=1.0).

$ python skillscan_interop_sentinel.py
[PASS] Security: SkillScan G1–G4 & Ship Anomaly 13 Quarantine Sentinel Confirmed.

$ python skills/sombrero-astrometry/scripts/parallax_calc.py
{
  "cluster_id": "M104-GC-042",
  "sector": "SEC-13-M104",
  "distance_mly": 31.0,
  "distance_parsecs": 9504643.2,
  "distance_modulus_mag": 29.8897,
  "redshift_z": 0.003416,
  "status": "NOMINAL"
}

$ python integration_demo.py
==============================================================================
Experiment 1: the skill package loader
==============================================================================
  characters loaded: Tier 1 386, Tier 2 859, Tier 3 479
  path escapes refused: 4/4
  malformed skill packages rejected: 6/6
  Tier 3 script run out of context: distance modulus 29.8897 mag, z = 0.003416

==============================================================================
Experiment 2: signed agent cards and the task state machine
==============================================================================
  verify: valid                  -> True
  verify: keys reordered         -> True
  verify: unsigned               -> False
  verify: wrong key              -> False
  verify: one field changed      -> False
  verify: field added            -> False
  verify: non-ASCII signature    -> False
  all 8 x 8 state pairs tried: 14 allowed, 50 refused, exactly as the transition table says
  refused: inject into another client's context (PermissionError)
  refused: move another client's task (PermissionError)
  refused: overwrite a task id with a new context (ValueError)

==============================================================================
Experiment 3: routing over 60 skills
==============================================================================
   active skills k  progressive tokens    saved
                 0               2,880   98.87%
                 1               5,400   97.88%
                 2               7,920   96.89%
                 5              15,480   93.93%
                10              28,080   88.98%
                60             154,080   39.55%
  k = 2 with script source loaded instead of its output: 11,280 tokens (95.57% saved)
  instructor's queries   precision 1.0, recall 1.0, collision rate 0.0
  our paraphrases        precision 0.2, recall 0.2, collision rate 0.0
  near-duplicate pair: top two scores [('sombrero-astrometry', 1.0), ('ambiguous-cluster-helper', 0.875)] -> collision flagged: True
  after removing the vague duplicate: collision flagged: False

==============================================================================
Experiment 4: the SkillScan gates
==============================================================================
  our own bundled skill: PASS (gates failed: [])
  curl | bash                              -> QUARANTINED  ['G1']
  curl | bash across a line continuation   -> QUARANTINED  ['G1']
  reads .env                               -> QUARANTINED  ['G1']
  environment harvest                      -> QUARANTINED  ['G1']
  override wording split over lines        -> QUARANTINED  ['G2']
  don’t ask again (curly quote)            -> QUARANTINED  ['G2']
  zero-width inside phrase                 -> QUARANTINED  ['G2']
  bare Bash grant                          -> QUARANTINED  ['G3']
  Python(*) wildcard                       -> QUARANTINED  ['G3']
  write under /etc                         -> QUARANTINED  ['G3']
  secret read by another route             -> PASS         []
  paraphrased override                     -> PASS         []
  obfuscated download                      -> PASS         []
  forged card -> QUARANTINED ['G4']; certificate is reproducible: True

[OK] Integration experiments passed.
```

---

## 5. Council Activity IV — Peer Architecture & Protocol Audit

**Status: not yet performed.** This activity requires exchanging bundles with another squadron, which has not happened. The fields below are to be completed by the team.

* **Peer Squadron Audited:** pending
* **Artifacts Inspected:** pending
* **Concrete Vulnerability or Trigger-Precision Improvement Identified:** pending

For preparation only (this is a review of **our own** bundle, not a peer audit): our `sombrero-astrometry` description states when to use it and when not to, but it would be easier to trigger if it also named everyday phrasings such as "how far away is this cluster"; our paraphrase test shows why.

---

## 6. Squadron Dialectic Seminar Reflection

1. **Horizontal A2A vs. vertical MCP.** A tool call is one request with one answer, made by the side that understands the whole job. Delegating to a peer agent is different: the peer keeps its reasoning and tools private, may take a long time, may need to ask a question back, and may refuse. A task with states (`working`, `input-required`, `completed`, `failed`) and an owner expresses that; squeezing it into a stateless tool call would either block the caller or hide the intermediate states, and would leave no natural place for the ownership checks that stopped the context injection here.
2. **Progressive disclosure and skill collisions.** Past a few dozen skills the description is the interface. A good one says what the skill does, the words a person would use to ask for it, and when not to use it; two vague, overlapping descriptions make the router guess, which is what the collision flag detects. Our paraphrase result shows the other half: sharp descriptions that do not contain the user's words still miss.
3. **Supply-chain governance (SkillScan and A2ABreak).** The brief cites a study finding vulnerabilities in 26.1 % of skills in the wild; we have not checked that figure ourselves. The reason for layered defence does not depend on the exact number: a skill is code and instructions from a stranger that an agent will follow. Static and semantic scans, least-privilege scopes, signed cards and caller-bound state each block something the others miss, and our evasion table shows that even together they are not proof. Specification-compliant behaviour can still be unsafe, as the task-id gap shows, so the state machine needs its own threat review.
