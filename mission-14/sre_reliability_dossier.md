# Conversational SRE Reliability Dossier (`sre_reliability_dossier.md`)

**Squadron Hinton · Mission 14 · Part 3 (Data & Payload Specialist: Shayan)**

The capstone is a design built from our coursework components. It has not served production traffic, so the indicators and objectives below are proposals with a stated way to measure them, not measured service levels.

## 1. Conversational Service Level Indicators

| SLI | Name | Formula | How it would be measured |
| :--- | :--- | :--- | :--- |
| `SLI-1` | Grounded citation rate | factual responses whose citations resolve to a retrieved passage that supports them / all factual responses | per response: check each cited id against the retrieval log, plus a weekly human-graded sample |
| `SLI-2` | P95 time to first token | 95th percentile of (first token time − request time) | a timer on the `gen_ai` chat span of each turn |
| `SLI-3` | Tool-schema validity rate | tool calls that pass the JSON-schema check / all tool calls | the validator in front of the tool dispatcher |
| `SLI-4` | Correct abstention rate | unanswerable questions on which the assistant abstains / all unanswerable questions | a fixed evaluation set run before each release |

**Safety invariant (not an SLO):** no `HIGH_IRREVERSIBLE` action executes without a valid commander token. One violation is an incident, whatever the budget says.

## 2. Objectives and 30-day error budget

| SLI | 30-day SLO | Error budget | Allowed bad events per 10,000 turns | Alert |
| :--- | :---: | :---: | :---: | :--- |
| `SLI-1` | 98.5 % | 1.5 % | 150 | more than 25 % of the budget spent in 24 h |
| `SLI-2` | 95 % of turns under 1.5 s | 5 % | 500 | burn rate above 2 for one hour |
| `SLI-3` | 99.5 % | 0.5 % | 50 | freeze prompt and tool changes |
| `SLI-4` | 90 % | 10 % | 1,000 unanswerable turns in 10,000 such turns | block the release |

**Burn rate** = observed bad share / budgeted bad share. At 1.0 the budget lasts exactly 30 days.

### Error-budget policy
- **More than 20 % left:** normal releases; multi-agent path enabled.
- **20 % or less:** freeze prompt, tool and model changes; switch to L1.
- **Exhausted:** switch to L2; the next work item is reliability, not features; the window must be reviewed before leaving L2.

## 3. Graceful degradation ladder (as implemented in `circuit_breaker.py`)

| Level | Mode | Trigger | Kept | Shed |
| :---: | :--- | :--- | :--- | :--- |
| **L0** | Multi-agent swarm | budget above 20 % | all capabilities; tool calls behind the HITL gate | nothing |
| **L1** | Single model, cited sources only | budget 20 % or less | grounded answers | tools, multi-agent delegation |
| **L2** | Static safe reply and human hand-off | budget exhausted | a fixed message, escalation | every model call and tool |

In the code's harness, with 10 allowed failures, the eighth failure moves to L1 and the tenth to L2. The handlers are stubs.

## 4. Blameless postmortem (a real failure from our testing)

- **Incident:** `INC-14-01`, observed 2026-11-17 while testing the Mission 11 blackboard.
- **What happened:** eight threads each made 100 optimistic-concurrency increments to one key. One run finished at **722 of 800**: some workers exhausted their 50 retries, raised `OCC_RETRIES_EXHAUSTED` inside their threads and stopped.
- **Severity and budget:** test environment, no user impact, no budget consumed. In service it would have been a tool-failure event against `SLI-3`'s neighbour, task completion, which we do not yet track.
- **Sequence:**
  1. The integration experiment ran under heavier contention than the module's own test (each writer held its read-modify-write window open).
  2. The total check `== 800` failed. The thread exceptions themselves did not stop the program.
  3. Retry counting showed thousands of conflicts; writers were retrying immediately and colliding again.
  4. Fix: randomised exponential backoff, a higher retry cap, and the experiment now counts every worker that gives up.
  5. Three further runs each kept 800 of 800 with no worker giving up.
- **Systemic root cause:** a fixed retry cap with no backoff, tested only under light contention, and no surfacing of errors raised in worker threads.
- **Action items:**
  1. Backoff in `VersionedBlackboard.update` — done.
  2. Contention test that reports give-ups — done in the Mission 11 experiment.
  3. Surface and alert on worker-thread exceptions — open (owner: Shayan).
  4. Run the contention test automatically on every change — open; the repository has no CI yet (owner: Mohid).
- **What we still do not know:** what contention level a real swarm produces, and so which retry budget is right. The mechanism never lost data silently, but "fails loudly" is only useful if someone is listening.
