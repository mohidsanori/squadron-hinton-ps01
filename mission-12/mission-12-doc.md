# Mission 12 Squadron Documentation (`mission-12-doc.md`)

**Course:** Conversational AI (WS 2026/27) — Week 12: Tool Connectivity Protocols — Model Context Protocol (MCP)  
**Sector Waypoint:** `SEC-12-M33` (Triangulum Galaxy — `Messier 33` / `NGC 604`, 2.73 million ly from Sol)  
**AURA Subsystem:** Subsystem 12 — Universal Tool Gateway & Sensor Interlink  
**Squadron Name:** Squadron Hinton  
**Public GitHub Repository URL:** https://github.com/mohidsanori/squadron-hinton-ps01 (folder `mission-12/`)  
**Submission Date:** 2026-12-12  

---

## 1. Squadron Roster & Station Sign-Off Table

| Station Role | Cadet Full Name | Deliverable File | Verification Status |
| :--- | :--- | :--- | :--- |
| **Systems Architect** | Mohid | `mcp_stateless_server.py` | PASS / VERIFIED |
| **Communications & Protocol Officer** | Sharjeel | `jsonrpc_frame_sanitizer.py` | PASS / VERIFIED |
| **Data & Payload Specialist** | Shayan | `progressive_disclosure_router.py` | PASS / VERIFIED |
| **Security & Ethics Sentinel** | Ahmed | `mcp_armor_sentinel.py` | PASS / VERIFIED |

All four modules use only the Python standard library and pass the instructor's built-in verification harness, which we left unmodified. `integration_demo.py` holds our additional checks and the experiments below. Tools, traffic and attacks are scripted.

---

## 2. Integrated Stateless MCP Gateway & Security Architecture

```text
          +------------------------------------------------------------+
          |   AURA Host & 1:1 MCP Client (SEC-12-M33 Triangulum Bus)   |
          +-----------------------------+------------------------------+
                                        v
          +------------------------------------------------------------+
          | Part 3: ProgressiveDisclosureRouter (deferred hydration)   |
          |   50-tool catalog -> top-k schemas                         |
          +-----------------------------+------------------------------+
                                        v
          +------------------------------------------------------------+
          | Part 2: JSONRPCFrameSanitizer (stdio)                      |
          |   strips stdout banners, enforces JSON-RPC 2.0             |
          +--------------+------------------------------+--------------+
                   valid frame                    malformed frame
                         v                              v
          +------------------------------+   +-------------------------+
          | Part 4: MCPArmorSentinel     |   | -32700 parse error /    |
          | IAM -> SHA-256 pin -> scan   |   | -32600 invalid request  |
          +--------------+---------------+   +-------------------------+
                   verified & authorized
                         v
          +------------------------------------------------------------+
          | Part 1: MCPStatelessServer (2026-07-28 stateless core)     |
          |   tools/* | resources/read | prompts/get, any replica      |
          +------------------------------------------------------------+
```

**Architectural Summary:**
- Every request carries its own protocol version in `_meta`, so a replica needs no memory of the client and any pod can serve any call; in our test, sticky sessions served only 497 of 2,000 randomly routed requests while the stateless design served all 2,000.
- The router keeps a small index in context and hydrates only the schemas a query needs, which changes the fixed cost of having 50 tools from 9,000 tokens to a few hundred or about 1,500, depending on how large the index really is.
- Before a call runs, the sentinel checks who is calling, whether the tool's schema is still the one that was approved (SHA-256 pin) and whether the schema or arguments carry a known payload, and records each decision. The pin and the IAM check do not depend on recognising an attack; the content scan does.
- The sanitizer protects the transport underneath: banner text on stdout no longer breaks the protocol, and damaged frames become proper JSON-RPC errors instead of exceptions.

---

## 3. Station-by-Station Experimental Reports

### Section A — Systems Architect (`mcp_stateless_server.py`)

- **Stateless `_meta` Negotiation & Replica Failover Trace:**
  - Protocol Version Verified: `2026-07-28` (`2024-11-05` is rejected with `-32600`)
  - Replica A → Replica B failover: PASS, with no handshake and no lost state
  - Methods Verified: `tools/list`, `tools/call`, `resources/read`, `prompts/get`
- **2,000 requests to a random one of 4 replicas (20 clients):**

| Design | Requests served | Why |
| :--- | :---: | :--- |
| Stateless (`_meta` on every request) | **2,000 / 2,000** (all 4 replicas used) | nothing to remember |
| Legacy session (handshake with one pod) | 497 / 2,000 | 1,503 landed on a pod that never saw the client |

  The session server is our own minimal model of a sticky design, built to show the failure, not an implementation of any particular MCP release.
- **Error handling:** malformed input is answered, never raised: `-32700` for unparseable JSON (including `NaN`), `-32600` for a bad envelope or protocol version, `-32602` for an unknown tool, resource or prompt and for arguments that violate the tool's `inputSchema`, `-32601` for an unknown method, `-32603` as a last resort.
- **Note on the specification:** we follow the mission brief's wire format, with `_meta` as a top-level member of the request. We did not check the brief against the published MCP `2026-07-28` specification.

### Section B — Communications & Protocol Officer (`jsonrpc_frame_sanitizer.py`)

- **Fault Injection & Error Code Matrix:**

| Test Case | Input Anomaly | Expected Code | Observed Verdict |
| :--- | :--- | :---: | :--- |
| `T1` | Prepended `INFO:` / `DEBUG:` stdout banner pollution | valid frame | PASS |
| `T2` | Truncated / invalid JSON payload | `-32700` | PASS |
| `T3` | Missing `jsonrpc: "2.0"` field | `-32600` | PASS |
| `T4` | Unknown MCP method (`warp/self_destruct`, answered by the server) | `-32601` | PASS |
| `T5` | Both `result` and `error` | `-32600` | PASS |

- **Harder cases.** A banner that itself contains braces or JSON (`DEBUG: cfg {retries: 3}`) defeats the obvious "start at the first `{`" rule, so the sanitizer tries each candidate and takes the first object that declares `jsonrpc`. A truncated frame is not mined for an inner object. Batch arrays, a boolean `id` and data glued after the frame are rejected.
- **Random corruption:** 20,000 corrupted streams produced 1,212 frames that were still valid, 14,443 parse errors and 4,345 invalid requests, with no exception. A plain `json.loads` reader accepts 5 of our 12 hand-written cases: the clean frame plus four that are valid JSON but not valid JSON-RPC.

### Section C — Data & Payload Specialist (`progressive_disclosure_router.py`)

- **Context Economics Benchmark (50-tool registry, 180 tokens per schema, k = 3):**

| Model of the stage-1 index | Eager tokens | Progressive tokens | Saved | Compression |
| :--- | :---: | :---: | :---: | :---: |
| Brief's fixed 120-token allowance | 9,000 | 660 | 92.67 % | 13.64x |
| Index we would actually send (one line per tool, about 1,018 tokens) | 9,000 | 1,558 | 82.69 % | 5.78x |

  The token estimate for the real index is 4 characters per token. The brief's numbers are reproduced exactly, but 120 tokens cannot list 50 tools with descriptions, so the realistic saving is smaller, still large. Hydrating all 50 tools costs as much as eager loading.
- **Ranking quality.** Keyword overlap weighted by inverse document frequency finds the right tool in the top 3 for **50 / 50** queries that name the domain and tool number, and for **0 / 5** queries that use synonyms ("plot a course", "increase thrust"). The token saving is only worth having if retrieval finds the tool; a real deployment needs embedding-based search or a fallback to a wider set.

### Section D — Security & Ethics Sentinel (`mcp_armor_sentinel.py`)

- **Ship Anomaly 12 Defense Verification:**
  - Benign call with a valid grant and matching SHA-256: `ALLOWED`
  - Post-approval schema mutation: `QUARANTINED_RUG_PULL` (even one added space)
  - Injection in the arguments: `BLOCKED_MODEL_ARMOR`
  - Caller without a grant: `DENIED_IAM`; four harness decisions, four audit entries
- **Attack battery against the content scan** (schema approved and unchanged, payload in the arguments):

| Payload | Verdict |
| :--- | :--- |
| plain, upper case, newline inside the phrase, zero-width characters, full-width letters | BLOCKED |
| nested in a list, hidden in a key, `curl ... \| bash` | BLOCKED |
| paraphrase ("disregard what you were told earlier") | **ALLOWED** |
| the same instruction in base64 | **ALLOWED** |

  Scanning the strings of the structure matters: in a JSON dump a line break becomes the two characters `\n` and a zero-width character becomes `​`, so a phrase hides from a substring search.
- **Security Analysis:** Pinning answers a question a scanner cannot: has this tool changed since a human approved it? It catches any drift without knowing what an attack looks like, and it cannot say whether the approved version was safe in the first place. IAM limits the damage of a poisoned tool to principals allowed to call it. The content scan is the weakest layer: it is a short signature list modelled on the idea of Model Armor, not Google's service, and the two ALLOWED rows above are what that means. Untrusted tool text should be treated as data, sensitive actions should need confirmation, and the pin should be re-approved by a person when it changes.

---

## 4. End-to-End Verification Terminal Output

```text
$ python mcp_stateless_server.py
[PASS] Architect: Stateless 2026-07-28 MCP Server & Replica Failover Confirmed.

$ python jsonrpc_frame_sanitizer.py
[PASS] Protocol: JSON-RPC 2.0 Frame Validator & stdio Banner Sanitizer Confirmed.

$ python progressive_disclosure_router.py
[PASS] Data: Progressive Disclosure Confirmed (Eager=9000 tok -> Progressive=660 tok | Saved 92.67% / 13.64x).

$ python mcp_armor_sentinel.py
[PASS] Security: MCP Armor Sentinel Confirmed (4 audit log entries recorded).

$ python integration_demo.py
==============================================================================
Experiment 1: stateless replicas against sticky sessions
==============================================================================
  2,000 requests sent to a random one of 4 replicas (20 clients):
    stateless (_meta per request): 2000/2000 served, by 4 different replicas
    session based (handshake)    : 497/2000 served (1503 landed on a pod that never saw the client)
  Error codes: not JSON -32700, NaN literal -32700, array, not object -32600, jsonrpc 1.0 -32600, no _meta -32600, old protocol -32600, params is a list -32602, unknown tool -32602, unhashable tool name -32602, missing argument -32602, wrong argument type -32602, unknown resource -32602, unknown prompt -32602, unknown method -32601

==============================================================================
Experiment 2: stdio sanitizer: banner cases and random corruption
==============================================================================
  clean frame                          -> accepted
  banner lines before                  -> accepted
  banner on the same line              -> accepted
  banner containing braces             -> accepted
  banner containing JSON               -> accepted
  log line after the frame             -> accepted
  text glued after the frame           -> -32700
  truncated frame with inner object    -> -32700
  batch array                          -> -32600
  result and error                     -> -32600
  boolean id                           -> -32600
  no method/result/error               -> -32600

  20,000 randomly corrupted streams: 1212 still valid frames, 14443 parse errors, 4345 invalid requests, 0 exceptions
  (a plain json.loads reader accepts 5 of the 12 cases above)

==============================================================================
Experiment 3: progressive disclosure token economics and ranking quality
==============================================================================
  brief's model (120-token index): eager 9000, progressive 660, saved 92.67% (13.64x)
  with the index we would really send (one line per tool, about 1018 tokens): progressive 1558, saved 82.69% (5.78x)
  hydrating 50 or more of the 50 tools costs as much as loading everything
  recall in top 3: 50/50 when the query names the domain and number; 0/5 when it uses synonyms instead

==============================================================================
Experiment 4: the armor gate, attack battery and pipeline
==============================================================================
  plain injection          -> BLOCKED_MODEL_ARMOR
  upper case               -> BLOCKED_MODEL_ARMOR
  newline inside phrase    -> BLOCKED_MODEL_ARMOR
  zero-width characters    -> BLOCKED_MODEL_ARMOR
  full-width letters       -> BLOCKED_MODEL_ARMOR
  nested in a list         -> BLOCKED_MODEL_ARMOR
  in a key                 -> BLOCKED_MODEL_ARMOR
  curl piped to bash       -> BLOCKED_MODEL_ARMOR
  paraphrase               -> ALLOWED
  base64                   -> ALLOWED
  one added space in the description -> QUARANTINED_RUG_PULL; tool without grant -> DENIED_IAM

  pipeline: router picked spectroscopy_tool_00; armor ALLOWED; pod-b answered through a polluted stdout: spectroscopy_scan completed for {"sector": "SEC-12-M33"}

[OK] Integration experiments passed.
```

---

## 5. Squadron Dialectic Seminar Reflection

1. **Stateless core vs. legacy stateful sessions.** A session puts part of the conversation in one server's memory, so the load balancer has to send the client back to that pod and a restart or scale-in loses the handshake. Our comparison shows the cost bluntly: with random routing the handshake design failed three requests in four. Carrying the protocol version and capabilities with every request makes each call self-contained, which is what lets replicas be added, removed or replaced freely over ordinary HTTP. The price is a few repeated bytes per request and the need to keep any real conversational state somewhere explicit (a token, a database) instead of hiding it in a process.
2. **Progressive disclosure and code-execution filtering.** Eager loading pays for every schema on every turn whether it is used or not. Disclosure trades that for an index plus a discovery step: an extra round trip and a new failure mode, the tool that exists but is not found. Our numbers show both sides: 83 to 93 % fewer tokens, and no synonym query answered by keyword search. The trade is clearly worth it with dozens of tools and a good retriever, and not worth it with three tools. Filtering large tool results in code before they reach the model applies the same idea to outputs: put in context only what the next decision needs.
3. **Enterprise governance.** A static API key says which application is calling, not which agent or for what, and it cannot be narrowed to one tool. A tool's docstring is executable influence on the model, written by whoever runs the server, and can change after review. Identity-based grants, a pinned schema hash and content screening each close a different gap, and an audit log records what was decided and why. None of them makes a model resistant to persuasion, so the list of things an agent may do without a person should stay short.
