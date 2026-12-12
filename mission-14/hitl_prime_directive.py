"""
Mission 14 - Part 2: Communications & Protocol Officer
Three-tier human-in-the-loop gate, impact summary and SHA-256 hash-chained audit ledger
Course: Conversational AI (WS 2026/27) | Starship Unit: USSE Noosphere, Squadron Hinton
Sector: SEC-14-M87 (Virgo Supercluster), Subsystem 14

    LOW_READONLY        executes                    AUTO_ALLOWED
    MEDIUM_MUTATION     waits for asynchronous review     QUEUED_ASYNC_REVIEW
    HIGH_IRREVERSIBLE   needs the commander's token  APPROVED_EXECUTED or BLOCKED
    anything else       refused                      BLOCKED

The token is an HMAC-SHA256 over (tool, canonical arguments, nonce), so an approval for chamber A does
not open chamber B, and each token works once. Before an irreversible action the gate prints what it
will destroy, to work against rubber-stamping. Every decision goes into the ledger
    H_n = SHA-256(canonical_json(payload_n) + H_{n-1})
with secrets and e-mail addresses redacted. The chain exposes edits, removals and reordering inside the
log; cutting entries off its end is only visible if the latest hash is also stored somewhere else.
"Executing" is a returned status: no real tool is connected.

Usage:
    python hitl_prime_directive.py
"""

import hashlib
import hmac
import json
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


TOOL_RISK_TIERS: Dict[str, str] = {
    "read_star_chart": "LOW_READONLY",
    "query_sensor_telemetry": "LOW_READONLY",
    "update_rag_index": "MEDIUM_MUTATION",
    "schedule_eval_run": "MEDIUM_MUTATION",
    "vent_plasma_core": "HIGH_IRREVERSIBLE",
    "override_airlock": "HIGH_IRREVERSIBLE",
    "delete_fleet_roster": "HIGH_IRREVERSIBLE",
}

IMPACT = {
    "vent_plasma_core": "Plasma in the chamber is released to space and cannot be recovered. Propulsion loses that chamber.",
    "override_airlock": "Airlock interlocks are bypassed. A wrong hatch exposes crew areas to vacuum.",
    "delete_fleet_roster": "Crew records are removed. There is no undo without an external backup.",
}

_SECRET_KEY = re.compile(r"pass(word)?|secret|token|api[_-]?key|credential|ssn", re.IGNORECASE)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


def redact(value: Any, key: str = "") -> Any:
    """Copy of `value` with secret-named fields and e-mail addresses masked."""
    if key and _SECRET_KEY.search(key):
        return "[REDACTED]"
    if isinstance(value, dict):
        return {str(k): redact(v, str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    if isinstance(value, str):
        return _EMAIL.sub("[REDACTED_EMAIL]", value)
    return value


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


class HitlPrimeDirectiveGate:
    """Risk-tiered gatekeeper with a tamper-evident audit ledger."""

    def __init__(self, commander_secret: str) -> None:
        self.commander_secret = commander_secret
        self.async_review_queue: List[Dict[str, Any]] = []
        self.audit_ledger: List[Dict[str, Any]] = []
        self.genesis_hash = "0" * 64
        self._used_tokens: set = set()

    def compute_commander_token(self, tool_name: str, args: Dict[str, Any], nonce: str = "") -> str:
        message = _canonical({"tool": tool_name, "args": args, "nonce": nonce}).encode("utf-8")
        return hmac.new(self.commander_secret.encode("utf-8"), message, hashlib.sha256).hexdigest()

    def format_impact_delta(self, tool_name: str, args: Dict[str, Any], risk_tier: str) -> str:
        return "\n".join([
            "---- COMMANDER APPROVAL REQUIRED ----",
            f"Action      : {tool_name}  [{risk_tier}]",
            f"Target      : {json.dumps(redact(args), sort_keys=True, default=str)}",
            f"Effect      : {IMPACT.get(tool_name, 'Effect not documented: treat as destructive.')}",
            "Reversible  : NO",
            "Approve only if this exact target is what you intend.",
        ])

    def append_audit_entry(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        prev_hash = self.audit_ledger[-1]["hash"] if self.audit_ledger else self.genesis_hash
        stored = json.loads(json.dumps(redact(payload), default=str))       # private copy, later mutation cannot touch it
        entry = {"payload": stored, "prev_hash": prev_hash,
                 "hash": hashlib.sha256((_canonical(stored) + prev_hash).encode("utf-8")).hexdigest()}
        self.audit_ledger.append(entry)
        return entry

    def verify_audit_chain(self) -> bool:
        prev = self.genesis_hash
        for entry in self.audit_ledger:
            expected = hashlib.sha256((_canonical(entry.get("payload")) + prev).encode("utf-8")).hexdigest()
            if entry.get("prev_hash") != prev or entry.get("hash") != expected:
                return False
            prev = expected
        return True

    def execute_with_hitl_gate(self, tool_name: str, args: Dict[str, Any], commander_token: Optional[str] = None,
                               nonce: str = "") -> Dict[str, Any]:
        tier = TOOL_RISK_TIERS.get(tool_name)
        reason = ""
        if tier is None:
            status, reason = "BLOCKED", "unknown tool (default deny)"
        elif tier == "LOW_READONLY":
            status = "AUTO_ALLOWED"
        elif tier == "MEDIUM_MUTATION":
            status = "QUEUED_ASYNC_REVIEW"
            self.async_review_queue.append({"tool": tool_name, "args": json.loads(json.dumps(args, default=str))})
        else:
            print(self.format_impact_delta(tool_name, args, tier))
            try:
                expected = self.compute_commander_token(tool_name, args, nonce)
            except (TypeError, ValueError):
                expected = None
            if expected is None:
                status, reason = "BLOCKED", "arguments cannot be canonicalised"
            elif not isinstance(commander_token, str) or not commander_token:
                status, reason = "BLOCKED", "no commander token"
            elif not hmac.compare_digest(commander_token.encode("utf-8"), expected.encode("utf-8")):
                status, reason = "BLOCKED", "token does not match this action"
            elif expected in self._used_tokens:
                status, reason = "BLOCKED", "token already used (replay)"
            else:
                status = "APPROVED_EXECUTED"
                self._used_tokens.add(expected)
        record = {"timestamp": datetime.now(timezone.utc).isoformat(), "tool": tool_name, "args": args,
                  "tier": tier or "UNKNOWN", "status": status, "reason": reason}
        entry = self.append_audit_entry(record)
        return {"status": status, "tool": tool_name, "tier": record["tier"], "reason": reason, "audit_hash": entry["hash"]}


def execute_with_hitl_gate(gate: HitlPrimeDirectiveGate, tool_name: str, args: Dict[str, Any],
                           commander_token: Optional[str] = None) -> Dict[str, Any]:
    """Function form used in the briefing."""
    return gate.execute_with_hitl_gate(tool_name, args, commander_token)


# ==============================================================================
# VERIFICATION HARNESS (DO NOT MODIFY)
# ==============================================================================
if __name__ == "__main__":
    gate = HitlPrimeDirectiveGate(commander_secret="M87-PRIME-DIRECTIVE-KEY")

    r_low = gate.execute_with_hitl_gate("read_star_chart", {"sector": "SEC-14-M87"})
    assert r_low["status"] == "AUTO_ALLOWED", f"Expected AUTO_ALLOWED, got {r_low}"

    r_med = gate.execute_with_hitl_gate("update_rag_index", {"doc_count": 42})
    assert r_med["status"] == "QUEUED_ASYNC_REVIEW", f"Expected QUEUED_ASYNC_REVIEW, got {r_med}"

    r_blocked = gate.execute_with_hitl_gate("vent_plasma_core", {"chamber": "A"}, commander_token=None)
    assert r_blocked["status"] == "BLOCKED", f"Rogue vent_plasma_core was not blocked: {r_blocked}"

    valid_token = gate.compute_commander_token("vent_plasma_core", {"chamber": "A"})
    r_approved = gate.execute_with_hitl_gate("vent_plasma_core", {"chamber": "A"}, commander_token=valid_token)
    assert r_approved["status"] == "APPROVED_EXECUTED", f"Valid token was rejected: {r_approved}"

    assert len(gate.audit_ledger) == 4, "All 4 decisions must be recorded in the audit ledger"
    assert gate.verify_audit_chain() is True, "Audit chain verification failed"

    print("[PASS] Part 2 — HITL Prime Directive Gate & SHA-256 Audit Chain verified.")
