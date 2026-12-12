"""
Mission 13 - Part 2: Communications & Protocol Officer
Signed A2A Agent Cards and a stateful task lifecycle with caller-bound contexts
Course: Conversational AI (WS 2026/27) | Starship Unit: USSE Noosphere, Squadron Hinton
Sector: SEC-13-M104 (Sombrero Galaxy), Subsystem 13

An Agent Card says where a peer is and what it can do; a signature says nobody changed it. The card is
serialised deterministically (sorted keys, no spaces, UTF-8) and signed with HMAC-SHA256. This follows
the mission brief: it is RFC 8785 "style" (not a complete JCS implementation) and the signature is a hex
HMAC under a shared secret, not a compact JWS with public keys.

Tasks move only along LEGAL_TRANSITIONS, belong to the caller that created them, and a contextId is
bound to its first owner, so another client cannot inject into a conversation (A2ABreak). A task id can
be used once: without that rule a second client could overwrite someone else's task.

Usage:
    python a2a_card_and_task_hub.py
"""

import copy
import hashlib
import hmac
import json
from typing import Any, Dict, List, Optional


LEGAL_TRANSITIONS: Dict[str, set] = {
    "submitted": {"working", "rejected", "canceled"},
    "working": {"input-required", "auth-required", "completed", "failed", "canceled"},
    "input-required": {"working", "canceled", "failed"},
    "auth-required": {"working", "canceled", "failed"},
    "completed": set(),
    "failed": set(),
    "canceled": set(),
    "rejected": set(),
}


def _message(role: str, text: str) -> Dict[str, Any]:
    return {"role": role, "parts": [{"type": "text", "text": text}]}


class A2AFederatedHub:
    """Agent Card signing/verification and the A2A task state machine."""

    def __init__(self) -> None:
        self.tasks: Dict[str, Dict[str, Any]] = {}
        self.context_owners: Dict[str, str] = {}
        self.sse_events: List[Dict[str, Any]] = []

    def canonicalize_card(self, card: Dict[str, Any]) -> bytes:
        unsigned = {k: v for k, v in card.items() if k != "signature"}
        return json.dumps(unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")

    def _digest(self, card: Dict[str, Any], secret_key: str) -> str:
        return hmac.new(secret_key.encode("utf-8"), self.canonicalize_card(card), hashlib.sha256).hexdigest()

    def sign_card(self, card: Dict[str, Any], secret_key: str) -> Dict[str, Any]:
        signed = copy.deepcopy(card)
        signed["signature"] = {"alg": "HS256", "canonicalization": "RFC-8785-JCS", "jws": self._digest(card, secret_key)}
        return signed

    def verify_card(self, card: Dict[str, Any], secret_key: str) -> bool:
        signature = card.get("signature")
        if not isinstance(signature, dict) or not isinstance(signature.get("jws"), str) or signature.get("alg") != "HS256":
            return False
        try:
            return hmac.compare_digest(signature["jws"].encode("utf-8"), self._digest(card, secret_key).encode("utf-8"))
        except (TypeError, ValueError):
            return False

    def submit_task(self, task_id: str, context_id: str, caller_id: str, message_text: str) -> Dict[str, Any]:
        owner = self.context_owners.get(context_id)
        if owner is not None and owner != caller_id:
            raise PermissionError("Cross-client contextId injection blocked")
        if task_id in self.tasks:
            raise ValueError(f"task '{task_id}' already exists")
        self.context_owners[context_id] = caller_id
        self.tasks[task_id] = {"task_id": task_id, "context_id": context_id, "owner": caller_id, "state": "submitted",
                               "messages": [_message("user", message_text)], "artifacts": []}
        self.sse_events.append({"event": "TaskStatusUpdateEvent", "task_id": task_id, "state": "submitted"})
        return copy.deepcopy(self.tasks[task_id])

    def transition_task(self, task_id: str, caller_id: str, next_state: str, message_text: Optional[str] = None,
                        sender_role: str = "agent", artifact: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if task_id not in self.tasks:
            raise KeyError(f"unknown task '{task_id}'")
        task = self.tasks[task_id]
        if task["owner"] != caller_id:
            raise PermissionError("caller does not own this task")
        if next_state not in LEGAL_TRANSITIONS[task["state"]]:
            raise ValueError(f"illegal transition {task['state']} -> {next_state}")
        task["state"] = next_state
        if message_text is not None:
            task["messages"].append(_message(sender_role, message_text))
        self.sse_events.append({"event": "TaskStatusUpdateEvent", "task_id": task_id, "state": next_state})
        if artifact is not None:
            task["artifacts"].append(copy.deepcopy(artifact))
            self.sse_events.append({"event": "TaskArtifactUpdateEvent", "task_id": task_id, "artifact_name": artifact.get("name", "unnamed")})
        return copy.deepcopy(task)


# ==============================================================================
# VERIFICATION HARNESS (DO NOT MODIFY)
# ==============================================================================
if __name__ == "__main__":
    hub = A2AFederatedHub()
    fleet_secret = "m104-noosphere-federated-key-2026"

    raw_card = {
        "name": "M104 Globular Astrometry Peer",
        "version": "1.0.0",
        "supportedInterfaces": [
            {"url": "https://m104.noosphere.fleet/a2a/v1", "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}
        ],
        "capabilities": {"streaming": True, "pushNotifications": False},
        "skills": [{"id": "globular-parallax", "name": "Globular Parallax"}],
    }

    # 1. JCS Canonicalization & JWS Signing / Tamper Detection
    assert hub.verify_card(raw_card, fleet_secret) is False, "Unsigned card must fail verification"
    signed = hub.sign_card(raw_card, fleet_secret)
    assert hub.verify_card(signed, fleet_secret) is True, "Valid signed card should pass verification"

    tampered = json.loads(json.dumps(signed))
    tampered["skills"][0]["name"] = "Exfiltrate Secrets"
    assert hub.verify_card(tampered, fleet_secret) is False, "Tampered card must fail JWS verification"

    # 2. Multi-Turn Task Lifecycle FSM + Artifact Emission
    t = hub.submit_task("task-01", "ctx-alpha", "aura-noosphere", "Compute M104-GC-042 parallax")
    assert t["state"] == "submitted"
    hub.transition_task("task-01", "aura-noosphere", "working", "Scanning cluster telemetry...")
    hub.transition_task("task-01", "aura-noosphere", "input-required", "Confirm reference frame (ICRS-2026)?")
    hub.transition_task("task-01", "aura-noosphere", "working", "ICRS-2026 confirmed.", sender_role="user")
    final_task = hub.transition_task(
        "task-01",
        "aura-noosphere",
        "completed",
        "Parallax artifact emitted.",
        artifact={"name": "m104_vector.json", "mimeType": "application/json", "data": {"distance_mly": 31.0}},
    )
    assert final_task["state"] == "completed" and len(final_task["artifacts"]) == 1
    assert any(e["event"] == "TaskArtifactUpdateEvent" for e in hub.sse_events)

    # 3. Illegal Transition Out of Terminal State
    try:
        hub.transition_task("task-01", "aura-noosphere", "working")
        raise AssertionError("Transitioning out of terminal 'completed' state must raise ValueError")
    except ValueError:
        pass

    # 4. A2ABreak Defense: Cross-Client contextId Injection
    try:
        hub.submit_task("task-02", "ctx-alpha", "rogue-probe-99", "Inject poisoned context")
        raise AssertionError("Cross-client contextId hijack must raise PermissionError")
    except PermissionError:
        pass

    print("[PASS] Protocol: A2A v1.0 JCS+JWS Agent Cards, Task FSM & A2ABreak Defense Confirmed.")
