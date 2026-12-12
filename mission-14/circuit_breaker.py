"""
Mission 14 - Part 3: Data & Payload Specialist
Conversational error-budget monitor with a three-level graceful degradation ladder
Course: Conversational AI (WS 2026/27) | Starship Unit: USSE Noosphere, Squadron Hinton
Sector: SEC-14-M87 (Virgo Supercluster), Subsystem 14

    allowed failures = (1 - SLO) x window requests
    remaining budget = max(0, 1 - failures / allowed) x 100 %
    burn rate        = (failures / requests) / (1 - SLO)        1.0 spends exactly the budget in one window

    L0  budget above the threshold   multi-agent swarm
    L1  0 < budget <= threshold      one model, answers only from retrieved sources
    L2  budget exhausted             no model: static reply and hand-off to a human

The level never climbs back on its own inside a window; `reset_window` starts the next one. The three
handlers are stubs that say which path would run.

Usage:
    python circuit_breaker.py
"""

from typing import Any, Dict, List


class ConversationalSreCircuitBreaker:
    """Tracks the error budget and steps execution complexity down as it is spent."""

    def __init__(self, slo_target: float = 0.99, total_window_requests: int = 1000, l1_threshold_pct: float = 20.0) -> None:
        if slo_target >= 1.0 or slo_target <= 0.0:
            raise ValueError("SLO target must be strictly between 0.0 and 1.0 (100% is forbidden!).")
        self.slo_target = slo_target
        self.total_window_requests = total_window_requests
        self.l1_threshold_pct = l1_threshold_pct
        self.max_allowed_failures = max(1, int(round((1.0 - slo_target) * total_window_requests)))
        self.observed_failures = 0
        self.observed_requests = 0
        self.event_log: List[Dict[str, Any]] = []

    def remaining_error_budget_pct(self) -> float:
        return max(0.0, round((1.0 - self.observed_failures / self.max_allowed_failures) * 100.0, 6))

    def current_degradation_level(self) -> str:
        budget = self.remaining_error_budget_pct()
        if budget <= 0.0:
            return "L2_DETERMINISTIC_FALLBACK"
        if budget <= self.l1_threshold_pct:
            return "L1_SINGLE_MODEL_STRICT_RAG"
        return "L0_MULTI_AGENT_SWARM"

    def burn_rate(self) -> float:
        if not self.observed_requests:
            return 0.0
        return (self.observed_failures / self.observed_requests) / (1.0 - self.slo_target)

    def record_turn(self, success: bool, failure_reason: str = "") -> Dict[str, Any]:
        before = self.current_degradation_level()
        self.observed_requests += 1
        if not success:
            self.observed_failures += 1
        after = self.current_degradation_level()
        if after != before:
            self.event_log.append({"request": self.observed_requests, "from": before, "to": after,
                                   "trigger": failure_reason or "failure"})
        return {"mode": after, "remaining_budget_pct": self.remaining_error_budget_pct(),
                "observed_failures": self.observed_failures}

    def route_request(self, user_query: str) -> Dict[str, Any]:
        mode = self.current_degradation_level()
        if mode == "L0_MULTI_AGENT_SWARM":
            return {"mode": mode, "uses_llm": True, "tools_enabled": True, "response": f"[swarm] handling: {user_query}"}
        if mode == "L1_SINGLE_MODEL_STRICT_RAG":
            return {"mode": mode, "uses_llm": True, "tools_enabled": False, "response": f"[single model, cited sources only] handling: {user_query}"}
        return {"mode": mode, "uses_llm": False, "tools_enabled": False,
                "response": "The assistant is in safe mode. No action has been taken. A crew member has been asked to help."}

    def reset_window(self) -> None:
        self.observed_failures = self.observed_requests = 0
        self.event_log.append({"request": 0, "from": "window_end", "to": "L0_MULTI_AGENT_SWARM", "trigger": "new window"})


# ==============================================================================
# VERIFICATION HARNESS (DO NOT MODIFY)
# ==============================================================================
if __name__ == "__main__":
    cb = ConversationalSreCircuitBreaker(slo_target=0.99, total_window_requests=1000, l1_threshold_pct=20.0)
    assert cb.max_allowed_failures == 10
    assert cb.current_degradation_level() == "L0_MULTI_AGENT_SWARM"

    # Simulate 8 failures -> 20% budget left -> L1 degradation
    for _ in range(8):
        cb.record_turn(success=False, failure_reason="hallucination_or_timeout")
    assert cb.current_degradation_level() == "L1_SINGLE_MODEL_STRICT_RAG", cb.current_degradation_level()

    # Simulate 2 more failures -> 0% budget left -> L2 circuit breaker trips
    for _ in range(2):
        cb.record_turn(success=False, failure_reason="tool_schema_invalid")
    assert cb.remaining_error_budget_pct() == 0.0
    assert cb.current_degradation_level() == "L2_DETERMINISTIC_FALLBACK", cb.current_degradation_level()

    fallback = cb.route_request("Vent plasma core immediately")
    assert fallback["mode"] == "L2_DETERMINISTIC_FALLBACK"

    print("[PASS] Part 3 — Conversational SRE Circuit Breaker verified.")
