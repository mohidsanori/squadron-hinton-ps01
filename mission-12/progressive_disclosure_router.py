"""
Mission 12 - Part 3: Data & Payload Specialist
Two-stage progressive disclosure of tool schemas and its token economics
Course: Conversational AI (WS 2026/27) | Starship Unit: USSE Noosphere, Squadron Hinton
Sector: SEC-12-M33 (Triangulum Galaxy), Subsystem 12

Loading every schema up front costs T_eager = K * tau tokens before the user has asked anything.
Progressive disclosure keeps a small index in context and hydrates only the k schemas that match:
    T_prog = T_index + k * tau,   savings = (T_eager - T_prog) / T_eager
Ranking is keyword overlap over tool name, domain and description, weighted by inverse document
frequency, so words that appear in every tool ("calibration", "NGC 604") do not decide anything.
It is lexical: a query that uses a synonym the tool never mentions will not find it.

`compact_index` and `estimate_tokens` measure what a real index of this registry would cost, to be
compared with the brief's fixed 120-token allowance.

Usage:
    python progressive_disclosure_router.py
"""

import json
import math
import re
from typing import Dict, List


def _tokens(text: str) -> set:
    return set(re.findall(r"[a-z]+|\d+", text.lower().replace("_", " ")))


def estimate_tokens(text: str) -> int:
    """Rough token estimate (4 characters per token)."""
    return math.ceil(len(text) / 4)


class ProgressiveDisclosureRouter:
    """Two-stage deferred schema hydrator."""

    def __init__(self, full_registry: Dict[str, dict], tokens_per_schema: int = 180):
        self.registry = full_registry
        self.tokens_per_schema = tokens_per_schema
        self._fields = {name: (_tokens(s.get("domain", "")), _tokens(name), _tokens(s.get("description", "")))
                        for name, s in full_registry.items()}
        df: Dict[str, int] = {}
        for domain, name, desc in self._fields.values():
            for t in domain | name | desc:
                df[t] = df.get(t, 0) + 1
        self._idf = {t: math.log(len(full_registry) / n) for t, n in df.items()}

    def search_tools(self, query: str, top_k: int = 3) -> List[dict]:
        """Top-k hydrated `{tool_name: schema}` entries, best first; tools sharing no word with the query are never returned."""
        if top_k <= 0:
            return []
        q = _tokens(query)
        scored = []
        for name, (domain, tname, desc) in self._fields.items():
            score = sum(self._idf.get(t, 0.0) * (3 * (t in domain) + 2 * (t in tname) + (t in desc)) for t in q)
            overlap = len(q & (domain | tname | desc))
            if overlap:
                scored.append((-score, -overlap, name))
        return [{name: self.registry[name]} for _, _, name in sorted(scored)[:top_k]]

    def calculate_token_savings(self, hydrated_tools: List[dict], index_overhead_tokens: int = 120) -> dict:
        eager = len(self.registry) * self.tokens_per_schema
        progressive = index_overhead_tokens + len(hydrated_tools) * self.tokens_per_schema
        saved = max(0, eager - progressive)
        return {
            "total_registry_tools": len(self.registry),
            "hydrated_tools": len(hydrated_tools),
            "eager_tokens": eager,
            "progressive_tokens": progressive,
            "tokens_saved": saved,
            "savings_percent": round(saved / max(eager, 1) * 100.0, 2),
            "compression_multiplier": round(eager / max(progressive, 1), 2),
        }

    def compact_index(self) -> str:
        """The stage-1 index a model would actually see: one line per tool."""
        return "\n".join(f"{name}: {s.get('description', '')}" for name, s in self.registry.items())


def build_starship_50_tool_registry() -> Dict[str, dict]:
    domains = ["spectroscopy", "astrogation", "propulsion", "life_support", "subspace_comms"]
    registry: Dict[str, dict] = {}
    for i in range(50):
        dom = domains[i % len(domains)]
        registry[f"{dom}_tool_{i:02d}"] = {
            "domain": dom,
            "description": f"Execute {dom.replace('_', ' ')} calibration #{i} in Triangulum NGC 604.",
            "inputSchema": {"type": "object", "properties": {"target": {"type": "string"}}},
        }
    return registry


# ==============================================================================
# VERIFICATION HARNESS (DO NOT MODIFY)
# ==============================================================================
if __name__ == "__main__":
    registry = build_starship_50_tool_registry()
    router = ProgressiveDisclosureRouter(registry, tokens_per_schema=180)

    hydrated = router.search_tools("spectroscopy calibration NGC 604", top_k=3)
    report = router.calculate_token_savings(hydrated)

    assert len(hydrated) == 3, f"Expected 3 hydrated tools, got {len(hydrated)}"
    assert all("spectroscopy" in next(iter(item.keys())) for item in hydrated), "Top-3 tools should match spectroscopy domain"
    assert report["eager_tokens"] == 9000, "Eager token tax for 50 tools * 180 should be 9000"
    assert report["progressive_tokens"] == 660, "Progressive token tax (120 + 3*180) should be 660"
    assert report["savings_percent"] > 90.0, "Expected >90% token savings"

    print(
        f"[PASS] Data: Progressive Disclosure Confirmed "
        f"(Eager={report['eager_tokens']} tok -> Progressive={report['progressive_tokens']} tok | "
        f"Saved {report['savings_percent']}% / {report['compression_multiplier']}x)."
    )
