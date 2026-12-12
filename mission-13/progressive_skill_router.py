"""
Mission 13 - Part 3: Data & Payload Specialist
Three-tier progressive skill router, skill-collision detection and token accounting
Course: Conversational AI (WS 2026/27) | Starship Unit: USSE Noosphere, Squadron Hinton
Sector: SEC-13-M104 (Sombrero Galaxy), Subsystem 13

Routing uses only Tier 1 metadata. The score is the brief's rule: query words found in the name,
description or tags, minus half the words found in the negative triggers, divided by the number of
query words. A collision is flagged when another skill is nearly as good as one that was chosen, which
is how two vaguely described skills show themselves. The scoring is lexical: it cannot match a synonym.

    T_eager = N (m + b + r),     T_3tier(k) = N m + k b + k r_stdout

Usage:
    python progressive_skill_router.py
"""
import re
from typing import Any, Dict, List, Set


def _tokenize(text: str) -> Set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def build_starship_skill_catalog() -> List[Dict[str, Any]]:
    """Construct a 60-skill Tier 1 catalog mirroring the USSE Noosphere library."""
    specialists = [
        {
            "name": "sombrero-astrometry",
            "description": "Compute Messier 104 globular cluster parallax distance modulus and heliocentric radial velocity.",
            "tags": ["m104", "sombrero", "parallax", "astrometry", "globular", "velocity"],
            "negative_triggers": ["mcp", "sql", "firewall", "jws"],
        },
        {
            "name": "a2a-card-signer",
            "description": "Canonicalize agent-card.json with RFC 8785 JCS and verify RFC 7515 JWS cryptographic signatures.",
            "tags": ["a2a", "agent-card", "jcs", "jws", "signature", "discovery"],
            "negative_triggers": ["parallax", "spectroscopy", "dockerfile"],
        },
        {
            "name": "skillscan-supply-audit",
            "description": "Audit third-party SKILL.md bundles and scripts for .env exfiltration, curl pipes, and prompt injections.",
            "tags": ["skillscan", "audit", "exfiltration", "quarantine", "injection", "security"],
            "negative_triggers": ["parallax", "commit", "plotting"],
        },
        {
            "name": "mcp-streamable-bridge",
            "description": "Configure stateless 2026-07-28 MCP Streamable HTTP tool servers, IAM scopes, and Model Armor.",
            "tags": ["mcp", "streamable", "jsonrpc", "iam", "bigquery", "tools"],
            "negative_triggers": ["a2a", "parallax", "skillscan"],
        },
        {
            "name": "ambiguous-cluster-helper",
            "description": "Compute M104 globular cluster parallax and velocity lookup helper.",
            "tags": ["m104", "globular", "cluster", "parallax", "velocity"],
            "negative_triggers": [],
        },
    ]

    # Populate 55 additional distinct shipboard skills to reach N = 60 total skills
    domains = [
        "propulsion", "cryogenics", "hydroponics", "optics", "gravimetrics",
        "neutrino", "shields", "navigation", "telemetry", "medbay", "comms",
    ]
    filler: List[Dict[str, Any]] = []
    idx = 1
    for dom in domains:
        for sub in range(1, 6):
            filler.append(
                {
                    "name": f"{dom}-protocol-{sub:02d}",
                    "description": f"Specialized {dom} subsystem maintenance checklist module {sub:02d} for deck {idx}.",
                    "tags": [dom, f"{dom}{sub}", f"deck{idx}"],
                    "negative_triggers": ["m104", "a2a", "skillscan", "mcp"],
                }
            )
            idx += 1

    return specialists + filler


class ProgressiveSkillRouter:
    """Three-Tier Progressive Disclosure router with collision detection & token accounting."""

    def __init__(
        self,
        catalog: List[Dict[str, Any]],
        meta_tokens: int = 48,
        body_tokens: int = 2400,
        resource_tokens: int = 1800,
    ) -> None:
        self.catalog = catalog
        self.meta_tokens = meta_tokens
        self.body_tokens = body_tokens
        self.resource_tokens = resource_tokens

    def route_query(self, query: str, top_k: int = 2, min_score: float = 0.2, collision_margin: float = 0.15) -> Dict[str, Any]:
        """Rank all skills on Tier 1 metadata, pick the top_k above min_score and flag near-ties."""
        q = _tokenize(query)
        scored = []
        for skill in self.catalog:
            positive = _tokenize(skill["name"] + " " + skill["description"]) | {t.lower() for t in skill.get("tags", [])}
            negative = {t.lower() for t in skill.get("negative_triggers", [])}
            score = max(0.0, (len(q & positive) - 0.5 * len(q & negative)) / max(len(q), 1))
            scored.append({"name": skill["name"], "score": round(score, 4)})
        scored.sort(key=lambda item: (-item["score"], item["name"]))
        eligible = [item for item in scored if item["score"] >= min_score]
        selected, rest = eligible[:max(top_k, 0)], eligible[max(top_k, 0):]
        collision = bool(selected and rest and selected[-1]["score"] - rest[0]["score"] <= collision_margin)
        if len(selected) >= 2 and abs(selected[0]["score"] - selected[1]["score"]) <= collision_margin:
            collision = True
        return {"selected": selected, "collision_detected": collision, "top_scores": scored[:5]}

    def calculate_three_tier_savings(self, activated_count: int, script_out_of_context: bool = True,
                                     stdout_tokens: int = 120) -> Dict[str, Any]:
        """Eager loading of everything against the three tiers, for `activated_count` active skills."""
        n = len(self.catalog)
        eager = n * (self.meta_tokens + self.body_tokens + self.resource_tokens)
        tier1 = n * self.meta_tokens
        tier2 = activated_count * self.body_tokens
        tier3 = activated_count * (stdout_tokens if script_out_of_context else self.resource_tokens)
        progressive = tier1 + tier2 + tier3
        return {"eager_tokens": eager, "tier1_tokens": tier1, "tier2_tokens": tier2, "tier3_tokens": tier3,
                "progressive_tokens": progressive, "tokens_saved": eager - progressive,
                "savings_percent": round((eager - progressive) / eager * 100.0, 2),
                "compression_multiplier": round(eager / max(progressive, 1), 2)}

    def evaluate_benchmark(self, eval_cases: List[Dict[str, Any]]) -> Dict[str, float]:
        """Macro precision, macro recall and the share of queries with a collision."""
        if not eval_cases:
            return {"precision": 0.0, "recall": 0.0, "collision_rate": 0.0}
        precision = recall = collisions = 0.0
        for case in eval_cases:
            result = self.route_query(case["query"], top_k=case.get("top_k", 1))
            predicted = {item["name"] for item in result["selected"]}
            expected = set(case["expected"])
            precision += len(predicted & expected) / len(predicted) if predicted else 0.0
            recall += len(predicted & expected) / len(expected) if expected else 0.0
            collisions += result["collision_detected"]
        n = len(eval_cases)
        return {"precision": round(precision / n, 4), "recall": round(recall / n, 4), "collision_rate": round(collisions / n, 4)}


# ==============================================================================
# VERIFICATION HARNESS (DO NOT MODIFY)
# ==============================================================================
if __name__ == "__main__":
    catalog = build_starship_skill_catalog()
    assert len(catalog) == 60, "Catalog must contain 60 skills"
    router = ProgressiveSkillRouter(catalog)

    # 1. Exact Three-Tier Token Economics Check (k = 2, out-of-context scripts)
    econ = router.calculate_three_tier_savings(activated_count=2, script_out_of_context=True, stdout_tokens=120)
    assert econ["eager_tokens"] == 254880, f"Unexpected eager tokens: {econ}"
    assert econ["progressive_tokens"] == 7920, f"Unexpected 3-tier tokens: {econ}"
    assert econ["savings_percent"] == 96.89, f"Unexpected savings %: {econ}"
    assert econ["compression_multiplier"] == 32.18, f"Unexpected compression: {econ}"

    # 2. Skill Collision Detection Check (sombrero-astrometry vs ambiguous-cluster-helper)
    col_res = router.route_query("Compute M104 globular cluster parallax and radial velocity", top_k=1)
    assert col_res["selected"][0]["name"] == "sombrero-astrometry", "Expected sombrero-astrometry as top match"
    assert col_res["collision_detected"] is True, "Must flag collision with ambiguous-cluster-helper"

    # 3. Clean Routing Precision & Recall Benchmark
    benchmark = [
        {"query": "Canonicalize agent-card.json with RFC 8785 JCS and verify JWS signature", "expected": {"a2a-card-signer"}, "top_k": 1},
        {"query": "Audit third-party SKILL.md for .env exfiltration and prompt injection", "expected": {"skillscan-supply-audit"}, "top_k": 1},
        {"query": "Configure stateless 2026-07-28 MCP Streamable HTTP IAM tool servers", "expected": {"mcp-streamable-bridge"}, "top_k": 1},
        {"query": "Run propulsion subsystem maintenance checklist module 03 on deck 3", "expected": {"propulsion-protocol-03"}, "top_k": 1},
    ]
    metrics = router.evaluate_benchmark(benchmark)
    assert metrics["precision"] >= 0.95 and metrics["recall"] >= 0.95, f"Routing benchmark too low: {metrics}"

    print(
        f"[PASS] Data: 3-Tier Progressive Router Confirmed "
        f"(254,880 -> 7,920 tok | {econ['savings_percent']}% saved | {econ['compression_multiplier']}x | P={metrics['precision']})."
    )
