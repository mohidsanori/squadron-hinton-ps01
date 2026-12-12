---
name: sombrero-astrometry
description: Compute globular-cluster parallax, distance modulus, and heliocentric radial velocity vectors for Messier 104 (Sombrero Galaxy). Use when analyzing M104 cluster coordinates or verifying astrometric drift; do NOT use for local MCP database routing or security scanning.
license: MIT
compatibility: Requires Python 3.11+ standard library only (zero network access).
metadata:
  author: usse-noosphere-bridge
  version: "1.0.0"
  sector: SEC-13-M104
allowed-tools: Read Bash(python:scripts/parallax_calc.py)
---

# Sombrero Astrometry Workflow (`SEC-13-M104`)

## When to Activate
Activate this skill when the bridge crew needs verified distance-modulus or radial-velocity calculations for any of Messier 104's ~2,000 globular clusters.

## Operational Steps
1. **Verify Reference Baseline (Tier 3 On-Demand):** Consult `references/m104_catalog_notes.md` only if standard M104 heliocentric constants (`d = 31.0 Mly`, `v_sys = 1024 km/s`) are missing from the prompt.
2. **Execute Deterministic Script Out-of-Context:** Run `scripts/parallax_calc.py` in the local sandbox instead of estimating logarithms mentally:
   ```bash
   python scripts/parallax_calc.py --cluster M104-GC-042 --distance-mly 31.0 --radial-vel-kms 1024.0
   ```
3. **Emit Structured Result:** Return the JSON output verbatim as an A2A `Artifact` payload without modifying any ship configuration files.
