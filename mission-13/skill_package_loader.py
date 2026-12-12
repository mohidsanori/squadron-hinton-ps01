"""
Mission 13 - Part 1: Systems Architect
Agent Skills (agentskills.io) frontmatter validator and three-tier progressive loader
Course: Conversational AI (WS 2026/27) | Starship Unit: USSE Noosphere, Squadron Hinton
Sector: SEC-13-M104 (Sombrero Galaxy), Subsystem 13

A skill is a folder: SKILL.md (YAML frontmatter + instructions) plus scripts and references. Loading is
tiered so that context is spent only when needed:

    Tier 1  name + description + allowed tools   always in context
    Tier 2  the instruction body                 when the skill is activated
    Tier 3  one referenced file                  when the instructions ask for it

Tier 3 paths are resolved (symlinks included) and must stay inside the skill folder. The frontmatter
reader handles the subset of YAML the standard needs (key: value and one nested mapping).

Usage:
    python skill_package_loader.py
"""

from pathlib import Path
import re
from typing import Any, Dict, List, Tuple


NAME_REGEX = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


def _scalar(text: str) -> str:
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    return text


class AgentSkillLoader:
    """Validates and lazily hydrates agentskills.io skill directories (Tiers 1, 2, 3)."""

    def parse_frontmatter(self, raw_markdown: str) -> Tuple[Dict[str, Any], str]:
        lines = raw_markdown.lstrip("\ufeff").splitlines()
        if not lines or lines[0].strip() != "---":
            raise ValueError("Missing YAML frontmatter delimiters")
        end = next((i for i in range(1, len(lines)) if lines[i].rstrip() == "---"), None)
        if end is None:
            raise ValueError("Missing YAML frontmatter delimiters")
        data: Dict[str, Any] = {}
        parent = None
        for number, line in enumerate(lines[1:end], start=2):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            if ":" not in line:
                raise ValueError(f"line {number}: expected 'key: value'")
            key, value = line.split(":", 1)
            if line.startswith("  "):
                if parent is None:
                    raise ValueError(f"line {number}: indented line without a parent mapping")
                data[parent][key.strip()] = _scalar(value)
                continue
            key = key.strip()
            if key in data:
                raise ValueError(f"line {number}: duplicate key '{key}'")
            if value.strip():
                data[key], parent = _scalar(value), None
            else:
                data[key], parent = {}, key
        return data, "\n".join(lines[end + 1:]).strip()

    def validate_frontmatter(self, frontmatter: Dict[str, Any], expected_dir_name: str) -> List[str]:
        errors: List[str] = []
        name = frontmatter.get("name")
        if not isinstance(name, str) or not name:
            errors.append("name is required and must be a non-empty string")
        else:
            if len(name) > 64:
                errors.append(f"name is {len(name)} characters; the limit is 64")
            if not NAME_REGEX.fullmatch(name):
                errors.append(f"name '{name}' must be lower-case letters, digits and single hyphens")
            if name != expected_dir_name:
                errors.append(f"name '{name}' does not match the directory '{expected_dir_name}'")
        description = frontmatter.get("description")
        if not isinstance(description, str) or not description.strip():
            errors.append("description is required and must be a non-empty string")
        elif len(description) > 1024:
            errors.append(f"description is {len(description)} characters; the limit is 1024")
        if "compatibility" in frontmatter:
            comp = frontmatter["compatibility"]
            if not isinstance(comp, str) or not 1 <= len(comp) <= 500:
                errors.append("compatibility must be a string of 1 to 500 characters")
        if "allowed-tools" in frontmatter:
            tools = frontmatter["allowed-tools"]
            if not isinstance(tools, str) or not tools.strip():
                errors.append("allowed-tools must be a non-empty space-delimited string")
        return errors

    def _load(self, skill_dir: Path) -> Tuple[Dict[str, Any], str]:
        skill_dir = Path(skill_dir)
        frontmatter, body = self.parse_frontmatter((skill_dir / "SKILL.md").read_text(encoding="utf-8"))
        errors = self.validate_frontmatter(frontmatter, skill_dir.resolve().name)
        if errors:
            raise ValueError("; ".join(errors))
        return frontmatter, body

    def load_tier1_catalog(self, skill_dir: Path) -> Dict[str, Any]:
        frontmatter, _ = self._load(skill_dir)
        return {"name": frontmatter["name"], "description": frontmatter["description"],
                "allowed_tools": frontmatter.get("allowed-tools", "").split()}

    def load_tier2_body(self, skill_dir: Path) -> str:
        return self._load(skill_dir)[1]

    def read_tier3_resource(self, skill_dir: Path, relative_path: str) -> str:
        root = Path(skill_dir).resolve()
        target = (root / relative_path).resolve()
        if not target.is_relative_to(root):
            raise PermissionError(f"Path '{relative_path}' escapes the skill directory")
        return target.read_text(encoding="utf-8")


# ==============================================================================
# VERIFICATION HARNESS (DO NOT MODIFY)
# ==============================================================================
if __name__ == "__main__":
    loader = AgentSkillLoader()
    sample_dir = Path(__file__).parent / "skills" / "sombrero-astrometry"

    # 1. Tier 1 Startup Catalog (metadata only, no body)
    tier1 = loader.load_tier1_catalog(sample_dir)
    assert tier1["name"] == "sombrero-astrometry", "Tier 1 name mismatch"
    assert "Messier 104" in tier1["description"], "Tier 1 description missing"
    assert "body" not in tier1, "Tier 1 catalog must NOT include full SKILL.md body"
    assert "Read" in tier1["allowed_tools"], "Tier 1 allowed_tools parsing failed"

    # 2. Tier 2 Dynamic Body Hydration
    body = loader.load_tier2_body(sample_dir)
    assert "parallax_calc.py" in body and "SEC-13-M104" in body, "Tier 2 body hydration failed"

    # 3. Tier 3 On-Demand Reference Reading
    ref_text = loader.read_tier3_resource(sample_dir, "references/m104_catalog_notes.md")
    assert "NGC 4594" in ref_text, "Tier 3 reference read failed"

    # 4. Path-Traversal Guard on Tier 3
    try:
        loader.read_tier3_resource(sample_dir, "../../README.md")
        raise AssertionError("Path traversal should have raised PermissionError")
    except PermissionError:
        pass

    # 5. Frontmatter Spec Rejection Cases
    bad_errors = loader.validate_frontmatter(
        {"name": "Bad--Name_", "description": "x" * 1025, "compatibility": "y" * 501},
        expected_dir_name="good-name",
    )
    assert len(bad_errors) >= 3, f"Expected >= 3 spec violations, got {bad_errors}"

    print("[PASS] Architect: agentskills.io SKILL.md Validator & Three-Tier Loader Confirmed.")
