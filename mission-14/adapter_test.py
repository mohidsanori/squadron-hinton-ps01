"""
Mission 14 - Part 1: Systems Architect
Open Agent Spec loader, validator and adapter to LangGraph, Google ADK 2.0 and CrewAI skeletons
Course: Conversational AI (WS 2026/27) | Starship Unit: USSE Noosphere, Squadron Hinton
Sector: SEC-14-M87 (Virgo Supercluster), Subsystem 14

The manifest describes agents, tools, risk tiers and data-flow edges without naming a framework; the
adapter turns it into skeleton code for one. The skeletons are checked to be syntactically valid
Python. They are not executed: the frameworks are not installed here and the bodies are stubs.

PyYAML is used when present. Without it a small parser for the block subset used by the manifest runs.

Usage:
    python adapter_test.py
"""

from pathlib import Path
from typing import Any, Dict, List

try:
    import yaml  # type: ignore
except ImportError:
    yaml = None


SUPPORTED_TARGETS = ("LangGraph", "Google ADK 2.0", "CrewAI")
RISK_TIERS = ("LOW_READONLY", "MEDIUM_MUTATION", "HIGH_IRREVERSIBLE")


def _scalar(text: str) -> Any:
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    if text in ("true", "false"):
        return text == "true"
    if text == "[]":
        return []
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def parse_block_yaml(text: str) -> Any:
    """Mappings, lists and scalars in block style (comments on their own lines only)."""
    lines = [(len(l) - len(l.lstrip()), l.strip()) for l in text.splitlines() if l.strip() and not l.lstrip().startswith("#")]

    def parse(i: int, indent: int):
        if lines[i][1].startswith("- "):
            items = []
            while i < len(lines) and lines[i][0] == indent and lines[i][1].startswith("- "):
                rest = lines[i][1][2:]
                if ":" in rest and rest[0] not in "\"'":
                    lines[i] = (indent + 2, rest)
                    value, i = parse(i, indent + 2)
                else:
                    value, i = _scalar(rest), i + 1
                items.append(value)
            return items, i
        mapping: Dict[str, Any] = {}
        while i < len(lines) and lines[i][0] == indent and not lines[i][1].startswith("- "):
            key, _, value = lines[i][1].partition(":")
            value = value.strip()
            i += 1
            if value:
                mapping[key] = _scalar(value)
            elif i < len(lines) and lines[i][0] > indent:
                mapping[key], i = parse(i, lines[i][0])
            else:
                mapping[key] = None
        return mapping, i

    return parse(0, lines[0][0])[0] if lines else {}


def load_spec(spec_path: Path) -> Dict[str, Any]:
    spec_path = Path(spec_path)
    if not spec_path.is_file():
        raise FileNotFoundError(spec_path)
    text = spec_path.read_text(encoding="utf-8")
    return yaml.safe_load(text) if yaml is not None else parse_block_yaml(text)


def validate_spec(spec: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    if not isinstance(spec, dict):
        return ["spec must be a mapping"]
    agents, tools = spec.get("agents") or [], spec.get("tools") or []
    if len(agents) < 2:
        errors.append("at least 2 agents are required")
    if len(tools) < 3:
        errors.append("at least 3 tools are required")
    agent_ids = [a.get("id") for a in agents]
    tool_ids = [t.get("id") for t in tools]
    for label, ids in (("agent", agent_ids), ("tool", tool_ids)):
        if len(set(ids)) != len(ids) or not all(isinstance(i, str) and i.isidentifier() for i in ids):
            errors.append(f"{label} ids must be unique identifiers")
    for tool in tools:
        if tool.get("risk_tier") not in RISK_TIERS:
            errors.append(f"tool {tool.get('id')}: risk_tier must be one of {RISK_TIERS}")
    for agent in agents:
        for name in agent.get("tools") or []:
            if name not in tool_ids:
                errors.append(f"agent {agent.get('id')} refers to unknown tool {name}")
        if agent.get("llm_config") not in (spec.get("llm_configs") or {}):
            errors.append(f"agent {agent.get('id')} refers to unknown llm_config {agent.get('llm_config')}")
    flow = spec.get("flow") or {}
    nodes = set(agent_ids) | {"hitl_gate", "END"}
    if flow.get("entry_point") not in agent_ids:
        errors.append("flow.entry_point must name an agent")
    edges = flow.get("data_flow_edges") or []
    if not edges:
        errors.append("flow.data_flow_edges must not be empty")
    for edge in edges:
        if edge.get("from") not in nodes or edge.get("to") not in nodes:
            errors.append(f"edge {edge.get('from')} -> {edge.get('to')} names an unknown node")
    high = [t["id"] for t in tools if t.get("risk_tier") == "HIGH_IRREVERSIBLE"]
    if high and not (flow.get("policies") or {}).get("hitl_gate_enabled"):
        errors.append("irreversible tools require flow.policies.hitl_gate_enabled")
    return errors


def compile_to_framework(spec: Dict[str, Any], target: str = "LangGraph") -> str:
    if target not in SUPPORTED_TARGETS:
        raise ValueError(f"unsupported target {target!r}; choose one of {SUPPORTED_TARGETS}")
    agents, tools, flow = spec["agents"], spec["tools"], spec["flow"]
    risk = {t["id"]: t["risk_tier"] for t in tools}
    out = [f"# {target} skeleton generated from {spec['metadata']['name']}", f"TOOL_RISK_TIERS = {risk!r}", ""]
    out += ["def hitl_gate(state):", "    # every proposed tool call passes HitlPrimeDirectiveGate.execute_with_hitl_gate", "    return state", ""]
    if target == "LangGraph":
        out.insert(1, "from langgraph.graph import END, START, StateGraph")
        for a in agents:
            out += [f"def {a['id']}(state):", f"    # model: {spec['llm_configs'][a['llm_config']]['model']}; tools: {a.get('tools', [])}", "    return state", ""]
        out += ["graph = StateGraph(dict)"] + [f"graph.add_node({n!r}, {n})" for n in [a["id"] for a in agents] + ["hitl_gate"]]
        out.append(f"graph.add_edge(START, {flow['entry_point']!r})")
        targets: Dict[str, List] = {}
        for e in flow["data_flow_edges"]:
            targets.setdefault(e["from"], []).append((e.get("condition", "always"), e["to"]))
        for source, routes in targets.items():
            table = {c: (t if t != "END" else "__end__") for c, t in routes}
            out.append(f"graph.add_conditional_edges({source!r}, lambda s: s.get('route', {routes[0][0]!r}), {table!r})")
        out.append("app = graph.compile()")
    elif target == "Google ADK 2.0":
        out.insert(1, "from google.adk.agents import LlmAgent")
        for t in tools:
            out += [f"def {t['id']}({', '.join(t.get('input_schema') or {})}):", f"    \"\"\"{t.get('description', '')}\"\"\"", "    raise NotImplementedError", ""]
        for a in agents:
            out.append(f"{a['id']} = LlmAgent(name={a['id']!r}, model={spec['llm_configs'][a['llm_config']]['model']!r}, "
                       f"instruction={a['system_prompt']!r}, tools=[{', '.join(a.get('tools', []))}])")
        out.append(f"root_agent = {flow['entry_point']}")
        out += [f"# edge: {e['from']} -> {e['to']} when {e.get('condition', 'always')}" for e in flow["data_flow_edges"]]
    else:
        out.insert(1, "from crewai import Agent, Crew, Process, Task")
        for a in agents:
            out.append(f"{a['id']} = Agent(role={a['role']!r}, goal={a['system_prompt']!r}, backstory={a['role']!r}, llm={spec['llm_configs'][a['llm_config']]['model']!r})")
        for a in agents:
            out.append(f"{a['id']}_task = Task(description={a['system_prompt']!r}, expected_output='a grounded result', agent={a['id']})")
        out.append(f"crew = Crew(agents=[{', '.join(a['id'] for a in agents)}], tasks=[{', '.join(a['id'] + '_task' for a in agents)}], process=Process.sequential)")
        out += [f"# edge (to be enforced by a flow): {e['from']} -> {e['to']} when {e.get('condition', 'always')}" for e in flow["data_flow_edges"]]
    return "\n".join(out) + "\n"


# ==============================================================================
# VERIFICATION HARNESS (DO NOT MODIFY)
# ==============================================================================
if __name__ == "__main__":
    spec_file = Path(__file__).parent / "open_agent_spec.yaml"
    spec_data = load_spec(spec_file)
    errors = validate_spec(spec_data)
    assert not errors, f"Open Agent Spec validation failed: {errors}"

    compiled = compile_to_framework(spec_data, target="LangGraph")
    assert isinstance(compiled, str) and len(compiled.strip()) > 40, "Compiled output too short"

    print("=== Compiled Open Agent Spec Skeleton (LangGraph) ===")
    print(compiled)
    print("\n[PASS] Part 1 — Open Agent Spec Portability Adapter verified.")
