"""
Mission 12 - Part 1: Systems Architect
Stateless MCP server hub (MCP 2026-07-28 as specified in the mission brief)
Course: Conversational AI (WS 2026/27) | Starship Unit: USSE Noosphere, Squadron Hinton
Sector: SEC-12-M33 (Triangulum Galaxy), Subsystem 12

Every request carries everything needed to serve it (`_meta.protocolVersion`), so there is no
initialize/initialized handshake and no session table: any replica can answer any request, which is
what makes horizontal failover safe. `handle_request` never raises; every failure is a JSON-RPC error.

    -32700 parse error      -32600 invalid request (envelope or protocol version)
    -32601 unknown method   -32602 invalid params (unknown name/uri, arguments against inputSchema)
    -32603 internal error

Usage:
    python mcp_stateless_server.py
"""

import json
from typing import Any, Dict, List


def _reject_constant(value: str):
    raise ValueError(f"{value} is not valid JSON")


def _argument_errors(arguments: Any, schema: Dict[str, Any]) -> List[str]:
    """Check tool arguments against the object subset of JSON Schema used by the tools."""
    if not isinstance(arguments, dict):
        return ["arguments must be an object"]
    types = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict, "array": list}
    errors = [f"missing required argument '{k}'" for k in schema.get("required", []) if k not in arguments]
    for key, spec in schema.get("properties", {}).items():
        if key in arguments:
            expected = spec.get("type")
            value = arguments[key]
            if expected in types and (not isinstance(value, types[expected]) or (expected != "boolean" and isinstance(value, bool))):
                errors.append(f"argument '{key}' must be of type {expected}")
    return errors


class MCPStatelessServer:
    """2026-07-28 stateless MCP server with per-request _meta validation."""

    SUPPORTED_VERSION = "2026-07-28"

    def __init__(self, replica_id: str = "pod-a"):
        self.replica_id = replica_id
        self.tools: Dict[str, Dict[str, Any]] = {
            "spectroscopy_scan": {
                "description": "Scan ionized hydrogen filaments in Triangulum NGC 604.",
                "inputSchema": {"type": "object", "properties": {"sector": {"type": "string"}}, "required": ["sector"]},
            },
            "gravity_well_telemetry": {
                "description": "Read local gravitational shear telemetry across Messier 33.",
                "inputSchema": {"type": "object", "properties": {"quadrant": {"type": "string"}}, "required": ["quadrant"]},
            },
        }
        self.resources: Dict[str, str] = {
            "sensor://ngc604/spectrum": "H-alpha peak: 656.28 nm | O-III doublet: 500.7 nm | Status: NOMINAL",
            "ship://aura/subsystem12": "Universal Tool Gateway & Sensor Interlink \u2014 Target Integrity: 85.2%",
        }
        self.prompts: Dict[str, str] = {
            "triangulum_audit": "Audit all active NGC 604 sensor relays and report anomalous JSON-RPC frames."
        }

    def handle_request(self, payload: str) -> str:
        """Serve one self-contained JSON-RPC 2.0 request. No state is read from or written for a session."""
        try:
            req = json.loads(payload, parse_constant=_reject_constant)
        except (ValueError, TypeError, RecursionError):
            return self._error(None, -32700, "Parse error")
        req_id = None
        try:
            if not isinstance(req, dict) or req.get("jsonrpc") != "2.0":
                return self._error(None, -32600, "Invalid Request: jsonrpc must be '2.0'")
            raw_id = req.get("id")
            if raw_id is not None and (isinstance(raw_id, bool) or not isinstance(raw_id, (str, int, float))):
                return self._error(None, -32600, "Invalid Request: id must be a string or number")
            req_id = raw_id
            meta = req.get("_meta")
            if not isinstance(meta, dict) or meta.get("protocolVersion") != self.SUPPORTED_VERSION:
                return self._error(req_id, -32600, f"Invalid Request: _meta.protocolVersion must be {self.SUPPORTED_VERSION}")
            method = req.get("method")
            if not isinstance(method, str):
                return self._error(req_id, -32600, "Invalid Request: method must be a string")
            params = req.get("params", {})
            if not isinstance(params, dict):
                return self._error(req_id, -32602, "Invalid params: params must be an object")
            return self._route(req_id, method, params)
        except Exception as exc:  # noqa: BLE001 - a server must answer with an error, never crash
            return self._error(req_id, -32603, f"Internal error: {type(exc).__name__}")

    def _route(self, req_id: Any, method: str, params: Dict[str, Any]) -> str:
        if method == "tools/list":
            return self._success(req_id, {"replica": self.replica_id, "tools": self.tools})
        if method == "tools/call":
            name = params.get("name")
            if not isinstance(name, str) or name not in self.tools:
                return self._error(req_id, -32602, f"Invalid params: unknown tool {name!r}")
            arguments = params.get("arguments", {})
            problems = _argument_errors(arguments, self.tools[name]["inputSchema"])
            if problems:
                return self._error(req_id, -32602, "Invalid params: " + "; ".join(problems))
            text = f"{name} completed for {json.dumps(arguments, sort_keys=True)}"
            return self._success(req_id, {"replica": self.replica_id, "tool": name, "content": [{"type": "text", "text": text}]})
        if method == "resources/read":
            uri = params.get("uri")
            if not isinstance(uri, str) or uri not in self.resources:
                return self._error(req_id, -32602, f"Invalid params: unknown resource {uri!r}")
            return self._success(req_id, {"replica": self.replica_id, "uri": uri, "text": self.resources[uri]})
        if method == "prompts/get":
            name = params.get("name")
            if not isinstance(name, str) or name not in self.prompts:
                return self._error(req_id, -32602, f"Invalid params: unknown prompt {name!r}")
            return self._success(req_id, {"replica": self.replica_id, "name": name, "prompt": self.prompts[name]})
        return self._error(req_id, -32601, f"Method not found: {method}")

    def _success(self, req_id: Any, result: Any) -> str:
        return json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result})

    def _error(self, req_id: Any, code: int, message: str) -> str:
        return json.dumps({"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}})


# ==============================================================================
# VERIFICATION HARNESS (DO NOT MODIFY)
# ==============================================================================
if __name__ == "__main__":
    pod_a = MCPStatelessServer(replica_id="pod-a")
    pod_b = MCPStatelessServer(replica_id="pod-b")

    # 1. Request routed to Pod A
    list_req = json.dumps({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "_meta": {"protocolVersion": "2026-07-28", "capabilities": {"elicitation": True}},
    })
    resp_a = json.loads(pod_a.handle_request(list_req))
    assert "result" in resp_a and "spectroscopy_scan" in resp_a["result"]["tools"], "tools/list failed on Pod A"

    # 2. Stateless Failover: next request routed to Pod B with zero prior handshake
    call_req = json.dumps({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": "spectroscopy_scan", "arguments": {"sector": "SEC-12-M33"}},
        "_meta": {"protocolVersion": "2026-07-28"},
    })
    resp_b = json.loads(pod_b.handle_request(call_req))
    assert resp_b["result"]["replica"] == "pod-b", "Stateless failover to Pod B failed"

    # 3. Resource & Prompt checks
    res_req = json.dumps({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "resources/read",
        "params": {"uri": "sensor://ngc604/spectrum"},
        "_meta": {"protocolVersion": "2026-07-28"},
    })
    assert "H-alpha" in json.loads(pod_b.handle_request(res_req))["result"]["text"], "resources/read failed"

    prompt_req = json.dumps({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "prompts/get",
        "params": {"name": "triangulum_audit"},
        "_meta": {"protocolVersion": "2026-07-28"},
    })
    assert "NGC 604" in json.loads(pod_a.handle_request(prompt_req))["result"]["prompt"], "prompts/get failed"

    # 4. Reject outdated protocol version
    bad_ver_req = json.dumps({
        "jsonrpc": "2.0",
        "id": 5,
        "method": "tools/list",
        "_meta": {"protocolVersion": "2024-11-05"},
    })
    assert json.loads(pod_a.handle_request(bad_ver_req))["error"]["code"] == -32600, "Outdated version should return -32600"

    # 5. Reject unknown method
    unknown_req = json.dumps({
        "jsonrpc": "2.0",
        "id": 6,
        "method": "warp/self_destruct",
        "_meta": {"protocolVersion": "2026-07-28"},
    })
    assert json.loads(pod_a.handle_request(unknown_req))["error"]["code"] == -32601, "Unknown method should return -32601"

    print("[PASS] Architect: Stateless 2026-07-28 MCP Server & Replica Failover Confirmed.")
