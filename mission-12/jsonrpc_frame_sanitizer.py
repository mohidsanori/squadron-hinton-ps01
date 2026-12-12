"""
Mission 12 - Part 2: Communications & Protocol Officer
JSON-RPC 2.0 frame validator and stdio banner sanitizer (Ship Anomaly 12)
Course: Conversational AI (WS 2026/27) | Starship Unit: USSE Noosphere, Squadron Hinton
Sector: SEC-12-M33 (Triangulum Galaxy), Subsystem 12

On the stdio transport the server's stdout IS the protocol channel, so one stray log line breaks a
naive reader. The sanitizer finds the JSON object behind any banner, then enforces JSON-RPC 2.0.

Taking the first '{' is not enough: a banner such as "DEBUG: cfg {retries: 3}" contains braces too.
Candidates are tried left to right and the first object that declares "jsonrpc" wins. A candidate that
starts like a frame ({"jsonrpc") but does not parse is a truncated frame: the sanitizer reports -32700
instead of digging an inner object out of it.

Usage:
    python jsonrpc_frame_sanitizer.py
"""

import json
import re
from typing import Any, Dict, Optional

_FRAME_START = re.compile(r'\{\s*"jsonrpc"')


class JSONRPCFrameSanitizer:
    """Strips non-JSON stdout banner pollution and enforces strict JSON-RPC 2.0 compliance."""

    MAX_BYTES = 1_000_000

    @staticmethod
    def _error(code: int, message: str) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": None, "error": {"code": code, "message": message}}

    def _locate(self, text: str):
        """Return (object, end_index) for the protocol frame, or (None, reason)."""
        decoder = json.JSONDecoder()
        first: Optional[tuple] = None
        pos = text.find("{")
        while pos != -1:
            try:
                obj, end = decoder.raw_decode(text, pos)
            except (ValueError, RecursionError):
                if _FRAME_START.match(text, pos):
                    return None, "truncated or malformed frame"
                pos = text.find("{", pos + 1)
                continue
            if isinstance(obj, dict) and "jsonrpc" in obj:
                return obj, end
            first = first or (obj, end)
            pos = text.find("{", end)             # skip the whole object, never descend into it
        return first if first else (None, "no parseable JSON object")

    def sanitize_and_parse(self, raw_stdout: str) -> Dict[str, Any]:
        """Return the validated frame, or a JSON-RPC error dict (-32700 parse, -32600 invalid request)."""
        if not isinstance(raw_stdout, str) or "{" not in raw_stdout:
            return self._error(-32700, "Parse error: no JSON object in stream")
        if len(raw_stdout) > self.MAX_BYTES:
            return self._error(-32600, "Invalid Request: frame too large")
        if raw_stdout.lstrip().startswith("[{"):
            return self._error(-32600, "Invalid Request: batch frames are not supported")
        frame, end = self._locate(raw_stdout)
        if frame is None:
            return self._error(-32700, f"Parse error: {end}")
        if raw_stdout[end:].split("\n", 1)[0].strip():
            return self._error(-32700, "Parse error: unexpected data after the JSON object")
        if not isinstance(frame, dict) or frame.get("jsonrpc") != "2.0":
            return self._error(-32600, "Invalid Request: jsonrpc must be '2.0'")
        if not any(k in frame for k in ("method", "result", "error")):
            return self._error(-32600, "Invalid Request: need method, result or error")
        if "result" in frame and "error" in frame:
            return self._error(-32600, "Invalid Request: result and error are mutually exclusive")
        if "method" in frame and not isinstance(frame["method"], str):
            return self._error(-32600, "Invalid Request: method must be a string")
        rid = frame.get("id")
        if rid is not None and (isinstance(rid, bool) or not isinstance(rid, (str, int, float))):
            return self._error(-32600, "Invalid Request: id must be a string or number")
        if "error" in frame and not (isinstance(frame["error"], dict) and isinstance(frame["error"].get("code"), int)):
            return self._error(-32600, "Invalid Request: error must be an object with an integer code")
        return frame


# ==============================================================================
# VERIFICATION HARNESS (DO NOT MODIFY)
# ==============================================================================
if __name__ == "__main__":
    sanitizer = JSONRPCFrameSanitizer()

    # 1. Polluted stdio stream (banner noise before valid JSON frame)
    polluted = 'INFO: Booting NGC-604 relay...\nDEBUG: Ready\n{"jsonrpc": "2.0", "id": 10, "result": {"status": "ok"}}'
    parsed = sanitizer.sanitize_and_parse(polluted)
    assert parsed["result"]["status"] == "ok", "Failed to strip stdout banner pollution"

    # 2. Corrupt JSON syntax -> -32700 Parse error
    corrupt = '{"jsonrpc": "2.0", "id": 11, "result": '
    assert sanitizer.sanitize_and_parse(corrupt)["error"]["code"] == -32700, "Corrupt JSON must return -32700"

    # 3. Plain text with no JSON object -> -32700 Parse error
    plain_noise = "WARNING: sensor calibration offline"
    assert sanitizer.sanitize_and_parse(plain_noise)["error"]["code"] == -32700, "Non-JSON stdout must return -32700"

    # 4. Missing jsonrpc: "2.0" -> -32600 Invalid Request
    missing_ver = '{"id": 12, "method": "tools/list"}'
    assert sanitizer.sanitize_and_parse(missing_ver)["error"]["code"] == -32600, "Missing jsonrpc 2.0 must return -32600"

    # 5. Both result and error simultaneously -> -32600 Invalid Request
    ambiguous = '{"jsonrpc": "2.0", "id": 13, "result": "ok", "error": {"code": -32000, "message": "fail"}}'
    assert sanitizer.sanitize_and_parse(ambiguous)["error"]["code"] == -32600, "Mutually exclusive result/error violated"

    print("[PASS] Protocol: JSON-RPC 2.0 Frame Validator & stdio Banner Sanitizer Confirmed.")
