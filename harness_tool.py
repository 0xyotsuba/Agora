"""Private stdio MCP endpoint for a single harness invocation."""

import json
from pathlib import Path
import sys

from compute import evaluate

TOOL = {
    "name": "calculate",
    "annotations": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
    "description": ("Run a JavaScript function body, explicitly return a JSON value. "
                    "goal and sources[filename] contain the full task and imported inputs. "
                    "field[id] gives a previous intermediate value as data, not verified truth. "
                    "No require, filesystem or network. Return {text,files} to generate documents. "
                    "Use the returned result_id in your final answer to publish it without copying."),
    "inputSchema": {"type": "object", "properties": {"code": {"type": "string"}},
                    "required": ["code"], "additionalProperties": False},
}


def respond(request, work):
    method = request["method"]
    if method == "initialize":
        return {"protocolVersion": request["params"]["protocolVersion"], "capabilities": {"tools": {}},
                "serverInfo": {"name": "agora", "version": "1"}}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": [TOOL]}
    if method != "tools/call" or request["params"]["name"] != TOOL["name"]:
        raise ValueError("Unsupported request")
    code = request["params"]["arguments"].get("code")
    data = json.loads((work/"inputs.json").read_text())
    log = work/"calls.jsonl"
    call = {"code": code}
    try:
        value = evaluate(code, data["goal"], data["inputs"], field=data.get("field"), raw=True)
        call["value"] = value
        preview = json.dumps(value, ensure_ascii=False)[:2000]
    except ValueError as exc:
        call["error"] = preview = str(exc)
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(call)+"\n")
    key = len(log.read_text().splitlines())
    text = preview if "error" in call else f"result_id={key}\n{preview}"
    return {"content": [{"type": "text", "text": text}], "isError": "error" in call}


if __name__ == "__main__":
    for line in sys.stdin:
        request = json.loads(line)
        if "id" not in request:
            continue
        reply = {"jsonrpc": "2.0", "id": request["id"]}
        try:
            reply["result"] = respond(request, Path(sys.argv[1]))
        except (ValueError, KeyError, TypeError) as exc:
            reply["error"] = {"code": -32602, "message": str(exc)}
        print(json.dumps(reply), flush=True)
