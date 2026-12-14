"""Private stdio MCP endpoint for a single harness invocation."""

import json
import sys
from pathlib import Path

from compute import evaluate

TOOL = {
    "name": "calculate",
    "annotations": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
    "description": (
        "Run a JavaScript function body, explicitly return a JSON value. "
        "goal and sources[filename] contain the full task and imported inputs. "
        "field[id] gives a previous intermediate value as data, not verified truth. "
        "No require, filesystem or network. Return {text,files} to generate documents. "
        "Use the returned result_id in your final answer to publish it without copying."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {"code": {"type": "string"}},
        "required": ["code"],
        "additionalProperties": False,
    },
}


def identifiers(work):
    """One byte offset per result_id, rebuilt once on a stdio server restart."""
    log = work / "calls.jsonl"
    offsets = []
    if log.exists():
        with log.open("rb") as stream:
            position = 0
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    raise ValueError("上一条计算记录未写完")
                offsets.append(position)
                position = stream.tell()
    return offsets


def selected(log, offsets, ids):
    """Read exactly the requested private values. Never replay the source."""
    if not isinstance(ids, list) or any(type(i) is not int or not 1 <= i <= len(offsets) for i in ids):
        raise ValueError("use 需要本会话已完成的 result_id 数组")
    values = {}
    if ids:
        with log.open("rb") as stream:
            for index in dict.fromkeys(ids):
                stream.seek(offsets[index - 1])
                call = json.loads(stream.readline())
                if "value" not in call:
                    raise ValueError(f"试算 {index} 没有成功返回")
                values[str(index)] = call["value"]
    return values


def updates(work, call):
    """Consume only complete public batches after this calculation, for the next one."""
    view = []
    for pending in sorted(work.glob("delta-*.json")):
        batch = json.loads(pending.read_text(encoding="utf-8"))
        if batch["values"]:
            with (work / "values.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(batch["values"], ensure_ascii=False) + "\n")
        view.extend(batch["field"])
        pending.unlink()
    if not view:
        return ""
    text = "\n" + json.dumps({"field": view}, ensure_ascii=False, separators=(",", ":"))
    call.update(seen_after=view[-1]["id"] + 1, update_bytes=len(text.encode("utf-8")))
    return text


def respond(request, work, ids=None):
    method = request["method"]
    if method == "initialize":
        return {
            "protocolVersion": request["params"]["protocolVersion"],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "agora", "version": "1"},
        }
    if method == "ping":
        return {}
    if method == "tools/list":
        config = work / "inputs.json"
        if not config.exists() or not json.loads(config.read_text()).get("reuse_results"):
            return {"tools": [TOOL]}
        schema = TOOL["inputSchema"]
        use = {
            "type": "array",
            "items": {"type": "integer", "minimum": 1},
            "description": "Optional successful result_id list from this session. With use:[1], results[1] is the full prior value, separate from field[1].",
        }
        return {
            "tools": [{**TOOL, "inputSchema": {**schema, "properties": {**schema["properties"], "use": use}}}]
        }
    if method != "tools/call" or request["params"]["name"] != TOOL["name"]:
        raise ValueError("Unsupported request")
    args = request["params"]["arguments"]
    code = args.get("code")
    data = json.loads((work / "inputs.json").read_text())
    log = work / "calls.jsonl"
    offsets = ids if ids is not None else identifiers(work)
    call = {"code": code}
    try:
        values = work / "values.jsonl"
        field = values if values.exists() else data.get("field")
        options = data.get("compute_limits", {})
        if "use" in args:
            if not data.get("reuse_results"):
                raise ValueError("本会话未启用试算复用")
            options["results"] = selected(log, offsets, args["use"])
            call["use"] = args["use"]
        value = evaluate(code, data["goal"], data["inputs"], field=field, raw=True, **options)
        call["value"] = value
        preview = json.dumps(value, ensure_ascii=False)[:2000]
    except ValueError as exc:
        call["error"] = preview = str(exc)
    key = len(offsets) + 1
    if data.get("reuse_results"):
        call["result_id"] = key
    delta = updates(work, call)
    with log.open("ab") as f:
        start = f.tell()
        f.write((json.dumps(call) + "\n").encode("utf-8"))
    offsets.append(start)
    text = preview if "error" in call else f"result_id={key}\n{preview}"
    return {"content": [{"type": "text", "text": text + delta}], "isError": "error" in call}


if __name__ == "__main__":
    work = Path(sys.argv[1])
    ids = identifiers(work)
    for line in sys.stdin:
        request = json.loads(line)
        if "id" not in request:
            continue
        reply = {"jsonrpc": "2.0", "id": request["id"]}
        try:
            reply["result"] = respond(request, work, ids)
        except (ValueError, KeyError, TypeError) as exc:
            reply["error"] = {"code": -32602, "message": str(exc)}
        print(json.dumps(reply), flush=True)
