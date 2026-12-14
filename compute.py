"""Optional pure computation. One fresh, host-binding-free V8 context per call."""

import json
import subprocess
import sys
from pathlib import Path

COMPUTE_SECONDS = 30
MAX_RESULT_CHARS = 200_000


def evaluate(
    code,
    goal,
    sources,
    *,
    field=None,
    results=None,
    raw=False,
    timeout=COMPUTE_SECONDS,
    max_chars=MAX_RESULT_CHARS,
):
    if any(type(n) is not int or n < 1 for n in (timeout, max_chars)):
        raise ValueError("计算时限和结果字符上限必须是正整数")
    if not isinstance(code, str) or not code.strip():
        raise ValueError("compute 需要 JS 函数体")
    command = [sys.executable, "-I", str(Path(__file__).resolve())]
    if isinstance(field, Path):
        # Only the trusted tool adapter supplies this path. V8 receives data only.
        command.append(str(field))
        field = None
    payload = json.dumps(
        {
            "code": code,
            "goal": goal,
            "sources": sources,
            "field": field or {},
            "results": results or {},
            "timeout": timeout,
            "max_chars": max_chars,
        }
    )
    try:
        proc = subprocess.run(
            command, text=True, input=payload, capture_output=True, timeout=timeout + 4, env={}, check=False
        )
    except subprocess.TimeoutExpired:
        raise ValueError("计算超时") from None
    if proc.returncode or not proc.stdout:
        # Native diagnostics can contain local paths. Only expose the child protocol.
        raise ValueError("计算失败：" + (proc.stdout.strip()[:400] or "引擎异常退出"))
    result = json.loads(proc.stdout)
    return result if raw or isinstance(result, (str, dict, list)) else proc.stdout


if __name__ == "__main__":
    from py_mini_racer import JSEvalException, JSTimeoutException, MiniRacer

    data = json.load(sys.stdin)
    code = data.pop("code")
    seconds, max_chars = data.pop("timeout"), data.pop("max_chars")
    # Parse the data separately from the program. The isolate receives no host callbacks.
    payload = json.dumps(json.dumps(data))
    script = '"use strict"; const {goal,sources,field,results}=JSON.parse(' + payload + ");"
    if len(sys.argv) > 1:
        # The tool adapter appends disjoint JSON objects, one per snapshot delta.
        with Path(sys.argv[1]).open(encoding="utf-8") as stream:
            batches = "[" + ",".join(stream) + "]"
        script += "Object.assign(field, ...JSON.parse(" + json.dumps(batches, ensure_ascii=False) + "));"
    script += "JSON.stringify((()=>{\n" + code + "\n})())"
    try:
        with MiniRacer() as ctx:
            ctx.set_hard_memory_limit(256 * 1024 * 1024)
            result = ctx.eval(script, timeout_sec=seconds)
    except JSTimeoutException:
        print(f"超过 {seconds} 秒的计算限时")
        sys.exit(1)
    except JSEvalException as exc:
        print(str(exc)[:400] or type(exc).__name__)
        sys.exit(1)
    if not isinstance(result, str):
        print("需要显式 return 可序列化的结果")
        sys.exit(1)
    if len(result) > max_chars:
        print(f"结果超过 {max_chars} 字符上限")
        sys.exit(1)
    sys.stdout.write(result)
