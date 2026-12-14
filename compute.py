"""Optional pure computation. One fresh, host-binding-free V8 context per call."""

import json
import subprocess
import sys
from pathlib import Path


def evaluate(code, goal, sources, *, field=None, raw=False):
    if not isinstance(code, str) or not code.strip():
        raise ValueError("compute 需要 JS 函数体")
    payload = json.dumps({"code": code, "goal": goal, "sources": sources, "field": field or {}})
    try:
        proc = subprocess.run([sys.executable, "-I", str(Path(__file__).resolve())],
                              text=True, input=payload, capture_output=True, timeout=12, env={})
    except subprocess.TimeoutExpired:
        raise ValueError("计算超时") from None
    if proc.returncode or not proc.stdout:
        # Native diagnostics can contain local paths. Only expose the child protocol.
        raise ValueError("计算失败：" + (proc.stdout.strip()[:400] or "引擎异常退出"))
    result = json.loads(proc.stdout)
    return result if raw or isinstance(result, (str, dict, list)) else proc.stdout


if __name__ == "__main__":
    from py_mini_racer import MiniRacer, JSEvalException, JSTimeoutException

    data = json.load(sys.stdin)
    code = data.pop("code")
    # Parse the data separately from the program. The isolate receives no host callbacks.
    payload = json.dumps(json.dumps(data))
    script = ('"use strict"; const {goal,sources,field}=JSON.parse(' + payload +
              '); JSON.stringify((()=>{\n' + code + '\n})())')
    try:
        with MiniRacer() as ctx:
            ctx.set_hard_memory_limit(256 * 1024 * 1024)
            result = ctx.eval(script, timeout_sec=8)
    except JSTimeoutException:
        print("超过 8 秒的计算限时")
        sys.exit(1)
    except JSEvalException as exc:
        print(str(exc)[:400] or type(exc).__name__)
        sys.exit(1)
    if not isinstance(result, str) or len(result) > 50000:
        print("需要显式 return 可序列化的结果，最多 50000 字符")
        sys.exit(1)
    sys.stdout.write(result)
