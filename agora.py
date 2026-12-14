"""Agora CLI and peer loop. Python 3.11+, Linux/macOS."""

import argparse
import asyncio
import fcntl
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from functools import partial
from pathlib import Path
from urllib.error import HTTPError

from board import Field
from harness import DEFAULT_TEAM, Harness, NAMES
from magpie import DEFAULT_TIMEOUT, ask


def identity(path):
    if path is None:
        return None
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def verify(path, expected, payload):
    """Only a user-supplied checker runs. The submission is plain stdin data."""
    if identity(path) != expected:
        raise RuntimeError("验收器内容已改变")
    try:
        result = subprocess.run([sys.executable, "-I", "-B", str(path.resolve())],
                                input=json.dumps(payload), text=True, capture_output=True, timeout=30)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("验收器运行超时") from exc
    if result.returncode not in (0, 1) or result.stderr or not result.stdout.strip():
        raise RuntimeError(f"验收器运行异常 {result.stderr[:300]}")
    return result.returncode == 0, result.stdout.strip()


async def commit(board, result, snapshot, meta, checker):
    """Interpret one action. References must predate the call, even on concurrent turns."""
    worker, seen = meta["worker"], meta["seen"]
    if isinstance(result, dict) and "read" in result and result.keys() <= {"read", "text"}:
        refs = result["read"]
        if not isinstance(refs, list) or not all(
            (type(r) is int and 0 <= r < seen) or (isinstance(r, str) and r in board.inputs)
            for r in refs
        ):
            raise ValueError("read 只能引用当前可见的条目编号或已导入的文件")
        meta["read"] = refs
        return "read"

    code = None
    if snapshot["compute"] and isinstance(result, dict) and "compute" in result:
        from compute import evaluate
        result = result.copy()
        code = result.pop("compute")
        # Reading into the model's context is independent of local data access.
        meta["compute_inputs"] = list(board.inputs)
        try:
            value = await asyncio.to_thread(
                evaluate, code, snapshot["goal"], board.inputs, field=board.values(seen))
        except ValueError as exc:
            if isinstance(code, str) and code.strip():
                meta["node"] = len(board.nodes)
                board.nodes.append({"by": worker, "compute": code, "text": str(exc), "failed": True})
            raise
        # A computed document goes through the same validation as a handwritten one.
        if isinstance(value, dict) and "files" in value and "text" in value:
            result.update(value)
        else:
            result["text"] = value

    i = board.publish(worker, result, seen)
    meta["node"] = i
    entry = board.nodes[i]
    if meta.get("result_id"):
        source = meta.get("intermediates", {}).get(str(meta["result_id"]))
        if source is not None:
            entry["source"] = source
        else:
            entry["compute"] = meta["tool_calls"][meta["result_id"]-1]["code"]
    elif code is not None:
        entry["compute"] = code
    action = "compute" if code is not None or meta.get("result_id") else "post"
    if checker:
        documents = board.documents(entry)
        if set(board.required) - documents.keys():
            return action
        payload = {"answer": entry["text"], "files": documents,
                   "goal": board.nodes[0]["text"], "inputs": board.inputs}
        passed, report = await asyncio.to_thread(verify, checker, board.checker, payload)
        if not passed and not entry.get("submit"):
            meta["diagnostic"] = report
            return action
        relation = "supports" if passed else "challenges"
        meta["report"] = len(board.nodes)
        board.nodes.append({"by": "check", "text": report, relation: [i]})
        if not passed:
            return "fail"
    elif not entry.get("submit"):
        return action
    if board.selected is None:
        board.selected = i
    return "pass" if checker else "candidate"


async def run(board, path, workers=None, budget=16, model=None, *, checker=None, tokens=None,
              compute=False, eager=False, intermediates=True, timeout=DEFAULT_TIMEOUT):
    """No task assignment. The event loop serializes appends, not model calls."""
    if workers is None:
        if model is None:
            workers = len(DEFAULT_TEAM)
        else:
            workers = len(model) if isinstance(model, (list, tuple)) else 2
    if timeout <= 0 or workers < 1 or budget < 1 or (tokens is not None and tokens < 1):
        raise ValueError("成员数、会话时限和预算必须为正")
    if board.answer:
        return board.answer
    if model is None:
        model = tuple(Harness(DEFAULT_TEAM[i % len(DEFAULT_TEAM)], board.inputs, timeout=timeout)
                      for i in range(workers))
    members = tuple(model) if isinstance(model, (list, tuple)) else (model,) * workers
    if len(members) != workers:
        raise ValueError("每个成员需要一个执行器")
    if identity(checker) != board.checker:
        raise ValueError("必须显式提供相同验收器")
    if compute and importlib.util.find_spec("py_mini_racer") is None:
        raise ValueError("--compute 需要安装 requirements-compute.txt")
    spent, failure = 0, None

    async def work(worker, opening=False):
        nonlocal budget, spent, failure
        model = members[worker - 1]
        while budget and not board.answer and failure is None and (tokens is None or spent < tokens):
            budget -= 1
            seen = len(board.nodes)
            snapshot = board.context(worker)
            snapshot["compute"] = compute
            start = time.monotonic()
            meta = {"worker": worker, "seen": seen, "sources": list(snapshot["sources"]),
                    "hints_seen": len(board.hint)}

            if isinstance(model, Harness):
                meta.update(harness=model.name, timeout_seconds=model.timeout)

            def observe(call_id, code, value):
                i = board.observe(worker, model.name, seen, call_id, code, value)
                meta.setdefault("intermediates", {})[str(call_id)] = i
                board.save(path)

            print(f"[{worker}] 看到 #{seen-1} …", file=sys.stderr, flush=True)
            try:
                if compute and isinstance(model, Harness):
                    values = board.values(seen)
                    if intermediates:
                        result, usage = await model.session(snapshot, values, observe)
                    else:
                        result, usage = await asyncio.to_thread(model, snapshot, values=values)
                else:
                    result, usage = await asyncio.to_thread(model, snapshot)
                spent += usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
                meta.update(usage)
                if meta.get("tool_calls"):
                    meta["compute_inputs"] = list(board.inputs)
                action = await commit(board, result, snapshot, meta, checker)
            except ValueError as exc:
                action = "invalid"
                meta["reason"] = str(exc)
            except subprocess.TimeoutExpired as exc:
                action = "timeout"
                meta["reason"] = str(exc)
                if tokens is not None:
                    failure = str(exc)
            except (OSError, RuntimeError, subprocess.SubprocessError, KeyError, TypeError, IndexError) as exc:
                if isinstance(exc, HTTPError):
                    exc.close()
                action = "error"
                failure = meta["reason"] = str(exc)
            meta["ms"] = round(1000 * (time.monotonic() - start))
            board.record(action, **meta)
            board.save(path)
            print(f'[{worker}] {action} {meta.get("reason", "")}', file=sys.stderr, flush=True)
            if opening and len(board.nodes) > 1:
                return

    # Private reads and local protocol errors give another worker nothing new to see.
    if not eager and workers > 1 and len(board.nodes) == 1:
        await work(1, opening=True)
    if budget and not board.answer and failure is None:
        await asyncio.gather(*(work(w) for w in range(1, workers + 1)))
    if failure is not None:
        raise RuntimeError(f"请求失败，进度已保存：{failure}")
    return board.answer


def show(board, history=False):
    for i, node in enumerate(board.nodes):
        tag = "*" if i == board.selected else " "
        line = node["text"].replace("\n", " ")[:90]
        if node.get("intermediate"):
            line = f'试算 #{node["call_id"]} · 未验收 · {line}'
        links = {k: v for k, v in node.items() if isinstance(v, list)}
        print(f'{tag}#{i} [{node["by"]}] {line}', links or "")
    if history:
        for e in board.events:
            stamp = time.strftime("%H:%M:%S", time.localtime(e["time"]))
            detail = next((e[k] for k in ("reason", "diagnostic", "read", "feedback", "note", "needs",
                                         "sources", "documents") if e.get(k)), "")
            backend = e.get("harness", "direct")
            calls = len(e.get("tool_calls", ()))
            print(f'{stamp} [{backend}/{e["worker"]}] #{e.get("node","-")} {e["action"]} '
                  f'工具 {calls} 次 '
                  f'{e.get("ms", "-")}ms {detail}')
    incoming = sum(e.get("input_tokens", 0) for e in board.events)
    outgoing = sum(e.get("output_tokens", 0) for e in board.events)
    incomplete = "（超时会话用量未知）" if any(e["action"] == "timeout" for e in board.events) else ""
    print(f"已记录 {len(board.events)} 次调用 · 输入 {incoming} / 输出 {outgoing} tokens{incomplete}")


def load_inputs(paths):
    inputs = {}
    for path in paths:
        if path.name in inputs:
            raise ValueError(f"输入文件重名：{path.name}")
        if not path.is_file():
            raise ValueError(f"需要普通 UTF-8 文件：{path}")
        inputs[path.name] = path.read_text(encoding="utf-8")
    return inputs


def main():
    parser = argparse.ArgumentParser(description="Agora · 新建、查看或继续一次协作")
    parser.add_argument("goal", nargs="?", help="新目标，省略时继续已有白板")
    parser.add_argument("-b", "--board", type=Path, default=Path("agora.json"))
    parser.add_argument("-j", "--workers", type=int, help="并发上限，默认混合三人；显式单一执行器默认 2")
    parser.add_argument("--eager", action="store_true", help="从第一轮起即并行，供独立探索和对照实验")
    parser.add_argument("-n", "--budget", type=int, default=16, help="本次最多启动的单 Agent 会话数")
    parser.add_argument("--harness", help="默认 pi,claude,codex，可指定单个或列表。direct 仅供旧实验对照")
    parser.add_argument("--timeout", "--session-timeout", type=int, default=DEFAULT_TIMEOUT,
                        help=f"每个会话的时限，单位秒（默认 {DEFAULT_TIMEOUT}）")
    parser.add_argument("-i", "--input", action="append", type=Path, default=[], help="导入文本，可重复")
    parser.add_argument("-o", "--out", type=Path, help="完成后导出到新目录")
    parser.add_argument("--require", action="append", default=[], help="必须交付的文件名，可重复")
    parser.add_argument("--check", type=Path, help="可信的独立 Python 验收器，续跑时需再次指定")
    parser.add_argument("--tokens", type=int, help="本轮累计到此用量后停止发新请求")
    parser.add_argument("--compute", action="store_true", help="开放 V8 纯计算")
    parser.add_argument("--no-intermediates", action="store_true", help="本次不将原生工具的中间值写入 Field")
    parser.add_argument("--continue", dest="resume", action="store_true", help="保留原候选并继续探索")
    parser.add_argument("--hint", help="启动或继续时追加提示")
    parser.add_argument("--status", action="store_true", help="查看依赖和用量")
    parser.add_argument("--log", action="store_true", help="查看依赖及事件历史")
    args = parser.parse_args()
    names = tuple(s.strip() for s in args.harness.split(",")) if args.harness is not None else ()
    if names != ("direct",) and any(name not in NAMES for name in names):
        parser.error("可选 pi、claude、codex，direct 只能单独使用")
    if args.workers is None and names:
        args.workers = len(names) if len(names) > 1 else 2
    if len(names) > 1 and args.workers != len(names):
        parser.error("-j 必须与 --harness 列表长度一致")
    path = args.board
    if args.status or args.log:
        if args.goal or args.input or args.hint or args.out or args.require or args.resume:
            parser.error("查看状态时不能同时修改或导出")
        show(Field.load(path), args.log)
        return
    if args.out and args.out.exists():
        parser.error("输出目录已存在，请指定新目录")
    if any(n is not None and n < 1 for n in (args.workers,args.budget,args.tokens,args.timeout)):
        parser.error("成员数、会话时限和预算必须为正")
    if not args.goal and (args.input or args.require):
        parser.error("输入和交付文件名只在新建任务时指定，续跑使用快照")
    if not args.goal and not path.is_file():
        parser.error("没有可继续的白板，请输入目标")

    # A stable lock inode protects the whole session across atomic JSON replacements.
    with path.with_name(path.name + ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("白板正在运行，可用 --status 查看进度")
        if args.goal:
            if path.exists():
                parser.error("白板已存在，请用 -b 指定新文件，或省略目标继续")
            board = Field.create(args.goal, load_inputs(args.input), args.require, identity(args.check))
        else:
            board = Field.load(path)
        if args.hint or args.resume:
            board.selected = None
        if args.hint:
            board.hint.append(args.hint)
        if (not board.answer or args.check) and identity(args.check) != board.checker:
            parser.error("验收器不匹配，续跑需显式提供原 --check 文件")
        if args.goal or args.hint or args.resume:
            board.save(path)
        models = tuple(partial(ask, timeout=args.timeout) if n=="direct" else
                       Harness(n, board.inputs, timeout=args.timeout) for n in names)
        model = models[0] if len(models)==1 else models or None
        answer = asyncio.run(run(board, path, args.workers, args.budget, model,
                                 checker=args.check, tokens=args.tokens, compute=args.compute, eager=args.eager,
                                 intermediates=not args.no_intermediates, timeout=args.timeout))
        if not answer:
            sys.exit("预算已用完，进度已保存。续跑时省略目标，保留 -b、--check 和 --compute 等运行参数。")
        if args.out:
            board.export(args.out)
        print(f"#{board.selected} " + ("验收通过" if board.checker else "未独立验收的候选"), file=sys.stderr)
        print(answer)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError) as error:
        sys.exit(f"Agora: {error}")
