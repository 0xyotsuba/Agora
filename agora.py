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

from board import Field, with_value
from compute import COMPUTE_SECONDS, MAX_RESULT_CHARS
from harness import DEFAULT_TEAM, NAMES, Harness
from magpie import DEFAULT_TIMEOUT, ask

DEFAULT_BUDGET = 64


def default_roster(workers):
    return tuple(DEFAULT_TEAM[i % len(DEFAULT_TEAM)] for i in range(workers))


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
                                input=json.dumps(payload), text=True, capture_output=True, timeout=30, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("验收器运行超时") from exc
    if result.returncode not in (0, 1) or result.stderr or not result.stdout.strip():
        raise RuntimeError(f"验收器运行异常 {result.stderr[:300]}")
    return result.returncode == 0, result.stdout.strip()


async def commit(board, result, snapshot, meta, checker):
    """Only the opening view and updates actually returned by tools can be cited."""
    worker, seen = meta["worker"], meta.get("seen_after", meta["seen"])
    if meta.get("invalid_result"):
        raise ValueError(meta["invalid_result"])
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
                evaluate, code, snapshot["goal"], board.inputs, field=board.values(seen),
                **snapshot.get("compute_limits", {}))
        except ValueError as exc:
            if isinstance(code, str) and code.strip():
                meta["node"] = len(board.nodes)
                board.nodes.append({"by": worker, "compute": code, "text": str(exc), "failed": True})
            raise
        # A computed document goes through the same validation as a handwritten one.
        result = with_value(result, value)

    # Quarantine unseen ids before resolving files. The checker judges the
    # remaining submission independently, including any negative evidence.
    rejected = {}
    submitted = checker and isinstance(result, dict) and result.get("submit") is True
    entry, documents = board.prepare(worker, result, seen, rejected=rejected if submitted else None)
    if rejected:
        meta["rejected_links"] = rejected
    if "harness" in meta:
        entry["harness"] = meta["harness"]
    if "restored_result_id" in meta:
        if "restored_source" in meta:
            entry["source"] = meta["restored_source"]
        else:
            entry["compute"] = meta.pop("restored_code")
    elif meta.get("result_id"):
        source = meta.get("intermediates", {}).get(str(meta["result_id"]))
        if source is not None:
            entry["source"] = source
        else:
            entry["compute"] = meta["tool_calls"][meta["result_id"]-1]["code"]
    elif code is not None:
        entry["compute"] = code
    action = "compute" if code is not None or meta.get("result_id") or meta.get("restored_result_id") else "post"
    checked = checker is not None and set(board.required) <= documents.keys()
    if checked:
        payload = {"answer": entry["text"], "files": documents,
                   "goal": board.nodes[0]["text"], "inputs": board.inputs}
        try:
            passed, report = await asyncio.to_thread(verify, checker, board.checker, payload)
        except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as exc:
            # Preserve the attempt for diagnosis, outside the visible knowledge graph.
            meta["unchecked"] = entry
            raise RuntimeError(f"验收未完成：{exc}") from exc

    # No await below: the draft, verdict, and selection become visible together.
    i = meta["node"] = len(board.nodes)
    board.nodes.append(entry)
    if checked:
        if not passed and not entry.get("submit"):
            # The checker tested this as a possible delivery, not the truth of a claim.
            entry["check"] = {"accepted": False, "text": report}
            return action
        relation = "supports" if passed else "challenges"
        meta["report"] = len(board.nodes)
        board.nodes.append({"by": "check", "text": report, relation: [i]})
        if not passed:
            return "fail"
    elif checker or not entry.get("submit"):
        return action
    if board.selected is None:
        board.selected = i
    return "pass" if checker else "candidate"


async def run(board, path, workers=None, budget=DEFAULT_BUDGET, model=None, *, checker=None, tokens=None,
              compute=False, eager=False, intermediates=True, timeout=DEFAULT_TIMEOUT,
              keep_alive=False, full_context=False, drain=False, live_field=False,
              compute_timeout=COMPUTE_SECONDS, result_chars=MAX_RESULT_CHARS):
    """No task assignment. The event loop serializes appends, not model calls."""
    if workers is None:
        if model is None:
            workers = len(DEFAULT_TEAM)
        else:
            workers = len(model) if isinstance(model, (list, tuple)) else 2
    if timeout <= 0 or workers < 1 or budget < 1 or (tokens is not None and tokens < 1):
        raise ValueError("成员数、会话时限和预算必须为正")
    limits = {"timeout": compute_timeout, "max_chars": result_chars}
    if any(type(n) is not int or n < 1 for n in limits.values()):
        raise ValueError("计算时限和结果字符上限必须是正整数")
    budget_limit = budget
    if board.answer:
        return board.answer
    if model is None:
        model = tuple(Harness(name, board.inputs, timeout=timeout) for name in default_roster(workers))
    members = tuple(model) if isinstance(model, (list, tuple)) else (model,) * workers
    if workers > len(members):
        raise ValueError("并发上限不能超过显式名单的成员数")
    slots = asyncio.Semaphore(workers)
    if identity(checker) != board.checker:
        raise ValueError("必须显式提供相同验收器")
    if compute and importlib.util.find_spec("py_mini_racer") is None:
        raise ValueError("--compute 需要安装 requirements-compute.txt")
    if live_field and (not compute or not all(isinstance(actor, Harness) for actor in members)):
        raise ValueError("轮内更新需要原生 CLI 和 --compute")
    if full_context and not keep_alive:
        raise ValueError("完整上下文对照仅用于常驻会话")
    sessions = {}
    if keep_alive:
        from native import NativeSession
        if not all(isinstance(actor, Harness) for actor in members):
            raise ValueError("常驻模式需要原生 harness")
        sessions = {i:NativeSession(actor) for i,actor in enumerate(members,1)}
    spent, failure = 0, None
    retired = {}
    inflight = {}

    def cost(usage):
        return usage.get("input_tokens", 0) + usage.get("output_tokens", 0)

    def can_start():
        if not budget or board.answer or failure is not None:
            return False
        return tokens is None or spent + sum(map(cost, inflight.values())) < tokens

    async def contribute(worker):
        nonlocal budget, spent, failure
        model = members[worker - 1]
        session = sessions.get(worker)
        async with slots:
            # Waiting for capacity must not reserve budget or freeze a stale view.
            if not can_start():
                return None
            budget -= 1
            seen = len(board.nodes)
            snapshot = board.context(worker, harness=getattr(model, "name", "direct"),
                                     since=session.seen if session and not full_context else 0,
                                     local_nodes=session.local_nodes if session else None)
            if session and session.positions:
                snapshot["prior_calls"] = len(session.positions)
            snapshot["compute"] = compute
            start = time.monotonic()
            meta = {"worker": worker, "seen": seen, "sources": list(snapshot["sources"]),
                    "hints_seen": len(board.hint), "budget_limit": budget_limit,
                    "attempt": budget_limit - budget}
            if compute:
                meta["compute_limits"] = limits
                if (compute_timeout, result_chars) != (COMPUTE_SECONDS, MAX_RESULT_CHARS):
                    snapshot["compute_limits"] = limits.copy()

            if isinstance(model, Harness):
                meta.update(harness=model.name, timeout_seconds=model.timeout)
                if compute and model.reuse_results:
                    meta["reuse_results"] = True

            if workers < len(members):
                meta["concurrency_limit"] = workers
            if live_field:
                meta["live_field"] = True
            cursor = seen
            offered = set()
            local_nodes = session.local_nodes if session else {}

            def refresh():
                # Preparing a preview does not make it part of the worker's view.
                nonlocal cursor
                end = len(board.nodes)
                if not any(board.nodes[i]["by"] != worker for i in range(cursor, end)):
                    return None
                view = board.preview(range(cursor, end), worker=worker,
                                     local_nodes=None if full_context else local_nodes)
                batch = {"field": view, "values": board.values(end, since=cursor)}
                offered.add(end)
                cursor = end
                return batch

            def observe(call_id, code, value, error=None, *, seen_after=None, local_id=None, used=()):
                before = meta.get("seen_after", meta["seen"])
                if seen_after is not None:
                    if type(seen_after) is not int or seen_after not in offered or seen_after <= before:
                        raise RuntimeError("工具返回的 Field 范围无效")
                    meta["seen_after"] = seen_after
                if intermediates:
                    # These are local tool receipts, never model-supplied public citations.
                    refs = [local_nodes[j] for j in dict.fromkeys(used)]
                    i = board.observe(worker, model.name, before, call_id, code, value, error, uses=refs)
                    if error is None:
                        local_nodes[local_id or snapshot.get("prior_calls", 0) + call_id] = i
                    key = "intermediates" if error is None else "failed_calls"
                    meta.setdefault(key, {})[str(call_id)] = i
                    board.save(path)

            print(f"[{worker}] 看到 #{seen-1} …", file=sys.stderr, flush=True)
            reported = {}
            committing = False
            try:
                if isinstance(model, Harness):
                    values = board.values(seen, since=session.seen if session else 0) if compute else {}
                    publish = observe if compute and (intermediates or live_field) else None
                    options = {"refresh": refresh} if live_field else {}
                    call = (session.session(snapshot, values, publish, seen, reported, **options) if session else
                            model.session(snapshot, values, publish, reported, **options))
                    task = asyncio.create_task(call)
                    inflight[task] = reported
                    try:
                        result, usage = await task
                        if session and "seen_after" in meta:
                            session.seen = meta["seen_after"]
                    finally:
                        del inflight[task]
                else:
                    result, usage = await asyncio.to_thread(model, snapshot)
                meta.update(usage)
                for key in ("input_tokens", "output_tokens"):
                    if type(meta.get(key)) is not int or meta[key] < 0:
                        meta.pop(key, None)
                        meta["usage_unknown"] = True
                spent += cost(meta)
                if tokens is not None and meta.get("usage_unknown"):
                    failure = "本次调用用量不完整"
                if meta.get("tool_calls"):
                    meta["compute_inputs"] = list(board.inputs)
                committing = True
                action = await commit(board, result, snapshot, meta, checker)
                if action == "pass" and not drain:
                    for task in inflight:
                        if not task.cancelling():
                            task.cancel()
            except asyncio.CancelledError:
                if asyncio.current_task().cancelling() or not board.answer:
                    raise
                action = "cancelled"
                meta["reason"] = "已有答案通过外部验收"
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
                meta["reason"] = str(exc)
                if committing or tokens is not None:
                    failure = str(exc)
                else:
                    retired[worker] = str(exc)
            if not committing and action in ("timeout","cancelled","error","invalid"):
                meta.update(reported, usage_unknown=True)
                if tokens is not None and failure is None:
                    failure = "本次调用用量不完整"
            meta["ms"] = round(1000 * (time.monotonic() - start))
            board.record(action, **meta)
            board.save(path)
            print(f'[{worker}] {action} {meta.get("reason", "")}', file=sys.stderr, flush=True)
            return action in ("read", "invalid") or ("node" in meta and "check" in board.nodes[meta["node"]])

    async def work(worker, opening=False):
        followed_up = False
        while can_start() and worker not in retired:
            retry = await contribute(worker)
            if opening:
                if followed_up or not retry:
                    return
                followed_up = True
            elif workers < len(members):
                # A synchronous completion must also yield to queued members.
                await asyncio.sleep(0)

    # Allow one ordinary follow-up for a read or a delivery problem, within the same budget.
    try:
        order = list(range(1, len(members) + 1))
        if not eager and len(members) > 1 and len(board.nodes) == 1:
            await work(1, opening=True)
            order.append(order.pop(0))
        if can_start():
            await asyncio.gather(*(work(w) for w in order if w not in retired))
    finally:
        for session in sessions.values():
            await session.close()
    if not board.answer and (failure is not None or retired):
        if failure is None:
            failure = "; ".join(f"#{w} {reason}" for w,reason in retired.items())
        raise RuntimeError(f"请求失败，进度已保存：{failure}")
    return board.answer


def show(board, history=False):
    for i, node in enumerate(board.nodes):
        tag = "*" if i == board.selected else " "
        line = node["text"].replace("\n", " ")[:90]
        if node.get("intermediate"):
            line = f'试算 #{node["call_id"]} · 未验收 · {line}'
        elif node.get("failed"):
            line = f'试算失败 · {line}'
        links = {k: v for k, v in node.items() if isinstance(v, list)}
        print(f'{tag}#{i} [{node["by"]}] {line}', links or "")
    if history:
        for e in board.events:
            stamp = time.strftime("%H:%M:%S", time.localtime(e["time"]))
            detail = next((e[k] for k in ("reason", "diagnostic", "read", "feedback", "note", "needs",
                                         "sources", "documents") if e.get(k)), "")
            if "node" in e and "check" in board.nodes[e["node"]]:
                detail = board.nodes[e["node"]]["check"]["text"]
            backend = e.get("harness", "direct")
            calls = len(e.get("tool_calls", ())) or len(e.get("intermediates", {})) + len(e.get("failed_calls", {}))
            missing = "用量不完整 " if e.get("usage_unknown") else ""
            updates = ""
            if "seen_after" in e:
                updates = f'本轮新增可见 #{e["seen"]}–#{e["seen_after"]-1} '
                if e.get("tool_calls"):
                    size = sum(c.get("update_bytes", 0) for c in e["tool_calls"])
                    updates += f"更新 {size} 字节 "
            print(f'{stamp} [{backend}/{e["worker"]}] #{e.get("node","-")} {e["action"]} '
                  f'工具 {calls} 次 {updates}{missing}'
                  f'{e.get("ms", "-")}ms {detail}')
    incoming = sum(e.get("input_tokens", 0) for e in board.events)
    outgoing = sum(e.get("output_tokens", 0) for e in board.events)
    unknown = sum(e.get("usage_unknown",e["action"]=="timeout") for e in board.events)
    incomplete = f"（{unknown} 次调用用量不完整）" if unknown else ""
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
    parser.add_argument("-j", "--workers", type=int, help="并发上限，显式名单可使用更少的并发位。默认混合三人，单一执行器默认 2")
    parser.add_argument("--eager", action="store_true", help="从第一轮起即并行，供独立探索和对照实验")
    parser.add_argument("-n", "--budget", type=int, default=DEFAULT_BUDGET,
                        help=f"本次最多发起的贡献轮数，常驻模式也按轮计数（默认 {DEFAULT_BUDGET}）")
    parser.add_argument("--harness", help="默认 pi,claude,codex，可指定单个或列表。direct 仅供旧实验对照")
    parser.add_argument("--timeout", "--session-timeout", type=int, default=DEFAULT_TIMEOUT,
                        help=f"每名成员每轮的时限，单位秒（默认 {DEFAULT_TIMEOUT}）")
    parser.add_argument("-i", "--input", action="append", type=Path, default=[], help="导入文本，可重复")
    parser.add_argument("-o", "--out", type=Path, help="完成后导出到新目录")
    parser.add_argument("--require", action="append", default=[], help="必须交付的文件名，可重复")
    parser.add_argument("--check", type=Path, help="可信的独立 Python 验收器，续跑时需再次指定")
    parser.add_argument("--tokens", type=int, help="本轮累计到此用量后停止发新请求")
    parser.add_argument("--compute", action="store_true", help="开放 V8 纯计算")
    parser.add_argument("--compute-timeout", type=int, default=COMPUTE_SECONDS,
                        help=f"单次 V8 计算时限，单位秒（默认 {COMPUTE_SECONDS}）")
    parser.add_argument("--result-chars", type=int, default=MAX_RESULT_CHARS,
                        help=f"单次计算返回 JSON 的字符上限（默认 {MAX_RESULT_CHARS}）")
    parser.add_argument("--reuse-results", action="store_true",
                        help="允许原生计算工具按编号加载当前成员的试算值，需 --compute")
    parser.add_argument("--no-intermediates", action="store_true", help="本次不将原生工具的中间值写入 Field")
    parser.add_argument("--drain", action="store_true", help="通过验收后仍等待其他在途 CLI 完成，供对照")
    parser.add_argument("--live-field", action="store_true", help="在计算工具返回时附带同伴新增的 Field 记录，需 --compute")
    parser.add_argument("--keep-alive", action="store_true", help="本次运行中每个成员复用独立的原生 CLI 会话")
    parser.add_argument("--full-context", action="store_true", help="常驻会话每次重发全部快照，用于对照")
    parser.add_argument("--continue", dest="resume", action="store_true", help="保留原候选并继续探索")
    parser.add_argument("--hint", help="启动或继续时追加提示")
    parser.add_argument("--status", action="store_true", help="查看依赖和用量")
    parser.add_argument("--log", action="store_true", help="查看依赖及事件历史")
    args = parser.parse_args()
    names = tuple(s.strip() for s in args.harness.split(",")) if args.harness is not None else ()
    if names != ("direct",) and any(name not in NAMES for name in names):
        parser.error("可选 pi、claude、codex，direct 只能单独使用")
    if args.keep_alive and "direct" in names:
        parser.error("--keep-alive 需要原生 CLI")
    if min(args.compute_timeout,args.result_chars)<1:
        parser.error("计算时限和结果字符上限必须为正")
    if (args.live_field or args.reuse_results) and (not args.compute or "direct" in names):
        parser.error("--live-field 和 --reuse-results 需要原生 CLI 和 --compute")
    if args.full_context and not args.keep_alive:
        parser.error("--full-context 仅用于 --keep-alive")
    if args.workers is None and names:
        args.workers = len(names) if len(names) > 1 else 2
    if len(names) > 1 and args.workers > len(names):
        parser.error("-j 不能超过 --harness 名单的成员数")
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
        if not names:
            names = default_roster(args.workers or len(DEFAULT_TEAM))
        models = tuple(partial(ask, timeout=args.timeout) if n=="direct" else
                       Harness(n, board.inputs, timeout=args.timeout, reuse_results=args.reuse_results)
                       for n in names)
        model = models[0] if len(models)==1 else models
        answer = asyncio.run(run(board, path, args.workers, args.budget, model,
                                 checker=args.check, tokens=args.tokens, compute=args.compute, eager=args.eager,
                                 intermediates=not args.no_intermediates, timeout=args.timeout,
                                 keep_alive=args.keep_alive, full_context=args.full_context, drain=args.drain,
                                 live_field=args.live_field, compute_timeout=args.compute_timeout,
                                 result_chars=args.result_chars))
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
