"""The shared board. All state transitions happen here, without model or network I/O."""

import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile


def text(value):
    return isinstance(value, str) and value.strip() not in ("", "...", "…", "……")


def check_names(names):
    for name in names:
        if (not text(name) or Path(name).name != name or name.startswith(".")
                or not name.isprintable() or "\\" in name or len(name.encode()) > 255
                or not name.endswith((".md", ".txt", ".csv", ".json"))
                or name.casefold() == "answer.md"):
            raise ValueError("仅接受普通 md/txt/csv/json 文件名，answer.md 保留")


def check_files(files):
    if not isinstance(files, dict) or not all(text(body) for body in files.values()):
        raise ValueError("files 必须是文件名到完整正文的映射，不允许空白或省略号")
    check_names(files)
    for name, body in files.items():
        if name.endswith(".json"):
            json.loads(body)


LINKS = ("uses", "supports", "challenges", "revises")
PREVIEW = 1800


def decode_reply(raw, *, checked=False, diagnostics=None):
    """Unwrapped data can be checked, but only a protocol action may self-submit."""
    try:
        obj = json.loads(raw)
    except ValueError:
        # Only an independent checker may accept a separate answer paragraph.
        # Never recover executable actions, files, or a choice among JSON objects.
        if checked:
            try:
                obj, end = json.JSONDecoder().raw_decode(raw)
            except ValueError:
                return {"text": raw}
            tail = raw[end:].lstrip(" \t").replace("\r\n","\n")
            if (isinstance(obj, dict) and obj.get("submit") is True
                    and len(obj.keys() & {"text", "result_id"}) == 1
                    and obj.keys() <= {"submit", "text", "result_id", *LINKS} and tail.startswith("\n\n")
                    and not tail.lstrip().startswith(("{","[","```"))):
                if diagnostics is not None:
                    diagnostics["extra_paragraph"] = True
                return obj
        return {"text": raw}
    if isinstance(obj, dict):
        if obj.keys() == {"agora"}:
            return obj["agora"]
        # Backward compatible with unambiguous v1 actions. A business object
        # containing 'text' alongside domain fields remains an entire payload.
        controls = {"text", "files", "submit", "compute", "result_id", "read"}
        if not controls.isdisjoint(obj) and obj.keys() <= controls.union(LINKS):
            return obj
    return {"text": raw}


def with_value(action, value):
    """Resolve a calculation as data. Only the outer message controls the action."""
    # A tool may have echoed the exact outer submission around its payload.
    # Extract only text. Never merge controls from a computed value.
    if (isinstance(value, dict) and "text" in value and value.get("submit") is True
            and action.get("submit") is True and action.keys() <= {"submit", *LINKS}
            and value == {**action, "text": value["text"]}):
        return {**action, "text": value["text"]}
    if isinstance(value, dict) and "text" in value and ("files" in value or len(value) == 1):
        if value.keys() - {"text", "files", "submit"}:
            raise ValueError("计算结果只能提供 text 和 files，关联请写在外层")
        return {**action, "text": value["text"], "files": value.get("files", action.get("files", {}))}
    if not isinstance(value, (str,dict,list)):
        value = json.dumps(value, allow_nan=False)
    return {**action, "text": value}


@dataclass
class Field:
    """Entries are immutable. Their positions are stable identifiers, #0 is the goal."""

    nodes: list[dict]
    hint: list[str] = field(default_factory=list)
    inputs: dict[str, str] = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    required: list[str] = field(default_factory=list)
    checker: dict | None = None
    selected: int | None = None

    @classmethod
    def create(cls, goal, inputs=None, required=(), checker=None):
        if not text(goal):
            raise ValueError("目标不能为空")
        check_names(required)
        return cls([{"by": "user", "text": goal}], inputs=inputs or {},
                   required=list(required), checker=checker)

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text(encoding="utf-8"))
        if "intent" in data["nodes"][0]:
            return cls.import_board(data)
        return cls(**data)

    @classmethod
    def import_board(cls, data):
        """Keep old ids and audit events. Import prior answers as unverified candidates."""
        old = data["nodes"]
        space = cls.create(old[0]["intent"], data.get("inputs"), data.get("required", []))
        space.hint = data.get("hint", [])
        space.events = data.get("events", [])
        for entry in old[1:]:
            space.nodes.append({"by": "legacy", "text": entry["intent"]})
        for i, entry in enumerate(old):
            body = entry.get("fact") or entry.get("draft")
            if body:
                deps = entry.get("needs", [j for j, n in enumerate(old) if n.get("parent") == i])
                post = {"by": entry.get("author", "legacy"), "text": body,
                        "uses": [i, *deps], "files": entry.get("files", {})}
                if "reviewer" in entry:
                    post["legacy_reviewer"] = entry["reviewer"]
                space.nodes.append(post)
            if "feedback" in entry:
                space.nodes.append({"by": "legacy", "text": entry["feedback"], "uses": [i]})
        if "fact" in old[0]:
            docs = {k: v for n in old for k, v in n.get("files", {}).items()}
            space.selected = len(space.nodes)
            space.nodes.append({"by": "legacy", "text": old[0]["fact"], "files": docs,
                                "submit": True})
        return space

    def save(self, path):
        payload = json.dumps(vars(self), ensure_ascii=False, indent=2, allow_nan=False)
        staged = None
        try:
            with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as tmp:
                staged = Path(tmp.name)
                tmp.write(payload)
                tmp.write("\n")
            staged.replace(path)
        except BaseException:
            if staged is not None:
                staged.unlink(missing_ok=True)
            raise

    @property
    def answer(self):
        return self.nodes[self.selected]["text"] if self.selected is not None else None

    def record(self, action, **details):
        self.events.append({"time": round(time.time(), 3), "action": action, **details})

    def observe(self, worker, harness, seen, call_id, code, value, error=None, *, uses=()):
        """Completed calculations and failures are observations, never actions."""
        node = {"by": worker, "compute": code, "harness": harness, "seen": seen,
                    "call_id": call_id, "time": round(time.time(), 3)}
        if uses:
            node["uses"] = list(uses)
        if error is None:
            node.update(intermediate=True, text=json.dumps(
                value, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
        else:
            node.update(failed=True, text=str(error))
        self.nodes.append(node)
        return len(self.nodes) - 1

    def values(self, seen, *, since=0):
        """Only completed values in the half-open snapshot interval [since, seen)."""
        return {str(i): json.loads(n["text"])
                for i, n in enumerate(self.nodes[since:seen], since) if n.get("intermediate")}

    def context(self, worker, *, since=0, harness=None, local_nodes=None):
        """A snapshot, including the worker's last requested inputs and any local error."""
        def mine(e):
            return e.get("worker") == worker and (harness is None or e.get("harness","direct") == harness)
        last = next((e for e in reversed(self.events) if mine(e)), {})
        small = list(self.inputs) if sum(map(len, self.inputs.values())) <= PREVIEW else []
        focus = next((e["read"] for e in reversed(self.events)
                      if mine(e) and "read" in e), small)
        start = max(1, since)
        indices = list(range(start, len(self.nodes)))
        if since and last.get("action") == "read":
            indices = sorted(set(indices).union(i for i in focus if type(i) is int and 0 < i < start))
        view = self.preview(indices, focus, worker=worker, local_nodes=local_nodes if since else None)
        task = {"agent": worker, "goal": self.nodes[0]["text"], "hint": self.hint,
                "field": view, "required": self.required, "checked": bool(self.checker),
                "available": {name: len(body) for name, body in self.inputs.items()},
                "sources": {k: self.inputs[k] for k in focus if isinstance(k, str)}}
        if since:
            task["since"] = since
            if last.get("action") != "read":
                task["sources"] = {}
        if last.get("action") == "read":
            task["read"] = last["read"]
        if last.get("action") == "invalid":
            task["error"] = last["reason"]
        if "diagnostic" in last:
            task["check"] = last["diagnostic"]  # legacy event-only diagnostics
        elif harness is None and "node" in last and "check" in self.nodes[last["node"]]:
            # Preserve the unscoped Python API. Worker views already include the verdict.
            task["check"] = self.nodes[last["node"]]["check"]["text"]
        return copy.deepcopy(task)

    def preview(self, indices, focus=(), *, worker=None, local_nodes=None):
        """Elide a value only if this dialogue received it and can still address it."""
        known = {node: key for key, node in (local_nodes or {}).items()}
        view = []
        for i in indices:
            entry = self.nodes[i]
            item = {"id": i, **entry}
            if entry.get("intermediate") or entry.get("failed"):
                item = {k:item[k] for k in ("id","by","harness","intermediate","failed","text","compute","uses")
                        if k in item}
            if i not in focus and i in known and item.get("intermediate") and item["by"] == worker:
                item.pop("text")
                item.pop("compute", None)
                item["result_id"] = known[i]
            elif i not in focus:
                if item.get("check") and len(item["check"]["text"]) > PREVIEW:
                    item["check"] = {**item["check"], "text": item["check"]["text"][:PREVIEW-8] + "… [read]"}
                if item.get("files"):
                    item["files"] = list(item["files"])
                if "compute" in item:
                    item["compute"] = True
                if item.get("intermediate") and len(item["text"]) > 180:
                    item["text"] = item["text"][:180] + "… [read]"
                elif len(item["text"]) > PREVIEW:
                    item["text"] = item["text"][:900] + "… [read] …" + item["text"][-600:]
            view.append(item)
        return view

    def documents(self, entry):
        """A descendant can resolve a conflict. Sibling order never resolves one."""
        documents = dict(entry.get("files", {}))
        ancestors = set()
        todo = list(entry.get("uses", []))
        while todo:
            j = todo.pop()
            if j not in ancestors:
                ancestors.add(j)
                todo.extend(self.nodes[j].get("uses", []))
        # A uses edge always points backwards. Propagate overrides down every
        # ancestry path before considering older versions of a file.
        overridden = {}
        for j in sorted(ancestors, reverse=True):
            node = self.nodes[j]
            newer = overridden.pop(j, set())
            for name, body in node.get("files", {}).items():
                if name in newer or name in entry.get("files", {}):
                    continue
                if name in documents and documents[name] != body:
                    raise ValueError(f"文件冲突 {name}，请在 files 中给出合并版本或只引用一个来源")
                documents[name] = body
            newer.update(node.get("files", {}))
            for parent in node.get("uses", []):
                overridden.setdefault(parent,set()).update(newer)
        return documents

    def prepare(self, worker, action, seen, *, rejected=None):
        """Validate a draft and resolve its files without mutating public state."""
        if not isinstance(action, dict) or not action:
            raise ValueError("需要 JSON 对象")
        if action.keys() - {"text", "files", "submit", *LINKS}:
            extra = action.keys() - {"text", "files", "submit", *LINKS}
            raise ValueError(f"未知字段 {sorted(extra)}，请使用 text、files、submit 和关联字段")
        entry = {"by": worker}
        body = action.get("text")
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        if not text(body):
            raise ValueError("text 需要完整内容，不能使用省略号占位")
        entry["text"] = body.strip()
        for relation in LINKS:
            refs = action.get(relation, [])
            if not isinstance(refs, list) or any(type(j) is not int or j < 0 for j in refs):
                raise ValueError(f"{relation} 只能引用已看到的编号")
            if unseen := [j for j in refs if j >= seen]:
                if rejected is None:
                    raise ValueError(f"{relation} 只能引用已看到的编号")
                rejected[relation] = unseen
                refs = [j for j in refs if j < seen]
            if refs:
                entry[relation] = list(dict.fromkeys(refs))
        files = action.get("files", {})
        check_files(files)
        if files:
            entry["files"] = files.copy()
        if type(action.get("submit", False)) is not bool:
            raise ValueError("submit 必须为布尔值")
        documents = self.documents(entry)
        if action.get("submit"):
            missing = set(self.required) - documents.keys()
            if missing:
                raise ValueError(f"提交缺少文件 {sorted(missing)}")
            entry["submit"] = True
        return entry, documents

    def publish(self, worker, action, seen):
        entry, _ = self.prepare(worker, action, seen)
        self.nodes.append(entry)
        return len(self.nodes)-1

    def export(self, directory):
        if not self.answer:
            raise ValueError("没有选定的候选答案")
        documents = self.documents(self.nodes[self.selected])
        check_files(documents)
        documents["answer.md"] = self.answer
        directory.mkdir(parents=True, exist_ok=False)
        for name, body in documents.items():
            with (directory / name).open("x", encoding="utf-8") as f:
                f.write(body)
