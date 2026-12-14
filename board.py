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
        with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as f:
            json.dump(vars(self), f, ensure_ascii=False, indent=2)
            f.write("\n")
        Path(f.name).replace(path)

    @property
    def answer(self):
        return self.nodes[self.selected]["text"] if self.selected is not None else None

    def record(self, action, **details):
        self.events.append({"time": round(time.time(), 3), "action": action, **details})

    def observe(self, worker, harness, seen, call_id, code, value):
        """A completed calculation is data, never an agent action or a verdict."""
        body = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        self.nodes.append(dict(by=worker, intermediate=True, text=body, compute=code,
                               harness=harness, seen=seen, call_id=call_id,
                               time=round(time.time(), 3)))
        return len(self.nodes) - 1

    def values(self, seen):
        """The calculator receives exact values from the same snapshot as the model."""
        return {str(i): json.loads(n["text"]) for i, n in enumerate(self.nodes[:seen])
                if n.get("intermediate")}

    def context(self, worker):
        """A snapshot, including the worker's last requested inputs and any local error."""
        last = next((e for e in reversed(self.events) if e.get("worker") == worker), {})
        small = list(self.inputs) if sum(map(len, self.inputs.values())) <= PREVIEW else []
        focus = next((e["read"] for e in reversed(self.events)
                      if e.get("worker") == worker and "read" in e), small)
        view = []
        for i, entry in enumerate(self.nodes[1:], 1):
            item = {"id": i, **entry}
            if entry.get("intermediate"):
                item = {k:item[k] for k in ("id", "by", "intermediate", "text", "compute")}
            if i not in focus:
                if item.get("files"):
                    item["files"] = list(item["files"])
                if "compute" in item:
                    item["compute"] = True
                if item.get("intermediate") and len(item["text"]) > 180:
                    item["text"] = item["text"][:180] + "… [read]"
                elif len(item["text"]) > PREVIEW:
                    item["text"] = item["text"][:900] + "… [read] …" + item["text"][-600:]
            view.append(item)
        task = {"agent": worker, "goal": self.nodes[0]["text"], "hint": self.hint,
                "field": view, "required": self.required, "checked": bool(self.checker),
                "available": {name: len(body) for name, body in self.inputs.items()},
                "sources": {k: self.inputs[k] for k in focus if isinstance(k, str)}}
        if last.get("action") == "invalid":
            task["error"] = last["reason"]
        if "diagnostic" in last:
            task["check"] = last["diagnostic"]
        return copy.deepcopy(task)

    def documents(self, entry):
        """Only explicit uses edges carry files. A revision may replace a name."""
        documents = {}
        seen = set()
        todo = list(entry.get("uses", []))
        while todo:
            j = todo.pop()
            if j not in seen:
                seen.add(j)
                todo.extend(self.nodes[j].get("uses", []))
        for j in sorted(seen):
            documents.update(self.nodes[j].get("files", {}))
        documents.update(entry.get("files", {}))
        return documents

    def publish(self, worker, action, seen):
        """Validate references against the snapshot that produced the action."""
        if not isinstance(action, dict) or not action:
            raise ValueError("需要 JSON 对象")
        if action.keys() - {"text", "files", "submit", *LINKS}:
            extra = action.keys() - {"text", "files", "submit", *LINKS}
            raise ValueError(f"未知字段 {sorted(extra)}，请使用 text、files、submit 和关联字段")
        entry = {"by": worker}
        body = action.get("text")
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
        if not text(body):
            raise ValueError("text 需要完整内容，不能使用省略号占位")
        entry["text"] = body.strip()
        for relation in LINKS:
            refs = action.get(relation, [])
            if not isinstance(refs, list) or any(type(j) is not int or not 0 <= j < seen for j in refs):
                raise ValueError(f"{relation} 只能引用已看到的编号")
            if refs:
                entry[relation] = list(dict.fromkeys(refs))
        files = action.get("files", {})
        check_files(files)
        if files:
            entry["files"] = files.copy()
        if type(action.get("submit", False)) is not bool:
            raise ValueError("submit 必须为布尔值")
        if action.get("submit"):
            missing = set(self.required) - self.documents(entry).keys()
            if missing:
                raise ValueError(f"提交缺少文件 {sorted(missing)}")
            entry["submit"] = True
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
