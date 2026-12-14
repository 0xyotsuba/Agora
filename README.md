# Agora

**Do not design intelligence. Design the conditions under which intelligence emerges.**

Agora 是一个多 Agent 协作框架。成员通过共享的 Field 留下主张、证据和中间结果。每个成员都能探索、质疑、修订和提交答案，无需预设分工。

## 架构

| 抽象 | 职责 | 实现 |
| --- | --- | --- |
| Agent | 观察 Field，自主决定下一步行动。单体推理与工具循环交给 Pi、Claude Code 或 Codex | [harness.py](harness.py)、[native.py](native.py) |
| Field | 以追加记录保存来源、引用关系、修订和未验收的试算值，为每次会话提供快照 | [board.py](board.py) |
| Kernel | 管理并发、预算、持久化、外部验收和停止条件 | [agora.py](agora.py) |

默认团队依次为 Pi、Claude Code、Codex。Pi 先尝试。若首轮请求读取、动作格式无效，或未显式提交的草稿未通过外部验收，原成员可在剩余预算内再尝试一次。直接通过时结束。显式提交得到的失败反馈、普通公开进展、超时或执行器错误会让其他可用成员立即获得剩余调用机会。用 `--eager` 让成员同时开始。所有成员拥有相同的发布权限和计算工具。

每轮贡献从 Field 的当前快照开始。模型调用可并行，Kernel 串行追加记录。成员可以用 `uses`、`supports`、`challenges`、`revises` 指向已经看到的记录。修订保留原文，成员之间的同意不能证明结论正确。

[Magpie 适配器](magpie.py)提供模型配置和通用协作协议。启用 `--compute` 后，三个原生执行器通过 [MCP 工具](harness_tool.py)使用同一个 [V8 计算器](compute.py)。成功的试算作为未验收数据写入 Field，后续会话可以通过 `field[编号]` 获取原值，超时前已经保存的进展也能继续使用。失败的试算保留错误和代码，可用 `read` 复查，不进入计算器的值表。

## 运行

需要 Linux 或 macOS、Python 3.11+ 和已配置的[本地 Magpie 网关](https://usemagpie.ai/docs/integrate)。默认网关为 `http://127.0.0.1:3425`，模型为 `lilac/deepseek-v4.1-flash`，推理强度为 `high`。使用默认团队时请在 PATH 中安装 `pi`、`claude`、`codex`。只安装了一个 CLI 时可用 `--harness` 指定它。

```bash
python3 agora.py --help
python3 agora.py -b project.json '你的目标'
python3 agora.py -b project.json --status
python3 agora.py -b project.json --log
```

新任务使用不同的白板文件。省略目标即可续跑，已完成时直接读取保存的答案。使用 `--continue` 保留历史并重新开始探索。每个白板同时只允许一个写进程。

可选的 V8 计算依赖见 [requirements-compute.txt](requirements-compute.txt)。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-compute.txt
.venv/bin/python agora.py --compute --harness pi,claude,codex -b work.json '你的目标'
```

| 选项 | 含义 |
| --- | --- |
| `-j` | 同时进行的贡献轮数上限。显式给出成员名单时可小于名单长度 |
| `-n` | 全队本次运行默认最多发起 64 轮贡献，复用进程也按轮计数。用 `-n 16` 保留原轮数上限 |
| `--timeout` | 每个成员每轮的时限，默认 600 秒 |
| `--compute-timeout` | 开启 `--compute` 后，单次 V8 计算时限，默认 30 秒 |
| `--result-chars` | 单次 V8 返回值序列化为 JSON 后的字符上限，默认 200,000 |
| `--tokens` | 本次运行累计报告的用量达到阈值后停止发起新一轮，允许在途请求超出阈值 |
| `-i` | 导入 UTF-8 文件快照，可重复 |
| `--check` | 指定可信的本地 Python 验收程序 |
| `--reuse-results` | 实验选项，允许原生计算器按编号取回本会话的试算值，需 `--compute` |
| `--no-intermediates` | 关闭本次新增试算值和试算错误的共享 |
| `--keep-alive` | 本次运行中按成员复用原生 CLI 和对话，后续轮次增量读取 Field |
| `--full-context` | 配合 `--keep-alive` 使用，每轮重发完整预览，供对照 |
| `--live-field` | 实验选项，原生 CLI 的计算工具返回时附带新增记录，需 `--compute` |
| `--drain` | 外部验收通过后仍等待其他在途 CLI 完成，供对照 |

有合格答案时会提前停止，无需用完预算。续跑时 `-n` 指本次增加的轮数，已有记录不重复扣除。每次调用的事件保留该次运行的轮数上限 `budget_limit` 和启动顺序 `attempt`，并发时完成顺序可能不同。V8 内存上限为 256 MiB。原生工具默认仅展示前 2,000 个字符，验收和引用可以使用完整结果。复现实验时应匹配运行时代码和预算。原预算可用 `-n 16 --timeout 600 --compute --compute-timeout 8 --result-chars 50000` 指定。

### 成员数与并发数

```bash
.venv/bin/python agora.py --harness pi,claude,codex -j 2 --keep-alive --compute -b team.json '你的目标'
```

上例保留三名成员，最多两名同时工作。等待中的成员拿到并发位后才读取 Field 并扣除一次调用预算。用 `-j 1` 可以让三名成员依次工作，使用各自的会话。省略 `-j` 时默认可同时运行整份名单。等待中的常驻进程仍占用本机内存。

仅指定一种执行器或省略 `--harness` 时，`-j` 仍决定成员数。例如 `-j 1` 默认只用 Pi，`--harness codex -j 3` 启动三名 Codex 成员。

## 会话与 Field

默认每轮独立启动 CLI，便于复现旧实验。常驻模式可用下列命令开启。

```bash
.venv/bin/python agora.py --compute --keep-alive -b session.json '你的目标'
```

- 每名成员独占一个进程和临时目录。Pi 使用 RPC，Claude Code 使用双向 JSON 流，Codex 使用 app-server。超时后重置会话和读取位置。结束运行后仅保留白板，续跑时重新从完整快照开始。
- 首轮提供目标和现有记录的预览。常驻会话后续保留交付协议，沿用会话中的原题，只发送未送达的新记录。用 `{"read":[0]}` 可重取完整题面。已在本会话收到的成功试算以本地编号代替正文，同伴的结果和错误仍显示预览。用 `{"read":[3,"data.csv"]}` 取回指定记录或输入文件的全文。默认轮内快照固定，其他成员在该轮期间发布的进展要到下一轮才能看到。
- 常驻会话可以用 `{"result_id":3,"submit":true}` 显式交付同一成员以前轮次的第 3 号成功试算，无需重算。系统只读取对应的本地记录，按同一文件和验收规则检查。事件用 `restored_result_id` 标记恢复，若试算已共享，交付条目的 `source` 指向原始 Field 编号。超时、进程切换或续跑后旧编号失效。跨会话复用须通过 Field。常驻成员的工具目录只追加新试算值。每次试算仍使用全新的 V8 隔离环境，加载当前快照的全部试算值，支持动态下标和遍历。
- 事件中的 `seen` 是快照末尾的下一编号，`since` 是常驻模式本轮增量的起点，0 表示完整预览。成功返回的原生调用还会记录 `prompt_bytes`，只计算 Agora 发送的 UTF-8 提示文本，不含 CLI 的对话历史、系统指令或工具响应。
- 保留会话可能减少进程启动和重复传输，模型处理对话历史仍会消耗 token。三组对照分别为默认、`--keep-alive --full-context` 和 `--keep-alive`。先比较独立验收通过率，再比较同等表现下的用量和时间。

### 复用自己的试算值

启用 `--compute --reuse-results` 后，成员可以在 `calculate` 的参数中用 `use` 指定已成功返回的本地编号。例如，`{"use":[3],"code":"return results[3].length"}` 会读取本地第 3 次试算的完整结果。每次调用只加载指定值，在新隔离环境中计算。修改取回的对象不会改变原记录。

`results[3]` 与公共的 `field[3]` 各自编号。常驻会话可取回前几轮成功返回的本地值，进程重置或结束后这些本地编号失效。直接交付原结果不依赖 `--reuse-results`，该选项只用于在新计算里继续使用旧值。共享试算开启时，工具读取的本地编号会映射至相应的 Field 编号，记入试算条目的 `uses`。它表示工具获得了这些值，不能单凭引用断定计算依赖它们。实验选项默认关闭，可通过 `Harness(..., reuse_results=True)` 在 Python 中单独为执行器启用。评估团队时对所有成员使用相同配置。

### 观察轮内变化

```bash
.venv/bin/python agora.py --compute --live-field -b live.json '你的目标'
.venv/bin/python agora.py --log -b live.json
```

`--live-field` 复用原生工具调用。成员使用 `calculate` 时，工具会在计算结果后附带已准备好的 Field 增量。没有同伴新进展时不附加内容。新记录沿用原编号，可在本轮引用，新增试算值从下一次计算起可用。成员可以继续自己的方向。没有工具调用的轮次仍使用起始视图。可与 `--keep-alive` 组合使用。

`seen` 保留开局边界。工具返回增量时，`seen_after` 记录更新后的边界，`tool_calls` 中的 `update_bytes` 记录相应字节数。工具生成了更新不代表模型实际采用了它。工具轮询期间可能还有新记录到达，未送出的记录不会获得引用权限。省略 `--live-field` 即可在相同的提示模板和工具定义下做对照。

## 验收与数据边界

有验收器时，Kernel 将包含 `goal`、`inputs`、`answer`、`files` 的 JSON 对象通过标准输入交给独立进程。退出码 0 表示通过，1 表示未通过。程序须在标准输出写入非空诊断。验收器的路径和 SHA-256 随白板保存，续跑时需显式提供同一文件。通过后默认取消其他仍在推理的原生 CLI，保存已完成的试算。超时或取消时只统计收到的用量，`--log` 会标明用量不完整的调用。指定 `--tokens` 时，已收到的在途用量也计入启动判断。若一轮结束后仍缺少完整用量，停止发起新调用，已通过的答案仍保留。

有独立验收时，若首段是显式提交的完整 `text` 对象或本轮成功试算的 `result_id` 引用，后面隔空行附有解释，可只送验首段回答。事件标记 `extra_paragraph`。这种处理不执行正文里的计算、读取或文件操作。对超过当前快照范围的引用，Kernel 在解析文件前剔除并记入事件的 `rejected_links`。被剔除的编号不能继承文件，也不会在后续轮次补连。若剩余内容构成完整的显式提交，保留尝试和验收反馈。未通过的报告以 `challenges` 关联原尝试，只有通过的答案能被选中。

有独立验收器且成员显式提交试算文件时，工具值只提供 `text` 和 `files`。额外统计数据保留在原试算中，不生成引用或操作。正文和文件仍须完整且合法。

原生工具还有一种仅用于外部验收的交付形式。首段只包含 `result_id=3` 这样的单个工具编号（可带简短标签）时，如果它指向本轮成功返回、明确标为提交且包含正文的对象，Kernel 只把正文作为数据送验。事件标记 `receipt`，保留试算来源。工具值中的关系、命令和文件不会被当成动作。没有独立验收器时此规则不生效。

未显式提交的内容若满足交付文件要求，也会接受检查。未通过时，原条目的 `check` 字段记录 `accepted: false` 和验收反馈，供同伴查阅。这个结果只说明该条目未能完成整个任务，仍可复用其中的中间结论。长反馈可以用 `read` 取回全文。旧白板中只记录在事件里的诊断保持原有可见范围。

没有验收器时，只有显式提交的完整候选（如 `{"text":"答案","submit":true}`）才能触发停止。普通文本或非协议 JSON 仍可接受外部验收。业务数据与协议字段同名时，将数据放入 `text`。计算值本身不能要求提交。通过 `uses` 继承的不同分支如有同名文件且内容冲突，需要显式交付合并版本或仅引用一个来源。

白板以明文保存输入、发布内容和计算记录，相关数据可能发送给模型。只使用可信的本地 CLI 和验收程序。它们以当前用户权限运行，临时工作目录不提供操作系统级隔离。

## 离线回归测试

```bash
python3 -m unittest discover -s tests
```

测试使用本地模拟进程验证三种协议、超时清理、用量统计、并发提交和独立验收，不需要网关或 CLI。
