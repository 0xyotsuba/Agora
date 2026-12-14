# Agora

**Do not design intelligence. Design the conditions under which intelligence emerges.**

Agora 是一个多 Agent 协作框架。成员通过共享的 Field 留下主张、证据和中间结果。每个成员都能探索、质疑、修订和提交答案，无需预设分工。

## 架构

| 抽象 | 职责 | 实现 |
| --- | --- | --- |
| Agent | 观察 Field，自主决定下一步行动。单体推理与工具循环交给 Pi、Claude Code 或 Codex | [harness.py](harness.py) |
| Field | 以追加记录保存来源、引用关系、修订和未验收的试算值，为每次会话提供快照 | [board.py](board.py) |
| Kernel | 管理并发、预算、持久化、外部验收和停止条件 | [agora.py](agora.py) |

默认团队依次为 Pi、Claude Code、Codex。Pi 先尝试，任务尚未完成且已有可共享记录时才展开并发。用 `--eager` 让成员同时开始。所有成员拥有相同的发布权限和计算工具。

一次会话从 Field 的当前快照开始。模型调用可并行，Kernel 串行追加记录。成员可以用 `uses`、`supports`、`challenges`、`revises` 指向已经看到的记录。修订保留原文，成员之间的同意不能证明结论正确。

[Magpie 适配器](magpie.py)提供模型配置和通用协作协议。启用 `--compute` 后，三个原生执行器通过 [MCP 工具](harness_tool.py)使用同一个 [V8 计算器](compute.py)。成功的试算作为未验收数据写入 Field，后续会话可以通过 `field[编号]` 获取原值，超时前已经保存的进展也能继续使用。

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
| `-j` | 并发上限，默认团队为 3 人 |
| `-n` | 本次运行的会话总预算，默认 16 次 |
| `--timeout` | 每个原生会话的时限，默认 600 秒 |
| `--tokens` | 已完成会话累计用量达到阈值后停止启动新会话，在途会话仍会结算 |
| `-i` | 导入 UTF-8 文件快照，可重复 |
| `--check` | 指定可信的本地 Python 验收程序 |
| `--no-intermediates` | 关闭本次新增试算值的共享 |

## 验收与数据边界

有验收器时，Kernel 将包含 `goal`、`inputs`、`answer`、`files` 的 JSON 对象通过标准输入交给独立进程。退出码 0 表示通过，1 表示未通过；程序须在标准输出写入非空诊断。验收器的路径和 SHA-256 随白板保存，续跑时需显式提供同一文件。没有验收器时，首个显式提交的完整候选触发停止，结果标记为未经独立验收。

白板以明文保存输入、发布内容和计算记录，相关数据可能发送给模型。只使用可信的本地 CLI 和验收程序。它们以当前用户权限运行，临时工作目录不提供操作系统级隔离。
