# AGENTS.md — 大悟 Agent 工程速查

面向 AI 编码助手与新成员的「项目事实表」。只记录从代码里不易快速看出的信息；
与代码冲突时以代码为准，并顺手更新本表。

## 时间敏感事实（最后核对：2026-12-26）

| 项目 | 当前值 | 备注 |
|---|---|---|
| Python | 3.10+（本机 Anaconda 3.10） | 使用 `from __future__ import annotations`，勿用 3.11+ 语法 |
| 安装方式 | 包未 pip 安装，运行时需 `PYTHONPATH=src` | CLI 入口：`python -m dawu_agent.cli.main`（同样需要 PYTHONPATH） |
| 配置 | `config/development.yaml` + `.env` | `${VAR}` 未设置时为空串；`${VAR:-default}` 可给默认值 |
| Lint | `ruff check src` → 0 错误 | 规则集 E/F/I/N/W/UP/B/C4/SIM；`cli/main.py`、`server/app.py` 对 B008 豁免 |
| 类型检查 | `mypy src` 约 266 个历史错误 | 目标是「不新增」，不是清零 |
| 单元测试 | `PYTHONPATH=src python -m pytest tests --ignore=tests/test_agent.py -o addopts=""` | 80 个用例通过；见下方「已知环境问题」 |
| 评测 | `PYTHONPATH=src python evals/run.py --suite regression --k 1` | 需要真实模型 Key；pass^k 语义，基线在 `evals/baseline.json` |
| CI | `.github/workflows/ci.yml` | test → build；`eval-gate` 仅在配置 `EVAL_MODEL_API_KEY` 时运行 |

## 架构一句话

`core/agent.py` 是唯一的推理主循环（状态机 + 8 个 continue site，见模块 docstring）；
工具经 `tools/registry.py` 注册与执行；上下文由 `context/compression.py` 的
四级流水线管理（Mask → Snip → Collapse → Autocompact）；安全由
`security/permissions.py` 的规则层级决定（硬编码拒绝 > 用户拒绝 > 询问 > 允许）。
`core/context_ops.py` 存放对 `list[Message]` 的纯函数（失败动作块、会话历史压缩、
skill 优先块），不要在 agent.py 里再堆这类辅助函数。

## 必须遵守的项目约束

- **禁止硬编码业务逻辑**：不得出现具体业务工具名（如某领域查询工具）作为判断条件；
  skill/工具的优先级一律通过 `ToolRegistry.register_triggers` 的触发词在运行时推导。
- **安全默认拒绝**：权限判定 deny > ask > allow；ASK 需要宿主通过
  `Agent.set_permission_responder()` / `Agent.respond_permission()` 应答，否则视为拒绝。
- **不复制参考实现**：`references/` 与技能目录中的代码只作设计参考，需按本项目结构重写。
- **消息角色**：会话中途注入的摘要/提示用 `role="user"`，不要插 `role="system"`
  （严格的 OpenAI 兼容网关会拒绝）。
- **工具列表顺序稳定**：`ToolRegistry.get_for_llm` 按注册顺序输出，不要按使用频率排序
  （会破坏 prompt cache 前缀）。

## 已知环境问题

- `tests/test_agent.py` 在本机触发 chromadb/onnxruntime 原生崩溃（退出码 0xC0000005），
  本地验证时先 `--ignore` 它；其余测试文件可正常运行。
- `mypy src` 存在历史错误，提交前只需确认没有新增。

## 提交前检查清单

1. `ruff check src` 为 0。
2. `PYTHONPATH=src python -m pytest tests --ignore=tests/test_agent.py -o addopts=""` 全绿。
3. 改动涉及 agent 主循环 / 压缩 / 权限时，跑 `evals/run.py --suite regression`。
4. 更新本表「时间敏感事实」中的日期与数值。
