# AGENTS.md — 大悟 Agent 工程速查

面向 AI 编码助手与新成员的「项目事实表」。只记录从代码里不易快速看出的信息；
与代码冲突时以代码为准，并顺手更新本表。

## 时间敏感事实（最后核对：2026-12-31）

| 项目 | 当前值 | 备注 |
|---|---|---|
| Python | 3.10+（本机 Anaconda 3.10） | 使用 `from __future__ import annotations`，勿用 3.11+ 语法 |
| 安装方式 | 包未 pip 安装，运行时需 `PYTHONPATH=src` | CLI 入口：`python -m dawu_agent.cli.main`；数据层依赖 sqlalchemy/sqlglot/duckdb/aiosqlite/pymysql 已在 `pyproject.toml`，MCP 服务端可选 `mcp`；Web 与 CLI 统一用项目 `.venv` |
| 配置 | `config/development.yaml` + `.env` | `${VAR}` 未设置时为空串；`${VAR:-default}` 可给默认值；`tools.mcp_servers` 中 `enabled: true` 的服务器在 Agent 初始化时连接（有超时，失败不阻断启动）；`data:` 段配置外部数据源/目录/预算（`semantic_dir`、`entities_dir` 默认 `<semantic_dir>/entities`、`recipes_dir` 默认 `data_catalog/recipes`），`mcp_server:` 段配置数据 MCP 服务端；`agent.context_token_budget`（0 回落 `max_tokens_per_session`）/`stale_tool_keep_recent`/`stale_tool_min_chars` 控制上下文与过期工具结果压缩，`tools.max_result_chars=6000` 限制工具结果回传体积；`agent.scenario_models` 配 `fast` 场景时仅在对应 LLM profile 有 `api_key` 才路由生效 |
| Lint | `ruff check src evals tests` → 0 错误 | 规则集 E/F/I/N/W/UP/B/C4/SIM，行宽 100；`cli/main.py`、`server/app.py` 对 B008 豁免 |
| 类型检查 | `mypy src` 约 474 个历史错误（2026-12-31 实测，含各模块 `yaml` 缺 stub 的 `import-untyped`） | 目标是「不新增」，不是清零 |
| 单元测试 | `PYTHONPATH=src python -m pytest tests --ignore=tests/test_agent.py -o addopts=""` | 365 个用例通过；共享夹具在 `tests/conftest.py`（`shop`：金标 SQLite + 目录 + 语义层）；主循环测试用 `tests/test_loop_guards.py` 的脚本化 LLM harness，不要走 `Agent.initialize()`；Web API 测试在 `tests/test_web_server.py`（脚本化 FakeAgent，不触发真实 LLM/Chroma；「确认正确」在 `TestConfirmAnswer`）；`python_execute` 直连数据库的拦截在 `tests/test_code_execute_guard.py`；`report_generate` 的 HTML/Markdown 输出在 `tests/test_report_tools.py`；实体映射/配方/报告模板在 `tests/test_p4_reuse.py` |
| Web 工作台 | `python web_entry.py`（需设置 `WEB_UI_PASSWORD`） | `/`、`/app`、`/chat` 返回 `web/index.html` 工作台，`/login` 为登录页；无构建链，原生 ES Modules + 自研安全 Markdown 渲染；Web 会话 ID 以 `web-` 开头，日志写入 `sessions/web-*.jsonl`，上下文快照在 `sessions/handoffs/`；`POST /api/chat/stream` 为主流式入口（`GET` 旧入口保留），`POST /api/chat/permission` 应答 `permission_request`；`POST /api/chat/confirm` 是「确认正确」入口（从会话 WAL 推断最近一次 `run_id`，复用 `SaveVerifiedQueryTool` 沉淀，前端按钮只在最新一轮回答完成后可用）；会话历史 `/api/sessions*`；数据资产 `/api/data/*`（浏览 + 候选关系确认/拒绝，写入 `confirmed_by=web`）；`echarts` 围栏代码块由 `web/js/charts.js` 按需加载本地 `web/vendor/echarts.min.js` 渲染为图表（无外部 CDN，严格 JSON + 配置消毒）；`/api/preview` 对 `.html/.htm` 返回 `kind="html"`，工作台用 `sandbox="allow-scripts"` 的 iframe `srcdoc` 渲染结论报告；`report_generate` 的 HTML 模板在 `tools/builtin/data_tools.py`（KPI 卡片/表格/ECharts/折叠溯源区），Markdown 仅用于溯源中间稿；其他模块复用 `server/files.py`、`session_store.py`、`data_views.py` |
| 评测 | `PYTHONPATH=src python evals/run.py --suite regression --k 1`；`--check-golden` | regression 需要真实模型 Key；`--check-golden` 只跑 data_qa 黄金集 SQL 校验，无需 Key；pass^k 语义，基线在 `evals/baseline.json`；`--suite data_qa` 每次会在临时目录自动 survey 金标库、确认外键、写入 gmv 指标并放行 ASK 权限（模型走 `data_plan_and_execute` 或 `run_readonly_sql` 都算通过 tool_selection） |
| CI | `.github/workflows/ci.yml` | test → build；`eval-gate` 仅在配置 `EVAL_MODEL_API_KEY` 时运行 |

## 架构一句话

`core/agent.py` 是唯一的推理主循环（状态机 + 8 个 continue site + 2 个一次性作答门，见模块 docstring）；
Agent 结束的唯一正常路径是"模型本轮不调工具"，作答门只在零工具直答（且命中工具触发词）或工具全失败后作答时各拦一次；
工具经 `tools/registry.py` 注册与执行；上下文由 `context/compression.py` 的
四级流水线管理（Mask → Snip → Collapse → Autocompact）；安全由
`security/permissions.py` 的规则层级决定（硬编码拒绝 > 用户拒绝 > 询问 > 允许）。
`core/context_ops.py` 存放对 `list[Message]` 的纯函数（失败动作块、会话历史压缩、
skill 优先块），不要在 agent.py 里再堆这类辅助函数。

数据子系统在 `src/dawu_agent/data/`：`context.py` 的 `DataSubsystem` 一次装配
连接/目录/执行器/语义层/知识库，所有数据工具（`tools/builtin/db_tools.py`）只经
`executor.py` 跑 SQL（静态校验 + 行数上限 + 台账），没有旁路。两条链路：
**A** `survey.py` 自动调研数据结构并存档（目录 SQLite + `data_catalog/<source>/data_map.md`）；
**B** `analyst.py` 取数作答（意图 → 可满足性判定 → 规划 → 执行 → 交付），不满足的问题必须
明确拒绝并说明原因，绝不用错误数字作答。方言之上的差异全部收在 `data/dialects/`（注册表 + 别名），
跨源关联走 `fusion.py`（DuckDB）而非在业务代码里拼 SQL。
经验复用资产分三层：实体映射（`data/entities.py` + `data_catalog/semantic/entities/`）、
参数化配方（`data/recipes.py` + `data_catalog/recipes/`）、报告骨架（`data_catalog/report_templates/`）；
规划复用顺序是 verified → recipe → rules → llm，配方失败自动回退。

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
- **数据只读且不可绕过**：外部库连接默认 `read_only`，所有 SQL 必须经过
  `data/sqlguard.py` + `executor.py`（新增数据工具一律复用 `ReadOnlyExecutor`，不要另开执行路径）。
  `python_execute` 在工具入口拦截数据库连接代码（pymysql/sqlalchemy/sqlite3/duckdb 等），
  外部数据源只能经数据工具访问；运行时 `db_connect` 的数据源持久化在
  `data_catalog/sources.json`（本地凭据文件，已 gitignore，启动自动加载、YAML 同名源优先）。
  只有 `status="confirmed"` 的关系才会驱动自动 JOIN；候选关系需人工确认
  （`dawu catalog confirm` 或 `catalog.set_relationship_status`）。
- **数据内容不可信**：查询返回的文本回流模型前必须经 `security/output_guard.py`
  （`wrap_untrusted` 包裹 + `neutralize_rows` 消毒），否则数据库里的注入文本会被当作指令。
- **权限 scope=data**：`PermissionRule(scope="data", pattern=<工具名 glob>, target=<source 或 source.table>)`
  可按数据源/表拒绝，只对 `READ_ONLY_TOOLS` 中的工具生效；表级匹配依赖 `tables_in_sql`。

## 数据子系统入口

- CLI：`python -m dawu_agent.cli.main catalog <survey|sources|sync-sources|pending|confirm|reject|search|link|links|snapshot|snapshots|rollback>`。
- Agent 工具（15 个，均在 `tools/builtin/db_tools.py`）：`list_sources`、`db_connect`、`survey_datasource`（默认只调研数据源 URL 指向的库/schema，可用 `include_schemas` 显式扩大；MySQL 用反引号标识符）、
  `describe_table`、`search_catalog`、`profile_column`、`run_readonly_sql`、`data_check_availability`、
  `data_plan_and_execute`、`cross_source_query`、`lookup_metric`、`search_knowledge`、`save_verified_query`、
  `save_query_recipe`（写配方）、`run_query_recipe`（按配方复跑，只读）。
- MCP 服务端：`python -m dawu_agent.server.mcp_server [--http --host --port --config --env]`，
  只暴露 `mcp_server.EXPOSED` 中的只读工具（不含 `run_readonly_sql` / `cross_source_query` / 配方工具）。
- 语义层：`data_catalog/semantic/metrics/*.yaml` 定义指标（别名/表达式/过滤/粒度），启动时同步进目录；
  `data_catalog/semantic/entities/*.yaml` 声明「实体名 → 编码」字典表映射（`lookup`：源/表/名称列/编码列，
  可带 `row_limit`），`IntentParser` 前由 `data/entities.py` 的 `EntityResolver` 解析并写入
  `intent.entities`（编码直接进 LLM 上下文，不再让模型猜）；`lookup_metric` 查不到时可通过
  `save_verified_query` 沉淀新口径。
- 查询配方：`data_catalog/recipes/<source>/<name>.yaml`（`signature` = 表 + 指标，`slots` 支持
  `from: entity.<key>`，`freshness.max_age_days` 过期自动降级 candidate）。`planner.plan_query` 的复用顺序是
  verified → recipe → rules → llm；配方执行失败自动回退规则/模型链路；保存时
  `scan_unparameterised` 拒绝未槽位化的编码字面量。
- 报告骨架：`data_catalog/report_templates/*.yaml`，`report_generate` 传 `template` + `params`
  替换 `{{placeholder}}`（KPI/表格/图表/溯源章节）。

## 已知环境问题

- `tests/test_agent.py` 在本机触发 chromadb/onnxruntime 原生崩溃（退出码 0xC0000005），
  本地验证时先 `--ignore` 它；其余测试文件可正常运行。主循环级别的测试放
  `tests/test_loop_guards.py`（直接注入脚本化 LLM，不调用 `initialize()`）。
- `ToolResult.error` 既是字段又是同名 classmethod，dataclass 会把 classmethod 当成字段默认值；
  `__post_init__` 已做归一化，新增类似"字段 + 同名构造器"的模式时要留意。
- `mypy src` 存在历史错误，提交前只需确认没有新增。

## 提交前检查清单

1. `ruff check src evals tests` 为 0。
2. `PYTHONPATH=src python -m pytest tests --ignore=tests/test_agent.py -o addopts=""` 全绿。
3. 改动涉及 agent 主循环 / 压缩 / 权限时，跑 `evals/run.py --suite regression`（需 Key）。
4. 改动涉及 `data/`（规划器、执行器、语义层、方言）时，跑 `evals/run.py --check-golden`（无需 Key）。
5. 更新本表「时间敏感事实」中的日期与数值。
