# 源码覆盖表

本表用于防止教材只讲概念、不讲代码。行号会随代码变动，因此教材优先引用“文件 + 类/函数”，需要面试或审计时再用 `rg -n` 获取最新行号。

| 源文件 | 关键对象 | 对应章节 | 覆盖状态 |
|---|---|---|---|
| `src/toolrl/schemas.py` | `AgentTask`、`to_dict`、`from_dict` | 03 | 已覆盖初稿 |
| `src/toolrl/generator.py` | `generate_tasks`、`_make_task`、`_target_status`、`_goal_and_plan` | 03 | 已覆盖初稿 |
| `src/toolrl/prompts.py` | `SYSTEM_PROMPT`、reason-code/observable-search 规则 | 07 | 已覆盖初稿 |
| `src/toolrl/environment.py` | `RetailToolEnvironment`、十个工具、`reward_report`、`_goal_satisfied` | 04–06 | 04–05 已覆盖初稿 |
| `src/toolrl/rollout.py` | `environment_tools`、`_tool_adapter`、`run_episode` | 06、09 | 已覆盖初稿 |
| `src/toolrl/transformers_policy.py` | `normalize_tool_response`、`TransformersToolPolicy` | 09 | 已覆盖初稿 |
| `src/toolrl/chat_compat.py` | 训练/推理模板兼容函数 | 07、09 | 已覆盖初稿 |
| `src/toolrl/formatting.py` | canonical-v4 格式化 | 07–09 | 已覆盖初稿 |
| `src/toolrl/expert.py` | `replay_expert`、`training_row`、`repair_training_row`、`grpo_row` | 08、11 | 已覆盖初稿 |
| `src/toolrl/audit.py` | 任务、实体隔离、捷径与专家重放审计 | 11、12 | 已覆盖初稿 |
| `src/toolrl/metrics.py` | 结果汇总 | 11、13 | 已覆盖初稿 |
| `src/toolrl/reason_codes.py` | reason-code 合法值与解析 | 06–08 | 待深化 |
| `src/toolrl/position_analysis.py` | 目标位置分析 | 12 | 待深化 |
| `src/toolrl/position_shift.py` | 位置变换 | 12 | 待深化 |
| `src/toolrl/return_holdout.py` | 退货边界集 | 12–13 | 待深化 |
| `src/toolrl/diagnostics.py` | 失败诊断 | 13 | 待深化 |
| `scripts/generate_tasks.py` | 生成入口 | 03、14 | 已覆盖初稿 |
| `scripts/train_sft.py` | LoRA/SFT 配置与训练入口 | 08 | 已覆盖初稿 |
| `scripts/train_grpo.py` | GRPO 配置、环境工厂、训练入口 | 10 | 已覆盖初稿 |
| `scripts/evaluate_model.py` | 模型评测入口 | 09、11、14 | 已覆盖初稿 |
| `scripts/audit_tasks.py` | 数据审计 CLI | 11、14 | 待深化 |
| `scripts/audit_sft_masks.py` | token mask 审计 | 08、11 | 待深化 |
| `tests/test_environment.py` | 业务规则与 Reward 回归测试 | 04–06、11 | 已覆盖初稿 |
| `tests/test_rollout.py` | 工具 schema 与 rollout 异常路径 | 06、09 | 待深化 |
| `tests/test_generator.py` | 可重复生成与专家审计 | 03、11 | 已覆盖初稿 |
| `pyproject.toml` | Python/依赖/测试配置 | 02 | 已覆盖初稿 |
| `requirements-training.lock` | 训练依赖锁定 | 02、14 | 已覆盖初稿 |
| `docs/project_summary.md` | 当前结论与实验数字 | 00、13 | 已覆盖初稿 |
| `docs/grpo_final_protocol.md` | 预注册 GRPO 协议 | 10、13 | 待深化 |
| `docs/grpo_failure_analysis.md` | GRPO 失败归因 | 12、13 | 待深化 |

## 证据优先级

教材处理冲突时按以下顺序判断：

1. 当前可执行代码和测试。
2. 当前版本的结构化实验产物与哈希。
3. 当前项目报告。
4. README 或历史说明。
5. 口头回忆。

如果报告与代码不一致，教材必须指出差异，不可为了叙述顺滑而忽略。
