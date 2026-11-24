# 实验索引与决策记录

这份索引用于快速理解项目为什么逐步停止某些路线，以及每个结论对应哪份协议和结果。

| 阶段 | 核心问题 | 结果/决策 | 入口 |
|---|---|---|---|
| 环境与评分 | 工具调用是否可执行、奖励是否可重放 | SQLite 状态、10 工具、strict-v2 已冻结 | `docs/format_control.md`、`docs/project_qa.md` |
| v8 位置探针 | 模型是否只会选第一项订单 | 60/120，成功全在位置 1；暴露捷径 | `docs/order_position_probe.md` |
| v10 位置平衡 SFT | 训练分布能否缓解位置捷径 | seed45/46/47 有改善，但目标检查稳定性门槛未过 | `docs/position_v10_protocol.md`、`docs/position_v10_seed_replication_protocol.md` |
| return-v11 | 退货年龄分布干预是否稳定泛化 | seed-sensitive，旧确认集回归；不作为 RL 证据 | `docs/return_v11_results.md` |
| return-boundary-v1 | 退货临界天数是否是主要失败来源 | holdout 提升不稳定，位置 2 和目标检查仍失败 | `docs/return_boundary_training_protocol.md`、`docs/return_boundary_v1_results.md` |
| final GRPO protocol | 在修正奖励和全新 holdout 后是否仍能观察 RL 增益 | seed45 持平、seed46 回归；目标检查/合规门槛未过，RL 增益未证实；失败主因是理由码契约未显式可观测 | `docs/grpo_final_protocol.md`、`docs/grpo_failure_analysis.md`、`artifacts/grpo-final-v1-failure-analysis.summary.json` |
| reason-code-grpo-v1 SFT gate | 显式理由码契约能否先建立可进入 RL 的 SFT baseline | 新冻结 120 条确认集上 seed45/46 为 73/120、76/120；两份 rollout 均重放一致；位置 2/过期退货仍明显失败，GRPO 按协议未启动 | `docs/reason_code_grpo_v1_protocol.md` |
| observable-reason-code-v2 | 训练标签是否显式示范可见候选订单搜索，而非偷看目标 ID | 双 seed 完成并重放：严格成功 67/120、80/120；目标检查 117/120、120/120；合规 70/120、83/120。两 seed 均未过门槛，GRPO 按协议阻断 | `docs/observable_reason_code_v2_protocol.md` |

## 当前状态

已完成历史监督诊断、边界对照和最终 GRPO 对照；后续 reason-code-grpo-v1 双 seed SFT 在新冻结 holdout 上也未达到进入 GRPO 的预注册门槛，因此该版 GRPO 没有启动。两组 120 条 rollout 均已独立重放，逐任务配对与真实订单位置分层也已完成。当前结论仍是“RL 增益未证实”。该 holdout 已用于失败分析，不能再用于选择模型或调参；如继续迭代，必须另冻确认集。不要用专家演示、旧确认集或评分器修订替代模型结果。

## 面试讲法

先用[项目简介](project_brief.md)讲问题和结论，再用[项目总结](project_summary.md)讲证据，最后打开具体协议和结果证明审计链路。最稳妥的表述是：完成了可验证环境、严格评分、策略捷径诊断、多 seed 监督对照和一次预注册的双 seed GRPO 复验；GRPO 未超过匹配 SFT，因此据证据停止继续调参。

## 文件维护

- 对外入口是 `README.md`、`docs/project_brief.md`、`docs/experiment_index.md` 和 `docs/project_summary.md`。
- `scripts/` 中的生成、训练、评测、重放和审计脚本按实验版本保留；历史脚本仍对应协议或已提交摘要，不作为当前未完成任务。
- `artifacts/` 只保留小型审计和聚合摘要；模型权重、逐条轨迹和生成数据由 `.gitignore` 排除。
- 已完成的边界对照不会被删除或改写成成功结果；后续实验必须新建协议和独立确认集。
- reason-code-v1 SFT 修复的协议和旧确认集结果见 `reason_code_sft_protocol.md`；在另一份新冻结 holdout 上的预注册基线门槛与阻断结论见 `reason_code_grpo_v1_protocol.md`。
- observable-reason-code-v2 已完成双 seed 评测和重放；它改善了部分目标检查，但严格成功和策略合规仍远低于门槛，不能写成模型收益或 RL 先验证据。
- 云端断连后的核验流程见 server_recovery_runbook.md；从 Python 工程到 SFT/GRPO 的学习与面试讲法见 learning_and_interview_runbook.md。
