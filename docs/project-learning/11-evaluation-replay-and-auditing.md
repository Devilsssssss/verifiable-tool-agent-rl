# 11 评测、专家重放与审计

## 1. 四种验证不能混为一谈

| 验证方式 | 执行主体 | 能证明什么 | 不能证明什么 |
|---|---|---|---|
| 单元测试 | 人工构造用例/假策略 | 函数和业务规则符合断言 | 真实模型有能力完成任务 |
| 专家轨迹重放 | `replay_expert` | 生成任务可解、环境和 goal 自洽 | 模型能生成专家轨迹 |
| 模型评测 | adapter + rollout | 特定模型在特定协议/任务集上的表现 | 对所有分布都能泛化 |
| 数据审计 | 审计脚本 | 重复、实体重叠、格式或契约问题 | 完全没有语义捷径或未知泄漏 |

面试或 README 中最危险的表述，是把“专家轨迹 480/480 重放通过”写成“模型 480/480 成功”。前者没有模型生成参与。

## 2. evaluate_model 的职责

`scripts/evaluate_model.py` 负责加载基座模型与 adapter、读取任务、按指定 input contract 和 scoring protocol 运行 episode，并输出逐任务记录与 summary。

可信评测至少要保存：

- model_id 与 adapter 路径。
- 任务文件与 SHA-256。
- seed、temperature、最大生成 token。
- reward mode、scoring protocol、input contract、input format。
- 每条任务的 trace、messages、success 与诊断字段。
- 汇总任务数、严格成功率、合规率、终态率、目标检查率等。

只有 summary 而没有逐任务轨迹，会显著削弱失败归因能力。

## 3. 任务审计

`src/toolrl/audit.py` 与 `scripts/audit_tasks.py` 关注：

- task_id、模板或任务是否重复。
- 专家计划能否在对应环境中严格成功。
- 是否存在无操作或直接捷径。
- train/validation/test 的实体是否重叠。
- Prompt 是否直接暴露隐藏标识。

审计通过只说明所实现的检查没有发现问题。它不是数学上证明“绝无泄漏”。位置、模板、字段组合和业务状态分布仍需单独分析。

## 4. SFT mask 审计

`scripts/audit_sft_masks.py` 应验证：

- prompt token 全部被 mask。
- assistant/tool-call 目标 token 被监督。
- 训练与推理 prompt 前缀一致。
- tool schema 顺序一致。
- context 没有被最大长度截断。
- 实际监督 token 数大于零。

如果日志显示 `prompt_fully_masked=true`、`train_inference_prompt_identical=true` 和 `truncated_samples=0`，这是强证据；但仍需记录被审计的数据哈希、模型 tokenizer 和 contract。

## 5. 训练日志审计

`scripts/audit_training_logs.py`、训练 manifest 和 adapter 文件共同回答：

- 是否真的执行了 optimizer step。
- loss/reward 是否为有限值。
- 输出 adapter 是否存在且可加载。
- seed 和库版本是否符合协议。
- 数据与起始 adapter 是否匹配预注册配置。

不能用“GPU 曾经占用显存”代替这些证据。

## 6. 重放旧轨迹的用途

当 strict-v2 升级到 strict-v3 时，历史轨迹重放用于检查：

- 新评分协议是否有意改变旧结论。
- reason-code 新约束是否仅作用于目标分支。
- 环境重构是否破坏已有业务状态转移。

重放是回归验证，不是新模型实验。旧轨迹依旧由旧策略生成，不能证明新协议下重新运行模型也会得到相同分布。

## 7. 证据等级

从弱到强：

1. 口头描述或终端截图。
2. 单个 summary JSON。
3. summary + 逐任务轨迹 + 命令与配置。
4. 冻结数据哈希 + 训练/评测 manifest + 多 seed。
5. 独立确认集 + 预注册门槛 + 可重复脚本 + 失败分析。

本项目对外陈述应优先采用第 4–5 级证据；无法达到时要主动说明限制。

## 8. CPU 审计路线

~~~text
python -m pytest tests/test_generator.py -q
python -m pytest tests/test_environment.py -q
python -m pytest tests/test_rollout.py -q
python scripts/audit_tasks.py --help
python scripts/audit_sft_masks.py --help
python scripts/audit_training_logs.py --help
~~~

先看帮助确认真实参数，再对临时或明确指定的文件执行。不要覆盖已有 artifacts。

## 9. 自测题

问：为什么测试 100% 通过不等于模型成功率 100%？

答：测试验证确定性代码契约；模型评测还包含生成、解析、工具选择和跨分布泛化。

问：没有实体 ID 重叠能否宣布没有泄漏？

答：不能。模板、目标位置、状态组合、商品名和 Prompt 关键词都可能形成捷径。

问：为什么冻结确认集一旦用于调参就不再“盲”？

答：开发者已经根据其结果选择模型、reward 或数据；它的信息进入了研发循环，需要另建最终确认集或如实降级其证据等级。

## 10. 面试追问

问：你如何避免把测试环境做得只适合专家轨迹？

答：除专家重放外，加入错误轨迹、未知工具、参数类型错误、目标位置变化、边界日期和真实模型 rollout；分别报告终态、合规、目标检查和严格成功，而不是只验证正向 oracle。
