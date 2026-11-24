# 08 专家轨迹、修复数据与 SFT

## 1. 专家计划有三种用途

`src/toolrl/expert.py` 中专家计划用于：

1. 在确定性环境中直接重放，验证任务可解。
2. 构造 SFT 对话样本。
3. 生成 GRPO 所需的 prompt、initial state、goal 和环境 metadata。

这三种用途必须区分。专家成功重放不是模型成功；专家轨迹也不一定是最短或唯一正确轨迹。

## 2. replay_expert

`replay_expert` 创建/reset 环境，按 expert_plan 调用对应工具并汇总 reward_report。它检查：

- 工具名是否有效。
- 参数能否被接受。
- 环境终态与严格评分是否一致。

它不调用语言模型。因此审计结果应写“专家轨迹通过环境重放”，而不是“模型准确率达到 100%”。

## 3. training_row 与 repair_training_row

`training_row` 把任务和专家计划组织成监督样本，包含用户消息、assistant 工具调用、工具返回等对话结构。

`repair_training_row` 构造修复训练：在一条专家轨迹中对某个变更调用注入错误响应，观察模型是否能基于失败反馈修复后续行为。它希望监督模型“先尝试、读反馈、再纠正”，而不是只背正确终态。

修复数据尤其要验证：错误注入真实发生、反馈文本被模型看到、错误前后消息结构完整、label mask 没有把用户 prompt 错当成目标。

## 4. assistant-only loss 与 completion-only loss

`scripts/train_sft.py` 使用 assistant_only_loss=True 和 completion_only_loss=True。目标是只对 assistant 的生成区域计算语言模型损失，而不是让模型学习复述 system/user 输入。

但是 assistant 消息中也可能包含 tool call 与文本；具体 token mask 是否按预期工作，需要结合 TRL 版本和 `scripts/audit_sft_masks.py` 的审计结果，不能只从参数名推断。

训练配置中 packing=False，避免不同样本被拼接后掩码边界难以解释。具体批量是 per-device batch size 乘 gradient accumulation，再结合设备数；不能把 accumulation 当作样本总数。

## 5. LoRA 配置怎么读

当前 SFT 入口配置：

- rank r=16。
- lora_alpha=32。
- dropout=0.05。
- target_modules="all-linear"。
- task_type="CAUSAL_LM"。
- 基座模型通过 TRL SFTTrainer 加载。

LoRA 冻结大部分基座权重，只训练低秩 adapter 参数。配置项是训练策略，不等于模型一定学到了目标策略。

## 6. 训练清单与复现证据

SFT 脚本保存 training_manifest.json，包含：

- 基座模型 ID。
- 主/额外训练与验证样本数。
- epochs、学习率、最大长度、batch、gradient accumulation、seed。
- loss 类型、输入格式、input contract。
- optimizer_steps 与训练指标。
- 数据文件 SHA-256。
- torch/transformers/trl/datasets/peft/pyarrow 版本。

有 manifest 才能验证“运行的到底是哪一份数据和配置”。adapter 目录存在不是充分复现证据。

## 7. 数据流程示意

~~~text
AgentTask + expert_plan
        |
        v
training_row / repair_training_row
        |
        v
canonical conversation + tool schemas
        |
        v
assistant/completion token mask
        |
        v
TRL SFTTrainer + LoRA
        |
        v
adapter + tokenizer + manifest
~~~

## 8. SFT 可能学到什么

模型可能学到：

- 工具调用语法和参数结构。
- 观察前缀的常见顺序。
- 典型任务家族对应的动作序列。
- 工具失败后的修复模式。

也可能错误地学到：

- 目标永远在第一个位置。
- 某个模板关键词直接决定工具动作。
- 训练样本中隐藏 ID 与答案之间的固定相关性。

所以训练 loss 下降只是优化信号，不代表策略泛化。

## 9. 自测题

问：专家轨迹重放通过，能否跳过模型评测？

答：不能。它验证数据和环境的 oracle 可解性，模型可能解析错误、漏工具、选择干扰订单或生成错误 reason code。

问：assistant_only_loss 是否保证没有 Prompt 学习？

答：还需确认实际 token mask 的边界与监督 token 数。项目提供 mask audit 就是为了检查配置声明与实际 tokenized 样本一致。

## 10. 面试追问

问：为什么做 repair SFT？

答：让训练目标包含失败反馈到策略修复的条件依赖；单纯正向专家轨迹未必能教会模型如何处理工具拒绝。但它仍需公平对照和独立评测，不能预设一定有效。
