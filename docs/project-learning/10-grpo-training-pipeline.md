# 10 GRPO 训练管线：项目接线与第三方库边界

## 1. 先准确描述本项目做了什么

`scripts/train_grpo.py` 完成了：

- 读取并校验训练数据 contract。
- 加载 base model 与 tokenizer。
- 将已有 SFT adapter 以 is_trainable=True 加载。
- 配置 GRPOConfig。
- 把训练数据和 environment_factory 交给 TRL GRPOTrainer。
- 调用 trainer.train，保存 adapter/state/tokenizer/manifest。

它没有在本仓库手写完整的 GRPO 优化器、分组优势估计或 DAPO loss。那些训练循环细节属于使用的 TRL 实现，需通过锁定版本的第三方源码/文档确认。

## 2. 从数据到 policy update

~~~text
GRPO JSONL（prompt + 环境状态/goal metadata）
        |
        v
contract 检查、tokenizer/template 规范化
        |
        v
加载 base model + 可训练 SFT adapter
        |
        v
TRL GRPOTrainer 生成多条 completion/工具轨迹
        |
        v
environment_factory 创建环境并返回任务 reward
        |
        v
TRL 内部计算组内训练信号与 loss
        |
        v
optimizer 更新可训练参数
        |
        v
adapter、trainer state、manifest
~~~

本仓库直接控制的是配置、数据、环境工厂和保存的证据；中间 rollout/group advantage/loss 的具体实现由 TRL 完成。

## 3. 关键配置如何理解

当前入口配置中值得逐项核对的项：

- num_generations：同一 prompt 采样组大小，至少 2。
- generation_batch_size：生成批大小。
- temperature/top_p：采样随机性。
- max_completion_length：completion 最大长度。
- max_tool_calling_iterations：多轮工具调用上限。
- learning_rate、max_steps、gradient accumulation：优化预算。
- beta：参考策略/KL 相关系数的配置，具体行为按当前 TRL 版本解释。
- loss_type="dapo"、scale_rewards="group"：交给 TRL 的损失和奖励缩放设置。
- seed：训练随机种子。
- use_vllm=False：当前配置不使用 vLLM 路径。

配置被写入 manifest 不代表训练确实有效更新。还要检查 optimizer_steps、train_metrics、adapter 参数差异和训练日志。

## 4. environment_factory 的责任

Reason-code input contract 下，脚本把 `ReasonCodeRetailToolEnvironment` 作为 environment_factory；其他 contract 使用普通环境。

这让 GRPO rollout 在工具 schema 和业务评分上使用相应环境版本。评估脚本是否采用同一 contract 与评分协议也必须核查；训练环境和评测环境不一致会让结果不可比。

## 5. SFT 起点与匹配对照

GRPO 用已有 SFT adapter 起步。公平对照至少应满足：

- 同一个 base model。
- 同一个 SFT checkpoint。
- 同一确认任务集、同一输入 contract。
- 同一 scoring protocol 和 Reward 版本。
- 相同推理预算、最大 token/工具轮次。
- 在开跑前固定 seed、门槛和分析方法。

否则 “GRPO vs SFT”可能同时混入数据、Prompt、reward 或评测预算差异。

## 6. 数值教学例子：组内相对信号

下面是 GRPO 组内比较的简化教学例子，不是 TRL 1.14 的精确实现，也不是本项目日志。

假设同一个 prompt 采到 4 个 reward：`[0.2, 0.2, 0.8, 1.0]`。组均值为 0.55。若只为直观说明而用“reward 减组均值”：

~~~text
[-0.35, -0.35, +0.25, +0.45]
~~~

更高 reward 的 completion 相对得到正信号，较低者得到负信号。真实 TRL 还涉及其配置的 reward scaling、token mask、重要性权重/损失定义等；不能把上述简化减均值公式当作本项目实际实现。

若同组四条轨迹奖励都一样，简单中心化后没有区分度。若 reward 本身不相关于真实目标，GRPO 可能稳定优化错误偏好。

## 7. 如何确认“真在训练”

至少查这些证据：

1. 训练进程仍存在，GPU 有显存/利用率活动（不是唯一证据）。
2. 日志出现 step、loss、reward 等训练记录。
3. optimizer_steps 大于 0。
4. 输出目录出现 adapter 权重和 trainer state。
5. adapter 文件哈希与训练前不同。
6. manifest 数据哈希、seed、配置和库版本齐全。

只看到 nvidia-smi GPU 占用不能证明 optimizer 发生更新；只看到进程也不能证明训练未报错。

## 8. 实验门槛与停止纪律

项目协议预先要求在严格成功和合规指标上超过匹配 SFT，并满足稳定性/目标检查门槛。GRPO 两个确认 seed 未稳定超过匹配 SFT，因此当前结论是“RL 增益未证实”。

不要反复修改 reward、holdout 或评分口径直到得到正结果。下一步若要试验，先预注册可证伪假设和停止条件。

## 9. 自测题

问：train_grpo.py 里没有 Advantage 函数，是否说明没有执行 GRPO？

答：不能这么判断。训练循环委托给 TRL GRPOTrainer；需要跟踪当前 TRL 版本的调用与运行证据，确认 rollout/reward/update 连通。

问：为什么两个训练 seed 的 manifest 中都写不同 seed 仍不足以单独证明复验可信？

答：还需确认两次都从相同 SFT 起点、相同数据/配置开始，实际执行了更新，并在同一冻结集上用同口径评测。

## 10. 面试追问

问：GRPO 为什么没超过 SFT？

答：不能只归因于算法。当前证据指向策略问题和实验条件：SFT 已有强基线；模型在目标订单检查、退货边界和 reason code 上存在失败；组内奖励可能难以产生足够可区分且与严格成功对齐的偏好信号。项目结论是增益未证实，而不是“GRPO 不行”。
