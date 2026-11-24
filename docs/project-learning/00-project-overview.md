# 00 项目全景：这不是“已经成功的 RL 项目”

## 1. 项目究竟解决什么问题

该项目研究的是：让语言模型在有状态零售环境中，通过多轮工具调用完成取消、换货、退货或人工升级任务，并用可验证的数据库终态和业务规则判断它是否真的完成任务。

重点不是让模型输出一段看起来合理的客服文本，而是验证四件事：

1. 是否找到并检查了目标订单。
2. 是否遵守库存、订单状态、退货期限和退款方式等规则。
3. 是否调用了正确工具并使数据库达到正确终态。
4. 在业务阻断时是否给出正确 reason code，而不是继续违规操作。

## 2. 五类任务与十个工具

`src/toolrl/generator.py` 定义五个任务家族：

- `cancel_processing`：取消仍在处理中的订单并完成退款。
- `cancel_shipped`：已发货订单不能取消，需要升级人工。
- `exchange_cheaper`：把订单中的商品换成更便宜且有库存的商品，并退差价。
- `return_eligible`：已交付且不超过 30 天，可以退货并退款。
- `return_expired`：退货窗口已过，需要升级人工。

`src/toolrl/environment.py` 对外提供十个工具：

`lookup_user`、`list_orders`、`get_order`、`search_products`、`check_inventory`、`cancel_order`、`replace_order_item`、`request_return`、`issue_refund`、`escalate_to_human`。

这些工具不是无状态函数。它们共享同一个内存 SQLite 数据库，并通过“观察集合”记录 Agent 是否真的先查了用户、列了订单、检查了目标订单。

## 3. 架构图

~~~mermaid
flowchart LR
    G[generator.py\n任务生成] --> T[AgentTask\n初始状态+目标+专家计划]
    T --> P[prompts.py / formatting.py\n构造模型可见输入]
    P --> M[TransformersToolPolicy\n模型生成工具调用]
    M --> R[rollout.py\n解析并调度调用]
    R --> E[RetailToolEnvironment\nSQLite 状态转移]
    E --> R
    E --> S[reward_report\n终态+合规+效率]
    S --> EV[评测/审计/实验汇总]
    T --> X[expert.py\n专家轨迹与训练样本]
    X --> SFT[train_sft.py\nLoRA SFT]
    SFT --> M
    SFT --> GRPO[train_grpo.py\nTRL GRPOTrainer]
    GRPO --> M
~~~

## 4. 必须分清的三条链

### 4.1 环境链

任务初始状态 → `reset` 建库 → 工具查询/变更 → 数据库终态 → `reward_report`。

这条链负责“事实是否正确”。核心文件是 `environment.py`。

### 4.2 模型交互链

系统提示与用户任务 → chat template → 模型生成 → 工具调用解析 → 环境执行 → 工具结果回填 → 下一轮生成。

这条链负责“模型怎样行动”。核心文件是 `rollout.py` 与 `transformers_policy.py`。

### 4.3 训练链

专家数据 → SFT adapter → 评测；或者以 SFT adapter 为起点 → GRPO rollout/reward → 参数更新 → 独立确认集评测。

这条链负责“模型怎样学习”。项目代码配置并调用 TRL，但 GRPO 的组内优势和损失计算主体属于第三方 TRL，不是本仓库自行实现。

## 5. 当前真实结论

根据 `docs/project_summary.md` 和 `docs/grpo_final_protocol.md`：

- 项目已经构建了可验证环境、数据生成、专家轨迹、SFT、GRPO 接线、评测与审计链。
- 项目发现并诊断过目标订单位置捷径、退货分支问题和 reason-code 训练覆盖不足。
- 最终受控 GRPO 实验没有稳定超过匹配的 SFT 基线。
- 因而项目的可信定位是“可验证 Tool-Agent 环境与后训练实验、策略捷径诊断”，不是“已证明 RL 显著增益”。

负结果不是项目失败。真正有价值的是：评价口径固定、基线匹配、失败可定位，而且没有为了得到更漂亮数字而不断改评分标准。

## 6. 一个端到端例子

以 `cancel_processing` 为例：

1. 生成器创建用户、两个订单、目标订单和专家计划。
2. Prompt 只告诉模型邮箱和业务请求，不直接把隐藏目标 ID 当答案喂给模型。
3. 模型调用 `lookup_user(email)`。
4. 环境返回 user_id，并记录该用户已被观察。
5. 模型调用 `list_orders(user_id)`，环境记录列出的 order_id。
6. 模型逐个调用 `get_order(order_id)`，目标订单才算 inspected。
7. 模型调用 `cancel_order(target_order_id)`，数据库把状态改为 cancelled，并建立待退款金额。
8. 模型调用 `issue_refund`，必须金额精确且退回原支付方式。
9. `_terminal_goal_satisfied` 检查取消状态、pending refund 为零、退款记录金额和方式正确。
10. `_goal_satisfied` 还要求没有 policy violation 且目标订单被检查过。

因此，“最后订单显示 cancelled”本身不够；如果模型跳过检查、退错金额或出现过违规调用，严格成功仍为 false。

## 7. 自测题与答案

### 题 1：为什么不用文本相似度判断成功？

答案：文本可能声称“已经退款”，却没有执行工具或数据库状态不正确。本项目用 SQLite 终态、退款记录、工具轨迹和业务规则联合判断，结果可复核。

### 题 2：专家轨迹 480/480 重放通过能证明模型 480/480 吗？

答案：不能。`replay_expert` 直接执行预先构造的专家计划，没有经过模型生成。它证明的是任务、工具和评分协议自洽。

### 题 3：为什么 GRPO 未提升仍值得保留？

答案：因为项目建立了匹配 SFT 基线、冻结确认集和停止门槛，并定位了位置捷径、退货边界与 reward/数据覆盖问题。这体现实验设计和诊断能力。

## 8. 面试表达

推荐说法：“我搭建了一个 SQLite 有状态零售 Tool-Agent 环境，把业务成功从文本判断改为终态、轨迹和政策合规的联合验证；随后做了 SFT 与受控 GRPO 对照。GRPO 没有稳定超过匹配 SFT，我按预设门槛停止，并通过位置探针和退货失败分析定位了数据覆盖与泛化问题。”
