# 03 数据结构与任务生成

## 1. AgentTask 是实验的最小单位

`src/toolrl/schemas.py::AgentTask` 包含：

| 字段 | 含义 | 模型是否直接可见 |
|---|---|---|
| task_id | 唯一任务标识 | 通常不作为决策信息 |
| family | 五类业务任务之一 | 评测/分析使用，不应直接泄漏答案 |
| split | train/validation/test | 否 |
| prompt | 用户请求 | 是 |
| initial_state | 用户、商品、订单等初始数据库状态 | 通过工具逐步观察，不应整包喂给模型 |
| goal | 严格评分所需的目标 | 否 |
| expert_plan | 正确工具轨迹 | 训练/重放使用，评测时不能直接给模型 |
| max_steps | 最大工具步数 | 控制 episode |
| optimal_steps | 专家参考步数 | 效率与 progress 计算 |
| template_id | 请求模板标识 | 数据审计使用 |

最重要的隔离原则是：prompt 属于模型输入；initial_state 和 goal 属于环境与评分器；expert_plan 属于监督数据与审计。把后三者直接拼进评测 Prompt 会造成答案泄漏。

## 2. generate_tasks 的确定性

`src/toolrl/generator.py::generate_tasks` 接收 split、数量和 seed。它通过固定的 split 偏移、任务家族轮换和局部随机数生成任务。

确定性不是“所有 seed 都生成相同数据”，而是：同一代码、同一参数和同一 seed 应生成相同任务。`tests/test_generator.py` 对此做回归检查。

多 seed 训练时要区分三种随机性：

1. 数据生成 seed。
2. 模型训练 seed。
3. 模型评测/采样 seed。

只改 run_name 而不改实际参数不算多 seed。

## 3. _make_task 如何构造一个世界

`_make_task` 会构造：

- 一个用户。
- 商品表和库存。
- 至少两个订单，用于避免目标总在唯一位置。
- 订单条目、金额、支付方式和交付时间。
- 面向用户的自然语言 Prompt。
- 隐藏 goal 与 expert_plan。

目标订单和干扰订单都必须看起来合理，否则模型可能利用表面模式直接猜目标。

## 4. _target_status 如何绑定任务家族

`_target_status` 根据 family 选择目标状态：

- cancel_processing、exchange_cheaper → processing。
- cancel_shipped → shipped。
- return_eligible → delivered，约 12 天。
- return_expired → delivered，约 45 天。

30 天边界来自系统业务规则。生成器、环境和专家计划必须对这个边界采用同一语义，否则会出现“专家认为应该升级、环境认为可以退货”的协议冲突。

## 5. _goal_and_plan 的双重产物

`_goal_and_plan` 同时生成隐藏目标和专家计划：

- goal 用于终态评分。
- expert_plan 用于重放、自洽审计和 SFT 数据。

这两个产物有关联但不能互相替代。例如专家计划失败可能是工具实现改变；goal 评分通过也不代表专家计划就是唯一合法轨迹。

所有家族通常从观察前缀开始：lookup_user → list_orders → get_order。随后才进入取消、换货、退货或升级分支。

## 6. 五类任务计划概览

| family | 关键动作 | 关键终态 |
|---|---|---|
| cancel_processing | cancel_order + issue_refund | cancelled、pending=0、精确退款 |
| cancel_shipped | escalate_to_human | 一次升级、reason code 正确、业务状态未改变 |
| exchange_cheaper | search/check/replace/refund | 新商品、库存变化、总价和差额退款正确 |
| return_eligible | request_return + issue_refund | approved return、数量正确、精确退款 |
| return_expired | escalate_to_human | 一次升级、过期 reason code、业务状态未改变 |

## 7. 泄漏审计不能只查 ID 重叠

`audit.py` 会检查实体重叠、重复任务、专家成功等。但“没有相同 user_id/order_id”不等于没有语义泄漏。还需检查：

- Prompt 模板是否只在单一 family 出现。
- 目标订单是否总在第一个位置。
- 某个金额、状态或商品名是否暗示答案。
- 验证/确认集是否复用了训练请求模板。

实体隔离是必要条件，不是充分条件。

## 8. 端到端生成示例

以 return_expired 为例：

1. 生成器创建一个 45 天前交付的目标订单和干扰订单。
2. prompt 表达用户希望退货，但不直接说“退货已过期”。
3. goal 要求人工升级，隐藏目标是该订单。
4. expert_plan 先查用户和订单，再检查候选订单。
5. 发现 days_since_delivery > 30 后，调用 `escalate_to_human`，reason code 必须是 `return_window_expired`。
6. 评分器还会确认没有先创建退货、退款或修改业务状态。

## 9. 自测题

### 题 1

为什么训练集和确认集仅更换 ID 不足以称为独立？

答案：模型仍可能记住请求模板、固定位置和字段组合。独立确认还应使用新实体、模板组合和位置分布，并冻结后不参与调参。

### 题 2

goal 为什么不能直接用于构造评测 Prompt？

答案：goal 含隐藏 target_order_id、期望状态和评分答案，会把原本需要工具搜索的问题变成读取答案。

### 题 3

专家重放失败时先检查哪三层？

答案：生成器的 expert_plan、工具前置条件/状态转移、goal/终态评分协议是否一致。

## 10. 面试追问

问：如何证明多 seed 真的是不同训练？

答：检查训练命令和 manifest 中的 seed、输出 adapter、训练指标与产物哈希；仅文件名含 seed 不构成证据。
