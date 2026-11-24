# 06 Rollout、严格成功与 Reward

## 1. 一次 episode 的控制流

`src/toolrl/rollout.py::run_episode` 是模型评测时最重要的控制循环：

1. 创建新的 `RetailToolEnvironment` 并 reset。
2. 从任务 prompt 构造初始 messages。
3. 每一轮生成当前可用 tools。
4. 把 messages 和 tools 交给 policy。
5. 追加 assistant response。
6. 没有 tool_calls 时停止；否则逐个解析并执行工具。
7. 把工具结果作为 tool message 放回 messages。
8. 结束后读取 reward_report 和 trace，返回完整 episode 记录。

这个循环的关键是“模型每轮只看当前消息历史与工具结果”，而不是直接访问 SQLite 隐藏状态。

## 2. 工具调用错误如何被记录

rollout 处理三类边界错误：

- arguments 不是 dict：作为 invalid_tool_call 记录。
- 工具名不在当前 tool_map：作为 unknown tool 记录。
- Python 参数或环境调用抛出 TypeError/ValueError：记录外部调用失败。

真正的业务违规由 environment 工具内部通过 `_policy_error` 写入 trace。两类失败最终都可能让严格成功失败，但诊断标签不同。

## 3. 三个“成功”字段不是一回事

### terminal_goal_satisfied

只检查数据库终态。例如订单取消且退款完成、换货总价正确、退货批准并退款、或者升级记录存在且业务状态未变。

### target_order_inspected

目标订单确实通过允许的查询流程被检查。

### success

`_goal_satisfied` 要求：

- 整条 trace 没有任何 violation。
- 目标订单被检查。
- 数据库终态满足 goal。

因此 terminal=true 不蕴含 success=true。指标表中必须分别报告，不能用一个字段替代另一个。

## 4. Reward 中的诊断量

`reward_report` 同时给出：

- violations：失败/违规标签。
- steps：工具调用步数。
- valid_tool_rate：成功工具调用数 / 总工具调用数。
- efficient：严格成功且步数不超过 optimal_steps+1。
- progress：正确专家前缀长度 / optimal_steps。
- sparse、shaped、strict_shaped：三种奖励值。

valid_tool_rate 把“工具调用成功”当作局部有效，但它不等于策略正确。一个成功查询可能仍在检查错误订单。

## 5. 两种 shaped reward 的精确定义

`shaped`：

~~~text
无调用时：-0.2
否则：
    success ? 1.0 : -0.2
    + compliant ? 0.2 : -0.5
    + 0.1 * valid_tool_rate
    + efficient ? 0.1 : 0
    + success ? 0 : 0.4 * progress
~~~

`strict_shaped`：

~~~text
1.0 * success
+ 0.35 * terminal_goal_satisfied
+ 0.25 * target_order_inspected
+ compliant ? 0.20 : -0.50
+ success ? 0 : 0.20 * progress
- 0.05 * [steps > optimal_steps + 1]
~~~

方括号是指条件成立时取 1，否则取 0。sparse 则只有严格 success 才给 1，否则 0。

## 6. Reward 数值推演

以下全部是按当前代码公式进行的教学推演，不是某次训练日志。

### 例 A：完整成功

假设 success=true、terminal=true、target inspected=true、无违规、valid rate=1、步数 6 且 optimal_steps=5。

- shaped = 1 + 0.2 + 0.1 + 0.1 = 1.4。
- strict_shaped = 1 + 0.35 + 0.25 + 0.2 = 1.8。
- sparse = 1。

这里 6 步仍满足 efficient，因为条件是 steps ≤ optimal_steps+1。

### 例 B：前缀正确但没有完成

假设 progress=3/5，3 次工具均成功、无违规、终态不满足、目标已检查、步数未达到高效成功定义。

- shaped = -0.2 + 0.2 + 0.1 + 0 + 0.4×0.6 = 0.34。
- strict_shaped = 0 + 0 + 0.25 + 0.20 + 0.20×0.6 = 0.57。
- sparse = 0。

这说明 dense reward 鼓励部分正确进展；但对外的主结果仍应使用 strict success。

### 例 C：终态正确但之前发生一次无效调用

假设数据库终态正确、目标订单已检查、trace 中有一次 invalid_tool_call，其他 4 次调用成功；因此 success=false、compliant=false、valid rate=4/5、progress=0.8、步数未超限。

- shaped = -0.2 - 0.5 + 0.1×0.8 + 0.4×0.8 = -0.30。
- strict_shaped = 0 + 0.35 + 0.25 - 0.50 + 0.20×0.8 = 0.26。
- sparse = 0。

这个例子说明 dense reward 的分量可能使“严格失败”仍有正值。它可用于学习诊断信号，但不能把正 reward 当作成功；还需要审查它是否会鼓励不良轨迹。

## 7. 观察顺序为什么进入成功判定

环境不是只比较终态。`_target_order_inspected` 会查询 goal 的目标 order_id 是否在 `inspected_order_ids` 中。工具的数据库查询结果与 Python 观察集合共同构成可验证的“证据链”。

## 8. Reward Hacking 的分析框架

检查每个奖励项时问四个问题：

1. 该项是否可以脱离业务目标单独获得？
2. 它奖励的是目标行为，还是仅奖励工具调用成功？
3. 与最终 strict success 是否一致？
4. 在确认集上是否存在高 reward、低 success 的样本？

当前 reward_report 同时暴露多个分项，方便做相关性和反例分析。但“代码里有 strict_shaped”本身不证明它没有被投机利用；必须结合真实 rollout 和冻结集检查。

## 9. 自测题

问：terminal_goal_satisfied=true、success=false 最常见的代码原因是什么？

答：发生过 violation，或者目标订单没进入 inspected 集合。

问：valid_tool_rate=1 是否意味着策略合规？

答：不一定。所有工具调用可以成功执行，却仍选错订单、遗漏目标或走错业务分支。

问：简历能否把平均 shaped reward 写成成功率？

答：不能。两者量纲和含义不同；主指标应写 strict task success / policy compliance，并补充评分协议。

## 10. 面试追问

问：如果一个失败轨迹 strict_shaped 是正数，Reward 是否有 bug？

答：不一定，strict_shaped 是密集训练信号，正数可能来自 terminal、目标检查和 progress；它不应替代 strict success。是否构成坏激励需要比较高 reward 失败轨迹、训练梯度目标和确认集表现。
