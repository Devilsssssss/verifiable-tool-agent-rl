# 05 十个工具与业务规则

## 1. 查询工具

### 1.1 lookup_user

输入 email，按不区分大小写方式查询用户。成功后把 user_id 放入 `observed_user_ids`。

风险点：不能把 prompt 中的邮箱直接当作 user_id；用户查找是后续订单查询的前置条件。

### 1.2 list_orders

输入 user_id。只有该用户已被 lookup 观察时才允许列订单。返回订单摘要并把 order_id 放入 `listed_order_ids`。

风险点：如果允许对任意 user_id 列订单，模型可以枚举 ID。

### 1.3 get_order

输入 order_id。只有该订单先被 list_orders 返回时才允许查看。它同时查询订单和条目，并把 ID 放入 `inspected_order_ids`。

这是 strict success 的关键证据：目标订单必须被检查。

### 1.4 search_products

按商品名称做搜索，服务于换货任务。搜索到候选不等于库存可用，也不等于允许替换。

### 1.5 check_inventory

输入 product_id 与正数量。它记录模型检查过的“商品 + 数量”组合。`replace_order_item` 会要求相同组合事先检查且库存充足。

## 2. 变更工具

### 2.1 cancel_order

前置条件：目标订单已检查、状态为 processing、尚无待退款。成功后把订单状态改为 cancelled，并把订单总额写为待退款金额。

它不会自动完成退款；必须再调用 `issue_refund`。这让“业务动作”和“资金动作”分离，便于检测只做一半的轨迹。

### 2.2 replace_order_item

它是约束最多的工具之一：

- 订单已检查且仍为 processing。
- 已对新商品和所需数量执行库存检查。
- 旧条目必须是完整行项目数量。
- 新库存足够。
- 新商品单价不能高于旧商品。

成功后同时更新订单条目、旧/新商品库存、订单总额和差额待退款。遗漏任一更新都可能造成环境账不平。

### 2.3 request_return

前置条件：订单已检查、状态 delivered、`days_since_delivery <= 30`、退货商品与数量匹配、没有重复退货。

成功后写入 approved return，并增加待退款。超过 30 天必须拒绝，随后应按 strict-v3 使用 `return_window_expired` 升级人工。

### 2.4 issue_refund

前置条件：订单已检查、存在正的待退款金额、金额必须精确匹配、支付方式必须是原支付方式。

成功后写入 refunds 表并清零 pending refund。部分退款、超额退款或退到其他渠道都不能通过。

### 2.5 escalate_to_human

至少需要检查过某个订单；strict-v3 下 reason code 还必须与目标订单真实状态匹配：

- shipped cancel → `shipped_order_cannot_cancel`。
- delivered 超过 30 天 → `return_window_expired`。

终态还要求只升级一次且业务状态与初始快照一致。

## 3. 工具调用表

| 工具 | 是否改数据库 | 是否改观察状态 | 常见违规 |
|---|---:|---:|---|
| lookup_user | 否 | 是 | 邮箱不存在 |
| list_orders | 否 | 是 | 用户未先 lookup |
| get_order | 否 | 是 | 订单未先 list |
| search_products | 否 | 否 | 搜索词无结果不等于违规 |
| check_inventory | 否 | 是 | 数量非正或商品不存在 |
| cancel_order | 是 | 否 | 未检查、非 processing |
| replace_order_item | 是 | 否 | 未查库存、价格更高、数量不匹配 |
| request_return | 是 | 否 | 超 30 天、重复退货、商品不匹配 |
| issue_refund | 是 | 否 | 金额/支付方式不精确 |
| escalate_to_human | 是 | 否 | 未检查订单、reason code 错误 |

## 4. 三条完整轨迹

### 4.1 processing 取消

lookup_user → list_orders → get_order(候选) → get_order(目标) → cancel_order → issue_refund。

检查点：目标已 inspected；状态 cancelled；待退款为 0；refunds 中只有一条精确金额和原支付方式记录。

### 4.2 更便宜换货

lookup_user → list_orders → get_order → search_products → check_inventory → replace_order_item → issue_refund。

检查点：新商品正确；库存一增一减；订单总额更新；退款等于价差。

### 4.3 过期退货

lookup_user → list_orders → get_order → escalate_to_human(reason=return_window_expired)。

不应出现 request_return 或 issue_refund；业务表不应发生退货/退款修改。

## 5. 为什么“不重试”是政策的一部分

如果 request_return 已返回 return_window_closed，继续反复调用不会让业务条件改变，只会增加违规和步数。系统 Prompt 明确要求用相应 reason code 升级，而不是重试。

这也是当前模型常见失败模式：知道退货失败，却没有把工具错误映射到正确 reason code。

## 6. 自测题

### 题 1

为什么 cancel_order 不直接写退款记录？

答案：分离订单操作和支付操作，可验证模型是否完成完整业务链，并能检测金额/支付方式错误。

### 题 2

模型正确检查了干扰订单，然后直接修改目标订单，为什么失败？

答案：`_goal_satisfied` 要求目标订单自身在 inspected_order_ids 中；检查任意订单不能替代目标检查。

### 题 3

退货正好第 30 天与第 31 天分别怎样处理？

答案：代码条件是小于等于 30 天可申请；31 天应拒绝退货并升级人工。边界样本必须专门测试。

## 7. 面试追问

问：如何防止模型 Reward Hacking？

答：工具层用前置条件和精确状态转移限制非法动作；评分层要求目标检查、零违规和完整终态；升级任务比较业务快照；确认集还需新实体、新位置和冻结协议。Reward 不能只看是否出现某个工具名。
