# eval_shop 指标口径

## GMV

GMV 口径：已支付（orders.status = 'paid'）订单的 amount 合计。
不含退款（refunded）与未支付（pending）订单。

## 客单价

客单价口径：已支付订单的 amount 平均值（AVG），分母为订单数而非客户数。

## 订单状态取值

orders.status 取值：paid = 已支付，refunded = 已退款，pending = 未支付。

## 数据字典

orders.status: 订单状态
orders.amount: 订单金额
orders.created_at: 下单时间
customers.name: 客户名称
customers.city: 城市
products.category: 商品类目
products.name: 商品名称
