# 独立定投研究模型 v1.0 · 统一 `1 元/交易日` 标准

本模块独立于 `pork_research`，使用你显式选择的因果参考 CSV，在**统一固定 `base = 1.00 元 / 有效目标交易日`（零期初资金）**标准下，滚动比较**回撤约束策略、纯 XIRR 选参和固定定投**。

**不接交易接口、不修改上游采集模块、不联网、不自动下单，也不保证未来盈利。**

---

## 1. 为什么固定 `1 元/交易日` 标准（不再需要其他 base）

在零期初现金与零期初持仓下，整个定投账户的现金、持仓、买卖额、手续费与净收益对每日入金 `base` **严格一阶齐次（线性等比缩放）**：
- 修改 `base`（如 100 或 1000）**完全不改变**策略仓位、XIRR 年化、净值年化 TWR 和最大回撤，只会放大金额数字。
- 固定 **`DAILY_BASE = 1.0` 元/有效目标交易日** 后，所有指标一目了然：
  - **累计投入本金（元）= 实际入金交易日数**（首日为信号起点不入金，第 2 个有效目标交易日起每日入金 `1.00` 元，休市日不入金）。
  - **单日买卖额（元/天）= 当日定投倍数 `multiple`**：
    - `+1.00`：买入 1 份标准日定投
    - `+1.60`：低配加仓，买入 1.6 倍日定投
    - `0.00`：暂停交易，当日 1 元留存现金
    - `-0.50`：超配分批减仓，赎回 0.5 倍回流现金（卖出回款留在账户现金中，不计作新外部本金）
  - 实盘若按个人日预算 $B$ 元/交易日定投，回测本金与收益金额直接乘以 $B$ 即可，年化率与回撤保持完全一致。

---

## 2. 算法结构：输入 → 特征 → 策略 → 执行 → 输出

### 2.1 输入（显式数据契约）
- **目标资产（`target`）**：含 `date` 与正值价格列（默认 `reports/livestock.csv`），截断至 `as_of`。
- **参考序列（`references`，默认空列表 `[]`）**：每条须显式声明 `name`、`path`、`column`、`lag_days`（发布延迟自然日）、`max_age_days`（最大有效观测日龄，$\ge \text{lag\_days}$）与 `positive`（正值序列用变化率，利差等可负序列设为 `false` 用差值）。禁止未来端点插值序列。

### 2.2 因果特征（`dca_model/data.py`）
仅在目标交易日向过去查找已过发布延迟且未过期的观测，无前视泄漏：
- **目标自身特征（5 项）**：20 / 65 / 130 交易日收益率、65 日收益波动率、130 日滚动高点回撤。
- **每条参考序列特征（4 项）**：当前可用值、20 / 65 目标交易日变化、最多 750 目标交易日滚动分位（至少 130 点）。
- 仅当所有目标特征与所选参考特征均有效时，该交易日标记为 `eligible` 可产生信号。

### 2.3 仓位策略、价值目标函数与滚动训练（`dca_model/objective.py`, `policy.py`, `training.py`）
- **参考仓位映射**：
  $$z_t = \operatorname{clip}\!\left(\frac{x_t - \mu}{\sigma}, -3, 3\right), \quad s_t = \operatorname{clip}(w^\top z_t + b, -12, 12)$$
  $$w^*_t = w_{\min} + (w_{\max} - w_{\min}) \cdot \operatorname{sigmoid}(s_t) \in [w_{\min}, w_{\max}]$$
- **主目标函数（对数调和收益 − 双向水下痛感，`dca_harmonic_ulcer_utility`）**：
  - 在未来窗口 $[t+\delta+1, t+\delta+H]$（默认 $H=120,\ \delta=1$）内，以调和均价计算相对未来等额定投的超额对数收益 $r_t$，以 Ulcer Index 计算双向水下痛感 $\text{UI}_{\text{down}}(t),\ \text{UI}_{\text{up}}(t)$：
    $$V_{\text{buy}}(t) = r_t - \lambda_b \cdot \text{UI}_{\text{down}}(t), \qquad V_{\text{sell}}(t) = -r_t - 2c - \lambda_s \cdot \text{UI}_{\text{up}}(t)$$
  - 两式恒满足 $V_{\text{buy}}(t) + V_{\text{sell}}(t) \le 0$（加仓区与减仓区严格互斥）；候选按相对中性仓位 $w_{\text{neutral}}$ 的偏离程度对 $V_{\text{buy}} / V_{\text{sell}}$ 求平均效用排序（中性仓位得分为 `0`）。
- **双层时间隔离滚动寻优（含 `H + entry_lag` 隔离带）**：
  - 外层每隔 `refit_weeks`（默认 26 周）推进一次滚动折，首折前要求至少 `min_train_weeks`（默认 156 周）有效历史。
  - 每折仅使用严格早于外层测试起点的历史数据，切分为内层训练段与尾部 `validation_days`（默认 380 自然日，训练与验证跨度均须 $\ge 365$ 天）。
  - 训练标签仅在 `split` 之前的价格切片内计算，验证标签仅在 `cutoff` 之前的价格切片内计算，因此训练/验证边界及 `cutoff` 前**自动保留至少 `H + entry_lag` 个交易日的隔离带（Purge）**；成熟样本不足 20 日时退回固定定投。
  - 标准化参数 $(\mu, \sigma)$ 仅在隔离带之前的内层训练段拟合。训练按平均价值效用排序，取前 5 名和中性候选进入验证；验证效用须严格大于 `1e-12`（即跑赢中性基线），否则该折执行固定定投。纯 XIRR 对照沿用扣费后期末财富选参。
  - 总曲线连续持有账户；逐折诊断独立从零资金、相同价格与入金日历起算，最后一个信号在下一交易日结算（若有），逐折收益不应相加。

### 2.4 `1 元/天` 持续定投执行层（`dca_model/portfolio.py`）
前一日有效信号 $w^*_{t-1}$ 在当日注入 `1.00` 元后按收盘价代理执行：
- **理论请求买卖额（元/天）**：
  $$q_{\text{req}} = 1.0 \times \left(1 + \frac{w^*_{t-1} - w_{\text{cur}}}{\text{tilt\_band}}\right)$$
  当实际仓位等于参考仓位时正常定投 `1.00` 元/天；每低于参考仓位 1 个 `tilt_band`（默认 5 个百分点）多买 `1.00` 元/天，每高于 1 个带宽少买 `1.00` 元/天，明显超配时转为分批卖出。
- **多重资金守恒硬约束（取最严值）**：
  - 单日买入上限：`min(max_buy_multiple, 可用现金 × max_cash_buy_fraction / (1+费率), 总资产 × max_trade_fraction, 计费后不突破 max_weight 的剩余空间)`
  - 单日卖出上限：`min(max_sell_multiple, 持仓市值 × max_holding_sell_fraction, 总资产 × max_trade_fraction)`
  - 严禁透支借钱、严禁做空、严禁单次全仓买入或清仓卖出。

### 2.5 输出产物（`data/dca_model/<时间戳>/`）
- `manifest.json`（`schema_version: 3`）：冻结配置、数据 SHA256、三条策略的完整指标、相对固定定投的超额比较及每折回撤约束、结果和回退审计。已有纯 XIRR 模型仍可查看和预测。
- `policy.json`：最终策略标准化参数、线性系数与内层验证审计（纯 JSON，无二进制黑盒依赖）。
- `oos_signals.csv`：逐日参考仓位、固定定投回退标记与所属折号；回退日不执行主动参考仓位。
- `backtest_policy.csv` / `backtest_fixed_dca.csv` / `backtest_pure_xirr.csv`：三种方法的逐日 `1 元/天` 完整账本。
- `feature_importance.csv`：各特征带符号标准化系数 `coef`（正增配、负减配）与绝对权重占比 `importance`。
- `decision_log.csv` / `decision_summary.json`：1 / 3 / 6 / 12 个自然月事后反事实单次交易增益评估。

---

## 3. 配置文件说明（`dca_config.json`）

已彻底移除自定义 `base`、执行周期、死区再平衡及辅助回归树等冗余字段，仅保留职责清晰的核心参数：

```json
{
  "target": {
    "name": "livestock",
    "path": "reports/livestock.csv",
    "column": "value",
    "max_age_days": 7
  },
  "references": [],
  "walk_forward": {
    "min_train_weeks": 156,
    "refit_weeks": 26,
    "validation_days": 380,
    "search_candidates": 48
  },
  "objective": {
    "horizon": 120,
    "lam_buy": 0.5,
    "lam_sell": 0.5,
    "entry_lag": 1,
    "back_weighted": false
  },
  "execution": {
    "min_weight": 0.1,
    "neutral_weight": 0.5,
    "max_weight": 0.8,
    "tilt_band": 0.05,
    "max_buy_multiple": 2.0,
    "max_sell_multiple": 1.0,
    "max_cash_buy_fraction": 0.25,
    "max_holding_sell_fraction": 0.1,
    "max_trade_fraction": 0.1,
    "fee_rate": 0.001,
    "cash_annual_rate": 0.0
  },
  "output_dir": "data/dca_model"
}
```

---

## 4. 使用方式

### 方式一：可视化看板工作台（推荐）
双击项目根目录 [../启动看板.cmd](../启动看板.cmd)，进入 **“定投策略与样本外回测工作台”**：
1. 在 **Y** 区看固定的回测目标价格（养殖业指数，用于成交与估值，不是监督标签）；在 **X** 区看始终使用的目标历史特征，并按需勾选附加曲线、核对延迟和有效期。直接双击离线 HTML 无法勾选；在本机服务页面操作。空 CSV、缺文件或禁用曲线会显示原因；
2. 设置截止日与单日买/卖倍数上限，点击 **“按 1 元/天 标准训练并评估策略”**；
3. 选择已保存模型，核对它实际使用的 Y、X 曲线和完整特征列（不随当前勾选变化），再查看相对 `1 元/天` 固定定投的超额 XIRR、超额净收益、最大回撤对比、超额收益曲线与逐日资金明细；
4. 在“自选时间段回测”选择已保存模型的样本外日期区间，从零资金重新模拟三种策略，查看期末净收益、超额、回撤、每日买卖及曲线。首个区间内交易日为信号起点，次日开始入金；周末等非交易日向区间内取实际交易日。使用保存的滚动样本外信号和价格，不是将最终策略回放到训练期；结果不是连续账户曲线的简单截取。数据修订、发布延迟假设及样本外选择仍可能影响有效性；
5. 点击 **“生成最新标准建议”**（无需填写 `base`，留空账户即基于模型延续的 `1 元/天` 标准模拟账户直接给出今日买卖额/倍数）。建议下方用白话列出**理由**（参考仓位与实际仓位的差距、影响最大的几项指标及方向；固定定投时说明未采用主动策略的原因）和**当前风险状况**（近期波动在历史中的位置、距近 6 个月高点的回落）。风险状况只作提示，不改变买卖额。

### 方式二：命令行（CLI）
```powershell
# 1. 查看可选 CSV
python -m dca_model list-data

# 2. 生成包含指定参考数据的配置
python -m dca_model select --reference hog_weekly corn_futures --output dca_my_config.json

# 3. 按 1 元/天 标准滚动训练与回测
python -m dca_model --config dca_my_config.json train --as-of 2026-12-10

# 4. 生成今日 1 元/天 标准建议（默认使用延续的标准模拟账户，无需输入 base）
python -m dca_model predict --model data/dca_model/实际时间戳 --as-of 2026-12-10
```

---

## 5. 测试验证

```powershell
python -m pytest tests/test_daily_funding.py tests/test_continuous_dca.py tests/test_dca_annualized.py tests/test_dca_model.py tests/test_decision_attribution.py tests/test_model_app.py -q
```