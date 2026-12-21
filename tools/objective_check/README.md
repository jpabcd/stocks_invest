# 目标函数可视化检验（`tools.objective_check`）

用于肉眼核验 `dca_model` 的单日加减仓价值目标函数（`V_buy / V_sell`）是否符合直觉，并与旧版 `R / (MAE + σ0)` 进行同屏对比。

生成自包含的离线 Plotly HTML 报告（不联网、不修改训练结果），包含 4 个视图：
1. **价格曲线着色 + 分项拆解**：按 `V_buy`（绿）/ 中性缓冲带（灰）/ `V_sell`（红）着色，并拆解 `r_harm` 与 `-λ · UI_down`。
2. **十分位单调性**：把所有交易日按得分分 10 组（D1→D10），对比未来 60/120/250/500 日真实收益率与胜率（新版 vs 旧版）。
3. **上帝视角上限回测（Oracle Test）**：把事后目标函数直接接入 `dca_model.portfolio.simulate`（相同 `1 元/天` 资金池与手续费约束），对比固定定投。
4. **假绿点 / 假红点散点**：高亮得分高但未来实际反向的交易日，便于悬停定位盲区。

## 运行方式（仓库根目录）

```powershell
# 默认检验养殖业指数 reports/livestock.csv，输出 reports/objective_check_livestock.html
.\.env\Scripts\python.exe -m tools.objective_check --open

# 检验沪深 300
.\.env\Scripts\python.exe -m tools.objective_check --csv reports/csi300.csv --open

# 自定义输出路径或手续费
.\.env\Scripts\python.exe -m tools.objective_check --csv reports/livestock.csv --cost 0.001 --output reports/my_check.html
```
