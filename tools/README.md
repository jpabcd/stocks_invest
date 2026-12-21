# 辅助工具目录（`tools/`）

本目录存放独立于主看板（`pork_research`）和主力定投模型（`dca_model`）之外的辅助研究与诊断 app，每个 app 各自一个子目录，均可在仓库根目录通过 `python -m tools.<app名称>` 运行：

| 目录 | 用途 | 常用命令（仓库根目录） |
| :--- | :--- | :--- |
| [objective_check](objective_check/README.md) | 定投目标函数（`V_buy / V_sell`）交互式可视化检验（热力着色、十分位单调性、上帝视角回测、假绿点散点） | `.\.env\Scripts\python.exe -m tools.objective_check --open` |
| [price_forecast](price_forecast/) | 走势范围预测试验（仅用价格预测未来 5～250 日分布并与基准滚动比较） | `.\.env\Scripts\python.exe -m tools.price_forecast` |
| [independent_dca](independent_dca/README.md) | 独立月度定投规则对照与代理研究实验 | `.\.env\Scripts\python.exe -m tools.independent_dca.review` |
