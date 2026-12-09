"""兼容当前编辑器入口：直接运行即可采集并生成交互报告。"""

from pork_research.cli import main


if __name__ == "__main__":
	raise SystemExit(main())
