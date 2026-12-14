"""快捷运行入口：等价于 textkit 命令行工具.

用法：
    python run.py demo
    python run.py predict --text "湖人队夺得总冠军"
"""
import sys

from textkit.cli import main

if __name__ == "__main__":
    sys.exit(main())
