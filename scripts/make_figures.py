"""生成报告插图：实际逻辑在 src/visualize.py。"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.visualize import main

if __name__ == "__main__":
    main()
