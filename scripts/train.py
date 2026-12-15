"""训练入口脚本：实际逻辑在 src/train.py。"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.train import main

if __name__ == "__main__":
    main()
