"""构建合法的多出生种子scalefix训练集，不读取p5000或任何P格。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from station_rl.augment_zs4 import build_augmented_zs4


if __name__ == "__main__":
    manifest = build_augmented_zs4(ROOT)
    print("AUGMENTED_DATA_DONE", manifest["output"],
          "episodes", manifest["episodes"], "tiers", manifest["tier_counts"],
          "sha256", manifest["sha256"])
