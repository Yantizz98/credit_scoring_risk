"""Точка входа для воспроизводимого обучения, в том числе в Docker."""

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from credit_risk.modeling import train  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Сравнение моделей кредитного риска")
    parser.add_argument("--input", type=Path, default=ROOT / "data/processed/model_input.csv")
    parser.add_argument("--audit", type=Path, default=ROOT / "data/processed/audit_input.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/model")
    args = parser.parse_args()
    train(args.input, args.output, args.report, args.audit)


if __name__ == "__main__":
    main()
