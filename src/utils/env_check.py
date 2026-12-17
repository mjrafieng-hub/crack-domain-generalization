import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml


def set_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    # Parse config path from CLI to avoid hardcoded file paths
    parser = argparse.ArgumentParser(description="Environment and reproducibility check")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML configuration file",
    )
    args = parser.parse_args()

    # Load YAML config as a Python dictionary
    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Read and apply random seed
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    # Resolve compute device (GPU if available, otherwise CPU)
    cuda_ok = torch.cuda.is_available()
    if cfg.get("device", "auto") == "auto":
        active_device = "cuda" if cuda_ok else "cpu"
    else:
        active_device = cfg["device"]

    # Print diagnostic summary
    print("=" * 45)
    print("  Environment Report — crack-domain-gen (P0)")
    print("=" * 45)
    print(f"  Python  : {sys.version.split()[0]}")
    print(f"  PyTorch : {torch.__version__}")
    print(f"  CUDA    : {cuda_ok}")
    print(f"  Device  : {active_device}")
    print(f"  Seed    : {seed}")
    print("=" * 45)


if __name__ == "__main__":
    main()
EOF
