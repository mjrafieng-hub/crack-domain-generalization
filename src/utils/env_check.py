import argparse  # برای خواندن آرگومان‌های خط فرمان (مثل مسیر فایل config)
import random    # کتابخانه استاندارد پایتون برای تولید اعداد تصادفی
import sys       # برای خواندن نسخه دقیق پایتون
from pathlib import Path  # برای کار استاندارد و امن با مسیر فایل‌ها

import numpy as np  # کتابخانه محاسبات ماتریسی
import torch        # فریم‌ورک یادگیری عمیق (PyTorch)
import yaml         # برای خواندن فایل تنظیمات YAML


def set_seed(seed: int) -> None:
    """ثابت کردن بذر تصادفی در تمام کتابخانه‌های اصلی برای بازتولیدپذیری."""
    random.seed(seed)            # ثابت کردن تصادفی‌سازی پایتون
    np.random.seed(seed)         # ثابت کردن تصادفی‌سازی NumPy
    torch.manual_seed(seed)      # ثابت کردن تصادفی‌سازی PyTorch روی CPU
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)  # ثابت کردن روی GPU (در صورت وجود)


def main() -> None:
    # تعریف آرگومان --config تا هیچ مسیر ثابتی (hardcode) در کد نباشد
    parser = argparse.ArgumentParser(description="بررسی محیط و بازتولیدپذیری پروژه")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="مسیر فایل تنظیمات YAML",
    )
    args = parser.parse_args()

    # خواندن فایل YAML
    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # استخراج seed و تنظیم آن
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    # تشخیص خودکار دستگاه پردازشی (GPU در صورت وجود، وگرنه CPU)
    cuda_ok = torch.cuda.is_available()
    if cfg.get("device", "auto") == "auto":
        active_device = "cuda" if cuda_ok else "cpu"
    else:
        active_device = cfg["device"]

    # چاپ گزارش خلاصه محیط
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
