from datetime import datetime
from pathlib import Path
import platform
import sys
import traceback


def setup_crash_logger(log_dir: Path = Path("logs"), run_name: str = "pipeline") -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"{run_name}_{ts}.log"

    def _excepthook(exc_type, exc_value, exc_tb):
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"\n=== CRASH REPORT ({datetime.now().isoformat()}) ===\n")
            f.write(f"Python: {sys.version} | Platform: {platform.platform()}\n")
            traceback.print_exception(exc_type, exc_value, exc_tb, file=f)
        sys.__excepthook__(exc_type, exc_value, exc_tb)

    sys.excepthook = _excepthook
    return log_path