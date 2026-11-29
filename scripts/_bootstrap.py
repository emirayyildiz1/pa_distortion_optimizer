"""Scriptlerin `python scripts/xxx.py` ile proje kökünden çalışabilmesi için import yolunu ayarlar."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Windows konsolunda Türkçe karakterler için
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # pragma: no cover
    pass
