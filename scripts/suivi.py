"""Suivi des calculs en cours : étape, avancement des plis, dernières MAE, échecs, GPU.

    python scripts/suivi.py            # un état
    python scripts/suivi.py --boucle   # se rafraîchit toutes les 30 s (Ctrl+C pour quitter)

Lit les journaux ``logs/pipeline_*.log`` écrits par les files de calcul (``scripts/pipeline_*.sh``).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"
STEP = re.compile(r"^== (.+?) (\w{3} \w{3} +\d+ [\d:]+ +\d{4})")
FOLD = re.compile(r"^\s+(.+?)\s+pli (\d{4}-\d{2}) : MAE\s+(\d+) MW")
TOTAL = re.compile(r"^(\S.*?)\s+MAE\s+(\d+) MW \| RMSE")
TRIAL = re.compile(r"^\[(\w+)\] essai\s+(\d+) : MAE dev\s+(\d+)")


def parse_date(text: str) -> datetime | None:
    try:
        return datetime.strptime(" ".join(text.split()), "%a %b %d %H:%M:%S %Y")
    except ValueError:
        return None


def duration(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h} h {m:02d} min" if h else f"{m} min {s:02d} s"


def status(log: Path) -> list[str]:
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    age = time.time() - log.stat().st_mtime
    steps = [(i, m) for i, line in enumerate(lines) if (m := STEP.match(line))]
    done = any(line.startswith("== fin") for line in lines)
    failures = [line for line in lines if line.startswith("ÉCHEC") or "Traceback" in line]
    stale = f"ARRÊTÉ ? (rien d'écrit depuis {duration(age)})"
    head = "TERMINÉ" if done else ("EN COURS" if age < 900 else stale)
    out = [f"■ {log.stem}  [{head}]"]
    if steps:
        i, m = steps[-1]
        start = parse_date(m.group(2))
        since = f" depuis {duration((datetime.now() - start).total_seconds())}" if start and not done else ""
        out.append(f"  étape {len(steps)} : {m.group(1)}{since}")
        current = lines[i + 1 :]
        folds = [f for line in current if (f := FOLD.match(line))]
        totals = [t for line in current if (t := TOTAL.match(line))]
        trials = [t for line in current if (t := TRIAL.match(line))]
        for t in totals[-4:]:
            out.append(f"    ✔ {t.group(1).strip():<40} MAE {t.group(2)} MW")
        if folds:
            f = folds[-1]
            n = sum(1 for g in folds if g.group(1) == f.group(1))
            out.append(f"    … {f.group(1)} : {n} pli(s), dernier {f.group(2)} = {f.group(3)} MW")
        if trials:
            t = trials[-1]
            best = min(int(x.group(3)) for x in trials if x.group(1) == t.group(1))
            out.append(f"    … Optuna {t.group(1)} : essai {t.group(2)}, meilleur {best} MW")
    out += [f"  ⚠ {f[:150]}" for f in failures[-3:]]
    return out


def gpu() -> str:
    if not shutil.which("nvidia-smi"):
        return "GPU : nvidia-smi absent"
    q = "utilization.gpu,memory.used,memory.total"
    try:
        r = subprocess.run(  # noqa: S603 - commande fixe
            ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=10,
        )
        u, used, total = (x.strip() for x in r.stdout.splitlines()[0].split(","))
        return f"GPU : {u} % utilisé, mémoire {used} / {total} Mo"
    except (OSError, IndexError, ValueError, subprocess.SubprocessError):
        return "GPU : état illisible"


def report() -> str:
    logs = sorted(LOGS.glob("pipeline_*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    recent = [p for p in logs if time.time() - p.stat().st_mtime < 6 * 3600] or logs[:2]
    parts = [f"Suivi des calculs — {datetime.now():%H:%M:%S}", gpu(), ""]
    for log in recent:
        parts += status(log) + [""]
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--boucle", action="store_true", help="rafraîchit toutes les 30 s")
    args = parser.parse_args()
    while True:
        text = report()
        if args.boucle:
            os.system("cls" if os.name == "nt" else "clear")  # noqa: S605 - commande fixe
        print(text, flush=True)
        if not args.boucle:
            break
        time.sleep(30)


if __name__ == "__main__":
    main()
