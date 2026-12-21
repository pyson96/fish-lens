"""
Install the exported app model (output/onnx/fish_lens) into the Android app as a selectable version.

The app keeps up to KEEP model versions side by side and lets the user pick one:
    <app>/app/src/main/assets/models/<YYMMDD>/{detector.onnx, classifier.onnx, labels.json, pipeline.json, model_info.json}
The newest version (largest name) is the app's default. When there are more than KEEP versions, the oldest are
removed from the app; each is copied to output/backup/model_<YYMMDD>/app_assets/ first, so nothing is lost.

Usage:
    python install_app_models.py                         # output/onnx/fish_lens as today's version
    python install_app_models.py --version 261203
    python install_app_models.py --from output/backup/model_261130/app_assets --version 261130
    python install_app_models.py --list
"""

import argparse
import json
import shutil
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP = Path(r"F:\AndroidStudioProjects\fishlens")
FILES = ["detector.onnx", "classifier.onnx", "labels.json", "pipeline.json"]
KEEP = 3


def models_dir(app: Path) -> Path:
    return app / "app" / "src" / "main" / "assets" / "models"


def versions(app: Path) -> list[str]:
    d = models_dir(app)
    return sorted((p.name for p in d.iterdir() if p.is_dir()), reverse=True) if d.is_dir() else []


def info(src: Path, version: str) -> dict:
    labels = json.loads((src / "labels.json").read_text(encoding="utf-8"))
    pipe = json.loads((src / "pipeline.json").read_text(encoding="utf-8"))
    out = dict(version=version, classes=len(labels), trained_at=pipe.get("trained_at", ""))
    # app-style accuracy of this model (eval_pipeline.py), when the export is the current training output and
    # eval_pipeline.py ran after that training: a model trained without iNat photos (--sites coex) cannot be scored by
    # it, and must not carry the numbers of the model before
    strat = ROOT / "output" / "detector" / "dinov2_vits14_336" / "pipeline_strategies.json"
    fresh = not out["trained_at"] or strat.exists() and \
        strat.stat().st_mtime > datetime.fromisoformat(out["trained_at"]).timestamp()
    if src.resolve() == (ROOT / "output" / "onnx" / "fish_lens").resolve() and strat.exists() and fresh:
        s = json.loads(strat.read_text(encoding="utf-8")).get("full+main", {})
        if s:
            out["top1"], out["top5"] = round(s["top1"], 3), round(s["top5"], 3)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="src", type=Path, default=ROOT / "output" / "onnx" / "fish_lens")
    ap.add_argument("--version", default=date.today().strftime("%y%m%d"))
    ap.add_argument("--app", type=Path, default=APP)
    ap.add_argument("--keep", type=int, default=KEEP)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    if a.list:
        for v in versions(a.app):
            print(v, (models_dir(a.app) / v / "model_info.json").read_text(encoding="utf-8").strip())
        return
    missing = [f for f in FILES if not (a.src / f).exists()]
    if missing:
        raise SystemExit(f"{a.src}: missing {missing}")

    dst = models_dir(a.app) / a.version
    dst.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        shutil.copy2(a.src / f, dst / f)
        assert (dst / f).stat().st_size == (a.src / f).stat().st_size, f
    (dst / "model_info.json").write_text(json.dumps(info(a.src, a.version), ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    print(f"installed {a.version} -> {dst}")

    # the app used to read the model from the assets root
    root = dst.parent.parent
    for f in FILES:
        if (root / f).exists():
            (root / f).unlink()
            print(f"removed old assets/{f}")

    for old in versions(a.app)[a.keep:]:
        src = models_dir(a.app) / old
        bak = ROOT / "output" / "backup" / f"model_{old}" / "app_assets"
        if not all((bak / f).exists() and (bak / f).stat().st_size == (src / f).stat().st_size for f in FILES):
            bak.mkdir(parents=True, exist_ok=True)
            for f in FILES + ["model_info.json"]:
                if (src / f).exists():
                    shutil.copy2(src / f, bak / f)
        shutil.rmtree(src)
        print(f"removed {old} from the app (backup: {bak})")
    print("app versions:", versions(a.app))


if __name__ == "__main__":
    main()
