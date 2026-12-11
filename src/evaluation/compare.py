"""make eval-compare A=reports/eval/<baseline run> B=reports/eval/<candidate run> [OUT=reports/eval/compare.md]"""
import argparse
import json
from pathlib import Path

from evaluation.report import compare


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--out")
    args = ap.parse_args()
    a, b = Path(args.a), Path(args.b)
    ma, mb = (json.loads((p / "manifest.json").read_text()) for p in (a, b))
    sa, sb = (json.loads((p / "summary.json").read_text()) for p in (a, b))
    if sorted(ma["cases"]) != sorted(mb["cases"]) or ma["repeats"] != mb["repeats"]:
        print("WARNING: runs differ in cases or repeats; the comparison is not like for like")
    diff = {k: (ma["agent"].get(k), mb["agent"].get(k)) for k in ma["agent"] if ma["agent"].get(k) != mb["agent"].get(k)}
    diff |= {"config_sha256": (ma["config"]["sha256"], mb["config"]["sha256"])}
    text = compare(sa, sb, ma["config"]["name"], mb["config"]["name"])
    text += "\nОтличия конфигураций по манифестам:\n\n" + "\n".join(f"- {k}: {v[0]} → {v[1]}" for k, v in diff.items()) + "\n"
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
