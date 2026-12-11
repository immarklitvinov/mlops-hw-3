"""Download the embedding model, pinned to an exact revision.

Run once on the host (`make model`); docker-compose mounts the directory read-only.
A fixed revision means the same text always gets the same vector, offline.
"""
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
FILES = ["onnx/model.onnx", "tokenizer.json", "config.json"]


def main(target: Path) -> int:
    marker = target / "REVISION"
    if marker.exists() and marker.read_text().strip() == REVISION and all((target / f).is_file() for f in FILES):
        print(f"{REPO}@{REVISION[:7]} already present in {target}")
        return 0
    path = snapshot_download(repo_id=REPO, revision=REVISION, allow_patterns=FILES, local_dir=target)
    for name in FILES:
        if not (Path(path) / name).is_file():
            print(f"missing {name} in {path}")
            return 1
    (Path(path) / "REVISION").write_text(REVISION + "\n")
    print(f"{REPO}@{REVISION[:7]} -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("models/multilingual-e5-small")))
