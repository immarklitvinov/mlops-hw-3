"""Validate a config INSIDE the image before switching to it; print the release it would produce.

    python -m scripts.check_config candidate

Fails (exit 1) if the file is missing from the image (rebuild with `make up`), does not match the
schema, or points to a missing prompt. Nothing is started and nothing is written.
"""
import json
import os
import sys

from app.main import load_prompt
from app.release import fingerprint
from common.config import load_config
from common.settings import Settings


def main(name: str) -> int:
    s = Settings()
    try:
        cfg, cfg_sha = load_config(name, s.config_dir)
        _, prompt_sha = load_prompt(s.prompts_dir, cfg.prompts.system_version)
    except FileNotFoundError as e:
        print(f"config check FAILED: {e.filename} is not in the image (new file? run `make up` to rebuild)")
        return 1
    except Exception as e:  # schema errors
        print(f"config check FAILED: {type(e).__name__}: {e}")
        return 1
    rel = fingerprint(os.environ.get("GIT_SHA", s.git_sha), name, cfg, cfg_sha, prompt_sha)
    print(json.dumps({"config_ok": name, "release_id": rel["release_id"], "config_version": cfg.config_version,
                      "prompt": rel["prompt"]["version"], "model": rel["model"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "baseline"))
