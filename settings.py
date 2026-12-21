"""Load local configuration without overriding the process environment."""
import os


def load_env(path):
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        key = key.strip()
        if separator and key:
            os.environ.setdefault(key, value.strip().strip('"').strip("'"))
