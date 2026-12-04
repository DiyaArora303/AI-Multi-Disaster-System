"""Decompresses data_science/data_pipeline/processed/flood.npy.gz to flood.npy."""

import gzip
import hashlib
import os

CHUNK = 64 * 1024 * 1024
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GZ_PATH = os.path.join(REPO_ROOT, "data_science", "data_pipeline", "processed", "flood.npy.gz")
OUT_PATH = os.path.join(REPO_ROOT, "data_science", "data_pipeline", "processed", "flood.npy")


def main() -> None:
    if not os.path.isfile(GZ_PATH):
        raise FileNotFoundError(f"Missing compressed archive: {GZ_PATH}")
    h = hashlib.sha256()
    total = 0
    with gzip.open(GZ_PATH, "rb") as fin, open(OUT_PATH, "wb") as fout:
        while True:
            buf = fin.read(CHUNK)
            if not buf:
                break
            fout.write(buf)
            h.update(buf)
            total += len(buf)
    print(f"Restored {OUT_PATH} ({total / (1024 * 1024):.2f} MB) | sha256={h.hexdigest()}")


if __name__ == "__main__":
    main()
