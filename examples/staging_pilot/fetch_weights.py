"""Download the two public reference GGUF files and verify each published run digest."""

import argparse
import hashlib
import os
from pathlib import Path
import tempfile
import urllib.request

REVISION = "9217f5db79a29953eb74d5343926648285ec7e67"
PINS = {
    "q8_0": "ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e",
    "q4_k_m": "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
}


def fetch(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for quant, expected in PINS.items():
        name = f"qwen2.5-0.5b-instruct-{quant}.gguf"
        dest = directory / name
        if dest.exists():
            with dest.open("rb") as existing:
                if hashlib.file_digest(existing, "sha256").hexdigest() == expected:
                    print(f"Verified {name}")
                    continue
            raise ValueError(f"Existing {name} differs from the reference weights")
        url = f"https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/{REVISION}/{name}"
        fd, temporary = tempfile.mkstemp(dir=directory)
        try:
            with (
                os.fdopen(fd, "wb") as target,
                urllib.request.urlopen(url, timeout=90) as response,
            ):
                digest = hashlib.sha256()
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    digest.update(chunk)
                    target.write(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(
                    f"Downloaded {name} differs from the reference weights"
                )
            os.link(temporary, dest)
        finally:
            Path(temporary).unlink(missing_ok=True)
        print(f"Verified {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    fetch(parser.parse_args().directory)
