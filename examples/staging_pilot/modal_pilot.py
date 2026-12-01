"""Run one private, time-bounded staging pilot on a Modal A10 GPU."""

import hashlib
import json
from pathlib import Path
import subprocess
import time

import modal


ROOT = Path(__file__).resolve().parent.parent.parent
IMAGE = "ghcr.io/ggml-org/llama.cpp@sha256:9657fea0d58c2019f01c090d587ea6cdb42488e2699f58954209c00a6a588d9f"
MODEL_REVISION = "9217f5db79a29953eb74d5343926648285ec7e67"
SECONDS = 900
# Public Modal on-demand rates, dollars per second. One GPU, hard CPU and RAM limits.
RATE = 0.000306 + 4 * 0.0000131 + 16 * 0.00000222
app = modal.App("runeconomy-staging-reference")
image = (
    modal.Image.from_registry(IMAGE, add_python="3.12")
    .entrypoint([])
    .apt_install("curl", "build-essential", "pkg-config", "ca-certificates")
    .uv_pip_install(
        "smolagents==1.26.0", "openai==2.54.0", "httpx==0.29.0", "jsonschema>=4.23,<5"
    )
    .run_commands(
        "curl --fail --silent --show-error https://sh.rustup.rs -o /tmp/install-rust.sh",
        "sh /tmp/install-rust.sh -y --profile minimal --default-toolchain 1.100.1",
    )
    .add_local_file(
        ROOT / "gateway/Cargo.toml", "/opt/pilot/gateway/Cargo.toml", copy=True
    )
    .add_local_file(
        ROOT / "gateway/Cargo.lock", "/opt/pilot/gateway/Cargo.lock", copy=True
    )
    .add_local_dir(ROOT / "gateway/src", "/opt/pilot/gateway/src", copy=True)
    .run_commands(
        "cd /opt/pilot/gateway && /root/.cargo/bin/cargo build --release --locked"
    )
    .env({"PYTHONPATH": "/opt/pilot"})
    .add_local_dir(
        ROOT / "src/runeconomy",
        "/opt/pilot/runeconomy",
        ignore=["__pycache__/**", "*.pyc"],
    )
    .add_local_file(ROOT / "examples/staging_pilot/run.py", "/opt/pilot/run.py")
    .add_local_file(ROOT / "examples/staging_pilot/fixture.py", "/opt/pilot/fixture.py")
    .add_local_file(
        ROOT / "examples/staging_pilot/serve_pair.py", "/opt/pilot/serve_pair.py"
    )
)


@app.function(
    image=image,
    gpu="A10",
    cpu=(2, 4),
    memory=(8192, 16384),
    timeout=SECONDS,
    max_containers=1,
    retries=0,
    scaledown_window=2,
)
def compare():
    import sys
    import urllib.request

    started = time.monotonic()
    root = Path("/tmp/runeconomy")
    root.mkdir(mode=0o700)
    for quant, pin in [
        ("q8_0", "ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e"),
        ("q4_k_m", "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"),
    ]:
        url = f"https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/{MODEL_REVISION}/qwen2.5-0.5b-instruct-{quant}.gguf"
        dest = root / quant
        h = hashlib.sha256()
        with (
            urllib.request.urlopen(url, timeout=60) as source,
            dest.open("xb") as target,
        ):
            while chunk := source.read(1024 * 1024):
                h.update(chunk)
                target.write(chunk)
        if h.hexdigest() != pin:
            raise ValueError("weight digest mismatch")
    result_dir = root / "result"
    subprocess.run(
        [
            sys.executable,
            "/opt/pilot/serve_pair.py",
            "--server",
            "/app/llama-server",
            "--baseline",
            root / "q8_0",
            "--candidate",
            root / "q4_k_m",
            "--gateway",
            "/opt/pilot/gateway/target/release/runeconomy-gateway",
            "--pairs",
            "8",
            "--output",
            result_dir,
        ],
        check=True,
        timeout=540,
    )
    elapsed = time.monotonic() - started
    device = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).strip()
    return {
        "image": IMAGE,
        "gpu": device,
        "work_seconds": elapsed,
        "work_compute_estimate_at_resource_limits_usd": elapsed * RATE,
        "summary": json.loads((result_dir / "comparison/summary.json").read_text()),
        "deployment": json.loads((result_dir / "deployment.json").read_text()),
    }


@app.local_entrypoint()
def main(output: str):
    target = Path(output)
    if target.exists():
        raise FileExistsError("choose a new aggregate output path")
    result = compare.remote()
    with target.open("x") as stream:
        json.dump(result, stream, indent=2)
