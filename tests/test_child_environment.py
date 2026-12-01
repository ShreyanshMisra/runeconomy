from __future__ import annotations

import re

from runeconomy.child_environment import CHILD_ENV_ALLOWLIST, child_environment


def test_credentials_are_dropped_unless_passed_through() -> None:
    source = {
        "PATH": "/usr/bin",
        "OPENAI_API_KEY": "sk-secret",
        "GITHUB_TOKEN": "ghp-secret",
        "AWS_SECRET_ACCESS_KEY": "aws-secret",
        "HF_TOKEN": "hf-secret",
        "UV_PUBLISH_TOKEN": "uv-secret",
        "UV_INDEX_PRIVATE_PASSWORD": "uv-secret",
    }
    assert child_environment(source) == {"PATH": "/usr/bin"}
    passed = child_environment({**source, "RUNECONOMY_PASSTHROUGH_ENV": " OPENAI_API_KEY ,HF_TOKEN"})
    assert passed["OPENAI_API_KEY"] == "sk-secret"
    assert passed["HF_TOKEN"] == "hf-secret"
    assert "GITHUB_TOKEN" not in passed


def test_empty_passthrough_names_are_ignored() -> None:
    environment = child_environment({"": "odd", "PATH": "/bin", "RUNECONOMY_PASSTHROUGH_ENV": ",, ,"})
    assert "" not in environment
    assert environment["PATH"] == "/bin"


def test_tooling_variables_are_kept() -> None:
    kept = {
        "SSL_CERT_FILE": "/etc/ssl/cert.pem",
        "SSL_CERT_DIR": "/etc/ssl/certs",
        "REQUESTS_CA_BUNDLE": "/etc/ssl/corp.pem",
        "CURL_CA_BUNDLE": "/etc/ssl/corp.pem",
        "NODE_EXTRA_CA_CERTS": "/etc/ssl/corp.pem",
        "HTTPS_PROXY": "http://proxy:3128",
        "https_proxy": "http://proxy:3128",
        "NO_PROXY": "localhost",
        "USER": "dev",
        "SHELL": "/bin/zsh",
        "TERM": "xterm",
        "TZ": "UTC",
        "PYTHONPATH": "/src",
        "PYTHONUTF8": "1",
        "XDG_CACHE_HOME": "/cache",
        "UV_CACHE_DIR": "/cache/uv",
        "CONDA_PREFIX": "/opt/conda",
        "LC_ALL": "C.UTF-8",
        "TEMP": "C:\\Temp",
        "USERPROFILE": "C:\\Users\\dev",
        "COMSPEC": "C:\\Windows\\system32\\cmd.exe",
        "RUNECONOMY_TASK_PATH": "/tmp/task.json",
    }
    assert child_environment(kept) == kept


def test_allowlist_contains_nothing_credential_like() -> None:
    assert isinstance(CHILD_ENV_ALLOWLIST, frozenset)
    pattern = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)|^(AWS|GITHUB)_", re.IGNORECASE)
    assert [name for name in CHILD_ENV_ALLOWLIST if pattern.search(name)] == []
