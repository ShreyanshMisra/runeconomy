"""Environment passed to trusted local agent and evaluator subprocesses.

Only non-secret variables that ordinary tools need are inherited. Credentials
(API keys, tokens, cloud and CI secrets) are dropped unless the operator names
them in ``RUNECONOMY_PASSTHROUGH_ENV`` (comma-separated).
"""

from __future__ import annotations

import os
from typing import Mapping

CHILD_ENV_ALLOWLIST = frozenset(
    {
        # Process basics.
        "PATH", "HOME", "USER", "LOGNAME", "SHELL", "TERM", "TZ", "LANG", "TMPDIR",
        # Python and environment managers.
        "VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONPATH", "PYTHONIOENCODING", "PYTHONUTF8",
        # TLS trust stores (paths, not secrets).
        "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "NODE_EXTRA_CA_CERTS",
        # Corporate proxies. These URLs can embed credentials
        # (http://user:pass@proxy); they are still passed because agents behind
        # a proxy cannot reach anything without them.
        "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy",
        # Windows essentials.
        "SYSTEMROOT", "SystemRoot", "TEMP", "TMP", "USERPROFILE", "APPDATA", "LOCALAPPDATA",
        "COMSPEC", "PATHEXT", "WINDIR", "PROGRAMDATA", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE",
        # RunEconomy's own endpoint hint.
        "VLLM_BASE_URL",
    }
)
CHILD_ENV_PREFIXES = ("LC_", "XDG_", "UV_", "RUNECONOMY_")
# Prefix families such as UV_* also hold secrets (UV_PUBLISH_TOKEN,
# UV_INDEX_<NAME>_PASSWORD); names containing these markers are dropped
# unless passed through explicitly.
_SECRET_MARKERS = ("TOKEN", "PASSWORD", "SECRET", "CREDENTIAL", "KEY", "AUTH")
PASSTHROUGH_VARIABLE = "RUNECONOMY_PASSTHROUGH_ENV"


def _prefix_allowed(name: str) -> bool:
    if name.startswith("RUNECONOMY_"):
        return True
    return name.startswith(CHILD_ENV_PREFIXES) and not any(marker in name.upper() for marker in _SECRET_MARKERS)


def child_environment(source: Mapping[str, str] | None = None) -> dict[str, str]:
    source = os.environ if source is None else source
    passthrough = {name.strip() for name in source.get(PASSTHROUGH_VARIABLE, "").split(",")} - {""}
    allowed = CHILD_ENV_ALLOWLIST | passthrough
    return {
        name: value
        for name, value in source.items()
        if name in allowed or _prefix_allowed(name)
    }
