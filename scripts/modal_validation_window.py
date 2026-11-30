"""Command-line access to the optional Modal validation window."""
from runeconomy.provisioners.modal import (
    autoscaler_minimum, main, resolve_server, set_autoscaler_minimum, validation_window, wait_until_healthy,
)

__all__ = ["autoscaler_minimum", "main", "resolve_server", "set_autoscaler_minimum", "validation_window", "wait_until_healthy"]

if __name__ == "__main__":
    raise SystemExit(main())
