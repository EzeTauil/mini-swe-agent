"""LocalEnvironment que no expone las variables de entorno con nombre de secreto. No es un sandbox."""

import os
import platform
from typing import Any

from minisweagent.environments.local import LocalEnvironment, _run
from minisweagent.utils.serialize import recursive_merge


class FilteredLocalEnvironment(LocalEnvironment):
    secret_patterns: tuple[str, ...] = (
        "KEY",
        "TOKEN",
        "SECRET",
        "PASSWORD",
        "PASSWD",
        "CREDENTIAL",
        "AUTH",
        "APIKEY",
    )
    """Se quita toda variable cuyo nombre contenga alguno de estos textos (sin distinguir mayúsculas).
    Para dejar pasar una, definirla en `environment.env` (ojo: ese bloque se guarda en la trayectoria)."""
    secret_suffixes: tuple[str, ...] = ("_PAT",)
    """Igual que `secret_patterns`, pero solo al final del nombre (así `_PAT` no quita las `*_PATH`)."""

    def _filtered_environ(self) -> dict[str, str]:
        patterns = [p.upper() for p in self.secret_patterns]
        suffixes = tuple(s.upper() for s in self.secret_suffixes)
        return {
            k: v
            for k, v in os.environ.items()
            if not any(p in k.upper() for p in patterns) and not k.upper().endswith(suffixes)
        }

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        """Copia de LocalEnvironment.execute: solo cambia el entorno que recibe `_run`."""
        command = action.get("command", "")
        cwd = cwd or self.config.cwd or os.getcwd()
        try:
            result = _run(command, cwd, self._filtered_environ() | self.config.env, timeout or self.config.timeout)
            output = {"output": result.stdout, "returncode": result.returncode, "exception_info": ""}
        except Exception as e:
            raw_output = getattr(e, "output", None)
            raw_output = (
                raw_output.decode("utf-8", errors="replace") if isinstance(raw_output, bytes) else (raw_output or "")
            )
            output = {
                "output": raw_output,
                "returncode": -1,
                "exception_info": f"An error occurred while executing the command: {e}",
                "extra": {"exception_type": type(e).__name__, "exception": str(e)},
            }
        self._check_finished(output)
        return output

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return recursive_merge(
            self.config.model_dump(), platform.uname()._asdict(), self._filtered_environ(), kwargs
        )
