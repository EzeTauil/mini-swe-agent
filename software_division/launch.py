"""Lanza una tarea con un perfil. Pensado para importarse: from software_division.launch import run_task"""

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from software_division.profiles import (
    DOCKER_IMAGE,
    REPO_ROOT,
    check_docker,
    check_profile,
    get_profile,
    load_config,
    load_registry,
)

from minisweagent.agents import get_agent
from minisweagent.environments import get_environment
from minisweagent.models import get_model
from minisweagent.utils.serialize import recursive_merge

SECTIONS = {"agent", "environment", "model"}


class ProfileNotReady(RuntimeError):
    """El perfil no pasó los chequeos: no se lanzó nada."""

    def __init__(self, profile_name: str, results: list[tuple[bool, str]]):
        self.profile_name = profile_name
        self.results = results
        super().__init__(f"El perfil '{profile_name}' no está listo: {'; '.join(m for ok, m in results if not ok)}")


class TerminalRequired(RuntimeError):
    """El modo pide confirmar cada comando y no hay una terminal donde preguntar."""


class UnsafeWorkdir(RuntimeError):
    """La carpeta de trabajo le daría al agente acceso al fork o al home."""


@dataclass
class TaskResult:
    profile_name: str
    exit_status: str
    submission: str
    cost: float
    n_calls: int
    trajectory: dict

    @property
    def success(self) -> bool:
        """El agente dio la tarea por terminada. No garantiza que esté bien hecha."""
        return self.exit_status == "Submitted"


def check_workdir(workdir: Path, *, yolo: bool, use_docker: bool) -> None:
    """Barrera: en yolo no se toca el fork; en yolo o Docker no se expone el home."""
    if yolo and (workdir.is_relative_to(REPO_ROOT) or REPO_ROOT.is_relative_to(workdir)):
        raise UnsafeWorkdir(
            f"En modo yolo la carpeta de trabajo no puede estar dentro del fork ni contenerlo: {workdir}"
        )
    if (yolo or use_docker) and Path.home().resolve().is_relative_to(workdir):
        raise UnsafeWorkdir(f"La carpeta de trabajo no puede ser tu home ni contenerlo: {workdir}")


def docker_config(environment: dict, workdir: Path) -> dict:
    """Config del sandbox: del host entra solo `workdir`; del perfil, solo `env` (valores fijos) y `timeout`."""
    return {
        "environment_class": "docker",
        "image": DOCKER_IMAGE,
        "cwd": "/workspace",
        "env": {**environment.get("env", {}), "HOME": "/tmp"},
        "forward_env": [],
        "run_args": [
            "--rm",
            "--init",
            "--user",
            f"{os.getuid()}:{os.getgid()}",  # si no, los archivos creados quedan a nombre de root en el host
            "--security-opt",
            "no-new-privileges",
            "--mount",
            f"type=bind,source={workdir},target=/workspace",
        ],
        **({"timeout": environment["timeout"]} if "timeout" in environment else {}),
    }


def run_task(
    profile_name: str,
    task: str,
    *,
    cwd: str | Path | None = None,
    use_docker: bool | None = None,
    **overrides: dict,
) -> TaskResult:
    """Corre `task` con un perfil y devuelve el resultado.

    `overrides` pisa la config del perfil por sección: `agent={"mode": "yolo"}`, `environment={...}`, `model={...}`.
    Sin `cwd`, trabaja en la del perfil o en la carpeta actual. `use_docker=None` usa Docker solo en modo yolo; con
    Docker, de `environment` solo cuentan `cwd`, `env` y `timeout`. Lanza `UnknownProfile`, `UnsafeWorkdir`,
    `TerminalRequired` o `ProfileNotReady` antes de gastar nada. Los errores del modelo durante la corrida se propagan.
    """
    if unknown := overrides.keys() - SECTIONS:
        raise TypeError(f"Secciones desconocidas: {sorted(unknown)}. Válidas: {sorted(SECTIONS)}")
    profile = get_profile(load_registry(), profile_name)
    config = recursive_merge(
        load_config(profile), overrides, {"environment": {"cwd": str(Path(cwd).resolve())}} if cwd else None
    )
    workdir = Path(config["environment"].get("cwd") or os.getcwd()).resolve()
    if not workdir.is_dir():
        raise NotADirectoryError(f"La carpeta de trabajo no existe: {workdir}")
    yolo = config["agent"].get("mode") == "yolo"
    if use_docker is None:
        use_docker = yolo
    check_workdir(workdir, yolo=yolo, use_docker=use_docker)
    if not yolo and not (sys.stdin and sys.stdin.isatty()):
        raise TerminalRequired("El modo confirm necesita una terminal. Sin terminal, usá el modo yolo.")
    results = check_profile(profile, config) + (check_docker() if use_docker else [])
    if not all(ok for ok, _ in results):
        raise ProfileNotReady(profile_name, results)

    model = get_model(config=config["model"])
    environment = docker_config(config["environment"], workdir) if use_docker else config["environment"]
    env = get_environment(environment, default_type="local")
    try:
        # el agente default no pregunta ni imprime
        agent = get_agent(model, env, config["agent"], default_type="default" if yolo else "interactive")
        info = agent.run(task)
    finally:
        if use_docker:
            env.cleanup()
    return TaskResult(
        profile_name=profile_name,
        exit_status=info.get("exit_status", ""),
        submission=info.get("submission", ""),
        cost=agent.cost,
        n_calls=agent.n_calls,
        trajectory=agent.save(None),
    )
