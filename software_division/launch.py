"""Lanza una tarea con un perfil. Pensado para importarse: from software_division.launch import run_task"""

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from software_division.profiles import check_profile, get_profile, load_config, load_registry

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


def run_task(profile_name: str, task: str, *, cwd: str | Path | None = None, **overrides: dict) -> TaskResult:
    """Corre `task` con un perfil y devuelve el resultado.

    `overrides` pisa la config del perfil por sección: `agent={"mode": "yolo"}`, `environment={...}`, `model={...}`.
    Sin `cwd`, trabaja en la del perfil o en la carpeta actual. Lanza `UnknownProfile`, `TerminalRequired` o
    `ProfileNotReady` antes de gastar nada. Los errores del modelo durante la corrida se propagan.
    """
    if unknown := overrides.keys() - SECTIONS:
        raise TypeError(f"Secciones desconocidas: {sorted(unknown)}. Válidas: {sorted(SECTIONS)}")
    profile = get_profile(load_registry(), profile_name)
    config = recursive_merge(
        load_config(profile), overrides, {"environment": {"cwd": str(Path(cwd).resolve())}} if cwd else None
    )
    workdir = config["environment"].get("cwd") or os.getcwd()
    if not Path(workdir).is_dir():
        raise NotADirectoryError(f"La carpeta de trabajo no existe: {workdir}")
    yolo = config["agent"].get("mode") == "yolo"
    if not yolo and not (sys.stdin and sys.stdin.isatty()):
        raise TerminalRequired("El modo confirm necesita una terminal. Sin terminal, usá el modo yolo.")
    results = check_profile(profile, config)
    if not all(ok for ok, _ in results):
        raise ProfileNotReady(profile_name, results)

    agent = get_agent(
        get_model(config=config["model"]),
        get_environment(config["environment"], default_type="local"),
        config["agent"],
        default_type="default" if yolo else "interactive",  # el default no pregunta ni imprime
    )
    info = agent.run(task)
    return TaskResult(
        profile_name=profile_name,
        exit_status=info.get("exit_status", ""),
        submission=info.get("submission", ""),
        cost=agent.cost,
        n_calls=agent.n_calls,
        trajectory=agent.save(None),
    )
