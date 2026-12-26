"""Verificación independiente, en el mismo entorno donde trabajó el agente. Solo observa: no corrige ni toca git."""

import os
import shlex
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass, field

from minisweagent import Environment
from minisweagent.environments.docker import DockerEnvironment

VERIFY_TIMEOUT = 300
GIT_TIMEOUT = 60
GRACE = 15  # margen para que `docker exec` devuelva el resultado de un proceso ya cortado adentro
NOT_EXECUTABLE = {126, 127}  # códigos del shell: sin permiso de ejecución / no encontrado

# Sin locks, hooks ni fsmonitor: git no debe escribir en el repo ni ejecutar nada de su config
GIT = "LC_ALL=C GIT_OPTIONAL_LOCKS=0 git -c core.hooksPath=/dev/null -c core.fsmonitor=false -c color.ui=false -c core.quotePath=false"


@dataclass
class Check:
    name: str
    command: str | None = None
    status: str = "skipped"
    """passed, failed, skipped, error o timeout."""
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    duration: float = 0.0
    timeout: float | None = None
    detail: str = ""


@dataclass
class GitReport:
    status: str = "skipped"
    """completed, error o skipped (no es un repo). Es informativo: no entra en el veredicto."""
    detail: str = ""
    changes: list[str] = field(default_factory=list)
    """Archivos que cambió la tarea, como `git diff --name-status`. No incluye los ignorados por .gitignore."""
    diff: str = ""
    staged_diff: str = ""
    """Lo que la tarea cambió en el índice (staged)."""
    status_before: str = ""
    """`git status --short` completo, con los cambios previos incluidos."""
    status_after: str = ""
    head_before: str = ""
    head_after: str = ""
    changed_by_checks: list[str] = field(default_factory=list)
    """Archivos que modificaron los comandos de verificación."""


@dataclass
class Verification:
    git: GitReport
    tests: Check
    lint: Check

    @property
    def checks(self) -> list[Check]:
        return [self.tests, self.lint]

    @property
    def passed(self) -> bool | None:
        """None si no hay ningún check configurado: no se verificó nada."""
        configured = [c for c in self.checks if c.command]
        return all(c.status == "passed" for c in configured) if configured else None


def _run(env: Environment, command: str, timeout: float) -> Check:
    """No usa `env.execute`: mezcla stdout con stderr, reacciona a la frase de cierre y no corta procesos en Docker."""
    in_docker = isinstance(env, DockerEnvironment)
    if in_docker:
        variables = [arg for k, v in env.config.env.items() for arg in ("-e", f"{k}={v}")]
        limit = ["timeout", "-s", "KILL", str(timeout)]
        prefix = [env.config.executable, "exec", "-w", env.config.cwd, *variables, env.container_id]
        kwargs = {"args": [*prefix, *limit, *env.config.interpreter, command]}
    else:
        environ = env._filtered_environ() if hasattr(env, "_filtered_environ") else os.environ
        kwargs = {"args": command, "shell": True, "cwd": env.config.cwd or None, "env": environ | env.config.env}

    check = Check(name="", command=command, timeout=timeout)
    start = time.monotonic()
    try:
        process = subprocess.Popen(
            **kwargs,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
    except OSError as e:
        check.status, check.detail = "error", f"No se pudo ejecutar: {e}"
        return check
    timed_out = False
    try:
        check.stdout, check.stderr = process.communicate(timeout=timeout + GRACE if in_docker else timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(process.pid, signal.SIGKILL)
        try:
            check.stdout, check.stderr = process.communicate(timeout=GRACE)
        except subprocess.TimeoutExpired:  # un proceso que se separó del grupo retiene la salida
            check.detail = "Quedó un proceso en segundo plano; se perdió la salida. "
    except BaseException:  # Ctrl-C no le llega al proceso, porque está en otra sesión
        os.killpg(process.pid, signal.SIGKILL)
        raise
    check.duration = round(time.monotonic() - start, 3)
    check.exit_code = process.returncode

    if timed_out or (in_docker and check.exit_code == 137 and check.duration >= timeout):
        check.status, check.exit_code = "timeout", None
        check.detail += f"Superó el límite de {timeout:g} s"
    elif check.exit_code == 0:
        check.status = "passed"
    elif in_docker and not _container_running(env):
        check.status, check.detail = "error", "El container ya no está corriendo"
    elif check.exit_code in NOT_EXECUTABLE:
        check.status, check.detail = "error", "Comando no encontrado o no ejecutable"
    else:
        check.status = "failed"
    return check


def _container_running(env: DockerEnvironment) -> bool:
    cmd = [env.config.executable, "inspect", "-f", "{{.State.Running}}", env.container_id]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=GRACE).stdout.strip() == "true"


class GitError(RuntimeError):
    """Un comando de git falló."""


@dataclass
class Snapshot:
    head: str
    staged: str
    worktree: str
    status: str


class GitTracker:
    """Saca fotos del repo como árboles de git, con índice y objetos en una carpeta temporal fuera del repo.

    Comparar dos fotos da exactamente lo que cambió entre ellas, sin importar qué estaba modificado antes.
    Todo corre en el entorno del agente: hacerlo en el host dejaría que un `.git/config` editado escape de Docker.
    """

    def __init__(self, env: Environment, *, exclude: str | None = None):
        """`exclude`: ruta relativa a la carpeta de trabajo que no es del agente (la trayectoria)."""
        self.env = env
        self.exclude = exclude
        self.report = GitReport()
        self.tmp = ""
        self.before: Snapshot | None = None
        self.after: Snapshot | None = None

    def start(self) -> None:
        probe = _run(self.env, f"{GIT} rev-parse --is-inside-work-tree", GIT_TIMEOUT)
        if "not a git repository" in probe.stderr or probe.stdout.strip() == "false":
            self.report.detail = "La carpeta de trabajo no es la raíz de un repo git visible desde el entorno"
            return
        try:
            self.tmp = self._sh("mktemp -d").strip()
            self.before = self._snapshot()
        except GitError as e:
            self.report.status, self.report.detail = "error", str(e)

    def finish(self) -> None:
        """Guarda lo que cambió la tarea. Se llama antes de los checks, para no atribuirle lo que generen."""
        if not self.before:
            return
        try:
            self.after = self._snapshot()
            self.report = GitReport(
                status="completed",
                changes=self._changes(self.before.worktree, self.after.worktree),
                diff=self._diff(self.before.worktree, self.after.worktree),
                staged_diff=self._diff(self.before.staged, self.after.staged),
                status_before=self.before.status,
                status_after=self.after.status,
                head_before=self.before.head,
                head_after=self.after.head,
            )
        except GitError as e:
            self.report.status, self.report.detail = "error", str(e)

    def after_checks(self) -> None:
        if self.report.status != "completed":
            return
        try:
            self.report.changed_by_checks = self._changes(self.after.worktree, self._snapshot().worktree)
        except GitError as e:
            self.report.detail = f"No se pudo comprobar si los checks modificaron archivos: {e}"

    def cleanup(self) -> None:
        if self.tmp and not isinstance(self.env, DockerEnvironment):  # en Docker se va con el container
            shutil.rmtree(self.tmp, ignore_errors=True)

    def _sh(self, script: str) -> str:
        result = _run(self.env, script, GIT_TIMEOUT)
        if result.status != "passed":
            raise GitError(result.stderr.strip() or result.detail or f"git salió con {result.exit_code}")
        return result.stdout

    def _snapshot(self) -> Snapshot:
        index = shlex.quote(f"{self.tmp}/index")
        out = self._sh(f"""set -e
real_index=$({GIT} rev-parse --path-format=absolute --git-path index)
status=$({GIT} status --short)
head=$({GIT} rev-parse -q --verify HEAD || true)
{self._objects()}
cd "$({GIT} rev-parse --show-toplevel)"
rm -f {index}
if [ -f "$real_index" ]; then cp "$real_index" {index}; fi
export GIT_INDEX_FILE={index}
staged=$({GIT} write-tree)
{GIT} add -A
worktree=$({GIT} write-tree)
printf '%s\\n' "$head" "$staged" "$worktree" "$status"
""")
        head, staged, worktree, status = out.split("\n", 3)
        return Snapshot(head, staged, worktree, status.rstrip("\n"))

    def _objects(self) -> str:
        objects = shlex.quote(f"{self.tmp}/objects")
        return f"""real_objects=$({GIT} rev-parse --path-format=absolute --git-path objects)
mkdir -p {objects}
export GIT_OBJECT_DIRECTORY={objects} GIT_ALTERNATE_OBJECT_DIRECTORIES="$real_objects\""""

    def _diff(self, old: str, new: str, *options: str) -> str:
        paths = f"-- :/ {shlex.quote(f':(exclude){self.exclude}')}" if self.exclude else ""
        flags = " ".join(("--no-ext-diff", "--no-textconv", "--no-relative", *options))
        return self._sh(f"set -e\n{self._objects()}\n{GIT} diff {flags} {old} {new} {paths}")

    def _changes(self, old: str, new: str) -> list[str]:
        return self._diff(old, new, "--name-status", "--no-renames").splitlines()


def verify(
    env: Environment, git: GitTracker, *, finished: bool, test_cmd: str | None, lint_cmd: str | None, timeout: float
) -> Verification:
    git.finish()
    checks = {}
    for name, command in {"tests": test_cmd, "lint": lint_cmd}.items():
        if not command:
            checks[name] = Check(name, detail="No configurado")
        elif not finished:
            checks[name] = Check(name, command, timeout=timeout, detail="El agente no terminó la tarea")
        else:
            checks[name] = _run(env, command, timeout)
            checks[name].name = name
    if finished and (test_cmd or lint_cmd):
        git.after_checks()
    return Verification(git=git.report, **checks)
