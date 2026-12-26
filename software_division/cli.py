"""CLI de perfiles. Uso, desde la raíz del repo: .venv/bin/python -m software_division.cli list"""

from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from software_division.launch import ProfileNotReady, TerminalRequired, UnsafeWorkdir, run_task
from software_division.profiles import UnknownProfile, check_profile, get_profile, load_config, load_registry
from software_division.verify import Verification

ICONS = {"local": "🖥", "nube": "☁"}
CHECK_STYLES = {
    "passed": "[green]✓ pasó[/green]",
    "failed": "[red]✗ falló[/red]",
    "error": "[red]✗ error[/red]",
    "timeout": "[red]✗ timeout[/red]",
    "skipped": "[yellow]– omitido[/yellow]",
}
OUTPUT_LINES = 15

app = typer.Typer(help="Perfiles de modelo de software_division.", no_args_is_help=True)
console = Console(highlight=False)


def find_profile(registry: dict, name: str) -> dict:
    try:
        return get_profile(registry, name)
    except UnknownProfile as e:
        raise typer.BadParameter(str(e)) from e


def print_results(results: list[tuple[bool, str]]) -> None:
    for ok, message in results:
        console.print(f"  {'[green]✓[/green]' if ok else '[red]✗[/red]'} {message}")


def print_verification(verification: Verification) -> None:
    git = verification.git
    console.print("\n[bold]Verificación[/bold]")
    if git.status == "completed":
        console.print(f"  git: la tarea cambió {len(git.changes)} archivo(s)")
        for change in git.changes:
            console.print(f"    {escape(change.expandtabs(2))}")
        if git.staged_diff:
            console.print("    La tarea también modificó el índice (staged).")
        if git.head_before != git.head_after:
            console.print(f"    HEAD cambió: {git.head_before[:8] or '(sin commits)'} → {git.head_after[:8]}")
    else:
        console.print(f"  git: {'error' if git.status == 'error' else 'omitido'} ({escape(git.detail)})")
    for check in verification.checks:
        ran = check.status != "skipped"
        info = f"{escape(check.command)} ({check.duration:.1f} s)" if ran else check.detail
        console.print(f"  {check.name}: {CHECK_STYLES[check.status]} {info}")
        if ran and check.status != "passed":
            console.print(f"    {check.detail or f'Código de salida: {check.exit_code}'}")
            for line in (check.stdout + check.stderr).splitlines()[-OUTPUT_LINES:]:
                console.print(f"    │ {escape(line)}")
    if git.changed_by_checks:
        console.print("  [yellow]Aviso:[/yellow] los comandos de verificación modificaron archivos:")
        for change in git.changed_by_checks:
            console.print(f"    {escape(change.expandtabs(2))}")


@app.command("list")
def list_profiles() -> None:
    """Muestra los perfiles disponibles."""
    registry = load_registry()
    table = Table("Perfil", "Tipo", "Descripción", "Default")
    for name, profile in registry["profiles"].items():
        tipo = profile["tipo"]
        table.add_row(name, f"{ICONS[tipo]} {tipo}", profile["descripcion"], "✔" if name == registry["default"] else "")
    console.print(table)


@app.command()
def show(name: str = typer.Argument(..., metavar="PERFIL")) -> None:
    """Muestra el detalle de un perfil."""
    registry = load_registry()
    profile = find_profile(registry, name)
    config = load_config(profile)
    console.print(f"{ICONS[profile['tipo']]} [bold]{name}[/bold]{' (default)' if name == registry['default'] else ''}")
    console.print(f"Tipo:        {profile['tipo']}")
    console.print(f"Descripción: {profile['descripcion']}")
    console.print(f"Modelo:      {config['model']['model_name']}")
    console.print("Configs (en orden):")
    for i, spec in enumerate(profile["configs"], 1):
        console.print(f"  {i}. {spec}")


@app.command()
def check(name: str | None = typer.Argument(None, metavar="PERFIL", show_default=False)) -> None:
    """Valida que un perfil (o todos) esté listo para usarse, sin llamadas pagas. Sale con 1 si alguno no lo está."""
    registry = load_registry()
    profiles = {name: find_profile(registry, name)} if name else registry["profiles"]
    all_ready = True
    for profile_name, profile in profiles.items():
        results = check_profile(profile, load_config(profile))
        ready = all(ok for ok, _ in results)
        all_ready &= ready
        console.print(f"{ICONS[profile['tipo']]} [bold]{profile_name}[/bold]")
        print_results(results)
        console.print(f"  Veredicto: {'[bold green]listo[/bold green]' if ready else '[bold red]no listo[/bold red]'}\n")
    if not all_ready:
        raise typer.Exit(1)


@app.command()
def run(
    name: str = typer.Argument(..., metavar="PERFIL"),
    task: str = typer.Argument(..., metavar="TAREA"),
    cwd: Path = typer.Option(
        None, "--cwd", exists=True, file_okay=False, help="Carpeta de trabajo del agente (default: la actual)."
    ),
    yolo: bool = typer.Option(False, "--yolo", help="Ejecuta los comandos sin pedir permiso."),
    docker: bool = typer.Option(
        None, "--docker/--no-docker", help="Corre en un container o en tu máquina (default: container solo en yolo)."
    ),
    test_cmd: str = typer.Option(None, "--test-cmd", help="Tests a correr al final, en el mismo entorno."),
    lint_cmd: str = typer.Option(None, "--lint-cmd", help="Lint a correr al final, en el mismo entorno."),
    verify_timeout: float = typer.Option(
        None, "--verify-timeout", min=1, help="Segundos para cada comando de verificación (default: 300)."
    ),
    output: Path = typer.Option(None, "-o", "--output", help="Guarda la trayectoria en este archivo."),
) -> None:
    """Lanza una tarea con un perfil, si está listo. Sale con 0 si el agente terminó y no falló ninguna verificación."""
    profile = find_profile(load_registry(), name)
    yolo = yolo or load_config(profile)["agent"].get("mode") == "yolo"
    workdir = (cwd or Path.cwd()).resolve()
    docker = yolo if docker is None else docker
    agent = {"mode": "yolo", "agent_class": "interactive", "confirm_exit": False} if yolo else {}
    if output:
        agent["output_path"] = str(output)
    console.print(f"Carpeta de trabajo: {workdir}")
    console.print(f"Entorno: {'Docker (la carpeta se ve como /workspace)' if docker else 'local, sin sandbox'}")
    try:
        result = run_task(
            name,
            task,
            cwd=workdir,
            use_docker=docker,
            test_cmd=test_cmd,
            lint_cmd=lint_cmd,
            verify_timeout=verify_timeout,
            agent=agent,
        )
    except ProfileNotReady as e:
        console.print(f"[bold red]No se lanzó:[/bold red] el perfil '{name}' no está listo.")
        print_results(e.results)
        raise typer.Exit(1) from e
    except UnsafeWorkdir as e:
        console.print(f"[bold red]Abortado:[/bold red] {e}\nPasá otra carpeta con --cwd.")
        raise typer.Exit(1) from e
    except TerminalRequired as e:
        console.print(f"[bold red]No se lanzó:[/bold red] {e}")
        raise typer.Exit(1) from e
    console.print(
        f"\n{'[green]✓[/green]' if result.success else '[red]✗[/red]'} {result.exit_status}: "
        f"{result.n_calls} llamadas, US${result.cost:.4f}"
    )
    print_verification(result.verification)
    verdict = {
        True: "[bold green]verificado[/bold green]",
        False: "[bold red]no verificado[/bold red]",
        None: "[bold yellow]sin verificar[/bold yellow] (no hay tests ni lint configurados)",
    }
    console.print(f"  Veredicto: {verdict[result.verified_success]}")
    if result.verified_success is False:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
