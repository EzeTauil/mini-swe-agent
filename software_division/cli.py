"""CLI de perfiles. Uso, desde la raíz del repo: .venv/bin/python -m software_division.cli list"""

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from software_division.launch import ProfileNotReady, TerminalRequired, UnsafeWorkdir, run_task
from software_division.profiles import UnknownProfile, check_profile, get_profile, load_config, load_registry

ICONS = {"local": "🖥", "nube": "☁"}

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
    output: Path = typer.Option(None, "-o", "--output", help="Guarda la trayectoria en este archivo."),
) -> None:
    """Lanza una tarea con un perfil, si está listo. Sale con 0 si el agente la dio por terminada."""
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
        result = run_task(name, task, cwd=workdir, use_docker=docker, agent=agent)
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
    if not result.success:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
