"""CLI de perfiles, solo lectura. Uso, desde la raíz del repo: .venv/bin/python -m software_division.cli list"""

import os
from pathlib import Path

import typer
import yaml
from rich.console import Console
from rich.table import Table

os.environ.setdefault("MSWEA_SILENT_STARTUP", "1")  # antes de importar minisweagent, que imprime un banner

from minisweagent.config import get_config_from_spec
from minisweagent.utils.serialize import recursive_merge

PROFILES_FILE = Path(__file__).parent / "config" / "profiles.yaml"
ICONS = {"local": "🖥", "nube": "☁"}

app = typer.Typer(help="Perfiles de modelo de software_division (solo lectura).", no_args_is_help=True)
console = Console(highlight=False)


def load_registry() -> dict:
    return yaml.safe_load(PROFILES_FILE.read_text(encoding="utf-8"))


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
    if name not in registry["profiles"]:
        raise typer.BadParameter(f"no existe el perfil '{name}'. Disponibles: {', '.join(registry['profiles'])}")
    profile = registry["profiles"][name]
    config = recursive_merge(*[get_config_from_spec(spec) for spec in profile["configs"]])
    console.print(f"{ICONS[profile['tipo']]} [bold]{name}[/bold]{' (default)' if name == registry['default'] else ''}")
    console.print(f"Tipo:        {profile['tipo']}")
    console.print(f"Descripción: {profile['descripcion']}")
    console.print(f"Modelo:      {config['model']['model_name']}")
    console.print("Configs (en orden):")
    for i, spec in enumerate(profile["configs"], 1):
        console.print(f"  {i}. {spec}")


if __name__ == "__main__":
    app()
