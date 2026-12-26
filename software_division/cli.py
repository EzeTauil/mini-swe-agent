"""CLI de perfiles, no lanza el agente. Uso, desde la raíz del repo: .venv/bin/python -m software_division.cli list"""

import os
from pathlib import Path

import requests
import typer
import yaml
from rich.console import Console
from rich.table import Table

os.environ.setdefault("MSWEA_SILENT_STARTUP", "1")  # antes de importar minisweagent, que imprime un banner

from minisweagent.config import get_config_from_spec
from minisweagent.utils.serialize import recursive_merge

PROFILES_FILE = Path(__file__).parent / "config" / "profiles.yaml"
ICONS = {"local": "🖥", "nube": "☁"}
OLLAMA_TIMEOUT = 3

app = typer.Typer(help="Perfiles de modelo de software_division.", no_args_is_help=True)
console = Console(highlight=False)


def load_registry() -> dict:
    return yaml.safe_load(PROFILES_FILE.read_text(encoding="utf-8"))


def get_profile(registry: dict, name: str) -> dict:
    if name not in registry["profiles"]:
        raise typer.BadParameter(f"no existe el perfil '{name}'. Disponibles: {', '.join(registry['profiles'])}")
    return registry["profiles"][name]


def load_config(profile: dict) -> dict:
    return recursive_merge(*[get_config_from_spec(spec) for spec in profile["configs"]])


def check_local(model: dict) -> list[tuple[bool, str]]:
    api_base = model["model_kwargs"]["api_base"]
    name = model["model_name"].split("/", 1)[-1]
    try:
        response = requests.get(f"{api_base}/api/tags", timeout=OLLAMA_TIMEOUT)
        response.raise_for_status()
        installed = [m["name"] for m in response.json().get("models", [])]
    except requests.RequestException:
        return [
            (False, f"Ollama no responde en {api_base} (probá: ollama serve)"),
            (False, f"Modelo {name}: no se pudo comprobar"),
        ]
    has_model = (name if ":" in name else f"{name}:latest") in installed
    return [
        (True, f"Ollama responde en {api_base}"),
        (has_model, f"Modelo {name} bajado" if has_model else f"Falta el modelo {name} (ollama pull {name})"),
    ]


def check_nube(model: dict) -> list[tuple[bool, str]]:
    """Nunca llama a la API ni muestra la key. "Presente" no garantiza que sea válida."""
    import litellm  # tarda en importar: solo se carga si hace falta

    litellm.suppress_debug_info = True
    name = model["model_name"]
    has_key = bool(os.getenv("ANTHROPIC_API_KEY", "").strip())
    try:
        cost_in, cost_out = litellm.cost_per_token(model=name, prompt_tokens=1_000_000, completion_tokens=1_000_000)
    except Exception:  # LiteLLM usa distintas excepciones para un modelo desconocido
        cost_in = cost_out = 0
    has_cost = cost_in > 0 and cost_out > 0  # a algunos modelos que no conoce les asigna costo 0
    return [
        (has_key, "ANTHROPIC_API_KEY presente (no se comprobó si es válida)" if has_key else "Falta ANTHROPIC_API_KEY"),
        (
            has_cost,
            f"Costo conocido de {name}: US${cost_in:g}/{cost_out:g} por Mtok"
            if has_cost
            else f"LiteLLM no conoce el costo de {name}: el cost_limit no funcionaría",
        ),
    ]


CHECKS = {"local": check_local, "nube": check_nube}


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
    profile = get_profile(registry, name)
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
    profiles = {name: get_profile(registry, name)} if name else registry["profiles"]
    all_ready = True
    for profile_name, profile in profiles.items():
        results = CHECKS[profile["tipo"]](load_config(profile)["model"])
        ready = all(ok for ok, _ in results)
        all_ready &= ready
        console.print(f"{ICONS[profile['tipo']]} [bold]{profile_name}[/bold]")
        for ok, message in results:
            console.print(f"  {'[green]✓[/green]' if ok else '[red]✗[/red]'} {message}")
        console.print(f"  Veredicto: {'[bold green]listo[/bold green]' if ready else '[bold red]no listo[/bold red]'}\n")
    if not all_ready:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
