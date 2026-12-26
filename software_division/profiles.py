"""Registro, configuración y chequeos de los perfiles. Lo comparten la CLI y `launch`."""

import os
import shutil
import subprocess
from pathlib import Path

import requests
import yaml

os.environ.setdefault("MSWEA_SILENT_STARTUP", "1")  # antes de importar minisweagent, que imprime un banner

from minisweagent.config import get_config_from_spec
from minisweagent.environments.docker import DockerEnvironmentConfig
from minisweagent.utils.serialize import recursive_merge

REPO_ROOT = Path(__file__).resolve().parents[1]
PROFILES_FILE = Path(__file__).parent / "config" / "profiles.yaml"
OLLAMA_TIMEOUT = 3
DOCKER_IMAGE = "python:3.12"
DOCKER_TIMEOUT = 10


class UnknownProfile(ValueError):
    """El perfil pedido no está en el registro."""


def load_registry() -> dict:
    return yaml.safe_load(PROFILES_FILE.read_text(encoding="utf-8"))


def get_profile(registry: dict, name: str) -> dict:
    if name not in registry["profiles"]:
        raise UnknownProfile(f"no existe el perfil '{name}'. Disponibles: {', '.join(registry['profiles'])}")
    return registry["profiles"][name]


def load_config(profile: dict) -> dict:
    """Combina los configs del perfil. Las rutas relativas se buscan primero desde la raíz del fork."""
    specs = [REPO_ROOT / spec if (REPO_ROOT / spec).is_file() else spec for spec in profile["configs"]]
    return recursive_merge(*[get_config_from_spec(spec) for spec in specs])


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


def check_docker() -> list[tuple[bool, str]]:
    """Mira que Docker funcione y que la imagen esté bajada. No baja nada."""
    docker = DockerEnvironmentConfig.model_fields["executable"].default  # el mismo que va a usar el core
    if not shutil.which(docker):
        return [(False, f"Docker no está instalado (no se encontró el ejecutable '{docker}')")]

    def succeeds(*args: str) -> bool:
        try:
            return subprocess.run([docker, *args], capture_output=True, timeout=DOCKER_TIMEOUT).returncode == 0
        except subprocess.TimeoutExpired:
            return False

    if not succeeds("version"):
        return [(False, "El daemon de Docker no responde (probá: docker version)")]
    has_image = succeeds("image", "inspect", DOCKER_IMAGE)
    return [
        (True, "Docker responde"),
        (
            has_image,
            f"Imagen {DOCKER_IMAGE} bajada"
            if has_image
            else f"Falta la imagen {DOCKER_IMAGE} (docker pull {DOCKER_IMAGE})",
        ),
    ]


CHECKS = {"local": check_local, "nube": check_nube}


def check_profile(profile: dict, config: dict) -> list[tuple[bool, str]]:
    return CHECKS[profile["tipo"]](config["model"])
