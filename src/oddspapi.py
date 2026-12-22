"""
Credenciales de OddsPapi (https://oddspapi.io): cuotas de Rushbet CO y BetPlay
para la contraoferta. Ojo: es OTRO servicio que The Odds API (odds_api.py,
ODDS_API_KEY); esta clave es ODDSPAPI_KEY.

    python -m src.oddspapi --guardar   # pide la clave (no se ve al escribirla) y la deja en .env
    python -m src.oddspapi             # comprueba la clave y muestra las consultas usadas

La comprobación usa /v4/account, que según su documentación no gasta consultas.
La clave viaja en la URL (parámetro apiKey, así lo exige el API): por eso los
errores nunca muestran la URL ni la excepción original.
"""
from __future__ import annotations

import os
import sys
from getpass import getpass

import requests

from . import config  # importarlo corre load_dotenv()

BASE_URL = "https://api.oddspapi.io/v4"
KEY_NAME = "ODDSPAPI_KEY"
ENV_PATH = config.ROOT_DIR / ".env"


def api_key() -> str:
    """La clave del .env / variable de entorno, o de los secrets de Streamlit; '' si falta."""
    clave = os.getenv(KEY_NAME, "").strip()
    if clave or "streamlit" not in sys.modules:
        return clave
    try:  # sin secrets.toml, st.secrets lanza al solo consultarlo
        return str(sys.modules["streamlit"].secrets.get(KEY_NAME, "")).strip()
    except Exception:
        return ""


def check(clave: str | None = None) -> tuple[bool, str]:
    """(sirve, mensaje) de la clave. No gasta consultas del plan."""
    clave = clave or api_key()
    if not clave:
        return False, f"Falta {KEY_NAME}."
    try:
        r = requests.get(f"{BASE_URL}/account", params={"apiKey": clave}, timeout=20)
    except requests.RequestException:
        return False, "No se pudo conectar con OddsPapi."
    if r.status_code == 401:
        return False, "OddsPapi rechazó la clave (inválida)."
    if not r.ok:
        return False, f"OddsPapi respondió con error {r.status_code}."
    try:
        planes = r.json().get("subscriptions") or []
        usos = [f"{p['request_count']} de {p['request_limit']} consultas usadas" for p in planes]
    except (ValueError, AttributeError, KeyError, TypeError):
        usos = []
    return True, "Clave válida" + (": " + "; ".join(usos) if usos else "") + "."


def save(clave: str, ruta=ENV_PATH) -> None:
    """Escribe (o reemplaza) la clave en el .env sin tocar las demás líneas."""
    lineas = ruta.read_text(encoding="utf-8").splitlines() if ruta.exists() else []
    lineas = [l for l in lineas if l.split("=", 1)[0].strip() != KEY_NAME]
    ruta.write_text("\n".join(lineas + [f"{KEY_NAME}={clave}"]) + "\n", encoding="utf-8")


def main() -> int:
    if "--guardar" in sys.argv[1:]:
        clave = getpass("Pega la clave de OddsPapi y presiona Enter (no se verá): ").strip()
        if not clave or any(c.isspace() for c in clave):
            print("Clave vacía o con espacios: no se guardó nada.")
            return 1
        ok, mensaje = check(clave)
        if ok:
            save(clave)
            mensaje += " Guardada en .env."
        else:
            mensaje += " No se guardó."
    else:
        ok, mensaje = check()
    print(mensaje)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
