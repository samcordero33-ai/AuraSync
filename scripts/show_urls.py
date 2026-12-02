#!/usr/bin/env python3
"""Imprime las URL con las que la app Android puede llegar a este backend.

Uso::

    make url          # o: python scripts/show_urls.py
    python scripts/show_urls.py --port 8123

Sirve para responder a la pregunta que más veces se hace al configurar la app:
"¿qué pongo en URL base?". Se muestran las tres opciones reales (emulador, red
local y propio equipo) y se comprueba si el puerto está escuchando.
"""

from __future__ import annotations

import argparse
import socket
import sys


def local_addresses() -> list[str]:
    """IPv4 de este equipo, sin loopback, ordenadas por probabilidad de servir."""
    addresses: list[str] = []
    try:
        # No abre conexión real: solo fuerza al sistema a elegir la interfaz de salida.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("8.8.8.8", 80))
            addresses.append(probe.getsockname()[0])
    except OSError:
        pass

    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            address = info[4][0]
            if address not in addresses and not address.startswith("127."):
                addresses.append(address)
    except OSError:
        pass

    return addresses


def port_open(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.4)
        return probe.connect_ex((host, port)) == 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000, help="puerto del backend (8000)")
    args = parser.parse_args()

    suffix = f":{args.port}/api/v1/"
    addresses = local_addresses()

    print("URL base para AuraSync (pégalas en Ajustes → URL base)\n")
    print(f"  Emulador de Android Studio   http://10.0.2.2{suffix}")
    print(f"  Genymotion                   http://10.0.3.2{suffix}")
    if addresses:
        for address in addresses:
            print(f"  Móvil/tablet en la misma Wi-Fi  http://{address}{suffix}")
    else:
        print("  Móvil/tablet en la misma Wi-Fi  (no se detectó ninguna IP de red)")

    print()
    if port_open(args.port):
        print(f"OK: hay algo escuchando en el puerto {args.port} de este equipo.")
    else:
        print(
            f"AVISO: nadie escucha en el puerto {args.port}. "
            "Arranca el backend con `make run` (escucha en 0.0.0.0).",
            file=sys.stderr,
        )
    print(
        "Comprueba desde el navegador del dispositivo que "
        f'http://<ip>{suffix}ping devuelve {{"status":"ok"}}.'
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
