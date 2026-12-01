"""Dual-stack Uvicorn launcher (listens on both IPv6 ::1 and IPv4 127.0.0.1 on Windows).

Ensures http://localhost:8001 (IPv6/IPv4) and http://127.0.0.1:8001 both accept connections cleanly
and restricts file-watch reloads strictly to backend/app so SQLite/storage writes never bounce workers.
"""

import socket
import sys
from pathlib import Path

import uvicorn
from uvicorn.config import Config
from uvicorn.server import Server
from uvicorn.supervisors import ChangeReload


def create_dual_stack_socket(port: int = 8001) -> socket.socket:
    sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("::", port))
    sock.listen(128)
    sock.set_inheritable(True)
    return sock


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8001
    reload_enabled = "--no-reload" not in sys.argv
    app_dir = str(Path(__file__).resolve().parent / "app")

    sock = create_dual_stack_socket(port)
    config = Config(
        "app.main:app",
        host="::",
        port=port,
        reload=reload_enabled,
        reload_dirs=[app_dir],
    )
    server = Server(config=config)
    if reload_enabled:
        ChangeReload(config, target=server.run, sockets=[sock]).run()
    else:
        server.run(sockets=[sock])


if __name__ == "__main__":
    main()
