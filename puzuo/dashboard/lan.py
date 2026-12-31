"""Listen on loopback and one private IPv4 interface for a trusted LAN."""

from contextlib import ExitStack
from ipaddress import IPv4Address, IPv4Network
import socket
import sys
from tempfile import NamedTemporaryFile

import uvicorn

from .. import __version__
from ..cli.terminal import fields, heading, styled

PRIVATE = tuple(
    IPv4Network(cidr) for cidr in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
)


def lan_address():
    # Ask the OS which source address it would use. UDP connect sends no packet.
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))
            address = probe.getsockname()[0]
    except OSError:
        address = None
    if address and any(IPv4Address(address) in network for network in PRIVATE):
        return address
    raise ValueError(
        "No private IPv4 address on the default route. "
        "Set PUZUO_DASHBOARD_TOKEN and use --host with your LAN address."
    )


def serve(app, port, generated, read_only):
    address = lan_address()
    with ExitStack() as stack:
        try:
            network = stack.enter_context(socket.create_server((address, port)))
            port = network.getsockname()[1]
            local = stack.enter_context(socket.create_server(("127.0.0.1", port)))
        except OSError as exc:
            raise OSError(
                f"Cannot listen on port {port} ({exc}). Try --port 0."
            ) from exc

        token_info = fields("Token", "Configured via PUZUO_DASHBOARD_TOKEN")
        if generated:
            if sys.stdout.isatty():
                token_info = fields("Token", styled(generated, "1;33"))
            else:
                # Keep the credential out of redirected output and service logs.
                secret = stack.enter_context(
                    NamedTemporaryFile(mode="w", prefix="puzuo-token-")
                )
                secret.write(generated + "\n")
                secret.flush()
                token_info = fields("Token file", secret.name)

        print(
            "",
            heading("Web Dashboard"),
            fields("Version", __version__),
            fields("Workspace", app.state.workspace.root),
            "",
            fields("Local", f"http://127.0.0.1:{port}"),
            fields("Network", styled(f"http://{address}:{port}", "1;36")),
            fields(
                "Access", "Read-only" if read_only else "Operator", "Token required"
            ),
            token_info,
            "",
            fields(styled("Running", "1;32"), "Press Ctrl+C to stop"),
            sep="\n",
            flush=True,
        )
        config = uvicorn.Config(
            app, access_log=False, proxy_headers=False, log_level="warning"
        )
        uvicorn.Server(config).run(sockets=[local, network])
