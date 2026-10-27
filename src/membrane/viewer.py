"""Read-only local HTTP viewer for version 2 membrane runs."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
import webbrowser

from .formats import ValidationError, read_json, relative_path, validate_schema


_ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/viewer.css": ("viewer.css", "text/css; charset=utf-8"),
    "/viewer.js": ("viewer.js", "text/javascript; charset=utf-8"),
}


def _read_run(directory: Path) -> tuple[dict, dict, dict]:
    trajectory = read_json(directory / "trajectory.json")
    validate_schema(trajectory, "trajectory")
    config = read_json(relative_path(directory, trajectory["config_file"]))
    mesh = read_json(relative_path(directory, trajectory["mesh_file"]))
    validate_schema(config, "config")
    validate_schema(mesh, "mesh")
    if mesh["mesh_id"] != trajectory["mesh_id"]:
        raise ValidationError("mesh_id differs between mesh and trajectory")
    return config, mesh, trajectory


def _read_midplane(directory: Path, trajectory: dict) -> dict | None:
    """Reference mid surface M0, or None for runs without one."""
    path = relative_path(directory, trajectory["midplane_file"])
    if not path.is_file():
        return None
    midplane = read_json(path)
    validate_schema(midplane, "midplane")
    return midplane


def _read_state(directory: Path, trajectory: dict, index: int) -> dict:
    if index < 0 or index >= len(trajectory["states"]):
        raise ValidationError(f"State index out of range: {index}")
    entry = trajectory["states"][index]
    state = read_json(relative_path(directory, entry["state_file"]))
    validate_schema(state, "state")
    if state["mesh_id"] != trajectory["mesh_id"] or state["state_id"] != entry["state_id"]:
        raise ValidationError(f"State identity mismatch: {entry['state_file']}")
    return state


def make_server(directory: Path, port: int = 8765) -> ThreadingHTTPServer:
    """Build a loopback-only server. No request handler writes to the run."""
    directory = directory.resolve()
    if not directory.is_dir():
        raise ValidationError(f"Run directory does not exist: {directory}")
    _, _, trajectory = _read_run(directory)
    _read_state(directory, trajectory, 0)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: HTTPStatus, data: dict) -> None:
            self._send(status, json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def do_GET(self) -> None:
            url = urlsplit(self.path)
            try:
                if url.path in _ASSETS:
                    name, content_type = _ASSETS[url.path]
                    body = resources.files("membrane").joinpath("static", name).read_bytes()
                    self._send(HTTPStatus.OK, body, content_type)
                elif url.path == "/api/run":
                    config, mesh, trajectory = _read_run(directory)
                    self._json(HTTPStatus.OK, {"config": config, "mesh": mesh, "trajectory": trajectory,
                                               "midplane": _read_midplane(directory, trajectory)})
                elif url.path == "/api/state":
                    index_text = parse_qs(url.query).get("index", [""])[0]
                    if not index_text.isdecimal():
                        raise ValidationError("State index must be a nonnegative integer")
                    trajectory = read_json(directory / "trajectory.json")
                    validate_schema(trajectory, "trajectory")
                    self._json(HTTPStatus.OK, _read_state(directory, trajectory, int(index_text)))
                else:
                    self._json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except (ValidationError, OSError, KeyError) as exc:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

        def do_POST(self) -> None:
            self.send_error(HTTPStatus.METHOD_NOT_ALLOWED)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(directory: Path, port: int = 8765, open_browser: bool = True) -> None:
    with make_server(directory, port) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Membrane viewer: {url}", flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nMembrane viewer stopped", flush=True)
