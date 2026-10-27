"""HTTP viewer reads versioned run files without modifying them."""

import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

from membrane.cli import init
from membrane.formats import read_json, write_json
from membrane.viewer import make_server


ROOT = Path(__file__).resolve().parents[1]


class ViewerTests(unittest.TestCase):
    def test_read_only_routes_and_missing_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            config = read_json(ROOT / "examples" / "reference_pore.json")
            config["mesh_resolution"] = {"flat_meridional_intervals": 4,
                                         "rim_meridional_intervals": 12,
                                         "azimuthal_intervals": 24}
            config["output_directory"] = "run"
            write_json(base / "config.json", config)
            run = init(base / "config.json")
            state_file = run / "states" / "initial.json"
            state = read_json(state_file)
            del state["vertices"][0]["h"]
            write_json(state_file, state)
            before = state_file.read_bytes()
            server = make_server(run, 0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}"
                with urlopen(url + "/api/run") as response:
                    manifest = json.load(response)
                self.assertEqual(manifest["trajectory"]["states"][0]["state_id"], "initial")
                self.assertEqual(manifest["midplane"]["format"], "membrane.midplane")
                with urlopen(url + "/api/state?index=0") as response:
                    displayed = json.load(response)
                self.assertNotIn("h", displayed["vertices"][0])
                with urlopen(url + "/") as response:
                    self.assertIn(b"viewer.js", response.read())
                with urlopen(url + "/viewer.js") as response:
                    script = response.read()
                self.assertIn(b"intersection_depth_max", script)
                self.assertIn(b"buildMidplane", script)
                with self.assertRaises(HTTPError) as bad:
                    urlopen(url + "/api/state?index=99")
                self.assertEqual(bad.exception.code, 400)
                self.assertEqual(state_file.read_bytes(), before)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
