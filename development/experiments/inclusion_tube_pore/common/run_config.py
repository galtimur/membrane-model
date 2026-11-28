"""run_config.py DIR [iters]  -- init + solve DIR/cfg.json (run in DIR/run, summary in DIR/row.json).

The configuration is copied to DIR/config.json (init() resolves initialization.base_run inside DIR).  `row.json` holds all stored states (stage, energy components,
diagnostics) so that accept.py can be applied later without reading the large run again.
"""
import json, sys, time
from pathlib import Path
from membrane.cli import init
from membrane.formats import read_json, write_json
from membrane.optimizer import solve


def main():
    out = Path(sys.argv[1])
    cfg_path = out / "cfg.json"
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    cfg = read_json(cfg_path)
    cfg["output_directory"] = "run"
    write_json(out / "config.json", cfg)
    t0 = time.time()
    row = {"config": str(cfg_path)}
    try:
        run = init(out / "config.json", force=True)
        res = solve(run, max_iterations_per_stage=iters)
        row.update(status=res["status"], reason=res["stop_reason"][:300],
                   states=[{k: s[k] for k in ("stage", "iteration", "energy", "diagnostics")} for s in res["states"]])
    except Exception as e:  # noqa
        row.update(status="error", reason=repr(e)[:400])
    row["time_s"] = time.time() - t0
    (out / "row.json").write_text(json.dumps(row))
    print(json.dumps({"out": str(out), "status": row["status"], "time_s": round(row["time_s"])}), flush=True)


if __name__ == "__main__":
    main()
