"""Top-level CLI router for `python -m apical` and `apical` command."""

from __future__ import annotations

import sys


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "proxy":
        from apical.proxy import main as proxy_main

        sys.argv.pop(1)
        proxy_main()
    elif len(sys.argv) > 1 and sys.argv[1] == "calibrate":
        from apical.calibrate import main as calibrate_main

        sys.argv.pop(1)
        calibrate_main()
    elif len(sys.argv) > 1 and sys.argv[1] == "telemetry":
        import json
        from apical.telemetry import get_telemetry_logger

        args = sys.argv[2:]
        tl = get_telemetry_logger()
        if "--wipe" in args:
            print(json.dumps(tl.wipe(backup="--backup" in args), indent=2))
        elif "--summary" in args or "--stats" in args:
            print(json.dumps(tl.compute_summary(), indent=2))
        else:
            print(tl.render_markdown_dashboard())
    else:
        print("Apical Labs SDK CLI — Apical Arbor (SCPP v1)")
        print("Commands:")
        print("  apical proxy [--port 8080] [--enable-model-routing] [--enable-preferences]")
        print("  apical calibrate [--router-id enterprise-model-router]")
        print("  apical telemetry [--summary | --wipe [--backup]]")
        sys.exit(0)


if __name__ == "__main__":
    main()
