#!/usr/bin/env python3
"""
Sequential pipeline under ``common/``:

  #. ``drivers/discover_channels.py`` (probe up to ``--max-probes`` usernames)
  #. ``drivers/hydrate_channels.py``
  #. ``drivers/translation_layer.py``
  #. ``drivers/predict.py``
  #. ``drivers/extraction.py``
  #. ``drivers/create_report.py``
  #. ``drivers/send_reports.py`` — only if you pass ``--send-report``

By default: ``--max-probes 100`` per cycle, **unlimited cycles** (Ctrl+C to stop).
Each driver invocation writes one log file: ``common/logs/pipeline_<timestamp>.log``.

  python3 pipeline_driver.py
  python3 pipeline_driver.py --send-report
  python3 pipeline_driver.py --max-cycles 1
  python3 pipeline_driver.py --max-probes 200 --sleep 30
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# After hydration; order matters for the AntiRIP DB pipeline.
_POST_HYDRATE: tuple[str, ...] = (
    "translation_layer.py",
    "predict.py",
    "extraction.py",
    "create_report.py",
)


def _script_dir() -> Path:
    return Path(__file__).resolve().parent


def _emit(msg: str, log_fp) -> None:
    sys.stdout.write(msg)
    sys.stdout.flush()
    log_fp.write(msg)
    log_fp.flush()


def _emit_err(msg: str, log_fp) -> None:
    sys.stderr.write(msg)
    sys.stderr.flush()
    log_fp.write(msg)
    log_fp.flush()


def run_step(name: str, argv: list[str], log_fp) -> None:
    hdr = f"\n=== {name} ===\n{' '.join(argv)}\n\n"
    _emit(hdr, log_fp)
    proc = subprocess.Popen(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        errors="replace",
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        _emit(line, log_fp)
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, argv)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run discover → hydrate → translation → predict → extraction → "
            "create_report, and send_reports only with --send-report. "
            "Logs to common/logs/pipeline_<timestamp>.log; default: 100 probes/cycle, "
            "unlimited cycles."
        ),
    )
    parser.add_argument(
        "--max-probes",
        type=int,
        default=100,
        help="Passed to discover_channels each cycle (default: 100).",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.0,
        help="Seconds to wait after each full pipeline cycle before the next (default: 0).",
    )
    parser.add_argument(
        "--max-cycles",
        type=int,
        default=None,
        metavar="N",
        help="Stop after N full pipelines (default: unlimited until Ctrl+C).",
    )
    parser.add_argument(
        "--send-report",
        action="store_true",
        help="After create_report, run send_reports (Mailgun; needs mail_config).",
    )
    args = parser.parse_args()

    root = _script_dir()
    common = root / "common"
    logs_dir = common / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = logs_dir / f"pipeline_{ts}.log"

    drivers = root / "drivers"
    discover = drivers / "discover_channels.py"
    hydrate = drivers / "hydrate_channels.py"
    if not discover.is_file():
        print(f"Missing {discover}", file=sys.stderr)
        return 1
    if not hydrate.is_file():
        print(f"Missing {hydrate}", file=sys.stderr)
        return 1

    send_reports_script = drivers / "send_reports.py"
    if args.send_report and not send_reports_script.is_file():
        print(f"Missing {send_reports_script}", file=sys.stderr)
        return 1

    for rel in _POST_HYDRATE:
        p = drivers / rel
        if not p.is_file():
            print(f"Missing {p}", file=sys.stderr)
            return 1

    py = sys.executable
    max_cycles = args.max_cycles
    cycle = 0

    with log_path.open("w", encoding="utf-8") as log_fp:
        banner = (
            f"pipeline_driver start {datetime.now().isoformat(timespec='seconds')}\n"
            f"log file: {log_path}\n"
            f"argv: {' '.join(sys.argv)}\n"
            f"max_probes={args.max_probes} max_cycles={max_cycles!r} "
            f"sleep={args.sleep} send_report={args.send_report}\n"
        )
        _emit(banner, log_fp)

        try:
            while max_cycles is None or cycle < max_cycles:
                cycle += 1
                _emit(f"\n--- Cycle {cycle} ---\n", log_fp)
                run_step(
                    "discover_channels",
                    [py, str(discover), "--max-probes", str(max(1, args.max_probes))],
                    log_fp,
                )
                run_step("hydrate_channels", [py, str(hydrate)], log_fp)
                for rel in _POST_HYDRATE:
                    run_step(rel.removesuffix(".py"), [py, str(drivers / rel)], log_fp)
                if args.send_report:
                    run_step("send_reports", [py, str(send_reports_script)], log_fp)
                if max_cycles is not None and cycle >= max_cycles:
                    break
                if args.sleep > 0:
                    _emit(f"\n(sleep {args.sleep}s before next cycle)\n", log_fp)
                    time.sleep(args.sleep)
        except KeyboardInterrupt:
            _emit("\nStopped by user.\n", log_fp)
            print(f"\nLog written to {log_path.resolve()}", flush=True)
            return 130
        except subprocess.CalledProcessError as exc:
            _emit_err(
                f"\nSubprocess failed (exit {exc.returncode}).\n",
                log_fp,
            )
            print(f"\nLog written to {log_path.resolve()}", flush=True)
            return exc.returncode or 1
        finally:
            _emit(
                f"\npipeline_driver end {datetime.now().isoformat(timespec='seconds')}\n"
                f"completed_cycles={cycle}\n",
                log_fp,
            )

    print(f"\nLog written to {log_path.resolve()}", flush=True)
    print(f"Done after {cycle} cycle(s).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
