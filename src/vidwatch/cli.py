from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

from . import assets, config

WHISPER_CLI_NOTE = (
    "the whisper.cpp whisper-cli binary is not part of the asset table and cannot be "
    "downloaded by vidwatch setup: keep it on PATH or point VIDWATCH_WHISPER_CLI at it"
)
WHISPER_CLI_MACOS_NOTE = (
    "whisper.cpp publishes no macOS release asset, so on macOS you must build whisper.cpp "
    "yourself or install it (for example brew install whisper-cpp)"
)


def _emit(payload: object) -> None:
    print(json.dumps(payload, indent=1, default=str, ensure_ascii=False))


def _trace(report: dict) -> None:
    print(
        f"[{report.get('elapsed_seconds')}s] {report.get('stage')}",
        file=sys.stderr,
        flush=True,
    )


def _server():
    from . import server

    return server


def _watch(args: argparse.Namespace) -> int:
    backend = _server()
    report = backend.watch_video(args.source, force=args.force)
    shown = None
    while report.get("status") == "running":
        if report.get("stage") != shown:
            shown = report.get("stage")
            _trace(report)
        time.sleep(args.poll)
        report = backend.watch_video(args.source)
    _emit(report)
    return 1 if report.get("status") == "failed" else 0


def _moment(args: argparse.Namespace) -> int:
    _emit(_server().get_moment(args.video_id, args.seconds))
    return 0


def _pending(args: argparse.Namespace) -> int:
    backend = _server()
    _emit(
        {
            tier: backend.next_analysis(args.video_id, tier=tier, limit=args.limit)
            for tier in ("grid", "frame")
        }
    )
    return 0


def _status(args: argparse.Namespace) -> int:
    _emit(_server().list_watched())
    return 0


def _ask(args: argparse.Namespace) -> int:
    _emit(_server().ask_video(args.video_id, " ".join(args.question)))
    return 0


def _search(args: argparse.Namespace) -> int:
    _emit(_server().search_library(" ".join(args.query), limit=args.limit))
    return 0


def _render_plan(chosen: list, outstanding: list) -> None:
    print(f"models directory: {config.MODELS}")
    for asset in chosen:
        destination = assets.target(asset)
        marker = "present" if destination.is_file() else "missing"
        print(f"  {asset.key:13} {assets.megabytes(asset.size):>10}  {marker:8} {destination}")
        print(f"    url      {asset.url}")
        print(f"    sha256   {asset.sha256}")
        print(f"    licence  {asset.license}")
    print(
        f"  to download: {len(outstanding)} of {len(chosen)}, "
        f"{assets.megabytes(sum(asset.size for asset in outstanding))}"
    )
    print(f"  note: {WHISPER_CLI_NOTE}")
    if sys.platform == "darwin":
        print(f"  note: {WHISPER_CLI_MACOS_NOTE}")


def _render_results(results: list[dict]) -> None:
    print()
    for result in results:
        print(
            f"  {result['action']:10} {result['key']:13} "
            f"{assets.megabytes(result['bytes']):>10}  {result['path']}"
        )
    fetched = [result for result in results if result["action"] == "downloaded"]
    print(
        f"  downloaded {len(fetched)} of {len(results)}, "
        f"{assets.megabytes(sum(result['bytes'] for result in fetched))}"
    )


def _setup(args: argparse.Namespace) -> int:
    chosen = assets.selection(args.only)
    outstanding = [asset for asset in chosen if args.force or not assets.target(asset).is_file()]
    if not args.json:
        _render_plan(chosen, outstanding)

    if args.dry_run:
        if args.json:
            _emit(
                {
                    "dry_run": True,
                    "models_dir": str(config.MODELS),
                    "would_download": [asset.key for asset in outstanding],
                    "would_download_bytes": sum(asset.size for asset in outstanding),
                    "assets": [assets.state(asset) for asset in chosen],
                }
            )
        else:
            print("  dry run: nothing was downloaded")
        return 0

    results = [assets.fetch(asset, force=args.force) for asset in chosen]
    if args.json:
        _emit({"dry_run": False, "models_dir": str(config.MODELS), "results": results})
    else:
        _render_results(results)
    return 0


def _required_filters() -> tuple[str, ...]:
    from .frames import FRAME_FILTERS, SCENE_FILTERS
    from .grid import REQUIRED_FILTERS

    return tuple(dict.fromkeys(REQUIRED_FILTERS + SCENE_FILTERS + FRAME_FILTERS))


def _check(name: str, required: bool, probe) -> dict:
    try:
        return {"name": name, "required": required, "ok": True, "detail": str(probe())}
    except Exception as failure:
        return {"name": name, "required": required, "ok": False, "detail": str(failure)}


def _yt_dlp() -> str:
    found = shutil.which("yt-dlp")
    if not found:
        raise RuntimeError("not on PATH; only URL sources need it")
    return found


def _filter_support() -> dict:
    listing = subprocess.run(
        [config.resolve_ffmpeg(), "-hide_banner", "-filters"],
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout
    present = {parts[1] for line in (listing or "").splitlines() if len(parts := line.split()) > 1}
    return {name: name in present for name in _required_filters()}


def _blocked_summary(asr) -> str:
    unavailable = getattr(asr, "_unavailable", None)
    if unavailable is None:
        return ""
    causes: dict[str, None] = {}
    fixes: dict[str, None] = {}
    for name in asr.BACKENDS:
        blocked = unavailable(name)
        if not blocked:
            continue
        causes[blocked[0]] = None
        if blocked[1]:
            fixes[blocked[1]] = None
    if not causes:
        return ""
    return "; ".join(causes) + (" — " + " ".join(fixes) if fixes else "")


def _auto_backend(backends: list[dict]) -> dict | None:
    for backend in backends:
        if backend.get("available") and not backend.get("opt_in"):
            return backend
    return None


def _selected_backend(asr, backends: list[dict]) -> tuple[dict | None, str]:
    forced = os.environ.get(asr.BACKEND_ENV, "").strip()
    if not forced:
        return _auto_backend(backends), ""
    return next((b for b in backends if b.get("name") == forced), None), forced


def _override_problem(asr, backends: list[dict]) -> str:
    forced = os.environ.get(asr.BACKEND_ENV, "").strip()
    if not forced:
        return ""
    chosen = next((b for b in backends if b.get("name") == forced), None)
    if chosen is None:
        return f"{asr.BACKEND_ENV}={forced} is not one of {', '.join(asr.BACKENDS)}"
    if not chosen.get("available"):
        return f"{asr.BACKEND_ENV}={forced} is not usable here: {chosen.get('reason')}"
    return ""


def _timestamp_finding(asr, backends: list[dict]) -> str:
    selected, forced = _selected_backend(asr, backends)
    if selected is None or selected.get("word_timestamps"):
        return ""
    capable = [
        backend
        for backend in backends
        if backend.get("available")
        and backend.get("word_timestamps")
        and backend.get("name") != selected.get("name")
    ]
    capable.sort(key=lambda backend: bool(backend.get("opt_in")))
    names = [str(backend.get("name")) for backend in capable]
    if not names:
        return ""
    origin = (
        f"the asr backend {selected.get('name')} chosen by {asr.BACKEND_ENV}"
        if forced
        else f"the auto-selected asr backend {selected.get('name')}"
    )
    return (
        f"{origin} cannot produce word timestamps, which vidwatch needs to anchor frames to "
        f"speech; set {asr.BACKEND_ENV}={names[0]} to use a backend that can"
        + (f" (also capable: {', '.join(names[1:])})" if len(names) > 1 else "")
    )


def _asr_health() -> dict:
    health = {"backends": [], "error": "", "blocked": "", "finding": "", "override": ""}
    try:
        from . import asr

        health["backends"] = asr.available_backends()
        health["blocked"] = _blocked_summary(asr)
        health["finding"] = _timestamp_finding(asr, health["backends"])
        health["override"] = _override_problem(asr, health["backends"])
    except Exception as failure:
        health["error"] = str(failure)
    return health


def _line(status: str, name: str, detail: str) -> None:
    print(f"  {status:9} {name:14} {detail}")


def _render(health: dict) -> None:
    print(f"platform      {health['platform']}")
    print(f"models dir    {health['models_dir']}")
    print(f"work dir      {health['work_dir']}")

    print("\ntools")
    for tool in health["tools"]:
        _line(_marker(tool["ok"], tool["required"]), tool["name"], tool["detail"])

    print("\nffmpeg filters")
    filters = health["ffmpeg_filters"]
    if filters:
        for name, ok in filters.items():
            _line("ok" if ok else "MISSING", name, "")
    else:
        _line("MISSING", "", "no ffmpeg to probe")

    print("\nmodels")
    for model in health["models"]:
        _line(
            _marker(model["complete"], model["required"]),
            model["key"],
            _model_detail(model),
        )

    print("\nasr backends")
    if health["asr_error"]:
        _line("MISSING", "asr", health["asr_error"])
    for backend in health["asr_backends"]:
        _line(
            "ok" if backend.get("available") else "MISSING",
            backend.get("name", ""),
            backend.get("reason") or str(backend.get("path", "")),
        )

    if health["findings"] and not health["strict"]:
        print("\nfindings")
        for text in health["findings"]:
            print(f"  - {text}")

    print("\nnotes")
    for text in health["notes"]:
        print(f"  - {text}")

    if health["problems"]:
        print("\nproblems")
        for text in health["problems"]:
            print(f"  - {text}")
    print(f"\ndoctor: {'ok' if health['ok'] else str(len(health['problems'])) + ' problem(s)'}")


def _marker(ok: bool, required: bool) -> str:
    if ok:
        return "ok"
    return "MISSING" if required else "optional"


def _model_detail(model: dict) -> str:
    expected = assets.megabytes(model["expected_bytes"])
    if model["complete"]:
        return f"{expected:>10}  {model['path']}"
    if model["present"]:
        return f"{assets.megabytes(model['bytes'])} of {expected}, incomplete  {model['path']}"
    return f"{expected:>10}  absent    {model['path']}"


def _doctor(args: argparse.Namespace) -> int:
    try:
        filters = _filter_support()
    except Exception:
        filters = {}

    tools = [
        _check("ffmpeg", True, lambda: config.resolve_ffmpeg(*_required_filters())),
        _check("ffprobe", True, config.resolve_ffprobe),
        _check("font", True, config.resolve_font),
        _check("yt-dlp", False, _yt_dlp),
    ]
    models = assets.report()
    asr_health = _asr_health()
    backends = asr_health["backends"]
    asr_error = asr_health["error"]

    problems = [
        f"{tool['name']}: {tool['detail']}" for tool in tools if tool["required"] and not tool["ok"]
    ]
    problems += [
        config.missing_asset(model["path"], model["key"])
        for model in models
        if model["required"] and not model["complete"]
    ]
    if asr_health["override"]:
        problems.append(f"asr: {asr_health['override']}")
    if asr_error:
        problems.append(f"asr: {asr_error}")
    elif not any(backend.get("available") for backend in backends):
        summary = asr_health["blocked"] or "; ".join(
            dict.fromkeys(b.get("reason") for b in backends if b.get("reason"))
        )
        problems.append(f"asr: no usable whisper.cpp backend — {summary}")

    findings = [asr_health["finding"]] if asr_health["finding"] else []
    if args.strict:
        problems += findings

    notes = [WHISPER_CLI_NOTE]
    if sys.platform == "darwin":
        notes.append(WHISPER_CLI_MACOS_NOTE)

    health = {
        "ok": not problems,
        "platform": sys.platform,
        "models_dir": str(config.MODELS),
        "work_dir": str(config.WORK),
        "tools": tools,
        "ffmpeg_filters": filters,
        "models": models,
        "asr_backends": backends,
        "asr_error": asr_error,
        "strict": args.strict,
        "findings": findings,
        "notes": notes,
        "problems": problems,
    }

    if args.json:
        _emit(health)
    else:
        _render(health)
    return 0 if health["ok"] else 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vidwatch")
    subcommands = parser.add_subparsers(dest="command", required=True)

    watch = subcommands.add_parser("watch")
    watch.add_argument("source")
    watch.add_argument("--force", action="store_true")
    watch.add_argument("--poll", type=float, default=2.0)
    watch.set_defaults(handler=_watch)

    moment = subcommands.add_parser("moment")
    moment.add_argument("video_id")
    moment.add_argument("seconds", type=float)
    moment.set_defaults(handler=_moment)

    pending = subcommands.add_parser("pending")
    pending.add_argument("video_id")
    pending.add_argument("--limit", type=int, default=1)
    pending.set_defaults(handler=_pending)

    status = subcommands.add_parser("status")
    status.set_defaults(handler=_status)

    ask = subcommands.add_parser("ask")
    ask.add_argument("video_id")
    ask.add_argument("question", nargs="+")
    ask.set_defaults(handler=_ask)

    search = subcommands.add_parser("search")
    search.add_argument("query", nargs="+")
    search.add_argument("--limit", type=int, default=20)
    search.set_defaults(handler=_search)

    setup = subcommands.add_parser("setup")
    setup.add_argument("--force", action="store_true")
    setup.add_argument("--only", choices=assets.keys())
    setup.add_argument("--dry-run", action="store_true")
    setup.add_argument("--json", action="store_true")
    setup.set_defaults(handler=_setup)

    doctor = subcommands.add_parser("doctor")
    doctor.add_argument("--json", action="store_true")
    doctor.add_argument("--strict", action="store_true")
    doctor.set_defaults(handler=_doctor)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return int(args.handler(args))
    except ValueError as refusal:
        print(f"vidwatch: {refusal}", file=sys.stderr)
        return 2
    except RuntimeError as blocked:
        print(f"vidwatch: {blocked}", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        print("vidwatch: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
