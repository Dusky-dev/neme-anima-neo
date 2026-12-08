"""Typer CLI: project subcommand group + extract/rerun."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from neme_anima.storage.project import Project, source_stem

app = typer.Typer(
    name="neme-anima",
    help="Extract anime character crops from video for LoRA training.",
    no_args_is_help=True,
    add_completion=False,
)
project_app = typer.Typer(name="project", help="Manage projects (sources, refs, runs).")
app.add_typer(project_app, name="project")
character_app = typer.Typer(
    name="character", help="Per-character operations.",
)
app.add_typer(character_app, name="character")
tags_app = typer.Typer(name="tags", help="Manage the danbooru tag list used for autocomplete.")
app.add_typer(tags_app, name="tags")
settings_app = typer.Typer(
    name="settings", help="Global defaults applied to every new project.",
)
app.add_typer(settings_app, name="settings")
console = Console()


@character_app.command("copy")
def character_copy(
    src_folder: Path = typer.Argument(..., exists=True, file_okay=False,
                                      help="Source project folder."),
    character_slug: str = typer.Argument(..., help="Slug to copy."),
    dst_folder: Path = typer.Argument(..., exists=True, file_okay=False,
                                      help="Destination project folder."),
    dry_run: bool = typer.Option(False, "--dry-run",
                                 help="Don't write; just report."),
) -> None:
    """Copy a character (refs, sources, frames, sidecars, crops, identity)
    from one project to another. On per-object collisions in the destination,
    the imported object is dropped — see CopyReport for what was added vs
    skipped. Output is JSON on stdout."""
    import json as _json

    from neme_anima.storage.character_copy import copy_character_to_project

    src = Project.load(src_folder)
    dst = Project.load(dst_folder)
    try:
        report = copy_character_to_project(
            src=src, src_character_slug=character_slug,
            dst=dst, dry_run=dry_run,
        )
    except KeyError as e:
        console.print(f"[red]error:[/red] {e}")
        raise typer.Exit(code=2) from e
    except ValueError as e:
        console.print(f"[red]error:[/red] {e}")
        raise typer.Exit(code=3) from e
    print(_json.dumps(report.to_dict(), indent=2))


@project_app.command("create")
def project_create(
    folder: Path = typer.Argument(..., help="Path of the project folder to create."),
    name: str = typer.Option(..., "--name", "-n", help="Display name."),
) -> None:
    """Create a new project folder."""
    try:
        p = Project.create(folder, name=name)
    except FileExistsError as e:
        console.print(f"[red]error:[/red] {e}")
        raise typer.Exit(code=1)
    console.print(f"[green]created[/green] {p.root}  name={p.name}  slug={p.slug}")


@project_app.command("add-video")
def project_add_video(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
) -> None:
    """Append a video to the project's sources."""
    p = Project.load(project_dir)
    s = p.add_source(video)
    console.print(f"[green]+ source[/green] {Path(s.path).name}")


@project_app.command("add-manga")
def project_add_manga(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    pages: Path = typer.Argument(
        ..., exists=True, help="A folder of page images, or a .cbz / .zip archive.",
    ),
) -> None:
    """Append a manga volume or chapter (pages) to the project's sources."""
    from neme_anima.pages import is_page_source

    if not is_page_source(pages):
        console.print(
            f"[red]error:[/red] {pages} is neither a folder nor a .cbz/.zip; "
            "use add-video for videos",
        )
        raise typer.Exit(code=1)
    p = Project.load(project_dir)
    try:
        s = p.add_source(pages)
    except ValueError as e:
        console.print(f"[red]error:[/red] {e}")
        raise typer.Exit(code=1) from e
    console.print(f"[green]+ manga[/green] {Path(s.path).name}")


@project_app.command("add-ref")
def project_add_ref(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    image: Path = typer.Argument(..., exists=True, dir_okay=False),
) -> None:
    """Append a reference image to the project."""
    p = Project.load(project_dir)
    r = p.add_ref(image)
    console.print(f"[green]+ ref[/green] {Path(r.path).name}")


@project_app.command("extract")
def project_extract(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    video: str | None = typer.Option(None, "--video", "-v",
                                     help="Video stem to extract; default = all sources sequentially."),
    batch: bool = typer.Option(
        False, "--batch", "-b",
        help="Stage-major batch: detect every video, then identify every video, "
             "then tag every video (one model on the GPU at a time). Resumable.",
    ),
    resume: bool = typer.Option(
        False, "--resume",
        help="Continue the project's interrupted batch (implies --batch).",
    ),
) -> None:
    """Run extraction on one or all sources in this project."""
    from neme_anima.pipeline import run_extract

    p = Project.load(project_dir)
    if resume:
        if video:
            console.print("[red]error:[/red] --resume continues the saved batch; drop --video")
            raise typer.Exit(code=1)
        from neme_anima.pipeline_batch import run_extract_batch
        try:
            state = run_extract_batch(project=p, resume=True)
        except ValueError as e:
            console.print(f"[red]error:[/red] {e}")
            raise typer.Exit(code=1) from e
        _report_batch(state)
        return
    indices = (
        [i for i, s in enumerate(p.sources) if source_stem(s.path) == video]
        if video else list(range(len(p.sources)))
    )
    if not indices:
        console.print(f"[red]error:[/red] no matching source")
        raise typer.Exit(code=1)
    if batch:
        from neme_anima.pipeline_batch import run_extract_batch
        _report_batch(run_extract_batch(project=p, source_indices=indices))
        return
    for i in indices:
        run_extract(project=p, source_idx=i)


def _report_batch(state) -> None:
    failed = {s: v.error for s, v in state.videos.items() if v.failed}
    for stem, err in failed.items():
        console.print(f"[red]failed[/red] {stem}: {err}")
    if failed:
        raise typer.Exit(code=1)


@project_app.command("rerun")
def project_rerun(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    video: str = typer.Option(..., "--video", "-v", help="Video stem to rerun."),
) -> None:
    """Re-run with cached detections + current thresholds."""
    from neme_anima.pipeline import run_rerun

    p = Project.load(project_dir)
    run_rerun(project=p, video_stem=video)


@project_app.command("dedup-videos")
def project_dedup_videos(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    apply: bool = typer.Option(
        False, "--apply", help="Remove the duplicates listed by the last scan."),
) -> None:
    """Find the same shot kept from different videos (OP/ED, recaps).

    Without --apply: scan every video's kept frames and save a preview
    (nothing moves). With --apply: remove exactly what that preview lists.
    """
    from neme_anima import dedup
    from neme_anima.pipeline import _resolve_thresholds

    p = Project.load(project_dir)
    cfg = _resolve_thresholds(p).dedup
    if apply:
        try:
            r = dedup.apply_preview(p, cfg=cfg)
        except FileNotFoundError:
            console.print("no scan to apply — run without --apply first")
            raise typer.Exit(code=1) from None
        console.print(f"removed {r['removed']} duplicate(s); "
                      f"{r['skipped_groups']} group(s) skipped (kept frame gone)")
        return
    preview = dedup.run_dedup_all_scan(project=p, cfg=cfg)
    for g in preview["groups"]:
        console.print(f"keep [green]{g['keeper']}[/green]  remove {', '.join(g['drops'])}")
    console.print(
        f"{preview['drop_count']} duplicate(s) in {len(preview['groups'])} group(s) "
        f"among {preview['inspected']} kept frames — re-run with --apply to remove them",
    )


@project_app.command("tag-loras")
def project_tag_loras(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    run_name: str | None = typer.Option(
        None, "--run", help="Training run name to tag; default = all runs.",
    ),
) -> None:
    """Embed neme-anima provenance + kohya ``ss_*`` metadata (tag frequency,
    dataset dirs, hyperparameters) into saved LoRA safetensors. Safe to
    re-run; this is also the backfill for LoRAs trained before the kohya
    keys existed."""
    import json as _json

    from neme_anima import training as training_lib
    from neme_anima.kohya_metadata import tag_frequency_for_run

    p = Project.load(project_dir)
    if run_name is not None:
        run_dirs = [p.training_runs_dir / run_name]
        if not run_dirs[0].is_dir():
            console.print(f"[red]error:[/red] unknown run: {run_name}")
            raise typer.Exit(code=1)
    elif p.training_runs_dir.is_dir():
        run_dirs = sorted(d for d in p.training_runs_dir.iterdir() if d.is_dir())
    else:
        run_dirs = []

    tagged: list[str] = []
    try:
        for run_dir in run_dirs:
            tagged.extend(training_lib.tag_run_safetensors(p, run_dir))
    except training_lib.SafetensorsMetadataError as e:
        console.print(f"[red]error:[/red] {e}")
        raise typer.Exit(code=2) from e
    sources = {
        d.name: tag_frequency_for_run(d, project=p)[1] for d in run_dirs
    }
    no_tags = sorted(name for name, src in sources.items() if src is None)
    for name in no_tags:
        # stderr: stdout carries the JSON report.
        typer.echo(
            f"warning: run {name}: no captions found — its LoRAs got "
            "provenance metadata but no ss_tag_frequency",
            err=True,
        )
    print(_json.dumps({
        "project": p.slug,
        "runs_checked": [d.name for d in run_dirs],
        "tagged_count": len(tagged),
        "tagged_files": tagged,
        "tag_frequency_source": sources,
        "runs_without_tags": no_tags,
    }, indent=2))


@tags_app.command("fetch")
def tags_fetch(
    force: bool = typer.Option(False, "--force", help="Re-download even if present."),
    url: str = typer.Option(None, "--url", help="Override the source URL."),
) -> None:
    """Download the danbooru tag list (for tag autocomplete) into the state dir."""
    from neme_anima.tag_vocabulary import (
        DANBOORU_TAGS_URL,
        default_tag_vocabulary_path,
        fetch_tag_vocabulary,
    )

    dest = default_tag_vocabulary_path()
    if dest.exists() and dest.stat().st_size > 0 and not force:
        console.print(
            f"[green]present[/green] {dest} "
            f"({dest.stat().st_size // 1024} KiB) — use --force to re-download"
        )
        return
    console.print(f"downloading danbooru tag list → {dest} …")
    try:
        fetch_tag_vocabulary(dest, url=url or DANBOORU_TAGS_URL, force=force)
    except Exception as e:  # noqa: BLE001 — surface any network/parse error to the user
        console.print(f"[red]error:[/red] {e}")
        raise typer.Exit(code=1) from e
    console.print(f"[green]done[/green] {dest} ({dest.stat().st_size // 1024} KiB)")


@settings_app.command("show")
def settings_show() -> None:
    """Print the global defaults file location and its (validated) contents."""
    import json as _json

    from neme_anima import global_settings

    console.print(f"file: {global_settings.settings_path()}")
    problem = global_settings.file_problem()
    if problem:
        console.print(f"[yellow]warning:[/yellow] {problem}")
    print(_json.dumps(global_settings.load(), indent=2))


@settings_app.command("set-paths")
def settings_set_paths(
    diffusion_pipe_dir: str = typer.Option("", help="diffusion-pipe checkout."),
    dit_path: str = typer.Option("", help="Anima DiT .safetensors."),
    vae_path: str = typer.Option("", help="VAE .safetensors."),
    llm_path: str = typer.Option("", help="Text-encoder .safetensors."),
) -> None:
    """Set the trainer paths new projects start with. Every other global
    default in the file is kept (the installer calls this)."""
    from neme_anima import global_settings

    backup = global_settings.set_paths({
        "diffusion_pipe_dir": diffusion_pipe_dir, "dit_path": dit_path,
        "vae_path": vae_path, "llm_path": llm_path,
    })
    if backup is not None:
        console.print(
            f"[yellow]warning:[/yellow] the old file wasn't valid JSON — "
            f"moved it to {backup}",
        )
    console.print(f"[green]saved[/green] {global_settings.settings_path()}")


@app.command("migrate-dirs")
def migrate_dirs(
    yes: bool = typer.Option(False, "--yes", help="Do it (default: only show the plan)."),
) -> None:
    """Move an older install's ~/neme-projects, ~/diffusion-pipe and
    ~/.cache/neme-anima/models into this checkout, and rewrite the paths
    that point at them. Stop the UI server (and any training) first."""
    from neme_anima import locations
    from neme_anima.migrate_dirs import plan_moves, run_migration, upstream_still_installed

    if locations.repo_root() is None:
        console.print("not running from a source checkout — nothing to migrate")
        return
    moves = plan_moves()
    labels = {
        "move": "[cyan]will move[/cyan]", "moved": "[green]moved[/green]",
        "missing": "[dim]nothing there[/dim]", "same": "[dim]already in place[/dim]",
        "blocked": "[yellow]skipped: destination already exists[/yellow]",
        "symlink": "[yellow]skipped: it's a link to another folder (works as is)[/yellow]",
    }
    for m in moves:
        console.print(f"{m.label:<17} {labels[m.action]}  {m.src} -> {m.dest}")
    todo = [m for m in moves if m.action == "move"]
    if not todo:
        console.print("nothing to move")
        return
    upstream = upstream_still_installed()
    if upstream:
        console.print(
            f"\n[yellow]warning:[/yellow] {upstream} exists, so upstream neme-anima (or "
            "another checkout) still uses these folders. Its own settings keep pointing at "
            "the old places: after the move it shows those projects as missing and its "
            "training can't find diffusion-pipe or the weights. Don't run this while you "
            "still use that app."
        )
    if not yes:
        console.print("\nre-run with [bold]--yes[/bold] to move these (stop the UI server first)")
        return
    report = run_migration(moves, log=lambda msg: console.print(f"  {msg}"))
    console.print(
        f"\n[green]done[/green]: {sum(m.action == 'moved' for m in moves)} folder(s) moved, "
        f"{len(report.files_rewritten)} file(s) and {report.symlinks_rewritten} "
        f"symlink(s) rewritten, {report.registry_rows} registry row(s) updated",
    )
    for err in report.errors:
        console.print(f"[red]error:[/red] {err}")
    if report.errors:
        raise typer.Exit(code=1)


@app.command()
def ui(
    host: str = typer.Option("127.0.0.1", help="Bind address."),
    port: int = typer.Option(9999, help="Port to bind; pass 0 to pick a free one."),
    no_browser: bool = typer.Option(False, "--no-browser",
                                    help="Don't auto-open the browser."),
    dry_run: bool = typer.Option(False, "--dry-run",
                                 help="Construct the app and exit (for tests)."),
) -> None:
    """Start the local web UI server."""
    import os
    import socket
    import threading
    import webbrowser

    import uvicorn

    from neme_anima.server.app import create_app

    state_dir = os.environ.get("NEME_STATE_DIR")
    create_kwargs = {"state_dir": Path(state_dir)} if state_dir else {}
    fastapi_app = create_app(**create_kwargs)

    if dry_run:
        return

    # Pick a free port if 0.
    bind_port = port
    if bind_port == 0:
        with socket.socket() as s:
            s.bind((host, 0))
            bind_port = s.getsockname()[1]

    url = f"http://{host}:{bind_port}"
    console.print(f"[bold green]neme-anima[/bold green] :: serving on {url}")

    if not no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    uvicorn.run(fastapi_app, host=host, port=bind_port, log_level="info")


if __name__ == "__main__":
    app()
