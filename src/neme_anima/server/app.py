"""FastAPI app factory + lifespan.

Wires the registry, broadcaster, and queue into `app.state` so route handlers
can reach them via `request.app.state`. The default runner (passed to JobQueue)
delegates to the project-centric `pipeline.run_extract` / `run_rerun`.
"""

from __future__ import annotations

import asyncio
import logging
import traceback
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from neme_anima.server.events import Broadcaster, Event
from neme_anima.server.queue import JobQueue
from neme_anima.server.registry import ProjectRegistry
from neme_anima.storage.project import Project, source_stem

logger = logging.getLogger(__name__)


def _app_version() -> str:
    """Resolve the installed package version, falling back to a sentinel
    when metadata is unavailable (e.g. a bare source checkout)."""
    try:
        from importlib.metadata import version
        return version("neme-anima")
    except Exception:
        return "0.0.0+unknown"


def default_state_dir() -> Path:
    from neme_anima.locations import state_dir

    return state_dir()


def _make_pipeline_runner(
    active_progresses: dict[str, BroadcasterProgress],  # noqa: F821
    queue_holder: dict[str, JobQueue] | None = None,
):
    """Build a JobQueue runner that knows about the per-job progress registry.

    The closure lets the resume API endpoint find the progress reporter for a
    running job via ``app.state.active_progresses[job_id]``.
    """
    async def _pipeline_runner(
        job_id: str,
        payload: dict,
        broadcaster: Broadcaster,
        cancel_token: asyncio.Event,
    ) -> None:
        # Light imports first so we can publish the initial UI snapshot before
        # paying the (potentially seconds-long) cost of loading the pipeline's
        # heavy GPU/video deps on the first run.
        from neme_anima.pipeline_progress import EXTRACT_STAGES, RERUN_STAGES
        from neme_anima.server.job_progress import BroadcasterProgress

        kind = payload["kind"]  # "extract" | "rerun" | "extract_batch" | "dedup_all"
        project_folder = Path(payload["project_folder"])
        project = Project.load(project_folder)
        source_idx: int | None = None
        if kind == "extract_batch":
            from neme_anima.pipeline_batch import BATCH_STAGES
            stages = BATCH_STAGES
        elif kind == "dedup_all":
            from neme_anima.dedup import DEDUP_ALL_STAGES
            stages = DEDUP_ALL_STAGES
        elif kind == "rerun":
            stages = RERUN_STAGES
        else:
            stages = EXTRACT_STAGES
        if kind == "extract":
            source_idx = int(payload["source_idx"])
        elif kind == "rerun":
            # Resolve the source_idx by stem so the UI can correlate to the row.
            stem = str(payload["video_stem"])
            source_idx = next(
                (i for i, s in enumerate(project.sources) if source_stem(s.path) == stem),
                None,
            )

        queue = queue_holder.get("queue") if queue_holder is not None else None
        release_models = True
        if queue is not None:
            release_models = queue.is_last_for_folder(
                str(project_folder), current_job_id=job_id,
            )

        progress = BroadcasterProgress(
            loop=asyncio.get_running_loop(),
            broadcaster=broadcaster,
            job_id=job_id,
            project_slug=project.slug,
            source_idx=source_idx,
            kind=kind,
            stages=stages,
        )
        progress.publish_initial()
        active_progresses[job_id] = progress
        logger.info(
            "pipeline.start job=%s kind=%s project=%s source_idx=%s",
            job_id, kind, project.slug, source_idx,
        )

        # Heavy imports happen here; the UI already has its skeleton.
        from neme_anima.pipeline import run_extract, run_rerun

        def _do_work() -> None:
            try:
                if kind == "extract":
                    run_extract(
                        project=project,
                        source_idx=int(payload["source_idx"]),
                        progress=progress,
                        release_models=release_models,
                    )
                elif kind == "extract_batch":
                    from neme_anima.pipeline_batch import run_extract_batch
                    indices = payload.get("source_indices")
                    run_extract_batch(
                        project=project,
                        source_indices=None if indices is None else [int(i) for i in indices],
                        resume=bool(payload.get("resume", False)),
                        progress=progress,
                        # asyncio.Event.is_set() is a plain attribute read —
                        # safe to poll from the worker thread.
                        should_stop=cancel_token.is_set,
                        release_models=release_models,
                        consented_wipe=payload.get("consented_wipe"),
                    )
                elif kind == "dedup_all":
                    from neme_anima.dedup import run_dedup_all_scan
                    from neme_anima.pipeline import _resolve_thresholds
                    run_dedup_all_scan(
                        project=project,
                        cfg=_resolve_thresholds(project).dedup,
                        progress=progress,
                        release_models=release_models,
                    )
                elif kind == "rerun":
                    run_rerun(
                        project=project,
                        video_stem=str(payload["video_stem"]),
                        progress=progress,
                        release_models=release_models,
                    )
                else:
                    raise ValueError(f"unknown job kind: {kind!r}")
            except Exception:
                # Surface the full traceback to the server log; the progress
                # reporter has already been told about the failure by
                # run_extract / run_rerun and will mark the right stage red.
                logger.error(
                    "pipeline.crashed job=%s kind=%s\n%s",
                    job_id, kind, traceback.format_exc(),
                )
                raise

        try:
            await asyncio.to_thread(_do_work)
        finally:
            # Always release the paused waiter so a job that failed mid-pause
            # can't wedge the queue, and drop the registry entry.
            progress.resume()
            active_progresses.pop(job_id, None)

        logger.info("pipeline.done job=%s kind=%s", job_id, kind)
        await broadcaster.publish(Event(
            type="job.done",
            payload={"job_id": job_id, "project": project.slug, "source_idx": source_idx},
        ))

    return _pipeline_runner


def create_app(*, state_dir: Path | None = None) -> FastAPI:
    state_dir = (state_dir or default_state_dir())
    state_dir.mkdir(parents=True, exist_ok=True)

    registry = ProjectRegistry(state_dir / "db.sqlite")
    broadcaster = Broadcaster()
    active_progresses: dict[str, BroadcasterProgress] = {}  # noqa: F821
    queue_holder: dict[str, JobQueue] = {}
    queue = JobQueue(
        runner=_make_pipeline_runner(active_progresses, queue_holder),
        broadcaster=broadcaster,
    )
    queue_holder["queue"] = queue
    # Training has its own coordinator (one active subprocess at a time);
    # kept distinct from the extraction queue so the existing job-status
    # plumbing doesn't have to grow a second "kind" branch.
    from neme_anima.server.training_runner import TrainingManager
    training_manager = TrainingManager(broadcaster=broadcaster)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await queue.start()
        try:
            yield
        finally:
            await queue.stop()
            await training_manager.shutdown()

    app = FastAPI(title="neme-anima", lifespan=lifespan)
    app.state.registry = registry
    app.state.broadcaster = broadcaster
    app.state.queue = queue
    app.state.state_dir = state_dir
    app.state.active_progresses = active_progresses
    app.state.training = training_manager

    @app.get("/api/health")
    async def health() -> dict:
        return {"ok": True}

    @app.get("/api/version")
    async def app_version() -> dict:
        return {"version": _app_version()}

    @app.get("/api/locations")
    async def locations() -> dict:
        """Default folders, so the UI can prefill absolute paths (the
        browser can't know where the checkout is)."""
        from neme_anima import locations as loc

        return {
            "projects_dir": str(loc.projects_dir()),
            "state_dir": str(state_dir),
        }

    # Routers added later (Tasks 6-10) — currently stubs.
    from neme_anima.server.api import (
        characters,
        frames,
        llm,
        projects,
        refs,
        sources,
        tags,
        training,
    )
    from neme_anima.server.api import queue as queue_routes
    from neme_anima.server.api import ws as ws_routes
    app.include_router(projects.router)
    app.include_router(tags.router)
    app.include_router(characters.router)
    app.include_router(sources.router)
    app.include_router(refs.router)
    app.include_router(frames.router)
    app.include_router(llm.router)
    app.include_router(training.router)
    from neme_anima.server.api import settings as settings_routes
    app.include_router(settings_routes.router)
    app.include_router(queue_routes.router)
    app.include_router(ws_routes.router)

    # Static SPA fallback — must be added LAST so /api/* routes win.
    static_dir = Path(__file__).parent / "static"
    if static_dir.exists() and (static_dir / "index.html").exists():
        from starlette.responses import FileResponse
        from starlette.staticfiles import StaticFiles

        # Mount asset files under /assets/* so the SPA's hashed bundle URLs work.
        if (static_dir / "assets").exists():
            app.mount("/assets", StaticFiles(directory=static_dir / "assets"), name="assets")

        @app.get("/", include_in_schema=False)
        @app.get("/{full_path:path}", include_in_schema=False)
        async def spa_fallback(full_path: str = "") -> FileResponse:
            # Don't intercept API requests — return 404 for those.
            if full_path.startswith("api/"):
                from fastapi import HTTPException
                raise HTTPException(status_code=404)
            return FileResponse(static_dir / "index.html")

    return app
