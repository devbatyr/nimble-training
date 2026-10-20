"""FastAPI app. One process, one model in memory, GPU access serialized by a FIFO lock."""
import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import yaml
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from nimble_training import REPO_ROOT
from nimble_training.errors import PromptTooLong
from nimble_training.server import calibration as calibration_mod

log = logging.getLogger("trading_nimble")


def load_config(path=None) -> dict:
    config = yaml.safe_load(Path(path or REPO_ROOT / "configs" / "server.yaml").read_text())
    config["calibration_path"] = str(REPO_ROOT / config["calibration_path"])
    return config


def error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def parse_questions(questions):
    """Contract noul questions -> Nimble schema. Returns (schema, None) or (None, error message)."""
    if not isinstance(questions, dict) or not questions:
        return None, "questions must be a non-empty object"
    schema = {}
    for name, question in questions.items():
        if not isinstance(name, str) or not name.strip():
            return None, "question names must be non-empty strings"
        if not isinstance(question, dict):
            return None, f"{name}: question must be an object"
        qtype = question.get("type")
        if qtype != "noul":
            return None, f"{name}: question type {qtype!r} is unsupported in v0 (only 'noul')"
        instructions = question.get("instructions")
        if not isinstance(instructions, str) or not instructions.strip():
            return None, f"{name}: instructions must be a non-empty string"
        schema[name] = {"type": "boolean", "description": instructions}
    return schema, None


def create_app(config: dict, scorer=None, scorer_factory=None, warmup=None) -> FastAPI:
    """`scorer` is preloaded (tests); otherwise `scorer_factory(config)` runs in the background at startup,
    then `warmup(scorer, config)` (if given) before /health turns 200."""
    cal = calibration_mod.load(config["calibration_path"])
    version = calibration_mod.model_version(config["version_prefix"], cal["adapter_revision"], cal)
    if cal.get("model_version") != version:
        raise ValueError(f"{config['calibration_path']}: model_version is {cal.get('model_version')!r}, expected {version!r} "
                         f"(run: python -m nimble_training.server.calibration <file> {config['version_prefix']})")
    if cal["model"] != config["model_name"]:
        raise ValueError("calibration.json model does not match the configured model name")

    state = {"scorer": scorer, "ready": scorer is not None, "error": None, "lock": asyncio.Lock()}

    def load_and_warm():
        try:
            started = time.time()
            state["scorer"] = scorer_factory(config)
            log.info("model loaded in %.1fs", time.time() - started)
            if warmup is not None:
                started = time.time()
                warmup(state["scorer"], config)
                log.info("warm-up done in %.1fs", time.time() - started)
            state["ready"] = True
        except Exception as exc:  # keep serving /health with the reason instead of dying silently
            log.exception("startup failed")
            state["error"] = repr(exc)

    @asynccontextmanager
    async def lifespan(app):
        task = None
        if scorer is None:
            task = asyncio.create_task(asyncio.to_thread(load_and_warm))
        yield
        if task is not None and not task.done():
            task.cancel()

    app = FastAPI(title="trading-nimble", lifespan=lifespan)
    app.state.server = state
    app.state.model_version = version

    @app.get("/health")
    async def health():
        if state["ready"]:
            return {"status": "ok", "model": config["model_name"], "model_version": version}
        return JSONResponse({"status": "starting" if state["error"] is None else "failed", "error": state["error"]},
                            status_code=503)

    @app.get("/v1/models/{name}/calibration")
    async def get_calibration(name: str):
        if name != config["model_name"]:
            return error(404, f"model {name!r} not found")
        return cal

    @app.post("/v1/systemone")
    async def systemone(request: Request):
        try:
            body = await request.json()
        except Exception:
            return error(400, "request body must be JSON")
        if not isinstance(body, dict):
            return error(400, "request body must be a JSON object")
        if body.get("model") != config["model_name"]:
            return error(404, f"model {body.get('model')!r} not found; this server serves {config['model_name']!r}")
        context = body.get("state")
        if not isinstance(context, str) or not context.strip():
            return error(400, "state must be a non-empty string")
        schema, problem = parse_questions(body.get("questions"))
        if problem:
            return error(400, problem)
        size = len(context.encode()) + sum(len(q["description"].encode()) for q in schema.values())
        if size > config["max_text_bytes"]:
            return error(400, f"text and schema must not exceed {config['max_text_bytes']} bytes")
        if not state["ready"]:
            return error(503, "model is not ready yet")

        async with state["lock"]:  # FIFO: concurrent requests wait, one forward pass at a time
            started = time.perf_counter()
            try:
                result = await run_in_threadpool(state["scorer"].score, context, schema)
            except PromptTooLong as exc:
                return error(413, str(exc))
            except Exception:
                log.exception("scoring failed")
                return error(500, "scoring failed")
            seconds = time.perf_counter() - started
        tokens = sum(f["prompt_token_count"] for f in result["fields"].values())
        log.info("scored %d question(s), %d prompt tokens in %.3fs", len(schema), tokens, seconds)
        answers = {name: {"type": "noul", "noul": result["fields"][name]["scores"]["true"]} for name in schema}
        return {"model": config["model_name"], "model_version": version, "answers": answers,
                "usage": {"input_tokens": tokens}}

    return app
