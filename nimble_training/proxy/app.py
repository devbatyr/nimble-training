"""trading-nimble proxy: one process, forwards to Ollama `/v1/systemone`, adds `model_version`, serves `/calibration` and `/health`.

No arithmetic on probabilities (the temperature stays 1.0; a change would be a separate decision). Ollama's `noul` is passed through as is.
The model_version rule is the one of the FastAPI server (nimble_training/server/calibration.py): adapter revision + hash of calibration.json.
Errors follow Phase 1: 400 bad request, 404 unknown model, 413 prompt too long (only when Ollama reports it: the proxy has no tokenizer),
503 Ollama unavailable / model missing / timeout. Requests of clients that already went away never reach Ollama (backlog Phase 1).
"""
import asyncio
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import yaml
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from nimble_training import REPO_ROOT
from nimble_training.noul import questions_to_schema
from nimble_training.server import calibration as calibration_mod

log = logging.getLogger("trading_nimble_proxy")


def load_config(path=None) -> dict:
    config = yaml.safe_load(Path(path or REPO_ROOT / "configs" / "proxy.yaml").read_text())
    config["calibration_path"] = str(REPO_ROOT / config["calibration_path"])
    return config


def error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


async def client_gone(request: Request) -> bool:
    """True when the caller has closed the connection (its request would only occupy the queue)."""
    return await request.is_disconnected()


def create_app(config: dict, client: httpx.AsyncClient | None = None) -> FastAPI:
    cal = calibration_mod.load(config["calibration_path"])
    version = calibration_mod.model_version(config["version_prefix"], cal["adapter_revision"], cal)
    if cal.get("model_version") != version:
        raise ValueError(f"{config['calibration_path']}: model_version is {cal.get('model_version')!r}, expected {version!r}")
    if cal["model"] != config["model_name"]:
        raise ValueError("calibration.json model does not match the configured model name")
    state = {"client": client, "lock": asyncio.Lock(), "dropped": 0, "served": 0}

    @asynccontextmanager
    async def lifespan(app):
        own = state["client"] is None
        if own:
            state["client"] = httpx.AsyncClient(base_url=config["ollama_url"], timeout=config["request_timeout_s"])
        yield
        if own:
            await state["client"].aclose()

    app = FastAPI(title="trading-nimble-proxy", lifespan=lifespan)
    app.state.model_version = version
    app.state.proxy = state

    @app.get("/health")
    async def health():
        try:
            resp = await state["client"].get("/api/tags", timeout=config["health_timeout_s"])
            names = {m.get("name") for m in resp.json().get("models", [])}
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"status": "ollama_unavailable", "error": repr(exc)}, status_code=503)
        if config["ollama_model"] not in names:
            return JSONResponse({"status": "model_missing", "error": f"{config['ollama_model']} is not in Ollama"}, status_code=503)
        return {"status": "ok", "model": config["model_name"], "model_version": version, "ollama_model": config["ollama_model"]}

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
        schema, problem = questions_to_schema(body.get("questions"))
        if problem:
            return error(400, problem)
        if len(context.encode()) + sum(len(q["description"].encode()) for q in schema.values()) > config["max_text_bytes"]:
            return error(400, f"text and schema must not exceed {config['max_text_bytes']} bytes")
        upstream = {"model": config["ollama_model"], "state": context, "questions": body["questions"]}
        if config.get("keep_alive") is not None:
            upstream["keep_alive"] = config["keep_alive"]

        async with state["lock"]:  # FIFO towards Ollama, like the FastAPI server
            if await client_gone(request):
                state["dropped"] += 1
                log.info("client is gone, request dropped before Ollama (%d dropped so far)", state["dropped"])
                return error(499, "client closed the request")
            started = time.perf_counter()
            try:
                resp = await state["client"].post("/v1/systemone", json=upstream)
            except httpx.TimeoutException:
                return error(503, "Ollama timed out")
            except httpx.HTTPError as exc:
                return error(503, f"Ollama unavailable: {exc!r}")
            seconds = time.perf_counter() - started
        if resp.status_code == 413:
            return error(413, "prompt is too long for the model")
        if resp.status_code == 400:
            return error(400, f"Ollama rejected the request: {resp.text[:200]}")
        if resp.status_code != 200:
            return error(503, f"Ollama answered {resp.status_code}: {resp.text[:200]}")
        try:
            data = resp.json()
            answers = {name: {"type": "noul", "noul": float(data["answers"][name]["noul"])} for name in schema}
            tokens = int(data["usage"]["input_tokens"])
        except Exception:  # noqa: BLE001
            log.exception("unexpected Ollama answer")
            return error(503, "unexpected answer from Ollama")
        state["served"] += 1
        log.info("proxied %d question(s), %d prompt tokens in %.3fs", len(schema), tokens, seconds)
        return {"model": config["model_name"], "model_version": version, "answers": answers, "usage": {"input_tokens": tokens}}

    return app
