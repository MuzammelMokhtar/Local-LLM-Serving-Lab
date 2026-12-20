"""Integration tests: real transformers generate(), real FastAPI app, tiny model.

These are the tests that catch version drift. The unit tests prove the maths;
these prove the pieces still fit together against whichever transformers is
installed. They need no network and no model download.
"""
import json
import os
import time

os.environ.setdefault("SATURATE_EAGER_LOAD", "0")

import pytest
import torch
from fastapi.testclient import TestClient

from tiny_model import tiny
from app.engine import kv_cache as kv
from app.engine.kv_cache import bytes_per_token
from app.engine.loader import registry
from app.main import app


@pytest.fixture()
def client():
    model, tok = tiny()
    registry.model = registry.base_model = model
    registry.tokenizer = tok
    registry.model_id, registry.precision = "tiny-qwen2", "fp16"
    registry.meta = {
        "params": sum(p.numel() for p in model.parameters()),
        "weight_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
        "kv_bytes_per_token": bytes_per_token(model.config), "load_weights_s": 0.0}
    yield TestClient(app)
    registry.unload()


def events(resp):
    return [json.loads(l[5:]) for l in resp.text.split("\n") if l.startswith("data:")]


def wait_job(client, job_id, tries=120):
    for _ in range(tries):
        job = client.get(f"/api/arch/job/{job_id}").json()
        if job["status"] != "running":
            return job
        time.sleep(0.25)
    raise AssertionError("job did not finish")


def test_int8_cache_survives_real_generate_and_matches_fp16(client):
    model, tok = registry.model, registry.tokenizer
    ids = tok("The KV cache stores keys and values for every token. " * 6, return_tensors="pt")
    run = lambda cache: model.generate(**ids, max_new_tokens=32, do_sample=False,
                                       past_key_values=cache, use_cache=True, pad_token_id=0)
    base, quant = run(kv.make_cache("fp16")), run(kv.QuantizedKVCache(residual=16))
    assert base.shape == quant.shape
    assert (base == quant).float().mean() > 0.9      # greedy output barely moves


@pytest.mark.parametrize("mode", ["fp16", "int8"])
def test_chat_stream_emits_tokens_then_stats(client, mode):
    r = client.post("/api/chat/stream", json={
        "messages": [{"role": "user", "content": "hello there"}],
        "max_new_tokens": 16, "kv_mode": mode, "temperature": 0.0})
    evs = events(r)
    kinds = [e["type"] for e in evs]
    assert "error" not in kinds and kinds[-1] == "done" and "stats" in kinds
    stats = next(e for e in evs if e["type"] == "stats")
    assert stats["output_tokens"] > 0 and stats["roofline"]["ceiling_tps"] > 0
    assert stats["kv_mode"] == mode


def test_speculative_disables_int8_and_says_so(client):
    r = client.post("/api/chat/stream", json={
        "messages": [{"role": "user", "content": "hello"}], "max_new_tokens": 16,
        "speculative": 6, "kv_mode": "int8", "temperature": 0.0})
    stats = next(e for e in events(r) if e["type"] == "stats")
    assert stats["kv_mode"] == "fp16" and any("int8 KV disabled" in n for n in stats["notes"])


def test_failed_model_load_reaches_the_client_as_an_error_event(client, monkeypatch):
    registry.unload()
    monkeypatch.setattr(registry, "load", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    r = client.post("/api/chat/stream", json={"messages": [{"role": "user", "content": "hi"}]})
    evs = events(r)
    assert r.status_code == 200 and evs[0]["type"] == "error" and "offline" in evs[0]["message"]


def test_api_answers_immediately_while_the_model_is_still_loading(monkeypatch):
    from app import main
    registry.unload()

    def slow_load(*a, **k):
        registry.loading = True
        time.sleep(1.0)
        registry.loading = False

    monkeypatch.setattr(registry, "load", slow_load)
    monkeypatch.setattr(main.settings, "eager_load", True)
    with TestClient(main.app) as c:
        t0 = time.time()
        health = c.get("/healthz").json()
        assert time.time() - t0 < 0.5, "startup must not block on the model"
        assert health["status"] == "ok"
    registry.unload()


def test_sparse_endpoints(client):
    r = client.get("/api/arch/sparse/pattern?kind=sliding_global&seq_len=128&window=32&n_global=4&size=32")
    assert r.status_code == 200 and 0 < r.json()["density"] < 1
    f = client.get("/api/arch/sparse/fidelity?seq_len=256&window=64").json()
    assert f["cosine_similarity"] > 0.5
    assert client.get("/api/arch/sparse/pattern?kind=nonsense").status_code == 422


def test_moe_route_reports_every_moe_layer(client):
    r = client.post("/api/arch/moe/route", json={
        "n_experts": 4, "top_k": 2, "batch": 2, "seq_len": 32, "d_model": 64, "n_layers": 4})
    assert r.status_code == 200
    body = r.json()
    assert len(body["routing"]) == 2                       # every second block is MoE
    assert 0 < body["params"]["active_fraction"] < 1


def test_kernel_status_never_compiles_and_verify_passes(client):
    t0 = time.time()
    status = client.get("/api/arch/kernels/status").json()
    assert time.time() - t0 < 1.0 and "toolchain" in status
    jid = client.post("/api/arch/kernels/verify").json()["job_id"]
    job = wait_job(client, jid)
    assert job["status"] == "done" and job["result"]["all_pass"]


def test_dynamic_confidence_profiles_every_layer(client):
    jid = client.post("/api/arch/dynamic/confidence", json={"prompt": "why is decode slow"}).json()["job_id"]
    job = wait_job(client, jid)
    assert job["status"] == "done"
    assert job["result"]["n_layers"] == registry.model.config.num_hidden_layers


def test_agent_stream_terminates_with_final_or_error(client):
    r = client.post("/api/agent/stream", json={"question": "what is 17*23+4", "max_steps": 2})
    kinds = [e["type"] for e in events(r)]
    assert kinds[-1] == "done" and ("final" in kinds or "error" in kinds)
