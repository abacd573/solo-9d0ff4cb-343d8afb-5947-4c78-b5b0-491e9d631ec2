"""Integration tests for the Flask shared-weight checkpoint demo."""

from __future__ import annotations

import io
import json
import threading

import numpy as np
import pytest
from werkzeug.datastructures import MultiDict

from app.app import create_app, params_from_state
from app import model
from app.cache import SCORE_CACHE_LIMIT, ScoreCache


@pytest.fixture()
def app(tmp_path):
    return create_app(data_dir=str(tmp_path), secret_key="test-key")


@pytest.fixture()
def client(app):
    return app.test_client()


def _session_state(app, client):
    sid = client.session_transaction().get("sid") if False else None
    with client.session_transaction() as sess:
        sid = sess.get("sid")
    return app.extensions["demo_store"].read(sid)


def _npz(**arrays) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def test_healthz(client):
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.get_data(as_text=True) == "ok"


def test_index_renders_and_shows_sizes(client):
    resp = client.get("/")
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    assert "共享权重检查点验证" in body
    assert "全量 NPZ" in body and "共享权重 NPZ" in body


def test_initial_values_look_shared_but_independent(client, app):
    state = _session_state(app, client)
    embed = np.asarray(state["embed"])
    bias = np.asarray(state["bias"])
    assert np.allclose(embed, bias)


def test_train_merges_tied_gradients_and_updates_independent(client, app):
    client.post("/train")
    state = _session_state(app, client)
    embed = np.asarray(state["embed"])
    bias = np.asarray(state["bias"])

    grads = model.batch_gradients(model.initial_params())
    expected_embed = model.initial_params().embed - model.LR * model.merged_embed_gradient(grads)
    expected_bias = model.initial_params().bias - model.LR * grads["bias"]
    assert np.allclose(embed, expected_embed, atol=1e-12)
    assert np.allclose(bias, expected_bias, atol=1e-12)
    # Shared and independent weights start identical and must now diverge.
    assert np.max(np.abs(embed - bias)) > 0


def test_export_then_verify_both_formats(client, app):
    client.post("/train")
    for fmt in (model.FORMAT_FULL, model.FORMAT_TIED):
        client.post("/export", data={"fmt": fmt})
        client.post("/verify", data={"fmt": fmt})
        result = _session_state(app, client)["last_verify"]
        assert result["ok"] is True
        assert result["max_after_two_steps_diff"] == 0.0
        assert result["exact_match_after_two_steps"] is True
        assert result["tied_recheck"]["loaded_max_deviation"] == 0.0
        assert result["tied_recheck"]["continuous_max_deviation"] == 0.0
        # The independent weight moved differently from the shared tensor.
        assert result["independent_divergence_after_two_steps"] > 0


def test_verify_detects_difference_when_checkpoint_is_stale(client, app):
    client.post("/export", data={"fmt": model.FORMAT_FULL})
    # Keep training after exporting: the checkpoint no longer matches.
    client.post("/train")
    client.post("/verify", data={"fmt": model.FORMAT_FULL})
    result = _session_state(app, client)["last_verify"]
    assert result["ok"] is True
    assert result["max_after_two_steps_diff"] > 0


def test_download_returns_npz_readable_array_by_array(client):
    client.post("/export", data={"fmt": model.FORMAT_FULL})
    resp = client.get("/download?fmt=full_npz")
    assert resp.status_code == 200
    assert resp.mimetype == "application/octet-stream"
    data = np.load(io.BytesIO(resp.data), allow_pickle=False)
    assert set(data.files) == {"embed", "head", "bias"}
    assert data["embed"].shape == (model.V, model.D)
    assert np.allclose(data["embed"].T, data["head"])

    client.post("/export", data={"fmt": model.FORMAT_TIED})
    resp = client.get("/download?fmt=tied_npz")
    data = np.load(io.BytesIO(resp.data), allow_pickle=False)
    assert "tied_weights" in data.files and "__binding__" in data.files
    binding = json.loads(str(data["__binding__"]))
    assert binding["tied_weights"]["head"]["transform"] == "transpose"


def test_upload_good_checkpoint_applies_to_current_model(client, app):
    good = _npz(
        embed=np.ones((model.V, model.D)),
        head=np.ones((model.V, model.D)).T,
        bias=np.zeros((model.V, model.D)),
    )
    resp = client.post(
        "/load",
        data={"checkpoint": (io.BytesIO(good), "good.npz")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    body = resp.get_data(as_text=True)
    assert "加载成功" in body
    state = _session_state(app, client)
    assert np.allclose(np.asarray(state["embed"]), np.ones((model.V, model.D)))


def test_upload_mismatched_tied_arrays_is_rejected_and_model_kept(client, app):
    before = _session_state(app, client)
    embed = np.zeros((model.V, model.D))
    head = np.zeros((model.D, model.V))
    head[0, 0] = 5.0  # deliberately inconsistent with embed.T
    bad = _npz(embed=embed, head=head, bias=np.zeros((model.V, model.D)))
    resp = client.post(
        "/load",
        data={"checkpoint": (io.BytesIO(bad), "bad.npz")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    body = resp.get_data(as_text=True)
    assert "加载被拒绝" in body
    after = _session_state(app, client)
    assert np.allclose(np.asarray(before["embed"]), np.asarray(after["embed"]))
    assert np.allclose(np.asarray(before["bias"]), np.asarray(after["bias"]))
    assert after["last_load"]["loaded"] is False
    assert "互相矛盾" in after["last_load"]["reason"]


def test_upload_missing_array_is_rejected(client, app):
    bad = _npz(embed=np.zeros((model.V, model.D)), bias=np.zeros((model.V, model.D)))
    client.post(
        "/load",
        data={"checkpoint": (io.BytesIO(bad), "missing.npz")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    last = _session_state(app, client)["last_load"]
    assert last["loaded"] is False
    assert "缺少" in last["reason"]


def test_gradient_check_merged_tied_update():
    p = model.initial_params()
    eps = 1e-6

    def mean_loss(params):
        # Each sample's loss is already divided by the batch size, so summing
        # the per-sample losses yields the mean batch loss used by the gradients.
        return sum(
            model._sample_loss_and_grads(params, s, len(model.SAMPLES))[0]
            for s in model.SAMPLES
        )

    grads = model.batch_gradients(p)
    merged = model.merged_embed_gradient(grads)
    numeric = np.zeros_like(merged)
    for i in range(model.V):
        for j in range(model.D):
            a = p.copy()
            a.embed[i, j] += eps
            a.head = a.embed.T
            b = p.copy()
            b.embed[i, j] -= eps
            b.head = b.embed.T
            numeric[i, j] = (mean_loss(a) - mean_loss(b)) / (2 * eps)
    assert np.max(np.abs(numeric - merged)) < 1e-6


def test_tied_and_independent_weights_diverge_after_steps():
    p = model.initial_params()
    q = model.train_steps(p, 2)
    assert np.max(np.abs(q.head - q.embed.T)) == 0.0
    assert np.max(np.abs(q.bias - q.embed)) > 0.1


@pytest.mark.parametrize("exporter", ["export_full_npz", "export_tied_npz"])
def test_checkpoint_round_trip_is_exact(exporter):
    p = model.train_steps(model.initial_params(), 3)
    raw = getattr(model, exporter)(p)
    loaded, report = model.load_npz(raw, p)
    assert report["loaded"] is True
    assert loaded is not None
    assert model.max_abs_diff(loaded, p) == {"embed": 0.0, "head": 0.0, "bias": 0.0}


# ---------------------------------------------------------------------------
# Restricted-vocabulary prediction + score cache + embedding correction
# ---------------------------------------------------------------------------


def _predict(client, word, candidates):
    data = MultiDict([("input_word", word), *[("candidates", c) for c in candidates]])
    return client.post(
        "/predict",
        data=data,
        follow_redirects=True,
    )


def _sources(last_predict):
    return {e["word"]: e["source"] for e in last_predict["candidates"]}


def test_predict_normalises_only_within_selected_candidates(client, app):
    resp = _predict(client, "a", ["a", "b", "c"])
    assert resp.status_code == 200
    state = _session_state(app, client)
    result = state["last_predict"]
    assert result["input_word"] == "a"
    assert [e["word"] for e in result["candidates"]] == ["a", "b", "c"]
    # Probabilities form a distribution over the restricted set only.
    assert abs(sum(e["prob"] for e in result["candidates"]) - 1.0) < 1e-12
    assert all(0.0 <= e["prob"] <= 1.0 for e in result["candidates"])

    # Independent reference: raw score formula and a hand-rolled softmax.
    p = params_from_state(state)
    i = model.VOCAB.index("a")
    expected_scores = [
        model.score_pair(p, i, model.VOCAB.index(w)) for w in ("a", "b", "c")
    ]
    z = np.asarray(expected_scores)
    expected_probs = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
    assert np.allclose(
        [e["score"] for e in result["candidates"]], expected_scores, atol=1e-12
    )
    assert np.allclose(
        [e["prob"] for e in result["candidates"]], expected_probs, atol=1e-12
    )


def test_first_prediction_recomputes_then_second_reuses(client, app):
    _predict(client, "a", ["a", "b"])
    state = _session_state(app, client)
    assert state["last_predict"]["recomputed"] == 2
    assert state["last_predict"]["reused"] == 0
    assert all(e["source"] == "recomputed" for e in state["last_predict"]["candidates"])
    assert len(state["score_cache"]) == 2

    _predict(client, "a", ["a", "b"])
    state = _session_state(app, client)
    assert state["last_predict"]["reused"] == 2
    assert state["last_predict"]["recomputed"] == 0
    assert _sources(state["last_predict"]) == {"a": "reused", "b": "reused"}
    # Reuse must not duplicate cache entries.
    assert len(state["score_cache"]) == 2


def test_switching_candidate_set_reuses_overlap_and_keeps_other_cached(client, app):
    _predict(client, "a", ["a", "b"])
    # New candidate set: "a" overlaps (reuse), "c" is new (recompute); the
    # previously cached a->b score must remain in the cache for later reuse.
    _predict(client, "a", ["a", "c"])
    state = _session_state(app, client)
    assert _sources(state["last_predict"]) == {"a": "reused", "c": "recomputed"}
    keys = {e["key"] for e in state["score_cache"]}
    assert keys == {"0:0", "0:1", "0:2"}

    _predict(client, "a", ["a", "b", "c"])
    state = _session_state(app, client)
    assert _sources(state["last_predict"]) == {
        "a": "reused",
        "b": "reused",
        "c": "reused",
    }


def test_cached_score_matches_fresh_score_from_current_parameters(client, app):
    _predict(client, "a", ["a", "b"])
    state = _session_state(app, client)
    cached = {e["key"]: e["score"] for e in state["score_cache"]}
    p = params_from_state(state)
    assert cached["0:1"] == model.score_pair(p, 0, 1)


def test_predict_requires_at_least_one_candidate(client, app):
    resp = client.post(
        "/predict", data={"input_word": "a"}, follow_redirects=True
    )
    assert "至少勾选一个候选" in resp.get_data(as_text=True)
    state = _session_state(app, client)
    assert state["last_predict"] is None


def test_correction_updates_embed_and_output_weight_together(client, app):
    new_vector = [3.25, -1.0, 0.5, 4.0]
    resp = client.post(
        "/correct",
        data={"word": "b", "vector": "3.25, -1.0, 0.5, 4.0"},
        follow_redirects=True,
    )
    assert resp.status_code == 200
    state = _session_state(app, client)
    assert state["last_correct"]["applied"] is True
    p = params_from_state(state)
    # head == embed.T means the candidate output weight moves with the row.
    assert np.allclose(p.embed[1], new_vector)
    assert np.allclose(p.head[:, 1], new_vector)
    assert np.max(np.abs(p.head - p.embed.T)) == 0.0
    # The independent weight is not touched by an embedding correction.
    assert np.allclose(p.bias[1], model.initial_params().bias[1])


def test_correction_rejects_wrong_length_and_keeps_weights_and_cache(client, app):
    _predict(client, "a", ["a", "b"])
    before = _session_state(app, client)
    resp = client.post(
        "/correct", data={"word": "b", "vector": "1 2 3"}, follow_redirects=True
    )
    assert "长度不符" in resp.get_data(as_text=True)
    after = _session_state(app, client)
    assert np.array_equal(np.array(before["embed"]), np.array(after["embed"]))
    assert np.array_equal(np.array(before["bias"]), np.array(after["bias"]))
    assert after["last_correct"]["applied"] is False
    assert len(after["score_cache"]) == len(before["score_cache"]) == 2
    assert after["row_versions"] == before["row_versions"]


@pytest.mark.parametrize("bad_vector", ["1 2 nan 4", "inf, 0, 0, 0", "-inf 1 1 1"])
def test_correction_rejects_non_finite_values(client, app, bad_vector):
    _predict(client, "a", ["a", "b"])
    before = _session_state(app, client)
    resp = client.post(
        "/correct", data={"word": "b", "vector": bad_vector}, follow_redirects=True
    )
    assert "非有限值" in resp.get_data(as_text=True)
    after = _session_state(app, client)
    assert after["last_correct"]["applied"] is False
    assert np.array_equal(np.array(before["embed"]), np.array(after["embed"]))
    assert len(after["score_cache"]) == 2


def test_correction_rejects_unparseable_text(client, app):
    resp = client.post(
        "/correct", data={"word": "b", "vector": "1 two 3 4"}, follow_redirects=True
    )
    assert "无法解析" in resp.get_data(as_text=True)
    assert _session_state(app, client)["last_correct"]["applied"] is False


def test_correction_invalidates_only_affected_cached_scores(client, app):
    # Cache scores touching b either as input or as candidate, plus one
    # unrelated pair that must survive.
    _predict(client, "a", ["a", "b"])       # pairs 0:0, 0:1
    _predict(client, "b", ["c"])            # pair 1:2 (b as input)
    _predict(client, "c", ["d"])            # pair 2:3 (unrelated)
    state = _session_state(app, client)
    assert len(state["score_cache"]) == 4

    client.post("/correct", data={"word": "b", "vector": "9 9 9 9"}, follow_redirects=True)
    state = _session_state(app, client)
    # Purged on the spot: 0:1 (candidate b) and 1:2 (input b).
    assert state["last_correct"]["purged"] == 2
    keys = {e["key"] for e in state["score_cache"]}
    assert keys == {"0:0", "2:3"}
    # Surviving entries keep their original versions and still validate.
    assert state["row_versions"]["embed"][1] == 1
    assert state["row_versions"]["embed"][0] == 0
    assert state["row_versions"]["bias"][1] == 0  # bias row b never changed


def test_prediction_after_correction_recomputes_affected_and_reuses_rest(client, app):
    _predict(client, "a", ["a", "b", "c"])
    client.post("/correct", data={"word": "b", "vector": "5 5 5 5"}, follow_redirects=True)
    _predict(client, "a", ["a", "b", "c"])
    state = _session_state(app, client)
    assert _sources(state["last_predict"]) == {
        "a": "reused",
        "b": "recomputed",
        "c": "reused",
    }
    # The recomputed score reflects the new embedding row.
    p = params_from_state(state)
    b_entry = next(e for e in state["last_predict"]["candidates"] if e["word"] == "b")
    assert b_entry["score"] == model.score_pair(p, 0, 1)


def test_training_invalidates_cache_and_bumps_each_changed_row(client, app):
    _predict(client, "a", ["a", "b"])
    client.post("/train")
    state = _session_state(app, client)
    assert len(state["score_cache"]) == 0
    # An SGD step moves every row, so every row version is bumped once.
    assert state["row_versions"]["embed"] == [1] * model.V
    assert state["row_versions"]["bias"] == [1] * model.V
    # Fresh prediction after training recomputes and matches new parameters.
    _predict(client, "a", ["a", "b"])
    state = _session_state(app, client)
    p = params_from_state(state)
    for e in state["last_predict"]["candidates"]:
        j = model.VOCAB.index(e["word"])
        assert e["score"] == model.score_pair(p, 0, j)


def test_reset_clears_cache_versions_and_results(client, app):
    _predict(client, "a", ["a", "b"])
    client.post("/correct", data={"word": "b", "vector": "1 1 1 1"})
    client.post("/reset")
    state = _session_state(app, client)
    assert state["step"] == 0
    assert state["score_cache"] == []
    assert state["row_versions"] == {"embed": [0] * model.V, "bias": [0] * model.V}
    assert state["last_predict"] is None
    assert state["last_correct"] is None
    assert np.allclose(np.asarray(state["embed"]), model.initial_params().embed)


def test_accepted_load_bumps_versions_and_purges_cache(client, app):
    _predict(client, "a", ["a", "b"])
    good = _npz(
        embed=np.ones((model.V, model.D)),
        head=np.ones((model.V, model.D)).T,
        bias=np.zeros((model.V, model.D)),
    )
    client.post(
        "/load",
        data={"checkpoint": (io.BytesIO(good), "good.npz")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    state = _session_state(app, client)
    assert len(state["score_cache"]) == 0
    assert state["row_versions"]["embed"] == [1] * model.V
    assert state["row_versions"]["bias"] == [1] * model.V


def test_rejected_load_keeps_cache_and_versions(client, app):
    _predict(client, "a", ["a", "b"])
    before = _session_state(app, client)
    embed = np.zeros((model.V, model.D))
    head = np.zeros((model.D, model.V))
    head[0, 0] = 5.0
    bad = _npz(embed=embed, head=head, bias=np.zeros((model.V, model.D)))
    client.post(
        "/load",
        data={"checkpoint": (io.BytesIO(bad), "bad.npz")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    after = _session_state(app, client)
    assert len(after["score_cache"]) == 2
    assert after["row_versions"] == before["row_versions"]


def test_cache_respects_64_entry_limit_with_lru_eviction():
    cache = ScoreCache()
    # Synthetic row ids beyond the toy vocabulary: the cache is generic over
    # (input, candidate) pairs, and routes are responsible for id validity.
    # Distinct ids are needed here because the 5-word vocabulary only has 25
    # distinct pairs and could never fill the 64-entry cap.
    versions = {"embed": list(range(128)), "bias": list(range(128))}
    assert cache.limit == SCORE_CACHE_LIMIT == 64
    for k in range(65):
        cache.put(k, k + 1, float(k), versions)
    assert len(cache) == 64
    # The very first entry (k=0) is the LRU and must have been evicted.
    assert cache.get(0, 1, versions) is None
    # The most recently inserted entry is still present.
    assert cache.get(64, 65, versions) == 64.0


def test_lru_recency_marks_reused_entries():
    cache = ScoreCache(limit=2)
    versions = {"embed": [0] * model.V, "bias": [0] * model.V}
    cache.put(0, 0, 1.0, versions)
    cache.put(0, 1, 2.0, versions)
    cache.get(0, 0, versions)  # touch first entry; 0:1 becomes eviction target
    cache.put(0, 2, 3.0, versions)
    assert cache.get(0, 1, versions) is None
    assert cache.get(0, 0, versions) == 1.0
    assert cache.get(0, 2, versions) == 3.0


def test_cache_round_trips_through_session_state(client, app):
    _predict(client, "a", ["a", "b", "c"])
    state = _session_state(app, client)
    rebuilt = ScoreCache.from_state(state["score_cache"])
    versions = state["row_versions"]
    assert rebuilt.get(0, 1, versions) == model.score_pair(
        params_from_state(state), 0, 1
    )
    assert len(rebuilt) == 3


def test_full_prediction_uses_one_consistent_parameter_snapshot(client, app):
    # Interleave corrections between requests; within any single prediction
    # every score must be computable from the params snapshot stored at the
    # end of that same request.
    _predict(client, "a", ["a", "b", "c"])
    client.post("/correct", data={"word": "b", "vector": "2 2 2 2"})
    client.post("/train")
    resp = _predict(client, "a", ["a", "b", "c", "d"])
    assert resp.status_code == 200
    state = _session_state(app, client)
    p = params_from_state(state)
    for e in state["last_predict"]["candidates"]:
        j = model.VOCAB.index(e["word"])
        assert e["score"] == model.score_pair(p, 0, j)
    assert abs(sum(e["prob"] for e in state["last_predict"]["candidates"]) - 1.0) < 1e-12


def test_concurrent_predictions_keep_snapshots_consistent(client, app):
    errors: list[Exception] = []

    def worker(word: str) -> None:
        try:
            for _ in range(5):
                _predict(client, word, ["a", "b", "c"])
        except Exception as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(w,)) for w in ("a", "b", "c")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    state = _session_state(app, client)
    # All distinct (input, candidate) pairs across the three inputs.
    assert len(state["score_cache"]) <= SCORE_CACHE_LIMIT
    p = params_from_state(state)
    versions = state["row_versions"]
    cache = ScoreCache.from_state(state["score_cache"])
    for entry in cache.to_state():
        assert entry["score"] == model.score_pair(p, entry["input_id"], entry["cand_id"])
        assert cache.get(entry["input_id"], entry["cand_id"], versions) is not None
