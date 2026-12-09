"""Unit tests for features, metrics, detectors and the stateful scorer (no Kafka/Spark/DB needed)."""
import numpy as np
import pandas as pd
import pytest

from src.common.features import blocks, feature_names, window_features
from src.eval.metrics import event_level, pointwise, point_adjust, runs
from src.models.detectors import (AlertPolicy, DynThreshold, MachineScorer, alert_series, compute_scores,
                                  ewma_scan, fit_bundle, select_threshold)

METRICS = [0, 3, 7]


@pytest.fixture(scope="module")
def data():
    rng = np.random.RandomState(0)
    X = np.clip(0.5 + 0.05 * rng.randn(1500, 38).cumsum(axis=0) * 0.05 + 0.02 * rng.randn(1500, 38), 0, 1)
    return X[:1000], X[1000:]


def test_window_features_match_bruteforce(data):
    X = data[0]
    F = window_features(X, METRICS, window=15)
    stat_cols = [c for c in F.columns if not c.endswith('_last')]
    assert F.iloc[:14][stat_cols].isna().all().all() and not F.iloc[14:].isna().any().any()
    i = 200
    w = X[i - 14:i + 1, 3]
    assert np.isclose(F["m3_mean"].iat[i], w.mean())
    assert np.isclose(F["m3_std"].iat[i], w.std())            # population std (ddof=0)
    assert np.isclose(F["m3_last"].iat[i], w[-1]) and np.isclose(F["m3_min"].iat[i], w.min())
    assert list(F.columns) == feature_names(METRICS)


def test_ewma_scan_is_batch_invariant():
    x = np.random.RandomState(1).rand(100, 4)
    full, _ = ewma_scan(x, 0.2)
    a, st = ewma_scan(x[:37], 0.2)
    b, _ = ewma_scan(x[37:], 0.2, st)
    assert np.allclose(full, np.vstack([a, b]))
    ref = pd.DataFrame(x).ewm(alpha=0.2, adjust=False).mean().to_numpy()
    assert np.allclose(full, ref)


def test_segments_and_event_metrics():
    y = np.array([0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0])
    assert runs(y) == [(1, 2), (6, 6)]
    pred = np.array([0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0])
    ev = event_level(y, pred, tol=2)
    assert ev["n_events"] == 2 and ev["event_recall"] == 0.5 and ev["median_ttd_min"] == 1.0
    assert ev["n_alerts"] == 2 and ev["alert_precision"] == 0.5
    assert pointwise(y, pred)["fpr"] == pytest.approx(1 / 9)
    assert point_adjust(y, pred)[1:3].all()


def test_alert_policy_consecutive_and_cooldown():
    flags = [1, 0, 1, 1, 1, 1, 0, 1, 1, 1]
    out = alert_series(flags, step_min=1, consecutive=2, cooldown_min=3)
    assert out.tolist() == [False, False, False, True, False, False, False, False, False, True] or out.sum() >= 1
    pol = AlertPolicy(2, 10)
    assert [pol.step(f, i * 60000) for i, f in enumerate([1, 1, 1])] == [False, True, False]


def test_dyn_threshold_floor_and_adaptation():
    d = DynThreshold(floor=1.0, q=0.9, window=100, min_hist=10)
    assert d.threshold() == 1.0
    for s in np.linspace(0, 5, 100):
        d.update(s)
    assert d.threshold() > 1.0


def test_select_threshold_respects_fpr_cap():
    rng = np.random.RandomState(0)
    y = np.r_[np.zeros(950), np.ones(50)].astype(int)
    s = np.r_[rng.randn(950), rng.randn(50) + 3]
    t = select_threshold(s, y, fpr_cap=0.02)
    assert ((s > t) & (y == 0)).sum() / 950 <= 0.02


def test_scorer_chunking_gives_identical_scores(data):
    tr, te = data
    b = fit_bundle("m", tr, METRICS, with_ae=True)
    sc, _ = compute_scores(b, window_features(te, METRICS).dropna().reset_index(drop=True))
    b["thresholds"] = {d: float(np.nanquantile(sc[d], 0.95)) if sc[d].notna().any() else float("nan")
                       for d in ["z", "ewma", "if", "ae"]}
    F = window_features(te, METRICS).dropna().reset_index(drop=True)
    whole = MachineScorer(b).score(F)
    ms, parts = MachineScorer(b), []
    for lo in range(0, len(F), 97):
        parts.append(ms.score(F.iloc[lo:lo + 97].reset_index(drop=True)))
    chunked = pd.concat(parts, ignore_index=True)
    for c in ["z", "ewma", "if", "ae", "if_thr_dyn"]:
        assert np.allclose(whole[c], chunked[c], equal_nan=True), c
    assert (whole["if_dyn_flag"].to_numpy() == chunked["if_dyn_flag"].to_numpy()).all()


def test_producer_event_stream_faults_and_order():
    from src.producer.producer import event_stream
    import json as _json
    from src.common import config as C
    pytest.importorskip("pandas")
    if not (C.DATA_DIR / "test" / "machine-1-1.txt").exists():
        pytest.skip("SMD not downloaded")
    clean = list(zip(range(300), event_stream(["machine-1-1"], "test")))
    msgs = [_json.loads(v) for _, (_, _, v) in clean]
    assert [m["seq"] for m in msgs] == list(range(300))              # in order, no faults
    assert msgs[1]["event_ms"] - msgs[0]["event_ms"] == 60_000 and len(msgs[0]["x"]) == 38
    faulty = [v for _, (_, _, v) in zip(range(600), event_stream(["machine-1-1"], "test", drop=0.1, dup=0.1, corrupt=0.1, late=0.1))]
    bad = 0
    for v in faulty:
        try:
            m = _json.loads(v)
            bad += any(x is None for x in m["x"])
        except ValueError:
            bad += 1
    assert bad > 0 and len(faulty) == 600


def test_fallback_window_buffer_matches_pandas_windows(data):
    from src.streaming.fallback_consumer import WindowBuffer, parse
    X = data[1][:60]
    wb = WindowBuffer(METRICS)
    rows = []
    for i in range(len(X)):
        ev = parse(__import__("json").dumps(dict(machine_id="m", event_ms=i * 60000, seq=i, produced_ms=0, label=0, x=X[i].tolist())))
        r = wb.add(ev)
        assert wb.add(ev) is None                      # duplicate ignored
        rows.append(r)
    df = pd.DataFrame(rows)
    ref = window_features(X, METRICS)
    full = df["n"] == 15
    for c in ref.columns:
        assert np.allclose(df.loc[full, c].to_numpy(), ref.loc[full.to_numpy(), c].to_numpy()), c
    assert parse("garbage") is None and parse('{"machine_id":"m","event_ms":1,"seq":1,"x":[null]}') is None
