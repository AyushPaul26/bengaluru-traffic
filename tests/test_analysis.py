"""Analysis and forecast, end to end on synthetic data with known, planted bottlenecks."""

import sys

import pandas as pd
import pytest

import analyze
import config
import demo_data
import forecast


def make_demo(tmp_path, monkeypatch, days):
    path = tmp_path / f"demo_{days}.csv"
    monkeypatch.setattr(sys, "argv", ["demo_data.py", "--days", str(days), "--out", str(path)])
    demo_data.main()
    return path


def test_mark_heads_finds_where_the_queue_starts():
    # Travel order 1 -> 4: segments 2 and 3 congested, 4 flowing, so 3 is the head of a
    # 2-segment queue; segment 2 is spillback, not a separate cause.
    ts = pd.Timestamp("2026-11-02 09:00+05:30")
    df = pd.DataFrame({"direction": "N", "date": ts.date(), "bin": "09:00", "timestamp": ts,
                       "seg_order": [1, 2, 3, 4], "congested": [False, True, True, False]})
    out = analyze.mark_heads(df).set_index("seg_order")
    assert out.is_head.tolist() == [False, False, True, False]
    assert out.loc[3, "queue_segments"] == 2


def test_analyze_ranks_the_planted_evening_bottleneck_first(tmp_path, monkeypatch):
    src = make_demo(tmp_path, monkeypatch, days=7)
    monkeypatch.setattr(config, "OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setattr(sys, "argv", ["analyze.py", str(src)])
    analyze.main()
    report = (tmp_path / "out" / "bottleneck_report.md").read_text()
    first = next(line for line in report.splitlines() if line.startswith("| 1 |"))
    assert "4. Kadubeesanahalli -> Marathahalli Bridge" in first
    assert (tmp_path / "out" / "heatmap_N.png").exists()


def test_forecast_horizons_follow_the_sample_interval(monkeypatch):
    assert forecast.horizons() == [15, 30, 60]
    monkeypatch.setattr(config, "INTERVAL_MINUTES", 30)
    assert forecast.horizons() == [30, 60]


def test_load_rain_fills_only_missing_observations_and_reports_timestamp_shares(tmp_path):
    times = pd.date_range("2026-11-02 09:00", periods=5, freq="15min", tz="Asia/Kolkata")
    df = pd.DataFrame({"timestamp": [times[0], times[0], times[1], times[2], times[3]],
                       "precip_mm": [0.0, 0.0, 2.0, None, None],
                       "precip_fc_30_mm": [1.0, 3.0, 4.0, 5.0, None]})
    weather_path = tmp_path / "weather.csv"
    pd.DataFrame({"timestamp": times, "precip_mm": [9.0, 8.0, 7.0, None, 6.0]}).to_csv(
        weather_path, index=False)

    rain, source = forecast.load_rain(df, weather_path)

    assert rain["precip_mm"].reindex(times).iloc[:3].tolist() == [0.0, 2.0, 7.0]
    assert pd.isna(rain.loc[times[3], "precip_mm"])
    assert rain.loc[times[4], "precip_mm"] == 6.0  # still usable as an observed target
    assert rain.loc[times[0], "precip_fc_30_mm"] == 2.0
    assert rain.loc[times[2], "precip_fc_30_mm"] == 5.0
    assert "logged: 2/4 timestamps (50%)" in source
    assert f"backfilled from {weather_path}: 1/4 (25%)" in source
    assert "missing: 1/4 (25%)" in source


def test_load_rain_preserves_legacy_and_no_weather_cases(tmp_path):
    times = pd.date_range("2026-11-02 09:00", periods=2, freq="15min", tz="Asia/Kolkata")
    weather_path = tmp_path / "weather.csv"
    pd.DataFrame({"timestamp": times, "precip_mm": [3.0, 0.0]}).to_csv(weather_path, index=False)

    old = pd.DataFrame({"timestamp": times})
    rain, source = forecast.load_rain(old, weather_path)
    assert rain["precip_mm"].tolist() == [3.0, 0.0]
    assert "logged: 0/2 timestamps (0%)" in source
    assert "2/2 (100%)" in source

    mixed = old.assign(precip_mm=[0.0, None], precip_fc_30_mm=[1.0, 2.0])
    rain, source = forecast.load_rain(mixed, None)
    assert rain.loc[times[0], "precip_mm"] == 0.0
    assert pd.isna(rain.loc[times[1], "precip_mm"])
    assert rain["precip_fc_30_mm"].tolist() == [1.0, 2.0]
    assert "backfilled: 0/2 (0%)" in source
    assert "missing: 1/2 (50%)" in source

    complete = old.assign(precip_mm=[0.0, 2.0])
    rain, source = forecast.load_rain(complete, tmp_path / "unused.csv")
    assert rain["precip_mm"].tolist() == [0.0, 2.0]
    assert "logged: 2/2 timestamps (100%)" in source


@pytest.mark.slow
def test_forecast_report_identifies_mixed_rain_sources(tmp_path, monkeypatch):
    src = make_demo(tmp_path, monkeypatch, days=10)
    df = pd.read_csv(src)
    timestamps = df["timestamp"].drop_duplicates().sort_values().reset_index(drop=True)
    weather_path = tmp_path / "weather.csv"
    df[["timestamp", "precip_mm"]].drop_duplicates("timestamp").to_csv(weather_path, index=False)
    missing = df["timestamp"].isin(timestamps.iloc[:len(timestamps) // 2])
    df.loc[missing, [c for c in df.columns if c.startswith("precip_")]] = None
    df.to_csv(src, index=False)

    out = tmp_path / "forecast"
    monkeypatch.setattr(forecast, "OUT", str(out))
    monkeypatch.setattr(sys, "argv", ["forecast.py", str(src), "--test-days", "2",
                                     "--weather", str(weather_path)])
    forecast.main()

    report = (out / "report.md").read_text()
    total = len(timestamps)
    assert f"Rain: logged: {total // 2}/{total} timestamps (50%)" in report
    assert f"backfilled from {weather_path}: {total // 2}/{total} (50%)" in report
    assert f"missing: 0/{total} (0%)" in report
    assert "observed rain stands in for the forecast" in report


@pytest.mark.slow
@pytest.mark.parametrize("interval", [15, 30])
def test_forecast_model_beats_live_traffic_baseline(tmp_path, monkeypatch, interval):
    # 30 min is the README's cost-saving setting; it used to break the 15-minute horizon.
    monkeypatch.setattr(config, "INTERVAL_MINUTES", interval)
    monkeypatch.setattr(forecast, "STEP", pd.Timedelta(minutes=interval))
    src = make_demo(tmp_path, monkeypatch, days=35)
    monkeypatch.setattr(forecast, "OUT", str(tmp_path / "forecast"))
    monkeypatch.setattr(sys, "argv", ["forecast.py", str(src), "--test-days", "7"])
    forecast.main()
    m = pd.read_csv(tmp_path / "forecast" / "metrics.csv").set_index(["horizon_min", "method"])
    expected = [15, 30, 60] if interval == 15 else [30, 60]
    assert sorted(set(m.index.get_level_values("horizon_min"))) == expected
    # "now" can only be exact if the target were the present: a horizon of zero steps.
    assert (m.xs("now", level="method").mape > 0).all()
    for h in (30, 60):
        assert m.loc[(h, "model"), "mape_peak"] < m.loc[(h, "now"), "mape_peak"]
    assert (tmp_path / "forecast" / "example.png").exists()
