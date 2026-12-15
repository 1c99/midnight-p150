"""The throughput table without a device: statistics, tiles/s, and the card rows (only p150 rows show a number)."""

import pytest

from tt_midnight import speed


def test_summarize_reports_tiles_per_second_at_the_median():
    r = speed.row("device_trace", [10.0] * 9 + [30.0], batch=8, warmup=5, simulator=False)
    assert (r["n"], r["p50_ms"], r["status"]) == (10, 10.0, "measured")
    assert r["tiles_per_s"] == 800.0
    assert r["p90_ms"] == pytest.approx(12.0)


def test_no_samples_is_an_error():
    with pytest.raises(ValueError):
        speed.row("device_trace", [], batch=1, warmup=0, simulator=False)


def test_render_puts_both_profiles_on_one_row_and_shows_numbers_only_for_p150_rows():
    fast = speed.table([speed.row("device_trace", [20.0] * 50, batch=4, warmup=5, simulator=False),
                        speed.failed("served_predict", RuntimeError("boom"), batch=1)], {"profile": "fast"})
    acc = speed.table([speed.row("device_trace", [99.0] * 50, batch=4, warmup=5, simulator=True),
                       speed.row("served_predict", [31.0] * 50, batch=1, warmup=5, simulator=False)],
                      {"profile": "accurate"})
    lines = speed.render({"fast": fast, "accurate": acc})
    assert lines[0].startswith("| Path | batch | fast")
    trace, served = lines[2:]
    assert "Device trace" in trace and "| 4 |" in trace and "200.0" in trace and "99" not in trace and "ttsim" in trace
    assert "failed" in served and "boom" in served and "32.3" in served


def test_unknown_row_key_is_refused():
    with pytest.raises(KeyError):
        speed.row("gpu", [1.0], batch=1, warmup=0, simulator=False)


def test_served_refuses_the_shared_port():
    with pytest.raises(ValueError, match="20000"):
        with speed.served(20000, {}):
            pass


def test_served_refuses_a_port_another_server_already_holds():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        with pytest.raises(RuntimeError, match="in use"):
            with speed.served(s.getsockname()[1], {}):
                pass
