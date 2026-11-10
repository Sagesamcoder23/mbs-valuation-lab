"""Headless smoke tests: the app renders every tab without raising."""
import pathlib

from streamlit.testing.v1 import AppTest

APP = str(pathlib.Path(__file__).resolve().parent.parent / "app.py")


def _check(at):
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) >= 6
    assert len(at.metric) >= 4       # headline tiles rendered


def test_live_mode_falls_back_to_snapshot_when_download_fails():
    # Default mode is live. Without network access to FRED the app must fall back, not crash.
    at = AppTest.from_file(APP, default_timeout=120).run()
    _check(at)


def test_snapshot_mode():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.sidebar.radio[0].set_value("Bundled snapshot").run()
    _check(at)
    assert any("Bundled snapshot" in i.value for i in at.info)


def _snap():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.sidebar.radio[0].set_value("Bundled snapshot").run()
    return at


def _metric(at, label):
    return next(m for m in at.metric if m.label == label)


def test_scenario_sliders_move_the_numbers():
    at = _snap()
    base = _metric(at, "New spread (bps)").value
    at.slider(key="k_lvl").set_value(-1.5).run()
    assert not at.exception, [e.value for e in at.exception]
    assert _metric(at, "New spread (bps)").value != base        # spread model reacts to a rate rally
    at.slider(key="d_manual").set_value(25.0).run()
    assert not at.exception


def test_preset_and_convexity_override():
    at = _snap()
    at.selectbox(key="preset").set_value("Vol spike, rates flat").run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.slider(key="d_move").value == 30.0
    at.checkbox[1].set_value(True).run()          # override convexity
    assert not at.exception


def test_position_tab_and_library_render():
    at = _snap()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "P&L to date" in labels and "Spread z at entry" in labels
