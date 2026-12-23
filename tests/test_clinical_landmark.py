import numpy as np
import pandas as pd
from datetime import date, timedelta

from scripts.audit_longitudinal_timeline import daily_intervals, resolve_followup
from scripts.run_clinical_landmark import censor_weights, history_features, cumulative_incidence


def test_first_dementia_day_with_conflicting_records_censors_at_last_clear_visit():
    baseline = date(2020, 1, 1)
    last_clear = date(2020, 6, 1)
    history = {
        baseline: {"no_dementia"},
        last_clear: {"no_dementia"},
        date(2020, 9, 1): {"no_dementia", "alzheimer"},
        date(2021, 1, 1): {"alzheimer"},
    }
    result, _ = resolve_followup(baseline, history)
    assert result.end == last_clear
    assert result.outcome == "uncertain_diagnosis"


def test_daily_intervals_keep_both_modalities_and_stop_at_conversion():
    origin = date(2020, 1, 1)
    shared_day = origin + timedelta(days=7)
    end = origin + timedelta(days=30)
    rows = daily_intervals(
        origin, end, 1, {shared_day: {"MMSCORE": 25}, end: {"MMSCORE": 20}},
        {shared_day: {"mri_image_id": "I123"}},
    )
    assert [(r["t_start_day"], r["t_stop_day"], r["event_interval"]) for r in rows] == [
        (0, 7, 0), (7, 30, 1),
    ]
    assert rows[1]["MMSCORE"] == 25
    assert rows[1]["mri_image_id"] == "I123"


def test_history_uses_two_observed_dates_up_to_landmark():
    rows = pd.DataFrame({"t_start_day": [0, 182, 366], "MMSCORE": [29, 23, 11]})
    features = history_features(rows, "MMSCORE", 365.25, 28, -22)
    assert features["latest_MMSCORE"] == 23
    assert features["annual_change_MMSCORE"] == -6 * 365.25 / 182


def test_ipcw_keeps_competing_event_as_control_and_drops_early_censoring():
    status = np.array([0, 1, 2, 0])
    time = np.array([2.0, 3.0, 4.0, 8.0])
    weights = censor_weights(time, status, time, status, 6.0)
    assert np.allclose(weights, [0, 4/3, 4/3, 4/3])


def test_simultaneous_cause_hazard_increments_share_the_probability_mass():
    risk = cumulative_incidence(np.array([[0.2, 0.4]]), np.array([[0.1, 0.2]]))
    assert np.allclose(risk, [2 / 3 * (1 - np.exp(-0.9))])
