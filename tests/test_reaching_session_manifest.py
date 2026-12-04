from __future__ import annotations

from datetime import date

from src.body.evaluation.reaching_session_manifest import parse_session_identity
from src.body.trainers.run_reaching_zero_shot import select_smoke_sessions


def test_session_date_is_parsed_from_validated_filename() -> None:
    monkey, session_date = parse_session_identity("indy_20160411_02")
    assert monkey == "indy"
    assert session_date == date(2016, 4, 11)


def test_smoke_selection_spans_elapsed_day_quantiles_without_performance() -> None:
    rows = [
        {
            "session_id": f"indy_201601{index + 1:02d}_01",
            "usable": True,
            "absolute_elapsed_days": index,
        }
        for index in range(10)
    ]
    selected = select_smoke_sessions(
        rows, source_session="indy_20160101_01", count=4
    )
    assert len(selected) == 4
    selected_days = [
        next(row["absolute_elapsed_days"] for row in rows if row["session_id"] == session)
        for session in selected
    ]
    assert min(selected_days) <= 2
    assert max(selected_days) == 9
