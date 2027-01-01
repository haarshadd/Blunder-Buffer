import json
from pathlib import Path
from unittest.mock import Mock

from cloud import publish
from live.schedule import normalize


def test_calendar_uses_both_lists_and_filters_past():
    event={"tour":{"id":"abcde123","name":"Summer","dates":[500]},
           "round":{"name":"Round 1","startsAt":500}}
    later={"tour":{"id":"abcde456","name":"Open","dates":[50]},
           "round":{"name":"Round 3","startsAt":300}}
    data={"active":[later,event],"upcoming":[event]}
    assert [e["kind"] for e in normalize(data,100)]==["Next round","Tournament"]
    assert normalize(data,501)==[]


def test_public_worker_reuses_completed_games(monkeypatch):
    previous=json.loads(Path("cloud/public.json").read_text(encoding="utf8"))["event"]
    worker=Mock()
    worker.session.headers={}
    worker.tour={"name":"Example","info":{"format":"9-round Swiss"}}
    worker.schedule.return_value=[{"finished":True}]*5+[{"startsAt":9999999999999}]*4
    monkeypatch.setattr(publish,"LichessBroadcastAdapter",lambda _:worker)
    event=publish.fetch_event(previous)
    assert len(event["games"])==235
    assert event["info"]["byes"]==previous["info"]["byes"]
    worker.fetch_events.assert_not_called()


def test_public_forecasts_contain_only_named_pair_probabilities():
    pack=json.loads(Path("cloud/Jl3qfdOm.json").read_text(encoding="utf8"))
    assert set(pack)=={"tournament","asOf","whiteAndDraw"}
    rows=pack["whiteAndDraw"]
    for white,matchups in rows.items():
        assert set(matchups)==set(rows)-{white}
        assert all(0<=w<=1 and 0<=d<=1-w+1e-9 for w,d in matchups.values())
