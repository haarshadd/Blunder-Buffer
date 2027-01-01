from unittest.mock import Mock

import pytest
import requests

from live import pairings as p


def game(key="g1", white="A", black="B", w=2050, b=2100, status="*"):
    return dict(id=key, players=[dict(name=white, rating=w), dict(name=black, rating=b)], status=status)


def event():
    entry = dict(tour=dict(id="12345678", name="Local", info={"format": "4-player round-robin"}),
                 round=dict(id="abcdefgh", name="Round 1", startsAt=9999999999999))
    events = p.candidates(dict(active=[entry], upcoming=[entry]))
    assert len(events) == 1
    return events[0]


def test_published_draw_and_result(monkeypatch):
    e = event()
    fetch = Mock(side_effect=[[], [game(), game("g2","C","D")],
                              [game(status="1-0"), game("g2","C","D",status="½-½")],
                              [game("g3","A","C"),game("g4","B","D")]])
    monkeypatch.setattr(p, "fetch", fetch)
    empty = p.snapshot(None, e, {})
    assert not empty["ready"]
    live = p.snapshot(None, e, empty)
    assert live["ready"]
    assert live["projection"]["rounds"] == 3
    players = live["projection"]["players"]
    assert sum(g["mean"] for g in players) == pytest.approx(6)
    assert sum(g["win"] for g in players) == pytest.approx(1)
    next_event = dict(e, rid="ijklmnop", name="Round 2")
    after = p.snapshot(None, next_event, live)
    first, second = after["rounds"]
    assert [b["result"] for b in first["boards"]] == ["white", "draw"]
    assert first["boards"][0]["p"] == live["rounds"][0]["boards"][0]["p"]
    assert second["number"] == 2 and after["projection"]


def test_no_fake_rating_or_post_result_forecast():
    for value in (None, 0, "0", "?", "-123", False):
        assert p.boards([game(w=value)], [])[0]["p"] is None
    assert p.boards([game(status="0-1")], [])[0]["p"] is None
    earlier = p.boards([game()], [])
    assert p.boards([game(white="E", status="1-0")], earlier)[0]["p"] is None
    assert not p.boards([game(black="?")], [])
    assert p.elo(2500,2000)[2] > p.elo(2000,2500)[2]
    for w in (100, 2000, 4000):
        estimates = p.elo(w,2000)
        assert min(estimates) >= 0 and sum(estimates) == pytest.approx(1)


def test_swiss_and_incomplete_fields():
    rows = p.boards([game(),game("g2","C","D"),game("g3","E","F"),game("g4","G","H")], [])
    r = dict(number=1, boards=rows)
    projection = p.project("3-round Swiss", [r])
    assert projection["players"] and projection["rounds"] == 3
    assert not p.project("3-round Swiss", [dict(r, number=2)])
    assert not p.project("3-round Swiss", [dict(r, partial=True)])
    assert not p.project("3-round team Swiss", [r])
    assert not p.project("10-player round-robin", [r])
    rows[0]["b"] = None
    assert not p.project("3-round Swiss", [r])


def test_rate_limit_stops_requests_and_preserves_cached_forecasts(monkeypatch):
    first = event()
    second = dict(first, id="87654321")
    response = requests.Response()
    response.status_code = 429
    fetch = Mock(side_effect=requests.HTTPError(response=response))
    monkeypatch.setattr(p, "fetch", fetch)
    cached = dict(first, ready=True, rounds=[dict(rid=first["rid"], boards=p.boards([game()], []))])
    data = p.collect(dict(broadcasts=[first,second]), {first["id"]:cached})
    assert fetch.call_count == 1
    assert data[first["id"]]["stale"] and data[first["id"]]["ready"]
    assert data[second["id"]]["stale"] and not data[second["id"]]["ready"]


def test_pacing_and_retry_after(monkeypatch):
    pause = Mock()
    busy = Mock(status_code=429, headers={"Retry-After": "90"})
    success = Mock(status_code=200)
    get = Mock(side_effect=[busy, success])
    monkeypatch.setattr(requests.Session, "get", get)
    monkeypatch.setattr(p.time, "sleep", pause)
    with p.BroadcastSession() as session:
        assert session.get("https://lichess.org/") is success
    assert [c.args[0] for c in pause.call_args_list] == [8, 90]


def test_scheduled_budget_rotates_even_if_some_feeds_fail(monkeypatch):
    events = [dict(event(), id=str(i), start=1 if i < 4 else 9000000000) for i in range(10)]
    previous = {}
    seen = set()
    def get(session, key, rid):
        seen.add(key)
        if key == "1":
            raise requests.Timeout()
        return [game()] if key == "0" else []
    monkeypatch.setattr(p, "fetch", get)
    monkeypatch.setattr(p.time, "time", lambda: 1)
    for _ in range(10):
        previous = p.collect(dict(broadcasts=events), previous, limit=3)
        assert previous["0"]["ready"]
    assert seen == {e["id"] for e in events}
    changed = dict(events[0], rid="newround")
    delayed = p.collect(dict(broadcasts=[changed], stale=True), previous)
    assert delayed["0"]["deferred"] and not delayed["0"]["ready"]
