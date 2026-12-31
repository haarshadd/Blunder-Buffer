from unittest.mock import Mock
from workers.adapters.lichess_broadcast import LichessBroadcastAdapter
from workers.realtime_chess import build_adapter
from live.config import TournamentConfig


def test_broadcast_round():
    session = Mock()
    info, pgn = Mock(), Mock()
    session.get.side_effect = [info, pgn]
    info.json.return_value = {"rounds":[{"id":"abcdefgh","startsAt":1700000000000}]}
    pgn.content = b"""[White "One"]
[GameURL "https://lichess.org/broadcast/x/y/abcdefgh/ABC12345"]
[Black "Two"]
[WhiteElo "2300"]
[BlackElo "?"]
[Result "*"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 *

[White "Three"]
[Black "Four"]
[Board "7"]
[ECO "C65"]
[Result "1/2-1/2"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 Nf6 1/2-1/2
"""
    adapter = LichessBroadcastAdapter("tour1234",session=session)
    a,b = adapter.fetch_events(1)
    assert a.event_id.endswith(":ABC12345")
    assert a.eco == "C60" and a.moves[-1]=="f1b5" and a.status=="live"
    assert a.white_rating==2300 and a.black_rating is None
    assert a.scheduled_time.timestamp()==1700000000
    assert b.result=="draw" and b.eco=="C65" and b.board==7
    assert session.get.call_args.args[0].endswith("/round/abcdefgh.pgn")
    assert adapter.fetch_events(2)==[]
    adapter.close()
    session.close.assert_called_once()
    assert isinstance(build_adapter(TournamentConfig("test",source="lichess_broadcast")),
                      LichessBroadcastAdapter)
