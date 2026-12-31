from workers.adapters.chess_results import ChessResultsAdapter


def test_completed_team_round_has_games():
    adapter = ChessResultsAdapter("1474895")

    try:
        events = adapter.fetch_events(1)

        assert len(events) == 24

        assert events[0].white == "Alexander, Easther"
        assert events[0].black == "Ainul Fikri, Aqilah Husna"

        assert events[0].white_rating == 1562
        assert events[0].black_rating == 1881

        assert events[0].result == "black"

    finally:
        adapter.close()


def test_unpublished_round_returns_empty(monkeypatch):
    from unittest.mock import Mock

    adapter = ChessResultsAdapter("1469895")
    # A real unpublished round eventually gains pairings. Freeze the pre-publication state.
    response = Mock(text="""<h2>Board Pairings</h2><table>
        <tr><th>Bo.</th><th>White</th><th>Result</th><th>Black</th></tr>
        <tr><td colspan="4">Pairings not yet published</td></tr></table>""")
    monkeypatch.setattr(adapter.session, "get", Mock(return_value=response))

    try:
        events = adapter.fetch_events(1)

        assert events == []

    finally:
        adapter.close()