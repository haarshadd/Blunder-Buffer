import numpy as np
import pytest

from live import swiss
from live.monitor import due_rounds
from workers.adapters.chessmanager import name_key, parse_round, parse_results


def test_odd_draw_no_rematches_and_no_second_bye():
    rng=np.random.default_rng(19)
    n,runs=31,200
    points=rng.integers(0,6,(runs,n)).astype(float)
    met=np.zeros((runs,n,n),bool)
    zeros=np.zeros_like(points)
    had=np.zeros_like(points,dtype=bool)
    row=np.arange(runs)
    for _ in range(6):
        w,b,bye=swiss.pair(points,list(range(n)),np.arange(n),met,zeros,zeros,zeros,had)
        assert (np.sort(np.c_[w,b,bye],axis=1)==np.arange(n)).all()
        assert not had[row,bye].any()
        assert not met[row[:,None],w,b].any()
        met[row[:,None],w,b]=met[row[:,None],b,w]=True
        had[row,bye]=True
        points[row,bye]+=1


def test_split_halves_and_color_preference():
    z=np.zeros((1,6))
    colors=z.copy()
    colors[0,0]=2
    w,b,bye=swiss.pair(z,range(6),np.arange(6),np.zeros((1,6,6),bool),
                       colors,z,z,z.astype(bool))
    assert bye is None
    assert w.tolist()==[[3,1,2]] and b.tolist()==[[0,4,5]]


def test_buchholz_cut_one_breaks_tied_scores():
    points=np.array([[2.,2.,1.,0.,3.,1.5]])
    opp=np.array([[[4,5,3,2,0,1]],[[3,2,1,0,5,4]]])
    results=np.ones_like(opp)*.5
    zeros=np.zeros_like(points)
    ranks=swiss.rank(points,opp,results,zeros,zeros,swiss.RULES,
                     np.random.default_rng(0),np.zeros((2,6),bool))
    assert ranks[0,0]==2 and ranks[0,1]==3


def test_official_sheet():
    assert name_key("Łukasz, Zięba")==name_key("Lukasz, Zieba")
    html="""<table><tr><th>White Pieces</th><th>Rating</th><th>Round 5</th>
        <th>Black Pieces</th><th>Rating</th></tr>
        <tr><td>One (2222)</td><td>2222</td><td>½</td><td>No Opponent</td><td></td></tr>
        <tr><td>Two</td><td>2111</td><td>0 : 1</td><td>Three</td><td>2170</td></tr></table>"""
    boards=parse_round(html,5)
    assert boards[0]["bye"]==.5 and boards[1]["result"]=="black"
    with pytest.raises(ValueError):
        parse_round(html,4)
    assert parse_results("""<table><tr><th>Surname, Name</th><th>Pts</th><th>BH</th></tr>
    <tr><td>One</td><td>2.5</td><td>7</td></tr></table>""")==({"One":2.5},["BH"])


def test_schedule_transition():
    rounds=[{"finished":True},{"finished":True},{"ongoing":True},{"startsAt":900000}]
    assert due_rounds(rounds,{1,2},{2},100)==[2,3]
    assert due_rounds(rounds,{1,2,3},{3},100)==[3]
    assert due_rounds(rounds,set(),set(),100)==[1,2,3]


def test_official_bye_and_missing_board(tmp_path):
    import json
    import sqlite3
    from live.official import reconcile
    from live.tournament import simulate
    db=tmp_path/"example.db"
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE tournament_official(tournament,section,number,source,payload)")
        records=[{"white":"Zięba","black":None,"bye":.5},
                 {"white":"C","black":"D","result":"black","forfeit":False,
                  "white_rating":2000,"black_rating":2020}]
        con.execute("INSERT INTO tournament_official VALUES('t','open',1,'example',?)",
                    (json.dumps(records),))
    games=[dict(game_id="g",white="A",black="B",result="draw",round_no=1,
                opening=None,probs=None,stage=None)]
    info=reconcile(db,"t","open",games)
    assert len(games)==2 and info["extra"]==1
    result=simulate(games,("A","B","C","D","Zięba"),np.full((5,5,3),1/3),
                    100,1,{},info=info)
    assert result["active"]==5
    assert {p["name"]:p["points"] for p in result["players"]}=={
        "A":.5,"B":.5,"C":0,"D":1,"Zięba":.5}
