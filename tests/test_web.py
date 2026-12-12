import json
import threading
import urllib.error
import urllib.request

import pytest

from manaduel.web import game
from manaduel.web.server import STATIC, make_server


def play_to_the_end(first_view_game, limit=300):
    """Play a whole game by always taking the greedy bot's hint; returns the final view."""
    sid = first_view_game["id"]
    view = first_view_game["view"]
    for _ in range(limit):
        if view["over"]:
            return view
        assert view["your_turn"]
        action = game.hint(sid)["action"]
        view = game.play_action(sid, action)["view"]
    raise AssertionError("the game did not finish")


def test_there_are_three_modes_with_cards_and_opponents():
    modes = game.all_modes()
    assert [m["id"] for m in modes] == ["classic", "extended", "deck"]
    assert [len(m["cards"]) for m in modes] == [5, 8, 8]
    assert all("random" in [o["id"] for o in m["opponents"]] for m in modes)
    by_id = {m["id"]: m for m in modes}
    assert "decks" in by_id["deck"] and "decks" not in by_id["classic"]
    assert "mcts" in [o["id"] for o in by_id["classic"]["opponents"]]
    assert "mcts" not in [o["id"] for o in by_id["deck"]["opponents"]]       # the search cannot handle hidden decks
    card = by_id["classic"]["cards"][1]
    assert card["name"] == "fireball" and card["cost"] == 3 and card["stats"]["damage"] == 7 and card["text"] == "deal 7"


@pytest.mark.parametrize("mode", ["classic", "extended", "deck"])
def test_a_whole_game_can_be_played_in_every_mode(mode):
    g = game.new_game(mode, "random", "first", seed=5)
    final = play_to_the_end(g)
    assert final["over"] and final["result"] in ("you", "bot", "draw")
    assert final["turn"] <= game.get_config(mode).rules.max_turns


def test_the_opponents_cards_are_never_sent_to_the_page():
    g = game.new_game("classic", "greedy", "first", seed=1)
    view = g["view"]
    assert "hand" not in view["opp"] and view["opp"]["hand_size"] >= 0         # only how many, not which
    assert "hand" in view["me"]
    text = json.dumps(g)
    assert '"hand_size"' in text
    out = game.play_action(g["id"], view["end_turn"])
    assert all("hand" not in m["view"]["opp"] for m in out["bot_moves"])


def test_moving_second_makes_the_bot_open_the_game():
    g = game.new_game("classic", "greedy", "second", seed=3)
    assert g["you_move_first"] is False and len(g["bot_moves"]) >= 1
    assert g["view"]["your_turn"] and g["start"]["your_turn"] is False


def test_illegal_moves_and_wrong_turns_are_refused():
    g = game.new_game("classic", "greedy", "first", seed=2)
    sid, view = g["id"], g["view"]
    unaffordable = next(i for i in range(5) if i not in view["legal"])
    with pytest.raises(ValueError):
        game.play_action(sid, unaffordable)
    with pytest.raises(ValueError):
        game.play_action(sid, "strike")
    with pytest.raises(KeyError):
        game.play_action("nope", 0)
    with pytest.raises(ValueError):
        game.new_game("classic", "nobody")
    with pytest.raises(ValueError):
        game.get_config("moon")


def test_deck_mode_has_four_decks_and_the_piles_shrink():
    info = game.mode_info("deck")
    assert {d["id"] for d in info["decks"]} == {"aggro", "control", "burst", "balanced"}
    assert all(sum(d["counts"]) == 20 for d in info["decks"])
    g = game.new_game("deck", "greedy", "first", deck="control", seed=4)
    assert g["your_deck"] == "control" and g["their_deck"] in {"aggro", "control", "burst", "balanced"}
    start = g["start"]["me"]["deck_left"]
    after = game.play_action(g["id"], g["view"]["end_turn"])["view"]["me"]["deck_left"]
    assert after < start <= 20


def test_a_hint_is_a_legal_move():
    g = game.new_game("extended", "greedy", "first", seed=8)
    h = game.hint(g["id"])
    assert h["action"] in g["view"]["legal"]


def test_the_lab_measures_every_card_and_a_buff_raises_the_card():
    base = game.lab_effects("classic", "greedy", 500)
    assert len(base["cards"]) == 5 and sum(c["reference"] for c in base["cards"]) == 1
    buffed = game.lab_effects("classic", "greedy", 500, {"card": "fireball", "field": "damage", "value": 12})
    f0 = next(c for c in base["cards"] if c["name"] == "fireball")["effect"]
    f1 = next(c for c in buffed["cards"] if c["name"] == "fireball")["effect"]
    assert f1 > f0
    with pytest.raises(ValueError):
        game.lab_effects("classic", "greedy", 500, {"card": "fireball", "field": "name", "value": 3})
    with pytest.raises(ValueError):
        game.lab_effects("classic", "nobody", 500)


# ---- the real HTTP server -------------------------------------------------------------------------

@pytest.fixture(scope="module")
def server():
    srv = make_server(0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def call(url, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_the_page_and_the_api_work_over_http(server):
    status, page = call(server + "/")
    assert status == 200 and b"ManaDuel" in page and page == (STATIC / "index.html").read_bytes()
    status, body = call(server + "/api/modes")
    assert status == 200 and len(json.loads(body)["modes"]) == 3
    status, body = call(server + "/api/new", {"mode": "classic", "opponent": "random", "seat": "first", "seed": 9})
    g = json.loads(body)
    assert status == 200 and g["view"]["your_turn"]
    status, body = call(server + "/api/act", {"id": g["id"], "action": g["view"]["end_turn"]})
    assert status == 200 and json.loads(body)["name"] == "end_turn"


def test_bad_requests_get_clear_errors_not_crashes(server):
    assert call(server + "/nothing")[0] == 404
    assert call(server + "/api/nothing", {})[0] == 404
    status, body = call(server + "/api/act", {"id": "g0", "action": 1})
    assert status == 400 and "no longer exists" in json.loads(body)["error"]
    status, body = call(server + "/api/new", {"mode": "classic", "opponent": "nobody"})
    assert status == 400
    req = urllib.request.Request(server + "/api/new", data=b"{not json", headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(req, timeout=10)
    assert err.value.code == 400
    status, _ = call(server + "/api/new", {"pad": "x" * 30_000})
    assert status == 413
