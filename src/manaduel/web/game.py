"""Everything the browser interface needs, with no HTTP in it (so it can be tested directly).

Three ways to play:
  classic   the original five cards, endless random draws
  extended  eight cards (draw, poison, combo), endless draws, shield stays until used
  deck      eight cards, but each player brings a real 20-card deck (and fatigue applies)

A `Session` is one game between you and a bot. `new_game` starts one, `play_action` applies your move and then lets
the bot answer, and every call returns a plain dictionary that the page can draw.
"""

import itertools
import random
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from manaduel.agents.heuristic import GreedyAgent
from manaduel.agents.registry import BOT_FACTORIES
from manaduel.engine.decks import archetype_decks, describe
from manaduel.engine.rules import GameConfig, legal_actions, load_game_config, new_game as engine_new_game, step
from manaduel.engine.state import is_terminal, winner
from manaduel.play import describe_card

ROOT = Path(__file__).resolve().parents[3]

# One entry per way of playing. `model` is a trained agent for that mode, used only if the file exists.
MODES = {
    "classic": dict(
        title="Classic", tagline="Five cards. Endless draws. Pure duel.",
        config="configs/cards.yaml", model="checkpoints/ppo_seed0.zip",
        blurb="The original game: Strike, Fireball, Heal, Shield and Drain. Every draw is a fresh random card, "
              "so you adapt to whatever you get."),
    "extended": dict(
        title="Extended", tagline="Eight cards with poison, combos and card draw.",
        config="configs/cards_extended_final.yaml", model="runs/shield100/round1/agent_seed0.zip",
        blurb="Adds Insight (draw), Venom (poison that ignores shield) and Flurry (a combo). Numbers are doubled "
              "(40 HP) and a Shield stays until damage uses it up."),
    "deck": dict(
        title="Deck Duel", tagline="Build your deck. Watch it run out.",
        config="configs/cards_decks.yaml", model="checkpoints/deck_nomem_seed0.zip",
        blurb="Pick one of four 20-card decks. Cards do not come back, and when your pile is empty every draw "
              "costs you HP (fatigue)."),
}

OPPONENTS = [
    dict(id="random", name="Rookie", blurb="Plays any legal move at random."),
    dict(id="aggressive", name="Berserker", blurb="Always hits with the biggest attack. Never heals."),
    dict(id="defensive", name="Turtle", blurb="Heals when hurt, keeps a shield up, attacks with the rest."),
    dict(id="greedy", name="Tactician", blurb="Scores every card and plays the best value per mana."),
    dict(id="mcts", name="The Mind", blurb="Imagines hundreds of futures each move (tree search). Slower."),
    dict(id="ai", name="Trained AI", blurb="A neural network that learned this game by playing it."),
]

CARD_ICONS = {"strike": "⚔️", "fireball": "🔥", "heal": "💚", "shield": "🛡️", "drain": "🩸",
              "insight": "📖", "venom": "☠️", "flurry": "⚡"}
THEME_ICONS = {"attack": "⚔️", "heal": "💚", "shield": "🛡️", "drain": "🩸", "poison": "☠️", "draw": "📖",
               "combo": "⚡"}

DECK_BLURBS = {
    "aggro": "Cheap, fast damage. Wins early, runs out of steam.",
    "control": "Heals, shields and card draw. Hard to kill, slow to win.",
    "burst": "Few cards, huge hits. High risk, high reward.",
    "balanced": "A little of everything.",
}

_configs: dict[str, GameConfig] = {}
_models: dict[str, object] = {}
_lock = threading.Lock()


def get_config(mode: str) -> GameConfig:
    if mode not in MODES:
        raise ValueError(f"unknown mode '{mode}'")
    with _lock:
        if mode not in _configs:
            _configs[mode] = load_game_config(ROOT / MODES[mode]["config"])
        return _configs[mode]


def _theme(card) -> str:
    if card.poison:
        return "poison"
    if card.draw:
        return "draw"
    if card.combo:
        return "combo"
    if card.heal and card.damage:
        return "drain"
    if card.damage:
        return "attack"
    if card.heal:
        return "heal"
    return "shield"


def card_info(config: GameConfig) -> list[dict]:
    out = []
    for i, c in enumerate(config.cards):
        theme = _theme(c)
        out.append(dict(index=i, name=c.name, title=c.name.capitalize(), cost=c.cost, text=describe_card(c),
                        theme=theme, icon=CARD_ICONS.get(c.name, THEME_ICONS[theme]),
                        stats=dict(damage=c.damage, heal=c.heal, shield=c.shield, poison=c.poison, combo=c.combo,
                                   draw=c.draw, cost=c.cost)))
    return out


def _trained_model(mode: str):
    """The trained agent for this mode, or None if its file is missing or the training libraries are not installed."""
    path = ROOT / MODES[mode]["model"]
    if not path.exists():
        return None
    with _lock:
        if mode in _models:
            return _models[mode]
    try:
        from manaduel.agents.rl_agent import infer_memory, load_ppo_model

        model = load_ppo_model(path)
        infer_memory(model, get_config(mode))           # refuses a model made for a different card set
    except Exception:                                    # no torch, wrong model, ...: simply not offered
        model = None
    with _lock:
        _models[mode] = model
    return model


def opponents_for(mode: str) -> list[dict]:
    """The opponents you can pick in this mode (the tree search cannot handle hidden decks; the trained AI needs
    its model file)."""
    deck_mode = get_config(mode).uses_decks
    out = []
    for o in OPPONENTS:
        if o["id"] == "mcts" and deck_mode:
            continue
        if o["id"] == "ai" and _trained_model(mode) is None:
            continue
        out.append(o)
    return out


def mode_info(mode: str) -> dict:
    config = get_config(mode)
    spec = MODES[mode]
    info = dict(id=mode, title=spec["title"], tagline=spec["tagline"], blurb=spec["blurb"],
                cards=card_info(config), opponents=opponents_for(mode),
                rules=dict(max_hp=config.rules.max_hp, max_mana=config.rules.max_mana,
                           max_turns=config.rules.max_turns, max_hand=config.rules.max_hand,
                           start_hand=config.rules.start_hand, max_shield=config.rules.max_shield,
                           deck_size=config.rules.deck_size, shield_keep=config.rules.shield_keep_percent))
    if config.uses_decks:
        info["decks"] = [dict(id=name, title=name.capitalize(), blurb=DECK_BLURBS.get(name, ""),
                              counts=list(deck), text=describe(config, deck))
                         for name, deck in archetype_decks(config).items()]
    return info


def all_modes() -> list[dict]:
    return [mode_info(m) for m in MODES]


def _make_agent(mode: str, opponent: str, seed: int):
    if opponent == "mcts":
        from manaduel.agents.mcts import MCTSAgent

        return MCTSAgent(seed=seed, iterations=120, rollout="greedy")
    if opponent == "ai":
        model = _trained_model(mode)
        if model is None:
            raise ValueError("no trained AI is available for this mode")
        from manaduel.agents.rl_agent import PPOAgent

        return PPOAgent(model)
    if opponent in BOT_FACTORIES:
        return BOT_FACTORIES[opponent](seed)
    raise ValueError(f"unknown opponent '{opponent}'")


@dataclass
class Session:
    id: str
    mode: str
    config: GameConfig
    agent: object
    human: int
    state: object
    opponent: str
    seed: int
    human_deck: str | None = None
    bot_deck: str | None = None
    started: float = field(default_factory=time.time)
    moves: int = 0


_sessions: dict[str, Session] = {}
_counter = itertools.count(1)
MAX_SESSIONS = 200


def _view(s: Session) -> dict:
    st, cfg = s.state, s.config
    me, opp = st.players[s.human], st.players[1 - s.human]
    over = is_terminal(st, cfg.rules.max_turns)
    result = None
    if over:
        w = winner(st, cfg.rules.max_turns)
        result = "draw" if w is None else ("you" if w == s.human else "bot")
    n = len(cfg.cards)

    def side(p, hidden):
        d = dict(hp=p.hp, shield=p.shield, mana=p.mana, poison=p.poison, deck_left=sum(p.deck) if cfg.uses_decks else None,
                 fatigue=p.fatigue, played=list(p.played) if p.played else [0] * n)
        if hidden:
            d["hand_size"] = sum(p.hand)
        else:
            d["hand"] = list(p.hand) if p.hand else [0] * n
        return d

    return dict(turn=min(st.turn, cfg.rules.max_turns), over=over, result=result,
                your_turn=(not over and st.current == s.human), combo=me.combo,
                me=side(me, False), opp=side(opp, True),
                legal=legal_actions(st, cfg) if (not over and st.current == s.human) else [],
                end_turn=cfg.end_turn, you_move_first=(s.human == 0))


def _run_bot(s: Session) -> list[dict]:
    """Let the bot play until it is your turn again (or the game ends). Returns each of its moves with the view after it."""
    moves = []
    cap = 120
    while not is_terminal(s.state, s.config.rules.max_turns) and s.state.current != s.human and cap:
        legal = legal_actions(s.state, s.config)
        action = s.agent.act(s.state, legal, s.config)
        if action not in legal:                          # a bot bug must never wedge a game
            action = s.config.end_turn
        s.state = step(s.state, action, s.config)
        s.moves += 1
        cap -= 1
        moves.append(dict(action=action, name=s.config.action_name(action), view=_view(s)))
    return moves


def new_game(mode: str, opponent: str, seat: str = "first", deck: str | None = None, seed: int | None = None) -> dict:
    config = get_config(mode)
    if opponent not in {o["id"] for o in opponents_for(mode)}:
        raise ValueError("that opponent is not available in this mode")
    seed = random.randrange(10**6) if seed is None else int(seed)
    rng = random.Random(seed)
    human = {"first": 0, "second": 1}.get(seat, rng.randrange(2))
    decks = human_deck = bot_deck = None
    if config.uses_decks:
        pool = archetype_decks(config)
        human_deck = deck if deck in pool else "balanced"
        bot_deck = rng.choice(list(pool))
        mine, theirs = pool[human_deck], pool[bot_deck]
        decks = (mine, theirs) if human == 0 else (theirs, mine)
    state = engine_new_game(config, seed, decks)
    sid = f"g{next(_counter)}-{seed}"
    s = Session(sid, mode, config, _make_agent(mode, opponent, seed + 1), human, state, opponent, seed,
                human_deck, bot_deck)
    with _lock:
        _sessions[sid] = s
        while len(_sessions) > MAX_SESSIONS:
            _sessions.pop(next(iter(_sessions)))
    start = _view(s)                                     # the position before anyone has moved
    opening = _run_bot(s)                                # the bot's first turn, if it moves first
    return dict(id=sid, mode=mode, opponent=opponent, you_move_first=(human == 0), seed=seed,
                your_deck=human_deck, their_deck=bot_deck, start=start, bot_moves=opening, view=_view(s))


def _get(sid: str) -> Session:
    with _lock:
        s = _sessions.get(sid)
    if s is None:
        raise KeyError("that game no longer exists; start a new one")
    return s


def play_action(sid: str, action: int) -> dict:
    s = _get(sid)
    if is_terminal(s.state, s.config.rules.max_turns):
        raise ValueError("the game is over")
    if s.state.current != s.human:
        raise ValueError("it is not your turn")
    legal = legal_actions(s.state, s.config)
    if not isinstance(action, int) or action not in legal:
        raise ValueError("that move is not legal right now")
    s.state = step(s.state, action, s.config)
    s.moves += 1
    after_you = _view(s)
    replies = _run_bot(s)
    return dict(name=s.config.action_name(action), you=after_you, bot_moves=replies, view=_view(s))


def hint(sid: str) -> dict:
    """What the greedy bot would play for you right now."""
    s = _get(sid)
    if s.state.current != s.human or is_terminal(s.state, s.config.rules.max_turns):
        raise ValueError("no hint right now")
    action = GreedyAgent().act(s.state, legal_actions(s.state, s.config), s.config)
    return dict(action=action, name=s.config.action_name(action))


# ---- the Balance Lab ---------------------------------------------------------------------------

LAB_BOTS = ("greedy", "cautious", "bold")
LAB_STATS = ("damage", "heal", "shield", "poison", "combo", "draw", "cost")
_lab_cache: dict[tuple, dict] = {}


def lab_effects(mode: str, bot: str = "greedy", n_games: int = 3000, override: dict | None = None) -> dict:
    """Measure every card's power (the tool from the project's core) for a mode, optionally after changing one number.

    override = {"card": "fireball", "field": "damage", "value": 9}.  The un-changed measurement is cached."""
    from manaduel.agents.registry import ALL_BOT_FACTORIES
    from manaduel.analysis.card_effects import collect, estimate_effects
    from manaduel.analysis.sweep import apply_overrides
    import numpy as np

    if bot not in LAB_BOTS:
        raise ValueError("unknown bot")
    n_games = max(500, min(int(n_games), 8000))
    config = get_config(mode)
    key = (mode, bot, n_games, tuple(sorted(override.items())) if override else None)
    if key in _lab_cache:
        return _lab_cache[key]
    if override:
        card, fld, value = override.get("card"), override.get("field"), override.get("value")
        if fld not in LAB_STATS or card not in {c.name for c in config.cards} or not isinstance(value, int):
            raise ValueError("bad override")
        config = apply_overrides(config, {f"cards.{card}.{fld}": value})
    t0 = time.time()
    games = collect(config, ALL_BOT_FACTORIES[bot], n_games, seed=2024)
    report = estimate_effects(games)
    out = dict(mode=mode, bot=bot, n=n_games, seconds=round(time.time() - t0, 1), override=override,
               first_player=report.seat0_baseline, draw_rate=float(np.mean(games.score0 == 0.5)),
               cards=[dict(name=e.name, effect=e.effect, lo=e.ci_low, hi=e.ci_high, flagged=e.flagged,
                           reference=(e.se == 0)) for e in report.effects])
    _lab_cache[key] = out
    return out
