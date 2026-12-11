"""Your agent.

A rule-based player built from small helper functions: ``act`` tries each rule in priority order
and falls back to the lowest-ranked legal card. Run ``python -m sandbox watch`` to watch it,
``python -m sandbox eval`` to score it and ``python -m sandbox test`` to check it.

Hearts in one paragraph: four players, follow suit if you can, you cannot lead a heart until one
has been played ("hearts broken"), the 2 of clubs leads the first trick, and no penalty cards
land on that first trick. Every heart you take is worth 1 point and the queen of spades is 13;
a LOWER total is better. The exception is "shooting the moon", taking *every* heart and the queen
flips your score to 0 and gives everyone else 26. ``environment.md``, shipped alongside this file,
walks through building this exact agent and then goes deeper into the rules, the card encoding,
and every observation field.

A card is a small object such as ``{"suit": 2, "rank": 12}``. Its rank is the value printed on
the card (``11=J, 12=Q, 13=K, 14=A``). Your ``act`` method returns a whole-number action, which
you get by calling ``cards.play(card)`` on whichever card object you chose.

The only thing you may import from the sandbox is the ``sandbox.cards`` helper module, and only at
the top of this file. It is plain Python that reads the observation for you, so ``act`` works with
card objects and lists instead of internal arrays. The server runs this exact class through the
same interface. The optional hooks (``learn`` and ``chat``) are detected by presence, so leave them
commented unless you use them. Episode state belongs in ``reset``; the constructor takes no
arguments.
"""

import json
import random
import time
from pathlib import Path

from sandbox.cards import (
    HEARTS,
    QUEEN_OF_SPADES,
    SPADES,
    Card,
    HeartsObservation,
    card_points,
    card_to_obj,
    current_trick,
    hand_cards,
    led_suit,
    legal_cards,
    my_player,
    play,
    rank_of,
    scores,
    suit_of,
    trick_winner_so_far,
)

def trick_points(observation: HeartsObservation) -> int:
    """Penalty points already on the table in the current trick."""
    return sum(card_points(card) for _, card in current_trick(observation))


def is_last_to_play(observation: HeartsObservation) -> bool:
    """True when the other three players have already played to this trick."""
    return len(current_trick(observation)) == 3


# How far up its own cards in a suit the agent reaches for an upper-middle card:
# 0.0 is its lowest card in the suit, 1.0 its highest.
UPPER_MIDDLE_POSITION = 0.75
# A "low suit" is one where the agent's highest card is below this rank (a 9 or lower). Those
# cards can't be counted on to win a trick later, so there's no point keeping the top one: the
# agent sheds from the top of a low suit instead, before it gets stuck winning with it late on.
LOW_SUIT_TOP_RANK = 10


def upper_medium_choice(legal: list[Card], is_safe=None) -> Card | None:
    """The best upper-middle card to shed, judged against the agent's own cards in each suit.

    In every suit the agent keeps its lowest card (to duck later) and its highest card (to take
    control later), so a suit needs at least three legal cards to have an upper-middle card. That
    card sits about three-quarters of the way up the suit: with clubs 3, 7, 9, K it is the 9, and
    with clubs 2, 3, 5, 7, 9, J, Q, A it is the J. In a low suit (highest card below
    LOW_SUIT_TOP_RANK) it sheds the highest card instead, which needs only two cards: with clubs
    3, 7, 9 it is the 9. If the chosen card carries penalty points (the queen of spades) or
    ``is_safe`` rejects it, the next lower card that is not the lowest is used instead. Hearts are
    never chosen. Across suits, the highest-ranked candidate wins. Returns None when no suit has one.
    """
    candidates = []
    for suit in sorted({suit_of(card) for card in legal}):
        in_suit = sorted((card for card in legal if suit_of(card) == suit), key=rank_of)
        low_suit = rank_of(in_suit[-1]) < LOW_SUIT_TOP_RANK
        if len(in_suit) < (2 if low_suit else 3):
            continue
        position = 1.0 if low_suit else UPPER_MIDDLE_POSITION
        target = int(position * (len(in_suit) - 1))
        # Never the lowest (index 0); step down past penalty and unsafe cards if needed.
        safe = [
            card
            for card in in_suit[1 : target + 1]
            if card_points(card) == 0 and (is_safe is None or is_safe(card))
        ]
        if safe:
            candidates.append(safe[-1])
    return max(candidates, key=rank_of) if candidates else None


def hearts_response(observation: HeartsObservation, legal: list[Card]) -> Card | None:
    """Pick a heart to follow a hearts trick, or None when this rule does not apply.

    Plays the highest heart that still sits under the current winner, so a high heart leaves the
    hand without winning. If every heart is higher than the winner, dump the highest one when
    playing last (the trick is ours anyway), otherwise play the lowest and hope to be overtaken.
    """
    if led_suit(observation) != HEARTS or not current_trick(observation):
        return None
    hearts = [card for card in legal if suit_of(card) == HEARTS]
    if not hearts:
        return None  # void in hearts: discarding is handled elsewhere
    _, winning_card = trick_winner_so_far(observation)
    below = [card for card in hearts if rank_of(card) < rank_of(winning_card)]
    if below:
        return max(below, key=rank_of)
    if is_last_to_play(observation):
        return max(hearts, key=rank_of)
    return min(hearts, key=rank_of)


NUM_PLAYERS = 4
HAND_SIZE = 13
QUEEN_ID = play(QUEEN_OF_SPADES)
# Column of CardMemory.estimate_holders rows for "already played, but the agent never saw it".
PLAYED = 4
# Who played an inferred card, when the agent can't tell which of the hidden players it was.
UNKNOWN_PLAYER = -1


class CardMemory:
    """Everything the agent has seen or worked out about the 52 cards during one game.

    The observation only shows the cards played to the current trick *before* the agent's turn.
    The cards played after it are never shown. Exactly one trick finishes between two of the
    agent's turns, so on its next turn the agent works out what it can about them:

    - the card it really played is the one missing from its hand (this also covers timeouts);
    - the change in the total score is that trick's points, which reveals how many hidden hearts
      were played and whether the queen of spades was one of them;
    - the new trick leader is the winner, who must have followed suit;
    - together these sometimes prove that a player is out of a suit.

    Cards are tracked by their integer id (``play(card)``), so they can go in sets and dicts.
    """

    def __init__(self, me: int) -> None:
        self.me = me
        # card id -> who played it: every card seen on the table, the agent's own plays, and the
        # queen of spades once the scores show it was played (UNKNOWN_PLAYER if unsure who).
        self.played_by: dict[int, int] = {}
        # Suits each player is known to have run out of, indexed by player.
        self.voids: list[set[int]] = [set() for _ in range(NUM_PLAYERS)]
        # Played cards the agent never saw and can't name, and how many of those were hearts.
        self.hidden_cards = 0
        self.hidden_hearts = 0
        # Every play by another player that the agent saw, for judging how they play:
        # (trick number, player, card id, the (player, card id) pairs on the table before it,
        # whether hearts were broken at the time).
        self.play_log: list[tuple[int, int, int, tuple, bool]] = []
        # Snapshot of the agent's last turn, closed out on its next turn.
        self._last_turn: dict | None = None

    # ----- updating -------------------------------------------------------------------------

    def observe(self, observation: HeartsObservation) -> None:
        """Bring memory up to date. Call once at the start of each of the agent's turns."""
        if self._last_turn is not None:
            self._close_last_trick(observation)
        trick = current_trick(observation)
        if trick:
            tricks_done = HAND_SIZE - len(hand_cards(observation))
            broken = self.hidden_hearts > 0 or any(c >= HEARTS * 13 for c in self.played_by)
            led = suit_of(trick[0][1])
            before = []
            for player, card in trick:
                cid = play(card)
                self.played_by[cid] = player
                if suit_of(card) != led:
                    self.voids[player].add(led)
                self.play_log.append((tricks_done, player, cid, tuple(before), broken))
                before.append((player, cid))
                broken = broken or suit_of(card) == HEARTS
        self._last_turn = {
            "hand": {play(card) for card in hand_cards(observation)},
            "before_me": trick,
            "score_total": sum(scores(observation)),
        }

    def _close_last_trick(self, observation: HeartsObservation) -> None:
        """Work out what happened after the agent played in the trick that has since finished."""
        last = self._last_turn
        now_hand = {play(card) for card in hand_cards(observation)}
        (my_card,) = last["hand"] - now_hand
        self.played_by[my_card] = self.me

        before_me = last["before_me"]
        seen = [card for _, card in before_me] + [card_to_obj(my_card)]
        led = suit_of(seen[0])
        after_me = [(self.me + step) % NUM_PLAYERS for step in range(1, NUM_PLAYERS - len(before_me))]
        winner = int(observation["observation"]["trick_leader"])

        hidden_points = (sum(scores(observation)) - last["score_total"]) - sum(map(card_points, seen))
        queen = hidden_points >= 13  # at most 3 hidden hearts, so 13+ means the queen was there
        hearts = hidden_points - 13 * queen

        hidden = len(after_me)
        if queen:
            self.played_by[QUEEN_ID] = after_me[0] if len(after_me) == 1 else UNKNOWN_PLAYER
            hidden -= 1
        self.hidden_cards += hidden
        self.hidden_hearts += hearts

        # Void inference. The winner followed suit; everyone else after the agent is "others".
        followed = {winner} & set(after_me)
        others = [player for player in after_me if player not in followed]
        if not others:
            return
        if led == HEARTS:
            # In a hearts trick every hidden heart followed suit. If the winner accounts for all of
            # them, nobody else after the agent had a heart.
            out_of_suit = hearts == len(followed)
        else:
            # Hidden hearts (and the queen, unless spades was led) can't follow suit. If there are as
            # many of them as "others", every one of the others was out of the led suit.
            out_of_suit = hearts + (queen and led != SPADES) == len(others)
        if out_of_suit:
            for player in others:
                self.voids[player].add(led)

    # ----- questions ------------------------------------------------------------------------

    def cards_left(self, observation: HeartsObservation, player: int) -> int:
        """How many cards ``player`` is still holding right now."""
        tricks_done = HAND_SIZE - len(hand_cards(observation))
        played_this_trick = any(p == player for p, _ in current_trick(observation))
        return HAND_SIZE - tricks_done - played_this_trick

    def outstanding_cards(self, observation: HeartsObservation) -> list[Card]:
        """Cards not in the agent's hand and not known to be played.

        Each one is either still in an opponent's hand or is one of the ``hidden_cards`` that were
        played without the agent seeing them; ``estimate_holders`` gives the odds of each.
        """
        mine = {play(card) for card in hand_cards(observation)}
        return [card_to_obj(i) for i in range(52) if i not in mine and i not in self.played_by]

    def estimate_holders(self, observation: HeartsObservation) -> dict[int, list[float]]:
        """For each outstanding card, the chance that each player holds it.

        Returns ``{card id: [p0, p1, p2, p3, played]}``: one probability per player index (always
        0 for the agent itself) and, at index ``PLAYED``, the chance it was already played unseen.
        Each row sums to 1. Known voids rule a player out of a suit completely. The rest is spread
        so each player's expected card count equals the cards they hold, and the played column
        covers exactly the hidden cards, with the right number of hearts.
        """
        cards = [play(card) for card in self.outstanding_cards(observation)]
        hidden_other = self.hidden_cards - self.hidden_hearts
        # Columns 0-3 are players; 4 is hidden hearts and 5 is hidden non-hearts (merged at the end).
        targets = [
            0 if player == self.me else self.cards_left(observation, player)
            for player in range(NUM_PLAYERS)
        ] + [self.hidden_hearts, hidden_other]

        def allowed(card: int, column: int) -> bool:
            suit = card // 13
            if column < NUM_PLAYERS:
                return targets[column] > 0 and suit not in self.voids[column]
            if column == NUM_PLAYERS:
                return suit == HEARTS
            return suit != HEARTS and card != QUEEN_ID  # a hidden queen is always caught by score

        weights = {card: [float(allowed(card, col)) for col in range(len(targets))] for card in cards}

        # Iterative proportional fitting: alternately make each card's row sum to 1 and each
        # column sum to its target, until both hold (or near enough).
        for _ in range(500):
            for row in weights.values():
                total = sum(row)
                if total > 0:
                    row[:] = [w / total for w in row]
            for col, target in enumerate(targets):
                total = sum(row[col] for row in weights.values())
                scale = target / total if total > 0 else 0.0
                for row in weights.values():
                    row[col] *= scale
            if all(abs(sum(row) - 1.0) < 1e-4 for row in weights.values()):
                break
        estimate = {}
        for card, row in weights.items():
            total = sum(row) or 1.0
            row = [w / total for w in row]
            estimate[card] = row[:NUM_PLAYERS] + [row[NUM_PLAYERS] + row[NUM_PLAYERS + 1]]
        return estimate

    # ----- questions the rules ask ----------------------------------------------------------

    def queen_outstanding(self, observation: HeartsObservation) -> bool:
        """True while the queen of spades may still be in an opponent's hand."""
        in_my_hand = any(play(card) == QUEEN_ID for card in hand_cards(observation))
        return not in_my_hand and QUEEN_ID not in self.played_by

    def sure_to_win(self, observation: HeartsObservation, card: Card) -> bool:
        """True if playing ``card`` now is certain to win the trick.

        Nothing on the table beats it, and no player still to play can: either no higher card of the
        led suit is outstanding, or every player still to play is known to be out of that suit.
        """
        trick = current_trick(observation)
        led = suit_of(trick[0][1]) if trick else suit_of(card)
        if suit_of(card) != led:
            return False
        if any(suit_of(c) == led and rank_of(c) > rank_of(card) for _, c in trick):
            return False
        higher_outstanding = any(
            suit_of(c) == led and rank_of(c) > rank_of(card)
            for c in self.outstanding_cards(observation)
        )
        return not higher_outstanding or all(
            led in self.voids[player] for player in later_players(observation)
        )

    def dump_risk(self, observation: HeartsObservation, card: Card) -> bool:
        """True if ``card`` might win the trick and a player still to play could drop points on it.

        That player is either known to be out of the suit (so free to discard a heart or the queen),
        or, for the K or A of spades while the queen is outstanding, may play the queen under it.
        """
        trick = current_trick(observation)
        led = suit_of(trick[0][1]) if trick else suit_of(card)
        if suit_of(card) != led:
            return False
        if any(suit_of(c) == led and rank_of(c) > rank_of(card) for _, c in trick):
            return False  # already beaten, so whatever lands on this trick isn't ours
        later = later_players(observation)
        if any(led in self.voids[player] for player in later):
            return True
        return bool(later) and led == SPADES and rank_of(card) > 12 and self.queen_outstanding(observation)


def later_players(observation: HeartsObservation) -> list[int]:
    """The players who will play to the current trick after the agent, in order."""
    me = my_player(observation)
    played = len(current_trick(observation))
    return [(me + step) % NUM_PLAYERS for step in range(1, NUM_PLAYERS - played)]


def discard_choice(
    observation: HeartsObservation, legal: list[Card], memory: CardMemory
) -> Card | None:
    """When the agent can't follow suit, throw away its most dangerous card. None otherwise.

    The queen of spades goes first. While the queen is still out, the A and K of spades come next,
    since they are the cards it would land on. Then the highest heart, then the highest card.
    """
    led = led_suit(observation)
    if led is None or any(suit_of(card) == led for card in legal):
        return None
    for card in legal:
        if play(card) == QUEEN_ID:
            return card
    if memory.queen_outstanding(observation):
        high_spades = [card for card in legal if suit_of(card) == SPADES and rank_of(card) > 12]
        if high_spades:
            return max(high_spades, key=rank_of)
    hearts = [card for card in legal if suit_of(card) == HEARTS]
    if hearts:
        return max(hearts, key=rank_of)
    return max(legal, key=rank_of)


def sure_win_choice(
    observation: HeartsObservation, legal: list[Card], memory: CardMemory
) -> Card | None:
    """When every legal card is certain to win the trick, shed the highest one. None otherwise.

    The trick is the agent's whatever it plays, so it may as well get rid of a high card. It still
    prefers a card without points (so it doesn't add a heart to its own trick) and never picks the
    queen of spades unless that is the only legal card.
    """
    if not all(memory.sure_to_win(observation, card) for card in legal):
        return None
    choices = [card for card in legal if play(card) != QUEEN_ID] or legal
    return max(choices, key=lambda card: (card_points(card) == 0, rank_of(card)))


# ----- stopping a moon shot -----------------------------------------------------------------------

# When a player holding every point so far is likely enough to finish the moon to be worth
# stopping. Measured over thousands of simulated deals with no defense: such a player finished the
# moon only 1-7% of the time early in a hand (2% even right after taking the queen of spades), but
# 12-29% of the time once 9 tricks had been played. Stopping them costs the agent a few points and
# a moon costs it 26. In testing, defending from trick 10 on cut moons with no cost elsewhere;
# defending earlier (even mid-hand against a player with 18+ points) cost more than it saved.
MOON_LATE_TRICKS = 9  # tricks already played
MOON_LATE_POINTS = 3


def moon_impossible(observation: HeartsObservation) -> bool:
    """True once two or more players (the agent included) have taken points this hand.

    A moon needs one player to take every heart and the queen, so from then on nobody can shoot
    it: the agent stops defending against one and has no reason to keep high cards for it.
    """
    return sum(1 for points in scores(observation) if points > 0) >= 2


def duck_high_choice(observation: HeartsObservation, legal: list[Card]) -> Card | None:
    """Following any suit but hearts: the highest card that still loses to the current winner.

    It can't win the trick, so it's a free chance to get rid of a high card without taking the
    trick. That includes the queen of spades under a higher spade, which hands the winner 13
    points. Returns None when leading, in a hearts trick (``hearts_response`` handles those), or
    when every legal card would beat the current winner.
    """
    trick = current_trick(observation)
    if not trick:
        return None
    led = suit_of(trick[0][1])
    if led == HEARTS:
        return None
    _, winning_card = trick_winner_so_far(observation)
    under = [c for c in legal if suit_of(c) == led and rank_of(c) < rank_of(winning_card)]
    return max(under, key=rank_of) if under else None


def moon_threat(observation: HeartsObservation, memory: CardMemory) -> int | None:
    """The opponent who is likely to shoot the moon, or None.

    A moon is only still possible while one player has taken every point so far (every heart and,
    if it has been played, the queen), so the moment anyone else takes a heart or the queen, the
    threat is over. That player counts as a threat once MOON_LATE_TRICKS tricks have been played
    and they have at least MOON_LATE_POINTS points.
    """
    points = scores(observation)
    takers = [player for player in range(NUM_PLAYERS) if points[player] > 0]
    if len(takers) != 1 or takers[0] == memory.me:
        return None
    shooter = takers[0]
    tricks_done = HAND_SIZE - len(hand_cards(observation))
    late = tricks_done >= MOON_LATE_TRICKS and points[shooter] >= MOON_LATE_POINTS
    return shooter if late else None


def moon_defense(
    observation: HeartsObservation, legal: list[Card], memory: CardMemory
) -> Card | None:
    """While a player may be shooting the moon, make sure someone else takes a point. None otherwise.

    One heart (or the queen) going to anyone but the shooter stops the moon, so the agent:

    - when leading: leads a heart it is sure to win (taking a heart itself costs 1 point and saves
      26), or else its highest heart, so the shooter has to spend a high one to beat it;
    - when it can't follow suit: gives the queen or a heart to a trick someone else is sure to take,
      and otherwise throws away a card without points, so it never feeds the shooter;
    - when following a trick with points in it (or a hearts trick) that the shooter could still
      take: plays to win it, with a sure winner if it has one, else its highest card. It won't
      take a trick holding the queen of spades, which would cost 13 points.
    """
    shooter = moon_threat(observation, memory)
    if shooter is None:
        return None
    trick = current_trick(observation)
    if not trick:
        hearts = [card for card in legal if suit_of(card) == HEARTS]
        if not hearts:
            return None
        sure = [card for card in hearts if memory.sure_to_win(observation, card)]
        return min(sure, key=rank_of) if sure else max(hearts, key=rank_of)

    led = suit_of(trick[0][1])
    winner, winning_card = trick_winner_so_far(observation)
    shooter_done = shooter not in later_players(observation)
    if all(suit_of(card) != led for card in legal):
        if winner != shooter and shooter_done:
            # This trick goes to someone else: hand them the points that end the moon.
            penalty = [card for card in legal if card_points(card) > 0]
            return max(penalty, key=card_points) if penalty else None
        safe = [card for card in legal if card_points(card) == 0]
        return max(safe, key=rank_of) if safe else None

    if trick_points(observation) == 0 and led != HEARTS:
        return None  # nothing to block in this trick
    if winner != shooter and shooter_done:
        return None  # someone else is already taking these points
    if any(play(card) == QUEEN_ID for _, card in trick):
        return None
    beaters = [card for card in legal if rank_of(card) > rank_of(winning_card)]
    if not beaters:
        return None
    sure = [card for card in beaters if memory.sure_to_win(observation, card)]
    return min(sure, key=rank_of) if sure else max(beaters, key=rank_of)


def rule_choice(observation: HeartsObservation, legal: list[Card], memory: CardMemory) -> Card:
    """The card the hand-written rules pick. Rules run in priority order; the first to pick wins."""
    # 1. Can't follow suit: throw away the queen of spades, then the A/K of
    #    spades while the queen is still out, then the highest heart.
    card = discard_choice(observation, legal, memory)
    # 2. Every legal card is certain to win: shed the highest one.
    if card is None:
        card = sure_win_choice(observation, legal, memory)
    # 3. Hearts trick: play the highest heart that stays under the winner.
    if card is None:
        card = hearts_response(observation, legal)
    # 4. Nobody can shoot the moon any more (two players have points), so
    #    there's no reason to keep high cards: when following a non-hearts
    #    trick, play the highest card that still loses to the winner. It gets
    #    rid of a high card without winning the trick.
    if card is None and moon_impossible(observation):
        card = duck_high_choice(observation, legal)
    # 5. No points on the table: shed an upper-middle card, keeping each
    #    suit's lowest and highest card for later. Skip cards that might win
    #    while a player still to play could drop points on them.
    if card is None and trick_points(observation) == 0:
        card = upper_medium_choice(legal, is_safe=lambda c: not memory.dump_risk(observation, c))
    # 6. Fallback: the lowest-ranked legal card.
    if card is None:
        card = min(legal, key=rank_of)
    return card


# ----- shooting the moon ------------------------------------------------------------------------
#
# Taking all 26 points scores 0 instead of 26, but a failed attempt can be very costly. The agent
# only considers it with a hand built for it: the queen of spades (held or already won) plus
# several high hearts, and only while nobody else has taken a point. From then on it looks ahead
# each turn. It deals the unseen cards out at random, many times, in ways that fit everything its
# memory knows: which cards are gone, who is out of which suits, and how many hearts were played
# unseen. Each imagined opponent is either a careful player who keeps its high cards or one who
# ducks and dumps points, with odds judged from how that player has played so far (see
# ``opponent_style_odds``). For each card it could
# play now, it plays every deal to the end twice, once with normal play and once going for the
# moon, then compares the best average of each plan. It goes for the moon only when that is
# clearly better, and gives up when it no longer is or once another player takes a point (the
# moon is then impossible).
#
# The look-ahead works on card ids (0-51, ``suit * 13 + rank - 2``), not card objects, for
# speed. Within a suit a higher id is a higher card; hearts are ids 39-51.

MOON_HIGH_HEART_RANK = 10  # "high" hearts are the 10, J, Q, K and A
# High hearts in hand needed before the agent considers a moon. 2 tested better than 3: the
# look-ahead itself turns down the hands that can't make it, so a wider gate only adds chances.
MOON_MIN_HIGH_HEARTS = 2
MOON_MARGIN = 1.0  # average points the moon must save over normal play to start it
FIRST_HEART_ID = HEARTS * 13

# The look-ahead (used for the moon decision above and for ordinary play, see Agent.act).
LOOKAHEAD_WORLDS = 40  # random deals played out per decision
LOOKAHEAD_MIN_WORLDS = 12  # ...but stop after this many once a decision takes THINK_SECONDS
LOOKAHEAD_THINK_SECONDS = 0.25
LOOKAHEAD_MAX_SECONDS = 0.45  # ...and stop here whatever the count (moves must come within 1 s)
# Average points another card must save over the rules' (or learned scores') card before the
# look-ahead overrules them in ordinary play. The estimates are noisy, so small gaps are ignored.
LOOKAHEAD_MARGIN = 0.5


def _id_points(card: int) -> int:
    return 13 if card == QUEEN_ID else int(card >= FIRST_HEART_ID)


def _higher_held(card: int, held: set[int]) -> int:
    """How many cards of ``card``'s suit above it are in ``held``."""
    return sum(1 for c in range(card + 1, card // 13 * 13 + 13) if c in held)


def _sim_legal(hand: list[int], trick: list, hearts_broken: bool, first_trick: bool) -> list[int]:
    """The cards a player may play in the simulation: the same rules as the real game."""
    if trick:
        led = trick[0][1] // 13
        options = [c for c in hand if c // 13 == led] or hand
    elif hearts_broken:
        options = hand
    else:
        options = [c for c in hand if c < FIRST_HEART_ID] or hand
    if first_trick:
        options = [c for c in options if _id_points(c) == 0] or options
    return options


def _sim_normal(legal: list[int], trick: list, others: set[int]) -> int:
    """A sensible ordinary player, used for the opponents and for the agent's normal play.

    Leads its lowest card, plays the highest card that still loses when it can (dropping the
    queen of spades under a higher spade), and when it can't follow suit, dumps the queen, then
    its highest heart, then its highest card.
    """
    if not trick:
        safe = [c for c in legal if c < FIRST_HEART_ID and c != QUEEN_ID] or legal
        return min(safe, key=lambda c: c % 13)
    led = trick[0][1] // 13
    if legal[0] // 13 == led:
        best = max(c for _, c in trick if c // 13 == led)
        under = [c for c in legal if c < best]
        if under:
            return max(under)
        if len(trick) == 3:  # the trick is ours anyway: shed the highest card but the queen
            return max((c for c in legal if c != QUEEN_ID), default=QUEEN_ID)
        return min(legal)
    if QUEEN_ID in legal:
        return QUEEN_ID
    hearts = [c for c in legal if c >= FIRST_HEART_ID]
    return max(hearts) if hearts else max(legal, key=lambda c: c % 13)


def _sim_lowest(legal: list[int], trick: list, others: set[int]) -> int:
    """A cautious player that always plays its lowest card. It keeps its high cards, which makes
    it a much harder opponent to shoot the moon against than ``_sim_normal``."""
    return min(legal, key=lambda c: (c % 13, c // 13))


# The look-ahead imagines each opponent as one of the two styles above, with odds judged from
# their plays so far (see ``opponent_style_odds``). With nothing to go on, each is equally likely.
STYLE_PRIOR_LOWEST = 0.5
STYLE_DEALS = 16  # random deals used to judge how likely each seen play was under each style
STYLE_FLOOR = 0.05  # no play counts as impossible for a style: real players follow neither exactly
STYLES = (_sim_lowest, _sim_normal)


def _options_then(card: int, held: list[int], before: tuple, broken: bool, first: bool) -> list[int]:
    """The cards a player could have played instead of ``card``: those of ``held`` (the cards
    they held at the time, known or guessed) that the rules allowed then."""
    if before:
        led = before[0][1] // 13
        if card // 13 == led:
            options = [c for c in held if c // 13 == led]
        else:
            options = list(held)  # out of the led suit, so anything they held was allowed
    elif not broken and card < FIRST_HEART_ID:
        options = [c for c in held if c < FIRST_HEART_ID]
    else:
        options = list(held)
    options.append(card)
    if first and _id_points(card) == 0:
        options = [c for c in options if _id_points(c) == 0]
    return sorted(set(options))


def opponent_style_odds(memory: CardMemory, deals: list[list[list[int]]]) -> list[float]:
    """For each player, the chance they play like ``_sim_lowest`` (else like ``_sim_normal``).

    Judged from every play the agent saw, using ``deals``: random guesses at the hands, as from
    ``Lookahead.deal``. A player's hand at the time of a play was their (guessed) hand now plus
    the cards they have played since. For each play, the agent counts in how many guesses each
    style would have played exactly that card. A style that rarely would is unlikely to be the
    player's: a lowest-card player almost never throws away a king, and a ducking player almost
    never plays a 2 under a queen while holding a 9. The counts from all of a player's plays
    multiply up, with each floored at STYLE_FLOOR.
    """
    later: dict[int, list[tuple[int, int]]] = {p: [] for p in range(NUM_PLAYERS)}
    for trick_no, player, card, _, _ in memory.play_log:
        later[player].append((trick_no, card))
    fit = [[STYLE_PRIOR_LOWEST, 1 - STYLE_PRIOR_LOWEST] for _ in range(NUM_PLAYERS)]
    if deals:
        for trick_no, player, card, before, broken in memory.play_log:
            if trick_no == 0 and not before:
                continue  # the opening 2 of clubs is forced
            played_since = [c for t, c in later[player] if t > trick_no]
            matches = [0] * len(STYLES)
            for hands in deals:
                options = _options_then(
                    card, played_since + hands[player], before, broken, trick_no == 0
                )
                for i, style in enumerate(STYLES):
                    matches[i] += style(options, list(before), set()) == card
            for i in range(len(STYLES)):
                fit[player][i] *= max(matches[i] / len(deals), STYLE_FLOOR)
            total = sum(fit[player])
            fit[player] = [f / total for f in fit[player]]  # keep the numbers from vanishing
    return [f[0] for f in fit]


def _sim_moon(legal: list[int], trick: list, others: set[int]) -> int:
    """The agent going for the moon. ``others`` holds the cards still in the other players' hands.

    A "boss" is a card no other player can beat in its suit. It leads bosses (hearts first, to
    pull the other players' hearts out while it has control), and without one leads the card
    the fewest outstanding cards can beat. When following, it plays to win: the lowest winner if
    it plays last, else the lowest sure winner, else its highest card. When it can't follow suit,
    it throws away its least useful card without points, never handing a point to someone else.
    """
    if not trick:
        bosses = [c for c in legal if not _higher_held(c, others)]
        if bosses:
            hearts = [c for c in bosses if c >= FIRST_HEART_ID]
            return min(hearts or bosses)
        return min(
            legal, key=lambda c: (_higher_held(c, others), c >= FIRST_HEART_ID, -(c % 13))
        )
    led = trick[0][1] // 13
    if legal[0] // 13 == led:
        best = max(c for _, c in trick if c // 13 == led)
        beaters = [c for c in legal if c > best]
        if not beaters:
            return min(legal)
        if len(trick) == 3:
            return min(beaters)
        sure = [c for c in beaters if not _higher_held(c, others)]
        return min(sure) if sure else max(beaters)
    safe = [c for c in legal if c < FIRST_HEART_ID and c != QUEEN_ID]
    if safe:
        return min(safe, key=lambda c: (not _higher_held(c, others), c % 13))
    return min(legal)


def _simulate(world, first_card: int, going_for_moon: bool) -> int:
    """Play one dealt-out game from the agent's current turn to the end.

    ``world`` is (hands, trick, points, hearts_broken, tricks_done, me, policies), with every
    player's hand filled in and a policy for each opponent. The agent plays ``first_card`` now,
    then plays on with the moon policy or the normal one; once another player takes a point the
    moon is gone and it switches to normal play. Returns the agent's final penalty, with the
    shoot-the-moon flip applied.
    """
    hands, trick, points, hearts_broken, tricks_done, me, policies = world
    hands = [list(hand) for hand in hands]
    trick = list(trick)
    points = list(points)
    others = {c for player, hand in enumerate(hands) if player != me for c in hand}
    shooting = going_for_moon
    player, card = me, first_card
    while True:
        hands[player].remove(card)
        others.discard(card)
        trick.append((player, card))
        if card >= FIRST_HEART_ID:
            hearts_broken = True
        if len(trick) == NUM_PLAYERS:
            player, top = trick[0]
            led = top // 13
            gained = 0
            for p, c in trick:
                if c // 13 == led and c > top:
                    player, top = p, c
                if c >= FIRST_HEART_ID:
                    gained += 1
                elif c == QUEEN_ID:
                    gained += 13
            points[player] += gained
            tricks_done += 1
            trick = []
            if tricks_done == HAND_SIZE:
                break
            if shooting and player != me and points[player]:
                shooting = False
        else:
            player = (player + 1) % NUM_PLAYERS
        legal = _sim_legal(hands[player], trick, hearts_broken, tricks_done == 0)
        if player == me:
            policy = _sim_moon if shooting else _sim_normal
        else:
            policy = policies[player]
        card = policy(legal, trick, others)
    if 26 in points:
        return 0 if points[me] == 26 else 26
    return points[me]


class Lookahead:
    """Deals the cards the agent can't see, consistently with its memory, and plays them out."""

    def __init__(self, observation: HeartsObservation, memory: CardMemory) -> None:
        me = memory.me
        self.me = me
        self.hand = [play(c) for c in hand_cards(observation)]
        self.outstanding = [play(c) for c in memory.outstanding_cards(observation)]
        self.room = [
            0 if player == me else memory.cards_left(observation, player)
            for player in range(NUM_PLAYERS)
        ]
        self.voids = memory.voids
        self.hidden_hearts = memory.hidden_hearts
        self.hidden_other = memory.hidden_cards - memory.hidden_hearts
        trick = [(player, play(c)) for player, c in current_trick(observation)]
        obs = observation["observation"]
        self.state = (trick, list(scores(observation)), bool(obs["hearts_broken"]),
                      HAND_SIZE - len(self.hand))
        self.memory = memory
        self.lowest_odds: list[float] | None = None  # judged on first use

    def sample_world(self, rng: random.Random):
        """A world for ``_simulate``: a random deal (see ``deal``) plus a style for each opponent,
        picked with the odds ``opponent_style_odds`` gives. None if no deal could be made."""
        if self.lowest_odds is None:
            deals = [self.deal(rng) for _ in range(STYLE_DEALS)]
            self.lowest_odds = opponent_style_odds(self.memory, [d for d in deals if d])
        hands = self.deal(rng)
        if hands is None:
            return None
        policies = [
            _sim_lowest if rng.random() < self.lowest_odds[p] else _sim_normal
            for p in range(NUM_PLAYERS)
        ]
        return (hands, *self.state, self.me, policies)

    def deal(self, rng: random.Random) -> list[list[int]] | None:
        """One random guess at every hand that fits everything the agent knows. None only if
        memory has contradicted itself (it shouldn't).

        Each outstanding card goes to one of six holders: the four players (the agent has no room),
        the hearts that were played unseen, and the other cards played unseen (never the queen,
        whose points always show). A player can't hold a suit they're known to be out of. Cards are
        dealt at random with odds in proportion to the room each holder has left, the most
        constrained cards first. If a card finds every holder that may take it full, cards already
        dealt are moved around to make room (an augmenting path), so a deal is always found.
        """
        hidden_hearts = NUM_PLAYERS
        hidden_other = NUM_PLAYERS + 1
        room = self.room + [self.hidden_hearts, self.hidden_other]
        can_hold = {}
        for c in self.outstanding:
            holders = [p for p in range(NUM_PLAYERS) if room[p] and c // 13 not in self.voids[p]]
            if c >= FIRST_HEART_ID:
                holders.append(hidden_hearts)
            elif c != QUEEN_ID:
                holders.append(hidden_other)
            can_hold[c] = holders
        cards = list(self.outstanding)
        rng.shuffle(cards)
        cards.sort(key=lambda c: len(can_hold[c]))
        dealt = [[] for _ in room]

        def make_room(card: int, visited: set[int]) -> bool:
            for holder in can_hold[card]:
                if holder in visited:
                    continue
                visited.add(holder)
                if len(dealt[holder]) < room[holder]:
                    dealt[holder].append(card)
                    return True
                for i, other in enumerate(dealt[holder]):
                    if make_room(other, visited):
                        dealt[holder][i] = card
                        return True
            return False

        for c in cards:
            options = [h for h in can_hold[c] if len(dealt[h]) < room[h]]
            if options:
                holder = rng.choices(options, weights=[room[h] - len(dealt[h]) for h in options])[0]
                dealt[holder].append(c)
            elif not make_room(c, set()):
                return None
        hands = dealt[:NUM_PLAYERS]
        hands[self.me] = list(self.hand)
        return hands

    def distinct(self, legal: list[int]) -> dict[int, int]:
        """Map each legal card to the lowest card that does the same job: no outstanding card lies
        between them in the suit, and neither is the queen of spades. Only one card of each such
        group needs looking ahead, which saves time."""
        outstanding = set(self.outstanding)
        group = {}
        last = None
        for card in sorted(legal):
            same = (
                last is not None
                and card // 13 == last // 13
                and QUEEN_ID not in (card, last)
                and not any(c in outstanding for c in range(last + 1, card))
            )
            group[card] = group[last] if same else card
            last = card
        return group

    def evaluate(
        self, candidates: list[int], rng: random.Random, moon: bool
    ) -> tuple[dict[int, float], dict[int, float]] | None:
        """Play the same random deals to the end, starting with each candidate card. Returns the
        average final penalty for each card with normal play and (if ``moon``) going for the
        moon, or None if no deal could be made.

        Both plans are scored over every first card on the same deals, so the moon wins only on its
        own merits, not because the look-ahead found a better ordinary move."""
        normal_total = dict.fromkeys(candidates, 0.0)
        moon_total = dict.fromkeys(candidates, 0.0)
        start = time.perf_counter()
        worlds = 0
        while worlds < LOOKAHEAD_WORLDS:
            elapsed = time.perf_counter() - start
            if elapsed > LOOKAHEAD_MAX_SECONDS or (
                worlds >= LOOKAHEAD_MIN_WORLDS and elapsed > LOOKAHEAD_THINK_SECONDS
            ):
                break
            world = self.sample_world(rng)
            if world is None:
                break
            for card in candidates:
                normal_total[card] += _simulate(world, card, False)
                if moon:
                    moon_total[card] += _simulate(world, card, True)
            worlds += 1
        if not worlds:
            return None
        normal = {card: total / worlds for card, total in normal_total.items()}
        moon_avg = {card: total / worlds for card, total in moon_total.items()} if moon else {}
        return normal, moon_avg


def moon_shot_open(observation: HeartsObservation, memory: CardMemory, shooting: bool) -> bool:
    """Whether the agent should weigh up a moon this turn.

    Never once another player has taken a point (the moon is then impossible). Otherwise, while
    already going for it, always. To start, it needs the queen of spades (in hand, or already
    won) and at least MOON_MIN_HIGH_HEARTS hearts of rank MOON_HIGH_HEART_RANK or higher.
    """
    points = scores(observation)
    me = memory.me
    if any(points[player] for player in range(NUM_PLAYERS) if player != me):
        return False
    if shooting:
        return True
    hand = hand_cards(observation)
    has_queen = points[me] >= 13 or any(play(c) == QUEEN_ID for c in hand)
    high_hearts = sum(
        1 for c in hand if suit_of(c) == HEARTS and rank_of(c) >= MOON_HIGH_HEART_RANK
    )
    return has_queen and high_hearts >= MOON_MIN_HIGH_HEARTS


# ----- learned move scores (reinforcement learning) ---------------------------------------------
#
# train.py plays thousands of games and learns, for each legal card, a score that predicts the
# penalty points the agent takes from this trick to the end of the game (as a negative number,
# so higher is better). The score is a weighted sum of the features below; the weights are saved
# in model.json next to this file. In play the agent keeps the rules' card unless the model rates
# another card better by more than the model's margin, so without a model it plays the rules.

FEATURE_NAMES = (
    "bias",
    "rule_pick",  # 1 for the card the rules would play
    "rank",  # 0 for a 2, 1 for an ace
    "is_heart",
    "is_queen_of_spades",
    "is_high_spade",  # K or A of spades
    "p_take",  # estimated chance this card takes the trick
    "p_take*table_points",
    "p_take*queen_out",  # queen still out and someone after could play it
    "p_take*later_voids",  # players after the agent known out of the suit (could dump points)
    "p_take*leading",
    "p_take*own_points",  # points this card adds to a trick the agent then takes
    "(1-p_take)*own_points",  # points it gives away to someone else's trick
    "discard",  # can't follow suit
    "discard*rank",
    "suit_left",  # cards left in this suit after playing it
    "makes_void",  # playing it empties the suit
    "lowest_in_suit",
    "highest_in_suit",
    "rank*tricks_left",
    "higher_outstanding",  # outstanding cards of the led suit above it
    "lower_outstanding",  # outstanding cards of its suit below it
    "leading*rank",
    "leading*heart",
    "queen_out*high_spade",
    "tricks_left",
    "my_score",
    "table_points",
    "queen_out",
)

MODEL_PATH = Path(__file__).with_name("model.json")


def load_model(path: Path = MODEL_PATH) -> dict | None:
    """Read the learned weights, or None (play the rules alone) if missing or for other features."""
    try:
        model = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if tuple(model.get("features", ())) != FEATURE_NAMES:
        return None
    return model


MODEL = load_model()


def gives_queen_away(observation: HeartsObservation, card: Card) -> bool:
    """True if ``card`` is the queen of spades and it can't win this trick, so its 13 points go
    to someone else: the agent can't follow suit, or a higher spade is already on the table.

    The learned scores are never allowed to overrule the rules here. In testing they kept the
    queen about a third of the time the rules gave it away (usually shedding the A or K of
    spades instead), which cost the agent 0.10-0.12 points per deal against most opponents.
    """
    trick = current_trick(observation)
    if play(card) != QUEEN_ID or not trick:
        return False
    if suit_of(trick[0][1]) != SPADES:
        return True
    return any(suit_of(c) == SPADES and rank_of(c) > 12 for _, c in trick)


def card_features(
    observation: HeartsObservation,
    memory: CardMemory,
    card: Card,
    rule_card: Card,
    outstanding: list[Card],
) -> list[float]:
    """Describe playing ``card`` right now as numbers, in FEATURE_NAMES order."""
    trick = current_trick(observation)
    hand = hand_cards(observation)
    leading = not trick
    suit, rank = suit_of(card), rank_of(card)
    led = suit_of(trick[0][1]) if trick else suit
    follows = suit == led
    table_best = max((rank_of(c) for _, c in trick if suit_of(c) == led), default=0)
    later = later_players(observation)
    later_open = [p for p in later if led not in memory.voids[p]]
    later_voids = len(later) - len(later_open)
    higher_out = (
        sum(1 for c in outstanding if suit_of(c) == led and rank_of(c) > rank) if follows else 0
    )
    lower_out = sum(1 for c in outstanding if suit_of(c) == suit and rank_of(c) < rank)

    # Chance of taking the trick: 0 if already beaten, 1 if nobody after can beat it, otherwise
    # the chance that none of the higher outstanding cards sits with a player still to play.
    if not (follows and rank > table_best):
        p_take = 0.0
    elif not later_open or higher_out == 0:
        p_take = 1.0
    else:
        later_cards = sum(memory.cards_left(observation, p) for p in later_open)
        p_take = (1 - later_cards / max(len(outstanding), 1)) ** higher_out

    in_suit = [rank_of(c) for c in hand if suit_of(c) == suit]
    rank_n = (rank - 2) / 12
    tricks_left = len(hand) / HAND_SIZE
    table_points = trick_points(observation) / 13
    queen_out = float(memory.queen_outstanding(observation))
    own_points = card_points(card) / 13
    high_spade = float(suit == SPADES and rank > 12)
    return [
        1.0,
        float(card == rule_card),
        rank_n,
        float(suit == HEARTS),
        float(play(card) == QUEEN_ID),
        high_spade,
        p_take,
        p_take * table_points,
        p_take * queen_out * bool(later_open),
        p_take * later_voids,
        p_take * leading,
        p_take * own_points,
        (1 - p_take) * own_points,
        float(not follows),
        float(not follows) * rank_n,
        (len(in_suit) - 1) / HAND_SIZE,
        float(len(in_suit) == 1),
        float(rank == min(in_suit)),
        float(rank == max(in_suit)),
        rank_n * tricks_left,
        higher_out / 13,
        lower_out / 13,
        leading * rank_n,
        leading * float(suit == HEARTS),
        queen_out * high_spade,
        tricks_left,
        scores(observation)[memory.me] / 26,
        table_points,
        queen_out,
    ]


class Agent:
    """Rule-based player that remembers the cards played, uses learned scores to judge risk,
    and looks ahead (playing random deals out) to check its moves and decide on the moon."""

    def __init__(self) -> None:
        self.memory: CardMemory | None = None
        # Learned weights from model.json, or None to play the rules alone.
        self.model: dict | None = MODEL
        # Whether the look-ahead may overrule ordinary moves (train.py turns it off for speed).
        self.lookahead = True
        # Whether the agent may go for the moon, and whether it is going for it right now.
        self.moon_shots = True
        self.shooting = False
        # Training only (set by train.py): chance of trying a random legal card, and the list
        # learn() records moves into. Both are off in normal play.
        self.explore = 0.0
        self.experience: list | None = None
        self._rng = random.Random(0)
        self._look_rng = random.Random(0)
        self._last_turn: tuple[dict, int] | None = None

    def reset(self, seed, observation) -> None:
        # Called once before each game: forget the last game's cards. The memory is created on
        # the first turn, from that turn's own observation.
        self.memory = None
        self.shooting = False
        self._last_turn = None
        self._rng.seed(seed)
        self._look_rng.seed(f"look-{seed}")

    def act(self, observation: HeartsObservation) -> int:
        if self.memory is None:
            self.memory = CardMemory(my_player(observation))
        # Remember what's on the table and work out what happened since the last turn.
        memory = self.memory
        memory.observe(observation)

        # legal_cards reads the observation for you: every card object in this
        # list is a card you hold and may play right now, so the rules (follow
        # suit, hearts not broken yet, no points on the first trick) are already
        # taken care of.
        legal = legal_cards(observation)

        # Someone may be shooting the moon: stopping them comes first, and the learned scores
        # (trained without this situation in mind) don't get to override it.
        card = moon_defense(observation, legal, memory)
        if card is not None:
            return play(card)

        card = self.normal_choice(observation, legal, memory)

        # Look ahead: play random deals that fit memory to the end, to check the card above
        # and, with a hand built for it, to decide whether to go for the moon.
        return play(self.lookahead_choice(observation, legal, memory, card))

    def normal_choice(self, observation, legal: list[Card], memory: CardMemory) -> Card:
        """The rules' card, unless the learned scores rate another card clearly better."""
        card = rule_choice(observation, legal, memory)
        if self.model is None and self.experience is None:
            return card

        # Score every legal card with the learned weights. Keep the rules' card unless another
        # card scores better by more than the margin, or the rules are giving the queen away.
        outstanding = memory.outstanding_cards(observation)
        features = {
            play(c): card_features(observation, memory, c, card, outstanding) for c in legal
        }
        self._last_turn = (features, scores(observation)[memory.me])
        if self.model is not None and not gives_queen_away(observation, card):
            weights = self.model["weights"]
            value = {
                cid: sum(w * x for w, x in zip(weights, f)) for cid, f in features.items()
            }
            best = max(value, key=value.get)
            if value[best] - value[play(card)] > self.model["margin"]:
                card = card_to_obj(best)
        if self.explore and self._rng.random() < self.explore:
            card = self._rng.choice(legal)
        return card

    def lookahead_choice(
        self, observation, legal: list[Card], memory: CardMemory, normal_card: Card
    ) -> Card:
        """Check ``normal_card`` (the rules' or learned scores' pick) by playing random deals out.

        Two decisions use the same deals:

        - The moon: when the hand qualifies (see ``moon_shot_open``), start going for it only if
          the best moon line beats the best normal line by MOON_MARGIN points, and keep going
          while it is no more than MOON_MARGIN points worse (so one unlucky estimate doesn't flip
          the plan back and forth mid-hand).
        - Ordinary play: if another card's average result beats ``normal_card``'s by more than
          LOOKAHEAD_MARGIN points, play that card instead.
        """
        moon_open = self.moon_shots and moon_shot_open(observation, memory, self.shooting)
        if not moon_open:
            self.shooting = False
        if not (moon_open or self.lookahead):
            return normal_card
        look = Lookahead(observation, memory)
        group = look.distinct([play(c) for c in legal])
        candidates = sorted(set(group.values()))
        if len(candidates) == 1:
            return normal_card  # nothing to decide (if going for the moon, it carries on)
        result = look.evaluate(candidates, self._look_rng, moon=moon_open)
        if result is None:
            return normal_card
        normal, moon = result
        if moon_open:
            best_moon = min(moon, key=moon.get)
            margin = -MOON_MARGIN if self.shooting else MOON_MARGIN
            self.shooting = moon[best_moon] + margin < min(normal.values())
            if self.shooting:
                return card_to_obj(best_moon)
        if self.lookahead:
            best = min(normal, key=normal.get)
            if normal[best] + LOOKAHEAD_MARGIN < normal[group[play(normal_card)]]:
                return card_to_obj(best)
        return normal_card

    def learn(self, observation, action: int, reward: float, terminated: bool) -> None:
        """Record each move for training. Returns at once in normal play.

        The harness calls this after each of the agent's moves. A fresh agent is built for every
        game and this hook only gets a final reward when the agent itself plays the last card, so
        the agent can't learn here between games. Instead, while train.py runs it, the features of
        the card played and the agent's score at that moment go into ``self.experience``. train.py
        then adds the game's final result and fits the weights saved in model.json.
        """
        if self.experience is None or self._last_turn is None:
            return
        features, score_before = self._last_turn
        self.experience.append((features[int(action)], score_before))
        self._last_turn = None

    # Optional: a messaging hook (only used in environments with messaging enabled). Called
    # on your turn with the messages addressed to your player; return messages to send, or
    # nothing to stay silent.
    #
    # def chat(self, inbox: list[dict]) -> list[dict] | None:
    #     ...
