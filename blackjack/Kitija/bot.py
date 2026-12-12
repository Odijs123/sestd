"""KitijaBot - kompozīcijai pielāgota Blackjack stratēģija.

Bota darbība sastāv no divām daļām:

1. `history` satur redzētās kārtis. No pilnas kurpes sastāva atņem šīs kārtis,
   un katras atlikušās kārts varbūtību aprēķina kā ``atlikušais skaits /
   kopējais atlikušais skaits``.
2. Katram gājienam aprēķina sagaidāmo vērtību (EV). STAND EV nosaka, cik bieži
   spēlētājs uzvar pret dīleri; HIT EV summē visas iespējamās nākamās kārtis;
   DOUBLE EV reizina viena gājiena EV ar diviem, jo likme dubultojas; SPLIT EV
   aprēķina abu dalīto roku kopējo rezultātu. Izvēlas gājienu ar lielāko EV.

Likme vienmēr ir minimālā atļautā likme (10 žetoni). Tas samazina risku
izstāties no turnīra un ļauj EV gājieniem būt galvenajam uzvaras avotam.
"""

from dataclasses import dataclass

BOT_NAME = "KitijaBot"

MIN_BET = 10
MAX_BET = 200
EDGE_OFFSET = 0.005
EDGE_FULL = 1e-9
RANK_VALUE = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6,
    "7": 7, "8": 8, "9": 9,
    "T": 10, "J": 10, "Q": 10, "K": 10, "A": 11,
}
VALUES = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
BUST = 5
BJ = 6
_state = {"decks": 4}


@dataclass
class Decision:
    action: str
    reason: str


def _card_value(card):
    return RANK_VALUE.get(str(card)[:-1], 10)


def _hand_state(cards):
    low = 0
    ace = False
    for card in cards:
        value = _card_value(card)
        if value == 11:
            low += 1
            ace = True
        else:
            low += value
    return low, ace


def _total(low, ace):
    return low + 10 if ace and low + 10 <= 21 else low


def _remaining_probs(history, decks=None):
    """Atgriež katras kārts vērtības varbūtību atlikušajā kurpē."""
    if decks is None:
        decks = _state["decks"]
    seen = [0] * 12
    for card in history:
        seen[_card_value(card)] += 1

    decks = max(1, int(decks))
    while True:
        remaining = [0] * 12
        valid = True
        for value in VALUES:
            full = 16 * decks if value == 10 else 4 * decks
            remaining[value] = full - seen[value]
            if remaining[value] < 0:
                valid = False
        if valid:
            break
        decks += 1

    total = sum(remaining)
    if total <= 0:
        remaining = [0] * 12
        for value in VALUES:
            remaining[value] = 16 if value == 10 else 4
        total = 52
    return [amount / total for amount in remaining]


def _dealer_dist(up, probabilities):
    """Aprēķina dīlera gala rezultāta varbūtības rekursīvi."""
    memo = {}

    def rec(low, ace):
        total = _total(low, ace)
        if total > 21:
            result = [0.0] * 7
            result[BUST] = 1.0
            return result
        if total >= 17:
            result = [0.0] * 7
            result[total - 17] = 1.0
            return result

        key = (low, ace)
        if key in memo:
            return memo[key]
        result = [0.0] * 7
        for value in VALUES:
            probability = probabilities[value]
            if probability <= 0.0:
                continue
            sub = rec(
                low + (1 if value == 11 else value),
                ace or value == 11,
            )
            for index in range(7):
                result[index] += probability * sub[index]
        memo[key] = result
        return result

    low = 1 if up == 11 else up
    ace = up == 11
    result = [0.0] * 7
    for value in VALUES:
        probability = probabilities[value]
        if probability <= 0.0:
            continue
        next_low = low + (1 if value == 11 else value)
        next_ace = ace or value == 11
        if _total(next_low, next_ace) == 21:
            result[BJ] += probability
            continue
        sub = rec(next_low, next_ace)
        for index in range(7):
            result[index] += probability * sub[index]
    return result


class _Tables:
    """Saglabā EV aprēķinus, lai vienu situāciju neveiktu atkārtoti."""

    def __init__(self, dealer_dist, probabilities):
        self.probabilities = probabilities
        self.stand_by_total = {}
        for total in range(2, 22):
            win = dealer_dist[BUST]
            lose = dealer_dist[BJ]
            for index in range(5):
                dealer = 17 + index
                if dealer < total:
                    win += dealer_dist[index]
                elif dealer > total:
                    lose += dealer_dist[index]
            self.stand_by_total[total] = win - lose
        self._best = {}
        self._hit = {}
        self._double = {}

    def stand(self, low, ace):
        total = _total(low, ace)
        return -1.0 if total > 21 else self.stand_by_total[total]

    def best(self, low, ace):
        key = (low, ace)
        if key in self._best:
            return self._best[key]
        total = _total(low, ace)
        if total > 21:
            value = -1.0
        elif total == 21:
            value = self.stand_by_total[21]
        else:
            value = max(self.stand_by_total[total], self.hit(low, ace))
        self._best[key] = value
        return value

    def hit(self, low, ace):
        key = (low, ace)
        if key in self._hit:
            return self._hit[key]
        ev = 0.0
        for value in VALUES:
            probability = self.probabilities[value]
            if probability <= 0.0:
                continue
            next_low = low + (1 if value == 11 else value)
            next_ace = ace or value == 11
            ev += probability * (
                -1.0 if next_low > 21 else self.best(next_low, next_ace)
            )
        self._hit[key] = ev
        return ev

    def double(self, low, ace):
        key = (low, ace)
        if key in self._double:
            return self._double[key]
        ev = 0.0
        for value in VALUES:
            probability = self.probabilities[value]
            if probability <= 0.0:
                continue
            ev += probability * self.stand(
                low + (1 if value == 11 else value),
                ace or value == 11,
            )
        self._double[key] = ev * 2.0
        return self._double[key]

    def split(self, pair):
        low = 1 if pair == 11 else pair
        ace = pair == 11
        ev = 0.0
        for value in VALUES:
            probability = self.probabilities[value]
            if probability <= 0.0:
                continue
            next_low = low + (1 if value == 11 else value)
            next_ace = ace or value == 11
            if pair == 11:
                result = self.stand(next_low, next_ace)
            else:
                result = max(
                    self.best(next_low, next_ace),
                    self.double(next_low, next_ace),
                )
            ev += probability * result
        return 2.0 * ev


def _action_evs(hand, up, probabilities, can_double, can_split):
    """Aprēķina STAND, HIT, DOUBLE un SPLIT EV pašreizējai rokai."""
    tables = _Tables(_dealer_dist(up, probabilities), probabilities)
    low, ace = _hand_state(hand)
    evs = {"STAND": tables.stand(low, ace)}
    if _total(low, ace) < 21:
        evs["HIT"] = tables.hit(low, ace)
    if can_double and len(hand) == 2:
        evs["DOUBLE"] = tables.double(low, ace)
    if can_split and len(hand) == 2:
        first, second = _card_value(hand[0]), _card_value(hand[1])
        if first == second:
            evs["SPLIT"] = tables.split(first)
    return evs


def _round_edge(probabilities):
    total = 0.0
    for up in VALUES:
        up_probability = probabilities[up]
        if up_probability <= 0.0:
            continue
        dealer_dist = _dealer_dist(up, probabilities)
        tables = _Tables(dealer_dist, probabilities)
        split_cache = {}
        ev_up = 0.0
        for index, first in enumerate(VALUES):
            first_probability = probabilities[first]
            if first_probability <= 0.0:
                continue
            for second in VALUES[index:]:
                second_probability = probabilities[second]
                if second_probability <= 0.0:
                    continue
                probability = (
                    first_probability
                    * second_probability
                    * (1 if first == second else 2)
                )
                if (first == 11 and second == 10) or (
                    first == 10 and second == 11
                ):
                    ev = 1.5 * (1.0 - dealer_dist[BJ])
                else:
                    low = (
                        (1 if first == 11 else first)
                        + (1 if second == 11 else second)
                    )
                    ace = first == 11 or second == 11
                    ev = max(
                        tables.best(low, ace),
                        tables.double(low, ace),
                    )
                    if first == second:
                        if first not in split_cache:
                            split_cache[first] = tables.split(first)
                        ev = max(ev, split_cache[first])
                ev_up += probability * ev
        total += up_probability * ev_up
    return total


def place_bet(bankroll, history, decks_remaining):
    """Atgriež minimālo likmi, lai saglabātu žetonus."""
    max_allowed = max(MIN_BET, min(MAX_BET, int(bankroll)))
    return int(max(MIN_BET, min(max_allowed, MIN_BET)))


def decide_action(hand, dealer_upcard, history, can_double, can_split):
    """Izvēlas darbību ar augstāko EV, izmantojot pašreizējo kurpes sastāvu."""
    try:
        probabilities = _remaining_probs(history)
        evs = _action_evs(
            hand,
            _card_value(dealer_upcard),
            probabilities,
            can_double,
            can_split,
        )
        order = ("STAND", "HIT", "DOUBLE", "SPLIT")
        best = "STAND"
        best_ev = evs["STAND"]
        for action in order[1:]:
            if action in evs and evs[action] > best_ev + 1e-12:
                best, best_ev = action, evs[action]
        return best
    except Exception:
        return _fallback_action(hand, dealer_upcard, can_double)


def _fallback_action(hand, dealer_upcard, can_double):
    low, ace = _hand_state(hand)
    total = _total(low, ace)
    dealer = _card_value(dealer_upcard)
    soft = ace and low + 10 <= 21
    if soft:
        if total >= 19:
            return "STAND"
        if total == 18:
            if can_double and 3 <= dealer <= 6:
                return "DOUBLE"
            return "STAND" if dealer in {2, 7, 8} else "HIT"
        return "HIT"
    if total >= 17:
        return "STAND"
    if 13 <= total <= 16:
        return "STAND" if dealer <= 6 else "HIT"
    if total == 12:
        return "STAND" if 4 <= dealer <= 6 else "HIT"
    if total == 11 and can_double:
        return "DOUBLE"
    if total == 10 and can_double and dealer <= 9:
        return "DOUBLE"
    if total == 9 and can_double and 3 <= dealer <= 6:
        return "DOUBLE"
    return "HIT"


def hand_value(cards):
    total = sum(cards)
    aces = cards.count(11)
    while total > 21 and aces:
        total -= 10
        aces -= 1
    return total, aces > 0 and total <= 21


def blackjack_strategy(player, dealer, can_double=False, can_split=False):
    if not player:
        return Decision("STAND", "Empty hand")
    total, soft = hand_value(player)
    if total >= 21:
        return Decision("STAND", "Blackjack or 21")
    if can_split and len(player) == 2 and player[0] == player[1]:
        pair = player[0]
        if pair in {8, 11}:
            return Decision("SPLIT", "Always split")
        if pair == 9 and dealer in {2, 3, 4, 5, 6, 8, 9}:
            return Decision("SPLIT", "Split nines")
        if pair == 7 and 2 <= dealer <= 7:
            return Decision("SPLIT", "Split sevens")
        if pair == 6 and 2 <= dealer <= 6:
            return Decision("SPLIT", "Split sixes")
        if pair == 4 and dealer in {5, 6}:
            return Decision("SPLIT", "Split fours")
        if pair in {2, 3} and 2 <= dealer <= 7:
            return Decision("SPLIT", "Split small pairs")
    if soft:
        if total >= 19:
            return Decision("STAND", "Strong soft hand")
        if total == 18:
            if can_double and 3 <= dealer <= 6:
                return Decision("DOUBLE", "Double soft 18")
            return Decision("STAND", "Stand soft 18") if dealer in {2, 7, 8} else Decision("HIT", "Hit soft 18")
        if total == 17:
            return Decision("DOUBLE", "Double soft 17") if can_double and 3 <= dealer <= 6 else Decision("HIT", "Hit soft 17")
        if total in {15, 16}:
            return Decision("DOUBLE", "Double soft hand") if can_double and 4 <= dealer <= 6 else Decision("HIT", "Hit soft hand")
        if total in {13, 14}:
            return Decision("DOUBLE", "Double soft hand") if can_double and 5 <= dealer <= 6 else Decision("HIT", "Hit soft hand")
        return Decision("HIT", "Low soft hand")
    if total >= 17:
        return Decision("STAND", "Strong hard hand")
    if 13 <= total <= 16:
        return Decision("STAND", "Dealer weak") if dealer <= 6 else Decision("HIT", "Dealer strong")
    if total == 12:
        return Decision("STAND", "Stand 12") if 4 <= dealer <= 6 else Decision("HIT", "Hit 12")
    if total == 11:
        return Decision("DOUBLE", "Double 11") if can_double else Decision("HIT", "Hit 11")
    if total == 10:
        return Decision("DOUBLE", "Double 10") if can_double and dealer <= 9 else Decision("HIT", "Hit 10")
    if total == 9:
        return Decision("DOUBLE", "Double 9") if can_double and 3 <= dealer <= 6 else Decision("HIT", "Hit 9")
    return Decision("HIT", "Low hard hand")
