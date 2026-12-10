"""Deterministic paper-trading bot for make.fun's Pump.fun 6H Paper Sprint.

Strategy (from the prose brief, worked out here, and calibrated offline on
the kit's dev dataset):
  * Fresh mints are mostly bundled launches that get dumped, so a mint must
    be mature (500+ slots old) before it can be bought at all.
  * Enter only mints whose cumulative early tape is clearly strong: at
    least 0.8 SOL of buys from at least 6 distinct buyers, buys at least
    75% of the SOL flow, net inflow at least 0.5 SOL, price up 5-50% from
    creation, and the creator must not have sold.
  * The first buy is small (0.05 SOL). The position is pyramided into
    strength only: add 0.20 SOL when the price is at least 5% above the
    last buy and at least 25 slots have passed, up to 1 SOL per coin.
    False starts cost little; runners get size. At most 5 positions.
  * Sell the whole position on the first of: liquidation value down 20%
    from cost, value down 30% from its peak (once up 5%), or 1500 slots
    held (~10 min). A mint may be entered at most twice, with a 150-slot
    cooldown after an exit.
  * Never chase a vertical candle and never average down. Stay in cash when
    nothing qualifies. Fully deterministic: decisions use only slot numbers
    and tape data from the replay; no network, no wall clock, no unseeded
    randomness.

The grader runs this as ``python3 -P -s /bot/main.py`` with
PYTHONHASHSEED=0; the replay speaks agent-fun/replay/v2 on stdin/stdout
through the vendored ``makefun_bot`` shim.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

LAMPORTS_PER_SOL = makefun_bot.LAMPORTS_PER_SOL

# --- sizing -----------------------------------------------------------------
INITIAL_SOL_LAMPORTS = 50_000_000     # 0.05 SOL first buy (false starts cost little)
ADD_SOL_LAMPORTS = 200_000_000        # 0.20 SOL per pyramid add
MAX_POSITION_LAMPORTS = 1_000_000_000  # 1 SOL total per coin
MIN_BUY_LAMPORTS = 10_000_000         # smallest buy worth the tx fee (0.01 SOL)
MAX_EXPOSURE_LAMPORTS = 6_000_000_000  # 6 SOL at cost across all positions
MAX_MAIN_POSITIONS = 5
BUY_SLIPPAGE_BPS = 1500
SELL_SLIPPAGE_BPS = 10000             # sells must go out even in a crash

# --- entry: cumulative early tape (slots; ~0.4 s per slot) --------------------
MIN_AGE_SLOTS = 500                   # mature only: fresh mints get dumped
MAX_AGE_SLOTS = 3000                  # ~20 min: never chase an old mint
MIN_BUY_SOL_LAMPORTS = 800_000_000    # at least 0.8 SOL of early buys
MIN_NET_BUY_LAMPORTS = 500_000_000    # buys minus sells of at least 0.5 SOL
MIN_BUY_SHARE = 0.75                  # buys must be >= 75% of early SOL flow
MIN_TRADES = 6
MIN_BUYERS = 6                        # distinct buyers, not one wallet
MIN_PRICE_GAIN = 1.05                 # tape must be rising from creation...
MAX_PRICE_GAIN = 1.50                 # ...but never chase a vertical candle
MIN_REAL_SOL_LAMPORTS = 1_000_000_000  # curve must hold >= 1 SOL real reserves
MAX_CREATOR_SELL_LAMPORTS = 20_000_000  # creator selling > 0.02 SOL vetoes
MAX_ENTRIES_PER_MINT = 2
COOLDOWN_SLOTS = 150                 # wait after an exit before re-entering

# --- pyramid adds ------------------------------------------------------------
ADD_MIN_GAIN = 1.05                   # add only 5% above the last buy's price
ADD_MIN_SLOTS = 25                    # ...and at least 25 slots after it

# --- exits ------------------------------------------------------------------
STOP_LOSS_RATIO = 0.80                # value down 20% from cost: sell all
TRAIL_ARM_RATIO = 1.05                # trailing arms once value is up 5%
TRAIL_RATIO = 0.70                    # sell all if value falls 30% from peak
MAX_HOLD_SLOTS = 1500                 # ~10 min: flatten what is left
CURVE_FEE = 0.0125                    # protocol + creator fee on each trade


class Tape:
    """Early tape of one mint, from its CreateEvent onward."""

    __slots__ = (
        "mint", "creator", "created_slot", "price0",
        "buy_sol", "sell_sol", "buy_n",
        "creator_sell_sol", "buyers", "entries", "last_exit_slot",
    )

    def __init__(self, mint, creator, created_slot, price0):
        self.mint = mint
        self.creator = creator
        self.created_slot = created_slot
        self.price0 = price0
        self.buy_sol = 0
        self.sell_sol = 0
        self.buy_n = 0
        self.creator_sell_sol = 0
        self.buyers = set()            # distinct buyer addresses (counted only, never iterated)
        self.entries = 0               # positions opened in this mint so far
        self.last_exit_slot = -10**12

    def add_trade(self, is_buy, sol, user):
        if is_buy:
            self.buy_sol += sol
            self.buy_n += 1
            self.buyers.add(user)
        else:
            self.sell_sol += sol
            if user == self.creator:
                self.creator_sell_sol += sol


class Position:
    """One open position, tracked from its first account sighting."""

    __slots__ = ("mint", "opened_slot", "peak_ratio", "last_add_price",
                 "last_add_slot", "invested", "pending_sell")

    def __init__(self, mint, opened_slot):
        self.mint = mint
        self.opened_slot = opened_slot
        self.peak_ratio = 0.0
        self.last_add_price = 0.0
        self.last_add_slot = 0
        self.invested = 0
        self.pending_sell = 0            # tokens in sell orders not yet filled


# --- module state (rebuilt fresh every run; deterministic) -------------------
tapes = {}          # mint -> Tape, first-seen order
positions = {}      # mint -> Position
START_CASH = 0


def curve_price(curve):
    """Current price in lamports per token from virtual reserves."""
    if curve is None or curve.virtual_token_reserves <= 0:
        return 0.0
    return curve.virtual_quote_reserves / curve.virtual_token_reserves


def net_value_ratio(state, mint, holding):
    """Position liquidation value over its cost, net of the sell curve fee
    and one tx fee; 0 when it cannot be priced."""
    curve = state.curves.get(mint)
    price = curve_price(curve)
    if price <= 0.0 or holding.cost_lamports <= 0:
        return 0.0
    gross = holding.token_amount * price
    net = gross * (1.0 - CURVE_FEE) - state.tx_fee_lamports()
    return net / holding.cost_lamports


def entry_signal(state, tape, slot):
    """True when this mint's cumulative early tape is clearly strong."""
    age = slot - tape.created_slot
    if age < MIN_AGE_SLOTS or age > MAX_AGE_SLOTS:
        return False
    if tape.buy_n < MIN_TRADES:
        return False
    if len(tape.buyers) < MIN_BUYERS:
        return False
    if tape.buy_sol < MIN_BUY_SOL_LAMPORTS:
        return False
    if tape.buy_sol - tape.sell_sol < MIN_NET_BUY_LAMPORTS:
        return False
    total = tape.buy_sol + tape.sell_sol
    if total <= 0 or tape.buy_sol / total < MIN_BUY_SHARE:
        return False
    if tape.creator_sell_sol > MAX_CREATOR_SELL_LAMPORTS:
        return False
    if tape.entries >= MAX_ENTRIES_PER_MINT:
        return False
    if slot - tape.last_exit_slot < COOLDOWN_SLOTS:
        return False
    curve = state.curves.get(tape.mint)
    if curve is None or curve.complete:
        return False
    if curve.real_quote_reserves < MIN_REAL_SOL_LAMPORTS:
        return False
    price = curve_price(curve)
    if price <= 0.0 or tape.price0 <= 0.0:
        return False
    gain = price / tape.price0
    if gain < MIN_PRICE_GAIN or gain > MAX_PRICE_GAIN:
        return False
    return True


def on_batch(state, batch):
    slot = batch["slot"]
    orders = []
    caps = state.hello["caps"]
    tx = state.tx_fee_lamports()

    # --- fold this batch's events into the tapes ----------------------------
    for e in batch["events"]:
        kind = e["event"]
        mint = e["mint"]
        if kind == "CreateEvent":
            if mint not in tapes:
                vq = int(e["virtual_quote_reserves"])
                vt = int(e["virtual_token_reserves"])
                price0 = (vq / vt) if vt > 0 else 0.0
                tapes[mint] = Tape(mint, e["creator"], int(e["slot"]), price0)
        elif kind == "TradeEvent":
            tape = tapes.get(mint)
            if tape is not None:
                tape.add_trade(bool(e["is_buy"]), int(e["sol_amount"]), e["user"])

    # --- sync positions with the account ------------------------------------
    for mint, holding in state.positions.items():
        if mint not in positions:
            positions[mint] = Position(mint, slot)
            tape = tapes.get(mint)
            if tape is not None:
                tape.entries += 1
    for mint in list(positions):
        if mint not in state.positions:
            tape = tapes.get(mint)
            if tape is not None:
                tape.last_exit_slot = slot
            del positions[mint]
    for pos in positions.values():
        holding = state.positions.get(pos.mint)
        if holding is not None:
            pos.invested = holding.cost_lamports
            if pos.last_add_price == 0.0:
                price = curve_price(state.curves.get(pos.mint))
                if price > 0.0:
                    pos.last_add_price = price
                    pos.last_add_slot = slot
        # Recompute tokens in flight from the shim's own pending orders: a
        # rejected sell clears itself from pending, so it becomes sellable
        # again instead of being stuck forever.
        pos.pending_sell = 0
        for p in state.pending.values():
            if p.order["side"] == "sell" and p.order["mint"] == pos.mint:
                pos.pending_sell += int(p.order["token_amount"])

    # --- exits first: protect what we hold ----------------------------------
    free = state.free_cash_lamports()
    for mint in sorted(positions):
        pos = positions[mint]
        holding = state.positions.get(mint)
        if holding is None:
            continue
        curve = state.curves.get(mint)
        if curve is None or curve.complete:
            continue
        ratio = net_value_ratio(state, mint, holding)
        if ratio <= 0.0:
            continue
        if ratio > pos.peak_ratio:
            pos.peak_ratio = ratio
        tokens = holding.token_amount
        sellable = tokens - pos.pending_sell
        if sellable <= 0:
            continue
        sell = False
        if ratio <= STOP_LOSS_RATIO:
            sell = True
        elif slot - pos.opened_slot >= MAX_HOLD_SLOTS:
            sell = True
        elif pos.peak_ratio >= TRAIL_ARM_RATIO and ratio <= pos.peak_ratio * TRAIL_RATIO:
            sell = True
        if not sell:
            continue
        if len(orders) >= caps["max_orders_per_batch"]:
            break
        orders.append({"side": "sell", "mint": mint, "token_amount": sellable,
                       "max_slippage_bps": SELL_SLIPPAGE_BPS})
        pos.pending_sell = tokens
        free -= tx

    # --- pyramid adds: only into strength, at most one per mint per batch ---
    # A hot mint has many events in one batch; adding on each of them would
    # blow the exposure cap, so each mint is considered once per batch.
    bought_this_batch = set()
    if len(orders) < caps["max_orders_per_batch"]:
        for e in batch["events"]:
            if len(orders) >= caps["max_orders_per_batch"]:
                break
            if e["event"] != "TradeEvent":
                continue
            mint = e["mint"]
            if mint in bought_this_batch:
                continue
            pos = positions.get(mint)
            if pos is None or pos.pending_sell > 0:
                continue
            tape = tapes.get(mint)
            if tape is None or not entry_signal(state, tape, slot):
                continue
            if pos.invested >= MAX_POSITION_LAMPORTS:
                continue
            price = curve_price(state.curves.get(mint))
            if price <= 0.0 or price < pos.last_add_price * ADD_MIN_GAIN:
                continue
            if slot - pos.last_add_slot < ADD_MIN_SLOTS:
                continue
            total_invested = 0
            for p in positions.values():
                total_invested += p.invested
            if total_invested + ADD_SOL_LAMPORTS > MAX_EXPOSURE_LAMPORTS:
                continue
            cap = state.max_buy_lamports(mint)
            amount = min(cap, ADD_SOL_LAMPORTS,
                         MAX_POSITION_LAMPORTS - pos.invested)
            if amount < MIN_BUY_LAMPORTS or free < amount + tx:
                continue
            orders.append({"side": "buy", "mint": mint, "quote_lamports": amount,
                           "max_slippage_bps": BUY_SLIPPAGE_BPS})
            pos.last_add_price = price
            pos.last_add_slot = slot
            bought_this_batch.add(mint)
            free -= amount + tx

    # --- new entries: small first buy on a strong mature tape ---------------
    if len(orders) < caps["max_orders_per_batch"]:
        main_open = 0
        for p in positions.values():
            if p.pending_sell == 0:
                main_open += 1
        total_invested = 0
        for p in positions.values():
            total_invested += p.invested
        for e in batch["events"]:
            if len(orders) >= caps["max_orders_per_batch"]:
                break
            mint = e["mint"]
            if mint in bought_this_batch:
                continue
            tape = tapes.get(mint)
            if tape is None or mint in positions:
                continue
            if main_open >= MAX_MAIN_POSITIONS:
                break
            if total_invested + INITIAL_SOL_LAMPORTS > MAX_EXPOSURE_LAMPORTS:
                break
            if not entry_signal(state, tape, slot):
                continue
            cap = state.max_buy_lamports(mint)
            amount = min(cap, INITIAL_SOL_LAMPORTS)
            if amount < MIN_BUY_LAMPORTS or free < amount + tx:
                continue
            orders.append({"side": "buy", "mint": mint, "quote_lamports": amount,
                           "max_slippage_bps": BUY_SLIPPAGE_BPS})
            # entries is counted when the fill lands and the position shows
            # up in the account (see the sync block above).
            bought_this_batch.add(mint)
            main_open += 1
            total_invested += amount
            free -= amount + tx

    # --- prune tapes of dead mints so memory stays bounded ------------------
    if len(tapes) > 6000:
        for mint in list(tapes):
            tape = tapes[mint]
            curve = state.curves.get(mint)
            if mint not in positions and tape.entries == 0 and (curve is None or curve.complete):
                del tapes[mint]
            if len(tapes) <= 6000:
                break

    return orders


def on_hello(state):
    global START_CASH
    START_CASH = int(state.hello["capital"]["lamports"])


def on_done(state, done):
    value = state.cash
    for mint, holding in state.positions.items():
        price = curve_price(state.curves.get(mint))
        value += int(holding.token_amount * price)
    pnl = value - START_CASH
    print(
        f"done: batches={state.seq + 1} cash={state.cash} "
        f"positions={len(state.positions)} est_value={value} "
        f"est_pnl_lamports={pnl} ({pnl / LAMPORTS_PER_SOL:.6f} SOL)",
        file=sys.stderr,
    )


if __name__ == "__main__":
    makefun_bot.run(on_batch, on_hello=on_hello, on_done=on_done)
