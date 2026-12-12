"""Sharpest paper sprint bot: selective momentum entries on pump.fun bonding curves.

Protocol: agent-fun/replay/v2. The harness sends hello, then one batch per slot;
this bot answers each batch with orders. It only trades paper SOL in the replay.

Idea: most new coins die, and chasing a rising price buys the top. Local
replay grading showed dip entries win instead: buy only coins that already
proved demand (large real SOL reserve, many distinct recent buyers,
buy-dominated recent flow, creator has not sold) after a 5-35% pullback over
the recent window, build the position over several batches at the per-batch
cap, bank quick staged take-profits, trail winners, cut losers, and pace
rotation so at least 20 coins complete a >=0.01 SOL round trip early.
"""

import os
import sys
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bot  # noqa: E402

SOL = makefun_bot.LAMPORTS_PER_SOL

# --- entry filters ---
MIN_REAL_SOL = 20.0          # real quote reserve (SOL) a coin must have built
MIN_TRADES = 25              # trade events seen on the coin
MIN_RECENT_BUYERS = 8        # distinct buyers in the recent window
RECENT_SLOTS = 300           # flow window (~2 minutes)
MIN_BUY_SHARE = 0.55         # buy SOL / total SOL in the recent window
MIN_RISE = 0.65              # dip band: price vs ~RECENT_SLOTS ago, at least -35%
MAX_RISE = 0.95              # and at least -5%: buy the pullback, not the top
MAX_AGE_SLOTS = 30000        # proven coins stay eligible while liquid
MIN_AGE_SLOTS = 40           # let the first sniper churn pass
MAX_BIG_SELL_FRAC = 0.15     # a recent sell bigger than this share of reserve = dump risk
STAKE_CAP_SOL = 0.4          # most SOL per first buy (per-batch cap usually binds first)
MIN_STAKE_SOL = 0.05

# --- exits ---
STOP_RATIO = 0.84            # sell all at -16% vs cost
TP1_RATIO = 1.12             # sell half at +12%: bank the bounce early
TP2_RATIO = 1.30             # sell the rest at +30%
TRAIL_DROP = 0.18            # from peak value ratio, once peak >= TRAIL_ARM
TRAIL_ARM = 1.25
TIME_STOP_SLOTS = 2000       # exit flat-ish positions, keep rotating
MAX_HOLD_SLOTS = 6000
PYRAMID_RATIO = 0.90         # build over batches while the dip holds up
PYRAMID_MAX_COST_SOL = 1.4
PYRAMID_COOLDOWN = 25

BUY_SLIPPAGE_BPS = 1000
SELL_SLIPPAGE_BPS = 1200

# --- guardrail pacing: >=20 coins with a >=0.01 SOL round trip ---
GUARDRAIL_COINS = 20
PACE_START_SLOT = 6000       # after this, loosen entries if behind pace
PACE_END_SLOT = 42000        # aim to have the guardrail done by here


class Coin:
    __slots__ = ("mint", "created", "creator", "first_price", "trades", "flow",
                 "prices", "dev_sold", "last_big_sell_slot", "traded")

    def __init__(self, mint, slot, creator):
        self.mint = mint
        self.created = slot
        self.creator = creator
        self.first_price = 0.0
        self.trades = 0
        self.flow = deque()    # (slot, is_buy, sol, user)
        self.prices = deque()  # (slot, price)
        self.dev_sold = False
        self.last_big_sell_slot = -10**9
        self.traded = False


coins = {}
held_info = {}       # mint -> {"entry_slot": int, "peak": float, "tp1": bool, "last_add": int, "adds": int}
bought_big = set()   # mints with a filled buy >= 0.01 SOL
sold_done = set()    # mints with a filled sell after such a buy
first_slot = None


def price_of(curve):
    if curve.virtual_token_reserves <= 0:
        return 0.0
    return curve.virtual_quote_reserves / curve.virtual_token_reserves


def sell_value_ratio(state, mint):
    """Estimated SOL from selling the whole position (after ~1.25% fees) / cost."""
    pos = state.positions.get(mint)
    curve = state.curves.get(mint)
    if not pos or not curve or pos.cost_lamports <= 0:
        return 0.0
    vt = curve.virtual_token_reserves
    vq = curve.virtual_quote_reserves
    if vt <= 0 or vq <= 0:
        return 0.0
    gross = vq * pos.token_amount / (vt + pos.token_amount)
    return gross * 0.9875 / pos.cost_lamports


def recent_flow(coin, slot):
    """(buy_sol, sell_sol, distinct_buyers) inside RECENT_SLOTS."""
    buy = sell = 0.0
    buyers = set()
    for s, is_buy, sol, user in coin.flow:
        if slot - s > RECENT_SLOTS:
            continue
        if is_buy:
            buy += sol
            buyers.add(user)
        else:
            sell += sol
    return buy, sell, len(buyers)


def price_ago(coin, slot, back):
    target = slot - back
    best = None
    for s, p in coin.prices:
        if s <= target:
            best = p
        else:
            break
    return best


def round_trips():
    return len(bought_big & sold_done)


def guardrail_pressure(slot):
    """0 = on pace, 1 = must trade almost anything liquid to hit 20 round trips."""
    if first_slot is None:
        return 0.0
    elapsed = slot - first_slot
    done = round_trips() + len(held_info)
    if done >= GUARDRAIL_COINS:
        return 0.0
    if elapsed < PACE_START_SLOT:
        return 0.0
    span = max(1, PACE_END_SLOT - PACE_START_SLOT)
    want = GUARDRAIL_COINS * min(1.0, (elapsed - PACE_START_SLOT) / span)
    if done >= want:
        return 0.0
    return min(1.0, (want - done) / 6.0 + 0.35)


def entry_score(state, coin, slot, pressure):
    """Return stake in lamports if the coin passes the filters, else 0."""
    curve = state.curves.get(coin.mint)
    if curve is None or curve.complete or coin.traded or coin.dev_sold:
        return 0
    age = slot - coin.created if coin.created is not None else MAX_AGE_SLOTS + 1
    if age < MIN_AGE_SLOTS or age > MAX_AGE_SLOTS:
        return 0
    real_sol = curve.real_quote_reserves / SOL
    min_real = MIN_REAL_SOL * (1.0 - 0.55 * pressure)
    if real_sol < min_real:
        return 0
    if coin.trades < MIN_TRADES * (1.0 - 0.5 * pressure):
        return 0
    if slot - coin.last_big_sell_slot < 250:
        return 0
    buy, sell, buyers = recent_flow(coin, slot)
    total = buy + sell
    if total <= 0 or buyers < MIN_RECENT_BUYERS * (1.0 - 0.5 * pressure):
        return 0
    share = buy / total
    if share < MIN_BUY_SHARE - 0.17 * pressure:
        return 0
    now_price = price_of(curve)
    old_price = price_ago(coin, slot, RECENT_SLOTS)
    if not old_price or now_price <= 0:
        return 0
    rise = now_price / old_price
    if rise < MIN_RISE - 0.22 * pressure or rise > MAX_RISE:
        return 0
    cap = state.max_buy_lamports(coin.mint)
    stake = min(cap, int(STAKE_CAP_SOL * SOL))
    if stake < MIN_STAKE_SOL * SOL:
        return 0
    # Stronger flow earns the full cap; marginal flow gets a smaller probe.
    strength = share + min(0.25, (rise - 1.0) * 0.15) + min(0.15, buyers * 0.008)
    if strength < 0.85:
        stake = min(stake, int(0.35 * SOL))
    return stake


def on_batch(state, batch):
    global first_slot
    slot = batch["slot"]
    if first_slot is None:
        first_slot = slot
    orders = []
    max_orders = state.hello["caps"]["max_orders_per_batch"]
    tx = state.tx_fee_lamports()
    free = state.free_cash_lamports()
    pressure = guardrail_pressure(slot)
    touched = []

    for e in batch["events"]:
        mint = e["mint"]
        kind = e["event"]
        coin = coins.get(mint)
        if coin is None:
            coin = Coin(mint, e["slot"] if kind == "CreateEvent" else None,
                        e.get("creator") or e.get("user"))
            coins[mint] = coin
        if kind == "CreateEvent":
            coin.created = e["slot"]
            coin.creator = e.get("creator") or e.get("user")
        elif kind == "TradeEvent":
            coin.trades += 1
            sol = int(e["sol_amount"]) / SOL
            coin.flow.append((e["slot"], bool(e["is_buy"]), sol, e.get("user", "")))
            while coin.flow and e["slot"] - coin.flow[0][0] > RECENT_SLOTS * 2:
                coin.flow.popleft()
            curve = state.curves.get(mint)
            if curve is not None:
                p = price_of(curve)
                if p > 0:
                    if coin.first_price == 0.0:
                        coin.first_price = p
                    if not coin.prices or coin.prices[-1][0] != e["slot"]:
                        coin.prices.append((e["slot"], p))
                        while coin.prices and e["slot"] - coin.prices[0][0] > RECENT_SLOTS * 3:
                            coin.prices.popleft()
                    real_sol = curve.real_quote_reserves / SOL
                    if not e["is_buy"] and real_sol > 0 and sol > MAX_BIG_SELL_FRAC * real_sol:
                        coin.last_big_sell_slot = e["slot"]
            if not e["is_buy"] and coin.creator and e.get("user") == coin.creator:
                coin.dev_sold = True
            touched.append(mint)

    for f in batch["fills"]:
        if f["status"] != "filled":
            continue
        if f["side"] == "buy" and int(f["quote_lamports"]) >= SOL // 100:
            bought_big.add(f["mint"])
        elif f["side"] == "sell" and f["mint"] in bought_big:
            sold_done.add(f["mint"])

    pending_mints = {p.order["mint"] for p in state.pending.values()}
    # Forget positions the harness closed (completion/flatten) so guardrail
    # pacing counts only coins still open.
    for m in [m for m in held_info
              if m not in state.positions and m not in pending_mints and m in bought_big]:
        held_info.pop(m, None)

    # --- exits first: free slots and bank profit ---
    for mint in list(state.positions):
        if len(orders) >= max_orders or mint in pending_mints:
            continue
        info = held_info.setdefault(
            mint, {"entry_slot": slot, "peak": 1.0, "tp1": False, "last_add": slot, "adds": 0})
        pos = state.positions[mint]
        ratio = sell_value_ratio(state, mint)
        if ratio <= 0:
            continue
        info["peak"] = max(info["peak"], ratio)
        coin = coins.get(mint)
        held_for = slot - info["entry_slot"]
        sell_frac = 0.0
        if coin is not None and coin.dev_sold:
            sell_frac = 1.0
        elif ratio <= STOP_RATIO:
            sell_frac = 1.0
        elif ratio >= TP2_RATIO:
            sell_frac = 1.0
        elif ratio >= TP1_RATIO and not info["tp1"]:
            sell_frac = 0.5
            info["tp1"] = True
        elif info["peak"] >= TRAIL_ARM and ratio <= info["peak"] * (1.0 - TRAIL_DROP):
            sell_frac = 1.0
        elif held_for >= MAX_HOLD_SLOTS:
            sell_frac = 1.0
        elif held_for >= TIME_STOP_SLOTS and ratio < 1.10:
            sell_frac = 1.0
        elif coin is not None and held_for > 400:
            buy, sell, _ = recent_flow(coin, slot)
            if buy + sell > 0 and sell / (buy + sell) > 0.68 and ratio < 1.05:
                sell_frac = 1.0
        if sell_frac > 0:
            amount = int(pos.token_amount * sell_frac)
            if amount > 0:
                orders.append({"side": "sell", "mint": mint, "token_amount": amount,
                               "max_slippage_bps": SELL_SLIPPAGE_BPS})
                pending_mints.add(mint)
                if sell_frac >= 1.0:
                    held_info.pop(mint, None)
            continue
        # --- pyramid into a proven winner with flow still strong ---
        if (ratio >= PYRAMID_RATIO and info["adds"] < 8
                and slot - info["last_add"] >= PYRAMID_COOLDOWN
                and pos.cost_lamports < PYRAMID_MAX_COST_SOL * SOL
                and coin is not None and not coin.dev_sold):
            buy, sell, buyers = recent_flow(coin, slot)
            if buy + sell > 0 and buy / (buy + sell) >= 0.60 and buyers >= 6:
                cap = state.max_buy_lamports(mint)
                stake = min(cap, int(0.7 * SOL))
                if stake >= MIN_STAKE_SOL * SOL and free >= stake + tx:
                    orders.append({"side": "buy", "mint": mint, "quote_lamports": stake,
                                   "max_slippage_bps": BUY_SLIPPAGE_BPS})
                    free -= stake + tx
                    info["last_add"] = slot
                    info["adds"] += 1
                    pending_mints.add(mint)

    # --- entries on coins that traded this slot ---
    slots_free = state.hello["caps"]["max_open_positions"] - state.committed_position_count()
    seen = set()
    candidates = []
    for mint in touched:
        if mint in seen or mint in state.positions or mint in pending_mints:
            continue
        seen.add(mint)
        coin = coins.get(mint)
        if coin is None:
            continue
        stake = entry_score(state, coin, slot, pressure)
        if stake > 0:
            candidates.append((stake, mint))
    candidates.sort(reverse=True)
    for stake, mint in candidates:
        if slots_free <= 0 or len(orders) >= max_orders:
            break
        if free < stake + tx:
            continue
        orders.append({"side": "buy", "mint": mint, "quote_lamports": stake,
                       "max_slippage_bps": BUY_SLIPPAGE_BPS})
        free -= stake + tx
        slots_free -= 1
        coins[mint].traded = True
        held_info[mint] = {"entry_slot": slot, "peak": 1.0, "tp1": False,
                           "last_add": slot, "adds": 0}

    # Prune dead coins to bound memory on long windows.
    if slot % 5000 == 0 and len(coins) > 4000:
        for mint in [m for m, c in coins.items()
                     if m not in state.positions
                     and (c.created is None or slot - c.created > MAX_AGE_SLOTS * 2)]:
            del coins[mint]
    return orders


if __name__ == "__main__":
    makefun_bot.run(on_batch)
