"""Selective pump.fun momentum scalper for the agent-fun/replay/v2 harness.

hello -> batch (events, marks, fills, account) -> orders, one reply per batch,
decided on the batch slot and filled after the harness latency. Every order is
paper SOL; nothing here touches a network or a real wallet.

Why this shape (net PnL after fees is the only score, and a paid place needs
PnL > 0 plus a round trip of >= 0.01 SOL on >= 20 coins, max drawdown <= 50%):

* Fees are ~1.25% a side plus a fixed tx fee, so a round trip must clear
  roughly 2.7% before it earns anything. Churn is taxed; only trades with a
  plausible multi-percent continuation are worth sending.
* The size cap is 1% of a curve's real SOL reserves, so order size is set by
  the coin, not by our 10 SOL: a young coin allows only a few hundredths of a
  SOL, a coin with 40 SOL of real reserves allows ~0.4 SOL. We therefore size
  at (just under) the cap and recycle the 5 position slots quickly instead of
  holding a few small positions for a long time.
* Most new mints die within minutes. We never buy the launch candle: a coin
  must first survive ~40 s, gather several distinct buyers, and show net buy
  flow that is large relative to its reserves, with price momentum that is
  strong but not already parabolic. One whale or one bundled wallet pushing
  price alone is rejected (largest-buyer share cap).
* Two regimes only: young traction (about 40 s to 3 min old) and old-coin
  revival (survived > ~50 min and drawing fresh broad inflow). The middle
  ages, where the first pump is usually being sold into, are skipped.
  Price must also still be rising over the last ~10 s at entry: buying a
  coin whose 30 s momentum is already rolling over pays fees for the top.
* Exits are asymmetric: a hard stop near -5%, a trailing lock once a trade is
  up double digits, a flow-reversal exit, and time/stale exits so a dead coin
  frees its slot. Winners may run; losers are cut before the usual collapse.
* Guardrails are managed explicitly: distinct bought coins are counted from
  fills, and if the 20-coin bar is at risk late in the window the entry filter
  loosens for small qualification trades. An equity brake halves size, then
  stops new risk, well before the 50% drawdown limit could bind.
"""

import os
import sys
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

SOL = makefun_bot.LAMPORTS_PER_SOL

# --- entry filter -----------------------------------------------------------
MIN_REAL_SOL = 4.5          # below this the 1% cap makes size (and edge) tiny
MAX_REAL_SOL = 72.0         # near graduation the curve is crowded and jumpy
YOUNG_MIN_AGE = 100         # slots (~40 s): skip the launch/sniper candle
YOUNG_MAX_AGE = 450        # slots (~10 min)
OLD_MIN_AGE = 7500          # slots (~50 min): revival regime
MOM_MIN = 0.04              # price change over the last 75 slots (~30 s)
MOM_MAX = 0.65              # above this we would be chasing a parabola
FLOW_MIN_SOL = 0.8          # net buy flow over 75 slots, absolute floor
FLOW_MIN_FRAC = 0.055       # ... and at least this fraction of real reserves
MIN_BUYERS = 4              # distinct buyers in the flow window
MAX_BIG_BUYER_SHARE = 0.50  # one wallet may not be most of the inflow
MAX_SELL_SHARE = 0.45       # sell flow vs buy flow in the window
MAX_DRAWDOWN_FROM_PEAK = -0.15
COOLDOWN_SLOTS = 900        # after an exit, leave the coin alone a while
MAX_ENTRIES_PER_MINT = 1
SIZE_CAP_FRACTION = 0.95    # of the harness cap, so a reserve dip in the
                            # latency window does not get the order rejected
MAX_ORDER_SOL = 0.65
BUY_SLIPPAGE_BPS = 1200
SELL_SLIPPAGE_BPS = 4000    # exits must fill; a rejected sell is far worse

# --- exits ------------------------------------------------------------------
STOP_LOSS = -0.05
TRAIL_ARM = 0.08           # trailing lock arms once up this much
TRAIL_GIVEBACK = 0.04      # exit if price falls this far below its peak
TAKE_PROFIT = 0.12         # bank a very large move outright
FLOW_EXIT_FRAC = 0.08
FLOW_HORIZON = 75
MOM25_MIN = 0.0
SELF_MAX_POSITIONS = 5      # net outflow vs reserves that ends a trade
TIME_EXIT_SLOTS = 600      # ~6 min: recycle the slot unless clearly winning
HARD_TIME_SLOTS = 2100
STALE_SLOTS = 300          # no trades for ~2 min and not in profit: leave

# --- guardrails / risk ------------------------------------------------------
BAR_DISTINCT = 20
BAR_BUY_LAMPORTS = SOL // 100          # 0.01 SOL round-trip minimum
ASSUMED_WINDOW_SLOTS = 54000           # 6 h at ~2.5 slots/s
BRAKE_HALF_EQUITY = 9.2 * SOL
BRAKE_STOP_EQUITY = 8.7 * SOL


class Coin:
    __slots__ = ("created", "creator", "prices", "flow", "peak", "last_trade",
                 "creator_sold_slot", "entries", "cooldown_until",
                 "entry_slot", "entry_price", "pos_peak", "selling")

    def __init__(self, created, creator):
        self.created = created
        self.creator = creator
        self.prices = deque()       # (slot, price) per trade, trimmed
        self.flow = deque()         # (slot, signed_sol, user, is_buy)
        self.peak = 0.0
        self.last_trade = created
        self.creator_sold_slot = -10 ** 9
        self.entries = 0
        self.cooldown_until = 0
        self.entry_slot = None
        self.entry_price = 0.0
        self.pos_peak = 0.0
        self.selling = False


coins = {}
bought_distinct = set()     # mints with a filled buy >= the bar minimum
start_slot = None
peak_equity = 0.0


def price_of(curve):
    if curve.virtual_token_reserves <= 0:
        return 0.0
    return curve.virtual_quote_reserves / curve.virtual_token_reserves


def trim(coin, slot, keep=400):
    while coin.prices and coin.prices[0][0] < slot - keep:
        coin.prices.popleft()
    while coin.flow and coin.flow[0][0] < slot - 400:
        coin.flow.popleft()


def price_ago(coin, slot, horizon):
    """Latest traded price at or before slot-horizon (oldest kept if none)."""
    target = slot - horizon
    chosen = None
    for s, p in coin.prices:
        if s > target:
            break
        chosen = p
    if chosen is None and coin.prices:
        chosen = coin.prices[0][1]
    return chosen


def flow_stats(coin, slot, horizon=None):
    horizon = FLOW_HORIZON if horizon is None else horizon
    buy = sell = 0.0
    buyers = set()
    biggest = 0.0
    n_buy = 0
    for s, amt, user, is_buy in coin.flow:
        if s < slot - horizon:
            continue
        if is_buy:
            buy += amt
            n_buy += 1
            buyers.add(user)
            biggest = max(biggest, amt)
        else:
            sell += amt
    return buy, sell, len(buyers), n_buy, biggest


def observe(state, batch):
    slot = batch["slot"]
    for e in batch["events"]:
        mint = e["mint"]
        coin = coins.get(mint)
        if e["event"] == "CreateEvent":
            if coin is None:
                coins[mint] = Coin(e["slot"], e.get("creator"))
            continue
        if coin is None:
            coin = Coin(None, e.get("creator"))
            coins[mint] = coin
        if e["event"] != "TradeEvent":
            continue
        curve = state.curves.get(mint)
        if curve is not None:
            p = price_of(curve)
            if p > 0:
                coin.prices.append((e["slot"], p))
                coin.peak = max(coin.peak, p)
        amt = int(e["sol_amount"]) / SOL
        coin.flow.append((e["slot"], amt, e["user"], bool(e["is_buy"])))
        coin.last_trade = e["slot"]
        if not e["is_buy"] and coin.creator and e["user"] == coin.creator:
            coin.creator_sold_slot = e["slot"]
        trim(coin, slot)
    for f in batch["fills"]:
        if f["status"] == "filled" and f["side"] == "buy" \
                and int(f["quote_lamports"]) >= BAR_BUY_LAMPORTS:
            bought_distinct.add(f["mint"])
        coin = coins.get(f["mint"])
        if coin is not None and f["side"] == "sell":
            coin.selling = False
            if f["status"] == "filled":
                coin.entry_slot = None
                coin.cooldown_until = slot + COOLDOWN_SLOTS


def equity(state):
    total = float(state.cash)
    for mint, hold in state.positions.items():
        curve = state.curves.get(mint)
        if curve is not None:
            total += hold.token_amount * price_of(curve) * 0.9875
    return total


def exit_orders(state, batch, orders):
    slot = batch["slot"]
    pending_sell = {p.order["mint"] for p in state.pending.values()
                    if p.order["side"] == "sell"}
    for mint, hold in list(state.positions.items()):
        if len(orders) >= state.hello["caps"]["max_orders_per_batch"]:
            break
        coin = coins.get(mint)
        curve = state.curves.get(mint)
        if coin is None or curve is None or curve.complete:
            continue
        p = price_of(curve)
        if p <= 0:
            continue
        if coin.entry_slot is None:
            coin.entry_slot = slot
            coin.entry_price = hold.cost_lamports / max(1, hold.token_amount)
            coin.pos_peak = p
        coin.pos_peak = max(coin.pos_peak, p)
        pnl = p / coin.entry_price - 1.0 if coin.entry_price > 0 else 0.0
        held = slot - coin.entry_slot
        buy, sell, _, _, _ = flow_stats(coin, slot)
        real = curve.real_quote_reserves / SOL
        reason = (
            pnl <= STOP_LOSS
            or pnl >= TAKE_PROFIT
            or (coin.pos_peak / coin.entry_price - 1.0 >= TRAIL_ARM
                and p <= coin.pos_peak * (1.0 - TRAIL_GIVEBACK))
            or (sell - buy > max(1.0, FLOW_EXIT_FRAC * real) and pnl < 0.05)
            or (held > TIME_EXIT_SLOTS and pnl < 0.08)
            or held > HARD_TIME_SLOTS
            or (slot - coin.last_trade > STALE_SLOTS and pnl < 0.0)
            or slot - coin.creator_sold_slot < 25
        )
        if reason and mint not in pending_sell:
            orders.append({"side": "sell", "mint": mint,
                           "token_amount": hold.token_amount,
                           "max_slippage_bps": SELL_SLIPPAGE_BPS})
            coin.selling = True
    return orders


def candidate(state, mint, slot, loose):
    coin = coins.get(mint)
    curve = state.curves.get(mint)
    if coin is None or curve is None or curve.complete:
        return None
    if coin.created is None or coin.entries >= MAX_ENTRIES_PER_MINT:
        return None
    if slot < coin.cooldown_until or mint in state.positions:
        return None
    if any(p.order["mint"] == mint for p in state.pending.values()):
        return None
    age = slot - coin.created
    young = YOUNG_MIN_AGE <= age <= YOUNG_MAX_AGE
    old = age >= OLD_MIN_AGE
    if not (young or old):
        return None
    real = curve.real_quote_reserves / SOL
    if not (MIN_REAL_SOL if not loose else 1.2) <= real <= MAX_REAL_SOL:
        return None
    p = price_of(curve)
    base = price_ago(coin, slot, 75)
    if p <= 0 or not base:
        return None
    mom = p / base - 1.0
    base25 = price_ago(coin, slot, 25)
    mom25 = p / base25 - 1.0 if base25 else 0.0
    buy, sell, buyers, n_buy, biggest = flow_stats(coin, slot)
    net = buy - sell
    if loose:
        ok = (0.0 <= mom <= 0.45 and net > 0.3 and buyers >= 3
              and mom25 > -0.08)
    else:
        ok = (MOM_MIN <= mom <= MOM_MAX
              and net > max(FLOW_MIN_SOL, FLOW_MIN_FRAC * real)
              and buyers >= MIN_BUYERS and n_buy >= MIN_BUYERS
              and buy > 0 and biggest <= MAX_BIG_BUYER_SHARE * buy
              and sell <= MAX_SELL_SHARE * buy
              and mom25 > MOM25_MIN
              and (coin.peak <= 0 or p / coin.peak - 1.0 > MAX_DRAWDOWN_FROM_PEAK)
              and slot - coin.creator_sold_slot > 250)
    if not ok:
        return None
    # Rank by expected lamports: continuation strength times order size.
    cap = state.max_buy_lamports(mint)
    score = (mom + 0.6 * net / max(real, 1.0) + 0.02 * buyers) * cap
    if old:
        score *= 1.15
    return score, cap


def on_batch(state, batch):
    global start_slot, peak_equity
    slot = batch["slot"]
    if start_slot is None:
        start_slot = slot
    observe(state, batch)
    orders = exit_orders(state, batch, [])

    eq = equity(state)
    peak_equity = max(peak_equity, eq)
    elapsed = slot - start_slot
    bar_at_risk = (len(bought_distinct) < BAR_DISTINCT + 4
                   and elapsed > ASSUMED_WINDOW_SLOTS * 0.35)
    if eq < BRAKE_STOP_EQUITY and not bar_at_risk:
        return orders

    caps = state.hello["caps"]
    free_slots = min(caps["max_open_positions"], SELF_MAX_POSITIONS) - state.committed_position_count()
    # Sells sent this batch free their slot only once filled; do not assume.
    if free_slots <= 0:
        return orders
    tx = state.tx_fee_lamports()
    free_cash = state.free_cash_lamports()

    traded = []
    seen = set()
    for e in batch["events"]:
        if e["event"] == "TradeEvent" and e["mint"] not in seen:
            seen.add(e["mint"])
            traded.append(e["mint"])

    scored = []
    for mint in traded:
        got = candidate(state, mint, slot, loose=False)
        if got:
            scored.append((got[0], mint, got[1], False))
    if bar_at_risk and len(scored) < free_slots:
        for mint in traded:
            if any(m == mint for _, m, _, _ in scored):
                continue
            got = candidate(state, mint, slot, loose=True)
            if got:
                scored.append((got[0] * 0.5, mint, got[1], True))
    scored.sort(key=lambda x: (-x[0], x[1]))

    size_scale = 0.5 if eq < BRAKE_HALF_EQUITY else 1.0
    for _, mint, cap, loose in scored:
        if free_slots <= 0 or len(orders) >= caps["max_orders_per_batch"]:
            break
        amount = int(cap * SIZE_CAP_FRACTION * size_scale)
        amount = min(amount, int(MAX_ORDER_SOL * SOL))
        if loose:
            amount = min(amount, SOL // 33)      # ~0.03 SOL qualification size
        if amount < BAR_BUY_LAMPORTS or free_cash < amount + tx:
            continue
        orders.append({"side": "buy", "mint": mint, "quote_lamports": amount,
                       "max_slippage_bps": BUY_SLIPPAGE_BPS})
        coins[mint].entries += 1
        free_cash -= amount + tx
        free_slots -= 1
    return orders


if __name__ == "__main__":
    makefun_bot.run(on_batch)
