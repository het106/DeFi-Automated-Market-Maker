#!/usr/bin/env python3
"""
DeFi AMM Simulator (Uniswap v2 style, constant-product x*y=k)

Features
- Constant product swaps with fee (e.g. 0.30%)
- LP add/remove liquidity with share accounting
- Spot price, slippage metrics, fee tracking
- Oracle price simulation + arbitrage agent (push AMM price toward oracle)
- Scenario runner + summary output

"""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


# -----------------------------
# Utility / numeric helpers
# -----------------------------

EPS = 1e-12


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


# -----------------------------
# Oracle price process
# -----------------------------

@dataclass
class OracleGBM:
    """
    Geometric Brownian Motion oracle price:
        dS = mu*S*dt + sigma*S*dW

    Discrete:
        S_{t+1} = S_t * exp((mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z)
    """
    price: float
    mu: float
    sigma: float
    dt: float
    rng: random.Random

    def step(self) -> float:
        z = self.rng.gauss(0.0, 1.0)
        drift = (self.mu - 0.5 * self.sigma * self.sigma) * self.dt
        diffusion = self.sigma * math.sqrt(self.dt) * z
        self.price *= math.exp(drift + diffusion)
        return self.price


# -----------------------------
# Uniswap v2 style pool
# -----------------------------

@dataclass
class SwapResult:
    amount_in: float
    amount_out: float
    fee_paid: float
    spot_price_before: float
    spot_price_after: float
    effective_price: float  # quote per base for X->Y swaps (or inverse depending direction)
    slippage_bps: float     # basis points vs spot price before


class ConstantProductPool:
    """
    Two-asset constant product pool with fee.
    Reserves: x (token X), y (token Y)
    Invariant (ignoring fees & liquidity events): x*y = k
    Fee is taken from input amount (Uniswap v2 style).
    """

    def __init__(self, x_reserve: float, y_reserve: float, fee_bps: float = 30.0):
        if x_reserve <= 0 or y_reserve <= 0:
            raise ValueError("Initial reserves must be positive.")
        if fee_bps < 0 or fee_bps >= 10_000:
            raise ValueError("fee_bps must be in [0, 10000).")

        self.x = float(x_reserve)
        self.y = float(y_reserve)
        self.fee_bps = float(fee_bps)

        # LP token supply: we follow Uniswap-like convention:
        # initial LP supply = sqrt(x*y)
        self.lp_supply = math.sqrt(self.x * self.y)

        # Fees tracked (in each token). In Uniswap v2, fees remain in the pool (increase k).
        self.fees_x = 0.0
        self.fees_y = 0.0

        # LP balances (optional; single LP works fine, but we support multiple)
        self.lp_balances: Dict[str, float] = {"genesis": self.lp_supply}

    def k(self) -> float:
        return self.x * self.y

    def spot_price_y_per_x(self) -> float:
        # marginal price of X in terms of Y is y/x
        return self.y / self.x

    def spot_price_x_per_y(self) -> float:
        return self.x / self.y

    def _fee_fraction(self) -> float:
        return self.fee_bps / 10_000.0

    # ---------- Liquidity management ----------

    def add_liquidity(self, lp: str, dx: float, dy: float) -> float:
        """
        Adds liquidity in proportion to current reserves.
        Returns minted LP shares.
        """
        if dx <= 0 or dy <= 0:
            raise ValueError("Must add positive dx and dy.")

        # Require proportional deposit (within a small tolerance).
        # Target ratio: dy/dx should equal y/x.
        current_ratio = self.y / self.x
        provided_ratio = dy / dx
        if abs(provided_ratio - current_ratio) > 1e-6 * current_ratio:
            raise ValueError(
                f"Liquidity must be added proportionally. "
                f"Expected dy/dx ~ {current_ratio:.6g}, got {provided_ratio:.6g}."
            )

        # Shares minted proportional to increase in reserves:
        # minted = lp_supply * min(dx/x, dy/y)  (equal under proportional deposits)
        share_frac = min(dx / self.x, dy / self.y)
        minted = self.lp_supply * share_frac

        self.x += dx
        self.y += dy
        self.lp_supply += minted
        self.lp_balances[lp] = self.lp_balances.get(lp, 0.0) + minted
        return minted

    def remove_liquidity(self, lp: str, shares: float) -> Tuple[float, float]:
        """
        Burns LP shares and returns (dx, dy).
        """
        if shares <= 0:
            raise ValueError("shares must be positive.")
        bal = self.lp_balances.get(lp, 0.0)
        if shares > bal + EPS:
            raise ValueError("Insufficient LP balance to burn.")

        frac = shares / self.lp_supply
        dx = self.x * frac
        dy = self.y * frac

        self.x -= dx
        self.y -= dy
        self.lp_supply -= shares
        self.lp_balances[lp] = bal - shares
        return dx, dy

    # ---------- Swap mechanics ----------

    def swap_x_for_y(self, dx_in: float) -> SwapResult:
        """
        Swap token X in, receive token Y out.
        Fee is taken from input amount (dx_in).
        """
        if dx_in <= 0:
            raise ValueError("dx_in must be positive.")

        spot_before = self.spot_price_y_per_x()

        fee = dx_in * self._fee_fraction()
        dx_effective = dx_in - fee

        # Uniswap v2 formula:
        # dy_out = y - k / (x + dx_effective)
        k_before = self.k()
        new_x = self.x + dx_effective
        new_y = k_before / new_x
        dy_out = self.y - new_y

        if dy_out <= 0:
            raise RuntimeError("Computed non-positive output; check reserves or dx_in.")

        # Update state: fee stays in pool as extra X (increasing k).
        self.x = self.x + dx_in   # full input goes into reserve (including fee)
        self.y = self.y - dy_out

        self.fees_x += fee

        spot_after = self.spot_price_y_per_x()
        effective_price = dy_out / dx_in  # Y per X actually paid
        slippage = (spot_before - effective_price) / spot_before if spot_before > 0 else 0.0
        slippage_bps = slippage * 10_000.0

        return SwapResult(
            amount_in=dx_in,
            amount_out=dy_out,
            fee_paid=fee,
            spot_price_before=spot_before,
            spot_price_after=spot_after,
            effective_price=effective_price,
            slippage_bps=slippage_bps,
        )

    def swap_y_for_x(self, dy_in: float) -> SwapResult:
        """
        Swap token Y in, receive token X out.
        """
        if dy_in <= 0:
            raise ValueError("dy_in must be positive.")

        spot_before = self.spot_price_x_per_y()  # X per Y

        fee = dy_in * self._fee_fraction()
        dy_effective = dy_in - fee

        k_before = self.k()
        new_y = self.y + dy_effective
        new_x = k_before / new_y
        dx_out = self.x - new_x

        if dx_out <= 0:
            raise RuntimeError("Computed non-positive output; check reserves or dy_in.")

        self.y = self.y + dy_in
        self.x = self.x - dx_out

        self.fees_y += fee

        spot_after = self.spot_price_x_per_y()
        effective_price = dx_out / dy_in  # X per Y actually paid
        slippage = (spot_before - effective_price) / spot_before if spot_before > 0 else 0.0
        slippage_bps = slippage * 10_000.0

        return SwapResult(
            amount_in=dy_in,
            amount_out=dx_out,
            fee_paid=fee,
            spot_price_before=spot_before,
            spot_price_after=spot_after,
            effective_price=effective_price,
            slippage_bps=slippage_bps,
        )


# -----------------------------
# Portfolio / LP analytics
# -----------------------------

@dataclass
class LPPosition:
    """
    Tracks an LP from the time they enter, and computes value and impermanent loss.
    """
    name: str
    entry_x: float
    entry_y: float
    entry_price_y_per_x: float
    entry_shares: float

    def hodl_value_in_y(self, oracle_price_y_per_x: float) -> float:
        # HODL portfolio value, priced in Y
        return self.entry_x * oracle_price_y_per_x + self.entry_y

    def lp_value_in_y(self, pool: ConstantProductPool, oracle_price_y_per_x: float) -> float:
        # Value of LP share of pool, priced in Y using oracle price for X
        frac = self.entry_shares / pool.lp_supply if pool.lp_supply > 0 else 0.0
        x_claim = pool.x * frac
        y_claim = pool.y * frac
        return x_claim * oracle_price_y_per_x + y_claim

    def impermanent_loss_bps(self, pool: ConstantProductPool, oracle_price_y_per_x: float) -> float:
        hodl = self.hodl_value_in_y(oracle_price_y_per_x)
        lpv = self.lp_value_in_y(pool, oracle_price_y_per_x)
        if hodl <= 0:
            return 0.0
        il = (lpv - hodl) / hodl  # negative is loss vs HODL
        return il * 10_000.0


# -----------------------------
# Arbitrage agent
# -----------------------------

@dataclass
class ArbResult:
    direction: str
    trade_in: float
    trade_out: float
    profit_in_y: float


class SimpleArbitrageur:
    """
    Arbitrages AMM price toward oracle price.

    If AMM spot price (Y per X) is higher than oracle, then X is expensive in AMM:
      -> sell X into AMM? Actually if Y per X is high, AMM pays lots of Y for X,
         meaning X is overpriced in AMM relative to oracle.
         Arb: buy X cheaply from oracle (conceptually) and sell X to AMM for Y.
         That is swap X->Y in AMM.

    If AMM spot price is lower than oracle, X is cheap in AMM:
      Arb: buy X from AMM using Y (swap Y->X), then sell X at oracle for Y.
    """

    def __init__(self, max_trade_frac: float = 0.20):
        self.max_trade_frac = clamp(max_trade_frac, 0.0, 0.95)

    def act(self, pool: ConstantProductPool, oracle_price_y_per_x: float) -> Optional[ArbResult]:
        amm_price = pool.spot_price_y_per_x()
        fee_frac = pool.fee_bps / 10_000.0

        # No-arb band: due to fees, small deviations aren't profitable.
        # Very rough threshold; good enough for a simulator.
        band = 2.0 * fee_frac + 1e-6

        if amm_price > oracle_price_y_per_x * (1.0 + band):
            # X overpriced in AMM -> swap X for Y
            dx = pool.x * self.max_trade_frac * 0.10  # scale down to avoid extreme jumps
            dx = max(dx, 1e-9)
            res = pool.swap_x_for_y(dx)
            # Profit calculation: we spent dx X (bought at oracle), received dy Y.
            cost_in_y = dx * oracle_price_y_per_x
            profit = res.amount_out - cost_in_y
            return ArbResult("X->Y", dx, res.amount_out, profit)

        if amm_price < oracle_price_y_per_x * (1.0 - band):
            # X underpriced in AMM -> swap Y for X
            dy = pool.y * self.max_trade_frac * 0.10
            dy = max(dy, 1e-9)
            res = pool.swap_y_for_x(dy)
            # Profit: we spent dy Y, received dx X, sell X at oracle for Y
            proceeds_in_y = res.amount_out * oracle_price_y_per_x
            profit = proceeds_in_y - dy
            return ArbResult("Y->X", dy, res.amount_out, profit)

        return None


# -----------------------------
# Scenario runner
# -----------------------------

@dataclass
class StepLog:
    t: int
    oracle_price: float
    amm_price: float
    x: float
    y: float
    k: float
    fees_x: float
    fees_y: float
    arb_direction: str
    arb_profit_y: float


def run_simulation(
    seed: int,
    steps: int,
    x0: float,
    y0: float,
    fee_bps: float,
    oracle_price0: float,
    mu: float,
    sigma: float,
    dt: float,
    lp_deposit_x: float,
    lp_name: str,
) -> Tuple[ConstantProductPool, OracleGBM, LPPosition, List[StepLog], float]:
    rng = random.Random(seed)

    # Initialise pool and oracle
    pool = ConstantProductPool(x0, y0, fee_bps=fee_bps)
    oracle = OracleGBM(price=oracle_price0, mu=mu, sigma=sigma, dt=dt, rng=rng)

    # LP enters at t=0 with proportional deposit
    # If lp_deposit_x is 0, LP just uses genesis position.
    if lp_deposit_x > 0:
        dy = lp_deposit_x * pool.spot_price_y_per_x()
        minted = pool.add_liquidity(lp_name, lp_deposit_x, dy)
        lp_position = LPPosition(
            name=lp_name,
            entry_x=lp_deposit_x,
            entry_y=dy,
            entry_price_y_per_x=pool.spot_price_y_per_x(),
            entry_shares=minted,
        )
    else:
        # treat "genesis" LP as the LP position
        lp_position = LPPosition(
            name="genesis",
            entry_x=x0,
            entry_y=y0,
            entry_price_y_per_x=y0 / x0,
            entry_shares=pool.lp_balances["genesis"],
        )

    arb = SimpleArbitrageur(max_trade_frac=0.20)
    logs: List[StepLog] = []
    cumulative_arb_profit_y = 0.0

    for t in range(steps):
        op = oracle.step()
        amm_p = pool.spot_price_y_per_x()

        arb_res = arb.act(pool, op)
        if arb_res is not None:
            cumulative_arb_profit_y += arb_res.profit_in_y
            arb_dir = arb_res.direction
            arb_profit = arb_res.profit_in_y
        else:
            arb_dir = "-"
            arb_profit = 0.0

        logs.append(
            StepLog(
                t=t,
                oracle_price=op,
                amm_price=pool.spot_price_y_per_x(),
                x=pool.x,
                y=pool.y,
                k=pool.k(),
                fees_x=pool.fees_x,
                fees_y=pool.fees_y,
                arb_direction=arb_dir,
                arb_profit_y=arb_profit,
            )
        )

    return pool, oracle, lp_position, logs, cumulative_arb_profit_y


def summarise(pool: ConstantProductPool, lp: LPPosition, oracle_price: float) -> str:
    lpv = lp.lp_value_in_y(pool, oracle_price)
    hodl = lp.hodl_value_in_y(oracle_price)
    il_bps = lp.impermanent_loss_bps(pool, oracle_price)

    # Fee revenue captured by this LP = (LP value - "no-fee constant product value" is tricky).
    # In Uniswap v2, fees remain in pool; LP benefit is inside lpv already.
    # We'll present LP vs HODL and final pool stats.
    lines = []
    lines.append("---- Summary ----")
    lines.append(f"Final oracle price (Y per X): {oracle_price:.6f}")
    lines.append(f"Final AMM spot price (Y per X): {pool.spot_price_y_per_x():.6f}")
    lines.append(f"Final reserves: X={pool.x:.6f}, Y={pool.y:.6f}")
    lines.append(f"Final invariant k: {pool.k():.6f}")
    lines.append(f"Accumulated fees in pool: fees_x={pool.fees_x:.6f} X, fees_y={pool.fees_y:.6f} Y")
    lines.append("")
    lines.append(f"LP '{lp.name}' value (in Y): {lpv:.6f}")
    lines.append(f"LP '{lp.name}' HODL value (in Y): {hodl:.6f}")
    lines.append(f"LP vs HODL (bps): {il_bps:.2f} bps")
    return "\n".join(lines)


# -----------------------------
# CLI
# -----------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Uniswap v2-style AMM simulator with oracle + arbitrage."
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed.")
    parser.add_argument("--steps", type=int, default=500, help="Number of time steps.")
    parser.add_argument("--x0", type=float, default=100.0, help="Initial X reserve.")
    parser.add_argument("--y0", type=float, default=100_000.0, help="Initial Y reserve.")
    parser.add_argument("--fee-bps", type=float, default=30.0, help="Swap fee in basis points (30 = 0.30%).")

    parser.add_argument("--oracle-price0", type=float, default=1000.0, help="Initial oracle price (Y per X).")
    parser.add_argument("--mu", type=float, default=0.00, help="Oracle drift (GBM).")
    parser.add_argument("--sigma", type=float, default=0.80, help="Oracle volatility (GBM).")
    parser.add_argument("--dt", type=float, default=1.0 / 365.0, help="Time step size (years).")

    parser.add_argument("--lp-name", type=str, default="lp1", help="LP name for accounting.")
    parser.add_argument("--lp-deposit-x", type=float, default=10.0, help="LP deposit amount of X at t=0 (0 for none).")

    parser.add_argument("--log-every", type=int, default=50, help="Print a line every N steps (0 disables).")
    args = parser.parse_args()

    pool, oracle, lp_pos, logs, arb_profit = run_simulation(
        seed=args.seed,
        steps=args.steps,
        x0=args.x0,
        y0=args.y0,
        fee_bps=args.fee_bps,
        oracle_price0=args.oracle_price0,
        mu=args.mu,
        sigma=args.sigma,
        dt=args.dt,
        lp_deposit_x=args.lp_deposit_x,
        lp_name=args.lp_name,
    )

    if args.log_every and args.log_every > 0:
        print("t, oracle_price, amm_price, X_reserve, Y_reserve, k, arb_dir, arb_profit_y")
        for s in logs[:: args.log_every]:
            print(
                f"{s.t}, {s.oracle_price:.6f}, {s.amm_price:.6f}, {s.x:.6f}, {s.y:.6f}, "
                f"{s.k:.6f}, {s.arb_direction}, {s.arb_profit_y:.6f}"
            )
        if logs and (logs[-1].t % args.log_every != 0):
            s = logs[-1]
            print(
                f"{s.t}, {s.oracle_price:.6f}, {s.amm_price:.6f}, {s.x:.6f}, {s.y:.6f}, "
                f"{s.k:.6f}, {s.arb_direction}, {s.arb_profit_y:.6f}"
            )

    print()
    print(summarise(pool, lp_pos, oracle.price))
    print()
    print(f"Arbitrageur cumulative profit (in Y): {arb_profit:.6f}")


if __name__ == "__main__":
    main()
