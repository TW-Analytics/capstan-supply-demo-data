"""
Capstan Supply Co. - synthetic supply chain data generator
==========================================================

Builds a star-schema dataset for a FICTIONAL wholesale distributor in Hampton
Roads, Virginia. Capstan imports through the Port of Virginia and runs two
distribution centers (Norfolk and Suffolk). The data powers the Tidewater
Analytics "Supply Chain Planner" Power BI demo, which includes a demand
forecast and a what-if planner.

How it works
------------
* Weekly simulation of 119 products x 2 warehouses: customer demand, shipments,
  unfilled (lost) units, purchase orders, supplier lead times and inventory.
* Replenishment follows a reorder-point policy driven by the PLANNED lead times
  in the supplier master, so when real lead times drift the plan falls behind.
* A 13-week demand forecast (seasonal exponential smoothing with 80% ranges)
  is produced at the as-of date, plus a 4-week-ahead backtest for the last
  52 weeks so forecast accuracy can be tracked.
* History is deterministic: every week draws its random numbers from its own
  seed, so a later run reproduces the same past and extends it.

Planned stories the dashboard should surface
--------------------------------------------
  1. Seasonality: Outdoor & Garden peaks in spring, Marine in early summer,
     Storm Prep through hurricane season.
  2. Storm weeks (Sep 2024, Aug 2025, Sep 2026) spike Storm Prep demand far
     above plan, causing stockouts.
  3. Saigon River Industries (Vietnam) lead times jump ~18 days from July 2026
     while the planned lead time is never updated: on-time delivery collapses
     and its products stock out.
  4. Hanse Technik's container minimums leave several marine products with
     months of excess stock (cash tied up).
  5. Forecast accuracy is strong on high-volume A items and weak on slow
     C items.

Usage:
    python generator/generate.py                       # as of today
    python generator/generate.py --as-of 2026-12-15 --out data
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd

START = dt.date(2024, 1, 1)          # a Monday
MASTER_SEED = 20240101
BASE_ANNUAL_REVENUE = 28_000_000     # 2024 demand at list price
GROWTH = 0.06                        # per year
SERVICE_Z = 1.28                     # 90% cycle service target used by planners
OCEAN_SD_FACTOR = 1.6                # real ocean lead times vary more than the plan assumes
FORECAST_WEEKS = 13
BACKTEST_WEEKS = 52
BACKTEST_LAG = 4
ALPHA = 0.15                         # smoothing for the forecast level


def seed_for(*parts) -> int:
    key = "|".join(str(p) for p in parts).encode()
    return int(hashlib.sha256(key).hexdigest()[:12], 16) ^ MASTER_SEED


def monday(d: dt.date) -> dt.date:
    return d - dt.timedelta(days=d.weekday())


# ---------------------------------------------------------------------------
# Master data
# ---------------------------------------------------------------------------

WAREHOUSES = pd.DataFrame([
    ("NOR", "Norfolk DC", "Norfolk", 0.56),
    ("SUF", "Suffolk DC", "Suffolk", 0.44),
], columns=["warehouse_id", "warehouse_name", "city", "demand_share"])

SUPPLIERS = pd.DataFrame([
    # id, name, country, region, mode, planned LT days, LT sd days
    ("SUP01", "Ningbo Eastgate Manufacturing", "China",       "Asia",   "Ocean", 56, 6.0),
    ("SUP02", "Saigon River Industries",       "Vietnam",     "Asia",   "Ocean", 52, 6.0),
    ("SUP03", "Busan Pacific Hardware",        "South Korea", "Asia",   "Ocean", 48, 5.0),
    ("SUP04", "Rotterdam Marine Trade",        "Netherlands", "Europe", "Ocean", 35, 4.0),
    ("SUP05", "Hanse Technik",                 "Germany",     "Europe", "Ocean", 38, 4.0),
    ("SUP06", "Monterrey Industrial",          "Mexico",      "Mexico", "Truck", 14, 3.0),
    ("SUP07", "Carolina Fastener Works",       "USA",         "USA",    "Truck",  6, 1.5),
    ("SUP08", "Ohio Valley Electric Supply",   "USA",         "USA",    "Truck",  8, 2.0),
    ("SUP09", "Gulf Coast Safety Products",    "USA",         "USA",    "Truck",  7, 2.0),
], columns=["supplier_id", "supplier_name", "country", "region", "ship_mode",
            "planned_lead_time_days", "planned_lt_sd_days"])

DISRUPTED_SUPPLIER = "SUP02"
DISRUPTION_START = dt.date(2026, 6, 29)
DISRUPTION_END = dt.date(2027, 3, 29)
DISRUPTION_EXTRA_DAYS = 18.0
DISRUPTION_SD = 9.0

STORM_WEEKS = [dt.date(2024, 9, 23), dt.date(2025, 8, 25), dt.date(2026, 9, 14)]

# category: (suppliers, gross margin, cover weeks, seasonal base, amp, peak woy, width)
CATEGORIES = {
    "Fasteners & Hardware": (["SUP07", "SUP07", "SUP01"], 0.45, 4, 1.0, 0.25, 22, 10),
    "Plumbing":             (["SUP01", "SUP06"],          0.38, 5, 1.0, 0.30, 3, 6),
    "Electrical":           (["SUP08", "SUP05", "SUP03"], 0.35, 5, 1.0, 0.15, 40, 10),
    "Outdoor & Garden":     (["SUP02", "SUP06"],          0.42, 6, 0.35, 2.2, 18, 6),
    "Storm Prep":           (["SUP02", "SUP03", "SUP09"], 0.33, 6, 0.45, 1.6, 37, 5),
    "Safety & PPE":         (["SUP09", "SUP04"],          0.40, 4, 1.0, 0.05, 20, 10),
    "Marine Supplies":      (["SUP04", "SUP05"],          0.40, 6, 0.45, 1.6, 23, 6),
}

PRODUCTS = {
    "Fasteners & Hardware": [
        ("Hex bolt, zinc 1/2 x 3 in (50 pk)", 24), ("Lag screw 3/8 x 4 in (50 pk)", 29),
        ("Deck screw #10 x 3 in (5 lb)", 38), ("Stainless wood screw #8 (100 pk)", 18),
        ("Concrete anchor 3/8 in (25 pk)", 32), ("Carriage bolt 3/8 x 6 in (25 pk)", 27),
        ("Heavy-duty door hinge 4 in (pair)", 14), ("Galvanized joist hanger 2x8", 4),
        ("Threaded rod 3/8 in x 6 ft", 9), ("Laminated padlock 2 in", 12),
        ("Gate latch kit", 16), ("Wire rope clip 1/4 in (10 pk)", 11),
        ("Cabinet pull, brushed nickel (10 pk)", 22), ("Shelf bracket 12 in (pair)", 8),
        ("Nylon lock nut 1/2 in (100 pk)", 19), ("Washer assortment kit", 21),
        ("Hasp and staple 4-1/2 in", 9)],
    "Plumbing": [
        ("PEX tubing 1/2 in x 100 ft", 45), ("PEX crimp ring 1/2 in (100 pk)", 24),
        ("Brass ball valve 3/4 in", 18), ("PVC pipe sch 40 2 in x 10 ft", 16),
        ("PVC elbow 2 in (10 pk)", 12), ("Kitchen faucet, single handle", 119),
        ("Toilet fill valve", 14), ("Wax ring with bolts", 6), ("Sump pump 1/3 HP", 149),
        ("Water heater element 4500W", 22), ("Supply line 3/8 x 20 in", 8),
        ("Shower cartridge", 28), ("Frost-free hose bib 12 in", 34),
        ("Thread seal tape (10 pk)", 9), ("Drain snake 25 ft", 32),
        ("P-trap kit 1-1/2 in", 11), ("Pressure relief valve 3/4 in", 19)],
    "Electrical": [
        ("NM-B cable 12/2 x 250 ft", 165), ("NM-B cable 14/2 x 250 ft", 118),
        ("GFCI outlet 20A", 22), ("Duplex outlet 15A (10 pk)", 16),
        ("Single-pole switch (10 pk)", 14), ("LED shop light 4 ft", 39),
        ("LED A19 bulb 60W eq (8 pk)", 15), ("Circuit breaker 20A single-pole", 9),
        ("Weatherproof outlet cover", 12), ("Wire connector assortment", 10),
        ("Extension cord 12/3 x 50 ft", 54), ("Outdoor LED flood light", 49),
        ("Smart Wi-Fi switch", 29), ("Junction box 4 in (10 pk)", 17),
        ("EMT conduit 3/4 in x 10 ft", 11), ("Electrical tape (10 pk)", 12),
        ("Surge protector, 8 outlet", 26)],
    "Outdoor & Garden": [
        ("Garden hose 5/8 in x 75 ft", 42), ("Hose nozzle, 8 pattern", 11),
        ("Oscillating sprinkler", 19), ("Wheelbarrow 6 cu ft", 129),
        ("Pruning shears", 18), ("Leaf rake 24 in", 21), ("Round-point shovel", 28),
        ("Patio string lights 48 ft", 45), ("Resin planter 16 in", 24),
        ("Bird feeder", 22), ("Solar path light (6 pk)", 36), ("Garden gloves (3 pk)", 13),
        ("Hose reel cart", 79), ("Folding patio chair", 39), ("Grill cover 58 in", 33),
        ("Landscape fabric 4 x 100 ft", 29), ("Expandable trellis", 17)],
    "Storm Prep": [
        ("Poly tarp 10 x 20 ft", 19), ("Heavy-duty tarp 20 x 30 ft", 64),
        ("Portable generator 4500W", 649), ("Inverter generator 2200W", 549),
        ("Sandbags, empty (25 pk)", 22), ("LED lantern", 24), ("Flashlight 1000 lm", 19),
        ("D batteries (12 pk)", 18), ("Gas can 5 gal", 27), ("Plywood clips (20 pk)", 15),
        ("Hand-crank weather radio", 39), ("Water container 7 gal", 21),
        ("Generator cord 25 ft", 69), ("Storm window film", 34), ("Duct tape (6 pk)", 28),
        ("Emergency blanket (10 pk)", 16), ("Ratchet strap set (4 pk)", 25)],
    "Safety & PPE": [
        ("Nitrile gloves (100 pk)", 14), ("Safety glasses (12 pk)", 28),
        ("Hard hat, type I", 19), ("Hi-vis vest (10 pk)", 45), ("N95 respirator (20 pk)", 32),
        ("Foam ear plugs (200 pk)", 26), ("Leather work gloves", 15),
        ("First aid kit, 50 person", 59), ("Fire extinguisher 5 lb ABC", 54),
        ("Safety cone 28 in", 17), ("Fall protection harness", 119), ("Spill kit 20 gal", 139),
        ("Eye wash station", 89), ("Knee pads", 24), ("Caution tape 1000 ft", 14),
        ("Welding gloves", 21), ("Face shield", 18)],
    "Marine Supplies": [
        ("Dock line 5/8 in x 25 ft", 34), ("Boat fender 8 x 20 in", 38),
        ("Stainless cleat 8 in", 26), ("Marine battery, group 27", 169),
        ("Bilge pump 1100 GPH", 59), ("Fluke anchor 13 lb", 79), ("Life jacket, Type III", 49),
        ("Marine grease 10 oz", 11), ("Navigation light kit", 45),
        ("Telescoping boat hook", 39), ("Bimini top", 289), ("Marine sealant 3 oz", 16),
        ("Fuel filter / water separator", 36), ("Stainless shackle 3/8 in", 14),
        ("Hull cleaner 1 gal", 29), ("Throwable cushion", 32), ("Dock bumper 36 in", 44)],
}

# Container minimums at Hanse Technik leave these with far too much stock (story 4)
MOQ_WEEKS = 26


def season_curve(base: float, amp: float, peak: int, width: float) -> np.ndarray:
    """Planner's seasonal index by ISO week 1..53 (index 0 unused), mean 1."""
    w = np.arange(1, 54)
    d = np.minimum(np.abs(w - peak), 52 - np.abs(w - peak))
    curve = base + amp * np.exp(-0.5 * (d / width) ** 2)
    curve = curve / curve[:52].mean()
    return np.concatenate([[np.nan], curve])


def build_products() -> pd.DataFrame:
    rng = np.random.default_rng(seed_for("products"))
    rows = []
    n = 0
    for cat, items in PRODUCTS.items():
        sups, margin, cover, *_ = CATEGORIES[cat]
        for i, (name, price) in enumerate(items):
            n += 1
            sup = sups[i % len(sups)]
            price = float(price)
            cost = round(price * (1 - margin * rng.uniform(0.85, 1.15)), 2)
            case = 1 if price >= 100 else int(rng.choice([6, 10, 12, 24]))
            rows.append((f"CS-{n:04d}", name, cat, sup, cost, price, case, cover))
    df = pd.DataFrame(rows, columns=["sku", "product_name", "category", "supplier_id",
                                     "unit_cost", "unit_price", "case_pack", "cover_weeks"])
    # revenue share: Pareto over a random ranking
    rank = rng.permutation(len(df)) + 1
    share = rank ** -0.9
    share = share / share.sum()
    df["base_weekly_units"] = BASE_ANNUAL_REVENUE * share / 52 / df.unit_price
    df["noise_k"] = 2.0 + 23.0 * (1 - (rank - 1) / (len(df) - 1)) ** 2
    df["moq_flag"] = (df.supplier_id == "SUP05") & (df.category == "Marine Supplies")
    return df


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def simulate(as_of: dt.date, prod: pd.DataFrame):
    last_week = monday(as_of) - dt.timedelta(days=7)      # last complete week
    n_weeks = (last_week - START).days // 7 + 1
    weeks = [START + dt.timedelta(days=7 * i) for i in range(n_weeks)]

    sup = SUPPLIERS.set_index("supplier_id")
    series = prod.merge(WAREHOUSES[["warehouse_id", "demand_share"]], how="cross")
    rng0 = np.random.default_rng(seed_for("wh-split"))
    series["mean_units"] = series.base_weekly_units * series.demand_share * rng0.uniform(0.85, 1.15, len(series))
    N = len(series)

    curves = {c: season_curve(*v[3:]) for c, v in CATEGORIES.items()}
    si_table = np.vstack([curves[c] for c in series.category])          # N x 54
    plt_days = series.supplier_id.map(sup.planned_lead_time_days).to_numpy(float)
    lt_sd = series.supplier_id.map(sup.planned_lt_sd_days).to_numpy(float)
    ocean = (series.supplier_id.map(sup.ship_mode) == "Ocean").to_numpy()
    is_disrupted = (series.supplier_id == DISRUPTED_SUPPLIER).to_numpy()
    is_storm = (series.category == "Storm Prep").to_numpy()
    mean_units = series.mean_units.to_numpy()
    k = series.noise_k.to_numpy()
    case = series.case_pack.to_numpy(float)
    cover = series.cover_weeks.to_numpy(float)
    moq = np.where(series.moq_flag, MOQ_WEEKS * mean_units, 0.0)

    def woy(d: dt.date) -> int:
        return min(d.isocalendar()[1], 53)

    lt_w = plt_days / 7
    # starting position
    si0 = si_table[:, woy(START)]
    on_hand = np.ceil(mean_units * si0 * (lt_w + cover / 2 + 1))
    on_hand = np.where(series.moq_flag, on_hand + moq * 0.5, on_hand)
    pipeline = np.zeros((n_weeks + 40, N))
    on_order = np.zeros(N)

    demand_hist = np.zeros((n_weeks, N))
    out_rows = []
    po_rows = []
    po_seq = 0

    for t, wk in enumerate(weeks):
        rng = np.random.default_rng(seed_for("week", wk.isoformat()))
        # random draws, always the same shape and order
        gam = rng.gamma(k, 1 / k)
        u_pois = rng.random(N)
        lt_noise = rng.standard_normal(N)

        years = (wk - START).days / 365.25
        si_now = si_table[:, woy(wk)]
        lam = mean_units * si_now * (1 + GROWTH) ** years * gam
        if any(abs((wk - s).days) < 1 for s in STORM_WEEKS):
            lam = np.where(is_storm, lam * 4.0, lam)
        elif any(0 < (wk - s).days <= 7 for s in STORM_WEEKS):
            lam = np.where(is_storm, lam * 2.0, lam)
        elif wk.year >= 2027 and wk.isocalendar()[1] in (35, 36, 37, 38, 39):
            r = np.random.default_rng(seed_for("storm", wk.year)).integers(35, 40)
            if wk.isocalendar()[1] == r:
                lam = np.where(is_storm, lam * 3.5, lam)
        # Poisson via inverse transform on the normal approximation for big means
        demand = np.where(lam > 30,
                          np.maximum(0, np.round(lam + np.sqrt(lam) * _norm_ppf(u_pois))),
                          _pois_inv(lam, u_pois))
        demand_hist[t] = demand

        # receive
        received = pipeline[t].copy()
        on_hand += received
        on_order -= received

        shipped = np.minimum(on_hand, demand)
        unfilled = demand - shipped
        on_hand -= shipped

        # planner's estimate of demand (seasonal plan, no storm knowledge)
        lo = max(0, t - 7)
        hist = demand_hist[lo:t + 1]
        si_hist = np.vstack([si_table[:, woy(weeks[j])] for j in range(lo, t + 1)])
        level = hist.sum(0) / si_hist.sum(0)
        if t < 4:
            level = mean_units * (1 + GROWTH) ** years
        horizon = int(np.ceil(lt_w.max() + cover.max() + 1))
        ahead = np.vstack([si_table[:, woy(wk + dt.timedelta(days=7 * h))] for h in range(1, horizon + 1)])
        lead_cols = np.arange(horizon)[:, None] < np.ceil(lt_w + 1)[None, :]
        d_lt = level * (ahead * lead_cols).sum(0)                 # demand over LT + review
        lo13 = max(0, t - 12)
        sigma = np.maximum(demand_hist[lo13:t + 1].std(0), np.sqrt(np.maximum(level, 0.25)))
        ss = SERVICE_Z * sigma * np.sqrt(lt_w + 1)
        rop = d_lt + ss
        q = np.maximum(cover * level * ahead[:8].mean(0), moq)
        ip = on_hand + on_order
        need = ip <= rop
        qty = np.where(need, np.ceil(np.maximum(rop + q - ip, case) / case) * case, 0)

        # actual lead time
        extra = np.zeros(N)
        sd = np.where(ocean, lt_sd * OCEAN_SD_FACTOR, lt_sd)
        if DISRUPTION_START <= wk < DISRUPTION_END:
            ramp = min(1.0, ((wk - DISRUPTION_START).days / 7 + 1) / 4)
            extra = np.where(is_disrupted, DISRUPTION_EXTRA_DAYS * ramp, 0.0)
            sd = np.where(is_disrupted, DISRUPTION_SD, sd)
        actual_lt = np.maximum(2, np.round(plt_days + extra + sd * lt_noise))
        order_date = wk + dt.timedelta(days=2)

        for i in np.flatnonzero(qty > 0):
            arrive = max(order_date + dt.timedelta(days=int(actual_lt[i])),
                         wk + dt.timedelta(days=7))   # put away next week at the earliest
            a_idx = max(t + 1, (arrive - START).days // 7)   # never inside the current week
            pipeline[a_idx, i] += qty[i]
            on_order[i] += qty[i]
            po_seq += 1
            po_rows.append((f"PO-{order_date:%y%m%d}-{i:03d}", series.sku.iat[i],
                            series.warehouse_id.iat[i], series.supplier_id.iat[i],
                            order_date, order_date + dt.timedelta(days=int(plt_days[i])),
                            arrive, a_idx, int(qty[i]), float(series.unit_cost.iat[i])))

        out_rows.append(pd.DataFrame({
            "week_start": wk, "sku": series.sku, "warehouse_id": series.warehouse_id,
            "demand_units": demand.astype(int), "shipped_units": shipped.astype(int),
            "unfilled_units": unfilled.astype(int), "received_units": received.astype(int),
            "on_hand_end": on_hand.astype(int), "on_order_end": on_order.astype(int),
        }))

    inv = pd.concat(out_rows, ignore_index=True)
    inv = inv.merge(prod[["sku", "unit_cost", "unit_price"]], on="sku")
    inv["revenue"] = (inv.shipped_units * inv.unit_price).round(2)
    inv["cogs"] = (inv.shipped_units * inv.unit_cost).round(2)
    inv["lost_revenue"] = (inv.unfilled_units * inv.unit_price).round(2)
    inv["inventory_value"] = (inv.on_hand_end * inv.unit_cost).round(2)
    inv = inv.drop(columns=["unit_cost", "unit_price"])

    po = pd.DataFrame(po_rows, columns=["po_id", "sku", "warehouse_id", "supplier_id",
                                        "order_date", "promised_date", "arrival_date",
                                        "arrival_week_idx", "qty_units", "unit_cost"])
    received = po.arrival_week_idx < n_weeks
    po["status"] = np.where(received, "Received", "Open")
    po["received_date"] = po.arrival_date.where(received)
    po["lead_time_days"] = np.where(received, (po.arrival_date - po.order_date).map(lambda x: x.days), np.nan)
    po["days_late"] = np.where(received, (po.arrival_date - po.promised_date).map(lambda x: x.days), np.nan)
    po["on_time"] = np.where(received, (po.days_late <= 3).astype(int), np.nan)
    po["po_value"] = (po.qty_units * po.unit_cost).round(2)
    po["order_week"] = po.order_date.map(monday)
    po = po.drop(columns=["arrival_date", "arrival_week_idx"])

    return weeks, series, demand_hist, si_table, inv, po, on_hand, on_order


def _norm_ppf(u):
    # Acklam's rational approximation is overkill here; use numpy via erfinv-free trick
    from statistics import NormalDist
    nd = NormalDist()
    u = np.clip(u, 1e-9, 1 - 1e-9)
    return np.array([nd.inv_cdf(x) for x in u])


def _pois_inv(lam, u):
    """Inverse-CDF Poisson draw for small means (vectorised)."""
    lam = np.maximum(lam, 0)
    x = np.zeros_like(lam)
    p = np.exp(-lam)
    c = p.copy()
    for j in range(1, 120):
        m = u > c
        if not m.any():
            break
        x = np.where(m, j, x)
        p = p * lam / j
        c = c + p
    return x


# ---------------------------------------------------------------------------
# Forecast
# ---------------------------------------------------------------------------

def fitted_seasonality(demand: np.ndarray, weeks, cats: np.ndarray, origin: int) -> dict:
    """Seasonal index by category and ISO week, estimated from data up to origin."""
    out = {}
    woys = np.array([min(w.isocalendar()[1], 53) for w in weeks[:origin + 1]])
    woys = np.where(woys == 53, 52, woys)
    for c in np.unique(cats):
        y = demand[:origin + 1, cats == c].sum(1)
        trail = pd.Series(y).rolling(52, min_periods=26, center=True).mean().bfill().ffill().to_numpy()
        ratio = y / np.maximum(trail, 1e-9)
        idx = np.ones(53)
        for w in range(1, 53):
            v = ratio[woys == w]
            idx[w] = v.mean() if len(v) else 1.0
        sm = idx[1:53]
        sm = np.convolve(np.concatenate([sm[-2:], sm, sm[:2]]), np.ones(5) / 5, mode="valid")
        sm = sm / sm.mean()
        out[c] = np.concatenate([[np.nan], sm, [sm[-1]]])     # 0..53
    return out


def build_forecasts(weeks, series, demand, prod):
    cats = series.category.to_numpy()
    n_weeks = len(weeks)
    N = demand.shape[1]

    def woy(d):
        return min(d.isocalendar()[1], 53)

    def fit(origin: int):
        si = fitted_seasonality(demand, weeks, cats, origin)
        S = np.vstack([np.array([si[c][woy(w)] for w in weeks[:origin + 1]]) for c in cats]).T
        des = demand[:origin + 1] / np.maximum(S, 0.05)
        level = des[0].copy()
        resid = []
        for t in range(1, origin + 1):
            pred = level * S[t]
            resid.append(demand[t] - pred)
            level = ALPHA * des[t] + (1 - ALPHA) * level
        resid = np.array(resid[-26:])
        sigma = resid.std(0)
        return si, level, sigma

    rows = []
    # backtest: forecast made BACKTEST_LAG weeks before each of the last 52 weeks
    first_target = max(BACKTEST_LAG + 60, n_weeks - BACKTEST_WEEKS)
    for target in range(first_target, n_weeks):
        origin = target - BACKTEST_LAG
        si, level, sigma = fit(origin)
        tw = weeks[target]
        s = np.array([si[c][woy(tw)] for c in cats])
        f = level * s
        sd = sigma * math.sqrt(1 + ALPHA ** 2 * (BACKTEST_LAG - 1))
        band = 1.2816 * sd
        rows.append(pd.DataFrame({
            "target_week": tw, "sku": series.sku, "warehouse_id": series.warehouse_id,
            "forecast_type": "Backtest", "origin_week": weeks[origin], "horizon_weeks": BACKTEST_LAG,
            "forecast_units": f.round(1), "lower_80": np.maximum(0, f - band).round(1),
            "upper_80": (f + band).round(1), "forecast_sd": np.round(sd, 2),
            "actual_units": demand[target].astype(int)}))

    origin = n_weeks - 1
    si, level, sigma = fit(origin)
    future = []
    for h in range(1, FORECAST_WEEKS + 1):
        tw = weeks[-1] + dt.timedelta(days=7 * h)
        future.append(tw)
        s = np.array([si[c][woy(tw)] for c in cats])
        f = level * s
        sd = sigma * math.sqrt(1 + ALPHA ** 2 * (h - 1)) * np.maximum(s, 0.3)
        band = 1.2816 * sd
        rows.append(pd.DataFrame({
            "target_week": tw, "sku": series.sku, "warehouse_id": series.warehouse_id,
            "forecast_type": "Future", "origin_week": weeks[origin], "horizon_weeks": h,
            "forecast_units": f.round(1), "lower_80": np.maximum(0, f - band).round(1),
            "upper_80": (f + band).round(1), "forecast_sd": np.round(sd, 2),
            "actual_units": np.nan}))
    fc = pd.concat(rows, ignore_index=True)
    return fc, future, sigma


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------

def build_weeks(weeks, future):
    allw = list(weeks) + list(future)
    df = pd.DataFrame({"week_start": allw})
    d = pd.to_datetime(df.week_start)
    df["week_end"] = (d + pd.Timedelta(days=6)).dt.date
    df["year"] = d.dt.year
    df["quarter"] = "Q" + d.dt.quarter.astype(str)
    df["month"] = d.dt.strftime("%Y-%m")
    df["month_name"] = d.dt.strftime("%b %Y")
    df["iso_week"] = d.dt.isocalendar().week.astype(int)
    df["period"] = np.where(df.week_start > weeks[-1], "Forecast", "Actual")
    df["weeks_from_now"] = [(w - weeks[-1]).days // 7 for w in allw]
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--as-of", default=dt.date.today().isoformat())
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    as_of = dt.date.fromisoformat(args.as_of)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    prod = build_products()
    weeks, series, demand, si_table, inv, po, on_hand, on_order = simulate(as_of, prod)
    fc, future, sigma = build_forecasts(weeks, series, demand, prod)

    # ABC class on trailing 52-week revenue
    recent = inv[inv.week_start > weeks[-1] - dt.timedelta(days=364)]
    rev = recent.groupby("sku").revenue.sum().sort_values(ascending=False)
    cum = rev.cumsum() / rev.sum()
    abc = pd.Series(np.where(cum <= 0.80, "A", np.where(cum <= 0.95, "B", "C")), index=rev.index)
    dim_product = prod[["sku", "product_name", "category", "supplier_id", "unit_cost",
                        "unit_price", "case_pack"]].copy()
    dim_product["abc_class"] = dim_product.sku.map(abc).fillna("C")

    # planning snapshot for the what-if page
    sup = SUPPLIERS.set_index("supplier_id")
    fut = fc[fc.forecast_type == "Future"]
    avg_fc = fut.groupby(["sku", "warehouse_id"]).forecast_units.mean()
    snap = series[["sku", "warehouse_id", "supplier_id", "unit_cost", "unit_price",
                   "cover_weeks"]].copy()
    snap["as_of_week"] = weeks[-1]
    snap["on_hand_units"] = on_hand.astype(int)
    snap["on_order_units"] = on_order.astype(int)
    snap["avg_weekly_forecast"] = [round(float(avg_fc.loc[(s, w)]), 2)
                                   for s, w in zip(snap.sku, snap.warehouse_id)]
    snap["demand_sd_weekly"] = sigma.round(2)
    snap["planned_lt_days"] = snap.supplier_id.map(sup.planned_lead_time_days)
    snap["lt_sd_days"] = snap.supplier_id.map(sup.planned_lt_sd_days)
    snap["order_qty_units"] = np.ceil(snap.cover_weeks * snap.avg_weekly_forecast).astype(int)
    snap["service_z"] = SERVICE_Z
    snap = snap.drop(columns=["supplier_id", "cover_weeks"])

    tables = {
        "dim_product": dim_product,
        "dim_supplier": SUPPLIERS,
        "dim_warehouse": WAREHOUSES.drop(columns=["demand_share"]),
        "dim_week": build_weeks(weeks, future),
        "fact_inventory_weekly": inv,
        "fact_purchase_orders": po,
        "fact_forecast": fc,
        "fact_planning_snapshot": snap,
    }
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
    (out / "_as_of.txt").write_text(as_of.isoformat() + "\n")
    print(f"as of {as_of}: {len(weeks)} weeks, " +
          ", ".join(f"{k}={len(v):,}" for k, v in tables.items()))


if __name__ == "__main__":
    main()
