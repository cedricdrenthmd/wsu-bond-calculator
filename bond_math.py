"""
Bond math for the Wayne State Bond Calculator.

Everything financial lives here: cash flows, accrued interest, price <-> yield,
duration, convexity, DV01, rate shocks, the Treasury curve, G-spread and Z-spread.
app.py only collects inputs and shows the results.
"""
import calendar
import io
import urllib.request
from datetime import date, timedelta

import numpy as np
import pandas as pd

# ---------------------------------------------------------------
# Step 1: Find the bond's remaining cash flows and accrued interest
# ---------------------------------------------------------------

def shift_months(d, months, end_of_month=False):
    """Move a date by whole months. Aug 31 minus 6 months becomes Feb 28 (or 29)."""
    index = d.year * 12 + (d.month - 1) + months
    year, month = divmod(index, 12)
    month += 1
    last_day = calendar.monthrange(year, month)[1]
    day = last_day if end_of_month else min(d.day, last_day)
    return date(year, month, day)


def coupon_schedule(settlement, maturity, frequency):
    """Step backward from maturity to find the previous coupon date and all remaining coupon dates."""
    step = 12 // frequency
    end_of_month = maturity.day == calendar.monthrange(maturity.year, maturity.month)[1]
    remaining = []
    k = 0
    while True:
        coupon_date = shift_months(maturity, -step * k, end_of_month)
        if coupon_date <= settlement:
            previous = coupon_date
            break
        remaining.append(coupon_date)
        k += 1
    remaining.reverse()
    return previous, remaining


def days_30_360(d1, d2):
    """Day count where every month has 30 days and a year has 360 (US corporate bond convention)."""
    day1 = min(d1.day, 30)
    day2 = d2.day
    if day2 == 31 and day1 == 30:
        day2 = 30
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (day2 - day1)


def bond_cash_flows(face, coupon_rate, frequency, settlement, maturity, day_count="30/360"):
    """
    Build the bond's remaining cash flows.

    coupon_rate is a decimal (0.05 = 5%). frequency = coupons per year (1, 2 or 4).
    Returns a dictionary with the cash flows, their timing and the accrued interest.
    """
    if settlement is None or maturity is None:
        raise ValueError("Pick both a settlement date and a maturity date.")
    if maturity <= settlement:
        raise ValueError("The maturity date must be after the settlement date.")
    if face <= 0:
        raise ValueError("Face value must be positive.")

    coupon = face * coupon_rate / frequency          # coupon paid each period
    previous, dates = coupon_schedule(settlement, maturity, frequency)
    next_coupon = dates[0]

    # How far are we into the current coupon period?
    if day_count == "30/360":
        accrued_days = days_30_360(previous, settlement)
        period_days = 360 / frequency
    else:  # Actual/Actual: real calendar days
        accrued_days = (settlement - previous).days
        period_days = (next_coupon - previous).days
    accrued_fraction = accrued_days / period_days

    # Time of each cash flow, measured in coupon periods from settlement.
    # The first coupon arrives after only part of a period.
    periods = (1 - accrued_fraction) + np.arange(len(dates))
    cash_flows = np.full(len(dates), coupon)
    cash_flows[-1] += face                            # principal comes back at maturity
    if coupon == 0:                                   # zero-coupon bond: only the face value is paid
        dates, periods, cash_flows = dates[-1:], periods[-1:], cash_flows[-1:]

    return {
        "face": face,
        "coupon_rate": coupon_rate,
        "coupon": coupon,
        "frequency": frequency,
        "settlement": settlement,
        "maturity": maturity,
        "day_count": day_count,
        "dates": dates,
        "periods": periods,                  # t, in coupon periods
        "years": periods / frequency,        # t, in years
        "cash_flows": cash_flows,
        "previous_coupon": previous,
        "next_coupon": next_coupon,
        "accrued_days": accrued_days,
        "period_days": period_days,
        "accrued": coupon * accrued_fraction,  # accrued interest the buyer pays the seller
    }


# ---------------------------------------------------------------
# Step 2: Price <-> yield, and the interest-rate risk measures
# ---------------------------------------------------------------

def dirty_price(bond, ytm):
    """Full (dirty) price: present value of every remaining cash flow.  P = sum CF / (1 + y/m)^t"""
    discount = (1 + ytm / bond["frequency"]) ** bond["periods"]
    return float(np.sum(bond["cash_flows"] / discount))


def clean_price(bond, ytm):
    """Quoted (clean) price = dirty price minus accrued interest."""
    return dirty_price(bond, ytm) - bond["accrued"]


def bisection(f, low, high, tol=1e-12, max_iter=300):
    """Find x where f(x) = 0 by repeatedly halving the interval [low, high]."""
    f_low = f(low)
    if f_low * f(high) > 0:
        raise ValueError("No solution in the search range.")
    for _ in range(max_iter):
        mid = (low + high) / 2
        f_mid = f(mid)
        if f_low * f_mid <= 0:
            high = mid
        else:
            low, f_low = mid, f_mid
        if high - low < tol:
            break
    return (low + high) / 2


def solve_ytm(bond, clean):
    """Yield to maturity from a clean price: try yields until the model price matches."""
    if clean <= 0:
        raise ValueError("Price must be positive.")
    target = clean + bond["accrued"]
    try:
        return bisection(lambda y: dirty_price(bond, y) - target, -0.5, 2.0)
    except ValueError:
        raise ValueError("No yield between -50% and 200% gives this price. Check the price you entered.")


def risk_measures(bond, ytm):
    """Macaulay duration, modified duration, convexity and DV01 (analytical formulas + numerical check)."""
    m = bond["frequency"]
    t = bond["periods"]
    cf = bond["cash_flows"]
    v = 1 + ytm / m

    pv = cf / v ** t                       # present value of each cash flow
    price = pv.sum()                       # dirty price
    weights = pv / price                   # share of the price paid at each date

    macaulay = float(np.sum(weights * t / m))                      # years
    modified = macaulay / v                                         # % price change per 1.00 change in yield
    convexity = float(np.sum(cf * t * (t + 1) / v ** (t + 2)) / (m ** 2 * price))
    dv01 = float(modified * price * 0.0001)                        # $ change for a 1 basis point move

    # Numerical check: reprice at +/- 1 bp (the "bump and reprice" method from class)
    dy = 0.0001
    p_up = dirty_price(bond, ytm + dy)
    p_down = dirty_price(bond, ytm - dy)
    numerical_duration = (p_down - p_up) / (2 * price * dy)
    numerical_convexity = (p_up + p_down - 2 * price) / (price * dy ** 2)

    return {
        "dirty": float(price),
        "pv": pv,
        "weights": weights,
        "macaulay": macaulay,
        "modified": modified,
        "convexity": convexity,
        "dv01": dv01,
        "numerical_duration": numerical_duration,
        "numerical_convexity": numerical_convexity,
        "dv01_actual": (p_down - p_up) / 2,   # real average price change for a 1 bp move
    }


def rate_shock_table(bond, ytm, risk, shocks_bp):
    """Actual price after a yield shock vs. the duration and duration + convexity estimates."""
    p0 = risk["dirty"]
    rows = []
    for bp in shocks_bp:
        dy = bp / 10000
        actual = dirty_price(bond, ytm + dy)
        duration_est = p0 * (1 - risk["modified"] * dy)
        convexity_est = p0 * (1 - risk["modified"] * dy + 0.5 * risk["convexity"] * dy ** 2)
        rows.append({
            "Shock (bp)": bp,
            "New yield (%)": (ytm + dy) * 100,
            "Actual price": actual - bond["accrued"],
            "Actual change (%)": (actual / p0 - 1) * 100,
            "Duration estimate": duration_est - bond["accrued"],
            "Duration error": actual - duration_est,
            "Dur + Conv estimate": convexity_est - bond["accrued"],
            "Dur + Conv error": actual - convexity_est,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# Step 3: Treasury yield curve, G-spread and Z-spread
# ---------------------------------------------------------------

TENORS = np.array([1/12, 3/12, 6/12, 1, 2, 3, 5, 7, 10, 20, 30])
TENOR_LABELS = ["1M", "3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]
FRED_SERIES = ["DGS1MO", "DGS3MO", "DGS6MO", "DGS1", "DGS2", "DGS3",
               "DGS5", "DGS7", "DGS10", "DGS20", "DGS30"]

# Saved copy of the real curve (FRED, Nov 30 2026), used only if the download fails.
SAVED_CURVE_DATE = "2026-11-30"
SAVED_CURVE = [4.28, 4.32, 4.50, 4.64, 4.74, 4.74, 4.76, 4.83, 4.93, 5.35, 5.31]


def fetch_treasury_curve(timeout=8):
    """Download the latest U.S. Treasury par yield curve (in %) from FRED, the St. Louis Fed's free data service."""
    start = (date.today() - timedelta(days=45)).isoformat()
    url = ("https://fred.stlouisfed.org/graph/fredgraph.csv?id=" + ",".join(FRED_SERIES)
           + "&cosd=" + start)
    with urllib.request.urlopen(url, timeout=timeout) as response:
        text = response.read().decode("utf-8")
    table = pd.read_csv(io.StringIO(text), na_values=["."]).dropna()   # skip holidays
    if table.empty:
        raise ValueError("FRED returned no complete rows.")
    latest = table.iloc[-1]
    return str(latest.iloc[0]), [float(latest[s]) for s in FRED_SERIES]


def load_treasury_curve():
    """Try the live download; fall back to the saved curve so the calculator always works."""
    try:
        as_of, par = fetch_treasury_curve()
        return {"par": par, "source": f"Live U.S. Treasury curve from FRED, as of {as_of}"}
    except Exception as error:
        return {"par": list(SAVED_CURVE),
                "source": f"Saved Treasury curve from {SAVED_CURVE_DATE} (live download unavailable: {type(error).__name__})"}


def bootstrap_zero_curve(tenors, par_pct):
    """
    Turn Treasury par yields into zero (spot) rates, one semiannual step at a time.

    A par bond is priced at 100, so for each maturity:
        1 = (c/2) * (DF_1 + ... + DF_{n-1}) + (1 + c/2) * DF_n
    Solve for DF_n using the discount factors already found, then convert DF_n to a zero rate.
    Bills (under 6 months) pay no coupon, so their yields are already zero rates.
    """
    par = np.asarray(par_pct, dtype=float) / 100
    tenors = np.asarray(tenors, dtype=float)
    grid = np.arange(1, 61) / 2                      # 0.5, 1.0, ..., 30 years
    par_on_grid = np.interp(grid, tenors, par)
    discount = np.zeros(len(grid))
    for i, p in enumerate(par_on_grid):
        c = p / 2
        discount[i] = (1 - c * discount[:i].sum()) / (1 + c)
    zero_on_grid = 2 * (discount ** (-1 / (2 * grid)) - 1)   # semiannual compounding

    short = tenors < 0.5
    zero_times = np.concatenate([tenors[short], grid])
    zero_rates = np.concatenate([par[short], zero_on_grid])
    return zero_times, zero_rates


def price_off_curve(bond, zero_times, zero_rates, spread=0.0):
    """Discount each cash flow at the Treasury zero rate for its own date, plus a constant spread."""
    t = bond["years"]
    z = np.interp(t, zero_times, zero_rates) + spread
    return float(np.sum(bond["cash_flows"] / (1 + z / 2) ** (2 * t)))


def z_spread(bond, dirty, zero_times, zero_rates):
    """The single spread over the zero curve that makes the discounted cash flows equal the market price."""
    return bisection(lambda s: price_off_curve(bond, zero_times, zero_rates, s) - dirty, -0.5, 2.0)


def semiannual_equivalent(ytm, frequency):
    """Restate a yield with semiannual compounding, so it compares fairly with Treasury yields."""
    return 2 * ((1 + ytm / frequency) ** (frequency / 2) - 1)


def g_spread(bond, ytm, tenors, par_pct):
    """Bond yield minus the Treasury par yield at the same maturity (interpolated)."""
    years_to_maturity = bond["years"][-1]
    treasury = float(np.interp(years_to_maturity, tenors, np.asarray(par_pct) / 100))
    bond_yield = semiannual_equivalent(ytm, bond["frequency"])
    return bond_yield - treasury, treasury, bond_yield


# ---------------------------------------------------------------
# Step 4: One function that runs every calculation for a set of inputs
# ---------------------------------------------------------------

SHOCKS_BP = [-200, -100, -50, -25, 25, 50, 100, 200]


def analyze_bond(face, coupon_pct, frequency, settlement, maturity, day_count,
                 solve_for="price", ytm_pct=None, clean_input=None,
                 shock_bp=100, curve_par=None):
    """Everything the calculator shows, computed from the inputs. Rates are entered in %."""
    bond = bond_cash_flows(face, coupon_pct / 100, frequency, settlement, maturity, day_count)

    if solve_for == "price":
        ytm = ytm_pct / 100
    else:
        ytm = solve_ytm(bond, clean_input)

    risk = risk_measures(bond, ytm)
    dirty = risk["dirty"]

    shocks = sorted(set(SHOCKS_BP + ([shock_bp] if shock_bp else [])))
    shock_table = rate_shock_table(bond, ytm, risk, shocks)

    curve_par = list(SAVED_CURVE) if curve_par is None else list(curve_par)
    zero_times, zero_rates = bootstrap_zero_curve(TENORS, curve_par)
    g, treasury_yield, bond_yield_sa = g_spread(bond, ytm, TENORS, curve_par)
    risk_free_price = price_off_curve(bond, zero_times, zero_rates)

    return {
        "bond": bond,
        "solve_for": solve_for,
        "ytm": ytm,
        "dirty": dirty,
        "clean": dirty - bond["accrued"],
        "accrued": bond["accrued"],
        "risk": risk,
        "shock_bp": shock_bp,
        "shock_table": shock_table,
        "curve_par": curve_par,
        "zero_times": zero_times,
        "zero_rates": zero_rates,
        "g_spread": g,
        "treasury_yield": treasury_yield,
        "bond_yield_sa": bond_yield_sa,
        "z_spread": z_spread(bond, dirty, zero_times, zero_rates),
        "risk_free_price": risk_free_price,
    }


# ---------------------------------------------------------------
# Step 5: Check the math (AI can write code that runs but is wrong!)
# ---------------------------------------------------------------

def lecture_bond_price(face, coupon_rate, ytm, maturity, frequency):
    """The bond_price function exactly as written in the lecture notes."""
    coupon = face * coupon_rate / frequency
    N = int(maturity * frequency)
    price = 0
    for t in range(1, N + 1):
        cf = coupon
        if t == N:
            cf += face
        price += cf / (1 + ytm / frequency) ** t
    return price


def run_checks():
    """Compare the calculator against answers we know are right. Returns a table of PASS/FAIL."""
    checks = []

    def check(name, expected, got, tolerance):
        checks.append({"Check": name, "Expected": round(expected, 6), "Calculated": round(got, 6) + 0.0,
                       "Result": "PASS" if abs(expected - got) <= tolerance else "FAIL"})

    # 1. Lecture example: $1,000, 5% coupon, 6% YTM, 10 years, semiannual -> $925.61
    lecture_bond = bond_cash_flows(1000, 0.05, 2, date(2026, 6, 15), date(2036, 6, 15))
    check("Lecture example price ($925.61)", 925.61, round(clean_price(lecture_bond, 0.06), 2), 0.005)
    check("Matches lecture's bond_price()", lecture_bond_price(1000, 0.05, 0.06, 10, 2),
          clean_price(lecture_bond, 0.06), 1e-9)

    # 2. A bond whose coupon equals its yield sells at par on a coupon date
    par_bond = bond_cash_flows(1000, 0.06, 2, date(2026, 6, 15), date(2036, 6, 15))
    check("Par bond priced at face value", 1000, clean_price(par_bond, 0.06), 1e-9)

    # 3. Accrued interest by hand: 30/360, last coupon Oct 15, settle Dec 1 = 46 days of 180
    ai_bond = bond_cash_flows(1000, 0.05, 2, date(2026, 12, 1), date(2037, 4, 15))
    check("Accrued interest = 25 x 46/180", 25 * 46 / 180, ai_bond["accrued"], 1e-9)

    # 4. Price -> YTM -> price gives back the same number
    check("YTM solver round trip (YTM 6.37%)", 0.0637,
          solve_ytm(ai_bond, clean_price(ai_bond, 0.0637)), 1e-10)

    # 5. Duration and convexity formulas agree with the bump-and-reprice method
    r = risk_measures(ai_bond, 0.06)
    check("Modified duration: formula vs numerical", r["numerical_duration"], r["modified"], 1e-5)
    check("Convexity: formula vs numerical", r["numerical_convexity"], r["convexity"], 1e-3)
    check("DV01 vs actual 1 bp price change", r["dv01_actual"], r["dv01"], 1e-6)

    # 6. A zero-coupon bond's Macaulay duration equals its maturity
    zero_bond = bond_cash_flows(1000, 0.0, 2, date(2026, 6, 15), date(2036, 6, 15))
    check("Zero-coupon duration = 10 years", 10, risk_measures(zero_bond, 0.05)["macaulay"], 1e-9)

    # 7. On a flat 5% Treasury curve, Z-spread = G-spread = YTM - 5%
    flat = [5.0] * len(TENORS)
    zt, zr = bootstrap_zero_curve(TENORS, flat)
    p = dirty_price(lecture_bond, 0.065)
    check("Flat curve: Z-spread = 150 bp", 0.015, z_spread(lecture_bond, p, zt, zr), 1e-9)
    check("Flat curve: G-spread = 150 bp", 0.015, g_spread(lecture_bond, 0.065, TENORS, flat)[0], 1e-9)

    # 8. A bond priced exactly off the Treasury curve has zero Z-spread
    zt, zr = bootstrap_zero_curve(TENORS, SAVED_CURVE)
    check("Bond priced on the curve: Z-spread = 0", 0.0,
          z_spread(ai_bond, price_off_curve(ai_bond, zt, zr), zt, zr), 1e-9)

    # 9. Bootstrapping is consistent: a par bond on the curve prices at 100
    treasury_10y = bond_cash_flows(100, SAVED_CURVE[8] / 100, 2, date(2026, 6, 15), date(2036, 6, 15))
    check("10Y par Treasury reprices to 100", 100, price_off_curve(treasury_10y, zt, zr), 1e-6)

    return pd.DataFrame(checks)
