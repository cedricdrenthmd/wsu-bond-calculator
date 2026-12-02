"""Charts and result panels for the Bond Calculator, in Wayne State green and gold.
Nothing financial happens here: these functions only draw what analyze_bond() calculated."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bond_math import TENORS, dirty_price

WSU_GREEN = "#0C5449"
WSU_GOLD = "#FFC82E"
WSU_GREEN_LIGHT = "#5E8C84"
WSU_TINT = "#EEF4F2"
GRAY = "#6B7A77"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#B9C7C4", "axes.linewidth": 0.9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#E3EBE9", "grid.linewidth": 0.8,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlecolor": WSU_GREEN,
    "axes.titlelocation": "left", "axes.titlepad": 12,
    "axes.labelcolor": "#33413F", "xtick.color": "#4A5654", "ytick.color": "#4A5654",
    "font.size": 10.5, "legend.frameon": False, "legend.fontsize": 9.5,
})

def money(x):
    x = 0.0 if round(x, 2) == 0 else x          # avoid showing "-$0.00"
    return f"-${abs(x):,.2f}" if x < 0 else f"${x:,.2f}"


def usd(x):
    """Dollar amount for chart labels (matplotlib would read two $ signs as a math formula)."""
    return money(x).replace("$", r"\$")


def plot_price_yield(res):
    """Actual price-yield curve vs. the duration and duration + convexity approximations."""
    bond, y0, p0, r = res["bond"], res["ytm"], res["dirty"], res["risk"]
    ai = bond["accrued"]
    yields = np.linspace(max(y0 - 0.04, 0.0), y0 + 0.04, 200)
    dy = yields - y0
    actual = np.array([dirty_price(bond, y) for y in yields]) - ai
    duration_line = p0 * (1 - r["modified"] * dy) - ai
    convexity_line = p0 * (1 - r["modified"] * dy + 0.5 * r["convexity"] * dy ** 2) - ai

    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    ax.plot(yields * 100, actual, color=WSU_GREEN, lw=2.8, label="Actual price", zorder=3)
    ax.plot(yields * 100, duration_line, color=GRAY, lw=1.6, ls="--", label="Duration-only estimate")
    ax.plot(yields * 100, convexity_line, color=WSU_GOLD, lw=2.2, ls=(0, (5, 2)),
            label="Duration + convexity estimate", zorder=2)
    ax.scatter([y0 * 100], [p0 - ai], s=110, color=WSU_GOLD, edgecolor=WSU_GREEN, lw=2, zorder=5,
               label="Current bond")
    ax.annotate(f"{y0*100:.2f}%  |  {usd(p0 - ai)}", (y0 * 100, p0 - ai),
                xytext=(-14, -14), textcoords="offset points", ha="right", va="top",
                color=WSU_GREEN, fontweight="bold")

    shock = res["shock_bp"] / 10000
    if shock and yields[0] <= y0 + shock <= yields[-1]:
        ys = y0 + shock
        ax.axvline(ys * 100, color=GRAY, lw=1, ls=":")
        a = dirty_price(bond, ys) - ai
        d = p0 * (1 - r["modified"] * shock) - ai
        ax.scatter([ys * 100] * 2, [a, d], s=36, color=[WSU_GREEN, GRAY], zorder=5)
        ax.annotate(f"{res['shock_bp']:+d} bp shock\nduration misses by {usd(a - d)}",
                    (ys * 100, a), xytext=(16, 26), textcoords="offset points", fontsize=9,
                    color="#33413F", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#D5E1DE"),
                    arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8))

    ax.set_title("Price-Yield Relationship")
    ax.set_xlabel("Yield to maturity (%)")
    ax.set_ylabel("Clean price ($)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def plot_shock_errors(res):
    """How far off each estimate is, for every rate shock."""
    table = res["shock_table"]
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    ax.bar(x - 0.2, table["Duration error"], width=0.4, color="#A9B6B3", label="Duration only")
    ax.bar(x + 0.2, table["Dur + Conv error"], width=0.4, color=WSU_GOLD, edgecolor=WSU_GREEN,
           lw=0.8, label="Duration + convexity")
    ax.axhline(0, color="#33413F", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{bp:+d}" for bp in table["Shock (bp)"]])
    ax.set_title("Estimation error: actual price minus estimate")
    ax.set_xlabel("Yield shock (basis points)")
    ax.set_ylabel("Error ($)")
    ax.legend(loc="upper center")
    fig.tight_layout()
    return fig


def plot_cash_flows(res):
    """Each payment next to what it is worth today; Macaulay duration is the balance point."""
    bond, r = res["bond"], res["risk"]
    t, cf, pv = bond["years"], bond["cash_flows"], r["pv"]
    spacing = 1 / bond["frequency"] if len(t) > 1 else 0.1 * t[-1]   # gap between payments
    width = min(0.38 * spacing, 0.03 * max(t[-1], 0.5))
    label_box = dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85)
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    ax.bar(t - width / 2, cf, width=width, color=WSU_GREEN, label="Cash flow")
    ax.bar(t + width / 2, pv, width=width, color=WSU_GOLD, label="Present value today")
    ax.axvline(r["macaulay"], color=WSU_GREEN, lw=1.4, ls="--")
    ax.plot([r["macaulay"]], [0], marker="^", markersize=16, color=WSU_GOLD,
            markeredgecolor=WSU_GREEN, clip_on=False, zorder=6)
    ax.annotate(f"Macaulay duration\n{r['macaulay']:.2f} years\n(balance point of the PVs)",
                (r["macaulay"], cf[-1] * 0.55), xytext=(-8, 0), textcoords="offset points",
                ha="right", color=WSU_GREEN, fontweight="bold", fontsize=9.5, bbox=label_box)
    ax.annotate(f"Final payment {usd(cf[-1])}\nworth {usd(pv[-1])} today", (t[-1], cf[-1]),
                xytext=(-10, -4), textcoords="offset points", ha="right", va="top", fontsize=9,
                bbox=label_box)
    ax.set_title("Cash-Flow Timeline")
    ax.set_xlabel("Years from settlement")
    ax.set_ylabel("Amount ($)")
    ax.set_xlim(0, t[-1] * 1.06 + width)
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def plot_yield_curve(res):
    """Treasury curve, the bond's yield, and the spread between them."""
    bond = res["bond"]
    maturity_years = bond["years"][-1]
    x_max = max(30, maturity_years + 1)
    grid = np.linspace(0, x_max, 300)
    zero = np.interp(grid, res["zero_times"], res["zero_rates"])

    fig, ax = plt.subplots(figsize=(9.6, 4.8))
    ax.plot(TENORS, res["curve_par"], color=WSU_GREEN, lw=2.4, marker="o", markersize=5,
            label="Treasury par yield curve")
    ax.plot(grid, zero * 100, color=WSU_GREEN_LIGHT, lw=1.4, ls="--", label="Treasury zero curve (bootstrapped)")
    ax.plot(grid, (zero + res["z_spread"]) * 100, color=WSU_GOLD, lw=1.8, ls=":",
            label="Zero curve + Z-spread")
    ty, by = res["treasury_yield"] * 100, res["bond_yield_sa"] * 100
    ax.scatter([maturity_years], [by], s=150, marker="*", color=WSU_GOLD, edgecolor=WSU_GREEN,
               lw=1.2, zorder=6, label="Your bond")
    ax.annotate("", xy=(maturity_years, by), xytext=(maturity_years, ty),
                arrowprops=dict(arrowstyle="<->", color="#33413F", lw=1.2))
    label_left = maturity_years > 0.8 * x_max
    ax.annotate(f"G-spread\n{res['g_spread']*10000:.0f} bp", (maturity_years, (by + ty) / 2),
                xytext=(-10 if label_left else 10, 0), textcoords="offset points", va="center",
                ha="right" if label_left else "left", color=WSU_GREEN, fontweight="bold")
    shifted = (zero + res["z_spread"]) * 100
    low = min(min(res["curve_par"]), by, ty, zero.min() * 100, shifted.min())
    high = max(max(res["curve_par"]), by, ty, zero.max() * 100, shifted.max())
    pad = max(0.4, (high - low) * 0.15)
    ax.set_ylim(low - pad, high + pad)
    ax.set_xlim(0, x_max)
    ax.set_title("Treasury Yield Curve and Your Bond")
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("Yield (%)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


# ---------- HTML panels ----------

CARD = ("background:white;border:1px solid #D5E1DE;border-top:4px solid {top};border-radius:8px;"
        "padding:10px 12px;position:relative;font-family:Helvetica,Arial,sans-serif;")

def card(label, value, note="", solved=False):
    badge = ("<span style='background:%s;color:%s;font-size:9px;vertical-align:middle;margin-left:6px;"
             "font-weight:700;padding:2px 6px;border-radius:9px;letter-spacing:.5px'>SOLVED</span>"
             % (WSU_GOLD, WSU_GREEN)) if solved else ""
    return (f"<div style='{CARD.format(top=WSU_GOLD if solved else WSU_GREEN)}'>"
            f"<div style='font-size:10.5px;letter-spacing:.6px;text-transform:uppercase;color:{GRAY}'>{label}</div>"
            f"<div style='font-size:22px;font-weight:700;color:{WSU_GREEN};margin:3px 0 1px'>{value}{badge}</div>"
            f"<div style='font-size:11px;color:#55625F'>{note}</div></div>")


def result_cards_html(res):
    b, r = res["bond"], res["risk"]
    solved_price = res["solve_for"] == "price"
    cards = [
        card("Clean price", money(res["clean"]), f"{res['clean'] / b['face'] * 100:.4f}% of face", solved_price),
        card("Yield to maturity", f"{res['ytm']*100:.4f}%", f"{b['frequency']}x per year compounding", not solved_price),
        card("Accrued interest", money(res["accrued"]),
             f"{b['accrued_days']:.0f} of {b['period_days']:.0f} days ({b['day_count']})"),
        card("Dirty (full) price", money(res["dirty"]), "clean + accrued = what you pay"),
        card("DV01", money(r["dv01"]), "price change per 1 bp move"),
        card("Macaulay duration", f"{r['macaulay']:.4f}", "years (weighted avg. timing)"),
        card("Modified duration", f"{r['modified']:.4f}", f"~{r['modified']:.2f}% price move per 1% yield"),
        card("Convexity", f"{r['convexity']:.4f}", "curvature of price-yield curve"),
        card("G-spread", f"{res['g_spread']*10000:.1f} bp", "over Treasury at same maturity"),
        card("Z-spread", f"{res['z_spread']*10000:.1f} bp", "over the whole zero curve"),
    ]
    grid = ("<div style='display:grid;grid-template-columns:repeat(auto-fill,minmax(165px,1fr));"
            "gap:10px;margin-bottom:6px'>" + "".join(cards) + "</div>")
    years = b["years"][-1]
    info = (f"<div style='font-size:11.5px;color:#55625F;font-family:Helvetica,Arial,sans-serif;margin:2px 2px 8px'>"
            f"{len(b['dates'])} payments left · {years:.2f} years to maturity · "
            f"previous coupon {b['previous_coupon']:%b %d, %Y} · next coupon {b['next_coupon']:%b %d, %Y} · "
            f"formula check: duration {r['modified']:.5f} vs. numerical {r['numerical_duration']:.5f}, "
            f"convexity {r['convexity']:.3f} vs. {r['numerical_convexity']:.3f}</div>")
    return grid + info


def error_html(message):
    return (f"<div style='background:#FFF6D6;border:1px solid {WSU_GOLD};border-left:6px solid {WSU_GOLD};"
            f"border-radius:8px;padding:14px 16px;color:#3B3A2E;font-family:Helvetica,Arial,sans-serif'>"
            f"<b style='color:{WSU_GREEN}'>Check your inputs:</b> {message}</div>")


TABLE_CSS = ("border-collapse:collapse;font-family:Helvetica,Arial,sans-serif;font-size:12px;width:100%;")
TH = f"background:{WSU_GREEN};color:white;padding:7px 9px;text-align:right;font-weight:600;"
TD = "padding:6px 9px;text-align:right;border-bottom:1px solid #E3EBE9;"

def shock_table_html(res):
    table = res["shock_table"]
    head = "".join(f"<th style='{TH}'>{c}</th>" for c in table.columns)
    rows = []
    for _, row in table.iterrows():
        custom = int(row["Shock (bp)"]) == res["shock_bp"]
        bg = f"background:{WSU_TINT};font-weight:700;" if custom else ""
        cells = [f"{int(row['Shock (bp)']):+d}", f"{row['New yield (%)']:.2f}%",
                 money(row["Actual price"]), f"{row['Actual change (%)']:+.2f}%",
                 money(row["Duration estimate"]), money(row["Duration error"]),
                 money(row["Dur + Conv estimate"]), money(row["Dur + Conv error"])]
        rows.append("<tr>" + "".join(f"<td style='{TD}{bg}'>{c}</td>" for c in cells) + "</tr>")
    note = (f"<div style='font-size:11.5px;color:#55625F;margin-top:6px;font-family:Helvetica,Arial,sans-serif'>"
            f"Highlighted row = your custom shock from the slider ({res['shock_bp']:+d} bp). "
            f"Duration alone always under-estimates the price (positive error) because the real curve bends upward. "
            f"Adding convexity removes most of that error.</div>")
    return f"<table style='{TABLE_CSS}'><tr>{head}</tr>{''.join(rows)}</table>{note}"


def cash_flow_table_html(res):
    b, r = res["bond"], res["risk"]
    head = "".join(f"<th style='{TH}'>{c}</th>" for c in
                   ["#", "Date", "Years", "Cash flow", "Discount factor", "Present value", "Weight", "Weight x years"])
    rows = []
    discount_factors = (1 + res["ytm"] / b["frequency"]) ** -b["periods"]
    rows_data = zip(b["dates"], b["years"], b["cash_flows"], discount_factors, r["pv"], r["weights"])
    for i, (d, t, cf, df, pv, w) in enumerate(rows_data, 1):
        cells = [i, f"{d:%b %d, %Y}", f"{t:.3f}", money(cf), f"{df:.5f}", money(pv), f"{w*100:.2f}%", f"{w*t:.4f}"]
        rows.append("<tr>" + "".join(f"<td style='{TD}'>{c}</td>" for c in cells) + "</tr>")
    total_cells = ["", "Total", "", money(b["cash_flows"].sum()), "", money(res["dirty"]),
                   "100.00%", "%.4f" % r["macaulay"]]
    bold = TD + "font-weight:700;"
    total = "<tr>" + "".join("<td style='%s'>%s</td>" % (bold, c) for c in total_cells) + "</tr>"
    return (f"<div style='max-height:280px;overflow-y:auto;border:1px solid #E3EBE9;border-radius:6px'>"
            f"<table style='{TABLE_CSS}'><tr>{head}</tr>{''.join(rows)}{total}</table></div>"
            f"<div style='font-size:11.5px;color:#55625F;margin-top:6px;font-family:Helvetica,Arial,sans-serif'>"
            f"Sum of the present values = dirty price. Sum of (weight x years) = Macaulay duration.</div>")


def spread_summary_html(res, source):
    rf, dirty = res["risk_free_price"], res["dirty"]
    cards = [
        card("Treasury yield", f"{res['treasury_yield']*100:.3f}%", f"interpolated at {res['bond']['years'][-1]:.2f} yrs"),
        card("Your bond's yield", f"{res['bond_yield_sa']*100:.3f}%", "semiannual basis, like Treasuries"),
        card("G-spread", f"{res['g_spread']*10000:.1f} bp", "yield minus Treasury yield"),
        card("Z-spread", f"{res['z_spread']*10000:.1f} bp", "constant spread over zero curve"),
        card("Risk-free price", money(rf), "same cash flows, Treasury rates"),
        card("Price of risk", money(rf - dirty), "risk-free price minus actual price"),
    ]
    grid = ("<div style='display:grid;grid-template-columns:repeat(auto-fill,minmax(165px,1fr));gap:10px'>"
            + "".join(cards) + "</div>")
    z_bp = res["z_spread"] * 10000
    if z_bp >= 0.5:
        story = (f"Investors demand <b>{z_bp:.0f} bp</b> per year above U.S. Treasuries to hold this bond. "
                 f"If the bond were as safe as a Treasury it would be worth {money(rf)}; "
                 f"the market pays {money(dirty)}, a discount of {money(rf - dirty)} for its extra risk.")
    elif z_bp <= -0.5:
        story = (f"This bond yields <b>{-z_bp:.0f} bp less</b> than U.S. Treasuries, so the market treats it as "
                 f"safer than (or more in demand than) a Treasury: it pays {money(dirty)}, "
                 f"{money(dirty - rf)} more than the Treasury-equivalent price of {money(rf)}.")
    else:
        story = (f"This bond is priced almost exactly like a U.S. Treasury: {money(dirty)} vs. "
                 f"{money(rf)} on the Treasury curve.")
    text = (f"<div style='font-size:12px;color:#33413F;margin:8px 2px;font-family:Helvetica,Arial,sans-serif;line-height:1.5'>"
            f"{story}<br><span style='color:{GRAY}'>Curve source: {source}</span></div>")
    return grid + text
