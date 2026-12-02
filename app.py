"""
Wayne State University Bond Calculator (Streamlit web app).

Run it on your own computer with:   streamlit run app.py
The bond math is in bond_math.py and the charts are in charts.py.
"""
import base64
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from bond_math import (SAVED_CURVE, SAVED_CURVE_DATE, TENOR_LABELS, analyze_bond,
                       fetch_treasury_curve, run_checks, shift_months)
from charts import (GRAY, WSU_GOLD, WSU_GREEN, cash_flow_table_html, error_html,
                    plot_cash_flows, plot_price_yield, plot_shock_errors, plot_yield_curve,
                    result_cards_html, shock_table_html, spread_summary_html)

HERE = Path(__file__).parent
LOGO = HERE / "wsu_logo.png"
FREQUENCIES = {"Annual": 1, "Semiannual": 2, "Quarterly": 4}
DAY_COUNTS = {"30/360 (corporate)": "30/360", "Actual/Actual (Treasury)": "ACT/ACT"}
EARLIEST, LATEST = date(1990, 1, 1), date(2100, 12, 31)

st.set_page_config(page_title="Bond Calculator | Wayne State University", page_icon=str(LOGO),
                   layout="wide")
st.html("""<style>
  .block-container {padding-top: 4.4rem;}
  section[data-testid="stSidebar"] {border-right: 5px solid #FFC82E;}
</style>""")


# ---------- Treasury curve (downloaded once an hour, shared by all visitors) ----------

@st.cache_data(ttl=3600, show_spinner="Downloading today's Treasury curve...")
def latest_curve():
    try:
        as_of, par = fetch_treasury_curve()
        return {"par": par, "source": f"Live U.S. Treasury curve from FRED, as of {as_of}"}
    except Exception as error:
        return {"par": list(SAVED_CURVE),
                "source": f"Saved Treasury curve from {SAVED_CURVE_DATE} "
                          f"(live download unavailable: {type(error).__name__})"}


@st.cache_data
def checks_table():
    return run_checks()


# ---------- starting values ----------

today = date.today()
defaults = {
    "face": 1000.0, "coupon": 5.0, "frequency": "Semiannual",
    "settlement": today, "term": 10,
    "maturity": shift_months(date(today.year + 10, today.month, 15), 4),
    "day_count": "30/360 (corporate)", "mode": "Price", "ytm": 6.0, "price": 950.0, "shock": 100,
    "curve_version": 0, "curve_base": None,
}
for key, value in defaults.items():
    st.session_state.setdefault(key, value)
if st.session_state.curve_base is None:
    st.session_state.curve_base = latest_curve()


# ---------- callbacks: keep related inputs in sync ----------

def on_term():
    """Moving the term slider keeps the coupon month/day and changes the maturity year."""
    s, m = st.session_state.settlement, st.session_state.maturity
    if s is None or m is None:
        return
    new = shift_months(m, 12 * (s.year + st.session_state.term - m.year))
    if new <= s:
        new = shift_months(new, 12)
    st.session_state.maturity = min(new, LATEST)


def on_dates():
    s, m = st.session_state.settlement, st.session_state.maturity
    if s is not None and m is not None and m > s:
        st.session_state.term = int(min(max(round((m - s).days / 365.25), 1), 40))


def on_mode():
    """Carry the current answer over, so switching modes keeps the same bond."""
    last = st.session_state.get("last_result")
    if not last:
        return
    if st.session_state.mode == "Yield (YTM)":
        st.session_state.price = round(last["clean"], 2)
    else:
        st.session_state.ytm = round(min(max(last["ytm"] * 100, 0.0), 20.0), 2)


def download_curve():
    latest_curve.clear()
    st.session_state.curve_base = latest_curve()
    st.session_state.curve_version += 1


def use_saved_curve():
    st.session_state.curve_base = {"par": list(SAVED_CURVE),
                                   "source": f"Saved Treasury curve from {SAVED_CURVE_DATE}"}
    st.session_state.curve_version += 1


def section(title):
    st.html(f"<div style='font-size:12px;font-weight:700;color:{WSU_GREEN};text-transform:uppercase;"
            f"letter-spacing:.8px;border-bottom:2px solid {WSU_GOLD};padding:6px 0 3px;margin:4px 0 2px'>"
            f"{title}</div>")


def show(fig, where=st):
    where.pyplot(fig)
    plt.close(fig)


# ---------- header ----------

logo_b64 = base64.b64encode(LOGO.read_bytes()).decode()
st.html(f"""
<div style="background:linear-gradient(120deg,{WSU_GREEN} 0%,#083F37 100%);border-bottom:6px solid {WSU_GOLD};
            border-radius:10px;padding:16px 22px;display:flex;align-items:center;gap:18px;
            font-family:Helvetica,Arial,sans-serif">
  <img src="data:image/png;base64,{logo_b64}" style="height:62px;width:auto" alt="Wayne State University logo">
  <div>
    <div style="color:white;font-size:28px;font-weight:700;letter-spacing:.3px">Bond Calculator</div>
    <div style="color:{WSU_GOLD};font-size:13px;font-weight:600;letter-spacing:1.2px;text-transform:uppercase">
      Wayne State University</div>
    <div style="color:#CFE0DC;font-size:12px;margin-top:2px">
      Price &amp; yield · duration · convexity · DV01 · accrued interest · Treasury spreads</div>
  </div>
</div>""")


# ---------- inputs (left sidebar) ----------

with st.sidebar:
    st.image(str(LOGO), width=56)
    st.markdown(f"<span style='color:{GRAY};font-size:13px'>Change any input; everything updates instantly.</span>",
                unsafe_allow_html=True)
    section("Bond")
    st.number_input("Face value ($)", min_value=1.0, step=100.0, format="%.2f", key="face")
    st.slider("Coupon rate (%)", 0.0, 15.0, step=0.125, format="%.3f", key="coupon")
    st.selectbox("Coupon frequency", list(FREQUENCIES), key="frequency")

    section("Dates")
    st.date_input("Settlement date", min_value=EARLIEST, max_value=LATEST, key="settlement",
                  on_change=on_dates, format="MM/DD/YYYY")
    st.slider("Term (years)", 1, 40, key="term", on_change=on_term,
              help="Quick way to move the maturity date. Use the date box below for an exact date.")
    st.date_input("Maturity date", min_value=EARLIEST, max_value=LATEST, key="maturity",
                  on_change=on_dates, format="MM/DD/YYYY")
    st.selectbox("Day count", list(DAY_COUNTS), key="day_count",
                 help="30/360 treats every month as 30 days (corporate bonds). "
                      "Actual/Actual counts real calendar days (Treasuries).")

    section("Solve for")
    st.radio("Solve for", ["Price", "Yield (YTM)"], key="mode", horizontal=True, on_change=on_mode,
             label_visibility="collapsed")
    if st.session_state.mode == "Price":
        st.slider("Yield to maturity (%)", 0.0, 20.0, step=0.01, format="%.2f", key="ytm")
        st.caption("Enter the yield; the calculator finds the price.")
    else:
        st.number_input("Market clean price ($)", min_value=0.01, step=1.0, format="%.2f", key="price")
        st.caption(f"= {st.session_state.price / st.session_state.face * 100:.2f}% of face value. "
                   "Enter the market price; the calculator finds the yield.")

    section("Scenario")
    st.slider("Rate shock (bp)", -300, 300, step=5, key="shock",
              help="Used in the Rate Shocks table and marked on the Price-Yield chart.")


# ---------- results ----------

cards = st.container()
tabs = st.tabs(["Price-Yield Curve", "Rate Shocks", "Cash Flows", "Curve & Spreads", "How it works"])

# The Treasury curve can be edited in its tab, so read that table before calculating.
with tabs[3]:
    curve_results = st.container()
    section("Treasury par yields (%): edit any value to test your own curve")
    base = st.session_state.curve_base
    edited = st.data_editor(
        pd.DataFrame([base["par"]], columns=TENOR_LABELS),
        key=f"curve_editor_{st.session_state.curve_version}", hide_index=True, width="stretch",
        column_config={t: st.column_config.NumberColumn(t, format="%.2f", min_value=-5.0, max_value=30.0,
                                                        step=0.01) for t in TENOR_LABELS})
    b1, b2, _ = st.columns([1.3, 1.1, 3])
    b1.button("Download latest curve", icon=":material/download:", on_click=download_curve)
    b2.button("Use saved curve", on_click=use_saved_curve)

curve_par = [float(v) for v in edited.iloc[0].tolist()]
source = base["source"] if curve_par == [float(v) for v in base["par"]] else "Your edited curve"

try:
    if any(pd.isna(v) for v in curve_par):
        raise ValueError("Every Treasury yield in the curve table needs a number.")
    res = analyze_bond(st.session_state.face, st.session_state.coupon,
                       FREQUENCIES[st.session_state.frequency], st.session_state.settlement,
                       st.session_state.maturity, DAY_COUNTS[st.session_state.day_count],
                       "price" if st.session_state.mode == "Price" else "ytm",
                       ytm_pct=st.session_state.ytm, clean_input=st.session_state.price,
                       shock_bp=st.session_state.shock, curve_par=curve_par)
except ValueError as error:
    cards.html(error_html(str(error)))
    st.stop()

st.session_state.last_result = {"clean": res["clean"], "ytm": res["ytm"]}
cards.html(result_cards_html(res))

with tabs[0]:
    show(plot_price_yield(res))
    st.caption("The green curve is the real price at each yield. Duration draws a straight line touching it "
               "at today's yield; adding convexity bends that line to follow the curve.")

with tabs[1]:
    st.html(shock_table_html(res))
    show(plot_shock_errors(res))

with tabs[2]:
    show(plot_cash_flows(res))
    st.html(cash_flow_table_html(res))

curve_results.html(spread_summary_html(res, source))
show(plot_yield_curve(res), curve_results)

with tabs[4]:
    st.markdown(r"""
#### The formulas
**Price** = present value of every remaining payment, with $m$ coupons per year and payment $k$ arriving $t_k$ periods from today:
""")
    st.latex(r"P_{dirty} = \sum_k \frac{CF_k}{(1+y/m)^{t_k}} \qquad P_{clean} = P_{dirty} - \text{Accrued interest}")
    st.latex(r"\text{Accrued interest} = C \times \frac{\text{days since last coupon}}{\text{days in coupon period}}")
    st.latex(r"D_{Mac} = \frac{1}{P}\sum_k \frac{t_k}{m} PV_k \qquad D_{Mod} = \frac{D_{Mac}}{1+y/m} \qquad "
             r"\text{DV01} = D_{Mod} \times P \times 0.0001")
    st.latex(r"\text{Convexity} = \frac{1}{P\,m^2}\sum_k \frac{CF_k\, t_k (t_k+1)}{(1+y/m)^{t_k+2}} \qquad "
             r"\frac{\Delta P}{P} \approx -D_{Mod}\,\Delta y + \tfrac{1}{2}\,\text{Convexity}\,(\Delta y)^2")
    st.markdown(r"""
* **Yield from a price:** there is no direct formula, so the calculator uses *bisection*: it keeps halving the
  range of possible yields until the price matches to a fraction of a cent.
* **G-spread:** bond yield minus the Treasury yield at the same maturity.
* **Z-spread:** the one constant spread that, added to the Treasury zero rate for *each* payment date, makes the
  discounted cash flows equal the market price. Zero rates come from *bootstrapping* the Treasury par curve.

#### Checking the math
AI can write code that runs but uses the wrong formula, so the calculator is tested against known answers,
including the lecture example (\$1,000 face, 5% coupon, 6% yield, 10 years, semiannual = **\$925.61**).
""")
    table = checks_table()
    passed = int((table["Result"] == "PASS").sum())
    st.success(f"{passed} of {len(table)} checks passed")
    st.dataframe(table, hide_index=True, width="stretch", height=(len(table) + 1) * 35 + 3)

    st.markdown("#### The Python code")
    for name, label in [("bond_math.py", "Bond math (all the finance)"), ("charts.py", "Charts and panels"),
                        ("app.py", "Web page layout")]:
        with st.expander(f"{label}: {name}"):
            st.code((HERE / name).read_text(), language="python")

st.caption("Built in Python with NumPy, pandas, matplotlib and Streamlit · Treasury data: FRED, "
           "Federal Reserve Bank of St. Louis · Assumes an option-free, fixed-coupon bond.")
