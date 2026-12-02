# Bond Calculator · Wayne State University

A Python web app that prices a bond and measures its interest-rate risk and credit spread.

- **Price or yield to maturity:** enter one, get the other.
- **Risk:** Macaulay and modified duration, convexity, DV01, accrued interest, clean and dirty price.
- **Charts:** the price-yield curve with duration and convexity estimates, a rate-shock table, and a cash-flow timeline.
- **Spreads:** today's U.S. Treasury curve (from FRED), bootstrapped zero rates, G-spread and Z-spread.

| File | What it holds |
|---|---|
| `bond_math.py` | All of the finance calculations, plus 13 checks against known answers |
| `charts.py` | Charts and result panels |
| `app.py` | The web page (Streamlit) |

Run it on your own computer:

```bash
pip install -r requirements.txt
streamlit run app.py
```
