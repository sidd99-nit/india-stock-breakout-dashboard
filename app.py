import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np

# Set up page config
st.set_page_config(page_title="India Index SIP Dashboard", layout="wide")
st.title("🪜 Yearly-Low AVWAP Staircase Strategy")
st.caption("Anchors a Volume-Weighted Average Price at each of the last 6 calendar years' lowest price "
           "(same anchoring rule as the 'Yearly-Low AVWAPs' TradingView indicator) — every additional line "
           "price is currently below bumps your monthly ₹20,000 allocation up a step, toward each segment's "
           "cap.")

# Index -> most liquid NSE-listed ETF proxy (raw indices aren't directly tradable)
INDEX_ETFS = {
    "Nifty 50": "NIFTYBEES.NS",
    "Nifty Next 50": "JUNIORBEES.NS",
    "Nifty Midcap 150": "MID150BEES.NS",
}

# ---- Configurable budget parameters ----
TOTAL_BUDGET = 20000.0   # ₹ hard cap across all three indices combined, this run

# ---- Per-segment floor + cap (min/max share of budget) ----
# Priority order: Nifty Next 50 > Midcap 150 > Nifty 50 - encoded as each segment's own
# floor (what it gets the moment even ONE AVWAP line is breached) and cap (reached once
# price is below EVERY available line).
SEGMENT_CONFIG = {
    "Nifty Next 50":    {"min_share": 0.05,  "max_share": 0.60},  # ₹1,000 floor .. ₹12,000 cap
    "Nifty Midcap 150": {"min_share": 0.04,  "max_share": 0.45},  # ₹800 floor .. ₹9,000 cap
    "Nifty 50":         {"min_share": 0.025, "max_share": 0.35},  # ₹500 floor .. ₹7,000 cap
}

# ---- Yearly-low AVWAP config (mirrors the "Yearly-Low AVWAPs" Pine Script indicator) ----
NUM_YEARS = 6              # current year + up to 5 prior years, same max as the indicator
LOOKBACK_PERIOD = "7y"     # fetch a little extra so the oldest year's anchor has full context

YEAR_LABELS_AGO = ["Current Year", "1 Year Ago", "2 Years Ago", "3 Years Ago", "4 Years Ago", "5 Years Ago"]


def get_yearly_low_anchors(df: pd.DataFrame, num_years: int = NUM_YEARS) -> list:
    """
    For each of the last `num_years` calendar years (current year back to current_year -
    num_years + 1), find that year's lowest LOW price and the first bar that touched it -
    exactly the anchor rule used by the "Yearly-Low AVWAPs" indicator. Returns oldest-first.
    """
    current_year = df.index[-1].year
    target_years = [current_year - i for i in range(num_years)]
    anchors = []
    for yr in target_years:
        year_mask = df.index.year == yr
        if not year_mask.any():
            continue
        year_data = df[year_mask]
        low_val = year_data['Low'].min()
        anchor_date = year_data[year_data['Low'] == low_val].index[0]  # first occurrence
        anchor_idx = df.index.get_loc(anchor_date)
        anchors.append({'year': yr, 'date': anchor_date, 'idx': anchor_idx, 'low_price': low_val})
    return sorted(anchors, key=lambda a: a['date'])


def compute_avwap_series(df: pd.DataFrame, anchor_idx: int) -> pd.Series:
    """
    Volume-weighted average price from the anchor bar to today. Falls back to an equal-weight
    (TWAP) average if volume is missing/zero for the window - thin ETF volume shouldn't
    silently produce a wrong AVWAP.
    """
    sub = df.iloc[anchor_idx:]
    typical_price = (sub['High'] + sub['Low'] + sub['Close']) / 3.0
    vol = sub['Volume']
    weight = vol.fillna(0) if vol.sum() > 0 else pd.Series(1.0, index=sub.index)
    cum_weight = weight.cumsum().replace(0, np.nan)
    return ((typical_price * weight).cumsum() / cum_weight).ffill()


@st.cache_data(ttl=300)
def fetch_and_score(index_etfs: dict):
    rows = []
    anchor_tables = {}
    full_history = {}

    for name, ticker in index_etfs.items():
        try:
            etf = yf.Ticker(ticker)
            hist = etf.history(period=LOOKBACK_PERIOD)

            if hist.empty or len(hist) < 200:
                continue

            close = hist['Close']
            current_price = close.iloc[-1]
            price_change = current_price - close.iloc[-2]
            pct_change = (price_change / close.iloc[-2]) * 100

            anchors = get_yearly_low_anchors(hist, NUM_YEARS)
            total_lines = len(anchors)

            breached_count = 0
            anchor_details = []
            for a in anchors:
                avwap_series = compute_avwap_series(hist, a['idx'])
                avwap_value = avwap_series.iloc[-1]
                is_below = current_price < avwap_value
                discount_pct = ((avwap_value - current_price) / avwap_value * 100.0) if is_below else 0.0
                if is_below:
                    breached_count += 1
                anchor_details.append({
                    "Year": a['year'],
                    "Anchor Date": a['date'].date().isoformat(),
                    "Year Low": round(a['low_price'], 2),
                    "AVWAP Today": round(avwap_value, 2),
                    "Status": "🔴 Price Below (line acts as resistance)" if is_below else "🟢 Price Above (reclaimed)",
                    "Discount %": round(discount_pct, 2),
                })

            breached_fraction = (breached_count / total_lines) if total_lines > 0 else 0.0
            avg_discount = (
                sum(a["Discount %"] for a in anchor_details if a["Status"].startswith("🔴")) / breached_count
                if breached_count > 0 else 0.0
            )

            rows.append({
                "Index": name,
                "Ticker": ticker,
                "Live Price": round(current_price, 2),
                "Daily Change": f"{price_change:+.2f} ({pct_change:+.2f}%)",
                "Lines Breached": breached_count,
                "Total Lines": total_lines,
                "Breached Fraction": round(breached_fraction, 3),
                "Avg Discount Below Breached Lines %": round(avg_discount, 2),
            })
            anchor_tables[name] = anchor_details
            full_history[name] = hist[['Open', 'High', 'Low', 'Close', 'Volume']].copy()

        except Exception:
            continue

    return pd.DataFrame(rows), anchor_tables, full_history


def allocate_budget(df: pd.DataFrame, total_budget: float, segment_config: dict) -> pd.DataFrame:
    """
    Per-segment floor-to-cap STAIRCASE allocation driven by how many yearly-low AVWAP lines
    price is currently below:

      target_i = floor_i + (Lines Breached_i / Total Lines_i) * (cap_i - floor_i)

    Every additional line breached bumps that segment's investment up one step toward its own
    cap - independent of how many lines the OTHER segments have breached. A segment below only
    1 of 6 lines lands near its floor; a segment below all 6 lands at its cap.

    Budget fit:
      - If every active segment's target fits within total_budget, each gets its own target;
        leftover is left uninvested.
      - If targets collectively exceed total_budget, every active segment is first guaranteed
        its own floor, then the remaining money is split in proportion to discretionary need
        (target_i - floor_i) - segments with more lines breached still get priority.
      - If even the floors alone exceed the budget, floors are scaled down proportionally.
    """
    full = df.copy()
    full["MinShare"] = full["Index"].map(lambda i: segment_config[i]["min_share"])
    full["MaxShare"] = full["Index"].map(lambda i: segment_config[i]["max_share"])
    full["MinAllocation"] = (full["MinShare"] * total_budget).round(2)
    full["MaxAllocation"] = (full["MaxShare"] * total_budget).round(2)

    full["Target (₹)"] = 0.0
    full["Invest (₹)"] = 0.0
    full["Signal"] = "⚪ NO BUY (0 lines breached)"

    is_active = full["Lines Breached"] > 0
    full.loc[is_active, "Target (₹)"] = (
        full.loc[is_active, "MinAllocation"]
        + full.loc[is_active, "Breached Fraction"] * (full.loc[is_active, "MaxAllocation"] - full.loc[is_active, "MinAllocation"])
    ).round(2)

    active = full[is_active].copy()
    if not active.empty:
        total_target = active["Target (₹)"].sum()

        if total_target <= total_budget + 1e-6:
            final_invest = active["Target (₹)"]
        else:
            sum_min = active["MinAllocation"].sum()
            if sum_min >= total_budget:
                weight = active["Breached Fraction"].clip(lower=0.01)
                final_invest = active["MinAllocation"] * (total_budget * weight / (active["MinAllocation"] * weight).sum())
            else:
                discretionary_pool = total_budget - sum_min
                discretionary_need = active["Target (₹)"] - active["MinAllocation"]
                total_need = discretionary_need.sum()
                disc_scale = (discretionary_pool / total_need) if total_need > 1e-9 else 0.0
                final_invest = active["MinAllocation"] + discretionary_need * disc_scale

        full.loc[active.index, "Invest (₹)"] = final_invest.round(2)
        full.loc[active.index, "Signal"] = "🟢 BUY"

    return full.sort_values("Invest (₹)", ascending=False).reset_index(drop=True)


# Dashboard controls
col1, col2, col3 = st.columns([1, 1, 4])
with col1:
    if st.button("🔄 Force Refresh"):
        st.cache_data.clear()
with col2:
    st.metric("Total budget", f"₹{TOTAL_BUDGET:,.0f}")

with st.spinner("Fetching data, anchoring VWAPs at each year's low..."):
    raw_df, anchor_tables, full_history = fetch_and_score(INDEX_ETFS)

if not raw_df.empty:
    df = allocate_budget(raw_df, TOTAL_BUDGET, SEGMENT_CONFIG)
    buys = df[df["Invest (₹)"] > 0]
    skipped = len(df) - len(buys)
    total_deploy = buys["Invest (₹)"].sum() if not buys.empty else 0.0
    uninvested = max(TOTAL_BUDGET - total_deploy, 0)

    if buys.empty:
        st.warning("Every index is currently trading above ALL of its yearly-low AVWAP lines. No buys this "
                   "month — full details for all indices are shown below.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Total to deploy this run", f"₹{total_deploy:,.2f}", delta=f"of ₹{TOTAL_BUDGET:,.0f} budget")
        m2.metric("Uninvested (carry forward)", f"₹{uninvested:,.2f}")
        m3.metric("Indices in this month's buy", f"{len(buys)}/{len(df)}")

        if skipped:
            st.caption("ℹ️ Excluded index(es) are trading above every one of their detected yearly-low "
                       "AVWAP lines — no rungs breached, so no buy signal this run.")

    st.divider()
    st.subheader("This month's buy plan")

    max_invest = df["Invest (₹)"].max()

    for _, row in df.iterrows():
        invest_amt = row["Invest (₹)"]
        if invest_amt > 0:
            frac = invest_amt / max_invest if max_invest > 0 else 0
            border_color = "#1b5e20" if frac >= 0.67 else ("#2e7d32" if frac >= 0.34 else "#455a64")
        else:
            border_color = "#555555"

        with st.container(border=True):
            top_left, top_right = st.columns([3, 2])
            with top_left:
                st.markdown(f"**{row['Index']}**  \n`{row['Ticker']}`")
                st.caption(row["Signal"])
            with top_right:
                st.markdown(
                    f"<div style='text-align:right; font-size:1.4rem; font-weight:700; color:{border_color};'>"
                    f"₹{invest_amt:,.2f}</div>",
                    unsafe_allow_html=True,
                )
                st.caption(f"Range: ₹{row['MinAllocation']:,.0f} → ₹{row['MaxAllocation']:,.0f}")

            d1, d2, d3 = st.columns(3)
            d1.metric("Price", f"₹{row['Live Price']:,.2f}", row["Daily Change"])
            d2.metric("Rungs Breached", f"{row['Lines Breached']} / {row['Total Lines']}")
            d3.metric("Avg Discount (breached lines)", f"{row['Avg Discount Below Breached Lines %']:.1f}%")

            if row["Total Lines"] > 0:
                st.progress(row["Lines Breached"] / row["Total Lines"],
                            text=f"Staircase progress: {row['Lines Breached']}/{row['Total Lines']} rungs "
                                 f"→ ₹{row['Invest (₹)']:,.0f} of ₹{row['MinAllocation']:,.0f}–₹{row['MaxAllocation']:,.0f} range")

            anchors = anchor_tables.get(row["Index"], [])
            if anchors:
                with st.expander(f"Yearly-low AVWAP breakdown ({len(anchors)} lines)"):
                    st.dataframe(pd.DataFrame(anchors), use_container_width=True, hide_index=True)

                    st.markdown("**Staircase preview** — what this segment would invest at each rung:")
                    floor_amt = row["MinAllocation"]
                    cap_amt = row["MaxAllocation"]
                    total_lines = row["Total Lines"]
                    preview_rows = []
                    for rung in range(0, total_lines + 1):
                        if rung == 0:
                            amt = 0.0
                        else:
                            fraction = rung / total_lines
                            amt = floor_amt + fraction * (cap_amt - floor_amt)
                        preview_rows.append({
                            "Rungs Breached": f"{rung} / {total_lines}",
                            "Investment (₹)": round(amt, 2),
                            "This is current level": "👉" if rung == row["Lines Breached"] else "",
                        })
                    st.dataframe(pd.DataFrame(preview_rows), use_container_width=True, hide_index=True)
                    st.caption("This preview shows each rung's standalone target for this segment. The "
                               "actual amount above may be lower if the budget is being squeezed across "
                               "multiple deeply-discounted segments at once (see the allocation section below).")
            else:
                st.caption("No yearly-low anchors could be detected for this index.")

    st.divider()
    st.subheader("📌 How the yearly-low AVWAP staircase works")
    st.markdown(
        f"""
        - **Anchors**: for each of the last **{NUM_YEARS} calendar years** (this year back
          through {NUM_YEARS - 1} years ago), find that year's single lowest price and the
          first bar that touched it — exactly the anchoring rule used by the "Yearly-Low
          AVWAPs" indicator. Each anchor gets its own Volume-Weighted Average Price computed
          from that bar all the way to today.
        - **Every time price goes below one more line, the stake goes up a step.** We count
          how many of those AVWAP lines sit ABOVE today's price (price is "below the line") —
          each one means that year's buyers are, on average, still underwater or breakeven,
          which is exactly why the pine script colors that line red.
        - **Each segment has its own staircase**, from its own floor (₹1,000 / ₹800 / ₹500 the
          moment even ONE line is breached) up to its own cap (₹12,000 / ₹9,000 / ₹7,000 once
          price is below ALL {NUM_YEARS} lines). The step size is even: breaching 3 of 6 lines
          gets you exactly halfway from floor to cap.
        - **Budget fit**: if every active segment's target fits in ₹{TOTAL_BUDGET:,.0f}, each
          gets its own target and any leftover stays uninvested. If targets add up to more
          (possible since caps can sum past 100%), every active segment is first guaranteed its
          floor, then the rest is split in proportion to how many rungs each has climbed past
          its floor — so segments breaching more lines still win priority on scarce rupees.
        - **Avg Discount %** (shown per card) is informational only — it tells you HOW deep the
          breached lines are on average, but doesn't drive the allocation itself; the step count
          does. If you'd rather blend depth into the score too (closer to the "confluence score"
          version), that's a one-line change.
        """
    )

    st.caption(
        "⚠️ **Volume caveat**: NIFTYBEES/JUNIORBEES/MID150BEES are ETFs with thinner, spikier "
        "volume than their underlying indices - the AVWAP falls back to an equal-weight (TWAP) "
        "average automatically if volume looks unusable for a given anchor. Note: these are the "
        "most liquid NSE-listed ETF proxies for each index; direct mutual fund NAVs "
        "(UTI/Motilal) will track closely but not identically."
    )
else:
    st.error("Unable to load data. Please check your internet connection or try again.")