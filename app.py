import streamlit as st
import yfinance as yf
import pandas as pd

# Set up page config
st.set_page_config(page_title="India Index SIP Dashboard", layout="wide")
st.title("📉 Nifty Index Pullback Tracker — 52-Week Range Discount² Buy Logic")
st.caption("Checks where each index ETF's current price sits within its 52-week high/low range, turns that "
           "into a discount score, and allocates your monthly ₹20,000 budget across "
           "Nifty 50 / Next 50 / Midcap 150 — deeper pullbacks toward the yearly low get disproportionately "
           "more money, with Next 50 and Midcap 150 favored, and per-segment caps so one index can never eat "
           "the whole budget.")

# Index -> most liquid NSE-listed ETF proxy (raw indices aren't directly tradable)
INDEX_ETFS = {
    "Nifty 50": "NIFTYBEES.NS",
    "Nifty Next 50": "JUNIORBEES.NS",
    "Nifty Midcap 150": "MID150BEES.NS",
}

# ---- Configurable budget parameters ----
TOTAL_BUDGET = 20000.0   # ₹ hard cap across all three indices combined, this run

# The Range Discount % at which a segment's investment saturates to its own max cap.
# Discounts deeper than this are simply clipped at the cap; shallower ones scale down
# smoothly toward that segment's own floor. This is what makes a 5% dip and a 40% dip in
# the SAME segment land at very different rupee amounts instead of both jumping straight
# to the cap (or both landing at the same amount).
REFERENCE_DISCOUNT_PCT = 40.0

# ---- Per-segment floor + cap (min/max share of budget) ----
# Priority order: Nifty Next 50 > Midcap 150 > Nifty 50 — encoded directly as each
# segment's own min_share (what it gets the instant it shows ANY discount) and max_share
# (the ceiling it only reaches once its OWN discount hits REFERENCE_DISCOUNT_PCT). Every
# active segment scales continuously between its own floor and cap as its own discount
# deepens - a 5% dip and a 30% dip in the same segment will NOT get the same rupee amount.
SEGMENT_CONFIG = {
    "Nifty Next 50":    {"min_share": 0.05,  "max_share": 0.60},  # ₹1,000 floor .. ₹12,000 cap
    "Nifty Midcap 150": {"min_share": 0.04,  "max_share": 0.45},  # ₹800 floor .. ₹9,000 cap
    "Nifty 50":         {"min_share": 0.025, "max_share": 0.35},  # ₹500 floor .. ₹7,000 cap
}


@st.cache_data(ttl=60)  # Caches data for 60 seconds to optimize performance
def fetch_index_data(index_etfs):
    data_list = []
    for name, ticker in index_etfs.items():
        try:
            etf = yf.Ticker(ticker)
            # Last 1 year of daily prices
            hist = etf.history(period="1y")

            if hist.empty:
                continue

            close = hist['Close']
            current_price = close.iloc[-1]
            price_change = current_price - close.iloc[-2]
            pct_change = (price_change / close.iloc[-2]) * 100

            high_52w = close.max()
            low_52w = close.min()

            # Range Position: 100% = at the yearly high, 0% = at the yearly low
            span = high_52w - low_52w
            if span > 0:
                range_position = (current_price - low_52w) / span
            else:
                range_position = 1.0  # no range (flat price) -> treat as "at the high", no discount
            range_position = min(max(range_position, 0.0), 1.0)  # clip to [0, 1]

            # Range Discount = 1 - Range Position (closer to the 52W low -> bigger discount)
            range_discount_pct = (1.0 - range_position) * 100

            data_list.append({
                "Index": name,
                "Ticker": ticker,
                "Live Price": round(current_price, 2),
                "Daily Change": f"{price_change:+.2f} ({pct_change:+.2f}%)",
                "52W High": round(high_52w, 2),
                "52W Low": round(low_52w, 2),
                "Range Position %": round(range_position * 100, 2),
                "Range Discount %": round(range_discount_pct, 2),
            })
        except Exception:
            # Catch errors for missing tickers or down network
            continue

    return pd.DataFrame(data_list)


def allocate_budget(df: pd.DataFrame, total_budget: float,
                     segment_config: dict, reference_discount_pct: float) -> pd.DataFrame:
    """
    Per-segment floor-to-cap allocation driven by each segment's OWN 52-week range discount:

      severity_fraction_i = min( (Range Discount %_i / reference_discount_pct)^2 , 1.0 )
      target_i             = min_alloc_i + severity_fraction_i * (max_alloc_i - min_alloc_i)

    1. Every index has a discount score (0% at the 52W high, up to 100% at the 52W low).
       A segment is "active" as soon as its discount is > 0.
    2. Each active segment's target scales SMOOTHLY and MONOTONICALLY between its own floor
       (min_share * total_budget - what it gets the instant it shows any discount) and its
       own cap (max_share * total_budget - reached once its discount hits
       reference_discount_pct). Squaring means the ramp is gentle at first and steep near
       the cap, so deep corrections are rewarded disproportionately - but critically, this
       curve depends ONLY on that segment's own discount, not on how discounted the other
       segments happen to be. A 5% dip and a 30% dip in the same segment will not land at
       the same amount, and a lone discounted segment no longer jumps straight to its cap.
    3. Budget fit:
       - If every active segment's target fits within total_budget, each simply gets its own
         target; any leftover is reported as uninvested (nothing forces the full budget out
         the door if the dips aren't deep enough to warrant it).
       - If targets collectively exceed total_budget (possible since caps can sum past 100%
         of budget), every active segment is first guaranteed its own floor, then the
         remaining money is split across segments in proportion to their discretionary need
         (target_i - min_alloc_i) - so the deeper, more-discounted segments still get
         priority on the scarce rupees.
       - If even the floors alone exceed total_budget (rare - all three deeply active),
         floors themselves are scaled down proportionally.

    Returns the FULL input dataframe (every index, even ones with no buy) with
    "MinAllocation", "MaxAllocation", "SeverityFraction", "Target (₹)", "Invest (₹)" and
    "Signal" columns.
    """
    full = df.copy()
    full["MinShare"] = full["Index"].map(lambda i: segment_config[i]["min_share"])
    full["MaxShare"] = full["Index"].map(lambda i: segment_config[i]["max_share"])
    full["MinAllocation"] = (full["MinShare"] * total_budget).round(2)
    full["MaxAllocation"] = (full["MaxShare"] * total_budget).round(2)

    full["SeverityFraction"] = ((full["Range Discount %"] / reference_discount_pct) ** 2).clip(upper=1.0)
    full["Target (₹)"] = 0.0
    full["Invest (₹)"] = 0.0
    full["Signal"] = "⚪ NO BUY (at 52W high)"

    is_active = full["Range Discount %"] > 0
    full.loc[is_active, "Target (₹)"] = (
        full.loc[is_active, "MinAllocation"]
        + full.loc[is_active, "SeverityFraction"] * (full.loc[is_active, "MaxAllocation"] - full.loc[is_active, "MinAllocation"])
    ).round(2)

    active = full[is_active].copy()
    if not active.empty:
        total_target = active["Target (₹)"].sum()

        if total_target <= total_budget + 1e-6:
            # Budget comfortably covers every segment's own floor-to-cap target.
            final_invest = active["Target (₹)"]
        else:
            sum_min = active["MinAllocation"].sum()
            if sum_min >= total_budget:
                # Even guaranteeing every floor doesn't fit - scale floors down proportionally,
                # favoring the more severe dips slightly via severity-weighted scaling.
                weight = active["SeverityFraction"].clip(lower=0.01)
                final_invest = active["MinAllocation"] * (total_budget * weight / (active["MinAllocation"] * weight).sum())
            else:
                discretionary_pool = total_budget - sum_min
                discretionary_need = active["Target (₹)"] - active["MinAllocation"]
                total_need = discretionary_need.sum()
                if total_need > 1e-9:
                    disc_scale = discretionary_pool / total_need
                else:
                    disc_scale = 0.0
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

# Fetch and build data layout
with st.spinner("Fetching live market data..."):
    raw_df = fetch_index_data(INDEX_ETFS)

if not raw_df.empty:
    df = allocate_budget(raw_df, TOTAL_BUDGET, SEGMENT_CONFIG, REFERENCE_DISCOUNT_PCT)
    buys = df[df["Invest (₹)"] > 0]
    skipped = len(df) - len(buys)
    total_deploy = buys["Invest (₹)"].sum() if not buys.empty else 0.0
    uninvested = max(TOTAL_BUDGET - total_deploy, 0)

    if buys.empty:
        st.warning("Every index is currently trading right at (or above) its 52-week high. No buys this "
                   "month — full details for all indices are shown below.")
    else:
        deep_dips = (df["Range Discount %"] >= 50).sum()

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total to deploy this run", f"₹{total_deploy:,.2f}", delta=f"of ₹{TOTAL_BUDGET:,.0f} budget")
        m2.metric("Uninvested (barrier/carry forward)", f"₹{uninvested:,.2f}")
        m3.metric("Indices in this month's buy", f"{len(buys)}/{len(df)}")
        m4.metric("Deep dips (≥50% off 52W high)", int(deep_dips))

        if skipped:
            st.caption("ℹ️ Excluded index(es) are sitting exactly at their 52-week high (zero discount, "
                       "no buy signal this run).")

    st.divider()

    # ---------------- Mobile-friendly card layout (replaces a wide table) ----------------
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

            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Price", f"₹{row['Live Price']:,.2f}", row["Daily Change"])
            d2.metric("52W High", f"₹{row['52W High']:,.2f}")
            d3.metric("52W Low", f"₹{row['52W Low']:,.2f}")
            d4.metric("Range Discount", f"{row['Range Discount %']:.1f}%")

            if row["Range Discount %"] > 0:
                st.progress(min(row["SeverityFraction"], 1.0),
                            text=f"Floor → cap progress: {row['SeverityFraction']*100:.0f}% of the way "
                                 f"from ₹{row['MinAllocation']:,.0f} to ₹{row['MaxAllocation']:,.0f}")
            else:
                st.progress(0.0, text="No discount — sitting at/near the 52-week high")

    st.divider()
    st.subheader("📌 How the floor-to-cap, 52-week-range allocation works")
    st.markdown(
        f"""
        Each segment now scales **independently** along its own ₹ range as soon as it shows any
        discount — a shallow dip lands near that segment's floor, a deep dip climbs smoothly
        toward its own cap, and no segment ever jumps straight to its cap just because it
        happens to be the only one discounted.

        - **Range Position = (Current Price − 52W Low) / (52W High − 52W Low)** — 100% means
          trading at the yearly high, 0% means trading at the yearly low.
        - **Range Discount = 1 − Range Position** — the closer an index sits to its 52-week low,
          the larger its discount score.
        - **Each segment has its own floor and cap**, set as a share of the ₹{TOTAL_BUDGET:,.0f}
          budget: Nifty Next 50 ₹1,000 → ₹12,000, Nifty Midcap 150 ₹800 → ₹9,000, Nifty 50 ₹500 →
          ₹7,000. The floor is what it gets the instant it dips at all; the cap is the ceiling it
          only reaches at a deep correction.
        - **Severity fraction = min((Range Discount% / {REFERENCE_DISCOUNT_PCT:.0f}%)², 1.0)** — a
          segment's own discount is compared only to itself, not to how discounted the other
          segments are. Squaring means the ramp is gentle for small dips and steep as the
          discount deepens, saturating to 1.0 (full cap) once the discount reaches
          **{REFERENCE_DISCOUNT_PCT:.0f}%** off the 52-week high.
        - **Target (₹) = floor + severity fraction × (cap − floor)**, computed independently per
          segment — so a 5% dip and a 30% dip in the *same* segment land at very different rupee
          amounts.
        - **Budget fit:** if every active segment's target fits within ₹{TOTAL_BUDGET:,.0f}, each
          simply gets its own target and any leftover stays uninvested. If targets add up to more
          than the budget (possible since caps can sum past 100%), every active segment is first
          guaranteed its own floor, then the remaining money is split in proportion to how much
          *more* than their floor they were asking for — so the deeper corrections still get
          priority on the scarce discretionary rupees.
        - The view above always shows every segment's current price, 52-week high/low, range
          discount%, and its floor→cap progress bar — even in months with zero buys.
        """
    )

    st.caption(
        "Note: these are the most liquid NSE-listed ETF proxies for each index "
        "(NIFTYBEES, JUNIORBEES, MID150BEES). If you invest via direct mutual fund "
        "plans (e.g. UTI/Motilal) rather than these ETFs, 52-week ranges will track "
        "closely but not identically to these prices."
    )
else:
    st.error("Unable to load data. Please check your internet connection or try again.")
