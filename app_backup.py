import streamlit as st
import yfinance as yf
import pandas as pd

# Set up page config
st.set_page_config(page_title="India Index SIP Dashboard", layout="wide")
st.title("📉 Nifty Index Pullback Tracker — Discount²-Weighted Buy Logic")
st.caption("Checks each index ETF's discount from its 200-day moving average and allocates your monthly "
           "₹20,000 budget across Nifty 50 / Next 50 / Midcap 150 — deeper dips get more money, with "
           "Next 50 and Midcap 150 favored, and per-segment caps so one index can never eat the whole budget.")

# Index -> most liquid NSE-listed ETF proxy (raw indices aren't directly tradable)
INDEX_ETFS = {
    "Nifty 50": "NIFTYBEES.NS",
    "Nifty Next 50": "JUNIORBEES.NS",
    "Nifty Midcap 150": "MID150BEES.NS",
}

# ---- Configurable budget parameters ----
TOTAL_BUDGET = 20000.0   # ₹ hard cap across all three indices combined, this run
MIN_ALLOCATION = 500.0   # ₹ floor - if an index's share falls below this, drop it and
                         # redistribute its money among the remaining discounted indices
MA_WINDOW = 200           # moving average window (days) used as the "fair value" reference

# ---- Per-segment priority weighting + barrier (max share of budget) ----
# Priority order: Nifty Next 50 > Midcap 150 > Nifty 50.
# weight_multiplier scales up the discount² score for that segment (higher = wins more
# of the pool when several segments are discounted).
# max_share caps the % of TOTAL_BUDGET any single segment can absorb in one run, so a
# single discounted segment can never swallow the whole ₹20,000 while the others show
# no buy signal - the higher-priority segment simply gets a higher cap.
SEGMENT_CONFIG = {
    "Nifty Next 50":    {"weight_multiplier": 1.5,  "max_share": 0.60},  # up to ₹12,000
    "Nifty Midcap 150": {"weight_multiplier": 1.25, "max_share": 0.45},  # up to ₹9,000
    "Nifty 50":         {"weight_multiplier": 1.0,  "max_share": 0.35},  # up to ₹7,000
}


@st.cache_data(ttl=60)  # Caches data for 60 seconds to optimize performance
def fetch_index_data(index_etfs, ma_window):
    data_list = []
    for name, ticker in index_etfs.items():
        try:
            etf = yf.Ticker(ticker)
            # Fetch extra history so the rolling MA_WINDOW average is fully populated
            hist = etf.history(period=f"{ma_window + 30}d")

            if len(hist) < ma_window:
                continue

            close = hist['Close']

            # N-day simple moving average
            ma_value = close.rolling(window=ma_window).mean().iloc[-1]

            # Get current price
            current_price = close.iloc[-1]
            price_change = current_price - close.iloc[-2]
            pct_change = (price_change / close.iloc[-2]) * 100

            # % discount from the moving average (positive = how far below the MA)
            pct_discount = ((ma_value - current_price) / ma_value) * 100
            pct_discount = max(pct_discount, 0.0)  # clip negative (price above MA) to 0

            data_list.append({
                "Index": name,
                "Ticker": ticker,
                "Live Price": round(current_price, 2),
                "Daily Change": f"{price_change:+.2f} ({pct_change:+.2f}%)",
                f"{ma_window}-Day MA": round(ma_value, 2),
                "Discount From MA %": round(pct_discount, 2),
            })
        except Exception:
            # Catch errors for missing tickers or down network
            continue

    return pd.DataFrame(data_list)


def allocate_budget(df: pd.DataFrame, total_budget: float, min_allocation: float,
                     segment_config: dict) -> pd.DataFrame:
    """
    Priority-weighted, capped, squared-discount allocation:

      weight_i = (discount%_i)^2 * segment_weight_multiplier_i

    1. Only indices with a positive discount (price below their MA) are "active" this month.
    2. Active indices split TOTAL_BUDGET proportionally to weight_i.
    3. BARRIER: no segment can receive more than its max_share * TOTAL_BUDGET, regardless of
       how few segments are active. If a segment's proportional share would exceed its cap,
       it's fixed at the cap and the remaining budget is re-split among the other active
       segments (iterated until no cap is violated).
    4. Any segment whose share still falls below min_allocation is dropped (no buy this month)
       and its slice is redistributed among the remaining active, uncapped segments.
    5. If capping leaves money that no active segment is allowed to absorb (e.g. only one
       segment is discounted and it's already at its cap), that leftover is reported as
       "Uninvested this month" rather than force-fed into a segment with no discount.

    Returns the FULL input dataframe (every index, even ones with no buy) with an
    "Invest (₹)" column (0 for excluded indices) and a "Signal" column.
    """
    full = df.copy()
    full["CategoryWeight"] = full["Index"].map(lambda i: segment_config[i]["weight_multiplier"])
    full["MaxShare"] = full["Index"].map(lambda i: segment_config[i]["max_share"])
    full["MaxAllocation"] = (full["MaxShare"] * total_budget).round(2)
    full["Weight"] = (full["Discount From MA %"] ** 2) * full["CategoryWeight"]
    full["Invest (₹)"] = 0.0
    full["Signal"] = "⚪ NO BUY (at/above MA)"

    working = full[full["Weight"] > 0].copy().reset_index(drop=True)
    fixed_allocations = {}  # ticker -> capped allocation (₹)
    pool_budget = total_budget

    while not working.empty:
        total_weight = working["Weight"].sum()
        working["Invest (₹)"] = (working["Weight"] / total_weight) * pool_budget

        # --- Enforce per-segment cap (barrier) ---
        over_cap = working[working["Invest (₹)"] > working["MaxAllocation"] + 1e-6]
        if not over_cap.empty:
            for _, row in over_cap.iterrows():
                fixed_allocations[row["Ticker"]] = row["MaxAllocation"]
            pool_budget = total_budget - sum(fixed_allocations.values())
            working = working[~working["Ticker"].isin(fixed_allocations.keys())].reset_index(drop=True)
            continue

        # --- Enforce minimum allocation floor ---
        below_min = working[working["Invest (₹)"] < min_allocation]
        if not below_min.empty and len(working) > 1:
            working = working[working["Invest (₹)"] >= min_allocation].reset_index(drop=True)
            continue

        break

    # Combine capped + final proportional allocations
    for _, row in working.iterrows():
        fixed_allocations[row["Ticker"]] = round(row["Invest (₹)"], 2)

    active_tickers = set(full.loc[full["Weight"] > 0, "Ticker"])
    bought_tickers = set(t for t, amt in fixed_allocations.items() if amt > 0)
    dropped_for_min = active_tickers - bought_tickers

    for ticker, amt in fixed_allocations.items():
        full.loc[full["Ticker"] == ticker, "Invest (₹)"] = round(amt, 2)
        full.loc[full["Ticker"] == ticker, "Signal"] = "🟢 BUY"

    full.loc[full["Ticker"].isin(dropped_for_min), "Signal"] = "⚪ NO BUY (below min allocation)"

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
    raw_df = fetch_index_data(INDEX_ETFS, MA_WINDOW)

if not raw_df.empty:
    df = allocate_budget(raw_df, TOTAL_BUDGET, MIN_ALLOCATION, SEGMENT_CONFIG)
    buys = df[df["Invest (₹)"] > 0]
    skipped = len(df) - len(buys)
    total_deploy = buys["Invest (₹)"].sum() if not buys.empty else 0.0
    uninvested = max(TOTAL_BUDGET - total_deploy, 0)

    if buys.empty:
        st.warning(f"No index is currently trading below its {MA_WINDOW}-day moving average. No buys this month — "
                   f"full details for all indices are shown below.")
    else:
        deep_dips = (df["Discount From MA %"] >= 8).sum()

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total to deploy this run", f"₹{total_deploy:,.2f}", delta=f"of ₹{TOTAL_BUDGET:,.0f} budget")
        m2.metric("Uninvested (barrier/carry forward)", f"₹{uninvested:,.2f}")
        m3.metric("Indices in this month's buy", f"{len(buys)}/{len(df)}")
        m4.metric("Deep dips (≥8% discount)", int(deep_dips))

        if skipped:
            st.caption(f"ℹ️ {skipped} index(es) excluded — either at/above their {MA_WINDOW}-day MA, "
                       f"their share fell below the ₹{MIN_ALLOCATION:,.0f} minimum, or the active segment(s) "
                       f"hit their per-segment barrier and the rest is left uninvested rather than forced in.")

    st.divider()

    # ---------------- Mobile-friendly card layout (replaces a wide table) ----------------
    st.subheader("This month's buy plan")

    ma_col = f"{MA_WINDOW}-Day MA"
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
                st.caption(f"Cap: ₹{row['MaxAllocation']:,.0f} ({int(row['MaxShare']*100)}% barrier)")

            d1, d2, d3 = st.columns(3)
            d1.metric("Price", f"₹{row['Live Price']:,.2f}", row["Daily Change"])
            d2.metric(f"{MA_WINDOW}D MA", f"₹{row[ma_col]:,.2f}")
            d3.metric("Discount", f"{row['Discount From MA %']:.2f}%")

    st.divider()
    st.subheader("📌 How the priority-weighted, capped allocation works")
    st.markdown(
        f"""
        - **weight = (% discount from {MA_WINDOW}-day MA)² × segment priority multiplier**
          — squaring rewards deeper dips disproportionately, and the multiplier tilts the split
          toward Nifty Next 50 (1.5x) > Nifty Midcap 150 (1.25x) > Nifty 50 (1.0x) when more than
          one segment is discounted at the same time.
        - **Barrier / cap per segment** — even if only one segment is discounted, it can absorb at
          most its own cap: Nifty Next 50 up to 60% (₹12,000), Midcap 150 up to 45% (₹9,000),
          Nifty 50 up to 35% (₹7,000) of the ₹{TOTAL_BUDGET:,.0f} budget. This guarantees the full
          ₹{TOTAL_BUDGET:,.0f} can never land on a single segment.
        - Any money a capped segment can't absorb is re-split among the *other* active (discounted)
          segments first; only if no other segment has a buy signal does it stay **uninvested** for
          the month rather than being forced into a segment trading above its MA.
        - Segments whose computed share falls below **₹{MIN_ALLOCATION:,.0f}** are dropped and
          redistributed the same way as before.
        - The view above always shows **every** segment's current price, {MA_WINDOW}-day MA,
          discount%, and signal — even in months with zero buys.
        """
    )

    st.caption(
        "Note: these are the most liquid NSE-listed ETF proxies for each index "
        "(NIFTYBEES, JUNIORBEES, MID150BEES). If you invest via direct mutual fund "
        "plans (e.g. UTI/Motilal) rather than these ETFs, NAV discounts will track "
        "closely but not identically to these prices."
    )
else:
    st.error("Unable to load data. Please check your internet connection or try again.")