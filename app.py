import streamlit as st
import yfinance as yf
import pandas as pd

# Set up page config
st.set_page_config(page_title="India Index SIP Dashboard", layout="wide")
st.title("📉 Nifty Index Pullback Tracker — Discount²-Weighted Buy Logic")
st.caption("Checks each index ETF's discount from its 50-day moving average and allocates your monthly "
           "₹20,000 budget across Nifty 50 / Next 50 / Midcap 150 — deeper dips get disproportionately more money.")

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
MA_WINDOW = 50            # moving average window (days) used as the "fair value" reference


@st.cache_data(ttl=60)  # Caches data for 60 seconds to optimize performance
def fetch_index_data(index_etfs, ma_window):
    data_list = []
    for name, ticker in index_etfs.items():
        try:
            etf = yf.Ticker(ticker)
            # Fetch extra history so the rolling MA_WINDOW average is fully populated
            hist = etf.history(period=f"{ma_window + 20}d")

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


def allocate_budget(df: pd.DataFrame, total_budget: float, min_allocation: float) -> pd.DataFrame:
    """
    Squared-discount weighting:
      weight_i = (discount%_i)^2
      allocation_i = (weight_i / sum(weights)) * total_budget
    Indices with 0% discount (at/above their MA) get weight 0 -> no buy this month.
    Indices whose share falls below min_allocation are dropped and their money is
    redistributed proportionally among the remaining indices.

    Returns the FULL input dataframe (every index, even ones with no buy) with
    an "Invest (₹)" column (0 for excluded indices) and a "Signal" column.
    """
    full = df.copy()
    full["Weight"] = full["Discount From MA %"] ** 2
    full["Invest (₹)"] = 0.0
    full["Signal"] = "⚪ NO BUY (at/above MA)"

    active = full[full["Weight"] > 0].copy().reset_index(drop=True)

    if not active.empty:
        while True:
            total_weight = active["Weight"].sum()
            active["Invest (₹)"] = (active["Weight"] / total_weight) * total_budget

            below_min = active[active["Invest (₹)"] < min_allocation]
            if below_min.empty or len(active) == 1:
                break
            active = active[active["Invest (₹)"] >= min_allocation].reset_index(drop=True)

        active["Invest (₹)"] = active["Invest (₹)"].round(2)
        active["Signal"] = "🟢 BUY"

        # Mark discounted-but-dropped-for-min-allocation indices distinctly
        dropped_ticker_set = set(full.loc[full["Weight"] > 0, "Ticker"]) - set(active["Ticker"])
        full.loc[full["Ticker"].isin(dropped_ticker_set), "Signal"] = "⚪ NO BUY (below min allocation)"

        # Merge the computed allocations back onto the full table
        full = full.set_index("Ticker")
        active_idx = active.set_index("Ticker")
        full.loc[active_idx.index, "Invest (₹)"] = active_idx["Invest (₹)"]
        full.loc[active_idx.index, "Signal"] = active_idx["Signal"]
        full = full.reset_index()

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
    df = allocate_budget(raw_df, TOTAL_BUDGET, MIN_ALLOCATION)
    buys = df[df["Invest (₹)"] > 0]
    skipped = len(df) - len(buys)

    if buys.empty:
        st.warning(f"No index is currently trading below its {MA_WINDOW}-day moving average. No buys this month — "
                   f"full details for all indices are shown below.")
    else:
        total_deploy = buys["Invest (₹)"].sum()
        deep_dips = (df["Discount From MA %"] >= 8).sum()

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total to deploy this run", f"₹{total_deploy:,.2f}", delta=f"of ₹{TOTAL_BUDGET:,.0f} budget")
        m2.metric("Budget remaining", f"₹{max(TOTAL_BUDGET - total_deploy, 0):,.2f}")
        m3.metric("Indices in this month's buy", f"{len(buys)}/{len(df)}")
        m4.metric("Deep dips (≥8% discount)", int(deep_dips))

        if skipped:
            st.caption(f"ℹ️ {skipped} index(es) excluded — either at/above their {MA_WINDOW}-day MA, "
                       f"or their share fell below the ₹{MIN_ALLOCATION:,.0f} minimum allocation.")

    st.divider()

    # Highlight rows by allocation size (relative to this run's max, or neutral if no buys)
    max_invest = df["Invest (₹)"].max()

    def highlight_actions(row):
        if max_invest <= 0 or row["Invest (₹)"] <= 0:
            return ['background-color: #333333; color: #999999' for _ in row]
        frac = row["Invest (₹)"] / max_invest
        if frac < 0.34:
            color = 'background-color: #444444; color: #dddddd'
        elif frac < 0.67:
            color = 'background-color: #2e7d32; color: white'
        else:
            color = 'background-color: #1b5e20; color: white'
        return [color for _ in row]

    ma_col = f"{MA_WINDOW}-Day MA"
    display_df = df[["Index", "Ticker", "Signal", "Invest (₹)", "Live Price", "Daily Change",
                      ma_col, "Discount From MA %"]]
    styled_df = display_df.style.apply(highlight_actions, axis=1)

    st.dataframe(
        styled_df,
        use_container_width=True,
        height=220,
        column_config={
            "Index": st.column_config.TextColumn(width="medium", pinned=False),
            "Ticker": st.column_config.TextColumn(width="small", pinned=False),
            "Signal": st.column_config.TextColumn(width="medium"),
            "Live Price": st.column_config.NumberColumn(format="₹%.2f", width="small"),
            "Daily Change": st.column_config.TextColumn(width="medium"),
            ma_col: st.column_config.NumberColumn(format="₹%.2f", width="medium"),
            "Discount From MA %": st.column_config.NumberColumn(format="%.2f%%", width="medium"),
            "Invest (₹)": st.column_config.NumberColumn(format="₹%.2f", width="small"),
        }
    )

    st.divider()
    st.subheader("📌 How the discount²-weighted allocation works")
    st.markdown(
        f"""
        - **weight = (% discount from {MA_WINDOW}-day MA)²** — squaring means a 20% discount gets ~4x
          the allocation of a 10% discount, not just 2x. Deeper dips are rewarded disproportionately.
        - An index trading at or above its {MA_WINDOW}-day MA (0% discount) is **excluded** from
          this month's buy (Signal: "NO BUY (at/above MA)").
        - Weights are normalized so the total spend always equals exactly **₹{TOTAL_BUDGET:,.0f}**.
        - If any index's computed share falls below **₹{MIN_ALLOCATION:,.0f}**, it's dropped and its
          money is redistributed proportionally among the remaining indices (Signal: "NO BUY (below
          min allocation)") — so you're not placing tiny, fee-inefficient orders.
        - If only 1–2 of the 3 indices are discounted this month, the full ₹{TOTAL_BUDGET:,.0f} flows
          into just those — nothing is forced into an index trading above its MA.
        - The table above always shows **every** index's current price, {MA_WINDOW}-day MA, discount%,
          and signal — even in months with zero buys — so you can see why nothing was purchased.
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