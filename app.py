import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np

# Set up page config
st.set_page_config(page_title="India Index SIP Dashboard", layout="wide")
st.title("📈 Final Adaptive Opportunity SIP Strategy")
st.caption("Scores each index ETF on TWO independent dimensions — how its recent rolling returns compare "
           "to their own 5-year history, and where today's price sits within its 5-year high/low range — "
           "then blends them into a single Composite Opportunity Score to allocate your monthly ₹20,000 "
           "budget across Nifty 50 / Next 50 / Midcap 150.")

# Index -> most liquid NSE-listed ETF proxy (raw indices aren't directly tradable)
INDEX_ETFS = {
    "Nifty 50": "NIFTYBEES.NS",
    "Nifty Next 50": "JUNIORBEES.NS",
    "Nifty Midcap 150": "MID150BEES.NS",
}

# ---- Configurable budget parameters ----
TOTAL_BUDGET = 20000.0   # ₹ hard cap across all three indices combined, this run
MIN_ALLOCATION = 500.0   # ₹ floor - if a segment's share falls below this, drop it and
                         # redistribute its money among the remaining eligible segments

TRADING_DAYS_PER_YEAR = 252
ROLLING_PERIODS_YEARS = [1, 2, 3, 5]     # the CAGR windows used for the Historical Return Score
MIN_DISTRIBUTION_POINTS = 30              # need at least this many rolling data points to trust a percentile

# ---- Per-segment priority weighting + barrier (max share of budget) ----
# Priority order: Nifty Next 50 > Midcap 150 > Nifty 50.
SEGMENT_CONFIG = {
    "Nifty Next 50":    {"weight_multiplier": 1.50, "max_share": 0.60},  # up to ₹12,000
    "Nifty Midcap 150": {"weight_multiplier": 1.25, "max_share": 0.45},  # up to ₹9,000
    "Nifty 50":         {"weight_multiplier": 1.00, "max_share": 0.35},  # up to ₹7,000
}


def _rolling_percentile_of_current(close: pd.Series, years: int):
    """
    Builds the full historical rolling-CAGR distribution for a given N-year window using
    ONLY the data we have (5 years fetched), then returns where TODAY's N-year CAGR ranks
    within that distribution (0-100, lower = today's return is worse than most of history
    = bigger buying opportunity). Returns None if there isn't enough data to trust the
    resulting distribution (e.g. the 5-Year window barely fits inside a 5-year fetch, so
    its "distribution" would only have a handful of points).
    """
    window = int(years * TRADING_DAYS_PER_YEAR)
    if len(close) <= window:
        return None

    shifted = close.shift(window)
    cagr_series = ((close / shifted) ** (1.0 / years) - 1.0).dropna()

    if len(cagr_series) < MIN_DISTRIBUTION_POINTS:
        return None

    current_cagr = cagr_series.iloc[-1]
    percentile = (cagr_series <= current_cagr).mean() * 100.0
    return percentile


@st.cache_data(ttl=60)  # Caches data for 60 seconds to optimize performance
def fetch_index_data(index_etfs):
    data_list = []
    for name, ticker in index_etfs.items():
        try:
            etf = yf.Ticker(ticker)
            hist = etf.history(period="5y")

            if hist.empty or len(hist) < TRADING_DAYS_PER_YEAR:
                continue

            close = hist['Close']
            current_price = close.iloc[-1]
            price_change = current_price - close.iloc[-2]
            pct_change = (price_change / close.iloc[-2]) * 100

            # ---- Step 5-6: 5-Year Price Percentile -> Price Opportunity Score ----
            high_5y = close.max()
            low_5y = close.min()
            span = high_5y - low_5y
            price_percentile = ((current_price - low_5y) / span * 100.0) if span > 0 else 100.0
            price_percentile = min(max(price_percentile, 0.0), 100.0)
            price_opportunity_score = 100.0 - price_percentile

            # ---- Step 2-4: rolling-return percentiles -> Historical Return Score ----
            period_percentiles = {}
            for yrs in ROLLING_PERIODS_YEARS:
                pct = _rolling_percentile_of_current(close, yrs)
                period_percentiles[f"{yrs}Y"] = pct

            valid_percentiles = [v for v in period_percentiles.values() if v is not None]
            if valid_percentiles:
                avg_percentile = sum(valid_percentiles) / len(valid_percentiles)
            else:
                avg_percentile = 50.0  # neutral fallback if nothing could be computed
            historical_return_score = 100.0 - avg_percentile

            # ---- Step 7: Composite Opportunity Score ----
            composite_score = 0.5 * historical_return_score + 0.5 * price_opportunity_score

            row = {
                "Index": name,
                "Ticker": ticker,
                "Live Price": round(current_price, 2),
                "Daily Change": f"{price_change:+.2f} ({pct_change:+.2f}%)",
                "5Y High": round(high_5y, 2),
                "5Y Low": round(low_5y, 2),
                "Price Percentile": round(price_percentile, 1),
                "Price Opportunity Score": round(price_opportunity_score, 1),
            }
            for yrs in ROLLING_PERIODS_YEARS:
                p = period_percentiles[f"{yrs}Y"]
                row[f"{yrs}Y Return Percentile"] = round(p, 1) if p is not None else None
            row["Historical Return Score"] = round(historical_return_score, 1)
            row["Composite Opportunity Score"] = round(composite_score, 1)

            data_list.append(row)
        except Exception:
            # Catch errors for missing tickers or down network
            continue

    return pd.DataFrame(data_list)


def allocate_budget(df: pd.DataFrame, total_budget: float, min_allocation: float,
                     segment_config: dict) -> pd.DataFrame:
    """
    Priority-weighted, capped, squared Composite-Opportunity-Score allocation:

      weight_i = (Composite Opportunity Score_i)^2 * segment_weight_multiplier_i

    1. Every index has a composite score (0-100), so all three are "active" as long as their
       score is above 0.
    2. Active indices split TOTAL_BUDGET proportionally to weight_i — a segment with twice
       the weight of another gets exactly twice the rupees.
    3. BARRIER: no segment can receive more than its max_share * TOTAL_BUDGET, regardless of
       how few segments are active. If a segment's proportional share would exceed its cap,
       it's fixed at the cap and the remaining budget is re-split among the other active
       segments (iterated until no cap is violated).
    4. Any segment whose share still falls below min_allocation is dropped (no buy this month)
       and its slice is redistributed among the remaining active, uncapped segments.
    5. If capping leaves money that no active segment is allowed to absorb, that leftover is
       reported as "Uninvested this month" rather than force-fed into an ineligible segment.

    Returns the FULL input dataframe (every index) with an "Invest (₹)" column (0 for
    excluded indices) and a "Signal" column.
    """
    full = df.copy()
    full["CategoryWeight"] = full["Index"].map(lambda i: segment_config[i]["weight_multiplier"])
    full["MaxShare"] = full["Index"].map(lambda i: segment_config[i]["max_share"])
    full["MaxAllocation"] = (full["MaxShare"] * total_budget).round(2)
    full["Weight"] = (full["Composite Opportunity Score"] ** 2) * full["CategoryWeight"]
    full["Invest (₹)"] = 0.0
    full["Signal"] = "⚪ NO BUY (zero opportunity score)"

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
with st.spinner("Fetching 5 years of market data and computing rolling percentiles..."):
    raw_df = fetch_index_data(INDEX_ETFS)

if not raw_df.empty:
    df = allocate_budget(raw_df, TOTAL_BUDGET, MIN_ALLOCATION, SEGMENT_CONFIG)
    buys = df[df["Invest (₹)"] > 0]
    skipped = len(df) - len(buys)
    total_deploy = buys["Invest (₹)"].sum() if not buys.empty else 0.0
    uninvested = max(TOTAL_BUDGET - total_deploy, 0)

    if buys.empty:
        st.warning("No index currently has a positive Composite Opportunity Score. No buys this month — "
                   "full details for all indices are shown below.")
    else:
        strong_opportunity = (df["Composite Opportunity Score"] >= 70).sum()

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total to deploy this run", f"₹{total_deploy:,.2f}", delta=f"of ₹{TOTAL_BUDGET:,.0f} budget")
        m2.metric("Uninvested (barrier/carry forward)", f"₹{uninvested:,.2f}")
        m3.metric("Indices in this month's buy", f"{len(buys)}/{len(df)}")
        m4.metric("Strong opportunities (score ≥70)", int(strong_opportunity))

        if skipped:
            st.caption(f"ℹ️ {skipped} index(es) excluded — either a zero/negative opportunity score, "
                       f"their share fell below the ₹{MIN_ALLOCATION:,.0f} minimum, or the active segment(s) "
                       f"hit their per-segment barrier and the rest is left uninvested rather than forced in.")

    st.divider()

    # ---------------- Mobile-friendly card layout ----------------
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
                st.caption(f"Cap: ₹{row['MaxAllocation']:,.0f} ({int(row['MaxShare']*100)}% barrier)")

            d1, d2, d3 = st.columns(3)
            d1.metric("Price", f"₹{row['Live Price']:,.2f}", row["Daily Change"])
            d2.metric("Composite Score", f"{row['Composite Opportunity Score']:.1f}")
            d3.metric("Price Opp. Score", f"{row['Price Opportunity Score']:.1f}")

            with st.expander("Score breakdown"):
                b1, b2, b3 = st.columns(3)
                b1.metric("5Y High / Low", f"₹{row['5Y High']:,.0f} / ₹{row['5Y Low']:,.0f}")
                b2.metric("Price Percentile", f"{row['Price Percentile']:.1f}%")
                b3.metric("Historical Return Score", f"{row['Historical Return Score']:.1f}")

                r1, r2, r3, r4 = st.columns(4)
                for col, yrs in zip([r1, r2, r3, r4], ROLLING_PERIODS_YEARS):
                    val = row[f"{yrs}Y Return Percentile"]
                    col.metric(f"{yrs}Y Return %ile", f"{val:.1f}%" if val is not None else "n/a")

    st.divider()
    st.subheader("📌 How the Final Adaptive Opportunity Strategy works")
    st.markdown(
        f"""
        - **Historical Return Score** — for each of the 1Y/2Y/3Y/5Y rolling CAGR windows, we
          build the full historical distribution of that rolling return using the 5 years of
          data fetched, then find where TODAY's rolling return ranks (its percentile). We
          average those percentiles across the four windows and invert:
          **Historical Return Score = 100 − average percentile**. A low percentile (today's
          return is worse than most of its own history) means a HIGH score — a bigger
          opportunity.
        - **Price Opportunity Score** — **Price Percentile** = where today's price sits between
          the 5-year low (0%) and 5-year high (100%). **Price Opportunity Score = 100 − Price
          Percentile**, so a price near its 5-year low scores close to 100.
        - **Composite Opportunity Score = 0.5 × Historical Return Score + 0.5 × Price
          Opportunity Score** — blends "returns have been weak lately" with "price is cheap
          relative to its own 5-year range."
        - **weight = (Composite Opportunity Score)² × segment priority multiplier** — squaring
          rewards stronger composite opportunities disproportionately, and the multiplier tilts
          the split toward Nifty Next 50 (1.5x) > Nifty Midcap 150 (1.25x) > Nifty 50 (1.0x).
        - **Proportional split** — the ₹{TOTAL_BUDGET:,.0f} budget is divided across active
          segments strictly in proportion to weight_i.
        - **Barrier / cap per segment** — Nifty Next 50 up to 60% (₹12,000), Midcap 150 up to
          45% (₹9,000), Nifty 50 up to 35% (₹7,000). Any money a capped segment can't absorb is
          re-split among the other active segments first; only if none has a signal does it stay
          **uninvested** for the month.
        - Segments whose computed share falls below **₹{MIN_ALLOCATION:,.0f}** are dropped and
          redistributed the same way.
        - **Caveat on the 5-Year rolling return window:** with only 5 years of price history
          fetched, the 5-Year rolling CAGR has almost no room to build a meaningful historical
          distribution (you'd need 10 years of data for that). When a window's distribution has
          too few points to trust, it's excluded from the average (shown as "n/a") rather than
          silently skewing the score.
        """
    )

    st.caption(
        "Note: these are the most liquid NSE-listed ETF proxies for each index "
        "(NIFTYBEES, JUNIORBEES, MID150BEES). If you invest via direct mutual fund "
        "plans (e.g. UTI/Motilal) rather than these ETFs, historical returns and 5-year "
        "ranges will track closely but not identically to these prices."
    )
else:
    st.error("Unable to load data. Please check your internet connection or try again.")