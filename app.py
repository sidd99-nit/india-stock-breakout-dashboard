import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np

# Set up page config
st.set_page_config(page_title="India Index SIP Dashboard", layout="wide")
st.title("📊 AVWAP Confluence Opportunity Strategy")
st.caption("Detects major structural swing lows for each index (filtered by ATR + a minimum % move so noise "
           "doesn't register as 'major'), anchors a Volume-Weighted Average Price from each one, and measures "
           "how many of those institutional cost-basis levels are still overhead — and by how much — to drive "
           "your monthly ₹20,000 allocation across Nifty 50 / Next 50 / Midcap 150.")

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

# ---- Per-segment priority weighting + barrier (max share of budget) ----
SEGMENT_CONFIG = {
    "Nifty Next 50":    {"weight_multiplier": 1.50, "max_share": 0.60},  # up to ₹12,000
    "Nifty Midcap 150": {"weight_multiplier": 1.25, "max_share": 0.45},  # up to ₹9,000
    "Nifty 50":         {"weight_multiplier": 1.00, "max_share": 0.35},  # up to ₹7,000
}

# ---- Swing-pivot detection config ----
LOOKBACK_PERIOD = "10y"   # need multiple market cycles (COVID low, 2022 correction, etc.) to be useful
ATR_PERIOD = 14
ATR_MULTIPLE = 4.0        # a reversal must exceed this many ATRs to confirm a new swing pivot...
MIN_PCT_MOVE = 0.15       # ...OR this flat % move, whichever is LARGER (stops calm periods from
                          # registering trivial wiggles as "major" swings; stops volatile periods
                          # from needing an unreasonably huge move)

# ---- AVWAP confluence config ----
RECENCY_HALF_LIFE_YEARS = 2.5   # an AVWAP anchor's importance halves every this many years of age
MAX_ANCHORS = 8                  # only consider the N most recent confirmed swing lows per index


def compute_atr(df: pd.DataFrame, period: int = ATR_PERIOD) -> pd.Series:
    high, low, close = df['High'], df['Low'], df['Close']
    prev_close = close.shift(1)
    true_range = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return true_range.rolling(period).mean()


def detect_swing_pivots(df: pd.DataFrame, atr_multiple: float = ATR_MULTIPLE,
                         atr_period: int = ATR_PERIOD, min_pct_move: float = MIN_PCT_MOVE) -> list:
    """
    ZigZag-style swing detection: tracks the running extreme price and confirms a new pivot
    only once price reverses by more than max(atr_multiple * ATR, min_pct_move * extreme_price).
    Combining an ATR-based filter with a flat % filter means: in calm, low-ATR periods the %
    floor stops tiny wiggles from registering as "major"; in genuinely volatile periods the ATR
    term can still require MORE than the flat % if that regime's typical range is even bigger.
    Returns a list of {idx, date, price, type} dicts, type is 'high' or 'low'.
    """
    atr = compute_atr(df, atr_period)
    close = df['Close']
    default_atr = atr.dropna().iloc[0] if not atr.dropna().empty else (close.max() - close.min()) * 0.01

    pivots = []
    trend = None
    extreme_idx = 0
    extreme_price = close.iloc[0]

    for i in range(1, len(df)):
        price = close.iloc[i]
        current_atr = atr.iloc[i] if not pd.isna(atr.iloc[i]) else default_atr
        threshold = max(atr_multiple * current_atr, min_pct_move * extreme_price)

        if trend is None:
            if price > extreme_price:
                extreme_price, extreme_idx = price, i
            elif price < extreme_price:
                extreme_price, extreme_idx = price, i
            if extreme_price - close.iloc[0] > threshold:
                trend = 'up'
            elif close.iloc[0] - extreme_price > threshold:
                trend = 'down'
        elif trend == 'up':
            if price > extreme_price:
                extreme_price, extreme_idx = price, i
            elif extreme_price - price > threshold:
                pivots.append({'idx': extreme_idx, 'date': df.index[extreme_idx],
                                'price': extreme_price, 'type': 'high'})
                trend = 'down'
                extreme_price, extreme_idx = price, i
        elif trend == 'down':
            if price < extreme_price:
                extreme_price, extreme_idx = price, i
            elif price - extreme_price > threshold:
                pivots.append({'idx': extreme_idx, 'date': df.index[extreme_idx],
                                'price': extreme_price, 'type': 'low'})
                trend = 'up'
                extreme_price, extreme_idx = price, i

    return pivots


def compute_avwap_series(df: pd.DataFrame, anchor_idx: int) -> pd.Series:
    """
    Volume-weighted average price from the anchor date to today. Falls back to an equal-weight
    (TWAP) average if the ETF's volume data is missing or all-zero for the window - thinly
    traded index ETFs can have unreliable volume, and a silently-wrong AVWAP is worse than a
    clearly-labeled TWAP fallback.
    """
    sub = df.iloc[anchor_idx:]
    typical_price = (sub['High'] + sub['Low'] + sub['Close']) / 3.0
    vol = sub['Volume']
    if vol.sum() <= 0:
        weight = pd.Series(1.0, index=sub.index)
    else:
        weight = vol.fillna(0)
    cum_weight = weight.cumsum().replace(0, np.nan)
    return ((typical_price * weight).cumsum() / cum_weight).ffill()


def compute_confluence_score(df: pd.DataFrame, swing_lows: list,
                              half_life_years: float = RECENCY_HALF_LIFE_YEARS,
                              max_anchors: int = MAX_ANCHORS):
    """
    Confluence Score = sum, over every swing-low AVWAP still ABOVE the current price, of:
        (% discount below that AVWAP) * (recency weight, exponential decay by age)

    An AVWAP still above price means that cohort of buyers (everyone who bought since that
    low) is collectively underwater or at breakeven - it's unreclaimed overhead resistance.
    An AVWAP below price means that cohort has been reclaimed and no longer weighs on the
    score. Older anchors count for less via exponential recency decay.
    """
    current_price = df['Close'].iloc[-1]
    today = df.index[-1]
    swing_lows = sorted(swing_lows, key=lambda p: p['date'])[-max_anchors:]

    score = 0.0
    above_count = 0
    anchor_details = []

    for p in swing_lows:
        avwap_series = compute_avwap_series(df, p['idx'])
        avwap_value = avwap_series.iloc[-1]
        age_years = (today - p['date']).days / 365.25
        recency_weight = 0.5 ** (age_years / half_life_years)
        is_above = current_price < avwap_value
        discount_pct = ((avwap_value - current_price) / avwap_value * 100.0) if is_above else 0.0

        if is_above:
            score += discount_pct * recency_weight
            above_count += 1

        anchor_details.append({
            "Anchor Date": p['date'].date().isoformat(),
            "Anchor Price": round(p['price'], 2),
            "AVWAP Today": round(avwap_value, 2),
            "Age (yrs)": round(age_years, 2),
            "Recency Weight": round(recency_weight, 3),
            "Status": "🔴 Overhead" if is_above else "🟢 Reclaimed",
            "Discount %": round(discount_pct, 2),
            "Contribution": round(discount_pct * recency_weight, 2) if is_above else 0.0,
        })

    return score, above_count, len(swing_lows), anchor_details, avwap_series if swing_lows else None


@st.cache_data(ttl=300)  # swing/AVWAP computation is heavier - cache a bit longer
def fetch_and_score(index_etfs: dict):
    rows = []
    anchor_tables = {}
    full_history = {}

    for name, ticker in index_etfs.items():
        try:
            etf = yf.Ticker(ticker)
            hist = etf.history(period=LOOKBACK_PERIOD)

            if hist.empty or len(hist) < ATR_PERIOD * 3:
                continue

            close = hist['Close']
            current_price = close.iloc[-1]
            price_change = current_price - close.iloc[-2]
            pct_change = (price_change / close.iloc[-2]) * 100

            pivots = detect_swing_pivots(hist)
            swing_lows = [p for p in pivots if p['type'] == 'low']

            score, above_count, total_anchors, anchor_details, _ = compute_confluence_score(hist, swing_lows)

            rows.append({
                "Index": name,
                "Ticker": ticker,
                "Live Price": round(current_price, 2),
                "Daily Change": f"{price_change:+.2f} ({pct_change:+.2f}%)",
                "Confluence Score": round(score, 2),
                "AVWAPs Overhead": above_count,
                "Total Anchors": total_anchors,
            })
            anchor_tables[name] = anchor_details
            full_history[name] = hist[['Open', 'High', 'Low', 'Close', 'Volume']].copy()

        except Exception:
            continue

    return pd.DataFrame(rows), anchor_tables, full_history


def allocate_budget(df: pd.DataFrame, total_budget: float, min_allocation: float,
                     segment_config: dict) -> pd.DataFrame:
    """
    Priority-weighted, capped, squared Confluence-Score allocation (same mechanics as before,
    just driven by the AVWAP confluence score instead of a single indicator):

      weight_i = (Confluence Score_i)^2 * segment_weight_multiplier_i

    Proportional split among active segments, per-segment cap barrier with iterative
    redistribution of anything over-cap, ₹500 minimum with redistribution, and any leftover
    that no eligible segment can absorb is left uninvested rather than forced in.
    """
    full = df.copy()
    full["CategoryWeight"] = full["Index"].map(lambda i: segment_config[i]["weight_multiplier"])
    full["MaxShare"] = full["Index"].map(lambda i: segment_config[i]["max_share"])
    full["MaxAllocation"] = (full["MaxShare"] * total_budget).round(2)
    full["Weight"] = (full["Confluence Score"] ** 2) * full["CategoryWeight"]
    full["Invest (₹)"] = 0.0
    full["Signal"] = "⚪ NO BUY (no overhead AVWAPs)"

    working = full[full["Weight"] > 0].copy().reset_index(drop=True)
    fixed_allocations = {}
    pool_budget = total_budget

    while not working.empty:
        total_weight = working["Weight"].sum()
        working["Invest (₹)"] = (working["Weight"] / total_weight) * pool_budget

        over_cap = working[working["Invest (₹)"] > working["MaxAllocation"] + 1e-6]
        if not over_cap.empty:
            for _, row in over_cap.iterrows():
                fixed_allocations[row["Ticker"]] = row["MaxAllocation"]
            pool_budget = total_budget - sum(fixed_allocations.values())
            working = working[~working["Ticker"].isin(fixed_allocations.keys())].reset_index(drop=True)
            continue

        below_min = working[working["Invest (₹)"] < min_allocation]
        if not below_min.empty and len(working) > 1:
            working = working[working["Invest (₹)"] >= min_allocation].reset_index(drop=True)
            continue

        break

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

with st.spinner("Fetching 10 years of data, detecting structural swing lows, computing AVWAPs..."):
    raw_df, anchor_tables, full_history = fetch_and_score(INDEX_ETFS)

if not raw_df.empty:
    df = allocate_budget(raw_df, TOTAL_BUDGET, MIN_ALLOCATION, SEGMENT_CONFIG)
    buys = df[df["Invest (₹)"] > 0]
    skipped = len(df) - len(buys)
    total_deploy = buys["Invest (₹)"].sum() if not buys.empty else 0.0
    uninvested = max(TOTAL_BUDGET - total_deploy, 0)

    if buys.empty:
        st.warning("No index currently has any unreclaimed AVWAP overhead. No buys this month — full "
                   "details for all indices are shown below.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Total to deploy this run", f"₹{total_deploy:,.2f}", delta=f"of ₹{TOTAL_BUDGET:,.0f} budget")
        m2.metric("Uninvested (barrier/carry forward)", f"₹{uninvested:,.2f}")
        m3.metric("Indices in this month's buy", f"{len(buys)}/{len(df)}")

        if skipped:
            st.caption(f"ℹ️ {skipped} index(es) excluded — either price is above ALL its detected AVWAP "
                       f"anchors (no overhead resistance), its share fell below the ₹{MIN_ALLOCATION:,.0f} "
                       f"minimum, or the active segment(s) hit their per-segment barrier and the rest is "
                       f"left uninvested rather than forced in.")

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
                st.caption(f"Cap: ₹{row['MaxAllocation']:,.0f} ({int(row['MaxShare']*100)}% barrier)")

            d1, d2, d3 = st.columns(3)
            d1.metric("Price", f"₹{row['Live Price']:,.2f}", row["Daily Change"])
            d2.metric("Confluence Score", f"{row['Confluence Score']:.2f}")
            d3.metric("AVWAPs Overhead", f"{row['AVWAPs Overhead']}/{row['Total Anchors']}")

            anchors = anchor_tables.get(row["Index"], [])
            if anchors:
                with st.expander(f"AVWAP anchor breakdown ({len(anchors)} swing lows detected)"):
                    anchor_df = pd.DataFrame(anchors)
                    st.dataframe(anchor_df, use_container_width=True, hide_index=True)

                    # Build a chart with price + each AVWAP line (NaN before its anchor date)
                    full_hist = full_history[row["Index"]]
                    chart_df = pd.DataFrame({"Price": full_hist["Close"]})
                    for a in anchors:
                        anchor_date = pd.Timestamp(a["Anchor Date"])
                        idx_pos = full_hist.index.searchsorted(anchor_date)
                        avwap_series = compute_avwap_series(full_hist, idx_pos)
                        col_name = f"AVWAP {a['Anchor Date']}"
                        chart_df[col_name] = pd.Series(np.nan, index=full_hist.index)
                        chart_df.loc[avwap_series.index, col_name] = avwap_series.values
                    st.line_chart(chart_df, height=280)
            else:
                st.caption("No qualifying swing lows detected in the lookback window for this index.")

    st.divider()
    st.subheader("📌 How the AVWAP confluence allocation works")
    st.markdown(
        f"""
        - **Swing-low detection**: a ZigZag-style scan over {LOOKBACK_PERIOD} of daily data confirms
          a new swing low/high only once price reverses by more than **{ATR_MULTIPLE}× the 14-day
          ATR, or {MIN_PCT_MOVE*100:.0f}% flat, whichever is larger**. This keeps calm-period noise
          from registering as a "major" pivot while still catching real structural turns.
        - **Anchored VWAP**: from each confirmed swing low to today, computed as a true
          volume-weighted average (falling back to an equal-weight TWAP if an ETF's volume data
          is unreliable for that stretch).
        - **Confluence Score** = for every AVWAP still ABOVE today's price (i.e. that cohort of
          buyers is still collectively underwater or at breakeven), add
          `(% discount below that AVWAP) × (recency weight)`, then sum across all of them.
          AVWAPs already reclaimed (price above them) contribute nothing — that cohort is no
          longer an overhang.
        - **Recency weighting**: an anchor's importance halves every **{RECENCY_HALF_LIFE_YEARS}
          years** of age, so a 2020 low still counts but far less than a 2024 correction low.
        - **weight = (Confluence Score)² × segment priority multiplier** — Nifty Next 50 (1.5x) >
          Nifty Midcap 150 (1.25x) > Nifty 50 (1.0x).
        - **Allocation**: the ₹{TOTAL_BUDGET:,.0f} budget splits proportionally to weight_i, capped
          per segment (Next 50 ≤60%, Midcap 150 ≤45%, Nifty 50 ≤35%), with any capped excess
          redistributed to other eligible segments, any share below ₹{MIN_ALLOCATION:,.0f} dropped
          and redistributed, and anything nobody can absorb left **uninvested**.
        """
    )

    st.caption(
        "⚠️ **Volume caveat**: NIFTYBEES/JUNIORBEES/MID150BEES are ETFs with thinner, spikier "
        "volume than their underlying indices — especially JUNIORBEES and MID150BEES. The AVWAP "
        "math falls back to an equal-weight average automatically if volume looks unusable, but "
        "even genuine ETF volume may not perfectly reflect the true index-wide cost basis. Treat "
        "this as a structural signal, not an exact institutional cost-basis reading. Note: these "
        "are the most liquid NSE-listed ETF proxies for each index; direct mutual fund NAVs "
        "(UTI/Motilal) will track closely but not identically."
    )
else:
    st.error("Unable to load data. Please check your internet connection or try again.")
