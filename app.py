import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Gold Price Predictor", page_icon="🪙", layout="wide")

GOLD = "#e0b23c"
ACTUAL = "#c3c2b7"
WITHOUT = "#3987e5"  
WITH = "#d95926"     
MUTED = "#8b8a83"

st.markdown(f"""
<style>
.block-container {{ padding-top: 2rem; max-width: 1200px; }}
.hero-title {{ font-size: 2.3rem; font-weight: 700; margin-bottom: 0; }}
.hero-title span {{ color: {GOLD}; }}
.hero-sub {{ color: {MUTED}; margin-top: .2rem; margin-bottom: 1.5rem; }}
.card {{ background: #1a1b1e; border: 1px solid #2a2b2f; border-radius: 12px; padding: 16px 18px; height: 100%; }}
.card .label {{ color: {MUTED}; font-size: .8rem; text-transform: uppercase; letter-spacing: .05em; }}
.card .value {{ font-size: 1.6rem; font-weight: 650; margin-top: 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.card .note {{ color: {MUTED}; font-size: .85rem; margin-top: 2px; }}
.chip {{ display: inline-block; padding: 4px 12px; border-radius: 999px; margin: 0 6px 6px 0;
         background: #24252a; border: 1px solid #34353a; font-size: .85rem; }}
.chip.on {{ border-color: {GOLD}; color: {GOLD}; }}
.question {{ font-size: 1.35rem; font-weight: 600; line-height: 1.5; margin: .5rem 0 1.2rem 0; }}
.question span {{ color: {GOLD}; }}
.step {{ background: #1a1b1e; border: 1px solid #2a2b2f; border-radius: 12px; padding: 18px; height: 100%; }}
.step .num {{ color: {GOLD}; font-weight: 700; font-size: .85rem; letter-spacing: .08em; }}
.step .title {{ font-weight: 650; font-size: 1.05rem; margin: 6px 0 4px 0; }}
.step .body {{ color: {MUTED}; font-size: .92rem; line-height: 1.5; }}
.finding {{ border-left: 3px solid {GOLD}; padding: 4px 0 4px 14px; margin-bottom: 12px; line-height: 1.55; }}
.card.small {{ min-height: 132px; }}
.card.small .value {{ font-size: 1.45rem; }}
.card .delta {{ display: inline-block; margin-top: 6px; padding: 1px 8px; border-radius: 999px;
               font-size: .8rem; background: #24252a; color: {MUTED}; }}
.card .delta.up {{ background: rgba(46,160,67,.18); color: #56d364; }}
.card .delta.down {{ background: rgba(248,81,73,.15); color: #ff7b72; }}
.footer a {{ color: {MUTED}; text-decoration: underline; }}
.footer {{ color: {MUTED}; font-size: .82rem; margin-top: 2.5rem; padding-top: 1rem; border-top: 1px solid #2a2b2f; }}
</style>
""", unsafe_allow_html=True)


def card(label, value, note="", delta=None, colour_delta=False, small=False):
    delta_html = ""
    if delta is not None:
        kind = ("up" if delta > 0 else "down" if delta < 0 else "") if colour_delta else ""
        arrow = "▲" if delta > 0 else "▼" if delta < 0 else "•"
        delta_html = f'<div class="delta {kind}">{arrow} ₹{abs(delta):,.0f}</div>'
    st.markdown(f'<div class="card {"small" if small else ""}"><div class="label">{label}</div>'
                f'<div class="value">{value}</div>{delta_html}<div class="note">{note}</div></div>',
                unsafe_allow_html=True)


def style_chart(fig, height=420):
    fig.update_layout(template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=1.08, x=0), hovermode="x unified")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#2a2b2f")
    return fig


@st.cache_data
def load():
    results = pd.read_csv("results_all.csv")
    preds = pd.read_csv("predictions.csv", parse_dates=["Date"], index_col="Date")
    data = pd.read_csv("model_data.csv", parse_dates=["Date"], index_col="Date")
    return results, preds, data

results, preds, data = load()

FESTIVALS = {
    "2014-05-02": "Akshaya Tritiya", "2014-10-21": "Dhanteras", "2015-04-21": "Akshaya Tritiya",
    "2015-11-09": "Dhanteras", "2016-05-09": "Akshaya Tritiya", "2016-10-28": "Dhanteras",
    "2017-04-28": "Akshaya Tritiya", "2017-10-17": "Dhanteras", "2018-04-18": "Akshaya Tritiya",
    "2018-11-05": "Dhanteras", "2019-05-07": "Akshaya Tritiya", "2019-10-25": "Dhanteras",
    "2020-04-26": "Akshaya Tritiya", "2020-11-13": "Dhanteras", "2021-05-14": "Akshaya Tritiya",
    "2021-11-02": "Dhanteras", "2022-05-03": "Akshaya Tritiya", "2022-10-23": "Dhanteras",
    "2023-04-22": "Akshaya Tritiya", "2023-11-10": "Dhanteras",
    "2024-05-10": "Akshaya Tritiya", "2024-10-29": "Dhanteras",   # so the chips work for late-2023 days
}
FESTIVALS = {pd.Timestamp(k): v for k, v in FESTIVALS.items()}
WEDDING_MONTHS = [11, 12, 1, 2, 4, 5, 6]


def next_trading_day(day):
    later = data.index[data.index > day]
    return later[0] if len(later) else day + pd.offsets.BDay(1)   # last day: assume next weekday


def next_festival(day, name):
    upcoming = [d for d, n in FESTIVALS.items() if n == name and d >= day]
    return (min(upcoming) - day).days if upcoming else None


def calendar_info(day):
    upcoming = [d for d in FESTIVALS if d >= day]
    nxt = min(upcoming)
    return FESTIVALS[nxt], nxt, (nxt - day).days, day.month in WEDDING_MONTHS


MODELS = ["Linear Regression", "Polynomial Regression", "Decision Tree", "KNN", "SVR", "LSTM", "GRU"]
baseline_rmse = results.loc[results["model"].str.startswith("Naive"), "RMSE"].iloc[0]
scored = results[~results["model"].str.startswith("Naive")].copy()
scored["Model"] = scored["model"].str.replace(r" \(.*\)", "", regex=True)
scored["Setting"] = scored["model"].str.extract(r"\((.*)\)")[0]
scored["Improvement"] = baseline_rmse - scored["RMSE"]
best = scored.sort_values("RMSE").iloc[0]
wins = (scored.pivot(index="Model", columns="Setting", values="RMSE")
        .eval("`with seasonal` < `without seasonal`").sum())

st.markdown('<div class="hero-title">Indian <span>Gold Price</span> Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Next-day MCX gold price (₹ per 10 g, 24K) · 7 models · '
            'with and without festival &amp; wedding-season features</div>', unsafe_allow_html=True)

tab_home, tab_forecast, tab_compare, tab_explore = st.tabs(
    ["🏠  Overview", "🔮  Forecast", "📊  Model comparison", "📈  Explore predictions"])

with tab_home:
    st.markdown('<div class="question">Indians buy far more gold around <span>Dhanteras</span>, '
                '<span>Akshaya Tritiya</span> and the <span>wedding season</span>.<br>'
                'Does knowing the festival calendar help predict tomorrow\'s gold price?</div>',
                unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        card("Data", f"{len(data):,} days", "Jan 2014 – Sep 2023")
    with c2:
        card("Best model", best["Model"].replace("Regression", "Reg."), f"{best['Setting']} · RMSE ₹{best['RMSE']:.1f}")
    with c3:
        card("Gain over naive guess", f"₹{best['Improvement']:.1f}", f"baseline RMSE ₹{baseline_rmse:.1f}")
    with c4:
        card("Seasonal features helped", f"{wins} of 7", "models · no consistent effect")

    st.write("")
    full = data["india_gold"]
    hero = go.Figure(go.Scatter(x=full.index, y=full, mode="lines", line=dict(color=GOLD, width=2),
                                fill="tozeroy", fillcolor="rgba(224,178,60,0.08)", name="Gold price",
                                hovertemplate="%{x|%d %b %Y}<br>₹%{y:,.0f} per 10 g<extra></extra>"))
    hero.update_yaxes(tickprefix="₹", tickformat=",", range=[0, full.max() * 1.08])
    hero.update_layout(showlegend=False, hovermode="closest")
    st.plotly_chart(style_chart(hero, 240), width="stretch")
    st.caption(f"Indian gold price, {full.index[0]:%b %Y} – {full.index[-1]:%b %Y}: from "
               f"₹{full.iloc[0]:,.0f} to ₹{full.iloc[-1]:,.0f} per 10 g, roughly "
               f"{full.iloc[-1] / full.iloc[0]:.1f}× in under ten years.")

    st.write("")
    st.markdown("##### How it works")
    s1, s2, s3 = st.columns(3)
    steps = [
        ("01", "Collect the data", "Daily Indian gold prices (MCX) from 2014 to 2023, plus international gold, "
         "the rupee–dollar rate, crude oil and the US Dollar Index, combined from three Kaggle datasets."),
        ("02", "Add the calendar", "For every day we add how far away the next festival is, whether it falls "
         "in a festival week, and whether it's wedding season."),
        ("03", "Run a fair test", "Seven models (5 classic ML, 2 deep learning) are trained on 2014–2021, "
         "tested on 2022–2023, twice each: with and without the calendar features."),
    ]
    for col, (num, title, body) in zip([s1, s2, s3], steps):
        col.markdown(f'<div class="step"><div class="num">STEP {num}</div><div class="title">{title}</div>'
                     f'<div class="body">{body}</div></div>', unsafe_allow_html=True)

    st.write("")
    st.markdown("##### What we found")
    for text in [
        "<b>Tomorrow's gold price is very hard to beat.</b> The simple guess “tomorrow = today” is off by about "
        f"₹{baseline_rmse:.0f} per 10 g, and the best models improve on it by only a couple of rupees.",
        "<b>Festival timing made no consistent difference.</b> Calendar features helped "
        f"{wins} of 7 models and hurt the rest, always by tiny amounts. Festivals drive how much gold people "
        "<i>buy</i>, but the price is set by global markets.",
        "<b>India plays catch-up.</b> When world gold moves more than Indian gold on a given day, "
        "India tends to close part of that gap the next day. Try it in the What-if section of the Forecast tab.",
        "<b>Deep learning didn't beat simple models.</b> With about 2,000 training days and mostly random daily "
        "moves, LSTM and GRU performed about the same as Linear Regression.",
    ]:
        st.markdown(f'<div class="finding">{text}</div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="footer"><b>Data sources (Kaggle):</b> '
        '<a href="https://www.kaggle.com/datasets/nisargchodavadiya/daily-gold-price-20152021-time-series" '
        'target="_blank">Daily Gold Price (2015–2025) Time Series</a> by Nisarg Chodvadiya · '
        '<a href="https://www.kaggle.com/datasets/lixiangwakeheart/yqyqyq" target="_blank">'
        'Golden Feature (2005–2024)</a> by lixiangwakeheart · '
        '<a href="https://www.kaggle.com/datasets/febinphilips/inr-exchange-rate-data" target="_blank">'
        'INR Exchange Rate Data</a> by Febin Philips. '
        'Festival dates compiled from public Indian festival calendars.</div>',
        unsafe_allow_html=True)

with tab_forecast:
    left, right = st.columns([1, 2.2], gap="large")
    test_days = preds.index
    with left:
        day = st.date_input("Pick a day", value=test_days[-1].date(),
                            min_value=test_days.min().date(), max_value=test_days.max().date(),
                            help="Any trading day in the 2022–2023 test period, which the models never saw during training.")
        day = pd.Timestamp(day)
        if day not in test_days:                    
            day = test_days[test_days <= day][-1]
            st.caption(f"Market closed that day, showing {day:%d %b %Y} instead.")
        model = st.selectbox("Model", MODELS, index=MODELS.index("GRU"))

        next_day = next_trading_day(day)
        fest, fest_date, days_left, wedding = calendar_info(next_day)
        st.markdown("**Tomorrow's calendar**")
        chips = ""
        for name, icon in [("Dhanteras", "🪔"), ("Akshaya Tritiya", "✨")]:
            n = next_festival(next_day, name)
            if n is not None:
                chips += f'<span class="chip {"on" if n <= 7 else ""}">{icon} {name} in {n} days</span>'
        chips += f'<span class="chip {"on" if wedding else ""}">💍 {"Wedding season" if wedding else "Not wedding season"}</span>'
        st.markdown(chips, unsafe_allow_html=True)

    row = data.loc[day]
    today_price = row["india_gold"]
    actual = preds.loc[day, "actual"]
    p_without = preds.loc[day, f"{model} (without seasonal)"]
    p_with = preds.loc[day, f"{model} (with seasonal)"]

    with right:
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            card(f"Today · {day:%d %b}", f"₹{today_price:,.0f}", "starting point", small=True)
        with k2:
            card("No festivals", f"₹{p_without:,.0f}", "forecast",
                 delta=p_without - today_price, small=True)
        with k3:
            card("With festivals", f"₹{p_with:,.0f}", "forecast",
                 delta=p_with - today_price, small=True)
        with k4:
            card(f"Actual · {next_day:%d %b}", f"₹{actual:,.0f}", "what happened",
                 delta=actual - today_price, colour_delta=True, small=True)
        st.write("")

        rise = actual - today_price
        if rise >= 100:
            st.success(f"In hindsight, {day:%d %b %Y} was a good day to buy gold: "
                       f"the price rose ₹{rise:,.0f} the next trading day.", icon="🪙")

        history = data["india_gold"].loc[:day].iloc[-10:]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=history.index, y=history, name="Actual price",
                                 line=dict(color=ACTUAL, width=2)))
        points = [("Predicted · without seasonal", p_without, WITHOUT, "circle"),
                  ("Predicted · with seasonal", p_with, WITH, "diamond"),
                  ("Actual next day", actual, ACTUAL, "star")]
        # shaded "tomorrow" zone
        fig.add_vrect(x0=day + (next_day - day) / 2, x1=next_day + (next_day - day) * 1.6,
                      fillcolor=GOLD, opacity=0.07, line_width=0)
        fig.add_annotation(x=next_day, y=0, yref="paper", text="TOMORROW", showarrow=False,
                           font=dict(color=GOLD, size=11), yshift=10)
        for label, value, colour, symbol in points:
            fig.add_trace(go.Scatter(x=[day, next_day], y=[today_price, value], name=label,
                                     mode="lines+markers", line=dict(color=colour, width=2, dash="dot"),
                                     marker=dict(size=[0, 13], symbol=symbol, color=colour),
                                     hovertemplate="₹%{y:,.0f}<extra>" + label + "</extra>"))
        for (label, value, colour, _), shift in zip(sorted(points, key=lambda p: -p[1]), [16, 0, -16]):
            fig.add_annotation(x=next_day, y=value, text=f"₹{value:,.0f}", showarrow=False,
                               xanchor="left", xshift=12, yshift=shift, font=dict(color=colour, size=12))
        lo = min(history.min(), p_without, p_with, actual)
        hi = max(history.max(), p_without, p_with, actual)
        pad = (hi - lo) * 0.12
        fig.update_xaxes(range=[history.index[0] - pd.Timedelta(days=1), next_day + (next_day - day) * 1.6])
        fig.update_yaxes(tickprefix="₹", tickformat=",", range=[lo - pad, hi + pad])
        fig.update_layout(title="Last 10 trading days and tomorrow's forecast")
        st.plotly_chart(style_chart(fig, 380), width="stretch")

        err_without, err_with = abs(p_without - actual), abs(p_with - actual)
        closer = "with" if err_with < err_without else "without"
        st.caption(f"Error: ₹{err_without:,.0f} without seasonal features, ₹{err_with:,.0f} with. "
                   f"On this day the model {closer} seasonal features was closer.")

    st.write("")
    with st.expander("🎲  What if…? Play out a scenario for tomorrow", expanded=False):
        prev_day = data.index[data.index < day][-1]
        prev = data.loc[prev_day]
        tag = f"{day:%Y%m%d}"
        real = {"price": int(row["india_gold"]), "intl": round(float(row["intl_gold_usd"]), 1),
                "rate": round(float(row["usd_inr"]), 2)}
        for k, v in real.items():                        # start from what really happened that day
            st.session_state.setdefault(f"wi_{k}_{tag}", v)

        def apply(price=1.0, intl=1.0, rate=1.0):
            st.session_state[f"wi_price_{tag}"] = int(round(real["price"] * price))
            st.session_state[f"wi_intl_{tag}"] = round(real["intl"] * intl, 1)
            st.session_state[f"wi_rate_{tag}"] = round(real["rate"] * rate, 2)

        st.markdown(f"Start from what really happened on **{day:%d %b %Y}**, then imagine something changes. "
                    "Pick a scenario or edit the numbers yourself.")
        scenarios = [
            ("🌍 World gold rally", dict(intl=1.02),
             "Gold jumps 2% abroad overnight, but Indian prices haven't reacted yet."),
            ("😨 Global panic", dict(intl=1.025, rate=1.008),
             "Stock markets crash, investors flee to gold (+2.5%) and the rupee weakens."),
            ("💸 Rupee slides", dict(rate=1.01),
             "1 dollar suddenly costs 1% more rupees, making imported gold dearer."),
            ("🧊 Gold cools off", dict(intl=0.98),
             "Global gold drops 2% while Indian prices stay put."),
        ]
        cols = st.columns(len(scenarios) + 1)
        for col, (label, change, tip) in zip(cols, scenarios):
            col.button(label, on_click=apply, kwargs=change, width="stretch", key=f"{label}_{tag}")
            col.caption(tip)
        cols[-1].button("↺ Real values", on_click=apply, width="stretch", key=f"reset_{tag}")
        cols[-1].caption("Go back to what actually happened that day.")

        w1, w2, w3 = st.columns(3)
        price = w1.number_input("🇮🇳 Gold price in India today (₹ per 10 g)", step=100, key=f"wi_price_{tag}")
        intl_price = w2.number_input("🌍 World gold price today ($ per ounce)", step=5.0, format="%.1f",
                                     key=f"wi_intl_{tag}")
        rate = w3.number_input("💵 1 US dollar = ₹", step=0.1, format="%.2f", key=f"wi_rate_{tag}")

        india_chg = (price / prev["india_gold"] - 1) * 100
        intl = (intl_price / prev["intl_gold_usd"] - 1) * 100
        inr = (rate / prev["usd_inr"] - 1) * 100
        w1.caption(f"{india_chg:+.2f}% vs {prev_day:%d %b}")
        w2.caption(f"{intl:+.2f}% vs {prev_day:%d %b}")
        w3.caption(f"{inr:+.2f}% vs {prev_day:%d %b}")
        if max(abs(india_chg), abs(intl)) > 3 or abs(inr) > 2:
            st.warning("That's a bigger one-day move than the model usually saw in training, "
                       "so treat this forecast with caution.")

        @st.cache_resource
        def what_if_models():
            train = data[data.index < "2022-01-01"]
            fin = ["india_gold_chg", "intl_gold_usd_chg", "usd_inr_chg", "crude_oil_chg", "usd_index_chg"]
            seas = ["days_to_festival_tmrw", "festival_week_tmrw", "wedding_season_tmrw"]
            out = {}
            for name, feats in [("without", fin), ("with", fin + seas)]:
                m = make_pipeline(StandardScaler(), LinearRegression()).fit(train[feats], train["target"])
                out[name] = (m, feats)
            return out

        scenario = {"india_gold_chg": india_chg, "intl_gold_usd_chg": intl, "usd_inr_chg": inr,
                    "crude_oil_chg": row["crude_oil_chg"], "usd_index_chg": row["usd_index_chg"], "days_to_festival_tmrw": days_left,
                    "festival_week_tmrw": int(days_left <= 7), "wedding_season_tmrw": int(wedding)}
        st.markdown("**So what would gold cost in India tomorrow?**")
        r1, r2 = st.columns(2)
        for col, name in [(r1, "without"), (r2, "with")]:
            m, feats = what_if_models()[name]
            change = m.predict(pd.DataFrame([scenario])[feats])[0]
            col.metric(f"Forecast {name} festival & wedding features", f"₹{price * (1 + change / 100):,.0f}",
                       f"{change:+.2f}% vs today")
        st.caption("Forecasts from Linear Regression trained on 2014–2021, chosen here because it's easy to "
                   "interpret and behaves sensibly for unusual inputs. Crude oil and the US Dollar Index are "
                   "kept at their real values for the day.")

with tab_compare:
    st.markdown("#### How much better than the naive guess is each model?")
    st.caption(f"The naive guess says tomorrow = today (RMSE ₹{baseline_rmse:.1f}). "
               "Bars above zero beat it; bars below zero do worse.")
    fig = go.Figure()
    for setting, colour in [("without seasonal", WITHOUT), ("with seasonal", WITH)]:
        part = scored[scored["Setting"] == setting].set_index("Model").loc[MODELS]
        fig.add_trace(go.Bar(x=MODELS, y=part["Improvement"], name=setting.capitalize() + " features",
                             marker_color=colour, marker_line_width=0,
                             customdata=part[["RMSE", "MAE", "R2"]],
                             hovertemplate="%{x}<br>Improvement ₹%{y:.1f}<br>RMSE ₹%{customdata[0]:.1f}"
                                           "<br>MAE ₹%{customdata[1]:.1f}<br>R² %{customdata[2]:.4f}<extra></extra>"))
    fig.add_hline(y=0, line_color=ACTUAL, line_width=1)
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08, hovermode="closest")
    fig.update_yaxes(title="RMSE improvement (₹)", tickprefix="₹")
    st.plotly_chart(style_chart(fig, 430), width="stretch")

    table = scored.pivot(index="Model", columns="Setting", values=["RMSE", "MAE"]).loc[MODELS].round(1)
    table.columns = [f"{m} · {s}" for m, s in table.columns]
    st.dataframe(table, width="stretch")

with tab_explore:
    e1, e2 = st.columns([1, 2])
    model_e = e1.selectbox("Model ", MODELS, index=0)
    start, end = e2.slider("Date range", min_value=preds.index.min().date(), max_value=preds.index.max().date(),
                           value=(pd.Timestamp("2023-03-01").date(), pd.Timestamp("2023-04-30").date()),
                           format="MMM YYYY")
    part = preds.loc[str(start):str(end)]
    dates = [next_trading_day(d) for d in part.index]   # predictions are for the next day
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates, y=part["actual"], name="Actual", line=dict(color=ACTUAL, width=2.5)))
    fig.add_trace(go.Scatter(x=dates, y=part[f"{model_e} (without seasonal)"], name="Without seasonal",
                             line=dict(color=WITHOUT, width=1.8)))
    fig.add_trace(go.Scatter(x=dates, y=part[f"{model_e} (with seasonal)"], name="With seasonal",
                             line=dict(color=WITH, width=1.8)))
    for fdate, fname in FESTIVALS.items():
        if pd.Timestamp(start) <= fdate <= pd.Timestamp(end):
            fig.add_vline(x=fdate, line_color=GOLD, line_dash="dash", line_width=1)
            fig.add_annotation(x=fdate, y=1.02, yref="paper", text=fname, showarrow=False,
                               font=dict(color=GOLD, size=11))
    fig.update_yaxes(tickprefix="₹", tickformat=",")
    st.plotly_chart(style_chart(fig, 460), width="stretch")
    st.caption("Notice the predictions trail the actual price by about a day: daily gold moves are "
               "close to random, so the best models stay near the latest price. Dashed gold lines mark festivals.")
