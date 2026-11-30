"""Greenlight: What should Netflix's next original be?

A Plotly Dash dashboard that finds where a country watches a genre heavily but makes little of it.
It is organised like the Superstore dashboard from class:
    0. Global style
    1. Load and prepare data
    2. Helper functions and figures
    3. Build the Dash app
    4. Callbacks

Run locally:   python app.py      then open http://127.0.0.1:8050
On Render:     gunicorn app:server
"""

from pathlib import Path
from urllib.parse import quote

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, dcc, html, dash_table, Input, Output

# =========================
# 0. Global style
# =========================
BG, CARD, TEXT, MUTED, GRID = "#141414", "#1F1F1F", "#FFFFFF", "#B3B3B3", "#333333"
RED, BLUE = "#E50914", "#5B8FC9"  # watched vs. made (checked for color-blind safety)

dashboard_style = {"template": "plotly_dark"}
# One diverging color scale for the map and the heatmap: blue = made more, gray = even, red = opportunity.
GAP_COLORS = ["#8EC1F0", "#4A769F", "#3D3D3D", "#9E1B22", "#FF2E39"]
GAP_RANGE = [-30, 30]  # percentage points at each end of the scale
graph_config = {"displayModeBar": False, "scrollZoom": False}

card_style = {"backgroundColor": CARD, "border": "1px solid #2C2C2C", "borderRadius": "12px", "padding": "16px"}
row_style = {"display": "flex", "flexWrap": "wrap", "gap": "14px", "marginBottom": "14px"}
label_style = {"display": "block", "fontSize": "11px", "textTransform": "uppercase", "letterSpacing": ".09em",
               "color": MUTED, "marginBottom": "6px"}
title_style = {"fontSize": "26px"}
caption_style = {"color": MUTED, "fontSize": "13.5px", "margin": "2px 0 8px", "minHeight": "2.6em"}
small_text = {"fontSize": "12px", "color": MUTED}

# =========================
# 1. Load and prepare data
# =========================
folder = Path(__file__).resolve().parent
catalog = pd.read_csv(folder / "catalog_clean.csv").fillna({"genres": "", "country": ""})
top10 = pd.read_csv(folder / "top10_genre_country.csv").fillna({"genres": "", "rating": "", "source": ""})
gap = pd.read_csv(folder / "gap_table.csv")

TYPES = ["Movie", "TV Show"]
WEEKS = sorted(top10["week"].unique())

# Top 10 slots that have a genre
slots = top10[top10["genres"] != ""].copy()
# One row per slot per genre. Each slot has one vote, split across its genres.
votes = slots.assign(genre=slots["genres"].str.split("|"))
votes["vote"] = 1 / votes["genre"].str.len()
votes = votes.explode("genre")

# One genre order everywhere: the genres with the biggest average opportunity come first.
GENRES = list(gap[gap["type"] == "Both"].groupby("genre")["gap"].mean().sort_values(ascending=False).index)
REGIONS = ["All regions", "Americas", "Europe", "Asia", "Africa", "Oceania"]
TYPE_LABEL = {"Both": "movies and series", "Movie": "movies", "TV Show": "series"}
GENRE_PHRASE = {
    "Drama": "drama", "Comedy": "comedy", "Action & Adventure": "action-adventure",
    "Thriller & Crime": "crime thriller", "Horror": "horror", "Romance": "romance",
    "Sci-Fi & Fantasy": "sci-fi / fantasy", "Documentary": "documentary", "Reality": "reality",
    "Kids & Family": "family", "Anime": "anime",
}
SHORT_GENRE = {"Action & Adventure": "Action", "Thriller & Crime": "Thriller/Crime",
               "Sci-Fi & Fantasy": "Sci-Fi", "Kids & Family": "Family", "Documentary": "Docs"}
REGION_VIEW = {  # longitude range, latitude range, map projection
    "All regions": ([-170, 180], [-56, 78], "natural earth"),
    "Americas": ([-170, -30], [-57, 74], "equirectangular"),
    "Europe": ([-25, 45], [34, 72], "equirectangular"),
    "Asia": ([25, 150], [-12, 55], "equirectangular"),
    "Africa": ([-25, 60], [-37, 38], "equirectangular"),
    "Oceania": ([105, 185], [-50, 0], "equirectangular"),
}


# =========================
# 2. Helper functions and figures
# =========================
def filter_gap(selected_type, selected_region):
    dff = gap[gap["type"] == selected_type]
    if selected_region != "All regions":
        dff = dff[dff["region"] == selected_region]
    return dff


def biggest_gap(dff):
    best = dff.loc[dff["gap"].idxmax()]
    return best["country"], best["genre"]


def the(country):
    """Country name as it reads inside a sentence: 'the Netherlands', 'India'."""
    needs_the = ["Czech Republic", "Netherlands", "Philippines", "United Arab Emirates",
                 "United Kingdom", "United States"]
    return f"the {country}" if country in needs_the else country


def possessive(country):
    return the(country) + ("’" if country.endswith("s") else "’s")


def pts(value):
    """A share difference written as signed percentage points, e.g. +19 pts."""
    return f"{value * 100:+.0f} pts".replace("-", "−")


def month_span(weeks):
    """'Jul–Sep 2021' for a list of week dates."""
    first, last = pd.to_datetime(weeks[0]), pd.to_datetime(weeks[-1])
    start = f"{first:%b}" if first.year == last.year else f"{first:%b %Y}"
    return f"{start}–{last:%b %Y}"


def pitch_facts(country, selected_type):
    """Everything the pitch card says: top-gap genre, format, comparable hits, rating."""
    rows = gap[(gap["country"] == country) & (gap["type"] == selected_type)]
    if rows.empty:
        return None
    best = rows.loc[rows["gap"].idxmax()]
    genre = best["genre"]

    picked = votes[(votes["country"] == country) & (votes["genre"] == genre)]
    if selected_type == "Both":  # the format where this genre takes the larger share of the Top 10
        type_totals = slots[slots["country"] == country].groupby("type").size()
        share = picked.groupby("type")["vote"].sum() / type_totals
        movie_or_tv = share.reindex(TYPES).fillna(0).idxmax()
    else:
        movie_or_tv = selected_type

    charted = picked[picked["type"] == movie_or_tv]
    hits = (
        charted.groupby("title", as_index=False)
        .agg(weeks=("week", "nunique"), peak=("rank", "min"), rating=("rating", "first"))
        .sort_values(["weeks", "peak", "title"], ascending=[False, True, True])
        .head(3)
    )
    ratings = hits.loc[hits["rating"] != "", "rating"]
    if ratings.empty:
        ratings = charted.loc[charted["rating"] != "", "rating"]
    rating = ratings.value_counts(sort=False).idxmax() if len(ratings) else "Not rated"
    return {"row": best, "genre": genre, "format": movie_or_tv, "hits": hits, "rating": rating}


def weekly_share(country, selected_type, genre):
    """Share of the country's weekly Top 10 held by one genre (movies and series weighted equally)."""
    kinds = TYPES if selected_type == "Both" else [selected_type]
    dff = slots[(slots["country"] == country) & slots["type"].isin(kinds)]
    total = dff.groupby(["week", "type"]).size()
    picked = votes[(votes["country"] == country) & votes["type"].isin(kinds) & (votes["genre"] == genre)]
    share = picked.groupby(["week", "type"])["vote"].sum().reindex(total.index, fill_value=0) / total
    return share.groupby("week").mean().reindex(WEEKS)


def style_figure(fig, **layout):
    """Dark background, fonts and hover boxes shared by every chart."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color=MUTED, size=12),
        hoverlabel=dict(bgcolor="#0B0B0B", bordercolor=RED, font=dict(color=TEXT, size=13)),
        margin=dict(l=8, r=8, t=8, b=8),
    )
    fig.update_layout(**layout)
    return fig


def message_figure(text, height=None):
    """What a chart shows when the filters leave nothing to draw."""
    fig = go.Figure()
    fig.add_annotation(text=text, showarrow=False, x=0.5, y=0.5, xref="paper", yref="paper")
    return style_figure(fig, height=height, template="plotly_dark", xaxis_visible=False, yaxis_visible=False)


# ---------- Chart 1: choropleth map ----------
def make_map(dff, genre, country, region):
    data = dff[dff["genre"] == genre].copy()
    if data.empty:
        return message_figure("Nothing to map for these filters.")
    data["gap_pts"] = data["gap"] * 100
    data["watched"] = data["demand_share"] * 100
    data["made"] = data["supply_share"] * 100
    data["gap_text"] = data["gap"].map(pts)
    hover_columns = ["country", "watched", "made", "country_titles", "gap_text"]
    hover = ("<b>%{customdata[0]}</b><br>" + genre +
             "<br>Watched: %{customdata[1]:.1f}% of Top 10 mix"
             "<br>Made locally: %{customdata[2]:.1f}% of %{customdata[3]:,} titles"
             "<br>Gap: <b>%{customdata[4]}</b><extra></extra>")

    fig = px.choropleth(
        data, locations="iso3", color="gap_pts", color_continuous_scale=GAP_COLORS,
        range_color=GAP_RANGE, custom_data=hover_columns, **dashboard_style,
    )
    chosen = data["country"] == country  # the selected country gets a white outline
    fig.update_traces(
        hovertemplate=hover,
        marker_line_color=[TEXT if c else "#777777" for c in chosen],
        marker_line_width=[2.5 if c else 0.5 for c in chosen],
    )

    # Very small places are hard to see and click, so they also get a dot.
    small = data[data["iso3"].isin(["HKG", "SGP", "LBN"])]
    if not small.empty:
        dots = px.scatter_geo(small, locations="iso3", color="gap_pts", custom_data=hover_columns)
        dots.update_traces(
            hovertemplate=hover, marker_size=11, marker_line_width=1.5,
            marker_line_color=[TEXT if c == country else "#999999" for c in small["country"]],
        )
        fig.add_trace(dots.data[0])

    longitude, latitude, projection = REGION_VIEW[region]
    fig.update_geos(
        resolution=50, projection_type=projection, lonaxis_range=longitude, lataxis_range=latitude,
        showframe=False, showcoastlines=False, showland=True, landcolor="#272727", showcountries=True,
        countrycolor="#3F3F3F", showocean=False, showlakes=False, bgcolor="rgba(0,0,0,0)",
    )
    colorbar = dict(
        orientation="h", x=0.5, y=-0.02, yanchor="top", len=0.7, thickness=10, outlinewidth=0,
        tickvals=[-30, -15, 0, 15, 30], ticktext=["−30", "−15", "0", "+15", "+30 pts"],
        title=dict(text="← made more than watched  ·  watched more than made →", side="top",
                   font=dict(size=11)),
    )
    return style_figure(fig, coloraxis_colorbar=colorbar, margin=dict(l=0, r=0, t=0, b=58), dragmode=False)


# ---------- Chart 2: heatmap ----------
def make_heatmap(dff, country, genre):
    # Top 15 countries by their largest gap, plus the selected country
    countries = list(dff.groupby("country")["gap"].max().nlargest(15).index)
    if country in set(dff["country"]) and country not in countries:
        countries.append(country)
    data = dff[dff["country"].isin(countries)]

    def grid(column):  # countries as rows, genres as columns
        table = data.pivot(index="country", columns="genre", values=column)
        return table.reindex(index=countries, columns=GENRES)

    gap_grid = grid("gap") * 100
    fig = px.imshow(
        gap_grid, color_continuous_scale=GAP_COLORS, zmin=GAP_RANGE[0], zmax=GAP_RANGE[1],
        aspect="auto", **dashboard_style,
    )
    watched, made, difference = grid("demand_share"), grid("supply_share"), grid("gap")
    hover_values = [[[f"{watched.loc[c, g]:.1%}", f"{made.loc[c, g]:.1%}", pts(difference.loc[c, g])]
                     for g in GENRES] for c in countries]
    cell_labels = gap_grid.map(lambda v: f"+{v:.0f}" if v >= 9.5 else "")  # label only the big gaps
    fig.update_traces(
        xgap=2, ygap=2, text=cell_labels.values, texttemplate="%{text}", textfont_color=TEXT,
        customdata=hover_values,
        hovertemplate=("<b>%{y} · %{x}</b><br>Watched: %{customdata[0]}<br>Made locally: %{customdata[1]}"
                       "<br>Gap: <b>%{customdata[2]}</b><extra>Click for pitch</extra>"),
    )
    # Outline the selected genre column and the selected cell
    column = GENRES.index(genre)
    fig.add_shape(type="rect", x0=column - 0.5, x1=column + 0.5, y0=-0.5, y1=len(countries) - 0.5,
                  line=dict(color="#8A8A8A", width=1))
    if country in countries:
        row = countries.index(country)
        fig.add_shape(type="rect", x0=column - 0.5, x1=column + 0.5, y0=row - 0.5, y1=row + 0.5,
                      line=dict(color=TEXT, width=3))

    fig.update_xaxes(side="top", tickangle=-35, title_text="", fixedrange=True, tickvals=GENRES,
                     ticktext=[SHORT_GENRE.get(g, g) for g in GENRES])
    fig.update_yaxes(title_text="", fixedrange=True, automargin=True, tickvals=countries,
                     ticktext=[f"<b>{c}</b>" if c == country else c for c in countries])
    colorbar = dict(thickness=10, len=0.8, outlinewidth=0, title=dict(text="pts", side="top"),
                    tickvals=[-30, -15, 0, 15, 30], ticktext=["−30", "−15", "0", "+15", "+30"])
    return style_figure(fig, height=90 + 29 * len(countries), coloraxis_colorbar=colorbar)


# ---------- Chart 3: grouped horizontal bars ----------
def make_bars(rows, genre):
    data = rows[(rows["demand_share"] > 0) | (rows["supply_share"] > 0)].sort_values("gap", ascending=False)
    genre_order = list(data["genre"])
    bars = data.rename(columns={"supply_share": "Made locally", "demand_share": "Watched (Top 10)"}).melt(
        id_vars="genre", value_vars=["Made locally", "Watched (Top 10)"],
        var_name="series", value_name="share",
    )
    bars["share"] = bars["share"] * 100

    fig = px.bar(
        bars, x="share", y="genre", color="series", orientation="h", barmode="group",
        color_discrete_map={"Watched (Top 10)": RED, "Made locally": BLUE},
        category_orders={"genre": genre_order}, **dashboard_style,
    )
    fig.update_traces(selector=dict(name="Watched (Top 10)"), hovertemplate=(
        f"<b>%{{y}}</b><br>Watched: %{{x:.1f}}% of mix<br>from {data['demand_total'].iloc[0]:,} "
        "Top 10 slots<extra></extra>"))
    fig.update_traces(selector=dict(name="Made locally"), hovertemplate=(
        f"<b>%{{y}}</b><br>Made locally: %{{x:.1f}}% of mix<br>from {data['country_titles'].iloc[0]:,} "
        "titles<extra></extra>"))
    # Label only the biggest gap and the genre picked in the filter
    for name in dict.fromkeys([genre_order[0], genre]):
        if name in genre_order:
            row = data[data["genre"] == name].iloc[0]
            fig.add_annotation(y=name, x=max(row["demand_share"], row["supply_share"]) * 100,
                               text=f"<b>{pts(row['gap'])}</b>", showarrow=False, xanchor="left", xshift=6,
                               font=dict(color=TEXT))
    widest = bars["share"].max()
    fig.update_xaxes(title_text="", ticksuffix="%", gridcolor=GRID, zeroline=False,
                     range=[0, widest * 1.18], fixedrange=True)
    fig.update_yaxes(title_text="", automargin=True, fixedrange=True, tickvals=genre_order,
                     ticktext=[f"<b>{g}</b>" if g == genre else g for g in genre_order])
    return style_figure(
        fig, height=430, bargap=0.28, bargroupgap=0.06, barcornerradius=3, margin=dict(l=8, r=8, t=34, b=8),
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", traceorder="reversed", title_text=""),
    )


# ---------- Chart 4: line chart ----------
def make_trend(share, made_share):
    trend = pd.DataFrame({
        "week": pd.to_datetime(share.index),
        "Each week": share.values * 100,
        "4-week average": share.rolling(4, min_periods=1).mean().values * 100,
        "Made locally": made_share * 100,
    })
    lines = trend.melt(id_vars="week", var_name="series", value_name="share")
    fig = px.line(
        lines, x="week", y="share", color="series",
        color_discrete_map={"Each week": RED, "4-week average": RED, "Made locally": BLUE},
        **dashboard_style,
    )
    fig.update_traces(hovertemplate="%{y:.1f}%")
    fig.update_traces(selector=dict(name="Each week"), line_width=1, opacity=0.4)
    fig.update_traces(selector=dict(name="4-week average"), line_width=3)
    fig.update_xaxes(title_text="", showgrid=False, tickformat="%b<br>%Y", fixedrange=True)
    fig.update_yaxes(title_text="", ticksuffix="%", gridcolor=GRID, rangemode="tozero", fixedrange=True)
    return style_figure(
        fig, height=430, hovermode="x unified", margin=dict(l=8, r=8, t=34, b=8),
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", title_text=""),
    )


# ---------- Number cards (BANs) ----------
def ban(value, label, color=TEXT):
    return html.Div(
        style={**card_style, "flex": "1 1 160px", "textAlign": "center", "borderTop": "3px solid #3A3A3A"},
        children=[
            html.Div(value, style={"fontSize": "30px", "fontWeight": "bold", "color": color}),
            html.Div(label, style=small_text),
        ],
    )


def make_bans(dff, selected_type):
    if dff.empty:
        return [ban("0", "countries analyzed"), ban("0", "Top 10 slots analyzed"),
                ban("0", "locally made titles"), ban("0", "genre families"), ban("—", "biggest gap")]
    countries = dff["country"].unique()
    kinds = TYPES if selected_type == "Both" else [selected_type]
    watched = slots[slots["country"].isin(countries) & slots["type"].isin(kinds)]
    made = catalog[catalog["country"].isin(countries) & catalog["type"].isin(kinds)]
    families = dff[(dff["demand_share"] > 0) | (dff["supply_share"] > 0)]["genre"].nunique()
    best = dff.loc[dff["gap"].idxmax()]
    return [
        ban(f"{len(countries)}", "countries analyzed"),
        ban(f"{len(watched):,}", "Top 10 slots analyzed"),
        ban(f"{made['show_id'].nunique():,}", "locally made titles"),
        ban(f"{families}", "genre families"),
        ban(pts(best["gap"]), f"biggest gap: {best['genre']} in {the(best['country'])}", "#FF3D47"),
    ]


# ---------- Pitch card ----------
def make_pitch_card(country, selected_type):
    facts = pitch_facts(country, selected_type) if country else None
    if facts is None:
        return html.P("No pitch for these filters yet. Pick another type or region, or press Reset.",
                      style={"color": MUTED})
    row, genre = facts["row"], facts["genre"]
    article = "An" if row["adjective"][0] in "AEIOU" else "A"
    noun = "movie" if facts["format"] == "Movie" else "series"

    hit_rows = []
    for number, hit in enumerate(facts["hits"].itertuples(), start=1):
        hit_rows.append(html.Div(
            style={"display": "flex", "alignItems": "center", "gap": "10px", "padding": "8px 0",
                   "borderBottom": "1px solid #333"},
            children=[
                html.Span(number, style={"color": RED, "fontSize": "22px", "fontWeight": "bold"}),
                html.Span(hit.title, style={"flex": "1", "fontWeight": "bold", "fontSize": "14px"}),
                html.Span(f"{hit.weeks} wk{'s' if hit.weeks != 1 else ''}", style=small_text),
                html.Span(hit.rating, style={"fontSize": "11px", "border": "1px solid #6A6A6A",
                                             "borderRadius": "4px", "padding": "1px 6px"}) if hit.rating else None,
            ],
        ))

    return [
        # A new key makes the stamp animation play again for each new pitch
        html.Div("GREENLIGHT", className="stamp", key=f"{country}-{selected_type}", style={
            "position": "absolute", "top": "16px", "right": "14px", "border": f"3px solid {RED}",
            "color": "#FF3D47", "borderRadius": "8px", "padding": "2px 12px", "fontSize": "27px",
            "fontFamily": "'Bebas Neue', Impact, sans-serif", "letterSpacing": ".12em",
            "transform": "rotate(9deg)"}),
        html.Div("Netflix's next original", style={**label_style, "marginTop": "48px"}),
        html.H2(f"{article} {row['adjective']} {GENRE_PHRASE[genre]} {noun}", className="headline",
                style={"fontSize": "40px", "lineHeight": "1", "margin": "6px 0 12px"}),
        html.P(style={"fontSize": "14.5px", "lineHeight": "1.55"}, children=[
            html.B(genre), " makes up ",
            html.B(f"{row['demand_share']:.0%}", style={"color": "#FF3D47"}),
            f" of {possessive(country)} Top 10 mix ({TYPE_LABEL[selected_type]}) but only ",
            html.B(f"{row['supply_share']:.0%}", style={"color": "#8EC1F0"}),
            f" of the Netflix titles made in {the(country)}: a gap of ", html.B(pts(row["gap"])), ".",
        ]),
        html.Div("Comparable hits in this Top 10", style={**label_style, "marginTop": "14px"}),
        html.Div(hit_rows, style={"marginBottom": "12px"}),
        html.Div(style={"display": "flex", "justifyContent": "space-between", "alignItems": "center"}, children=[
            html.Span("Suggested rating"),
            html.Span(facts["rating"], style={"fontWeight": "bold", "border": "2px solid #fff",
                                              "borderRadius": "6px", "padding": "2px 10px"}),
        ]),
        html.Div(f"Based on {row['country_titles']:,} locally made titles · "
                 f"{row['coverage']:.0%} of Top 10 slots matched to a genre",
                 style={**small_text, "marginTop": "12px"}),
        html.Div("⚠ Small sample: treat with caution",
                 style={**small_text, "color": "#FFD166", "fontWeight": "bold", "marginTop": "6px"})
        if row["country_titles"] < 50 else None,
    ]


# ---------- Text and charts for the shared filters ----------
def overview_content(selected_type, selected_region, genre, country):
    dff = filter_gap(selected_type, selected_region)
    bans = make_bans(dff, selected_type)
    map_title = f"Where is {genre} underproduced?"
    if dff.empty:
        thing = {"Both": "titles", "Movie": "movies", "TV Show": "TV series"}[selected_type]
        note = f"No country in {selected_region} has 20+ locally made {thing}. Try another type or region."
        empty = message_figure(note.replace(". Try", ".<br>Try"))
        return [bans, map_title, note, empty, note, message_figure("Nothing to compare for these filters.", 360)]

    data = dff[dff["genre"] == genre]
    best = data.loc[data["gap"].idxmax()]
    if best["gap"] > 0:
        leader = the(best["country"])
        map_note = (f"{leader[0].upper()}{leader[1:]} has the widest {genre} gap ({pts(best['gap'])}). "
                    f"{(data['gap'] > 0).sum()} of {len(data)} countries watch more of it than they make. "
                    "Click a country for its pitch.")
    else:
        map_note = f"Every country here already makes as much {genre} as it watches, or more."
    top = dff.loc[dff["gap"].idxmax()]
    heat_note = (f"Reddest cell: {top['genre']} in {the(top['country'])} ({pts(top['gap'])}). "
                 "Top 15 countries by their largest gap. Click any cell to pitch it.")
    return [bans, map_title, map_note, make_map(dff, genre, country, selected_region),
            heat_note, make_heatmap(dff, country, genre)]


# ---------- Text and charts for the selected country ----------
def country_content(country, genre, selected_type):
    rows = gap[(gap["country"] == country) & (gap["type"] == selected_type)]
    if rows.empty:
        text = "No country selected."
        empty = message_figure(text, 430)
        return [make_pitch_card(None, selected_type), "Watched vs. made", text, empty, [],
                "Is demand growing?", text, empty]

    best = rows.loc[rows["gap"].idxmax()]
    worst = rows.loc[rows["gap"].idxmin()]
    bar_title = f"{country}: watched vs. made"
    bar_note = (f"{best['genre']} stands out: {best['demand_share']:.0%} of viewing mix vs. "
                f"{best['supply_share']:.0%} of production. Most over-made: {worst['genre']} "
                f"({pts(worst['gap'])}).")
    table = [{"Genre": r.genre, "Watched": f"{r.demand_share:.1%}", "Made": f"{r.supply_share:.1%}",
              "Gap": pts(r.gap)} for r in rows.sort_values("gap", ascending=False).itertuples()]

    # Compare the first 13 weeks with the last 13 weeks
    pick = rows[rows["genre"] == genre].iloc[0]
    share = weekly_share(country, selected_type, genre)
    known = share.dropna()
    first, last = known.iloc[:13], known.iloc[-13:]
    change = last.mean() - first.mean()
    verdict = "Growing" if change >= 0.02 else "Fading" if change <= -0.02 else "Holding steady"
    trend_title = f"{genre} in {possessive(country)} Top 10"
    trend_note = (f"{verdict}: {first.mean():.0%} in {month_span(first.index)}, {last.mean():.0%} in "
                  f"{month_span(last.index)}. Local production is {pick['supply_share']:.0%}.")

    return [make_pitch_card(country, selected_type), bar_title, bar_note, make_bars(rows, genre), table,
            trend_title, trend_note, make_trend(share, pick["supply_share"])]


# =========================
# 3. Build the Dash app
# =========================
app = Dash(
    __name__,
    title="Greenlight",
    external_stylesheets=[
        "https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Inter:wght@400;600;700&display=swap"],
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
)
server = app.server  # required by Render / gunicorn

# Only the few things inline styles cannot do: dropdown colors, selected button, animation, phone sizes
app.index_string = """<!DOCTYPE html>
<html lang="en"><head>{%metas%}<title>{%title%}</title>{%favicon%}{%css%}
<style>
:root{--Dash-Fill-Inverse-Strong:#2A2A2A;--Dash-Text-Strong:#FFF;--Dash-Text-Primary:#FFF;--Dash-Text-Weak:#B3B3B3;
  --Dash-Stroke-Strong:#4A4A4A;--Dash-Stroke-Weak:#3A3A3A;--Dash-Fill-Interactive-Strong:#E50914;
  --Dash-Fill-Interactive-Weak:rgba(229,9,20,.18);--Dash-Fill-Primary-Hover:rgba(255,255,255,.08);}
*{box-sizing:border-box;}
body{margin:0;background:#141414;color:#FFF;font-family:Inter,'Segoe UI',sans-serif;}
h1,h2,h3{font-family:'Bebas Neue',Impact,sans-serif;font-weight:400;letter-spacing:.03em;margin:0;}
a{color:#B3B3B3;}
#type-filter label{background:transparent !important;padding:0;}
#type-filter .dash-options-list-option-wrapper{position:absolute;opacity:0;}
#type-filter .selected .dash-options-list-option-text{background:#E50914;border-color:#E50914 !important;}
.stamp{animation:stamp .55s cubic-bezier(.2,.9,.3,1.3) both;}
@keyframes stamp{0%{opacity:0;transform:rotate(-8deg) scale(2.6);}100%{opacity:1;transform:rotate(9deg) scale(1);}}
#map{height:470px !important;}
.swipe-hint{display:none;}
@media (max-width:767px){#map{height:250px !important;} #heatmap{min-width:640px;} .swipe-hint{display:block;}}
</style></head>
<body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body></html>"""

# Original icon: Google's Material "movie" symbol, drawn inline in the accent color
movie_icon = "data:image/svg+xml;utf8," + quote(
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="{RED}"><path d="M18 4l2 4h-3l-2-4h-2l2 4h-3'
    'l-2-4H8l2 4H7L5 4H4c-1.1 0-1.99.9-1.99 2L2 18c0 1.1.9 2 2 2h16c1.1 0 2-.9 2-2V4h-4z"/></svg>')


def dropdown(label, component_id, choices, value):
    return html.Div(style={"flex": "1 1 170px"}, children=[
        html.Label(label, style=label_style),
        dcc.Dropdown(id=component_id, options=[{"label": c, "value": c} for c in choices],
                     value=value, clearable=False),
    ])


def chart_card(graph_id, flex, title="", extra=None, hint=None):
    """A card with a title, a one-line takeaway and a chart."""
    return html.Div(style={**card_style, "flex": flex, "minWidth": 0}, children=[
        html.H3(title, id=f"{graph_id}-title", style=title_style),
        html.P(id=f"{graph_id}-caption", style=caption_style),
        html.P(hint, className="swipe-hint", style=small_text) if hint else None,
        html.Div(dcc.Graph(id=graph_id, config=graph_config), style={"overflowX": "auto"}),
        extra,
    ])


# The dashboard opens on the largest gap, so nothing is blank
start_country, start_genre = biggest_gap(filter_gap("Both", "All regions"))

numbers_table = html.Details(style={"fontSize": "13px", "color": MUTED, "marginTop": "8px"}, children=[
    html.Summary("Show the numbers", style={"cursor": "pointer", "marginBottom": "8px"}),
    dash_table.DataTable(
        id="bars-table",
        columns=[{"name": c, "id": c} for c in ["Genre", "Watched", "Made", "Gap"]],
        style_table={"overflowX": "auto"},
        style_cell={"backgroundColor": CARD, "color": TEXT, "border": "1px solid #333", "fontSize": "13px",
                    "fontFamily": "Inter, sans-serif", "padding": "5px", "textAlign": "right"},
        style_cell_conditional=[{"if": {"column_id": "Genre"}, "textAlign": "left"}],
        style_header={"fontWeight": "bold", "backgroundColor": "#2A2A2A"},
    ),
])

matched = round((top10["source"] != "").mean() * 100)
from_catalog = round((top10["source"] == "catalog").mean() * 100)
tagged_count = len(top10[top10["source"] == "tagged"][["title", "type"]].drop_duplicates())

app.layout = html.Div(
    style={"maxWidth": "1380px", "margin": "0 auto", "padding": "20px 16px 32px"},
    children=[
        # -------- Header ----------
        html.Div(
            style={"display": "flex", "alignItems": "center", "gap": "16px", "marginBottom": "16px",
                   "borderBottom": f"3px solid {RED}", "paddingBottom": "14px"},
            children=[
                html.Img(src=movie_icon, alt="Film clapperboard icon", style={"width": "52px"}),
                html.Div([
                    html.H1([html.Span("Green", style={"color": RED}), "light"],
                            style={"fontSize": "58px", "lineHeight": ".95"}),
                    html.P("What should Netflix's next original be? Find where a country watches a genre "
                           "heavily but makes little of it.", style={"color": MUTED, "margin": "2px 0 0"}),
                ]),
            ],
        ),

        # -------- Filters ----------
        html.Div(
            style={**card_style, **row_style, "alignItems": "flex-end"},
            children=[
                html.Div(style={"flex": "2 1 300px"}, children=[
                    html.Label("Type", style=label_style),
                    dcc.RadioItems(
                        id="type-filter",
                        options=[{"label": "Movies + TV", "value": "Both"}, {"label": "Movies", "value": "Movie"},
                                 {"label": "TV series", "value": "TV Show"}],
                        value="Both", inline=True,
                        labelStyle={"border": "1px solid #4A4A4A", "borderRadius": "999px", "padding": "6px 14px",
                                    "marginRight": "6px", "fontSize": "13px", "cursor": "pointer"},
                    ),
                ]),
                dropdown("Region", "region-filter", REGIONS, "All regions"),
                dropdown("Genre", "genre-filter", sorted(GENRES), start_genre),
                dropdown("Country", "country-filter", sorted(gap["country"].unique()), start_country),
                html.A("Reset", href="/", className="reset",
                       style={"border": "1px solid #4A4A4A", "borderRadius": "8px", "padding": "7px 14px",
                              "color": TEXT, "textDecoration": "none", "fontSize": "13px"}),
            ],
        ),

        # -------- Number cards ----------
        html.Div(id="bans", style=row_style),

        # -------- Map and pitch card ----------
        html.Div(style=row_style, children=[
            chart_card("map", "2.6 1 560px"),
            html.Div(id="pitch", style={
                **card_style, "flex": "1 1 330px", "position": "relative", "overflow": "hidden",
                "border": f"1px solid {RED}", "background": f"linear-gradient(160deg, #2A1214 0%, {CARD} 46%)"}),
        ]),

        # -------- Heatmap ----------
        html.Div(style=row_style, children=[
            chart_card("heatmap", "1 1 100%", title="The biggest openings, country by genre",
                       hint="Swipe sideways to see every genre →"),
        ]),

        # -------- Bars and trend ----------
        html.Div(style=row_style, children=[
            chart_card("bars", "1 1 440px", extra=numbers_table),
            chart_card("trend", "1 1 440px"),
        ]),

        # -------- Footer ----------
        html.Div(
            style={"color": "#9A9A9A", "fontSize": "12.5px", "lineHeight": "1.6",
                   "borderTop": "1px solid #2C2C2C", "paddingTop": "14px"},
            children=[
                html.Div([
                    html.B("Data: "),
                    html.A("Netflix Movies and TV Shows (Kaggle, shivamb)",
                           href="https://www.kaggle.com/datasets/shivamb/netflix-shows", target="_blank"),
                    " for what each country makes (titles added through September 2021) · ",
                    html.A("Netflix Top 10 by country", href="https://www.netflix.com/tudum/top10", target="_blank"),
                    f" for what it watches ({len(WEEKS)} weeks, July 2021 – June 2022).",
                ]),
                html.Div([
                    html.B("Method: "),
                    "each title has one vote, split evenly across its genre families, so watched and made both "
                    "add to 100%. Gap = watched share − made share. “Movies + TV” weights movies and series "
                    "equally on the watched side. Countries need 20+ locally made titles. ",
                    f"{matched}% of Top 10 slots were matched to a genre: {from_catalog}% from the catalog and "
                    f"{matched - from_catalog}% from genres assigned with AI help to {tagged_count} popular "
                    "titles missing from it.",
                ]),
                html.Div([html.B("Read with care: "), "Top 10 lists show rank, not total viewers. A gap shows "
                          "where demand outruns local supply, not guaranteed success."]),
                html.Div("Built by Kulsum Chandoo · MIS 580C Python project · Not affiliated with Netflix."),
            ],
        ),
    ],
)


# =========================
# 4. Callbacks
# =========================
# 4.1 Which country and genre are selected? Filters and chart clicks decide.
@app.callback(
    [
        Output("country-filter", "options"),
        Output("country-filter", "value"),
        Output("genre-filter", "value"),
        Output("map", "clickData"),
        Output("heatmap", "clickData"),
    ],
    [
        Input("type-filter", "value"),
        Input("region-filter", "value"),
        Input("country-filter", "value"),
        Input("genre-filter", "value"),
        Input("map", "clickData"),
        Input("heatmap", "clickData"),
    ],
)
def update_selection(selected_type, selected_region, country, genre, map_click, heat_click):
    dff = filter_gap(selected_type, selected_region)
    countries = sorted(dff["country"].unique())

    # A click on the map picks the country
    if map_click:
        clicked = dff[dff["iso3"] == map_click["points"][0]["location"]]
        if not clicked.empty:
            country = clicked["country"].iloc[0]

    # A click on the heatmap picks the country (y) and the genre (x)
    if heat_click and heat_click["points"][0]["y"] in countries:
        country = heat_click["points"][0]["y"]
        genre = heat_click["points"][0]["x"]

    # If the filters removed the selected country, jump to the new biggest gap
    if not countries:
        country = None
    elif country not in countries:
        country, genre = biggest_gap(dff)

    options = [{"label": c, "value": c} for c in countries]
    # Clearing clickData lets the same spot be clicked again
    return options, country, genre, None, None


# 4.2 Redraw the number cards, charts and pitch card
@app.callback(
    [
        Output("bans", "children"),
        Output("map-title", "children"),
        Output("map-caption", "children"),
        Output("map", "figure"),
        Output("heatmap-caption", "children"),
        Output("heatmap", "figure"),
        Output("pitch", "children"),
        Output("bars-title", "children"),
        Output("bars-caption", "children"),
        Output("bars", "figure"),
        Output("bars-table", "data"),
        Output("trend-title", "children"),
        Output("trend-caption", "children"),
        Output("trend", "figure"),
    ],
    [
        Input("type-filter", "value"),
        Input("region-filter", "value"),
        Input("genre-filter", "value"),
        Input("country-filter", "value"),
    ],
)
def update_dashboard(selected_type, selected_region, genre, country):
    overview = overview_content(selected_type, selected_region, genre, country)
    details = country_content(country, genre, selected_type)
    return overview + details


if __name__ == "__main__":
    app.run(debug=False, port=8050)
