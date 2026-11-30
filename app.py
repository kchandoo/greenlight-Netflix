"""Greenlight: What should Netflix's next original be?

Three dashboards (tabs) that answer one question:
    1. Find the gap            Where is demand outrunning local supply?
    2. Will it last?           Do audiences keep watching this genre?
    3. Where else would it play?  Which other markets share this country's taste?

The code is organised like the Superstore dashboard from class:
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
from dash.exceptions import PreventUpdate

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

# One row per title per country: how many different weeks it spent in that country's Top 10
runs = votes.groupby(["country", "type", "genre", "title"], as_index=False).agg(weeks=("week", "nunique"))
runs["long_run"] = runs["weeks"] >= 4  # stayed a month or more
MIN_RUNS = 10  # fewest charting titles needed before tabs 2 and 3 compare anything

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
    points = int(round(value * 100))
    return "0 pts" if points == 0 else f"{points:+d} pts".replace("-", "−")


def month_span(weeks):
    """'Jul–Sep 2021' for a list of week dates."""
    first, last = pd.to_datetime(weeks[0]), pd.to_datetime(weeks[-1])
    start = f"{first:%b}" if first.year == last.year else f"{first:%b %Y}"
    return f"{start}–{last:%b %Y}"


def kinds_for(selected_type):
    return TYPES if selected_type == "Both" else [selected_type]


def best_format(country, selected_type, genre):
    """Movie or series: whichever gives this genre the larger share of the country's Top 10."""
    if selected_type != "Both":
        return selected_type
    picked = votes[(votes["country"] == country) & (votes["genre"] == genre)]
    type_totals = slots[slots["country"] == country].groupby("type").size()
    share = picked.groupby("type")["vote"].sum() / type_totals
    return share.reindex(TYPES).fillna(0).idxmax()


def pitch_facts(country, selected_type):
    """Everything the pitch card says: top-gap genre, format, comparable hits, rating."""
    rows = gap[(gap["country"] == country) & (gap["type"] == selected_type)]
    if rows.empty:
        return None
    best = rows.loc[rows["gap"].idxmax()]
    genre = best["genre"]

    movie_or_tv = best_format(country, selected_type, genre)
    charted = votes[(votes["country"] == country) & (votes["genre"] == genre) & (votes["type"] == movie_or_tv)]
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


def label_dots(fig, data, x, y, names):
    """Write country names beside scatter dots, moving a label down or further up if it would collide."""
    width, height = data[x].max() - data[x].min() or 1, data[y].max() - data[y].min() or 1
    placed = []
    for position, name in enumerate(names):  # the first name is the selected one
        row = data[data["country"] == name].iloc[0]
        across, up = (row[x] - data[x].min()) / width * 420, (row[y] - data[y].min()) / height * 340
        for shift in [16, -16, 31, -31, 46]:
            if all(abs(across - a) > 75 or abs(up + shift - b) > 13 for a, b in placed):
                break
        placed.append((across, up + shift))
        fig.add_annotation(x=row[x], y=row[y], text=f"<b>{name}</b>" if position == 0 else name,
                           showarrow=False, yshift=shift, font=dict(color=TEXT, size=12 if position == 0 else 11))


def message_figure(text, height=None):
    """What a chart shows when the filters leave nothing to draw."""
    fig = go.Figure()
    fig.add_annotation(text=text, showarrow=False, x=0.5, y=0.5, xref="paper", yref="paper")
    return style_figure(fig, height=height, template="plotly_dark", xaxis_visible=False, yaxis_visible=False)


def apply_map_view(fig, region):
    """Zoom the map to the region and give it the dark look."""
    longitude, latitude, projection = REGION_VIEW[region]
    fig.update_geos(
        resolution=50, projection_type=projection, lonaxis_range=longitude, lataxis_range=latitude,
        showframe=False, showcoastlines=False, showland=True, landcolor="#272727", showcountries=True,
        countrycolor="#3F3F3F", showocean=False, showlakes=False, bgcolor="rgba(0,0,0,0)",
    )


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

    apply_map_view(fig, region)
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


# ---------- Tab 1: text and charts for the selected country ----------
def country_content(country, genre, selected_type):
    rows = gap[(gap["country"] == country) & (gap["type"] == selected_type)]
    if rows.empty:
        text = "No country selected."
        return [make_pitch_card(None, selected_type), "Watched vs. made", text, message_figure(text, 430), []]

    best = rows.loc[rows["gap"].idxmax()]
    worst = rows.loc[rows["gap"].idxmin()]
    bar_title = f"{country}: watched vs. made"
    bar_note = (f"{best['genre']} stands out: {best['demand_share']:.0%} of viewing mix vs. "
                f"{best['supply_share']:.0%} of production. Most over-made: {worst['genre']} "
                f"({pts(worst['gap'])}).")
    table = [{"Genre": r.genre, "Watched": f"{r.demand_share:.1%}", "Made": f"{r.supply_share:.1%}",
              "Gap": pts(r.gap)} for r in rows.sort_values("gap", ascending=False).itertuples()]
    return [make_pitch_card(country, selected_type), bar_title, bar_note, make_bars(rows, genre), table]


# =========================
# Tab 2: Will it last?
# =========================
def staying_power(dff, selected_type, genre):
    """One row per country: its gap for the genre plus how long those titles stay in its Top 10."""
    picked = runs[runs["type"].isin(kinds_for(selected_type)) & (runs["genre"] == genre)]
    stats = picked.groupby("country", as_index=False).agg(
        titles=("title", "size"), avg_weeks=("weeks", "mean"), long_runs=("long_run", "mean"))
    table = dff[dff["genre"] == genre].merge(stats, on="country")
    return table[table["titles"] >= MIN_RUNS]


def typical_stay(selected_type, genre):
    """The median country's average stay for this genre (all regions)."""
    return staying_power(filter_gap(selected_type, "All regions"), selected_type, genre)["avg_weeks"].median()


def demand_trend(country, selected_type, genre):
    """Weekly share, plus the first and last 13 weeks that have data."""
    share = weekly_share(country, selected_type, genre)
    known = share.dropna()
    return share, known.iloc[:13], known.iloc[-13:]


# ---------- Chart 5: bubble scatter, gap against staying power ----------
def make_stay_scatter(table, genre, country, typical):
    if table.empty:
        return message_figure(f"No country here has {MIN_RUNS}+ charting {genre} titles.", 480)
    data = table.copy()
    data["gap_pts"] = data["gap"] * 100
    data["group"] = (data["country"] == country).map({True: "Selected country", False: "Other countries"})
    data = data.sort_values("group")  # draws the selected country last, on top

    fig = px.scatter(
        data, x="gap_pts", y="avg_weeks", size="titles", color="group", size_max=22,
        color_discrete_map={"Selected country": RED, "Other countries": "#8A8A8A"},
        custom_data=["country", "titles", "long_runs"], **dashboard_style,
    )
    fig.update_traces(
        marker_line_color=BG, marker_line_width=1,
        hovertemplate=("<b>%{customdata[0]}</b><br>Gap: %{x:+.0f} pts<br>Average stay: %{y:.1f} weeks"
                       "<br>%{customdata[2]:.0%} of %{customdata[1]} titles stayed 4+ weeks"
                       "<br><i>Click to select</i><extra></extra>"),
    )
    fig.add_hline(y=typical, line_color="#6A6A6A", line_width=1)
    fig.add_vline(x=0, line_color="#6A6A6A", line_width=1)

    # Name the selected country and the strongest "big gap, long stay" countries
    best = data[(data["gap"] > 0) & (data["avg_weeks"] > typical)].nlargest(4, "gap")
    names = [country] if country in set(data["country"]) else []
    names += [c for c in best["country"] if c != country][:3]
    label_dots(fig, data, "gap_pts", "avg_weeks", names)
    fig.add_annotation(text="Big gap and stays longer ↗", xref="paper", yref="paper", x=1, y=1.06,
                       showarrow=False, xanchor="right", font=dict(color="#FF3D47", size=12))
    fig.add_annotation(text="line = typical country", xref="paper", x=0, y=typical, yref="y",
                       showarrow=False, xanchor="left", yshift=9, font=dict(size=10))
    fig.update_xaxes(title_text="Gap in points (watched minus made)", gridcolor=GRID, zeroline=False,
                     fixedrange=True)
    fig.update_yaxes(title_text="Average weeks in the Top 10", gridcolor=GRID, fixedrange=True)
    return style_figure(fig, height=480, showlegend=False, margin=dict(l=8, r=8, t=34, b=8))


# ---------- Chart 6: box plot, weeks on chart by genre ----------
def make_stay_box(country, selected_type, genre):
    data = runs[(runs["country"] == country) & runs["type"].isin(kinds_for(selected_type))]
    counts = data.groupby("genre").size()
    data = data[data["genre"].isin(counts[counts >= MIN_RUNS].index)].copy()
    if data.empty:
        return message_figure(f"No genre here has {MIN_RUNS}+ charting titles.", 430)
    averages = data.groupby("genre", as_index=False)["weeks"].mean().sort_values("weeks", ascending=False)
    genre_order = list(averages["genre"])
    data["group"] = (data["genre"] == genre).map({True: "Selected genre", False: "Other genres"})

    fig = px.box(
        data, x="weeks", y="genre", color="group", orientation="h", hover_name="title",
        color_discrete_map={"Selected genre": RED, "Other genres": "#8A8A8A"},
        category_orders={"genre": genre_order}, **dashboard_style,
    )
    dots = px.scatter(averages, x="weeks", y="genre")  # diamonds mark each genre's average
    dots.update_traces(
        marker=dict(symbol="diamond", size=11, color=TEXT, line=dict(color=BG, width=1)),
        hovertemplate="<b>%{y}</b><br>Average: %{x:.1f} weeks<br><i>Click to select</i><extra></extra>",
    )
    fig.add_trace(dots.data[0])
    fig.update_xaxes(title_text="Weeks (log scale) · ◆ average", type="log", gridcolor=GRID,
                     tickvals=[1, 2, 3, 5, 10, 20, 50], fixedrange=True)
    fig.update_yaxes(title_text="", automargin=True, fixedrange=True, tickvals=genre_order,
                     ticktext=[f"<b>{g}</b>" if g == genre else g for g in genre_order])
    return style_figure(fig, height=430, showlegend=False, boxmode="overlay")


def make_stay_bans(country, selected_type, genre):
    data = runs[(runs["country"] == country) & runs["type"].isin(kinds_for(selected_type))]
    mine = data[data["genre"] == genre]
    if len(mine) < MIN_RUNS:
        return [ban("—", f"fewer than {MIN_RUNS} charting {genre} titles here"),
                ban(f"{len(mine)}", "charting title" if len(mine) == 1 else "charting titles")]
    overall = data.drop_duplicates(["type", "title"])["weeks"].mean()
    longest = mine.sort_values(["weeks", "title"], ascending=[False, True]).iloc[0]
    _, first, last = demand_trend(country, selected_type, genre)
    return [
        ban(f"{mine['weeks'].mean():.1f}", f"average weeks for {genre} in {the(country)}", "#FF3D47"),
        ban(f"{overall:.1f}", "average weeks for all titles there"),
        ban(f"{(mine['weeks'] >= 4).mean():.0%}", f"of {len(mine)} titles stayed 4+ weeks"),
        ban(f"{longest['weeks']}", f"weeks for the longest runner: {longest['title']}"),
        ban(pts(last.mean() - first.mean()), "demand change, first vs. last 13 weeks"),
    ]


def stay_content(selected_type, selected_region, genre, country):
    dff = filter_gap(selected_type, selected_region)
    scatter_title = f"Which countries have the {genre} gap and the staying power?"
    if dff.empty or country not in set(dff["country"]):
        text = "No country selected. Try another type or region."
        return [[ban("—", "no country selected")], scatter_title, text, message_figure(text, 480),
                "Weeks in the Top 10 by genre", text, message_figure(text, 430),
                "Is demand growing?", text, message_figure(text, 430)]

    table = staying_power(dff, selected_type, genre)
    typical = typical_stay(selected_type, genre)
    mine = table[table["country"] == country]
    if mine.empty:
        scatter_note = (f"{the(country)[0].upper()}{the(country)[1:]} has fewer than {MIN_RUNS} charting "
                        f"{genre} titles. Click a dot to pick another country.")
    else:
        value = mine["avg_weeks"].iloc[0]
        rank = int((table["avg_weeks"] > value).sum()) + 1
        scatter_note = (f"{genre} titles stay {value:.1f} weeks on average in {the(country)}: number {rank} of "
                        f"{len(table)} countries shown (typical: {typical:.1f}). Click a dot to switch country.")

    data = runs[(runs["country"] == country) & runs["type"].isin(kinds_for(selected_type))]
    stats = data.groupby("genre")["weeks"].agg(["mean", "size"])
    stats = stats[stats["size"] >= MIN_RUNS]
    if stats.empty:
        box_note = "Not enough charting titles to compare genres."
    else:
        leader = stats["mean"].idxmax()
        box_note = (f"{leader} titles stay longest here ({stats['mean'].max():.1f} weeks on average). "
                    "Click a diamond to switch genre.")

    share, first, last = demand_trend(country, selected_type, genre)
    change = last.mean() - first.mean()
    verdict = "Growing" if change >= 0.02 else "Fading" if change <= -0.02 else "Holding steady"
    pick = gap[(gap["country"] == country) & (gap["type"] == selected_type) & (gap["genre"] == genre)].iloc[0]
    trend_note = (f"{verdict}: {first.mean():.0%} in {month_span(first.index)}, {last.mean():.0%} in "
                  f"{month_span(last.index)}. Local production is {pick['supply_share']:.0%}.")

    return [make_stay_bans(country, selected_type, genre),
            scatter_title, scatter_note, make_stay_scatter(table, genre, country, typical),
            f"How long hits last in {the(country)}", box_note, make_stay_box(country, selected_type, genre),
            f"{genre} in {possessive(country)} Top 10", trend_note, make_trend(share, pick["supply_share"])]


# =========================
# Tab 3: Where else would it play?
# =========================
def taste_overlap(home, selected_type, genre):
    """For every other market: what share of the home market's charting titles also charted there?"""
    picked = runs[runs["type"].isin(kinds_for(selected_type)) & (runs["genre"] == genre)]
    home_titles = picked.loc[picked["country"] == home, ["type", "title", "weeks"]]
    everywhere = filter_gap(selected_type, "All regions")
    markets = everywhere[(everywhere["genre"] == genre) & (everywhere["country"] != home)].copy()
    same = picked.merge(home_titles[["type", "title"]], on=["type", "title"])
    markets["shared_titles"] = markets["country"].map(same.groupby("country").size()).fillna(0).astype(int)
    markets["shared"] = markets["shared_titles"] / max(len(home_titles), 1)
    # A partner market shares at least a typical amount of taste AND watches more of the genre than it makes
    markets["partner"] = (markets["shared"] >= markets["shared"].median()) & (markets["gap"] > 0)
    return markets.sort_values(["shared", "gap"], ascending=False), home_titles


# ---------- Chart 7: shared-taste map ----------
def make_travel_map(markets, home, compare, region):
    data = markets.copy()
    data["shared_pct"] = data["shared"] * 100
    data["gap_text"] = data["gap"].map(pts)
    hover = ("<b>%{customdata[0]}</b><br>Shared taste: %{customdata[1]:.0f}% (%{customdata[2]} titles)"
             "<br>Its own gap: %{customdata[3]}<br><i>Click to compare</i><extra></extra>")
    columns = ["country", "shared_pct", "shared_titles", "gap_text"]
    fig = px.choropleth(
        data, locations="iso3", color="shared_pct", custom_data=columns,
        range_color=[max(data["shared_pct"].min() - 5, 0), min(data["shared_pct"].max() + 5, 100)],
        color_continuous_scale=["#3B3032", "#8C1D22", "#FF2E39"], **dashboard_style,
    )
    fig.update_traces(
        hovertemplate=hover,
        marker_line_color=[TEXT if c == compare else "#777777" for c in data["country"]],
        marker_line_width=[2.5 if c == compare else 0.5 for c in data["country"]],
    )
    # The home market is drawn in white
    home_row = gap[gap["country"] == home].head(1)
    home_trace = px.choropleth(home_row, locations="iso3", color_discrete_sequence=["#FFFFFF"])
    home_trace.update_traces(showlegend=False, hovertemplate=f"<b>{home}</b><br>Home market<extra></extra>")
    fig.add_trace(home_trace.data[0])

    # Very small places also get a dot
    small = data[data["iso3"].isin(["HKG", "SGP", "LBN"])]
    if not small.empty:
        dots = px.scatter_geo(small, locations="iso3", color="shared_pct", custom_data=columns)
        dots.update_traces(hovertemplate=hover, marker_size=11, marker_line_width=1.5,
                           marker_line_color=[TEXT if c == compare else "#999999" for c in small["country"]])
        fig.add_trace(dots.data[0])
    apply_map_view(fig, region)
    colorbar = dict(orientation="h", x=0.5, y=-0.02, yanchor="top", len=0.7, thickness=10, outlinewidth=0,
                    ticksuffix="%", title=dict(text=f"shared taste with {home} (white)", side="top",
                                               font=dict(size=11)))
    return style_figure(fig, coloraxis_colorbar=colorbar, margin=dict(l=0, r=0, t=0, b=58), dragmode=False)


# ---------- Chart 8: bubble scatter, best second markets ----------
def make_partner_scatter(markets, home, compare, genre, middle):
    data = markets.copy()
    data["shared_pct"] = data["shared"] * 100
    data["gap_pts"] = data["gap"] * 100
    data["group"] = data["partner"].map({True: "Partner market", False: "Other market"})
    data.loc[data["country"] == compare, "group"] = "Comparing"
    fig = px.scatter(
        data, x="shared_pct", y="gap_pts", size="country_titles", color="group", size_max=22,
        color_discrete_map={"Other market": "#6F6F6F", "Partner market": RED, "Comparing": "#FFFFFF"},
        category_orders={"group": ["Other market", "Partner market", "Comparing"]},
        custom_data=["country", "shared_titles", "country_titles"], **dashboard_style,
    )
    fig.update_traces(
        marker_line_color=BG, marker_line_width=1, marker_sizemin=6,
        hovertemplate=("<b>%{customdata[0]}</b><br>Shared taste: %{x:.0f}% (%{customdata[1]} titles)"
                       "<br>Gap: %{y:+.0f} pts<br>%{customdata[2]:,} local titles<br><i>Click to compare</i><extra></extra>"),
    )
    fig.add_vline(x=middle * 100, line_color="#6A6A6A", line_width=1)
    fig.add_hline(y=0, line_color="#6A6A6A", line_width=1)
    names = [compare] + [c for c in data[data["partner"]]["country"] if c != compare][:3]
    label_dots(fig, data, "shared_pct", "gap_pts", names)
    fig.update_xaxes(title_text=f"Shared taste with {home} (%)", gridcolor=GRID, zeroline=False, fixedrange=True)
    fig.update_yaxes(title_text=f"Their {genre} gap (pts)", gridcolor=GRID, zeroline=False, fixedrange=True)
    return style_figure(
        fig, height=460, margin=dict(l=8, r=8, t=34, b=8),
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", title_text=""),
    )


# ---------- Chart 9: grouped bar, the hits two markets share ----------
def make_shared_bars(home_titles, home, compare, genre):
    top = home_titles.sort_values(["weeks", "title"], ascending=[False, True]).head(10)
    theirs = runs.loc[(runs["country"] == compare) & (runs["genre"] == genre), ["type", "title", "weeks"]]
    table = top.rename(columns={"weeks": home}).merge(
        theirs.rename(columns={"weeks": compare}), on=["type", "title"], how="left").fillna({compare: 0})
    repeated = table["title"].duplicated(keep=False)  # a film and a series can share a name
    table["label"] = table["title"].where(~repeated, table["title"] + " (" + table["type"] + ")")
    table["label"] = table["label"].map(lambda t: t if len(t) <= 30 else t[:28] + "…")
    bars = table.melt(id_vars="label", value_vars=[home, compare], var_name="market", value_name="weeks")
    fig = px.bar(
        bars, x="weeks", y="label", color="market", orientation="h", barmode="group",
        color_discrete_map={home: RED, compare: "#D0D0D0"},
        category_orders={"label": list(table["label"])}, **dashboard_style,
    )
    fig.update_traces(hovertemplate="<b>%{y}</b><br>%{fullData.name}: %{x:.0f} weeks<extra></extra>")
    fig.update_xaxes(title_text="Weeks in the Top 10", gridcolor=GRID, zeroline=False, fixedrange=True)
    fig.update_yaxes(title_text="", automargin=True, fixedrange=True)
    return style_figure(
        fig, height=460, bargap=0.28, bargroupgap=0.06, barcornerradius=3, margin=dict(l=8, r=8, t=34, b=8),
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", title_text=""),
    )


# ---------- Greenlight scorecard ----------
def make_scorecard(country, selected_type, genre, markets):
    """Three yes/no checks that add up to a verdict."""
    row = gap[(gap["country"] == country) & (gap["type"] == selected_type) & (gap["genre"] == genre)].iloc[0]
    stay = staying_power(filter_gap(selected_type, "All regions"), selected_type, genre)
    mine = stay[stay["country"] == country]
    weeks = mine["avg_weeks"].iloc[0] if not mine.empty else None
    typical = stay["avg_weeks"].median()
    partners = list(markets[markets["partner"]]["country"].head(3))

    has_gap = row["gap"] > 0
    lasts = weeks is not None and weeks > typical
    travels = len(partners) > 0
    if has_gap and lasts and travels:
        verdict, color = "GREENLIGHT", "#FF3D47"
    elif has_gap:
        verdict, color = "WORTH A LOOK", "#FFD166"
    else:
        verdict, color = "PASS", "#B3B3B3"

    checks = [
        (has_gap, "Demand beats local supply", f"gap of {pts(row['gap'])}"),
        (lasts, "Titles stay longer than typical",
         f"{weeks:.1f} vs. {typical:.1f} weeks" if weeks is not None else "not enough titles"),
        (travels, "Other markets share the taste and the gap", ", ".join(partners) if partners else "none found"),
    ]
    lines = [html.Div(style={"display": "flex", "gap": "10px", "padding": "10px 0",
                             "borderBottom": "1px solid #333"}, children=[
        html.Span("✔" if passed else "✘",
                  style={"color": "#FF3D47" if passed else "#8A8A8A", "fontSize": "20px"}),
        html.Div([html.Div(label, style={"fontWeight": "bold", "fontSize": "14px"}),
                  html.Div(detail, style=small_text)]),
    ]) for passed, label, detail in checks]

    noun = "movie" if best_format(country, selected_type, genre) == "Movie" else "series"
    article = "An" if row["adjective"][0] in "AEIOU" else "A"
    return [
        html.Div(verdict, className="stamp", key=f"score-{country}-{genre}-{selected_type}", style={
            "position": "absolute", "top": "16px", "right": "14px", "border": f"3px solid {color}", "color": color,
            "borderRadius": "8px", "padding": "2px 12px", "fontSize": "25px", "letterSpacing": ".1em",
            "fontFamily": "'Bebas Neue', Impact, sans-serif", "transform": "rotate(9deg)"}),
        html.Div("The verdict", style={**label_style, "marginTop": "48px"}),
        html.H2(f"{article} {row['adjective']} {GENRE_PHRASE[genre]} {noun}",
                style={"fontSize": "34px", "lineHeight": "1", "margin": "6px 0 8px"}),
        html.Div(lines),
        html.Div("Greenlight needs all three checks. Worth a look has a gap but misses another check. "
                 "Pass has no gap.", style={**small_text, "marginTop": "12px"}),
        html.Div("Shared taste shows overlap in what charted, not proof that a new local show will travel.",
                 style={**small_text, "marginTop": "6px"}),
    ]


def travel_content(selected_type, selected_region, genre, country, map_click, scatter_click):
    dff = filter_gap(selected_type, selected_region)
    map_title = f"Who shares the taste for {genre}?"

    def nothing(text):
        return [[ban("—", "nothing to compare")], map_title, text, message_figure(text),
                html.P(text, style={"color": MUTED}), "Best second markets", text, message_figure(text, 460),
                "Shared hits", text, message_figure(text, 460)]

    if dff.empty or country not in set(dff["country"]):
        return nothing("No country selected. Try another type or region.")
    all_markets, home_titles = taste_overlap(country, selected_type, genre)
    if len(home_titles) < MIN_RUNS:
        found = f"{len(home_titles)} {genre} title" + ("" if len(home_titles) == 1 else "s")
        return nothing(f"Only {found} charted in {the(country)}; {MIN_RUNS} are needed. "
                       "Pick another genre or country.")
    markets = all_markets[all_markets["country"].isin(dff["country"])]
    if markets.empty:
        return nothing("No other market in this region to compare. Choose All regions.")

    # Compare with the clicked market, otherwise the closest partner
    partners = markets[markets["partner"]]
    compare = (partners if not partners.empty else markets)["country"].iloc[0]
    if map_click:
        clicked = markets[markets["iso3"] == map_click["points"][0].get("location")]
        if not clicked.empty:
            compare = clicked["country"].iloc[0]
    if scatter_click:
        name = scatter_click["points"][0]["customdata"][0]
        if name in set(markets["country"]):
            compare = name

    closest = markets.iloc[0]
    other = markets[markets["country"] == compare].iloc[0]
    middle = all_markets["shared"].median()
    bans = [
        ban(f"{len(home_titles)}", f"{genre} titles charted in {the(country)}"),
        ban(f"{markets['shared'].median():.0%}", "typical shared taste"),
        ban(f"{closest['shared']:.0%}", f"closest market: {the(closest['country'])}", "#FF3D47"),
        ban(f"{len(partners)}", "partner markets (shared taste and a gap)"),
    ]
    map_note = (f"{closest['shared']:.0%} of the titles that charted in {the(country)} also charted in "
                f"{the(closest['country'])}. Click a market to compare it.")
    if partners.empty:
        scatter_note = "No market here has both a typical share of taste and a gap. Click a dot to compare."
    else:
        names = ", ".join(partners["country"].head(3))
        scatter_note = f"Top right is best: {names}. Click a dot to compare it."
    bar_note = (f"{other['shared_titles']} of {len(home_titles)} titles charted in both. "
                f"Here are the 10 longest runners in {the(country)}.")
    return [bans, map_title, map_note, make_travel_map(markets, country, compare, selected_region),
            make_scorecard(country, selected_type, genre, all_markets[all_markets["country"].isin(dff["country"])]),
            "Best second markets", scatter_note,
            make_partner_scatter(markets, country, compare, genre, middle),
            f"{country} and {compare}: shared hits", bar_note,
            make_shared_bars(home_titles, country, compare, genre)]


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
#map,#travel-map{height:470px !important;}
.swipe-hint{display:none;}
@media (max-width:767px){#map,#travel-map{height:250px !important;} #heatmap{min-width:640px;} .swipe-hint{display:block;}}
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


tab_style = {"backgroundColor": CARD, "color": MUTED, "border": "1px solid #2C2C2C", "padding": "12px",
             "fontSize": "15px"}
tab_selected = {**tab_style, "backgroundColor": "#2A1214", "color": TEXT, "borderTop": f"3px solid {RED}",
                "fontWeight": "bold"}


def dashboard_tab(label, value, question, children):
    """One tab: its own question at the top, then its cards and charts."""
    return dcc.Tab(label=label, value=value, style=tab_style, selected_style=tab_selected, children=[
        html.H2(question, style={"fontSize": "30px", "margin": "16px 0 12px"}),
        *children,
    ])


def side_card(card_id):
    return html.Div(id=card_id, style={
        **card_style, "flex": "1 1 330px", "position": "relative", "overflow": "hidden",
        "border": f"1px solid {RED}", "background": f"linear-gradient(160deg, #2A1214 0%, {CARD} 46%)"})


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

        # -------- Three dashboards ----------
        dcc.Tabs(id="tabs", value="gap", style={"marginBottom": "4px"}, children=[
            dashboard_tab("1 · Find the gap", "gap", "Where is demand outrunning local supply?", [
                html.Div(id="bans", style=row_style),
                html.Div(style=row_style, children=[chart_card("map", "2.6 1 560px"), side_card("pitch")]),
                html.Div(style=row_style, children=[
                    chart_card("heatmap", "1 1 100%", title="The biggest openings, country by genre",
                               hint="Swipe sideways to see every genre →"),
                ]),
                html.Div(style=row_style, children=[chart_card("bars", "1 1 100%", extra=numbers_table)]),
            ]),
            dashboard_tab("2 · Will it last?", "stay", "Do audiences keep watching this genre?", [
                html.Div(id="stay-bans", style=row_style),
                html.Div(style=row_style, children=[chart_card("stay-scatter", "1 1 100%")]),
                html.Div(style=row_style, children=[
                    chart_card("stay-box", "1 1 440px"), chart_card("trend", "1 1 440px"),
                ]),
            ]),
            dashboard_tab("3 · Where else would it play?", "travel",
                          "Which other markets share this country's taste?", [
                html.Div(id="travel-bans", style=row_style),
                html.Div(style=row_style, children=[
                    chart_card("travel-map", "2.6 1 560px"), side_card("scorecard"),
                ]),
                html.Div(style=row_style, children=[
                    chart_card("partner", "1 1 440px"), chart_card("shared", "1 1 440px"),
                ]),
            ]),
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
                html.Div([html.B("Tabs 2 and 3: "), "weeks on chart counts the different weeks a title spent in a "
                          "country's Top 10 in this one-year window, so titles released near its end show fewer. "
                          "Shared taste is the percent of one market's charting titles in a genre that also charted "
                          f"in another. Both need {MIN_RUNS}+ charting titles."]),
                html.Div([html.B("Read with care: "), "Top 10 lists show rank, not total viewers. A gap shows "
                          "where demand outruns local supply, not guaranteed success."]),
                html.Div("Built by Kulsum Chandoo, Riya Jassi, Katie Wong, and Brad Loschiavo · MIS 580C Python "
                         "project · Not affiliated with Netflix."),
            ],
        ),
    ],
)


# =========================
# 4. Callbacks
# =========================
# 4.1 Which country and genre are selected? Filters and chart clicks on tabs 1 and 2 decide.
@app.callback(
    [
        Output("country-filter", "options"),
        Output("country-filter", "value"),
        Output("genre-filter", "value"),
        Output("map", "clickData"),
        Output("heatmap", "clickData"),
        Output("stay-scatter", "clickData"),
        Output("stay-box", "clickData"),
    ],
    [
        Input("type-filter", "value"),
        Input("region-filter", "value"),
        Input("country-filter", "value"),
        Input("genre-filter", "value"),
        Input("map", "clickData"),
        Input("heatmap", "clickData"),
        Input("stay-scatter", "clickData"),
        Input("stay-box", "clickData"),
    ],
)
def update_selection(selected_type, selected_region, country, genre, map_click, heat_click, scatter_click,
                     box_click):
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

    # A click on a staying-power bubble picks the country
    if scatter_click and scatter_click["points"][0]["customdata"][0] in countries:
        country = scatter_click["points"][0]["customdata"][0]

    # A click on the box plot picks the genre
    if box_click and box_click["points"][0]["y"] in GENRES:
        genre = box_click["points"][0]["y"]

    # If the filters removed the selected country, jump to the new biggest gap
    if not countries:
        country = None
    elif country not in countries:
        country, genre = biggest_gap(dff)

    options = [{"label": c, "value": c} for c in countries]
    # Clearing clickData lets the same spot be clicked again
    return options, country, genre, None, None, None, None


filter_inputs = [
    Input("type-filter", "value"),
    Input("region-filter", "value"),
    Input("genre-filter", "value"),
    Input("country-filter", "value"),
    Input("tabs", "value"),
]
# Each tab callback only redraws while its tab is on screen, which keeps the app quick.


# 4.2 Tab 1: Find the gap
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
    ],
    filter_inputs,
)
def update_dashboard(selected_type, selected_region, genre, country, tab):
    if tab != "gap":
        raise PreventUpdate
    overview = overview_content(selected_type, selected_region, genre, country)
    details = country_content(country, genre, selected_type)
    return overview + details


# 4.3 Tab 2: Will it last?
@app.callback(
    [
        Output("stay-bans", "children"),
        Output("stay-scatter-title", "children"),
        Output("stay-scatter-caption", "children"),
        Output("stay-scatter", "figure"),
        Output("stay-box-title", "children"),
        Output("stay-box-caption", "children"),
        Output("stay-box", "figure"),
        Output("trend-title", "children"),
        Output("trend-caption", "children"),
        Output("trend", "figure"),
    ],
    filter_inputs,
)
def update_stay_dashboard(selected_type, selected_region, genre, country, tab):
    if tab != "stay":
        raise PreventUpdate
    return stay_content(selected_type, selected_region, genre, country)


# 4.4 Tab 3: Where else would it play? A click picks the market to compare with.
@app.callback(
    [
        Output("travel-bans", "children"),
        Output("travel-map-title", "children"),
        Output("travel-map-caption", "children"),
        Output("travel-map", "figure"),
        Output("scorecard", "children"),
        Output("partner-title", "children"),
        Output("partner-caption", "children"),
        Output("partner", "figure"),
        Output("shared-title", "children"),
        Output("shared-caption", "children"),
        Output("shared", "figure"),
        Output("travel-map", "clickData"),
        Output("partner", "clickData"),
    ],
    filter_inputs + [Input("travel-map", "clickData"), Input("partner", "clickData")],
)
def update_travel_dashboard(selected_type, selected_region, genre, country, tab, map_click, scatter_click):
    if tab != "travel":
        raise PreventUpdate
    content = travel_content(selected_type, selected_region, genre, country, map_click, scatter_click)
    return content + [None, None]


if __name__ == "__main__":
    app.run(debug=False, port=8050)
