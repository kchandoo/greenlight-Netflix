"""prep.py - builds the three small CSV files that the dashboard (app.py) reads.

Inputs
    raw/netflix_titles.csv       Kaggle "Netflix Movies and TV Shows" (shivamb): the SUPPLY side
    raw/all-weeks-countries.tsv  Netflix's weekly Top 10 by country: the DEMAND side
    genre_tags.csv               genres for popular Top 10 titles missing from the catalog

Outputs
    catalog_clean.csv            one row per title x production country
    top10_genre_country.csv      one row per Top 10 slot, with genre families attached
    gap_table.csv                one row per country x type x genre

Run:  python prep.py
"""

import re
import unicodedata
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
CATALOG_FILE = RAW / "netflix_titles.csv"
TOP10_FILE = RAW / "all-weeks-countries.tsv"
TOP10_URL = "https://www.netflix.com/tudum/top10/data/all-weeks-countries.tsv"

# The catalog stops at September 2021, so we compare it with one year of Top 10 lists.
WEEK_START, WEEK_END = "2021-07-01", "2022-06-30"
MIN_TITLES = 20  # a country needs this many produced titles before we trust its shares

TYPES = ["Movie", "TV Show"]

GENRE_FAMILIES = {
    "Drama": ["Dramas", "TV Dramas"],
    "Comedy": ["Comedies", "TV Comedies", "Stand-Up Comedy", "Stand-Up Comedy & Talk Shows"],
    "Action & Adventure": ["Action & Adventure", "TV Action & Adventure"],
    "Thriller & Crime": ["Thrillers", "TV Thrillers", "Crime TV Shows", "TV Mysteries"],
    "Horror": ["Horror Movies", "TV Horror"],
    "Romance": ["Romantic Movies", "Romantic TV Shows"],
    "Sci-Fi & Fantasy": ["Sci-Fi & Fantasy", "TV Sci-Fi & Fantasy"],
    "Documentary": ["Documentaries", "Docuseries", "Science & Nature TV"],
    "Reality": ["Reality TV"],
    "Kids & Family": ["Kids' TV", "Children & Family Movies"],
    "Anime": ["Anime Series", "Anime Features"],
}
LABEL_TO_FAMILY = {label: family for family, labels in GENRE_FAMILIES.items() for label in labels}

# Titles that the Kaggle catalog lists under a different name.
ALIASES = {("Money Heist", "TV Show"): "La casa de papel"}

# Old or alternate country names found in the catalog.
COUNTRY_FIXES = {"West Germany": "Germany", "East Germany": "Germany", "Soviet Union": "Russia"}

# country: (ISO-3 code for the map, region, adjective for the pitch card)
# Russia is left out on purpose: Netflix suspended its service there in March 2022.
COUNTRY_INFO = {
    "Argentina": ("ARG", "Americas", "Argentine"),
    "Australia": ("AUS", "Oceania", "Australian"),
    "Belgium": ("BEL", "Europe", "Belgian"),
    "Brazil": ("BRA", "Americas", "Brazilian"),
    "Canada": ("CAN", "Americas", "Canadian"),
    "Chile": ("CHL", "Americas", "Chilean"),
    "Colombia": ("COL", "Americas", "Colombian"),
    "Czech Republic": ("CZE", "Europe", "Czech"),
    "Denmark": ("DNK", "Europe", "Danish"),
    "Egypt": ("EGY", "Africa", "Egyptian"),
    "France": ("FRA", "Europe", "French"),
    "Germany": ("DEU", "Europe", "German"),
    "Hong Kong": ("HKG", "Asia", "Hong Kong"),
    "India": ("IND", "Asia", "Indian"),
    "Indonesia": ("IDN", "Asia", "Indonesian"),
    "Ireland": ("IRL", "Europe", "Irish"),
    "Israel": ("ISR", "Asia", "Israeli"),
    "Italy": ("ITA", "Europe", "Italian"),
    "Japan": ("JPN", "Asia", "Japanese"),
    "Lebanon": ("LBN", "Asia", "Lebanese"),
    "Malaysia": ("MYS", "Asia", "Malaysian"),
    "Mexico": ("MEX", "Americas", "Mexican"),
    "Netherlands": ("NLD", "Europe", "Dutch"),
    "New Zealand": ("NZL", "Oceania", "New Zealand"),
    "Nigeria": ("NGA", "Africa", "Nigerian"),
    "Norway": ("NOR", "Europe", "Norwegian"),
    "Pakistan": ("PAK", "Asia", "Pakistani"),
    "Philippines": ("PHL", "Asia", "Filipino"),
    "Poland": ("POL", "Europe", "Polish"),
    "Singapore": ("SGP", "Asia", "Singaporean"),
    "South Africa": ("ZAF", "Africa", "South African"),
    "South Korea": ("KOR", "Asia", "South Korean"),
    "Spain": ("ESP", "Europe", "Spanish"),
    "Sweden": ("SWE", "Europe", "Swedish"),
    "Taiwan": ("TWN", "Asia", "Taiwanese"),
    "Thailand": ("THA", "Asia", "Thai"),
    "Turkey": ("TUR", "Asia", "Turkish"),
    "United Arab Emirates": ("ARE", "Asia", "Emirati"),
    "United Kingdom": ("GBR", "Europe", "British"),
    "United States": ("USA", "Americas", "American"),
}


def title_key(title):
    """Normalize a title so small spelling differences (accents, punctuation) still match."""
    text = unicodedata.normalize("NFKD", str(title))
    text = "".join(c for c in text if not unicodedata.combining(c)).casefold()
    return re.sub(r"[\W_]+", "", text.replace("&", " and "))


def families(listed_in):
    """Turn Netflix's genre labels into our genre families (a title can be in several)."""
    found = [LABEL_TO_FAMILY[x.strip()] for x in listed_in.split(",") if x.strip() in LABEL_TO_FAMILY]
    return "|".join(dict.fromkeys(found))


# ---------------------------------------------------------------- 1. catalog (supply)
def clean_catalog():
    cat = pd.read_csv(CATALOG_FILE)
    for col in ["type", "title", "country", "date_added", "rating", "duration", "listed_in"]:
        cat[col] = cat[col].str.strip()

    # A few rows have the running time typed into the rating column.
    misplaced = cat["rating"].str.fullmatch(r"\d+ min", na=False)
    cat.loc[misplaced, "duration"] = cat.loc[misplaced, "rating"]
    cat.loc[misplaced, "rating"] = None

    # Same title (ignoring case and punctuation), type, year and country = duplicate.
    cat["key"] = cat["title"].map(title_key)
    before = len(cat)
    cat = cat.drop_duplicates(["key", "type", "release_year", "country"]).copy()
    print(f"Catalog: {before:,} rows, {before - len(cat)} duplicates dropped, "
          f"{misplaced.sum()} ratings fixed")

    cat["date_added"] = pd.to_datetime(cat["date_added"], format="%B %d, %Y", errors="coerce").dt.date
    cat["genres"] = cat["listed_in"].map(families)
    return cat


def explode_countries(cat):
    """One row per title x production country (titles with no country keep one blank row)."""
    out = cat.assign(country=cat["country"].fillna("").str.split(",")).explode("country")
    out["country"] = out["country"].str.strip().replace(COUNTRY_FIXES)
    # drop the empty pieces left by stray commas, but keep titles that have no country at all
    has_name = out.groupby("show_id")["country"].transform(lambda s: (s != "").any())
    out = out[(out["country"] != "") | ~has_name]
    return out.drop_duplicates(["show_id", "country"])


# ---------------------------------------------------------------- 2. Top 10 (demand)
def load_top10():
    if not TOP10_FILE.exists():
        print("Downloading the Top 10 file ...")
        RAW.mkdir(exist_ok=True)
        request = urllib.request.Request(TOP10_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=120) as response:
            TOP10_FILE.write_bytes(response.read())
    top = pd.read_csv(TOP10_FILE, sep="\t")
    top = top[top["week"].between(WEEK_START, WEEK_END)].copy()
    # show_title already excludes the season ("Season 2" lives in season_title).
    top = top.rename(columns={"country_name": "country", "show_title": "title", "weekly_rank": "rank"})
    top["type"] = top["category"].map({"Films": "Movie", "TV": "TV Show"})
    return top[["country", "week", "type", "rank", "title"]]


def attach_genres(top, cat):
    """Match each Top 10 title to the catalog (exact title first), then to our tag file."""
    newest_first = cat.sort_values("release_year", ascending=False)
    exact = newest_first.drop_duplicates(["title", "type"]).set_index(["title", "type"])
    loose = newest_first.drop_duplicates(["key", "type"]).set_index(["key", "type"])

    tags = pd.read_csv(HERE / "genre_tags.csv")
    unknown = set("|".join(tags["genres"]).split("|")) - set(GENRE_FAMILIES)
    assert not unknown, f"genre_tags.csv uses unknown genres: {unknown}"
    tag_lookup = {(title_key(r.title), r.type): r.genres for r in tags.itertuples()}

    rows = []
    for title, kind in top[["title", "type"]].drop_duplicates().itertuples(index=False):
        name = ALIASES.get((title, kind), title)
        hit = None
        if (name, kind) in exact.index:
            hit = exact.loc[(name, kind)]
        elif (title_key(name), kind) in loose.index:
            hit = loose.loc[(title_key(name), kind)]

        genres, rating, source = "", "", ""
        if hit is not None and hit["genres"]:
            genres, source = hit["genres"], "catalog"
            rating = hit["rating"] if pd.notna(hit["rating"]) else ""
        elif (title_key(title), kind) in tag_lookup:
            genres, source = tag_lookup[(title_key(title), kind)], "tagged"
        rows.append((title, kind, genres, rating, source))

    found = pd.DataFrame(rows, columns=["title", "type", "genres", "rating", "source"])
    return top.merge(found, on=["title", "type"], how="left")


def report_match_rate(top):
    month = top["week"].str[:7]
    rates = pd.DataFrame({
        "month": month,
        "type": top["type"],
        "catalog_only": top["source"] == "catalog",
        "with_tags": top["source"] != "",
    })
    print(f"\nTop 10 slots, {WEEK_START} to {WEEK_END}: {len(top):,}")
    print(f"Match rate, catalog only : {rates['catalog_only'].mean():.1%}")
    print(f"Match rate, with tags    : {rates['with_tags'].mean():.1%}")
    print(rates.groupby("type")[["catalog_only", "with_tags"]].mean().round(3).to_string())
    print(rates.groupby("month")[["catalog_only", "with_tags"]].mean().round(3).to_string())


# ---------------------------------------------------------------- 3. gap table
def split_votes(table):
    """One row per title (or Top 10 slot) per genre.

    Each title has ONE vote, split evenly across its genre families, so the shares add to 100%.
    This matters: popular Top 10 titles carry more genre labels than the average local title,
    and counting every label in full would make demand look bigger than it is.
    """
    out = table[table["genres"] != ""].copy()
    out["genre"] = out["genres"].str.split("|")
    out["vote"] = 1 / out["genre"].str.len()
    return out.explode("genre")


def build_gap_table(catalog_rows, top):
    """gap = a genre's share of what a country watches - its share of what the country makes."""
    catalog_rows = catalog_rows[catalog_rows["country"].isin(COUNTRY_INFO)]
    top = top[top["country"].isin(COUNTRY_INFO)]
    made_votes = split_votes(catalog_rows)
    watched_votes = split_votes(top)
    known_slots = top[top["genres"] != ""]
    tables = []

    for view in TYPES + ["Both"]:
        kinds = TYPES if view == "Both" else [view]

        # ---- made: each genre's share of the titles a country produces ----
        made = made_votes[made_votes["type"].isin(kinds)]
        country_titles = made.drop_duplicates(["show_id", "country"]).groupby("country").size()
        supply = made.groupby(["country", "genre"], as_index=False).agg(
            supply_votes=("vote", "sum"), supply_titles=("show_id", "size"))

        # ---- watched: each genre's share of the Top 10, within movies and within TV ----
        watched = watched_votes[watched_votes["type"].isin(kinds)]
        demand = watched.groupby(["country", "type", "genre"], as_index=False).agg(
            votes=("vote", "sum"), demand_entries=("week", "size"))
        per_type = known_slots[known_slots["type"].isin(kinds)].groupby(["country", "type"]).size()
        demand = demand.merge(per_type.reset_index(name="type_slots"), on=["country", "type"])
        demand["share"] = demand["votes"] / demand["type_slots"]
        demand = demand.groupby(["country", "genre"], as_index=False)[["share", "demand_entries"]].sum()
        # "Both" weights movies and series 50/50, matching the Top 10's equal number of slots.
        demand["share"] = demand["share"] / len(kinds)

        # ---- countries with 20+ titles and Top 10 data for every type in this view ----
        types_with_data = per_type.groupby("country").size()
        countries = [c for c in COUNTRY_INFO
                     if country_titles.get(c, 0) >= MIN_TITLES and types_with_data.get(c, 0) == len(kinds)]

        # ---- one row per country x genre ----
        table = pd.MultiIndex.from_product([countries, list(GENRE_FAMILIES)],
                                           names=["country", "genre"]).to_frame(index=False)
        table = table.merge(supply, how="left").merge(demand, how="left").fillna(
            {"supply_votes": 0, "supply_titles": 0, "share": 0, "demand_entries": 0})
        total_slots = top[top["type"].isin(kinds)].groupby("country").size()
        table["type"] = view
        table["country_titles"] = table["country"].map(country_titles)
        table["demand_total"] = table["country"].map(per_type.groupby("country").sum())
        table["coverage"] = (table["demand_total"] / table["country"].map(total_slots)).round(4)
        table["demand_share"] = table["share"].round(5)
        table["supply_share"] = (table["supply_votes"] / table["country_titles"]).round(5)
        table["gap"] = (table["demand_share"] - table["supply_share"]).round(5)
        tables.append(table)

    gap = pd.concat(tables, ignore_index=True)
    for position, column in enumerate(["iso3", "region", "adjective"]):
        gap[column] = gap["country"].map({c: info[position] for c, info in COUNTRY_INFO.items()})
    gap = gap.astype({"demand_entries": int, "supply_titles": int})
    # Keep rows in a steady order: by country (the order above), then type, then genre.
    gap["order"] = gap["country"].map({c: i for i, c in enumerate(COUNTRY_INFO)})
    gap = gap.sort_values("order", kind="stable")
    return gap[["country", "iso3", "region", "adjective", "type", "genre", "demand_share", "supply_share",
                "gap", "demand_entries", "demand_total", "coverage", "supply_titles", "country_titles"]]


def main():
    cat = clean_catalog()
    catalog_rows = explode_countries(cat)
    top = attach_genres(load_top10(), cat)
    report_match_rate(top)
    gap = build_gap_table(catalog_rows, top)

    keep = ["show_id", "type", "title", "country", "date_added", "release_year", "rating",
            "duration", "genres"]
    catalog_rows[keep].to_csv(HERE / "catalog_clean.csv", index=False)
    top_out = top[top["country"].isin(set(gap["country"]))].sort_values(["country", "week", "type", "rank"])
    top_out.to_csv(HERE / "top10_genre_country.csv", index=False)
    gap.to_csv(HERE / "gap_table.csv", index=False)

    # ---- sanity checks
    assert gap[["demand_share", "supply_share"]].stack().between(0, 1).all()
    assert ((gap["demand_share"] - gap["supply_share"] - gap["gap"]).abs() < 1e-4).all()
    assert (gap["country_titles"] >= MIN_TITLES).all()
    totals = gap.groupby(["country", "type"])[["demand_share", "supply_share"]].sum()
    assert ((totals - 1).abs() < 1e-3).all().all(), "each country's genre mix must add to 100%"
    for name in ["catalog_clean.csv", "top10_genre_country.csv", "gap_table.csv"]:
        size = (HERE / name).stat().st_size / 1e6
        assert size < 20, f"{name} is too large for the class limit"
        print(f"wrote {name:26s} {size:5.2f} MB")
    print(f"Countries in gap table: {gap['country'].nunique()}  "
          f"(by type: {gap.groupby('type')['country'].nunique().to_dict()})")
    print("\nBiggest gaps (Movies and TV together)")
    best = gap[gap["type"] == "Both"].nlargest(15, "gap")
    print(best[["country", "genre", "demand_share", "supply_share", "gap", "country_titles"]].to_string(index=False))
    print("All checks passed.")


if __name__ == "__main__":
    main()
