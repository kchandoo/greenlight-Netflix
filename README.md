# Greenlight: What should Netflix's next original be?

Three Plotly Dash dashboards (tabs) that answer one question:

1. **Find the gap:** where does a country watch a genre heavily but make little of it?
2. **Will it last?** How many weeks do those titles stay in the Top 10?
3. **Where else would it play?** Which other markets chart the same titles?

MIS 580C Python project by Kulsum Chandoo, Riya Jassi, Katie Wong, and Brad Loschiavo. Not affiliated with Netflix.

The code follows the Plotly and Dash patterns from our class notebooks: pandas `groupby` and `melt`;
`px.choropleth`, `px.bar`, `px.line`, `px.scatter` and `px.box`; a layout of `html.Div` boxes with inline styles; and
`@app.callback` functions that react to `clickData`. The heatmap uses `px.imshow`.

## Run it

```
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:8050. On Render the start command is `gunicorn app:server`.

## Files

| File | What it is |
|---|---|
| `app.py` | The dashboard: data loading, charts, layout and callbacks |
| `prep.py` | Builds the three CSV files from the two raw downloads |
| `genre_tags.csv` | Genres for 209 popular Top 10 titles missing from the catalog (AI-assigned, with a confidence column) |
| `catalog_clean.csv` | One row per title and production country |
| `top10_genre_country.csv` | One row per weekly Top 10 slot, July 2021 to June 2022 |
| `gap_table.csv` | One row per country, type and genre |

## Rebuild the data

1. Put `netflix_titles.csv` from
   [Kaggle](https://www.kaggle.com/datasets/shivamb/netflix-shows) in a folder named `raw`.
2. Run `python prep.py`. It downloads the
   [Netflix Top 10](https://www.netflix.com/tudum/top10) country file into `raw` if it is missing.
   Netflix updates that file weekly; the script keeps only July 2021 to June 2022.

## How the gap is measured

- **Watched:** each genre's share of a country's weekly Top 10 slots.
- **Made:** each genre's share of the Netflix catalog titles produced in that country.
- Each title has **one vote, split evenly across its genres**, so both sides add to 100%.
  (Popular titles carry more genre labels than the average local title. Counting every label in
  full would inflate the watched side.)
- **Gap = watched share minus made share.**
- "Movies + TV" weights movies and series equally on the watched side, as the Top 10 gives them equal slots.
- A country needs at least 20 locally made titles. China has no Netflix Top 10, and Russia is left out
  because Netflix suspended its service there in March 2022.

## Tabs 2 and 3

- **Weeks on chart:** different weeks a title spent in a country's Top 10 during the window (10+ titles needed).
- **Shared taste:** percent of one market's charting titles in a genre that also charted in another market.
- **Verdict:** Greenlight needs a positive gap, above-typical staying power and a partner market with its own gap.
- Titles released near the end of the window show fewer weeks. Shared taste is overlap, not proof of travel.

## Limits

- Top 10 lists show rank, not total viewers.
- The catalog is a snapshot of titles on Netflix added through September 2021, not everything a country makes.
- The catalog alone matches 42% of Top 10 slots (all countries). With the added genre tags it is 81%
  (77% for the 40 countries on the dashboard). Coverage differs by country and is lowest in Japan (56%).
- A gap shows where demand outruns local supply, not guaranteed success.
