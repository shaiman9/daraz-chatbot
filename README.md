# Daraz Chatbot

Type **“Phones under 30000”** to compare prices, ratings and specifications in a chat window. I used Selenium to collect phone listings from Daraz Pakistan, then built a Flask app that uses MiniLM to interpret questions and pandas to filter the catalog.

[Web scraping notebook](notebooks/daraz_web_scraping.ipynb) · [Run locally](#run-locally) · [Analytics dashboard](#analytics-dashboard) · [Phone catalog](data/phones.csv)

![Daraz Chatbot showing the six suggested questions and the message input](docs/chatbot.png)

## From web scraping to recommendations

1. **Collect listings.** The [Selenium notebook](notebooks/daraz_web_scraping.ipynb) searches for mobiles, opens product cards and collects titles, brands, prices, star ratings and specifications. It also records delivery and seller information separately during an optional collection run.
2. **Interpret the question.** The [chatbot](app.py) uses the `all-MiniLM-L6-v2` Sentence Transformer to compare the question with examples from nine intent categories using cosine similarity. RapidFuzz handles misspelled brands. spaCy and number patterns extract amounts and units, and VADER adjusts the greeting or response tone.
3. **Find matching offers.** The app filters a saved catalog. It collapses repeated title, brand and price combinations, displays up to 15 offers, and ranks the “Best phones” results by star rating. Each browser keeps its last five intent labels for short follow-ups.

| Try asking | What the demo returns |
| --- | --- |
| `Phones under 30000` | 19 matching offers in the snapshot, with the first 15 shown |
| `Samsng phones` | 7 Samsung offers despite the typo |
| `64MP camera phones` | 8 offers that mention 64 MP in the title or specifications |
| `Phones above 4 stars` | Listings with a recorded rating greater than 4 |
| `Best phones` | The five highest-rated offers |

Search works best with one filter at a time. A recognized brand takes priority. The chat uses the saved prices and ratings, so results can differ from the current marketplace.

## Run locally

Tested with Python 3.12. The bundled data lets you start the app without running Selenium or setting up MySQL.

```bash
git clone https://github.com/shaiman9/daraz-chatbot.git
cd daraz-chatbot
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS and Linux. Then run the following commands.

```bash
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python app.py
```

Open [the chatbot](http://127.0.0.1:5000/) or [the dashboard](http://127.0.0.1:5000/dashboard). The first launch downloads MiniLM unless it is already cached. The templates load Google Fonts, and the dashboard loads Chart.js from a CDN.

Run the [integration tests](tests/test_app.py) with `python -m unittest discover -s tests -v` after the models are installed.

## Analytics dashboard

The dashboard shows listing counts and average prices by brand, the distribution of star ratings, and the relationship between price and rating. Hover over a point to see its brand, price and rating.

![Four charts showing phone counts, average prices in Pakistani rupees, star ratings, and price versus rating](docs/dashboard.png)

The [December 2023 snapshot](data/phones.csv) contains **100 listings across 11 brand labels** and **62 distinct offers** after grouping by title, brand and price. The dashboard includes every listing in brand counts and average prices. One listing lacks a rating, leaving 99 points for the rating analysis.

Prices are in Pakistani rupees. `SampledReviews` counts the saved review snippets when the original field could be read as a list. A blank means the count is unknown. Reviewer names and review text are excluded. Search uses product fields and star ratings.

## Explore the web scraper

Install the [optional dependencies](requirements-scraping.txt) in the same environment and open the notebook.

```bash
python -m pip install -r requirements-scraping.txt
python -m jupyterlab notebooks/daraz_web_scraping.ipynb
```

The default run explores the bundled CSV. The live scraper requires Chrome and permission to collect the data. Its selectors reflect the original site layout and may need updating. Start with a single card on one page when testing them.

- Set `RUN_SCRAPER` in the notebook to collect a fresh catalog in `outputs/phones.csv` and seller metrics in `outputs/seller_metrics.csv`. Set the `DARAZ_CATALOG` environment variable to the new catalog path before starting Flask to use it.
- The optional MySQL cell reads connection settings from the environment and inserts records into a new `daraz_phones` table. It runs only when `EXPORT_MYSQL` is enabled.

This is an independent student project. It has no affiliation with Daraz.
