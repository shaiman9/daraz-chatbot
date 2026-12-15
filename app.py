"""Daraz phone search and catalog analytics."""
import math
import os
import re
import secrets
from html import escape
from pathlib import Path

import pandas as pd
import spacy
from flask import Flask, render_template, request, session
from rapidfuzz import fuzz, process, utils
from sentence_transformers import SentenceTransformer, util
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


app_instance = Flask(__name__)
# Keep recent intent labels separate for each browser. Discard them on restart.
app_instance.secret_key = secrets.token_bytes(32)
catalog_path = Path(os.environ.get("DARAZ_CATALOG", Path(__file__).resolve().parent / "data" / "phones.csv"))
data_frame_mobile = pd.read_csv(catalog_path, encoding="utf-8")
data_frame_mobile["Price"] = pd.to_numeric(data_frame_mobile["Price"], errors="raise")
data_frame_mobile["Rating"] = pd.to_numeric(data_frame_mobile["Rating"], errors="coerce")
# Count all listings in the dashboard, but avoid repeated offers in chat.
offers = data_frame_mobile.drop_duplicates(subset=["Name", "Brand", "Price"])

try:
    nlp_model = spacy.load("en_core_web_sm")
except OSError as exc:
    raise SystemExit("Install the language model with python -m spacy download en_core_web_sm") from exc

sentence_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
sentiment_analyzer = SentimentIntensityAnalyzer()

# Reference phrases for nearest-example intent classification.
INTENT_CORPUS = {
    "greeting": [
        "hello", "hi", "hey there", "good morning", "good afternoon",
        "howdy", "what's up", "greetings", "yo", "hey bot", "hi there",
        "good day", "sup", "hiya"
    ],
    "goodbye": [
        "bye", "goodbye", "see you later", "take care", "exit",
        "quit", "farewell", "see ya", "good night", "I'm leaving",
        "talk later", "until next time", "cya"
    ],
    "how_are_you": [
        "how are you", "how are you doing", "how is it going",
        "you okay", "how do you feel", "are you fine",
        "what is your status", "how are things", "you good"
    ],
    "what_do_you_do": [
        "what can you do", "what is your purpose", "help me",
        "how can you help me", "what are your features",
        "tell me about yourself", "what are you", "your capabilities",
        "what do you offer", "show me what you can do"
    ],
    "price_query": [
        "phones under 30000", "mobiles below 25000", "budget phones under 20000",
        "cheap phones", "affordable mobiles", "phones above 50000",
        "expensive phones", "price between 20000 and 40000",
        "show me phones in my budget", "low price mobiles",
        "phones costing less than 30000", "phones cheaper than 25k",
        "premium phones above 60000", "mid range phones"
    ],
    "rating_query": [
        "highly rated phones", "top rated mobiles", "best rated phones",
        "phones with 4 star rating", "phones rated above 4",
        "show phones with good reviews", "well reviewed phones",
        "phones with high ratings", "phones above 3 star",
        "good rating phones", "phones with excellent reviews",
        "low rated phones", "phones below 3 stars"
    ],
    "brand_query": [
        "show samsung phones", "samsung mobiles", "xiaomi phones",
        "vivo mobiles", "realme phones", "oppo mobiles", "infinix phones",
        "show me all brands", "list honor phones", "tecno mobiles",
        "redmi phones", "sparx mobiles", "itel phones"
    ],
    "best_query": [
        "best phones", "top phones", "recommend me a phone",
        "best mobile by rating", "highest rated mobile",
        "what is the best phone", "top 5 phones",
        "most recommended mobile", "which phone should I buy",
        "suggest me a good phone"
    ],
    "spec_query": [
        "phones with 64mp camera", "8gb ram phone", "128gb storage mobile",
        "quad camera phone", "phones with large memory",
        "high camera phones", "phones with best specs",
        "phones with 6gb ram", "48mp camera mobile",
        "phone with good storage", "256gb phone",
        "phone with lots of ram", "big camera megapixel phone"
    ]
}

# Encode reference phrases once and reuse them for every query.
INTENT_EMBEDDINGS = {
    intent: sentence_model.encode(examples, convert_to_tensor=True)
    for intent, examples in INTENT_CORPUS.items()
}
ALL_BRANDS = data_frame_mobile["Brand"].dropna().unique().tolist()


def detect_brand(query):
    """Match words rather than fragments such as 'it' in 'itel'."""
    for word in re.findall(r"[a-zA-Z]+", query):
        match = process.extractOne(word, ALL_BRANDS, processor=utils.default_process,
                                   scorer=fuzz.ratio, score_cutoff=82)
        if match:
            return match[0]
    return None


def classify_intent(query, threshold=0.30):
    """
    Classify user intent using semantic cosine similarity.
    Returns (intent, brand_name_or_None, confidence_score)
    """
    query_embedding = sentence_model.encode(query, convert_to_tensor=True)

    best_intent = "unknown"
    best_score = 0.0

    for intent, embeddings in INTENT_EMBEDDINGS.items():
        # Max cosine similarity across all examples for this intent
        scores = util.cos_sim(query_embedding, embeddings)[0]
        max_score = float(scores.max())
        if max_score > best_score:
            best_score = max_score
            best_intent = intent

    brand = detect_brand(query)
    if brand:
        return "brand_query", brand, best_score
    return best_intent if best_score >= threshold else "unknown", None, best_score


def analyze_sentiment(query):
    """Analyze emotional tone of user message."""
    scores = sentiment_analyzer.polarity_scores(query)
    compound = scores['compound']
    if compound <= -0.5:
        return "very_negative"
    elif compound <= -0.05:
        return "negative"
    elif compound >= 0.5:
        return "very_positive"
    elif compound >= 0.05:
        return "positive"
    return "neutral"


def sentiment_prefix(sentiment):
    return {
        "very_negative": "I'm sorry you're frustrated! Let me help right away. ",
        "negative": "I understand — let me sort this out for you. ",
        "very_positive": "Love the enthusiasm! 🎉 ",
        "positive": "Great! ",
        "neutral": ""
    }.get(sentiment, "")


def extract_entities(query):
    """Read explicit amounts, ratings and specs, with spaCy for other quantities."""
    doc = nlp_model(query)
    entities = {"numbers": [], "prices": [], "orgs": []}
    for ent in doc.ents:
        if ent.label_ == "ORG":
            entities["orgs"].append(ent.text)
        elif ent.label_ in ("CARDINAL", "QUANTITY", "MONEY"):
            try:
                amount = float(ent.text.replace(",", "").strip("$ "))
            except ValueError:
                continue
            key = "prices" if ent.label_ == "MONEY" else "numbers"
            entities[key].append(amount)

    # Numbers next to units like 64MP or 8GB are often absent from NER.
    amounts = [
        float(value.replace(",", "")) * (1000 if suffix else 1)
        for value, suffix in re.findall(r"(?<![\w.])(\d+(?:,\d{3})*(?:\.\d+)?)([kK]?)", query)
    ]
    amounts = [amount for amount in amounts if math.isfinite(amount)]
    if amounts:
        entities["numbers"] = amounts
    return entities


MAX_CONTEXT = 5


def update_context(intent):
    session["intents"] = (session.get("intents", []) + [intent])[-MAX_CONTEXT:]


def get_last_intent():
    previous = session.get("intents", [])
    return previous[-1] if previous else None


def display_result(result, label="Results"):
    if result.empty:
        return (
            '<div class="no-result">'
            '😔 No phones found matching your criteria.<br>'
            'Try adjusting your filters!'
            '</div>'
        )
    cols = [c for c in ['Name', 'Brand', 'Price', 'Rating', 'Specifications']
            if c in result.columns]
    total = len(result)
    result = result[cols].head(15)

    headers = "".join(f"<th>{c}</th>" for c in cols)

    def cell(column, value):
        if pd.isna(value):
            return "—"
        if column == "Price":
            return f"Rs. {value:,.0f}"
        return escape(str(value))

    rows = ""
    for _, row in result.iterrows():
        rows += "<tr>" + "".join(f"<td>{cell(c, row[c])}</td>" for c in cols) + "</tr>"

    count = f"showing {len(result)} of {total}" if total > len(result) else str(total)
    return (
        f'<div class="result-label">📊 {escape(label)} &mdash; {count} result(s)</div>'
        f'<div class="table-wrapper">'
        f'<table><thead><tr>{headers}</tr></thead><tbody>{rows}</tbody></table>'
        f'</div>'
    )


# ─── Intent Handlers ──────────────────────────────────────────────────────────


def greet_user(sentiment):
    p = sentiment_prefix(sentiment)
    return (
        f"{p}Hello! I'm the <strong>Daraz Chatbot</strong> 🤖, your AI-powered Mobile Assistant.<br>"
        "Ask me about <b>prices</b>, <b>brands</b>, <b>ratings</b>, or <b>specs</b>!"
    )


def bid_farewell():
    return "Goodbye! 👋 Have a wonderful day! Come back anytime to find your perfect phone. 😊"


def inquire_wellbeing():
    return (
        "I'm doing great, thanks for asking! 🤖✨<br>"
        "I'm powered by <b>MiniLM sentence embeddings</b>, <b>Sentiment AI</b>, and <b>NLP</b> — "
        "ready to search the saved Daraz catalog!"
    )


def explain_purpose():
    brands = escape(", ".join(ALL_BRANDS))
    return (
        "I'm the <strong>Daraz Chatbot</strong> — your AI Mobile Assistant! 🛒<br><br>"
        "Here's what I can do:<br>"
        "• 💰 Find phones by <b>price range</b> (e.g., <i>'phones under 30000'</i>)<br>"
        "• ⭐ Filter by <b>ratings</b> (e.g., <i>'phones above 4 stars'</i>)<br>"
        f"• 📱 Browse by <b>brand</b>: {brands}<br>"
        "• 📷 Filter by <b>specs</b> (camera MP, RAM GB, storage)<br>"
        "• 🏆 Find the <b>best phones</b> (e.g., <i>'recommend me a phone'</i>)"
    )


def query_price(query, data_frame, entities):
    numbers = entities["numbers"] or entities["prices"]
    q = query.lower()
    try:
        prices_series = data_frame["Price"]

        if any(w in q for w in ['under', 'below', 'less', 'cheaper', 'budget']):
            t = numbers[0] if numbers else 30000
            result = data_frame[prices_series < t]
            label = f"Phones under Rs. {t:,.0f}"
        elif any(w in q for w in ['over', 'above', 'more', 'expensive', 'premium']):
            t = numbers[0] if numbers else 50000
            result = data_frame[prices_series > t]
            label = f"Phones above Rs. {t:,.0f}"
        elif 'between' in q and len(numbers) >= 2:
            result = data_frame[prices_series.between(numbers[0], numbers[1])]
            label = f"Phones Rs. {numbers[0]:,.0f} – Rs. {numbers[1]:,.0f}"
        else:
            t = numbers[0] if numbers else 30000
            result = data_frame[prices_series < t]
            label = f"Phones under Rs. {t:,.0f}"

        return display_result(result, label)
    except (KeyError, ValueError, TypeError):
        return "Couldn't parse the price. Try: <i>'phones under 30000'</i> or <i>'between 20000 and 50000'</i>."


def query_ratings(query, data_frame, entities):
    numbers = entities["numbers"]
    q = query.lower()
    try:
        ratings = data_frame["Rating"]
        if any(w in q for w in ['above', 'over', 'more', 'greater', 'high', 'best']):
            t = numbers[0] if numbers else 4.0
            result = data_frame[ratings > t]
            label = f"Phones rated above {t} ⭐"
        elif any(w in q for w in ['below', 'under', 'less', 'low']):
            t = numbers[0] if numbers else 3.0
            result = data_frame[ratings < t]
            label = f"Phones rated below {t} ⭐"
        elif 'between' in q and len(numbers) >= 2:
            result = data_frame[ratings.between(numbers[0], numbers[1])]
            label = f"Phones rated {numbers[0]}–{numbers[1]} ⭐"
        else:
            t = numbers[0] if numbers else 4.0
            result = data_frame[ratings >= t]
            label = f"Phones rated {t}+ ⭐"
        return display_result(result, label)
    except (KeyError, ValueError, TypeError):
        return "Couldn't parse the rating. Try: <i>'phones above 4 star rating'</i>."


def query_brand(brand_name, data_frame):
    result = data_frame[data_frame['Brand'].str.lower() == brand_name.lower()]
    return display_result(result, f"{brand_name} Phones 📱")


def query_best(data_frame):
    result = data_frame.dropna(subset=["Rating"]).nlargest(5, "Rating")
    return display_result(result, "Top 5 Phones by Rating 🏆")


def query_specifications(query, data_frame, entities):
    numbers = entities["numbers"]
    q = query.lower()
    result = data_frame.copy()
    filters = []
    text = result["Name"].fillna("") + " " + result["Specifications"].fillna("")
    for unit, hint, pattern, label in (
        ("mp", "camera", r"mp\b", "MP Camera"),
        ("gb", "ram", r"gb\s*ram\b", "GB RAM"),
        ("gb", "storage", r"gb(?!\s*ram)\b", "GB Storage"),
    ):
        if hint not in q and not (unit == "mp" and "mp" in q):
            continue
        match = re.search(r"(\d+)\s*" + unit + r"\s*" + hint + r"\b", q)
        if not match:
            match = re.search(r"(\d+)\s*" + unit + r"\b", q)
        if not numbers and not match:
            continue
        value = int(match[1]) if match else int(numbers[0])
        mask = text.str.contains(r"(?<!\d)" + str(value) + r"\s*" + pattern, case=False, na=False)
        result = result.loc[mask.loc[result.index]]
        filters.append(f"{value}{label}")
    if 'quad' in q:
        result = result[result['Specifications'].str.contains('Quad', case=False, na=False)]
        filters.append("Quad Camera")

    label = ("Phones with " + " + ".join(filters)) if filters else "Filtered Phones"
    return display_result(result, label)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN RESPONSE ORCHESTRATOR
# Combines all 5 AI techniques to produce a response.
# ══════════════════════════════════════════════════════════════════════════════
def get_response(query):
    # ① Sentiment Analysis → adapt tone
    sentiment = analyze_sentiment(query)
    pfx = sentiment_prefix(sentiment)

    # ② spaCy NER → extract structured entities
    entities = extract_entities(query)

    # ③ Context Memory → check if this is a follow-up
    last_intent = get_last_intent()

    # ④ Semantic Intent Classification (Sentence Transformers)
    intent, brand_name, _ = classify_intent(query)

    # ⑤ Handle follow-up questions using context
    if intent == "unknown" and last_intent in ("price_query", "rating_query", "spec_query"):
        intent = last_intent   # continue same context

    # Route to handler
    if intent == "greeting":
        response = greet_user(sentiment)
    elif intent == "goodbye":
        response = bid_farewell()
    elif intent == "how_are_you":
        response = inquire_wellbeing()
    elif intent == "what_do_you_do":
        response = explain_purpose()
    elif intent == "price_query":
        response = pfx + query_price(query, offers, entities)
    elif intent == "rating_query":
        response = pfx + query_ratings(query, offers, entities)
    elif intent == "brand_query" and brand_name:
        response = pfx + query_brand(brand_name, offers)
    elif intent == "best_query":
        response = pfx + query_best(offers)
    elif intent == "spec_query":
        response = pfx + query_specifications(query, offers, entities)
    elif intent == "brand_query":
        response = "Available brands include " + escape(", ".join(ALL_BRANDS)) + "."
    else:
        response = (
            "I didn't catch that. Try <i>phones under 30000</i>, "
            "<i>Samsung phones</i>, or <i>best phones</i>."
        )
    update_context(intent)
    return response


# ─── Flask Routes ──────────────────────────────────────────────────────────────
@app_instance.route('/')
def home():
    return render_template('dash.html')


@app_instance.route('/dashboard')
def dashboard():
    # 1. Brand counts
    brand_counts = data_frame_mobile['Brand'].value_counts()
    brand_labels = brand_counts.index.tolist()
    brand_data = brand_counts.values.tolist()

    # 2. Avg Price by Brand
    avg_price_by_brand = data_frame_mobile.groupby('Brand')['Price'].mean().round(0).sort_values(ascending=False)
    price_labels = avg_price_by_brand.index.tolist()
    price_data = avg_price_by_brand.values.tolist()

    # 3. Rating Distribution
    df_ratings = data_frame_mobile.dropna(subset=["Rating"])
    bins = [0, 2.99, 3.99, 4.99, 5.0]
    labels = ['< 3 Stars', '3 - 3.9 Stars', '4 - 4.9 Stars', '5 Stars']
    rating_counts = pd.cut(df_ratings['Rating'], bins=bins, labels=labels, include_lowest=True).value_counts()
    rating_counts = rating_counts.reindex(labels)
    rating_labels = rating_counts.index.tolist()
    rating_data = rating_counts.values.tolist()

    # 4. Scatter Plot Data (Price vs Rating)
    scatter_data = []
    for _, row in df_ratings.iterrows():
        price = int(row['Price'])
        rating = row['Rating']
        if price > 0 and rating > 0:
            scatter_data.append({'x': price, 'y': rating, 'brand': row['Brand'], 'name': row['Name']})

    dashboard_data = {
        'brand_labels': brand_labels,
        'brand_data': brand_data,
        'price_labels': price_labels,
        'price_data': price_data,
        'rating_labels': rating_labels,
        'rating_data': rating_data,
        'scatter_data': scatter_data
    }

    return render_template('dashboard.html', dashboard_data=dashboard_data)


@app_instance.route('/chatbot', methods=['POST'])
def chatbot():
    user_input = request.form.get('user_input', '').strip()
    if not user_input:
        return "Please enter a message.", 400
    if len(user_input) > 500:
        return "Please use at most 500 characters.", 400
    return get_response(user_input)


if __name__ == '__main__':
    app_instance.run(host="127.0.0.1", port=5000)
