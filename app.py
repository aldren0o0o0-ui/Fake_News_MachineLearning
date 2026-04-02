from flask import Flask, request, jsonify, render_template
import pickle
import urllib.parse
from googlesearch import search
from flask_caching import Cache

config = {
    "DEBUG": True,
    "CACHE_TYPE": "SimpleCache", 
    "CACHE_DEFAULT_TIMEOUT": 3600 
}

app = Flask(__name__)
app.config.from_mapping(config)
cache = Cache(app)

# Load Model & Vectorizer
model = pickle.load(open('model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

@cache.memoize(timeout=3600)
def get_google_data(text, is_fake):
    print(f"DEBUG: Actually hitting Google for: {text[:20]}...") 
    prefix = "fact check:" if is_fake else "official news:"
    query = f"{prefix} {text[:80]}"
    
    try:
        # Use a slightly longer sleep to avoid bot detection during demo
        results = search(query, num_results=1, advanced=True, sleep_interval=5) 
        for res in results:
            return {
                "title": res.title,
                "url": res.url,
                "snippet": res.description if res.description else "No description available."
            }
    except Exception as e:
        print(f"Search Error: {e}")
    
    # Corrected Fallback URL with /search?q=
    encoded_query = urllib.parse.quote(query)
    return {
        "title": "Search Google Manually",
        "url": f"https://www.google.com/search?q={encoded_query}", 
        "snippet": "Automatic retrieval failed (Rate Limited). Please click to verify manually."
    }

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    user_input = data.get('news_text', '').strip()

    if not user_input:
        return jsonify({"error": "No text provided"}), 400

    word_count = len(user_input.split())
    
    if word_count < 10:
        verification = get_google_data(user_input, is_fake=False)
        return jsonify({
            "status": "Short Text Detected",
            "explanation": "This text is too short for a stylistic analysis. Searching for facts...",
            "verification": verification,
            "is_short": True
        })

    transformed = vectorizer.transform([user_input])
    prediction = model.predict(transformed)[0]
    confidence_score = model.decision_function(transformed)[0]
    
    is_unsure = abs(confidence_score) < 0.2 
    is_fake = (prediction == 'FAKE')

    verification = get_google_data(user_input, is_fake)

    if is_unsure:
        explanation = "The AI is uncertain about this style, but here is what the internet says."
    else:
        explanation = "Sensationalist patterns detected." if is_fake else "Matches credible reporting styles."

    return jsonify({
        "status": "Fake" if is_fake else "Real",
        "explanation": explanation,
        "verification": verification,
        "is_short": False,
        "confidence": round(float(confidence_score), 2)
    })

if __name__ == '__main__':
    app.run(debug=True)