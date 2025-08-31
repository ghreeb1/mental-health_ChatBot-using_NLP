import random
import re
import pickle
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.stem.isri import ISRIStemmer

# --- Application Setup ---
app = Flask(__name__)

# --- Load Model and Necessary Components ---
try:
    # Load the pre-trained model and its associated processing components.
    model = pickle.load(open('models/logistic_model.pkl', 'rb'))
    tfidf_vectorizer = pickle.load(open('models/tfidf_vectorizer.pkl', 'rb'))
    label_encoder = pickle.load(open('models/label_encoder.pkl', 'rb'))

    # Robust solution for potential KeyError: Force column names upon CSV loading.
    # This prevents issues if the CSV file lacks a header row.
    column_names = ['tag', 'pattern_language', 'pattern', 'response_language', 'response']
    df = pd.read_csv(
        'data/mental-health.csv',
        on_bad_lines='skip',  # Ignores problematic lines in the data.
        engine='python',
        header=None,         # Specifies that the CSV has no header.
        names=column_names,  # Assigns our defined column names.
        skiprows=1,          # Skips the first row which might be a header.
        encoding='utf-8-sig' # Ensures compatibility with UTF-8 BOM encoding.
    )
    
    print("✅ CSV loaded successfully with forced column names.")
    print("DataFrame columns are now:", df.columns.tolist())

    # Download NLTK stopwords if not already present.
    nltk.download('stopwords', quiet=True)
    stop_words_en = set(stopwords.words('english'))
    stop_words_ar = set(stopwords.words('arabic'))
    print("✅ English and Arabic stopwords loaded.")

except Exception as e:
    # A critical error during the loading phase will prevent the bot from functioning.
    print(f"❌❌❌ CRITICAL ERROR during loading: {e} ❌❌❌")
    model = None
    df = None
    stop_words_en, stop_words_ar = set(), set()


# --- Text Processing Utilities (Must match the training script) ---
lemmatizer_en = WordNetLemmatizer()
stemmer_ar = ISRIStemmer()

def is_arabic(text):
    """
    Checks if a given text string contains any Arabic characters.
    """
    # This range covers the Arabic Unicode block.
    return any('\u0600' <= char <= '\u06FF' for char in str(text))

def preprocess_text(text):
    """
    Cleans, normalizes, and tokenizes text based on its language (Arabic/English).
    This function mirrors the preprocessing steps used during model training.
    """
    text = str(text)
    # Remove any character that is not a word character, whitespace, or an Arabic letter.
    text = re.sub(r'[^\w\s\u0600-\u06FF]', '', text)
    tokens = text.lower().split()
    
    processed_tokens = []
    for token in tokens:
        # Ensure token is not empty after stripping whitespace.
        if token.strip():
            if is_arabic(token):
                # For Arabic: remove stopwords and apply ISRI stemming.
                if token not in stop_words_ar:
                    processed_tokens.append(stemmer_ar.stem(token))
            else:
                # For English: remove stopwords and apply WordNet lemmatization.
                if token not in stop_words_en:
                    processed_tokens.append(lemmatizer_en.lemmatize(token))
    
    # Return a single string of processed tokens, or an empty string if none remain.
    return ' '.join(processed_tokens) if processed_tokens else ""


# === UPDATED: This function has been completely revised for clarity and robustness ===
def get_bot_response(user_text, confidence_threshold=0.20): # <-- Step 1: Confidence threshold lowered for broader matching.
    """
    Analyzes user text, predicts intent using the trained model,
    and returns a language-appropriate response from the dataset.
    """
    # Gracefully handle cases where the model or data failed to load.
    if not model or df is None:
        return "Sorry, the chatbot is not initialized correctly. Please check server logs."

    # Determine input language and preprocess the text.
    input_lang = 'ar' if is_arabic(user_text) else 'en'
    processed_text = preprocess_text(user_text)

    # If preprocessing results in an empty string, we cannot proceed.
    if not processed_text:
        return "I'm not sure how to respond. Could you please provide more details?"

    # Vectorize the text using the same TF-IDF vectorizer from training.
    vectorized_text = tfidf_vectorizer.transform([processed_text]).toarray()
    
    # Get the prediction probabilities for all classes.
    prediction_probabilities = model.predict_proba(vectorized_text)[0]
    
    max_confidence = np.max(prediction_probabilities)
    predicted_class_index = np.argmax(prediction_probabilities)
    
    # Convert the predicted index back to its original string tag.
    predicted_tag_name = label_encoder.inverse_transform([predicted_class_index])[0]
    
    # === Step 2: Improved diagnostic information for easier debugging ===
    diagnostic_info = (
        f"Input: '{user_text}' -> Lang: '{input_lang}' -> Predicted: '{predicted_tag_name}' "
        f"(Confidence: {max_confidence:.2f} vs Threshold: {confidence_threshold:.2f})"
    )

    possible_responses = []
    # Verify if the model's confidence is above our defined threshold.
    if max_confidence >= confidence_threshold:
        print(f"{diagnostic_info} -> SUCCESS: Confidence is high enough.")
        
        # Primary Strategy: Find responses that match the predicted tag and the user's input language.
        possible_responses = df[
            (df['tag'] == predicted_tag_name) & 
            (df['response_language'] == input_lang)
        ]['response'].tolist()
        
        # Fallback Strategy: If no response is found in the input language,
        # retrieve any available response for that tag, regardless of language.
        if not possible_responses:
            print(f"Info: No response found for tag '{predicted_tag_name}' in lang '{input_lang}'. Falling back.")
            possible_responses = df[df['tag'] == predicted_tag_name]['response'].tolist()
    else:
        # If confidence is too low, log it and prepare a generic response.
        print(f"{diagnostic_info} -> FAILED: Confidence is too low.")

    # Select a random response from the list of candidates.
    if possible_responses:
        return random.choice(possible_responses)
    else:
        # This message is now primarily shown when confidence is too low or a tag has no responses.
        return "I'm not completely sure how to help. Could you try rephrasing your sentence?"


# --- Application Routes ---
@app.route("/")
def home():
    """Serves the main chat interface page."""
    return render_template("index.html")

@app.route("/get")
def get_response():
    """API endpoint to get a bot response for a user's message."""
    user_text = request.args.get('msg')
    bot_response = get_bot_response(user_text)
    return str(bot_response)


# --- Application Entry Point ---
if __name__ == "__main__":
    # Runs the Flask development server.
    # `debug=True` enables auto-reloading and provides detailed error pages.
    app.run(debug=True)