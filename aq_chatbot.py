import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- FIX: DOWNLOAD NECESSARY NLP DATA ---
nltk.download('punkt')
nltk.download('punkt_tab')  # Required for newer NLTK versions
nltk.download('stopwords')

def preprocess_text(text):
    """Cleans text: lowercase, removes punctuation and stop words."""
    stop_words = set(stopwords.words('english'))
    # Convert to string to handle any NaN values
    tokens = word_tokenize(str(text).lower())
    cleaned = [w for w in tokens if w.isalnum() and w not in stop_words]
    return " ".join(cleaned)

# --- LOAD DATASET ---
# names: Assigns headers since your CSV starts directly with data
# skipinitialspace: Fixes the 'ParserError' caused by spaces after commas
try:
    df = pd.read_csv('faq_data.csv', names=['Question', 'Answer'], skipinitialspace=True)
    print("FAQ Database loaded successfully!")
except Exception as e:
    print(f"Error loading CSV: {e}")
    exit()

# Preprocess the questions for better matching
df['processed_question'] = df['Question'].apply(preprocess_text)

# --- VECTORIZATION ---
vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(df['processed_question'])

def get_response(user_query):
    processed_query = preprocess_text(user_query)
    if not processed_query:
        return "Please ask a question about the internship."

    # Transform user query into the same vector space
    query_vec = vectorizer.transform([processed_query])
    
    # Calculate similarity
    similarities = cosine_similarity(query_vec, question_vectors)
    best_match_idx = similarities.argmax()
    
    # Return answer
    return df['Answer'].iloc[best_match_idx]

# --- CHAT LOOP ---
print("\n--- CodeAlpha FAQ Chatbot Initialized ---")
print("Type 'exit' to stop.")

while True:
    user_input = input("You: ")
    if user_input.lower() in ['exit', 'quit', 'bye']:
        break
    
    response = get_response(user_input)
    print(f"Chatbot: {response}\n")
    