
# Chatbot using Python 🤖

A production-ready, intent-aware customer support chatbot built and deployed in Python with classic NLP and machine learning techniques. The chatbot detects user intent from natural language input and responds with relevant, friendly support replies in real-time, all via a modern Streamlit web interface.

---

## 🚀 Features

- **Intent recognition:** 27 real-world customer support intents, trained on the Bitext open dataset  
- **Accuracy:** 99.2% on test data, robust even for rare intents (e.g., _"cancel order"_, _"get invoice"_)  
- **Clean, interactive UI:** Streamlit app with chat-style interface, alternating user/bot bubbles  
- **Preprocessing pipeline:** Lowercasing, regex cleanup, stopword removal, lemmatization  
- **Out-of-scope handling:** Returns a polite fallback message for unintelligible or off-topic queries (adjustable confidence threshold)  
- **Session state:** Maintains chat history per user, includes _Clear Chat_ functionality  
- **Easy deployment:** No cloud or server backend — just Python, Streamlit, and your trained model files  

---

## 🛠️ Setup & Requirements

- Python 3.8 or higher  
- Packages:
  ```bash
  streamlit scikit-learn nltk
  ```

### 🔧 Installation

```bash
pip install streamlit scikit-learn nltk
```

### 📚 Download NLTK Data

The app will download required NLTK stopwords and WordNet lemmatizer data on first run:
```python
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
```

### 📁 Model Files

Place the following files in your project directory:
- `logistic_regression_model_tuned.pkl` (trained model)  
- `tfidf_vectorizer.pkl` (fitted vectorizer)  

---

## 🏃‍♂️ Getting Started

To run the chatbot locally:

```bash
streamlit run app.py
```

Then visit the displayed local URL in your browser to use the chatbot.

---

## 📊 Model & Data Details

- **Dataset:** Bitext customer support dataset (18,588 samples)  
- **Intents:** 27 distinct support actions  
- **Feature extraction:** TF-IDF with unigrams and bigrams, 5,000 features, `min_df=2`  
- **Classifier:** Logistic Regression (`liblinear`, `C=100`, `l2`)  
  - Best F1 selected via `GridSearchCV`  
- **Performance:**
  - Accuracy: **99.2%**
  - Macro F1-score: **0.991**
  - Handles even rare/uncommon support queries robustly

---

## 💡 App Highlights

- Chat interface mimics real conversations (user + bot bubbles)  
- Polite fallback for out-of-scope/off-topic messages (`confidence threshold = 0.7`)  
- On-demand **Clear Chat** button for a fresh start  
- No user data is logged, stored, or transmitted  

---

## 🔍 Testing

- Manual testing covered all major, edge, and out-of-scope cases (see [`/manual_testing_template.csv`](manual_testing_results.csv)).  
- Chatbot is robust to gibberish, blank input, and ambiguous queries.  

---

## 📈 Improvements & Roadmap

- Expand intent coverage or retrain with additional datasets for broader skills  
- Integrate with knowledge bases or databases for dynamic FAQ  
- Support for generative answers on fallback or as an enhancement  
- Multi-turn dialogue, user profiles, or escalation workflows  

---

## 📝 Credits

- [Bitext dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) 
- [scikit-learn](https://scikit-learn.org/)  
- [NLTK](https://www.nltk.org/)  
- [Streamlit](https://streamlit.io/)  

---

## 👤 Author

**Daron John**  
