import streamlit as st
import pickle
import re
import nltk

# 1. Load Model & Vectorizer 
@st.cache_resource
def load_model_and_vectorizer():
    with open('logistic_regression_model_tuned.pkl', 'rb') as model_file:
        model = pickle.load(model_file)
    with open('tfidf_vectorizer.pkl', 'rb') as vec_file:
        vectorizer = pickle.load(vec_file)
    return model, vectorizer

model, vectorizer = load_model_and_vectorizer()

# 2. Preprocessing (same as training) 
nltk.download('stopwords')
nltk.download('wordnet')
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

stop = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s{}]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    text = ' '.join([w for w in text.split() if w not in stop])
    text = ' '.join([lemmatizer.lemmatize(w) for w in text.split()])
    return text

# 3. Intent to Sample Response Map 
intent_to_response = {
    "recover_password": "I can help you recover your password. Please check your email for a reset link.",
    "complaint": "I'm sorry for the trouble. Please describe your issue, and I'll escalate it.",
    "check_payment_methods": "You can use credit card, debit card, or PayPal for payments.",
    "delivery_period": "Delivery typically takes 3-5 business days.",
    "review": "Thank you for your interest in reviews. How else may I assist you?",
    "registration_problems": "I can assist with registration issues. What error message are you seeing?",
    "edit_account": "You can edit your account details in the 'Profile' section.",
    "place_order": "To place an order, add items to your cart and proceed to checkout.",
    "contact_human_agent": "Connecting you to a human agent. Please hold on a moment.",
    "contact_customer_service": "Our customer service team is here to assist you.",
    "check_refund_policy": "Our refund policy is available on our website under 'Customer Support.'",
    "change_shipping_address": "You can update your shipping address in your account settings.",
    "get_refund": "To initiate a refund, please share your order number.",
    "payment_issue": "Please specify the payment issue you're facing, and I'll help you resolve it.",
    "create_account": "You can create an account by clicking 'Sign Up' on the website.",
    "change_order": "Specify what changes you'd like to make to your order.",
    "delete_account": "To delete your account, please confirm your email ID and reason.",
    "newsletter_subscription": "You can subscribe or unsubscribe from newsletters in preferences.",
    "set_up_shipping_address": "Go to your account settings to add a new shipping address.",
    "check_cancellation_fee": "I can check if a cancellation fee applies. Please provide the order details.",
    "switch_account": "You can switch accounts from the login page.",
    "track_order": "Please provide your order number to track it.",
    "check_invoice": "Tell me your order number and I'll find your invoice.",
    "track_refund": "You can track your refund status under 'My Orders.'",
    "delivery_options": "We offer several delivery options at checkout.",
    "get_invoice": "I'll fetch your invoice. Can you provide your order number?",
    "cancel_order": "I can help you cancel your order. Please confirm the order number."
}

default_bot_reply = "Thank you for your message. How may I assist you further?"

# 4. Chatbot UI Logic
st.set_page_config(page_title="Chatbot using Python", page_icon="💬")
st.title("Chatbot using Python")
st.markdown("_Your virtual customer support assistant powered by AI and Machine Learning._")
st.markdown("**Type your message below and press Enter or the 'Send' button to chat!**")

# Store chat history in session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# User input form
with st.form(key="user_input_form", clear_on_submit=True):
    user_message = st.text_input("You:", key="input")
    submit = st.form_submit_button("Send")

out_of_scope_reply = "I'm sorry, I didn't quite understand your request. Could you please rephrase or ask something else?"

if submit:
    if user_message.strip() == "":
        st.warning("Please enter a message.")
    else:
        st.session_state.chat_history.append({"role": "user", "content": user_message})

        X_proc = preprocess(user_message)
        X_vec = vectorizer.transform([X_proc])
        pred_intent = model.predict(X_vec)[0]
        proba = model.predict_proba(X_vec).max()

        # Set your confidence threshold
        threshold = 0.7

        if proba < threshold:
            # Out-of-scope detected
            bot_reply = out_of_scope_reply
            intent_display = "Unknown"
        else:
            bot_reply = intent_to_response.get(pred_intent, default_bot_reply)
            intent_display = pred_intent

        st.session_state.chat_history.append({
            "role": "bot",
            "content": f"{bot_reply}\n\n_(Intent recognized: {intent_display} — Confidence: {proba:.2f})_"
        })

# 'Clear Chat' button
if st.button("Clear Chat", help="Reset the conversation and clear all messages"):
    st.session_state.chat_history = []
    st.rerun()  # Immediately refreshes the app to reflect the cleared state

# Displaying chat history 
for chat in st.session_state.chat_history:
    if chat["role"] == "user":
        # User message:
        st.markdown(
            "<div style='background-color:#e0f7fa; color:#212121; "
            "padding:10px 12px; border-radius:12px; margin-bottom:7px; "
            "box-shadow:0px 1px 3px rgba(0,0,0,0.05);"
            "max-width:80%;'>"
            "<b>You:</b> "
            f"{chat['content']}"
            "</div>", 
            unsafe_allow_html=True
        )
    else:
        # Bot reply:
        st.markdown(
            "<div style='background-color:#fff9c4; color:#212121; "
            "padding:10px 12px; border-radius:12px; margin-bottom:11px; "
            "box-shadow:0px 1px 3px rgba(0,0,0,0.05);"
            "max-width:80%;'>"
            "<b>Bot:</b> "
            f"{chat['content']}"
            "</div>", 
            unsafe_allow_html=True
        )

st.markdown("---")
st.info("Powered by Logistic Regression NLP, Streamlit UI, and Python. No user data is stored.")