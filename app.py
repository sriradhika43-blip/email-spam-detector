import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# ---------------------------
# Load + Train Model Function
# ---------------------------
@st.cache_data
def load_model():
    # Dataset
    url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
    data = pd.read_csv(url, sep="\t", header=None, names=['label', 'message'])
    
    # Convert ham/spam → 0/1
    data['label'] = data['label'].map({'ham': 0, 'spam': 1})

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        data['message'], data['label'], test_size=0.2, random_state=42
    )

    # TF-IDF Vectorizer
    vectorizer = TfidfVectorizer(stop_words='english')
    X_train_vec = vectorizer.fit_transform(X_train)

    # Naive Bayes Model
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    return model, vectorizer

model, vectorizer = load_model()

# ---------------------------
# Streamlit Web App UI
# ---------------------------
st.title("📧 Email Spam Detector")
st.write("This app uses Machine Learning to classify messages as **Spam** or **Not Spam**.")

user_input = st.text_area("Enter your message below:", height=150)

if st.button("Check Spam"):
    if user_input.strip() == "":
        st.warning("⚠ Please type a message first.")
    else:
        # Vectorize user input
        msg_vec = vectorizer.transform([user_input])
        prediction = model.predict(msg_vec)[0]

        # Show result
        if prediction == 1:
            st.error("🚫 This message is **SPAM**")
        else:
            st.success("✔ This message is **NOT SPAM**")

st.write("---")
st.caption("Built with Streamlit + Machine Learning")
