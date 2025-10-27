import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB


texts = ["Win a free iPhone", "Hello, how are you?", "You won cash prize", "Meeting at 3 PM"]
labels = [1, 0, 1, 0]  

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)
model = MultinomialNB()
model.fit(X, labels)


st.title("📩 Spam Message Detector")

user_input = st.text_area("Enter a message:")

if st.button("Check"):
    X_test = vectorizer.transform([user_input])
    prediction = model.predict(X_test)[0]
    if prediction == 1:
        st.error("🚫 This message is SPAM!")
    else:
        st.success("✅ This message is NOT SPAM.")
