
import streamlit as st
import joblib
import os
from datetime import datetime


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="NewsVerify | Fake News Detection",
    page_icon="🔎",
    layout="wide"
)


# ==========================================
# 2. SESSION STATE INITIALIZATION
# ==========================================

if "result" not in st.session_state:
    st.session_state.result = None

if "history" not in st.session_state:
    st.session_state.history = []

if "news_input" not in st.session_state:
    st.session_state.news_input = ""


# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #182638;
    color: #ffffff;
}

.block-container {
    padding-top: 1.5rem;
    padding-left: 2rem;
    padding-right: 2rem;
    max-width: 1250px;
}

h1 {
    color: #f4f6fb;
    font-size: 35px !important;
    font-weight: 700;
}

h2, h3 {
    color: #f4f6fb !important;
}

p, label {
    color: #d4dce8;
}

.stTextArea textarea {
    background-color: #1b293a !important;
    color: white !important;
    border: 1px solid #34465b !important;
    border-radius: 10px !important;
    min-height: 150px;
}

div.stButton > button {
    background-color: #d94358;
    color: white;
    border: none;
    border-radius: 9px;
    height: 43px;
    font-weight: 600;
    width: 100%;
}

div.stButton > button:hover {
    background-color: #bd354a;
    color: white;
    border: none;
}

.result-card {
    padding: 25px;
    border-radius: 12px;
    margin-top: 20px;
    border: 1px solid;
}

.real-card {
    background-color: #1e403e;
    border-color: #376b5e;
}

.fake-card {
    background-color: #482c35;
    border-color: #85404e;
}

.real-title {
    color: #66d6ad;
    font-size: 23px;
    font-weight: bold;
}

.fake-title {
    color: #ff7888;
    font-size: 23px;
    font-weight: bold;
}

.confidence {
    color: #d2dce5;
    font-size: 15px;
    margin-top: 15px;
}

.probability-title {
    color: #e5eaf2;
    font-size: 19px;
    font-weight: bold;
    margin-top: 25px;
    margin-bottom: 20px;
}

.probability-label {
    color: #d4dce8;
    font-size: 14px;
    margin-top: 18px;
    margin-bottom: 10px;
}

.progress-background {
    background-color: #405469;
    height: 11px;
    border-radius: 10px;
    width: 100%;
    overflow: hidden;
}

.fake-progress {
    background-color: #f06476;
    height: 11px;
    border-radius: 10px;
}

.real-progress {
    background-color: #52c99d;
    height: 11px;
    border-radius: 10px;
}

.result-note {
    color: #aab7c5;
    font-size: 13px;
    margin-top: 18px;
}

.info-card {
    background-color: #1e3044;
    padding: 22px;
    border-radius: 10px;
    border: 1px solid #34465b;
    margin-bottom: 15px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_models():

    model = joblib.load(
        "Models/logistic_regression.pkl"
    )

    vectorizer = joblib.load(
        "Models/tfidf_vectorizer.pkl"
    )

    return model, vectorizer


try:
    model, vectorizer = load_models()
    model_loaded = True

except Exception as e:
    model_loaded = False
    st.error(f"Model loading error: {e}")


# ==========================================
# 5. CLEAR INPUT FUNCTION
# ==========================================

def clear_input():

    st.session_state.news_input = ""
    st.session_state.result = None


# ==========================================
# 6. HEADER
# ==========================================

st.title("NewsVerify")

st.caption("News classification dashboard")

st.markdown("<br>", unsafe_allow_html=True)


# ==========================================
# 7. NAVIGATION
# ==========================================

page = st.radio(
    "Navigation",
    [
        "News Checker",
        "History",
        "About Project",
        "How It Works"
    ],
    horizontal=True,
    label_visibility="collapsed"
)

st.markdown("---")


# ==========================================
# 8. NEWS CHECKER PAGE
# ==========================================

if page == "News Checker":

    st.header("News Checker")

    st.write("Enter news article")

    news = st.text_area(
        "News Article",
        placeholder="Paste your news article here...",
        height=150,
        label_visibility="collapsed",
        key="news_input"
    )

    col1, col2 = st.columns([3, 1])

    with col1:
        check_button = st.button(
            "Check News",
            use_container_width=True
        )

    with col2:
        st.button(
            "Clear",
            use_container_width=True,
            on_click=clear_input
        )


    # ======================================
    # PREDICTION
    # ======================================

    if check_button:

        if not model_loaded:

            st.error("Model could not be loaded.")

        elif not news.strip():

            st.warning(
                "Please enter a news article first."
            )

        else:

            try:

                # TF-IDF transformation

                news_vector = vectorizer.transform(
                    [news]
                )

                # Model prediction

                prediction = model.predict(
                    news_vector
                )[0]

                probabilities = model.predict_proba(
                    news_vector
                )[0]

                # Get probability for each class

                class_probabilities = dict(
                    zip(model.classes_, probabilities)
                )

                # 0 = REAL NEWS
                # 1 = FAKE NEWS

                real_probability = (
                    class_probabilities[0] * 100
                )

                fake_probability = (
                    class_probabilities[1] * 100
                )

                if prediction == 0:

                    prediction_result = "REAL NEWS"
                    confidence = real_probability

                else:

                    prediction_result = "FAKE NEWS"
                    confidence = fake_probability

                # Save result

                st.session_state.result = {

                    "prediction": prediction_result,

                    "confidence": confidence,

                    "news": news,

                    "real_probability": real_probability,

                    "fake_probability": fake_probability

                }

                # Save history

                st.session_state.history.insert(
                    0,
                    {
                        "news": news,
                        "prediction": prediction_result,
                        "confidence": confidence,
                        "time": datetime.now().strftime(
                            "%d-%m-%Y %H:%M"
                        )
                    }
                )

            except Exception as e:

                st.error(f"Prediction error: {e}")


    # ======================================
    # DISPLAY ANALYSIS RESULT
    # ======================================

    if st.session_state.result is not None:

        result = st.session_state.result

        st.markdown(
            "<h2>Analysis Result</h2>",
            unsafe_allow_html=True
        )

        real = result["real_probability"]
        fake = result["fake_probability"]

        # REAL NEWS CARD

        if result["prediction"] == "REAL NEWS":

            result_html = f"""
<div class="result-card real-card">
    <div class="real-title">✓ REAL NEWS</div>
    <div class="confidence">
        Model confidence: {result["confidence"]:.2f}%
    </div>
</div>
"""

        # FAKE NEWS CARD

        else:

            result_html = f"""
<div class="result-card fake-card">
    <div class="fake-title">✕ FAKE NEWS</div>
    <div class="confidence">
        Model confidence: {result["confidence"]:.2f}%
    </div>
</div>
"""

        st.markdown(
            result_html,
            unsafe_allow_html=True
        )

        # ==================================
        # PROBABILITY BREAKDOWN
        # ==================================

        st.markdown(
            '<div class="probability-title">Probability Breakdown</div>',
            unsafe_allow_html=True
        )

        # FAKE PROBABILITY BAR

        st.markdown(
            f"""
<div class="probability-label">
    FAKE — {fake:.2f}%
</div>
<div class="progress-background">
    <div class="fake-progress" style="width:{fake}%;"></div>
</div>
""",
            unsafe_allow_html=True
        )

        # REAL PROBABILITY BAR

        st.markdown(
            f"""
<div class="probability-label">
    REAL — {real:.2f}%
</div>
<div class="progress-background">
    <div class="real-progress" style="width:{real}%;"></div>
</div>
""",
            unsafe_allow_html=True
        )

        st.markdown(
            """
<div class="result-note">
    Prediction is a model estimate.
    Verify important claims with reliable sources.
</div>
""",
            unsafe_allow_html=True
        )


# ==========================================
# 9. HISTORY PAGE
# ==========================================

elif page == "History":

    st.header("Prediction History")

    if st.session_state.history:

        for index, item in enumerate(
            st.session_state.history,
            start=1
        ):

            with st.expander(
                f"{index}. {item['prediction']} | {item['time']}"
            ):

                st.write("News Article:")

                st.write(item["news"])

                st.write(
                    f"Confidence: {item['confidence']:.2f}%"
                )

    else:

        st.info(
            "No prediction history available yet."
        )


# ==========================================
# 10. ABOUT PROJECT PAGE
# ==========================================

elif page == "About Project":

    st.header("About NewsVerify")

    st.markdown("""
<div class="info-card">
    <h3>Fake News Detection System</h3>
    NewsVerify is a Machine Learning based project
    designed to classify news articles as Real News
    or Fake News.

    Users can enter a news article and receive
    a prediction generated by a trained
    Machine Learning model.
</div>
""", unsafe_allow_html=True)

    st.subheader("Project Technologies")

    st.write("""
- Python
- Machine Learning
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- Streamlit
""")

    st.subheader("Model Performance")

    st.success(
        "Logistic Regression Test Accuracy: 97.71%"
    )

    st.caption(
        "Accuracy is based on the held-out test dataset."
    )


# ==========================================
# 11. HOW IT WORKS PAGE
# ==========================================

elif page == "How It Works":

    st.header("How It Works")

    st.markdown("""
<div class="info-card">
    <h3>Step 1: News Input</h3>
    The user enters a news article into the text box.
</div>

<div class="info-card">
    <h3>Step 2: TF-IDF Vectorization</h3>
    The entered news text is converted into numerical
    features using the trained TF-IDF vectorizer.
</div>

<div class="info-card">
    <h3>Step 3: Logistic Regression</h3>
    The trained Logistic Regression model analyzes
    the numerical features and predicts the news category.
</div>

<div class="info-card">
    <h3>Step 4: Prediction Result</h3>
    The system displays the result as REAL NEWS or
    FAKE NEWS along with the model confidence score.
</div>
""", unsafe_allow_html=True)
