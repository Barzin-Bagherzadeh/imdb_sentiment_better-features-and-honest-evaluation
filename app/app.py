
from pathlib import Path
import re
import string

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# Page Configuration

st.set_page_config(
    page_title="IMDB Sentiment Analysis",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 IMDB Movie Review Sentiment Analysis")

st.write(
    """
    This application demonstrates a machine learning approach
    to classifying IMDB movie reviews as positive or negative.
    """
)


# Load Dataset and Train Models

project_root = Path(__file__).resolve().parent.parent

data_path = project_root / "data" / "raw" / "IMDB Dataset.csv"


@st.cache_resource
def load_and_train(data_file, modified_time):

    # Load Dataset
    df = pd.read_csv(data_file)

    # Create a copy for analysis
    df_analysis = df.copy()

    # Calculate Review Length
    df_analysis["review_length"] = (
        df_analysis["review"].apply(lambda x: len(x.split()))
    )

    # Convert Sentiment Labels into Numbers
    df_analysis["sentiment"] = df_analysis["sentiment"].map({
        "positive": 1,
        "negative": 0
    })

    # Split Dataset into Training and Testing Sets
    x = df_analysis["review"]
    y = df_analysis["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42
    )

    # Model 1: Without Stop Words Removal

    vectorizer = CountVectorizer(max_features=10000)

    X_train_vectorized = vectorizer.fit_transform(X_train)
    X_test_vectorized = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000)

    model.fit(X_train_vectorized, y_train)

    y_pred = model.predict(X_test_vectorized)

    test_accuracy = accuracy_score(y_test, y_pred)

    # Model 2: With Stop Words Removal

    vectorizer_2 = CountVectorizer(
        max_features=10000,
        stop_words="english"
    )

    X_train_vectorized_2 = vectorizer_2.fit_transform(X_train)
    X_test_vectorized_2 = vectorizer_2.transform(X_test)

    model_2 = LogisticRegression(max_iter=1000)

    model_2.fit(X_train_vectorized_2, y_train)

    y_pred_2 = model_2.predict(X_test_vectorized_2)

    test_accuracy_2 = accuracy_score(y_test, y_pred_2)

    return (
        df,
        df_analysis,
        X_train,
        X_test,
        y_train,
        y_test,
        vectorizer,
        model,
        test_accuracy,
        vectorizer_2,
        model_2,
        test_accuracy_2
    )


# Check Dataset Path

if not data_path.exists():
    st.error(
        f"Dataset not found: {data_path}"
    )
    st.stop()


# Load Data and Train Models

(
    df,
    df_analysis,
    X_train,
    X_test,
    y_train,
    y_test,
    vectorizer,
    model,
    test_accuracy,
    vectorizer_2,
    model_2,
    test_accuracy_2
) = load_and_train(
    str(data_path),
    data_path.stat().st_mtime
)


# Text Cleaning Function

def clean_text(text):

    text = text.lower()

    text = re.sub(r"<.*?>", " ", text)

    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    text = re.sub(r"\s+", " ", text)

    text = text.strip()

    return text


# Prediction Functions

def predict_sentiment(text):

    sentences_vectorized = vectorizer.transform(text)

    y_prediction = model.predict(sentences_vectorized)

    return y_prediction


def predict_sentiment_2(text):

    sentences_vectorized = vectorizer_2.transform(text)

    y_prediction = model_2.predict(sentences_vectorized)

    return y_prediction


# --------------------------------------------------
# Sidebar Navigation
# --------------------------------------------------

st.sidebar.title("Navigation")

section = st.sidebar.radio(
    "Select a Section",
    [
        "Dataset Exploration",
        "Text Preprocessing",
        "Data Preparation",
        "Model Training",
        "Sentiment Prediction",
        "Stop Words Experiment"
    ]
)


# --------------------------------------------------
# 1. Dataset Exploration
# --------------------------------------------------

if section == "Dataset Exploration":

    st.header("1. Dataset Exploration")

    st.subheader("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Reviews", f"{len(df):,}")

    with col2:
        st.metric("Positive Reviews", "25,000")

    with col3:
        st.metric("Negative Reviews", "25,000")

    st.subheader("First Three Reviews")

    for index, row in df.head(3).iterrows():

        st.markdown(f"**Review {index + 1}**")

        st.text_area(
            f"Review Text {index + 1}",
            value=row["review"],
            height=200,
            disabled=True,
            key=f"review_{index}"
        )

        st.write(
            f"Sentiment: **{row['sentiment'].capitalize()}**"
        )

        st.divider()

    # Sentiment Distribution

    st.subheader("Sentiment Distribution")

    sentiment_counts = df["sentiment"].value_counts()

    st.bar_chart(sentiment_counts)

    st.write(
        """
        The dataset contains 25,000 positive reviews
        and 25,000 negative reviews.

        Therefore, the dataset is balanced.
        """
    )

    # Review Length Distribution

    st.subheader("Distribution of Review Lengths")

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        df_analysis["review_length"],
        bins=30,
        edgecolor="black"
    )

    ax.set_title("Distribution of Review Lengths")
    ax.set_xlabel("Number of Words")
    ax.set_ylabel("Frequency")

    st.pyplot(fig)

    plt.close(fig)

    st.write(
        """
        Based on the histogram, most reviews contain
        between 0 and 500 words.

        Approximately 19,000 reviews fall within the
        length range corresponding to the tallest bar.
        """
    )


# --------------------------------------------------
# 2. Text Preprocessing
# --------------------------------------------------

elif section == "Text Preprocessing":

    st.header("2. Text Preprocessing")

    st.write(
        """
        Text preprocessing is performed to clean text data
        before further analysis.
        """
    )

    st.subheader("Cleaning Function")

    st.code(
        '''
def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )
    text = re.sub(r"\\s+", " ", text)
    text = text.strip()

    return text
        ''',
        language="python"
    )

    st.subheader("Original and Cleaned Reviews")

    for index in range(3):

        original_review = df_analysis.iloc[index]["review"]

        cleaned_review = clean_text(original_review)

        st.markdown(f"**Review {index + 1}**")

        col1, col2 = st.columns(2)

        with col1:
            st.text_area(
                "Original Review",
                value=original_review,
                height=250,
                disabled=True,
                key=f"original_{index}"
            )

        with col2:
            st.text_area(
                "Cleaned Review",
                value=cleaned_review,
                height=250,
                disabled=True,
                key=f"cleaned_{index}"
            )

        st.divider()

    st.info(
        """
        The cleaning function is tested on the first three reviews.
        The original reviews are not modified.
        """
    )


# --------------------------------------------------
# 3. Data Preparation
# --------------------------------------------------

elif section == "Data Preparation":

    st.header("3. Data Preparation")

    st.subheader("Label Mapping")

    st.write(
        """
        The sentiment labels are converted into numerical values
        so that they can be used by machine learning algorithms.
        """
    )

    mapping_df = pd.DataFrame({
        "Original Label": ["positive", "negative"],
        "Numerical Label": [1, 0]
    })

    st.dataframe(
        mapping_df,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Train-Test Split")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Training Samples", f"{len(X_train):,}")

    with col2:
        st.metric("Testing Samples", f"{len(X_test):,}")

    st.write(
        """
        The dataset is divided into training and testing sets
        using train_test_split.

        - Test size: 20%
        - Random state: 42
        """
    )

    st.code(
        """
X_train, X_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)
        """,
        language="python"
    )


# --------------------------------------------------
# 4. Model Training
# --------------------------------------------------

elif section == "Model Training":

    st.header("4. Model Training")

    st.subheader("Converting Text into Numerical Data")

    st.write(
        """
        CountVectorizer converts text reviews into numerical
        feature vectors based on word frequencies.
        """
    )

    st.code(
        """
vectorizer = CountVectorizer(max_features=10000)

X_train_vectorized = vectorizer.fit_transform(X_train)

X_test_vectorized = vectorizer.transform(X_test)
        """,
        language="python"
    )

    st.write(
        f"Number of features: **{len(vectorizer.get_feature_names_out()):,}**"
    )

    st.subheader("Training Logistic Regression")

    st.code(
        """
model = LogisticRegression(max_iter=1000)

model.fit(X_train_vectorized, y_train)

y_pred = model.predict(X_test_vectorized)

test_accuracy = accuracy_score(y_test, y_pred)
        """,
        language="python"
    )

    st.metric(
        "Test Accuracy",
        f"{test_accuracy * 100:.2f}%"
    )

    st.write(
        """
        The model is trained using the training data
        and evaluated using the testing data.
        """
    )


# --------------------------------------------------
# 5. Sentiment Prediction (Without Stop Words Removal)
# --------------------------------------------------

elif section == "Sentiment Prediction":

    st.header("5. Sentiment Prediction")

    st.write(
        """
        Enter a movie review or sentence to predict
        its sentiment using the model trained without
        removing English stop words.
        """
    )

    user_text = st.text_area(
        "Enter your text:",
        placeholder="Write your movie review here..."
    )

    if st.button("Predict Sentiment", key="predict_button_1"):

        if user_text.strip():

            prediction = predict_sentiment([user_text])[0]

            if prediction == 1:
                st.success("Positive")
            else:
                st.error("Negative")

        else:
            st.warning("Please enter a text first.")

    st.divider()

    st.subheader("Predictions for Five Example Sentences")

    sentences = [
        "the movie was absolutely amazing and i loved every moment of it",
        "i really hated this film because it was boring and disappointing",
        "the story was interesting and the actors did a fantastic job",
        "the movie was too long and poorly directed",
        "not bad at all"
    ]

    predictions = predict_sentiment(sentences)

    results = []

    for sentence, prediction in zip(sentences, predictions):

        sentiment = "Positive" if prediction == 1 else "Negative"

        results.append({
            "Sentence": sentence,
            "Prediction": sentiment
        })

    results_df = pd.DataFrame(results)

    st.dataframe(
        results_df,
        use_container_width=True,
        hide_index=True
    )

    st.warning(
        """
        The model incorrectly classifies "not bad at all" as negative.

        This may happen because the model uses word frequencies
        and does not fully understand the context or the effect
        of negation.
        """
    )


# --------------------------------------------------
# 6. Stop Words Experiment
# --------------------------------------------------

elif section == "Stop Words Experiment":

    st.header("6. Stop Words Experiment")

    st.write(
        """
        In this experiment, English stop words are removed
        using CountVectorizer's stop_words parameter.

        The performance of the new model is compared
        with the original model.
        """
    )

    st.subheader("Vectorizer with Stop Words Removal")

    st.code(
        """
vectorizer_2 = CountVectorizer(
    max_features=10000,
    stop_words='english'
)

X_train_vectorized_2 = vectorizer_2.fit_transform(X_train)

X_test_vectorized_2 = vectorizer_2.transform(X_test)
        """,
        language="python"
    )

    st.subheader("Training the Second Model")

    st.code(
        """
model_2 = LogisticRegression(max_iter=1000)

model_2.fit(X_train_vectorized_2, y_train)

y_pred_2 = model_2.predict(X_test_vectorized_2)

test_accuracy_2 = accuracy_score(y_test, y_pred_2)
        """,
        language="python"
    )

    # Accuracy Comparison

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Without Stop Words Removal",
            f"{test_accuracy * 100:.2f}%"
        )

    with col2:
        st.metric(
            "With Stop Words Removal",
            f"{test_accuracy_2 * 100:.2f}%"
        )

    st.subheader("Accuracy Comparison")

    comparison_df = pd.DataFrame(
        {
            "Accuracy": [
                test_accuracy * 100,
                test_accuracy_2 * 100
            ]
        },
        index=[
            "Without Stop Words Removal",
            "With Stop Words Removal"
        ]
    )

    st.bar_chart(comparison_df)

    difference = (test_accuracy - test_accuracy_2) * 100

    st.write(
        f"""
        By comparing the results, the model performs more
        accurately when English stop words are not removed.

        Removing stop words reduces the accuracy by
        approximately **{difference:.2f} percentage points**.
        """
    )

    st.divider()

    # Prediction for User Input After Stop Words Removal

    st.subheader("Sentiment Prediction After Removing Stop Words")

    st.write(
        """
        Enter a movie review or sentence to predict
        its sentiment using the model trained after removing
        English stop words.
        """
    )

    user_text_2 = st.text_area(
        "Enter your text:",
        placeholder="Write your movie review here...",
        key="user_text_2"
    )

    if st.button("Predict Sentiment", key="predict_button_2"):

        if user_text_2.strip():

            prediction_2 = predict_sentiment_2([user_text_2])[0]

            if prediction_2 == 1:
                st.success("Positive")
            else:
                st.error("Negative")

        else:
            st.warning("Please enter a text first.")

    st.divider()

    # Predictions for Five Example Sentences

    st.subheader("Predictions for Five Example Sentences After Removing Stop Words")

    sentences = [
        "the movie was absolutely amazing and i loved every moment of it",
        "i really hated this film because it was boring and disappointing",
        "the story was interesting and the actors did a fantastic job",
        "the movie was too long and poorly directed",
        "not bad at all"
    ]

    predictions_2 = predict_sentiment_2(sentences)

    results_2 = []

    for sentence, prediction in zip(sentences, predictions_2):

        sentiment = "Positive" if prediction == 1 else "Negative"

        results_2.append({
            "Sentence": sentence,
            "Prediction": sentiment
        })

    results_2_df = pd.DataFrame(results_2)

    st.dataframe(
        results_2_df,
        use_container_width=True,
        hide_index=True
    )

    st.warning(
        """
        The second model also incorrectly classifies
        "not bad at all" as negative.

        One possible reason is that removing English stop words
        removes the word "not", which changes the meaning
        of the sentence.

        The model also relies on word frequencies and does not
        fully understand the context of the sentence.
        """
    )