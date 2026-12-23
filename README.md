# IMDB Movie Review Sentiment Analysis

A machine learning project that uses Natural Language Processing (NLP) and Logistic Regression to classify IMDB movie reviews as **positive** or **negative**.

The project explores the IMDB movie review dataset, preprocesses textual reviews, converts them into numerical representations using `CountVectorizer`, and evaluates a Logistic Regression classifier. It also investigates the effect of removing English stop words on model performance.

An interactive web application built with Streamlit is also included to explore the dataset and make sentiment predictions.

## Table of Contents

- [Overview](#overview)
- [Project Objectives](#project-objectives)
- [Dataset](#dataset)
- [Project Workflow](#project-workflow)
- [Technologies and Libraries](#technologies-and-libraries)
- [Model Evaluation](#model-evaluation)
- [Stop Words Experiment](#stop-words-experiment)
- [Making Predictions](#making-predictions)
- [Project Structure](#project-structure)
- [Installation and Usage](#installation-and-usage)
- [Key Findings](#key-findings)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)

## Overview

Sentiment analysis is a Natural Language Processing (NLP) task that aims to identify the emotional tone or opinion expressed in a piece of text.

In this project, a machine learning model is developed to determine whether an IMDB movie review expresses a positive or negative opinion.

The implementation follows a standard text classification workflow, including data exploration, text preprocessing, label encoding, dataset splitting, feature extraction, model training, and evaluation.

A second experiment is also conducted to examine whether removing common English stop words improves or reduces classification accuracy.

## Project Objectives

The main objectives of this project are to:

- Explore and analyze a real-world text dataset.
- Examine the distribution of positive and negative reviews.
- Investigate the distribution of review lengths.
- Implement a basic text-cleaning function using Python.
- Apply text preprocessing to the entire dataset.
- Convert textual data into numerical features using `CountVectorizer`.
- Train a Logistic Regression classification model.
- Evaluate the model using test accuracy.
- Make sentiment predictions for previously unseen sentences.
- Compare model performance with and without English stop-word removal.

## Dataset

This project uses the **IMDB Dataset of 50K Movie Reviews**, available on Kaggle.

The dataset contains 50,000 movie reviews, each associated with a sentiment label.

| Property | Description |
|---|---|
| Dataset | IMDB Dataset of 50K Movie Reviews |
| Number of reviews | 50,000 |
| Text column | `review` |
| Target column | `sentiment` |
| Sentiment classes | Positive and Negative |
| Positive reviews | 25,000 |
| Negative reviews | 25,000 |

The dataset is balanced, with an equal number of positive and negative reviews.

**Dataset source:** [IMDB Dataset of 50K Movie Reviews on Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)

After downloading the dataset, place the CSV file in the following directory:

`data/raw/IMDB Dataset.csv`

## Project Workflow

The project is organized into the following steps.

### 1. Data Loading and Exploration

The dataset is loaded into a Pandas DataFrame using `pd.read_csv()`.

The initial exploration includes:

- Displaying the first three complete movie reviews.
- Examining the sentiment distribution using `value_counts()`.
- Calculating the number of words in each review.
- Visualizing review-length distribution using a histogram.

The analysis confirms that the dataset contains 25,000 positive and 25,000 negative reviews.

The histogram also provides an overview of how review lengths are distributed across the dataset.

### 2. Text Preprocessing

A custom function named `clean_text()` is implemented to perform basic text cleaning.

The function applies the following operations:

1. Converts all characters to lowercase.
2. Removes HTML tags using regular expressions.
3. Removes punctuation using Python's `string` module.
4. Replaces consecutive whitespace characters with a single space.
5. Removes leading and trailing whitespace.

The function is first tested on three sample reviews to demonstrate how the cleaning operations affect the original text.

After testing, the function is applied to all 50,000 reviews to create a new column named `cleaned_review`.

The original `review` column is preserved, while the cleaned text is used in the subsequent model training process.

### 3. Label Encoding

The original sentiment labels are categorical strings:

- `positive`
- `negative`

They are converted into numerical values:

| Original Label | Encoded Value |
|---|---:|
| Positive | 1 |
| Negative | 0 |

This encoding allows the classification algorithm to work with numerical target values.

### 4. Train-Test Split

The dataset is divided into training and testing subsets using `train_test_split()`.

The following configuration is used:

| Parameter | Value |
|---|---|
| Test size | 20% |
| Training size | 80% |
| Random state | 42 |

This produces:

- 40,000 training reviews.
- 10,000 testing reviews.

The cleaned reviews in the `cleaned_review` column are used as input features, while the encoded sentiment labels are used as target values.

The training set is used to fit the vectorizer and train the classification model, while the testing set is reserved for evaluating model performance.

### 5. Text Vectorization

Machine learning algorithms require numerical input rather than raw text.

To convert cleaned reviews into numerical representations, the project uses `CountVectorizer` from Scikit-learn.

The vectorizer is configured with:

`max_features=10000`

This limits the vocabulary to a maximum of 10,000 features.

The vectorizer is fitted only on the training data using `fit_transform()`. The testing data is transformed using `transform()` without fitting the vectorizer again.

This prevents information from the test set from influencing the vocabulary learned during training.

### 6. Model Training

A Logistic Regression classifier from Scikit-learn is used for sentiment classification.

The model is initialized with:

`LogisticRegression(max_iter=1000)`

It is then trained using the vectorized training reviews and their corresponding sentiment labels.

### 7. Model Evaluation

After training, the model predicts sentiment labels for the vectorized test reviews.

The predictions are compared with the actual labels using `accuracy_score()`.

The model achieves an accuracy of **87.93%** on the test set.

### 8. Sentiment Prediction on New Texts

A custom function named `predict_sentiment()` is implemented to generate predictions for new text inputs.

Before making predictions, the input sentences are processed using the same `clean_text()` function applied during model training.

The cleaned sentences are then transformed using the fitted `CountVectorizer` and passed to the trained Logistic Regression model.

Five example sentences are passed to the function to examine how the trained model classifies different expressions.

The model correctly classifies the first four example sentences but incorrectly predicts the sentiment of:

`not bad at all`

Although this sentence generally expresses a positive sentiment, the model classifies it as negative.

One possible explanation is that the model relies on individual word frequencies and does not fully capture the contextual meaning of words or the effect of negation.

## Technologies and Libraries

The project is implemented in Python using the following libraries:

| Library | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Dataset loading and manipulation |
| Matplotlib | Data visualization |
| Regular Expressions (`re`) | HTML tag removal and text processing |
| String | Punctuation removal |
| Scikit-learn | Data splitting, feature extraction, model training, and evaluation |
| Streamlit | Building the interactive web application |

Main Scikit-learn components:

- `train_test_split`
- `CountVectorizer`
- `LogisticRegression`
- `accuracy_score`

## Model Evaluation

The first experiment uses the cleaned text data without removing English stop words.

<details>
<summary>Model configuration</summary>

- Text preprocessing: Custom `clean_text()` function applied to all reviews
- Feature extraction: `CountVectorizer`
- Maximum features: 10,000
- Classification algorithm: Logistic Regression
- Maximum iterations: 1,000
- Training data: 80%
- Testing data: 20%
- Random state: 42

</details>

**Test Accuracy: 87.93%**

## Stop Words Experiment

A second experiment is conducted to investigate the effect of removing common English stop words on classification performance.

For this experiment, a new `CountVectorizer` is initialized with:

`CountVectorizer(max_features=10000, stop_words='english')`

The second vectorizer is fitted on the same cleaned training data, and a separate Logistic Regression model is trained using the resulting features.

Both models are evaluated on the same test set.

### Results Comparison

| Experiment | Test Accuracy |
|---|---:|
| Without stop-word removal | 87.93% |
| With stop-word removal | 87.09% |

<details>
<summary>Interpretation of the results</summary>

Removing English stop words slightly reduces the model's accuracy.

The accuracy decreases by **0.84 percentage points**, from 87.93% to 87.09%.

This suggests that some commonly occurring English words may contain useful information for sentiment classification in this dataset.

However, this result applies to the specific dataset, feature extraction settings, preprocessing steps, and model configuration used in this experiment. It does not establish that keeping stop words always improves sentiment analysis performance.

</details>

### Prediction Comparison

The same five example sentences are also evaluated using the second model.

Both models produce the following predictions:

| Example | Expected Sentiment | Without Stop-word Removal | With Stop-word Removal |
|---|---|---|---|
| The movie was absolutely amazing and I loved every moment of it. | Positive | Positive | Positive |
| I really hated this film because it was boring and disappointing. | Negative | Negative | Negative |
| The story was interesting and the actors did a fantastic job. | Positive | Positive | Positive |
| The movie was too long and poorly directed. | Negative | Negative | Negative |
| Not bad at all. | Positive | Negative | Negative |

The final example is incorrectly classified by both models. This highlights a limitation of the Bag-of-Words representation when dealing with expressions involving negation.

For the second model, removing English stop words may also remove the word `not`, which changes the meaning of the sentence.

## Making Predictions

Both trained models can be used to classify new movie reviews or other English text.

The prediction process consists of the following steps:

1. Clean the input text using the same `clean_text()` function applied during model training.
2. Transform the cleaned text using the corresponding fitted `CountVectorizer`.
3. Pass the resulting numerical representation to the corresponding Logistic Regression model.

The model returns one of two labels:

- `1`: Positive
- `0`: Negative

The first model uses a vectorizer without stop-word removal, while the second model uses a vectorizer configured with `stop_words='english'`.

## Project Structure

The repository is organized as follows:

```text
IMDB-Sentiment-Analysis/
│
├── app/
│   └── app.py
│
├── data/
│   └── raw/
│       └── IMDB Dataset.csv
│
├── notebook/
│   └── imdb_sentiment_analysis.ipynb
│
├── requirements.txt
│
└── README.md
```

**Directory descriptions:**

- `app/`: Contains the Streamlit application.
- `data/raw/`: Contains the original dataset.
- `notebook/`: Contains the Jupyter Notebook with the complete analysis and model implementation.
- `requirements.txt`: Lists the Python dependencies required to run the project.
- `README.md`: Provides project documentation and usage instructions.

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/Barzin-Bagherzadeh/imdb-sentiment-analysis
```

Navigate to the project directory:

```bash
cd imdb-sentiment-analysis
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment.

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the Dataset

Download the IMDB dataset from Kaggle and place `IMDB Dataset.csv` inside:

```text
data/raw/
```

### 5. Run the Jupyter Notebook

Open the notebook:

```text
notebook/imdb_sentiment_analysis.ipynb
```

Run the cells sequentially to reproduce the data analysis, text preprocessing, model training, evaluation, and prediction experiments.

### 6. Run the Streamlit Application

To launch the interactive application:

```bash
streamlit run app/app.py
```

## Key Findings

The main findings of this project are:

- The dataset contains an equal number of positive and negative reviews.
- The custom text-cleaning function is applied to all 50,000 reviews before model training.
- The Logistic Regression model achieves **87.93%** test accuracy using the cleaned text without removing English stop words.
- Removing English stop words reduces test accuracy slightly to **87.09%**.
- Both models correctly classify four out of the five manually selected example sentences.
- Both models struggle with the expression `not bad at all`, demonstrating a limitation of basic Bag-of-Words-based text classification.

## Limitations

This project is an introductory implementation of sentiment analysis and has several limitations:

- `CountVectorizer` represents text using word frequencies and does not capture word order or deeper semantic relationships.
- The models may struggle with negation, sarcasm, and context-dependent expressions.
- The custom `clean_text()` function performs basic text cleaning and does not include more advanced linguistic preprocessing techniques.
- Model evaluation is based on accuracy; additional metrics such as precision, recall, F1-score, and a confusion matrix could provide a more comprehensive evaluation.
- The results are based on a single dataset and a single train-test split.

## Future Improvements

Potential improvements include:

- Experimenting with TF-IDF feature extraction.
- Comparing Logistic Regression with other classification algorithms.
- Evaluating models using precision, recall, F1-score, and confusion matrices.
- Investigating alternative text preprocessing techniques.
- Exploring more advanced NLP approaches, including word embeddings and transformer-based models.
- Improving the model's ability to recognize negation and contextual meaning.

---

## License and Dataset Attribution

The dataset is provided by its original publisher through Kaggle. Please refer to the dataset page for its applicable terms of use.

This repository is intended for educational and learning purposes.