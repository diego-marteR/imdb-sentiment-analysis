# IMDB 50K – Sentiment Analysis

🇪🇸 [Leer en español](README.es.md)

Binary sentiment classification (positive / negative) of English movie reviews from the **IMDB 50K Movie Reviews** dataset, using classical NLP and Machine Learning. The notebook (in Spanish) covers EDA, preprocessing, model comparison, word embeddings, interpretability and error analysis. A Streamlit app serves the final model.

**Live demo:** https://imdb-sentiment-diego-marter.streamlit.app/

## Final model

**TF-IDF (unigrams + bigrams, 10,000 features) + Logistic Regression on the raw review text**, trained on 39,665 reviews and evaluated on 9,917 held-out reviews (80/20 stratified split, after removing duplicates).

| Accuracy | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.9012 | 0.8907 | 0.9154 | 0.9029 |

## Results

All rows come from the same train/test split. The notebook builds this table in code from the computed metrics.

| Model | Representation | Text | Accuracy | F1 |
|---|---|---|---:|---:|
| **Logistic Regression ★** | TF-IDF (1,2) | raw | **0.9012** | **0.9029** |
| Logistic Regression | TF-IDF (1,2) | cleaned | 0.9006 | 0.9023 |
| Logistic Regression | TF-IDF (1,2) | lemmatized | 0.8969 | 0.8983 |
| Linear SVM | TF-IDF (1,2) | lemmatized | 0.8942 | 0.8951 |
| Logistic Regression | TF-IDF (1,1) | lemmatized | 0.8927 | 0.8945 |
| Linear SVM | TF-IDF (1,1) | lemmatized | 0.8887 | 0.8897 |
| Naive Bayes | TF-IDF (1,2) | lemmatized | 0.8674 | 0.8696 |
| Logistic Regression | Word2Vec (mean, 100d) | lemmatized | 0.8630 | 0.8645 |
| Naive Bayes | TF-IDF (1,1) | lemmatized | 0.8613 | 0.8620 |
| Random Forest | TF-IDF (1,2) | lemmatized | 0.8589 | 0.8597 |
| Random Forest | TF-IDF (1,1) | lemmatized | 0.8537 | 0.8543 |

## Key findings

- **Duplicates removed before splitting.** The dataset has 418 exact duplicates. If you keep them, 134 test reviews are exact copies of training reviews, which leaks test data into training.
- **Preprocessing made no real difference.** Raw, cleaned and lemmatized text score within ~0.4 pp of each other. That is inside the 95% margin of error of the estimate (±0.6 pp), so it is a tie. `TfidfVectorizer` already lowercases the text and drops punctuation by default, so manual cleaning adds little. The final model uses the raw text because it needs no preprocessing at inference time.
- **Logistic Regression and Linear SVM are practically tied.** The gap is about 0.3 pp of F1, and neither leans towards one class. Logistic Regression has a smaller train-test gap (≈3 pp vs ≈7 pp) and gives probabilities.
- **Learning curve of the final pipeline.** Cross-validated accuracy is 0.897 on validation vs 0.927 on training (≈3 pp gap), and validation accuracy is still slowly rising with more data.
- **Negations are the main limitation.** In *"This movie is not bad"* the bigram `not bad` gets a positive weight, but it can't outweigh the very negative unigram `bad`. Only 3 of 20 predictions (4 models × 5 negation sentences) were correct. This comes from bag-of-words models, which add up independent word weights. Averaged Word2Vec vectors don't fix it either.
- **Model or data?** The dataset only contains reviews rated 1–4 (negative) or 7–10 (positive); ratings 5–6 are excluded. On the deduplicated dataset (49,582 reviews):

  | Reviews containing | Reviews | % positive |
  |---|---:|---:|
  | bad | 11,667 | 25.26% |
  | not bad | 280 | 35.71% |
  | negated good | 1,006 | 22.47% |

  "Not bad" appears mostly in negative reviews, so the model learned it as less negative than "bad", not as positive. The count for negated good depends heavily on the definition; here it is reviews whose lowercased text matches:

  ```
  (?:\bnot|n't)\s+(?:very\s+|that\s+|so\s+|a\s+|really\s+|too\s+)?good\b
  ```

  The notebook computes this table at the end of section 9, and the app uses the same regular expression.

## Repository structure

```
├── imdb_sentiment_analysis.ipynb      # full analysis (Spanish)
├── app.py                             # Streamlit demo
├── modelo_final_lr.pkl                # trained Logistic Regression
├── vectorizer_tfidf_final.pkl         # fitted TF-IDF vectorizer
├── requirements.txt
├── .streamlit/config.toml             # Streamlit theme (light)
├── .gitignore
├── README.md / README.es.md
```

## Dataset

The dataset is not included in this repository. Download `IMDB Dataset.csv` from Kaggle and place it in the project root:

👉 [IMDB Dataset of 50K Movie Reviews (Kaggle)](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)

Original source: Maas et al. (2011), *Learning Word Vectors for Sentiment Analysis*, ACL.

## How to run

Tested with Python 3.13. `scikit-learn` is pinned to 1.6.1, the version used to save the `.pkl` files. Other versions may fail to load them or give different results.

```bash
python3.13 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run the demo (only needs the `.pkl` files, not the dataset):

```bash
streamlit run app.py
```

Reproduce the analysis: put the CSV in the project root and run all cells of the notebook. The full run takes about 20 minutes on a laptop, mostly the learning curve. It also regenerates the `.pkl` files.

### Deploying to Streamlit Community Cloud

Push the repo to GitHub, create a new app pointing to `app.py`, and choose **Python 3.13** under *Advanced settings*.

## Author

Diego Marte
