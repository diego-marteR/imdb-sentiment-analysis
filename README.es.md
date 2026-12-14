# IMDB 50K – Análisis de Sentimiento

🇬🇧 [Read in English](README.md)

Clasificación binaria de sentimiento (positivo / negativo) de reseñas de películas en inglés del dataset **IMDB 50K Movie Reviews**, con técnicas clásicas de NLP y Machine Learning. El notebook recorre EDA, preprocesamiento, comparación de modelos, embeddings, interpretabilidad y análisis de errores. El modelo final se sirve en una app de Streamlit.

**Demo:** https://imdb-sentiment-diego-marter.streamlit.app/

## Modelo final

**TF-IDF (unigramas + bigramas, 10.000 features) + Logistic Regression sobre el texto original de la reseña**, entrenado con 39.665 reseñas y evaluado sobre 9.917 reseñas de test (split estratificado 80/20, tras eliminar duplicados).

| Accuracy | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.9012 | 0.8907 | 0.9154 | 0.9029 |

## Resultados

Todas las filas usan el mismo split train/test. El notebook genera esta tabla por código a partir de las métricas calculadas.

| Modelo | Representación | Texto | Accuracy | F1 |
|---|---|---|---:|---:|
| **Logistic Regression ★** | TF-IDF (1,2) | original | **0.9012** | **0.9029** |
| Logistic Regression | TF-IDF (1,2) | limpio | 0.9006 | 0.9023 |
| Logistic Regression | TF-IDF (1,2) | lematizado | 0.8969 | 0.8983 |
| Linear SVM | TF-IDF (1,2) | lematizado | 0.8942 | 0.8951 |
| Logistic Regression | TF-IDF (1,1) | lematizado | 0.8927 | 0.8945 |
| Linear SVM | TF-IDF (1,1) | lematizado | 0.8887 | 0.8897 |
| Naive Bayes | TF-IDF (1,2) | lematizado | 0.8674 | 0.8696 |
| Logistic Regression | Word2Vec (media, 100d) | lematizado | 0.8629 | 0.8643 |
| Naive Bayes | TF-IDF (1,1) | lematizado | 0.8613 | 0.8620 |
| Random Forest | TF-IDF (1,2) | lematizado | 0.8589 | 0.8597 |
| Random Forest | TF-IDF (1,1) | lematizado | 0.8537 | 0.8543 |

## Conclusiones principales

- **Duplicados eliminados antes del split.** El dataset tiene 418 duplicados exactos. Si se mantienen, 134 reseñas de test son copia exacta de reseñas de entrenamiento, lo que filtra datos de test al entrenamiento.
- **El preprocesamiento no cambia el resultado.** Texto original, limpio y lematizado quedan a menos de ~0.4 pp entre sí. Eso está dentro del margen de error al 95% de la estimación (±0.6 pp), así que es un empate. `TfidfVectorizer` ya pasa a minúsculas y elimina la puntuación por defecto, por lo que la limpieza manual aporta poco. El modelo final usa el texto original porque no requiere preprocesamiento en inferencia.
- **Logistic Regression y Linear SVM están prácticamente empatados.** La diferencia es de unos 0.3 pp de F1 y ninguno se inclina hacia una clase. Logistic Regression tiene menor brecha train-test (≈3 pp frente a ≈7 pp) y da probabilidades.
- **Learning curve del pipeline final.** Accuracy en validación cruzada de 0.897 frente a 0.927 en entrenamiento (brecha ≈3 pp), y la curva de validación sigue subiendo ligeramente con más datos.
- **Las negaciones son la principal limitación.** En *"This movie is not bad"* el bigrama `not bad` recibe peso positivo, pero no compensa el peso muy negativo del unigrama `bad`. Solo 3 de 20 predicciones (4 modelos × 5 frases con negación) fueron correctas. Es una limitación de los modelos bag-of-words, que suman pesos de palabras independientes. Promediar vectores Word2Vec tampoco lo resuelve.
- **¿El modelo o los datos?** El dataset solo contiene reseñas con nota 1–4 (negativas) o 7–10 (positivas); las notas 5–6 están excluidas. Sobre el dataset sin duplicados (49.582 reseñas):

  | Reseñas que contienen | Reseñas | % positivas |
  |---|---:|---:|
  | bad | 11.667 | 25,26% |
  | not bad | 280 | 35,71% |
  | good negado | 1.006 | 22,47% |

  "Not bad" aparece sobre todo en reseñas negativas, así que el modelo lo aprendió como menos negativo que "bad", no como positivo. El recuento de good negado depende mucho de la definición; aquí son las reseñas cuyo texto en minúsculas cumple:

  ```
  (?:\bnot|n't)\s+(?:very\s+|that\s+|so\s+|a\s+|really\s+|too\s+)?good\b
  ```

  El notebook calcula esta tabla al final de la sección 9, y la app usa la misma expresión regular.

## Estructura del repositorio

```
├── imdb_sentiment_analysis.ipynb      # análisis completo
├── app.py                             # demo en Streamlit
├── modelo_final_lr.pkl                # Logistic Regression entrenada
├── vectorizer_tfidf_final.pkl         # vectorizador TF-IDF ajustado
├── requirements.txt
├── .streamlit/config.toml             # tema de Streamlit (claro)
├── .gitignore
├── README.md / README.es.md
```

## Dataset

El dataset no se incluye en el repositorio. Descarga `IMDB Dataset.csv` desde Kaggle y colócalo en la raíz del proyecto:

👉 [IMDB Dataset of 50K Movie Reviews (Kaggle)](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)

Fuente original: Maas et al. (2011), *Learning Word Vectors for Sentiment Analysis*, ACL.

## Cómo ejecutarlo

Probado con Python 3.13. `scikit-learn` está fijado en la 1.6.1, la versión con la que se guardaron los `.pkl`. Con otras versiones pueden no cargar o dar resultados distintos.

```bash
python3.13 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Lanzar la demo (solo necesita los `.pkl`, no el dataset):

```bash
streamlit run app.py
```

Reproducir el análisis: coloca el CSV en la raíz y ejecuta todas las celdas del notebook. La ejecución completa tarda unos 20 minutos en un portátil, sobre todo por la learning curve. También regenera los `.pkl`.

### Despliegue en Streamlit Community Cloud

Sube el repo a GitHub, crea una app nueva apuntando a `app.py` y elige **Python 3.13** en *Advanced settings*.

## Autor

Diego Marte
