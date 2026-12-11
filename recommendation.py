import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def preprocess_text(text):
    if pd.isna(text):
        return ""
    return re.sub(r'\W+', ' ', str(text).lower()).strip()

def search_themes(query, df, threshold=0.15):
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between zero and one")
    query = preprocess_text(query)
    empty = df.iloc[0:0].copy()
    empty['Similarity'] = pd.Series(dtype=float)
    if not query or df.empty:
        return empty
    vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2), min_df=1)
    try:
        tfidf_matrix = vectorizer.fit_transform(df['Theme Title'].apply(preprocess_text))
    except ValueError as exc:
        if 'empty vocabulary' not in str(exc):
            raise
        return empty
    query_vec = vectorizer.transform([query])
    similarity = cosine_similarity(query_vec, tfidf_matrix).flatten()
    relevant_indices = similarity > threshold
    results = df.loc[relevant_indices].copy()
    results['Similarity'] = similarity[relevant_indices]
    return results.sort_values(by='Similarity', ascending=False)

def recommend_departments(theme_title, df):
    filtered = df.loc[df['Theme Title'].apply(preprocess_text) == preprocess_text(theme_title), 'Recommended Departments']
    departments = []
    for value in filtered.dropna():
        for item in str(value).splitlines():
            item = item.strip()
            if item and item not in departments:
                departments.append(item)
    return pd.DataFrame(departments or ['No recommendations found'], columns=['Recommended Departments'])


