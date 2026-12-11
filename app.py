"""Local demonstration; only approved, non-sensitive input is supported."""
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from recommendation import recommend_departments, search_themes


def main():
    st.set_page_config(page_title="Kaizen Theme Search", layout="wide")
    st.title("Kaizen Theme Search & Recommendation")
    path = Path(os.environ.get("KAIZEN_DATA_PATH", str(Path(__file__).parent / "data" / "demo.csv")))
    try:
        df = pd.read_csv(path) if path.suffix.lower()==".csv" else pd.read_excel(path)
        cols = ["Theme Title", "Dept", "Recommended Departments"]
        df = df[cols].copy()
    except (OSError, ValueError, KeyError):
        st.error("Provide an approved dataset with Theme Title, Dept and Recommended Departments.")
        return
    query = st.text_input("Search themes")
    if query.strip():
        results = search_themes(query, df)
        if results.empty:
            st.info("No matching themes")
            return
        st.dataframe(results[["Theme Title","Dept","Similarity"]])
        choice = st.selectbox("Select a matching theme", results["Theme Title"].drop_duplicates().tolist())
        st.dataframe(recommend_departments(choice, df))

if __name__ == "__main__":
    main()
