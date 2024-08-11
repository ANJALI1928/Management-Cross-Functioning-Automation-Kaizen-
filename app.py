import re
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

# Load the dataset
df = pd.read_excel('kaizen.xlsx')

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'\W+', ' ', text) 
    return text

df['Theme Title'] = df['Theme Title'].apply(preprocess_text)

def search_themes(query, df, threshold=0.15):
    vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2), min_df=1)
    tfidf_matrix = vectorizer.fit_transform(df['Theme Title'])

    query = preprocess_text(query)
    query_vec = vectorizer.transform([query])
    similarity = cosine_similarity(query_vec, tfidf_matrix).flatten()
    relevant_indices = similarity > threshold

    results = df.loc[relevant_indices].copy()
    results['Similarity'] = similarity[relevant_indices]
    results = results.sort_values(by='Similarity', ascending=False)
    return results

def recommend_departments(theme_title, df):
    filtered_df = df[df['Theme Title'] == theme_title]
    if not filtered_df.empty:
        departments_series = filtered_df['Recommended Departments']
        departments_series = departments_series.dropna()
        departments_series = departments_series[departments_series.str.strip() != '']
        if not departments_series.empty:
            combined_departments = '\n'.join(departments_series)
            departments_list = combined_departments.split('\n')
            return pd.DataFrame(departments_list, columns=['Recommended Departments'])
        else:
            return pd.DataFrame(['No recommendations found'], columns=['Recommended Departments'])
    else:
        return pd.DataFrame(['No recommendations found'], columns=['Recommended Departments'])

def main():
    st.set_page_config(page_title="Kaizen Theme Search & Recommendation System", layout="wide")

    # Apply custom CSS
    st.markdown("""
        <style>
            /* Background and text colors */
            body {
                background-color: #f0f4f8;
                color: #333;
            }
            /* Main container styling */
            .main .block-container {
                padding-top: 2rem;
                padding-bottom: 2rem;
                background-color: #ffffff;
                border-radius: 10px;
                box-shadow: 0px 4px 12px rgba(0, 0, 0, 0.1);
            }
            /* Header and subheader styling */
            h1, h2, h3 {
                color: #004080;
            }
            /* Input and button styling */
            .stTextInput > div > input {
                background-color: #e7f0fa;
                color: #004080;
            }
            .stButton > button {
                background-color: #004080;
                color: #ffffff;
                border-radius: 5px;
            }
            /* Table styling */
            .stDataFrame div[data-testid="stTable"] {
                border: 1px solid #004080;
            }
            /* Dropdown styling */
            .stSelectbox > div > div > div > div {
                background-color: #e7f0fa;
                color: #004080;
            }
            /* Markdown styling */
            .markdown-text-container {
                background-color: #e7f0fa;
                padding: 10px;
                border-radius: 5px;
                margin-bottom: 20px;
                color: #004080;
            }
            /* Center text */
            .center-text {
                text-align: center;
            }
        </style>
    """, unsafe_allow_html=True)

    st.markdown("""
        <div style='text-align: center;'>
            <h1>Kaizen Theme Search & Recommendation System</h1>
            <p>Empowering continuous improvement with intelligent theme and department recommendations.</p>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<h2>Search for Themes</h2>", unsafe_allow_html=True)
    
    # Initialize session state
    if 'query' not in st.session_state:
        st.session_state.query = ''
    if 'results' not in st.session_state:
        st.session_state.results = pd.DataFrame()
    if 'selected_sl_no' not in st.session_state:
        st.session_state.selected_sl_no = None
    if 'selected_theme_title' not in st.session_state:
        st.session_state.selected_theme_title = None

    # Search input
    query = st.text_input("Enter your search query:", value=st.session_state.query)

    if st.button('Search'):
        if query:
            st.session_state.query = query
            st.session_state.results = search_themes(query, df)
            st.session_state.selected_sl_no = None
            st.session_state.selected_theme_title = None  # Reset selected theme title

    col1, col2 = st.columns([1, 3])  # Adjust column widths as needed
    
    with col1:
        if not st.session_state.results.empty:
            # Combine Theme Title and Dept into a single string for the dropdown
            theme_options = st.session_state.results[['Theme Title', 'Dept']].drop_duplicates().reset_index(drop=True)
            theme_options['Option'] = theme_options['Theme Title'] + ' | ' + theme_options['Dept']
            theme_options = theme_options[['Option']].drop_duplicates()
            theme_options = theme_options['Option'].tolist()
            
            selected_option = st.selectbox('Select a Theme or Department:', ['Select Theme or Department'] + theme_options)
            
            # Handle selection
            if selected_option != 'Select Theme or Department':
                selected_title, selected_dept = selected_option.split(' | ', 1)
                
                if selected_title in st.session_state.results['Theme Title'].tolist():
                    st.session_state.selected_theme_title = selected_title
                    st.session_state.selected_sl_no = st.session_state.results[st.session_state.results['Theme Title'] == selected_title]['SL No'].values[0]
                else:
                    st.session_state.selected_theme_title = st.session_state.results[st.session_state.results['Dept'] == selected_dept]['Theme Title'].values[0]
                    st.session_state.selected_sl_no = st.session_state.results[st.session_state.results['Dept'] == selected_dept]['SL No'].values[0]

    with col2:
        if st.session_state.selected_theme_title:
            # Display details and recommendations
            selected_row = st.session_state.results[st.session_state.results['Theme Title'] == st.session_state.selected_theme_title]
            #st.markdown(f"<h3>Details for SL No: {st.session_state.selected_sl_no}</h3></div>", unsafe_allow_html=True)
            st.markdown("<h3>Details</h3>", unsafe_allow_html=True)
            st.dataframe(selected_row)

            recommended_depts = recommend_departments(st.session_state.selected_theme_title, df)
            #st.markdown(f"<h3>Recommended Departments for SL No: {st.session_state.selected_sl_no}</h3></div>", unsafe_allow_html=True)
            st.markdown("<h3>Recommended Departments</h3>", unsafe_allow_html=True)
            if not recommended_depts.empty:
                for department in recommended_depts['Recommended Departments']:
                    st.markdown(f"<p>- {department}</p>", unsafe_allow_html=True)
            else:
                st.markdown("<p>No recommendations found.</p>", unsafe_allow_html=True)
        elif not st.session_state.results.empty:
            # Show search results table
            st.markdown("<h3>Search Results</h3>", unsafe_allow_html=True)
            st.dataframe(st.session_state.results[['SL No', 'Year', 'Date of Submission', 'Unique ID', 'company', 'Division', 'Dept', 'Employee ID', 'Name', 'Team members', 'Theme Title', 'Qual result', 'Quan Result', 'Before Kaizen condn', 'Ideal situation', 'Current Situation', 'Previously submitted', 'Kaizen workarea', 'Type of Kaizen', 'Unweighted score', 'Total']])

if __name__ == "__main__":
    main()
