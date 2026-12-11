import ast
import re
import unittest
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Extract pure function definitions without executing the Streamlit UI or workbook loader.
source = ast.parse((Path(__file__).resolve().parents[1] / 'app.py').read_text())
functions = {'preprocess_text', 'search_themes', 'recommend_departments'}
module = ast.Module(body=[n for n in source.body if isinstance(n, ast.FunctionDef) and n.name in functions], type_ignores=[])
exec(compile(module, 'app_functions', 'exec'), globals())

class LogicTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({'Theme Title': ['inventory tracking', 'customer service'], 'Recommended Departments': ['Operations\nLogistics', 'Support']})
    def test_normalisation(self):
        self.assertEqual(preprocess_text('Inventory-TRACKING'), 'inventory tracking')
    def test_search(self):
        self.assertEqual(search_themes('inventory tracking', self.df).iloc[0]['Theme Title'], 'inventory tracking')
    def test_no_match(self):
        self.assertTrue(search_themes('astronomy', self.df).empty)
    def test_departments(self):
        self.assertEqual(recommend_departments('inventory tracking', self.df)['Recommended Departments'].tolist(), ['Operations', 'Logistics'])
    def test_missing_department(self):
        self.assertEqual(recommend_departments('unknown', self.df).iloc[0,0], 'No recommendations found')
