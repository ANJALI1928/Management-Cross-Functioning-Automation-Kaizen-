import unittest

import pandas as pd

from recommendation import preprocess_text, recommend_departments, search_themes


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

    def test_empty_query_and_corpus(self):
        self.assertTrue(search_themes('', self.df).empty)
        self.assertTrue(search_themes('inventory', self.df.iloc[:0]).empty)
        self.assertTrue(search_themes('inventory', pd.DataFrame({'Theme Title':['the','and']})).empty)
    def test_missing_title(self):
        self.assertEqual(preprocess_text(None), '')
    def test_department_deduplication(self):
        data = pd.DataFrame({'Theme Title':['Inventory','inventory'], 'Recommended Departments':[' Ops\nOps ','Ops\nSupport']})
        self.assertEqual(recommend_departments('Inventory', data).iloc[:,0].tolist(), ['Ops','Support'])
    def test_invalid_threshold(self):
        with self.assertRaises(ValueError):
            search_themes('inventory', self.df, 2)
