import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class AppTests(unittest.TestCase):
    def test_demo_search(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py")).run()
        self.assertFalse(app.exception)
        app.text_input[0].set_value("inventory tracking").run()
        self.assertFalse(app.exception)
        self.assertTrue(app.dataframe)
