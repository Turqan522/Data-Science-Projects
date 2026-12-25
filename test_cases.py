import unittest
import fitz
import numpy as np
import pandas as pd
from ask_pdf import retrieve
from sentiment import normalize, classify
from housing import simulate, fit_price
from music import classifier
from smartflow import lag_table, simulate as hours


class Checks(unittest.TestCase):
    def test_unseen_district(self):
        df = simulate()
        model = fit_price(df)
        self.assertTrue(np.isfinite(model.predict(df.iloc[:1].assign(district='new'))).all())

    def test_hourly_gaps(self):
        with self.assertRaises(ValueError):
            lag_table(hours().drop(hours().index[8]))

    def test_future_values(self):
        counts = hours()
        start = counts.index[72]
        modified = counts.copy()
        modified.loc[start:] += 100
        a, b = [lag_table(s).drop(columns='passengers').loc[:start] for s in (counts, modified)]
        pd.testing.assert_frame_equal(a, b)

    def test_pca_training_scope(self):
        x = np.arange(40).reshape(10, 4)
        pipe = classifier(True).fit(x[:8], [0, 1]*4)
        pipe.predict_proba(x[8:])
        np.testing.assert_allclose(pipe[0].mean_, x[:8].mean(axis=0))

    def test_az(self):
        self.assertEqual(normalize('İŞIQ'), 'işıq')
        self.assertEqual(classify('123'), 'naməlum')

    def test_pages(self):
        with fitz.open() as doc:
            for line in ('Library', 'Laptops are available'):
                doc.new_page().insert_text((50, 50), line)
            pages = [page.get_text() for page in doc]
        self.assertEqual(retrieve(pages, 'laptops')[0][0], 2)
        self.assertEqual(retrieve([''], 'text'), [])
