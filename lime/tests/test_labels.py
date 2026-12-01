import unittest

import numpy as np
from sklearn.datasets import load_digits
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from lime.exceptions import LabelNotExplainedError, LimeError
from lime.lime_tabular import LimeTabularExplainer
from lime.lime_text import LimeTextExplainer


class TestLabelErrors(unittest.TestCase):
    """Regression tests for #735 and #765."""

    @classmethod
    def setUpClass(cls):
        X, y = load_digits(n_class=5, return_X_y=True)  # 5-class problem
        cls.X = X
        cls.model = LogisticRegression(max_iter=2000).fit(X, y)
        cls.explainer = LimeTabularExplainer(
            X, discretize_continuous=False, random_state=0)

    def explain(self, **kwargs):
        return self.explainer.explain_instance(
            self.X[0], self.model.predict_proba, num_features=3,
            num_samples=500, **kwargs)

    def test_unexplained_label_raises_clear_error(self):
        exp = self.explain()  # default labels=(1,)
        with self.assertRaises(LabelNotExplainedError) as ctx:
            exp.as_list(label=0)
        msg = str(ctx.exception)
        self.assertIn('label 0', msg)
        self.assertIn('[1]', msg)
        self.assertIn('top_labels', msg)

    def test_error_is_still_a_keyerror(self):
        exp = self.explain()
        with self.assertRaises(KeyError):  # backward compatible
            exp.as_list(label=3)
        with self.assertRaises(LimeError):
            exp.as_list(label=3)

    def test_pyplot_figure_uses_same_error(self):
        exp = self.explain()
        with self.assertRaises(LabelNotExplainedError):
            exp.as_pyplot_figure(label=0)

    def test_out_of_range_label_raises_valueerror(self):
        with self.assertRaises(ValueError) as ctx:
            self.explain(labels=(7,))
        self.assertIn('[0, 4]', str(ctx.exception))
        with self.assertRaises(ValueError):
            self.explain(labels=(-1,))

    def test_single_sigmoid_column_gets_binary_hint(self):
        def sigmoid_only(a):  # one probability column, like a 1-logit head
            return self.model.predict_proba(a)[:, :1]
        with self.assertRaises(ValueError) as ctx:
            self.explainer.explain_instance(self.X[0], sigmoid_only,
                                            num_samples=200)
        self.assertIn('[1 - p, p]', str(ctx.exception))

    def test_valid_labels_still_work(self):
        exp = self.explain(labels=(0, 4))
        self.assertEqual(sorted(exp.available_labels()), [0, 4])
        self.assertEqual(len(exp.as_list(label=0)), 3)
        exp = self.explain(top_labels=5)
        self.assertEqual(len(exp.available_labels()), 5)
        exp = self.explain(labels=(np.int64(2),))
        self.assertEqual(len(exp.as_list(label=2)), 3)

    def test_text_explainer_validates_labels(self):
        docs = ['good great fine', 'bad awful poor', 'good fine', 'awful bad']
        clf = make_pipeline(TfidfVectorizer(), LogisticRegression())
        clf.fit(docs, [1, 0, 1, 0])
        explainer = LimeTextExplainer(random_state=0)
        with self.assertRaises(ValueError):
            explainer.explain_instance('good bad', clf.predict_proba,
                                       labels=(2,), num_samples=100)
        exp = explainer.explain_instance('good bad', clf.predict_proba,
                                         num_samples=100)
        with self.assertRaises(LabelNotExplainedError):
            exp.as_list(label=0)


if __name__ == '__main__':
    unittest.main()
