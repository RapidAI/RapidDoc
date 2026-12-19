import unittest

if __package__:
    from .generate_result_tables import summarize
else:
    from generate_result_tables import summarize


class SummaryTest(unittest.TestCase):
    def setUp(self):
        self.metrics = {
            'text_block': {'all': {'Edit_dist': {'ALL_page_avg': 0.04572}}},
            'display_formula': {'page': {'CDM': {'ALL': 0.95051}}},
            'table': {'page': {'TEDS': {'ALL': 0.90047}, 'TEDS_structure_only': {'ALL': 0.95027}}},
            'reading_order': {'all': {'Edit_dist': {'ALL_page_avg': 0.12649}}},
        }

    def test_overall_uses_unrounded_page_metrics(self):
        row = summarize(self.metrics).loc['end2end']
        self.assertAlmostEqual(row['overall'], (95.428 + 95.051 + 90.047) / 3)
        self.assertAlmostEqual(row['reading_order_Edit_dist'], 0.12649)

    def test_missing_metric_is_not_scored_as_zero(self):
        del self.metrics['table']['page']['TEDS']
        with self.assertRaises(KeyError):
            summarize(self.metrics)
