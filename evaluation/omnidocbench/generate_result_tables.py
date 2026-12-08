import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description='Write OmniDocBench page-level scores to CSV.')
    parser.add_argument('result_dir', type=Path)
    parser.add_argument('output_csv', type=Path)
    args = parser.parse_args()

    result_path = args.result_dir / 'predictions_quick_match_metric_result.json'
    result = json.loads(result_path.read_text(encoding='utf-8'))
    scores = {}
    for category, metric in (
        ('text_block', 'Edit_dist'),
        ('display_formula', 'CDM'),
        ('table', 'TEDS'),
        ('table', 'TEDS_structure_only'),
        ('reading_order', 'Edit_dist'),
    ):
        if metric == 'Edit_dist':
            value = result[category]['all'][metric].get('ALL_page_avg', float('nan'))
        else:
            page_metric = result[category]['page'].get(metric)
            value = page_metric['ALL'] * 100 if page_metric else 0
        scores[f'{category}_{metric}'] = value

    summary = pd.DataFrame([scores], index=['end2end']).round(3)
    summary['overall'] = (
        (1 - summary['text_block_Edit_dist']) * 100
        + summary['display_formula_CDM']
        + summary['table_TEDS']
    ) / 3
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_csv)


if __name__ == '__main__':
    main()
