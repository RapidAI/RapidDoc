import argparse
import json
from pathlib import Path

import pandas as pd


def summarize(result):
    scores = {}
    for category, metric in (
        ('text_block', 'Edit_dist'),
        ('display_formula', 'CDM'),
        ('table', 'TEDS'),
        ('table', 'TEDS_structure_only'),
        ('reading_order', 'Edit_dist'),
    ):
        if metric == 'Edit_dist':
            value = result[category]['all'][metric]['ALL_page_avg']
        else:
            value = result[category]['page'][metric]['ALL'] * 100
        scores[f'{category}_{metric}'] = value

    # Round for display only. Text edit distance is scaled by 100 in the overall score.
    summary = pd.DataFrame([scores], index=['end2end'])
    summary['overall'] = (
        (1 - summary['text_block_Edit_dist']) * 100
        + summary['display_formula_CDM']
        + summary['table_TEDS']
    ) / 3
    return summary


def main():
    parser = argparse.ArgumentParser(description='Write OmniDocBench page-level scores to CSV.')
    parser.add_argument('result_dir', type=Path)
    parser.add_argument('output_csv', type=Path)
    args = parser.parse_args()
    result_path = args.result_dir / 'predictions_quick_match_metric_result.json'
    summary = summarize(json.loads(result_path.read_text(encoding='utf-8')))
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_csv, lineterminator='\n')


if __name__ == '__main__':
    main()
