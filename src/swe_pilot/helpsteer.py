"""Convert a local HelpSteer3 preference split into conversational preference JSONL."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path


def prompt_key(row):
    return json.dumps(row['prompt'], ensure_ascii=False, sort_keys=True)


def convert(source, output, language='python', split=None):
    counts = Counter()
    with gzip.open(source, 'rt', encoding='utf-8') as stream:
        with output.open('x', encoding='utf-8') as destination:
            try:
                for line in stream:
                    row = json.loads(line)
                    counts['total'] += 1
                    if row['domain'] != 'code' or row['language'] != language:
                        continue
                    counts['matched'] += 1
                    score = row['overall_preference']
                    if not isinstance(score, int) or isinstance(score, bool) or not -3 <= score <= 3:
                        raise ValueError('Unexpected HelpSteer preference score')
                    if score == 0:
                        counts['ties'] += 1
                        continue
                    chosen, rejected = ((row['response1'], row['response2']) if score < 0
                                        else (row['response2'], row['response1']))
                    record = {'prompt': row['context'],
                              'chosen': [{'role': 'assistant', 'content': chosen}],
                              'rejected': [{'role': 'assistant', 'content': rejected}],
                              'source': 'nvidia/HelpSteer3', 'domain': row['domain'],
                              'dataset_split': split, 'language': row['language'],
                              'overall_preference': score}
                    destination.write(json.dumps(record, ensure_ascii=False) + '\n')
                    counts['converted'] += 1
            except BaseException:
                destination.close()
                output.unlink()
                raise
    return dict(counts)


def exclude_validation_prompts(train, validation, output):
    with validation.open(encoding='utf-8') as stream:
        validation_rows = [json.loads(line) for line in stream]
    if any(row.get('dataset_split') != 'validation' for row in validation_rows):
        raise ValueError('Validation records must be labelled validation')
    validation_prompts = {prompt_key(row) for row in validation_rows}
    counts = Counter()
    with train.open(encoding='utf-8') as source, output.open('x', encoding='utf-8') as destination:
        try:
            for line in source:
                row = json.loads(line)
                if row.get('dataset_split') != 'train':
                    raise ValueError('Training records must be labelled train')
                counts['total'] += 1
                if prompt_key(row) in validation_prompts:
                    counts['excluded'] += 1
                else:
                    destination.write(line)
                    counts['retained'] += 1
        except BaseException:
            destination.close()
            output.unlink()
            raise
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Original .jsonl.gz, or converted JSONL for exclusion')
    parser.add_argument('--output', type=Path, required=True, help='New JSONL file; keep splits separate')
    parser.add_argument('--language', default='python')
    parser.add_argument('--split', choices=['train', 'validation'], required=True)
    parser.add_argument('--exclude-validation', type=Path,
                        help='Remove converted training rows with prompts in this converted validation file')
    args = parser.parse_args()
    try:
        if args.exclude_validation:
            if args.split != 'train':
                raise ValueError('Prompt exclusion is only valid for a training split')
            counts = exclude_validation_prompts(args.input, args.exclude_validation, args.output)
        else:
            counts = convert(args.input, args.output, args.language, args.split)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f'Conversion failed: {exc}\n')
    print(json.dumps(counts, indent=2))


if __name__ == '__main__':
    main()
