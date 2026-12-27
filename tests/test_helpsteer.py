import gzip
import json
import tempfile
import unittest
from pathlib import Path

from swe_pilot.helpsteer import convert, exclude_validation_prompts


class HelpSteerTests(unittest.TestCase):
    def test_preference_direction_ties_and_language(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / 'input.jsonl.gz', root / 'output.jsonl'
            base = {'domain': 'code', 'language': 'python', 'context': [{'role': 'user', 'content': 'task'}],
                    'response1': 'first', 'response2': 'second'}
            rows = [{**base, 'overall_preference': -2}, {**base, 'overall_preference': 1},
                    {**base, 'overall_preference': 0}, {**base, 'language': 'java', 'overall_preference': 1}]
            with gzip.open(source, 'wt') as stream:
                for row in rows:
                    stream.write(json.dumps(row) + '\n')
            counts = convert(source, output, split='validation')
            converted = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(counts['converted'], 2)
            self.assertEqual(counts['ties'], 1)
            self.assertEqual(converted[0]['chosen'][0]['content'], 'first')
            self.assertEqual(converted[1]['chosen'][0]['content'], 'second')
            self.assertEqual(converted[0]['dataset_split'], 'validation')

    def test_excludes_training_rows_with_validation_prompts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, validation, output = root / 'train', root / 'validation', root / 'filtered'
            train.write_text('\n'.join(json.dumps({'prompt': p, 'dataset_split': 'train'}) for p in ('shared', 'unique')) + '\n')
            validation.write_text(json.dumps({'prompt': 'shared', 'dataset_split': 'validation'}) + '\n')
            counts = exclude_validation_prompts(train, validation, output)
            self.assertEqual(counts['excluded'], 1)
            self.assertEqual(json.loads(output.read_text())['prompt'], 'unique')


if __name__ == '__main__':
    unittest.main()
