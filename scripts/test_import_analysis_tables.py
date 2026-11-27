"""Tests for the optional CSV/ZIP -> generic analysis result importer."""
from __future__ import annotations
import io
import tempfile
import unittest
import zipfile
from pathlib import Path

from import_analysis_tables import make_payload


class TestCsvTableImport(unittest.TestCase):
    def test_generic_csv_zip_structure_and_types(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'tables.zip'
            with zipfile.ZipFile(path, 'w') as z:
                z.writestr('feature_scores.csv', 'feature,score,ok,label\n0,0.12,true,CM\n1,0.14,false,SPAHM+CM\n')
                z.writestr('grouped.csv', 'descriptor,gaussian,gcmi\nA,0.4,0.3\nB,0.2,0.1\n')
            result = make_payload(path, title='Test import', dataset_id='test', replace_label=('CM', 'ID'))
            self.assertEqual(len(result['tables']), 2)
            scores = next(t for t in result['tables'] if t['id'] == 'feature_scores')
            self.assertEqual([c['type'] for c in scores['columns']], ['integer', 'number', 'boolean', 'string'])
            self.assertEqual(scores['rows'], [[0, 0.12, True, 'ID'], [1, 0.14, False, 'SPAHM+ID']])
            self.assertEqual(result['source']['datasetId'], 'test')

    def test_rejects_duplicate_headers(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'bad.csv'
            p.write_text('a,a\n1,2\n')
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                make_payload(Path(tmp), title='Bad CSV')


if __name__ == '__main__':
    unittest.main()
