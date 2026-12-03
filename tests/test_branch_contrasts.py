"""Checks aggregate branch tables against the retained focal comparisons."""

import csv
import hashlib
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from analysis.export_additional_contrasts import NumericalInputs, branch_rows, migration_rows
ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / 'results/supporting_data' / name).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


class BranchContrasts(unittest.TestCase):
    def test_metadata_hash_checked_before_parsing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = b'{"cases": []}'
            (root / 'Dataset.json').write_bytes(b'{"cases": [], "changed": true}')
            (root / 'SHA256SUMS.txt').write_text(
                hashlib.sha256(original).hexdigest() + '  Dataset.json\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'differs from manifest: Dataset.json'):
                NumericalInputs(root)

    def test_branch_fits_require_complete_unique_models_and_families(self):
        names = ['linear_0', 'linear_100000', 'quadratic_0', 'quadratic_100000',
                 'medieval_profile_0', 'medieval_profile_100000', 'medieval_joint_0', 'medieval_joint_100000']
        cases = [dict(purpose='posterior fit', analysis=name,
                      model_family='Shared-area medieval demonstration' if name.startswith('medieval_')
                      else 'Seven-family common-basis comparison') for name in names]
        for defect in ('duplicate', 'family'):
            with self.subTest(defect=defect):
                changed = [dict(case) for case in cases]
                if defect == 'duplicate':
                    changed[1] = dict(changed[0])
                else:
                    changed[0]['model_family'] = 'Shared-area medieval demonstration'
                inputs = SimpleNamespace(metadata={'cases': changed})
                with self.assertRaisesRegex(ValueError, 'eight unique retained branch-comparison fits'):
                    branch_rows(inputs, Path('.'))

    def test_earlier_fits_require_complete_unique_models(self):
        names = [f'{name}_{grid}' for name in ('baseline', 'coverage', 'quadratic',
                                             'kvarnbacken_omit', 'bobygden_omit') for grid in (0, 100000)]
        cases = [dict(purpose='posterior fit', analysis=name,
                      model_family='Earlier posthole-hearth comparison') for name in names]
        cases[1] = dict(cases[0])
        with self.assertRaisesRegex(ValueError, 'ten unique earlier posterior fits'):
            migration_rows(SimpleNamespace(metadata={'cases': cases}))

    def test_complete_comparators_and_diagnostics(self):
        for filename, reference, positive in [('late_neolithic_branch_contrasts.tsv', 'R1a_Z284', False),
                                               ('medieval_lineage_contrasts.tsv', 'R1b_U106', True)]:
            data = rows(filename)
            self.assertEqual(len(data), 28)
            models = {r['model'] for r in data}
            self.assertEqual(len(models), 4)
            for model in models:
                subset = [r for r in data if r['model'] == model]
                self.assertEqual(len(subset), 7)
                self.assertEqual(len({r['negative_category' if positive else 'positive_category'] for r in subset}), 7)
                self.assertTrue(all(r['positive_category' if positive else 'negative_category'] == reference for r in subset))
            for r in data:
                lo, hi = float(r['lower_95']), float(r['upper_95'])
                self.assertLess(lo, hi)
                self.assertTrue(math.isfinite(float(r['posterior_mean'])))
                self.assertLess(float(r['rhat']), 1.01)
                self.assertGreaterEqual(float(r['ess_bulk']), 400)
                self.assertGreaterEqual(float(r['ess_tail']), 400)
                near = abs(lo) <= 2 * float(r['mcse_lower']) or abs(hi) <= 2 * float(r['mcse_upper'])
                self.assertEqual(r['endpoint_near_zero'] == 'True', near)

    def test_early_orientation_matches_stored_reverse_contrast(self):
        common = rows('common_period_comparisons.tsv')
        for r in rows('late_neolithic_branch_contrasts.tsv'):
            if r['positive_category'] != 'R1b_U106':
                continue
            stored = next(z for z in common if z['model'] == r['model'] and z['target'] == 'Late_Neolithic__PC3__R1a_Z284_vs_R1b_U106')
            for new, old in [('posterior_mean', 'posterior_mean'), ('lower_95', 'upper_95_equal_tail'), ('upper_95', 'lower_95_equal_tail')]:
                self.assertAlmostEqual(float(r[new]), -float(stored[old]), places=10)

    def test_medieval_focal_contrast_matches_retained_posterior(self):
        summary = json.loads((ROOT / 'results/article/Medieval_posterior_summary.json').read_text(encoding='utf-8'))
        for r in rows('medieval_lineage_contrasts.tsv'):
            if r['negative_category'] != 'R1a_Z284':
                continue
            kind = 'joint' if r['model'].startswith('medieval_joint_') else 'profile'
            old = summary[r['grid_offset_m']][kind]['consensus']
            for new, prior in [('posterior_mean', 'mean'), ('lower_95', 'lower'), ('upper_95', 'upper')]:
                self.assertAlmostEqual(float(r[new]), old[prior], places=10)


if __name__ == '__main__':
    unittest.main()
