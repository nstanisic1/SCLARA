"""Canonical and explicitly supplied measurement directories."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from analysis.check_medieval_measurements import prepare


class MeasurementDirectories(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        (self.root / 'analysis').mkdir()
        self.names = ['oven_unspecified', 'well', 'posthole', 'tar_kiln', 'charcoal_pit', 'charcoal_platform']
        self.coefficients = [np.array([1., 1., 1., -1., .2, .3]), np.array([.8, 1.2, .9, -.9, .1, .2])]
        axes = []
        for kernel, coefficient in zip(['exponential', 'gaussian'], self.coefficients):
            axes.append(dict(period='Medieval', feature_ids=self.names, structure=[1., 1., 1., -1., .1, .2], kernel=kernel, axis_id=kernel, transform=dict(center=[0.] * 6, sd=[1.] * 6, balance=[1.] * 6, coefficient=coefficient.tolist())))
        source = dict(later=dict(periods=[['Medieval', 1050, 1520]], axes=axes, design=dict(categories=['R1a_Z284', 'R1b_U106'])))
        (self.root / 'analysis/specification.json').write_text(json.dumps(source), encoding='utf-8')
        self.working = self.root / 'working.json'
        self.working.write_text(json.dumps(dict(focal_profile=dict(positive_indicators=self.names[:3], negative_indicator='tar_kiln'), focal_lineages=['R1b_U106', 'R1a_Z284'])), encoding='utf-8')
        self.write_measurements(self.root / 'measurements', 8)
        self.write_measurements(self.root / 'alternative', 7)

    def write_measurements(self, folder, count):
        folder.mkdir()
        generator = np.random.default_rng(count)
        first = generator.uniform(-.4, .4, (count, 6))
        second = generator.uniform(-.4, .4, (count, 6))
        scores = np.column_stack([first @ self.coefficients[0], second @ self.coefficients[1]])
        np.savez(folder / 'later_0km.npz', exponential_relative=first, exponential_opportunity=np.ones_like(first), gaussian_relative=second, scores=scores)
        np.savez(folder / 'later_cohort.npz', counts=np.ones(count, dtype=int), local_index=np.arange(count), category=np.arange(count) % 2, blocks=np.array([f'family{i}' for i in range(count)]))
        np.savez(folder / 'common_cohort.npz', xy=np.column_stack([np.linspace(300000, 400000, count), np.linspace(6200000, 6300000, count)]))
        (folder / 'later_support.json').write_text(json.dumps(dict(support=[])), encoding='utf-8')

    def test_canonical_measurements_are_used_by_default(self):
        implicit, first = prepare(self.root, self.working)
        explicit, second = prepare(self.root, self.working, self.root / 'measurements')
        self.assertEqual(implicit, explicit)
        self.assertEqual(first['counts'].size, 8)
        for key in ['direct', 'consensus', 'charcoal', 'counts', 'xy']:
            np.testing.assert_array_equal(first[key], second[key])

    def test_explicit_directory_takes_precedence(self):
        audit, data = prepare(self.root, self.working, self.root / 'alternative')
        self.assertEqual(audit['units'], 7)
        self.assertEqual(data['counts'].size, 7)
        expected = hashlib.sha256((self.root / 'alternative/later_0km.npz').read_bytes()).hexdigest()
        self.assertEqual(audit['inputs']['measurements'], expected)


if __name__ == '__main__':
    unittest.main()