"""Exports complete branch contrasts from the protected numerical dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

import numpy as np

from .draws import read_draws


def write_rows(path, rows):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)


class NumericalInputs:
    def __init__(self, path):
        self.path = Path(path)
        self.archive = zipfile.ZipFile(path) if self.path.is_file() else None
        self.hashes = dict((line.split('  ', 1)[1], line.split('  ', 1)[0])
                           for line in self.read('SHA256SUMS.txt').decode().splitlines())
        self.metadata = json.loads(self.read('Dataset.json'))

    def read(self, name):
        if not name or Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('Invalid numerical input path')
        data = self.archive.read(name) if self.archive else (self.path / name).read_bytes()
        if hasattr(self, 'hashes') and hashlib.sha256(data).hexdigest() != self.hashes[name]:
            raise ValueError(f'Numerical input differs from manifest: {name}')
        return data

    def array(self, key):
        record = self.metadata['arrays'][key]
        with np.load(io.BytesIO(self.read(record['path'])), allow_pickle=False) as data:
            value = data['value'].copy()
        if list(value.shape) != record['shape'] or value.dtype.str != record['dtype']:
            raise ValueError('Numerical array shape or type differs')
        return value

    def close(self):
        if self.archive:
            self.archive.close()


def branch_rows(inputs, scratch):
    rows, values = [], []
    names = {'linear_0', 'linear_100000', 'quadratic_0', 'quadratic_100000',
             'medieval_profile_0', 'medieval_profile_100000', 'medieval_joint_0', 'medieval_joint_100000'}
    selected = [case for case in inputs.metadata['cases'] if case['purpose'] == 'posterior fit'
                and case['analysis'] in names and case['model_family'] != 'Earlier posthole-hearth comparison']
    if (len(selected) != len(names) or {case['analysis'] for case in selected} != names
            or any(case['model_family'] != ('Shared-area medieval demonstration'
                       if case['analysis'].startswith('medieval_') else 'Seven-family common-basis comparison')
                   for case in selected)):
        raise ValueError('Expected eight unique retained branch-comparison fits')
    chain_columns = None
    for case in selected:
        medieval = case['analysis'].startswith('medieval_')
        target = 'consensus' if medieval else 'Late_Neolithic__PC3__I1_vs_R1a_Z284'
        categories = case['categories']
        vectors = inputs.array(case['contrast_vectors'])
        vector = vectors[case['contrast_names'].index(target)]
        n = len(inputs.array(case['arrays']['scales']))
        positions = np.flatnonzero(vector) % n
        if len(set(positions)) != 1:
            raise ValueError('Contrast does not identify one score')
        feature = int(positions[0])
        path = scratch / (case['id'] + '_draws.npz')
        path.write_bytes(inputs.read(case['posterior_files']['draws']))
        header, draws = read_draws(path)
        expected = ['chain', 'iteration'] + [f'beta[{p},{k}]' for k in range(1, len(categories)) for p in range(1, n + 1)]
        if header != expected or draws.shape[1] != len(expected):
            raise ValueError('Unexpected retained coefficient ordering')
        if chain_columns is None:
            chain_columns = draws[:, :2].copy()
        np.testing.assert_array_equal(chain_columns, draws[:, :2])
        chains = np.unique(draws[:, 0]); iterations = np.unique(draws[:, 1])
        np.testing.assert_array_equal(draws[:, :2], np.array([(c, i) for c in chains for i in iterations]))
        coefficients = draws[:, 2:]
        retained = list(csv.DictReader(io.StringIO(inputs.read(case['posterior_files']['contrasts']).decode())))
        reference = next(row for row in retained if row['target'] == target)
        np.testing.assert_allclose([np.mean(coefficients @ vector), *np.quantile(coefficients @ vector, [.025, .975])],
                                   [float(reference[k]) for k in ['mean', 'lower', 'upper']], rtol=0, atol=1e-10)
        slopes = np.column_stack([np.zeros(len(draws)), coefficients.reshape(len(draws), len(categories) - 1, n)[:, :, feature]])
        focal = categories.index('R1b_U106' if medieval else 'R1a_Z284')
        for category, label in enumerate(categories):
            if category == focal:
                continue
            delta = slopes[:, focal] - slopes[:, category] if medieval else slopes[:, category] - slopes[:, focal]
            rows.append(dict(model=case['analysis'], grid_offset_m=int(case['analysis'].rsplit('_', 1)[1]),
                             score='medieval_consensus' if medieval else 'Late_Neolithic_PC3',
                             positive_category=categories[focal] if medieval else label,
                             negative_category=label if medieval else categories[focal],
                             posterior_mean=float(delta.mean()), lower_95=float(np.quantile(delta, .025)),
                             upper_95=float(np.quantile(delta, .975)), probability_positive=float(np.mean(delta > 0)),
                             draws=len(draws), chains=len(chains)))
            values.append(delta)
    return rows, np.column_stack([chain_columns, *values])


def migration_rows(inputs):
    rows = []
    labels = {'baseline': 'Original baseline', 'coverage': 'Covered cohort', 'quadratic': 'Quadratic geography',
              'kvarnbacken_omit': 'Joint Kvarnbacken omission', 'bobygden_omit': 'Bobygden omission'}
    cases = [case for case in inputs.metadata['cases'] if case['purpose'] == 'posterior fit'
             and case['model_family'] == 'Earlier posthole-hearth comparison']
    names = {f'{name}_{grid}' for name in labels for grid in (0, 100000)}
    if len(cases) != len(names) or {case['analysis'] for case in cases} != names:
        raise ValueError('Expected ten unique earlier posterior fits')
    for case in cases:
        name, grid = case['analysis'].rsplit('_', 1)
        source = list(csv.DictReader(io.StringIO(inputs.read(case['posterior_files']['contrasts']).decode())))
        row = next(z for z in source if z['target'] == 'Migration__I1_vs_R1a_Z284')
        rows.append(dict(model=case['analysis'], appraisal=labels[name], grid_offset_m=int(grid),
                         contrast='I1_vs_R1a_Z284', posterior_mean=float(row['mean']),
                         lower_95=float(row['lower']), upper_95=float(row['upper']),
                         draws=case['sampling_metadata']['draws']))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True, help='Extracted numerical dataset or Numerical_inputs.zip.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rscript', default='Rscript')
    args = parser.parse_args()
    inputs = NumericalInputs(args.dataset)
    try:
        with tempfile.TemporaryDirectory(prefix='sclara_contrasts_') as temporary:
            scratch = Path(temporary)
            rows, draws = branch_rows(inputs, scratch)
            np.savetxt(scratch / 'draws.csv', draws, delimiter=',', header=','.join(['chain', 'iteration'] + [f'c{i}' for i in range(len(rows))]), comments='')
            subprocess.run([args.rscript, str(Path(__file__).with_name('contrast_diagnostics.R')),
                            str(scratch / 'draws.csv'), str(scratch / 'diagnostics.csv')], check=True)
            with (scratch / 'diagnostics.csv').open(encoding='utf-8', newline='') as stream:
                diagnostics = list(csv.DictReader(stream))
            if len(diagnostics) != len(rows):
                raise ValueError('Incomplete derived-contrast diagnostics')
            for i, (row, diagnostic) in enumerate(zip(rows, diagnostics, strict=True)):
                if diagnostic['variable'] != f'c{i}':
                    raise ValueError('Diagnostic contrast order differs')
                for key in ['rhat', 'ess_bulk', 'ess_tail', 'mcse_mean', 'mcse_lower', 'mcse_upper']:
                    row[key] = float(diagnostic[key])
                row['endpoint_near_zero'] = abs(row['lower_95']) <= 2 * row['mcse_lower'] or abs(row['upper_95']) <= 2 * row['mcse_upper']
            args.output.mkdir(parents=True, exist_ok=False)
            for medieval, filename in [(False, 'late_neolithic_branch_contrasts.tsv'), (True, 'medieval_lineage_contrasts.tsv')]:
                write_rows(args.output / filename, [r for r in rows if r['model'].startswith('medieval_') == medieval])
            write_rows(args.output / 'earlier_migration_posterior_contrasts.tsv', migration_rows(inputs))
    finally:
        inputs.close()


if __name__ == '__main__':
    main()
