"""Verify frozen score inputs without importing NumPy or a solver."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def fingerprint(path):
    data = path.read_bytes()
    with zipfile.ZipFile(path) as archive:
        arrays = {name: hashlib.sha256(archive.read(name)).hexdigest()
                  for name in archive.namelist()}
    return hashlib.sha256(data).hexdigest(), arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('room', 'occupancy', 'gas', 'har', 'banknote'))
    parser.add_argument('--score-file', type=Path, help='Explicit local score file; requires --dataset.')
    parser.add_argument('--arrays-only', action='store_true', help='Accept a different ZIP encoding when all frozen .npy members match.')
    args = parser.parse_args()
    if args.score_file and not args.dataset:
        parser.error('--score-file requires --dataset')
    manifest = json.loads((ROOT/'data/score_manifest.json').read_text(encoding='utf-8'))
    names = [args.dataset] if args.dataset else [name for name, item in manifest['datasets'].items() if item['included']]
    results = []
    for name in names:
        entry = manifest['datasets'][name]
        if args.score_file is None and not entry['score_path']:
            parser.error(f"Dataset '{name}' is excluded from the public package. Supply --score-file for an authorized local copy.")
        path = args.score_file or ROOT/entry['score_path']
        archive_hash, arrays = fingerprint(path)
        expected = entry['score_array_files_sha256']
        differences = sorted(key for key in arrays.keys() | expected.keys() if arrays.get(key) != expected.get(key))
        result = dict(dataset=name, archive_match=archive_hash == entry['score_sha256'],
                      arrays_match=not differences, differing_arrays=differences,
                      score_sha256=archive_hash, score_array_files_sha256=arrays)
        if entry.get('split_path') and args.score_file is None:
            result['split_match'] = hashlib.sha256((ROOT/entry['split_path']).read_bytes()).hexdigest() == entry['split_sha256']
        results.append(result)
    print(json.dumps(results, indent=2))
    return 0 if all((item['archive_match'] or args.arrays_only) and item['arrays_match']
                    and item.get('split_match', True) for item in results) else 1


if __name__ == '__main__':
    sys.exit(main())
