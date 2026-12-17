"""Derive integer utilities from one verified UCI archive into a fresh directory.

All source hashes and frozen-array hashes come from data/score_manifest.json.
The input archive is checked before any scores are computed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261105


def exclusive_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(data)


def dependency_versions():
    requirements = (ROOT/'tools/requirements-preprocess.txt').read_text(encoding='utf-8')
    expected = dict(line.strip().split('==') for line in requirements.splitlines()
                    if line.strip() and not line.lstrip().startswith('#'))
    actual = {name: importlib.metadata.version(name) for name in expected}
    if actual != expected:
        raise RuntimeError('Install the dependencies pinned in tools/unified.lock. '
                           f'Expected {expected}; found {actual}.')
    return actual


def load_dataset(name, path):
    import numpy as np
    import pandas as pd
    from sklearn.datasets import load_svmlight_file
    from sklearn.model_selection import train_test_split

    with zipfile.ZipFile(path) as outer:
        data = outer
        if name == 'har' and not any(s.endswith('/train/X_train.txt') for s in data.namelist()):
            nested = next(s for s in data.namelist() if s.lower().endswith('.zip'))
            data = zipfile.ZipFile(io.BytesIO(data.read(nested)))

        def member(suffix):
            return next(s for s in data.namelist() if s.endswith(suffix))

        def numeric(suffix):
            return np.loadtxt(io.BytesIO(data.read(member(suffix))))

        if name == 'room':
            filename = next(s for s in data.namelist() if s.lower().endswith('.csv'))
            frame = pd.read_csv(data.open(filename))
            dates = pd.to_datetime(frame['Date']+' '+frame['Time'], dayfirst=False)
            features = [s for s in frame if s not in ('Date', 'Time', 'Room_Occupancy_Count')]
            X = frame[features].to_numpy()
            y = frame['Room_Occupancy_Count'].to_numpy(dtype=int)
            day = dates.dt.strftime('%Y-%m-%d').to_numpy()
            train = np.flatnonzero(day == '2017-12-22')
            validation = np.flatnonzero(day == '2017-12-23')
            test = np.flatnonzero(day == '2018-01-10')
            segment = np.cumsum(np.r_[True, np.diff(dates.iloc[test].astype('int64').to_numpy()) > 90*10**9])
            uncertain = [features.index(s) for s in ('S1_Temp', 'S1_Light', 'S1_Sound')]
            protected = [i for i in range(X.shape[1]) if i not in uncertain]
        elif name == 'occupancy':
            frames = [pd.read_csv(data.open(member(s))) for s in ('datatraining.txt', 'datatest.txt', 'datatest2.txt')]
            frame = pd.concat(frames, ignore_index=True)
            features = ['Temperature', 'Humidity', 'Light', 'CO2', 'HumidityRatio']
            X = frame[features].to_numpy()
            y = frame.Occupancy.to_numpy(dtype=int)
            train = np.arange(len(frames[0]))
            validation = np.arange(len(frames[0]), len(frames[0])+len(frames[1]))
            test = np.arange(len(frames[0])+len(frames[1]), len(frame))
            dates = pd.to_datetime(frame.date)
            segment = np.cumsum(np.r_[True, np.diff(dates.iloc[test].astype('int64').to_numpy()) > 90*10**9])
            uncertain, protected = [2], [0, 1, 3, 4]
        elif name == 'gas':
            rows, labels, batches = [], [], []
            for batch in range(1, 11):
                values, targets = load_svmlight_file(io.BytesIO(data.read(member(f'batch{batch}.dat'))), n_features=128)
                rows.append(values.toarray())
                labels.extend(targets.astype(int)-1)
                batches.extend([batch]*len(targets))
            X, y, batches = np.vstack(rows), np.array(labels), np.array(batches)
            train, validation, test = np.flatnonzero(batches <= 5), np.flatnonzero(batches == 6), np.flatnonzero(batches >= 7)
            segment = batches[test]
            features = [f'feature{i+1}' for i in range(128)]
            uncertain, protected = list(range(8)), list(range(8, 128))
        elif name == 'har':
            xtrain, xtest = numeric('/train/X_train.txt'), numeric('/test/X_test.txt')
            ytrain = numeric('/train/y_train.txt').astype(int)-1
            ytest = numeric('/test/y_test.txt').astype(int)-1
            subjects = numeric('/train/subject_train.txt').astype(int)
            segment = numeric('/test/subject_test.txt').astype(int)
            features = [s.split(maxsplit=1)[1] for s in data.read(member('/features.txt')).decode().splitlines() if s.strip()]
            X, y = np.vstack((xtrain, xtest)), np.r_[ytrain, ytest]
            train, validation = np.flatnonzero(subjects % 5 != 0), np.flatnonzero(subjects % 5 == 0)
            test = np.arange(len(xtrain), len(X))
            uncertain = [i for i, s in enumerate(features) if 'Gyro' in s and 'Acc' not in s]
            protected = [i for i, s in enumerate(features) if 'Gyro' not in s]
        else:
            filename = next(s for s in data.namelist() if s.endswith('.txt'))
            values = np.loadtxt(io.BytesIO(data.read(filename)), delimiter=',')
            X, y = values[:, :4], values[:, 4].astype(int)
            train, remaining = train_test_split(np.arange(len(y)), test_size=.4, stratify=y, random_state=SEED)
            validation, test = train_test_split(remaining, test_size=.5, stratify=y[remaining], random_state=SEED)
            features = ['variance', 'skewness', 'kurtosis', 'entropy']
            protected, uncertain = [0, 1], [2, 3]
            segment = np.zeros(len(test), dtype=int)
        if data is not outer:
            data.close()
    return X, y, train, validation, test, segment, protected, uncertain, features


def derive(name, source):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y, train, validation, test, segment, protected, uncertain, features = load_dataset(name, source)
    k = int(y.max())+1
    arrays = dict(y=y[test], segment=segment)
    diagnostics = {}
    for view, columns in (('protected', protected), ('uncertain', uncertain), ('full_lr', list(range(X.shape[1])))):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000, random_state=SEED))
        model.fit(X[train][:, columns], y[train])
        if view in ('protected', 'uncertain'):
            arrays[view] = np.rint(2000*(model.predict_proba(X[test][:, columns])-1/k)).astype('int64')
        else:
            arrays[view] = model.predict(X[test][:, columns])
        diagnostics[view] = {}
        for split, indices in (('validation', validation), ('test', test)):
            predicted = model.predict(X[indices][:, columns])
            diagnostics[view][split] = dict(accuracy=float(accuracy_score(y[indices], predicted)),
                macro_f1=float(f1_score(y[indices], predicted, labels=list(range(k)), average='macro', zero_division=0)))
    model = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=1, random_state=SEED)
    model.fit(X[train], y[train])
    arrays['full_rf'] = model.predict(X[test])
    diagnostics['full_rf'] = {}
    for split, indices in (('validation', validation), ('test', test)):
        predicted = model.predict(X[indices])
        diagnostics['full_rf'][split] = dict(accuracy=float(accuracy_score(y[indices], predicted)),
            macro_f1=float(f1_score(y[indices], predicted, labels=list(range(k)), average='macro', zero_division=0)))
    metadata = dict(total=len(y), train=len(train), validation=len(validation), test=len(test), classes=k,
                    excluded=len(y)-len(train)-len(validation)-len(test),
                    protected_features=[features[i] for i in protected],
                    uncertain_features=[features[i] for i in uncertain], predictors=diagnostics)
    return arrays, dict(train=train, validation=validation, test=test), metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('room', 'occupancy', 'gas', 'har', 'banknote'), required=True)
    parser.add_argument('--raw-zip', type=Path, required=True, help='Local UCI ZIP, or download destination with --download.')
    parser.add_argument('--download', action='store_true', help='Fetch the official URL if --raw-zip does not exist.')
    parser.add_argument('--output-dir', type=Path, help='Fresh output directory; required unless --check-only.')
    parser.add_argument('--check-only', action='store_true', help='Check raw archive hash without fitting predictors.')
    parser.add_argument('--allow-regenerated', action='store_true', help='Export fresh scores even when frozen array hashes differ.')
    args = parser.parse_args()
    if not args.check_only and args.output_dir is None:
        parser.error('--output-dir is required for preprocessing')
    manifest = json.loads((ROOT/'data/score_manifest.json').read_text(encoding='utf-8'))
    reference = manifest['datasets'][args.dataset]
    if not args.raw_zip.is_file():
        if not args.download:
            parser.error('Raw ZIP is missing. Supply it locally or explicitly add --download.')
        with urllib.request.urlopen(reference['source_zip'], timeout=120) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != reference['source_archive_sha256']:
            raise ArithmeticError('Downloaded archive differs from the frozen source; nothing was written.')
        exclusive_write(args.raw_zip, data)
    raw_hash = hashlib.sha256(args.raw_zip.read_bytes()).hexdigest()
    if raw_hash != reference['source_archive_sha256']:
        raise ArithmeticError('Raw archive differs from data/score_manifest.json; preprocessing stopped.')
    if args.check_only:
        print(json.dumps(dict(dataset=args.dataset, raw_sha256=raw_hash, matched=True)))
        return 0
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError('Use an empty output directory. Existing scores and receipts are preserved.')
    # Set thread limits before importing numerical packages.
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    actual = dependency_versions()
    arrays, splits, diagnostics = derive(args.dataset, args.raw_zip)
    if args.dataset in ('room', 'occupancy', 'gas'):
        arrays = {name: arrays[name] for name in ('protected', 'uncertain', 'y', 'segment', 'full_lr', 'full_rf')}
    import numpy as np
    # Preserve the frozen .npy storage order without changing any array value.
    arrays = {name: (np.asfortranarray(value) if reference['score_array_layout'][name+'.npy'] == 'F'
                     else np.ascontiguousarray(value)) for name, value in arrays.items()}
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    encoded = stream.getvalue()
    with zipfile.ZipFile(io.BytesIO(encoded)) as archive:
        hashes = {name: hashlib.sha256(archive.read(name)).hexdigest() for name in archive.namelist()}
    expected = reference['score_array_files_sha256']
    differences = sorted(name for name in hashes.keys() | expected.keys() if hashes.get(name) != expected.get(name))
    receipt = dict(dataset=args.dataset, raw_archive_sha256=raw_hash, score_sha256=hashlib.sha256(encoded).hexdigest(),
                   score_array_files_sha256=hashes, frozen_arrays_match=not differences, differing_arrays=differences,
                   exported=not differences or args.allow_regenerated, python=platform.python_version(),
                   platform=platform.platform(), dependencies=actual, seed=SEED, score_scale=2000,
                   source_manifest_sha256=hashlib.sha256((ROOT/'data/score_manifest.json').read_bytes()).hexdigest(),
                   diagnostics=diagnostics)
    exclusive_write(args.output_dir/(args.dataset+'_rebuild.json'), (json.dumps(receipt, indent=2)+'\n').encode())
    if differences and not args.allow_regenerated:
        raise ArithmeticError('Arrays differ from the frozen reference: '+', '.join(differences)+
                              '. The receipt was saved. For fresh benchmarks rerun with --allow-regenerated in a new empty directory.')
    exclusive_write(args.output_dir/(args.dataset+'_scores.npz'), encoded)
    split_stream = io.BytesIO()
    np.savez_compressed(split_stream, **splits)
    exclusive_write(args.output_dir/(args.dataset+'_split.npz'), split_stream.getvalue())
    print(json.dumps(dict(dataset=args.dataset, exported=True, frozen_arrays_match=not differences,
                         differing_arrays=differences, output_dir=str(args.output_dir))))
    return 0


if __name__ == '__main__':
    sys.exit(main())
