"""Verify file checksums and the public benchmark using the Python standard library."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(name):
    return json.loads((ROOT / name).read_bytes())


def verify():
    entries = (ROOT / 'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    if not entries or len(entries) != len(set(row.split('  ', 1)[1] for row in entries)):
        raise ValueError('Missing manifest or duplicate file entries')
    for line in entries:
        expected, relative = line.split('  ', 1)
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file() or sha256(path) != expected:
            raise ValueError(f'Missing or changed file {relative}')

    scope = read('data/distribution_scope.json')
    template = read('experiments/protocol.json')
    full = read('experiments/protocol_full.json')
    frozen = read('data/frozen/protocol.json')
    archive = ROOT / 'data/frozen/models.jsonl.gz'
    if sha256(archive) != frozen['model_archive_sha256'] or sha256(archive) != scope['public_models_sha256']:
        raise ValueError('Model archive checksum mismatch')
    if not (sha256(ROOT / 'experiments/protocol.json') == scope['public_protocol_sha256']
            == frozen['reconstruction']['template_sha256']):
        raise ValueError('Public template checksum mismatch')
    if sha256(ROOT / scope['full_protocol_path']) != scope['full_protocol_sha256']:
        raise ValueError('Full protocol checksum mismatch')
    if sha256(ROOT / scope['gas_protocol_path']) != scope['gas_protocol_sha256']:
        raise ValueError('Gas protocol checksum mismatch')
    if Counter(c['panel'] for c in full['cases']) != scope['full_panel_counts']:
        raise ValueError('Full panel counts differ')
    cases = frozen['cases']
    full_by_id = {c['id']: c for c in full['cases']}
    if cases != template['cases'] or len(full_by_id) != scope['full_local_configurations']:
        raise ValueError('Protocol case lists differ')
    if Counter(c['panel'] for c in cases) != scope['public_panel_counts']:
        raise ValueError('Unexpected panel counts')
    allowed = set(scope['public_datasets'])
    for case in cases:
        if 'name' in case and case['name'] not in allowed:
            raise ValueError(f"Unexpected dataset in {case['id']}")
        if case != full_by_id[case['id']]:
            raise ValueError(f"Full protocol differs for {case['id']}")
    pending = {c['id']: c['sha256'] for c in cases}
    if len(pending) != len(cases) or len(pending) != scope['public_configurations']:
        raise ValueError('Invalid public case count')
    with gzip.open(archive, 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            canonical = json.dumps(row['payload'], sort_keys=True, separators=(',', ':')).encode()
            if hashlib.sha256(canonical).hexdigest() != pending.pop(row['id'], None):
                raise ValueError(f"Unexpected or changed model {row['id']}")
    if pending:
        raise ValueError(f'Missing models {sorted(pending)}')
    print(f"Verified {len(entries)} file checksums and {len(cases)} models "
          f"across {len(scope['public_panel_counts'])} panels.")


if __name__ == '__main__':
    verify()
