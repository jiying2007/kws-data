"""Score anonymous PCM with C strict, the held-engine prefix classifier and the target veto."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import wave

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'core'))
import cstrict
from components import local_support, observable, prefix

CHECKPOINT = '1e711cc24c109f30586d9617386e86e4bf8effa71e4cf2280c189bc8b7ad75b0'
SCHEMA = 'kws-sixth-anonymous-v1'
CALIBRATION = 'kws-sixth-calibration-v1'
KERNEL_ROWS = 120


def digest(data):
    return sha256(data).hexdigest()


def checked_json(path, expected=None):
    raw = path.read_bytes()
    found = digest(raw)
    if expected and found != expected:
        raise ValueError(f'JSON SHA-256 mismatch in {path.name}')
    return json.loads(raw), found


def write(path, obj):
    payload = (json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                          separators=(',', ':')) + '\n').encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(payload)
        temp = Path(stream.name)
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def model_hash():
    record, sha = checked_json(ROOT / 'MODEL.json')
    for filename, wanted in record['files'].items():
        if cstrict.sha(ROOT / filename) != wanted:
            raise ValueError('model asset digest mismatch: ' + filename)
    return sha


def seal_map(path, wanted, output_key):
    if path is None:
        if wanted:
            raise ValueError('expected digest requires a seal file')
        return {}, None
    seal, found = checked_json(path, wanted)
    rows = seal['rows']
    pins = {}
    for row in rows:
        key = row.get('input', row.get('pcm'))
        if key in pins or not re.fullmatch(r'[0-9a-f]{64}', key or ''):
            raise ValueError('duplicate or malformed input in ' + path.name)
        if not re.fullmatch(r'[0-9a-f]{64}', row[output_key]):
            raise ValueError('malformed output digest in ' + path.name)
        pins[key] = row
    return pins, found


def validate_manifest(manifest):
    rows = manifest['rows']
    if (manifest.get('sample_rate', 16000) != 16000 or not rows
            or len({r['id'] for r in rows}) != len(rows)
            or len({r['pcm_sha256'] for r in rows}) != len(rows)):
        raise ValueError('expected nonempty anonymous manifest with distinct identifiers and input PCM')
    for row in rows:
        if not re.fullmatch(r'[A-Za-z0-9_-]+', row['id']):
            raise ValueError('unsafe row identifier')
        if not re.fullmatch(r'[0-9a-f]{64}', row['pcm_sha256']):
            raise ValueError('malformed PCM digest')
        if not re.fullmatch(r'[0-9a-f]{64}', row['wav_sha256']):
            raise ValueError('malformed WAV digest')
        if type(row['samples']) is not int or row['samples'] < 400:
            raise ValueError('invalid sample count')
    return rows


def unpack_row(task):
    row, wav_dir, emission_dir, by_pcm, middle_dir, native_pin, middle_pin, grammar = task
    ident, pcm = row['id'], row['pcm_sha256']
    wav_data = (wav_dir / (ident + '.wav')).read_bytes()
    wav_hash = digest(wav_data)
    if wav_hash != row['wav_sha256']:
        raise ValueError('WAV hash mismatch: ' + ident)
    with wave.open(BytesIO(wav_data), 'rb') as reader:
        if (reader.getframerate(), reader.getnchannels(), reader.getsampwidth(), reader.getnframes()) != (16000, 1, 2, row['samples']):
            raise ValueError('WAV format or sample count mismatch: ' + ident)
        raw = reader.readframes(reader.getnframes())
    if digest(raw) != pcm or len(raw) != 2 * row['samples']:
        raise ValueError('PCM mismatch: ' + ident)
    frames = 1 + (row['samples'] - 400) // 320
    base = emission_dir / ((pcm if by_pcm else ident) + '.f32')
    logits = base.read_bytes()
    zhash = digest(logits)
    if len(logits) != frames * 392 * 4:
        raise ValueError('wrong native frame geometry: ' + ident)
    if native_pin is not None and (native_pin['output'] != zhash or native_pin.get('frames', frames) != frames):
        raise ValueError('native seal mismatch: ' + ident)
    capture = base.with_suffix('.capture.json')
    capture_sha = None
    if capture.exists():
        rec, capture_sha = checked_json(capture)
        if rec['input'] != pcm or rec['logits_sha256'] != zhash:
            raise ValueError('per-row native capture mismatch: ' + ident)
    if native_pin is None and capture_sha is None:
        raise ValueError('native seal or per-row native capture required: ' + ident)
    stored = (middle_dir / (pcm + '.f16')).read_bytes()
    middle_sha = digest(stored)
    if (middle_pin['sha256'] != middle_sha or middle_pin.get('frames', frames) != frames
            or len(stored) != frames * 2 * 96 * 2):
        raise ValueError('middle receipt or frame geometry mismatch: ' + ident)
    z = np.frombuffer(logits, '<f4').reshape(frames, 392)
    h = np.frombuffer(stored, '<f2').reshape(frames, 2, 96)
    if not np.isfinite(h).all():
        raise ValueError('nonfinite middle features: ' + ident)
    core = cstrict.measure(raw, z, grammar)
    result = dict(id=ident, pcm_sha256=pcm, wav_sha256=wav_hash, samples=row['samples'], frames=frames,
                  logits_sha256=zhash, middle_sha256=middle_sha, native_capture_sha256=capture_sha,
                  winner=core['winner'], margin=core['margin'], open_id=core['open_id'],
                  core_eligible=core['eligible'], core_r3_decision=core['r3_decision'])
    return result, prefix.signals(raw, z), observable.regions(raw, z, h)


def threshold_table(path, expected, scorer_sha):
    if path is None:
        return checked_json(ROOT / 'core/weights/r3-cuts.json', expected)
    obj, found = checked_json(path, expected)
    if obj['schema'] != CALIBRATION or obj['scorer'] != scorer_sha:
        raise ValueError('thresholds were calibrated with another scorer')
    thresholds = obj['thresholds']
    if not isinstance(thresholds, dict) or set(thresholds) != set(cstrict.NAMES):
        raise ValueError('calibration did not supply a usable eight-name threshold table')
    if any(type(x) not in (int, float) or not math.isfinite(x) or x not in cstrict.GRID for x in thresholds.values()):
        raise ValueError('threshold outside registered per-name grid')
    return thresholds, found


def combine(scores, cuts, references, coefficients, threshold, weights, graph):
    rows, prefix_vectors, middle_vectors = zip(*scores)
    # The frozen development evaluation used 120-row BLAS kernels. Preserve their order of
    # operations for a singleton or final short block. Each score depends only on its own row.
    prefix_batch = np.zeros((KERNEL_ROWS, *prefix_vectors[0].shape), dtype=np.float32)
    middle_batch = np.zeros((KERNEL_ROWS, *middle_vectors[0].shape), dtype=np.float32)
    prefix_batch[:len(rows)] = prefix_vectors
    middle_batch[:len(rows)] = middle_vectors
    belief = prefix.evaluate(prefix_batch, references, coefficients)
    support = local_support.infer(middle_batch, weights, graph)
    fixed_cuts = cstrict.components().cuts
    for idx, row in enumerate(rows):
        permitted = {name: bool(bits[idx]) for name, bits in support.items()}
        prefix_pass = bool(belief[idx] >= threshold)
        target_pass = permitted.get(row['winner'], True)
        before = row['core_r3_decision']
        row.update(prefix_score=float(belief[idx]), prefix_pass=prefix_pass, target_support=permitted,
                   after_target_veto=before if permitted.get(before, True) else 'UNKNOWN',
                   eligible=bool(row['core_eligible'] and prefix_pass and target_pass))
        row['r3_decision'] = cstrict.decide(row, fixed_cuts)
        row['decision'] = cstrict.decide(row, cuts)
        row['g1_decision'] = 'OTHER' if row['open_id'] else row['decision']
    return rows


def score(args):
    scorer_sha = model_hash()
    manifest, manifest_sha = checked_json(args.manifest, args.manifest_sha)
    rows = validate_manifest(manifest)
    grammar, grammar_sha = checked_json(args.open_phones, args.open_phones_sha)
    native, native_sha = seal_map(args.observer_seal, args.observer_seal_sha, 'output')
    middle, middle_sha = seal_map(args.middle_seal, args.middle_seal_sha, 'sha256')
    cuts, cuts_sha = threshold_table(args.thresholds, args.thresholds_sha, scorer_sha)
    lock_path = args.native_lock or (args.emissions / 'model-lock.json')
    observed_lock = None
    if args.native_lock or lock_path.exists():
        _, observed_lock = checked_json(lock_path, CHECKPOINT)
    if args.workers < 1:
        raise ValueError('workers must be positive')
    tasks = [(r, args.audio_dir, args.emissions, args.emission_names == 'pcm', args.middle,
              native[r['pcm_sha256']] if args.observer_seal else None, middle[r['pcm_sha256']], grammar)
             for r in rows]
    component_dir = ROOT / 'components'
    with np.load(component_dir / 'prefix-weights.npz', allow_pickle=False) as p:
        refs = prefix.normalize(p['exemplars'].astype('float32'))
        coeff = p['coefficients']
    threshold = checked_json(component_dir / 'prefix-lock.json')[0]['threshold']
    graph = checked_json(component_dir / 'local-graph.json')[0]
    with np.load(component_dir / 'local-weights.npz', allow_pickle=False) as p:
        weights = dict(p)
    result = []
    with ProcessPoolExecutor(args.workers) if args.workers > 1 else nullcontext() as executor:
        for start in range(0, len(tasks), KERNEL_ROWS):
            group = tasks[start:start+KERNEL_ROWS]
            observed = executor.map(unpack_row, group, chunksize=2) if executor else map(unpack_row, group)
            result.extend(combine(list(observed), cuts, refs, coeff, threshold, weights, graph))
    write(args.output, dict(schema=SCHEMA, model_manifest_sha256=scorer_sha, manifest_sha256=manifest_sha,
          observer_seal_sha256=native_sha, middle_seal_sha256=middle_sha, common_open_sha256=grammar_sha,
          expected_native_initialization_sha256=CHECKPOINT, observed_native_lock_sha256=observed_lock,
          middle_encoder_files_sha256=cstrict.sha(component_dir / 'encoder-files.json'),
          thresholds_sha256=cuts_sha, threshold_source='calibration' if args.thresholds else 'development-R3',
          n=len(result), rows=result))


def calibrate(args):
    measurements, score_sha = checked_json(args.scores, args.scores_sha)
    labels, labels_sha = checked_json(args.labels, args.labels_sha)
    scorer_sha = model_hash()
    if measurements['schema'] != SCHEMA or measurements['model_manifest_sha256'] != scorer_sha:
        raise ValueError('input was not measured with this release')
    labels = labels['rows'] if isinstance(labels, dict) else labels
    index = {r['id']: r for r in labels}
    observed = measurements['rows']
    if (not observed or len(observed) != measurements['n'] or len(index) != len(labels)
            or len(index) != len(observed) or set(index) != {r['id'] for r in observed}):
        raise ValueError('unique labels must match the complete set of scored identifiers')
    labelled = []
    for m in observed:
        r = index[m['id']]
        if 'pcm_sha256' in r and r['pcm_sha256'] != m['pcm_sha256']:
            raise ValueError('label PCM digest mismatch: ' + r['id'])
        if not isinstance(r['condition_id'], str) or not r['condition_id'] or not isinstance(r['engine'], str) or not r['engine']:
            raise ValueError('condition_id and engine are required for labelled calibration')
        labelled.append(r)
    cuts, summary = cstrict.fit(labelled, observed)
    write(args.output, dict(schema=CALIBRATION, scorer=scorer_sha, measurements_sha256=score_sha,
          manifest_sha256=measurements['manifest_sha256'], labels_sha256=labels_sha,
          thresholds=cuts, summary=summary, n=len(observed)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest='command', required=True)
    s = cmds.add_parser('score')
    for name in ('manifest', 'audio-dir', 'emissions', 'middle', 'middle-seal', 'open-phones', 'output'):
        s.add_argument('--'+name, type=Path, required=True)
    for name in ('thresholds', 'observer-seal', 'native-lock'):
        s.add_argument('--'+name, type=Path)
    for name in ('manifest-sha', 'observer-seal-sha', 'middle-seal-sha', 'open-phones-sha', 'thresholds-sha'):
        s.add_argument('--'+name)
    s.add_argument('--emission-names', choices=['pcm', 'id'], default='pcm')
    s.add_argument('--workers', type=int, default=1)
    s.set_defaults(run=score)
    c = cmds.add_parser('calibrate')
    for name in ('scores', 'labels', 'output'):
        c.add_argument('--'+name, type=Path, required=True)
    c.add_argument('--scores-sha')
    c.add_argument('--labels-sha')
    c.set_defaults(run=calibrate)
    a = parser.parse_args()
    a.run(a)


if __name__ == '__main__':
    main()
