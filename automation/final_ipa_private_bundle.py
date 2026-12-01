"""Verify the complete private sixth scorer and run its registered G1 evaluator."""
from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import zipfile


ARCHIVE_SIZE = 39_168_029
ARCHIVE_SHA = 'ce55690da90a333993a890f99187647ed6aa1d0506654fcde59d737f2967d904'
INDEX_SHA = 'bfe2f41daff6009b99f668b0d75445326aa6afdb65eae9b4e632c1de6944a7bb'
MODEL_SHA = 'd08d64c5a6d0e3387c113e6f97b4a1eb026d6e5f52bbb7d6c2fb4824ed8acdc5'
PROTOCOL_SHA = 'fbedccc036bf766149c6802881bfb82ad119132d8edb9b9ee83ab6f8bf76f8a1'
REGISTRATION_SHA = 'ee2d7b77f87894ea994ee12c95669f69a366b4c2c955278f86e64e34c38b5a05'
INDEX = 'SHA256SUMS.json'
ROLES = ('scorer_calibration', 'scorer_blind')


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def materialize(names, read_member, destination):
    """Copy only the exact enrolled byte strings into a fresh execution directory."""
    index_data = read_member(INDEX)
    require(digest(index_data) == INDEX_SHA, 'unexpected private package inventory')
    files = json.loads(index_data)
    require(len(files) == 127 and len(names) == 128 and set(names) == set(files) | {INDEX},
            'private package membership differs from the frozen inventory')
    require(files['MODEL.json'] == MODEL_SHA and files['protocol.json'] == PROTOCOL_SHA,
            'scorer model and G1 protocol identities differ')
    (destination / INDEX).write_bytes(index_data)
    for name, expected in files.items():
        # The index itself has a fixed independent hash. Keep nested writes inside the new directory.
        member = Path(name)
        require(not member.is_absolute() and '..' not in member.parts and member.as_posix() == name,
                'invalid private archive member path')
        data = read_member(name)
        require(digest(data) == expected, 'private package file hash mismatch: ' + name)
        path = destination / member
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def unpack(bundle, destination):
    if bundle.is_dir():
        names = []
        for path in bundle.rglob('*'):
            require(not path.is_symlink(), 'symbolic links are not valid extracted package members')
            if not path.is_dir():
                require(path.is_file(), 'nonregular extracted package member')
                names.append(path.relative_to(bundle).as_posix())
        materialize(names, lambda name: (bundle / name).read_bytes(), destination)
        return
    require(bundle.is_file() and bundle.stat().st_size == ARCHIVE_SIZE,
            'original private scorer ZIP or exact extracted directory required')
    raw = bundle.read_bytes()
    require(digest(raw) == ARCHIVE_SHA, 'private scorer ZIP hash mismatch')
    with zipfile.ZipFile(BytesIO(raw)) as archive:
        materialize(archive.namelist(), archive.read, destination)


def pinned_file(path, pin, field):
    require(type(pin) is str and re.fullmatch('[0-9a-f]{64}', pin) and path.is_file(),
            'missing file or SHA-256 for ' + field)
    require(digest(path.read_bytes()) == pin, field + ' hash mismatch')


def evaluator_arguments(args):
    required = ('study', 'registration', 'prefix', 'history', 'challenge', 'output',
                'registration_sha', 'predictions_sha', 'role', 'native_runtime')
    require(all(getattr(args, name) is not None for name in required),
            'G1 requires the study, trusted native runtime, role, source pins, exposure files and output')
    require(args.registration_sha == REGISTRATION_SHA, 'requires the public sixth source registration')
    pinned_file(args.registration, REGISTRATION_SHA, 'sixth source registration')
    roles = ROLES if args.role == 'scorer_blind' else ROLES[:1]
    require(args.native_runtime.is_dir() and (args.native_runtime / 'phoneme/bin/python').is_file(),
            'supply the recovered trusted native runtime directory')
    for role in roles:
        stage = args.study / role
        require((stage / 'runtime').is_dir() and args.native_runtime.samefile(stage / 'runtime'),
                'stage runtime must resolve to the explicitly trusted native runtime')
        for relative in ('design.json', 'controls/blind/manifest.json', 'composite/anonymous.json',
                         'composite/open-phones.json', 'composite/middle/sealed.json',
                         *(f'observations/{provider}/sealed.json' for provider in ('qwen','parakeet','phoneme','whisper'))):
            require((stage / relative).is_file(), 'missing registered stage evidence: ' + role + '/' + relative)
    pinned_file(args.study/args.role/'composite/anonymous.json', args.predictions_sha, 'anonymous scores')
    if args.role == 'scorer_blind':
        pinned_file(args.study/ROLES[0]/'assessment/THRESHOLDS.json', args.calibration_lock_sha,
                    'published sixth calibration lock')
    else:
        require(args.calibration_lock_sha is None, 'calibration must precede any blind cut')
    for path in (args.prefix, args.history, args.challenge):
        require(path.is_file(), 'missing registered exposure input: ' + str(path))
    command = []
    for key in ('study','registration','prefix','history','challenge','output'):
        command.extend(('--' + key, str(getattr(args,key).resolve())))
    command.extend(('--registration-sha',args.registration_sha,'--predictions-sha',args.predictions_sha,'--role',args.role))
    if args.calibration_lock_sha:
        command.extend(('--calibration-lock-sha',args.calibration_lock_sha))
    return command


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True, help='Pinned private ZIP or exact extracted directory')
    parser.add_argument('--verify-bundle', action='store_true', help='Check package integrity only')
    parser.add_argument('--native-runtime', type=Path, help='Trusted recovered observer runtime, shared by the enrolled stages')
    parser.add_argument('--role', choices=ROLES)
    for name in ('study','registration','prefix','history','challenge','output'):
        parser.add_argument('--' + name, type=Path)
    for name in ('registration-sha','predictions-sha','calibration-lock-sha'):
        parser.add_argument('--' + name)
    args = parser.parse_args(argv)
    try:
        require(__debug__ and not os.environ.get('PYTHONOPTIMIZE'), 'run with Python assertion checks enabled')
        with tempfile.TemporaryDirectory(prefix='kws-g1-sixth-') as directory:
            verified = Path(directory)
            unpack(args.bundle, verified)
            if args.verify_bundle:
                require(all(value is None for name, value in vars(args).items() if name not in ('bundle','verify_bundle')),
                        'package verification and stage evaluation are separate operations')
                print(json.dumps(dict(status='bundle_verified', checked_payloads=127, model_sha256=MODEL_SHA,
                                      protocol_sha256=PROTOCOL_SHA, qualification_evaluated=False)))
                return 0
            command = evaluator_arguments(args)
            env = {key: value for key,value in os.environ.items() if not key.startswith('PYTHON')}
            env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
            result = subprocess.run([sys.executable, '-IB', str(verified/'g1.py'), *command],
                                    cwd=verified, env=env, check=False)
            return result.returncode
    except (KeyError, OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.exit(2, f'composite-ipa: {exc}\n')
