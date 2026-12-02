"""Independent silent review of the source repair, histories, and frozen G1 policy.

Only source compilation, actual stored embedding reads, hashes and deterministic
bookkeeping are executed. No acoustic model inference or synthesis is called.
"""
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import List, Tuple
from collections import Counter
import argparse
import ast
import ctypes
import hashlib
import itertools
import json
import os
import re
import subprocess
import sys
import numpy as np
import onnx
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
FORMAL = ROOT / 'work15/formal'
NEXT = FORMAL / 'seven/source/next'
READY = NEXT / 'ready16'
ORIGINAL = ROOT / 'work15/recovered/software/KWS-R13-Formal-G1-Intake/formal13'
NEW = FORMAL / 'formal16'
INTAKE_OLD = ORIGINAL.parent / 'intake13'
INTAKE_NEW = FORMAL / 'intake16'
SCORER = ROOT / 'work15/acoustic/scorer13'
COMMIT = '26f6883110181f1dbfe95c70a7c7dbaf4de5f42a'
MODEL = '06596f472ade5eef9527e7335558fe9d3116b435e873b136fd103997d3e7e916'
OLD_PROTOCOL = '991cc5da7c4b7de78548b02137ddd26513f9bab029bf27ff672da0f8fbfa7cac'
ALLOWED_PROTOCOL_KEYS = {'source_implementation_sha256', 'source_asset_sha256', 'future_parent_roster'}
GRID = (-100, -6, -4, -3, -2, -1, -.5, 0, .5, 1, 1.5, 2, 3, 4, 5, 6, 8, 12, 20, 1000000)


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(value):
    return hashlib.sha256(value).hexdigest()


def upstream(path):
    return subprocess.check_output(['git', '-C', str(NEXT/'amphion'), 'show', COMMIT+':'+path])


def selected_ast(blob, wanted):
    nodes = [n for n in ast.parse(blob).body
             if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in wanted]
    assert {n.name for n in nodes} == set(wanted)
    return ast.Module(body=nodes, type_ignores=[])


def run(final_protocol):
    torch.set_num_threads(1)
    sys.path.insert(0, str(READY))
    import native
    import source
    source_before = {n: sha(READY/n) for n in ('source.py', 'native.py', 'lexicon.json')}
    assert source_before['lexicon.json'] == sha(NEXT/'ready/lexicon.json')
    official_paths = ['text/symbol_table.py', 'text/text_token_collation.py',
                      'text/g2p_module.py', 'utils/data_utils.py',
                      'models/tts/vits/vits_inference.py', 'processors/phone_extractor.py']
    blobs = {p: upstream(p) for p in official_paths}
    # phone_extractor is a git-blob reference only: the explicit-phone source
    # intentionally never loads or executes a grapheme-to-phone extractor.
    assert all(digest(blobs[p]) == sha(NEXT/'amphion'/p) for p in official_paths[:-1])
    symbol_module = ModuleType('independent_source16_symbol_table')
    sys.modules[symbol_module.__name__] = symbol_module
    exec(compile(blobs['text/symbol_table.py'], 'upstream/text/symbol_table.py', 'exec'), symbol_module.__dict__)
    space = {'Path': Path, 'List': List, 'Tuple': Tuple, 'os': os, 'np': np,
             'torch': torch, 're': re, 'SymbolTable': symbol_module.SymbolTable}
    exec(compile(selected_ast(blobs['text/text_token_collation.py'],
                             ['TextTokenCollator', 'get_text_token_collater', 'phoneIDCollation']),
                 'upstream/text/text_token_collation.py', 'exec'), space)
    exec(compile(selected_ast(blobs['utils/data_utils.py'], ['intersperse']),
                 'upstream/utils/data_utils.py', 'exec'), space)
    config = SimpleNamespace(preprocess=SimpleNamespace(phone_extractor='espeak'))
    collator = space['phoneIDCollation'](config, symbols_dict_file=str(NEXT/'amphion-symbols.dict'))
    official_tokens = collator.text_token_colloator.idx2token
    assert official_tokens[:3] == ['<pad>', '<bos>', '<eos>']
    assert native.amphion_model_symbols() == official_tokens
    symbols = symbol_module.SymbolTable.from_file(str(NEXT/'amphion-symbols.dict')).symbols
    assert len(symbols) == 83 and len(official_tokens) == 86
    sequences = [[symbol] for symbol in symbols] + [symbols, list(reversed(symbols)), []]
    for seq in sequences:
        actual = native.amphion_ids(seq)
        expected = space['intersperse'](collator.get_phone_id_sequence(config, seq), 0)
        assert actual == expected
        assert actual[::2] == [0]*len(actual[::2]) and actual[1] == 1 and actual[-2] == 2
    try:
        native.amphion_ids(['unregistered_token'])
    except KeyError:
        pass
    else:
        raise AssertionError('unknown native token accepted')
    g2p_class = next(n for n in ast.parse(blobs['text/g2p_module.py']).body
                     if isinstance(n, ast.ClassDef) and n.name == 'G2PModule')
    to_list = next(n for n in g2p_class.body if isinstance(n, ast.FunctionDef) and n.name == 'to_list')
    exec(compile(ast.Module(body=[to_list], type_ignores=[]), 'upstream/G2PModule.to_list', 'exec'), space)
    separator = SimpleNamespace(separator=SimpleNamespace(word='_', phone='|', syllable='-'))
    lex = read(READY/'lexicon.json')
    normalize = lambda s: s.replace('ˈ', '').replace('ˌ', '').replace('ɹ', 'r').replace('ɡ', 'g')
    programs = []
    for role in (source.CAL, source.BLIND):
        for name, cell in source.cells_for(lex, role).items():
            req = native.compile_request(native.A, cell, None)
            tokens = req['tokens']
            groups = [list(g) for present, g in itertools.groupby(tokens, lambda t: t != '_') if present]
            assert [normalize(''.join(g)) for g in groups] == [normalize(w) for w in cell['piper'].split()]
            assert [t for t in tokens if t != '_'] == cell['amphion']
            explicit = '_'.join('|'.join(g) for g in groups)
            assert space['to_list'](separator, explicit) == tokens
            expected = space['intersperse'](collator.get_phone_id_sequence(config, tokens), 0)
            assert req['input_ids'] == expected
            programs.append({'role': role, 'name': name, 'phones_unchanged': True,
                             'word_boundaries': len(groups)-1, 'native_input_ids': expected})
    assert len(programs) == 26
    source.lexical_checks(lex)

    parents = source.roster()
    speaker_map = read(NEXT/'amphion-spk2id.json')
    with safe_open(str(NEXT/'amphion-model.safetensors'), framework='np') as checkpoint:
        amphion_emb = checkpoint.get_tensor('emb_g.weight')
        text_shape = checkpoint.get_slice('enc_p.emb.weight').get_shape()
    assert text_shape[0] > max(native.amphion_ids(symbols))
    piper_cfg = read(native.ASSET/'en_US-libritts-high.onnx.json')
    graph = onnx.load(native.ASSET/'en_US-libritts-high.onnx')
    piper_emb = onnx.numpy_helper.to_array(next(v for v in graph.graph.initializer if v.name == 'emb_g.weight'))
    embeddings = []
    for parent in parents:
        if parent['engine'] == native.E:
            continue
        family = parent['source_parent'].split(':', 1)[1]
        if parent['engine'] == native.A:
            sid, table = speaker_map['hifitts_'+family], amphion_emb
        else:
            sid, table = piper_cfg['speaker_id_map']['p'+family], piper_emb
        value = np.asarray(table[sid], dtype='<f4')
        assert type(sid) is int and sid == parent['sid'] and np.isfinite(value).all()
        assert digest(value.tobytes()) == parent['embedding_row_sha256']
        embeddings.append(parent)
    for engine, count in ((native.A, 9), (native.P, 6)):
        rows = [r for r in embeddings if r['engine'] == engine]
        assert len(rows) == len({r['sid'] for r in rows}) == len({r['embedding_row_sha256'] for r in rows}) == count
    cal = {r['source_parent'] for r in parents if r['role'] == source.CAL}
    blind = {r['source_parent'] for r in parents if r['role'] == source.BLIND}
    assert len(cal) == 6 and len(blind) == 12 and not cal & blind

    allocation = read(NEXT/'alternate-calibration-sources16.json')
    controls = {1: 165, 2: 100, 3: 50, 4: 50, 5: 0, 6: 0, 7: 0}
    render = next(n for n in ast.parse((READY/'native.py').read_bytes()).body
                  if isinstance(n, ast.FunctionDef) and n.name == 'render_native')
    literal = next(n.value for n in ast.walk(render) if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == 'controls' for t in n.targets))
    assert ast.literal_eval(literal) == controls
    api = ctypes.CDLL(native.espeakng_loader.get_library_path())
    api.espeak_Initialize.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    assert api.espeak_Initialize(2, 50, os.fsencode(Path(native.espeakng_loader.get_data_path()).parent), 1) > 0
    api.espeak_SetVoiceByName.argtypes = [ctypes.c_char_p]
    api.espeak_SetParameter.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    api.espeak_GetParameter.argtypes = [ctypes.c_int, ctypes.c_int]
    espeak = []
    for parent in parents:
        if parent['engine'] != native.E:
            continue
        asset = Path(native.espeakng_loader.__file__).parent/parent['asset_path']
        expected = allocation['voice_data_comparison']['selected_set'][parent['voice']]
        assert sha(asset) == parent['asset_sha256'] == expected['filename_sha256']
        assert asset.read_text() == expected['raw_definition']
        for key, value in controls.items():
            if key not in (5, 6):
                assert api.espeak_SetParameter(key, value, 0) == 0
        assert api.espeak_SetVoiceByName(('en-us+'+parent['voice']).encode()) == 0
        assert api.espeak_SetParameter(1, 165, 0) == 0
        observed = {key: api.espeak_GetParameter(key, 1) for key in controls}
        assert observed == controls
        espeak.append({'source_parent': parent['source_parent'], 'asset_sha256': sha(asset),
                       'explicitly_set': [1, 2, 3, 4, 7], 'retained_zero_defaults': [5, 6],
                       'readback': observed})

    history_before = read(FORMAL/'history-10586.json')
    history_after = read(FORMAL/'history-10706.json')
    returns = read(FORMAL/'study15/scorer_calibration/source-returns.json')
    additional = {r[key] for r in returns for key in ('canonical_16k_ph', 'alternative_float32_preprocessing_ph')}
    assert len(history_before) == 10586 and len(returns) == 72 and len(additional) == 120
    assert not set(history_before) & additional
    assert history_after == sorted(set(history_before) | additional) and len(history_after) == 10706
    assert source.history(FORMAL/'history-10706.json') == history_after
    original_blind = FORMAL/'study15/scorer_blind'
    assert sorted(p.name for p in original_blind.iterdir()) == ['design.json', 'open-phones.json']
    assert read(FORMAL/'study15/scorer_calibration/assessment/CALIBRATION.json')['passed'] is False
    preview = {}
    all_preview_rows = []
    for role, _, count in source.ROLES:
        rows = source.make_rows(role, parents, source.PREVIEW_KEY)
        assert len(rows) == count
        assert Counter(r['condition_id'] for r in rows) == dict.fromkeys(source.LABELS, count//12)
        assert Counter(r['partial_family'] for r in rows if r['condition_id'] == 'PARTIAL') == {'MERO': count//24, 'VOSEN': count//24}
        assert len({(r['voice_family'], r['condition_id']) for r in rows}) == count
        all_preview_rows.extend(rows)
        preview[role] = {'rows': count, 'engine_counts': dict(Counter(r['engine'] for r in rows))}
    assert len({r['id'] for r in all_preview_rows}) == len({r['seed'] for r in all_preview_rows}) == 216

    original = read(ORIGINAL/'protocol.json')
    protocol = read(NEW/'protocol.json')
    assert sha(ORIGINAL/'protocol.json') == OLD_PROTOCOL
    changed_protocol_keys = [key for key in original.keys() | protocol.keys() if original.get(key) != protocol.get(key)]
    assert set(changed_protocol_keys) <= ALLOWED_PROTOCOL_KEYS
    assert sha(SCORER/'MODEL.json') == original['candidate_model_sha256'] == protocol['candidate_model_sha256'] == MODEL
    model_files = read(SCORER/'MODEL.json')['files']
    assert all(sha(SCORER/name) == expected for name, expected in model_files.items())
    frozen_py = sorted(path.name for path in ORIGINAL.glob('*.py'))
    for name in frozen_py:
        assert sha(ORIGINAL/name) == sha(NEW/name), 'frozen scoring/verification code changed: '+name
    admission_tree = ast.parse((NEW/'admission.py').read_bytes())
    grid = next(ast.literal_eval(n.value) for n in admission_tree.body
                if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'GRID' for t in n.targets))
    assert grid == GRID
    assert protocol['role_sizes'] == [72, 144]
    assert protocol['minimum_per_name'] == 10 and protocol['minimum_per_name_per_engine'] == 4
    if final_protocol:
        assert set(changed_protocol_keys) == ALLOWED_PROTOCOL_KEYS
        assert sha(NEW/'protocol.json') != OLD_PROTOCOL
        assert protocol['source_implementation_sha256'] == source.source_digest()
        assert protocol['source_asset_sha256'] == source.source_files()
        assert protocol['future_parent_roster'] == parents
        assert all(sha(NEW/name) == expected for name, expected in protocol['verification_files'].items())
        manifest = read(NEW/'MANIFEST.json')
        assert all(sha(NEW/name) == expected for name, expected in manifest['files'].items())
        old_intake = (INTAKE_OLD/'intake_g1.py').read_bytes()
        new_intake = (INTAKE_NEW/'intake_g1.py').read_bytes()
        assert old_intake.count(OLD_PROTOCOL.encode()) == 1
        assert new_intake == old_intake.replace(OLD_PROTOCOL.encode(), sha(NEW/'protocol.json').encode())
        intake_manifest = read(INTAKE_NEW/'MANIFEST.json')
        assert all(sha(INTAKE_NEW/name) == expected for name, expected in intake_manifest['files'].items())
    source_after = {n: sha(READY/n) for n in source_before}
    assert source_after == source_before, 'source changed while reviewing'
    return {'schema': 'kws-independent-source16-silent-review-v1',
            'reviewer_script_sha256': sha(__file__), 'final_protocol_checked': final_protocol,
            'source_implementation_sha256': source.source_digest(), 'source_files_sha256': source_before,
            'upstream_commit': COMMIT, 'upstream_files_sha256': {p: digest(b) for p, b in blobs.items()},
            'upstream_only_reference_files': ['processors/phone_extractor.py'],
            'dictionary_symbols': len(symbols), 'collator_symbols_including_specials': len(official_tokens),
            'test_sequences': len(sequences), 'programs': programs, 'actual_embedding_rows': embeddings,
            'text_embedding_shape': text_shape, 'source_parents_disjoint_between_roles': True,
            'espeak_parameter_readbacks': espeak,
            'history': {'before': 10586, 'added_canonical_and_alias': 120, 'after': 10706,
                        'source_return_rows': 72, 'exact_disjoint_union': True,
                        'before_sha256': sha(FORMAL/'history-10586.json'), 'after_sha256': sha(FORMAL/'history-10706.json')},
            'previous_blind_unrendered': True, 'previous_calibration_still_failed': True,
            'unsigned_preview_designs_only': preview,
            'original_protocol_sha256': OLD_PROTOCOL, 'protocol_sha256': sha(NEW/'protocol.json'),
            'intake_sha256': sha(INTAKE_NEW/'intake_g1.py'),
            'intake_change_scope': 'the sole frozen protocol hash literal, no executable policy change',
            'protocol_top_level_changed_keys': sorted(changed_protocol_keys),
            'frozen_python_files_unchanged': {name: sha(NEW/name) for name in frozen_py},
            'frozen_scorer_model_sha256': MODEL, 'frozen_scorer_file_count_verified': len(model_files),
            'threshold_grid': GRID, 'role_sizes': [72, 144], 'minimum_per_name': 10,
            'minimum_per_name_per_engine': 4, 'required_target_false_accepts': 0,
            'required_target_non_target_denominator': 132,
            'new_audio_generated': 0, 'new_model_forward_calls': 0, 'formal_gate_authority': False,
            'limitations': ['This establishes source/ABI and protocol parity, not acoustic quality or a G1 pass.',
                           'Three Amphion calibration families are deliberately reused after the disclosed source defect.',
                           'Three new eSpeak native definitions retain disclosed prior parameter-family lineage.',
                           'No new target or ordinary-word smoke has been generated for this repair.']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--final-protocol', action='store_true')
    args = parser.parse_args()
    report = run(args.final_protocol)
    out = Path(__file__).with_name('source16-independent-review.json')
    out.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'report': str(out), 'sha256': sha(out), 'final_protocol_checked': args.final_protocol,
                      'programs': len(report['programs']), 'new_audio_generated': 0,
                      'new_model_forward_calls': 0, 'protocol_sha256': report['protocol_sha256']}, indent=2))
