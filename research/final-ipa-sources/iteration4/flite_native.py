"""Explicit lexical controls with the sample-bound native segment and stress witness."""

import ctypes as C
import hashlib
from pathlib import Path
import tempfile
import wave
import numpy as np


def create(sources, assets, engine, lexical, phrases, flite3, library, checked):
    for name, pin in engine["runtime_sha256"].items():
        checked(library / name, pin)
    native = C.CDLL(str(library / "libflite.so.2.2"))
    us = C.CDLL(str(library / "libflite_usenglish.so.2.2"))
    cmu = C.CDLL(str(library / "libflite_cmulex.so.2.2"))
    p, s, i = C.c_void_p, C.c_char_p, C.c_int

    def bind(symbol, result, *args):
        fun = getattr(native, symbol)
        fun.restype = result
        fun.argtypes = list(args)
        return fun

    native.flite_init()
    bind("flite_add_lang", i, s, p, p)(b"eng", us.usenglish_init, cmu.cmulex_init)
    voice_load = bind("flite_voice_load", p, s)
    add = bind("flite_voice_add_lex_addenda", i, p, s)
    words = {**flite3.LEXICON, **lexical}

    def expected(text):
        return [ph for word in text.split() for ph in words[word].split()]

    inputs = {" ".join(ph.rstrip("01") for ph in expected(txt)): txt for txt in phrases}
    voices = {}
    with tempfile.TemporaryDirectory() as d:
        file = Path(d) / "lexicon"
        file.write_text("".join(f"{k} : {v}\n" for k, v in words.items()), encoding="ascii")
        for r in sources:
            model = assets / r["asset_path"]
            payload = model.read_bytes()
            checked(model, r["asset_sha256"])
            if not (
                payload.startswith(b"CMU_FLITE_CG_VOXDATA-v2.0\x00")
                and len(payload) == r["bytes"]
                and hashlib.blake2b(payload).hexdigest() == r["blake2b"]
                and hashlib.sha512(payload).hexdigest() == r["sha512"]
            ):
                raise ValueError("CG database identity")
            voice = voice_load(bytes(model))
            if not voice or add(voice, bytes(file)):
                raise ValueError("CG voice or lexicon initialization")
            voices[r["voice"]] = voice
    speak = bind("flite_synth_text", p, s, p)
    output = bind("flite_process_output", C.c_float, p, s, i)
    release = bind("delete_utterance", None, p)
    relation = bind("utt_relation", p, p, s)
    head = bind("relation_head", p, p)
    nxt = bind("item_next", p, p)
    as_item = bind("item_as", p, p, s)
    parent = bind("item_parent", p, p)
    present = bind("item_feat_present", i, p, s)
    string = bind("item_feat_string", s, p, s)

    def value(item, key):
        return string(item, key).decode("ascii") if item and present(item, key) else None

    def items(utt, rel):
        item = head(relation(utt, rel))
        while item:
            yield item
            item = nxt(item)

    def synth(row, cell, seed):
        text = inputs[cell[2]]
        u = speak(text.encode(), voices[row["voice"]])
        if not u:
            raise ValueError("no native utterance")
        try:
            seg = []
            for item in items(u, b"Segment"):
                syl = as_item(item, b"SylStructure")
                seg.append(
                    {
                        "phone": value(item, b"name"),
                        "stress": value(parent(syl) if syl else None, b"stress"),
                    }
                )
            stresses = [value(item, b"stress") for item in items(u, b"Syllable")]
            phones = expected(text)
            flite3.check_witness(phones, seg, stresses)
            with tempfile.TemporaryDirectory() as temp:
                f = Path(temp) / "native.wav"
                if output(u, bytes(f), 0) <= 0:
                    raise ValueError("no native waveform")
                with wave.open(str(f)) as src:
                    if src.getsampwidth() != 2 or src.getnchannels() != 1:
                        raise ValueError("Flite PCM format")
                    samples = (
                        np.frombuffer(src.readframes(src.getnframes()), "<i2").astype(np.float32) / 32768
                    )
                    return (
                        samples,
                        src.getframerate(),
                        dict(registered_phones=phones, segments=seg, syllable_stress=stresses),
                    )
        finally:
            release(u)

    return synth
