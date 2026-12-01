"""Flite CG synthesis with explicit lexical phones and same-utterance structure."""
import ctypes as C
import hashlib
from pathlib import Path
import tempfile
import wave


# The spelling selects a fixed addendum entry. The CMU syllabifier uses the
# stress-bearing vowels in each word. A raw '-' phone is unsupported by this CG path.
LEXICON = {
    "hey": "hh ey1", "mero": "m eh1 r ow0", "miro": "m iy1 r ow0",
    "nero": "n eh1 r ow0", "memo": "m eh1 m ow0",
    "vosen": "v ow1 s ax0 n", "bosen": "b ow1 s ax0 n",
    "vozen": "v ow1 z ax0 n", "bozen": "b ow1 z ax0 n",
    "mer": "m eh1 r", "vos": "v ow1 s",
    "pass": "p ae1 s", "two": "t uw1", "tall": "t ao1 l",
    "cats": "k ae1 t s", "nap": "n ae1 p",
}
PHRASES = ["hey", *["hey " + w for w in ("mero", "miro", "nero", "memo", "vosen",
                                           "bosen", "vozen", "bozen", "mer", "vos")],
           "hey pass two", "tall cats nap"]


def phones(phrase):
    return [phone for word in phrase.split() for phone in LEXICON[word].split()]


def check_witness(expected, segments, syllables):
    spoken = [segment for segment in segments if segment["phone"] != "pau"]
    expected_stress = [p[-1] for p in expected if p[-1].isdigit()]
    if ([p["phone"] for p in spoken] != [p.rstrip("01") for p in expected] or
            syllables != expected_stress or
            [actual["stress"] for actual, wanted in zip(spoken, expected) if wanted[-1].isdigit()] != expected_stress):
        raise ValueError("native Flite segment or syllable disagrees with registered addendum")


def parameter_voices(sources, engine, directory, native_lib, checked):
    import numpy as np

    for name, digest in engine["runtime_sha256"].items():
        checked(native_lib / name, digest)
    api = C.CDLL(str(native_lib / "libflite.so.2.2"))
    us = C.CDLL(str(native_lib / "libflite_usenglish.so.2.2"))
    cmu = C.CDLL(str(native_lib / "libflite_cmulex.so.2.2"))
    ptr, string, integer = C.c_void_p, C.c_char_p, C.c_int

    def bind(name, result, *arguments):
        fn = getattr(api, name)
        fn.restype, fn.argtypes = result, list(arguments)
        return fn

    api.flite_init()
    bind("flite_add_lang", integer, string, ptr, ptr)(b"eng", us.usenglish_init, cmu.cmulex_init)
    load_voice = bind("flite_voice_load", ptr, string)
    add_lexicon = bind("flite_voice_add_lex_addenda", integer, ptr, string)
    synth = bind("flite_synth_text", ptr, string, ptr)
    process_output = bind("flite_process_output", C.c_float, ptr, string, integer)
    release = bind("delete_utterance", None, ptr)
    relation = bind("utt_relation", ptr, ptr, string)
    head = bind("relation_head", ptr, ptr)
    following = bind("item_next", ptr, ptr)
    as_item = bind("item_as", ptr, ptr, string)
    parent = bind("item_parent", ptr, ptr)
    present = bind("item_feat_present", integer, ptr, string)
    feature = bind("item_feat_string", string, ptr, string)

    def value(item, key):
        return feature(item, key).decode("ascii") if item and present(item, key) else None

    def items(utterance, name):
        item = head(relation(utterance, name))
        while item:
            yield item
            item = following(item)

    voices = {}
    with tempfile.TemporaryDirectory() as temp:
        additions = Path(temp) / "lexicon.txt"
        additions.write_text("".join(f"{word} : {terms}\n" for word, terms in LEXICON.items()), encoding="ascii")
        for source in sources:
            path = directory / source["asset_path"]
            data = path.read_bytes()
            if (not data.startswith(b"CMU_FLITE_CG_VOXDATA-v2.0\0") or len(data) != source["bytes"] or
                    any(hashlib.new(key, data).hexdigest() != source[pin] for key, pin in
                        (("sha256", "asset_sha256"), ("sha512", "sha512"), ("blake2b", "blake2b")))):
                raise ValueError("CMU parameter bank identity")
            voice = load_voice(bytes(path))
            if not voice or add_lexicon(voice, bytes(additions)):
                raise ValueError("native CG voice or addendum unavailable")
            voices[source["voice"]] = voice

    phrases = {" ".join(p.rstrip("01") for p in phones(text)): text for text in PHRASES}

    def render(source, cell, seed):
        text = phrases[cell[2]]
        utterance = synth(text.encode("ascii"), voices[source["voice"]])
        if not utterance:
            raise ValueError("incomplete native Flite synthesis")
        try:
            segments = []
            for item in items(utterance, b"Segment"):
                syllable = as_item(item, b"SylStructure")
                segments.append(dict(phone=value(item, b"name"), stress=value(parent(syllable) if syllable else None,
                                                                              b"stress")))
            stresses = [value(item, b"stress") for item in items(utterance, b"Syllable")]
            check_witness(phones(text), segments, stresses)
            with tempfile.TemporaryDirectory() as temp:
                wav = Path(temp) / "native.wav"
                if process_output(utterance, bytes(wav), 0) <= 0:
                    raise ValueError("incomplete native Flite audio return")
                with wave.open(str(wav)) as stream:
                    if stream.getnchannels() != 1 or stream.getsampwidth() != 2:
                        raise ValueError("Flite PCM geometry")
                    pcm = np.frombuffer(stream.readframes(stream.getnframes()), "<i2")
                    return (pcm.astype(np.float32) / 32768, stream.getframerate(),
                            dict(segments=segments, syllable_stress=stresses, registered_phones=phones(text)))
        finally:
            release(utterance)
    return render
