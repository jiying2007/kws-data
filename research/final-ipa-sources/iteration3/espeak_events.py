"""Synchronous eSpeak NG rendering with the engine's same-call phone events."""
import ctypes as C
import importlib.metadata
import os
from pathlib import Path

import numpy as np


class EventID(C.Union):
    _fields_ = [("number", C.c_int), ("name", C.c_char_p), ("string", C.c_char * 8)]


class Event(C.Structure):
    _fields_ = [
        ("type", C.c_int), ("uid", C.c_uint), ("position", C.c_int),
        ("length", C.c_int), ("audio_position", C.c_int), ("sample", C.c_int),
        ("data", C.c_void_p), ("id", EventID),
    ]


def formant(sources, engine, checked):
    import espeakng_loader as loader

    if importlib.metadata.version("espeakng-loader") != "0.2.4":
        raise ValueError("wrong eSpeak NG loader")
    package = Path(loader.__file__).parent
    for voice in sources:
        checked(package / voice["asset_path"], voice["asset_sha256"])
    checked(Path(loader.get_library_path()), engine["library_sha256"])
    data = Path(loader.get_data_path())
    checked(data / "lang/gmw/en-US", engine["language_sha256"])
    api = C.CDLL(loader.get_library_path())
    api.espeak_Initialize.argtypes = [C.c_int, C.c_int, C.c_char_p, C.c_int]
    frequency = api.espeak_Initialize(2, 50, os.fsencode(data.parent), 1)
    if frequency <= 0:
        raise ValueError("native eSpeak initialization")
    callback_type = C.CFUNCTYPE(C.c_int, C.POINTER(C.c_short), C.c_int, C.POINTER(Event))
    pcm = []
    events = []

    @callback_type
    def capture(samples, count, items):
        if samples and count:
            pcm.append(C.string_at(samples, count * 2))
        if items:
            index = 0
            while items[index].type:
                event = items[index]
                if event.type == 7:
                    events.append((bytes(event.id.string), event.audio_position))
                index += 1
        return 0

    api.espeak_SetSynthCallback.argtypes = [callback_type]
    api.espeak_SetSynthCallback(capture)
    api.espeak_Synth.argtypes = [
        C.c_void_p, C.c_size_t, C.c_uint, C.c_int, C.c_uint, C.c_uint, C.c_void_p, C.c_void_p
    ]

    def synth(source, cell, seed):
        pcm.clear()
        events.clear()
        if api.espeak_SetVoiceByName(("en-us+" + source["voice"]).encode()) or api.espeak_SetParameter(1, 165, 0):
            raise ValueError("wrong voice or rate")
        request = cell[1].encode() + b"\0"
        if api.espeak_Synth(request, len(request), 0, 1, 0, 0x101, None, None) or api.espeak_Synchronize():
            raise ValueError("incomplete eSpeak return")
        if not events:
            raise ValueError("missing native phone events")
        witness = [{"phone": p.decode("ascii"), "at_ms": t} for p, t in events]
        return np.frombuffer(b"".join(pcm), "<i2").astype(np.float32) / 32768, frequency, witness
    synth.callback = capture
    return synth
