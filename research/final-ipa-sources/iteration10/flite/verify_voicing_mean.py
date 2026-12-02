#!/usr/bin/env python3
"""Check the original and corrected Flite voicing accumulators in a temporary build."""
import argparse
import ctypes
import hashlib
import itertools
import math
from pathlib import Path
import subprocess
import tempfile

UPSTREAM = "e9e2e37c329dbe98bfeb27a1828ef9a71fa84f88"
ORIGINAL = "5d900a00800ab52832432e798cf4ae45f877fdba4e2ebed7f425ff97b9773a14"
PATCH = "41bd4a283dd1081b9ff27b30c030320d138ab2faf4630e2f800e7c9b77c88ffe"
FIXED = "2619cbffd736253e40e2f3f0fc362bcbcf343606e22a7bfce2d0bb7e1b2205d1"
CASES = (
    (0.0,), (0.496,), (0.801,), (0.1, 0.9),
    (0.75, 0.75, 0.75), (0.3, 0.4, 0.8), (0.0, 0.5, 1.12),
    (0.05, 0.2, 0.7, 1.3), (0.0, 0.25, 0.5, 1.0, 3.0),
)


def verify_digest(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"unexpected source digest for {path.name}")


def compile_estimator(source, work, name, compiler):
    contents = source.read_text()
    marker = "/* last coefficient is average voicing for cluster */"
    if contents.count(marker) != 1:
        raise ValueError("could not locate the native voicing accumulator")
    body = contents.split(marker, 1)[1].split("}", 1)[0]
    test_source = work / (name + ".c")
    library = work / (name + ".so")
    # The pinned native statements read each model's coefficient from slot
    # num_channels - 2. A two-channel fixture puts it in slot zero.
    test_source.write_text("""
struct db { int num_param_models; const int *num_channels; };
float estimator(int count, const float *values)
{
    int channels[count];
    struct db record = {count, channels};
    struct db *cg_db = &record;
    float voicing = 0.0f;
    for (int pm = 0; pm < count; pm++) {
        channels[pm] = 2;
        const float *unpacked_vector = values + pm;
""" + body + """
    }
    return voicing;
}
""")
    subprocess.run(
        [compiler, "-std=c11", "-O2", "-fPIC", "-shared", test_source, "-o", library],
        check=True,
    )
    estimator = ctypes.CDLL(str(library)).estimator
    estimator.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
    estimator.restype = ctypes.c_float
    return estimator


def evaluate(estimator, values):
    buffer = (ctypes.c_float * len(values))(*values)
    return estimator(len(values), buffer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flite", type=Path, help=f"Flite source tree at {UPSTREAM}")
    parser.add_argument("--cc", default="cc")
    args = parser.parse_args()
    source = args.flite / "src/cg/cst_cg.c"
    patch = Path(__file__).with_name("voicing-mean.patch")
    verify_digest(source, ORIGINAL)
    verify_digest(patch, PATCH)

    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        fixed = work / "fixed.c"
        subprocess.run(
            ["patch", "--batch", "--silent", "--output=" + str(fixed),
             source.resolve(), patch.resolve()],
            check=True,
        )
        verify_digest(fixed, FIXED)
        original = compile_estimator(source, work, "original", args.cc)
        corrected = compile_estimator(fixed, work, "corrected", args.cc)
        checked = 0
        for case in CASES:
            for values in sorted(set(itertools.permutations(case))):
                actual = evaluate(corrected, values)
                expected = math.fsum(values) / len(values)
                if not math.isclose(actual, expected, rel_tol=2e-6, abs_tol=1e-7):
                    raise AssertionError(f"incorrect mean for {values}")
                if len(values) <= 2 and evaluate(original, values) != actual:
                    raise AssertionError(f"changed one- or two-model result for {values}")
                checked += 1

        case = (0.0, 0.5, 1.12)
        if not (evaluate(original, case) <= 0.5 < evaluate(corrected, case)):
            raise AssertionError("three-model voicing threshold regression")
    print(f"PASS {checked} native-operator cases")


if __name__ == "__main__":
    main()
