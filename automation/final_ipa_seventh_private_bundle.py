"""Verified command for the seventh registered combined acoustic method and its G1 study."""

from __future__ import annotations
import argparse, hashlib, io, json, os, re, subprocess, sys, tempfile, zipfile
from pathlib import Path

ARCHIVE = "1a6828a7290123e748f4b05911612ee0da7b12d141d0742862fdcea2a82690ae"
MODEL = "44841613f50099bdc5ed7d87a390dc5da22b23ce81132286a0b4187e10251cc9"
PROTOCOL = "c9401b8ca9edb8a4d8b840cfb9356fbc200f7c364510062e04b1fdc0cb8e3f57"
WORKER = "e2b7ec0e5524d5e5dba21062f422f0c97140964808c30085d5f52b1611cb6382"
SOURCE = "2ff44b9ecdaeaf0fc21d0a0869c551b8ecd9ba2a25bf05dcceb9663d39da64e9"
ROLES = ("scorer_calibration", "scorer_blind")


def need(ok, message):
    if not ok:
        raise ValueError("SEVENTH_" + message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def unpack(path, destination):
    need(path.is_file() and path.stat().st_size == 68360613, "ARCHIVE_LENGTH")
    raw = path.read_bytes()
    need(sha(raw) == ARCHIVE, "ARCHIVE_ID")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        index = json.loads(z.read("SHA256SUMS.json"))
        names = z.namelist()
        need(
            len(set(names)) == len(names) == 140
            and set(names) == set(index) | {"SHA256SUMS.json"},
            "ARCHIVE_MEMBERS",
        )
        need(
            index["MODEL.json"] == MODEL and index["protocol.json"] == PROTOCOL,
            "MODEL_PROTOCOL",
        )
        for name, pin in index.items():
            p = Path(name)
            need(
                not p.is_absolute() and ".." not in p.parts and p.as_posix() == name,
                "RELATIVE_PATH",
            )
            data = z.read(name)
            need(sha(data) == pin, "MEMBER_ID")
            dest = destination / p
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        (destination / "SHA256SUMS.json").write_bytes(z.read("SHA256SUMS.json"))


def run(a, method):
    reg = load(a.registration)
    need(
        sha(a.registration.read_bytes()) == a.registration_sha == TRUSTED_REGISTRATION,
        "PUBLIC_REGISTRATION",
    )
    need(
        reg["schema"] == "kws-g1-seventh-source-registration"
        and reg["training_authority"] is False
        and (
            reg["scorer_sha256"],
            reg["protocol_sha256"],
            reg["worker_sha256"],
            reg["source_implementation_sha256"],
        )
        == (MODEL, PROTOCOL, WORKER, SOURCE),
        "REGISTERED_SOURCE",
    )
    history_sha = sha(a.history.read_bytes())
    need(
        history_sha == reg["historical_pcm_sha256"] == reg["history_file_sha256"],
        "HISTORY_PIN",
    )
    roles = ROLES[:1] if a.role == ROLES[0] else ROLES
    need(
        a.native_runtime.is_dir()
        and (a.native_runtime / "phoneme/bin/python").is_file(),
        "NATIVE_RUNTIME",
    )
    for role in roles:
        stage = a.study / role
        need(
            (stage / "runtime").resolve(strict=True)
            == a.native_runtime.resolve(strict=True),
            "UNTRUSTED_RUNTIME",
        )
        for name in ("qwen", "whisper", "parakeet", "phoneme"):
            need(
                (stage / "observations" / name / "sealed.json").is_file(),
                "FOUR_FIRST_RETURNS",
            )
    need(
        sha((a.study / a.role / "composite/anonymous.json").read_bytes())
        == a.predictions_sha,
        "ANONYMOUS_PIN",
    )
    args = [
        "--study",
        str(a.study.resolve()),
        "--role",
        a.role,
        "--registration",
        str(a.registration.resolve()),
        "--registration-sha",
        a.registration_sha,
        "--history",
        str(a.history.resolve()),
        "--predictions-sha",
        a.predictions_sha,
        "--output",
        str(a.output.resolve()),
    ]
    if a.role == ROLES[1]:
        need(
            re.fullmatch("[0-9a-f]{64}", a.calibration_lock_sha or "")
            and sha((a.study / ROLES[0] / "assessment/THRESHOLDS.json").read_bytes())
            == a.calibration_lock_sha,
            "PUBLIC_CALIBRATION_LOCK",
        )
        args += ["--calibration-lock-sha", a.calibration_lock_sha]
    else:
        need(a.calibration_lock_sha is None, "UNEXPECTED_LOCK")
    # Isolated mode and an explicitly trusted package root allow internal method modules without importing the caller's working directory.
    program = "import runpy,sys; from pathlib import Path; p=Path(sys.argv.pop(1)); sys.path.insert(0,str(p.parent)); sys.argv[0]=str(p);runpy.run_path(str(p),run_name='__main__')"
    env = {
        key: val
        for key, val in os.environ.items()
        if key not in ("PYTHONPATH", "PYTHONHOME", "PYTHONOPTIMIZE")
    }
    env.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    return subprocess.run(
        [sys.executable, "-IB", "-c", program, str(method / "g1.py"), *args],
        cwd=method,
        env=env,
    ).returncode


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", required=True, type=Path)
    p.add_argument("--verify-bundle", action="store_true")
    for k in ("study", "registration", "history", "output", "native-runtime"):
        p.add_argument("--" + k, type=Path)
    for k in ("predictions-sha", "registration-sha", "calibration-lock-sha"):
        p.add_argument("--" + k)
    p.add_argument("--role", choices=ROLES)
    a = p.parse_args(argv)
    try:
        need(__debug__, "ASSERTIONS_DISABLED")
        with tempfile.TemporaryDirectory(prefix="kws-seventh-") as td:
            directory = Path(td)
            unpack(a.bundle, directory)
            if a.verify_bundle:
                need(
                    not any(
                        getattr(a, k) is not None
                        for k in (
                            "study",
                            "registration",
                            "history",
                            "output",
                            "native_runtime",
                            "role",
                            "predictions_sha",
                            "registration_sha",
                            "calibration_lock_sha",
                        )
                    ),
                    "VERIFICATION_HAS_NO_SOURCE",
                )
                print(
                    json.dumps(
                        {"verified_members": 140, "model": MODEL, "protocol": PROTOCOL}
                    )
                )
                return 0
            need(
                all(
                    getattr(a, k) is not None
                    for k in (
                        "study",
                        "registration",
                        "history",
                        "output",
                        "native_runtime",
                        "role",
                        "predictions_sha",
                        "registration_sha",
                    )
                ),
                "MISSING_CALIBRATION_OR_BLIND_INPUT",
            )
            return run(a, directory)
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as error:
        p.exit(2, str(error) + "\n")


TRUSTED_REGISTRATION = (
    "2aa4ed463dbc701f6802d1b12914cf3901a18133b0359a2c2a596f10bbe1d9fe"
)
if __name__ == "__main__":
    raise SystemExit(main())
