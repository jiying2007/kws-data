"""One-shot VoxCPM V7 pilot: 4 native calls -> 12 deterministic speed variants.

Only the two explicitly selected TRAIN/DEVELOPMENT synthetic donor WAV members
are read from the immutable donor archive. Calibration/locked-test members are
never extracted or opened. Output is research-only and permanently non-training.
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, shutil, struct, subprocess, sys, time, wave, zipfile
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
PLAN = ROOT / ".github/triggers/voxcpm-v7-pilot-plan.json"
SCHEMA = "english-voxcpm-v7-source-v1"
REPO = "jiying2007/kws-data"
PIPELINE_SHA = "eb0c82309ef96214559d127216a5d053206334ac"
DONOR_RUN = 44256271861
DONOR_ARTIFACT = 14406282094
DONOR_SHA256 = "8b86b46759f6f2bd084cd37e1c804c72058fe52ec57f6c221c912eeca96092e5"
MODEL_REPO = "openbmb/VoxCPM1.5"
MODEL_REV = "09c7a389438c27100dfa4e6cda1f8f0dd0d2fbfa"
MODEL_FILES = {
    "model.safetensors": "7e97ee2cd2ca891662f7da368921df08368a616410afe67461253e4dcd3823cc",
    "audiovae.pth": "8160987a7f10acd4c49b72a9a3e974c0b5c1c786538cd4bcaac5f2df388c0f14",
}
RUNTIME_REPO = "bluryar/VoxCPM.cpp"
RUNTIME_COMMIT = "e5b89534e379c79b923c9969b79c3858d140bedb"
CONVERTER_REPO = "bluryar/VoxCPM.cpp"
CONVERTER_COMMIT = "e5b89534e379c79b923c9969b79c3858d140bedb"
MODEL_PYTHON_REPO = "OpenBMB/VoxCPM"
MODEL_PYTHON_COMMIT = "300e4260b509066151d623dc9c0aa922cf82232b"
MODEL_PYTHON_AUDIO_VAE_SHA256 = "cabe57717c94437ace644b8da7fa4db811a5bdacb437e341a875f890bf8308f9"
DONORS = (
    {"id":"synthetic-af_bella","role":"train","member":"wav/synthetic-af_bella.wav",
     "wav_sha256":"cb8103bb68e8888b68c85780e7b3b4dfe2eac0d7f48022e102e0268abb9dea59"},
    {"id":"synthetic-af_aoede","role":"development","member":"wav/synthetic-af_aoede.wav",
     "wav_sha256":"9cbc06a7b4829ac90c68ae1bb609fd2a013e8537ffa4ec687c11c7ee38c3742a"},
)
PHRASES = (
    {"candidate":"MERO","text":"Hey Mero.","ipa":"/heɪ ˈmɛroʊ/"},
    {"candidate":"VOSEN","text":"Hey Vosen.","ipa":"/heɪ ˈvoʊ.sən/"},
)
SPEEDS = (("slow",0.92),("normal",1.0),("fast",1.08))
FLAGS = {"diagnostic_only":True,"training_allowed":False,"human_gold":False,
         "independent_human_speaker_claim":False,"product_promotion_allowed":False}

def need(value, code):
    if not value: raise ValueError(code)

def sha(raw): return hashlib.sha256(raw).hexdigest()

def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def canonical(value):
    return (json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()

def write(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as f: f.write(canonical(value))
    return {"path":path.relative_to(path.parents[len(path.parts)-1]).as_posix() if False else path.name,
            "bytes":path.stat().st_size,"sha256":sha(path.read_bytes())}

def within(root,name):
    from pathlib import PurePosixPath
    need(type(name) is str and "\\" not in name,"SAFE_RELATIVE_PATH")
    rel=PurePosixPath(name)
    need(name==rel.as_posix() and rel.parts and not rel.is_absolute()
         and all(part not in ("",".","..") for part in rel.parts),"SAFE_RELATIVE_PATH")
    path=Path(root).joinpath(*rel.parts)
    need(not any(parent.is_symlink() for parent in (path,*path.parents)),"NO_SYMLINK_PATH")
    return path

def regular(path,limit=128*1024**2):
    path=Path(path)
    need(path.is_file() and not path.is_symlink() and 0<path.stat().st_size<=limit,"REGULAR_BOUNDED_FILE")
    return path.read_bytes()

def plan():
    value=json.loads(regular(PLAN,1024*1024))
    expected={"schema":"english-voxcpm-v7-pilot-plan-v1","repository":REPO,
      "enabled":True,"main_before":"8816975b40ec9d1171e34986c53c7cde6b7db9e2",
      "pipeline_commit":PIPELINE_SHA,"donor_run_id":DONOR_RUN,"donor_artifact_id":DONOR_ARTIFACT,
      "donor_artifact_sha256":DONOR_SHA256,"model_repository":MODEL_REPO,"model_revision":MODEL_REV,
      "model_files":MODEL_FILES,"runtime_repository":RUNTIME_REPO,"runtime_commit":RUNTIME_COMMIT,
      "converter_repository":CONVERTER_REPO,"converter_commit":CONVERTER_COMMIT,
      "model_python_repository":MODEL_PYTHON_REPO,"model_python_commit":MODEL_PYTHON_COMMIT,
      "model_python_audio_vae_sha256":MODEL_PYTHON_AUDIO_VAE_SHA256,
      "base_tts_calls":4,"final_audio_rows":12,"observer_calls_per_provider":12,
      "providers":["qwen","whisper","parakeet","phoneme"],"retry_count":0,
      "speed_factors":{"slow":0.92,"normal":1.0,"fast":1.08},
      "training_allowed":False,"calibration_locked_bytes_opened":False,
      "automatic_expansion":False,
      "historical_artifacts":[
        {"id":14422271973,"bytes":4505217,"sha256":"26396073f5be2f91e35575bedb586737405162388e32bfe85633ed3d796a9583"},
        {"id":14429578824,"bytes":3359173,"sha256":"34cf7879f974f62c9f6046a72a964002f30bf59d2186a423ac382a76ff69d0e9"},
        {"id":14434542792,"bytes":3362081,"sha256":"d1f75716fefd954d59c3289c37e7e6670965ee98917436676896312e4b781aa1"},
        {"id":15198755523,"bytes":9065050,"sha256":"f07f1f1db965838aa470a2c0cae25a2110def8296a6e990bac602c53a854dcdf"}
      ]}
    need(all(value.get(k)==v for k,v in expected.items()),"FROZEN_VOXCPM_PILOT_PLAN")
    return value

def source_check():
    p=plan()
    return {"status":"SOURCE_ONLY","plan_sha256":sha(regular(PLAN)),
      "base_tts_calls":p["base_tts_calls"],"final_audio_rows":p["final_audio_rows"],
      "providers":p["providers"],"model_calls":0,"training_allowed":False,
      "calibration_locked_bytes_opened":False}

def inspect_wav(raw):
    import io
    with wave.open(io.BytesIO(raw),"rb") as w:
        need((w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getcomptype())==(1,2,16000,"NONE"),
             "PCM16_MONO_16K_WAV")
        n=w.getnframes(); pcm=w.readframes(n)
        need(3200<=n<=240000 and len(pcm)==n*2 and not w.readframes(1),"COMPLETE_PCM_WAV")
    values=[x[0] for x in struct.iter_unpack("<h",pcm)]
    peak=max(abs(v) for v in values)/32768.0
    rms=math.sqrt(sum(v*v for v in values)/(len(values)*32768.0**2))
    rail=sum(abs(v)>=32767 for v in values)/len(values)
    return pcm,n,{"peak":peak,"rms":rms,"rail_fraction":rail,
                  "clipped_samples":sum(abs(v)>=32767 for v in values)}

def verify_donors(archive, output):
    """Read only MANIFEST.json and the two allowed TRAIN/DEV WAV members."""
    archive=Path(archive); output=Path(output)
    need(sha(regular(archive,256*1024**2))==DONOR_SHA256,"DONOR_ARTIFACT_SHA256")
    output.mkdir(mode=0o700,parents=True,exist_ok=False)
    with zipfile.ZipFile(archive,"r") as z:
        names=set(z.namelist())
        need("MANIFEST.json" in names,"DONOR_MANIFEST_PRESENT")
        manifest=json.loads(z.read("MANIFEST.json"))
        need(manifest.get("record_kind")=="SYNTHETIC_VOICE_CLONING_REFERENCES_ONLY"
             and manifest.get("human_gold") is False
             and manifest.get("training_allowed") is False,"SYNTHETIC_DONOR_ONLY")
        rows={r["id"]:r for r in manifest.get("rows",[])}
        receipts=[]
        for donor in DONORS:
            row=rows.get(donor["id"])
            need(isinstance(row,dict) and row.get("role")==donor["role"]
                 and row.get("reference_kind")=="SYNTHETIC_NEUTRAL_CLONE_SEED_ONLY"
                 and row.get("no_human_identity_gold") is True
                 and row.get("independent_human_source_claim") is False
                 and row.get("training_allowed") is False
                 and row.get("reference_text")=="Hello there. Good morning."
                 and row.get("wav_sha256")==donor["wav_sha256"]
                 and row.get("sample_rate")==16000,"EXACT_ALLOWED_DONOR_METADATA")
            # This is the only audio member read for this donor.
            raw=z.read(donor["member"])
            need(sha(raw)==donor["wav_sha256"],"ALLOWED_DONOR_WAV_SHA256")
            pcm,n,quality=inspect_wav(raw)
            dest=output/(donor["id"]+".wav")
            with dest.open("xb") as f:f.write(raw)
            receipts.append({"id":donor["id"],"role":donor["role"],"member":donor["member"],
              "wav_sha256":sha(raw),"pcm_sha256":sha(pcm),"pcm_samples":n,"rms":quality["rms"],"peak":quality["peak"],
              "reference_text":"Hello there. Good morning.","human_gold":False,
              "independent_human_speaker_claim":False,"training_allowed":False})
    return receipts

def resource_snapshot(enforce=True):
    disk=shutil.disk_usage(os.environ.get("RUNNER_TEMP","/tmp")).free
    mem=0
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"): mem=int(line.split()[1])*1024; break
    if enforce: need(disk>=2*1024**3 and mem>=3*1024**3,"STOP_RESOURCE_FLOOR")
    return {"available_disk_bytes":disk,"available_ram_bytes":mem}

def row_id(donor,phrase,speed):
    identity=f"{donor['id']}|{phrase['candidate']}|{speed}"
    return "clip-"+sha(identity.encode("utf-8"))[:20]

def generate(model, binary, donor_archive, historical_dir, model_preparation, output, blind_output, run_identity):
    p=plan(); facts=resource_snapshot()
    import english_voxcpm_v7_history as history
    history_index=history.collect(historical_dir,donor_archive)
    root=Path(output)
    need(not root.exists(),"FRESH_OUTPUT_NO_RETRY")
    root.mkdir(mode=0o700,parents=True)
    donor_root=root/"donors"
    donor_receipts=verify_donors(donor_archive,donor_root)
    ffmpeg=subprocess.run(["ffmpeg","-version"],capture_output=True,text=True,check=True).stdout.splitlines()[0]
    model=Path(model).resolve(); binary=Path(binary).resolve()
    need(model.is_file() and binary.is_file() and os.access(binary,os.X_OK),"PINNED_MODEL_AND_RUNTIME")
    model_sha=file_sha(model)
    model_prep_raw=regular(model_preparation,1024*1024)
    model_prep=json.loads(model_prep_raw)
    need(model_prep.get("model_repository")==MODEL_REPO and model_prep.get("model_revision")==MODEL_REV
      and model_prep.get("model_files_sha256")==MODEL_FILES
      and model_prep.get("runtime_repository")==RUNTIME_REPO
      and model_prep.get("runtime_commit")==RUNTIME_COMMIT
      and model_prep.get("converter_repository")==CONVERTER_REPO
      and model_prep.get("converter_commit")==CONVERTER_COMMIT
      and model_prep.get("model_python_repository")==MODEL_PYTHON_REPO
      and model_prep.get("model_python_commit")==MODEL_PYTHON_COMMIT
      and model_prep.get("model_python_audio_vae_sha256")==MODEL_PYTHON_AUDIO_VAE_SHA256
      and model_prep.get("model_gguf_sha256")==model_sha
      and model_prep.get("quantization")=="Q8_0+AudioVAE-F16"
      and model_prep.get("model_license")=="Apache-2.0"
      and model_prep.get("training_allowed") is False,"EXACT_MODEL_PREPARATION_IDENTITY")
    with (root/"MODEL_PREPARATION.json").open("xb") as handle: handle.write(model_prep_raw)
    base_root=root/"bases"; base_root.mkdir()
    rows=[]; base_receipts=[]; base_index=0
    started=time.monotonic()
    for donor,donor_receipt in zip(DONORS,donor_receipts):
        prompt=donor_root/(donor["id"]+".wav")
        for phrase in PHRASES:
            base_id=f"{donor['id']}-{phrase['candidate'].lower()}"
            base_path=base_root/(base_id+".wav")
            base_record={"base_id":base_id,"donor_id":donor["id"],"donor_role":donor["role"],
              "candidate":phrase["candidate"],"requested_text":phrase["text"],"ipa":phrase["ipa"],
              "prompt_wav_sha256":donor_receipt["wav_sha256"],"prompt_text":"Hello there. Good morning.",
              "model_path_sha256":model_sha,"runtime_commit":RUNTIME_COMMIT,
              "backend":"cpu","threads":8,"inference_timesteps":10,"cfg_value":2.0,
              "native_attempts":0,"native_returned":False}
            write(root/"bases"/(base_id+".started.json"),base_record)
            try:
                cmd=[str(binary),"--model-path",str(model),"--prompt-audio",str(prompt),
                     "--prompt-text","Hello there. Good morning.","--text",phrase["text"],
                     "--output",str(base_path),"--backend","cpu","--threads","8",
                     "--inference-timesteps","10","--cfg-value","2.0"]
                base_record["native_attempts"]=1
                write(root/"bases"/(base_id+".attempt.json"),base_record)
                remaining=1800-(time.monotonic()-started)
                need(remaining>0,"GENERATION_GLOBAL_BUDGET_EXHAUSTED")
                completed=subprocess.run(cmd,capture_output=True,text=True,timeout=min(900,remaining),check=False)
                need(completed.returncode==0 and base_path.is_file(),"VOXCPM_NATIVE_CALL_FAILED_NO_RETRY")
                base_raw=regular(base_path,64*1024**2)
                base_record.update({"native_returned":True,"base_wav_sha256":sha(base_raw),
                  "base_wav_bytes":len(base_raw),"stdout_tail":completed.stdout[-1000:],
                  "stderr_tail":completed.stderr[-1000:]})
                write(root/"bases"/(base_id+".returned.json"),base_record)
                base_ok=True
            except Exception as exc:
                base_record.update({"native_returned":False,"failure_type":type(exc).__name__,
                                    "failure":str(exc)[:1000]})
                write(root/"bases"/(base_id+".failed.json"),base_record)
                base_ok=False
            base_receipts.append(base_record)
            for speed,factor in SPEEDS:
                rid=row_id(donor,phrase,speed)
                row={"id":rid,"donor_id":donor["id"],"source_role":donor["role"],
                  "source_group_id":donor["id"],"candidate":phrase["candidate"],
                  "requested_text":phrase["text"],"ipa":phrase["ipa"],"speed":speed,
                  "tempo_factor":factor,"base_id":base_id,"base_wav_sha256":base_record.get("base_wav_sha256"),
                  "generation_status":"not_started","tts_attempts":1 if base_ok else base_record["native_attempts"],
                  "tts_returned":base_ok,"retry_count":0,"training_allowed":False,
                  "human_gold":False,"independent_human_speaker_claim":False}
                if base_ok:
                    out=root/"rows"/rid/"audio.wav"; out.parent.mkdir(parents=True,exist_ok=False)
                    cmd=["ffmpeg","-nostdin","-hide_banner","-loglevel","error","-n","-i",str(base_path),
                         "-filter:a",f"atempo={factor:.2f}","-ac","1","-ar","16000",
                         "-c:a","pcm_s16le",str(out)]
                    try:
                        proc=subprocess.run(cmd,capture_output=True,text=True,timeout=180,check=False)
                        need(proc.returncode==0 and out.is_file(),"TEMPO_DERIVATION_FAILED")
                        wav=regular(out,16*1024**2); pcm,n,quality=inspect_wav(wav)
                        need(0.005<=quality["rms"]<=0.5 and quality["rail_fraction"]<=0.001,
                             "AUDIO_LEVEL_OR_CLIPPING_GATE")
                        row.update({"generation_status":"success","wav_path":f"rows/{rid}/audio.wav",
                          "pcm_path":f"rows/{rid}/audio.pcm","wav_sha256":sha(wav),
                          "pcm_sha256":sha(pcm),"pcm_samples":n,"wav_bytes":len(wav),
                          "duration_seconds":n/16000,"rms":quality["rms"],"peak":quality["peak"],
                          "rail_fraction":quality["rail_fraction"],"clipped_samples":quality["clipped_samples"],"tempo_tool":ffmpeg,
                          "derivation":"ffmpeg atempo on exact base waveform; then mono PCM16 16k",
                          "derivation_parent_sha256":base_record["base_wav_sha256"]})
                        with (out.parent/"audio.pcm").open("xb") as f:f.write(pcm)
                    except Exception as exc:
                        row.update({"generation_status":"failed","failure_type":type(exc).__name__,
                                    "failure":str(exc)[:500]})
                else:
                    row.update({"generation_status":"failed","failure_type":"BASE_TTS_FAILED",
                                "failure":"base synthesis failed; no retry"})
                rows.append(row)
                write(root/"rows"/rid/"ROW.json",row)
            base_index+=1
    counts=Counter(r["generation_status"] for r in rows)
    duplicate_check=history.compare(rows,history_index)
    blind_source_info=None
    if counts["success"]==12 and duplicate_check["status"]=="PASS_NO_DUPLICATES":
        blind_root=Path(blind_output)
        need(not blind_root.exists(),"FRESH_BLIND_SOURCE_NO_RETRY")
        blind_root.mkdir(mode=0o700,parents=True)
        blind_rows=[]
        for row in rows:
            blind_row={key:row[key] for key in ("id","wav_path","pcm_path","pcm_samples",
                         "wav_sha256","pcm_sha256","generation_status")}
            blind_rows.append(blind_row)
            for key in ("wav_path","pcm_path"):
                raw=regular(root/row[key],16*1024**2)
                dest=within(blind_root,row[key]); dest.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
                with dest.open("xb") as handle: handle.write(raw)
        blind_manifest={"schema":"english-voxcpm-v7-blind-source-v1","run":run_identity,
          "denominator":12,"rows":blind_rows,"blind_to_target_text":True,
          "target_text_included":False,"candidate_labels_included":False,"ipa_included":False,
          "speed_labels_included":False,"donor_identity_included":False,
          "training_allowed":False,"human_gold":False,"retry_count":0}
        blind_raw=canonical(blind_manifest)
        with (root/"BLIND_SOURCE.json").open("xb") as handle: handle.write(blind_raw)
        with (blind_root/"BLIND_SOURCE.json").open("xb") as handle: handle.write(blind_raw)
        blind_files=[]
        for path in sorted(blind_root.rglob("*")):
            need(not path.is_symlink(),"NO_BLIND_SOURCE_SYMLINK")
            if path.is_file() and path.name!="FILES.json":
                raw=regular(path,16*1024**2)
                blind_files.append({"path":path.relative_to(blind_root).as_posix(),
                    "bytes":len(raw),"sha256":sha(raw)})
        write(blind_root/"FILES.json",{"schema":"english-voxcpm-v7-blind-files-v1",
            "files":blind_files,"self_excluded":"FILES.json"})
        blind_source_info={"sha256":sha(blind_raw),"file_count":len(blind_files),
            "rows":12,"target_text_included":False,"candidate_labels_included":False}
    source={"schema":SCHEMA,"run":run_identity,"pipeline_commit":PIPELINE_SHA,
      "plan_sha256":sha(regular(PLAN)),"model_preparation_sha256":sha(model_prep_raw),"donor_artifact":{"run_id":DONOR_RUN,
      "artifact_id":DONOR_ARTIFACT,"sha256":DONOR_SHA256},"donors":donor_receipts,
      "donor_model":{"repository":"hexgrad/Kokoro-82M","revision":"f3ff3571791e39611d31c381e3a41a3af07b4987",
      "license":"Apache-2.0","voice_preset_derivative_rights":"NOT_ASSERTED"},
      "tts":{"model_repository":MODEL_REPO,"model_revision":MODEL_REV,"model_license":"Apache-2.0",
      "source_model_files_sha256":MODEL_FILES,"quantization":"Q8_0+AudioVAE-F16",
      "model_gguf_sha256":model_sha,"runtime_repository":RUNTIME_REPO,"runtime_license":"Apache-2.0",
      "converter_license":"Apache-2.0",
      "model_python_repository":MODEL_PYTHON_REPO,"model_python_commit":MODEL_PYTHON_COMMIT,
      "model_python_audio_vae_sha256":MODEL_PYTHON_AUDIO_VAE_SHA256,
      "runtime_commit":RUNTIME_COMMIT,"converter_repository":CONVERTER_REPO,
      "converter_commit":CONVERTER_COMMIT,"backend":"cpu","threads":8,
      "inference_timesteps":10,"cfg_value":2.0,"native_calls":4,
      "successful_native_calls":sum(bool(x["native_returned"]) for x in base_receipts)},
      "base_calls":base_receipts,"rows":rows,"denominator":12,
      "successful_rows":counts["success"],"failed_rows":counts["failed"],
      "resources":{"before_generation":facts,"after_generation":resource_snapshot(enforce=False)},
      "historical_duplicate_check":duplicate_check,
      "historical_metadata_artifacts":history_index["artifact_ids"],
      "historical_audio_members_opened":False,"blind_source":blind_source_info,
      "retry_count":0,**FLAGS,"calibration_locked_bytes_opened":False}
    write(root/"SOURCE.json",source)
    write(root/"RESULT.json",{"schema":SCHEMA+"/result","status":"COMPLETE" if counts["success"]==12 and duplicate_check["status"]=="PASS_NO_DUPLICATES" else ("STOP_DUPLICATE_PCM" if duplicate_check["duplicate_count"] else "INCOMPLETE"),
      "run":run_identity,"denominator":12,"successful_rows":counts["success"],
      "failed_rows":counts["failed"],"native_tts_calls":4,
      "successful_native_calls":source["tts"]["successful_native_calls"],
      "retry_count":0,"elapsed_seconds":round(time.monotonic()-started,3),**FLAGS})
    entries=[]
    for path in sorted(root.rglob("*")):
        need(not path.is_symlink(),"NO_SYMLINK_OUTPUT")
        if path.is_file() and path.name!="FILES.json":
            raw=regular(path,64*1024**2)
            entries.append({"path":path.relative_to(root).as_posix(),"bytes":len(raw),"sha256":sha(raw)})
    write(root/"FILES.json",{"schema":SCHEMA+"/files","files":entries,"self_excluded":"FILES.json"})
    return validate_source(root,run_identity)

def validate_blind_source(root,expected_run=None):
    root=Path(root)
    inv=json.loads(regular(root/"FILES.json"))
    need(inv.get("schema")=="english-voxcpm-v7-blind-files-v1","BLIND_FILE_SCHEMA")
    actual={p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    listed={x["path"] for x in inv["files"]}
    need(actual==listed|{"FILES.json"} and len(listed)==len(inv["files"]),"CLOSED_BLIND_FILES")
    for item in inv["files"]:
        raw=regular(within(root,item["path"]),16*1024**2)
        need(len(raw)==item["bytes"] and sha(raw)==item["sha256"],"BLIND_FILE_HASH")
    source=json.loads(regular(root/"BLIND_SOURCE.json"))
    need(source.get("schema")=="english-voxcpm-v7-blind-source-v1"
      and source.get("denominator")==12 and source.get("training_allowed") is False
      and source.get("human_gold") is False and source.get("retry_count")==0
      and source.get("target_text_included") is False
      and source.get("candidate_labels_included") is False
      and source.get("ipa_included") is False and source.get("speed_labels_included") is False
      and source.get("donor_identity_included") is False,"BLIND_LABEL_EXCLUSION")
    if expected_run is not None: need(source.get("run")==expected_run,"BLIND_RUN_BINDING")
    rows=source.get("rows"); need(type(rows) is list and len(rows)==12,"BLIND_12_ROWS")
    allowed={"id","wav_path","pcm_path","pcm_samples","wav_sha256","pcm_sha256","generation_status"}
    need(all(set(row)==allowed and row.get("generation_status")=="success" for row in rows),
         "BLIND_ROW_FIELDS_ONLY")
    for row in rows:
        wav=regular(within(root,row["wav_path"]),16*1024**2)
        pcm=regular(within(root,row["pcm_path"]),2*1024**2)
        _,n,quality=inspect_wav(wav)
        need(sha(wav)==row["wav_sha256"] and sha(pcm)==row["pcm_sha256"]
          and len(pcm)==2*n==2*row["pcm_samples"] and quality["rail_fraction"]<=0.001
          and 0.005<=quality["rms"]<=0.5,"BLIND_AUDIO_HASH_AND_QUALITY")
    return source,rows

def validate_source(root,expected_run=None):
    root=Path(root)
    inv=json.loads(regular(root/"FILES.json"))
    need(inv.get("schema")==SCHEMA+"/files","SOURCE_FILE_SCHEMA")
    actual={p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    listed={x["path"] for x in inv["files"]}
    need(actual==listed|{"FILES.json"} and len(listed)==len(inv["files"]),"CLOSED_SOURCE_FILES")
    for item in inv["files"]:
        raw=regular(within(root,item["path"]),64*1024**2)
        need(len(raw)==item["bytes"] and sha(raw)==item["sha256"],"SOURCE_FILE_HASH")
    source=json.loads(regular(root/"SOURCE.json"))
    need(source.get("schema")==SCHEMA and source.get("training_allowed") is False
      and source.get("diagnostic_only") is True and source.get("retry_count")==0
      and source.get("calibration_locked_bytes_opened") is False,"SOURCE_BOUNDARY")
    if expected_run is not None: need(source.get("run")==expected_run,"SOURCE_RUN_BINDING")
    rows=source.get("rows"); need(type(rows) is list and len(rows)==12,"FIXED_12_ROWS")
    expected={(d["id"],p["candidate"],s[0]) for d in DONORS for p in PHRASES for s in SPEEDS}
    actual={(r["donor_id"],r["candidate"],r["speed"]) for r in rows}
    need(actual==expected,"EXACT_PILOT_MATRIX")
    successful=[]
    for row in rows:
        need(row.get("retry_count")==0 and row.get("training_allowed") is False
             and row.get("human_gold") is False,"ROW_RESEARCH_ONLY")
        if row["generation_status"]=="success":
            wav=regular(within(root,row["wav_path"]),16*1024**2); pcm=regular(within(root,row["pcm_path"]),2*1024**2)
            _,n,quality=inspect_wav(wav)
            need(sha(wav)==row["wav_sha256"] and sha(pcm)==row["pcm_sha256"]
                 and len(pcm)==2*n==2*row["pcm_samples"] and quality["rail_fraction"]<=0.001
                 and 0.005<=quality["rms"]<=0.5,"ROW_AUDIO_HASH_GEOMETRY_AND_QUALITY")
            successful.append(row)
    model_prep_raw=regular(root/"MODEL_PREPARATION.json",1024*1024)
    model_prep=json.loads(model_prep_raw)
    need(sha(model_prep_raw)==source.get("model_preparation_sha256")
         and model_prep.get("model_gguf_sha256")==source.get("tts",{}).get("model_gguf_sha256"),
         "MODEL_PREPARATION_HASH_BINDING")
    duplicate_check=source.get("historical_duplicate_check",{})
    need(duplicate_check.get("status")=="PASS_NO_DUPLICATES" and duplicate_check.get("duplicate_count")==0,
         "NO_HISTORICAL_OR_WITHIN_PILOT_PCM_DUPLICATES")
    result=json.loads(regular(root/"RESULT.json"))
    blind=source.get("blind_source")
    need(result.get("status")=="COMPLETE" and isinstance(blind,dict)
         and blind.get("rows")==12 and blind.get("target_text_included") is False
         and sha(regular(root/"BLIND_SOURCE.json"))==blind.get("sha256"),
         "COMPLETE_BLIND_SOURCE_BINDING")
    blind_manifest=json.loads(regular(root/"BLIND_SOURCE.json"))
    need(len(blind_manifest.get("rows",[]))==12
         and all(not ({"candidate","requested_text","ipa","speed","donor_id"} & set(row))
                 for row in blind_manifest["rows"]),"BLIND_MANIFEST_NO_LABELS")
    need(result.get("status")=="COMPLETE" and result.get("denominator")==12 and result.get("successful_rows")==len(successful)
         and result.get("failed_rows")==12-len(successful),"SOURCE_RESULT_DENOMINATOR")
    return source,successful

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source-check",action="store_true")
    ap.add_argument("--run",action="store_true")
    ap.add_argument("--model",type=Path); ap.add_argument("--binary",type=Path)
    ap.add_argument("--donor-archive",type=Path); ap.add_argument("--historical-dir",type=Path); ap.add_argument("--model-preparation",type=Path); ap.add_argument("--output",type=Path); ap.add_argument("--blind-output",type=Path)
    args=ap.parse_args()
    need(sum((args.source_check,args.run))==1,"EXACT_ONE_MODE")
    if args.source_check: print(json.dumps(source_check(),sort_keys=True)); return
    need(args.model and args.binary and args.donor_archive and args.historical_dir and args.model_preparation and args.output and args.blind_output,"RUN_ARGUMENTS")
    identity={"repository":os.environ["GITHUB_REPOSITORY"],"commit":os.environ["GITHUB_SHA"],
      "run_id":os.environ["GITHUB_RUN_ID"],"run_attempt":os.environ["GITHUB_RUN_ATTEMPT"],
      "event":os.environ["GITHUB_EVENT_NAME"]}
    print(json.dumps({"status":"SOURCE_WRITTEN","successful_rows":len(generate(args.model,args.binary,args.donor_archive,args.historical_dir,args.model_preparation,args.output,args.blind_output,identity)[1])},sort_keys=True))
if __name__=="__main__": main()
