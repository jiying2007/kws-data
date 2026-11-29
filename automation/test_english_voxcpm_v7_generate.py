from __future__ import annotations
import hashlib, io, json, tempfile, unittest, wave, zipfile
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

import english_voxcpm_v7_generate as gen
import english_voxcpm_v7_history as history


def wav16(pcm=b"\x10\x00"*8000):
    out=io.BytesIO()
    with wave.open(out,"wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(pcm)
    return out.getvalue()


def zip_write(path, members):
    with zipfile.ZipFile(path,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for name,raw in members.items(): z.writestr(name,raw)
    raw=path.read_bytes()
    return {"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest()}


class VoxCPMV7SourceTests(unittest.TestCase):
    def test_source_only_plan_has_no_model_calls(self):
        result=gen.source_check()
        self.assertEqual(result["status"],"SOURCE_ONLY")
        self.assertEqual(result["base_tts_calls"],4)
        self.assertEqual(result["final_audio_rows"],12)
        self.assertFalse(result["training_allowed"])
        self.assertFalse(result["calibration_locked_bytes_opened"])

    def test_wav_quality_is_recomputed_from_pcm(self):
        pcm=b"\x10\x00"*8000
        raw=wav16(pcm)
        measured,n,q=gen.inspect_wav(raw)
        self.assertEqual(measured,pcm)
        self.assertEqual(n,8000)
        self.assertGreater(q["rms"],0)
        self.assertEqual(q["rail_fraction"],0)

    def test_safe_relative_paths_reject_escape(self):
        self.assertEqual(gen.within("/tmp/root","rows/a.wav"),Path("/tmp/root/rows/a.wav"))
        for name in ("../secret.wav","/etc/passwd","rows\\secret.wav","rows//a.wav"):
            with self.assertRaises(ValueError): gen.within("/tmp/root",name)

    def test_historical_index_opens_only_metadata_members(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); metadata_dir=root/"history"; metadata_dir.mkdir()
            artifacts={}
            for aid in (101,102,103):
                p=metadata_dir/(str(aid)+".zip")
                raw=json.dumps({"rows":[{"id":str(aid),"pcm_sha256":f"{aid:064x}",
                    "clone_reference_pcm_sha256":f"{aid+100:064x}"}]}).encode()
                meta=zip_write(p,{"MANIFEST.json":raw,"audio/sealed.wav":b"must-not-open"})
                artifacts[aid]=meta
            p=metadata_dir/"104.zip"
            meta=zip_write(p,{"audio/train/COMPLETED.json":json.dumps({"id":"train","pcm_sha256":"a"*64}).encode(),
                "audio/locked-test/COMPLETED.json":json.dumps({"id":"locked","pcm_sha256":"b"*64}).encode(),
                "audio/locked-test/audio.wav":b"must-not-open"})
            artifacts[104]=meta
            donor=root/"donor.zip"
            donor_meta=zip_write(donor,{"MANIFEST.json":json.dumps({"rows":[{"id":"d","joined_pcm_sha256":"c"*64,
                "components":[{"id":"c1","pcm_sha256":"d"*64}]}]}).encode(),"wav/locked.wav":b"must-not-open"})
            with patch.dict(history.ARTIFACTS,{
                101:{"bytes":artifacts[101]["bytes"],"sha256":artifacts[101]["sha256"],"kind":"manifest"},
                102:{"bytes":artifacts[102]["bytes"],"sha256":artifacts[102]["sha256"],"kind":"manifest"},
                103:{"bytes":artifacts[103]["bytes"],"sha256":artifacts[103]["sha256"],"kind":"manifest"},
                104:{"bytes":artifacts[104]["bytes"],"sha256":artifacts[104]["sha256"],"kind":"completed-json"}}), \
                 patch.object(history,"DONOR",donor_meta), \
                 patch.object(history,"ARTIFACTS",{
                101:{"bytes":artifacts[101]["bytes"],"sha256":artifacts[101]["sha256"],"kind":"manifest"},
                102:{"bytes":artifacts[102]["bytes"],"sha256":artifacts[102]["sha256"],"kind":"manifest"},
                103:{"bytes":artifacts[103]["bytes"],"sha256":artifacts[103]["sha256"],"kind":"manifest"},
                104:{"bytes":artifacts[104]["bytes"],"sha256":artifacts[104]["sha256"],"kind":"completed-json"}}):
                original=zipfile.ZipFile.read; opened=[]
                def record(z,name,*a,**k):
                    opened.append(name); return original(z,name,*a,**k)
                with patch.object(zipfile.ZipFile,"read",record):
                    index=history.collect(metadata_dir,donor)
                self.assertFalse(index["audio_members_opened"])
                self.assertTrue(all(name.endswith(".json") for name in opened))
                self.assertNotIn("audio/locked-test/audio.wav",opened)
                self.assertNotIn("audio/sealed.wav",opened)
                self.assertIn("d"*64,index["hashes"])
                self.assertIn("c"*64,index["hashes"])

    def test_duplicate_pcm_stops_pilot(self):
        index={"unique_pcm_hashes":1,"hashes":{"a"*64:["old-artifact:row"]}}
        result=history.compare([
            {"id":"new-1","generation_status":"success","pcm_sha256":"a"*64},
            {"id":"new-2","generation_status":"success","pcm_sha256":"b"*64},
            {"id":"new-3","generation_status":"success","pcm_sha256":"b"*64}],index)
        self.assertEqual(result["status"],"STOP_DUPLICATE_PCM")
        self.assertEqual(result["duplicate_count"],2)


if __name__=="__main__":
    unittest.main()
