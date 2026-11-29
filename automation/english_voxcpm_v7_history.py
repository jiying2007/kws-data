"""Metadata-only historical PCM duplicate gate. Never reads audio members."""
from __future__ import annotations
import hashlib,json,zipfile
from pathlib import Path

ARTIFACTS={
 14422271973:{"bytes":4505217,"sha256":"26396073f5be2f91e35575bedb586737405162388e32bfe85633ed3d796a9583","kind":"manifest"},
 14429578824:{"bytes":3359173,"sha256":"34cf7879f974f62c9f6046a72a964002f30bf59d2186a423ac382a76ff69d0e9","kind":"manifest"},
 14434542792:{"bytes":3362081,"sha256":"d1f75716fefd954d59c3289c37e7e6670965ee98917436676896312e4b781aa1","kind":"manifest"},
 15198755523:{"bytes":9065050,"sha256":"f07f1f1db965838aa470a2c0cae25a2110def8296a6e990bac602c53a854dcdf","kind":"completed-json"},
}
DONOR={"bytes":652901,"sha256":"8b86b46759f6f2bd084cd37e1c804c72058fe52ec57f6c221c912eeca96092e5"}

def need(v,c):
    if not v: raise ValueError(c)
def sha(b): return hashlib.sha256(b).hexdigest()
def file_sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()
def add(out,value,origin):
    if isinstance(value,str) and len(value)==64 and all(c in "0123456789abcdef" for c in value):
        out.setdefault(value,[]).append(origin)
def collect_manifest(z,out,origin):
    raw=z.read("MANIFEST.json")
    x=json.loads(raw)
    for row in x.get("rows",[]):
        add(out,row.get("pcm_sha256"),origin+":"+str(row.get("id","row")))
        add(out,row.get("native_pcm_sha256"),origin+":"+str(row.get("id","row"))+":native")
        add(out,row.get("clone_reference_pcm_sha256"),origin+":"+str(row.get("id","row"))+":clone-ref")
        for component in row.get("components",[]) if isinstance(row.get("components"),list) else []:
            add(out,component.get("pcm_sha256"),origin+":"+str(component.get("id","component")))
    for row in x.get("rows",[]):
        add(out,row.get("joined_pcm_sha256"),origin+":"+str(row.get("id","row"))+":joined")
def collect(history_dir,donor_archive):
    history_dir=Path(history_dir); out={}
    for artifact_id,meta in ARTIFACTS.items():
        path=history_dir/(str(artifact_id)+".zip")
        need(path.is_file() and not path.is_symlink(),"HISTORICAL_ARTIFACT_PRESENT:"+str(artifact_id))
        need(path.stat().st_size==meta["bytes"] and file_sha(path)==meta["sha256"],
             "HISTORICAL_ARTIFACT_IDENTITY:"+str(artifact_id))
        with zipfile.ZipFile(path,"r") as z:
            if meta["kind"]=="manifest":
                need("MANIFEST.json" in z.namelist(),"HISTORICAL_MANIFEST:"+str(artifact_id))
                collect_manifest(z,out,str(artifact_id))
            else:
                # Only completed JSON receipts are opened. No WAV/PCM member is read.
                names=[n for n in z.namelist() if n.startswith("audio/") and n.endswith("/COMPLETED.json")]
                need(len(names)>=1,"HISTORICAL_COMPLETION_METADATA:"+str(artifact_id))
                for name in names:
                    x=json.loads(z.read(name))
                    add(out,x.get("pcm_sha256"),str(artifact_id)+":"+str(x.get("id",name)))
    donor_archive=Path(donor_archive)
    need(donor_archive.is_file() and donor_archive.stat().st_size==DONOR["bytes"]
         and file_sha(donor_archive)==DONOR["sha256"],"DONOR_ARTIFACT_IDENTITY")
    with zipfile.ZipFile(donor_archive,"r") as z:
        collect_manifest(z,out,"14406282094")
    return {"schema":"english-voxcpm-v7-historical-pcm-index-v1",
      "artifact_ids":[*ARTIFACTS.keys(),14406282094],"unique_pcm_hashes":len(out),
      "metadata_members_opened":"MANIFEST.json and audio/*/COMPLETED.json only",
      "audio_members_opened":False,"hashes":out}
def compare(rows,index):
    historical=index["hashes"]; seen={}; duplicates=[]
    for row in rows:
        if row.get("generation_status")!="success": continue
        value=row["pcm_sha256"]
        if value in historical: duplicates.append({"id":row["id"],"pcm_sha256":value,
          "duplicate_of":historical[value]})
        if value in seen: duplicates.append({"id":row["id"],"pcm_sha256":value,
          "duplicate_of":["same-pilot:"+seen[value]]})
        seen[value]=row["id"]
    return {"status":"PASS_NO_DUPLICATES" if not duplicates else "STOP_DUPLICATE_PCM",
      "historical_unique_hashes":index["unique_pcm_hashes"],"new_successful_rows":len(seen),
      "duplicate_count":len(duplicates),"duplicates":duplicates,
      "historical_audio_members_opened":False}
