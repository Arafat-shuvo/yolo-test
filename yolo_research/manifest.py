"""Write experiment provenance manifests."""
from pathlib import Path
import hashlib,json,platform,subprocess,datetime

def sha256_file(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def create_manifest(config: dict, dataset_path=None, output="run_manifest.json"):
    manifest={"created_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "python":platform.python_version(),"platform":platform.platform(),"config":config}
    if dataset_path: manifest["dataset"]={"path":str(dataset_path),"sha256":sha256_file(dataset_path) if Path(dataset_path).is_file() else None}
    try: manifest["git_commit"]=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    except Exception: manifest["git_commit"]=None
    Path(output).write_text(json.dumps(manifest,indent=2,default=str));return manifest
