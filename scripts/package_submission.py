"""Собрать переносимый архив без окружения, git и временных файлов."""
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parents[1]
repo=ROOT/"third_party/DyT"
source=repo/"dynamic_tanh.py"
if (repo/".git").exists():
    commit=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
    subprocess.check_call(["git","-C",str(repo),"diff","--exit-code","--","dynamic_tanh.py"])
else:
    # GitHub-копия содержит vendored source без вложенного репозитория.
    provenance=json.loads((ROOT/"source_provenance.json").read_text())
    commit=provenance["commit"]
    assert hashlib.sha256(source.read_bytes()).hexdigest()==provenance["author_file_sha256"], "Author source was modified"
(ROOT/"source_provenance.json").write_text(json.dumps({
    "repository":"https://github.com/jiachenzhu/DyT", "commit":commit,
    "author_file":"third_party/DyT/dynamic_tanh.py",
    "author_file_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
    "author_file_modified":False, "license":"MIT",
    "executed":"DynamicTanh and convert_ln_to_dyt in TinyViT, 3 seeds on MNIST",
    "not_executed":"Original ImageNet main.py/engine.py pipeline",
},indent=2))
skip={".build",".git",".venv","__pycache__",".ipynb_checkpoints",".DS_Store","checkpoints"}
def include(f):
    rel=f.relative_to(ROOT)
    # Корневой пустой checkpoints исключается, но обученные модели в results/main нужны.
    if any(p in (skip-{"checkpoints"}) or p.startswith(".chart-data-") for p in rel.parts):return False
    if f.name==".env" or (f.name.startswith(".env.") and f.name!=".env.example"):return False
    if rel.parts[0]=="checkpoints":return False
    if rel.parts[:2]==("results","smoke") or rel.name=="smoke.log":return False
    return f.is_file()
files=sorted(f for f in ROOT.rglob('*') if include(f) and f.name!='MANIFEST.sha256')
manifest=''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(ROOT))+'\n' for f in files)
(ROOT/"MANIFEST.sha256").write_text(manifest)
files.append(ROOT/"MANIFEST.sha256")
target=ROOT.parent/(ROOT.name+"_submission.zip")
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for f in files:z.write(f,arcname=str(Path(ROOT.name)/f.relative_to(ROOT)))
with zipfile.ZipFile(target) as z:
    assert z.testzip() is None
print(json.dumps({"archive":str(target),"files":len(files),"bytes":target.stat().st_size,
                  "sha256":hashlib.sha256(target.read_bytes()).hexdigest()},indent=2,ensure_ascii=False))
