import os,json
from pathlib import Path
ROOT=Path(os.environ.get('CAMPR_ROOT',Path(__file__).resolve().parent)).resolve()
OUT=ROOT/'outputs'
OUT.mkdir(parents=True,exist_ok=True)
def save_json(path, data):
    tmp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(path)
