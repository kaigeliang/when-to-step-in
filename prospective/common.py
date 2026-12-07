"""Small standard library read/write helpers for portable scoring."""
from pathlib import Path
import json,os
HERE=Path(__file__).resolve().parent
def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))
def save_json(path,value):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(tmp,path)
