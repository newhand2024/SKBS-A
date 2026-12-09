"""Install model entry points into the historical experiment directory layout.

Run preprocessing first. Existing entry points are never overwritten.
This creates no datasets or model weights.
"""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=Path(os.environ.get('SKBS_WORKSPACE',str(ROOT/'workspace'))).resolve()
for source,target in [
 ('train_insdn.py','experiments/insdn_original_shap_20261106T114718947350Z/train_insdn_hybrid7_20261109.py'),
 ('train_aseados.py','experiments/aseados_hybrid7_20261112a/train.py')]:
 dest=BASE/target
 text=(ROOT/'code'/source).read_text(encoding='utf-8')
 text=text.replace('CODE=Path(__file__).resolve().parent',f'CODE=Path({str(ROOT/"code")!r})')
 dest.parent.mkdir(parents=True,exist_ok=True)
 if dest.exists():
  if dest.read_text(encoding='utf-8')!=text:raise FileExistsError(dest)
 else:dest.write_text(text,encoding='utf-8')
 print(dest)
