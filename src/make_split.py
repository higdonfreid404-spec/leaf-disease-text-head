"""python src/make_split.py  -- move the validation images listed in data/valid_images.txt from train/ to valid/."""
import shutil
from pathlib import Path
from common import ROOT, PLANTDOC

for sub in ['images', 'labels']:
    (PLANTDOC / 'valid' / sub).mkdir(parents=True, exist_ok=True)
for n in (ROOT / 'data/valid_images.txt').read_text().split():
    src = PLANTDOC / 'train/images' / n
    if src.exists():
        shutil.move(str(src), str(PLANTDOC / 'valid/images' / n))
        lbl = PLANTDOC / 'train/labels' / (Path(n).stem + '.txt')
        if lbl.exists():
            shutil.move(str(lbl), str(PLANTDOC / 'valid/labels' / lbl.name))
