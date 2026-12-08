# Leaf-level plant disease detection with a text-initialized recognition head and in-image aggregation

Code for *Leaf-level plant disease detection in field photographs with a text-initialized recognition head and in-image aggregation*.

## Setup

```bash
pip install -r requirements.txt
```

Download the raw PlantDoc v3 export in YOLO format from [Roboflow Universe](https://universe.roboflow.com/joseph-nelson/plantdoc/dataset/3) (CC BY 4.0), then:

```bash
export PLANTDOC=/path/to/PlantDoc-Roboflow   # folder with data.yaml, train/, test/
python src/make_split.py                     # validation split (data/valid_images.txt)
```

Make sure `data.yaml` lists `train/images`, `valid/images` and `test/images`.

## Usage

```bash
python src/train_detector.py yolo11n                       # Leaf Detector
python src/crop_leaves.py                                  # ground-truth leaf crops
for s in 0 1 2 3 4; do
  python src/train_recognizer.py --head phr --lr 2e-5 --seed $s --name phr_s$s
done
python src/evaluate.py --det runs/detectors/yolo11n/weights/last.pt phr_s0 phr_s1 phr_s2 phr_s3 phr_s4
```

Other settings from the paper:

- ConvNeXt-T baseline: `train_recognizer.py` without `--head`.
- Class-name head and random head: `--head name` and `--head rand`.
- Frozen head: `--freeze_head 1`.
- No aggregation: `evaluate.py --alpha 1`.
- Comparators: `train_detector.py {yolo11x,yolov8s,yolov10s,rtdetr-l}`.

Symptom phrases are in `data/symptoms.json`; their sources are listed in Online Resource 1 of the paper.


## License

AGPL-3.0. The PlantDoc images are distributed by Roboflow under CC BY 4.0.
