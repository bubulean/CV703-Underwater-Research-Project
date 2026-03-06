# Datasets & Cleanup
To download the datasets:

- [DUO Dataset](https://github.com/chongweiliu/DUO)
- [RUOD Dataset](https://github.com/xiaoDetection/RUOD)
### Removing Duplicates In The Dataset (w/ Threshold = 4)
RUOD has around 3k images that are in DUO as well. So, we need to filter those out first. Run this code:
```py
python tests/filter_ruod_overlap.py \
  --ruod_root src/data/RUOD \
  --exact_csv reports/duo_ruod_phash_matches_exact.csv \
  --out_root src/data/RUOD_filtered
```

Then verify that there are no longer any exact-duplicates:
```python
python tests/dedup_phash.py \
  --a src/data/duo/DUO/images \
  --b src/data/RUOD_filtered/RUOD_pic \
  --threshold 4 \
  --out reports/duo_ruod_filtered_phash
```
Then remove any near-duplicate:
```python
python tests/filter_ruod_overlap.py \
  --ruod_root src/data/RUOD_filtered \
  --exact_csv reports/duo_ruod_filtered_phash_matches_exact.csv \
  --near_csv reports/duo_ruod_filtered_phash_matches_near.csv \
  --remove_near --near_thr 4 \
  --out_root src/data/RUOD_filtered_v2
```

Then verify again that there are no longer any near-duplicates:
```python
python tests/dedup_phash.py \
  --a src/data/duo/DUO/images \
  --b src/data/RUOD_filtered_v2/RUOD_pic \
  --threshold 4 \
  --out reports/duo_ruod_filtered_v2_phash
```

### Converting Annotations from COCO to YOLO
- For DUO:
```py
python src/utils/coco_to_yolo.py \
  --coco src/data/duo/DUO/annotations/instances_train.json \
  --images_dir src/data/duo/DUO/images/train \
  --out_labels src/data/duo/DUO/labels/train \
  --id_mode contiguous0

python src/utils/coco_to_yolo.py \
  --coco src/data/duo/DUO/annotations/instances_test.json \
  --images_dir src/data/duo/DUO/images/test \
  --out_labels src/data/duo/DUO/labels/test \
  --id_mode contiguous0
```

- For RUOD:
```py
python src/utils/coco_to_yolo.py \
  --coco src/data/RUOD_filtered_v2/RUOD_ANN/instances_train.json \
  --images_dir src/data/RUOD_filtered_v2/RUOD_pic/train \
  --out_labels src/data/RUOD_filtered_v2/labels/train \
  --id_mode contiguous0

python src/utils/coco_to_yolo.py \
  --coco src/data/RUOD_filtered_v2/RUOD_ANN/instances_test.json \
  --images_dir src/data/RUOD_filtered_v2/RUOD_pic/test \
  --out_labels src/data/RUOD_filtered_v2/labels/test \
  --id_mode contiguous0
```
//////////////

[REMOVE LATER] We are no longer using these, but im keeping here just in case: 
- [URPC Dataset](https://www.kaggle.com/datasets/lywang777/urpc2020)

- [UVOT400 Dataset](https://github.com/BasitAlawode/UVOT400?tab=readme-ov-file#our-dataset-uvot400)