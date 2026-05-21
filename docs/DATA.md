# ISIC 2020 dataset

Download from the official challenge page:

- https://challenge2020.isic-archive.com/
- Kaggle mirror: https://www.kaggle.com/c/siim-isic-melanoma-classification/data

Expected layout after extraction:

```
data/
├── train/                  # 33,126 JPGs
├── test/                   # 10,982 JPGs
├── train.csv               # columns: image_name, target, ...
└── test.csv
```

## Generating train / val split

```python
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/train.csv").rename(columns={"image_name": "image"})
tr, va = train_test_split(df, test_size=0.1, stratify=df.target, random_state=42)
tr.to_csv("data/train_split.csv", index=False)
va.to_csv("data/val.csv", index=False)
```

## License & ethics

The ISIC archive is released under the **CC BY-NC 4.0** license — non-commercial research only.
This project follows that restriction and is **not** intended for clinical or commercial deployment.
