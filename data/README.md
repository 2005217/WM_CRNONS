# data/ — 数据目录（**不入库**）

这个目录只是放数据和数据索引的约定位置，`.gitignore` 已经把里面的东西全排除了
（只保留本 README）。仓库里不放任何影像、npy、检查点。

## 期望的目录结构

```
data/
├── lumiere/                          # 原始 LUMIERE 发布（nii.gz）
│   └── Lumiere/
│       ├── patients.json
│       ├── images_registered/<Patient-Timepoint>/<Patient-Timepoint>_0000.nii.gz
│       ├── segmentations_registered/<Patient-Timepoint>.nii.gz
│       └── ratings.csv
│
├── trn_lumiere.npy                   # ← lumiere_prepare.py 生成
├── val_lumiere.npy
└── tst_lumiere.npy
```

`lumiere_prepare.py` 的路径由 `DATASET_LOCATION` 决定，用**绝对路径**：

```bash
export DATASET_LOCATION=/home/w/llc/wmgl/data/WM_CRONOS_data
python src/data_loaders/lumiere_prepare.py
```

它会把 `trn/val/tst_lumiere.npy` 直接写在 `$DATASET_LOCATION/` 下，
所以原始 `lumiere/` 目录和 3 个 npy 在**同一个目录**里。

## npy 的格式（自己造数据时照这个）

```python
# 一个 python list，按病人
cases = [
    {  # 病人 0
        0: (image_0, seg_0, week_0),      # image/seg: float32 (96, 96, 64)
        1: (image_1, seg_1, week_1),      # week: int，单位=周
        2: (image_2, seg_2, week_2),
    },
    {  # 病人 1
        ...
    },
]

import numpy as np
np.save("trn_lumiere.npy", cases[:50], allow_pickle=True)
np.save("val_lumiere.npy", cases[50:60], allow_pickle=True)
np.save("tst_lumiere.npy", cases[60:], allow_pickle=True)
```

⚠️ 要求和限制（来自 `lumiere_loader.py`）：

- 每个病人**至少 2 个时点**，否则该病人被丢掉（`len(patient) == 1` 直接 skip）。
- 每个时点必须是 3 元组 `(image, seg, week)`，长度不是 3 也会被丢掉。
- `image` 必须是 `np.ndarray` 且 `size > 0`。
- 时间会归一化成 `week / 255`（`self.max_time = 255`），所以 week 实际要落在 0–255。
- 划分是 `lumiere_prepare.py` 里写死的 `[:50] / [50:60] / [60:]`，
  **病人数不是 60+ 的时候必须改这三行**。

## 我们自己的队列在哪

服务器上（`w@10.69.37.183`）：

| 内容 | 路径 |
|---|---|
| MU-Glioma-Post 的 4 序列 160³ 裁剪 npz | `/home/w/llc/wmgl/data/data_v4crop/` |
| LUMIERE 的 MAISI latent（599 个） | `/home/w/llc/wmgl/runs/latents_lu/` |
| 合并索引 | `/home/w/llc/wmgl/runs/dataset_latent_v4.csv` |
| actions / context 表 | `/home/w/llc/wmgl/runs/`（`build_actions_v4.py` 的产物） |

⚠️ 这些是**病灶中心 160³ 的裁剪**，和 CRONOS 的**全脑 96×96×64** FOV 不同。
接 MU 之前要先决定用哪一种：全脑原始数据（如果服务器上还有）还是裁剪框（可比但不可跨论文引用）。
