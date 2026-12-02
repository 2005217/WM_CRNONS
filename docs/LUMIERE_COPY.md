# 拷 LUMIERE 原始数据到新服务器

结论先说：**要 DeepBraTumIA atlas 那 4 个序列 + 分割 mask，加 2 个 CSV。不要 HD-GLIO，不要 native 原始序列。**

---

## 1. 为什么是这几个（不是整个 zip）

上游 CRONOS 的 `lumiere_prepare.py` 读的是 `lumiere/Lumiere/images_registered/`，
那是**另一份分发**，我们没有。我们手上的是 Figshare 的 `Imaging-v202211.zip`（32.57 GB）。

那份 zip 里只有 **DeepBraTumIA 的 `atlas/` 产品**满足两个条件：

1. **所有病人、所有时点共用同一个网格**（182×218×182 @1mm，MNI 空间）——
   这正是 CRONOS 说的 "registered"；不共用网格就没法做体素空间的速度场。
2. **已经剥颅骨**（LUMIERE 论文：*"All imaging data were skull-stripped"*）。

`native/` 树不能用：同一个时点里 4 个模态分辨率都不一样
（CT1 1mm 各向同性 vs FLAIR 0.688×0.688×4.8mm）。
`HD-GLIO-AUTO/registered/` 也不行：6mm 层厚。

所以需要的文件是：

```
Imaging/Patient-###/week-NNN[-M]/DeepBraTumIA-segmentation/atlas/
├── skull_strip/
│   ├── ct1_skull_strip.nii.gz      ← 增强 T1（CRONOS 单通道默认用这个）
│   ├── t1_skull_strip.nii.gz       ← 平扫 T1
│   ├── t2_skull_strip.nii.gz       ← T2
│   └── flair_skull_strip.nii.gz    ← FLAIR
└── segmentation/
    └── seg_mask.nii.gz             ← 标签 1=增强 2=坏死/非增强 3=水肿
```

外加（很小，各 31 KB / 364 KB）：

```
LUMIERE-ExpertRating-v202211.csv    RANO 专家评级（疾病状态 + 评级理由）
LUMIERE-MRinfo.csv                  采集参数
```

### 哪个序列？——4 个都拷，单通道先跑 CT1

- **CRONOS 原版只吃 1 个通道**（`_0000`，代码里没写是哪个序列）。选 **CT1（增强 T1）**，
  因为 RANO 的疗效判定本来就基于增强 T1 上的可测量病灶。
- **我们自己的模型要 4 通道**（和 MU 对齐：`t1c, t1n, t2f, t2w` ↔ LUMIERE `ct1, t1, flair, t2`，
  注意 **flair 和 t2 顺序是反的**）。现在一次拷全，省得以后再传一次。

---

## 2. 在**旧服务器**上执行

### 2.0 先确认东西在哪、空间够不够

```bash
ls -lh ~/data/LUMIERE/ 2>/dev/null
find ~ -maxdepth 5 -name 'Imaging-v202211.zip' 2>/dev/null
df -h ~
```

zip 应该是 **32,565,467,707 字节**，md5 `b2708d297badd245c8c8cbbb91fdda40`。

### 2.1 只解压 atlas 子树

```bash
mkdir -p ~/lumiere_atlas

unzip -o -q ~/data/LUMIERE/Imaging-v202211.zip \
  'Imaging/*/DeepBraTumIA-segmentation/atlas/*' \
  -d ~/lumiere_atlas
```

只解这一个 glob 比全解快得多（全解约 45–50 GB，这一步大约 1/5）。

### 2.2 立刻体检

```bash
du -sh ~/lumiere_atlas
find ~/lumiere_atlas -name '*_skull_strip.nii.gz' | wc -l   # 期望 ≈ 599×4 = 2396
find ~/lumiere_atlas -name 'seg_mask.nii.gz'        | wc -l   # 期望 ≈ 599
find ~/lumiere_atlas -maxdepth 3 -type d | head
```

四个数字对不上就先别传，把输出发我。

### 2.3 传给新服务器

把 `NEW` 换成新服务器地址：

```bash
NEW=user@new-host

# atlas 树（主要体积）
rsync -avP --partial ~/lumiere_atlas/ \
      $NEW:~/llc/wmgl/data/lumiere_atlas/

# 两个 CSV
ssh $NEW 'mkdir -p ~/llc/wmgl/data/lumiere'
rsync -avP ~/data/LUMIERE/LUMIERE-ExpertRating-v202211.csv \
           ~/data/LUMIERE/LUMIERE-MRinfo.csv \
      $NEW:~/llc/wmgl/data/lumiere/
```

**没有 rsync 的兜底**（同样能续传，断了重跑）：

```bash
tar -C ~/lumiere_atlas -cf - . \
  | ssh $NEW 'mkdir -p ~/llc/wmgl/data/lumiere_atlas && tar -C ~/llc/wmgl/data/lumiere_atlas -xf -'
```

**如果两台机器之间直连很慢**，也可以只传 zip（一个文件，rsync 续传最省事），
我们的转换脚本能直接读 zip，不用解压：

```bash
rsync -avP --partial ~/data/LUMIERE/Imaging-v202211.zip \
      $NEW:~/llc/wmgl/data/lumiere/
```

---

## 3. 在**新服务器**上验证

```bash
cd ~/llc/WM_CRONOS          # 或 git clone 下来的目录

# 1) 结构体检（不转换，几秒）
python tools/lumiere_atlas_to_npy.py --src ~/llc/wmgl/data/lumiere_atlas --list
```

期望输出大致是：

```
patients             : 91
timepoints           : 599
  ct1_skull_strip    : 599
  t1_skull_strip     : 599
  t2_skull_strip     : 599
  flair_skull_strip  : 599
  seg_mask           : 599
usable (4 mod + seg) : 599
```

```bash
# 2) 冒烟：只转 5 个时点
python tools/lumiere_atlas_to_npy.py \
  --src ~/llc/wmgl/data/lumiere_atlas --out /tmp/lu_smoke --limit 5

# 3) 正式转换（单通道 CT1，默认 70/15/15 病人级划分）
python tools/lumiere_atlas_to_npy.py \
  --src ~/llc/wmgl/data/lumiere_atlas \
  --out ~/llc/wmgl/data/lumiere_cronos \
  --modality ct1

# 4) 跑 CRONOS，零代码改动
export DATASET_LOCATION=~/llc/wmgl/data/lumiere_cronos
python src/train.py --config configs/lumiere.yaml
```

转换脚本产出的就是上游要的 `trn/val/tst_lumiere.npy`，
**CRONOS 的 `src/` 一行都不用改**——这个契约有自测钉住：

```bash
python tools/_selftest_loader_contract.py   # 用上游真实的 LumiereDataset 读我们产的 npy
```

体积参考：npy 每个时点 `img(96,96,64) float32 + seg 同形状` ≈ 4.7 MB，
599 个时点 ≈ **2.8 GB**。

---

## 4. 和上游的差异（写在 `prepare_meta.json` 里）

| 项 | 上游 | 我们 | 为什么 |
|---|---|---|---|
| 源 | `images_registered/`（他们的分发） | DeepBraTumIA `atlas/` | 我们只有 Figshare 那份；atlas 同样是配准+剥颅骨的共用网格 |
| 归一化 | `filter_and_normalize`（1–99 百分位截断 + minmax 到 [0,1]） | **逐字复用同一个函数** | 保持可比 |
| 尺寸 | `zoom(..., 96×96×64)` | 同一个调用、同一个默认插值阶数 | 保持可比 |
| 分割 resize | scipy 默认 `order=3`（会产生小数标签） | `order=0` 最近邻 | 小数标签对 Dice/CE 是错的；上游只把它用于可选的 ROI 加权 MSE（默认权重 0） |
| 同周重复扫描 | 全保留（`week-044` 与 `week-044-2` 都是第 44 周 → 时间相同） | 每个 (病人, 周) 只留一个 | 时间相同会让流匹配的插值退化；`--keep-dupes` 可恢复上游行为 |
| 划分 | 写死 `[:50]/[50:60]/[60:]` | 病人级 70/15/15（`--split cronos` 可模拟上游计数） | 不知道上游的病人排序 |

---

## 5. 自己打包的话，正确的 file list

支持三种输入：目录、`Imaging-v202211.zip`、`*.tar.gz`（**不用先解压**）。

如果自己打 tar.gz，只要满足两件事：

1. 路径里**同时出现病人编号和 `week-NNN`**（脚本靠这两个推断病人和时间）；
2. 每个时点目录下有 `{ct1,t1,t2,flair}_skull_strip.nii.gz` + `seg_mask.nii.gz`。

最小可用打包：

```bash
cd ~/data && tar czf lumiere_skullstrip.tar.gz \
  --transform 's|^Imaging/||' \
  Imaging/*/*/DeepBraTumIA-segmentation/atlas/skull_strip/*_skull_strip.nii.gz \
  Imaging/*/*/DeepBraTumIA-segmentation/atlas/segmentation/seg_mask.nii.gz
```

体检（不落地、不解压，直接读 tar）：

```bash
python tools/lumiere_atlas_to_npy.py --src ~/data/lumiere_skullstrip.tar.gz --list
```

期望看到：

```
patients             : 91
timepoints           : 599
  ct1_skull_strip    : 599
  t1_skull_strip     : 599
  t2_skull_strip     : 599
  flair_skull_strip  : 599
  seg_mask           : 599
usable (4 mod + seg) : 599
```

`seg_mask : 0` 就是缺分割——这时只能 `--no-seg`（全零 mask）跑**纯图像预测**，
分割损失和 Dice 评测都失效。

---

## 6. MU 那边的情况（需要你确认）

CRONOS 是**全脑体素空间**，而我们现在 MU 的数据 `data_v4crop` 是**病灶中心 160³ 裁剪框**，
FOV 和 LUMIERE 的全脑对不上，不能直接喂。

所以 MU 要先解决数据源：

- **如果还有 MU 全脑配准后的原图**（`prep_v4.py` 裁剪之前的那一步）→ 拷过来，我写 `mu_atlas_to_npy.py`
- **如果没有** → 第一阶段只在 LUMIERE 上跑 CRONOS baseline，MU 留作后续外部验证

这一条只有你能确认。
