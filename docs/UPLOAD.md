# 上传过滤（不把数据/权重/大文件推进仓库）

仓库只放**代码和文档**。数据、权重、训练输出、日志一律不进。

两道防线：

| 防线 | 文件 | 拦什么 |
|---|---|---|
| ① 忽略 | `.gitignore` | 让不该进的东西**根本不出现在 `git status` 里** |
| ② 检查 | `tools/check_upload.py` + `.githooks/pre-commit` | **真的读文件大小**，提交前拦截 |

为什么需要两道：`.gitignore` 只对**还没被跟踪**的文件生效。一旦有人用了
`git add -f`，或者文件在加规则之前就已经进了索引，`gitignore` 就完全不起作用了。
所以第二道必须真的去量文件。

---

## 一次性启用（每个 clone 都要做一次）

```bash
cd WM_CRONOS
git config core.hooksPath .githooks
```

`core.hooksPath` 是**本地配置**，不会被 clone 带过去。换机器/重新 clone 后要重新执行。

验证：

```bash
git config --get core.hooksPath     # 应该打印 .githooks
```

---

## 手动检查

```bash
# 只看已经 staged 的（和 pre-commit 做的事一样）
python tools/check_upload.py

# 全量：已跟踪 + 未跟踪且未被忽略
python tools/check_upload.py --all

# 收紧单文件上限到 2 MiB
python tools/check_upload.py --all --max-mb 2

# 看看规则都有哪些
python tools/check_upload.py --list-rules
```

通过时：

```
上传过滤通过（全量）：82 个文件，共 10.2 MB，单文件上限 10 MiB
```

有违规时（退出码 1）：

```
上传过滤失败（staged）：1 个文件不该进仓库

  ✗ data/lumiere_atlas/Patient-001/ct1.nii.gz  在受保护目录 data/ 下; 禁止的扩展名 .gz

怎么处理：
  1) 取消暂存：      git restore --staged <file>
  2) 确认已被忽略：  git check-ignore -v <file>
  3) 确实要提交：    git commit --no-verify   （不推荐）
  4) 该放别处：      数据放 data/（已忽略），权重放 runs/ 或服务器
```

---

## 规则

### 禁止的扩展名

| 类别 | 扩展名 |
|---|---|
| 影像/体积 | `.npy` `.npz` `.nii` `.dcm` `.mha` `.mhd` `.nrrd` `.mgz` `.mgh` `.h5` `.hdf5` |
| 序列化/表格 | `.pkl` `.pickle` `.joblib` `.feather` `.parquet` |
| 权重/检查点 | `.pt` `.pth` `.ckpt` `.safetensors` `.onnx` `.bin` `.msgpack` `.tfrecord` |
| 归档 | `.tar` `.tgz` `.zip` `.7z` `.gz` `.bz2` `.xz` |

### 受保护的顶层目录

`data/` `runs/` `outputs/` `checkpoints/`

### 单文件上限

默认 **10 MiB**（`--max-mb` 可改）。仓库里最大的文件是上游的两张演示 gif
（`assets/gt_hero.gif` 4.9 MiB、`assets/gt_hero_diff.gif` 3.8 MiB），
它们在白名单里，本来就属于上游。

### 明确允许

```
data/README.md            # 数据目录的说明，不含数据
assets/gt_hero.gif        # 上游 README 用的演示图
assets/gt_hero_diff.gif
```

---

## 行尾统一（`.gitattributes`）

这份文件保护"**第一笔提交是上游逐字节快照**"这个性质。

原因：如果某个 clone 的 `core.autocrlf=true`，Windows 上 checkout / commit 会把
LF 换成 CRLF，blob 一变，`git diff upstream/main` 立刻爆成几千行，
"只显示我们的改动"就失效了。

`.gitattributes` 显式规定文本文件一律 LF、二进制文件不转换，所以无论谁在哪台机器
提交，blob 都和上游一致。

验证（应该没有任何输出）：

```bash
git add --renormalize .
git status --porcelain
```

---

## 常见问题

**Q: 我 `git add` 了数据，但 `git status` 里看不到？**
A: 说明被 `.gitignore` 挡住了，正确。要确认是哪条规则：
`git check-ignore -v <file>`。

**Q: 我确实想提交一个大文件（比如一份小参考表）。**
A: 先 `python tools/check_upload.py --list-rules` 看它撞了哪条。
如果只是大小超限，用 `git commit --no-verify`；如果是扩展名/目录，改
`tools/check_upload.py` 里的 `ALLOW` 白名单**并在 PR 里说明理由**。

**Q: hook 说找不到 python 怎么办？**
A: hook 会打印警告然后放行（不锁死仓库）。装个 python 或手动跑检查。

**Q: 已经提交进去的大文件怎么清？**
A: 从索引移除但保留磁盘文件：
```bash
git rm -r --cached <path>
git commit -m "chore: drop <path> from index"
```
历史里仍然存在。要彻底从历史清除需要 `git filter-repo`，那会改写所有 commit hash，
**不要在这个仓库上做**（会破坏与上游的 tree 对应关系）。

---

## 当前状态

```
上传过滤通过（全量）：83 个文件，共 10.3 MB，单文件上限 10 MiB
```

82～83 个文件 = 上游 66 个 + 我们新增的文档 / 工具 / 探针。

---

## 提交时网络不稳怎么办

`pre-commit` 钩子只在本地跑，和网络无关。但 `git push` 会因为 github.com
时通时断而失败。用重试脚本：

```bash
sh tools/push.sh
```

详见 [docs/UPSTREAM.md](UPSTREAM.md) 的「网络实况」一节。
