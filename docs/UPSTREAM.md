# 上游参考（Upstream reference）

| 项 | 值 |
|---|---|
| 仓库 | `MIC-DKFZ/Longitudinal4DMed` |
| 地址 | https://github.com/MIC-DKFZ/Longitudinal4DMed |
| 许可证 | Apache-2.0（`license.txt`） |
| pin 的 commit | `856a1360dcbdb1e89fb9c847b3cc28748b7dc11f` |
| commit 日期 | 2026-10-02 |
| commit 标题 | `readme update and CronosFlex` |
| 上游 tree hash | `79fc7c5930f72c08e3a769a97f3f0d958af598c1` |
| 本仓库基线 commit | `vendor: CRONOS (MIC-DKFZ/Longitudinal4DMed) @ 856a136, byte-exact tree` |

## 论文

```bibtex
@misc{disch2025cronoscontinuoustimereconstruction,
      title={CRONOS: Continuous Time Reconstruction for 4D Medical Longitudinal Series},
      author={Nico Albert Disch and Saikat Roy and Constantin Ulrich and Yannick Kirchhoff and
              Maximilian Rokuss and Robin Peretzke and Daniel Zimmerer and Klaus Maier-Hein},
      year={2025}, eprint={2512.16577}, archivePrefix={arXiv}, primaryClass={cs.CV},
      url={https://arxiv.org/abs/2512.16577}}

@misc{disch2025temporalflowmatchinglearning,
      title={Temporal Flow Matching for Learning Spatio-Temporal Trajectories in 4D Longitudinal Medical Imaging},
      author={Nico Albert Disch and Yannick Kirchhoff and Robin Peretzke and Maximilian Rokuss and
              Saikat Roy and Constantin Ulrich and David Zimmerer and Klaus Maier-Hein},
      year={2025}, eprint={2508.21580}, archivePrefix={arXiv}, primaryClass={cs.CV},
      url={https://arxiv.org/abs/2508.21580}}
```

## remote（已配好）

```
upstream  https://github.com/MIC-DKFZ/Longitudinal4DMed.git
mirror    https://gh-proxy.com/https://github.com/MIC-DKFZ/Longitudinal4DMed.git
```

`refs/remotes/upstream/main` **已经 fetch 好了**（指向 `856a136`），所以现在离线也能直接跑 `git diff upstream/main`。

## 拉取上游更新

```bash
# 直连 GitHub（本机被墙，必须走代理，见下）
git fetch upstream main

# 走镜像（不依赖本机代理，但要靠镜像站活着）
git fetch mirror main:refs/remotes/upstream/main

# 完全不联网：用本地全量克隆
git fetch D:\WM_NESDE\refs\up_gpcom main:refs/remotes/upstream/main
```

### 传输参数（已写进本仓库 `.git/config`）

| 配置 | 值 | 为什么 |
|---|---|---|
| `http.sslBackend` | `openssl` | 这台机器 Windows schannel 后端坏了，报 `SEC_E_NO_CREDENTIALS` |
| `http.version` | `HTTP/1.1` | 默认 HTTP/2 走镜像会 `curl 92 HTTP/2 stream not closed cleanly` 断流 |

**`http.proxy` 故意不写进仓库配置**：这台机器到 github.com 的路三天两头变，
写死任何一条都会在它挂掉时让所有 git 命令直接失败。用 `tools/push.sh` 轮换重试。

### 网络实况（会变，每次先探一遍）

2026-12-02 一天之内就出现了**三种**状态：

| 状态 | 现象 | 能用的路 |
|---|---|---|
| A | 本地代理 `127.0.0.1:65533` 活着 | 走代理，一次就成 |
| B | 代理挂了（`connect_ex=10061` 拒绝连接），直连被 reset | ✅ **直接重试，第 4 次成功** |
| C | 代理挂了，`github.com:443` TCP 都超时，但 `api.github.com` 一直通 | 等 / 换网络 / 走 SSH |

三条实测结论：

| 目标 | 结果 |
|---|---|
| `api.github.com` | ✅ **一直通**（不受影响） |
| `github.com:443` | ⚠️ 时通时断：`Connection was reset` / 超时 21s / 偶尔直接成功 |
| `127.0.0.1:65533` | ⚠️ 时活时死；挂了会报 `Failed to connect ... via 127.0.0.1` |
| `ssh.github.com:443` | ✅ **通**（`Permission denied (publickey)` = 握手成功，只差没配密钥） |
| `gh-proxy.com` | ⚠️ 时通时断；只适合读（clone/fetch），**不能 push** |
| `ghproxy.net` + HTTP/2 | ❌ `fetch-pack` 阶段 `early EOF` |

### 所以：push / fetch 用这个脚本

```bash
sh tools/push.sh              # push main
sh tools/push.sh --fetch      # 只 fetch
TRIES=20 SLEEP=15 sh tools/push.sh
```

它按 `默认配置 → 强制直连 → 直连+HTTP1.1` 轮换，最多 8 轮，
并把三种典型失败翻译成一句人话（代理不通 / 被重置 / TLS 后端问题）。

> ⚠️ 这个文档前面的版本说 `127.0.0.1:65533` 是"活代理、唯一正路"，半天后它就挂了。
> 所以**不要把这个结论当永久事实**：答案取决于你读它的时候网络是什么状态。

### 探一下当前哪个通

```powershell
Test-NetConnection 127.0.0.1 -Port 65533 -InformationLevel Quiet   # 本地代理（PowerShell）
Test-NetConnection github.com -Port 443 -InformationLevel Quiet    # 直连
Test-NetConnection ssh.github.com -Port 443 -InformationLevel Quiet # SSH over 443
```

```bash
# 只看 git 自己的判断（跨平台）
git -c http.proxy= ls-remote --heads origin
```

### 代理死活不稳定时，SSH 是更稳的备选

`ssh.github.com:443` 实测能握手。配一次就能摆脱代理：

```bash
ssh-keygen -t ed25519 -C "wm_cronos"
cat ~/.ssh/id_ed25519.pub          # 贴到 https://github.com/settings/keys
printf 'Host github.com\n  HostName ssh.github.com\n  Port 443\n  User git\n' >> ~/.ssh/config
git remote set-url origin git@github.com:2005217/WM_CRNONS.git
```

## 本地参考克隆

| 路径 | 内容 | 用途 |
|---|---|---|
| `D:\WM_NESDE\refs\up_gpcom` | **完整历史**（38 commit），HEAD = `856a136` | 离线 fetch 源；可以做 `git log`/`git blame` |
| `D:\WM_NESDE\refs\Longitudinal4DMed` | `--depth 1` 浅克隆 | 只读对照；**不要在里面开发**（浅克隆推不出去，且 `core.autocrlf=true` 让工作区是 CRLF、blob 是 LF） |

> 本仓库的基线提交是从 **git blob 逐字节导出**的，不是 copy 工作区 —— 原因就是那个 `core.autocrlf`。
> 已验证：`src/`、`configs/`、`laugen/`、`assets/` 四个子树的 tree hash 与上游完全一致。

## 看我们改了什么

这是我们保留逐字节快照的**唯一目的**：

```bash
git fetch upstream                      # 或上面那条 mirror 命令
git diff upstream/main --stat           # 只有我们的改动
git diff upstream/main                  # 逐行
```

## 同步策略

1. `git diff upstream/main` 看清楚上游改了什么
2. 新建分支合并：`git switch -c sync/upstream-YYYYMM` → `git merge upstream/main`
3. 解决冲突后跑 `python src/train.py --dummy --device cpu --debug` 冒烟
4. 合并回 `main`，并在 `WMGL.md` §6 的改动表里补一行

不要用 `git pull` 直接覆盖 `main`——`main` 上带着我们的改动，先看 diff 再合。

## 上一版参考仓库（只读，不要改成主工作区）

```
D:\WM_NESDE\refs\Longitudinal4DMed\      # --depth 1 的浅克隆，含 mirror remote
```

它适合做"上游原文对照"，**不要**在里面开发：浅克隆无法干净地推到新仓库，
而且它的 `core.autocrlf=true` 让工作区是 CRLF、blob 是 LF（本仓库的基线快照是从
git blob 里逐字节导出的，不是 copy 工作区，原因就在这里）。
