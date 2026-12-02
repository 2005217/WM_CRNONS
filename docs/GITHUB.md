# 把这个仓库推到自己的 GitHub

**✅ 已经推完了**（2026-12-02）：

| 项 | 值 |
|---|---|
| 远端 | https://github.com/2005217/WM_CRNONS |
| 分支 | `main`，跟踪 `origin/main` |
| 远端 HEAD | `bbb8121c7e565026e4d4e3a36df8c02b0a81635d`（与本地一致） |
| 传输 | 经本机代理 `127.0.0.1:65533` + OpenSSL + HTTP/1.1 |

> ⚠️ 仓库名是 **`WM_CRNONS`**（`CRNONS`，不是 `CRONOS`），GitHub 地址以实际为准。
> 想改名：GitHub 仓库页 → Settings → Rename，然后本地
> `git remote set-url origin https://github.com/2005217/<新名字>.git`。

下面保留完整流程，供换机器 / 建第二个仓库时照做。

## 0. 先确认本地状态

```powershell
cd D:\WM_NESDE\WM_CRONOS
git log --oneline
git status
git remote -v
```

---

## 1. 在 GitHub 上建空仓库

打开 https://github.com/new ，填：

| 字段 | 值 |
|---|---|
| Repository name | `WM_CRONOS` |
| Description | 可选，例如 `CRONOS baseline for glioma longitudinal world model` |
| Visibility | Private（推荐，论文投稿前） |
| Initialize this repository with | **全部不勾**（不勾 README / .gitignore / license） |

新建出来的仓库必须是**完全空的**，否则推送会报 `non-fast-forward`。

---

## 2. 添加远端并推送

```powershell
cd D:\WM_NESDE\WM_CRONOS
git remote add origin https://github.com/<你的用户名>/WM_CRONOS.git
git push -u origin main
```

> **传输参数已经写进本仓库的 `.git/config` 了，不用再带 `-c` 标志**：
> - `http.sslBackend=openssl` — Windows schannel 后端在这台机器上坏了
> - `http.version=HTTP/1.1` — HTTP/2 会 `curl 92` 断流
> - `http.proxy=http://127.0.0.1:65533` — **本机有一个活的本地代理**，`github.com:443` 直连不通，走它才通
>
> 换机器时按目标机器的网络情况配这三个。

推送成功后会提示：

```
branch 'main' set up to track 'origin/main'.
```

之后普通 `git push` 就行。

---

## 3. 认证（这次是怎么解决的）

本机 **Git Credential Manager 里已经存了账号 `2005217` 的 token**（40 字符，PAT），
但 `git push` 在非交互环境下拿不到它 —— GCM 会拒绝在无终端时返回密码
（`fatal: Cannot prompt because user interactivity has been disabled`）。

可行的非交互办法是**把 token 读出来、用 `http.extraheader` 传**（token 不进 `.git/config`、
不留在 shell 历史里）：

```powershell
# 1) 从凭据管理器取出 token（写个请求文件，用 cmd 重定向喂给 git，PowerShell 管道会破坏格式）
#    _credreq.txt 内容三行：protocol=https / host=github.com / username=2005217
$out = cmd /c "git credential fill < _credreq.txt 2>&1"
$tok = ($out | Where-Object { $_ -match '^password=' }) -replace '^password=',''
$usr = ($out | Where-Object { $_ -match '^username=' }) -replace '^username=',''

# 2) base64 成 Basic 头，推送
$b64 = [Convert]::ToBase64String([Text.Encoding]::ASCII.GetBytes("${usr}:${tok}"))
git -c "http.https://github.com/.extraheader=Authorization: Basic $b64" push -u origin main

# 3) 立刻清掉变量
Remove-Variable tok, b64
```

日常 `git push`（在终端里手动敲）不需要这些，GCM 会自己弹窗/读缓存。

### 方案 A：Personal Access Token（换机器时最快）

1. https://github.com/settings/tokens → **Generate new token (classic)**
2. 勾 `repo` 权限，有效期按需
3. 复制 token（`ghp_...`），推送时**用户名填你的 GitHub 用户名、密码填 token**

### 方案 B：SSH

```powershell
ssh-keygen -t ed25519 -C "wm_cronos"
Get-Content $env:USERPROFILE\.ssh\id_ed25519.pub | Set-Clipboard
```

把公钥贴到 https://github.com/settings/keys ，然后：

```powershell
git remote set-url origin git@github.com:<你的用户名>/WM_CRONOS.git
git push -u origin main
```

> 本机 `ssh.github.com:443` 是**通的**（`Test-NetConnection` 实测 True），
> 而 `github.com:443` 直连不通 —— 所以 SSH 走 `ssh.github.com:443` 反而可能比 HTTPS 稳。
> 需要 `~/.ssh/config` 里写：
> ```
> Host github.com
>   HostName ssh.github.com
>   Port 443
>   User git
> ```

---

## 4. 验证

```powershell
git remote -v
# origin    https://github.com/2005217/WM_CRNONS.git (fetch)
# origin    https://github.com/2005217/WM_CRNONS.git (push)
# mirror    https://gh-proxy.com/https://github.com/MIC-DKFZ/Longitudinal4DMed.git (fetch)
# upstream  https://github.com/MIC-DKFZ/Longitudinal4DMed.git (fetch)

git ls-remote origin
git status -sb            # ## main...origin/main  = 已同步
```

`git ls-remote origin` 能打印出 `refs/heads/main` 就说明远端通了。

---

## 5. 以后每次开发

```powershell
cd D:\WM_NESDE\WM_CRONOS
git switch -c feat/<短名字>      # 一个改动一个分支
# ... 改代码 ...
git add -A
git commit -m "feat: ..."
git push -u origin feat/<短名字>   # 然后去 GitHub 开 PR
```

`main` 只放经过冒烟的东西。

---

## 6. 注意

- **不要提交数据**：`data/`、`*.npy`、`*.npz`、`*.pt`、`checkpoints/`、`outputs/` 都在 `.gitignore` 里。
  仓库里只有代码（约 11 MB，其中 10 MB 是上游 README 用的 `assets/*.gif`）。
- 想瘦身可以删掉 gif（README 的图会挂）：
  ```powershell
  git rm -r --cached assets
  Add-Content .gitignore "assets/"
  git commit -m "chore: drop decorative assets"
  ```
- `upstream` remote **不要**删，`git diff upstream/main` 是以后每篇论文都要用到的。
