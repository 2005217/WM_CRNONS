#!/bin/sh
# =============================================================================
# 在 github.com 时通时断的网络里反复重试 push / fetch。
#
# 背景（2026-12-02 实测）：这台机器到 github.com 的 HTTPS 有三种状态，随时切换：
#   a) 本地代理 127.0.0.1:65533 活着     -> 走代理，一次就成
#   b) 代理挂了，直连 github.com 也被 reset -> 只能反复重试，成功一次就够
#   c) api.github.com 一直通，github.com 通一会儿断一会儿
# 而 ~/.gitconfig 里写死了代理 http://127.0.0.1:65533。代理一挂，
# 所有 git 命令都直接报 "Failed to connect ... via 127.0.0.1"。
#
# 这个脚本按策略轮换重试，直到成功或次数用完。
#
# 用法
#   sh tools/push.sh              # push 当前分支
#   sh tools/push.sh main         # push 指定分支
#   sh tools/push.sh --fetch      # 只 fetch
#   TRIES=10 sh tools/push.sh     # 改重试次数
# =============================================================================
set -u

BRANCH="main"
MODE="push"
case "${1:-}" in
    --fetch) MODE="fetch" ;;
    -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
    '') ;;
    *) BRANCH="$1" ;;
esac

TRIES="${TRIES:-8}"
SLEEP="${SLEEP:-8}"

# 策略 1：按当前 git 配置（有代理时用代理）
# 策略 2：强制直连
# 策略 3：直连 + HTTP/1.1
run_once() {
    kind="$1"
    case "$kind" in
        default) set -- git ;;
        direct)  set -- git -c http.proxy= ;;
        h11)     set -- git -c http.proxy= -c http.version=HTTP/1.1 ;;
    esac

    if [ "$MODE" = "fetch" ]; then
        "$@" fetch origin
    else
        "$@" push origin "$BRANCH"
    fi
}

i=0
while [ "$i" -lt "$TRIES" ]; do
    i=$((i + 1))
    for kind in default direct h11; do
        printf '[push.sh] 第 %d/%d 轮，策略=%s ... ' "$i" "$TRIES" "$kind"
        if run_once "$kind" 2>/tmp/push_err.$$; then
            echo '成功'
            rm -f /tmp/push_err.$$
            exit 0
        fi
        echo '失败'
        # 把最常见的三种失败压成一行提示
        if grep -q 'Failed to connect' /tmp/push_err.$$ 2>/dev/null; then
            echo '         ^ 代理不通（127.0.0.1:65533 挂了？）'
        elif grep -q 'Connection was reset' /tmp/push_err.$$ 2>/dev/null; then
            echo '         ^ 连接被重置（GFW 干扰，重试通常能过）'
        elif grep -q 'SEC_E_NO_CREDENTIALS\|schannel' /tmp/push_err.$$ 2>/dev/null; then
            echo '         ^ Windows TLS 后端问题，确认 http.sslBackend=openssl'
        fi
    done
    rm -f /tmp/push_err.$$
    [ "$i" -lt "$TRIES" ] && sleep "$SLEEP"
done

echo
echo "[push.sh] $TRIES 轮都失败。手动排查："
echo '  Test-NetConnection 127.0.0.1 -Port 65533   # 代理是否活着（PowerShell）'
echo '  git -c http.proxy= ls-remote --heads origin'
echo '  如果代理活着但很慢，加大重试： TRIES=20 SLEEP=15 sh tools/push.sh'
exit 1
