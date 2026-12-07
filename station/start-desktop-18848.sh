#!/usr/bin/env bash
# 螺丝检测操作台一键启动器（容器 18848）
# 安全红线：服务已就绪时只开浏览器；绝不重启/停止正在运行的服务（会丢失当前工件进度）。
set -uo pipefail

CONTAINER="soarm-single-camera-18848"
URL="${SOARM_LAUNCHER_URL:-http://127.0.0.1:18848/}"
STATUS_URL="${URL%/}/status"
LAUNCH="/home/seeed/workspace/soarm-release-latest/launch/start-18848.sh"
STATE_DIR="$HOME/.local/state/soarm-hole-v8/desktop-launcher"
LOG="$STATE_DIR/launcher.log"; LOCK="$STATE_DIR/launcher.lock"
TIMEOUT="${SOARM_START_TIMEOUT:-180}"

export PATH="/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export DISPLAY="${DISPLAY:-:0}"
export XAUTHORITY="${XAUTHORITY:-/run/user/$(id -u)/gdm/Xauthority}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=/run/user/$(id -u)/bus}"

mkdir -p "$STATE_DIR" 2>/dev/null || true
log() { printf "%s %s\n" "$(date "+%F %T")" "$*" >>"$LOG" 2>/dev/null || true; }
exec 9>"$LOCK" || exit 0
if ! flock -n 9; then log "已有启动器实例在运行，忽略本次双击"; exit 0; fi
if [[ -f "$LOG" ]] && (( $(stat -c%s "$LOG" 2>/dev/null || echo 0) > 2097152 )); then
  mv -f "$LOG" "$LOG.1" 2>/dev/null || true
fi

PROGRESS_PID=""
stop_progress() { [[ -n "$PROGRESS_PID" ]] || return 0
  kill "$PROGRESS_PID" 2>/dev/null || true; wait "$PROGRESS_PID" 2>/dev/null || true; PROGRESS_PID=""; }
trap stop_progress EXIT
trap "stop_progress; exit 130" INT TERM

show_progress() { command -v zenity >/dev/null 2>&1 || return 0
  [[ -z "$PROGRESS_PID" ]] || return 0
  zenity --progress --pulsate --no-cancel --width=440 --title="螺丝检测系统" --text="$1" \
    </dev/null 9>&- >>"$LOG" 2>&1 &
  PROGRESS_PID=$!; }

fail() { stop_progress; log "失败：$1"; exec 9>&-
  command -v zenity >/dev/null 2>&1 && zenity --error --no-markup --width=480 \
    --title="螺丝检测系统" --text="$1

日志：$LOG" 9>&- >/dev/null 2>&1 || true
  exit 1; }

http_ok() { curl -fsS --max-time 2 -o /dev/null "$STATUS_URL" 2>/dev/null; }

container_state() { local out
  if out=$(timeout 10 docker inspect -f "{{.State.Status}}" "$CONTAINER" 2>&1); then
    printf "%s\n" "$out" | tr -d "\r\n"
  elif [[ "${out,,}" == *"no such object"* || "${out,,}" == *"no such container"* ]]; then echo absent
  else echo unknown; fi; }

FIREFOX="$HOME/.local/opt/firefox/firefox-bin"
open_ui() { log "打开浏览器：$URL"
  # 本机 xdg-open 间歇性报「Couldn't find a suitable web browser」且仍返回 0，
  # 故优先直接调用便携 Firefox（--new-tab 对已运行实例开新标签、未运行则启动），xdg-open 兜底。
  if [[ -x "$FIREFOX" ]]; then
    "$FIREFOX" --new-tab "$URL" 9>&- >>"$LOG" 2>&1 &
    log "已调用 Firefox（--new-tab）"
  else
    timeout 20 xdg-open "$URL" 9>&- >>"$LOG" 2>&1
    log "xdg-open 退出码 $?"; fi
  exit 0; }

log "==== 启动器开始 ===="
if http_ok; then log "服务已就绪，仅打开浏览器（不触碰容器）"; open_ui; fi

command -v docker >/dev/null 2>&1 || fail "找不到 docker 命令，请联系管理员。"
for _ in 1 2 3 4 5; do timeout 3 docker info >/dev/null 2>&1 && break; sleep 2; done
timeout 3 docker info >/dev/null 2>&1 || fail "Docker 服务不可用（可能未启动或权限不足），请联系管理员。"

state=$(container_state); log "容器状态：$state"
case "$state" in
  running|restarting)
    log "容器运行中但接口尚未就绪，等待，不重启"
    show_progress "检测服务正在初始化，请稍候…
（不会重启正在运行的服务）" ;;
  absent)
    [[ -x "$LAUNCH" ]] || fail "找不到官方启动脚本：$LAUNCH"
    [[ "$(container_state)" == absent ]] || fail "容器状态已变化，已取消重建，请重试。"
    log "容器不存在，执行官方启动脚本"
    show_progress "正在启动检测服务，首次约需 1 分钟…
请勿重复双击，完成后会自动打开操作界面。"
    timeout 180 "$LAUNCH" 9>&- >>"$LOG" 2>&1 || fail "检测服务创建失败，请联系管理员并发送日志。" ;;
  exited|created)
    log "容器已停止，执行 docker start（保留原部署配置）"
    show_progress "正在启动检测服务，请稍候…
请勿重复双击，完成后会自动打开操作界面。"
    timeout 60 docker start "$CONTAINER" 9>&- >>"$LOG" 2>&1 || fail "检测服务启动失败，请联系管理员并发送日志。" ;;
  *) fail "检测服务状态异常（$state）。为避免中断检测，启动器不会自动处理，请联系管理员。" ;;
esac

started=$SECONDS
while (( SECONDS - started < TIMEOUT )); do
  if http_ok; then stop_progress; log "服务就绪，用时 $((SECONDS - started)) 秒"; open_ui; fi
  state=$(container_state)
  [[ "$state" == exited || "$state" == dead ]] && fail "检测服务启动后退出（容器状态：$state），请联系管理员并发送日志。"
  sleep 2
done
fail "等待 ${TIMEOUT} 秒后服务仍未就绪。为避免中断检测，未执行重启；请联系管理员并发送日志。"
