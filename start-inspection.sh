#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONDONTWRITEBYTECODE=1
if command -v uv >/dev/null 2>&1; then
    uv_bin=uv
else
    uv_bin="${UV_BIN:-$HOME/.local/bin/uv}"
fi
web_source=src
if [[ -f ../.soarm-faces-preview/src/inspection_debug_web.py ]]; then
    web_source=../.soarm-faces-preview/src
fi

read_web_page() {
    curl --noproxy '*' -fsS --max-time 1 "$1/" 2>/dev/null
}

open_web_page() {
    if [[ $OSTYPE == darwin* ]]; then
        open "$1"
    else
        xdg-open "$1"
    fi
}

open_when_ready() {
    local base_url=$1 page_url=$2 launcher_pid=$3 page attempt
    for ((attempt = 0; attempt < 50; attempt++)); do
        kill -0 "$launcher_pid" 2>/dev/null || return
        if page=$(read_web_page "$base_url") && [[ $page == *'id="inspection-preview"'* ]]; then
            open_web_page "$page_url"
            return
        fi
        sleep .2
    done
}

start_web() {
    local port=18768 open_page=true page_path=/ page url script unit
    while (( $# )); do
        case $1 in
            --port)
                port=${2:-}
                if ! [[ $port =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 )); then
                    printf '请为 --port 指定 1 到 65535 之间的端口。\n' >&2
                    return 2
                fi
                shift ;;
            --debug) page_path=/debug/ ;;
            --no-open) open_page=false ;;
            --help|-h)
                printf '用法：%s [web] [--port PORT] [--debug] [--no-open]\n' "$0"
                return ;;
            *) printf '未知 Web 启动参数：%s\n' "$1" >&2; return 2 ;;
        esac
        shift
    done

    url="http://127.0.0.1:$port"
    if [[ $OSTYPE != darwin* ]] &&
        { [[ -z ${DISPLAY:-}${WAYLAND_DISPLAY:-} ]] || ! command -v xdg-open >/dev/null 2>&1; }; then
        open_page=false
    fi
    if page=$(read_web_page "$url"); then
        if [[ "$page" != *'id="inspection-preview"'* ]]; then
            printf '%s 未返回新版检测首页，请选择空闲端口。\n' "$url/" >&2
            return 1
        fi
        printf 'SOARM Web %s\n' "$url$page_path"
        if [[ $open_page == true ]]; then open_web_page "$url$page_path" >/dev/null 2>&1 & fi
        unit="soarm-faces-preview-$port.service"
        if command -v systemctl >/dev/null 2>&1 && systemctl --user is-active --quiet "$unit"; then
            trap 'trap "" INT TERM; systemctl --user stop "$unit"; exit' INT TERM
            printf '已连接检测服务。按 Ctrl+C 停止服务并释放相机。\n'
            while systemctl --user is-active --quiet "$unit"; do sleep .5; done
        else
            printf '检测服务已在运行，可在它的启动终端按 Ctrl+C 停止。\n'
        fi
        return
    fi

    script="$web_source/inspection_debug_web.py"
    printf 'SOARM Web %s\n按 Ctrl+C 停止服务并释放相机。\n' "$url$page_path"
    if [[ $open_page == true ]]; then
        open_when_ready "$url" "$url$page_path" "$$" </dev/null >/dev/null 2>&1 &
    fi
    exec "$uv_bin" run --locked python "$script" --data "$PWD/right-inspection" --port "$port"
}

case ${1:-} in
    ""|web|--port|--debug|--no-open|--help|-h)
        if [[ ${1:-} == web ]]; then shift; fi
        start_web "$@"
        exit ;;
    desktop) script=live_inspection_app.py; shift ;;
    debug-web) script=inspection_debug_web.py; shift ;;
    preview) script=poe_preview.py; shift ;;
    calibrate) script=right_inspection_app.py; shift ;;
    replay) script=right_inspection.py; shift ;;
    sample-web|validate-web-samples)
        exec "$uv_bin" run --locked python "$web_source/right27_admin.py" --data "$PWD/right-inspection" "$@"
        ;;
    test)
        shift
        export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
        exec "$uv_bin" run --locked python -m unittest discover -s tests "$@"
        ;;
    *) script=live_inspection_app.py ;;
esac
exec "$uv_bin" run --locked python "src/$script" "$@"
