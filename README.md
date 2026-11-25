# SOARM 孔位定位

Jetson 从工位相机定位左侧 26 个、右侧 27 个孔。浏览器按相机帧号显示孔心，点孔号可突出标记。抓拍接口返回原分辨率 PNG 和同帧孔位，供复核与标注使用。

## 工位启动

在 Mac 的本仓库目录执行以下命令。双击同一个文件也可打开实时页。

```sh
./open-live.command
```

Jetson 原有入口和端口保持可用。在 Mac 要仅核对服务可运行 `./open-live.command --check`。

```sh
ssh seeed@192.168.3.166 '~/workspace/soarm-hole-v7-20261124/lowlatency/start.sh'
```

相机原图与共享 JPEG 分别由 18769、18770 提供。18773 为 v6，18780 为 v7 的对照。18781 的 `/status` 返回模型、阶段耗时和帧计数，`/compare` 可逐帧查看同一输入的两版输出。18769 的实际启动目录名称含 `.soarm-trial-test`，仍是在线依赖。切换后，已经打开的旧页面仍能读取完整点位。刷新一次实时页会加载新的同帧更新和画布逻辑。

## 从源码副本启动

需连接工位 Jetson，具备 NVIDIA Docker 运行时、基线清单中的锁定镜像、相机服务和现场数据。Git 只保存源码和校验值。六张参考图及标注来自 hole-v1，复核使用 v7 的照片、录像帧和结果。训练权重与 TensorRT 引擎保留在设备。发布时把此次验收的 `results.json` 放在数据根目录的 `releases/evidence/<完整提交号>/`。页面据此展示本次复核结果。具体路径、大小和 SHA-256 见 [资源清单](provenance/assets.json) 与 [原始启动参数](provenance/deployed-baseline.json)。

在 Jetson 的克隆目录可使用独立端口验证。只在用完这个验证实例后执行最后一行。

```sh
export SOARM_DATA_ROOT="$HOME/workspace/soarm-hole-v7-20261124"
export SOARM_PILOT_ROOT="$HOME/workspace/soarm-screw-inspection/data-collection/pilots/hole-v1"
python3 tools/review/verify_station_assets.py --photos --release "$(git rev-parse HEAD)"
SOARM_PORT=18841 SOARM_CONTAINER=soarm-clone-check SOARM_RESTART=no ./lowlatency/start.sh
python3 tools/review/smoke_live.py http://127.0.0.1:18841 --captures 1
docker rm -f soarm-clone-check
```

生产切换脚本在 `deploy/switch.sh`。给定已安装的 40 位提交号可启用该版本，传入 `baseline` 可恢复原容器。脚本核对提交号、推理后端、两张帧号递增的完整 JPEG 与至少一次独立定位后才更新 `releases/current`。启动失败会尝试恢复前一版。

## 重新验收

在 Jetson 克隆目录执行。评测将结果写到单独目录，输入取自冻结的现场真值。回放核对六段、1,069 帧的每个相机序号。现场同时新增的录像留给下一次带标注的评测。

```sh
export SOARM_EVAL_OUTPUT="$(mktemp -d)"
./eval-jetson.sh lowlatency/evaluate_release.py photos
./eval-jetson.sh lowlatency/evaluate_release.py candidate
./eval-jetson.sh lowlatency/evaluate_release.py join
./eval-jetson.sh lowlatency/occlusion.py
```

要单独复核引擎精度，可在同一输出目录依次运行 `./eval-jetson.sh lowlatency/validate_backends.py --fp16` 和 `--fp32`。各次测量在同一帧上复用该引擎的预测。

Mac 浏览器计时使用独立的 Chrome 配置和真实画布。先在 Jetson 运行 `python3 lowlatency/source_clock.py --serve 18834`，将此回环端口转发至 Mac 的 23884，并将同机的原版和候选实例分别转发至 23882、23883。以下命令交替采六轮。`browser-ab.json` 保存每轮数据，`browser-pooled.json` 按发布版本合并所有精确匹配帧后重算 P95。采样按共享 JPEG 收全的 Jetson 时间与画布比对，仅计入有准确源帧号的孔位。画面帧率按相邻浏览器刷新出现的不同帧计算。

```sh
SOARM_BENCH_OUTPUT="$(mktemp -d)" node tools/mac/browser_ab.mjs 23882 23883 23882 23883 23882 23883
```

## 目录

| 路径 | 用途 |
|---|---|
| `lowlatency/` | 18781 推理、页面、板端采时、53 孔规范与验收入口 |
| `runtime/`、`dependencies/pilot/` | 现场 v7、v6 仍调用的识别、跟踪与请求处理代码。权重冻结记录分别保留 |
| `tools/training/`、`dependencies/v5/`、`dependencies/v6/` | 训练入口、早期打分与版本复现 |
| `tools/review/`、`review/` | 原图复核、数据核对、录制回放、在线冒烟和复核页面 |
| `tools/mac/` | Mac Chrome 回放、时间校准、交互与可见帧测量 |
| `tools/migrations/` | 实物取消 L27、L28 的一次性代码与规范迁移 |
| `deploy/` | 现场启动分派、基线入口和切换脚本 |

迁移脚本接收单独的空输出目录。重建引擎时可用 `SOARM_ENGINE_OUTPUT` 指定临时目录，导出程序会清理临时权重别名。

本次定位、浏览器和抓拍的实测见[验收报告](provenance/validation.md)。历史版本的设计取舍、调用者和卡顿来源见[架构沿革](provenance/history.md)。每项删除的哈希与磁盘占用见[现场清理清单](provenance/cleanup.json)。
