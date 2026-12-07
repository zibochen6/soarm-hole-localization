# SOARM 实时装配检查

Jetson 主入口在 `/home/seeed/workspace/soarm-screw-inspection/station`。在 Jetson 运行 `./start.sh` 后，由板端浏览器访问本机 18781。[实时检查](http://127.0.0.1:18781/) · [同帧对照及采集](http://127.0.0.1:18782/)

- `start.sh` 以显式挂载启动 18781，用 `runtime/v8` 中冻结的 V8 与二分类模型，以及 `runtime/v7` 和 `runtime/v6` 中兼容运行文件。生产工件库继续放在 `~/.local/state/soarm-hole-v8/18781`。
- `start-review.sh` 与 `soarm-review-18782.service` 启动 18782。验证和盲测原图在 `runtime/v8/independent`。`soarm-faces-preview-18769.service` 读取本机私有文件 `~/.config/soarm/camera.env` 中的 `RTSP_URL`（权限 0600），提供相机原帧。`soarm-collection-18770.service` 等共享原帧接口可用后提供网页预览，两项服务随 Jetson 开机启动。
- `start-desktop-18848.sh` 与 `desktop/螺丝检测-18848.desktop` 是 18848 操作屏的桌面一键启动入口：安装时把 .desktop 复制到 `~/Desktop`、`chmod +x` 并 `gio set … metadata::trusted true`；双击后服务在线只开浏览器，停止则 `docker start`，容器不存在才执行发布目录的 `launch/start-18848.sh`，绝不重启运行中的服务。回退删除桌面文件与这两个新增文件即可。图标依赖本仓库路径，搬动仓库后需同步更新 Exec。
- 18778 的旧复核和 18779 的旧难例采集已退役。现有 18767、18772、18776 继续使用各自入口。
- `archive/legacy-manifest.jsonl` 记录每个旧路径及其内容校验或符号链接。文件对象按 SHA-256 去重。需要取回历史文件时，可用 `python3 restore-legacy.py <空的暂存目录>` 重建原目录结构，再按清单核对。正式及试运行库的备份和旧容器配置在工位状态目录的 `backups`。恢复历史数据库会覆盖之后的记录，先导出新增证据。

[验收记录及实际删除清单](validation/验收.md)

18847 使用 11 月 30 日模型、独立工件库和原帧证据。在 Jetson 项目根目录运行 `./station/start-18847.sh`，局域网设备即可用浏览器打开 `http://192.168.3.166:18847/?timing=1`。结束时在 Jetson 执行 `./station/start-18847.sh stop`。[板端启动入口](start-18847.sh) · [现场摆位与整件盲测](candidates/single-camera-18847/README.md) · [与 18781 的回放对照](validation/single-camera-18847/验收.md)
