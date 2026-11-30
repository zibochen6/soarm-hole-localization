# SOARM 螺丝复检工位

当前现场版在 Jetson 的 18781 检查两面共 53 个孔。18847 使用独立工件库试运行同一模型的加速取证。代码、启动、回放和计时都在 Jetson 的 `~/workspace/soarm-screw-inspection`。V7 的历史源码及复现记录保存在 [v7-optimized-20261125 标签](https://github.com/zibochen6/soarm-hole-localization/tree/v7-optimized-20261125)。

| 在 Jetson 上操作 | 项目根目录命令 |
|---|---|
| 打开已部署的现场工位 | `./station/start.sh`，浏览器打开 `http://127.0.0.1:18781/` |
| 启动加速试检 | `./station/start-18847.sh`，同一局域网的浏览器打开 `http://192.168.3.166:18847/?timing=1` |
| 核对试检与相机 | `./station/start-18847.sh check` |
| 结束加速试检 | `./station/start-18847.sh stop` |

当前代码依赖板上已有的 Jetson 镜像、TensorRT 引擎、分类权重、相机参考图和按原帧采集的现场数据。数据和工件库独立保管。部署同版本设备时，先按清单核对资源和镜像摘要。[运行资源摘要](station/runtime-assets.json) · [现场复检与整件计时](station/candidates/single-camera-18847/README.md) · [板端验收](station/validation/single-camera-18847/验收.md)

## 原有采集与调试工具

在 Jetson 的项目目录运行。依赖由 uv 管理，使用 Python 3.10 和 `uv.lock`。

18781 的实时装配检查从 `station/start.sh` 启动。18782 对照与采集、工位归档和回退见[实时工位入口](station/README.md)。

| 功能 | 启动命令 |
|---|---|
| Web 检测首页 | `./start-inspection.sh` |
| 孔位定位 Web 调试 | `./start-inspection.sh web --debug` |
| 桌面实时检测 R01–R27 | `./start-inspection.sh desktop --profile right27` |
| 桌面原图预览 | `./start-inspection.sh preview` |
| 试点标定与样本采集 | `./start-inspection.sh calibrate` |
| 按当前标定复跑历史图像 | `./start-inspection.sh replay --image /path/to/frame.png` |
| 运行回归测试 | `./start-inspection.sh test` |

## 桌面检测

按参考姿态摆放，让右壁面的夹爪、腕部、连杆和底座完整入画。可放大部件或点选孔位查看详情。绿为试判已装，红为试判空孔，黄为需复核，灰为未定位。只有标为应装的空孔才显示为疑似漏装。移动工件后按回车重新定位。

桌面模式可加 `--display :10` 指定远程桌面。检测默认使用 8 孔试点，待实物验收后再切换默认配置。切换配置或打开标定前先关当前检测窗口。实测时可加 `--metrics /tmp/soarm-trial.jsonl` 写入新的逐帧记录。原图预览中按 `1` 显示原尺寸，按 `f` 适应窗口，按 `q` 退出。

相机默认读取 `RTSP_URL` 或 `../jetson-worktime/.env`。可用 `--url` 指向其他相机。

## 场景标记与样本判定（right27 MVP）

27 孔配置默认启用**样本分类器**：孔位定位成功后用 `right-inspection/samples/` 里该孔的已装/空孔样本（各 ≥5 次独立采样）判定，样本不足或特征超范围一律「需复核」；不再用规则试判作为验收依据。8 孔试点入口行为不变。

**ArUco 场景标记**（贴在底座旁/桌面，不贴臂本体）提供全局先验：大摆位偏移时一次 seeded 命中各部件组，并做姿态闸——标记可见但几何越界时窗口出横幅、该轮全部「需复核」；标记全被遮时静默回退原有宽搜。未标定时行为与旧版一致。

现场流程（headless CLI，`PYTHONPATH=src` 或 `uv run` 均可）：

```sh
# 1 打印标记贴（4x4_50 id 0/1/2，建议实物边长 ≥5cm，分散贴底座旁桌面）
python src/right27_admin.py print-markers --out right-inspection/markers-sheet.png
# 2 标准姿态下冻结标记参考
python src/right27_admin.py calibrate-markers
# 3 对照装配清单设置应装状态（pending/required/reserved）
python src/right27_admin.py set-state R20 required
# 4 每次独立摆放后采样：全应装孔已装 / 单孔空孔（拧下螺丝后）
python src/right27_admin.py sample --all-installed
python src/right27_admin.py sample --hole R20:missing
# 5 查看应装清单与样本覆盖
python src/right27_admin.py summary
```

样本 key 与试点采样器同规则：参考图/锚点/孔几何变更后旧样本自动作废。采样写入 `samples/` 并在 `runs/` 留三帧原图。

## Web 检测与调试

在 Jetson 运行 `./start-inspection.sh`，会启动或连接检测服务。有桌面会打开默认浏览器，无桌面时终端打印地址。检测首页为 <http://127.0.0.1:18768/>，调试页为 <http://127.0.0.1:18768/debug/>，两页共用相机和标定数据。启动服务或连接预部署服务的终端可按 `Ctrl+C` 停止服务并释放相机。另一终端启动的服务由原启动终端停止。

在 Jetson 的浏览器打开 18768 可查看新版检测页，18767 为旧版调试会话。

调试页依次展开图像输入、锚点匹配、部件配准、孔缘搜索和定位结果。五步来自同一分析帧，图片可点开查看。冻结当前帧后可逐步对照默认与试验参数。「强制宽搜」可重新检查所在部件的定位过程。冻结帧保存在当前进程内。

检测首页以相机节奏播放单路直播，分析读取原始帧。两次分析之间只绘制仍能和当前画面对齐的孔圈。绿表示已装，黄表示无法确定，红表示已确认未装。在孔位列表选中黄色孔号并点击「复扫此孔」，按提示稍转机械臂、避光或靠近，等停稳后自动重新判断。调试页继续每 2 秒刷新一组中间图层。服务监听回环地址，可用 `./start-inspection.sh web --port PORT` 指定端口。

### 四面参考图

在主页面打开「参考图设置」，选择左、右、顶或底，摆好机械臂并点击「拍摄参考图」。拍摄保存当前显示帧对应的全分辨率图像。已有标定的面会预填能匹配的位置，首次配置可按编号点选孔心并调整横纵孔径。每个启用的孔组需要至少三个分散的结构锚点。也可以在当前参考图上继续补标。

「保存草稿」保留修改，「保存并启用」会先用照片试跑。启用后回到主页点选对应检查面，可先标定可见孔，其余显示「未覆盖」。装配要求可逐孔设置，默认待确认。

参考图和草稿存放在数据目录的 `view-references/`。默认检查右面并使用已有 27 孔标定。其它面启用之前需现场补拍并核对孔号。冻结期间可以查看设置、编辑和保存草稿，恢复直播后才能拍新参考图、切面或启用新标定。并行测试请用独立的 `--data` 目录。

### 右面螺丝实际验收

在测试臂上核对孔号，按「拆前已装 → 实物空孔 → 装回复检」采样。每孔每种状态至少分别采 5 次独立训练摆位和 5 次独立验收摆位，覆盖现场光照和角度。每换一个独立摆位使用新编号，同一摆位的同一孔可以记录拆前和空孔状态。以下为 R20 的一次训练摆位示例。

```bash
./start-inspection.sh sample-web --split train --placement train-01 --all-installed
./start-inspection.sh sample-web --split train --placement train-01 --hole R20:missing
./start-inspection.sh sample-web --split validation --placement check-01 --hole R20:installed
./start-inspection.sh validate-web-samples
```

实物确认右面所有应装孔均已装后才使用 `--all-installed`。命令将实物标签、未缩放局部图和逐帧特征保存到 `right-inspection/screw-validation/`。验收命令打印逐孔结果，重启 Web 读取通过的孔。已装确认率须至少 95%，空孔确认率须至少 90%，两类互判为零。运行时需连续三帧有效结果一致。更换参考图或几何后需重新采样验收。

## 项目文件

- `src/` 存放业务代码、27 孔配置和 Web 页面。
- `tests/` 存放回归测试。
- `right-inspection/` 存放现场标定、参考图、历史运行和证据。
- `docs/` 存放验收报告和历史截图。详见 [验证记录](docs/RIGHT-INSPECTION-VALIDATION.md)。
