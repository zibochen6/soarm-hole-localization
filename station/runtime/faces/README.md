# SOARM 右壁面螺丝检测

在 Jetson 的项目目录运行。依赖由 uv 管理，使用 Python 3.10 和 `uv.lock`。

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

桌面 27 孔配置默认启用**样本分类器**。孔位定位成功后用 `right-inspection/samples/` 里该孔的已装和空孔样本判定，各需至少 5 次独立采样。样本不足或特征超范围显示「需复核」。运行 `./start-inspection.sh desktop` 可进入 8 孔试点。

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

Mac 可用 `ssh -NT -L 18768:127.0.0.1:18768 seeed@192.168.3.166` 转发 Jetson 的新版检测页。现有 `启动孔位调试.command` 对应 18767 的旧调试会话。

调试页依次展开图像输入、锚点匹配、部件配准、孔缘搜索和定位结果。五步来自同一分析帧，图片可点开查看。冻结当前帧后可逐步对照默认与试验参数。「强制宽搜」可重新检查所在部件的定位过程。冻结帧保存在当前进程内。

检测首页以相机节奏播放单路直播，分析读取原始帧。右面 27 个应装孔全部标定后，点「开始扫描」。移动机械臂，让待扫孔清晰入画并停稳。系统对已验收孔自动判断。画面看不清或出现冲突时，按页内提示重新摆位或核对孔口原图。界面优先推荐当前可见且可自动判断的待扫孔。

同一工件的绿灯会在移动、遮挡、断流、刷新和服务重启后保留。实时画面只在孔位当前可定位时画圈。空孔显示红色并阻止通过，补装后点「复检此孔」，系统会重新判断已验收的孔。全部 27 孔确认已装后显示「检测通过」。需要重新确认已装孔时用「复检此孔」。换件用「开始新工件」，前一件的记录和证据仍保存在 `right-inspection/workpiece-scan.sqlite3`。启用新的右面参考图会暂停旧工件。

人工确认需要打开本轮采集的孔口原图。在对应标定下通过实物验收的 ROI 分类器可以自动积累结果，每孔需要五张近期分析帧中的至少四张给出一致判定。工件页用黄色虚线标出尚未验收孔的已装候选，候选需人工确认才能入账。调试页继续每 2 秒刷新一组中间图层。服务监听回环地址，可用 `./start-inspection.sh web --port PORT` 指定端口。

18768 首页在有同标定的试判样本、且当前面没有已验收孔时默认开启实时试判。绿色标为「疑似已装 · 试判」，点孔号可查看判定依据。可在同一页关闭试判，关闭状态随当前地址保留。隔离端仍可通过 `/?trial=1` 直接打开试判。

### 四面参考图

在主页面打开「参考图设置」，选择左、右、顶或底，摆好机械臂并点击「拍摄参考图」。拍摄保存当前显示帧对应的全分辨率图像。已有标定的面会预填能匹配的位置，首次配置可按编号点选孔心并调整横纵孔径。每个启用的孔组需要至少三个分散的结构锚点。也可以在当前参考图上继续补标。

「保存草稿」保留修改，「保存并启用」会先用照片试跑。启用后回到主页点选对应检查面，可先标定可见孔，其余显示「未覆盖」。装配要求可逐孔设置，默认待确认。

参考图和草稿存放在数据目录的 `view-references/`。默认检查右面并使用已有 27 孔标定。其它面启用之前需现场补拍并核对孔号。冻结期间可以查看设置、编辑和保存草稿，恢复直播后才能拍新参考图、切面或启用新标定。并行测试请用独立的 `--data` 目录。

### 早期三帧分类器取样

在测试臂上核对孔号，按「拆前已装 → 实物空孔 → 装回复检」采样。每孔每种状态至少分别采 5 次独立训练摆位和 5 次独立验收摆位，覆盖现场光照和角度。每换一个独立摆位使用新编号，同一摆位的同一孔可以记录拆前和空孔状态。以下为 R20 的一次训练摆位示例。

```bash
./start-inspection.sh sample-web --split train --placement train-01 --all-installed
./start-inspection.sh sample-web --split train --placement train-01 --hole R20:missing
./start-inspection.sh sample-web --split validation --placement check-01 --hole R20:installed
./start-inspection.sh validate-web-samples
```

实物确认右面所有应装孔均已装后才使用 `--all-installed`。命令将实物标签、未缩放局部图和逐帧特征保存到 `right-inspection/screw-validation/`。验收命令打印逐孔结果，重启 Web 读取通过的孔。已装确认率须至少 95%，空孔确认率须至少 90%，两类互判为零。运行时需连续三帧有效结果一致。更换参考图或几何后需重新采样验收。

### 右面自动判定现场取样

18769 使用独立的标定和数据目录。用 `--web-port 18769` 直接从检测页的相机读取原始彩色孔口、孔心和画质指标。命令打印采集目录和各孔质量统计。先用无标签的 `trace` 判断成像是否清晰，再在同一姿态下依次核对实物的已装、空孔两种状态。

```bash
cd ~/workspace/soarm-screw-inspection
trial_dir=$(systemctl --user show -p WorkingDirectory --value soarm-faces-preview-18769)
benchmark="$trial_dir/src/screw_benchmark.py"
.venv/bin/python "$benchmark" trace --web-port 18769 --condition baseline --seconds 5
.venv/bin/python "$benchmark" capture --web-port 18769 --condition baseline --specimen arm-01 --batch day-01 --split train --placement train-01 --hole R03:installed
.venv/bin/python "$benchmark" capture --web-port 18769 --condition baseline --specimen arm-01 --batch day-01 --split train --placement train-01 --hole R03:missing
```

先看光线、反光和槽纹清晰度，需要时在现场调曝光增益和漫射灯，再按实际条件记录 `baseline`、`locked` 或 `diffused`。示例编号请替换为当天实物的真实编号。每次只执行符合当前实物状态的一行。每个真实工件和采集批次只能进入一个数据分组。缺少这两项来源的历史样本可回放，新模型训练和验收仅使用来源齐全的样本。同一实际摆位的标签使用同一 `--placement` 和数据分组。每次独立重新摆位使用新编号，禁止用同一摆位跨组。多孔使用多个 `--hole`。每孔每种状态至少 10 组 `train`、5 组 `validation`、20 组 `test`，测试另外至少拍 5 组可确认遮挡，标签为 `blocked`。

```bash
.venv/bin/python "$benchmark" --data "$trial_dir/data" compare --kind both
.venv/bin/python "$benchmark" --data "$trial_dir/data" test-held-out
```

`compare` 只使用训练集和校准集，保存 `comparison.json` 并冻结候选。结果相当时优先 HOG。MobileNetV3-Small 训练使用 PyTorch 2.5.1、torchvision 0.20.1 和 ONNX 1.17.0，可在训练机器运行同一命令。将同一标定目录下冻结的 `selection.json`、候选清单和模型文件同步到 Jetson 后，再跑 `test-held-out`。该命令每轮只评估冻结模型，后续轮次需要新的测试摆位。Jetson 使用 OpenCV 加载 SVM 或 ONNX。

用 `trial hog` 或 `trial mobilenet` 选择候选，再重启 18769 做现场验证。独立分类与真机验收通过后，`promote KIND --evidence PATH` 写入 `approved.json`，重启测试服务后仅启用通过的孔。真机记录包含候选的 `sha256` 和 `identity`，预览的 `seconds`、`fps`、`p95_ms`，以及逐孔的 `seconds`、`flips`、`recovery_s` 和 `invalid_cleared`。整面 27 孔自动通过完整流程后再切换正式服务。

## 同帧对照和故障诊断

打开隔离检测页 `http://127.0.0.1:18769/`。`/api/shadow` 提供同帧旧定位和候选定位、孔心、直径、来源、质量拒绝原因和耗时。移动、失配或过期时会返回等待原因。候选输出仅用于对照，当前工件统计来自已启用的正式模型或人工确认记录。

每个带标签的采样批次保存 5 张竖直原图以及两条路径的孔口图。以下命令中的 `run` 取自采样输出。在 `centers.csv` 的每行填写原图孔心 x、y 和直径（像素），不可见时这三格均留空。将 `blind/` 中匿名孔口图和 `votes.csv` 交给不了解实物标签的人盲判，填写 `installed`、`missing` 或 `review`。诊断结果在采样目录的 `diagnosis.json`。

```bash
.venv/bin/python "$benchmark" --data "$trial_dir/data" mark-centers "$run"
.venv/bin/python "$benchmark" --data "$trial_dir/data" blind-crops "$run"
.venv/bin/python "$benchmark" --data "$trial_dir/data" diagnose "$run"
.venv/bin/python "$benchmark" --data "$trial_dir/data" --pipeline structural compare --kind both
.venv/bin/python "$benchmark" --data "$trial_dir/data" --pipeline structural test-held-out
```

多面工件可在数据目录的 `scan-recipe.json` 配置 `schema: 1`、`profiles`（面到生效版本号）和 `views`（面到“视图孔号 → 实物紧固件编号”的映射）。每个启用面的应装孔须完整映射。经核实为同一颗螺丝的跨面孔号填写同一实物编号。修改后重启隔离服务。多面自动识别要求 `orientation/field/face-config.json` 中四面朝向图均与生效标定一致。附加部件姿态放在 `part-references/R.json` 等文件，含 `profile_version` 和 `poses`，每个姿态有自己的参考图及与标定相同格式的孔组、锚点、孔心和尺寸。

整件节拍用同一批独立工件对照人工和系统。每台一行 CSV，列为 `specimen,truth,human,system,human_s,system_s,feedback_s,rescans,interventions`。实物复核真值填 `pass/missing`，人工和系统各填 `pass/missing/review`；记录从拿起工件到处理完成的秒数、系统停稳到反馈的秒数、复扫及人工介入次数。运行 `.venv/bin/python "$benchmark" station-report station.csv` 输出整件误放和复核计数、两种节拍的 P50/P95 及每件配对节省时间。[现场对照及业务边界](docs/RIGHT-INSPECTION-VALIDATION.md#2026-11-20-按部件定位与整件放行)

## 项目文件

- `src/` 存放业务代码、27 孔配置和 Web 页面。
- `tests/` 存放回归测试。
- `right-inspection/` 存放现场标定、参考图、历史运行和证据。
- `docs/` 存放验收报告和历史截图。详见 [验证记录](docs/RIGHT-INSPECTION-VALIDATION.md)。
