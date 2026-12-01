# 18847 单摄螺丝复检试验工位

在 Jetson 的项目目录执行 `./station/start-18847.sh`，等终端显示地址后，用同一局域网内的浏览器打开 `http://192.168.3.166:18847/?timing=1`。收工前在「设置」导出屏幕计时，再执行 `./station/start-18847.sh stop`。18847 用现有相机和独立工件库，18781 继续提供现场版本。[板端与操作屏验收](../../validation/single-camera-18847/验收.md)

## 18848 固定拍摄位候选

在 Jetson 的候选工作树运行 `./station/start-18848.sh`。同一局域网直接打开
[18848 操作屏](http://192.168.3.166:18848/?timing=1)。`stop` 只停止 18848。
候选数据和测量保存在 Jetson 的 `~/.local/state/soarm-hole-v8/candidates/fixed-view-18848/`。
18847 用作现场对照。

操作屏将单孔复核锁定到当前工件及检查面。主相机画面中的孔位通过一条引线连接单张放大近照。可靠定位时持续更新，短时丢点时保留最近一张近照和已核对的引线位置。
「确认已安装」留存点击时显示的近照。「重拍近照」可主动清除旧凭据并重新取景。「下一孔」由操作员选择。
移动中只在坐标可核对时更新主视频引线。红绿来自稳定判定，黄色提示当前可复核的孔。

### 固定拍摄位实测

1. A 用原摆位。B 在相机视野内标出左面和右面，用防滑定位垫和底座挡块标记方向，同时给活动关节的摆放加标记。C 沿用 B，固定焦点，再加侧上方漫射补光。R17 或 R26 正对镜头时，仍应保留邻孔和孔底在画面中。记录两面相机距离、焦点、灯位和机械臂的关节姿态。
2. 每个设置改动后，用 `/qa/optics.py` 采集 12 张空台与 12 张有工件图并验证。容器名用 `soarm-single-camera-18848`。用候选的 `qa/board.py select-reference --setting C01` 应用场景参考，先停 18848，再应用后启动。
3. 用 `python3 station/candidates/single-camera-18847/view_study.py prepare <Jetson 上的新 CSV> --fixed-view` 生成九个难孔的 A/B/C 对照表。每孔两种实物状态，各独立取放三次。沿用同一件做三种摆位的配对，保留原帧、真值、自动与手动孔心。用同一工具的 `compare` 和 `--fixed-view` 计算结果。标准位仍遮挡的孔使用固定补拍角，补拍时间计入该面和整件。
4. 候选与基线先用板端两段录像交叉回放。通过 R17 实物交互、持续视频与首个正确红绿的门槛后，再执行原定 42 件、84 次配对盲测。工位模式维持试运行，候选结果用于现场验收。

## 2026-12-01 复核体验修订

18847 使用与 18781 相同的完整定位流程取证。放大卡在短暂丢点时保留上一张已核对原帧，仍可用全宽的「确认已安装」将该原帧作为人工复核凭据。画面明显移动、翻面、换件、切换相机流、发起重检或凭据超过 4.2 秒时，旧图失去确认权限。[本轮验证](../../validation/single-camera-18847/验收.md#2026-12-01-复核体验修订)

## 操作员怎么检

1. 从待检区取件，让一面在镜头中停稳。绿色表示系统已确认已装。停滞时，屏幕指出要处理的一个孔。按提示检查缺装、避开反光或让孔口进入画面。
2. 等操作屏提示翻面。左面需确认 26 个孔，右面需确认 27 个孔。孔口放大图与主提示对应。需要人工核对时，查看当前孔口，按现场试检流程留证。
3. 两面完成后按实物情况分流，记下 18847 工件号。试验遇到缺装时先隔离原件并保留真值，完成系统检查和人工对照后再补装。任一孔未决、未完成换件归属核对或超时，都照实登记。未完成件按原操作屏提示办理换件或归档，使下一件取得自己的工件号。

## 摆位与补光

先用练习件运行 A 现有工位、B 左右面可重复摆放标记、C 同样标记加固定漫射补光。记录灯位、相机距离和每面的摆放位置，贴定位标记。五个优先孔为 L21、R01、R02、R22、R23。每孔分别实装、实拆，每种状态重新取放三次；每次都把同一个样件在 A、B、C 下配对。先记录该面的「剩三孔」到「可翻面或通过」的秒数，未完成也留行。核对原图可读性，再比较自动孔心与人工孔心的裁图。完整的配对表会选出空孔零误绿且合格面尾段 P90 最短的一组。复核时保存无叠图原帧、同一张图上的所有自动孔心、人工校正孔心、相机流与原帧序号，使两种裁图可以逐孔比较。[摆位对照表](../../validation/single-camera-18847/摆位补光对照.csv)

改过取景、照明或台面标记后，在 18847 已启动的情况下执行下面三条板端命令。第一条执行前清空台面，第二条执行前把练习件放到位，设置名和见证人按实际填写。每组采集 12 张不同原帧。空台前 8 张建参考，余下 4 张和全部 12 张有工件图验证。结束 18847 后选择已通过的参考图，下次启动生效。原空台参考可用 `--setting original` 重新选择。

```sh
docker exec soarm-single-camera-18847 /opt/venv/bin/python /qa/optics.py B01 empty --observer 工号
docker exec soarm-single-camera-18847 /opt/venv/bin/python /qa/optics.py B01 occupied --observer 工号
docker exec soarm-single-camera-18847 /opt/venv/bin/python /qa/optics.py B01 validate
python3 ~/.local/state/soarm-hole-v8/candidates/single-camera-18847-20261130/qa/board.py select-reference --setting B01
```

## 42 件配对盲测

协调员保管「协调员真值.csv」，给 30 个全装件、12 个各缺一孔的实物贴上预分配的 W 编号。由独立核对人拆装并核对实际孔号，填写 `verified`（全装填 `pass`，缺装填实际孔号）、`truth_inspector` 与 `identity_inspector`。两名检查员只领盲号。每件分别做纯目检和 18847 辅助检查，由不同人执行。同一轮都结束才换轮。计时从手拿起待检件开始，到实际放进对应区域结束，调整、翻面、补拍、人工复核和等待均计入。纯目检时看实物，两人各自独立给结论。先用练习件测几次单纯取放、翻面和分流的耗时，以估计视觉检测可节省的时间。

以下在 Jetson 的 `~/workspace/soarm-screw-inspection` 执行。现场设备的「现场盲测」已生成 42 个盲号。新设备可用 `python3 "$C/field_trial.py" prepare "$D"` 建立新的盲测目录，真值表由协调员保管。每个 `time` 命令登记一件，可中断后用同一工号继续。保存好「设置」导出的 JSON，浏览器另开一轮时可分别导出。

```sh
C=station/candidates/single-camera-18847
D=station/validation/single-camera-18847/现场盲测
python3 "$C/view_study.py" compare station/validation/single-camera-18847/摆位补光对照.csv
python3 "$C/field_trial.py" movement "$D" --name 工号A
python3 "$C/field_trial.py" time "$D" --operator A --name 工号A
python3 "$C/field_trial.py" time "$D" --operator B --name 工号B
python3 ~/.local/state/soarm-hole-v8/candidates/single-camera-18847-20261130/qa/ledger.py > "$D/ledger.json"
python3 "$C/field_trial.py" report "$D" --ledger "$D/ledger.json" --screen ~/Downloads/soarm-screen-timing.json
```

`--screen` 可以重复传入。报告按 18847 工件号核对照片、模型、机器和人工确认历史、整件试检通过事件。合格件与缺装件分别列出耗时，未完成和误分流会出现在报告中。开始另一批时，使用 `field_trial.py prepare 新目录` 建立新的盲号与登记表。

整批合格需要 42 件独立真值、84 次检查齐全，12 个缺装件全部隔离到正确孔，无空孔曾锁绿、无整件错放。辅助检查整件 P90 至多为同批纯人工的 70%。另外，30 个正常件左右两面分别从首张有归属的定位画面到首批稳定上色 P90 至多 3 秒，数据库确认到操作屏实际绘制 P95 至多 300 毫秒。试验通过后可另行安排上线窗口和回退点。

## 在 Jetson 操作屏直接试用

用板端终端启动服务，在同一台 Jetson 的浏览器打开操作屏。做完试验后用第三条命令停止 18847。遇到「请核对是不是同一台」时，由在场人员核实工件身份后选对应动作。

```sh
B="$HOME/.local/state/soarm-hole-v8/candidates/single-camera-18847-20261130"
python3 "$B/qa/board.py" live
# 在本机浏览器打开 http://127.0.0.1:18847/?timing=1
python3 "$B/qa/board.py" stop-live
```

## 工程复测

远程工程目录为 `/home/seeed/workspace/soarm-screw-inspection/station/candidates/single-camera-18847`。在该目录运行 `python3 install.py` 可校验已安装版本，或在冻结基线一致时建立新试验目录。板端的代码、回放和独立库保存在 `~/.local/state/soarm-hole-v8/candidates/single-camera-18847-20261130/`。在该状态目录运行 `python3 qa/board.py test` 执行工位回归，运行 `python3 qa/board.py challenges` 用现有模型重算有标注的空孔。板端 Chromium 可直接回放相同素材；浏览器与两版服务都在 Jetson，计时数据写入指定目录。与早期使用外部浏览器的实测可分别查阅。

```sh
C=station/candidates/single-camera-18847
D="$HOME/.local/state/soarm-hole-v8/measurements/18847-$(date +%Y%m%d-%H%M%S)"
SOARM_TEST_FIELD_TIMING=1 node "$C/qa/compare.mjs" "$D" 2
python3 "$C/qa/summarize.py" "$D"
```
