# SOARM 骨架判面数据采集

## 启动并拍第一组

在 Jetson 桌面终端执行：

```bash
cd /home/seeed/workspace/soarm-screw-inspection/data-collection
./start-collection.sh
```

浏览器地址为 **http://127.0.0.1:18770**。先填写工件、操作者和批次，例如 `arm-01 / 王工 / day-01`。固定机位拍不全时，直接点“拍当前局部”。先拍底座和连杆根部，再让腕部或夹爪进入画面分别拍，每张尽量带上相邻结构。每次都会追加原尺寸照片，点“查看刚拍的原图”核对清晰度。六张姿势对照照放在折叠区，能拍全时再补。局部照也会随会话进入抽帧清单，面别由标注员逐张判断。

![三种侧面摆姿，每种左右各拍一张](docs/方案效果图/基准照三种侧面摆姿.png)

动作短片有 12 个左右摆位任务和 2 个背景任务。选好任务按“开始录像”，默认 20 秒；中途按“结束并保存”可提前收尾。从当前可见的部件开始，缓慢移动、靠近或遮挡，再回到起始位置。切面片段后续按帧标面别。希望保留正在录的一段时，先结束并看到“录像已保存”，再按 Ctrl+C 退出；直接 Ctrl+C 时会中止未完成片段。刷新或重启后恢复上次会话，下拉列表可切回其他工件。

通过 SSH 从电脑浏览器操作时，用下面的转发命令登录，再在该终端进入上面的目录，运行 `./start-collection.sh --no-browser`。电脑打开 http://127.0.0.1:18770 。若电脑本地端口被占，可用 `28770:127.0.0.1:18770`，浏览器改开 28770。

```bash
ssh -L 18770:127.0.0.1:18770 seeed@192.168.3.166
```

## 保存到哪里

每次新建会话对应 `sessions/<时间-ID>/`。目录内有正立全分辨率 PNG、带实际帧时间的 Motion JPEG / MKV 视频和 `manifest.json`。同一会话内 `items` 是所有成功拍摄记录，`selected` 指向每个任务最后选用的素材。日常抽帧默认只用选中版本。页面预览独立缩放，原始素材不含编号和 UI。目标录像采样最高约每秒 10 帧，文件帧数和时长以清单为准。相机离线时停止拍摄，磁盘剩余 <512 MiB 时暂停写入。

## 从会话生成标注图片

在本目录执行。先决定哪些工件属于训练、验证、独立测试，再抽帧。用真实工件编号替换示例；没有拍齐的集合以后另行补采。数据脚本可随整个文件夹复制到训练机使用。

```bash
cat > groups.csv <<'CSV'
specimen,split
arm-01,train
arm-02,val
arm-03,test
CSV
python3 scripts/dataset.py prepare sessions groups.csv datasets/round1
```

默认按每秒 2 帧抽取，基准照片直接复制；可改 `--fps 3`。如果只有一个样件，将分组表首列改为 `batch`，使用 `--group-by batch`，并在验收时注明只验证了跨批次。输出目录须是新目录。片段来源写入 `datasets/round1/faces.csv`，逐帧填写 `face` 一列（L、R、U）。若去除重复帧，在清单中删除对应行，上传 CVAT 时也略过它们。翻面、两面难分或只有手可填 U。

## 在 CVAT 标八个点

在项目 **Labels → Raw** 中粘贴 `templates/cvat-robot.json`，保存后检查有一个 skeleton 类型的 robot、8 个节点。把 `images/train`、`images/val`、`images/test` 分任务上传。先标 10–20 张，选择 robot 摆放骨架，按约定点位拖动节点。保留原始 CVAT 标注作母版。随后导出 **Ultralytics YOLO Pose**。详细点位和遮挡规则见[配图教程](docs/机械臂骨架判面训练教程.md)。[CVAT 官方导出说明](https://docs.cvat.ai/docs/dataset_management/formats/format-yolo-ultralytics/)

把三个任务导出的 labels 子目录分别放入 `export-labels/train`、`export-labels/val`、`export-labels/test`，保存同一项目导出的 `data.yaml` 为 `export-data.yaml`，核对三份类和点顺序一致。校验时对清单内每张图都需要一个同名 TXT，纯背景可用人工核实过的空文件。若 CVAT 不导出节点名，需要人工查看原始模板和回画图核对顺序，显式加 `--order-reviewed`。训练侧使用独立虚拟环境。

```bash
uv venv --python 3.11 .training-env
source .training-env/bin/activate
uv pip install pillow pyyaml 'scikit-learn==1.6.1' 'scipy==1.13.1'
python scripts/dataset.py verify datasets/round1 export-labels datasets/verified --config export-data.yaml
```

打开 `datasets/verified/review/` 查看实际坐标和孔点名，核对遮挡未被猜成可见点。若准备时按批次分组，校验时也传 `--group-by batch`。至少保留一个全新摆位测试手离开及翻面。所有输出目录和模型按批次分开命名。

## 两次训练

第一次只用人工标的点，比较四个中心点与八点能否可靠判左右。第二次在训练机上用实际照片训练找点网络，然后用预测点重做判面评估。参考图和临时测试数据均不应混入独立测试集。

```bash
python scripts/face_from_pose.py train datasets/verified train common.joblib --common-only
python scripts/face_from_pose.py train datasets/verified train eight.joblib
python scripts/face_from_pose.py score datasets/verified val common.joblib
python scripts/face_from_pose.py score datasets/verified val eight.joblib
uv pip install ultralytics
python scripts/train_pose.py datasets/verified --device 0
yolo pose predict model=runs/pose/first/weights/best.pt source=datasets/verified/images/val imgsz=960 save_txt=True save_conf=False project=runs/facing name=val_first
python scripts/face_from_pose.py score datasets/verified val eight.joblib --pred-labels runs/facing/val_first/labels
```

按训练机的 CUDA 环境安装 GPU 版 PyTorch。独立测试使用 `test` 代替 val，阈值在验证集定好后固定。判面重点看 L 错到 R、R 错到 L、待定被硬判为左右的次数，以及清晰样本被拒判的比例。采集页只负责录制，训练权重由训练机输出。

## 相机在线但采集页等待画面

采集页优先复用 18769 的本机原帧接口。若 18769 已在取流、但共享接口还未加载，页面会保持等待，每五秒自动重试。18769 不在线时可经项目已有的 `RTSP_URL` 独立取流。采集只接受 2560×1440 的原图或对应的正立原图。

若终端提示“等待其共享原帧接口就绪”，可在本目录运行 `../.venv/bin/python integration/enable-shared-camera.py` 只核对运行版本。允许短暂重启 18769 测试服务时，执行 `../.venv/bin/python integration/enable-shared-camera.py --restart-18769` 安装并激活接口。脚本保留旧版，重启后会读取一帧并核对原始尺寸；失败时恢复旧版。已开启的新版采集页会自动切换，无需重复拍摄已保存素材。
