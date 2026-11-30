"""Jetson desktop controls for right-side calibration, sampling and checks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import fcntl
from pathlib import Path
import time
import tkinter as tk
from tkinter import messagebox, ttk

import poe_preview as preview
import right_inspection as inspection

cv2 = preview.cv2
STATES = {"pending": "待确认", "required": "应装", "reserved": "设计留空"}
RESULTS = {"pass": "当前试点孔通过", "missing": "检测到漏装", "review": "需复核", "sample": "样本已记录"}


class InspectionWindow:
    def __init__(self, root, data, camera):
        self.root, self.data, self.camera = root, data, camera
        self.config = inspection.load_template(data)
        self.reference = inspection.read_image(data / self.config["reference"])
        self.work = ThreadPoolExecutor(max_workers=1)
        self.job = None
        self.last_image = None
        self.last_result = None
        self.last_report = None
        self.view = tk.StringVar(value="实时")
        self.status = tk.StringVar(value="正在连接相机")
        self.full_result = tk.BooleanVar(value=False)
        self.state = tk.StringVar()
        self.diameter = tk.StringVar()
        self.target = tk.StringVar()
        self.scope = tk.StringVar()
        self.reference_saved = True
        self.displayed_area = None

        root.title("SOARM 右壁面检查")
        width = min(1100, root.winfo_screenwidth() - 40)
        height = min(780, root.winfo_screenheight() - 62)
        root.geometry(f"{width}x{height}")
        root.minsize(800, 600)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)

        header = ttk.Frame(root, padding=12)
        header.grid(row=0, sticky="ew")
        ttk.Label(header, text="SOARM 右壁面检查", font=("TkDefaultFont", 17, "bold")).pack(side="left")
        for label in ("实时", "标定", "结果"):
            ttk.Radiobutton(header, text=label, variable=self.view, value=label,
                            command=self.refresh).pack(side="left", padx=(14, 0))
        ttk.Checkbutton(header, text="结果显示整机", variable=self.full_result,
                        command=self.refresh).pack(side="left", padx=(14, 0))
        ttk.Label(header, textvariable=self.status).pack(side="right")

        self.canvas = tk.Canvas(root, background="#20262e", highlightthickness=0)
        self.canvas.grid(row=1, column=0, sticky="nsew", padx=(10, 0))
        self.canvas.bind("<Button-1>", self.mark_center)
        self.canvas.bind("<Configure>", lambda _event: self.refresh())

        panel = ttk.Frame(root, padding=12, width=356)
        panel.grid(row=1, column=1, sticky="nsew")
        panel.columnconfigure(0, weight=1)
        self.scope_label = ttk.Label(panel, textvariable=self.scope, wraplength=330)
        self.scope_label.grid(row=0, sticky="w")
        self.table = ttk.Treeview(panel, show="headings", height=8,
                                  columns=("id", "scope", "samples", "result"), selectmode="browse")
        for key, title, width in (("id", "孔号", 50), ("scope", "要求", 72),
                                  ("samples", "已装 / 空孔", 93), ("result", "检查结果", 90)):
            self.table.heading(key, text=title)
            self.table.column(key, width=width, minwidth=width, stretch=False, anchor="center")
        self.table.grid(row=1, column=0, sticky="ew", pady=(6, 6))
        scrollbar = ttk.Scrollbar(panel, orient="vertical", command=self.table.yview)
        scrollbar.grid(row=1, column=1, sticky="ns", pady=(6, 6))
        self.table.configure(yscrollcommand=scrollbar.set)
        self.table.bind("<<TreeviewSelect>>", self.select_hole)
        self.detail = ttk.Label(panel, wraplength=325, text="选中孔号可查看详情。")
        self.detail.grid(row=2, sticky="w")

        calibrate = ttk.LabelFrame(panel, text="现场标定", padding=8)
        calibrate.grid(row=3, sticky="ew", pady=(10, 0))
        calibrate.columnconfigure(1, weight=1)
        self.buttons = []
        self.state_box = ttk.Combobox(calibrate, state="readonly", width=9,
                                      values=list(STATES.values()), textvariable=self.state)
        self.state_box.grid(row=0, column=0, sticky="ew")
        self.button(calibrate, "应用应装状态", self.set_state, 0, 1)
        self.point_box = ttk.Combobox(calibrate, state="readonly", width=15, textvariable=self.target)
        self.point_box.grid(row=1, column=0, sticky="ew")
        self.point_box.bind("<<ComboboxSelected>>", lambda _event: self.refresh())
        diameter_box = ttk.Frame(calibrate)
        diameter_box.grid(row=1, column=1, sticky="ew")
        ttk.Entry(diameter_box, textvariable=self.diameter, width=5).pack(side="left")
        self.diameter_button = ttk.Button(diameter_box, text="应用直径", command=self.set_diameter)
        self.diameter_button.pack(side="left", padx=2)
        self.buttons.append(self.diameter_button)
        self.button(calibrate, "用当前帧作参考", self.new_reference, 2, 0)
        self.button(calibrate, "保存标定", self.save, 2, 1)
        self.button(calibrate, "切换连杆试点组", self.switch_group, 3, 0)

        samples = ttk.LabelFrame(panel, text="人工确认后采样", padding=8)
        samples.grid(row=4, sticky="ew", pady=(10, 0))
        self.button(samples, "应装孔全装", lambda: self.sample("installed", all_holes=True), 0, 0)
        self.button(samples, "本孔已装", lambda: self.sample("installed"), 0, 1)
        self.button(samples, "本孔空孔", lambda: self.sample("missing"), 0, 2)
        self.button(panel, "检查一次  Enter", lambda: self.start(), 5, 0)
        self.hint = ttk.Label(panel, wraplength=325,
                              text="先在标定图核对孔号和应装状态。样本数按独立采样次数计。")
        self.hint.grid(row=6, sticky="w", pady=(4, 0))
        root.bind("<Return>", self.enter)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.populate()
        if self.table.get_children():
            self.table.selection_set(self.table.get_children()[0])
        root.after(40, self.tick)

    def button(self, parent, title, command, row, column):
        button = ttk.Button(parent, text=title, command=command)
        button.grid(row=row, column=column, sticky="ew", padx=2, pady=3)
        self.buttons.append(button)

    def enter(self, event):
        if not isinstance(event.widget, (ttk.Entry, ttk.Combobox)):
            self.start()

    def selected(self):
        selection = self.table.selection()
        if selection:
            number = selection[0]
            for group in self.config["groups"]:
                for hole in group["holes"]:
                    if hole["id"] == number:
                        return group, hole
        return None, None

    def populate(self):
        selected = self.table.selection()
        self.table.delete(*self.table.get_children())
        try:
            inspector = inspection.Inspector(self.data) if self.reference_saved else None
        except (ValueError, OSError, KeyError, cv2.error):
            inspector = None
        active = [group for group in self.config["groups"] if group["enabled"]]
        self.scope.set("  /  ".join(group["name"] for group in active))
        for group in active:
            for hole in group["holes"]:
                number = hole["id"]
                items = inspector.samples(number) if inspector and number in inspector.holes else None
                counts = f"{len(items['installed'])} / {len(items['missing'])}" if items is not None else "—"
                row = self.last_report["holes"].get(number) if self.last_report else None
                outcome = inspection.LABELS[row["status"]] if row else "—"
                self.table.insert("", "end", iid=number, values=(number, STATES[hole["state"]], counts, outcome))
        if selected and self.table.exists(selected[0]):
            self.table.selection_set(selected)
        elif self.table.get_children():
            self.table.selection_set(self.table.get_children()[0])

    def select_hole(self, _event=None):
        group, hole = self.selected()
        if hole is None:
            return
        self.state.set(STATES[hole["state"]])
        self.diameter.set(str(hole["diameter"]))
        choices = ["孔口中心"] + [f"锚点 {i}" for i in range(1, len(group["anchors"])+1)]
        self.point_box["values"] = choices
        self.target.set(choices[0])
        row = self.last_report["holes"].get(hole["id"]) if self.last_report else None
        if row:
            reason = row["reason"]
        else:
            reason = "核对编号时可切到标定图。"
        self.detail.config(text=f"{hole['id']}　{reason}")
        self.refresh()

    def dirty(self):
        self.reference_saved = False
        self.last_report, self.last_result = None, None
        self.hint.config(text="标定待保存。请核对后点击「保存标定」。")
        self.populate()
        self.refresh()

    def set_state(self):
        _, hole = self.selected()
        state = next((key for key, title in STATES.items() if title == self.state.get()), None)
        if hole and state and hole["state"] != state:
            hole["state"] = state
            self.dirty()

    def set_diameter(self):
        _, hole = self.selected()
        try:
            diameter = int(self.diameter.get())
            if not 12 <= diameter <= 120:
                raise ValueError
        except ValueError:
            self.hint.config(text="孔口直径填 12–120 像素。")
            return
        if hole:
            hole["diameter"] = diameter
            self.dirty()

    def switch_group(self):
        alternatives = [group for group in self.config["groups"] if group.get("alternative") == "pilot_link"]
        if len(alternatives) != 2:
            self.hint.config(text="当前标定只有一个连杆范围。")
            return
        first, second = alternatives
        first["enabled"], second["enabled"] = not first["enabled"], not second["enabled"]
        self.dirty()

    def new_reference(self):
        frame, _, observed, connected, _, _ = self.camera.snapshot()
        if frame is None or not connected or time.monotonic() - observed > .35:
            self.hint.config(text="相机画面暂不可用。")
            return
        try:
            reference = inspection.upright(frame)
            name = inspection.save_reference(self.data, frame)
        except (ValueError, OSError, cv2.error) as error:
            self.hint.config(text=str(error))
            return
        if name == self.config["reference"]:
            return
        self.reference = reference
        self.config["reference"] = name
        for group in self.config["groups"]:
            for hole in group["holes"]:
                hole["state"] = "pending"
        self.view.set("标定")
        self.dirty()
        self.hint.config(text="参考图已换。请重新核对锚点、孔口与应装状态；旧图和样本保留。")

    def save(self):
        candidate = deepcopy(self.config)
        try:
            inspection.Inspector(self.data, config=candidate)
            inspection.write_json(self.data / "template.json", candidate)
        except (ValueError, OSError, KeyError, cv2.error) as error:
            self.hint.config(text=f"标定未保存：{error}")
            return
        self.reference_saved = True
        self.populate()
        self.hint.config(text="标定已保存。每个应装孔先采集至少 5 次已装和 5 次空孔。")

    def mark_center(self, event):
        if self.view.get() != "标定" or self.displayed_area is None or self.job:
            return
        group, hole = self.selected()
        if hole is None:
            return
        left, top, scale_x, scale_y, origin_x, origin_y, width, height = self.displayed_area
        if not (left <= event.x < left+width and top <= event.y < top+height):
            return
        center = [round((event.x-left)/scale_x)+origin_x, round((event.y-top)/scale_y)+origin_y]
        item = self.target.get()
        marked = group["anchors"][int(item.split()[-1])-1] if item.startswith("锚点") else hole
        marked["center"] = center
        self.dirty()
        self.target.set(item)
        self.refresh()

    def sample(self, state, all_holes=False):
        _, hole = self.selected()
        if all_holes:
            tags = {item["id"]: state for group in self.config["groups"] if group["enabled"]
                    for item in group["holes"] if item["state"] == "required"}
        else:
            tags = {hole["id"]: state} if hole and hole["state"] == "required" else {}
        if not tags:
            self.hint.config(text="请在标定中确认应装孔，并保存后采样。")
            return
        self.start(tags)

    def start(self, tags=None):
        if self.job:
            return
        if not self.reference_saved:
            self.hint.config(text="请先保存标定。")
            return
        self.hint.config(text="正在采集三张新帧，请保持机械臂静止。")
        for button in self.buttons:
            button.state(["disabled"])
        self.job = self.work.submit(self.run, time.monotonic(), tags)

    def run(self, triggered, tags):
        frames, reason = inspection.capture_burst(self.camera, triggered)
        return inspection.Inspector(self.data).run(frames, reason, tags)

    def tick(self):
        frame, _, at, connected, fps, _ = self.camera.snapshot()
        if frame is not None and connected and time.monotonic()-at < .6:
            self.status.set(f"相机在线  {frame.shape[1]}×{frame.shape[0]}  {fps:.0f} fps")
            if self.view.get() == "实时" and frame is not self.last_image:
                self.last_image = frame
                try:
                    self.render(inspection.upright(frame))
                except ValueError as error:
                    self.status.set(str(error))
        else:
            self.status.set("等待相机新帧")
        if self.job and self.job.done():
            try:
                folder, report = self.job.result()
                self.last_report = report
                self.last_result = inspection.read_image(folder / "result.png") if report["frames"] else None
                self.view.set("结果")
                self.populate()
                message = f"{RESULTS[report['result']]} · {folder.name}"
                if report["capture_issue"]:
                    message += f" · {report['capture_issue']}"
                if report["result"] == "sample":
                    saved = [number for number, row in report["holes"].items() if row["sample_saved"]]
                    message += f" · {', '.join(saved)}"
                self.hint.config(text=message)
                print(f"{report['result']} {folder}", flush=True)
                self.refresh()
            except (OSError, ValueError, KeyError, cv2.error) as error:
                self.hint.config(text=f"检查失败，需复核：{error}")
            finally:
                self.job = None
                for button in self.buttons:
                    button.state(["!disabled"])
        self.root.after(55, self.tick)

    def refresh(self):
        view = self.view.get()
        if view == "实时":
            if self.last_image is not None:
                try:
                    self.render(inspection.upright(self.last_image))
                except ValueError:
                    self.canvas.delete("all")
            return
        if view == "结果":
            if self.last_result is not None:
                group, _ = self.selected()
                centers = [self.last_report["holes"][hole["id"]]["centers"] for hole in group["holes"]] if group else []
                centers = [points[-1] for points in centers if points and points[-1] is not None]
                image = self.last_result
                if centers and not self.full_result.get():
                    x0, y0, x1, y1 = self.area(image, centers)
                    image = image[y0:y1, x0:x1]
                self.render(image)
            else:
                self.canvas.delete("all")
                self.displayed_area = None
            return
        group, selected = self.selected()
        if group is None:
            return
        centers = [item["center"] for item in group["anchors"] + group["holes"]]
        x0, y0, x1, y1 = self.area(self.reference, centers)
        image = self.reference[y0:y1, x0:x1].copy()
        middle_x = sum(hole["center"][0] for hole in group["holes"]) / len(group["holes"])
        for hole in group["holes"]:
            x, y = hole["center"]
            state = {"pending": "review", "required": "installed", "reserved": "reserved"}[hole["state"]]
            label = hole["id"] + ("*" if hole is selected else "")
            inspection.draw_hole(image, label, (x-x0, y-y0), hole["diameter"], state, left=x < middle_x)
        for i, anchor in enumerate(group["anchors"], 1):
            x, y = anchor["center"]
            inspection.draw_hole(image, f"A{i}", (x-x0, y-y0), anchor["radius"]*2, "anchor")
        self.render(image, (x0, y0))

    @staticmethod
    def area(image, centers):
        x, y = zip(*centers)
        return (max(0, int(min(x))-70), max(0, int(min(y))-70),
                min(image.shape[1], int(max(x))+70), min(image.shape[0], int(max(y))+70))

    def render(self, image, origin=(0, 0)):
        canvas_w, canvas_h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if canvas_w < 10 or canvas_h < 10:
            return
        height, width = image.shape[:2]
        scale = min(canvas_w/width, canvas_h/height, 2.5)
        w, h = round(width*scale), round(height*scale)
        left, top = (canvas_w-w)//2, (canvas_h-h)//2
        rgb = cv2.cvtColor(cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR),
                           cv2.COLOR_BGR2RGB)
        self.photo = tk.PhotoImage(data=f"P6\n{w} {h}\n255\n".encode() + rgb.tobytes(), format="PPM")
        self.canvas.delete("all")
        self.canvas.create_image(left, top, anchor="nw", image=self.photo)
        self.displayed_area = (left, top, w/width, h/height, *origin, w, h)

    def close(self):
        if self.job:
            self.hint.config(text="正在保存本次检查，请稍等。")
            return
        if not self.reference_saved and not messagebox.askyesno("关闭", "放弃尚未保存的标定？", parent=self.root):
            return
        self.camera.stop()
        self.work.shutdown()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=inspection.DEFAULT_DATA)
    parser.add_argument("--display")
    parser.add_argument("--url")
    args = parser.parse_args()
    cv2.setLogLevel(0)
    preview.pick_display(args.display)
    url = preview.resolve_url(args.url)
    if not (args.data / "template.json").is_file():
        parser.error(f"缺少现场标定 {args.data / 'template.json'}")
    with (args.data / ".desktop.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "此标定已有一个检查窗口打开。\n")
        root = tk.Tk()
        camera = preview.Camera(url)
        try:
            InspectionWindow(root, args.data, camera)
            root.mainloop()
        finally:
            camera.stop()


if __name__ == "__main__":
    main()
