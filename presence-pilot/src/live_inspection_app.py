"""Latest-frame-only SOARM inspection window with optional numeric diagnostics."""
import argparse
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
import fcntl
import json
from pathlib import Path
import signal
import threading
import time
import tkinter as tk
from tkinter import ttk

import poe_preview as preview
import cv2
import numpy as np

import live_inspection as live
import right_inspection as base
import right27_inspection as right27


MAX_AGE = .6
BACKGROUND = '#081118'
SURFACE = '#0e1b23'
ELEVATED = '#152630'
VIDEO = '#050d12'
INK = '#f4f8fa'
MUTED = '#92a9b6'
LINE = '#28434b'
ACCENT = '#12e6ac'
SELECTED = '#10332f'
STATES = {
    'installed': ('已装', ACCENT),
    'missing': ('空孔', '#f07171'),
    'review': ('需复核', '#f5b94f'),
    'unlocated': ('未定位', MUTED),
}
MARKER_COLORS = {
    name: tuple(bytes.fromhex(color[1:])[::-1])
    for name, (_, color) in STATES.items()
}
REQUIREMENTS = {'pending': '待确认', 'required': '应装', 'reserved': '设计留空'}
LOCATIONS = {'located': '已定位', 'alignment': '部件失配', 'out_of_frame': '出画',
             'occluded': '疑似遮挡', 'rim_unclear': '孔缘不清', 'unavailable': '待定位'}


@dataclass(frozen=True)
class Packet:
    frame: np.ndarray
    rows: dict
    seq: int
    received_at: float
    generation: int


class LatestInspection:
    """One reader, one inspection worker, one result slot. Reset invalidates in-flight work."""
    def __init__(self, camera, engine):
        self.camera, self.engine = camera, engine
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.generation = 0
        self.min_seq = -1
        self.packet = None
        self.worker = threading.Thread(target=self.run, daemon=True)
        self.worker.start()

    def reset(self):
        _, seq, _, _, _, _ = self.camera.snapshot()
        with self.lock:
            self.generation += 1
            self.min_seq = seq
            self.packet = None

    def snapshot(self):
        with self.lock:
            return self.packet, self.generation

    def run(self):
        active, last_seq = -1, -1
        while not self.stop_event.is_set():
            with self.lock:
                generation, minimum = self.generation, self.min_seq
            if generation != active:
                self.engine.reset()
                active, last_seq = generation, minimum
            frame, seq, at, connected, _, _ = self.camera.snapshot()
            if not connected or frame is None or time.monotonic()-at >= MAX_AGE:
                self.engine.reset()
                with self.lock:
                    self.packet = None
                last_seq = seq
                self.stop_event.wait(.02)
                continue
            if seq <= last_seq:
                self.stop_event.wait(.005)
                continue
            last_seq = seq
            try:
                upright, rows = self.engine.inspect(frame)
            except (ValueError, cv2.error) as error:
                self.engine.reset()
                upright = frame
                rows = self.engine.empty(f'检测不可用：{error}')
            _, _, latest_at, connected, _, _ = self.camera.snapshot()
            with self.lock:
                # Never publish pre-reset, old-stream or excessively delayed frames.
                if active == self.generation and connected and time.monotonic()-latest_at < MAX_AGE and time.monotonic()-at < MAX_AGE:
                    self.packet = Packet(upright, rows, seq, at, active)
                else:
                    self.engine.reset()
                    self.packet = None

    def close(self):
        self.stop_event.set()
        self.worker.join()


class LiveWindow:
    def __init__(self, root, camera, engine, metrics=None):
        self.root, self.camera = root, camera
        self.engine, self.metrics = engine, metrics
        self.inspection = LatestInspection(camera, engine)
        self.focus = tk.StringVar(root, '整机')
        self.shown = None
        self.image = None
        self.rows = engine.empty('正在连接相机')
        self.selected = None
        self.camera_state = None
        self.detail_open = False
        self.tiles, self.tile_states = {}, {}
        self.hits = {}
        self.display_times = deque(maxlen=120)
        self.latencies = deque(maxlen=120)
        self.last_log = time.monotonic()
        self.group_holes = {g['name']: tuple(h['id'] for h in g['holes']) for g, _ in engine.groups}

        title = 'SOARM 右壁面实时检测' + (' · 27 孔' if len(self.rows) == 27 else '')
        root.title(title)
        root.geometry(f'{min(1280, root.winfo_screenwidth() - 40)}x{min(820, root.winfo_screenheight() - 62)}')
        root.minsize(900, 580)
        root.configure(bg=BACKGROUND)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)

        self.style_widgets()
        self.make_header()
        self.make_video()
        self.make_overview()
        root.bind('<Return>', self.relocate)
        root.protocol('WM_DELETE_WINDOW', root.quit)
        self.set_camera_state('connecting')
        self.update_results()
        root.after(30, self.tick)

    def style_widgets(self):
        style = ttk.Style(self.root)
        style.theme_use('clam')
        style.configure('SOARM.TButton', font=('TkDefaultFont', 10), background=ELEVATED,
                        foreground=INK, bordercolor=LINE, lightcolor=ELEVATED, darkcolor=ELEVATED,
                        focuscolor=ACCENT, padding=(8, 5))
        style.map('SOARM.TButton', background=[('selected', SELECTED), ('pressed', SELECTED),
                                               ('active', '#203542')],
                  bordercolor=[('focus', ACCENT), ('selected', '#1b8f76')])
        style.configure('Hole.SOARM.TButton', font=('TkDefaultFont', 9),
                        padding=(4, 5), anchor='center')
        style.configure('Primary.SOARM.TButton', background=ACCENT, foreground=BACKGROUND,
                        font=('TkDefaultFont', 10, 'bold'), padding=(14, 7),
                        lightcolor=ACCENT, darkcolor=ACCENT, bordercolor=ACCENT, focuscolor=INK)
        style.map('Primary.SOARM.TButton', background=[('pressed', '#0cbd8d'), ('active', '#50eec3')])
        style.configure('View.SOARM.TCombobox', fieldbackground=ELEVATED, background=ELEVATED,
                        foreground=INK, bordercolor=LINE, lightcolor=ELEVATED, darkcolor=ELEVATED,
                        arrowcolor=INK, padding=5)
        style.map('View.SOARM.TCombobox', fieldbackground=[('readonly', ELEVATED)],
                  bordercolor=[('focus', ACCENT)], selectbackground=[('readonly', ELEVATED)],
                  selectforeground=[('readonly', INK)])
        self.root.option_add('*TCombobox*Listbox.background', ELEVATED)
        self.root.option_add('*TCombobox*Listbox.foreground', INK)
        self.root.option_add('*TCombobox*Listbox.selectBackground', SELECTED)
        self.root.option_add('*TCombobox*Listbox.selectForeground', INK)

    def make_header(self):
        header = tk.Frame(self.root, bg=BACKGROUND)
        header.grid(row=0, column=0, columnspan=2, sticky='ew', padx=16, pady=12)
        tk.Label(header, text='SOARM 右壁面检测', bg=BACKGROUND, fg=INK,
                 font=('TkDefaultFont', 17, 'bold')).pack(side='left')
        ttk.Button(header, text='重新定位', style='Primary.SOARM.TButton',
                   command=self.relocate).pack(side='right')
        self.connection = tk.Label(header, bg=BACKGROUND, fg=MUTED, font=('TkDefaultFont', 10))
        self.connection.pack(side='right', padx=(8, 16))
        self.pose_banner = tk.Label(self.root, bg=STATES['review'][1], fg=BACKGROUND,
                                    font=('TkDefaultFont', 10, 'bold'), anchor='w', padx=12, pady=4)

    def make_video(self):
        camera_panel = tk.Frame(self.root, bg=SURFACE, highlightbackground=LINE, highlightthickness=1)
        camera_panel.grid(row=1, column=0, sticky='nsew', padx=(16, 12), pady=(0, 16))
        toolbar = tk.Frame(camera_panel, bg=SURFACE)
        toolbar.pack(fill='x', padx=12, pady=8)
        tk.Label(toolbar, text='实时画面', bg=SURFACE, fg=INK,
                 font=('TkDefaultFont', 10, 'bold')).pack(side='left')
        self.view = ttk.Combobox(toolbar, style='View.SOARM.TCombobox', state='readonly',
                                 textvariable=self.focus, values=('整机', *self.group_holes), width=20)
        self.view.pack(side='right')
        self.view.bind('<<ComboboxSelected>>', lambda _: self.render())
        self.canvas = tk.Canvas(camera_panel, bg=VIDEO, highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        self.photo = tk.PhotoImage(master=self.root)
        self.image_item = self.canvas.create_image(0, 0, anchor='nw', image=self.photo, state='hidden')
        self.placeholder = self.canvas.create_text(0, 0, fill=MUTED, font=('TkDefaultFont', 12))
        self.canvas.bind('<Configure>', lambda _: self.render())
        self.canvas.bind('<Button-1>', self.select_marker)

    def make_overview(self):
        panel = tk.Frame(self.root, bg=SURFACE, highlightbackground=LINE, highlightthickness=1)
        panel.grid(row=1, column=1, sticky='nsew', padx=(0, 16), pady=(0, 16))
        summary = tk.Frame(panel, bg=SURFACE)
        summary.pack(fill='x', padx=16, pady=(16, 8))
        tk.Label(summary, text='已定位', bg=SURFACE, fg=MUTED,
                 font=('TkDefaultFont', 11)).pack(anchor='w')
        self.count = tk.Label(summary, bg=SURFACE, fg=INK, font=('TkDefaultFont', -46, 'bold'))
        self.count.pack(anchor='w')

        self.dots = {state: self.make_dot(state, color) for state, (_, color) in STATES.items()}
        holes = tk.Frame(panel, bg=SURFACE)
        holes.pack(fill='x', padx=16, pady=(0, 12))
        tk.Label(holes, text='螺丝试判', bg=SURFACE, fg=INK,
                 font=('TkDefaultFont', 10, 'bold')).pack(anchor='w', pady=(0, 6))
        legend = tk.Frame(holes, bg=SURFACE)
        legend.pack(fill='x', pady=(0, 8))
        for state, (label, _) in STATES.items():
            tk.Label(legend, text=label, image=self.dots[state], compound='left', padx=2,
                     bg=SURFACE, fg=MUTED, font=('TkDefaultFont', 9)).pack(side='left', padx=(0, 8))

        grid = tk.Frame(holes, bg=SURFACE)
        grid.pack(fill='x')
        for column in range(6):
            grid.columnconfigure(column, weight=1, uniform='hole')
        for index, number in enumerate(self.rows):
            row, column = divmod(index, 6)
            tile = ttk.Button(grid, text=number, compound='left', image=self.dots['unlocated'],
                              width=0, style='Hole.SOARM.TButton', command=lambda n=number: self.select_hole(n))
            tile.grid(row=row, column=column, sticky='ew', padx=(0, 5 if column < 5 else 0), pady=(0, 5))
            self.tiles[number] = tile

        self.detail = tk.Frame(panel, bg=ELEVATED, highlightbackground=LINE, highlightthickness=1)
        detail_header = tk.Frame(self.detail, bg=ELEVATED)
        detail_header.pack(fill='x', padx=10, pady=(8, 4))
        self.detail_title = tk.Label(detail_header, bg=ELEVATED, fg=INK,
                                     font=('TkDefaultFont', 11, 'bold'))
        self.detail_title.pack(side='left')
        self.detail_status = tk.Label(detail_header, bg=ELEVATED, font=('TkDefaultFont', 10))
        self.detail_status.pack(side='right')
        self.detail_reason = tk.Label(self.detail, bg=ELEVATED, fg=MUTED, justify='left',
                                      wraplength=290, font=('TkDefaultFont', 10))
        self.detail_reason.pack(anchor='w', padx=10, pady=(0, 5))
        self.detail_toggle = ttk.Button(self.detail, text='展开定位详情', style='SOARM.TButton',
                                        command=self.toggle_detail)
        self.detail_toggle.pack(anchor='w', padx=10, pady=(0, 8))
        self.detail_numbers = tk.Label(self.detail, bg=ELEVATED, fg=MUTED, justify='left',
                                       wraplength=290, font=('TkDefaultFont', 9))

    def make_dot(self, state, color):
        dot = tk.PhotoImage(master=self.root, width=12, height=10)
        for y in range(9):
            for x in range(9):
                d = (x - 4) ** 2 + (y - 4) ** 2
                if d <= 14 and (state != 'unlocated' or d >= 7):
                    dot.put(color, (x, y))
        return dot

    def set_camera_state(self, state):
        if self.camera_state != state:
            self.camera_state = state
            caption = {'connecting': '相机连接中', 'online': '相机在线', 'offline': '相机断流'}[state]
            color = {'connecting': MUTED, 'online': ACCENT, 'offline': STATES['review'][1]}[state]
            self.connection.configure(text=f'●  {caption}', fg=color)

    def relocate(self, event=None):
        self.inspection.reset()
        self.shown = None
        self.rows = self.engine.empty('正在重新定位')
        self.update_results()
        self.render()
        return 'break'

    def select_hole(self, number):
        group = self.group_holes.get(self.focus.get())
        if group and number not in group:
            self.focus.set(next(name for name, numbers in self.group_holes.items() if number in numbers))
        elif self.selected == number:
            return
        self.selected = number
        self.detail.pack(fill='x', padx=16, pady=(0, 12))
        self.update_results()
        self.render()

    def select_marker(self, event):
        closest = None
        best = float('inf')
        for number, (x, y, radius) in self.hits.items():
            distance = (x - event.x) ** 2 + (y - event.y) ** 2
            if distance <= (radius + 6) ** 2 and distance < best:
                closest, best = number, distance
        if closest is not None:
            self.tiles[closest].focus_set()
            self.select_hole(closest)

    def toggle_detail(self):
        self.detail_open = not self.detail_open
        if self.detail_open:
            self.detail_toggle.configure(text='收起定位详情')
            self.detail_numbers.pack(anchor='w', padx=10, pady=(0, 8))
        else:
            self.detail_toggle.configure(text='展开定位详情')
            self.detail_numbers.pack_forget()
        self.update_detail()

    def update_results(self):
        reason = getattr(self.engine, 'pose_reason', '')
        if reason:
            self.pose_banner.configure(text=f'场景姿态越界：{reason} —— 请对照标准姿态重摆，本轮不出判定')
            self.pose_banner.grid(row=2, column=0, columnspan=2, sticky='ew', padx=16, pady=(0, 10))
        else:
            self.pose_banner.grid_remove()
        count = sum(row.center is not None for row in self.rows.values())
        detected = self.shown is not None and self.shown[0] == 'detected'
        total = f'{count if detected else "—"}/{len(self.rows)}'
        if self.count.cget('text') != total:
            self.count.configure(text=total)
        for number, row in self.rows.items():
            state = row.status if row.center is not None else 'unlocated'
            selected = number == self.selected
            if self.tile_states.get(number) != (state, selected):
                tile = self.tiles[number]
                tile.configure(image=self.dots[state])
                tile.state(['selected' if selected else '!selected'])
                self.tile_states[number] = (state, selected)
        self.update_detail()

    def update_detail(self):
        if self.selected is None:
            return
        number, row = self.selected, self.rows[self.selected]
        state = row.status if row.center is not None else 'unlocated'
        label, color = STATES[state]
        if state == 'missing' and row.configured == 'required':
            label = '疑似漏装'
        if row.center is None:
            label = LOCATIONS.get(row.location, label) if row.location != 'unavailable' else label
        reason = row.reason if row.center is not None else (row.location_reason or row.reason)
        for widget, text in ((self.detail_title, number), (self.detail_reason, reason)):
            if widget.cget('text') != text:
                widget.configure(text=text)
        if self.detail_status.cget('text') != label or self.detail_status.cget('fg') != color:
            self.detail_status.configure(text=label, fg=color)
        if self.detail_open:
            center = '—' if row.center is None else f'{row.center[0]:.1f}, {row.center[1]:.1f}'
            score = '—' if row.quality is None else f'{row.quality:.1f}'
            values = f'孔心 {center}    孔缘分 {score}\n应装状态  {REQUIREMENTS[row.configured]}'
            if self.detail_numbers.cget('text') != values:
                self.detail_numbers.configure(text=values)

    def record(self, packet, shown_at):
        if self.metrics is None:
            return
        rows = {}
        for n, r in packet.rows.items():
            center = None if r.center is None else [round(v, 2) for v in r.center]
            rows[n] = {'center': center, 'location': r.location, 'quality': r.quality,
                       'location_reason': r.location_reason, 'verdict': r.status, 'reason': r.reason}
        print(json.dumps({'seq': packet.seq, 'generation': packet.generation, 'rendered_at': shown_at,
                          'latency_ms': (shown_at - packet.received_at) * 1000, 'holes': rows},
                         ensure_ascii=False, separators=(',', ':')), file=self.metrics)

    def tick(self):
        frame, seq, at, connected, _, _ = self.camera.snapshot()
        packet, generation = self.inspection.snapshot()
        now = time.monotonic()
        if not connected or frame is None or now - at >= MAX_AGE:
            state = 'connecting' if self.camera_state == 'connecting' else 'offline'
            self.set_camera_state(state)
            token = (state, generation)
            if self.shown != token:
                self.shown = token
                self.image = None
                self.rows = self.engine.empty('正在连接相机' if state == 'connecting' else '相机断流或无新帧')
                self.update_results()
                self.render()
        else:
            self.set_camera_state('online')
            if packet is not None and packet.generation == generation and now - packet.received_at < MAX_AGE:
                token = ('detected', generation, packet.seq)
                if token != self.shown:
                    self.shown = token
                    self.image, self.rows = packet.frame, packet.rows
                    self.update_results()
                    self.render()
                    shown_at = time.monotonic()
                    self.display_times.append(shown_at)
                    self.latencies.append((shown_at - packet.received_at) * 1000)
                    self.record(packet, shown_at)
            else:
                token = ('raw', generation, seq)
                if token != self.shown:
                    self.shown = token
                    try:
                        self.image = base.upright(frame)
                    except ValueError:
                        self.image = frame
                    self.rows = self.engine.empty('正在重新定位')
                    self.update_results()
                    self.render()
        if now - self.last_log >= 5:
            recent = [t for t in self.display_times if t >= self.last_log]
            if recent:
                print(f'live display {len(recent)/(now-self.last_log):.1f} fps; '
                      f'frame-to-render median {np.median(self.latencies):.0f} ms; '
                      f'located {sum(r.center is not None for r in self.rows.values())}/{len(self.rows)}', flush=True)
            self.last_log = now
        self.root.after(25, self.tick)

    def render(self):
        self.hits.clear()
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if self.image is None or min(w, h) < 20:
            self.canvas.itemconfigure(self.image_item, state='hidden')
            caption = '相机断流，正在重连' if self.camera_state == 'offline' else '等待相机画面'
            self.canvas.itemconfigure(self.placeholder, text=caption, state='normal')
            self.canvas.coords(self.placeholder, w // 2, h // 2)
            return

        image = self.image
        x0 = y0 = 0
        numbers = self.group_holes.get(self.focus.get())
        visible = [(n, self.rows[n]) for n in (numbers or self.rows) if self.rows[n].center is not None]
        if numbers and visible:
            points = np.asarray([row.center for _, row in visible])
            x0, y0 = np.maximum(0, points.min(axis=0).astype(int) - 85)
            x1, y1 = np.minimum([image.shape[1], image.shape[0]], points.max(axis=0).astype(int) + 85)
            image = image[y0:y1, x0:x1]

        scale = min(w / image.shape[1], h / image.shape[0], 3.0)
        sw, sh = max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))
        left, top = (w - sw) // 2, (h - sh) // 2
        display = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        marks = []
        for number, row in visible:
            x, y = row.center
            center = round((x - x0) * sw / image.shape[1]), round((y - y0) * sh / image.shape[0])
            radius = max(4, round(row.diameter * scale / 2))
            color = MARKER_COLORS[row.status]
            cv2.circle(display, center, radius, (7, 14, 19), 3, cv2.LINE_AA)
            cv2.circle(display, center, radius, color, 1, cv2.LINE_AA)
            self.hits[number] = (left + center[0], top + center[1], radius)
            marks.append((number, center, radius))

        occupied = []
        for number, center, radius in sorted(marks, key=lambda mark: mark[0] != self.selected):
            selected = number == self.selected
            if selected:
                cv2.circle(display, center, radius + 3, (246, 249, 250), 1, cv2.LINE_AA)
            if numbers or selected:
                self.draw_label(display, number, center, radius, occupied, marks)
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        self.photo.configure(data=f'P6\n{sw} {sh}\n255\n'.encode() + rgb.tobytes(), format='PPM')
        self.canvas.coords(self.image_item, left, top)
        self.canvas.itemconfigure(self.image_item, state='normal')
        self.canvas.itemconfigure(self.placeholder, state='hidden')

    def draw_label(self, image, number, center, radius, occupied, marks):
        x, y = center
        font = cv2.FONT_HERSHEY_SIMPLEX
        (width, height), _ = cv2.getTextSize(number, font, .46, 1)
        width, height = width + 8, height + 8
        gap = radius + 5
        options = [(x + gap, y - height // 2), (x - gap - width, y - height // 2),
                   (x - width // 2, y - gap - height), (x - width // 2, y + gap)]
        blocked = occupied + [(cx - r - 2, cy - r - 2, cx + r + 2, cy + r + 2)
                              for _, (cx, cy), r in marks]
        positions = [(max(1, min(px, image.shape[1] - width - 1)),
                      max(1, min(py, image.shape[0] - height - 1))) for px, py in options]
        px, py = min(positions, key=lambda p: sum(
            max(0, min(p[0] + width, right) - max(p[0], left))
            * max(0, min(p[1] + height, bottom) - max(p[1], top))
            for left, top, right, bottom in blocked))
        cv2.rectangle(image, (px, py), (px + width, py + height), (26, 36, 45), -1)
        cv2.putText(image, number, (px + 4, py + height - 5), font, .46, (250, 248, 244), 1, cv2.LINE_AA)
        occupied.append((px, py, px + width, py + height))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=base.DEFAULT_DATA)
    parser.add_argument('--display')
    parser.add_argument('--url')
    parser.add_argument('--profile', choices=('pilot8', 'right27'), default='pilot8')
    parser.add_argument('--metrics', type=Path, help='将数值验收记录写入新的 JSONL 文件')
    args = parser.parse_args()
    preview.pick_display(args.display)
    cv2.setLogLevel(0)
    cv2.setNumThreads(2)
    url = preview.resolve_url(args.url)
    with (args.data/'.desktop.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, '此标定已有一个检查窗口打开。\n')
        engine = right27.RightWallInspector(args.data) if args.profile == 'right27' else live.LiveInspector(args.data)
        with (args.metrics.open('x', encoding='utf-8', buffering=1) if args.metrics else nullcontext()) as metrics:
            root = tk.Tk()
            interrupted = threading.Event()
            for signum in (signal.SIGINT, signal.SIGTERM):
                signal.signal(signum, lambda *_: interrupted.set())

            def check_interrupt():
                if interrupted.is_set():
                    root.quit()
                else:
                    root.after(50, check_interrupt)

            camera = preview.Camera(url)
            window = None
            try:
                window = LiveWindow(root, camera, engine, metrics)
                root.after(0, check_interrupt)
                root.mainloop()
            finally:
                if window:
                    window.inspection.close()
                camera.stop()
                root.destroy()


if __name__ == '__main__':
    main()
