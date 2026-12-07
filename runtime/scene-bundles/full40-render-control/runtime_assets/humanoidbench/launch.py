"""DPI-aware native scene selector with installed Chinese fonts."""
from pathlib import Path
import subprocess
import json
import os
import sys
import tkinter as tk
from tkinter import font, messagebox, ttk

ROOT = Path(__file__).resolve().parent
VIEWER_PYTHON = os.environ.get("HUMANOIDBENCH_VIEWER_PYTHON", sys.executable)
SCENES = [
    ("office", "办公室", "右侧抽屉、订书机与办公物件"),
    ("retail", "零售店", "条码扫描、取货、提篮与冷柜"),
    ("factory", "工业区", "6 类零件盒 / 每盒 3 件 / 同类小车料盒"),
    ("reference_apartment", "参考公寓", "滚筒洗衣机与双门冰箱"),
]


def build_app():
    app = tk.Tk()
    app.title("Humanoidbench · Isaac Sim RTX 场景选择")
    app.configure(bg="#edf1f5")
    families = set(font.families(app))
    family = next((f for f in ("Noto Sans CJK SC", "Microsoft YaHei", "PingFang SC", "WenQuanYi Micro Hei", "DejaVu Sans") if f in families), "TkDefaultFont")
    # Native font rendering at the display DPI; no bitmap/text image resizing.
    scale = max(1.0, app.winfo_fpixels("1i") / 96.0)
    body = font.Font(app, family=family, size=-round(18 * scale))
    title = font.Font(app, family=family, size=-round(26 * scale), weight="bold")
    button = font.Font(app, family=family, size=-round(19 * scale))
    app.option_add("*Font", body)
    app._fonts = (body, title, button)
    content = tk.Frame(app, bg="#edf1f5", padx=28, pady=22)
    content.pack(fill="both", expand=True)
    tk.Label(content, text="选择仿真场景", font=title, fg="#172b43", bg="#edf1f5").pack(anchor="w")
    tk.Label(content, text="空格：运行 / 暂停    R：重置    1 / 2：切换视角", fg="#40546b", bg="#edf1f5").pack(anchor="w", pady=(10, 14))
    backend = tk.StringVar(value='dual')
    row = tk.Frame(content, bg='#edf1f5'); row.pack(anchor='w', pady=(0,8))
    for value,text in [('dual','双引擎 · MuJoCo + Isaac RTX'),('isaac','独立 PhysX'),('mujoco','MuJoCo')]:
        tk.Radiobutton(row,text=text,variable=backend,value=value,bg='#edf1f5',fg='#172b43').pack(side='left')
    robot = tk.BooleanVar(value=False)
    robot_box = tk.Checkbutton(content, text="载入 G1 EDU + Dex3 机器人", variable=robot, bg="#edf1f5", fg="#172b43", activebackground="#edf1f5", selectcolor="#ffffff", highlightthickness=0)
    robot_box.pack(anchor="w", pady=(0, 12))
    wbc=tk.BooleanVar(value=False)
    tk.Checkbutton(content,text='WBC 站立 / 行走（非任务自动执行）',variable=wbc,bg='#edf1f5',fg='#172b43').pack(anchor='w')
    def update_backend(*_):
        if backend.get() == "isaac": robot.set(False)
        robot_box.configure(state="disabled" if backend.get() == "isaac" else "normal")
    backend.trace_add("write", update_backend)
    update_backend()

    task_rows=json.loads((ROOT/'tasks/catalog40.json').read_text())['tasks']
    task_choice=tk.StringVar(value='自由查看场景')
    task_options=['自由查看场景']+[f"{t['id']} · {t['domain']} · {t['difficulty']} · {t['instruction']}" for t in task_rows]
    tk.Label(content,text='任务初态（任务模式使用双引擎 + G1/Dex3）',bg='#edf1f5',fg='#172b43').pack(anchor='w')
    ttk.Combobox(content,textvariable=task_choice,values=task_options,state='readonly',width=60).pack(fill='x',pady=(4,10))
    def launch(key):
        try:
            task_id=task_choice.get().split(' · ')[0] if task_choice.get()!='自由查看场景' else None
            if task_id:
                row=next(t for t in task_rows if t['id']==task_id)
                if key not in row['scenes']:
                    messagebox.showinfo('场景不对应','请选择该任务对应的场景按钮。',parent=app);return
                backend.set('dual');robot.set(True)
            if wbc.get():backend.set('dual');robot.set(True)
            executable = str(ROOT / '.isaac-venv/bin/python') if backend.get() in ('dual','isaac','native') else VIEWER_PYTHON
            script = {'dual':'dual_engine_view.py','native':'isaac_native_view.py','isaac':'isaac_native_view.py','mujoco':'view_scene.py'}[backend.get()]
            subprocess.Popen([executable, str(ROOT / script), key] + (["--robot"] if robot.get() else []) + (["--task",task_id] if task_id else []) + (['--controller','wbc'] if wbc.get() else []), cwd=ROOT)
        except (ImportError, OSError) as exc:
            messagebox.showerror("无法打开场景", str(exc), parent=app)

    for key, label, detail in SCENES:
        tk.Button(content, text=f"{label}  ·  {detail}", font=button,
                  anchor="w", padx=20, pady=13, bg="#ffffff", fg="#172b43",
                  activebackground="#dce9f5", activeforeground="#102b46",
                  relief="flat", borderwidth=0, highlightthickness=1,
                  highlightbackground="#cad5df", cursor="hand2",
                  command=lambda k=key: launch(k)).pack(fill="x", pady=6)
    tk.Label(content, text="初始暂停；双引擎：MuJoCo 物理 + Isaac 图像；支持 G1/Dex3。", fg="#40546b", bg="#edf1f5").pack(anchor="w", pady=(14, 0))
    app.update_idletasks()
    app.minsize(app.winfo_reqwidth(), app.winfo_reqheight())
    return app


if __name__ == "__main__":
    # Some Conda Tk builds lack Xft and expose only blurry X11 bitmap fonts.
    # Use system Tk for the selector while retaining the simulation interpreter.
    if sys.platform.startswith("linux") and not os.environ.get("HUMANOIDBENCH_SYSTEM_TK"):
        probe = tk.Tk()
        available = set(font.families(probe))
        probe.destroy()
        system_python = Path("/usr/bin/python3")
        if "Noto Sans CJK SC" not in available and system_python.exists():
            check = subprocess.run([str(system_python), "-c", "import tkinter as t; from tkinter import font; r=t.Tk(); ok='Noto Sans CJK SC' in font.families(r); r.destroy(); raise SystemExit(0 if ok else 1)"], capture_output=True)
            if check.returncode == 0:
                env = dict(os.environ, HUMANOIDBENCH_VIEWER_PYTHON=VIEWER_PYTHON, HUMANOIDBENCH_SYSTEM_TK="1")
                os.execve(str(system_python), [str(system_python), str(Path(__file__).resolve())], env)
    build_app().mainloop()
