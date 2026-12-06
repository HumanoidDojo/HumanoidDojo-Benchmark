"""Read-only terminal monitor for scene_queue. All counts come from committed results."""
import colorsys
from collections import Counter
from datetime import datetime, timezone, timedelta
import os
import shutil
import socket
import sys
import time
from unicodedata import combining, east_asian_width

from scene_queue import SCENES, STATES, totals

# Regular-weight foreground colors, sampled to match the dark training terminal.
PALETTE = ((138,170,186),(153,178,153),(183,157,182),(195,166,144),
           (153,178,177),(173,168,196),(195,182,148),(166,176,193),
           (185,161,158),(166,181,151),(151,175,189),(186,166,186))
TEXT = (205,206,202)
DIM = (152,159,163)
SGT = timezone(timedelta(hours=8))


def color_for(index):
    if index < len(PALETTE):
        return PALETTE[index]
    rgb = colorsys.hls_to_rgb((index * .61803398875) % 1, .68 + .034 * ((index % 3)-1), .22)
    return tuple(round(v*255) for v in rgb)


def tint(value, color, enabled):
    if not enabled or not value:
        return value
    r,g,b = color
    return f"\x1b[22;38;2;{r};{g};{b}m{value}\x1b[39m"


def cells(s):
    return sum(0 if combining(c) else 2 if east_asian_width(c) in ("W","F") else 1 for c in s)


def fit(s, width):
    s = str(s)
    if cells(s) <= width:
        return s + " " * (width-cells(s))
    out = ""
    for ch in s:
        if cells(out+ch) > width-1:
            break
        out += ch
    return out + "…" + " " * max(0,width-cells(out)-1)


def table_line(items):
    return "  ".join(fit(value,width) for value,width in items).rstrip()


def state_of(job, now):
    if job["finished"]:
        return "已完成"
    lease = job["lease"]
    if lease and lease["expires"] > now:
        return "运行中"
    if lease or job.get("recent_error"):
        return "待重领"
    return "等待"


def duration(seconds):
    if seconds is None:
        return "—"
    n = max(0, int(seconds))
    return f"{n//3600:02d}:{n//60%60:02d}:{n%60:02d}"


def eta(job, now):
    if job["finished"]:
        return 0
    if state_of(job, now) != "运行中":
        return None
    lease = job["lease"]
    fresh = [r["at"] for r in job["results"].values() if r["at"] >= lease["since"]]
    if not fresh:
        return None
    return (200-len(job["results"])) * (now-lease["since"])/len(fresh)


def frame(data, width, *, enabled, free, now, devices=None, host=None):
    width = max(24, width)
    jobs = list(data["jobs"].values())
    models = data["checkpoints"]
    status = Counter(state_of(j, now) for j in jobs)
    running = [j for j in jobs if state_of(j, now) == "运行中"]
    values = [v["status"] for job in jobs for v in job["results"].values()]
    scores = totals(values)
    lines = []
    def add(s="", color=TEXT):
        lines.append(tint(fit(s,width).rstrip(), color, enabled))
    def model(job):
        info=models[job["checkpoint"]]
        return f"{info['color']+1:02d} {info['label']}"
    def color(job):
        return color_for(models[job["checkpoint"]]["color"])
    def scene(job):
        p=job["scene"]
        return f"{SCENES[p]} {p}01–{p}10"

    waiting = status["等待"] + status["待重领"]
    stamp = datetime.fromtimestamp(now, SGT).strftime("%H:%M:%S SGT")
    add(f"评测队列   运行 {len(running)}   等待 {waiting}   完成 {status['已完成']}    {stamp}", (158,182,184))
    target = len(jobs)*200
    bar = int(20*len(values)/target) if target else 0
    add(f"全部回合   {len(values)}/{target}  [{'#'*bar}{'.'*(20-bar)}]    共享盘可用 {free/2**40:.2f} TiB", (202,187,154))
    rate = "—" if scores["success_rate"] is None else f"{100*scores['success_rate']:.1f}%"
    add(f"最终结果   成功 {scores['SUCCESS']}   失败 {scores['FAILURE']}   待复核 {scores['REVIEW']}   无效 {scores['INVALID']}    已判定成功率 {rate}")
    labels=Counter(m["label"] for m in models.values())
    for ck,m in models.items():
        label=m["label"] if labels[m["label"]]==1 else ck
        add(f"权重 {m['color']+1:02d}    {label}",color_for(m["color"]))
    add()
    wide = width >= 110
    def workerrow(fields):
        widths = (16,8,30,18,9,10,9,9,11) if wide else (10,6,max(9,min(22,width-49)),9,8)
        return table_line(zip(fields,widths))
    add(workerrow(("机器/卡","状态","权重","场景" if wide else "组","回合进度","预计剩余","GPU 即时","100s 均值","显存 GiB")), DIM)
    listed=set()
    def show_worker(name,j,m,status):
        def metric(k, suffix=""):
            return "—" if m.get(k) is None else f"{m[k]:.1f}{suffix}"
        add(workerrow((name,status,model(j) if j else "—",(scene(j) if wide else j["scene"]) if j else "—",
                       f"{len(j['results'])}/200" if j else "—",duration(eta(j,now)) if j else "—",
                       metric("gpu","%"),metric("gpu_avg","%"),metric("memory"))),color(j) if j else DIM)
    for card in devices or ():
        j=next((j for j in running if j["lease"]["host"]==host and
                card["index"] in (j["lease"].get("policy_gpu"),j["lease"].get("render_gpu"))),None)
        if j:listed.add(j["lease"]["worker"])
        state="运行中" if j else "未知" if card.get("worker_live") is None else "待领取" if card["worker_live"] else "未启动"
        show_worker(f"GPU {card['index']}",j,card,state)
    for j in running:
        lease=j["lease"]
        if lease["worker"] not in listed:show_worker(lease["worker"],j,lease["metrics"],"运行中")
    if not running and not devices:
        add("暂无评测机领取场景",DIM)
    add()
    # Each column is independently clipped and tinted; Unicode cells match terminal columns.
    two = width >= 132 and len(jobs)>1
    colw = (width-3)//2 if two else width
    def queue_row(j, i):
        if colw < 48:
            if j is None: return fit("序号  场景/状态/回合  权重",colw)
            return fit(f"{i:>2}  {j['scene']} {state_of(j,now)} {len(j['results'])}/200  {model(j)}",colw)
        show_eta = colw >= 72
        scene_w = 17 if colw>=62 else 6
        model_w = min(52,colw-4-scene_w-7-7-(10 if show_eta else 0)-(10 if show_eta else 8))
        widths = (4,model_w,scene_w,7,7) + ((10,) if show_eta else ())
        if j is None:
            vals=("序号","权重","场景","状态","回合","预计剩余")
        else:
            vals=(str(i),model(j),scene(j) if scene_w>6 else j["scene"],state_of(j,now),
                  f"{len(j['results'])}/200",duration(eta(j,now)))
        return fit(table_line(zip(vals,widths)),colw)
    header=queue_row(None,0)
    add(header + (" │ "+header if two else ""),DIM)
    halfway=(len(jobs)+1)//2 if two else len(jobs)
    for row in range(halfway):
        left=jobs[row]
        s=tint(queue_row(left,row+1),color(left),enabled)
        other=row+halfway
        if two and other<len(jobs):
            right=jobs[other]
            s+=" │ "+tint(queue_row(right,other+1),color(right),enabled)
        lines.append(s.rstrip())
    return "\n".join(lines)


def monitor(queue, args):
    from gpu_slots import DeviceMonitor
    gpu_monitor=DeviceMonitor()
    if args.interval <= 0:
        raise ValueError("Refresh interval must be positive")
    enabled = args.color=="always" or (args.color=="auto" and sys.stdout.isatty() and "NO_COLOR" not in os.environ)
    live = not args.once and sys.stdout.isatty()
    try:
        if live:
            print("\x1b[?1049h\x1b[?25l" + ("\x1b[48;2;13;14;13m" if enabled else ""),end="")
        while True:
            width = args.width or shutil.get_terminal_size((150,40)).columns
            view=frame(queue.snapshot(),width,enabled=enabled,free=shutil.disk_usage(queue.root).free,now=time.time(),
                       devices=gpu_monitor.sample(),host=socket.gethostname())
            print(("\x1b[H" if live else "") + view.replace("\n","\x1b[K\n" if live else "\n") +
                  ("\x1b[K\x1b[J" if live else ""),flush=True)
            if args.once:break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    finally:
        if live:print("\x1b[0m\x1b[?25h\x1b[?1049l",end="",flush=True)
