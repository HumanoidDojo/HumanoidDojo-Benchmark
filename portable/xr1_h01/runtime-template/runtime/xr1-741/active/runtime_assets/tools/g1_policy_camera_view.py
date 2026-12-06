#!/usr/bin/env python3
"""Display the exact RGB camera publisher used by a g1-policy-v1 model.

Read-only subscriber: no robot, model, camera pose or scoring commands.
Can attach/detach during an episode and reconnect across episode resets.
"""
import argparse
import io
import json
from pathlib import Path
import signal
import time
import tkinter as tk

import msgpack
from PIL import Image, ImageTk
import zmq


def decode_packet(raw):
    packet = msgpack.unpackb(raw, raw=False)
    jpeg = packet['images']['ego_view']
    timestamp = float(packet['timestamps']['ego_view'])
    import math
    if not math.isfinite(timestamp) or not isinstance(jpeg, bytes):
        raise ValueError('Invalid ego_view image or timestamp')
    with Image.open(io.BytesIO(jpeg)) as source:
        if source.width > 4096 or source.height > 4096:
            raise ValueError('Oversized camera image')
        rgb = source.convert('RGB')
    return jpeg, rgb, timestamp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy-config', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.policy_config.read_text())
    if config.get('api_version') != 'g1-policy-v1':
        parser.error('Expected g1-policy-v1 configuration')
    port = int(config['runtime']['ports']['camera'])
    if not 1024 <= port <= 65535:
        parser.error('Invalid camera port')
    parameters = config['policy'].get('parameters', {})
    task = ', '.join(config.get('task_prompts', {}))
    step = parameters.get('expected_global_step', 'unknown')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    context = zmq.Context()
    subscriber = context.socket(zmq.SUB)
    subscriber.setsockopt(zmq.LINGER, 0)
    subscriber.setsockopt(zmq.SUBSCRIBE, b'')
    subscriber.setsockopt(zmq.CONFLATE, 1)
    subscriber.connect(f'tcp://127.0.0.1:{port}')
    window = tk.Tk()
    window.title(f'{task} | checkpoint-{step} | LIVE model camera: ego_view')
    window.geometry('960x790+90+80')
    window.configure(bg='#101821')
    header = tk.Label(window, text=f'{task}  /  checkpoint-{step}  /  MODEL INPUT: ego_view',
                      bg='#101821', fg='white', font=('Sans', 16), pady=10)
    header.pack(fill='x')
    canvas = tk.Label(window, bg='#101821')
    canvas.pack(fill='both', expand=True)
    status = tk.Label(window, text='Waiting for the live Isaac camera...', bg='#101821',
                      fg='#ffcc70', font=('Sans', 12), pady=8)
    status.pack(fill='x')
    count = 0
    last_source = None
    last_saved = 0.
    latest = None
    stopped = False
    error = None

    def close(*_):
        nonlocal stopped
        stopped = True
        window.destroy()

    def tick():
        nonlocal count, last_source, last_saved, latest, error
        if stopped:
            return
        try:
            raw = subscriber.recv(zmq.NOBLOCK)
            jpeg, latest, last_source = decode_packet(raw)
            count += 1
            error = None
            if time.monotonic()-last_saved >= 2:
                temporary = args.output_dir/'latest.tmp'
                temporary.write_bytes(jpeg)
                temporary.replace(args.output_dir/'latest.jpg')
                metadata = dict(task_id=task, global_step=step, source='existing policy ego_view publisher',
                    port=port, displayed_frames=count, source_timestamp_unix_s=last_source,
                    observed_age_ms=round((time.time()-last_source)*1000, 1),
                    image_size=list(latest.size), read_only=True)
                temporary = args.output_dir/'status.tmp'
                temporary.write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n')
                temporary.replace(args.output_dir/'status.json')
                last_saved = time.monotonic()
        except zmq.Again:
            pass
        except (ValueError, KeyError, TypeError, OSError) as exc:
            error = str(exc)
        if latest is not None:
            width, height = max(1, canvas.winfo_width()), max(1, canvas.winfo_height())
            image = latest.copy()
            image.thumbnail((width, height), Image.Resampling.BILINEAR)
            canvas.photo = ImageTk.PhotoImage(image)
            canvas.configure(image=canvas.photo)
        age = None if last_source is None else time.time()-last_source
        live = age is not None and 0 <= age < .5 and error is None
        text = (f'LIVE | {latest.width} x {latest.height} | age {age*1000:.0f} ms | frames {count}'
                if live else 'WAITING / STALE: '+(error or 'camera reconnecting between episodes'))
        status.configure(text=text, fg='#87e4a2' if live else '#ffcc70')
        window.after(30, tick)

    window.protocol('WM_DELETE_WINDOW', close)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, close)
    try:
        window.after(0, tick)
        window.mainloop()
    finally:
        subscriber.close()
        context.term()


if __name__ == '__main__':
    main()
