"""Physical GPU identities and process-owned reservations on a Linux evaluation host."""
from collections import deque
from contextlib import ExitStack, contextmanager
import csv
import errno
from pathlib import Path
import re
import socket
import subprocess
import time


LOCK_PREFIX = "guobench-scene-gpu."


def inventory():
    query = "--query-gpu=index,uuid,pci.bus_id,name,utilization.gpu,memory.used,memory.total"
    raw = subprocess.check_output(["nvidia-smi", query, "--format=csv,noheader,nounits"],
                                  text=True, timeout=6)
    def metric(text, scale=1):
        try:
            return float(text) / scale
        except ValueError:
            return None
    cards = []
    for row in csv.reader(raw.splitlines(), skipinitialspace=True):
        idx, uuid, bus, name, util, used, total = (s.strip() for s in row)
        cards.append(dict(index=int(idx), uuid=uuid, bus=bus.lower(), name=name,
                          gpu=metric(util), memory=metric(used, 1024), capacity=metric(total, 1024)))
    for ordinal, card in enumerate(sorted(cards, key=lambda c: c["bus"])):
        card["cuda_ordinal"] = ordinal   # renderer uses CUDA_DEVICE_ORDER=PCI_BUS_ID
    return sorted(cards, key=lambda c: c["index"])


def selected_cards(cards, indices=None, mask=None):
    available = cards
    if mask is not None:
        # Numeric CUDA filters follow CUDA's PCI ordering; command-line IDs refer to nvidia-smi.
        by_cuda = {str(c["cuda_ordinal"]): c for c in cards}
        available = []
        for token in (s.strip() for s in mask.split(",")):
            if token in ("", "-1"):
                break
            card = by_cuda.get(token)
            if card is None:
                matches = [c for c in cards if token.startswith("GPU-") and c["uuid"].startswith(token)]
                if len(matches) != 1:
                    raise ValueError(f"Cannot resolve CUDA_VISIBLE_DEVICES entry {token!r}")
                card = matches[0]
            if card not in available:
                available.append(card)
    if indices is None:
        indices = [c["index"] for c in available]
    by_id = {c["index"]: c for c in available}
    if not indices or len(indices) != len(set(indices)) or any(i not in by_id for i in indices):
        raise ValueError(f"Select distinct available physical GPU IDs from {sorted(by_id)}; got {indices}")
    return [by_id[i] for i in indices]


def kit_gpu_table(path):
    """Read physical UUID prefixes and the active graphics adapter from Isaac Kit's device table."""
    card = None
    rows = {}
    with Path(path).open(encoding="utf-8",errors="replace") as log:
        for line in log:
            if not line.startswith("|"): continue
            fields = [part.strip() for part in line.strip().strip("|").split("|")]
            if len(fields) != 7: continue
            if fields[0].isdigit():
                card = int(fields[0]),fields[2].lower().startswith("yes")
            elif card is not None and re.fullmatch(r"[a-fA-F0-9]{8,32}\.*",fields[6]):
                index,active = card
                rows[index] = dict(uuid_prefix=fields[6].rstrip(".").lower(),active=active)
                card = None
    return rows


def verify_renderer_card(log, expected):
    active = [v["uuid_prefix"] for v in kit_gpu_table(log).values() if v["active"]]
    uuid = expected["uuid"].removeprefix("GPU-").replace("-","").lower()
    if len(active)!=1 or not uuid.startswith(active[0]):
        raise RuntimeError(f"Isaac active GPU {active} does not match GPU {expected['index']} / {expected['uuid']}: {log}")


class DeviceInUse(RuntimeError):
    pass


@contextmanager
def reserve_devices(cards):
    # Abstract Unix sockets are host-local and released by the kernel even after SIGKILL.
    with ExitStack() as resources:
        for uuid in sorted({c["uuid"] for c in cards}):
            handle = resources.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
            try:
                handle.bind("\0" + LOCK_PREFIX + uuid)
            except OSError as exc:
                if exc.errno == errno.EADDRINUSE:
                    raise DeviceInUse(uuid) from exc
                raise
        yield


class DeviceMonitor:
    def __init__(self):
        self.history = {}
        self.sampled = -float("inf")
        self.cards = []

    def sample(self):
        now = time.monotonic()
        if now - self.sampled < 3: return self.cards
        self.sampled = now
        try:
            cards = inventory()
        except (ValueError, OSError, subprocess.SubprocessError):
            self.cards = []
            return self.cards
        try:
            names = {line.rsplit(None, 1)[-1] for line in Path("/proc/net/unix").read_text().splitlines()[1:]}
        except OSError:
            names = None
        for c in cards:
            history = self.history.setdefault(c["uuid"], deque())
            if c["gpu"] is not None: history.append((now, c["gpu"]))
            while history and now-history[0][0] > 100: history.popleft()
            c["gpu_avg"] = sum(v for _,v in history)/len(history) if history else None
            c["worker_live"] = None if names is None else "@" + LOCK_PREFIX + c["uuid"] in names
        self.cards = cards
        return cards
