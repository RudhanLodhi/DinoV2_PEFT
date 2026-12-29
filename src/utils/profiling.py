"""Timing and memory profiling for training and evaluation."""
from contextlib import contextmanager
import importlib.metadata
import platform
import threading
import time

import psutil
import torch


def hardware(device):
    return dict(python=platform.python_version(), platform=platform.platform(),
                packages={k: importlib.metadata.version(k) for k in
                          ("torch", "torchvision", "transformers", "peft", "datasets",
                           "numpy", "scikit-learn", "accelerate", "pillow")},
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                gpu_total_mib=(torch.cuda.get_device_properties(device).total_memory / 2**20
                               if device.type == "cuda" else None))


def clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


@contextmanager
def measure(device):
    """Sample host RSS including loader workers. CUDA peaks are allocator counters."""
    proc = psutil.Process()
    stop = threading.Event()
    stats = dict(peak_host_rss_mib=0, peak_allocated_mib=None, peak_reserved_mib=None)

    def sample():
        while True:
            total = proc.memory_info().rss
            for child in proc.children(recursive=True):
                try:
                    total += child.memory_info().rss
                except psutil.Error:
                    pass
            stats["peak_host_rss_mib"] = max(total / 2**20, stats["peak_host_rss_mib"])
            if stop.wait(0.5):
                break

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = clock(device)
    try:
        yield stats
    finally:
        stats["wall_seconds"] = clock(device) - start
        if device.type == "cuda":
            stats.update(peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                         peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20)
        stop.set()
        thread.join()
