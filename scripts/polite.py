"""Keeps the laptop usable while a long job runs (Windows): a limited set of logical CPUs, low priority,
one thread per process, and a pause whenever the GPU is hot. Child processes inherit the CPU limit and priority."""
import ctypes, os, subprocess, time
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
CPUS = int(os.getenv("POLITE_CPUS", "8"))


def start():
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = ctypes.c_void_p
    h = ctypes.c_void_p(k.GetCurrentProcess())
    n = os.cpu_count(); mask = ((1 << CPUS) - 1) << (n - CPUS)      # the first CPUs stay free for other programs
    a = k.SetProcessAffinityMask(h, ctypes.c_size_t(mask)); p = k.SetPriorityClass(h, 0x4000)   # below normal
    print(f"polite mode: {CPUS} of {n} logical CPUs, below-normal priority, ok={bool(a and p)}", flush=True)


def cool(hot=82, ok=74):
    t = lambda: int(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip() or 0)
    x = t(); s = 0
    if x >= hot:
        while t() > ok and s < 300:
            time.sleep(5); s += 5
    return x, s
