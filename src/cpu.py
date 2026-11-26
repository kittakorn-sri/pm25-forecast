"""CPU and memory limits of the running container.

Inside a container, os.cpu_count() reports the host's cores (e.g. 48) even when the container is
limited to a few. Libraries that start one thread per host core then oversubscribe the CPU and run
many times slower, so every model in this project uses N_JOBS from this module.
Override with the environment variable PM25_THREADS.
"""
import os


def n_cpus():
    env = os.environ.get("PM25_THREADS")
    if env:
        return max(1, int(env))
    try:                                                     # cgroup v2
        q, p = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if q != "max":
            return max(1, int(int(q) / int(p)))
    except (OSError, ValueError):
        pass
    try:                                                     # cgroup v1
        q = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
        p = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
        if q > 0:
            return max(1, q // p)
    except (OSError, ValueError):
        pass
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return os.cpu_count() or 1


N_JOBS = n_cpus()


def set_env():
    """Limit BLAS/OpenMP threads. Call before importing numpy (command-line scripts)."""
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(k, str(N_JOBS))


def limit_threads():
    """Limit BLAS/OpenMP threads at run time (works after numpy is imported, e.g. in notebooks)."""
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(N_JOBS)
    except ImportError:
        pass


def mem_available():
    """Memory still available to the container in bytes (cgroup v2, else the host)."""
    try:
        lim = open("/sys/fs/cgroup/memory.max").read().strip()
        cur = int(open("/sys/fs/cgroup/memory.current").read())
        if lim != "max":
            return max(0, int(lim) - cur)
    except (OSError, ValueError):
        pass
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 4 * 1024 ** 3
