
import resource
import sys
import statistics


def get_peak_memory_mb():
    """
    Return the process's peak resident memory in MB.

    Linux reports ru_maxrss in KB.
    macOS reports ru_maxrss in bytes.
    """
    usage = resource.getrusage(resource.RUSAGE_SELF)
    peak_memory = usage.ru_maxrss

    if sys.platform == "darwin":
        return peak_memory / (1024 * 1024)

    return peak_memory / 1024


def get_cpu_time_seconds():
    """Return total user and system CPU time."""
    usage = resource.getrusage(resource.RUSAGE_SELF)

    return usage.ru_utime + usage.ru_stime


def summarize_measurements(values):
    """Calculate summary statistics for benchmark measurements."""
    if not values:
        raise ValueError("At least one measurement is required.")

    return {
        "median": statistics.median(values),
        "mean": statistics.mean(values),
        "minimum": min(values),
        "maximum": max(values),
    }
