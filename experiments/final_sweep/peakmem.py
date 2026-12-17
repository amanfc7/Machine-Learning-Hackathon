"""Run a script with its arguments and report the peak RSS of it and its worker processes."""
import resource
import runpy
import sys

sys.argv = sys.argv[1:]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    kb = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    print(f"PEAK_RSS_GB {kb / 2 ** 20:.2f}", flush=True)
