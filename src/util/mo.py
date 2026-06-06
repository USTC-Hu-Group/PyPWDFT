import traceback
import cupy as cp
from src.util.tools import format_bytes

def format_bytes_string(size):
    """
    Return a formatted memory string, for example: '12.34 GB'.
    """

    value, unit_name = format_bytes(size)
    return f"{value:8.2f} {unit_name}"

def get_cuda_driver_memory_usage(tag=None):
    """
    Query device-level memory usage visible to the CUDA runtime.

    This function is auxiliary to CuPy memory-pool statistics. It reports
    the free and total memory on the current CUDA device and can be used
    to estimate the overall device-level memory pressure.

    """

    from settings import kss

    if kss.ISCUPY:
        free_bytes, total_bytes = cp.cuda.runtime.memGetInfo()
        used_bytes = total_bytes - free_bytes

        info = {
            "tag": tag,
            "driver_used_bytes": used_bytes,
            "driver_free_bytes": free_bytes,
            "driver_total_bytes": total_bytes,
        }

        prefix = f"[{tag}] " if tag is not None else ""
        print(f"{prefix}CUDA driver used  : {format_bytes_string(used_bytes)}")
        print(f"{prefix}CUDA driver free  : {format_bytes_string(free_bytes)}")
        print(f"{prefix}CUDA driver total : {format_bytes_string(total_bytes)}")

        return info


class LargeAllocationHook(cp.cuda.MemoryHook):
    """
    Record large CuPy memory allocation events.

    This hook is intended as an optional debugging tool. It records two
    levels of allocation-related events when the allocated size is larger
    than a user-defined threshold.

    device_alloc:
        A new memory block is allocated from the GPU device because the
        CuPy memory pool does not have a suitable free block.

    pool_malloc:
        A memory block is retrieved from the CuPy memory pool and assigned
        to a CuPy array.

    For a new large CuPy array allocation, both events may appear. This is
    expected because the memory pool first obtains memory from the GPU
    device and then returns a block from the pool to the array.

    The corresponding Python call stack is stored to help locate the source
    of large temporary allocations.
    """
    name = "LargeAllocationHook"

    def __init__(self, threshold_bytes=256 * 1024**2):
        self.threshold_bytes = threshold_bytes
        self.events = []

    def alloc_postprocess(self, **kwargs):
        """
        Called after CuPy allocates new memory from the GPU device.
        """

        self._record(
            event_name="device_alloc",
            hook_callback="alloc_postprocess",
            **kwargs,
        )

    def malloc_postprocess(self, **kwargs):
        """
        Called after CuPy retrieves memory from the memory pool.
        """

        self._record(
            event_name="pool_malloc",
            hook_callback="malloc_postprocess",
            **kwargs,
        )

    def _record(self, event_name, hook_callback, **kwargs):
        requested_bytes = kwargs.get("size", kwargs.get("mem_size", 0))
        allocated_bytes = kwargs.get("mem_size", requested_bytes)

        if allocated_bytes < self.threshold_bytes:
            return

        event = {
            "event": event_name,
            "hook_callback": hook_callback,
            "device_id": kwargs.get("device_id", None),
            "requested_bytes": requested_bytes,
            "allocated_bytes": allocated_bytes,
            "stack": traceback.format_stack(limit=8),
        }

        self.events.append(event)

    def print_report(self):
        """
        Print all recorded large allocation events.
        """

        for i, event in enumerate(self.events):
            print("=" * 80)
            print(
                f"[{i}] {event['event']} "
                f"callback={event['hook_callback']} "
                f"device={event['device_id']} "
                f"requested={format_bytes_string(event['requested_bytes'])}, "
                f"allocated={format_bytes_string(event['allocated_bytes'])}"
            )
            print("".join(event["stack"]))


def run_with_large_allocation_hook(function, *args, threshold_MB=256, **kwargs):
    """
    Run a selected code region with LargeAllocationHook enabled.
    """

    hook = LargeAllocationHook(threshold_bytes=threshold_MB * 1024**2)

    with hook:
        result = function(*args, **kwargs)

    hook.print_report()

    return result, hook.events