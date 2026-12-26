#!/usr/bin/env python3
"""Force the NVIDIA driver to consolidate free GPU memory after a process kill.

After a CUDA process is killed (e.g. a Strata slot swap), the driver's memory
pools can be left fragmented even though nvidia-smi reports the memory as free.
The next large allocation (Strata's expert cache + DFlash2 drafter) can then
fail, causing Strata to silently fall back to a tiny-cache, no-drafter mode.

This script allocates as much of the target GPU as it can, then frees it.  The
large allocation forces the driver to defragment and release pool reservations,
so the next process gets a clean, contiguous free block.

Usage:
    python ops/cuda-vram-defrag.py [gpu_index]      # needs a torch-capable
                                                    # interpreter (see
                                                    # ORCHESTRATOR_VRAM_DEFRAG_PYTHON)
"""
import sys
import gc
import torch

GPU = int(sys.argv[1]) if len(sys.argv) > 1 else 1


def free_mib(gpu: int) -> float:
    free, _total = torch.cuda.mem_get_info(gpu)
    return free / (1 << 20)


def main() -> int:
    if not torch.cuda.is_available():
        print("cuda-vram-defrag: CUDA not available", file=sys.stderr)
        return 1
    n = torch.cuda.device_count()
    if GPU >= n:
        print(f"cuda-vram-defrag: GPU {GPU} not found (only {n} devices)", file=sys.stderr)
        return 1

    torch.cuda.set_device(GPU)
    torch.cuda.empty_cache()
    torch.cuda.synchronize(GPU)
    before = free_mib(GPU)
    print(f"cuda-vram-defrag: GPU {GPU} free before defrag: {before:.1f} MiB")

    # Allocate in decreasing chunks until one succeeds, then free it.
    # We do not need to hold all memory; a single near-full allocation is enough
    # to force the driver to consolidate pools.
    target_fractions = [0.92, 0.85, 0.75, 0.60, 0.45]
    freed = 0.0
    for frac in target_fractions:
        torch.cuda.empty_cache()
        torch.cuda.synchronize(GPU)
        free = free_mib(GPU)
        target_mib = free * frac
        if target_mib < 512:
            continue
        n_floats = int(target_mib * (1 << 20) // 4)
        try:
            buf = torch.empty(n_floats, dtype=torch.float32, device=f"cuda:{GPU}")
            alloc_mib = buf.numel() * 4 / (1 << 20)
            del buf
            torch.cuda.empty_cache()
            torch.cuda.synchronize(GPU)
            freed = alloc_mib
            print(f"cuda-vram-defrag: allocated/freed {freed:.1f} MiB on GPU {GPU}")
            break
        except torch.cuda.OutOfMemoryError:
            print(f"cuda-vram-defrag: failed to allocate {target_mib:.1f} MiB, trying smaller", file=sys.stderr)
            continue

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(GPU)
    after = free_mib(GPU)
    print(f"cuda-vram-defrag: GPU {GPU} free after defrag:  {after:.1f} MiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())