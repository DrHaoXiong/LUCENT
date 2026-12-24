"""Informational resource checks only. Never change the requested backend."""
from importlib.util import find_spec
import os
from pathlib import Path
import platform
import shutil
import tempfile


def _available():
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'):
                return int(line.split()[1])*1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def resources(samples, cfg, out, plan):
    warnings = plan['warnings']
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()
    available = _available()
    linux = platform.system() == 'Linux' and platform.machine() in ('x86_64', 'AMD64')
    avx2 = False
    if linux:
        try:
            avx2 = 'avx2' in Path('/proc/cpuinfo').read_text().split()
        except OSError:
            pass
    compiler = shutil.which('cc')
    cupy = find_spec('cupy') is not None
    scan = cfg['scan']
    track = cfg['tracking']
    nngp = scan['sampler'] == 'nngp64'
    if plan['eligible'] and not (linux and avx2 and compiler):
        warnings.append('Grouped calibration needs Linux x86-64, AVX2 and a C compiler. '
                        'Check GCC and OpenMP on Linux or WSL2.')
    target_cal = len(samples) > 1 and track['mode'] == 'calibrated'
    if not cupy and (scan['sampler'] == 'cuda-cholesky' or
                     (target_cal and track['sampler'] == 'cuda-cholesky')):
        warnings.append('CUDA requested but CuPy was not found.')
    if cpus and scan['workers'] * scan['large_pool_blas_threads'] > cpus:
        warnings.append('Requested worker and BLAS thread product exceeds available logical CPUs.')
    for s in samples:
        warnings.extend(f'{s.section_id}: {msg}' for msg in s.preparation['warnings'])
        if s.missing_labels:
            warnings.append(f'{s.section_id}: missing source labels {s.missing_labels}')
    target_pool = max((max(s.preparation['label_sizes'].values()) for s in samples[1:]), default=0)
    if available:
        groups = min(plan['receiver_groups'], scan['workers'])
        if not nngp and plan['one_dense_matrix_bytes'] * groups > available:
            warnings.append('A dense matrix at the largest active size per concurrent group '
                            'would exceed currently available memory.')
        if target_cal and 8 * target_pool**2 > available:
            warnings.append('One matrix for the largest possible target pool exceeds available memory.')
    if plan['eligible'] and plan['min_deep_p'] >= plan['first_BH_05_cutoff']:
        warnings.append('Deep resolution cannot pass the rank-one BH threshold by itself. '
                        'Higher BH ranks may still pass.')
    cache = os.environ.get('LUCENT_KERNEL_CACHE')
    if not cache:
        cache = str(Path(os.environ.get('XDG_CACHE_HOME') or Path.home()/'.cache')/'lucent-kernels')
    plan['resources'] = dict(platform=platform.system(), architecture=platform.machine(),
                             logical_cpus=cpus, linux_x86_64=linux, avx2_detected=avx2,
                             compiler=compiler, cupy_present=cupy, available_memory_bytes=available,
                             largest_target_pool=target_pool,
                             one_target_dense_matrix_bytes=8 * target_pool**2,
                             output=str(out.resolve()), free_disk_bytes=shutil.disk_usage(out).free,
                             temporary_directory=tempfile.gettempdir(), kernel_cache=cache)
    plan['sections'] = {s.section_id: s.preparation for s in samples}
