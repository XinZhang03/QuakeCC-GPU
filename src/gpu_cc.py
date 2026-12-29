"""GPU normalized cross-correlation and the dt.cc GPU worker.

Design notes
------------
* Two interchangeable correlation back-ends (``cfg.gpu_cc_method``):
    - ``conv1d``: grouped direct convolution (cuDNN), fastest for short windows;
    - ``fft``   : real FFT correlation; with ``cfg.gpu_fft_cache`` the spectra and sliding
                  statistics of every event window of a station are computed once and reused
                  by all pairs, so each pair costs one complex multiply + one inverse FFT;
    - ``auto``  : each GPU worker benchmarks both on the configured window shapes at start-up
                  and picks the faster one per phase.
* The batch loop issues no host<->device synchronisation: valid-pair selection is done on the
  CPU before upload, results are copied back asynchronously into pinned memory, and a writer
  thread waits on CUDA events, compacts and writes the native records.  A loader thread
  prefetches the next station from Zarr while the current one is on the GPU.
* SCC background median/MAD use exact lower-median computation via ``sort`` for long lag
  axes (``n_lag >= 512``) and ``torch.nanmedian`` for short lag axes, without host syncs.
"""

import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import zarr
from tqdm import tqdm

from gpu_utils import (
    _NATIVE_EVENT_BITS,
    _NATIVE_RECORD_DTYPE,
    _NATIVE_STATION_PHASE_BITS,
    get_phase_specs,
    load_gpu_input_manifest,
    load_station_pair_task,
)
from reader import read_fsta

CC_METHODS = ("conv1d", "fft", "auto")
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WARNED_NO_SHIFT = False


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def resolve_project_path(path):
    """Resolve a relative path against the CWD first, then the project root."""
    if not path or os.path.isabs(path):
        return path
    if os.path.exists(path):
        return os.path.abspath(path)
    return os.path.join(PROJECT_DIR, path)


def device_dtype(dtype_name):
    dtype_name = str(dtype_name).lower()
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "bfloat16":
        return torch.bfloat16
    return torch.float32


def is_cuda_oom(exc):
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return "out of memory" in str(exc).lower()


def _to_device(array, device, dtype):
    tensor = torch.from_numpy(np.ascontiguousarray(array))
    if device.type == "cuda":
        tensor = tensor.pin_memory()
    return tensor.to(device=device, dtype=dtype, non_blocking=(device.type == "cuda"))


def fft_size(n, mode="fast"):
    """Smallest FFT length >= n (2,3,5,7-smooth for 'fast', power of two for 'pow2')."""
    if str(mode).lower() == "pow2":
        return 1 << int(np.ceil(np.log2(max(1, n))))
    best = 1 << int(np.ceil(np.log2(max(1, n))))
    p7 = 1
    while p7 < best:
        p5 = p7
        while p5 < best:
            p3 = p5
            while p3 < best:
                p2 = p3
                while p2 < n:
                    p2 *= 2
                best = min(best, p2)
                p3 *= 3
            p5 *= 5
        p7 *= 7
    return best


def separation_samples(cfg):
    return max(1, int(round(float(cfg.secondary_peak_separation) * float(cfg.samp_rate))))


# ---------------------------------------------------------------------------
# Normalized cross-correlation
# ---------------------------------------------------------------------------

def _sliding_stats(data32, temp_len):
    """Sliding mean/std over windows of ``temp_len`` -> (B, C, N - L + 1) float32."""
    pad = data32.new_zeros(data32.shape[:-1] + (1,))
    cum = torch.cat((pad, torch.cumsum(data32, dim=-1)), dim=-1)
    cum_sq = torch.cat((pad, torch.cumsum(data32 * data32, dim=-1)), dim=-1)
    mean = (cum[..., temp_len:] - cum[..., :-temp_len]) / temp_len
    var = (cum_sq[..., temp_len:] - cum_sq[..., :-temp_len]) / temp_len - mean * mean
    return mean, torch.sqrt(torch.clamp(var, min=0.0))


def _template_parts(temp32):
    temp_len = temp32.shape[-1]
    temp_zero = temp32 - temp32.mean(dim=-1, keepdim=True)
    temp_zero_sum = temp_zero.sum(dim=-1, keepdim=True)
    temp_std = torch.sqrt((temp_zero * temp_zero).sum(dim=-1, keepdim=True) / temp_len)
    return temp_zero, temp_zero_sum, temp_std


def _zncc(raw, data_mean, data_std, temp_zero_sum, temp_std, temp_len):
    numer = raw.float() - data_mean * temp_zero_sum
    cc = numer / (data_std * temp_std * temp_len)
    # Masked assignment (cc[~isfinite] = 0) would force a device sync; nan_to_num does not.
    cc = torch.nan_to_num(cc, nan=0.0, posinf=0.0, neginf=0.0)
    return cc.mean(dim=1)


def _raw_xcorr_conv1d(data, temp_zero):
    batch, channels, n_data = data.shape
    temp_len = temp_zero.shape[-1]
    return torch.nn.functional.conv1d(
        data.reshape(1, batch * channels, n_data),
        temp_zero.reshape(batch * channels, 1, temp_len),
        groups=batch * channels,
    ).reshape(batch, channels, n_data - temp_len + 1)


def _raw_xcorr_fft(data32, temp_zero32, nfft):
    n_lag = data32.shape[-1] - temp_zero32.shape[-1] + 1
    spec = torch.fft.rfft(data32, n=nfft) * torch.fft.rfft(temp_zero32, n=nfft).conj()
    # nfft >= N guarantees no circular wrap-around for the valid lags 0..N-L.
    return torch.fft.irfft(spec, n=nfft)[..., :n_lag]


def normalized_xcorr(data_windows, temp_windows, method="conv1d", nfft=None):
    """Zero-normalized cross-correlation averaged over channels.

    data_windows: (B, C, N), temp_windows: (B, C, L).  Returns float32 (B, N - L + 1); index k
    means the template aligns with ``data[k:k+L]``.
    """
    temp_len = temp_windows.shape[-1]
    compute_dtype = data_windows.dtype
    data32 = data_windows.float()
    # ZNCC is shift invariant; centring first keeps the cumulative sums well conditioned.
    data32 = data32 - data32.mean(dim=-1, keepdim=True)
    temp32 = temp_windows.float()
    use_half = method == "conv1d" and compute_dtype in (torch.float16, torch.bfloat16)
    if use_half:
        # ZNCC is also scale invariant; unit peak amplitude keeps fp16 in range.
        data32 = data32 / data32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30)
        temp32 = temp32 / temp32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30)
    temp_zero, temp_zero_sum, temp_std = _template_parts(temp32)
    data_mean, data_std = _sliding_stats(data32, temp_len)
    if method == "fft":
        raw = _raw_xcorr_fft(data32, temp_zero, nfft or fft_size(data32.shape[-1]))
    else:
        conv_dtype = compute_dtype if use_half else torch.float32
        raw = _raw_xcorr_conv1d(data32.to(conv_dtype), temp_zero.to(conv_dtype))
    return _zncc(raw, data_mean, data_std, temp_zero_sum, temp_std, temp_len)


class FFTCorrelationCache:
    """Per-station cache of window spectra and sliding statistics for FFT correlation."""

    def __init__(self, store, spec, device, nfft, chunk_rows=1024):
        n_events, channels, n_data = store.shape
        temp_len = int(spec["temp_npts"])
        t0, t1 = int(spec["temp_start"]), int(spec["temp_end"])
        self.nfft = int(nfft)
        self.temp_len = temp_len
        self.n_lag = n_data - temp_len + 1
        n_freq = self.nfft // 2 + 1
        kw = {"device": device}
        self.data_spec = torch.empty((n_events, channels, n_freq), dtype=torch.complex64, **kw)
        self.temp_spec = torch.empty((n_events, channels, n_freq), dtype=torch.complex64, **kw)
        self.data_mean = torch.empty((n_events, channels, self.n_lag), dtype=torch.float32, **kw)
        self.data_std = torch.empty((n_events, channels, self.n_lag), dtype=torch.float32, **kw)
        self.temp_zero_sum = torch.empty((n_events, channels, 1), dtype=torch.float32, **kw)
        self.temp_std = torch.empty((n_events, channels, 1), dtype=torch.float32, **kw)
        for start in range(0, n_events, chunk_rows):
            stop = min(start + chunk_rows, n_events)
            block = store[start:stop]
            if isinstance(block, np.ndarray):
                block = _to_device(block, device, torch.float32)
            x = block.float()
            temp_zero, temp_zero_sum, temp_std = _template_parts(x[..., t0:t1])
            x = x - x.mean(dim=-1, keepdim=True)
            self.data_mean[start:stop], self.data_std[start:stop] = _sliding_stats(x, temp_len)
            self.data_spec[start:stop] = torch.fft.rfft(x, n=self.nfft)
            self.temp_spec[start:stop] = torch.fft.rfft(temp_zero, n=self.nfft).conj()
            self.temp_zero_sum[start:stop] = temp_zero_sum
            self.temp_std[start:stop] = temp_std

    @staticmethod
    def estimate_bytes(n_events, channels, n_data, temp_len, nfft):
        n_lag = n_data - temp_len + 1
        per_event = channels * ((nfft // 2 + 1) * 8 * 2 + n_lag * 4 * 2 + 8)
        return int(n_events * per_event)

    def correlate(self, rows_a, rows_b):
        spec = self.data_spec.index_select(0, rows_a) * self.temp_spec.index_select(0, rows_b)
        raw = torch.fft.irfft(spec, n=self.nfft)[..., : self.n_lag]
        return _zncc(
            raw,
            self.data_mean.index_select(0, rows_a),
            self.data_std.index_select(0, rows_a),
            self.temp_zero_sum.index_select(0, rows_b),
            self.temp_std.index_select(0, rows_b),
            self.temp_len,
        )


def scc_metrics(cc, cc_thres, scc_thres, sep_samples):
    """Absolute CC peak, lag index and the CC/SCC quality mask (no host synchronisation).

    SCC = (peak - median(background)) / MAD(background), where the background excludes lags
    within ``sep_samples`` of the peak.  Medians are the *lower* median, matching
    ``torch.nanmedian`` bit-for-bit.
    """
    abs_cc = cc.abs()
    cc_max, lag_idx = torch.max(abs_cc, dim=-1)
    quality = torch.ones_like(cc_max, dtype=torch.bool)
    if cc_thres is not None:
        quality &= cc_max >= float(cc_thres)
    if scc_thres is not None:
        n_lag = abs_cc.shape[-1]
        lag_axis = torch.arange(n_lag, device=cc.device)[None, :]
        excluded = (lag_axis - lag_idx[:, None]).abs() <= sep_samples
        n_valid = n_lag - excluded.sum(dim=-1)
        if n_lag >= 512:
            # Pushing excluded entries to +inf lets CUB radix-sort put all n_valid entries
            # first, so index (n_valid - 1) // 2 is the exact lower median.
            mid = torch.div(n_valid - 1, 2, rounding_mode="floor").clamp_min(0)
            row = torch.arange(abs_cc.shape[0], device=cc.device)
            median = abs_cc.masked_fill(excluded, float("inf")).sort(dim=-1).values[row, mid]
            deviation = (abs_cc - median[:, None]).abs()
            mad = deviation.masked_fill(excluded, float("inf")).sort(dim=-1).values[row, mid]
        else:
            background = abs_cc.masked_fill(excluded, torch.nan)
            median = torch.nanmedian(background, dim=-1).values
            mad = torch.nanmedian((background - median[:, None]).abs(), dim=-1).values
        mad = torch.clamp(mad, min=torch.finfo(mad.dtype).eps)
        scc = (cc_max - median) / mad
        quality &= (scc >= float(scc_thres)) & (n_valid > 0)
    return cc_max, lag_idx, quality


# ---------------------------------------------------------------------------
# Per-phase GPU state
# ---------------------------------------------------------------------------

class PhaseCorrelator:
    """Holds one station's windows of one phase on the GPU (or CPU fallback)."""

    def __init__(self, store_np, spec, method, cfg, device, compute_dtype=None, allow_cache=True):
        self.spec = spec
        self.method = method
        self.device = device
        self.compute_dtype = compute_dtype or device_dtype(getattr(cfg, "gpu_compute_dtype", "float32"))
        self.t0, self.t1 = int(spec["temp_start"]), int(spec["temp_end"])
        self.cache = None
        self.store = None
        self.on_device = False
        self.nfft = fft_size(spec["data_npts"], getattr(cfg, "gpu_fft_size", "fast")) if method == "fft" else None
        self.mode = "cpu-transfer"

        preload = bool(getattr(cfg, "gpu_preload_station_data", True))
        fallback = bool(getattr(cfg, "gpu_preload_fallback_to_cpu", True))
        if method == "fft" and preload and allow_cache and bool(getattr(cfg, "gpu_fft_cache", True)):
            need = FFTCorrelationCache.estimate_bytes(
                store_np.shape[0], store_np.shape[1], store_np.shape[2], spec["temp_npts"], self.nfft
            )
            budget = float(getattr(cfg, "gpu_fft_cache_max_fraction", 0.5))
            free = torch.cuda.mem_get_info(device)[0] if device.type == "cuda" else float("inf")
            if need <= budget * free:
                try:
                    self.cache = FFTCorrelationCache(store_np, spec, device, self.nfft)
                    self.mode = "fft-cache"
                    return
                except Exception as exc:  # pragma: no cover - depends on GPU memory
                    self.cache = None
                    if not is_cuda_oom(exc):
                        raise
                    torch.cuda.empty_cache()
        if preload:
            try:
                self.store = torch.from_numpy(np.ascontiguousarray(store_np)).to(device, dtype=self.compute_dtype)
                self.on_device = True
                self.mode = "gpu-store"
                return
            except Exception as exc:
                if not (is_cuda_oom(exc) and fallback):
                    raise
                torch.cuda.empty_cache()
        self.store = store_np

    def correlate(self, rows_a_dev, rows_b_dev, rows_a_np=None, rows_b_np=None):
        if self.cache is not None:
            return self.cache.correlate(rows_a_dev, rows_b_dev)
        if self.on_device:
            data = self.store.index_select(0, rows_a_dev)
            temp = self.store[..., self.t0:self.t1].index_select(0, rows_b_dev)
        else:
            data = _to_device(self.store[rows_a_np], self.device, self.compute_dtype)
            temp = _to_device(self.store[rows_b_np, :, self.t0:self.t1], self.device, self.compute_dtype)
        return normalized_xcorr(data, temp, self.method, self.nfft)


def benchmark_cc_methods(spec, cfg, device, batch_size, methods=("conv1d", "fft"),
                         n_events=2048, repeats=5, allow_cache=True, seed=0):
    """Return {method: milliseconds per batch} for correlation + SCC on random windows."""
    rng = np.random.default_rng(seed)
    channels = len(spec["channels"])
    store = rng.standard_normal((n_events, channels, spec["data_npts"]), dtype=np.float32)
    rows_a = torch.as_tensor(rng.integers(0, n_events, batch_size), device=device)
    rows_b = torch.as_tensor(rng.integers(0, n_events, batch_size), device=device)
    sep = separation_samples(cfg)
    timings = {}
    for method in methods:
        corr = PhaseCorrelator(store, spec, method, cfg, device, allow_cache=allow_cache)

        def run():
            cc = corr.correlate(rows_a, rows_b)
            return scc_metrics(cc, cfg.cc_thres, cfg.scc_thres, sep)

        for _ in range(2):
            run()
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        for _ in range(repeats):
            run()
        torch.cuda.synchronize(device)
        timings[method] = (time.perf_counter() - start) * 1000.0 / repeats
        del corr
        torch.cuda.empty_cache()
    return timings


def resolve_cc_methods(cfg, phase_specs, device, batch_size, log_prefix=""):
    method = str(getattr(cfg, "gpu_cc_method", "conv1d")).lower()
    if method not in CC_METHODS:
        raise ValueError(f"gpu_cc_method must be one of {CC_METHODS}, got {method!r}")
    if method != "auto":
        return {name: method for name in phase_specs}
    chosen = {}
    for name, spec in phase_specs.items():
        timings = benchmark_cc_methods(spec, cfg, device, batch_size)
        chosen[name] = min(timings, key=timings.get)
        summary = ", ".join(f"{key}={value:.2f} ms" for key, value in timings.items())
        print(f"{log_prefix}auto CC method for {name}: {chosen[name]} ({summary} per batch)")
    return chosen


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def encode_decimal6(values):
    values = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("Observation values must be finite.")
    magnitude = np.rint(np.abs(values) * 1_000_000.0)
    if np.any(magnitude > np.iinfo(np.int32).max):
        raise ValueError("Observation value exceeds the native record range.")
    encoded = magnitude.astype(np.uint32)
    encoded |= np.signbit(values).astype(np.uint32) << np.uint32(31)
    return encoded


class AsyncRecordWriter:
    """Background writer: waits on CUDA events, compacts kept rows and appends native records."""

    def __init__(self, path, max_pending=32):
        self.path = path
        self.fout = open(path, "wb")
        self.queue = queue.Queue(maxsize=max(1, int(max_pending)))
        self.count = 0
        self.error = None
        self.thread = threading.Thread(target=self._run, name="obs-writer", daemon=True)
        self.thread.start()

    def submit(self, keep, dt, cc, pair_keys, station_id, phase_id):
        if self.error is not None:
            raise RuntimeError(f"Observation writer failed: {self.error!r}") from self.error
        non_blocking = keep.device.type == "cuda"
        if non_blocking:
            keep_h = torch.empty(keep.shape, dtype=keep.dtype, pin_memory=True)
            dt_h = torch.empty(dt.shape, dtype=dt.dtype, pin_memory=True)
            cc_h = torch.empty(cc.shape, dtype=torch.float32, pin_memory=True)
            keep_h.copy_(keep, non_blocking=True)
            dt_h.copy_(dt, non_blocking=True)
            cc_h.copy_(cc.float(), non_blocking=True)
            event = torch.cuda.Event()
            event.record()
        else:
            keep_h = keep.to("cpu")
            dt_h = dt.to("cpu")
            cc_h = cc.float().to("cpu")
            event = None
        self.queue.put((event, keep_h, dt_h, cc_h, pair_keys, int(station_id), int(phase_id)))

    def _run(self):
        while True:
            item = self.queue.get()
            if item is None:
                return
            if self.error is not None:
                continue
            try:
                event, keep_h, dt_h, cc_h, pair_keys, station_id, phase_id = item
                if event is not None:
                    event.synchronize()
                idx = np.flatnonzero(keep_h.numpy())
                if idx.size == 0:
                    continue
                records = np.empty(idx.size, dtype=_NATIVE_RECORD_DTYPE)
                records["key"] = (
                    (pair_keys[idx] << np.uint64(_NATIVE_STATION_PHASE_BITS))
                    | np.uint64(station_id << 1)
                    | np.uint64(phase_id)
                )
                records["dt"] = encode_decimal6(dt_h.numpy()[idx])
                records["cc"] = encode_decimal6(cc_h.numpy()[idx])
                records.tofile(self.fout)
                self.count += int(idx.size)
            except Exception as exc:  # surfaced to the main thread on next submit/close
                self.error = exc

    def close(self):
        self.queue.put(None)
        self.thread.join()
        self.fout.close()
        if self.error is not None:
            raise RuntimeError(f"Observation writer failed: {self.error!r}") from self.error


# ---------------------------------------------------------------------------
# Station loading (runs in a prefetch thread)
# ---------------------------------------------------------------------------

def station_arrays_from_group(station_group):
    global _WARNED_NO_SHIFT
    n_rows = station_group["tp_rel"].shape[0]

    def shift(key):
        if key in station_group:
            return station_group[key][:].astype(np.float32, copy=False)
        return np.zeros(n_rows, dtype=np.float32)

    if "p_shift" not in station_group and not _WARNED_NO_SHIFT:
        _WARNED_NO_SHIFT = True
        print("WARNING: Zarr store has no p_shift/s_shift (sub-sample window-start residuals); "
              "rerun 0_gpu_cut_events.py for sub-sample-accurate dt.")
    return {
        "tp_rel": station_group["tp_rel"][:].astype(np.float32, copy=False),
        "ts_rel": station_group["ts_rel"][:].astype(np.float32, copy=False),
        "has_p": station_group["has_p"][:].astype(bool, copy=False),
        "has_s": station_group["has_s"][:].astype(bool, copy=False),
        "p_shift": shift("p_shift"),
        "s_shift": shift("s_shift"),
        "p_data": station_group["p_data"][:].astype(np.float32, copy=False),
        "s_data": station_group["s_data"][:].astype(np.float32, copy=False),
    }


def _pair_keys(pair_task, event_ids_numeric):
    if "event_idx_a" in pair_task:
        if event_ids_numeric is None:
            raise RuntimeError("Prepared task uses event indices, but manifest is missing numeric event_ids.")
        event_a = event_ids_numeric[pair_task["event_idx_a"]]
        event_b = event_ids_numeric[pair_task["event_idx_b"]]
    else:
        event_a = np.asarray(pair_task["data_evid"], dtype=np.uint64)
        event_b = np.asarray(pair_task["temp_evid"], dtype=np.uint64)
    limit = np.uint64(1 << _NATIVE_EVENT_BITS)
    if np.any(event_a >= limit) or np.any(event_b >= limit):
        raise ValueError(f"Event ids must be non-negative integers below {int(limit)}.")
    return (event_a << np.uint64(_NATIVE_EVENT_BITS)) | event_b


def load_station_job(station, stations_root, station_tasks, manifest, event_ids_numeric, phase_specs):
    arrays = station_arrays_from_group(stations_root[station])
    if manifest is None:
        pair_task = station_tasks[station]
    else:
        pair_task = load_station_pair_task(station_tasks, station, manifest)
    row_a = np.asarray(pair_task["row_a"], dtype=np.int64)
    row_b = np.asarray(pair_task["row_b"], dtype=np.int64)
    keys = _pair_keys(pair_task, event_ids_numeric)
    phases = {}
    for name, prefix, rel_key in (("P", "p", "tp_rel"), ("S", "s", "ts_rel")):
        has = arrays[f"has_{prefix}"]
        sel = np.flatnonzero(has[row_a] & has[row_b])
        a = row_a[sel]
        b = row_b[sel]
        rel = arrays[rel_key].astype(np.float64)
        shift = arrays[f"{prefix}_shift"].astype(np.float64)
        # dt = (tp_a + shift_a) - (tp_b + shift_b) + tt_shift + lag / samp_rate
        base = rel[a] + shift[a] - rel[b] - shift[b] + float(phase_specs[name]["tt_shift"])
        phases[name] = {
            "rows_a": a,
            "rows_b": b,
            "base": base.astype(np.float32),
            "keys": keys[sel],
            "store": arrays[f"{prefix}_data"],
        }
    return {"station": station, "phases": phases, "num_pairs": int(len(row_a))}


def _iter_station_source(source):
    if isinstance(source, (list, tuple)):
        yield from source
        return
    while True:
        station = source.get()
        if station is None:
            return
        yield station


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def run_station_gpu_worker(gpu_id, station_source, station_tasks, zarr_path, output_prefix, cfg,
                           progress=None):
    """Compute dt.cc observations for stations from ``station_source``.

    ``station_source`` is a list (static assignment) or a multiprocessing queue terminated by
    ``None`` (dynamic scheduling).  ``progress`` is an optional shared counter of processed
    station-pairs.
    """
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    torch.backends.cudnn.benchmark = bool(getattr(cfg, "gpu_cudnn_benchmark", False))
    allow_tf32 = bool(getattr(cfg, "gpu_allow_tf32", False))
    torch.backends.cudnn.allow_tf32 = allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32

    batch_size = max(1, int(getattr(cfg, "gpu_station_pair_batch_size", 8192)))
    phase_specs = get_phase_specs(cfg)
    sep = separation_samples(cfg)
    cc_thres = getattr(cfg, "cc_thres", None)
    scc_thres = getattr(cfg, "scc_thres", None)
    samp_rate = float(cfg.samp_rate)

    task_manifest = None
    event_ids = None
    if isinstance(station_tasks, (str, os.PathLike)):
        task_manifest = load_gpu_input_manifest(station_tasks)
        event_ids = task_manifest.get("event_ids")
    event_ids_numeric = None
    if event_ids is not None:
        try:
            event_ids_numeric = np.asarray(event_ids, dtype=np.uint64)
        except (TypeError, ValueError) as exc:
            raise ValueError("Native observation output requires numeric event ids.") from exc

    station_file = resolve_project_path(cfg.fsta)
    station_names = sorted(read_fsta(station_file))
    if len(station_names) > (1 << (_NATIVE_STATION_PHASE_BITS - 1)):
        raise ValueError("Native observation output supports at most 1024 stations.")
    station_to_id = {station: idx for idx, station in enumerate(station_names)}

    methods = resolve_cc_methods(cfg, phase_specs, device, batch_size, log_prefix=f"[GPU {gpu_id}] ")

    stations_root = zarr.open_group(zarr_path, mode="r")["stations"]
    part_path = f"{output_prefix}.gpu{gpu_id}.obsbin"
    writer = AsyncRecordWriter(part_path, getattr(cfg, "gpu_writer_queue", 32))
    loader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="zarr-prefetch")
    stations_iter = _iter_station_source(station_source)
    log_every = max(0, int(getattr(cfg, "gpu_log_every_n_stations", 0)))
    bar = None
    if progress is None:
        total = len(station_source) if isinstance(station_source, (list, tuple)) else None
        bar = tqdm(total=total, position=gpu_id, desc=f"GPU {gpu_id}", leave=False)

    def submit_next():
        station = next(stations_iter, None)
        if station is None:
            return None
        if station not in station_to_id:
            raise KeyError(f"Station {station} is missing from {station_file}.")
        return loader.submit(
            load_station_job, station, stations_root, station_tasks, task_manifest,
            event_ids_numeric, phase_specs,
        )

    n_done = 0
    try:
        pending = submit_next()
        while pending is not None:
            job = pending.result()
            pending = submit_next()  # prefetch the next station while this one runs
            station_id = station_to_id[job["station"]]
            modes = []
            for phase_id, name in enumerate(("P", "S")):
                phase = job["phases"][name]
                n_pairs = len(phase["rows_a"])
                if n_pairs == 0:
                    continue
                spec = phase_specs[name]
                corr = PhaseCorrelator(phase["store"], spec, methods[name], cfg, device)
                modes.append(f"{name}:{methods[name]}/{corr.mode}")
                rows_a_dev = torch.from_numpy(phase["rows_a"]).to(device)
                rows_b_dev = torch.from_numpy(phase["rows_b"]).to(device)
                base_dev = torch.from_numpy(phase["base"]).to(device)
                dt_limit = float(spec["dt_limit"])
                for start in range(0, n_pairs, batch_size):
                    sl = slice(start, min(start + batch_size, n_pairs))
                    cc = corr.correlate(rows_a_dev[sl], rows_b_dev[sl], phase["rows_a"][sl], phase["rows_b"][sl])
                    cc_max, lag_idx, quality = scc_metrics(cc, cc_thres, scc_thres, sep)
                    dt = base_dev[sl] + lag_idx.to(torch.float32) / samp_rate
                    keep = quality & (dt.abs() <= dt_limit)
                    writer.submit(keep, dt, cc_max, phase["keys"][sl], station_id, phase_id)
                del corr, rows_a_dev, rows_b_dev, base_dev
            n_done += 1
            if progress is not None:
                with progress.get_lock():
                    progress.value += job["num_pairs"]
            if bar is not None:
                bar.update(1)
            if log_every and n_done % log_every == 0:
                print(f"[GPU {gpu_id}] station {n_done} {job['station']}: {job['num_pairs']} pairs, {' '.join(modes)}")
            del job
    finally:
        loader.shutdown(wait=True, cancel_futures=True)
        writer.close()
        if bar is not None:
            bar.close()
    print(
        f"[GPU {gpu_id}] {n_done} stations, wrote {writer.count} native observations "
        f"({os.path.getsize(part_path) / 1024**3:.2f} GiB) to {part_path}"
    )
