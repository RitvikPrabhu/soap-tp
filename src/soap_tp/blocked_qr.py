"""Full-square FP32 TP QR: replicated bounded panels, compact WY, local BLAS3."""
import ctypes
import hashlib
import os
from pathlib import Path
import torch
import torch.distributed as dist


panel_library = None
panel_identity = None
if os.environ.get('SOAP_BLOCKED_PANEL_LIBRARY'):
    path = Path(os.environ['SOAP_BLOCKED_PANEL_LIBRARY']).resolve(strict=True)
    panel_library = ctypes.CDLL(str(path), mode=ctypes.RTLD_LOCAL)
    panel_library.soap_blocked_panel_qr.argtypes = [ctypes.c_void_p]*2+[ctypes.c_int]*3+[ctypes.c_void_p]
    panel_library.soap_blocked_panel_qr.restype = ctypes.c_int
    panel_library.soap_blocked_panel_qr_calls.argtypes = []
    panel_library.soap_blocked_panel_qr_calls.restype = ctypes.c_ulonglong
    panel_library.soap_blocked_compact_t.argtypes = [ctypes.c_void_p]*3+[ctypes.c_int, ctypes.c_void_p]
    panel_library.soap_blocked_compact_t.restype = ctypes.c_int
    panel_library.soap_blocked_compact_t_calls.argtypes = []
    panel_library.soap_blocked_compact_t_calls.restype = ctypes.c_ulonglong
    panel_identity = dict(backend='scaled_fp32_explicit_hip', path=str(path),
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest())


@torch.no_grad()
def factor_panel(panel):
    if panel.dtype != torch.float32:
        raise ValueError('Panel QR requires FP32')
    if panel.device.type == 'cpu':
        return torch.geqrf(panel.contiguous())  # Explicit CPU development path only.
    if panel_library is None:
        raise RuntimeError('SOAP_BLOCKED_PANEL_LIBRARY is required for GPU blocked QR')
    m, width = panel.shape
    packed = torch.empty((width, m), device=panel.device, dtype=panel.dtype).T
    packed.copy_(panel)
    if packed.stride() != (1, m):
        raise RuntimeError('Panel QR requires owned column-major storage')
    tau = panel.new_empty(width)
    status = panel_library.soap_blocked_panel_qr(packed.data_ptr(), tau.data_ptr(),
             m, width, m, torch.cuda.current_stream(panel.device).cuda_stream)
    if status:
        raise RuntimeError(('Blocked FP32 panel launch failed', status))
    return packed, tau


@torch.no_grad()
def householder(a, q, n, rows, cols, block=32):
    if a.dtype != torch.float32 or q.dtype != torch.float32:
        raise ValueError('Blocked TP QR requires FP32')
    if n < 2 or block < 1 or a.shape != q.shape:
        raise ValueError('Invalid blocked TP QR dimensions')
    row_tp, col_tp = len(cols) == n, len(rows) == n
    if row_tp == col_tp:
        raise ValueError('Blocked QR requires native ROW or COL TP shards')
    if a.is_cuda and panel_library is None:
        raise RuntimeError('Explicit GPU panel library missing before QR')
    panel_calls = panel_library.soap_blocked_panel_qr_calls() if a.is_cuda else 0
    t_calls = panel_library.soap_blocked_compact_t_calls() if a.is_cuda else 0
    rr = torch.tensor(rows, device=a.device, dtype=torch.long)
    cc = torch.tensor(cols, device=a.device, dtype=torch.long)
    q.copy_((rr[:, None] == cc[None, :]).to(a.dtype))
    # Even small cases never replicate a full n-by-n input or basis.
    block = min(block, max(1, n//2))
    rlo, rhi = (rows[0], rows[-1]+1) if rows else (0, 0)
    clo, chi = (cols[0], cols[-1]+1) if cols else (0, 0)
    stats = dict(backend='blocked_tp', active_suffix=True, panels=0, all_reduce_calls=0,
                 collective_tensor_bytes=0, gemm_calls=0, block=block,
                 panel_backend=panel_identity if a.is_cuda else dict(backend='cpu_torch_geqrf_development'))
    def reduce(value):
        dist.all_reduce(value)
        stats['all_reduce_calls'] += 1
        stats['collective_tensor_bytes'] += value.numel()*value.element_size()
    for start in range(0, n, block):
        stop = min(n, start+block)
        width = stop-start
        local_active = min(max(start-rlo, 0), len(rows))
        panel_lo, panel_hi = max(clo, start), min(chi, stop)
        panel = a.new_zeros((n-start, width))
        if row_tp:
            panel[max(rlo-start, 0):max(rhi-start, 0)] = a[local_active:, start:stop]
        elif panel_lo < panel_hi:
            panel[:, panel_lo-start:panel_hi-start] = a[start:, panel_lo-clo:panel_hi-clo]
        reduce(panel)
        # Every rank factors the identical bounded panel; no scalar MPI/RCCL loop.
        packed, tau = factor_panel(panel)
        v = torch.tril(packed, diagonal=-1)
        diagonal = torch.arange(width, device=a.device)
        v[diagonal, diagonal] = 1
        # H0 ... Hb-1 = I - V T V.T, including tau=0 identity reflectors.
        inner = v.T @ v
        stats['gemm_calls'] += 1
        if a.is_cuda:
            if (width > 64 or inner.shape != (width, width) or tau.shape != (width,) or
                    inner.stride() != (width, 1) or tau.stride() != (1,) or tau.dtype != torch.float32):
                raise ValueError('Native compact T requires contiguous FP32 factors and width <= 64')
            t = a.new_empty((width, width))
            status = panel_library.soap_blocked_compact_t(inner.data_ptr(), tau.data_ptr(), t.data_ptr(),
                     width, torch.cuda.current_stream(a.device).cuda_stream)
            if status:
                raise RuntimeError(('Blocked FP32 compact T launch failed', status))
        else:
            t = a.new_zeros((width, width))
            for j in range(width):
                t[j, j] = tau[j]
                if j:
                    t[:j, j] = -tau[j]*(t[:j, :j] @ inner[:j, j])
        first = min(max(stop-clo, 0), len(cols))
        vr = v[max(rlo-start, 0):max(rhi-start, 0)] if row_tp else v
        if (row_tp and stop < n) or (col_tp and first < len(cols)):
            trailing = a[local_active:, stop:] if row_tp else a[start:, first:]
            dots = vr.T @ trailing
            if row_tp:
                reduce(dots)
            trailing.addmm_(vr, t.T @ dots, beta=1, alpha=-1)
            stats['gemm_calls'] += 3
        # Store R in the original native panel; finished rows stay unchanged.
        rpanel = torch.triu(packed)
        if row_tp:
            a[local_active:, start:stop] = rpanel[max(rlo-start, 0):max(rhi-start, 0)]
        elif panel_lo < panel_hi:
            a[start:, panel_lo-clo:panel_hi-clo] = rpanel[:, panel_lo-start:panel_hi-start]
        # Q <- Q H, never a COL-to-ROW conversion or a thin-Q replacement.
        local_col = min(max(start-clo, 0), len(cols))
        vc = v if row_tp else v[max(clo-start, 0):max(chi-start, 0)]
        q_active = q[:, start:] if row_tp else q[:, local_col:]
        dots = q_active @ vc
        if col_tp:
            reduce(dots)
        q_active.addmm_(dots @ t, vc.T, beta=1, alpha=-1)
        stats['gemm_calls'] += 3
        stats['panels'] += 1
    if a.is_cuda:
        stats['panel_calls'] = panel_library.soap_blocked_panel_qr_calls()-panel_calls
        stats['compact_t_calls'] = panel_library.soap_blocked_compact_t_calls()-t_calls
        if stats['panel_calls'] != stats['panels'] or stats['compact_t_calls'] != stats['panels']:
            raise RuntimeError('Blocked panel/T dispatch count mismatch')
    stats['panel_kernel_launches_source'] = 2*n-stats['panels']
    return stats
