"""Precision admission, optional eigenpair checks and QR publication on CPU."""
import math

import pytest
import torch
import torch.distributed as dist
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

from soap_tp import bootstrap


@pytest.mark.parametrize('precision,dtype,entry', [
    ('fp32',torch.float32,'elpa_eigenvectors_float'),
    ('fp64',torch.float64,'elpa_eigenvectors_double')])
def test_normal_elpa_admission_and_explicit_api_precision(monkeypatch, precision, dtype, entry):
    from types import SimpleNamespace

    options,calls = {},[]
    def get_integer(handle,key,value,error):
        bootstrap.C.cast(value,bootstrap.C.POINTER(bootstrap.C.c_int))[0] = options.get(key,0)
    def set_integer(handle,key,value,error):
        options[key] = value
    def eigenvectors(name):
        def call(handle,work,values,q,error):
            calls.append(name)
        return call
    library = SimpleNamespace(
        elpa_init=lambda version: 0,elpa_allocate=lambda error: 1,
        elpa_set_integer=set_integer,elpa_get_integer=get_integer,
        elpa_setup=lambda handle: 0,elpa_setup_gpu=lambda handle: 0,
        elpa_deallocate=lambda *args: None,elpa_uninit=lambda *args: None,
        elpa_print_times=lambda *args: None,
        elpa_eigenvectors_float=eigenvectors('elpa_eigenvectors_float'),
        elpa_eigenvectors_double=eigenvectors('elpa_eigenvectors_double'))
    # Ordinary ELPA has no repository-private marker or successful-call API.
    assert not hasattr(library,'soap_fp32_native_version')
    monkeypatch.setattr(bootstrap.C, 'CDLL', lambda *args, **kwargs: library)
    monkeypatch.setattr(bootstrap.Path,'read_text',lambda *args,**kwargs: '/unused/normal.so')
    solver = bootstrap.ELPA('/unused/normal.so',precision=precision)
    # Exercise the real API dispatch/dtype contract with CPU storage and a fake
    # native API, not a numerical eigensolve or a claim about GPU execution.
    monkeypatch.setattr(torch.Tensor,'is_cuda',property(lambda self: True))
    monkeypatch.setattr(torch.cuda,'current_stream',lambda: SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setattr(torch.cuda,'synchronize',lambda: None)
    work = torch.empty((2,3),dtype=dtype).T.contiguous().T
    q,values,receipt = solver.solve(work,4,1,(1,2),SimpleNamespace(rank=0,py2f=lambda: 0))
    assert calls == [entry]
    assert q.dtype == values.dtype == work.dtype == dtype
    assert receipt['entry_point'] == entry
    assert receipt['precision'] == receipt['output_precision'] == receipt['eigenvalue_precision'] == str(dtype)
    with pytest.raises(ValueError,match='selected precision'):
        solver.solve(work.to(torch.float64 if dtype==torch.float32 else torch.float32),
                     4,1,(1,2),SimpleNamespace(rank=0,py2f=lambda: 0))
    assert calls == [entry]
    solver.close()


def test_native_precision_requires_elpa1_before_loading(monkeypatch):
    loaded = []
    monkeypatch.setattr(bootstrap.C, 'CDLL', lambda *args, **kwargs: loaded.append(args))
    with pytest.raises(ValueError, match='requires ELPA1 GPU'):
        bootstrap.ELPA('/unused/candidate.so', solver=2)
    assert not loaded


class FP32Only(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        for x in tree_flatten((args, kwargs, result))[0]:
            if isinstance(x, torch.Tensor) and x.is_floating_point():
                assert x.dtype == torch.float32, (func, x.dtype)
        return result


@pytest.fixture
def engine(tmp_path, monkeypatch):
    dist.init_process_group('gloo', init_method=f'file://{tmp_path}/gloo', rank=0, world_size=1)
    # Execute the real distributed product and validators on CPU storage;
    # construction/native ELPA/QR remain GPU-only and are qualified separately.
    monkeypatch.setattr(bootstrap, 'allocate', lambda n, block, grid, dtype: torch.empty((n, n), dtype=dtype))
    b = object.__new__(bootstrap.TPBootstrap)
    b.dtype, b.grid, b.rank, b.block = torch.float32, (1, 1), 0, 2
    yield b
    dist.destroy_process_group()


def test_normalization_extremes_and_boundary(engine):
    smallest = torch.nextafter(torch.tensor(0.), torch.tensor(1.)).item()
    cases = [torch.zeros(4, 4), torch.diag(torch.tensor([smallest, 0., 0., 0.])),
             torch.diag(torch.tensor([torch.finfo(torch.float32).max, 1., -3., 0.])),
             torch.tensor([[.25, -.5], [1.25, .125]])]
    for s in cases:
        original = s.clone()
        with FP32Only():
            work, exponent = engine.normalized_input(s)
        assert torch.equal(s, original) and torch.isfinite(work).all()
        expected = torch.tensor([[-math.ldexp(v, exponent) for v in row] for row in s.tolist()])
        torch.testing.assert_close(work, expected, rtol=0, atol=0)
        norm = torch.linalg.vector_norm(work.double()).item()
        assert norm == 0 or .5-1e-7 <= norm <= 1+1e-7

    # 64 equal subnormals have norm 8 * 2**-149 = 2**-146.
    with FP32Only():
        work, exponent = engine.normalized_input(torch.eye(64)*smallest)
    assert exponent == 145
    torch.testing.assert_close(work, -torch.eye(64)/16, rtol=0, atol=0)

    # FP32 norm rounds up to the power-of-two boundary; FP64 stays below it.
    s = torch.diag(torch.tensor([torch.nextafter(torch.tensor(1.), torch.tensor(0.)).item(), 2**-12]))
    with FP32Only():
        work, exponent = engine.normalized_input(s)
    reference_exponent = -math.frexp(torch.linalg.vector_norm(s.double()).item())[1]
    assert exponent == -1 and reference_exponent == 0
    assert torch.equal(work, -s/2)


@pytest.mark.parametrize('scale', [2.**-120, 1., 2.**120])
def test_residual_and_orthogonality_gates(engine, scale):
    values = torch.tensor([1., 2., 3., 4.])*scale
    s, q = torch.diag(values), torch.eye(4)
    with FP32Only():
        exact = engine.validate(s, q, values, 4, 'exact')
    assert exact['residual'] == exact['orthogonality'] == 0
    assert exact['residual_limit'] == 2e-4
    assert exact['orthogonality_limit'] == 2e-6+2e-4*2
    assert exact['column_norm_min'] == exact['column_norm_max'] == 1
    for factor in (.9, 1.1):
        wrong = values.clone()
        wrong[0] += factor*2e-4*math.sqrt(30)*2*scale
        with FP32Only():
            if factor < 1:
                quality = engine.validate(s, q, wrong, 4, 'below residual limit')
                assert .89*2e-4 < quality['residual'] < .91*2e-4
            else:
                with pytest.raises(bootstrap.InvalidEigenpairs):
                    engine.validate(s, q, wrong, 4, 'above residual limit')
    for perturbation in (1e-4, 1e-3):
        wrong = q.clone()
        wrong[0, 0] += perturbation
        with FP32Only():
            if perturbation == 1e-4:
                engine.validate(s, wrong, values, 4, 'below orthogonality limit')
            else:
                with pytest.raises(bootstrap.InvalidEigenpairs):
                    engine.validate(s, wrong, values, 4, 'above orthogonality limit')


def test_zero_and_nonfinite_admission(engine):
    with FP32Only():
        quality = engine.validate(torch.zeros(4, 4), torch.eye(4), torch.zeros(4), 4, 'zero Gram')
        assert quality['residual'] == 0
        for value in (float('inf'), float('nan')):
            with pytest.raises(ValueError, match='Nonfinite'):
                engine.normalized_input(torch.full((4, 4), value))
    with pytest.raises(ValueError, match='selected precision'):
        engine.normalized_input(torch.eye(4, dtype=torch.float64))
    with pytest.raises(ValueError, match='dtype must match'):
        bootstrap.TPBootstrap((4, 4), 0, None, None, dtype=torch.float64)
    with pytest.raises(ValueError, match='precision must be'):
        bootstrap.TPBootstrap((4, 4), 0, None, None, precision='mixed')
    from soap_tp import DistributedSOAP, soap_step
    with pytest.raises(ValueError, match='bootstrap-only'):
        DistributedSOAP([], layouts={}, precision='fp64')
    for dtype in (torch.float16, torch.bfloat16, torch.float64):
        with pytest.raises(ValueError, match='FP32 gradients'):
            soap_step(torch.ones(4, 4), torch.ones(4, 4, dtype=dtype), {}, bootstrap=engine)


def test_fp32_canonicalization_keeps_start_anchored_groups(engine):
    # All adjacent gaps are below the radius, but the last value is outside
    # the FIRST value's radius. A transitive grouping would replace Q by I.
    q = torch.tensor([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]])/2
    before = q.clone()
    values = 1-torch.arange(4,dtype=torch.float32)*2**-21
    with FP32Only():
        bootstrap.canonicalize(q,values,4,4,(1,1))
    torch.testing.assert_close(q[:,:3]@q[:,:3].T,before[:,:3]@before[:,:3].T,
                               atol=2e-7,rtol=0)
    assert torch.equal(q[:,3],before[:,3])
    assert not torch.equal(q,torch.eye(4))


def test_bootstrap_skips_validation_but_keeps_rayleigh_order_and_grouping(engine, monkeypatch):
    zeros = torch.zeros
    def cpu_zeros(*args, **kwargs):
        if kwargs.get('device') == 'cuda':
            kwargs['device'] = 'cpu'
        return zeros(*args, **kwargs)
    monkeypatch.setattr(torch, 'zeros', cpu_zeros)
    def forbidden_validation(*args, **kwargs):
        pytest.fail('Default bootstrap must not validate eigenpairs')
    monkeypatch.setattr(engine, 'validate', forbidden_validation)
    product, products = engine.product, []
    def counted_product(*args, **kwargs):
        products.append(1)
        return product(*args, **kwargs)
    monkeypatch.setattr(engine, 'product', counted_product)
    s = torch.diag(torch.tensor([2., 1., 2., 1.]))
    q = -torch.eye(4)[:, [3, 2, 1, 0]]
    with FP32Only():
        q, values, report = engine.finish_basis(s, q, torch.tensor([-1., -2., -1., -2.]), 4, 0)
    assert torch.equal(values, torch.tensor([2., 2., 1., 1.]))
    assert torch.equal(q, torch.eye(4)[:, [0, 2, 1, 3]])
    assert report == dict(raw=None, final=None, validation='disabled', exponent=0)
    # Only AQ for Rayleigh estimates remains, not validation-only AQ/Q.T Q.
    assert len(products) == 1


@pytest.mark.parametrize('axis', [0, 1])
def test_refresh_skips_validation_but_keeps_qr_order_and_variance(engine, monkeypatch, axis):
    from soap_tp import soap

    engine.axis, engine.world, engine.shape = axis, 1, (4, 6)
    engine.grams = [torch.diag(torch.arange(1, n+1, dtype=torch.float32))+1/16 for n in engine.shape]
    engine.state = {'Q': [torch.eye(n) for n in engine.shape]}
    variance = torch.arange(24, dtype=torch.float32).reshape(engine.shape)
    orders = [torch.arange(n-1, -1, -1) for n in engine.shape]
    expected = [torch.linalg.qr(g[:, order])[0] for g, order in zip(engine.grams, orders)]
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    def qr(work, new, n, rows, cols, block):
        q, r = torch.linalg.qr(work)
        new.copy_(q)
        work.copy_(r)
        return dict(backend='blocked_tp')
    monkeypatch.setattr(soap.blocked_qr, 'householder', qr)
    product, products = soap.owner_product, []
    def power_only(b, a, q, n, **kwargs):
        assert kwargs == dict(bc_left=True)
        products.append(n)
        return product(b, a, q, n, **kwargs)
    monkeypatch.setattr(soap, 'owner_product', power_only)
    with FP32Only():
        result = soap.refresh_qr(engine, variance)
    assert torch.equal(result, variance[orders[0]][:, orders[1]])
    assert all(torch.equal(q, target) for q, target in zip(engine.state['Q'], expected))
    assert products == list(engine.shape)
    for report in engine.last_refresh:
        assert report['order'] is report['estimate'] is None
        assert report['diagnostic_capture'] == 'disabled'
        assert report['validation'] == 'disabled'
        assert report['residual'] is report['orthogonality'] is None


def test_refresh_preserves_admission_and_atomic_native_failure(engine, monkeypatch):
    from soap_tp import soap

    engine.axis, engine.world, engine.shape = 0, 1, (4, 6)
    engine.grams = [torch.eye(n) for n in engine.shape]
    original = [torch.eye(n) for n in engine.shape]
    engine.state = {'Q': original}
    variance = torch.arange(24, dtype=torch.float32).reshape(engine.shape)
    before = variance.clone()
    with pytest.raises(ValueError, match='requires FP32'):
        soap.refresh_qr(engine, variance.double())
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    def qr(work, new, n, rows, cols, block):
        if n == 6:
            raise RuntimeError('native QR failure')
        new.copy_(-torch.eye(n))
        return dict(backend='blocked_tp')
    monkeypatch.setattr(soap.blocked_qr, 'householder', qr)
    with pytest.raises(RuntimeError, match='native QR failure'):
        soap.refresh_qr(engine, variance)
    assert engine.state['Q'] is original
    assert torch.equal(variance, before)


@pytest.mark.parametrize('input_dtype,result_dtype,output_dtype,wait', [
    (torch.float32, torch.float32, torch.float32, False),
    (torch.float16, torch.float32, torch.float32, True),
    (torch.float32, torch.float64, torch.float32, True),
    (torch.float64, torch.float64, torch.float64, True),
    (torch.float32, torch.float32, torch.float16, True)])
def test_rotation_retains_conversion_and_explicit_fp64_completion(
        monkeypatch, input_dtype, result_dtype, output_dtype, wait):
    from types import SimpleNamespace
    from soap_tp import soap

    waits = []
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda: SimpleNamespace(
        synchronize=lambda: waits.append(True)))
    # The rotation backend already returns completed output. Only the wrapper's
    # same-dtype FP32 wait is redundant; other completion contracts stay intact.
    rotation = SimpleNamespace(rotate=lambda x, direction: x.to(result_dtype))
    value = torch.tensor([.5, -2., 0.], dtype=input_dtype)
    result = soap.rotate(rotation, value, 'forward', output_dtype)
    assert result.dtype == output_dtype
    assert torch.equal(result, value.to(output_dtype))
    assert bool(waits) == wait


def test_typed_coefficients_keep_integer_exponents_and_avoid_float_transport():
    class ScalarAudit(FP32Only):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            if func == torch.ops.aten._local_scalar_dense.default:
                assert not args[0].is_floating_point()
            return super().__torch_dispatch__(func,types,args,kwargs)
    fp32=bootstrap.fp32
    with ScalarAudit():
        c=fp32.coefficients({},torch.zeros(1),.003,(.83,.97),1e-8,.03)
        # 1 - RN32(83/100) = 2852127 / 2**24, not RN32(17/100).
        assert fp32.bits(c['complement1']) == 0x3e2e147c
        power=fp32.integer_power(torch.tensor(.99999994),2**24+1)
        assert fp32.bits(power) == 1052529887
        exact=fp32.coefficients({},torch.zeros(1),.125,(.5,.75),.0625,.5)
        assert torch.equal(fp32.step_size(exact,1,True),torch.tensor(.125))
        moment=torch.tensor([-.375,.25])
        fp32.ema_(moment,torch.tensor([.5,-2.]),exact['beta1'],exact['complement1'])
        assert torch.equal(moment,torch.tensor([.0625,-.875]))
        for bad in (1-2**-30,float('nan'),float('inf'),-.1):
            with pytest.raises(ValueError):
                fp32.scalar(bad,torch.zeros(1),beta=True)
        with pytest.raises(ValueError):
            fp32.scalar(1e-50,torch.zeros(1),positive=True)
    assert not torch.cuda.is_initialized()


def _empty_tp_refresh(rank, rendezvous):
    from datetime import timedelta
    from types import SimpleNamespace
    from unittest.mock import patch
    from soap_tp import soap

    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=8,
                            timeout=timedelta(seconds=60))
    try:
        for axis in (0, 1):
            shape = (4, 17)
            b = SimpleNamespace(dtype=torch.float32, grid=(2, 4), rank=rank,
                                world=8, block=1, axis=axis, shape=shape,
                                grams=[], state={'Q': []})
            expected = []
            for n in shape:
                rows, cols = bootstrap.indices(n, 1, (2, 4), rank)
                gram = torch.diag(torch.arange(n, 0, -1, dtype=torch.float32))
                b.grams.append(gram[list(rows)][:, list(cols)].contiguous())
                lo, hi = bootstrap.interval(n, rank, 8)
                basis = torch.eye(n)[lo:hi] if axis == 0 else torch.eye(n)[:, lo:hi]
                expected.append(basis)
                b.state['Q'].append(basis.clone())
            lo, hi = bootstrap.interval(shape[axis], rank, 8)
            variance = torch.arange(68, dtype=torch.float32).reshape(shape)
            variance = (variance[lo:hi] if axis == 0 else variance[:, lo:hi]).contiguous()
            before = variance.clone()
            # CPU QR exercises the distributed refresh contract, not GPU ELPA.
            with patch('torch.cuda.synchronize'):
                result = soap.refresh_qr(b, variance)
            torch.testing.assert_close(result, before, rtol=0, atol=0)
            for actual, reference in zip(b.state['Q'], expected):
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_refresh_with_empty_tp_ownership(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_empty_tp_refresh, args=(f'file://{tmp_path}/gloo',), nprocs=8, join=True)


def test_block_cyclic_ownership_and_column_major_storage(monkeypatch):
    # Uneven tails, empty owners and both grid orientations, without MPI workers.
    zeros = torch.zeros
    monkeypatch.setattr(torch, 'zeros', lambda shape, **kw: zeros(shape, dtype=kw['dtype']))
    monkeypatch.setattr(dist, 'is_initialized', lambda: True)
    for grid in ((1, 2), (2, 2), (2, 4), (4, 2)):
        world = math.prod(grid)
        monkeypatch.setattr(dist, 'get_world_size', lambda: world)
        for n, block in ((0, 2), (3, 1), (17, 3), (35, 8)):
            for rank in range(world):
                monkeypatch.setattr(dist, 'get_rank', lambda: rank)
                rows, cols = bootstrap.indices(n, block, grid, rank)
                assert rows == tuple(i for i in range(n) if i//block % grid[0] == rank//grid[1])
                assert cols == tuple(i for i in range(n) if i//block % grid[1] == rank % grid[1])
                tile = bootstrap.allocate(n, block, grid, torch.float32)
                assert tile.shape == (max(1, len(rows)), max(1, len(cols)))
                assert tile.stride() == (1, max(1, len(rows)))
                assert torch.count_nonzero(tile) == 0
    with pytest.raises(ValueError, match='grid'):
        bootstrap.allocate(17, 3, (2, 2), torch.float32)
