"""Public optimizer contract on replicated vectors; GPU matrix gates live in research."""
import copy

import pytest
import torch
import torch.distributed as dist

from soap_tp import DistributedSOAP


@pytest.fixture
def world(tmp_path):
    dist.init_process_group('gloo', init_method=f'file://{tmp_path}/gloo', rank=0, world_size=1)
    yield
    dist.destroy_process_group()


def test_groups_closure_and_local_restart(world, tmp_path):
    initial = [torch.tensor([1.,-2.,.5]), torch.tensor([-3.,4.])]
    parameters = [torch.nn.Parameter(x.clone()) for x in initial]
    reference = [torch.nn.Parameter(x.clone()) for x in initial]
    def groups(values):
        return [dict(params=[values[0]], lr=.03, betas=(.8,.93)),
                dict(params=[values[1]], lr=.007, betas=(.6,.85), weight_decay=.02)]
    def optimizer(values):
        return DistributedSOAP(groups(values), layouts={p:(tuple(p.shape),None) for p in values},
                               eps=1e-7, weight_decay=.2)
    candidate = optimizer(parameters)
    moments = [(torch.zeros_like(p),torch.zeros_like(p)) for p in reference]
    uninterrupted = optimizer(reference)
    # Independent explicit FP32 recurrence; the legacy implementation derives
    # complements/bias in Python binary64 and is no longer a bitwise oracle.
    def power(base, exponent):
        factors = [base]
        for bit in range(1, exponent.bit_length()):
            factors.append(factors[-1]*factors[-1])
        out = torch.ones_like(base)
        for bit, factor in enumerate(factors):
            if exponent & (1 << bit):
                out = out*factor
        return out
    assert candidate.step() is None and not candidate.state
    for step in range(8):
        gradients = [torch.tensor([step+.5,-step-1.,.2]), torch.tensor([2.-step,-.3])]
        norm = sum(g.square().sum() for g in gradients).sqrt()
        scale, clip = (128., 1.) if step < 4 else (64., .375)
        coefficient = (clip/(norm+1e-6)).clamp(max=1)
        for p,q,g in zip(parameters,reference,gradients):
            p.grad = g*scale
            q.grad = g*scale
        loss = torch.tensor(2.5, requires_grad=True)
        expected = []
        for q,g,(m,v),group in zip(reference,gradients,moments,uninterrupted.param_groups):
            w = q.detach().clone()
            if step:
                rate,b1,b2,eps,decay = [q.new_tensor(x) for x in
                    (group['lr'],*group['betas'],group['eps'],group['weight_decay'])]
                clipped = g*coefficient
                m.mul_(b1).addcmul_(clipped,1-b1,value=1)
                v.mul_(b2).addcmul_(clipped.square(),1-b2,value=1)
                alpha = rate*((1-power(b2,step)).sqrt()/(1-power(b1,step)))
                w.addcmul_(m/(v.sqrt()+eps),-alpha,value=1)
                w.addcmul_(w,-(rate*decay),value=1)
            expected.append(w)
        assert candidate.step(lambda: loss, grad_scale=scale, clip_norm=clip) is loss
        uninterrupted.step(grad_scale=scale, clip_norm=clip)
        for p,q,w,(m,v) in zip(parameters,reference,expected,moments):
            torch.testing.assert_close(p,q,rtol=0,atol=0)
            torch.testing.assert_close(p,w,rtol=0,atol=0)
            assert candidate.state[p]['step'] == step
            torch.testing.assert_close(candidate.state[p]['M'],m,rtol=0,atol=0)
            torch.testing.assert_close(candidate.state[p]['V'],v,rtol=0,atol=0)
        if step == 3:
            saved = copy.deepcopy(candidate.state_dict())
            path = tmp_path/'optimizer.pt'
            torch.save(saved,path)
            fresh = [torch.nn.Parameter(p.detach().clone()) for p in parameters]
            resumed = optimizer(fresh)
            restored = torch.load(path,weights_only=True)
            assert restored['soap_layout'] == candidate.state_dict()['soap_layout']
            assert isinstance(restored['soap_layout']['layouts'],list)
            assert all(isinstance(layout,tuple) and isinstance(layout[0],tuple)
                       for layout in restored['soap_layout']['layouts'])
            malformed = copy.deepcopy(restored)
            malformed['soap_layout']['layouts'] = [[list(shape),axis] for shape,axis in
                                                  malformed['soap_layout']['layouts']]
            with pytest.raises(ValueError,match='ownership'):
                resumed.load_state_dict(malformed)
            wrong = copy.deepcopy(saved)
            wrong['soap_layout']['rank'] = 1
            with pytest.raises(ValueError,match='ownership'):
                resumed.load_state_dict(wrong)
            resumed.load_state_dict(restored)
            candidate,parameters = resumed,fresh
    before = [p.detach().clone() for p in parameters]
    candidate.zero_grad(set_to_none=True)
    candidate.step()
    assert all(p.grad is None and torch.equal(p,a) for p,a in zip(parameters,before))
    parameters[0].grad = torch.full_like(parameters[0],float('inf'))
    candidate.step()
    assert candidate.last_step['skipped']
    assert all(torch.equal(p,a) for p,a in zip(parameters,before))
    candidate.close()
    uninterrupted.close()


def test_snapshot_independence_and_changed_scalar_admission(world):
    p = torch.nn.Parameter(torch.tensor([.5, -1.]))
    optimizer = DistributedSOAP([p], layouts={p:((2,), None)})
    p.grad = torch.tensor([.125, -.25])
    optimizer.step(grad_scale=2., clip_norm=.5)
    optimizer.step(grad_scale=2., clip_norm=.5)
    saved = optimizer.state_dict()
    moment = optimizer.state[p]['M'].clone()
    saved['state'][0]['M'].zero_()
    assert torch.equal(optimizer.state[p]['M'], moment)
    saved = optimizer.state_dict()
    optimizer.state[p]['M'].zero_()
    assert torch.equal(saved['state'][0]['M'], moment)
    for keyword in ('grad_scale', 'clip_norm'):
        with pytest.raises(ValueError):
            optimizer.step(**{keyword:1e-50})
    scale = torch.tensor(2., dtype=torch.float64)
    optimizer.step(grad_scale=scale)
    scale.fill_(1e-50)
    with pytest.raises(ValueError):
        optimizer.step(grad_scale=scale)
    assert optimizer.last_step['gradient_norm'] is None
    optimizer.close()


def test_precision_and_layout_policy(world):
    for dtype in (torch.float16,torch.bfloat16,torch.float64):
        p = torch.nn.Parameter(torch.ones(3,dtype=dtype))
        with pytest.raises(ValueError,match='FP32 master'):
            DistributedSOAP([p],layouts={p:((3,),None)})
    p = torch.nn.Parameter(torch.ones(2,3))
    with pytest.raises(ValueError,match='replicated vectors'):
        DistributedSOAP([p],layouts={p:((2,3),None)})
