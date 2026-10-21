"""The diagnostic must measure directions correctly and leave training alone."""
import pytest
torch=pytest.importorskip("torch")
from lewam.rich_supervision.gradient_diagnostics import gradient_comparison


def test_gradient_ratios_direction_unused_parameters_and_no_mutation():
    x=torch.nn.Parameter(torch.tensor([1.,2.]))
    unused=torch.nn.Parameter(torch.tensor([3.]))
    x.grad=torch.tensor([7.,8.])
    base=x.square().sum();aux=-2*x.square().sum()
    measured=gradient_comparison(base,aux,[("projector.weight",x),("unused",unused)],.25)
    for group in ("encoder","projector"):
        assert measured[group]["weighted_ratio"]==pytest.approx(.5)
        assert measured[group]["cosine"]==pytest.approx(-1.)
    assert torch.equal(x.grad,torch.tensor([7.,8.])) and unused.grad is None
    (base+.25*aux).backward()
    assert torch.equal(x.grad,torch.tensor([8.,10.]))


def test_zero_auxiliary_gradient_is_not_reported_as_conflict():
    x=torch.nn.Parameter(torch.ones(2))
    measured=gradient_comparison(x.square().sum(),x.sum()*0,[("projector.weight",x)],.1)
    assert measured["encoder"]["weighted_ratio"]==0
    assert measured["encoder"]["cosine"] is None
