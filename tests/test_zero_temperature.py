from dataclasses import replace

import numpy as np
import pytest

from oqs_pcm.epsilon_roots import find_epsilon_roots
from oqs_pcm.zero_temperature import prepare_pole_residues


@pytest.fixture(scope='module')
def response():
    C,w,g,S,a,b=1.,.6,.08,.3,.2,.2
    epsilon=lambda z:1+S/(w*w-z*z-1j*g*z)+b/(a-1j*z)
    derivative=lambda z:S*(2*z+1j*g)/(w*w-z*z-1j*g*z)**2+1j*b/(a-1j*z)**2
    poles=tuple((complex(p),1) for p in np.roots([1,1j*g,-w*w]))+((-1j*a,1),)
    search=find_epsilon_roots(epsilon,C,2.,imag_bounds=(-.5,0),grid=(16,8),
                              refinements=3,poles=poles,epsilon_prime=derivative)
    assert search.stable
    assert not search.unresolved_cells
    assert len(search.pairs)==1
    assert len(search.axis_roots)==1
    return epsilon,derivative,C,search


def test_residue_evaluated_only_for_right_representative_and_axis(response):
    epsilon,derivative,C,search=response
    calls=[]
    def counted(z):
        calls.append(z)
        return derivative(z)
    cache=prepare_pole_residues(epsilon,C,search,epsilon_prime=counted)
    assert len(calls)==2
    assert all(p.real>=0 for p in calls)
    assert len(cache.right_poles)==1
    assert len(cache.axis_poles)==1
    p=cache.right_poles[0]
    left=complex(-p.real,p.imag)
    left_residue=(1+C)/(2j*derivative(left))
    np.testing.assert_allclose(left_residue,cache.right_residues[0].conjugate(),atol=1e-10)


def test_combined_delta_matches_full_pole_sum_with_axial_pole_once(response):
    epsilon,derivative,C,search=response
    cache=prepare_pole_residues(epsilon,C,search,epsilon_prime=derivative)
    w=np.array([-1.,-.3,-.01,0.,.01,.3,1.])
    expected=np.zeros(w.shape,dtype=complex)
    nonzero=w!=0
    wn=w[nonzero]
    for cell in search.cells:
        p=cell.root
        r=(1+C)/(2j*derivative(p))
        log=np.log(np.hypot(p.real,-p.imag)/abs(wn))+1j*np.arctan2(p.real,-p.imag)
        expected[nonzero] += 2*wn/np.pi*r*log/(wn*wn-p*p)
    np.testing.assert_allclose(expected.imag,0,atol=1e-10)
    np.testing.assert_allclose(cache.delta(w),expected.real,atol=1e-10)
    np.testing.assert_allclose(cache.delta(w),-cache.delta(-w),atol=1e-14)


def test_delta_zero_does_not_evaluate_logarithm(response,monkeypatch):
    epsilon,derivative,C,search=response
    cache=prepare_pole_residues(epsilon,C,search,epsilon_prime=derivative)
    def forbidden(*args,**kwargs):raise AssertionError('log evaluated at omega=0')
    monkeypatch.setattr(np,'log',forbidden)
    assert cache.delta(0.)==0.
    np.testing.assert_array_equal(cache.delta(np.zeros(4)),0.)


def test_incomplete_pairs_refuse_correction_without_synthesizing_root(response):
    epsilon,derivative,C,search=response
    cells=tuple(c for c in search.cells if c.root.real>=-1e-10)
    with pytest.raises(ValueError,match='Incomplete root pairs'):
        prepare_pole_residues(epsilon,C,replace(search,cells=cells),epsilon_prime=derivative)


def test_unresolved_search_refuses_correction(response):
    epsilon,derivative,C,search=response
    with pytest.raises(ValueError,match='unstable or unresolved'):
        prepare_pole_residues(epsilon,C,replace(search,stable=False),epsilon_prime=derivative)


def test_duplicate_axial_pole_cannot_be_counted_twice(response):
    epsilon,derivative,C,search=response
    cell=next(c for c in search.cells if abs(c.root.real)<1e-10)
    with pytest.raises(ValueError,match='Duplicate roots'):
        prepare_pole_residues(epsilon,C,replace(search,cells=search.cells+(cell,)),epsilon_prime=derivative)
