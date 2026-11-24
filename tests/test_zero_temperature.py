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


@pytest.fixture(scope='module')
def off_axis_response():
    C,w,g,S=1.,.6,.08,.3
    epsilon=lambda z:1+S/(w*w-z*z-1j*g*z)
    derivative=lambda z:S*(2*z+1j*g)/(w*w-z*z-1j*g*z)**2
    poles=tuple((complex(p),1) for p in np.roots([1,1j*g,-w*w]))
    search=find_epsilon_roots(epsilon,C,2.,imag_bounds=(-.5,0),grid=(16,8),
                              refinements=3,poles=poles,epsilon_prime=derivative)
    assert search.stable
    assert not search.unresolved_cells
    assert len(search.pairs)==1
    assert not search.axis_roots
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


def test_no_matsubara_sum_matches_all_lower_plane_poles_and_is_odd(off_axis_response):
    epsilon,derivative,C,search=off_axis_response
    cache=prepare_pole_residues(epsilon,C,search,epsilon_prime=derivative)
    w=np.array([-1.,-.3,-.01,0.,.01,.3,1.])
    direct=np.zeros(w.shape,dtype=complex)
    roots=[cell.root for cell in search.cells if cell.root is not None]
    for p in roots:
        r=(1+C)/(2j*derivative(p))
        direct += np.sign(p.real)*r/(w-p)
    expected=-direct.imag
    np.testing.assert_allclose(cache.delta(w),expected,atol=1e-12)
    assert abs(cache.delta(0.))<1e-12
    np.testing.assert_allclose(cache.delta(w),-cache.delta(-w),atol=1e-12)


def test_imaginary_axis_poles_are_explicitly_unsupported(response):
    epsilon,derivative,C,search=response
    cache=prepare_pole_residues(epsilon,C,search,epsilon_prime=derivative)
    assert cache.axis_poles
    with pytest.raises(NotImplementedError,match='does not support.*imaginary axis'):
        cache.delta(np.array([-1.,0.,1.]))


def test_delta_zero_is_evaluated_directly_without_logarithm(off_axis_response,monkeypatch):
    epsilon,derivative,C,search=off_axis_response
    cache=prepare_pole_residues(epsilon,C,search,epsilon_prime=derivative)
    def forbidden(*args,**kwargs):raise AssertionError('log evaluated at omega=0')
    monkeypatch.setattr(np,'log',forbidden)
    assert abs(cache.delta(0.))<1e-12
    np.testing.assert_allclose(cache.delta(np.zeros(4)),0.,atol=1e-12)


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
