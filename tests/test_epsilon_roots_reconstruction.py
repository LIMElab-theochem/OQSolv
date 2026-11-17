from dataclasses import replace

import numpy as np
import pytest

from oqs_pcm.dielectric import DielectricModel
from oqs_pcm.epsilon_roots import find_epsilon_roots,RootCell,SearchResult
from oqs_pcm.epsilon_roots_reconstruction import (reduced_dielectric_poles,
    observed_roots,reconstruct_rational,reconstruction_report)


def model(w=(.6,),c=(.7,),g=(.08,),dc=(),dt=()):
    return DielectricModel(np.array(dc),np.array(dt),np.array(w),np.array(c),np.array(g),1,1.)


def test_exact_cancellations_removed_before_denominator_degree_is_counted():
    m=model(w=(.6,.6),c=(.7,-.7),g=(.08,.08),dc=(.2,-.2),dt=(3.,3.))
    assert reduced_dielectric_poles(m,True)==()
    np.testing.assert_allclose(m.epsilon(np.array([0.,.5,1.])),1.)


def test_double_pole_and_shared_debye_pole_keep_correct_maximum_order():
    m=model(w=(.5,),c=(.3,),g=(1.,),dc=(.2,),dt=(2.,))
    assert reduced_dielectric_poles(m,True)==((-.5j,2),)
    cancelled=model(w=(.5,.5),c=(.3,-.3),g=(1.,1.))
    assert reduced_dielectric_poles(cancelled)==()


@pytest.mark.parametrize('C',[0.,1.])
def test_single_lorentz_reconstruction_uses_found_roots_on_both_sides(C):
    m=model()
    search=find_epsilon_roots(m.epsilon_complex,C,2.,poles=reduced_dielectric_poles(m),
                              grid=(16,8),refinements=3)
    report=reconstruction_report(m,C,[search],omega_ev=np.linspace(-2.,2.,1001))
    assert report['expected_zeros']==report['found_zeros']==2
    assert report['maximum_absolute_error']<1e-8
    assert not report['flags']


def test_missing_left_root_is_not_filled_by_symmetry():
    m=model()
    search=find_epsilon_roots(m.epsilon_complex,0.,2.,poles=reduced_dielectric_poles(m),
                              grid=(16,8),refinements=3)
    partial=replace(search,cells=tuple(c for c in search.cells if c.root.real>0))
    report=reconstruction_report(m,0.,[partial],omega_ev=np.linspace(-2.,2.,1001))
    assert report['found_zeros']==1
    assert report['expected_zeros']==2
    assert report['maximum_absolute_error']>.1
    assert 'incomplete_zero_count_or_search_domain' in report['flags']
    assert len(observed_roots([search,search]))==2


def test_observed_multiplicity_is_preserved_in_reconstruction():
    m=model(w=(.5,),c=(3.,),g=(2.,))
    cell=RootCell((-.1,.1),(-1.1,-.9),2,-1j,0.)
    search=SearchResult((cell,),(2,2,2),True,1.)
    report=reconstruction_report(m,0.,[search],omega_ev=np.linspace(-2.,2.,1001))
    assert report['found_zeros']==report['expected_zeros']==2
    assert report['maximum_absolute_error']<1e-12


def test_invalid_C_and_nonunit_asymptote_rejected():
    with pytest.raises(ValueError,match='C'):
        reconstruct_rational(np.array([1.]),-1.,[],[])
    with pytest.raises(ValueError,match='infinity'):
        reduced_dielectric_poles(model(dc=(.2,),dt=(0.,)),True)
