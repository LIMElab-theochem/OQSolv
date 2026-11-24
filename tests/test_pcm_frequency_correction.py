from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from oqs_pcm.config import ZeroTemperatureConfig, validate_runtime_dimensions
from oqs_pcm.dielectric import build_dielectric_model, build_state_resolved_kernel_from_lambda
from oqs_pcm.epsilon_roots import SearchResult
from oqs_pcm.io import io_write_pcm_normal_mode_potential_tensor
from oqs_pcm.models.pcm_correction import (
    PCMFrequencyResponse,pcm_mode_constants,prepare_pcm_mode_corrections,
)
from oqs_pcm.solver import (build_stationary_hamiltonian_shift,
    build_coupling_induced_hamiltonian_shift_from_kernel_matrix,
    build_low_temperature_dissipation_factor,solve_state_specific_energy_iteratively)
from oqs_pcm.workflow import solve_oqs_pcm
from oqs_pcm.postprocess.tables import compute_pcm_reference_polarization_shift
from tests.test_inertial_artifacts import make_config


def small_config(tmp_path):
    config=make_config(tmp_path)
    config.problem.nsts=3
    config.problem.diagonalization_states=3
    config.problem.resolution_of_identity_states=3
    config.problem.corrected_states=3
    config.execution.solve_inertial_basis=False
    config.execution.write_inertial_potentials=False
    config.execution.write_inertial_dipoles=False
    config.execution.write_text_exports=False
    config.execution.solve_oqs_pcm=True
    config.dielectric.debye_c=[]
    config.dielectric.debye_g=[]
    config.dielectric.drude_w=[16.37958]
    config.dielectric.drude_g=[11.90497]
    config.dielectric.drude_c=[254.2583/16.37958**2]
    config.dielectric.optical_drude_start_index=1
    config.zero_temperature=ZeroTemperatureConfig(grid_real=16,grid_imag=8,
        refinements=3,max_refinements=3,max_domain_expansions=0,cache_dir=tmp_path/'poles')
    energies=np.array([0.,.1,.3])
    tensor=np.array([[[.04,.03],[.02,.01],[.01,-.01]],
                     [[.02,.01],[.03,.05],[-.02,.01]],
                     [[.01,-.01],[-.02,.01],[.01,.06]]])
    lambdas=np.array([-2*np.pi,0.])
    io_write_pcm_normal_mode_potential_tensor(config.paths.normal_mode_potential,tensor)
    np.savetxt(config.paths.lambda_file,lambdas[:,None])
    np.savetxt(config.paths.ci_energy,energies[1:]*27.2114)
    validate_runtime_dimensions(config.problem)
    return config,energies,tensor,lambdas


def analytic_delta(dielectric,C,omega):
    w0=dielectric.drude_w[0]/dielectric.hartree_to_ev
    g=dielectric.drude_g[0]/dielectric.hartree_to_ev
    A=dielectric.drude_c[0]*w0*w0
    poles=np.roots([1,1j*g,-w0*w0-A/(1+C)])
    result=np.zeros_like(omega,dtype=complex)
    for p in poles:
        if abs(p.real)<1e-12:
            raise ValueError('The no-Matsubara approximation does not support axis poles.')
        derivative=A*(2*p+1j*g)/(w0*w0-p*p-1j*g*p)**2
        r=(1+C)/(2j*derivative)
        result+=np.sign(p.real)*r/(omega-p)
    return -result.imag


def test_mode_constant_matches_existing_pcm_kernel():
    values=np.array([-2*np.pi-5.3e-5,-2*np.pi,0.,1.])
    C=pcm_mode_constants(values)
    eps=np.array([1.8+.3j,2.1-.4j])
    expected=(eps[:,None]-1)/(eps[:,None]+C)
    np.testing.assert_allclose(build_state_resolved_kernel_from_lambda(values,eps),expected,atol=1e-14)
    assert C[0]<0  # Keep the actual tessellation eigenvalue; do not clip it.
    with pytest.raises(ValueError,match=r'2\*pi'):
        pcm_mode_constants(np.array([2*np.pi]))


def test_complete_stationary_coefficient_has_no_extra_minus_half():
    rng=np.random.default_rng(1)
    V=rng.normal(size=(2,3,2))
    K=rng.normal(size=(3,2))
    delta=rng.normal(size=(3,2))
    coefficient=-.5*K+delta
    actual=build_stationary_hamiltonian_shift(V,coefficient,2)
    expected=np.array([[sum(V[i,k,t]*coefficient[k,t]*V[j,k,t]
        for k in range(3) for t in range(2)) for j in range(2)] for i in range(2)])
    np.testing.assert_allclose(actual,expected)
    np.testing.assert_allclose(build_stationary_hamiltonian_shift(V,-.5*K,2),
        build_coupling_induced_hamiltonian_shift_from_kernel_matrix(V,K,2))
    expected_diag=np.einsum('it,t,jt->ij',V[:,1],coefficient[1],V[:,1])
    np.testing.assert_allclose(build_stationary_hamiltonian_shift(V,coefficient,2,1),expected_diag)


def test_poles_prepared_per_mode_and_reused_from_disk(tmp_path,monkeypatch):
    config,energies,V,lambdas=small_config(tmp_path)
    dielectric=build_dielectric_model(config.dielectric)
    duplicate=np.r_[lambdas,lambdas[-1]]
    caches=prepare_pcm_mode_corrections(duplicate,dielectric,config.zero_temperature,tmp_path)
    assert len(caches)==3
    assert len(list((tmp_path/'poles').glob('poles_*.json')))==2
    assert caches[1] is caches[2]
    def forbidden(*args,**kwargs):raise AssertionError('Root finder called despite valid pole cache')
    monkeypatch.setattr('oqs_pcm.models.pcm_correction.find_epsilon_roots',forbidden)
    reused=prepare_pcm_mode_corrections(duplicate,dielectric,config.zero_temperature,tmp_path)
    np.testing.assert_allclose(reused[0].delta(energies),caches[0].delta(energies))
    response=PCMFrequencyResponse(lambdas,dielectric,energies,caches[:2])
    omega=.1-energies
    K=build_state_resolved_kernel_from_lambda(lambdas,dielectric.epsilon(omega,False))
    delta=np.column_stack([analytic_delta(dielectric,C,omega) for C in pcm_mode_constants(lambdas)])
    np.testing.assert_allclose(response.stationary_coefficient(1,.1),-.5*K.real+delta,atol=1e-10)
    np.testing.assert_array_equal(response.kernel(.1).imag,K.imag)


def test_workflow_matches_independent_single_oscillator_hamiltonians(tmp_path):
    config,energies,V,lambdas=small_config(tmp_path)
    variants={'first_full','first_full_nodiss','first_full_nodisp_nodiss','ss_pol','bo'}
    actual=solve_oqs_pcm(config,variants)
    dielectric=build_dielectric_model(config.dielectric)
    C=pcm_mode_constants(lambdas)
    for name in ('first_full','first_full_nodiss','first_full_nodisp_nodiss'):
        for state in range(3):
            omega=energies[state]-energies
            K=build_state_resolved_kernel_from_lambda(lambdas,dielectric.epsilon(omega,False))
            delta=np.column_stack([analytic_delta(dielectric,c,omega) for c in C])
            coeff=-.5*K.real+delta
            H=np.diag(energies).astype(complex)
            selected=[state] if name=='first_full_nodisp_nodiss' else range(3)
            for i in range(3):
                for j in range(3):
                    for k in selected:
                        row=coeff[k].astype(complex)
                        if name=='first_full':
                            row-=.5j*build_low_temperature_dissipation_factor(energies,energies[state])[k]*K.imag[k]
                        H[i,j]+=np.sum(V[i,k]*row*V[j,k])
            e,states=np.linalg.eig(H)
            expected=e[np.argmax(abs(states[state])**2)]
            np.testing.assert_allclose(actual[name][0][state],expected,atol=1e-10)
    baseline=deepcopy(config)
    baseline.paths.output_dir=tmp_path/'uncorrected'
    baseline.zero_temperature.enabled=False
    before=solve_oqs_pcm(baseline,variants)
    for name in ('ss_pol','bo','first_full_nodisp_nodiss'):
        np.testing.assert_allclose(actual[name][0],before[name][0],atol=1e-13)
    assert np.max(abs(actual['first_full_nodiss'][0]-before['first_full_nodiss'][0]))>1e-7


def test_static_only_run_does_not_prepare_poles(tmp_path,monkeypatch):
    config,*_=small_config(tmp_path)
    def forbidden(*args,**kwargs):raise AssertionError('Static model requested pole preparation')
    monkeypatch.setattr('oqs_pcm.workflow.prepare_pcm_mode_corrections',forbidden)
    solve_oqs_pcm(config,{'ss_pol','bo'})
    assert not (tmp_path/'poles').exists()


def test_mode_preparation_reports_unsupported_axis_poles(tmp_path):
    config,*_=small_config(tmp_path)
    config.dielectric.drude_g=[42.]
    config.zero_temperature.max_domain_expansions=1
    dielectric=build_dielectric_model(config.dielectric)
    with pytest.raises(RuntimeError,match='unsupported for PCM mode 1.*imaginary axis'):
        prepare_pcm_mode_corrections(np.array([0.]),dielectric,
                                    config.zero_temperature,tmp_path)


def test_cavity_work_is_independent_of_frequency_correction(tmp_path):
    config,*_=small_config(tmp_path)
    before=compute_pcm_reference_polarization_shift(config)
    config.zero_temperature.enabled=False
    assert compute_pcm_reference_polarization_shift(config)==before


def test_self_consistent_zero_dispersion_model_also_includes_delta(tmp_path):
    config,_,_,_=small_config(tmp_path)
    dielectric=build_dielectric_model(config.dielectric)
    lambdas=np.array([0.])
    caches=prepare_pcm_mode_corrections(lambdas,dielectric,config.zero_temperature,tmp_path)
    response=PCMFrequencyResponse(lambdas,dielectric,np.array([0.]),caches)
    kernel=lambda _,energy:response.kernel(energy).real
    arguments=dict(base_h=np.zeros((1,1)),potential=np.full((1,1,1),.05),
        energies=np.array([0.]),state_index=0,kernel_real=kernel,kernel_imag=None,
        tolerance=1e-12,mixing_window=5,diagonal_only=True)
    old,_=solve_state_specific_energy_iteratively(**arguments)
    new,_=solve_state_specific_energy_iteratively(**arguments,
        stationary_coefficient=response.stationary_coefficient)
    w=np.array([new.real])
    K=build_state_resolved_kernel_from_lambda(lambdas,dielectric.epsilon(w,False))
    expected=.05**2*(-.5*K[0,0].real+analytic_delta(dielectric,1.,w)[0])
    np.testing.assert_allclose(new,expected,atol=2e-12)
    assert abs(new-old)>1e-8


def test_partial_root_search_cannot_reach_solver(tmp_path,monkeypatch):
    config,*_=small_config(tmp_path)
    config.zero_temperature.max_domain_expansions=0
    monkeypatch.setattr('oqs_pcm.models.pcm_correction.find_epsilon_roots',
        lambda *args,**kwargs:SearchResult((),(0,0,0,0),False,0.,(-1.,1.),(-.1,0.)))
    with pytest.raises(RuntimeError,match='mode 1'):
        solve_oqs_pcm(config,{'full'})
    manifest=json.loads(next((tmp_path/'poles').glob('modes_*.json')).read_text())
    assert manifest['status']=='failed'


@pytest.mark.parametrize('kwargs',[{'omega_max':0},{'grid_real':1},{'refinements':1},
    {'max_refinements':2},{'local_refinements':-1},{'edge_atol':0}])
def test_invalid_zero_temperature_options_rejected(kwargs):
    with pytest.raises(ValueError):ZeroTemperatureConfig(**kwargs)
