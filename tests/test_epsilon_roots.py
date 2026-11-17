"""Root-search regressions, including zeros on interior integration edges."""
import numpy as np
import pytest

from oqs_pcm.epsilon_roots import (find_epsilon_roots, four_point_derivative,
                                  integrate_phase_edge, pair_roots, _cell_counts)
from oqs_pcm.dielectric import DielectricModel


@pytest.mark.parametrize("real_part", [0.0, 1e-12, -1e-12])
def test_negative_imaginary_axis_root_moves_only_the_suspect_line(real_part):
    p = real_part - 0.045j
    C = 2.0
    epsilon = lambda z: z - p - C
    result = find_epsilon_roots(epsilon, C, 1.0, grid=(4, 4), refinements=3,
                                grid_shift=0.0, poles=())

    assert result.stable
    assert result.counts_by_level == (1, 1, 1, 1)
    assert len(result.cells) == 1
    assert not result.unresolved_cells
    cell = result.cells[0]
    assert abs(cell.root - p) < 1e-10
    assert abs(epsilon(cell.root) + C) < 1e-10
    assert cell.real_bounds[0] < cell.root.real < cell.real_bounds[1]
    assert cell.imag_bounds[0] < cell.root.imag < cell.imag_bounds[1]
    assert result.real_bounds == (-1.0, 1.0)
    assert result.imag_bounds == (-0.1, 0.0)
    assert result.line_shifts == (("real", 0.0, 0.005, 0),)


def test_zero_on_horizontal_line_is_recounted_after_local_shift():
    p = 0.35 - 0.05j
    result = find_epsilon_roots(lambda z: z - p, 0.0, 1.0, grid=(4, 4),
                                refinements=3, grid_shift=0.0, poles=())
    assert result.stable
    assert result.counts_by_level == (1, 1, 1, 1)
    assert abs(result.cells[0].root - p) < 1e-10
    assert result.line_shifts
    assert all(axis == "imag" for axis, *_ in result.line_shifts)


def test_imaginary_axis_root_is_returned_alongside_off_axis_root():
    roots = np.array([-0.045j, 0.35 - 0.07j])
    epsilon = lambda z: (z - roots[0]) * (z - roots[1])
    result = find_epsilon_roots(epsilon, 0.0, 1.0, grid=(8, 4), refinements=5,
                                grid_shift=0.0, poles=())
    assert result.stable
    assert result.counts_by_level[-3:] == (2, 2, 2)
    assert len(result.cells) == 2
    assert not result.unresolved_cells
    for p in roots:
        assert min(abs(cell.root - p) for cell in result.cells) < 1e-10
    assert max(cell.residual for cell in result.cells) < 1e-9


def test_known_pole_on_interior_line_is_shifted_and_order_is_counted():
    p, root = -0.085j, 0.35 - 0.045j
    epsilon = lambda z: (z - root) / (z - p)
    result = find_epsilon_roots(epsilon, 0.0, 1.0, grid=(4, 4), refinements=4,
                                grid_shift=0.0, poles=((p, 1),))
    assert result.stable
    assert len(result.cells) == 1
    assert abs(result.cells[0].root - root) < 1e-10
    assert result.line_shifts
    assert result.counts_by_level[-3:] == (1, 1, 1)


def test_unknown_pole_orders_report_net_winding_not_a_zero_count():
    result = find_epsilon_roots(lambda z: z - (0.35 - 0.045j), 0.0, 1.0)
    assert not result.pole_counts_known
    assert "unknown_dielectric_pole_orders" in result.flags
    assert result.cells[0].zero_count is None
    assert result.cells[0].net_winding == 1
    assert result.unresolved_cells == result.cells


def test_outer_boundary_is_flagged_instead_of_moved():
    result = find_epsilon_roots(lambda z: z - 0.3, 0.0, 1.0, grid=(4, 4),
                                refinements=3, grid_shift=0.0, poles=())
    assert not result.stable
    assert "singularity_on_outer_boundary" in result.flags
    assert result.real_bounds == (-1.0, 1.0)
    assert result.imag_bounds == (-0.1, 0.0)
    assert not result.line_shifts


def test_four_point_derivative_agrees_with_analytic_derivative():
    z = 0.35 - 0.045j
    derivative = four_point_derivative(np.exp, z, h=0.01)
    np.testing.assert_allclose(derivative, np.exp(z), atol=1e-11, rtol=1e-10)


@pytest.fixture
def water_optical():
    return DielectricModel(np.array([]), np.array([]),
        np.array([8.34,9.50,10.41,11.67,12.95,14.13,15.50,17.17,18.89,21.45,30.06,49.45]),
        np.array([.0447,.0327,.0466,.0667,.0742,.093,.0779,.079,.0418,.107,.133,.0566]),
        np.array([.75,1.12,1.26,1.58,1.65,1.86,2.22,2.7,2.82,6.87,18.28,36.28]),1,27.2114)


def test_water_edge_recovers_continuous_negative_turn(water_optical):
    epsilon = water_optical.epsilon_complex
    derivative = lambda z: four_point_derivative(epsilon,z)
    a=complex(.3858020833333333,-.02354296875)
    b=complex(.3858020833333333,-.022421875)
    result=integrate_phase_edge(epsilon,0.,derivative,a,b)
    assert result.converged
    assert result.turn < -np.pi
    np.testing.assert_allclose(result.turn,-3.2571551070748175,atol=2e-7,rtol=0)
    np.testing.assert_allclose(np.angle(epsilon(b)/epsilon(a)),3.0260302001045885,atol=1e-12)
    reverse=integrate_phase_edge(epsilon,0.,derivative,b,a)
    np.testing.assert_allclose(reverse.turn,-result.turn,atol=2e-7)


def test_water_root_moves_to_correct_neighbor_without_changing_total(water_optical):
    epsilon=water_optical.epsilon_complex
    derivative=lambda z:four_point_derivative(epsilon,z)
    x=np.array([.384890625,.3858020833333333,.3867135416666666])
    y=np.array([-.02354296875,-.022421875])
    counts,_,pending,noninteger,_=_cell_counts(epsilon,0.,derivative,x,y,water_optical.complex_poles())
    assert not pending
    assert not noninteger
    np.testing.assert_array_equal(counts,[[0,1]])
    assert counts.sum()==1
    result=find_epsilon_roots(epsilon,0.,7.,real_bounds=(x[0],x[-1]),
        imag_bounds=(y[0],y[-1]),grid=(2,2),refinements=2,poles=water_optical.complex_poles())
    assert result.stable
    assert result.counts_by_level==(1,1,1)
    assert len(result.cells)==1
    p=result.cells[0].root
    assert p.real>x[1]
    np.testing.assert_allclose(p,.3858210702622742-.023406552748163594j,atol=1e-10)


def test_multi_turn_edge_is_not_wrapped_or_accepted_from_endpoints():
    result=integrate_phase_edge(lambda z:np.exp(8j*z),0.,lambda z:8j*np.exp(8j*z),0,1)
    assert result.converged
    np.testing.assert_allclose(result.turn,8.,atol=1e-10)
    assert abs(result.turn-np.angle(np.exp(8j)))>6


def test_unconverged_edge_leaves_cells_unrounded():
    root=.010001-.030001j
    result=find_epsilon_roots(lambda z:z-root,0.,1.,grid=(2,2),refinements=2,
        poles=(),edge_atol=1e-16,edge_rtol=0,edge_max_panels=4)
    assert not result.stable
    assert result.pending_edges
    assert 'pending_edge_quadrature' in result.flags
    assert any(c.count is None for c in result.cells)


def test_pairs_are_confirmed_on_both_sides_and_exactly_reflected():
    p=.35-.045j
    left=-p.conjugate()+1e-11j
    pairs,axis,unpaired=pair_roots([p,left,-.03j,.8-.06j])
    assert len(pairs)==1
    assert pairs[0].observed_left==left
    assert pairs[0].left==complex(-p.real,p.imag)
    assert axis==(-.03j,)
    assert unpaired==(.8-.06j,)


def test_unpaired_root_is_reported_not_synthesized():
    p=.35-.045j
    result=find_epsilon_roots(lambda z:z-p,0.,1.,grid=(4,4),refinements=2,poles=())
    assert result.unpaired_roots
    assert 'incomplete_root_pairs' in result.flags
    assert not result.pairs


def test_shared_edges_are_integrated_once_and_unchanged_edges_reused(monkeypatch):
    import oqs_pcm.epsilon_roots as module
    original=module._integrate_grid_edges
    calls=[]
    def counted(epsilon,C,derivative,a,b,*args):
        calls.extend(zip(a,b))
        return original(epsilon,C,derivative,a,b,*args)
    monkeypatch.setattr(module,'_integrate_grid_edges',counted)
    epsilon=lambda z:1+z
    derivative=lambda z:np.ones_like(z)
    x,y=np.array([0.,1.,2.]),np.array([-1.,-.5])
    result=_cell_counts(epsilon,0.,derivative,x,y,())
    assert len(calls)==len(set(calls))==7
    calls.clear()
    x[1]=1.1
    result=_cell_counts(epsilon,0.,derivative,x,y,(),cache=result[-1])
    assert len(calls)==len(set(calls))==5
    calls.clear()
    _cell_counts(epsilon,0.,derivative,x,y,(),cache=result[-1])
    assert not calls


def test_noninteger_winding_is_pending_instead_of_rounded():
    # A deliberately biased derivative passes loose endpoint consistency,
    # but the stricter cell-integer check must still reject its winding.
    epsilon=lambda z:z-(.2-.05j)
    derivative=lambda z:np.ones_like(z)*(1+1e-7)
    counts,_,pending,noninteger,_=_cell_counts(epsilon,0.,derivative,
        np.array([-1.,1.]),np.array([-.1,0.]),(),integer_tol=1e-10)
    assert not pending
    assert noninteger
    assert np.isnan(counts[0,0])


def test_failed_newton_subdivides_and_recounts_before_acceptance(monkeypatch):
    import oqs_pcm.epsilon_roots as module
    original=module._refine_root
    def fail_large_cells(f,derivative,xb,yb,*args):
        return (None,None) if xb[1]-xb[0]>.1 else original(f,derivative,xb,yb,*args)
    monkeypatch.setattr(module,'_refine_root',fail_large_cells)
    p=.37-.047j
    result=find_epsilon_roots(lambda z:z-p,0.,1.,grid=(4,4),refinements=2,poles=())
    assert result.stable
    cell=result.cells[0]
    assert cell.status=='resolved'
    assert cell.location_depth>=1
    xb,yb=cell.location_bounds
    assert xb[0]<cell.root.real<xb[1] and yb[0]<cell.root.imag<yb[1]
    assert abs(cell.root-p)<1e-10


def test_counted_zero_pending_location_is_distinct_from_pending_count(monkeypatch):
    import oqs_pcm.epsilon_roots as module
    monkeypatch.setattr(module,'_refine_root',lambda *args:(None,None))
    p=.37-.047j
    result=find_epsilon_roots(lambda z:z-p,0.,1.,grid=(4,4),refinements=2,
                              poles=(),local_refinements=1)
    assert result.stable  # Counts are stable, independently of the locator.
    assert not result.pending_counts
    assert len(result.pending_roots)==1
    assert result.pending_roots[0].count==1
    assert result.pending_roots[0].status=='one_zero_pending_location'
    assert 'one_zero_pending_location' in result.flags


def test_unstable_local_counts_are_pending_even_with_unchanged_total(monkeypatch):
    import oqs_pcm.epsilon_roots as module
    original=module._cell_counts
    def displaced(*args,**kwargs):
        counts,maximum,pending,noninteger,cache=original(*args,**kwargs)
        if counts.shape==(16,16):
            counts=counts.copy()
            counts[:]=0
            counts[0,0]=1  # Same total; wrong parent cell at the last level.
        return counts,maximum,pending,noninteger,cache
    monkeypatch.setattr(module,'_cell_counts',displaced)
    result=find_epsilon_roots(lambda z:z-(.37-.047j),0.,1.,grid=(4,4),
                              refinements=2,poles=(),local_refinements=0)
    assert result.counts_by_level==(1,1,1)
    assert not result.stable
    assert result.pending_counts
    assert 'unstable_cell_counts' in result.flags


def test_newton_uses_center_then_exactly_four_near_corner_starts(monkeypatch):
    import oqs_pcm.epsilon_roots as module
    starts=[]
    def fail(*args):starts.append(args[-1]);return None,None
    monkeypatch.setattr(module,'_newton_in_cell',fail)
    assert module._refine_root(lambda z:z,lambda z:1,(-1.,1.),(-1.,0.),1e-10,1e-9)==(None,None)
    assert len(starts)==5
    np.testing.assert_allclose(starts,[-.5j,-.8-.9j,-.8-.1j,.8-.9j,.8-.1j],atol=1e-15)


def test_small_residual_alone_does_not_accept_large_full_newton_correction():
    from oqs_pcm.epsilon_roots import _newton_in_cell
    root,residual=_newton_in_cell(lambda z:1e-12,lambda z:1e-12,
                                  (-1.,1.),(-1.,0.),1e-10,1e-9,-.5j)
    assert root is None


def test_local_derivative_resolves_slow_debye_scale():
    from oqs_pcm.epsilon_roots import make_dielectric_derivative
    c,g,H=.47,146198.83040935672,27.2114
    epsilon=lambda z:1+c/(1-1j*z*g*H)
    p=-1j*(1+c)/(g*H)
    derivative=make_dielectric_derivative(epsilon,poles=((-1j/(g*H),1),),frequency_scale=7.)
    exact=1j*c*g*H/(1-1j*p*g*H)**2
    np.testing.assert_allclose(derivative(p),exact,rtol=1e-7)


@pytest.mark.parametrize('C',[-2.,-.5,0.,1.,10.])
def test_fitted_single_drude_lorentz_roots_against_exact_quadratic(C):
    H=27.2114
    A,Omega,Gamma=254.2583/H**2,16.37958/H,11.90497/H
    epsilon=lambda z:1+A/(Omega**2-z*z-1j*Gamma*z)
    dielectric_poles=tuple((complex(p),1) for p in np.roots([1,1j*Gamma,-Omega**2]))
    search=find_epsilon_roots(epsilon,C,6.,grid=(16,8),refinements=3,poles=dielectric_poles)
    exact=np.roots([1,1j*Gamma,-Omega**2-A/(1+C)])
    assert search.stable
    assert not search.unresolved_cells
    assert not search.unpaired_roots
    assert search.counts_by_level==(2,2,2,2)
    roots=[c.root for c in search.cells]
    assert len(roots)==2
    for p in exact:
        assert min(abs(p-r) for r in roots)<1e-9
    assert max(abs(epsilon(p)+C) for p in roots)<1e-9
