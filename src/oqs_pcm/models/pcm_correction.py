"""Mode-resolved T -> 0+ PCM response, pole caches and trial-energy kernels."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, is_dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from oqs_pcm.dielectric import build_state_resolved_kernel_from_lambda
from oqs_pcm.epsilon_roots import find_epsilon_roots, make_dielectric_derivative
from oqs_pcm.zero_temperature import PoleResidues, prepare_pole_residues


def pcm_mode_constants(lambda_values):
    """Convert cavity eigenvalues to C=(2*pi+Lambda)/(2*pi-Lambda)."""
    values=np.asarray(lambda_values,dtype=float)
    if values.ndim!=1 or not np.all(np.isfinite(values)) or np.any(values>=2*np.pi):
        raise ValueError('PCM mode eigenvalues must be finite, one-dimensional and < 2*pi.')
    constants=(2*np.pi+values)/(2*np.pi-values)
    if np.any(constants<=-1):
        raise ValueError('PCM mode constants must satisfy C > -1.')
    return constants


class _VectorCache:
    """Bounded reuse of common complex grid evaluations across cavity modes.

    Only vector calls are cached. Newton points stay inexpensive scalar calls.
    epsilon and its derivative have separate budgets; finite-difference stencil
    evaluations use the raw epsilon rather than polluting the grid cache.
    """
    def __init__(self,function,max_bytes):
        self.function=function
        self.limit=int(max_bytes)
        self.bytes=0
        self.entries=OrderedDict()
        self.hits=0

    def __call__(self,z):
        points=np.asarray(z,dtype=complex)
        if points.size<16 or not self.limit:
            return self.function(z)
        points=np.ascontiguousarray(points)
        key=(points.shape,hashlib.sha256(points.data).digest())
        value=self.entries.pop(key,None)
        if value is not None:
            self.entries[key]=value
            self.hits+=1
            return value
        value=np.asarray(self.function(points),dtype=complex).copy()
        if value.nbytes<=self.limit and np.all(np.isfinite(value)):
            while self.entries and self.bytes+value.nbytes>self.limit:
                _,old=self.entries.popitem(last=False)
                self.bytes-=old.nbytes
            value.setflags(write=False)
            self.entries[key]=value
            self.bytes+=value.nbytes
        return value


def _json_value(value):
    if is_dataclass(value):
        return _json_value(asdict(value))
    if isinstance(value,dict):
        return {str(k):_json_value(v) for k,v in value.items()}
    if isinstance(value,np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value,(tuple,list)):
        return [_json_value(v) for v in value]
    if isinstance(value,complex):
        return [value.real,value.imag]
    if isinstance(value,(float,np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value,Path):
        return str(value)
    return value


def _digest(value):
    return hashlib.sha256(json.dumps(_json_value(value),sort_keys=True,allow_nan=False).encode()).hexdigest()


def _write_json(path,payload):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,delete=False) as handle:
        temporary=Path(handle.name)
        json.dump(_json_value(payload),handle,indent=2,allow_nan=False)
    os.replace(temporary,path)


def _cache_data(cache):
    return _json_value(asdict(cache))


def _read_cache(path,inputs,epsilon,C,expected,residual_tol):
    payload=json.loads(path.read_text())
    if payload.get('inputs')!=_json_value(inputs) or payload.get('checksum')!=_digest(payload.get('residues')):
        raise ValueError(f'Incompatible or corrupted PCM pole cache: {path}')
    data=payload['residues']
    cache=PoleResidues(tuple(complex(*p) for p in data['right_poles']),
                       tuple(complex(*r) for r in data['right_residues']),
                       tuple(complex(*p) for p in data['axis_poles']),
                       tuple(float(r) for r in data['axis_residues']))
    if (len(cache.right_poles)!=len(cache.right_residues)
            or len(cache.axis_poles)!=len(cache.axis_residues)
            or 2*len(cache.right_poles)+len(cache.axis_poles)!=expected):
        raise ValueError(f'Wrong pole count in PCM cache: {path}')
    poles=[]
    for p,r in zip(cache.right_poles,cache.right_residues):
        if p.real<=0 or not np.isfinite(r):
            raise ValueError(f'Invalid paired residue in PCM cache: {path}')
        poles.extend([p,complex(-p.real,p.imag)])
    for p,r in zip(cache.axis_poles,cache.axis_residues):
        if p.real!=0 or not np.isfinite(r):
            raise ValueError(f'Invalid axial residue in PCM cache: {path}')
        poles.append(p)
    if any(not np.isfinite(p) or p.imag>=0 or abs(epsilon(p)+C)>residual_tol for p in poles):
        raise ValueError(f'Invalid root residual in PCM cache: {path}')
    if len(set(poles))!=len(poles):
        raise ValueError(f'Duplicate roots in PCM cache: {path}')
    return cache,payload['search']


def prepare_pcm_mode_corrections(lambda_values,dielectric,options,output_dir,*,
                                  evaluation_cache_bytes=512*1024**2,progress=None):
    """Find/cache roots separately for every geometry mode, before iteration.

    The rational optical dielectric has as many finite zeros of epsilon+C
    as known dielectric pole orders (C != -1). Require all of them in the
    lower-half-plane box; a partial residue sum never reaches the solver.
    Exact duplicate C values may share a cache; close eigenvalues are not merged.
    """
    constants=pcm_mode_constants(lambda_values)
    poles=dielectric.complex_poles(include_ir=False)
    expected=sum(order for _,order in poles)
    start=dielectric.optical_drude_start_index-1
    w=dielectric.drude_w[start:]/dielectric.hartree_to_ev
    g=dielectric.drude_g[start:]/dielectric.hartree_to_ev
    c=dielectric.drude_c[start:]
    active=(c!=0)&(w!=0)
    if np.any(c[active]<0) or np.any(g[active]<=0):
        raise ValueError('T -> 0+ PCM requires positive optical oscillator strengths and damping.')
    if options.omega_max is None:
        strength=float(np.sum(c[active]*w[active]**2))
        bound=np.sqrt(float(np.max(w[active]**2,initial=0))+strength/(1+float(constants.min())))
        omega_max=max(4*bound,5.1*float(np.max(g[active],initial=0)),1e-3)
    else:
        omega_max=options.omega_max
    raw_epsilon=lambda z:dielectric.epsilon_complex(z,include_ir=False)
    epsilon=_VectorCache(raw_epsilon,evaluation_cache_bytes)
    derivative=_VectorCache(make_dielectric_derivative(raw_epsilon,poles=poles,
                                frequency_scale=omega_max),evaluation_cache_bytes)
    cache_dir=Path(options.cache_dir or (Path(output_dir)/'zero_temperature'))
    cache_dir.mkdir(parents=True,exist_ok=True)
    numerical=asdict(options)
    for key in ('enabled','cache_dir'):
        numerical.pop(key)
    root_source=Path(__file__).resolve().parents[1]
    source_hashes={name:hashlib.sha256((root_source/name).read_bytes()).hexdigest()
                   for name in ('epsilon_roots.py','zero_temperature.py','dielectric.py','models/pcm_correction.py')}
    common=dict(schema=1,dielectric=asdict(dielectric),include_ir=False,settings=numerical,
                omega_max=omega_max,source_hashes=source_hashes)
    manifest_path=cache_dir/f'modes_{time.time_ns()}.json'
    manifest=dict(common=common,status='preparing',modes=[],expected_roots_per_mode=expected)
    caches=[]
    exact={}
    try:
        for index,(lam,C) in enumerate(zip(lambda_values,constants)):
            C=float(C)
            inputs=dict(common=common,C=C)
            key=_digest(inputs)
            path=cache_dir/f'poles_{key}.json'
            reused=path.exists()
            if progress is not None:
                progress(index,len(constants),C,'cached' if reused else 'searching')
            if C in exact:
                cache,diagnostic=exact[C]
            elif reused:
                cache,diagnostic=_read_cache(path,inputs,raw_epsilon,C,expected,options.residual_tol)
            else:
                search=None
                cache=None
                for expansion in range(options.max_domain_expansions+1):
                    for refinements in range(options.refinements,options.max_refinements+1):
                        search=find_epsilon_roots(epsilon,C,omega_max*2**expansion,
                            grid=(options.grid_real*2**expansion,options.grid_imag*2**expansion),
                            refinements=refinements,grid_shift=options.grid_shift,poles=poles,
                            epsilon_prime=derivative,position_tol=options.position_tol,
                            residual_tol=options.residual_tol,edge_atol=options.edge_atol,
                            edge_rtol=options.edge_rtol,edge_max_panels=options.edge_max_panels,
                            integer_tol=options.integer_tol,local_refinements=options.local_refinements)
                        found=sum(cell.root is not None for cell in search.cells)
                        if search.stable and not search.unresolved_cells and not search.unpaired_roots and found==expected:
                            cache=prepare_pole_residues(raw_epsilon,C,search,epsilon_prime=derivative,
                                position_tol=options.position_tol,residual_tol=options.residual_tol)
                            break
                        total=search.counts_by_level[-1] if search.counts_by_level else None
                        if search.stable and total is not None and total<expected:
                            break  # Expand the box without coarsening its initial spacings.
                    if cache is not None:
                        break
                if cache is None:
                    diagnostic=dict(C=C,mode=index+1,Lambda=float(lam),found=found,
                        expected=expected,bounds=(search.real_bounds,search.imag_bounds),
                        counts=search.counts_by_level,flags=search.flags,
                        pending_roots=len(search.pending_roots),pending_counts=len(search.pending_counts))
                    manifest['failure']=diagnostic
                    raise RuntimeError(f'Unresolved PCM pole search in mode {index+1}, C={C:.16g}: {diagnostic}')
                diagnostic=_json_value(search)
                data=_cache_data(cache)
                _write_json(path,dict(inputs=inputs,residues=data,checksum=_digest(data),search=diagnostic))
            if cache.axis_poles:
                diagnostic=dict(mode=index+1,Lambda=float(lam),C=C,
                                unsupported_imaginary_axis_poles=cache.axis_poles)
                manifest['failure']=diagnostic
                raise RuntimeError(
                    f'No-Matsubara correction is unsupported for PCM mode {index+1}, '
                    f'C={C:.16g}: lower-half-plane pole(s) on or numerically '
                    f'indistinguishable from the imaginary axis: {cache.axis_poles!r}'
                )
            exact[C]=(cache,diagnostic)
            caches.append(cache)
            manifest['modes'].append(dict(mode=index+1,Lambda=float(lam),C=C,cache_file=str(path),
                                          reused=reused,root_count=expected))
            if index%10==0:
                _write_json(manifest_path,manifest)
        manifest['status']='complete'
    except Exception:
        manifest['status']='failed'
        _write_json(manifest_path,manifest)
        raise
    manifest['evaluation_cache_hits']=dict(epsilon=epsilon.hits,derivative=derivative.hits)
    _write_json(manifest_path,manifest)
    return tuple(caches)


class PCMFrequencyResponse:
    """One trial-frequency evaluation shared by real and dissipative callbacks."""
    def __init__(self,lambda_values,dielectric,ri_energies,corrections):
        self.lambda_values=np.asarray(lambda_values)
        self.dielectric=dielectric
        self.ri_energies=np.asarray(ri_energies)
        self.corrections=corrections
        if len(corrections)!=len(self.lambda_values):
            raise ValueError('A correction cache is required for every PCM geometry mode.')
        self._energy=None

    def kernel(self,trial_energy):
        if self._energy!=trial_energy:
            omega=trial_energy-self.ri_energies
            self._kernel=build_state_resolved_kernel_from_lambda(self.lambda_values,
                self.dielectric.epsilon(omega,include_ir=False))
            delta=np.column_stack([cache.delta(omega) for cache in self.corrections])
            self._coefficient=-.5*self._kernel.real+delta
            self._energy=trial_energy
        return self._kernel

    def stationary_coefficient(self,_,trial_energy):
        self.kernel(trial_energy)
        return self._coefficient
