"""Independent rational reconstruction diagnostics for dielectric root searches."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


def reduced_dielectric_poles(model,include_ir=False):
    """Combine Laurent coefficients at the analytic fit poles, then reduce.

    Equal poles are combined before taking the highest nonzero Laurent order.
    Distinct nearby poles are not merged. Cancellation is performed only when
    the summed coefficient is zero; nearly cancelling coefficients are retained.
    Frequencies and residues use Hartree throughout.
    """
    coefficients={}
    def add(p,order,value):
        coefficients.setdefault(complex(p),{}).setdefault(order,[]).append(complex(value))
    H=model.hartree_to_ev
    if include_ir:
        for c,tau in zip(model.debye_c,model.debye_g):
            if c==0:continue
            if tau==0:raise ValueError('A nonzero constant Debye term violates epsilon(infinity)=1.')
            add(-1j/(tau*H),1,1j*c/(tau*H))
    start=0 if include_ir else model.optical_drude_start_index-1
    for w,c,g in zip(model.drude_w[start:],model.drude_c[start:],model.drude_g[start:]):
        if c==0 or w==0:continue
        d=np.sqrt(complex(4*w*w-g*g))
        q1=(-1j*g+d)/(2*H)
        q2=(-1j*g-d)/(2*H)
        A=c*(w/H)**2
        if d==0:
            add(q1,2,-A)
        else:
            add(q1,1,-A/(q1-q2))
            add(q2,1,-A/(q2-q1))
    poles=[]
    for p,orders in coefficients.items():
        surviving=[]
        for order,values in orders.items():
            coefficient=complex(math.fsum(v.real for v in values),math.fsum(v.imag for v in values))
            if coefficient!=0:
                surviving.append(order)
        if surviving:poles.append((p,max(surviving)))
    return tuple(poles)


def observed_roots(searches,*,atol=1e-13,rtol=1e-8):
    """Union actual observations; never create reflected or analytic zeros.

    Overlapping search rectangles can observe the same zero repeatedly.
    Keep the observation with the smallest residual; multiplicities must agree.
    """
    roots=[]
    for index,search in enumerate(searches):
        for cell in search.cells:
            if cell.root is None or cell.count is None or cell.count<1 or cell.pole_order is None:
                continue
            p=cell.root
            if not (cell.real_bounds[0]<p.real<cell.real_bounds[1] and cell.imag_bounds[0]<p.imag<cell.imag_bounds[1]):
                raise ValueError('An observed zero lies outside its counted cell.')
            candidate=dict(root=p,order=cell.count,residual=cell.residual,search_index=index)
            matches=[j for j,r in enumerate(roots) if abs(p-r['root'])<=atol+rtol*max(abs(p),abs(r['root']))]
            if matches:
                j=matches[0]
                if roots[j]['order']!=cell.count:
                    raise ValueError('Conflicting observed zero multiplicities.')
                if cell.residual<roots[j]['residual']:roots[j]=candidate
            else:
                roots.append(candidate)
    return roots


def reconstruct_rational(z,C,zeros,poles):
    """(1+C)*prod(z-p)^m/prod(z-q)^n, using logarithms to avoid overflow."""
    if not np.isfinite(C) or np.imag(C)!=0 or C==-1:
        raise ValueError('C must be real and finite, with C != -1.')
    z=np.asarray(z,dtype=complex)
    logarithm=np.zeros_like(z)
    with np.errstate(divide='ignore',invalid='ignore'):
        for p,m in zeros:logarithm+=m*np.log(z-p)
        for q,n in poles:logarithm-=n*np.log(z-q)
        value=(1+C)*np.exp(logarithm)
    return value


def real_frequency_grid(model,include_ir=False):
    """Symmetric grid with linear resonant windows and logarithmic low frequencies."""
    start=0 if include_ir else model.optical_drude_start_index-1
    w=model.drude_w[start:]
    g=model.drude_g[start:]
    maximum=max(2*float(np.max(abs(w),initial=0)),float(np.max(abs(g),initial=0)),1.)
    parts=[np.linspace(-maximum,maximum,16001),np.array([0.])]
    scales=[abs(v) for v in np.r_[w,g] if v!=0]
    for center,width in zip(w,g):
        if width==0:continue
        radius=max(5*abs(width),.1*abs(center))
        window=np.linspace(center-radius,center+radius,1601)
        window=window[abs(window)<=maximum]
        parts.extend([window,-window])
    if include_ir:
        for strength,tau in zip(model.debye_c,model.debye_g):
            if strength==0 or tau==0:continue
            rate=1/abs(tau)
            scales.append(rate)
            parts.append(np.linspace(-20*rate,20*rate,2401))
    if scales:
        positive=np.geomspace(min(scales)/100,maximum,10001)
        parts.extend([positive,-positive])
    return np.unique(np.concatenate(parts)) # eV; convert once in both evaluations.


def reconstruction_report(model,C,searches,*,include_ir=False,omega_ev=None):
    poles=reduced_dielectric_poles(model,include_ir)
    roots=observed_roots(searches)
    expected=sum(order for _,order in poles)
    found=sum(r['order'] for r in roots)
    grid=real_frequency_grid(model,include_ir) if omega_ev is None else np.asarray(omega_ev)
    z=grid/model.hartree_to_ev
    direct=model.epsilon(z,include_ir=include_ir)+C
    reconstructed=reconstruct_rational(z,C,[(r['root'],r['order']) for r in roots],poles)
    difference=abs(reconstructed-direct)
    worst=int(np.argmax(difference))
    flags=[]
    if found!=expected:flags.append('incomplete_zero_count_or_search_domain')
    return dict(C=C,include_ir=include_ir,frequency_units='eV',root_units='Hartree',
        expected_zeros=expected,found_zeros=found,reduced_poles=poles,observed_zeros=roots,
        maximum_absolute_error=float(difference[worst]),worst_frequency_eV=float(grid[worst]),
        worst_frequency_Hartree=float(z[worst]),
        maximum_scaled_error=float(np.max(difference/np.maximum(1.,abs(direct)))),
        search_domains=[dict(real=s.real_bounds,imag=s.imag_bounds,stable=s.stable,
            counts=s.counts_by_level,flags=s.flags,pending_cells=len(s.unresolved_cells)) for s in searches],
        flags=flags,omega_eV=grid,direct=direct,reconstructed=reconstructed)


def plot_reconstruction(report,model,output_base):
    """Two scientific panels, with low-frequency insets when Debye is present."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from pathlib import Path
    base=Path(output_base)
    if base.with_suffix('.pdf').exists() or base.with_suffix('.png').exists():
        raise FileExistsError(base)
    fig,axes=plt.subplots(2,1,figsize=(8,6),sharex=True)
    for axis,part,label in zip(axes,[np.real,np.imag],['Re F','Im F']):
        axis.plot(report['omega_eV'],part(report['direct']),label='Direct dielectric fit',lw=1.5)
        axis.plot(report['omega_eV'],part(report['reconstructed']),label='Reconstruction from found zeros',
                  lw=1.2,ls='--',color='tab:orange')
        axis.set_ylabel(label)
        axis.grid(alpha=.2)
        active=[1/abs(tau) for c,tau in zip(model.debye_c,model.debye_g) if c!=0 and tau!=0]
        if report['include_ir'] and active:
            zoom=20*max(active)
            inset=axis.inset_axes([.57,.53,.4,.4])
            mask=abs(report['omega_eV'])<=zoom
            inset.plot(report['omega_eV'][mask],part(report['direct'])[mask],lw=1.)
            inset.plot(report['omega_eV'][mask],part(report['reconstructed'])[mask],lw=1.,ls='--',color='tab:orange')
            inset.set_xlim(-zoom,zoom)
            inset.set_title('Debye region (eV)',fontsize=8)
            inset.tick_params(labelsize=7)
            inset.ticklabel_format(axis='x',style='sci',scilimits=(0,0))
    axes[0].legend(fontsize=8,loc='upper left')
    axes[0].set_title(f"Water {'complete' if report['include_ir'] else 'optical'} fit; C = {report['C']:g}")
    axes[1].set_xlabel('Frequency energy (eV)')
    axes[1].set_xlim(report['omega_eV'][0],report['omega_eV'][-1])
    fig.text(.12,.015,f"Zeros: {report['found_zeros']}/{report['expected_zeros']}; "
        f"max |Frec-F| = {report['maximum_absolute_error']:.3e} at "
        f"{report['worst_frequency_eV']:.6g} eV",fontsize=9)
    fig.tight_layout(rect=(0,.04,1,1))
    base.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(base.with_suffix('.pdf'))
    fig.savefig(base.with_suffix('.png'),dpi=180)
    plt.close(fig)
