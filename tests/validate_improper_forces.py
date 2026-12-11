"""Compile the unmodified user-supplied f_dihed.f against minimal test modules.

Run from the repository root:
    python3 tests/validate_improper_forces.py /path/to/f_dihed.f
Requires gfortran and numpy.  This isolates improper energies/forces, bypassing
Dynemol's full input, units, PBC, and MD pipeline.  Reference: the periodic
Amber energy evaluated independently from the raw PRMTOP dihedral records.
"""
import argparse
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from test_improper_export import raw_flags, raw_dihedrals, raw_fixture_structure, load_converter_with_double, improper_output, TOP, XYZ

STUBS = '''module type_m
end module
module constants_m
implicit none
real(8),parameter :: D_zero=0d0, PI=acos(-1d0), TWOPI=2d0*PI, HALF=0.5d0
end module
module MM_input
character(4) :: MM_input_format='GAFF'
end module
module parameters_m
integer :: PBC(3)=0
end module
module for_force
real(8) :: dihpot,ryck_dih,proper_dih,harm_dih,imp_dih
end module
module MD_read_m
implicit none
type atomic
  real(8) :: xyz(3),fdihed(3)
  logical :: flex=.true.
end type
type molecular
  integer :: Ndiheds
  integer,allocatable :: diheds(:,:)
  real(8),allocatable :: kdihed0(:,:)
  character(4),allocatable :: Dihedral_Type(:)
end type
type sys
  integer :: N_of_atoms,N_of_molecules
  real(8) :: box(3)=100d0,ibox(3)=0.01d0
end type
type(sys) :: MM
type(atomic),allocatable :: atom(:)
type(molecular) :: molecule(1)
end module
'''
DRIVER = '''program validate
use MD_read_m
use FF_diheds
use for_force
implicit none
integer :: i,j,k,n,m,ios
real(8) :: phase,coef,per
read(*,*) n,m
MM%N_of_atoms=n
MM%N_of_molecules=1
allocate(atom(n))
molecule(1)%Ndiheds=m
allocate(molecule(1)%diheds(m,4),molecule(1)%kdihed0(m,15),molecule(1)%Dihedral_Type(m))
molecule(1)%kdihed0=0d0
molecule(1)%Dihedral_Type='chrm'
do j=1,m
 read(*,*) molecule(1)%diheds(j,:),coef,per,phase
 molecule(1)%kdihed0(j,1)=phase
 molecule(1)%kdihed0(j,2)=coef
 molecule(1)%kdihed0(j,3)=per
end do
do
 read(*,*,iostat=ios) atom(1)%xyz
 if(ios<0) exit
 if(ios/=0) stop 1
 do i=2,n
  read(*,*) atom(i)%xyz
 end do
 call f_dihed
 write(*,'(ES25.16)') dihpot
 do i=1,n
  write(*,'(3ES25.16)') atom(i)%fdihed
 end do
end do
end program
'''


def phi(x):
    # Signed torsion from projections on the plane perpendicular to the
    # middle bond, independently of f_dihed's cross-product force formula.
    b0=x[0]-x[1]; b1=x[2]-x[1]; b2=x[3]-x[2]
    axis=b1/np.linalg.norm(b1)
    v=b0-np.dot(b0,axis)*axis; w=b2-np.dot(b2,axis)*axis
    return np.arctan2(np.dot(np.cross(axis,v),w),np.dot(v,w))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path)
    args=ap.parse_args(); source=args.source.resolve(strict=True)
    raw=[(np.array(ids)-1,k,n,np.deg2rad(p)) for ids,imp,_,_,(k,n,p) in raw_dihedrals(raw_flags()) if imp]
    xyz=np.array(raw_fixture_structure().coordinates)
    def ref(x):
        return sum(k*(1+np.cos(n*phi(x[ids])-p)) for ids,k,n,p in raw)
    def ref_force(x,h=1e-5):
        out=np.empty_like(x)
        for i in range(x.shape[0]):
            for j in range(3):
                xp=x.copy(); xm=x.copy(); xp[i,j]+=h; xm[i,j]-=h
                out[i,j]=-(ref(xp)-ref(xm))/(2*h)
        return out
    rng=np.random.default_rng(4112)
    geometries=[xyz]+[xyz+rng.normal(0,s,xyz.shape) for s in (0.03,0.1,0.25) for _ in range(20)]
    # Avoid singular exact planar configurations for this comparison.
    # The production source clamps sin(phi) at 1e-10.
    with tempfile.TemporaryDirectory() as folder:
        d=Path(folder)
        (d/'stubs.f90').write_text(STUBS); (d/'driver.f90').write_text(DRIVER)
        subprocess.run(['gfortran','-ffree-form','-ffree-line-length-none','-O0','-fcheck=all',
                        'stubs.f90',str(source),'driver.f90','-o','check'],cwd=d,check=True)
        mod=load_converter_with_double(raw_fixture_structure())
        psf,prm,_=mod.export_dynemol(TOP,XYZ,d/'export')
        out,_=improper_output(psf,prm)
        rows=[(ids,*terms[0]) for ids,terms in out]
        data=[f'{len(xyz)} {len(rows)}']
        for ids,k,n,p in rows:
            data.append(' '.join(map(str,[*ids,k,n,np.deg2rad(p)])))
        for x in geometries:
            data.extend(' '.join(format(q,'.17g') for q in v) for v in x)
        result=subprocess.run([str(d/'check')],input='\n'.join(data)+'\n',text=True,capture_output=True,check=True)
        values=np.array(list(map(float,result.stdout.split()))).reshape(len(geometries),1+xyz.size)
    eerr=max(abs(row[0]-ref(x)) for row,x in zip(values,geometries))
    ferr=max(np.max(np.abs(row[1:].reshape(x.shape)-ref_force(x))) for row,x in zip(values,geometries))
    net=max(np.linalg.norm(row[1:].reshape(x.shape).sum(axis=0)) for row,x in zip(values,geometries))
    print(f'Geometries: {len(geometries)}; maximum absolute energy error: {eerr:.9g} kcal/mol')
    print(f'Maximum component force error: {ferr:.9g} kcal/(mol Angstrom)')
    print(f'Maximum net force norm: {net:.9g} kcal/(mol Angstrom)')
    if eerr>1e-7 or ferr>1e-5 or net>1e-8:
        raise SystemExit('FAIL: improper energy/force validation')
    print('PASS: isolated improper energy and force comparison')

if __name__=='__main__': main()
