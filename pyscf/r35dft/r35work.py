#!/usr/bin/env python
# Work routines for R35 DFT 
import time
import numpy
import math 
import warnings
from scipy import linalg
from scipy.special import lambertw, erf, erfc 
from pyscf import gto 

# Initialize the r35beta array based on requested functional 
def _initialize_r35beta(r35betain):
    if isinstance(r35betain,list):
        return r35betain 
    # Default value is for m11po 
    r35beta= [0.2, 0.6,
         -0.170265960, 0.32610431 , 0,            0.173830277, -0.337808383,
          0,          -0.002379857, 2.026450260, -0.943023593, -4.195668115]
    if isinstance(r35betain,str):
        if('B05' in r35betain.upper()): # Unmodified B05 correlation 
          r35beta= [0.2, 0.6,
            0.,0.,0.,0.,0.,
            0.5,0.,0.,0.,0.]
    return r35beta 

# Overlap-R35 alternative to M11plus Coulomb-R35 energy
# M11plus Coulomb-R35 energy is eq 7 of M11plus paper 
# Input: Spin-polarized density on grid and R35 exponent beta 
# Return: Spin-polarized energy density and derivative array 
# Array rho is assumed to be [rho,gx,gy,gz,EMPTY,tau,eta35]
# Array v is assumed to be [rho,gx,gy,gz,tau,eta35] 
# Array h is assumed to be [rho, gx, gy, gz, tau, eta, rhoeta]
def get_e35(rho,beta,coords=None):
  #fac= -2*(2/math.pi)**0.5*beta**0.5
  # May 5 2026 
  fac=-1
  if(len(rho.shape)<3):
     raise ValueError('Not enough dimensions in R35 e35 rho ')
  nspin,nrho,ngrid = rho.shape 
  if(nrho<7):
     raise ValueError('Not enough density slots in R35 e35 rho ')
  e35  = numpy.zeros((nspin,ngrid))
  n35  = numpy.zeros((nspin,ngrid))
  ve35 = numpy.zeros((nspin,6,ngrid))
  he35 = numpy.zeros((nspin,7,ngrid))
  for i in range(nspin):
    r = rho[i,0]
    r = numpy.maximum(r,1e-10*numpy.ones_like(r))
    eta = (rho[i,6]**2)**0.5
    eta = numpy.maximum(eta,1e-10*numpy.ones_like(eta)) 
    n35[i]    = eta**2/r # |EDR(r,d=beta^(-1/2))|^2 
    e35[i]    = fac*r**(2./3.)*eta**(4./3.)
    ve35[i,0] = (2./3.)*fac*r**(-1./3.)*eta**(4./3.)
    ve35[i,5] = (4./3.)*fac*r**( 2./3.)*eta**(1./3.)
    he35[i,0] = (-2./9.)*fac*r**(-4./3.)*eta**(4./3.)
    he35[i,5] = (4./9.)*fac*r**(2./3.)*eta**(-2./3.)
    he35[i,6] = (8./9.)*fac*r**(-1./3.)*eta**(1./3.)


  # I don't know why but this term is needed to reproduce Gaussian May 5 2026
  # fixed, there was an issue in the value of fac for general beta. This term
  # is no longer needed after that bugfix. 
  #e35 = e35*2**(0.5)
  #ve35 = ve35*2**(0.5)

  # Debug print
  if(coords is not None):
    if(coords.shape[0]==ngrid):
      for ig in range(ngrid):
        print('AAA %.6f %.6f %.6f %.6e %.6e %.6e %.6e  '%(coords[ig,0],coords[ig,1],coords[ig,2],rho[0,0,ig],rho[0,6,ig],n35[0,ig],e35[0,ig]))
        pass
  return(e35,ve35,he35)

# Overlap-R35 implementation of M11plus R35 normalization, eq19 of M11plus paper 
def get_n35(rho, beta,coords=None):
  if(len(rho.shape)<3):
     raise ValueError('Not enough dimensions in R35 e35 rho ')
  nspin,nrho,ngrid = rho.shape 
  if(nrho<7):
     raise ValueError('Not enough density slots in R35 e35 rho ')
  n35  = numpy.zeros((nspin,ngrid))
  vn35 = numpy.zeros((nspin,6,ngrid))
  hn35 = numpy.zeros((nspin,7,ngrid))
  e35, ve35, he35 = get_e35(rho,beta)
  enga, venga, hen = get_enga(rho,beta)
  enga = numpy.minimum(enga,-1e-10*numpy.ones_like(enga))
  sma = 1e-6*numpy.ones_like(enga)
  sma0 = sma[0]
  sma2 = 2*sma[0]

  n35 = (e35-2*sma)/(enga-sma) # eq. 19 of M11plus paper, with small regularization to avoid divide by zero

  # Debug print
  if(coords is not None):
    if(coords.shape[0]==ngrid):
      for ig in range(ngrid):
        print('HHH %.6f %.6f %.6f %.6e %.6e %.6e %.6e  '%(coords[ig,0],coords[ig,1],coords[ig,2],rho[0,0,ig],e35[0,ig],enga[0,ig],n35[0,ig]))
        pass

  # Derivative of n35 with respect to rho, using the chain rule and the derivatives of e35 and enga
  for i in range(nspin):
    r = rho[i,0]
    r = numpy.maximum(r,1e-10*numpy.ones_like(r))
    eta = (rho[i,6]**2)**0.5
    eta = numpy.maximum(eta,1e-10*numpy.ones_like(eta))
    venga_rho = venga[i,0]
    ve35_rho = ve35[i,0]

    A = enga[i] - sma0
    B = e35[i] - sma2

    # Chain rule: dn35/drho = (de35/drho * (enga - 1e-6) - (e35 - 2e-6) * dega/drho) / (enga - 1e-6)^2
    vn35[i,0] = (ve35_rho  * (enga[i] - sma0) - (e35[i] - sma2) * venga_rho) / (enga[i] - sma0)**2
    vn35[i,1] = (ve35[i,1] * (enga[i] - sma0) - (e35[i] - sma2) * venga[i,1]) / (enga[i] - sma0)**2
    vn35[i,2] = (ve35[i,2] * (enga[i] - sma0) - (e35[i] - sma2) * venga[i,2]) / (enga[i] - sma0)**2
    vn35[i,3] = (ve35[i,3] * (enga[i] - sma0) - (e35[i] - sma2) * venga[i,3]) / (enga[i] - sma0)**2
    vn35[i,4] = (ve35[i,4] * (enga[i] - sma0) - (e35[i] - sma2) * venga[i,4]) / (enga[i] - sma0)**2
    vn35[i,5] = (ve35[i,5] * (enga[i] - sma0) - (e35[i] - sma2) * venga[i,5]) / (enga[i] - sma0)**2   
    hn35[i,0] = (((he35[i,0]*A - hen[i,0]*B) * A**2) - ((ve35[i,0]*A - venga[i,0]*B) *2*A*venga[i,0])) / A**4
    hn35[i,1] = (((-hen[i,1]*B) * A**2) + (2*B*A*venga[i,1]**2)) / A**4
    hn35[i,2] = (((-hen[i,2]*B) * A**2) + (2*B*A*venga[i,2]**2)) / A**4
    hn35[i,3] = (((-hen[i,3]*B) * A**2) + (2*B*A*venga[i,3]**2)) / A**4
    hn35[i,4] = 0.0
    hn35[i,5] = (he35[i,5]) / A
    hn35[i,6] = (he35[i,6]*A - venga[i,0]*ve35[i,5])/A**2
  return(n35,vn35,hn35)

def get_n35old(rho):
  if(len(rho.shape)<3):
     raise ValueError('Not enough dimensions in R35 e35 rho ')
  nspin,nrho,ngrid = rho.shape 
  if(nrho<7):
     raise ValueError('Not enough density slots in R35 e35 rho ')
  n35  = numpy.zeros((nspin,ngrid))
  vn35 = numpy.zeros((nspin,6,ngrid))
  hn35 = numpy.zeros((nspin,7,ngrid))
  for i in range(nspin):
    r = rho[i,0]
    r = numpy.maximum(r,1e-8*numpy.ones_like(r))
    n35[i]    = rho[i,6]**2/r
    vn35[i,0] = -1.0*rho[i,6]**2/r**2
    vn35[i,5] = 2*rho[i,6]/r
    hn35[i,0] = 2*rho[i,6]**2/r**3
    hn35[i,5] = 2/r
    hn35[i,6] = -2*rho[i,6]/r**2
  return(n35,vn35,hn35)

# FB05 nondynamical correlation factor, spin-polarized terms, each spin case of
# eq 18 of M11plus paper 
def get_Fn35(rho,n35,vn35,hn35,Nmax=0.6,coords=None):
  b=5
  nspin,ngrid = n35.shape 
  nmax = Nmax*numpy.ones_like(n35[0])
  Fn35  = numpy.zeros_like(n35)
  vFn35 = numpy.zeros_like(vn35) 
  hFn35 = numpy.zeros_like(hn35)
  for i in range(nspin):
    Fn35[i] = .5*(1-erf(b*(n35[i]-nmax)))
    vFn35[i] = vn35[i]*(-b*math.pi**(-0.5)*numpy.exp(-b**2*(n35[i]-nmax)**2))
    hFn35[i,0] = -b*math.pi**(-0.5)*numpy.exp(-b**2*(n35[i]-nmax)**2) * (hn35[i,0] - 50*(n35[i]-nmax)*vn35[i,0]**2)
    hFn35[i,1] = -b*math.pi**(-0.5)*numpy.exp(-b**2*(n35[i]-nmax)**2) * (hn35[i,1] - 50*(n35[i]-nmax)*vn35[i,1]**2)
    hFn35[i,2] = -b*math.pi**(-0.5)*numpy.exp(-b**2*(n35[i]-nmax)**2) * (hn35[i,2] - 50*(n35[i]-nmax)*vn35[i,2]**2)
    hFn35[i,3] = -b*math.pi**(-0.5)*numpy.exp(-b**2*(n35[i]-nmax)**2) * (hn35[i,3] - 50*(n35[i]-nmax)*vn35[i,3]**2)
    hFn35[i,4] = -b*math.pi**(-0.5)*numpy.exp(-b**2*(n35[i]-nmax)**2) * (hn35[i,4] - 50*(n35[i]-nmax)*vn35[i,4]**2)
    hFn35[i,5] = -b*math.pi**(-0.5)*numpy.exp(-b**2*(n35[i]-nmax)**2) * (hn35[i,5] - 50*(n35[i]-nmax)*vn35[i,5]**2)
    hFn35[i,6] = -b*math.pi**(-0.5)*numpy.exp(-b**2*(n35[i]-nmax)**2) * (hn35[i,6] - 50*(n35[i]-nmax)*vn35[i,0]*vn35[i,5])

  # Debug print
  if(coords is not None):
    if(coords.shape[0]==ngrid):
      for ig in range(ngrid):
        print('NNN %.6f %.6f %.6f %.6e %.6e  '%(coords[ig,0],coords[ig,1],coords[ig,2],n35[0,ig],Fn35[0,ig]))
        pass
  return(Fn35,vFn35,hFn35)

# Assemble all cross-spin terms for the B05-type correlation 
# Input is the corresponding spin-polarized terms, except for the linear part 
def get_eB05(rho,e35,ve35,he35,Fn35,vFn35,hFn35,Sd,vSd,hSd,coords=None):
  nspin,nrho,ngrid = rho.shape 
  eB  = numpy.zeros(ngrid)
  veB = numpy.zeros((nspin,6,ngrid))
  heB = numpy.zeros((2,7,ngrid))

  ra=rho[0,0]
  ra = numpy.maximum(ra,1e-10*numpy.ones_like(ra))
  rb=rho[1,0]
  rb = numpy.maximum(rb,1e-10*numpy.ones_like(rb))

  # Initial B05-type cross-spin term 
  eb1 = e35[0]*rb/ra + e35[1]*ra/rb
  veb1 = numpy.zeros_like(ve35)
  heb1 = numpy.zeros_like(he35)
  veb1[0] = veb1[0] + ve35[0]*rb/ra # Derivs wrt e35
  veb1[1] = veb1[1] + ve35[1]*ra/rb
  veb1[0,0] = veb1[0,0] -e35[0]*rb/ra**2 + e35[1]/rb # Deriv wrt rho_a 
  veb1[1,0] = veb1[1,0] -e35[1]*ra/rb**2 + e35[0]/ra # Deriv wrt rho_b
  heb1[0,0] = heb1[0,0] + he35[0,0]*rb/ra - 2*ve35[0,0]*rb/ra**2 + 2*e35[0]*rb/ra**3
  heb1[1,0] = heb1[1,0] + he35[1,0]*ra/rb - 2*ve35[1,0]*ra/rb**2 + 2*e35[1]*ra/rb**3
  heb1[0,5] = heb1[0,5] + he35[0,5]*rb/ra
  heb1[1,5] = heb1[1,5] + he35[1,5]*ra/rb
  heb1[0,6] = heb1[0,6] + he35[0,6]*rb/ra - ve35[0,5]*rb/ra**2
  heb1[1,6] = heb1[1,6] + he35[1,6]*ra/rb - ve35[1,5]*ra/rb**2

  # Sd density scaling cross-spin term 
  S = Sd[0]*Sd[1] 
  vS = numpy.zeros_like(ve35)
  hS = numpy.zeros_like(he35)
  vS[0] = vSd[0]*Sd[1] 
  vS[1] = vSd[1]*Sd[0] 
  hS[0] = hSd[0]*Sd[1] 
  hS[1] = hSd[1]*Sd[0]

  # FB05 nondynamical correlation factor cross term 
  FB = Fn35[0]*Fn35[1]
  vFB = numpy.zeros_like(ve35)
  hFB = numpy.zeros_like(he35)
  vFB[0] = vFn35[0]*Fn35[1] 
  vFB[1] = vFn35[1]*Fn35[0] 
  hFB[0] = hFn35[0]*Fn35[1]
  hFB[1] = hFn35[1]*Fn35[0]
  hFB[0,6] = hFn35[0,6]*Fn35[1]
  hFB[1,6] = hFn35[1,6]*Fn35[0]

  # Combine the terms 
  #eB = eB + FB*eb1*S
  eB = eB + (1/2)*FB*eb1*S # fixed fac 1/2 april 9 2026 eq 17 M11plus paper 
  veB = veB + (1/2)*(vFB*eb1*S + veb1*FB*S + vS*FB*eb1)
  heB[0,0] = heB[0,0] + (1/2)*(hFB[0,0]*eb1*S + 2*vFB[0,0]*veb1[0,0]*S + 2*vFB[0,0]*eb1*vS[0,0] + FB*heb1[0,0]*S + 2*FB*veb1[0,0]*vS[0,0] + FB*eb1*hS[0,0])
  heB[0,1] = heB[0,1] + (1/2)*(hFB[0,1]*eb1*S + 2*vFB[0,1]*veb1[0,1]*S + 2*vFB[0,1]*eb1*vS[0,1] + FB*heb1[0,1]*S + 2*FB*veb1[0,1]*vS[0,1] + FB*eb1*hS[0,1])
  heB[0,2] = heB[0,2] + (1/2)*(hFB[0,2]*eb1*S + 2*vFB[0,2]*veb1[0,2]*S + 2*vFB[0,2]*eb1*vS[0,2] + FB*heb1[0,2]*S + 2*FB*veb1[0,2]*vS[0,2] + FB*eb1*hS[0,2])
  heB[0,3] = heB[0,3] + (1/2)*(hFB[0,3]*eb1*S + 2*vFB[0,3]*veb1[0,3]*S + 2*vFB[0,3]*eb1*vS[0,3] + FB*heb1[0,3]*S + 2*FB*veb1[0,3]*vS[0,3] + FB*eb1*hS[0,3])
  heB[0,4] = heB[0,4] + (1/2)*(hFB[0,4]*eb1*S + 2*vFB[0,4]*veb1[0,4]*S + 2*vFB[0,4]*eb1*vS[0,4] + FB*heb1[0,4]*S + 2*FB*veb1[0,4]*vS[0,4] + FB*eb1*hS[0,4])
  heB[0,5] = heB[0,5] + (1/2)*(hFB[0,5]*eb1*S + 2*vFB[0,5]*veb1[0,5]*S + 2*vFB[0,5]*eb1*vS[0,5] + FB*heb1[0,5]*S + 2*FB*veb1[0,5]*vS[0,5] + FB*eb1*hS[0,5])
  heB[0,6] = heB[0,6] + (1/2)*(hFB[0,6]*eb1*S + vFB[0,0]*veb1[0,5]*S + vFB[0,5]*veb1[0,0]*S + FB*heb1[0,6]*S + FB*eb1*hS[0,6] + vFB[0,0]*eb1*vS[0,5] + vFB[0,5]*eb1*vS[0,0] + FB*veb1[0,0]*vS[0,5] + FB*veb1[0,5]*vS[0,0])
  heB[1,0] = heB[1,0] + (1/2)*(hFB[1,0]*eb1*S + 2*vFB[1,0]*veb1[1,0]*S + 2*vFB[1,0]*eb1*vS[1,0] + FB*heb1[1,0]*S + 2*FB*veb1[1,0]*vS[1,0] + FB*eb1*hS[1,0])
  heB[1,1] = heB[1,1] + (1/2)*(hFB[1,1]*eb1*S + 2*vFB[1,1]*veb1[1,1]*S + 2*vFB[1,1]*eb1*vS[1,1] + FB*heb1[1,1]*S + 2*FB*veb1[1,1]*vS[1,1] + FB*eb1*hS[1,1])
  heB[1,2] = heB[1,2] + (1/2)*(hFB[1,2]*eb1*S + 2*vFB[1,2]*veb1[1,2]*S + 2*vFB[1,2]*eb1*vS[1,2] + FB*heb1[1,2]*S + 2*FB*veb1[1,2]*vS[1,2] + FB*eb1*hS[1,2])
  heB[1,3] = heB[1,3] + (1/2)*(hFB[1,3]*eb1*S + 2*vFB[1,3]*veb1[1,3]*S + 2*vFB[1,3]*eb1*vS[1,3] + FB*heb1[1,3]*S + 2*FB*veb1[1,3]*vS[1,3] + FB*eb1*hS[1,3])
  heB[1,4] = heB[1,4] + (1/2)*(hFB[1,4]*eb1*S + 2*vFB[1,4]*veb1[1,4]*S + 2*vFB[1,4]*eb1*vS[1,4] + FB*heb1[1,4]*S + 2*FB*veb1[1,4]*vS[1,4] + FB*eb1*hS[1,4])
  heB[1,5] = heB[1,5] + (1/2)*(hFB[1,5]*eb1*S + 2*vFB[1,5]*veb1[1,5]*S + 2*vFB[1,5]*eb1*vS[1,5] + FB*heb1[1,5]*S + 2*FB*veb1[1,5]*vS[1,5] + FB*eb1*hS[1,5])
  heB[1,6] = heB[1,6] + (1/2)*(hFB[1,6]*eb1*S + vFB[1,0]*veb1[1,5]*S + vFB[1,5]*veb1[1,0]*S + FB*heb1[1,6]*S + FB*eb1*hS[1,6] + vFB[1,0]*eb1*vS[1,5] + vFB[1,5]*eb1*vS[1,0] + FB*veb1[1,0]*vS[1,5] + FB*veb1[1,5]*vS[1,0])
  if(coords is not None):
    if(coords.shape[0]==ngrid):
      for ig in range(ngrid):
        print('QQQ %.6f %.6f %.6f %.6e %.6e %.6e %.6e  '%(coords[ig,0],coords[ig,1],coords[ig,2],ra[ig],e35[0,ig],FB[ig],S[ig]))
        pass

  # Sparse diagonal cross-spin second derivatives: d²eB05 / d(spin0 ingredient k) d(spin1 ingredient k)
  heB_cross_diag = numpy.zeros((6, ngrid))

  # k=0 (rho): full product-rule expansion, all three factors couple
  d2FB0 = vFn35[0,0]*vFn35[1,0]
  d2S0  = vSd[0,0]*vSd[1,0]
  d2eb1_0 = ve35[0,0]/ra + ve35[1,0]/rb - e35[0]/ra**2 - e35[1]/rb**2
  heB_cross_diag[0] = (1/2)*(
      d2FB0*eb1*S + FB*d2eb1_0*S + d2S0*FB*eb1
    + vFB[0,0]*veb1[1,0]*S + vFB[1,0]*veb1[0,0]*S
    + vFB[0,0]*eb1*vS[1,0] + vFB[1,0]*eb1*vS[0,0]
    + veb1[0,0]*vS[1,0]*FB + veb1[1,0]*vS[0,0]*FB
  )

  # k=1,2,3 (gradient components): only FB couples (S, eb1 have no gradient dependence)
  for k in (1, 2, 3):
    heB_cross_diag[k] = (1/2)*vFn35[0,k]*vFn35[1,k]*eb1*S

  # k=4 (tau): no coupling at all -- stays zero

  # k=5 (eta): FB couples, and eb1 couples through its own eta derivative (veb1)
  d2FB5 = vFn35[0,5]*vFn35[1,5]
  heB_cross_diag[5] = (1/2)*(
      d2FB5*eb1*S + S*(vFB[0,5]*veb1[1,5] + vFB[1,5]*veb1[0,5])
  )
  return(eB,veB,heB,heB_cross_diag)

# M11plus density screening S, eq 9, 12 of M11plus paper 
# Input: Spin-polarized density on grid and R35 exponent beta =1/d^2
def get_Sd(rho,beta,coords=None):
  if(len(rho.shape)<3):
     raise ValueError('Not enough dimensions in R35 Sd rho ')
  nspin,nrho,ngrid = rho.shape 
  ymax = (256./3.)**(1./3.)
  yfac = beta**(-0.5) *(4./3.*math.pi)**(1./3.)
  Sd  = numpy.zeros((nspin,ngrid))
  vSd = numpy.zeros((nspin,6,ngrid))
  hSd = numpy.zeros((nspin,7,ngrid))
  for i in range(nspin):
    r = rho[i,0]
    r = numpy.maximum(r, 1e-10*numpy.ones_like(r))
    y = yfac*r**(1./3.)
    yrho = (1./3.)*yfac*r**(-2./3.)
    s = .5*(1-erf(y-ymax))
    sy = -1.0*numpy.exp(-(y-ymax)**2)/math.pi**0.5 * yrho 
    Sd[i] = s
    vSd[i,0] = sy
    hSd[i,0] = numpy.exp(-(y-ymax)**2)/math.pi**0.5 * ((2./9.)*yfac*r**(-5./3.) + 2*(y-ymax)*yrho**2)


  # Debug print
  if(coords is not None):
    if(coords.shape[0]==ngrid):
      for ig in range(ngrid):
        print('SSS %.6f %.6f %.6f %.6e '%(coords[ig,0],coords[ig,1],coords[ig,2],Sd[0,ig]))
        pass
  return(Sd,vSd,hSd)

# M11plus screening 1-l*ELF, eq 6, 13-15, 17
# Input: Spin polarized density, gradient, tau on grid and factor l
# Output: 1-l*ELF and its derivatives 
# Why is ELF not identically 1 in one electron systems 
def get_omELF(rho,l=1,coords=None):
  ctl = 0.3*(6*math.pi**2)**(2./3.) 
  if(len(rho.shape)<3):
     raise ValueError('Not enough dimensions in R35 Sd rho ')
  nspin,nrho,ngrid = rho.shape 
  ome  = numpy.zeros((nspin,ngrid))
  vome = numpy.zeros((nspin,6,ngrid))
  home = numpy.zeros((nspin,7,ngrid))
  for i in range(nspin):
     r = rho[i,0]
     r = numpy.maximum(r,1e-6*numpy.ones_like(r))
     t = rho[i,5]
     t = numpy.maximum(t,1e-10*numpy.ones_like(t))
     tlda= ctl*r**(5./3.)
     tldarho = (5./3.)*ctl*r**(2./3.)
     tldarhorho = (10./9.)*ctl*r**(-1./3.)
     gsq = rho[i,1]**2+rho[i,2]**2+rho[i,3]**2
     (gsqx,gsqy,gsqz) = (2*rho[i,1],2*rho[i,2],2*rho[i,3])
     tw = gsq/(8*r)
     twgsq = 1/(8*r)
     twrho = -1.0*gsq/(8*r**2)
     twrhorho = (1./4.)*gsq*r**(-3)
     elf0 = 1+((t-tw)/tlda)**2
     elf0rho = 2*(t-tw)/tlda*(-twrho/tlda + -(t-tw)/tlda**2*tldarho ) 
     Q = (t-tw)/tlda
     Qrho = ((-twrho/tlda)-((t-tw)*tldarho/tlda**2))
     Qrhorho = ((2*twrho*tldarho/tlda**2)-(twrhorho/tlda)+(2*(t-tw)*tldarho**2/tlda**3)-((t-tw)*tldarhorho/tlda**2))
     elf0rhorho = 2*Q*Qrhorho + 2*Qrho**2
     elf0gsq = 2*(t-tw)/tlda**2 * (-twgsq) 
     elf0gsqgsq = 2*twgsq**2/tlda**2
     elf0tau = 2*(t-tw)/tlda**2 
     elf0tautau = 2/tlda**2
     elf = 1/elf0
     elfrho = -1/elf0**2 * elf0rho 
     elfrhorho = 2*elf0rho**2/elf0**3 - elf0rhorho/elf0**2
     elfgsq = -1/elf0**2 * elf0gsq 
     elfgsqgsq = (2*elf0gsq**2/elf0**3) - (elf0gsqgsq/elf0**2)

     elftau = -1/elf0**2 * elf0tau 
     elftautau = 2*elf0tau**2/elf0**3 - elf0tautau/elf0**2
     # Debug print
     if(coords is not None):
       if(coords.shape[0]==ngrid):
         for ig in range(ngrid):
           print('EEE %.6f %.6f %.6f  %.6e %.6e  '%(coords[ig,0],coords[ig,1],coords[ig,2],rho[i,0,ig],elf[ig]))

     ome[i]    = 1-l*elf
     vome[i,0] = -l*elfrho 
     vome[i,1] = -l*elfgsq*gsqx
     vome[i,2] = -l*elfgsq*gsqy
     vome[i,3] = -l*elfgsq*gsqz
     vome[i,4] = -l*elftau
     home[i,0] = -l*elfrhorho
     home[i,1] = -l*(2*elfgsq + elfgsqgsq*gsqx**2)
     home[i,2] = -l*(2*elfgsq + elfgsqgsq*gsqy**2)
     home[i,3] = -l*(2*elfgsq + elfgsqgsq*gsqz**2)
     home[i,4] = -l*elftautau
     home[i,5] = 0
     home[i,6] = 0


  return(ome,vome,home)

# M11plus NGA, eq 8-11
def get_enga(rho,beta):
  a01 = (4*math.pi/3)**(2./3.)
  a11 = 4.869
  b=[[1,1.3493,0],[0.893686,3.642,0],[0.889355,0,0.06202]]
  cl = -(3/4)*(6/math.pi)**(1./3.)
  y2fac = beta**(-1) *(4./3.*math.pi)**(2./3.)
  nspin,nrho,ngrid = rho.shape 
  en  = numpy.zeros((nspin,ngrid))
  ven = numpy.zeros((nspin,6,ngrid))
  hen = numpy.zeros((nspin,7,ngrid))
  nspin,nrho,ngrid = rho.shape 
  for i in range(nspin):
    r = rho[i,0]
    r = numpy.maximum(r,1e-10*numpy.ones_like(r))
    el = cl*r**(4./3.)
    elrho = (4./3.)*cl*r**(1./3.)
    elrhorho = (4./9.)*cl*r**(-2./3.)
    gsq = rho[i,1]**2+rho[i,2]**2+rho[i,3]**2
    gsq[gsq<1e-12]=1e-12
    (gsqx,gsqy,gsqz) = (2*rho[i,1],2*rho[i,2],2*rho[i,3])
    x32 = gsq**(3./4.)/r**2 
    x32gsq = 0.75*x32/gsq
    x32gsqgsq = -0.1875*x32/gsq**2
    x32rho = -2*x32/r
    x32rhorho = 6*x32/r**2
    x32gsqrho = 0.75*x32rho/gsq
    y2 = y2fac*r**(2./3.)
    y2rho = (2./3.)*y2fac*r**(-1./3.)
    y2rhorho = (-2./9.)*y2fac*r**(-4./3.)
    y2gsq = 0
    y2gsqgsq = 0

    Fnum = a01*y2 + a11*x32*y2
    Fnumrho = a01*y2rho + a11*(x32rho*y2+x32*y2rho)
    Fnumrhorho = a01*y2rhorho + a11*(x32rhorho*y2 + 2*x32rho*y2rho + x32*y2rhorho)
    Fnumgsq = a11*x32gsq*y2
    Fnumgsqgsq = a11*y2*x32gsqgsq
    Fnumgsqrho = a11*(x32gsq*y2rho + y2*x32gsqrho)
    (Fden,Fdenrho,Fdenrhorho,Fdengsq,Fdengsqgsq,Fdengsqrho) = (0.0000000000000000000001,0,0,0,0,0)
    for ii in range(3):
      for jj in range(3):
        bb = b[jj][ii]
        Fden = Fden+ bb * x32**ii * y2**jj 
        if(ii>0):
          Fdenrho = Fdenrho + bb*ii*x32**(ii-1)*x32rho *y2**jj
          Fdengsq = Fdengsq + bb*ii*x32**(ii-1)*x32gsq *y2**jj
          Fdenrhorho = Fdenrhorho + bb*ii*((ii-1)*x32**(ii-2)*x32rho*y2**jj*x32rho + x32**(ii-1)*jj*y2**(jj-1)*y2rho*x32rho + x32**(ii-1)*y2**jj*x32rhorho)
          Fdengsqgsq = Fdengsqgsq + bb*ii*((ii-1)*x32**(ii-2)*x32gsq**2*y2**jj + x32**(ii-1)*x32gsqgsq*y2**jj)
          Fdengsqrho = Fdengsqrho + bb*ii*((ii-1)*x32**(ii-2)*x32rho*x32gsq*y2**jj + x32**(ii-1)*x32gsqrho*y2**jj + x32**(ii-1)*x32gsq*jj*y2**(jj-1)*y2rho)
        if(jj>0):
          Fdenrho = Fdenrho + bb*x32**(ii)*jj*y2**(jj-1)*y2rho
          Fdenrhorho = Fdenrhorho + bb*jj*(ii*x32**(ii-1)*x32rho*y2**(jj-1)*y2rho + x32**ii*(jj-1)*y2**(jj-2)*y2rho**2 + x32**ii*y2**(jj-1)*y2rhorho)

  
    F = Fnum/Fden 
    Frho = Fnumrho/Fden -Fnum*Fdenrho/Fden**2
    Frhorho = (Fnumrhorho/Fden) - (2*Fnumrho*Fdenrho/Fden**2) - (Fnum*Fdenrhorho/Fden**2) + (2*Fdenrho**2*Fnum/Fden**3)
    Fgsq = Fnumgsq/Fden -(Fnum/Fden**2)*Fdengsq
    Fgsqgsq = (Fnumgsqgsq/Fden) - (2*Fnumgsq*Fdengsq/Fden**2) - (Fnum*Fdengsqgsq/Fden**2) + (2*Fnum*Fdengsq**2/Fden**3)
    Fgsqrho = (Fnumgsqrho/Fden) - (Fnumgsq*Fdenrho/Fden**2) - (Fnum*Fdengsqrho/Fden**2) - (Fdengsq*Fnumrho/Fden**2) + (2*Fdenrho*Fnum*Fdengsq/Fden**3)
    

    en[i] = F*el
    ven[i,0] = F*elrho + Frho*el 
    ven[i,1] = Fgsq*el*gsqx
    ven[i,2] = Fgsq*el*gsqy
    ven[i,3] = Fgsq*el*gsqz
    hen[i,0] = F*elrhorho + 2*Frho*elrho + Frhorho*el
    hen[i,1] = el*(2*Fgsq + gsqx**2*Fgsqgsq)
    hen[i,2] = el*(2*Fgsq + gsqy**2*Fgsqgsq)
    hen[i,3] = el*(2*Fgsq + gsqz**2*Fgsqgsq)
    #for ig in range(ngrid):
    # print('FFF %.6e %.6e %.6e %.6e %.6e %.6e %.6e %.6e '%(rho[i,0,ig],x32[ig],y2[ig],Fnum[ig],Fden[ig],Frho[ig],Fgsq[ig],en[i,ig]))
  return(en,ven,hen) 

# Return a copy of input molecule m with stretched AOs
def stretchAOs(m,beta):
  #print('Calling stretchAOs')
  if m.cart:
     raise ValueError('Cartesian AOs not implemented with stretchAOs')
  if not m._built:
        warnings.warn(m, 'Warning: stretchAOs object %s not initialized. Initializing %s',m,m)
        m.build()
  m2 = m.copy() 
  m2.build()

  # Modify _env using the info in _bas . Note that this only works for
  # spherical Gaussians, not Cartesian Gaussians! 
  # _bas[ishell] is for each shell (atom, angmo, nprim, ncenter, kappa, exponent_ptr, coeff_ptr)
  # _bas[ishell,5] points to the start of the nprim locations in _env containing the exponents of this shell 
  # _bas[ishell,6] points to the start of the nprim locations in _env containing the contraction coeffs of this shell 
  # April 2026 need to fix for the case where a shell has multiple contraction coeffs 
  nshell = (m2._bas.shape)[0]
  _oldenv = m._env.copy()
  if(m.verbose>3):
    print('Here is basis _bas \n',m2._bas)
  for ishell in range(nshell):
    lshell = m2._bas[ishell,1]
    nprim = m2._bas[ishell,2]
    ncon  = m2._bas[ishell,3]
    expstart = m2._bas[ishell,5]
    constart = m2._bas[ishell,6]
  
    # Rescale the exponents and contraction coefficients for each shell
    # This version only works if each primitive is only on one contracted shell! 
    if(ncon>1):
       raise ValueError('Unfortunately stretchAOs requires only one contracted shell per primitive')
    for iexp in range(nprim):
      astart = _oldenv[expstart+iexp]
      cstart = _oldenv[constart+iexp]
      aend = astart*beta/(astart+beta) # Stretched exponent 
      cend = cstart*(2*math.pi*beta)**0.75/(astart+beta)**1.5  # Renormalization 
      cend = cend*(beta/(astart+beta))**lshell # Shell dependence 
      m2._env[expstart+iexp] = aend 
      m2._env[constart+iexp] = cend 

#    icon =-1 
#    for iexp in range(nprim):
#      astart = _oldenv[expstart+iexp]
#      aend = astart*beta/(astart+beta) # Stretched exponent 
#      m2._env[expstart+iexp] = aend 
#      for ic in range(ncon):
#        icon=icon+1
#        cstart = _oldenv[constart+icon]
#        # fix 4/8/2026 cend = cstart*(2*math.pi*beta)**0.75/(astart+beta)**1.5  # Renormalization 
#        cend = cstart*(2*math.pi)**0.75/(astart+beta)**0.75  # Renormalization 
#        cend = cend*(beta/(astart+beta))**lshell # Shell dependence 
#        m2._env[constart+icon] = cend 
  return(m2) 


def r35c(ni,rhoin,spin,exc,vxc,fxc,r35beta,weight=None,coords=None,verbose=None):
  # Add M11po R35 correlation terms to exc 
  #print('R35c has coords ',coords)

  # TEST do nothing 
  #return(exc,vxc) 

  # Pass the integration grid weights to return the terms in the linear fit.
  # We will print these out after all integration grid batches are done. 
  if((weight is not None) and (not hasattr(ni,'elhs'))):
    ni.elhs=numpy.zeros(5)
    ni.eb05s=numpy.zeros(5)

  # Unpack the parameters 
  ngrid=rhoin.shape[-1]

  # Defaults 
  beta = 0.2
  Nmax = 0.6 
  cs= [-0.170265960,0.326104631,0,0.173830277,-0.337808383]
  ds= [0,-0.002379857,2.026450260,-0.94302359,-4.195668115]
  if(isinstance(r35beta,list)):
    lp = len(r35beta)
    beta = r35beta[0]
    if(lp>1): 
      Nmax = r35beta[1]
    if(lp>7): 
      cs= r35beta[2:7]
    if(lp>8): 
      ds= r35beta[7:12]
 
  # Spin-polarized input densities 
  if(spin<1):
    rhoa = rhoin/2
    rhob = rhoin/2
    rho = numpy.array((rhoa,rhob))
  else:
    rhoa = rhoin[0]
    rhob = rhoin[1]
    rho = rhoin 

  # Print marker for new SCF cycle
  #print('\n\n\n new scf cycle\n')

  # Compute pieces of the XC functional 
  e35,ve35,he35 = get_e35(rho,beta,coords=None)
  n35,vn35, hn35 = get_n35(rho, beta,coords=None)
  Fn35,vFn35,hFn35 = get_Fn35(rho,n35,vn35,hn35,Nmax=Nmax,coords=None)
  Sd,vSd,hSd = get_Sd(rho,beta,coords=None)
  eB05,veB05,heB05,heB05_cross_diag = get_eB05(rho,e35,ve35,he35,Fn35,vFn35,hFn35,Sd,vSd,hSd,coords=None)
  enga,venga,hen = get_enga(rho,beta)
  omelf,vomelf,homelf = get_omELF(rho,l=1,coords=None)
  om2elf,vom2elf,hom2elf = get_omELF(rho,l=2,coords=None)

  # Compute gradient magnitude and eta35 for debugging
  gsq_a = rho[0,1]**2 + rho[0,2]**2 + rho[0,3]**2
  eta35_a = rho[0,6]  # rung-3.5 density ingredient

  # Linear fit power series, local-hybrid-like term (eq. 6)
  exclh  = numpy.zeros_like(e35)
  vexclh  = numpy.zeros_like(ve35)
  hexclh = numpy.zeros_like(he35)
  vexclh1 = numpy.zeros_like(e35)
  efit0 = (enga-e35)*Sd # eq 6 left half of the M11plus paper, without the 1-l*ELF factor
  for s in range(2):
    vefit0 = (enga[s]-e35[s])*vSd[s] + Sd[s]*(venga[s]-ve35[s])
    hefit0 = numpy.zeros_like(he35[s])
    hefit0[0] = (enga[s]-e35[s])*hSd[s,0] + 2*vSd[s,0]*(venga[s,0]-ve35[s,0]) + Sd[s]*(hen[s,0]-he35[s,0])
    hefit0[1:6] = Sd[s]*(hen[s,1:6]-he35[s,1:6])
    hefit0[6] = Sd[s]*(hen[s,6]-he35[s,6]) + vSd[s,0]*(venga[s,5]-ve35[s,5])
    for i in range(5):
      ometerm = cs[i]*numpy.ones_like(e35[s])
      vometerm = numpy.zeros_like(ve35[s])
      hometerm = numpy.zeros_like(he35[s])
      if(i==1):
        ometerm  =             cs[i]*omelf[s]
        vometerm = vomelf[s] * cs[i]*i
        hometerm = homelf[s]*cs[i]*i
      if(i>1):
        ometerm  =             cs[i]*omelf[s]**i
        vometerm = vomelf[s] * cs[i]*i*omelf[s]**(i-1)
        hometerm[0:6] = cs[i]*i*((i-1)*omelf[s]**(i-2)*vomelf[s]**2 + omelf[s]**(i-1)*homelf[s,0:6])
        hometerm[6] = cs[i]*i*(omelf[s]**(i-1)*homelf[s,6] + (i-1)*omelf[s]**(i-2)*vomelf[s,0]*vomelf[s,5])
      if(weight is not None):
        ni.elhs[i]=ni.elhs[i]+ numpy.dot(weight,efit0[s]*omelf[s]**i)
      exclh[s] = exclh[s] + ometerm*efit0[s]
      vexclh[s] = vexclh[s] + vometerm*efit0[s]
      hexclh[s,0:6] = hexclh[s,0:6] + hometerm[0:6]*efit0[s] + hefit0[0:6]*ometerm + 2*vefit0*vometerm
      hexclh[s,6] = hexclh[s,6] + hefit0[6]*ometerm + hometerm[6]*efit0[s] + vometerm[0]*vefit0[5] + vometerm[5]*vefit0[0]
      vexclh1[s] = vexclh1[s] + ometerm 
    vexclh[s] = vexclh[s] + (venga[s]-ve35[s])*Sd[s]*vexclh1[s]
    vexclh[s] = vexclh[s] + vSd[s]*(enga[s]-e35[s])*vexclh1[s]

  # Linear fit power series, B05-like term (eq. 17)
  excB05  = numpy.zeros_like(eB05)
  vexcB05  = numpy.zeros_like(veB05)
  hexcB05 = numpy.zeros_like(heB05)
  vexcB051 = numpy.zeros_like(eB05)
  hexcB05_cross_diag = numpy.zeros((6,ngrid))
  for i in range(5):
    om2eterm = ds[i]*numpy.ones_like(eB05)
    vom2eterm = numpy.zeros_like(ve35)
    hom2eterm = numpy.zeros_like(heB05)
    if(i>0):
      om2eterm = numpy.zeros_like(eB05)
      for s in range(2):
        om2eterm  = om2eterm +   ds[i]*om2elf[s]**i
        vom2eterm[s] = vom2elf[s] * ds[i]*i*om2elf[s]**(i-1)
        hom2eterm[s,0:6] = ds[i]*i*(hom2elf[s,0:6]*om2elf[s]**(i-1) + (i-1)*om2elf[s]**(i-2)*vom2elf[s]**2)
        hom2eterm[s,6] = ds[i]*i*(hom2elf[s,6]*om2elf[s]**(i-1) + (i-1)*om2elf[s]**(i-2)*vom2elf[s][0]*vom2elf[s][5])
        if(weight is not None):
          ni.eb05s[i]=ni.eb05s[i]+ numpy.dot(weight,eB05*om2elf[s]**i)
    else:
      if(weight is not None): 
        ni.eb05s[i]=ni.eb05s[i]+ numpy.dot(weight,eB05)
    excB05   = excB05   + om2eterm*eB05
    vexcB051 = vexcB051 + om2eterm 
    for s in range(2):
      vexcB05[s] = vexcB05[s] + vom2eterm[s]*eB05
      hexcB05[s,0:6] = hexcB05[s,0:6] + om2eterm*heB05[s,0:6] + 2*veB05[s]*vom2eterm[s] + eB05*hom2eterm[s,0:6]
      hexcB05[s,6] = hexcB05[s,6] + om2eterm*heB05[s,6] + eB05*hom2eterm[s,6] + vom2eterm[s,0]*veB05[s,5] + vom2eterm[s,5]*veB05[s,0]
    hexcB05_cross_diag += om2eterm*heB05_cross_diag + vom2eterm[0]*veB05[1] + vom2eterm[1]*veB05[0]
  vexcB05 = vexcB05 + veB05*vexcB051

  # Assemble the results with proper spin polarization. We compute the energy
  # density and return the energy density per particle 
  rho_tot = numpy.maximum(rhoa[0]+rhob[0], 1e-10*numpy.ones_like(rhoa[0]))
  exc = exc + (exclh[0] + exclh[1] + excB05)/(rho_tot)

  if(spin<1):
    vxc = vxc + vexclh[0] + vexcB05[0]
    if fxc is not None:
      htot0 = hexclh[0] + hexcB05[0]
      for k in range(6):
        fxc[k,k,:] = fxc[k,k,:] + htot0[k]
      fxc[0,5,:] = fxc[0,5,:] + htot0[6]  # rhoeta cross term
      fxc[5,0,:] = fxc[5,0,:] + htot0[6]  # rhoeta mirrored
  else:
    vxc[0] = vxc[0] + vexclh[0] + vexcB05[0]
    vxc[1] = vxc[1] + vexclh[1] + vexcB05[1]
    if fxc is not None:
      htot0 = hexclh[0] + hexcB05[0]
      htot1 = hexclh[1] + hexcB05[1]
      for k in range(6):
        fxc[0,k,0,k,:] = fxc[0,k,0,k,:] + htot0[k]
        fxc[1,k,1,k,:] = fxc[1,k,1,k,:] + htot1[k]
      fxc[0,0,0,5,:] = fxc[0,0,0,5,:] + htot0[6]
      fxc[0,5,0,0,:] = fxc[0,5,0,0,:] + htot0[6]
      fxc[1,0,1,5,:] = fxc[1,0,1,5,:] + htot1[6]
      fxc[1,5,1,0,:] = fxc[1,5,1,0,:] + htot1[6]
      for k in range(6):
        fxc[0,k,1,k,:] = fxc[0,k,1,k,:] + hexcB05_cross_diag[k]
        fxc[1,k,0,k,:] = fxc[1,k,0,k,:] + hexcB05_cross_diag[k]

  # Print: rho e35 enga Sd 
  #nspin,nrho,ngrid = rho.shape 
  #for ig in range(ngrid):
  #  print('GGG %.6f %.6f %.6f %.6e %.6e %.6e %.6e %.6e  '%(coords[ig,0],coords[ig,1],coords[ig,2],rho[0,0,ig],e35[0,ig],enga[0,ig],Sd[0,ig],exclh[0,ig]))
  #  pass
  return(exc,vxc,fxc)

