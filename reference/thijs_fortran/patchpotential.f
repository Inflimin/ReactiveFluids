      Double Precision Function Patchpotential(Rij, Xni, Xnj)
      Implicit None

      Include 'potential.inc'

      Double Precision Rij(3), Xni(3), Xnj(3)
      Double Precision Sstep

C     Modified patchy LJ pair potential (single-bond, no trimers):
C       B(r) = 1 (removed)
C       Ub(r) is a C2-continuous double-well potential (k_h = 0):
C         r <= r_b     : LJ(Sigb, Epsb), minimum at r_b = 2**(1/6)*Sigb
C         r_b < r <= rh: quintic Hermite S-curve to barrier Uh at r_h
C         r_h < r < r_0: quintic Hermite S-curve from Uh to U0(r_0)
C         r >= r_0     : truncated and shifted LJ(Sig0, Eps0) at Rcut
C
C     Single-bond patch angles: Tmax = 27.0d0, Dth = 3.0d0
C       theta_in = 24 deg, theta_out = 30 deg -> guarantees no trimers
C     Example parameters below: k_B*T = 1.0, w_1 = -3.0, dW = 7.0
C       Sigb = 0.534539d0 corresponds to r_b = 0.60d0
C     Rh   = 0.85d0 (midway between r_b = 0.60 and r_0 = 1.1225)
c
c     NB the value of Rcut=2.5 is hard-coded in here!!!

      Double Precision Sig0, Eps0, Sigb, Epsb, Rh, Uh
      Double Precision Tmax, Dth, Pi
      Parameter (Sig0 = 1.0d0      , Eps0 = 1.0d0 )
      Parameter (Sigb = 0.534539d0 , Epsb = 9.2444d0)
      Parameter (Rh   = 0.85d0     , Uh   = -0.0900d0)
      Parameter (Tmax = 27.0d0     , Dth  = 3.0d0)
      Parameter (Pi   = 3.14159265358979d0)
C
      Double Precision R, R0, Rb, Ci, Cj, Cin, Cout
      Double Precision Sr6, U0, Ub, Gi, Gj
      Double Precision Ubmin, U0min, Du1, Du2, Dl1, Dl2, Kb, K0
      Double Precision Alpha1, Alpha2, X, Omx, Fs
C
C     --- Distance ---
      R = Dsqrt(Rij(1)**2 + Rij(2)**2 + Rij(3)**2)
C
C     --- Ordinary truncated and shifted Lennard-Jones ---
      Sr6    = (Sig0/R)**6
      U0     = 4.0d0*Eps0*(Sr6*Sr6 - Sr6) - Ecut
      R0     = 2.0d0**(1.0d0/6.0d0) * Sig0
C
C     --- Beyond r_0 (or pure LJ mode), Ub(r) = U0(r) identically ---
      If (Llj .Or. (R .Ge. R0)) Then
         Patchpotential = U0
         Return
      Endif
C
C     --- Double-well bond potential Ub(r) with k_h = 0 ---
      
      Rb = 2.0d0**(1.0d0/6.0d0) * Sigb
      
      If (R .Le. Rb) Then
         Sr6 = (Sigb/R)**6
         Ub  = 4.0d0*Epsb*(Sr6*Sr6 - Sr6)
      Elseif (R .Le. Rh) Then
         Ubmin  = -Epsb
         Du1    = Uh - Ubmin
         Dl1    = Rh - Rb
         Kb     = 72.0d0*Epsb/(Rb*Rb)
         Alpha1 = Kb*Dl1*Dl1/Du1
         X      = (R - Rb)/Dl1
         Omx    = 1.0d0 - X
         Fs     = Sstep(X) + 0.5d0*Alpha1*X*X*Omx*Omx*Omx
         Ub     = Ubmin + Du1*Fs
      Else
         U0min  = -Eps0 - Ecut
         Du2    = Uh - U0min
         Dl2    = R0 - Rh
         K0     = 72.0d0*Eps0/(R0*R0)
         Alpha2 = K0*Dl2*Dl2/Du2
         X      = (R0 - R)/Dl2
         Omx    = 1.0d0 - X
         Fs     = Sstep(X) + 0.5d0*Alpha2*X*X*Omx*Omx*Omx
         Ub     = U0min + Du2*Fs
      Endif
C
C     --- Patch Angles: Cos Ti = Ni.Rhat, Cos Tj = -Nj.Rhat ---
      Ci =  (Xni(1)*Rij(1) + Xni(2)*Rij(2) + Xni(3)*Rij(3)) / R
      Cj = -(Xnj(1)*Rij(1) + Xnj(2)*Rij(2) + Xnj(3)*Rij(3)) / R
C
C     --- Patch Factors G ---
      Cin  = Dcos((Tmax - Dth)*Pi/180.0d0)
      Cout = Dcos((Tmax + Dth)*Pi/180.0d0)
      Gi   = Sstep((Ci - Cout)/(Cin - Cout))
      Gj   = Sstep((Cj - Cout)/(Cin - Cout))
C
C     --- Total (with B(r) = 1) ---
      Patchpotential = U0 + Gi*Gj*(Ub - U0)
C
      Return
      End
