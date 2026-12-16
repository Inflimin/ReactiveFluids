C     Reference driver (ReactiveFluids): evaluates Thijs's unmodified
C     Patchpotential for every line of stdin, nine numbers per line:
C       Rij(1:3) Xni(1:3) Xnj(1:3)     (Rij = r_j - r_i)
C     and prints U with 17 significant digits. Ecut is set exactly as in
C     mc.f (Rcut = 2.5); pairs at R >= Rcut get 0, as epart.f skips them.
      Program PairEval
      Implicit None
      Include 'potential.inc'
      Double Precision Patchpotential, Rij(3), Xni(3), Xnj(3)
      Double Precision Rcut, Rcutsq, R2
      Integer Ios
      Parameter (Rcut = 2.5d0)

      Rcutsq = Rcut**2
      Ecut   = Rcutsq**3
      Ecut   = 1.0d0/Ecut
      Ecut   = 4.0d0*Ecut*(Ecut-1.0d0)
      Llj    = .False.

 10   Read(5,*,Iostat=Ios) Rij, Xni, Xnj
      If (Ios .Ne. 0) Stop
      R2 = Rij(1)**2 + Rij(2)**2 + Rij(3)**2
      If (R2 .Lt. Rcutsq) Then
         Write(6,'(ES25.17)') Patchpotential(Rij, Xni, Xnj)
      Else
         Write(6,'(ES25.17)') 0.0d0
      Endif
      Goto 10
      End
