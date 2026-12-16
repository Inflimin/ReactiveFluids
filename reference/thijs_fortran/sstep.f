      Function Sstep(X)
      Implicit None

C     The Usual Step Function To Make A Smooth Transition
C     Between (0,0) And (1,1)
      
      Double Precision X,Sstep

      If(X.Le.0.0d0) Then
         Sstep = 0.0d0
      Elseif (X.Ge.1.0d0) Then
         Sstep = 1.0d0
      Else
         Sstep = (X**3) * (10.0d0 - 15.0d0*X + 6.0d0*X*X)
      Endif
         
      Return
      End
      
