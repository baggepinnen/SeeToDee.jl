# Partially linear dynamics

In many models, the state enters nonlinearly only through a few linear combinations ``z = V^T x``,
```math
\dot x = A x + c(u, p, t) + B φ(V^T x, u, p, t)
```
Examples are friction forces that depend on relative velocities, nonlinear springs, and actuators with saturation. The integrators [`SeeToDee.ExponentialEuler`](@ref) and [`SeeToDee.StrangSplitting`](@ref) preserve this structure, the discrete-time dynamics have the form
```math
x^+ = \bar A x + \bar c + \bar B \, d(\bar V^T x)
```
where ``\bar V`` has the same number of columns as ``V``. The coefficients are returned by [`SeeToDee.partially_linear_form`](@ref).

This is useful in algorithms where the computational cost, or the accuracy, depends on the dimension of the nonlinear part, e.g., state estimators based on the unscented transform.

| Method | Order | ``\bar V^T`` |
|--------|-------|-----------|
| [`SeeToDee.ExponentialEuler`](@ref) | 1 | ``V^T`` |
| [`SeeToDee.StrangSplitting`](@ref) | 2 | ``V^T \exp(A T_s/2)`` |

[`SeeToDee.ForwardEuler`](@ref) also preserves the structure, with ``\bar V = V``. Methods with several stages, such as [`SeeToDee.Rk4`](@ref) and [`SeeToDee.ETDRK4`](@ref), do not in general: each stage evaluates ``φ`` for a different linear combination of the state variables, and the nonlinear part thus depends on more than ``V^T x``. The same applies if several steps are taken per sample interval, e.g., using [`SeeToDee.SuperSampler`](@ref).

## Example
Two masses connected by a nonlinear spring, where one of the masses is subject to friction. The state consists of the two positions and the two velocities, and the nonlinear forces depend on the relative position and on one velocity.

```@example partially_linear
using SeeToDee, StaticArrays, LinearAlgebra

A = SA[0.0 0 1 0; 0 0 0 1; -2 2 -0.1 0; 2 -2 0 -0.1]
B = SA[0.0 0; 0 0; -1 0; 1 -1]
V = SA[1.0 0; -1 0; 0 0; 0 1]
φ(z, u, p, t) = SA[5z[1]^3, tanh(10z[2])]
c(u, p, t) = SA[0, 0, u[1], 0]
Ts = 0.05

integ = SeeToDee.StrangSplitting(φ, A, B, V, Ts; c)

x = SA[0.5, 0.0, 0.0, 0.2]
u = SA[1.0]
integ(x, u, nothing, 0.0)
```

We compare the error to that of the other methods, using a reference computed with a small step size.
```@example partially_linear
dynamics(x, u, p, t) = A*x + c(u, p, t) + B*φ(V'x, u, p, t)
reference = SeeToDee.Rk4(dynamics, Ts; supersample = 1000)(x, u, nothing, 0.0)
map((
    ForwardEuler     = SeeToDee.ForwardEuler(dynamics, Ts),
    ExponentialEuler = SeeToDee.ExponentialEuler(φ, A, B, V, Ts; c),
    Heun             = SeeToDee.Heun(dynamics, Ts),
    StrangSplitting  = integ,
)) do method
    norm(method(x, u, nothing, 0.0) - reference)
end
```

The coefficients of the discrete-time dynamics reproduce the result of the integrator
```@example partially_linear
F = SeeToDee.partially_linear_form(integ, u, nothing, 0.0)
F.A*x + F.c + F.B*F.d(F.V'x) ≈ integ(x, u, nothing, 0.0)
```

## Matrices that depend on inputs and parameters
The matrices may be given as functions of `(u, p, t)`. The matrix exponential is then computed in each call, without allocations if the functions return static matrices. If the matrices depend only on parameters that are constant during a simulation, it is more efficient to evaluate them before the integrator is created.

Differentiation with ForwardDiff with respect to parameters in ``A`` requires no additional packages if ``A`` is an `SMatrix`. For other matrix types, it requires a method of the matrix exponential for dual numbers, which is not part of this package. It can be defined using ExponentialUtilities.jl
```julia
import LinearAlgebra, ForwardDiff, ExponentialUtilities
LinearAlgebra.exp!(A::AbstractMatrix{<:ForwardDiff.Dual}) = ExponentialUtilities.exponential!(A)
```
or by enabling the forward rule for `exp` in ChainRules.jl with ForwardDiffChainRules.jl.

## Matrices with a finite number of values
If the matrices take a finite number of different values, e.g., a time constant that depends on an on/off signal, the matrix exponentials can be computed once for each value when the integrator is created. Provide a tuple with one matrix per mode, and a function `mode(u, p, t)` that returns the index of the active mode:
```@example partially_linear
A_damped = A - Diagonal(SA[0, 0, 1.0, 1.0])
mode(u, p, t) = u[2] > 0.5 ? 2 : 1 # The second input activates the damper
integ_modes = SeeToDee.StrangSplitting(φ, (A, A_damped), B, V, Ts; c, mode)
integ_function = SeeToDee.StrangSplitting(φ, (u, p, t) -> (A, A_damped)[mode(u, p, t)], B, V, Ts; c)
u_damped = SA[1.0, 1.0]
integ_modes(x, u_damped, nothing, 0.0) ≈ integ_function(x, u_damped, nothing, 0.0)
```
Any of the arguments `A`, `B`, `V`, `Bw` and `W` can be a tuple, and the arguments that are not tuples are common to all modes. The functions `φ` and `c` are common to all modes and receive `u, p, t`, a dependence on the mode is included in these functions. [`SeeToDee.partially_linear_form`](@ref) returns the coefficients of the active mode.

All matrices in a tuple must have the same size. The directions ``V`` may thus be different in each mode, but their number is constant. If a mode has fewer nonlinear directions than the others, use the columns of ``V`` from another mode for the remaining directions, and let ``φ`` be independent of the corresponding elements of ``z`` in this mode. Columns of ``V`` that are zero or linearly dependent are accepted by the integrators, but not by algorithms that require linearly independent directions, such as state estimators that distribute sigma points along the directions.

As for matrices given as functions, the mode is evaluated at the beginning of the sample interval by [`SeeToDee.ExponentialEuler`](@ref) and at its center by [`SeeToDee.StrangSplitting`](@ref), and is constant during the interval. Use a [`SeeToDee.SwitchingIntegrator`](@ref) to select between integrators based on the state ``x``; it does not have a partially linear form.
