## Integrators for partially linear dynamics ===================================

abstract type AbstractPartiallyLinearIntegrator <: AbstractIntegrator end

# ẋ = A x + c(u, p, t) + Bw w + B φ(V'x + W'w, u, p, t), the matrices may be functions of (u, p, t)
struct PartiallyLinearODE{F,AT,BT,VT,CT,BWT,WT}
    φ::F
    A::AT
    B::BT
    V::VT
    c::CT
    Bw::BWT
    W::WT
end

function PartiallyLinearODE(φ, A, B, V; c = nothing, Bw = nothing, W = nothing)
    model = PartiallyLinearODE(φ, map(_float_matrix, (A, B, V))..., c, map(_float_matrix, (Bw, W))...)
    _is_constant(model) && _check_sizes(model.A, model.B, model.V, model.Bw, model.W)
    model
end

# Floating-point matrix. The product of an adjoint vector and a vector is a number and not a vector
_float_matrix(M) = M
_float_matrix(M::AbstractMatrix) = float.(M)
_float_matrix(M::Union{Adjoint{<:Any,<:AbstractVector}, Transpose{<:Any,<:AbstractVector}}) = float.(collect(M))
_float_matrix(M::Union{Adjoint{<:Any,<:StaticVector{N}}, Transpose{<:Any,<:StaticVector{N}}}) where N = float.(SMatrix{1,N}(M))

_is_constant(M) = M isa Union{Nothing, AbstractMatrix}
_is_constant(m::PartiallyLinearODE) = _is_constant(m.A) && _is_constant(m.B) && _is_constant(m.V) && _is_constant(m.Bw) && _is_constant(m.W)

_evaluate(M::Union{Nothing, AbstractArray}, u, p, t) = M
_evaluate(M, u, p, t) = _float_matrix(M(u, p, t))

function _check_sizes(A, B, V, Bw, W)
    nx = size(A, 1)
    size(A, 2) == nx || throw(ArgumentError("A must be a square matrix, got size $(size(A))."))
    size(B, 1) == nx || throw(ArgumentError("B must have $nx rows, got size $(size(B))."))
    size(V, 1) == nx || throw(ArgumentError("V must have $nx rows, got size $(size(V))."))
    Bw === nothing || size(Bw, 1) == nx || throw(ArgumentError("Bw must have $nx rows, got size $(size(Bw))."))
    W === nothing || size(W, 2) == size(V, 2) || throw(ArgumentError("W must have $(size(V, 2)) columns, got size $(size(W))."))
    Bw === nothing || W === nothing || size(Bw, 2) == size(W, 1) || throw(ArgumentError("The number of columns of Bw and the number of rows of W must be equal, got sizes $(size(Bw)) and $(size(W))."))
    nothing
end

# exp(A*h) and the integral of exp(A*s) from 0 to h, by scaling, truncated Taylor series and doubling
# Supports static arrays and numeric types for which no matrix exponential is available, e.g., ForwardDiff.Dual
# P = exp(A*h) - I is used in the doubling, since the contribution of slow modes to exp(A*h) is lost in the rounding errors if
# the scaling is determined by modes that are much faster
function _exp_and_integral(A::AbstractMatrix, h)
    Ah = A * h
    n = maximum(sum(abs, Ah; dims = 1))
    isfinite(n) || throw(ArgumentError("The matrix A*h has elements that are not finite."))
    doublings = 0
    while n > 1/2
        n /= 2
        Ah = Ah / 2
        h = h / 2
        doublings += 1
    end
    term = one(Ah)
    S = term
    tol = eps(float(typeof(ForwardDiff.value(n))))
    bound = one(tol)
    k = 1
    while bound > tol / 100
        term = term * Ah / (k + 1)
        S = S + term
        bound /= 2(k + 1)
        k += 1
    end
    G = S * h
    P = Ah * S
    for _ in 1:doublings
        G = 2G + P * G
        P = 2P + P * P
    end
    one(P) + P, G
end

_mul(A, B) = A * B
_mul(A, ::Nothing) = nothing
_mul(::Nothing, B) = nothing
_mul(::Nothing, ::Nothing) = nothing
_add(a, b) = a + b
_add(a, ::Nothing) = a
_add(::Nothing, b) = b
_add(::Nothing, ::Nothing) = nothing
_transpose_mul(A, B) = A' * B
_transpose_mul(::Nothing, B) = nothing

# Coefficients of x⁺ = A x + Gc c + Bw w + B d(V'x + W'w + Ge c), M = V'B in the coordinates of the model
_discretize(integ::AbstractPartiallyLinearIntegrator, Ts, u, p, t) = _discretize(typeof(integ), integ.model, Ts, u, p, t)
function _discretize(I::Type, model::PartiallyLinearODE, Ts, u, p, t)
    A, B, V, Bw, W = map(M -> _evaluate(M, u, p, t), (model.A, model.B, model.V, model.Bw, model.W))
    _is_constant(model) || _check_sizes(A, B, V, Bw, W)
    _discretize(I, A, B, V, Bw, W, Ts)
end

function _coefficients(integ, Ts, u, p, t)
    integ.coefficients === nothing && return _discretize(integ, Ts, u, p, t)
    Ts === integ.Ts ? integ.coefficients : _discretize(integ, Ts, u, p, t)
end

"""
    f_discrete = ExponentialEuler(φ, A, B, V, Ts; c = nothing, Bw = nothing, W = nothing)

Discretize partially linear dynamics using the first-order exponential Euler method with sample time `Tₛ`. The linear part is integrated exactly, while ``φ`` is evaluated at the beginning of the interval and assumed constant.

See [`StrangSplitting`](@ref) for the form of the dynamics and a description of the arguments, and for a second-order method.
"""
struct ExponentialEuler{MT,TS,CT} <: AbstractPartiallyLinearIntegrator
    model::MT
    Ts::TS
    coefficients::CT
end

function ExponentialEuler(φ, A, B, V, Ts; kwargs...)
    model = PartiallyLinearODE(φ, A, B, V; kwargs...)
    Ts = float(Ts)
    ExponentialEuler(model, Ts, _is_constant(model) ? _discretize(ExponentialEuler, model, Ts, nothing, nothing, nothing) : nothing)
end

_evaluation_time(::ExponentialEuler, t, Ts) = t

function _discretize(::Type{<:ExponentialEuler}, A, B, V, Bw, W, h)
    E, G = _exp_and_integral(A, h)
    (; A = E, B = G * B, V, Bw = _mul(G, Bw), W, Gc = G, Ge = nothing, M = nothing)
end

_nonlinear_step(::ExponentialEuler, M, φ::F, z, h) where F = φ(z)

"""
    f_discrete = StrangSplitting(φ, A, B, V, Ts; c = nothing, Bw = nothing, W = nothing, nonlinear_steps = 1)

Discretize partially linear dynamics using a second-order splitting method with sample time `Tₛ`.

The dynamics are assumed to have the form
```math
\\dot{x} = A x + c(u, p, t) + B φ(V^T x, u, p, t)
```
i.e., the state enters the nonlinear function ``φ`` through ``V^T x`` only. The linear part is integrated exactly over half the sample interval, before and after the integration of ``\\dot{x} = B φ(V^T x, u, p, t)`` over the full interval. The latter is an ODE of the same dimension as ``z = V^T x``, ``\\dot{z} = V^T B φ(z, u, p, t)``, and is integrated using `nonlinear_steps` steps of a 4th order Runge-Kutta method. If ``V^T B = 0``, e.g., for a force that depends only on the position, ``z`` is constant and the integration is exact, apart from the treatment of an explicit dependence on time, see below.

The discrete-time dynamics depend nonlinearly on the state through a vector of the same dimension as ``V^T x``, see [`partially_linear_form`](@ref). Runge-Kutta methods with more than one stage do not have this property in general.

# Arguments
- `φ`: The nonlinear function `φ(z, u, p, t)` that returns a vector.
- `A`, `B`, `V`: Matrices of size `nx × nx`, `nx × nφ` and `nx × nz`, or functions `(u, p, t)` that return such matrices. If any of the matrices (including `Bw` and `W`) is given as a function, the discretization of the linear part is recomputed in each call, otherwise it is computed once when the integrator is created.
- `c`: A function `c(u, p, t)` that returns a vector of length `nx`, or `nothing`.
- `Bw`, `W`: Matrices of size `nx × nw` and `nw × nz` for dynamics with an additional input ``w``, e.g., a disturbance,
```math
\\dot{x} = A x + c(u, p, t) + B_w w + B φ(V^T x + W^T w, u, p, t)
```
  In this case, the discrete-time dynamics are called as `f_discrete(x, u, p, t, w)`.

The inputs `u` and `w` are assumed constant during the sample interval. Functions of time are evaluated at the center of the interval, and assumed constant during the interval.

If all arrays, including those returned by functions, are of type `SArray`, this integrator is allocation free.

# Example
A mass-spring system with nonlinear friction
```julia
using SeeToDee, StaticArrays
A = SA[0.0 1.0; -2.0 -0.1]
B = SA[0.0; -1.0;;]
V = SA[0.0; 1.0;;]              # The friction force depends on the velocity
φ(z, u, p, t) = SA[tanh(10z[1])]
c(u, p, t) = SA[0.0, u[1]]
f_discrete = SeeToDee.StrangSplitting(φ, A, B, V, 0.1; c)
x⁺ = f_discrete(SA[1.0, 0.0], SA[0.5], nothing, 0.0)
```
"""
struct StrangSplitting{MT,TS,CT} <: AbstractPartiallyLinearIntegrator
    model::MT
    Ts::TS
    coefficients::CT
    nonlinear_steps::Int
end

function StrangSplitting(φ, A, B, V, Ts; nonlinear_steps::Integer = 1, kwargs...)
    nonlinear_steps ≥ 1 || throw(ArgumentError("nonlinear_steps must be positive."))
    model = PartiallyLinearODE(φ, A, B, V; kwargs...)
    Ts = float(Ts)
    StrangSplitting(model, Ts, _is_constant(model) ? _discretize(StrangSplitting, model, Ts, nothing, nothing, nothing) : nothing, Int(nonlinear_steps))
end

_evaluation_time(::StrangSplitting, t, Ts) = t + Ts / 2

function _discretize(::Type{<:StrangSplitting}, A, B, V, Bw, W, h)
    E, G = _exp_and_integral(A, h / 2)
    Gc = E * G + G
    GV = G' * V
    (; A = E * E, B = E * B, V = E' * V, Bw = _mul(Gc, Bw), W = _add(W, _transpose_mul(Bw, GV)), Gc, Ge = GV', M = V' * B)
end

_is_exactly_zero(x) = iszero(x)
_is_exactly_zero(x::ForwardDiff.Dual) = _is_exactly_zero(ForwardDiff.value(x)) && all(_is_exactly_zero, ForwardDiff.partials(x))

# Integral of φ(z) along the solution of ż = M φ(z)
function _nonlinear_step(integ::StrangSplitting, M, φ::F, z, h) where F
    k1 = φ(z)
    all(_is_exactly_zero, M) && return h * k1
    hs = h / integ.nonlinear_steps
    d = zero(hs * k1)
    for i in 1:integ.nonlinear_steps
        zi = z
        if i > 1
            zi = z + M * d
            k1 = φ(zi)
        end
        k2 = φ(zi + hs / 2 * (M * k1))
        k3 = φ(zi + hs / 2 * (M * k2))
        k4 = φ(zi + hs * (M * k3))
        d = d + hs / 6 * (k1 + 2k2 + 2k3 + k4)
    end
    d
end

# The function d of partially_linear_form
struct NonlinearStep{I,MT,ET,H,U,P,T} <: Function
    integ::I
    M::MT
    offset::ET
    h::H
    u::U
    p::P
    t::T
end
function (d::NonlinearStep)(z)
    (; integ, u, p, t) = d
    φ = integ.model.φ
    _nonlinear_step(integ, d.M, z -> φ(z, u, p, t), _add(z, d.offset), d.h)
end

"""
    (; A, B, c, Bw, V, W, d) = partially_linear_form(integ, u, p, t; Ts = integ.Ts)

Return the coefficients of the discrete-time dynamics represented by the integrator `integ`, an [`ExponentialEuler`](@ref) or a [`StrangSplitting`](@ref), on the form
```math
x^+ = A x + c + B_w w + B d(V^T x + W^T w)
```
for the given values of `u, p, t`. Apart from rounding errors, this is equal to `integ(x, u, p, t, w)`. The matrices and the function `d` refer to the discrete-time dynamics and are different from the arguments of the integrator with the same names, but `V` has the same size. `c`, `Bw` and `W` are `nothing` if the corresponding term is absent.

The form is useful for algorithms that make use of the structure of the dynamics, such as state estimators that propagate the uncertainty exactly through the linear part.
"""
function partially_linear_form(integ::AbstractPartiallyLinearIntegrator, u, p, t; Ts = integ.Ts)
    te = _evaluation_time(integ, t, Ts)
    C = _coefficients(integ, Ts, u, p, te)
    c = _evaluate(integ.model.c, u, p, te)
    d = NonlinearStep(integ, C.M, _mul(C.Ge, c), Ts, u, p, te)
    (; C.A, C.B, c = _mul(C.Gc, c), C.Bw, C.V, C.W, d)
end

function (integ::AbstractPartiallyLinearIntegrator)(x, u, p, t; Ts = integ.Ts)
    (; A, B, c, V, d) = partially_linear_form(integ, u, p, t; Ts)
    _add(A * x + B * d(V' * x), c)
end

function (integ::AbstractPartiallyLinearIntegrator)(x, u, p, t, w; Ts = integ.Ts)
    integ.model.Bw === integ.model.W === nothing && throw(ArgumentError("The dynamics have no input w, provide Bw or W when creating the integrator."))
    (; A, B, c, Bw, V, W, d) = partially_linear_form(integ, u, p, t; Ts)
    x⁺ = A * x + B * d(_add(V' * x, _transpose_mul(W, w)))
    _add(_add(x⁺, _mul(Bw, w)), c)
end
