## Integrators for partially linear dynamics ===================================

abstract type AbstractPartiallyLinearIntegrator <: AbstractIntegrator end

# ẋ = A x + c(u, p, t) + Bw w + B φ(V'x + W'w, u, p, t), the matrices may be functions of (u, p, t), or
# tuples with one matrix for each value of mode(u, p, t)
struct PartiallyLinearODE{F,AT,BT,VT,CT,BWT,WT,MT}
    φ::F
    A::AT
    B::BT
    V::VT
    c::CT
    Bw::BWT
    W::WT
    mode::MT
end

function PartiallyLinearODE(φ, A, B, V; c = nothing, Bw = nothing, W = nothing, mode = nothing)
    model = PartiallyLinearODE(φ, map(_float_matrix, (A, B, V))..., c, map(_float_matrix, (Bw, W))..., mode)
    n = _number_of_modes(model)
    (n === nothing) == (mode === nothing) || throw(ArgumentError("The argument mode must be provided if, and only if, any of the matrices is given as a tuple with one matrix per mode."))
    if _is_constant(model)
        for i in 1:something(n, 1)
            _check_sizes(_matrices(model, i, nothing, nothing, nothing)...)
        end
    end
    model
end

_float_matrix(M) = M
_float_matrix(M::AbstractMatrix) = float.(M)
_float_matrix(::Tuple) = throw(ArgumentError("A tuple must contain one matrix per mode."))
function _float_matrix(Ms::Tuple{AbstractMatrix, Vararg{AbstractMatrix}})
    allequal(map(size, Ms)) || throw(ArgumentError("The matrices of all modes must have the same size, got sizes $(join(map(size, Ms), ", ")). If the modes have different numbers of nonlinear directions, extend V with columns from another mode, and let φ be independent of the corresponding elements of z."))
    _convert_eltype(float(promote_type(map(eltype, Ms)...)), Ms) # The same element type for all modes
end
_convert_eltype(::Type{T}, Ms) where T = map(M -> T.(M), Ms)

function _number_of_modes(m::PartiallyLinearODE)
    ns = map(length, filter(M -> M isa Tuple, (m.A, m.B, m.V, m.Bw, m.W)))
    isempty(ns) && return nothing
    allequal(ns) || throw(ArgumentError("All tuples of matrices must have the same number of elements, one for each mode, got $(join(ns, ", "))."))
    first(ns)
end

_is_constant(M) = M isa Union{Nothing, AbstractMatrix, Tuple}
_is_constant(m::PartiallyLinearODE) = _is_constant(m.A) && _is_constant(m.B) && _is_constant(m.V) && _is_constant(m.Bw) && _is_constant(m.W)

_evaluate(M::Union{Nothing, AbstractArray}, u, p, t) = M
_evaluate(M, u, p, t) = _float_matrix(M(u, p, t))
_evaluate(M, mode, u, p, t) = _evaluate(M, u, p, t)
_evaluate(M::Tuple, mode, u, p, t) = M[mode]

_matrices(m::PartiallyLinearODE, mode, u, p, t) = map(M -> _evaluate(M, mode, u, p, t), (m.A, m.B, m.V, m.Bw, m.W))
_mode(m::PartiallyLinearODE, u, p, t) = m.mode === nothing ? nothing : m.mode(u, p, t)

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

# exp(A*h) and the integral of exp(A*s) from 0 to h
function _exp_and_integral(A, h)
    E, φ₁ = _phi_functions(A * h, 1)
    E, h * φ₁
end

# Element types for which the number of terms in the series below is sufficient, including first and second derivatives
const _SeriesFloat = Union{Float32, Float64}
const _SeriesDual = ForwardDiff.Dual{<:Any, <:_SeriesFloat}
const _SeriesEltype = Union{_SeriesFloat, _SeriesDual, ForwardDiff.Dual{<:Any, <:_SeriesDual}}
const _φ₁_coefficients = 1 ./ factorial.(SVector{16,Int64}(1:16))

_value(x) = x
_value(x::ForwardDiff.Dual) = _value(ForwardDiff.value(x))

# Scaling and squaring without allocations. With D(Z) = exp(Z) - I = Zφ₁(Z), the squaring is φ₁(2Z) = φ₁ + Dφ₁/2 and
# D(2Z) = 2D + D². The use of D instead of exp(Z) retains the slow modes of a stiff matrix, which are otherwise lost in
# rounding if ‖Z‖ ≪ ‖Ah‖. The rounding error of the exponential I + D is relative to I, not to the exponential.
function _exp_and_integral(A::SMatrix{n,n,<:_SeriesEltype}, h::Union{Integer,_SeriesEltype}) where n
    Ah = A * h
    normAh = maximum(sum(abs, _value.(Ah); dims = Val(1)))
    isfinite(normAh) || throw(ArgumentError("The norm of A*h is not finite."))
    θ = 0.75 # The truncation error of the series is smaller than the rounding error for ‖Z‖ ≤ θ
    s = normAh > θ ? ceil(Int, log2(normAh / θ)) : 0
    Z = Ah * exp2(oftype(normAh, -s))

    # φ₁(Z) = ∑ⱼ Zʲ/(j + 1)!, evaluated as a polynomial in Z⁴
    a = SVector{16,typeof(normAh)}(_φ₁_coefficients)
    Z2 = Z * Z
    Z3 = Z2 * Z
    Z4 = Z2 * Z2
    q(i) = a[i] * I + a[i+1] * Z + a[i+2] * Z2 + a[i+3] * Z3
    φ₁ = q(1) + Z4 * (q(5) + Z4 * (q(9) + Z4 * q(13)))
    D = Z * φ₁
    for _ in 1:s
        φ₁ += D * φ₁ / 2
        D = 2D + D * D
    end
    I + D, h * φ₁
end

# Coefficients of x⁺ = A x + Gc c + Bw w + B d(V'x + W'w + Ge c), M = V'B in the coordinates of the model
function _discretize_model(I::Type, model::PartiallyLinearODE, mode, Ts, u, p, t)
    A, B, V, Bw, W = _matrices(model, mode, u, p, t)
    _is_constant(model) || _check_sizes(A, B, V, Bw, W)
    _discretize(I, A, B, V, Bw, W, Ts)
end

# Coefficients that are computed when the integrator is created, a tuple with one element per mode if there are modes
function _precompute(::Type{I}, model::PartiallyLinearODE, Ts) where I
    _is_constant(model) || return nothing
    model.mode === nothing && return _discretize_model(I, model, nothing, Ts, nothing, nothing, nothing)
    ntuple(mode -> _discretize_model(I, model, mode, Ts, nothing, nothing, nothing), _number_of_modes(model))
end

function _coefficients(integ, Ts, u, p, t)
    (; model, coefficients) = integ
    mode = _mode(model, u, p, t)
    coefficients === nothing || Ts !== integ.Ts || return mode === nothing ? coefficients : coefficients[mode]
    _discretize_model(typeof(integ), model, mode, Ts, u, p, t)
end

"""
    f_discrete = ExponentialEuler(φ, A, B, V, Ts; c = nothing, Bw = nothing, W = nothing, mode = nothing)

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
    ExponentialEuler(model, Ts, _precompute(ExponentialEuler, model, Ts))
end

_evaluation_time(::ExponentialEuler, t, Ts) = t

function _discretize(::Type{<:ExponentialEuler}, A, B, V, Bw, W, h)
    E, G = _exp_and_integral(A, h)
    (; A = E, B = G * B, V, Bw = Bw === nothing ? nothing : G * Bw, W, Gc = G, Ge = nothing, M = nothing)
end

_nonlinear_steps(::ExponentialEuler) = nothing
_nonlinear_step(::Nothing, M, φ::F, z, h) where F = φ(z)

"""
    f_discrete = StrangSplitting(φ, A, B, V, Ts; c = nothing, Bw = nothing, W = nothing, mode = nothing, nonlinear_steps = 1)

Discretize partially linear dynamics using a second-order splitting method with sample time `Tₛ`.

The dynamics are assumed to have the form
```math
\\dot{x} = A x + c(u, p, t) + B φ(V^T x, u, p, t)
```
i.e., the state enters the nonlinear function ``φ`` through ``V^T x`` only. The linear part is integrated exactly over half the sample interval, before and after the integration of ``\\dot{x} = B φ(V^T x, u, p, t)`` over the full interval. The latter is an ODE of the same dimension as ``z = V^T x``, ``\\dot{z} = V^T B φ(z, u, p, t)``, and is integrated using `nonlinear_steps` steps of a 4th order Runge-Kutta method. If ``V^T B = 0``, e.g., for a force that depends only on the position, ``z`` is constant and the integration is exact, apart from the treatment of an explicit dependence on time, see below.

The discrete-time dynamics depend nonlinearly on the state through a vector of the same dimension as ``V^T x``, see [`partially_linear_form`](@ref). Runge-Kutta methods with more than one stage do not have this property in general.

# Constant and nominal terms
Terms in ``φ`` that do not depend on ``V^T x``, and nominal values of terms that vary little, should be included in `c`, which may depend on `u, p, t`. The value of `c` at the center of the interval is integrated exactly together with the linear part. The relative error of the response to a constant term in ``φ`` that affects a mode of ``A`` with time constant ``τ`` is approximately ``-(T_s/τ)^2/24``.

# Arguments
- `φ`: The nonlinear function `φ(z, u, p, t)` that returns a vector.
- `A`, `B`, `V`: Matrices of size `nx × nx`, `nx × nφ` and `nx × nz`, or functions `(u, p, t)` that return such matrices. If any of the matrices (including `Bw` and `W`) is given as a function, the discretization of the linear part is recomputed in each call, otherwise it is computed once when the integrator is created. A matrix can also be given as a tuple with one matrix per mode, see `mode`.
- `c`: A function `c(u, p, t)` that returns a vector of length `nx`, or `nothing`.
- `Bw`, `W`: Matrices of size `nx × nw` and `nw × nz` for dynamics with an additional input ``w``, e.g., a disturbance,
```math
\\dot{x} = A x + c(u, p, t) + B_w w + B φ(V^T x + W^T w, u, p, t)
```
  In this case, the discrete-time dynamics are called as `f_discrete(x, u, p, t, w)`.
- `mode`: A function `mode(u, p, t)` that returns the integer index of the active mode, for dynamics where the matrices take a finite number of different values. One or several of `A`, `B`, `V`, `Bw` and `W` are then tuples with one matrix per mode, while the remaining matrices are common to all modes. The discretization of the linear part is computed for each mode when the integrator is created. The matrices in a tuple must have the same size, and should have the same array type since the integrator is otherwise not type stable. The directions `V` may thus differ between the modes but not their number. The mode is constant during the sample interval.

The inputs `u` and `w` are assumed constant during the sample interval. Functions of time are evaluated at the center of the interval, and assumed constant during the interval.

If all arrays, including those returned by functions, are of type `SArray`, and all matrices are constant or have elements of type `Float32` or `Float64`, this integrator is allocation free.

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
    StrangSplitting(model, Ts, _precompute(StrangSplitting, model, Ts), Int(nonlinear_steps))
end

_evaluation_time(::StrangSplitting, t, Ts) = t + Ts / 2

function _discretize(::Type{<:StrangSplitting}, A, B, V, Bw, W, h)
    E, G = _exp_and_integral(A, h / 2)
    Gc = E * G + G
    Ge = V' * G
    if Bw !== nothing # The input w affects V'x during the first half of the interval
        W = W === nothing ? Bw' * Ge' : W + Bw' * Ge'
        Bw = Gc * Bw
    end
    (; A = E * E, B = E * B, V = E' * V, Bw, W, Gc, Ge, M = V' * B)
end

_is_exactly_zero(x) = iszero(x)
_is_exactly_zero(x::ForwardDiff.Dual) = _is_exactly_zero(ForwardDiff.value(x)) && all(_is_exactly_zero, ForwardDiff.partials(x))

_nonlinear_steps(integ::StrangSplitting) = integ.nonlinear_steps

# Integral of φ(z) along the solution of ż = M φ(z)
function _nonlinear_step(nonlinear_steps::Int, M, φ::F, z, h) where F
    k1 = φ(z)
    all(_is_exactly_zero, M) && return h * k1
    hs = h / nonlinear_steps
    d = zero(hs * k1)
    for i in 1:nonlinear_steps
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

# The function d of partially_linear_form. The integrator is not stored, since it contains the coefficients of all modes
struct NonlinearStep{F,N,MT,ET,H,U,P,T} <: Function
    φ::F
    nonlinear_steps::N
    M::MT
    offset::ET
    h::H
    u::U
    p::P
    t::T
end
function (d::NonlinearStep)(z)
    (; φ, u, p, t) = d
    _nonlinear_step(d.nonlinear_steps, d.M, z -> φ(z, u, p, t), d.offset === nothing ? z : z + d.offset, d.h)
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
    offset = c === nothing || C.Ge === nothing ? nothing : C.Ge * c
    d = NonlinearStep(integ.model.φ, _nonlinear_steps(integ), C.M, offset, Ts, u, p, te)
    (; C.A, C.B, c = c === nothing ? nothing : C.Gc * c, C.Bw, C.V, C.W, d)
end

function (integ::AbstractPartiallyLinearIntegrator)(x, u, p, t; Ts = integ.Ts)
    (; A, B, c, V, d) = partially_linear_form(integ, u, p, t; Ts)
    x⁺ = A * x + B * d(V' * x)
    c === nothing ? x⁺ : x⁺ + c
end

function (integ::AbstractPartiallyLinearIntegrator)(x, u, p, t, w; Ts = integ.Ts)
    integ.model.Bw === integ.model.W === nothing && throw(ArgumentError("The dynamics have no input w, provide Bw or W when creating the integrator."))
    (; A, B, c, Bw, V, W, d) = partially_linear_form(integ, u, p, t; Ts)
    z = W === nothing ? V' * x : V' * x + W' * w
    x⁺ = A * x + B * d(z)
    x⁺ = Bw === nothing ? x⁺ : x⁺ + Bw * w
    c === nothing ? x⁺ : x⁺ + c
end
