module SeeToDee

using FastGaussQuadrature, SimpleNonlinearSolve, PreallocationTools, LinearAlgebra, ForwardDiff, StaticArrays, ArrayInterface

export SimpleColloc, AdaptiveStep, SuperSampler
# public Rk4, Rk3, ForwardEuler, Heun, Trapezoidal, BackwardEuler, ETDRK2, ETDRK3, ETDRK4, ExponentialEuler, StrangSplitting, partially_linear_form

abstract type AbstractIntegrator <: Function end

# The integrators that solve a nonlinear problem return the state, or, with
# `return_retcode = Val(true)`, the state and the return code of the nonlinear solve.
_step_result(::Val{false}, x, retcode) = x
_step_result(::Val{true}, x, retcode) = (x, retcode)

# The return code of a problem constructed in `initialize` is not inferred.
_initialize_result(::Val{false}, x, solution) = x
_initialize_result(::Val{true}, x, solution) = (x, solution.retcode::SciMLBase.ReturnCode.T)


"""
    A,B = linearize(f, x0, u0, p, t)

Linearize dynamics function `f(x, u, p, t)` w.r.t., state `x`, input `u`. Returns Jacobians `A,B` in
```math
ẋ = A\\, Δx + B\\, Δu
```
Works for both continuous and discrete-time dynamics.
"""
function linearize(f, x, u, args...)
    A = ForwardDiff.jacobian(x->f(x, u, args...), x)
    if u isa SVector
        B = ForwardDiff.jacobian(u->f(x, u, args...), u)
    else
        B = ForwardDiff.jacobian(u->f(convert(typeof(u), x), u, args...), u)
    end
    A, B
end

"""
    AdaptiveStep(integrator)

A wrapper that enables automatic step subdivision for taking arbitrary-length steps with any integrator that accepts the keyword argument `Ts` at call time.

When the requested step size `Ts` is larger than the integrator's effective step size (`largest_Ts`), 
`AdaptiveStep` automatically subdivides the step using the integrator's internal supersample mechanism 
(for explicit integrators) or manual stepping (for implicit integrators).

# Fields
- `integ`: The wrapped integrator
- `largest_Ts`: The largest internal step length (`Ts / supersample` of the wrapped integrator)

# Usage
```julia
# Wrap any integrator to enable automatic step subdivision
base_integrator = Rk4(dynamics, 0.1; supersample=2)  # largest_Ts = 0.05
adaptive_integrator = AdaptiveStep(base_integrator)

# Take arbitrary step sizes - automatically subdivides when needed
x_next = adaptive_integrator(x, u, p, t; Ts=0.3)  # Uses supersample=6 internally
```

# Notes
- This wrapper does NOT use error control - it only ensures step sizes never exceed `largest_Ts`
- For explicit integrators (`Rk4`, `Rk3`, `ForwardEuler`, `Heun`), uses built-in supersample mechanism
- For integrators without a `supersample` field (e.g., `Trapezoidal`, `BackwardEuler`), takes `N = ceil(Int, Ts / largest_Ts)` steps of length `Ts / N`
- When `Ts ≤ largest_Ts`, calls the integrator directly without subdivision
- The keyword argument `return_retcode = Val(true)` is not supported, see [`SuperSampler`](@ref) for the return code of the steps of an implicit integrator

# Examples
```julia
using SeeToDee, StaticArrays

# Define dynamics
function simple_dynamics(x, u, p, t)
    return -x + u
end

# Create base integrator with supersample=3
base = SeeToDee.Rk4(simple_dynamics, 0.1; supersample=3)  # largest_Ts = 0.1/3 ≈ 0.033

# Wrap with AdaptiveStep
adaptive = SeeToDee.AdaptiveStep(base)

x0 = SA[1.0]
u = SA[0.5]

# Small step - no subdivision needed
x1 = adaptive(x0, u, 0, 0; Ts=0.02)  # Direct call

# Large step - automatic subdivision
x2 = adaptive(x0, u, 0, 0; Ts=0.5)   # Uses supersample=15 internally
```
"""
struct AdaptiveStep{I,T} <: AbstractIntegrator
    integ::I
    largest_Ts::T
end

AdaptiveStep(integ) = AdaptiveStep(integ, integ.Ts/(hasproperty(integ, :supersample) ? integ.supersample : 1.0))

function (as::AdaptiveStep)(x, u, p, t, args...; Ts=as.integ.Ts, kwargs...)
    get(kwargs, :return_retcode, Val(false)) isa Val{true} &&
        throw(ArgumentError("AdaptiveStep does not support `return_retcode = Val(true)`, use `SuperSampler` instead"))
    if Ts > as.largest_Ts
        supersample = ceil(Int, Ts / as.largest_Ts)
        if hasproperty(as.integ, :supersample)
            # In this case we turn supersampling off, since this is already taken into account in the largest Ts
            return as.integ(x, u, p, t, args...; Ts, supersample, kwargs...)
        else
            new_Ts = Ts / supersample
            for i in 1:supersample
                x = as.integ(x, u, p, t, args...; Ts=new_Ts, kwargs...)
                t += new_Ts
            end
            return x
        end
    else
        if hasproperty(as.integ, :supersample)
            # In this case we turn supersampling off, since this is already taken into account in the largest Ts
            return as.integ(x, u, p, t, args...; Ts, supersample=1, kwargs...)
        else
            return as.integ(x, u, p, t, args...; Ts, kwargs...)
        end
    end
end

## SuperSampler ================================================================
"""
    SuperSampler(integ, supersample)

A wrapper that enables supersampling for any integrator by manually stepping multiple times.

When an integrator doesn't have built-in `supersample` support (like `Trapezoidal`, `BackwardEuler`,
or `SimpleColloc`), this wrapper allows you to take `supersample` internal steps to produce one
effective step of duration `Ts`.

# Fields
- `integ`: The wrapped integrator
- `supersample`: Number of internal steps to take per call

# Usage
```julia
# Wrap an implicit integrator to add supersampling
base_integrator = Trapezoidal(dynamics, 0.1, 4, 0, 1)
supersampled = SuperSampler(base_integrator, 5)  # Takes 5 steps of 0.02s each

# Each call advances by Ts=0.1 using 5 internal steps
x_next = supersampled(x, u, p, t)  # Equivalent to 5 steps of 0.02s
```

# Notes
- The input `u` is held constant during all internal steps
- Each internal step uses time `Ts / supersample`
- Time `t` is advanced appropriately for each internal step
- All args and kwargs are forwarded to the wrapped integrator
- With `return_retcode = Val(true)`, the wrapped integrator is called with the same keyword argument, and the tuple `(x, retcode)` is returned. The stepping stops after the first internal step whose nonlinear solve is unsuccessful; `x` and `retcode` are those of that step.
- Type-stable when used with StaticArrays

# Comparison with AdaptiveStep
- `AdaptiveStep`: Handles arbitrary step sizes by automatic subdivision (for variable Ts)
- `SuperSampler`: Fixed supersampling for improved accuracy (for constant Ts with more substeps)

# Examples
```julia
using SeeToDee, StaticArrays

# Define dynamics
function dynamics(x, u, p, t)
    return -x + u
end

# Create implicit integrator without supersample support
base = Trapezoidal(dynamics, 0.1, 1, 0, 1)

# Add supersampling for better accuracy
supersampled = SuperSampler(base, 10)  # 10 internal steps

x0 = SA[1.0]
u = SA[0.5]

# Single step with 10 internal substeps
x1 = supersampled(x0, u, 0, 0.0)

# Can also override Ts at call time (if integrator supports it)
x2 = supersampled(x0, u, 0, 0.0; Ts=0.05)  # Uses 10 steps of 0.005s
```
"""
struct SuperSampler{I,S} <: AbstractIntegrator
    integ::I
    supersample::S
    function SuperSampler(integ::I, supersample::S) where {I,S<:Integer}
        supersample ≥ 1 || throw(ArgumentError("supersample must be ≥ 1, got $supersample"))
        new{I,S}(integ, supersample)
    end
end


function (ss::SuperSampler)(x, u, p, t, args...; Ts=ss.integ.Ts, return_retcode::Val=Val(false), kwargs...)
    _supersample(return_retcode, ss, x, u, p, t, args...; Ts, kwargs...)
end

function _supersample(::Val{false}, ss::SuperSampler, x, u, p, t, args...; Ts, kwargs...)
    Ts_step = Ts / ss.supersample
    for i in 1:ss.supersample
        x = ss.integ(x, u, p, t, args...; Ts=Ts_step, kwargs...)
        t += Ts_step
    end
    return x
end

# Returns after the first internal step whose nonlinear solve is unsuccessful.
function _supersample(::Val{true}, ss::SuperSampler, x, u, p, t, args...; Ts, kwargs...)
    Ts_step = Ts / ss.supersample
    x, retcode = ss.integ(x, u, p, t, args...; Ts=Ts_step, return_retcode=Val(true), kwargs...)
    for i in 2:ss.supersample
        SciMLBase.successful_retcode(retcode) || break
        t += Ts_step
        x, retcode = ss.integ(x, u, p, t, args...; Ts=Ts_step, return_retcode=Val(true), kwargs...)
    end
    return x, retcode
end

## SwitchingIntegrator =========================================================
"""
    SwitchingIntegrator(int_true, int_false, cond)

Create an integrator that switches between two different integrators based on a condition.
- `int_true`: Integrator to use when `cond(...)` is true
- `int_false`: Integrator to use when `cond(...)` is false
- `cond(x,u,p,t,args...)`: A function that takes the same arguments as the integrator and returns a `Bool`

This can be used to, e.g., use a faster integrator when the state is in a certain region and a more accurate (but slower) integrator otherwise.
"""
struct SwitchingIntegrator{D,S,C} <: AbstractIntegrator
    dyn::D
    ss::S
    cond::C
end

function (DI::SwitchingIntegrator)(args...; kwargs...)
    if DI.cond(args...)
        return DI.dyn(args...; kwargs...)
    else
        return DI.ss(args...; kwargs...)
    end
end

## Array mutability ============================================================
# The selection between in-place and out-of-place code paths is based on the
# ArrayInterface.ismutable trait of the array returned by the dynamics function.
# Array packages declare the mutability of their types by extending
# ArrayInterface.ismutable(::Type{T}). The Bool is lifted to a Val for dispatch.
_mutability(x) = Val(ArrayInterface.ismutable(x))

## RK4 =========================================================================

"""
    f_discrete = Rk4(f, Ts; supersample = 1)

Discretize a continuous-time dynamics function `f` using RK4 with sample time `Tₛ`. 
`f` is assumed to have the signature `f : (x,u,p,t)->ẋ` and the returned function `f_discrete : (x,u,p,t)->x(t+Tₛ)`.

`supersample` determines the number of internal steps, 1 is often sufficient, but this can be increased to make the integration more accurate. `u` is assumed constant during all steps.

If called with StaticArrays, this integrator is allocation free. The selection between the allocation-free code path and the in-place code path is determined by the trait `ArrayInterface.ismutable` evaluated on the array returned by `f`. Array types unknown to ArrayInterface are treated as mutable; packages defining immutable array types can declare this by extending `ArrayInterface.ismutable(::Type{T})`.
"""
struct Rk4{F,TS} <: AbstractIntegrator
    f::F
    Ts::TS
    supersample::Int
    function Rk4(f::F, Ts; supersample::Integer = 1) where {F}
        supersample ≥ 1 || throw(ArgumentError("supersample must be positive."))
        new{F, typeof(Ts / 1)}(f, Ts / 1, supersample) # Divide by one to floatify ints
    end
end


function (integ::Rk4{F})(x, u, p, t, args...; Ts=integ.Ts, supersample=integ.supersample) where F
    f = integ.f
    f1 = f(x, u, p, t, args...)
    _inner_rk4(_mutability(f1), integ, f1, x, u, p, t, args...; Ts, supersample) # Dispatch depending on the mutability trait of the return type of the dynamics
end


function _inner_rk4(::Val{false}, integ::Rk4{F}, f1, x, u, p, t, args...; Ts=integ.Ts, supersample=integ.supersample) where F
    Ts2 = Ts / supersample
    f = integ.f
    f2 = f(x + Ts2 / 2 * f1, u, p, t + Ts2 / 2, args...)
    f3 = f(x + Ts2 / 2 * f2, u, p, t + Ts2 / 2, args...)
    f4 = f(x + Ts2 * f3, u, p, t + Ts2, args...)
    add = Ts2 / 6 .* (f1 .+ 2 .* f2 .+ 2 .* f3 .+ f4)
    # This gymnastics with changing the name to y is to ensure type stability when x + add is not the same type as x. The compiler is smart enough to figure out the type of y
    y = x + add
    for i in 2:supersample
        t += Ts2
        f1 = f(y, u, p, t, args...)
        f2 = f(y + Ts2 / 2 * f1, u, p, t + Ts2 / 2, args...)
        f3 = f(y + Ts2 / 2 * f2, u, p, t + Ts2 / 2, args...)
        f4 = f(y + Ts2 * f3, u, p, t + Ts2, args...)
        add = Ts2 / 6 .* (f1 .+ 2 .* f2 .+ 2 .* f3 .+ f4)
        y += add
    end
    return y
end

function _inner_rk4(::Val{true}, integ::Rk4{F}, f1, x, u, p, t, args...; Ts=integ.Ts, supersample=integ.supersample) where F
    Ts2 = Ts / supersample
    f = integ.f
    xi = x .+ (Ts2 / 2) .* f1
    f2 = f(xi, u, p, t + Ts2 / 2, args...)
    xi .= x .+ (Ts2 / 2) .* f2
    f3 = f(xi, u, p, t + Ts2 / 2, args...)
    xi .= x .+ Ts2 .* f3
    f4 = f(xi, u, p, t + Ts2, args...)
    xi .= (Ts2 / 6) .* (f1 .+ 2 .* f2 .+ 2 .* f3 .+ f4)
    # This gymnastics with changing the name to y is to ensure type stability when x + add is not the same type as x. The compiler is smart enough to figure out the type of y
    y = _mutable(x + xi) # If x is non-static but xi isn't, we get a static array and adding to y won't work
    for i in 2:supersample
        t += Ts2
        f1 = f(y, u, p, t, args...)
        xi = y .+ (Ts2 / 2) .* f1
        f2 = f(xi, u, p, t + Ts2 / 2, args...)
        xi .= y .+ (Ts2 / 2) .* f2
        f3 = f(xi, u, p, t + Ts2 / 2, args...)
        xi .= y .+ Ts2 .* f3
        f4 = f(xi, u, p, t + Ts2, args...)
        xi .= (Ts2 / 6) .* (f1 .+ 2 .* f2 .+ 2 .* f3 .+ f4)
        y .+= xi
    end
    return y
end

_mutable(x) = _mutable(_mutability(x), x)
_mutable(::Val{false}, x) = Array(x)
_mutable(::Val{true}, x) = x

## RK3 ==========================================================================
"""
    f_discrete = Rk3(f, Ts; supersample = 1)

Discretize a continuous-time dynamics function `f` using RK3 with sample time `Tₛ`.
`f` is assumed to have the signature `f : (x,u,p,t)->ẋ` and the returned function `f_discrete : (x,u,p,t)->x(t+Tₛ)`.

`supersample` determines the number of internal steps, 1 is often sufficient, but this can be increased to make the integration more accurate. `u` is assumed constant during all steps.

If called with StaticArrays, this integrator is allocation free.
"""
struct Rk3{F,TS} <: AbstractIntegrator
    f::F
    Ts::TS
    supersample::Int
    function Rk3(f::F, Ts; supersample::Integer = 1) where {F}
        supersample ≥ 1 || throw(ArgumentError("supersample must be positive."))
        new{F, typeof(Ts / 1)}(f, Ts / 1, supersample) # Divide by one to floatify ints
    end
end


function (integ::Rk3{F})(x, u, p, t, args...; Ts=integ.Ts, supersample=integ.supersample) where F
    f = integ.f
    f1 = f(x, u, p, t, args...)
    _inner_rk3(integ, f1, x, u, p, t, args...; Ts, supersample) # Dispatch depending on return type of dynamics
end

function _inner_rk3(integ::Rk3{F}, f1, x, u, p, t, args...; Ts=integ.Ts, supersample=integ.supersample) where F
    Ts2 = Ts / supersample
    f = integ.f
    f2 = f(x + Ts2 / 2 * f1, u, p, t + Ts2 / 2, args...)
    f3 = f(x - Ts2 * f1 .+ 2 * Ts2 * f2, u, p, t + Ts2, args...)
    add = Ts2 / 6 .* (f1 .+ 4 .* f2 .+ f3)
    # This gymnastics with changing the name to y is to ensure type stability when x + add is not the same type as x. The compiler is smart enough to figure out the type of y
    y = x + add
    for i in 2:supersample
        t += Ts2
        f1 = f(y, u, p, t, args...)
        f2 = f(y + Ts2 / 2 * f1, u, p, t + Ts2 / 2, args...)
        f3 = f(y - Ts2 * f1 .+ 2 * Ts2 * f2, u, p, t + Ts2, args...)
        add = Ts2 / 6 .* (f1 .+ 4 .* f2 .+ f3)
        y += add
    end
    return y
end



## Forward Euler ===============================================================
"""
    f_discrete = ForwardEuler(f, Ts; supersample = 1)

Discretize a continuous-time dynamics function `f` using forward Euler with sample time `Tₛ`. 
`f` is assumed to have the signature `f : (x,u,p,t)->ẋ` and the returned function `f_discrete : (x,u,p,t)->x(t+Tₛ)`.

`supersample` determines the number of internal steps, this can be increased to make the integration more accurate, but it might be favorable to choose a higher-order method instead. `u` is assumed constant during all steps.

If called with StaticArrays, this integrator is allocation free.
"""
struct ForwardEuler{F,TS} <: AbstractIntegrator
    f::F
    Ts::TS
    supersample::Int
    function ForwardEuler(f::F, Ts; supersample::Integer = 1) where {F}
        supersample ≥ 1 || throw(ArgumentError("supersample must be positive."))
        new{F, typeof(Ts / 1)}(f, Ts / 1, supersample) # Divide by one to floatify ints
    end
end


function (integ::ForwardEuler{F})(x, u, p, t, args...; Ts=integ.Ts, supersample=integ.supersample) where F
    f = integ.f
    f1 = f(x, u, p, t, args...)
    _inner_forwardeuler(integ, f1, x, u, p, t, args...; Ts, supersample) # Dispatch depending on return type of dynamics
end


function _inner_forwardeuler(integ::ForwardEuler{F}, f1, x, u, p, t, args...; Ts=integ.Ts, supersample=integ.supersample) where F
    Ts2 = Ts / supersample
    f = integ.f
    add = Ts2 .* f1
    # This gymnastics with changing the name to y is to ensure type stability when x + add is not the same type as x. The compiler is smart enough to figure out the type of y
    y = x + add
    for i in 2:supersample
        t += Ts2
        f2 = f(y, u, p, t, args...)
        add = Ts2 .* f2
        y += add
    end
    return y
end


## Heun #######=================================================================

"""
    f_discrete = Heun(f, Ts; supersample = 1)

Discretize a continuous-time dynamics function `f` using Heun's method with sample time `Tₛ`.
`f` is assumed to have the signature `f : (x,u,p,t)->ẋ` and the returned function `f_discrete : (x,u,p,t)->x(t+Tₛ)`.

`supersample` determines the number of internal steps, this can be increased to make the integration more accurate, but it might be favorable to choose a higher-order method instead. `u` is assumed constant during all steps.

If called with StaticArrays, this integrator is allocation free.
"""
struct Heun{F,TS} <: AbstractIntegrator
    f::F
    Ts::TS
    supersample::Int
    function Heun(f::F, Ts; supersample::Integer = 1) where {F}
        supersample ≥ 1 || throw(ArgumentError("supersample must be positive."))
        new{F, typeof(Ts / 1)}(f, Ts / 1, supersample) # Divide by one to floatify ints
    end
end

function (integ::Heun{F})(x, u, p, t, args...; Ts=integ.Ts, supersample=integ.supersample) where F
    f = integ.f
    f1 = f(x, u, p, t, args...)
    _inner_heun(integ, f1, x, u, p, t, args...; Ts, supersample) # Dispatch depending on return type of dynamics
end

function _inner_heun(integ::Heun{F}, f1, x, u, p, t, args...; Ts=integ.Ts, supersample=integ.supersample) where F
    Ts2 = Ts / supersample
    f = integ.f
    f2 = f(x + Ts2 * f1, u, p, t + Ts2, args...)
    add = (Ts2 / 2) .* (f1 .+ f2)
    y = x + add
    for i in 2:supersample
        t += Ts2
        f1 = f(y, u, p, t, args...)
        f2 = f(y .+ Ts2 .* f1, u, p, t + Ts2, args...)
        add = (Ts2 / 2) .* (f1 .+ f2)
        y += add
    end
    return y
end

## Exponential RK methods ======================================================

# Compute matrix φ-functions φ₀(Lh), φ₁(Lh), ..., φ_kmax(Lh) using the augmented matrix method, kmax ≥ 1.
# Returns a tuple (φ₀(Lh), φ₁(Lh), ..., φ_kmax(Lh)) where:
#   φ₀(z) = exp(z)
#   φₖ(z) = (φₖ₋₁(z) - I/(k-1)!) / z  for k ≥ 1
# Uses the block upper-triangular augmented matrix whose exponential encodes all φ functions simultaneously.
function _phi_functions(Lh::AbstractMatrix, ::Val{kmax}) where kmax
    n = size(Lh, 1)
    T = eltype(Lh)
    M = zeros(T, n * (kmax + 1), n * (kmax + 1))
    M[1:n, 1:n] .= Lh
    for k in 1:kmax
        row = (k - 1) * n + 1
        col = k * n + 1
        for i in 1:n
            M[row + i - 1, col + i - 1] = one(T)
        end
    end
    expM = exp(M)
    ntuple(Val(kmax + 1)) do i
        k = i - 1
        φₖ = expM[1:n, k*n+1:(k+1)*n]
        Lh isa SMatrix ? typeof(Lh)(φₖ) : φₖ
    end
end

_value(x::Real) = x
_value(x::ForwardDiff.Dual) = _value(ForwardDiff.value(x))

# The number of terms in the series below is sufficient for these element types, and for dual numbers based on them
_phi_series_eltype(::Type) = false
_phi_series_eltype(::Type{<:Union{Float32,Float64}}) = true
_phi_series_eltype(::Type{<:ForwardDiff.Dual{<:Any,T}}) where T = _phi_series_eltype(T)

function _phi_functions(Lh::SMatrix{n,n,T}, k::Val) where {n,T}
    _phi_series_eltype(T) ? _phi_functions_series(Lh, k, typeof(_value(zero(T)))) : @invoke _phi_functions(Lh::AbstractMatrix, k)
end

# Scaling and squaring of the φ-functions, without allocations for static matrices.
# The squaring φₖ(2Z) = (φ₀(Z)φₖ(Z) + ∑ⱼ φⱼ(Z)/(k-j)!)/2ᵏ, j = 1, ..., k, see Skaflestad & Wright 2009, is expressed in
# D = φ₀ - I = Zφ₁ instead of φ₀. The slow modes of a stiff matrix are otherwise lost in rounding when ‖Z‖ ≪ ‖Lh‖.
function _phi_functions_series(Lh::SMatrix, ::Val{kmax}, ::Type{F}) where {kmax,F}
    normL = maximum(sum(abs, _value.(Lh); dims = Val(1)))
    isfinite(normL) || throw(ArgumentError("The matrix contains Infs or NaNs."))
    θ = F(0.75) # The truncation error of the series is smaller than the rounding error for ‖Z‖ ≤ θ
    s = normL > θ ? ceil(Int, log2(normL / θ)) : 0
    Z = Lh * exp2(F(-s))
    Id = one(Lh)

    # φ_kmax(Z) = ∑ⱼ Zʲ/(j + kmax)!, evaluated as a polynomial in Z⁴
    a = ntuple(j -> F(1 / factorial(j - 1 + kmax)), Val(16))
    Z2 = Z * Z
    Z3 = Z2 * Z
    Z4 = Z2 * Z2
    q(i) = a[i] * Id + a[i+1] * Z + a[i+2] * Z2 + a[i+3] * Z3
    φ = q(1) + Z4 * (q(5) + Z4 * (q(9) + Z4 * q(13)))

    φs = _lower_phi(Z, φ, Val(kmax), F)
    D = Z * φs[1]
    E = Id + D
    for _ in 1:s
        φs = _double_phi(D, φs, F)
        D = 2D + D * D
    end
    Es = Id + D
    # The error of I + D is relative to I. If φ₀ is small, repeated squaring of φ₀ has a smaller error
    if s > 0 && maximum(abs ∘ _value, Es) < exp2(F(-s))
        for _ in 1:s
            E = E * E
        end
        Es = E
    end
    (Es, φs...)
end

# The functions φ₁(Z), ..., φₖ(Z) given φ = φₖ(Z), using φₖ₋₁(Z) = Zφₖ(Z) + I/(k-1)!
_lower_phi(Z, φ, ::Val{1}, ::Type) = (φ,)
function _lower_phi(Z, φ, ::Val{k}, ::Type{F}) where {k,F}
    (_lower_phi(Z, Z * φ + F(1 / factorial(k - 1)) * one(Z), Val(k - 1), F)..., φ)
end

# The functions φ₁(2Z), ..., φₖ(2Z) given φ₁(Z), ..., φₖ(Z) and D = Zφ₁(Z)
@inline function _double_phi(D, φs::NTuple{kmax,Any}, ::Type{F}) where {kmax,F}
    ntuple(Val(kmax)) do k
        S = D * φs[k] + 2φs[k] # The terms φₖ of φ₀φₖ and of the sum
        for j in 1:k-1
            S += F(1 / factorial(k - j)) * φs[j]
        end
        S * F(exp2(-k))
    end
end

## Shared ETDRK utilities ======================================================

abstract type AbstractETDRK <: AbstractIntegrator end

struct ETDRKCommon{F,LT,T}
    N::F
    linop::LT
    Ts::T
    supersample::Int
    h::T
end

function Base.getproperty(i::AbstractETDRK, s::Symbol)
    s ∈ fieldnames(typeof(i)) && return getfield(i, s)
    return getfield(getfield(i, :common), s)
end

# Validate arguments, compute substep h, and return φ-functions φ₀..φ_kmax at h.
function _etdrk_precompute(L, Ts, supersample, kmax)
    supersample ≥ 1 || throw(ArgumentError("supersample must be positive."))
    size(L, 1) == size(L, 2) || throw(ArgumentError("L must be a square matrix, got size $(size(L))."))
    h = float(Ts) / supersample
    Lf = float.(L)
    Lf, typeof(h)(Ts), h, _phi_functions(Lf * h, kmax)
end

# Generic supersample loop shared by all ETDRK callables.
# step_fn(y, t, N) -> y_next  (called once per substep)
function _etdrk_call(step_fn, integ::I, x, u, p, t, args...; Ts, supersample) where I
    (Ts == integ.Ts && supersample == integ.supersample) ||
        throw(ArgumentError(string(nameof(typeof(integ)), ": Ts and supersample are fixed at construction (precomputed matrices). Reconstruct with the new values.")))
    Nf, h = integ.N, integ.h
    N(xv, tv) = Nf(xv, u, p, tv, args...)
    y = x
    for _ in 1:supersample
        y = step_fn(y, t, N)
        t += h
    end
    return y
end

## ETDRK2 ======================================================================

"""
    f_discrete = ETDRK2(N, L, Ts; supersample = 1)

Discretize a semilinear continuous-time dynamics function using a 2nd-order exponential
Runge-Kutta method (ETD2RK, Cox & Matthews 2002) with sample time `Tₛ`.

The dynamics are assumed to have the semilinear form
```math
\\dot{x} = Lx + N(x, u, p, t)
```
where `L` is a constant linear operator (matrix-like operator) and `N` is the nonlinear remainder.

The matrix exponential `exp(L*h)` and φ-functions are precomputed once at construction
for the substep size `h = Ts / supersample`.

Exponential integrators exploit the exact linear solution, making them well-suited for
semilinear stiff systems where the stiffness originates from `L`.

"""
struct ETDRK2{F,LT,T,M} <: AbstractETDRK
    common::ETDRKCommon{F,LT,T}
    E::M    # exp(Lh)
    hφ₁::M  # h · φ₁(Lh)
    hφ₂::M  # h · φ₂(Lh)
end

function ETDRK2(N, L::AbstractMatrix, Ts; supersample::Integer = 1)
    Lf, Ts_f, h, phis = _etdrk_precompute(L, Ts, supersample, Val(2))
    ETDRK2(ETDRKCommon(N, Lf, Ts_f, supersample, h), phis[1], h .* phis[2], h .* phis[3])
end

function (integ::ETDRK2)(x, u, p, t, args...; Ts=integ.Ts, supersample=integ.supersample)
    (; h, E, hφ₁, hφ₂) = integ
    _etdrk_call(integ, x, u, p, t, args...; Ts, supersample) do y, t, N
        k1 = N(y, t)
        a  = E * y + hφ₁ * k1
        k2 = N(a, t + h)
        a + hφ₂ * (k2 - k1)
    end
end

## ETDRK3 ======================================================================

"""
    f_discrete = ETDRK3(N, L, Ts; supersample = 1)

Discretize a semilinear continuous-time dynamics function using a 3rd-order exponential
Runge-Kutta method (Krogstad 2005) with sample time `Tₛ`.

See [`ETDRK2`](@ref) for details on the interface and semilinear structure.

"""
struct ETDRK3{F,LT,T,M} <: AbstractETDRK
    common::ETDRKCommon{F,LT,T}
    E::M            # exp(Lh)
    E2::M           # exp(Lh/2)
    h2φ₁₂::M       # (h/2) · φ₁(Lh/2)
    h2φ₂::M        # 2h · φ₂(Lh)
    hφ₁m2φ₂::M     # h · (φ₁ - 2φ₂)
    hφ₁m3φ₂p4φ₃::M # h · (φ₁ - 3φ₂ + 4φ₃)
    h4φ₂m8φ₃::M    # h · (4φ₂ - 8φ₃)
    hmφ₂p4φ₃::M    # h · (-φ₂ + 4φ₃)
end

function ETDRK3(N, L::AbstractMatrix, Ts; supersample::Integer = 1)
    Lf, Ts_f, h, phis = _etdrk_precompute(L, Ts, supersample, Val(3))
    E, φ₁, φ₂, φ₃ = phis
    phis2 = _phi_functions(Lf * (h / 2), Val(1))
    E2, φ₁₂ = phis2
    ETDRK3(ETDRKCommon(N, Lf, Ts_f, supersample, h),
        E, E2,
        (h/2) .* φ₁₂, 2h .* φ₂,
        h .* (φ₁ .- 2 .* φ₂),
        h .* (φ₁ .- 3 .* φ₂ .+ 4 .* φ₃),
        h .* (4 .* φ₂ .- 8 .* φ₃),
        h .* (.- φ₂ .+ 4 .* φ₃))
end

function (integ::ETDRK3)(x, u, p, t, args...; Ts=integ.Ts, supersample=integ.supersample)
    (; h, E, E2, h2φ₁₂, h2φ₂, hφ₁m2φ₂, hφ₁m3φ₂p4φ₃, h4φ₂m8φ₃, hmφ₂p4φ₃) = integ
    _etdrk_call(integ, x, u, p, t, args...; Ts, supersample) do y, t, N
        k1 = N(y, t)
        u2 = E2 * y + h2φ₁₂ * k1
        k2 = N(u2, t + h/2)
        u3 = E * y + hφ₁m2φ₂ * k1 + h2φ₂ * k2
        k3 = N(u3, t + h)
        E * y + hφ₁m3φ₂p4φ₃ * k1 + h4φ₂m8φ₃ * k2 + hmφ₂p4φ₃ * k3
    end
end

## ETDRK4 ======================================================================

"""
    f_discrete = ETDRK4(N, L, Ts; supersample = 1)

Discretize a semilinear continuous-time dynamics function using a 4th-order exponential
Runge-Kutta method (ETD4RK, Cox & Matthews 2002) with sample time `Tₛ`.

See [`ETDRK2`](@ref) for details on the interface and semilinear structure.

In the limit `L → 0`, this method reduces to classical RK4.
"""
struct ETDRK4{F,LT,T,M} <: AbstractETDRK
    common::ETDRKCommon{F,LT,T}
    E::M            # exp(Lh)
    E2::M           # exp(Lh/2)
    h2φ₁₂::M       # (h/2) · φ₁(Lh/2)
    hφ₁m3φ₂p4φ₃::M # h · (φ₁ - 3φ₂ + 4φ₃)
    h2φ₂m4φ₃::M    # 2h · (φ₂ - 2φ₃)
    hmφ₂p4φ₃::M    # h · (-φ₂ + 4φ₃)
end

function ETDRK4(N, L::AbstractMatrix, Ts; supersample::Integer = 1)
    Lf, Ts_f, h, phis = _etdrk_precompute(L, Ts, supersample, Val(3))
    E, φ₁, φ₂, φ₃ = phis[1], phis[2], phis[3], phis[4]
    phis2 = _phi_functions(Lf * (h / 2), Val(1))
    E2, φ₁₂ = phis2[1], phis2[2]
    ETDRK4(ETDRKCommon(N, Lf, Ts_f, supersample, h),
        E, E2,
        (h/2) .* φ₁₂,
        h .* (φ₁ .- 3 .* φ₂ .+ 4 .* φ₃),
        2h .* (φ₂ .- 2 .* φ₃),
        h .* (.- φ₂ .+ 4 .* φ₃))
end

function (integ::ETDRK4)(x, u, p, t, args...; Ts=integ.Ts, supersample=integ.supersample)
    (; h, E, E2, h2φ₁₂, hφ₁m3φ₂p4φ₃, h2φ₂m4φ₃, hmφ₂p4φ₃) = integ
    _etdrk_call(integ, x, u, p, t, args...; Ts, supersample) do y, t, N
        k1 = N(y, t)
        u2 = E2 * y  + h2φ₁₂ * k1
        k2 = N(u2, t + h/2)
        u3 = E2 * y  + h2φ₁₂ * k2
        k3 = N(u3, t + h/2)
        u4 = E2 * u2 + h2φ₁₂ * (2 .* k3 .- k1)
        k4 = N(u4, t + h)
        E * y + hφ₁m3φ₂p4φ₃ * k1 + h2φ₂m4φ₃ * (k2 .+ k3) + hmφ₂p4φ₃ * k4
    end
end

## =============================================================================

function simple_mul!(C, A, B)
    @inbounds @fastmath for m ∈ axes(A,1), n ∈ axes(B,2)
        Cmn = zero(eltype(C))
        for k ∈ axes(A,2)
            Cmn += A[m,k] * B[k,n]
        end
        C[m,n] = Cmn
    end
end

simple_mul!(C::AbstractMatrix{Any}, A, B) = mul!(C,A,B)

function diffoperator(n, Ts::T, nodetype::typeof(gausslobatto)) where T
    τ, w = nodetype(n+1)
    τ = (big.(τ)[2:end] .+ 1) ./ 2
    A = τ.^(0:n-1)'.*(1:n)'
    B = τ.^(1:n)'
    T.((A/B) ./ Ts), T.(τ), w
end

function diffoperator(n, Ts::T, ::typeof(gaussradau) = gaussradau) where T
    τ, w = gaussradau(n)
    τ = reverse(-τ) # We reverse the nodes to get the representation that includes the end-point rather than the initial point
    τ = (big.(τ) .+ 1) ./ 2
    A = τ.^(0:n-1)'.*(1:n)'
    B = τ.^(1:n)'
    T.((A/B) ./ Ts), T.(τ), w
end

struct SimpleColloc{F,T,X,A,DT,TP,CT,NP,S,SX} <: AbstractIntegrator
    dyn::F
    Ts::T
    nx::Int
    x_inds::X
    a_inds::A
    nu::Int
    D::DT
    τ::TP
    abstol::Float64
    cache::CT
    nlproblem::NP
    solver::S
    residual::Bool
    scale_x::SX
end

function get_cache!(integ::SimpleColloc, x::AbstractArray{T}) where T#::Tuple{Vector{T}, Matrix{T}, Matrix{T}, Matrix{T}} where T
    return get_tmp(integ.cache[1], x), get_tmp(integ.cache[2], x), get_tmp(integ.cache[3], x), get_tmp(integ.cache[4], x)
end


"""
    SimpleColloc(dyn, Ts, nx, na, nu; n = 5, abstol = 1.0e-8, solver=SimpleNewtonRaphson(), residual=false)
    SimpleColloc(dyn, Ts, x_inds, a_inds, nu; n = 5, abstol = 1.0e-8, solver=SimpleNewtonRaphson(), residual=false)

A simple direct-collocation integrator that can be stepped manually, similar to the function returned by [`SeeToDee.Rk4`](@ref).

This integrator supports differential-algebraic equations (DAE), the dynamics is expected to be on either of the forms 
- `nx,na` provided: `(xz,u,p,t)->[ẋ; res]` where `xz` is a vector `[x; z]` contaning the differential state `x` and the algebraic variables `z` in this order. `res` is the algebraic residuals, and `u` is the control input. The algebraic residuals are thus assumed to be the last `na` elements of of the arrays returned by the dynamics (the convention used by ModelingToolkit).
- `x_inds, a_inds` provided: `(xz,u,p,t)->xzd` where `xzd[x_inds] = ẋ` and `xzd[a_inds] = res`.

The returned function has the signature `f_discrete : (x,u,p,t)->x(t+Tₛ)`.

Each call solves a nonlinear problem. If the solve returns an unsuccessful return code, a warning is emitted and the iterate returned by the solver is returned. Calling the integrator with the keyword argument `return_retcode = Val(true)` returns the tuple `(x(t+Tₛ), retcode)` instead, where `retcode` is the return code of the nonlinear solve, and no warning is emitted. The return type depends on the type of `return_retcode`; with the default solver, the call is type stable for both values. Exceptions thrown by the solver, e.g., a `SingularException` for a singular Jacobian, are not converted to return codes.

This integrator also supports a fully implicit form of the dynamics
```math
0 = F(ẋ, x, u, p, t)
```
When using this interface, the dynamics is called using an additional input `ẋ` as the first argument, and the return value is expected to be the residual of the entire state descriptor. To use the implicit form, pass `residual = true`.


A Gauss-Radau collocation method is used to discretize the dynamics. The resulting nonlinear problem is solved using (by default) a Newton-Raphson method. This method handles stiff dynamics.


# Arguments:
- `dyn`: Dynamics function (continuous time)
- `Ts`: Sample time
- `nx`: Number of differential state variables
- `na`: Number of algebraic variables
- `x_inds, a_inds`: If indices are provided instead of `nx` and `na`, the mass matrix is assumed to be diagonal, with ones located at `x_inds` and zeros at `a_inds`. For maximum efficiency, provide these indices as unit ranges or static arrays.
- `nu`: Number of inputs
- `n`: Number of collocation points. `n=2` corresponds to trapezoidal integration.
- `abstol`: Tolerance for the root finding algorithm
- `residual`: If `true` the dynamics function is assumed to return the residual of the entire state descriptor and have the signature `(ẋ, x, u, p, t) -> res`. This is sometimes called "fully implicit form".
- `solver`: Any compatible SciML Nonlinear solver to use for the root finding problem
- `scale_x`: If provided, the state variables are scaled by this vector before being passed to the nonlinear solver. This can improve convergence for states with very different magnitudes. The scaling is applied as `res .= res ./ scale_x` before being passed to the solver.

The step length may be changed at call time by passing the keyword argument `Ts`, i.e., `integ(x, u, p, t; Ts)`. The differentiation matrix and the collocation node times are then rescaled from the sample time used at construction; up to rounding errors, the result equals that of an integrator constructed with the new sample time.

# Extended help
- Super-sampling is not supported by this integrator, see [`SeeToDee.SuperSampler`](@ref).
"""
function SimpleColloc(dyn, Ts::T0, nx::Int, na::Int, args...; kwargs...) where T0 <: Real
    x_inds = 1:nx
    a_inds = nx+1:nx+na
    SimpleColloc(dyn, Ts, x_inds, a_inds, args...; kwargs...)
end

function SimpleColloc(dyn, Ts::T0, x_inds::AbstractVector{Int}, a_inds, nu::Int; n=5, abstol=1e-8, solver=SimpleNewtonRaphson(), residual=false, nodetype=gaussradau, scale_x=nothing) where T0 <: Real
    T = float(T0)
    D, τ = diffoperator(n, float(Ts), nodetype)
    nx = length(x_inds)
    na = length(a_inds)
    cv = zeros(T, (nx+na)*n)
    x = zeros(T, nx+na, n)
    ẋ = zeros(T, nx+na, n)
    cache = (DiffCache(cv, levels=2), DiffCache(x, levels=2), DiffCache(ẋ, levels=2), DiffCache(copy(x), levels=2))

    problem = NonlinearProblem{false}(coldyn,x,SciMLBase.NullParameters())

    SimpleColloc(dyn, float(Ts), nx, x_inds, a_inds, nu, T.(D), T.(τ*Ts), abstol, cache, problem, solver, residual, scale_x)
end

function coldyn(xv::AbstractArray{T}, (integ, x0, u, p, t, Ts, args...)) where T
    (; dyn, x_inds, a_inds, D, τ, residual) = integ
    nx, na = length(x_inds), length(a_inds)
    cv, x_cache, ẋ, x = get_cache!(integ, xv)

    # @show typeof(cv)
    # println()
    # @show typeof(x_cache)
    # println()
    # @show typeof(ẋ)
    # println()
    # @show typeof(x)
    # println("\n"^3)
    # x = reshape(xv, nx+na, :)#::Matrix{T} # Use cache of correct size instead to avoid allocations
    copyto!(x, xv) # Reshape but allocation free

    n_c = length(τ)
    inds_c      = x_inds
    inds_x      = x_inds
    inds_alg    = a_inds

    x_cache .= x .- x0
    # ẋ = reshape(cv, nx+na, n_c) # This renames cv to ẋ
    simple_mul!(ẋ, x_cache, D') # Applying the diff operator computes ẋ
    # D and τ are computed for the step length integ.Ts, the differentiation matrix scales as 1/Ts and the node times as Ts
    Ts_ratio = Ts / integ.Ts
    isone(Ts_ratio) || (ẋ ./= Ts_ratio)
    copyto!(cv, ẋ) # This renames ẋ back to cv

    allinds = 1:(nx+na)
    if residual
        @views for k in 1:n_c
            res          = dyn(ẋ[:,k], x[:,k], u, p, t+Ts_ratio*τ[k], args...)
            if integ.scale_x === nothing
                cv[allinds] .= res
            else
                cv[allinds] .= res ./ integ.scale_x
            end
            allinds      = allinds .+ (nx+na)
        end
    else
        @views for k in 1:n_c
            temp_dyn      = dyn(x[:,k], u, p, t+Ts_ratio*τ[k], args...)
            cv[inds_c]  .-= temp_dyn[inds_x]
            inds_c        = inds_c .+ (nx+na)

            cv[inds_alg] .=  temp_dyn[a_inds]
            inds_alg      = inds_alg .+ (nx+na)
            if integ.scale_x !== nothing
                cv[allinds] ./= integ.scale_x
                allinds      = allinds .+ (nx+na)
            end
        end
    end
    if cv isa Base.ReinterpretArray
        copy(cv)
    else
        cv
    end
end

function (integ::SimpleColloc)(x0::T, u, p, t, args...; Ts = nothing, abstol=integ.abstol, return_retcode::Val=Val(false), kwargs...) where T
    Ts_step = Ts === nothing ? integ.Ts : oftype(integ.Ts, Ts)
    iszero(Ts_step) && throw(ArgumentError("Ts must be nonzero"))
    nx, na = length(integ.x_inds), length(integ.a_inds)
    n_c = length(integ.τ)
    _, _, _, u00 = get_cache!(integ, x0)
    u0 = vec(u00)
    nx0 = length(x0)
    for i = 1:nx0, j = 1:n_c
        u0[i + (j-1)*nx0] = x0[i]
    end
    problem = SciMLBase.remake(integ.nlproblem, u0=u0,p=(integ, x0, u, p, t, Ts_step, args...))
    solution = solve(problem, integ.solver; abstol, kwargs...)
    if return_retcode isa Val{false} && !SciMLBase.successful_retcode(solution)
        @warn "Nonlinear solve failed to converge" solution.retcode
    end
    x::T = @views T(solution.u[end-nx-na+1:end])
    _step_result(return_retcode, x, solution.retcode)
end


"""
    initialize(integ, x0, u, p, t = 0.0; solver=integ.solver, abstol=integ.abstol, return_retcode=Val(false))

Given the differential state variables in `x0`, initialize the algebraic variables by solving the nonlinear problem `f(x,u,p,t)[integ.a_inds] = 0` for the entries `integ.a_inds` of `x` using the provided solver.

If the integrator uses the fully implicit form (`residual = true`), the algebraic residuals are the elements `a_inds` of `F(ẋ, x, u, p, t)` evaluated with `ẋ = 0`. The algebraic residuals are thus assumed not to depend on `ẋ`.

With `return_retcode = Val(true)`, the tuple `(x0, retcode)` is returned, where `retcode` is the `SciMLBase.ReturnCode` of the nonlinear solve. If the algebraic equations already hold at `x0` to within `abstol`, no problem is solved and `retcode` is `ReturnCode.Success`.

# Arguments:
- `integ`: An intergrator like [`SeeToDee.SimpleColloc`](@ref)
- `x0`: Initial state descriptor (differential and algebraic variables, where the algebraic variables are the entries `integ.a_inds`). `x0` may be an immutable static vector; it is not modified. For an immutable static vector, the element type of the result is the promotion of the element types of `x0` and of the solution.
"""
function initialize(integ, x0, u, p, t=0.0, args...; solver = integ.solver, abstol = integ.abstol, return_retcode::Val = Val(false))
    (; dyn) = integ
    x0 = copy(x0)
    alginds = integ.a_inds
    residual = hasproperty(integ, :residual) && integ.residual
    evaldyn = if residual
        x -> dyn(zero(x), x, u, p, t, args...)
    else
        x -> dyn(x, u, p, t, args...)
    end
    res0 = evaldyn(x0)
    norm(res0[alginds]) < abstol && return _step_result(return_retcode, x0, SciMLBase.ReturnCode.Success)
    res = (z, _) -> evaldyn(_with_entries(_mutability(x0), x0, alginds, z))[alginds]
    problem = NonlinearProblem(res, x0[alginds], p)
    solution = solve(problem, solver; abstol)
    x = _set_entries(_mutability(x0), x0, alginds, solution.u)
    _initialize_result(return_retcode, x, solution)
end

# `x` with the entries `inds` replaced by the entries of `z`, of element type `eltype(z)`, e.g.,
# dual numbers during the Jacobian evaluation of the solver. A mutable `x` is copied, an
# immutable static vector is constructed anew.
function _with_entries(::Val{true}, x, inds, z)
    xT = eltype(z).(x)
    xT[inds] .= z
    xT
end
_with_entries(::Val{false}, x::StaticVector, inds, z) = _replace_static(x, inds, z, eltype(z))

# The result of initialize: `x` (a copy of the input) with the entries `inds` replaced by `z`.
# A mutable `x` keeps its element type.
_set_entries(::Val{true}, x, inds, z) = (x[inds] .= z; x)
_set_entries(::Val{false}, x::StaticVector, inds, z) =
    _replace_static(x, inds, z, promote_type(eltype(x), eltype(z)))

function _replace_static(x::StaticVector, inds, z, ::Type{T}) where T
    m = copyto!(similar(x, T), x)
    if inds isa AbstractVector{Bool}
        j = 0
        for i in eachindex(inds)
            inds[i] && (m[i] = z[j += 1])
        end
    else
        for (j, i) in enumerate(inds)
            m[i] = z[j]
        end
    end
    similar_type(x, T)(m)
end


## =============================================================================

struct Trapezoidal{F,T,X,A,NP,S,SX} <: AbstractIntegrator
    dyn::F
    Ts::T
    nx::Int
    x_inds::X
    a_inds::A
    nu::Int
    abstol::Float64
    nlproblem::NP
    solver::S
    residual::Bool
    scale_x::SX
end


"""
    Trapezoidal(dyn, Ts, nx, na, nu; abstol = 1.0e-8, solver=SimpleNewtonRaphson(), residual=false)
    Trapezoidal(dyn, Ts, x_inds, a_inds, nu; abstol = 1.0e-8, solver=SimpleNewtonRaphson(), residual=false)

A simple trapezoidal integrator that can be stepped manually, similar to the function returned by [`SeeToDee.Rk4`](@ref).

This integrator supports differential-algebraic equations (DAE), the dynamics is expected to be on either of the forms 
- `nx,na` provided: `(xz,u,p,t)->[ẋ; res]` where `xz` is a vector `[x; z]` contaning the differential state `x` and the algebraic variables `z` in this order. `res` is the algebraic residuals, and `u` is the control input. The algebraic residuals are thus assumed to be the last `na` elements of of the arrays returned by the dynamics (the convention used by ModelingToolkit).
- `x_inds, a_inds` provided: `(xz,u,p,t)->xzd` where `xzd[x_inds] = ẋ` and `xzd[a_inds] = res`.

The returned function has the signature `f_discrete : (x,u,p,t)->x(t+Tₛ)`.

Each call solves a nonlinear problem. If the solve returns an unsuccessful return code, a warning is emitted, at most 10 times per integrator type, and the iterate returned by the solver is returned. Calling the integrator with the keyword argument `return_retcode = Val(true)` returns the tuple `(x(t+Tₛ), retcode)` instead, where `retcode` is the return code of the nonlinear solve, and no warning is emitted. The return type depends on the type of `return_retcode`; with the default solver, the call is type stable for both values. Exceptions thrown by the solver, e.g., a `SingularException` for a singular Jacobian, are not converted to return codes.

This integrator also supports a fully implicit form of the dynamics
```math
0 = F(ẋ, x, u, p, t)
```
When using this interface, the dynamics is called using an additional input `ẋ` as the first argument, and the return value is expected to be the residual of the entire state descriptor. To use the implicit form, pass `residual = true`. With ``x_0 = x(t)``, ``x_1 = x(t+T_s)`` and ``ẋ = (x_1 - x_0)/T_s``, the rows `x_inds` of the residual solved for are ``\\tfrac{1}{2}\\big(F(ẋ, x_0, u, p, t) + F(ẋ, x_1, u, p, t+T_s)\\big)`` and the rows `a_inds` are ``F(ẋ, x_1, u, p, t+T_s)``. The algebraic residuals are thus assumed to be located in the rows `a_inds` (the last `na` elements when `nx, na` are provided). For dynamics of the form ``M ẋ = f(x, u, p, t)`` with a constant matrix ``M``, this coincides with the trapezoidal rule ``M (x_1 - x_0) = \\tfrac{T_s}{2}\\big(f(x_0, u, p, t) + f(x_1, u, p, t+T_s)\\big)``. If a nonsingular ``M`` depends on ``x``, the method is second-order accurate but not identical to the trapezoidal rule applied to ``ẋ = M^{-1} f``. For DAEs of higher index, the algebraic variables may be computed with lower accuracy.

# Arguments:
- `dyn`: Dynamics function (continuous time)
- `Ts`: Sample time
- `nx`: Number of differential state variables
- `na`: Number of algebraic variables
- `x_inds, a_inds`: If indices are provided instead of `nx` and `na`, the mass matrix is assumed to be diagonal, with ones located at `x_inds` and zeros at `a_inds`. For maximum efficiency, provide these indices as unit ranges or static arrays.
- `nu`: Number of inputs
- `abstol`: Tolerance for the root finding algorithm
- `residual`: If `true` the dynamics function is assumed to return the residual of the entire state descriptor and have the signature `(ẋ, x, u, p, t) -> res`. This is sometimes called "fully implicit form".
- `solver`: Any compatible SciML Nonlinear solver to use for the root finding problem
- `scale_x`: If provided, the residual is scaled by this vector before being passed to the nonlinear solver, `res ./ scale_x`. This can help with convergence if the state variables have very different magnitudes.
- `inplace`: If `true` (default), the nonlinear problem is formulated in place when the state is mutable according to `ArrayInterface.ismutable`. For an immutable state, e.g., an `SVector`, the out-of-place formulation is used irrespective of this option.

# Extended help
- Super-sampling is not supported by this integrator, see [`SeeToDee.SuperSampler`](@ref).
"""
function Trapezoidal(dyn, Ts::T0, nx::Int, na::Int, args...; kwargs...) where T0 <: Real
    x_inds = 1:nx
    a_inds = nx+1:nx+na
    Trapezoidal(dyn, Ts, x_inds, a_inds, args...; kwargs...)
end

function Trapezoidal(dyn, Ts::T0, x_inds::AbstractVector{Int}, a_inds, nu::Int; abstol=1e-8, solver=SimpleNewtonRaphson(), residual=false, inplace=true, scale_x=nothing) where T0 <: Real
    T = float(T0)
    nx = length(x_inds)
    na = length(a_inds)
    x = SVector(zeros(T, nx+na)...)

    if inplace
        problem = NonlinearProblem{true}(coldyn_trapz,x,SciMLBase.NullParameters())
    else
        problem = NonlinearProblem{false}(coldyn_trapz_oop,x,SciMLBase.NullParameters())
    end

    Trapezoidal(dyn, Ts, nx, x_inds, a_inds, nu, abstol, problem, solver, residual, scale_x)
end

# The nonlinear problem of one step of Trapezoidal and BackwardEuler. An in-place problem requires
# a mutable initial guess, the out-of-place residual `f_oop` is therefore used for an immutable x0.
_step_problem(::Val{true}, nlproblem, f_oop, x0, p) = SciMLBase.remake(nlproblem; u0=x0, p)
_step_problem(::Val{false}, nlproblem, f_oop, x0, p) = NonlinearProblem{false}(f_oop, x0, p)

# Converts `y`, e.g., the array returned by the dynamics, to an SArray of the same size as a static
# state `x`. `y` may be a vector if `x` is a matrix. The result does not share memory with `y`.
_static_like(x, y) = y
_static_like(x::StaticArray, y) = similar_type(SArray, eltype(y), Size(x))(y)
_static_like(x::StaticArray, y::StaticArray) = similar_type(SArray, eltype(y), Size(x))(Tuple(y))

# For a static matrix-valued state `x`, `scale_x` contains one element per row or one per state variable.
_scale_residual(x, res, ::Nothing) = res
_scale_residual(::StaticArray, res, ::Nothing) = res
_scale_residual(x, res, scale_x) = res ./ scale_x
_scale_residual(x::StaticArray, res, scale_x) =
    length(scale_x) == length(x) ? res ./ _static_like(x, scale_x) : _static_like(x, res ./ scale_x)

# Residual of the out-of-place integrators in the order of the state descriptor: the rows
# `a_inds` are taken from `ra` and the remaining rows from `rx`.
function _assemble_residual(rx, ra, a_inds)
    T = promote_type(eltype(rx), eltype(ra))
    isempty(a_inds) && eltype(rx) === T && return rx
    if rx isa StaticArray
        res = copyto!(similar(rx, T), rx)
        _copy_entries!(res, ra, a_inds)
        return similar_type(rx, T)(res)
    end
    _assemble_residual(_mutability(rx), rx, ra, a_inds, T)
end
_copy_entries!(res, ra, inds) = (for i in inds; res[i] = ra[i]; end; res)
_copy_entries!(res, ra, mask::AbstractVector{Bool}) = (for i in eachindex(mask); mask[i] && (res[i] = ra[i]); end; res)
function _assemble_residual(::Val{true}, rx, ra, a_inds, ::Type{T}) where T
    res = copyto!(similar(rx, T), rx)
    _copy_entries!(res, ra, a_inds)
    res
end
function _assemble_residual(::Val{false}, rx, ra, a_inds, ::Type{T}) where T
    res = collect(T, rx)
    _copy_entries!(res, ra, a_inds)
    res
end

# Converts x0 to the element type of ẋ, e.g., dual numbers during the Jacobian evaluation of the nonlinear solver
_promote_eltype(x0, ẋ) = eltype(x0) === eltype(ẋ) ? x0 : eltype(ẋ).(x0)

function coldyn_trapz(res, x::AbstractArray{T}, (integ, x0, u, p, t, Ts, args...)) where T
    (; dyn, x_inds, a_inds, residual) = integ

    x1 = x isa MVector ? SVector(x) : x

    if residual
        # Fully implicit form, see the docstring of Trapezoidal
        ẋ = (x1 .- x0) ./ Ts
        r0 = dyn(ẋ, _promote_eltype(x0, ẋ), u, p, t, args...)
        # The rows of r0 are stored before the second evaluation, since dyn may return the same array in both calls
        if isempty(a_inds)
            res .= r0 ./ 2
            r1 = dyn(ẋ, x1, u, p, t+Ts, args...)
            res .+= r1 ./ 2
        else
            @views res[x_inds] .= r0[x_inds] ./ 2
            r1 = dyn(ẋ, x1, u, p, t+Ts, args...)
            @views res[x_inds] .+= r1[x_inds] ./ 2
            @views res[a_inds] .= r1[a_inds]
        end
    else
        f0 = dyn(x0, u, p, t, args...)
        # The contribution of f0 is stored before the second evaluation, since dyn may return the same array in both calls
        if isempty(a_inds)
            res .= x0 .- x1 .+ (Ts/2) .* f0
            f1 = dyn(x1, u, p, t+Ts, args...)
            res .+= (Ts/2) .* f1
        else
            @views res[x_inds] .= x0[x_inds] .- x1[x_inds] .+ (Ts/2) .* f0[x_inds]
            f1 = dyn(x1, u, p, t+Ts, args...)
            @views res[x_inds] .+= (Ts/2) .* f1[x_inds]
            @views res[a_inds] .= f1[a_inds]
        end
    end
    if integ.scale_x !== nothing
        res .= res ./ integ.scale_x
    end
    res
end

function coldyn_trapz_oop(x::AbstractArray{T}, (integ, x0, u, p, t, Ts, args...)) where T
    (; dyn, a_inds, residual) = integ

    # The contribution of the first evaluation of dyn is stored in a new array before the second
    # evaluation, since dyn may return the same array in both calls
    if residual
        # Fully implicit form, see the docstring of Trapezoidal
        ẋ = (x .- x0) ./ Ts
        r0h = _static_like(x, dyn(ẋ, _promote_eltype(x0, ẋ), u, p, t, args...)) ./ 2
        r1 = _static_like(x, dyn(ẋ, x, u, p, t+Ts, args...))
        res = _assemble_residual(r0h .+ r1 ./ 2, r1, a_inds)
    else
        f0h = (Ts/2) .* _static_like(x, dyn(x0, u, p, t, args...))
        f1 = _static_like(x, dyn(x, u, p, t+Ts, args...))
        res = _assemble_residual(x0 .- x .+ f0h .+ (Ts/2) .* f1, f1, a_inds)
    end
    _scale_residual(x, res, integ.scale_x)
end

function (integ::Trapezoidal)(x0::T, u, p, t, args...; Ts = integ.Ts, abstol=integ.abstol, return_retcode::Val=Val(false)) where T
    problem = _step_problem(_mutability(x0), integ.nlproblem, coldyn_trapz_oop, x0, (integ, x0, u, p, t, Ts, args...))
    solution = solve(problem, integ.solver; abstol)
    if return_retcode isa Val{false} && !SciMLBase.successful_retcode(solution)
        @warn "Nonlinear solve failed to converge" solution.retcode maxlog=10
    end
    x::T = T(solution.u)
    _step_result(return_retcode, x, solution.retcode)
end

# ===============================================================================

struct BackwardEuler{F,T,X,A,NP,S,SX} <: AbstractIntegrator
    dyn::F
    Ts::T
    nx::Int
    x_inds::X
    a_inds::A
    nu::Int
    abstol::Float64
    nlproblem::NP
    solver::S
    residual::Bool
    scale_x::SX
end


"""
    BackwardEuler(dyn, Ts, nx, na, nu; abstol = 1.0e-8, solver=SimpleNewtonRaphson(), residual=false)
    BackwardEuler(dyn, Ts, x_inds, a_inds, nu; abstol = 1.0e-8, solver=SimpleNewtonRaphson(), residual=false)

A simple backward Euler integrator that can be stepped manually.

This integrator supports differential-algebraic equations (DAE), the dynamics is expected to be on either of the forms
- `nx,na` provided: `(xz,u,p,t)->[ẋ; res]` where `xz` is a vector `[x; z]` contaning the differential state `x` and the algebraic variables `z` in this order. `res` is the algebraic residuals, and `u` is the control input. The algebraic residuals are thus assumed to be the last `na` elements of of the arrays returned by the dynamics (the convention used by ModelingToolkit).
- `x_inds, a_inds` provided: `(xz,u,p,t)->xzd` where `xzd[x_inds] = ẋ` and `xzd[a_inds] = res`.

The returned function has the signature `f_discrete : (x,u,p,t)->x(t+Tₛ)`.

Each call solves a nonlinear problem. If the solve returns an unsuccessful return code, a warning is emitted, at most 10 times per integrator type, and the iterate returned by the solver is returned. Calling the integrator with the keyword argument `return_retcode = Val(true)` returns the tuple `(x(t+Tₛ), retcode)` instead, where `retcode` is the return code of the nonlinear solve, and no warning is emitted. The return type depends on the type of `return_retcode`; with the default solver, the call is type stable for both values. Exceptions thrown by the solver, e.g., a `SingularException` for a singular Jacobian, are not converted to return codes.

This integrator also supports a fully implicit form of the dynamics
```math
0 = F(ẋ, x, u, p, t)
```
When using this interface, the dynamics is called using an additional input `ẋ` as the first argument, and the return value is expected to be the residual of the entire state descriptor. To use the implicit form, pass `residual = true`.

# Arguments:
- `dyn`: Dynamics function (continuous time)
- `Ts`: Sample time
- `nx`: Number of differential state variables
- `na`: Number of algebraic variables
- `x_inds, a_inds`: If indices are provided instead of `nx` and `na`, the mass matrix is assumed to be diagonal, with ones located at `x_inds` and zeros at `a_inds`. For maximum efficiency, provide these indices as unit ranges or static arrays.
- `nu`: Number of inputs
- `abstol`: Tolerance for the root finding algorithm
- `residual`: If `true` the dynamics function is assumed to return the residual of the entire state descriptor and have the signature `(ẋ, x, u, p, t) -> res`. This is sometimes called "fully implicit form".
- `solver`: Any compatible SciML Nonlinear solver to use for the root finding problem
- `scale_x`: If provided, the residual is scaled by this vector before being passed to the nonlinear solver, `res ./ scale_x`. This can help with convergence if the state variables have very different magnitudes.
- `inplace`: If `true` (default), the nonlinear problem is formulated in place when the state is mutable according to `ArrayInterface.ismutable`. For an immutable state, e.g., an `SVector`, the out-of-place formulation is used irrespective of this option.

# Notes
The backward Euler method is a first-order implicit method that is unconditionally stable (A-stable), making it suitable for stiff problems. The method solves:
```math
x(t+Tₛ) = x(t) + Tₛ \\cdot f(x(t+Tₛ), u, p, t+Tₛ)
```
This requires solving a nonlinear system at each step, but provides better stability properties than explicit methods like ForwardEuler, especially for stiff dynamics. It is simpler and cheaper per iteration than Trapezoidal (only one dynamics evaluation per solve vs. two), but is only first-order accurate compared to Trapezoidal's second-order accuracy.

# Extended help
- Super-sampling is not supported by this integrator, see [`SeeToDee.SuperSampler`](@ref).
"""
function BackwardEuler(dyn, Ts::T0, nx::Int, na::Int, args...; kwargs...) where T0 <: Real
    x_inds = 1:nx
    a_inds = nx+1:nx+na
    BackwardEuler(dyn, Ts, x_inds, a_inds, args...; kwargs...)
end

function BackwardEuler(dyn, Ts::T0, x_inds::AbstractVector{Int}, a_inds, nu::Int; abstol=1e-8, solver=SimpleNewtonRaphson(), residual=false, inplace=true, scale_x=nothing) where T0 <: Real
    T = float(T0)
    nx = length(x_inds)
    na = length(a_inds)
    x = SVector(zeros(T, nx+na)...)

    if inplace
        problem = NonlinearProblem{true}(coldyn_backeuler,x,SciMLBase.NullParameters())
    else
        problem = NonlinearProblem{false}(coldyn_backeuler_oop,x,SciMLBase.NullParameters())
    end

    BackwardEuler(dyn, Ts, nx, x_inds, a_inds, nu, abstol, problem, solver, residual, scale_x)
end

function coldyn_backeuler(res, x::AbstractArray{T}, (integ, x0, u, p, t, Ts, args...)) where T
    (; dyn, x_inds, a_inds, residual) = integ

    x1 = x isa MVector ? SVector(x) : x

    if residual
        # Fully implicit form: residual = F(ẋ, x, u, p, t+Ts)
        # where ẋ = (x - x0) / Ts
        ẋ = (x1 .- x0) ./ Ts
        res_temp = dyn(ẋ, x1, u, p, t+Ts, args...)
        res .= res_temp
    else
        # Standard form: f(x, u, p, t) -> ẋ
        f1 = dyn(x1, u, p, t+Ts, args...) # We can get significantly more accurate w.r.t. intergation of time dependent functions by evaluating at t+Ts/2 instead of t+Ts
        if isempty(a_inds)
            res .= x0 .- x1 .+ Ts .* f1
        else
            @views res[x_inds] .= x0[x_inds] .- x1[x_inds] .+ Ts .* f1[x_inds]
            @views res[a_inds] .= f1[a_inds]
        end
    end
    if integ.scale_x !== nothing
        res .= res ./ integ.scale_x
    end
    res
end

function coldyn_backeuler_oop(x::AbstractArray{T}, (integ, x0, u, p, t, Ts, args...)) where T
    (; dyn, a_inds, residual) = integ

    if residual
        # Fully implicit form
        ẋ = (x .- x0) ./ Ts
        res = _static_like(x, dyn(ẋ, x, u, p, t+Ts, args...))
    else
        # Standard form
        f1 = _static_like(x, dyn(x, u, p, t+Ts, args...))
        res = _assemble_residual(x0 .- x .+ Ts .* f1, f1, a_inds)
    end
    _scale_residual(x, res, integ.scale_x)
end

function (integ::BackwardEuler)(x0::T, u, p, t, args...; Ts = integ.Ts, abstol=integ.abstol, return_retcode::Val=Val(false)) where T
    problem = _step_problem(_mutability(x0), integ.nlproblem, coldyn_backeuler_oop, x0, (integ, x0, u, p, t, Ts, args...))
    solution = solve(problem, integ.solver; abstol)
    if return_retcode isa Val{false} && !SciMLBase.successful_retcode(solution)
        @warn "Nonlinear solve failed to converge" solution.retcode maxlog=10
    end
    x::T = T(solution.u)
    _step_result(return_retcode, x, solution.retcode)
end

# ===============================================================================
"""
    f_discrete = RKC2(f, Ts; supersample=1, stages=nothing, L_est=nothing, eta=0.05)

Discretize a continuous-time dynamics function `f` using a second-order stabilized explicit
Runge–Kutta–Chebyshev (RKC2) method with sample time `Tₛ`.

* `f` must have the signature `f(x, u, p, t) -> ẋ`.
* The returned callable `f_discrete(x,u,p,t; Ts=Ts_override)` advances one step to `x(t+Tₛ)`.
* `supersample` = number of internal substeps per call (keeps `u` constant inside the step).
* `stages` = number of Chebyshev stages `m`. If not provided, it is chosen from `L_est`.
* `L_est` = estimate of the spectral radius of the Jacobian (or diffusion operator) over the step;
  if given (and `stages` not given), we pick `m` large enough so the step is stable.
* `eta` = damping parameter in (0,1); 0.05–0.1 are common. Larger `eta` slightly shortens
  the stability interval but improves internal stability.

Notes
-----
• This is an *explicit stabilized* method: very effective when stiffness is mostly dissipative
  (eigenvalues with large negative real parts, e.g., diffusion/semi-discrete parabolic PDEs).
  It is *not* a general cure for oscillatory stiffness (strong imaginary spectrum).

• If called with `StaticArrays`, the method is allocation free.
"""
struct RKC2{F,T<:Real}
    f::F
    Ts::T
    supersample::Int
    stages::Int
    eta::T
    a::Vector{T}
    b::Vector{T}
    w0::T
    w1::T
    μ::Vector{T}
    ν::Vector{T}
    κ::Vector{T}
end


function RKC2(f, Ts; supersample::Integer=1,
            stages::Union{Nothing,Int}=nothing,
            L_est::Union{Nothing,Real}=nothing,
            eta::Real=0.05)
    
    # Automatically choose the number of stages if not provided
    s = _rkc2_choose_stages(stages, L_est, Ts, eta)
    
    # Promote Ts and eta to a common floating-point type
    Ty = promote_type(typeof(Ts), typeof(eta))

    @assert s ≥ 2 "RKC2 requires s ≥ 2 stages"

    eps = 2eta
    # --- Chebyshev helper values at w0 ---------------------------------------
    # Shift parameter with damping (w0 = 1 + eps/s^2)
    w0 = 1 + eps / (s^2)

    # Recurrences to compute T_j(w0), T'_j(w0), T''_j(w0) for j = 0..s
    T   = zeros(Ty, s+1)     # T_j(w0)
    Td  = similar(T)                  # T'_j(w0)
    Tdd = similar(T)                  # T''_j(w0)

    T[1]  = 1         # T0
    T[2]  = w0        # T1
    Td[1] = 0         # T0'
    Td[2] = 1         # T1'
    Tdd[1]= 0         # T0''
    Tdd[2]= 0         # T1''

    @inbounds for j in 3:(s+1)
        # Chebyshev first kind: T_j = 2 x T_{j-1} - T_{j-2}
        T[j]   = 2*w0*T[j-1] - T[j-2]
        # Derivatives by differentiating the recurrence
        Td[j]  = 2*T[j-1] + 2*w0*Td[j-1] - Td[j-2]
        Tdd[j] = 4*Td[j-1] + 2*w0*Tdd[j-1] - Tdd[j-2]
    end

    # Indexing note: arrays are 1-based, but our polynomial degree is (j-1)
    # so T[j] corresponds to T_{j-1}(w0). To read, define a small accessor:
    Tj(j)   = T[j+1]    # -> T_j(w0)
    Tdj(j)  = Td[j+1]   # -> T'_j(w0)
    Tddj(j) = Tdd[j+1]  # -> T''_j(w0)

    # Global scaling for the stability polynomial of degree s:
    # w1 = T'_s(w0) / T''_s(w0)
    w1 = Tdj(s) / Tddj(s)

    # --- Coefficients a_j, b_j for internal stage polynomials R_j ------------
    # For j ≥ 2: b_j = T''_j(w0) / (T'_j(w0))^2  and a_j = 1 - b_j*T_j(w0)
    b = zeros(Ty, s+1)  # we'll use indices 0..s (store at b[j+1])
    a = similar(b)
    μ = similar(b)
    ν = similar(b)
    κ = similar(b)

    # Compute b₂ first, then set b₀ = b₁ = b₂ as usually recommended.
    b2 = Tddj(2) / (Tdj(2)^2)
    b[1] = b2  # j=0
    b[2] = b2  # j=1
    for j in 2:s
        b[j+1] = Tddj(j) / (Tdj(j)^2)
    end
    for j in 0:s
        a[j+1] = 1 - b[j+1]*Tj(j)
    end

    # For i = 2..s:
    # μ_i = 2*b_i*w1 / b_{i-1}
    # ν_i = 2*b_i*w0 / b_{i-1}
    # κ_i = - b_i / b_{i-2}
    for i = 2:s
        μ[i] = (2*b[1+i]*w1) / b[i]
        ν[i] = (2*b[1+i]*w0) / b[i]
        κ[i] = - b[1+i] / b[1+i-2]
    end

    return RKC2{typeof(f), Ty}(f, Ty(Ts), supersample, s, Ty(eta), a, b, w0, w1, μ, ν, κ)
end

@inline function _rkc2_choose_stages(stages, L_est, Ts, eta)
    if stages !== nothing
        # User provided the number of stages
        return max(2, stages)
    elseif L_est !== nothing
        # Estimate stages based on stability interval
        # ℓ ≈ 2(1 - 2η/3)m^2
        c = 2 * (1 - (2/3)*eta)
        m_float = sqrt(max(0, Ts * float(L_est)) / max(eps(Float64), c)) + 1
        m = ceil(Int, m_float)
        return max(2, m)
    else
        # Default fallback
        return 10
    end
end


function rkc2_step(integ, x, u, p, t, Ts, args...)
    (; f, stages, a, b, w0, w1, μ, ν, κ) = integ
    s = stages

    g_prevprev = x
    f0 = f(x, u, p, t, args...)

    c_prevprev = 0.0      # c_0
    c_prev     = b[2]*w1  # c_1

    # g₁ = g₀ + b₁*w1*h*f(g₀)   (with b₁ = b₂)
    g_prev = x .+ (b[2]*w1*Ts) .* f0

    for i in 2:s
        gi = x .+ ν[i] .* (g_prev .- x) .+ κ[i] .* (g_prevprev .- x) .+
             (μ[i]*Ts) .* (f(g_prev, u, p, t+c_prev*Ts, args...) .- a[i].*f0)
        ci = ν[i]*c_prev + κ[i]*c_prevprev + μ[i]*(1 - a[i]) 
        g_prevprev, g_prev = g_prev, gi
        c_prevprev, c_prev = c_prev, ci
    end

    return g_prev  # g_s
end


function (integ::RKC2)(x, u, p, t, args...; Ts::Union{Nothing,Real}=nothing)
    Ts_eff = Ts === nothing ? integ.Ts : Ts
    h = Ts_eff / integ.supersample
    @inbounds for k in 1:integ.supersample
        x = rkc2_step(integ, x, u, p, t + (k-1)*h, h, args...)
    end
    return x
end


include("partially_linear.jl")

end
