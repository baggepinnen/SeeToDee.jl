module PartiallyLinearTests # Separate namespace, since the file defines constants
using SeeToDee, StaticArrays, LinearAlgebra, ForwardDiff, Test, JET
import SeeToDee: ExponentialEuler, StrangSplitting, partially_linear_form

# Two masses with a cubic spring and friction, position and velocity. The input enters linearly, and in the friction
const A = SA[0.0 0 1 0; 0 0 0 1; -2 2 -0.1 0; 2 -2 0 -0.1]
const B = SA[0.0 0; 0 0; -1 0; 1 -1]
const V = SA[1.0 0; -1 0; 0 0; 0 1]
const Bw = SA[0.0; 0; 1; 0;;]
const W = SA[0.0 0.3]
φ(z, u, p, t) = SA[5z[1]^3, (1 + u[1]^2)*tanh(3z[2])*(1 + sin(t))]
c(u, p, t) = SA[0, 0, u[1]*cos(t), 0.1]
f(x, u, p, t, w = SA[0.0]) = A*x + c(u, p, t) + Bw*w + B*φ(V'x + W'w, u, p, t)
const x = SA[0.5, -0.1, 0.3, 0.2]
const u, w, t = SA[0.7], SA[0.4], 0.3
const kwargs = (; c, Bw, W)

@testset "exponential and integral" begin
    for M in (A, 100A, 0A, SA[0.0 1; 0 0], Matrix(A), Float32.(A)), h in (0.1, 2.0)
        T = eltype(M)
        n = size(M, 1)
        E, G = SeeToDee._exp_and_integral(M, T(h))
        X = exp([Matrix{Float64}(M) I; zeros(n, 2n)]*T(h))
        @test E ≈ X[1:n, 1:n] rtol = 1e4*eps(T)
        @test G ≈ X[1:n, n+1:2n] rtol = 1e4*eps(T)
        @test eltype(E) == eltype(G) == T
        @test (E isa SMatrix) == (G isa SMatrix) == (M isa SMatrix)
    end
    Eb = SeeToDee._exp_and_integral(big.(Matrix(A)), big(0.1))[1]
    @test Eb*SeeToDee._exp_and_integral(big.(Matrix(A)), big(-0.1))[1] ≈ I rtol = 1e-70
    @test_throws ArgumentError SeeToDee._exp_and_integral(A, Inf)
    # Time constants of different magnitude, and a large norm
    E, G = SeeToDee._exp_and_integral(SA[-1f8 0; 0 -1], 1f0)
    @test E ≈ SA[0 0; 0 exp(-1f0)]
    @test G ≈ SA[1f-8 0; 0 1 - exp(-1f0)]
    @test all(isapprox.(SeeToDee._exp_and_integral([-1e19;;], 1.0), ([0.0;;], [1e-19;;]); atol = 1e-30))
    @test all(isapprox.(SeeToDee._exp_and_integral(Float16[-30000;;], Float16(1)), (Float16[0;;], Float16[1/30000;;]); atol = 1e-6))
end

@testset "order of convergence" begin
    for (method, order) in ((ExponentialEuler, 1), (StrangSplitting, 2)), args in ((), (w,))
        error(h) = norm(method(φ, A, B, V, h; kwargs...)(x, u, nothing, t, args...) - SeeToDee.Rk4(f, h; supersample = 100)(x, u, nothing, t, args...))
        @test log2(error(0.01)/error(0.005)) ≈ order + 1 atol = 0.1
    end
    # Matrices that depend on time
    varying(M) = (u, p, t) -> (1 + sin(2t))*M
    fv(x, u, p, t) = (1 + sin(2t))*(A*x + Bw*w + B*φ((1 + sin(2t))*V'x + W'w, u, p, t)) + c(u, p, t)
    for (method, order) in ((ExponentialEuler, 1), (StrangSplitting, 2))
        error(h) = norm(method(φ, varying(A), varying(B), varying(V), h; c, Bw = varying(Bw), W)(x, u, nothing, t, w) - SeeToDee.Rk4(fv, h; supersample = 100)(x, u, nothing, t))
        @test log2(error(0.01)/error(0.005)) ≈ order + 1 atol = 0.1
    end
end

@testset "partially linear form" begin
    for method in (ExponentialEuler, StrangSplitting)
        integ = method(φ, A, B, V, 0.1; kwargs...)
        F = partially_linear_form(integ, u, nothing, t)
        @test F.A*x + F.c + F.Bw*w + F.B*F.d(F.V'x + F.W'w) ≈ integ(x, u, nothing, t, w)
        @test integ(x, u, nothing, t, 0w) ≈ integ(x, u, nothing, t)
        @test size(F.V) == size(V)
        # The Jacobian varies only along the directions in V
        J(x) = ForwardDiff.jacobian(x -> integ(x, u, nothing, t), x)
        D = J(x) - J(-2x)
        N = nullspace(Matrix(F.V'))
        @test norm(D) > 1e-3
        @test norm(D*N) < 1e-12
        # Optional terms
        F0 = partially_linear_form(method(φ, A, B, V, 0.1), u, nothing, t)
        @test F0.c === F0.Bw === F0.W === nothing
        for kw in ((; Bw), (; W))
            integ = method(φ, A, B, V, 0.1; kw...)
            F = partially_linear_form(integ, u, nothing, t)
            Bww = F.Bw === nothing ? 0*x : F.Bw*w
            Ww = F.W === nothing ? 0*F.V'x : F.W'w
            @test F.A*x + Bww + F.B*F.d(F.V'x + Ww) ≈ integ(x, u, nothing, t, w)
        end
        @test_throws ArgumentError method(φ, A, B, V, 0.1; c)(x, u, nothing, t, w)
    end
end

@testset "special cases" begin
    # Linear dynamics are integrated exactly
    zeroφ(z, u, p, t) = 0*z
    const_c(u, p, t) = SA[0, 0, u[1], 0]
    X = exp([Matrix(A) Vector(const_c(u, nothing, 0)); zeros(1, 5)]*0.5)
    for method in (ExponentialEuler, StrangSplitting)
        @test method(zeroφ, A, B, V, 0.5; c = const_c)(x, u, nothing, 0.0) ≈ X[1:4, :]*[x; 1] rtol = 1e-13
    end
    # Without linear dynamics, the nonlinear part is integrated with Rk4
    φ0(z, u, p, t) = SA[-z[1]^3]
    I1 = SA[1.0;;]
    @test StrangSplitting(φ0, 0*I1, I1, I1, 0.1; nonlinear_steps = 3)(SA[1.0], u, nothing, 0.0) ≈ SeeToDee.Rk4(φ0, 0.1; supersample = 3)(SA[1.0], u, nothing, 0.0) rtol = 1e-14
    # V'B = 0, the method is a symmetric composition and a step with a negative sample time is the inverse
    φ1(z, u, p, t) = SA[sin(z[1])]
    pendulum(h) = StrangSplitting(φ1, SA[0.0 1; 0 0], SA[0.0; -1;;], SA[1.0; 0;;], h)
    @test pendulum(-0.1)(pendulum(0.1)(SA[1.0, 0.2], u, nothing, 0.0), u, nothing, 0.0) ≈ SA[1.0, 0.2] rtol = 1e-14
end

@testset "matrices given as functions, arrays with dynamic size, Ts as keyword argument" begin
    for method in (ExponentialEuler, StrangSplitting)
        ref = method(φ, A, B, V, 0.1; kwargs...)
        fun = method(φ, (u, p, t) -> p*A, (u, p, t) -> B, V, 0.1; c, Bw = (u, p, t) -> Bw, W)
        @test fun(x, u, 1.0, t, w) ≈ ref(x, u, 1.0, t, w)
        @test fun(x, u, 2.0, t, w) ≈ method(φ, 2A, B, V, 0.1; kwargs...)(x, u, 1.0, t, w)
        φv(z, u, p, t) = Vector(φ(z, u, p, t))
        dyn = method(φv, Matrix(A), Matrix(B), Matrix(V), 0.1; c = (u, p, t) -> Vector(c(u, p, t)), Bw = Matrix(Bw), W = Matrix(W))
        @test dyn(Vector(x), Vector(u), nothing, t, Vector(w)) ≈ ref(x, u, nothing, t, w)
        @test ref(x, u, nothing, t, w; Ts = 0.05) ≈ method(φ, A, B, V, 0.05; kwargs...)(x, u, nothing, t, w)
        half = method(φ, A, B, V, 0.05; kwargs...)
        @test SuperSampler(ref, 2)(x, u, nothing, t, w) ≈ half(half(x, u, nothing, t, w), u, nothing, t + 0.05, w)
        @test ref(x, u, nothing, 0) isa SVector{4,Float64}
        i32 = method((z, u, p, t) -> z.^3, Float32.(A), Float32.(B), Float32.(V), 0.1f0)
        @test i32(Float32.(x), Float32.(u), nothing, 0) isa SVector{4,Float32}
    end
end

@testset "derivatives, type inference and allocations" begin
    for method in (ExponentialEuler, StrangSplitting)
        for (M, conv) in ((A, identity), (Matrix(A), Matrix))
            g(q) = method((z, u, p, t) -> q*φ(z, u, p, t), q*M, conv(B), conv(V)*(1 + q), 0.1)(x, u, nothing, t)
            @test ForwardDiff.derivative(g, 1.0) ≈ (g(1 + 1e-6) - g(1 - 1e-6))/2e-6 rtol = 1e-7
        end
        # V'B is zero, but not its derivative
        g0(q) = method(φ, A, SA[0.0; 0; -1; 0;;]*SA[1.0 0], SA[1.0 0; 0 1; q 0; 0 0], 0.1)(x, u, nothing, t)
        @test ForwardDiff.derivative(g0, 0.0) ≈ (g0(1e-6) - g0(-1e-6))/2e-6 rtol = 1e-7
        integ = method(φ, A, B, V, 0.1; kwargs...)
        fun = method(φ, (u, p, t) -> A, B, V, 0.1; kwargs...)
        for i in (integ, fun)
            @test_opt i(x, u, nothing, t, w)
            @inferred i(x, u, nothing, t, w)
            allocated(i, x, u, t, w) = @allocated i(x, u, nothing, t, w)
            allocated(i, x, u, t, w)
            @test allocated(i, x, u, t, w) == 0
        end
    end
end

@testset "integers, adjoint vectors and derivatives with respect to Ts" begin
    for method in (ExponentialEuler, StrangSplitting)
        cube(z, u, p, t) = z.^3
        ref = method(cube, [0.0;;], [16.0;;], [16.0;;], 1/256; W = [16.0;;])
        @test method(cube, Int8[0;;], Int8[16;;], Int8[16;;], 1/256; W = Int8[16;;])([1.0], u, nothing, 0, Int8[1]) ≈ ref([1.0], u, nothing, 0, [1.0])
        for col in (x -> [x], x -> SA[x])
            integ = method(cube, col(-1.0)', col(1.0)', col(1.0)', 0.1; Bw = col(1.0)', W = col(1.0)')
            @test integ(col(1.0), u, nothing, 0, col(1.0)) ≈ method(cube, [-1.0;;], [1.0;;], [1.0;;], 0.1; Bw = [1.0;;], W = [1.0;;])([1.0], u, nothing, 0, [1.0])
        end
        integ = method(φ, A, B, V, 0.1; c)
        step(h) = integ(x, u, nothing, 0.0; Ts = h)
        @test ForwardDiff.derivative(step, 0.1) ≈ (step(0.1 + 1e-6) - step(0.1 - 1e-6))/2e-6 rtol = 1e-7
    end
end

@testset "errors" begin
    @test_throws ArgumentError StrangSplitting(φ, A[:, SA[1, 2]], B, V, 0.1)
    @test_throws ArgumentError StrangSplitting(φ, A, B', V, 0.1)
    @test_throws ArgumentError StrangSplitting(φ, A, B, V', 0.1)
    @test_throws ArgumentError StrangSplitting(φ, A, B, V, 0.1; Bw = Bw')
    @test_throws ArgumentError StrangSplitting(φ, A, B, V, 0.1; W = W')
    @test_throws ArgumentError StrangSplitting(φ, A, B, V, 0.1; Bw, W = [W; W])
    @test_throws ArgumentError StrangSplitting(φ, A, B, V, 0.1; nonlinear_steps = 0)
    @test_throws ArgumentError StrangSplitting(φ, A, (u, p, t) -> B', V, 0.1)(x, u, nothing, t)
end

end
