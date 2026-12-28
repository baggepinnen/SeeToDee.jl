using SeeToDee
using Test
using StaticArrays
using ArrayInterface
using ForwardDiff
# using NonlinearSolve
using FastGaussQuadrature
using JET

# This has to be defined outside of the testset
function cartesian_pendulum(U, inp, p, t)
    x,y,u,v,τ = U
    SA[u;
    v;
    - τ*x;
    - (τ*y - 1);
    x^2 + y^2 - 1]
end

function cartesian_pendulum(dU, U, inp, p, t)
    x,y,u,v,τ = U
    SA[u;
    v;
    - τ*x;
    - (τ*y - 1);
    x^2 + y^2 - 1] - [dU[1:4]; 0]
end

function cartpole(x, u, p, _=0)
    T = promote_type(eltype(x), eltype(u))
    mc, mp, l, g = 1.0, 0.2, 0.5, 9.81

    q  = x[SA[1, 2]]
    qd = x[SA[3, 4]]

    s = sin(q[2])
    c = cos(q[2])

    H = @SMatrix [mc+mp mp*l*c; mp*l*c mp*l^2]
    C = @SMatrix [0 -mp*qd[2]*l*s; 0 0]
    G = @SVector [0, mp * g * l * s]
    B = @SVector [1, 0]
    qdd = -H \ (C * qd + G - B * u[1])
    return [qd; qdd]::SVector{4, T}
end

function cartpole_implicit(dx, x, u, p, _=0)
    T = promote_type(eltype(x), eltype(u))
    mc, mp, l, g = 1.0, 0.2, 0.5, 9.81

    q  = x[SA[1, 2]]
    qd = x[SA[3, 4]]

    s = sin(q[2])
    c = cos(q[2])

    H = @SMatrix [mc+mp mp*l*c; mp*l*c mp*l^2]
    C = @SMatrix [0 -mp*qd[2]*l*s; 0 0]
    G = @SVector [0, mp * g * l * s]
    B = @SVector [1, 0]
    qdd = (C * qd + G - B * u[1])
    return [qd; -qdd] - [dx[SA[1, 2]]; H*dx[SA[3, 4]]]
end

@testset "SeeToDee.jl" begin
    n = 5
    N = 100
    Ts = 30/N
    discrete_dynamics = SimpleColloc(cartesian_pendulum, Ts, 4, 1, 0; n, abstol=1e-9, nodetype=gausslobatto)
    
    @test length(discrete_dynamics.τ) == n
    @test size(discrete_dynamics.D) == (n, n)
    
    θ0 = π/3
    x = [sin(θ0), -cos(θ0), 0, 0, 0.1]
    @inferred discrete_dynamics(x, 0, 0, 0)
    
    X = [x]
    for i = 2:N
        # @show i
        x = discrete_dynamics(x, 0, 0, 0)
        push!(X, x)
    end
    Xm = reduce(hcat, X)
    
    Xm_bench = [  0.884916  -0.998009   -0.288137   0.948136   -0.941448    0.344263   0.999548   -0.880882   0.812853   0.920481
    -0.465751  -0.0630642   0.957589  -0.317864   -0.337159    0.938873  -0.0300569  -0.473336   0.582469   0.390788
     0.121897   0.0589605   1.63498    0.191854    0.192427    1.59272    0.0291361   0.109384   0.857049  -0.521628
     0.231601  -0.932957    0.49198    0.572272   -0.537307   -0.583989   0.96907    -0.203565  -1.19603    1.22865
    -0.397285   0.811478    3.87114    0.0465319  -0.0112136   3.81449    0.910313   -0.419928   2.74741    2.1731]
    
    @test Xm[:, 2:10:end] ≈ Xm_bench atol=1e-5

    # Test that it's possible to differentiate through
    A = ForwardDiff.jacobian(x -> discrete_dynamics(x, 0, 0, 0), x)
    @test size(A) == (5, 5)
    B = ForwardDiff.jacobian(u -> discrete_dynamics(x, u, 0, 0), [0.0])
    @test size(B) == (5, 1)

    # Test residual formulation
    discrete_dynamics = SimpleColloc(cartesian_pendulum, Ts, 4, 1, 0; n, abstol=1e-7, residual=true, nodetype=gausslobatto)

    θ0 = π/3
    x = [sin(θ0), -cos(θ0), 0, 0, 0.1]
    @inferred discrete_dynamics(x, 0, 0, 0)
    
    X = [x]
    for i = 2:N
        # @show i
        x = discrete_dynamics(x, 0, 0, 0)
        push!(X, x)
    end
    Xm = reduce(hcat, X)
    @test Xm[:, 2:10:end] ≈ Xm_bench atol=1e-5
    

    # Cartpole

    n = 5
    discrete_dynamics = SeeToDee.SimpleColloc(cartpole, Ts, 4, 0, 1; n, abstol=1e-10, residual=false, scale_x=[1,2,3,4])#, solver=NonlinearSolve.NewtonRaphson())
    discrete_dynamics_implicit = SeeToDee.SimpleColloc(cartpole_implicit, Ts, 4, 0, 1; n, abstol=1e-10, residual=true, scale_x=[1,2,3,4])
    discrete_dynamics_rk = SeeToDee.Rk4(cartpole, Ts; supersample=3)
    discrete_dynamics_rk_ss = SeeToDee.Rk4(cartpole, Ts; supersample=200)
    discrete_dynamics_rk3 = SeeToDee.Rk3(cartpole, Ts; supersample=3)
    discrete_dynamics_fe = SeeToDee.ForwardEuler(cartpole, Ts; supersample=3)
    discrete_dynamics_heun = SeeToDee.Heun(cartpole, Ts; supersample=3)
    discrete_dynamics_trapz = SeeToDee.Trapezoidal(cartpole, Ts, 4, 0, 1; abstol=1e-10, residual=false, scale_x=[1,2,3,4])
    
    discrete_dynamics_backeuler = SeeToDee.SuperSampler(SeeToDee.BackwardEuler(cartpole, Ts, 4, 0, 1; abstol=1e-10, residual=false, scale_x=[1,2,3,4]), 5)
    discrete_dynamics_backeuler_implicit = SeeToDee.SuperSampler(SeeToDee.BackwardEuler(cartpole_implicit, Ts, 4, 0, 1; abstol=1e-10, residual=true, scale_x=[1,2,3,4]), 5)
    
    discrete_dynamics_backeuler_oop = SeeToDee.SuperSampler(SeeToDee.BackwardEuler(cartpole, Ts, 4, 0, 1; abstol=1e-10, residual=false, scale_x=[1,2,3,4], inplace=false), 5)
    discrete_dynamics_backeuler_implicit_oop = SeeToDee.SuperSampler(SeeToDee.BackwardEuler(cartpole_implicit, Ts, 4, 0, 1; abstol=1e-10, residual=true, scale_x=[1,2,3,4], inplace=false), 5)
    discrete_dynamics_rkc2 = SeeToDee.RKC2(cartpole, Ts; supersample=3)

    x = SA[1.0, 2.0, 3.0, 4.0]
    u = SA[1.0]

    @inferred discrete_dynamics(x, u, 0, 0)
    @inferred discrete_dynamics_implicit(x, u, 0, 0)
    @inferred discrete_dynamics_rk(x, u, 0, 0)
    @inferred discrete_dynamics_rk_ss(x, u, 0, 0)
    @inferred discrete_dynamics_rk3(x, u, 0, 0)
    @inferred discrete_dynamics_fe(x, u, 0, 0)
    @inferred discrete_dynamics_heun(x, u, 0, 0)
    @inferred discrete_dynamics_trapz(x, u, 0, 0)
    @inferred discrete_dynamics_backeuler(x, u, 0, 0)
    @inferred discrete_dynamics_backeuler_implicit(x, u, 0, 0)
    @inferred discrete_dynamics_rkc2(x, u, 0, 0)


    # @test_opt discrete_dynamics(x, u, 0, 0.0)
    # @test_opt discrete_dynamics_implicit(x, u, 0, 0.0)
    @test_opt discrete_dynamics_rk(x, u, 0, 0.0)
    @test_opt discrete_dynamics_rk_ss(x, u, 0, 0.0)
    @test_opt discrete_dynamics_rk3(x, u, 0, 0.0)
    @test_opt discrete_dynamics_fe(x, u, 0, 0.0)
    @test_opt discrete_dynamics_heun(x, u, 0, 0.0)
    @test_opt discrete_dynamics_rkc2(x, u, 0, 0.0)


    # @report_call discrete_dynamics_rk(x, u, 0, 0)
    # @report_call discrete_dynamics_rk_ss(x, u, 0, 0)
    # @report_call discrete_dynamics_rk3(x, u, 0, 0)
    # @report_call discrete_dynamics_fe(x, u, 0, 0)
    # @report_call discrete_dynamics_heun(x, u, 0, 0)

    # Test that the Static version is used despite input x being a normal vector
    @test discrete_dynamics_rk(Vector(x), u, 0, 0) isa SVector{4, Float64}
    @test discrete_dynamics_rk3(Vector(x), u, 0, 0) isa SVector{4, Float64}
    @test discrete_dynamics_fe(Vector(x), u, 0, 0) isa SVector{4, Float64}
    @test discrete_dynamics_heun(Vector(x), u, 0, 0) isa SVector{4, Float64}
    # @test discrete_dynamics_trapz(Vector(x), u, 0, 0) isa SVector{4, Float64}
    # @test discrete_dynamics_rkc2(Vector(x), u, 0, 0) isa SVector{4, Float64}

    x1 = discrete_dynamics(x, u, 0, 0)
    x2 = discrete_dynamics_implicit(x, u, 0, 0)
    x3 = discrete_dynamics_rk(x, u, 0, 0)
    x4 = discrete_dynamics_rk_ss(x, u, 0, 0)
    x5 = discrete_dynamics_rk3(x, u, 0, 0)
    x6 = discrete_dynamics_fe(x, u, 0, 0)
    x7 = discrete_dynamics_heun(x, u, 0, 0)
    x8 = discrete_dynamics_trapz(x, u, 0, 0)
    x9 = discrete_dynamics_rkc2(x, u, 0, 0)
    x10 = discrete_dynamics_backeuler(x, u, 0, 0)
    x11 = discrete_dynamics_backeuler_implicit(x, u, 0, 0)
    x12 = discrete_dynamics_backeuler_oop(x, u, 0, 0)
    x13 = discrete_dynamics_backeuler_implicit_oop(x, u, 0, 0)

    @test x1 ≈ x2 atol=1e-9
    @test x1 ≈ x3 atol=2e-3
    @test x1 ≈ x4 atol=1e-5
    @test x1 ≈ x5 atol=1e-2
    @test x1 ≈ x6 rtol=5e-2
    @test x1 ≈ x7 rtol=4e-2
    @test x1 ≈ x8 rtol=5e-2
    @test x1 ≈ x9 rtol=4e-3
    @test x1 ≈ x10 rtol=5e-2
    @test x1 ≈ x11 rtol=5e-2
    @test x1 ≈ x12 rtol=5e-2
    @test x1 ≈ x13 rtol=5e-2

    @testset "Trapezoidal residual form" begin
        @info "Testing Trapezoidal residual form"
        trapz_implicit = SeeToDee.Trapezoidal(cartpole_implicit, Ts, 4, 0, 1; abstol=1e-10, residual=true, scale_x=[1,2,3,4])
        trapz_implicit_oop = SeeToDee.Trapezoidal(cartpole_implicit, Ts, 4, 0, 1; abstol=1e-10, residual=true, scale_x=[1,2,3,4], inplace=false)
        @inferred trapz_implicit(x, u, 0, 0)
        @inferred trapz_implicit_oop(x, u, 0, 0)
        x14 = trapz_implicit(x, u, 0, 0)
        x15 = trapz_implicit_oop(x, u, 0, 0)
        @test x14 ≈ x15 rtol=1e-8
        @test x1 ≈ x14 rtol=5e-2
        # The mass matrix of cartpole_implicit depends on x, the residual form is therefore
        # not identical to the trapezoidal rule applied to the explicit form. With smaller
        # steps, both converge to the reference solution x4.
        @test SeeToDee.SuperSampler(trapz_implicit, 10)(x, u, 0, 0) ≈ x4 rtol=1e-3
        @test SeeToDee.SuperSampler(trapz_implicit_oop, 10)(x, u, 0, 0) ≈ x4 rtol=1e-3

        # Index-1 DAE ẋ₁ = -x₁ + x₂, 0 = x₂ + 2x₁, i.e., ẋ₁ = -3x₁. The mass matrix is constant,
        # the residual form thus coincides with the trapezoidal rule.
        dae(x, u, p, t) = SA[-x[1] + x[2], x[2] + 2x[1]]
        dae_res(dx, x, u, p, t) = SA[-x[1] + x[2] - dx[1], x[2] + 2x[1]]
        h = 0.1
        xd0 = SA[1.0, -2.0]
        trapz_dae = SeeToDee.Trapezoidal(dae, h, 1, 1, 0; abstol=1e-12)
        for inplace in (true, false)
            trapz_dae_res = SeeToDee.Trapezoidal(dae_res, h, 1, 1, 0; abstol=1e-12, residual=true, inplace)
            xr = trapz_dae_res(xd0, SA[0.0], 0, 0.0)
            @test xr ≈ trapz_dae(xd0, SA[0.0], 0, 0.0) atol=1e-10
            @test xr[1] ≈ (1 - 3h/2) / (1 + 3h/2) rtol=1e-10
            @test xr[2] ≈ -2xr[1] rtol=1e-10
            # Initialization of the algebraic variable for dynamics in residual form
            @test SeeToDee.initialize(trapz_dae_res, [1.0, 0.0], [0.0], 0) ≈ [1.0, -2.0]
        end
        @test SeeToDee.initialize(trapz_dae, [1.0, 0.0], [0.0], 0) ≈ [1.0, -2.0]
        colloc_dae_res = SimpleColloc(dae_res, h, 1, 1, 0; residual=true)
        @test SeeToDee.initialize(colloc_dae_res, [1.0, 0.0], [0.0], 0) ≈ [1.0, -2.0]

        # Cartesian pendulum, a DAE with constant mass matrix. The residual and explicit forms
        # must produce identical trajectories.
        Ts_p = 0.01
        trapz_p = SeeToDee.Trapezoidal(cartesian_pendulum, Ts_p, 4, 1, 0; abstol=1e-12)
        trapz_p_res = SeeToDee.Trapezoidal(cartesian_pendulum, Ts_p, 4, 1, 0; abstol=1e-12, residual=true)
        θ0 = π/3
        xp = [sin(θ0), -cos(θ0), 0, 0, -cos(θ0)] # Consistent initial condition, τ = u² + v² + y
        xp_res = copy(xp)
        for i = 1:50
            xp = trapz_p(xp, 0, 0, (i-1)*Ts_p)
            xp_res = trapz_p_res(xp_res, 0, 0, (i-1)*Ts_p)
        end
        @test xp_res ≈ xp rtol=1e-8
        @test xp[1]^2 + xp[2]^2 ≈ 1 atol=1e-8

        # Time-varying index-1 DAE ẋ₁ = -x₁ + x₂ + t, 0 = x₂ + 2x₁ - t, started from an inconsistent
        # algebraic variable. The differential rows are averaged over both end points and the
        # algebraic row is imposed at t + h, which yields a linear equation for x₁(t + h).
        daet_res(dx, x, u, p, t) = SA[-x[1] + x[2] + t - dx[1], x[2] + 2x[1] - t]
        t0 = 0.5
        x10, x20 = 1.0, 0.7
        x1_expected = (2x10/h + (-x10 + x20 + t0) + 2(t0 + h)) / (2/h + 3)
        for inplace in (true, false)
            integ = SeeToDee.Trapezoidal(daet_res, h, 1, 1, 0; abstol=1e-12, residual=true, inplace)
            xr = integ(SA[x10, x20], SA[0.0], 0, t0)
            @test xr[1] ≈ x1_expected rtol=1e-10
            @test xr[2] ≈ t0 + h - 2xr[1] rtol=1e-10
        end

        # Residual functions that return the same array in every call, or that allocate the
        # residual with the element type of x
        shared = Dict{DataType, Any}()
        function decay_shared(dx, x, u, p, t)
            r = get!(() -> zeros(eltype(dx), 1), shared, eltype(dx))
            r .= -x .- dx
            r
        end
        decay_similar(dx, x, u, p, t) = (r = similar(x); r .= -x .- dx; r)
        for f in (decay_shared, decay_similar), inplace in (true, false)
            integ = SeeToDee.Trapezoidal(f, h, 1, 0, 0; abstol=1e-12, residual=true, inplace)
            @test integ([1.0], [0.0], 0, 0.0)[1] ≈ (1 - h/2) / (1 + h/2) rtol=1e-10
        end
    end

    # using BenchmarkTools
    # @btime $discrete_dynamics($x, $u, 0, 0);
    # @btime $discrete_dynamics_implicit($x, $u, 0, 0); # Maybe a tiny improvement on this example
    # @btime $discrete_dynamics_rk($x, $u, 0, 0); # 200x faster, 346.237 ns (0 allocations: 0 bytes)
    # @btime $discrete_dynamics_rk3($x, $u, 0, 0); # 241.779 ns (0 allocations: 0 bytes)
    # @btime $discrete_dynamics_fe($x, $u, 0, 0); # 83.720 ns (0 allocations: 0 bytes)
    # @btime $discrete_dynamics_heun($x, $u, 0, 0); # 167.138 ns (0 allocations: 0 bytes)
    # @btime $discrete_dynamics_rkc2($x, $u, 0, 0); # 842.014 ns (0 allocations: 0 bytes)


    @testset "ETDRK" begin
        @info "Testing ETDRK"
        # Semilinear system: ẋ = L*x + N(x, u, p, t)
        # Use a stiff linear part and a simple nonlinear remainder
        A = SA[-10.0 1.0; 0.0 -1.0]  # stiff linear part
        function nonlinear(x, u, p, t)
            SA[sin(x[2]); 0.1 * cos(x[1])] .+ SA[u[1]; 0.0]
        end
        semilinear(x, u, p, t) = A * x + nonlinear(x, u, p, t)

        Ts_etd = 0.05
        x0 = SA[1.0, 0.5]
        u0 = SA[0.2]

        disc_etdrk2 = SeeToDee.ETDRK2(nonlinear, A, Ts_etd)
        disc_etdrk3 = SeeToDee.ETDRK3(nonlinear, A, Ts_etd)
        disc_etdrk4 = SeeToDee.ETDRK4(nonlinear, A, Ts_etd)
        # Reference: highly supersampled RK4
        disc_rk4_ref = SeeToDee.Rk4(semilinear, Ts_etd; supersample=200)


        x_ref  = disc_rk4_ref(x0, u0, 0, 0.0)
        x_etd2 = disc_etdrk2(x0, u0, 0, 0.0)
        x_etd3 = disc_etdrk3(x0, u0, 0, 0.0)
        x_etd4 = disc_etdrk4(x0, u0, 0, 0.0)

        # Tolerances scaled to expected order accuracy at h = Ts_etd = 0.05
        @test x_etd2 ≈ x_ref atol=1e-4   # 2nd order: O(h^3) ~ 1e-4
        @test x_etd3 ≈ x_ref atol=1e-5   # 3rd order: O(h^4) ~ 6e-6
        @test x_etd4 ≈ x_ref atol=1e-7   # 4th order: O(h^5) ~ 3e-7

        # On a purely linear system ETDRK should be exact (up to floating point)
        zero_nonlinear(x, u, p, t) = zero(x)
        disc_etdrk4_lin = SeeToDee.ETDRK4(zero_nonlinear, A, Ts_etd)
        x_exact = exp(A * Ts_etd) * x0
        @test disc_etdrk4_lin(x0, u0, 0, 0.0) ≈ x_exact atol=1e-14

        # Test supersample: h = 0.05/4 = 0.0125, O(h^5) ~ 3e-11
        disc_etdrk4_ss = SeeToDee.ETDRK4(nonlinear, A, Ts_etd; supersample=4)
        @test disc_etdrk4_ss(x0, u0, 0, 0.0) ≈ x_ref atol=1e-8

        # Test with regular Vector input (ETDRK always returns Vector)
        @test disc_etdrk2(x0, u0, 0, 0.0) isa typeof(x0)
        @test disc_etdrk4(x0, u0, 0, 0.0) isa typeof(x0)

        @test_opt disc_etdrk2(x0, u0, 0, 0.0)
        @test_opt disc_etdrk3(x0, u0, 0, 0.0)
        @test_opt disc_etdrk4(x0, u0, 0, 0.0)

        # @btime $disc_etdrk2($x0, $u0, 0, 0.0) # 28.214 ns (0 allocations: 0 bytes)
        # @btime $disc_etdrk3($x0, $u0, 0, 0.0) # 41.604 ns (0 allocations: 0 bytes)
        # @btime $disc_etdrk4($x0, $u0, 0, 0.0) # 57.383 ns (0 allocations: 0 bytes)
    end

    @testset "partially linear dynamics" begin
        @info "Testing partially linear dynamics"
        include("test_partially_linear.jl")
    end

    @testset "SimpleColloc with algebraic variables not last" begin
        @info "Testing SimpleColloc with algebraic variables not last"
        # The same semi-explicit DAE with the state descriptor ordered as [x; z] and as [z; x]
        dae_xz(xz, u, p, t) = SA[-xz[2] + u[1], xz[2]^3 + xz[2] - xz[1]]
        dae_zx(zx, u, p, t) = SA[zx[1]^3 + zx[1] - zx[2], -zx[1] + u[1]]
        Ts = 0.1
        u = SA[0.5]
        integ_xz = SeeToDee.SimpleColloc(dae_xz, Ts, [1], [2], 1; n = 3, abstol = 1e-12)
        integ_zx = SeeToDee.SimpleColloc(dae_zx, Ts, [2], [1], 1; n = 3, abstol = 1e-12)
        xz = SA[2.0, 1.0] # The algebraic equation holds: 1^3 + 1 = 2
        for _ in 1:5
            xz_next = integ_xz(xz, u, 0, 0.0)
            zx_next = integ_zx(SA[xz[2], xz[1]], u, 0, 0.0)
            @test zx_next ≈ SA[xz_next[2], xz_next[1]] rtol = 1e-10
            @test xz_next[2]^3 + xz_next[2] ≈ xz_next[1] rtol = 1e-10
            xz = xz_next
        end
    end

    @testset "out-of-place residual with algebraic variables not last" begin
        @info "Testing out-of-place residual with algebraic variables not last"
        # State descriptor [z; x], with the algebraic equation z^2 = 1 + 4t and ẋ = 1
        f_zx(s, u, p, t) = SA[s[1]^2 - 1 - 4t, one(s[2])]
        Ts = 0.25
        for Integ in (SeeToDee.Trapezoidal, SeeToDee.BackwardEuler),
                inds in (([2], [1]), (SA[2], SA[1])),
                scale_x in (nothing, [1.0, 1e10]),
                s0 in (SA[1.0, 0.0], [1.0, 0.0])
            x_inds, a_inds = inds
            oop = Integ(f_zx, Ts, x_inds, a_inds, 0; abstol = 1e-12, scale_x, inplace = false)
            ip  = Integ(f_zx, Ts, x_inds, a_inds, 0; abstol = 1e-12, scale_x, inplace = true)
            s_oop = oop(s0, 0, 0, 0.0)
            @test s_oop[1]^2 ≈ 1 + 4Ts rtol = 1e-10
            @test s_oop[2] ≈ Ts rtol = 1e-10
            @test s_oop ≈ ip(s0, 0, 0, 0.0) rtol = 1e-10
        end
        # Single-precision state descriptor with a double-precision step
        for Integ in (SeeToDee.Trapezoidal, SeeToDee.BackwardEuler)
            oop = Integ((x, u, p, t) -> x, 0.25, 1:1, 2:2, 0; abstol = 1e-6, inplace = false)
            ip  = Integ((x, u, p, t) -> x, 0.25, 1:1, 2:2, 0; abstol = 1e-6, inplace = true)
            @test oop(Float32[1, 0], 0, 0, 0.0) ≈ ip(Float32[1, 0], 0, 0, 0.0)
        end
        # Matrix-valued ODE state without algebraic variables
        X = reshape([1.0, 2.0, 3.0, 4.0], 2, 2)
        @test SeeToDee.Trapezoidal((x, u, p, t) -> x, 0.5, 4, 0, 0; inplace = false)(X, 0, 0, 0.0) ≈ 5X / 3
        for Integ in (SeeToDee.Trapezoidal, SeeToDee.BackwardEuler)
            id = (x, u, p, t) -> x
            # Bool mask as algebraic index set
            ip = Integ(id, 0.25, [1], [2], 0; inplace = true)([1.0, 2.0], 0, 0, 0.0)
            for s0 in (SA[1.0, 2.0], [1.0, 2.0])
                @test Integ(id, 0.25, [1], Bool[false, true], 0; inplace = false)(s0, 0, 0, 0.0) ≈ ip
            end
            # Static matrix-valued state with algebraic variables and scale_x
            XS = SA[1.0 3.0; 2.0 4.0]
            r = Integ(id, 0.25, [1, 3], [2, 4], 0; inplace = false, scale_x = [2.0, 3.0])(XS, 0, 0, 0.0)
            @test r isa SMatrix{2, 2}
            @test r ≈ Integ(id, 0.25, [1, 3], [2, 4], 0; inplace = true, scale_x = [2.0, 3.0])(Matrix(XS), 0, 0, 0.0)
        end
        # The element type of the assembled residual does not depend on the content of the index set
        @test @inferred(SeeToDee._assemble_residual(Float32[1, 2], [3.0, 4.0], Int[])) isa Vector{Float64}
        @test @inferred(SeeToDee._assemble_residual(Float32[1, 2], [3.0, 4.0], [2])) == [1.0, 4.0]
        @test @inferred(SeeToDee._assemble_residual(SA[1.0, 2.0], SA[3.0, 4.0], Bool[false, true])) === SA[1.0, 4.0]
    end

    @testset "implicit integrators with static state descriptors" begin
        @info "Testing implicit integrators with static state descriptors"
        # An in-place nonlinear problem with an SArray as initial guess is rejected by SciMLBase
        ode(x, u, p, t) = SA[-x[1] + x[2]^2, -2x[2] + x[1]]
        ode_res(dx, x, u, p, t) = ode(x, u, p, t) - dx
        dae(x, u, p, t) = SA[-x[1] + x[2], x[2]^3 + x[2] - x[1]]
        dae_res(dx, x, u, p, t) = SA[-x[1] + x[2] - dx[1], x[2]^3 + x[2] - x[1]]
        step_allocations(integ::I, x) where I = @allocated integ(x, nothing, nothing, 0.0)
        x = SA[2.0, 1.0]
        for Integ in (SeeToDee.Trapezoidal, SeeToDee.BackwardEuler),
                (f, f_res, x_inds, a_inds) in ((ode, ode_res, 1:2, 1:0), (dae, dae_res, 1:1, 2:2)),
                scale_x in (nothing, SA[1.0, 3.0], [1.0, 3.0]),
                residual in (false, true),
                kwargs in ((;), (; inplace = true), (; inplace = false))
            integ = Integ(residual ? f_res : f, 0.1, x_inds, a_inds, 0; abstol = 1e-12, scale_x, residual, kwargs...)
            x1 = @inferred integ(x, nothing, nothing, 0.0)
            @test x1 isa SVector{2, Float64}
            @test x1 ≈ integ(Vector(x), nothing, nothing, 0.0) rtol = 1e-10
            @test x1 ≈ integ(MVector(x), nothing, nothing, 0.0) rtol = 1e-10
            step_allocations(integ, x)
            @test step_allocations(integ, x) == 0
        end
        for Integ in (SeeToDee.Trapezoidal, SeeToDee.BackwardEuler)
            # Single precision, matrix-valued state, dynamics returning a Vector, and differentiation
            integ = Integ(ode, 0.1f0, 1:2, 1:0, 0; abstol = 1e-5)
            @test integ(Float32.(x), nothing, nothing, 0f0) isa SVector{2, Float32}
            decay = Integ((x, u, p, t) -> -x, 0.1, 4, 0, 0; abstol = 1e-12)
            XS = SA[1.0 3.0; 2.0 4.0]
            X1 = decay(XS, nothing, nothing, 0.0)
            @test X1 isa SMatrix{2, 2, Float64}
            @test X1 ≈ decay(Matrix(XS), nothing, nothing, 0.0) rtol = 1e-10
            integ_static = Integ(ode, 0.1, 1:2, 1:0, 0; abstol = 1e-12)
            integ_vector = Integ((args...) -> Vector(ode(args...)), 0.1, 1:2, 1:0, 0; abstol = 1e-12)
            x1 = integ_vector(x, nothing, nothing, 0.0)
            @test x1 isa SVector{2, Float64}
            @test x1 ≈ integ_static(x, nothing, nothing, 0.0) rtol = 1e-10
            step(x) = integ_static(x, nothing, nothing, 0.0)
            @test ForwardDiff.jacobian(step, x) ≈ ForwardDiff.jacobian(step, Vector(x)) rtol = 1e-8

            # Matrix-valued state with algebraic variables and dynamics returning a vector. The
            # columns are independent, scale_x applies to the rows of the matrix.
            flat(x, u, p, t) = SA[-x[1], x[2] - x[1], -x[3], x[4] - x[3]]
            flat_res(dx, x, u, p, t) = SA[-x[1] - dx[1], x[2] - x[1], -x[3] - dx[3], x[4] - x[3]]
            column(x, u, p, t) = SA[-x[1], x[2] - x[1]]
            XF = SA[1.0 2.0; 1.0 2.0]
            x_column = Integ(column, 0.1, 1:1, 2:2, 0; abstol = 1e-12)(XF[:, 1], nothing, nothing, 0.0)
            for (f, residual) in ((flat, false), (flat_res, true)),
                    f in (f, (args...) -> Vector(f(args...))), scale_x in (nothing, [1.0, 3.0], [1.0, 2.0, 3.0, 4.0], SA[1.0, 2.0, 3.0, 4.0])
                X1 = Integ(f, 0.1, [1, 3], [2, 4], 0; abstol = 1e-12, residual, scale_x)(XF, nothing, nothing, 0.0)
                @test X1 isa SMatrix{2, 2, Float64}
                @test X1 ≈ [x_column 2x_column] rtol = 1e-10
            end
        end

        # The out-of-place and in-place residuals are equal, also when the residual is nonzero
        for (Integ, f_ip, f_oop) in (
                    (SeeToDee.Trapezoidal, SeeToDee.coldyn_trapz, SeeToDee.coldyn_trapz_oop),
                    (SeeToDee.BackwardEuler, SeeToDee.coldyn_backeuler, SeeToDee.coldyn_backeuler_oop)),
                (f, residual, x_inds, a_inds) in ((ode, false, 1:2, 1:0), (ode_res, true, 1:2, 1:0), (dae, false, 1:1, 2:2), (dae_res, true, 1:1, 2:2)),
                f in (f, (args...) -> Vector(f(args...))),
                scale_x in (nothing, SA[2.0, 3.0], [2.0, 3.0])
            integ = Integ(f, 0.1, x_inds, a_inds, 0; residual, scale_x)
            params = (integ, x, nothing, nothing, 0.0, 0.1)
            x1 = SA[1.5, -0.7]
            r = @inferred f_oop(x1, params)
            @test r isa SVector{2, Float64}
            @test r ≈ f_ip(zeros(2), Vector(x1), params) rtol = 1e-12
        end

        # Scaling of a matrix-valued residual by row and by state variable
        X, R = SA[1.0 2.0; 3.0 4.0], SA[1.0 6.0; 6.0 12.0]
        @test @inferred(SeeToDee._scale_residual(X, R, [1.0, 3.0])) === SA[1.0 6.0; 2.0 4.0]
        @test @inferred(SeeToDee._scale_residual(X, R, [1.0, 2.0, 3.0, 4.0])) === SA[1.0 2.0; 3.0 3.0]

        # Dynamics that return the same array in every call: ẋ = t
        ramp_shared(x, u, p, t) = (p[1] = t; p)
        for x in (SA[0.0], [0.0]), inplace in (true, false)
            @test SeeToDee.Trapezoidal(ramp_shared, 1.0, 1, 0, 0; inplace)(x, nothing, [0.0], 0.0)[1] ≈ 0.5 rtol = 1e-10
        end
    end

    @testset "initialize with static state descriptors" begin
        @info "Testing initialize with static state descriptors"
        # State descriptor [z; x] with the algebraic equation z^3 + z = x
        f_zx(s, u, p, t) = SA[s[1]^3 + s[1] - s[2], -s[1]]
        f_zx_res(ds, s, u, p, t) = SA[s[1]^3 + s[1] - s[2], -s[1] - ds[2]]
        integs = (
            SeeToDee.SimpleColloc(f_zx, 0.1, [2], [1], 0; n = 3, abstol = 1e-12),
            SeeToDee.Trapezoidal(f_zx, 0.1, [2], [1], 0; abstol = 1e-12),
            SeeToDee.BackwardEuler(f_zx, 0.1, SA[2], SA[1], 0; abstol = 1e-12),
            SeeToDee.Trapezoidal(f_zx_res, 0.1, [2], [1], 0; abstol = 1e-12, residual = true),
        )
        for integ in integs, s0 in (SA[0.0, 10.0], [0.0, 10.0], MVector(0.0, 10.0))
            s0_copy = copy(s0)
            s = SeeToDee.initialize(integ, s0, 0, 0)
            @test typeof(s) == typeof(s0)
            @test s[2] == 10.0
            @test s[1]^3 + s[1] ≈ 10 rtol = 1e-10
            @test s0 == s0_copy # The input is not modified
            # A consistent state descriptor is returned unchanged, as a copy
            s1 = SeeToDee.initialize(integ, s, 0, 0)
            @test s1 == s
            s isa SVector || @test s1 !== s
        end
        # Review cases: BigFloat in a SizedVector, a view, and integer differential variables
        g(s, u, p, t) = [s[1] - s[2] / 2, -s[1]]
        integ_g = SeeToDee.Trapezoidal(g, 0.1, [2], [1], 0)
        s = SeeToDee.initialize(integ_g, SizedVector{2}(BigFloat[0, 3]), 0, 0)
        @test s isa SizedVector{2, BigFloat} && s ≈ [1.5, 3]
        @test SeeToDee.initialize(integ_g, view([0.0, 3.0], :), 0, 0) ≈ [1.5, 3]
        h(s, u, p, t) = [s[1] - 1.0, zero(s[2])]
        integ_h = SeeToDee.Trapezoidal(h, 0.1, [2], SA[1], 0)
        @test SeeToDee.initialize(integ_h, [0, 2^53 + 1], 0, 0) == [1, 2^53 + 1]
        @inferred SeeToDee.initialize(integ_h, [0.0, 2.0], 0, 0)
        # Index sets of other types with an immutable static vector
        for a_inds in (SA[CartesianIndex(1)], [CartesianIndex(1)], Bool[true, false], 1:1)
            integ_a = SeeToDee.Trapezoidal(h, 0.1, [2], a_inds, 0)
            @test SeeToDee.initialize(integ_a, SA[0.0, 2.0], 0, 0) === SA[1.0, 2.0]
        end
    end

    @testset "batch" begin
        @info "Testing batch"
        include("test_batch.jl")
    end


    @testset "time" begin
        @info "Testing time"
        include("test_time.jl")
    end

    @testset "return code" begin
        @info "Testing return code"
        include("test_retcode.jl")
    end

    @testset "linearization" begin
        @info "Testing linearization"
        include("test_linearization.jl")
    end

    @testset "SwitchingIntegrator" begin
        @info "Testing SwitchingIntegrator"

        Ts = 0.1
        x = SA[1.0, 2.0, 3.0, 4.0]
        u = SA[1.0]

        # Create two different integrators
        fast_integrator = SeeToDee.ForwardEuler(cartpole, Ts; supersample=1)
        accurate_integrator = SeeToDee.Rk4(cartpole, Ts; supersample=3)

        # Test condition: use fast integrator when norm(x) < 5, otherwise use accurate one
        cond = (x, u, p, t) -> norm(x) < 5.0

        switching_integrator = SeeToDee.SwitchingIntegrator(fast_integrator, accurate_integrator, cond)

        # Test that it's an AbstractIntegrator
        @test switching_integrator isa SeeToDee.AbstractIntegrator

        # Test when condition is true (norm(x) = ~5.48)
        x_small = SA[1.0, 1.0, 1.0, 1.0]  # norm = 2.0
        result_true = switching_integrator(x_small, u, 0, 0)
        expected_true = fast_integrator(x_small, u, 0, 0)
        @test result_true ≈ expected_true

        # Test when condition is false
        x_large = SA[10.0, 10.0, 10.0, 10.0]  # norm = 20.0
        result_false = switching_integrator(x_large, u, 0, 0)
        expected_false = accurate_integrator(x_large, u, 0, 0)
        @test result_false ≈ expected_false

        # Test type inference
        @inferred switching_integrator(x_small, u, 0, 0)
        @inferred switching_integrator(x_large, u, 0, 0)

        # Test that it properly forwards kwargs
        result_with_ts = switching_integrator(x_small, u, 0, 0; Ts=0.05)
        expected_with_ts = fast_integrator(x_small, u, 0, 0; Ts=0.05)
        @test result_with_ts ≈ expected_with_ts

        # Test with different condition (time-based switching)
        time_cond = (x, u, p, t) -> t < 0.5
        time_switching = SeeToDee.SwitchingIntegrator(fast_integrator, accurate_integrator, time_cond)

        result_early = time_switching(x, u, 0, 0.2)
        @test result_early ≈ fast_integrator(x, u, 0, 0.2)

        result_late = time_switching(x, u, 0, 1.0)
        @test result_late ≈ accurate_integrator(x, u, 0, 1.0)

        # Test with parameter-based condition
        param_cond = (x, u, p, t) -> p > 0
        param_switching = SeeToDee.SwitchingIntegrator(fast_integrator, accurate_integrator, param_cond)

        result_pos = param_switching(x, u, 1.0, 0)
        @test result_pos ≈ fast_integrator(x, u, 1.0, 0)

        result_neg = param_switching(x, u, -1.0, 0)
        @test result_neg ≈ accurate_integrator(x, u, -1.0, 0)

        # Test switching during simulation
        X = [x_small]
        for i = 1:10
            x_current = X[end]
            x_next = switching_integrator(x_current, u, 0, (i-1)*Ts)
            push!(X, x_next)
        end
        @test length(X) == 11
        @test all(x -> x isa SVector{4, Float64}, X)
    end

    @testset "AdaptiveStep" begin
        @info "Testing AdaptiveStep"

        # Test with explicit integrators (these support supersample and Ts keywords)
        Ts_base = 0.1
        discrete_rk4 = SeeToDee.Rk4(cartpole, Ts_base; supersample=2)
        discrete_rk3 = SeeToDee.Rk3(cartpole, Ts_base; supersample=2)
        discrete_fe = SeeToDee.ForwardEuler(cartpole, Ts_base; supersample=2)
        discrete_heun = SeeToDee.Heun(cartpole, Ts_base; supersample=2)
        
        # Create adaptive wrappers
        adaptive_rk4 = SeeToDee.AdaptiveStep(discrete_rk4)
        adaptive_rk3 = SeeToDee.AdaptiveStep(discrete_rk3)
        adaptive_fe = SeeToDee.AdaptiveStep(discrete_fe)
        adaptive_heun = SeeToDee.AdaptiveStep(discrete_heun)
        
        x = SA[1.0, 2.0, 3.0, 4.0]
        u = SA[1.0]
        
        # Test that AdaptiveStep correctly calculates largest_Ts
        @test adaptive_rk4.largest_Ts ≈ Ts_base / 2  # Since supersample=2
        @test adaptive_rk3.largest_Ts ≈ Ts_base / 2
        @test adaptive_fe.largest_Ts ≈ Ts_base / 2
        @test adaptive_heun.largest_Ts ≈ Ts_base / 2
        
        # Test that base step size works identically
        @test adaptive_rk4(x, u, 0, 0; Ts=Ts_base) ≈ discrete_rk4(x, u, 0, 0; Ts=Ts_base)
        @test adaptive_rk3(x, u, 0, 0; Ts=Ts_base) ≈ discrete_rk3(x, u, 0, 0; Ts=Ts_base)
        @test adaptive_fe(x, u, 0, 0; Ts=Ts_base) ≈ discrete_fe(x, u, 0, 0; Ts=Ts_base)
        @test adaptive_heun(x, u, 0, 0; Ts=Ts_base) ≈ discrete_heun(x, u, 0, 0; Ts=Ts_base)
        
        # Test with larger step sizes (should use supersample internally)
        Ts_large = 0.4  # 8x larger than largest_Ts (0.05)
        
        # Test that larger steps work (using internal supersample mechanism)
        x_adaptive_rk4 = adaptive_rk4(x, u, 0, 0; Ts=Ts_large)
        x_adaptive_rk3 = adaptive_rk3(x, u, 0, 0; Ts=Ts_large)
        x_adaptive_fe = adaptive_fe(x, u, 0, 0; Ts=Ts_large)
        x_adaptive_heun = adaptive_heun(x, u, 0, 0; Ts=Ts_large)
        
        @test x_adaptive_rk4 isa SVector{4, Float64}
        @test x_adaptive_rk3 isa SVector{4, Float64}
        @test x_adaptive_fe isa SVector{4, Float64}
        @test x_adaptive_heun isa SVector{4, Float64}
        
        # Test with smaller step sizes (should work without subdivision)
        Ts_small = 0.05  # Equal to largest_Ts
        @test adaptive_rk4(x, u, 0, 0; Ts=Ts_small) ≈ discrete_rk4(x, u, 0, 0; Ts=Ts_small, supersample=1)
        @test adaptive_rk3(x, u, 0, 0; Ts=Ts_small) ≈ discrete_rk3(x, u, 0, 0; Ts=Ts_small, supersample=1)
        
        # Test type inference
        @inferred adaptive_rk4(x, u, 0, 0; Ts=Ts_base)
        @inferred adaptive_rk3(x, u, 0, 0; Ts=Ts_base)
        @inferred adaptive_fe(x, u, 0, 0; Ts=Ts_base)
        @inferred adaptive_heun(x, u, 0, 0; Ts=Ts_base)
        
        # Test with very large step sizes
        Ts_verylarge = 1.0  # 20x larger than largest_Ts
        x_verylarge = adaptive_rk4(x, u, 0, 0; Ts=Ts_verylarge)
        @test x_verylarge isa SVector{4, Float64}
        
        # Test edge case: exactly matching largest_Ts
        @test adaptive_rk4(x, u, 0, 0; Ts=adaptive_rk4.largest_Ts) ≈ discrete_rk4(x, u, 0, 0; Ts=adaptive_rk4.largest_Ts, supersample=1)
        
        # Test with different supersample in base integrator
        discrete_rk4_ss = SeeToDee.Rk4(cartpole, 0.2; supersample=5)
        adaptive_rk4_ss = SeeToDee.AdaptiveStep(discrete_rk4_ss)
        @test adaptive_rk4_ss.largest_Ts ≈ 0.04  # 0.2/5
        
        # Test large step with supersampled base integrator
        result_ss = adaptive_rk4_ss(x, u, 0, 0; Ts=0.8)  # Should use supersample=20
        @test result_ss isa SVector{4, Float64}
        
        # Test that AdaptiveStep works correctly when Ts > largest_Ts
        # For a step that requires supersample=10 (0.4/0.04 = 10)
        result_large = adaptive_rk4_ss(x, u, 0, 0; Ts=0.4)
        @test result_large isa SVector{4, Float64}
        
        # Test consistency: same result for equivalent calls
        x1 = adaptive_rk4(x, u, 0, 0; Ts=0.2)  # Uses supersample=4
        x2 = discrete_rk4(x, u, 0, 0; Ts=0.2, supersample=4)
        @test x1 ≈ x2

        # Integrators without a supersample field are stepped manually. The steps must cover
        # the requested Ts. The test uses ẋ = -x, for which one step of length h of the
        # trapezoidal rule multiplies x by (1 - h/2)/(1 + h/2), and one step of backward Euler
        # multiplies x by 1/(1 + h).
        decay(x, u, p, t) = -x
        Ts_impl = 0.1
        Ts_long = 0.35
        nsteps = ceil(Int, Ts_long / Ts_impl)
        h = Ts_long / nsteps
        x0 = SA[1.0]
        u0 = SA[0.0]
        adaptive_trapz = SeeToDee.AdaptiveStep(SeeToDee.Trapezoidal(decay, Ts_impl, 1, 0, 0; abstol=1e-12))
        adaptive_be = SeeToDee.AdaptiveStep(SeeToDee.BackwardEuler(decay, Ts_impl, 1, 0, 0; abstol=1e-12))
        @test adaptive_trapz.largest_Ts == Ts_impl
        x_trapz = adaptive_trapz(x0, u0, 0, 0.0; Ts=Ts_long)
        x_be = adaptive_be(x0, u0, 0, 0.0; Ts=Ts_long)
        @test x_trapz[1] ≈ ((1 - h/2) / (1 + h/2))^nsteps rtol=1e-10
        @test x_be[1] ≈ (1 / (1 + h))^nsteps rtol=1e-10
        @test x_trapz[1] ≈ exp(-Ts_long) rtol=1e-3
        # Time-varying dynamics verify that the time argument is advanced over the full step
        ramp(x, u, p, t) = SA[t]
        adaptive_trapz_ramp = SeeToDee.AdaptiveStep(SeeToDee.Trapezoidal(ramp, Ts_impl, 1, 0, 0; abstol=1e-12))
        t0 = 0.2
        x_ramp = adaptive_trapz_ramp(SA[0.0], u0, 0, t0; Ts=Ts_long)
        @test x_ramp[1] ≈ ((t0 + Ts_long)^2 - t0^2) / 2 rtol=1e-10
    end

    @testset "SuperSampler" begin
        @info "Testing SuperSampler"

        # Test with implicit integrators that don't have built-in supersample
        Ts_base = 0.1
        discrete_trapz = SeeToDee.Trapezoidal(cartpole, Ts_base, 4, 0, 1; abstol=1e-10)
        discrete_backeuler = SeeToDee.BackwardEuler(cartpole, Ts_base, 4, 0, 1; abstol=1e-10)
        discrete_colloc = SeeToDee.SimpleColloc(cartpole, Ts_base, 4, 0, 1; n=5, abstol=1e-10)

        # Create supersampled versions
        supersampled_trapz = SeeToDee.SuperSampler(discrete_trapz, 5)
        supersampled_backeuler = SeeToDee.SuperSampler(discrete_backeuler, 5)
        supersampled_colloc = SeeToDee.SuperSampler(discrete_colloc, 5)

        x = SA[1.0, 2.0, 3.0, 4.0]
        u = SA[1.0]

        # Test that SuperSampler is an AbstractIntegrator
        @test supersampled_trapz isa SeeToDee.AbstractIntegrator
        @test supersampled_backeuler isa SeeToDee.AbstractIntegrator
        @test supersampled_colloc isa SeeToDee.AbstractIntegrator

        # Test constructor validation
        @test_throws ArgumentError SeeToDee.SuperSampler(discrete_trapz, 0)
        @test_throws ArgumentError SeeToDee.SuperSampler(discrete_trapz, -1)

        # Test that supersampling produces different (hopefully better) results than single step
        x_single_trapz = discrete_trapz(x, u, 0, 0)
        x_super_trapz = supersampled_trapz(x, u, 0, 0)
        @test x_single_trapz != x_super_trapz  # Should be different

        # Test type inference
        @inferred supersampled_trapz(x, u, 0, 0)
        @inferred supersampled_backeuler(x, u, 0, 0)
        @inferred supersampled_colloc(x, u, 0, 0)

        # Test that supersampling matches manual stepping
        x_manual = x
        Ts_step = Ts_base / 5
        t_manual = 0.0
        for i in 1:5
            x_manual = discrete_trapz(x_manual, u, 0, t_manual; Ts=Ts_step)
            t_manual += Ts_step
        end
        x_super = supersampled_trapz(x, u, 0, 0)
        @test x_manual ≈ x_super

        # Test with different supersample values
        supersampled_trapz_10 = SeeToDee.SuperSampler(discrete_trapz, 10)
        x_super_10 = supersampled_trapz_10(x, u, 0, 0)
        @test x_super_10 isa SVector{4, Float64}

        # Test that higher supersampling gives different results
        @test x_super_trapz != x_super_10

        # Test with custom Ts at call time
        x_custom_ts = supersampled_trapz(x, u, 0, 0; Ts=0.05)
        @test x_custom_ts isa SVector{4, Float64}
        # With Ts=0.05 and supersample=5, each internal step is 0.01
        x_manual_custom = x
        for i in 1:5
            x_manual_custom = discrete_trapz(x_manual_custom, u, 0, (i-1)*0.01; Ts=0.01)
        end
        @test x_custom_ts ≈ x_manual_custom

        # Test that supersampling improves accuracy for BackwardEuler
        # Create a reference with very fine stepping
        discrete_trapz_fine = SeeToDee.Trapezoidal(cartpole, Ts_base/100, 4, 0, 1; abstol=1e-10)
        x_ref = x
        for i in 1:100
            x_ref = discrete_trapz_fine(x_ref, u, 0, (i-1)*Ts_base/100; Ts=Ts_base/100)
        end

        # Single step should be less accurate than supersampled
        x_single_be = discrete_backeuler(x, u, 0, 0)
        x_super_be = SeeToDee.SuperSampler(discrete_backeuler, 10)(x, u, 0, 0)

        using LinearAlgebra
        err_single = norm(x_ref - x_single_be)
        err_super = norm(x_ref - x_super_be)

        # Supersampling should reduce error (though not guaranteed for all systems)
        @test err_super < err_single

        # SimpleColloc with a step length that differs from the one used at construction
        discrete_colloc_fine = SeeToDee.SimpleColloc(cartpole, Ts_base/5, 4, 0, 1; n=5, abstol=1e-10)
        @test discrete_colloc(x, u, 0, 0; Ts=Ts_base) == discrete_colloc(x, u, 0, 0)
        @test discrete_colloc(x, u, 0, 0; Ts=Ts_base/5) ≈ discrete_colloc_fine(x, u, 0, 0) rtol=1e-8
        x_manual_colloc = x
        for i in 1:5
            x_manual_colloc = discrete_colloc_fine(x_manual_colloc, u, 0, (i-1)*Ts_base/5)
        end
        @test supersampled_colloc(x, u, 0, 0) ≈ x_manual_colloc rtol=1e-8
        # Reference solution from SimpleColloc with fine steps
        discrete_colloc_ref = SeeToDee.SimpleColloc(cartpole, Ts_base/50, 4, 0, 1; n=5, abstol=1e-10)
        x_ref_colloc = @test_nowarn foldl((xi, _) -> discrete_colloc_ref(xi, u, 0, 0), 1:50; init=x)
        @test supersampled_colloc(x, u, 0, 0) ≈ x_ref_colloc rtol=1e-6

        # Time-varying dynamics ẋ = t verify that the collocation node times are rescaled.
        # The collocation polynomial integrates ẋ = t exactly.
        ramp(x, u, p, t) = SA[t]
        colloc_ramp = SeeToDee.SimpleColloc(ramp, 1.0, 1, 0, 0; n=3, abstol=1e-12)
        t0 = 0.3
        for Ts_call in (1.0, 0.2, 2.5)
            @test colloc_ramp(SA[0.0], SA[0.0], 0, t0; Ts=Ts_call)[1] ≈ ((t0 + Ts_call)^2 - t0^2) / 2 rtol=1e-10
        end
        @test SeeToDee.SuperSampler(colloc_ramp, 4)(SA[0.0], SA[0.0], 0, t0)[1] ≈ ((t0 + 1)^2 - t0^2) / 2 rtol=1e-10

        # Fully implicit form
        colloc_implicit = SeeToDee.SimpleColloc(cartpole_implicit, Ts_base, 4, 0, 1; n=5, abstol=1e-10, residual=true)
        colloc_implicit_fine = SeeToDee.SimpleColloc(cartpole_implicit, Ts_base/5, 4, 0, 1; n=5, abstol=1e-10, residual=true)
        @test colloc_implicit(x, u, 0, 0; Ts=Ts_base/5) ≈ colloc_implicit_fine(x, u, 0, 0) rtol=1e-8
        @test SeeToDee.SuperSampler(colloc_implicit, 5)(x, u, 0, 0) ≈ x_manual_colloc rtol=1e-6

        # Time-varying DAE in fully implicit form with Gauss-Lobatto nodes and scale_x:
        # ẋ₁ = t, 0 = x₂ - x₁
        ramp_dae_res(dx, x, u, p, t) = SA[t - dx[1], x[2] - x[1]]
        colloc_ramp_dae = SeeToDee.SimpleColloc(ramp_dae_res, 1.0, 1, 1, 0; n=3, abstol=1e-12, residual=true, nodetype=gausslobatto, scale_x=[1.0, 10.0])
        colloc_ramp_dae_fine = SeeToDee.SimpleColloc(ramp_dae_res, 0.2, 1, 1, 0; n=3, abstol=1e-12, residual=true, nodetype=gausslobatto, scale_x=[1.0, 10.0])
        xr = colloc_ramp_dae(SA[0.0, 0.0], SA[0.0], 0, t0; Ts=0.2)
        @test xr ≈ colloc_ramp_dae_fine(SA[0.0, 0.0], SA[0.0], 0, t0) rtol=1e-10
        @test xr[1] ≈ ((t0 + 0.2)^2 - t0^2) / 2 rtol=1e-10
        @test xr[2] ≈ xr[1] rtol=1e-10

        # Ts equal in value to the construction step but of another type does not change the
        # type of the time argument passed to the dynamics
        ramp32(x, u, p, t::Float32) = SA[t]
        colloc_ramp32 = SeeToDee.SimpleColloc(ramp32, 1f0, 1, 0, 0; n=3, abstol=1e-6)
        @test colloc_ramp32(SA[0f0], SA[0f0], 0, 0f0; Ts=1) == colloc_ramp32(SA[0f0], SA[0f0], 0, 0f0)
        @test_throws ArgumentError colloc_ramp(SA[0.0], SA[0.0], 0, t0; Ts=0)
    end

end


# Array types used to test mutability-trait dispatch, defined outside of the testset
struct ImmutableWrap{N,T} <: AbstractVector{T}
    data::SVector{N,T}
end
Base.size(w::ImmutableWrap) = size(w.data)
Base.getindex(w::ImmutableWrap, i::Int) = w.data[i]
ArrayInterface.ismutable(::Type{<:ImmutableWrap}) = false

struct UndeclaredWrap{N,T} <: AbstractVector{T}
    data::SVector{N,T}
end
Base.size(w::UndeclaredWrap) = size(w.data)
Base.getindex(w::UndeclaredWrap, i::Int) = w.data[i]

cartpole_wrapped(x, u, p, t) = ImmutableWrap(cartpole(x, u, p, t))

@testset "mutability trait" begin
    @test SeeToDee._mutability(SA[1.0, 2.0]) === Val(false)
    @test SeeToDee._mutability(SA[1.0 2.0; 3.0 4.0]) === Val(false)
    @test SeeToDee._mutability(zeros(2)) === Val(true)
    @test SeeToDee._mutability(zeros(Float32, 2, 2)) === Val(true)
    @test SeeToDee._mutability(MVector{2}(1.0, 2.0)) === Val(true)
    @test SeeToDee._mutability(UndeclaredWrap(SA[1.0, 2.0])) === Val(true)
    @test SeeToDee._mutability(ImmutableWrap(SA[1.0, 2.0])) === Val(false)
    @test @inferred(SeeToDee._mutability(SA[1.0, 2.0])) === Val(false)
    @test @inferred(SeeToDee._mutability(zeros(2))) === Val(true)

    @test SeeToDee._mutable(SA[1.0, 2.0]) isa Vector{Float64}
    v = [1.0, 2.0]
    @test SeeToDee._mutable(v) === v

    # Dynamics returning an array type declared immutable use the out-of-place code path
    Ts = 0.01
    x = SA[1.0, 0.2, 0.3, 0.4]
    u = SA[0.5]
    discrete_ref = SeeToDee.Rk4(cartpole, Ts; supersample=2)
    discrete_wrapped = SeeToDee.Rk4(cartpole_wrapped, Ts; supersample=2)
    x_ref = discrete_ref(x, u, 0, 0)
    x_wrapped = discrete_wrapped(x, u, 0, 0)
    @test x_wrapped isa SVector{4, Float64}
    @test x_wrapped ≈ x_ref
end

# Accuracy test
# using FastGaussQuadrature
# using OrdinaryDiffEq



# Ts = 0.8

# prob = ODEProblem((x,p,t)->cartpole(x, u, p, t), x, (0.0, Ts))
# sol = solve(prob, Vern9(), reltol=1e-15, abstol=1e-15) # 333.078 μs (14004 allocations: 558.35 KiB)
# xa = sol.u[end]

# discrete_dynamics_rk = SeeToDee.Rk4(cartpole, Ts; supersample=100)
# xrk = discrete_dynamics_rk(x, u, 0, 0) # 10.895 μs (0 allocations: 0 bytes)


# ##
# n = 11
# ns = 2:40
# err_l = Float64[]
# err_r = Float64[]
# for n in ns
#     discrete_dynamics_l = SeeToDee.SimpleColloc(cartpole, Ts, 4, 0, 1; n, abstol=1e-14, nodetype = gausslobatto)
#     discrete_dynamics_r = SeeToDee.SimpleColloc(cartpole, Ts, 4, 0, 1; n, abstol=1e-14, nodetype = gaussradau)
#     xl = discrete_dynamics_l(x, u, 0, 0)
#     xr = discrete_dynamics_r(x, u, 0, 0)
#     push!(err_l, norm(xa-xl))
#     push!(err_r, norm(xa-xr))
# end

# plot(ns, err_l, label="Gauss-Lobatto", yscale=:log10)
# plot!(ns, err_r, label="Gauss-Radau")
# hline!([norm(xa-xrk)], lab="RK4")
# display(current())


# ## with super sampling

# function supersample(f::F, n) where F
#     function (x, u, p, t)
#         for _ = 1:n
#             x = f(x, u, p, t)
#         end
#         x
#     end
# end

# n = 11
# ns = 2:20
# err_l = Float64[]
# err_r = Float64[]
# n_ss = 5
# for n in ns
#     discrete_dynamics_l = supersample(SeeToDee.SimpleColloc(cartpole, Ts/n_ss, 4, 0, 1; n, abstol=1e-14, nodetype = gausslobatto), n_ss)
#     discrete_dynamics_r = supersample(SeeToDee.SimpleColloc(cartpole, Ts/n_ss, 4, 0, 1; n, abstol=1e-14, nodetype = gaussradau), n_ss)
#     xl = discrete_dynamics_l(x, u, 0, 0)
#     xr = discrete_dynamics_r(x, u, 0, 0)
#     push!(err_l, norm(xa-xl))
#     push!(err_r, norm(xa-xr))
# end

# scatter(ns, err_l, label="Gauss-Lobatto", yscale=:log10, xlabel="Number of collocation points", ylabel="Accuracy")
# scatter!(ns, err_r, label="Gauss-Radau")
# hline!([norm(xa-xrk)], lab="RK4")
# display(current())



# Robertsons

# using StaticArrays
# function rob(x, u, p, t)
#     SA[
#         - 0.04x[1] + 1e4x[2] * x[3]
#         0.04x[1] - 1e4x[2] * x[3] - 3e7x[2]^2
#         3e7x[2]^2
#     ]
# end

# ##
# x0 = SA[
#     1.0, 1e-6, 1e-6
# ]

# X = [x0]
# T = [Ts]
# x = x0


# function sim(x, X, T)
#     Ts = 1e-5
#     drob = SeeToDee.SimpleColloc(rob, Ts, 3, 0, 0; n=5)
#     t = Ts
#     for i = 1:10000
#         x = drob(x, 0, 0, 0)
#         t += Ts
#         push!(X, x)
#         push!(T, t)
#     end

#     Ts = 1e-3
#     drob = SeeToDee.SimpleColloc(rob, Ts, 3, 0, 0; n=5)
#     for i = 1:10000
#         x = drob(x, 0, 0, 0)
#         t += Ts
#         push!(X, x)
#         push!(T, t)
#     end

#     Ts = 1e-0
#     drob = SeeToDee.SimpleColloc(rob, Ts, 3, 0, 0; n=5)
#     for i = 1:100000
#         x = drob(x, 0, 0, 0)
#         t += Ts
#         push!(X, x)
#         push!(T, t)
#     end
# end
# sim(x, X, T)

# Xm = reduce(hcat, X)'
# using Plots
# plot(T, Xm, layout=(3, 1), xscale=:log10, legend=false, xlabel="Time", ylabel="Concentration", title=["A" "B" "C"])