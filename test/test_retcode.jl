using SeeToDee, Test, StaticArrays
using SeeToDee: SciMLBase
using SeeToDee.SciMLBase: ReturnCode, successful_retcode

# Semi-explicit DAE with a solvable algebraic equation, and one without a real solution.
dae_solvable(xz, u, p, t) = SA[-xz[1] + xz[2] + u[1], xz[2]^3 + xz[2] - xz[1]]
dae_impossible(xz, u, p, t) = SA[-xz[1], xz[2]^2 + 1]

@testset "return_retcode" begin
    Ts = 0.1
    xz = SA[2.0, 1.0]
    # Starting point from which Newton's method neither converges nor meets a singular Jacobian
    xz_bad = SA[2.0, 2.0]
    u = SA[0.5]
    constructors = (
        (args...; kw...) -> SeeToDee.Trapezoidal(args...; kw...),
        (args...; kw...) -> SeeToDee.BackwardEuler(args...; kw...),
        (args...; kw...) -> SeeToDee.SimpleColloc(args...; n = 3, kw...),
    )
    for make in constructors
        integ = make(dae_solvable, Ts, 1, 1, 1; abstol = 1e-12)
        name = nameof(typeof(integ))
        @testset "$name" begin
            x_plain = integ(xz, u, 0, 0.0)
            x, retcode = @inferred integ(xz, u, 0, 0.0; return_retcode = Val(true))
            @test x == x_plain
            @test retcode == ReturnCode.Success
            @test (@inferred integ(xz, u, 0, 0.0; return_retcode = Val(false))) == x_plain

            bad = make(dae_impossible, Ts, 1, 1, 1)
            x_bad, retcode_bad = @test_logs bad(xz_bad, u, 0, 0.0; return_retcode = Val(true))
            @test !successful_retcode(retcode_bad)
            @test x_bad isa typeof(xz_bad)
        end
    end

    @testset "initialize" begin
        integ = SeeToDee.Trapezoidal(dae_solvable, Ts, 1, 1, 1; abstol = 1e-12)
        # The algebraic equation holds at xz0, no problem is solved.
        xz0 = [2.0, 1.0]
        x, retcode = @inferred SeeToDee.initialize(integ, xz0, u, 0, 0.0; return_retcode = Val(true))
        @test x == xz0
        @test retcode == ReturnCode.Success
        # The algebraic variable is solved for.
        x, retcode = SeeToDee.initialize(integ, [10.0, 0.0], u, 0, 0.0; return_retcode = Val(true))
        @test retcode == ReturnCode.Success
        @test x[2]^3 + x[2] ≈ 10 atol = 1e-10
        @test SeeToDee.initialize(integ, [10.0, 0.0], u, 0, 0.0) == x

        bad = SeeToDee.Trapezoidal(dae_impossible, Ts, 1, 1, 1)
        _, retcode = SeeToDee.initialize(bad, Vector(xz_bad), u, 0, 0.0; return_retcode = Val(true))
        @test !successful_retcode(retcode)
    end

    @testset "SuperSampler" begin
        integ = SeeToDee.Trapezoidal(dae_solvable, Ts, 1, 1, 1; abstol = 1e-12)
        ss = SeeToDee.SuperSampler(integ, 4)
        x, retcode = @inferred ss(xz, u, 0, 0.0; return_retcode = Val(true))
        @test x == ss(xz, u, 0, 0.0)
        @test retcode == ReturnCode.Success

        # The stepping stops after the first unsuccessful internal step.
        ncalls = Ref(0)
        counting(xz, u, p, t) = (ncalls[] += 1; dae_impossible(xz, u, p, t))
        ss_bad = SeeToDee.SuperSampler(SeeToDee.Trapezoidal(counting, Ts, 1, 1, 1), 4)
        _, retcode = ss_bad(xz_bad, u, 0, 0.0; return_retcode = Val(true))
        @test !successful_retcode(retcode)
        n_one_step = ncalls[]
        ncalls[] = 0
        SeeToDee.Trapezoidal(counting, Ts / 4, 1, 1, 1)(xz_bad, u, 0, 0.0; return_retcode = Val(true))
        @test n_one_step == ncalls[]
    end
end
