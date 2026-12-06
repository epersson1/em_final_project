using Test, Printf, Random

include("Naive_solver.jl")
include("random_surfaces.jl")

# Checks 1-3: Annie's Initial Solver correctness, for semicircle only.

# CHECK 1: Does u=0 on the flat part of Gamma?
function check_1(N; x_val = [-3;0], k = 1, theta = π/4)
    # Construct the grid
    curve = build_semicircle(N)
    # Construct kernel matrix
    M_mat = kernel_matrix(curve, k)
    # get incoming field
    u_inc = incident_field(k, theta)
    # Solve integral equation
    rhs = -eval_on_curve(u_inc, curve)
    varphi = solve_ie(M_mat, curve.dt, rhs; verbose=false)
    # reconstruct solution
    u = u_recon_x(varphi, x_val, curve, k)
    return u
end
@testset "Check 1: u=0 on flat" begin
    @test abs(check_1(2^8)) < 1e-12
end

# Check 2: error small at fixed N
@testset "Check 2: point source error" begin
    tol = 1e-5
    # Selection of points inside semicircle, so y > 0 and d(z, 0) < 1
    z_pts = [[0;1/2], [0.4;0.3], [-0.5;0.2]]
    # Selcetion of points in Ω, so outside circle
    x_pts = [[1;1], [0;2], [-2;0.5], [3;3]]
    # selection of wavenumbers
    k_vals = [1,2,3]
    # N = 2^8 large enough for these k's
    curve = build_semicircle(2^8)

    errs = Float64[]
    @testset "z = $z_pt, x = $x_pt, k = $k" for z_pt in z_pts, x_pt in x_pts, k in k_vals
        err = point_source_error(curve; z_pt = z_pt, x_val = x_pt, k = k)
        push!(errs, err)
        @test err < tol
    end

    @printf("Check 2: worst error over %d cases = %.2e (tol = %.0e)\n",
            length(errs), maximum(errs), tol)
end


# Check 3: test convergence 
@testset "Check 3: grid convergence" begin
    println("For detailed convergence numbers, run make_plots.jl.")
    N_vals = [2^5,2^6,2^7,2^8,2^9,2^10]
    err_vals = Float64[]
    @testset "N = $N" for N in N_vals
        curve = build_semicircle(N)
        err = point_source_error(curve)
        push!(err_vals, err)
        if length(err_vals) > 1
            # Each error smaller than previous
            @test err_vals[end] < err_vals[end-1]
            # Correct rate
            @test isapprox(log2(err_vals[end-1]/err_vals[end]), 3, atol=0.2)
        end
    end
end

# Checks 4-7: generic geometry implementation

# Check 4: Does generic curve with r ≡ 1 recover semicircle to spectral accuracy?
@testset "Check 4: recover semicircle" begin
    N_vals = [2^5,2^6,2^7,2^8,2^9,2^10] .+ 1
    base_tol = 1e-14
    @testset "N = $N" for N in N_vals
        C_truth = build_semicircle(N)
        C_mine = build_curve(ones(N))
        # actual curve matches
        @test maximum(abs, C_truth.Z - C_mine.Z) < 1e-14
        # first deriv matches, to roundoff
        @test maximum(abs, C_truth.dZ - C_mine.dZ) < 10 * N * eps()
        # second deriv matches, to roundoff
        @test maximum(abs, C_truth.ddZ - C_mine.ddZ) < 10 * N^2 * eps()
        # normal matches, to roundoff
        @test maximum(abs, C_truth.nZ - C_mine.nZ) < 10 * N * eps()
    end
end

# Check 5: Does specified-form generic curve recover semicircle to spectral accuracy?
@testset "Check 5: recover wiggle" begin
    N_vals = [2^5,2^6,2^7,2^8,2^9,2^10] .+ 1
    base_tol = 1e-14
    @testset "N = $N" for N in N_vals
        C_truth = build_wiggle(N)
        dt, t_grid, tau_grid = make_grid(N)
        C_mine = build_curve(r_wiggle.(t_grid))
        # actual curve matches
        @test maximum(abs, C_truth.Z - C_mine.Z) < 1e-14
        # first deriv matches, to roundoff
        @test maximum(abs, C_truth.dZ - C_mine.dZ) < 10 * N * eps()
        # second deriv matches, to roundoff
        @test maximum(abs, C_truth.ddZ - C_mine.ddZ) < 10 * N^2 * eps()
        # normal matches, to roundoff
        @test maximum(abs, C_truth.nZ - C_mine.nZ) < 10 * N * eps()
    end
end

# Check 6: point source error small
@testset "Check 6: generic geom point source error" begin
    tol = 1e-5
    # Selection of points inside semicircle, so y > 0 and d(z, 0) < 1
    z_pts = [[0;1/2], [0.4;0.3], [-0.5;0.2]]
    # Selcetion of points in Ω, so outside circle
    x_pts = [[1;1], [0;2], [-2;0.5], [3;3]]
    # selection of wavenumbers
    k_vals = [1,2,3]
    # N = 2^8 large enough for these k's
    dt, t_grid, tau_grid = make_grid(2^8)
    curve = build_curve(r_wiggle.(t_grid))

    errs = Float64[]
    @testset "z = $z_pt, x = $x_pt, k = $k" for z_pt in z_pts, x_pt in x_pts, k in k_vals
        err = point_source_error(curve; z_pt = z_pt, x_val = x_pt, k = k)
        push!(errs, err)
        @test err < tol
    end

    @printf("Check 6: worst error over %d cases = %.2e (tol = %.0e)\n",
            length(errs), maximum(errs), tol)
end

# Check 7: grid convergence, general geom
@testset "Check 7: grid convergence" begin
    N_vals = [2^5,2^6,2^7,2^8,2^9,2^10]
    err_vals = Float64[]
    @testset "N = $N" for N in N_vals
        dt, t_grid, tau_grid = make_grid(N)
        curve = build_curve(r_wiggle.(t_grid))
        err = point_source_error(curve)
        push!(err_vals, err)
        if length(err_vals) > 1
            # Each error smaller than previous
            @test err_vals[end] < err_vals[end-1]
            # Correct rate
            @test isapprox(log2(err_vals[end-1]/err_vals[end]), 3, atol=0.2)
        end
    end
end


# Checks 8-???: GRF fields


# parameters shared by Checks 8-11: one fixed, moderately spiky surface
σ_test, l_test, seed_test = 0.3, 0.3, 1
lr_test = sample_log_radius(σ = σ_test, l = l_test, normalize = false, rng = Xoshiro(seed_test))

# Check 8: sampler sanity
@testset "Check 8: random surface sampler" begin
    dt, t_grid, tau_grid = make_grid(2^8 + 1)
    τ = collect(tau_grid)
    r = r_random(lr_test, τ)

    # is positive?
    @test all(r .> 0)
    # is even about t = 0?
    @test maximum(abs, r - r_random(lr_test, 2π .- τ)) < 1e-12
    # is_resolved correctly rejects too coarse grid?
    @test !is_resolved(r_random(lr_test, collect(make_grid(2^5 + 1)[3])))
    @test is_resolved(r_random(lr_test, collect(make_grid(2^7 + 1)[3])))
end