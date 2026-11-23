using Test, Printf

include("Naive_solver.jl")

# CHECK 1: Does u=0 on the flat part of Gamma?
function check_1(N; x_val = [-3;0], k = 1, theta = π/4)
    # Construct the grid
    dt, t_grid, tau_grid = make_grid(N)
    # Construct kernel matrix
    M_mat = kernel_matrix(t_grid, tau_grid, k)
    # get incoming field
    u_inc = incident_field(k, theta)
    # Solve integral equation
    rhs = -eval_on_curve(u_inc, t_grid)
    varphi = solve_ie(M_mat, dt, rhs; verbose=false)
    # reconstruct solution
    u = u_recon_x(varphi, x_val, tau_grid, dt, k)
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
    N = 2^8

    errs = Float64[]
    @testset "z = $z_pt, x = $x_pt, k = $k" for z_pt in z_pts, x_pt in x_pts, k in k_vals
        err = point_source_error(N; z_pt = z_pt, x_val = x_pt, k = k)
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
        err = point_source_error(N)
        push!(err_vals, err)
        if length(err_vals) > 1
            # Each error smaller than previous
            @test err_vals[end] < err_vals[end-1]
            # Correct rate
            @test isapprox(log2(err_vals[end-1]/err_vals[end]), 3, atol=0.2)
        end
    end
end