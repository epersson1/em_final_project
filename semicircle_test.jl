using Test, Printf

include("Naive_solver.jl")
include("semicircle_exact.jl") # defines u_exact_semicircle

# Tests the solver on the semicircle Γ₀ = {|x| = 1, y ≥ 0} against the exact
# solution of the plane-wave problem (see semicircle_exact.jl).

# Relative error of the solver at x_val, for a semicircle with N nodes on Γ₀
function plane_wave_error(N; k=1, theta=π/4, x_val=[1; 1])
    curve = build_semicircle(N)
    M_mat = kernel_matrix(curve, k)
    rhs = -eval_on_curve(incident_field(k, theta), curve)
    varphi = solve_ie(M_mat, curve.dt, rhs; verbose=false)
    my_u = u_recon_x(varphi, x_val, curve, k)
    true_u = u_exact_semicircle(x_val, k, theta)
    return abs(my_u - true_u) / abs(true_u)
end

# Sanity check of the exact solution itself: total field vanishes on the circle
@testset "Exact solution: u + u_inc = 0 on |x| = 1" begin
    for k in [1, 5], theta in [0, π/4, 1.4]
        u_inc = incident_field(k, theta)
        for ϕ in range(0.1, π - 0.1, length=7)
            x = [cos(ϕ); sin(ϕ)]
            @test abs(u_exact_semicircle(x, k, theta) + u_inc(x)) < 1e-12
        end
    end
end

# Error small at fixed N, over several wavenumbers, angles and target points
@testset "Plane wave vs exact solution" begin
    tol = 1e-5
    x_pts = [[1;1], [0;2], [-2;0.5], [3;3]]
    k_vals = [1, 2, 3]
    theta_vals = [0, π/4, π/3]
    errs = Float64[]
    @testset "k = $k, θ = $(round(theta, digits=3)), x = $x" for k in k_vals, theta in theta_vals, x in x_pts
        err = plane_wave_error(2^8; k=k, theta=theta, x_val=x)
        push!(errs, err)
        @test err < tol
    end
    @printf("Worst error over %d cases = %.2e (tol = %.0e)\n", length(errs), maximum(errs), tol)
end

# Convergence in N
@testset "Grid convergence" begin
    N_vals = [2^5, 2^6, 2^7, 2^8, 2^9]
    err_vals = [plane_wave_error(N; k=3) for N in N_vals]
    println("\n    N    rel. error    observed order")
    for (i, N) in enumerate(N_vals)
        order = i == 1 ? "" : @sprintf("%.2f", log2(err_vals[i-1] / err_vals[i]))
        @printf("%5d    %.3e    %s\n", N, err_vals[i], order)
    end
    # Plain trapezoidal rule: expect roughly third order, so errors must decrease
    @test all(diff(err_vals) .< 0)
end
