using Plots, DelimitedFiles, Printf

include("Naive_solver.jl")
include("semicircle_exact.jl") # defines u_exact_semicircle

# Produces the two semicircle figures and saves their data:
#   1. total field u + u_inc from the solver and from the exact solution
#   2. convergence of the solver's error as N increases, at several points in Ω
# Data goes to the shared data folder (Electromagnetics Final Project/data),
# quick-look PNGs to plots/.

# parameters
k = 5
theta = π/4
N_field = 2^9   # nodes on Γ₀ used for the field plot
# The plain trapezoidal rule is inaccurate for targets within a few node spacings
# of Γ₀ (near-singular integrand), so the field plot skips |x| < r_min.
r_min = 1.02

data_dir = joinpath(@__DIR__, "..", "data")
mkpath(data_dir)
plots_dir = joinpath(@__DIR__, "plots")
mkpath(plots_dir)

u_inc = incident_field(k, theta)

# Solve the integral equation on the semicircle with N nodes
function solve_semicircle(N, k, u_inc)
    curve = build_semicircle(N)
    M_mat = kernel_matrix(curve, k)
    rhs = -eval_on_curve(u_inc, curve)
    varphi = solve_ie(M_mat, curve.dt, rhs; verbose=false)
    return curve, varphi
end

# ---------------------------------------------------------------------------
# Figure 1: total field, solver vs exact
# ---------------------------------------------------------------------------
xs = range(-3, 3, length=91)   # grid kept small enough for pdflatex + pgfplots
ys = range(0, 3, length=46)
curve, varphi = solve_semicircle(N_field, k, u_inc)

# total field on the grid; NaN inside the semicircle (not part of Ω) and in
# the thin band |x| < r_min next to Γ₀
u_solver = fill(NaN + NaN*im, length(ys), length(xs))
u_true   = fill(NaN + NaN*im, length(ys), length(xs))
for (j, x) in enumerate(xs), (i, y) in enumerate(ys)
    p = [x; y]
    norm(p) < r_min && continue
    u_solver[i, j] = u_recon_x(varphi, p, curve, k) + u_inc(p)
    u_true[i, j]   = u_exact_semicircle(p, k, theta) + u_inc(p)
end

# pgfplots-friendly format: one line per point, a blank line after each row of y
open(joinpath(data_dir, "semicircle_field.dat"), "w") do io
    println(io, "x y Re_solver Re_true abs_err")
    for (i, y) in enumerate(ys)
        rows = [[x, y, real(u_solver[i, j]), real(u_true[i, j]),
                 abs(u_solver[i, j] - u_true[i, j])] for (j, x) in enumerate(xs)]
        writedlm(io, permutedims(hcat(rows...)), ' ')
        println(io)
    end
end

mask = .!isnan.(real.(u_true))
@printf("Field plot (N = %d, k = %g, |x| ≥ %.2f): max |error| = %.2e, max |u_tot| = %.2f\n",
        N_field, k, r_min, maximum(abs.(u_solver[mask] - u_true[mask])), maximum(abs.(u_true[mask])))

clim = (-2, 2)
p1 = heatmap(xs, ys, real.(u_solver), title="Solver", clims=clim, aspect_ratio=1, c=:balance)
p2 = heatmap(xs, ys, real.(u_true),   title="Exact",  clims=clim, aspect_ratio=1, c=:balance)
savefig(plot(p1, p2, layout=(1, 2), size=(1100, 300)), joinpath(plots_dir, "semicircle_field.png"))

# ---------------------------------------------------------------------------
# Figure 2: convergence in N at several points in Ω
# ---------------------------------------------------------------------------
N_vals = [2^4, 2^5, 2^6, 2^7, 2^8, 2^9, 2^10]
x_pts = [[1; 1], [0; 2], [-2; 0.5], [3; 3]]
u_exact_pts = [u_exact_semicircle(p, k, theta) for p in x_pts]

err = zeros(length(N_vals), length(x_pts))
for (n, N) in enumerate(N_vals)
    c, φ = solve_semicircle(N, k, u_inc)
    for (m, p) in enumerate(x_pts)
        err[n, m] = abs(u_recon_x(φ, p, c, k) - u_exact_pts[m]) / abs(u_exact_pts[m])
    end
end

open(joinpath(data_dir, "semicircle_convergence.dat"), "w") do io
    println(io, "N " * join(["err$m" for m in 1:length(x_pts)], " "))
    writedlm(io, [N_vals err], ' ')
end

println("\n    N    " * join([@sprintf("%-12s", "x = $(p')") for p in x_pts]))
for (n, N) in enumerate(N_vals)
    @printf("%5d    %s\n", N, join([@sprintf("%-12.2e", e) for e in err[n, :]]))
end

p3 = plot(N_vals, err, xaxis=:log2, yaxis=:log10, marker=:circle,
          label=permutedims(["x = $(p')" for p in x_pts]), xlabel="N", ylabel="relative error")
plot!(p3, N_vals, err[3, 1] .* (N_vals[3] ./ N_vals).^3, ls=:dash, color=:black, label="N⁻³")
savefig(p3, joinpath(plots_dir, "semicircle_convergence.png"))
