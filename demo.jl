include("Naive_solver.jl")

# Reproduce behavior of Annie's original Naive_solver.jl
# using new function approach

N = 2^8
k = 1
theta = π/4

curve = build_semicircle(N)
M_mat = kernel_matrix(curve, k)

println("Solve 1: incident plane wave")
x = [1;1]
u_inc = incident_field(k, theta)
rhs = -eval_on_curve(u_inc, curve)
varphi = solve_ie(M_mat, curve.dt, rhs; verbose=true)
u = u_recon_x(varphi, x, curve, k)

println("Solve 2: point source check")
curve = build_semicircle(N)
point_source_error(curve; verbose=true)


