include("Naive_solver.jl")

# Reproduce behavior of Annie's original Naive_solver.jl
# using new function approach

N = 2^8
k = 1
theta = π/4

dt, t_grid, tau_grid = make_grid(N)
M_mat = kernel_matrix(t_grid, tau_grid, k)

println("Solve 1: incident plane wave")
x = [1;1]
u_inc = incident_field(k, theta)
rhs = -eval_on_curve(u_inc, t_grid)
varphi = solve_ie(M_mat, dt, rhs;verbose=true)
u = u_recon_x(varphi, x, tau_grid, dt, k)

println("Solve 2: point source check")
point_source_error(N;verbose=true)


