using LinearMaps, IterativeSolvers
include("Quadrature_rule.jl") # this defines the geometry of Gamma_0

# Uses the ideas built in Quadrature_rule.jl to build a naive iterative 
# solver for the integral equation. 

# Lay down a grid on Gamma_0 
function make_grid(N)
    dt = π/(N-1)
    t_grid   = range(0, step=dt, length=N)
    tau_grid = range(0, step=dt, length=2*N-2)
    return dt, t_grid, tau_grid
end

# does what it says on the tin lol
function eval_on_curve(f, t_grid)
    return [f(z(t)) for t in t_grid]
end

# Build kernel matrix given grid
function kernel_matrix(t_grid, tau_grid, k)
    return [M(t, tau, k) for t in t_grid, tau in tau_grid]
end

# ϕ → ψ, by reflection + sign flip
function odd_extension(varphi_vec)
    return vcat(varphi_vec,-reverse(varphi_vec[2:end-1]))
end

# Apply the LHS operator of the integral equation on varphi_vec
# Assume varphi_vec contains varphi(x_i) where each x_i 
# corresponds with an a priori known parameter value t_i
function LHS(varphi_vec, dt, M_mat)
    psi_vec = odd_extension(varphi_vec) # length(tau_grid)
    return (1/2)*varphi_vec .+ dt*M_mat*psi_vec
end

# solve iteratively
function solve_ie(M_mat, dt, rhs; tol=1e-12, verbose=true)
    N = length(rhs)
    # single-input version of LHS
    apply_lhs(v) = LHS(v, dt, M_mat)
    A = FunctionMap{ComplexF64}(apply_lhs,N)
    varphi = gmres(A,rhs,verbose=verbose,abstol=tol,reltol=tol,restart=2000)
    return varphi
end

# Reconstruct u(x) for some x away from Gamma_0
function u_recon_x(varphi_vec, x, tau_grid, dt, k)
    psi_vec = odd_extension(varphi_vec) # length(tau_grid) 
    M_vec = [M_x(x, tau, k) for tau in tau_grid]
    # dot(u,v) = conj(u) * v. Need manual implementation
    return dt * sum(psi_vec .* M_vec)
end

# Returns a function that can compute u_inc on grid
# doesn't depend on any specific grid yet
function incident_field(k, theta)
    d = [sin(theta), -cos(theta)]
    d_prime = R*d
    u_inc = x_vec -> exp(im * k * dot(d,x_vec)) - exp(im * k * dot(d_prime,x_vec))
    return u_inc
end

# With z_pt between Γ₀ and x-axis, u(x):=G(x,z) satisfies Helmholtz, 
# and all BC's except for the one we enforce to get the integral equation.
function point_source_error(N; z_pt=[0; 1/2], x_val=[1,1], k=1, verbose=false)
    # Construct the grid
    dt, t_grid, tau_grid = make_grid(N)
    # Construct kernel matrix
    M_mat = kernel_matrix(t_grid, tau_grid, k)
    # Compute RHS on Γ₀ exactly from G 
    G_one_arg(x) = G(x, z_pt, k)
    u_vec = eval_on_curve(G_one_arg, t_grid)
    # Solve for varphi using u_vec as RHS
    varphi = solve_ie(M_mat, dt, u_vec, verbose=verbose)

    # Check if soluion u matches true at sample point in Ω
    my_u = u_recon_x(varphi,x_val,tau_grid,dt, k) 
    true_u = G(x_val, z_pt, k)
    error = abs(my_u-true_u)/abs(true_u)
    return error
end





