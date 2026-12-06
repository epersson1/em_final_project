using LinearMaps, IterativeSolvers
include("Quadrature_rule.jl") # this defines the geometry of Gamma_0

# Uses the ideas built in Quadrature_rule.jl to build a naive iterative 
# solver for the integral equation. 

# does what it says on the tin lol
function eval_on_curve(f, curve)
    return [f(curve.Z[:, i]) for i in 1:curve.N]
end

# Build kernel matrix given curve
function kernel_matrix(curve, k)
    N = curve.N
    return [M(i,j, curve, k) for i=1:N, j=1:(2N-2)]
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
function u_recon_x(varphi_vec, x, curve, k)
    psi_vec = odd_extension(varphi_vec) # length(tau_grid)
    M_vec = [M_x(x, j, curve, k) for j in 1:length(curve.tau)]
    # dot(u,v) = conj(u) * v. Need manual implementation
    return curve.dt * sum(psi_vec .* M_vec)
end

# Return A in the far field, for a direction xhat pointing upwards
function eval_at_farfield(varphi, curve, k, xhat)
    psi_vec = odd_extension(varphi)
    # A(x̂) = e^{iπ/4}/√(8πk) · dt · Σ_j ψ_j · (−ik)(x̂·nZ_j) · e^{−ik x̂·Z_j}
    coefficient = exp(im * π / 4) / sqrt(8 * π * k) * curve.dt
    xn = vec(xhat' * curve.nZ) # x̂·nZ_j
    xz = vec(xhat' * curve.Z)  # x̂·Z_j
    return coefficient * sum(psi_vec .* (-im * k) .* xn .* exp.(-im * k .* xz))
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
function point_source_error(curve; z_pt=[0; 1/2], x_val=[1,1], k=1, verbose=false)
    # Construct kernel matrix
    M_mat = kernel_matrix(curve, k)
    # Compute RHS on Γ₀ exactly from G 
    G_one_arg(x) = G(x, z_pt, k)
    u_vec = eval_on_curve(G_one_arg, curve)
    # Solve for varphi using u_vec as RHS
    varphi = solve_ie(M_mat, curve.dt, u_vec, verbose=verbose)

    # Check if soluion u matches true at sample point in Ω
    my_u = u_recon_x(varphi, x_val, curve, k) 
    true_u = G(x_val, z_pt, k)
    error = abs(my_u-true_u)/abs(true_u)
    return error
end





