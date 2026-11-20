using LinearMaps, IterativeSolvers
include("Quadrature_rule.jl") # this defines the geometry of Gamma_0

# Uses the ideas built in Quadrature_rule.jl to build a naive iterative solver for the integral equation. 

# A function that takes in \varphi at a collection of points on Gamma_0 and applies the LHS operator of the integral equation 
# Assume varphi_vec contains varphi(x_i) where each x_i corresponds with a parameter value t_i (and this is known ahead of time)
# N is the length of varphi_vec
function LHS(varphi_vec)
    psi_vec = vcat(varphi_vec,-reverse(varphi_vec[2:end-1])) # length(tau_grid)
    return (1/2)*varphi_vec .+ dt*M_mat*psi_vec
end

# Reconstruct u(x) for some x away from Gamma_0
function u_recon_x(varphi_vec,x,tau_grid)
    psi_vec = vcat(varphi_vec,-reverse(varphi_vec[2:end-1])) # length(tau_grid) 
    M_vec = [M_x(x,tau) for tau in tau_grid]
    return dt*dot(psi_vec,M_vec)
end

# Lay down a grid on Gamma_0 
N = 2^8 
dt = pi/(N-1)
t_grid   = range(0, step=dt, length=N)
tau_grid = range(0, step=dt, length=2*N-2)
M_mat = [M(t,tau) for t in t_grid, tau in tau_grid]

# Compute RHS on grid 
k = 1
theta = pi/4 
d = [sin(theta), -cos(theta)]
d_prime = R*d
u_inc = x_vec -> exp(im*k*dot(d,x_vec)) - exp(im*k*dot(d_prime,x_vec))
u_inc_vec = [u_inc(z(t)) for t in t_grid]

# Initial guess for varphi is RHS
varphi_vec0 = -u_inc_vec

# Solve iteratively
A = FunctionMap{ComplexF64}(LHS,N)
varphi = gmres(A,-u_inc_vec,verbose=true,abstol=1e-12,reltol=1e-12,restart=2000)
plot(real.(varphi))

# CHECK 1: Does u=0 on the flat part of Gamma?
x_val = [-3;0]
u = u_recon_x(varphi,x_val,tau_grid)
# yes! 

# CHECK 2: constructing a solution 
# Let z be a point between Gamma_0 and the x-axis: 
z_pt = [0;1/2]
# Then u(x):=G(x,z) satisfies Helmholtz, and all BC's except for the one we enforce to get the integral equation. Compute u on Gamma_0:
Phi = (x,y) -> im/4 * hankelh1(0,k*norm(x-y)) 
G = (x,y) -> Phi(x,y) - Phi(x,R*y)
u_vec = [G(z(t),z_pt) for t in t_grid]
# Let this be the RHS of the integral equation and solve for varphi: 
varphi = gmres(A,u_vec,verbose=true,abstol=1e-12,reltol=1e-12,restart=2000)
# Check if our solution u matches the true solution at some point in Omega: 
x_val = [1;1]
my_u = u_recon_x(varphi,x_val,tau_grid) 
true_u = G(x_val,z_pt)
error = abs(my_u-true_u)/abs(true_u)

# Check 3: test convergence 
function check_2(N)
    global dt = pi/(N-1)
    t_grid   = range(0, step=dt, length=N)
    tau_grid = range(0, step=dt, length=2N-2)
    global M_mat = [M(t,tau) for t in t_grid, tau in tau_grid]
    z_pt = [0;1/2]
    u_vec = [G(z(t),z_pt) for t in t_grid]
    A = FunctionMap{ComplexF64}(LHS,N)
    varphi = gmres(A,u_vec,verbose=false,abstol=1e-12,reltol=1e-12,restart=2000)
    x_val = [1;1]
    my_u = u_recon_x(varphi,x_val,tau_grid) 
    true_u = G(x_val,z_pt)
    return abs(my_u-true_u)/abs(true_u)
end
N_vals = [2^5,2^6,2^7,2^8,2^9,2^10]
err_vals = zeros(length(N_vals))
for (i,N) in enumerate(N_vals)
    err_vals[i] = check_2(N)
end
scatter(N_vals,err_vals,xlabel="N",label="error at (1,1)",xaxis=:log2,yaxis=:log10)
plot!(N_vals, err_vals[1]*(N_vals[1]./N_vals).^3, label="N^-3", ls=:dash)






