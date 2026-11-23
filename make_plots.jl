using Plots, DelimitedFiles, Printf

include("Naive_solver.jl")

# default parameters
k=1 
N = 2^8
theta = π/4

# setup directories consistently
plots_dir = joinpath(@__DIR__, "plots")
mkpath(plots_dir)
data_dir = joinpath(@__DIR__, "data")
mkpath(data_dir)

# Plot 1: Integrand + Data file
t = pi/2 
ntau = 2^9
dtau = 2*pi/ntau
tau_grid = 0:dtau:2*pi
Mvals = M.(t, tau_grid, k)
open(joinpath(data_dir, "M_kernel_t_pi2.dat"), "w") do io
    println(io, "tau ReM ImM")
    writedlm(io, [collect(tau_grid) real.(Mvals) imag.(Mvals)], ' ')
end
p_integrand = plot(tau_grid,real.(M.(t,tau_grid,k)),xlabel="tau",label=false)
savefig(p_integrand, joinpath(plots_dir, "kernel_t_pi2.png"))

# Plot 2: M ⋅ ψ
# Varphi is some smooth function of 2 variables on Gamma_0
# Note: varphi(x,y) must be odd in y (this ensures that psi is smooth but it 
# also can be shown that any varphi satisfying our integral equation is odd)
varphi_demo(x_vec) = x_vec[2]
# parametrize 
varphi_t_demo(t) = varphi_demo(z(t))
# extend to image of Gamma_0 
psi_demo(t) = t <= pi ? varphi_t_demo(t) : -varphi_demo(R*z(t))

p_m_psi = plot(tau_grid, real.(M.(t,tau_grid,k)).*psi_demo.(tau_grid),xlabel="tau",label=false,title="M(t,tau)*psi(tau)")
savefig(p_m_psi, joinpath(plots_dir, "demo_m_psi.png"))

# Plot 3: Solved ϕ
dt, t_grid, tau_grid = make_grid(N)
# Construct kernel matrix
M_mat = kernel_matrix(t_grid, tau_grid, k)
# get incoming field and solve
u_inc = incident_field(k, theta)
rhs = -eval_on_curve(u_inc, t_grid)
varphi = solve_ie(M_mat, dt, rhs;verbose=true)
p_incident = plot(t_grid, real.(varphi), label="real part of φ")
plot!(p_incident, t_grid, imag.(varphi), label="imag part of φ")
savefig(p_incident, joinpath(plots_dir, "incident_wave.png"))


# Plot 4: convergence
N_vals = [2^5,2^6,2^7,2^8,2^9,2^10]
err_vals = zeros(length(N_vals))
for (i,N) in enumerate(N_vals)
    err_vals[i] = point_source_error(N)
end
p_conv = scatter(N_vals,err_vals,xlabel="N",label="error at (1,1)",xaxis=:log2,yaxis=:log10)
plot!(p_conv, N_vals, err_vals[1]*(N_vals[1]./N_vals).^3, label="N^-3", ls=:dash)
savefig(p_conv, joinpath(plots_dir, "grid_convergence.png"))