using SpecialFunctions, Plots, LinearAlgebra, DelimitedFiles

# This is the first, naive attempt at computing the convolution of a function φ 
# with the Green's function G on Γ₀, the unit circle in the upper-half plane. 
# Extension of this to an arbitrary Γ₀ (i.e. when Γ₀ is given as just a collection 
# of points in ℝ²) needs to be investigated. 

# Describe the curve Γ₀: (x,y)=\mathbf{z}(t) for t in [0,π]
top_z = t -> [cos(t); sin(t)]
top_dz = t -> [-sin(t); cos(t)]
top_ddz = t -> [-cos(t); -sin(t)]

# Extend the definition for t in [π,2π] 
# (this isn't necessary for a perfect circle but will be in general)
R = [1 0; 0 -1]
z = t -> t <= pi ? top_z(t) : R*top_z(2*pi-t) 
dz = t -> t <= pi ? top_dz(t) : -R*top_dz(2*pi-t)
ddz = t -> t <= pi ? top_ddz(t) : R*top_ddz(2*pi-t)

# Normal vector (not unit length)
n = t -> [dz(t)[2],-dz(t)[1]]

# Kernel 
k = 1
function M(t, tau)
    d = z(t) - z(tau); r = norm(d)
    if r < 1e-12   # diagonal limit
        a, b = dz(t), ddz(t)
        return complex((a[2]*b[1] - a[1]*b[2]) / (4pi*dot(a, a)))
    end
    return im*k/4 * hankelh1(1, k*r) / r * dot(n(tau), d)
end

# First variable given is a position in space x instead of t.
# Since x_vec is not on Gamma_0, don't need limit when x_vec is close to z(tau)
function M_x(x_vec, tau)
    d = x_vec - z(tau); r = norm(d)
    return im*k/4 * hankelh1(1, k*r) / r * dot(n(tau), d)
end

# Varphi is some smooth function of 2 variables on Gamma_0
# Note: varphi(x,y) must be odd in y (this ensures that psi is smooth but it 
# also can be shown that any varphi satisfying our integral equation is odd)
varphi = x_vec -> x_vec[2]
# parametrize 
varphi_t = t -> varphi(z(t))
# extend to image of Gamma_0 
psi = t -> t <= pi ? varphi_t(t) : -varphi(R*z(t))

# Plot integrand 
t = pi/2 
ntau = 2^9
dtau = 2*pi/ntau
tau_grid = 0:dtau:2*pi
plot(tau_grid,real.(M.(t,tau_grid)),xlabel="tau",label=false)
Mvals = M.(t, tau_grid)
mkpath("Fall Semester 4/Electromagnetics Final Project/data")
open("Fall Semester 4/Electromagnetics Final Project/data/M_kernel_t_pi2.dat", "w") do io
    println(io, "tau ReM ImM")
    writedlm(io, [collect(tau_grid) real.(Mvals) imag.(Mvals)], ' ')
end

plot(tau_grid, real.(M.(t,tau_grid)).*psi.(tau_grid),xlabel="tau",label=false,title="M(t,tau)*psi(tau)")

# Use trapezoidal rule to integrate 
integrand = (t,tau) -> M(t,tau)*psi(tau)
function trapz(t_val,dtau)
    tau_grid = dtau:dtau:2*pi-dtau
    integral = 1/2 * (integrand(t_val,0) + integrand(t_val,2*pi))
    for tau in tau_grid
        integral += integrand(t_val,tau)
    end
    return dtau * integral
end






