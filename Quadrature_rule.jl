using SpecialFunctions, LinearAlgebra

# This is the first, naive attempt at computing the convolution of a function φ 
# with the Green's function G on Γ₀, the unit circle in the upper-half plane. 
# Extension of this to an arbitrary Γ₀ (i.e. when Γ₀ is given as just a collection 
# of points in ℝ²) needs to be investigated.

# General structure to hold curves
struct Curve
    N::Int                        # number of nodes on Γ₀
    dt::Float64                   # node spacing, π/(N-1)
    tau::Vector{Float64}          # tau_grid
    Z::Matrix{Float64}            # 2 × (2N - 2)
    dZ::Matrix{Float64}           # 2 × (2N - 2)
    ddZ::Matrix{Float64}          # 2 × (2N - 2)
    nZ::Matrix{Float64}           # normal vector
end

const R = [1 0; 0 -1]

# Lay down a grid on Gamma_0 
function make_grid(N)
    dt = π/(N-1)
    t_grid   = range(0, step=dt, length=N)
    tau_grid = range(0, step=dt, length=2*N-2)
    return dt, t_grid, tau_grid
end

# Returns a semicircle represented as a Curve
# Same as Annie's OG, but arrays of points instead of functions
function build_semicircle(N)
    dt, t_grid, tau_grid = make_grid(N)
    # Describe the curve Γ₀: (x,y)=\mathbf{z}(t) for t in [0,2π]
    z = [cos.(tau_grid)'; sin.(tau_grid)']
    dz = [-sin.(tau_grid)'; cos.(tau_grid)']
    ddz = [-cos.(tau_grid)'; -sin.(tau_grid)']
    # Normal vector (not unit length)
    nZ = [dz[2,j], dz[1,j]]

    return Curve(N, dt, collect(tau_grid), z, dz, ddz, nZ)
end

# Kernel 
function M(t, tau, k)
    d = z(t) - z(tau); r = norm(d)
    if r < 1e-12   # diagonal limit
        a, b = dz(t), ddz(t)
        return complex((a[2]*b[1] - a[1]*b[2]) / (4pi*dot(a, a)))
    end
    return im*k/4 * hankelh1(1, k*r) / r * dot(n(tau), d)
end

# First variable given is a position in space x instead of t.
# Since x_vec is not on Gamma_0, don't need limit when x_vec is close to z(tau)
function M_x(x_vec, tau, k)
    d = x_vec - z(tau); r = norm(d)
    return im*k/4 * hankelh1(1, k*r) / r * dot(n(tau), d)
end

# Use trapezoidal rule to integrate 
function trapz(t_val,dtau)
    integrand(t,tau) = M(t,tau,k) * psi(tau)
    tau_grid = dtau:dtau:2 * pi - dtau
    integral = 1/2 * (integrand(t_val,0) + integrand(t_val,2*pi))
    for tau in tau_grid
        integral += integrand(t_val,tau)
    end
    return dtau * integral
end


# u(x):=G(x,z) satisfies Helmholtz
# Used for testing
Phi(x,y,k) = im/4 * hankelh1(0,k*norm(x-y)) 
G(x,y,k) = Phi(x,y,k) - Phi(x,R*y,k)




