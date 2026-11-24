using SpecialFunctions, LinearAlgebra, FFTW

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

# Function to create a generic curve
# r = array of radii at the N points of Γ₀
function build_curve(r)
    N = length(r)
    N_C = 2N - 2 # total number of curve points
    dt, t_grid, tau_grid = make_grid(N)
    # Preallocate space for Z
    Z = zeros(2, N_C)
    # Fill top side nodes with positions in (x,y) space
    Z[:, 1:N] = r' .* [cos.(t_grid)'; sin.(t_grid)']
    # Fill underside nodes by reflection
    Z[:, N+1:2N-2] = R * Z[:, N-1:-1:2]

    # Compute derivs with FFT
    ν = fftfreq(N_C, N_C) # wavenumbers [0, 1, ..., N_C/2 - 1, -N_C/2, ..., -1]
    z_hat = fft(Z, 2)
    dZ_hat = im .* ν' .* z_hat
    dZ_hat[:, N_C ÷ 2 + 1] .= 0 # Nyquist mode
    ddZ_hat = -(ν' .^ 2) .* z_hat
    dZ = real.(ifft(dZ_hat, 2))
    ddZ = real.(ifft(ddZ_hat, 2))

    # Normal vector computed same way
    nZ = [dZ[2,:]'; -dZ[1,:]']

    return Curve(N, dt, collect(tau_grid), Z, dZ, ddZ, nZ)
end

# Special case of build_curve for exact semicircle
# Same as Annie's OG, but arrays of points instead of functions
function build_semicircle(N)
    dt, t_grid, tau_grid = make_grid(N)
    # Describe the curve Γ₀: (x,y)=\mathbf{z}(t) for t in [0,2π]
    Z = [cos.(tau_grid)'; sin.(tau_grid)']
    dZ = [-sin.(tau_grid)'; cos.(tau_grid)']
    ddZ = [-cos.(tau_grid)'; -sin.(tau_grid)']
    # Normal vector (not unit length)
    nZ = [dZ[2,:]'; -dZ[1,:]']

    return Curve(N, dt, collect(tau_grid), Z, dZ, ddZ, nZ)
end

# Wiggle function - can be passed into build_curve when sampled, 
#                   also used analytically in build_wiggle
r_wiggle(t; ε=0.3, m = 2) = 1 + ε * cos(m * t)

# Special case of known smooth curve
function build_wiggle(N; ε = 0.3, m = 2)
    # required for symmetry and well-posedness
    @assert isinteger(m) && abs(ε) < 1
    dt, t_grid, tau_grid = make_grid(N)
    # eval on full grid
    τ = collect(tau_grid)
    r = r_wiggle.(τ; ε, m)
    dr = @. -m * ε * sin(m * τ)
    ddr = @. -m^2 * ε * cos(m * τ)
    # evaluate all derivs
    # annoying but probably right
    Z = [(r .* cos.(τ))'; (r .* sin.(τ))']
    dZ = [(r .* -sin.(τ) + dr .* cos.(τ))'; (r .* cos.(τ) + dr .* sin.(τ))']
    ddZ = [(r .* -cos.(τ) + dr .* -sin.(τ) + dr .* -sin.(τ) + ddr .* cos.(τ))';
            (r .* -sin.(τ) + dr .* cos.(τ) + dr .* cos.(τ) + ddr .* sin.(τ))']
    # Normal vector (not unit length)
    nZ = [dZ[2,:]'; -dZ[1,:]']
    return Curve(N, dt, τ, Z, dZ, ddZ, nZ)
end


# Kernel 
# i = node on Γ₀ ∈ [1, ..., N]
# j = node on C ∈ [1, ..., 2N-2]
function M(i, j, curve, k)
    d = curve.Z[:, i] - curve.Z[:,j]; r = norm(d)
    if i==j   # diagonal limit
        a, b = curve.dZ[:, i], curve.ddZ[:, i]
        return complex((a[2]*b[1] - a[1]*b[2]) / (4pi*dot(a, a)))
    end
    return im*k/4 * hankelh1(1, k*r) / r * dot(curve.nZ[:,j], d)
end

# First variable given is a position in space x instead of t.
# Since x_vec is not on Gamma_0, don't need limit when x_vec is close to z(tau)
function M_x(x_vec, j, curve, k)
    d = x_vec - curve.Z[:, j]; r = norm(d)
    return im*k/4 * hankelh1(1, k*r) / r * dot(curve.nZ[:, j], d)
end

# Use trapezoidal rule to integrate
# TODO: not used anywhere, not updated 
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




