using SpecialFunctions, LinearAlgebra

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
const R = [1 0; 0 -1]
z = t -> t <= pi ? top_z(t) : R*top_z(2*pi-t) 
dz = t -> t <= pi ? top_dz(t) : -R*top_dz(2*pi-t)
ddz = t -> t <= pi ? top_ddz(t) : R*top_ddz(2*pi-t)

# Normal vector (not unit length)
n = t -> [dz(t)[2],-dz(t)[1]]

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




