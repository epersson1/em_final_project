# Exact solution for the semicircle Γ₀ = {|x| = 1, y ≥ 0}, used by
# semicircle_test.jl and semicircle_plots.jl.
#
# By reflection, the half-space problem with a semicircular bump is equivalent to
# scattering off a sound-soft unit disk with the odd incident field
#     u_inc = e^{ik d·x} - e^{ik d'·x},
# so the exact scattered field is the disk response to e^{ik d·x} minus the disk
# response to e^{ik d'·x}. For a plane wave in direction α, the sound-soft disk of
# radius a scatters
#     u_s(x) = -Σₙ iⁿ Jₙ(ka)/Hₙ(ka) Hₙ(kr) e^{in(φ-α)},   x = r(cos φ, sin φ).

# Exact scattered field at x (|x| > a) for incidence angle theta
function u_exact_semicircle(x, k, theta; a=1.0, nmax=ceil(Int, k*a) + 40)
    r = norm(x)
    ϕ = atan(x[2], x[1])
    # cis(n*π/2) = iⁿ, written this way so negative n is safe
    u_disk(α) = -sum(cis(n*π/2) * besselj(n, k*a) / hankelh1(n, k*a) *
                     hankelh1(n, k*r) * cis(n*(ϕ - α)) for n in -nmax:nmax)
    α  = atan(-cos(theta), sin(theta))   # direction angle of d  = (sin θ, -cos θ)
    α′ = atan( cos(theta), sin(theta))   # direction angle of d' = (sin θ,  cos θ)
    return u_disk(α) - u_disk(α′)
end
