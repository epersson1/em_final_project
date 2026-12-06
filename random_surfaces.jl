# random Gaussian process surfaces that slot into
# existing build_curve code.
# Curves satisfy our requirements: positive, smooth, spikey

# Idea: define radius via an even gaussian process
# g(t) = μ + Σ_{m=1}^{M} aₘ cos(mt)
# aₘ = σ √S(m) ξₘ          ξₘ ~ N(0,1) iid
#
# then let r(t) = exp(g(t)) so it stays positive
using Random, FFTW

function spectrum(m; l, kind = :gaussian)
    if kind == :gaussian
        return exp(-(m * l)^2 / 2)
    # eventually might want Matern kernel
    else
        throw(ArgumentError("Kind not implemented yet."))
    end
end

# computes coeffs and returns a NamedTuple of useful things for defining surface
function sample_log_radius(; σ, l, μ = 0, M = nothing, normalize = false, rng)
    # my fave function :) if M is nothing, use default choice. 
    M = something(M, ceil(Int, 8.6 / l))
    a_m = zeros(M)
    # TODO can vectorize this v easily
    for m=1:M
        xi_m = randn(rng)
        S_m = spectrum(m; l=l)
        a_m[m] = σ * sqrt(S_m) * xi_m
    end
    return (; μ, σ, l, a_m, normalize)
end

# evaluate gaussian process given sample points t, log radius lr @ points
function eval_g(lr, t)
    @assert !lr.normalize       # these derivs not exact for normalization. Also not implemented yet.
    m = 1:length(lr.a_m)
    # precompute cos and sin to save some time
    C = cos.(t .* m')
    S = sin.(t .* m')
    # g and its derivs, analytically
    g   = lr.μ .+ C * lr.a_m
    dg  = -S * (m .* lr.a_m)
    ddg = -C * (m.^2 .* lr.a_m)
    return g, dg, ddg
end

# r(t) is exponential of log-radius
r_random(lr, t) =  exp.(eval_g(lr, t)[1])

function build_random(N, lr)
    dt, t_grid, tau_grid = make_grid(N)
    # eval on full grid
    τ = collect(tau_grid)
    g, dg, ddg = eval_g(lr, τ)
    r = r_random(lr, τ)
    dr = dg .* r
    ddr = @. (ddg + dg^2) * r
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

# Check that N is large enough to resolve spikes by ensuring fourier modes decay
function is_resolved(r_full; tol = 1e-12)
    r_hat = abs.(rfft(r_full))
    # check top quarter is small, relatively speaking
    top_q = @view r_hat[floor(Int, 0.75 * length(r_hat)) + 1 : end]
    return maximum(top_q) / r_hat[1] < tol
end