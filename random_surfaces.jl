# random Gaussian process surfaces that slot into
# existing build_curve code.
# Curves satisfy our requirements: positive, smooth, spikey

# Idea: define radius via an even gaussian process
# g(t) = μ + Σ_{m=1}^{M} aₘ cos(mt)
# aₘ = σ √S(m) ξₘ          ξₘ ~ N(0,1) iid
#
# then let r(t) = exp(g(t)) so it stays positive.

using Random, FFTW

function spectrum(m; spectrum_params, kind = :gaussian)
    # spectrum_params contains diff things depending on what kind is
    if kind == :gaussian
        return exp(-(m * spectrum_params.l)^2 / 2)
    elseif kind == :pm
        # m_p: peak param, m_c: smooth high cutoff
        # wavenumber form of PM: S(k) ∝ k^-3 exp(-5/4 (k_p/k)^2)
        return m^(-3) * exp(-(5/4) * (spectrum_params.m_p / m)^2) * exp(-(m / spectrum_params.m_c)^2)
    else
        throw(ArgumentError("Kind not implemented yet."))
    end
end

# computes coeffs and returns a NamedTuple of useful things for defining surface
# old callers can still pass l = ... for the gaussian kind
function sample_log_radius(; σ, l = nothing, kind = :gaussian, spectrum_params = (; l),
                             μ = 0, M = nothing, normalize = true, rng)
    # my fave function :) if M is nothing, use default choice.
    M = something(M, default_M(kind, spectrum_params))
    xi = randn(rng, M)
    Sm = spectrum.(1:M; spectrum_params, kind)
    a_m = σ .* sqrt.(Sm) .* xi
    return (; μ, σ, kind, spectrum_params, a_m, Sm, normalize)
end

# truncate where √S(m) ~ 1e-16 relative to its envelope
function default_M(kind, spectrum_params)
    if kind == :gaussian
        return ceil(Int, 8.6 / spectrum_params.l)    # (ml)^2/2 ≈ 37
    elseif kind == :pm
        return ceil(Int, 6.1 * spectrum_params.m_c)  # (m/m_c)^2 ≈ 37
    else
        throw(ArgumentError("Kind not implemented yet."))
    end
end

# evaluate gaussian process given sample points t, log radius lr @ points
function eval_g(lr, t)
    m = 1:length(lr.a_m)
    C = cos.(t .* m')
    S = sin.(t .* m')
    g   = C * lr.a_m
    dg  = -S * (m .* lr.a_m)
    ddg = -C * (m.^2 .* lr.a_m)
    if lr.normalize
        g = g ./ sqrt.(C.^2 * lr.Sm)   # divide by s(t)
        dg, ddg = nothing, nothing     # exact derivs not implemented for normalized bc quotient rule annoying
    end
    return lr.μ .+ g, dg, ddg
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