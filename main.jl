# main.jl: run the whole project

include("Naive_solver.jl")      # (also loads Quadrature_rule.jl)
include("random_surfaces.jl")
include("monte_carlo.jl") 


params = (; k = 5.0,             # wavenumber
            theta = 4π/9,         # incidence angle from vertical
            σ = 0.3,             # roughness of the log-radius
            l = 0.5,             # correlation length
            μ = 0.0,             # mean log-radius
            M = nothing,         # number of Fourier modes (nothing = default)
            normalize = true,    # true ok, just gives up analytic derivs
            N0 = 2^6 + 1,        # starting grid size
            N_max = 2^10 + 1)    # give up past this grid size

results = run_mc(params; n_samples = 5000)
save_mc(results, params, "data/80_deg_grazing.txt")
