# Monte Carlo driver. Loaded by main.jl, which includes the solver and surface files first.
using Printf

# Function that runs a SINGLE realization of an ocean
function sim_one(seed, params)
    rng = Xoshiro(seed)
    lr = sample_log_radius(; σ=params.σ, l=params.l, μ=params.μ,
                             M=params.M, normalize=params.normalize, rng)
    N = params.N0
    # initialize outside loop
    local r
    is_valid = false
    while N <= params.N_max
        _, _, tau_grid = make_grid(N)
        r_full = r_random(lr, collect(tau_grid)) # build r on full τ grid for resolution check
        if is_resolved(r_full)
            r = r_full[1:N]
            is_valid = true
            break
        end
        N = 2N - 1
    end
    # if not valid, quit now
    # (same fields, same order as the normal return below)
    is_valid || return (; seed, A = NaN + 0im, useable_N = N, rmax = NaN, is_valid)
    # if valid, do the rest of the solve!
    curve = build_curve(r)
    M_mat = kernel_matrix(curve, params.k)
    u_inc = incident_field(params.k, params.theta)
    rhs   = -eval_on_curve(u_inc, curve)
    varphi = solve_ie(M_mat, curve.dt, rhs; verbose=false)  # TODO make this return gmres's log for iteration counts
    xhat = [-sin(params.theta), cos(params.theta)]   # x̂ = −d for backscatter
    A = eval_at_farfield(varphi, curve, params.k, xhat)
    return (; seed, A, useable_N = N, rmax = maximum(r), is_valid)
end

# Main driver, run sim_one multiple times and record results
# This should probably save outputs to some data file
# bc we might change waht our cutoff is later
function run_mc(params; n_samples, base_seed = 1000)
    results = [] 
    t_start = time()
    for i in 1:n_samples
        seed = base_seed + i
        res = sim_one(seed, params)
        push!(results, res)
        # progress print
        elapsed = time() - t_start
        @printf("draw %d / %d   seed = %d   N = %d   |A|^2 = %.3e   (%.1f s so far)\n",
                i, n_samples, seed, res.useable_N, abs2(res.A), elapsed)
    end
    return results
end

# Write results to a text file
# A is complex, so we store its real and imaginary parts as separate columns.
function save_mc(results, params, filename)
    open(filename, "w") do io
        # header: params on the first line, then column names
        println(io, "# params = ", params)
        println(io, "seed\tRe_A\tIm_A\tabs2_A\tuseable_N\trmax\tis_valid")
        for res in results
            row = (res.seed, real(res.A), imag(res.A), abs2(res.A), res.useable_N, res.rmax, res.is_valid)
            println(io, join(row, "\t"))   # tab-separated so we could eventually read as a .tsv for analysis
        end
    end
    println("Saved ", length(results), " draws to ", filename)
end

# params = (; k = 5.0, theta = π/4, σ = 0.3, l = 0.5, μ = 0.0, M = nothing,
#             normalize = false, N0 = 2^6 + 1, N_max = 2^10 + 1)
# results = run_mc(params; n_samples = 10)
# save_mc(results, params, "data/mc_test.txt")