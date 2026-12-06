# INVALID: saturating parameters without the saturating form

Run on macOS on 5 Dec 2026 with run_topology_sat.py, whose model change (variant_forms 'sat') was made only under
`if __name__ == '__main__'`. macOS starts multiprocessing workers by importing the script afresh, so the workers ran the
unmodified (additive) model with the sat-fit parameters, which were estimated together with the saturation and are too
strong without it: e.g. GLM-only complete graph wrong majority 0.60, mixed complete 0.41 (correct model: about 0).
The runner now applies the change at import and checks it in every worker. Do not use.
