"""Test-wide settings, read before any test module imports numpy."""
import os

# numpy's BLAS starts one spinning thread per CPU in every process. The suite runs a worker per CPU, and the converter
# tests also fork pools, so each process's threads fight every other's for the cores: one 1 s test took 50 s to 100 s
# and a run could stall for the rest of the job. The tests multiply small matrices; one BLAS thread each is the fast
# setting and the same results.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"
