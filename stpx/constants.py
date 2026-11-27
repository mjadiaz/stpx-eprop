"""Model constants (Section II-A of the paper)."""
import math

DT = 10.0                         # time step (ms)
TAU_M, TAU_OUT = 20.0, 50.0       # membrane and readout time constants (ms)
ALPHA = math.exp(-DT / TAU_M)     # membrane decay per step
KAPPA = math.exp(-DT / TAU_OUT)   # readout-filter decay per step
THETA = 1.0                       # firing threshold
GAMMA, WIDTH = 0.3, 0.5           # surrogate derivative: height factor and half-width
REC_RATE_HZ = 10.0                # presynaptic rate at which release is normalized to 1 per spike
