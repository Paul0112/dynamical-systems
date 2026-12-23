"""Reusable functions for the notebooks"""
import numpy as np
from scipy.integrate import solve_ivp
from sklearn.metrics import precision_score, recall_score, f1_score


def lotka_volterra(t, z, alpha=1.1, beta=0.4, delta=0.1, gamma=0.4):
    """Lotka-Volterra vector field; parameter order: alpha, beta, delta, gamma."""
    x, y = z
    return np.array([alpha*x - beta*x*y, delta*x*y - gamma*y])


def simulate_system(system, t_eval, z0, args=(), rtol=1e-9, atol=1e-9):
    """Integrate an ODE and return t and X (samples by states)."""
    t_eval = np.asarray(t_eval, dtype=float)
    sol = solve_ivp(system, (t_eval[0], t_eval[-1]), z0, t_eval=t_eval,args=args, rtol=rtol, atol=atol)
    if not sol.success:raise RuntimeError(sol.message)
    return sol.t, sol.y.T


def Theta_functions(*args):
    columns = [np.asarray(a, dtype=float) for a in args]
    return np.column_stack([np.ones(len(columns[0])), *columns])


def build_Theta(X):
    X = np.asarray(X, dtype=float)
    x, y = X.T
    return Theta_functions(x, y, x**2, x*y, y**2)