"""Independent formulas for verification, not the production analysis pipeline."""
import math
import numpy as np
from scipy.special import gammaincc


def reference_acf(x, nlags):
    values = [float(v) for v in x]
    mean = math.fsum(values)/len(values)
    centered = [v-mean for v in values]
    denominator = math.fsum(v*v for v in centered)
    return np.array([math.fsum(centered[i]*centered[i-k] for i in range(k, len(values)))/denominator
                     for k in range(nlags+1)])


def reference_ljungbox(x, lag):
    a = reference_acf(x, lag)
    n = len(x)
    q = n*(n+2)*math.fsum(float(a[k])**2/(n-k) for k in range(1, lag+1))
    return q, float(gammaincc(lag/2, q/2))


def reference_arch(x, lag, ddof=1):
    """Build lag matrix explicitly and solve least squares without statsmodels."""
    residual = np.asarray(x, float) - np.mean(x)
    squared = residual**2
    y = squared[lag:]
    design = np.column_stack([np.ones(len(y))] + [squared[lag-k:len(squared)-k] for k in range(1, lag+1)])
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    # Explicit multiplication avoids vendor BLAS matmul status-flag warnings;
    # this also keeps the verification distinct from statsmodels' prediction.
    prediction = np.sum(design*coefficients, axis=1)
    rss = np.sum((y-prediction)**2)
    tss = np.sum((y-y.mean())**2)
    r_squared = 1-rss/tss
    lm = (len(y)-ddof)*r_squared
    return float(lm), float(gammaincc(lag/2, lm/2)), len(y)


def reference_holm(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    adjusted = [0.0]*len(values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(values)-rank)*values[index])
        adjusted[index] = min(1.0, running)
    return np.array(adjusted)


def reference_moments(x):
    x = [float(v) for v in x]
    n = len(x)
    mean = math.fsum(x)/n
    m2, m3, m4 = [math.fsum((v-mean)**power for v in x)/n for power in (2, 3, 4)]
    skew = math.sqrt(n*(n-1))/(n-2)*m3/m2**1.5
    excess = (n-1)/((n-2)*(n-3))*((n+1)*(m4/m2**2-3)+6)
    return mean, math.sqrt(n*m2/(n-1)), skew, excess


def reference_pearson(x, y):
    a, b = [float(v) for v in x], [float(v) for v in y]
    ma, mb = math.fsum(a)/len(a), math.fsum(b)/len(b)
    numerator = math.fsum((u-ma)*(v-mb) for u,v in zip(a,b))
    return numerator/math.sqrt(math.fsum((u-ma)**2 for u in a)*math.fsum((v-mb)**2 for v in b))


def reference_ranks(x):
    order = sorted(range(len(x)), key=lambda i: x[i])
    result = np.empty(len(x), float)
    start = 0
    while start < len(x):
        end = start+1
        while end < len(x) and x[order[end]] == x[order[start]]:
            end += 1
        result[order[start:end]] = (start+1+end)/2
        start = end
    return result
