"""Independent step-refinement audit for Table 1."""
import csv
from pathlib import Path
import math

def derivative(x, y):
    return x*(.1-.02*y), y*(.01*x-.1)

def invariant(x, y):
    return .01*(x-10)-.1*math.log(x/10)+.02*(y-5)-.1*math.log(y/5)

def audit(h, method):
    x, y = 40., 9.
    initial = invariant(x,y)
    drift = 0.
    for _ in range(round(200/h)):
        a, b = derivative(x,y)
        if method == "RK4":
            c, d = derivative(x+h*a/2,y+h*b/2)
            e, f = derivative(x+h*c/2,y+h*d/2)
            g, j = derivative(x+h*e,y+h*f)
            a, b = (a+2*c+2*e+g)/6, (b+2*d+2*f+j)/6
        x, y = x+h*a, y+h*b
        drift = max(drift, abs(invariant(x,y)-initial))
    return x, y, drift

with Path(__file__).with_name("solver.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["method","step","final_prey","final_predator","max_drift"])
    for h in [.1,.05,.025,.0125]:
        for method in ["Euler","RK4"]:
            writer.writerow([method,h,*audit(h,method)])

