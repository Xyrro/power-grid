# Round 10: results/r12/val_local

360 instances; gap to the tightest bound of the instance's runs; speed-up paired with full@0.1%; 'vs base': paired time ratio against r10:ens5:0.05:Agnrm (geometric mean, 95 % bootstrap interval).

| method | n | gap mean % | max % | served | time s | speed-up geo | proven by LP | vs base |
|---|---|---|---|---|---|---|---|---|
| full@0.1% | 360 | 0.086 | 2.17 | 97.2 % | 25.35 | 1.0× | – | 0.03× [0.02, 0.03] |
| r10:ens5:0.05:Agnrm | 360 | 0.105 | 0.50 | 95.8 % | 0.95 | 38.4× | 206 |  |
| agg:full@0.5%:M | 360 | 0.086 | 0.49 | 96.7 % | 3.84 | 8.9× | – | 0.23× [0.22, 0.25] |
| agg:full@0.5%:MC | 360 | 0.089 | 0.49 | 96.4 % | 2.84 | 9.9× | – | 0.26× [0.24, 0.28] |
| agg:full@0.5%:MeC | 360 | 0.087 | 0.50 | 96.9 % | 2.65 | 10.2× | – | 0.26× [0.24, 0.29] |
| r10:ens5:0.05:AWgnrme | 360 | 0.107 | 0.50 | 96.1 % | 0.92 | 39.9× | 205 | 1.04× [1.01, 1.07] |
| r10:ens5:0.05:AWgnrmeC | 360 | 0.107 | 0.50 | 96.1 % | 0.88 | 40.6× | 204 | 1.06× [1.03, 1.09] |
| r10:ens5:0.05:AWgnrmeCb | 360 | 0.106 | 0.50 | 96.1 % | 0.90 | 40.4× | 204 | 1.05× [1.02, 1.08] |
| r10:ens5:0.05:AgnrmeC | 360 | 0.105 | 0.50 | 95.8 % | 0.84 | 39.7× | 205 | 1.03× [1.01, 1.06] |
| r10:lag0.001:0.4:AWgnrmC | 360 | 0.096 | 0.50 | 97.2 % | 1.05 | 33.5× | 219 | 0.87× [0.81, 0.93] |
| r10:lag0.001:0.4:AWgnrmeC | 360 | 0.096 | 0.49 | 96.9 % | 0.99 | 34.6× | 219 | 0.90× [0.84, 0.96] |
| r10:lag0.001:0.4:Agnrm | 360 | 0.092 | 0.50 | 97.2 % | 1.12 | 32.4× | 219 | 0.84× [0.79, 0.90] |

Choices (the largest geometric-mean speed-up over the full MILP at 0.1 % among the round 10 candidates (learned: the networks' predictions; learning-free: lag / lp); among those within 3 % of it, the lowest mean gap): learned `r10:ens5:0.05:AgnrmeC`, learning-free `r10:lag0.001:0.4:AWgnrmeC`, exact `agg:full@0.5%:MeC` -> results/r12/select.json.

Hardware: [''].
