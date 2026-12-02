# Round 10: results/r11/val

360 instances; gap to the tightest bound of the instance's runs; speed-up paired with full@0.1%; 'vs base': paired time ratio against r10:ens5:0.05:Agnr (geometric mean, 95 % bootstrap interval).

| method | n | gap mean % | max % | served | time s | speed-up geo | proven by LP | vs base |
|---|---|---|---|---|---|---|---|---|
| full@0.1% | 360 | 0.129 | 5.09 | 96.4 % | 32.15 | 1.0× | – | 0.03× [0.03, 0.03] |
| r10:ens5:0.05:Agnr | 360 | 0.130 | 0.67 | 94.7 % | 2.16 | 34.6× | 206 |  |
| acert:ens5+x:0.05 | 360 | 0.118 | 0.83 | 95.0 % | 4.56 | 16.8× | 207 | 0.49× [0.46, 0.51] |
| agg:full@0.5% | 360 | 0.109 | 0.76 | 96.9 % | 9.90 | 5.1× | – | 0.15× [0.13, 0.16] |
| agg:full@0.5%:K | 360 | 0.100 | 0.50 | 96.7 % | 5.94 | 7.8× | – | 0.22× [0.21, 0.24] |
| agg:full@0.5%:M | 360 | 0.097 | 0.49 | 96.7 % | 5.76 | 7.8× | – | 0.23× [0.21, 0.25] |
| r10:ens5:0.03:Agnrk | 360 | 0.118 | 0.50 | 96.4 % | 1.46 | 37.9× | 212 | 1.09× [1.05, 1.15] |
| r10:ens5:0.05:AgnrK | 360 | 0.124 | 0.50 | 95.6 % | 1.49 | 37.9× | 206 | 1.09× [1.06, 1.13] |
| r10:ens5:0.05:AgnrM | 360 | 0.124 | 0.50 | 95.3 % | 1.42 | 38.2× | 206 | 1.10× [1.07, 1.14] |
| r10:ens5:0.05:Agnrk | 360 | 0.122 | 0.50 | 96.1 % | 1.48 | 39.5× | 206 | 1.14× [1.11, 1.18] |
| r10:ens5:0.05:Agnrm | 360 | 0.121 | 0.50 | 95.8 % | 1.35 | 39.7× | 206 | 1.15× [1.11, 1.19] |
| r10:lag0.001:0.4:Agnr | 360 | 0.126 | 0.80 | 95.6 % | 2.85 | 22.6× | 215 | 0.65× [0.60, 0.70] |
| r10:lag0.001:0.4:AgnrK | 360 | 0.119 | 0.50 | 96.4 % | 2.03 | 24.9× | 215 | 0.72× [0.66, 0.78] |
| r10:lag0.001:0.4:AgnrM | 360 | 0.122 | 0.50 | 96.1 % | 2.09 | 24.8× | 215 | 0.72× [0.66, 0.77] |
| r10:lag0.001:0.4:Agnrk | 360 | 0.112 | 0.50 | 96.9 % | 1.79 | 29.4× | 219 | 0.85× [0.79, 0.92] |
| r10:lag0.001:0.4:Agnrm | 360 | 0.110 | 0.50 | 96.7 % | 1.82 | 28.7× | 218 | 0.83× [0.77, 0.89] |

Choices (the largest geometric-mean speed-up over the full MILP at 0.1 % among the round 10 candidates (learned: the networks' predictions; learning-free: lag / lp); among those within 3 % of it, the lowest mean gap): learned `r10:ens5:0.05:Agnrm`, learning-free `r10:lag0.001:0.4:Agnrm`, exact `agg:full@0.5%:M` -> results/r11/select.json.

Hardware: ['Intel(R) Xeon(R) Gold 6226 CPU @ 2.70GHz'].
