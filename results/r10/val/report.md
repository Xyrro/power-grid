# Round 10: results/r10/val

360 instances; gap to the tightest bound of the instance's runs; speed-up paired with full@0.1%; 'vs base': paired time ratio against acert:ens5+x:0.05 (geometric mean, 95 % bootstrap interval).

| method | n | gap mean % | max % | served | time s | speed-up geo | proven by LP | vs base |
|---|---|---|---|---|---|---|---|---|
| full@0.1% | 360 | 0.112 | 2.82 | 96.9 % | 25.92 | 1.0× | – | 0.06× [0.05, 0.06] |
| acert:ens5+x:0.05 | 360 | 0.127 | 0.93 | 95.0 % | 3.38 | 17.9× | 207 |  |
| acert:lag0.001+x:0.4 | 360 | 0.127 | 2.51 | 96.7 % | 3.88 | 13.9× | 215 | 0.78× [0.72, 0.83] |
| r10:ens5:0.03:AgnSr | 360 | 0.138 | 0.50 | 96.4 % | 1.71 | 33.5× | 216 | 1.87× [1.77, 1.97] |
| r10:ens5:0.03:Agnr | 360 | 0.128 | 0.50 | 96.1 % | 1.56 | 33.1× | 216 | 1.85× [1.75, 1.95] |
| r10:ens5:0.05:AgnSr | 360 | 0.153 | 0.50 | 95.0 % | 1.83 | 36.3× | 206 | 2.03× [1.92, 2.14] |
| r10:ens5:0.05:Agnr | 360 | 0.138 | 0.50 | 95.0 % | 1.75 | 35.7× | 206 | 1.99× [1.89, 2.09] |
| r10:lag0.0003:0.4:AgnSr | 360 | 0.195 | 0.69 | 96.4 % | 4.29 | 19.6× | 161 | 1.10× [0.97, 1.22] |
| r10:lag0.001:0.4:AgnSr | 360 | 0.153 | 0.69 | 96.1 % | 2.84 | 22.9× | 213 | 1.28× [1.17, 1.39] |
| r10:lag0.001:0.4:Agnr | 360 | 0.135 | 0.50 | 95.8 % | 2.23 | 23.5× | 213 | 1.31× [1.22, 1.43] |
| r10:s0:0.02:AgnSr | 360 | 0.147 | 0.50 | 96.1 % | 1.85 | 33.4× | 217 | 1.86× [1.76, 1.97] |

Choices (the largest geometric-mean speed-up over the full MILP at 0.1 % among the round 10 candidates (learned: the networks' predictions; learning-free: lag / lp); among those within 3 % of it, the lowest mean gap): learned `r10:ens5:0.05:Agnr`, learning-free `r10:lag0.001:0.4:Agnr` -> results/r10/select.json.

Hardware: ['AMD EPYC 7513 32-Core Processor', 'Intel(R) Xeon(R) Gold 6226 CPU @ 2.70GHz'].
