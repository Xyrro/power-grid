# Round 10: results/r12/hval_local

60 instances; gap to the tightest bound of the instance's runs; speed-up paired with full@0.1%; 'vs base': paired time ratio against r10:lag0.001:0.4:Agnrm (geometric mean, 95 % bootstrap interval).

| method | n | gap mean % | max % | served | time s | speed-up geo | proven by LP | vs base |
|---|---|---|---|---|---|---|---|---|
| full@0.1% | 60 | 0.082 | 0.10 | 96.7 % | 60.36 | 1.0× | – | 0.08× [0.07, 0.10] |
| r10:lag0.001:0.4:Agnrm | 60 | 0.118 | 0.50 | 95.0 % | 4.68 | 11.9× | 13 |  |
| agg:full@0.5%:M | 60 | 0.121 | 0.50 | 96.7 % | 12.02 | 4.9× | – | 0.41× [0.36, 0.48] |
| agg:full@0.5%:MC | 60 | 0.126 | 0.50 | 96.7 % | 10.39 | 5.5× | – | 0.46× [0.40, 0.53] |
| agg:full@0.5%:MeC | 60 | 0.107 | 0.49 | 98.3 % | 9.95 | 5.4× | – | 0.46× [0.39, 0.53] |
| r10:lag0.001:0.4:AgnrmC | 60 | 0.121 | 0.50 | 95.0 % | 4.39 | 12.7× | 13 | 1.06× [1.03, 1.10] |
| r10:lag0.001:0.4:AgnrmeC | 60 | 0.136 | 0.50 | 95.0 % | 4.38 | 12.3× | 13 | 1.03× [0.99, 1.08] |

Choices (the largest geometric-mean speed-up over the full MILP at 0.1 % among the round 10 candidates (learned: the networks' predictions; learning-free: lag / lp); among those within 3 % of it, the lowest mean gap): learned `None`, learning-free `r10:lag0.001:0.4:AgnrmC`, exact `agg:full@0.5%:MeC` -> results/r12/select_hard.json.

Hardware: [''].
