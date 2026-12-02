# Round 10: results/r10/x2/xval

120 instances; gap to the tightest bound of the instance's runs; speed-up paired with full@0.1%; 'vs base': paired time ratio against acert:ens5+x:0.05 (geometric mean, 95 % bootstrap interval).

| method | n | gap mean % | max % | served | time s | speed-up geo | proven by LP | vs base |
|---|---|---|---|---|---|---|---|---|
| full@0.1% | 120 | 0.114 | 2.82 | 96.7 % | 21.85 | 1.0× | – | 0.05× [0.04, 0.06] |
| acert:ens5+x:0.05 | 120 | 0.131 | 0.50 | 95.0 % | 2.05 | 20.1× | 70 |  |
| r10:ens5:0.03:AgnR | 120 | 0.123 | 0.50 | 95.0 % | 0.89 | 40.3× | 75 | 2.01× [1.83, 2.21] |
| r10:ens5:0.05:Agn | 120 | 0.135 | 0.50 | 95.0 % | 1.56 | 38.6× | 71 | 1.92× [1.75, 2.10] |
| r10:ens5:0.05:AgnR | 120 | 0.137 | 0.50 | 95.0 % | 1.14 | 41.6× | 71 | 2.07× [1.87, 2.28] |
| r10:ens5:0.05:AgnS | 120 | 0.148 | 0.50 | 95.0 % | 1.57 | 39.5× | 71 | 1.97× [1.78, 2.16] |
| r10:ens5:0.05:AgnSR | 120 | 0.149 | 0.50 | 95.0 % | 1.11 | 43.6× | 71 | 2.17× [1.96, 2.41] |
| r10:ens5:0.05:AgnSr | 120 | 0.147 | 0.50 | 95.0 % | 1.12 | 43.7× | 71 | 2.18× [1.97, 2.41] |
| r10:ens5:0.05:Agnr | 120 | 0.138 | 0.50 | 95.0 % | 1.11 | 41.9× | 71 | 2.09× [1.89, 2.29] |
| r10:ens5:0.05:AxnR | 120 | 0.122 | 0.50 | 95.0 % | 1.11 | 37.9× | 71 | 1.89× [1.69, 2.10] |
| r10:lag0.0003:0.4:AgnR | 120 | 0.147 | 0.50 | 95.0 % | 1.96 | 23.6× | 52 | 1.18× [0.95, 1.42] |
| r10:lag0.001:0.4:AgnR | 120 | 0.158 | 0.50 | 93.3 % | 1.74 | 26.3× | 71 | 1.31× [1.12, 1.53] |
| r10:s0:0.02:AgnR | 120 | 0.126 | 0.50 | 95.0 % | 0.97 | 39.0× | 76 | 1.94× [1.76, 2.15] |

Choices (the largest geometric-mean speed-up over the full MILP at 0.1 % among the round 10 candidates (learned: the networks' predictions; learning-free: lag / lp); among those within 3 % of it, the lowest mean gap): learned `r10:ens5:0.05:AgnSr`, learning-free `r10:lag0.001:0.4:AgnR` -> /private/tmp/claude-501/-Users-xiao-code-power-grid/0b2d3fc8-9f71-4631-9ce1-d8447ff4ebe3/scratchpad/r10/sel_test.json.

Hardware: ['Intel(R) Xeon(R) 6972P'].
