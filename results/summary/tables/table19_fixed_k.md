# Donor-weighted methods with fixed neighbourhood size k (LSTM)

| Scheme and level | Method | Metric | k = 25 | k = 50 | k = 100 | k = 200 | k = all |
|---|---|---|---|---|---|---|---|
| PUB, 90% | DW-CQR | Coverage | 0.912 | 0.895 | 0.881 | 0.877 | 0.890 |
| PUB, 90% | DW-CQR | Coverage Q95+ | 0.832 | 0.809 | 0.797 | 0.796 | 0.810 |
| PUB, 90% | DW-CQR | Relative width | 2.08 | 1.89 | 1.77 | 1.78 | 1.92 |
| PUB, 90% | DW-CQR | Winkler (mean) | 3.39 | 3.30 | 3.27 | 3.28 | 3.32 |
| PUB, 90% | DRC-CQR | Coverage | 0.910 | 0.892 | 0.878 | 0.874 | 0.888 |
| PUB, 90% | DRC-CQR | Coverage Q95+ | 0.793 | 0.771 | 0.758 | 0.756 | 0.777 |
| PUB, 90% | DRC-CQR | Relative width | 1.84 | 1.68 | 1.60 | 1.60 | 1.76 |
| PUB, 90% | DRC-CQR | Winkler (mean) | 3.25 | 3.23 | 3.24 | 3.26 | 3.32 |
| PUB, 98% | DW-CQR | Coverage | unbounded | 0.999 | 0.984 | 0.977 | 0.980 |
| PUB, 98% | DW-CQR | Coverage Q95+ | unbounded | 0.994 | 0.949 | 0.938 | 0.944 |
| PUB, 98% | DW-CQR | Relative width | unbounded | 9.71 | 3.60 | 3.27 | 3.54 |
| PUB, 98% | DW-CQR | Winkler (mean) | unbounded | 23.77 | 5.96 | 5.59 | 5.66 |
| PUB, 98% | DW-CQR | Unbounded basins (%) | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| PUB, 98% | DRC-CQR | Coverage | unbounded | 0.999 | 0.984 | 0.977 | 0.979 |
| PUB, 98% | DRC-CQR | Coverage Q95+ | unbounded | 0.992 | 0.934 | 0.921 | 0.928 |
| PUB, 98% | DRC-CQR | Relative width | unbounded | 7.02 | 3.25 | 2.97 | 3.26 |
| PUB, 98% | DRC-CQR | Winkler (mean) | unbounded | 8.69 | 5.67 | 5.50 | 5.59 |
| PUB, 98% | DRC-CQR | Unbounded basins (%) | 100.0 | 19.9 | 0.0 | 0.0 | 0.0 |
| Regional, 90% | DW-CQR | Coverage | 0.917 | 0.899 | 0.885 | 0.879 | 0.889 |
| Regional, 90% | DW-CQR | Coverage Q95+ | 0.853 | 0.828 | 0.811 | 0.800 | 0.808 |
| Regional, 90% | DW-CQR | Relative width | 2.71 | 2.54 | 2.41 | 2.37 | 2.46 |
| Regional, 90% | DW-CQR | Winkler (mean) | 5.89 | 4.32 | 4.13 | 4.09 | 4.13 |
| Regional, 90% | DW-CQR | Unbounded basins (%) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Regional, 90% | DRC-CQR | Coverage | 0.911 | 0.894 | 0.879 | 0.874 | 0.880 |
| Regional, 90% | DRC-CQR | Coverage Q95+ | 0.800 | 0.773 | 0.755 | 0.740 | 0.755 |
| Regional, 90% | DRC-CQR | Relative width | 2.41 | 2.21 | 2.09 | 2.03 | 2.14 |
| Regional, 90% | DRC-CQR | Winkler (mean) | 4.24 | 4.06 | 4.02 | 4.01 | 4.04 |
| Regional, 90% | DRC-CQR | Unbounded basins (%) | 0.4 | 0.0 | 0.0 | 0.0 | 0.0 |
| Regional, 98% | DW-CQR | Coverage | unbounded | 0.998 | 0.979 | 0.973 | 0.980 |
| Regional, 98% | DW-CQR | Coverage Q95+ | unbounded | 0.995 | 0.950 | 0.936 | 0.945 |
| Regional, 98% | DW-CQR | Relative width | unbounded | 13.96 | 4.66 | 4.28 | 5.17 |
| Regional, 98% | DW-CQR | Winkler (mean) | unbounded | 7232.20 | 12.01 | 7.91 | 8.13 |
| Regional, 98% | DW-CQR | Unbounded basins (%) | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Regional, 98% | DRC-CQR | Coverage | unbounded | 0.999 | 0.978 | 0.971 | 0.976 |
| Regional, 98% | DRC-CQR | Coverage Q95+ | unbounded | 0.994 | 0.933 | 0.911 | 0.923 |
| Regional, 98% | DRC-CQR | Relative width | unbounded | 9.27 | 4.10 | 3.69 | 4.20 |
| Regional, 98% | DRC-CQR | Winkler (mean) | unbounded | 12.77 | 7.82 | 7.31 | 7.53 |
| Regional, 98% | DRC-CQR | Unbounded basins (%) | 100.0 | 34.3 | 0.0 | 0.0 | 0.0 |
