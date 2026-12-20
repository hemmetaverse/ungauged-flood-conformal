# Point accuracy of the predicted median in the evaluation period (1989-1999)

| Base model and evaluation scheme | Basins | Median NSE | Median KGE | Basins with NSE < 0 (%) |
|---|---|---|---|---|
| LSTM, random basin holdout (PUB) | 558 | 0.659 | 0.612 | 4.5 |
| LSTM, regional holdout (all regions) | 558 | 0.573 | 0.535 | 8.5 |
| LSTM, R1 Northeast | 91 | 0.623 | 0.626 | 1.1 |
| LSTM, R2 Southeast | 82 | 0.574 | 0.534 | 2.8 |
| LSTM, R3 Great Lakes–Ohio–Tennessee | 87 | 0.628 | 0.569 | 10.3 |
| LSTM, R4 Mississippi–Missouri | 93 | 0.556 | 0.493 | 11.1 |
| LSTM, R5 South-Central and Southwest | 101 | 0.431 | 0.312 | 10.9 |
| LSTM, R6 Pacific Northwest–California | 104 | 0.555 | 0.566 | 13.1 |
| Boosted trees, random basin holdout (PUB) | 558 | 0.498 | 0.398 | 2.7 |
| Boosted trees, regional holdout (all regions) | 558 | 0.440 | 0.331 | 3.6 |
