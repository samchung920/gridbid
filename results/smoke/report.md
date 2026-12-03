# Smoke test: PASS

Run 2026-12-02 21:26, location HB_WEST, battery 100MW_200MWh (100 MW / 200 MWh, RTE 0.865, wear $10/MWh). Total time 108s.

Unit tests: 40 passed in 2.53s

## Invariant failures

- none

## Prices

| period                    |   intervals |   rt_mean |   rt_min |   rt_max |   rt_negative_pct |   dam_mean |   dam_max |   mean_daily_dam_spread |   rt_minus_dam_mean |
|:--------------------------|------------:|----------:|---------:|---------:|------------------:|-----------:|----------:|------------------------:|--------------------:|
| 2024 (dev)                |       35136 |      27.4 |    -31.9 |  4,981.3 |              10.0 |       28.9 |   2,236.5 |                    99.8 |                -1.5 |
| 2025 test (Jan 1 - Dec 4) |       32448 |      32.9 |    -31.2 |  3,699.4 |               7.5 |       34.0 |     911.1 |                    73.7 |                -1.1 |

## 2025 test year (Jan 1 - Dec 4)

| operator                  |   days |   net_profit |     rev_dam |      rev_rt |   wear_cost |   profit_per_kw_year |   cycles_per_day |   curtailed_mwh |   dam_trimmed_hours |   rejected_bids |   operator_errors |   seconds |   pct_of_rt_oracle |   pct_of_two_settlement_oracle |
|:--------------------------|-------:|-------------:|------------:|------------:|------------:|---------------------:|-----------------:|----------------:|--------------------:|----------------:|------------------:|----------:|-------------------:|-------------------------------:|
| idle                      |  338.0 |          0.0 |         0.0 |         0.0 |         0.0 |                  0.0 |              0.0 |             0.0 |                   0 |               0 |                 0 |      17.0 |                0.0 |                            0.0 |
| rule_threshold            |  338.0 |  1,406,021.6 |         0.0 | 1,776,694.5 |   370,673.0 |                 15.2 |              0.5 |       352,607.9 |                   0 |               0 |                 0 |      16.1 |               29.5 |                           13.5 |
| rolling_optimizer_rt_only |  338.0 |  2,813,062.4 |         0.0 | 3,280,350.3 |   467,287.9 |                 30.4 |              0.7 |        36,943.3 |                   0 |               0 |                 0 |      16.7 |               58.9 |                           27.1 |
| rolling_optimizer         |  338.0 |  3,106,122.4 | 3,415,447.7 |   157,962.6 |   467,287.9 |                 33.5 |              0.7 |        36,943.3 |                 193 |               0 |                 0 |      18.2 |               65.1 |                           29.9 |
| oracle_rt_only            |  338.0 |  4,773,406.1 |         0.0 | 5,694,254.5 |   920,848.3 |                 51.5 |              1.4 |             0.0 |                   0 |               0 |                 0 |      17.1 |              100.0 |                           45.9 |
| oracle_two_settlement     |  338.0 | 10,396,415.9 | 2,272,786.0 | 9,044,478.2 |   920,848.3 |                112.3 |              1.4 |             0.0 |                   0 |               0 |                 0 |      17.4 |              217.8 |                          100.0 |

## Magnitude check vs esrpy (Oct 1-7 2025, 100 MW / 100 MWh, no wear cost)

esrpy (node RHESS2_ESS1, 5-minute, RT only): threshold $17,511, optimizer $18,430, perfect foresight $31,540.

| operator                  |   days |   net_profit |   rev_dam |   rev_rt |   wear_cost |   profit_per_kw_year |   cycles_per_day |   curtailed_mwh |   dam_trimmed_hours |   rejected_bids |   operator_errors |   seconds |   pct_of_rt_oracle |   pct_of_two_settlement_oracle |
|:--------------------------|-------:|-------------:|----------:|---------:|------------:|---------------------:|-----------------:|----------------:|--------------------:|----------------:|------------------:|----------:|-------------------:|-------------------------------:|
| idle                      |    7.0 |          0.0 |       0.0 |      0.0 |         0.0 |                  0.0 |              0.0 |             0.0 |                   0 |               0 |                 0 |       0.0 |                0.0 |                            0.0 |
| rule_threshold            |    7.0 |     15,691.0 |       0.0 | 15,691.0 |         0.0 |                  8.2 |              0.8 |         8,189.4 |                   0 |               0 |                 0 |       0.0 |               27.6 |                           15.4 |
| rolling_optimizer_rt_only |    7.0 |     31,601.2 |       0.0 | 31,601.2 |         0.0 |                 16.5 |              1.1 |           501.8 |                   0 |               0 |                 0 |       0.0 |               55.7 |                           30.9 |
| oracle_rt_only            |    7.0 |     56,752.8 |       0.0 | 56,752.8 |         0.0 |                 29.6 |              3.5 |             0.0 |                   0 |               0 |                 0 |       0.1 |              100.0 |                           55.6 |
| oracle_two_settlement     |    7.0 |    102,154.7 |  30,187.3 | 71,967.4 |         0.0 |                 53.3 |              3.4 |             0.0 |                   0 |               0 |                 0 |       0.1 |              180.0 |                          100.0 |

![cumulative profit](cumulative_profit_2025.png)
