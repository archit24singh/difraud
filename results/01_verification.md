# 01 -- Dataset verification

Grand total observed: 95854 samples, 37282 deceptive, 58572 non-deceptive.
Card claims: 95854 / 37282 / 58572.
Delta: 0 / 0 / 0.

              domain  n_observed  n_card  n_delta  pos_observed  pos_card  pos_delta  neg_observed  neg_card  neg_delta  prevalence  train_obs  val_obs  test_obs  train_card  val_card  test_card  train_frac  val_frac  test_frac  max_strat_dev
            phishing       15272   15272        0          6074      6074          0          9198      9198          0    0.397721      12217     1527      1528     12217.0    1527.0     1528.0         0.8    0.1000     0.1001        0.00021
           fake_news       20456   20456        0          8832      8832          0         11624     11624          0    0.431756      16364     2046      2046     16364.0    2064.0     2064.0         0.8    0.1000     0.1000        0.00031
political_statements       12497   12497        0          8042      8042          0          4455      4455          0    0.643514       9997     1250      1250      9997.0    1250.0     1250.0         0.8    0.1000     0.1000        0.00049
     product_reviews       20971   20971        0         10492     10492          0         10479     10479          0    0.500310      16776     2097      2098     16776.0    2097.0     2098.0         0.8    0.1000     0.1000        0.00017
           job_scams       14295   14295        0           599       599          0         13696     13696          0    0.041903      11436     1429      1430         NaN       NaN        NaN         0.8    0.1000     0.1000        0.00008
                 sms        6574    6574        0          1274      1274          0          5300      5300          0    0.193794       5259      657       658      5259.0     657.0      658.0         0.8    0.0999     0.1001        0.00074
     twitter_rumours        5789    5789        0          1969      1969          0          3820      3820          0    0.340128       4631      579       579      4631.0     579.0      579.0         0.8    0.1000     0.1000        0.00011

## Card-internal arithmetic check

- `fake_news`: card splits sum to 20492, card total is 20456.  <-- INCONSISTENT
- `phishing`: card splits sum to 15272, card total is 15272.
- `political_statements`: card splits sum to 12497, card total is 12497.
- `product_reviews`: card splits sum to 20971, card total is 20971.
- `sms`: card splits sum to 6574, card total is 6574.
- `twitter_rumours`: card splits sum to 5789, card total is 5789.
- `job_scams`: card gives no split sizes.