# Label recovery tables (dev)

Written from the dev label recovery results on 2026-11-09 (midterm snapshot; final numbers are in results_guide.md).

## By tier

```
system group    name  clips  accuracy  ci95_low  ci95_high  chance  invalid
    b1  tier emotion    230       5.7       3.0        8.3     4.3      4.0
    b1  tier   style    600      50.3      43.0       56.5    16.7      1.0
    b2  tier emotion    230       1.3       0.0        3.0     4.3      2.0
    b2  tier   style    600      18.7      16.0       21.7    16.7      0.0
  main  tier emotion    230       6.1       4.3        7.8     4.3      4.0
  main  tier   style    600      49.8      42.0       57.3    16.7      0.0
```

## Style accuracy by label (%, 100 clips each, chance 16.7)

```
system       b1    b2  main
name                       
fast       42.0  27.0  35.0
highpitch  53.0  25.0  51.0
loud       81.0   5.0  83.0
lowpitch   47.0   8.0  60.0
slow       32.0  19.0  29.0
whisper    47.0  28.0  41.0
```

## Confusion, b1 (rows true, columns guessed)

```
           fast  highpitch  invalid  loud  lowpitch  slow  whisper
label                                                             
fast         42          6        0    39         8     1        4
highpitch     4         53        0    42         1     0        0
loud          2         12        0    81         2     2        1
lowpitch      9          1        0    14        47     7       22
slow          8          4        1     3        24    32       28
whisper       9         30        0     1         6     7       47
```

## Confusion, b2 (rows true, columns guessed)

```
           fast  highpitch  loud  lowpitch  slow  whisper
label                                                    
fast         27         15     2         4    20       32
highpitch    15         25     2        12    19       27
loud         18         20     5         3    21       33
lowpitch     24         19     1         8    16       32
slow         18         24     2        10    19       27
whisper      28         14     0        10    20       28
```

## Confusion, main (rows true, columns guessed)

```
           fast  highpitch  loud  lowpitch  slow  whisper
label                                                    
fast         35          7    42         9     0        7
highpitch     4         51    45         0     0        0
loud          1         11    83         3     1        1
lowpitch      9          2    11        60     4       14
slow          8          3     6        30    29       24
whisper       6         31     1        14     7       41
```

Label recovery cost, estimated: $0.28
