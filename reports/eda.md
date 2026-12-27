# Exploratory analysis

1044 records (math: 395, portuguese: 649), 0 missing values.

## Pass rate by subject

| subject    |   pass_rate |   students |
|:-----------|------------:|-----------:|
| math       |       0.671 |        395 |
| portuguese |       0.846 |        649 |

## Pass rate by past failures

|   failures |   pass_rate |   students |
|-----------:|------------:|-----------:|
|          0 |       0.85  |        861 |
|          1 |       0.517 |        120 |
|          2 |       0.333 |         33 |
|          3 |       0.3   |         30 |

## Pass rate by absences

| absences   |   pass_rate |   students |
|:-----------|------------:|-----------:|
| 0          |       0.766 |        359 |
| 1-4        |       0.84  |        351 |
| 5-9        |       0.779 |        181 |
| 10-19      |       0.698 |        126 |
| 20+        |       0.556 |         27 |

## Correlation with the final mark

|            |      r |
|:-----------|-------:|
| G2         |  0.911 |
| G1         |  0.809 |
| failures   | -0.383 |
| Medu       |  0.201 |
| studytime  |  0.162 |
| Fedu       |  0.16  |
| Dalc       | -0.13  |
| age        | -0.125 |
| Walc       | -0.116 |
| traveltime | -0.103 |
| goout      | -0.098 |
| health     | -0.08  |
| freetime   | -0.065 |
| famrel     |  0.054 |
| absences   | -0.046 |

## Figures

![final_marks](figures/final_marks.png)
![pass_rate_by_mark](figures/pass_rate_by_mark.png)
![correlations](figures/correlations.png)
