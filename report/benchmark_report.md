# Отчёт бенчмарка регистрации КТ → МРТ (ТЕМА №11)

Сгенерировано: 2026-11-02 13:34:07
Уровни: easy, medium, hard; пар на уровень: 20; размер: 128³; методов: 10.

## 1. Сводка по всем парам (ALL)

| method | n | time_med | tre_med | tre_p90 | success_rate | ncc_mean | feature_rate | gain_per_s | E_adj |
|---|---|---|---|---|---|---|---|---|---|
| none | 60 | 0.005 | 7.249 | 14.779 | 0.033 | 0.159 | — | — | 0.000 |
| feature | 60 | 2.416 | 5.920 | 14.450 | 0.050 | 0.170 | 0.317 | 0.551 | 0.000 |
| intensity_mi | 60 | 2.176 | 1.113 | 3.455 | 0.783 | 0.118 | — | 2.826 | 0.316 |
| intensity_mi_fast | 60 | 0.642 | 1.183 | 4.735 | 0.717 | 0.152 | — | 9.511 | 0.625 |
| intensity_ncc | 60 | 1.414 | 4.096 | 15.892 | 0.117 | 0.550 | — | 2.237 | 0.000 |
| hybrid_mi | 60 | 4.586 | 1.113 | 4.541 | 0.767 | 0.129 | 0.317 | 1.339 | 0.166 |
| hybrid_mi_fast | 60 | 3.103 | 1.179 | 3.978 | 0.733 | 0.161 | 0.317 | 1.959 | 0.226 |
| hybrid_mi_gated | 60 | 4.606 | 1.113 | 4.535 | 0.767 | 0.125 | 0.183 | 1.333 | 0.167 |
| hybrid_ncc | 60 | 3.871 | 4.096 | 15.393 | 0.100 | 0.550 | 0.317 | 0.816 | 0.000 |
| hybrid_bspline | 60 | 7.565 | 1.111 | 2.398 | 0.883 | 0.159 | 0.317 | 0.812 | 0.104 |

## 2. По уровням

| level | method | n | time_med | tre_med | success_rate | E_adj |
|---|---|---|---|---|---|---|
| easy | none | 20 | 0.005 | 2.705 | 0.100 | 0.000 |
| easy | feature | 20 | 2.418 | 3.076 | 0.150 | 0.000 |
| easy | intensity_mi | 20 | 2.001 | 0.419 | 0.950 | 0.445 |
| easy | intensity_mi_fast | 20 | 0.580 | 0.462 | 1.000 | 0.929 |
| easy | intensity_ncc | 20 | 1.404 | 3.079 | 0.200 | 0.000 |
| easy | hybrid_mi | 20 | 4.511 | 0.401 | 0.950 | 0.228 |
| easy | hybrid_mi_fast | 20 | 2.997 | 0.489 | 1.000 | 0.313 |
| easy | hybrid_mi_gated | 20 | 4.461 | 0.418 | 0.950 | 0.229 |
| easy | hybrid_ncc | 20 | 3.823 | 3.096 | 0.150 | 0.000 |
| easy | hybrid_bspline | 20 | 7.433 | 0.697 | 0.950 | 0.138 |
| medium | none | 20 | 0.005 | 7.249 | 0.000 | 0.000 |
| medium | feature | 20 | 2.407 | 7.042 | 0.000 | 0.000 |
| medium | intensity_mi | 20 | 2.071 | 1.027 | 0.950 | 0.503 |
| medium | intensity_mi_fast | 20 | 0.709 | 1.084 | 0.900 | 0.946 |
| medium | intensity_ncc | 20 | 1.414 | 4.115 | 0.150 | 0.000 |
| medium | hybrid_mi | 20 | 4.501 | 1.036 | 0.950 | 0.270 |
| medium | hybrid_mi_fast | 20 | 3.121 | 1.079 | 0.950 | 0.363 |
| medium | hybrid_mi_gated | 20 | 4.496 | 1.029 | 0.950 | 0.270 |
| medium | hybrid_ncc | 20 | 3.858 | 4.115 | 0.150 | 0.000 |
| medium | hybrid_bspline | 20 | 7.486 | 0.973 | 1.000 | 0.173 |
| hard | none | 20 | 0.005 | 14.324 | 0.000 | 0.000 |
| hard | feature | 20 | 2.436 | 11.871 | 0.000 | 0.000 |
| hard | intensity_mi | 20 | 3.228 | 2.278 | 0.450 | 0.000 |
| hard | intensity_mi_fast | 20 | 0.857 | 3.142 | 0.250 | 0.000 |
| hard | intensity_ncc | 20 | 1.491 | 7.370 | 0.000 | 0.000 |
| hard | hybrid_mi | 20 | 5.776 | 2.395 | 0.400 | 0.000 |
| hard | hybrid_mi_fast | 20 | 3.299 | 2.936 | 0.250 | 0.000 |
| hard | hybrid_mi_gated | 20 | 5.803 | 2.390 | 0.400 | 0.000 |
| hard | hybrid_ncc | 20 | 3.906 | 6.660 | 0.000 | 0.000 |
| hard | hybrid_bspline | 20 | 9.057 | 1.775 | 0.700 | 0.000 |

## 3. Эффективность

E — гармоническое среднее точности и скорости относительно лучших надёжных методов уровня; E_adj = E·(1 − pen). Ненадёжный на уровне: E = 0.

| level | method | reliable | acc | spd | E | pen | E_adj |
|---|---|---|---|---|---|---|---|
| easy | none | False | — | — | 0.000 | 0.000 | 0.000 |
| easy | feature | False | — | — | 0.000 | 0.000 | 0.000 |
| easy | intensity_mi | True | 0.957 | 0.290 | 0.445 | 0.000 | 0.445 |
| easy | intensity_mi_fast | True | 0.867 | 1.000 | 0.929 | 0.000 | 0.929 |
| easy | intensity_ncc | False | — | — | 0.000 | 0.000 | 0.000 |
| easy | hybrid_mi | True | 1.000 | 0.129 | 0.228 | 0.000 | 0.228 |
| easy | hybrid_mi_fast | True | 0.820 | 0.194 | 0.313 | 0.000 | 0.313 |
| easy | hybrid_mi_gated | True | 0.958 | 0.130 | 0.229 | 0.000 | 0.229 |
| easy | hybrid_ncc | False | — | — | 0.000 | 0.000 | 0.000 |
| easy | hybrid_bspline | True | 0.576 | 0.078 | 0.138 | 0.000 | 0.138 |
| medium | none | False | — | — | 0.000 | 0.000 | 0.000 |
| medium | feature | False | — | — | 0.000 | 0.000 | 0.000 |
| medium | intensity_mi | True | 0.948 | 0.343 | 0.503 | 0.000 | 0.503 |
| medium | intensity_mi_fast | True | 0.898 | 1.000 | 0.946 | 0.000 | 0.946 |
| medium | intensity_ncc | False | — | — | 0.000 | 0.000 | 0.000 |
| medium | hybrid_mi | True | 0.939 | 0.158 | 0.270 | 0.000 | 0.270 |
| medium | hybrid_mi_fast | True | 0.902 | 0.227 | 0.363 | 0.000 | 0.363 |
| medium | hybrid_mi_gated | True | 0.946 | 0.158 | 0.270 | 0.000 | 0.270 |
| medium | hybrid_ncc | False | — | — | 0.000 | 0.000 | 0.000 |
| medium | hybrid_bspline | True | 1.000 | 0.095 | 0.173 | 0.000 | 0.173 |
| hard | none | False | — | — | 0.000 | 0.000 | 0.000 |
| hard | feature | False | — | — | 0.000 | 0.000 | 0.000 |
| hard | intensity_mi | False | — | — | 0.000 | 0.000 | 0.000 |
| hard | intensity_mi_fast | False | — | — | 0.000 | 0.000 | 0.000 |
| hard | intensity_ncc | False | — | — | 0.000 | 0.000 | 0.000 |
| hard | hybrid_mi | False | — | — | 0.000 | 0.000 | 0.000 |
| hard | hybrid_mi_fast | False | — | — | 0.000 | 0.000 | 0.000 |
| hard | hybrid_mi_gated | False | — | — | 0.000 | 0.000 | 0.000 |
| hard | hybrid_ncc | False | — | — | 0.000 | 0.000 | 0.000 |
| hard | hybrid_bspline | False | — | — | 0.000 | 0.000 | 0.000 |

## 4. Ранжирование

| scope | category | rank | method | value |
|---|---|---|---|---|
| easy | скорость (time_med, с) | 1 | intensity_mi_fast | 0.580 |
| easy | скорость (time_med, с) | 2 | intensity_mi | 2.001 |
| easy | скорость (time_med, с) | 3 | hybrid_mi_fast | 2.997 |
| easy | скорость (time_med, с) | 4 | hybrid_mi_gated | 4.461 |
| easy | скорость (time_med, с) | 5 | hybrid_mi | 4.511 |
| easy | точность (tre_med, вокс.) | 1 | hybrid_mi | 0.401 |
| easy | точность (tre_med, вокс.) | 2 | hybrid_mi_gated | 0.418 |
| easy | точность (tre_med, вокс.) | 3 | intensity_mi | 0.419 |
| easy | точность (tre_med, вокс.) | 4 | intensity_mi_fast | 0.462 |
| easy | точность (tre_med, вокс.) | 5 | hybrid_mi_fast | 0.489 |
| easy | E_adj | 1 | intensity_mi_fast | 0.929 |
| easy | E_adj | 2 | intensity_mi | 0.445 |
| easy | E_adj | 3 | hybrid_mi_fast | 0.313 |
| easy | E_adj | 4 | hybrid_mi_gated | 0.229 |
| easy | E_adj | 5 | hybrid_mi | 0.228 |
| medium | скорость (time_med, с) | 1 | intensity_mi_fast | 0.709 |
| medium | скорость (time_med, с) | 2 | intensity_mi | 2.071 |
| medium | скорость (time_med, с) | 3 | hybrid_mi_fast | 3.121 |
| medium | скорость (time_med, с) | 4 | hybrid_mi_gated | 4.496 |
| medium | скорость (time_med, с) | 5 | hybrid_mi | 4.501 |
| medium | точность (tre_med, вокс.) | 1 | hybrid_bspline | 0.973 |
| medium | точность (tre_med, вокс.) | 2 | intensity_mi | 1.027 |
| medium | точность (tre_med, вокс.) | 3 | hybrid_mi_gated | 1.029 |
| medium | точность (tre_med, вокс.) | 4 | hybrid_mi | 1.036 |
| medium | точность (tre_med, вокс.) | 5 | hybrid_mi_fast | 1.079 |
| medium | E_adj | 1 | intensity_mi_fast | 0.946 |
| medium | E_adj | 2 | intensity_mi | 0.503 |
| medium | E_adj | 3 | hybrid_mi_fast | 0.363 |
| medium | E_adj | 4 | hybrid_mi_gated | 0.270 |
| medium | E_adj | 5 | hybrid_mi | 0.270 |
| ALL | точность (tre_med, вокс.) | 1 | hybrid_bspline | 1.111 |
| ALL | точность (tre_med, вокс.) | 2 | hybrid_mi_gated | 1.113 |
| ALL | точность (tre_med, вокс.) | 3 | hybrid_mi | 1.113 |
| ALL | точность (tre_med, вокс.) | 4 | intensity_mi | 1.113 |
| ALL | точность (tre_med, вокс.) | 5 | hybrid_mi_fast | 1.179 |
| ALL | E_adj (среднее по уровням) | 1 | intensity_mi_fast | 0.625 |
| ALL | E_adj (среднее по уровням) | 2 | intensity_mi | 0.316 |
| ALL | E_adj (среднее по уровням) | 3 | hybrid_mi_fast | 0.226 |
| ALL | E_adj (среднее по уровням) | 4 | hybrid_mi_gated | 0.167 |
| ALL | E_adj (среднее по уровням) | 5 | hybrid_mi | 0.166 |
| ALL | выигрыш TRE на доп. секунду | 1 | intensity_mi_fast | 9.511 |
| ALL | выигрыш TRE на доп. секунду | 2 | intensity_mi | 2.826 |
| ALL | выигрыш TRE на доп. секунду | 3 | intensity_ncc | 2.237 |
| ALL | выигрыш TRE на доп. секунду | 4 | hybrid_mi_fast | 1.959 |
| ALL | выигрыш TRE на доп. секунду | 5 | hybrid_mi | 1.339 |

## 5. Парные тесты (Wilcoxon, поправка Холма)

| scope | ref | method | n | median_delta | p | p_holm |
|---|---|---|---|---|---|---|
| easy | none | feature | 20 | 0.000 | 0.050 | 0.072 |
| easy | none | hybrid_bspline | 20 | -1.943 | 0.001 | 0.005 |
| easy | none | hybrid_mi | 20 | -2.296 | 0.001 | 0.005 |
| easy | none | hybrid_mi_fast | 20 | -2.239 | 0.000 | 0.000 |
| easy | none | hybrid_mi_gated | 20 | -2.258 | 0.001 | 0.005 |
| easy | none | hybrid_ncc | 20 | 0.479 | 0.024 | 0.072 |
| easy | none | intensity_mi | 20 | -2.256 | 0.001 | 0.005 |
| easy | none | intensity_mi_fast | 20 | -2.169 | 0.000 | 0.000 |
| easy | none | intensity_ncc | 20 | 0.444 | 0.033 | 0.072 |
| easy | intensity_mi | feature | 20 | 2.486 | 0.001 | 0.004 |
| easy | intensity_mi | hybrid_bspline | 20 | 0.215 | 0.000 | 0.003 |
| easy | intensity_mi | hybrid_mi | 20 | 0.000 | 0.546 | 0.698 |
| easy | intensity_mi | hybrid_mi_fast | 20 | 0.047 | 0.006 | 0.022 |
| easy | intensity_mi | hybrid_mi_gated | 20 | -0.000 | 0.349 | 0.698 |
| easy | intensity_mi | hybrid_ncc | 20 | 2.549 | 0.000 | 0.002 |
| easy | intensity_mi | intensity_mi_fast | 20 | 0.046 | 0.006 | 0.022 |
| easy | intensity_mi | intensity_ncc | 20 | 2.539 | 0.000 | 0.003 |
| easy | intensity_mi | none | 20 | 2.256 | 0.001 | 0.004 |
| medium | none | feature | 20 | 0.000 | 0.225 | 0.675 |
| medium | none | hybrid_bspline | 20 | -6.134 | 0.000 | 0.000 |
| medium | none | hybrid_mi | 20 | -5.934 | 0.000 | 0.000 |
| medium | none | hybrid_mi_fast | 20 | -5.860 | 0.000 | 0.000 |
| medium | none | hybrid_mi_gated | 20 | -5.934 | 0.000 | 0.000 |
| medium | none | hybrid_ncc | 20 | -2.611 | 0.231 | 0.675 |
| medium | none | intensity_mi | 20 | -5.941 | 0.000 | 0.000 |
| medium | none | intensity_mi_fast | 20 | -5.825 | 0.000 | 0.000 |
| medium | none | intensity_ncc | 20 | -2.655 | 0.231 | 0.675 |
| medium | intensity_mi | feature | 20 | 6.085 | 0.000 | 0.000 |
| medium | intensity_mi | hybrid_bspline | 20 | -0.001 | 0.430 | 0.861 |
| medium | intensity_mi | hybrid_mi | 20 | -0.000 | 0.869 | 0.869 |
| medium | intensity_mi | hybrid_mi_fast | 20 | 0.039 | 0.133 | 0.531 |
| medium | intensity_mi | hybrid_mi_gated | 20 | -0.000 | 0.261 | 0.783 |
| medium | intensity_mi | hybrid_ncc | 20 | 2.788 | 0.000 | 0.000 |
| medium | intensity_mi | intensity_mi_fast | 20 | 0.053 | 0.008 | 0.042 |
| medium | intensity_mi | intensity_ncc | 20 | 2.788 | 0.000 | 0.000 |
| medium | intensity_mi | none | 20 | 5.941 | 0.000 | 0.000 |
| hard | none | feature | 20 | 0.000 | 0.028 | 0.028 |
| hard | none | hybrid_bspline | 20 | -10.825 | 0.000 | 0.000 |
| hard | none | hybrid_mi | 20 | -9.600 | 0.000 | 0.000 |
| hard | none | hybrid_mi_fast | 20 | -9.639 | 0.000 | 0.000 |
| hard | none | hybrid_mi_gated | 20 | -9.603 | 0.000 | 0.000 |
| hard | none | hybrid_ncc | 20 | -7.537 | 0.001 | 0.003 |
| hard | none | intensity_mi | 20 | -10.546 | 0.000 | 0.000 |
| hard | none | intensity_mi_fast | 20 | -9.630 | 0.000 | 0.000 |
| hard | none | intensity_ncc | 20 | -6.446 | 0.001 | 0.003 |
| hard | intensity_mi | feature | 20 | 9.217 | 0.000 | 0.000 |
| hard | intensity_mi | hybrid_bspline | 20 | -0.304 | 0.000 | 0.002 |
| hard | intensity_mi | hybrid_mi | 20 | 0.000 | 0.571 | 0.571 |
| hard | intensity_mi | hybrid_mi_fast | 20 | 0.130 | 0.083 | 0.191 |
| hard | intensity_mi | hybrid_mi_gated | 20 | 0.000 | 0.064 | 0.191 |
| hard | intensity_mi | hybrid_ncc | 20 | 3.249 | 0.000 | 0.000 |
| hard | intensity_mi | intensity_mi_fast | 20 | 0.352 | 0.005 | 0.019 |
| hard | intensity_mi | intensity_ncc | 20 | 4.228 | 0.000 | 0.000 |
| hard | intensity_mi | none | 20 | 10.546 | 0.000 | 0.000 |
| ALL | none | feature | 60 | 0.000 | 0.184 | 0.184 |
| ALL | none | hybrid_bspline | 60 | -6.134 | 0.000 | 0.000 |
| ALL | none | hybrid_mi | 60 | -5.934 | 0.000 | 0.000 |
| ALL | none | hybrid_mi_fast | 60 | -5.860 | 0.000 | 0.000 |
| ALL | none | hybrid_mi_gated | 60 | -5.934 | 0.000 | 0.000 |
| ALL | none | hybrid_ncc | 60 | -1.824 | 0.036 | 0.097 |
| ALL | none | intensity_mi | 60 | -5.941 | 0.000 | 0.000 |
| ALL | none | intensity_mi_fast | 60 | -5.596 | 0.000 | 0.000 |
| ALL | none | intensity_ncc | 60 | -2.052 | 0.032 | 0.097 |
| ALL | intensity_mi | feature | 60 | 4.855 | 0.000 | 0.000 |
| ALL | intensity_mi | hybrid_bspline | 60 | -0.014 | 0.178 | 0.534 |
| ALL | intensity_mi | hybrid_mi | 60 | 0.000 | 0.405 | 0.811 |
| ALL | intensity_mi | hybrid_mi_fast | 60 | 0.056 | 0.001 | 0.005 |
| ALL | intensity_mi | hybrid_mi_gated | 60 | 0.000 | 0.740 | 0.811 |
| ALL | intensity_mi | hybrid_ncc | 60 | 2.621 | 0.000 | 0.000 |
| ALL | intensity_mi | intensity_mi_fast | 60 | 0.081 | 0.000 | 0.000 |
| ALL | intensity_mi | intensity_ncc | 60 | 2.672 | 0.000 | 0.000 |
| ALL | intensity_mi | none | 60 | 5.941 | 0.000 | 0.000 |

## 6. Эффект feature-шага на гибрид

Δ = TRE(hybrid) − TRE(intensity) на той же паре. `applied` — feature-трансформация принята.

| hybrid | base | scope | applied | n | applied_rate | median_d_tre | helped | hurt | median_d_time |
|---|---|---|---|---|---|---|---|---|---|
| hybrid_mi | intensity_mi | easy | True | 8 | 0.400 | 0.003 | 0 | 0 | 2.583 |
| hybrid_mi | intensity_mi | easy | False | 12 | 0.400 | 0.000 | 0 | 0 | 2.353 |
| hybrid_mi | intensity_mi | medium | True | 5 | 0.250 | 0.015 | 0 | 0 | 2.530 |
| hybrid_mi | intensity_mi | medium | False | 15 | 0.250 | -0.000 | 0 | 0 | 2.399 |
| hybrid_mi | intensity_mi | hard | True | 6 | 0.300 | 0.002 | 1 | 2 | 2.139 |
| hybrid_mi | intensity_mi | hard | False | 14 | 0.300 | 0.000 | 0 | 1 | 2.369 |
| hybrid_mi | intensity_mi | ALL | True | 19 | 0.317 | 0.004 | 1 | 2 | 2.579 |
| hybrid_mi | intensity_mi | ALL | False | 41 | 0.317 | 0.000 | 0 | 1 | 2.384 |
| hybrid_mi_fast | intensity_mi_fast | easy | True | 8 | 0.400 | 0.005 | 0 | 0 | 2.492 |
| hybrid_mi_fast | intensity_mi_fast | easy | False | 12 | 0.400 | -0.000 | 0 | 0 | 2.373 |
| hybrid_mi_fast | intensity_mi_fast | medium | True | 5 | 0.250 | -0.027 | 1 | 0 | 2.653 |
| hybrid_mi_fast | intensity_mi_fast | medium | False | 15 | 0.250 | 0.000 | 0 | 0 | 2.361 |
| hybrid_mi_fast | intensity_mi_fast | hard | True | 6 | 0.300 | -0.828 | 4 | 1 | 2.427 |
| hybrid_mi_fast | intensity_mi_fast | hard | False | 14 | 0.300 | 0.000 | 0 | 0 | 2.387 |
| hybrid_mi_fast | intensity_mi_fast | ALL | True | 19 | 0.317 | -0.005 | 5 | 1 | 2.512 |
| hybrid_mi_fast | intensity_mi_fast | ALL | False | 41 | 0.317 | -0.000 | 0 | 0 | 2.378 |
| hybrid_mi_gated | intensity_mi | easy | True | 1 | 0.050 | -0.006 | 0 | 0 | 2.605 |
| hybrid_mi_gated | intensity_mi | easy | False | 19 | 0.050 | -0.000 | 0 | 0 | 2.406 |
| hybrid_mi_gated | intensity_mi | medium | True | 4 | 0.200 | -0.002 | 0 | 0 | 1.932 |
| hybrid_mi_gated | intensity_mi | medium | False | 16 | 0.200 | -0.000 | 0 | 0 | 2.420 |
| hybrid_mi_gated | intensity_mi | hard | True | 6 | 0.300 | 0.180 | 1 | 2 | 3.867 |
| hybrid_mi_gated | intensity_mi | hard | False | 14 | 0.300 | 0.000 | 0 | 1 | 2.414 |
| hybrid_mi_gated | intensity_mi | ALL | True | 11 | 0.183 | 0.015 | 1 | 2 | 2.605 |
| hybrid_mi_gated | intensity_mi | ALL | False | 49 | 0.183 | -0.000 | 0 | 1 | 2.411 |
| hybrid_ncc | intensity_ncc | easy | True | 8 | 0.400 | 0.039 | 1 | 2 | 2.510 |
| hybrid_ncc | intensity_ncc | easy | False | 12 | 0.400 | 0.000 | 0 | 0 | 2.376 |
| hybrid_ncc | intensity_ncc | medium | True | 5 | 0.250 | 0.280 | 0 | 2 | 2.480 |
| hybrid_ncc | intensity_ncc | medium | False | 15 | 0.250 | 0.000 | 0 | 0 | 2.396 |
| hybrid_ncc | intensity_ncc | hard | True | 6 | 0.300 | -0.873 | 3 | 1 | 2.529 |
| hybrid_ncc | intensity_ncc | hard | False | 14 | 0.300 | 0.000 | 0 | 0 | 2.416 |
| hybrid_ncc | intensity_ncc | ALL | True | 19 | 0.317 | 0.066 | 4 | 5 | 2.520 |
| hybrid_ncc | intensity_ncc | ALL | False | 41 | 0.317 | 0.000 | 0 | 0 | 2.398 |

## 7. По регионам

| method | region | n | tre_med | success_rate | time_med |
|---|---|---|---|---|---|
| feature | arm | 9 | 7.424 | 0.000 | 2.314 |
| feature | brain | 9 | 5.585 | 0.000 | 2.367 |
| feature | head | 9 | 5.222 | 0.000 | 2.601 |
| feature | leg | 9 | 8.120 | 0.000 | 2.415 |
| feature | pelvis | 12 | 6.599 | 0.083 | 2.374 |
| feature | thorax | 12 | 6.433 | 0.167 | 2.443 |
| hybrid_bspline | arm | 9 | 1.536 | 0.667 | 7.201 |
| hybrid_bspline | brain | 9 | 1.213 | 0.889 | 8.399 |
| hybrid_bspline | head | 9 | 1.315 | 0.889 | 8.366 |
| hybrid_bspline | leg | 9 | 1.194 | 0.778 | 7.276 |
| hybrid_bspline | pelvis | 12 | 0.863 | 1.000 | 7.486 |
| hybrid_bspline | thorax | 12 | 0.827 | 1.000 | 7.448 |
| hybrid_mi | arm | 9 | 1.367 | 0.556 | 4.221 |
| hybrid_mi | brain | 9 | 1.031 | 0.778 | 4.693 |
| hybrid_mi | head | 9 | 1.905 | 0.556 | 5.237 |
| hybrid_mi | leg | 9 | 1.240 | 0.778 | 4.281 |
| hybrid_mi | pelvis | 12 | 0.920 | 0.917 | 4.527 |
| hybrid_mi | thorax | 12 | 0.844 | 0.917 | 4.468 |
| hybrid_mi_fast | arm | 9 | 1.217 | 0.667 | 2.897 |
| hybrid_mi_fast | brain | 9 | 1.144 | 0.667 | 3.402 |
| hybrid_mi_fast | head | 9 | 1.671 | 0.556 | 3.432 |
| hybrid_mi_fast | leg | 9 | 1.332 | 0.778 | 2.973 |
| hybrid_mi_fast | pelvis | 12 | 0.916 | 0.833 | 3.172 |
| hybrid_mi_fast | thorax | 12 | 0.918 | 0.833 | 3.066 |
| hybrid_mi_gated | arm | 9 | 1.367 | 0.556 | 4.224 |
| hybrid_mi_gated | brain | 9 | 1.018 | 0.778 | 5.327 |
| hybrid_mi_gated | head | 9 | 1.905 | 0.556 | 5.312 |
| hybrid_mi_gated | leg | 9 | 1.240 | 0.778 | 4.331 |
| hybrid_mi_gated | pelvis | 12 | 0.920 | 0.917 | 4.547 |
| hybrid_mi_gated | thorax | 12 | 0.844 | 0.917 | 4.461 |
| hybrid_ncc | arm | 9 | 2.441 | 0.333 | 3.638 |
| hybrid_ncc | brain | 9 | 5.666 | 0.000 | 3.857 |
| hybrid_ncc | head | 9 | 5.836 | 0.000 | 4.059 |
| hybrid_ncc | leg | 9 | 4.104 | 0.000 | 3.729 |
| hybrid_ncc | pelvis | 12 | 15.306 | 0.000 | 3.821 |
| hybrid_ncc | thorax | 12 | 2.603 | 0.250 | 3.906 |
| intensity_mi | arm | 9 | 1.367 | 0.556 | 1.891 |
| intensity_mi | brain | 9 | 1.002 | 0.889 | 3.168 |
| intensity_mi | head | 9 | 1.923 | 0.556 | 2.706 |
| intensity_mi | leg | 9 | 1.240 | 0.778 | 1.936 |
| intensity_mi | pelvis | 12 | 0.920 | 0.917 | 2.133 |
| intensity_mi | thorax | 12 | 0.844 | 0.917 | 2.012 |
| intensity_mi_fast | arm | 9 | 1.217 | 0.667 | 0.595 |
| intensity_mi_fast | brain | 9 | 1.153 | 0.667 | 0.770 |
| intensity_mi_fast | head | 9 | 2.728 | 0.444 | 0.746 |
| intensity_mi_fast | leg | 9 | 1.332 | 0.778 | 0.583 |
| intensity_mi_fast | pelvis | 12 | 0.923 | 0.833 | 0.817 |
| intensity_mi_fast | thorax | 12 | 0.918 | 0.833 | 0.611 |
| intensity_ncc | arm | 9 | 2.441 | 0.333 | 1.311 |
| intensity_ncc | brain | 9 | 4.885 | 0.000 | 1.391 |
| intensity_ncc | head | 9 | 5.556 | 0.000 | 1.476 |
| intensity_ncc | leg | 9 | 4.104 | 0.000 | 1.327 |
| intensity_ncc | pelvis | 12 | 16.281 | 0.000 | 1.436 |
| intensity_ncc | thorax | 12 | 2.487 | 0.333 | 1.481 |
| none | arm | 9 | 7.424 | 0.000 | 0.005 |
| none | brain | 9 | 6.828 | 0.000 | 0.004 |
| none | head | 9 | 7.414 | 0.000 | 0.005 |
| none | leg | 9 | 8.120 | 0.000 | 0.005 |
| none | pelvis | 12 | 6.599 | 0.083 | 0.005 |
| none | thorax | 12 | 6.433 | 0.083 | 0.005 |

## 8. Пайплайны

| pipeline | steps | overrides | in_run |
|---|---|---|---|
| none | — | — | True |
| feature | feature | — | True |
| intensity_mi | intensity_mi | — | True |
| intensity_mi_fast | intensity_mi | sampling=0.05; shrink=(4, 2); smooth=(2.0, 1.0); mi_bins=32 | True |
| intensity_ncc | intensity_ncc | — | True |
| hybrid_mi | feature → intensity_mi | — | True |
| hybrid_mi_fast | feature → intensity_mi | sampling=0.05; shrink=(4, 2); smooth=(2.0, 1.0); mi_bins=32 | True |
| hybrid_mi_gated | feature_gated → intensity_mi | — | True |
| hybrid_ncc | feature → intensity_ncc | — | True |
| hybrid_bspline | feature → intensity_mi → bspline_mi | — | True |

## 9. Санити-проверка

| method | level | tre_identity | t_identity_s | tre_shift | t_shift_s | ncc_shift | det_maxdiff | status | notes |
|---|---|---|---|---|---|---|---|---|---|
| none | medium | 0 | 0.024 | 5.385 | 0.006 | 0.8204 | 0 | baseline |  |
| feature | medium | 3.299e-14 | 2.639 | 0.03292 | 2.552 | 1 | 0 | OK |  |
| intensity_mi | medium | 0.01304 | 2.946 | 0.003537 | 3.631 | 1 | 0.0009921 | OK | недетерм. |
| intensity_mi_fast | medium | 0.02215 | 0.637 | 0.02348 | 0.629 | 1 | 3.638e-12 | OK |  |
| intensity_ncc | medium | 0 | 0.826 | 0.04787 | 0.829 | 1 | 0 | OK |  |
| hybrid_mi | medium | 0.004533 | 6.302 | 0.005024 | 6.52 | 1 | 2.384e-07 | OK |  |
| hybrid_mi_fast | medium | 0.02215 | 3.442 | 0.02341 | 3.336 | 1 | 1.819e-12 | OK |  |
| hybrid_mi_gated | medium | 0.00362 | 7.112 | 0.005025 | 6.417 | 1 | 1.311e-06 | OK | недетерм. |
| hybrid_ncc | medium | 3.299e-14 | 3.288 | 0.0208 | 3.294 | 1 | 0 | OK |  |
| hybrid_bspline | medium | 0.03039 | 10.81 | 0.03121 | 9.749 | 0.9999 | 0.002971 | OK | недетерм. |

## 10. Выводы (черновик)

- Наибольшая точность на всём наборе: `hybrid_bspline` — медиана TRE 1.11 вокс., успешность 88%.
- Уровень `easy`: точнее всех `hybrid_mi` (TRE 0.40), быстрее всех надёжных `intensity_mi_fast` (0.58 с).
- Уровень `medium`: точнее всех `hybrid_bspline` (TRE 0.97), быстрее всех надёжных `intensity_mi_fast` (0.71 с).
- Уровень `hard`: ни один метод не достигает надёжности 80% при пороге 2 вокс.
- Feature-шаг в `hybrid_mi` применён (19 пар): медиана ΔTRE +0.00 вокс.; улучшил 1, ухудшил 2.
- Feature-шаг в `hybrid_mi_fast` применён (19 пар): медиана ΔTRE -0.01 вокс.; улучшил 5, ухудшил 1.
- Feature-шаг в `hybrid_mi_gated` применён (11 пар): медиана ΔTRE +0.02 вокс.; улучшил 1, ухудшил 2.
- Feature-шаг в `hybrid_ncc` применён (19 пар): медиана ΔTRE +0.07 вокс.; улучшил 4, ухудшил 5.
- Причины расхождений (например, проигрыш NCC на КТ–МРТ) требуют отдельной проверки; этот черновик их не доказывает.

## 11. Ограничения

- Синтетические данные: геометрия и контраст смоделированы, не равны клиническим.
- Размер 128³ (бенчмарк); результаты не переносятся напрямую на 256/512.
- Feature-based — 3D-аналог SIFT/ORB (blob_log + градиентный дескриптор), не оригинальный SIFT.
- Время измерено однократно на пару, на одной машине; разброс времени не оценён.
- BSpline: TRE считается через обратное преобразование (неподвижная точка), возможно смещение.
- E и E_adj — авторская конструкция; ненадёжный на уровне метод получает E = 0.
- Порог успеха SUCCESS_TOL = 2 вокс. и MIN_SUCCESS_RATE = 0.8 произвольны.
- Ограничение step_max_s может обрывать оптимизатор; такие случаи помечены time_limit в *_stop.
- Гейт feature-шага по MI — эвристика; сравнивается с негейтованным вариантом.
- Лендмарки в meta предполагаются в порядке ZYX (N, 3).
