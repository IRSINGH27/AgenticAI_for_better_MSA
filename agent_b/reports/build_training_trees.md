# Agent B — training-tree assembly

**Date:** 2026-12-07T12:05:03  
**Source:** Open_Orthobench (davidemms/Open_Orthobench), master (local copy in `agent_b/data/`)  
**Usable families:** 57 | **assembled (pilot):** 57  
**Dataset (folder scan, what the labels use):** 60 families — includes RefOG021, RefOG063, RefOG069 (below the identity filter, assembled earlier, kept so the labelled records stay reproducible)

Filters: min_tips=10, max_tips=200, min_expected_identity=0.1 — the trees keep their **own rates** (no rescaling).

| family | tips | expected identity | sequences | tips w/o seq | seq w/o tip |
|---|---|---|---|---|---|
| RefOG056 | 11 | 0.195 | 11 | 0 | 0 |
| RefOG004 | 12 | 0.557 | 12 | 0 | 0 |
| RefOG042 | 12 | 0.524 | 12 | 0 | 0 |
| RefOG062 | 12 | 0.334 | 12 | 0 | 0 |
| RefOG049 | 13 | 0.343 | 13 | 0 | 0 |
| RefOG038 | 14 | 0.225 | 14 | 0 | 0 |
| RefOG018 | 15 | 0.440 | 15 | 0 | 0 |
| RefOG025 | 15 | 0.457 | 15 | 0 | 0 |
| RefOG032 | 15 | 0.326 | 15 | 0 | 0 |
| RefOG059 | 15 | 0.151 | 15 | 0 | 0 |
| RefOG045 | 16 | 0.381 | 16 | 0 | 0 |
| RefOG052 | 16 | 0.310 | 16 | 0 | 0 |
| RefOG008 | 17 | 0.470 | 17 | 0 | 0 |
| RefOG019 | 17 | 0.954 | 17 | 0 | 0 |
| RefOG029 | 17 | 0.244 | 17 | 0 | 0 |
| RefOG044 | 17 | 0.365 | 17 | 0 | 0 |
| RefOG040 | 18 | 0.492 | 18 | 0 | 0 |
| RefOG067 | 18 | 0.397 | 18 | 0 | 0 |
| RefOG070 | 18 | 0.602 | 18 | 0 | 0 |
| RefOG030 | 19 | 0.402 | 19 | 0 | 0 |
| RefOG050 | 19 | 0.360 | 19 | 0 | 0 |
| RefOG001 | 20 | 0.542 | 20 | 0 | 0 |
| RefOG066 | 20 | 0.152 | 20 | 0 | 0 |
| RefOG039 | 22 | 0.371 | 22 | 0 | 0 |
| RefOG041 | 22 | 0.671 | 22 | 0 | 0 |
| RefOG043 | 22 | 0.503 | 22 | 0 | 0 |
| RefOG027 | 23 | 0.318 | 23 | 0 | 0 |
| RefOG009 | 27 | 0.302 | 27 | 0 | 0 |
| RefOG016 | 27 | 0.407 | 27 | 0 | 0 |
| RefOG051 | 27 | 0.118 | 27 | 0 | 0 |
| RefOG055 | 27 | 0.253 | 27 | 0 | 0 |
| RefOG028 | 28 | 0.210 | 28 | 0 | 0 |
| RefOG020 | 29 | 0.231 | 29 | 0 | 0 |
| RefOG033 | 32 | 0.297 | 32 | 0 | 0 |
| RefOG017 | 33 | 0.391 | 33 | 0 | 0 |
| RefOG034 | 34 | 0.375 | 34 | 0 | 0 |
| RefOG015 | 35 | 0.107 | 35 | 0 | 0 |
| RefOG037 | 36 | 0.369 | 36 | 0 | 0 |
| RefOG005 | 37 | 0.345 | 37 | 0 | 0 |
| RefOG046 | 37 | 0.651 | 37 | 0 | 0 |
| RefOG031 | 38 | 0.190 | 38 | 0 | 0 |
| RefOG068 | 41 | 0.219 | 41 | 0 | 0 |
| RefOG022 | 42 | 0.136 | 42 | 0 | 0 |
| RefOG014 | 45 | 0.161 | 45 | 0 | 0 |
| RefOG035 | 45 | 0.369 | 45 | 0 | 0 |
| RefOG047 | 45 | 0.316 | 45 | 0 | 0 |
| RefOG048 | 45 | 0.779 | 45 | 0 | 0 |
| RefOG012 | 49 | 0.387 | 49 | 0 | 0 |
| RefOG026 | 50 | 0.373 | 50 | 0 | 0 |
| RefOG003 | 52 | 0.218 | 52 | 0 | 0 |
| RefOG006 | 52 | 0.631 | 52 | 0 | 0 |
| RefOG036 | 53 | 0.363 | 53 | 0 | 0 |
| RefOG058 | 53 | 0.130 | 53 | 0 | 0 |
| RefOG007 | 60 | 0.147 | 60 | 0 | 0 |
| RefOG024 | 61 | 0.257 | 61 | 0 | 0 |
| RefOG060 | 69 | 0.306 | 69 | 0 | 0 |
| RefOG023 | 73 | 0.221 | 0 | 73 | 0 |

## Excluded families

- **RefOG002**: expected identity 0.068 < 0.1
- **RefOG010**: 2 tips
- **RefOG011**: expected identity 0.041 < 0.1
- **RefOG013**: expected identity 0.005 < 0.1
- **RefOG021**: expected identity 0.075 < 0.1
- **RefOG053**: expected identity 0.080 < 0.1
- **RefOG054**: expected identity 0.059 < 0.1
- **RefOG057**: expected identity 0.093 < 0.1
- **RefOG061**: expected identity 0.083 < 0.1
- **RefOG063**: expected identity 0.016 < 0.1
- **RefOG064**: expected identity 0.006 < 0.1
- **RefOG065**: expected identity 0.058 < 0.1
- **RefOG069**: expected identity 0.016 < 0.1
