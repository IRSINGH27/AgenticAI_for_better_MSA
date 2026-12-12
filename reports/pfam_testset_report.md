# Pfam test set — the full pipeline on 100 real families

Every family runs the whole chain: **probe → metrics → the LLM (`--policy bali`: llama3 decides with the learned policy and the RAG context injected) → align with the chosen tool → ESM-2 conservation analysis → Agent B's trim decision → IQ-TREE tree**.

## 1. Outcome

| | |
|---|---|
| families run | **100** |
| completed | **100** (100%) |
| timed out / failed | 0 |
| LLM fallbacks to the learned policy | **170** |
| wall time per family (median) | **656 s** |
| wall time (min / max) | 334 s / 71426 s |
| pipeline iterations per family (median) | 2.0 |
| Agent B: trimmed / kept as is | 0 / 100 |
| ESM conservation correlation (median) | -0.012 |

**What the LLM decided** (its last action per family):

| action | families |
|---|---|
| `change_tool` | 84 |
| `accept` | 16 |

**Tool switches** (the LLM changing the aligner):

| tool | families |
|---|---|
| `muscle` | 84 |

## 2. Per family

| family | seqs | status | wall s | iters | gap | identity | tool | Agent B | tree | ESM r |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PF00218 | 50 | ok | 811 | 5 | 0.2055 | 0.3895 | muscle | none | ok | 0.1442 |
| PF00904 | 50 | ok | 552 | 4 | 0.3538 | 0.612 | muscle | none | ok | 0.1485 |
| PF00965 | 50 | ok | 674 | 2 | 0.6299 | 0.2547 | muscle | none | ok | -0.0547 |
| PF01101 | 50 | ok | 740 | 5 | 0.5655 | 0.4149 | muscle | none | ok | 0.0576 |
| PF01172 | 50 | ok | 782 | 5 | 0.3118 | 0.325 | muscle | none | ok | -0.0019 |
| PF01630 | 50 | ok | 805 | 5 | 0.3479 | 0.376 | muscle | none | ok | -0.0426 |
| PF01732 | 50 | ok | 749 | 5 | 0.7172 | 0.2213 | muscle | none | ok | -0.1108 |
| PF02681 | 50 | ok | 739 | 5 | 0.4769 | 0.3954 | muscle | none | ok | 0.0956 |
| PF02759 | 50 | ok | 658 | 2 | 0.709 | 0.2133 | muscle | none | ok | 0.3441 |
| PF03073 | 50 | ok | 3093 | 2 | 0.3614 | 0.294 | muscle | none | ok | -0.2923 |
| PF03116 | 50 | ok | 692 | 2 | 0.3709 | 0.3445 | muscle | none | ok | -0.0298 |
| PF03443 | 50 | ok | 3103 | 2 | 0.489 | 0.3291 | muscle | none | ok | 0.1126 |
| PF03687 | 50 | ok | 676 | 2 | 0.5782 | 0.2657 | muscle | none | ok | -0.1616 |
| PF03722 | 50 | ok | 659 | 2 | 0.2606 | 0.2836 | muscle | none | ok | -0.1877 |
| PF03831 | 50 | ok | 334 | 1 | 0.1562 | 0.5241 | - | none | ok | -0.2419 |
| PF03999 | 50 | ok | 727 | 2 | 0.6704 | 0.233 | muscle | none | ok | -0.0564 |
| PF04043 | 50 | ok | 659 | 2 | 0.3231 | 0.198 | muscle | none | ok | 0.156 |
| PF04054 | 50 | ok | 695 | 2 | 0.4062 | 0.3025 | muscle | none | ok | -0.172 |
| PF04384 | 50 | ok | 338 | 1 | 0.1019 | 0.4743 | - | none | ok | -0.0121 |
| PF04959 | 50 | ok | 673 | 2 | 0.7026 | 0.2684 | muscle | none | ok | -0.0179 |
| PF05611 | 41 | ok | 335 | 1 | 0.3192 | 0.524 | - | none | ok | 0.0858 |
| PF06338 | 50 | ok | 660 | 2 | 0.2363 | 0.2172 | muscle | none | ok | 0.0451 |
| PF06527 | 50 | ok | 656 | 2 | 0.4855 | 0.1946 | muscle | none | ok | 0.2511 |
| PF06668 | 50 | ok | 664 | 2 | 0.3652 | 0.2888 | muscle | none | ok | -0.1194 |
| PF06703 | 50 | ok | 656 | 2 | 0.425 | 0.2567 | muscle | none | ok | 0.0592 |
| PF07054 | 50 | ok | 640 | 2 | 0.4709 | 0.6242 | muscle | none | ok | -0.1612 |
| PF07962 | 50 | ok | 644 | 2 | 0.2872 | 0.3409 | muscle | none | ok | 0.2014 |
| PF08276 | 50 | ok | 647 | 2 | 0.3817 | 0.3508 | muscle | none | ok | -0.0599 |
| PF08674 | 50 | ok | 334 | 1 | 0.1541 | 0.5037 | - | none | ok | -0.0086 |
| PF08887 | 50 | ok | 651 | 2 | 0.2402 | 0.2425 | muscle | none | ok | -0.1108 |
| PF09012 | 50 | ok | 644 | 2 | 0.3925 | 0.2596 | muscle | none | ok | -0.1474 |
| PF09068 | 50 | ok | 71353 | 2 | 0.4874 | 0.2889 | muscle | none | ok | -0.0771 |
| PF09110 | 50 | ok | 71347 | 2 | 0.4894 | 0.399 | muscle | none | ok | 0.1006 |
| PF09240 | 50 | ok | 652 | 2 | 0.3547 | 0.2694 | muscle | none | ok | -0.2647 |
| PF09424 | 50 | ok | 657 | 2 | 0.2057 | 0.3514 | muscle | none | ok | 0.0872 |
| PF09635 | 50 | ok | 655 | 2 | 0.3177 | 0.3533 | muscle | none | ok | -0.0089 |
| PF09641 | 40 | ok | 657 | 2 | 0.128 | 0.3453 | muscle | none | ok | 0.1109 |
| PF10102 | 50 | ok | 650 | 2 | 0.4268 | 0.2847 | muscle | none | ok | 0.3682 |
| PF10105 | 50 | ok | 664 | 2 | 0.4862 | 0.3105 | muscle | none | ok | 0.5559 |
| PF10901 | 50 | ok | 652 | 2 | 0.6419 | 0.2927 | muscle | none | ok | -0.1418 |
| PF11002 | 50 | ok | 336 | 1 | 0.021 | 0.5571 | - | none | ok | 0.0214 |
| PF11127 | 50 | ok | 648 | 2 | 0.2965 | 0.243 | muscle | none | ok | -0.2713 |
| PF11320 | 50 | ok | 655 | 2 | 0.1492 | 0.3611 | muscle | none | ok | -0.0316 |
| PF11453 | 50 | ok | 681 | 2 | 0.1417 | 0.4063 | muscle | none | ok | 0.068 |
| PF11456 | 50 | ok | 651 | 2 | 0.1186 | 0.2233 | muscle | none | ok | 0.4426 |
| PF11465 | 50 | ok | 654 | 2 | 0.3295 | 0.245 | muscle | none | ok | 0.1118 |
| PF11929 | 50 | ok | 646 | 2 | 0.483 | 0.4488 | muscle | none | ok | -0.0223 |
| PF12068 | 50 | ok | 664 | 2 | 0.7301 | 0.2772 | muscle | none | ok | 0.1808 |
| PF13790 | 50 | ok | 337 | 1 | 0.1745 | 0.4882 | - | none | ok | 0.1359 |
| PF13918 | 50 | ok | 679 | 2 | 0.4467 | 0.3569 | muscle | none | ok | -0.0617 |
| PF14057 | 50 | ok | 382 | 1 | 0.0295 | 0.7237 | - | none | ok | -0.1231 |
| PF14457 | 50 | ok | 660 | 2 | 0.272 | 0.2372 | muscle | none | ok | -0.0019 |
| PF14599 | 50 | ok | 644 | 2 | 0.2724 | 0.4246 | muscle | none | ok | -0.125 |
| PF14691 | 50 | ok | 655 | 2 | 0.2233 | 0.3579 | muscle | none | ok | -0.191 |
| PF14805 | 50 | ok | 339 | 1 | 0.2221 | 0.4717 | - | none | ok | -0.1156 |
| PF14993 | 50 | ok | 341 | 1 | 0.0556 | 0.6059 | - | none | ok | 0.1116 |
| PF15292 | 50 | ok | 3088 | 2 | 0.2572 | 0.4374 | muscle | none | ok | -0.0881 |
| PF15322 | 50 | ok | 372 | 1 | 0.3793 | 0.5334 | - | none | ok | 0.1248 |
| PF15340 | 50 | ok | 3085 | 2 | 0.4614 | 0.4766 | muscle | none | ok | 0.0383 |
| PF15346 | 50 | ok | 654 | 2 | 0.4448 | 0.3676 | muscle | none | ok | 0.1364 |
| PF16977 | 50 | ok | 669 | 2 | 0.5305 | 0.327 | muscle | none | ok | -0.1254 |
| PF17119 | 50 | ok | 10665 | 2 | 0.5877 | 0.3617 | muscle | none | ok | 0.0967 |
| PF17147 | 50 | ok | 10657 | 2 | 0.2279 | 0.2705 | muscle | none | ok | -0.1295 |
| PF18427 | 50 | ok | 354 | 1 | 0.2082 | 0.4879 | - | none | ok | -0.1227 |
| PF18606 | 50 | ok | 338 | 1 | 0.2124 | 0.5355 | - | none | ok | -0.1444 |
| PF18865 | 47 | ok | 650 | 2 | 0.3502 | 0.3087 | muscle | none | ok | -0.0601 |
| PF18972 | 50 | ok | 651 | 2 | 0.4253 | 0.3479 | muscle | none | ok | -0.0486 |
| PF20802 | 50 | ok | 648 | 2 | 0.8276 | 0.2461 | muscle | none | ok | -0.4711 |
| PF22174 | 46 | ok | 338 | 1 | 0.2206 | 0.4757 | - | none | ok | 0.1872 |
| PF22302 | 50 | ok | 648 | 2 | 0.3048 | 0.2586 | muscle | none | ok | -0.0627 |
| PF22783 | 50 | ok | 652 | 2 | 0.4459 | 0.2404 | muscle | none | ok | 0.0742 |
| PF22802 | 50 | ok | 648 | 2 | 0.4516 | 0.4092 | muscle | none | ok | 0.3918 |
| PF23069 | 50 | ok | 656 | 2 | 0.637 | 0.2348 | muscle | none | ok | -0.0122 |
| PF23254 | 50 | ok | 648 | 2 | 0.044 | 0.3455 | muscle | none | ok | 0.4165 |
| PF23410 | 50 | ok | 71426 | 2 | 0.6607 | 0.2116 | muscle | none | ok | 0.034 |
| PF24235 | 50 | ok | 71386 | 2 | 0.2949 | 0.4336 | muscle | none | ok | -0.0119 |
| PF24726 | 50 | ok | 649 | 2 | 0.4416 | 0.3326 | muscle | none | ok | -0.1524 |
| PF24781 | 50 | ok | 342 | 1 | 0.1772 | 0.4783 | - | none | ok | 0.109 |
| PF25210 | 50 | ok | 681 | 2 | 0.6102 | 0.269 | muscle | none | ok | -0.014 |
| PF25276 | 50 | ok | 658 | 2 | 0.5146 | 0.3244 | muscle | none | ok | -0.2579 |
| PF25471 | 50 | ok | 646 | 2 | 0.0831 | 0.4467 | muscle | none | ok | 0.0248 |
| PF25916 | 50 | ok | 657 | 2 | 0.4299 | 0.4233 | muscle | none | ok | 0.1472 |
| PF26308 | 50 | ok | 661 | 2 | 0.2532 | 0.2486 | muscle | none | ok | -0.0735 |
| PF26619 | 50 | ok | 352 | 1 | 0.1232 | 0.522 | - | none | ok | 0.0471 |
| PF26647 | 50 | ok | 644 | 2 | 0.3373 | 0.3137 | muscle | none | ok | 0.1551 |
| PF26795 | 49 | ok | 647 | 2 | 0.126 | 0.3401 | muscle | none | ok | -0.1318 |
| PF26894 | 50 | ok | 649 | 2 | 0.5543 | 0.2755 | muscle | none | ok | -0.1905 |
| PF27266 | 50 | ok | 659 | 2 | 0.4732 | 0.312 | muscle | none | ok | -0.0147 |
| PF27376 | 50 | ok | 664 | 2 | 0.6012 | 0.2496 | muscle | none | ok | -0.0565 |
| PF27980 | 50 | ok | 649 | 2 | 0.5401 | 0.3251 | muscle | none | ok | 0.0554 |
| PF28433 | 50 | ok | 732 | 2 | 0.5327 | 0.2648 | muscle | none | ok | 0.0159 |
| PF28672 | 50 | ok | 341 | 1 | 0.0863 | 0.4535 | - | none | ok | 0.1021 |
| PF28937 | 50 | ok | 665 | 2 | 0.456 | 0.1914 | muscle | none | ok | 0.0238 |
| PF28978 | 50 | ok | 647 | 2 | 0.2825 | 0.3446 | muscle | none | ok | 0.1823 |
| PF29121 | 50 | ok | 650 | 2 | 0.285 | 0.2579 | muscle | none | ok | -0.0079 |
| PF29671 | 46 | ok | 723 | 2 | 0.6948 | 0.2419 | muscle | none | ok | -0.0701 |
| PF30036 | 50 | ok | 672 | 2 | 0.2578 | 0.3473 | muscle | none | ok | -0.1499 |
| PF30130 | 50 | ok | 673 | 2 | 0.7091 | 0.3033 | muscle | none | ok | -0.1599 |
| PF30401 | 50 | ok | 656 | 2 | 0.0567 | 0.3701 | muscle | none | ok | -0.0322 |
| PF30911 | 50 | ok | 647 | 2 | 0.1942 | 0.3894 | muscle | none | ok | 0.0919 |

## 3. Does the learned policy transfer to Pfam?

The policy was tuned on BAliBASE (SP/TC ground truth). Here the same pipeline runs on real Pfam families with **no reference at all**, so the only comparison available is against the `mafft --auto` baseline on the same cases.

| | pipeline (LLM + learned policy) | `mafft --auto` baseline |
|---|---|---|
| gap fraction (mean) | 0.3679 | 0.3209 |
| identity (mean) | 0.3518 | 0.3554 |
| alignment length (mean) | 268 | 233 |

- gap fraction lower than the baseline: **4/100** families; identical: 22; worse: 74
- mean Δ gap (pipeline − baseline): **+0.0470**
- mean Δ identity: **-0.0036**

## 3b. Who actually decided?

| | families |
|---|---|
| the LLM's answer was the final one | **7** |
| the learned-policy fallback closed the loop | **93** |
| families with at least one LLM timeout | **93** / 100 |

On this box llama3 is split 50/50 CPU/GPU (4 GB VRAM), so the prefill of the ~3.6k-token prompt costs 60-75 s on the CPU half, and under contention the SECOND call exceeds the 300 s timeout. The LLM therefore usually had one effective say per family (iteration 1: "switch to MUSCLE") and the learned policy closed the loop. **The numbers below measure that combination, not a free-running LLM.**

## 4. Reading

- The families are short-peptide families (median length 114 aa), so the alignments and trees are small - this exercises the plumbing, not the phylogenetic difficulty.
- On families whose gap fraction stays above 0.15 the LLM keeps asking for a tool switch (the aligners cannot move the metric) until the convergence override ends the loop: that is where the wall time goes.
- Agent B answers `none` for (almost) every family, as expected from the tree-supervised analysis: without a generating tree there is no evidence for trimming.
