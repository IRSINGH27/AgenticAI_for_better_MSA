# Agent B — tree-free proxy validation

**Question:** can a signal that needs NO generating tree predict the
tree-based trim outcome?  If yes, Agent B could decide on new MSAs
(which have no tree) instead of abstaining.

Rows with proxies: 954 (train 702, dev 252)  
Candidates: bmge_default, trimal_gappyout, trimal_automated1 (the ESM grid is excluded: it removes ~0 % of the columns and is neutral).

## The verdict metric

`d_recovery` = split-recovery(trimmed) − split-recovery(none), measured against the GENERATING tree (offline only).
A rule that picks nothing scores 0.0; the per-case oracle (which needs the tree) is the ceiling.

## The oracle on dev: 0.035358 [0.021194, 0.054275]

## A. Unsupervised objectives (no training at all)

| objective | dev d_recovery | 95 % CI | trim rate | picks |
|---|---|---|---|---|
| `max_self_consistency` | -0.003816 | [-0.014238, 0.008129] | 1.0 | bmge_default:23, trimal_automated1:5, trimal_gappyout:56 |
| `max_support_retention` | -0.001269 | [-0.013539, 0.01235] | 1.0 | bmge_default:9, trimal_automated1:4, trimal_gappyout:71 |
| `min_seed_spread` | -0.032081 | [-0.06587, -0.000472] | 1.0 | bmge_default:46, trimal_automated1:6, trimal_gappyout:32 |
| `max_lnl_under_baseline` | -0.043676 | [-0.080431, -0.005607] | 1.0 | bmge_default:14, trimal_automated1:61, trimal_gappyout:9 |
| `min_rcv_delta` | -0.012597 | [-0.029919, 0.006352] | 1.0 | bmge_default:14, trimal_automated1:16, trimal_gappyout:54 |

## B. Supervised models (fitted offline on tree labels, tree-free at inference)

| model | features | dev d_recovery | 95 % CI | AUC vs label | trim rate | picks |
|---|---|---|---|---|---|---|
| `baseline_observables` | 13 | -0.018228 | [-0.0401, 0.003125] | 0.6039 | 1.0 | bmge_default:6, trimal_automated1:69, trimal_gappyout:177 |
| `proxy_augmented` | 20 | -0.009236 | [-0.024205, 0.005533] | 0.6883 | 1.0 | bmge_default:24, trimal_automated1:60, trimal_gappyout:168 |

## VERDICT

**NO-GO** - **no tree-free signal beats "do not trim"**: every rule has a NEGATIVE dev d_recovery, while the per-case oracle (+0.0354 [0.021194, 0.054275]) shows the headroom is real.

The proxies do carry *some* signal (the proxy-augmented model reaches AUC 0.6883 against the shipped model's 0.6039), but not enough to make a trim pay for itself.

**Consequence:** trimming is learnable only with TREE supervision.  A new MSA has no generating tree, so the runtime answer stays `none` - by design, not by accident.

## Pre-registered bar

- **GO**: dev d_recovery > 0 with the CI not entirely < 0, AND (AUC ≥ 0.70 OR ≥ 50 % of the oracle headroom) → a tree-free online trimmer exists.
- **NO-GO**: dev d_recovery < 0 → trimming is not learnable without tree supervision; runtime abstains by design.
- **INCONCLUSIVE**: anything else → report with the MDD.
