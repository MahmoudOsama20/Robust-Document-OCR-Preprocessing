# Phase E: a trust layer

Goal: know which readings can be trusted. Three parts, in this order: (1) a card-position check
that understands perspective, (2) check digits and field validators, (3) review routing.
Rules are written before the numbers they judge; changes are logged as deviations.

## Part 1: perspective-aware card-position check (rules fixed 2026-12-22, before it was computed)
Phase B's check (`pack_aspect_err > 0.11565`) compares side lengths measured in the photo. A flat
card seen at a steep angle has shortened far sides, so good positions are doubted: 40 of 74 on
MIDV-2019 `distorted`.

1. **Signal, `view_err`.** Could these four corners be a flat card of the template's proportions
   seen by a real phone camera? The homography from the card (true proportions) to the photo is
   H = K [r1 r2 t]. With the principal point at the photo centre and focal length f, the first two
   columns of K^-1 H must have equal length and be perpendicular. `view_err(f)` =
   sqrt(log(|a1|/|a2|)^2 + cos(a1, a2)^2), and `view_err` is its minimum over f from 0.65 to 1.4
   times the photo's long side. The range covers main phone cameras (about 24 to 50 mm equivalent)
   and is set from optics, not from data. No camera data is needed from the photo.
2. **Choosing the rule, on dev, from positions alone:** as Phase B rule 18 (Youden's J, mislocated =
   corner error above 0.10 of the diagonal, cuts halfway between neighbouring values), candidates
   `view_err` alone, or `pack_score` low / `view_err` high. The pair is kept only if it beats
   `view_err` alone by at least 0.02 in J.
3. **Dev requirement.** Dev has almost no steep photos, so no gain is expected there. The new rule
   goes on only if its dev J is no more than 0.05 below the old rule's 0.879.
4. **Confirmation, run once:** MIDV-2019 photos of the 35 **dev** types, never downloaded or used so
   far (steep and low-light clips). The new rule replaces the old one if, on the same located
   photos, (a) it doubts at most 10% of well-located `distorted` cards, and (b) the share of
   mislocated cards it catches is at most 0.10 below the old rule's.
5. **Already-seen sets.** Numbers on the Phase B test split and its MIDV-2019 photos are descriptive
   only: the problem was found there. Final check on fresh documents: MIDV-2020 (Phase G).

### Revision of rule 2 (2026-12-22, before its threshold was computed and before any confirmation photo was downloaded)
Rule 2 gave `view_err > 0.02495` (dev J 0.915, passes rule 3). On the already-seen MIDV-2019
`distorted` photos it still doubts 23 of 74 good cards, so it would very likely fail 4(a). Reason:
dev cards are nearly flat to the camera, and the same few pixels of corner error produce a larger
`view_err` on a steep card. The revision was prompted by those seen photos; its threshold does not
use them:

2b. **Threshold from simulation.** Draw 20,000 cards with dev template proportions, tilt and turn
   uniform in -50..50 degrees, focal length log-uniform over the range of rule 1, and card size from
   dev; move the corners by the error vectors (located minus annotated, relative to the card diagonal)
   of a random well-located dev frame; compute `view_err`. The threshold is the 95th percentile, i.e.
   about 5% of good steep cards are doubted by design. Rules 3 and 4 stay as they are.

**Result of rule 2b (2026-12-22), frozen: doubt the card if `view_err > 0.0556`**
(`scripts/view_threshold.py`; `docprep.route.VIEW_RULE`). Dev J 0.904, so rule 3 is met.
Descriptive counts on photos already seen (`results/phase_e/view_rule_design.json`):

| Set | Wrong cards caught, old -> new | Good cards doubted, old -> new |
|---|---|---|
| dev | 32 -> 33 of 36 | 3 -> 4 of 306 |
| test | 32 -> 38 of 45 | 4 -> 2 of 368 |
| MIDV-2019 `distorted` | 8 -> 7 of 8 | 40 -> 1 of 74 |
| MIDV-2019 `low_light` | 2 -> 3 of 3 | 0 -> 1 of 80 |

These cannot confirm the rule, because the problem was found on some of them. Rule 4 decides:
`scripts/confirm_view_rule.py --confirm-once`, on photos not yet downloaded.
