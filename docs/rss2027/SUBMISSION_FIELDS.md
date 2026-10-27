# RSS 2027 Stage 1 — prepared submission fields

**Status: ready to transfer; not submitted.** Only the anonymous PDF is the paper
upload. This file contains author information and must not be included in the
blinded manuscript or uploaded as supplementary material.

[Open submission portal](https://openreview.net/group?id=roboticsfoundation.org/RSS/2027/Conference) · [Final PDF](paper.pdf) ·
[Scientific/technical review](SUBMISSION_REVIEW.md)

## Title

Corrective Data Quality and Policy Preservation in Visual Manipulation

## Abstract

Can corrections that preserve manipulation progress teach better visual control than corrections that restart the same task? We study correction content at matched policy-visited states, independently varying frozen-policy preservation during continuation of a world-and-action model. Privileged progress-preserving and reset controllers complete 190/224 and 131/224 unfinished TRAIN interventions; a blinded human audit judges progress preserved in 35/40 versus 23/40 clips. Learning uses their 131 jointly successful pairs, deliberately excluding the extra coverage of the stronger controller. Following development selection, locked confirmation compares six continuation arms at three fitting seeds with one frozen source on 50 fresh initializations and two action-noise seeds. Frozen completion is 82.0%, compared with 75.0% for progress corrections plus preservation and 80.0% for ordinary continuation. The primary difference is -7.0 percentage points, with paired 95% case interval [-15.7,1.3]. Preservation reduces degradation descriptively, but no continuation arm exceeds frozen on average. This controlled negative result separates source-controller success from policy utility: changing corrective behavior on joint-success states, even with output preservation, does not establish better image-only control under the tested recipe. The cause and the benefit of the excluded coverage remain unresolved.

## Author

- Name: Kevork Sulahian
- Affiliation: Independent
- OpenReview ID: `~Kevork_Sulahian1`
- [Profile](https://openreview.net/profile?id=%7EKevork_Sulahian1)
- Order: sole author

Author-confirmed: no other submission/publication; agreement to submit.
The profile URL is user-supplied, not authenticated or independently verified here.

## Suggested keywords

imitation learning; corrective supervision; policy preservation; visual manipulation; negative results

## If an AI-assistance disclosure is requested

AI assistance was used for code development, evidence analysis, manuscript drafting and editing. The author is responsible for the scientific claims and final submission.

## Upload and verify

1. Read the [final PDF](paper.pdf), then sign in with the supplied profile at the
   [RSS portal](https://openreview.net/group?id=roboticsfoundation.org/RSS/2027/Conference).
2. Enter the title, abstract and sole-author profile above. Complete profile
   conflicts and any required portal declarations accurately; those were not
   inferred or answered here.
3. Upload `paper.pdf`. Its SHA-256 is
   `e8ff53f3e8bf620990bb12c1895bc05c6d0cb03ec5f06ea9b74b9717644b5504`.
   Do not upload this file, the repository or a supplementary package at Stage 1.
4. Submit, retain the actual paper ID and receipt, and download the stored PDF to
   check that it matches the uploaded version. Record the portal timestamp and
   any portal-induced file transformation instead of assuming byte equality.

The [official call](https://roboticsconference.org/information/cfp/), checked
2026-10-27, gives a December 4, 2026, 23:59 AoE deadline. This session has no
authenticated OpenReview connector. Public API failures do not establish that
submissions are closed. No new permission is needed; authenticated access and
completion of the actual portal form are the remaining practical steps.
