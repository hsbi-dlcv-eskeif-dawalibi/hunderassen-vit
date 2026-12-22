# Submissions of milestones 1 and 2

| Milestone | Submission | Outline |
|---|---|---|
| Station 1 "Adaptation" | PDF, at most 6 pages, CVPR template + git link (tag `ms1`) | [MS1.md](MS1.md) |
| Station 2 "Compression" | PDF, at most 6 pages, CVPR template + git link (tag `ms2`) | [MS2.md](MS2.md) |

**Procedure**
1. Run the trainings (`make station1`) and analyse them (`make why`, `make explain`).
2. Transfer numbers from `results/ms1/REPORT.md` and `results/summary.md` into the outline.
3. Write the paper in the CVPR template (LaTeX): template in [`paper/ms1/`](../../paper/ms1) (CVPR2026-v1,
   sections according to slide 16, tables and figures are included automatically from `results/`; the paper is
   written in German), build with `make paper`. The outline specifies sections, figures and key statements.
4. Tick the checklist at the end of the outline, tag the submitted state: `make tag MS=ms1`, then
   `git push origin ms1`. Evidence for all requirements: [`docs/REQUIREMENTS.md`](../REQUIREMENTS.md).

**Source rule:** every adopted idea, figure or formula gets a reference (module rule).

**Structure of the paper** (slide 16): abstract (100-150 words), introduction (½-¾ page, concrete
contributions), related work (¾-1 page, at least 5 scientific references), method (1-1½),
results (1-1½), discussion (1-1½). References and appendix do not count towards the 6 pages. The source code
must be documented; models and images do not belong in the repo.
