# TQC V2.0 — Submission TODO (author-supplied items)

Target venue: **ACM Transactions on Quantum Computing (ACM TQC)** — a journal
(single-blind; author names listed). The manuscript (`v2/paper/manuscript.tex`) is
now in the **acmart** class (`\documentclass[acmsmall]{acmart}`,
`\acmJournal{TQC}`, ACM-Reference-Format bibliography). Free OA applies if the
corresponding author's institution (HKUST / HKUST-GZ) is in **ACM Open** — verify
at `authors.acm.org/open-access` before submitting.

Journal facts (verified 2026-11-11): IF 6.1 (2025/2026), WoS/ESCI Q1,
Scopus Q1, 中科院 3 区 (大类) / 4 区 (小类). Indexed ESCI + Scopus (not SCIE).

## 1. Author block & affiliations  (DONE in acmart format)
- [x] Real author block added in `manuscript.tex` using ACM `\author` /
      `\affiliation` / `\email` / `\authornote{Corresponding author.}`.
  - Yuanyuan Fang¹* — Guangdong Provincial Key Laboratory of Integrated
    Communication, Sensing and Computation for Ubiquitous Internet of Things,
    HKUST (GZ), Guangzhou 511400, China — yfang171@connect.hkust-gz.edu.cn
  - ZHANG Zhenyu² — Foundinals Lab (Meta Strategy Limited), Level 6, Core E,
    Cyberport 3, 100 Cyberport Road, Pok Fu Lam, Hong Kong 999077, China —
    j@metastrategy.ltd
  - Ernest Zheng³ — CAS Cold Atom Technology, Science Park W Ave, Tai Po
    District, Hong Kong 999077, China — ernest@cascoldatom.com
- [ ] Add ORCID if required (optional).
- [x] Confirmed 2026-11-11: HKUST / HKUST-GZ is in **ACM Open** → OA fee **$0** (free).
- [x] Single-blind: keep author names. (No anonymous toggle needed for ACM TQC.)

## 2. Venue & formatting  (DONE for ACM TQC)
- [x] Switched from `article` to `\documentclass[acmsmall]{acmart}`; added
      `\acmJournal{TQC}`, `\acmYear/Volume/Number/Article/Month` placeholders,
      CCS 2012 descriptors, `\keywords`, and `\bibliographystyle{ACM-Reference-Format}`.
- [x] Compile check passed (2026-11-11, Bash restored): `pdflatex → bibtex →
      pdflatex × 2` yields **0 undefined citations / 0 undefined references**;
      `manuscript.pdf` (8 pp) regenerated. Only non-blocking warnings remain
      (acmart image-alt-text hint, fancyhdr headheight).
- [ ] Journal has no hard page limit; current draft ~8 pp. Expand Discussion /
      per-experiment methodology to 10–14 pp for stronger standing if desired
      (numbers unchanged).

## 3. Acknowledgements & funding
- [ ] Add funding statement, compute-credit acknowledgement (Seetacloud GPU used
      for EXP-00..EXP-05), and any dataset-licence notes.

## 4. Reproducibility artifacts
- [ ] Upload the frozen `V1_FREEZE_MANIFEST.sha256` and the `v2/results/*`
      audit CSVs to Zenodo / the ACM artifact review.
- [ ] Confirm the `run_all.sh` instructions in `README.md` reproduce every
      table and figure from scratch.

## 5. Pre-submission checklist
- [x] All numbers traced to `v2/paper/main_results.yaml`; `V2_REPORTING.json`
      `validation_problems` == empty (verified on GPU run).
- [ ] Figures regenerated from frozen results.
- [ ] `full28` vs `raw22` tier always distinguished.
- [x] No V1 log-ratio metric (28.31% / 24.19%) quoted as MdAPE anywhere.
- [x] Cross-source boundary stated as MdALE 0.554 dex (zero-shot raw22).
- [x] Few-shot near-zero (1e-14) labelled as within-corpus determinism, NOT transfer.
