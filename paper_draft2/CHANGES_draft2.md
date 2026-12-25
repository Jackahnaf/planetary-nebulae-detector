# Draft 2: what changed from draft 1 (paper/main.tex is untouched)

Changed because of the new results:
- Abstract: reframed as a mimic-specific classification benchmark with leakage and shortcut controls; added brightness-matched,
  matched-training, compact-object and equal-size results. Trimmed to 241 words (MNRAS limit 250), so the detector/broad-band
  detail moved out of the abstract (still in the body).
- Introduction: only the last paragraph (two sentences: what we add, what the contribution is). Literature review unchanged.
- Sec 2.5 (new): compact-object set. Sec 3.8-3.10 (new): brightness matching and matched training, compact scoring,
  equal-size survey training.
- Sec 2.4 and captions of Table 3 / Fig 1: the locked test set is disclosed as scored twice (original models + six
  brightness-matched retrained models). "Scored once" wording removed everywhere.
- Results 4.7-4.10 (new) with Tables 8-11: matched evaluation, matched training, compact PNe, equal-size transfer.
  One-line pointers added in 4.4 (transfer) and 4.6 (brightness).
- Discussion: transfer paragraph (half of the asymmetry is training size), brightness paragraph (matched results replace
  "would be the most direct test"), one sentence on compact candidates in 5.7.
- Limitations: compact-objects paragraph rewritten, new brightness-matching paragraph, test-set reuse and equal-size
  partitions added to statistical scope. Conclusions: (v) updated, (vi) added.
- Future work: removed the three items now done and the survey-search sentence (no candidate search in the paper).
- Data availability: lists the new scripts. "17 CV mimics" -> "17 CV mimic images" (checked against report Table 5b).
- Layout fix: removed "[tbp]" from all floats (mnras.cls printed it as text in draft 1).

Still open (marked TODO in main.tex):
- training sizes of the equal-size draws (p23_equal_size_draws.csv from Longleaf)
- number of distinct compact objects, and confirmation that the defect screen ran on the compact frames
- bootstrap intervals for the six matched-training test AUCs
- four-seed transfer means (not in report (2).md; need seed_summary.csv); Akras 2019 volume/pages; authors, URL
- Not included on purpose: candidate search and its thresholds.
