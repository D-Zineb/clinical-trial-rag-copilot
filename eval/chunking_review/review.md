# Exclusion chunk boundary review: 10 local trial records

Source: `eval/pipeline_runs/20261116T070337Z/datasets/oncology_trials.json`. These are stored registry excerpts, not a live registry refresh. Purposive formatting sample, not random or representative. This tests boundary preservation, not retrieval accuracy. Each clear top-level item is shown separately to expose boundaries; a production version could group short items. No token-size policy is tested. Trial headers/metadata would accompany each child chunk; omitted below to avoid repetition.

## 1. NCT03940703

A Study of Tepotinib Plus Osimertinib in Osimertinib Relapsed MET Amplified NSCLC (INSIGHT 2)

[Registry record](https://clinicaltrials.gov/study/NCT03940703)

Current: 1 exclusion chunk(s). Preview: 8. Split at top-level items; retain continuation text and indented sublists.

### Original exclusion text

```text
* Spinal cord compression or brain metastasis unless asymptomatic, stable or not requiring steroids for at least 2 weeks prior to start of study intervention
* Any unresolved toxicity Grade 2 or more according to National cancer institute common terminology criteria for adverse events( NCI-CTCAE) version 5, from previous anticancer therapy with the exception of alopecia
* Inadequate hematological, liver and renal function
* Impaired cardiac function
* History of interstitial lung disease(ILD) or interstitial pneumonitis including radiation pneumonitis that required steroid treatment
* Hypertension uncontrolled by standard therapies (not stabilized to \< 150/90 millimeter of mercury (mmHg)
* Contraindication to the administration of osimertinib
* Other protocol defined exclusion criteria could apply.
```

### Proposed boundary preview

Chunk 1:

```text
* Spinal cord compression or brain metastasis unless asymptomatic, stable or not requiring steroids for at least 2 weeks prior to start of study intervention
```

Chunk 2:

```text
* Any unresolved toxicity Grade 2 or more according to National cancer institute common terminology criteria for adverse events( NCI-CTCAE) version 5, from previous anticancer therapy with the exception of alopecia
```

Chunk 3:

```text
* Inadequate hematological, liver and renal function
```

Chunk 4:

```text
* Impaired cardiac function
```

Chunk 5:

```text
* History of interstitial lung disease(ILD) or interstitial pneumonitis including radiation pneumonitis that required steroid treatment
```

Chunk 6:

```text
* Hypertension uncontrolled by standard therapies (not stabilized to \< 150/90 millimeter of mercury (mmHg)
```

Chunk 7:

```text
* Contraindication to the administration of osimertinib
```

Chunk 8:

```text
* Other protocol defined exclusion criteria could apply.
```

## 2. NCT05894889

Pembrolizumab and Chemotherapy Neoadjuvant/Adjuvant of NSCLC

[Registry record](https://clinicaltrials.gov/study/NCT05894889)

Current: 1 exclusion chunk(s). Preview: 21. Split at top-level items; retain continuation text and indented sublists.

### Original exclusion text

```text
1. Have confirmed sensitizing EGFR mutation or ALK alterations. Note: EGFR and ALK testing will be performed in local hospital, and do not need to be sent to the central laboratory.
2. A WOCBP who has a positive urine pregnancy test within 72 hours prior to treatment (see Appendix 3). If the urine test is positive or cannot be confirmed as negative, a serum pregnancy test will be required.

   Note: in the event that 72 hours have elapsed between the screening pregnancy test and the first dose of study treatment, another pregnancy test (urine or serum) must be performed and must be negative in order for subject to start receiving study medication.
3. Has one of the following tumor locations/types:

   * NSCLC involving the superior sulcus
   * Large cell neuro-endocrine cancer
   * Sarcomatoid tumor
4. Has had an allogenic tissue/solid organ transplant.
5. Has received prior therapy with an anti-PD-1, anti-PD-L1, or anti PD L2 agent or with an agent directed to another stimulatory or co-inhibitory T-cell receptor (eg, CTLA-4, OX 40, CD137).
6. Has received prior systemic anti-cancer therapy including investigational agents for the current malignancy prior to \[allocation\].
7. Has received prior radiotherapy within 2 weeks of start of study intervention or radiation-related toxicities requiring corticosteroids.
8. Has received a live vaccine or live-attenuated vaccine within 30 days before the first dose of study intervention. Administration of killed vaccines is allowed.

   Note: please refer to Section 5.5.2 for information on COVID-19 vaccines
9. Has received an investigational agent or has used an investigational device within 4 weeks prior to study intervention administration.
10. Has a diagnosis of immunodeficiency or is receiving chronic systemic steroid therapy (in dosing exceeding 10 mg daily of prednisone equivalent) or any other form of immunosuppressive therapy within 7 days prior to the first dose of study drug.
11. Known additional malignancy that is progressing or has required active treatment within the past 5 years. Note: Participants with basal cell carcinoma of the skin, squamous cell carcinoma of the skin or carcinoma in situ, excluding carcinoma in situ of the bladder, that have undergone potentially curative therapy are not excluded.
12. Has a known severe hypersensitivity (≥Grade 3) to any of the study chemotherapy agents and/or to any of their excipients.
13. Has active autoimmune disease that has required systemic treatment in the past 2 years except replacement therapy (eg., thyroxine, insulin, or physiologic corticosteroid)
14. Has a history of (non-infectious) pneumonitis/interstitial lung disease that required steroids or has current pneumonitis/interstitial lung disease.
15. Has an active infection requiring systemic therapy.
16. Has a known history of Human Immunodeficiency Virus (HIV) infection. Note: No HIV testing is required unless mandated by local health authority.
17. Concurrent active Hepatitis B (defined as HBsAg positive and/or detectable HBV DNA) and Hepatitis C virus (defined as anti-HCV Ab positive and detectable HCV RNA) infection.

    Note: Hepatitis B and C screening tests are not required unless:
    * Known history of HBV and HCV infection
    * As mandated by local health authority
18. Has a history or current evidence of any condition, therapy, or laboratory abnormality or other circumstance that might confound the results of the study, interfere with the participant's participation for the full duration of the study, such that it is not in the best interest of the participant to participate, in the opinion of the treating investigator.
19. Has known psychiatric or substance abuse disorders that would interfere with cooperation with the requirements of the trial.
20. Is pregnant or breastfeeding or expecting to conceive or father children within the projected duration of the study, starting with the screening visit through 120 days after the last dose of trial treatment.
21. Participants who have had major surgery within 14 days of first treatment.
```

### Proposed boundary preview

Chunk 1:

```text
1. Have confirmed sensitizing EGFR mutation or ALK alterations. Note: EGFR and ALK testing will be performed in local hospital, and do not need to be sent to the central laboratory.
```

Chunk 2:

```text
2. A WOCBP who has a positive urine pregnancy test within 72 hours prior to treatment (see Appendix 3). If the urine test is positive or cannot be confirmed as negative, a serum pregnancy test will be required.

   Note: in the event that 72 hours have elapsed between the screening pregnancy test and the first dose of study treatment, another pregnancy test (urine or serum) must be performed and must be negative in order for subject to start receiving study medication.
```

Chunk 3:

```text
3. Has one of the following tumor locations/types:

   * NSCLC involving the superior sulcus
   * Large cell neuro-endocrine cancer
   * Sarcomatoid tumor
```

Chunk 4:

```text
4. Has had an allogenic tissue/solid organ transplant.
```

Chunk 5:

```text
5. Has received prior therapy with an anti-PD-1, anti-PD-L1, or anti PD L2 agent or with an agent directed to another stimulatory or co-inhibitory T-cell receptor (eg, CTLA-4, OX 40, CD137).
```

Chunk 6:

```text
6. Has received prior systemic anti-cancer therapy including investigational agents for the current malignancy prior to \[allocation\].
```

Chunk 7:

```text
7. Has received prior radiotherapy within 2 weeks of start of study intervention or radiation-related toxicities requiring corticosteroids.
```

Chunk 8:

```text
8. Has received a live vaccine or live-attenuated vaccine within 30 days before the first dose of study intervention. Administration of killed vaccines is allowed.

   Note: please refer to Section 5.5.2 for information on COVID-19 vaccines
```

Chunk 9:

```text
9. Has received an investigational agent or has used an investigational device within 4 weeks prior to study intervention administration.
```

Chunk 10:

```text
10. Has a diagnosis of immunodeficiency or is receiving chronic systemic steroid therapy (in dosing exceeding 10 mg daily of prednisone equivalent) or any other form of immunosuppressive therapy within 7 days prior to the first dose of study drug.
```

Chunk 11:

```text
11. Known additional malignancy that is progressing or has required active treatment within the past 5 years. Note: Participants with basal cell carcinoma of the skin, squamous cell carcinoma of the skin or carcinoma in situ, excluding carcinoma in situ of the bladder, that have undergone potentially curative therapy are not excluded.
```

Chunk 12:

```text
12. Has a known severe hypersensitivity (≥Grade 3) to any of the study chemotherapy agents and/or to any of their excipients.
```

Chunk 13:

```text
13. Has active autoimmune disease that has required systemic treatment in the past 2 years except replacement therapy (eg., thyroxine, insulin, or physiologic corticosteroid)
```

Chunk 14:

```text
14. Has a history of (non-infectious) pneumonitis/interstitial lung disease that required steroids or has current pneumonitis/interstitial lung disease.
```

Chunk 15:

```text
15. Has an active infection requiring systemic therapy.
```

Chunk 16:

```text
16. Has a known history of Human Immunodeficiency Virus (HIV) infection. Note: No HIV testing is required unless mandated by local health authority.
```

Chunk 17:

```text
17. Concurrent active Hepatitis B (defined as HBsAg positive and/or detectable HBV DNA) and Hepatitis C virus (defined as anti-HCV Ab positive and detectable HCV RNA) infection.

    Note: Hepatitis B and C screening tests are not required unless:
    * Known history of HBV and HCV infection
    * As mandated by local health authority
```

Chunk 18:

```text
18. Has a history or current evidence of any condition, therapy, or laboratory abnormality or other circumstance that might confound the results of the study, interfere with the participant's participation for the full duration of the study, such that it is not in the best interest of the participant to participate, in the opinion of the treating investigator.
```

Chunk 19:

```text
19. Has known psychiatric or substance abuse disorders that would interfere with cooperation with the requirements of the trial.
```

Chunk 20:

```text
20. Is pregnant or breastfeeding or expecting to conceive or father children within the projected duration of the study, starting with the screening visit through 120 days after the last dose of trial treatment.
```

Chunk 21:

```text
21. Participants who have had major surgery within 14 days of first treatment.
```

## 3. NCT06222489

Whole Body HER3 Quantification With Radiolabelled Patritumab Deruxtecan (HER3-DXd) PET/CT

[Registry record](https://clinicaltrials.gov/study/NCT06222489)

Current: 1 exclusion chunk(s). Preview: 18. Split at top-level items; retain continuation text and indented sublists.

### Original exclusion text

```text
1. Any history of interstitial lung disease (ILD) (including pulmonary fibrosis or radiation pneumonitis), has current ILD, or is suspected to have such disease by imaging during screening.
2. Clinically severe pulmonary compromise (based on investigator's assessment) resulting from intercurrent pulmonary illnesses including, but not limited to:

   1. any underlying pulmonary disorder (eg, pulmonary emboli, severe asthma, severe chronic obstructive lung disease (COPD), restrictive lung disease, pleural effusion);
   2. any autoimmune, connective tissue or inflammatory disorder with pulmonary involvement (eg, rheumatoid arthritis, Sjögren's syndrome, sarcoidosis); OR prior pneumonectomy.
3. Is receiving chronic systemic corticosteroids dosed at \>10 mg prednisone or equivalent or any form of immunosuppressive therapy prior to Cycle 1 Day 1. Subjects who require use of bronchodilators, inhaled steroids, or local steroid injections may be included in the study.
4. Evidence of any leptomeningeal disease.
5. Has clinically significant corneal disease.
6. Any evidence of severe or uncontrolled systemic diseases (including active bleeding diatheses, active infection, psychiatric illness/social situations, geographical factors, substance abuse, or other factors which in the Investigator's opinion makes it undesirable for the subject to participate in the study or which would jeopardize compliance with the protocol. Screening for chronic conditions is not required.
7. Evidence of clinically active spinal cord compression or brain metastases, defined as untreated and symptomatic, or requiring therapy with corticosteroids or anticonvulsants to control associated symptoms. Subjects with clinically inactive or treated brain metastases who are asymptomatic (ie, without neurologic signs or symptoms and do not require treatment with corticosteroids or anticonvulsants) may be included in the study. Subjects must have a stable neurologic status for at least 2 weeks prior to Cycle 1 Day 1.
8. Inadequate washout period prior to Cycle 1 Day 1, defined as:

   1. Whole brain radiation therapy \<14 days or stereotactic brain radiation therapy \<7 days.
   2. Any cytotoxic chemotherapy, investigational agents or other anticancer drug(s) from a previous cancer treatment regimen or clinical study (other than Epidermal growth factor receptor tyrosine kinase inhibitor (EGFR TKI)), \<14 days or 5 half-lives, whichever is longer.
   3. Monoclonal antibodies other than immune checkpoint inhibitors, such as bevacizumab (anti-VEGF) and cetuximab (anti-EGFR) \<28 days.
   4. Immune checkpoint inhibitor therapy \< 21 days.
   5. Major surgery (excluding placement of vascular access) \< 28 days.
   6. Radiotherapy treatment to more than 30% of the bone marrow or with a wide field of radiation \< 28 days or palliative radiation therapy \< 14 days.
   7. Chloroquine or hydroxychloroquine ≤ 14 days.
9. Prior treatment with an HER3 antibody and/or antibody drug conjugate (ADC) that consists of an exatecan derivative that is a topoisomerase I inhibitor (eg, trastuzumab deruxtecan).
10. Has unresolved toxicities from previous anticancer therapy, defined as toxicities (other than alopecia) not yet resolved to National Cancer Institute Common Terminology Criteria for Adverse Events (NCI-CTCAE) version 5.0, grade ≤1 or baseline. Subjects with chronic Grade 2 toxicities may be enrolled at the discretion of the Investigator after consultation with the Sponsor Medical Monitor or designee.
11. Has known hypersensitivity to either the drug substances or inactive ingredients in the drug product.
12. Has any primary malignancy other than locally advanced or metastatic NSCLC within 3 years prior to Cycle 1 Day 1, except adequately resected non-melanoma skin cancer, curatively treated in-situ disease, or other solid tumors curatively treated.
13. Uncontrolled or significant cardiovascular disease prior to Cycle 1 Day 1, including:

    1. QT interval corrected by Fridericia's formula (QTcF) prolongation interval of \>470 ms for females and \>450 ms for males.
    2. Left ventricular ejection fraction (LVEF) \<50% by either echocardiogram (ECHO) or multi-gated acquisition (MUGA) scan.
    3. Resting systolic blood pressure \>180 mmHg or diastolic blood pressure \>110 mmHg.
    4. Myocardial infarction within 6 months.
    5. New York Heart Association (NYHA) Classes 2 to 4 within 28 days.
    6. Uncontrolled angina pectoris within 6 months.
    7. Cardiac arrhythmia requiring antiarrhythmic treatment.
14. Active Hepatitis B and/or Hepatitis C infection, such as those with serologic evidence of viral infection within 28 days of Cycle 1, Day 1.

    a. Subjects with past or resolved Hepatitis B virus (HBV) infection are eligible if: i. Hepatitis surface antigen (HBsAg) negative and hepatitis B core antibody (anti-HBc) positive; OR ii. HBsAg positive and HBV DNA viral load is documented to be ≤ 2000 IU/mL in the absence of anti-viral therapy and during the previous 12 weeks prior to the viral load evaluation with normal transaminases (in the absence of liver metastasis); OR iii. HBsAg positive and HBV DNA viral load is documented to be ≤ 2000 IU/mL in the absence of anti-viral therapy and during the previous 12 weeks prior to the viral load evaluation with liver metastasis and abnormal transaminases AST/ALT \< 3 ULN.

    b. Subjects with a history of Hepatitis C infection will be eligible for enrollment only if the viral load according to local standards of detection, is documented to be below the level of detection in the absence of anti-viral therapy during the previous 12 weeks (ie, sustained viral response according to the local product label but no less than 12 weeks, whichever is longer).
15. Female subject who is pregnant or breastfeeding or intends to become pregnant during the study.
16. Subjects with known human immunodeficiency virus (HIV) infection.
17. Prior or ongoing clinically relevant illness, medical condition, surgical history, physical finding, or laboratory abnormality that, in the Investigator's judgment, could affect the safety of the subject; alter the absorption, distribution, metabolism or excretion of the study drug; or confound the assessment of study results.
18. Live virus vaccination 28 days prior to Cycle 1 Day 1.
```

### Proposed boundary preview

Chunk 1:

```text
1. Any history of interstitial lung disease (ILD) (including pulmonary fibrosis or radiation pneumonitis), has current ILD, or is suspected to have such disease by imaging during screening.
```

Chunk 2:

```text
2. Clinically severe pulmonary compromise (based on investigator's assessment) resulting from intercurrent pulmonary illnesses including, but not limited to:

   1. any underlying pulmonary disorder (eg, pulmonary emboli, severe asthma, severe chronic obstructive lung disease (COPD), restrictive lung disease, pleural effusion);
   2. any autoimmune, connective tissue or inflammatory disorder with pulmonary involvement (eg, rheumatoid arthritis, Sjögren's syndrome, sarcoidosis); OR prior pneumonectomy.
```

Chunk 3:

```text
3. Is receiving chronic systemic corticosteroids dosed at \>10 mg prednisone or equivalent or any form of immunosuppressive therapy prior to Cycle 1 Day 1. Subjects who require use of bronchodilators, inhaled steroids, or local steroid injections may be included in the study.
```

Chunk 4:

```text
4. Evidence of any leptomeningeal disease.
```

Chunk 5:

```text
5. Has clinically significant corneal disease.
```

Chunk 6:

```text
6. Any evidence of severe or uncontrolled systemic diseases (including active bleeding diatheses, active infection, psychiatric illness/social situations, geographical factors, substance abuse, or other factors which in the Investigator's opinion makes it undesirable for the subject to participate in the study or which would jeopardize compliance with the protocol. Screening for chronic conditions is not required.
```

Chunk 7:

```text
7. Evidence of clinically active spinal cord compression or brain metastases, defined as untreated and symptomatic, or requiring therapy with corticosteroids or anticonvulsants to control associated symptoms. Subjects with clinically inactive or treated brain metastases who are asymptomatic (ie, without neurologic signs or symptoms and do not require treatment with corticosteroids or anticonvulsants) may be included in the study. Subjects must have a stable neurologic status for at least 2 weeks prior to Cycle 1 Day 1.
```

Chunk 8:

```text
8. Inadequate washout period prior to Cycle 1 Day 1, defined as:

   1. Whole brain radiation therapy \<14 days or stereotactic brain radiation therapy \<7 days.
   2. Any cytotoxic chemotherapy, investigational agents or other anticancer drug(s) from a previous cancer treatment regimen or clinical study (other than Epidermal growth factor receptor tyrosine kinase inhibitor (EGFR TKI)), \<14 days or 5 half-lives, whichever is longer.
   3. Monoclonal antibodies other than immune checkpoint inhibitors, such as bevacizumab (anti-VEGF) and cetuximab (anti-EGFR) \<28 days.
   4. Immune checkpoint inhibitor therapy \< 21 days.
   5. Major surgery (excluding placement of vascular access) \< 28 days.
   6. Radiotherapy treatment to more than 30% of the bone marrow or with a wide field of radiation \< 28 days or palliative radiation therapy \< 14 days.
   7. Chloroquine or hydroxychloroquine ≤ 14 days.
```

Chunk 9:

```text
9. Prior treatment with an HER3 antibody and/or antibody drug conjugate (ADC) that consists of an exatecan derivative that is a topoisomerase I inhibitor (eg, trastuzumab deruxtecan).
```

Chunk 10:

```text
10. Has unresolved toxicities from previous anticancer therapy, defined as toxicities (other than alopecia) not yet resolved to National Cancer Institute Common Terminology Criteria for Adverse Events (NCI-CTCAE) version 5.0, grade ≤1 or baseline. Subjects with chronic Grade 2 toxicities may be enrolled at the discretion of the Investigator after consultation with the Sponsor Medical Monitor or designee.
```

Chunk 11:

```text
11. Has known hypersensitivity to either the drug substances or inactive ingredients in the drug product.
```

Chunk 12:

```text
12. Has any primary malignancy other than locally advanced or metastatic NSCLC within 3 years prior to Cycle 1 Day 1, except adequately resected non-melanoma skin cancer, curatively treated in-situ disease, or other solid tumors curatively treated.
```

Chunk 13:

```text
13. Uncontrolled or significant cardiovascular disease prior to Cycle 1 Day 1, including:

    1. QT interval corrected by Fridericia's formula (QTcF) prolongation interval of \>470 ms for females and \>450 ms for males.
    2. Left ventricular ejection fraction (LVEF) \<50% by either echocardiogram (ECHO) or multi-gated acquisition (MUGA) scan.
    3. Resting systolic blood pressure \>180 mmHg or diastolic blood pressure \>110 mmHg.
    4. Myocardial infarction within 6 months.
    5. New York Heart Association (NYHA) Classes 2 to 4 within 28 days.
    6. Uncontrolled angina pectoris within 6 months.
    7. Cardiac arrhythmia requiring antiarrhythmic treatment.
```

Chunk 14:

```text
14. Active Hepatitis B and/or Hepatitis C infection, such as those with serologic evidence of viral infection within 28 days of Cycle 1, Day 1.

    a. Subjects with past or resolved Hepatitis B virus (HBV) infection are eligible if: i. Hepatitis surface antigen (HBsAg) negative and hepatitis B core antibody (anti-HBc) positive; OR ii. HBsAg positive and HBV DNA viral load is documented to be ≤ 2000 IU/mL in the absence of anti-viral therapy and during the previous 12 weeks prior to the viral load evaluation with normal transaminases (in the absence of liver metastasis); OR iii. HBsAg positive and HBV DNA viral load is documented to be ≤ 2000 IU/mL in the absence of anti-viral therapy and during the previous 12 weeks prior to the viral load evaluation with liver metastasis and abnormal transaminases AST/ALT \< 3 ULN.

    b. Subjects with a history of Hepatitis C infection will be eligible for enrollment only if the viral load according to local standards of detection, is documented to be below the level of detection in the absence of anti-viral therapy during the previous 12 weeks (ie, sustained viral response according to the local product label but no less than 12 weeks, whichever is longer).
```

Chunk 15:

```text
15. Female subject who is pregnant or breastfeeding or intends to become pregnant during the study.
```

Chunk 16:

```text
16. Subjects with known human immunodeficiency virus (HIV) infection.
```

Chunk 17:

```text
17. Prior or ongoing clinically relevant illness, medical condition, surgical history, physical finding, or laboratory abnormality that, in the Investigator's judgment, could affect the safety of the subject; alter the absorption, distribution, metabolism or excretion of the study drug; or confound the assessment of study results.
```

Chunk 18:

```text
18. Live virus vaccination 28 days prior to Cycle 1 Day 1.
```

## 4. NCT06926413

A Study Evaluating the Effect of Aumolertinib on the Pharmacokinetics of Midazolam in Patients With NSCLC

[Registry record](https://clinicaltrials.gov/study/NCT06926413)

Current: 1 exclusion chunk(s). Preview: 1. Keep whole: mixed bullet/escaped numbering and inline criteria.

### Original exclusion text

```text
* 1\. Any unresolved toxicities from prior therapy greater than Common Terminology Criteria for Adverse Events (CTCAE) Grade 1 at the time of starting study intervention with the exception of alopecia and Grade 2 neurotoxicity related to prior platinum-therapy.

  2\. Spinal cord compression or brain metastases unless asymptomatic, stable, and not requiring steroids for at least four weeks prior to start of study intervention.

  3\. Any evidence of severe or uncontrolled systemic diseases, including uncontrolled hypertension and active bleeding within two weeks prior to the first dose of study intervention, active infection (e.g., active HBV infection, HCV infection), or HIV infection, which in the Investigator's opinion makes it undesirable for the participant to participate in the study or which would jeopardise compliance with the protocol.

  4\. Past medical history of interstitial lung disease (ILD), drug-induced ILD, radiation pneumonitis which required steroid treatment, or any evidence of clinically active ILD.

  5\. Refractory nausea, vomiting, or chronic GI disorders; Participants unable to swallow oral medication or participants with GI disorders or significant GI resection likely to interfere with the absorption of study intervention.

  6\. Participant has any disease or condition that, in the judgment of the physician, may increase the risk to the safety or interfering with study assessments.

  7\. Participant with a known hypersensitivity to study intervention (Aumolertinib and Midazolam), structural analog, or any of the excipients of the products.

  8\. Past medical history of ventilation difficulties or severe sleep apnea syndrome.

  9\. Patient with acute angle-closure glaucoma or untreated open-angle glaucoma. 10. Patient which in the Investigator's opinion makes it undesirable for the participant to participate in the study or which would jeopardise compliance with the protocol.
```

### Proposed boundary preview

Unchanged: retain the full original text above as one chunk.

## 5. NCT07710612

A Phase 2 Study of ABSK043 Combined With Osimertinib

[Registry record](https://clinicaltrials.gov/study/NCT07710612)

Current: 1 exclusion chunk(s). Preview: 1. Keep whole: mixed bullet/escaped numbering and inline criteria.

### Original exclusion text

```text
* 1\. Histological or cytological examinations suggest that NSCLC squamous cells is the predominant histology, or contains small cell lung cancer, neuroendocrine carcinoma, etc.

  2\. Has a history of interstitial lung disease (ILD)/pneumonitis or active ILD 3. Spinal cord compression and unstable brain metastases. 4.Any unresolved toxicities from prior systemic therapy greater than CTCAE v6.0 Grade 1 at the time of starting study treatment.

  5\. Participants with obvious and unstable pleural effusion, peritoneal effusion or pericardial effusion .

  6\. Has a history of other malignant tumors, or currently have other malignant tumors.

  7\. Participants with known HIV infection.
```

### Proposed boundary preview

Unchanged: retain the full original text above as one chunk.

## 6. NCT07912723

SERS-Based Diagnosis of Leptomeningeal Metastasis in EGFR-Mutant NSCLC

[Registry record](https://clinicaltrials.gov/study/NCT07912723)

Current: 1 exclusion chunk(s). Preview: 1. Keep whole: no unambiguous top-level list boundaries.

### Original exclusion text

```text
Pathologically confirmed mixed histology containing small cell lung cancer (SCLC) components; Presence of other primary malignancies other than lung cancer; Molecular pathology indicating concurrent other driver mutations, including ALK, ROS1, or other oncogenic alterations; Co-existing neurological diseases unrelated to the tumor; Severe cardiac or pulmonary dysfunction; Pregnancy or lactation.
```

### Proposed boundary preview

Unchanged: retain the full original text above as one chunk.

## 7. NCT07360743

Immunotherapy Without Chemotherapy for Advanced Lung Cancer Patients With High PD-L1 Levels

[Registry record](https://clinicaltrials.gov/study/NCT07360743)

Current: 1 exclusion chunk(s). Preview: 1. Keep whole: introductory scope must remain attached to the list.

### Original exclusion text

```text
In addition to the Exclusion criteria of the METAREM master protocol, following additional criteria must be considered during patient exclusion from META-1 trial:

1. Patients who have previously received an anti-PD(L)1 or anti-CTLA4 or anti-LAG-3 or anti-TIM3 immunotherapy.
2. Patients with any Hypersensitivity to the active ingredient or to any of the excipients of Pembrolizumab or Cemiplimab.
```

### Proposed boundary preview

Unchanged: retain the full original text above as one chunk.

## 8. NCT01505400

Integrated Molecular Profiling in Advanced Cancers Trial

[Registry record](https://clinicaltrials.gov/study/NCT01505400)

Current: 0 exclusion chunk(s). Preview: 1. Keep whole: only one item; preserve even very short source text.

### Original exclusion text

```text
* None
```

### Proposed boundary preview

Unchanged: retain the full original text above as one chunk.

## 9. NCT06667076

A Study of Amivantamab in Combination With Lazertinib, or Amivantamab in Combination With Platinum-Based Chemotherapy, for Common Epidermal Growth Factor Receptor (EGFR)-Mutated Locally Advanced or Metastatic Non-Small Cell Lung Cancer (NSCLC)

[Registry record](https://clinicaltrials.gov/study/NCT06667076)

Current: 1 exclusion chunk(s). Preview: 5. Split at top-level items; retain continuation text and indented sublists.

### Original exclusion text

```text
* Medical history of active interstitial lung disease (ILD), including drug-induced ILD or radiation pneumonitis. Participants with medical history of radiation pneumonitis, including radiation pneumonitis which required steroid treatment, should consult with the medical monitor and eligibility be assessed on a case-by-case basis
* Had major surgery excluding placement of vascular access or tumor biopsy or had significant traumatic injury within 4 weeks before the first dose of anticancer treatments or will not have fully recovered from surgery, or has surgery planned during the time the participant is expected to participate in the study
* Participant has uncontrolled tumor-related pain (symptomatic lesions amenable to palliative radiotherapy should be treated prior to first dosing)
* Received an investigational treatment that has not been cleared (based on at least 5 half lives of any pharmaceutical treatment) before the planned first dose of study treatment or is currently enrolled in an investigational study
* Has a prior or concurrent second malignancy (other than the disease under study) which natural history or treatment could likely interfere with any study endpoints of safety or the efficacy of the study treatment(s)
```

### Proposed boundary preview

Chunk 1:

```text
* Medical history of active interstitial lung disease (ILD), including drug-induced ILD or radiation pneumonitis. Participants with medical history of radiation pneumonitis, including radiation pneumonitis which required steroid treatment, should consult with the medical monitor and eligibility be assessed on a case-by-case basis
```

Chunk 2:

```text
* Had major surgery excluding placement of vascular access or tumor biopsy or had significant traumatic injury within 4 weeks before the first dose of anticancer treatments or will not have fully recovered from surgery, or has surgery planned during the time the participant is expected to participate in the study
```

Chunk 3:

```text
* Participant has uncontrolled tumor-related pain (symptomatic lesions amenable to palliative radiotherapy should be treated prior to first dosing)
```

Chunk 4:

```text
* Received an investigational treatment that has not been cleared (based on at least 5 half lives of any pharmaceutical treatment) before the planned first dose of study treatment or is currently enrolled in an investigational study
```

Chunk 5:

```text
* Has a prior or concurrent second malignancy (other than the disease under study) which natural history or treatment could likely interfere with any study endpoints of safety or the efficacy of the study treatment(s)
```

## 10. NCT05379803

High-dose Furmonertinib for First-line Treatment of EGFR Mutated NSCLC With Central Nervous System (CNS) Metastases

[Registry record](https://clinicaltrials.gov/study/NCT05379803)

Current: 1 exclusion chunk(s). Preview: 1. Keep whole: a list item introduces following items without reliable nesting.

### Original exclusion text

```text
* Small cell lung carcinoma;
* History of hypersensitivity to active or inactive excipients of investigational agent with a similar chemical structure.
* Confirmed EGFR 20 exon insertion mutations at any time after the initial diagnosis.
* Patient who receive prior treatment including any of the following:
* Any Epidermal growth factor receptor tyrosine kinase inhibitors (EGFR-TKI).
* The patients who have received intrapleural perfusion therapy can only be enrolled 28 days or more after the pleural effusion is stable;
* Major surgery within 4 weeks of the first dose of investigational agent.
* Radiotherapy treatment to more than 30% of the bone marrow or with a wide field of radiation within 4 weeks of the first dose of investigational agent;
* CYP3A4 strong inhibitor or strong inducer is used within 7 days prior to the first dose, or need to receive these drugs during the study period.
* Traditional Chinese medicine and traditional Chinese medicine preparations with anti-tumor as indications and with adjuvant treatment of tumor is used within 7 days prior to the first dose, or need to receive these drugs during the study period.
* Patients who are receiving drugs known to prolong QTc interval or may cause torsade de pointe and need to continue to receive these drugs during the study period.
* The time from the treatment with any other investigational product or its analogue to the first dose does not exceed 5 half-lives of the drug or 14 days, whichever is longer.
* Prior treatment with any systemic anti-cancer therapy for advanced Non-Small Cell Lung Cancer (NSCLC) including chemotherapy, biologic therapy, target therapy, immunotherapy, or any investigational drug, except neoadjuvant or adjuvant therapy before 6 months prior to the first dose investigational treatment.
* At the beginning of study treatment, any unresolved toxic reaction to prior treatment is present, which exceeds Grade 1 in accordance with Common Terminology Criteria for Adverse Events (CTCAE) (except for alopecia), and exceeds Grade 2 for prior platinum treatment-related neuropathy.
* Spinal cord compression; symptomatic and unstable brain metastases, except for those patients who have completed definitive therapy, are not on steroids, and have a stable neurological status for at least 2 weeks after completion of the definitive therapy and steroids.
* Diagnosed other malignant tumors or had a history of other malignant tumors in last 5 years, except for skin basal cell carcinoma, cervical carcinoma in situ and breast ductal carcinoma in situ which have been effectively controlled;
* Refractory nausea and vomiting, chronic gastrointestinal diseases, inability to swallow the formulated product, or previous significant bowel resection that would preclude adequate absorption of investigational agent.
* Any evidence of severe or uncontrolled systemic diseases, including uncontrolled hypertension, active bleeding diatheses, and active infection, which in the Investigator's opinion makes it undesirable for the patient to participate in the trial.
* Past medical history of Interstitial Lung Disease (ILD), drug-induced Interstitial Lung Disease, radiation pneumonitis that required steroid treatment, or any evidence of clinically active Interstitial Lung Disease.
* Any evidence of corneal injury:
* Inadequate bone marrow reserve or organ function.
* QT prolongation or any clinically important abnormalities in rhythm and heart function.
* Patients who may have poor compliance with the research procedures and requirements, etc., as judged by investigators.
* Pregnancy or lactation.
```

### Proposed boundary preview

Unchanged: retain the full original text above as one chunk.
