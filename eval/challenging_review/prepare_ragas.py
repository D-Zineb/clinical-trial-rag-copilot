"""Export saved answers unchanged with source-backed, post-hoc draft references."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REFERENCES = {
    'challenge_05': 'Trial NCT04685070 requires age 18–75 years, ECOG performance status 0–1, and no systemic metastasis, confirmed with imaging such as head MRI, bone scan, PET-CT, or liver and adrenal CT.',
    'challenge_08': 'Trial NCT05215548 requires NSCLC with EGFR exon 19 deletion or L858R mutation, and ECOG performance status of 1 or less.',
    'challenge_09': 'NCT05215548 excludes previous treatment with other EGFR TKIs, but explicitly does not exclude patients receiving initial afatinib for 6–12 weeks outside the study under this rule. This exception does not establish that all other eligibility criteria are satisfied.',
    'challenge_10': 'NCT07821684 requires known EGFR wildtype status. Participants with EGFR activating mutations are not eligible.',
    'challenge_11': 'NCT07379476 allows asymptomatic CNS metastases. Brain CT or contrast MRI, preferably MRI, before randomization documents CNS status for stratification. For brain metastases diagnosed at baseline, follow-up brain imaging is recommended before randomization. This criterion alone does not establish overall trial eligibility.',
    'challenge_21': 'The daidzein-derivative study PMID 42858544 is computational, not a clinical treatment trial. It studied a mutant EGFR construct with L858R/T790M/V948R using docking, molecular dynamics and related computational analyses. It reports favorable docking scores and calculated binding free energy, and identifies a putative lead requiring rigorous experimental validation. This study does not establish clinical efficacy or the global absence of clinical trials.',
    'challenge_22': 'PMID 42959682 retrospectively analyzed 175 patients with stage IIIB/IV EGFR-mutant NSCLC receiving first-line osimertinib and consolidation thoracic radiotherapy. It reported the most favorable timing within 40 days of starting osimertinib. This is a retrospective association, not randomized proof of a causal benefit.',
    'challenge_24': 'The SMARCA2 lung carcinoma series, PMID 42925674, did not identify recurrent hotspot mutations or consistent hypermethylation in the analyzed CpG-rich regions. Targeted sequencing in 11 cases found pathogenic or likely pathogenic alterations in four tumors without recurrent hotspots; methylation analysis of two CpG-rich regions in nine cases found no consistent hypermethylation pattern.',
}


def main():
    rows = []
    for case_id, reference in REFERENCES.items():
        path = ROOT / 'answers' / f'{case_id}.json'
        payload = path.read_bytes()
        saved = json.loads(payload)
        case = saved['case']
        assert all(q in case['source_text'] for q in case['support_quotes'])
        rows.append(dict(id=case_id, **saved['result']['evaluation_sample'], reference=reference,
                         source_text=case['source_text'], support_quotes=case['support_quotes'],
                         answer_sha256=hashlib.sha256(payload).hexdigest(),
                         reference_status='Post-hoc assistant-authored source-backed draft; answers were previously inspected; not independent or clinical review.'))
    path = ROOT / 'ragas_samples.jsonl'
    with path.open('x') as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
    for row in rows:
        print(row['id'], 'context bytes', sum(len(c.encode()) for c in row['retrieved_contexts']))


if __name__ == '__main__':
    main()
