"""Source-checked development challenge; never a held-out clinical benchmark."""
import hashlib
import json
from pathlib import Path

from clinical_trial_rag_copilot.eval.run import main as evaluate

ROOT = Path('eval/challenging_review')

# Labels are specified before retrieval. Other relevant documents are unjudged.
# Each tuple: category, target, question, source field, required source excerpts.
SPECS = [
('discovery', 'NCT07379476', 'Find a randomized study adding local radiation for up to three remaining cancer sites after initial osimertinib treatment.', 'brief_summary', ['less than or equal to 3', '3-6 months', 'osimertinib with or without LAT']),
('discovery', 'NCT05215548', 'Is there a study testing removal of the primary lung tumour after an initial course of afatinib in metastatic EGFR-mutated disease?', 'brief_summary', ['primary tumor resection', 'afatinib']),
('discovery', 'NCT04685070', 'Find a single-arm phase two study of almonertinib given before and after surgery for potentially resectable stage three EGFR-mutated lung cancer.', 'brief_summary', ['single-arm', 'neoadjuvant and adjuvant', 'stage III']),
('discovery', 'NCT07821684', 'Which trial compares telisotuzumab adizutecan against docetaxel with optional ramucirumab after previous treatment for non-squamous lung cancer?', 'brief_summary', ['Docetaxel or Docetaxel with Ramucirumab']),
('numeric_criteria', 'NCT04685070', 'For NCT04685070, what age range and ECOG score are required, and must systemic metastases be absent?', 'inclusion_criteria', ['Aged 18-75 years', 'ECOG PS score shall be 0-1', 'No systemic metastasis']),
('numeric_criteria', 'NCT07379476', 'For NCT07379476, when after starting osimertinib is the PET-CT required and how many active disease sites are allowed?', 'inclusion_criteria', ['12-24 weeks', 'less than or equal to 3 active disease sites']),
('numeric_criteria', 'NCT07379476', 'In NCT07379476, what minimum creatinine clearance and platelet count are specified?', 'inclusion_criteria', ['creatinine clearance', '30ml/min', 'platelet count', '100 x 109/L']),
('numeric_criteria', 'NCT05215548', 'Which two EGFR alterations and what performance-status limit are required by NCT05215548?', 'inclusion_criteria', ['EGFR exon 19 deletion or L858R mutation', 'performance status']),
('negation_exception', 'NCT05215548', 'Does NCT05215548 exclude every patient who has already started afatinib, or is there an exception? Give its duration.', 'exclusion_criteria', ['initial afatinib (6-12 weeks) outside this study are not excluded']),
('negation_exception', 'NCT07821684', 'Does NCT07821684 accept an activating EGFR mutation, or require its absence?', 'inclusion_criteria', ['EGFR wildtype only; participants with EGFR activating mutations are not eligible']),
('negation_exception', 'NCT07379476', 'Are all brain metastases excluded from NCT07379476, or can patients without CNS symptoms participate?', 'inclusion_criteria', ['Patients with asymptomatic CNS metastases are eligible']),
('negation_exception', 'NCT07821684', 'For NCT07821684, what is the exclusion regarding past pneumonitis and steroid treatment?', 'exclusion_criteria', ['History of interstitial lung disease (ILD) or pneumonitis that required systemic steroids']),
('typo_alias', 'NCT07379476', 'Find the trial adding local ablative treatment after first-line osimertnib for EGFR-mutant NSCLC with at most three residual sites.', 'brief_summary', ['3 active oligoresidual cancer sites', 'osimertinib with or without LAT']),
('typo_alias', 'NCT04685070', 'Find the phase II neoadjuvant HS-10296 study in potentially operable stage III NSCLC with an EGFR mutation.', 'brief_summary', ['Almonertinib (HS-10296)', 'potential resectable stage III']),
('typo_alias', 'NCT05215548', 'Find the metastatic NSCLC surgery study where patients first receive afatnib and then may have their primary tumour removed.', 'brief_summary', ['primary tumor resection', 'afatinib']),
('typo_alias', 'NCT07821684', 'Find the telisotuzumab adizutecan trial for EGFR WT nonsquamous NSCLC comparing against docetaxel with or without ramucirumab.', 'brief_summary', ['EGFR) wildtype', 'Docetaxel or Docetaxel with Ramucirumab']),
('literature_mechanism', '42341853', 'Which paper links a natural compound to HDAC2 inhibition, increased H4K16 acetylation, and restoration of SMAD3 in TKI-resistant lung adenocarcinoma?', 'abstract', ['HDAC2 was identified as a direct binding target', 'H4K16ac enrichment at the SMAD3 promoter']),
('literature_mechanism', '42345355', 'Find a review arguing that the gamma subunit of the ER translocon has cancer-driving roles beyond being co-amplified with EGFR.', 'abstract', ['SEC61G', 'independent oncogenic functions']),
('literature_mechanism', '42925674', 'Which lung-carcinoma study examined loss of SMARCA2 while SMARCA4 and SMARCB1 were preserved?', 'abstract', ['16 poorly differentiated lung carcinomas', 'preserved SMARCA4 and SMARCB1']),
('literature_mechanism', '42913055', 'Find a lung adenocarcinoma review covering bypass signalling and histological transformation as causes of acquired resistance to targeted therapies.', 'abstract', ['bypass signalling activation', 'histological transformation']),
('evidence_design', '42858544', 'Is the daidzein-derivative evidence against mutant EGFR based on computational predictions or a clinical treatment trial?', 'abstract', ['using computational approaches', 'requiring rigorous experimental validation']),
('evidence_design', '42959682', 'Find the retrospective study of 175 patients examining when chest radiation begins after osimertinib; what treatment window did it report?', 'abstract', ['175 patients', 'retrospectively analyzed', 'within 40 days']),
('evidence_design', '42341853', 'Did the bruceine D work in TKI-resistant lung adenocarcinoma include cell experiments and a mouse xenograft model?', 'abstract', ['H1975', 'PC-9/OR', 'xenograft mouse model']),
('evidence_design', '42925674', 'In the SMARCA2-deficient lung carcinoma series, did the authors find recurrent hotspot mutations or consistent promoter-region hypermethylation?', 'abstract', ['Recurrent SMARCA2 hotspot mutations and consistent hypermethylation', 'were not identified']),
]


def prepare():
    from clinical_trial_rag_copilot.data.storage import load_dataset
    data = {'trials': load_dataset('oncology_trials.json'),
            'papers': load_dataset('pubmed_oncology_literature.json')}
    source = json.dumps(data).encode()
    records = {str(r.get('nct_id') or r.get('pmid')): r for r in data['trials'] + data['papers']}
    cases = []
    for i, (category, target, question, field, quotes) in enumerate(SPECS, 1):
        record = records[target]
        for quote in quotes:
            if quote not in record[field]:
                raise ValueError(f'{i}: source quote not found: {quote}')
        cases.append(dict(id=f'challenge_{i:02}', category=category, topic_id=target,
                          kind='trial' if target.startswith('NCT') else 'paper', query=question,
                          target_id=target, support_field=field, support_quotes=quotes,
                          source_text=record[field],
                          label_type='assistant source-checked development known-item; other documents unjudged'))
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / 'cases.jsonl').open('x') as stream:
        for case in cases:
            stream.write(json.dumps(case, ensure_ascii=False) + '\n')
    (ROOT / 'manifest.json').write_text(json.dumps(dict(source_sha256=hashlib.sha256(source).hexdigest(),
        cases_sha256=hashlib.sha256((ROOT / 'cases.jsonl').read_bytes()).hexdigest(),
        limitations=['24 questions across 10 source documents; correlated cases and reused development topics.',
                     'Not independently reviewed, not clinical validation, not held-out.',
                     'One known relevant target, not exhaustive relevance labels.']), indent=2))


def answers():
    from clinical_trial_rag_copilot.agent.copilot import ClinicalGraphRAGCopilot
    copilot = ClinicalGraphRAGCopilot()
    cases = [json.loads(line) for line in (ROOT / 'cases.jsonl').read_text().splitlines()]
    selected = {'challenge_05', 'challenge_08', 'challenge_09', 'challenge_10',
                'challenge_11', 'challenge_21', 'challenge_22', 'challenge_24'}
    destination = ROOT / 'answers'
    destination.mkdir(exist_ok=True)
    for case in cases:
        if case['id'] not in selected:
            continue
        path = destination / (case['id'] + '.json')
        if path.exists():
            continue
        print('Answering', case['id'], flush=True)
        result = copilot.ask(case['query'], top_k=10, capture_evaluation=True)
        context = result.evaluation_sample['retrieved_contexts'][0]
        normalize = lambda s: ' '.join(s.casefold().split())
        found = [normalize(q) in normalize(context) for q in case['support_quotes']]
        path.write_text(json.dumps(dict(case=case, result=result.model_dump(),
            exact_support_quote_presence=found,
            note='Quote presence is diagnostic, not semantic faithfulness or answer correctness.'), indent=2))


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['prepare']:
        prepare()
    elif sys.argv[1:] == ['answers']:
        answers()
    else:
        raise SystemExit(evaluate(['--cases', str(ROOT / 'cases.jsonl'),
            '--methods', 'dense', 'hybrid', 'hybrid_planned', '--gate-method', 'hybrid_planned',
            '--require-graph', '--output-root', str(ROOT / 'runs')]))
