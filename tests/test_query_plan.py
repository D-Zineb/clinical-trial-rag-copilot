import json
from unittest.mock import Mock

import pytest

from clinical_trial_rag_copilot.retrieval.query_plan import (
    QueryPlan, QueryPlanner, EntityMention, Constraint, Ambiguity, validate_plan,
)
from clinical_trial_rag_copilot.retrieval.hybrid_search import HybridRetriever, QueryEntities
from clinical_trial_rag_copilot.retrieval.vector_store import SearchResult
from clinical_trial_rag_copilot.agent.prompt_templates import format_evidence_context


VOCAB = dict(drugs={'Osimertinib', 'Erlotinib'}, genes={'EGFR', 'ALK'},
             conditions={'Non-Small Cell Lung Cancer'}, adverse_events={'Pneumonitis'})


def entity(mention='osimertnib', name='Osimertinib', **extra):
    return EntityMention(mention=mention, canonical_name=name, kind='drugs', role='intervention', **extra)


def test_rewrite_preserves_negation_numbers_and_trial_ids():
    query = 'No osimertnib for patients under 65; inspect NCT00000001.'
    p = QueryPlan(intent='check_criterion', normalized_query='Osimertinib for all patients',
                  entities=[entity(polarity='negative')])
    result = validate_plan(p, query, VOCAB)
    assert result.normalized_query == 'No Osimertinib for patients under 65; inspect NCT00000001.'
    assert result.entities[0].polarity == 'negative'
    assert result.preferred_sections == ['TRIAL_INCLUSION', 'TRIAL_EXCLUSION']


def test_unknown_drug_not_forced_to_existing_name():
    p = QueryPlan(intent='find_trials', normalized_query='Osimertinib', entities=[entity('unknown drug')])
    result = validate_plan(p, 'Trials of unknown drug', VOCAB)
    assert result.entities[0].canonical_name is None
    assert result.normalized_query == 'Trials of unknown drug'
    assert result.ambiguities


def test_close_drug_names_require_clarification():
    vocab = {**VOCAB, 'drugs': {'Drugalpha', 'Drugalphi'}}
    p = QueryPlan(intent='find_trials', normalized_query='', entities=[entity('Drugalph', 'Drugalpha')])
    result = validate_plan(p, 'Trials of Drugalph', vocab)
    assert result.clarification_questions
    assert result.entities[0].canonical_name is None


def test_gene_correction_requires_exact_name():
    p = QueryPlan(intent='find_trials', normalized_query='', entities=[EntityMention(
        mention='EGFRR', canonical_name='EGFR', kind='genes', role='patient_mutation')])
    result = validate_plan(p, 'EGFRR mutation trials', VOCAB)
    assert result.entities[0].canonical_name is None


@pytest.mark.parametrize('raw', ['not JSON', '{"intent":"invented"}',
                              '{"intent":"find_trials","normalized_query":"x","cypher":"DELETE"}'])
def test_invalid_model_output_falls_back(raw):
    llm = Mock()
    llm.generate.return_value = raw
    result = QueryPlanner(llm).plan('Find trials', VOCAB)
    assert result.source == 'fallback'
    assert result.normalized_query == 'Find trials'


def test_api_failure_falls_back():
    llm = Mock()
    llm.generate.side_effect = TimeoutError()
    assert QueryPlanner(llm).plan('eligibility', VOCAB).source == 'fallback'


def test_hallucinated_mention_rejects_plan():
    p = QueryPlan(intent='find_trials', normalized_query='', entities=[entity()])
    llm = Mock()
    llm.generate.return_value = p.model_dump_json()
    assert QueryPlanner(llm).plan('Trials of Erlotinib', VOCAB).source == 'fallback'


@pytest.mark.parametrize('purpose', ['filter', 'investigate'])
def test_constraint_purpose_preserved_but_not_claimed_as_enforced(purpose):
    p = QueryPlan(intent='check_criterion', normalized_query='', constraints=[Constraint(
        mention='previous chemotherapy', field='eligibility', purpose=purpose, value='previous chemotherapy')])
    result = validate_plan(p, 'Find trials and check previous chemotherapy', VOCAB)
    assert result.constraints[0].purpose == purpose
    assert 'not enforced' in result.warnings[0]


@pytest.mark.parametrize('intent,expected', [
    ('list_inclusion', ['TRIAL_INCLUSION']), ('list_exclusion', ['TRIAL_EXCLUSION']),
    ('trial_overview', ['TRIAL_OVERVIEW']),
    ('check_criterion', ['TRIAL_INCLUSION', 'TRIAL_EXCLUSION']),
    ('assess_eligibility', ['TRIAL_OVERVIEW', 'TRIAL_INCLUSION', 'TRIAL_EXCLUSION']),
    ('literature', ['LITERATURE_ABSTRACT']),
])
def test_section_contract(intent, expected):
    p = validate_plan(QueryPlan(intent=intent, normalized_query='question'), 'question', VOCAB)
    assert p.preferred_sections == expected


def make_retriever(plan):
    r = HybridRetriever.__new__(HybridRetriever)
    r.extractor = Mock()
    r.extractor.extract.return_value = QueryEntities()
    for kind, attr in [('drugs', 'known_drugs'), ('genes', 'known_genes'),
                       ('conditions', 'known_conditions'), ('adverse_events', 'known_aes')]:
        setattr(r.extractor, attr, VOCAB[kind])
    r.query_planner = Mock()
    r.query_planner.plan.return_value = plan
    r.query_graph = Mock(return_value=[])
    r.vector_store = Mock()
    r.vector_store.search.return_value = []
    r.vector_store.get_chunks_by_doc_id.return_value = []
    return r


def test_ambiguity_does_not_stop_original_query_retrieval():
    p = QueryPlan(intent='find_trials', normalized_query='Drugalph', ambiguities=[Ambiguity(
        mention='Drugalph', reason='ambiguous', question='Which drug?', blocking=True)])
    r = make_retriever(p)
    result = r.retrieve('Drugalph')
    assert result.query_plan.clarification_questions == ['Which drug?']
    assert [c.args[0] for c in r.vector_store.search.call_args_list] == ['Drugalph']
    assert result.query_plan.normalized_query == 'Drugalph'


def test_corrected_query_adds_search_and_patient_mutation_does_not_become_target():
    p = validate_plan(QueryPlan(intent='find_trials', normalized_query='', entities=[
        entity(), EntityMention(mention='EGFR', canonical_name='EGFR', kind='genes', role='patient_mutation')]),
        'osimertnib EGFR', VOCAB)
    r = make_retriever(p)
    result = r.retrieve('osimertnib EGFR')
    assert [c.args[0] for c in r.vector_store.search.call_args_list] == ['osimertnib EGFR', 'Osimertinib EGFR']
    assert result.extracted_entities.genes == []
    assert result.extracted_entities.drugs == ['Osimertinib']
    assert result.extracted_entities.interpretation_warnings


def test_same_policy_for_all_selected_trials_with_mandatory_parent():
    p = validate_plan(QueryPlan(intent='list_exclusion', normalized_query='question'), 'question', VOCAB)
    r = make_retriever(p)
    stored, hits = {}, []
    for i in range(1, 5):
        doc = f'NCT{i:08d}'
        stored[doc] = [dict(chunk_id=f'{doc}_{section}', doc_id=doc, chunk_type=f'TRIAL_{section}',
                            text=f'{doc} full {section}', metadata={})
                       for section in ['OVERVIEW', 'INCLUSION', 'EXCLUSION']]
        hits.append(SearchResult(chunk_id=f'{doc}_child', doc_id=doc, chunk_type='TRIAL_INCLUSION',
                                 text='matching inclusion', score=1/i,
                                 metadata={'parent_chunk_id': f'{doc}_INCLUSION'}))
    r.vector_store.search.return_value = hits
    r.vector_store.get_chunks_by_doc_id.side_effect = stored.get
    result = r.retrieve('question', top_k=4)
    for doc in stored:
        assert {c['chunk_type'] for c in result.sibling_chunks[doc]} == {'TRIAL_INCLUSION', 'TRIAL_EXCLUSION'}
    context = format_evidence_context(result)
    assert 'full OVERVIEW' not in context
    assert 'NCT00000004 full EXCLUSION' in context


def test_section_list_does_not_fill_remaining_slots_with_unrequested_sections():
    p = validate_plan(QueryPlan(intent='list_exclusion', normalized_query='question'), 'question', VOCAB)
    r = make_retriever(p)
    doc = 'NCT00000001'
    chunks = [dict(chunk_id=f'{doc}_{section}', doc_id=doc, chunk_type=f'TRIAL_{section}',
                   text=f'full {section}', metadata={})
              for section in ['OVERVIEW', 'INCLUSION', 'EXCLUSION']]
    r.vector_store.search.return_value = [SearchResult(**c, score=1) for c in chunks]
    r.vector_store.get_chunks_by_doc_id.return_value = chunks
    result = r.retrieve('question', top_k=6)
    context = format_evidence_context(result)
    assert 'full EXCLUSION' in context
    assert 'full INCLUSION' not in context and 'full OVERVIEW' not in context
