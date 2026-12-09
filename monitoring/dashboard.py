"""Measured dashboard data, with explicit absence of quality labels."""
from monitoring.metrics import collect_document_metrics


def build_dashboard_data(processed_root='data/processed/pdf', store=None):
    return {
        'document_metrics': collect_document_metrics(processed_root),
        'request_metrics': store.metrics() if store else {'note': 'Unavailable: no UI store supplied.'},
        'retrieval_metrics': {'note': 'Quality unavailable until a labeled retrieval evaluation set is supplied.'},
        'llm_metrics': {'note': 'Quality unavailable until answer annotations are collected.'},
    }
