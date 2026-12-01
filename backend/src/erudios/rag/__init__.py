"""Personalized Conversational RAG package for mini-erudios."""

from erudios.rag.chunking import DocumentChunk, chunk_document
from erudios.rag.retriever import RetrievedChunk, build_retrieval_query, retrieve_relevant_chunks
from erudios.rag.service import RAGResponse, SourceCitation, answer_question

__all__ = [
    "DocumentChunk",
    "RAGResponse",
    "RetrievedChunk",
    "SourceCitation",
    "answer_question",
    "build_retrieval_query",
    "chunk_document",
    "retrieve_relevant_chunks",
]
