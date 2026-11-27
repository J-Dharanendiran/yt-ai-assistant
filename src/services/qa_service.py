"""Answer transcript questions using retrieved chunks as grounded context."""

from __future__ import annotations


def answer_question(
    question: str,
    embedder,
    vector_store,
    ollama_client,
    top_k: int = 4,
) -> dict:
    """Retrieve relevant transcript chunks and generate a grounded answer."""
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise ValueError("Enter a question before submitting.")

    query_embedding = embedder.embed_query(cleaned_question)
    sources = vector_store.search(query_embedding, top_k=top_k)
    if not sources:
        return {
            "answer": "I could not find relevant information in this video's transcript.",
            "sources": [],
        }

    context_parts: list[str] = []
    for index, source in enumerate(sources, start=1):
        start = source.get("start")
        end = source.get("end")
        if start is not None and end is not None:
            time_label = f"{float(start):.1f}s to {float(end):.1f}s"
        else:
            time_label = "timestamp unavailable"
        context_parts.append(
            f"[Source {index} | {time_label}]\n{source.get('text', '')}"
        )

    context = "\n\n".join(context_parts)
    prompt = f"""You are answering a question about one YouTube video's transcript.
Use ONLY the transcript context provided below. Do not use outside knowledge.
If the context does not contain enough information, clearly say that the transcript
is insufficient to answer. Do not guess. When making a factual claim, cite the
supporting source using its label, such as [Source 1].

TRANSCRIPT CONTEXT:
{context}

USER QUESTION:
{cleaned_question}

ANSWER:"""

    answer = ollama_client.generate(prompt, temperature=0.1)
    return {"answer": answer, "sources": sources}
