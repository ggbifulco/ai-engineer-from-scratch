"""Overlapping chunks that respect sentences: reference solution"""
def words(sentences):
    return sum(len(s.split()) for s in sentences)


def chunk(sentences, max_words, overlap=0):
    """Group sentences (list of str) into chunks: lists of (first, last_exclusive) sentence positions.

    - add sentences while the chunk stays within max_words; a longer sentence gets a chunk of its own
    - the next chunk starts with as many final sentences as fit in `overlap` words
    - the overlap must leave room for at least one new sentence, and every chunk must make progress
    """
    chunks, start, n = [], 0, len(sentences)
    while start < n:
        end = start + 1
        while end < n and words(sentences[start:end + 1]) <= max_words:
            end += 1
        chunks.append((start, end))
        if end == n:
            break
        back = end
        while back - 1 > start and words(sentences[back - 1:end]) <= overlap and words(sentences[back - 1:end + 1]) <= max_words:
            back -= 1
        start = back
    return chunks


def best_chunk(chunks, answer_sentences):
    """Index of the first chunk containing all the sentence positions of an answer, or None."""
    for i, (a, b) in enumerate(chunks):
        if all(a <= s < b for s in answer_sentences):
            return i
    return None
