"""Overlapping chunks that respect sentences

Instructions in README.md. Check your work with: python learn.py check 14
"""
def words(sentences):
    return sum(len(s.split()) for s in sentences)


def chunk(sentences, max_words, overlap=0):
    """Group sentences (list of str) into chunks: lists of (first, last_exclusive) sentence positions.

    - add sentences while the chunk stays within max_words; a longer sentence gets a chunk of its own
    - the next chunk starts with as many final sentences as fit in `overlap` words
    - the overlap must leave room for at least one new sentence, and every chunk must make progress
    """
    raise NotImplementedError("your turn")


def best_chunk(chunks, answer_sentences):
    """Index of the first chunk containing all the sentence positions of an answer, or None."""
    raise NotImplementedError("your turn")
