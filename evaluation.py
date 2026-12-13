def precision_at_k(similarity, labels, song_index, k=2):

    scores = similarity[song_index]

    sorted_index = scores.argsort()[::-1]

    rec = sorted_index[1:k+1]

    relevant = 0

    for r in rec:
        if labels[r] == labels[song_index]:
            relevant += 1

    return relevant/k


def recall_at_k(similarity, labels, song_index, k=2):

    scores = similarity[song_index]

    sorted_index = scores.argsort()[::-1]

    rec = sorted_index[1:k+1]

    total = labels.count(labels[song_index]) - 1

    relevant = 0

    for r in rec:
        if labels[r] == labels[song_index]:
            relevant += 1

    return relevant/total