from driftsense.data.drain import WILDCARD, Drain


def test_similar_messages_share_a_template():
    drain = Drain(sim_th=0.5).fit(
        [
            "PacketResponder <NUM> for block <BLK> terminating",
            "PacketResponder <NUM> for block <BLK> terminating",
            "Receiving block <BLK> src: /<IP> dest: /<IP>",
        ]
    )
    assert len(drain.clusters) == 2
    assert drain.clusters[0].size == 2


def test_differing_token_becomes_wildcard():
    drain = Drain(sim_th=0.5).fit(
        ["Deleting block <BLK> file alpha", "Deleting block <BLK> file beta"]
    )
    assert len(drain.clusters) == 1
    assert drain.clusters[0].template == f"Deleting block <BLK> file {WILDCARD}"


def test_match_is_read_only_and_returns_none_for_unseen():
    drain = Drain().fit(["Receiving block <BLK> src: /<IP> dest: /<IP>"])
    before = len(drain.clusters)

    assert drain.match("Receiving block <BLK> src: /<IP> dest: /<IP>") is not None
    assert drain.match("A completely new message nobody has seen") is None
    assert drain.match("Receiving block <BLK> src: /<IP>") is None  # different length
    assert len(drain.clusters) == before  # match() never learns


def test_match_respects_wildcards():
    drain = Drain(sim_th=0.5).fit(
        ["Deleting block <BLK> file alpha", "Deleting block <BLK> file beta"]
    )
    assert drain.match("Deleting block <BLK> file gamma") is drain.clusters[0]


def test_different_leading_words_never_merge():
    # The first (depth - 2) words choose the tree branch, so "succeeded" vs "failed"
    # (word 2) are never compared and always stay separate templates.
    drain = Drain(sim_th=0.1).fit(
        ["Verification succeeded for <BLK>", "Verification failed for <BLK>"]
    )
    assert len(drain.clusters) == 2


def test_sim_th_controls_merging_of_later_words():
    messages = [
        "Got exception while serving <BLK> to /<IP>",
        "Got exception while reading <BLK> to /<IP>",
    ]  # 6 of 7 words equal -> similarity 0.857
    assert len(Drain(sim_th=0.5).fit(messages).clusters) == 1
    assert len(Drain(sim_th=0.9).fit(messages).clusters) == 2
