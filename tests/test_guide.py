"""The v1.2 help content must cover every input, dataset and scenario."""
from haematrust.data import FBC_FEATURES, SOURCES
from haematrust.guide import DATASETS, GLOSSARY, INPUT_HELP, PART_DATA, add_tips, data_behind
from haematrust.scenarios import SCENARIOS


def test_every_blood_count_box_has_help():
    assert all(INPUT_HELP.get(f) for f in FBC_FEATURES)


def test_every_dataset_is_documented_with_link_size_and_reason():
    assert set(DATASETS) == set(SOURCES)
    for d in DATASETS.values():
        assert d["link"].startswith("https://") and d["size"] and d["why"] and d["limits"]


def test_every_scenario_names_the_data_behind_it():
    for sc in SCENARIOS.values():
        parts = [k for k in PART_DATA if sc.get(k)]
        assert parts and "https://" in data_behind(parts)


def test_tips_added_once_per_term_and_not_nested():
    out = add_tips("DEFER: unsure. Please defer again. MGUS and M-spike.")
    assert out.count("class='tip'") == 3
    assert all(t in GLOSSARY for t in ("defer", "MGUS", "M-spike"))


def test_tour_embed_shows_player_and_fallback_link():
    from haematrust.guide import tour_embed, TOUR_VIDEO_ID
    html = tour_embed()
    assert TOUR_VIDEO_ID and f"youtube-nocookie.com/embed/{TOUR_VIDEO_ID}" in html
    assert f"https://youtu.be/{TOUR_VIDEO_ID}" in html


def test_tour_embed_hidden_without_video():
    from haematrust.guide import tour_embed
    assert tour_embed("") == ""


def test_why_agents_video_embeds():
    from haematrust.guide import tour_embed, WHY_AGENTS_VIDEO_ID
    assert WHY_AGENTS_VIDEO_ID and WHY_AGENTS_VIDEO_ID in tour_embed(WHY_AGENTS_VIDEO_ID, "Why AI agents")
