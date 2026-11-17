import cv2, httpx, pandas as pd, pytest, respx
from cardlab.collect import CallLedger, EbayClient
from cardlab.config import Settings
from cardlab.score_listing import parse_listing_ref, resolve_card, score_listing, score_photos
from cardlab.scorer import train
from tests.cardlab.synth import place, render_card, to_asset, two_cards
from tests.cardlab.test_scorer import _manifest

KEYS = {"score", "interval", "trained_range", "can_tell", "reason", "label_basis", "regions", "centering", "holder", "card_id", "in_scope"}
CARDS = pd.DataFrame({"card_id": ["sv01-253"], "set_id": ["sv01"], "local_id": ["253"], "name": ["Miraidon ex"]})


@pytest.fixture
def env(tmp_path):
    s = Settings(_env_file=None, data_root=tmp_path)
    (s.pristine_dir / "sv01").mkdir(parents=True)
    cv2.imwrite(str(s.pristine_dir / "sv01" / "253.webp"), to_asset(render_card()))
    return s, train(_manifest(), s)


def test_refs_and_card_resolution():
    assert parse_listing_ref("366749903594") == parse_listing_ref("v1|366749903594|0") == "366749903594"
    assert parse_listing_ref("https://www.ebay.com/itm/366749903594?nordt=true") == "366749903594"
    with pytest.raises(ValueError):
        parse_listing_ref("miraidon")
    assert resolve_card("Miraidon ex 253/198 Hyper Rare", CARDS) == "sv01-253"
    assert resolve_card("Charizard 4/102", CARDS) is None and resolve_card(None, CARDS) is None


def test_scores_a_good_listing_with_every_output_field(env):
    s, bundle = env
    out = score_photos([place(render_card()).image], "Miraidon ex 253/198", bundle, s, CARDS)
    assert set(out) == KEYS and out["can_tell"] and 7.0 <= out["score"] <= 10.0
    assert out["card_id"] == "sv01-253" and out["in_scope"] and set(out["centering"]) == {"lr", "tb"}
    assert out["trained_range"] == (7.0, 10.0) and out["label_basis"] == [1] and out["holder"] == "none"


def test_unrecognised_card_is_scored_without_centering_and_flagged(env):
    s, bundle = env
    out = score_photos([place(render_card()).image], "Charizard 4/102", bundle, s, CARDS)
    assert out["in_scope"] is False and out["card_id"] is None and out["centering"] == {"unmeasurable": "no_frame"}
    assert out["can_tell"] is True


def test_cannot_tell_from_a_small_photo_or_a_lot(env):
    s, bundle = env
    small = score_photos([place(render_card(height_px=500), canvas=(900, 900)).image], "Miraidon ex 253/198", bundle, s, CARDS)
    assert small["can_tell"] is False and small["score"] is None and "resolution" in small["reason"]
    lot = score_photos([two_cards()], "Miraidon ex 253/198 lot", bundle, s, CARDS)
    assert lot["can_tell"] is False and lot["score"] is None and "multi_card" in lot["reason"]
    assert score_photos([], "x", bundle, s, CARDS)["reason"] == "no photos"


def test_lot_title_refuses_to_score(env):
    s, bundle = env
    out = score_photos([place(render_card()).image], "Miraidon ex 253/198 lot of 3", bundle, s, CARDS)
    assert out["can_tell"] is False and out["score"] is None and out["interval"] is None
    assert out["reason"].startswith("lot listing")


@respx.mock
def test_score_listing_fetches_the_gallery(env, tmp_path):
    s, bundle = env
    jpeg = cv2.imencode(".jpg", place(render_card()).image)[1].tobytes()
    respx.post("https://api.ebay.com/identity/v1/oauth2/token").mock(return_value=httpx.Response(200, json={"access_token": "t", "expires_in": 7200}))
    respx.get(url__startswith="https://api.ebay.com/buy/browse/v1/item/get_item_by_legacy_id").mock(return_value=httpx.Response(200, json={
        "title": "Miraidon ex 253/198", "image": {"imageUrl": "https://i.ebayimg.com/a/s-l500.jpg"},
        "additionalImages": [{"imageUrl": "https://i.ebayimg.com/b/s-l500.jpg"}]}))
    photos = respx.get(url__regex=r"https://i\.ebayimg\.com/[ab]/s-l1600\.jpg").mock(return_value=httpx.Response(200, content=jpeg))
    out = score_listing("366749903594", bundle, s, EbayClient("id", "secret", CallLedger(tmp_path / "l.json", 10)))
    assert photos.call_count == 2 and set(out) == KEYS and out["can_tell"]
