import httpx, pytest, respx
from cardlab.collect import CallLedger, DailyCapReached, EbayClient, image_urls, parse_descriptors, parse_summary

TOKEN = "https://api.ebay.com/identity/v1/oauth2/token"
SEARCH = "https://api.ebay.com/buy/browse/v1/item_summary/search"
CARD = {"card_id": "sv01-253", "set_id": "sv01", "local_id": "253", "name": "Miraidon ex"}
ITEM = {"itemId": "v1|366749903594|0", "legacyItemId": "366749903594", "title": "Miraidon ex 253/198 Hyper Rare",
        "image": {"imageUrl": "https://i.ebayimg.com/images/g/aaa/s-l500.jpg"},
        "additionalImages": [{"imageUrl": "https://i.ebayimg.com/images/g/bbb/s-l225.jpg"}],
        "price": {"value": "12.50", "currency": "USD"}, "seller": {"username": "s1"}, "buyingOptions": ["FIXED_PRICE"]}
GRADED = {"conditionDescriptors": [
    {"name": "Professional Grader", "values": [{"content": "Professional Sports Authenticator (PSA)"}]},
    {"name": "Grade", "values": [{"content": "9"}]},
    {"name": "Certification Number", "values": [{"content": "12345678"}]}]}
RAW = {"conditionDescriptors": [{"name": "Card Condition", "values": [{"content": "Lightly Played (Excellent)"}]}]}


@respx.mock
def test_token_is_fetched_once_and_calls_are_counted(tmp_path):
    token = respx.post(TOKEN).mock(return_value=httpx.Response(200, json={"access_token": "t", "expires_in": 7200}))
    search = respx.get(url__startswith=SEARCH).mock(return_value=httpx.Response(200, json={"itemSummaries": [ITEM]}))
    ledger = CallLedger(tmp_path / "ledger.json", daily_cap=2)
    client = EbayClient("id", "secret", ledger)
    client.search("Miraidon ex 253"); client.search("Miraidon ex 253", offset=200)
    assert token.call_count == 1 and search.call_count == 2 and ledger.used_today() == 2
    req = search.calls[0].request
    assert req.headers["X-EBAY-C-MARKETPLACE-ID"] == "EBAY_US" and req.url.params["category_ids"] == "183454"
    with pytest.raises(DailyCapReached):
        client.search("Miraidon ex 253")
    assert search.call_count == 2 and CallLedger(tmp_path / "ledger.json", daily_cap=2).used_today() == 2


def test_summary_becomes_one_row_per_image_at_full_size():
    rows = parse_summary(ITEM, CARD)
    assert [r["position"] for r in rows] == [0, 1]
    assert rows[0]["url"].endswith("/aaa/s-l1600.jpg") and rows[1]["url"].endswith("/bbb/s-l1600.jpg")
    assert (rows[0]["source"], rows[0]["item_id"], rows[0]["item_group"]) == ("ebay_browse", "366749903594", "366749903594")
    assert (rows[0]["match_confidence"], rows[0]["price"], rows[0]["seller"], rows[0]["grade_source"]) == ("high", 12.5, "s1", "none")
    assert image_urls({"image": {"imageUrl": "https://i.ebayimg.com/x/s-l500.jpg"}}) == ["https://i.ebayimg.com/x/s-l1600.jpg"]


def test_title_number_decides_match_confidence():
    assert parse_summary({**ITEM, "title": "Miraidon ex 081/198"}, CARD)[0]["match_confidence"] == "mismatch"
    assert parse_summary({**ITEM, "title": "Miraidon ex gold"}, CARD)[0]["match_confidence"] == "no_number"


def test_descriptors_give_grades_certs_and_raw_condition():
    assert parse_descriptors(GRADED) == {"grader": "PSA", "grade": 9.0, "psa_cert": "12345678", "raw_condition": None}
    assert parse_descriptors(RAW) == {"grader": None, "grade": None, "psa_cert": None, "raw_condition": "Lightly Played (Excellent)"}
    assert parse_descriptors({}) == {"grader": None, "grade": None, "psa_cert": None, "raw_condition": None}
    row = parse_summary({**ITEM, **GRADED}, CARD)[0]
    assert (row["grader"], row["grade_raw"], row["grade_source"], row["psa_cert"]) == ("PSA", 9.0, "descriptor", "12345678")
