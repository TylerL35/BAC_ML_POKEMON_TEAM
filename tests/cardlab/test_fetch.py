import cv2, httpx, respx
from cardlab.config import Settings
from cardlab.fetch import FETCH_LOG_COLUMNS, fetch_urls
from tests.cardlab.synth import render_card

JPEG = cv2.imencode(".jpg", render_card(height_px=400))[1].tobytes()
U = "https://i.ebayimg.com/images/g/{}/s-l1600.jpg"


@respx.mock
def test_fetch_keeps_every_url_and_explains_failures(tmp_path):
    respx.get(U.format("ok")).mock(return_value=httpx.Response(200, content=JPEG))
    respx.get(U.format("gone")).mock(return_value=httpx.Response(404))
    respx.get(U.format("html")).mock(return_value=httpx.Response(200, content=b"<html>ended</html>"))
    respx.get(U.format("empty")).mock(return_value=httpx.Response(200, content=b""))
    s = Settings(_env_file=None, data_root=tmp_path)
    log = fetch_urls([U.format(k) for k in ["ok", "gone", "html", "empty"]], s)
    assert list(log.columns) == FETCH_LOG_COLUMNS and len(log) == 4
    by = log.set_index("url").status.to_dict()
    assert by == {U.format("ok"): "ok", U.format("gone"): "http_404", U.format("html"): "not_image", U.format("empty"): "zero_bytes"}
    ok = log[log.status == "ok"].iloc[0]
    assert (s.photos_dir / f"{ok.sha256}.jpg").exists() and len(ok.phash) == 16 and (ok.src_w, ok.src_h) == (286, 400)


@respx.mock
def test_fetch_is_resumable(tmp_path):
    route = respx.get(U.format("ok")).mock(return_value=httpx.Response(200, content=JPEG))
    s = Settings(_env_file=None, data_root=tmp_path)
    fetch_urls([U.format("ok")], s); fetch_urls([U.format("ok")], s)
    assert route.call_count == 1
