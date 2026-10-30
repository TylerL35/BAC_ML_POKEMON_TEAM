import cv2
import numpy as np

from cardprep.blur import score_blur
from cardprep.center import center_on_canvas
from cardprep.crop import crop_content


def _textured_card(h, w, seed=0):
    rng = np.random.default_rng(seed)
    card = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    return cv2.GaussianBlur(card, (3, 3), 0)


def _scene(bg=(235, 235, 235)):
    img = np.full((1200, 1600, 3), bg, dtype=np.uint8)
    img[300:860, 400:800] = _textured_card(560, 400, 1)
    img[350:910, 900:1300] = _textured_card(560, 400, 2)
    return img


def test_crop_finds_content_box():
    res = crop_content(_scene(), margin_frac=0.0)
    x0, y0, x1, y1 = res.box
    assert res.status == "cropped"
    assert abs(x0 - 400) <= 10 and abs(y0 - 300) <= 10
    assert abs(x1 - 1300) <= 10 and abs(y1 - 910) <= 10


def test_crop_white_card_on_white_background():
    img = np.full((800, 800, 3), 245, dtype=np.uint8)
    img[200:600, 250:550] = 250  # nearly invisible fill
    cv2.rectangle(img, (250, 200), (549, 599), (60, 60, 60), 2)  # card edge
    cv2.putText(img, "HP 120", (280, 260), cv2.FONT_HERSHEY_SIMPLEX, 1, (30, 30, 30), 2)
    res = crop_content(img, margin_frac=0.0)
    x0, y0, x1, y1 = res.box
    assert res.status == "cropped"
    assert abs(x0 - 250) <= 8 and abs(y0 - 200) <= 8 and abs(x1 - 550) <= 8 and abs(y1 - 600) <= 8


def test_crop_busy_full_frame_keeps_whole_image():
    img = np.random.default_rng(0).integers(0, 255, (600, 800, 3), dtype=np.uint8)
    res = crop_content(img)
    assert res.status in ("full_frame", "fallback")
    assert res.box == (0, 0, 800, 600)


def test_crop_gradient_background():
    # mild vignette on a dark backdrop, like a lightbox photo (strong falloffs beyond
    # color_tol end up "full_frame" - safer than a floating fill that cuts into cards)
    yy, xx = np.mgrid[0:1000, 0:800]
    r = np.hypot(yy - 500, xx - 400) / 640
    img = np.repeat((70 - 12 * r).clip(0, 255).astype(np.uint8)[..., None], 3, axis=2)
    img[250:750, 250:550] = _textured_card(500, 300, 3)
    res = crop_content(img, margin_frac=0.0)
    x0, y0, x1, y1 = res.box
    assert res.status == "cropped"
    assert abs(x0 - 250) <= 10 and abs(y0 - 250) <= 10 and abs(x1 - 550) <= 10 and abs(y1 - 750) <= 10


def test_center_constant_size_and_centered():
    for h, w in [(2000, 900), (300, 500), (1024, 1024)]:
        crop = np.full((h, w, 3), 255, dtype=np.uint8)
        res = center_on_canvas(crop, 1024, (0, 0, 0))
        assert res.image.shape == (1024, 1024, 3)
        ys, xs = np.nonzero(res.image[:, :, 0])
        assert abs(xs.mean() - 511.5) <= 1 and abs(ys.mean() - 511.5) <= 1
        assert res.scale <= 1.0


def test_center_never_upscales():
    res = center_on_canvas(np.zeros((200, 100, 3), dtype=np.uint8), 1024)
    assert res.scale == 1.0


def test_blur_score_decreases_with_blur():
    sharp = _scene()[300:910, 400:1300]
    scores = [score_blur(cv2.GaussianBlur(sharp, (0, 0), s) if s else sharp).lap_var for s in (0, 1, 2, 4, 8)]
    assert all(a > b for a, b in zip(scores, scores[1:]))
    assert not score_blur(sharp).is_blurry
    assert score_blur(cv2.GaussianBlur(sharp, (0, 0), 8)).is_blurry
