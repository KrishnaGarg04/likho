import numpy as np
import pytest
from PIL import Image

from likho.place import pick_ink_color, place_text, quad_size
from likho.region import find_text_area, mask_from_corners, order_corners, quad_from_mask

SIZE = (640, 480)
QUAD = np.array([[150, 120], [500, 90], [520, 260], [140, 280]], np.float32)  # tilted board


def surface(value=(225, 215, 190)):
    img = np.full((SIZE[1], SIZE[0], 3), 90, np.uint8)
    img[np.asarray(mask_from_corners(QUAD, SIZE)) > 0] = value
    return Image.fromarray(img)


def test_order_corners_any_input_order():
    shuffled = QUAD[[2, 0, 3, 1]]
    assert np.allclose(order_corners(shuffled), QUAD)


def test_quad_from_mask_recovers_corners():
    found = quad_from_mask(mask_from_corners(QUAD, SIZE))
    assert np.abs(found - QUAD).max() <= 3


def test_quad_from_mask_merges_separate_strokes():
    # two brush strokes, one per line of old lettering, plus a stray speck
    m = np.zeros((400, 600), np.uint8)
    m[100:160, 150:450] = 255  # line 1
    m[190:240, 220:380] = 255  # line 2, a separate blob
    m[380:383, 10:13] = 255  # speck: ignored
    quad = quad_from_mask(m)
    xs, ys = quad[:, 0], quad[:, 1]
    assert ys.min() <= 102 and ys.max() >= 238  # covers both lines
    assert xs.min() <= 152 and xs.max() >= 448
    assert ys.max() < 300 and xs.min() > 100  # but not the speck


def test_quad_from_mask_rejects_empty():
    with pytest.raises(ValueError):
        quad_from_mask(Image.new("L", SIZE, 0))


def test_find_text_area_mask_mode():
    area = find_text_area(surface(), mask=mask_from_corners(QUAD, SIZE))
    assert np.abs(area.corners - QUAD).max() <= 3


def test_quad_size():
    w, h = quad_size(QUAD)
    assert 370 <= w <= 385 and 165 <= h <= 175


def test_ink_contrasts_with_surface():
    light = pick_ink_color(surface((230, 230, 220)), QUAD)
    dark = pick_ink_color(surface((30, 40, 60)), QUAD)
    assert sum(light) < 150 and sum(dark) > 600


def test_text_lands_inside_quad_only():
    img = surface()
    placed = place_text(img, "शर्मा जनरल स्टोर", QUAD)
    ink = np.asarray(placed.text_mask) > 20
    inside = np.asarray(mask_from_corners(QUAD, SIZE)) > 0
    assert ink.sum() > 2000  # there is real text
    assert not (ink & ~inside).any()  # and none of it spills off the board
    before, after = np.asarray(img), np.asarray(placed.image)
    assert np.array_equal(before[~inside], after[~inside])  # the rest of the image is untouched


def test_text_respects_margin():
    placed = place_text(surface(), "नमस्ते", QUAD, margin=0.2)
    _ys, xs = np.nonzero(np.asarray(placed.text_mask) > 20)
    assert xs.min() > QUAD[:, 0].min() + 40 and xs.max() < QUAD[:, 0].max() - 40


def test_lighting_follows_surface():
    # Board brighter on the left than the right: the ink should follow.
    img = np.asarray(surface()).astype(np.float32)
    ramp = np.linspace(1.15, 0.6, SIZE[0])[None, :, None]
    lit = Image.fromarray(np.clip(img * ramp, 0, 255).astype(np.uint8))
    placed = place_text(lit, "क ख ग घ ङ च छ ज", QUAD, color=(200, 40, 40))
    out = np.asarray(placed.image).astype(np.float32)
    ink = np.asarray(placed.text_mask) > 200
    cols = np.nonzero(ink)[1]
    left = ink & (np.arange(SIZE[0])[None, :] < np.percentile(cols, 25))
    right = ink & (np.arange(SIZE[0])[None, :] > np.percentile(cols, 75))
    assert out[left][:, 0].mean() > out[right][:, 0].mean() + 20


def test_auto_finder_parks_models_on_cpu():
    from likho.region import AutoRegionFinder

    class FakeModel:
        def __init__(self):
            self.where = []

        def to(self, device):
            self.where.append(device)
            return self

    finder = AutoRegionFinder(device="cuda:fake")
    model = FakeModel()
    with finder._on_device(model) as m:
        assert m.where == ["cuda:fake"]  # on the GPU while running
    assert model.where == ["cuda:fake", "cpu"]  # back on the CPU afterwards

    keep = AutoRegionFinder(device="cuda:fake", keep_on_gpu=True)
    model2 = FakeModel()
    with keep._on_device(model2):
        pass
    assert model2.where == ["cuda:fake"]


def test_clear_surface_removes_fake_letters_only_inside():
    from likho.place import clear_surface

    img = np.asarray(surface()).copy()
    rng = np.random.default_rng(1)
    for _ in range(40):  # scribble dark "fake letters" on the board
        x, y = int(rng.integers(200, 460)), int(rng.integers(140, 230))
        img[y:y + 12, x:x + 3] = 20
    scribbled = Image.fromarray(img)
    cleared = clear_surface(scribbled, QUAD)
    inside = np.asarray(mask_from_corners(QUAD, SIZE)) > 0
    before, after = np.asarray(scribbled).astype(float), np.asarray(cleared).astype(float)
    assert after[inside].std(axis=0).mean() < before[inside].std(axis=0).mean() / 3  # scribbles gone
    assert np.array_equal(before[~inside], after[~inside])  # nothing outside changes
    assert np.array_equal(np.asarray(clear_surface(scribbled, QUAD)), after)  # repeatable


def test_auto_finder_falls_back_to_other_words():
    from likho.region import AutoRegionFinder

    scores = {"signboard": None, "sign board": None, "sign": ([0, 0, 50, 50], 0.25),
              "board": ([10, 10, 300, 120], 0.5), "banner": ([0, 0, 9, 9], 0.9)}
    asked = []

    finder = AutoRegionFinder(device="cpu")

    def fake_detect(image, word):
        asked.append(word)
        return scores.get(word)

    finder.detect = fake_detect
    _box, score, word = finder.find_box(Image.new("RGB", SIZE), "signboard")
    assert word == "board" and score == 0.5
    assert asked == ["signboard", "sign board", "sign", "board"]  # stopped once a good box was found


def test_rank_prefers_wide_high_boxes_on_near_ties():
    from likho.region import rank_surface

    board = rank_surface([50, 40, 600, 140], 0.40, SIZE)  # wide, near the top
    window = rank_surface([300, 200, 420, 400], 0.44, SIZE)  # squarish, lower down, slightly higher score
    assert board > window
    assert rank_surface([0, 0, 10, 10], 0.9, SIZE) > board  # a much more confident box still wins


def test_square_panel_gets_bigger_multiline_text():
    panel = np.array([[200, 100], [400, 100], [400, 300], [200, 300]], np.float32)
    img = Image.fromarray(np.full((SIZE[1], SIZE[0], 3), 200, np.uint8))
    one = place_text(img, "श्री गणेश मेडिकल", panel, max_lines=1)
    multi = place_text(img, "श्री गणेश मेडिकल", panel)
    ink_rows = lambda p: np.nonzero((np.asarray(p.text_mask) > 20).any(axis=1))[0]
    assert np.ptp(ink_rows(multi)) > 1.8 * np.ptp(ink_rows(one))  # text block is much taller


def test_order_corners_rotated_45_degrees_gives_four_distinct_points():
    diamond = np.array([[300, 100], [400, 200], [300, 300], [200, 200]], np.float32)
    ordered = order_corners(diamond)
    assert len({tuple(p) for p in ordered.tolist()}) == 4


def test_sliver_mask_from_sam_falls_back_to_detector_box():
    from likho.region import AutoRegionFinder

    finder = AutoRegionFinder(device="cpu")
    box = [60.0, 40.0, 580.0, 150.0]
    finder.find_box = lambda image, query: (box, 0.6, "label")
    sliver = Image.new("L", SIZE, 0)
    sliver.paste(255, (60, 90, 580, 91))  # a 1-px-tall "surface", as SAM produced on prompt 9
    finder.segment = lambda image, b: sliver
    area = finder(Image.new("RGB", SIZE), "label")
    assert np.allclose(area.corners, [[60, 40], [580, 40], [580, 150], [60, 150]])


def test_hopelessly_thin_surface_raises_surface_error():
    from likho.region import AutoRegionFinder, SurfaceError

    finder = AutoRegionFinder(device="cpu")
    finder.find_box = lambda image, query: ([60.0, 90.0, 580.0, 92.0], 0.6, "label")
    finder.segment = lambda image, b: Image.new("L", SIZE, 0)
    with pytest.raises(SurfaceError):
        finder(Image.new("RGB", SIZE), "label")


def test_pipeline_reports_too_small_surface_instead_of_crashing():
    from likho.pipeline import Pipeline
    from likho.region import SurfaceError

    tiny = np.array([[100, 100], [114, 100], [114, 114], [100, 114]], np.float32)
    mask = mask_from_corners(tiny, SIZE)
    pipe = Pipeline(verify=False, blender=lambda im, m, p="", strength=0, seed=0: im)
    with pytest.raises(SurfaceError):  # SurfaceError is a LookupError, so callers can catch either
        pipe("गुप्ता मिष्ठान्न भंडार और भी बहुत लंबा नाम", image=surface(), mask=mask)


def test_large_design_keeps_its_edges_and_text_stays_modest():
    rng = np.random.default_rng(3)
    design = Image.fromarray(rng.integers(0, 255, (SIZE[1], SIZE[0], 3), dtype=np.uint8))  # a busy poster
    whole = np.array([[5, 5], [635, 5], [635, 475], [5, 475]], np.float32)
    placed = place_text(design, "ईद मुबारक", whole, clear=True)
    before, after = np.asarray(design), np.asarray(placed.image)
    corner = (slice(0, 40), slice(0, 60))
    assert np.array_equal(before[corner], after[corner])  # the design around the text survives
    cols = np.nonzero((np.asarray(placed.text_mask) > 20).any(axis=0))[0]
    assert np.ptp(cols) <= 0.6 * 630  # text takes at most ~55-60% of the width


def test_skewed_mask_falls_back_to_rotated_rectangle():
    from likho.region import max_corner_skew

    m = np.zeros((SIZE[1], SIZE[0]), np.uint8)
    import cv2

    cv2.fillConvexPoly(m, np.array([[100, 100], [500, 120], [520, 300], [300, 160]], np.int32), 255)  # ragged
    quad = quad_from_mask(Image.fromarray(m))
    assert max_corner_skew(quad) <= 25.5
