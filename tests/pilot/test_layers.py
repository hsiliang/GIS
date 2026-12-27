"""Tiles, map classes, floor areas, roads and heights, all on made-up data."""
import io
import json
import types
import unittest

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from tests.pilot import helpers
from pilot import holdout, layers, survey_fit
from pilot.common import crs, tiles
from pilot.common.dataset import Dataset, feature
from pilot.common.retry import NeedsHuman, RetryableError
from pilot.fetch import tiles as fetch
from pilot.vector import classes, heights, labels, outlines, roads

NET = {"retry": helpers.QUICK, "quiet": {"start": "03:50", "end": "04:20", "timezone": "Asia/Taipei"}}


def png(colour, size=(256, 256)):
    b = io.BytesIO()
    Image.new("RGBA", size, colour).save(b, "PNG")
    return b.getvalue()


class TileTest(helpers.TempCase):
    CFG = {"url": "https://example.invalid/{layer}/{z}/{y}/{x}", "licence": "test", "attribution": "test", "min_interval_s": 0}

    def fetch(self, server, out):
        def attempt(url, part, **kw):
            return server(url, part)
        fetch.fetch_block(None, layer="a", code="A", block=(10, 20), zoom=6, block_zoom=5, out=out, cfg=self.CFG, net=NET,
                          sleep=lambda s: None, log=lambda *a: None, attempt=attempt)

    def test_block_is_stitched_and_missing_tiles_are_recorded(self):
        def server(url, part):
            if url.endswith("/41/21"):
                part.write_bytes(b"")
            else:
                part.write_bytes(png((int(url[-1]) * 10, 0, 0, 255)))
            return {"content-type": "image/png"}
        out = self.tmp / "block_10_20.png"
        self.fetch(server, out)
        self.assertEqual(json.loads(out.with_suffix(".json").read_text())["missing"], [[1, 1]])
        r = tiles.load_layer(self.tmp, (0, 0))
        self.assertEqual(r.array.shape, (512, 512, 4))
        self.assertEqual((r.x0, r.y0, r.missing), (20 * 256, 40 * 256, 1))
        self.assertEqual(r.array[300, 300, 3], 0)
        self.assertFalse(list(self.tmp.glob("*.tiles")))

    def test_an_interrupted_block_goes_on_where_it_stopped(self):
        calls = []

        def server(url, part):
            calls.append(url)
            if len(calls) == 3:
                raise KeyboardInterrupt
            part.write_bytes(png((1, 2, 3, 255)))
            return {"content-type": "image/png"}
        out = self.tmp / "block_10_20.png"
        with self.assertRaises(KeyboardInterrupt):
            self.fetch(server, out)
        self.assertFalse(out.exists())
        self.fetch(server, out)
        self.assertEqual(len(calls), 5)  # 2 good + 1 cut + the 2 that were left
        self.assertTrue(out.exists())

    def test_an_error_page_is_retried_not_stored(self):
        answers = [(b"<html>", {"content-type": "text/html"}), (b"junk", {"content-type": "image/png"}),
                   (png((0, 0, 0, 255)), {"content-type": "image/png"})]

        def attempt(url, part, **kw):
            body, head = answers.pop(0)
            part.write_bytes(body)
            return head
        waits = []
        self.assertTrue(fetch.fetch_tile("u", self.tmp / "t", NET, 0, waits.append, lambda *a: None, attempt))
        self.assertEqual(len(waits), 2)

    def test_damaged_block_is_noticed(self):
        self.fetch(lambda u, p: p.write_bytes(png((9, 9, 9, 255))) and {"content-type": "image/png"}, self.tmp / "block_10_20.png")
        Image.new("RGBA", (512, 512)).save(self.tmp / "block_10_20.png")
        with self.assertRaises(ValueError):
            tiles.load_layer(self.tmp, (0, 0))

    def test_pixels_and_metres_agree(self):
        x, y = crs.to_tm2(helpers.FAKE_LON, helpers.FAKE_LAT)
        px, py = tiles.lonlat_to_pixel(helpers.FAKE_LON, helpers.FAKE_LAT, 19)
        r = tiles.Raster(np.zeros((200, 200)), int(px) - 100, int(py) - 100, 19, (x, y))
        mx, my = r.to_metres(px - r.x0, py - r.y0)
        self.assertAlmostEqual(float(mx), 0, places=4)
        self.assertAlmostEqual(float(my), 0, places=4)
        self.assertAlmostEqual(r.metres_per_pixel, 0.2986 * np.cos(np.radians(helpers.FAKE_LAT)), delta=0.002)

    def test_requested_blocks_do_not_centre_on_the_private_point(self):
        x, y = crs.to_tm2(helpers.FAKE_LON, helpers.FAKE_LAT)
        a = tiles.blocks(crs.Center(x, y, 500), 650, 17)
        b = tiles.blocks(crs.Center(x + 15, y + 15, 500), 650, 17)
        self.assertEqual(set(a), set(b))


class ClassTest(unittest.TestCase):
    def maps(self):
        """Ground | grey line | road | grey line | ground with one building."""
        plain = np.full((200, 300, 4), 255, np.uint8)
        filled = np.full((200, 300, 4), 247, np.uint8)
        filled[:, :, 3] = 255
        plain[:, [100, 200], :3] = 207
        filled[:, 101:200, :3] = 255
        plain[50:150, 220:280, :3] = (233, 226, 233)
        filled[50:150, 220:280, :3] = (234, 227, 234)
        return plain, filled

    def test_road_ground_and_building(self):
        c, mixed = classes.classify(*self.maps())
        self.assertEqual([c[20, x] for x in (50, 150, 250)], [classes.GROUND, classes.ROAD, classes.GROUND])
        self.assertEqual(c[100, 250], classes.BUILDING)
        self.assertEqual(mixed, 0)

    def test_name_printed_on_a_road_does_not_cut_it(self):
        plain, filled = self.maps()
        cv2.putText(filled, "ROAD", (105, 100), 0, 1, (90, 90, 90, 255), 3)
        c, _ = classes.classify(plain, filled)
        self.assertTrue((c[:, 105:195] == classes.ROAD).all())

    def test_icon_on_a_building_is_filled(self):
        plain, filled = self.maps()
        plain[90:102, 240:252, :3] = (30, 90, 200)
        plain[94:98, 244:248, :3] = 255
        c, _ = classes.classify(plain, filled)
        self.assertTrue((c[55:145, 225:275] == classes.BUILDING).all())

    def test_dashed_line_splits_a_row_house(self):
        inside = np.zeros((100, 200), bool)
        inside[20:80, 20:180] = True
        dash = np.zeros((100, 200), np.uint8)
        for y in range(20, 80, 5):
            dash[y:y + 3, 100] = 255
        lab = classes.split_buildings(inside, dash)
        self.assertEqual(lab.max(), 2)
        self.assertTrue((lab[inside] > 0).all())
        self.assertAlmostEqual(np.flatnonzero(lab[50] == lab[50, 30]).max(), 100, delta=1)


class FloorTest(unittest.TestCase):
    def test_stair_head_is_not_a_storey_but_a_tower_is(self):
        codes = {1: {"floors": 5, "structure": "reinforced_concrete"}, 2: {"floors": 6, "structure": "reinforced_concrete"}}
        cfg = {"main_part_share": 0.25, "main_part_m2": 150, "px_m2": 0.07}
        labels_, reg = np.ones((100, 100), np.int32), np.ones((100, 100), np.int32)
        reg[:20, :20] = 2
        self.assertEqual(outlines.floors_per_building(labels_, 1, reg, codes, cfg)[1]["floors"], 5)
        reg[:60, :60] = 2
        self.assertEqual(outlines.floors_per_building(labels_, 1, reg, codes, cfg)[1]["floors"], 6)

    def test_block_moves_as_one_piece_to_the_drawn_walls(self):
        lab = np.zeros((200, 200), np.int32)
        lab[50:120, 40:90], lab[50:120, 90:150] = 1, 2
        cov = outlines.coverage.Coverage(lab)
        ink = np.zeros((200, 200), np.uint8)
        cv2.rectangle(ink, (44, 47), (153, 116), 1)
        moves = outlines.register_blocks(cov, ink > 0, (0,), 6, 0.3)
        self.assertEqual(len(moves), 1)
        self.assertAlmostEqual(moves[0]["shift_px"][0], 4, delta=1)
        self.assertAlmostEqual(moves[0]["shift_px"][1], -3, delta=1)


ROADS = {"gap_min_m": 1.0, "beside_m": 4.0, "facing_max_m": 35, "link_width_m": 5.5, "on_surface_tol_m": 0.5, "section_reach_m": 25, "widest_fill_m": 12, "overlap_m": 2.0,
         "blocked_share": 0.3, "wall_clear_m": 0.1, "close_m": 0.3, "speck_m2": 4}


def way(coords, highway="residential", **tags):
    return types.SimpleNamespace(id=1, highway=highway, tags=tags, coords=coords, nodes=[], line=LineString(coords))


class RoadTest(unittest.TestCase):
    two = unary_union([box(0, 0, 40, 6), box(60, 0, 100, 6)])

    def test_gap_is_bridged_with_the_width_of_the_road_ends(self):
        fills, rec = roads.fill_gaps([way([(0, 2), (100, 2)])], self.two, [], {"default": 5}, ROADS)
        self.assertEqual([r["decision"] for r in rec], ["bridged"])
        out = roads.merge(self.two, fills, [], ROADS)
        self.assertEqual(len(out), 1)
        self.assertAlmostEqual(out[0].area, 600, delta=2)  # the off-centre reference line does not matter
        self.assertAlmostEqual(out[0].symmetric_difference(box(0, 0, 100, 6)).area, 0, delta=2)

    def test_building_in_the_gap_is_reported_not_paved(self):
        fills, rec = roads.fill_gaps([way([(0, 3), (100, 3)])], self.two, [box(42, -5, 58, 12)], {"default": 5}, ROADS)
        self.assertEqual((fills, rec[0]["decision"]), ([], "check_building_on_road"))

    def test_line_drawn_over_houses_finds_the_lane_beside_them(self):
        cross = unary_union([box(-10, -10, 0, 60), box(60, -10, 70, 60)])
        houses = [box(3, 10, 57, 20), box(3, 24, 57, 34)]  # a 4 m lane between two rows
        fills, rec = roads.fill_gaps([way([(-5, 27), (65, 27)])], cross, houses, {"default": 5}, ROADS)
        self.assertEqual(rec[0]["decision"], "bridged_beside_line")
        self.assertAlmostEqual(rec[0]["width_m"], 4, delta=0.2)
        out = roads.merge(cross, fills, houses, ROADS)
        self.assertEqual(len(out), 1)
        self.assertTrue(out[0].buffer(0.2).contains(LineString([(1, 22), (59, 22)])))

    def test_private_access_is_listed_not_paved(self):
        fills, rec = roads.fill_gaps([way([(0, 3), (100, 3)], access="private")], self.two, [], {"default": 5}, ROADS)
        self.assertEqual((fills, rec[0]["decision"]), ([], "left_out_private"))

    def test_road_never_overlaps_a_wall(self):
        wall = box(45, 5, 55, 10)
        fills, _ = roads.fill_gaps([way([(0, 3), (100, 3)])], self.two, [wall], {"default": 5}, ROADS)
        out = roads.merge(self.two, fills, [wall], ROADS)
        self.assertEqual(sum(p.intersection(wall).area for p in out), 0)
        self.assertEqual(len(out), 1)

    def test_crossing_street_is_not_taken_as_width(self):
        cross = box(-3, -50, 3, 50)
        fills, rec = roads.fill_gaps([way([(0, 0), (30, 0)])], cross, [], {"default": 5}, ROADS)
        self.assertEqual(rec[0]["decision"], "extended")
        self.assertAlmostEqual(rec[0]["width_m"], 5, delta=0.3)

    def test_reference_line_beside_the_road_is_no_gap(self):
        fills, rec = roads.fill_gaps([way([(0, 9), (100, 9)])], box(0, 0, 100, 6), [], {"default": 5}, ROADS)
        self.assertEqual((fills, rec), ([], []))

    def test_facing_dead_ends_are_joined_without_any_reference(self):
        fills, rec = roads.facing_ends(self.two, [], ROADS)
        self.assertEqual([r["decision"] for r in rec], ["facing_ends_bridged"])
        self.assertAlmostEqual(unary_union([self.two, *fills]).area, 600, delta=3)
        self.assertEqual(roads.facing_ends(self.two, [box(41, -3, 59, 9)], ROADS)[0], [])

    def test_dead_ends_inside_a_block_are_seen(self):
        block = box(0, 0, 100, 100).difference(box(6, 6, 94, 94))
        lanes = unary_union([block, box(47, 5, 53, 40), box(47, 60, 53, 95)])
        fills, rec = roads.facing_ends(lanes, [], ROADS)
        self.assertEqual([r["length_m"] for r in rec], [20.0])

    def test_parallel_or_distant_ends_are_not_joined(self):
        side = unary_union([box(0, 0, 40, 6), box(0, 20, 40, 26)])
        self.assertEqual(roads.facing_ends(side, [], ROADS), ([], []))
        far = unary_union([box(0, 0, 40, 6), box(100, 0, 140, 6)])
        self.assertEqual(roads.facing_ends(far, [], ROADS), ([], []))

    def test_short_edges_go_only_within_tolerance(self):
        p = Polygon([(0, 0), (10, 0), (10.1, 0.1), (10, 10), (0, 10)])
        self.assertEqual(len(roads.drop_short_edges(p, 0.5, 0.2).exterior.coords), 5)


def permit(**kw):
    return {"number_of_stories": "5", "building_height": "17", "use_of_buildings": "住宅", "date_licensing": "1100102",
            "house_address": "某市某區測試路一段12之3號", **kw}


class HeightTest(unittest.TestCase):
    def test_addresses_and_dates(self):
        self.assertEqual(heights.parse_address("某市某區範例里012鄰測試路一段3巷4弄12之3號"), ("測試路一段", "3", "4", "12", "3"))
        self.assertIsNone(heights.parse_address("某段12地號"))
        self.assertEqual(heights.permit_date("1150105"), "2026-01-05")
        self.assertEqual(heights.permit_date("91/03/09"), "2002-03-09")
        self.assertIsNone(heights.permit_date("0"))

    def test_nonsense_floors_are_not_used(self):
        self.assertIsNone(heights.usable(permit(number_of_stories="270")))
        self.assertIsNone(heights.usable(permit(building_height="0")))
        self.assertEqual(heights.usable(permit()), (5, 17.0))

    def test_floor_table_rises_and_interpolates(self):
        rows = [permit(number_of_stories=str(f), building_height=str(h)) for f, h in ((2, 7), (4, 14), (5, 13.9)) for _ in range(20)]
        rows += [permit(use_of_buildings="工廠", number_of_stories="1", building_height="9")] * 20
        t = heights.FloorHeights(rows)
        self.assertEqual(t.estimate(5, None)[0], 14)
        self.assertEqual(t.estimate(3, "brick")[0], 10.5)
        self.assertEqual(t.estimate(1, "metal")[0], 9)

    def test_same_number_on_another_street_is_not_matched(self):
        streets = {"測試路一段": [LineString([(0, 0), (100, 0)])], "別條路": [LineString([(0, 50), (100, 50)])]}
        near, far = ("12", "3", Point(50, 8)), ("12", "3", Point(50, 45))
        find = lambda p: 1 if p.y < 20 else 2
        got, why = heights.match_permits([permit()], [near, far], streets, find)
        self.assertEqual(list(got), [1])
        got, why = heights.match_permits([permit()], [far], streets, find)
        self.assertEqual((got, why[0]), ({}, "no_label"))

    def test_house_number_labels(self):
        self.assertEqual([x[:2] for x in labels.house_numbers("38之6號")], [("38", "6")])
        two = labels.house_numbers("12號11號")
        self.assertEqual([x[:2] for x in two], [("12", None), ("11", None)])
        self.assertLess(two[0][2], 0.5)
        self.assertGreater(two[1][2], 0.5)
        for text in ("測試路6巷", "71號某某里", "$128號", "9號S號 1號"):
            self.assertEqual(labels.house_numbers(text), [], text)

    def test_section_as_digit_and_missing_district(self):
        self.assertEqual(heights.parse_address("某市某區範例里9鄰測試路2段178號2樓"), ("測試路二段", None, None, "178", None))
        self.assertEqual(heights.parse_address("某市測試街56號2樓"), ("測試街", None, None, "56", None))


class ClipTest(helpers.TempCase):
    def setUp(self):
        super().setUp()
        self.ws = types.SimpleNamespace(work=self.tmp, config={"pilot_id": "P1"})
        info = {"static_class": "fixed", "provenance": [], "footprint_kind": "roof", "base_z": 0, "height": 3, "floors": 1,
                "structure": None, "group_id": None, "tier": None}
        houses = [feature(box(0, 0, 10, 10), building_id="P1-B00001", edge_neighbours=[None, "P1-B00002", None, None], **info),
                  feature(box(10, 0, 20, 10), building_id="P1-B00002", edge_neighbours=[None] * 4, **info)]
        road = [feature(box(-50, -10, 50, -4), road_id="P1-R00001", static_class="fixed", provenance=[])]
        Dataset("t", (0, 0), {"buildings": houses, "road_surface": road}).save(self.tmp / "src")
        self.report = {"status": "ok", "trial": False, "groups_members": [["P1-B00001"]]}

    def area(self):
        (self.tmp / "area").mkdir(exist_ok=True)
        (self.tmp / "area/area.geojson").write_text(json.dumps({"type": "FeatureCollection", "frame": {"offset": [0, 0]}, "features": [
            feature(box(-20, -20, 20, 20), role="area")]}))
        (self.tmp / "area/area_report.json").write_text(json.dumps(self.report))

    def test_whole_buildings_and_cut_road(self):
        self.area()
        layers.clip(self.ws, self.tmp / "src", self.tmp / "out")
        ds = Dataset.load(self.tmp / "out")
        (p, _), = ds.features("buildings")
        self.assertEqual((p["group_id"], p["edge_neighbours"]), ("P1-G00001", [None] * 4))
        self.assertAlmostEqual(sum(g.area for _, g in ds.shapes("road_surface")), 240)

    def test_an_area_that_is_held_back_is_not_used(self):
        self.report["status"] = "needs_user_decision"
        self.area()
        with self.assertRaises(NeedsHuman):
            layers.clip(self.ws, self.tmp / "src", self.tmp / "out")


class SurveyFitTest(unittest.TestCase):
    def test_distance_to_the_drawn_line(self):
        x, y = crs.to_tm2(helpers.FAKE_LON, helpers.FAKE_LAT)
        px, py = (int(v) for v in tiles.lonlat_to_pixel(helpers.FAKE_LON, helpers.FAKE_LAT, 19))
        ink = np.zeros((200, 200), bool)
        ink[100] = True
        r = tiles.Raster(np.zeros((200, 200, 4), np.uint8), px, py, 19, (x, y))
        for rows, want in ((100.5, 0), (104.5, 4 * r.metres_per_pixel)):
            line = LineString(np.column_stack(r.to_metres([50, 150], [rows, rows])))
            self.assertAlmostEqual(float(np.median(survey_fit.distances(line, ink, r))), want, delta=0.05)


class HoldoutTest(unittest.TestCase):
    """The tool that makes the check values. It must not see any layer that is being checked."""

    def test_it_reads_no_modelled_layer(self):
        code = (helpers.ROOT / "scripts/pilot/holdout.py").read_text(encoding="utf-8")
        for word in ("pilot.vector", "pilot.layers", "Dataset", "building_split", "topo1k", "emap_"):
            self.assertNotIn(word, code)

    def test_sample_is_spread_and_repeatable(self):
        ways = [way([(-480, y), (480, y)]) for y in range(-450, 451, 90)]
        a = holdout.sample(ways, (0, 0), 500, 48, 1)
        self.assertEqual(a, holdout.sample(ways, (0, 0), 500, 48, 1))
        self.assertEqual(len(a), 48)
        self.assertGreater(min(np.hypot(p[0] - q[0], p[1] - q[1]) for i, p in enumerate(a) for q in a[:i]), 25)
        for sx in (-1, 1):
            for sy in (-1, 1):
                self.assertGreater(sum(p[0] * sx > 0 and p[1] * sy > 0 for p in a), 6)

    def test_a_reading_keeps_its_place_when_more_map_is_loaded(self):
        rng = np.random.default_rng(1)
        world = cv2.GaussianBlur(rng.integers(0, 255, (400, 400, 3), np.uint8), (0, 0), 3)
        x, y = crs.to_tm2(helpers.FAKE_LON, helpers.FAKE_LAT)
        px, py = (int(v) for v in tiles.lonlat_to_pixel(helpers.FAKE_LON, helpers.FAKE_LAT, 19))
        small = tiles.Raster(world[100:300, 100:300], px + 100, py + 100, 19, (x, y))
        large = tiles.Raster(world, px, py, 19, (x, y))
        _, corner = holdout.crop(small, *(float(v) for v in small.to_metres(100, 100)))
        reading = [{"window": "w01", "building_corners": [[450, 450]], "road_sections": [[[300, 450], [600, 450]]]}]
        unc = {"building_corner": 0.5, "curb": 0.4, "road_width": 0.5}
        a, b = (holdout.to_checks(reading, {"w01": corner}, r, "t", "2024", unc) for r in (small, large))
        self.assertEqual(a, b)
        self.assertLess(np.hypot(*(np.array(a[0]["points"][0]) - np.array(small.to_metres(100, 100)))), 0.8)

    def test_kerb_reading_moves_to_the_edge_but_not_far(self):
        gray = np.full((60, 60), 80, np.uint8)
        gray[:, 30:] = 160
        p, ok = holdout.refine_edge(gray, (29.0, 30.0), (1.0, 0.0))
        self.assertTrue(ok)
        self.assertAlmostEqual(p[0], 30, delta=0.3)
        self.assertEqual(holdout.refine_edge(gray, (20.0, 30.0), (1.0, 0.0)), ((20.0, 30.0), False))


if __name__ == "__main__":
    unittest.main()
