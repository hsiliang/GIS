"""Task T10: OSM, 20 m DEM, utility poles and building permits.

Every raw file stays under data/raw/p1/ with a .source.json record beside it.
Only OSM needs a location, and it only ever gets the outward-rounded box.
"""
import csv
import json
import urllib.parse
import zipfile

from ..common.crs import fetch_bbox
from ..common.download import download
from ..common.retry import PermanentError, RetryableError
from ..common.runner import Step

OSM_FILTERS = (
    'way["highway"]', 'way["building"]', 'relation["building"]', 'way["building:part"]', 'nwr["man_made"]',
    'nwr["power"]', 'node["highway"]', 'node["natural"="tree"]', 'way["natural"]', 'way["waterway"]',
    'way["barrier"]', 'way["landuse"]', 'way["leisure"]', 'way["railway"]', 'nwr["amenity"="parking"]',
)


def overpass_query(bbox, timeout=180):
    box = ",".join(f"{v:.2f}" for v in bbox)
    return f"[out:json][timeout:{timeout}];(" + "".join(f"{f}({box});" for f in OSM_FILTERS) + ");out body geom;"


def check_overpass(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        # Overpass answers "too busy" as an HTML page with status 200.
        raise RetryableError("the map server did not return JSON") from None
    if data.get("remark"):
        raise RetryableError("the map server stopped early (time or memory limit)")
    if not data.get("elements"):
        raise PermanentError("the map server returned no objects")


def check_csv(required):
    def check(path):
        with open(path, encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, [])
            missing = set(required) - set(header)
            if missing:
                raise PermanentError(f"columns missing: {sorted(missing)}")
            if next(reader, None) is None:
                raise PermanentError("the table is empty")
    return check


def check_zip(path):
    try:
        with zipfile.ZipFile(path) as z:
            bad = z.testzip()
    except zipfile.BadZipFile:
        raise PermanentError("not a zip file") from None
    if bad:
        raise RetryableError("the zip file is damaged")


def drop_columns(names):
    """Copy a CSV without personal columns. A renamed column is an error, not a silent pass."""
    def transform(src, dst):
        with open(src, encoding="utf-8-sig", newline="") as fin, open(dst, "w", encoding="utf-8", newline="") as fout:
            reader = csv.reader(fin)
            header = next(reader)
            missing = set(names) - set(header)
            if missing:
                raise PermanentError(f"personal columns not found, so nothing was kept: {sorted(missing)}")
            keep = [i for i, h in enumerate(header) if h not in names]
            writer = csv.writer(fout, lineterminator="\n")
            writer.writerow([header[i] for i in keep])
            for n, row in enumerate(reader, 2):
                if len(row) != len(header):
                    raise PermanentError(f"line {n} has {len(row)} fields instead of {len(header)}")
                writer.writerow([row[i] for i in keep])
    return transform


def find_in_index(path, match):
    """The one download address in the DEM index whose title contains `match`."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        found = [r["連結網址"] for r in csv.DictReader(f) if match in r["圖資名稱"]]
    if len(found) != 1:
        raise PermanentError(f"{len(found)} entries match in the DEM index, expected 1")
    u = urllib.parse.urlsplit(found[0].strip())
    if u.scheme != "https" or not (u.hostname or "").endswith(".tgos.tw"):
        raise PermanentError("the DEM index points to an unexpected host")
    return urllib.parse.urlunsplit(u._replace(path=urllib.parse.quote(urllib.parse.unquote(u.path))))


def steps(ws, center, sleep=None, log=print):
    """The four download steps. Give them to Runner.run one by one."""
    src, net = ws.config["sources"], ws.config["network"]
    extra = {} if sleep is None else {"sleep": sleep}

    def get(sid, dest, url=None, **kw):
        s = src[sid]
        return download(url or s["url"], dest, source_id=sid, licence=s["licence"], attribution=s["attribution"],
                        policy=net["retry"], min_interval=net["min_interval_s"],
                        on_wait=lambda d, e: log(f"      {sid}: {e}; next try in {d:.0f} s"), **extra, **kw)

    cfg = ws.config["area"]
    query = overpass_query(fetch_bbox(center, cfg["fetch_margin_m"], cfg["bbox_step_deg"]))
    osm_file = ws.raw / "osm/osm.json"
    index, dem = ws.raw / "dem20/index.csv", ws.raw / "dem20/dem20.zip"
    poles, permits = ws.raw / "taipower_poles/poles.csv", ws.raw / "building_permits/permits.csv"

    def fetch_dem(ctx):
        get("dem20", index, check=check_csv(["圖資名稱", "連結網址"]))
        get("dem20", dem, find_in_index(index, src["dem20"]["index_match"]), check=check_zip, min_bytes=100_000)

    def step(name, run, files, **params):
        outs = [p for f in files for p in (f, f.with_name(f.name + ".source.json"))]
        return Step(f"fetch/{name}", run, outs, params={"source": src[name], **params}, network=True)

    return [
        step("osm", lambda ctx: get("osm", osm_file, data={"data": query}, check=check_overpass, max_time=300),
             [osm_file], query=query),
        step("dem20", fetch_dem, [index, dem]),
        step("taipower_poles", lambda ctx: get("taipower_poles", poles, min_bytes=1_000_000,
                                               check=check_csv(["TWD_97_X", "TWD_97_Y", "桿號", "形式"])), [poles]),
        step("building_permits", lambda ctx: get("building_permits", permits, min_bytes=100_000,
                                                 check=check_csv(["license_number", "building_height"]),
                                                 transform=drop_columns(src["building_permits"]["drop_fields"])),
             [permits]),
    ]
