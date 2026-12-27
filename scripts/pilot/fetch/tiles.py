"""Task T11: map tiles of the National Land Surveying and Mapping Center (NLSC), kept on this machine only.

One step per layer and block, so an interrupted run loses at most the tile in flight. One request at a
time, a fixed minimum interval, no new request in the nightly quiet window. The service codes of regional
layers would name the district, so they live in local/pilot_local.json ("tile_layers").
"""
import datetime
import io
import time

from PIL import Image

from ..common.atomic import atomic_path, read_json, sha256_file, write_json
from ..common.download import _attempt
from ..common.retry import PermanentError, RetryableError, retry, wait_for_network_window
from ..common.runner import Step
from ..common.tiles import TILE, blocks

KINDS = {"image/png", "image/jpeg", "image/gif"}


def fetch_tile(url, path, net, interval, sleep=time.sleep, log=print, attempt=_attempt):
    """Fetch one tile. False: the server has no picture there (it answers 200 with an empty body)."""
    empty = 0

    def once():
        nonlocal empty
        wait_for_network_window(net["quiet"], sleep)
        path.unlink(missing_ok=True)
        head = attempt(url, path, data=None, max_time=60, min_interval=interval, sleep=sleep)
        path.with_name(path.name + ".meta").unlink(missing_ok=True)
        if head.get("content-type", "").split(";")[0].strip().lower() not in KINDS:
            raise RetryableError("the map server did not return an image")
        if not path.exists() or path.stat().st_size == 0:
            empty += 1
            if empty < 2:
                raise RetryableError("empty tile")
            return False
        try:
            with Image.open(path) as im:
                im.load()
                size = im.size
        except (OSError, SyntaxError, ValueError):
            raise RetryableError("damaged tile") from None
        if size != (TILE, TILE):
            raise PermanentError(f"unexpected tile size {size}")
        return True

    return retry(once, net["retry"], sleep=sleep, on_wait=lambda d, e: log(f"      tile: {e}; next try in {d:.0f} s"))


def fetch_block(ctx, *, layer, code, block, zoom, block_zoom, out, cfg, net, sleep=time.sleep, log=print, attempt=_attempt):
    n = 2 ** (zoom - block_zoom)
    work = out.with_name(out.stem + ".tiles")
    work.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGBA", (n * TILE, n * TILE))
    missing = []
    for j in range(n):
        for i in range(n):
            x, y = block[0] * n + i, block[1] * n + j
            tile, gone = work / f"{i}_{j}.tile", work / f"{i}_{j}.none"
            if not tile.exists() and not gone.exists():
                part = work / f"{i}_{j}.tile.part"
                if fetch_tile(cfg["url"].format(layer=code, z=zoom, y=y, x=x), part, net, cfg["min_interval_s"],
                              sleep, log, attempt):
                    part.replace(tile)
                else:
                    part.unlink(missing_ok=True)
                    gone.touch()
            if gone.exists():
                missing.append([i, j])
                continue
            with Image.open(io.BytesIO(tile.read_bytes())) as im:
                image.paste(im.convert("RGBA"), (i * TILE, j * TILE))
    with atomic_path(out) as part:
        image.save(part, format="PNG", compress_level=6)
    write_json(out.with_suffix(".json"), {
        "source_id": f"nlsc/{layer}", "zoom": zoom, "block_zoom": block_zoom, "block": list(block), "missing": missing,
        "sha256": sha256_file(out), "licence": cfg["licence"], "attribution": cfg["attribution"],
        "retrieved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")})
    for p in work.iterdir():
        p.unlink()
    work.rmdir()


def steps(ws, center, sleep=time.sleep, log=print, attempt=_attempt):
    cfg, net = ws.config["tiles"], ws.config["network"]
    codes = read_json(ws.local_settings).get("tile_layers", {})
    out = []
    for block in blocks(center, center.radius + cfg["margin_m"], cfg["block_zoom"]):
        for layer, spec in cfg["layers"].items():
            code = spec.get("code") or codes.get(layer)
            if not code:
                raise ValueError(f"tile_layers.{layer} is missing in the local settings")
            image = ws.raw / "nlsc" / layer / f"block_{block[0]}_{block[1]}.png"

            def run(ctx, layer=layer, code=code, block=block, zoom=spec["zoom"], image=image):
                fetch_block(ctx, layer=layer, code=code, block=block, zoom=zoom, block_zoom=cfg["block_zoom"], out=image,
                            cfg=cfg, net=net, sleep=sleep, log=log, attempt=attempt)

            # The code of this file is left out of the fingerprint on purpose: an edit here must not
            # make thousands of requests again.
            out.append(TileStep(f"tiles/{layer}/{block[0]}_{block[1]}", run, [image, image.with_suffix(".json")],
                                params={"code": code, "zoom": spec["zoom"], "block_zoom": cfg["block_zoom"]}, network=True))
    return out


class TileStep(Step):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.code = ()
