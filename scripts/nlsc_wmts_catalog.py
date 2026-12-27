#!/usr/bin/env python3
"""Fetch the NLSC (國土測繪圖資服務雲) WMTS capabilities and write a layer catalog CSV.

Usage: python3 -I scripts/nlsc_wmts_catalog.py [out.csv]
Default output: data/catalog/nlsc_wmts_layers.csv
"""
import csv
import datetime
import os
import sys
import urllib.request
import xml.etree.ElementTree as ET

URL = "https://wmts.nlsc.gov.tw/wmts?service=WMTS&request=GetCapabilities"
NS = {"w": "http://www.opengis.net/wmts/1.0", "o": "http://www.opengis.net/ows/1.1"}
out = sys.argv[1] if len(sys.argv) > 1 else "data/catalog/nlsc_wmts_layers.csv"

req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
root = ET.fromstring(urllib.request.urlopen(req, timeout=60).read())

rows = []
for lyr in root.iter("{%s}Layer" % NS["w"]):
    ident = lyr.findtext("o:Identifier", namespaces=NS)
    title = lyr.findtext("o:Title", namespaces=NS)
    fmts = "/".join(f.text for f in lyr.findall("w:Format", NS))
    tms = "/".join(
        t.findtext("w:TileMatrixSet", namespaces=NS) for t in lyr.findall("w:TileMatrixSetLink", NS)
    )
    rows.append(
        {
            "id": ident,
            "title": title,
            "formats": fmts,
            "tile_matrix_sets": tms,
            "retrieved": datetime.date.today().isoformat(),
            "tile_url": f"https://wmts.nlsc.gov.tw/wmts/{ident}/default/GoogleMapsCompatible/{{z}}/{{y}}/{{x}}",
        }
    )

if os.path.dirname(out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"{len(rows)} layers -> {out}")
