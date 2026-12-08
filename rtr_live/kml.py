"""KML export for GIS review (Google Earth, QGIS): estimated emitters, observed cell footprints, alerts and the tracks
of mobile-rogue alerts. Read-only over the database; everything is labelled for what it is.

  Estimated emitters      passive fits from device reports (RSRP decay + timing advance): NOT surveyed tower positions
  Observed cells          mean device position while served + a circle of the devices' RMS spread (an observed
                          footprint, NOT an antenna sector: azimuths are unknown), and a link to the estimated emitter
  Alerts                  RTR-AI incidents at their mean reporting position, with reasons and benign explanations
  Mobile-rogue tracks     evidence reports of alerts where the mobility detector fired, in time order
Cell-database fallback positions (no GPS) are never used: they are catalogue entries, not measurements.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from xml.sax.saxutils import escape

NS = "http://www.opengis.net/kml/2.2"
STYLES = """
  <Style id="emitter"><IconStyle><color>ffdcd4c9</color><scale>1.1</scale><Icon><href>http://maps.google.com/mapfiles/kml/shapes/triangle.png</href></Icon></IconStyle></Style>
  <Style id="cell"><IconStyle><color>ffe6a95a</color><scale>0.8</scale><Icon><href>http://maps.google.com/mapfiles/kml/shapes/placemark_circle.png</href></Icon></IconStyle>
    <LineStyle><color>99e6a95a</color><width>1.5</width></LineStyle><PolyStyle><color>22e6a95a</color></PolyStyle></Style>
  <Style id="link"><LineStyle><color>bbdcd4c9</color><width>1</width></LineStyle></Style>
  <Style id="alert_high"><IconStyle><color>ff4b53e5</color><scale>1.3</scale><Icon><href>http://maps.google.com/mapfiles/kml/shapes/caution.png</href></Icon></IconStyle></Style>
  <Style id="alert_elevated"><IconStyle><color>ff3aa4e0</color><scale>1.1</scale><Icon><href>http://maps.google.com/mapfiles/kml/shapes/caution.png</href></Icon></IconStyle></Style>
  <Style id="track"><LineStyle><color>ff4b53e5</color><width>3</width></LineStyle></Style>
"""


def _pm(name, desc, geom, style=None, when=None):
    t = ""
    if when:
        t = f"<TimeSpan><begin>{when[0]}</begin><end>{when[1]}</end></TimeSpan>"
    s = f"<styleUrl>#{style}</styleUrl>" if style else ""
    return f"<Placemark><name>{escape(str(name))}</name><description>{escape(desc)}</description>{s}{t}{geom}</Placemark>"


def _pt(lon, lat):
    return f"<Point><coordinates>{lon:.6f},{lat:.6f},0</coordinates></Point>"


def _line(coords):
    return "<LineString><tessellate>1</tessellate><coordinates>" + " ".join(f"{lo:.6f},{la:.6f},0" for lo, la in coords) \
        + "</coordinates></LineString>"


def _circle(lon, lat, r_m, n=36):
    pts = []
    for k in range(n + 1):
        a = 2 * math.pi * k / n
        dy, dx = r_m * math.cos(a), r_m * math.sin(a)
        pts.append((lon + math.degrees(dx / (6371008.8 * math.cos(math.radians(lat)))), lat + math.degrees(dy / 6371008.8)))
    return "<Polygon><outerBoundaryIs><LinearRing><coordinates>" + " ".join(f"{lo:.6f},{la:.6f},0" for lo, la in pts) \
        + "</coordinates></LinearRing></outerBoundaryIs></Polygon>"


def _iso(t):
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _has(conn, table):
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone() is not None


def build_kml(conn, *, source_types=("android_ue", "operator_file"), alert_status="all") -> tuple[str, dict]:
    st = list(source_types)
    q = ",".join("?" * len(st))
    emitters = {}
    if _has(conn, "ai_cells"):
        for e in conn.execute("SELECT * FROM ai_cells"):
            emitters[(e["technology"], e["mcc"], e["mnc"], e["cell_id"])] = e
    f_em, f_cells, f_al, f_tr = [], [], [], []
    for r in conn.execute(
            f"SELECT technology, mcc, mnc, cell_id, COUNT(*) n, COUNT(DISTINCT device_id) devices, AVG(latitude) lat, "
            f"AVG(longitude) lon, AVG(latitude*latitude) lat2, AVG(longitude*longitude) lon2, MAX(ref_known) ref_known "
            f"FROM observations WHERE latitude IS NOT NULL AND COALESCE(location_source,'') != 'cell_database' "
            f"AND source_type IN ({q}) GROUP BY technology, mcc, mnc, cell_id", st):
        key = (r["technology"], r["mcc"], r["mnc"], r["cell_id"])
        name = f"{r['technology']} {r['mcc']}-{r['mnc']} cell {r['cell_id']}"
        vlat = max(r["lat2"] - r["lat"] ** 2, 0.0) * (111_320.0 ** 2)
        vlon = max(r["lon2"] - r["lon"] ** 2, 0.0) * (111_320.0 * math.cos(math.radians(r["lat"]))) ** 2
        spread = max(math.sqrt(vlat + vlon), 30.0)
        desc = (f"{r['n']} reports from {r['devices']} device(s). Reference: "
                f"{'known' if r['ref_known'] else 'NOT in reference data'}. Marker = mean device position while served; "
                f"circle = RMS spread of device positions ({spread:.0f} m), an observed footprint, NOT an antenna sector.")
        f_cells.append(_pm(name, desc, f"<MultiGeometry>{_pt(r['lon'], r['lat'])}{_circle(r['lon'], r['lat'], spread)}"
                                       f"</MultiGeometry>", "cell"))
        e = emitters.get(key)
        if e is not None:
            f_em.append(_pm(f"{name} (estimated transmitter)",
                            f"Passive estimate from {e['n_points']} reports ({e['n_ta']} with timing advance). Range residual "
                            f"{e['fit_rmse_m']} m, signal residual {e['sigma_db']} dB, path-loss exponent "
                            f"{e['path_loss_exponent']}. NOT a surveyed tower position.",
                            _pt(e["est_tx_lon"], e["est_tx_lat"]), "emitter"))
            f_cells.append(_pm(f"{name}: centroid to estimated transmitter", "",
                               _line([(r["lon"], r["lat"]), (e["est_tx_lon"], e["est_tx_lat"])]), "link"))
    if _has(conn, "ai_incidents"):
        sql = "SELECT data FROM ai_incidents" + ("" if alert_status == "all" else " WHERE status=?")
        for row in conn.execute(sql, () if alert_status == "all" else (alert_status,)):
            a = json.loads(row["data"])
            if a.get("lat") is None:
                continue
            desc = (a.get("summary", "") + "\nReasons: " + "; ".join(a.get("reasons", [])[:4]) +
                    "\nRule out: " + "; ".join(a.get("alternative_explanations", [])))
            when = (_iso(a["opened_t"]), _iso(a["last_t"]))
            f_al.append(_pm(f"{a['level'].upper()} {a['kind']} alert: {a['technology']} cell {a['cell_id']}", desc,
                            _pt(a["lon"], a["lat"]), "alert_high" if a["level"] == "high" else "alert_elevated", when))
            ks = [int(k) for k in a.get("evidence_record_keys", []) if k is not None]
            if "mobility" in a.get("detectors", {}) and len(ks) >= 2:
                qk = ",".join("?" * len(ks))
                pts = conn.execute(f"SELECT longitude, latitude FROM observations WHERE record_key IN ({qk}) AND latitude "
                                   f"IS NOT NULL AND COALESCE(location_source,'') != 'cell_database' ORDER BY timestamp_utc",
                                   ks).fetchall()
                if len(pts) >= 2:
                    f_tr.append(_pm(f"Track of mobile-rogue alert {a['incident_id']}",
                                    "Positions of the devices reporting this cell while the alert was elevated, in time "
                                    "order: where the cell was observed, an approximation of the transmitter's route.",
                                    _line([(p[0], p[1]) for p in pts]), "track", when))
    folders = [("Estimated transmitters", f_em), ("Observed cells", f_cells), ("Alerts", f_al), ("Mobile-rogue tracks", f_tr)]
    body = "".join(f"<Folder><name>{n}</name>{''.join(v)}</Folder>" for n, v in folders)
    doc = (f'<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="{NS}"><Document><name>RTR export</name>'
           f"<description>{escape('RTR passive, receive-only observations. Alerts are risk evidence, not proof. Estimated transmitters are passive fits, not surveyed positions.')}</description>"
           f"{STYLES}{body}</Document></kml>\n")
    counts = {n: len(v) for n, v in folders}
    return doc, counts
