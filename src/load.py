"""Ucitavanje i ciscenje BITS-2 skupa podataka za detekciju pada.

Rjesava poznate probleme u sirovim CSV datotekama:
  - BOM znakovi (i na pocetku datoteke i usred retka)
  - stari Mac prijelazi reda (\r)
  - redovi slijepljeni sa zaglavljem sljedeceg bloka ("...,mgmt,x,y,z,a,")
  - dva bloka u istoj datoteci (senzori + puls) s razlicitim stupcima
  - krivo imenovane datoteke (npr. "user31_.fall1.csv")
  - zamijenjene oznake: u datotekama je "acg" akcelerometar S gravitacijom,
    a "acc" linearna akceleracija (suprotno od opisa u clanku)
  - user7_fall3 sadrzi dva spojena ponavljanja -> zadrzava se samo prvo

Vremenske oznake (t) se odbacuju jer su spremljene sa samo 3 znacajne
znamenke i nisu upotrebljive; umjesto njih koristi se redni broj uzorka.
"""

import re
import zipfile
from pathlib import Path

import pandas as pd

# oznaka u datoteci -> naziv koji koristimo
SENSOR_MAP = {
    "acg": "acc",      # akcelerometar s gravitacijom
    "acc": "lin_acc",  # linearna akceleracija (bez gravitacije)
    "gyro": "gyro",
    "mgm": "mag",
}

_PATH_RE = re.compile(r"(adl|fall)/user(\d+)/user\d+_\.?(adl|fall)(\d+)\.csv$")
_GLUED_HEADER_RE = re.compile(r"(acc|acg|gyro|mgm|hrt)(t,(?:x,y,z,a|bpm,a))")


def _clean_text(raw: bytes) -> str:
    text = raw.decode("utf-8", errors="replace").replace("\ufeff", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # razdvoji red podataka od zaglavlja koje je zalijepljeno na njega
    return _GLUED_HEADER_RE.sub(r"\1\n\2", text)


def _parse_file(text: str, meta: dict):
    sensor_rows, hr_rows = [], []
    trial, seen, prev = 0, set(), None

    for line in text.split("\n"):
        f = line.split(",")
        if len(f) >= 6 and f[5] in SENSOR_MAP:
            s = f[5]
            if s != prev:
                if s in seen:          # isti senzor se ponovno pojavio -> novo ponavljanje
                    trial += 1
                    seen = set()
                seen.add(s)
                prev = s
            if trial == 0:
                sensor_rows.append((SENSOR_MAP[s], f[1], f[2], f[3]))
        elif len(f) >= 4 and f[3] == "hrt":
            hr_rows.append((f[1], f[2]))

    sensors = pd.DataFrame(sensor_rows, columns=["sensor", "x", "y", "z"])
    for c in ["x", "y", "z"]:
        sensors[c] = pd.to_numeric(sensors[c], errors="coerce")
    sensors = sensors.dropna(subset=["x", "y", "z"])
    sensors["sample"] = sensors.groupby("sensor").cumcount()

    hr = pd.DataFrame(hr_rows, columns=["bpm", "hr_quality"])
    hr = hr.apply(pd.to_numeric, errors="coerce").dropna(subset=["bpm"])
    hr["sample"] = range(len(hr))

    for df in (sensors, hr):
        for k, v in meta.items():
            df[k] = v
    return sensors, hr, trial + 1


def load_dataset(zip_path):
    """Ucitava cijeli skup izravno iz zip datoteke.

    Vraca (sensors, hr):
      sensors: user, activity, label, sensor, sample, x, y, z
      hr:      user, activity, label, sample, bpm, hr_quality
    label = 1 za pad, 0 za svakodnevnu aktivnost (ADL).
    """
    sensor_parts, hr_parts = [], []

    with zipfile.ZipFile(zip_path) as zf:
        for name in sorted(zf.namelist()):
            m = _PATH_RE.search(name)
            if not m:
                continue
            cls, user, _, num = m.groups()
            meta = {
                "user": int(user),
                "activity": f"{cls}{int(num)}",
                "label": int(cls == "fall"),
            }
            sensors, hr, n_trials = _parse_file(_clean_text(zf.read(name)), meta)
            if n_trials > 1:
                print(f"{name}: {n_trials} ponavljanja, zadrzano prvo")
            sensor_parts.append(sensors)
            hr_parts.append(hr)

    cols = ["user", "activity", "label"]
    sensors = pd.concat(sensor_parts, ignore_index=True)
    sensors = sensors[cols + ["sensor", "sample", "x", "y", "z"]]
    hr = pd.concat(hr_parts, ignore_index=True)
    hr = hr[cols + ["sample", "bpm", "hr_quality"]]
    return sensors, hr


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    out = root / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)

    sensors, hr = load_dataset(root / "data" / "raw" / "full_dataset.zip")
    sensors.to_parquet(out / "sensors.parquet", index=False)
    hr.to_parquet(out / "hr.parquet", index=False)
    print(f"sensors: {len(sensors):,} redova, hr: {len(hr):,} redova")