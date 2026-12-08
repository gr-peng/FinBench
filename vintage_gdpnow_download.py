"""Download GDPNow real-time observations from the official ALFRED public form."""

import re
from io import BytesIO
from zipfile import ZipFile

import requests

import vintage_probe_data as data
import vintage_probe_writer as writers

FORM = "https://alfred.stlouisfed.org/series/downloaddata?seid=GDPNOW"
RAW = data.vint.RAW / "alfred_gdpnow_realtime.zip"
MANIFEST = writers.PROTOCOL.with_name("vintage_regime_gdpnow_alfred.json")


def download():
    if RAW.exists() or MANIFEST.exists():
        raise FileExistsError("GDPNow snapshot already exists")
    with requests.Session() as s:
        s.trust_env = False
        response = s.get(FORM, timeout=(10, 25))
        response.raise_for_status()
        text = response.text.split('id="form_selected_vintage_dates"', 1)[1].split("</select>", 1)[0]
        available = re.findall(r'<option value="(\d{4}-\d\d-\d\d)">', text)
        dates = [d for d in available if d <= "2026-03-31"]
        if not dates or dates[0] != "2016-05-17" or sorted(set(dates)) != dates:
            raise ValueError("Unexpected ALFRED vintage roster")
        fields = [("form[units]", "lin"), ("form[obs_start_date]", "2016-07-01"),
                  ("form[obs_end_date]", "2025-10-01"), ("form[file_type]", "1"),
                  ("form[file_format]", "csv"), ("form[download_data]", "")]
        response = s.post(FORM, data=fields + [("form[selected_vintage_dates][]", d) for d in dates],
                          timeout=(12, 65))
        response.raise_for_status()
    payload = response.content
    with ZipFile(BytesIO(payload)) as archive:
        members = archive.namelist()
        if not any(x.endswith(".csv") for x in members):
            raise ValueError("No CSV in ALFRED response")
    RAW.write_bytes(payload)
    writers.files.save(MANIFEST, dict(url=FORM, dates=dates, bytes=len(payload),
                                     sha256=writers.files.sha(payload), members=members))
    print(f"Downloaded verified ALFRED archive payload with {len(dates)} selected vintage dates")


if __name__ == "__main__":
    download()
