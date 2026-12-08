"""Pin new official numeric histories only after the warm-intervention choices are frozen."""

from concurrent.futures import ThreadPoolExecutor
from itertools import product

import vintage_intervention_experiment as study
from vintage_patch_scope_download import acquire


def download():
    files = study.files
    frozen = files.load(study.FROZEN)
    if frozen["protocol_sha256"] != files.sha(study.PROTOCOL.read_bytes()):
        raise ValueError("New receiver acquisition requires a frozen protocol")
    spec = files.load(study.PROTOCOL)["receiver"]
    versions = list(enumerate(spec["dates"]))
    sources = {code: [] for code in spec["versions"]}
    with ThreadPoolExecutor(max_workers=3) as workers:
        jobs = [workers.submit(acquire, code, ordinal, day, spec["versions"][code], len(versions), study="intervention")
                for code, (ordinal, day) in product(sources, versions)]
        for job in jobs:
            code, item = job.result()
            sources[code].append(item)
    study.scope.recorded(study.MANIFEST, {"fit_sha256": files.sha(study.FROZEN.read_bytes()), "sources": sources})
    print(f"Pinned {sum(map(len, sources.values()))} receiver vintages after policy freeze")


if __name__ == "__main__":
    download()
