"""Reconstruct the live legacy-memory migration experiments from pinned local inputs."""

import quantlib_calendar_data as files
import receipt_legacy_controls as controls
import receipt_legacy_migration as migration
import receipt_legacy_scaling as scaling
import receipt_new_vintages as news
import receipt_order_local as local
import receipt_order_model as ordered
import receipt_regular_bench as regular
import receipt_regular_learning as learning
import receipt_regular_specs as monitors
import receipt_migration_actions as actions
import receipt_legacy_corporate as corporate
import plot_receipt_migration as figure
import plot_receipt_joint as joint_figure
import receipt_financial_labels as observed
import receipt_financial_acquisition as acquisition
import receipt_financial_regeneration as regeneration
import receipt_financial_recurrence as recurrence
import receipt_format_transfer as transfer
import receipt_joint_migration as joint
import receipt_operational_regeneration as operational
import receipt_calendar_reset as calendar_reset
from replay_receipt_design import verify

DIGESTS = migration.OUT.parent / "receipt_legacy_replay_sha256.json"
RAW = news.MANIFEST.parent.parent / "raw"
INPUTS = (
    migration.PROTOCOL,
    controls.PROTOCOL,
    scaling.PROTOCOL,
    migration.RESPONSES,
    controls.RESPONSES,
    local.FROZEN,
    ordered.FROZEN,
    news.MANIFEST,
    RAW / "cpiQvMd.xlsx",
    RAW / "iptMvMd.xlsx",
    monitors.PROTOCOL,
    learning.PROTOCOL,
    monitors.RESPONSES,
    actions.PROTOCOL,
    corporate.PROTOCOL,
    observed.PROTOCOL,
    acquisition.PROTOCOL,
    regeneration.PROTOCOL,
    regeneration.RESPONSES,
    recurrence.PROTOCOL,
    recurrence.RESPONSES,
    transfer.PROTOCOL,
    transfer.RESPONSES,
    joint.PROTOCOL,
    operational.PROTOCOL,
    operational.RESPONSES,
    calendar_reset.PROTOCOL,
    corporate.DATA / "sources.json",
    *(RAW / name for name in sorted(corporate.sources())),
)
PRODUCTS = (
    migration.FROZEN,
    migration.OUT,
    controls.FROZEN,
    controls.OUT,
    scaling.OUT,
    monitors.FROZEN,
    regular.OUT,
    learning.OUT,
    actions.OUT,
    corporate.OUT,
    figure.PNG,
    figure.PDF,
    observed.OUT,
    acquisition.OUT,
    regeneration.FROZEN,
    regeneration.OUT,
    recurrence.FROZEN,
    recurrence.OUT,
    transfer.FROZEN,
    transfer.OUT,
    joint.OUT,
    joint_figure.PNG,
    joint_figure.PDF,
    operational.INCIDENTS,
    operational.FROZEN,
    operational.OUT,
    calendar_reset.OUT,
)


def run():
    known = files.load(DIGESTS)
    verify(INPUTS, known["inputs"])
    migration.freeze()
    migration.run()
    controls.freeze()
    controls.run()
    scaling.run()
    monitors.freeze()
    regular.run()
    learning.run()
    actions.run()
    corporate.run()
    figure.run()
    observed.run()
    acquisition.run()
    regeneration.freeze()
    regeneration.run()
    recurrence.freeze()
    recurrence.run()
    transfer.freeze()
    transfer.run()
    joint.run()
    joint_figure.run()
    operational.prepare()
    operational.freeze()
    operational.run()
    calendar_reset.run()
    verify(PRODUCTS, known["rebuilt"])
    print(
        f"Verified {len(INPUTS)} migration inputs and {len(PRODUCTS)} reconstructed outputs",
        flush=True,
    )


if __name__ == "__main__":
    run()
