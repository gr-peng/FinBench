"""Signed finite-lease options on evidence terms with metered premiums."""

import json
from contextlib import closing
from dataclasses import replace

from finch_release_revalidation import commitment, encoding, sign, verify

OPTION_PREFIX = "reserved/"
CHECK_OFFER = "catalogue-release-check/v1"
CHECK_RECEIPT = "catalogue-release-checked/v1"
SIGNAL_OFFER = "catalogue-release-signal/v1"
SIGNAL_RECEIPT = "catalogue-release-signal-read/v1"


class CatalogueReservations:
    def __init__(self, market, terms):
        required = {"premium", "ttl", "cap"}
        optional = {"shared_cash", "premiums", "release_check", "release_signals"}
        if (not isinstance(terms, dict) or not required <= terms.keys() <= required | optional
                or any(type(terms[k]) is not int for k in required) or type(terms.get("shared_cash", False)) is not bool
                or terms["premium"] <= 0 or terms["ttl"] <= 0 or terms["cap"] < 0):
            raise ValueError("Invalid paid reservation terms")
        self.market = market
        self.worker = market.worker
        self.premium, self.ttl, self.cap = terms["premium"], terms["ttl"], terms["cap"]
        self.shared_cash = terms.get("shared_cash", False)
        prices = terms.get("premiums", {})
        if not isinstance(prices, dict) or any(type(k) is not str or not k or type(v) is not int or v <= 0
                                               for k, v in prices.items()):
            raise ValueError("Invalid product-specific reservation premium")
        self.premiums = prices
        self.release = terms.get("release_check")
        if self.release is not None:
            if (not self.shared_cash or not isinstance(self.release, dict)
                    or self.release.keys() != {"fee", "catalogues", "branch"}
                    or type(self.release["fee"]) is not int or self.release["fee"] < 0
                    or type(self.release["branch"]) is not int or self.release["branch"] not in (0, 1)
                    or not isinstance(self.release["catalogues"], (tuple, list))
                    or len(self.release["catalogues"]) != 2
                    or any(type(digest) is not str or len(digest) != 64 for digest in self.release["catalogues"])
                    or self.release["catalogues"][0] == self.release["catalogues"][1]):
                raise ValueError("Invalid shared-wallet release check")
        self.signals = terms.get("release_signals")
        if self.signals is not None:
            required = {"catalogues", "branch", "options"}
            if (self.release is not None or not self.shared_cash or not isinstance(self.signals, dict)
                    or not required <= self.signals.keys() <= required | {"outside"}):
                raise ValueError("Invalid shared-wallet release signals")
            catalogues, branch, options = (self.signals[k] for k in ("catalogues", "branch", "options"))
            if (not isinstance(catalogues, (tuple, list)) or len(catalogues) < 2
                    or any(type(digest) is not str or len(digest) != 64 for digest in catalogues)
                    or len(set(catalogues)) != len(catalogues)
                    or (branch is not None and (type(branch) is not int or not 0 <= branch < len(catalogues)))
                    or not isinstance(options, dict) or not options):
                raise ValueError("Invalid catalogue signal hypotheses")
            outside = self.signals.get("outside")
            if branch is None:
                if (not isinstance(outside, dict) or outside.keys() != options.keys()
                        or any(type(label) is not str or not label for label in outside.values())):
                    raise ValueError("An unannounced release needs observed signal labels")
            elif outside is not None:
                raise ValueError("An announced release cannot override its signal labels")
            for name, option in options.items():
                if (type(name) is not str or not name or not isinstance(option, dict)
                        or option.keys() != {"fee", "labels"}
                        or type(option["fee"]) is not int or option["fee"] < 0
                        or not isinstance(option["labels"], (tuple, list))
                        or len(option["labels"]) != len(catalogues)
                        or any(type(label) is not str or not label for label in option["labels"])):
                    raise ValueError("Invalid catalogue signal terms")

    def fee(self, name):
        return self.premiums.get(name, self.premium)

    def initialize(self, db):
        db.execute("""
            CREATE TABLE evidence_reservations (
                alias TEXT PRIMARY KEY, product TEXT NOT NULL, issued INTEGER NOT NULL,
                expires INTEGER NOT NULL, premium INTEGER NOT NULL, terms BLOB NOT NULL,
                attempt TEXT REFERENCES jobs(attempt), exercise_lease INTEGER,
                UNIQUE(issued, product)
            )
        """)
        if self.release is not None:
            if self.worker.verification_cap is None:
                raise ValueError("A release check needs a shared verification cash ceiling")
            db.execute("""CREATE TABLE catalogue_release_checks (
                singleton INTEGER PRIMARY KEY CHECK(singleton=1), fee INTEGER NOT NULL, branch INTEGER NOT NULL
            )""")
        if self.signals is not None:
            if self.worker.verification_cap is None:
                raise ValueError("Release signals need a shared verification cash ceiling")
            db.execute("""CREATE TABLE catalogue_release_signal_reads (
                name TEXT PRIMARY KEY, fee INTEGER NOT NULL, label TEXT NOT NULL
            )""")

    @staticmethod
    def validate_published(products):
        if any(p.name.startswith(OPTION_PREFIX) for p in products):
            raise ValueError("Published products cannot use the reservation namespace")

    def offer(self, db):
        deployment = self.worker.assert_lineage(db)
        epoch, raw = db.execute("SELECT lease,body FROM evidence_catalog").fetchone()
        body = ("catalogue-reservation-offer/v1", deployment, self.worker.quote, epoch, self.premium, self.ttl,
                self.cap, tuple(p.body for p in self.market.products(json.loads(raw)) if p.kind == "aggregate"),
                *self.price_terms(), *self.cash_terms())
        return body, sign(self.worker.key, body)

    def cash_terms(self):
        return (("shared-verification-cash/v1", self.worker.verification_cap),) if self.shared_cash else ()

    def price_terms(self):
        return (("reservation-premiums/v1", tuple(sorted(self.premiums.items()))),) if self.premiums else ()

    def paid_cash(self, db):
        if not self.shared_cash:
            return 0
        premium, = db.execute("SELECT coalesce(sum(premium),0) FROM evidence_reservations").fetchone()
        observed = self.checked_release(db)
        if self.signals is not None:
            signal_fees, = db.execute("SELECT coalesce(sum(fee),0) FROM catalogue_release_signal_reads").fetchone()
            premium += signal_fees
        return premium + (observed[0] if observed is not None else 0)

    def spent_cash(self, db):
        evidence, = db.execute(
            "SELECT (SELECT coalesce(sum(fee),0) FROM verification_reads) + "
            "(SELECT coalesce(sum(fee),0) FROM evidence_spend)",
        ).fetchone()
        semantic = self.market.semantic.cash_spent(db) if self.market.semantic is not None else 0
        return evidence + semantic + self.paid_cash(db)

    def checked_release(self, db):
        if self.release is None:
            return None
        return db.execute("SELECT fee,branch FROM catalogue_release_checks WHERE singleton=1").fetchone()

    def release_quote(self, db):
        if self.release is None:
            raise ValueError("No release check was offered")
        worker = self.worker
        body = (CHECK_OFFER, worker.assert_lineage(db), worker.quote, tuple(self.release["catalogues"]),
                self.release["fee"], worker.verification_cap)
        return body, sign(worker.key, body)

    def release_advertised(self):
        worker = self.worker
        with closing(worker.connect()) as db, worker.write(db):
            return self.release_quote(db)

    def check_release(self, offered):
        worker = self.worker
        with closing(worker.connect()) as db, worker.write(db):
            if offered != self.release_quote(db):
                raise ValueError("Invalid signed release check offer")
            recorded = self.checked_release(db)
            if recorded is None:
                fee, branch = self.release["fee"], self.release["branch"]
                self.authorize_release_read(db, fee)
                db.execute("INSERT INTO catalogue_release_checks VALUES (1,?,?)", (fee, branch))
            else:
                fee, branch = recorded
            body = CHECK_RECEIPT, commitment(offered), branch, fee
            return body, sign(worker.key, body)

    def authorize_release_read(self, db, fee):
        epoch, = db.execute("SELECT lease FROM evidence_catalog").fetchone()
        if epoch != 0:
            raise ValueError("The catalogue release already occurred")
        if self.spent_cash(db) + fee > self.worker.verification_cap:
            raise ValueError("Release check exceeds the shared verification cash ceiling")

    def signal_quote(self, db, name):
        if self.signals is None or type(name) is not str or name not in self.signals["options"]:
            raise ValueError("No such release signal was offered")
        worker = self.worker
        terms = self.signals["options"][name]
        body = (SIGNAL_OFFER, worker.assert_lineage(db), worker.quote, tuple(self.signals["catalogues"]),
                name, tuple(terms["labels"]), terms["fee"], worker.verification_cap)
        return body, sign(worker.key, body)

    def signal_offers(self):
        if self.signals is None:
            raise ValueError("No release signals were offered")
        with closing(self.worker.connect()) as db, self.worker.write(db):
            return [self.signal_quote(db, name) for name in sorted(self.signals["options"])]

    def read_signal(self, name, offered):
        worker = self.worker
        with closing(worker.connect()) as db, worker.write(db):
            if offered != self.signal_quote(db, name):
                raise ValueError("Invalid signed release signal offer")
            recorded = db.execute("SELECT fee,label FROM catalogue_release_signal_reads WHERE name=?", (name,)).fetchone()
            if recorded is None:
                terms = self.signals["options"][name]
                branch = self.signals["branch"]
                fee = terms["fee"]
                label = self.signals["outside"][name] if branch is None else terms["labels"][branch]
                self.authorize_release_read(db, fee)
                db.execute("INSERT INTO catalogue_release_signal_reads VALUES (?,?,?)", (name, fee, label))
            else:
                fee, label = recorded
            body = SIGNAL_RECEIPT, commitment(offered), name, label, fee
            return body, sign(worker.key, body)

    def advertised(self):
        with closing(self.worker.connect()) as db, self.worker.write(db):
            return self.offer(db)

    def receipt(self, deployment, issued, product):
        alias = f"{OPTION_PREFIX}{issued}/{product.name}"
        body = ("catalogue-reserved/v1", deployment, self.worker.quote, issued, issued + self.ttl, alias,
                product.body, self.fee(product.name), *self.cash_terms())
        return body, sign(self.worker.key, body)

    def purchase(self, offered, names):
        if (not isinstance(names, (tuple, list)) or not names or any(type(name) is not str for name in names)
                or len(set(names)) != len(names)):
            raise ValueError("Expected distinct evidence products to reserve")
        worker = self.worker
        with closing(worker.connect()) as db, worker.write(db):
            deployment = worker.assert_lineage(db)
            issued, premium, ttl, cap, terms, *extensions = verify(
                worker.key, offered, "catalogue-reservation-offer/v1", deployment, worker.quote,
            )
            if (premium, ttl, cap) != (self.premium, self.ttl, self.cap) or tuple(extensions) != (
                *self.price_terms(), *self.cash_terms(),
            ):
                raise ValueError("Reservation charges do not match their signed authority")
            products = {p.name: p for p in self.market.products(terms)}
            if any(name not in products for name in names):
                raise ValueError("Product was not included in the signed reservation offer")
            held = {name for name, in db.execute("SELECT product FROM evidence_reservations WHERE issued=?", (issued,))}
            new = set(names) - held
            if new:
                if commitment(offered) != commitment(self.offer(db)):
                    raise ValueError("The reservation offer expired with its catalogue")
                spent, = db.execute("SELECT coalesce(sum(premium),0) FROM evidence_reservations").fetchone()
                pay = sum(self.fee(name) for name in new)
                if spent + pay > self.cap:
                    raise ValueError("Reservation purchase exceeds its authorized fee")
                if self.shared_cash and self.spent_cash(db) + pay > worker.verification_cap:
                    raise ValueError("Reservation purchase exceeds the shared verification cash ceiling")
                for name in sorted(new):
                    db.execute("INSERT INTO evidence_reservations VALUES (?,?,?,?,?,?,NULL,NULL)",
                               (f"{OPTION_PREFIX}{issued}/{name}", name, issued, issued + ttl, self.fee(name),
                                encoding(products[name].body)))
            return [self.receipt(deployment, issued, products[name]) for name in sorted(names)]

    def effective(self, db, products, lease):
        live = {p.name: p for p in products}
        entitled = []
        for alias, terms in db.execute("""
                SELECT alias,terms FROM evidence_reservations
                WHERE issued < ? AND expires >= ? AND attempt IS NULL ORDER BY alias
            """, (lease, lease)):
            old, = self.market.products((json.loads(terms),))
            live_version = live.get(old.name)
            if live_version is None or (frozenset(live_version.roles), live_version.kind, live_version.fee) != (
                    frozenset(old.roles), old.kind, old.fee):
                entitled.append(replace(old, name=alias))
        return (*products, *entitled)

    def exercise(self, db, attempt, product, lease):
        if not product.startswith(OPTION_PREFIX):
            return
        record = db.execute("""
            UPDATE evidence_reservations SET attempt=?,exercise_lease=?
            WHERE alias=? AND issued < ? AND expires >= ? AND attempt IS NULL
        """, (attempt, lease, product, lease, lease))
        if record.rowcount != 1:
            raise ValueError("Evidence reservation is unavailable for this exercise")

    def status(self):
        with closing(self.worker.connect()) as db, self.worker.write(db):
            self.worker.assert_lineage(db)
            return db.execute("""
                SELECT alias,product,issued,expires,premium,attempt,exercise_lease
                FROM evidence_reservations ORDER BY issued,product
            """).fetchall()
