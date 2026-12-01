"""Synthetic haystack suite: 1-3 hop entity chains inside logs, JSONL, Python
code and prose, 10k-50k cl100k tokens.

Each case has a query that names an anchor entity E0, and n hop lines:
  hop 1 links E0 -> E1, hop 2 links E1 -> E2, hop 3 links E2 -> E3.
Two variants share every byte except the hop 2 and hop 3 lines:
  gap:     hops 2 and 3 share no content word with the query (checked);
  control: hops 2 and 3 also mention E0 or query words (checked).
Hop 1 always shares a word with the query. 1-hop cases are identical in
both variants.

The filler is generated from the same carrier format: generic lines, lines in
the same shape as hop lines but with fresh entities (so a hop line is not
structurally unique), and a few lines that mention E0 without being evidence.
Two filler mixes: "main" draws 10% of filler lines in hop shape, "dense"
draws 50% (a stress variant; see P_HOP). No filler line mentions E1..E3. Hop lines sit at least MIN_GAP lines apart, so
trim's one-line context window cannot carry one hop into the next.

Everything is drawn from random.Random seeded with a string per case, so the
suite is identical across runs and Python versions.
"""

from __future__ import annotations

import random
import re
from string import Template

from . import text

MIN_TOKENS, MAX_TOKENS = 10000, 50000
MIN_GAP = 20
FORMATS = ("log", "jsonl", "code", "prose")
HOP_COUNTS = (1,) * 3 + (2,) * 6 + (3,) * 6  # per template: 3 one-hop, 6 two-hop, 6 three-hop
# Share of filler lines drawn in the shape of a hop line (fresh entities).
# "main": 10%. "dense": 50%, a stress variant. In the log cases, WARN and
# ERROR lines are about 20% of lines in "main" and 38% in "dense".
P_HOP = {"main": 0.1, "dense": 0.5}
SUITE_NAMES = {
    "main": {"gap": "haystack_gap", "ctrl": "haystack_control"},
    "dense": {"gap": "haystack_dense_gap", "ctrl": "haystack_dense_control"},
}

# ------------------------------------------------------------------ pools

SVC_WORDS = "ledger billing auth search catalog inventory payments notify ingest report profile gateway session orders pricing shipping media export audit ranker".split()
SVC_SUFFIX = "api svc worker proxy daemon".split()
JOB_A = "cfg schema cache blob queue token index shard".split()
JOB_B = "loader migrator indexer compactor warmer sweeper".split()
HOST_P = "rk nd kx ap zt".split()
MOUNTS = "/var/lib/containerd /data /mnt/scratch /var/log /srv/blobs".split()
DB_A, DB_B = "pg mysql redis mongo".split(), "main replica shard cold".split()
TABLE_A, TABLE_B = "user event txn audit metric session".split(), "log history archive rollup facts".split()
USERS = "jmalik tchen rbose ookafor lfischer svance dkim mrossi apetrov hsato".split()
POLICY_A = "rot ttl sec std".split()
PLUGIN_A, PLUGIN_B = "geo pdf img ocr zip xml".split(), "kit lib pack core".split()
BUCKET_A, BUCKET_B = "raw cold landing staging archive".split(), "events dumps blobs extracts".split()
ROLE_A = "etl reader sync batch ops".split()
PATHS = "users orders items carts invoices search sessions tokens".split()
CARRIERS = "UPS DHL FedEx PostNL Bring GLS".split()
CITIES = "Lisbon Utrecht Bergen Valencia Porto Ghent Tallinn Lyon Graz Turin Aarhus Bilbao".split()
REGIONS_EU = "eu-west eu-central us-east ap-south".split()
TIERS = "gold silver bronze standard".split()
CURRENCIES = "CHF EUR SEK NOK DKK PLN CZK".split()
STAGES = "lint build package sign scan publish".split()
FLAG_A, FLAG_B = "new beta fast smart async".split(), "checkout search upload inbox billing".split()
FUNC_A, FUNC_B = "load fetch list sync scan".split(), "invoices accounts events orders users".split()
CONST_A = "STRIDE SLAB WINDOW QUOTA CHUNK BLOCK FRAME TIER SPAN".split()
CONST_B = "UNIT BASE CAP COUNT LEN MAX".split()
APPS = "orca kestrel heron lynx otter".split()
CLS_A, CLS_B = "Invoice Ledger Shipment Account Report Session".split(), "Client Handler Worker Service Gateway".split()
BASE_A, BASE_B = "Resilient Durable Guarded Patient Sturdy".split(), "Base Core Mixin Proto".split()
FN2_A, FN2_B = "resolve probe peek consult fetch".split(), "entry slot record cell".split()
FIRST = "Marlow Ines Tobias Priya Henrik Amara Lucien Sofia Dmitri Keiko Rafael Odette Callum Yara Bastian Leona Matteo Nadia Emeric Talia".split()
LAST = "Okafor Lindqvist Moreau Castell Varga Nakamura Albrecht Quill Serrano Holloway Brandt Achebe Fontaine Kowal Ibarra Whitlock Sato Petrov Delacroix Rourke".split()
ORG_A, ORG_B = "Tessa Brigh Corva Vel Ostra Marro Quen Halde Sorv Lumi".split(), "line water ford tek nova gate mark wyn dale crest".split()
ORG_C = "Systems Holdings Group Labs Industries Partners".split()
TOWN_B = "holt by wick stad mere ton".split()
REGIONS = "Vessar Ondria Kaltmark Peralta Serravel Drummond Ostval Brenna".split()
LANGS = "Basque Frisian Occitan Romansh Sorbian Ladin Breton Galician".split()
INSTR = "cello|oboe|twelve-string guitar|upright bass|harmonium|bandoneon".split("|")
BAND_A, BAND_B = "Velvet Hollow Paper Northern Silver Quiet".split(), "Lanterns Engines Foxes Tides Harbours Orchards".split()
ALIASES = "Marrow Saffron Kestrel Juniper Halyard Ember Thistle".split()
COMMITTEE = "Harbor Works Panel|Civic Assets Board|Waterfront Review Board|Capital Works Group|Bridges and Roads Panel".split("|")
DEPTS = "Office of Coastal Planning|Department of Public Works|Bureau of Transit|Office of Urban Renewal|Department of Parks".split("|")
PROJECTS = "Northgate Bridge|Elm Street Tunnel|Riverside Tram|Old Quay Seawall|Hillcrest Reservoir".split("|")
SHIPS = "Corwen Halcyon Meridian Valkyr Peregrine Albatross Tern".split()
EXPEDS = "Halvard Brennan Ostrander Kittredge Marsh Lindgren".split()
FLEETS = "Sable Gannet Fulmar Skua Petrel Grebe".split()


def _ents(rng: random.Random) -> dict:
    """One draw of every placeholder any template uses."""
    c = rng.choice
    n = rng.randint
    first, last = c(FIRST), c(LAST)
    return {
        "svc": f"{c(SVC_WORDS)}-{c(SVC_SUFFIX)}",
        "svc2": f"{c(SVC_WORDS)}-{c(SVC_SUFFIX)}",
        "job": f"{c(JOB_A)}-{c(JOB_B)}-{n(2, 98)}",
        "host": f"{c(HOST_P)}-{n(10, 99)}",
        "mount": c(MOUNTS),
        "pct": str(n(81, 99)),
        "ms": str(n(12, 4800)),
        "db": f"{c(DB_A)}-{c(DB_B)}-{n(1, 9)}",
        "table": f"{c(TABLE_A)}_{c(TABLE_B)}",
        "user": c(USERS),
        "kid": f"k{n(1000, 9999)}{c('abcdef')}",
        "policy": f"pol-{c(POLICY_A)}-{n(10, 99)}",
        "plugin": f"{c(PLUGIN_A)}{c(PLUGIN_B)}",
        "pool": f"arena-{n(2, 64)}",
        "mib": str(c([256, 512, 768, 1024, 2048])),
        "cg": f"slice-{n(100, 999)}",
        "bucket": f"{c(BUCKET_A)}-{c(BUCKET_B)}-{n(1, 99)}",
        "role": f"role/{c(ROLE_A)}-{n(10, 99)}",
        "ticket": f"CHG-{n(10000, 99999)}",
        "path": c(PATHS),
        "small": str(n(1, 9)),
        "n": str(n(100, 99999)),
        "sec": str(n(1, 900)),
        "o": str(n(1, 254)),
        "order": f"ORD-{n(100000, 999999)}",
        "ful": f"FUL-{n(10000, 99999)}",
        "hub": f"HUB-{n(100, 999)}",
        "carrier": c(CARRIERS),
        "city": c(CITIES),
        "person": f"{first} {last}",
        "team": f"T-{n(1000, 9999)}",
        "lead": f"E{n(10000, 99999)}",
        "leadname": f"{c(FIRST)} {c(LAST)}",
        "flag": f"{c(FLAG_A)}_{c(FLAG_B)}",
        "seg": f"seg-{n(100, 999)}",
        "plan": f"rp-{n(1000, 9999)}",
        "region": c(REGIONS_EU),
        "inv": f"INV-{n(100000, 999999)}",
        "cust": f"cus_{n(16**7, 16**8 - 1):x}",
        "amt": f"{n(100, 99999)}.{n(0, 99):02d}",
        "contract": f"K-{n(1000, 9999)}",
        "tier": c(TIERS),
        "cur": c(CURRENCIES),
        "run": f"run-{n(10000, 99999)}",
        "art": f"art-{n(16**5, 16**6 - 1):x}",
        "stage": f"stage-{c(STAGES)}",
        "func": f"{c(FUNC_A)}_{c(FUNC_B)}",
        "func2": f"{c(FUNC_A)}_{c(FUNC_B)}",
        "A": f"{c(CONST_A)}_{c(CONST_B)}",
        "B": f"{c(CONST_A)}_{c(CONST_B)}",
        "app": c(APPS),
        "ENV": f"{c(APPS).upper()}_{c(CONST_A)}_{c(CONST_B)}",
        "port": str(n(1025, 65000)),
        "cls": f"{c(CLS_A)}{c(CLS_B)}",
        "base1": f"{c(BASE_A)}{c(BASE_B)}",
        "base2": f"{c(BASE_A)}{c(BASE_B)}",
        "f2": f"{c(FN2_A)}_{c(FN2_B)}",
        "f3": f"{c(FN2_A)}_{c(FN2_B)}",
        "org1": f"{c(ORG_A)}{c(ORG_B)} {c(ORG_C)}",
        "org2": f"{c(ORG_A)}{c(ORG_B)} {c(ORG_C)}",
        "year": str(n(1961, 2023)),
        "band": f"The {c(BAND_A)} {c(BAND_B)}",
        "p2": f"{c(FIRST)} {c(LAST)}",
        "alias": c(ALIASES),
        "instr": c(INSTR),
        "committee": c(COMMITTEE),
        "dept": c(DEPTS),
        "project": c(PROJECTS),
        "town": f"{c(ORG_A)}{c(TOWN_B)}",
        "rgn": c(REGIONS),
        "lang": c(LANGS),
        "exped": c(EXPEDS),
        "fleet": c(FLEETS),
        "ship": f"{c(['HMS', 'SS', 'RV'])} {c(SHIPS)}",
        "first": c(FIRST),
    }


# ------------------------------------------------------------------ templates
# anchor: the query's entity (E0). links: the chain entities E1..E3, in hop
# order; filler never mentions them. hops/ctrl: hop lines for the gap and
# control variants (ctrl[0] is hop 1, identical in both). decoys: filler
# lines that mention E0.

T = Template

TEMPLATES = [
    # ---------------- log (the renderer adds a timestamp)
    dict(fmt="log", name="deploy", anchor="svc", links=["job", "host", "mount"],
         query="Why did the $svc deploy fail?",
         hops=["ERROR deployer: rollout of $svc aborted, blocked on job $job",
               "WARN scheduler: job $job evicted from host $host",
               "ERROR kubelet: host $host reports disk pressure on $mount ($pct% used)"],
         ctrl=[None,
               "WARN scheduler: job $job evicted from host $host during the $svc deploy",
               "ERROR kubelet: host $host reports disk pressure on $mount ($pct% used), $svc deploy affected"],
         decoys=["INFO $svc: health check passed", "INFO deployer: rollout of $svc step $small/10 healthy",
                 "INFO $svc: GET /v1/$path 200 $ms ms"]),
    dict(fmt="log", name="latency", anchor="svc", links=["db", "table", "user"],
         query="What caused the latency spike on $svc?",
         hops=["WARN $svc: p99 latency $ms ms, upstream $db slow",
               "INFO $db: autovacuum started on table $table",
               "INFO cron: bulk import into $table triggered by $user"],
         ctrl=[None,
               "INFO $db: autovacuum started on table $table, $svc latency rising",
               "INFO cron: bulk import into $table triggered by $user, may affect $svc latency"],
         decoys=["INFO $svc: GET /v1/$path 200 $ms ms", "DEBUG $svc: cache hit ratio 0.$small$small",
                 "INFO $svc: connection pool size $small"]),
    dict(fmt="log", name="auth", anchor="svc", links=["kid", "policy", "user"],
         query="Why is $svc rejecting requests with 401?",
         hops=["ERROR $svc: request rejected (401), signing key $kid not found",
               "INFO keystore: key $kid retired by policy $policy",
               "INFO config: policy $policy sets max age 6h, edited by $user"],
         ctrl=[None,
               "INFO keystore: key $kid retired by policy $policy, $svc still using it",
               "INFO config: policy $policy sets max age 6h, edited by $user ($svc requests)"],
         decoys=["INFO $svc: POST /v1/$path 201 $ms ms", "INFO $svc: health check passed",
                 "DEBUG $svc: config reload, $small keys changed"]),
    dict(fmt="log", name="crash", anchor="svc", links=["plugin", "pool", "cg"],
         query="Why does $svc keep restarting?",
         hops=["WARN supervisor: $svc exited with code 137 after loading plugin $plugin",
               "DEBUG loader: plugin $plugin maps buffer pool $pool at init",
               "WARN mem: buffer pool $pool capped at $mib MiB by cgroup $cg"],
         ctrl=[None,
               "DEBUG loader: plugin $plugin maps buffer pool $pool at init of $svc",
               "WARN mem: buffer pool $pool capped at $mib MiB by cgroup $cg, $svc restarting"],
         decoys=["INFO supervisor: $svc started (pid $n)", "INFO $svc: health check passed",
                 "INFO $svc: GET /v1/$path 200 $ms ms"]),
    dict(fmt="log", name="report", anchor="svc", links=["bucket", "role", "ticket"],
         query="Why is the nightly report from $svc empty?",
         hops=["WARN $svc: nightly report has 0 rows, source bucket $bucket unreadable",
               "ERROR storage: access to bucket $bucket revoked for role $role",
               "INFO iam: role $role detached under change $ticket"],
         ctrl=[None,
               "ERROR storage: access to bucket $bucket revoked for role $role, blocks $svc nightly report",
               "INFO iam: role $role detached under change $ticket (used by $svc report)"],
         decoys=["INFO $svc: export batch $n written", "INFO $svc: health check passed",
                 "DEBUG $svc: config reload, $small keys changed"]),
    # ---------------- jsonl
    dict(fmt="jsonl", name="order", anchor="order", links=["ful", "hub", "city"],
         query="Which warehouse is order $order shipped from?",
         hops=['{"type": "order", "id": "$order", "status": "packed", "fulfilment": "$ful"}',
               '{"type": "fulfilment", "id": "$ful", "carrier": "$carrier", "hub": "$hub"}',
               '{"type": "hub", "id": "$hub", "site": "$city DC-$small"}'],
         ctrl=[None,
               '{"type": "fulfilment", "id": "$ful", "order": "$order", "carrier": "$carrier", "hub": "$hub"}',
               '{"type": "hub", "id": "$hub", "site": "$city DC-$small", "serves_order": "$order"}'],
         decoys=['{"event": "order_viewed", "order": "$order", "user": "$user", "ms": $ms}',
                 '{"event": "email_sent", "order": "$order", "template": "receipt"}']),
    dict(fmt="jsonl", name="team", anchor="person", links=["team", "lead", "leadname"],
         query="Who signs off expenses for $person?",
         hops=['{"kind": "employee", "name": "$person", "team": "$team"}',
               '{"kind": "team", "id": "$team", "lead": "$lead"}',
               '{"kind": "staff", "id": "$lead", "display_name": "$leadname"}'],
         ctrl=[None,
               '{"kind": "team", "id": "$team", "lead": "$lead", "member": "$person"}',
               '{"kind": "staff", "id": "$lead", "display_name": "$leadname", "reports": ["$person"]}'],
         decoys=['{"event": "login", "name": "$person", "ip": "10.$o.$o.$o"}',
                 '{"event": "badge_scan", "name": "$person", "door": "D$small"}']),
    dict(fmt="jsonl", name="flag", anchor="flag", links=["seg", "plan", "region"],
         query="Is the $flag flag on in production?",
         hops=['{"flag": "$flag", "state": "inherit", "parent": "$seg"}',
               '{"segment": "$seg", "rollout": "$plan"}',
               '{"plan": "$plan", "percent": $pct, "region": "$region"}'],
         ctrl=[None,
               '{"segment": "$seg", "rollout": "$plan", "flags": ["$flag"]}',
               '{"plan": "$plan", "percent": $pct, "region": "$region", "flag": "$flag"}'],
         decoys=['{"event": "flag_evaluated", "flag": "$flag", "user": "$user", "result": false}',
                 '{"event": "flag_evaluated", "flag": "$flag", "user": "$user", "result": true}']),
    dict(fmt="jsonl", name="invoice", anchor="inv", links=["cust", "contract", "cur"],
         query="What currency is invoice $inv billed in?",
         hops=['{"invoice": "$inv", "customer": "$cust", "amount": $amt}',
               '{"customer": "$cust", "contract": "$contract", "tier": "$tier"}',
               '{"contract": "$contract", "terms": "net30", "denomination": "$cur"}'],
         ctrl=[None,
               '{"customer": "$cust", "contract": "$contract", "tier": "$tier", "last_invoice": "$inv"}',
               '{"contract": "$contract", "terms": "net30", "denomination": "$cur", "invoice_ref": "$inv"}'],
         decoys=['{"event": "invoice_viewed", "invoice": "$inv", "user": "$user"}',
                 '{"event": "pdf_rendered", "invoice": "$inv", "pages": $small}']),
    dict(fmt="jsonl", name="pipeline", anchor="run", links=["art", "stage", "host"],
         query="Why did pipeline run $run stop?",
         hops=['{"run": "$run", "state": "halted", "waiting_on": "$art"}',
               '{"artifact": "$art", "produced_by": "$stage"}',
               '{"stage": "$stage", "exit": "oom", "node": "$host"}'],
         ctrl=[None,
               '{"artifact": "$art", "produced_by": "$stage", "run": "$run"}',
               '{"stage": "$stage", "exit": "oom", "node": "$host", "for_run": "$run"}'],
         decoys=['{"event": "run_queued", "run": "$run", "user": "$user"}',
                 '{"event": "log_chunk", "run": "$run", "bytes": $n}']),
    # ---------------- code (Python)
    dict(fmt="code", name="const", anchor="func", links=["A", "B"],
         query="What default page size does $func use?",
         hops=["def $func(cursor, size=$A): return cursor.fetch(size)",
               "$A = $B * 2",
               "$B = $n"],
         ctrl=[None,
               "$A = $B * 2  # default page size for $func",
               "$B = $n  # base of the $func page size"],
         decoys=["    rows = $func(cur)", "    for row in $func(cursor):"]),
    dict(fmt="code", name="path", anchor="func", links=["A", "B"],
         query="Where does $func read its settings from?",
         hops=["def $func(): return load_toml($A)",
               "$A = os.path.join($B, 'app.toml')",
               "$B = '/etc/$app'"],
         ctrl=[None,
               "$A = os.path.join($B, 'app.toml')  # settings file read by $func",
               "$B = '/etc/$app'  # settings root for $func"],
         decoys=["    cfg = $func()", "    log.debug('calling $func')"]),
    dict(fmt="code", name="class", anchor="cls", links=["base1", "base2"],
         query="What retry limit does $cls use?",
         hops=["class $cls($base1): pass",
               "class $base1($base2): pass",
               "class $base2: max_attempts = $small"],
         ctrl=[None,
               "class $base1($base2): pass  # retry limit base for $cls",
               "class $base2: max_attempts = $small  # retry limit used by $cls"],
         decoys=["    client = $cls(endpoint)", "    assert isinstance(obj, $cls)"]),
    dict(fmt="code", name="call", anchor="func", links=["f2", "f3"],
         query="What does $func fall back to when the lookup misses?",
         hops=["def $func(key): return $f2(key)",
               "def $f2(k): return $f3(k, None)",
               "def $f3(k, default): return STORE.get(k, default)"],
         ctrl=[None,
               "def $f2(k): return $f3(k, None)  # lookup path of $func",
               "def $f3(k, default): return STORE.get(k, default)  # fall back for $func lookup misses"],
         decoys=["    value = $func(name)", "    cached = $func(key) or compute(key)"]),
    dict(fmt="code", name="env", anchor="func", links=["A", "ENV", "B"],
         query="Which port does $func listen on?",
         hops=["def $func(): server.listen($A)",
               "$A = int(os.environ.get('$ENV', $B))",
               "$B = $port"],
         ctrl=[None,
               "$A = int(os.environ.get('$ENV', $B))  # port that $func listens on",
               "$B = $port  # default port for $func"],
         decoys=["    thread = Thread(target=$func)", "    $func()"]),
    # ---------------- prose (one sentence per line)
    dict(fmt="prose", name="employer", anchor="person", links=["org1", "org2", "city"],
         query="In which city is $person's employer headquartered?",
         hops=["$person has worked at $org1 since $year.",
               "$org1 is a subsidiary of $org2.",
               "$org2 keeps its main offices in $city."],
         ctrl=[None,
               "$org1, $person's employer, is a subsidiary of $org2.",
               "$org2, which owns $person's employer, keeps its main offices in $city."],
         decoys=["$person spoke at a trade fair in $city in $year.", "$person gave a short interview to a local paper."]),
    dict(fmt="prose", name="band", anchor="band", links=["p2", "alias", "instr"],
         query="What instrument does the founder of $band play?",
         hops=["$band was started in $year by $p2.",
               "$p2 is better known by the stage name $alias.",
               "$alias performs on a $instr."],
         ctrl=[None,
               "$p2, founder of $band, is better known by the stage name $alias.",
               "$alias, founder of $band, performs on a $instr."],
         decoys=["$band toured the coast in $year.", "$band released a live album in $year."]),
    dict(fmt="prose", name="committee", anchor="project", links=["committee", "dept", "leadname"],
         query="Who chaired the committee that approved the $project budget?",
         hops=["The $project budget was approved by the $committee.",
               "The $committee was overseen that year by the head of the $dept.",
               "The $dept was led by $leadname."],
         ctrl=[None,
               "The $committee, the committee behind the $project budget, was overseen that year by the head of the $dept.",
               "The $dept, which chaired the $project budget committee, was led by $leadname."],
         decoys=["Work on the $project was delayed by weather in $year.", "The $project drew protests from residents."]),
    dict(fmt="prose", name="hometown", anchor="person", links=["town", "rgn", "lang"],
         query="What language is spoken in $person's hometown?",
         hops=["$person was born and raised in $town.",
               "$town lies within the $rgn province.",
               "Most residents of $rgn speak $lang."],
         ctrl=[None,
               "$town, $person's hometown, lies within the $rgn province.",
               "Most residents of $rgn, home to $person's hometown, speak $lang."],
         decoys=["$person moved abroad in $year.", "$person later wrote a memoir about student life."]),
    dict(fmt="prose", name="expedition", anchor="person", links=["exped", "fleet", "ship"],
         query="Which ship carried $person on the polar expedition?",
         hops=["$person signed on to the $exped expedition in $year.",
               "The $exped party sailed with the $fleet flotilla.",
               "The $fleet flotilla was led by the $ship."],
         ctrl=[None,
               "The $exped party, which carried $person, sailed with the $fleet flotilla.",
               "The $fleet flotilla, on the polar expedition with $person, was led by the $ship."],
         decoys=["$person kept a diary for most of $year.", "$person returned home with frostbite."]),
]

# Generic filler, by format.
GENERIC = {
    "log": [
        "INFO $svc: GET /v1/$path 200 $ms ms", "INFO $svc: POST /v1/$path 201 $ms ms",
        "DEBUG $svc: cache hit ratio 0.$small$small", "INFO scheduler: job $job scheduled on host $host",
        "INFO scheduler: job $job completed in $sec s", "WARN $svc: retrying call to $svc2 (attempt $small)",
        "INFO kubelet: host $host heartbeat ok", "DEBUG gc: pause $ms ms heap $mib MiB",
        "INFO $db: checkpoint complete, $small wal segments", "WARN $svc: slow query on $db took $ms ms",
        "INFO deployer: rollout of $svc step $small/10 healthy", "ERROR $svc: upstream $svc2 timed out after $ms ms",
        "INFO auth: user $user logged in from 10.$o.$o.$o", "INFO cron: job $job finished, exit 0",
        "DEBUG $svc: config reload, $small keys changed", "INFO storage: bucket $bucket lifecycle rule applied",
        "WARN kubelet: host $host cpu throttling $pct%", "INFO metrics: flushed $n series",
        "INFO $svc: connection pool size $small", "ERROR $svc: failed to parse payload from $svc2",
        "INFO $svc: request req-$n completed in $ms ms", "DEBUG $svc: exported $small spans",
        "INFO kubelet: pod $svc-$n ready on host $host", "DEBUG scheduler: queue depth $small",
        "INFO $db: replication lag $ms ms", "INFO $svc: feature flags refreshed",
        "DEBUG $svc: GET /healthz 200", "INFO gateway: route /v1/$path -> $svc",
        "INFO $svc: processed batch $n ($small items)", "DEBUG http: keepalive reused for $svc2",
        "INFO $svc: GET /v1/$path 304 $ms ms", "INFO cron: job $job started",
    ],
    "jsonl": [
        '{"event": "page_view", "user": "$user", "path": "/$path", "ms": $ms}',
        '{"type": "metric", "name": "$path.latency", "value": $ms}',
        '{"kind": "audit", "actor": "$user", "action": "update", "target": "$ticket"}',
        '{"type": "session", "id": "sess_$n", "user": "$user", "ttl": $sec}',
        '{"event": "cart_updated", "user": "$user", "items": $small}',
        '{"type": "shipment_scan", "carrier": "$carrier", "city": "$city", "seq": $n}',
        '{"kind": "employee", "name": "$leadname", "office": "$city"}',
        '{"event": "deploy", "service": "$svc", "version": "1.$small.$o"}',
        '{"type": "price", "sku": "SKU-$n", "currency": "$cur", "value": $amt}',
        '{"event": "job_done", "job": "$job", "seconds": $sec}',
    ],
    "code": [
        "$A = $n", "$B = $A * $small", "$A = int(os.environ.get('$ENV', $small))",
    ],
    "prose": [
        "$person moved to $town in $year.", "$org1 reported a loss in $year.",
        "The $committee met twice that spring.", "$person studied history at the university in $city.",
        "Rainfall in $rgn was unusually high in $year.", "$band released their second album in $year.",
        "$org1 opened a new office in $city.", "$p2 married in $year and settled in $town.",
        "The $exped expedition mapped part of the northern coast.", "The $dept published a report on housing.",
        "Local newspapers covered the story for several weeks.", "$town is known for its spring market.",
        "$org2 hired $small hundred staff that year.", "The $fleet flotilla wintered near the ice shelf.",
        "$p2 joined $org2 as an apprentice.", "The festival in $town drew record crowds in $year.",
    ],
}

CODE_BODY = [
    "    $A_lower = $func2($small)", "    if not data:", "        return None", "    log.info('done %s', $small)",
    "    result = {}", "    for item in items:", "        result[item.id] = item", "    return result",
    "    total += $small", "    raise ValueError('bad input')",
]

LINK_RE_CACHE: dict = {}


def _sub(template: str, e: dict) -> str:
    e = dict(e)
    e.setdefault("A_lower", e["A"].lower())
    return T(template).substitute(e)


def _mentions(line: str, value: str) -> bool:
    pat = LINK_RE_CACHE.get(value)
    if pat is None:
        pat = re.compile(r"(?<![\w-])" + re.escape(value) + r"(?![\w-])")
        LINK_RE_CACHE[value] = pat
    return pat.search(line) is not None


def _chain(tpl: dict, rng: random.Random, hops: int) -> dict:
    """Draw entities until the overlap conditions hold."""
    for _ in range(1000):
        e = _ents(rng)
        query = _sub(tpl["query"], e)
        gap = [_sub(h, e) for h in tpl["hops"][:hops]]
        ctrl = [gap[0]] + [_sub(h, e) for h in tpl["ctrl"][1:hops]]
        links = [e[k] for k in tpl["links"]]
        anchor = e[tpl["anchor"]]
        ok = text.shares_word(query, gap[0])
        ok = ok and all(not text.shares_word(query, h) for h in gap[1:])
        ok = ok and all(text.shares_word(query, h) for h in ctrl[1:])
        ok = ok and len(set(links + [anchor])) == len(links) + 1
        ok = ok and not any(_mentions(anchor, v) or _mentions(v, anchor) for v in links)
        if ok:
            return {"e": e, "query": query, "gap": gap, "ctrl": ctrl, "links": links, "anchor": anchor}
    raise RuntimeError("could not draw a chain for " + tpl["name"])


def _filler_line(fmt: str, rng: random.Random, chain: dict, same_fmt: list[dict], p_hop: float) -> str:
    """A generic line, or (with probability p_hop) a hop-shaped line with
    fresh entities."""
    for _ in range(1000):
        e = _ents(rng)
        if rng.random() >= p_hop:
            line = _sub(rng.choice(GENERIC[fmt]), e)
        else:
            tpl = rng.choice(same_fmt)
            line = _sub(rng.choice(tpl["hops"]), e)
        if not any(_mentions(line, v) for v in chain["links"]) and not _mentions(line, chain["anchor"]):
            return line
    raise RuntimeError("could not draw a filler line")


def _filler_blocks(fmt: str, rng: random.Random, chain: dict, same_fmt: list[dict], p_hop: float) -> list[list[str]]:
    if fmt in ("log", "jsonl"):
        return [[_filler_line(fmt, rng, chain, same_fmt, p_hop)]]
    if fmt == "prose":
        block = [_filler_line(fmt, rng, chain, same_fmt, p_hop) for _ in range(rng.randint(3, 7))]
        return [block + [""]]
    # code: a small function, or a run of one-line definitions, then a blank line
    if rng.random() < 0.5:
        for _ in range(1000):
            e = _ents(rng)
            head = _sub("def $func2(items, data=None):", e)
            body = [_sub(b, e) for b in rng.sample(CODE_BODY, rng.randint(2, 6))]
            block = [head] + body + [""]
            if not any(_mentions(ln, v) for ln in block for v in chain["links"] + [chain["anchor"]]):
                return [block]
        raise RuntimeError("could not draw a code block")
    return [[_filler_line(fmt, rng, chain, same_fmt, p_hop) for _ in range(rng.randint(1, 4))] + [""]]


def _timestamp(i: int, base: int) -> str:
    t = base + i * 7  # 0.7 s per line, in tenths of a second
    s, tenth = divmod(t, 10)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"2026-03-04T{h % 24:02d}:{m:02d}:{sec:02d}.{tenth}00Z "


def build_case(tpl: dict, k: int, hops: int, seed: str, variant: str = "main") -> tuple[dict, dict]:
    """Return the (gap, control) pair for one template draw. The variant sets
    the share of hop-shaped filler lines; the chain, query and target length
    do not depend on it."""
    p_hop = P_HOP[variant]
    cid = f"{tpl['fmt']}-{tpl['name']}-{k:02d}"
    rng = random.Random(f"haystack:{seed}:{cid}")
    chain = _chain(tpl, rng, hops)
    fmt = tpl["fmt"]
    same_fmt = [t for t in TEMPLATES if t["fmt"] == fmt]
    target = rng.randint(MIN_TOKENS, MAX_TOKENS)
    blocks: list[list[str]] = []
    if fmt == "code":
        blocks.append(["# file: app/core.py", "import os", "import logging", ""])
    prefix = _timestamp(0, 0) if fmt == "log" else ""  # logs get a timestamp per line
    total = sum(text.count_tokens_many([prefix + h + "\n" for h in chain["gap"]]))
    while total < target:
        new = _filler_blocks(fmt, rng, chain, same_fmt, p_hop)
        if fmt == "code" and rng.random() < 0.04:
            new.insert(0, [f"# file: app/{rng.choice(FUNC_B)}_{rng.randint(1, 99)}.py", "import os", "import logging", ""])
        for b in new:
            blocks.append(b)
            total += sum(text.count_tokens_many([prefix + ln + "\n" for ln in b]))
    # decoys: lines that mention E0, spread over the filler
    n_decoys = rng.randint(3, 12)
    for _ in range(n_decoys):
        for _ in range(1000):
            d = _sub(rng.choice(tpl["decoys"]), {**_ents(rng), tpl["anchor"]: chain["anchor"]})
            if not any(_mentions(d, v) for v in chain["links"]):
                break
        else:
            raise RuntimeError("could not draw a decoy")
        pos = rng.randint(1, len(blocks) - 1)
        if fmt in ("log", "jsonl"):
            blocks.insert(pos, [d])
        elif fmt == "prose":
            b = blocks[pos]
            b.insert(rng.randint(0, len(b) - 1), d)
        else:
            b = blocks[pos]
            if b[0].startswith("def "):
                b.insert(rng.randint(1, len(b) - 1), d)
    filler = [ln for b in blocks for ln in b]
    for ln in filler:
        if any(_mentions(ln, v) for v in chain["links"]):
            raise RuntimeError(f"{cid}: a filler line names a chain entity: {ln}")
    # allowed insertion points: before a non-blank line inside prose
    # paragraphs, at block starts in code, anywhere in logs and JSONL
    starts, i = set(), 0
    for b in blocks:
        starts.add(i)
        i += len(b)
    if fmt == "prose":
        allowed = [i for i, ln in enumerate(filler) if ln]
    elif fmt == "code":
        allowed = sorted(s for s in starts if s > 0)
    else:
        allowed = list(range(1, len(filler)))
    allowed = [a for a in allowed if 5 <= a <= len(filler) - 5]
    for _ in range(10000):
        pos = sorted(rng.sample(allowed, hops))
        if all(b - a >= MIN_GAP for a, b in zip(pos, pos[1:])):
            break
    else:
        raise RuntimeError("could not place hops")
    order = list(range(hops))
    rng.shuffle(order)  # which hop goes to which position
    out = []
    for side in ("gap", "ctrl"):
        lines = list(filler)
        hop_at = {}
        for p, h in sorted(zip(pos, order), reverse=True):
            lines.insert(p, chain[side][h])
        # recover positions after insertion
        for idx, ln in enumerate(lines):
            for h in range(hops):
                if ln == chain[side][h]:
                    hop_at.setdefault(h, []).append(idx)
        for h in range(hops):
            if len(hop_at.get(h, [])) != 1:
                raise RuntimeError(f"{cid}: hop {h + 1} not unique")
        if fmt == "log":
            base = rng.randint(0, 20 * 36000) if side == "gap" else base
            lines = [_timestamp(i, base) + ln for i, ln in enumerate(lines)]
        name = SUITE_NAMES[variant][side]
        evidence = [{"line": hop_at[h][0], "hop": h + 1} for h in range(hops)]
        evidence.sort(key=lambda e: e["line"])
        case = {
            "id": cid,
            "suite": name,
            "cluster": f"{fmt}-{tpl['name']}",
            "query": chain["query"],
            "context": "\n".join(lines),
            "evidence": evidence,
            "meta": {"format": fmt, "template": tpl["name"], "hops": hops, "target_tokens": target},
        }
        for e in evidence:
            e["overlap"] = text.shares_word(case["query"], lines[e["line"]])
            want = e["hop"] == 1 or side == "ctrl"
            if e["overlap"] != want:
                raise RuntimeError(f"{cid} {side}: hop {e['hop']} overlap is {e['overlap']}")
        case["meta"]["decoys"] = sum(_mentions(ln, chain["anchor"]) for ln in filler)
        case["meta"]["tokens"] = text.count_tokens(case["context"])
        out.append(case)
    return out[0], out[1]


def build(seed: str, only: set | None = None, variant: str = "main") -> tuple[list[dict], list[dict]]:
    gap, ctrl = [], []
    for tpl in TEMPLATES:
        for k, hops in enumerate(HOP_COUNTS):
            cid = f"{tpl['fmt']}-{tpl['name']}-{k:02d}"
            if only is not None and cid not in only:
                continue
            g, c = build_case(tpl, k, hops, seed, variant)
            gap.append(g)
            ctrl.append(c)
    return gap, ctrl
