"""Small deterministic sweeps exercising the offline HF report without hardware."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import hf_report
    return hf_report


def _trial(mode, channel, snr, seed, frames_ok, seconds, retries):
    confirmed = frames_ok * 1500
    return dict(
        schema="fireball.hfbench.v1", operation="trial", bandwidth_hz=2700, sample_rate_hz=48000,
        mode=mode, channel=channel, snr_db=snr, seed=seed, frames=4, window=4, retries=1,
        turnaround_ms=500, impulses_per_s=0, confirmed_bytes=confirmed, confirmed_frames=frames_ok,
        recovered_frames=frames_ok, frame_bytes=1500, payload_bytes=6000, complete=frames_ok == 4,
        attempts=4 + retries, retry_frames=retries, ack_attempts=1, ack_ok=int(frames_ok > 0),
        seconds=seconds, data_s=seconds-1, turn_s=.5, ack_s=.25, timeout_s=.25,
        cpu_s=.5, reply_budget_ms=250, worst_reply_ms=260 if retries else 60,
        goodput_bps=8*confirmed/seconds, serial_bps=8*confirmed/(seconds+.5),
        occupied_99_hz=2570, peak_dbfs=-4,
    )


@pytest.fixture
def sweep():
    from hf_ai_modem.hfbench.channel import describe
    # Rates include exactly 10k, an incomplete run above 10k and a no-receipt run.
    runs = [(4, 4.8, 0), (4, 4, 0), (3, 3, 1), (0, 8, 4)]
    rows = [_trial("ofdm256", "stable", 32, i, *args) for i, args in enumerate(runs)]
    rows.extend(_trial("sc256", "good", 24, i, 4, 4, 0) for i in reversed(range(4)))
    return dict(
        schema="fireball.hfbench.sweep.v1", rows=rows,
        settings=dict(frames=4, window=4, retries=1, turnaround_ms=500, seed=0, trials=4,
                      impulses_per_s=0, workers=2),
        versions=dict(python="fixture", numpy="fixture", scipy="fixture"),
        channels={k: describe(k) for k in ("stable", "good")},
    )


def _model(html):
    tag = '<script type="application/json" id="source">'
    assert html.count(tag) == 1
    return json.loads(html.split(tag)[1].split("</script>")[0])


def test_pooled_airtime_strict_target_and_no_receipt(report, sweep):
    mixed, full = report.groups(sweep)
    assert mixed["rate"] == pytest.approx(8*(6000+6000+4500) / 19.8)
    assert mixed["serial"] == pytest.approx(8*(6000+6000+4500) / 21.8)
    assert [mixed[k] for k in ("runs", "full", "hits", "retries", "late", "zero")] == [4, 2, 1, 5, 2, 1]
    assert (mixed["low"], mixed["median"], mixed["high"]) == (0, 11000, 12000)
    assert full["rate"] == 12000 and full["hits"] == full["runs"]
    assert full["ids"] == [7, 6, 5, 4]


def test_cli_preserves_raw_data_and_escapes_script_boundary(report, sweep, tmp_path):
    attack = "</script><script>alert(1)</script> •"
    sweep["versions"]["python"] = attack
    source, output = tmp_path / "sweep.json", tmp_path / "result.html"
    source.write_text(json.dumps(sweep), encoding="utf-8")
    report.main([str(source), str(output)])
    html = output.read_text(encoding="utf-8")
    assert attack not in html and "__SWEEP_DATA__" not in html
    assert "<script src" not in html and "<link " not in html
    assert _model(html) == dict(raw=sweep, points=report.groups(sweep), target=10_000)
    with pytest.raises(SystemExit):
        report.main([str(source), str(source)])
    assert json.loads(source.read_text(encoding="utf-8")) == sweep


@pytest.mark.parametrize(("field", "value"), [
    ("operation", "generate"), ("confirmed_frames", 2), ("confirmed_bytes", 0),
    ("attempts", 10), ("retry_frames", -1), ("ack_ok", 0), ("frames", 5),
    ("snr_db", float("nan")), ("seconds", float("inf")), ("seconds", 0),
    ("turn_s", .1), ("goodput_bps", 0), ("serial_bps", 12345),
    ("complete", False), ("complete", 1), ("seed", 1), ("seed", 99),
    ("reply_budget_ms", 500), ("peak_dbfs", None), ("sample_rate_hz", 100),
])
def test_rejects_inconsistent_trials(report, sweep, field, value):
    sweep["rows"][0][field] = value
    with pytest.raises(ValueError):
        report.render(sweep)


def test_sparse_points_are_allowed_missing_trials_are_not(report, sweep):
    assert len(report.groups(sweep)) == 2
    sweep["rows"].pop()
    with pytest.raises(ValueError, match="unique seeds"):
        report.render(sweep)


def _endurance(seed=18, *, paced=True, complete=True, spacing=0, window=12):
    """One short final piece, missed on the first pass."""
    capacity, size = 1899, 1048576
    n = (size + capacity - 1)//capacity
    legs = []
    elapsed = 0.
    batch = (64//window)*window
    for start in range(0, n, batch):
        count = min(batch, n-start)
        legs.append(dict(
            start_s=elapsed, pass_number=1, frames=count, confirmed_frames=count-int(start+count == n),
            seconds=1.25*count+1, data_s=1.25*count, turn_s=.5, ack_s=.5, timeout_s=0.,
            ack_ok=1, ack_attempts=1, late_replies=0, expired_replies=0,
            occupied_99_hz=2520., reply_occupied_99_hz=2560.,
        ))
        elapsed += legs[-1]["seconds"]
    delay = max(0, spacing-2)
    legs.append(dict(
        start_s=elapsed+delay, pass_number=2, frames=1, confirmed_frames=int(complete),
        seconds=2.5, data_s=1.5, turn_s=.5, ack_s=.5, timeout_s=0.,
        ack_ok=int(complete), ack_attempts=1, late_replies=1, expired_replies=int(paced and not complete),
        occupied_99_hz=2530., reply_occupied_99_hz=2550.,
    ))
    if spacing:
        legs[-1]["repair_wait_s"] = delay
    elapsed += delay + 2.5
    received = size if complete else (n-1)*capacity
    wall = elapsed + 20 if paced else 4
    summed = {k: sum(leg[k] for leg in legs) for k in (
        "ack_attempts", "ack_ok", "late_replies", "expired_replies", "data_s", "timeout_s",
        "turn_s", "ack_s", "confirmed_frames",
    )}
    row = dict(
        schema="fireball.hfbench.v1", operation="endurance", mode="ofdm256", channel="skywave",
        bandwidth_hz=2700, sample_rate_hz=48000, snr_db=32, seed=seed, realtime=paced, window=window,
        payload_bytes=size, frame_bytes=capacity, frames=n, retries=1, retry_frames=1, attempts=n+1,
        confirmed_bytes=received, missing=[] if complete else [n-1], complete=complete, tag="a"*32,
        received_tag="a"*32 if complete else None, seconds=elapsed, goodput_bps=8*received/elapsed,
        wall_s=wall, wall_bps=8*received/wall if paced else None, max_occupied_99_hz=2560.,
        legs=legs, **summed,
    )
    if spacing:
        row.update(min_retry_s=spacing, repair_wait_s=delay)
    return row


def test_optional_directory_preserves_file_rows_separately(report, sweep, tmp_path):
    folder = tmp_path / "files"
    folder.mkdir()
    source = tmp_path / "short.json"
    source.write_text(json.dumps(sweep), encoding="utf-8")
    output = tmp_path / "result.html"
    cli = [str(source), str(output), "--endurance", str(folder)]
    with pytest.raises(SystemExit):
        report.main(cli)
    files = [_endurance(), _endurance(19, paced=False, spacing=8), _endurance(20, complete=False)]
    for i, row in enumerate(files):
        (folder / f"case-{i}.json").write_text(json.dumps(row), encoding="utf-8-sig")
    report.main(cli)
    model = _model(output.read_text(encoding="utf-8"))
    assert model["points"] == report.groups(sweep)
    assert model["raw"] == dict(sweep, endurance=files)
    assert _model(report.render(model["raw"])) == model
    assert "endurance" not in _model(report.render(sweep))["raw"]


@pytest.mark.parametrize(("field", "value"), [
    ("complete", False), ("received_tag", None), ("confirmed_bytes", 1048575),
    ("max_occupied_99_hz", 2520), ("missing", [1]), ("retry_frames", 0),
    ("late_replies", 0), ("expired_replies", 1), ("seconds", 10),
    ("goodput_bps", 10001), ("realtime", False), ("wall_bps", None), ("wall_s", .1),
    ("min_retry_s", 4), ("repair_wait_s", 0),
])
def test_invalid_file_metrics_rejected(report, sweep, field, value):
    row = _endurance(spacing=8)
    row[field] = value
    with pytest.raises(ValueError):
        report.render(sweep, [row])


def test_file_bytes_exclude_padding_and_spacing_is_charged_once(report, sweep):
    row = _endurance(paced=False, complete=False, spacing=8)
    row["missing"] = [0]  # Full-size missing piece instead of short final piece.
    with pytest.raises(ValueError, match="unique file bytes"):
        report.render(sweep, [row])
    row["missing"] = [row["frames"]-1]
    row["legs"][-1]["start_s"] -= 6
    with pytest.raises(ValueError, match="leg times"):
        report.render(sweep, [row])


def _soak(mode="ofdm256"):
    """Three consecutive files, one intact, one partial and one without a receipt."""
    from hf_ai_modem.hfbench.channel import describe
    from hf_soak import summary

    rows = []
    elapsed = 0.
    for i in range(3):
        r = _endurance(paced=False, complete=i == 0, spacing=8)
        del r["legs"], r["missing"]
        if i == 2:
            r.update(ack_ok=0, confirmed_bytes=0, confirmed_frames=0, goodput_bps=0)
        bits = 8*r["confirmed_bytes"]
        r.update(file=i, start_s=elapsed, mode=mode, window=12, turnaround_ms=500, impulses_per_s=0.,
                 tag=f"{i+1:032x}", cpu_s=4., response_overrun_s=.02,
                 completed_bps=r["goodput_bps"] if r["complete"] else 0,
                 serial_bps=bits/(r["seconds"]+4), adjusted_bps=bits/(r["seconds"]+.02))
        if r["complete"]:
            r["received_tag"] = r["tag"]
        rows.append(r)
        elapsed += r["seconds"]
    settings = {k: rows[0][k] for k in (
        "mode", "channel", "seed", "snr_db", "window", "retries", "turnaround_ms",
        "min_retry_s", "impulses_per_s",
    )}
    return dict(schema="fireball.hfbench.soak.v1", settings=dict(settings, seconds=1900., kib=1024),
                profile=describe("skywave"), rows=rows, totals=summary(rows))


def test_multiple_continuous_summaries_and_download(report, sweep, tmp_path):
    runs = [_soak(), _soak("sc256")]
    source, output = tmp_path / "sweep.json", tmp_path / "report.html"
    source.write_text(json.dumps(sweep), encoding="utf-8")
    args = [str(source), str(output)]
    for i, run in enumerate(runs):
        path = tmp_path / f"run{i}.json"
        path.write_text(json.dumps(run), encoding="utf-8")
        args.extend(["--soak", str(path)])
    report.main(args)
    model = _model(output.read_text(encoding="utf-8"))
    assert model["raw"] == dict(sweep, soaks=runs)
    assert model["points"] == report.groups(sweep)
    assert _model(report.render(model["raw"])) == model
    t = model["raw"]["soaks"][0]["totals"]
    assert t["files"] == 3 and t["complete"] == t["over_10k"] == 1
    assert t["intact_bps"] == 8*1048576/t["seconds"] < t["goodput_bps"]


@pytest.mark.parametrize("field", [
    "goodput_bps", "intact_bps", "confirmed_bytes", "intact_bytes", "seconds", "files", "over_10k",
    "complete", "max_occupied_99_hz", "retry_frames", "adjusted_bps", "serial_bps", "repair_wait_s",
])
def test_continuous_run_totals_reconcile(report, sweep, field):
    run = _soak()
    run["totals"][field] += 1
    with pytest.raises(ValueError, match="continuous run total"):
        report.render(sweep, soaks=[run])


@pytest.mark.parametrize(("field", "value"), [
    ("start_s", 0.), ("file", 2), ("confirmed_bytes", 9999), ("seconds", 0),
    ("mode", "sc256"), ("seed", 990), ("complete", True), ("tag", f"{1:032x}"),
    ("goodput_bps", 5), ("realtime", True), ("received_tag", "a"*32), ("cpu_s", -1),
])
def test_rejects_changed_or_discontinuous_files(report, sweep, field, value):
    run = _soak()
    run["rows"][1][field] = value
    with pytest.raises(ValueError):
        report.render(sweep, soaks=[run])


@pytest.mark.parametrize("duration", [30, 30000])
def test_continuous_run_finishes_at_first_file_after_minimum(report, sweep, duration):
    run = _soak()
    run["settings"]["seconds"] = duration
    with pytest.raises(ValueError, match="minimum duration"):
        report.render(sweep, soaks=[run])


def _impulse_pair(sweep, seed=27000):
    base = deepcopy(sweep)
    base["settings"].update(seed=seed, impulses_per_s=2)
    for row in base["rows"]:
        row.update(seed=row["seed"]+seed, impulses_per_s=2, tag=f"{row['seed']+seed:016x}")
    repaired = deepcopy(base)
    repaired["settings"].update(impulse_repair=True, workers=1)
    repaired["rows"] = [
        dict(_trial("ofdm256", "stable", 32, r["seed"], 4, 4, 0), tag=r["tag"],
             impulse_repair=True, impulse_repaired_frames=2, impulses_per_s=2)
        for r in reversed(base["rows"]) if r["mode"] == "ofdm256"
    ]
    return dict(baseline=base, repaired=repaired)


def _noisy_file(enabled, window=12):
    row = _endurance(42, paced=enabled, complete=enabled, window=window)
    row["impulses_per_s"] = 2.
    if enabled:
        row.update(impulse_repair=True, impulse_repaired_frames=2)
        for i, leg in enumerate(row["legs"]):
            leg["impulse_repaired_frames"] = 2 if i == 0 else 0
    return row


def test_pair_cli_preserves_all_modes_and_separate_sweep(report, sweep, tmp_path):
    directory = tmp_path / "files"
    directory.mkdir()
    source = tmp_path / "primary.json"
    source.write_text(json.dumps(sweep), encoding="utf-8")
    output = tmp_path / "report.html"
    args = [str(source), str(output), "--endurance", str(directory)]
    files = [_endurance(), _noisy_file(False), _noisy_file(True), _noisy_file(True, 24)]
    (directory/"normal.json").write_text(json.dumps(files[0]), encoding="utf-8")
    for i, row in enumerate(files[1:]):
        path = tmp_path / f"noise{i}.json"
        path.write_text(json.dumps(row), encoding="utf-8")
        args.extend(["--endurance", str(path)])
    pairs = [_impulse_pair(sweep), _impulse_pair(sweep, 31291)]
    for i, pair in enumerate(pairs):
        args.append("--impulse-pair")
        for key in ("baseline", "repaired"):
            path = tmp_path / f"{key}{i}.json"
            path.write_text(json.dumps(pair[key]), encoding="utf-8")
            args.append(str(path))
    report.main(args)
    model = _model(output.read_text(encoding="utf-8"))
    assert model["points"] == report.groups(sweep)
    assert model["raw"] == dict(sweep, impulse_pairs=pairs, endurance=files)
    assert _model(report.render(model["raw"])) == model
    assert [p["seed"] for p in model["comparisons"]] == [27000, 31291]
    before, after = (model["comparisons"][0][key] for key in ("baseline", "repaired"))
    assert before["runs"] == after["runs"] == 4
    assert before["full"] == 2 and before["hits"] == 1 and before["retries"] == 5
    assert before["intact"] == pytest.approx(8*12000/19.8)
    assert before["intact"] < before["rate"]
    assert after["intact"] == after["rate"] == 12000
    assert after["hits"] == after["full"] == 4 and after["recovered"] == 8


@pytest.mark.parametrize(("field", "value"), [
    ("seed", 55), ("tag", "1"*16), ("mode", "sc256"), ("snr_db", 30), ("channel", "good"),
    ("impulses_per_s", 3), ("impulse_repair", False), ("impulse_repaired_frames", 6),
])
def test_rejects_unmatched_receiver_row(report, sweep, field, value):
    pair = _impulse_pair(sweep)
    pair["repaired"]["rows"][0][field] = value
    with pytest.raises(ValueError):
        report.render(sweep, impulse_pairs=[pair])


@pytest.mark.parametrize("change", ["baseline", "setting", "channel", "rate", "mode"])
def test_rejects_unpaired_impulse_sweeps(report, sweep, change):
    pair = _impulse_pair(sweep)
    if change == "baseline":
        pair["baseline"]["rows"][0]["impulse_repair"] = True
    elif change == "setting":
        pair["repaired"]["settings"]["impulse_repair"] = False
    elif change == "channel":
        pair["repaired"]["channels"]["stable"]["delay_ms"] = 3.
    elif change == "rate":
        pair["repaired"]["settings"]["impulses_per_s"] = 1.
    else:
        pair["baseline"]["rows"] = pair["baseline"]["rows"][4:]
    with pytest.raises(ValueError):
        report.render(sweep, impulse_pairs=[pair])


def test_rejects_unreconciled_file_recovery_count(report, sweep):
    row = _noisy_file(True)
    row["impulse_repaired_frames"] += 1
    with pytest.raises(ValueError, match="impulse recoveries"):
        report.render(sweep, [row])


@pytest.mark.skipif(not shutil.which("node"), reason="Optional JS smoke test needs Node")
@pytest.mark.parametrize("files", [None, [
    _endurance(20, paced=False), _endurance(21, complete=False, spacing=8),
    _endurance(22), _endurance(23, paced=False),
]])
def test_matrix_and_filter_logic(report, sweep, files):
    """Run the actual JS with an in-memory DOM stub. No browser or npm needed."""
    html = report.render(
        sweep, files + [_noisy_file(False), _noisy_file(True), _noisy_file(True, 24)] if files else None,
        [_soak(), _soak("sc256")] if files else None,
        [_impulse_pair(sweep), _impulse_pair(sweep, 31291)] if files else None,
    )
    code = html.split("<script>")[1].split("</script>")[0]
    stub = """
const nodes = {};
const document = {
  documentElement:{style:{setProperty(){}}},
  getElementById(id) {
    return nodes[id] ??= {style:{setProperty(k,v){this[k]=v}},value:"",replaceChildren(){this.value=""},
      addEventListener(name,fn){this[name]=fn}, setAttribute(name,value){this[name]=value}};
  }
};
function Option(){}
document.getElementById("source").textContent=JSON.stringify(MODEL);
"""
    checks = """
const assert = require("node:assert/strict");
assert.equal((nodes.grid.innerHTML.match(/data-id=/g)||[]).length,2);
assert.equal((nodes.grid.innerHTML.match(/Untested/g)||[]).length,2);
assert.match(nodes.log.innerHTML,/No receipt/);
assert.match(nodes.log.innerHTML,/Partial/);
assert.match(nodes.detail.innerHTML,/11.00/);
nodes.channel.value="good";
nodes.channel.change();
assert.equal((nodes.grid.innerHTML.match(/data-id=/g)||[]).length,1);
assert.equal((nodes.log.innerHTML.match(/Target met/g)||[]).length,4);
assert.match(nodes.summary.innerHTML,/12.000/);
nodes.reset.click();
assert.equal((nodes.grid.innerHTML.match(/data-id=/g)||[]).length,2);
if (raw.endurance) {
  assert.equal(nodes.fileTitle.textContent,"1 MiB file transfers");
  assert.ok(nodes.fileRows.innerHTML.includes("Skywave · OFDM 256 · +32 dB"));
  assert.ok(!nodes.fileRows.innerHTML.includes("undefined"));
  assert.ok(!nodes.fileRows.innerHTML.includes("2 impulses/s"));
  assert.equal((nodes.noisefileRows.innerHTML.match(/<tr>/g)||[]).length,3);
  assert.ok(nodes.noisefileRows.innerHTML.includes("12 per window"));
  assert.ok(nodes.noisefileRows.innerHTML.includes("24 per window"));
  assert.ok(nodes.noisefileRows.innerHTML.includes("2 impulses/s · Repair on · 2 recovered"));
  assert.ok(nodes.noisefileRows.innerHTML.includes("2 impulses/s · Repair off"));
  assert.ok(nodes.fileCounts.textContent.includes("/4 complete"));
  assert.ok(nodes.pairs.innerHTML.includes("Seeds 27000–27003"));
  assert.ok(nodes.pairs.innerHTML.includes("Seeds 31291–31294"));
  assert.ok(nodes.pairs.innerHTML.includes("4.848"));
  assert.ok(!nodes.pairs.innerHTML.includes("undefined"));
  assert.equal((nodes.fileRows.innerHTML.match(/<tr>/g)||[]).length,3);
  assert.match(nodes.fileRows.innerHTML,/8 s spacing/);
  assert.match(nodes.fileRows.innerHTML,/Partial/);
  assert.match(nodes.fileRows.innerHTML,/1,048,576/);
  assert.match(nodes.fileRows.innerHTML,/Accelerated/);
  assert.equal((nodes.fileRows.innerHTML.match(/class="paced"/g)||[]).length,4);
  nodes.moreFiles.onclick();
  assert.equal((nodes.fileRows.innerHTML.match(/<tr>/g)||[]).length,4);
  nodes.moreFiles.onclick();
  assert.equal(nodes.moreFiles["aria-expanded"],"false");
} else {
  assert.equal(nodes.fileRows,undefined);
}
if (raw.soaks) {
  assert.ok(!nodes.soak.hidden && !nodes.soakJump.hidden);
  assert.equal((nodes.campaigns.innerHTML.match(/role="slider"/g)||[]).length,2);
  assert.ok(nodes.campaigns.innerHTML.includes("Skywave · SC 256 · +32 dB"));
  assert.ok(nodes.campaigns.innerHTML.includes(kb(raw.soaks[0].totals.intact_bps,3)));
  assert.ok(nodes.campaigns.innerHTML.includes(kb(raw.soaks[0].totals.goodput_bps,3)));
  assert.ok(!nodes.campaigns.innerHTML.includes("undefined"));
  assert.match(nodes.reading0.textContent,/File 1 · Target met/);
  nodes.sequence0.onkeydown({key:"ArrowRight",preventDefault(){}});
  assert.match(nodes.reading0.textContent,/File 2 · Partial/);
  nodes.sequence0.onkeydown({key:"End",preventDefault(){}});
  assert.match(nodes.reading0.textContent,/File 3 · No receipt/);
  assert.equal(nodes.sequence0["aria-valuenow"],"3");
  nodes.sequence0.getBoundingClientRect=()=>({left:10,width:300});
  nodes.sequence0.onpointerdown({clientX:22});
  assert.equal(nodes.sequence0["aria-valuenow"],"1");
} else {
  assert.equal(nodes.campaigns,undefined);
}
"""
    script = stub.replace("MODEL", json.dumps(_model(html))) + code + checks
    result = subprocess.run([shutil.which("node"), "-"], input=script, encoding="utf-8",
                            capture_output=True, timeout=10)
    assert result.returncode == 0, result.stderr
