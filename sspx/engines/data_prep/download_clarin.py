from importlib.resources import files

from sspx.engines.data_prep import utils_dataprep as udp
from sspx.engines.data_prep import utils_download as udl

ENGINE_PKG = files("sspx.engines.data_prep")

PROJECT_ROOT = udp.PROJECT_ROOT
print(f"PROJECT_ROOT = {PROJECT_ROOT}")

REGISTRY = udl.load_registry(ENGINE_PKG)
print(f"Registry     = {ENGINE_PKG / udl.REGISTRY_FILENAME}")
print(f"Datasets available: {sorted(REGISTRY['datasets'])}")
print(f"Shorthands:         {sorted(REGISTRY['shorthands'])}")

from dataclasses import dataclass, field

@dataclass
class Config:
    datasets: list = field(default_factory=lambda: ["ROG-Dialog-v2"])
    confirm_large: bool = True   # allow files/snapshots marked is_large
    force: bool = False          # re-download things already on disk
    dry_run: bool = False        # plan only, do not touch disk
    download_only: bool = False  # download but skip the unpack step
    cleanup_raw_after_unpack: bool = True   # delete the raw archive once its unpack dir is populated
    include_optional: bool = False  # also fetch vert.gz / textgrid.tgz listed under _files_optional_not_downloaded

cfg = Config()
print(cfg)

cfg.confirm_large = True
cfg.force         = False
cfg.dry_run       = False
cfg.download_only = False
cfg.cleanup_raw_after_unpack = True
cfg.include_optional         = False

print(f"  confirm_large            = {cfg.confirm_large}")
print(f"  force                    = {cfg.force}")
print(f"  dry_run                  = {cfg.dry_run}")
print(f"  download_only            = {cfg.download_only}")
print(f"  cleanup_raw_after_unpack = {cfg.cleanup_raw_after_unpack}")
print(f"  include_optional         = {cfg.include_optional}")

target_datasets = udl.resolve_datasets(cfg.datasets, REGISTRY)
print(f"Requested: {cfg.datasets}")
print(f"Resolved:  {target_datasets}")

plan = []

for ds_name in target_datasets:
    spec = REGISTRY["datasets"][ds_name]

    udp.banner(f"Download plan — {ds_name}", char="-")
    print(f"source: {spec['source']}   note: {spec['note']}\n")

    items = udl.iter_files(spec, include_optional=cfg.include_optional)
    for item in items:
        is_large = item.get("is_large", False)
        size_mb  = item.get("size_mb", 0)

        if spec["source"] == "clarin":
            dest    = PROJECT_ROOT / spec["target_dir"] / item["name"]
            url     = f"{spec['base_url']}/{item['name']}"
            part    = dest.with_suffix(dest.suffix + ".part")
            done    = dest.exists() and dest.stat().st_size > 0
            partial = part.exists() and part.stat().st_size > 0
        else:  # hf
            dest    = PROJECT_ROOT / spec["target_dir"]
            url     = f"hf://{spec['hf_repo']}"
            # HF: can't cheaply know if the snapshot is fully complete without
            # asking the hub, so we always defer to snapshot_download itself
            # (idempotent — skips files already fully on disk).
            done    = False
            partial = dest.exists() and any(dest.iterdir())

        if cfg.dry_run:
            action, reason = "skip", "dry_run"
        elif is_large and not cfg.confirm_large:
            action, reason = "skip", f"large (~{size_mb} MB) — set confirm_large=True"
        elif done and not cfg.force:
            action, reason = "skip", "already on disk"
        elif partial and not cfg.force:
            action, reason = "resume", "picking up partial"
        elif cfg.force:
            action, reason = "download", "force re-download"
        else:
            action, reason = "download", "ok"

        plan.append({
            "dataset":  ds_name,
            "spec":     spec,
            "item":     item,
            "dest":     dest,
            "url":      url,
            "size_mb":  size_mb,
            "is_large": is_large,
            "action":   action,
            "reason":   reason,
        })

        flag = {"download": "📥", "resume": "⏯️ ", "skip": "⏭️ "}[action]
        print(f"  {flag} {item['name']:60s} ~{size_mb:>7} MB   [{action}: {reason}]")

    ds_plans   = [p for p in plan if p["dataset"] == ds_name]
    ds_on_disk = sum(p["size_mb"] for p in ds_plans if p["reason"] == "already on disk")
    ds_active  = sum(p["size_mb"] for p in ds_plans if p["action"] in ("download", "resume"))
    print(f"\n  on disk: ~{ds_on_disk:,} MB   to fetch: ~{ds_active:,} MB\n")

total_on_disk = sum(p["size_mb"] for p in plan if p["reason"] == "already on disk")
total_active  = sum(p["size_mb"] for p in plan if p["action"] in ("download", "resume"))
print(f"Totals — on disk: ~{total_on_disk:,} MB  |  "
      f"to fetch: ~{total_active:,} MB  (~{total_active/1024:.1f} GB)")

if cfg.dry_run:
    print("🧪 dry_run=True — skipping all downloads")
else:
    for p in plan:
        if p["action"] not in ("download", "resume"):
            print(f"⏭️  [{p['dataset']}] {p['item']['name']}  ({p['reason']})")
            continue
        verb = "📥 downloading" if p["action"] == "download" else "⏯️  resuming"
        print(f"{verb} [{p['dataset']}] {p['item']['name']}  ←  {p['url']}")
        try:
            if p["spec"]["source"] == "clarin":
                udl.download_clarin_file(p["url"], p["dest"], force=cfg.force)
                size_mb = p["dest"].stat().st_size / 1e6
                print(f"   ✅ wrote {p['dest'].relative_to(PROJECT_ROOT)}  ({size_mb:.1f} MB)")
            else:  # hf
                udl.download_hf_snapshot(p["spec"], PROJECT_ROOT, force=cfg.force)
                print(f"   ✅ snapshot at {p['dest'].relative_to(PROJECT_ROOT)}")
        except Exception as e:
            print(f"   ❌ failed: {e}")

print("\nDone.")

if cfg.download_only:
    print("⏭️  download_only=True — skipping unpack")
elif cfg.dry_run:
    print("🧪 dry_run=True — skipping unpack")
else:
    for ds_name in target_datasets:
        spec = REGISTRY["datasets"][ds_name]
        if spec["source"] != "clarin":
            continue
        udp.banner(f"Unpacking — {ds_name}", char="-")
        unpacked_dir = PROJECT_ROOT / spec["unpack_dir"]
        unpacked_dir.mkdir(parents=True, exist_ok=True)
        for p in [x for x in plan if x["dataset"] == ds_name]:
            if not p["dest"].exists():
                print(f"  ⏭️  {p['item']['name']}  (not on disk, can't unpack)")
                continue
            try:
                udl.unpack(p["dest"], unpacked_dir, PROJECT_ROOT)
                unpack_ok = True
            except Exception as e:
                print(f"     ❌ unpack failed for {p['item']['name']}: {e}")
                unpack_ok = False
            if unpack_ok and cfg.cleanup_raw_after_unpack:
                try:
                    p["dest"].unlink()
                    print(f"     🧹 deleted raw {p['dest'].relative_to(PROJECT_ROOT)}")
                except Exception as e:
                    print(f"     ⚠️  failed to delete raw {p['dest'].name}: {e}")

print("\nDone.")

for ds_name in target_datasets:
    spec = REGISTRY["datasets"][ds_name]
    print(f"\n=== {ds_name} ===")
    if spec["source"] == "clarin":
        print("raw:")
        udl.show_tree(PROJECT_ROOT / spec["target_dir"], PROJECT_ROOT)
        print("unpacked:")
        udl.show_tree(PROJECT_ROOT / spec["unpack_dir"], PROJECT_ROOT)
    else:  # hf
        print("snapshot:")
        udl.show_tree(PROJECT_ROOT / spec["target_dir"], PROJECT_ROOT)
