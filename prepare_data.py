#!/usr/bin/env python3
"""
prepare_data.py - IDS veri seti hazirlik betigi
(CIC-IDS2017, CSE-CIC-IDS2018 ve LycoS surumleri icin)

Ne yapar (sirayla):
  1. Klasordeki CSV dosyalarini okur (encoding sorunlarina dayanikli)
  2. Sutun adlarini normallestirir (kucuk harf, bosluk/ozel karakter -> _)
  3. Etiket sutununu bulur, ikili (0=normal, 1=saldiri) ve cok siniflu etiket uretir
  4. Kimlik/sizinti sutunlarini atar (IP, port, zaman damgasi, akis kimligi...)
  5. Sayisal olmayan, sonsuz ve eksik degerli satirlari siler
  6. (Opsiyonel) normal trafikten ornekler (buyuk veri setleri icin)
  7. Butun dosyalar BIRLESTIRILDIKTEN SONRA tekrar eden satirlari siler
  8. Sabit (tek degerli) sutunlari atar
  9. Temiz veriyi .parquet (pyarrow yoksa .csv.gz) ve .json ozet olarak kaydeder

Ornek kullanim:
  python prepare_data.py --input data/cic2017 --out prepared/cic2017
  python prepare_data.py --input data/cic2018 --out prepared/cic2018 --benign-frac 0.1
  python prepare_data.py --input data/lycos2017 --out prepared/lycos2017
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

# Her zaman atilan kimlik sutunlari (normallestirilmis adlar)
ALWAYS_DROP = {
    "flow_id", "flowid", "src_ip", "source_ip", "dst_ip", "destination_ip",
    "src_port", "source_port", "timestamp", "unnamed_0",
    "src_addr", "dst_addr",  # LycoSTand (LycoS) IP sutunlari
    "fwd_header_length_1",  # CIC17'de 'Fwd Header Length' kopyasi
}
PORT_COLS = {"dst_port", "destination_port"}   # --keep-dst-port ile korunur
PROTO_COLS = {"protocol"}                      # CIC'te atilir; LycoS'taki 'ip_prot' korunur
LABEL_CANDIDATES = ["label", "class"]
DEFAULT_BENIGN = {"benign", "normal"}


def norm(name):
    """'Flow Bytes/s' -> 'flow_bytes_s'"""
    return re.sub(r"[^0-9a-z]+", "_", str(name).strip().lower()).strip("_")


def list_csvs(inp):
    if os.path.isdir(inp):
        files = sorted(glob.glob(os.path.join(inp, "**", "*.csv"), recursive=True))
    else:
        files = sorted(glob.glob(inp))
    if not files:
        sys.exit(f"HATA: '{inp}' icin CSV dosyasi bulunamadi.")
    return files


def make_unique(cols):
    seen, out = {}, []
    for c in cols:
        k = seen.get(c, 0)
        seen[c] = k + 1
        out.append(c if k == 0 else f"{c}_dup{k}")
    return out


def read_one(path, args, rng, benign_names):
    """Dosyayi parca parca (chunk) okur; bellek kullanimi dusuk kalir."""
    outs, tot, dropped_all = [], {}, set()
    reader = pd.read_csv(path, low_memory=False, encoding="latin-1",
                         nrows=args.nrows_per_file, chunksize=args.chunksize)
    for chunk in reader:
        df, st, dropped = process_chunk(chunk, path, args, rng, benign_names)
        outs.append(df)
        dropped_all |= set(dropped)
        for k, v in st.items():
            tot[k] = tot.get(k, 0) + v
    if not outs:
        sys.exit(f"HATA: {os.path.basename(path)} bos.")
    return pd.concat(outs, ignore_index=True), tot, dropped_all


def process_chunk(df, path, args, rng, benign_names):
    df.columns = make_unique([norm(c) for c in df.columns])

    label_col = next((c for c in LABEL_CANDIDATES if c in df.columns), None)
    if label_col is None:
        sys.exit(f"HATA: {os.path.basename(path)} icinde etiket sutunu bulunamadi. "
                 f"Sutunlar: {list(df.columns)[:10]} ...")
    lab = df[label_col].astype(str).map(norm)
    df = df.drop(columns=[label_col])
    stats = {"rows_read": len(df), "benign_rows_dropped_by_sampling": 0}

    # CIC18 dosyalarinda veri icine gomulu tekrar baslik satirlari olabilir
    hdr = lab.eq("label")
    stats["repeated_header_rows"] = int(hdr.sum())
    df, lab = df[~hdr], lab[~hdr]

    drop = set(ALWAYS_DROP)
    if not args.keep_dst_port:
        drop |= PORT_COLS
    if not args.keep_protocol:
        drop |= PROTO_COLS
    drop |= {norm(c) for c in args.drop}
    dropped_present = [c for c in df.columns if c in drop]
    df = df.drop(columns=dropped_present)

    # Sayisal olmayan degerleri NaN yap, sonra float64'e cevir.
    # Tamamen metin olan sutunlar (taninmayan kimlik sutunlari) satirlari
    # silmesin diye sutun olarak atilir ve rapora yazilir.
    text_cols = []
    for c in list(df.columns):
        if not pd.api.types.is_numeric_dtype(df[c]):
            coerced = pd.to_numeric(df[c], errors="coerce")
            if coerced.isna().all():
                text_cols.append(c)
            else:
                df[c] = coerced
    if text_cols:
        df = df.drop(columns=text_cols)
        dropped_present = dropped_present + text_cols
    df = df.astype("float64").replace([np.inf, -np.inf], np.nan)
    bad = df.isna().any(axis=1)
    stats["rows_nan_or_inf_removed"] = int(bad.sum())
    df, lab = df[~bad].copy(), lab[~bad]
    df["label_multi"] = lab.values

    if args.benign_frac < 1.0:
        is_benign = df["label_multi"].isin(benign_names).values
        keep = (~is_benign) | (rng.random(len(df)) < args.benign_frac)
        stats["benign_rows_dropped_by_sampling"] = int((~keep).sum())
        df = df[keep]
    stats["rows_kept"] = len(df)
    return df, stats, dropped_present


def main():
    ap = argparse.ArgumentParser(description="IDS veri seti hazirlik betigi")
    ap.add_argument("--input", required=True,
                    help="CSV klasoru, dosyasi veya glob (ornek: data/cic2017)")
    ap.add_argument("--out", required=True,
                    help="cikti yolu oneki (ornek: prepared/cic2017)")
    ap.add_argument("--benign-frac", type=float, default=1.0,
                    help="her dosyada normal trafigin tutulacak orani (0-1). Buyuk veri icin kullan")
    ap.add_argument("--keep-dst-port", action="store_true",
                    help="hedef port sutununu atma (varsayilan: atilir)")
    ap.add_argument("--keep-protocol", action="store_true",
                    help="'protocol' sutununu atma (varsayilan: atilir)")
    ap.add_argument("--drop", nargs="*", default=[],
                    help="ek olarak atilacak sutun adlari")
    ap.add_argument("--benign-label", nargs="*", default=[],
                    help="'benign'/'normal' disinda normal sayilacak etiketler")
    ap.add_argument("--drop-conflicts", action="store_true",
                    help="oznitelikleri ayni ama etiketi farkli satirlari sil")
    ap.add_argument("--nrows-per-file", type=int, default=None,
                    help="hizli deneme icin dosya basina satir siniri")
    ap.add_argument("--chunksize", type=int, default=500_000,
                    help="dosyayi bu kadar satirlik parcalarla oku (bellek icin; kucult: 200000)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    benign_names = DEFAULT_BENIGN | {norm(x) for x in args.benign_label}
    files = list_csvs(args.input)
    print(f"{len(files)} dosya bulundu.\n")

    parts, per_file, all_dropped = [], {}, set()
    for f in files:
        df, st, dropped = read_one(f, args, rng, benign_names)
        parts.append(df)
        per_file[os.path.basename(f)] = st
        all_dropped |= set(dropped)
        print(f"  {os.path.basename(f)}: okunan={st['rows_read']:,} "
              f"eksik/sonsuz silinen={st['rows_nan_or_inf_removed']:,} "
              f"gomulu baslik={st['repeated_header_rows']} kalan={st['rows_kept']:,}")

    # Dosyalar arasi sutun tutarliligi
    col_sets = [set(p.columns) for p in parts]
    union, inter = set.union(*col_sets), set.intersection(*col_sets)
    if union != inter:
        print(f"\nUYARI: dosyalarin sutunlari farkli. Ortak olmayanlar atiliyor: "
              f"{sorted(union - inter)}")
    cols = [c for c in parts[0].columns if c in inter]
    df = pd.concat([p[cols] for p in parts], ignore_index=True)
    del parts

    n_start = len(df)
    feat_cols = [c for c in df.columns if c != "label_multi"]

    # Tekrar eden satirlar (ayni oznitelik + ayni etiket)
    df = df.drop_duplicates(subset=feat_cols + ["label_multi"])
    n_exact_dups = n_start - len(df)

    # Oznitelikleri ayni ama etiketi farkli satirlar (etiket gurultusu gostergesi)
    conflict_mask = df.duplicated(subset=feat_cols, keep=False)
    n_conflict = int(conflict_mask.sum())
    if args.drop_conflicts and n_conflict:
        df = df[~conflict_mask]

    # Sabit sutunlar
    nun = df[feat_cols].nunique()
    const_cols = nun[nun <= 1].index.tolist()
    df = df.drop(columns=const_cols)
    feat_cols = [c for c in feat_cols if c not in const_cols]

    # Etiketler ve veri tipi
    df["label"] = (~df["label_multi"].isin(benign_names)).astype("int8")
    df[feat_cols] = df[feat_cols].astype("float32")
    df = df[feat_cols + ["label", "label_multi"]].reset_index(drop=True)

    if (df["label"] == 0).sum() == 0:
        print("\nUYARI: hic normal (benign) satir bulunamadi! Etiket adlarini kontrol et; "
              "gerekirse --benign-label kullan.")

    class_counts = df["label_multi"].value_counts().to_dict()
    summary = {
        "input": args.input, "files": list(per_file),
        "rows_after_concat": n_start,
        "exact_duplicates_removed": n_exact_dups,
        "feature_identical_but_label_conflict_rows": n_conflict,
        "conflicts_dropped": bool(args.drop_conflicts),
        "rows_final": len(df),
        "identifier_columns_dropped": sorted(all_dropped),
        "constant_columns_dropped": const_cols,
        "n_features": len(feat_cols), "features": feat_cols,
        "class_counts": class_counts,
        "binary_counts": {"benign": int((df["label"] == 0).sum()),
                          "attack": int((df["label"] == 1).sum())},
        "args": vars(args), "per_file": per_file,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    try:
        df.to_parquet(args.out + ".parquet", index=False)
        out_path = args.out + ".parquet"
    except ImportError:
        out_path = args.out + ".csv.gz"
        df.to_csv(out_path, index=False)
    with open(args.out + ".json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print("\n=== OZET ===")
    print(f"Birlestirme sonrasi satir : {n_start:,}")
    print(f"Tekrar eden silinen       : {n_exact_dups:,}")
    print(f"Etiket cakismasi (ayni oznitelik, farkli etiket): {n_conflict:,}"
          + ("  (silindi)" if args.drop_conflicts else "  (silinmedi; --drop-conflicts ile silinir)"))
    print(f"Sabit sutunlar atildi     : {const_cols}")
    print(f"Atilan kimlik sutunlari   : {sorted(all_dropped)}")
    print(f"Son satir / oznitelik     : {len(df):,} / {len(feat_cols)}")
    print(f"Normal / saldiri          : {summary['binary_counts']['benign']:,} / "
          f"{summary['binary_counts']['attack']:,}")
    print("Sinif dagilimi:")
    for k, v in class_counts.items():
        print(f"   {k:35s} {v:>10,}")
    print(f"\nKaydedildi: {out_path}  (+ {args.out}.json)")


if __name__ == "__main__":
    main()
