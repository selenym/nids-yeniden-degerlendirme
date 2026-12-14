#!/usr/bin/env python3
"""
align_pair.py - Cross-dataset testi icin iki hazirlanmis veri setinin
ortak oznitelik kumesini bulur ve ikisini de ayni sutunlarla kaydeder.

Neden gerekli: CIC-IDS2017 ve CSE-CIC-IDS2018 ayni oznitelikleri FARKLI
adlarla yayimliyor (ornek: 'Total Fwd Packets' <-> 'Tot Fwd Pkts').
Bu betik adlari eslestirir, eslesmeyenleri RAPOR EDER. Raporu mutlaka oku:
eslesmeyen bir oznitelik gorursen ALIAS sozlugune ekleyebilirsin.

LycoS-IDS2017 ve LycoS-Unicas-IDS2018 ayni arac ile uretildigi icin
adlari zaten aynidir; yine de bu betikten gecirmek ortak kumeyi garanti eder.

Ornek kullanim:
  python align_pair.py --a prepared/cic2017 --b prepared/cic2018 \
                       --out-a aligned/cic2017 --out-b aligned/cic2018

--a / --b icin uzantisiz on ek yeterli: .parquet veya .csv.gz otomatik bulunur
(pyarrow kurulu degilse prepare_data.py .csv.gz uretir).
"""
import argparse
import json
import os
import sys

import pandas as pd

# CIC2018 (kisaltmali) ad -> CIC2017 ad. Her iki taraf da prepare_data.py'deki
# norm() ile normallestirilmis halde (kucuk harf, '_' ayirici).
ALIAS = {
    "dst_port": "destination_port",
    "tot_fwd_pkts": "total_fwd_packets",
    "tot_bwd_pkts": "total_backward_packets",
    "totlen_fwd_pkts": "total_length_of_fwd_packets",
    "totlen_bwd_pkts": "total_length_of_bwd_packets",
    "fwd_pkt_len_max": "fwd_packet_length_max",
    "fwd_pkt_len_min": "fwd_packet_length_min",
    "fwd_pkt_len_mean": "fwd_packet_length_mean",
    "fwd_pkt_len_std": "fwd_packet_length_std",
    "bwd_pkt_len_max": "bwd_packet_length_max",
    "bwd_pkt_len_min": "bwd_packet_length_min",
    "bwd_pkt_len_mean": "bwd_packet_length_mean",
    "bwd_pkt_len_std": "bwd_packet_length_std",
    "flow_byts_s": "flow_bytes_s",
    "flow_pkts_s": "flow_packets_s",
    "fwd_iat_tot": "fwd_iat_total",
    "bwd_iat_tot": "bwd_iat_total",
    "fwd_header_len": "fwd_header_length",
    "bwd_header_len": "bwd_header_length",
    "fwd_pkts_s": "fwd_packets_s",
    "bwd_pkts_s": "bwd_packets_s",
    "pkt_len_min": "min_packet_length",
    "pkt_len_max": "max_packet_length",
    "pkt_len_mean": "packet_length_mean",
    "pkt_len_std": "packet_length_std",
    "pkt_len_var": "packet_length_variance",
    "fin_flag_cnt": "fin_flag_count",
    "syn_flag_cnt": "syn_flag_count",
    "rst_flag_cnt": "rst_flag_count",
    "psh_flag_cnt": "psh_flag_count",
    "ack_flag_cnt": "ack_flag_count",
    "urg_flag_cnt": "urg_flag_count",
    "ece_flag_cnt": "ece_flag_count",
    "pkt_size_avg": "average_packet_size",
    "fwd_seg_size_avg": "avg_fwd_segment_size",
    "bwd_seg_size_avg": "avg_bwd_segment_size",
    "fwd_byts_b_avg": "fwd_avg_bytes_bulk",
    "fwd_pkts_b_avg": "fwd_avg_packets_bulk",
    "fwd_blk_rate_avg": "fwd_avg_bulk_rate",
    "bwd_byts_b_avg": "bwd_avg_bytes_bulk",
    "bwd_pkts_b_avg": "bwd_avg_packets_bulk",
    "bwd_blk_rate_avg": "bwd_avg_bulk_rate",
    "subflow_fwd_pkts": "subflow_fwd_packets",
    "subflow_fwd_byts": "subflow_fwd_bytes",
    "subflow_bwd_pkts": "subflow_bwd_packets",
    "subflow_bwd_byts": "subflow_bwd_bytes",
    "init_fwd_win_byts": "init_win_bytes_forward",
    "init_bwd_win_byts": "init_win_bytes_backward",
    "fwd_act_data_pkts": "act_data_pkt_fwd",
    "fwd_seg_size_min": "min_seg_size_forward",
}
KEEP = ["label", "label_multi"]


def resolve(path):
    """Yol yoksa .parquet / .csv.gz uzantilarini dener (uzantisiz on ek de verilebilir)."""
    stem = os.path.splitext(path)[0]
    for cand in (path, path + ".parquet", path + ".csv.gz",
                 stem + ".parquet", stem + ".csv.gz"):
        if os.path.isfile(cand):
            return cand
    sys.exit(f"HATA: '{path}' bulunamadi (.parquet ve .csv.gz denendi).")


def load(path):
    path = resolve(path)
    if path.endswith(".parquet"):
        try:
            return pd.read_parquet(path)
        except ImportError:
            sys.exit("HATA: .parquet okumak icin 'pip install pyarrow' gerekli.")
    return pd.read_csv(path)


def save(df, prefix):
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    try:
        df.to_parquet(prefix + ".parquet", index=False)
        return prefix + ".parquet"
    except ImportError:
        df.to_csv(prefix + ".csv.gz", index=False)
        return prefix + ".csv.gz"


def main():
    ap = argparse.ArgumentParser(description="Iki veri setinin ortak oznitelik kumesini bul")
    ap.add_argument("--a", required=True, help="birinci hazirlanmis veri seti")
    ap.add_argument("--b", required=True, help="ikinci hazirlanmis veri seti")
    ap.add_argument("--out-a", required=True)
    ap.add_argument("--out-b", required=True)
    ap.add_argument("--no-alias", action="store_true",
                    help="ad eslestirmeyi kapat (ornek: LycoS cifti icin)")
    args = ap.parse_args()

    A, B = load(args.a), load(args.b)
    if not args.no_alias:
        A = A.rename(columns=ALIAS)
        B = B.rename(columns=ALIAS)

    feat_a = [c for c in A.columns if c not in KEEP]
    feat_b = [c for c in B.columns if c not in KEEP]
    common = [c for c in feat_a if c in set(feat_b)]
    only_a = [c for c in feat_a if c not in set(feat_b)]
    only_b = [c for c in feat_b if c not in set(feat_a)]

    print(f"A: {len(feat_a)} oznitelik, B: {len(feat_b)} oznitelik, ORTAK: {len(common)}")
    print(f"\nSadece A'da ({len(only_a)}): {only_a}")
    print(f"Sadece B'de ({len(only_b)}): {only_b}")
    if len(common) < 0.8 * min(len(feat_a), len(feat_b)):
        print("\nUYARI: ortak kume beklenenden kucuk. Yukaridaki listelerde ayni oznitelige "
              "ait farkli adlar varsa ALIAS sozlugune ekle ve tekrar calistir.")

    pa = save(A[common + KEEP], args.out_a)
    pb = save(B[common + KEEP], args.out_b)
    meta = {"common_features": common, "only_in_a": only_a, "only_in_b": only_b,
            "a": args.a, "b": args.b}
    with open(os.path.join(os.path.dirname(os.path.abspath(args.out_a)),
                           "aligned_features.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    print(f"\nKaydedildi: {pa}\n            {pb}")


if __name__ == "__main__":
    main()
