import sys
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.common.models import get_configured_key_infos
from src.common.quota_tracker import get_all_keys_quota_status


def _format_cooldown(item: dict) -> str:
    if item["status"] != "cooldown":
        return "-"
    cd_until = item.get("cooldown_until")
    rem = float(item.get("cooldown_remaining", 0.0))
    if not cd_until or rem <= 0:
        return "-"
    exp_str = datetime.fromtimestamp(float(cd_until)).strftime("%H:%M:%S")
    return f"{exp_str} (còn {rem:.0f}s)"


def main() -> None:
    try:
        key_infos = get_configured_key_infos()
        labels = [item["label"] for item in key_infos]
    except Exception as exc:
        print(f"[LỖI] Không đọc được cấu hình API Key: {exc}")
        return

    summary = get_all_keys_quota_status(key_labels=labels)
    rows = summary["keys"]

    header = (
        f"{'Nhãn Key':<16} | {'Trạng thái':<10} | {'Hết cooldown':<20} | "
        f"{'LLM RPM':<9} | {'LLM RPD':<11} | {'Emb RPM':<9} | {'Emb RPD':<11} | {'429':<4}"
    )
    line = "-" * len(header)

    print("=" * len(header))
    print(f"THỐNG KÊ QUOTA GEMINI API THEO TỪNG KEY (Ngày: {summary['date']})")
    print("=" * len(header))
    print(header)
    print(line)

    for item in rows:
        llm_rpm_col = f"{item['llm_rpm']}/{item['llm_rpm_limit']}"
        llm_rpd_col = f"{item['llm_rpd']}/{item['llm_rpd_limit']}"
        emb_rpm_col = f"{item['embedding_rpm']}/{item['embedding_rpm_limit']}"
        emb_rpd_col = f"{item['embedding_rpd']}/{item['embedding_rpd_limit']}"
        cd_col = _format_cooldown(item)

        print(
            f"{item['label']:<16} | {item['status']:<10} | {cd_col:<20} | "
            f"{llm_rpm_col:<9} | {llm_rpd_col:<11} | {emb_rpm_col:<9} | {emb_rpd_col:<11} | "
            f"{item['rate_limited_hits']:<4}"
        )

    print(line)
    print(
        f"Tổng hợp ({summary['active_keys']}/{summary['num_keys']} key khả dụng): "
        f"LLM {summary['total_llm_rpd']}/{summary['total_llm_rpd_limit']} RPD "
        f"({summary['total_llm_rpm']}/{summary['total_llm_rpm_limit']} RPM) | "
        f"Embedding {summary['total_embedding_rpd']}/{summary['total_embedding_rpd_limit']} RPD "
        f"({summary['total_embedding_rpm']}/{summary['total_embedding_rpm_limit']} RPM) | "
        f"Lỗi 429: {summary['total_rate_limited_hits']}"
    )
    print("=" * len(header))


if __name__ == "__main__":
    main()