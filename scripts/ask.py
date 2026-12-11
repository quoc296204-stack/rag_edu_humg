import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.generation.chain import ask_rag


def main():
    print("=== RAG-Edu CLI Interactive QA (Gõ 'clear' xóa ngữ cảnh, 'exit' để thoát) ===")
    history: list[dict] = []

    while True:
        query = input("\nSinh viên: ").strip()
        if not query:
            continue
        if query.lower() in {"exit", "quit"}:
            break
        if query.lower() == "clear":
            history.clear()
            print("Đã xóa lịch sử hội thoại.")
            continue

        result = ask_rag(query, chat_history=history)
        if result["standalone_query"] != query:
            print(f"[Ngữ cảnh hóa]: {result['standalone_query']}")

        print(f"\nTrợ lý:\n{result['answer']}")

        if result["sources"]:
            print("\nNguồn trích dẫn:")
            for s in result["sources"]:
                is_non_paged = s["file_name"].lower().endswith((".txt", ".md", ".docx"))
                if s.get("ten_nganh"):
                    loc = f"Ngành {s['ten_nganh']} ({s['ma_nganh']})"
                elif s.get("sheet_name"):
                    loc = f"Sheet {s['sheet_name']}"
                elif is_non_paged:
                    loc = s["section"] if s.get("section") else "Toàn văn"
                else:
                    loc = f"Trang {s['page']}"

                line = f"  - {s['file_name']} [{s['category']}] ({loc})"
                if s.get("link_chi_tiet"):
                    line += f" -> {s['link_chi_tiet']}"
                print(line)

        history.append({"role": "user", "content": query})
        history.append({"role": "assistant", "content": result["answer"]})


if __name__ == "__main__":
    main()