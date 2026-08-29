# Polisher System Architecture & Blueprint

Tài liệu này lưu trữ thiết kế kiến trúc, luồng thực thi, call stack, mẫu prompt gốc và phân tích kỹ thuật của cơ chế Trau chuốt văn phong (Polisher) từ wenyi / babel, đồng thời đề ra bản thiết kế chuẩn cho bộ biên tập song ngữ (Bilingual Revision Editor) trong tương lai.

---

## 1. Tổng quan cơ chế (System Overview)

`Polisher` là một tác tử biên tập chạy ngay sau khi `Translator` hoàn tất bản dịch thô cho một batch (khoảng 5 đến 15 đoạn văn). Mục tiêu ban đầu là nâng cao tính tự nhiên, nhịp điệu văn học và loại bỏ hiện tượng dịch thô (translationese).

---

## 2. Call Stack và Luồng thực thi trong Batch Loop

```
[CLI / Pipeline] babel.pipeline.translation:TranslationService.translate_chapter()
  │
  ▼
[Batch Loop] babel.pipeline.translation:TranslationService._process_batch()
  │
  ├── 1. Dịch thô (Batch Translation)
  │     targets = translator.translate_batch(sources, ...)
  │
  ├── 2. Trau chuốt văn phong (Polisher Pass)
  │     if config.pipeline.polish:
  │         polished = polisher.polish(targets, glossary_terms, style)
  │         if len(polished) == len(targets):
  │             targets = polished
  │
  └── 3. Trả về kết quả
        return _BatchResult(targets=targets)
```

---

## 3. Mẫu Prompt gốc (Original Prompts)

### A. System Prompt
```
You are a $tgt_label literary editor. Enhance the fluency, natural literary rhythm, and expressiveness of the $tgt_label translation without changing the original meaning or adding/omitting information:
Smooth phrasing, eliminate translationese, and unify tone while keeping the exact paragraph count unchanged.
Strictly adhere to [Glossary] terms. $punct_rule
Output ONLY JSON: {"polished":["segment 0","segment 1",...]}, length must match input segments exactly.
```

### B. User Prompt
```
[Character Information / Style Guide]
$style

[Glossary]
$glossary

[$tgt_label Text to Polish] (Total: $n segments)
$numbered_target

Output JSON: {"polished":[...]}, length must be exactly $n.
```

---

## 4. Phân tích các điểm nghẽn kỹ thuật (Technical Pitfalls)

1. **Biên tập mù nguồn (Source-Blind Editing):** Prompt chỉ gửi mảng tiếng Việt đã dịch (`numbered_target`) mà không kèm câu nguồn tiếng Nhật/Anh/Trung (`sources`). Khi gặp câu dịch sai nghĩa, mô hình chỉ sửa cho câu mượt hơn mà không phát hiện được lỗi sai nghĩa gốc.
2. **Ràng buộc độ dài mảng cứng nhắc (Length Fragility):** Nếu mô hình tự ý gộp hai câu ngắn hoặc tách câu, điều kiện `len(polished) == len(targets)` thất bại. Kết quả trau chuốt bị hủy bỏ hoàn toàn dù token vẫn bị tiêu tốn.
3. **Chi phí nhân đôi (2x Token & Latency):** Mỗi batch phải chờ hai lượt gọi API liên tiếp (Translate rồi mới đến Polish).

---

## 5. Bản thiết kế chuẩn cho tương lai: Biên tập viên Song ngữ (Bilingual Revision Engine)

Nếu muốn tái thiết kế một quy trình hai lượt hiệu quả (Dịch thô bằng model rẻ -> Biên tập bằng model mạnh):

```python
class BilingualEditor(Agent):
    def edit_batch(
        self,
        sources: list[str],
        drafts: list[str],
        glossary_terms: list[GlossaryTerm],
        style: str,
    ) -> list[str]:
        system = """
        You are a Master Bilingual Translation Editor for $src_label to $tgt_label.
        Compare each source paragraph with its draft translation:
        1. Fix any mistranslations or omitted nuances.
        2. Enhance literary rhythm, dialogue naturalness, and vocabulary choice in $tgt_label.
        3. Maintain strict 1:1 paragraph alignment.
        Output ONLY JSON: {"edited": ["segment 0", "segment 1", ...]}
        """
        user = f"""
        [Style Guide]\n{style}\n
        [Glossary]\n{render_glossary(glossary_terms)}\n
        [Parallel Paragraphs to Edit]\n{numbered_pairs(sources, drafts)}\n
        Output JSON: {{"edited": [...]}}
        """
        result = self._ask_json(system, user, tier="strong")
        if isinstance(result, list) and len(result) == len(sources):
            return result
        return drafts
```
