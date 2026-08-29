# Review System Architecture & Blueprint

Tài liệu này lưu trữ toàn bộ thiết kế kiến trúc, luồng thực thi, call stack, lược đồ prompt và mã giả của hệ thống Thẩm định đa tác tử (Review System) từ wenyi / babel. Mục đích nhằm bảo toàn tri thức thiết kế để tái hiện hoặc xây dựng lại hệ thống biên tập tự động trong tương lai.

---

## 1. Tổng quan hệ thống (System Overview)

Review System là một hệ sinh thái đa tác tử chạy sau khi toàn bộ cuốn sách đã được dịch xong. Hệ thống kiểm tra chất lượng bản dịch dựa trên 5 loại lỗi:
- missing: Dịch sót thông tin từ câu nguồn.
- added: Dịch thừa, tự ý bịa thêm thông tin không có trong câu nguồn.
- mistranslation: Dịch sai nghĩa hoặc hiểu sai cấu trúc ngữ pháp.
- terminology: Vi phạm thuật ngữ trong bảng Glossary.
- pronoun: Dịch sai đại từ nhân xưng hoặc nhầm lẫn giới tính.

---

## 2. Cấu trúc thư mục trạng thái (State Directory Layout)

Review System chạy trên một không gian làm việc bóng (Shadow Overlay) độc lập:

```
state/<book_slug>/
├── manifest.json              # Bản ghi trạng thái chính của sách
├── glossary.db                # Cơ sở dữ liệu SQLite thuật ngữ
├── chapter_0000.json          # Nội dung chính thức của chương 0
└── review_<timestamp>_<uuid>/ # Thư mục làm việc bóng của phiên Review
    ├── review_manifest.json   # Trạng thái phiên review
    ├── evidence_index/        # Chỉ mục bằng chứng toàn sách
    ├── conflicts/             # Các nhóm xung đột cần phân xử
    ├── patches/               # Các bản vá tạm thời (Provisional Patches)
    └── review_result.json     # Kết quả thẩm định cuối cùng
```

---

## 3. Call Stack hoàn chỉnh

```
[CLI] babel.cli:review (hoặc translate --review)
  │
  ▼
[Façade] babel.pipeline.orchestrator:Orchestrator.run_review()
  │
  ▼
[Service] babel.pipeline.review_workflow:ReviewService.run_session()
  │
  ├── 1. Khởi tạo BookEvidenceIndex (lập chỉ mục từ khóa, đại từ, ngữ cảnh toàn sách)
  │
  ├── 2. Chia các chương thành các cụm kiểm tra (Review Chunks: 8-16 segments)
  │
  ├── 3. Chạy vòng lặp kiểm tra ban đầu (Initial Review Pass)
  │     │
  │     ▼
  │   babel.agents.reviewer:Reviewer.review_result()
  │     └── Gọi LLM (prompts: REVIEWER_SYSTEM, REVIEWER_USER)
  │
  ├── 4. Chạy vòng lặp tác tử thu thập bằng chứng (Evidence Agent Loop)
  │     │
  │     ▼
  │   babel.agents.review_loop:ReviewAgentLoop.run()
  │     ├── Tool: glossary_term (tra cứu bảng thuật ngữ)
  │     ├── Tool: term_occurrences (tìm tần suất xuất hiện của từ trên toàn sách)
  │     └── Tool: segment_context (đọc ngữ cảnh các chương trước/sau)
  │
  ├── 5. Phân xử xung đột toàn cục (Conflict Arbitration)
  │     │
  │     ▼
  │   babel.agents.review_loop:ReviewConflictArbiter.arbitrate()
  │     └── Gom nhóm các đề xuất mâu thuẫn giữa các chương và biểu quyết
  │
  ├── 6. Tạo bản vá và thẩm định mù (Fixer & Blind Verification Loop)
  │     │
  │     ▼
  │   babel.agents.review_fixer:ReviewFixer.generate_patch()
  │     ├── Áp dụng bản vá lên lớp phủ bóng (Shadow Overlay)
  │     └── Chạy Reviewer thẩm định lại bản vá (tối đa 2 vòng)
  │
  └── 7. Kết xuất báo cáo
        └── Ghi kết quả vào review_result.json
```

---

## 4. Các thành phần cốt lõi và Mã giả (Pseudo-code)

### A. Chỉ mục bằng chứng toàn sách (BookEvidenceIndex)

`BookEvidenceIndex` quét toàn bộ các chương đã dịch để tạo bảng tra cứu nhanh phục vụ cho việc đối chiếu chéo giữa các chương:

```python
class BookEvidenceIndex:
    def __init__(self, chapters, glossary):
        self.term_index = {}  # source_term -> list of (chapter, segment_index)
        self.pronoun_index = {}  # character_name -> list of used pronouns
        self.segment_map = {}  # (chapter, segment_index) -> (source, target)
        self._build_index(chapters, glossary)

    def search_term(self, term: str) -> list[dict]:
        """Tìm vị trí và các bản dịch thực tế của term trên toàn sách."""
        ...

    def get_segment_context(self, chapter: int, index: int, radius: int = 2) -> list[dict]:
        """Lấy các đoạn văn liền trước và liền sau một vị trí xác định."""
        ...
```

### B. Vòng lặp tác tử thu thập bằng chứng (ReviewAgentLoop)

Mô phỏng cơ chế Tool Calling thông qua giao thức JSON có kiểm soát số vòng:

```python
class ReviewAgentLoop:
    def run_chunk(self, chunk, evidence_index, max_rounds=2):
        # 1. Phát hiện sơ bộ
        candidates = self.reviewer.detect_issues(chunk)
        
        # 2. Vòng lặp thu thập bằng chứng cho các nghi vấn phức tạp
        for candidate in candidates:
            if candidate.requires_evidence():
                for round_idx in range(max_rounds):
                    action = self.ask_evidence_action(candidate)
                    if action["type"] == "request_evidence":
                        evidence = evidence_index.query(action["tool"], action["args"])
                        candidate.add_evidence(evidence)
                    elif action["type"] == "final":
                        candidate.resolve(action["status"])
                        break
        return candidates
```

### C. Bộ phân xử xung đột (ReviewConflictArbiter)

Khi chương 3 dịch tên nhân vật là "Tiểu Lý" nhưng chương 15 dịch là "Lý ca", `ReviewConflictArbiter` gom nhóm và phân xử:

```python
class ReviewConflictArbiter:
    def arbitrate_conflicts(self, conflict_groups, evidence_index):
        resolved_patches = []
        for group in conflict_groups:
            # Thu thập mẫu xuất hiện đầu tiên, ở giữa và cuối truyện
            occurrences = evidence_index.get_samples(
                group.term, positions=["first", "middle", "last"]
            )
            decision = self.llm_arbitrate(group, occurrences)
            if decision.status == "suggested":
                resolved_patches.append(
                    {
                        "term": group.term,
                        "standard_translation": decision.recommended_value,
                        "reason": decision.reason,
                    }
                )
        return resolved_patches
```

### D. Tác tử sửa lỗi và thẩm định mù (ReviewFixer Loop)

```python
class ReviewFixerLoop:
    def apply_and_verify(self, chapter, issues, max_rounds=2):
        overlay = chapter.copy_to_shadow()
        
        for round_idx in range(max_rounds):
            # Tạo bản vá tối thiểu
            patches = self.fixer.generate_patches(overlay, issues)
            overlay.apply_patches(patches)
            
            # Thẩm định mù lại trên văn bản đã vá
            new_issues = self.reviewer.detect_issues(overlay)
            if not new_issues:
                return overlay, "clean"
            issues = new_issues
            
        return overlay, "max_rounds_reached"
```

---

## 5. Các mẫu Prompt gốc (Original Prompt Templates)

### A. Prompt của Reviewer
```
System:
You are a rigorous translation reviewer. Compare the $src_label source paragraphs with the $tgt_label translations segment by segment and identify confirmed errors. Issue types:
- missing: Omission (source information missing from translation)
- added: Addition (hallucinated or unjustified information added to translation)
- mistranslation: Incorrect translation or misinterpretation of source meaning
- terminology: Glossary violation where the source term clearly appeared in the text
- pronoun: Incorrect personal or gender pronouns
Report ONLY substantial errors. Output ONLY JSON:
{"issues":[{"index":integer,"type":"...","detail":"description","suggestion":"corrected translation"}],"reviewed_segments":$n,"complete":true}
```

### B. Prompt của Conflict Arbiter
```
System:
You are the Final Conflict Arbiter Agent for full-book review. Different review chunks have proposed contradictory suggestions for the same term, pronoun, or expression.
Selectively gather evidence using first/middle/last or specific occurrence indices.
Final output ONLY:
{"action":"final","conflict_id":"conflict_id","status":"suggested|unresolved","recommended_value":"...","reason":"...","evidence_refs":[...],"complete":true}
```

---

## 6. Bài học kinh nghiệm & Hướng dẫn tái thiết kế (Future Blueprint)

Nếu trong tương lai cần xây dựng lại hệ thống thẩm định toàn sách tự động:

1. **Khép kín vòng lặp (Closed-loop Patching).** Bản vá được phê duyệt phải có cơ chế ghi thẳng vào `chapter_*.json` của `RunStore`, thay vì chỉ xuất báo cáo JSON thụ động.
2. **Kiểm tra độ hồi quy (Regression Guard).** Luôn so sánh điểm tương đồng ngữ nghĩa trước và sau khi vá để tránh tình trạng sửa một lỗi nhỏ nhưng làm hỏng cả câu văn.
3. **Phân cấp ưu tiên (Triage Priority).** Chỉ tập trung sửa lỗi sai thuật ngữ (`terminology`) và xưng hô (`pronoun`). Hạn chế sửa văn phong trong giai đoạn review để tránh lãng phí token.
