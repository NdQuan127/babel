"""Language-specific prompt fragments and guidance for translation."""

from __future__ import annotations

LABELS_EN = {
    "ja": "Japanese",
    "en": "English",
    "zh": "Chinese",
    "ru": "Russian",
    "ko": "Korean",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "it": "Italian",
    "pt": "Portuguese",
    "vi": "Vietnamese",
}

LABELS_ZH = {
    "ja": "日文",
    "en": "英文",
    "zh": "中文",
    "ru": "俄文",
    "ko": "韩文",
    "fr": "法文",
    "de": "德文",
    "es": "西班牙文",
    "it": "意大利文",
    "pt": "葡萄牙文",
    "vi": "越南文",
}

LABELS_VI = {
    "ja": "tiếng Nhật",
    "en": "tiếng Anh",
    "zh": "tiếng Trung",
    "ru": "tiếng Nga",
    "ko": "tiếng Hàn",
    "fr": "tiếng Pháp",
    "de": "tiếng Đức",
    "es": "tiếng Tây Ban Nha",
    "it": "tiếng Ý",
    "pt": "tiếng Bồ Đào Nha",
    "vi": "tiếng Việt",
}


def label(src: str, tgt: str = "vi") -> str:
    """Convert ISO language code to human-readable language label for prompts."""
    t = (tgt or "").lower().replace("_", "-")
    if t == "zh" or t.startswith("zh-"):
        return LABELS_ZH.get(src, f"{src}文" if src else "原文")
    return LABELS_EN.get(src, src.upper() if src else "Source")


def honorific_rule(strategy: str, tgt: str = "vi") -> str:
    """Return honorific constraints for given strategy and target language."""
    t = (tgt or "").lower().replace("_", "-")
    if t == "vi" or t.startswith("vi-"):
        if strategy == "keep_style":
            return (
                "Bảo tồn sắc thái quan hệ và phong cách Light Novel/tiểu thuyết bằng cách giữ nguyên "
                "hậu tố kính ngữ (như Tên-san, Tên-kun, Tên-chan, Tên-sama, Senpai, Sensei...); "
                "hoặc chuyển dịch xưng hô một cách nhất quán cho cùng một mối quan hệ trong toàn bộ tác phẩm."
            )
        if strategy == "normalize":
            return "Chuẩn hóa cách dịch hậu tố kính ngữ sang đại từ tiếng Việt theo quy tắc thống nhất, tránh một kính ngữ dịch nhiều kiểu."
        if strategy == "drop":
            return "Lược bỏ hậu tố kính ngữ và xưng hô tự nhiên bằng tên hoặc đại từ tiếng Việt trong ngữ cảnh."
        return "Thể hiện sắc thái kính ngữ và giữ xưng hô nhất quán toàn tác phẩm."

    return {
        "keep_style": (
            "体现敬称所含的人物关系与语气（如 先輩→前辈、ちゃん→小X）；"
            "根据具体人物关系确定“君”等称呼的译法，确定后同一关系全书沿用。"
        ),
        "normalize": "按统一规则处理敬称，避免同一敬称多种译法。",
        "drop": "在不影响语义和人物关系的前提下省略敬称。",
    }.get(strategy, "体现敬称语气并保持全书统一。")


def punct_rule(tgt: str = "vi") -> str:
    """Return punctuation and typography instructions for target language."""
    t = (tgt or "").lower().replace("_", "-")
    if t == "vi" or t.startswith("vi-"):
        return (
            "Tuân thủ nghiêm ngặt quy tắc dấu câu và chính tả tiếng Việt chuẩn: "
            "Sử dụng ngoặc kép cong “ và ” (không dùng ngoặc vuông CJK 「」『』 hay thẳng \" \"), "
            "ngoặc đơn cong ‘ và ’, gạch ngang thoại và phụ chú —, dấu ba chấm ...; "
            "Tuyệt đối không để khoảng trắng trước dấu câu (, . ! ? : ; ) ] } ” ’ %), "
            "và có đúng 1 khoảng trắng sau dấu câu (, . ! ? : ; ” ’ ) ]) khi tiếp nối từ. "
            "Giữ nguyên định dạng số (3.14, 1,500), giờ giấc (10:30) và dấu gạch nối trong tên riêng/từ ghép."
        )

    return (
        "在不违反当前任务其它明确格式要求的前提下，保留输入文本中标点与符号的结构作用；"
        "除句号、逗号等普通句读可按中文语序调整外，引号、括号、问号、叹号、冒号、分号、"
        "破折号、省略号、间隔号、波浪号、斜杠、星号、音符及其他特殊符号均不得遗漏，"
        "并保持其位置、层级、数量、重复形式和配对关系。"
        "标点务必转换为简体中文大陆通用全角形式：句读用 ，。！？：；、，"
        "引号用 “”‘’，省略号用 ……，破折号用 ——；"
        "不得使用半角标点，也不要保留日式「」『』或英式直引号。"
    )


def translate_guidance(
    src: str,
    tgt: str = "vi",
    honorific_strategy: str = "keep_style",
) -> str:
    """Return language-specific translation guidance for source and target language pair."""
    # Allow passing honorific_strategy as 2nd positional argument for backward compatibility
    if tgt in ("keep_style", "normalize", "drop"):
        honorific_strategy = tgt
        tgt = "zh"

    t = (tgt or "").lower().replace("_", "-")

    if t == "vi" or t.startswith("vi-"):
        if src == "ja":
            return (
                f"- Kính ngữ & Hậu tố xưng hô: {honorific_rule(honorific_strategy, tgt='vi')}\n"
                "- Đại từ nhân xưng: Tiếng Nhật có nhiều đại từ ngôi thứ nhất (Watashi, Boku, Ore, Atashi...) "
                "và ngôi thứ hai (Anata, Kimi, Omae, Kisama...); hãy căn cứ vào [Hồ sơ nhân vật] và ngữ cảnh để chọn cặp "
                "đại từ tiếng Việt tự nhiên và phù hợp (tôi - cậu, tớ - cậu, anh - em, ta - ngươi, chú - cháu...).\n"
                "- Từ tượng thanh & tượng hình (Giongo / Gitaigo): Chuyển dịch linh hoạt sang từ láy hoặc diễn đạt biểu cảm phong phú trong tiếng Việt, không để nguyên romaji hay dịch gượng gạo.\n"
                "- Từ Hán (Kanji): Dịch theo ngữ nghĩa ngữ cảnh tiếng Việt, không rập khuôn cơ học âm Hán-Việt khi từ đó xa lạ hoặc tối nghĩa trong tiếng Việt hiện đại.\n"
                "- Bỏ qua Furigana: Ký tự trong 〘…〙 là âm đọc furigana của từ đứng trước, chỉ dùng để hỗ trợ hiểu nghĩa, tuyệt đối không xuất 〘〙 hay âm đọc vào bản dịch."
            )
        if src == "zh":
            return (
                "- Phong cách thể loại & Xưng hô:\n"
                "  + Đối với Tiên hiệp, Kiếm hiệp, Huyền huyễn, Cổ trang: Bắt buộc sử dụng hệ thống từ ngữ, xưng hô Hán-Việt chuẩn mực "
                "(hắn, nàng, ta, ngươi, huynh đệ, tiền bối, vãn bối, sư phụ, đồ nhi, chưởng môn, lão phu, bản tọa...); tên người, địa danh, công pháp, cảnh giới phải phiên âm Hán-Việt chuẩn xác.\n"
                "  + Đối với Đô thị, Hiện đại, Thanh xuân, Võng du (Gaming): Tên riêng vẫn phiên âm Hán-Việt, nhưng đối thoại và xưng hô dùng văn phong tiếng Việt hiện đại tự nhiên (tôi - cậu, anh - em, cậu ấy, cô ấy...).\n"
                "- Thành ngữ 4 chữ (Thành ngữ Hán): Nếu có thành ngữ Hán-Việt quen thuộc trong văn học tiếng Việt (như 'Thập tử nhất sinh', 'Ngọa hổ tàng long') thì giữ nguyên; nếu là thành ngữ lạ hoặc khẩu ngữ thì dịch thoát ý tự nhiên sang tiếng Việt.\n"
                "- Tái cấu trúc câu: Chuyển đổi các cấu trúc câu đặc thù tiếng Trung (chữ 把, 被, 让...) thành câu chủ động tiếng Việt mượt mà, tránh dịch thô cứng (bị, được, đem, làm cho...).\n"
                "- Tiếng lóng mạng: Dịch thoát ý sang các từ ngữ tương đương trong cộng đồng mạng Việt Nam."
            )
        if src == "en":
            return (
                "- Đại từ nhân xưng: Tiếng Anh chỉ có 'I - You' và 'He/She/They', nhưng tiếng Việt có hệ thống đại từ phong phú dựa trên vai vế, tuổi tác và mức độ thân mật; hãy căn cứ vào ngữ cảnh và quan hệ nhân vật để chọn cặp xưng hô phù hợp (tôi - bạn, tớ - cậu, anh - em, chú - cháu, ông - bà...).\n"
                "- Tái cấu trúc câu: Tách các câu phức dài, mệnh đề quan hệ lồng ghép (which, who, that) thành câu mượt mà theo nhịp điệu tiếng Việt; chuyển thể bị động sang chủ động tự nhiên, hạn chế lạm dụng 'bị/được'.\n"
                "- Tước hiệu phương Tây: Xử lý nhất quán theo quy chuẩn tiểu thuyết (Lord -> Lãnh chúa, Sir -> Thưa Ngài/Hiệp sĩ, Duke -> Công tước, Lady -> Phu nhân/Tiểu thư...); tên riêng giữ nguyên dạng Latinh chuẩn hoặc phiên âm theo quy ước."
            )
        if src == "ko":
            return (
                "- Danh xưng & Kính ngữ Hàn Quốc: Xử lý linh hoạt các danh xưng (Oppa, Hyung, Noona, Unnie, Sunbae, Hubae, Nim...) tùy phong cách tác phẩm (giữ nguyên Hyung/Oppa trong Webnovel hiện đại/hunter nếu phù hợp, hoặc dịch thành Anh/Chị/Tiền bối). Kính ngữ chức danh (Thợ săn-nim, Hội trưởng-nim...).\n"
                "- Tên nhân vật & địa danh: Giữ nguyên dạng phiên âm Latinh chuẩn tiếng Hàn (Sung Jin-Woo, Kim Dokja, Cha Hae-In...), không dịch sang âm Hán-Việt.\n"
                "- Thuật ngữ thể loại Hunter / Dungeon / Game: Giữ chuẩn các thuật ngữ quen thuộc (Thợ săn, Thức tỉnh giả, Cổng, Hầm ngục, Ma thú, Hạng S/A/B/C...)."
            )
        return "- Truyền đạt trung thực, chính xác ý tứ nguyên tác, phù hợp với văn phong và thói quen đọc tiểu thuyết tiếng Việt."

    # Chinese target (zh)
    if src == "ja":
        return (
            "- 敬称：" + honorific_rule(honorific_strategy, tgt="zh") + "\n"
            "- 依据【角色信息】与第一人称（私/僕/俺/あたし 等）体现的语域，正确选择"
            "“他/她”等代词与说话口吻。\n"
            "- 拟声拟态词按中文小说习惯自然表达，不生硬直译。\n"
            "- 汉字词不等于中文词，按语义译，勿照搬日文汉字写法。\n"
            "- 原文中〘…〙包裹的是振假名读音，仅供判定汉字读法与词义；"
            "严禁写入译文（不要输出〘〙，也不要输出括号里的假名）。"
        )
    if src == "en":
        return (
            "- 英文无敬称体系；Mr./Ms./Sir 等称谓按中文习惯自然处理，全书统一。\n"
            "- 依据人名性别与上下文正确选择“他/她/它”；英文不显性别处须联系上下文判断。\n"
            "- 时态、关系从句、长句按中文表达重组断句；被动语态酌情转主动，避免翻译腔。\n"
            "- 英文专有名词按通行译名规范音译/意译，并沿用对照表，全书统一。"
        )
    return "- 忠实传达原意，符合中文小说表达习惯。"


def term_guidance(src: str, tgt: str = "vi") -> str:
    """Return language-specific terminology extraction guidance."""
    t = (tgt or "").lower().replace("_", "-")
    if t == "vi" or t.startswith("vi-"):
        if src == "ja":
            return "reading điền cách đọc kana (dùng để định âm/khử nhập nhằng); xác định giới tính nhân vật theo đại từ/ngữ điệu."
        if src == "zh":
            return "reading có thể điền phiên âm Hán-Việt hoặc pinyin; xác định giới tính nhân vật theo ngữ cảnh."
        if src == "en":
            return "reading có thể để trống; xác định giới tính nhân vật theo tên và ngữ cảnh."
        if src == "ko":
            return "reading có thể điền cách phát âm Latinh; xác định giới tính nhân vật theo danh xưng/ngữ cảnh."
        return "reading có thể để trống; xác định giới tính nhân vật theo ngữ cảnh."

    if src == "ja":
        return "reading 填假名读音（用于音译消歧）；人物依语气/第一人称判断性别。"
    if src == "en":
        return "reading 可留空（英文无需读音）；人物依姓名常识与上下文判断性别。"
    return "reading 可留空；人物依上下文判断性别。"
