"""Generate 'About this translation' page appended to EPUB."""

from __future__ import annotations

import os
import posixpath
import zipfile

from bs4 import BeautifulSoup

ABOUT_TITLE_ZH = "关于此翻译"
ABOUT_TITLE_VI = "Về bản dịch này"
ABOUT_FILENAME = "babel-about.xhtml"
ABOUT_REPOSITORY = "https://github.com/BigDawnGhost/wenyi"


def about_xhtml(lang: str) -> bytes:
    """Return standalone XHTML page suitable for adding to EPUB spine."""
    normalized = (lang or "").strip().replace("_", "-").lower()
    if normalized == "zh" or normalized.startswith("zh-"):
        return f"""<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="{lang}" lang="{lang}">
<head>
  <title>{ABOUT_TITLE_ZH}</title>
  <style>
    html, body {{ writing-mode: horizontal-tb; direction: ltr; }}
    body {{ margin: 8% 8%; font-family: serif; line-height: 1.65; }}
    .tn-about {{ max-width: 42em; margin: 0 auto; }}
    h1 {{ margin: 0 0 1.8em; text-align: center; font-size: 1.7em; }}
    p {{ margin: 0 0 1.5em; text-align: justify; }}
    .tn-about-lead, .tn-about-closing {{ text-align: center; }}
    .tn-about-feedback {{ margin: 1.8em 0; font-size: 1.05em; }}
    .tn-about-feedback p {{ text-align: left; }}
    a {{ color: #1756d1; text-decoration: underline; }}
  </style>
</head>
<body>
  <section class="tn-about">
    <h1>{ABOUT_TITLE_ZH}</h1>
    <p class="tn-about-lead">本书由 <strong>Babel（基于文译 wenyi）</strong> 生成。</p>
    <p>Babel 是一个开源的命令行工具，致力于长文本书籍的 AI 翻译。支持全书预扫、滚动上下文、实时术语库、润色和审校等功能，力求在准确的前提下提升长文本译文的连贯性。</p>
    <p>项目目前仍在开发中，欢迎通过以下方式反馈建议：</p>
    <div class="tn-about-feedback">
      <p><strong>GitHub 仓库：</strong>
        <a href="{ABOUT_REPOSITORY}">github.com/BigDawnGhost/wenyi</a><br/>
        提交 Issue，或在讨论区提出您的想法<br/>
      </p>
    </div>
    <p class="tn-about-closing">感谢您的阅读。</p>
  </section>
</body>
</html>
""".encode()

    return f"""<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="{lang}" lang="{lang}">
<head>
  <title>{ABOUT_TITLE_VI}</title>
  <style>
    html, body {{ writing-mode: horizontal-tb; direction: ltr; }}
    body {{ margin: 8% 8%; font-family: "Noto Serif", "Times New Roman", serif; line-height: 1.65; }}
    .tn-about {{ max-width: 42em; margin: 0 auto; }}
    h1 {{ margin: 0 0 1.8em; text-align: center; font-size: 1.7em; }}
    p {{ margin: 0 0 1.5em; text-align: justify; }}
    .tn-about-lead, .tn-about-closing {{ text-align: center; }}
    .tn-about-feedback {{ margin: 1.8em 0; font-size: 1.05em; }}
    .tn-about-feedback p {{ text-align: left; }}
    a {{ color: #1756d1; text-decoration: underline; }}
  </style>
</head>
<body>
  <section class="tn-about">
    <h1>{ABOUT_TITLE_VI}</h1>
    <p class="tn-about-lead">Tác phẩm này được dịch tự động bởi <strong>Babel</strong> (dựa trên nền tảng wenyi).</p>
    <p>Babel là công cụ dòng lệnh mã nguồn mở hỗ trợ dịch sách dài tập với ngữ cảnh toàn tác phẩm và trích xuất thuật ngữ tự động.</p>
    <p>Dự án luôn hoan nghênh mọi đóng góp, phản hồi và ý kiến cải tiến chất lượng dịch thuật:</p>
    <div class="tn-about-feedback">
      <p><strong>Kho lưu trữ GitHub:</strong>
        <a href="{ABOUT_REPOSITORY}">github.com/BigDawnGhost/wenyi</a><br/>
        Gửi Issue hoặc thảo luận đóng góp ý kiến<br/>
      </p>
    </div>
    <p class="tn-about-closing">Cảm ơn bạn đã đọc sách.</p>
  </section>
</body>
</html>
""".encode()


def rootfile_path(container_xml: bytes) -> str | None:
    """Read main OPF path from EPUB container.xml."""
    try:
        soup = BeautifulSoup(container_xml, "xml")
        rootfile = soup.find("rootfile")
        if rootfile is None:
            return None
        path = rootfile.get("full-path")
        return path if isinstance(path, str) and path else None
    except Exception:
        return None


def unique_about_entry(existing_names: set[str], opf_path: str) -> tuple[str, str]:
    """Return non-conflicting (zip path, OPF relative href) tuple."""
    opf_dir = posixpath.dirname(opf_path)
    stem, ext = posixpath.splitext(ABOUT_FILENAME)
    suffix = 0
    while True:
        filename = ABOUT_FILENAME if suffix == 0 else f"{stem}-{suffix}{ext}"
        entry = posixpath.join(opf_dir, filename) if opf_dir else filename
        if entry not in existing_names:
            return entry, filename
        suffix += 1


def append_about_to_opf(data: bytes, href: str) -> tuple[bytes, bool]:
    """Append about page to OPF manifest and spine."""
    try:
        soup = BeautifulSoup(data, "xml")
        manifest = soup.find("manifest")
        spine = soup.find("spine")
        if manifest is None or spine is None:
            return data, False

        existing_ids: set[str] = set()
        for existing_item in manifest.find_all("item"):
            value = existing_item.get("id")
            if isinstance(value, str):
                existing_ids.add(value)
        item_id = "babel-about"
        suffix = 1
        while item_id in existing_ids:
            item_id = f"babel-about-{suffix}"
            suffix += 1

        item = soup.new_tag("item")
        item["id"] = item_id
        item["href"] = href
        item["media-type"] = "application/xhtml+xml"
        manifest.append(item)

        itemref = soup.new_tag("itemref")
        itemref["idref"] = item_id
        spine.append(itemref)
        return soup.encode(), True
    except Exception:
        return data, False


def append_about_page(epub_path: str, lang: str) -> bool:
    """Atomically append About page to the end of EPUB spine."""
    with zipfile.ZipFile(epub_path, "r") as zin:
        try:
            opf_path = rootfile_path(zin.read("META-INF/container.xml"))
        except KeyError:
            return False
        if not opf_path or opf_path not in zin.namelist():
            return False

        infos = zin.infolist()
        entries = {info.filename: zin.read(info.filename) for info in infos}
        about_entry, about_href = unique_about_entry(set(entries), opf_path)
        opf_data, attached = append_about_to_opf(entries[opf_path], about_href)
        if not attached:
            return False
        entries[opf_path] = opf_data

    tmp_path = epub_path + ".about.tmp"
    try:
        with zipfile.ZipFile(tmp_path, "w") as zout:
            for info in infos:
                data = entries[info.filename]
                if info.filename == "mimetype":
                    zout.writestr(info, data, zipfile.ZIP_STORED)
                else:
                    zout.writestr(info, data)
            zout.writestr(about_entry, about_xhtml(lang))
        os.replace(tmp_path, epub_path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
    return True
