from agent_banana_repro.swebench_multimodal import extract_diff, image_urls_from_row, parse_changed_files


def test_extract_diff_from_fence() -> None:
    raw = """Here is the patch:

```diff
diff --git a/src/a.js b/src/a.js
--- a/src/a.js
+++ b/src/a.js
@@ -1 +1 @@
-old
+new
```
"""
    patch = extract_diff(raw)
    assert patch.startswith("diff --git")
    assert parse_changed_files(patch) == {"src/a.js"}


def test_image_urls_from_assets() -> None:
    row = {
        "image_assets": '{"problem_statement": ["https://example.com/a.png"], "patch": ["https://example.com/b.png"]}',
        "problem_statement": "![x](https://example.com/a.png)",
    }
    assert image_urls_from_row(row) == ["https://example.com/a.png"]
    assert image_urls_from_row(row, include_patch_assets=True) == ["https://example.com/a.png", "https://example.com/b.png"]

